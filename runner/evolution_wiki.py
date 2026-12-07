"""Evolution Wiki — a persistent, LLM-maintained knowledge base for
algorithm evolution.

Inspired by the LLM Wiki pattern (Karpathy), this module compiles raw
evolution experiment data into structured knowledge pages that the
Exploration LLM can query efficiently.  Instead of dumping the full
exploration history into the prompt every generation, the wiki provides
a *compiled*, incrementally-updated knowledge base.

Architecture (three layers):
    Raw Sources   — gen_meta.json, error.log, blueprint diffs (immutable)
    Wiki          — overview.md, patterns, insights (LLM-maintained)
    Schema        — framework_rules.md (human-curated, rarely changes)

Key operations:
    ingest()      — analyse a generation's outcome, update wiki pages
    query()       — retrieve relevant knowledge for Exploration LLM
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from prompts import (
    WIKI_CLUSTER_THEMES_SYSTEM_MSG,
    WIKI_CLUSTER_THEMES_USER_MSG,
    WIKI_EXPLORATION_STATS_HEADER,
    WIKI_INGEST_SYSTEM_MSG,
    WIKI_INGEST_USER_MSG,
    WIKI_PAGE_SUMMARIZE_SYSTEM_MSG,
    WIKI_PAGE_SUMMARIZE_USER_MSG,
    WIKI_REWRITE_OVERVIEW_INCREMENTAL_USER_MSG,
    WIKI_REWRITE_OVERVIEW_SYSTEM_MSG,
    WIKI_REWRITE_OVERVIEW_USER_MSG,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_WIKI_DIR = "evolution_wiki"
_OVERVIEW_FILE = "overview.md"
_INDEX_FILE = "index.md"
_LOG_FILE = "log.md"
_FRAMEWORK_RULES_FILE = "framework_rules.md"

_EFFECTIVE_DIR = "effective_patterns"
_FAILURE_DIR = "failure_patterns"
_OPERATOR_DIR = "operator_insights"
_LITERATURE_DIR = "literature"
_TEMP_DIR = "temp"

# How often to do a full overview rewrite (every N ingests)
_OVERVIEW_REWRITE_INTERVAL = 5

# Maximum number of wiki pages to include in the Exploration LLM prompt
_MAX_WIKI_PAGES_IN_PROMPT = 12

# Maximum number of failure-pattern pages to include.  Too many failure
# pages cause the LLM to become overly cautious and propose only
# conservative, minor tweaks.  We keep a small representative set so
# the LLM knows *what framework constraints* to respect without being
# overwhelmed by a long list of past failures.
_MAX_FAILURE_PAGES_IN_PROMPT = 5

# Maximum total characters for all wiki pages collected into a single
# prompt (e.g. for overview rewrite).  Prevents the prompt from growing
# beyond the LLM's context window as the number of wiki pages increases.
_MAX_TOTAL_KNOWLEDGE_CHARS = 30000

# Maximum number of operator-insight pages to inject into the
# Exploration LLM prompt.  Only *generic* insights (those that do NOT
# reference specific ``generated_lib`` custom operators) are included,
# because each child only inherits its parent's operator library.
# Injecting population-wide custom-operator experience causes the LLM
# to reference modules that don't exist in the parent's generated_lib.
_MAX_OPERATOR_INSIGHTS_IN_PROMPT = 5


# ---------------------------------------------------------------------------
# EvolutionWiki
# ---------------------------------------------------------------------------

class EvolutionWiki:
    """Manages a persistent, LLM-maintained knowledge base for evolution.

    The wiki lives under ``{workspace_dir}/evolution_wiki/`` and contains
    structured markdown pages that capture *compiled knowledge* from
    evolution experiments — not raw data.

    Parameters
    ----------
    workspace_dir : str
        The workspace directory (e.g. ``workspace/run_xxx``).
    """

    def __init__(
        self,
        workspace_dir: str,
        seed_blueprint_dir: Optional[str] = None,
        initial_overview_path: Optional[str] = None,
        blueprint_output_rules: Optional[str] = None,
        framework_rules_extra: Optional[str] = None,
        higher_is_better: bool = True,
    ):
        self._workspace_dir = workspace_dir
        self._higher_is_better = higher_is_better
        self._wiki_dir = os.path.join(workspace_dir, _WIKI_DIR)
        self._seed_blueprint_dir = seed_blueprint_dir
        self._initial_overview_path = initial_overview_path
        # Task-specific blueprint output rules (injected into framework_rules.md)
        self._blueprint_output_rules = blueprint_output_rules or (
            '- The graph MUST have a node whose key is `"predicted_actions"` '
            'as the final action output (the node key IS its output name).'
        )
        # Task-specific extra framework rules (DT has train-only/inference rules)
        _default_extra = """\
## Train-Only vs Inference Inputs (CRITICAL)

The graph is executed for BOTH training and inference.  During inference,
the agent has not yet taken an action, so **rewards and dones are unknown**.

### Train-Only Inputs
- `rewards` — only available during training (from offline data)
- `dones` — only available during training (from offline data)

### Inference Inputs (always available)
- `states`, `actions`, `returns_to_go`, `timesteps`, `attention_mask`

### Rule
- `rewards` and `dones` may ONLY be used as inputs to **loss nodes**
- Loss nodes are NOT executed during inference, so this is safe
- `rewards` and `dones` must NEVER be used as inputs to any node on the
  **inference path** (i.e., any node that contributes to computing
  `predicted_actions`)
- **Violating this rule causes a RuntimeError during evaluation**

### Pattern: Train-only input used in inference path
- **Cause**: Node references `rewards` or `dones` but is on the inference path
- **Symptom**: RuntimeError "requires input 'rewards' but it's not available"
- **Fix**: Move `rewards`/`dones` references to loss nodes only

### Pattern: TransformerCore num_streams mismatch
- **Cause**: `TransformerCore` is configured with `num_streams > 1` but the input sequence length is not divisible by `num_streams`
- **Symptom**: "sequence length X is not divisible by num_streams=N"
- **Fix**: If you are NOT using `InterleaveEmbeddings`, set `num_streams: 1` in the TransformerCore's `init_args`. If you ARE using interleaved streams (e.g. state/action/return), ensure `num_streams` matches the actual number of interleaved token types AND the sequence length equals `num_streams * T`
"""
        self._framework_rules_extra = (
            framework_rules_extra if framework_rules_extra is not None
            else _default_extra
        )
        self._ingest_count = 0
        self._last_rewrite_ingest_count = 0
        # Largest generation number whose insight has been compiled
        # into the current overview.  Used by _format_exploration_stats
        # in incremental mode to determine which generations are NEW.
        # This is decoupled from _ingest_count because failed gens also
        # bump ingest_count without producing a new population entry,
        # which previously caused the gen-vs-ingest_count comparison to
        # silently drop ALL new entries.
        self._last_rewrite_max_gen: int = -1
        # Filenames present in temp/ at the moment a rewrite begins.
        # _promote_temp_pages uses this snapshot to move ONLY pages
        # that participated in the rewrite, avoiding a race where
        # pages written by concurrent generations during the LLM call
        # would be promoted without ever appearing in any overview.
        self._pending_promote_paths: List[str] = []
        self._meta_summary_cache: str = ""

        # Exploration theme statistics from evolve_runner.
        # Updated via update_exploration_stats() before each ingest so
        # that _rewrite_overview can inject quantitative exploration
        # balance data into the overview.  Structure:
        #   [{"gen": int, "score": float, "core_insight": str,
        #     "description": str, "parent": int|None}, ...]
        self._exploration_stats: List[Dict[str, Any]] = []

        # Cached theme clustering result from the last _cluster_themes()
        # call.  Maps theme_name → list of generation numbers.
        self._last_theme_clusters: Optional[Dict[str, List[int]]] = None
        # Theme descriptions from the clustering LLM. Maps theme_name →
        # one-line description of the defining architectural pattern.
        self._last_theme_descriptions: Dict[str, str] = {}

        # Generation → wiki page paths index.
        # Maps generation number to the ORDERED list of wiki page
        # relative paths (e.g. "effective_patterns/budget_gating.md")
        # created/updated by that generation.  Order matters: parent-
        # chain retrieval iterates this list directly, so the page
        # written first (typically the primary effective_pattern)
        # appears before the secondary operator_insight / literature
        # pages.  We store as a dict-as-ordered-set to keep both
        # insertion order AND deduplication.
        self._gen_to_pages: Dict[int, "Dict[str, None]"] = {}

        # Cache for page summaries to avoid repeated LLM calls.
        # Maps page relative path → condensed summary string.
        self._page_summary_cache: Dict[str, str] = {}

        # Ensure directory structure exists
        self._ensure_directories()

        # Initialise framework_rules.md if not present
        rules_path = os.path.join(self._wiki_dir, _FRAMEWORK_RULES_FILE)
        if not os.path.exists(rules_path):
            self._write_initial_framework_rules()

        # Initialise overview.md and index.md if not present
        overview_path = os.path.join(self._wiki_dir, _OVERVIEW_FILE)
        if not os.path.exists(overview_path):
            if self._initial_overview_path and os.path.isfile(self._initial_overview_path):
                with open(self._initial_overview_path, "r", encoding="utf-8") as fov:
                    initial_overview_content = fov.read()
                # Sanitise: strip generation-specific statistics from
                # the previous run (Trajectory Summary, Trend Assessment,
                # Exploration Balance) so they don't pollute the new run.
                initial_overview_content = self._sanitise_initial_overview(
                    initial_overview_content
                )
                logger.info(
                    "Initialising overview.md from external file "
                    "(sanitised): %s",
                    self._initial_overview_path,
                )
                self._write_page(_OVERVIEW_FILE, initial_overview_content)
            else:
                self._write_page(
                    _OVERVIEW_FILE,
                    "# Evolution Overview\n\n"
                    "No experiments have been ingested yet.\n",
                )

        index_path = os.path.join(self._wiki_dir, _INDEX_FILE)
        if not os.path.exists(index_path):
            self._write_page(
                _INDEX_FILE,
                "# Evolution Wiki Index\n\n"
                "## Pages\n\n"
                "- [[overview]] — Global evolution summary\n"
                "- [[framework_rules]] — Framework constraints and "
                "dimension rules\n"
                "- [[log]] — Chronological ingest history\n",
            )

        # Initialise log.md if not present
        log_path = os.path.join(self._wiki_dir, _LOG_FILE)
        if not os.path.exists(log_path):
            self._write_page(
                _LOG_FILE,
                "# Evolution Wiki Log\n\n"
                "Chronological record of all wiki ingest operations.\n\n"
                "| Timestamp | Gen | Score | Parent | Action | Page |\n"
                "| --- | --- | --- | --- | --- | --- |\n",
            )

        # Rebuild generation→pages index from existing wiki pages
        # (supports hot restart / resumed runs).
        self._rebuild_gen_index()

    def _is_score_better(self, score_a: float, score_b: float) -> bool:
        """Return True if score_a is better than score_b (direction-aware)."""
        if score_a <= 0:
            return False
        if score_b <= 0:
            return True
        if self._higher_is_better:
            return score_a > score_b
        return score_a < score_b

    # ── Initial overview sanitisation ────────────────────────────────

    @staticmethod
    def _sanitise_initial_overview(content: str) -> str:
        """Strip generation-specific statistics from a previous run's overview.

        When warm-starting a new evolution run with ``initial_overview_path``,
        the previous run's ``overview.md`` contains sections that are purely
        statistical artefacts of that run and would mislead the new run's LLM:

        - **Trajectory Summary** (§1) — per-generation score table
        - **Trend Assessment** (§6) — trend judgements tied to old gen numbers
        - **Exploration Balance** (§7) — theme attempt counts / concentration

        Additionally, retained sections (Effective Patterns, Failure Patterns,
        Operator Insights, etc.) often contain generation-number references
        (e.g. ``Gen 87``, ``Generations: 2, 9, 14, ...``) that are meaningless
        to the new run.  This method strips those references as well.

        The cleaned overview is returned with a header note indicating it
        was imported from a prior run.
        """
        import re

        # ── Phase 1: Remove entire sections ──────────────────────────
        # Sections to remove — matched by their ## heading text.
        remove_headings = {
            "trajectory summary",
            "trend assessment",
            "exploration balance",
            "promising directions",
        }

        lines = content.splitlines()
        result_lines: list = []
        skipping = False

        for line in lines:
            # Detect ## headings (level-2 sections)
            heading_match = re.match(r"^##\s+\d*\.?\s*(.+)$", line)
            if heading_match:
                heading_text = heading_match.group(1).strip().lower()
                if heading_text in remove_headings:
                    skipping = True
                    continue
                else:
                    skipping = False

            if not skipping:
                result_lines.append(line)

        cleaned = "\n".join(result_lines)

        # ── Phase 2: Strip generation references from retained text ──

        # 2a. Remove "Generations*" column from Markdown tables.
        #     Tables have a header row, a separator row, and data rows.
        #     We detect tables whose second column header contains
        #     "Generation" and remove that column entirely.
        cleaned = EvolutionWiki._strip_generation_columns(cleaned)

        # 2b. Remove footnotes referencing generations
        #     e.g. "\*Only generations where the pattern contributed..."
        cleaned = re.sub(
            r"^\\\*Only generations.*$",
            "",
            cleaned,
            flags=re.MULTILINE,
        )
        # Also match without leading backslash
        cleaned = re.sub(
            r"^\*Only generations.*$",
            "",
            cleaned,
            flags=re.MULTILINE,
        )

        # 2c. Remove "Δ Score" footnotes
        cleaned = re.sub(
            r"^\\\*Δ Score.*$",
            "",
            cleaned,
            flags=re.MULTILINE,
        )

        # 2d. Remove inline generation references in prose:
        #     "Gen 87", "Gen 31‑35", "Gen 3 + 5.0", "Generation 100",
        #     "Generations 1‑95", "(Gen 99, 65)", "(Gen 2‑3)"
        #     We handle parenthesised lists like "(Gen 2, 3, 86, 88, 90)"
        #     and standalone mentions.

        # Parenthesised generation references: "(Gen 87)", "(Gen 2, 3)"
        # "(Gen 99, 65)", "(e.g., budget‑sum consistency heads in Gen 2‑3)"
        cleaned = re.sub(
            r"\((?:e\.g\.[\s,]*)?[Gg]en(?:eration)?s?\s*"
            r"[\d\s,;+.–‑\-]+\)",
            "",
            cleaned,
        )

        # Standalone "Gen N" / "Generation N" / "Generations N-M"
        # (with optional score suffix like "+ 5.0")
        cleaned = re.sub(
            r"[Gg]en(?:eration)?s?\s+[\d]+(?:\s*[–‑\-]\s*\d+)?"
            r"(?:\s*[+]\s*[\d.]+)?",
            "",
            cleaned,
        )

        # 2e. Clean up artefacts: multiple consecutive commas/semicolons,
        #     dangling punctuation, excessive whitespace
        cleaned = re.sub(r"[,;]\s*[,;]+", ",", cleaned)
        cleaned = re.sub(r",\s*\)", ")", cleaned)
        cleaned = re.sub(r"\(\s*,", "(", cleaned)
        cleaned = re.sub(r"\(\s*\)", "", cleaned)
        cleaned = re.sub(r"  +", " ", cleaned)
        # Remove lines that became empty or contain only whitespace/dashes
        cleaned = re.sub(r"\n[ \t]*\n[ \t]*\n+", "\n\n", cleaned)

        cleaned = cleaned.strip()

        # ── Phase 3: Ensure document starts with standard heading ────
        # Strip any existing top-level heading so we can normalise it
        cleaned = re.sub(
            r"^#\s+Evolution\s+Overview\s*\n*",
            "",
            cleaned,
            count=1,
        ).strip()

        return "# Evolution Overview\n\n" + cleaned + "\n"

    @staticmethod
    def _strip_generation_columns(text: str) -> str:
        """Remove table columns whose header contains 'Generation' or 'Gen'.

        Processes Markdown pipe-tables line by line.  When a header row
        contains a column matching ``Generation`` / ``Generations`` /
        ``Gen``, that column index is recorded and removed from every
        row of that table (header, separator, data rows).
        """
        import re

        output_lines: list = []
        table_lines: list = []
        gen_col_indices: list = []
        in_table = False

        def _flush_table():
            """Write accumulated table lines, stripping gen columns."""
            if not gen_col_indices:
                output_lines.extend(table_lines)
                return
            for tl in table_lines:
                cells = tl.split("|")
                # Markdown tables: leading/trailing empty strings from
                # split on "|col1|col2|" → ['', 'col1', 'col2', '']
                new_cells = [
                    c for i, c in enumerate(cells)
                    if i not in gen_col_indices
                ]
                output_lines.append("|".join(new_cells))

        for line in text.splitlines():
            stripped = line.strip()
            is_table_row = stripped.startswith("|") and stripped.endswith("|")

            if is_table_row:
                if not in_table:
                    # Start of a new table — this is the header row
                    in_table = True
                    table_lines = [line]
                    # Detect generation columns
                    cells = line.split("|")
                    gen_col_indices = [
                        i for i, c in enumerate(cells)
                        if re.search(
                            r"\b[Gg]en(?:eration)?s?\b",
                            c,
                        )
                    ]
                else:
                    table_lines.append(line)
            else:
                if in_table:
                    # Table just ended
                    _flush_table()
                    table_lines = []
                    gen_col_indices = []
                    in_table = False
                output_lines.append(line)

        # Flush any trailing table
        if in_table:
            _flush_table()

        return "\n".join(output_lines)

    # ── Generation → pages index ─────────────────────────────────────

    def _rebuild_gen_index(self):
        """Scan all wiki pages and rebuild ``_gen_to_pages`` from frontmatter.

        Each wiki page stores ``generation: N`` in its YAML frontmatter.
        This method scans all knowledge subdirectories and populates the
        in-memory index so that parent-chain retrieval works even after
        a process restart.
        """
        import re
        self._gen_to_pages.clear()
        # Scan both permanent and temp directories.  Pages in temp/
        # are indexed under their permanent path so that parent-chain
        # retrieval works even before they are promoted.
        subdirs = [_EFFECTIVE_DIR, _FAILURE_DIR, _OPERATOR_DIR, _LITERATURE_DIR]
        scan_dirs = list(subdirs)  # permanent dirs
        for sd in subdirs:
            scan_dirs.append(os.path.join(_TEMP_DIR, sd))  # temp dirs

        for subdir in scan_dirs:
            for page_file in self._list_pages(subdir):
                rel_path = os.path.join(subdir, page_file)
                content = self._read_page(rel_path)
                if not content:
                    continue
                gen_match = re.search(
                    r"generation:\s*(\d+)", content[:400]
                )
                if gen_match:
                    generation = int(gen_match.group(1))
                    # Always index under the permanent path
                    if subdir.startswith(_TEMP_DIR):
                        # Strip "temp/" prefix to get permanent path
                        perm_subdir = subdir[len(_TEMP_DIR) + 1:]
                        perm_path = os.path.join(
                            perm_subdir, page_file
                        )
                    else:
                        perm_path = rel_path
                    self._gen_to_pages.setdefault(
                        generation, {}
                    )[perm_path] = None

    def _register_page_for_generation(
        self, generation: int, rel_path: str
    ):
        """Register a wiki page path under a generation in the index.

        Insertion order is preserved (Python 3.7+ dict semantics) so
        that parent-chain retrieval can iterate pages in the order they
        were registered (primary effective/failure page first, then
        secondary operator/literature pages).
        """
        bucket = self._gen_to_pages.setdefault(generation, {})
        if rel_path not in bucket:
            bucket[rel_path] = None

    # ── Directory management ─────────────────────────────────────────

    def _ensure_directories(self):
        """Create the wiki directory tree if it doesn't exist."""
        for subdir in (
            "",
            _EFFECTIVE_DIR,
            _FAILURE_DIR,
            _OPERATOR_DIR,
            _LITERATURE_DIR,
            _TEMP_DIR,
            os.path.join(_TEMP_DIR, _EFFECTIVE_DIR),
            os.path.join(_TEMP_DIR, _FAILURE_DIR),
            os.path.join(_TEMP_DIR, _OPERATOR_DIR),
            os.path.join(_TEMP_DIR, _LITERATURE_DIR),
        ):
            path = os.path.join(self._wiki_dir, subdir)
            os.makedirs(path, exist_ok=True)

    # ── Page I/O ─────────────────────────────────────────────────────

    def _read_page(self, relative_path: str) -> Optional[str]:
        """Read a wiki page.  Returns None if the page doesn't exist.

        If the page is not found at its permanent path, automatically
        checks ``temp/{relative_path}`` as a fallback — this handles
        pages that have been written to temp but not yet promoted.
        """
        full_path = os.path.join(self._wiki_dir, relative_path)
        if not os.path.exists(full_path):
            # Fallback: check temp/ (skip if path already starts with temp/)
            if not relative_path.startswith(_TEMP_DIR):
                temp_path = os.path.join(
                    self._wiki_dir, _TEMP_DIR, relative_path
                )
                if os.path.exists(temp_path):
                    full_path = temp_path
                else:
                    return None
            else:
                return None
        try:
            with open(full_path, "r", encoding="utf-8") as fh:
                return fh.read()
        except Exception as exc:
            logger.warning("Failed to read wiki page %s: %s", relative_path, exc)
            return None

    def _write_page(self, relative_path: str, content: str):
        """Write (create or overwrite) a wiki page."""
        full_path = os.path.join(self._wiki_dir, relative_path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w", encoding="utf-8") as fh:
            fh.write(content)

    def _list_pages(self, subdir: str) -> List[str]:
        """List all .md files in a wiki subdirectory."""
        dir_path = os.path.join(self._wiki_dir, subdir)
        if not os.path.isdir(dir_path):
            return []
        return sorted(
            f for f in os.listdir(dir_path) if f.endswith(".md")
        )

    # ── Initial framework rules ──────────────────────────────────────

    def _write_initial_framework_rules(self):
        """Write the initial framework_rules.md with known constraints.

        This is the equivalent of LLM Wiki's ``schema.md`` — it captures
        immutable framework constraints that the LLM must always know.

        Algorithm-specific rules (e.g. DT dimension rules) are loaded from
        external markdown files in the seed blueprint directory, keeping
        the code generic across different algorithm paradigms.
        """
        content = """\
# Framework Rules & Constraints

These rules are IMMUTABLE properties of the blueprint execution framework.
They cannot be changed by evolution — the LLM must work within them.

## Dimension Rules

### Shape Compatibility
- `Add` requires both inputs to have the SAME shape (or broadcastable)
- `Concat` doubles the last dimension: `(B, T, D) + (B, T, D) → (B, T, 2D)`
- Always trace tensor shapes through the entire pipeline before submitting

## Blueprint Structure Rules

### Required Nodes
{blueprint_output_rules}
- Graph MUST have a `loss` node for training

### Training Stages
- `trainable_nodes` MUST list all nodes with learnable parameters
- Do NOT include parameter-free nodes (Identity, Add, Concat, Exp, StateExtractor)
- Do NOT include loss nodes in `trainable_nodes`

### Operator Code
- New operators use class_path format: `generated_lib.<snake_case>.<ClassName>`
- New operators MUST be declared in `design.new_operators` with spec
- Providing `<CODE>` block is more reliable than auto-generation

### Constants
- Use `"!const embed_dim"` string format to reference constants in init_args
- Constants are defined in the top-level `constants` section

{framework_rules_extra}

## Common Failure Patterns

### Pattern: Dimension mismatch after Concat
- **Cause**: Concat doubles the last dim, but downstream node expects original dim
- **Symptom**: Linear layer size mismatch error
- **Fix**: Add an MLP projection after Concat to reduce dimension back

### Pattern: Referencing non-existent nodes
- **Cause**: Node renamed or removed but inputs still reference old name
- **Symptom**: "Node X referenced but not defined" error
- **Fix**: Update all inputs to use the correct node name
"""
        # Inject task-specific rules into framework_rules.md
        content = content.replace(
            "{blueprint_output_rules}", self._blueprint_output_rules
        )
        content = content.replace(
            "{framework_rules_extra}", self._framework_rules_extra
        )

        # Append algorithm-specific framework rules from the seed
        # blueprint directory
        algo_rules = self._load_algorithm_framework_rules()
        if algo_rules:
            content += "\n" + algo_rules + "\n"

        self._write_page(_FRAMEWORK_RULES_FILE, content)
        logger.info("Initialised framework_rules.md")

    def _load_algorithm_framework_rules(self) -> str:
        """Load algorithm-specific framework rules.

        Looks for ``*_framework_rules.md`` files in the seed blueprint
        directory and concatenates their content.  This allows each
        algorithm paradigm to ship its own dimension rules and common
        failure patterns without hardcoding them in Python source.

        Returns
        -------
        str
            Combined content of all algorithm-specific rule files,
            or empty string if none found.
        """
        if not self._seed_blueprint_dir:
            return ""
        if not os.path.isdir(self._seed_blueprint_dir):
            logger.warning(
                "seed_blueprint_dir %s does not exist, "
                "skipping algorithm-specific rules",
                self._seed_blueprint_dir,
            )
            return ""

        parts: list[str] = []
        for filename in sorted(os.listdir(self._seed_blueprint_dir)):
            if filename.endswith("_framework_rules.md"):
                filepath = os.path.join(self._seed_blueprint_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        parts.append(f.read().rstrip())
                    logger.info(
                        "Loaded algorithm-specific rules from %s", filename
                    )
                except OSError as exc:
                    logger.warning(
                        "Failed to read algorithm rules %s: %s",
                        filepath, exc,
                    )
        return "\n\n".join(parts)

    # ── Two-Step Ingest ──────────────────────────────────────────────

    def ingest_generation(
        self,
        generation: int,
        score: float,
        baseline_score: float,
        description: str,
        error_msg: str = "",
        blueprint_diff_summary: str = "",
        parent_generation: Optional[int] = None,
        parent_score: Optional[float] = None,
        parent_description: str = "",
        per_budget_scores: Optional[Dict[str, float]] = None,
        parent_per_budget_scores: Optional[Dict[str, float]] = None,
        core_insight: str = "",
    ):
        """Ingest a generation's outcome into the wiki.

        This is the core LLM Wiki pattern: each generation's result is
        treated as a "source document" that gets analysed and compiled
        into structured knowledge pages.

        Two-step process (mirroring LLM Wiki's ingest):
          Step 1 — LLM analyses the experiment (what changed, why it
                   succeeded/failed, what knowledge was gained)
          Step 2 — LLM updates wiki pages (patterns, insights, overview)

        Parameters
        ----------
        generation : int
            The generation number.
        score : float
            The combined score (0 if failed).
        baseline_score : float
            The current best score (global best).
        description : str
            What the generation tried — the full algorithm description
            (from LLM's <DESCRIPTION>).
        error_msg : str
            Error message if the generation failed.
        blueprint_diff_summary : str
            Summary of what changed in the blueprint vs parent.
        parent_generation : int or None
            The parent generation number.
        parent_score : float or None
            The parent generation's combined score. Used to determine
            whether this generation improved over its parent (the
            meaningful comparison for effective/failure classification).
            Falls back to baseline_score if not provided.
        parent_description : str
            What the parent generation tried (its <DESCRIPTION>).
            Stored in wiki pages for richer context.
        per_budget_scores : dict or None
            Per-budget GMV scores, e.g.
            ``{"1.5k": 23.8, "2.0k": 32.7, "2.5k": 35.6, "3.0k+": 41.8}``.
        parent_per_budget_scores : dict or None
            Parent generation's per-budget scores for delta analysis.
        core_insight : str
            The innovation introduced by this generation (from
            ``blueprint.design.core_insight``).  Distinct from
            *description* which describes the full algorithm.
        """
        # Use parent_score for improvement judgement; fall back to baseline
        if parent_score is None:
            parent_score = baseline_score
        if not description and not error_msg:
            return

        # ── Step 1: Analysis ─────────────────────────────────────
        # Note: _ingest_count is bumped only AFTER step 1 succeeds, so
        # that LLM-analysis failures do NOT prematurely trigger a
        # periodic overview rewrite (which depends on
        # _ingest_count % _OVERVIEW_REWRITE_INTERVAL == 0).
        existing_overview = self._read_page(_OVERVIEW_FILE) or ""

        # Collect existing pattern names for cross-referencing
        effective_pages = self._list_pages(_EFFECTIVE_DIR)
        failure_pages = self._list_pages(_FAILURE_DIR)
        operator_pages = self._list_pages(_OPERATOR_DIR)

        experiment_data = self._format_experiment_data(
            generation, score, baseline_score, description,
            error_msg, blueprint_diff_summary, parent_generation,
            parent_score, parent_description,
            per_budget_scores=per_budget_scores,
            parent_per_budget_scores=parent_per_budget_scores,
            core_insight=core_insight,
        )

        analysis = self._step1_analyse(
            experiment_data, existing_overview,
            effective_pages, failure_pages, operator_pages,
            generation=generation,
        )

        if not analysis:
            logger.warning(
                "Wiki ingest step 1 failed for gen %d; skipping",
                generation,
            )
            return

        # Step 1 succeeded — count this as a real ingest.
        self._ingest_count += 1

        # ── Step 2: Wiki Update ──────────────────────────────────
        self._step2_update_wiki(
            generation, score, baseline_score,
            analysis, existing_overview,
            parent_score,
            description=description,
            parent_description=parent_description,
            parent_generation=parent_generation,
            per_budget_scores=per_budget_scores,
            core_insight=core_insight,
        )

        logger.info(
            "Wiki ingest complete for gen %d (score=%.1f, pages=%d/%d/%d)",
            generation, score,
            len(self._list_pages(_EFFECTIVE_DIR)),
            len(self._list_pages(_FAILURE_DIR)),
            len(self._list_pages(_OPERATOR_DIR)),
        )

    def _format_experiment_data(
        self,
        generation: int,
        score: float,
        baseline_score: float,
        description: str,
        error_msg: str,
        blueprint_diff_summary: str,
        parent_generation: Optional[int],
        parent_score: Optional[float] = None,
        parent_description: str = "",
        per_budget_scores: Optional[Dict[str, float]] = None,
        parent_per_budget_scores: Optional[Dict[str, float]] = None,
        core_insight: str = "",
    ) -> str:
        """Format the raw experiment data for the analysis LLM.

        The IMPROVED / NO IMPROVEMENT judgement is relative to the
        **parent generation**, not the global best.  An experiment that
        beats its parent is an effective pattern even if it hasn't
        surpassed the all-time best yet.

        When both per_budget_scores and parent_per_budget_scores are
        available, includes a per-budget delta analysis showing which
        specific segments improved or degraded — enabling the wiki to
        attribute architectural changes to specific behavioral effects.
        """
        # Use parent_score for improvement judgement
        reference_score = parent_score if parent_score is not None else baseline_score

        if score <= 0:
            outcome = "FAILED (runtime error)"
        elif self._is_score_better(score, reference_score):
            delta = abs(score - reference_score)
            outcome = (
                f"IMPROVED over parent (score={score:.1f}, "
                f"parent={reference_score:.1f}, "
                f"delta={'−' if not self._higher_is_better else '+'}{delta:.1f}, "
                f"global_best={baseline_score:.1f})"
            )
        else:
            delta = score - reference_score
            outcome = (
                f"NO IMPROVEMENT over parent (score={score:.1f}, "
                f"parent={reference_score:.1f}, "
                f"delta={delta:+.1f}, "
                f"global_best={baseline_score:.1f})"
            )

        lines = [
            f"## Generation {generation} Experiment Report",
        ]
        if not self._higher_is_better:
            lines.append(
                "- **Score Direction**: LOWER is BETTER (metric = MAE / error)"
            )
        lines.extend([
            f"- **Outcome**: {outcome}",
            f"- **Parent**: Gen {parent_generation}" if parent_generation is not None else "",
        ])

        # Per-budget scores breakdown
        if per_budget_scores:
            budget_parts = [
                f"{budget}={gmv:.1f}"
                for budget, gmv in sorted(per_budget_scores.items())
            ]
            lines.append(
                f"- **Per-item evaluation metrics**: {', '.join(budget_parts)}"
            )

        # ── Per-budget delta attribution (parent → child) ──
        if per_budget_scores and parent_per_budget_scores:
            delta_lines = []
            improved_budgets = []
            degraded_budgets = []
            for budget_key in sorted(per_budget_scores.keys()):
                child_val = per_budget_scores.get(budget_key, 0.0)
                parent_val = parent_per_budget_scores.get(budget_key, 0.0)
                if parent_val == 0.0 and child_val == 0.0:
                    continue
                bdelta = child_val - parent_val
                if self._higher_is_better and budget_key != "ExceedRate":
                    is_better = bdelta > 0
                else:
                    is_better = bdelta < 0
                marker = "↑" if is_better else ("↓" if bdelta else "→")
                delta_lines.append(
                    f"  {marker} {budget_key}: {parent_val:.1f} → "
                    f"{child_val:.1f} ({bdelta:+.1f})"
                )
                if is_better:
                    improved_budgets.append((budget_key, bdelta))
                elif bdelta != 0:
                    degraded_budgets.append((budget_key, bdelta))

            if delta_lines:
                lines.append("")
                lines.append("- **Per-item Delta (parent → this)**:")
                lines.extend(delta_lines)
                # Summary attribution
                if improved_budgets and not degraded_budgets:
                    lines.append(
                        f"  → Uniform improvement across "
                        f"{len(improved_budgets)} evaluation items"
                    )
                elif degraded_budgets and not improved_budgets:
                    lines.append(
                        f"  → Uniform degradation across "
                        f"{len(degraded_budgets)} evaluation items"
                    )
                elif improved_budgets and degraded_budgets:
                    imp_keys = [k for k, _ in improved_budgets]
                    deg_keys = [k for k, _ in degraded_budgets]
                    lines.append(
                        f"  → Mixed: improved [{', '.join(imp_keys)}] "
                        f"but degraded [{', '.join(deg_keys)}]"
                    )

        lines.append("")

        # Parent description for context (no truncation)
        if parent_description:
            lines.extend([
                f"### Parent (Gen {parent_generation}) Description",
                parent_description,
                "",
            ])

        # Core insight — what innovation THIS generation introduced
        if core_insight:
            lines.extend([
                f"### Core Insight (Gen {generation})",
                core_insight,
                "",
            ])

        # Full algorithm description
        lines.extend([
            f"### Algorithm Description (Gen {generation})",
            description if description else "(no description)",
            "",
        ])

        if error_msg:
            lines.extend([
                "### Error",
                f"```\n{error_msg}\n```",
                "",
            ])

        if blueprint_diff_summary:
            lines.extend([
                "### Blueprint Changes",
                blueprint_diff_summary,
                "",
            ])

        return "\n".join(line for line in lines if line is not None)

    def _save_wiki_llm_log(
        self,
        filename: str,
        system_msg: str,
        user_msg: str,
        response: str,
    ):
        """Save a wiki LLM interaction to the logs directory."""
        log_dir = os.path.join(self._workspace_dir, "logs", "wiki_llm")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, filename)
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("=== SYSTEM MESSAGE ===\n")
                f.write(system_msg)
                f.write("\n\n=== USER MESSAGE ===\n")
                f.write(user_msg)
                f.write("\n\n=== RESPONSE ===\n")
                f.write(response)
        except Exception as exc:
            logger.debug("Failed to save wiki LLM log %s: %s", filename, exc)

    def _step1_analyse(
        self,
        experiment_data: str,
        existing_overview: str,
        effective_pages: List[str],
        failure_pages: List[str],
        operator_pages: List[str],
        generation: int = 0,
    ) -> Optional[str]:
        """Step 1: LLM analyses the experiment and produces structured output.

        Returns a structured analysis string, or None on failure.
        """
        existing_pages_summary = ""
        if effective_pages or failure_pages or operator_pages:
            parts = []
            if effective_pages:
                parts.append(
                    f"Effective patterns: {', '.join(p.replace('.md','') for p in effective_pages)}"
                )
            if failure_pages:
                parts.append(
                    f"Failure patterns: {', '.join(p.replace('.md','') for p in failure_pages)}"
                )
            if operator_pages:
                parts.append(
                    f"Operator insights: {', '.join(p.replace('.md','') for p in operator_pages)}"
                )
            existing_pages_summary = "\n".join(parts)

        system_msg = WIKI_INGEST_SYSTEM_MSG

        user_msg = (
            WIKI_INGEST_USER_MSG
            .replace("{experiment_data}", experiment_data)
            .replace("{existing_overview}", existing_overview)
            .replace("{existing_pages_summary}", existing_pages_summary)
        )

        try:
            from llm.query import query as llm_query

            response = llm_query(msg=user_msg, system_msg=system_msg)
            self._save_wiki_llm_log(
                f"wiki_ingest_gen{generation}.txt",
                system_msg, user_msg, response or "",
            )
            return response
        except Exception as exc:
            logger.warning("Wiki analysis LLM call failed: %s", exc)
            return None

    def _step2_update_wiki(
        self,
        generation: int,
        score: float,
        baseline_score: float,
        analysis: str,
        existing_overview: str,
        parent_score: Optional[float] = None,
        description: str = "",
        parent_description: str = "",
        parent_generation: Optional[int] = None,
        per_budget_scores: Optional[Dict[str, float]] = None,
        core_insight: str = "",
    ):
        """Step 2: Parse the analysis and update wiki pages."""
        # Use parent_score for outcome labelling; fall back to baseline
        reference_score = parent_score if parent_score is not None else baseline_score

        knowledge_type = self._extract_between(
            analysis, "<KNOWLEDGE_TYPE>", "</KNOWLEDGE_TYPE>"
        )
        page_name = self._extract_between(
            analysis, "<PAGE_NAME>", "</PAGE_NAME>"
        )
        analysis_text = self._extract_between(
            analysis, "<ANALYSIS>", "</ANALYSIS>"
        )
        overview_update = self._extract_between(
            analysis, "<OVERVIEW_UPDATE>", "</OVERVIEW_UPDATE>"
        )
        operator_insight_raw = self._extract_between(
            analysis, "<OPERATOR_INSIGHT>", "</OPERATOR_INSIGHT>"
        )
        if not knowledge_type:
            knowledge_type = "no_new_knowledge"
        knowledge_type = knowledge_type.strip().lower()

        if not page_name:
            page_name = "none"
        page_name = self._sanitise_page_name(page_name)
        written_pages: List[str] = []

        # ── Update primary knowledge page ─────────────────────────
        if knowledge_type != "no_new_knowledge" and page_name != "none" and analysis_text:
            subdir_map = {
                "effective_pattern": _EFFECTIVE_DIR,
                "failure_pattern": _FAILURE_DIR,
                "operator_insight": _OPERATOR_DIR,
            }
            subdir = subdir_map.get(knowledge_type)
            if subdir:
                written_path = self._write_knowledge_page(
                    subdir, page_name, generation, score,
                    reference_score, knowledge_type, analysis_text,
                    description=description,
                    parent_description=parent_description,
                    parent_generation=parent_generation,
                    per_budget_scores=per_budget_scores,
                    core_insight=core_insight,
                    normalise_links=False,
                )
                if written_path:
                    written_pages.append(written_path)

        # ── Write operator insight (independent of primary type) ──
        if operator_insight_raw and operator_insight_raw.strip().lower() != "none":
            written_path = self._write_operator_insight_from_raw(
                operator_insight_raw, generation, score, reference_score,
                normalise_links=False,
            )
            if written_path:
                written_pages.append(written_path)

        # Resolve references after every page in this response exists.
        for written_path in dict.fromkeys(written_pages):
            content = self._read_page(written_path)
            if content is not None:
                normalised = self._normalise_wikilinks(content)
                if normalised != content:
                    self._write_page(written_path, normalised)

        # ── Update overview (bootstrap-only) ─────────────────────
        # The per-ingest overview update is ONLY used to bootstrap the
        # placeholder overview ("No experiments have been ingested
        # yet.") into a minimal real overview.  Once an LLM-rewritten
        # overview exists, we MUST NOT blindly append a "- ..." bullet
        # to its tail — doing so corrupts the structured 8-section
        # layout (the bullet ends up after Promising Directions,
        # breaking section ordering for the next incremental rewrite).
        # Subsequent updates are handled exclusively by the periodic
        # _rewrite_overview() pipeline below.
        if (
            overview_update
            and existing_overview
            and "No experiments have been ingested" in existing_overview
        ):
            overview_update = overview_update.strip()
            new_overview = (
                "# Evolution Overview\n\n"
                "## Experiment Timeline\n\n"
                f"- {overview_update}\n"
            )
            new_overview = self._normalise_wikilinks(new_overview)
            self._write_page(_OVERVIEW_FILE, new_overview)
            # Save snapshot for visualization history
            self._write_page(
                f"overview_gen{generation}.md", new_overview,
            )

        # ── Append to log.md ─────────────────────────────────────
        self._append_log(
            generation, score, parent_score,
            knowledge_type, page_name,
            operator_insight_raw,
        )

        # ── Periodic full overview rewrite ────────────────────────
        if self._ingest_count % _OVERVIEW_REWRITE_INTERVAL == 0:
            self._rewrite_overview(meta_summary=self._meta_summary_cache)

    # ── Helper: write a knowledge page ────────────────────────────

    def _write_knowledge_page(
        self,
        subdir: str,
        page_name: str,
        generation: int,
        score: float,
        reference_score: float,
        knowledge_type: str,
        analysis_text: str,
        description: str = "",
        parent_description: str = "",
        parent_generation: Optional[int] = None,
        per_budget_scores: Optional[Dict[str, float]] = None,
        core_insight: str = "",
        theme: Optional[str] = None,
        normalise_links: bool = True,
    ) -> str:
        """Create or append to a knowledge page.

        New pages are written to ``temp/{subdir}`` so that
        ``_collect_new_knowledge`` can pick them up.  When an existing
        page with the same name already exists in the *permanent*
        directory, the update is appended there (the page is already
        compiled into the overview).
        """
        permanent_path = os.path.join(subdir, f"{page_name}.md")
        temp_path = os.path.join(
            _TEMP_DIR, subdir, f"{page_name}.md"
        )

        # Check permanent dir first (without temp fallback), then temp
        perm_full = os.path.join(self._wiki_dir, permanent_path)
        temp_full = os.path.join(self._wiki_dir, temp_path)
        if os.path.exists(perm_full):
            existing_content = self._read_page(permanent_path)
            write_path = permanent_path
        elif os.path.exists(temp_full):
            existing_content = self._read_page(temp_path)
            write_path = temp_path
        else:
            existing_content = None
            write_path = None

        if existing_content:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
            update_header = (
                f"### Update (Gen {generation}, "
                f"score={score:.1f}, parent={reference_score:.1f}, "
                f"delta={score - reference_score:+.1f}, {timestamp})"
            )
            updated = (
                f"{existing_content.rstrip()}\n\n"
                f"{update_header}\n\n"
                f"{analysis_text.strip()}\n"
            )
            self._write_page(
                write_path,
                self._normalise_wikilinks(updated, page_name) if normalise_links else updated,
            )
            logger.info(
                "Updated wiki page: %s (gen %d)", write_path, generation
            )
        else:
            # New page → write to temp/
            write_path = temp_path
            delta = score - reference_score
            if self._is_score_better(score, reference_score):
                outcome_label = "improved"
                outcome_detail = (
                    f"IMPROVED over parent "
                    f"(score={score:.1f} vs parent={reference_score:.1f}, "
                    f"delta={'−' if not self._higher_is_better else '+'}{abs(delta):.1f})"
                )
            elif score <= 0:
                outcome_label = "failed"
                outcome_detail = (
                    f"FAILED (score={score:.1f}, "
                    f"parent={reference_score:.1f})"
                )
            else:
                outcome_label = "no improvement"
                outcome_detail = (
                    f"NO IMPROVEMENT over parent "
                    f"(score={score:.1f} vs parent={reference_score:.1f}, "
                    f"delta={delta:+.1f})"
                )
            timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
            title = page_name.replace("_", " ").title()
            frontmatter = self._build_frontmatter(
                title=title,
                page_type=knowledge_type,
                generation=generation,
                score=score,
                outcome=outcome_label,
                created=timestamp,
                sources=[f"gen_{generation}/gen_meta.json"],
                theme=theme,
            )

            # Compact context: one-line metadata + core insight only
            budget_str = ""
            if per_budget_scores:
                budget_parts = [
                    f"{budget}={gmv:.1f}"
                    for budget, gmv in sorted(per_budget_scores.items())
                ]
                budget_str = f" | {', '.join(budget_parts)}"

            parent_ref = (
                f"parent=Gen {parent_generation} ({reference_score:.1f})"
                if parent_generation is not None
                else f"parent={reference_score:.1f}"
            )

            new_content = (
                f"{frontmatter}"
                f"# {title}\n\n"
                f"Gen {generation} | {outcome_detail}{budget_str} | "
                f"{parent_ref}\n\n"
                f"{analysis_text.strip()}\n"
            )
            self._write_page(
                write_path,
                self._normalise_wikilinks(new_content, page_name) if normalise_links else new_content,
            )
            logger.info(
                "Created wiki page: %s (gen %d)", temp_path, generation
            )

        # Index and gen-mapping always use the permanent path
        self._update_index(page_name, subdir, knowledge_type)
        self._register_page_for_generation(generation, permanent_path)
        return write_path

    def _normalise_wikilinks(self, content: str, current_page: str = "") -> str:
        """Keep existing page links and preserve unresolved labels as text."""
        import re

        page_ids = set()
        page_names = {current_page} if current_page else set()
        for root, _dirs, files in os.walk(self._wiki_dir):
            for filename in files:
                if not filename.endswith(".md"):
                    continue
                relative = os.path.relpath(os.path.join(root, filename), self._wiki_dir)
                page_id = relative.replace("\\", "/")[:-3]
                page_ids.add(page_id)
                if page_id.startswith(_TEMP_DIR + "/"):
                    page_ids.add(page_id[len(_TEMP_DIR) + 1:])
                page_names.add(page_id.rsplit("/", 1)[-1])

        unresolved = set()

        def replace(match):
            target = match.group(1).strip()
            label = match.group(2)
            if target in page_ids or self._sanitise_page_name(target) in page_names:
                if target.startswith(_TEMP_DIR + "/"):
                    target = target[len(_TEMP_DIR) + 1:]
                    return "[[" + target + ("|" + label if label else "") + "]]"
                return match.group(0)
            unresolved.add(target)
            return label if label else target

        result = re.sub(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", replace, content)
        if unresolved:
            logger.warning("Converted unresolved Wiki links to plain text: %s", ", ".join(sorted(unresolved)))
        return result

    # ── Helper: parse and write operator insight ──────────────────

    def _write_operator_insight_from_raw(
        self,
        raw_text: str,
        generation: int,
        score: float,
        reference_score: float,
        normalise_links: bool = True,
    ) -> Optional[str]:
        """Parse <OPERATOR_INSIGHT> block and write to operator_insights/.

        Expected format:
            page_name_in_snake_case
            Description sentences...
        """
        lines = raw_text.strip().splitlines()
        if not lines:
            return
        insight_page_name = self._sanitise_page_name(lines[0])
        if insight_page_name == "none" or not insight_page_name:
            return
        insight_text = "\n".join(lines[1:]).strip()
        if not insight_text:
            insight_text = raw_text.strip()

        return self._write_knowledge_page(
            _OPERATOR_DIR, insight_page_name, generation, score,
            reference_score, "operator_insight", insight_text,
            normalise_links=normalise_links,
        )

    # ── Helper: sanitise page name ────────────────────────────────

    @staticmethod
    def _sanitise_page_name(raw_name: str) -> str:
        """Normalise and sanitise a page name to safe snake_case."""
        name = raw_name.strip().lower().replace(" ", "_")
        return "".join(c for c in name if c.isalnum() or c == "_")

    # ── Literature ingest (Web Search → Wiki) ────────────────────

    def ingest_literature(
        self,
        generation: int,
        papers: Optional[List[Dict]] = None,
        paper_analyses: Optional[List[Dict[str, str]]] = None,
        directions: Optional[List[str]] = None,
    ):
        """Ingest web-search results into the wiki as literature pages.

        When ``paper_analyses`` is provided (deep LLM analysis of each
        paper), creates structured wiki pages with motivation, core
        innovation, method, relevance, and actionable ideas.

        Falls back to legacy direction-based pages when only
        ``directions`` is provided (backward compatibility).

        Parameters
        ----------
        generation : int
            The generation that triggered the web search.
        papers : list of dict, optional
            Raw paper metadata (title, authors, year, url, abstract).
        paper_analyses : list of dict, optional
            Deep LLM analyses from ``analyse_papers_with_llm``.
            Each dict has keys: title, motivation, core_innovation,
            method, relevance, actionable_ideas.
        directions : list of str, optional
            Legacy: simple direction strings (backward compat).
        """
        timestamp = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        ingested_count = 0

        # ── New path: deep LLM-analysed literature pages ──
        import re
        if paper_analyses:
            for idx, analysis in enumerate(paper_analyses, 1):
                title = analysis.get("title", f"paper_{idx}")
                # Derive page name from paper title
                raw_name = re.sub(
                    r"[^a-zA-Z0-9\s]", "", title.lower()
                )
                page_name = self._sanitise_page_name(raw_name[:60])
                if not page_name or len(page_name) < 5:
                    page_name = f"literature_gen{generation}_{idx}"

                permanent_path = os.path.join(
                    _LITERATURE_DIR, f"{page_name}.md"
                )
                temp_path = os.path.join(
                    _TEMP_DIR, _LITERATURE_DIR, f"{page_name}.md"
                )
                # Skip if already exists in permanent or temp
                if self._read_page(permanent_path) or self._read_page(temp_path):
                    continue

                # Build related wiki page links
                search_text = (
                    f"{analysis.get('relevance', '')} "
                    f"{analysis.get('actionable_ideas', '')}"
                )
                related_refs = self._find_related_pages(search_text)
                related_section = ""
                if related_refs:
                    ref_links = ", ".join(
                        f"[[{r}]]" for r in related_refs[:5]
                    )
                    related_section = (
                        f"\n## Related Wiki Pages\n\n{ref_links}\n"
                    )

                frontmatter = self._build_frontmatter(
                    title=title,
                    page_type="literature",
                    generation=generation,
                    score=0.0,
                    outcome="web_search_analysed",
                    created=timestamp,
                    sources=[f"web_search_gen{generation}"],
                )

                authors = analysis.get("authors", "")
                year = analysis.get("year", "?")
                url = analysis.get("url", "")

                # Compact format: metadata on one line, then only
                # the high-value sections (core innovation, relevance,
                # actionable ideas).  Motivation and method details are
                # omitted to keep pages dense and prompt-friendly.
                meta_line = f"{authors} ({year})"
                if url:
                    meta_line += f" — {url}"

                content = (
                    f"{frontmatter}"
                    f"# {title}\n\n"
                    f"{meta_line}\n\n"
                )

                core_innovation = analysis.get("core_innovation", "")
                if core_innovation:
                    content += (
                        f"**Core Innovation**: {core_innovation}\n\n"
                    )

                relevance = analysis.get("relevance", "")
                if relevance:
                    content += (
                        f"**Relevance**: {relevance}\n\n"
                    )

                actionable_ideas = analysis.get("actionable_ideas", "")
                if actionable_ideas:
                    content += (
                        f"**Actionable Ideas**: {actionable_ideas}\n\n"
                    )

                if related_section:
                    content += related_section

                # Write to temp/ for overview rewrite pickup
                self._write_page(temp_path, content)
                self._update_index(
                    page_name, _LITERATURE_DIR, "literature"
                )
                self._register_page_for_generation(
                    generation, permanent_path
                )
                ingested_count += 1

        # ── Legacy path: direction-based pages (backward compat) ──
        elif directions:
            paper_refs: Dict[str, Dict] = {}
            if papers:
                for paper in papers:
                    paper_title = paper.get("title", "")
                    if paper_title:
                        paper_refs[paper_title.lower()[:60]] = paper

            for idx, direction in enumerate(directions, 1):
                raw_name = direction[:80].split(".")[0].split(",")[0]
                raw_name = re.sub(r"^\[.*?\]\s*", "", raw_name)
                page_name = self._sanitise_page_name(raw_name[:60])
                if not page_name or len(page_name) < 5:
                    page_name = f"literature_gen{generation}_{idx}"

                permanent_path = os.path.join(
                    _LITERATURE_DIR, f"{page_name}.md"
                )
                temp_lit_path = os.path.join(
                    _TEMP_DIR, _LITERATURE_DIR, f"{page_name}.md"
                )
                if self._read_page(permanent_path) or self._read_page(temp_lit_path):
                    continue

                paper_section = ""
                for key, paper in paper_refs.items():
                    if key[:30] in direction.lower()[:200]:
                        authors = ", ".join(
                            paper.get("authors", [])[:3]
                        )
                        if len(paper.get("authors", [])) > 3:
                            authors += " et al."
                        paper_section = (
                            f"\n## Source Paper\n\n"
                            f"- **Title**: {paper.get('title', 'N/A')}\n"
                            f"- **Authors**: {authors}\n"
                            f"- **Year**: {paper.get('year', 'N/A')}\n"
                            f"- **URL**: {paper.get('url', 'N/A')}\n"
                        )
                        break

                related_refs = self._find_related_pages(direction)
                related_section = ""
                if related_refs:
                    ref_links = ", ".join(
                        f"[[{r}]]" for r in related_refs[:3]
                    )
                    related_section = (
                        f"\n## Related Wiki Pages\n\n{ref_links}\n"
                    )

                frontmatter = self._build_frontmatter(
                    title=page_name.replace("_", " ").title(),
                    page_type="literature",
                    generation=generation,
                    score=0.0,
                    outcome="web_search",
                    created=timestamp,
                    sources=[f"web_search_gen{generation}"],
                )

                content = (
                    f"{frontmatter}"
                    f"# {page_name.replace('_', ' ').title()}\n\n"
                    f"## Direction\n\n"
                    f"{direction}\n"
                    f"{paper_section}"
                    f"{related_section}"
                )
                self._write_page(temp_lit_path, content)
                self._update_index(
                    page_name, _LITERATURE_DIR, "literature"
                )
                self._register_page_for_generation(
                    generation, permanent_path
                )
                ingested_count += 1

        if ingested_count > 0:
            logger.info(
                "Ingested %d literature pages into wiki (gen %d)",
                ingested_count, generation,
            )

    def _find_related_pages(self, text: str) -> List[str]:
        """Find existing wiki pages whose names appear in the given text.

        Returns a list of page names (without .md) that are mentioned
        or keyword-matched in ``text``.
        """
        import re
        text_lower = text.lower()
        text_words = set(re.findall(r"[a-z]{4,}", text_lower))
        related = []

        for subdir in (
            _EFFECTIVE_DIR, _FAILURE_DIR, _OPERATOR_DIR,
            os.path.join(_TEMP_DIR, _EFFECTIVE_DIR),
            os.path.join(_TEMP_DIR, _FAILURE_DIR),
            os.path.join(_TEMP_DIR, _OPERATOR_DIR),
        ):
            for page_file in self._list_pages(subdir):
                page_name = page_file.replace(".md", "")
                page_words = set(page_name.split("_"))
                # At least 2 meaningful words in common
                overlap = len(text_words & page_words)
                if overlap >= 2:
                    related.append(page_name)

        return related

    # ── YAML frontmatter ─────────────────────────────────────────

    @staticmethod
    def _build_frontmatter(
        title: str,
        page_type: str,
        generation: int,
        score: float,
        outcome: str,
        created: str,
        sources: Optional[List[str]] = None,
        theme: Optional[str] = None,
    ) -> str:
        """Build a YAML frontmatter block for a wiki page.

        This follows the Karpathy LLM Wiki pattern where every wiki
        page carries structured metadata in YAML frontmatter.

        Parameters
        ----------
        theme : str or None
            High-level exploration theme label (e.g.
            ``"film_conditioning"``, ``"token_pruning"``).  When
            provided, stored in frontmatter so that exploration
            balance statistics can be computed by scanning wiki
            pages rather than relying on hard-coded keyword
            classification.
        """
        sources_str = ""
        if sources:
            items = ", ".join(f'"{s}"' for s in sources)
            sources_str = f"sources: [{items}]\n"

        theme_str = ""
        if theme:
            theme_str = f"theme: {theme}\n"

        return (
            f"---\n"
            f"title: \"{title}\"\n"
            f"type: {page_type.replace('_', ' ')}\n"
            f"generation: {generation}\n"
            f"score: {score:.1f}\n"
            f"outcome: {outcome}\n"
            f"created: {created}\n"
            f"{sources_str}"
            f"{theme_str}"
            f"---\n\n"
        )

    # ── log.md — chronological ingest history ─────────────────────

    def _append_log(
        self,
        generation: int,
        score: float,
        parent_score: Optional[float],
        knowledge_type: str,
        page_name: str,
        operator_insight_raw: Optional[str] = None,
    ):
        """Append an entry to log.md for this ingest operation.

        Each row captures: timestamp, generation, score, parent score,
        primary action (knowledge_type + page_name), and any secondary
        actions (operator insight).
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        parent_str = f"{parent_score:.1f}" if parent_score is not None else "—"

        # Primary action
        if knowledge_type == "no_new_knowledge":
            action = "no_new_knowledge"
            page_ref = "—"
        else:
            action = knowledge_type
            page_ref = f"[[{page_name}]]"

        log_line = (
            f"| {timestamp} | {generation} | {score:.1f} "
            f"| {parent_str} | {action} | {page_ref} |\n"
        )

        # Secondary actions (operator insight)
        if operator_insight_raw and operator_insight_raw.strip().lower() != "none":
            first_line = operator_insight_raw.strip().splitlines()[0]
            op_name = self._sanitise_page_name(first_line)
            if op_name and op_name != "none":
                log_line += (
                    f"| {timestamp} | {generation} | {score:.1f} "
                    f"| {parent_str} | operator_insight | [[{op_name}]] |\n"
                )

        existing_log = self._read_page(_LOG_FILE) or ""
        self._write_page(_LOG_FILE, existing_log + log_line)

    # ── Lint — wiki health check ──────────────────────────────────

    def lint(self) -> List[Dict[str, str]]:
        """Check wiki health and return a list of issues.

        Detects:
        - Dead wikilinks (references to non-existent pages)
        - Orphan pages (pages not referenced by any other page)
        - Pages missing YAML frontmatter
        - Empty subdirectories

        Returns a list of dicts with keys: severity, category, message.
        """
        import re

        issues: List[Dict[str, str]] = []
        wikilink_pattern = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")

        # Collect all page IDs and their content
        all_pages: Dict[str, str] = {}
        for root, _dirs, files in os.walk(self._wiki_dir):
            for filename in files:
                if not filename.endswith(".md"):
                    continue
                filepath = os.path.join(root, filename)
                relative = os.path.relpath(filepath, self._wiki_dir)
                page_id = relative.replace("\\", "/").replace(".md", "")
                try:
                    with open(filepath, "r", encoding="utf-8") as fh:
                        all_pages[page_id] = fh.read()
                except IOError:
                    continue

        page_id_set = set(all_pages.keys())
        basename_set = {pid.rsplit("/", 1)[-1] for pid in page_id_set}

        # Track which pages are referenced
        referenced_pages: set = set()
        referenced_pages.update(["overview", "index", "log", "framework_rules"])

        for page_id, content in all_pages.items():
            # Check frontmatter
            if not content.startswith("---"):
                # Skip system pages (index, log, overview)
                if page_id not in ("index", "log", "overview", "framework_rules"):
                    issues.append({
                        "severity": "warning",
                        "category": "missing_frontmatter",
                        "message": f"Page '{page_id}' has no YAML frontmatter",
                    })

            # Check wikilinks
            for match in wikilink_pattern.finditer(content):
                link_target = match.group(1).strip()
                # Resolve link
                resolved = False
                if link_target in page_id_set:
                    resolved = True
                    referenced_pages.add(link_target)
                else:
                    # Try basename match
                    clean = link_target.lower().replace(" ", "_")
                    clean = "".join(
                        c for c in clean if c.isalnum() or c == "_"
                    )
                    for pid in page_id_set:
                        basename = pid.rsplit("/", 1)[-1]
                        if basename == clean or pid == clean:
                            resolved = True
                            referenced_pages.add(pid)
                            break

                if not resolved:
                    issues.append({
                        "severity": "error",
                        "category": "dead_wikilink",
                        "message": (
                            f"Dead wikilink [[{link_target}]] "
                            f"in page '{page_id}'"
                        ),
                    })

        # Check for orphan pages
        for page_id in page_id_set:
            if page_id not in referenced_pages:
                issues.append({
                    "severity": "info",
                    "category": "orphan_page",
                    "message": (
                        f"Orphan page '{page_id}' — not referenced "
                        f"by any other page"
                    ),
                })

        # Check for empty subdirectories
        for subdir in (_EFFECTIVE_DIR, _FAILURE_DIR, _OPERATOR_DIR):
            pages = self._list_pages(subdir)
            if not pages:
                issues.append({
                    "severity": "info",
                    "category": "empty_directory",
                    "message": f"Directory '{subdir}/' has no pages",
                })

        if issues:
            logger.info(
                "Wiki lint found %d issues (%d errors, %d warnings)",
                len(issues),
                sum(1 for i in issues if i["severity"] == "error"),
                sum(1 for i in issues if i["severity"] == "warning"),
            )
        else:
            logger.info("Wiki lint: no issues found ✓")

        return issues

    def _update_index(self, page_name: str, subdir: str, knowledge_type: str):
        """Add a new page to index.md if not already listed."""
        index_content = self._read_page(_INDEX_FILE) or ""
        page_ref = f"[[{subdir}/{page_name}]]"
        if page_ref in index_content:
            return  # Already indexed

        type_label = knowledge_type.replace("_", " ").title()
        section_header = f"## {type_label}s"

        if section_header in index_content:
            # Insert under existing section
            insert_pos = index_content.index(section_header) + len(section_header)
            # Find end of section header line
            newline_pos = index_content.find("\n", insert_pos)
            if newline_pos == -1:
                newline_pos = len(index_content)
            index_content = (
                index_content[:newline_pos]
                + f"\n- {page_ref} — {page_name.replace('_', ' ')}"
                + index_content[newline_pos:]
            )
        else:
            # Add new section
            index_content += (
                f"\n{section_header}\n\n"
                f"- {page_ref} — {page_name.replace('_', ' ')}\n"
            )

        self._write_page(_INDEX_FILE, index_content)

    def update_exploration_stats(
        self,
        generation_insights: List[Dict[str, Any]],
    ):
        """Receive per-generation insight data for exploration analysis.

        The evolve runner collects each generation's ``core_insight``,
        ``description``, and ``score`` and passes them here.  The wiki
        stores this raw data and formats it for the overview-rewrite
        LLM, which performs global theme clustering — no hard-coded
        keyword classification needed.

        Parameters
        ----------
        generation_insights : list of dict
            Each dict has keys ``gen`` (int), ``score`` (float),
            ``core_insight`` (str), ``description`` (str),
            ``parent`` (int or None).
        """
        self._exploration_stats = list(generation_insights)

    # ── Theme clustering & concentration scoring ─────────────────

    def _cluster_themes(self) -> Optional[Dict[str, List[int]]]:
        """Call LLM to cluster generations into exploration themes.

        Returns a dict mapping theme_name → list of generation numbers,
        or None if clustering fails (too few entries, LLM error, etc.).
        The result is cached in ``_last_theme_clusters`` for use by
        ``_format_exploration_stats``.
        """
        if not self._exploration_stats or len(self._exploration_stats) < 3:
            return None

        # Build generation entries text for the clustering prompt
        entry_lines = []
        for entry in self._exploration_stats:
            gen = entry.get("gen", "?")
            score = entry.get("score", 0)
            core_insight = entry.get("core_insight", "N/A")
            parent = entry.get("parent", "?")
            line = (
                f"- Gen {gen} (score={score:.1f}, parent={parent}): "
                f"{core_insight}"
            )
            fingerprint = entry.get("structural_fingerprint", "")
            if fingerprint:
                line += f"\n  Structure: {fingerprint}"
            entry_lines.append(line)
        generation_entries_text = "\n".join(entry_lines)

        user_msg = WIKI_CLUSTER_THEMES_USER_MSG.replace(
            "{generation_entries}", generation_entries_text
        )

        try:
            from llm.query import query as llm_query

            raw_response = llm_query(
                msg=user_msg,
                system_msg=WIKI_CLUSTER_THEMES_SYSTEM_MSG,
            )
            self._save_wiki_llm_log(
                "theme_clustering.txt",
                WIKI_CLUSTER_THEMES_SYSTEM_MSG,
                user_msg,
                raw_response or "(empty)",
            )
            if not raw_response:
                logger.warning("Theme clustering: LLM returned empty response")
                return None

            # Extract JSON from response (handle possible markdown fences)
            cleaned = raw_response.strip()
            if cleaned.startswith("```"):
                # Strip markdown code fences
                lines = cleaned.splitlines()
                lines = [
                    line for line in lines
                    if not line.strip().startswith("```")
                ]
                cleaned = "\n".join(lines).strip()

            parsed = json.loads(cleaned)
            themes = parsed.get("themes", {})

            if not isinstance(themes, dict):
                logger.warning(
                    "Theme clustering: 'themes' is not a dict: %s",
                    type(themes).__name__,
                )
                return None

            # Validate: accept both old format (list) and new format
            # (dict with "generations" + "description").
            validated: Dict[str, List[int]] = {}
            descriptions: Dict[str, str] = {}
            for theme_name, value in themes.items():
                name = str(theme_name)
                if isinstance(value, dict):
                    gen_list = value.get("generations", [])
                    if isinstance(gen_list, list):
                        validated[name] = [int(g) for g in gen_list]
                    desc = value.get("description", "")
                    if desc:
                        descriptions[name] = str(desc)
                elif isinstance(value, list):
                    validated[name] = [int(g) for g in value]

            if not validated:
                return None

            self._last_theme_clusters = validated
            self._last_theme_descriptions = descriptions
            logger.info(
                "Theme clustering: %d themes, %d generations assigned",
                len(validated),
                sum(len(v) for v in validated.values()),
            )
            return validated

        except json.JSONDecodeError as exc:
            logger.warning(
                "Theme clustering: failed to parse JSON: %s", exc,
            )
            # Clear stale cache so fallback path is used
            self._last_theme_clusters = None
            return None
        except Exception as exc:
            logger.warning(
                "Theme clustering: LLM call failed: %s", exc,
            )
            # Clear stale cache so fallback path is used
            self._last_theme_clusters = None
            return None

    @staticmethod
    def _compute_concentration_score(
        theme_clusters: Dict[str, List[int]],
    ) -> Tuple[float, str]:
        """Compute Shannon-entropy-based concentration score.

        Returns
        -------
        concentration : float
            0.0 = perfectly uniform, 1.0 = all in one theme.
        severity : str
            "none" | "light" | "severe"
        """
        counts = [len(gens) for gens in theme_clusters.values() if gens]
        total = sum(counts)

        if total == 0:
            return 0.0, "none"

        # Only one theme means everything is concentrated in a single cluster
        if len(counts) <= 1:
            return 1.0, "severe"

        # Shannon entropy of actual distribution
        entropy_actual = 0.0
        for count in counts:
            if count > 0:
                proportion = count / total
                entropy_actual -= proportion * math.log2(proportion)

        # Maximum entropy (uniform distribution)
        entropy_uniform = math.log2(len(counts))

        if entropy_uniform == 0:
            return 0.0, "none"

        concentration = 1.0 - entropy_actual / entropy_uniform

        if concentration > 0.12:
            severity = "severe"
        elif concentration > 0.09:
            severity = "light"
        else:
            severity = "none"

        return round(concentration, 3), severity

    def _format_theme_summary(
        self,
        theme_clusters: Dict[str, List[int]],
        stats: List[Dict[str, Any]],
        concentration: float,
        severity: str,
    ) -> str:
        """Format pre-computed theme clustering results for the prompt.

        Produces a compact table showing per-theme statistics plus
        the concentration score, so the LLM does not need to compute
        any math — it only interprets and acts on the results.
        """
        # Build a gen → score lookup
        gen_scores: Dict[int, float] = {}
        for entry in stats:
            gen_scores[int(entry.get("gen", -1))] = float(
                entry.get("score", 0)
            )

        total_attempts = sum(len(g) for g in theme_clusters.values())

        descriptions = self._last_theme_descriptions

        lines = [
            "",
            "## Pre-Computed Theme Clustering & Concentration Analysis",
            "",
            f"**Total non-seed generations: {total_attempts}**",
            f"**Concentration Score: {concentration:.3f}** "
            f"(0=uniform, 1=all-in-one) — Severity: **{severity.upper()}**",
            "",
            "| Theme | Description | Attempts | Share | Avg Score | Best Score |",
            "|-------|-------------|----------|-------|-----------|------------|",
        ]

        # Sort themes by attempt count descending
        sorted_themes = sorted(
            theme_clusters.items(),
            key=lambda item: len(item[1]),
            reverse=True,
        )

        for theme_name, gen_list in sorted_themes:
            scores = [gen_scores.get(g, 0.0) for g in gen_list]
            attempts = len(gen_list)
            share = attempts / total_attempts * 100 if total_attempts else 0
            avg_score = sum(scores) / len(scores) if scores else 0
            nonzero = [s for s in scores if s > 0]
            if nonzero:
                best_score = min(nonzero) if not self._higher_is_better else max(nonzero)
            else:
                best_score = 0
            desc = descriptions.get(theme_name, "")
            lines.append(
                f"| {theme_name} | {desc} | {attempts} | {share:.0f}% "
                f"| {avg_score:.1f} | {best_score:.1f} |"
            )

        lines.append(f"| **Total** | | **{total_attempts}** | 100% | | |")
        lines.append("")

        return "\n".join(lines)

    def _format_exploration_stats(self, incremental: bool = False) -> str:
        """Format exploration stats for the overview-rewrite LLM.

        When pre-computed theme clustering is available (via
        ``_cluster_themes``), the output contains a ready-made theme
        table with concentration score — the LLM only needs to
        interpret and incorporate it, not compute anything.

        Falls back to the raw per-generation listing when clustering
        is unavailable (too few entries or LLM failure).

        In incremental mode, the new (un-compiled) raw entries are
        also appended so the LLM can update the theme table.

        Parameters
        ----------
        incremental : bool
            When True, only include generations newer than
            ``_last_rewrite_max_gen`` in the raw listing.
            When False (first rewrite or full mode), all generations
            are included in the raw listing.

        Returns an empty string if no data is available.
        """
        if not self._exploration_stats:
            return ""

        total_non_seed = len(self._exploration_stats)

        # ── Pre-computed theme summary (preferred path) ──
        if self._last_theme_clusters:
            concentration, severity = self._compute_concentration_score(
                self._last_theme_clusters
            )
            theme_summary = self._format_theme_summary(
                self._last_theme_clusters,
                self._exploration_stats,
                concentration,
                severity,
            )

            lines = [
                "",
                WIKI_EXPLORATION_STATS_HEADER,
                theme_summary,
            ]

            # In incremental mode, also append new raw entries
            if incremental:
                cutoff = self._last_rewrite_max_gen
                new_entries = [
                    e for e in self._exploration_stats
                    if int(e.get("gen", -1)) > cutoff
                ]
                if new_entries:
                    lines.append("### New Generations (since last rewrite)")
                    lines.append("")
                    for entry in new_entries:
                        gen = entry.get("gen", "?")
                        score = entry.get("score", 0)
                        core_insight = entry.get("core_insight", "N/A")
                        parent = entry.get("parent", "?")
                        parent_score = entry.get("parent_score")
                        if parent_score is not None and parent_score > 0:
                            delta = score - parent_score
                            delta_str = f", Δ={delta:+.1f}"
                        else:
                            delta_str = ""
                        line = (
                            f"- **Gen {gen}** (score={score:.1f}, "
                            f"parent={parent}{delta_str}): {core_insight}"
                        )
                        fp = entry.get("structural_fingerprint", "")
                        if fp:
                            line += f"\n  Structure: {fp}"
                        lines.append(line)
                    lines.append("")

            return "\n".join(lines)

        # ── Fallback: raw per-generation listing ──
        if incremental:
            cutoff = self._last_rewrite_max_gen
            entries = [
                e for e in self._exploration_stats
                if int(e.get("gen", -1)) > cutoff
            ]
        else:
            entries = self._exploration_stats

        if not entries:
            return ""

        lines = [
            "",
            WIKI_EXPLORATION_STATS_HEADER,
            "",
        ]
        lines.append(
            f"**Total non-seed generations: {total_non_seed}.**"
            f" Exploration Balance Total MUST equal {total_non_seed}."
        )
        lines.append("")

        for entry in entries:
            gen = entry.get("gen", "?")
            score = entry.get("score", 0)
            core_insight = entry.get("core_insight", "N/A")
            parent = entry.get("parent", "?")
            line = (
                f"- **Gen {gen}** (score={score:.1f}, parent={parent}): "
                f"{core_insight}"
            )
            fp = entry.get("structural_fingerprint", "")
            if fp:
                line += f"\n  Structure: {fp}"
            lines.append(line)

        lines.append("")
        return "\n".join(lines)

    def _rewrite_overview(self, meta_summary: str = ""):
        """Periodically rewrite the overview using LLM.

        Uses **incremental mode** when an existing overview is available
        and new pages have been added since the last rewrite — only the
        new knowledge pages are sent to the LLM alongside the current
        overview.  This keeps the prompt size bounded regardless of
        how many total wiki pages exist.

        Falls back to **full mode** (collecting all knowledge) for the
        first rewrite or when no incremental pages are found.

        Parameters
        ----------
        meta_summary : str, optional
            Raw meta-summary text from the meta-summariser.  When
            provided, the LLM incorporates its trend analysis into
            the overview, eliminating the need for a separate
            meta-summary injection in prompts.
        """
        existing_overview = self._read_page(_OVERVIEW_FILE) or ""
        has_existing_overview = (
            existing_overview and "Evolution Overview" in existing_overview
        )

        # Decide between incremental and full rewrite.
        # Full mode is ONLY used for the very first rewrite (no overview
        # yet).  All subsequent rewrites use incremental mode so that
        # prompt size stays bounded regardless of total wiki page count.
        #
        # Snapshot temp/ paths BEFORE the LLM call.  _promote_temp_pages
        # will only move files in this snapshot, so pages written by
        # concurrent generations during the long LLM call are NOT
        # silently promoted (they will participate in the next rewrite).
        snapshot_paths = self._snapshot_temp_pages()
        new_knowledge = self._collect_new_knowledge_from_snapshot(
            snapshot_paths
        )

        # Compute the largest gen present in the current exploration
        # stats; we will advance _last_rewrite_max_gen to this value
        # only on a SUCCESSFUL rewrite.
        if self._exploration_stats:
            current_max_gen = max(
                int(e.get("gen", -1)) for e in self._exploration_stats
            )
        else:
            current_max_gen = self._last_rewrite_max_gen

        if not has_existing_overview:
            # First rewrite — need all knowledge to bootstrap overview
            use_incremental = False
            knowledge_text = self._collect_all_knowledge()
            prompt_template = WIKI_REWRITE_OVERVIEW_USER_MSG
            logger.info(
                "Overview rewrite: full mode (first rewrite, "
                "%d chars of knowledge)",
                len(knowledge_text),
            )
            if not knowledge_text:
                return
        elif new_knowledge or meta_summary:
            # Incremental rewrite — only new pages + optional meta-summary
            use_incremental = True
            knowledge_text = new_knowledge or ""
            prompt_template = WIKI_REWRITE_OVERVIEW_INCREMENTAL_USER_MSG
            logger.info(
                "Overview rewrite: incremental mode "
                "(snapshot=%d pages, %d chars of new knowledge, "
                "max_gen %d → %d)",
                len(snapshot_paths),
                len(knowledge_text),
                self._last_rewrite_max_gen,
                current_max_gen,
            )
        else:
            # No new knowledge and no meta-summary — nothing to do
            logger.info(
                "Overview rewrite: skipped — no new knowledge and "
                "no meta-summary to integrate"
            )
            return

        meta_section = ""
        if meta_summary:
            meta_section = (
                f"\n## Meta-Summary (trajectory analysis to incorporate)\n"
                f"{meta_summary}\n"
            )

        # Run theme clustering before formatting exploration stats.
        # This gives _format_exploration_stats a pre-computed theme
        # table with concentration score, so the overview-rewrite LLM
        # only needs to interpret the results — no math required.
        if self._exploration_stats and len(self._exploration_stats) >= 3:
            self._cluster_themes()

        exploration_stats_section = self._format_exploration_stats(
            incremental=use_incremental,
        )

        system_msg = WIKI_REWRITE_OVERVIEW_SYSTEM_MSG

        # Inject score direction context so the LLM correctly interprets
        # improvements (lower score = better for MAE tasks).
        score_direction_note = ""
        if not self._higher_is_better:
            score_direction_note = (
                "\n\n**IMPORTANT: Score Direction** — In this task, "
                "LOWER scores are BETTER (the metric is MAE / error). "
                "A score decrease (e.g. 3.8 → 3.5) is an IMPROVEMENT. "
                "Use '↓' or '−' to indicate improvement, not '+'. "
                "When ranking generations, the LOWEST positive score is the best.\n"
            )

        user_msg = (
            prompt_template
            .replace("{existing_overview}", existing_overview)
            .replace("{all_knowledge}", knowledge_text)
            .replace("{new_knowledge}", knowledge_text)
            .replace("{meta_section}", meta_section)
            .replace("{exploration_stats_section}", exploration_stats_section)
            + score_direction_note
        )

        # Save prompt to log BEFORE calling LLM so we have debug info
        # even if llm_query() throws an exception.
        log_filename = f"wiki_rewrite_overview_{self._ingest_count}.txt"
        self._save_wiki_llm_log(
            log_filename, system_msg, user_msg, "(pending LLM response)",
        )

        try:
            from llm.query import query as llm_query

            new_overview = llm_query(msg=user_msg, system_msg=system_msg)
            # Overwrite log with actual LLM response
            self._save_wiki_llm_log(
                log_filename, system_msg, user_msg, new_overview or "",
            )
            if new_overview and "Evolution Overview" in new_overview:
                new_overview = self._normalise_wikilinks(new_overview)
                self._write_page(_OVERVIEW_FILE, new_overview.strip() + "\n")
                # Save snapshot for visualization history
                self._write_page(
                    f"overview_gen{current_max_gen}.md",
                    new_overview.strip() + "\n",
                )
                self._last_rewrite_ingest_count = self._ingest_count
                # Advance max_gen ONLY on successful rewrite — failed
                # rewrites should re-include those gens next time.
                self._last_rewrite_max_gen = max(
                    self._last_rewrite_max_gen, current_max_gen
                )
                # Only promote pages from the snapshot taken BEFORE the
                # LLM call.  Pages written by concurrent generations
                # during the call stay in temp/ for the next rewrite.
                self._promote_temp_pages(only_paths=snapshot_paths)
                logger.info(
                    "Rewrote evolution overview (periodic, "
                    "promoted %d snapshot pages)",
                    len(snapshot_paths),
                )
            else:
                self._last_rewrite_ingest_count = self._ingest_count
                logger.warning(
                    "Overview rewrite: LLM output did not contain "
                    "'Evolution Overview' — skipped write"
                )
        except Exception as exc:
            self._last_rewrite_ingest_count = self._ingest_count
            logger.warning("Overview rewrite failed: %s", exc)

    def _snapshot_temp_pages(self) -> List[str]:
        """Snapshot the list of relative temp/ page paths at this moment.

        Returns relative paths like ``temp/effective_patterns/foo.md``.
        Used by ``_rewrite_overview`` to capture exactly which pages
        will participate in the rewrite, so that ``_promote_temp_pages``
        can later move ONLY those pages — pages written by concurrent
        generations during the long LLM call must remain in temp/ for
        the next rewrite cycle.
        """
        snapshot: List[str] = []
        subdirs = [
            _EFFECTIVE_DIR, _FAILURE_DIR, _OPERATOR_DIR, _LITERATURE_DIR,
        ]
        for subdir in subdirs:
            temp_subdir = os.path.join(_TEMP_DIR, subdir)
            for page_file in self._list_pages(temp_subdir):
                snapshot.append(os.path.join(temp_subdir, page_file))
        return snapshot

    def _collect_new_knowledge_from_snapshot(
        self, snapshot_paths: List[str]
    ) -> str:
        """Like ``_collect_new_knowledge`` but limited to a snapshot list.

        Ensures that the knowledge text sent to the rewrite LLM exactly
        matches the set of pages that will be promoted on success.
        """
        subdir_to_label = {
            _EFFECTIVE_DIR: "Effective Patterns",
            _FAILURE_DIR: "Failure Patterns",
            _OPERATOR_DIR: "Operator Insights",
            _LITERATURE_DIR: "Literature",
        }

        # Group snapshot paths by subdir for clean output ordering
        by_subdir: Dict[str, List[str]] = {}
        for rel_path in snapshot_paths:
            # rel_path = "temp/<subdir>/<page>.md"
            parts = rel_path.split(os.sep)
            if len(parts) < 3 or parts[0] != _TEMP_DIR:
                continue
            subdir = parts[1]
            by_subdir.setdefault(subdir, []).append(rel_path)

        parts_out = []
        for subdir, label in subdir_to_label.items():
            for rel_path in by_subdir.get(subdir, []):
                content = self._read_page(rel_path)
                if not content:
                    continue
                clean_content = self._strip_frontmatter(content)
                page_file = os.path.basename(rel_path)
                parts_out.append(
                    f"\n### {label}\n"
                    f"**{page_file.replace('.md', '')}**:\n"
                    f"{clean_content}"
                )

        logger.info(
            "Snapshot knowledge: %d pages from temp/ (locked for this rewrite)",
            len([p for ps in by_subdir.values() for p in ps]),
        )
        return "\n".join(parts_out)

    def _promote_temp_pages(
        self, only_paths: Optional[List[str]] = None,
    ):
        """Move pages from ``temp/`` to their permanent directories.

        Parameters
        ----------
        only_paths : list of str or None
            When provided, only files in this list (relative paths like
            ``temp/effective_patterns/foo.md``) are moved.  This is the
            snapshot-based mode used by ``_rewrite_overview`` to avoid
            promoting pages created by concurrent generations during
            the LLM call.  When None, ALL temp pages are moved (legacy
            behaviour, kept for backward compatibility).
        """
        import shutil

        subdirs = [_EFFECTIVE_DIR, _FAILURE_DIR, _OPERATOR_DIR, _LITERATURE_DIR]
        moved = 0

        if only_paths is not None:
            allowed = set(only_paths)
            for rel_path in allowed:
                # rel_path = "temp/<subdir>/<page>.md"
                parts = rel_path.split(os.sep)
                if len(parts) < 3 or parts[0] != _TEMP_DIR:
                    continue
                subdir = parts[1]
                page_file = parts[-1]
                src = os.path.join(self._wiki_dir, rel_path)
                if not os.path.exists(src):
                    # File was concurrently moved/deleted — skip silently
                    continue
                perm_subdir_path = os.path.join(self._wiki_dir, subdir)
                os.makedirs(perm_subdir_path, exist_ok=True)
                dst = os.path.join(perm_subdir_path, page_file)
                try:
                    shutil.move(src, dst)
                    moved += 1
                except OSError as exc:
                    logger.warning(
                        "Failed to promote %s → %s: %s",
                        src, dst, exc,
                    )
        else:
            for subdir in subdirs:
                temp_subdir_path = os.path.join(
                    self._wiki_dir, _TEMP_DIR, subdir
                )
                if not os.path.isdir(temp_subdir_path):
                    continue
                perm_subdir_path = os.path.join(self._wiki_dir, subdir)
                os.makedirs(perm_subdir_path, exist_ok=True)
                for page_file in os.listdir(temp_subdir_path):
                    if not page_file.endswith(".md"):
                        continue
                    src = os.path.join(temp_subdir_path, page_file)
                    dst = os.path.join(perm_subdir_path, page_file)
                    shutil.move(src, dst)
                    moved += 1

        if moved:
            logger.info(
                "Promoted %d temp pages to permanent directories", moved
            )

    def _collect_new_knowledge(self) -> str:
        """Collect new knowledge pages from the ``temp/`` staging area.

        Only pages in ``temp/{subdir}`` are returned — these are pages
        written since the last overview rewrite that have not yet been
        compiled into the overview.  After a successful overview
        rewrite, ``_promote_temp_pages()`` moves them to the permanent
        directories and clears ``temp/``.
        """
        subdir_to_label = {
            _EFFECTIVE_DIR: "Effective Patterns",
            _FAILURE_DIR: "Failure Patterns",
            _OPERATOR_DIR: "Operator Insights",
            _LITERATURE_DIR: "Literature",
        }

        parts = []
        for subdir, label in subdir_to_label.items():
            temp_subdir = os.path.join(_TEMP_DIR, subdir)
            for page_file in self._list_pages(temp_subdir):
                rel_path = os.path.join(temp_subdir, page_file)
                content = self._read_page(rel_path)
                if not content:
                    continue
                clean_content = self._strip_frontmatter(content)
                parts.append(
                    f"\n### {label}\n"
                    f"**{page_file.replace('.md', '')}**:\n"
                    f"{clean_content}"
                )

        logger.info(
            "Collected %d new knowledge pages from temp/", len(parts),
        )
        return "\n".join(parts)

    # ── Knowledge collection for prompt injection ────────────────────

    def _collect_all_knowledge(
        self,
        max_total_chars: int = _MAX_TOTAL_KNOWLEDGE_CHARS,
    ) -> str:
        """Collect all wiki pages into a single string for LLM context.

        Pages are included in full (no summarisation or truncation).
        When the accumulated output exceeds *max_total_chars*, pages
        are dropped from the lowest-priority categories first
        (Literature → Analysis → Failure) to keep the total within
        the LLM's context budget.  Effective Patterns and Operator
        Insights are always retained.
        """
        # Collect all candidate page entries with their category info.
        # Skip analysis/ — its content duplicates effective/failure pages.
        category_order = [
            (_EFFECTIVE_DIR, "Effective Patterns"),
            (_OPERATOR_DIR, "Operator Insights"),
            (_FAILURE_DIR, "Failure Patterns"),
            (_LITERATURE_DIR, "Literature"),
        ]

        # Phase 1: collect all pages from permanent + temp dirs
        # (deduplicate by page_file name — temp version wins if both exist)
        entries_by_category: list[tuple[str, str, str]] = []  # (label, page_file, content)
        for subdir, label in category_order:
            seen_files: set = set()
            # Temp pages first (higher priority — newest)
            temp_subdir = os.path.join(_TEMP_DIR, subdir)
            for page_file in self._list_pages(temp_subdir):
                rel_path = os.path.join(temp_subdir, page_file)
                content = self._read_page(rel_path)
                if content:
                    clean_content = self._strip_frontmatter(content)
                    entries_by_category.append((label, page_file, clean_content))
                    seen_files.add(page_file)
            # Permanent pages (skip if already loaded from temp)
            for page_file in self._list_pages(subdir):
                if page_file in seen_files:
                    continue
                rel_path = os.path.join(subdir, page_file)
                content = self._read_page(rel_path)
                if content:
                    clean_content = self._strip_frontmatter(content)
                    entries_by_category.append((label, page_file, clean_content))

        # Phase 2: enforce total size budget by dropping lowest-priority
        # pages first.  Priority order (high → low):
        #   Effective Patterns > Operator Insights > Failure > Analysis > Literature
        # Within a category, newest pages (later in the sorted list) are kept.
        drop_priority = ["Literature", "Failure Patterns"]
        total_chars = sum(len(c) + len(p) + 10 for _, p, c in entries_by_category)

        if total_chars > max_total_chars:
            for category_to_trim in drop_priority:
                if total_chars <= max_total_chars:
                    break
                # Find entries in this category (oldest first = first in list)
                indices = [
                    i for i, (label, _, _) in enumerate(entries_by_category)
                    if label == category_to_trim
                ]
                # Drop oldest entries first (smallest index = oldest)
                for idx in indices:
                    if total_chars <= max_total_chars:
                        break
                    dropped = entries_by_category[idx]
                    total_chars -= len(dropped[2]) + len(dropped[1]) + 10
                    entries_by_category[idx] = None  # mark for removal

            entries_by_category = [e for e in entries_by_category if e is not None]
            logger.info(
                "Knowledge collection trimmed to %d chars "
                "(%d pages) to fit context budget",
                total_chars, len(entries_by_category),
            )

        # Phase 3: group by category and format output
        parts = []
        current_label = None
        for label, page_file, content in entries_by_category:
            if label != current_label:
                parts.append(f"\n### {label}")
                current_label = label
            parts.append(f"\n**{page_file.replace('.md', '')}**:\n{content}")
        return "\n".join(parts)

    def format_for_exploration_prompt(
        self,
        parent_generation: Optional[int] = None,
        parent_description: str = "",
        parent_chain: Optional[List[int]] = None,
    ) -> str:
        """Format wiki knowledge for the Exploration LLM prompt.

        This replaces the raw exploration history — instead of N
        individual direction entries, the LLM receives compiled
        knowledge pages: overview, framework rules, and the most
        relevant pattern/insight pages.

        **Parent-chain retrieval** (primary strategy): when
        ``parent_chain`` is provided, pages are collected by walking
        the ancestor lineage — each generation in the chain maps
        directly to the wiki pages it produced.  This is both faster
        and more relevant than scanning all pages with heuristic
        scoring, because the LLM sees exactly what its ancestors
        learned.

        Falls back to full-scan scoring when ``parent_chain`` is not
        available (e.g. early generations before enough history).

        Parameters
        ----------
        parent_generation : int or None
            The generation number of the current parent blueprint.
        parent_description : str
            Description of the parent blueprint.
        parent_chain : list of int or None
            Ordered list of ancestor generation numbers, from the
            immediate parent to the root (e.g. ``[15, 12, 8, 3, 0]``).
            When provided, pages are retrieved by direct index lookup
            instead of heuristic scoring.

        Returns
        -------
        str
            Formatted wiki content for prompt injection.
        """
        import re

        sections = []

        # 1. Overview — always included, but with the Operator
        #    Insights section stripped.  The overview's Operator
        #    Insights covers the ENTIRE population's custom-operator
        #    experience, yet each child only inherits its parent's
        #    generated_lib.  Injecting population-wide operator
        #    insights causes the LLM to reference operators that
        #    don't exist in the parent's library (module-not-found
        #    errors).  Only generic, initial-library-related operator
        #    insights are injected separately below.
        overview = self._read_page(_OVERVIEW_FILE)
        if overview:
            overview_filtered = self._strip_overview_operator_insights(
                overview
            )
            sections.append(overview_filtered.strip())

        # 2. Framework rules — always included (concise)
        rules = self._read_page(_FRAMEWORK_RULES_FILE)
        if rules:
            sections.append(rules.strip())

        # 3. Knowledge pages — retrieved via parent chain index
        #
        # Strategy: collect ALL candidate pages without hard caps, then
        # split into "priority" (full text) vs "overflow" (summarised).
        # Priority pages fit within _MAX_WIKI_PAGES_IN_PROMPT; overflow
        # pages are condensed via LLM summary so no knowledge is lost.
        selected_names: set = set()
        priority_pages: List[dict] = []
        overflow_pages: List[dict] = []

        # Label mapping for subdirectory → display label
        subdir_to_label = {
            _EFFECTIVE_DIR: "Effective Patterns",
            _FAILURE_DIR: "Failure Patterns",
            _OPERATOR_DIR: "Operator Insights",
            _LITERATURE_DIR: "Literature",
        }

        if parent_chain and self._gen_to_pages:
            # ── Parent-chain retrieval ──
            # Walk the ancestor lineage and collect pages produced by
            # each generation.  Earlier ancestors (closer to the
            # parent) have higher priority.
            for ancestor_gen in parent_chain:
                page_paths = self._gen_to_pages.get(ancestor_gen, set())
                for rel_path in sorted(page_paths):
                    content = self._read_page(rel_path)
                    if not content:
                        continue
                    page_file = os.path.basename(rel_path)
                    page_name = page_file.replace(".md", "")
                    if page_name in selected_names:
                        continue
                    subdir = os.path.dirname(rel_path)
                    label = subdir_to_label.get(subdir, "Other")
                    page_entry = {
                        "subdir": subdir,
                        "label": label,
                        "page_file": page_file,
                        "page_name": page_name,
                        "rel_path": rel_path,
                        "content": content,
                    }
                    if len(priority_pages) < _MAX_WIKI_PAGES_IN_PROMPT:
                        priority_pages.append(page_entry)
                    else:
                        overflow_pages.append(page_entry)
                    selected_names.add(page_name)
        else:
            # ── Fallback: full-scan with heuristic scoring ──
            # Used when parent_chain is not available (early gens)
            # or when the gen_to_pages index is empty.
            #
            # Failure pages and non-failure pages are scored and ranked
            # SEPARATELY so that failure pages cannot crowd out
            # effective_patterns / operator_insights / literature.
            failure_candidates: List[dict] = []
            other_candidates: List[dict] = []
            for subdir, label in subdir_to_label.items():
                for page_file in self._list_pages(subdir):
                    rel_path = os.path.join(subdir, page_file)
                    content = self._read_page(rel_path)
                    if not content:
                        continue
                    score = 0.0
                    page_name = page_file.replace(".md", "")
                    if parent_generation is not None:
                        gen_match = re.search(
                            r"generation:\s*(\d+)", content[:300]
                        )
                        if gen_match:
                            page_gen = int(gen_match.group(1))
                            if page_gen == parent_generation:
                                score += 100.0
                            else:
                                score += max(0, 20.0 - abs(
                                    page_gen - parent_generation
                                ))
                    candidate = {
                        "subdir": subdir,
                        "label": label,
                        "page_file": page_file,
                        "page_name": page_name,
                        "rel_path": rel_path,
                        "content": content,
                        "score": score,
                    }
                    if subdir == _FAILURE_DIR:
                        failure_candidates.append(candidate)
                    else:
                        other_candidates.append(candidate)

            failure_candidates.sort(
                key=lambda c: (-c["score"], c["page_file"])
            )
            other_candidates.sort(
                key=lambda c: (-c["score"], c["page_file"])
            )

            # Interleave: non-failure first, then failure, to fill
            # priority slots; remainder goes to overflow.
            non_failure_budget = (
                _MAX_WIKI_PAGES_IN_PROMPT - _MAX_FAILURE_PAGES_IN_PROMPT
            )
            failure_priority_count = 0
            for candidate in other_candidates:
                if len(priority_pages) >= non_failure_budget:
                    overflow_pages.append(candidate)
                else:
                    priority_pages.append(candidate)
                selected_names.add(candidate["page_name"])

            for candidate in failure_candidates:
                if (failure_priority_count < _MAX_FAILURE_PAGES_IN_PROMPT
                        and len(priority_pages) < _MAX_WIKI_PAGES_IN_PROMPT):
                    priority_pages.append(candidate)
                    failure_priority_count += 1
                else:
                    overflow_pages.append(candidate)
                selected_names.add(candidate["page_name"])

        # 4. Wikilink link-following: parse [[wikilink]] in priority
        #    pages and pull in referenced pages not yet selected.
        linked_names: set = set()
        for page in priority_pages:
            for match in re.findall(r"\[\[([^\]]+)\]\]", page["content"]):
                link_target = match.strip().lower().replace(" ", "_")
                if link_target not in selected_names:
                    linked_names.add(link_target)

        if linked_names:
            for subdir in subdir_to_label:
                for page_file in self._list_pages(subdir):
                    page_name = page_file.replace(".md", "")
                    if page_name in linked_names and page_name not in selected_names:
                        rel_path = os.path.join(subdir, page_file)
                        content = self._read_page(rel_path)
                        if content:
                            label = subdir_to_label.get(subdir, "Other")
                            priority_pages.append({
                                "subdir": subdir,
                                "label": label,
                                "page_file": page_file,
                                "page_name": page_name,
                                "rel_path": rel_path,
                                "content": content,
                            })
                            selected_names.add(page_name)

        # 5. Filter operator-insight pages: only keep generic
        #    insights related to the initial operator library
        #    (lib.modules.*).  Discard insights about specific
        #    generated_lib custom operators, since each child only
        #    inherits its parent's operator library.
        filtered_priority: List[dict] = []
        operator_insight_count = 0
        for page in priority_pages:
            if page["subdir"] == _OPERATOR_DIR:
                if not self._is_generic_operator_insight(page["content"]):
                    continue
                if operator_insight_count >= _MAX_OPERATOR_INSIGHTS_IN_PROMPT:
                    continue
                operator_insight_count += 1
            filtered_priority.append(page)

        # 6. Group priority pages by label for full-text output
        grouped: Dict[str, List[dict]] = {}
        for page in filtered_priority:
            grouped.setdefault(page["label"], []).append(page)

        for label, pages in grouped.items():
            section_parts = [f"\n## {label}\n"]
            for page in pages:
                clean_content = self._strip_frontmatter(page["content"])
                section_parts.append(clean_content)
            sections.append("\n".join(section_parts))

        # 7. Summarise overflow pages so no knowledge is silently lost.
        #    Instead of hard-truncating, condense overflow pages via LLM
        #    and append as a compact "Additional Knowledge" section.
        if overflow_pages:
            summary_section = self._summarize_overflow_pages(overflow_pages)
            if summary_section:
                sections.append(summary_section)

        if not sections:
            return ""

        return (
            "## Evolution Wiki (Compiled Knowledge)\n\n"
            "The following is compiled knowledge from all previous "
            "evolution experiments. Use it to guide your next proposal.\n\n"
            "**⚠️ IMPORTANT: Failure Patterns are empirical heuristics, "
            "NOT hard constraints.** They summarize what failed in "
            "previous attempts under specific conditions. If you have "
            "a well-reasoned hypothesis that contradicts a failure "
            "pattern (e.g., a different implementation approach, a "
            "compensating mechanism, or a novel combination), you are "
            "encouraged to try it. Innovation often requires "
            "challenging established assumptions. Treat failure "
            "patterns as warnings to be mindful of, not absolute "
            "prohibitions.\n\n"
            + "\n\n---\n\n".join(sections)
        )

    # ── Operator Insights filtering ─────────────────────────────────

    @staticmethod
    def _strip_overview_operator_insights(overview: str) -> str:
        """Remove the Operator Insights section from overview.md.

        The overview's Operator Insights section covers the ENTIRE
        population's custom-operator experience, but each child only
        inherits its parent's ``generated_lib``.  Injecting this
        population-wide information causes the LLM to reference
        operators that don't exist in the parent's library.

        Only generic, initial-library-related operator insights are
        injected separately via the filtered wiki pages path.
        """
        import re

        # Match "## N. Operator Insights" up to the next "## N." section
        # or end of string.  The section number varies across rewrites.
        pattern = re.compile(
            r"(## \d+\.\s*Operator Insights.*?)(?=## \d+\.|---\s*\n## \d+\.|\Z)",
            re.DOTALL,
        )
        stripped = pattern.sub("", overview)
        # Clean up any resulting double blank lines
        stripped = re.sub(r"\n{3,}", "\n\n", stripped)
        return stripped

    @staticmethod
    def _is_generic_operator_insight(content: str) -> bool:
        """Check whether an operator-insight page is generic.

        A *generic* operator insight contains universal framework rules
        (shape alignment, gradient capping, loss weight limits,
        init_args matching, etc.) that apply regardless of which
        specific custom operators are used.

        A *non-generic* insight is specific to a particular
        ``generated_lib`` custom operator implementation (e.g. a
        specific EMA teacher class, a specific VQ embedding module).

        Heuristic: if the page content mentions ``generated_lib.``
        as a concrete class_path reference, it is non-generic.
        References to ``lib.modules.`` (the fixed operator library)
        are always generic.
        """
        # Strip frontmatter to avoid false positives from metadata
        import re
        # Quick frontmatter removal
        text = content
        if text.startswith("---"):
            end = text.find("\n---", 3)
            if end != -1:
                text = text[end + 4:]

        # Check for generated_lib class_path references
        if re.search(r"generated_lib\.\w+\.\w+", text):
            return False

        return True

    def _summarize_overflow_pages(
        self,
        overflow_pages: List[dict],
    ) -> str:
        """Summarise overflow wiki pages into a compact section.

        Instead of silently discarding pages that exceed the priority
        page budget, condense them via a single LLM call so that all
        historical knowledge is preserved in the prompt — just in a
        more compact form.

        Uses the ``wiki_page_summarize`` prompt templates.  Results are
        cached in ``_page_summary_cache`` keyed by page relative path
        to avoid repeated LLM calls for the same page.

        Parameters
        ----------
        overflow_pages : list of dict
            Pages that didn't fit in the priority budget.  Each dict
            has keys: subdir, label, page_file, page_name, rel_path,
            content.

        Returns
        -------
        str
            Formatted "Additional Knowledge (Summarised)" section, or
            empty string if summarisation fails entirely.
        """
        if not overflow_pages:
            return ""

        # Collect pages that need summarisation (cache miss)
        pages_to_summarize: List[dict] = []
        cached_summaries: List[str] = []

        for page in overflow_pages:
            rel_path = page["rel_path"]
            if rel_path in self._page_summary_cache:
                cached = self._page_summary_cache[rel_path]
                cached_summaries.append(
                    f"- **{page['page_name']}** ({page['label']}): "
                    f"{cached}"
                )
            else:
                pages_to_summarize.append(page)

        # Batch-summarise uncached pages in a single LLM call
        if pages_to_summarize:
            new_summaries = self._batch_summarize_pages(
                pages_to_summarize
            )
            for page, summary in zip(pages_to_summarize, new_summaries):
                if summary:
                    self._page_summary_cache[page["rel_path"]] = summary
                    cached_summaries.append(
                        f"- **{page['page_name']}** ({page['label']}): "
                        f"{summary}"
                    )

        if not cached_summaries:
            return ""

        return (
            "\n## Additional Knowledge (Summarised)\n\n"
            "The following pages were condensed to save space. "
            "Each bullet preserves the key finding.\n\n"
            + "\n".join(cached_summaries)
        )

    def _batch_summarize_pages(
        self,
        pages: List[dict],
    ) -> List[str]:
        """Summarise multiple wiki pages in a single LLM call.

        Concatenates all pages into one prompt and asks the LLM to
        produce a numbered list of summaries.  Falls back to returning
        empty strings if the LLM call fails.

        Parameters
        ----------
        pages : list of dict
            Pages to summarise.

        Returns
        -------
        list of str
            One summary string per input page (empty on failure).
        """
        max_summary_chars = 200
        empty_results = [""] * len(pages)

        # Build the batch prompt
        page_sections = []
        for idx, page in enumerate(pages, 1):
            clean_content = self._strip_frontmatter(page["content"])
            # Truncate very long pages to keep the prompt bounded
            if len(clean_content) > 3000:
                clean_content = clean_content[:3000] + "\n[...truncated]"
            page_sections.append(
                f"### Page {idx}: {page['page_name']} "
                f"({page['label']})\n\n{clean_content}"
            )

        combined_pages = "\n\n---\n\n".join(page_sections)

        system_msg = WIKI_PAGE_SUMMARIZE_SYSTEM_MSG
        user_msg = WIKI_PAGE_SUMMARIZE_USER_MSG.format(
            num_pages=len(pages),
            max_chars=max_summary_chars,
            combined_pages=combined_pages,
        )

        try:
            from llm.query import query as llm_query

            response = llm_query(msg=user_msg, system_msg=system_msg)
            if not response:
                return empty_results

            # Parse numbered summaries from the response
            import re as _re
            summaries = empty_results[:]
            for line in response.strip().splitlines():
                line = line.strip()
                if not line:
                    continue
                match = _re.match(r"^(\d+)[.):\s]+(.+)$", line)
                if match:
                    one_based = int(match.group(1))
                    zero_based = one_based - 1
                    if 0 <= zero_based < len(pages):
                        summaries[zero_based] = match.group(2).strip()

            return summaries

        except Exception as exc:
            logger.warning(
                "Batch page summarisation failed: %s", exc
            )
            return empty_results

    def has_knowledge(self) -> bool:
        """Check if the wiki has any knowledge pages beyond defaults."""
        for subdir in (_EFFECTIVE_DIR, _FAILURE_DIR, _OPERATOR_DIR):
            if self._list_pages(subdir):
                return True
        return False

    # ── Utility ──────────────────────────────────────────────────────

    @staticmethod
    def _strip_frontmatter(text: str) -> str:
        """Strip YAML frontmatter (``---`` delimited block) from a wiki page.

        Frontmatter contains metadata (title, type, generation, score,
        created, sources) that is useful for internal wiki management
        but has zero information value for the Exploration LLM — it
        wastes precious prompt tokens.

        Matches strictly by line so that markdown horizontal rules
        (``---`` appearing in the body) are NOT mistaken for the
        frontmatter terminator.  A frontmatter block must:
          1. Have ``---`` as the very first non-empty line
          2. Be terminated by another line containing ONLY ``---``
        """
        if not text:
            return text
        lines = text.splitlines(keepends=True)
        # Find first non-empty line
        i = 0
        while i < len(lines) and not lines[i].strip():
            i += 1
        if i >= len(lines) or lines[i].strip() != "---":
            return text
        # Look for the closing '---' on its own line
        for j in range(i + 1, len(lines)):
            if lines[j].strip() == "---":
                # Strip everything up to and including the closing '---',
                # plus a single trailing newline if present.
                remainder = "".join(lines[j + 1:])
                return remainder.lstrip("\n")
        # No closing line found — treat as malformed frontmatter and
        # return the original text unchanged.
        return text

    @staticmethod
    def _extract_between(
        text: str, start_tag: str, end_tag: str
    ) -> Optional[str]:
        """Extract text between two tags (case-insensitive)."""
        lower = text.lower()
        start_idx = lower.find(start_tag.lower())
        if start_idx == -1:
            return None
        start_idx += len(start_tag)
        end_idx = lower.find(end_tag.lower(), start_idx)
        if end_idx == -1:
            return None
        return text[start_idx:end_idx].strip()
