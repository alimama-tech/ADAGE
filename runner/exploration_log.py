"""LLM-driven exploration log for blueprint evolution.

Instead of a pre-defined search space with fixed dimensions and options,
this module implements a TODO-style exploration log where the LLM itself
proposes research directions, and the framework tracks their outcomes.

Each entry has a lifecycle:
    proposed  →  tried  →  effective / ineffective

The log is persisted as a YAML file in the workspace directory and
injected into the LLM prompt so future generations can build on
successful directions and avoid repeating failures.
"""

from __future__ import annotations

import logging
import os
import re as _re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

# Maximum number of proposed directions to include in the prompt.
# When there are more, an LLM call selects the most promising ones.
_MAX_PROPOSED_IN_PROMPT = 2

# Maximum number of tried directions to include verbatim in the prompt.
# When there are more, an LLM call summarizes them into a compact digest.
_MAX_TRIED_IN_PROMPT = 6

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

_LOG_FILENAME = "exploration_log.yaml"
_ARCHIVE_FILENAME = "exploration_archive.yaml"

# Maximum number of entries in the active log before archiving
_MAX_ACTIVE_ENTRIES = 20


def _new_entry(
    direction: str,
    proposed_by: str,
    status: str = "proposed",
) -> Dict[str, Any]:
    """Create a new exploration log entry."""
    return {
        "direction": direction.strip(),
        "proposed_by": proposed_by,
        "status": status,
        "tried_in": [],
        "best_score": None,
        "notes": "",
    }


def _parse_selection_response(
    response: str,
    total_candidates: int,
    max_selections: int,
) -> List[int]:
    """Parse the LLM's selection response into 0-based indices.

    The LLM is expected to return one number per line (1-based).
    This function extracts valid integers, converts to 0-based,
    filters out-of-range values, and returns up to *max_selections*
    unique indices.

    Falls back to the last *max_selections* candidates if parsing
    yields no valid indices.
    """
    indices: List[int] = []
    seen: set = set()
    for token in _re.findall(r"\d+", response):
        one_based = int(token)
        zero_based = one_based - 1
        if 0 <= zero_based < total_candidates and zero_based not in seen:
            seen.add(zero_based)
            indices.append(zero_based)
        if len(indices) >= max_selections:
            break

    if not indices:
        # Fallback: pick the most recent candidates
        start = max(0, total_candidates - max_selections)
        indices = list(range(start, total_candidates))

    return indices


# ---------------------------------------------------------------------------
# ExplorationLog — read / write / query


class ExplorationLog:
    """Manages the LLM-driven exploration log.

    The log is a list of entries, each representing a research direction
    proposed by the LLM during evolution.  The framework updates entry
    status after evaluation, and formats the log for prompt injection.

    Parameters
    ----------
    workspace_dir : str
        Directory where ``exploration_log.yaml`` is stored.
    """

    def __init__(
        self,
        workspace_dir: str,
        config: Optional[Dict[str, Any]] = None,
    ):
        cfg = config or {}
        self._workspace_dir = workspace_dir
        self._path = os.path.join(workspace_dir, _LOG_FILENAME)
        self._archive_path = os.path.join(workspace_dir, _ARCHIVE_FILENAME)
        self._entries: List[Dict[str, Any]] = []
        self._archive: List[Dict[str, Any]] = []

        # Configurable limits (override module-level defaults)
        self._max_proposed_in_prompt: int = int(
            cfg.get("max_proposed_in_prompt", _MAX_PROPOSED_IN_PROMPT)
        )
        self._max_tried_in_prompt: int = int(
            cfg.get("max_tried_in_prompt", _MAX_TRIED_IN_PROMPT)
        )
        self._max_active_entries: int = int(
            cfg.get("max_active_entries", _MAX_ACTIVE_ENTRIES)
        )
        # Cache for LLM-selected top proposed directions.
        # Keyed by a frozenset of direction texts so it auto-invalidates
        # when the proposed set changes.
        self._top_proposed_cache_key: Optional[frozenset] = None
        self._top_proposed_cache: List[Dict[str, Any]] = []
        # Cache for LLM-summarized tried directions.
        self._tried_summary_cache_key: Optional[frozenset] = None
        self._tried_summary_cache: Optional[str] = None
        self._load()

    # ── Persistence ──────────────────────────────────────────────────

    def _load(self):
        """Load the active log and archive from disk."""
        if os.path.exists(self._path):
            try:
                with open(self._path, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh)
                self._entries = data if isinstance(data, list) else []
                logger.info(
                    "Loaded exploration log: %d entries from %s",
                    len(self._entries),
                    self._path,
                )
            except Exception as exc:
                logger.warning("Failed to load exploration log: %s", exc)
                self._entries = []
        else:
            logger.info("No exploration log found — starting fresh")
            self._entries = []

        if os.path.exists(self._archive_path):
            try:
                with open(self._archive_path, "r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh)
                self._archive = data if isinstance(data, list) else []
            except Exception:
                self._archive = []

    def _save(self):
        """Persist the log to disk, archiving resolved entries if needed."""
        self._archive_resolved_entries()
        os.makedirs(os.path.dirname(self._path), exist_ok=True)
        with open(self._path, "w", encoding="utf-8") as fh:
            yaml.dump(
                self._entries,
                fh,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )

    def _save_archive(self):
        """Persist the archive to disk."""
        os.makedirs(os.path.dirname(self._archive_path), exist_ok=True)
        with open(self._archive_path, "w", encoding="utf-8") as fh:
            yaml.dump(
                self._archive,
                fh,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )

    @staticmethod
    def _extract_between(
        text: str, start_tag: str, end_tag: str
    ) -> Optional[str]:
        """Extract text between two tags (case-insensitive).

        Returns the content between ``start_tag`` and ``end_tag``, or
        ``None`` if either tag is not found.
        """
        lower = text.lower()
        start_idx = lower.find(start_tag.lower())
        if start_idx == -1:
            return None
        start_idx += len(start_tag)
        end_idx = lower.find(end_tag.lower(), start_idx)
        if end_idx == -1:
            return None
        return text[start_idx:end_idx]

    def _archive_resolved_entries(self):
        """Move effective entries to the archive; discard ineffective ones.

        Only *effective* directions are archived as a knowledge base of
        proven-good ideas.  Ineffective directions (score=0 or below
        baseline) are discarded — they are often caused by runtime
        errors rather than genuinely bad ideas, so archiving them would
        pollute the knowledge base and mislead the LLM.

        Also enforces _MAX_ACTIVE_ENTRIES: if the active log still
        exceeds the limit after processing, the oldest 'tried' entries
        are discarded too.
        """
        still_active = []
        newly_archived = []

        for entry in self._entries:
            if entry["status"] == "effective":
                entry["archived_at"] = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                newly_archived.append(entry)
            elif entry["status"] == "ineffective":
                # Discard ineffective entries — do not archive them
                logger.debug(
                    "Discarding ineffective direction: %s",
                    entry["direction"][:80],
                )
            else:
                still_active.append(entry)

        # If still over limit, archive oldest 'tried' entries
        if len(still_active) > self._max_active_entries:
            tried_entries = [
                e for e in still_active if e["status"] == "tried"
            ]
            keep_entries = [
                e for e in still_active if e["status"] != "tried"
            ]
            overflow = len(still_active) - self._max_active_entries
            for entry in tried_entries[:overflow]:
                entry["archived_at"] = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                newly_archived.append(entry)
            still_active = keep_entries + tried_entries[overflow:]

        if newly_archived:
            self._archive.extend(newly_archived)
            self._entries = still_active
            self._save_archive()
            logger.info(
                "Archived %d resolved entries (%d active, %d total archived)",
                len(newly_archived),
                len(self._entries),
                len(self._archive),
            )

    # ── Mutations ────────────────────────────────────────────────────

    def add_directions(
        self,
        directions: List[str],
        proposed_by: str,
    ):
        """Record new research directions proposed by the LLM.

        Applies quality validation to filter out garbage (JSON fragments,
        XML tags, code snippets, overly short text) and uses a single
        batch LLM call to detect near-duplicate directions, minimizing
        the number of LLM requests.
        """
        # Phase 1: quality filter (local, no LLM calls)
        valid_directions: List[str] = []
        for direction in directions:
            normalized = direction.strip()
            if not normalized:
                continue
            if not self._is_valid_direction(normalized):
                logger.debug(
                    "Rejected low-quality direction: %s",
                    normalized[:80],
                )
                continue
            valid_directions.append(normalized)

        if not valid_directions:
            return

        # Phase 2: batch deduplication (single LLM call)
        unique_directions = self._filter_duplicate_directions(
            valid_directions,
        )

        added = 0
        for direction in unique_directions:
            self._entries.append(_new_entry(direction, proposed_by))
            added += 1
        if added:
            logger.info(
                "Added %d new exploration directions from %s",
                added,
                proposed_by,
            )
            self._save()

    @staticmethod
    def _is_valid_direction(text: str) -> bool:
        """Check if a text string is a valid exploration direction.

        Rejects JSON/code fragments, XML tags, overly short text,
        and other garbage that should never be an exploration direction.
        """
        import re as _re

        # Must be at least 20 characters (a meaningful sentence)
        if len(text) < 20:
            return False

        # Must contain at least 4 alphabetic words
        alpha_words = _re.findall(r"[a-zA-Z]{3,}", text)
        if len(alpha_words) < 4:
            return False

        # Reject lines that look like JSON/code fragments
        stripped = text.strip().strip('"').strip("'")
        json_indicators = [
            stripped.startswith("{"),
            stripped.startswith("}"),
            stripped.startswith("["),
            stripped.startswith("]"),
            stripped.startswith('"') and stripped.endswith('",'),
            stripped.endswith("',"),
            "class_path" in stripped,
            "init_args" in stripped,
            "inputs" in stripped and ":" in stripped and len(alpha_words) < 6,
        ]
        if any(json_indicators):
            return False

        # Reject XML/HTML tags
        if _re.match(r"^</?[A-Z_]+>$", stripped, _re.IGNORECASE):
            return False

        # Reject code-like patterns (key: value with no sentence structure)
        if _re.match(r'^"?\w+"?\s*:\s*["{[\d]', stripped):
            return False

        # Reject markdown code fences
        if stripped.startswith("```"):
            return False

        return True

    def _filter_duplicate_directions(
        self,
        new_directions: List[str],
    ) -> List[str]:
        """Filter out directions that are near-exact duplicates of existing ones.

        Uses a **single** LLM call to judge all new directions at once,
        minimizing the number of LLM requests and avoiding rate-limiting.

        To avoid over-filtering (which starves the exploration log of
        new directions), we only compare against the most recent entries
        and use a strict duplicate definition: two directions must
        propose *virtually the same specific technique* to be considered
        duplicates.  Directions that share a broad theme but differ in
        implementation details are NOT duplicates.

        Parameters
        ----------
        new_directions : list of str
            Candidate directions that passed quality validation.

        Returns
        -------
        list of str
            Directions that are NOT near-exact duplicates.
        """
        if not self._entries or not new_directions:
            return list(new_directions)

        # Only compare against the most recent entries to avoid
        # over-filtering.  When the log grows large, the LLM tends to
        # judge any thematically similar direction as a "duplicate",
        # which starves the exploration log of new ideas.
        recent_entries = self._entries[-10:]

        existing_directions = [
            f"{i + 1}. {entry['direction']}"
            for i, entry in enumerate(recent_entries)
        ]
        existing_list = "\n".join(existing_directions)

        new_numbered = [
            f"{j + 1}. {d}" for j, d in enumerate(new_directions)
        ]
        new_list = "\n".join(new_numbered)

        system_msg = (
            "You are a research direction deduplication assistant. "
            "Your task is to identify which NEW directions are "
            "near-exact duplicates of EXISTING directions."
        )
        user_msg = (
            f"EXISTING directions (already recorded):\n"
            f"{existing_list}\n\n"
            f"NEW candidate directions:\n"
            f"{new_list}\n\n"
            f"Which of the NEW directions are NEAR-EXACT duplicates of "
            f"any EXISTING direction?\n\n"
            f"IMPORTANT: Use a STRICT definition of duplicate:\n"
            f"- Two directions are duplicates ONLY if they propose "
            f"virtually the same specific technique with the same "
            f"mechanism (e.g., both add an LSTM pacing controller "
            f"with the same inputs and outputs).\n"
            f"- Directions that share a broad THEME but differ in "
            f"specific implementation, architecture, or mechanism "
            f"are NOT duplicates. For example, 'contrastive loss on "
            f"market states' and 'contrastive loss on budget states' "
            f"are NOT duplicates.\n"
            f"- When in doubt, do NOT mark as duplicate.\n\n"
            f"Reply with ONLY the numbers of the NEW directions that "
            f"ARE near-exact duplicates, one per line. If none are "
            f"duplicates, reply with 'NONE'."
        )

        try:
            from llm.query import query as llm_query

            response = llm_query(msg=user_msg, system_msg=system_msg)

            if response.strip().upper() == "NONE":
                return list(new_directions)

            duplicate_indices: set = set()
            for token in _re.findall(r"\d+", response):
                one_based = int(token)
                zero_based = one_based - 1
                if 0 <= zero_based < len(new_directions):
                    duplicate_indices.add(zero_based)

            unique = []
            for idx, direction in enumerate(new_directions):
                if idx in duplicate_indices:
                    logger.info(
                        "LLM judged direction as duplicate: %s",
                        direction[:80],
                    )
                else:
                    unique.append(direction)

            return unique

        except Exception as exc:
            logger.warning(
                "LLM batch duplicate check failed (%s); "
                "allowing all directions",
                exc,
            )
            return list(new_directions)

    def record_outcome(
        self,
        generation: int,
        description: str,
        score: float,
        baseline_score: float,
    ):
        """Persist the exploration log after a described generation.

        Automatic direction matching and status updates are disabled.
        Score arguments remain accepted for caller compatibility.

        Parameters
        ----------
        generation : int
            The generation number that was just evaluated.
        description : str
            The LLM's description of what it tried (from ``<DESCRIPTION>``).
        score : float
            The combined score achieved.
        baseline_score : float
            The current best score to compare against.
        """
        if not description:
            return

        # Direction matching via LLM is disabled: the prompt grows
        # unboundedly with the number of proposed directions (O(N) where
        # N = total directions across all generations) and exceeds the
        # model's context limit after ~50 generations, causing persistent
        # empty responses.  The matching provided minimal value since each
        # generation already has a 1:1 relationship with the direction
        # output by Exploration LLM.
        logger.debug(
            "record_outcome: direction matching disabled for gen %d",
            generation,
        )
        self._save()

    def _match_description_to_directions(
        self,
        description: str,
        candidates: List[tuple],
    ) -> List[int]:
        """Use an LLM to match a generation description to directions.

        Parameters
        ----------
        description : str
            The LLM's description of what it tried.
        candidates : list of (index, entry) tuples
            The candidate directions to match against.

        Returns
        -------
        list of int
            Indices into ``self._entries`` for matched directions.
        """
        numbered_directions = "\n".join(
            f"{j + 1}. {entry['direction']}"
            for j, (_, entry) in enumerate(candidates)
        )

        system_msg = (
            "You are a research direction matching assistant. "
            "Your task is to determine which research directions "
            "were actually explored in a given experiment description."
        )
        user_msg = (
            f"An algorithm evolution experiment produced the following "
            f"description of what was tried:\n\n"
            f'"{description}"\n\n'
            f"Which of the following proposed research directions does "
            f"this experiment correspond to? A direction matches if the "
            f"experiment actually explored or implemented the core idea "
            f"of that direction, even partially.\n\n"
            f"Directions:\n{numbered_directions}\n\n"
            f"Reply with ONLY the numbers of matching directions, one "
            f"per line. If none match, reply with 'NONE'."
        )

        try:
            from llm.query import query as llm_query

            response = llm_query(msg=user_msg, system_msg=system_msg)

            if response.strip().upper() == "NONE":
                return []

            matched = []
            for token in _re.findall(r"\d+", response):
                one_based = int(token)
                zero_based = one_based - 1
                if 0 <= zero_based < len(candidates):
                    entry_index = candidates[zero_based][0]
                    if entry_index not in matched:
                        matched.append(entry_index)

            logger.info(
                "LLM matched gen description to %d directions: %s",
                len(matched),
                [
                    self._entries[i]["direction"][:60]
                    for i in matched
                ],
            )
            return matched

        except Exception as exc:
            logger.warning(
                "LLM direction matching failed (%s); no directions matched",
                exc,
            )
            return []

    def mark_ineffective(self, direction: str, reason: str = ""):
        """Explicitly mark a direction as ineffective."""
        for entry in self._entries:
            if entry["direction"].lower() == direction.lower():
                entry["status"] = "ineffective"
                if reason:
                    entry["notes"] = reason
                self._save()
                return

    # ── Query ────────────────────────────────────────────────────────

    @property
    def entries(self) -> List[Dict[str, Any]]:
        return list(self._entries)

    def get_by_status(self, status: str) -> List[Dict[str, Any]]:
        return [e for e in self._entries if e["status"] == status]

    # ── LLM-based direction selection ───────────────────────────────

    def _select_top_proposed(
        self,
        proposed: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Use an LLM to select the most promising proposed directions.

        When the number of proposed directions exceeds
        ``_MAX_PROPOSED_IN_PROMPT``, this method asks the LLM to pick
        the top ones based on novelty, feasibility, and potential impact.

        Results are cached so repeated calls within the same generation
        (same set of proposed directions) do not trigger extra LLM
        queries.

        Returns at most ``_MAX_PROPOSED_IN_PROMPT`` entries.
        """
        if len(proposed) <= self._max_proposed_in_prompt:
            return proposed

        # Check cache — invalidate when the proposed set changes
        cache_key = frozenset(e["direction"] for e in proposed)
        if cache_key == self._top_proposed_cache_key:
            return self._top_proposed_cache

        # Build the LLM prompt
        numbered_directions = "\n".join(
            f"{i + 1}. {entry['direction']}"
            for i, entry in enumerate(proposed)
        )

        # Collect ALL archive directions as exploration history for the LLM
        archive_history_section = ""
        if self._archive:
            archive_lines = []
            for entry in self._archive:
                status_label = entry["status"]
                score_str = (
                    f", score: {entry['best_score']:.1f}"
                    if entry.get("best_score") is not None
                    else ""
                )
                archive_lines.append(
                    f"  - [{status_label}] {entry['direction']}{score_str}"
                )
            archive_history_section = (
                "\n\nFull exploration history (all previously explored "
                "directions and their outcomes):\n"
                + "\n".join(archive_lines)
            )

        # Also include active tried/effective/ineffective entries
        active_explored = [
            e for e in self._entries
            if e["status"] in ("tried", "effective", "ineffective")
        ]
        active_history_section = ""
        if active_explored:
            active_lines = []
            for entry in active_explored:
                status_label = entry["status"]
                score_str = (
                    f", score: {entry['best_score']:.1f}"
                    if entry.get("best_score") is not None
                    else ""
                )
                active_lines.append(
                    f"  - [{status_label}] {entry['direction']}{score_str}"
                )
            active_history_section = (
                "\n\nRecently explored directions (current session):\n"
                + "\n".join(active_lines)
            )

        system_msg = (
            "You are a research advisor for an automated algorithm "
            "evolution system. Your task is to select the most promising "
            "research directions from a list of candidates, balancing "
            "exploration of new ideas with exploitation of proven approaches."
        )
        user_msg = (
            f"Below are {len(proposed)} proposed research directions for "
            f"evolving a neural-network-based autobidding algorithm. "
            f"Select exactly {self._max_proposed_in_prompt} directions that are "
            f"most likely to yield significant improvements.\n\n"
            f"I am providing the full exploration history below so you can "
            f"analyze which themes/areas have been explored enough and which "
            f"deserve more attention. Use your own judgment to:\n"
            f"1. Identify saturated themes — areas explored many times with "
            f"diminishing returns, and deprioritize them\n"
            f"2. Spot promising but under-explored themes that deserve "
            f"more investment\n"
            f"3. Favor novel directions that differ from what has been tried\n"
            f"4. Consider feasibility — can it be implemented as a "
            f"blueprint change?\n"
            f"{archive_history_section}"
            f"{active_history_section}\n\n"
            f"Candidate directions:\n{numbered_directions}\n\n"
            f"Reply with ONLY the numbers of your top "
            f"{self._max_proposed_in_prompt} choices, one per line. "
            f"Example:\n2\n5\n11"
        )

        try:
            from llm.query import query as llm_query

            response = llm_query(msg=user_msg, system_msg=system_msg)
            selected_indices = _parse_selection_response(
                response, len(proposed), self._max_proposed_in_prompt,
            )
            selected = [proposed[i] for i in selected_indices]
            logger.info(
                "LLM selected %d/%d proposed directions: %s",
                len(selected),
                len(proposed),
                [s["direction"][:60] for s in selected],
            )
        except Exception as exc:
            logger.warning(
                "LLM direction selection failed (%s); "
                "falling back to most recent %d directions",
                exc,
                self._max_proposed_in_prompt,
            )
            selected = proposed[-self._max_proposed_in_prompt:]

        # Update cache
        self._top_proposed_cache_key = cache_key
        self._top_proposed_cache = selected
        return selected

    def _summarize_tried_directions(
        self,
        tried: List[Dict[str, Any]],
    ):
        """Summarize tried directions when there are too many.

        When the number of tried directions exceeds
        ``_MAX_TRIED_IN_PROMPT``, this method asks the LLM to produce
        a compact summary string. Otherwise it returns the list as-is.

        Returns:
            A summary string (when summarized) or the original list
            (when small enough to display verbatim).
        """
        if len(tried) <= self._max_tried_in_prompt:
            return tried

        # Check cache — invalidate when the tried set changes
        cache_key = frozenset(e["direction"] for e in tried)
        if cache_key == self._tried_summary_cache_key:
            return self._tried_summary_cache

        # Build the LLM prompt — include scores so the summarizer
        # can distinguish near-misses from outright failures.
        tried_lines = "\n".join(
            f"- {entry['direction']}"
            + (
                f" (best score: {entry['best_score']:.1f})"
                if entry.get("best_score") is not None
                else " (no score — runtime error)"
            )
            for entry in tried
        )

        system_msg = (
            "You are a research advisor for an automated algorithm "
            "evolution system. Summarize research directions concisely "
            "and accurately."
        )
        user_msg = (
            f"Below are {len(tried)} research directions that have been "
            f"tried but have not yet surpassed the current best score. "
            f"Note: some of these scored very close to the best and may "
            f"be promising with refinement — do NOT dismiss them as "
            f"failures.\n\n"
            f"Summarize them into a compact paragraph (3-5 sentences) "
            f"that captures:\n"
            f"1. The main themes/categories of approaches tried\n"
            f"2. Which directions showed promise (high scores) vs which "
            f"clearly underperformed\n"
            f"3. Suggestions for refinement rather than blanket avoidance\n\n"
            f"Tried directions:\n{tried_lines}\n\n"
            f"Reply with ONLY the summary paragraph, no headers or "
            f"bullet points."
        )

        try:
            from llm.query import query as llm_query

            response = llm_query(msg=user_msg, system_msg=system_msg)
            summary = response.strip()
            logger.info(
                "LLM summarized %d tried directions into %d chars",
                len(tried),
                len(summary),
            )
        except Exception as exc:
            logger.warning(
                "LLM tried-direction summarization failed (%s); "
                "falling back to most recent %d directions",
                exc,
                self._max_tried_in_prompt,
            )
            return tried[-self._max_tried_in_prompt:]

        # Update cache
        self._tried_summary_cache_key = cache_key
        self._tried_summary_cache = summary
        return summary

    # ── Compact prompt generation (LLM-summarized) ─────────────────

    def summarize_for_prompt(self) -> Optional[str]:
        """Produce a compact exploration guidance section for the main prompt.

        Instead of dumping the full exploration history into the main
        prompt (which inflates ``user_msg_len`` and can trigger gateway
        timeouts), this method:

        1. Collects the full exploration state (archive + active entries).
        2. Makes a **single** independent LLM call to distill it into
           a concise strategy recommendation (~200-300 words).
        3. Wraps the result in a short prompt section.

        The summary is cached so repeated calls within the same
        generation (same set of entries) do not trigger extra LLM
        queries.

        Returns ``None`` if the exploration log is empty.
        """
        if not self._entries and not self._archive:
            return None

        # Build a cache key from current state
        all_directions = tuple(
            (e["direction"], e["status"])
            for e in self._archive + self._entries
        )
        cache_key = hash(all_directions)
        if hasattr(self, "_summary_cache_key") and cache_key == self._summary_cache_key:
            return self._summary_cache_result

        # Collect full exploration state for the LLM
        history_lines = []

        if self._archive:
            history_lines.append("=== Archived directions ===")
            for entry in self._archive:
                status = entry["status"]
                score_str = (
                    f", score: {entry['best_score']:.1f}"
                    if entry.get("best_score") is not None
                    else ""
                )
                history_lines.append(
                    f"- [{status}] {entry['direction']}{score_str}"
                )

        for status_label in ("tried", "proposed"):
            entries = self.get_by_status(status_label)
            if entries:
                history_lines.append(f"\n=== {status_label.capitalize()} directions ===")
                for entry in entries:
                    score_str = (
                        f", score: {entry['best_score']:.1f}"
                        if entry.get("best_score") is not None
                        else ""
                    )
                    history_lines.append(
                        f"- [{status_label}] {entry['direction']}{score_str}"
                    )

        full_history = "\n".join(history_lines)

        system_msg = (
            "You are a research advisor for an automated algorithm "
            "evolution system. You produce concise, actionable guidance."
        )
        user_msg = (
            "Below is the full exploration history of a neural-network "
            "autobidding algorithm evolution run. Analyze it and produce "
            "a SHORT strategy recommendation (150-250 words) that tells "
            "the next generation:\n\n"
            "1. Which themes/areas have been explored enough — AVOID these\n"
            "2. Which tried directions showed promise and deserve "
            "refinement — BUILD ON these\n"
            "3. Which proposed directions are most worth trying next\n"
            "4. Any novel angles not yet explored\n\n"
            f"Exploration history:\n{full_history}\n\n"
            "Reply with ONLY the strategy recommendation paragraph. "
            "Be specific about direction names. No headers or bullet "
            "points — write a dense, informative paragraph."
        )

        try:
            from llm.query import query as llm_query

            summary = llm_query(msg=user_msg, system_msg=system_msg).strip()
            logger.info(
                "LLM summarized exploration log (%d entries) into %d chars",
                len(self._archive) + len(self._entries),
                len(summary),
            )
        except Exception as exc:
            logger.warning(
                "LLM exploration summary failed (%s); "
                "falling back to minimal prompt",
                exc,
            )
            # Fallback: just list proposed directions (very compact)
            proposed = self.get_by_status("proposed")
            if not proposed:
                summary = None
            else:
                summary = "Proposed directions to consider:\n" + "\n".join(
                    f"- {e['direction']}" for e in proposed[:3]
                )

        # Cache the result
        self._summary_cache_key = cache_key
        if summary:
            result = (
                "## Exploration Guidance\n"
                "Strategy recommendation based on exploration history:\n\n"
                f"{summary}"
            )
        else:
            result = None

        self._summary_cache_result = result
        return result

    # ── Full prompt formatting (for debugging/logging) ───────────────

    def format_for_prompt(self) -> Optional[str]:
        """Format the exploration log as a full prompt section.

        NOTE: This produces a verbose output with the complete exploration
        history. For injection into the main LLM prompt, use
        ``summarize_for_prompt()`` instead — it produces a compact
        LLM-summarized version that avoids inflating the prompt size.

        Returns None if both active log and archive are empty.

        The format includes:
        1. Full exploration history (all archived directions with outcomes)
        2. Active directions grouped by status (proposed, tried)

        The LLM receives the complete exploration history and uses its
        own judgment to identify saturated themes, promising areas, and
        novel directions — no hard-coded keyword statistics.

        When there are more than ``_MAX_PROPOSED_IN_PROMPT`` proposed
        directions, an LLM call selects the most promising subset to
        keep the prompt concise.
        """
        if not self._entries and not self._archive:
            return None

        tried = self.get_by_status("tried")
        proposed = self.get_by_status("proposed")

        lines = [
            "## Exploration Log",
            "Research directions discovered during evolution. "
            "Use this to guide your next experiment.",
            "",
        ]

        # ── Full exploration history from archive ──
        if self._archive:
            lines.append(
                "### 📜 Full Exploration History"
            )
            lines.append(
                "All previously explored directions and their outcomes. "
                "Analyze this history to identify which themes have been "
                "explored enough (saturated) and which deserve more "
                "attention. Use your own judgment — avoid repeating "
                "directions that have been tried many times with "
                "diminishing returns."
            )
            lines.append("")

            archived_effective = [
                e for e in self._archive if e["status"] == "effective"
            ]
            archived_other = [
                e for e in self._archive if e["status"] != "effective"
            ]

            if archived_effective:
                lines.append(
                    "**Effective directions (build on these):**"
                )
                for entry in archived_effective:
                    score_str = (
                        f" — score: {entry['best_score']:.1f}"
                        if entry.get("best_score") is not None
                        else ""
                    )
                    lines.append(f"- ✅ {entry['direction']}{score_str}")
                lines.append("")

            if archived_other:
                lines.append(
                    "**Other explored directions (tried/ineffective):**"
                )
                for entry in archived_other:
                    status_icon = "🔄" if entry["status"] == "tried" else "❌"
                    score_str = (
                        f" — score: {entry['best_score']:.1f}"
                        if entry.get("best_score") is not None
                        else ""
                    )
                    lines.append(
                        f"- {status_icon} [{entry['status']}] "
                        f"{entry['direction']}{score_str}"
                    )
                lines.append("")

        if tried:
            display_tried = self._summarize_tried_directions(tried)
            was_summarized = isinstance(display_tried, str)

            if was_summarized:
                lines.append(
                    f"### 🔄 Tried Directions Summary "
                    f"({len(tried)} directions condensed)"
                )
                lines.append(display_tried)
            else:
                lines.append(
                    "### 🔄 Tried (didn't beat baseline — "
                    "may need refinement)"
                )
                for entry in display_tried:
                    score_str = (
                        f" — score: {entry['best_score']:.1f}"
                        if entry["best_score"] is not None
                        else ""
                    )
                    lines.append(f"- {entry['direction']}{score_str}")
            lines.append("")

        if proposed:
            # Select top directions when the list is too long
            display_proposed = self._select_top_proposed(proposed)
            was_filtered = len(display_proposed) < len(proposed)

            if was_filtered:
                lines.append(
                    f"### 📋 Top Proposed Directions "
                    f"(selected {len(display_proposed)} "
                    f"from {len(proposed)} candidates)"
                )
            else:
                lines.append(
                    "### 📋 Proposed (not yet tried — consider exploring)"
                )
            for entry in display_proposed:
                lines.append(
                    f"- {entry['direction']} "
                    f"(proposed by {entry['proposed_by']})"
                )
            lines.append("")

        return "\n".join(lines)

    # ── Independent exploration direction generation ─────────────────

    def generate_new_directions(
        self,
        generation: int,
        generation_description: str,
        generation_score: float,
        baseline_score: float,
        web_search_directions: Optional[List[str]] = None,
        meta_summary: str = "",
        parent_blueprint_info: str = "",
        wiki_knowledge: str = "",
        higher_is_better: bool = True,
        stagnation_diagnosis: str = "",
        extra_directive: str = "",
    ) -> Tuple[List[str], Optional[Dict[str, str]], str]:
        """Generate new exploration directions via an independent LLM call.

        This method is called BEFORE the Blueprint LLM, at the start of
        each generation.  It uses a dedicated LLM call that receives
        either:

        **Wiki mode** (when ``wiki_knowledge`` is provided):
            Compiled knowledge from the Evolution Wiki — structured pages
            containing effective patterns, failure patterns, operator
            insights, and framework rules.  This replaces the raw
            exploration history with distilled, actionable knowledge.

        **Legacy mode** (fallback when wiki is empty):
            Full exploration history (archive + active entries) as raw
            direction entries.

        In both modes, the LLM also receives:
        - The parent generation's result (the blueprint being evolved)
        - The parent blueprint's design and data flow graph
        - Meta-summary and web-search directions (if available)

        The LLM outputs two parts:
        - **New direction**: a specific, actionable research direction
        - **Redundancy analysis**: identifies redundant or overly complex
          nodes/connections in the parent data flow graph

        Parameters
        ----------
        generation : int
            The upcoming generation number.
        generation_description : str
            Description of what the parent generation tried.
        generation_score : float
            The combined score achieved by the parent generation.
        baseline_score : float
            The current best score to compare against.
        web_search_directions : list of str, optional
            Directions extracted from academic literature via web search.
        meta_summary : str, optional
            Periodic meta-summary of the evolution trajectory.
        parent_blueprint_info : str, optional
            Formatted string describing the parent blueprint's design
            rationale and data flow graph.
        wiki_knowledge : str, optional
            Compiled knowledge from the Evolution Wiki.  When provided,
            replaces the raw exploration history in the prompt.

        Returns
        -------
        tuple of (list of str, dict or None, str, str)
            A tuple of (directions, llm_log_info, redundancy_analysis,
            web_search_query).  ``web_search_query`` is a short academic
            search query proposed by the Exploration LLM, or an empty
            string if no search is needed.
        """
        # ── Knowledge context ────────────────────────────────────
        # Prefer wiki knowledge (compiled, structured) over raw history
        # (individual direction entries).
        use_wiki = bool(wiki_knowledge)

        if use_wiki:
            knowledge_section = (
                f"## Compiled Evolution Knowledge\n\n"
                f"The following is compiled knowledge from all previous "
                f"evolution experiments — effective patterns, failure "
                f"patterns, operator insights, and framework constraints. "
                f"Use this to inform your proposal.\n\n"
                f"{wiki_knowledge}\n"
            )
        else:
            # Legacy: build raw exploration history
            history_lines = []

            if self._archive:
                history_lines.append("=== Archived (proven effective) ===")
                for entry in self._archive:
                    score_str = (
                        f", best_score: {entry['best_score']:.1f}"
                        if entry.get("best_score") is not None
                        else ""
                    )
                    history_lines.append(
                        f"- [✅ {entry['status']}] "
                        f"{entry['direction']}{score_str}"
                    )

            for status_label in ("tried", "proposed"):
                entries = self.get_by_status(status_label)
                if entries:
                    history_lines.append(
                        f"\n=== {status_label.capitalize()} "
                        f"directions ==="
                    )
                    for entry in entries:
                        score_str = (
                            f", best_score: {entry['best_score']:.1f}"
                            if entry.get("best_score") is not None
                            else ""
                        )
                        tried_str = (
                            f", tried_in: {entry['tried_in']}"
                            if entry.get("tried_in")
                            else ""
                        )
                        history_lines.append(
                            f"- [{status_label}] "
                            f"{entry['direction']}{score_str}{tried_str}"
                        )

            full_history = (
                "\n".join(history_lines) if history_lines else "(empty)"
            )
            knowledge_section = (
                f"## Full Exploration History\n\n{full_history}\n"
            )

        # Parent generation outcome (the blueprint we're evolving from)
        parent_outcome = ""
        if generation_description or generation_score > 0:
            if higher_is_better:
                is_improved = generation_score > baseline_score
            else:
                is_improved = generation_score < baseline_score
            outcome_label = "improved" if is_improved else "no improvement"
            parent_outcome = (
                f"\nParent generation result (the blueprint being "
                f"evolved from):\n"
                f"- Description: {generation_description}\n"
                f"- Score: {generation_score:.2f} "
                f"(baseline: {baseline_score:.2f}, {outcome_label})\n"
            )

        meta_section = ""
        if meta_summary and (not use_wiki):
            meta_section = (
                f"\nMeta-review of evolution trajectory:\n"
                f"{meta_summary}\n"
            )

        # Web search directions (if available)
        web_section = ""
        if web_search_directions:
            web_lines = "\n".join(
                f"- {d}" for d in web_search_directions
            )
            web_section = (
                f"\nAcademic literature suggestions:\n{web_lines}\n"
            )

        # Parent blueprint section (design + data flow graph)
        parent_section = ""
        if parent_blueprint_info:
            parent_section = (
                f"\nCurrent parent blueprint (this is the architecture "
                f"your proposed direction will be applied to):\n"
                f"{parent_blueprint_info}\n"
            )

        # ── System message ───────────────────────────────────────
        wiki_note = (
            "You will receive COMPILED KNOWLEDGE from the Evolution "
            "Wiki — structured pages that capture effective patterns, "
            "failure patterns, operator insights, and framework "
            "constraints from all previous experiments. This replaces "
            "a raw exploration history.\n\n"
            if use_wiki else
            "You will receive the full exploration history (what has "
            "been tried and what worked).\n\n"
        )

        system_msg = (
            "You are a senior algorithm architect for an automated "
            "algorithm evolution system that designs neural-network "
            "autobidding algorithms. Your job is to design the COMPLETE "
            "target algorithm for the next generation — thinking like "
            "an algorithm designer who understands the full picture.\n\n"
            f"{wiki_note}"
            "You will also receive:\n"
            "- The parent generation's result (score + full description)\n"
            "- The parent blueprint's design and data flow graph\n"
            "- A meta-review of the evolution trajectory (if available)\n"
            "- Suggestions from academic literature (if available)\n\n"
            "## ALGORITHM DESIGN PRINCIPLE (MOST IMPORTANT)\n"
            "You are an algorithm architect. Your output must describe "
            "the COMPLETE target algorithm — not just an incremental "
            "delta. Specifically:\n\n"
            "1. **Algorithm Overview**: Provide a FULL description of "
            "what the resulting algorithm should do end-to-end. This "
            "must cover the entire pipeline (encoding → processing → "
            "action prediction → loss), not just the new part. Write "
            "this as if explaining the algorithm to a new team member "
            "who has never seen the parent blueprint.\n\n"
            "2. **Core Insight**: Clearly state what NEW innovation "
            "this generation introduces compared to the parent. This "
            "is the key change — a new module, a new loss term, a "
            "new conditioning mechanism, etc.\n\n"
            "3. **Architecture Details**: Specify exactly how the new "
            "components integrate into the existing graph — which "
            "nodes they connect to, where they sit in the data flow, "
            "and what tensors they consume/produce.\n\n"
            "Think of it as: Algorithm Overview = the WHOLE algorithm "
            "(what does the complete system do?), Core Insight = the "
            "DELTA (what is new in this generation?).\n\n"
            "## DESIGN GUIDELINES\n"
            "- Evolution can either build on the parent or depart from "
            "it. ADDING a module, REPLACING a module, REMOVING a "
            "redundant node, swapping the conditioning mechanism, or "
            "switching the algorithmic paradigm (e.g. DT \u2192 IQL / "
            "AIGB) are ALL valid moves. Choose whichever best fixes the "
            "diagnosed weakness \u2014 do NOT default to merely stacking "
            "another module onto the parent.\n"
            "- Do NOT let failure patterns make you overly cautious. "
            "Failures often stem from implementation bugs (shape "
            "mismatches, wrong init_args), NOT from the idea "
            "itself being bad. Focus on what NEW ideas could work.\n"
            "- RESPECT framework constraints: if the knowledge wiki "
            "documents a constraint (e.g., dimension rules, required "
            "init_args), do NOT violate it.\n"
            "- Be specific enough that an engineer can directly "
            "implement it as a concrete neural network change.\n"
            "- Do NOT repeat directions that have already been tried "
            "(check the knowledge wiki or exploration history).\n"
            "- Ground your proposal in the parent blueprint's actual "
            "architecture — reference specific nodes or data flows.\n\n"
            "## EXPLORATION vs EXPLOITATION BALANCE (MANDATORY)\n"
            "The Evolution Wiki's overview contains an **Exploration "
            "Balance** table that shows how many attempts have been "
            "spent on each theme cluster. Each theme has a "
            "**Description** column that explains the DEFINING "
            "architectural patterns of that theme — what specific "
            "module types, network structures, or strategies make a "
            "direction belong to it. You MUST review this table "
            "before proposing your direction.\n\n"
            "- Read the Description column to understand what each "
            "theme covers. If your proposed direction uses the same "
            "architectural patterns described in an over-explored "
            "theme (high Share%), it IS that theme — even if you "
            "use different terminology or think the mechanism is "
            "slightly different.\n"
            "- If a theme cluster already accounts for a large "
            "proportion of total attempts (e.g., >30%), you MUST "
            "propose a direction in a DIFFERENT, under-explored "
            "theme. Do NOT continue deepening an over-explored "
            "theme unless it is still actively improving scores.\n"
            "- If most themes have been explored roughly equally, "
            "you may choose freely based on which theme shows the "
            "most promise (highest improvement rate or best scores).\n"
            "- Diversity is essential for escaping local optima. "
            "Even if one theme has produced the best scores so far, "
            "diminishing returns indicate it is time to explore "
            "fundamentally different approaches.\n"
            "- When choosing an under-explored direction, think "
            "creatively — consider entirely new paradigms, novel "
            "combinations of techniques, or ideas from the "
            "literature section of the wiki."
        )

        # Inject stagnation diagnosis when evolution has plateaued
        if stagnation_diagnosis:
            system_msg += (
                "\n\n## ⚠️ STAGNATION DETECTED — DIAGNOSTIC MODE\n"
                "Evolution has stalled for multiple generations. Before "
                "proposing a new direction, you MUST first analyze WHY "
                "the current architecture is failing to improve:\n\n"
                f"{stagnation_diagnosis}\n\n"
                "Based on this diagnosis, your proposed direction should "
                "address a SPECIFIC identified weakness rather than "
                "adding arbitrary new modules. Think about:\n"
                "1. Is the bottleneck in representation (features don't "
                "capture the right information)?\n"
                "2. Is it in decision-making (the model has the right "
                "features but makes wrong predictions)?\n"
                "3. Is it in generalization (works on some budget levels "
                "but not others — why?)?\n"
                "4. Is the architecture too complex (overfitting / "
                "gradient issues from too many parameters)?\n\n"
                "Your direction must include a HYPOTHESIS about what "
                "specific behavioral deficit it aims to fix, not just "
                "'add module X'. Format: 'HYPOTHESIS: [what's wrong] → "
                "SOLUTION: [architectural change to fix it]'"
            )

        # Build output format instructions
        output_format = (
            "Reply in EXACTLY this format (no other text):\n\n"
            "<DIRECTION>\n"
            "Your ONE specific, actionable research direction.\n\n"
            "**Algorithm Overview**: Describe the COMPLETE target "
            "algorithm end-to-end — what the full system does from "
            "input to output, including both existing and new "
            "components. This should read like a self-contained "
            "algorithm description (same level of detail as a "
            "blueprint's meta.description).\n\n"
            "**Core Insight**: State the key innovation introduced "
            "in this generation — what is NEW compared to the "
            "parent. One or two sentences.\n\n"
            "**Architecture Changes**: Specify exactly what new "
            "modules/losses/mechanisms to add or modify, where they "
            "connect in the data flow graph, and what tensors they "
            "consume/produce.\n"
            "</DIRECTION>\n\n"
            "<WEB_SEARCH>\n"
            "A single academic search query for finding "
            "relevant papers on arXiv / Semantic Scholar that could "
            "inform the NEXT generation's exploration. Use standard "
            "academic terminology. If no search is needed, write NONE.\n"
            "</WEB_SEARCH>"
        )

        directive_section = ""
        if extra_directive:
            directive_section = (
                "## \u26d4 MANDATORY REDIRECTION (HIGHEST PRIORITY)\n"
                f"{extra_directive}\n\n"
            )

        user_msg = (
            f"{directive_section}"
            f"{knowledge_section}\n"
            f"{parent_outcome}"
            f"{parent_section}"
            f"{meta_section}"
            f"{web_section}\n"
            f"Based on all the information above, design the next "
            f"generation's algorithm. Provide a COMPLETE algorithm "
            f"description (Algorithm Overview) and the specific "
            f"innovation (Core Insight), grounded in the parent "
            f"blueprint's architecture.\n\n"
            f"{output_format}"
        )

        try:
            from llm.query import query as llm_query

            response = llm_query(msg=user_msg, system_msg=system_msg)

            llm_log_info = {
                "system_msg": system_msg,
                "user_msg": user_msg,
                "response": response,
            }

            # Parse redundancy analysis
            redundancy_analysis = self._extract_between(
                response, "<REDUNDANCY_ANALYSIS>", "</REDUNDANCY_ANALYSIS>"
            ) or ""
            redundancy_analysis = redundancy_analysis.strip()

            # Parse direction (from <DIRECTION> tag)
            direction_text = self._extract_between(
                response, "<DIRECTION>", "</DIRECTION>"
            ) or ""

            directions = []
            # Try parsing from <DIRECTION> tag first
            if direction_text:
                for line in direction_text.strip().splitlines():
                    cleaned = line.strip().lstrip("-•*0123456789.) ")
                    if cleaned and self._is_valid_direction(cleaned):
                        directions.append(cleaned)

            # Fallback: parse from raw response (backward compatibility)
            if not directions:
                for line in response.strip().splitlines():
                    cleaned = line.strip().lstrip("-•*0123456789.) ")
                    if cleaned and self._is_valid_direction(cleaned):
                        directions.append(cleaned)

            # Parse web search query (from <WEB_SEARCH> tag)
            web_search_query = self._extract_between(
                response, "<WEB_SEARCH>", "</WEB_SEARCH>"
            ) or ""
            web_search_query = web_search_query.strip()
            if web_search_query.upper() == "NONE":
                web_search_query = ""
            if web_search_query:
                logger.info(
                    "Exploration LLM proposed web search query for "
                    "gen_%d: %s",
                    generation,
                    web_search_query[:120],
                )

            if directions:
                logger.info(
                    "Exploration LLM proposed %d new directions for gen_%d",
                    len(directions),
                    generation,
                )
            else:
                logger.warning(
                    "Exploration LLM returned no valid directions for gen_%d",
                    generation,
                )

            if redundancy_analysis and redundancy_analysis.lower() != (
                "no redundancy detected."
            ):
                logger.info(
                    "Exploration LLM identified redundancy in parent "
                    "blueprint for gen_%d",
                    generation,
                )

            return directions, llm_log_info, redundancy_analysis, web_search_query

        except Exception as exc:
            logger.warning(
                "Exploration direction generation failed (%s); "
                "skipping for gen_%d",
                exc,
                generation,
            )
            return [], None, "", ""
