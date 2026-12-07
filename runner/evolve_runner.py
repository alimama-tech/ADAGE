import json
import logging
import os
import re
import shutil
import yaml
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from llm.query import LLMOutputLimitError

logger = logging.getLogger(__name__)


class LLMNetworkError(Exception):
    """Raised when an LLM call fails due to a network-level error.

    This is distinct from LLM response parsing failures: network errors
    are transient and should be retried without consuming a fallback
    attempt, whereas parsing failures indicate the LLM returned an
    unusable response and warrant a patch_type fallback.
    """
    pass


class LLMEmptyResponseError(LLMNetworkError):
    """Raised when the LLM returns an empty or truncated response.

    Subclasses ``LLMNetworkError`` so that existing ``except
    LLMNetworkError`` handlers automatically catch it.  The empty
    response is often caused by transient network instability (e.g.
    connection reset mid-stream, server-side load shedding) and
    should be retried with a cooldown.
    """
    pass


def _clean_description_markdown(text: str) -> str:
    """Remove markdown formatting from LLM-generated description text.

    The LLM sometimes wraps its ``<DESCRIPTION>`` output in markdown
    headings (``**Core Insight**``, ``**Proposed Innovation**``) which
    is inappropriate for the ``meta.description`` field of a blueprint.
    This helper strips those artefacts while preserving the actual
    descriptive content.
    """
    if not text:
        return text
    # Remove bold markdown headers like "**Core Insight**\n"
    cleaned = re.sub(
        r"\*\*[A-Za-z ]+\*\*\s*\n?",
        "",
        text,
    )
    # Remove leading/trailing whitespace and collapse multiple newlines
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


# ============================================================================
# LLM Prompt Templates — loaded from prompts/*.txt
# ============================================================================
from prompts import (
    BLUEPRINT_DIFF_SYS_FORMAT,
    BLUEPRINT_FULL_SYS_FORMAT,
    BLUEPRINT_EVOLUTION_SYSTEM_MSG,
    BLUEPRINT_EVOLUTION_USER_MSG,
    BLUEPRINT_CROSS_SYS_FORMAT,
    BLUEPRINT_CROSS_USER_MSG,
    BLUEPRINT_FIX_SYSTEM_MSG,
    BLUEPRINT_FIX_USER_MSG,
    BLUEPRINT_PATCH_TYPES,
    BLUEPRINT_PATCH_PROBS,
)

# ============================================================================
# Multi-Stage Evolution Configuration — Default values
# ============================================================================
# These defaults are used when no evolution_stages config is provided.
# Override via evolve_config.yaml → evolution_stages section.

_DEFAULT_EVOLUTION_STAGES = {
    "explore": {
        "description": "Early exploration — try fundamentally different ideas",
        "ratio": (0.0, 0.20),
        "patch_probs": [0.2, 0.7, 0.1],
        "parent_strategy": "diverse",
    },
    "deepen": {
        "description": "Mid-stage — deepen the most promising directions",
        "ratio": (0.20, 0.55),
        "patch_probs": [0.5, 0.3, 0.2],
        "parent_strategy": "top_k",
    },
    "combine": {
        "description": "Late-stage — combine successful elements via crossover",
        "ratio": (0.55, 0.80),
        "patch_probs": [0.3, 0.2, 0.5],
        "parent_strategy": "diverse",
    },
    "refine": {
        "description": "Final — fine-tune the best architecture",
        "ratio": (0.80, 1.0),
        "patch_probs": [0.7, 0.15, 0.15],
        "parent_strategy": "best",
    },
}

def _build_evolution_stages(stages_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Build EVOLUTION_STAGES dict from config, falling back to defaults."""
    if not stages_cfg:
        return dict(_DEFAULT_EVOLUTION_STAGES)
    result = {}
    for name, stage_def in stages_cfg.items():
        ratio_raw = stage_def.get("ratio", [0.0, 1.0])
        result[name] = {
            "description": stage_def.get("description", name),
            "ratio": tuple(ratio_raw) if isinstance(ratio_raw, list) else ratio_raw,
            "patch_probs": stage_def.get("patch_probs", [0.33, 0.34, 0.33]),
            "parent_strategy": stage_def.get("parent_strategy", "best"),
        }
    return result


# ============================================================================
# Blueprint Evolution Runner
# ============================================================================

class BlueprintEvolutionRunner:
    """Coordinates blueprint-based evolution.

    Args:
        seed_blueprint_path: Path to the initial seed blueprint (JSON or YAML).
        workspace_dir: Directory for evolution outputs.
        num_generations: Number of evolution generations.
        llm_client: LLM client for generating diffs. Can be:
            - None: no LLM, manual evolution only
            - A callable with signature (msg, system_msg) -> response
        llm_models: List of LLM model names for rotation (e.g. ["gpt-4.1"]).
        llm_kwargs: Legacy options retained for API compatibility; the built-in
            client uses the llm config section for max_tokens/serialize_calls.
        task_sys_msg: Optional task-specific system message.
        data_path: Path to training data CSV.
        device: PyTorch device string.
    """

    def __init__(
        self,
        seed_blueprint_path: str,
        workspace_dir: str,
        num_generations: int = 20,
        llm_client=None,
        llm_models: Optional[List[str]] = None,
        llm_kwargs: Optional[Dict[str, Any]] = None,
        task_sys_msg: Optional[str] = None,
        data_path: Optional[str] = None,
        device: Optional[str] = None,
        eval_config: Optional[Dict[str, Any]] = None,
        training_config: Optional[Dict[str, Any]] = None,
        web_search_config: Optional[Dict[str, Any]] = None,
        parent_selection_config: Optional[Dict[str, Any]] = None,
        evolution_stages_config: Optional[Dict[str, Any]] = None,
        meta_summary_config: Optional[Dict[str, Any]] = None,
        fix_loop_config: Optional[Dict[str, Any]] = None,
        exploration_log_config: Optional[Dict[str, Any]] = None,
        initial_overview_path: Optional[str] = None,
        env_constants: Optional[Dict[str, Any]] = None,
        prompts_config: Optional[Dict[str, Any]] = None,
        baselines_config: Optional[Dict[str, Any]] = None,
    ):
        self.seed_blueprint_path = seed_blueprint_path
        self.workspace_dir = workspace_dir
        self.num_generations = num_generations
        self.task_sys_msg = task_sys_msg or BLUEPRINT_EVOLUTION_SYSTEM_MSG
        self.data_path = data_path
        self.device = device
        self.eval_config = eval_config or {}
        self.training_config = training_config or {}
        self.env_constants = env_constants or {}

        # ── Metric Direction ──
        # higher_is_better=True (default): max combined_score is best
        # higher_is_better=False: min combined_score is best (e.g. MAE)
        self._higher_is_better: bool = bool(
            self.eval_config.get("higher_is_better", True)
        )

        # ── Evolution Stages (from config or defaults) ──
        self.evolution_stages = _build_evolution_stages(evolution_stages_config)

        # LLM configuration
        self.llm_models = llm_models or []
        self.llm_kwargs = llm_kwargs or {}
        self._llm_call_index = 0

        # Initialize LLM client
        if llm_client is not None:
            self.llm_client = llm_client
        elif self.llm_models:
            self.llm_client = self._create_llm_client()
        else:
            self.llm_client = None

        # Create workspace
        os.makedirs(workspace_dir, exist_ok=True)
        self.generations_dir = os.path.join(workspace_dir, "generations")
        self.generated_lib_dir = os.path.join(workspace_dir, "generated_lib")
        self.logs_dir = os.path.join(workspace_dir, "logs")

        # Main evolution log (shared across all generations)
        os.makedirs(self.logs_dir, exist_ok=True)
        os.makedirs(self.generated_lib_dir, exist_ok=True)
        os.makedirs(self.generations_dir, exist_ok=True)

        # Track per-generation generated_lib directory for the current gen
        self._current_gen_lib_dir: Optional[str] = None

        # Evolution state
        self.population: List[Dict[str, Any]] = []
        self._failed_generations: List[Dict[str, Any]] = []
        self.generation = 0
        self._latest_node_schema: Optional[Dict[str, Any]] = None

        # ── Exploration Log (LLM-driven search space) ──
        from runner.exploration_log import ExplorationLog
        self._exploration_log = ExplorationLog(
            workspace_dir, config=exploration_log_config,
        )
        self._last_llm_description: str = ""  # set by _generate_patch/_generate_cross_patch
        self._current_exploration_direction: Optional[str] = None  # set by Exploration LLM each gen
        self._current_redundancy_analysis: str = ""  # set by Exploration LLM each gen
        # ── Evolution Wiki (LLM-maintained knowledge base) ──
        from runner.evolution_wiki import EvolutionWiki
        seed_blueprint_dir = os.path.dirname(os.path.abspath(seed_blueprint_path))
        self._seed_blueprint_dir = seed_blueprint_dir
        _prompts_cfg = prompts_config or {}
        self._evolution_wiki = EvolutionWiki(
            workspace_dir,
            seed_blueprint_dir=seed_blueprint_dir,
            initial_overview_path=initial_overview_path,
            blueprint_output_rules=_prompts_cfg.get("blueprint_output_rules"),
            framework_rules_extra=_prompts_cfg.get("framework_rules_extra"),
            higher_is_better=self._higher_is_better,
        )

        # ── Algorithm-specific dimension rules ──
        # Loaded from the seed blueprint directory's *_dimension_rules.md
        # and injected into prompt templates at
        # {algorithm_dimension_rules} placeholders.
        self._algorithm_dimension_rules = self._load_algorithm_dimension_rules()
        # Apply to task_sys_msg (evolution_system_msg.txt template)
        self.task_sys_msg = self.task_sys_msg.replace(
            "{algorithm_dimension_rules}",
            self._algorithm_dimension_rules,
        )

        # ── Prompt placeholder values for sys_format templates ──
        # These are injected into BLUEPRINT_FULL_SYS_FORMAT, CROSS_SYS_FORMAT,
        # and FIX_SYSTEM_MSG at usage time via _apply_prompt_placeholders().
        _default_output_rules = (
            '- The graph MUST have a node whose key is `"predicted_actions"` '
            'as the final action output (the node key IS its output name).'
        )
        self._prompt_blueprint_output_rules = _prompts_cfg.get(
            "blueprint_output_rules", _default_output_rules
        )
        self._prompt_blueprint_example = _prompts_cfg.get(
            "blueprint_example", ""
        )

        # ── Baselines (task-isolated per-item baselines) ──
        _baselines = baselines_config or {}
        self._baseline_per_item: Dict[str, float] = {}
        for key in ("per_budget_gmv", "per_budget_score_beta2", "per_target_score"):
            if key in _baselines:
                self._baseline_per_item = {
                    str(k): float(v) for k, v in _baselines[key].items()
                }
                break
        self._baseline_combined: Optional[float] = (
            float(_baselines["combined"]) if "combined" in _baselines else None
        )

        # Inject baselines into eval_config so evaluate.py can use them
        # in _build_feedback() for task-specific baseline comparison.
        if self._baseline_per_item:
            self.eval_config["baseline_per_budget"] = dict(self._baseline_per_item)
        if self._baseline_combined is not None:
            self.eval_config["baseline_combined"] = self._baseline_combined

        # ── Stagnation Detection ──
        self._best_score_so_far: float = (
            float("inf") if not self._higher_is_better else 0.0
        )
        self._best_gen_so_far: int = 0
        self._gens_since_improvement: int = 0

        # ── LLM Meta-Summarizer ──
        ms_cfg = meta_summary_config or {}
        self._meta_summary_cache: Optional[str] = None
        self._meta_summary_enabled: bool = bool(ms_cfg.get("enabled", False))
        self._meta_summary_interval: int = int(ms_cfg.get("interval", 10))
        self._meta_summary_last_gen: int = 0


        # ── Fix Loop / Retry Configuration ──
        fl_cfg = fix_loop_config or {}
        self.MAX_FIX_ATTEMPTS: int = int(fl_cfg.get("max_fix_attempts", 2))
        self.MAX_OVERALL_ATTEMPTS: int = int(fl_cfg.get("max_overall_attempts", 3))
        self.NETWORK_ERROR_COOLDOWN: int = int(fl_cfg.get("network_error_cooldown", 60))

        # ── Web Search (optional async literature search) ──
        ws_cfg = web_search_config or {}
        self._web_search_enabled: bool = bool(ws_cfg.get("enabled", False))
        self._web_search_interval: int = int(ws_cfg.get("search_interval", 10))
        self._web_search_max_papers: int = int(ws_cfg.get("max_papers", 5))
        self._web_search_sources: List[str] = list(
            ws_cfg.get("sources", ["arxiv", "semantic_scholar"])
        )
        # Keep API credentials out of task configuration files.  Semantic
        # Scholar works without a key at a lower rate limit.
        self._web_search_s2_api_key: str = os.environ.get(
            "SEMANTIC_SCHOLAR_API_KEY", ""
        ).strip()
        self._web_search_directions: List[str] = []
        self._web_search_thread: Optional[Any] = None
        self._web_search_last_gen: int = -self._web_search_interval
        self._web_search_query_history: List[str] = []
        # Bounded LRU-ish dedup buffer for paper titles seen across all
        # past searches.  Using an unbounded list (the original design)
        # would grow O(searches × max_papers) — at 100 gens with
        # interval=5 and 5 papers per source, that's 100×3×5 = 1500
        # entries minimum, which is fine on its own but is also passed
        # by reference into every async_search_papers call as
        # ``exclude_titles``, scaling per-search filter cost linearly.
        # The cap below keeps it bounded; old titles fall off naturally.
        self._web_search_seen_titles: List[str] = []
        self._web_search_seen_titles_max: int = int(
            ws_cfg.get("seen_titles_max", 200)
        )

        # ── Parent Selection (configurable hyperparameters) ──
        ps_cfg = parent_selection_config or {}
        self.PARENT_SELECTION_LAMBDA = float(
            ps_cfg.get("lambda", 5.0)
        )
        self.PARENT_SELECTION_NOVELTY_EXP = float(
            ps_cfg.get("novelty_exponent", 0.6)
        )
        self.PARENT_SELECTION_MAX_LOGIT = float(
            ps_cfg.get("max_logit", 5.0)
        )
        # ── Adaptive novelty (anti exploitation collapse) ──
        # When the run stagnates for N gens without improvement, the
        # novelty exponent is boosted to push selection away from
        # over-exploited parents.  Both kick-in threshold and step are
        # configurable so different runs (short vs long) can tune them.
        # boost formula:
        #   exp_eff = base_exp + boost_step * floor(stagnation / threshold)
        #   exp_eff = min(exp_eff, max_novelty_exp)
        self.PARENT_SELECTION_STAGNATION_THRESHOLD = int(
            ps_cfg.get("stagnation_threshold", 5)
        )
        self.PARENT_SELECTION_NOVELTY_BOOST_STEP = float(
            ps_cfg.get("novelty_boost_step", 0.4)
        )
        self.PARENT_SELECTION_MAX_NOVELTY_EXP = float(
            ps_cfg.get("max_novelty_exponent", 2.0)
        )
        # Per-parent children cap: when a single parent has been chosen
        # this many times it becomes ineligible (chance=0) until at
        # least one new improvement happens elsewhere.  Prevents one
        # high-scoring lineage from monopolising the population.  Set
        # to 0 to disable.
        self.PARENT_SELECTION_MAX_CHILDREN = int(
            ps_cfg.get("max_children_per_parent", 0)
        )
        # ── Quality Gate ──
        # Candidates with score < best_score × ratio are excluded from
        # parent selection.  Prevents low-scoring individuals from
        # wasting evolution budget.  0.0 = disabled.
        self.PARENT_SELECTION_QUALITY_GATE_RATIO = float(
            ps_cfg.get("quality_gate_ratio", 0.0)
        )
        # ── Forced-Exploration Incubation Grace ──
        # When the semantic novelty gate forces a generation into a new
        # theme, that generation (and its descendants for a few gens) is
        # exempt from the quality gate, so a low-scoring first attempt at
        # ── Stagnation Lambda Boost ──
        # When stagnation is detected, multiply lambda by this factor
        # (in addition to the novelty exponent boost).
        self.PARENT_SELECTION_STAGNATION_LAMBDA_BOOST = float(
            ps_cfg.get("stagnation_lambda_boost", 1.0)
        )
        # Whether to reset children counts during stagnation, giving
        # high-scoring parents fresh chances.
        self.PARENT_SELECTION_STAGNATION_RESET_CHILDREN = bool(
            ps_cfg.get("stagnation_reset_children", False)
        )
        # ── Offspring Quality Feedback (adaptive) ──
        # Penalise parents whose offspring produce relatively low average
        # scores compared to OTHER parents' offspring.
        #
        # Algorithm:
        #   1. For each parent with >= min_children offspring, compute the
        #      mean offspring score.
        #   2. Compute the median and MAD of all these mean scores.
        #   3. Apply sigmoid: penalty_i = sigmoid(lambda * (avg_i - median) / MAD)
        #      → parents with below-median offspring get penalty < 0.5
        #      → parents with above-median offspring get penalty > 0.5
        #   4. Parents with < min_children offspring get penalty = 1.0 (neutral).
        #
        # This is fully adaptive — no hardcoded thresholds on absolute scores.
        # Set enabled=false to disable entirely.
        self.PARENT_SELECTION_OFFSPRING_QUALITY_ENABLED = bool(
            ps_cfg.get("offspring_quality_enabled", True)
        )
        # Lambda controls sigmoid steepness (same semantics as parent selection lambda)
        self.PARENT_SELECTION_OFFSPRING_QUALITY_LAMBDA = float(
            ps_cfg.get("offspring_quality_lambda", 3.0)
        )
        # Minimum number of offspring before quality feedback kicks in.
        # Avoids statistical instability from 1-2 data points.
        self.PARENT_SELECTION_OFFSPRING_QUALITY_MIN_CHILDREN = int(
            ps_cfg.get("offspring_quality_min_children", 2)
        )

        # ── Cross Inspiration ──
        # Number of top-K blueprints to include as design summaries in
        # the crossover prompt (beyond the single partner).
        self.CROSS_NUM_INSPIRATIONS = int(
            ps_cfg.get("cross_num_inspirations", 0)
        )

    def _create_llm_client(self):
        """Create an LLM client wrapper using llm.query.

        Returns a lightweight wrapper that uses the local LLM query
        interface for blueprint evolution.

        Models rotate in the supplied order. Token limits and call
        serialisation are configured through llm.query.configure_from_config.
        Sampling parameters such as temperature are not sent to the provider.
        """
        try:
            from llm.query import query as ge_query
            from llm.query import DEFAULT_MODEL, configure_from_config
        except ImportError:
            logger.warning(
                "llm not available; LLM-based evolution disabled."
            )
            return None

        models = self.llm_models
        # Also support programmatic callers that pass only llm_models.
        # Preserve an explicitly configured auxiliary model.
        if not DEFAULT_MODEL:
            configure_from_config(None, default_model=models[0])

        class _ADAGELLMClient:
            """Thin wrapper around llm.query for blueprint evolution."""

            def __init__(self, model_list):
                self._models = model_list
                self._call_idx = 0

            def query(self, msg: str = "", system_msg: str = ""):
                model = self._models[self._call_idx % len(self._models)]
                self._call_idx += 1
                # Main calls use this model; auxiliary calls use DEFAULT_MODEL.
                return ge_query(
                    model_name=model,
                    msg=msg,
                    system_msg=system_msg,
                )

        return _ADAGELLMClient(models)

    @staticmethod
    def _copy_seed_as_json(src_path: str, dst_path: str) -> None:
        """Copy a seed blueprint to *dst_path* as JSON.

        If *src_path* is already a JSON file, it is copied directly.
        If it is a YAML file, it is loaded with the blueprint YAML loader,
        its ``!const`` tags are resolved, and the result is re-serialized as
        JSON so that the rest of the pipeline always operates on valid JSON
        blueprints.
        """
        if src_path.endswith(".json"):
            shutil.copy(src_path, dst_path)
            return

        # YAML seed — convert to JSON
        from executor.graph_executor import (
            _get_yaml_loader, _resolve_const_tags,
        )
        import yaml as _yaml

        with open(src_path, "r", encoding="utf-8") as fh:
            raw = _yaml.load(fh, Loader=_get_yaml_loader())

        # Resolve ConstTag objects so the dict is JSON-serializable
        constants = raw.get("constants", {})
        resolved = _resolve_const_tags(raw, constants)

        with open(dst_path, "w", encoding="utf-8") as fh:
            json.dump(resolved, fh, indent=2, default=str)

        logger.info(
            "Converted YAML seed blueprint to JSON: %s -> %s",
            src_path, dst_path,
        )

    def _load_seed_blueprint_dict(self) -> dict:
        """Load the seed blueprint as a Python dict, supporting both JSON and YAML."""
        with open(self.seed_blueprint_path, "r", encoding="utf-8") as f:
            content = f.read()

        if self.seed_blueprint_path.endswith(".json"):
            return json.loads(content)

        # YAML fallback
        from executor.graph_executor import _get_yaml_loader
        import yaml as _yaml
        return _yaml.load(content, Loader=_get_yaml_loader())

    def run(self):
        """Execute the full evolution loop."""
        # Append to the workspace's evolution log.
        log_filename = os.path.join(self.logs_dir, "evolution_run.log")
        file_handler = logging.FileHandler(
            log_filename, mode="a", encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logging.getLogger().addHandler(file_handler)
        # Also ensure our logger propagates to root
        logger.setLevel(logging.DEBUG)

        logger.info(f"Starting blueprint evolution: {self.num_generations} generations")
        logger.info(f"Seed blueprint: {self.seed_blueprint_path}")
        logger.info(f"Workspace: {self.workspace_dir}")
        logger.info(f"Log file: {log_filename}")

        # Generation 0: Load seed blueprint and evaluate
        gen0_dir = os.path.join(self.generations_dir, "gen_0")
        os.makedirs(gen0_dir, exist_ok=True)

        seed_bp_copy = os.path.join(gen0_dir, "blueprint.json")
        self._copy_seed_as_json(self.seed_blueprint_path, seed_bp_copy)
        self._inject_env_constants(seed_bp_copy)
        seed_metrics = self._evaluate_blueprint(
            seed_bp_copy, generation=0
        )
        gen0_canonical_path = seed_bp_copy

        if seed_metrics.get("error"):
            self._save_gen_meta(0, gen0_canonical_path, seed_metrics,
                                parent=None, patch_type="seed", partner=None)
            raise RuntimeError(
                f"Seed training/evaluation failed: {seed_metrics['error']}. "
                f"See {os.path.join(gen0_dir, 'error.log')}"
            )

        self.population.append({
            "generation": 0,
            "blueprint_path": gen0_canonical_path,
            "metrics": seed_metrics,
            "parent": None,
            "patch_type": "seed",
            "partner": None,
            "description": "Seed blueprint (baseline)",
        })
        logger.info(f"Generation 0/{self.num_generations}")
        logger.info(
            f"Gen 0 (seed): combined_score = {seed_metrics.get('combined_score', 0):.4f}"
        )
        self._save_gen_meta(0, gen0_canonical_path, seed_metrics,
                            parent=None, patch_type="seed", partner=None)

        # Initialize best score from seed evaluation
        seed_combined = seed_metrics.get("combined_score", 0)
        if seed_combined > 0:
            self._update_stagnation_state(0, seed_combined)

        # Evolution loop
        for gen in range(1, self.num_generations + 1):
            self.generation = gen
            logger.info(f"\n{'='*60}")
            logger.info(f"Generation {gen}/{self.num_generations}")
            logger.info(f"{'='*60}")

            try:
                self._evolve_one_generation(gen)
            except Exception as e:
                import traceback
                logger.error(
                    f"Generation {gen} failed: {e}\n"
                    f"{traceback.format_exc()}"
                )
                # Persist gen_meta.json even for uncaught exceptions so
                # that every generation directory has diagnostics.
                try:
                    gen_dir = os.path.join(
                        self.generations_dir, f"gen_{gen}"
                    )
                    os.makedirs(gen_dir, exist_ok=True)
                    fail_bp_path = os.path.join(gen_dir, "blueprint.json")
                    fail_metrics = {
                        "combined_score": 0.0,
                        "error": f"Uncaught exception: {e}",
                    }
                    self._save_gen_meta(
                        gen, fail_bp_path, fail_metrics,
                        parent=None, patch_type="unknown",
                        partner=None,
                    )
                except Exception:
                    pass
                continue

            # Log best score so far
            if self.population:
                best_so_far = self._best_of_scores(
                    p["metrics"].get("combined_score", self._worst_score())
                    for p in self.population
                )
                logger.info(
                    f"Best score after gen {gen}: {best_so_far:.4f}"
                )

        # Log final generation marker for visualization
        logger.info(f"\nGeneration {self.num_generations}/{self.num_generations} complete")

        # Summary
        self._print_summary()

    def _evolve_one_generation(self, generation: int):
        """Run a single evolution generation with validation and retry.

        Flow:
        1. Generate patch via LLM
        2. Apply patch to parent blueprint
        3. Validate YAML syntax
        4. Run preflight check (module loading, forward pass, etc.)
        5. If validation fails, feed error back to LLM for fix (up to MAX_FIX_ATTEMPTS)
        6. Evaluate the validated blueprint
        """
        # Clear per-generation transient state.  In particular,
        # _last_llm_description is set by _generate_patch /
        # _generate_cross_patch only AFTER a successful LLM response.
        # If every attempt of this generation fails before reaching
        # response parsing (e.g. all-network-error path), the previous
        # generation's description would otherwise leak into this gen's
        # failure ingest, exploration_log.record_outcome, and
        # population entry — corrupting the wiki and statistics.
        self._last_llm_description = ""
        self._current_exploration_direction = None
        self._current_redundancy_analysis = ""
        self._current_forced_exploration = False

        from edit.apply_diff import apply_diff_patch
        from edit.apply_full import apply_full_patch

        # Determine current evolution stage
        stage_name, stage_cfg = self._get_current_stage()
        logger.info(f"Evolution stage: {stage_name} — {stage_cfg['description']}")

        # All stages use the configured score- and novelty-based parent sampler.
        parent = self._select_parent()
        parent_bp_path = parent["blueprint_path"]


        # ── Per-generation generated_lib isolation ──
        # Each generation gets its own generated_lib/ directory so that
        # operator code changes in one generation cannot corrupt another.
        parent_generation = parent["generation"]
        self._prepare_gen_lib(generation, parent_generation)

        logger.info(
            f"Parent: Gen {parent['generation']}, "
            f"score={parent['metrics'].get('combined_score', 0):.4f}"
        )

        # Load parent blueprint
        with open(parent_bp_path, "r", encoding="utf-8") as f:
            parent_yaml = f.read()


        # Sample patch type using stage-specific probabilities
        stage_probs = stage_cfg.get("patch_probs", BLUEPRINT_PATCH_PROBS)

        # Guard: cross requires at least 2 valid blueprints
        valid_population = [
            p for p in self.population
            if p["metrics"].get("combined_score", 0) > 0
        ]
        if len(valid_population) < 2 and "cross" in BLUEPRINT_PATCH_TYPES:
            # Not enough parents for crossover — redistribute cross probability
            cross_idx = BLUEPRINT_PATCH_TYPES.index("cross")
            adjusted_probs = list(stage_probs)
            cross_prob = adjusted_probs[cross_idx]
            adjusted_probs[cross_idx] = 0.0
            # Redistribute to diff and full proportionally
            remaining = sum(adjusted_probs)
            if remaining > 0:
                adjusted_probs = [p / remaining for p in adjusted_probs]
            else:
                adjusted_probs = [1.0 / (len(adjusted_probs) - 1)
                                  if i != cross_idx else 0.0
                                  for i in range(len(adjusted_probs))]
            stage_probs = adjusted_probs

        patch_type = np.random.choice(
            BLUEPRINT_PATCH_TYPES, p=stage_probs
        )
        logger.info(f"Gen {generation}: Using patch_type={patch_type}")

        # Collect recent errors for context
        recent_errors = self._collect_recent_errors(max_entries=3)

        # Generate, apply, validate, and preflight — with fallback retry.
        #
        # Strategy: try the sampled patch_type first.  If it fails at any
        # stage (patch application, YAML validation, or preflight), fall
        # back to "full" rewrite mode for a second attempt.  This avoids
        # wasting an entire generation on a recoverable failure.
        #
        # For cross operations the fallback is also "full" (not cross again)
        # because cross failures are usually due to incompatible merges.

        partner = None  # only set for cross

        # ── Exploration LLM: generate ONE direction BEFORE Blueprint LLM ──
        # The Exploration LLM runs first, receiving the full exploration
        # history, previous generation results, meta review, and web
        # search directions.  It outputs ONE specific, actionable
        # direction that is stored as self._current_exploration_direction
        # and directly injected into the Blueprint LLM's prompt.
        self._current_exploration_direction = (
            self._generate_and_record_exploration_directions(
                generation, parent=parent,
            )
        )

        last_error = None  # track the last error for recording
        last_structured_dict = None  # track structured JSON from LLM

        # Use a while-loop instead of for-loop so that network errors
        # can retry without consuming a fallback attempt slot.
        overall_attempt = 0
        max_attempts = self.MAX_OVERALL_ATTEMPTS
        network_retry_budget = 2  # extra retries granted for network errors

        while overall_attempt < max_attempts:
            current_patch_type = patch_type if overall_attempt == 0 else "full"

            if overall_attempt > 0:
                logger.info(
                    f"Gen {generation}: Fallback attempt "
                    f"{overall_attempt + 1}/{max_attempts} "
                    f"using patch_type=full"
                )
                # Append the error from the previous attempt so the LLM
                # can see what went wrong and avoid repeating the mistake.
                if last_error:
                    recent_errors = (
                        recent_errors + f"\n- Gen {generation} (retry): {last_error}"
                        if recent_errors != "None"
                        else f"- Gen {generation} (retry): {last_error}"
                    )

            # --- Generate patch via LLM ---
            try:
                if current_patch_type == "cross":
                    partner = self._select_crossover_partner(parent)
                    patch_text, new_operator_code = self._generate_cross_patch(
                        parent_yaml, parent, partner,
                    )
                else:
                    patch_text, new_operator_code = self._generate_patch(
                        parent_yaml, "", current_patch_type,
                        previous_errors=recent_errors,
                    )
            except LLMOutputLimitError as limit_exc:
                last_error = f"[LLM/OUTPUT_LIMIT] {limit_exc}"
                logger.warning("Gen %d: %s", generation, last_error)
                overall_attempt += 1
                continue
            except LLMEmptyResponseError as empty_exc:
                # Empty response — almost certainly a transient
                # network issue.  Use the network retry budget with
                # a longer cooldown before retrying.
                last_error = (
                    f"[NETWORK/EMPTY_RESPONSE] LLM returned empty "
                    f"response (likely network instability): {empty_exc}"
                )
                if network_retry_budget > 0:
                    network_retry_budget -= 1
                    import time
                    cooldown = self.NETWORK_ERROR_COOLDOWN * 2
                    logger.warning(
                        f"Gen {generation}: Empty LLM response on "
                        f"attempt {overall_attempt + 1} "
                        f"(patch_type={current_patch_type}): {empty_exc}. "
                        f"Cooling down {cooldown}s then retrying same "
                        f"patch_type ({network_retry_budget} network "
                        f"retries left)"
                    )
                    time.sleep(cooldown)
                    continue
                else:
                    logger.error(
                        f"Gen {generation}: Network retry budget "
                        f"exhausted (empty response). "
                        f"Consuming fallback attempt."
                    )
                    overall_attempt += 1
                    continue
            except LLMNetworkError as net_exc:
                last_error = (
                    f"[NETWORK/CONNECTION] LLM network error: {net_exc}"
                )
                if network_retry_budget > 0:
                    network_retry_budget -= 1
                    import time
                    logger.warning(
                        f"Gen {generation}: Network error on attempt "
                        f"{overall_attempt + 1} "
                        f"(patch_type={current_patch_type}): {net_exc}. "
                        f"Cooling down {self.NETWORK_ERROR_COOLDOWN}s "
                        f"then retrying same patch_type "
                        f"({network_retry_budget} network retries left)"
                    )
                    time.sleep(self.NETWORK_ERROR_COOLDOWN)
                    # Do NOT increment overall_attempt — retry the
                    # same patch_type without consuming a fallback slot.
                    continue
                else:
                    logger.error(
                        f"Gen {generation}: Network retry budget "
                        f"exhausted. Consuming fallback attempt."
                    )
                    overall_attempt += 1
                    continue

            if patch_text is None:
                # The LLM returned a response but it could not be
                # parsed into a valid patch.  This may also be caused
                # by a truncated response due to network instability.
                # Give it one network-budget retry with cooldown
                # before consuming a fallback attempt.
                if network_retry_budget > 0:
                    network_retry_budget -= 1
                    import time
                    cooldown = self.NETWORK_ERROR_COOLDOWN
                    logger.warning(
                        f"Gen {generation}: LLM returned unparseable "
                        f"response (attempt {overall_attempt + 1}). "
                        f"May be network-related truncation. "
                        f"Cooling down {cooldown}s then retrying "
                        f"({network_retry_budget} network retries left)"
                    )
                    last_error = (
                        "[PARSE/POSSIBLY_TRUNCATED] LLM failed to "
                        "generate a valid patch (response may have "
                        "been truncated by network instability)"
                    )
                    time.sleep(cooldown)
                    continue
                else:
                    logger.warning(
                        f"LLM returned unparseable response "
                        f"(attempt {overall_attempt + 1}), "
                        f"no network retries left"
                    )
                    last_error = (
                        "[PARSE/LLM_OUTPUT] LLM failed to generate "
                        "a valid patch"
                    )
                    overall_attempt += 1
                    continue

            # Save new operator code if provided
            if new_operator_code:
                self._save_generated_operator(new_operator_code, generation, target_dir=self._current_gen_lib_dir)

            # --- Apply patch ---
            gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
            os.makedirs(gen_dir, exist_ok=True)
            patch_subdir = "patch" if overall_attempt == 0 else f"patch_retry_{overall_attempt}"
            patch_dir = os.path.join(gen_dir, patch_subdir)
            os.makedirs(patch_dir, exist_ok=True)

            updated_yaml = None
            num_applied = 0
            error_msg = None

            if current_patch_type == "diff":
                result = apply_diff_patch(
                    patch_str=patch_text,
                    original_str=parent_yaml,
                    patch_dir=patch_dir,
                    language="json",
                    verbose=True,
                )
                updated_yaml, num_applied, _, error_msg, _, _ = result
            else:
                # For full/cross: try structured JSON assembly first,
                # then fall back to legacy apply_full_patch.
                from edit.blueprint_assembler import (
                    parse_structured_response,
                    assemble_blueprint,
                )
                _, _, structured_dict, extra_code = (
                    parse_structured_response(patch_text)
                )
                last_structured_dict = structured_dict
                if structured_dict is not None:
                    logger.info(
                        "Using structured JSON assembly for "
                        f"patch_type={current_patch_type}"
                    )
                    if extra_code:
                        self._save_generated_operator(
                            extra_code, generation, target_dir=self._current_gen_lib_dir
                        )
                    try:
                        updated_yaml = assemble_blueprint(
                            parent_yaml, structured_dict
                        )
                        num_applied = 1
                        # Save raw JSON for debugging
                        json_path = os.path.join(
                            patch_dir, "structured.json"
                        )
                        with open(json_path, "w", encoding="utf-8") as jf:
                            json.dump(
                                structured_dict, jf, indent=2,
                                ensure_ascii=False,
                            )
                    except Exception as exc:
                        logger.warning(
                            f"Structured assembly failed: {exc}, "
                            "falling back to apply_full_patch"
                        )
                        error_msg = None  # reset for fallback

                # Fallback to legacy apply_full_patch if structured
                # assembly was not available or failed.
                if updated_yaml is None:
                    result = apply_full_patch(
                        patch_str=patch_text,
                        original_str=parent_yaml,
                        patch_dir=patch_dir,
                        language="yaml",
                        verbose=True,
                    )
                    updated_yaml, num_applied, _, error_msg, _, _ = result

            # For cross operations, write a marker file
            if current_patch_type == "cross" and partner is not None:
                cross_marker = os.path.join(patch_dir, "cross_partner.json")
                with open(cross_marker, "w", encoding="utf-8") as f:
                    json.dump({
                        "partner_generation": partner["generation"],
                        "partner_score": partner["metrics"].get(
                            "combined_score", 0
                        ),
                    }, f, indent=2)

            if error_msg or num_applied == 0:
                reason = error_msg or "No patches applied"
                logger.warning(
                    f"Patch application failed (attempt "
                    f"{overall_attempt + 1}): {reason}"
                )
                last_error = f"Patch application failed: {reason}"
                overall_attempt += 1
                continue  # fallback to next attempt

            logger.info(f"Applied {num_applied} patch(es) successfully")

            try:
                verified_yaml = self._verify_design_graph_consistency(
                    updated_yaml, generation,
                )
                if verified_yaml != updated_yaml:
                    updated_yaml = verified_yaml
                    logger.info(
                        f"Gen {generation}: Blueprint updated after "
                        "design-graph consistency fix"
                    )
            except Exception as exc:
                logger.warning(
                    f"Design-graph consistency check skipped: {exc}"
                )

            try:
                self._verify_operator_code(updated_yaml, generation)
            except Exception as exc:
                logger.warning(
                    f"Operator code verification skipped: {exc}"
                )

            # --- Strip JSON comments ---
            # LLMs frequently produce JSON with // or # comments,
            # which are not valid in standard JSON.  Clean them before
            # any further processing so that the saved blueprint and
            # all downstream consumers receive valid JSON.
            from edit.blueprint_assembler import strip_json_comments
            updated_yaml = strip_json_comments(updated_yaml)

            # --- JSON Validation ---
            json_error = self._validate_json(updated_yaml)
            if json_error:
                logger.warning(f"JSON validation failed: {json_error}")
                fixed = self._attempt_fix_loop(
                    parent_yaml, updated_yaml, json_error,
                    generation, current_patch_type,
                )
                if fixed is None:
                    last_error = f"JSON validation failed: {json_error}"
                    overall_attempt += 1
                    continue  # fallback to next attempt
                updated_yaml = fixed

            # --- Auto-fix dangling node references ---
            from edit.blueprint_assembler import (
                validate_and_fix_node_refs,
            )
            updated_yaml = validate_and_fix_node_refs(updated_yaml)

            # Save blueprint to generation directory
            gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
            os.makedirs(gen_dir, exist_ok=True)
            new_bp_path = os.path.join(gen_dir, "blueprint.json")
            with open(new_bp_path, "w", encoding="utf-8") as f:
                f.write(updated_yaml)
            self._inject_env_constants(new_bp_path)
            logger.info(f"New blueprint saved: {new_bp_path}")

            # --- Proactive Operator Generation ---
            # Before running preflight, detect any missing operators
            # in the blueprint and generate them upfront.  This avoids
            # the slower reactive path of "preflight fails → detect →
            # generate → re-run preflight".
            new_ops_spec = {}
            if last_structured_dict is not None:
                new_ops_spec = (
                    last_structured_dict.get("new_operators") or {}
                )
            missing_ops = self._find_missing_operators(updated_yaml)
            if missing_ops:
                logger.info(
                    f"Gen {generation}: Proactively generating "
                    f"{len(missing_ops)} missing operator(s) before "
                    f"preflight: "
                    f"{[m['class_path'] for m in missing_ops]}"
                )
                for missing_info in missing_ops:
                    class_path = missing_info["class_path"]
                    operator_spec = new_ops_spec.get(class_path)
                    self._generate_missing_operator_code(
                        missing_info, updated_yaml, generation,
                        operator_spec=operator_spec,
                    )

            # --- Preflight Check ---
            from evaluation.evaluate import run_preflight_check
            preflight_ok, preflight_msg, node_schema = run_preflight_check(
                new_bp_path, self._get_extra_lib_dirs()
            )
            # Only update the shared node schema when preflight succeeds.
            # A failed preflight may return a partial schema from a broken
            # blueprint, which would pollute the prompt for the next
            # generation with nodes that don't exist in the parent.
            if preflight_ok and node_schema:
                self._latest_node_schema = node_schema
                self._save_node_schema(node_schema, generation)

            if not preflight_ok:
                logger.warning(f"Preflight failed: {preflight_msg}")

                # If still not OK, try the fix loop
                if not preflight_ok:
                    fixed_yaml = self._attempt_fix_loop(
                        parent_yaml, updated_yaml, preflight_msg,
                        generation, current_patch_type,
                        run_preflight=True,
                    )
                    if fixed_yaml is not None:
                        # Fix loop succeeded (including preflight re-check)
                        with open(new_bp_path, "w", encoding="utf-8") as f:
                            f.write(fixed_yaml)
                        self._inject_env_constants(new_bp_path)
                        updated_yaml = fixed_yaml
                        preflight_ok = True
                    else:
                        last_error = f"Preflight failed: {preflight_msg}"
                        overall_attempt += 1
                        continue  # fallback to next attempt

            # If we reach here, everything passed
            logger.info("Preflight passed")
            # Update patch_type to reflect what actually succeeded
            patch_type = current_patch_type
            break
        else:  # while-loop exhausted without break — all attempts failed
            # All attempts exhausted — record failure.
            # Failed generations are NOT added to self.population so
            # they can never be selected as parents.  We record them
            # in _failed_generations for error reporting to the LLM
            # and persist metadata to disk for diagnostics.
            gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
            os.makedirs(gen_dir, exist_ok=True)
            new_bp_path = os.path.join(gen_dir, "blueprint.json")
            fail_metrics = {
                "combined_score": 0.0,
                "error": last_error or "All generation attempts failed",
            }
            self._failed_generations.append({
                "generation": generation,
                "metrics": fail_metrics,
                "parent": parent["generation"],
                "patch_type": patch_type,
            })
            logger.info(
                f"Gen {generation}: combined_score = 0.0000 "
                f"(all {self.MAX_OVERALL_ATTEMPTS} attempts failed)"
            )
            self._save_gen_meta(
                generation, new_bp_path, fail_metrics,
                parent=parent["generation"],
                patch_type=patch_type,
                partner=partner["generation"] if partner else None,
                forced_exploration=self._current_forced_exploration,
            )

            # Update exploration log even for failed generations
            try:
                self._exploration_log.record_outcome(
                    generation=generation,
                    description=self._last_llm_description,
                    score=0.0,
                    baseline_score=self._best_score_so_far,
                )
            except Exception:
                pass

            try:
                parent_combined = parent["metrics"].get("combined_score", 0)
                parent_desc = parent.get("description", "")
                # Read core_insight from the (failed) blueprint if available
                fail_core_insight = ""
                if new_bp_path and os.path.isfile(new_bp_path):
                    try:
                        with open(new_bp_path, "r", encoding="utf-8") as f:
                            fail_bp = json.load(f)
                        fail_core_insight = fail_bp.get("design", {}).get("core_insight", "")
                    except (json.JSONDecodeError, IOError):
                        pass
                self._evolution_wiki.ingest_generation(
                    generation=generation,
                    score=0.0,
                    baseline_score=self._best_score_so_far,
                    description=self._last_llm_description,
                    error_msg=last_error or "",
                    parent_generation=parent["generation"],
                    parent_score=parent_combined,
                    parent_description=parent_desc,
                    core_insight=fail_core_insight,
                )
            except Exception:
                pass

            return

        # Evaluate new blueprint
        metrics = self._evaluate_blueprint(new_bp_path, generation)

        partner_gen = partner["generation"] if partner else None
        self.population.append({
            "generation": generation,
            "blueprint_path": new_bp_path,
            "metrics": metrics,
            "parent": parent["generation"],
            "patch_type": patch_type,
            "partner": partner_gen,
            "description": self._last_llm_description,
            "forced_exploration": self._current_forced_exploration,
        })

        combined = metrics.get("combined_score", 0)
        parent_score = parent["metrics"].get("combined_score", 0)
        improvement = combined - parent_score
        logger.info(
            f"Gen {generation}: combined_score = {combined:.4f} "
            f"({'+'if improvement >= 0 else ''}{improvement:.4f} vs parent)"
        )
        self._save_gen_meta(generation, new_bp_path, metrics,
                            parent=parent["generation"],
                            patch_type=patch_type,
                            partner=partner_gen,
                            forced_exploration=self._current_forced_exploration)

        # ── Post-evaluation hooks ──

        # Update stagnation tracking
        self._update_stagnation_state(generation, combined)

        # Update exploration log with outcome
        try:
            self._exploration_log.record_outcome(
                generation=generation,
                description=self._last_llm_description,
                score=combined,
                baseline_score=self._best_score_so_far,
            )
        except Exception:
            pass

        try:
            parent_desc = parent.get("description", "")
            # Read core_insight from the evaluated blueprint
            gen_core_insight = ""
            if new_bp_path and os.path.isfile(new_bp_path):
                try:
                    with open(new_bp_path, "r", encoding="utf-8") as f:
                        gen_bp = json.load(f)
                    gen_core_insight = gen_bp.get("design", {}).get("core_insight", "")
                except (json.JSONDecodeError, IOError):
                    pass

            # Sync per-generation insight data so the wiki overview
            # can include LLM-clustered exploration balance data.
            try:
                direction_info = self._analyze_mutation_directions()
                self._evolution_wiki.update_exploration_stats(
                    direction_info.get("generation_insights", [])
                )
            except Exception:
                pass

            parent_per_budget = parent.get("metrics", {}).get(
                "per_budget_gmv"
            )
            self._evolution_wiki.ingest_generation(
                generation=generation,
                score=combined,
                baseline_score=self._best_score_so_far,
                description=self._last_llm_description,
                parent_generation=parent["generation"],
                parent_score=parent_score,
                parent_description=parent_desc,
                per_budget_scores=metrics.get("per_budget_gmv"),
                parent_per_budget_scores=parent_per_budget,
                core_insight=gen_core_insight,
            )
        except Exception as exc:
            logger.warning(
                "Evolution wiki ingest failed for gen %d: %s",
                generation, exc,
            )

        # Auto-update meta + design sections in the blueprint
        # Always update meta.description (even if score=0, so the
        # blueprint records what this generation tried).
        try:
            with open(new_bp_path, "r", encoding="utf-8") as f:
                bp_text = f.read()
            updated_bp = self._update_design_section(
                bp_text, generation, combined, patch_type
            )
            if updated_bp != bp_text:
                with open(new_bp_path, "w", encoding="utf-8") as f:
                    f.write(updated_bp)
        except Exception as exc:
            logger.debug(f"Design section update skipped: {exc}")

        # Run LLM meta-summarizer periodically
        self._run_meta_summarizer(generation)

        # NOTE: Web search is now triggered by the Exploration LLM
        # in _generate_exploration_direction(), not here.


    def _save_node_schema(
        self,
        schema: Dict[str, Any],
        generation: int,
    ):
        """Persist node data schema to disk.

        Saves to two locations:
        1. ``generations/gen_N/node_schema.json`` — per-generation snapshot
        2. ``node_schema.json`` — workspace-level latest schema (always
           overwritten so new operator code can reference it for testing)
        """
        # Per-generation copy
        gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
        os.makedirs(gen_dir, exist_ok=True)
        gen_schema_path = os.path.join(gen_dir, "node_schema.json")
        with open(gen_schema_path, "w", encoding="utf-8") as f:
            json.dump(schema, f, indent=2)

        # Workspace-level latest copy (easy to find for operator testing)
        ws_schema_path = os.path.join(self.workspace_dir, "node_schema.json")
        with open(ws_schema_path, "w", encoding="utf-8") as f:
            json.dump(schema, f, indent=2)

        logger.debug(
            f"Saved node_schema.json for gen {generation} "
            f"({len(schema)} nodes)"
        )

    def _load_algorithm_dimension_rules(self) -> str:
        """Load algorithm-specific dimension and framework rules.

        Scans the seed blueprint directory for ``*_dimension_rules.md``
        and ``*_framework_rules.md`` files and concatenates their content.
        The result is injected into prompt templates at
        ``{algorithm_dimension_rules}`` placeholders, keeping prompt
        files algorithm-agnostic.

        Both file types are loaded because framework rules (e.g., IQL's
        constraint that q_values must point directly to IQLQNetwork)
        are equally critical for the Blueprint LLM to produce valid
        blueprints.

        Returns
        -------
        str
            Combined rules content, or empty string if none.
        """
        seed_dir = getattr(self, "_seed_blueprint_dir", None)
        if not seed_dir or not os.path.isdir(seed_dir):
            return ""

        parts: list[str] = []
        for filename in sorted(os.listdir(seed_dir)):
            if filename.endswith("_dimension_rules.md") or filename.endswith("_framework_rules.md"):
                filepath = os.path.join(seed_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        parts.append(f.read().rstrip())
                    logger.info(
                        "Loaded algorithm rules from %s", filename
                    )
                except OSError as exc:
                    logger.warning(
                        "Failed to read rules file %s: %s",
                        filepath, exc,
                    )
        return "\n".join(parts)

    def _is_score_better(self, score_a: float, score_b: float) -> bool:
        """Return True if score_a is better than score_b.

        Respects _higher_is_better: if True, a > b is better;
        if False (e.g. MAE), a < b is better.
        """
        if self._higher_is_better:
            return score_a > score_b
        return score_a < score_b

    def _best_of_scores(self, scores) -> float:
        """Return the best score from an iterable of scores."""
        if self._higher_is_better:
            return max(scores)
        return min(scores)

    def _worst_score(self) -> float:
        """Return the worst possible score (used as initial/failure value)."""
        if self._higher_is_better:
            return 0.0
        return float("inf")

    def _apply_prompt_placeholders(self, template: str) -> str:
        """Replace shared prompt placeholders in sys_format templates.

        Handles ``{blueprint_output_rules}``, ``{blueprint_example}``, and
        ``{algorithm_dimension_rules}`` which appear in full_sys_format.txt,
        cross_sys_format.txt, and fix_system_msg.txt.
        """
        result = template.replace(
            "{blueprint_output_rules}",
            self._prompt_blueprint_output_rules,
        )
        result = result.replace(
            "{blueprint_example}",
            self._prompt_blueprint_example,
        )
        result = result.replace(
            "{algorithm_dimension_rules}",
            self._algorithm_dimension_rules,
        )
        return result

    def _format_node_schema(self) -> Optional[str]:
        """Format the latest node data schema for inclusion in LLM prompts.

        Returns a markdown section describing each graph node's output tensor
        shape and dtype, plus example test code that a new operator can use
        to verify dimensional compatibility.  Returns ``None`` if no schema
        has been captured yet.
        """
        schema = self._latest_node_schema
        if not schema:
            return None

        lines = ["## Graph Node Data Schema (from preflight forward pass)"]
        lines.append(
            "⚠️ Actual shapes are from the parent's preflight (batch=2, "
            "seq_len=10). The Declared column shows the symbolic shape "
            "from `expected_output` — use it as the canonical reference "
            "when the graph topology changes."
        )
        lines.append("")
        lines.append("| Node | Declared Shape | Actual Shape | Dtype | Note |")
        lines.append("|------|---------------|-------------|-------|------|")
        for node_name, info in schema.items():
            if node_name.startswith("_"):
                continue
            shape = info.get("shape", [])
            shape_str = "×".join(str(d) for d in shape)
            dtype_str = info.get("dtype", "?")
            declared = info.get("expected_output", "—")
            note = ""
            if len(shape) == 2:
                note = "⚠️ 2D — cannot Add with 3D tensor"
            lines.append(
                f"| {node_name} | {declared} | {shape_str} | {dtype_str} | {note} |"
            )

        # Shape warnings from annotation checking
        shape_warnings = schema.get("_shape_warnings", [])
        if shape_warnings:
            lines.append("")
            lines.append("### Shape Annotation Warnings")
            for w in shape_warnings:
                lines.append(f"- {w}")

        # Generate example test snippet so the LLM can verify new operators
        lines.append("")
        lines.append("### Testing a new operator locally")
        lines.append("```python")
        lines.append("import torch")

        node_names = [n for n in schema if n not in (
            "states", "actions", "returns_to_go", "timesteps", "attention_mask"
        ) and not n.startswith("_")]
        if node_names:
            example_node = node_names[0]
            example_info = schema[example_node]
            example_shape = example_info.get("shape", [2, 10, 64])
            lines.append(
                f"dummy = torch.randn({example_shape})  "
                f"# matches '{example_node}'"
            )
            lines.append("my_op = MyNewOperator(...)")
            lines.append("output = my_op(dummy)")
            lines.append(
                f"assert output.shape == dummy.shape"
            )
        lines.append("```")
        return "\n".join(lines)

    def _save_gen_meta(
        self,
        generation: int,
        blueprint_path: str,
        metrics: Dict[str, Any],
        parent: Optional[int] = None,
        patch_type: Optional[str] = None,
        partner: Optional[int] = None,
        forced_exploration: bool = False,
    ):
        """Persist generation metadata to gen_meta.json inside the gen dir.

        This file is the single source of truth for per-generation metadata
        and is consumed by downstream analysis tools.

        If the metrics contain an error, also writes a human-readable error.log
        to the generation directory for easy inspection.
        """
        gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
        os.makedirs(gen_dir, exist_ok=True)

        error_message = metrics.get("error")

        meta = {
            "generation": generation,
            "blueprint_path": blueprint_path,
            "combined_score": metrics.get("combined_score", 0.0),
            "parent": parent,
            "patch_type": patch_type,
            "partner": partner,
            "forced_exploration": forced_exploration,
            "error": error_message,
            "per_budget_gmv": metrics.get("per_budget_gmv", {}),
            "timestamp": datetime.now().isoformat(),
        }
        meta_path = os.path.join(gen_dir, "gen_meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        logger.debug(f"Saved gen_meta.json for gen {generation}")

        # Write a standalone error.log for easy human inspection
        if error_message:
            error_log_path = os.path.join(gen_dir, "error.log")
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Classify error for quick triage
            if error_message.startswith("[NETWORK/"):
                error_category = "NETWORK (transient — likely retryable)"
            elif error_message.startswith("[PARSE/"):
                error_category = "PARSE (LLM output issue)"
            elif "Preflight failed" in error_message:
                error_category = "PREFLIGHT (blueprint validation failure)"
            else:
                error_category = "OTHER"

            with open(error_log_path, "w", encoding="utf-8") as f:
                f.write(f"[{timestamp}] Generation {generation} Error\n")
                f.write("=" * 60 + "\n")
                f.write(f"Error Category: {error_category}\n")
                f.write(error_message + "\n")
                # Append diagnostic context for easier debugging
                f.write("\n--- Diagnostic Context ---\n")
                f.write(f"Parent: gen_{parent}\n")
                f.write(f"Patch type: {patch_type}\n")
                if partner is not None:
                    f.write(f"Cross partner: gen_{partner}\n")
                llm_log = os.path.join(gen_dir, "llm_interaction.log")
                if os.path.exists(llm_log):
                    f.write(f"LLM interaction log: {llm_log}\n")
                else:
                    f.write("LLM interaction log: not found "
                            "(LLM may not have been called)\n")
            logger.debug(f"Saved error.log for gen {generation}")

    def _save_generation_summary(
        self,
        generation: int,
        name: Optional[str],
        description: Optional[str],
    ):
        """Save a human-readable summary of this generation's core idea.

        Writes ``summary.txt`` to the generation directory containing the
        proposal name and the LLM's description of its algorithmic changes.
        This makes it easy to browse generations and understand what each
        one attempted without reading the full LLM interaction log.
        """
        if not name and not description:
            return

        gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
        os.makedirs(gen_dir, exist_ok=True)
        summary_path = os.path.join(gen_dir, "summary.txt")

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write(f"[{timestamp}] Generation {generation} Summary\n")
            f.write("=" * 60 + "\n\n")
            if name:
                f.write(f"Proposal: {name}\n\n")
            if description:
                f.write("Core Idea & Algorithm:\n")
                f.write("-" * 40 + "\n")
                f.write(description + "\n")
        logger.debug(f"Saved summary.txt for gen {generation}")

    # ==================================================================
    # Exploration Direction Generation (decoupled from Blueprint LLM)
    # ==================================================================

    def _format_parent_blueprint_info(
        self, parent: Optional[Dict[str, Any]]
    ) -> str:
        """Format the parent blueprint's design and data flow graph for
        the Exploration LLM prompt.

        Extracts the ``design`` section (core insight, key innovations)
        and the ``graph.nodes`` section (data flow graph showing how
        tensors flow between operators) from the parent blueprint.

        Parameters
        ----------
        parent : dict or None
            The selected parent entry from the population.

        Returns
        -------
        str
            A formatted string describing the parent's architecture,
            or an empty string if the parent is unavailable.
        """
        if parent is None:
            return ""

        parent_bp_path = parent.get("blueprint_path", "")
        parent_gen = parent.get("generation", "?")
        parent_score = parent.get("metrics", {}).get("combined_score", 0)

        logger.debug(
            f"_format_parent_blueprint_info: _baseline_per_item={self._baseline_per_item}, "
            f"parent_per_budget_keys={list(parent.get('metrics', {}).get('per_budget_gmv', {}).keys())}"
        )

        try:
            with open(parent_bp_path, "r", encoding="utf-8") as f:
                bp_text = f.read()
            bp = json.loads(bp_text)
        except Exception:
            return ""

        lines = [
            f"### Parent Blueprint (Gen {parent_gen}, "
            f"score={parent_score:.2f})",
        ]

        # Meta section — overall algorithm philosophy and principles
        meta = bp.get("meta", {})
        if meta.get("description"):
            meta_desc = meta["description"].strip()
            lines.append(
                f"\n**Algorithm Overview**: {meta_desc}"
            )

        # Design section — core insight and key innovations
        design = bp.get("design", {})
        if design.get("core_insight"):
            lines.append(f"\n**Core Insight** (this generation's innovation): {design['core_insight']}")

        innovations = design.get("key_innovations", [])
        if innovations:
            lines.append("\n**Key Innovations**:")
            for innov in innovations:
                if isinstance(innov, dict):
                    name = innov.get("name", "unnamed")
                    desc = innov.get("description", "")
                    lines.append(f"- {name}: {desc}")
                else:
                    lines.append(f"- {innov}")

        # Data Flow Graph — nodes and their connections
        graph = bp.get("graph", {})
        nodes = graph.get("nodes", {})
        if not nodes:
            # Try top-level graph_nodes (structured assembly format)
            nodes = bp.get("graph_nodes", {})

        if nodes:
            lines.append("\n**Data Flow Graph** (node → inputs):")
            for node_name, node_def in nodes.items():
                if not isinstance(node_def, dict):
                    continue
                class_path = node_def.get("class_path", "?")
                # Shorten class_path for readability
                short_class = class_path.rsplit(".", 1)[-1]
                inputs = node_def.get("inputs", {})
                input_str = ", ".join(
                    f"{k}←{v}" for k, v in inputs.items()
                ) if inputs else "(no inputs)"
                lines.append(
                    f"- **{node_name}** [{short_class}]: {input_str}"
                )

        # Training stages (if present)
        stages = graph.get("training_stages", [])
        if not stages:
            stages = bp.get("training_stages", [])
        if stages:
            lines.append("\n**Training Stages**:")
            for stage in stages:
                if not isinstance(stage, dict):
                    continue
                stage_name = stage.get("name", "?")
                loss_node = stage.get("loss_node", "?")
                trainable = stage.get("trainable_nodes", [])
                lines.append(
                    f"- {stage_name}: loss={loss_node}, "
                    f"trainable={trainable}"
                )

        # Per-item score comparison with task-specific baseline
        parent_per_budget = parent.get("metrics", {}).get(
            "per_budget_gmv", {}
        )
        if parent_per_budget and self._baseline_per_item:
            # Add metric definitions for auctionnet task (only when using semantic metric names)
            baseline_keys = set(self._baseline_per_item.keys())
            has_auctionnet_metrics = {"score_penalty", "Conversions"}.issubset(baseline_keys)

            if has_auctionnet_metrics:
                lines.append("\n## Metric Definitions")
                lines.append("- **score_penalty**: Mean CPA-penalized advertiser score (β=2). Per-advertiser formula: reward if CPA_real <= CPA_constraint; otherwise reward × (CPA_constraint / (CPA_real + 1e-10))^2.")
                lines.append("  Higher is better. Reflects both conversion volume and CPA compliance severity.")
                lines.append("- **Conversions**: Mean conversion count across evaluated advertisers. Higher is better.")
                lines.append("- **ExceedRate**: Fraction of advertisers violating CPA constraint. Lower is better.")
                lines.append("- **combined**: score_penalty + Conversions (ExceedRate excluded).")

            header = (
                "\n**Per-Item MAE vs Baseline** (lower is better):"
                if not self._higher_is_better
                else "\n**Per-Item Score vs Baseline**:"
            )
            lines.append(header)
            worst_key = None
            worst_pct = float("inf")

            # Define per-metric direction for AuctionNet task
            # ExceedRate is lower-is-better, others follow global setting
            auctionnet_lower_is_better_metrics = {"ExceedRate"} if has_auctionnet_metrics else set()

            for item_key in sorted(self._baseline_per_item.keys()):
                baseline_val = self._baseline_per_item[item_key]
                actual_val = parent_per_budget.get(item_key, 0.0)
                diff = actual_val - baseline_val
                pct = (
                    (diff / baseline_val) * 100
                    if baseline_val else 0
                )
                # Determine metric-specific direction
                # For AuctionNet: ExceedRate is lower-is-better
                # For other tasks: use global _higher_is_better setting
                if item_key in auctionnet_lower_is_better_metrics:
                    # Lower is better: negative diff = good (reduced)
                    is_good = diff <= 0
                    item_higher_is_better = False
                else:
                    # Use global setting
                    if self._higher_is_better:
                        is_good = diff >= 0
                        item_higher_is_better = True
                    else:
                        is_good = diff <= 0
                        item_higher_is_better = False

                marker = "✅" if is_good else "❌"
                lines.append(
                    f"- {marker} {item_key}: {actual_val:.4f} vs "
                    f"baseline {baseline_val:.4f} "
                    f"({diff:+.4f}, {pct:+.1f}%)"
                )
                # Compare signed improvements, so a decrease in ExceedRate
                # is not mistaken for a weakness against increasing scores.
                improvement_pct = pct if item_higher_is_better else -pct
                if baseline_val > 0 and improvement_pct < worst_pct:
                    worst_pct = improvement_pct
                    worst_key = item_key
            if worst_key is not None:
                lines.append(
                    f"- ⚠️ Weakest: {worst_key} (relative improvement {worst_pct:+.1f}%) "
                    f"— focus improvements here"
                )
            baseline_combined = self._baseline_combined or sum(
                self._baseline_per_item.values()
            )
            overall_diff = parent_score - baseline_combined
            lines.append(
                f"- Overall: {parent_score:.4f} vs baseline "
                f"{baseline_combined:.4f} "
                f"({overall_diff:+.4f})"
            )
        elif parent_per_budget:
            lines.append("\n**Per-Item Scores**:")
            for budget_key, budget_val in sorted(
                parent_per_budget.items()
            ):
                lines.append(f"- {budget_key}: {budget_val:.2f}")

        return "\n".join(lines)

    def _generate_and_record_exploration_directions(
        self,
        generation: int,
        parent: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """Generate ONE exploration direction via an independent LLM call.

        Called BEFORE the Blueprint LLM, at the start of each generation.
        The Exploration LLM receives:
        - Full exploration history (archive + active entries)
        - The most recent generation's outcome (from population)
        - Meta-summary (if available)
        - Web-search-derived directions (if available)
        - The current parent blueprint's design and data flow graph

        It outputs ONE specific, actionable direction that is:
        1. Recorded in the exploration log
        2. Returned so it can be directly injected into the Blueprint
           LLM's prompt as the direction to implement

        Parameters
        ----------
        generation : int
            The upcoming generation number.
        parent : dict, optional
            The selected parent entry from the population, containing
            ``blueprint_path``, ``generation``, and ``metrics``.

        Returns
        -------
        str or None
            The exploration direction for the Blueprint LLM, or None
            if generation failed.
        """
        # Get the parent generation's outcome (not the chronologically
        # last generation — the parent is what we're actually evolving from)
        parent_description = ""
        parent_score = 0.0
        if parent is not None:
            parent_score = parent.get("metrics", {}).get(
                "combined_score", 0
            )
            parent_gen = parent.get("generation", 0)
            summary_path = os.path.join(
                self.generations_dir, f"gen_{parent_gen}", "summary.txt"
            )
            if os.path.exists(summary_path):
                try:
                    with open(summary_path, "r", encoding="utf-8") as f:
                        parent_description = f.read().strip()
                except Exception:
                    pass

        # Build parent blueprint info (design + data flow graph)
        parent_blueprint_info = self._format_parent_blueprint_info(parent)

        # Include meta-summary if available
        meta_summary = getattr(self, "_meta_summary_cache", None) or ""

        # Resolve parent generation number for wiki retrieval
        parent_gen = parent.get("generation") if parent else None

        # Build parent chain — walk the ancestor lineage from the
        # immediate parent back to the root (gen 0).  This allows the
        # wiki to retrieve pages by direct index lookup instead of
        # heuristic scoring.
        parent_chain = self._build_parent_chain(parent)

        wiki_knowledge = ""
        try:
            wiki_knowledge = (
                self._evolution_wiki.format_for_exploration_prompt(
                    parent_generation=parent_gen,
                    parent_description=parent_description,
                    parent_chain=parent_chain,
                )
            )
        except Exception as exc:
            logger.warning(
                "Failed to load wiki knowledge for gen %d: %s",
                generation, exc,
            )

        # Build stagnation diagnosis when evolution has plateaued
        stagnation_diagnosis = ""
        stagnation_threshold = 5
        if self._gens_since_improvement >= stagnation_threshold:
            stagnation_diagnosis = self._build_stagnation_diagnosis(
                parent, generation
            )

        try:
            (
                new_directions,
                llm_log_info,
                redundancy_analysis,
                web_search_query,
            ) = self._exploration_log.generate_new_directions(
                generation=generation,
                generation_description=parent_description,
                generation_score=parent_score,
                baseline_score=self._best_score_so_far,
                web_search_directions=None,  # now wiki-ified
                meta_summary=meta_summary,
                parent_blueprint_info=parent_blueprint_info,
                wiki_knowledge=wiki_knowledge,
                higher_is_better=self._higher_is_better,
                stagnation_diagnosis=stagnation_diagnosis,
            )

            if llm_log_info:
                self._log_llm_interaction(
                    generation=generation,
                    user_msg=llm_log_info["user_msg"],
                    response_text=llm_log_info["response"],
                    system_msg=llm_log_info["system_msg"],
                    label="exploration_llm",
                )

            if new_directions:
                self._current_redundancy_analysis = redundancy_analysis
                if web_search_query:
                    self._maybe_trigger_web_search(
                        generation, web_search_query
                    )
                self._exploration_log.add_directions(
                    new_directions,
                    proposed_by=f"gen_{generation}_explorer",
                )
                return new_directions[0]
        except Exception as exc:
            logger.warning(
                "Exploration direction generation failed for gen_%d: %s",
                generation,
                exc,
            )
        return None

    # ==================================================================
    # Parent chain construction
    # ==================================================================

    def _build_parent_chain(
        self, parent: Optional[Dict[str, Any]]
    ) -> Optional[List[int]]:
        """Build the ancestor lineage from the parent back to the root.

        Walks ``self.population`` following the ``"parent"`` field to
        construct an ordered list of generation numbers, e.g.
        ``[15, 12, 8, 3, 0]``.  This chain is passed to the wiki for
        direct index-based page retrieval.

        Returns ``None`` if parent is ``None`` or the chain cannot be
        built.
        """
        if parent is None:
            return None

        # Build a generation → entry lookup for O(1) parent traversal
        gen_to_entry: Dict[int, Dict[str, Any]] = {
            entry["generation"]: entry for entry in self.population
        }

        chain: List[int] = []
        current_gen = parent.get("generation")
        visited: set = set()

        while current_gen is not None and current_gen not in visited:
            chain.append(current_gen)
            visited.add(current_gen)
            entry = gen_to_entry.get(current_gen)
            if entry is None:
                break
            current_gen = entry.get("parent")

        return chain if chain else None

    # ==================================================================
    # Best Blueprint Analysis
    # ==================================================================

    def _build_best_blueprint_analysis(self) -> Optional[str]:
        """Analyze the best-performing blueprint for LLM context.

        Reads the best blueprint's JSON, extracts its design rationale,
        key innovations, and compares it to the seed to highlight what
        made it successful.
        """
        if len(self.population) < 2:
            return None

        best_entry = (
            min(
                self.population,
                key=lambda p: p["metrics"].get("combined_score", float("inf")),
            )
            if not self._higher_is_better
            else max(
                self.population,
                key=lambda p: p["metrics"].get("combined_score", 0),
            )
        )
        best_score = best_entry["metrics"].get("combined_score", self._worst_score())
        seed_score = self.population[0]["metrics"].get("combined_score", self._worst_score())

        if not self._is_score_better(best_score, seed_score):
            return None  # No improvement over seed yet

        best_bp_path = best_entry["blueprint_path"]
        try:
            with open(best_bp_path, "r", encoding="utf-8") as f:
                best_text = f.read()
        except (IOError, OSError):
            return None

        improvement = abs(best_score - seed_score)
        pct = (improvement / max(abs(seed_score), 1e-6)) * 100
        lines = [
            f"## Best Blueprint Analysis (Gen {best_entry['generation']})",
            f"Score: {best_score:.4f} "
            f"({'improved' if self._higher_is_better else 'reduced'} by {improvement:.4f}, "
            f"{pct:.1f}% vs seed)",
        ]

        # Extract design section if present
        try:
            bp = json.loads(best_text)
        except Exception:
            bp = {}

        design = bp.get("design", {})
        meta = bp.get("meta", {})

        if meta.get("algorithm_name"):
            lines.append(f"Algorithm: {meta['algorithm_name']}")
        if meta.get("description"):
            desc = meta["description"].strip()
            lines.append(f"Description: {desc}")

        if design.get("core_insight"):
            insight = design["core_insight"].strip()
            lines.append(f"\nCore Insight: {insight}")

        innovations = design.get("key_innovations", [])
        if innovations:
            lines.append("\nKey Innovations:")
            for inn in innovations[:5]:
                if isinstance(inn, dict):
                    name = inn.get("name", "?")
                    desc = inn.get("description", "").strip().split("\n")[0]
                    lines.append(f"  - {name}: {desc}")
                else:
                    lines.append(f"  - {inn}")

        # Compare graph nodes with seed
        best_nodes = set((bp.get("graph") or {}).get("nodes", {}).keys())
        try:
            seed_bp = self._load_seed_blueprint_dict()
            seed_nodes = set(
                (seed_bp.get("graph") or {}).get("nodes", {}).keys()
            )
            added = best_nodes - seed_nodes
            removed = seed_nodes - best_nodes
            if added:
                lines.append(f"\nNodes added vs seed: {', '.join(sorted(added))}")
            if removed:
                lines.append(f"Nodes removed vs seed: {', '.join(sorted(removed))}")
        except Exception:
            pass

        lines.append(
            "\nBuild on this blueprint's strengths. "
            "What is it still missing? What new idea could push it further?"
        )
        return "\n".join(lines)

    def _format_dominant_theme_warning(self) -> str:
        """Compute a warning line about the dominant mutation theme.

        Leverages the Wiki's LLM-based theme clustering (cached in
        ``_evolution_wiki._last_theme_clusters``) to detect exploration
        imbalance.  This is fully domain-agnostic — no hardcoded
        keywords — because the theme clustering is performed by the LLM
        which understands the actual algorithm domain.

        Falls back to triggering a fresh LLM-based clustering when the
        Wiki cache is not yet populated (e.g., early generations before
        the first overview rewrite).

        Returns an empty string when there is not enough data
        (< 6 evaluated gens) or when no theme dominates (< 30%).
        """
        if not self.population:
            return ""

        # Count valid (non-seed, non-zero) generations
        total = sum(
            1 for entry in self.population
            if entry.get("generation", 0) != 0
            and entry["metrics"].get("combined_score", 0) > 0
        )
        if total < 6:
            return ""

        # Try to use the Wiki's cached LLM-based theme clustering
        theme_clusters = None
        wiki = getattr(self, "_evolution_wiki", None)
        if wiki is not None:
            theme_clusters = getattr(wiki, "_last_theme_clusters", None)
            # If no cached result yet, try to trigger a fresh clustering
            if theme_clusters is None:
                try:
                    theme_clusters = wiki._cluster_themes()
                except Exception:
                    pass

        if not theme_clusters:
            return ""

        # Compute concentration using the Wiki's entropy-based method
        try:
            from runner.evolution_wiki import EvolutionWiki
            concentration, severity = EvolutionWiki._compute_concentration_score(
                theme_clusters
            )
        except Exception:
            return ""

        # Find the dominant theme
        dominant_theme, dominant_gens = max(
            theme_clusters.items(), key=lambda kv: len(kv[1])
        )
        total_clustered = sum(len(v) for v in theme_clusters.values())
        dominant_share = len(dominant_gens) / total_clustered if total_clustered > 0 else 0

        if dominant_share < 0.30:
            return ""

        # Build a comprehensive warning that lets the LLM decide what to do
        warning_parts = [
            f"**Exploration Imbalance ({severity.upper()})**: "
            f"Theme '{dominant_theme}' dominates with "
            f"{len(dominant_gens)}/{total_clustered} attempts "
            f"({dominant_share:.0%})."
        ]

        # Add top-3 theme distribution for context
        sorted_themes = sorted(
            theme_clusters.items(),
            key=lambda kv: len(kv[1]),
            reverse=True,
        )[:3]
        theme_summary = ", ".join(
            f"'{name}' ({len(gens)})"
            for name, gens in sorted_themes
        )
        warning_parts.append(f" Top themes: {theme_summary}.")

        if severity in ("severe", "light"):
            warning_parts.append(
                " Consider exploring a fundamentally DIFFERENT "
                "algorithmic direction that is not represented above."
            )

        return "".join(warning_parts)

    def _format_training_diagnostics(self, entry: Dict[str, Any]) -> str:
        ts = entry.get("metrics", {}).get("training_stats", {})
        lines = []

        ld = ts.get("loss_diagnostics", {})
        stages = ts.get("stages", {})
        if stages:
            for sname, sdata in stages.items():
                sld = sdata.get("loss_diagnostics", {})
                if sld:
                    for k, v in sld.items():
                        ld[f"{sname}/{k}"] = v
                sgd = sdata.get("gradient_diagnostics", {})
                if sgd:
                    lines.append(f"Gradients ({sname}):")
                    for nn, nv in sgd.items():
                        lines.append(
                            f"  {nn}: mean={nv['mean_norm']:.4f} "
                            f"max={nv['max_norm']:.4f}"
                        )

        if ld:
            lines.insert(0, "Loss Components:")
            idx = 1
            for comp, info in ld.items():
                lines.insert(
                    idx,
                    f"  {comp}: {info['start']:.4f}->{info['end']:.4f} "
                    f"(min={info['min']:.4f}, {info['trend']})",
                )
                idx += 1

        gd = ts.get("gradient_diagnostics", {})
        if gd:
            lines.append("Gradients:")
            for nn, nv in gd.items():
                lines.append(
                    f"  {nn}: mean={nv['mean_norm']:.4f} "
                    f"max={nv['max_norm']:.4f}"
                )

        return "\n".join(lines)

    def _format_performance_history_compact(self) -> str:
        """Format a compact, high-signal performance history.

        Instead of listing all generations, shows:
        - Current stage (so the system_msg's stage-aware branch fires)
        - Dominant mutation theme share (anti-exploitation guard signal)
        - Seed score
        - Best score and what changed
        - Per-budget baseline comparison (best entry)
        - Recent 5 successful generations with mutation summary
        - Stagnation status
        """
        lines = ["## Performance Summary"]

        # ── Current stage (drives the system_msg stage-aware branch) ──
        try:
            stage_name, stage_cfg = self._get_current_stage()
            stage_desc = stage_cfg.get("description", "")
            lines.append(f"**Current Stage**: {stage_name} — {stage_desc}")
        except Exception:
            # Stage info is optional; never block prompt assembly
            pass

        # ── Dominant mutation theme share (anti-exploitation signal) ──
        # Counts how concentrated recent mutations have been into a
        # single theme cluster, so the LLM can see a quantitative
        # warning when one direction has dominated the run.
        try:
            theme_warning = self._format_dominant_theme_warning()
            if theme_warning:
                lines.append(theme_warning)
        except Exception:
            pass

        seed_score = self.population[0]["metrics"].get("combined_score", 0)
        lines.append(f"Seed: {seed_score:.2f}")

        # Best
        if self._higher_is_better:
            best_entry = max(
                self.population,
                key=lambda p: p["metrics"].get("combined_score", 0),
            )
        else:
            best_entry = min(
                self.population,
                key=lambda p: p["metrics"].get("combined_score", float("inf")),
            )
        best_score = best_entry["metrics"].get("combined_score", self._worst_score())
        diff_vs_seed = best_score - seed_score
        lines.append(
            f"Best: {best_score:.4f} (Gen {best_entry['generation']}, "
            f"{diff_vs_seed:+.4f} vs seed)"
        )

        # Per-item baseline comparison for the best entry
        best_per_budget = best_entry["metrics"].get("per_budget_gmv", {})
        if best_per_budget and self._baseline_per_item:
            lines.append("")
            header = (
                "### Per-Item MAE vs Baseline (Best Entry, lower is better)"
                if not self._higher_is_better
                else "### Per-Item Score vs Baseline (Best Entry)"
            )
            lines.append(header)
            baseline_combined = self._baseline_combined or sum(
                self._baseline_per_item.values()
            )
            for item_key in sorted(self._baseline_per_item.keys()):
                baseline_val = self._baseline_per_item[item_key]
                actual_val = best_per_budget.get(item_key, 0.0)
                diff = actual_val - baseline_val
                pct = (diff / baseline_val) * 100 if baseline_val else 0
                if self._higher_is_better and item_key != "ExceedRate":
                    is_good = diff >= 0
                else:
                    is_good = diff <= 0
                marker = "✅" if is_good else "❌"
                lines.append(
                    f"  {marker} {item_key}: {actual_val:.4f} vs "
                    f"baseline {baseline_val:.4f} "
                    f"({diff:+.4f}, {pct:+.1f}%)"
                )
            # Identify weakest item
            worst_key = None
            worst_pct = float("inf")
            for bk, bv in self._baseline_per_item.items():
                av = best_per_budget.get(bk, 0.0)
                if bv > 0:
                    p = ((av - bv) / bv) * 100
                    improvement_pct = p if self._higher_is_better and bk != "ExceedRate" else -p
                    if improvement_pct < worst_pct:
                        worst_pct = improvement_pct
                        worst_key = bk
            if worst_key is not None:
                lines.append(
                    f"  ⚠️ Weakest: {worst_key} (relative improvement {worst_pct:+.1f}%) "
                    f"— focus improvements here"
                )
            lines.append(
                f"  Overall: {best_score:.4f} vs baseline "
                f"{baseline_combined:.4f} "
                f"({best_score - baseline_combined:+.4f})"
            )
        elif best_per_budget:
            lines.append("")
            lines.append("### Per-Item Scores (Best Entry)")
            for bk, bv in sorted(best_per_budget.items()):
                lines.append(f"  {bk}: {bv:.4f}")

        # Per-item comparison for the CURRENT parent (most recent gen)
        current_entry = self.population[-1] if self.population else None
        if (current_entry and current_entry is not best_entry
                and current_entry["generation"] > 0):
            current_per_budget = current_entry["metrics"].get(
                "per_budget_gmv", {}
            )
            if current_per_budget:
                lines.append("")
                lines.append(
                    f"### Per-Item Score (Latest Gen "
                    f"{current_entry['generation']})"
                )
                if self._baseline_per_item:
                    for item_key in sorted(self._baseline_per_item.keys()):
                        baseline_val = self._baseline_per_item[item_key]
                        actual_val = current_per_budget.get(item_key, 0.0)
                        diff = actual_val - baseline_val
                        pct = (
                            (diff / baseline_val) * 100
                            if baseline_val else 0
                        )
                        if self._higher_is_better and item_key != "ExceedRate":
                            is_good = diff >= 0
                        else:
                            is_good = diff <= 0
                        marker = "✅" if is_good else "❌"
                        lines.append(
                            f"  {marker} {item_key}: {actual_val:.4f} "
                            f"({diff:+.4f}, {pct:+.1f}%)"
                        )
                else:
                    for bk, bv in sorted(current_per_budget.items()):
                        lines.append(f"  {bk}: {bv:.4f}")

        # Stagnation
        if self._gens_since_improvement > 0:
            lines.append("")
            lines.append(
                f"Stagnation: {self._gens_since_improvement} gens "
                f"since last improvement"
            )

        # ── Modification Effectiveness Statistics ──
        # Compute how often a child beats its parent (empirical success rate)
        non_seed = [
            p for p in self.population
            if p["metrics"].get("combined_score", 0) > 0
            and p["generation"] > 0
        ]
        beats_parent_count = 0
        total_with_parent = 0
        for entry in non_seed:
            parent_gen = entry.get("parent")
            if parent_gen is None:
                continue
            parent_entry = next(
                (p for p in self.population
                 if p["generation"] == parent_gen), None
            )
            if parent_entry is None:
                continue
            parent_score = parent_entry["metrics"].get("combined_score", 0)
            child_score = entry["metrics"].get("combined_score", 0)
            total_with_parent += 1
            if self._higher_is_better:
                if child_score > parent_score:
                    beats_parent_count += 1
            else:
                if child_score < parent_score:
                    beats_parent_count += 1

        if total_with_parent > 0:
            beat_rate = beats_parent_count / total_with_parent
            lines.append("")
            lines.append("### Modification Effectiveness")
            lines.append(
                f"  Child beats parent: {beats_parent_count}/{total_with_parent}"
                f" ({beat_rate * 100:.0f}%)"
            )

        # ── Recent Generations (classified) ──
        recent = sorted(
            non_seed, key=lambda p: p["generation"], reverse=True
        )[:7]
        if recent:
            lines.append("")
            lines.append("### Recent Generations")
            for entry in reversed(recent):
                gen = entry["generation"]
                score = entry["metrics"].get("combined_score", 0)
                # Determine category
                parent_gen = entry.get("parent")
                parent_score = seed_score
                if parent_gen is not None:
                    parent_entry = next(
                        (p for p in self.population
                         if p["generation"] == parent_gen), None
                    )
                    if parent_entry:
                        parent_score = parent_entry["metrics"].get(
                            "combined_score", seed_score
                        )
                delta_vs_parent = score - parent_score
                delta_vs_seed = score - seed_score

                # Classify outcome
                if score >= best_score and gen == best_entry["generation"]:
                    marker = "🏆"  # New best
                elif self._higher_is_better and score > parent_score:
                    marker = "↑"   # Improved over parent
                elif not self._higher_is_better and score < parent_score:
                    marker = "↑"   # Improved (lower-is-better)
                elif abs(score - parent_score) / max(abs(parent_score), 1) < 0.02:
                    marker = "→"   # Neutral (within 2%)
                elif self._higher_is_better and score < seed_score * 0.7:
                    marker = "💥"  # Collapsed (>30% below seed)
                elif not self._higher_is_better and score > seed_score * 1.3:
                    marker = "💥"  # Collapsed (>30% above seed)
                else:
                    marker = "↓"   # Degraded

                summary = self._get_generation_innovation_summary(entry)
                lines.append(
                    f"  {marker} Gen {gen:>3d} | {score:.2f} "
                    f"(vs parent {delta_vs_parent:+.2f}) | "
                    f"{summary}"
                )

        # Training diagnostics for the current parent
        current_parent = self.population[-1] if self.population else None
        if current_parent and current_parent["generation"] > 0:
            diag_text = self._format_training_diagnostics(current_parent)
            if diag_text:
                lines.append("")
                lines.append("### Training Diagnostics (Current Parent)")
                lines.append(diag_text)

        # Total stats — count both successful population and failures
        n_success = len(self.population) - 1  # exclude seed
        n_fail = len(self._failed_generations)
        total = n_success + n_fail
        lines.append("")
        lines.append(
            f"Total: {total} gens, {n_success} non-error "
            f"({n_success / max(total, 1) * 100:.0f}%), "
            f"{n_fail} failed"
        )

        return "\n".join(lines)

    def _get_generation_innovation_summary(
        self, entry: Dict[str, Any], max_length: int = 250
    ) -> str:
        """Extract a concise innovation summary for a generation.

        Tries multiple sources in priority order:
        1. blueprint.json → design.core_insight (first sentence)
        2. summary.txt → Proposal name
        3. Keyword-based classification (fallback)

        Returns a short sentence describing the core innovation.
        """
        gen = entry["generation"]
        bp_path = entry.get("blueprint_path", "")

        # Source 1: Read core_insight from blueprint.json
        if bp_path and os.path.isfile(bp_path):
            try:
                with open(bp_path, "r", encoding="utf-8") as f:
                    bp = json.load(f)
                core_insight = bp.get("design", {}).get("core_insight", "")
                if core_insight:
                    # Extract first sentence or truncate
                    first_sentence = core_insight.split(". ")[0].split("— ")[-1]
                    first_sentence = first_sentence.strip().rstrip(".")
                    if len(first_sentence) > max_length:
                        first_sentence = first_sentence[:max_length - 3] + "..."
                    return first_sentence
            except (json.JSONDecodeError, IOError, KeyError):
                pass

        # Source 2: Read proposal name from summary.txt
        gen_dir = os.path.join(self.generations_dir, f"gen_{gen}")
        summary_path = os.path.join(gen_dir, "summary.txt")
        if os.path.isfile(summary_path):
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("Proposal:"):
                            proposal = line.split(":", 1)[1].strip()
                            if proposal:
                                return proposal.replace("_", " ")
            except IOError:
                pass

        # Source 3: Keyword classification fallback
        dirs = self._classify_generation_directions(gen_dir)
        labels = [d.replace("_", " ") for d in dirs if d != "unknown"]
        if labels:
            return ", ".join(labels[:3])

        return "seed baseline"

    # ==================================================================
    # Stagnation Detection & Temperature Annealing
    # ==================================================================

    def _update_stagnation_state(self, generation: int, score: float):
        """Update stagnation tracking after each generation.

        Called after evaluation. If the new score beats the best so far,
        resets the stagnation counter. Otherwise increments it.
        """
        if self._is_score_better(score, self._best_score_so_far):
            self._best_score_so_far = score
            self._best_gen_so_far = generation
            self._gens_since_improvement = 0
            logger.info(
                f"New best score: {score:.4f} at gen {generation}"
            )
        else:
            self._gens_since_improvement += 1

    def _detect_stagnation(self) -> bool:
        """Check whether there has been any period without improvement.

        Returns True if at least one generation has passed without
        improvement, False otherwise. The raw count
        (``_gens_since_improvement``) is provided to the LLM as data
        so it can judge severity on its own.
        """
        return self._gens_since_improvement > 0

    def _build_stagnation_diagnosis(
        self,
        parent: Optional[Dict[str, Any]],
        generation: int,
    ) -> str:
        """Build a structured stagnation diagnosis for the Exploration LLM.

        Analyzes the recent evolution trajectory to identify WHY progress
        has stalled, providing actionable signals rather than just
        'try something different'.

        Includes:
        - How long the stagnation has lasted
        - Per-budget gap analysis vs external baseline
        - Recent generation failure pattern summary
        - Architecture complexity observation
        """
        lines = []

        lines.append(
            f"**Stagnation Duration**: {self._gens_since_improvement} "
            f"generations without improvement (best: gen "
            f"{self._best_gen_so_far}, score={self._best_score_so_far:.2f})"
        )

        # Per-budget gap analysis vs external baseline
        if self._baseline_per_item and parent:
            parent_per_budget = parent.get("metrics", {}).get(
                "per_budget_gmv", {}
            )
            if parent_per_budget:
                baseline_combined = self._baseline_combined or sum(
                    self._baseline_per_item.values()
                )
                parent_combined = sum(parent_per_budget.values())
                total_gap = baseline_combined - parent_combined
                if self._higher_is_better:
                    total_gap = baseline_combined - parent_combined
                else:
                    total_gap = parent_combined - baseline_combined

                budget_gaps = []
                for bk in sorted(self._baseline_per_item.keys()):
                    bv = self._baseline_per_item[bk]
                    actual = parent_per_budget.get(bk, 0.0)
                    if self._higher_is_better:
                        gap = bv - actual
                    else:
                        gap = actual - bv
                    if gap > 0:
                        budget_gaps.append((bk, gap))

                if budget_gaps and total_gap > 0:
                    budget_gaps.sort(key=lambda x: -x[1])
                    gap_lines = []
                    for bk, gap in budget_gaps:
                        contribution = gap / total_gap * 100
                        gap_lines.append(
                            f"  - {bk}: deficit={gap:.2f} "
                            f"({contribution:.0f}% of total gap)"
                        )
                    lines.append(
                        f"\n**Gap Analysis vs External Baseline** "
                        f"(total gap: {total_gap:.2f}):\n"
                        + "\n".join(gap_lines)
                    )

        # Recent generation outcomes — look at last N gens to find patterns
        recent_window = min(self._gens_since_improvement, 10)
        if self.population and recent_window > 0:
            recent_gens = self.population[-recent_window:]
            failed_count = sum(
                1 for g in recent_gens
                if g.get("metrics", {}).get("combined_score", 0) <= 0
            )
            total_recent = len(recent_gens)
            success_count = total_recent - failed_count

            # Analyze score distribution of successful recent gens
            recent_scores = [
                g["metrics"]["combined_score"]
                for g in recent_gens
                if g.get("metrics", {}).get("combined_score", 0) > 0
            ]
            if recent_scores:
                score_range = max(recent_scores) - min(recent_scores)
                avg_score = sum(recent_scores) / len(recent_scores)
                lines.append(
                    f"\n**Recent {total_recent} Generations**:\n"
                    f"  - Failed (score=0): {failed_count}/{total_recent} "
                    f"({failed_count/total_recent*100:.0f}%)\n"
                    f"  - Successful scores: avg={avg_score:.2f}, "
                    f"range={score_range:.2f}\n"
                    f"  - Best in window: {max(recent_scores):.2f} vs "
                    f"global best: {self._best_score_so_far:.2f}"
                )
                if score_range < 5.0 and success_count > 2:
                    lines.append(
                        "  - ⚠️ Very narrow score range — suggests "
                        "recent changes are not meaningfully affecting "
                        "performance (architecture changes may be in a "
                        "region of diminishing returns)"
                    )
            else:
                lines.append(
                    f"\n**Recent {total_recent} Generations**: "
                    f"ALL {failed_count} attempts FAILED. The search "
                    f"space may be hitting implementation barriers."
                )

        return "\n".join(lines)

    # ==================================================================
    # Design Section Auto-Update
    # ==================================================================

    def _update_design_section(
        self,
        blueprint_json: str,
        generation: int,
        score: float,
        patch_type: str,
    ) -> str:
        """Auto-update the meta and design sections after evaluation.

        Parses the JSON, modifies the ``meta`` and ``design`` dicts,
        and re-serializes.

        Updates:
        - ``meta.algorithm_name``: from LLM's ``<NAME>`` output
        - ``meta.description``: from LLM's ``<DESCRIPTION>`` output
          (captures the overall algorithm philosophy and principles)
        - ``meta.version``: incremented generation tag
        - ``design.key_innovations``: if score improved, add an entry

        Args:
            blueprint_json: The evaluated blueprint JSON text.
            generation: Current generation number.
            score: Achieved combined_score.
            patch_type: The patch type used.

        Returns:
            Updated blueprint JSON text.
        """
        try:
            bp = json.loads(blueprint_json)
        except Exception:
            return blueprint_json

        modified = False

        # ── Update meta section ──────────────────────────────────
        # meta.description captures the overall algorithm philosophy
        # and principles — updated every generation from the LLM's
        # <DESCRIPTION> output.
        meta = bp.setdefault("meta", {})
        if self._last_llm_description:
            meta["description"] = _clean_description_markdown(
                self._last_llm_description
            )
            modified = True

        # Read the proposal name from summary.txt if available
        gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
        summary_path = os.path.join(gen_dir, "summary.txt")
        if os.path.exists(summary_path):
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("Proposal: "):
                            proposal_name = line[len("Proposal: "):].strip()
                            if proposal_name:
                                meta["algorithm_name"] = proposal_name
                                modified = True
                            break
            except Exception:
                pass

        meta["version"] = f"gen_{generation}"

        # ── Update design section ────────────────────────────────
        if "design" not in bp:
            if not modified:
                return blueprint_json
            try:
                return json.dumps(bp, indent=2, ensure_ascii=False)
            except Exception:
                return blueprint_json
        design = bp["design"]

        # 1. If this gen improved on best, record as innovation
        seed_score = self.population[0]["metrics"].get("combined_score", 0)
        if (self._is_score_better(score, self._best_score_so_far)
                and self._is_score_better(score, seed_score)):
            innovations = design.get("key_innovations", [])
            gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
            meta_path = os.path.join(gen_dir, "gen_meta.json")
            desc = f"Gen {generation}: score {score:.2f}"
            try:
                if os.path.exists(meta_path):
                    with open(meta_path, "r") as f:
                        meta = json.load(f)
                    desc = f"Gen {generation}: {meta.get('patch_type', '?')}"
            except Exception:
                pass

            innovations.append({
                "name": f"gen_{generation}_improvement",
                "description": desc,
                "hypothesis": "Automatically recorded by evolution system",
                "evidence": f"score={score:.2f} (+{score - seed_score:.2f} vs seed)",
            })
            design["key_innovations"] = innovations[-10:]
            modified = True

        if not modified:
            return blueprint_json

        try:
            return json.dumps(bp, indent=2, ensure_ascii=False)
        except Exception:
            return blueprint_json

    # ==================================================================
    # Design–Graph Consistency Verification
    # ==================================================================

    def _verify_design_graph_consistency(
        self,
        blueprint_json: str,
        generation: int,
    ) -> str:
        """Verify that meta.description and graph are consistent with design.

        Sends the full blueprint to the LLM to check:
        1. Whether ``meta.description`` accurately describes the overall
           algorithm implemented in ``graph.nodes``.
        2. Whether ``graph.nodes`` correctly implements the algorithmic
           ideas described in ``design.core_insight`` and
           ``design.key_innovations``.

        If the LLM detects a mismatch it returns corrected
        ``meta.description`` and/or ``graph.nodes`` sections.

        Args:
            blueprint_json: The validated blueprint JSON text.
            generation: Current generation number.

        Returns:
            The (possibly updated) blueprint JSON text.
        """
        if self.llm_client is None:
            return blueprint_json

        try:
            bp = json.loads(blueprint_json)
        except Exception:
            return blueprint_json

        design = bp.get("design", {})
        graph_nodes = bp.get("graph", {}).get("nodes", {})
        if not design or not graph_nodes:
            return blueprint_json

        # Build a concise data-flow graph for the LLM to review
        dataflow_graph = self._build_dataflow_graph(blueprint_json)

        # Load the verification prompt template
        prompt_path = os.path.join(
            os.path.dirname(__file__), "..", "prompts", "verify_design_graph.txt"
        )
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                system_msg = f.read()
        except FileNotFoundError:
            logger.warning("verify_design_graph.txt not found, skipping consistency check")
            return blueprint_json

        # Build the available operators catalogue so the LLM knows
        # forward() signatures and required inputs for each operator.
        available_operators = self._build_available_operators(blueprint_json)

        # Build user message with the full blueprint and data-flow graph
        user_msg = (
            "## Blueprint to Review\n\n"
            f"```json\n{blueprint_json}\n```\n\n"
        )
        if dataflow_graph:
            user_msg += f"## Data Flow Graph\n\n{dataflow_graph}\n\n"
        if available_operators:
            user_msg += f"## Available Operators\n{available_operators}\n\n"
        user_msg += (
            "Please verify whether the `graph.nodes` correctly implements "
            "the algorithmic ideas described in the `design` section. "
            "If they are inconsistent, provide a corrected `graph.nodes` "
            "that faithfully implements the design intent."
        )

        try:
            response = self._query_llm(
                sys_msg=system_msg,
                user_msg=user_msg,
            )
            self._log_llm_interaction(
                generation, user_msg, response,
                system_msg=system_msg,
                label="verify_design",
            )
        except Exception as exc:
            logger.warning(f"Design-graph consistency check failed: {exc}")
            return blueprint_json

        # Parse the LLM response
        import re

        consistent_match = re.search(
            r"<CONSISTENT>\s*(true|false)\s*</CONSISTENT>",
            response,
            re.IGNORECASE,
        )
        if consistent_match and consistent_match.group(1).lower() == "true":
            logger.info(
                f"Gen {generation}: Design-graph consistency check PASSED"
            )
            return blueprint_json

        # ── Extract fixed meta.description (if provided) ─────────
        desc_match = re.search(
            r"<FIXED_DESCRIPTION>\s*(.*?)\s*</FIXED_DESCRIPTION>",
            response,
            re.DOTALL,
        )
        description_fixed = False
        if desc_match:
            fixed_desc = desc_match.group(1).strip()
            if fixed_desc:
                try:
                    bp = json.loads(blueprint_json)
                    bp.setdefault("meta", {})["description"] = fixed_desc
                    blueprint_json = json.dumps(
                        bp, indent=2, ensure_ascii=False,
                    )
                    description_fixed = True
                    logger.info(
                        f"Gen {generation}: Fixed meta.description "
                        f"({len(fixed_desc)} chars)"
                    )
                except Exception as exc:
                    logger.warning(
                        f"Gen {generation}: Failed to apply fixed "
                        f"description: {exc}"
                    )

        # Extract the fixed graph nodes.
        # Use greedy `.*` (not non-greedy `.*?`) to avoid truncating
        # nested JSON when a closing `}` is followed by whitespace
        # before `</FIXED_GRAPH>`.  The end tag acts as the anchor so
        # greedy matching correctly captures the outermost `}`.
        graph_match = re.search(
            r"<FIXED_GRAPH>\s*```json\s*(\{.*\})\s*```\s*</FIXED_GRAPH>",
            response,
            re.DOTALL,
        )
        if not graph_match:
            # Try without code fence
            graph_match = re.search(
                r"<FIXED_GRAPH>\s*(\{.*\})\s*</FIXED_GRAPH>",
                response,
                re.DOTALL,
            )

        if not graph_match:
            if description_fixed:
                # Only meta.description was wrong; graph is fine.
                logger.info(
                    f"Gen {generation}: Only meta.description was "
                    "corrected; graph is consistent"
                )
            else:
                logger.warning(
                    f"Gen {generation}: Design-graph inconsistency "
                    "detected but could not parse fixed graph or "
                    "description from LLM response"
                )
            return blueprint_json

        try:
            fixed_nodes = json.loads(graph_match.group(1))
        except json.JSONDecodeError as exc:
            logger.warning(
                f"Gen {generation}: Failed to parse fixed graph JSON: {exc}"
            )
            return blueprint_json

        if not isinstance(fixed_nodes, dict):
            logger.warning(
                f"Gen {generation}: Fixed graph is not a dict, skipping"
            )
            return blueprint_json

        # Separate actual graph nodes from non-node fields that the LLM
        # may have accidentally included (e.g. training_stages).
        # A valid node is a dict containing at least a "class_path" key.
        # A null value means "delete this node from the parent".
        actual_nodes = {}
        nodes_to_delete = []
        extra_training_stages = None
        for key, value in fixed_nodes.items():
            if key == "training_stages":
                # LLM included training_stages inside <FIXED_GRAPH>;
                # handle it separately instead of treating it as a node.
                extra_training_stages = value
                logger.info(
                    f"Gen {generation}: Extracted training_stages from "
                    "FIXED_GRAPH (LLM mixed nodes and training_stages)"
                )
            elif value is None:
                # null means "delete this node"
                nodes_to_delete.append(key)
            elif isinstance(value, dict) and "class_path" in value:
                actual_nodes[key] = value
            else:
                logger.warning(
                    f"Gen {generation}: Skipping non-node entry "
                    f"'{key}' in FIXED_GRAPH (type={type(value).__name__})"
                )

        # Safety guard: reject new nodes with unresolvable class_paths.
        declared_new_ops = set(
            bp.get("design", {}).get("new_operators", {}).keys()
        )
        existing_node_names = set(
            bp.get("graph", {}).get("nodes", {}).keys()
        )
        safe_nodes = {}
        for node_name, node_def in actual_nodes.items():
            cp = node_def.get("class_path", "")
            is_known = (
                node_name in existing_node_names
                or cp.startswith("lib.")
                or cp.startswith("torch.")
                or cp in declared_new_ops
            )
            if not is_known and cp.startswith("generated_lib."):
                parts = cp.split(".")
                if len(parts) >= 3:
                    search_dirs = [self.generated_lib_dir]
                    if self._current_gen_lib_dir:
                        search_dirs.append(self._current_gen_lib_dir)
                    for d in search_dirs:
                        if os.path.exists(os.path.join(d, f"{parts[1]}.py")):
                            is_known = True
                            break
            if is_known:
                safe_nodes[node_name] = node_def
            else:
                logger.warning(
                    f"Gen {generation}: verify_design introduced "
                    f"'{node_name}' with unresolvable '{cp}' — dropped"
                )
        if not safe_nodes and actual_nodes:
            logger.warning(
                f"Gen {generation}: All FIXED_GRAPH nodes unresolvable "
                f"— keeping original blueprint"
            )
            return blueprint_json

        # Merge safe nodes into existing graph (incremental update)
        if "graph" not in bp:
            bp["graph"] = {}
        if "nodes" not in bp["graph"]:
            bp["graph"]["nodes"] = {}
        bp["graph"]["nodes"].update(safe_nodes)

        # Delete nodes marked as null
        for node_name in nodes_to_delete:
            if node_name in bp["graph"]["nodes"]:
                del bp["graph"]["nodes"][node_name]
                logger.info(
                    f"Gen {generation}: Deleted node '{node_name}' "
                    "(marked null in FIXED_GRAPH)"
                )

        # Resolve any "!const xxx" strings in the merged nodes.
        # verify_design LLM sometimes outputs !const references in
        # FIXED_GRAPH JSON, which must be resolved against constants
        # before the blueprint is saved, otherwise preflight will pass
        # the raw string to Module.__init__() and crash.
        constants = bp.get("constants", {})
        if constants:
            for node_name, node_def in bp["graph"]["nodes"].items():
                init_args = node_def.get("init_args", {})
                for arg_key, arg_val in list(init_args.items()):
                    if isinstance(arg_val, str) and arg_val.startswith("!const "):
                        const_name = arg_val[7:].strip()
                        if const_name in constants:
                            init_args[arg_key] = constants[const_name]
                            logger.debug(
                                f"Gen {generation}: Resolved "
                                f"'{arg_val}' → {constants[const_name]} "
                                f"in {node_name}.init_args.{arg_key}"
                            )

        # Apply training_stages if the LLM provided them
        if extra_training_stages and isinstance(extra_training_stages, list):
            bp["graph"]["training_stages"] = extra_training_stages

        reason_match = re.search(
            r"<REASON>\s*(.*?)\s*</REASON>",
            response,
            re.DOTALL,
        )
        reason = reason_match.group(1).strip() if reason_match else "no reason provided"
        logger.info(
            f"Gen {generation}: Graph fixed to match design. "
            f"Reason: {reason}"
        )

        try:
            return json.dumps(bp, indent=2, ensure_ascii=False)
        except Exception:
            return blueprint_json

    # ==================================================================
    # Operator Code Verification
    # ==================================================================

    def _verify_operator_code(
        self,
        blueprint_json: str,
        generation: int,
    ) -> None:
        """Verify that new operator code correctly implements the spec.

        Reads the ``design.new_operators`` spec from the blueprint and
        the corresponding Python files from ``generated_lib/``, then asks
        the LLM to review the code for algorithmic correctness (shape
        mismatches, wrong logic, broadcasting bugs, etc.).

        If the LLM finds bugs, the corrected code is saved back to
        ``generated_lib/``, overwriting the buggy version.

        Args:
            blueprint_json: The current blueprint JSON text.
            generation: Current generation number.
        """
        if self.llm_client is None:
            return

        try:
            bp = json.loads(blueprint_json)
        except Exception:
            return

        new_operators = bp.get("design", {}).get("new_operators", {})
        if not new_operators:
            return  # No custom operators to verify

        # Collect the actual code files for all generated_lib operators
        operator_code_sections = []
        seen_files = set()
        for class_path in new_operators:
            if not class_path.startswith("generated_lib."):
                continue
            # generated_lib.ops.InfoNCELoss → ops.py
            parts = class_path.split(".")
            if len(parts) < 3:
                continue
            module_name = parts[1]
            # Search in per-generation lib first, then global fallback
            file_path = None
            for search_dir in self._get_generated_lib_search_dirs():
                candidate = os.path.join(search_dir, f"{module_name}.py")
                if os.path.exists(candidate):
                    file_path = candidate
                    break
            if file_path is None or file_path in seen_files:
                continue
            seen_files.add(file_path)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    code = f.read()
                operator_code_sections.append(
                    f"### File: generated_lib/{module_name}.py\n"
                    f"```python\n{code}\n```"
                )
            except Exception:
                continue

        if not operator_code_sections:
            return  # No code files found

        # Load the verification prompt template
        prompt_path = os.path.join(
            os.path.dirname(__file__),
            "..", "prompts", "verify_operator_code.txt",
        )
        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                system_msg = f.read()
            # Inject algorithm-specific dimension rules
            system_msg = system_msg.replace(
                "{algorithm_dimension_rules}",
                self._algorithm_dimension_rules,
            )
        except FileNotFoundError:
            logger.warning(
                "verify_operator_code.txt not found, "
                "skipping operator code review"
            )
            return

        # Build graph usage context so the verify LLM knows the ACTUAL
        # input shapes each operator receives (not just the spec claims).
        # This prevents bugs like `while tensor.squeeze(-1)` that only
        # manifest when the actual input last-dim != 1.
        graph_usage_lines = []
        graph_nodes = bp.get("graph", {}).get("nodes", {})
        # Map class_path → list of (node_name, inputs_dict)
        op_usage: Dict[str, list] = {}
        for node_name, node_spec in graph_nodes.items():
            cp = node_spec.get("class_path", "")
            if cp.startswith("generated_lib."):
                op_usage.setdefault(cp, []).append(
                    (node_name, node_spec.get("inputs", {}))
                )
        # Build readable usage text with node schema shapes if available
        node_schema = getattr(self, "_latest_node_schema", None) or {}
        for class_path, usages in op_usage.items():
            graph_usage_lines.append(
                f"### `{class_path}` — used by {len(usages)} node(s):"
            )
            for node_name, inputs_map in usages:
                input_details = []
                for param, source in inputs_map.items():
                    shape_info = ""
                    if source in node_schema:
                        s = node_schema[source]
                        shape_info = (
                            f" (shape={s.get('shape')}, "
                            f"dtype={s.get('dtype')})"
                        )
                    elif source in graph_nodes:
                        shape_info = " (shape unknown)"
                    else:
                        shape_info = " (external train input)"
                    input_details.append(
                        f"    - `{param}` ← `{source}`{shape_info}"
                    )
                init_args = graph_nodes[node_name].get("init_args", {})
                graph_usage_lines.append(
                    f"- **Node `{node_name}`** "
                    f"(init_args={json.dumps(init_args)}):"
                )
                graph_usage_lines.extend(input_details)
        graph_usage_text = "\n".join(graph_usage_lines)

        # Build user message
        spec_text = json.dumps(new_operators, indent=2, ensure_ascii=False)
        code_text = "\n\n".join(operator_code_sections)
        user_msg = (
            "## Operator Specifications (from design.new_operators)\n\n"
            f"```json\n{spec_text}\n```\n\n"
            "## Actual Graph Usage (ACTUAL input shapes — may differ from spec!)\n\n"
            f"{graph_usage_text}\n\n"
            "## Actual Implementation Code\n\n"
            f"{code_text}\n\n"
            "Please verify whether the code correctly implements "
            "the specifications above. **CRITICAL**: Check the ACTUAL "
            "input shapes from the graph usage section above, not just "
            "the spec. The code must work correctly for ALL actual "
            "input shapes, not just the spec-documented ones.\n\n"
            "**SAFETY RULE**: Never use `while` loops on tensor "
            "dimensions (e.g., `while tensor.dim() > N: tensor = "
            "tensor.squeeze(-1)`). If `squeeze(-1)` encounters a "
            "non-singleton last dimension, it becomes an infinite loop. "
            "Use explicit reshaping (e.g., `tensor.view(B, -1)`) or "
            "`flatten()` instead."
        )

        try:
            response = self._query_llm(
                sys_msg=system_msg,
                user_msg=user_msg,
            )
            self._log_llm_interaction(
                generation, user_msg, response,
                system_msg=system_msg,
                label="verify_operator_code",
            )
        except Exception as exc:
            logger.warning(f"Operator code verification failed: {exc}")
            return

        # Parse the LLM response
        import re as re_module

        ok_match = re_module.search(
            r"<OPERATOR_CODE_OK>\s*(true|false)\s*</OPERATOR_CODE_OK>",
            response,
            re_module.IGNORECASE,
        )
        if ok_match and ok_match.group(1).lower() == "true":
            logger.info(
                f"Gen {generation}: Operator code verification PASSED"
            )
            return

        # Extract the fixed code
        code_match = re_module.search(
            r"<FIXED_CODE>\s*```python\s*(.*?)\s*```\s*</FIXED_CODE>",
            response,
            re_module.DOTALL,
        )
        if not code_match:
            # Try without code fence
            code_match = re_module.search(
                r"<FIXED_CODE>\s*(.*?)\s*</FIXED_CODE>",
                response,
                re_module.DOTALL,
            )

        if not code_match:
            logger.warning(
                f"Gen {generation}: Operator code bugs detected "
                "but could not parse fixed code from LLM response"
            )
            return

        fixed_code = code_match.group(1).strip()

        # Validate syntax before saving
        import ast as ast_module
        try:
            ast_module.parse(fixed_code)
        except SyntaxError as exc:
            logger.warning(
                f"Gen {generation}: Fixed operator code has syntax "
                f"error: {exc}. Keeping original code."
            )
            return

        reason_match = re_module.search(
            r"<REASON>\s*(.*?)\s*</REASON>",
            response,
            re_module.DOTALL,
        )
        reason = (
            reason_match.group(1).strip()
            if reason_match
            else "no reason provided"
        )
        logger.info(
            f"Gen {generation}: Operator code fixed. Reason: {reason}"
        )

        # Save the fixed code — split into per-class files
        self._save_generated_operator(fixed_code, generation, target_dir=self._current_gen_lib_dir)

    # ==================================================================
    # LLM Meta-Summarizer
    # ==================================================================

    def _run_meta_summarizer(self, generation: int) -> Optional[str]:
        """Run LLM-based meta-summarizer to analyze evolution trends.

        Every ``_meta_summary_interval`` generations, asks the LLM to
        reflect on the evolution trajectory and generate strategic
        recommendations. The result is cached for exploration prompts
        and evolution wiki overview updates.

        Returns:
            The meta-summary string, or None if not triggered.
        """
        if not self._meta_summary_enabled:
            return None
        if self.llm_client is None:
            return None
        if generation - self._meta_summary_last_gen < self._meta_summary_interval:
            return None
        if len(self.population) < 5:
            return None

        self._meta_summary_last_gen = generation
        logger.info(f"Gen {generation}: Running LLM meta-summarizer")

        # Build a concise summary of evolution history for the LLM
        compact_history = self._format_performance_history_compact()
        direction_info = self._analyze_mutation_directions()

        insight_lines = []
        for entry in direction_info.get("generation_insights", []):
            insight_lines.append(
                f"  Gen {entry['gen']} (score={entry['score']:.1f}, "
                f"parent={entry.get('parent', '?')}): "
                f"{entry.get('core_insight', 'N/A')}"
            )

        prompt = f"""You are analyzing the evolution history of an autobidding algorithm.

{compact_history}

## Per-Generation Core Insights
{chr(10).join(insight_lines)}

## Stagnation Status
Generations since last improvement: {self._gens_since_improvement}
Best score: {self._best_score_so_far:.2f} (Gen {self._best_gen_so_far})

## Task
Summarize the evolution trajectory so far. Focus ONLY on analyzing what has
already happened — do NOT propose future directions or recommendations.

1. What patterns do you see in successful vs failed generations?
   (Which implementation changes led to score improvements? Which hurt?)
2. What are the key algorithmic insights learned from the trajectory?
   (What techniques/approaches have proven effective and why?)
3. What is the current performance trend?
   (Is the evolution converging, stagnating, or still exploring?)

IMPORTANT: This is a SUMMARY task only. Do NOT suggest next steps, future
directions, or recommendations. Exploration planning is handled separately.

Be concise (max 300 words). Focus on factual analysis of past results."""

        try:
            response = self._query_llm(
                sys_msg="You are an evolution strategy advisor.",
                user_msg=prompt,
            )
            # No truncation — full meta-summary is valuable context
            self._meta_summary_cache = response
            logger.info(
                f"Meta-summarizer produced {len(response)} chars"
            )

            # Save to workspace
            meta_dir = os.path.join(self.logs_dir, "meta_summary")
            os.makedirs(meta_dir, exist_ok=True)
            summary_path = os.path.join(
                meta_dir, f"meta_summary_gen{generation}.txt"
            )
            with open(summary_path, "w", encoding="utf-8") as f:
                f.write(response)

            self._evolution_wiki._meta_summary_cache = response

            return response
        except Exception as exc:
            logger.warning(f"Meta-summarizer failed: {exc}")
            return None

    def _maybe_trigger_web_search(
        self, generation: int, search_query: str
    ) -> None:
        """Trigger an async web search using a query from Exploration LLM.

        The search query is proposed by the Exploration LLM (via the
        ``<WEB_SEARCH>`` tag) as part of its exploration analysis.
        Papers are searched on arXiv and Semantic Scholar, then
        wiki-ified via ``ingest_literature()``.  Runs in a background
        thread — does not block evolution.

        Parameters
        ----------
        generation : int
            Current generation number.
        search_query : str
            Academic search query proposed by the Exploration LLM.
        """
        if not self._web_search_enabled:
            return
        if generation - self._web_search_last_gen < self._web_search_interval:
            return
        # Wait for any previous search thread to finish
        if self._web_search_thread is not None and self._web_search_thread.is_alive():
            logger.info("Previous web search still running — skipping")
            return

        self._web_search_last_gen = generation

        # Record the query for diversity tracking
        self._web_search_query_history.append(search_query)

        # Snapshot seen titles for cross-search dedup
        exclude_titles = list(self._web_search_seen_titles)

        def on_search_completed(
            papers: Optional[List[Dict[str, Any]]] = None,
        ) -> None:
            """Callback invoked when web search completes.

            Performs three steps:
            1. Save raw papers to workspace for traceability
            2. LLM deep analysis of each paper (motivation,
               innovation, method, relevance)
            3. Wiki-ify: persist analyses as structured literature pages
            """
            if not papers:
                return

            # Record paper titles for cross-search dedup.
            # Deduplicate within this batch and against existing buffer,
            # then trim to the bounded LRU window so the structure
            # cannot grow unboundedly across long runs.
            existing_lc = set(self._web_search_seen_titles)
            for paper in papers:
                title = paper.get("title", "")
                if not title:
                    continue
                title_lc = title.lower()
                if title_lc in existing_lc:
                    continue
                existing_lc.add(title_lc)
                self._web_search_seen_titles.append(title_lc)
            cap = self._web_search_seen_titles_max
            if cap > 0 and len(self._web_search_seen_titles) > cap:
                # Drop oldest entries
                excess = len(self._web_search_seen_titles) - cap
                del self._web_search_seen_titles[:excess]

            # Step 1: Save raw papers to workspace
            ws_dir = os.path.join(self.logs_dir, "web_search")
            os.makedirs(ws_dir, exist_ok=True)
            papers_path = os.path.join(
                ws_dir,
                f"web_search_papers_gen{generation}.txt",
            )
            with open(papers_path, "w", encoding="utf-8") as f:
                for i, paper in enumerate(papers, 1):
                    authors = ", ".join(paper.get("authors", [])[:3])
                    if len(paper.get("authors", [])) > 3:
                        authors += " et al."
                    f.write(f"--- Paper {i} ---\n")
                    f.write(f"Title: {paper.get('title', 'N/A')}\n")
                    f.write(f"Authors: {authors}\n")
                    f.write(f"Year: {paper.get('year', 'N/A')}\n")
                    f.write(f"Source: {paper.get('source', 'N/A')}\n")
                    url = paper.get("url", "")
                    if url:
                        f.write(f"URL: {url}\n")
                    f.write(f"Abstract: {paper.get('abstract', 'N/A')}\n")
                    full_text = paper.get("full_text", "")
                    if full_text:
                        f.write(
                            f"\n--- Full Text ({len(full_text)} chars) ---\n"
                            f"{full_text}\n"
                        )
                    f.write("\n")
            logger.info(
                "Saved %d retrieved papers to workspace", len(papers),
            )

            # Step 2: LLM deep analysis of each paper
            paper_analyses = []
            try:
                from lib.web_search import (
                    analyse_papers_with_llm,
                )
                from llm.query import query as llm_query

                paper_analyses = analyse_papers_with_llm(
                    papers=papers,
                    llm_query_fn=llm_query,
                )

                # Save analyses to workspace
                if paper_analyses:
                    analysis_path = os.path.join(
                        ws_dir,
                        f"web_search_analysis_gen{generation}.txt",
                    )
                    with open(
                        analysis_path, "w", encoding="utf-8",
                    ) as f:
                        for i, analysis in enumerate(paper_analyses, 1):
                            f.write(f"{'='*60}\n")
                            f.write(f"Paper {i}: {analysis['title']}\n")
                            f.write(f"{'='*60}\n\n")
                            f.write(f"## Motivation\n{analysis.get('motivation') or 'N/A'}\n\n")
                            f.write(f"## Core Innovation\n{analysis.get('core_innovation') or 'N/A'}\n\n")
                            f.write(f"## Method\n{analysis.get('method') or 'N/A'}\n\n")
                            f.write(f"## Relevance\n{analysis.get('relevance') or 'N/A'}\n\n")
                            f.write(f"## Actionable Ideas\n{analysis.get('actionable_ideas') or 'N/A'}\n\n")
                    logger.info(
                        "Saved %d paper analyses to workspace",
                        len(paper_analyses),
                    )
            except Exception as exc:
                logger.warning(
                    "LLM paper analysis failed: %s", exc,
                )

            try:
                self._evolution_wiki.ingest_literature(
                    generation=generation,
                    papers=papers,
                    paper_analyses=paper_analyses,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to ingest literature into wiki: %s", exc
                )

        try:
            from lib.web_search import async_search_papers

            self._web_search_thread = async_search_papers(
                query=search_query,
                callback=on_search_completed,
                max_papers=self._web_search_max_papers,
                sources=self._web_search_sources,
                s2_api_key=self._web_search_s2_api_key,
                exclude_titles=exclude_titles,
            )
            logger.info(
                "Gen %d: Async web search started (query: %s)",
                generation, search_query[:80],
            )
        except Exception as exc:
            logger.warning("Failed to start web search: %s", exc)

    @staticmethod
    def _validate_json(json_text: str) -> Optional[str]:
        """Validate that text is parseable JSON.

        Strips JavaScript-style comments (``//`` and ``#``) before
        parsing, since LLMs frequently produce JSON with comments.

        Returns None if valid, or an error message string if invalid.
        """
        from edit.blueprint_assembler import strip_json_comments

        cleaned = strip_json_comments(json_text)
        try:
            json.loads(cleaned)
            return None
        except json.JSONDecodeError as exc:
            return str(exc)
        except Exception as exc:
            return str(exc)

    def _attempt_fix_loop(
        self,
        parent_json: str,
        broken_json: str,
        error_message: str,
        generation: int,
        patch_type: str,
        run_preflight: bool = False,
    ) -> Optional[str]:
        """Ask LLM to fix a broken blueprint, up to MAX_FIX_ATTEMPTS times.

        Args:
            parent_json: The original parent blueprint JSON.
            broken_json: The broken blueprint JSON that failed validation.
            error_message: The error message from validation.
            generation: Current generation number.
            patch_type: Original patch type used.
            run_preflight: If True, also run preflight check after JSON
                validation passes. This catches dimensional mismatches and
                missing modules that pure JSON validation cannot detect.

        Returns:
            Fixed JSON string, or None if all attempts failed.
        """
        from edit.apply_diff import apply_diff_patch
        from edit.apply_full import apply_full_patch

        # Cache available operators once for the entire fix loop to
        # avoid rebuilding the (unchanged) catalogue on every attempt.
        cached_available_ops = self._build_available_operators(broken_json)

        # Track fix history so LLM can see what was already tried.
        fix_history: List[Dict[str, str]] = []

        for attempt in range(1, self.MAX_FIX_ATTEMPTS + 1):
            logger.info(
                f"Gen {generation}: Fix attempt {attempt}/{self.MAX_FIX_ATTEMPTS}"
            )

            fix_patch, fix_operator_code = self._generate_fix(
                broken_json, error_message, patch_type,
                available_operators=cached_available_ops,
                fix_history=fix_history,
            )

            if fix_patch is None:
                logger.warning(
                    f"Fix attempt {attempt}: LLM returned no patch"
                )
                fix_history.append({
                    "attempt": str(attempt),
                    "error": error_message,
                    "outcome": "LLM returned no patch",
                })
                continue

            if fix_operator_code:
                self._save_generated_operator(fix_operator_code, generation, target_dir=self._current_gen_lib_dir)

            # Apply fix patch - save to generation directory
            gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
            os.makedirs(gen_dir, exist_ok=True)
            fix_dir = os.path.join(
                gen_dir,
                f"fix_attempt_{attempt}",
            )
            os.makedirs(fix_dir, exist_ok=True)

            if patch_type == "diff":
                result = apply_diff_patch(
                    patch_str=fix_patch,
                    original_str=broken_json,
                    patch_dir=fix_dir,
                    language="json",
                    verbose=True,
                )
                fixed_json = result[0]
                fix_error = result[3]
            else:
                # Try structured JSON assembly first (same as main loop).
                # This correctly handles partial updates (e.g. only
                # new_operators) by merging into the broken blueprint
                # instead of replacing it entirely.
                from edit.blueprint_assembler import (
                    parse_structured_response,
                    assemble_blueprint,
                )
                fixed_json = None
                fix_error = None
                _, _, structured_dict, extra_code = (
                    parse_structured_response(fix_patch)
                )
                if structured_dict is not None:
                    if extra_code and not fix_operator_code:
                        self._save_generated_operator(
                            extra_code, generation, target_dir=self._current_gen_lib_dir
                        )
                    try:
                        fixed_json = assemble_blueprint(
                            broken_json, structured_dict
                        )
                        # Save structured JSON for debugging
                        json_path = os.path.join(
                            fix_dir, "structured.json"
                        )
                        with open(json_path, "w", encoding="utf-8") as jf:
                            json.dump(
                                structured_dict, jf, indent=2,
                                ensure_ascii=False,
                            )
                    except Exception as exc:
                        logger.warning(
                            f"Fix attempt {attempt}: structured assembly "
                            f"failed: {exc}, falling back to apply_full_patch"
                        )
                        fixed_json = None

                # Fallback to apply_full_patch if structured assembly
                # was not available or failed.
                if fixed_json is None:
                    result = apply_full_patch(
                        patch_str=fix_patch,
                        original_str=broken_json,
                        patch_dir=fix_dir,
                        language="json",
                        verbose=True,
                    )
                    fixed_json = result[0]
                    fix_error = result[3]

            if fix_error:
                logger.warning(
                    f"Fix attempt {attempt}: patch application failed: "
                    f"{fix_error}"
                )
                fix_history.append({
                    "attempt": str(attempt),
                    "error": error_message,
                    "outcome": f"Patch application failed: {fix_error}",
                })
                continue

            # Validate JSON syntax
            json_error = self._validate_json(fixed_json)
            if json_error:
                logger.warning(
                    f"Fix attempt {attempt}: JSON still invalid: {json_error}"
                )
                fix_history.append({
                    "attempt": str(attempt),
                    "error": error_message,
                    "outcome": f"JSON still invalid: {json_error}",
                })
                broken_json = fixed_json
                error_message = json_error
                continue

            logger.info(f"Fix attempt {attempt}: JSON validation passed")

            # Auto-fix dangling node references (e.g. LLM renamed a
            # node but forgot to update downstream inputs).
            from edit.blueprint_assembler import (
                validate_and_fix_node_refs,
            )
            fixed_json = validate_and_fix_node_refs(fixed_json)

            # Optionally run preflight to catch deeper errors (dimensional
            # mismatches, missing modules, forward-pass failures).
            if run_preflight:
                import tempfile
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", delete=False
                ) as tmp:
                    tmp.write(fixed_json)
                    tmp_path = tmp.name
                try:
                    from evaluation.evaluate import (
                        run_preflight_check,
                    )
                    pf_ok, pf_msg, pf_schema = run_preflight_check(
                        tmp_path, self._get_extra_lib_dirs()
                    )
                    if pf_schema:
                        self._latest_node_schema = pf_schema
                        self._save_node_schema(pf_schema, generation)
                finally:
                    os.unlink(tmp_path)

                if not pf_ok:
                    logger.warning(
                        f"Fix attempt {attempt}: preflight failed: {pf_msg}"
                    )
                    fix_history.append({
                        "attempt": str(attempt),
                        "error": error_message,
                        "outcome": f"Preflight failed: {pf_msg}",
                    })
                    broken_json = fixed_json
                    error_message = f"Preflight failed: {pf_msg}"
                    continue
                logger.info(
                    f"Fix attempt {attempt}: preflight passed"
                )

            return fixed_json

        logger.error(
            f"All {self.MAX_FIX_ATTEMPTS} fix attempts failed for "
            f"gen {generation}"
        )
        return None

    def _generate_fix(
        self,
        broken_json: str,
        error_message: str,
        patch_type: str,
        available_operators: Optional[str] = None,
        fix_history: Optional[List[Dict[str, str]]] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Ask LLM to fix a broken blueprint.

        Args:
            broken_json: The broken blueprint JSON.
            error_message: Error from validation / preflight.
            patch_type: Original patch type ("diff" or "full").
            available_operators: Pre-built operator catalogue string.
                If *None*, ``_build_available_operators()`` is called
                (backward-compatible but slightly slower).
            fix_history: List of previous fix attempts with their errors
                and outcomes, so the LLM can avoid repeating failed
                strategies.

        Returns:
            Tuple of (fix_patch_text, optional_new_operator_code).
        """
        if self.llm_client is None:
            return None, None

        # Use a lightweight fix-specific system prompt instead of the
        # full task prompt to save ~12 K tokens per fix call.
        sys_msg = self._apply_prompt_placeholders(BLUEPRINT_FIX_SYSTEM_MSG)
        if patch_type == "diff":
            sys_msg += "\n" + self._apply_prompt_placeholders(BLUEPRINT_DIFF_SYS_FORMAT)
        else:
            sys_msg += "\n" + self._apply_prompt_placeholders(BLUEPRINT_FULL_SYS_FORMAT)

        if available_operators is None:
            available_operators = self._build_available_operators(broken_json)

        # Include node schema in fix prompt so the LLM can see each
        # node's output shape and quickly diagnose dimension mismatches.
        node_schema_text = ""
        schema_section = self._format_node_schema()
        if schema_section:
            node_schema_text = "\n" + schema_section + "\n"

        # Build fix history section so LLM knows what was already tried.
        fix_history_section = ""
        if fix_history:
            history_lines = [
                "## Previous Fix Attempts (DO NOT repeat these mistakes)\n"
            ]
            for entry in fix_history:
                history_lines.append(
                    f"- **Attempt {entry['attempt']}**: "
                    f"Error was: `{entry['error']}` → "
                    f"Outcome: {entry['outcome']}"
                )
            history_lines.append(
                "\nLearn from the pattern above. If the same dimension "
                "mismatch keeps appearing at different nodes, the root "
                "cause is likely a shared upstream issue (e.g. sequence "
                "length tripling after interleave). Fix ALL affected "
                "nodes at once, not just the one that errors first.\n"
            )
            fix_history_section = "\n".join(history_lines)

        # Build generated operator code section so LLM can see the
        # actual Python code that will run (not just the spec).
        generated_code_section = self._build_generated_operator_code_section()

        user_msg = BLUEPRINT_FIX_USER_MSG.format(
            blueprint_yaml=broken_json,
            dataflow_graph=self._build_dataflow_graph(broken_json),
            error_message=error_message,
            available_operators=available_operators,
            node_schema_section=node_schema_text,
            generated_operator_code_section=generated_code_section,
            fix_history_section=fix_history_section,
        )

        # Inject exploration direction so the fix LLM knows the
        # original design intent and can fix towards it rather than
        # stripping away the new functionality.
        exploration_direction = getattr(
            self, "_current_exploration_direction", None
        )
        if exploration_direction:
            user_msg += (
                f"\n\n## Original Design Intent\n"
                f"This blueprint was designed to implement the following "
                f"exploration direction. When fixing, preserve this intent "
                f"— fix the bug while keeping the algorithmic idea intact:\n\n"
                f"**{exploration_direction}**"
            )

        try:
            response_text = self._query_llm(sys_msg, user_msg)
        except Exception as exc:
            logger.error(f"LLM fix query failed: {exc}")
            return None, None

        # Log fix interaction
        self._log_llm_interaction(
            generation=self.generation,
            user_msg=f"[FIX REQUEST]\n{user_msg}",
            response_text=response_text,
            system_msg=sys_msg,
        )

        _, _, patch_text, python_code = self._parse_llm_response(
            response_text, patch_type
        )
        return patch_text, python_code

    def _build_generated_operator_code_section(self) -> str:
        """Read all generated operator .py files from the current generation's
        generated_lib directory and format them for the fix prompt.

        This lets the fix LLM see the actual Python code that will run,
        not just the operator spec declared in the blueprint JSON.
        """
        lib_dir = getattr(self, "_current_gen_lib_dir", None)
        if not lib_dir or not os.path.isdir(lib_dir):
            return ""

        code_blocks = []
        for filename in sorted(os.listdir(lib_dir)):
            if not filename.endswith(".py") or filename == "__init__.py":
                continue
            filepath = os.path.join(lib_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                if content:
                    module_name = filename[:-3]  # strip .py
                    code_blocks.append(
                        f"### generated_lib.{module_name}\n"
                        f"```python\n{content}\n```"
                    )
            except Exception:
                continue

        if not code_blocks:
            return ""

        header = (
            "## Custom Operator Code (actual code on disk)\n"
            "The following Python files are the ACTUAL operator "
            "implementations that will be loaded. If you provide a "
            "new <CODE> block for any of these, it will REPLACE the "
            "file on disk. Make sure your blueprint's operator spec "
            "matches the code.\n\n"
        )
        return header + "\n\n".join(code_blocks) + "\n"

    def _build_generated_lib_inventory(self) -> str:
        """Build a concise inventory of all generated_lib modules.

        Scans the current generation's ``generated_lib/`` directory and
        lists each module's exact ``class_path`` so the Blueprint LLM
        can reference existing operators without guessing filenames.

        Returns
        -------
        str
            Formatted inventory section, or empty string if no modules.
        """
        import re as _inv_re

        lib_dir = getattr(self, "_current_gen_lib_dir", None)
        if not lib_dir or not os.path.isdir(lib_dir):
            return ""

        inventory_lines = []
        for filename in sorted(os.listdir(lib_dir)):
            if not filename.endswith(".py") or filename.startswith("_"):
                continue
            filepath = os.path.join(lib_dir, filename)
            module_name = filename[:-3]
            try:
                with open(filepath, "r", encoding="utf-8") as fh:
                    content = fh.read()
            except Exception:
                continue
            # Extract all class names defined in the file
            class_names = _inv_re.findall(
                r"^class\s+(\w+)\s*[\(:]", content, _inv_re.MULTILINE
            )
            for cls_name in class_names:
                class_path = f"generated_lib.{module_name}.{cls_name}"
                inventory_lines.append(f"- `{class_path}`")

        if not inventory_lines:
            return ""

        return (
            "## Available Custom Operators (generated_lib)\n"
            "The following custom operators already exist on disk. "
            "When referencing them in blueprint JSON, use the EXACT "
            "class_path shown below. Do NOT invent module names — "
            "if the operator you need is not listed here, declare it "
            "in design.new_operators and provide a <CODE> block.\n\n"
            + "\n".join(inventory_lines)
            + "\n"
        )

    def _extract_relevant_framework_rules(
        self, error_message: str
    ) -> str:
        """Extract framework_rules.md sections relevant to an error.

        Splits ``framework_rules.md`` by ``## `` headings and returns
        sections whose content has keyword overlap with the error
        message.  This is a generic keyword-matching mechanism — it
        does not hard-code any algorithm-specific terms.

        Parameters
        ----------
        error_message : str
            The error text from validation or preflight.

        Returns
        -------
        str
            Relevant rule sections, or empty string if none found.
        """
        if not error_message:
            return ""

        # Locate framework_rules.md in the wiki directory
        wiki_dir = getattr(self, "_evolution_wiki", None)
        if wiki_dir is None:
            return ""
        rules_path = os.path.join(
            getattr(wiki_dir, "_wiki_dir", ""), "framework_rules.md"
        )
        if not os.path.exists(rules_path):
            return ""

        try:
            with open(rules_path, "r", encoding="utf-8") as fh:
                rules_content = fh.read()
        except Exception:
            return ""

        # Split by ## headings into sections
        import re as _rules_re
        sections = _rules_re.split(r"\n(?=## )", rules_content)

        # Tokenize error message into meaningful keywords (3+ chars)
        error_lower = error_message.lower()
        error_tokens = set(
            word for word in _rules_re.findall(r"[a-z_]{3,}", error_lower)
        )

        # Score each section by keyword overlap
        relevant_sections = []
        for section in sections:
            section_lower = section.lower()
            section_tokens = set(
                _rules_re.findall(r"[a-z_]{3,}", section_lower)
            )
            overlap = error_tokens & section_tokens
            # Require at least 2 overlapping keywords to avoid noise
            if len(overlap) >= 2:
                relevant_sections.append(section.strip())

        if not relevant_sections:
            return ""

        return (
            "\n\n## Relevant Framework Rules\n"
            "The following framework rules are relevant to the current "
            "error. Read them carefully before attempting the fix:\n\n"
            + "\n\n".join(relevant_sections)
            + "\n"
        )

    def _collect_recent_errors(self, max_entries: int = 3) -> str:
        """Collect recent error messages for LLM context.

        Reads from ``_failed_generations`` (failed samples are not in
        ``self.population`` to prevent them from being selected as parents).
        """
        if not self._failed_generations:
            return "None"

        recent = self._failed_generations[-max_entries:]
        lines = []
        for entry in recent:
            gen = entry["generation"]
            error = entry["metrics"].get("error", "unknown")
            lines.append(f"- Gen {gen}: {error}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Dynamic Meta-Recommendations (evolution feedback)
    # ------------------------------------------------------------------

    def _build_meta_recommendations(self) -> str:
        """Build dynamic meta-recommendations based on evolution history.

        Analyzes the full population to generate adaptive guidance:
        - Current evolution phase (early explore / mid deepen / late refine)
        - Mutation direction statistics (what's been tried, success rates)
        - Exhausted directions (stop repeating failures)
        - Suggested exploration directions
        - Operator redundancy warnings

        Returns:
            A formatted string injected into the LLM user prompt.
        """
        total = len(self.population)
        if total <= 1:
            return (
                "This is the first evolution generation. Propose a meaningful "
                "improvement — preferably a new algorithmic idea rather than "
                "simple parameter changes."
            )

        lines: List[str] = []

        # ── 1. Phase Detection ──
        ratio = total / max(self.num_generations, 1)
        if ratio < 0.15:
            phase = "early_explore"
            lines.append("## Current Phase: Early Exploration")
            lines.append(
                f"Progress: {total}/{self.num_generations} generations "
                f"({ratio*100:.0f}%). Early stage — most of the budget "
                f"remains for experimentation."
            )
        elif ratio < 0.5:
            phase = "mid_deepen"
            lines.append("## Current Phase: Mid-Stage")
            lines.append(
                f"Progress: {total}/{self.num_generations} generations "
                f"({ratio*100:.0f}%). Review the Exploration Log and "
                f"performance history to decide your next direction."
            )
        elif ratio < 0.8:
            phase = "late_combine"
            lines.append("## Current Phase: Late-Stage")
            lines.append(
                f"Progress: {total}/{self.num_generations} generations "
                f"({ratio*100:.0f}%). Remaining budget is limited."
            )
        else:
            phase = "final_refine"
            lines.append("## Current Phase: Final Stage")
            lines.append(
                f"Progress: {total}/{self.num_generations} generations "
                f"({ratio*100:.0f}%). Very few generations remain."
            )

        # ── 2. Score Landscape ──
        valid_scores = [
            p["metrics"].get("combined_score", 0)
            for p in self.population
            if p["metrics"].get("combined_score", 0) > 0
        ]
        if valid_scores:
            best_score = self._best_of_scores(valid_scores)
            median_score = sorted(valid_scores)[len(valid_scores) // 2]
            seed_score = self.population[0]["metrics"].get("combined_score", 0)
            diff_vs_seed = best_score - seed_score
            lines.append("")
            lines.append(f"## Score Landscape")
            lines.append(f"- Seed baseline: {seed_score:.2f}")
            lines.append(f"- Current best: {best_score:.2f} "
                         f"({diff_vs_seed:+.2f} vs seed)")
            lines.append(f"- Median: {median_score:.2f}")
            lines.append(f"- Evaluated: {len(valid_scores)}/{total} generations")

        # ── 3. Per-Generation Insights ──
        direction_info = self._analyze_mutation_directions()
        insights = direction_info.get("generation_insights", [])

        if insights:
            lines.append("")
            lines.append("## Per-Generation Core Insights")
            lines.append(
                "Each generation's core innovation and score. "
                "Use this to balance exploration (trying new "
                "directions) vs exploitation (deepening promising ones)."
            )
            for entry in insights:
                score_val = entry.get("score", 0)
                parent_val = entry.get("parent", "?")
                core = entry.get("core_insight", "N/A")
                lines.append(
                    f"- Gen {entry['gen']} "
                    f"(score={score_val:.1f}, parent={parent_val}): "
                    f"{core}"
                )

        # ── 4. LLM Meta-Summary ──
        # Meta-summary is now integrated into wiki overview rewrite.
        # No longer injected independently into Blueprint LLM.

        # ── 5. Operator Redundancy Warning ──
        redundant = self._detect_operator_redundancy()
        if redundant:
            lines.append("")
            lines.append("## Operator Redundancy Warning")
            lines.append(
                "The following operator types have been generated multiple "
                "times with cosmetically different implementations. "
                "Do NOT create another variant — reuse existing ones or "
                "try a completely different approach."
            )
            for category, names in redundant.items():
                lines.append(
                    f"- **{category}** ({len(names)} variants): "
                    f"{', '.join(names[:5])}"
                    + (f" +{len(names)-5} more" if len(names) > 5 else "")
                )

        # ── 6. Web Search Directions ──
        # Web search directions are now wiki-ified (literature/ pages)
        # and injected via the unified wiki knowledge. No longer
        # duplicated independently in Blueprint LLM prompt.

        # ── 7. Improvement Status ──
        if self._detect_stagnation():
            lines.append("")
            lines.append("## Improvement Status")
            lines.append(
                f"No improvement for {self._gens_since_improvement} "
                f"generations (best score: Gen {self._best_gen_so_far}). "
                f"Consider whether current approaches need refinement "
                f"or a fundamentally different direction is needed."
            )

        # ── 9. Exploration Log Summary ──
        exploration_entries = self._exploration_log.entries
        if exploration_entries:
            effective_count = sum(
                1 for e in exploration_entries if e["status"] == "effective"
            )
            proposed_count = sum(
                1 for e in exploration_entries if e["status"] == "proposed"
            )
            total_count = len(exploration_entries)
            lines.append("")
            lines.append(
                f"## Exploration Log: {total_count} directions tracked "
                f"({effective_count} effective, {proposed_count} untried)"
            )

        return "\n".join(lines)

    def _analyze_mutation_directions(self) -> Dict[str, Any]:
        """Collect per-generation insight data for exploration analysis.

        Instead of hard-coded keyword classification, this method
        collects each generation's ``core_insight``, ``description``,
        and ``score`` from the population and blueprint files.  The
        raw data is passed to the wiki, which formats it for the
        overview-rewrite LLM to perform global theme clustering.

        Returns:
            Dict with ``generation_insights`` — a list of dicts, each
            containing ``gen``, ``score``, ``core_insight``,
            ``description``, and ``parent``.
        """
        generation_insights = []

        for entry in self.population:
            gen = entry["generation"]
            if gen == 0:
                continue  # Skip seed

            score = entry["metrics"].get("combined_score", 0)
            description = entry.get("description", "")
            parent = entry.get("parent")

            # Read core_insight and structural info from the blueprint file
            core_insight = ""
            structural_fingerprint = ""
            bp_path = entry.get("blueprint_path", "")
            if bp_path and os.path.isfile(bp_path):
                try:
                    with open(bp_path, "r", encoding="utf-8") as f:
                        bp_data = json.load(f)
                    core_insight = (
                        bp_data.get("design", {}).get("core_insight", "")
                    )
                    nodes = bp_data.get(
                        "graph_nodes",
                        bp_data.get("graph", {}).get("nodes", {}),
                    )
                    if nodes:
                        backbone_ops = []
                        aux_ops = []
                        loss_ops = []
                        for nd in nodes.values():
                            cp = nd.get("class_path", "")
                            mod_name = cp.rsplit(".", 1)[-1] if cp else ""
                            if "loss" in mod_name.lower():
                                loss_ops.append(mod_name)
                            elif (
                                cp.startswith("lib.modules.dt.")
                                or "Transformer" in mod_name
                            ):
                                backbone_ops.append(mod_name)
                            else:
                                aux_ops.append(mod_name)
                        structural_fingerprint = (
                            f"{len(nodes)} nodes, "
                            f"{len(loss_ops)} loss | "
                            f"backbone: "
                            f"{', '.join(sorted(set(backbone_ops))) or 'none'}"
                            f" | aux: "
                            f"{', '.join(sorted(set(aux_ops))) or 'none'}"
                        )
                except (json.JSONDecodeError, IOError):
                    pass

            # Fallback: use description if core_insight is empty
            if not core_insight and description:
                core_insight = description[:200]

            # Include parent_score so the wiki/overview LLM can compute
            # improvement rates without needing external lookups
            parent_score = None
            if parent is not None:
                parent_entry = next(
                    (p for p in self.population
                     if p["generation"] == parent), None
                )
                if parent_entry:
                    parent_score = parent_entry["metrics"].get(
                        "combined_score", None
                    )

            insight_entry = {
                "gen": gen,
                "score": score,
                "core_insight": core_insight,
                "description": description,
                "parent": parent,
                "parent_score": parent_score,
            }
            if structural_fingerprint:
                insight_entry["structural_fingerprint"] = (
                    structural_fingerprint
                )
            generation_insights.append(insight_entry)

        return {"generation_insights": generation_insights}

    def _classify_generation_directions(
        self, gen_dir: str
    ) -> List[str]:
        """Classify mutation directions for a single generation."""
        patch_dir = os.path.join(gen_dir, "patch")
        if not os.path.isdir(patch_dir):
            return ["unknown"]

        # Read patch content
        diff_text = ""
        for fname in ["search_replace.txt", "rewrite.txt", "edit.diff"]:
            fpath = os.path.join(patch_dir, fname)
            if os.path.exists(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        diff_text = f.read()
                    break
                except IOError:
                    pass

        if not diff_text:
            return ["unknown"]

        # Keyword-based classification, but with more granular
        # idea-level categories
        directions = []
        lower_text = diff_text.lower()

        idea_keywords = {
            "value_estimation": [
                "value", "critic", "v_pred", "predicted_values",
                "value_head", "iql", "implicit_q",
            ],
            "new_architecture_node": [
                "generated_lib.", "class_path",
            ],
            "loss_modification": [
                "loss_function", "smooth_l1", "mse", "loss:",
                "criterion", "loss_node",
            ],
            "normalization": [
                "layernorm", "batchnorm", "normaliz", "state_norm",
            ],
            "gating_mechanism": [
                "gating", "gate", "budget_gating", "sigmoid",
            ],
            "temporal_processing": [
                "temporal", "conv1d", "temporalconv", "kernel_size",
            ],
            "attention_modification": [
                "attention", "cross_attn", "multi_head",
            ],
            "training_strategy": [
                "optimizer", "scheduler", "warmup", "cosine",
            ],
            "hyperparameter_only": [],  # detected below
        }

        for category, keywords in idea_keywords.items():
            for keyword in keywords:
                if keyword in lower_text:
                    directions.append(category)
                    break

        # Detect pure hyperparameter changes (no structural keywords)
        structural_keywords = [
            "class_path", "generated_lib", "nodes:", "layernorm",
            "loss_function", "gating", "gate", "temporal", "conv",
            "attention", "value", "critic",
        ]
        has_structural = any(kw in lower_text for kw in structural_keywords)

        hp_keywords = [
            "embed_dim", "transformer_layers", "transformer_heads",
            "mlp_dim", "dropout", "learning_rate", "lr:", "weight_decay",
            "batch_size", "num_steps",
        ]
        has_hp = any(kw in lower_text for kw in hp_keywords)

        if has_hp and not has_structural:
            directions.append("hyperparameter_only")

        return directions if directions else ["unknown"]

    @staticmethod
    def _assess_direction(
        stats: Dict[str, Any],
        **_kwargs,
    ) -> str:
        """Generate a factual summary string for a mutation direction.

        Provides raw statistics without hard-coded judgments — the LLM
        decides how to interpret the data and balance exploration vs
        exploitation.
        """
        count = stats["count"]
        improvement_rate = stats["improvement_rate"]
        return (
            f"{count} attempts, "
            f"{improvement_rate:.0%} improved over seed"
        )

    # ------------------------------------------------------------------
    # Per-generation generated_lib isolation
    # ------------------------------------------------------------------

    def _get_gen_lib_dir(self, generation: int) -> str:
        """Return the per-generation generated_lib directory path."""
        gen_dir = os.path.join(
            self.generations_dir, f"gen_{generation}", "generated_lib"
        )
        return gen_dir

    def _prepare_gen_lib(
        self, generation: int, parent_generation: int
    ) -> None:
        """Prepare an isolated generated_lib for *generation*.

        1. Flush ``sys.modules`` entries for ``generated_lib.*`` so that
           the new generation does not accidentally reuse cached modules
           from a previous generation.
        2. Create ``gen_<N>/generated_lib/``.
        3. Copy all ``.py`` files from the parent generation's
           ``generated_lib/`` (falling back to the global directory for
           gen 0 or when the parent has no per-gen lib).
        """
        import shutil

        self._flush_generated_lib_modules()

        gen_lib_dir = self._get_gen_lib_dir(generation)
        os.makedirs(gen_lib_dir, exist_ok=True)

        # Determine source directory: parent's per-gen lib, or global
        parent_gen_lib = self._get_gen_lib_dir(parent_generation)
        if os.path.isdir(parent_gen_lib):
            source_dir = parent_gen_lib
        else:
            source_dir = self.generated_lib_dir

        # Copy all .py files from source to the new generation's lib
        if os.path.isdir(source_dir):
            for fname in os.listdir(source_dir):
                if not fname.endswith(".py"):
                    continue
                src = os.path.join(source_dir, fname)
                dst = os.path.join(gen_lib_dir, fname)
                shutil.copy2(src, dst)

        # Ensure __init__.py exists
        init_path = os.path.join(gen_lib_dir, "__init__.py")
        if not os.path.exists(init_path):
            with open(init_path, "w") as f:
                f.write(
                    '"""Per-generation generated operators."""\n'
                )

        self._current_gen_lib_dir = gen_lib_dir
        logger.info(
            f"Gen {generation}: Prepared isolated generated_lib "
            f"(copied from gen {parent_generation})"
        )

    def _get_extra_lib_dirs(self) -> list:
        """Return the ``extra_lib_dirs`` list for the current generation.

        If a per-generation lib directory is active, its *parent*
        directory (i.e. ``gen_N/``) is used so that
        ``generated_lib.<module>.<Class>`` resolves correctly.
        Falls back to ``[self.workspace_dir]``.
        """
        if self._current_gen_lib_dir and os.path.isdir(
            self._current_gen_lib_dir
        ):
            # extra_lib_dirs expects the *parent* of generated_lib/
            gen_dir = os.path.dirname(self._current_gen_lib_dir)
            return [gen_dir, self.workspace_dir]
        return [self.workspace_dir]

    def _get_generated_lib_search_dirs(self) -> list:
        """Return ordered list of generated_lib directories to search.

        Per-generation directory first (if active), then global fallback.
        """
        dirs = []
        if self._current_gen_lib_dir and os.path.isdir(
            self._current_gen_lib_dir
        ):
            dirs.append(self._current_gen_lib_dir)
        if os.path.isdir(self.generated_lib_dir):
            dirs.append(self.generated_lib_dir)
        return dirs

    @staticmethod
    def _flush_generated_lib_modules() -> None:
        """Remove all ``generated_lib.*`` entries from ``sys.modules``.

        This prevents stale cached modules from a previous generation
        from being reused when a new generation loads its own
        (potentially different) operator code.
        """
        import sys as _sys

        stale_keys = [
            key for key in _sys.modules
            if key == "generated_lib" or key.startswith("generated_lib.")
        ]
        for key in stale_keys:
            del _sys.modules[key]

    def _detect_operator_redundancy(self) -> Dict[str, List[str]]:
        """Detect redundant generated operators by reading their code.

        Groups operators by functional similarity (e.g., all 'add' variants,
        all 'gate' variants).
        """
        if not os.path.isdir(self.generated_lib_dir):
            return {}

        categories: Dict[str, List[str]] = {}
        for fname in sorted(os.listdir(self.generated_lib_dir)):
            if not fname.endswith(".py") or fname == "__init__.py":
                continue
            module_name = fname[:-3]

            # Classify by filename pattern
            lower = module_name.lower()
            if any(k in lower for k in ["add", "residual_add", "sum"]):
                categories.setdefault("tensor_addition", []).append(module_name)
            elif any(k in lower for k in ["gate", "gating", "budget"]):
                categories.setdefault("gating_mechanism", []).append(module_name)
            elif any(k in lower for k in ["norm", "normaliz", "scale"]):
                categories.setdefault("normalization", []).append(module_name)
            elif any(k in lower for k in ["attention", "attn", "fusion"]):
                categories.setdefault("attention_fusion", []).append(module_name)

        # Only report redundant categories (3+ variants)
        return {
            cat: names for cat, names in categories.items()
            if len(names) >= 3
        }

    def _generate_exploration_suggestions(
        self,
        direction_info: Dict[str, Any],
        phase: str,
    ) -> List[str]:
        """Generate open-ended exploration guidance based on analysis.

        Instead of prescribing specific ideas, this nudges the LLM to
        think about under-explored PROBLEM ASPECTS and encourages
        autonomous idea discovery.
        """
        suggestions = []
        tried = set(direction_info["direction_counts"].keys())

        # Open-ended thinking prompts — framed as questions, not answers
        thinking_prompts = [
            (
                "value_estimation",
                "The baseline only predicts actions. Consider: what "
                "additional learning signals could help the model understand "
                "which states lead to high returns? What auxiliary predictions "
                "would force deeper understanding of the bidding environment?",
            ),
            (
                "loss_modification",
                "The current loss only measures action accuracy. Think about: "
                "what properties should a good bidding strategy have beyond "
                "matching historical actions? Design a custom loss node in "
                "the graph that captures your idea.",
            ),
            (
                "temporal_processing",
                "Bidding happens across 48 timesteps with budget constraints. "
                "How should the model process temporal information differently "
                "from standard causal attention? What temporal patterns matter "
                "for bid optimization?",
            ),
            (
                "gating_mechanism",
                "The model treats all timesteps uniformly. But bidding strategy "
                "should change based on remaining budget and time. How can the "
                "model's behavior adapt based on the current situation?",
            ),
            (
                "attention_modification",
                "Standard attention treats all past timesteps equally. In "
                "bidding, what kind of attention pattern would be more useful? "
                "Think about what the model should focus on at different stages.",
            ),
        ]

        for prompt_name, prompt in thinking_prompts:
            if prompt_name not in tried:
                suggestions.append(prompt)
            if len(suggestions) >= 2:
                break

        # Phase-specific open-ended guidance
        if phase == "early_explore":
            suggestions.append(
                "This is EARLY exploration. Propose a genuinely novel "
                "algorithmic idea — something that changes HOW the model "
                "reasons about bidding, not just what layers it uses. "
                "If your idea needs a custom loss function, design it as "
                "a loss node in the graph."
            )
        elif phase in ("mid_deepen", "late_combine"):
            # Check which directions worked well, excluding exhausted ones
            exhausted_names = {
                d for d, _ in direction_info.get("exhausted", [])
            }
            good_dirs = [
                d for d, stats in direction_info.get("ranked_directions", [])
                if stats.get("improvement_rate", 0) > 0.4
                and d not in exhausted_names
            ]
            if good_dirs:
                suggestions.append(
                    f"Promising directions so far: {', '.join(good_dirs[:3])}. "
                    f"Can you deepen one of these — or combine two of them "
                    f"into a synergistic approach?"
                )

        return suggestions

    # ------------------------------------------------------------------
    # Enhanced Performance History
    # ------------------------------------------------------------------

    def _format_performance_history_rich(self) -> str:
        """Format performance history with mutation type annotations.

        Unlike the plain version, this includes what each generation
        tried and whether it worked, giving the LLM a clear picture
        of the evolution trajectory.
        """
        lines = ["Generation | Score | Change vs Seed | What Changed"]
        lines.append("-" * 70)

        seed_score = self.population[0]["metrics"].get("combined_score", 0)
        sorted_pop = sorted(self.population, key=lambda x: x["generation"])

        # Show last 30 generations + best generation + seed
        if self._higher_is_better:
            best_entry = max(
                self.population,
                key=lambda p: p["metrics"].get("combined_score", 0),
            )
        else:
            best_entry = min(
                self.population,
                key=lambda p: p["metrics"].get("combined_score", float("inf")),
            )
        recent = sorted_pop[-30:]
        show_gens = {0, best_entry["generation"]}
        show_gens.update(e["generation"] for e in recent)

        for entry in sorted_pop:
            gen = entry["generation"]
            if gen not in show_gens:
                continue

            score = entry["metrics"].get("combined_score", 0)
            error = entry["metrics"].get("error", "")

            if error:
                change = "FAIL"
                what = f"ERROR: {error[:80]}"
            elif score > 0:
                delta = score - seed_score
                change = f"{'+' if delta >= 0 else ''}{delta:.2f}"
                # Get mutation summary
                gen_dir = os.path.join(self.generations_dir, f"gen_{gen}")
                dirs = self._classify_generation_directions(gen_dir)
                what = ", ".join(dirs[:3])
                if gen == 0:
                    what = "seed (baseline)"
            else:
                change = "N/A"
                what = "evaluation failed"

            best_marker = " ★" if gen == best_entry["generation"] else ""
            lines.append(
                f"Gen {gen:>3d} | {score:>9.2f} | {change:>10s} | "
                f"{what}{best_marker}"
            )

        return "\n".join(lines)

    @staticmethod
    def _build_dataflow_graph(blueprint_text: str) -> str:
        """Build a human-readable data flow graph from a blueprint JSON.

        Parses the blueprint's graph.nodes section and generates a concise
        ASCII representation of the computation graph, showing how data
        flows from inputs through intermediate nodes to outputs.

        Example output:
            ## Data Flow Graph
            ```
            states ──→ state_embeds ──→ transformer_output ──→ predicted_actions ──→ loss
            actions ──→ action_embeds ──→ transformer_output                        ↑
            returns_to_go ──→ rtg_embeds ──→ transformer_output          actions ───┘
            attention_mask ──→ loss
            ```

        Returns:
            Formatted data flow section, or empty string if parsing fails.
        """
        try:
            bp = json.loads(blueprint_text)
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning(f"Failed to parse blueprint JSON for dataflow graph: {exc}")
            return ""

        try:
            result = BlueprintEvolutionRunner._build_dataflow_graph_inner(bp)
            if not result:
                logger.debug("Dataflow graph is empty — blueprint may have no graph.nodes")
            return result
        except Exception as exc:
            logger.warning(f"Failed to build dataflow graph: {exc}")
            return ""

    @staticmethod
    def _build_dataflow_graph_inner(bp: dict) -> str:
        """Inner implementation of dataflow graph building.

        Separated so that the outer method can catch any unexpected
        errors (e.g. malformed node definitions from the LLM) and
        return an empty string instead of crashing.
        """
        nodes = bp.get("graph", {}).get("nodes", {})
        if not nodes:
            return ""

        # Extract display name for each node from class_path (short class name).
        # Node key = output name (no separate output field).
        node_display: Dict[str, str] = {}
        for node_name, node_def in nodes.items():
            class_path = node_def.get("class_path", "")
            short_class = class_path.rsplit(".", 1)[-1] if class_path else node_name
            node_display[node_name] = short_class

        # Build adjacency: for each node, collect its input sources.
        # NOTE: LLM may produce inline node defs (dicts) as input values
        # instead of string references.  We skip non-string sources to
        # avoid "unhashable type: 'dict'" errors.
        node_inputs: Dict[str, List[Tuple[str, str]]] = {}
        for node_name, node_def in nodes.items():
            inputs = node_def.get("inputs", {})
            node_inputs[node_name] = [
                (param, source)
                for param, source in inputs.items()
                if isinstance(source, str)
            ]

        # Collect all graph input names (sources that are not node keys).
        all_node_names = set(nodes.keys())
        graph_inputs: set = set()
        for _, inputs in node_inputs.items():
            for _, source in inputs:
                if source not in all_node_names:
                    graph_inputs.add(source)

        # Build reverse adjacency: source -> list of target nodes
        source_to_targets: Dict[str, List[str]] = {}
        for node_name, inputs in node_inputs.items():
            for _, source in inputs:
                source_to_targets.setdefault(source, []).append(node_name)

        # Topological sort for display order
        in_degree: Dict[str, int] = {name: 0 for name in all_node_names}
        for node_name, inputs in node_inputs.items():
            for _, source in inputs:
                if source in all_node_names:
                    in_degree[node_name] += 1

        sorted_nodes: List[str] = []
        queue = sorted(n for n in all_node_names if in_degree[n] == 0)
        while queue:
            node = queue.pop(0)
            sorted_nodes.append(node)
            for target in source_to_targets.get(node, []):
                if target in in_degree:
                    in_degree[target] -= 1
                    if in_degree[target] == 0:
                        queue.append(target)
                        queue.sort()

        # Build edge list in a readable format.
        # Each node is displayed as:
        #   [INPUT] a, b ──→ [ClassName] ──→ node_name
        lines: List[str] = []
        lines.append("## Data Flow Graph")
        lines.append(
            "The arrows below show how data flows through the "
            "computation graph (input → [Node] → output):"
        )
        lines.append("```")

        for node_name in sorted_nodes:
            raw_inputs = node_inputs.get(node_name, [])
            display = node_display[node_name]
            node_def = nodes.get(node_name, {})
            shape_annotation = node_def.get("expected_output", "")
            shape_suffix = f" -> {shape_annotation}" if shape_annotation else ""

            # Collect all sources feeding this node
            input_parts: List[str] = []
            seen_sources: set = set()
            for _, source in raw_inputs:
                if source in seen_sources:
                    continue
                seen_sources.add(source)
                input_parts.append(source)

            if input_parts:
                # Tag graph-level inputs with [INPUT]
                tagged_parts: List[str] = []
                graph_batch: List[str] = []
                for part in input_parts:
                    if part in graph_inputs:
                        graph_batch.append(part)
                    else:
                        if graph_batch:
                            tagged_parts.append(
                                f"[INPUT] {', '.join(graph_batch)}"
                            )
                            graph_batch = []
                        tagged_parts.append(part)
                if graph_batch:
                    tagged_parts.append(
                        f"[INPUT] {', '.join(graph_batch)}"
                    )

                sources_str = ", ".join(tagged_parts)
                lines.append(
                    f"  {sources_str} ──→ [{display}] ──→ {node_name}{shape_suffix}"
                )
            else:
                lines.append(f"  [{display}] ──→ {node_name}{shape_suffix}")

        # Mark output nodes
        outputs = bp.get("graph", {}).get("train", {}).get("outputs", [])
        if outputs:
            lines.append("")
            lines.append(f"  Output nodes: {', '.join(outputs)}")

        lines.append("```")
        return "\n".join(lines)

    def _build_available_operators(self, blueprint_yaml: str = "") -> str:
        """Build a formatted list of available operators for LLM context.

        Scans every paradigm folder under ``lib/modules/``, the shared utility
        ops, and the workspace's ``generated_lib/``.  Includes forward()
        parameter names and init_args so the LLM can correctly wire node
        inputs, deduplicates generated operators by forward body hash, and
        caps them at 5 to save tokens.
        """
        operators = []

        # Paradigm operators live in sub-folders of lib/modules/ (e.g.
        # lib/modules/dt/); the shared files (losses.py, ops.py) sit directly
        # in lib/modules/.  Every paradigm folder present is offered, so
        # adding one requires no change here.

        lib_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "lib", "modules",
        )

        # Collect (filepath, class_path_prefix) pairs for every paradigm folder
        files_to_load: list[tuple[str, str]] = []
        paradigm_dirs = []
        if os.path.isdir(lib_dir):
            paradigm_dirs = sorted(
                name for name in os.listdir(lib_dir)
                if not name.startswith("__")
                and os.path.isdir(os.path.join(lib_dir, name))
            )
        for pdir in paradigm_dirs:
            paradigm_subdir = os.path.join(lib_dir, pdir)
            for filename in sorted(os.listdir(paradigm_subdir)):
                if not filename.endswith('.py') or filename == '__init__.py':
                    continue
                # Skip a module named after the paradigm folder itself
                # (i.e. `dt.py` inside `lib/modules/dt/`).  By convention such
                # a file is a monolithic single-class implementation kept for
                # backward compatibility, and it should NOT appear in the
                # Available Operators list — the modular decompositions
                # (dt_core, dt_encoder, dt_head, …) are the correct ones.
                module_stem = filename[:-3]  # e.g. "dt", "dt_core"
                if module_stem == pdir:
                    continue
                filepath = os.path.join(paradigm_subdir, filename)
                module_prefix = f"lib.modules.{pdir}.{module_stem}"
                files_to_load.append((filepath, module_prefix))

        # Always include shared losses
        shared_losses = os.path.join(lib_dir, "losses.py")
        if os.path.exists(shared_losses):
            files_to_load.append((shared_losses, "lib.modules.losses"))

        # Core paradigm-specific operators
        paradigm_label = ", ".join(p.upper() for p in paradigm_dirs)
        if paradigm_label:
            operators.append(f"### Core Library — {paradigm_label} Paradigm")
        else:
            operators.append("### Core Library")
        operators.append("")

        op_idx = 1
        for filepath, module_prefix in files_to_load:
            classes = self._extract_classes_from_file(filepath)
            for info in classes:

                line = f"{op_idx}. **{module_prefix}.{info['class_name']}**"
                if info.get("init_args"):
                    line += f"\n   - init_args: {info['init_args']}"
                else:
                    line += "\n   - init_args: (none)"
                if info.get("forward_args"):
                    line += f"\n   - forward({info['forward_args']})"
                if info.get("docstring"):
                    line += f"\n   - {info['docstring']}"
                operators.append(line)
                op_idx += 1

        # Utility operators — canonical versions of commonly needed ops
        operators.append("")
        operators.append(
            "### Utility Operators (lib.modules.ops.*)\n"
            "**Use these instead of creating new operators for common ops!**"
        )
        operators.append("")

        # Dynamically scan lib/modules/ops.py for utility operators
        lib_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "lib", "modules",
        )
        ops_file = os.path.join(lib_dir, "ops.py")
        if os.path.exists(ops_file):
            ops_classes = self._extract_classes_from_file(ops_file)
            for info in ops_classes:
                line = f"- **lib.modules.ops.{info['class_name']}**"
                if info.get("init_args"):
                    line += f"\n    init_args: {info['init_args']}"
                else:
                    line += "\n    init_args: (none)"
                if info.get("forward_args"):
                    line += f"\n    forward({info['forward_args']})"
                if info.get("docstring"):
                    line += f"\n    {info['docstring']}"
                operators.append(line)
        else:
            operators.append(
                "- **lib.modules.ops.Add** — forward(a, b) → a + b\n"
                "- **lib.modules.ops.WeightedAdd** — "
                "forward(a, b) → learnable weighted sum\n"
                "- **lib.modules.ops.Concat** — "
                "forward(a, b) → cat([a,b], dim=-1)\n"
                "- **lib.modules.ops.Gate** — "
                "forward(input, condition) → input * sigmoid(proj(condition))"
                "\n    init_args: condition_dim, input_dim\n"
                "- **lib.modules.ops.Scale** — "
                "forward(input) → scale * input (learnable scalar)\n"
                "- **lib.modules.ops.MLP** — "
                "forward(input) → 2-layer MLP\n"
                "    init_args: in_dim, hidden_dim, out_dim, dropout, "
                "activation\n"
                "- **lib.modules.ops.StateExtractor** — "
                "forward(states) → states[..., start:end]\n"
                "    init_args: start_idx, end_idx\n"
                "- **lib.modules.ops.BudgetTimeGate** — "
                "forward(transformer_output, states) → gated output\n"
                "    init_args: embed_dim"
            )

        # Standard PyTorch modules that can be used directly
        operators.append("")
        operators.append("### Standard PyTorch Modules")
        operators.append("")
        operators.append(
            "- torch.nn.LayerNorm — init(normalized_shape), "
            "forward(input)\n"
            "- torch.nn.Linear — init(in_features, out_features), "
            "forward(input)\n"
            "- torch.nn.Dropout — init(p), forward(input)"
        )

        # Show generated_lib operators: prioritize those used by the
        # PARENT blueprint, then list remaining available operators so
        # the LLM knows what's already in the library.
        parent_generated_ops = set()
        if blueprint_yaml:
            try:
                bp = json.loads(blueprint_yaml)
                for node in bp.get("graph", {}).get("nodes", {}).values():
                    cp = node.get("class_path", "")
                    if cp.startswith("generated_lib."):
                        parent_generated_ops.add(cp)
            except Exception:
                pass

        if os.path.isdir(self.generated_lib_dir):
            # Collect all .py files in generated_lib (excluding __init__)
            all_gen_files = sorted(
                f for f in os.listdir(self.generated_lib_dir)
                if f.endswith(".py") and f != "__init__.py"
            )
            if all_gen_files:
                # Separate into parent-used vs other available
                parent_modules = set()
                for cp in parent_generated_ops:
                    parts = cp.split(".")
                    if len(parts) >= 3:
                        parent_modules.add(parts[1])

                parent_files = [
                    f for f in all_gen_files
                    if f.replace(".py", "") in parent_modules
                ]
                other_files = [
                    f for f in all_gen_files
                    if f.replace(".py", "") not in parent_modules
                ]

                def _append_operator_entries(
                    file_list: List[str], section_title: str
                ):
                    if not file_list:
                        return
                    operators.append("")
                    operators.append(section_title)
                    operators.append("")
                    for filename in file_list:
                        module_name = filename.replace(".py", "")
                        file_path = os.path.join(
                            self.generated_lib_dir, filename
                        )
                        classes = self._extract_classes_from_file(file_path)
                        for info in classes:
                            line = (
                                f"- **generated_lib.{module_name}"
                                f".{info['class_name']}**"
                            )
                            if info.get("init_args"):
                                line += (
                                    f"\n    init_args: {info['init_args']}"
                                )
                            else:
                                line += "\n    init_args: (none)"
                            if info.get("forward_args"):
                                line += (
                                    f"\n    forward({info['forward_args']})"
                                )
                            if info.get("docstring"):
                                line += f"\n    {info['docstring']}"
                            operators.append(line)

                _append_operator_entries(
                    parent_files,
                    "### Generated Operators (used by parent blueprint)",
                )
                _append_operator_entries(
                    other_files,
                    "### Other Available Generated Operators",
                )

        operators.append("")
        operators.append(
            "### Operator Classification\n\n"
            "**Category 1 — Ready-to-Use (NO code needed)**:\n"
            "All operators listed above can be used directly "
            "by referencing their `class_path` in the blueprint.\n\n"
            "**Category 2 — New Operators (MUST provide spec + code)**:\n"
            "If your design requires an operator NOT listed above:\n"
            "1. Declare it in the `\"new_operators\"` section of your JSON\n"
            "2. Provide its Python implementation in a `<CODE>` block\n"
            "3. Use class_path format: "
            '`"generated_lib.<snake_case_filename>.<ClassName>"`\n'
            "   Example: `generated_lib.residual_block.ResidualBlock`\n\n"
            "**Note**: The framework will auto-generate code for new operators "
            "based on the `new_operators` spec if you don't provide code."
        )

        return "\n".join(operators)

    @staticmethod
    def _extract_classes_from_file(
        filepath: str,
    ) -> List[Dict[str, str]]:
        """Extract class info including forward() from a Python file.

        Returns list of dicts with keys:
            class_name, init_args, forward_args, docstring, forward_body_hash
        """
        classes = []
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()

            # Parse with AST for reliable extraction
            import ast
            import hashlib
            tree = ast.parse(content)
            # Only iterate top-level class definitions (not nested/internal
            # classes like _Block, _CausalSelfAttention inside dt_core.py).
            # Also skip classes whose names start with '_' — these are
            # private implementation details not meant for blueprint use.
            for node in tree.body:
                if not isinstance(node, ast.ClassDef):
                    continue
                cls_name = node.name
                if cls_name.startswith("_"):
                    continue
                info: Dict[str, str] = {
                    "class_name": cls_name,
                    "init_args": "",
                    "forward_args": "",
                    "docstring": "",
                    "forward_body_hash": "",
                }

                # Extract docstring
                ds = ast.get_docstring(node)
                if ds:
                    # Keep first line only
                    info["docstring"] = ds.split("\n")[0].strip()

                for item in node.body:
                    if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    # Extract params (skip 'self')
                    params = []
                    for arg in item.args.args:
                        if arg.arg == "self":
                            continue
                        ann = ""
                        if arg.annotation:
                            ann = ast.unparse(arg.annotation)
                        params.append(
                            f"{arg.arg}: {ann}" if ann else arg.arg
                        )
                    param_str = ", ".join(params)

                    if item.name == "__init__":
                        # Never truncate init_args — LLM needs the
                        # full parameter list to correctly configure
                        # the operator in the blueprint.
                        info["init_args"] = param_str
                    elif item.name == "forward":
                        # Truncate forward args if very long (less
                        # critical since LLM only needs param names
                        # for wiring inputs).
                        if len(param_str) > 200:
                            param_str = param_str[:197] + "..."
                        info["forward_args"] = param_str
                        # Hash the forward body for dedup
                        body_src = ast.unparse(item)
                        info["forward_body_hash"] = hashlib.md5(
                            body_src.encode()
                        ).hexdigest()[:8]

                classes.append(info)
        except Exception:
            # Fallback to regex if AST fails (e.g. syntax errors).
            # Only match top-level class definitions (no leading whitespace)
            # and skip private classes starting with '_'.
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                for match in re.finditer(
                    r"^class\s+(\w+)\s*\(.*?\):", content, re.MULTILINE
                ):
                    cls_name = match.group(1)
                    if cls_name.startswith("_"):
                        continue
                    classes.append({
                        "class_name": cls_name,
                        "init_args": "",
                        "forward_args": "",
                        "docstring": "",
                        "forward_body_hash": "",
                    })
            except Exception:
                pass
        return classes

    # ------------------------------------------------------------------
    # Multi-Stage Evolution
    # ------------------------------------------------------------------

    def _get_current_stage(self) -> Tuple[str, Dict[str, Any]]:
        """Determine the current evolution stage based on progress.

        Uses a hybrid approach: progress-based criteria select the stage,
        with time-based ratio as a fallback/floor. The final stage is
        max(progress_stage, time_stage) so we never regress.

        Progress criteria:
        - explore: default initial stage
        - deepen: seed score beaten AND >= 3 successful generations
        - combine: stagnation detected OR multiple diverse high-quality parents
        - refine: near-best performance AND moderate stagnation

        Returns:
            Tuple of (stage_name, stage_config).
        """
        stage_order = list(self.evolution_stages.keys())
        if not stage_order:
            return "explore", _DEFAULT_EVOLUTION_STAGES["explore"]

        if self.num_generations == 0:
            return stage_order[0], self.evolution_stages[stage_order[0]]

        # Time-based stage (floor)
        ratio = self.generation / self.num_generations
        time_stage_idx = 0
        for idx, name in enumerate(stage_order):
            cfg = self.evolution_stages[name]
            lo, hi = cfg["ratio"]
            if lo <= ratio < hi:
                time_stage_idx = idx
                break
            time_stage_idx = idx  # last stage for ratio == 1.0

        # Progress-based stage
        seed_score = self.population[0]["metrics"].get("combined_score", 0)
        successful_gens = [
            p for p in self.population
            if p["generation"] > 0
            and p["metrics"].get("combined_score", 0) > 0
        ]
        n_successful = len(successful_gens)
        beaten_seed = False
        best_child_score = 0
        if successful_gens:
            best_child = (
                max(successful_gens, key=lambda p: p["metrics"].get("combined_score", 0))
                if self._higher_is_better
                else min(successful_gens, key=lambda p: p["metrics"].get("combined_score", float("inf")))
            )
            best_child_score = best_child["metrics"].get("combined_score", 0)
            if self._higher_is_better:
                beaten_seed = best_child_score > seed_score
            else:
                beaten_seed = best_child_score < seed_score

        # Minimum generation thresholds prevent premature stage jumps.
        # Progress criteria can advance the stage, but not earlier than
        # these floors (as a fraction of num_generations).
        n = max(self.num_generations, 1)
        min_gen_deepen = max(5, int(0.15 * n))
        min_gen_combine = max(10, int(0.40 * n))
        min_gen_refine = max(20, int(0.65 * n))

        progress_stage_idx = 0  # explore
        if "deepen" in self.evolution_stages:
            if (self.generation >= min_gen_deepen
                    and beaten_seed and n_successful >= 5):
                progress_stage_idx = max(
                    progress_stage_idx,
                    stage_order.index("deepen"),
                )
        if "combine" in self.evolution_stages:
            stagnation_threshold = 8
            n_diverse_parents = len([
                p for p in successful_gens
                if p["metrics"].get("combined_score", 0) > seed_score * (
                    0.95 if self._higher_is_better else 1.05
                )
            ]) if successful_gens else 0
            if (self.generation >= min_gen_combine
                    and (self._gens_since_improvement >= stagnation_threshold
                         or n_diverse_parents >= 5)):
                progress_stage_idx = max(
                    progress_stage_idx,
                    stage_order.index("combine"),
                )
        if "refine" in self.evolution_stages:
            if (self.generation >= min_gen_refine
                    and beaten_seed
                    and self._gens_since_improvement >= 5):
                best_so_far = self._best_score_so_far
                near_best = (
                    (best_so_far > 0 and best_child_score >= best_so_far * 0.95)
                    if self._higher_is_better
                    else (best_so_far > 0 and best_child_score <= best_so_far * 1.05)
                ) if successful_gens else False
                if near_best:
                    progress_stage_idx = max(
                        progress_stage_idx,
                        stage_order.index("refine"),
                    )

        final_idx = max(progress_stage_idx, time_stage_idx)
        final_idx = min(final_idx, len(stage_order) - 1)
        name = stage_order[final_idx]
        return name, self.evolution_stages[name]

    # Parent selection defaults (overridden by config in __init__)

    def _select_parent(self) -> Dict[str, Any]:
        """Select a parent via sigmoid-weighted sampling with novelty bonus.

        Uses the same algorithm as shinka V1 (``parents.py``):

        1. **Performance weight** ``s_i``: sigmoid of the score deviation
           from the population median, normalised by the median absolute
           deviation (MAD) and scaled by ``lambda``.  The logit is clamped
           to ``[-max_logit, max_logit]`` so the most extreme probability
           ratio is bounded (~148:1 at max_logit=5).

        2. **Novelty bonus** ``h_i = 1 / (1 + n_i)^exp``: penalises
           parents that have already been selected many times, encouraging
           exploration of under-explored blueprints.

        3. Final weight ``w_i = s_i * h_i``, then normalise to
           probabilities and sample.
        """
        valid = [
            p for p in self.population
            if p["metrics"].get("combined_score", 0) > 0
        ]
        if not valid:
            valid = self.population

        # ── Quality Gate ──
        # Filter out candidates whose score is far from the best.
        # For higher_is_better: exclude score < best × ratio
        # For lower_is_better: exclude score > best / ratio
        # Prevents low-quality individuals from wasting evolution budget.
        quality_gate = self.PARENT_SELECTION_QUALITY_GATE_RATIO
        if quality_gate > 0 and len(valid) > 1:
            scores = [
                p["metrics"].get("combined_score", self._worst_score())
                for p in valid
            ]
            best_score = self._best_of_scores(
                s for s in scores if s > 0
            ) if any(s > 0 for s in scores) else self._worst_score()

            if self._higher_is_better:
                gate_threshold = best_score * quality_gate
                gated = [
                    p for p in valid
                    if p["metrics"].get("combined_score", 0) >= gate_threshold
                ]
            else:
                gate_threshold = best_score / quality_gate if quality_gate > 0 else float("inf")
                gated = [
                    p for p in valid
                    if (0 < p["metrics"].get("combined_score", float("inf")) <= gate_threshold)
                ]
            if gated:
                if len(gated) < len(valid):
                    logger.info(
                        f"Quality gate ({quality_gate:.0%}): "
                        f"{len(valid)} → {len(gated)} candidates "
                        f"(threshold={gate_threshold:.2f})"
                    )
                valid = gated

        # Trivial case
        if len(valid) == 1:
            return valid[0]

        lambda_ = self.PARENT_SELECTION_LAMBDA
        base_novelty_exp = self.PARENT_SELECTION_NOVELTY_EXP
        max_logit = self.PARENT_SELECTION_MAX_LOGIT

        # ── Adaptive stagnation response ──
        # When the run stagnates, apply two complementary strategies:
        # 1. Boost novelty exponent to explore under-used parents
        # 2. Boost lambda to be more greedy toward top performers
        # 3. Optionally reset children counts to give top parents
        #    fresh chances (borrowed from ShinkaEvolve)
        threshold = self.PARENT_SELECTION_STAGNATION_THRESHOLD
        boost_step = self.PARENT_SELECTION_NOVELTY_BOOST_STEP
        max_novelty_exp = self.PARENT_SELECTION_MAX_NOVELTY_EXP
        is_stagnating = threshold > 0 and self._gens_since_improvement >= threshold
        if is_stagnating:
            boost_levels = self._gens_since_improvement // threshold
            novelty_exp = min(
                base_novelty_exp + boost_step * boost_levels,
                max_novelty_exp,
            )
            # Lambda boost: multiply lambda to sharpen selection.
            # Capped at 10× the base lambda to keep weights interpretable
            # (max_logit already prevents extreme sigmoid outputs).
            lambda_boost = self.PARENT_SELECTION_STAGNATION_LAMBDA_BOOST
            if lambda_boost > 1.0:
                max_lambda = self.PARENT_SELECTION_LAMBDA * 10.0
                lambda_ = min(
                    lambda_ * (lambda_boost ** boost_levels),
                    max_lambda,
                )
        else:
            novelty_exp = base_novelty_exp

        # Collect scores
        scores = np.array([
            p["metrics"].get("combined_score", 0.0) for p in valid
        ])

        # For lower-is-better (MAE), negate scores so that the sigmoid
        # fitness logic (higher normalised_diff → higher weight) still
        # correctly favours better (lower MAE) individuals.
        if not self._higher_is_better:
            scores = -scores

        # Baseline: median score
        alpha_0 = float(np.median(scores))

        # Scale-robust normalisation via MAD (median absolute deviation)
        deviations = np.abs(scores - alpha_0)
        scale_factor = max(float(np.median(deviations)), 1e-6)

        # Count how many times each individual has been selected as parent
        # (successful children only — those in self.population)
        children_counts = []
        for entry in valid:
            gen_id = entry["generation"]
            count = sum(
                1 for p in self.population
                if p.get("parent") == gen_id
            )
            children_counts.append(count)

        # ── Offspring Quality Feedback (adaptive sigmoid) ──
        # Compare each parent's average offspring score against the
        # population-wide median, using sigmoid normalisation.  This
        # avoids hardcoded thresholds: only parents whose offspring
        # perform *relatively* worse than peers get penalised.
        offspring_quality_penalties = [1.0] * len(valid)
        if self.PARENT_SELECTION_OFFSPRING_QUALITY_ENABLED:
            min_children = self.PARENT_SELECTION_OFFSPRING_QUALITY_MIN_CHILDREN
            oq_lambda = self.PARENT_SELECTION_OFFSPRING_QUALITY_LAMBDA

            # Step 1: compute average offspring score per parent
            # For lower-is-better, negate so that lower MAE → higher value
            _sign = -1.0 if not self._higher_is_better else 1.0
            avg_offspring_scores = []  # type: List[Optional[float]]
            for entry in valid:
                gen_id = entry["generation"]
                offspring_scores = [
                    _sign * p["metrics"].get("combined_score", 0)
                    for p in self.population
                    if p.get("parent") == gen_id
                ] + [
                    _sign * fg["metrics"].get("combined_score", 0)
                    for fg in self._failed_generations
                    if fg.get("parent") == gen_id
                ]
                if len(offspring_scores) >= min_children:
                    avg_offspring_scores.append(
                        sum(offspring_scores) / len(offspring_scores)
                    )
                else:
                    avg_offspring_scores.append(None)

            # Step 2: collect valid averages for median/MAD calculation
            valid_avgs = [a for a in avg_offspring_scores if a is not None]
            if len(valid_avgs) >= 2:
                # Enough data for relative comparison — use sigmoid
                median_avg = float(np.median(valid_avgs))
                mad = float(np.median([abs(a - median_avg) for a in valid_avgs]))
                if mad < 1e-8:
                    mad = 1.0  # degenerate case: all averages identical

                # Step 3: sigmoid penalty for each parent
                for i, avg in enumerate(avg_offspring_scores):
                    if avg is None:
                        offspring_quality_penalties[i] = 1.0
                    else:
                        normalised = (avg - median_avg) / mad
                        clamped = max(-max_logit, min(max_logit, oq_lambda * normalised))
                        offspring_quality_penalties[i] = 1.0 / (1.0 + np.exp(-clamped))
            elif len(valid_avgs) == 1:
                # Only one parent has enough offspring — compare its
                # average against the population median score as a
                # rough baseline.  This provides early-stage feedback
                # when a single parent is dominating selection.
                pop_scores = [
                    _sign * e["metrics"].get("combined_score", 0)
                    for e in valid
                ]
                pop_median = float(np.median(pop_scores))
                for i, avg in enumerate(avg_offspring_scores):
                    if avg is None:
                        offspring_quality_penalties[i] = 1.0
                    else:
                        if pop_median > 1e-8:
                            ratio = avg / pop_median
                            # Clamp to [0, 1] — no bonus for exceeding median
                            offspring_quality_penalties[i] = max(0.0, min(1.0, ratio))
                        else:
                            offspring_quality_penalties[i] = 1.0

        # ── Stagnation: reset children counts ──
        # When stagnating with reset enabled, treat all parents as if
        # they have zero children so the novelty penalty disappears and
        # high-scoring parents get fresh chances.
        if is_stagnating and self.PARENT_SELECTION_STAGNATION_RESET_CHILDREN:
            children_counts = [0] * len(children_counts)

        # ── Per-parent hard cap ──
        # Mark parents that exceeded the children cap as ineligible.
        # We only enforce the cap when there is at least one eligible
        # candidate left, to avoid blocking selection entirely on small
        # populations.
        max_children = self.PARENT_SELECTION_MAX_CHILDREN
        if max_children > 0:
            eligible_mask = [c < max_children for c in children_counts]
            if not any(eligible_mask):
                # All over the cap — fall back to allowing all (cap relaxed
                # for this draw only); log a warning so the operator knows.
                logger.warning(
                    "All %d candidate parents exceeded children cap=%d; "
                    "relaxing cap for this selection",
                    len(valid), max_children,
                )
                eligible_mask = [True] * len(valid)
        else:
            eligible_mask = [True] * len(valid)

        # Compute weights
        weights = np.empty(len(valid))
        for i, (entry, score, n_children) in enumerate(
            zip(valid, scores, children_counts)
        ):
            if not eligible_mask[i]:
                weights[i] = 0.0
                continue
            # Sigmoid-scaled performance
            normalised_diff = (score - alpha_0) / scale_factor
            raw_logit = lambda_ * normalised_diff
            clamped_logit = max(-max_logit, min(max_logit, raw_logit))
            performance_weight = 1.0 / (1.0 + np.exp(-clamped_logit))

            # Novelty bonus: penalise frequently-selected parents
            novelty_bonus = 1.0 / (1 + n_children) ** novelty_exp

            # Offspring quality: penalise parents with relatively poor offspring
            quality_penalty = offspring_quality_penalties[i]

            weights[i] = performance_weight * novelty_bonus * quality_penalty

        # Normalise to probabilities
        weight_sum = weights.sum()
        if weight_sum > 0:
            probabilities = weights / weight_sum
        else:
            probabilities = np.ones(len(valid)) / len(valid)

        idx = np.random.choice(len(valid), p=probabilities)
        selected = valid[idx]

        adaptive_msg = ""
        if is_stagnating:
            parts = []
            if novelty_exp != base_novelty_exp:
                parts.append(
                    f"novelty_exp={novelty_exp:.2f}"
                    f"(from {base_novelty_exp:.2f})"
                )
            if lambda_ != self.PARENT_SELECTION_LAMBDA:
                parts.append(
                    f"lambda={lambda_:.1f}"
                    f"(from {self.PARENT_SELECTION_LAMBDA:.1f})"
                )
            if self.PARENT_SELECTION_STAGNATION_RESET_CHILDREN:
                parts.append("children_reset")
            adaptive_msg = (
                f", stagn={self._gens_since_improvement}, "
                + ", ".join(parts)
            )

        quality_msg = ""
        if self.PARENT_SELECTION_OFFSPRING_QUALITY_ENABLED and offspring_quality_penalties[idx] < 1.0:
            quality_msg = f", offspring_quality={offspring_quality_penalties[idx]:.2f}"

        logger.info(
            f"Parent selection: Gen {selected['generation']} "
            f"(score={selected['metrics'].get('combined_score', 0):.4f}, "
            f"children={children_counts[idx]}, "
            f"prob={probabilities[idx]:.3f}{quality_msg}{adaptive_msg})"
        )
        return selected

    def _select_crossover_partner(
        self, primary_parent: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Select a crossover partner different from the primary parent.

        Strategy: score-weighted random selection from all valid
        candidates (excluding the primary parent).  Higher-scoring
        blueprints are more likely to be chosen, but any valid
        candidate has a chance.

        The previous implementation tried to bias toward "different
        directions" by classifying patch-file keywords, but the seed
        blueprint (gen_0) has no patch directory and was always
        misclassified as maximally "novel", causing it to dominate
        partner selection.  A simple score-weighted random draw avoids
        this bias while still preferring quality partners.
        """
        valid = [
            p for p in self.population
            if (p["metrics"].get("combined_score", 0) > 0
                and p["generation"] != primary_parent["generation"])
        ]
        if not valid:
            # Fallback: just pick seed
            return self.population[0]

        if len(valid) == 1:
            return valid[0]

        # Score-weighted random selection
        raw_scores = np.array([
            p["metrics"].get("combined_score", 0) for p in valid
        ])
        if self._higher_is_better:
            # Higher score → higher probability
            weights = raw_scores
        else:
            # Lower score (MAE) → higher probability: use reciprocal
            weights = 1.0 / np.maximum(raw_scores, 1e-8)
        probs = weights / weights.sum()
        idx = np.random.choice(len(valid), p=probs)
        partner = valid[idx]

        logger.info(
            f"Crossover partner: Gen {partner['generation']}, "
            f"score={partner['metrics'].get('combined_score', 0):.4f}"
        )
        return partner

    def _generate_cross_patch(
        self,
        parent_a_yaml: str,
        parent_a: Dict[str, Any],
        partner: Dict[str, Any],
    ) -> Tuple[Optional[str], Optional[str]]:
        """Generate a crossover blueprint by combining two parents via LLM.

        Present two blueprints to the LLM to combine their algorithmic ideas.

        Returns:
            Tuple of (patch_text, optional_new_operator_code).
        """
        if self.llm_client is None:
            return None, None

        # Load partner blueprint
        partner_bp_path = partner["blueprint_path"]
        try:
            with open(partner_bp_path, "r") as f:
                partner_yaml = f.read()
        except (IOError, OSError):
            logger.warning(f"Cannot read partner blueprint: {partner_bp_path}")
            return None, None

        sys_msg = self.task_sys_msg + self._apply_prompt_placeholders(BLUEPRINT_CROSS_SYS_FORMAT)

        user_msg = BLUEPRINT_CROSS_USER_MSG.format(
            parent_a_yaml=parent_a_yaml,
            parent_a_dataflow=self._build_dataflow_graph(parent_a_yaml),
            parent_a_score=parent_a["metrics"].get("combined_score", 0),
            parent_b_yaml=partner_yaml,
            parent_b_dataflow=self._build_dataflow_graph(partner_yaml),
            parent_b_score=partner["metrics"].get("combined_score", 0),
            available_operators=self._build_available_operators(parent_a_yaml),
        )

        # ── Multi-source Inspiration (borrowed from ShinkaEvolve) ──
        # Provide design summaries of additional top-K blueprints so
        # the LLM has more material to draw ideas from.
        num_inspirations = self.CROSS_NUM_INSPIRATIONS
        if num_inspirations > 0:
            exclude_gens = {
                parent_a["generation"], partner["generation"]
            }
            inspiration_candidates = sorted(
                [
                    p for p in self.population
                    if (p["metrics"].get("combined_score", 0) > 0
                        and p["generation"] not in exclude_gens)
                ],
                key=lambda p: p["metrics"].get("combined_score", 0),
                reverse=self._higher_is_better,
            )[:num_inspirations]

            if inspiration_candidates:
                inspiration_lines = [
                    "\n\n## Additional Inspiration Blueprints",
                    "The following high-scoring blueprints may contain "
                    "useful design ideas to incorporate into the "
                    "crossover. You don't need to use all of them — "
                    "pick the most relevant ideas.",
                ]
                for insp in inspiration_candidates:
                    insp_score = insp["metrics"].get("combined_score", 0)
                    insp_gen = insp["generation"]
                    # Extract design section for a compact summary
                    insp_bp_path = insp.get("blueprint_path", "")
                    insp_design = ""
                    if insp_bp_path and os.path.isfile(insp_bp_path):
                        try:
                            with open(insp_bp_path, "r",
                                      encoding="utf-8") as f:
                                insp_bp = json.load(f)
                            design = insp_bp.get("design", {})
                            core_insight = design.get("core_insight", "")
                            innovations = design.get(
                                "key_innovations", []
                            )
                            if core_insight or innovations:
                                insp_design = (
                                    f"  Core Insight: {core_insight}\n"
                                )
                                if innovations:
                                    insp_design += "  Key Innovations:\n"
                                    for innov in innovations:
                                        insp_design += f"    - {innov}\n"
                        except (json.JSONDecodeError, IOError):
                            pass

                    inspiration_lines.append(
                        f"\n### Gen {insp_gen} "
                        f"(score={insp_score:.2f})"
                    )
                    if insp_design:
                        inspiration_lines.append(insp_design)
                    else:
                        desc = insp.get("description", "No description")
                        inspiration_lines.append(f"  {desc}")

                user_msg += "\n".join(inspiration_lines)
                logger.info(
                    f"Cross inspiration: included {len(inspiration_candidates)} "
                    f"additional blueprints "
                    f"(gens={[c['generation'] for c in inspiration_candidates]})"
                )

        # Inject the exploration direction from the Exploration LLM
        exploration_direction = getattr(
            self, "_current_exploration_direction", None
        )
        if exploration_direction:
            user_msg += (
                f"\n\n## Exploration Direction\n"
                f"The following research direction has been selected for "
                f"this generation. When combining the two parents, try to "
                f"incorporate this direction:\n\n"
                f"**{exploration_direction}**"
            )

        # Redundancy analysis from the Exploration LLM is deliberately not
        # injected here: it pushed the Blueprint LLM to drop parent nodes,
        # which broke the incremental accumulation of improvements.

        try:
            response_text = self._query_llm(sys_msg, user_msg)
        except LLMOutputLimitError:
            raise
        except Exception as exc:
            from llm.query import LLMEmptyResponseError as _EmptyResp
            if isinstance(exc, _EmptyResp):
                logger.warning(
                    f"LLM cross query returned empty response "
                    f"(likely network issue): {exc}"
                )
                raise LLMEmptyResponseError(
                    f"LLM cross query returned empty response: {exc}"
                ) from exc
            logger.error(f"LLM cross query failed: {exc}")
            raise LLMNetworkError(
                f"LLM cross query failed: {exc}"
            ) from exc

        # Log interaction
        self._log_llm_interaction(
            generation=self.generation,
            user_msg=f"[CROSS]\n{user_msg}",
            response_text=response_text,
            system_msg=sys_msg,
        )

        # Crossover responses use the full blueprint format.
        name, description, patch_text, python_code = self._parse_llm_response(
            response_text, patch_type="full"
        )

        # Store description for downstream use (record_outcome, etc.)
        self._last_llm_description = description or ""

        # Save summary.txt with the crossover's core idea
        self._save_generation_summary(self.generation, name, description)

        return patch_text, python_code

    def _format_performance_history(self) -> str:
        """Format population history for LLM context."""
        lines = ["Generation | Score | Notes"]
        lines.append("-" * 50)
        for entry in sorted(self.population, key=lambda x: x["generation"]):
            score = entry["metrics"].get("combined_score", 0)
            error = entry["metrics"].get("error", "")
            note = f"ERROR: {error}" if error else "OK"
            lines.append(f"Gen {entry['generation']:>3d} | {score:>10.4f} | {note}")
        return "\n".join(lines)


    def _generate_patch(
        self,
        parent_yaml: str,
        performance_history: str,
        patch_type: str,
        previous_errors: str = "None",
    ) -> Tuple[Optional[str], Optional[str]]:
        """Generate a blueprint patch via LLM.

        Args:
            parent_yaml: Current blueprint YAML text.
            performance_history: Formatted performance history string.
            patch_type: "diff" for SEARCH/REPLACE or "full" for complete rewrite.
            previous_errors: Formatted recent error messages for context.

        Returns:
            Tuple of (patch_text, optional_new_operator_python_code).
        """
        if self.llm_client is None:
            logger.warning("No LLM client configured, skipping patch generation")
            return None, None


        # Build system message with format instructions based on patch_type
        sys_msg = self.task_sys_msg
        if patch_type == "diff":
            sys_msg += self._apply_prompt_placeholders(BLUEPRINT_DIFF_SYS_FORMAT)
        else:
            sys_msg += self._apply_prompt_placeholders(BLUEPRINT_FULL_SYS_FORMAT)

        # Best blueprint analysis — placed right after Current Blueprint
        # in the template so the LLM sees the most important context first.
        best_analysis = self._build_best_blueprint_analysis() or ""

        user_msg = BLUEPRINT_EVOLUTION_USER_MSG.format(
            blueprint_yaml=parent_yaml,
            dataflow_graph=self._build_dataflow_graph(parent_yaml),
            best_blueprint_analysis=best_analysis,
            available_operators=self._build_available_operators(parent_yaml),
            previous_errors=previous_errors,
        )

        # Append graph node data schema if available
        schema_section = self._format_node_schema()
        if schema_section:
            user_msg += f"\n\n{schema_section}"

        # Append exploration direction from the Exploration LLM
        # The Exploration LLM has already run and selected ONE specific
        # direction for this generation.  Inject it directly so the
        # Blueprint LLM knows exactly what to implement.
        exploration_direction = getattr(
            self, "_current_exploration_direction", None
        )
        if exploration_direction:
            user_msg += (
                f"\n\n## Exploration Direction\n"
                f"The following research direction has been selected for "
                f"this generation by the exploration strategist. You "
                f"should implement this direction as a concrete blueprint "
                f"change:\n\n"
                f"**{exploration_direction}**\n\n"
                f"Implement this idea as specific graph node changes and "
                f"new operator code. Focus on a correct, working "
                f"implementation."
            )
        else:
            # Fallback: use the exploration log summary if no specific
            # direction was generated (e.g., first generation or failure)
            exploration_section = self._exploration_log.summarize_for_prompt()
            if exploration_section:
                user_msg += f"\n\n{exploration_section}"

        # Redundancy analysis from the Exploration LLM is deliberately not
        # injected here: it pushed the Blueprint LLM to drop parent nodes,
        # which broke the incremental accumulation of improvements.

        try:
            response_text = self._query_llm(sys_msg, user_msg)
        except LLMOutputLimitError:
            raise
        except Exception as exc:
            from llm.query import LLMEmptyResponseError as _EmptyResp
            if isinstance(exc, _EmptyResp):
                logger.warning(
                    f"LLM query returned empty response "
                    f"(likely network issue): {exc}"
                )
                raise LLMEmptyResponseError(
                    f"LLM query returned empty response: {exc}"
                ) from exc
            logger.error(f"LLM query failed: {exc}")
            raise LLMNetworkError(
                f"LLM query failed: {exc}"
            ) from exc

        # Log LLM interaction to file for debugging
        self._log_llm_interaction(
            generation=self.generation,
            user_msg=user_msg,
            response_text=response_text,
            system_msg=sys_msg,
            label=f"evolve_{patch_type}",
        )

        # Parse structured response
        name, description, patch_text, python_code = self._parse_llm_response(
            response_text, patch_type
        )

        if name:
            logger.info(f"Gen {self.generation}: Proposal name: {name}")
        if description:
            logger.info(
                f"Gen {self.generation}: Description: {description[:200]}..."
                if len(description) > 200 else
                f"Gen {self.generation}: Description: {description}"
            )

        # Store description for downstream use (record_outcome, etc.)
        self._last_llm_description = description or ""

        # Save summary.txt with the proposal's core idea and algorithm
        self._save_generation_summary(self.generation, name, description)

        # NOTE: Exploration direction generation is now decoupled from
        # the Blueprint LLM.  New directions are generated independently
        # after evaluation completes (see post-evaluation hooks).

        if patch_text is None:
            # Build diagnostic info for better error reporting
            detected_tags = []
            for tag in ["BLUEPRINT", "CODE", "DIFF", "NAME", "DESCRIPTION"]:
                if f"<{tag}>" in response_text:
                    detected_tags.append(f"<{tag}>")
            logger.warning(
                f"No patch content found in LLM response "
                f"(patch_type={patch_type}, "
                f"response_length={len(response_text)} chars, "
                f"detected_tags={detected_tags}). "
                f"Check {self.generations_dir}/gen_{self.generation}/"
                f"llm_interaction.log for details."
            )

        return patch_text, python_code


    def _query_llm(self, sys_msg: str, user_msg: str) -> str:
        """Send a prompt to the LLM client, handling interface variations.

        Tries (msg=, system_msg=) first, then (system_message=, user_message=)
        as a fallback. Returns the response as a plain string.

        Raises:
            Exception: If both call signatures fail.
        """
        if hasattr(self.llm_client, 'query'):
            query_fn = self.llm_client.query
        else:
            query_fn = self.llm_client

        try:
            response = query_fn(msg=user_msg, system_msg=sys_msg)
        except TypeError:
            response = query_fn(
                system_message=sys_msg, user_message=user_msg
            )

        # Normalize response to string
        if hasattr(response, "content"):
            return response.content
        return str(response)

    def _log_llm_interaction(
        self,
        generation: int,
        user_msg: str,
        response_text: str,
        system_msg: str = "",
        label: str = "evolve",
    ):
        """Save each LLM call as a separate txt file under llm_logs/.

        File naming: ``gen_{generation}/llm_logs/{seq}_{label}.txt``
        where *seq* is a zero-padded auto-incrementing counter so files
        sort chronologically.
        """
        gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
        logs_dir = os.path.join(gen_dir, "llm_logs")
        os.makedirs(logs_dir, exist_ok=True)

        # Auto-increment sequence number based on existing files
        existing = [
            f for f in os.listdir(logs_dir) if f.endswith(".txt")
        ]
        seq = len(existing)

        filename = f"{seq:03d}_{label}.txt"
        log_path = os.path.join(logs_dir, filename)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"[{timestamp}] Generation {generation} — {label}\n")
            f.write("=" * 80 + "\n\n")
            if system_msg:
                f.write("SYSTEM MESSAGE:\n")
                f.write("-" * 80 + "\n")
                f.write(system_msg + "\n\n")
            f.write("USER MESSAGE:\n")
            f.write("-" * 80 + "\n")
            f.write(user_msg + "\n\n")
            f.write("LLM RESPONSE:\n")
            f.write("-" * 80 + "\n")
            f.write(response_text + "\n")

        logger.info(
            f"Gen {generation}: LLM interaction saved to {log_path} "
            f"({len(response_text)} chars)"
        )

    @staticmethod
    def _extract_between(
        content: str, start: str, end: str
    ) -> Optional[str]:
        """Extract text between start and end tags.

        Handles the common LLM failure mode where the closing tag is missing.
        In that case, falls back to using the next XML-style opening tag
        (e.g. ``<BLUEPRINT>``) as the boundary, so that an unclosed
        ``<DESCRIPTION>`` does not swallow the rest of the response.

        Args:
            content: The input string containing the tags.
            start: The start tag (e.g., "<DIFF>").
            end: The end tag (e.g., "</DIFF>").

        Returns:
            The extracted text stripped of whitespace, or None if not found.
        """
        # Primary: exact start/end match
        pattern = f"{re.escape(start)}\\s*(.*?)\\s*{re.escape(end)}"
        match = re.search(pattern, content, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Fallback: closing tag is missing — use the next XML-style
        # opening tag as the boundary (e.g. <BLUEPRINT>, <CODE>, <DIFF>).
        start_idx = content.find(start)
        if start_idx == -1:
            return None
        after_start = start_idx + len(start)
        # Find the next <TAG> that is NOT the same start tag
        next_tag = re.search(
            r"<(?!/)([A-Z_]+)>",
            content[after_start:],
        )
        if next_tag:
            boundary = after_start + next_tag.start()
            extracted = content[after_start:boundary].strip()
            if extracted:
                logger.debug(
                    "Fallback extraction for %s: closing tag %s not found, "
                    "used next tag <%s> as boundary",
                    start, end, next_tag.group(1),
                )
                return extracted

        # Last resort: take everything after the start tag
        extracted = content[after_start:].strip()
        return extracted if extracted else None

    def _parse_llm_response(
        self, response_text: str, patch_type: str = "diff"
    ) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
        """Parse a structured LLM response using XML-style tags.

        For diff mode: extracts <NAME>, <DESCRIPTION>, <DIFF> (SEARCH/REPLACE blocks).
        For full mode: extracts <NAME>, <DESCRIPTION>, <CODE> (complete YAML).

        Args:
            response_text: Raw LLM response text.
            patch_type: "diff" or "full".

        Returns:
            Tuple of (name, description, patch_text, python_code).
        """
        # Extract structured fields
        name = self._extract_between(response_text, "<NAME>", "</NAME>")
        description = self._extract_between(
            response_text, "<DESCRIPTION>", "</DESCRIPTION>"
        )

        patch_text = None
        python_code = None

        if patch_type == "diff":
            # Extract SEARCH/REPLACE blocks from <DIFF> tag
            patch_text = self._extract_diff_patch(response_text)
        else:
            # Extract complete blueprint from <CODE> tag, or structured JSON
            # from <BLUEPRINT> tag (used by the JSON assembly path).
            patch_text = self._extract_full_patch(response_text)

        # Extract optional Python code for new operators (separate from YAML)
        python_code = self._extract_operator_code(response_text, patch_type)

        return name, description, patch_text, python_code

    def _extract_diff_patch(self, text: str) -> Optional[str]:
        """Extract SEARCH/REPLACE blocks from LLM response.

        Extraction priority:
        1. All <DIFF> ... </DIFF> tag contents (merged)
        2. Raw SEARCH/REPLACE blocks in the response text
        """
        # Layer 1: All <DIFF> tags — LLMs sometimes split multiple
        # SEARCH/REPLACE blocks across separate <DIFF> tags.
        diff_pattern = re.compile(
            r"<DIFF>\s*(.*?)\s*</DIFF>", re.DOTALL | re.IGNORECASE
        )
        diff_matches = diff_pattern.findall(text)
        if diff_matches:
            merged = "\n".join(
                block.strip() for block in diff_matches
                if "<<<<<<< SEARCH" in block
            )
            if merged:
                logger.info(
                    "Extracted SEARCH/REPLACE blocks from %d <DIFF> tag(s)",
                    len(diff_matches),
                )
                return merged

        # Layer 2: Raw SEARCH/REPLACE blocks anywhere in the response
        if "<<<<<<< SEARCH" in text:
            logger.info("Extracted SEARCH/REPLACE blocks from raw response")
            # Return the full response — apply_diff_patch will parse
            # the SEARCH/REPLACE blocks from it
            return text

        # Layer 3: Fallback — try to find yaml code fences that might
        # contain the intended changes (LLM didn't follow format)
        for lang_tag in ["yaml", "yml", "YAML"]:
            pattern = re.compile(
                rf"```{lang_tag}\s*\n(.*?)```", re.DOTALL
            )
            match = pattern.search(text)
            if match:
                logger.warning(
                    "LLM returned code fence instead of SEARCH/REPLACE. "
                    "Treating as full rewrite fallback."
                )
                return match.group(1).strip()

        return None

    def _extract_full_patch(self, text: str) -> Optional[str]:
        """Extract complete YAML blueprint from LLM response.

        Extraction priority:
        1. <BLUEPRINT> JSON tag — structured assembly path (highest priority)
        2. <CODE>```yaml ... ```</CODE> — structured tag with YAML code fence
        3. <CODE> raw YAML — structured tag with raw YAML content
        4. ```yaml ... ``` — bare YAML code fence
        """
        # Layer 1: <BLUEPRINT> tag with JSON (structured assembly path).
        # When the LLM returns both <BLUEPRINT> (JSON spec) and <CODE>
        # (Python operator code), the <CODE> block contains Python — not
        # YAML.  Checking <BLUEPRINT> first avoids false positives from
        # generic code-fence regexes matching between Python blocks.
        blueprint_block = self._extract_between(
            text, "<BLUEPRINT>", "</BLUEPRINT>"
        )
        if blueprint_block:
            json_fence = re.search(
                r"```json\s*\n(.*?)```", blueprint_block, re.DOTALL
            )
            if json_fence or blueprint_block.strip().startswith("{"):
                logger.info(
                    "Detected <BLUEPRINT> JSON tag — returning full "
                    "response for structured assembly"
                )
                return text

        # Layer 2: <CODE> tag with YAML code fence inside
        code_block = self._extract_between(text, "<CODE>", "</CODE>")
        if code_block:
            for lang_tag in ["yaml", "yml", "YAML"]:
                pattern = re.compile(
                    rf"```{lang_tag}\s*\n(.*?)```", re.DOTALL
                )
                match = pattern.search(code_block)
                if match:
                    logger.info(
                        "Extracted YAML from <CODE> tag with code fence"
                    )
                    return match.group(1).strip()
            # Raw YAML in CODE block (no code fence)
            if "meta:" in code_block or "constants:" in code_block:
                logger.info("Extracted raw YAML from <CODE> tag")
                return code_block

        # Layer 3: Bare yaml code fences anywhere in the response
        for lang_tag in ["yaml", "yml", "YAML"]:
            pattern = re.compile(
                rf"```{lang_tag}\s*\n(.*?)```", re.DOTALL
            )
            match = pattern.search(text)
            if match:
                content = match.group(1).strip()
                if "meta:" in content or "constants:" in content:
                    logger.info("Extracted YAML from bare code fence")
                    return content

        return None

    def _extract_operator_code(
        self, text: str, patch_type: str
    ) -> Optional[str]:
        """Extract optional Python operator code from LLM response.

        For diff mode: look for <CODE>```python...```</CODE> or bare python fences.
        For full mode: look for a second code block with Python content.
        """
        # Extract <CODE> block first — it may contain multiple python
        # code fences (one per operator class).
        code_block = self._extract_between(text, "<CODE>", "</CODE>")

        if patch_type == "diff":
            # In diff mode, <CODE> tag is for Python operator code
            if code_block:
                all_code = self._extract_all_python_fences(code_block)
                if all_code:
                    return all_code
                if re.search(
                    r"^\s*(def |class |import |from )",
                    code_block,
                    re.MULTILINE,
                ):
                    return code_block
        else:
            # In full mode, <CODE> tag also contains Python operator code
            # (the blueprint is in <BLUEPRINT>, not <CODE>).
            if code_block:
                all_code = self._extract_all_python_fences(code_block)
                if all_code:
                    return all_code
                # Fallback: if the CODE block looks like Python but has
                # no code fences
                if re.search(
                    r"^\s*(def |class |import |from )",
                    code_block,
                    re.MULTILINE,
                ):
                    return code_block

            # Last resort: look for bare python code fences in the full
            # response (outside any tag).  Only collect fences that are
            # NOT inside the <BLUEPRINT> block to avoid false positives.
            blueprint_block = self._extract_between(
                text, "<BLUEPRINT>", "</BLUEPRINT>"
            )
            search_text = text
            if blueprint_block:
                search_text = text.replace(blueprint_block, "")
            all_code = self._extract_all_python_fences(search_text)
            if all_code:
                return all_code

        return None

    @staticmethod
    def _extract_all_python_fences(text: str) -> Optional[str]:
        """Extract ALL ```python ... ``` code fences and merge them.

        LLMs often return multiple python code blocks (one per operator
        class).  This method collects all of them and joins with newlines.

        Returns:
            Merged Python code string, or None if no fences found.
        """
        pattern = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
        matches = pattern.findall(text)
        if not matches:
            return None
        merged = "\n\n".join(m.strip() for m in matches if m.strip())
        if merged:
            if len(matches) > 1:
                logger.info(
                    "Extracted and merged %d python code fences",
                    len(matches),
                )
            return merged
        return None

    def _save_generated_operator(
        self, code: str, generation: int, target_dir: Optional[str] = None
    ):
        """Save LLM-generated operator code to generated_lib/.

        The file is saved with a name derived from the class definition so
        that it can be referenced in blueprints as:
            generated_lib.<module_name>.<ClassName>

        Args:
            code: The Python source code to save.
            generation: Current generation number.
            target_dir: If provided, save to this directory instead of
                the global ``self.generated_lib_dir``.  Used for
                per-generation isolation.

        Features:
        - Validates Python syntax before saving (prevents corrupted files)
        - Supports operator modification: if the same class name exists,
          updates the existing file instead of creating a new one
        - Only creates _gen{N} suffixed files if the existing file has a
          DIFFERENT class name
        - Splits multi-file code by file-header comments before splitting
          by class, preventing cross-file code pollution
        - Splits multi-class code into separate files so each class can
          be independently resolved via its class_path

        Also ensures generated_lib/ has an __init__.py for importability.
        """
        save_dir = target_dir or self.generated_lib_dir
        os.makedirs(save_dir, exist_ok=True)

        # Ensure __init__.py exists for the generated_lib package
        init_path = os.path.join(save_dir, "__init__.py")
        if not os.path.exists(init_path):
            with open(init_path, "w") as f:
                f.write(
                    '"""Dynamically generated operators from LLM evolution."""\n'
                )

        # Step 1: Split by file-header comments first.
        # LLMs often output multiple files in a single <CODE> block,
        # separated by comments like "# generated_lib/concat3.py" or
        # "# File: generated_lib/pos_enc.py".  Splitting here preserves
        # file boundaries and prevents imports from one file leaking
        # into another.
        file_blocks = self._split_by_file_comment(code)
        if len(file_blocks) > 1:
            logger.info(
                f"Gen {generation}: Split code into {len(file_blocks)} "
                f"file blocks by file-header comments"
            )

        for block in file_blocks:
            self._save_operator_block(block, generation, save_dir)

    def _save_operator_block(
        self, code: str, generation: int, save_dir: str,
    ):
        """Save a single code block (one logical file) to generated_lib/.

        Validates syntax, splits multi-class blocks, and delegates to
        ``_save_single_operator`` for each class.
        """
        import ast as ast_module

        # Validate Python syntax before saving
        try:
            ast_module.parse(code)
        except SyntaxError as e:
            logger.warning(
                f"Gen {generation}: Generated operator code has syntax "
                f"error (line {e.lineno}): {e.msg}. Skipping save."
            )
            return

        # Check if code contains multiple top-level class definitions.
        # If so, split into separate files so each class can be
        # independently resolved via generated_lib.<module>.<Class>.
        class_segments = self._split_multi_class_code(code)
        if len(class_segments) > 1:
            logger.info(
                f"Gen {generation}: Splitting {len(class_segments)} "
                f"classes into separate operator files"
            )
            for segment_code, segment_class_name in class_segments:
                self._save_single_operator(
                    segment_code, segment_class_name, generation,
                    target_dir=save_dir,
                )
        else:
            # Single class (or no class found) — use original logic
            class_match = re.search(r"class\s+(\w+)", code)
            class_name = class_match.group(1) if class_match else "Unknown"
            self._save_single_operator(
                code, class_name, generation, target_dir=save_dir,
            )

    @staticmethod
    def _split_by_file_comment(code: str) -> list:
        """Split code into separate blocks by file-header comments.

        LLMs often produce multiple files in a single code string,
        separated by comments like::

            # generated_lib/concat3.py
            # File: generated_lib/pos_enc.py
            # generated_lib/pos_enc.py (unchanged)

        This method detects such boundaries and splits the code so each
        block is saved independently, preventing imports or stray code
        from one file leaking into another.

        Returns:
            List of code strings.  If no file-header comments are found,
            returns a single-element list with the original code.
        """
        # Pattern matches lines like:
        #   # generated_lib/some_module.py
        #   # File: generated_lib/some_module.py
        #   # generated_lib/some_module.py (unchanged – provided for completeness)
        file_header_pattern = re.compile(
            r"^#\s*(?:[Ff]ile:\s*)?(?:generated_lib/)?[\w/]+\.py\b",
        )

        lines = code.splitlines(keepends=True)
        split_indices = []
        for idx, line in enumerate(lines):
            if file_header_pattern.match(line.strip()):
                split_indices.append(idx)

        if len(split_indices) <= 1:
            return [code]

        blocks = []
        for i, start_idx in enumerate(split_indices):
            end_idx = split_indices[i + 1] if i + 1 < len(split_indices) else len(lines)
            block = "".join(lines[start_idx:end_idx]).strip()
            if block:
                blocks.append(block)

        # If there's content before the first file header (e.g. shared
        # imports), prepend it to the first block.
        if split_indices[0] > 0:
            preamble = "".join(lines[:split_indices[0]]).strip()
            if preamble:
                blocks[0] = preamble + "\n\n" + blocks[0]

        return blocks if blocks else [code]

    @staticmethod
    def _split_multi_class_code(
        code: str,
    ) -> list:
        """Split code with multiple top-level classes into segments.

        Each segment contains the imports/module-level code plus exactly
        one class definition.  Returns a list of (code, class_name) tuples.
        If there is only one (or zero) class, returns a single-element list
        with the original code.

        Cross-class import handling: when an LLM emits a public Module class
        together with a helper class (e.g. ``torch.autograd.Function``
        subclass) in the same code block, the public class's ``forward()``
        often calls the helper by bare name.  Naive splitting puts the
        helper in a separate file with no import, causing
        ``NameError: name '_XxxFunction' is not defined`` at runtime.
        To prevent this, after splitting we scan each segment for bare-name
        references to other classes defined in the same block and prepend
        explicit ``from generated_lib.<other_module> import <Other>``
        statements so the split files remain self-contained.
        """
        import ast as ast_module

        try:
            tree = ast_module.parse(code)
        except SyntaxError:
            return [(code, "Unknown")]

        # Find all top-level class definitions
        class_nodes = [
            node for node in ast_module.iter_child_nodes(tree)
            if isinstance(node, ast_module.ClassDef)
        ]

        if len(class_nodes) <= 1:
            class_name = class_nodes[0].name if class_nodes else "Unknown"
            return [(code, class_name)]

        lines = code.splitlines(keepends=True)

        # Collect module-level preamble (imports, constants, etc.)
        # — everything before the first class definition
        first_class_line = class_nodes[0].lineno - 1  # 0-indexed
        preamble_lines = lines[:first_class_line]
        preamble = "".join(preamble_lines)

        # Predict module names that ``_save_single_operator`` will choose
        # for each class so we can build correct cross-class imports.
        # The first class may inherit a shared ``# File:`` header from the
        # preamble; subsequent classes fall back to camel_to_snake to
        # avoid filename collisions (the existing save logic would suffix
        # them with ``_gen{N}`` which we cannot reliably predict here).
        # We also strip any shared ``# File:`` header from non-first
        # segments so they actually take the camel_to_snake path.
        header_module = BlueprintEvolutionRunner._extract_module_name_from_code(
            preamble
        )
        predicted_modules = {}
        seen_modules = set()
        for idx, cls_node in enumerate(class_nodes):
            if idx == 0 and header_module:
                module_name = header_module
            else:
                module_name = BlueprintEvolutionRunner._camel_to_snake(
                    cls_node.name
                )
            base = module_name
            suffix = 1
            while module_name in seen_modules:
                module_name = f"{base}_{suffix}"
                suffix += 1
            seen_modules.add(module_name)
            predicted_modules[cls_node.name] = module_name

        # Regex that strips a single leading "# File: ..." line from a
        # segment's preamble.  Used for non-first segments so they don't
        # inherit the shared header and collide with the first segment's
        # filename.
        file_header_re = re.compile(
            r"^[ \t]*#\s*[Ff]ile:[^\n]*\n", re.MULTILINE
        )

        segments = []
        for idx, cls_node in enumerate(class_nodes):
            start = cls_node.lineno - 1  # 0-indexed
            if idx + 1 < len(class_nodes):
                end = class_nodes[idx + 1].lineno - 1
            else:
                end = len(lines)
            class_code = "".join(lines[start:end])

            segment_preamble = preamble
            if idx > 0:
                # Strip the shared "# File:" header so this segment falls
                # through to camel_to_snake naming in _save_single_operator.
                segment_preamble = file_header_re.sub(
                    "", segment_preamble, count=1
                )

            # Build cross-class imports: detect bare-name references to
            # other classes from the same multi-class block.
            my_module = predicted_modules[cls_node.name]
            needed_imports = []
            for other_name, other_module in predicted_modules.items():
                if other_name == cls_node.name:
                    continue
                if other_module == my_module:
                    # Would self-import — skip to avoid circular reference.
                    continue
                # Already covered by an existing import in the preamble?
                if re.search(
                    r"\b" + re.escape(other_name) + r"\b", segment_preamble
                ):
                    continue
                # Does this class actually reference the other class?
                if re.search(
                    r"\b" + re.escape(other_name) + r"\b", class_code
                ):
                    needed_imports.append(
                        f"from generated_lib.{other_module} "
                        f"import {other_name}"
                    )

            cross_import_block = ""
            if needed_imports:
                cross_import_block = (
                    "# Auto-added by framework: cross-class imports for "
                    "multi-class split\n"
                    + "\n".join(needed_imports) + "\n\n"
                )

            full_code = segment_preamble + cross_import_block + class_code
            segments.append((full_code, cls_node.name))

        return segments

    @staticmethod
    def _extract_module_name_from_code(code: str) -> Optional[str]:
        """Extract module name from LLM's ``# File:`` comment if present.

        LLMs often include a comment like ``# File: generated_lib/film_adapter.py``
        at the top of generated code.  The module name in that comment matches
        the class_path the LLM wrote in the blueprint, so using it as the
        filename avoids mismatches between the saved file and the class_path.

        Returns:
            The module name (without ``.py``) if found, else None.
        """
        for line in code.splitlines()[:5]:
            match = re.match(
                r"#\s*[Ff]ile:\s*(?:generated_lib/)?([\w/]+)\.py", line
            )
            if match:
                # Convert path separators to underscores if nested
                return match.group(1).replace("/", "_")
        return None

    @staticmethod
    def _camel_to_snake(name: str) -> str:
        """Convert CamelCase to snake_case for operator file naming.

        Uses the same convention as the LLM's class_path module names:
        treat each transition from lowercase→uppercase (or digit→uppercase)
        as a word boundary, and treat a run of consecutive uppercase
        letters followed by a lowercase letter as an acronym + new word.

        Handles mixed-case acronyms like ``MoE``, ``FiLM`` by first
        collapsing them into all-uppercase form so they are treated as
        a single token rather than being split at each lower→upper
        boundary.

        However, to match LLM expectations, we also check if the LLM
        provided a ``# File:`` comment with an explicit module name and
        prefer that when available.

        Examples:
            WeightedMSELoss → weighted_mse_loss
            DTEncoder       → dt_encoder
            BudgetTimeGate  → budget_time_gate
            ValueHead       → value_head
            FiLMAdapter     → film_adapter  (not fi_lm_adapter)
            FiLMModulation  → film_modulation
            BudgetMoE       → budget_moe    (not budget_mo_e)
        """
        # Step 0: Collapse mixed-case acronyms (e.g. "MoE" → "MOE",
        # "FiLM" → "FILM") so they are not split by later rules.
        # Pattern: an uppercase letter followed by a single lowercase
        # letter followed by an uppercase letter (or end-of-string).
        # This catches acronyms like MoE, FiLM, LoRA, etc. where a
        # single lowercase letter is sandwiched between uppercase
        # letters.  We iteratively collapse these until stable.
        result = name
        prev = None
        while result != prev:
            prev = result
            result = re.sub(
                r"([A-Z])([a-z])([A-Z]|$)",
                lambda m: m.group(1) + m.group(2).upper() + m.group(3),
                result,
            )

        # Step 1: Insert '_' between consecutive uppercase and an
        # uppercase followed by lowercase (e.g. "MSELoss" → "MSE_Loss")
        result = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", result)
        # Step 2: Insert '_' between lowercase/digit and uppercase
        # (e.g. "Weighted_MSE_Loss" stays, "budgetTime" → "budget_Time")
        result = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", result)
        return result.lower()

    def _save_single_operator(
        self, code: str, class_name: str, generation: int,
        target_dir: Optional[str] = None,
    ):
        """Save a single operator class to generated_lib/.

        Refuses to write code that does not define the target ``class_name``
        (e.g. a fix-loop response that returned only imports or a partial
        fragment).  Overwriting an existing file with class-less code would
        erase the operator and trigger cascading failures in subsequent
        generations; instead we keep the original file and let the fix
        attempt count as a failure.
        """
        save_dir = target_dir or self.generated_lib_dir

        # Validate that the new code still defines the target class.
        # Without this guard, a malformed LLM reply (only imports, or a
        # single helper function) would silently overwrite the existing
        # operator file and break every downstream generation that depends
        # on it.  Skip the write and emit a clear warning instead.
        import ast as _ast_module
        try:
            new_tree = _ast_module.parse(code)
            new_class_names = {
                n.name for n in _ast_module.iter_child_nodes(new_tree)
                if isinstance(n, _ast_module.ClassDef)
            }
        except SyntaxError as e:
            logger.warning(
                f"Gen {generation}: Refusing to save operator '{class_name}': "
                f"new code has syntax error (line {e.lineno}): {e.msg}. "
                f"Any existing file is preserved."
            )
            return
        if class_name not in new_class_names:
            logger.warning(
                f"Gen {generation}: Refusing to save operator '{class_name}': "
                f"new code does not define class '{class_name}' "
                f"(found classes: {sorted(new_class_names) or 'none'}). "
                f"Any existing file is preserved."
            )
            return

        # Prefer the module name from the LLM's "# File:" comment if present,
        # so the saved filename matches the class_path the LLM wrote in the
        # blueprint (e.g. "# File: generated_lib/film_adapter.py" → "film_adapter").
        module_name = self._extract_module_name_from_code(code) or \
            self._camel_to_snake(class_name)

        filepath = os.path.join(
            save_dir, f"{module_name}.py"
        )

        if os.path.exists(filepath):
            existing_classes = self._extract_classes_from_file(filepath)
            existing_names = {
                c["class_name"] for c in existing_classes
            }
            if class_name in existing_names:
                logger.info(
                    f"Gen {generation}: Updating existing operator "
                    f"'{class_name}' in {filepath}"
                )
            else:
                filepath = os.path.join(
                    save_dir,
                    f"{module_name}_gen{generation}.py",
                )

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(code)

        saved_module = os.path.splitext(os.path.basename(filepath))[0]
        logger.info(
            f"Saved generated operator: {filepath} "
            f"(use as generated_lib.{saved_module}.{class_name})"
        )

        # Flush the cached module from sys.modules so that subsequent
        # GraphExecutor constructions (e.g. preflight, training) pick up
        # the updated file instead of a stale cached version.  Without
        # this, fix-loop iterations that modify operator internals
        # (e.g. renaming gate_proj → gate_linear) cause state_dict key
        # mismatches between training (cached old class) and evaluation
        # (fresh load in worker process).
        full_module_name = f"generated_lib.{saved_module}"
        import sys as _sys
        if full_module_name in _sys.modules:
            del _sys.modules[full_module_name]
            logger.debug(
                f"Flushed cached module '{full_module_name}' from "
                f"sys.modules after file update"
            )

    # ------------------------------------------------------------------
    # Operator Auto-Completion: detect & generate missing operators
    # ------------------------------------------------------------------

    def _find_missing_operators(
        self, blueprint_text: str
    ) -> List[Dict[str, Any]]:
        """Extract all class_paths from blueprint and find unresolvable ones.

        Parses the blueprint JSON, collects every ``class_path`` from
        ``graph`` nodes, then attempts to resolve each one.
        Returns a list of dicts describing operators that
        cannot be loaded, along with their blueprint context (init_args,
        inputs) so the LLM can generate correct implementations.

        Returns:
            List of dicts, each with keys:
            - class_path: the unresolvable dotted path
            - node_name: the blueprint node that references it
            - init_args: dict of constructor arguments from the blueprint
            - inputs: dict of input wiring from the blueprint
            - output_comment: any inline comment hinting at output shape
        """
        from executor.graph_executor import _resolve_class

        try:
            parsed = json.loads(blueprint_text)
        except Exception:
            return []

        if not isinstance(parsed, dict):
            return []

        missing = []
        extra_lib_dirs = self._get_extra_lib_dirs()

        # Scan graph.nodes (not graph itself, which also contains "train")
        graph = parsed.get("graph") or {}
        nodes = graph.get("nodes") or {}
        for node_name, node_cfg in nodes.items():
            if not isinstance(node_cfg, dict):
                continue
            class_path = node_cfg.get("class_path")
            if not class_path:
                continue
            try:
                _resolve_class(class_path, extra_lib_dirs)
            except (ImportError, Exception):
                missing.append({
                    "class_path": class_path,
                    "node_name": node_name,
                    "init_args": node_cfg.get("init_args", {}),
                    "inputs": node_cfg.get("inputs", {}),
                })

        return missing

    def _generate_missing_operator_code(
        self,
        missing_info: Dict[str, Any],
        blueprint_yaml: str,
        generation: int,
        operator_spec: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Call LLM to generate code for a single missing operator.

        Args:
            missing_info: Dict with class_path, node_name, init_args, inputs.
            blueprint_yaml: The full blueprint YAML for context.
            generation: Current generation number.
            operator_spec: Optional spec from LLM's ``new_operators`` JSON,
                containing description, forward_inputs, forward_output,
                and computation_logic.

        Returns:
            True if operator was successfully generated and saved.
        """
        if self.llm_client is None:
            return False

        class_path = missing_info["class_path"]
        path_parts = class_path.split(".")
        if (len(path_parts) != 3 or path_parts[0] != "generated_lib"
                or not all(part.isidentifier() for part in path_parts[1:])):
            logger.warning(
                "Cannot auto-generate '%s' outside generated_lib.<module>.<class>; "
                "the blueprint must use an available operator or a generated_lib path.",
                class_path,
            )
            return False
        node_name = missing_info["node_name"]
        init_args = missing_info.get("init_args", {})
        inputs = missing_info.get("inputs", {})
        spec = operator_spec or {}

        # Derive expected class name from class_path
        class_name = class_path.rsplit(".", 1)[-1] if "." in class_path else class_path

        # Build input shape context from node_schema if available
        input_shapes = {}
        if self._latest_node_schema:
            for input_key, source_node in inputs.items():
                if isinstance(source_node, str) and source_node in self._latest_node_schema:
                    input_shapes[input_key] = self._latest_node_schema[source_node]

        sys_msg = (
            "You are an expert PyTorch engineer. Your task is to implement "
            "a single nn.Module operator that will be used in a Decision "
            "Transformer computation graph for autobidding.\n\n"
            "Respond with ONLY the Python code (no markdown fences, no "
            "explanation). The code must:\n"
            "1. Import torch and torch.nn\n"
            "2. Define a single class that extends nn.Module\n"
            "3. Have __init__ accepting the specified init_args\n"
            "4. Have forward() accepting the specified input tensors\n"
            "5. Return a single tensor with appropriate dimensions\n"
        )

        user_msg = (
            f"## Missing Operator: `{class_path}`\n\n"
            f"**Used in node**: `{node_name}`\n\n"
        )

        # Include LLM-provided spec if available (from new_operators JSON)
        if spec:
            if spec.get("description"):
                user_msg += f"**Description**: {spec['description']}\n\n"
            if spec.get("forward_inputs"):
                user_msg += (
                    f"**Forward input shapes** (from design spec):\n"
                    f"```json\n{json.dumps(spec['forward_inputs'], indent=2)}\n```\n\n"
                )
            if spec.get("forward_output"):
                user_msg += (
                    f"**Expected output**: {spec['forward_output']}\n\n"
                )
            if spec.get("computation_logic"):
                user_msg += (
                    f"**Internal computation logic**: "
                    f"{spec['computation_logic']}\n\n"
                )
            if spec.get("init_args"):
                user_msg += (
                    f"**Constructor args (from spec)**:\n"
                    f"```json\n{json.dumps(spec['init_args'], indent=2)}\n```\n\n"
                )

        user_msg += (
            f"**Constructor arguments (init_args from blueprint)**:\n"
            f"```json\n{json.dumps(init_args, indent=2, default=str)}\n```\n\n"
            f"**Forward inputs** (parameter_name → source_node):\n"
            f"```json\n{json.dumps(inputs, indent=2)}\n```\n\n"
        )

        if input_shapes:
            user_msg += (
                f"**Input tensor shapes** (from upstream nodes):\n"
                f"```json\n{json.dumps(input_shapes, indent=2)}\n```\n\n"
            )

        user_msg += (
            f"**Required class name**: `{class_name}`\n\n"
            f"Please implement this operator as a PyTorch nn.Module. "
            f"The forward() method parameter names MUST match the input "
            f"keys exactly: {list(inputs.keys())}.\n\n"
            f"## Full Blueprint Context\n"
            f"```json\n{blueprint_yaml}\n```\n"
        )

        try:
            response_text = self._query_llm(sys_msg, user_msg)
        except Exception as exc:
            logger.error(
                f"LLM query for missing operator '{class_path}' failed: {exc}"
            )
            return False

        # Log the interaction
        self._log_llm_interaction(
            generation=generation,
            user_msg=user_msg,
            response_text=response_text,
            system_msg=sys_msg,
            label=f"operator_{class_path.rsplit('.', 1)[-1]}",
        )

        # Extract Python code from response
        code = None
        # Try ```python ... ``` fence first
        pattern = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)
        match = pattern.search(response_text)
        if match:
            code = match.group(1).strip()
        elif re.search(
            r"^\s*(import |from |class )", response_text, re.MULTILINE
        ):
            # Raw Python code without fences
            code = response_text.strip()

        if not code:
            logger.warning(
                f"LLM did not produce valid Python code for '{class_path}'"
            )
            return False

        # Only accept complete code defining the requested class.
        # A save helper can reject malformed code; that must not be reported
        # as a successful recovery.
        import ast as _ast
        try:
            tree = _ast.parse(code)
        except SyntaxError as exc:
            logger.warning(
                "Generated code for '%s' is invalid: %s", class_path, exc,
            )
            return False
        if not any(isinstance(node, _ast.ClassDef) and node.name == class_name
                   for node in tree.body):
            logger.warning("Generated code does not define class '%s'", class_name)
            return False

        # The blueprint is authoritative about the destination. Inferring a
        # filename from the class (or trusting a conflicting LLM file header)
        # can save valid code under a path the blueprint cannot import.
        module_name = path_parts[1]
        code = f"# File: generated_lib/{module_name}.py\n" + code
        save_dir = self._current_gen_lib_dir or self.generated_lib_dir
        os.makedirs(save_dir, exist_ok=True)
        init_path = os.path.join(save_dir, "__init__.py")
        if not os.path.exists(init_path):
            with open(init_path, "w", encoding="utf-8") as source:
                source.write('"""Dynamically generated operators."""\n')
        self._save_single_operator(
            code, class_name, generation, target_dir=save_dir,
        )
        from executor.graph_executor import _resolve_class
        try:
            _resolve_class(class_path, self._get_extra_lib_dirs())
        except Exception as exc:
            logger.warning("Generated operator '%s' cannot be loaded: %s", class_path, exc)
            return False
        logger.info(
            f"Gen {generation}: Auto-generated missing operator "
            f"'{class_path}' successfully"
        )
        return True

    def _try_complete_missing_operators(
        self,
        blueprint_yaml: str,
        blueprint_path: str,
        generation: int,
        new_operators_spec: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """Detect missing operators, generate them, and re-run preflight.

        This is called when preflight fails with an import/resolution error.
        It scans the blueprint for unresolvable class_paths, asks the LLM
        to generate each missing operator, saves them to generated_lib/,
        and re-runs preflight.

        Args:
            blueprint_yaml: The blueprint JSON text.
            blueprint_path: Path to the saved blueprint file.
            generation: Current generation number.
            new_operators_spec: Optional dict from LLM's ``new_operators``
                output, mapping class_path to operator specs
                (description, forward_inputs, forward_output,
                computation_logic).

        Returns:
            Tuple of (preflight_ok, preflight_msg, node_schema).
        """
        from evaluation.evaluate import run_preflight_check

        ops_spec = new_operators_spec or {}
        missing = self._find_missing_operators(blueprint_yaml)
        if not missing:
            return False, "No missing operators detected", None

        logger.info(
            f"Gen {generation}: Found {len(missing)} missing operator(s): "
            f"{[m['class_path'] for m in missing]}"
        )

        generated_count = 0
        for missing_info in missing:
            # Look up the operator spec by class_path
            class_path = missing_info["class_path"]
            operator_spec = ops_spec.get(class_path)
            success = self._generate_missing_operator_code(
                missing_info, blueprint_yaml, generation,
                operator_spec=operator_spec,
            )
            if success:
                generated_count += 1

        if generated_count == 0:
            return False, "Failed to generate any missing operators", None

        logger.info(
            f"Gen {generation}: Generated {generated_count}/{len(missing)} "
            f"missing operators. Re-running preflight..."
        )

        # Re-run preflight with the newly generated operators
        preflight_ok, preflight_msg, node_schema = run_preflight_check(
            blueprint_path, self._get_extra_lib_dirs()
        )
        return preflight_ok, preflight_msg, node_schema

    # Keys that affect training behaviour (replay buffer scaling, RTG
    # normalisation) and must NOT be written into the blueprint file.
    # They are passed to train_from_blueprint via the env_constants dict.
    _TRAINING_ONLY_KEYS = frozenset({"scale", "target_return", "scale_action"})

    # Infrastructure constants that must ALWAYS match env_constants, even
    # if the LLM explicitly set them to a different value.  These define
    # the task identity and data dimensions — changing them breaks the
    # evaluation pipeline.
    _FORCED_ENV_KEYS = frozenset({
        "task_type", "max_seq_len", "batch_size",
        "state_dim", "act_dim",
        "d_out", "d_ctl", "d_ctx",
    })

    def _inject_env_constants(self, blueprint_path: str) -> None:
        """Inject env_constants into a blueprint's constants section.

        Environment constants (state_dim, act_dim, etc.) are defined in
        the evolve_config but may not be present in the seed blueprint.
        This ensures they are always available for graph nodes that
        reference them via ``!const``.

        For most keys: only fill in missing keys (existing values are
        NOT overwritten — the LLM may legitimately tune hyperparams).

        For _FORCED_ENV_KEYS (task_type, data dimensions, etc.): always
        overwrite to the env_constants value.  These define the task
        identity and data contract — allowing the LLM to change them
        breaks the evaluation pipeline.

        Training-behaviour keys (scale, target_return, scale_action) are
        intentionally skipped here; they are passed separately via the
        ``env_constants`` parameter of ``train_from_blueprint``.
        """
        if not self.env_constants:
            return
        with open(blueprint_path, "r", encoding="utf-8") as f:
            bp_dict = json.load(f)
        constants = bp_dict.setdefault("constants", {})
        updated = False
        for key, value in self.env_constants.items():
            if key in self._TRAINING_ONLY_KEYS:
                continue
            if key in self._FORCED_ENV_KEYS:
                # Infrastructure constants: always enforce env value
                if constants.get(key) != value:
                    constants[key] = value
                    updated = True
            elif key not in constants:
                constants[key] = value
                updated = True
        if updated:
            with open(blueprint_path, "w", encoding="utf-8") as f:
                json.dump(bp_dict, f, indent=2)

    def _evaluate_blueprint(
        self, blueprint_path: str, generation: int
    ) -> Dict[str, Any]:
        """Evaluate a blueprint through the full pipeline."""
        from evaluation.evaluate import run_full_pipeline

        # Save all generation data to a unified directory
        gen_dir = os.path.join(self.generations_dir, f"gen_{generation}")
        os.makedirs(gen_dir, exist_ok=True)

        results_dir = os.path.join(gen_dir, "eval")

        try:
            metrics = run_full_pipeline(
                blueprint_path=blueprint_path,
                results_dir=results_dir,
                extra_lib_dirs=self._get_extra_lib_dirs(),
                data_path=self.data_path,
                device=self.device,
                eval_config=self.eval_config,
                training_config=self.training_config,
                env_constants=self.env_constants,
            )
            return metrics
        except Exception as e:
            logger.error(f"Evaluation failed for gen {generation}: {e}")
            return {
                "combined_score": 0.0,
                "error": str(e),
                "per_budget_gmv": {},
            }

    def _print_summary(self):
        """Print evolution summary."""
        logger.info("\n" + "=" * 60)
        logger.info("EVOLUTION SUMMARY")
        logger.info("=" * 60)

        if self._higher_is_better:
            best = max(
                self.population,
                key=lambda p: p["metrics"].get("combined_score", 0),
            )
        else:
            best = min(
                self.population,
                key=lambda p: p["metrics"].get("combined_score", float("inf")),
            )

        for entry in sorted(self.population, key=lambda x: x["generation"]):
            score = entry["metrics"].get("combined_score", 0)
            is_best = " <-- BEST" if entry is best else ""
            logger.info(
                f"Gen {entry['generation']:>3d}: score={score:>10.4f}{is_best}"
            )

        logger.info(f"\nBest: Gen {best['generation']}, "
                    f"score={best['metrics'].get('combined_score', 0):.4f}")
        logger.info(f"Blueprint: {best['blueprint_path']}")

        # Save summary
        summary_path = os.path.join(self.workspace_dir, "evolution_summary.json")
        summary = {
            "best_generation": best["generation"],
            "best_score": best["metrics"].get("combined_score", 0),
            "best_blueprint": best["blueprint_path"],
            "total_generations": self.num_generations,
            "population": [
                {
                    "generation": p["generation"],
                    "score": p["metrics"].get("combined_score", 0),
                    "blueprint": p["blueprint_path"],
                }
                for p in self.population
            ],
        }
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    """CLI entry point for the evolution runner.

    Supports two modes:
    1. Direct CLI: ``python -m runner.evolve_runner --seed_blueprint ...``
    2. Config file: ``python -m runner.evolve_runner --config path/to/config.yaml``

    The config file (YAML) should contain keys matching BlueprintEvolutionRunner
    constructor arguments plus optional ``llm_models`` and ``llm_kwargs``.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Blueprint Evolution Runner (v2)")
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file (alternative to CLI args)",
    )
    parser.add_argument(
        "--seed_blueprint", type=str, default=None,
        help="Path to seed blueprint (JSON or YAML)",
    )
    parser.add_argument(
        "--workspace_dir", type=str, default=None,
        help="Workspace directory (default: auto-generated)",
    )
    parser.add_argument(
        "--num_generations", type=int, default=None,
        help="Number of evolution generations",
    )
    parser.add_argument(
        "--data_path", type=str, default=None,
        help="Training data CSV path",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="PyTorch device",
    )
    parser.add_argument(
        "--llm_models", type=str, nargs="+", default=None,
        help="LLM model names for evolution (e.g. gpt-4.1 gpt-4.1-mini)",
    )
    parser.add_argument(
        "--task_sys_msg_file", type=str, default=None,
        help="Path to task system message file (e.g. task.md)",
    )
    parser.add_argument(
        "--initial_overview_path", type=str, default=None,
        help="Path to initial overview.md for warm-start (cross-run prior knowledge)",
    )
    args = parser.parse_args()

    # Load config file if provided
    config = {}
    if args.config:
        with open(args.config, "r") as f:
            config = yaml.safe_load(f) or {}

    # Expand ${VAR} references in path-like config fields so dataset
    # locations can be supplied via the environment.
    for _key in ("data_path", "eval_data_path"):
        if isinstance(config.get(_key), str):
            config[_key] = os.path.expandvars(config[_key])
    eval_config = config.get("eval")
    if isinstance(eval_config, dict):
        for _key in ("work_dir", "shell_cmd"):
            if isinstance(eval_config.get(_key), str):
                eval_config[_key] = os.path.expandvars(eval_config[_key])
        if config.get("eval_data_path"):
            eval_config["data_path"] = config["eval_data_path"]

    # Apply the LLM endpoint settings from the config file.  Environment
    # variables (OPENAI_BASE_URL / OPENAI_API_KEY / ...) take precedence.
    from llm.query import configure_from_config as _configure_llm
    from llm.query import endpoint_is_configured as _llm_configured
    from llm.query import resolve_model_config
    try:
        llm_models, llm_config = resolve_model_config(
            args.llm_models, config.get("llm_models"), config.get("llm")
        )
    except ValueError as exc:
        parser.error(str(exc))
    _configure_llm(llm_config)

    # CLI args override config file values
    seed_blueprint = args.seed_blueprint or config.get("seed_blueprint")
    if not seed_blueprint:
        parser.error("--seed_blueprint is required (or set in config file)")

    workspace = args.workspace_dir or config.get("workspace_dir")
    if workspace is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        task_name = config.get("task_name", "blueprint_evolve")
        workspace = os.path.join("workspace", f"run_{timestamp}_{task_name}")

    num_generations = (
        args.num_generations if args.num_generations is not None
        else config.get("num_generations", 20)
    )
    data_path = args.data_path or config.get("data_path")
    device = args.device or config.get("device")
    llm_kwargs = config.get("llm_kwargs", {})

    # Every generation after the seed needs an LLM to propose a mutation.
    # Without an endpoint the run still trains and evaluates the seed for
    # minutes, then scores 0.0 on every later generation while retrying the
    # same doomed call, and still finishes with an "EVOLUTION SUMMARY" that
    # reads like a success.  Refuse to start instead.
    if num_generations >= 1 and not _llm_configured():
        parser.error(
            f"no LLM endpoint configured, but --num_generations "
            f"{num_generations} needs one for every generation after the "
            "seed. Export OPENAI_BASE_URL and OPENAI_API_KEY. Pass --num_generations 0 "
            "to train and evaluate the seed blueprint on its own."
        )

    if num_generations >= 1 and not llm_models:
        parser.error(
            "no LLM model configured. Export OPENAI_MODEL, set llm.model or "
            "llm_models in the config, or pass --llm_models MODEL_ID. "
            "Pass --num_generations 0 to run the seed without an LLM."
        )

    # Load task system message
    task_sys_msg = None
    task_msg_file = args.task_sys_msg_file or config.get("task_sys_msg_file")
    if task_msg_file and os.path.exists(task_msg_file):
        with open(task_msg_file, "r") as f:
            task_sys_msg = f.read().strip()
    elif config.get("task_sys_msg"):
        task_sys_msg = config["task_sys_msg"]

    initial_overview_path = (
        args.initial_overview_path or config.get("initial_overview_path")
    )

    runner = BlueprintEvolutionRunner(
        seed_blueprint_path=seed_blueprint,
        workspace_dir=workspace,
        num_generations=num_generations,
        llm_models=llm_models,
        llm_kwargs=llm_kwargs,
        task_sys_msg=task_sys_msg,
        data_path=data_path,
        device=device,
        initial_overview_path=initial_overview_path,
        eval_config=eval_config,
        training_config=config.get("training"),
        parent_selection_config=config.get("parent_selection"),
        evolution_stages_config=config.get("evolution_stages"),
        fix_loop_config=config.get("fix_loop"),
        exploration_log_config=config.get("exploration_log"),
        web_search_config=config.get("web_search"),
        meta_summary_config=config.get("meta_summary"),
        env_constants=config.get("env_constants"),
        prompts_config=config.get("prompts"),
        baselines_config=config.get("baselines"),
    )

    runner.run()

if __name__ == "__main__":
    main()
