#!/usr/bin/env python3
"""Lightweight real-time visualization for v2 blueprint evolution.

Reads evolution_summary.json and logs from a workspace directory and
renders a live-updating terminal dashboard plus optional HTML report.

Supports evolution direction extraction and visualization per generation:
- Parses blueprint JSON/YAML meta sections to extract algorithm_name, description
- Analyzes diffs (search_replace.txt / rewrite.txt) to classify mutation types
- Tracks architectural evolution lineage across generations

By default, automatically finds the latest run under workspace/
and starts in live monitoring mode.

Usage:
    # Default: auto-detect latest workspace, live mode
    python -m visualize
    # python -m visualize --wiki-graph

    # Specify workspace explicitly
    python -m visualize /path/to/run-directory

    # One-shot summary (no live refresh)
    python -m visualize --no-live

"""

import sys

import argparse
import json
import os
import re
import time
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# Score Direction Detection
# ============================================================================

def _detect_lower_is_better(workspace_dir: str) -> bool:
    """Detect whether this run uses lower-is-better scoring (e.g. MAE).

    Strategy: extract task name from run directory name, then read
    the corresponding evolve_config.yaml to check higher_is_better.
    Falls back to False (higher-is-better) if detection fails.
    """
    import yaml as _yaml

    # Try to infer task name from run directory name
    # e.g., run_20260101_120000_auctionnet_evolve → auctionnet
    run_name = os.path.basename(workspace_dir.rstrip("/"))
    # Pattern: run_YYYYMMDD_HHMMSS_<task>_evolve
    match = re.match(r"run_\d{8}_\d{6}_(.+?)_evolve$", run_name)
    if match:
        task_name = match.group(1)
        # Look for evolve_config.yaml in the task directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(
            script_dir, "task", task_name, "evolve_config.yaml"
        )
        if os.path.isfile(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config = _yaml.safe_load(f)
                eval_cfg = config.get("eval", {})
                higher_is_better = eval_cfg.get("higher_is_better", True)
                return not higher_is_better
            except Exception:
                pass

    return False


def _best_score_entry(population: list, lower_is_better: bool = False):
    """Return the best entry from a population list based on score direction."""
    valid = [p for p in population if p.get("score", 0) > 0]
    if not valid:
        return max(population, key=lambda p: p.get("score", 0))
    if lower_is_better:
        return min(valid, key=lambda p: p["score"])
    return max(valid, key=lambda p: p["score"])


def _best_score_value(scores, lower_is_better: bool = False):
    """Return the best score from a list of score values."""
    valid = [s for s in scores if s > 0]
    if not valid:
        return 0
    if lower_is_better:
        return min(valid)
    return max(valid)


def _is_new_best(score: float, current_best: float, lower_is_better: bool = False) -> bool:
    """Check if score improves on current_best."""
    if score <= 0:
        return False
    if lower_is_better:
        return score < current_best
    return score > current_best


# ============================================================================
# Data Loading
# ============================================================================

def load_summary(workspace_dir: str) -> Optional[Dict[str, Any]]:
    """Load evolution summary from workspace.

    Tries multiple data sources in order:
    1. evolution_summary.json (completed runs)
    2. evolution_run.log (runs in progress)
    3. generations/ directory scan with eval/metrics.json (filesystem fallback)
    """
    summary_path = os.path.join(workspace_dir, "evolution_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            return json.load(f)

    # Fallback: reconstruct summary from log file
    result = _reconstruct_summary_from_log(workspace_dir)
    if result is not None:
        return result

    # Fallback: reconstruct from generations directory (filesystem scan)
    return _reconstruct_summary_from_generations(workspace_dir)


def _reconstruct_summary_from_log(
    workspace_dir: str,
) -> Optional[Dict[str, Any]]:
    """Reconstruct a partial summary from evolution_run.log.

    This enables visualization while a run is still in progress.
    """
    import re

    log_path = os.path.join(workspace_dir, "logs", "evolution_run.log")
    if not os.path.exists(log_path):
        return None

    population = []
    total_generations = 0
    current_gen = -1

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            # Extract total generations from "Generation X/Y"
            gen_total_match = re.search(
                r"Generation \d+/(\d+)", line
            )
            if gen_total_match:
                total_generations = int(gen_total_match.group(1))

            # Extract generation from blueprint path
            bp_path_match = re.search(
                r"generations/gen_(\d+)/blueprint\.(?:json|yaml)", line
            )
            if bp_path_match:
                current_gen = int(bp_path_match.group(1))

            # Extract seed score: "Gen 0 (seed): combined_score = X"
            seed_match = re.search(
                r"Gen 0 \(seed\): combined_score = ([\d.]+)", line
            )
            if seed_match:
                gen0_dir = os.path.join(
                    workspace_dir, "generations", "gen_0"
                )
                bp_path = _find_blueprint_path(gen0_dir) or "seed"
                population.append({
                    "generation": 0,
                    "score": float(seed_match.group(1)),
                    "blueprint": bp_path,
                })

            # Extract generation scores: "Gen N: combined_score = X"
            score_match = re.search(
                r"Gen (\d+): combined_score = ([\d.]+)", line
            )
            if score_match:
                gen_num = int(score_match.group(1))
                score = float(score_match.group(2))
                if gen_num > 0:
                    gen_dir = os.path.join(
                        workspace_dir, "generations", f"gen_{gen_num}"
                    )
                    bp_path = _find_blueprint_path(gen_dir) or ""
                    population.append({
                        "generation": gen_num,
                        "score": score,
                        "blueprint": bp_path,
                    })

            # Fallback: Extract "Combined score: X" after blueprint path
            combined_match = re.search(
                r"Combined score: ([\d.]+)", line
            )
            if combined_match and current_gen >= 0:
                # Check if this generation is already recorded
                if not any(p["generation"] == current_gen for p in population):
                    gen_dir = os.path.join(
                        workspace_dir, "generations",
                        f"gen_{current_gen}"
                    )
                    bp_path = _find_blueprint_path(gen_dir) or ""
                    population.append({
                        "generation": current_gen,
                        "score": float(combined_match.group(1)),
                        "blueprint": bp_path,
                    })
    if not population:
        return None

    lower_is_better = _detect_lower_is_better(workspace_dir)
    best_entry = _best_score_entry(population, lower_is_better)

    return {
        "best_generation": best_entry["generation"],
        "best_score": best_entry["score"],
        "best_blueprint": best_entry["blueprint"],
        "total_generations": total_generations or len(population),
        "population": population,
        "lower_is_better": lower_is_better,
        "source": "reconstructed_from_log",
    }

def _reconstruct_summary_from_generations(workspace_dir: str) -> Optional[Dict[str, Any]]:
    """Recover available results when the summary and log are absent."""
    population = []
    for entry in extract_evolution_directions(workspace_dir):
        generation = entry["generation"]
        directory = os.path.join(workspace_dir, "generations", f"gen_{generation}")
        if not any(os.path.isfile(os.path.join(directory, name))
                   for name in ("gen_meta.json", os.path.join("eval", "metrics.json"))):
            continue
        population.append({
            "generation": generation,
            "score": entry["score"],
            "blueprint": _find_blueprint_path(directory) or "",
            "error": entry.get("error"),
        })
    if not population:
        return None
    lower_is_better = _detect_lower_is_better(workspace_dir)
    completed = [entry for entry in population if not entry.get("error")]
    best = _best_score_entry(completed or population, lower_is_better)
    return {
        "best_generation": best["generation"],
        "best_score": best["score"],
        "best_blueprint": best["blueprint"],
        "total_generations": max(entry["generation"] for entry in population),
        "population": population,
        "lower_is_better": lower_is_better,
        "source": "reconstructed_from_generations",
    }


def load_log_entries(workspace_dir: str) -> List[Dict[str, Any]]:
    """Parse evolution_run.log for structured entries."""
    log_path = os.path.join(workspace_dir, "logs", "evolution_run.log")
    if not os.path.exists(log_path):
        return []

    entries = []
    current_gen = None

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # Parse generation headers
            if "Generation " in line and "/" in line:
                import re
                gen_match = re.search(r"Generation (\d+)/(\d+)", line)
                if gen_match:
                    current_gen = int(gen_match.group(1))

            # Parse patch type
            if "Using patch_type=" in line and current_gen is not None:
                import re
                pt_match = re.search(r"patch_type=(\w+)", line)
                if pt_match:
                    entry = {
                        "generation": current_gen,
                        "patch_type": pt_match.group(1),
                    }
                    entries.append(entry)

            # Parse proposal name
            if "Proposal name:" in line and entries:
                import re
                name_match = re.search(r"Proposal name:\s*(.+)", line)
                if name_match:
                    entries[-1]["proposal_name"] = name_match.group(1).strip()

            # Parse errors
            if "ERROR" in line and entries:
                if "error" not in entries[-1]:
                    entries[-1]["error"] = line

            # Parse combined score
            if "combined_score" in line and entries:
                import re
                score_match = re.search(
                    r"combined_score\s*=\s*([\d.]+)", line
                )
                if score_match:
                    entries[-1]["score"] = float(score_match.group(1))

    return entries


# ============================================================================
# Evolution Direction Extraction
# ============================================================================

# Mutation direction categories — maps keyword patterns to human-readable labels
_DIRECTION_KEYWORDS = {
    "hyperparameter": [
        "embed_dim", "transformer_layers", "transformer_heads",
        "mlp_dim", "num_layers", "num_heads", "learning_rate", "lr:",
        "dropout", "attn_dropout", "resid_dropout", "weight_decay",
        "batch_size", "num_steps", "warmup_steps", "grad_clip",
        "context_length", "max_seq_len",
    ],
    "architecture": [
        "class_path", "nodes:", "new node", "remove node",
        "generated_lib.", "torch.nn.",
    ],
    "normalization": [
        "LayerNorm", "BatchNorm", "normaliz", "state_norm",
        "post_norm", "pre_norm",
    ],
    "attention": [
        "attention", "attn", "multi_head", "MultiHead", "self_attn",
        "cross_attn", "causal",
    ],
    "loss_function": [
        "loss_function", "smooth_l1", "mse", "huber", "cross_entropy",
        "loss:", "criterion",
    ],
    "gating": [
        "gating", "gate", "budget_gating", "StateBudgetGating",
        "sigmoid", "softmax",
    ],
    "temporal": [
        "temporal", "conv", "TemporalConv", "kernel_size", "causal_conv",
        "recurrent", "lstm", "gru",
    ],
    "regularization": [
        "Dropout", "weight_decay", "clip_norm", "label_smooth",
        "data_augment",
    ],
    "training": [
        "optimizer", "scheduler", "AdamW", "Adam", "SGD",
        "warmup", "cosine", "lr_scheduler",
    ],
    "data": [
        "weighting", "alpha:", "data:", "sampling", "RW",
    ],
}


def extract_evolution_directions(
    workspace_dir: str,
) -> List[Dict[str, Any]]:
    """Extract evolution direction info for each generation.

    Scans the generations directory and for each generation extracts:
    - algorithm_name and description from blueprint JSON/YAML meta section
    - patch_type (diff or full) from patch directory contents
    - mutation_directions: classified categories of changes
    - diff_summary: short textual summary of what changed
    - score: from eval/metrics.json if available

    Returns:
        List of dicts sorted by generation number.
    """
    generations_dir = os.path.join(workspace_dir, "generations")
    if not os.path.isdir(generations_dir):
        return []

    results = []
    gen_dirs = []
    for d in os.listdir(generations_dir):
        if d.startswith("gen_") and os.path.isdir(
            os.path.join(generations_dir, d)
        ):
            try:
                gen_num = int(d.split("_", 1)[1])
                gen_dirs.append((gen_num, d))
            except ValueError:
                continue

    gen_dirs.sort(key=lambda x: x[0])

    for gen_num, dir_name in gen_dirs:
        gen_path = os.path.join(generations_dir, dir_name)
        entry = _extract_single_generation(gen_path, gen_num)
        results.append(entry)

    return results


def _extract_single_generation(
    gen_path: str, gen_num: int
) -> Dict[str, Any]:
    """Extract evolution direction info from a single generation directory."""
    entry: Dict[str, Any] = {
        "generation": gen_num,
        "algorithm_name": None,
        "description": None,
        "parent": None,
        "partner": None,
        "version": None,
        "patch_type": None,
        "mutation_directions": [],
        "diff_summary": "",
        "score": 0.0,
        "per_budget_gmv": {},
    }

    # --- Load gen_meta.json (authoritative source for patch_type/partner/error) ---
    meta_path = os.path.join(gen_path, "gen_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r") as f:
                gen_meta = json.load(f)
            # Authoritative patch_type (correctly distinguishes cross vs full)
            if gen_meta.get("patch_type"):
                entry["patch_type"] = gen_meta["patch_type"]
            if gen_meta.get("parent") is not None:
                entry["parent"] = gen_meta["parent"]
            if gen_meta.get("partner") is not None:
                entry["partner"] = gen_meta["partner"]
            if gen_meta.get("combined_score"):
                entry["score"] = gen_meta["combined_score"]
            if gen_meta.get("per_budget_gmv"):
                entry["per_budget_gmv"] = gen_meta["per_budget_gmv"]
            # Load error reason recorded during evolution
            if gen_meta.get("error"):
                entry["error"] = gen_meta["error"]
        except (json.JSONDecodeError, IOError):
            pass

    # --- Parse blueprint meta section ---
    bp_path = _find_blueprint_path(gen_path)
    if bp_path:
        _parse_blueprint_meta(bp_path, entry)

    # --- Determine patch type and extract diff content ---
    patch_dir = os.path.join(gen_path, "patch")
    if os.path.isdir(patch_dir):
        saved_patch_type = entry["patch_type"]
        diff_text = _load_patch_content(patch_dir, entry)
        # Restore authoritative patch_type from gen_meta.json if it was
        # overwritten by _load_patch_content (e.g. cross → full)
        if saved_patch_type and saved_patch_type != entry["patch_type"]:
            entry["patch_type"] = saved_patch_type
        if diff_text:
            entry["mutation_directions"] = _classify_directions(diff_text)
            entry["diff_summary"] = _summarize_diff(diff_text, entry["patch_type"])

    # --- Load evaluation score (metrics.json overrides gen_meta) ---
    metrics_path = os.path.join(gen_path, "eval", "metrics.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
            entry["score"] = metrics.get("combined_score", 0.0)
            entry["per_budget_gmv"] = metrics.get("per_budget_gmv", {})
            if metrics.get("error"):
                entry["error"] = metrics["error"]
        except (json.JSONDecodeError, IOError):
            pass

    # --- Load error.log (standalone error file written per generation) ---
    error_log_path = os.path.join(gen_path, "error.log")
    if os.path.exists(error_log_path) and not entry.get("error"):
        try:
            with open(error_log_path, "r", encoding="utf-8") as f:
                content = f.read().strip()
            # Skip the header lines (timestamp + separator) and get the message
            lines = content.splitlines()
            message_lines = [
                line for line in lines
                if not line.startswith("[") and not line.startswith("=")
            ]
            if message_lines:
                entry["error"] = "\n".join(message_lines).strip()
        except IOError:
            pass

    return entry


def _find_blueprint_path(gen_path: str) -> Optional[str]:
    """Find the blueprint file in a generation directory.

    Checks for blueprint.json first, then blueprint.yaml for backward
    compatibility.
    """
    for filename in ("blueprint.json", "blueprint.yaml"):
        path = os.path.join(gen_path, filename)
        if os.path.exists(path):
            return path
    return None


def _load_blueprint_data(bp_path: str) -> Optional[Dict[str, Any]]:
    """Load and parse a blueprint file (JSON or YAML).

    Returns the parsed dict, or None on failure.
    """
    try:
        with open(bp_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Try JSON first
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # Fallback: try YAML-style regex extraction for legacy files
        data: Dict[str, Any] = {}
        name_match = re.search(
            r'"algorithm_name"\s*:\s*"([^"]+)"', content
        )
        if not name_match:
            name_match = re.search(
                r"algorithm_name:\s*(.+?)$", content, re.MULTILINE
            )
        if name_match:
            data.setdefault("meta", {})["algorithm_name"] = (
                name_match.group(1).strip().strip('"')
            )
        return data if data else None
    except IOError:
        return None


def _parse_blueprint_meta(bp_path: str, entry: Dict[str, Any]):
    """Parse the meta section from a blueprint file (JSON or YAML)."""
    data = _load_blueprint_data(bp_path)
    if data is None:
        return

    meta = data.get("meta", {})
    if meta.get("algorithm_name"):
        entry["algorithm_name"] = meta["algorithm_name"]
    if meta.get("description"):
        entry["description"] = meta["description"]
    if meta.get("parent") and meta["parent"] is not None:
        entry["parent"] = meta["parent"]
    if meta.get("version"):
        entry["version"] = meta["version"]


def _load_patch_content(
    patch_dir: str, entry: Dict[str, Any]
) -> Optional[str]:
    """Load patch content from patch directory and set patch_type.

    Detection order:
    1. cross_partner.json → patch_type = "cross" (reads rewrite.txt for content)
    2. search_replace.txt → patch_type = "diff"
    3. rewrite.txt        → patch_type = "full"
    4. edit.diff           → patch_type = "diff"
    """
    # Check for cross_partner.json first (cross marker written by evolve_runner)
    cross_marker = os.path.join(patch_dir, "cross_partner.json")
    if os.path.exists(cross_marker):
        entry["patch_type"] = "cross"
        # Load partner info
        try:
            with open(cross_marker, "r", encoding="utf-8") as f:
                cross_info = json.load(f)
            entry["partner"] = cross_info.get("partner_generation")
        except (json.JSONDecodeError, IOError):
            pass
        # Cross content is stored in rewrite.txt (uses apply_full_patch)
        rw_path = os.path.join(patch_dir, "rewrite.txt")
        if os.path.exists(rw_path):
            try:
                with open(rw_path, "r", encoding="utf-8") as f:
                    return f.read()
            except IOError:
                return None
        return None

    # Check for search_replace.txt (diff mode)
    sr_path = os.path.join(patch_dir, "search_replace.txt")
    if os.path.exists(sr_path):
        entry["patch_type"] = "diff"
        try:
            with open(sr_path, "r", encoding="utf-8") as f:
                return f.read()
        except IOError:
            return None

    # Check for rewrite.txt (full mode)
    rw_path = os.path.join(patch_dir, "rewrite.txt")
    if os.path.exists(rw_path):
        entry["patch_type"] = "full"
        try:
            with open(rw_path, "r", encoding="utf-8") as f:
                return f.read()
        except IOError:
            return None

    # Check for edit.diff
    diff_path = os.path.join(patch_dir, "edit.diff")
    if os.path.exists(diff_path):
        entry["patch_type"] = "diff"
        try:
            with open(diff_path, "r", encoding="utf-8") as f:
                return f.read()
        except IOError:
            return None

    return None


def _classify_directions(diff_text: str) -> List[str]:
    """Classify mutation directions from diff text using keyword matching."""
    directions = []
    lower_text = diff_text.lower()

    for category, keywords in _DIRECTION_KEYWORDS.items():
        for keyword in keywords:
            if keyword.lower() in lower_text:
                directions.append(category)
                break  # One match per category is enough

    return sorted(set(directions)) if directions else ["unknown"]


def _summarize_diff(diff_text: str, patch_type: Optional[str]) -> str:
    """Generate a short textual summary of what changed in the diff."""
    if not diff_text:
        return ""

    changes = []

    if patch_type == "full":
        changes.append("full blueprint rewrite")
    else:
        # Count SEARCH/REPLACE blocks
        sr_count = diff_text.count("<<<<<<< SEARCH")
        if sr_count > 0:
            changes.append(f"{sr_count} SEARCH/REPLACE edit(s)")

        # Detect specific changes
        if re.search(r"class_path.*generated_lib\.", diff_text):
            changes.append("added custom operator")
        if re.search(r"embed_dim", diff_text):
            changes.append("modified embedding dim")
        if re.search(r"transformer_layers|num_layers", diff_text):
            changes.append("modified depth")
        if re.search(r"lr:|learning_rate", diff_text):
            changes.append("tuned learning rate")
        if re.search(r"loss_function", diff_text):
            changes.append("changed loss function")
        if re.search(r"LayerNorm|normaliz", diff_text, re.IGNORECASE):
            changes.append("normalization change")
        if re.search(r"Dropout|dropout", diff_text):
            changes.append("dropout adjustment")

    return "; ".join(changes) if changes else "minor modification"


def compute_direction_statistics(
    directions_list: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute aggregate statistics over all evolution directions.

    Returns:
        Dict with:
        - direction_counts: Counter of direction categories
        - patch_type_counts: Counter of patch types
        - architecture_lineage: list of (gen, algorithm_name) for name changes
        - top_directions: most common mutation directions
        - direction_timeline: list of (gen, directions) for timeline view
    """
    direction_counter: Counter = Counter()
    patch_type_counter: Counter = Counter()
    architecture_lineage: List[Tuple[int, str]] = []
    direction_timeline: List[Tuple[int, List[str]]] = []
    prev_algo_name = None

    for entry in directions_list:
        gen = entry["generation"]
        # Count directions
        for d in entry.get("mutation_directions", []):
            direction_counter[d] += 1
        # Count patch types
        pt = entry.get("patch_type")
        if pt:
            patch_type_counter[pt] += 1
        # Track architecture lineage
        algo_name = entry.get("algorithm_name")
        if algo_name and algo_name != prev_algo_name:
            architecture_lineage.append((gen, algo_name))
            prev_algo_name = algo_name
        # Timeline
        dirs = entry.get("mutation_directions", [])
        if dirs and dirs != ["unknown"]:
            direction_timeline.append((gen, dirs))

    return {
        "direction_counts": direction_counter,
        "patch_type_counts": patch_type_counter,
        "architecture_lineage": architecture_lineage,
        "top_directions": direction_counter.most_common(10),
        "direction_timeline": direction_timeline,
    }


# ============================================================================
# Terminal Rendering
# ============================================================================

def render_terminal(
    summary: Dict[str, Any],
    log_entries: List[Dict[str, Any]],
    workspace_dir: str,
):
    """Render a terminal dashboard."""
    population = summary.get("population", [])
    best_score = summary.get("best_score", 0)
    best_gen = summary.get("best_generation", 0)
    total_gens = summary.get("total_generations", 0)
    lower_is_better = summary.get("lower_is_better", _detect_lower_is_better(workspace_dir))

    # Color codes for terminal
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    RESET = "\033[0m"
    DIM = "\033[2m"

    # Header with gradient effect
    print(f"\n{CYAN}{'═' * 80}{RESET}")
    print(f"{BOLD}{MAGENTA}  🧬 Blueprint Evolution Dashboard{RESET}")
    print(f"{CYAN}{'═' * 80}{RESET}")

    # Shorten workspace path if too long
    display_workspace = workspace_dir
    if len(workspace_dir) > 60:
        display_workspace = "..." + workspace_dir[-57:]

    print(f"{DIM}  📂 Workspace:{RESET} {display_workspace}")

    # Progress bar
    progress_pct = (len(population) / max(total_gens, 1)) * 100
    progress_bar_len = int(progress_pct / 100 * 30)
    progress_bar = f"{GREEN}{'█' * progress_bar_len}{DIM}{'░' * (30 - progress_bar_len)}{RESET}"
    print(f"{DIM}  📊 Progress:{RESET}  {progress_bar} {BOLD}{GREEN}{len(population)}{RESET}/{total_gens} {DIM}({progress_pct:.0f}%){RESET}")

    print(f"{DIM}  ⭐ Best:{RESET}     {BOLD}{YELLOW}{best_score:.4f}{RESET} {DIM}(Gen {best_gen}){RESET}")

    if summary.get("source") == "reconstructed_from_log":
        print(f"{DIM}  ⚡ Status:{RESET}    {YELLOW}●{RESET} {DIM}Live monitoring (run in progress){RESET}")

    print(f"{CYAN}{'═' * 80}{RESET}")

    # Calculate statistics first
    scores = [p.get("score", 0) for p in population]
    nonzero_scores = [s for s in scores if s > 0]
    failed_count = sum(1 for s in scores if s == 0)
    success_rate = len(nonzero_scores)/max(len(scores),1)*100
    avg_score = sum(nonzero_scores)/len(nonzero_scores) if nonzero_scores else 0

    # Calculate cumulative best scores
    cumulative_best = []
    current_best = float("inf") if lower_is_better else 0
    for entry in sorted(population, key=lambda x: x.get("generation", 0)):
        score = entry.get("score", 0)
        if _is_new_best(score, current_best, lower_is_better):
            current_best = score
        cumulative_best.append({
            "generation": entry.get("generation", 0),
            "best_score": current_best
        })

    # Only show entries where best score changed
    displayed_entries = []
    prev_score = -1
    for entry in cumulative_best:
        if entry["best_score"] != prev_score:
            displayed_entries.append(entry)
            prev_score = entry["best_score"]

    # Combined section with left-right layout
    print(f"\n{BOLD}{BLUE}📊 Evolution & Statistics{RESET}")
    print(f"{CYAN}{'═' * 80}{RESET}")

    # Prepare left column (statistics)
    left_lines = []
    left_lines.append(f"{BOLD}Evaluations:{RESET}")
    left_lines.append(f"  Total:      {CYAN}{len(population):>3d}{RESET}")
    left_lines.append(f"  Successful: {GREEN}{len(nonzero_scores):>3d}{RESET}")
    left_lines.append(f"  Failed:     {RED}{failed_count:>3d}{RESET}")
    rate_color = GREEN if success_rate >= 70 else YELLOW if success_rate >= 40 else RED
    left_lines.append(f"  Success:    {rate_color}{success_rate:>5.1f}%{RESET}")
    left_lines.append("")
    left_lines.append(f"{BOLD}Scores:{RESET}")
    if nonzero_scores:
        left_lines.append(f"  Average: {YELLOW}{avg_score:>8.2f}{RESET}")
        best_val = min(nonzero_scores) if lower_is_better else max(nonzero_scores)
        worst_val = max(nonzero_scores) if lower_is_better else min(nonzero_scores)
        left_lines.append(f"  Best:    {GREEN}{best_val:>8.2f}{RESET}")
        left_lines.append(f"  Worst:   {RED}{worst_val:>8.2f}{RESET}")

    # Prepare right column (evolution)
    right_lines = []
    right_lines.append(f"{BOLD}Best Score Evolution:{RESET}")
    for i, entry in enumerate(displayed_entries):
        gen = entry["generation"]
        score = entry["best_score"]

        is_current_best = f" {YELLOW}⭐{RESET}" if gen == best_gen else ""
        improvement_icon = f"{RED}🔥{RESET}" if i > 0 else f"{CYAN}🌱{RESET}"

        # Calculate improvement percentage
        if i > 0:
            prev_score = displayed_entries[i-1]["best_score"]
            if lower_is_better:
                improvement_pct = ((prev_score - score) / prev_score * 100) if prev_score > 0 else 0
                improvement_text = f"{GREEN}-{abs(score - prev_score):.4f} ({improvement_pct:.1f}%){RESET}"
            else:
                improvement_pct = ((score - prev_score) / prev_score * 100) if prev_score > 0 else 0
                improvement_text = f"{GREEN}+{improvement_pct:.1f}%{RESET}"
        else:
            improvement_text = f"{DIM}initial{RESET}"

        score_color = GREEN if score > 0 else DIM
        right_lines.append(f"Gen {gen:>3d} {improvement_icon} {score_color}{score:>8.2f}{RESET} {DIM}({improvement_text}){RESET}{is_current_best}")

    # Print in two columns
    max_lines = max(len(left_lines), len(right_lines))
    left_width = 35

    for i in range(max_lines):
        left_text = left_lines[i] if i < len(left_lines) else ""
        right_text = right_lines[i] if i < len(right_lines) else ""

        # Calculate actual display width (excluding ANSI codes)
        import re
        left_display = re.sub(r'\033\[[0-9;]+m', '', left_text)
        padding = left_width - len(left_display)

        print(f"  {left_text}{' ' * padding} │ {right_text}")

    # Error summary from log entries — exclude generations that
    # ultimately succeeded (have a positive score in another entry).
    successful_gens = {
        e.get("generation")
        for e in log_entries
        if e.get("score", 0) > 0
    }
    errors = [
        e for e in log_entries
        if e.get("error") and e.get("generation") not in successful_gens
    ]
    if errors:
        print(f"\n{BOLD}{RED}⚠️  Recent Errors{RESET} {DIM}({len(errors)} total){RESET}")
        print(f"{CYAN}{'─' * 80}{RESET}")
        for entry in errors[-5:]:
            gen = entry.get("generation", "?")
            err = entry.get("error", "unknown")
            # Keep full error message, wrap if needed
            if len(err) > 150:
                err = err[:150] + "..."
            print(f"  {RED}✗{RESET} {BOLD}Gen {gen:>3}{RESET} │ {DIM}{err}{RESET}")

    # Proposal names - more compact layout
    proposals = [e for e in log_entries if e.get("proposal_name")]
    if proposals:
        print(f"\n{BOLD}{MAGENTA}💡 Recent Proposals{RESET} {DIM}(last 5){RESET}")
        print(f"{CYAN}{'─' * 80}{RESET}")
        # Collect parent info from evolution directions if available
        dir_data = extract_evolution_directions(workspace_dir)
        parent_map = {
            e["generation"]: e.get("parent")
            for e in dir_data
        } if dir_data else {}

        for entry in proposals[-5:]:
            gen = entry.get("generation", "?")
            name = entry.get("proposal_name", "unknown")
            score = entry.get("score", 0)
            patch_type = entry.get("patch_type", "unknown")
            parent = parent_map.get(gen)

            if score > 0:
                status = f"{GREEN}✓{RESET}"
                score_text = f"{GREEN}{score:>6.2f}{RESET}"
            else:
                status = f"{RED}✗{RESET}"
                score_text = f"{DIM}{score:>6.2f}{RESET}"

            parent_str = (
                f"←Gen {parent}" if parent is not None else "(seed)"
            )

            # Truncate long names
            if len(name) > 45:
                name = name[:42] + "..."

            print(f"  {status} {BOLD}Gen {gen:>3}{RESET} │ {DIM}{parent_str:>8s}{RESET} │ {CYAN}{patch_type:<6}{RESET} │ {score_text} │ {DIM}{name}{RESET}")

    print(f"\n{CYAN}{'═' * 80}{RESET}\n")


def render_evolution_directions(
    directions: List[Dict[str, Any]],
    workspace_dir: str,
):
    """Render evolution direction analysis to the terminal."""
    if not directions:
        return

    lower_is_better = _detect_lower_is_better(workspace_dir)

    # Color codes
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    RESET = "\033[0m"
    DIM = "\033[2m"
    WHITE = "\033[97m"

    stats = compute_direction_statistics(directions)

    # Direction category icons
    DIRECTION_ICONS = {
        "hyperparameter": "🔧",
        "architecture": "🏗️",
        "normalization": "📐",
        "attention": "👁️",
        "loss_function": "📉",
        "gating": "🚪",
        "temporal": "⏱️",
        "regularization": "🛡️",
        "training": "🎯",
        "data": "📊",
        "unknown": "❓",
    }

    print(f"{CYAN}{'═' * 80}{RESET}")
    print(f"{BOLD}{MAGENTA}  🧭 Evolution Direction Analysis{RESET}")
    print(f"{CYAN}{'═' * 80}{RESET}")

    # --- Architecture Lineage ---
    lineage = stats["architecture_lineage"]
    if lineage:
        print(f"\n  {BOLD}{BLUE}Architecture Lineage:{RESET}")
        for i, (gen, name) in enumerate(lineage):
            connector = "└──" if i == len(lineage) - 1 else "├──"
            branch = "   " if i == len(lineage) - 1 else "│  "
            if i == 0:
                print(f"  {DIM}│{RESET}")
            gen_label = f"Gen {gen:>3d}" if gen > 0 else "Seed   "
            print(f"  {DIM}{connector}{RESET} {CYAN}{gen_label}{RESET} {WHITE}{name}{RESET}")

    # --- Mutation Direction Distribution (horizontal bar chart) ---
    top_dirs = stats["top_directions"]
    if top_dirs:
        print(f"\n  {BOLD}{BLUE}Mutation Direction Distribution:{RESET}")
        max_count = top_dirs[0][1] if top_dirs else 1
        for direction, count in top_dirs:
            icon = DIRECTION_ICONS.get(direction, "  ")
            bar_len = int(count / max_count * 25)
            bar = f"{GREEN}{'█' * bar_len}{DIM}{'░' * (25 - bar_len)}{RESET}"
            pct = count / max(sum(d[1] for d in top_dirs), 1) * 100
            print(
                f"  {icon} {CYAN}{direction:<16}{RESET} {bar} "
                f"{BOLD}{count:>3d}{RESET} {DIM}({pct:.0f}%){RESET}"
            )

    # --- Patch Type Distribution ---
    pt_counts = stats["patch_type_counts"]
    if pt_counts:
        total_patches = sum(pt_counts.values())
        print(f"\n  {BOLD}{BLUE}Patch Type Distribution:{RESET}")
        for pt, count in pt_counts.most_common():
            pct = count / max(total_patches, 1) * 100
            icon = {"diff": "📝", "full": "📄", "cross": "🔀", "seed": "🌱"}.get(pt, "❓")
            bar_len = int(pct / 100 * 25)
            bar = f"{YELLOW}{'█' * bar_len}{DIM}{'░' * (25 - bar_len)}{RESET}"
            print(
                f"  {icon} {CYAN}{pt:<16}{RESET} {bar} "
                f"{BOLD}{count:>3d}{RESET} {DIM}({pct:.0f}%){RESET}"
            )

    # --- Per-generation Direction Timeline (last 20 generations) ---
    timeline = stats["direction_timeline"]
    if timeline:
        print(f"\n  {BOLD}{BLUE}Direction Timeline (recent):{RESET}")
        for gen, dirs in timeline[-20:]:
            icons = " ".join(
                DIRECTION_ICONS.get(d, "?") for d in dirs[:5]
            )
            dir_labels = ", ".join(dirs[:3])
            if len(dirs) > 3:
                dir_labels += f" +{len(dirs)-3}"

            # Find score and parent for this generation
            gen_entry = next(
                (e for e in directions if e["generation"] == gen), None
            )
            score = gen_entry.get("score", 0) if gen_entry else 0
            score_color = GREEN if score > 0 else RED
            parent = gen_entry.get("parent") if gen_entry else None
            parent_str = (
                f"{DIM}←Gen {parent}{RESET}" if parent is not None
                else f"{DIM}(seed){RESET}"
            )

            print(
                f"  {DIM}Gen {gen:>3d}{RESET} │ {parent_str:>16s} │ "
                f"{icons} │ "
                f"{score_color}{score:>8.2f}{RESET} │ "
                f"{DIM}{dir_labels}{RESET}"
            )

    # --- Top successful directions ---
    successful = [
        d for d in directions
        if d.get("score", 0) > 0 and d.get("mutation_directions")
    ]
    if successful:
        # Find directions that appear in successful generations
        success_dir_scores: Dict[str, List[float]] = {}
        for entry in successful:
            for d in entry.get("mutation_directions", []):
                if d not in success_dir_scores:
                    success_dir_scores[d] = []
                success_dir_scores[d].append(entry.get("score", 0))

        print(f"\n  {BOLD}{BLUE}Direction Effectiveness:{RESET}")
        ranked = sorted(
            success_dir_scores.items(),
            key=lambda x: sum(x[1]) / len(x[1]),
            reverse=True,
        )
        for direction, scores in ranked[:8]:
            avg = sum(scores) / len(scores)
            best = _best_score_value(scores, lower_is_better)
            icon = DIRECTION_ICONS.get(direction, "  ")
            avg_color = GREEN if avg > 125 else YELLOW if avg > 100 else RED
            print(
                f"  {icon} {CYAN}{direction:<16}{RESET} "
                f"avg={avg_color}{avg:>7.2f}{RESET}  "
                f"best={GREEN}{best:>7.2f}{RESET}  "
                f"n={DIM}{len(scores)}{RESET}"
            )
    print(f"\n{CYAN}{'═' * 80}{RESET}\n")

# ============================================================================
# Graph Evolution Visualization
# ============================================================================

def _extract_graph_info(
    bp_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract graph topology and design info from a parsed blueprint."""
    graph = bp_data.get("graph", {})
    if not isinstance(graph, dict):
        graph = {}
    nodes = graph.get("nodes", {})
    if not isinstance(nodes, dict):
        nodes = {}
    design = bp_data.get("design", {})
    if not isinstance(design, dict):
        design = {}

    # Build adjacency: for each node, collect its input sources
    node_info: Dict[str, Dict[str, Any]] = {}
    for node_name, node_spec in nodes.items():
        # Skip malformed node specs (LLM may produce lists instead of dicts)
        if not isinstance(node_spec, dict):
            continue
        class_path = node_spec.get("class_path", "")
        # Short class name: last component of class_path
        short_class = class_path.rsplit(".", 1)[-1] if class_path else "?"
        inputs = node_spec.get("inputs", {})
        # inputs may be a dict (normal) or a string/list (malformed
        # blueprint from LLM).  Gracefully handle non-dict values.
        if isinstance(inputs, dict):
            inputs_dict = dict(inputs)
        elif isinstance(inputs, str):
            inputs_dict = {"input": inputs}
        elif isinstance(inputs, list):
            inputs_dict = {f"input_{i}": v for i, v in enumerate(inputs)}
        else:
            inputs_dict = {}
        node_info[node_name] = {
            "class": short_class,
            "class_path": class_path,
            "inputs": inputs_dict,
        }

    return {
        "nodes": node_info,
        "node_names": set(nodes.keys()),
        "core_insight": design.get("core_insight", ""),
        "innovations": [
            inn.get("name", "?")
            for inn in design.get("key_innovations", [])
            if isinstance(inn, dict)
        ],
        "algorithm_name": bp_data.get("meta", {}).get(
            "algorithm_name", "?"
        ),
    }


def _diff_graphs(
    parent_info: Dict[str, Any],
    child_info: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute the diff between parent and child graph topologies."""
    parent_nodes = parent_info["node_names"]
    child_nodes = child_info["node_names"]

    added = child_nodes - parent_nodes
    removed = parent_nodes - child_nodes
    common = parent_nodes & child_nodes

    modified = set()
    for node_name in common:
        parent_node = parent_info["nodes"][node_name]
        child_node = child_info["nodes"][node_name]
        if (parent_node["class_path"] != child_node["class_path"]
                or parent_node["inputs"] != child_node["inputs"]):
            modified.add(node_name)

    # Design changes
    insight_changed = (
        parent_info["core_insight"] != child_info["core_insight"]
    )
    parent_innovations = set(parent_info["innovations"])
    child_innovations = set(child_info["innovations"])
    new_innovations = child_innovations - parent_innovations
    removed_innovations = parent_innovations - child_innovations

    return {
        "added": sorted(added),
        "removed": sorted(removed),
        "modified": sorted(modified),
        "unchanged": sorted(common - modified),
        "insight_changed": insight_changed,
        "new_innovations": sorted(new_innovations),
        "removed_innovations": sorted(removed_innovations),
    }


def extract_graph_evolution(
    workspace_dir: str,
) -> List[Dict[str, Any]]:
    """Extract graph topology evolution across all generations.

    Returns a list of dicts, each containing:
    - generation, score, algorithm_name
    - graph_info: node topology and design info
    - diff: changes from parent (None for gen 0)
    """
    generations_dir = os.path.join(workspace_dir, "generations")
    if not os.path.isdir(generations_dir):
        return []

    # Collect all generation data
    gen_data: Dict[int, Dict[str, Any]] = {}
    for dirname in os.listdir(generations_dir):
        if not dirname.startswith("gen_"):
            continue
        try:
            gen_num = int(dirname.split("_", 1)[1])
        except ValueError:
            continue

        gen_path = os.path.join(generations_dir, dirname)
        bp_path = _find_blueprint_path(gen_path)
        if not bp_path:
            continue

        bp_data = _load_blueprint_data(bp_path)
        if not bp_data or "graph" not in bp_data:
            continue

        graph_info = _extract_graph_info(bp_data)

        # Load score and parent from gen_meta.json
        meta_path = os.path.join(gen_path, "gen_meta.json")
        score = 0.0
        parent_gen = None
        patch_type = None
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    meta = json.load(f)
                score = meta.get("combined_score", 0.0)
                parent_gen = meta.get("parent")
                patch_type = meta.get("patch_type")
            except (json.JSONDecodeError, IOError):
                pass

        gen_data[gen_num] = {
            "generation": gen_num,
            "score": score,
            "parent": parent_gen,
            "patch_type": patch_type,
            "algorithm_name": graph_info["algorithm_name"],
            "description": bp_data.get("meta", {}).get("description", ""),
            "graph_info": graph_info,
        }

    # Sort by generation and compute diffs (only keep first 100 generations)
    sorted_gen_nums = sorted(gen_data.keys())[:100]
    results = []
    for gen_num in sorted_gen_nums:
        entry = gen_data[gen_num]
        parent_gen = entry["parent"]

        if parent_gen is not None and parent_gen in gen_data:
            parent_info = gen_data[parent_gen]["graph_info"]
            child_info = entry["graph_info"]
            entry["diff"] = _diff_graphs(parent_info, child_info)
        else:
            entry["diff"] = None

        results.append(entry)

    return results


def render_graph_evolution(
    graph_evo: List[Dict[str, Any]],
    workspace_dir: str,
):
    """Render the graph topology evolution to the terminal."""
    if not graph_evo:
        return

    lower_is_better = _detect_lower_is_better(workspace_dir)

    # Color codes
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    MAGENTA = "\033[95m"
    BOLD = "\033[1m"
    RESET = "\033[0m"
    DIM = "\033[2m"
    WHITE = "\033[97m"

    print(f"{CYAN}{'=' * 80}{RESET}")
    print(f"{BOLD}{MAGENTA}  Graph Topology Evolution{RESET}")
    print(f"{CYAN}{'=' * 80}{RESET}")

    # Find best score for highlighting
    scores_list = [e["score"] for e in graph_evo if e["score"] > 0]
    best_score = _best_score_value(scores_list, lower_is_better) if scores_list else 0
    best_gen = next(
        (e["generation"] for e in graph_evo if e["score"] == best_score),
        -1,
    )

    for entry in graph_evo:
        gen = entry["generation"]
        score = entry["score"]
        graph_info = entry["graph_info"]
        diff = entry["diff"]
        patch_type = entry.get("patch_type", "seed")
        node_names = sorted(graph_info["node_names"])

        # Score coloring
        is_best = gen == best_gen and score > 0
        score_color = GREEN if score > 0 else RED
        best_marker = f" {YELLOW}*{RESET}" if is_best else ""

        # Patch type icon
        patch_icon = {
            "diff": "[D]", "full": "[F]", "cross": "[X]", "seed": "[S]",
        }.get(patch_type or "seed", "[?]")

        # Parent info
        parent_gen = entry.get("parent")
        parent_str = (
            f"<-Gen {parent_gen}" if parent_gen is not None else "(seed)"
        )

        # Header line
        print(
            f"\n  {patch_icon} {BOLD}Gen {gen:>3d}{RESET} | "
            f"{DIM}{parent_str:>8s}{RESET} | "
            f"{score_color}{score:>8.2f}{RESET}{best_marker} | "
            f"{DIM}{graph_info['algorithm_name']}{RESET}"
        )

        # Design innovations
        innovations = graph_info["innovations"]
        if innovations:
            inn_text = ", ".join(
                f"{MAGENTA}{name}{RESET}" for name in innovations
            )
            print(f"     {DIM}Ideas:{RESET} {inn_text}")

        # Diff from parent
        if diff is not None:
            changes = []
            if diff["added"]:
                for node_name in diff["added"]:
                    info = graph_info["nodes"].get(node_name)
                    cls_label = info['class'] if info else '?'
                    changes.append(
                        f"{GREEN}+{node_name}{RESET}"
                        f"{DIM}({cls_label}){RESET}"
                    )
            if diff["removed"]:
                for node_name in diff["removed"]:
                    changes.append(f"{RED}-{node_name}{RESET}")
            if diff["modified"]:
                for node_name in diff["modified"]:
                    info = graph_info["nodes"].get(node_name)
                    cls_label = info['class'] if info else '?'
                    changes.append(
                        f"{YELLOW}~{node_name}{RESET}"
                        f"{DIM}({cls_label}){RESET}"
                    )
            if diff["new_innovations"]:
                for inn in diff["new_innovations"]:
                    changes.append(f"{GREEN}+idea:{inn}{RESET}")
            if diff["removed_innovations"]:
                for inn in diff["removed_innovations"]:
                    changes.append(f"{RED}-idea:{inn}{RESET}")

            if changes:
                change_line = "  ".join(changes)
                print(f"     {DIM}D:{RESET}     {change_line}")
            elif not diff["insight_changed"]:
                print(
                    f"     {DIM}D:     (no structural changes){RESET}"
                )

    # Summary statistics
    print(f"\n{CYAN}{'-' * 80}{RESET}")
    print(f"  {BOLD}{BLUE}Graph Evolution Summary{RESET}")

    total_gens = len(graph_evo)
    gens_with_diff = [e for e in graph_evo if e["diff"] is not None]

    total_added = sum(
        len(e["diff"]["added"]) for e in gens_with_diff
    )
    total_removed = sum(
        len(e["diff"]["removed"]) for e in gens_with_diff
    )
    total_modified = sum(
        len(e["diff"]["modified"]) for e in gens_with_diff
    )
    structural_changes = sum(
        1 for e in gens_with_diff
        if e["diff"]["added"] or e["diff"]["removed"]
        or e["diff"]["modified"]
    )

    print(
        f"  {DIM}Generations:{RESET} {CYAN}{total_gens}{RESET}  |  "
        f"{DIM}Structural changes:{RESET} "
        f"{YELLOW}{structural_changes}{RESET}  |  "
        f"{GREEN}+{total_added}{RESET} nodes  "
        f"{RED}-{total_removed}{RESET} nodes  "
        f"{YELLOW}~{total_modified}{RESET} modified"
    )

    # Unique node classes used across all generations
    all_classes: Counter = Counter()
    for entry in graph_evo:
        for node_info in entry["graph_info"]["nodes"].values():
            all_classes[node_info["class"]] += 1

    if all_classes:
        top_classes = all_classes.most_common(8)
        class_parts = [
            f"{CYAN}{cls}{RESET}{DIM}(x{count}){RESET}"
            for cls, count in top_classes
        ]
        print(
            f"  {DIM}Top operators:{RESET} {', '.join(class_parts)}"
        )

    print(f"\n{CYAN}{'=' * 80}{RESET}\n")


def _build_evolution_log(
    graph_evo: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Build a per-generation evolution log for the HTML dashboard.

    Each entry contains generation number, algorithm name, score,
    patch type, status (completed/failed/in_progress), and parent info.
    """
    sorted_entries = sorted(graph_evo, key=lambda x: x["generation"])
    max_gen = max(
        (e["generation"] for e in sorted_entries), default=0
    )

    log_entries: List[Dict[str, Any]] = []
    for entry in sorted_entries:
        gen = entry["generation"]
        score = entry.get("score", 0)
        patch_type = entry.get("patch_type") or "seed"
        algo_name = entry.get("algorithm_name", "?")
        parent = entry.get("parent")

        # Determine status
        if score > 0:
            status = "completed"
        elif gen == max_gen:
            status = "in_progress"
        else:
            status = "failed"

        log_entries.append({
            "generation": gen,
            "algorithm_name": algo_name,
            "score": round(score, 2),
            "patch_type": patch_type,
            "parent": parent,
            "status": status,
        })

    return log_entries

def _compute_html_summary_stats(
    graph_evo: List[Dict[str, Any]],
    lower_is_better: bool = False,
) -> Dict[str, Any]:
    """Compute summary statistics for the HTML dashboard header.

    Returns a dict with evaluation counts, score stats, and best-score
    evolution milestones suitable for rendering in the HTML template.
    """
    scores = [e["score"] for e in graph_evo]
    nonzero_scores = [s for s in scores if s > 0]
    failed_count = sum(1 for s in scores if s == 0)
    success_rate = (
        len(nonzero_scores) / max(len(scores), 1) * 100
    )
    avg_score = (
        sum(nonzero_scores) / len(nonzero_scores)
        if nonzero_scores else 0
    )
    best_score = _best_score_value(nonzero_scores, lower_is_better) if nonzero_scores else 0
    worst_score = (max(nonzero_scores) if lower_is_better else min(nonzero_scores)) if nonzero_scores else 0

    # Compute cumulative best-score milestones
    sorted_entries = sorted(graph_evo, key=lambda x: x["generation"])
    cumulative_best = float("inf") if lower_is_better else 0
    milestones: List[Dict[str, Any]] = []
    for entry in sorted_entries:
        score = entry["score"]
        if _is_new_best(score, cumulative_best, lower_is_better):
            if lower_is_better:
                improvement_pct = (
                    ((cumulative_best - score) / cumulative_best * 100)
                    if cumulative_best < float("inf") and cumulative_best > 0 else 0
                )
            else:
                improvement_pct = (
                    ((score - cumulative_best) / cumulative_best * 100)
                    if cumulative_best > 0 else 0
                )
            milestones.append({
                "generation": entry["generation"],
                "score": round(score, 2),
                "improvement_pct": round(improvement_pct, 1),
                "is_initial": cumulative_best == 0 or cumulative_best == float("inf"),
            })
            cumulative_best = score

    # All-generation score timeline for the chart
    all_scores = [
        {"generation": e["generation"], "score": round(e["score"], 2)}
        for e in sorted_entries
    ]

    # Best generation
    best_gen = next(
        (e["generation"] for e in graph_evo if e["score"] == best_score),
        0,
    )

    return {
        "total": len(scores),
        "successful": len(nonzero_scores),
        "failed": failed_count,
        "success_rate": round(success_rate, 1),
        "avg_score": round(avg_score, 2),
        "best_score": round(best_score, 2),
        "worst_score": round(worst_score, 2),
        "best_generation": best_gen,
        "milestones": milestones,
        "all_scores": all_scores,
        "evolution_log": _build_evolution_log(graph_evo),
    }


def save_graph_evolution_html(
    graph_evo: List[Dict[str, Any]],
    workspace_dir: str,
    other_runs: Optional[List[Dict[str, Any]]] = None,
) -> Optional[str]:
    """Save an interactive HTML visualization of graph topology evolution.

    Generates a self-contained HTML file with:
    - Summary statistics dashboard with score evolution chart
    - Per-generation DAG diagrams (nodes + edges)
    - Color-coded diff highlighting (added/removed/modified nodes)
    - Design insight and innovation tracking
    - Score timeline
    - Optional: overlay best-so-far curves from other runs for comparison

    Parameters
    ----------
    graph_evo : list[dict]
        Graph evolution data for this run.
    workspace_dir : str
        Path to this run's workspace directory.
    other_runs : list[dict], optional
        Data from other runs for comparison overlay. Each dict should
        have keys: label, generations (list of {generation, score,
        best_so_far}).

    Returns the path to the saved HTML file, or None on failure.
    """
    if not graph_evo:
        return None

    output_path = os.path.join(workspace_dir, "graph_evolution.html")

    # Debug: print the number of entries passed to this function
    print(f"  [DEBUG] save_graph_evolution_html received {len(graph_evo)} entries")

    # Build JSON data for the HTML template
    generations_json = []
    for entry in graph_evo:
        gen = entry["generation"]
        score = entry["score"]
        graph_info = entry["graph_info"]
        diff = entry["diff"]
        patch_type = entry.get("patch_type") or "seed"

        # Build nodes list with diff status
        nodes = []
        diff_added = set(diff["added"]) if diff else set()
        diff_removed_names = set(diff["removed"]) if diff else set()
        diff_modified = set(diff["modified"]) if diff else set()

        for node_name, node_info in graph_info["nodes"].items():
            status = "unchanged"
            if node_name in diff_added:
                status = "added"
            elif node_name in diff_modified:
                status = "modified"

            input_sources = list(node_info["inputs"].values())
            nodes.append({
                "name": node_name,
                "class": node_info["class"],
                "class_path": node_info["class_path"],
                "inputs": node_info["inputs"],
                "input_sources": input_sources,
                "status": status,
            })

        # Removed nodes (from parent but not in child)
        removed_nodes = []
        if diff:
            for node_name in diff["removed"]:
                removed_nodes.append({"name": node_name})

        generations_json.append({
            "generation": gen,
            "score": round(score, 2),
            "patch_type": patch_type,
            "parent": entry.get("parent"),
            "algorithm_name": graph_info["algorithm_name"],
            "description": entry.get("description", ""),
            "core_insight": graph_info["core_insight"],
            "innovations": graph_info["innovations"],
            "nodes": nodes,
            "removed_nodes": removed_nodes,
            "new_innovations": diff["new_innovations"] if diff else [],
            "removed_innovations": (
                diff["removed_innovations"] if diff else []
            ),
            "insight_changed": diff["insight_changed"] if diff else False,
        })

    data_json = json.dumps(generations_json, ensure_ascii=False, indent=2)
    print(f"  [DEBUG] generations_json has {len(generations_json)} entries")
    lower_is_better = _detect_lower_is_better(workspace_dir)
    summary_stats = _compute_html_summary_stats(graph_evo, lower_is_better)
    print(f"  [DEBUG] summary_stats total={summary_stats.get('total')}")
    stats_json = json.dumps(summary_stats, ensure_ascii=False, indent=2)
    print(f"  [DEBUG] stats_json preview: {stats_json[:200]}")

    # Load overview snapshots (replaces exploration archive + meta summary)
    overview_snapshots = _load_overview_snapshots(workspace_dir)
    overview_json = json.dumps(
        overview_snapshots, ensure_ascii=False, indent=2,
    )

    # Load web search data
    web_search_data = _load_web_search_data(workspace_dir)
    web_search_json = json.dumps(
        web_search_data, ensure_ascii=False, indent=2,
    )

    other_runs_json = json.dumps(
        other_runs or [], ensure_ascii=False, indent=2,
    )

    lower_is_better_json = "true" if lower_is_better else "false"

    # Read wiki_graph.html content for inline embedding
    wiki_graph_path = os.path.join(workspace_dir, "wiki_graph.html")
    wiki_graph_html_content = ""
    if os.path.exists(wiki_graph_path):
        try:
            with open(wiki_graph_path, "r", encoding="utf-8") as wf:
                wiki_graph_html_content = wf.read()
        except IOError:
            pass

    html_content = _build_graph_evolution_html(
        data_json, stats_json, overview_json,
        other_runs_json, web_search_json,
        wiki_graph_html_content=wiki_graph_html_content,
        lower_is_better_json=lower_is_better_json,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return output_path


def _load_overview_snapshots(
    workspace_dir: str,
) -> Dict[str, str]:
    """Load overview snapshots from evolution_wiki and/or wiki_llm logs.

    Checks two sources in order:
    1. ``evolution_wiki/overview_genN.md`` snapshot files (preferred).
    2. ``logs/wiki_llm/wiki_rewrite_overview_N.txt`` log files — the
       LLM response section (after ``=== RESPONSE ===``) is extracted
       as a historical overview.  The number N in the filename is the
       ingest count, so these are labelled "Ingest N".

    The current ``evolution_wiki/overview.md`` is always included as
    the "Latest" entry.

    Returns a dict mapping labels to overview markdown content.
    """
    wiki_dir = os.path.join(workspace_dir, "evolution_wiki")
    snapshots: Dict[str, str] = {}

    # ── Source 1: overview_genN.md snapshot files ──────────────────
    if os.path.isdir(wiki_dir):
        for filename in sorted(os.listdir(wiki_dir)):
            match = re.match(r"overview_gen(\d+)\.md$", filename)
            if not match:
                continue
            gen_num = int(match.group(1))
            filepath = os.path.join(wiki_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    content = f.read()
                if content.strip():
                    snapshots[f"Gen {gen_num}"] = content
            except IOError:
                pass

    # ── Source 2: wiki_rewrite_overview_N.txt log files ────────────
    # Fall back to LLM log files when no snapshot .md files exist.
    if not snapshots:
        log_dir = os.path.join(workspace_dir, "logs", "wiki_llm")
        if os.path.isdir(log_dir):
            for filename in sorted(os.listdir(log_dir)):
                match = re.match(
                    r"wiki_rewrite_overview_(\d+)\.txt$", filename,
                )
                if not match:
                    continue
                ingest_num = int(match.group(1))
                filepath = os.path.join(log_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        raw = f.read()
                    # Extract the LLM response after the separator
                    response_marker = "=== RESPONSE ==="
                    marker_pos = raw.rfind(response_marker)
                    if marker_pos == -1:
                        continue
                    content = raw[marker_pos + len(response_marker):].strip()
                    if content and "Evolution Overview" in content:
                        snapshots[f"Ingest {ingest_num}"] = content
                except IOError:
                    pass

    # ── Always include current overview.md as "Latest" ────────────
    if os.path.isdir(wiki_dir):
        overview_path = os.path.join(wiki_dir, "overview.md")
        if os.path.exists(overview_path):
            try:
                with open(overview_path, "r", encoding="utf-8") as f:
                    content = f.read()
                if content.strip():
                    snapshots["Latest"] = content
            except IOError:
                pass

    return snapshots


def _load_web_search_data(
    workspace_dir: str,
) -> Dict[str, Any]:
    """Load web search papers and directions from workspace logs.

    Returns a dict mapping generation labels (e.g. "Gen 1") to dicts
    with keys: papers (str), directions (str).
    """
    ws_dir = os.path.join(workspace_dir, "logs", "web_search")
    if not os.path.isdir(ws_dir):
        return {}

    result: Dict[str, Any] = {}
    for filename in sorted(os.listdir(ws_dir)):
        # Match papers files
        papers_match = re.match(
            r"web_search_papers_gen(\d+)\.txt$", filename,
        )
        if papers_match:
            gen_num = int(papers_match.group(1))
            key = f"Gen {gen_num}"
            if key not in result:
                result[key] = {"papers": "", "directions": ""}
            filepath = os.path.join(ws_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    result[key]["papers"] = f.read()
            except IOError:
                pass

        # Match directions files
        dir_match = re.match(
            r"web_search_directions_gen(\d+)\.txt$", filename,
        )
        if dir_match:
            gen_num = int(dir_match.group(1))
            key = f"Gen {gen_num}"
            if key not in result:
                result[key] = {"papers": "", "directions": ""}
            filepath = os.path.join(ws_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    result[key]["directions"] = f.read()
            except IOError:
                pass

    return result


def _wiki_graph_section(wiki_graph_html_content: str = "") -> str:
    """Build the wiki graph section HTML with inline srcdoc.

    The wiki_graph.html content is embedded directly via iframe srcdoc,
    so graph_evolution.html is fully self-contained (single file, no
    external dependencies).
    """
    if not wiki_graph_html_content:
        return ""
    # Escape double-quotes for srcdoc attribute (srcdoc uses " delimiters)
    escaped = wiki_graph_html_content.replace("&", "&amp;").replace('"', "&quot;")
    return (
        '<div class="dashboard-bottom" style="border-top:1px solid #d0d7de;">'
        '<div style="flex:1;padding:10px 16px;">'
        '<div class="panel-title" style="display:flex;align-items:center;gap:8px;cursor:pointer;" onclick="toggleWikiGraph()">'
        '\U0001f52c Knowledge Graph'
        ' <span id="wiki-toggle-icon" style="font-size:12px;color:#656d76;">\u25bc</span>'
        '</div>'
        '<div id="wiki-graph-container" style="margin-top:8px;">'
        '<iframe srcdoc="' + escaped + '" style="width:100%;height:600px;border:1px solid #d0d7de;border-radius:8px;" frameborder="0"></iframe>'
        '</div>'
        '</div>'
        '</div>'
    )

def _build_graph_evolution_html(
    data_json: str,
    stats_json: str,
    overview_json: str = "{}",
    other_runs_json: str = "[]",
    web_search_json: str = "{}",
    wiki_graph_html_content: str = "",
    lower_is_better_json: str = "false",
) -> str:
    """Build the complete HTML content for graph evolution visualization."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Graph Evolution Visualization</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: #f8f9fa; color: #1f2328;
  padding: 20px; line-height: 1.5;
}}
h1 {{
  text-align: center; color: #0969da; margin-bottom: 6px;
  font-size: 22px; font-weight: 700;
}}
.subtitle {{ text-align: center; color: #656d76; margin-bottom: 20px; font-size: 13px; }}
.controls {{
  display: flex; justify-content: center; gap: 10px;
  margin-bottom: 20px; flex-wrap: wrap;
}}
.controls button {{
  background: #fff; border: 1px solid #d0d7de; color: #1f2328;
  padding: 6px 14px; border-radius: 6px; cursor: pointer; font-size: 12px;
  transition: all 0.15s;
}}
.controls button:hover {{ background: #f3f4f6; border-color: #0969da; color: #0969da; }}
.gen-card {{
  background: #fff; border: 1px solid #d0d7de; border-radius: 8px;
  margin-bottom: 12px; overflow: hidden; transition: all 0.2s ease;
}}
.gen-card.highlight {{ border-color: #bf8700; }}
.gen-card.best {{ border-color: #1a7f37; }}
.gen-header {{
  display: flex; align-items: center; justify-content: space-between;
  padding: 10px 14px; background: #f6f8fa; cursor: pointer;
  user-select: none; border-bottom: 1px solid transparent;
}}
.gen-header:hover {{ background: #eef1f5; }}
.gen-card.expanded .gen-header {{ border-bottom-color: #d0d7de; }}
.gen-title {{ display: flex; align-items: center; gap: 8px; }}
.gen-num {{ font-weight: 700; color: #0969da; font-size: 14px; }}
.gen-score {{ font-weight: 600; font-size: 13px; }}
.gen-score.positive {{ color: #1a7f37; }}
.gen-score.zero {{ color: #cf222e; }}
.patch-badge {{
  font-size: 10px; padding: 2px 7px; border-radius: 10px;
  background: #eef1f5; color: #656d76; border: 1px solid #d0d7de;
}}
.patch-badge.full {{ background: #dafbe1; color: #1a7f37; border-color: #aceebb; }}
.patch-badge.diff {{ background: #fff8c5; color: #9a6700; border-color: #eac54f; }}
.patch-badge.cross {{ background: #ddf4ff; color: #0969da; border-color: #80ccff; }}
.patch-badge.seed {{ background: #fbefff; color: #8250df; border-color: #d8b9ff; }}
.algo-name {{ color: #656d76; font-size: 12px; }}
.parent-label {{
  font-size: 10px; padding: 2px 7px; border-radius: 10px;
  background: #f6f8fa; color: #656d76; border: 1px solid #d0d7de;
}}
.gen-body {{ padding: 14px; display: none; }}
.gen-card.expanded .gen-body {{ display: block; }}
.insight-box {{
  background: #f6f8fa; border-left: 3px solid #0969da;
  padding: 8px 12px; margin-bottom: 12px; border-radius: 0 4px 4px 0;
  font-size: 12px; line-height: 1.5; color: #1f2328;
}}
.insight-box.changed {{ border-left-color: #bf8700; }}
.innovations {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 12px; }}
.innovation-tag {{
  font-size: 10px; padding: 2px 8px; border-radius: 10px;
  background: #ddf4ff; color: #0969da;
}}
.innovation-tag.new {{ background: #dafbe1; color: #1a7f37; }}
.innovation-tag.removed {{
  background: #ffebe9; color: #cf222e; text-decoration: line-through;
}}
.graph-container {{
  position: relative; min-height: 100px; overflow-x: auto; padding: 8px 0;
}}
svg.dag {{ width: 100%; }}
svg.dag .node-rect {{ rx: 6; ry: 6; stroke-width: 1.5; }}
svg.dag .node-rect.unchanged {{ fill: #f6f8fa; stroke: #d0d7de; }}
svg.dag .node-rect.added {{ fill: #dafbe1; stroke: #1a7f37; }}
svg.dag .node-rect.modified {{ fill: #fff8c5; stroke: #9a6700; }}
svg.dag .node-rect.removed {{ fill: #ffebe9; stroke: #cf222e; stroke-dasharray: 5,3; }}
svg.dag .node-name {{ fill: #1f2328; font-size: 12px; font-weight: 600; }}
svg.dag .node-class {{ fill: #656d76; font-size: 10px; }}
svg.dag .edge {{ stroke: #d0d7de; stroke-width: 1.2; fill: none; marker-end: url(#arrowhead); }}
svg.dag .edge.input-edge {{ stroke: #afb8c1; stroke-dasharray: 4,3; }}
.diff-summary {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
.diff-item {{ font-size: 11px; padding: 2px 8px; border-radius: 4px; }}
.diff-item.added {{ background: #dafbe1; color: #1a7f37; }}
.diff-item.removed {{ background: #ffebe9; color: #cf222e; }}
.diff-item.modified {{ background: #fff8c5; color: #9a6700; }}
.star {{ color: #bf8700; margin-left: 4px; }}
.legend {{
  display: flex; justify-content: center; gap: 16px;
  margin-bottom: 16px; font-size: 11px; color: #656d76;
}}
.legend-item {{ display: flex; align-items: center; gap: 4px; }}
.legend-dot {{ width: 10px; height: 10px; border-radius: 3px; border: 1.5px solid; }}
.legend-dot.unchanged {{ background: #f6f8fa; border-color: #d0d7de; }}
.legend-dot.added {{ background: #dafbe1; border-color: #1a7f37; }}
.legend-dot.modified {{ background: #fff8c5; border-color: #9a6700; }}
.legend-dot.removed {{ background: #ffebe9; border-color: #cf222e; }}

/* ── Summary Dashboard ── */
.dashboard {{
  background: #fff; border: 1px solid #d0d7de; border-radius: 10px;
  margin-bottom: 20px; overflow: hidden;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}}
.dashboard-header {{
  background: #f6f8fa;
  padding: 12px 18px; border-bottom: 1px solid #d0d7de;
  display: flex; align-items: center; gap: 8px;
}}
.dashboard-header h2 {{
  font-size: 15px; font-weight: 700; color: #0969da; margin: 0;
}}
.dashboard-body {{ display: flex; gap: 0; }}
.dashboard-col {{
  padding: 14px 16px;
  border-right: 1px solid #eaeef2;
  display: flex; flex-direction: column;
}}
.dashboard-col:last-child {{ border-right: none; }}
.dashboard-col.stats {{ flex: 0 0 200px; justify-content: center; }}
.dashboard-col.chart {{ flex: 1; min-width: 0; }}
.dashboard-col.log {{ flex: 0 0 260px; max-height: 220px; overflow: hidden; }}
.stat-section-title {{
  font-size: 10px; font-weight: 700; color: #656d76;
  text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px;
}}
.stat-row {{
  display: flex; justify-content: space-between; align-items: center;
  padding: 2px 0; font-size: 12px;
}}
.stat-label {{ color: #656d76; }}
.stat-value {{ font-weight: 600; font-variant-numeric: tabular-nums; }}
.stat-value.blue {{ color: #0969da; }}
.stat-value.green {{ color: #1a7f37; }}
.stat-value.red {{ color: #cf222e; }}
.stat-value.amber {{ color: #9a6700; }}
.stat-divider {{ height: 1px; background: #eaeef2; margin: 8px 0; }}
.chart-title {{
  font-size: 10px; font-weight: 700; color: #656d76;
  text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px;
}}
.chart-container {{ flex: 1; position: relative; height: 140px; max-height: 140px; }}
.chart-container canvas {{ width: 100% !important; height: 100% !important; }}
.milestone-list {{ display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }}
.milestone-tag {{
  font-size: 9px; padding: 1px 6px; border-radius: 8px;
  background: #f6f8fa; border: 1px solid #d0d7de; color: #656d76;
  display: inline-flex; align-items: center; gap: 3px;
}}
.milestone-tag .ms-gen {{ color: #0969da; font-weight: 600; }}
.milestone-tag .ms-score {{ color: #1a7f37; }}
.milestone-tag .ms-pct {{ color: #656d76; font-size: 8px; }}
.milestone-tag.best {{ border-color: #bf8700; background: #fff8c5; }}
.milestone-tag.initial {{ border-color: #0969da; background: #ddf4ff; }}

/* ── Evolution Log ── */
.log-title {{
  font-size: 10px; font-weight: 700; color: #656d76;
  text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px;
}}
.log-scroll {{
  overflow-y: auto; max-height: 180px;
  scrollbar-width: thin; scrollbar-color: #d0d7de transparent;
}}
.log-scroll::-webkit-scrollbar {{ width: 4px; }}
.log-scroll::-webkit-scrollbar-thumb {{ background: #d0d7de; border-radius: 2px; }}
.log-entry {{
  display: flex; align-items: center; gap: 6px;
  padding: 3px 0; font-size: 11px;
  border-bottom: 1px solid #f6f8fa;
}}
.log-entry:last-child {{ border-bottom: none; }}
.log-status {{ width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; }}
.log-status.completed {{ background: #1a7f37; }}
.log-status.failed {{ background: #cf222e; }}
.log-status.in_progress {{ background: #bf8700; animation: pulse 1.5s infinite; }}
@keyframes pulse {{
  0%, 100% {{ opacity: 1; }}
  50% {{ opacity: 0.4; }}
}}
.log-gen {{ color: #0969da; font-weight: 600; min-width: 38px; }}
.log-patch {{
  font-size: 9px; padding: 1px 5px; border-radius: 6px;
  background: #f6f8fa; color: #656d76; border: 1px solid #eaeef2;
}}
.log-score {{ font-weight: 600; min-width: 48px; text-align: right; }}
.log-score.positive {{ color: #1a7f37; }}
.log-score.zero {{ color: #cf222e; }}
.log-name {{
  color: #656d76; flex: 1; min-width: 0;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}}

/* ── Bottom Panel: Exploration + Meta Summary ── */
.dashboard-bottom {{
  display: flex; gap: 0;
  border-top: 1px solid #d0d7de;
}}
.dashboard-bottom-col {{
  padding: 14px 16px;
  border-right: 1px solid #eaeef2;
  display: flex; flex-direction: column;
  max-height: 280px; overflow: hidden;
}}
.dashboard-bottom-col:last-child {{ border-right: none; }}
.dashboard-bottom-col.exploration {{ flex: 1; }}
.dashboard-bottom-col.meta {{ flex: 1; }}
.panel-title {{
  font-size: 10px; font-weight: 700; color: #656d76;
  text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px;
  display: flex; align-items: center; gap: 6px;
}}
.panel-title select {{
  font-size: 11px; padding: 2px 8px; border-radius: 6px;
  background: #fff; border: 1px solid #d0d7de; color: #1f2328;
  cursor: pointer; text-transform: none; letter-spacing: 0;
  font-weight: 400;
}}
.panel-scroll {{
  overflow-y: auto; flex: 1;
  scrollbar-width: thin; scrollbar-color: #d0d7de transparent;
}}
.panel-scroll::-webkit-scrollbar {{ width: 4px; }}
.panel-scroll::-webkit-scrollbar-thumb {{ background: #d0d7de; border-radius: 2px; }}

/* Exploration entries */
.explore-entry {{
  padding: 6px 0; border-bottom: 1px solid #f6f8fa;
  font-size: 11px; line-height: 1.4;
}}
.explore-entry:last-child {{ border-bottom: none; }}
.explore-header {{
  display: flex; align-items: center; gap: 6px; margin-bottom: 2px;
}}
.explore-status {{
  font-size: 9px; padding: 1px 6px; border-radius: 6px;
  font-weight: 600;
}}
.explore-status.tried {{ background: #ddf4ff; color: #0969da; }}
.explore-status.untried {{ background: #f6f8fa; color: #656d76; border: 1px solid #eaeef2; }}
.explore-status.effective {{ background: #dafbe1; color: #1a7f37; }}
.explore-from {{ color: #656d76; font-size: 10px; }}
.explore-score {{ color: #1a7f37; font-weight: 600; font-size: 10px; }}
.explore-score.low {{ color: #cf222e; }}
.explore-direction {{
  color: #1f2328; font-size: 11px; line-height: 1.4;
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
  overflow: hidden;
}}
.explore-notes {{ color: #656d76; font-size: 10px; font-style: italic; margin-top: 2px; }}

/* Meta summary content */
.meta-content {{
  font-size: 11px; line-height: 1.6; color: #1f2328;
  white-space: pre-wrap; word-wrap: break-word;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}}
.meta-content strong {{ color: #0969da; }}
.meta-empty {{
  color: #656d76; font-size: 12px; font-style: italic;
  padding: 20px 0; text-align: center;
}}

@media (max-width: 900px) {{
  .dashboard-body {{ flex-direction: column; }}
  .dashboard-col {{ border-right: none; border-bottom: 1px solid #eaeef2; }}
  .dashboard-col:last-child {{ border-bottom: none; }}
  .dashboard-col.stats {{ flex: none; }}
  .dashboard-col.log {{ flex: none; max-height: 200px; }}
  .dashboard-bottom {{ flex-direction: column; }}
  .dashboard-bottom-col {{ border-right: none; border-bottom: 1px solid #eaeef2; }}
  .dashboard-bottom-col:last-child {{ border-bottom: none; }}
}}
</style>
</head>
<body>
<h1>🔬 Graph Topology Evolution</h1>
<div class="subtitle">Computation graph structure changes across generations</div>

<!-- Summary Dashboard -->
<div class="dashboard">
  <div class="dashboard-header">
    <span style="font-size:16px">📊</span>
    <h2>Evolution Overview</h2>
  </div>
  <div class="dashboard-body">
    <div class="dashboard-col stats" id="stats-panel"></div>
    <div class="dashboard-col chart">
      <div style="display:flex;align-items:center;gap:8px;">
        <div class="chart-title" style="margin-bottom:0">Best Score Evolution</div>
        <div id="compare-selector" style="display:none;position:relative;">
          <button id="compare-btn" onclick="toggleCompareDropdown()" style="font-size:10px;padding:2px 8px;border-radius:6px;background:#fff;border:1px solid #d0d7de;color:#656d76;cursor:pointer;">⊕ Compare</button>
          <div id="compare-dropdown" style="display:none;position:absolute;top:24px;left:0;z-index:100;background:#fff;border:1px solid #d0d7de;border-radius:8px;box-shadow:0 4px 12px rgba(0,0,0,0.1);padding:6px 0;min-width:220px;max-height:240px;overflow-y:auto;">
          </div>
        </div>
      </div>
      <div class="chart-container">
        <canvas id="score-chart"></canvas>
      </div>
      <div class="milestone-list" id="milestones"></div>
    </div>
    <div class="dashboard-col log">
      <div class="log-title">Evolution Log</div>
      <div class="log-scroll" id="evolution-log"></div>
    </div>
  </div>
  <div class="dashboard-bottom" style="border-top:1px solid #d0d7de;">
    <div style="flex:1;padding:10px 16px;overflow-x:auto;">
      <div class="panel-title">🧬 Best Individual Lineage</div>
      <div id="best-lineage"></div>
    </div>
  </div>
  <div class="dashboard-bottom">
    <div class="dashboard-bottom-col" style="flex:2;">
      <div class="panel-title">
        📋 Evolution Overview
        <select id="overview-select" onchange="renderOverview()"></select>
      </div>
      <div class="panel-scroll" id="overview-content" style="max-height:260px;"></div>
    </div>
    <div class="dashboard-bottom-col meta">
      <div class="panel-title">
        🔍 Web Search
        <select id="ws-select" onchange="renderWebSearch()"></select>
      </div>
      <div class="panel-scroll" id="ws-content"></div>
    </div>
  </div>
  {_wiki_graph_section(wiki_graph_html_content)}
</div>

<div class="legend">
  <div class="legend-item"><div class="legend-dot unchanged"></div> Unchanged</div>
  <div class="legend-item"><div class="legend-dot added"></div> Added</div>
  <div class="legend-item"><div class="legend-dot modified"></div> Modified</div>
  <div class="legend-item"><div class="legend-dot removed"></div> Removed</div>
</div>

<div class="controls">
  <button onclick="expandAll()" title="Expand all generations">Expand All</button>
  <button onclick="collapseAll()" title="Collapse all generations">Collapse All</button>
  <button onclick="showChangesOnly()" title="Show only generations with structural changes">Changes Only</button>
  <button onclick="showAll()" title="Show all generations">Show All</button>
</div>

<div id="generations"></div>

<script>
const DATA = {data_json};
const STATS = {stats_json};
const OVERVIEW = {overview_json};
const OTHER_RUNS = {other_runs_json};
const WEB_SEARCH = {web_search_json};
const LOWER_IS_BETTER = {lower_is_better_json};
const COMPARE_COLORS = ['#dc2626','#2563eb','#d97706','#7c3aed','#0891b2','#be185d','#65a30d','#ea580c','#4f46e5','#059669'];
const selectedCompareRuns = new Set();

// Initialize compare selector
(function initCompare() {{
  if (OTHER_RUNS.length === 0) return;
  document.getElementById('compare-selector').style.display = 'block';
  const dropdown = document.getElementById('compare-dropdown');
  OTHER_RUNS.forEach((run, i) => {{
    const label = run.label.replace(/^run_/, '').substring(0, 28);
    const color = COMPARE_COLORS[i % COMPARE_COLORS.length];
    const item = document.createElement('label');
    item.style.cssText = 'display:flex;align-items:center;gap:6px;padding:5px 12px;cursor:pointer;font-size:11px;white-space:nowrap;';
    item.onmouseenter = () => item.style.background = '#f6f8fa';
    item.onmouseleave = () => item.style.background = '';
    item.innerHTML = `<input type="checkbox" data-idx="${{i}}" style="accent-color:${{color}};margin:0;"><span style="width:8px;height:8px;border-radius:50%;background:${{color}};flex-shrink:0;"></span><span>${{label}}</span>`;
    item.querySelector('input').addEventListener('change', function() {{
      if (this.checked) selectedCompareRuns.add(i);
      else selectedCompareRuns.delete(i);
      updateCompareBtn();
      renderScoreChart();
    }});
    dropdown.appendChild(item);
  }});
}})();

function toggleCompareDropdown() {{
  const dd = document.getElementById('compare-dropdown');
  dd.style.display = dd.style.display === 'none' ? 'block' : 'none';
}}
document.addEventListener('click', function(e) {{
  const sel = document.getElementById('compare-selector');
  if (sel && !sel.contains(e.target)) {{
    document.getElementById('compare-dropdown').style.display = 'none';
  }}
}});
function updateCompareBtn() {{
  const btn = document.getElementById('compare-btn');
  const n = selectedCompareRuns.size;
  btn.textContent = n > 0 ? `⊕ Compare (${{n}})` : '⊕ Compare';
  btn.style.background = n > 0 ? '#ddf4ff' : '#fff';
  btn.style.borderColor = n > 0 ? '#80ccff' : '#d0d7de';
  btn.style.color = n > 0 ? '#0969da' : '#656d76';
}}

function escapeHtml(text) {{
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}}

function layoutDAG(nodes) {{
  // Topological sort + layer assignment
  const nameToNode = {{}};
  nodes.forEach(n => nameToNode[n.name] = n);

  // Find all referenced names (including graph inputs)
  const allNames = new Set(nodes.map(n => n.name));
  const graphInputs = new Set();
  nodes.forEach(n => {{
    n.input_sources.forEach(src => {{
      if (!allNames.has(src)) graphInputs.add(src);
    }});
  }});

  // Compute layers via longest-path from inputs
  const layers = {{}};
  graphInputs.forEach(inp => layers[inp] = 0);

  function getLayer(name) {{
    if (layers[name] !== undefined) return layers[name];
    const node = nameToNode[name];
    if (!node) return 0;
    let maxParentLayer = -1;
    node.input_sources.forEach(src => {{
      maxParentLayer = Math.max(maxParentLayer, getLayer(src));
    }});
    layers[name] = maxParentLayer + 1;
    return layers[name];
  }}

  nodes.forEach(n => getLayer(n.name));

  // Group by layer
  const layerGroups = {{}};
  const maxLayer = Math.max(...Object.values(layers), 0);

  // Add graph inputs as layer 0
  graphInputs.forEach(inp => {{
    if (!layerGroups[0]) layerGroups[0] = [];
    layerGroups[0].push({{ name: inp, class: 'INPUT', status: 'input', input_sources: [] }});
  }});

  nodes.forEach(n => {{
    const layer = layers[n.name] || 0;
    if (!layerGroups[layer]) layerGroups[layer] = [];
    layerGroups[layer].push(n);
  }});

  return {{ layerGroups, maxLayer, layers, graphInputs }};
}}

function renderDAG(nodes, containerId) {{
  const {{ layerGroups, maxLayer, layers, graphInputs }} = layoutDAG(nodes);

  const nodeW = 140, nodeH = 44, layerGap = 70, nodeGap = 16;
  const padX = 20, padY = 20;

  // Calculate dimensions
  let maxNodesInLayer = 0;
  for (let l = 0; l <= maxLayer; l++) {{
    const count = (layerGroups[l] || []).length;
    if (count > maxNodesInLayer) maxNodesInLayer = count;
  }}

  const svgW = Math.max((maxLayer + 1) * (nodeW + layerGap) + padX * 2, 400);
  const svgH = Math.max(maxNodesInLayer * (nodeH + nodeGap) + padY * 2, 100);

  // Position nodes
  const positions = {{}};
  for (let l = 0; l <= maxLayer; l++) {{
    const group = layerGroups[l] || [];
    const totalH = group.length * nodeH + (group.length - 1) * nodeGap;
    const startY = (svgH - totalH) / 2;
    group.forEach((n, i) => {{
      positions[n.name] = {{
        x: padX + l * (nodeW + layerGap),
        y: startY + i * (nodeH + nodeGap),
      }};
    }});
  }}

  // Build SVG
  let svg = `<svg class="dag" viewBox="0 0 ${{svgW}} ${{svgH}}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<defs><marker id="arrowhead" markerWidth="8" markerHeight="6" refX="8" refY="3" orient="auto">`;
  svg += `<polygon points="0 0, 8 3, 0 6" fill="#afb8c1"/></marker></defs>`;

  // Draw edges
  const allNodeNames = new Set(nodes.map(n => n.name));
  nodes.forEach(n => {{
    const target = positions[n.name];
    if (!target) return;
    n.input_sources.forEach(src => {{
      const source = positions[src];
      if (!source) return;
      const isInput = graphInputs.has(src);
      const cls = isInput ? 'edge input-edge' : 'edge';
      const x1 = source.x + nodeW;
      const y1 = source.y + nodeH / 2;
      const x2 = target.x;
      const y2 = target.y + nodeH / 2;
      const cx1 = x1 + (x2 - x1) * 0.4;
      const cx2 = x2 - (x2 - x1) * 0.4;
      svg += `<path class="${{cls}}" d="M${{x1}},${{y1}} C${{cx1}},${{y1}} ${{cx2}},${{y2}} ${{x2}},${{y2}}"/>`;
    }});
  }});

  // Draw nodes (including graph inputs)
  for (let l = 0; l <= maxLayer; l++) {{
    (layerGroups[l] || []).forEach(n => {{
      const pos = positions[n.name];
      if (!pos) return;
      const isInput = graphInputs.has(n.name);
      const status = isInput ? 'unchanged' : (n.status || 'unchanged');
      const displayClass = isInput ? 'INPUT' : n.class;
      const rectStyle = isInput ? 'fill:#f6f8fa;stroke:#afb8c1;stroke-dasharray:3,2' : '';

      svg += `<g>`;
      if (isInput) {{
        svg += `<rect class="node-rect unchanged" x="${{pos.x}}" y="${{pos.y}}" width="${{nodeW}}" height="${{nodeH}}" style="${{rectStyle}}"/>`;
      }} else {{
        svg += `<rect class="node-rect ${{status}}" x="${{pos.x}}" y="${{pos.y}}" width="${{nodeW}}" height="${{nodeH}}"/>`;
      }}
      // Truncate long names
      let displayName = n.name.length > 18 ? n.name.substring(0, 16) + '..' : n.name;
      svg += `<text class="node-name" x="${{pos.x + nodeW/2}}" y="${{pos.y + 18}}" text-anchor="middle">${{escapeHtml(displayName)}}</text>`;
      svg += `<text class="node-class" x="${{pos.x + nodeW/2}}" y="${{pos.y + 33}}" text-anchor="middle">${{escapeHtml(displayClass)}}</text>`;
      svg += `</g>`;
    }});
  }}

  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}}

function renderGenerations() {{
  const container = document.getElementById('generations');
  const validScores = DATA.filter(d => d.score > 0).map(d => d.score);
  const bestScore = LOWER_IS_BETTER ? Math.min(...validScores) : Math.max(...validScores);

  DATA.forEach((gen, idx) => {{
    const isBest = gen.score === bestScore && gen.score > 0;
    const card = document.createElement('div');
    card.className = 'gen-card' + (isBest ? ' best' : '');
    card.id = 'gen-' + gen.generation;

    const hasChanges = gen.nodes.some(n => n.status !== 'unchanged') || gen.removed_nodes.length > 0;

    // Header
    const scoreClass = gen.score > 0 ? 'positive' : 'zero';
    const starHtml = isBest ? '<span class="star">⭐</span>' : '';
    const patchClass = gen.patch_type || 'seed';

    const parentLabel = gen.parent !== null && gen.parent !== undefined
      ? `← Gen ${{gen.parent}}`
      : '(seed)';

    let header = `<div class="gen-header" onclick="toggleCard(this.parentElement)">`;
    header += `<div class="gen-title">`;
    header += `<span class="gen-num">Gen ${{gen.generation}}</span>`;
    header += `<span class="parent-label">${{parentLabel}}</span>`;
    header += `<span class="patch-badge ${{patchClass}}">${{gen.patch_type || 'seed'}}</span>`;
    header += `<span class="gen-score ${{scoreClass}}">${{gen.score.toFixed(2)}}${{starHtml}}</span>`;
    header += `<span class="algo-name">${{escapeHtml(gen.algorithm_name)}}</span>`;
    header += `</div>`;

    // Compact diff summary in header
    if (hasChanges) {{
      const added = gen.nodes.filter(n => n.status === 'added').length;
      const modified = gen.nodes.filter(n => n.status === 'modified').length;
      const removed = gen.removed_nodes.length;
      let diffParts = [];
      if (added) diffParts.push(`<span style="color:#1a7f37">+${{added}}</span>`);
      if (removed) diffParts.push(`<span style="color:#cf222e">-${{removed}}</span>`);
      if (modified) diffParts.push(`<span style="color:#9a6700">~${{modified}}</span>`);
      header += `<div style="font-size:11px;color:#656d76">${{diffParts.join(' ')}}</div>`;
    }}
    header += `</div>`;

    // Body
    let body = `<div class="gen-body">`;

    // Description
    if (gen.description) {{
      body += `<div class="insight-box" style="background:#f0f7ff;border-left:3px solid #54aeff;">`;
      body += `<strong style="color:#0550ae">Description:</strong> ${{escapeHtml(gen.description)}}`;
      body += `</div>`;
    }}

    // Core insight
    if (gen.core_insight) {{
      const insightClass = gen.insight_changed ? 'changed' : '';
      body += `<div class="insight-box ${{insightClass}}">`;
      body += `<strong style="color:#0969da">Core Insight:</strong> ${{escapeHtml(gen.core_insight)}}`;
      body += `</div>`;
    }}

    // Innovations
    if (gen.innovations.length > 0 || gen.removed_innovations.length > 0) {{
      body += `<div class="innovations">`;
      gen.innovations.forEach(inn => {{
        const isNew = gen.new_innovations.includes(inn);
        const cls = isNew ? 'innovation-tag new' : 'innovation-tag';
        body += `<span class="${{cls}}">${{isNew ? '+ ' : ''}}${{escapeHtml(inn)}}</span>`;
      }});
      gen.removed_innovations.forEach(inn => {{
        body += `<span class="innovation-tag removed">- ${{escapeHtml(inn)}}</span>`;
      }});
      body += `</div>`;
    }}

    // DAG
    const dagId = 'dag-' + gen.generation;
    body += `<div class="graph-container" id="${{dagId}}"></div>`;

    // Diff summary
    if (hasChanges) {{
      body += `<div class="diff-summary">`;
      gen.nodes.filter(n => n.status === 'added').forEach(n => {{
        body += `<span class="diff-item added">+ ${{n.name}} (${{n.class}})</span>`;
      }});
      gen.removed_nodes.forEach(n => {{
        body += `<span class="diff-item removed">- ${{n.name}}</span>`;
      }});
      gen.nodes.filter(n => n.status === 'modified').forEach(n => {{
        body += `<span class="diff-item modified">~ ${{n.name}} (${{n.class}})</span>`;
      }});
      body += `</div>`;
    }}

    body += `</div>`;
    card.innerHTML = header + body;
    container.appendChild(card);

    // Render DAG when expanded
    card._dagRendered = false;
    card._dagId = dagId;
    card._nodes = gen.nodes;
  }});
}}

function toggleCard(card) {{
  card.classList.toggle('expanded');
  if (card.classList.contains('expanded') && !card._dagRendered) {{
    renderDAG(card._nodes, card._dagId);
    card._dagRendered = true;
  }}
}}

function toggleWikiGraph() {{
  const container = document.getElementById('wiki-graph-container');
  const icon = document.getElementById('wiki-toggle-icon');
  if (!container) return;
  if (container.style.display === 'none') {{
    container.style.display = 'block';
    icon.textContent = '▼';
    // Lazy-load iframe on first expand so sigma.js gets correct dimensions
    const iframe = container.querySelector('iframe');
    if (iframe && !iframe.src && iframe.dataset.src) {{
      iframe.src = iframe.dataset.src;
    }}
  }} else {{
    container.style.display = 'none';
    icon.textContent = '▶';
  }}
}}

function expandAll() {{
  document.querySelectorAll('.gen-card').forEach(card => {{
    card.classList.add('expanded');
    if (!card._dagRendered) {{
      renderDAG(card._nodes, card._dagId);
      card._dagRendered = true;
    }}
  }});
}}

function collapseAll() {{
  document.querySelectorAll('.gen-card').forEach(card => {{
    card.classList.remove('expanded');
  }});
}}

function showChangesOnly() {{
  document.querySelectorAll('.gen-card').forEach(card => {{
    const gen = DATA.find(d => 'gen-' + d.generation === card.id);
    if (!gen) return;
    const hasChanges = gen.nodes.some(n => n.status !== 'unchanged') || gen.removed_nodes.length > 0;
    card.style.display = hasChanges || gen.generation === 0 ? '' : 'none';
  }});
}}

function showAll() {{
  document.querySelectorAll('.gen-card').forEach(card => {{
    card.style.display = '';
  }});
}}

renderGenerations();
renderDashboard();

/* ── Dashboard rendering ── */
function renderDashboard() {{
  const panel = document.getElementById('stats-panel');
  const rateColor = STATS.success_rate >= 70 ? 'green' : STATS.success_rate >= 40 ? 'amber' : 'red';

  let html = '';
  html += `<div class="stat-section-title">Evaluations</div>`;
  html += statRow('Total', STATS.total, 'blue');
  html += statRow('Successful', STATS.successful, 'green');
  html += statRow('Failed', STATS.failed, 'red');
  html += statRow('Success Rate', STATS.success_rate + '%', rateColor);
  html += `<div class="stat-divider"></div>`;
  html += `<div class="stat-section-title">Scores</div>`;
  html += statRow('Average', STATS.avg_score.toFixed(2), 'amber');
  html += statRow('Best', STATS.best_score.toFixed(2), 'green');
  html += statRow('Worst', STATS.worst_score.toFixed(2), 'red');
  html += statRow('Best Gen', 'Gen ' + STATS.best_generation, 'blue');
  panel.innerHTML = html;

  // Milestones
  const msContainer = document.getElementById('milestones');
  let msHtml = '';
  STATS.milestones.forEach(m => {{
    const isBest = m.generation === STATS.best_generation;
    const isInitial = m.is_initial;
    const cls = isBest ? 'milestone-tag best' : isInitial ? 'milestone-tag initial' : 'milestone-tag';
    const icon = isInitial ? '🌱' : '🔥';
    const pctText = isInitial ? 'initial' : '+' + m.improvement_pct.toFixed(1) + '%';
    const star = isBest ? ' ⭐' : '';
    msHtml += `<span class="${{cls}}">`;
    msHtml += `${{icon}} <span class="ms-gen">Gen ${{m.generation}}</span> `;
    msHtml += `<span class="ms-score">${{m.score.toFixed(2)}}</span> `;
    msHtml += `<span class="ms-pct">(${{pctText}})</span>${{star}}`;
    msHtml += `</span>`;
  }});
  msContainer.innerHTML = msHtml;

  // Best lineage (second row)
  renderBestLineage();

  // Evolution log (right column)
  renderEvolutionLog();

  // Bottom panels
  renderOverviewSelect();
  renderWebSearchSelect();

  // Render chart
  renderScoreChart();
}}

function renderBestLineage() {{
  const container = document.getElementById('best-lineage');
  if (DATA.length === 0) return;

  // Build gen lookup
  const genMap = {{}};
  DATA.forEach(d => genMap[d.generation] = d);

  // Find best generation
  const bestGen = STATS.best_generation;
  const bestEntry = genMap[bestGen];
  if (!bestEntry) {{ container.innerHTML = '<div class="meta-empty">No lineage data</div>'; return; }}

  // Trace parent chain from best back to gen 0
  const chain = [];
  let current = bestEntry;
  const visited = new Set();
  while (current && !visited.has(current.generation)) {{
    visited.add(current.generation);
    chain.unshift(current);
    if (current.parent === null || current.parent === undefined) break;
    current = genMap[current.parent];
  }}

  if (chain.length < 1) {{ container.innerHTML = '<div class="meta-empty">No lineage data</div>'; return; }}

  // Render horizontal lineage cards
  let html = '<div style="display:flex;gap:0;align-items:stretch;overflow-x:auto;padding-bottom:4px;">';
  chain.forEach((entry, i) => {{
    const isBest = entry.generation === bestGen;
    const isFirst = i === 0;
    const prevScore = i > 0 ? chain[i - 1].score : 0;
    const improvement = i > 0 ? entry.score - prevScore : 0;
    const improvPct = prevScore > 0 ? ((improvement / prevScore) * 100).toFixed(1) : '0.0';
    const algoName = entry.algorithm_name || 'seed';
    const truncAlgo = algoName.length > 22 ? algoName.substring(0, 20) + '..' : algoName;
    const insight = entry.core_insight || '';
    const truncInsight = insight.length > 80 ? insight.substring(0, 78) + '..' : insight;
    const desc = entry.description || '';
    const truncDesc = desc.length > 60 ? desc.substring(0, 58) + '..' : desc;
    const patchType = entry.patch_type || 'seed';

    // Arrow between cards
    if (i > 0) {{
      html += '<div style="display:flex;align-items:center;flex-shrink:0;">';
      html += '<span style="color:#afb8c1;font-size:16px;padding:0 2px;">→</span>';
      html += '</div>';
    }}

    // Card
    const borderColor = isBest ? '#bf8700' : isFirst ? '#0969da' : '#d0d7de';
    const bgColor = isBest ? '#fffbeb' : isFirst ? '#f0f7ff' : '#fff';
    const improvColor = improvement > 0 ? '#1a7f37' : improvement < 0 ? '#cf222e' : '#656d76';

    html += `<div style="flex-shrink:0;width:180px;background:${{bgColor}};border:1.5px solid ${{borderColor}};border-radius:8px;padding:8px 10px;cursor:pointer;transition:box-shadow 0.15s;" onclick="document.getElementById('gen-${{entry.generation}}')?.scrollIntoView({{behavior:'smooth',block:'center'}})" onmouseenter="this.style.boxShadow='0 2px 8px rgba(0,0,0,0.1)'" onmouseleave="this.style.boxShadow='none'">`;

    // Header: Gen + Score
    html += '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">';
    html += `<span style="font-size:13px;font-weight:700;color:#0969da;">Gen ${{entry.generation}}</span>`;
    html += `<span style="font-size:13px;font-weight:700;color:#1a7f37;">${{entry.score.toFixed(2)}}</span>`;
    html += '</div>';

    // Improvement badge
    if (i > 0) {{
      html += `<div style="font-size:10px;color:${{improvColor}};margin-bottom:4px;">`;
      html += improvement >= 0 ? `↑ +${{improvement.toFixed(2)}} (+${{improvPct}}%)` : `↓ ${{improvement.toFixed(2)}} (${{improvPct}}%)`;
      html += '</div>';
    }} else {{
      html += '<div style="font-size:10px;color:#0969da;margin-bottom:4px;">🌱 initial seed</div>';
    }}

    // Patch type + algo name
    const patchColors = {{ full: '#dafbe1;color:#1a7f37', diff: '#fff8c5;color:#9a6700', cross: '#ddf4ff;color:#0969da', seed: '#fbefff;color:#8250df' }};
    const patchStyle = patchColors[patchType] || patchColors.seed;
    html += '<div style="display:flex;align-items:center;gap:4px;margin-bottom:4px;">';
    html += `<span style="font-size:9px;padding:1px 6px;border-radius:8px;background:${{patchStyle.split(';')[0]}};${{patchStyle}}">${{patchType}}</span>`;
    html += `<span style="font-size:10px;color:#1f2328;font-weight:500;" title="${{escapeHtml(algoName)}}">${{escapeHtml(truncAlgo)}}</span>`;
    html += '</div>';

    // Description
    if (truncDesc) {{
      html += `<div style="font-size:9px;color:#0550ae;line-height:1.4;border-top:1px solid #eaeef2;padding-top:4px;" title="${{escapeHtml(desc)}}">${{escapeHtml(truncDesc)}}</div>`;
    }}

    // Core insight
    if (truncInsight) {{
      html += `<div style="font-size:9px;color:#656d76;line-height:1.4;${{truncDesc ? '' : 'border-top:1px solid #eaeef2;padding-top:4px;'}}" title="${{escapeHtml(insight)}}">${{escapeHtml(truncInsight)}}</div>`;
    }}

    if (isBest) html += '<div style="text-align:center;margin-top:4px;">⭐</div>';
    html += '</div>';
  }});
  html += '</div>';
  container.innerHTML = html;
}}

function statRow(label, value, colorClass) {{
  return `<div class="stat-row"><span class="stat-label">${{label}}</span><span class="stat-value ${{colorClass}}">${{value}}</span></div>`;
}}

function renderEvolutionLog() {{
  const container = document.getElementById('evolution-log');
  const logEntries = STATS.evolution_log || [];
  if (logEntries.length === 0) {{ container.innerHTML = '<div style="color:#656d76;font-size:11px">No data</div>'; return; }}
  const entries = logEntries.slice(-50).reverse();
  let html = '';
  entries.forEach(entry => {{
    const scoreClass = entry.score > 0 ? 'positive' : 'zero';
    const scoreText = entry.score > 0 ? entry.score.toFixed(2) : 'failed';
    const algoName = entry.algorithm_name || '?';
    const truncName = algoName.length > 24 ? algoName.substring(0, 22) + '..' : algoName;
    html += `<div class="log-entry">`;
    html += `<div class="log-status ${{entry.status}}"></div>`;
    html += `<span class="log-gen">G${{entry.generation}}</span>`;
    html += `<span class="log-patch">${{entry.patch_type || 'seed'}}</span>`;
    html += `<span class="log-score ${{scoreClass}}">${{scoreText}}</span>`;
    html += `<span class="log-name" title="${{escapeHtml(algoName)}}">${{escapeHtml(truncName)}}</span>`;
    html += `</div>`;
  }});
  container.innerHTML = html;
}}

function renderOverviewSelect() {{
  const select = document.getElementById('overview-select');
  const keys = Object.keys(OVERVIEW);
  if (keys.length === 0) {{
    select.style.display = 'none';
    document.getElementById('overview-content').innerHTML = '<div class="meta-empty">No overview data available</div>';
    return;
  }}
  // Sort by generation number descending (Latest always first)
  keys.sort((a, b) => {{
    if (a === 'Latest') return -1;
    if (b === 'Latest') return 1;
    const numA = parseInt(a.replace(/\\D/g, '')) || 0;
    const numB = parseInt(b.replace(/\\D/g, '')) || 0;
    return numB - numA;
  }});
  let optionsHtml = '';
  keys.forEach((key, i) => {{
    optionsHtml += `<option value="${{key}}"${{i === 0 ? ' selected' : ''}}>${{key}}</option>`;
  }});
  select.innerHTML = optionsHtml;
  renderOverview();
}}

function renderOverview() {{
  const select = document.getElementById('overview-select');
  const container = document.getElementById('overview-content');
  const key = select.value;
  const content = OVERVIEW[key];
  if (!content) {{
    container.innerHTML = '<div class="meta-empty">Select a version</div>';
    return;
  }}
  // Markdown rendering: bold, headers, tables, horizontal rules, lists
  let rendered = escapeHtml(content);
  // Bold
  rendered = rendered.replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>');
  // Headers
  rendered = rendered.replace(/^#### (.+)$/gm, '<div style="font-weight:700;color:#1f2328;margin:6px 0 3px;font-size:11px">$1</div>');
  rendered = rendered.replace(/^### (.+)$/gm, '<div style="font-weight:700;color:#0969da;margin:8px 0 4px;font-size:12px">$1</div>');
  rendered = rendered.replace(/^## (.+)$/gm, '<div style="font-weight:700;color:#0969da;margin:10px 0 4px;font-size:13px">$1</div>');
  rendered = rendered.replace(/^# (.+)$/gm, '<div style="font-weight:700;color:#1f2328;margin:12px 0 6px;font-size:14px">$1</div>');
  // Horizontal rules
  rendered = rendered.replace(/^---$/gm, '<hr style="border:none;border-top:1px solid #eaeef2;margin:8px 0">');
  // Table rows (simple: | col | col |)
  rendered = rendered.replace(/^\\|(.+)\\|$/gm, function(match, inner) {{
    const cells = inner.split('|').map(c => c.trim());
    const isHeader = cells.every(c => /^[-:]+$/.test(c));
    if (isHeader) return '';
    const tag = 'td';
    const cellsHtml = cells.map(c => `<${{tag}} style="padding:2px 6px;border:1px solid #eaeef2;font-size:10px">${{c}}</${{tag}}>`).join('');
    return `<tr>${{cellsHtml}}</tr>`;
  }});
  // Wrap consecutive <tr> in <table>
  rendered = rendered.replace(/((?:<tr>.*?<\\/tr>\\s*)+)/g, '<table style="border-collapse:collapse;margin:4px 0;width:100%">$1</table>');
  // Wiki links [[page_name]]
  rendered = rendered.replace(/\\[\\[(.+?)\\]\\]/g, '<code style="background:#ddf4ff;color:#0969da;padding:1px 4px;border-radius:3px;font-size:10px">$1</code>');
  container.innerHTML = `<div class="meta-content" style="font-size:11px;line-height:1.5;">${{rendered}}</div>`;
}}

function renderWebSearchSelect() {{
  const select = document.getElementById('ws-select');
  const keys = Object.keys(WEB_SEARCH);
  if (keys.length === 0) {{
    select.style.display = 'none';
    document.getElementById('ws-content').innerHTML = '<div class="meta-empty">No web search data</div>';
    return;
  }}
  keys.sort((a, b) => {{
    const numA = parseInt(a.replace(/\\D/g, '')) || 0;
    const numB = parseInt(b.replace(/\\D/g, '')) || 0;
    return numB - numA;
  }});
  let optionsHtml = '';
  keys.forEach((key, i) => {{
    optionsHtml += `<option value="${{key}}"${{i === 0 ? ' selected' : ''}}>${{key}}</option>`;
  }});
  select.innerHTML = optionsHtml;
  renderWebSearch();
}}

function renderWebSearch() {{
  const select = document.getElementById('ws-select');
  const container = document.getElementById('ws-content');
  const key = select.value;
  const data = WEB_SEARCH[key];
  if (!data) {{
    container.innerHTML = '<div class="meta-empty">Select a generation</div>';
    return;
  }}
  let html = '';
  if (data.directions) {{
    html += '<div style="font-weight:700;color:#0969da;font-size:11px;margin-bottom:6px;">📌 Exploration Directions</div>';
    const dirs = data.directions.split(/---\\s*Direction\\s*\\d+\\s*---/).filter(d => d.trim());
    dirs.forEach((dir, i) => {{
      html += `<div style="background:#f0fdf4;border-left:3px solid #1a7f37;padding:6px 10px;margin-bottom:6px;border-radius:0 4px 4px 0;font-size:11px;line-height:1.5;">${{escapeHtml(dir.trim())}}</div>`;
    }});
  }}
  if (data.papers) {{
    html += '<div style="font-weight:700;color:#0969da;font-size:11px;margin:8px 0 6px;">📄 Retrieved Papers</div>';
    const papers = data.papers.split(/---\\s*Paper\\s*\\d+\\s*---/).filter(p => p.trim());
    papers.forEach(paper => {{
      const lines = paper.trim().split('\\n');
      let title = '', authors = '', year = '', url = '', abstract = '';
      lines.forEach(line => {{
        if (line.startsWith('Title:')) title = line.substring(6).trim();
        else if (line.startsWith('Authors:')) authors = line.substring(8).trim();
        else if (line.startsWith('Year:')) year = line.substring(5).trim();
        else if (line.startsWith('URL:')) url = line.substring(4).trim();
        else if (line.startsWith('Abstract:')) abstract = line.substring(9).trim();
      }});
      html += '<div style="border:1px solid #eaeef2;border-radius:6px;padding:8px 10px;margin-bottom:6px;font-size:11px;">';
      html += `<div style="font-weight:600;color:#1f2328;margin-bottom:2px;">${{escapeHtml(title)}}</div>`;
      html += `<div style="color:#656d76;font-size:10px;">${{escapeHtml(authors)}} · ${{escapeHtml(year)}}</div>`;
      if (url) html += `<div style="font-size:10px;margin-top:2px;"><a href="${{escapeHtml(url)}}" target="_blank" style="color:#0969da;text-decoration:none;">${{escapeHtml(url)}}</a></div>`;
      if (abstract) {{
        const truncAbstract = abstract.length > 200 ? abstract.substring(0, 198) + '...' : abstract;
        html += `<div style="color:#656d76;font-size:10px;margin-top:4px;line-height:1.4;" title="${{escapeHtml(abstract)}}">${{escapeHtml(truncAbstract)}}</div>`;
      }}
      html += '</div>';
    }});
  }}
  if (!html) html = '<div class="meta-empty">No data for this generation</div>';
  container.innerHTML = html;
}}

function renderScoreChart() {{
  const canvas = document.getElementById('score-chart');
  const container = canvas.parentElement;
  const dpr = window.devicePixelRatio || 1;
  const rect = container.getBoundingClientRect();
  const width = rect.width || 400;
  const height = rect.height || 140;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
  const ctx = canvas.getContext('2d');
  ctx.scale(dpr, dpr);

  const allScores = STATS.all_scores;
  if (allScores.length === 0) return;

  // Cumulative best
  let cumulativeBest = [];
  let currentBest = LOWER_IS_BETTER ? Infinity : 0;
  allScores.forEach(s => {{
    const isNewBest = LOWER_IS_BETTER ? (s.score > 0 && s.score < currentBest) : (s.score > currentBest);
    if (isNewBest) currentBest = s.score;
    cumulativeBest.push({{ generation: s.generation, score: currentBest }});
  }});

  const generations = allScores.map(s => s.generation);
  const minGen = Math.min(...generations);
  const maxGen = Math.max(...generations);

  // Y-axis: tight range around cumulative best values + selected comparison runs
  const bestValues = cumulativeBest.map(s => s.score);
  selectedCompareRuns.forEach(idx => {{
    const run = OTHER_RUNS[idx];
    if (!run || !run.generations) return;
    let otherBest = LOWER_IS_BETTER ? Infinity : 0;
    run.generations.forEach(g => {{
      const isNewBest = LOWER_IS_BETTER ? (g.score > 0 && g.score < otherBest) : (g.score > otherBest);
      if (isNewBest) otherBest = g.score;
      if (otherBest !== Infinity) bestValues.push(otherBest);
    }});
  }});
  const yMin = Math.min(...bestValues) * 0.995;
  const yMax = Math.max(...bestValues) * 1.005;

  const padLeft = 52, padTop = 12, padBottom = 24;
  // Expand right padding when comparison legend is shown to avoid truncation
  let padRight = 14;
  if (selectedCompareRuns.size > 0) {{
    let maxLabelW = 0;
    selectedCompareRuns.forEach(idx => {{
      const run = OTHER_RUNS[idx];
      if (!run || !run.generations) return;
      let otherBest = LOWER_IS_BETTER ? Infinity : 0;
      run.generations.forEach(g => {{
        const isNewBest = LOWER_IS_BETTER ? (g.score > 0 && g.score < otherBest) : (g.score > otherBest);
        if (isNewBest) otherBest = g.score;
      }});
      const shortLabel = run.label.replace(/^run_/, '').substring(0, 20);
      const labelText = shortLabel + ': ' + (otherBest === Infinity ? '–' : otherBest.toFixed(2));
      ctx.font = 'bold 9px -apple-system, sans-serif';
      const w = ctx.measureText(labelText).width + 24;
      if (w > maxLabelW) maxLabelW = w;
    }});
    padRight = Math.max(14, maxLabelW + 6);
  }}
  const chartW = width - padLeft - padRight;
  const chartH = height - padTop - padBottom;

  function xPos(gen) {{ return padLeft + (gen - minGen) / Math.max(maxGen - minGen, 1) * chartW; }}
  function yPos(score) {{
    const clamped = Math.max(yMin, Math.min(yMax, score));
    return padTop + chartH - (clamped - yMin) / Math.max(yMax - yMin, 0.01) * chartH;
  }}

  // White background
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, width, height);

  // Grid
  ctx.strokeStyle = '#eaeef2';
  ctx.lineWidth = 0.5;
  const gridLines = 4;
  for (let i = 0; i <= gridLines; i++) {{
    const y = padTop + (chartH / gridLines) * i;
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(width - padRight, y);
    ctx.stroke();
    const val = yMax - (yMax - yMin) * (i / gridLines);
    ctx.fillStyle = '#8c959f';
    ctx.font = '9px -apple-system, sans-serif';
    ctx.textAlign = 'right';
    ctx.fillText(val.toFixed(1), padLeft - 6, y + 3);
  }}

  // X-axis labels
  ctx.fillStyle = '#8c959f';
  ctx.font = '9px -apple-system, sans-serif';
  ctx.textAlign = 'center';
  const xStep = Math.max(1, Math.floor(allScores.length / 6));
  for (let i = 0; i < allScores.length; i += xStep) {{
    const gen = allScores[i].generation;
    ctx.fillText('G' + gen, xPos(gen), height - 6);
  }}
  const lastGen = allScores[allScores.length - 1].generation;
  ctx.fillText('G' + lastGen, xPos(lastGen), height - 6);

  // Cumulative best line
  ctx.beginPath();
  ctx.strokeStyle = '#1a7f37';
  ctx.lineWidth = 2;
  ctx.lineJoin = 'round';
  let started = false;
  cumulativeBest.forEach(s => {{
    const x = xPos(s.generation), y = yPos(s.score);
    if (!started) {{ ctx.moveTo(x, y); started = true; }}
    else {{ ctx.lineTo(x, y); }}
  }});
  ctx.stroke();

  // Gradient fill
  const gradient = ctx.createLinearGradient(0, padTop, 0, padTop + chartH);
  gradient.addColorStop(0, 'rgba(26, 127, 55, 0.06)');
  gradient.addColorStop(1, 'rgba(26, 127, 55, 0.0)');
  ctx.lineTo(xPos(cumulativeBest[cumulativeBest.length - 1].generation), padTop + chartH);
  ctx.lineTo(xPos(cumulativeBest[0].generation), padTop + chartH);
  ctx.closePath();
  ctx.fillStyle = gradient;
  ctx.fill();

  // Milestone dots
  STATS.milestones.forEach(m => {{
    const x = xPos(m.generation), y = yPos(m.score);
    const isBest = m.generation === STATS.best_generation;
    if (isBest) {{
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(191, 135, 0, 0.12)';
      ctx.fill();
    }}
    ctx.beginPath();
    ctx.arc(x, y, isBest ? 4 : 3, 0, Math.PI * 2);
    ctx.fillStyle = isBest ? '#bf8700' : '#1a7f37';
    ctx.fill();
    ctx.strokeStyle = '#fff';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    if (m.is_initial || isBest) {{
      ctx.fillStyle = isBest ? '#bf8700' : '#656d76';
      ctx.font = (isBest ? 'bold ' : '') + '9px -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(m.score.toFixed(1), x, y - 8);
    }}
  }});

  // ── Overlay selected comparison runs ──
  selectedCompareRuns.forEach(idx => {{
    const run = OTHER_RUNS[idx];
    if (!run || !run.generations || run.generations.length === 0) return;
    const color = COMPARE_COLORS[idx % COMPARE_COLORS.length];

    // Compute best-so-far for this run
    let otherBest = LOWER_IS_BETTER ? Infinity : 0;
    const otherCurve = run.generations.map(g => {{
      const isNewBest = LOWER_IS_BETTER ? (g.score > 0 && g.score < otherBest) : (g.score > otherBest);
      if (isNewBest) otherBest = g.score;
      return {{ generation: g.generation, best: otherBest }};
    }});

    // Draw the curve using the same coordinate system
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.globalAlpha = 0.7;
    ctx.setLineDash([6, 3]);
    let otherStarted = false;
    otherCurve.forEach(pt => {{
      const x = xPos(Math.min(pt.generation, maxGen));
      const y = yPos(pt.best);
      if (!otherStarted) {{ ctx.moveTo(x, y); otherStarted = true; }}
      else {{ ctx.lineTo(x, y); }}
    }});
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    // Small dot at endpoint
    const lastPt = otherCurve[otherCurve.length - 1];
    const lx = xPos(Math.min(lastPt.generation, maxGen));
    const ly = yPos(lastPt.best);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(lx, ly, 3, 0, Math.PI * 2);
    ctx.fill();
  }});

  // Draw comparison legend in top-right corner of chart
  if (selectedCompareRuns.size > 0) {{
    let legendY = padTop + 4;
    selectedCompareRuns.forEach(idx => {{
      const run = OTHER_RUNS[idx];
      if (!run || !run.generations) return;
      const color = COMPARE_COLORS[idx % COMPARE_COLORS.length];
      let otherBest = LOWER_IS_BETTER ? Infinity : 0;
      run.generations.forEach(g => {{
        const isNewBest = LOWER_IS_BETTER ? (g.score > 0 && g.score < otherBest) : (g.score > otherBest);
        if (isNewBest) otherBest = g.score;
      }});
      const shortLabel = run.label.replace(/^run_/, '').substring(0, 20);
      const labelText = shortLabel + ': ' + (otherBest === Infinity ? '–' : otherBest.toFixed(2));
      ctx.fillStyle = color;
      ctx.font = 'bold 9px -apple-system, sans-serif';
      ctx.textAlign = 'right';
      // Dashed line icon
      const lx = width - padRight - ctx.measureText(labelText).width - 20;
      ctx.setLineDash([4, 2]);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(lx, legendY + 4);
      ctx.lineTo(lx + 14, legendY + 4);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillText(labelText, width - padRight, legendY + 7);
      legendY += 14;
    }});
  }}
}}

// Redraw chart on resize
window.addEventListener('resize', () => {{
  clearTimeout(window._chartResizeTimer);
  window._chartResizeTimer = setTimeout(renderScoreChart, 150);
}});
</script>
</body>
</html>"""


# ============================================================================
# Main
# ============================================================================

# ============================================================================
# Multi-Run Comparison
# ============================================================================

def _load_comparison_data(
    workspace_dirs: List[str],
) -> List[Dict[str, Any]]:
    """Load score evolution data from multiple workspace directories.

    Returns a list of dicts, one per run, each containing:
    - label: short run identifier (directory name)
    - workspace_dir: full path
    - generations: list of {generation, score}
    - best_score: highest score achieved
    - best_generation: generation that achieved best score
    - total_generations: total number of generations
    """
    runs = []
    for workspace_dir in workspace_dirs:
        summary = load_summary(workspace_dir)
        if summary is None:
            print(f"⚠️  Skipping {workspace_dir}: no evolution data found")
            continue

        population = summary.get("population", [])
        if not population:
            print(f"⚠️  Skipping {workspace_dir}: empty population")
            continue

        # Extract generation/score pairs
        generations = []
        for entry in population:
            gen = entry.get("generation", 0)
            score = entry.get("score", 0)
            if score == 0:
                metrics = entry.get("metrics", {})
                score = metrics.get("combined_score", 0)
            generations.append({"generation": gen, "score": round(score, 4)})

        generations.sort(key=lambda x: x["generation"])

        # Only keep first 100 generations
        generations = generations[:100]

        # Compute best-so-far curve
        lower_is_better = _detect_lower_is_better(workspace_dir)
        best_so_far = float("inf") if lower_is_better else 0
        for gen_entry in generations:
            if _is_new_best(gen_entry["score"], best_so_far, lower_is_better):
                best_so_far = gen_entry["score"]
            gen_entry["best_so_far"] = round(best_so_far, 4)

        best_entry = _best_score_entry(generations, lower_is_better)
        label = os.path.basename(workspace_dir)

        runs.append({
            "label": label,
            "workspace_dir": workspace_dir,
            "generations": generations,
            "best_score": best_entry["score"],
            "best_generation": best_entry["generation"],
            "total_generations": len(generations),
        })

    return runs


def _find_all_workspaces() -> List[str]:
    """Find all workspace directories under workspace/.

    Returns a sorted list of full paths.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "workspace"),
        os.path.join(os.getcwd(), "workspace"),
    ]

    for workspace_root in candidates:
        if not os.path.isdir(workspace_root):
            continue
        run_dirs = sorted([
            os.path.join(workspace_root, d)
            for d in os.listdir(workspace_root)
            if d.startswith("run_") and os.path.isdir(
                os.path.join(workspace_root, d)
            )
        ])
        if run_dirs:
            return run_dirs

    return []


def _find_latest_workspace() -> Optional[str]:
    """Find the most recently created workspace under workspace/.

    Searches for directories matching the pattern run_YYYYMMDD_HHMMSS and
    returns the one with the latest timestamp.
    """
    # Try relative to script location first, then cwd
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "workspace"),
        os.path.join(os.getcwd(), "workspace"),
    ]

    for workspace_root in candidates:
        if not os.path.isdir(workspace_root):
            continue
        run_dirs = [
            d for d in os.listdir(workspace_root)
            if d.startswith("run_") and os.path.isdir(
                os.path.join(workspace_root, d)
            )
        ]
        if run_dirs:
            latest = sorted(run_dirs)[-1]
            return os.path.join(workspace_root, latest)

    return None


def main():
    parser = argparse.ArgumentParser(
        description="Blueprint Evolution Visualizer (v2)"
    )
    parser.add_argument(
        "workspace_dir",
        nargs="?",
        default=None,
        help=(
            "Path to the evolution workspace directory. "
            "If omitted, automatically uses the latest run under "
            "workspace/."
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=True,
        dest="live",
        help="Live monitoring mode — enabled by default (refreshes every 10s)",
    )
    parser.add_argument(
        "--no-live",
        action="store_false",
        dest="live",
        help="Disable live mode; print a one-shot summary and exit",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=10,
        help="Refresh interval in seconds for live mode (default: 10)",
    )
    parser.add_argument(
        "--compare",
        nargs="*",
        default=None,
        metavar="WORKSPACE",
        help=(
            "Compare multiple runs. Pass workspace directories to compare, "
            "or use without arguments to compare all runs under "
            "workspace/. "
            "Example: --compare run_A run_B run_C"
        ),
    )
    parser.add_argument(
        "--all",
        action="store_true",
        default=False,
        help=(
            "Generate/update HTML report for ALL run_* directories "
            "under workspace/. Each run gets its own "
            "graph_evolution.html independently (no cross-comparison)."
        ),
    )
    parser.add_argument(
        "--wiki-graph",
        action="store_true",
        default=False,
        help=(
            "Generate an interactive knowledge-graph visualization "
            "(sigma.js + graphology) with Blueprint DAG, Evolution "
            "Lineage, and Wiki Knowledge Graph views."
        ),
    )
    parser.add_argument(
        "--wiki-graph-gen",
        type=int,
        default=None,
        metavar="GEN",
        help=(
            "Generation number for the default Blueprint DAG view "
            "in --wiki-graph mode. Defaults to the best generation."
        ),
    )
    args = parser.parse_args()

    # ── Wiki-graph mode: generate sigma.js knowledge graph ──
    if args.wiki_graph:
        from graph_wiki_visualize import generate_wiki_graph_html

        if args.workspace_dir:
            workspace_dir = os.path.abspath(args.workspace_dir)
        else:
            latest = _find_latest_workspace()
            if latest:
                workspace_dir = os.path.abspath(latest)
                print(f"📂 Auto-detected latest workspace: {workspace_dir}")
            else:
                print("❌ No workspace directory found.")
                sys.exit(1)

        print("🔬 Generating interactive knowledge graph visualization...")
        html_path = generate_wiki_graph_html(
            workspace_dir, generation=args.wiki_graph_gen,
        )
        if html_path:
            print(f"✅ Wiki graph HTML saved: {html_path}")
        else:
            print("❌ Failed to generate wiki graph visualization.")
            sys.exit(1)
        return

    # ── All mode: generate HTML for every run_* directory independently ──
    if args.all:
        workspace_dirs = _find_all_workspaces()
        if not workspace_dirs:
            print("❌ No run_* directories found under workspace/.")
            sys.exit(1)

        print(f"📂 Found {len(workspace_dirs)} run directories")
        generated_count = 0
        skipped_count = 0

        for ws_dir in workspace_dirs:
            run_label = os.path.basename(ws_dir)

            # Generate wiki graph BEFORE graph_evolution.html so the
            # embedded wiki content is fresh
            try:
                from graph_wiki_visualize import generate_wiki_graph_html
                wiki_html = generate_wiki_graph_html(ws_dir)
                if wiki_html:
                    print(f"  📄 {run_label}: {wiki_html}")
            except Exception:
                pass

            graph_evo = extract_graph_evolution(ws_dir)

            if not graph_evo:
                skipped_count += 1
                continue

            html_path = save_graph_evolution_html(graph_evo, ws_dir)
            if html_path:
                print(f"  📄 {run_label}: {html_path}")
                generated_count += 1
            else:
                skipped_count += 1

        print(
            f"\n📊 Done: generated {generated_count} HTML files"
            f"{f', skipped {skipped_count}' if skipped_count else ''}"
        )
        return

    # ── Compare mode: regenerate HTML for all runs with cross-comparison ──
    if args.compare is not None:
        if len(args.compare) == 0:
            workspace_dirs = _find_all_workspaces()
            if not workspace_dirs:
                print("❌ No runs found under workspace/.")
                sys.exit(1)
            print(f"📂 Auto-detected {len(workspace_dirs)} runs")
        else:
            workspace_dirs = [os.path.abspath(d) for d in args.compare]

        # Load comparison data for all runs
        all_runs_data = _load_comparison_data(workspace_dirs)
        if not all_runs_data:
            print("❌ No valid runs found.")
            sys.exit(1)

        # For each run, generate HTML with other runs embedded for comparison
        generated_count = 0
        for run_data in all_runs_data:
            ws_dir = run_data["workspace_dir"]

            # Generate wiki graph BEFORE graph_evolution.html so the
            # embedded wiki content is fresh
            try:
                from graph_wiki_visualize import generate_wiki_graph_html
                generate_wiki_graph_html(ws_dir)
            except Exception:
                pass

            graph_evo = extract_graph_evolution(ws_dir)
            if not graph_evo:
                print(f"  ⚠️  Skipping {run_data['label']}: no graph evolution data")
                continue

            # Build other_runs list (all runs except the current one)
            other_runs = [
                r for r in all_runs_data
                if r["workspace_dir"] != ws_dir
            ]

            html_path = save_graph_evolution_html(
                graph_evo, ws_dir, other_runs=other_runs,
            )
            if html_path:
                print(f"  📄 {run_data['label']}: {html_path}")
                generated_count += 1

        print(f"\n📊 Generated {generated_count} HTML files with comparison support")
        return

    # Resolve workspace directory
    if args.workspace_dir:
        workspace_dir = os.path.abspath(args.workspace_dir)
    else:
        latest = _find_latest_workspace()
        if latest:
            workspace_dir = os.path.abspath(latest)
            print(f"📂 Auto-detected latest workspace: {workspace_dir}")
        else:
            print(
                "Error: No workspace directory specified and no runs found "
                "under workspace/.\n"
                "Usage: python -m visualize [workspace_dir]"
            )
            sys.exit(1)

    if not os.path.isdir(workspace_dir):
        print(f"Error: workspace directory not found: {workspace_dir}")
        sys.exit(1)

    if args.live:
        print("🔄 Live monitoring mode (Ctrl+C to stop)\n")
        try:
            while True:
                summary = load_summary(workspace_dir)
                if summary is None:
                    print(
                        f"Waiting for evolution data in "
                        f"{workspace_dir}...\n"
                        f"(No evolution_summary.json or "
                        f"evolution_run.log found yet)"
                    )
                else:
                    log_entries = load_log_entries(workspace_dir)
                    render_terminal(summary, log_entries, workspace_dir)

                    # Evolution direction analysis
                    directions = extract_evolution_directions(workspace_dir)
                    if directions:
                        render_evolution_directions(
                            directions, workspace_dir
                        )

                    # Graph / code topology evolution
                    # Wiki knowledge graph (sigma.js) — generate BEFORE
                    # graph_evolution.html so the embedded wiki content is fresh
                    try:
                        from graph_wiki_visualize import generate_wiki_graph_html
                        wiki_html = generate_wiki_graph_html(
                            workspace_dir,
                        )
                        if wiki_html:
                            print(
                                f"  📄 Wiki graph HTML saved: "
                                f"{wiki_html}"
                            )
                    except Exception as exc:
                        print(
                            f"  ⚠️  Wiki graph generation failed: {exc}"
                        )

                    graph_evo = extract_graph_evolution(workspace_dir)
                    if graph_evo:
                        render_graph_evolution(
                            graph_evo, workspace_dir
                        )
                        html_path = save_graph_evolution_html(
                            graph_evo, workspace_dir
                        )
                        if html_path:
                            print(
                                f"  📄 Graph evolution HTML saved: "
                                f"{html_path}"
                            )

                    # Color codes for refresh info
                    CYAN = "\033[96m"
                    DIM = "\033[2m"
                    RESET = "\033[0m"

                    # Refresh info with animation
                    refresh_time = datetime.now().strftime('%H:%M:%S')
                    print(
                        f"{DIM}  ⟳ Refreshed at "
                        f"{CYAN}{refresh_time}{RESET} "
                        f"{DIM}│ Next update in {args.interval}s{RESET}"
                    )

                time.sleep(args.interval)

                # Clear screen before next render
                # Use proper clear command that works with terminal scrollback
                print("\033[2J\033[H", end="", flush=True)

        except KeyboardInterrupt:
            print("\n\n👋 Stopped monitoring.")
    else:
        summary = load_summary(workspace_dir)
        if summary is None:
            print(
                "Error: No evolution data found.\n"
                "Neither evolution_summary.json nor "
                "evolution_run.log exists in the workspace."
            )
            sys.exit(1)
        # Evolution direction analysis
        directions = extract_evolution_directions(workspace_dir)
        if directions:
            render_evolution_directions(directions, workspace_dir)

        # Wiki knowledge graph (sigma.js) — generate BEFORE
        # graph_evolution.html so the embedded wiki content is fresh
        try:
            from graph_wiki_visualize import generate_wiki_graph_html
            wiki_html = generate_wiki_graph_html(workspace_dir)
            if wiki_html:
                print(f"📄 Wiki graph HTML saved: {wiki_html}")
        except Exception as exc:
            print(f"⚠️  Wiki graph generation failed: {exc}")

        # Graph / code topology evolution
        graph_evo = extract_graph_evolution(workspace_dir)
        if graph_evo:
            render_graph_evolution(graph_evo, workspace_dir)
            html_path = save_graph_evolution_html(
                graph_evo, workspace_dir,
            )
            if html_path:
                print(f"📄 Graph evolution HTML saved: {html_path}")

if __name__ == "__main__":
    main()
