#!/usr/bin/env python3
"""Interactive knowledge-graph visualization for ADAGE.

Inspired by llm_wiki's sigma.js + graphology knowledge graph, this module
generates a self-contained HTML file with two interactive graph views:

1. **Evolution Lineage** — Cross-generation parent-child lineage
   (nodes = generations, edges = parent→child, size ∝ score)
2. **Wiki Knowledge Graph** — Evolution Wiki page + web-search paper
   relationships (nodes = wiki pages + papers + directions,
   edges = [[wikilink]] cross-references + paper→direction→gen links)

All views use sigma.js + graphology + ForceAtlas2 (CDN) for interactive
force-directed layout with hover-highlight, zoom controls, and legends.

Usage:
    python -m graph_wiki_visualize [workspace_dir]
"""

import sys
sys.dont_write_bytecode = True  # Prevent stale .pyc caches

# Auto-clean __pycache__ on startup to avoid stale bytecode
import shutil as _shutil
_this_dir = __import__('os').path.dirname(__import__('os').path.abspath(__file__))
for _root, _dirs, _ in __import__('os').walk(_this_dir):
    for _d in _dirs:
        if _d == '__pycache__':
            _shutil.rmtree(__import__('os').path.join(_root, _d), ignore_errors=True)
    break  # only top-level
del _shutil, _this_dir

import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Set


# (Blueprint DAG extraction removed — use visualize.py for data-flow graphs)


def _detect_lower_is_better(workspace_dir: str) -> bool:
    """Detect whether this run uses lower-is-better scoring (e.g. MAE)."""
    run_name = os.path.basename(workspace_dir.rstrip("/"))
    match = re.match(r"run_\d{8}_\d{6}_(.+?)_evolve$", run_name)
    if match:
        task_name = match.group(1)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "task", task_name, "evolve_config.yaml")
        if os.path.isfile(config_path):
            try:
                import yaml
                with open(config_path, "r") as f:
                    config = yaml.safe_load(f)
                eval_cfg = config.get("eval", {})
                return not eval_cfg.get("higher_is_better", True)
            except Exception:
                pass
    return False


# ============================================================================
# Data Extraction — Evolution Lineage
# ============================================================================

def extract_evolution_lineage(
    workspace_dir: str,
) -> Dict[str, Any]:
    """Extract parent→child lineage and per-generation scores.

    Returns:
      - nodes: list of {id, label, score, patch_type, algorithm_name, generation}
      - edges: list of {source, target}
      - best_generation: int
      - best_score: float
    """
    generations_dir = os.path.join(workspace_dir, "generations")
    if not os.path.isdir(generations_dir):
        return {"nodes": [], "edges": [], "best_generation": -1, "best_score": 0.0}

    gen_data: Dict[int, Dict[str, Any]] = {}
    for dirname in os.listdir(generations_dir):
        if not dirname.startswith("gen_"):
            continue
        try:
            gen_num = int(dirname.split("_", 1)[1])
        except ValueError:
            continue

        gen_path = os.path.join(generations_dir, dirname)
        meta_path = os.path.join(gen_path, "gen_meta.json")
        if not os.path.exists(meta_path):
            continue

        try:
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
        except (json.JSONDecodeError, IOError):
            continue

        # Try to load algorithm name from blueprint.json
        algorithm_name = "?"
        bp_path = os.path.join(gen_path, "blueprint.json")
        if os.path.exists(bp_path):
            try:
                with open(bp_path, "r", encoding="utf-8") as bp_fh:
                    bp_data = json.load(bp_fh)
                algorithm_name = bp_data.get("meta", {}).get("algorithm_name", "?")
            except (json.JSONDecodeError, IOError):
                pass

        # Extract rich info from blueprint.json
        description = ""
        core_insight = ""
        key_innovations = []
        if os.path.exists(bp_path):
            try:
                with open(bp_path, "r", encoding="utf-8") as bp_fh:
                    bp_data = json.load(bp_fh)
                bp_meta = bp_data.get("meta", {})
                description = bp_meta.get("description", "")
                design = bp_data.get("design", {})
                core_insight = design.get("core_insight", "")
                for innov in design.get("key_innovations", []):
                    key_innovations.append({
                        "name": innov.get("name", ""),
                        "description": innov.get("description", ""),
                    })
            except (json.JSONDecodeError, IOError):
                pass

        # Per-budget breakdown
        per_budget = meta.get("per_budget_gmv", {})

        gen_data[gen_num] = {
            "generation": gen_num,
            "score": meta.get("combined_score", 0.0),
            "parent": meta.get("parent"),
            "patch_type": meta.get("patch_type", "unknown"),
            "algorithm_name": algorithm_name,
            "description": description,
            "core_insight": core_insight,
            "key_innovations": key_innovations,
            "per_budget_gmv": per_budget,
            "error": meta.get("error"),
            "timestamp": meta.get("timestamp", ""),
        }

    if not gen_data:
        return {"nodes": [], "edges": [], "best_generation": -1, "best_score": 0.0}

    # Build nodes and edges
    nodes = []
    edges = []
    lower_is_better = _detect_lower_is_better(workspace_dir)
    best_score = float("inf") if lower_is_better else -1.0
    best_generation = -1

    for gen_num in sorted(gen_data.keys()):
        entry = gen_data[gen_num]
        score = entry["score"]
        if score > 0:
            is_new_best = (score < best_score) if lower_is_better else (score > best_score)
            if is_new_best:
                best_score = score
                best_generation = gen_num

        nodes.append({
            "id": f"gen_{gen_num}",
            "label": f"Gen {gen_num}\n{score:.1f}",
            "score": score,
            "generation": gen_num,
            "patch_type": entry["patch_type"],
            "algorithm_name": entry["algorithm_name"],
            "description": entry.get("description", ""),
            "core_insight": entry.get("core_insight", ""),
            "key_innovations": entry.get("key_innovations", []),
            "per_budget_gmv": entry.get("per_budget_gmv", {}),
            "error": entry.get("error"),
            "timestamp": entry.get("timestamp", ""),
        })

        parent = entry["parent"]
        if parent is not None and parent in gen_data:
            edges.append({
                "source": f"gen_{parent}",
                "target": f"gen_{gen_num}",
            })

    return {
        "nodes": nodes,
        "edges": edges,
        "best_generation": best_generation,
        "best_score": best_score,
    }


# ============================================================================
# Data Extraction — Wiki Knowledge Graph
# ============================================================================

def extract_wiki_graph(
    workspace_dir: str,
) -> Dict[str, Any]:
    """Extract knowledge graph from Evolution Wiki [[wikilink]] references.

    Scans all .md files under evolution_wiki/ for [[wikilinks]] and
    builds a graph of cross-references.

    Returns:
      - nodes: list of {id, label, type, content_preview}
      - edges: list of {source, target, weight}
    """
    wiki_dir = os.path.join(workspace_dir, "evolution_wiki")
    if not os.path.isdir(wiki_dir):
        return {"nodes": [], "edges": []}

    # Collect all wiki pages
    pages: Dict[str, Dict[str, Any]] = {}
    wikilink_pattern = re.compile(r"\[\[([^\]]+)\]\]")

    for root, _dirs, files in os.walk(wiki_dir):
        for filename in files:
            if not filename.endswith(".md"):
                continue
            filepath = os.path.join(root, filename)
            relative = os.path.relpath(filepath, wiki_dir)
            page_id = relative.replace("\\", "/").replace(".md", "")

            try:
                with open(filepath, "r", encoding="utf-8") as fh:
                    content = fh.read()
            except IOError:
                continue

            # Extract title from first heading or filename
            title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
            title = title_match.group(1).strip() if title_match else page_id

            # Classify page type
            page_type = _classify_wiki_page(page_id, relative)

            # Extract wikilinks
            links = set(wikilink_pattern.findall(content))

            # Content preview (full text after heading, no truncation)
            preview_text = re.sub(r"^#.*$", "", content, flags=re.MULTILINE).strip()
            content_preview = preview_text

            pages[page_id] = {
                "id": page_id,
                "label": title,
                "type": page_type,
                "links": links,
                "content_preview": content_preview,
            }

    if not pages:
        return {"nodes": [], "edges": []}

    # Build nodes
    nodes = []
    for page_id, page_info in pages.items():
        link_count = len(page_info["links"])
        # Count inbound links
        for other_page in pages.values():
            if page_id in other_page["links"] or page_info["label"].lower() in {
                lnk.lower() for lnk in other_page["links"]
            }:
                link_count += 1

        nodes.append({
            "id": page_id,
            "label": page_info["label"],
            "type": page_info["type"],
            "content_preview": page_info["content_preview"],
            "link_count": link_count,
        })

    # Build edges from wikilinks
    edges = []
    edge_set: Set[str] = set()
    page_id_set = set(pages.keys())
    # Build a lookup: label → page_id
    label_to_id: Dict[str, str] = {}
    for pid, pinfo in pages.items():
        label_to_id[pinfo["label"].lower()] = pid
        label_to_id[pid.lower()] = pid
        # Also map the basename
        basename = pid.rsplit("/", 1)[-1] if "/" in pid else pid
        label_to_id[basename.lower()] = pid

    for page_id, page_info in pages.items():
        for link_text in page_info["links"]:
            target_id = _resolve_wikilink(link_text, page_id_set, label_to_id)
            if target_id and target_id != page_id:
                edge_key = f"{min(page_id, target_id)}:::{max(page_id, target_id)}"
                if edge_key not in edge_set:
                    edge_set.add(edge_key)
                    edges.append({
                        "source": page_id,
                        "target": target_id,
                        "weight": 1.0,
                    })

    return {"nodes": nodes, "edges": edges}


def _classify_wiki_page(page_id: str, relative_path: str) -> str:
    """Classify a wiki page into a visual type."""
    lower_path = relative_path.lower()
    if "effective_pattern" in lower_path:
        return "effective_pattern"
    if "failure_pattern" in lower_path:
        return "failure_pattern"
    if "operator_insight" in lower_path:
        return "operator_insight"
    if "frontier" in lower_path:
        return "frontier"
    if "analysis" in lower_path:
        return "analysis"
    if "literature" in lower_path:
        return "literature"
    if page_id == "overview":
        return "overview"
    if page_id == "index":
        return "index"
    if page_id == "framework_rules":
        return "framework_rules"
    return "other"


def _resolve_wikilink(
    link_text: str,
    page_ids: Set[str],
    label_to_id: Dict[str, str],
) -> Optional[str]:
    """Resolve a [[wikilink]] text to a page_id."""
    # Direct match
    if link_text in page_ids:
        return link_text
    # Case-insensitive lookup
    resolved = label_to_id.get(link_text.lower())
    if resolved:
        return resolved
    # Try with subdirectory patterns
    for page_id in page_ids:
        if page_id.endswith(f"/{link_text}") or page_id == link_text:
            return page_id
    return None


# ============================================================================
# Data Extraction — Web Search Papers & Directions
# ============================================================================

def extract_web_search_data(
    workspace_dir: str,
) -> Dict[str, Any]:
    """Extract web-search papers and exploration directions.

    Scans ``logs/web_search/`` for ``web_search_papers_genN.txt`` and
    ``web_search_directions_genN.txt`` files.

    Returns:
      - papers: list of {id, title, authors, year, url, abstract, generation}
      - directions: list of {id, text, paper_title, generation}
    """
    search_dir = os.path.join(workspace_dir, "logs", "web_search")
    if not os.path.isdir(search_dir):
        return {"papers": [], "directions": []}

    papers: List[Dict[str, Any]] = []
    directions: List[Dict[str, Any]] = []
    seen_titles: Set[str] = set()

    for filename in sorted(os.listdir(search_dir)):
        # Parse papers files
        if filename.startswith("web_search_papers_gen") and filename.endswith(".txt"):
            gen_match = re.search(r"gen(\d+)", filename)
            if not gen_match:
                continue
            generation = int(gen_match.group(1))
            filepath = os.path.join(search_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as fh:
                    content = fh.read()
            except IOError:
                continue

            for block in re.split(r"---\s*Paper\s+\d+\s*---", content):
                block = block.strip()
                if not block:
                    continue
                title = _extract_field(block, "Title")
                if not title or title in seen_titles:
                    continue
                seen_titles.add(title)
                papers.append({
                    "id": f"paper_{len(papers)}",
                    "title": title,
                    "authors": _extract_field(block, "Authors") or "?",
                    "year": _extract_field(block, "Year") or "?",
                    "url": _extract_field(block, "URL") or "",
                    "abstract": (_extract_field(block, "Abstract") or "")[:200],
                    "generation": generation,
                })

        # Parse directions files
        elif filename.startswith("web_search_directions_gen") and filename.endswith(".txt"):
            gen_match = re.search(r"gen(\d+)", filename)
            if not gen_match:
                continue
            generation = int(gen_match.group(1))
            filepath = os.path.join(search_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as fh:
                    content = fh.read()
            except IOError:
                continue

            for block in re.split(r"---\s*Direction\s+\d+\s*---", content):
                block = block.strip()
                if not block:
                    continue
                # Extract paper reference: [Title (Year, Author)] description
                ref_match = re.match(r"\[([^\]]+)\]\s*(.*)", block, re.DOTALL)
                paper_title = ""
                direction_text = block
                if ref_match:
                    paper_title = ref_match.group(1).strip()
                    direction_text = ref_match.group(2).strip()
                # Truncate long directions
                direction_text = direction_text[:300]
                directions.append({
                    "id": f"direction_{len(directions)}",
                    "text": direction_text,
                    "paper_title": paper_title,
                    "generation": generation,
                })

    return {"papers": papers, "directions": directions}


def _extract_field(block: str, field_name: str) -> Optional[str]:
    """Extract a 'FieldName: value' from a text block."""
    pattern = rf"^{field_name}:\s*(.+)"
    match = re.search(pattern, block, re.MULTILINE)
    if match:
        return match.group(1).strip()
    return None

# ============================================================================
# HTML Generation
# ============================================================================

# Node type color palettes
LINEAGE_COLORS = {
    "seed": "#60a5fa",        # blue-400  — initial seed blueprint
    "full": "#fb923c",        # orange-400 — full blueprint rewrite
    "diff": "#c084fc",        # purple-400 — incremental diff patch
    "cross": "#4ade80",       # green-400  — crossover between blueprints
    "fix": "#f87171",         # red-400    — error-fix attempt
    "explore": "#2dd4bf",     # teal-400   — exploration stage
    "deepen": "#818cf8",      # indigo-400 — deepening stage
    "combine": "#a3e635",     # lime-400   — combination stage
    "refine": "#f472b6",      # pink-400   — refinement stage
    "unknown": "#94a3b8",     # slate-400  — fallback
}

WIKI_COLORS = {
    "overview": "#facc15",        # yellow — evolution overview
    "index": "#94a3b8",           # slate  — index page
    "framework_rules": "#2dd4bf", # teal   — framework rules
    "effective_pattern": "#4ade80",# green  — successful patterns
    "failure_pattern": "#f87171", # red    — failed patterns
    "operator_insight": "#c084fc",# purple — operator insights
    "frontier": "#fb923c",        # orange — frontier ideas
    "analysis": "#818cf8",        # indigo — per-generation analysis
    "literature": "#22d3ee",      # cyan   — wiki-ified literature
    "paper": "#38bdf8",           # sky    — web-search papers
    "direction": "#a78bfa",       # violet — exploration directions
    "other": "#60a5fa",           # blue   — other pages
}


def generate_wiki_graph_html(
    workspace_dir: str,
    generation: Optional[int] = None,
) -> Optional[str]:
    """Generate the interactive knowledge-graph HTML for a workspace.

    Parameters
    ----------
    workspace_dir : str
        Path to the evolution workspace directory.
    generation : int, optional
        Unused (kept for API compatibility).

    Returns
    -------
    str or None
        Path to the saved HTML file, or None on failure.
    """
    # --- Extract data sources ---
    lineage_data = extract_evolution_lineage(workspace_dir)
    wiki_data = extract_wiki_graph(workspace_dir)
    web_search_data = extract_web_search_data(workspace_dir)

    # Need at least one data source
    if not lineage_data["nodes"] and not wiki_data["nodes"]:
        print("❌ No data found for wiki-graph visualization.")
        return None

    # --- Build HTML ---
    output_path = os.path.join(workspace_dir, "wiki_graph.html")

    html_content = _build_wiki_graph_html(
        lineage_data=lineage_data,
        wiki_data=wiki_data,
        web_search_data=web_search_data,
        workspace_name=os.path.basename(workspace_dir),
        lower_is_better=_detect_lower_is_better(workspace_dir),
    )

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html_content)

    return output_path

def _build_wiki_graph_html(
    lineage_data: Dict[str, Any],
    wiki_data: Dict[str, Any],
    web_search_data: Dict[str, Any],
    workspace_name: str,
    lower_is_better: bool = False,
) -> str:
    """Build the complete self-contained HTML string."""

    lineage_json = json.dumps(lineage_data, ensure_ascii=False)
    wiki_json = json.dumps(wiki_data, ensure_ascii=False)
    web_search_json = json.dumps(web_search_data, ensure_ascii=False)
    lineage_colors_json = json.dumps(LINEAGE_COLORS)
    wiki_colors_json = json.dumps(WIKI_COLORS)
    lower_is_better_json = "true" if lower_is_better else "false"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🔬 ADAGE — Knowledge Graph Visualization</title>
<script src="https://cdn.jsdelivr.net/npm/graphology@0.25.4/dist/graphology.umd.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/graphology-library@0.8.0/dist/graphology-library.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/sigma@2.4.0/build/sigma.min.js"></script>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background: #f6f8fa; color: #1f2328;
  height: 100vh; display: flex; flex-direction: column;
  overflow: hidden;
}}

/* ── Header ── */
.header {{
  display: flex; align-items: center; justify-content: space-between;
  padding: 12px 20px; background: #fff;
  border-bottom: 1px solid #d0d7de; flex-shrink: 0;
}}
.header h1 {{
  font-size: 18px; font-weight: 600; color: #1f2328;
  display: flex; align-items: center; gap: 8px;
}}
.header .subtitle {{ font-size: 12px; color: #656d76; }}

/* ── Tabs ── */
.tabs {{
  display: flex; gap: 4px; padding: 8px 20px;
  background: #fff; border-bottom: 1px solid #d0d7de;
  flex-shrink: 0;
}}
.tab {{
  padding: 6px 16px; border-radius: 6px; cursor: pointer;
  font-size: 13px; border: 1px solid #d0d7de; background: #fff;
  color: #656d76; transition: all 0.15s;
  display: flex; align-items: center; gap: 6px;
}}
.tab:hover {{ background: #f0f3f6; color: #1f2328; }}
.tab.active {{
  background: #0969da; color: #fff; border-color: #0969da;
}}
.tab .badge {{
  font-size: 10px; background: rgba(0,0,0,0.1);
  padding: 1px 6px; border-radius: 10px;
}}
.tab.active .badge {{
  background: rgba(255,255,255,0.25);
}}

/* ── Main Layout ── */
.main-container {{
  display: flex; flex: 1; overflow: hidden;
}}

/* ── Graph Canvas ── */
.graph-container {{
  flex: 1; position: relative; background: #fff;
}}
#sigma-container {{
  width: 100%; height: 100%;
}}

/* ── Controls ── */
.controls {{
  position: absolute; top: 12px; right: 12px;
  display: flex; flex-direction: column; gap: 4px; z-index: 10;
}}
.ctrl-btn {{
  width: 32px; height: 32px; border-radius: 6px;
  background: rgba(255,255,255,0.92); border: 1px solid #d0d7de;
  color: #1f2328; cursor: pointer; display: flex;
  align-items: center; justify-content: center; font-size: 16px;
  backdrop-filter: blur(8px); transition: all 0.15s;
  box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}}
.ctrl-btn:hover {{ background: #0969da; color: #fff; border-color: #0969da; }}

/* ── Filter Controls ── */
.filter-panel {{
  position: absolute; top: 12px; left: 12px; z-index: 10;
  background: rgba(255,255,255,0.95); border: 1px solid #d0d7de;
  border-radius: 8px; padding: 10px 14px; backdrop-filter: blur(8px);
  max-width: 260px; box-shadow: 0 1px 5px rgba(0,0,0,0.08);
}}
.filter-title {{
  font-size: 11px; font-weight: 600; color: #656d76;
  text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px;
}}
.filter-items {{ display: flex; flex-direction: column; gap: 3px; }}
.filter-item {{
  display: flex; align-items: center; gap: 6px; font-size: 11px;
  color: #1f2328; cursor: pointer; padding: 2px 4px; border-radius: 4px;
}}
.filter-item:hover {{ background: #f0f3f6; }}
.filter-item input {{ cursor: pointer; }}
.filter-item .count {{ font-size: 10px; color: #656d76; margin-left: auto; }}

/* ── Search Box ── */
.search-box {{
  position: absolute; top: 12px; left: 50%; transform: translateX(-50%);
  z-index: 10;
}}
.search-box input {{
  width: 240px; padding: 6px 12px; border: 1px solid #d0d7de;
  border-radius: 6px; font-size: 12px; background: rgba(255,255,255,0.95);
  backdrop-filter: blur(8px); outline: none;
  box-shadow: 0 1px 3px rgba(0,0,0,0.08);
}}
.search-box input:focus {{ border-color: #0969da; box-shadow: 0 0 0 3px rgba(9,105,218,0.15); }}

/* ── Legend ── */
.legend-panel {{
  position: absolute; bottom: 12px; left: 12px; z-index: 10;
  background: rgba(255,255,255,0.95); border: 1px solid #d0d7de;
  border-radius: 8px; padding: 12px 16px; backdrop-filter: blur(8px);
  max-width: 320px; box-shadow: 0 1px 5px rgba(0,0,0,0.08);
}}
.legend-title {{
  font-size: 11px; font-weight: 600; color: #656d76;
  text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 8px;
}}
.legend-items {{ display: flex; flex-wrap: wrap; gap: 6px; }}
.legend-item {{
  display: flex; align-items: center; gap: 5px; font-size: 11px;
  color: #1f2328; padding: 2px 8px; border-radius: 4px;
  background: #f6f8fa; border: 1px solid #eaeef2;
}}
.legend-dot {{
  width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0;
}}
.legend-count {{
  font-size: 10px; color: #656d76; margin-left: 2px;
}}

/* ── Sidebar (Insights / Info) ── */
.sidebar {{
  width: 420px; background: #fff; border-left: 1px solid #d0d7de;
  overflow: hidden; flex-shrink: 0; padding: 16px;
  display: none; flex-direction: column;
}}
.sidebar.visible {{ display: flex; }}
.sidebar-title {{
  font-size: 14px; font-weight: 600; color: #1f2328;
  margin-bottom: 12px; display: flex; align-items: center; gap: 8px;
}}
.info-card {{
  background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 8px;
  padding: 12px; margin-bottom: 10px;
  flex: 1; min-height: 0; overflow-y: auto;
}}
.info-card-title {{
  font-size: 12px; font-weight: 600; color: #1f2328; margin-bottom: 6px;
}}
.info-card-body {{
  font-size: 11px; color: #656d76; line-height: 1.5;
  word-wrap: break-word; overflow-wrap: break-word;
}}
.info-tag {{
  display: inline-block; font-size: 10px; padding: 2px 8px;
  border-radius: 4px; margin: 2px 2px 2px 0;
}}

/* ── Tooltip ── */
.tooltip {{
  position: absolute; z-index: 100; pointer-events: none;
  background: rgba(255,255,255,0.97); border: 1px solid #d0d7de;
  border-radius: 8px; padding: 10px 14px; max-width: 320px;
  backdrop-filter: blur(8px); display: none;
  box-shadow: 0 2px 8px rgba(0,0,0,0.12);
}}
.tooltip-title {{ font-size: 13px; font-weight: 600; color: #1f2328; }}
.tooltip-detail {{ font-size: 11px; color: #656d76; margin-top: 4px; line-height: 1.4; white-space: pre-line; }}

/* ── Stats Bar ── */
.stats-bar {{
  position: absolute; top: 12px; left: 50%; transform: translateX(-50%);
  z-index: 10; display: flex; gap: 16px;
  background: rgba(255,255,255,0.95); border: 1px solid #d0d7de;
  border-radius: 8px; padding: 8px 16px; backdrop-filter: blur(8px);
  box-shadow: 0 1px 5px rgba(0,0,0,0.08);
}}
.stat-item {{
  text-align: center;
}}
.stat-value {{
  font-size: 16px; font-weight: 700; color: #1f2328;
}}
.stat-label {{
  font-size: 10px; color: #656d76; text-transform: uppercase;
}}

/* ── No Data ── */
.no-data {{
  display: flex; align-items: center; justify-content: center;
  height: 100%; color: #656d76; font-size: 14px;
  flex-direction: column; gap: 8px;
}}
.no-data .icon {{ font-size: 40px; opacity: 0.4; }}
</style>
</head>
<body>

<div class="header">
  <h1>
    <span>🔬</span> ADAGE — Knowledge Graph
    <span class="subtitle">{workspace_name}</span>
  </h1>
</div>

<div class="tabs" id="viewTabs">
  <div class="tab {'active' if lineage_data['nodes'] else ''}" data-view="lineage" onclick="switchView('lineage')">
    🧬 Evolution Lineage
    <span class="badge">{len(lineage_data['nodes'])}</span>
  </div>
  <div class="tab {'active' if not lineage_data['nodes'] else ''}" data-view="wiki" onclick="switchView('wiki')">
    📚 Wiki Knowledge
    <span class="badge">{len(wiki_data['nodes']) + len(web_search_data.get('papers', [])) + len(web_search_data.get('directions', []))}</span>
  </div>
</div>

<div class="main-container">
  <div class="graph-container">
    <div id="sigma-container"></div>

    <!-- Controls -->
    <div class="controls">
      <button class="ctrl-btn" onclick="zoomIn()" title="Zoom In">+</button>
      <button class="ctrl-btn" onclick="zoomOut()" title="Zoom Out">−</button>
      <button class="ctrl-btn" onclick="resetZoom()" title="Fit to Screen">⊡</button>
      <button class="ctrl-btn" onclick="toggleSidebar()" title="Toggle Info Panel">ℹ</button>
    </div>

    <!-- Filter Panel -->
    <div class="filter-panel" id="filterPanel"></div>

    <!-- Search Box -->
    <div class="search-box" id="searchBox" style="display:none">
      <input type="text" id="searchInput" placeholder="🔍 Search nodes..." oninput="onSearchInput(this.value)">
    </div>

    <!-- Stats Bar -->
    <div class="stats-bar" id="statsBar"></div>

    <!-- Legend -->
    <div class="legend-panel" id="legendPanel"></div>

    <!-- Tooltip -->
    <div class="tooltip" id="tooltip">
      <div class="tooltip-title" id="tooltipTitle"></div>
      <div class="tooltip-detail" id="tooltipDetail"></div>
    </div>
  </div>

  <!-- Sidebar -->
  <div class="sidebar" id="sidebar">
    <div class="sidebar-title" style="flex-shrink:0;">ℹ️ Details</div>
    <div id="sidebarContent" style="flex:1;min-height:0;display:flex;flex-direction:column;"></div>
  </div>
</div>

<script>
// ============================================================================
// Data
// ============================================================================
const LINEAGE_DATA = {lineage_json};
const WIKI_DATA = {wiki_json};
const WEB_SEARCH_DATA = {web_search_json};
const LINEAGE_COLORS = {lineage_colors_json};
const WIKI_COLORS = {wiki_colors_json};
const LOWER_IS_BETTER = {lower_is_better_json};

// ============================================================================
// State
// ============================================================================
let currentView = '{('lineage' if lineage_data['nodes'] else 'wiki')}';
let sigmaInstance = null;
let currentGraph = null;
let hoveredNode = null;
let searchQuery = '';
// Type filter state: which types are visible (true = shown)
let typeFilters = {{}};

// ============================================================================
// Graph Building
// ============================================================================
const GraphClass = graphology.Graph || graphology;

function buildLineageGraph() {{
  const graph = new GraphClass({{ type: 'directed' }});
  const data = LINEAGE_DATA;
  if (!data || !data.nodes || data.nodes.length === 0) return graph;

  const validScores = data.nodes.filter(n => n.score > 0).map(n => n.score);
  const maxScore = validScores.length ? Math.max(...validScores) : 1;
  const minScore = validScores.length ? Math.min(...validScores) : 0;
  const scoreRange = maxScore - minScore || 1;

  // ── Baseline = Gen 0 score ──
  const gen0Node = data.nodes.find(n => n.generation === 0);
  const baseline = gen0Node ? gen0Node.score : (LOWER_IS_BETTER ? maxScore : minScore);
  const bestScore = LOWER_IS_BETTER ? minScore : maxScore;
  const bestRange = Math.abs(bestScore - baseline) || 1;

  // ── Score → color ──
  // Failed/zero:    #d1d5db (light grey)
  // Worse than baseline: #94a3b8 (slate grey) — uniform, no gradient
  // Better than baseline: t = improvement / bestRange
  //   t=0 → #bfdbfe (pale blue)  t=0.5 → #3b82f6 (vivid blue)  t=1 → #1e3a5f (deep navy)
  // Best node:      #f59e0b (gold)
  function scoreColor(score) {{
    if (score <= 0) return '#d1d5db';
    const isBetter = LOWER_IS_BETTER ? (score < baseline) : (score > baseline);
    if (!isBetter) return '#94a3b8';
    const improvement = LOWER_IS_BETTER ? (baseline - score) : (score - baseline);
    const t = Math.max(0, Math.min(1, improvement / bestRange));
    // #bfdbfe → #3b82f6 → #1e3a5f
    let r, g, b;
    if (t < 0.5) {{
      const p = t * 2;
      r = Math.round(191 + (59 - 191) * p);
      g = Math.round(219 + (130 - 219) * p);
      b = Math.round(254 + (246 - 254) * p);
    }} else {{
      const p = (t - 0.5) * 2;
      r = Math.round(59 + (30 - 59) * p);
      g = Math.round(130 + (58 - 130) * p);
      b = Math.round(246 + (95 - 246) * p);
    }}
    return `rgb(${{r}},${{g}},${{b}})`;
  }}

  // Store for legend
  data._colorInfo = {{
    minScore: minScore,
    maxScore: maxScore,
    baseline: baseline,
  }};

  // ── Add nodes ──
  for (const node of data.nodes) {{
    const patchType = node.patch_type || 'unknown';
    const isBest = node.id === 'gen_' + data.best_generation;
    const betterThanBaseline = LOWER_IS_BETTER ? (node.score > 0 && node.score < baseline) : (node.score > baseline);
    const improvementAmt = betterThanBaseline
      ? (LOWER_IS_BETTER ? (baseline - node.score) : (node.score - baseline))
      : 0;
    const tAbove = betterThanBaseline ? Math.min(1, improvementAmt / bestRange) : 0;

    // Size: grey nodes small (4), better-than-baseline scales 5–10, best=12
    let size;
    if (node.score <= 0) size = 3;
    else if (!betterThanBaseline) size = 4;
    else size = 5 + tAbove * 5;
    if (isBest) size = 12;

    const color = isBest ? '#f59e0b' : scoreColor(node.score);

    graph.addNode(node.id, {{
      x: 0, y: 0, size, color,
      label: 'Gen ' + node.generation,
      fullLabel: 'Gen ' + node.generation + ' (' + node.score.toFixed(1) + ')',
      score: node.score,
      generation: node.generation,
      patchType: patchType,
      algorithmName: node.algorithm_name || '?',
      description: node.description || '',
      coreInsight: node.core_insight || '',
      keyInnovations: node.key_innovations || [],
      perBudgetGmv: node.per_budget_gmv || {{}},
      nodeError: node.error || null,
      timestamp: node.timestamp || '',
      isBest,
      forceLabel: false,
    }});
  }}

  // ── Edges: visible grey arrows ──
  for (const edge of (data.edges || [])) {{
    if (graph.hasNode(edge.source) && graph.hasNode(edge.target)) {{
      const key = edge.source + '->' + edge.target;
      if (!graph.hasEdge(key)) {{
        graph.addEdgeWithKey(key, edge.source, edge.target, {{
          color: 'rgba(100,116,139,0.7)',
          size: 2,
          type: 'arrow',
        }});
      }}
    }}
  }}

  return graph;
}}

function buildWikiGraph() {{
  const graph = new GraphClass({{ type: 'undirected' }});
  const data = WIKI_DATA;
  const ws = WEB_SEARCH_DATA;

  // ── Wiki page nodes ──
  if (data && data.nodes && data.nodes.length > 0) {{
    const maxLinks = Math.max(...data.nodes.map(n => n.link_count || 0), 1);
    for (const node of data.nodes) {{
      const color = WIKI_COLORS[node.type] || WIKI_COLORS['other'];
      const linkCount = node.link_count || 0;
      const size = 6 + Math.sqrt(linkCount / maxLinks) * 14;
      // Only force labels on high-connectivity hub nodes (overview, framework_rules, index)
      const isHub = ['overview', 'index', 'framework_rules'].includes(node.type) || linkCount >= 5;
      graph.addNode(node.id, {{
        x: Math.random() * 200,
        y: Math.random() * 200,
        size,
        color,
        label: node.label || node.id,
        pageType: node.type,
        contentPreview: node.content_preview || '',
        forceLabel: isHub,
      }});
    }}

    // Wiki edges
    for (const edge of data.edges) {{
      if (graph.hasNode(edge.source) && graph.hasNode(edge.target)) {{
        const key = edge.source + ':::' + edge.target;
        const reverseKey = edge.target + ':::' + edge.source;
        if (!graph.hasEdge(key) && !graph.hasEdge(reverseKey)) {{
          graph.addEdgeWithKey(key, edge.source, edge.target, {{
            color: 'rgba(71,85,105,0.5)',
            size: 2 + (edge.weight || 1) * 1.5,
            weight: edge.weight || 1,
          }});
        }}
      }}
    }}
  }}

  // ── Web search paper nodes ──
  const paperTitleToId = {{}};
  if (ws && ws.papers && ws.papers.length > 0) {{
    for (const paper of ws.papers) {{
      const shortTitle = paper.title.length > 40
        ? paper.title.substring(0, 37) + '...'
        : paper.title;
      graph.addNode(paper.id, {{
        x: Math.random() * 200 + 100,
        y: Math.random() * 200 + 100,
        size: 5,
        color: WIKI_COLORS['paper'] || '#38bdf8',
        label: '📄 ' + shortTitle,
        pageType: 'paper',
        contentPreview: paper.abstract || '',
        paperTitle: paper.title,
        paperAuthors: paper.authors,
        paperYear: paper.year,
        paperUrl: paper.url,
        paperGen: paper.generation,
        forceLabel: false,
      }});
      // Index by title fragments for direction linking
      paperTitleToId[paper.title.toLowerCase()] = paper.id;

      // Edge: paper → corresponding literature/ wiki page (title fuzzy match)
      const paperTitleNorm = paper.title.toLowerCase().replace(/[^a-z0-9]+/g, '_').substring(0, 50);
      let literatureLinked = false;
      graph.forEachNode((nodeId, attrs) => {{
        if (literatureLinked) return;
        if (attrs.pageType === 'literature') {{
          const wikiIdNorm = nodeId.replace('literature/', '').toLowerCase();
          if (wikiIdNorm.includes(paperTitleNorm.substring(0, 25)) ||
              paperTitleNorm.includes(wikiIdNorm.substring(0, 25))) {{
            const litEdgeKey = paper.id + ':::' + nodeId;
            if (!graph.hasEdge(litEdgeKey)) {{
              graph.addEdgeWithKey(litEdgeKey, paper.id, nodeId, {{
                color: 'rgba(34,211,238,0.6)',
                size: 2,
              }});
            }}
            literatureLinked = true;
          }}
        }}
      }});

      // Edge: paper → generation node that triggered the search
      const paperGenId = 'gen_' + paper.generation;
      if (graph.hasNode(paperGenId)) {{
        const genEdgeKey = paper.id + ':::' + paperGenId;
        if (!graph.hasEdge(genEdgeKey)) {{
          graph.addEdgeWithKey(genEdgeKey, paper.id, paperGenId, {{
            color: 'rgba(56,189,248,0.4)',
            size: 1.5,
          }});
        }}
      }}
    }}
  }}

  // ── Web search direction nodes ──
  if (ws && ws.directions && ws.directions.length > 0) {{
    for (const dir of ws.directions) {{
      const shortText = dir.text.length > 50
        ? dir.text.substring(0, 47) + '...'
        : dir.text;
      graph.addNode(dir.id, {{
        x: Math.random() * 200 + 50,
        y: Math.random() * 200 + 50,
        size: 4,
        color: WIKI_COLORS['direction'] || '#a78bfa',
        label: '🧭 ' + shortText,
        pageType: 'direction',
        contentPreview: dir.text,
        dirPaperTitle: dir.paper_title,
        dirGen: dir.generation,
        forceLabel: false,
      }});

      // Edge: direction → paper (if paper title matches)
      if (dir.paper_title) {{
        const paperRef = dir.paper_title.toLowerCase();
        for (const [pTitle, pId] of Object.entries(paperTitleToId)) {{
          if (pTitle.includes(paperRef.split(' (')[0].substring(0, 30).toLowerCase()) ||
              paperRef.includes(pTitle.substring(0, 30))) {{
            const eKey = dir.id + ':::' + pId;
            if (!graph.hasEdge(eKey)) {{
              graph.addEdgeWithKey(eKey, dir.id, pId, {{
                color: 'rgba(56,189,248,0.5)',
                size: 1.5,
              }});
            }}
            break;
          }}
        }}
      }}

      // Edge: direction → generation node (if a gen_N wiki page exists)
      const genPageId = 'gen_' + dir.generation;
      if (graph.hasNode('overview')) {{
        const oKey = dir.id + ':::overview';
        if (!graph.hasEdge(oKey)) {{
          graph.addEdgeWithKey(oKey, dir.id, 'overview', {{
            color: 'rgba(167,139,250,0.3)',
            size: 1,
          }});
        }}
      }}
    }}
  }}

  return graph;
}}

// ============================================================================
// Rendering
// ============================================================================
function renderGraph(graph) {{
  // Destroy previous instance
  if (sigmaInstance) {{
    sigmaInstance.kill();
    sigmaInstance = null;
  }}

  const container = document.getElementById('sigma-container');
  if (!container) return;

  if (graph.order === 0) {{
    container.innerHTML = '<div class="no-data"><div class="icon">🔍</div><div>No data available for this view</div></div>';
    return;
  }}
  container.innerHTML = '';

  // Apply layout
  if (graph.order > 1) {{
    const nodeCount = graph.order;

    if (currentView === 'lineage') {{
      // ── Tidy tree layout (Reingold-Tilford style) ──
      // Root at top, children below, no edge crossings.

      // 1. Build adjacency
      const childrenOf = {{}};
      const parentOf = {{}};
      const allNodeIds = [];
      graph.forEachNode((nodeId) => {{
        allNodeIds.push(nodeId);
        childrenOf[nodeId] = [];
      }});
      graph.forEachEdge((edgeId, attrs, source, target) => {{
        if (!childrenOf[source]) childrenOf[source] = [];
        childrenOf[source].push(target);
        parentOf[target] = source;
      }});

      // 2. Find roots and sort children by score (best first → left)
      const roots = allNodeIds.filter(id => !parentOf[id]);
      for (const id of allNodeIds) {{
        childrenOf[id].sort((a, b) => {{
          const sa = graph.getNodeAttribute(a, 'score') || 0;
          const sb = graph.getNodeAttribute(b, 'score') || 0;
          return sb - sa;
        }});
      }}

      // 3. Compute tree depth
      const depthOf = {{}};
      function computeDepth(nodeId, d) {{
        depthOf[nodeId] = d;
        for (const kid of (childrenOf[nodeId] || [])) {{
          computeDepth(kid, d + 1);
        }}
      }}
      for (const root of roots) {{ computeDepth(root, 0); }}
      const maxDepth = Math.max(...Object.values(depthOf), 0);

      // 4. Reingold-Tilford: assign X via bottom-up leaf counting
      //    then Y = -depth * rowSpacing (sigma Y-up → negate for top-down)
      const rowSpacing = Math.max(80, Math.min(160, 900 / (maxDepth + 1)));
      // Leaf spacing adapts to node count for readability
      const leafCount = allNodeIds.filter(id => childrenOf[id].length === 0).length;
      const leafSpacing = Math.max(35, Math.min(60, 1800 / Math.max(leafCount, 1)));
      let nextLeafSlot = 0;

      // Assign X position bottom-up: leaves get sequential slots,
      // internal nodes centre over their children
      const xOf = {{}};
      function assignX(nodeId) {{
        const kids = childrenOf[nodeId] || [];
        if (kids.length === 0) {{
          xOf[nodeId] = nextLeafSlot * leafSpacing;
          nextLeafSlot++;
          return;
        }}
        for (const kid of kids) {{ assignX(kid); }}
        // Centre parent over its children
        const firstX = xOf[kids[0]];
        const lastX = xOf[kids[kids.length - 1]];
        xOf[nodeId] = (firstX + lastX) / 2;
      }}
      for (const root of roots) {{
        assignX(root);
        nextLeafSlot += 1;  // gap between disconnected trees
      }}

      // Apply positions
      for (const nodeId of allNodeIds) {{
        graph.setNodeAttribute(nodeId, 'x', xOf[nodeId] || 0);
        graph.setNodeAttribute(nodeId, 'y', -(depthOf[nodeId] || 0) * rowSpacing);
      }}

      // 5. Centre around origin
      let sumX = 0, sumY = 0;
      graph.forEachNode((n, attrs) => {{ sumX += attrs.x; sumY += attrs.y; }});
      const cx = sumX / nodeCount;
      const cy = sumY / nodeCount;
      graph.forEachNode((n, attrs) => {{
        graph.setNodeAttribute(n, 'x', attrs.x - cx);
        graph.setNodeAttribute(n, 'y', attrs.y - cy);
      }});

    }} else {{
      // ── ForceAtlas2 layout for wiki / combined views ──
      const fa2 = graphologyLibrary.layoutForceAtlas2;
      const fa2Settings = fa2.inferSettings(graph);
      fa2.assign(graph, {{
        iterations: Math.min(300, Math.max(80, nodeCount * 4)),
        settings: {{
          ...fa2Settings,
          gravity: 0.8,
          scalingRatio: 4,
          strongGravityMode: true,
          barnesHutOptimize: nodeCount > 50,
          barnesHutTheta: 0.5,
          slowDown: 3,
          outboundAttractionDistribution: true,
          linLogMode: false,
          edgeWeightInfluence: 1,
        }},
      }});

      // Post-layout: spread nodes further apart to reduce overlap
      if (currentView === 'wiki') {{
        const spreadFactor = 1.8;
        let cx = 0, cy = 0;
        graph.forEachNode((n, attrs) => {{ cx += attrs.x; cy += attrs.y; }});
        cx /= nodeCount; cy /= nodeCount;
        graph.forEachNode((n, attrs) => {{
          graph.setNodeAttribute(n, 'x', cx + (attrs.x - cx) * spreadFactor);
          graph.setNodeAttribute(n, 'y', cy + (attrs.y - cy) * spreadFactor);
        }});
      }}
    }}
  }}

  currentGraph = graph;

  // Create sigma instance with readable label thresholds
  sigmaInstance = new Sigma(graph, container, {{
    allowInvalidContainer: true,
    renderEdgeLabels: false,
    defaultEdgeType: currentView === 'lineage' ? 'arrow' : 'line',
    edgeLabelFont: 'bold 10px sans-serif',
    labelFont: '11px -apple-system, sans-serif',
    labelColor: {{ color: '#1f2328' }},
    edgeLabelColor: {{ color: '#656d76' }},
    // Lineage: show labels for key nodes; Wiki: threshold-based
    labelRenderedSizeThreshold: currentView === 'lineage' ? 6 : 7,
    labelFont: '11px -apple-system, BlinkMacSystemFont, sans-serif',
    labelColor: {{ color: '#374151' }},
    defaultNodeColor: '#94a3b8',
    defaultEdgeColor: 'rgba(148,163,184,0.4)',
    nodeReducer: (node, data) => {{
      const res = {{ ...data }};
      const nodeType = res.pageType || res.patchType || '';

      // Type filter
      if (typeFilters[nodeType] === false) {{
        res.hidden = true;
        return res;
      }}

      // Search filter
      if (searchQuery) {{
        const label = (res.label || '').toLowerCase();
        const preview = (res.contentPreview || '').toLowerCase();
        const matches = label.includes(searchQuery) || preview.includes(searchQuery);
        if (!matches) {{
          res.color = '#f1f5f9';
          res.label = '';
          res.zIndex = 0;
          res.size = Math.max(2, (res.size || 4) * 0.4);
        }} else {{
          res.zIndex = 2;
          res.highlighted = true;
        }}
      }}

      // Hover: highlight ancestor chain in lineage view
      if (hoveredNode && currentView === 'lineage') {{
        // Build set of nodes on the ancestor path from hovered node to root
        const pathNodes = new Set();
        pathNodes.add(hoveredNode);
        let cur = hoveredNode;
        while (true) {{
          const inEdges = graph.inEdges(cur);
          if (!inEdges || inEdges.length === 0) break;
          const parentNode = graph.source(inEdges[0]);
          pathNodes.add(parentNode);
          cur = parentNode;
        }}
        // Also include direct children of hovered node
        const outEdges = graph.outEdges(hoveredNode);
        if (outEdges) {{
          for (const e of outEdges) {{
            pathNodes.add(graph.target(e));
          }}
        }}

        if (!pathNodes.has(node)) {{
          res.color = '#f1f5f9';
          res.label = '';
          res.zIndex = 0;
          res.size = Math.max(2, (res.size || 4) * 0.5);
        }} else {{
          res.zIndex = 1;
          res.label = res.fullLabel || res.label;
          if (node === hoveredNode) {{
            res.highlighted = true;
            res.size = (res.size || 6) * 1.6;
            res.zIndex = 2;
          }}
        }}
      }} else if (hoveredNode) {{
        // Wiki view: simple neighbor highlight
        const neighbors = new Set(graph.neighbors(hoveredNode));
        neighbors.add(hoveredNode);
        if (!neighbors.has(node)) {{
          res.color = '#f1f5f9';
          res.label = '';
          res.zIndex = 0;
        }} else {{
          res.zIndex = 1;
          res.label = data.label;
          if (node === hoveredNode) {{
            res.highlighted = true;
            res.size = (res.size || 8) * 1.4;
          }}
        }}
      }}
      return res;
    }},
    edgeReducer: (edge, data) => {{
      const res = {{ ...data }};
      const [source, target] = graph.extremities(edge);

      // Type filter
      const srcType = graph.getNodeAttribute(source, 'pageType') || graph.getNodeAttribute(source, 'patchType') || '';
      const tgtType = graph.getNodeAttribute(target, 'pageType') || graph.getNodeAttribute(target, 'patchType') || '';
      if (typeFilters[srcType] === false || typeFilters[tgtType] === false) {{
        res.hidden = true;
        return res;
      }}

      if (hoveredNode && currentView === 'lineage') {{
        // Highlight edges on the ancestor path
        const pathNodes = new Set();
        pathNodes.add(hoveredNode);
        let cur = hoveredNode;
        while (true) {{
          const inEdges = graph.inEdges(cur);
          if (!inEdges || inEdges.length === 0) break;
          const parentNode = graph.source(inEdges[0]);
          pathNodes.add(parentNode);
          cur = parentNode;
        }}
        const outEdges = graph.outEdges(hoveredNode);
        if (outEdges) {{
          for (const e of outEdges) {{
            pathNodes.add(graph.target(e));
          }}
        }}

        if (pathNodes.has(source) && pathNodes.has(target)) {{
          res.color = '#0ea5e9';
          res.size = 2.5;
          res.zIndex = 1;
        }} else {{
          res.hidden = true;
        }}
      }} else if (hoveredNode) {{
        if (source !== hoveredNode && target !== hoveredNode) {{
          res.hidden = true;
        }} else {{
          res.color = '#0969da';
          res.size = (res.size || 1) * 2;
          res.zIndex = 1;
        }}
      }}
      return res;
    }},
  }});

  // ── Hover events ──
  sigmaInstance.on('enterNode', ({{ node }}) => {{
    hoveredNode = node;
    container.style.cursor = 'pointer';
    sigmaInstance.refresh();
    showTooltip(node);
  }});

  sigmaInstance.on('leaveNode', () => {{
    hoveredNode = null;
    container.style.cursor = 'default';
    sigmaInstance.refresh();
    hideTooltip();
  }});

  // ── Click for sidebar details ──
  sigmaInstance.on('clickNode', ({{ node }}) => {{
    showNodeDetails(node);
  }});

  // Update UI
  updateLegend();
  updateStatsBar();
  updateFilterPanel();
  updateSearchBox();
}}

// ============================================================================
// Tooltip
// ============================================================================
function showTooltip(nodeId) {{
  const tooltip = document.getElementById('tooltip');
  const titleEl = document.getElementById('tooltipTitle');
  const detailEl = document.getElementById('tooltipDetail');
  if (!currentGraph || !currentGraph.hasNode(nodeId)) return;

  const attrs = currentGraph.getNodeAttributes(nodeId);
  let title = attrs.label || nodeId;
  let detail = '';

  if (currentView === 'lineage') {{
    title = `Gen ${{attrs.generation}}`;
    detail = `Score: ${{(attrs.score || 0).toFixed(2)}}`;
    detail += `\\nType: ${{attrs.patchType || '?'}}`;
    detail += `\\nAlgorithm: ${{attrs.algorithmName || '?'}}`;
    if (attrs.isBest) detail += '\\n⭐ Best Generation';
  }} else if (currentView === 'wiki') {{
    title = attrs.label || nodeId;
    detail = `Type: ${{attrs.pageType || '?'}}`;
    if (attrs.contentPreview) {{
      detail += '\\n' + attrs.contentPreview.substring(0, 150);
    }}
  }}

  titleEl.textContent = title;
  detailEl.textContent = detail;

  // Position near cursor
  const sigma = sigmaInstance;
  if (sigma) {{
    const nodePosition = sigma.getNodeDisplayData(nodeId);
    if (nodePosition) {{
      tooltip.style.left = (nodePosition.x + 15) + 'px';
      tooltip.style.top = (nodePosition.y - 10) + 'px';
    }}
  }}
  tooltip.style.display = 'block';
}}

function hideTooltip() {{
  document.getElementById('tooltip').style.display = 'none';
}}

// ============================================================================
// Legend
// ============================================================================
function updateLegend() {{
  const panel = document.getElementById('legendPanel');

  if (currentView === 'lineage') {{
    // ── Color bar legend for score gradient ──
    const info = LINEAGE_DATA._colorInfo || {{}};
    const hi = (info.maxScore || 0).toFixed(1);
    const bl = (info.baseline || 0).toFixed(1);

    let html = '<div class="legend-title">Score Color Map</div>';
    // Grey for below baseline
    html += `<div style="display:flex;align-items:center;gap:6px;margin:6px 0 4px;font-size:11px;color:#374151">
      <div style="width:14px;height:14px;border-radius:50%;background:#94a3b8;flex-shrink:0"></div>
      ≤ Baseline (${{bl}})
    </div>`;
    // Gradient bar for above baseline
    html += `<div style="margin:4px 0">
      <div style="display:flex;align-items:center;gap:6px">
        <div style="flex:1;height:14px;border-radius:7px;background:linear-gradient(to right,#bfdbfe,#3b82f6,#1e3a5f);border:1px solid #d0d7de"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:10px;color:#656d76;margin-top:2px;padding:0 2px">
        <span>${{bl}}</span><span>Score</span><span>${{hi}}</span>
      </div>
    </div>`;
    // Failed marker
    html += `<div style="display:flex;align-items:center;gap:6px;font-size:11px;color:#374151">
      <div style="width:14px;height:14px;border-radius:50%;background:#d1d5db;flex-shrink:0;border:1px solid #e5e7eb"></div>
      Failed (score = 0)
    </div>`;
    // Best marker
    html += `<div style="display:flex;align-items:center;gap:6px;font-size:11px;color:#374151;margin-top:2px">
      <div style="width:14px;height:14px;border-radius:50%;background:#f59e0b;flex-shrink:0"></div>
      ⭐ Best (${{hi}})
    </div>`;
    panel.innerHTML = html;
  }} else {{
    // ── Standard type legend for wiki view ──
    const colors = WIKI_COLORS;
    const typeCounts = countTypes(WIKI_DATA.nodes, 'type');
    let html = '<div class="legend-title">Node Types</div><div class="legend-items">';
    for (const [type, color] of Object.entries(colors)) {{
      const count = typeCounts[type] || 0;
      if (count === 0 && type !== 'unknown') continue;
      html += `<div class="legend-item">
        <div class="legend-dot" style="background:${{color}}"></div>
        ${{type.replace(/_/g, ' ')}} <span class="legend-count">(${{count}})</span>
      </div>`;
    }}
    html += '</div>';
    panel.innerHTML = html;
  }}
}}

function countTypes(nodes, key) {{
  const counts = {{}};
  if (!nodes) return counts;
  for (const n of nodes) {{
    const t = n[key] || 'unknown';
    counts[t] = (counts[t] || 0) + 1;
  }}
  return counts;
}}

// ============================================================================
// Stats Bar
// ============================================================================
function updateStatsBar() {{
  const bar = document.getElementById('statsBar');
  let html = '';

  if (currentView === 'lineage') {{
    const data = LINEAGE_DATA;
    html = `
      <div class="stat-item"><div class="stat-value">${{data.nodes.length}}</div><div class="stat-label">Generations</div></div>
      <div class="stat-item"><div class="stat-value">${{data.best_score.toFixed(1)}}</div><div class="stat-label">Best Score</div></div>
      <div class="stat-item"><div class="stat-value">Gen ${{data.best_generation}}</div><div class="stat-label">Best Gen</div></div>
    `;
  }} else {{
    const data = WIKI_DATA;
    const ws = WEB_SEARCH_DATA;
    const paperCount = (ws && ws.papers) ? ws.papers.length : 0;
    const dirCount = (ws && ws.directions) ? ws.directions.length : 0;
    html = `
      <div class="stat-item"><div class="stat-value">${{data.nodes.length}}</div><div class="stat-label">Pages</div></div>
      <div class="stat-item"><div class="stat-value">${{data.edges.length}}</div><div class="stat-label">Links</div></div>
      <div class="stat-item"><div class="stat-value">${{paperCount}}</div><div class="stat-label">Papers</div></div>
      <div class="stat-item"><div class="stat-value">${{dirCount}}</div><div class="stat-label">Directions</div></div>
    `;
  }}

  bar.innerHTML = html;
}}

// ============================================================================
// Sidebar (Node Details)
// ============================================================================
function showNodeDetails(nodeId) {{
  const sidebar = document.getElementById('sidebar');
  const content = document.getElementById('sidebarContent');
  if (!currentGraph || !currentGraph.hasNode(nodeId)) return;

  const attrs = currentGraph.getNodeAttributes(nodeId);
  let html = '';

  if (currentView === 'lineage') {{
    const scoreVal = (attrs.score || 0).toFixed(2);
    const scoreColor = attrs.score > 0 ? '#0969da' : '#cf222e';

    // ── Card 1: Overview + Algorithm Details ──
    html = `<div class="info-card">
      <div class="info-card-title">
        Generation ${{attrs.generation}}
        ${{attrs.isBest ? ' <span style="color:#f59e0b">⭐ Best</span>' : ''}}
      </div>
      <div class="info-card-body">
        <div><strong>Score:</strong> <span style="color:${{scoreColor}};font-weight:700">${{scoreVal}}</span>
          &nbsp; <strong>Type:</strong> ${{attrs.patchType || '?'}}
          &nbsp; <strong>Algo:</strong> ${{attrs.algorithmName || '?'}}</div>
        ${{attrs.nodeError ? '<div style="color:#cf222e;font-size:11px;margin-top:3px">❌ ' + attrs.nodeError + '</div>' : ''}}`;

    // Core insight inline
    if (attrs.coreInsight) {{
      html += `<div style="margin-top:6px;padding:4px 6px;background:#f0f9ff;border-radius:4px;font-size:11px;color:#1e40af">
        💡 ${{attrs.coreInsight}}
      </div>`;
    }}

    // Description inline
    if (attrs.description) {{
      html += `<div style="margin-top:4px;font-size:10px;color:#4b5563;white-space:pre-wrap;max-height:80px;overflow-y:auto">${{attrs.description}}</div>`;
    }}

    // Key innovations inline
    const innovations = attrs.keyInnovations || [];
    if (innovations.length > 0) {{
      html += '<div style="margin-top:6px;border-top:1px solid #e5e7eb;padding-top:4px">';
      for (const innov of innovations) {{
        html += `<div style="margin-bottom:3px">
          <span style="font-weight:600;font-size:10px;color:#0969da">${{innov.name}}</span>
          <span style="font-size:10px;color:#6b7280"> — ${{innov.description}}</span>
        </div>`;
      }}
      html += '</div>';
    }}

    html += '</div></div>';

    // ── Card 2: Metrics + Lineage ──
    const budgets = attrs.perBudgetGmv || {{}};
    const budgetKeys = Object.keys(budgets);
    const inEdges = currentGraph.inEdges(nodeId);
    const outEdges = currentGraph.outEdges(nodeId);

    if (budgetKeys.length > 0 || inEdges.length > 0 || outEdges.length > 0) {{
      html += '<div class="info-card"><div class="info-card-body" style="padding:6px 8px">';

      // Per-budget GMV as compact row
      if (budgetKeys.length > 0) {{
        html += '<div style="font-size:10px;font-weight:600;color:#374151;margin-bottom:2px">📊 Evaluation metrics</div>';
        html += '<div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:4px">';
        for (const key of budgetKeys) {{
          const val = budgets[key];
          html += `<span style="font-size:10px"><span style="color:#656d76">${{key}}:</span> <strong>${{typeof val === 'number' ? val.toFixed(1) : val}}</strong></span>`;
        }}
        html += '</div>';
      }}

      // Lineage compact
      if (inEdges.length > 0 || outEdges.length > 0) {{
        html += '<div style="font-size:10px;font-weight:600;color:#374151;margin-top:4px">🧬 Lineage</div>';
        for (const e of inEdges) {{
          const parent = currentGraph.source(e);
          const pAttrs = currentGraph.getNodeAttributes(parent);
          html += `<div style="font-size:10px">← Gen ${{pAttrs.generation}} (${{(pAttrs.score || 0).toFixed(1)}})</div>`;
        }}
        for (const e of outEdges) {{
          const child = currentGraph.target(e);
          const cAttrs = currentGraph.getNodeAttributes(child);
          html += `<div style="font-size:10px">→ Gen ${{cAttrs.generation}} (${{(cAttrs.score || 0).toFixed(1)}})</div>`;
        }}
      }}

      html += '</div></div>';
    }}
  }} else if (currentView === 'wiki') {{
    html = `
      <div class="info-card">
        <div class="info-card-title">${{attrs.label || nodeId}}</div>
        <div class="info-card-body">
          <div><strong>Type:</strong> <span class="info-tag" style="background:${{WIKI_COLORS[attrs.pageType] || '#94a3b8'}}33;color:${{WIKI_COLORS[attrs.pageType] || '#94a3b8'}}">${{(attrs.pageType || '?').replace(/_/g, ' ')}}</span></div>
          ${{attrs.contentPreview ? '<div style="margin-top:8px;font-size:11px;color:#8b949e;white-space:pre-wrap">' + attrs.contentPreview + '</div>' : ''}}
        </div>
      </div>
    `;
    const neighbors = currentGraph.neighbors(nodeId);
    if (neighbors.length > 0) {{
      html += '<div class="info-card"><div class="info-card-title">Linked Pages</div><div class="info-card-body">';
      for (const n of neighbors) {{
        const nAttrs = currentGraph.getNodeAttributes(n);
        html += `<div style="margin:2px 0"><span class="legend-dot" style="background:${{nAttrs.color}};display:inline-block;width:6px;height:6px;border-radius:50%;margin-right:4px"></span>${{nAttrs.label || n}}</div>`;
      }}
      html += '</div></div>';
    }}
  }}

  content.innerHTML = html;
  sidebar.classList.add('visible');
}}

function toggleSidebar() {{
  const sidebar = document.getElementById('sidebar');
  sidebar.classList.toggle('visible');
}}

// ============================================================================
// Zoom Controls
// ============================================================================
function zoomIn() {{
  if (sigmaInstance) {{
    const camera = sigmaInstance.getCamera();
    camera.animatedZoom({{ duration: 200 }});
  }}
}}

function zoomOut() {{
  if (sigmaInstance) {{
    const camera = sigmaInstance.getCamera();
    camera.animatedUnzoom({{ duration: 200 }});
  }}
}}

function resetZoom() {{
  if (sigmaInstance) {{
    const camera = sigmaInstance.getCamera();
    camera.animatedReset({{ duration: 300 }});
  }}
}}

// ============================================================================
// Filter Panel
// ============================================================================
function updateFilterPanel() {{
  const panel = document.getElementById('filterPanel');
  if (!currentGraph || currentGraph.order === 0) {{
    panel.innerHTML = '';
    return;
  }}

  // Count nodes per type
  const typeCounts = {{}};
  currentGraph.forEachNode((node, attrs) => {{
    const nodeType = attrs.pageType || attrs.patchType || 'unknown';
    typeCounts[nodeType] = (typeCounts[nodeType] || 0) + 1;
  }});

  const colors = currentView === 'lineage' ? LINEAGE_COLORS : WIKI_COLORS;

  // Initialize filters: lineage → all visible; wiki → only core knowledge types
  const wikiDefaultVisible = new Set(['analysis', 'effective_pattern', 'failure_pattern', 'operator_insight']);
  for (const type of Object.keys(typeCounts)) {{
    if (typeFilters[type] === undefined) {{
      typeFilters[type] = currentView === 'lineage' ? true : wikiDefaultVisible.has(type);
    }}
  }}

  let html = '<div class="filter-title">Filter by Type</div><div class="filter-items">';
  for (const [type, count] of Object.entries(typeCounts).sort((a, b) => b[1] - a[1])) {{
    const color = colors[type] || '#94a3b8';
    const checked = typeFilters[type] !== false ? 'checked' : '';
    html += `<label class="filter-item">
      <input type="checkbox" ${{checked}} onchange="toggleTypeFilter('${{type}}', this.checked)">
      <div class="legend-dot" style="background:${{color}}"></div>
      ${{type.replace(/_/g, ' ')}}
      <span class="count">${{count}}</span>
    </label>`;
  }}
  html += '</div>';
  panel.innerHTML = html;
}}

function toggleTypeFilter(type, visible) {{
  typeFilters[type] = visible;
  if (sigmaInstance) sigmaInstance.refresh();
}}

// ============================================================================
// Search
// ============================================================================
function updateSearchBox() {{
  const searchBox = document.getElementById('searchBox');
  searchBox.style.display = 'block';
  document.getElementById('searchInput').value = searchQuery;
}}

function onSearchInput(value) {{
  searchQuery = value.toLowerCase().trim();
  if (sigmaInstance) sigmaInstance.refresh();
}}

// ============================================================================
// View Switching
// ============================================================================
function switchView(view) {{
  currentView = view;
  hoveredNode = null;
  searchQuery = '';
  typeFilters = {{}};  // Reset filters on view change

  // Update tab active state
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelector(`.tab[data-view="${{view}}"]`)?.classList.add('active');

  // Hide sidebar
  document.getElementById('sidebar').classList.remove('visible');

  // Clear search
  const searchInput = document.getElementById('searchInput');
  if (searchInput) searchInput.value = '';

  // Build and render the appropriate graph
  let graph;
  if (view === 'lineage') {{
    graph = buildLineageGraph();
  }} else {{
    graph = buildWikiGraph();
  }}

  renderGraph(graph);
}}

// ============================================================================
// Init
// ============================================================================
document.addEventListener('DOMContentLoaded', () => {{
  switchView(currentView);
}});
</script>
</body>
</html>"""


# ============================================================================
# CLI Entry Point
# ============================================================================

def _find_latest_workspace() -> Optional[str]:
    """Find the most recently created workspace under workspace/."""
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
        description="ADAGE — Interactive Knowledge Graph Visualization"
    )
    parser.add_argument(
        "workspace_dir",
        nargs="?",
        default=None,
        help=(
            "Path to the evolution workspace directory. "
            "If omitted, auto-detects the latest run."
        ),
    )
    parser.add_argument(
        "--gen",
        type=int,
        default=None,
        help="Generation number (kept for API compatibility).",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        default=False,
        help="Open the generated HTML in the default browser.",
    )
    args = parser.parse_args()

    # Resolve workspace
    if args.workspace_dir:
        workspace_dir = os.path.abspath(args.workspace_dir)
    else:
        latest = _find_latest_workspace()
        if latest:
            workspace_dir = os.path.abspath(latest)
            print(f"📂 Auto-detected latest workspace: {workspace_dir}")
        else:
            print(
                "❌ No workspace directory specified and no runs found "
                "under workspace/."
            )
            sys.exit(1)

    if not os.path.isdir(workspace_dir):
        print(f"❌ Workspace directory not found: {workspace_dir}")
        sys.exit(1)

    # Generate HTML
    print("🔬 Generating interactive knowledge graph visualization...")
    html_path = generate_wiki_graph_html(workspace_dir, generation=args.gen)

    if html_path:
        print(f"✅ Wiki graph HTML saved: {html_path}")
        if args.open:
            import webbrowser
            webbrowser.open(f"file://{os.path.abspath(html_path)}")
    else:
        print("❌ Failed to generate visualization.")
        sys.exit(1)


if __name__ == "__main__":
    main()
