"""Blueprint assembler: builds valid JSON from structured LLM output.

Instead of asking the LLM to rewrite the entire blueprint JSON (error-prone),
this module lets the LLM output only the *variable* parts in a structured
JSON format.  The assembler then merges those parts into the parent blueprint,
producing a valid JSON string ready for preflight.

Typical flow
------------
1. LLM receives the current blueprint + available operators.
2. LLM responds with a JSON object containing only the parts it wants to change.
3. ``assemble_blueprint()`` merges the JSON into the parent blueprint,
   producing a valid JSON string ready for preflight.
"""

from __future__ import annotations

import copy
import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core assembler helpers
# ---------------------------------------------------------------------------

def _parse_const_refs(value: Any) -> Any:
    """Ensure ``"!const xxx"`` strings are preserved as-is in the dict.

    In JSON blueprints, ``!const`` references are plain strings like
    ``"!const embed_dim"``.  This function is a no-op pass-through kept
    for API compatibility — the strings are already in the correct format.
    """
    return value

def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge override into base, returning a new dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


_GRAPH_INPUTS = frozenset([
    "states", "actions", "returns_to_go", "timesteps", "attention_mask",
])


def validate_and_fix_node_refs(json_text: str) -> str:
    """Parse a blueprint JSON string, validate node input references,
    auto-fix dangling references, and return the (possibly corrected) JSON.

    Safe to call on any blueprint JSON string (including those produced by
    ``apply_full_patch`` in the fix loop).
    """
    # Strip comments (// and #) that LLMs frequently add to JSON
    json_text = strip_json_comments(json_text)

    try:
        blueprint = json.loads(json_text)
    except Exception:
        return json_text  # can't parse — leave unchanged

    graph = blueprint.get("graph", {})
    if not isinstance(graph, dict):
        return json_text

    nodes = graph.get("nodes", {})
    if not isinstance(nodes, dict) or not nodes:
        return json_text

    graph_inputs = set(_GRAPH_INPUTS)
    train_inputs = graph.get("train", {}).get("inputs", [])
    if isinstance(train_inputs, list):
        graph_inputs.update(train_inputs)

    defined_names = set(nodes.keys()) | graph_inputs
    replacements: Dict[str, str] = {}

    for node_name, node_def in nodes.items():
        if not isinstance(node_def, dict):
            continue
        inputs = node_def.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for param_name, ref_name in inputs.items():
            if not isinstance(ref_name, str):
                continue
            # Self-reference check
            if ref_name == node_name:
                resolved_self = _resolve_self_reference(
                    node_name, param_name, defined_names,
                )
                if resolved_self:
                    replacements[(node_name, param_name, ref_name)] = resolved_self
                    logger.warning(
                        "JSON auto-fix self-ref: node '%s' param '%s': "
                        "'%s' → '%s'",
                        node_name, param_name, ref_name, resolved_self,
                    )
                continue
            if ref_name in defined_names:
                continue
            resolved = _resolve_dangling_ref(
                ref_name, node_name, param_name, nodes, defined_names,
            )
            if resolved is not None:
                replacements[(node_name, param_name, ref_name)] = resolved
                logger.warning(
                    "JSON auto-fix: node '%s' param '%s': "
                    "'%s' → '%s'",
                    node_name, param_name, ref_name, resolved,
                )

    if not replacements:
        return json_text

    # Apply replacements directly on the parsed blueprint structure.
    # This avoids false positives from simple string-replace on JSON text.
    for (target_node, target_param, _old_ref), new_ref in replacements.items():
        if target_node in nodes and "inputs" in nodes[target_node]:
            nodes[target_node]["inputs"][target_param] = new_ref

    blueprint["graph"]["nodes"] = nodes
    return json.dumps(blueprint, indent=2, ensure_ascii=False)


# Keep old name as alias for backward compatibility
validate_and_fix_yaml_node_refs = validate_and_fix_node_refs


def _validate_and_fix_node_refs(
    nodes: Dict[str, Any],
    train_inputs: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Validate that every input reference points to a defined node or
    graph input, and attempt to auto-fix broken references.

    When the LLM renames a node (e.g. ``gated_output`` → ``budget_gate``)
    but forgets to update downstream references, this function detects the
    dangling reference and tries to resolve it by:

    1. Checking if a node with the same ``class_path`` exists under a
       different name (the LLM renamed the node).
    2. Fuzzy-matching the reference against all available node names
       (e.g. ``value_pred`` → ``value_head``).

    Returns a (possibly mutated) copy of *nodes* with fixes applied.
    """
    from difflib import SequenceMatcher

    nodes = copy.deepcopy(nodes)
    defined_names = set(nodes.keys()) | _GRAPH_INPUTS
    if train_inputs:
        defined_names.update(train_inputs)

    for node_name, node_def in nodes.items():
        inputs = node_def.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for param_name, ref_name in list(inputs.items()):
            if not isinstance(ref_name, str):
                continue

            # --- Self-reference detection ---
            # A node must NOT reference itself as an input source
            # (creates a cycle of length 1 that execute_graph cannot resolve).
            if ref_name == node_name:
                # Try to resolve: if param_name matches a data input, use it
                resolved_self = _resolve_self_reference(
                    node_name, param_name, defined_names,
                )
                if resolved_self:
                    logger.warning(
                        "Auto-fixed self-reference in node '%s': "
                        "param '%s' was '%s' → '%s'",
                        node_name, param_name, ref_name, resolved_self,
                    )
                    inputs[param_name] = resolved_self
                else:
                    logger.warning(
                        "Self-reference in node '%s': param '%s' "
                        "references itself. Cannot auto-resolve.",
                        node_name, param_name,
                    )
                continue

            if ref_name in defined_names:
                continue

            # --- Dangling reference detected ---
            resolved = _resolve_dangling_ref(
                ref_name, node_name, param_name, nodes, defined_names
            )
            if resolved is not None:
                logger.warning(
                    "Auto-fixed dangling reference in node '%s': "
                    "'%s' → '%s' (param '%s')",
                    node_name, ref_name, resolved, param_name,
                )
                inputs[param_name] = resolved
            else:
                logger.warning(
                    "Dangling reference in node '%s': param '%s' "
                    "refers to '%s' which is not defined. "
                    "Available: %s",
                    node_name, param_name, ref_name,
                    sorted(defined_names),
                )

    return nodes


def _resolve_self_reference(
    node_name: str,
    param_name: str,
    defined_names: set,
) -> Optional[str]:
    """Try to resolve a self-reference by matching the node name to a data input.

    Common pattern: LLM writes node 'reward_loss' with input
    {"targets": "reward_loss"} when it should be {"targets": "rewards"}.

    Resolution strategy (in priority order):
    1. If param_name itself is a valid data input, use it.
    2. For loss nodes: strip "_loss" suffix from node_name and find a matching
       data input (e.g., "reward_loss" → "reward" → matches "rewards").
    3. Fuzzy match the node_name (minus "_loss") against data inputs.
    """
    from difflib import SequenceMatcher

    # All possible sources (other nodes + data inputs, minus self)
    candidates = defined_names - {node_name}

    # Strategy 1: param_name itself is a valid source
    if param_name in candidates:
        return param_name

    # Strategy 2: For loss nodes, derive the intended target from node_name
    # e.g., "reward_loss" → "reward" → look for "rewards"
    #        "next_state_loss" → "next_state" → look for "next_state_predictor"
    base_name = node_name
    for suffix in ("_loss", "_head", "_pred"):
        if base_name.endswith(suffix):
            base_name = base_name[:-len(suffix)]
            break

    # Try exact and plural forms of base_name
    for variant in [base_name, base_name + "s", base_name + "_true"]:
        if variant in candidates and variant != node_name:
            return variant

    # Strategy 3: Fuzzy match base_name (not param_name) against candidates
    # This is better because node_name usually encodes the semantic intent
    best_match = None
    best_score = 0.0
    for candidate in candidates:
        # Skip other nodes that are likely not data sources for a loss
        score = SequenceMatcher(
            None, base_name.lower(), candidate.lower()
        ).ratio()
        if score > best_score:
            best_score = score
            best_match = candidate

    if best_score >= 0.6:
        return best_match

    return None


def _resolve_dangling_ref(
    ref_name: str,
    consumer_node: str,
    param_name: str,
    nodes: Dict[str, Any],
    defined_names: set,
) -> Optional[str]:
    """Try to resolve a dangling reference to the correct node name.

    Returns the corrected name, or None if no confident match is found.
    """
    from difflib import SequenceMatcher

    candidates = sorted(defined_names - _GRAPH_INPUTS)

    # Strategy 1: exact substring match (e.g. "gated_output" vs "budget_gate"
    # won't match, but "value_pred" vs "value_head" share "value_")
    # Use fuzzy matching with a high threshold.
    best_name = None
    best_ratio = 0.0
    for candidate in candidates:
        ratio = SequenceMatcher(None, ref_name, candidate).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_name = candidate

    if best_ratio >= 0.5 and best_name is not None:
        return best_name

    # Strategy 2: if only one non-input node is unused by any other node's
    # inputs, it's likely the renamed version of the dangling ref.
    all_referenced = set()
    for node_def in nodes.values():
        for inp_val in node_def.get("inputs", {}).values():
            if isinstance(inp_val, str):
                all_referenced.add(inp_val)

    unreferenced_nodes = [
        name for name in candidates
        if name not in all_referenced and name != consumer_node
    ]
    if len(unreferenced_nodes) == 1:
        return unreferenced_nodes[0]

    return None


# ---------------------------------------------------------------------------
# JSON parsing from LLM response
# ---------------------------------------------------------------------------

def parse_structured_response(
    response_text: str,
) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]], Optional[str]]:
    """Parse a structured LLM response containing JSON blueprint spec.

    Expected format:
    <NAME>...</NAME>
    <DESCRIPTION>...</DESCRIPTION>
    <BLUEPRINT>
    ```json
    { "constants": {...}, "graph_nodes": {...}, ... }
    ```
    </BLUEPRINT>
    <CODE>
    ```python
    # optional new operator code
    ```
    </CODE>

    Returns:
        Tuple of (name, description, structured_dict, python_code).
    """
    name = _extract_tag(response_text, "NAME")
    description = _extract_tag(response_text, "DESCRIPTION")

    # Extract JSON from <BLUEPRINT> block
    structured_dict = None
    blueprint_block = _extract_tag(response_text, "BLUEPRINT")
    if blueprint_block:
        # Try to extract JSON from code fence
        json_text = _extract_code_fence(blueprint_block, "json")
        if json_text is None:
            # Try without code fence — maybe it's raw JSON
            json_text = blueprint_block.strip()

        # Strip comments (// and #) that LLMs frequently add to JSON
        json_text = strip_json_comments(json_text)

        try:
            structured_dict = json.loads(json_text)
        except json.JSONDecodeError as exc:
            logger.warning(f"Failed to parse structured JSON: {exc}")
            # Try to fix common JSON issues
            structured_dict = _try_fix_json(json_text)

    # Extract Python code from <CODE> block — support multiple fences
    python_code = None
    code_block = _extract_tag(response_text, "CODE")
    if code_block:
        # Try to extract ALL python code fences and merge them
        all_fences = _extract_all_code_fences(code_block, "python")
        if all_fences:
            python_code = "\n\n".join(all_fences)
            if len(all_fences) > 1:
                logger.info(
                    "Extracted %d python code fences from <CODE> block",
                    len(all_fences),
                )
        elif python_code is None:
            # Check if the block itself looks like Python
            if re.search(r"^\s*(class |def |import )", code_block, re.MULTILINE):
                python_code = code_block.strip()

    # Fallback: look for python fences outside <CODE> tag (but not inside
    # <BLUEPRINT>) in case the LLM put code outside the tag.
    if python_code is None:
        blueprint_block = _extract_tag(response_text, "BLUEPRINT")
        search_text = response_text
        if blueprint_block:
            search_text = response_text.replace(blueprint_block, "")
        bare_fences = _extract_all_code_fences(search_text, "python")
        if bare_fences:
            python_code = "\n\n".join(bare_fences)

    return name, description, structured_dict, python_code


def _extract_tag(text: str, tag: str) -> Optional[str]:
    """Extract content between <TAG>...</TAG> markers.

    Handles the common LLM failure mode where the closing tag is missing.
    In that case, falls back to using the next XML-style opening tag
    as the boundary.
    """
    # Primary: exact open/close match
    pattern = re.compile(
        rf"<{tag}>\s*(.*?)\s*</{tag}>", re.DOTALL | re.IGNORECASE
    )
    match = pattern.search(text)
    if match:
        return match.group(1).strip()

    # Fallback: closing tag missing — use next <TAG> as boundary
    open_pattern = re.compile(rf"<{tag}>", re.IGNORECASE)
    open_match = open_pattern.search(text)
    if open_match is None:
        return None
    after_open = open_match.end()
    # Find the next XML-style opening tag (not a closing tag)
    next_tag = re.search(r"<(?!/)([A-Z_]+)>", text[after_open:])
    if next_tag:
        boundary = after_open + next_tag.start()
        extracted = text[after_open:boundary].strip()
        if extracted:
            logger.debug(
                "Fallback extraction for <%s>: closing tag not found, "
                "used next tag <%s> as boundary",
                tag, next_tag.group(1),
            )
            return extracted

    # Last resort: take everything after the open tag
    extracted = text[after_open:].strip()
    return extracted if extracted else None


def _extract_code_fence(text: str, language: str) -> Optional[str]:
    """Extract content from a code fence block.

    If multiple code fences of the same language exist, returns the first one.
    Use ``_extract_all_code_fences`` to get all of them.
    """
    pattern = re.compile(
        rf"```{language}\s*\n(.*?)```", re.DOTALL
    )
    match = pattern.search(text)
    return match.group(1).strip() if match else None


def _extract_all_code_fences(text: str, language: str) -> List[str]:
    """Extract ALL code fence blocks of a given language.

    LLMs often return multiple code blocks (one per operator class).
    """
    pattern = re.compile(
        rf"```{language}\s*\n(.*?)```", re.DOTALL
    )
    return [m.strip() for m in pattern.findall(text) if m.strip()]


def strip_json_comments(text: str) -> str:
    """Remove JavaScript-style comments from a JSON string.

    LLMs frequently produce JSON with ``//`` single-line comments or
    ``#`` hash comments, which are not valid in standard JSON.  This
    function strips them while respecting quoted strings (i.e. comments
    inside string values are preserved).

    Also removes trailing commas before ``}`` or ``]``, another common
    LLM artifact.

    This is safe to call on already-clean JSON — it will return the
    input unchanged.
    """
    # Strip // comments (respecting quoted strings)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        cleaned_lines.append(_strip_line_comment(line))
    result = "\n".join(cleaned_lines)

    # Strip # comments (respecting quoted strings)
    lines = result.split("\n")
    cleaned_lines = []
    for line in lines:
        cleaned_lines.append(_strip_hash_comment(line))
    result = "\n".join(cleaned_lines)

    # Remove trailing commas before } or ]
    result = re.sub(r",\s*([}\]])", r"\1", result)

    return result


def _try_fix_json(text: str) -> Optional[Dict[str, Any]]:
    """Attempt to fix common JSON issues from LLM output.

    Applies a chain of format-level transforms — each one is a pure
    text-normalisation step that does not introduce domain knowledge —
    and returns the first parse that succeeds.  Transforms applied (in
    order, cumulatively):

    1. Strip ``//`` and ``#`` comments; remove trailing commas.
    2. Strip ``#`` comments a second time (rare LLM-generated edge case).
    3. Normalise typographic / smart quotes (``“ ” ‘ ’``) to ASCII.
    4. Truncate to the first complete top-level JSON object (handles the
       ``json.JSONDecodeError: Extra data`` case where the LLM appended a
       second object or trailing prose).
    5. Last-resort: if the text contains no double-quote characters at
       all, treat it as Python-dict style and swap single quotes for
       double quotes.  Skipped when ANY double quote is present, to
       avoid corrupting strings that legitimately contain apostrophes.

    None of these introduce algorithm or task knowledge — they are pure
    format reconciliation between LLM-natural output and strict JSON.
    """
    candidates: List[str] = []

    # Transform 1: strip comments + trailing commas (already implemented)
    cleaned = strip_json_comments(text)
    candidates.append(cleaned)

    # Transform 2: second-pass hash comment strip (legacy behaviour)
    lines2 = cleaned.split("\n")
    cleaned2 = "\n".join(_strip_hash_comment(line) for line in lines2)
    if cleaned2 != cleaned:
        candidates.append(cleaned2)

    # Transform 3: ASCII-fold typographic quotes
    base_for_quotes = candidates[-1]
    quote_folded = (
        base_for_quotes
        .replace("“", '"')   # left double quotation mark
        .replace("”", '"')   # right double quotation mark
        .replace("‘", "'")   # left single quotation mark
        .replace("’", "'")   # right single quotation mark
    )
    if quote_folded != base_for_quotes:
        candidates.append(quote_folded)

    # Transform 4: truncate to first complete top-level JSON object.
    # ``json.JSONDecoder().raw_decode`` parses one value and reports the
    # position where parsing stopped; if extra content follows, we keep
    # only the part that parsed.
    base_for_trunc = candidates[-1]
    trunc_candidate = _truncate_to_first_json(base_for_trunc)
    if trunc_candidate is not None and trunc_candidate != base_for_trunc:
        candidates.append(trunc_candidate)

    # Transform 5: Python-dict style → JSON (single → double quotes).
    # Only safe when no double quotes are present (so we know we aren't
    # corrupting string content).
    base_for_singles = candidates[-1]
    if '"' not in base_for_singles and "'" in base_for_singles:
        candidates.append(base_for_singles.replace("'", '"'))

    # Try each candidate in order; return the first that parses.
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _truncate_to_first_json(text: str) -> Optional[str]:
    """Return the substring corresponding to the first parseable JSON value.

    Uses ``json.JSONDecoder().raw_decode`` to locate the first complete
    JSON object/array in the input.  When the input is a single object
    followed by trailing content (the common LLM artifact behind
    ``JSONDecodeError: Extra data``), this returns just the leading
    object so that downstream consumers ignore the trailing noise.

    Returns the truncated string, or ``None`` if no valid JSON value
    starts within the leading whitespace.
    """
    stripped = text.lstrip()
    if not stripped:
        return None
    leading_ws_len = len(text) - len(stripped)
    try:
        _, end_pos = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError:
        return None
    return text[: leading_ws_len + end_pos]


def _strip_line_comment(line: str) -> str:
    """Remove a trailing // comment from a JSON line, respecting strings."""
    in_string = False
    escape_next = False
    for i, char in enumerate(line):
        if escape_next:
            escape_next = False
            continue
        if char == "\\":
            escape_next = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if not in_string and char == "/" and i + 1 < len(line) and line[i + 1] == "/":
            return line[:i].rstrip()
    return line


def _strip_hash_comment(line: str) -> str:
    """Remove a trailing # comment from a JSON line, respecting strings."""
    in_string = False
    escape_next = False
    for i, char in enumerate(line):
        if escape_next:
            escape_next = False
            continue
        if char == "\\":
            escape_next = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if not in_string and char == "#":
            return line[:i].rstrip()
    return line


# ---------------------------------------------------------------------------
# Trainable-nodes sanitizer
# ---------------------------------------------------------------------------

# Class paths known to have NO learnable parameters.
# Nodes using these operators should never appear in trainable_nodes.
_PARAMETER_FREE_CLASS_PATHS = frozenset([
    "lib.modules.ops.Identity",
    "lib.modules.ops.Add",
    "lib.modules.ops.Concat",
    "lib.modules.ops.StateExtractor",
    "lib.modules.losses.MaskedMSELoss",
])


def _sanitize_trainable_nodes(blueprint: Dict[str, Any]) -> None:
    """Remove parameter-free nodes from trainable_nodes in-place.

    LLMs frequently include nodes like Identity, Add, Concat,
    StateExtractor, or loss nodes in ``trainable_nodes`` despite prompt
    instructions.  These nodes have no learnable parameters, so training
    them is a no-op.  We silently remove them to keep the blueprint clean
    and avoid confusing downstream training logic.
    """
    graph = blueprint.get("graph", {})
    if not isinstance(graph, dict):
        return

    nodes = graph.get("nodes", {})
    if not isinstance(nodes, dict):
        return

    stages = graph.get("training_stages", [])
    if not isinstance(stages, list):
        return

    for stage in stages:
        if not isinstance(stage, dict):
            continue
        trainable = stage.get("trainable_nodes", [])
        if not isinstance(trainable, list):
            continue

        filtered = []
        removed = []
        for node_name in trainable:
            node_def = nodes.get(node_name, {})
            class_path = node_def.get("class_path", "") if isinstance(node_def, dict) else ""
            if class_path in _PARAMETER_FREE_CLASS_PATHS:
                removed.append(f"{node_name} ({class_path})")
            else:
                filtered.append(node_name)

        if removed:
            logger.info(
                "Auto-removed parameter-free nodes from trainable_nodes "
                "in stage '%s': %s",
                stage.get("name", "?"),
                ", ".join(removed),
            )
            stage["trainable_nodes"] = filtered


# ---------------------------------------------------------------------------
# Core assembler: merge structured LLM output into parent blueprint
# ---------------------------------------------------------------------------

def assemble_blueprint(
    parent_json_text: str,
    structured_dict: Dict[str, Any],
) -> str:
    """Merge a structured LLM response into the parent blueprint JSON.

    The *structured_dict* typically contains partial updates such as::

        {
            "meta": {"algorithm_name": "..."},
            "design": {"core_insight": "..."},
            "constants": {"embed_dim": 128},
            "graph_nodes": {
                "new_node": {"class_path": "...", ...}
            }
        }

    The assembler deep-merges these into the parent blueprint, producing
    a complete, valid JSON string.

    Args:
        parent_json_text: The parent blueprint as a JSON string.
        structured_dict: Partial blueprint updates from the LLM.

    Returns:
        The merged blueprint as a JSON string.
    """
    try:
        parent_bp = json.loads(parent_json_text)
    except json.JSONDecodeError:
        logger.error("Failed to parse parent blueprint JSON")
        raise

    # Deep-merge top-level sections that the LLM may have updated
    for section in ("meta", "design", "constants"):
        if section in structured_dict:
            if section in parent_bp and isinstance(parent_bp[section], dict):
                parent_bp[section] = _deep_merge(
                    parent_bp[section], structured_dict[section]
                )
            else:
                parent_bp[section] = copy.deepcopy(structured_dict[section])

    # Handle graph nodes — the LLM may provide them under "graph_nodes"
    # (flat) or nested under "graph" → "nodes".
    new_nodes = structured_dict.get("graph_nodes")
    if new_nodes is None:
        graph_section = structured_dict.get("graph", {})
        if isinstance(graph_section, dict):
            new_nodes = graph_section.get("nodes")

    if new_nodes and isinstance(new_nodes, dict):
        if "graph" not in parent_bp:
            parent_bp["graph"] = {}
        if "nodes" not in parent_bp["graph"]:
            parent_bp["graph"]["nodes"] = {}

        # Preserve parent init_args before replacement.
        # LLMs frequently omit init_args (which contain !const references)
        # when rewriting the full blueprint, causing instantiation failures.
        # We recover these from the parent for nodes that exist in both
        # old and new but lost their init_args.
        parent_nodes = parent_bp["graph"]["nodes"]

        # Full replacement: the LLM is instructed to provide ALL nodes
        # (both changed and unchanged).  Using replacement instead of
        # merge ensures that the LLM explicitly considers all node
        # interdependencies (inputs, dimensions, forward() params),
        # which dramatically reduces errors from stale references.
        parent_bp["graph"]["nodes"] = copy.deepcopy(new_nodes)

        # Recover missing init_args from parent nodes.
        for node_name, node_def in parent_bp["graph"]["nodes"].items():
            if not isinstance(node_def, dict):
                continue
            if "init_args" in node_def and node_def["init_args"]:
                continue  # Node already has init_args
            # Check if parent had init_args for this node
            parent_node = parent_nodes.get(node_name)
            if (
                parent_node
                and isinstance(parent_node, dict)
                and parent_node.get("init_args")
                and node_def.get("class_path") == parent_node.get("class_path")
            ):
                node_def["init_args"] = copy.deepcopy(
                    parent_node["init_args"]
                )
                logger.info(
                    "Recovered missing init_args for node '%s' from parent",
                    node_name,
                )

        # Validate and fix dangling node references
        train_inputs = parent_bp.get("graph", {}).get("train", {}).get("inputs", [])
        parent_bp["graph"]["nodes"] = _validate_and_fix_node_refs(
            parent_bp["graph"]["nodes"],
            train_inputs=train_inputs if isinstance(train_inputs, list) else [],
        )

    # Handle training_stages — check structured_dict top-level first,
    # then fall back to graph overrides.
    new_training_stages = structured_dict.get("training_stages")
    if new_training_stages is None:
        graph_section = structured_dict.get("graph", {})
        if isinstance(graph_section, dict):
            new_training_stages = graph_section.get("training_stages")

    if new_training_stages and isinstance(new_training_stages, list):
        if "graph" not in parent_bp:
            parent_bp["graph"] = {}
        parent_bp["graph"]["training_stages"] = copy.deepcopy(
            new_training_stages
        )

    # Warn if graph_nodes were replaced but training_stages were not.
    # The prompts require both to be provided together, so this
    # indicates the LLM ignored the instruction.  We log a warning
    # but do NOT auto-infer trainable_nodes — that would be fragile.
    if new_nodes and not new_training_stages:
        logger.warning(
            "graph_nodes provided without training_stages — "
            "training_stages inherited from parent. This may cause "
            "trainable_nodes to reference stale or parameter-free nodes."
        )

    # Handle graph-level keys other than "nodes" and "training_stages"
    # (e.g. "train", "outputs")
    graph_overrides = structured_dict.get("graph", {})
    if isinstance(graph_overrides, dict):
        for key, value in graph_overrides.items():
            if key in ("nodes", "training_stages"):
                continue  # already handled above
            if "graph" not in parent_bp:
                parent_bp["graph"] = {}
            parent_bp["graph"][key] = copy.deepcopy(value)

    # Auto-filter parameter-free nodes from trainable_nodes.
    # LLMs frequently include nodes like Identity, Add, Concat,
    # StateExtractor, or loss nodes in trainable_nodes despite prompt
    # instructions.  These nodes have no learnable parameters, so
    # including them is harmless but noisy.  We silently remove them
    # to keep the blueprint clean.
    _sanitize_trainable_nodes(parent_bp)

    return json.dumps(parent_bp, indent=2, ensure_ascii=False)
