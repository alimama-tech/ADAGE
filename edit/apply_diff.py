"""Patch application for SEARCH/REPLACE blocks.

This module handles applying SEARCH/REPLACE patches to code files,
with support for indentation correction.

Migrated from shinka.edit.apply_diff to reduce external dependencies.
"""

import re
from pathlib import Path
import difflib
import logging
from typing import Union, Optional, List, Tuple

from utils.languages import get_language_extension

logger = logging.getLogger(__name__)

PATCH_PATTERN = re.compile(
    r"<{7}\s*SEARCH\s*\n(.*?)\n\s*={7}\s*\n(.*?)\n\s*>{7}\s*REPLACE\s*",
    re.DOTALL,
)


EVOLVE_START = re.compile(r"(?:#|//|)?\s*EVOLVE-BLOCK-START")
EVOLVE_END = re.compile(r"(?:#|//|)?\s*EVOLVE-BLOCK-END")

def _mutable_ranges(text: str) -> list[tuple[int, int]]:
    """Return index ranges that are legal to edit.

    If EVOLVE-BLOCK markers are present, only the marked regions are
    mutable.  Otherwise the **entire text** is mutable (used by the
    JSON blueprint workflow where the whole file is evolvable).
    """
    # Collect all markers with their positions and types
    markers = []
    for m in EVOLVE_START.finditer(text):
        markers.append((m.end(), "start"))
    for m in EVOLVE_END.finditer(text):
        markers.append((m.start(), "end"))

    if not markers:
        # No EVOLVE-BLOCK markers → entire text is mutable
        return [(0, len(text))]

    # Sort by position to handle both sequential and nested blocks
    markers.sort(key=lambda x: x[0])

    spans = []
    stack = []
    for pos, marker_type in markers:
        if marker_type == "start":
            stack.append(pos)
        elif marker_type == "end" and stack:
            start = stack.pop()
            spans.append((start, pos))

    return spans


def _inside(span: tuple[int, int], ranges: list[tuple[int, int]]) -> bool:
    """True if span is fully contained in one of the ranges."""
    return any(span[0] >= a and span[1] <= b for a, b in ranges)


def _strip_trailing_whitespace(text: str) -> str:
    """Strip trailing whitespace from each line in the text."""
    return "\n".join(line.rstrip() for line in text.splitlines())


def _detect_indent_unit(lines: list[str]) -> int:
    """Detect the indentation unit (e.g. 2 or 4 spaces) from a list of lines.

    Looks at the GCD of all non-zero indentation levels to determine the
    base indent step.  Falls back to 2 if no indentation is found.
    """
    from math import gcd
    indents = set()
    for line in lines:
        if line.strip():
            indent = len(line) - len(line.lstrip())
            if indent > 0:
                indents.add(indent)
    if not indents:
        return 2
    result = 0
    for ind in indents:
        result = gcd(result, ind)
    return result if result > 0 else 2


def _find_indented_match(search_text: str, original_text: str) -> tuple[str, int]:
    """
    Try to find search_text in original_text, and if not found, try to find
    it with proper indentation. Returns (matched_text, position) or ("", -1).

    Handles two common LLM mistakes:
    1. Uniform indent offset (e.g. search has 0-indent but original has 4)
    2. Different indent *unit* (e.g. search uses 4-space indent but original
       uses 2-space indent, so relative levels are scaled differently)
    """
    # Handle empty search text
    if not search_text.strip():
        return "", -1

    # First try exact match
    pos = original_text.find(search_text)
    if pos != -1:
        return search_text, pos

    # If not found, try to find the first line with different indentation
    search_lines = search_text.splitlines()
    if not search_lines:
        return "", -1

    first_search_line = search_lines[0].strip()
    if not first_search_line:
        return "", -1

    # Detect the indent unit used in the search text
    search_indent_unit = _detect_indent_unit(search_lines)
    # Get the base indent of the first search line
    first_search_indent = len(search_lines[0]) - len(search_lines[0].lstrip())

    # Look for the first line in the original text
    original_lines = original_text.splitlines()
    for i, line in enumerate(original_lines):
        if line.strip() == first_search_line:
            # Found a potential match, get its indentation
            target_base_indent = len(line) - len(line.lstrip())

            # Detect the indent unit used in the surrounding original text
            # Use a window around the match for better detection
            context_start = max(0, i - 5)
            context_end = min(len(original_lines), i + len(search_lines) + 5)
            original_indent_unit = _detect_indent_unit(
                original_lines[context_start:context_end]
            )

            # Strategy 1: Simple offset (original logic) — shift all lines
            # by the same amount
            indented_search_lines = []
            indent_str = line[:target_base_indent]
            for j, search_line in enumerate(search_lines):
                if j == 0:
                    indented_search_lines.append(indent_str + search_line.strip())
                else:
                    search_line_indent = len(search_line) - len(search_line.lstrip())
                    if search_line.strip():
                        indented_search_lines.append(
                            indent_str + " " * search_line_indent + search_line.strip()
                        )
                    else:
                        indented_search_lines.append("")

            indented_search = "\n".join(indented_search_lines)
            indented_pos = original_text.find(indented_search)
            if indented_pos != -1:
                return indented_search, indented_pos

            # Strategy 2: Rescale indent levels — when the search text uses
            # a different indent unit (e.g. 4 spaces) than the original
            # (e.g. 2 spaces), compute each line's indent *level* relative
            # to the first line and re-apply using the original's unit.
            if search_indent_unit != original_indent_unit or first_search_indent != target_base_indent:
                rescaled_lines = []
                for j, search_line in enumerate(search_lines):
                    if not search_line.strip():
                        rescaled_lines.append("")
                        continue
                    abs_indent = len(search_line) - len(search_line.lstrip())
                    # Relative indent from the first search line
                    relative_indent = abs_indent - first_search_indent
                    # Convert to indent levels using search's unit, then
                    # re-apply using original's unit
                    if search_indent_unit > 0 and relative_indent >= 0:
                        indent_levels = relative_indent / search_indent_unit
                        new_indent = target_base_indent + round(indent_levels) * original_indent_unit
                    else:
                        new_indent = target_base_indent + relative_indent
                    new_indent = max(0, new_indent)
                    rescaled_lines.append(" " * new_indent + search_line.strip())

                rescaled_search = "\n".join(rescaled_lines)
                rescaled_pos = original_text.find(rescaled_search)
                if rescaled_pos != -1:
                    return rescaled_search, rescaled_pos

    return "", -1


def _apply_indentation_to_replace_rescaled(
    replace_text: str,
    target_base_indent: int,
    source_base_indent: int,
    source_indent_unit: int,
    target_indent_unit: int,
) -> str:
    """Apply indentation to replace text with indent-unit rescaling.

    When the LLM's SEARCH/REPLACE text uses a different indent unit
    (e.g. 4 spaces) than the original file (e.g. 2 spaces), this function
    rescales each line's indentation proportionally so the replace text
    matches the original file's style.

    Args:
        replace_text: The raw replace text from the LLM.
        target_base_indent: Indentation of the first line in the matched
            original text (in spaces).
        source_base_indent: Indentation of the first line in the LLM's
            search text (in spaces).
        source_indent_unit: Indent unit detected in the LLM's text.
        target_indent_unit: Indent unit detected in the original file.
    """
    if not replace_text.strip():
        return replace_text

    replace_lines = replace_text.splitlines()
    rescaled_lines = []

    for line in replace_lines:
        if not line.strip():
            rescaled_lines.append("")
            continue
        abs_indent = len(line) - len(line.lstrip())
        relative_indent = abs_indent - source_base_indent
        if source_indent_unit > 0 and relative_indent >= 0:
            indent_levels = relative_indent / source_indent_unit
            new_indent = target_base_indent + round(indent_levels) * target_indent_unit
        else:
            new_indent = target_base_indent + relative_indent
        new_indent = max(0, new_indent)
        rescaled_lines.append(" " * new_indent + line.strip())

    return "\n".join(rescaled_lines)


def _clean_evolve_markers(text: str) -> str:
    """Remove EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers from text
    if present."""
    # Remove various forms of EVOLVE markers that might appear in patches
    patterns_to_remove = [
        r"^\s*#\s*EVOLVE-BLOCK-START\s*$",  # Python style
        r"^\s*//\s*EVOLVE-BLOCK-START\s*$",  # C/C++/CUDA style
        r"^\s*EVOLVE-BLOCK-START\s*$",  # Plain text
        r"^\s*#\s*EVOLVE-BLOCK-END\s*$",  # Python style
        r"^\s*//\s*EVOLVE-BLOCK-END\s*$",  # C/C++/CUDA
        r"^\s*EVOLVE-BLOCK-END\s*$",  # Plain text
    ]

    cleaned_text = text
    markers_found = False

    for pattern in patterns_to_remove:
        if re.search(pattern, cleaned_text, flags=re.MULTILINE):
            markers_found = True
            cleaned_text = re.sub(pattern, "", cleaned_text, flags=re.MULTILINE)

    if markers_found:
        logger.debug("Removed EVOLVE-BLOCK markers from patch text")

    return cleaned_text


def _sanitize_llm_artifacts(text: str) -> str:
    """Remove common LLM code-generation artifacts from text.

    Cleans:
    1. Complete Git merge conflict blocks (<<<<<<< ... ======= ... >>>>>>>)
       by keeping only the "theirs" (after =======) version — but ONLY when
       the markers are NOT part of the legitimate SEARCH/REPLACE diff format.
    2. Standalone separator lines (=== or more equals signs, but NOT exactly 7)
    3. Diff-format line prefixes (+/- at line start) when they appear to be artifacts

    IMPORTANT: This function preserves <<<<<<< SEARCH / ======= / >>>>>>> REPLACE
    markers that are part of the legitimate patch format.

    Returns the cleaned text string.
    """
    original_text = text

    # 1. Remove complete merge conflict blocks, but ONLY those that are NOT
    #    legitimate SEARCH/REPLACE blocks. A legitimate block has "SEARCH" on
    #    the <<<<<<< line and "REPLACE" on the >>>>>>> line.
    #    We match blocks where the marker lines do NOT contain SEARCH/REPLACE.
    merge_conflict_block = re.compile(
        r"<{7}(?!.*SEARCH)[^\n]*\n"  # <<<<<<< marker WITHOUT "SEARCH"
        r"(.*?)"                      # "ours" content (to be discarded)
        r"\n={7}\n"                   # ======= separator
        r"(.*?)"                      # "theirs" content (to be kept)
        r"\n>{7}(?!.*REPLACE)[^\n]*", # >>>>>>> marker WITHOUT "REPLACE"
        re.DOTALL
    )
    if merge_conflict_block.search(text):
        text = merge_conflict_block.sub(r"\2", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        logger.warning("Removed merge conflict blocks from patch text (kept 'theirs' version)")

    # 2. Remove standalone <<<<<<< and >>>>>>> lines that might be orphaned,
    #    but NOT those that are part of SEARCH/REPLACE format.
    orphan_markers = re.compile(
        r"^(<{7}(?!.*SEARCH)|>{7}(?!.*REPLACE))[^\n]*$", re.MULTILINE
    )
    if orphan_markers.search(text):
        text = orphan_markers.sub("", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        logger.warning("Removed orphaned merge conflict markers from patch text")

    # 3. Remove standalone separator lines with 3-6 or 8+ equals signs
    #    (NOT exactly 7, which is the SEARCH/REPLACE delimiter)
    standalone_separator = re.compile(r"^(={3,6}|={8,})$", re.MULTILINE)
    if standalone_separator.search(text):
        text = standalone_separator.sub("", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        logger.warning("Removed standalone separator lines from patch text")

    # 4. Remove diff-format line prefixes (+/- at start of line).
    #    Heuristic: if more than 10% of non-empty lines start with + or -
    #    (excluding lines like `+=`, `-=`, `+ `, `- ` which are valid Python),
    #    treat them as diff artifacts and strip the leading character.
    diff_line_prefix = re.compile(r"^[+-](?![\s+-])", re.MULTILINE)
    lines = text.split("\n")
    non_empty_lines = [line for line in lines if line.strip()]
    if non_empty_lines:
        diff_prefix_count = sum(
            1 for line in non_empty_lines if diff_line_prefix.match(line)
        )
        ratio = diff_prefix_count / len(non_empty_lines)
        if ratio > 0.1 and diff_prefix_count >= 2:
            cleaned_lines = []
            for line in lines:
                if diff_line_prefix.match(line):
                    cleaned_lines.append(line[1:])
                else:
                    cleaned_lines.append(line)
            text = "\n".join(cleaned_lines)
            logger.warning(
                f"Removed diff-format line prefixes from patch text "
                f"({diff_prefix_count} lines affected)"
            )

    if text != original_text:
        logger.info("Patch text was sanitized before application")

    return text


class PatchError(RuntimeError):
    """Exception raised when patch application fails."""
    pass


def _find_similar_lines(
    search_line: str, original_text: str, max_suggestions: int = 3
) -> List[Tuple[str, int]]:
    """Find similar lines in the original text for suggestions."""
    search_line_clean = search_line.strip()
    if not search_line_clean:
        return []

    original_lines = original_text.splitlines()
    similarities = []

    for i, line in enumerate(original_lines):
        line_clean = line.strip()
        if not line_clean:
            continue

        # Calculate similarity ratio
        ratio = difflib.SequenceMatcher(None, search_line_clean, line_clean).ratio()
        if ratio > 0.6:  # Only suggest lines with >60% similarity
            similarities.append((line, i + 1, ratio))

    # Sort by similarity and return top suggestions
    similarities.sort(key=lambda x: x[2], reverse=True)
    return [(line, line_num) for line, line_num, _ in similarities[:max_suggestions]]


def _find_best_match_with_diff(
    search_text: str, original_text: str
) -> Optional[Tuple[str, int, List[str]]]:
    """Find the best matching block and return a diff comparison."""
    search_lines = search_text.strip().splitlines()
    if not search_lines:
        return None

    original_lines = original_text.splitlines()
    search_len = len(search_lines)

    best_match = None
    best_ratio = 0.0
    best_start_line = 0

    # Look for the best matching block of the same length
    for i in range(len(original_lines) - search_len + 1):
        candidate_lines = original_lines[i : i + search_len]

        # Calculate similarity for the entire block
        candidate_text = "\n".join(candidate_lines)
        search_block = "\n".join(search_lines)

        ratio = difflib.SequenceMatcher(None, search_block, candidate_text).ratio()

        if ratio > best_ratio and ratio > 0.7:  # Require >70% similarity
            best_ratio = ratio
            best_match = candidate_lines
            best_start_line = i + 1

    if best_match is None:
        return None

    # Generate unified diff
    search_lines_labeled = [f"  {line}" for line in search_lines]
    match_lines_labeled = [f"  {line}" for line in best_match]

    diff_lines = list(
        difflib.unified_diff(
            search_lines_labeled,
            match_lines_labeled,
            fromfile="Search Pattern",
            tofile=f"Actual Code (line {best_start_line})",
            lineterm="",
            n=0,  # No context lines needed since we're showing the full blocks
        )
    )

    # Remove the file headers and @@ lines for cleaner output
    clean_diff = []
    for line in diff_lines:
        if (
            not line.startswith("---")
            and not line.startswith("+++")
            and not line.startswith("@@")
        ):
            clean_diff.append(line)

    return best_match, best_start_line, clean_diff


def _get_context_lines(
    text: str, position: int, context_lines: int = 2
) -> Tuple[List[str], int]:
    """Get context lines around a position in text."""
    lines = text.splitlines()
    if not lines:
        return [], 0

    # Find which line the position is on
    char_count = 0
    target_line = 0
    for i, line in enumerate(lines):
        if char_count + len(line) + 1 > position:  # +1 for newline
            target_line = i
            break
        char_count += len(line) + 1

    start_line = max(0, target_line - context_lines)
    end_line = min(len(lines), target_line + context_lines + 1)

    context = lines[start_line:end_line]
    return context, start_line + 1


def _get_line_position(text: str, line_num: int) -> int:
    """Get character position of the start of a specific line number (1-based)."""
    lines = text.splitlines(keepends=True)
    if line_num < 1 or line_num > len(lines):
        return 0

    char_pos = 0
    for i in range(line_num - 1):
        char_pos += len(lines[i])
    return char_pos


def _char_to_line_num(text: str, char_pos: int) -> int:
    """Convert character position to line number (1-based)."""
    if char_pos < 0:
        return 1

    lines = text.splitlines(keepends=True)
    current_pos = 0
    for i, line in enumerate(lines):
        if current_pos + len(line) > char_pos:
            return i + 1
        current_pos += len(line)

    return len(lines) if lines else 1


def _create_search_not_found_error(
    search_text: str, original_text: str, mutable_ranges: List[Tuple[int, int]]
) -> str:
    """Create a detailed error message when search text is not found."""
    search_lines = search_text.strip().splitlines()
    if not search_lines:
        return "Empty search text provided"

    first_line = search_lines[0].strip()

    # Find similar lines for suggestions
    similar_lines = _find_similar_lines(first_line, original_text)

    error_parts = [
        "SEARCH text not found in editable regions",
        "",
    ]

    # Show the search text in a more compact way
    if len(search_lines) == 1:
        error_parts.extend(
            [
                f"Looking for: {first_line!r}",
                "",
            ]
        )
    else:
        line_count = len(search_lines)
        error_parts.extend(
            [
                f"Looking for {line_count}-line block starting with: {first_line!r}",
                "",
                "Full search pattern:",
                "```",
                search_text.strip(),
                "```",
                "",
            ]
        )

    # Try to find the best matching block and show a diff
    best_match_result = _find_best_match_with_diff(search_text, original_text)

    if best_match_result:
        best_match, start_line, diff_lines = best_match_result

        # Check if the match is in an editable region
        match_start_pos = _get_line_position(original_text, start_line)
        match_text = "\n".join(best_match)
        match_span = (match_start_pos, match_start_pos + len(match_text))
        in_editable = _inside(match_span, mutable_ranges)
        region_status = "✓ editable" if in_editable else "✗ immutable"

        error_parts.extend(
            [
                f"Found similar code block at line {start_line} ({region_status}):",
                "",
                "Differences between search pattern and actual code:",
                "```diff",
            ]
        )

        error_parts.extend(diff_lines)
        error_parts.extend(
            [
                "```",
                "",
            ]
        )

        if not in_editable:
            error_parts.extend(
                [
                    "⚠️  Note: The similar code is in an immutable region.",
                    "   Look for similar code in the editable regions below.",
                    "",
                ]
            )

    elif similar_lines:
        # Fallback to the old similar lines approach for single-line searches
        error_parts.extend(
            [
                "Found similar text (but not exact match):",
            ]
        )
        for line, line_num in similar_lines:
            # Show if it's in an editable region or not
            line_pos = _get_line_position(original_text, line_num)
            span = (line_pos, line_pos + len(line))
            in_editable = _inside(span, mutable_ranges)
            region_status = "✓ editable" if in_editable else "✗ immutable"
            line_content = line.strip()
            error_parts.append(f"  Line {line_num}: {line_content} ({region_status})")
        error_parts.append("")

    # Show a more focused view of editable regions
    if mutable_ranges:
        error_parts.extend(
            [
                "Editable regions where you can make changes:",
            ]
        )
        for i, (start, end) in enumerate(mutable_ranges[:2]):  # Show max 2 regions
            # Convert char positions to line numbers for display
            start_line = _char_to_line_num(original_text, start)
            end_line = _char_to_line_num(original_text, end)

            error_parts.append(f"  Region {i + 1} (lines {start_line}-{end_line}):")

            # Show a few key lines from this region
            region_text = original_text[start:end].strip()
            region_lines = region_text.splitlines()
            if region_lines:
                # Show first few lines and last few lines if it's long
                if len(region_lines) <= 6:
                    for line in region_lines:
                        error_parts.append(f"    {line}")
                else:
                    for line in region_lines[:3]:
                        error_parts.append(f"    {line}")
                    line_count = len(region_lines) - 6
                    error_parts.append(f"    ... ({line_count} more lines)")
                    for line in region_lines[-3:]:
                        error_parts.append(f"    {line}")
                error_parts.append("")

        if len(mutable_ranges) > 2:
            remaining = len(mutable_ranges) - 2
            error_parts.append(f"  ... and {remaining} more regions")
            error_parts.append("")

    # More actionable suggestions
    if similar_lines:
        error_parts.extend(
            [
                "Quick fixes:",
                "• Check whitespace - search text must match exactly "
                "including spaces/tabs",
                "• Look for typos in the search text",
                "• Try searching for just the first line instead of the full block",
            ]
        )
    else:
        error_parts.extend(
            [
                "Quick fixes:",
                "• Verify the text exists in the file",
                "• Try a smaller, more specific search pattern",
            ]
        )

    return "\n".join(error_parts)


def _create_evolve_block_error(
    matched_text: str,
    position: int,
    original_text: str,
    mutable_ranges: List[Tuple[int, int]],
) -> str:
    """Create a detailed error message for editable-region violations."""
    first_line = matched_text.splitlines()[0] if matched_text.splitlines() else ""

    context_lines, start_line_num = _get_context_lines(original_text, position, 3)

    error_parts = [
        "Attempted to edit outside editable regions",
        "",
        f"Found text: {first_line!r}",
        f"At position: {position}",
        "",
        "Context around found text:",
    ]

    for i, line in enumerate(context_lines):
        line_num = start_line_num + i
        marker = " >>> " if i == len(context_lines) // 2 else "     "
        error_parts.append(f"{marker}Line {line_num:3}: {line}")

    error_parts.extend(
        [
            "",
            "This text was found in a non-editable region.",
        ]
    )

    return "\n".join(error_parts)


def _create_no_evolve_block_error(original_text: str, operation: str) -> str:
    """Create an error message when no EVOLVE-BLOCK regions are found."""
    lines = original_text.splitlines()

    error_parts = [
        f"Cannot perform {operation}: No EVOLVE-BLOCK regions found",
        "",
        "The code must contain EVOLVE-BLOCK regions to be editable.",
        "",
        "Current file structure:",
    ]

    # Show first few lines of the file
    for i, line in enumerate(lines[:10]):
        error_parts.append(f"  Line {i + 1:2}: {line}")

    if len(lines) > 10:
        error_parts.append(f"  ... ({len(lines) - 10} more lines)")

    error_parts.extend(
        [
            "",
            "Expected format:",
            "```",
            "# Your immutable code here",
            "",
            "# EVOLVE-BLOCK-START",
            "# Your editable code goes here",
            "def function():",
            "    pass",
            "# EVOLVE-BLOCK-END",
            "",
            "# More immutable code here",
            "```",
            "",
            "Suggestions:",
            "1. Add EVOLVE-BLOCK-START and EVOLVE-BLOCK-END markers around editable code",
            "2. Ensure the markers are properly formatted (with # for Python, // for C/C++)",
            "3. Check that there's at least one EVOLVE-BLOCK region in the file",
        ]
    )

    return "\n".join(error_parts)


def apply_search_replace(
    patch_text: str,
    original: str,
    strict: bool = True,
) -> tuple[str, int]:
    """
    Apply SEARCH/REPLACE blocks but **only** inside EVOLVE regions.
    Mutable ranges are recalculated after each replacement to account for
    text changes.
    """
    new_text = original
    num_applied = 0
    for block in PATCH_PATTERN.finditer(patch_text):
        search, replace = block.group(1), block.group(2)
        # Clean EVOLVE markers from search and replace text if present
        search = _clean_evolve_markers(search)
        replace = _clean_evolve_markers(replace)
        # Sanitize LLM artifacts (merge conflict markers, diff prefixes) from
        # individual SEARCH/REPLACE blocks. This is critical because LLMs may
        # embed diff-style formatting inside the blocks.
        search = _sanitize_llm_artifacts(search)
        replace = _sanitize_llm_artifacts(replace)

        # Strip trailing whitespace from search and replace blocks
        search = _strip_trailing_whitespace(search)
        replace = _strip_trailing_whitespace(replace)

        # Recalculate mutable ranges based on current text state
        mutable = _mutable_ranges(new_text)

        # ── insertions ───────────────────────────────────────────────────────
        if not search.strip():  # empty SEARCH  → insertion
            # Safe strategy: append inside the final mutable span.
            if not mutable:
                msg = _create_no_evolve_block_error(new_text, "insertion")
                raise PatchError(msg)
            a, b = mutable[-1]
            new_text = new_text[:b] + replace + new_text[b:]
            num_applied += 1
            continue

        # ── replacements ────────────────────────────────────────────────────
        # Try to find the search text, with indentation correction if needed
        matched_search, pos = _find_indented_match(search, new_text)

        if pos == -1:
            if strict:
                msg = _create_search_not_found_error(search, new_text, mutable)
                raise PatchError(msg)
            continue

        span = (pos, pos + len(matched_search))
        if not _inside(span, mutable):
            msg = _create_evolve_block_error(matched_search, pos, new_text, mutable)
            raise PatchError(msg)

        # If we found an indented match, apply same indentation to replace text
        if matched_search != search:
            # Extract indentation from the matched search
            matched_lines = matched_search.splitlines()
            search_lines_raw = search.splitlines()
            if matched_lines and search_lines_raw:
                first_matched_line = matched_lines[0]
                target_base_indent = len(first_matched_line) - len(first_matched_line.lstrip())
                first_search_indent = len(search_lines_raw[0]) - len(search_lines_raw[0].lstrip())

                # Detect indent units to handle rescaling
                search_indent_unit = _detect_indent_unit(search_lines_raw)
                matched_indent_unit = _detect_indent_unit(matched_lines)

                replace = _apply_indentation_to_replace_rescaled(
                    replace, target_base_indent, first_search_indent,
                    search_indent_unit, matched_indent_unit,
                )
                logger.debug("Applied indentation correction to search/replace block")

        new_text = new_text.replace(matched_search, replace, 1)
        num_applied += 1
    return new_text, num_applied


def write_git_diff(
    original: str,
    updated: str,
    filename: str,
    out_path: Union[str, Path],
    context: int = 9999,
) -> Path:
    """
    Save a unified-diff (Git patch) of *filename* to *out_path*.

    Parameters
    ----------
    original : str
        Pre-patch file contents.
    updated : str
        Post-patch file contents.
    filename : str
        Path shown inside the diff headers.
    out_path : Union[str, Path]
        Where to write the `.patch` file.
    context : int, default 3
        Number of unchanged context lines to include (-U).
    """
    patch_lines = difflib.unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        n=context,
    )
    out_path = Path(out_path)
    out_path.write_text("".join(patch_lines), encoding="utf-8")
    return out_path


def apply_diff_patch(
    patch_str: str,
    original_str: Optional[str] = None,
    patch_dir: Optional[Union[str, Path]] = None,
    original_path: Optional[Union[str, Path]] = None,
    language: str = "python",
    verbose: bool = True,
) -> tuple[str, int, Optional[Path], Optional[str], Optional[str], Optional[Path]]:
    """
    Apply SEARCH/REPLACE blocks to old string and optionally emit a `.patch`.
    Returns the updated string, number of patches applied, path to the new
    file (if patch_dir is specified), and an error message string if an
    error occurred (otherwise None).
    """
    # Validate patch_str early
    if patch_str is None or not isinstance(patch_str, str) or not patch_str.strip():
        error_msg = "Patch content is None or empty - LLM may have returned empty response"
        logger.warning(error_msg)
        # Return original content unchanged with error message
        if original_str is not None:
            return original_str, 0, None, error_msg, None, None
        elif original_path is not None:
            original = Path(str(original_path)).read_text("utf-8")
            return original, 0, None, error_msg, None, None
        else:
            return "", 0, None, error_msg, None, None

    if original_str is None and original_path is None:
        raise ValueError("Either original_str or original_path must be provided")
    if original_str is None:
        og_path = Path(str(original_path))
        original = og_path.read_text("utf-8")
    else:
        original = original_str

    # Strip trailing whitespace from original text
    original = _strip_trailing_whitespace(original)

    error_message: Optional[str] = None
    # Init with original content and 0 applied patches in case of error
    updated_content: str = original
    num_applied: int = 0
    output_path: Optional[Path] = None

    # Strip trailing whitespace from patch text
    patch_str = _strip_trailing_whitespace(patch_str)

    # Sanitize LLM artifacts (merge conflict markers, diff prefixes, etc.)
    patch_str = _sanitize_llm_artifacts(patch_str)

    # Remove EVOLVE-BLOCK markers before parsing SEARCH/REPLACE sections.
    patch_str = _clean_evolve_markers(patch_str)

    if patch_dir is not None:
        patch_dir = Path(patch_dir)
        patch_dir.mkdir(parents=True, exist_ok=True)
        # Store the raw search/replace blocks
        patch_path = patch_dir / "search_replace.txt"
        patch_path.write_text(patch_str, "utf-8")

    try:
        # Apply the patch
        applied_content, patches_count = apply_search_replace(patch_str, original)
        updated_content = applied_content
        num_applied = patches_count
    except PatchError as e:
        error_message = str(e)
        # Return original content, 0 applied, no output path, error msg
        return updated_content, 0, None, error_message, None, None

    suffix = f".{get_language_extension(language)}"

    # If successful, proceed to write files if patch_dir is specified
    if patch_dir is not None:
        # Store the original string as a backup file
        backup_path = patch_dir / f"original{suffix}"
        backup_path.write_text(original, "utf-8")

        # Write the updated file
        output_path = patch_dir / f"main{suffix}"
        output_path.write_text(updated_content, "utf-8")

        # Write the git diff if requested
        write_git_diff(
            original,
            updated_content,
            filename=backup_path.name,
            out_path=patch_dir / "edit.diff",
        )
        patch_txt = (patch_dir / "edit.diff").read_text("utf-8")
        # Print the patch file
        if verbose:
            logger.debug(f"Patch file written to: {patch_dir / 'edit.diff'}")
            logger.debug(f"Patch file content:\n{patch_txt}")
        return (
            updated_content,
            num_applied,
            output_path,
            error_message,
            patch_txt,
            patch_dir / "edit.diff",
        )
    else:
        return (updated_content, num_applied, None, error_message, None, None)
