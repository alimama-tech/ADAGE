"""Full rewrite patch application.

This module handles applying full rewrite patches to code files.

Migrated from shinka.edit.apply_full to reduce external dependencies.
"""

import re
from pathlib import Path
from typing import Optional, Union

from .apply_diff import write_git_diff
from utils.languages import get_code_fence_languages, get_language_extension
import logging

logger = logging.getLogger(__name__)

# Patterns for cleaning LLM-generated code artifacts
# Match complete merge conflict blocks: <<<<<<< ... ======= ... >>>>>>>
_MERGE_CONFLICT_BLOCK = re.compile(
    r"<{7}[^\n]*\n"      # <<<<<<< marker line
    r"(.*?)"              # "ours" content (to be discarded)
    r"\n={7}\n"           # ======= separator
    r"(.*?)"              # "theirs" content (to be kept)
    r"\n>{7}[^\n]*",      # >>>>>>> marker line
    re.DOTALL
)
# Match orphaned <<<<<<< and >>>>>>> markers (but NOT =======)
_ORPHAN_MARKERS = re.compile(r"^(<{7}|>{7})[^\n]*$", re.MULTILINE)
# Match standalone separator lines with 3-6 or 8+ equals signs (NOT exactly 7)
_STANDALONE_SEPARATOR = re.compile(r"^(={3,6}|={8,})$", re.MULTILINE)


def _extract_between(
    content: str, start: str, end: str, strip: bool = True
) -> Optional[str]:
    """Extract text between start and end markers.

    This is a simplified version of extract_between from shinka.llm,
    migrated to reduce external dependencies.

    Args:
        content: The input string containing the markers.
        start: The start marker (e.g., "```python").
        end: The end marker (e.g., "```").
        strip: Whether to strip whitespace from the result.

    Returns:
        The extracted text, or None if not found.
    """
    start_idx = content.find(start)
    if start_idx == -1:
        return None

    content_start = start_idx + len(start)
    end_idx = content.find(end, content_start)

    if end_idx == -1:
        return None

    result = content[content_start:end_idx]
    if strip:
        result = result.strip()
    return result


def _sanitize_patch_code(code: str) -> str:
    """Remove common LLM code-generation artifacts from patch code.

    Cleans:
    1. Complete Git merge conflict blocks (<<<<<<< ... ======= ... >>>>>>>)
       by keeping only the "theirs" (after =======) version
    2. Orphaned <<<<<<< and >>>>>>> markers
    3. Standalone separator lines (=== but NOT exactly 7 equals signs)
    4. Diff-format line prefixes (+/- at line start) — only when they look
       like diff artifacts rather than legitimate Python operators.

    Returns the cleaned code string.
    """
    original_code = code

    # 1. Remove complete merge conflict blocks, keeping "theirs" version
    if _MERGE_CONFLICT_BLOCK.search(code):
        code = _MERGE_CONFLICT_BLOCK.sub(r"\2", code)
        code = re.sub(r"\n{3,}", "\n\n", code)
        logger.warning(
            "Removed merge conflict blocks from patch code (kept 'theirs' version)"
        )

    # 2. Remove orphaned <<<<<<< and >>>>>>> markers
    if _ORPHAN_MARKERS.search(code):
        code = _ORPHAN_MARKERS.sub("", code)
        code = re.sub(r"\n{3,}", "\n\n", code)
        logger.warning(
            "Removed orphaned merge conflict markers from patch code"
        )

    # 3. Remove standalone separator lines (but not exactly 7 equals signs)
    if _STANDALONE_SEPARATOR.search(code):
        code = _STANDALONE_SEPARATOR.sub("", code)
        code = re.sub(r"\n{3,}", "\n\n", code)
        logger.warning(
            "Removed standalone separator lines from patch code"
        )

    return code


def apply_full_patch(
    patch_str: str,
    original_str: Optional[str] = None,
    patch_dir: Optional[Union[str, Path]] = None,
    original_path: Optional[Union[str, Path]] = None,
    language: str = "python",
    verbose: bool = True,
) -> tuple[str, int, Optional[Path], Optional[str], Optional[str], Optional[Path]]:
    """Apply a full rewrite patch to code.

    Args:
        patch_str: The patch string containing the new code.
        original_str: The original code string.
        patch_dir: Directory to write patch files.
        original_path: Path to the original file.
        language: Programming language for the code.
        verbose: Whether to print verbose output.

    Returns:
        Tuple of (updated_content, num_applied, output_path, error_message, patch_txt, patch_path)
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
        if original_path is None:
            raise ValueError("original_path cannot be None")
        og_path = Path(original_path)
        original = og_path.read_text("utf-8")
    else:
        original = original_str

    # Validate language early and derive shared metadata.
    suffix = f".{get_language_extension(language)}"
    language_fences = get_code_fence_languages(language)

    error_message: Optional[str] = None
    # Init with original content and 0 applied patches in case of error
    updated_content: str = original
    num_applied: int = 0
    output_path: Optional[Path] = None

    # Extract code from language fences (accept canonical and common aliases).
    extracted_code = "none"
    for language_fence in language_fences:
        extracted_code = _extract_between(
            patch_str,
            f"```{language_fence}",
            "```",
            False,
        )
        if (
            extracted_code is not None
            and not isinstance(extracted_code, dict)
            and extracted_code != "none"
        ):
            break

    # Fallback 1: Try generic code fence without language specifier
    if (
        extracted_code is None
        or isinstance(extracted_code, dict)
        or extracted_code == "none"
    ):
        generic_fence = _extract_between(
            patch_str,
            "```",
            "```",
            False,
        )
        if (
            generic_fence is not None
            and not isinstance(generic_fence, dict)
            and generic_fence != "none"
        ):
            extracted_code = generic_fence
            logger.info("Extracted code from generic code fence")

    # Fallback 2: If patch_str itself looks like valid code (contains def/class for Python,
    # or JSON blueprint patterns), use it directly
    if (
        extracted_code is None
        or isinstance(extracted_code, dict)
        or extracted_code == "none"
    ):
        is_python_code = re.search(
            r"^\s*(def |class |import |from )", patch_str, re.MULTILINE
        )
        is_json_blueprint = patch_str.strip().startswith("{")
        if is_python_code or is_json_blueprint:
            extracted_code = patch_str.strip()
            logger.info("Using patch string directly as code (no markers found)")

    # Handle the case where all extraction methods failed
    if (
        extracted_code is None
        or isinstance(extracted_code, dict)
        or extracted_code == "none"
        or not extracted_code.strip()
    ):
        error_message = "Could not extract code from patch string (tried: code fences, direct code)"
        return original, 0, None, error_message, None, None

    patch_code = _sanitize_patch_code(str(extracted_code))

    if patch_dir is not None:
        patch_dir = Path(patch_dir)
        patch_dir.mkdir(parents=True, exist_ok=True)
        # Store the raw patch content
        patch_path = patch_dir / "rewrite.txt"
        patch_path.write_text(patch_code, "utf-8")

    try:
        # Full rewrite: the entire file is evolvable, so the patch code
        # simply replaces the original content.
        updated_content = patch_code
        num_applied = 1

    except Exception as e:
        error_message = f"Error applying full patch: {str(e)}"
        return original, 0, None, error_message, None, None

    # If successful, proceed to write files if patch_dir is specified
    if patch_dir is not None:
        # Store the original string as a backup file
        backup_path = patch_dir / f"original{suffix}"
        backup_path.write_text(original, "utf-8")

        # Write the updated file
        output_path = patch_dir / f"main{suffix}"
        output_path.write_text(updated_content, "utf-8")

        # Write the git diff if requested
        diff_path = patch_dir / "edit.diff"
        write_git_diff(
            original,
            updated_content,
            filename=backup_path.name,
            out_path=diff_path,
        )
        patch_txt = diff_path.read_text("utf-8")
        # Print the patch file
        if verbose:
            logger.info(f"Patch file written to: {diff_path}")
            logger.info(f"Patch file content:\n{patch_txt}")
        return (
            updated_content,
            num_applied,
            output_path,
            error_message,
            patch_txt,
            diff_path,
        )
    else:
        return updated_content, num_applied, None, error_message, None, None
