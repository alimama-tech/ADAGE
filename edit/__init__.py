"""ADAGE blueprint-editing module.

This module provides functions for applying SEARCH/REPLACE patches to code files.
It is migrated from shinka.edit to reduce external dependencies.
"""

from .apply_diff import (
    apply_diff_patch,
    apply_search_replace,
    write_git_diff,
    PatchError,
    EVOLVE_START,
    EVOLVE_END,
    _mutable_ranges,
    _sanitize_llm_artifacts,
    _clean_evolve_markers,
    _strip_trailing_whitespace,
)
from .apply_full import apply_full_patch

__all__ = [
    "apply_diff_patch",
    "apply_full_patch",
    "apply_search_replace",
    "write_git_diff",
    "PatchError",
    "EVOLVE_START",
    "EVOLVE_END",
    "_mutable_ranges",
    "_sanitize_llm_artifacts",
    "_clean_evolve_markers",
    "_strip_trailing_whitespace",
]
