"""Prompt templates for blueprint evolution.

Prompts are stored as plain text files in this directory and loaded at import
time. This keeps prompt content out of Python source files for easier editing.
"""

import os

_PROMPTS_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_prompt(filename: str) -> str:
    """Load a prompt template from a text file in the prompts directory."""
    filepath = os.path.join(_PROMPTS_DIR, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read().rstrip()


# Evolution prompts
BLUEPRINT_DIFF_SYS_FORMAT = _load_prompt("diff_sys_format.txt")
BLUEPRINT_FULL_SYS_FORMAT = _load_prompt("full_sys_format.txt")
BLUEPRINT_EVOLUTION_SYSTEM_MSG = _load_prompt("evolution_system_msg.txt")
BLUEPRINT_EVOLUTION_USER_MSG = _load_prompt("evolution_user_msg.txt")

# Fix prompts
BLUEPRINT_FIX_SYSTEM_MSG = _load_prompt("fix_system_msg.txt")
BLUEPRINT_FIX_USER_MSG = _load_prompt("fix_user_msg.txt")

# Crossover prompts
BLUEPRINT_CROSS_SYS_FORMAT = _load_prompt("cross_sys_format.txt")
BLUEPRINT_CROSS_USER_MSG = _load_prompt("cross_user_msg.txt")

# Wiki prompts
WIKI_INGEST_SYSTEM_MSG = _load_prompt("wiki_ingest_system_msg.txt")
WIKI_INGEST_USER_MSG = _load_prompt("wiki_ingest_user_msg.txt")
WIKI_REWRITE_OVERVIEW_SYSTEM_MSG = _load_prompt("wiki_rewrite_overview_system_msg.txt")
WIKI_REWRITE_OVERVIEW_USER_MSG = _load_prompt("wiki_rewrite_overview_user_msg.txt")
WIKI_EXPLORATION_STATS_HEADER = _load_prompt("wiki_exploration_stats_header.txt")

# Theme clustering prompts
WIKI_CLUSTER_THEMES_SYSTEM_MSG = _load_prompt("wiki_cluster_themes_system_msg.txt")
WIKI_CLUSTER_THEMES_USER_MSG = _load_prompt("wiki_cluster_themes_user_msg.txt")

# Paper analysis prompts
PAPER_ANALYSIS_SYSTEM_MSG = _load_prompt("paper_analysis_system_msg.txt")
PAPER_ANALYSIS_USER_MSG = _load_prompt("paper_analysis_user_msg.txt")

# Wiki page summarisation prompts
WIKI_PAGE_SUMMARIZE_SYSTEM_MSG = _load_prompt("wiki_page_summarize_system_msg.txt")
WIKI_PAGE_SUMMARIZE_USER_MSG = _load_prompt("wiki_page_summarize_user_msg.txt")

# Incremental overview rewrite prompt
WIKI_REWRITE_OVERVIEW_INCREMENTAL_USER_MSG = _load_prompt(
    "wiki_rewrite_overview_incremental_user_msg.txt"
)


# Non-prompt constants (kept in Python)
BLUEPRINT_PATCH_TYPES = ["diff", "full", "cross"]
BLUEPRINT_PATCH_PROBS = [0.5, 0.3, 0.2]

__all__ = [
    "BLUEPRINT_DIFF_SYS_FORMAT",
    "BLUEPRINT_FULL_SYS_FORMAT",
    "BLUEPRINT_EVOLUTION_SYSTEM_MSG",
    "BLUEPRINT_EVOLUTION_USER_MSG",
    "BLUEPRINT_FIX_SYSTEM_MSG",
    "BLUEPRINT_FIX_USER_MSG",
    "BLUEPRINT_CROSS_SYS_FORMAT",
    "BLUEPRINT_CROSS_USER_MSG",
    "BLUEPRINT_PATCH_TYPES",
    "BLUEPRINT_PATCH_PROBS",
    "WIKI_INGEST_SYSTEM_MSG",
    "WIKI_INGEST_USER_MSG",
    "WIKI_REWRITE_OVERVIEW_SYSTEM_MSG",
    "WIKI_REWRITE_OVERVIEW_USER_MSG",
    "WIKI_EXPLORATION_STATS_HEADER",
    "PAPER_ANALYSIS_SYSTEM_MSG",
    "PAPER_ANALYSIS_USER_MSG",
    "WIKI_PAGE_SUMMARIZE_SYSTEM_MSG",
    "WIKI_PAGE_SUMMARIZE_USER_MSG",
    "WIKI_REWRITE_OVERVIEW_INCREMENTAL_USER_MSG",
    "WIKI_CLUSTER_THEMES_SYSTEM_MSG",
    "WIKI_CLUSTER_THEMES_USER_MSG",
]
