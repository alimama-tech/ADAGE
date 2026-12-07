"""ADAGE LLM module.

This module provides LLM query functionality.
Migrated from shinka.llm to reduce external dependencies.
"""

from .query import query

__all__ = ["query"]
