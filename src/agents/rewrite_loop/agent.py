"""Compatibility import for the verdict-aware rewrite implementation.

The public implementation moved to :mod:`agents.rewrite_loop.semantic_agent`
so the semantic planner is clearly separated from evidence adjudication.
Existing imports of ``agents.rewrite_loop.agent`` remain valid.
"""

from agents.rewrite_loop.semantic_agent import (
    propose_rewrites,
    propose_single_paragraph_rewrite,
)

__all__ = ["propose_rewrites", "propose_single_paragraph_rewrite"]
