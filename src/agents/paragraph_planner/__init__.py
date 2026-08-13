"""paragraph_planner 节点（issue #24）。

前置判断替代 hypothesis-driven 架构：在检索前对每个段落做判断，
输出 1-5 个 EditPoint（KEEP / EDITORIAL / RETRIEVAL_AUGMENTED），
支持细粒度多点改写。
"""

from __future__ import annotations

from agents.paragraph_planner.agent import plan_paragraphs

__all__ = ["plan_paragraphs"]
