"""paragraph_planner LLM 客约(issue #24 / #34)。

定义 paragraph_planner 节点的 LLM 调用契约。
"""

from __future__ import annotations

from typing import Protocol

from planner_model import ParagraphPlanResult


class ParagraphPlannerLlmClient(Protocol):
    """paragraph_planner LLM 客约。

    对单个段落生成 1-5 个 EditPoint(判别联合:KEEP / EDITORIAL /
    RETRIEVAL_AUGMENTED,issue #34)与零到多条疑似算术声明(LLM 负责发现,
    确定性代码负责裁决)。

    Args:
        paragraph_id: 段落 ID
        paragraph_text: 段落原文
        arguments_summary: 该段落的 argument 列表摘要
        document_summary: 文档整体摘要(150-250 字)
        prefetch_data: 预取数据的结构化呈现(包含 ID 白名单)
        valid_prefetch_ids: 合法的预取结果 ID 白名单
        max_edit_points: 最多生成的 edit_point 数量

    Returns:
        该段落的 ParagraphPlanResult(改写点 + 疑似算术声明)
    """

    def __call__(
        self,
        paragraph_id: str,
        paragraph_text: str,
        arguments_summary: str,
        document_summary: str,
        prefetch_data: str,
        valid_prefetch_ids: frozenset[str],
        max_edit_points: int = 5,
    ) -> ParagraphPlanResult: ...
