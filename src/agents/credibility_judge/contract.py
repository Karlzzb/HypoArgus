"""credibility_judge LLM 客约（issue #26）。

定义 credibility_judge 节点的 LLM 调用契约。
"""

from __future__ import annotations

from typing import Protocol

from agents.verification.internal_arithmetic_check import NO_ARITHMETIC_ERROR_TEXT
from planner_model import ParagraphCredibilityJudgment


class CredibilityJudgeLlmClient(Protocol):
    """credibility_judge LLM 客约。

    对单个段落的所有 EditPoint 进行质量判断，输出段落整体可信度评级和
    每个 edit_point 的判断结果。

    Args:
        paragraph_id: 段落 ID
        paragraph_text: 段落原文
        edit_points: 该段落的所有 EditPoint 列表
        citations_text: 检索结果的结构化呈现（对 RETRIEVAL_AUGMENTED edit_point）
        valid_citation_ids: 合法的 citation ID 白名单
        document_summary: 文档整体摘要（提供上下文）
        arithmetic_errors: 算术核验结果的自然语言描述（确定性裁决，issue #34）

    Returns:
        ParagraphCredibilityJudgment（包含段落评级和每个 edit_point 的判断）
    """

    def __call__(
        self,
        paragraph_id: str,
        paragraph_text: str,
        edit_points: list[dict[str, str | None]],
        citations_text: str,
        valid_citation_ids: frozenset[str],
        document_summary: str,
        arithmetic_errors: str = NO_ARITHMETIC_ERROR_TEXT,
    ) -> ParagraphCredibilityJudgment: ...
