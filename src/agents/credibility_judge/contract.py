"""credibility_judge LLM 客约（issue #26）。

定义 credibility_judge 节点的 LLM 调用契约。
"""

from __future__ import annotations

from typing import Protocol

from agents.verification.internal_arithmetic_check import NO_ARITHMETIC_ERROR_TEXT
from planner_model import ParagraphCredibilityJudgment


class CredibilityJudgeLlmClient(Protocol):
    """credibility_judge LLM 客约（issue #26 / #35）。

    对单个段落的 RETRIEVAL_AUGMENTED 改写点子集进行质量判断（KEEP / EDITORIAL
    在 agent 层直接透传、不进 LLM；issue #35 决策 3），输出段落整体可信度评级和
    每个入列改写点的判断结果（下标为传入子集的相对下标，由 agent 层 remap 回
    原始下标）。

    Args:
        paragraph_id: 段落 ID
        paragraph_text: 段落原文
        edit_points: 该段落待裁决的 RETRIEVAL_AUGMENTED EditPoint 子集
        citations_text: 检索结果的结构化呈现
        valid_citation_ids: 合法 citation ID 白名单——即渲染进 ``citations_text``
            的来源 ``source_id`` 集合（issue #35 决策 2：单一命名空间，由 agent
            层从 bundle 就地推导，与 prompt 展示集结构性恒等）
        document_summary: 文档整体摘要（提供上下文）
        arithmetic_errors: 算术核验结果的自然语言描述（确定性裁决，issue #34）

    Returns:
        ParagraphCredibilityJudgment（包含段落评级和每个入列 edit_point 的判断）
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
