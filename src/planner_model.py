"""新架构数据结构：EditPoint、ParagraphCredibilityJudgment、EditPointJudgment（issue #22）。

这些 TypedDict 定义为 paragraph planner 架构的核心数据结构，替代 hypothesis-driven 架构。
见 issue #21 PRD 的 §2 数据结构。
"""

from __future__ import annotations

from typing import Literal, TypedDict


class EditPoint(TypedDict, total=False):
    """段落级改写点（issue #22）。

    paragraph_planner 节点的输出单元，表示一个段落中的一处改写需求。
    每个段落可输出 1-5 个 edit_point（可配置：MAX_EDIT_POINTS_PER_PARAGRAPH）。

    字段:
        paragraph_id: 所属段落 ID（p0001 格式）
        edit_class: 改写类别（KEEP 保持不变 / EDITORIAL 纯编辑 / RETRIEVAL_AUGMENTED 需检索）
        original_anchor: 需要修改的原文精确文本；整段改写时为 None
        scope_description: 改写范围的自然语言描述
        rewrite_instruction: 改写指令（可选）
        retrieval_query: 检索查询（RETRIEVAL_AUGMENTED 时必填）
        advantages: planner 推理：此改写的优势（仅供 hitl2 展示）
        disadvantages: planner 推理：此改写的劣势（仅供 hitl2 展示）
        rewrite_direction: planner 推理：改写方向说明（仅供 hitl2 展示）
        retrieval_direction: planner 推理：检索方向说明（仅供 hitl2 展示）
    """

    paragraph_id: str
    edit_class: Literal["KEEP", "EDITORIAL", "RETRIEVAL_AUGMENTED"]
    original_anchor: str | None
    scope_description: str
    rewrite_instruction: str | None
    retrieval_query: str | None
    # hitl2 展示字段（planner 输出，不持久化到最终结果）
    advantages: str | None
    disadvantages: str | None
    rewrite_direction: str | None
    retrieval_direction: str | None


class EditPointJudgment(TypedDict, total=False):
    """单个 edit_point 的质量判断结果（issue #22）。

    credibility_judge 节点对每个 edit_point 的判断输出。

    字段:
        edit_point_index: 对应 paragraph_edit_points[paragraph_id][index]
        citation_quality: 检索结果质量（EDITORIAL 时为 None）
        rewrite_signal: 是否应该改写（KEEP 保持原文 / REWRITE 执行改写）
        rewrite_reason: 判断理由
        refined_rewrite_instruction: 精炼后的改写指令（只对 RETRIEVAL_AUGMENTED + REWRITE 非空）
    """

    edit_point_index: int
    citation_quality: Literal["sufficient", "insufficient", "irrelevant"] | None
    rewrite_signal: Literal["KEEP", "REWRITE"]
    rewrite_reason: str
    refined_rewrite_instruction: str | None


class ParagraphCredibilityJudgment(TypedDict):
    """段落级可信度判断结果（issue #22）。

    credibility_judge 节点的输出单元，包含段落整体可信度判断和每个 edit_point 的判断。

    字段:
        paragraph_id: 段落 ID
        paragraph_credibility: 段落整体可信度评级
        edit_point_judgments: 该段落所有 edit_point 的判断列表
    """

    paragraph_id: str
    paragraph_credibility: Literal["credible", "doubtful", "error"]
    edit_point_judgments: list[EditPointJudgment]
