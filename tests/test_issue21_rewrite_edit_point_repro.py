"""回归测试（issue #21）：edit_point 的真实改写指令/锚点必须送达 plan 步骤。

Bug 背景（生产 trace 确认，HONEST_EMPTY_KEEP 导致零实质改写）：
``_rewrite_one_from_edit_points`` 中
``build_edit_point_plan_prompt(...)`` 的返回值被直接丢弃（dead call），
随后 ``llm.plan_rewrite`` 收到的是 ``_dummy_decision_from_edit_points``
构造的占位 decision —— 其 ``rewrite_instruction`` 是通用的
``f"改写 {n} 处锚点"``，``metadata={}``，证据边界为空。
真实的 EditPoint 中文 rewrite_instruction 与 original_anchor 因此从未
到达 LLM 的 plan 步骤。

本测试在 plan/write seam 上用 spy 客户端断言用户可见的契约：
plan 步骤收到的 decision 必须携带 EditPoint 的真实中文改写指令与锚点，
而不是 ``"改写 N 处锚点"`` 占位符。
"""

from __future__ import annotations

from datetime import UTC, datetime

from agents.rewrite.agent import rewrite_paragraphs
from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEnvelope,
    RewriteMapEvidenceKind,
)
from domain import ParagraphJudgmentDecision, ParagraphRecord, SessionContext

_REAL_INSTRUCTION = "为每个课程模块添加简短的描述，说明其教学目标与学时安排。"
_REAL_ANCHOR = "课程设置包括若干模块。"


class _SpyEditPointLlm:
    """实现 plan/write seam 的假客户端，记录 plan_rewrite 收到的 decision。"""

    def __init__(self) -> None:
        self.plan_decisions: list[ParagraphJudgmentDecision] = []

    def plan_rewrite(self, *, paragraph, decision, sources, session_context):
        self.plan_decisions.append(decision)
        return RewriteMapEnvelope(
            map=RewriteMap(
                paragraph_id=paragraph.paragraph_id,
                entries=[
                    RewriteMapEntry(
                        original_span="课程设置包括若干模块。",
                        defect="缺少模块描述",
                        action="add_description",
                        evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
                        bound_evidence_id=None,
                        delta_fact="",
                        new_phrasing="课程设置包括若干模块，每个模块附有简短描述。",
                    )
                ],
            )
        )

    def write_rewrite(self, *, rewrite_map, paragraph, sources):
        return paragraph.original_content.replace(
            "课程设置包括若干模块。",
            "课程设置包括若干模块，每个模块附有简短描述。",
        )


def _edit_point_state(paragraph_id: str) -> tuple[dict, dict]:
    paragraph_edit_points = {
        paragraph_id: [
            {
                "paragraph_id": paragraph_id,
                "edit_class": "EDITORIAL",
                "original_anchor": _REAL_ANCHOR,
                "scope_description": "整段",
                "rewrite_instruction": _REAL_INSTRUCTION,
                "retrieval_query": None,
            }
        ]
    }
    credibility_judgments = {
        paragraph_id: {
            "paragraph_id": paragraph_id,
            "paragraph_credibility": "doubtful",
            "edit_point_judgments": [
                {
                    "edit_point_index": 0,
                    "citation_quality": None,
                    "rewrite_signal": "REWRITE",
                    "rewrite_reason": "需要补充模块描述",
                    "refined_rewrite_instruction": None,
                }
            ],
        }
    }
    return paragraph_edit_points, credibility_judgments


def test_plan_step_receives_real_edit_point_instruction_not_dummy():
    """plan_rewrite 收到的 decision 必须携带 EditPoint 的真实指令与锚点。"""
    paragraph = ParagraphRecord(
        paragraph_id="4",
        summary="课程设置",
        original_content="课程设置包括若干模块。",
    )
    paragraph_edit_points, credibility_judgments = _edit_point_state("4")
    llm = _SpyEditPointLlm()

    rewrite_paragraphs(
        decisions={},
        paragraph_list=[paragraph],
        argument_tree=[],
        ai_search_bundles={},
        session_context=SessionContext(current_time=datetime.now(UTC)),
        query_time_range=None,
        llm=llm,
        paragraph_edit_points=paragraph_edit_points,
        credibility_judgments=credibility_judgments,
    )

    assert llm.plan_decisions, "edit_point 路径必须调用 plan_rewrite"
    decision = llm.plan_decisions[0]

    assert _REAL_INSTRUCTION in (decision.rewrite_instruction or ""), (
        "plan 步骤收到的 decision.rewrite_instruction 必须携带 EditPoint 的"
        f"真实中文改写指令「{_REAL_INSTRUCTION}」，实际收到："
        f"{decision.rewrite_instruction!r}（dead-call bug："
        "build_edit_point_plan_prompt 的返回值被丢弃，plan_rewrite 收到的是"
        " _dummy_decision_from_edit_points 的占位 decision）"
    )
    assert "处锚点" not in (decision.rewrite_instruction or ""), (
        "plan 步骤不应收到占位指令「改写 N 处锚点」，实际收到："
        f"{decision.rewrite_instruction!r}"
    )

    serialized_metadata = str(decision.metadata or {})
    assert _REAL_ANCHOR in serialized_metadata, (
        "plan 步骤收到的 decision.metadata 必须携带 EditPoint 的原始锚点"
        f"「{_REAL_ANCHOR}」（build_edit_point_plan_prompt 构造的中文 prompt"
        f" 被丢弃后证据边界为空），实际 metadata={decision.metadata!r}"
    )
