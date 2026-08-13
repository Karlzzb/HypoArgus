"""回归测试：edit_point 驱动的 rewrite 路径必须真正触达 LLM plan/write。

Bug 背景（talent-program trace d71a60c1）：
``_dummy_decision_from_edit_points`` 引用了不存在的
``AISearchSourceConfidence.HIGH``，导致每个段落的 plan 调用在构造 dummy
decision 时就抛 ``AttributeError``，全部被静默降级为 KEEP，
``proposed_rewrites`` 恒为空 —— 链路上 planner/judge 都判了 REWRITE，
最终却没有任何改写产出。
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
from domain import ParagraphRecord, SessionContext


class _FakeEditPointLlm:
    """实现 plan/write seam 的最小假客户端，记录调用次数。"""

    def __init__(self) -> None:
        self.plan_calls = 0
        self.write_calls = 0

    def plan_rewrite(self, *, paragraph, decision, sources, session_context):
        self.plan_calls += 1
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
        self.write_calls += 1
        return paragraph.original_content.replace(
            "课程设置包括若干模块。",
            "课程设置包括若干模块，每个模块附有简短描述。",
        )


class _InsubstantiveEditPointLlm(_FakeEditPointLlm):
    def write_rewrite(self, *, rewrite_map, paragraph, sources):
        self.write_calls += 1
        return f"  {paragraph.original_content.rstrip('。')}。  "


def _session_context() -> SessionContext:
    return SessionContext(current_time=datetime.now(UTC))


def _edit_point_state(paragraph_id: str) -> tuple[dict, dict]:
    paragraph_edit_points = {
        paragraph_id: [
            {
                "paragraph_id": paragraph_id,
                "edit_class": "EDITORIAL",
                "original_anchor": "课程设置包括若干模块。",
                "scope_description": "整段",
                "rewrite_instruction": "为每个课程模块添加简短的描述。",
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


def test_edit_point_path_calls_plan_write_and_produces_proposal():
    """judge 判定 REWRITE 的段落必须走到 plan→write，产出 proposed_rewrites。"""
    paragraph = ParagraphRecord(
        paragraph_id="4",
        summary="课程设置",
        original_content="课程设置包括若干模块。",
    )
    paragraph_edit_points, credibility_judgments = _edit_point_state("4")
    llm = _FakeEditPointLlm()

    outcome = rewrite_paragraphs(
        decisions={},
        paragraph_list=[paragraph],
        argument_tree=[],
        ai_search_bundles={},
        session_context=_session_context(),
        query_time_range=None,
        llm=llm,
        paragraph_edit_points=paragraph_edit_points,
        credibility_judgments=credibility_judgments,
    )

    assert llm.plan_calls >= 1, "edit_point 路径必须调用 plan_rewrite"
    assert llm.write_calls >= 1, "edit_point 路径必须调用 write_rewrite"
    assert outcome.proposed_rewrites.get("4"), (
        f"REWRITE 批准的段落必须产出改写提议，diagnostics="
        f"{outcome.diagnostics.get('validation_rejection_samples')}"
    )


def test_edit_point_path_downgrades_punctuation_only_rewrite_to_keep():
    paragraph = ParagraphRecord(
        paragraph_id="4.1.2",
        summary="五育实践模块",
        original_content="五育实践模块包括劳动教育、社会实践。",
    )
    paragraph_edit_points, credibility_judgments = _edit_point_state("4.1.2")
    llm = _InsubstantiveEditPointLlm()

    outcome = rewrite_paragraphs(
        decisions={},
        paragraph_list=[paragraph],
        argument_tree=[],
        ai_search_bundles={},
        session_context=_session_context(),
        query_time_range=None,
        llm=llm,
        paragraph_edit_points=paragraph_edit_points,
        credibility_judgments=credibility_judgments,
    )

    assert outcome.proposed_rewrites == {}
    assert outcome.rewrite_metadata == {}
    assert outcome.diagnostics["rewrite_downgraded_to_keep_count"] == 1
    assert outcome.diagnostics["validation_rejection_samples"][0][
        "validation_reason"
    ] == "INSUBSTANTIVE_REWRITE_KEEP"
