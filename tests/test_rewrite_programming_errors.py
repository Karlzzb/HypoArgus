"""编程错误 fail-loud / provider 错误降级 KEEP 的语义分界测试。

约定（见 src/agents/rewrite/agent.py 的 ``_PROGRAMMING_ERRORS``）：
- ``AttributeError``/``TypeError``/``NameError``/``ImportError``/``KeyError``
  属于编程错误，必须从 plan/write 重试循环中直接上抛，不能被静默降级为
  KEEP（否则链路"没效果"且无显性报错，只能翻 trace 才能发现）。
- 其余异常（如 ``RuntimeError`` 等 provider 类错误）维持现有语义：记
  provider_error、重试、耗尽后降级 KEEP。
两条路径（edit_point 与 legacy）的 plan 循环和 write 循环都要覆盖。
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from agents.rewrite.agent import rewrite_paragraphs
from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEnvelope,
    RewriteMapEvidenceKind,
)
from domain import (
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    SessionContext,
)


def _session_context() -> SessionContext:
    return SessionContext(current_time=datetime.now(UTC))


def _valid_envelope(paragraph_id: str) -> RewriteMapEnvelope:
    return RewriteMapEnvelope(
        map=RewriteMap(
            paragraph_id=paragraph_id,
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


class _PlanRaisesLlm:
    """plan_rewrite 抛指定异常；write_rewrite 正常。"""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.plan_calls = 0

    def plan_rewrite(self, *, paragraph, decision, sources, session_context):
        self.plan_calls += 1
        raise self.exc

    def write_rewrite(self, *, rewrite_map, paragraph, sources):
        return paragraph.original_content


class _WriteRaisesLlm:
    """plan_rewrite 返回合法 map；write_rewrite 抛指定异常。"""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.write_calls = 0

    def plan_rewrite(self, *, paragraph, decision, sources, session_context):
        return _valid_envelope(paragraph.paragraph_id)

    def write_rewrite(self, *, rewrite_map, paragraph, sources):
        self.write_calls += 1
        raise self.exc


class _PlanReturnsNoneLlm:
    """plan_rewrite 返回 None（provider 异常的一种表现）。"""

    def __init__(self) -> None:
        self.plan_calls = 0

    def plan_rewrite(self, *, paragraph, decision, sources, session_context):
        self.plan_calls += 1
        return None

    def write_rewrite(self, *, rewrite_map, paragraph, sources):
        return paragraph.original_content


# --------------------------------------------------------------------------- #
# edit_point 路径
# --------------------------------------------------------------------------- #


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


def _run_edit_point_path(llm: object):
    paragraph = ParagraphRecord(
        paragraph_id="4",
        summary="课程设置",
        original_content="课程设置包括若干模块。",
    )
    paragraph_edit_points, credibility_judgments = _edit_point_state("4")
    return rewrite_paragraphs(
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


def test_edit_point_plan_programming_error_propagates():
    """edit_point 路径 plan 循环中的 AttributeError 必须上抛，不得降级 KEEP。"""
    with pytest.raises(AttributeError, match="no such enum member"):
        _run_edit_point_path(_PlanRaisesLlm(AttributeError("no such enum member")))


def test_edit_point_write_programming_error_propagates():
    """edit_point 路径 write 循环中的 TypeError 必须上抛，不得降级 KEEP。"""
    with pytest.raises(TypeError, match="bad kwarg"):
        _run_edit_point_path(_WriteRaisesLlm(TypeError("bad kwarg")))


def test_edit_point_plan_provider_error_still_degrades_to_keep():
    """provider 类错误（RuntimeError）维持现状：重试耗尽后降级 KEEP。"""
    llm = _PlanRaisesLlm(RuntimeError("provider timeout"))
    outcome = _run_edit_point_path(llm)

    assert llm.plan_calls == 2, "provider 错误必须按重试预算重试"
    assert outcome.proposed_rewrites == {}
    assert outcome.diagnostics["rewrite_downgraded_to_keep_count"] == 1
    samples = outcome.diagnostics["validation_rejection_samples"]
    assert len(samples) == 1
    assert "RuntimeError: provider timeout" in samples[0]["provider_error"]


def test_edit_point_plan_returns_none_still_degrades_to_keep():
    """plan 返回 None 维持现状：记 PLAN_CALL_FAILED 并降级 KEEP。"""
    llm = _PlanReturnsNoneLlm()
    outcome = _run_edit_point_path(llm)

    assert llm.plan_calls == 2
    assert outcome.proposed_rewrites == {}
    assert outcome.diagnostics["plan_call_failed_count"] == 1
    assert outcome.diagnostics["rewrite_downgraded_to_keep_count"] == 1


# --------------------------------------------------------------------------- #
# legacy hypothesis-driven 路径
# --------------------------------------------------------------------------- #


def _run_legacy_path(llm: object):
    paragraph = ParagraphRecord(
        paragraph_id="7",
        summary="课程设置",
        original_content="课程设置包括若干模块。",
    )
    decision = ParagraphJudgmentDecision(
        paragraph_id="7",
        rewrite_required=True,
        rewrite_type=ParagraphJudgmentRewriteType.FACT_CORRECTION,
        reason="test",
        source_ids=[],
    )
    return rewrite_paragraphs(
        decisions={"7": decision},
        paragraph_list=[paragraph],
        argument_tree=[],
        ai_search_bundles={},
        session_context=_session_context(),
        query_time_range=None,
        llm=llm,
    )


def test_legacy_plan_programming_error_propagates():
    """legacy 路径 plan 循环中的 AttributeError 必须上抛，不得降级 KEEP。"""
    with pytest.raises(AttributeError, match="no such attribute"):
        _run_legacy_path(_PlanRaisesLlm(AttributeError("no such attribute")))


def test_legacy_write_programming_error_propagates():
    """legacy 路径 write 循环中的 KeyError 必须上抛，不得降级 KEEP。"""
    with pytest.raises(KeyError):
        _run_legacy_path(_WriteRaisesLlm(KeyError("missing_key")))


def test_legacy_plan_provider_error_still_degrades_to_keep():
    """provider 类错误（RuntimeError）维持现状：重试耗尽后降级 KEEP。"""
    llm = _PlanRaisesLlm(RuntimeError("provider timeout"))
    outcome = _run_legacy_path(llm)

    assert llm.plan_calls == 2, "provider 错误必须按重试预算重试"
    assert outcome.proposed_rewrites == {}
    assert outcome.diagnostics["rewrite_downgraded_to_keep_count"] == 1
    samples = outcome.diagnostics["validation_rejection_samples"]
    assert len(samples) == 1
    assert "RuntimeError: provider timeout" in samples[0]["provider_error"]


def test_legacy_plan_returns_none_still_degrades_to_keep():
    """plan 返回 None 维持现状：记 PLAN_CALL_FAILED 并降级 KEEP。"""
    llm = _PlanReturnsNoneLlm()
    outcome = _run_legacy_path(llm)

    assert llm.plan_calls == 2
    assert outcome.proposed_rewrites == {}
    assert outcome.diagnostics["plan_call_failed_count"] == 1
    assert outcome.diagnostics["rewrite_downgraded_to_keep_count"] == 1
