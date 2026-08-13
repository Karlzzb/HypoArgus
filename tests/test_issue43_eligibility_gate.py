"""Issue #43：validate_rewrite_map 补 bound_evidence_id ∈ allowed_citation_ids 白名单硬校验。

#37 落地了绑定/标记一致性硬校验，但 plan LLM 编造候选池之外的 id 并自洽绑定
（``[[web-假id]]`` 绑定 ``"web-假id"``）可通过全部既有闸门。本票把 docstring
已声明未实现的 eligibility boundary 检查落进 ``validate_rewrite_map``，
违规反馈复用 plan 重试回路，预算耗尽降 ``PLAN_VALIDATION_EXHAUSTED_KEEP``。
"""

from __future__ import annotations

from agents.rewrite.agent import _plan_and_apply
from agents.rewrite.map_validation import validate_rewrite_map
from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEnvelope,
    RewriteMapEvidenceKind,
)

_ORIGINAL = "第一句保持不动。第二句需要修订。第三句也保持。"


def _citation_entry(span: str, phrasing: str, bound_id: str) -> RewriteMapEntry:
    # 自洽绑定：标记集合 == {bound_id}，模型层硬校验放行；是否编造只能由
    # 代码层的 allowed 白名单判定。
    return RewriteMapEntry(
        original_span=span,
        defect="缺出处",
        action="补充出处",
        evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
        bound_evidence_id=bound_id,
        delta_fact="",
        new_phrasing=phrasing,
    )


def _internal_entry(span: str, phrasing: str) -> RewriteMapEntry:
    return RewriteMapEntry(
        original_span=span,
        defect="算错",
        action="改正",
        evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
        bound_evidence_id=None,
        delta_fact="",
        new_phrasing=phrasing,
    )


def _map(*entries: RewriteMapEntry) -> RewriteMap:
    return RewriteMap(paragraph_id="p1", entries=list(entries))


def _envelope(*entries: RewriteMapEntry) -> RewriteMapEnvelope:
    return RewriteMapEnvelope(map=_map(*entries))


def test_fabricated_id_self_consistent_binding_rejected():
    """编造 id 自洽绑定（[[web-假id]] 绑定 "web-假id"）必须被白名单拦截。"""
    m = _map(_citation_entry("第二句需要修订。", "第二句有出处 [[web-假id]]。", "web-假id"))
    violations = validate_rewrite_map(m, _ORIGINAL, {"web-s1", "web-s2"})
    assert len(violations) == 1
    assert "entry[0]" in violations[0]
    assert "web-假id" in violations[0]
    assert "允许引用集合" in violations[0]


def test_in_pool_binding_passes():
    m = _map(_citation_entry("第二句需要修订。", "第二句有出处 [[web-s1]]。", "web-s1"))
    assert validate_rewrite_map(m, _ORIGINAL, {"web-s1", "web-s2"}) == []


def test_empty_allowed_set_rejects_external_citation():
    """allowed 集合为空时任何 external_citation entry 都是编造。"""
    m = _map(_citation_entry("第二句需要修订。", "第二句有出处 [[web-s1]]。", "web-s1"))
    violations = validate_rewrite_map(m, _ORIGINAL, set())
    assert len(violations) == 1
    assert "web-s1" in violations[0]


def test_internal_arithmetic_unaffected_by_allowed_set():
    """internal_arithmetic 路径行为不变：无绑定，不受白名单约束。"""
    m = _map(_internal_entry("第二句需要修订。", "第二句已改正。"))
    assert validate_rewrite_map(m, _ORIGINAL, set()) == []


def test_allowed_none_skips_eligibility_check():
    """未传 allowed 集合（纯 span 校验调用方）时白名单规则不启用。"""
    m = _map(_citation_entry("第二句需要修订。", "第二句有出处 [[web-假id]]。", "web-假id"))
    assert validate_rewrite_map(m, _ORIGINAL) == []


def test_fabricated_id_retries_with_feedback_then_degrades_to_keep(monkeypatch):
    """白名单违规回喂 plan 重试；预算耗尽降 PLAN_VALIDATION_EXHAUSTED_KEEP。"""
    monkeypatch.setenv("HYPOARGUS_REWRITE_PLAN_RETRIES", "2")
    feedbacks: list[str | None] = []

    def call_plan(feedback: str | None) -> RewriteMapEnvelope:
        feedbacks.append(feedback)
        return _envelope(
            _citation_entry("第二句需要修订。", "第二句有出处 [[web-假id]]。", "web-假id")
        )

    outcome = _plan_and_apply(call_plan, _ORIGINAL, {"web-s1"})
    assert outcome.status == "PLAN_VALIDATION_EXHAUSTED_KEEP"
    assert feedbacks[0] is None
    assert feedbacks[1] is not None and "web-假id" in feedbacks[1]
    assert any("web-假id" in v for v in outcome.plan_violations)


def test_fabricated_id_corrected_by_feedback_succeeds_on_retry(monkeypatch):
    """首轮编造被拒并回喂，次轮改为池内合法绑定即通过。"""
    monkeypatch.setenv("HYPOARGUS_REWRITE_PLAN_RETRIES", "2")
    feedbacks: list[str | None] = []

    def call_plan(feedback: str | None) -> RewriteMapEnvelope:
        feedbacks.append(feedback)
        if feedback is None:
            return _envelope(
                _citation_entry("第二句需要修订。", "第二句有出处 [[web-假id]]。", "web-假id")
            )
        return _envelope(
            _citation_entry("第二句需要修订。", "第二句有出处 [[web-s1]]。", "web-s1")
        )

    outcome = _plan_and_apply(call_plan, _ORIGINAL, {"web-s1"})
    assert outcome.status == "OK"
    assert feedbacks[1] is not None and "web-假id" in feedbacks[1]
    assert outcome.proposal_text is not None


def test_honest_empty_path_unchanged():
    """honest_empty 路径行为不变：不进校验、直接 KEEP。"""
    envelope = RewriteMapEnvelope(map=RewriteMap(paragraph_id="p1", honest_empty=True))
    outcome = _plan_and_apply(lambda _feedback: envelope, _ORIGINAL, set())
    assert outcome.status == "HONEST_EMPTY_KEEP"
