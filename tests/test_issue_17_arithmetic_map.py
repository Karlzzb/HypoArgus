"""Issue #17 acceptance tests: internal arithmetic map entries + evidence_kind validator branch.

All tests are provider-free and deterministic (no LLM calls, no network).

Coverage:
- format_corrected_value produces correct formatted string
- _validate_rewrite_map accepts a legal internal_arithmetic entry (no marker, correct delta)
- _validate_rewrite_map rejects an internal_arithmetic entry that has a citation marker
- _validate_rewrite_map rejects an internal_arithmetic entry whose delta_fact mismatches recomputed value
- _validate_rewrite_map rejects an internal_arithmetic entry on a CONSISTENT paragraph
  (no fix needed — fabricated map condition)
- INTERNAL_ARITHMETIC entries skip the external citation checks (no bound_evidence_id required)
- INTERNAL_CONSISTENCY is NOT implemented (暂缓; only two enum values exist)
- Smoke-test that rewrite_paragraphs passes paragraph_text to plan-gate via FakeRewriteLlmClient
"""

from __future__ import annotations

import pytest

from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEvidenceKind,
    RewriteMapEnvelope,
)
from agents.rewrite.agent import _validate_rewrite_map
from agents.verification.internal_calculator import (
    InternalCalculationStatus,
    InternalCalculationResult,
    format_corrected_value,
)
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _decision(paragraph_id: str = "p1", source_ids: list[str] | None = None) -> ParagraphJudgmentDecision:
    return ParagraphJudgmentDecision(
        paragraph_id=paragraph_id,
        rewrite_required=True,
        rewrite_type=ParagraphJudgmentRewriteType.FACT_CORRECTION,
        reason="test",
        source_ids=list(source_ids or []),
    )


def _arith_entry(
    original_span: str,
    delta_fact: str,
    new_phrasing: str,
) -> RewriteMapEntry:
    return RewriteMapEntry(
        original_span=original_span,
        defect="算术不一致",
        action="纠正",
        evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
        bound_evidence_id=None,
        delta_fact=delta_fact,
        new_phrasing=new_phrasing,
    )


# --------------------------------------------------------------------------- #
# format_corrected_value
# --------------------------------------------------------------------------- #


def test_format_corrected_value_inconsistent_with_unit():
    result = InternalCalculationResult(
        status=InternalCalculationStatus.INCONSISTENT,
        expression="3 + 6",
        expected_value=9.0,
        observed_value=12.0,
        unit="学分",
        reason="文内分项加总为9学分，与列示合计12学分不一致",
    )
    assert format_corrected_value(result) == "9学分"


def test_format_corrected_value_inconsistent_no_unit():
    result = InternalCalculationResult(
        status=InternalCalculationStatus.INCONSISTENT,
        expression="3 + 6",
        expected_value=9.5,
        observed_value=12.0,
        unit="",
        reason="",
    )
    assert format_corrected_value(result) == "9.5"


def test_format_corrected_value_consistent_returns_empty():
    result = InternalCalculationResult(
        status=InternalCalculationStatus.CONSISTENT,
        expression="3 + 9",
        expected_value=12.0,
        observed_value=12.0,
        unit="学分",
        reason="",
    )
    assert format_corrected_value(result) == ""


def test_format_corrected_value_uncomputable_returns_empty():
    result = InternalCalculationResult(
        status=InternalCalculationStatus.UNCOMPUTABLE,
        reason="无口径",
    )
    assert format_corrected_value(result) == ""


# --------------------------------------------------------------------------- #
# _validate_rewrite_map: INTERNAL_ARITHMETIC branch
# --------------------------------------------------------------------------- #

# Paragraph with an inconsistency: 3 + 6 = 9, but text says 12.
_INCONSISTENT_PARA = "必修3学分、选修6学分，合计12学分。"
_INCONSISTENT_SPAN = "合计12学分"
_CORRECT_DELTA = "9学分"


def test_validate_map_internal_arithmetic_legal():
    """A correctly formed arithmetic entry (no marker, matching delta) passes plan-gate."""
    entry = _arith_entry(
        original_span=_INCONSISTENT_SPAN,
        delta_fact=_CORRECT_DELTA,
        new_phrasing=f"合计{_CORRECT_DELTA}（经复核）",
    )
    rewrite_map = RewriteMap(paragraph_id="p1", entries=[entry])
    decision = _decision("p1")
    result = _validate_rewrite_map(
        rewrite_map,
        decision=decision,
        sources=[],
        paragraph_text=_INCONSISTENT_PARA,
    )
    assert result.reason is None, f"expected pass, got: {result.reason}/{result.subrule}"


def test_validate_map_internal_arithmetic_rejects_citation_marker():
    """An internal_arithmetic entry that has a [[marker]] is rejected."""
    entry = _arith_entry(
        original_span=_INCONSISTENT_SPAN,
        delta_fact=_CORRECT_DELTA,
        new_phrasing="合计9学分[[s1]]",  # marker not allowed for internal
    )
    rewrite_map = RewriteMap(paragraph_id="p1", entries=[entry])
    result = _validate_rewrite_map(
        rewrite_map,
        decision=_decision("p1"),
        sources=[],
        paragraph_text=_INCONSISTENT_PARA,
    )
    assert result.reason == "MARKER_MISMATCH"
    assert result.subrule == "INTERNAL_HAS_MARKER"


def test_validate_map_internal_arithmetic_rejects_delta_mismatch():
    """An arithmetic entry whose delta_fact doesn't match the recomputed value is rejected."""
    entry = _arith_entry(
        original_span=_INCONSISTENT_SPAN,
        delta_fact="99学分",  # wrong — recomputed is 9
        new_phrasing="合计99学分（经复核）",
    )
    rewrite_map = RewriteMap(paragraph_id="p1", entries=[entry])
    result = _validate_rewrite_map(
        rewrite_map,
        decision=_decision("p1"),
        sources=[],
        paragraph_text=_INCONSISTENT_PARA,
    )
    assert result.reason == "DELTA_NOT_IN_SNIPPET"
    assert result.subrule == "ARITHMETIC_DELTA_MISMATCH"


def test_validate_map_internal_arithmetic_rejects_consistent_paragraph():
    """Claiming an arithmetic fix on a consistent paragraph is fabrication — rejected."""
    consistent_para = "必修3学分、选修9学分，合计12学分。"  # 3+9=12, consistent
    entry = _arith_entry(
        original_span="合计12学分",
        delta_fact="12学分",
        new_phrasing="合计12学分（经复核）",
    )
    rewrite_map = RewriteMap(paragraph_id="p1", entries=[entry])
    result = _validate_rewrite_map(
        rewrite_map,
        decision=_decision("p1"),
        sources=[],
        paragraph_text=consistent_para,
    )
    assert result.reason == "DELTA_NOT_IN_SNIPPET"
    assert result.subrule == "ARITHMETIC_CONSISTENT_NO_FIX_NEEDED"


def test_validate_map_internal_arithmetic_no_paragraph_text_skips_calc():
    """When paragraph_text is absent, the calculator check is skipped (conservative pass)."""
    entry = _arith_entry(
        original_span="合计12学分",
        delta_fact="9学分",
        new_phrasing="合计9学分（经复核）",
    )
    rewrite_map = RewriteMap(paragraph_id="p1", entries=[entry])
    result = _validate_rewrite_map(
        rewrite_map,
        decision=_decision("p1"),
        sources=[],
        paragraph_text="",  # absent
    )
    assert result.reason is None


def test_validate_map_internal_arithmetic_empty_delta_skips_calc():
    """Empty delta_fact (UNCOMPUTABLE) does not trigger the recompute check."""
    entry = _arith_entry(
        original_span="合计12学分",
        delta_fact="",  # no computable correction
        new_phrasing="合计12学分（待核）",
    )
    # entry_is_trivial would trigger MAP_INSUBSTANTIVE if delta is empty and phrasing unchanged.
    # Use different phrasing to pass the insubstantive gate.
    entry.new_phrasing = "合计金额待核（无确定性数据）"
    rewrite_map = RewriteMap(paragraph_id="p1", entries=[entry])
    result = _validate_rewrite_map(
        rewrite_map,
        decision=_decision("p1"),
        sources=[],
        paragraph_text=_INCONSISTENT_PARA,
    )
    # No DELTA_NOT_IN_SNIPPET because delta was empty — only insubstantive check applies.
    assert result.reason in (None, "MAP_INSUBSTANTIVE")


# --------------------------------------------------------------------------- #
# evidence_kind enum: only two values (INTERNAL_CONSISTENCY not present)
# --------------------------------------------------------------------------- #


def test_evidence_kind_enum_has_exactly_two_values():
    """INTERNAL_CONSISTENCY is out of scope (暂缓); only two kinds must exist."""
    kinds = [k.value for k in RewriteMapEvidenceKind]
    assert set(kinds) == {"external_citation", "internal_arithmetic"}, (
        "Unexpected evidence_kind values; INTERNAL_CONSISTENCY must not be present (issue #17 暂缓)"
    )


# --------------------------------------------------------------------------- #
# INTERNAL_ARITHMETIC entries do NOT enter external-citation checks
# --------------------------------------------------------------------------- #


def test_internal_arithmetic_bypasses_external_eligibility_check():
    """An internal arithmetic entry is accepted even when bound_evidence_id is not in allowed ids."""
    entry = _arith_entry(
        original_span=_INCONSISTENT_SPAN,
        delta_fact=_CORRECT_DELTA,
        new_phrasing=f"合计{_CORRECT_DELTA}（经复核）",
    )
    # decision has no source_ids → allowed is empty, but arithmetic entry doesn't need one
    rewrite_map = RewriteMap(paragraph_id="p1", entries=[entry])
    result = _validate_rewrite_map(
        rewrite_map,
        decision=_decision("p1", source_ids=[]),
        sources=[],
        paragraph_text=_INCONSISTENT_PARA,
    )
    assert result.reason is None


# --------------------------------------------------------------------------- #
# Smoke-test: rewrite_paragraphs passes paragraph_text to the plan-gate
# --------------------------------------------------------------------------- #


def test_rewrite_paragraphs_plan_gate_receives_paragraph_text(monkeypatch):
    """Verify paragraph.original_content is threaded to _validate_rewrite_map."""
    from agents.rewrite.agent import rewrite_paragraphs

    captured: list[str] = []
    original_validate = _validate_rewrite_map

    def patched_validate(rewrite_map, *, decision, sources, paragraph_text=""):
        captured.append(paragraph_text)
        return original_validate(
            rewrite_map,
            decision=decision,
            sources=sources,
            paragraph_text=paragraph_text,
        )

    monkeypatch.setattr(
        "agents.rewrite.agent._validate_rewrite_map",
        patched_validate,
    )

    # Set up a paragraph with an inconsistency
    paragraph = ParagraphRecord(
        paragraph_id="p1",
        original_content=_INCONSISTENT_PARA,
        summary="测试段落",
    )
    decision = _decision("p1")

    arith_entry = _arith_entry(
        original_span=_INCONSISTENT_SPAN,
        delta_fact=_CORRECT_DELTA,
        new_phrasing=f"合计{_CORRECT_DELTA}（经复核）",
    )
    envelope = RewriteMapEnvelope(
        map=RewriteMap(paragraph_id="p1", entries=[arith_entry]),
        plan_reasoning="test",
    )

    class _FakeLlm:
        def plan_rewrite(self, *, paragraph, decision, sources, session_context):
            return envelope

        def write_rewrite(self, *, rewrite_map, paragraph, sources):
            # Return original to allow write-gate to pass cleanly
            return paragraph.original_content

    rewrite_paragraphs(
        decisions={"p1": decision},
        paragraph_list=[paragraph],
        argument_tree=[],
        ai_search_bundles={},
        session_context=DEFAULT_SESSION_CONTEXT,
        query_time_range=DEFAULT_QUERY_TIME_RANGE,
        llm=_FakeLlm(),
    )

    assert captured, "plan-gate was never called"
    assert captured[0] == _INCONSISTENT_PARA, (
        f"paragraph_text not threaded correctly; got {captured[0]!r}"
    )
