"""Issue #17 acceptance tests: internal arithmetic map entries（issue #35 适配版）。

All tests are provider-free and deterministic (no LLM calls, no network).

Coverage:
- format_corrected_value produces correct formatted string
- INTERNAL_CONSISTENCY is NOT implemented (暂缓; only two enum values exist)

issue #35：rewrite 的 plan/write 质量门（``_validate_rewrite_map`` 等）已删除，
原门测试随之移除；算术权责倒置后，算术正确性由 prompt 契约层与确定性重算
（``arithmetic_errors`` 注入）承载，不再由 map gate 裁决。
"""

from __future__ import annotations

from agents.rewrite_loop.contract import RewriteMapEvidenceKind
from agents.verification.internal_calculator import (
    InternalCalculationResult,
    InternalCalculationStatus,
    format_corrected_value,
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
# evidence_kind enum: only two values (INTERNAL_CONSISTENCY not present)
# --------------------------------------------------------------------------- #


def test_evidence_kind_enum_has_exactly_two_values():
    """INTERNAL_CONSISTENCY is out of scope (暂缓); only two kinds must exist."""
    kinds = [k.value for k in RewriteMapEvidenceKind]
    assert set(kinds) == {"external_citation", "internal_arithmetic"}, (
        "Unexpected evidence_kind values; INTERNAL_CONSISTENCY must not be present (issue #17 暂缓)"
    )
