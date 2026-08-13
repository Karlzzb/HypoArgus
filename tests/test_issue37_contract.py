"""Issue #37：RewriteMapEntry 契约硬校验（先红后绿）。

诊断基线：trace-ba688976 段 14.2 —— plan 产出 external_citation 但
bound_evidence_id=null 的 entry，write 忠实执行后 4 个纯编造书名进入终稿。
非法状态在契约边界即不可表示：null 绑定直接 ValidationError，[[id]] 标记
集合必须 == {bound_evidence_id}。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.rewrite_loop.contract import RewriteMapEntry, RewriteMapEvidenceKind


def _external(**overrides: object) -> RewriteMapEntry:
    base: dict[str, object] = {
        "original_span": "原句",
        "defect": "未给出来源",
        "action": "补充出处",
        "evidence_kind": RewriteMapEvidenceKind.EXTERNAL_CITATION,
        "bound_evidence_id": "s1",
        "delta_fact": "新事实",
        "new_phrasing": "原句（有出处 [[s1]]）",
    }
    base.update(overrides)
    return RewriteMapEntry(**base)  # type: ignore[arg-type]


def test_external_citation_null_binding_raises_validation_error():
    """external_citation + bound_evidence_id=None → 直接 ValidationError。"""
    with pytest.raises(ValidationError):
        _external(bound_evidence_id=None)


def test_external_citation_sentinel_binding_raises_validation_error():
    """哨兵 "none"/"null" 归一为 None 后同样命中硬校验。"""
    for sentinel in ("none", "null", ""):
        with pytest.raises(ValidationError):
            _external(bound_evidence_id=sentinel)


def test_external_citation_missing_marker_raises_validation_error():
    """有绑定但 new_phrasing 不含 [[id]] 标记 → ValidationError。"""
    with pytest.raises(ValidationError):
        _external(new_phrasing="原句（有出处但无标记）")


def test_external_citation_marker_mismatch_raises_validation_error():
    """[[id]] 标记 ≠ 绑定 id（错绑到非出处的源）→ ValidationError。"""
    with pytest.raises(ValidationError):
        _external(new_phrasing="原句（出处 [[s2]]）")


def test_external_citation_extra_marker_raises_validation_error():
    """标记集合是严格相等：多出一个未绑定标记同样非法。"""
    with pytest.raises(ValidationError):
        _external(new_phrasing="原句 [[s1]] 又引 [[s2]]")


def test_external_citation_repeated_bound_marker_ok():
    """同一绑定 id 出现多次，集合仍 == {bound}，合法。"""
    entry = _external(new_phrasing="首次 [[s1]] 再次 [[s1]]")
    assert entry.bound_evidence_id == "s1"


def test_internal_arithmetic_with_marker_raises_validation_error():
    """internal_arithmetic 不得携带任何 [[id]] 标记。"""
    with pytest.raises(ValidationError):
        RewriteMapEntry(
            original_span="原句",
            defect="计算错误",
            action="纠正",
            evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
            bound_evidence_id=None,
            delta_fact="42",
            new_phrasing="改后句 [[s1]]",
        )


def test_internal_arithmetic_without_binding_ok():
    """internal_arithmetic + None 绑定 + 无标记：合法（issue #16 契约保留）。"""
    entry = RewriteMapEntry(
        original_span="原句",
        defect="计算错误",
        action="纠正",
        evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
        bound_evidence_id=None,
        delta_fact="42",
        new_phrasing="改后句",
    )
    assert entry.bound_evidence_id is None
