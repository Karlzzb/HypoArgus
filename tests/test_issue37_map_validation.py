"""Issue #37：RewriteMap span 命中校验（先红后绿）。

plan 返回后代码校验每条 original_span 在段落原文中字面命中、唯一、entry 间
不重叠；校验原因回喂 plan 重试。本文件测纯校验器 seam：
``validate_rewrite_map(rewrite_map, original_content) -> list[str]``。
"""

from __future__ import annotations

from agents.rewrite.map_validation import validate_rewrite_map
from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEvidenceKind,
)

_ORIGINAL = "第一句保持不动。第二句需要修订。第三句也保持。"


def _entry(span: str, phrasing: str, **overrides: object) -> RewriteMapEntry:
    base: dict[str, object] = {
        "original_span": span,
        "defect": "缺陷",
        "action": "修订",
        "evidence_kind": RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
        "bound_evidence_id": None,
        "delta_fact": "",
        "new_phrasing": phrasing,
    }
    base.update(overrides)
    return RewriteMapEntry(**base)  # type: ignore[arg-type]


def _map(*entries: RewriteMapEntry) -> RewriteMap:
    return RewriteMap(paragraph_id="p1", entries=list(entries))


def test_valid_map_has_no_violations():
    m = _map(_entry("第二句需要修订。", "第二句已修订。"))
    assert validate_rewrite_map(m, _ORIGINAL) == []


def test_span_not_found_is_violation():
    m = _map(_entry("原文中不存在的片段", "新句"))
    violations = validate_rewrite_map(m, _ORIGINAL)
    assert len(violations) == 1
    assert "未命中" in violations[0]


def test_ambiguous_span_is_violation():
    original = "重复句。重复句。结尾。"
    m = _map(_entry("重复句。", "改写句。"))
    violations = validate_rewrite_map(m, original)
    assert len(violations) == 1
    assert "多义" in violations[0]


def test_empty_span_is_violation():
    # 空 span 合法 entry 无法构造，走 model_construct 绕过模型层校验
    entry = RewriteMapEntry.model_construct(
        original_span="",
        defect="缺陷",
        action="修订",
        evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
        bound_evidence_id=None,
        delta_fact="",
        new_phrasing="新句",
    )
    violations = validate_rewrite_map(_map(entry), _ORIGINAL)
    assert any("空" in v for v in violations)


def test_overlapping_spans_are_violation():
    m = _map(
        _entry("第二句需要修订。", "甲。"),
        _entry("需要修订。第三句", "乙。"),
    )
    violations = validate_rewrite_map(m, _ORIGINAL)
    assert any("重叠" in v for v in violations)


def test_adjacent_non_overlapping_spans_ok():
    m = _map(
        _entry("第一句保持不动。", "甲。"),
        _entry("第二句需要修订。", "乙。"),
    )
    assert validate_rewrite_map(m, _ORIGINAL) == []


def test_model_construct_bypass_binding_violation_still_caught():
    """纵深防御：model_construct 绕过硬校验的非法 entry 仍被代码校验捕获。"""
    entry = RewriteMapEntry.model_construct(
        original_span="第二句需要修订。",
        defect="未给出来源",
        action="补充出处",
        evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
        bound_evidence_id=None,
        delta_fact="",
        new_phrasing="第二句有出处 [[s1]]。",
    )
    violations = validate_rewrite_map(
        RewriteMap.model_construct(paragraph_id="p1", entries=[entry], honest_empty=False),
        _ORIGINAL,
    )
    assert any("bound_evidence_id" in v or "标记" in v for v in violations)


def test_violation_messages_are_actionable_feedback():
    """回喂 plan 重试的消息必须指明 entry 序号与原因（可操作的反馈）。"""
    m = _map(
        _entry("第二句需要修订。", "乙。"),
        _entry("不存在", "丙。"),
    )
    violations = validate_rewrite_map(m, _ORIGINAL)
    assert len(violations) == 1
    assert "1" in violations[0]  # entry 序号（0-based 或 1-based 均可，须出现）
    assert "未命中" in violations[0]
