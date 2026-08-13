"""
Issue #16 outcome-contract seam tests.

Verify the map-based rewrite contract is load-bearing:
- RewriteMap/RewriteMapEntry types exist with the specified fields
- LLM client split into plan→write exists
- Old A/B/C/semantic validators are gone
- No secret fallback remains
"""

from __future__ import annotations

from agents.rewrite_loop.contract import (
    RewriteMap,
    RewriteMapEntry,
    RewriteMapEvidenceKind,
)


def test_rewrite_map_entry_contract_has_seven_fields():
    """Verify RewriteMapEntry has the 7 contract fields."""
    entry = RewriteMapEntry(
        original_span="test span",
        defect="test defect",
        action="test action",
        evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
        bound_evidence_id="id_1",
        delta_fact="test fact",
        # issue #37 硬校验：[[id]] 标记集合必须 == {bound_evidence_id}。
        new_phrasing="new text [[id_1]]",
    )
    assert entry.original_span == "test span"
    assert entry.defect == "test defect"
    assert entry.action == "test action"
    assert entry.evidence_kind == RewriteMapEvidenceKind.EXTERNAL_CITATION
    assert entry.bound_evidence_id == "id_1"
    assert entry.delta_fact == "test fact"
    assert entry.new_phrasing == "new text [[id_1]]"


def test_rewrite_map_has_entries_and_honest_empty():
    """Verify RewriteMap has entries list and honest_empty flag."""
    map_obj = RewriteMap(paragraph_id="p1", entries=[], honest_empty=True)
    assert map_obj.paragraph_id == "p1"
    assert isinstance(map_obj.entries, list)
    assert map_obj.honest_empty is True


def test_evidence_kind_enum_has_two_branches():
    """Verify evidence_kind has external_citation and internal_arithmetic."""
    assert RewriteMapEvidenceKind.EXTERNAL_CITATION == "external_citation"
    assert RewriteMapEvidenceKind.INTERNAL_ARITHMETIC == "internal_arithmetic"


def test_internal_arithmetic_allows_none_bound_evidence_id():
    """internal_arithmetic evidence can have None for bound_evidence_id."""
    entry = RewriteMapEntry(
        original_span="原句",
        defect="计算错误",
        action="fix_arithmetic",
        evidence_kind=RewriteMapEvidenceKind.INTERNAL_ARITHMETIC,
        bound_evidence_id=None,
        delta_fact="42",
        new_phrasing="改后句",
    )
    assert entry.evidence_kind == RewriteMapEvidenceKind.INTERNAL_ARITHMETIC
    assert entry.bound_evidence_id is None


def test_plan_and_write_prompt_builders_exist():
    """Verify plan and write prompt modules exist as separate files."""
    from agents.rewrite import plan_prompt, write_prompt

    assert hasattr(plan_prompt, "build_plan_prompt")
    assert hasattr(write_prompt, "build_write_prompt")


def test_rewrite_paragraphs_uses_new_contract():
    """Verify rewrite_paragraphs signature uses the new map-based flow."""
    import inspect

    from agents.rewrite.agent import rewrite_paragraphs

    sig = inspect.signature(rewrite_paragraphs)
    # Should have decisions and ai_search_bundles parameters (sources come from bundles)
    assert "decisions" in sig.parameters
    assert "ai_search_bundles" in sig.parameters


def test_old_rule_validators_removed():
    """Verify A/B/C/semantic rule validators no longer exist."""
    from agents.rewrite import agent

    # These should NOT exist
    assert not hasattr(agent, "_validate_a_rules")
    assert not hasattr(agent, "_validate_b_rules")
    assert not hasattr(agent, "_validate_c_rules")
    assert not hasattr(agent, "_validate_semantic_rules")
    assert not hasattr(agent, "_check_a_boundary")
    assert not hasattr(agent, "_check_b_boundary")


def test_no_deterministic_safe_fallback():
    """Verify no secret fallback logic remains."""
    from agents.rewrite import agent

    assert not hasattr(agent, "_deterministic_safe_fallback")
    assert not hasattr(agent, "_build_deterministic_fallback")


def test_issue35_plan_write_gates_removed():
    """issue #35：plan/write 质量门与防幻觉 helper 已删除，不再存在于 rewrite agent。

    门后移到 prompt 契约层（空 allowed set 用 NO_EVIDENCE 指令变体、
    ``bound_evidence_id=None`` 不序列化），legacy 循环只剩 provider 失败 /
    空输出重试；以下符号必须保持不存在。
    """
    from agents.rewrite import agent

    for name in (
        "_validate_rewrite_map",
        "_validate_rewrite_text",
        "_GateResult",
        "_markdown_structure_issue",
        "_entry_is_trivial",
    ):
        assert not hasattr(agent, name)


