"""
Issue #16 outcome-contract seam tests.

Verify the map-based rewrite contract is load-bearing:
- RewriteMap/RewriteMapEntry types exist with the specified fields
- LLM client split into plan→write exists
- Old A/B/C/semantic validators are gone
- No secret fallback remains
"""

from __future__ import annotations

import pytest

from agents.rewrite_loop.contract import (
    RewriteMapEntry,
    RewriteMap,
    RewriteMapEvidenceKind,
    RewriteActionUnit,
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
        new_phrasing="new text",
    )
    assert entry.original_span == "test span"
    assert entry.defect == "test defect"
    assert entry.action == "test action"
    assert entry.evidence_kind == RewriteMapEvidenceKind.EXTERNAL_CITATION
    assert entry.bound_evidence_id == "id_1"
    assert entry.delta_fact == "test fact"
    assert entry.new_phrasing == "new text"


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
    from agents.rewrite.agent import rewrite_paragraphs
    import inspect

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


def test_validate_rewrite_map_function_exists():
    """Verify the consolidated map validator exists."""
    from agents.rewrite.agent import _validate_rewrite_map

    assert callable(_validate_rewrite_map)


def test_entry_is_trivial_helper_exists():
    """Verify trivial-entry detector exists."""
    from agents.rewrite.agent import _entry_is_trivial

    assert callable(_entry_is_trivial)

    # Test trivial detection
    trivial = RewriteMapEntry(
        original_span="unchanged",
        defect="none",
        action="keep",
        evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
        bound_evidence_id="id_1",
        delta_fact="",
        new_phrasing="unchanged",
    )
    assert _entry_is_trivial(trivial)

    # Test non-trivial
    nontrivial = RewriteMapEntry(
        original_span="old",
        defect="defect",
        action="fix",
        evidence_kind=RewriteMapEvidenceKind.EXTERNAL_CITATION,
        bound_evidence_id="id_1",
        delta_fact="new fact",
        new_phrasing="new phrasing",
    )
    assert not _entry_is_trivial(nontrivial)


