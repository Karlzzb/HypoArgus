"""prototype_001 纯 checker 单测（provider-free、确定性、零网络）。

测外部行为：结构卫生、map 合法性、不变量①、错域过滤、算术 map 条构造。
不测 LLM 调用本身（那属 real_llm seam，见 ``test_real_llm_prototype_001.py``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SCRIPTS = str(_REPO / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pytest  # noqa: E402

# arithmetic_map 依赖生产包 agents.verification.internal_calculator（已 editable 安装）。
from prototype_001.arithmetic_map import (  # noqa: E402
    _build_map_entry,
    looks_arithmetic,
    measure_arithmetic_stability,
    run_calculator,
)
from prototype_001.eligibility_conflict import (  # noqa: E402
    apply_conflict_filter,
    infer_program_level,
)
from prototype_001.llm_json import normalize_payload_array, parse_json  # noqa: E402
from prototype_001.plan_map import (  # noqa: E402
    RewriteMapEntry,
    check_entry_legality,
    invariant1_violations,
    measure_map,
    parse_map,
)
from prototype_001.six_angle import (  # noqa: E402
    HYPOTHESIS_ANGLES,
    ParsedHypothesis,
    check_falsifiability,
    measure_hypotheses,
    parse_hypotheses,
)
from prototype_001.trace_loader import Evidence, ProgramContext  # noqa: E402

from agents.verification.internal_calculator import InternalCalculationResult  # noqa: E402

TRACE_PATH = _REPO / "logs/trace-f699a11a6a094195a8a917f21134fcd0.json"


# --------------------------------------------------------------------------- #
# llm_json
# --------------------------------------------------------------------------- #


def test_parse_json_strips_fence_and_extracts_first_json():
    raw = "```json\n[{\"text\": \"a\"}]\n```"
    assert parse_json(raw, "t") == [{"text": "a"}]


def test_parse_json_picks_first_array_when_text_follows():
    raw = '前置文字 [{"a": 1}] 后置文字'
    assert parse_json(raw, "t") == [{"a": 1}]


def test_parse_json_raises_on_no_json():
    with pytest.raises(ValueError, match="找不到 JSON"):
        parse_json("纯文字无 JSON", "t")


def test_normalize_payload_array_array_passthrough():
    assert normalize_payload_array([1, 2], "text", "t") == [1, 2]


def test_normalize_payload_array_dict_with_single_list():
    assert normalize_payload_array({"results": [1, 2]}, "text", "t") == [1, 2]


def test_normalize_payload_array_single_item_dict():
    payload = {"text": "hi"}
    assert normalize_payload_array(payload, "text", "t") == [{"text": "hi"}]


# --------------------------------------------------------------------------- #
# six_angle.parse_hypotheses — 结构卫生
# --------------------------------------------------------------------------- #


def _hp(**kw) -> dict:
    base = {
        "text": "t",
        "refute_condition": "rc",
        "angle": "假设",
        "evidence_retrievable": True,
        "grounding_result_ids": [],
        "web_query": "武汉市 2024 年 GDP",
    }
    base.update(kw)
    return base


def test_parse_hypotheses_drops_missing_text():
    out = parse_hypotheses([{"text": "", "refute_condition": "rc", "angle": "假设", "evidence_retrievable": True}], max_count=6)
    assert out == []


def test_parse_hypotheses_drops_missing_refute_condition():
    out = parse_hypotheses([_hp(refute_condition="")], max_count=6)
    assert out == []


def test_parse_hypotheses_drops_evidence_not_retrievable():
    out = parse_hypotheses([_hp(evidence_retrievable=False)], max_count=6)
    assert out == []


def test_parse_hypotheses_drops_illegal_angle():
    out = parse_hypotheses([_hp(angle="瞎编角度")], max_count=6)
    assert out == []
    # 合法 angle 保留
    for angle in HYPOTHESIS_ANGLES:
        kept = parse_hypotheses([_hp(angle=angle)], max_count=6)
        assert len(kept) == 1 and kept[0].angle == angle


def test_parse_hypotheses_filters_grounding_ids_not_in_valid_set():
    out = parse_hypotheses(
        [_hp(grounding_result_ids=["a1", "a2", "ghost"])],
        max_count=6,
        valid_grounding_ids=frozenset({"a1", "a2"}),
    )
    assert out[0].grounding_result_ids == ["a1", "a2"]


def test_parse_hypotheses_truncates_to_max_count():
    items = [_hp(text=f"t{i}") for i in range(10)]
    out = parse_hypotheses(items, max_count=3)
    assert len(out) == 3


def test_parse_hypotheses_web_query_missing_defaults_empty_not_dropped():
    out = parse_hypotheses([_hp(web_query=None)], max_count=6)
    assert len(out) == 1 and out[0].web_query == ""


# --------------------------------------------------------------------------- #
# six_angle.check_falsifiability / measure
# --------------------------------------------------------------------------- #


def test_falsifiability_well_formed_web_query():
    h = ParsedHypothesis(text="武汉市数字经济人才缺口扩大", refute_condition="rc", angle="假设", web_query="武汉市 2024 年数字经济人才缺口数量")
    chk = check_falsifiability(h)
    assert chk.is_falsifiable
    assert chk.web_query_well_formed


def test_falsifiability_web_query_self_is_not_well_formed():
    h = ParsedHypothesis(text="同一句", refute_condition="rc", angle="假设", web_query="同一句")
    chk = check_falsifiability(h)
    assert chk.is_falsifiable  # 结构卫生仍过（可证伪）
    assert not chk.web_query_well_formed  # 但 web_query 不合规（=假说表述本身）


def test_falsifiability_web_query_over_120_not_well_formed():
    long_wq = "武汉市" + "x" * 130
    h = ParsedHypothesis(text="t", refute_condition="rc", angle="假设", web_query=long_wq)
    assert not check_falsifiability(h).web_query_well_formed


def test_measure_hypotheses_yield_and_web_query_rate():
    parsed = [
        ParsedHypothesis(text="t1", refute_condition="rc", angle="假设", web_query="武汉市 2024 年 GDP"),
        # web_query == 假说表述本身 → 不合规
        ParsedHypothesis(text="同一句", refute_condition="rc", angle="预言", web_query="同一句"),
    ]
    m = measure_hypotheses(parsed, max_count=6)
    assert m.parsed_count == 2
    assert m.falsifiable_count == 2
    assert m.web_query_well_formed_count == 1
    assert m.yield_rate == 2 / 6
    assert m.web_query_rate == 0.5


# --------------------------------------------------------------------------- #
# plan_map.parse_map / check_entry_legality / invariant1
# --------------------------------------------------------------------------- #


def _entry(**kw) -> RewriteMapEntry:
    base = {
        "original_span": "原句",
        "defect": "未给出来源",
        "action": "补出处",
        "evidence_kind": "external_citation",
        "bound_evidence_id": "s1",
        "delta_fact": "武汉市 2024 年数据",
        "new_phrasing": "原句（[[s1]]）",
    }
    base.update(kw)
    return RewriteMapEntry(**base)


def test_parse_map_extracts_entries_and_new_text():
    payload = {
        "rewrite_map": [
            {"original_span": "a", "defect": "d", "action": "act", "evidence_kind": "external_citation",
             "bound_evidence_id": "s1", "delta_fact": "x", "new_phrasing": "a[[s1]]"}
        ],
        "new_paragraph_text": "新段",
    }
    entries, new_text = parse_map(payload)
    assert len(entries) == 1 and entries[0].bound_evidence_id == "s1"
    assert new_text == "新段"


def test_parse_map_non_dict_payload_returns_empty():
    entries, new_text = parse_map([])
    assert entries == [] and new_text == ""


def test_check_entry_legality_external_legal():
    snippet_by_id = {"s1": "武汉市 2024 年数据 支撑主张"}
    legal = check_entry_legality(
        _entry(delta_fact="武汉市 2024 年数据"),
        allowed_citation_ids={"s1"},
        snippet_by_id=snippet_by_id,
    )
    assert legal.legal, legal.reasons


def test_check_entry_legality_external_bound_not_in_pool():
    legal = check_entry_legality(
        _entry(bound_evidence_id="ghost"),
        allowed_citation_ids={"s1"},
        snippet_by_id={"s1": "..."},
    )
    assert not legal.legal and any("不在证据池" in r for r in legal.reasons)


def test_check_entry_legality_external_delta_not_in_snippet():
    legal = check_entry_legality(
        _entry(delta_fact="完全不在 snippet 里的胡编数值 99999"),
        allowed_citation_ids={"s1"},
        snippet_by_id={"s1": "武汉市 2024 年数据"},
    )
    assert not legal.legal and any("delta_fact 不 ⊆ snippet" in r for r in legal.reasons)


def test_check_entry_legality_external_missing_marker():
    legal = check_entry_legality(
        _entry(new_phrasing="原句无角标"),
        allowed_citation_ids={"s1"},
        snippet_by_id={"s1": "武汉市 2024 年数据"},
    )
    assert not legal.legal and any("角标" in r for r in legal.reasons)


def test_check_entry_legality_internal_arithmetic_legal():
    # 提供真实 INCONSISTENT 场景：原 span「合计 12 学分」在原文里可算且错（3+6=9≠12）
    entry = _entry(
        original_span="合计 12 学分",
        evidence_kind="internal_arithmetic",
        bound_evidence_id="none",
        delta_fact="9.0学分",  # 重算正确值
        new_phrasing="合计 9.0 学分（经复核）",
    )
    paragraph_text = "必修 3 学分，选修 6 学分，合计 12 学分。"
    legal = check_entry_legality(
        entry,
        allowed_citation_ids=set(),
        snippet_by_id={},
        paragraph_text=paragraph_text,
    )
    assert legal.legal, legal.reasons


def test_check_entry_legality_internal_with_marker_is_illegal():
    entry = _entry(
        evidence_kind="internal_arithmetic",
        bound_evidence_id="none",
        delta_fact="161.5学分",
        new_phrasing="总学分 161.5学分[[s1]]",
    )
    legal = check_entry_legality(entry, allowed_citation_ids=set(), snippet_by_id={})
    assert not legal.legal and any("角标" in r for r in legal.reasons)


def test_check_entry_legality_defect_equals_action_flagged():
    legal = check_entry_legality(
        _entry(defect="补出处", action="补出处"),
        allowed_citation_ids={"s1"},
        snippet_by_id={"s1": "武汉市 2024 年数据"},
    )
    assert not legal.legal and any("defect 与 action" in r for r in legal.reasons)


def test_invariant1_unmapped_sentence_must_be_preserved():
    original = "句一。句二。句三。"
    # map 只改「句二」；句一、句三 必须逐字保留
    entries = [_entry(original_span="句二", new_phrasing="句二改写[[s1]]", delta_fact="武汉市 2024 年数据")]
    # 输出丢了句三 → 违规
    new_text = "句一。句二改写。"
    violations = invariant1_violations(original, entries, new_text)
    assert any("句三" in v for v in violations)


def test_invariant1_passes_when_unmapped_sentences_preserved():
    original = "句一。句二。句三。"
    entries = [_entry(original_span="句二", new_phrasing="句二改写[[s1]]", delta_fact="武汉市 2024 年数据")]
    new_text = "句一。句二改写。句三。"
    assert invariant1_violations(original, entries, new_text) == []


def test_measure_map_legal_rate_and_invariant():
    snippet_by_id = {"s1": "武汉市 2024 年数据"}
    entries = [
        _entry(original_span="句二", new_phrasing="句二[[s1]]", delta_fact="武汉市 2024 年数据"),
        _entry(original_span="句三", bound_evidence_id="ghost", new_phrasing="句三[[ghost]]"),
    ]
    metrics = measure_map(
        entries,
        allowed_citation_ids={"s1"},
        snippet_by_id=snippet_by_id,
        original_content="句一。句二。句三。",
        new_paragraph_text="句一。句二。句三。",
    )
    assert metrics.entry_count == 2
    assert metrics.legal_entry_count == 1
    assert metrics.legal_entry_rate == 0.5


def test_measure_map_honest_empty_when_no_entries():
    metrics = measure_map(
        [],
        allowed_citation_ids={"s1"},
        snippet_by_id={"s1": "x"},
        original_content="原文。",
        new_paragraph_text="原文。",
    )
    assert metrics.honest_empty
    assert metrics.entry_count == 0


# --------------------------------------------------------------------------- #
# eligibility_conflict
# --------------------------------------------------------------------------- #


def _ev(snippet="", title="", origin="", site_name="") -> Evidence:
    return Evidence(source_id="s", title=title, snippet=snippet, origin=origin, site_name=site_name)


def test_infer_program_level_vocational_code():
    ctx = ProgramContext(major_name="计算机应用技术", employment_region="武汉市")
    assert infer_program_level(ctx, code="510201").level == "vocational"


def test_infer_program_level_unknown_when_no_signal():
    ctx = ProgramContext(major_name="计算机应用技术", employment_region="武汉市")
    assert infer_program_level(ctx).level == "unknown"


def test_conflict_filter_drops_foreign_region():
    ctx = ProgramContext(major_name="计算机应用技术", employment_region="武汉市")
    local = _ev(snippet="武汉市 2024 年数字经济人才数据")
    foreign = _ev(snippet="广州市 2024 年数字经济人才数据")
    result = apply_conflict_filter([local, foreign], ctx)
    assert len(result.kept) == 1 and result.kept[0].snippet.startswith("武汉市")
    assert len(result.dropped) == 1
    assert "地区冲突" in result.dropped[0].reason


def test_conflict_filter_keeps_comparison_context_with_local_mention():
    ctx = ProgramContext(major_name="计算机应用技术", employment_region="武汉市")
    # 提了外地但同时也提了本地（比较语境）→ 不丢
    ev = _ev(snippet="武汉市与广州市 2024 年数字经济对比")
    result = apply_conflict_filter([ev], ctx)
    assert len(result.kept) == 1 and not result.dropped


def test_conflict_filter_drops_legal_consulting_site():
    ctx = ProgramContext(major_name="计算机应用技术", employment_region="武汉市")
    ev = _ev(origin="https://www.findlaw.com", site_name="找法网", snippet="民事诉讼流程")
    result = apply_conflict_filter([ev], ctx)
    assert len(result.dropped) == 1
    assert "站点冲突" in result.dropped[0].reason


def test_conflict_filter_drops_level_conflict():
    # 程序是高职专科（510201），证据谈本科 → 冲突
    ctx = ProgramContext(major_name="计算机应用技术", employment_region="武汉市")
    ev = _ev(snippet="普通本科专业培养方案学分要求")
    result = apply_conflict_filter([ev], ctx, code="510201")
    assert len(result.dropped) == 1
    assert "层次冲突" in result.dropped[0].reason


# --------------------------------------------------------------------------- #
# arithmetic_map
# --------------------------------------------------------------------------- #


def test_looks_arithmetic_true_for_credit_paragraph():
    assert looks_arithmetic("本专业总学分162；必修134.5，选修27.5。")


def test_looks_arithmetic_false_for_plain_text():
    assert not looks_arithmetic("本专业立足区域数字经济发展。")


def test_run_calculator_consistent_total():
    # 合计形式：分项均带单位，与合计对账一致
    result = run_calculator("p", "合计12学分", "必修3学分、选修9学分，合计12学分。")
    assert result.status == "CONSISTENT"
    assert result.expected_value == 12.0


def test_run_calculator_inconsistent_total():
    # 分项加总 3+6=9 ≠ 列示合计 12 → INCONSISTENT，重算正确值 9
    result = run_calculator("p", "合计12学分", "必修3学分、选修6学分，合计12学分。")
    assert result.status == "INCONSISTENT"
    assert result.expected_value == 9.0


def test_build_map_entry_for_inconsistent():
    result = InternalCalculationResult(
        status="INCONSISTENT",
        expression="3 + 6",
        expected_value=9.0,
        observed_value=12.0,
        unit="学分",
        reason="文内分项加总为9学分，与列示合计12学分不一致",
    )
    entry = _build_map_entry("p", "合计12学分", result)
    assert entry.evidence_kind == "internal_arithmetic"
    assert entry.bound_evidence_id == "none"
    assert entry.delta_fact == "9.0学分"
    # 内部算术条不带角标
    paragraph_text = "必修3学分、选修6学分，合计12学分。"
    legal = check_entry_legality(
        entry,
        allowed_citation_ids=set(),
        snippet_by_id={},
        paragraph_text=paragraph_text,
    )
    assert legal.legal, legal.reasons


def test_measure_arithmetic_stability_deterministic_and_produces_map_entry():
    paragraphs = [
        ("p1", "合计12学分", "必修3学分、选修6学分，合计12学分。"),  # INCONSISTENT → map 条
        ("p2", "合计12学分", "必修3学分、选修9学分，合计12学分。"),  # CONSISTENT
        ("p3", "", "本专业立足区域数字经济发展。"),  # 非算术段 → 不计入 detected
    ]
    metrics = measure_arithmetic_stability(paragraphs)
    assert metrics.detected_count == 2  # p3 不含算术 token
    assert metrics.inconsistent_count == 1
    assert metrics.map_entry_count == 1
    assert metrics.stability_pass  # 确定性：两次重算 verdict 一致


# --------------------------------------------------------------------------- #
# trace_loader：在真实 trace 上端到端验证加载形状（离线、零网络）
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not TRACE_PATH.exists(), reason="trace JSON 不在本地")
def test_load_trace_real_shape():
    from prototype_001.trace_loader import load_trace

    doc = load_trace(TRACE_PATH)
    assert doc.original_doc  # 源文档非空
    assert len(doc.paragraphs) > 0
    assert doc.program_context.major_name == "计算机应用技术"
    # trace f699a11a 有 85 段、41 ai_search_bundle
    assert len(doc.paragraphs) == 85
    # 至少一段有证据
    has_evidence = any(doc.evidence_for(p.paragraph_id) for p in doc.paragraphs)
    assert has_evidence
    # snippet_by_id 与 evidence 一致
    for paragraph in doc.paragraphs:
        evs = doc.evidence_for(paragraph.paragraph_id)
        if evs:
            sbi = doc.snippet_by_id(paragraph.paragraph_id)
            assert set(sbi) == {e.source_id for e in evs}
