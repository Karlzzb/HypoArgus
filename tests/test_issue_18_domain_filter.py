"""Issue #18 acceptance tests: eligibility 准入层冲突型错域过滤。

All tests are provider-free and deterministic (no LLM calls, no network).

Coverage:
- Rule 1: 法律咨询站点 (hostname / path) → 被丢弃
- Rule 2: 教育层次冲突 — 本科文档撞中职/专科口径明显结果 → 丢弃
- Rule 2 Guard: 比较语境（snippet 同时含"中职"与"本科"）→ 保留
- Rule 2 Guard: 文档本身是中职/专科时不触发层次过滤
- Rule 3: 地区冲突 — snippet 明确属他省 → 丢弃
- Rule 3 Guard: 无地区信息结果 → 保留
- Rule 3 Guard: 同地区结果 → 保留
- compute_rewrite_eligibilities: domain_filtered_source_count 正确统计
- compute_rewrite_eligibilities: program_context=None 时退化到只过滤 Rule 1
"""

from __future__ import annotations

import pytest

from agents.rewrite_loop.eligibility import (
    _apply_domain_filter,
    _is_conflicting_domain_source,
    compute_rewrite_eligibilities,
)
from domain import ProgramContext
from infra.retrieval import RetrievalKind, Source


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _source(
    snippet: str = "",
    title: str = "",
    locator: str = "https://example.edu.cn/doc",
    origin: str = "example.edu.cn",
) -> Source:
    return Source(
        source_id="test-src",
        kind=RetrievalKind.NETWORK,
        origin=origin,
        title=title,
        snippet=snippet,
        locator=locator,
        admission_status="ACCEPTED",
    )


def _ug_ctx(
    major_name: str = "计算机科学与技术",
    region: str = "",
) -> ProgramContext:
    return ProgramContext(
        scheme_name="本科人才培养方案",
        major_name=major_name,
        employment_region=region or None,
    )


# ---------------------------------------------------------------------------
# Rule 1: 法律咨询站点
# ---------------------------------------------------------------------------


def test_legal_consult_hostname_is_filtered():
    src = _source(
        snippet="离婚诉讼流程及注意事项",
        locator="https://www.64365.com/zixun/456",
        origin="64365.com",
    )
    assert _is_conflicting_domain_source(src, program_context=None) is True


def test_legal_consult_path_token_is_filtered():
    src = _source(
        snippet="合同纠纷律师咨询",
        locator="https://www.somelaw.com/律师/detail",
        origin="somelaw.com",
    )
    assert _is_conflicting_domain_source(src, program_context=None) is True


def test_legal_consult_snippet_marker_non_edu_filtered():
    src = _source(
        snippet="法律咨询专业律师在线解答",
        locator="https://www.legalhelp.net/",
        origin="legalhelp.net",
    )
    assert _is_conflicting_domain_source(src, program_context=None) is True


def test_edu_site_with_legal_topic_not_filtered():
    """法学院 edu.cn 站点不应被法律咨询规则误杀。"""
    src = _source(
        snippet="法律咨询与律师实践课程介绍",
        locator="https://law.pku.edu.cn/课程/法律咨询/",
        origin="law.pku.edu.cn",
    )
    assert _is_conflicting_domain_source(src, program_context=None) is False


# ---------------------------------------------------------------------------
# Rule 2: 教育层次冲突
# ---------------------------------------------------------------------------


def test_zhongzhi_prominent_in_title_filtered_for_ug():
    """中职字样出现在 title 开头时，本科文档应丢弃该结果。"""
    src = _source(
        title="中职学校人才培养方案编制指南",
        snippet="本指南适用于中等职业学校，规定课程设置要求。",
    )
    assert _is_conflicting_domain_source(src, program_context=_ug_ctx()) is True


def test_gaozhi_in_snippet_lead_filtered_for_ug():
    """高职字样出现在 snippet 前80字内时，本科文档应丢弃。"""
    src = _source(
        snippet="高职院校人才培养质量评估标准，适用于三年制专科。",
        title="院校评估",
    )
    assert _is_conflicting_domain_source(src, program_context=_ug_ctx()) is True


def test_zhongzhi_with_benke_comparative_context_kept():
    """比较语境：snippet 同时含"中职"与"本科"，不应被丢弃（防饿死）。"""
    src = _source(
        snippet="中职升本科学生的转换培养研究，分析两种教育层次的衔接路径。",
        title="中高职衔接研究",
    )
    assert _is_conflicting_domain_source(src, program_context=_ug_ctx()) is False


def test_zhongzhi_doc_does_not_trigger_level_filter():
    """文档本身是中职时，不触发层次过滤（程序上下文含"中职"）。"""
    ctx = ProgramContext(
        scheme_name="中职人才培养方案",
        major_name="汽车维修",
    )
    src = _source(
        title="中职学校课程改革指导意见",
        snippet="规范中等职业学校专业课程体系。",
    )
    assert _is_conflicting_domain_source(src, program_context=ctx) is False


def test_benke_result_for_ug_doc_kept():
    """本科口径结果在本科文档中应保留。"""
    src = _source(
        title="普通本科人才培养方案指导标准",
        snippet="本科专业学分设置原则与课程结构要求。",
    )
    assert _is_conflicting_domain_source(src, program_context=_ug_ctx()) is False


def test_no_level_token_result_kept():
    """无层次信号的结果不应被过滤。"""
    src = _source(
        title="机械工程专业课程体系研究",
        snippet="分析工程类专业核心课程与实验课比例。",
    )
    assert _is_conflicting_domain_source(src, program_context=_ug_ctx()) is False


# ---------------------------------------------------------------------------
# Rule 3: 地区冲突
# ---------------------------------------------------------------------------


def test_foreign_province_in_snippet_lead_filtered():
    """snippet 开头明确属外省，且与 employment_region 不匹配 → 丢弃。"""
    ctx = _ug_ctx(region="广东省")
    src = _source(
        snippet="北京市教育委员会关于本科专业结构调整的通知",
        title="专业调整通知",
    )
    assert _is_conflicting_domain_source(src, program_context=ctx) is True


def test_same_province_snippet_kept():
    """snippet 开头属同一省份 → 保留。"""
    ctx = _ug_ctx(region="广东省")
    src = _source(
        snippet="广东省教育厅关于本科专业设置的指导意见",
        title="专业设置意见",
    )
    assert _is_conflicting_domain_source(src, program_context=ctx) is False


def test_no_region_in_snippet_kept():
    """snippet 无地区信息 → 保留（地区中性）。"""
    ctx = _ug_ctx(region="广东省")
    src = _source(
        snippet="工程专业认证标准及课程要求分析",
        title="认证标准",
    )
    assert _is_conflicting_domain_source(src, program_context=ctx) is False


def test_no_program_context_region_not_filtered():
    """无 program_context 时，Rule 3 不触发，普通外省结果保留（Rule 1/2 独立）。"""
    src = _source(
        snippet="北京市普通本科课程标准",
        title="课程标准",
    )
    assert _is_conflicting_domain_source(src, program_context=None) is False


# ---------------------------------------------------------------------------
# _apply_domain_filter: 批量过滤计数
# ---------------------------------------------------------------------------


def test_apply_domain_filter_counts_correctly():
    ctx = _ug_ctx(region="广东省")
    sources = [
        _source(snippet="广东省本科人才培养方案指导", title="广东方案"),           # kept
        _source(title="中职学校课程设置规范", snippet="适用于中等职业学校。"),      # filtered (Rule 2)
        _source(snippet="北京市专业调整通知", title="北京通知"),                    # filtered (Rule 3)
        _source(snippet="工程认证国际标准", title="认证标准"),                      # kept
    ]
    kept, n_filtered = _apply_domain_filter(sources, program_context=ctx)
    assert n_filtered == 2
    assert len(kept) == 2


def test_apply_domain_filter_no_context_only_rule1():
    """无 program_context 时只触发 Rule 1。"""
    sources = [
        _source(
            snippet="离婚诉讼律师咨询",
            locator="https://www.64365.com/",
            origin="64365.com",
        ),  # filtered (Rule 1)
        _source(title="中职学校方案", snippet="中等职业学校课程要求。"),  # kept (Rule 2 无 ctx)
    ]
    kept, n_filtered = _apply_domain_filter(sources, program_context=None)
    assert n_filtered == 1
    assert len(kept) == 1


# ---------------------------------------------------------------------------
# compute_rewrite_eligibilities: domain_filtered_source_count
# ---------------------------------------------------------------------------


def test_compute_rewrite_eligibilities_reports_domain_filtered_count():
    """domain_filtered_source_count 被正确传入 summary。"""
    from domain import (
        Argument,
        ArgumentType,
        ClaimDirection,
        ClaimProvenance,
        EvidenceDecision,
        EvidenceJudgmentMode,
        EvidenceRole,
        EvidenceVerdict,
        Hypothesis,
        HypothesisRelation,
        HypothesisStatus,
        MergeAction,
        MergeDecision,
        ParagraphRecord,
        VerificationRoute,
    )

    para = ParagraphRecord(
        paragraph_id="p1",
        original_content="计算机科学与技术专业培养应用型本科人才。",
        summary="专业介绍",
    )
    argument = Argument(
        argument_id="arg1",
        paragraph_id="p1",
        source_text="培养应用型本科人才",
        source_anchor="培养应用型本科人才",
        argument_type=ArgumentType.MAIN_CLAIM,
        claim_provenance=ClaimProvenance.VERBATIM,
        alignment_confidence=0.90,
        merge_decision=MergeDecision(
            action=MergeAction.KEEP, reason="test", basis=""
        ),
    )
    decision = EvidenceDecision(
        item_id="arg1",
        paragraph_id="p1",
        target_text="培养应用型本科人才",
        verdict=EvidenceVerdict.INCONCLUSIVE,
        effective_verdict=EvidenceVerdict.INCONCLUSIVE,
        claim_direction=ClaimDirection.FORWARD_ORIGINAL_CLAIM,
        supporting_citation_ids=[],
        refuting_citation_ids=[],
        supplementary_citation_ids=[],
        citation_ids=[],
        judgment_mode=EvidenceJudgmentMode.FACT_VERIFICATION,
        evidence_role=EvidenceRole.DIRECT_SUPPORT,
        rationale_sufficient=False,
        reason="无证据",
        basis="",
        rewrite_instruction="",
        verification_route=VerificationRoute.EXTERNAL_SEARCH,
    )

    # 混合好坏 sources — 中职结果在本科文档里应被过滤
    good_source = _source(
        snippet="本科应用型人才培养质量标准",
        title="质量标准",
        locator="https://moe.gov.cn/doc1",
        origin="moe.gov.cn",
    )
    bad_source = _source(
        snippet="中职学校人才培养工作水平评估方案",
        title="中职评估",
        locator="https://example.edu.cn/doc2",
        origin="example.edu.cn",
    )
    good_source = good_source.model_copy(update={"source_id": "good-1"})
    bad_source = bad_source.model_copy(update={"source_id": "bad-1"})

    ctx = ProgramContext(scheme_name="本科人才培养方案", major_name="计算机科学与技术")

    _, summary = compute_rewrite_eligibilities(
        argument_tree=[argument],
        citations={"arg1": [good_source, bad_source]},
        decisions={"arg1": decision},
        paragraph_list=[para],
        program_context=ctx,
    )
    assert summary.domain_filtered_source_count == 1


def test_compute_rewrite_eligibilities_no_filter_without_program_context():
    """无 program_context 时，domain_filtered_source_count 为 0（Rule 1 无命中）。"""
    from domain import (
        Argument,
        ArgumentType,
        ClaimDirection,
        ClaimProvenance,
        EvidenceDecision,
        EvidenceJudgmentMode,
        EvidenceRole,
        EvidenceVerdict,
        Hypothesis,
        MergeAction,
        MergeDecision,
        ParagraphRecord,
        VerificationRoute,
    )

    para = ParagraphRecord(
        paragraph_id="p2",
        original_content="专业课程设置满足行业需求。",
        summary="课程说明",
    )
    argument2 = Argument(
        argument_id="arg2",
        paragraph_id="p2",
        source_text="课程设置满足行业需求",
        source_anchor="课程设置满足行业需求",
        argument_type=ArgumentType.MAIN_CLAIM,
        claim_provenance=ClaimProvenance.VERBATIM,
        alignment_confidence=0.90,
        merge_decision=MergeDecision(action=MergeAction.KEEP, reason="test", basis=""),
    )
    decision = EvidenceDecision(
        item_id="arg2",
        paragraph_id="p2",
        target_text="课程设置满足行业需求",
        verdict=EvidenceVerdict.INCONCLUSIVE,
        effective_verdict=EvidenceVerdict.INCONCLUSIVE,
        claim_direction=ClaimDirection.FORWARD_ORIGINAL_CLAIM,
        supporting_citation_ids=[],
        refuting_citation_ids=[],
        supplementary_citation_ids=[],
        citation_ids=[],
        judgment_mode=EvidenceJudgmentMode.FACT_VERIFICATION,
        evidence_role=EvidenceRole.DIRECT_SUPPORT,
        rationale_sufficient=False,
        reason="无证据",
        basis="",
        rewrite_instruction="",
        verification_route=VerificationRoute.EXTERNAL_SEARCH,
    )
    src = _source(
        snippet="中职学校课程改革",
        title="课程改革",
    ).model_copy(update={"source_id": "s1"})

    _, summary = compute_rewrite_eligibilities(
        argument_tree=[argument2],
        citations={"arg2": [src]},
        decisions={"arg2": decision},
        paragraph_list=[para],
        program_context=None,  # 无 ctx → Rule 2/3 不触发
    )
    assert summary.domain_filtered_source_count == 0
