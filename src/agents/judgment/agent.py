"""裁决 Agent：judgment 五合一节点（PRD §5、ADR-0017）。

检索（retrieval 节点产 citations）之后的五节点（verification ReAct 取证 / hypothesis 取证 /
merge / impact / consistency）并入单一 ``judgment`` 节点。本模块吃 ``citations`` 判
per-argument / per-hypothesis 终态，再按序调用**不动**的 ``merge`` / ``impact`` /
``consistency`` 纯函数、整树写回 ``argument_tree``（单写者，故裁撤
``argument_credibility`` partial channel）。

编排顺序（控制流落代码而非 prompt 散文，DEVELOPMENT.md §11 铁律）：

1. ``llm.judge(...)`` 取 per-argument / per-hypothesis 终态（:class:`JudgmentResult`）。
2. 构造局部 ``argument_credibility`` dict（verdict↔:class:`ArgumentStatus`）+
   ``updated_hypotheses``（把各 :class:`Hypothesis.status` 由 pending 换为终态）。
3. ``merge_with_partials`` 字段级合流两 partial + 跑 12 格矩阵裁决（**复用**
   :func:`agents.merge.merge_with_partials`，逻辑不动）。
4. ``impact`` 影响传导（**复用** :func:`agents.impact.impact`，纯函数不动）。
5. ``consistency`` 一致性校验贴批注（**复用** :func:`agents.consistency.consistency`，纯函数不动）。
6. 返回 :class:`JudgmentOutcome`（整树 + 终态化假说）。

输入压缩铁律（PRD §7）：喂给 LLM seam 的只含段 ``original_content``（每段一份，取自
段落聚合根 ``ParagraphRecord``）+ 假说 ``text`` + citation 片段 + ``session_context`` /
``query_time_range`` 背景；**不回灌**
``status`` / ``argument_weight`` / ``parent_id`` / ``children_ids`` / ``issue_tags`` /
``merge_decision``——这些由本模块在调用前后管理、不进 prompt。真实 prompt 构造属
:mod:`infra.llm_adapters` 的 ``QwenJudgmentLlmClient``；本模块的
:func:`judge_and_adjudicate` 与 provider 无关、可独立单测。

状态语义（ADR-0008 对称）：原文侧 ``credible / doubtful / error`` ↔ 假说侧
``supported / doubtful / refuted``。judgment 据 citations 判终态后，merge 矩阵读
``原文.status × 假说.status`` 裁决 KEEP/REPLACE/REWRITE/SUPPLEMENT/CONFLICT/FREEZE。
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from agents.consistency import consistency
from agents.impact import impact
from agents.judgment.contract import (
    HypothesisVerdictEntry,
    JudgmentArgumentVerdict,
    JudgmentHypothesisVerdict,
    JudgmentLlmClient,
    JudgmentOutcome,
    JudgmentResult,
)
from agents.judgment.polarity import reconcile_evidence_decision
from agents.merge import merge, merge_with_partials
from agents.verification.internal_calculator import (
    InternalCalculationStatus,
    calculate_internal_claim,
)
from domain import (
    Argument,
    ArgumentStatus,
    ClaimDirection,
    ClaimType,
    EvidenceDecision,
    EvidenceJudgmentMode,
    EvidenceRole,
    EvidenceVerdict,
    Hypothesis,
    HypothesisOrigin,
    HypothesisStatus,
    ParagraphRecord,
    SessionContext,
    TimeRange,
    VerificationRoute,
)
from infra.retrieval import RetrievalKind, Source

__all__ = [
    "apply_evidence_decisions",
    "apply_single_evidence_decision",
    "judge_and_adjudicate",
]


def _internal_arithmetic_claim_polarity(text: str) -> int:
    """Return +1 for consistency, -1 for an asserted mismatch, else 0."""

    value = re.sub(r"\s+", "", text or "")
    if not value:
        return 0
    if re.search(
        r"(?:不存在|没有|未发现|无)(?:明显)?(?:误差|错误|偏差|矛盾|遗漏|不一致)",
        value,
    ):
        return 1
    if re.search(
        r"(?:不一致|不相等|不吻合|不准确|错误|误差|偏差|矛盾|遗漏|有误|算错)",
        value,
    ):
        return -1
    if re.search(
        r"(?:一致|相等|吻合|准确|正确|无误|可由.+(?:合计|总计).+验证)",
        value,
    ):
        return 1
    return 0


def _internal_arithmetic_verdict(
    calculation_status: InternalCalculationStatus,
    hypothesis_text: str,
    expected_value: float | None = None,
    observed_value: float | None = None,
) -> EvidenceVerdict:
    """Map calculator truth to the polarity of the judged proposition."""

    if calculation_status is InternalCalculationStatus.UNCOMPUTABLE:
        return EvidenceVerdict.INCONCLUSIVE

    polarity = _internal_arithmetic_claim_polarity(hypothesis_text)
    if polarity:
        document_is_consistent = calculation_status is InternalCalculationStatus.CONSISTENT
        proposition_asserts_consistency = polarity > 0
        return (
            EvidenceVerdict.SUPPORTED
            if document_is_consistent == proposition_asserts_consistency
            else EvidenceVerdict.REFUTED
        )

    # Direct numeric hypotheses often state the corrected proposition instead
    # of using words such as “错误/不一致”, e.g. “合计应为12而非19”.  The
    # calculator has already established the expected and observed values, so
    # judge the asserted total against those values rather than treating the
    # absence of a polarity keyword as an unknown proposition.
    if expected_value is None or observed_value is None:
        return EvidenceVerdict.INCONCLUSIVE

    compact = re.sub(r"\s+", "", hypothesis_text or "")
    number = r"(-?\d+(?:\.\d+)?)"
    positive_patterns = (
        rf"(?:合计|总计|总和)(?:应当|应该|应)?(?:为|是|等于)?{number}",
        rf"(?:正确值|正确合计|正确总计|分项加总)(?:应当|应该|应)?(?:为|是|等于)?{number}",
        rf"(?:应当|应该|应)(?:为|是|等于){number}",
        rf"(?:不是|并非){number}(?:而是|应为){number}",
    )
    negative_patterns = (
        rf"(?:而非|而不是|并非|不是){number}",
    )

    asserted_values: list[float] = []
    rejected_values: list[float] = []
    for pattern in positive_patterns:
        for match in re.finditer(pattern, compact):
            groups = [value for value in match.groups() if value is not None]
            # “不是19而是12” has two captures; the final value is the asserted
            # total and the first one is explicitly rejected.
            if len(groups) > 1:
                rejected_values.append(float(groups[0]))
            asserted_values.append(float(groups[-1]))
    for pattern in negative_patterns:
        rejected_values.extend(
            float(match.group(1)) for match in re.finditer(pattern, compact)
        )

    close = lambda left, right: abs(left - right) <= 0.05  # noqa: E731
    expected_asserted = any(close(value, expected_value) for value in asserted_values)
    observed_asserted = any(close(value, observed_value) for value in asserted_values)
    expected_rejected = any(close(value, expected_value) for value in rejected_values)
    observed_rejected = any(close(value, observed_value) for value in rejected_values)

    if expected_asserted and not expected_rejected:
        return EvidenceVerdict.SUPPORTED
    if expected_rejected:
        return EvidenceVerdict.REFUTED
    if (
        calculation_status is InternalCalculationStatus.INCONSISTENT
        and observed_asserted
        and not observed_rejected
    ):
        return EvidenceVerdict.REFUTED
    if observed_rejected and calculation_status is InternalCalculationStatus.INCONSISTENT:
        return EvidenceVerdict.SUPPORTED
    return EvidenceVerdict.INCONCLUSIVE


# --------------------------------------------------------------------------- #
# verdict → 域状态映射（ADR-0008 对称：原文侧 ↔ 假说侧三态）
# --------------------------------------------------------------------------- #


_EDUCATION_SCOPE_MARKERS = (
    "课程", "教学", "培养方案", "人才培养", "专业标准", "课程标准",
    "能力要求", "岗位能力", "教学内容", "课程体系", "学时", "学分",
)
_RECOMMENDATION_BASIS_MARKERS = (
    "建议", "应当", "应纳入", "应设置", "应增加", "应强化", "应明确",
    "需要", "要求", "宜", "必须", "有必要", "人才需求", "岗位需求",
    "岗位能力", "能力缺口",
)
_COMMERCIAL_PROMOTION_MARKERS = (
    "培训", "招生", "就业薪资", "课程体系全解读", "报名",
)
_RELIABLE_EDUCATION_MARKERS = (
    "教育部", "专业标准", "课程标准", "行业标准", "职业标准",
    "岗位能力", "岗位需求", "人才需求", "能力要求", "能力缺口",
    "培养标准", "教学要求", "调研报告",
)
_FIRST_PARTY_REQUIREMENT_RE = re.compile(
    r"(?:(?:必须|需要|需由|应由|仅限|只能|须以|应以).{0,12}"
    r"(?:官方|主管部门|发证机构|学校官网|合作主体官网|一手来源)|"
    r"(?:官方网站|官方发布|主管部门文件|发证机构规定).{0,8}(?:为准|核验|证明|确认))"
)
_KNOWN_OFFICIAL_HOSTS = (
    "ruankao.org.cn",
)
_KNOWN_AUTHORITY_MARKERS = (
    "中国政府网",
    "教育部",
    "人力资源和社会保障部",
    "工业和信息化部",
    "全国计算机技术与软件专业技术资格考试办公室",
)


def _source_is_first_party_or_authoritative(
    source: Source,
    target_text: str,
) -> bool:
    if source.admission_status != "ACCEPTED":
        return False
    if source.kind in {RetrievalKind.KNOWLEDGE_BASE, RetrievalKind.STRUCTURED}:
        return True
    host = (urlparse(source.locator or "").hostname or "").casefold()
    if host.endswith((".gov.cn", ".edu.cn", ".gov", ".edu")):
        return True
    if any(host == value or host.endswith(f".{value}") for value in _KNOWN_OFFICIAL_HOSTS):
        return True
    source_text = " ".join(
        value
        for value in (
            source.title or "",
            source.snippet,
            source.origin,
            source.locator or "",
        )
        if value
    )
    if any(marker in source_text for marker in _KNOWN_AUTHORITY_MARKERS):
        return True
    # A named organisation's own domain is admissible as a first-party source.
    # This deliberately requires an explicit lexical anchor in the target and
    # does not treat an arbitrary commercial publisher as authoritative.
    host_label = host.removeprefix("www.").split(".", 1)[0]
    return bool(len(host_label) >= 4 and host_label.casefold() in target_text.casefold())


def _enforce_hypothesis_evidence_requirement(
    decision: EvidenceDecision,
    sources: list[Source],
    evidence_requirement: str,
) -> EvidenceDecision:
    """Fail closed when a hypothesis explicitly requires first-party evidence."""

    requirement = evidence_requirement or ""
    if not _FIRST_PARTY_REQUIREMENT_RE.search(requirement):
        return decision
    accepted = {
        source.source_id: source
        for source in sources
        if _source_is_first_party_or_authoritative(source, decision.target_text)
    }
    supporting = [
        source_id for source_id in decision.supporting_citation_ids if source_id in accepted
    ]
    refuting = [
        source_id for source_id in decision.refuting_citation_ids if source_id in accepted
    ]
    removed = (
        set(decision.supporting_citation_ids)
        | set(decision.refuting_citation_ids)
    ) - set(supporting) - set(refuting)
    verdict_has_required_evidence = {
        EvidenceVerdict.SUPPORTED: bool(supporting),
        EvidenceVerdict.REFUTED: bool(refuting),
        EvidenceVerdict.CONFLICT: bool(supporting and refuting),
        EvidenceVerdict.INCONCLUSIVE: True,
    }[decision.effective_verdict]
    if verdict_has_required_evidence and not removed:
        return decision
    atomic_results = [
        row.model_copy(
            update={
                "citation_ids": [
                    source_id
                    for source_id in row.citation_ids
                    if source_id not in removed
                ]
            }
        )
        for row in decision.atomic_claim_results
    ]
    supplementary = list(
        dict.fromkeys([*decision.supplementary_citation_ids, *sorted(removed)])
    )
    warnings = list(
        dict.fromkeys([*decision.warnings, "EVIDENCE_REQUIREMENT_AUTHORITY_NOT_MET"])
    )
    if not verdict_has_required_evidence:
        reason = (
            "当前引用未满足该假说预先声明的官方、主管部门或一手来源要求，"
            "仅作为背景材料保留，不能形成确定性裁决。"
        )
        return decision.model_copy(
            update={
                "verdict": EvidenceVerdict.INCONCLUSIVE,
                "effective_verdict": EvidenceVerdict.INCONCLUSIVE,
                "supporting_citation_ids": supporting,
                "refuting_citation_ids": refuting,
                "supplementary_citation_ids": supplementary,
                "atomic_claim_results": atomic_results,
                "evidence_gap": True,
                "evidence_gap_reasons": list(
                    dict.fromkeys(
                        [
                            *decision.evidence_gap_reasons,
                            "AUTHORITATIVE_SOURCE_REQUIRED",
                        ]
                    )
                ),
                "evidence_role": EvidenceRole.CONTEXT_ONLY,
                "rationale_sufficient": False,
                "reason": reason,
                "warnings": warnings,
            }
        )
    return decision.model_copy(
        update={
            "supporting_citation_ids": supporting,
            "refuting_citation_ids": refuting,
            "supplementary_citation_ids": supplementary,
            "atomic_claim_results": atomic_results,
            "warnings": warnings,
        }
    )


def _recommendation_rationale_sources_sufficient(
    decision: EvidenceDecision,
    sources: list[Source],
) -> bool:
    """Fail closed when a recommendation is supported only by topical material."""

    if decision.judgment_mode is not EvidenceJudgmentMode.RECOMMENDATION_RATIONALE:
        return True
    supporting = set(decision.supporting_citation_ids)
    if not supporting:
        return False
    target = decision.target_text or ""
    educational_target = any(marker in target for marker in _EDUCATION_SCOPE_MARKERS)
    for source in sources:
        if source.source_id not in supporting or source.admission_status != "ACCEPTED":
            continue
        text = " ".join(
            value
            for value in (source.title or "", source.snippet, source.origin, source.locator or "")
            if value
        )
        if educational_target:
            if not any(marker in text for marker in _EDUCATION_SCOPE_MARKERS):
                continue
            if not any(marker in text for marker in _RECOMMENDATION_BASIS_MARKERS):
                continue
        if not any(marker in text for marker in _RELIABLE_EDUCATION_MARKERS):
            continue
        if (
            source.kind.value == "network"
            and any(marker in text for marker in _COMMERCIAL_PROMOTION_MARKERS)
        ):
            continue
        return True
    return False


def _enforce_recommendation_source_scope(
    decision: EvidenceDecision,
    sources: list[Source],
) -> EvidenceDecision:
    """Downgrade topical-only recommendation evidence for every API path."""

    if (
        decision.judgment_mode is EvidenceJudgmentMode.RECOMMENDATION_RATIONALE
        and decision.rationale_sufficient
        and not _recommendation_rationale_sources_sufficient(decision, sources)
    ):
        return decision.model_copy(
            update={
                "rationale_sufficient": False,
                "evidence_role": EvidenceRole.CONTEXT_ONLY,
                "warnings": list(
                    dict.fromkeys(
                        [*decision.warnings, "RECOMMENDATION_SOURCE_ONLY_TOPICAL"]
                    )
                ),
                "reason": (
                    "候选来源仅提供主题背景，未直接说明课程、教学、人才培养、"
                    "专业标准、岗位能力或能力缺口，不能支撑自动课程修订。"
                ),
            }
        )
    return decision


_ARG_VERDICT_TO_STATUS: dict[JudgmentArgumentVerdict, ArgumentStatus] = {
    JudgmentArgumentVerdict.CREDIBLE: ArgumentStatus.CREDIBLE,
    JudgmentArgumentVerdict.DOUBTFUL: ArgumentStatus.DOUBTFUL,
    JudgmentArgumentVerdict.ERROR: ArgumentStatus.ERROR,
}
"""per-argument 裁决 → 节点 ``status``（原文侧三态）。"""


_HYP_VERDICT_TO_STATUS: dict[JudgmentHypothesisVerdict, HypothesisStatus] = {
    JudgmentHypothesisVerdict.SUPPORTED: HypothesisStatus.SUPPORTED,
    JudgmentHypothesisVerdict.DOUBTFUL: HypothesisStatus.DOUBTFUL,
    JudgmentHypothesisVerdict.REFUTED: HypothesisStatus.REFUTED,
}
"""per-hypothesis 裁决 → 假说 ``status``（假说侧三态）。"""


# --------------------------------------------------------------------------- #
# 主逻辑：纯函数 seam，可独立单测
# --------------------------------------------------------------------------- #

_EVIDENCE_TO_ARGUMENT_STATUS: dict[EvidenceVerdict, ArgumentStatus] = {
    EvidenceVerdict.SUPPORTED: ArgumentStatus.CREDIBLE,
    EvidenceVerdict.REFUTED: ArgumentStatus.ERROR,
    EvidenceVerdict.CONFLICT: ArgumentStatus.DOUBTFUL,
    EvidenceVerdict.INCONCLUSIVE: ArgumentStatus.UNVERIFIED,
}

_EVIDENCE_TO_HYPOTHESIS_STATUS: dict[EvidenceVerdict, HypothesisStatus] = {
    EvidenceVerdict.SUPPORTED: HypothesisStatus.SUPPORTED,
    EvidenceVerdict.REFUTED: HypothesisStatus.REFUTED,
    EvidenceVerdict.CONFLICT: HypothesisStatus.DOUBTFUL,
    # INCONCLUSIVE is a completed judgment, not an unprocessed proposal.
    EvidenceVerdict.INCONCLUSIVE: HypothesisStatus.DOUBTFUL,
}

# Contract-level threshold only. Semantic scope has already been decided by
# SearchAgent's claim-level Scope/Numeric/Slot guards and must not be judged a
# second time in HypoArgus.
_MIN_DEFINITIVE_CONFIDENCE = 0.3


def _fail_closed_verdict(
    decision: EvidenceDecision,
    available_citation_ids: set[str],
) -> EvidenceVerdict:
    """Definitive decisions require the corresponding accepted citations.

    evidence_gap only downgrades SUPPORTED (missing evidence might reveal
    contradiction). REFUTED with refuting citations stands even with gaps —
    SearchAgent's AND/OR logic may have produced a decisive refutation on
    one atomic claim regardless of incomplete evidence on other claims.
    CONFLICT with both supporting and refuting citations also stands.
    """
    if decision.verification_route is VerificationRoute.DOCUMENT_INTERNAL:
        return decision.effective_verdict
    if decision.confidence < _MIN_DEFINITIVE_CONFIDENCE:
        return EvidenceVerdict.INCONCLUSIVE
    source_verdict = decision.effective_verdict
    if (
        decision.raw_verdict is EvidenceVerdict.INCONCLUSIVE
        and decision.effective_verdict is EvidenceVerdict.INCONCLUSIVE
        and decision.verdict is not EvidenceVerdict.INCONCLUSIVE
    ):
        # Backward-compatible construction path used by older callers/tests
        # that only populated ``verdict``. SearchAgent mapping populates all
        # three fields and therefore always consumes ``effective_verdict``.
        source_verdict = decision.verdict
    supporting = set(decision.supporting_citation_ids) & available_citation_ids
    refuting = set(decision.refuting_citation_ids) & available_citation_ids
    recommendation_ready = (
        decision.judgment_mode
        is EvidenceJudgmentMode.RECOMMENDATION_RATIONALE
        and decision.evidence_role is EvidenceRole.RATIONALE_SUPPORT
        and decision.rationale_sufficient
        and bool(supporting)
        and not refuting
        and source_verdict
        not in {EvidenceVerdict.REFUTED, EvidenceVerdict.CONFLICT}
        and decision.scope_verified is not False
    )
    if recommendation_ready:
        # Recommendation tasks establish the rationale for an action.  A real,
        # admitted rationale citation is sufficient even when the upstream
        # atomic AND adapter left the legacy verdict INCONCLUSIVE.
        return EvidenceVerdict.SUPPORTED
    if source_verdict is EvidenceVerdict.SUPPORTED and decision.evidence_gap:
        return EvidenceVerdict.INCONCLUSIVE
    if source_verdict is EvidenceVerdict.SUPPORTED and decision.scope_verified is False:
        return EvidenceVerdict.INCONCLUSIVE
    if (
        source_verdict is EvidenceVerdict.SUPPORTED
        and decision.judgment_mode is EvidenceJudgmentMode.FACT_VERIFICATION
        and decision.evidence_role is not EvidenceRole.DIRECT_SUPPORT
    ):
        return EvidenceVerdict.INCONCLUSIVE
    if (
        source_verdict is EvidenceVerdict.SUPPORTED
        and decision.judgment_mode
        is EvidenceJudgmentMode.RECOMMENDATION_RATIONALE
        and (
            decision.evidence_role is not EvidenceRole.RATIONALE_SUPPORT
            or not decision.rationale_sufficient
        )
    ):
        return EvidenceVerdict.INCONCLUSIVE
    if source_verdict is EvidenceVerdict.REFUTED and refuting:
        return EvidenceVerdict.REFUTED
    if source_verdict is EvidenceVerdict.CONFLICT and supporting and refuting:
        return EvidenceVerdict.CONFLICT
    if source_verdict is EvidenceVerdict.SUPPORTED and supporting:
        return EvidenceVerdict.SUPPORTED
    return EvidenceVerdict.INCONCLUSIVE


def apply_evidence_decisions(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    citations: dict[str, list[Source]],
    decisions: dict[str, EvidenceDecision],
    paragraph_list: list[ParagraphRecord],
    *,
    session_context: SessionContext | None = None,
) -> JudgmentOutcome:
    """Deterministically apply SearchAgent decisions, then Merge/Impact/Consistency.

    No LLM is called here. Missing, failed or citation-less decisions fail closed
    to ``UNVERIFIED``/``PENDING`` and therefore cannot activate Rewrite.
    """

    accepted_ids_by_item = {
        item_id: {
            source.source_id
            for source in sources
            if source.admission_status == "ACCEPTED"
        }
        for item_id, sources in citations.items()
    }
    argument_ids = {argument.argument_id for argument in argument_tree}
    hypothesis_ids = {
        hypothesis.hypothesis_id for rows in hypotheses.values() for hypothesis in rows
    }
    hypothesis_by_id = {
        hypothesis.hypothesis_id: hypothesis
        for rows in hypotheses.values()
        for hypothesis in rows
    }
    paragraph_by_argument = {
        argument_id: paragraph.paragraph_id
        for paragraph in paragraph_list
        for argument_id in paragraph.argument_tree_ids
    }
    paragraph_by_hypothesis = {
        hypothesis.hypothesis_id: (
            hypothesis.paragraph_id or paragraph_by_argument.get(argument_id, "")
        )
        for argument_id, rows in hypotheses.items()
        for hypothesis in rows
    }
    combined_decisions = dict(decisions)
    paragraph_by_id = {
        paragraph.paragraph_id: paragraph for paragraph in paragraph_list
    }
    for rows in hypotheses.values():
        for hypothesis in rows:
            if (
                hypothesis.verification_route
                is not VerificationRoute.DOCUMENT_INTERNAL
                or hypothesis.hypothesis_id in combined_decisions
            ):
                continue
            paragraph = paragraph_by_id.get(hypothesis.paragraph_id)
            claim_type = hypothesis.claim_type_hint
            verdict = EvidenceVerdict.INCONCLUSIVE
            confidence = 1.0
            reason = (
                "该假说由当前段落的语义锁、格式约束和规范强度保护进行文内判断，"
                "不使用外部检索结果。"
            )
            evidence_gap = False
            warnings = ["DOCUMENT_INTERNAL_SEMANTIC_LOCK"]
            if (
                claim_type is ClaimType.INTERNAL_ARITHMETIC
                and paragraph is not None
            ):
                calculation = calculate_internal_claim(
                    hypothesis.paragraph_id,
                    hypothesis.source_claim,
                    paragraph.original_content,
                )
                reason = calculation.reason
                warnings = [
                    "DOCUMENT_INTERNAL_CALCULATION",
                    calculation.status.value,
                ]
                verdict = _internal_arithmetic_verdict(
                    calculation.status,
                    hypothesis.text,
                    calculation.expected_value,
                    calculation.observed_value,
                )
                if verdict is EvidenceVerdict.INCONCLUSIVE:
                    confidence = 0.0
                    evidence_gap = (
                        calculation.status
                        is InternalCalculationStatus.UNCOMPUTABLE
                    )
                else:
                    polarity = _internal_arithmetic_claim_polarity(hypothesis.text)
                    proposition = (
                        "CONSISTENCY_ASSERTION"
                        if polarity > 0
                        else "MISMATCH_ASSERTION"
                        if polarity < 0
                        else "DIRECT_NUMERIC_ASSERTION"
                    )
                    reason = (
                        f"{calculation.reason}; calculator={calculation.status.value}; "
                        f"hypothesis_polarity={proposition}; verdict={verdict.value}"
                    )
            combined_decisions[hypothesis.hypothesis_id] = EvidenceDecision(
                item_id=hypothesis.hypothesis_id,
                claim_direction=ClaimDirection.REVERSE_REVISION_HYPOTHESIS,
                paragraph_id=hypothesis.paragraph_id,
                target_text=hypothesis.text,
                verdict=verdict,
                raw_verdict=verdict,
                effective_verdict=verdict,
                confidence=confidence,
                citation_ids=[],
                supporting_citation_ids=[],
                refuting_citation_ids=[],
                supplementary_citation_ids=[],
                reason=reason,
                evidence_gap=evidence_gap,
                evidence_gap_reasons=(
                    ["INTERNAL_CALCULATION_UNCOMPUTABLE"]
                    if evidence_gap
                    else ["INTERNAL_CALCULATION_POLARITY_UNKNOWN"]
                    if verdict is EvidenceVerdict.INCONCLUSIVE
                    else []
                ),
                missing_slots=[],
                warnings=warnings,
                judgment_mode=EvidenceJudgmentMode.DOCUMENT_INTERNAL,
                evidence_role=EvidenceRole.DIRECT_SUPPORT,
                verification_route=VerificationRoute.DOCUMENT_INTERNAL,
            )
    # Every generated external hypothesis must end with an explicit judgment.
    # A missing SearchAgent result is not silently dropped: it becomes an
    # auditable INCONCLUSIVE decision, so Judgment can apply only the predeclared
    # cautious action and Rewrite cannot treat absence as support.
    for rows in hypotheses.values():
        for hypothesis in rows:
            if hypothesis.verification_route is not VerificationRoute.EXTERNAL_SEARCH:
                continue
            if hypothesis.hypothesis_id in combined_decisions:
                continue
            combined_decisions[hypothesis.hypothesis_id] = EvidenceDecision(
                item_id=hypothesis.hypothesis_id,
                claim_direction=ClaimDirection.REVERSE_REVISION_HYPOTHESIS,
                paragraph_id=hypothesis.paragraph_id,
                target_text=hypothesis.text,
                verdict=EvidenceVerdict.INCONCLUSIVE,
                raw_verdict=EvidenceVerdict.INCONCLUSIVE,
                effective_verdict=EvidenceVerdict.INCONCLUSIVE,
                confidence=0.0,
                citation_ids=[],
                supporting_citation_ids=[],
                refuting_citation_ids=[],
                supplementary_citation_ids=[],
                reason="SearchAgent未返回该候选的完整裁决，按证据不足处理。",
                evidence_gap=True,
                evidence_gap_reasons=["MISSING_SEARCH_AGENT_DECISION"],
                missing_slots=["SEARCH_AGENT_DECISION"],
                warnings=["MISSING_SEARCH_AGENT_DECISION"],
                verification_route=VerificationRoute.EXTERNAL_SEARCH,
            )
    argument_credibility: dict[str, ArgumentStatus] = {}
    hypothesis_status_by_id: dict[str, tuple[HypothesisStatus, float]] = {}
    # Process each SearchAgent decision: contract fail-closed → state mapping.
    # Scope/Numeric/Slot semantics are owned by SearchAgent and are not repeated
    # here with brittle string matching.
    updated_decisions: dict[str, EvidenceDecision] = {}
    for item_id, decision in combined_decisions.items():
        hypothesis = hypothesis_by_id.get(item_id)
        if hypothesis is not None:
            decision = _enforce_hypothesis_evidence_requirement(
                decision,
                citations.get(item_id, []),
                hypothesis.evidence_requirement,
            )
        decision = reconcile_evidence_decision(
            decision, citations.get(item_id, [])
        )
        expected_direction = (
            ClaimDirection.REVERSE_REVISION_HYPOTHESIS
            if item_id in hypothesis_ids
            else ClaimDirection.FORWARD_ORIGINAL_CLAIM
        )
        if decision.claim_direction is not expected_direction:
            decision = decision.model_copy(
                update={"claim_direction": expected_direction}
            )
        if not decision.paragraph_id:
            owner = paragraph_by_argument.get(item_id) or paragraph_by_hypothesis.get(item_id)
            if owner:
                decision = decision.model_copy(update={"paragraph_id": owner})
        decision = _enforce_recommendation_source_scope(
            decision, citations.get(item_id, [])
        )
        verdict = _fail_closed_verdict(
            decision, accepted_ids_by_item.get(item_id, set())
        )
        downgrade_reasons = list(decision.evidence_gap_reasons)
        decision_reason = decision.reason
        if (
            verdict is EvidenceVerdict.SUPPORTED
            and decision.effective_verdict is EvidenceVerdict.INCONCLUSIVE
            and decision.judgment_mode
            is EvidenceJudgmentMode.RECOMMENDATION_RATIONALE
            and decision.rationale_sufficient
        ):
            decision_reason = (
                "已准入引用能够支撑该建议的前提、必要性或改进价值。"
            )
        if verdict is EvidenceVerdict.INCONCLUSIVE and decision.verdict is not verdict:
            if decision.confidence < _MIN_DEFINITIVE_CONFIDENCE:
                downgrade_reasons.append("LOW_CONFIDENCE")
            elif decision.evidence_gap:
                downgrade_reasons.append("EVIDENCE_GAP")
            elif decision.scope_verified is False:
                downgrade_reasons.append("SCOPE_NOT_VERIFIED")
            elif (
                decision.judgment_mode
                is EvidenceJudgmentMode.RECOMMENDATION_RATIONALE
                and (
                    decision.evidence_role is not EvidenceRole.RATIONALE_SUPPORT
                    or not decision.rationale_sufficient
                )
            ):
                downgrade_reasons.append("RATIONALE_INSUFFICIENT")
            elif (
                decision.judgment_mode is EvidenceJudgmentMode.FACT_VERIFICATION
                and decision.evidence_role is not EvidenceRole.DIRECT_SUPPORT
            ):
                downgrade_reasons.append("DIRECT_SUPPORT_REQUIRED")
            else:
                downgrade_reasons.append("MISSING_ACCEPTED_CITATION")
        decision = decision.model_copy(
            update={
                "raw_verdict": decision.raw_verdict
                if decision.raw_verdict is not EvidenceVerdict.INCONCLUSIVE
                else decision.verdict,
                "effective_verdict": verdict,
                "verdict": verdict,
                "reason": decision_reason,
                "evidence_gap_reasons": list(dict.fromkeys(downgrade_reasons)),
            }
        )
        updated_decisions[item_id] = decision
        if item_id in argument_ids:
            argument_credibility[item_id] = _EVIDENCE_TO_ARGUMENT_STATUS[verdict]
        elif item_id in hypothesis_ids:
            hypothesis_status_by_id[item_id] = (
                _EVIDENCE_TO_HYPOTHESIS_STATUS[verdict],
                decision.confidence,
            )

    updated_hypotheses: dict[str, list[Hypothesis]] = {}
    for argument_id, rows in hypotheses.items():
        updated_rows: list[Hypothesis] = []
        for hypothesis in rows:
            mapped = hypothesis_status_by_id.get(hypothesis.hypothesis_id)
            owner_paragraph = (
                hypothesis.paragraph_id
                or paragraph_by_argument.get(argument_id, "")
            )
            base_hypothesis = hypothesis.model_copy(
                update={
                    "argument_id": (
                        ""
                        if hypothesis.origin is HypothesisOrigin.PARAGRAPH
                        else hypothesis.argument_id or argument_id
                    ),
                    "paragraph_id": owner_paragraph,
                }
            )
            if mapped is None:
                updated_rows.append(base_hypothesis)
                continue
            status, confidence = mapped
            updated_rows.append(
                base_hypothesis.model_copy(
                    update={"status": status, "confidence": confidence}
                )
            )
        updated_hypotheses[argument_id] = updated_rows

    merged = merge_with_partials(argument_tree, argument_credibility, updated_hypotheses, merge)
    impacted = impact(merged)
    final = consistency(impacted, paragraph_list)
    # Lazy import keeps ``agents.rewrite_loop`` and ``agents.judgment`` usable
    # from either import order; eligibility itself imports the claim classifier.
    from agents.rewrite_loop.eligibility import compute_rewrite_eligibilities

    rewrite_eligibilities, rewrite_summary = compute_rewrite_eligibilities(
        final,
        citations,
        updated_decisions,
        paragraph_list,
        all_hypotheses=updated_hypotheses,
        program_context=(
            session_context.program_context if session_context is not None else None
        ),
    )
    return JudgmentOutcome(
        argument_tree=final,
        hypotheses=updated_hypotheses,
        evidence_decisions=updated_decisions,
        rewrite_eligibilities=rewrite_eligibilities,
        rewrite_eligibility_summary=rewrite_summary,
    )


def apply_single_evidence_decision(
    decision: EvidenceDecision,
    citations: list[Source],
) -> EvidenceDecision:
    """Apply the same fail-closed EvidenceDecision policy to one paragraph item.

    Single-paragraph requests do not create hypotheses or an argument tree, but
    their SearchAgent result must still pass exactly the same confidence,
    scope, evidence-gap and accepted-citation checks before rewrite.
    """

    decision = reconcile_evidence_decision(decision, citations)
    decision = _enforce_recommendation_source_scope(decision, citations)
    accepted_ids = {
        source.source_id
        for source in citations
        if source.admission_status == "ACCEPTED"
    }
    verdict = _fail_closed_verdict(decision, accepted_ids)
    reasons = list(decision.evidence_gap_reasons)
    if verdict is EvidenceVerdict.INCONCLUSIVE and decision.verdict is not verdict:
        if decision.confidence < _MIN_DEFINITIVE_CONFIDENCE:
            reasons.append("LOW_CONFIDENCE")
        elif decision.evidence_gap:
            reasons.append("EVIDENCE_GAP")
        elif decision.scope_verified is False:
            reasons.append("SCOPE_NOT_VERIFIED")
        elif (
            decision.judgment_mode
            is EvidenceJudgmentMode.RECOMMENDATION_RATIONALE
            and (
                decision.evidence_role is not EvidenceRole.RATIONALE_SUPPORT
                or not decision.rationale_sufficient
            )
        ):
            reasons.append("RATIONALE_INSUFFICIENT")
        elif (
            decision.judgment_mode is EvidenceJudgmentMode.FACT_VERIFICATION
            and decision.evidence_role is not EvidenceRole.DIRECT_SUPPORT
        ):
            reasons.append("DIRECT_SUPPORT_REQUIRED")
        else:
            reasons.append("MISSING_ACCEPTED_CITATION")
    return decision.model_copy(
        update={
            "raw_verdict": (
                decision.raw_verdict
                if decision.raw_verdict is not EvidenceVerdict.INCONCLUSIVE
                else decision.verdict
            ),
            "effective_verdict": verdict,
            "verdict": verdict,
            "evidence_gap_reasons": list(dict.fromkeys(reasons)),
        }
    )


def _apply_hypothesis_verdicts(
    hypotheses: dict[str, list[Hypothesis]],
    verdicts: list[HypothesisVerdictEntry],
) -> dict[str, list[Hypothesis]]:
    """把 per-hypothesis 终态裁决写回各假说 ``status``（pending→终态）。

    未裁决假说保持 ``pending``（保守、不激活）。返回新 dict（不修改输入）：每个假说
    经 ``model_copy`` 深拷，避免与 hypothesis_propose 写入的 partial 共享可变对象。
    """

    verdict_by_id = {
        entry.hypothesis_id: _HYP_VERDICT_TO_STATUS[entry.verdict] for entry in verdicts
    }
    out: dict[str, list[Hypothesis]] = {}
    for arg_id, hyps in hypotheses.items():
        updated: list[Hypothesis] = []
        for hyp in hyps:
            new_status = verdict_by_id.get(hyp.hypothesis_id)
            if new_status is not None:
                updated.append(hyp.model_copy(update={"status": new_status}))
            else:
                updated.append(hyp.model_copy())
        out[arg_id] = updated
    return out


def judge_and_adjudicate(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    citations: dict[str, list[Source]],
    paragraph_list: list[ParagraphRecord],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: JudgmentLlmClient,
) -> JudgmentOutcome:
    """吃 citations 判终态、再按序调 merge/impact/consistency 纯函数、整树写回。

    - ``llm.judge(...)`` 取 per-argument / per-hypothesis 终态（T-02：按段聚合节点 + 段原文一次，
      输入压缩铁律见模块 docstring）。
    - 构造局部 ``argument_credibility``（verdict→:class:`ArgumentStatus`）+
      ``updated_hypotheses``（pending→终态写回假说）。
    - ``merge_with_partials`` 字段级合流两 partial + 矩阵裁决；``impact`` 影响传导；
      ``consistency`` 一致性批注（T-02：按 ``argument_tree_ids`` 分组、``original_content`` 去重）——
      三者均为**不动**的既有纯函数，本函数仅按序串联。
    - 返回 :class:`JudgmentOutcome`：裁决后的整树（写回 ``argument_tree`` channel）+
      终态化假说（写回 ``hypotheses`` channel，供 HITL-2 与矩阵回看）。

    异常不在此处兜底：由 ``_judgment_node`` 的 :func:`agents.assembly._guarded` 统一降级
    （覆盖范围内未判决节点就地置 ``error``、贴 ``orchestrator_error:judgment``、向前推进）。
    """

    result: JudgmentResult = llm.judge(
        argument_tree, hypotheses, citations, paragraph_list, session_context, query_time_range
    )
    argument_credibility: dict[str, ArgumentStatus] = {
        entry.argument_id: _ARG_VERDICT_TO_STATUS[entry.verdict]
        for entry in result.argument_verdicts
    }
    updated_hypotheses = _apply_hypothesis_verdicts(hypotheses, result.hypothesis_verdicts)
    merged = merge_with_partials(argument_tree, argument_credibility, updated_hypotheses, merge)
    impacted = impact(merged)
    final = consistency(impacted, paragraph_list)
    return JudgmentOutcome(argument_tree=final, hypotheses=updated_hypotheses)
