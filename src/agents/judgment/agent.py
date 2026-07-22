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
from agents.merge import merge, merge_with_partials
from agents.rewrite_loop.eligibility import compute_rewrite_eligibilities
from domain import (
    Argument,
    ArgumentStatus,
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    HypothesisStatus,
    ParagraphRecord,
    SessionContext,
    TimeRange,
)
from infra.retrieval import Source

__all__ = ["apply_evidence_decisions", "judge_and_adjudicate"]


# --------------------------------------------------------------------------- #
# verdict → 域状态映射（ADR-0008 对称：原文侧 ↔ 假说侧三态）
# --------------------------------------------------------------------------- #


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
    EvidenceVerdict.INCONCLUSIVE: HypothesisStatus.PENDING,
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
    if source_verdict is EvidenceVerdict.SUPPORTED and decision.evidence_gap:
        return EvidenceVerdict.INCONCLUSIVE
    if source_verdict is EvidenceVerdict.SUPPORTED and decision.scope_verified is False:
        return EvidenceVerdict.INCONCLUSIVE
    supporting = set(decision.supporting_citation_ids) & available_citation_ids
    refuting = set(decision.refuting_citation_ids) & available_citation_ids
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
    argument_credibility: dict[str, ArgumentStatus] = {}
    hypothesis_status_by_id: dict[str, tuple[HypothesisStatus, float]] = {}
    # Process each SearchAgent decision: contract fail-closed → state mapping.
    # Scope/Numeric/Slot semantics are owned by SearchAgent and are not repeated
    # here with brittle string matching.
    updated_decisions: dict[str, EvidenceDecision] = {}
    for item_id, decision in decisions.items():
        verdict = _fail_closed_verdict(decision, accepted_ids_by_item.get(item_id, set()))
        downgrade_reasons = list(decision.evidence_gap_reasons)
        if verdict is EvidenceVerdict.INCONCLUSIVE and decision.verdict is not verdict:
            if decision.confidence < _MIN_DEFINITIVE_CONFIDENCE:
                downgrade_reasons.append("LOW_CONFIDENCE")
            elif decision.evidence_gap:
                downgrade_reasons.append("EVIDENCE_GAP")
            elif decision.scope_verified is False:
                downgrade_reasons.append("SCOPE_NOT_VERIFIED")
            else:
                downgrade_reasons.append("MISSING_ACCEPTED_CITATION")
        decision = decision.model_copy(
            update={
                "raw_verdict": decision.raw_verdict
                if decision.raw_verdict is not EvidenceVerdict.INCONCLUSIVE
                else decision.verdict,
                "effective_verdict": verdict,
                "verdict": verdict,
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
            if mapped is None:
                updated_rows.append(hypothesis.model_copy())
                continue
            status, confidence = mapped
            updated_rows.append(
                hypothesis.model_copy(update={"status": status, "confidence": confidence})
            )
        updated_hypotheses[argument_id] = updated_rows

    merged = merge_with_partials(argument_tree, argument_credibility, updated_hypotheses, merge)
    impacted = impact(merged)
    final = consistency(impacted, paragraph_list)
    rewrite_eligibilities, rewrite_summary = compute_rewrite_eligibilities(
        final,
        citations,
        updated_decisions,
        paragraph_list,
        all_hypotheses=updated_hypotheses,
    )
    return JudgmentOutcome(
        argument_tree=final,
        hypotheses=updated_hypotheses,
        evidence_decisions=updated_decisions,
        rewrite_eligibilities=rewrite_eligibilities,
        rewrite_eligibility_summary=rewrite_summary,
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
