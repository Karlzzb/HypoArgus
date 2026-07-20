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
# decision_apply 安全兜底:Scope Guard for SUPPORTED / REFUTED / CONFLICT
# --------------------------------------------------------------------------- #

_DECISION_APPLY_ORG_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9\u00b7()]{2,12}"
    r"(?:大学|学院|学校|研究院|有限公司|股份公司|集团|行业协会|管理局|基金会|联合会|实验室|研究中心)"
)
_DECISION_APPLY_ORG_SUFFIX_RE = re.compile(
    r"(?:大学|学院|学校|研究院|有限公司|股份公司|集团|行业协会|管理局|基金会|联合会|实验室|研究中心)$"
)

# Minimum confidence for definitive verdicts.
_MIN_DEFINITIVE_CONFIDENCE = 0.3


def _extract_subjects_from_text(text: str) -> set[str]:
    """Extract org/subject names + short forms from text."""
    subjects: set[str] = set()
    for m in _DECISION_APPLY_ORG_RE.finditer(text):
        full = m.group()
        subjects.add(full)
        core = _DECISION_APPLY_ORG_SUFFIX_RE.sub("", full)
        core_no_paren = re.sub(r"\([^)]*\)", "", core)
        if len(core_no_paren) >= 2:
            subjects.add(core_no_paren[:4])
            subjects.add(core_no_paren[:6])
    return subjects


def _citations_mention_subjects(
    citation_ids: list[str],
    citation_by_id: dict[str, Source],
    subjects_lower: set[str],
) -> bool:
    """Check if any of the given citations mention at least one subject."""
    for cid in citation_ids:
        src = citation_by_id.get(cid)
        if src and src.snippet:
            snippet_lower = src.snippet.lower()
            if any(s in snippet_lower for s in subjects_lower):
                return True
    return False


def _scope_guard_verdict(
    decision: EvidenceDecision,
    item_id: str,
    citations: dict[str, list[Source]],
    claim_text: str,
    paragraph_text: str,
    doc_subjects: set[str],
) -> tuple[EvidenceVerdict, bool, list[str], str]:
    """Safety net for SUPPORTED / REFUTED / CONFLICT.

    Returns (effective_verdict, scope_verified, mismatch_fields, reason).

    Checks:
    - SUPPORTED: supporting citations must mention same subject as claim
    - REFUTED: refuting citations must mention same subject as claim
    - CONFLICT: BOTH supporting AND refuting must separately pass scope
    - Confidence below threshold → INCONCLUSIVE
    - Uses claim_text + paragraph_text + doc_subjects (document-level)
    """
    raw = decision.verdict

    # Only check definitive verdicts
    if raw not in (EvidenceVerdict.SUPPORTED, EvidenceVerdict.REFUTED, EvidenceVerdict.CONFLICT):
        return raw, None, [], ""

    # Confidence threshold
    if decision.confidence < _MIN_DEFINITIVE_CONFIDENCE:
        return EvidenceVerdict.INCONCLUSIVE, False, ["confidence"], (
            f"confidence {decision.confidence:.2f} below threshold {_MIN_DEFINITIVE_CONFIDENCE}"
        )

    # Extract subjects from claim + paragraph + document-level
    claim_subjects = _extract_subjects_from_text(claim_text or "")
    para_subjects = _extract_subjects_from_text(paragraph_text or "")
    all_subjects = claim_subjects | para_subjects | doc_subjects
    if not all_subjects:
        return raw, None, [], ""  # can't determine scope — trust SearchAgent

    subjects_lower = {s.lower() for s in all_subjects}
    item_citations = citations.get(item_id, [])
    citation_by_id = {s.source_id: s for s in item_citations}

    mismatch_fields: list[str] = []

    if raw is EvidenceVerdict.SUPPORTED:
        if not _citations_mention_subjects(
            decision.supporting_citation_ids, citation_by_id, subjects_lower
        ):
            return EvidenceVerdict.INCONCLUSIVE, False, ["organization"], (
                "supporting citation does not mention the claim's subject"
            )

    elif raw is EvidenceVerdict.REFUTED:
        if not _citations_mention_subjects(
            decision.refuting_citation_ids, citation_by_id, subjects_lower
        ):
            return EvidenceVerdict.INCONCLUSIVE, False, ["organization"], (
                "refuting citation does not mention the claim's subject"
            )

    elif raw is EvidenceVerdict.CONFLICT:
        # Check supporting AND refuting SEPARATELY — both must pass
        supporting_ok = _citations_mention_subjects(
            decision.supporting_citation_ids, citation_by_id, subjects_lower
        )
        refuting_ok = _citations_mention_subjects(
            decision.refuting_citation_ids, citation_by_id, subjects_lower
        )
        if not supporting_ok:
            mismatch_fields.append("supporting_organization")
        if not refuting_ok:
            mismatch_fields.append("refuting_organization")
        if mismatch_fields:
            return EvidenceVerdict.INCONCLUSIVE, False, mismatch_fields, (
                f"{' and '.join(mismatch_fields)} do not match claim's subject"
            )

    return raw, True, [], ""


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
    supporting = set(decision.supporting_citation_ids) & available_citation_ids
    refuting = set(decision.refuting_citation_ids) & available_citation_ids
    if decision.verdict is EvidenceVerdict.REFUTED and refuting:
        return EvidenceVerdict.REFUTED
    if decision.verdict is EvidenceVerdict.CONFLICT and supporting and refuting:
        return EvidenceVerdict.CONFLICT
    if decision.verdict is EvidenceVerdict.SUPPORTED and supporting and not decision.evidence_gap:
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
        item_id: {source.source_id for source in sources}
        for item_id, sources in citations.items()
    }
    argument_ids = {argument.argument_id for argument in argument_tree}
    hypothesis_ids = {
        hypothesis.hypothesis_id
        for rows in hypotheses.values()
        for hypothesis in rows
    }
    argument_credibility: dict[str, ArgumentStatus] = {}
    hypothesis_status_by_id: dict[str, tuple[HypothesisStatus, float]] = {}
    # Build claim text + paragraph text lookups for scope guard.
    argument_contents = {a.argument_id: a.content or "" for a in argument_tree}
    hypothesis_texts = {
        h.hypothesis_id: h.text
        for rows in hypotheses.values()
        for h in rows
    }
    # Map argument_id → paragraph original_content
    argument_to_para_text: dict[str, str] = {}
    for record in paragraph_list:
        for aid in record.argument_tree_ids:
            argument_to_para_text[aid] = record.original_content or ""
    # Map hypothesis_id → parent argument_id (for paragraph lookup)
    hypothesis_to_parent_arg: dict[str, str] = {}
    for arg_id, rows in hypotheses.items():
        for h in rows:
            hypothesis_to_parent_arg[h.hypothesis_id] = arg_id
    # Document-level subjects: extract from ALL paragraphs (school name may only be
    # in the first paragraph, but arguments in other paragraphs still belong to it).
    doc_subjects: set[str] = set()
    for record in paragraph_list:
        doc_subjects |= _extract_subjects_from_text(record.original_content or "")
    # Process each decision: fail-closed → scope guard → state mapping
    updated_decisions: dict[str, EvidenceDecision] = {}
    for item_id, decision in decisions.items():
        verdict = _fail_closed_verdict(
            decision, accepted_ids_by_item.get(item_id, set())
        )
        # Scope guard: check SUPPORTED / REFUTED / CONFLICT citations mention
        # the same subject as the claim. Uses claim text + paragraph text +
        # document-level subjects. Downgrades to INCONCLUSIVE on mismatch.
        if verdict in (EvidenceVerdict.SUPPORTED, EvidenceVerdict.REFUTED, EvidenceVerdict.CONFLICT):
            claim_text = argument_contents.get(item_id) or hypothesis_texts.get(item_id, "")
            if item_id in argument_ids:
                para_text = argument_to_para_text.get(item_id, "")
            else:
                # Hypothesis: look up parent argument's paragraph
                parent_arg = hypothesis_to_parent_arg.get(item_id, "")
                para_text = argument_to_para_text.get(parent_arg, "")
            effective, scope_ok, mismatch_fields, scope_reason = _scope_guard_verdict(
                decision, item_id, citations, claim_text, para_text, doc_subjects,
            )
            verdict = effective
            # Update decision with raw/effective/scope fields
            decision = decision.model_copy(update={
                "raw_verdict": decision.verdict,
                "effective_verdict": effective,
                "verdict": effective,
                "scope_verified": scope_ok,
                "scope_mismatch_fields": mismatch_fields,
                "scope_reason": scope_reason,
                "evidence_gap_reasons": (
                    ["SCOPE_MISMATCH"] if mismatch_fields
                    else (["LOW_CONFIDENCE"] if decision.confidence < _MIN_DEFINITIVE_CONFIDENCE
                          else (["MISSING_REQUIRED_SLOT"] if decision.evidence_gap else []))
                ),
            })
        else:
            decision = decision.model_copy(update={
                "raw_verdict": decision.verdict,
                "effective_verdict": verdict,
                "verdict": verdict,
            })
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
                hypothesis.model_copy(
                    update={"status": status, "confidence": confidence}
                )
            )
        updated_hypotheses[argument_id] = updated_rows

    merged = merge_with_partials(
        argument_tree, argument_credibility, updated_hypotheses, merge
    )
    impacted = impact(merged)
    final = consistency(impacted, paragraph_list)
    return JudgmentOutcome(
        argument_tree=final,
        hypotheses=updated_hypotheses,
        evidence_decisions=updated_decisions,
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
        entry.hypothesis_id: _HYP_VERDICT_TO_STATUS[entry.verdict]
        for entry in verdicts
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
    updated_hypotheses = _apply_hypothesis_verdicts(
        hypotheses, result.hypothesis_verdicts
    )
    merged = merge_with_partials(
        argument_tree, argument_credibility, updated_hypotheses, merge
    )
    impacted = impact(merged)
    final = consistency(impacted, paragraph_list)
    return JudgmentOutcome(argument_tree=final, hypotheses=updated_hypotheses)
