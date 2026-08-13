"""Deterministic AI Search evidence verification for the Step 2/3 boundary."""

from __future__ import annotations

import hashlib
import re

from agents.retrieval.source_quality import source_claim_admission
from domain import (
    AISearchEvidenceBundle,
    EvidenceClaim,
    EvidenceClaimAdmission,
    EvidenceDerivedFrom,
    Hypothesis,
    VerifiedEvidencePacket,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])|\n+")
_FACT_RELATIONS = (
    "是", "为", "由", "包括", "达到", "要求", "规定", "应", "须", "不得",
    "可以", "负责", "开展", "建立", "支持", "适用", "发布", "实施", "合作",
)
_NAMED_PLACE_RE = re.compile(
    r"(?:^|[《（(、，,；;。\s])"
    r"([一-鿿]{2,8}(?:省|市|自治区|自治州|县|区))"
)
_EDUCATION_SCOPE_RE = re.compile(
    r"(?:普通|职业)?本科|(?:高等|中等)?职业教育|高职|中职|专科|研究生|中小学|幼儿园"
)
_EVIDENCE_BOUNDARY_RE = re.compile(
    r"(?:"
    r"无法(?:直接)?(?:回应|确认|支持|证明|核实|判断|确定)|"
    r"未(?:找到|发现|涉及|提及|能确认|能证明)|"
    r"证据(?:不足|不充分)|"
    r"缺乏.{0,24}(?:依据|证据|信息|背景)|"
    r"难以.{0,24}(?:明确|确认|判断|确定)|"
    r"不清楚.{0,24}(?:文件|来源|场景|依据)|"
    r"cannot directly (?:support|confirm|verify|determine)|"
    r"insufficient evidence"
    r")",
    re.I,
)
_META_ANSWER_RE = re.compile(
    r"(?:请|需要|可以|能否).{0,20}(?:明确|说明|提供|补充).{0,48}(?:问题|需求|信息|背景)|"
    r"(?:以便|这样我(?:才)?能|为了).{0,32}(?:解答|回答|帮助)|"
    r"(?:你|您)(?:想|希望)(?:让我)?(?:分类|介绍|比较|说明)|"
    r"(?:please|could you).{0,30}(?:clarify|specify|provide more)",
    re.I,
)
_DOCUMENT_EXISTENCE_ONLY_RE = re.compile(
    r"^[^。；]{0,48}(?:印发|发布|公布|出台)《[^》]{2,120}》"
    r"(?:的通知|的公告|文件)?[。；]?$"
)
_DOCUMENT_PURPOSE_ONLY_RE = re.compile(
    r"(?:制定了?《[^》]+》|制定本方案)(?:[。；]|$)"
)
_SCORING_RUBRIC_METRIC_RE = re.compile(
    r"^[^，。；]{1,24}\s+\d+(?:\.\d+)?\s*分\s+"
)


def _normalized(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", value.casefold())


def _atoms(value: str) -> set[str]:
    result = {
        token.casefold()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", value)
    }
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", value):
        result.update(run[index : index + 2] for index in range(len(run) - 1))
    return result


_NAMED_ORGANIZATION_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9·（）()_-]{2,48}?"
    r"(?:股份有限公司|有限责任公司|有限公司|集团公司|大学|学院|学校|研究院)"
)


def _claim_scope_metadata(value: str) -> dict[str, str]:
    """Extract explicit scope/attribution text without deciding applicability.

    These observations are passed to Unified Judgment.  They are deliberately
    generic (place and organisation suffixes), contain no school/region allow
    list, and never change an admission state.
    """

    regions = list(dict.fromkeys(_NAMED_PLACE_RE.findall(value or "")))
    organizations = list(dict.fromkeys(_NAMED_ORGANIZATION_RE.findall(value or "")))
    education_levels = list(dict.fromkeys(_EDUCATION_SCOPE_RE.findall(value or "")))
    return {
        "region": "；".join(regions),
        "entity_scope": "；".join(organizations),
        "education_level": "；".join(education_levels),
    }


def _sentences(
    value: str,
    *,
    limit: int | None = None,
    max_chars: int | None = None,
) -> list[str]:
    """Split evidence into Claims without an implicit funnel cap.

    Provider adapters already own any documented payload bounds.  Applying a
    second, unreported eight-sentence/500-character projection here silently
    removed later source Claims before Unified Judgment.  Optional limits are
    retained only for callers that can explicitly audit such a boundary.
    """

    rows = [
        row.strip(" \t\r\n-•")
        for row in _SENTENCE_SPLIT_RE.split(value or "")
        if row.strip(" \t\r\n-•")
    ]
    unique = list(
        dict.fromkeys(
            (row[:max_chars] if max_chars is not None else row)
            for row in rows
            if len(_normalized(row)) >= 8
        )
    )
    return unique[:limit] if limit is not None else unique


def _is_query_restatement(claim: str, bundle: AISearchEvidenceBundle) -> bool:
    normalized = _normalized(claim)
    if not normalized:
        return True
    anchors = [bundle.query, bundle.target_text]
    for anchor in anchors:
        anchor_normalized = _normalized(anchor)
        if len(anchor_normalized) >= 8 and (
            normalized == anchor_normalized
            or normalized in anchor_normalized
            or anchor_normalized in normalized
        ):
            return True
        left = _atoms(claim)
        right = _atoms(anchor)
        if left and right and len(left & right) / max(1, min(len(left), len(right))) >= 0.9:
            if not re.search(r"\d|%|规定|发布|实施|达到|不得|应当|必须", claim):
                return True
    return False


def _looks_factual(value: str) -> bool:
    return bool(
        re.search(r"\d|%|年|月|日|学分|学时|课时", value)
        or any(marker in value for marker in _FACT_RELATIONS)
    )


def _answer_source_support(
    answer_sentence: str,
    *,
    source_summary: str,
    source_title: str,
) -> tuple[bool, str]:
    """Reject shallow lexical matches without trying to re-judge semantics.

    This is an evidence-provenance check: an Answer sentence may inherit a
    source's Admission only when the selected source text materially overlaps
    the sentence and contains every explicit geographic scope named by it.
    It deliberately does not decide whether the document claim is true.
    """

    if _EVIDENCE_BOUNDARY_RE.search(answer_sentence):
        return False, "ANSWER_EVIDENCE_BOUNDARY"
    answer_atoms = _atoms(answer_sentence)
    source_text = f"{source_title} {source_summary}".strip()
    source_atoms = _atoms(source_text)
    overlap = len(answer_atoms & source_atoms)
    if overlap < 3 or overlap / max(1, len(answer_atoms)) < 0.20:
        return False, "ANSWER_SOURCE_ALIGNMENT_WEAK"
    answer_scope = _claim_scope_metadata(answer_sentence)
    source_scope = _claim_scope_metadata(source_text)
    for key in ("region", "entity_scope", "education_level"):
        observed = {
            value
            for value in str(answer_scope.get(key) or "").split("；")
            if value
        }
        supported = {
            value
            for value in str(source_scope.get(key) or "").split("；")
            if value
        }
        if observed - supported:
            return False, "ANSWER_SCOPE_NOT_IN_SOURCE"
    if not source_text:
        return False, "ANSWER_SCOPE_NOT_IN_SOURCE"
    return True, ""


def _claim_id(task_id: str, source_id: str, text: str) -> str:
    digest = hashlib.sha256(f"{task_id}\0{source_id}\0{text}".encode()).hexdigest()[:20]
    return f"claim-{digest}"


def build_verified_evidence_packet(
    bundle: AISearchEvidenceBundle,
    task: Hypothesis,
) -> VerifiedEvidencePacket:
    """Verify Answer against source summaries and retain summary-only Claims."""

    claims: list[EvidenceClaim] = []
    source_claims: list[
        tuple[
            object,
            str,
            EvidenceClaimAdmission,
            str,
            list[str],
            dict[str, str],
        ]
    ] = []
    query_restatement_count = 0
    for source in bundle.sources:
        url = str(source.url or "").strip()
        base_admission, authority_type, authority_reason = source_claim_admission(
            source, claim_type=task.claim_type_hint
        )
        for sentence in _sentences(source.summary or source.snippet):
            reasons: list[str] = []
            admission = base_admission
            scope_metadata = _claim_scope_metadata(f"{sentence} {source.title}")
            if _is_query_restatement(sentence, bundle):
                admission = EvidenceClaimAdmission.REJECTED
                reasons.append("QUERY_RESTATEMENT")
                query_restatement_count += 1
            elif not url:
                admission = EvidenceClaimAdmission.REJECTED
                reasons.append("MISSING_SOURCE_URL")
            elif admission is not EvidenceClaimAdmission.WRITABLE:
                reasons.append(authority_reason)
            else:
                # These are observations, not Python verdicts.  Unified
                # Judgment sees the full claim, attribution and explicit scope
                # metadata and decides relevance, transferability, information
                # gain and document action exactly once.
                if not _looks_factual(sentence):
                    reasons.append("JUDGMENT_REVIEW:NO_EXPLICIT_FACT_RELATION")
                if _DOCUMENT_EXISTENCE_ONLY_RE.fullmatch(sentence.strip()):
                    reasons.append("JUDGMENT_REVIEW:DOCUMENT_EXISTENCE_ONLY")
                if _DOCUMENT_PURPOSE_ONLY_RE.search(sentence):
                    reasons.append("JUDGMENT_REVIEW:DOCUMENT_PURPOSE_STATEMENT")
                if _SCORING_RUBRIC_METRIC_RE.match(sentence):
                    reasons.append("JUDGMENT_REVIEW:SCORING_RUBRIC_CONTEXT")
                reasons.append("SOURCE_CANDIDATE_FOR_JUDGMENT")
            source_claims.append(
                (
                    source,
                    sentence,
                    admission,
                    authority_type,
                    list(dict.fromkeys(reasons)),
                    scope_metadata,
                )
            )

    answer_sentences = _sentences(bundle.answer or "")
    matched_answer_indices: set[int] = set()
    for answer_sentence in answer_sentences:
        if _META_ANSWER_RE.search(answer_sentence):
            claims.append(
                EvidenceClaim(
                    claim_id=_claim_id(task.hypothesis_id, "answer", answer_sentence),
                    origin_task_id=task.hypothesis_id,
                    claim_text=answer_sentence,
                    atomic_claim_text=answer_sentence,
                    derived_from=EvidenceDerivedFrom.ANSWER_ONLY,
                    admission=EvidenceClaimAdmission.REJECTED,
                    admission_reasons=["ANSWER_META_RESPONSE"],
                    rejection_reason="ANSWER_META_RESPONSE",
                )
            )
            continue
        if _EVIDENCE_BOUNDARY_RE.search(answer_sentence):
            claims.append(
                EvidenceClaim(
                    claim_id=_claim_id(task.hypothesis_id, "answer", answer_sentence),
                    origin_task_id=task.hypothesis_id,
                    claim_text=answer_sentence,
                    atomic_claim_text=answer_sentence,
                    derived_from=EvidenceDerivedFrom.ANSWER_ONLY,
                    admission=EvidenceClaimAdmission.REFERENCE_ONLY,
                    admission_reasons=["ANSWER_EVIDENCE_BOUNDARY"],
                    rejection_reason="ANSWER_EVIDENCE_BOUNDARY",
                )
            )
            continue
        if _is_query_restatement(answer_sentence, bundle):
            query_restatement_count += 1
            claims.append(
                EvidenceClaim(
                    claim_id=_claim_id(task.hypothesis_id, "answer", answer_sentence),
                    origin_task_id=task.hypothesis_id,
                    claim_text=answer_sentence,
                    atomic_claim_text=answer_sentence,
                    derived_from=EvidenceDerivedFrom.ANSWER_ONLY,
                    admission=EvidenceClaimAdmission.REJECTED,
                    rejection_reason="QUERY_RESTATEMENT",
                )
            )
            continue
        answer_atoms = _atoms(answer_sentence)
        ranked = sorted(
            enumerate(source_claims),
            key=lambda row: len(answer_atoms & _atoms(row[1][1])),
            reverse=True,
        )
        best = ranked[0] if ranked else None
        overlap = len(answer_atoms & _atoms(best[1][1])) if best else 0
        if best is None or overlap < 2:
            claims.append(
                EvidenceClaim(
                    claim_id=_claim_id(task.hypothesis_id, "answer", answer_sentence),
                    origin_task_id=task.hypothesis_id,
                    claim_text=answer_sentence,
                    atomic_claim_text=answer_sentence,
                    derived_from=EvidenceDerivedFrom.ANSWER_ONLY,
                    admission=EvidenceClaimAdmission.REFERENCE_ONLY,
                    rejection_reason="ANSWER_NOT_SUPPORTED_BY_SOURCE_SUMMARY",
                )
            )
            continue
        index, (
            source,
            summary,
            admission,
            authority,
            admission_reasons,
            scope_metadata,
        ) = best
        supported, support_reason = _answer_source_support(
            answer_sentence,
            source_summary=summary,
            source_title=source.title,
        )
        if not supported:
            claims.append(
                EvidenceClaim(
                    claim_id=_claim_id(task.hypothesis_id, source.source_id, answer_sentence),
                    origin_task_id=task.hypothesis_id,
                    source_id=source.source_id,
                    source_url=str(source.url or ""),
                    source_title=source.title,
                    source_summary=summary,
                    claim_text=answer_sentence,
                    atomic_claim_text=answer_sentence,
                    authority_type=authority,
                    education_level=scope_metadata["education_level"],
                    region=scope_metadata["region"],
                    entity_scope=scope_metadata["entity_scope"],
                    derived_from=EvidenceDerivedFrom.ANSWER_AND_SOURCE_SUMMARY,
                    admission=EvidenceClaimAdmission.REFERENCE_ONLY,
                    target_subject=(
                        task.contract.target_fact_atoms[0]
                        if task.contract and task.contract.target_fact_atoms
                        else ""
                    ),
                    admission_reasons=[support_reason],
                    rejection_reason=support_reason,
                )
            )
            continue
        matched_answer_indices.add(index)
        claims.append(
            EvidenceClaim(
                claim_id=_claim_id(task.hypothesis_id, source.source_id, answer_sentence),
                origin_task_id=task.hypothesis_id,
                source_id=source.source_id,
                source_url=str(source.url or ""),
                source_title=source.title,
                source_summary=summary,
                claim_text=answer_sentence,
                atomic_claim_text=answer_sentence,
                authority_type=authority,
                education_level=scope_metadata["education_level"],
                region=scope_metadata["region"],
                entity_scope=scope_metadata["entity_scope"],
                derived_from=EvidenceDerivedFrom.ANSWER_AND_SOURCE_SUMMARY,
                admission=admission,
                target_subject=(task.contract.target_fact_atoms[0] if task.contract and task.contract.target_fact_atoms else ""),
                admission_reasons=[
                    "ANSWER_SUPPORTED_BY_SOURCE_SUMMARY",
                    *admission_reasons,
                ],
                rejection_reason=(
                    admission_reasons[-1]
                    if admission is not EvidenceClaimAdmission.WRITABLE
                    and admission_reasons
                    else ""
                ),
            )
        )

    for index, (
        source,
        sentence,
        admission,
        authority,
        admission_reasons,
        scope_metadata,
    ) in enumerate(source_claims):
        if index in matched_answer_indices:
            continue
        reason = (
            admission_reasons[-1]
            if admission is not EvidenceClaimAdmission.WRITABLE
            and admission_reasons
            else ""
        )
        claims.append(
            EvidenceClaim(
                claim_id=_claim_id(task.hypothesis_id, source.source_id, sentence),
                origin_task_id=task.hypothesis_id,
                source_id=source.source_id,
                source_url=str(source.url or ""),
                source_title=source.title,
                source_summary=sentence,
                claim_text=sentence,
                atomic_claim_text=sentence,
                authority_type=authority,
                education_level=scope_metadata["education_level"],
                region=scope_metadata["region"],
                entity_scope=scope_metadata["entity_scope"],
                derived_from=EvidenceDerivedFrom.SOURCE_SUMMARY_ONLY,
                admission=admission,
                admission_reasons=(
                    admission_reasons
                    if admission_reasons
                    else ["SOURCE_CANDIDATE_FOR_JUDGMENT"]
                ),
                rejection_reason=reason,
            )
        )

    # Keep every admissible, source-grounded Claim (主张) available to
    # Judgment (裁决).  The previous ``[:24]`` projection silently removed
    # later sources before the model could evaluate them; this made PASS
    # (无需修改) indistinguishable from "evidence was never shown" and
    # directly reduced downstream Rewrite (重写) volume.
    deduped: dict[tuple[str, str], EvidenceClaim] = {}
    for claim in claims:
        deduped.setdefault((claim.source_id, _normalized(claim.claim_text)), claim)
    claim_rows = list(deduped.values())
    answer_status = (
        "VERIFIED"
        if any(claim.derived_from is EvidenceDerivedFrom.ANSWER_AND_SOURCE_SUMMARY for claim in claim_rows)
        else "RESTATEMENT_REJECTED"
        if query_restatement_count
        else "UNSUPPORTED"
        if answer_sentences
        else "ABSENT"
    )
    return VerifiedEvidencePacket(
        packet_id=f"packet-{task.hypothesis_id}",
        task_id=task.hypothesis_id,
        paragraph_id=bundle.paragraph_id,
        query=bundle.query,
        target_text=bundle.target_text,
        answer=str(bundle.answer or ""),
        answer_status=answer_status,
        claims=claim_rows,
        verification_notes=[
            f"query_restatement_rejected={query_restatement_count}",
            f"candidate_claim_count_before_dedup={len(claims)}",
            f"deduped_claim_count={len(claim_rows)}",
            f"source_count={len({claim.source_id for claim in claim_rows if claim.source_id})}",
        ],
    )


def packet_metrics(packets: list[VerifiedEvidencePacket]) -> dict[str, int]:
    claims = [claim for packet in packets for claim in packet.claims]
    return {
        "verified_evidence_packet_count": len(packets),
        "verified_claim_count": len(claims),
        "writable_claim_count": sum(c.admission is EvidenceClaimAdmission.WRITABLE for c in claims),
        "support_only_claim_count": sum(c.admission is EvidenceClaimAdmission.SUPPORT_ONLY for c in claims),
        "reference_only_claim_count": sum(c.admission is EvidenceClaimAdmission.REFERENCE_ONLY for c in claims),
        "rejected_claim_count": sum(c.admission is EvidenceClaimAdmission.REJECTED for c in claims),
        "source_summary_claim_count": sum(c.derived_from is EvidenceDerivedFrom.SOURCE_SUMMARY_ONLY for c in claims),
        "answer_supported_claim_count": sum(c.derived_from is EvidenceDerivedFrom.ANSWER_AND_SOURCE_SUMMARY for c in claims),
        "query_restatement_rejected_count": sum(c.rejection_reason == "QUERY_RESTATEMENT" for c in claims),
    }
