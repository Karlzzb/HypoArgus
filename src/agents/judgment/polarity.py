"""Deterministic evidence-polarity and scope reconciliation.

SearchAgent remains the primary semantic judge.  This module only repairs two
high-confidence contract violations that are unsafe to pass downstream:

* a citation is labelled REFUTE even though its text restates the target claim;
* an external policy/example is used as direct proof of a current-document
  achieved result.

Ambiguous cases fail closed to INCONCLUSIVE.  The reconciler never fabricates a
SUPPORTED decision from unrelated or citation-less material.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from urllib.parse import urlparse

from domain import (
    ClaimDirection,
    EvidenceAtomicClaimDecision,
    EvidenceDecision,
    EvidenceRole,
    EvidenceVerdict,
)
from infra.retrieval import RetrievalKind, Source

__all__ = ["reconcile_evidence_decision"]

_NUMBER_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(%|％|学时|学分|周|门|项|人)?")
_ORG_RE = re.compile(
    r"(?:教育部|国务院|工业和信息化部|国家发展和改革委员会|"
    r"[\u4e00-\u9fffA-Za-z0-9·（）()]{2,36}(?:大学|学院|学校|公司|集团|协会|委员会)|"
    r"华为|腾讯|阿里|AWS|Microsoft|Google)"
)
_NORMATIVE_RE = re.compile(
    r"(?:应当|应|要求|规定|不得|必须|原则上|不低于|不少于|不高于|不超过|至少|至多|标准|办法|通知)"
)
_ACTUAL_RE = re.compile(
    r"(?:达到|为|占|开出率|完成率|通过率|覆盖率|已|现有|当前|本专业|本校|我校|本院)"
)
_NEGATION_RE = re.compile(r"(?:未|没有|并非|不符合|未达到|低于|少于|不足|不满)")
_INTERNAL_ORIGIN_MARKERS = (
    "current_document",
    "original_document",
    "document_internal",
    "document_snapshot",
)
_METRIC_STOP = {
    "当前", "现有", "关于", "有效", "引用", "主张", "证据", "根据", "规定",
    "要求", "应当", "必须", "达到", "不低于", "不少于", "至少", "比例",
}


@dataclass(frozen=True)
class _ScalarConstraint:
    value: float
    unit: str
    operator: str


def _norm(text: str) -> str:
    value = unicodedata.normalize("NFKC", text or "").casefold()
    replacements = {
        "不少于": "不低于",
        "至少": "不低于",
        "不得低于": "不低于",
        "不超过": "不高于",
        "至多": "不高于",
        "百分之": "%",
        "％": "%",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    return re.sub(r"\s+", "", value)


def _keywords(text: str) -> set[str]:
    words = re.findall(r"[\u4e00-\u9fff]{2,8}|[A-Za-z]{2,24}", _norm(text))
    return {word for word in words if word not in _METRIC_STOP}


def _constraint(text: str) -> _ScalarConstraint | None:
    normalized = _norm(text)
    match = _NUMBER_RE.search(normalized)
    if match is None:
        return None
    value = float(match.group(1))
    unit = (match.group(2) or "").replace("％", "%")
    prefix = normalized[max(0, match.start() - 12): match.start()]
    suffix = normalized[match.end(): match.end() + 8]
    context = prefix + suffix
    if "不低于" in context or "以上" in context:
        operator = ">="
    elif "不高于" in context or "以下" in context:
        operator = "<="
    elif re.search(r"(?:低于|少于|不足)", context):
        operator = "<"
    elif re.search(r"(?:高于|超过)", context):
        operator = ">"
    else:
        operator = "="
    return _ScalarConstraint(value=value, unit=unit, operator=operator)


def _constraints_compatible(left: _ScalarConstraint | None, right: _ScalarConstraint | None) -> bool:
    if left is None or right is None:
        return True
    if left.unit and right.unit and left.unit != right.unit:
        return False
    if left.operator == right.operator and math.isclose(left.value, right.value, abs_tol=0.15):
        return True
    if left.operator == ">=" and right.operator in {"=", ">=", ">"}:
        return right.value >= left.value - 0.15
    if left.operator == "<=" and right.operator in {"=", "<=", "<"}:
        return right.value <= left.value + 0.15
    if left.operator == "=" and right.operator == "=":
        return math.isclose(left.value, right.value, abs_tol=0.15)
    return False


def _constraints_contradict(left: _ScalarConstraint | None, right: _ScalarConstraint | None) -> bool:
    if left is None or right is None:
        return False
    if left.unit and right.unit and left.unit != right.unit:
        return False
    if left.operator == ">=" and right.operator in {"<", "<="}:
        return right.value <= left.value + 0.15
    if left.operator == "<=" and right.operator in {">", ">="}:
        return right.value >= left.value - 0.15
    if left.operator == "=" and right.operator == "=":
        return not math.isclose(left.value, right.value, abs_tol=0.15)
    return False


def _source_text(source: Source) -> str:
    return " ".join(
        part for part in (source.title or "", source.snippet, source.origin, source.locator or "") if part
    )


def _same_metric(target: str, source_text: str) -> bool:
    target_words = _keywords(target)
    source_words = _keywords(source_text)
    if not target_words:
        return False
    overlap = target_words & source_words
    # Require a metric-like lexical anchor, not only generic verbs.
    return len(overlap) >= 2 or any(len(word) >= 4 and word in source_text for word in target_words)


def _strong_support(target: str, source: Source) -> bool:
    source_text = _source_text(source)
    target_norm = _norm(target)
    source_norm = _norm(source_text)
    if target_norm and target_norm in source_norm:
        return True
    if not _same_metric(target, source_text):
        return False
    if _NEGATION_RE.search(source_text) and not _NEGATION_RE.search(target):
        return False
    return _constraints_compatible(_constraint(target), _constraint(source_text))


def _strong_refute(target: str, source: Source) -> bool:
    source_text = _source_text(source)
    if not _same_metric(target, source_text):
        return False
    if _constraints_contradict(_constraint(target), _constraint(source_text)):
        return True
    target_negated = bool(_NEGATION_RE.search(target))
    source_negated = bool(_NEGATION_RE.search(source_text))
    return target_negated != source_negated and _constraint(target) == _constraint(source_text)


def _entities(text: str) -> set[str]:
    return {value.strip() for value in _ORG_RE.findall(text or "") if value.strip()}


def _is_authority_source(source: Source) -> bool:
    if source.kind in {RetrievalKind.KNOWLEDGE_BASE, RetrievalKind.STRUCTURED}:
        return True
    host = (urlparse(source.locator or "").hostname or "").lower()
    return host.endswith(".gov.cn") or "gov.cn" in host


def _is_local_actual_claim(decision: EvidenceDecision) -> bool:
    if decision.claim_direction is not ClaimDirection.FORWARD_ORIGINAL_CLAIM:
        return False
    target = decision.target_text
    if _NORMATIVE_RE.search(target):
        return False
    return bool(_ACTUAL_RE.search(target) or _NUMBER_RE.search(target))


def _source_can_prove_local_actual(decision: EvidenceDecision, source: Source) -> bool:
    if not _is_local_actual_claim(decision):
        return True
    source_text = _source_text(source)
    origin = (source.origin or "").casefold()
    if any(marker in origin for marker in _INTERNAL_ORIGIN_MARKERS):
        return True
    target_entities = _entities(decision.target_text)
    source_entities = _entities(source_text)
    # A policy/standard states a requirement, not that the current programme
    # actually met it. Retrieval kind alone is never proof of local scope:
    # public KB and structured services may still describe another subject.
    if _NORMATIVE_RE.search(source_text):
        return False
    # An external school/company case cannot prove an implicit current-document
    # fact. When the target names a subject, require that same subject in source.
    if not target_entities:
        return False
    return target_entities.issubset(source_entities)


def _repair_atomic_results(
    rows: list[EvidenceAtomicClaimDecision],
    moved_ids: set[str],
    verdict: EvidenceVerdict,
    reason: str,
) -> list[EvidenceAtomicClaimDecision]:
    repaired: list[EvidenceAtomicClaimDecision] = []
    for row in rows:
        if moved_ids.intersection(row.citation_ids):
            repaired.append(row.model_copy(update={"verdict": verdict, "reason": reason}))
        else:
            repaired.append(row)
    return repaired


def _remove_atomic_citations(
    rows: list[EvidenceAtomicClaimDecision],
    removed_ids: set[str],
) -> list[EvidenceAtomicClaimDecision]:
    if not removed_ids:
        return rows
    return [
        row.model_copy(
            update={
                "citation_ids": [
                    source_id
                    for source_id in row.citation_ids
                    if source_id not in removed_ids
                ]
            }
        )
        for row in rows
    ]


def reconcile_evidence_decision(
    decision: EvidenceDecision,
    sources: list[Source],
) -> EvidenceDecision:
    """Repair only high-confidence polarity/scope contract violations."""

    accepted = {
        source.source_id: source
        for source in sources
        if source.admission_status == "ACCEPTED"
    }
    supporting = [value for value in decision.supporting_citation_ids if value in accepted]
    refuting = [value for value in decision.refuting_citation_ids if value in accepted]
    supplementary = list(decision.supplementary_citation_ids)
    warnings = list(decision.warnings)

    # Scope fail-close: policy requirements and other institutions' achievements
    # cannot directly establish a current programme's achieved result.
    incompatible_support = [
        source_id
        for source_id in supporting
        if not _source_can_prove_local_actual(decision, accepted[source_id])
    ]
    if incompatible_support:
        compatible_support = [
            source_id for source_id in supporting if source_id not in incompatible_support
        ]
        supplementary = list(
            dict.fromkeys([*supplementary, *incompatible_support])
        )
        warnings.append("SCOPE_REPAIRED_LOCAL_ACTUAL_UNVERIFIED")
        reason = (
            "已排除只能说明外部政策要求或其他主体案例、不能证明当前文档主体实际结果的引用。"
        )
        repaired_atomic = _remove_atomic_citations(
            decision.atomic_claim_results, set(incompatible_support)
        )
        if not compatible_support:
            return decision.model_copy(
                update={
                    "verdict": EvidenceVerdict.INCONCLUSIVE,
                    "raw_verdict": decision.raw_verdict,
                    "effective_verdict": EvidenceVerdict.INCONCLUSIVE,
                    "supporting_citation_ids": [],
                    "refuting_citation_ids": refuting,
                    "supplementary_citation_ids": supplementary,
                    "atomic_claim_results": repaired_atomic,
                    "scope_verified": False,
                    "scope_mismatch_fields": list(
                        dict.fromkeys(
                            [*decision.scope_mismatch_fields, "主体范围", "事实类型"]
                        )
                    ),
                    "scope_reason": reason,
                    "evidence_role": EvidenceRole.CONTEXT_ONLY,
                    "rationale_sufficient": False,
                    "reason": reason,
                    "warnings": list(dict.fromkeys(warnings)),
                }
            )
        decision = decision.model_copy(
            update={
                "supporting_citation_ids": compatible_support,
                "supplementary_citation_ids": supplementary,
                "atomic_claim_results": repaired_atomic,
                "scope_verified": True,
                "scope_reason": reason,
                "warnings": list(dict.fromkeys(warnings)),
            }
        )
        supporting = compatible_support

    # Polarity inversion repair: only when every admitted refuting citation
    # positively entails the target and none contains a detectable contradiction.
    if decision.effective_verdict is EvidenceVerdict.REFUTED and refuting:
        refute_sources = [accepted[value] for value in refuting]
        supports = [_strong_support(decision.target_text, source) for source in refute_sources]
        contradicts = [_strong_refute(decision.target_text, source) for source in refute_sources]
        scope_compatible = all(
            _source_can_prove_local_actual(decision, source)
            for source in refute_sources
        )
        if all(supports) and not any(contradicts) and scope_compatible:
            repaired_supporting = list(dict.fromkeys([*supporting, *refuting]))
            warnings.append("POLARITY_REPAIRED_REFUTE_TO_SUPPORT")
            reason = "引用文本与目标主张同向，已将误标的反驳关系修复为支持关系。"
            return decision.model_copy(
                update={
                    "verdict": EvidenceVerdict.SUPPORTED,
                    "effective_verdict": EvidenceVerdict.SUPPORTED,
                    "supporting_citation_ids": repaired_supporting,
                    "refuting_citation_ids": [],
                    "citation_ids": list(dict.fromkeys([*decision.citation_ids, *repaired_supporting])),
                    "atomic_claim_results": _repair_atomic_results(
                        decision.atomic_claim_results,
                        set(refuting),
                        EvidenceVerdict.SUPPORTED,
                        reason,
                    ),
                    "scope_verified": True if decision.scope_verified is None else decision.scope_verified,
                    "scope_reason": reason,
                    "evidence_role": EvidenceRole.DIRECT_SUPPORT,
                    "evidence_gap": False,
                    "evidence_gap_reasons": [
                        value for value in decision.evidence_gap_reasons if value != "NO_EVIDENCE"
                    ],
                    "reason": reason,
                    "warnings": list(dict.fromkeys(warnings)),
                }
            )

    return decision
