"""Deterministic AI Search evidence verification for the Step 2/3 boundary."""

from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher
from urllib.parse import urlsplit

from agents.retrieval.source_quality import source_claim_admission
from domain import (
    AISearchEvidenceBundle,
    EvidenceClaim,
    EvidenceClaimAdmission,
    EvidenceDerivedFrom,
    Hypothesis,
    HypothesisAuthorityPolicy,
    VerifiedEvidencePacket,
)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])|\n+")
_FACT_RELATIONS = (
    "是", "为", "由", "包括", "达到", "要求", "规定", "应", "须", "不得",
    "可以", "负责", "开展", "建立", "支持", "适用", "发布", "实施", "合作",
)
_NAMED_SCOPE_MARKERS = (
    "本科", "专科", "高职", "中职", "中等职业", "中小学", "幼儿园",
    "职业本科", "普通本科", "研究生",
    "北京", "上海", "天津", "重庆", "辽宁", "河北", "河南", "山东", "山西",
    "江苏", "浙江", "安徽", "福建", "江西", "湖北", "湖南", "广东", "广西",
    "四川", "贵州", "云南", "陕西", "甘肃", "青海", "宁夏", "新疆", "西藏",
)
_NAMED_PLACE_RE = re.compile(
    r"(?:^|[《（(、，,；;。\s])"
    r"([一-鿿]{2,8}(?:省|市|自治区|自治州|县|区))"
)
_MEASURE_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:%|学分|学时|课时|小时|周|个月|月|年|人|次|项|门)"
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


_GENERIC_TARGET_ATOMS = set().union(
    *(
        _atoms(value)
        for value in (
            "现行权威资料原文主张相关要求事实",
            "专业技术发展工作能力建设服务人员",
            "规定方面实施管理应用国家企业行业",
            "当前提供上下文内容核验检索来源",
        )
    )
)


def _distinct_atoms(value: str) -> set[str]:
    return _atoms(value) - _GENERIC_TARGET_ATOMS


_ROLE_ENTITY_RE = re.compile(
    r"(?:[\u4e00-\u9fff]{2,10}(?:带头人|负责人)|"
    r"(?:兼职|专任|专职|双师型)教师)"
)
_NAMED_ORGANIZATION_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9·（）()_-]{2,48}?"
    r"(?:股份有限公司|有限责任公司|有限公司|集团公司|大学|学院|学校|研究院)"
)
_INSTITUTIONAL_ACHIEVEMENT_RE = re.compile(
    r"(?:市级|省级|国家级|校级|精品|示范|获奖|立项|建成|建设成果|"
    r"开课率|覆盖率|通过率|就业率|升学率|满意度)"
)


def _role_entity_aligned(claim: str, target: str) -> bool:
    """Keep requirements for one named role from leaking onto another role."""

    anchors = set(_ROLE_ENTITY_RE.findall(target or ""))
    return not anchors or any(anchor in (claim or "") for anchor in anchors)


def _named_organization_aligned(claim: str, target: str) -> bool:
    """Require evidence about a named organization to name that organization."""

    anchors = set(_NAMED_ORGANIZATION_RE.findall(target or ""))
    return not anchors or any(anchor in (claim or "") for anchor in anchors)


def _nontransferable_institution_metric(claim: str, source_title: str) -> bool:
    """Keep another institution's exact achievements out of current prose.

    Cross-institution material can still contribute transferable methods. An
    exact count/rate/grade published by a named school, however, describes that
    institution's own achievement and cannot become a fact about the uploaded
    program. This blocks another school's “7门市级精品资源课程” while retaining
    its generic course-management methods as bounded reference material.
    """

    return bool(
        _NAMED_ORGANIZATION_RE.search(source_title or "")
        and _MEASURE_RE.search(claim or "")
        and _INSTITUTIONAL_ACHIEVEMENT_RE.search(claim or "")
    )


def _cross_institution_case(claim: str, target: str) -> bool:
    """Treat another named institution's case as reference, not current fact."""

    claim_organizations = set(_NAMED_ORGANIZATION_RE.findall(claim or ""))
    if not claim_organizations:
        return False
    target_organizations = set(_NAMED_ORGANIZATION_RE.findall(target or ""))
    return not any(
        claim_org in target_org or target_org in claim_org
        for claim_org in claim_organizations
        for target_org in target_organizations
    )


def _sentences(value: str, *, limit: int = 8) -> list[str]:
    rows = [
        row.strip(" \t\r\n-•")
        for row in _SENTENCE_SPLIT_RE.split(value or "")
        if row.strip(" \t\r\n-•")
    ]
    return list(dict.fromkeys(row[:500] for row in rows if len(_normalized(row)) >= 8))[:limit]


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


def _target_relevant(claim: str, task: Hypothesis, bundle: AISearchEvidenceBundle) -> bool:
    contract = task.contract
    # Relevance belongs to the atomized fact being verified, not to any generic
    # word found somewhere in a long source paragraph.  The old union included
    # the whole paragraph and accepted unrelated government material through a
    # single token such as “规范”, “发展” or “要求”.
    target_parts: list[str] = []
    if contract is not None and contract.target_fact_atoms:
        target_parts.extend(contract.target_fact_atoms)
        target_parts.extend(contract.query_terms.core_terms)
    else:
        target_parts.extend(
            [task.source_claim, bundle.target_text, task.verification_query]
        )
    target = " ".join(value for value in target_parts if value)
    if not _role_entity_aligned(claim, target) or not _named_organization_aligned(
        claim, target
    ):
        return False
    claim_measures = {_normalized(value) for value in _MEASURE_RE.findall(claim)}
    target_measures = {_normalized(value) for value in _MEASURE_RE.findall(target)}
    if claim_measures & target_measures:
        return True
    claim_atoms = _distinct_atoms(claim)
    target_atoms = _distinct_atoms(target)
    if contract is not None:
        required_scope = contract.required_scope
        scope_text = " ".join(
            value
            for value in (
                required_scope.education_level,
                required_scope.institution_type,
                required_scope.target_institution,
                required_scope.professional_field,
                required_scope.region,
                required_scope.document_type,
            )
            if value and value.casefold() != "any"
        )
        # Topic overlap (for example only the profession or region) does not
        # make a source sentence writable.  It must also overlap the relation,
        # object, category or value that the hypothesis is actually verifying.
        predicate_atoms = target_atoms - _distinct_atoms(scope_text)
        if len(predicate_atoms) >= 4 and len(claim_atoms & predicate_atoms) < 2:
            return False
        # For a fact of the form ``local subject -> relation -> object``, a
        # generic source about the same profession must not become writable
        # merely because it also contains words such as 标准/规范/要求.  Prefer
        # the subject clause nearest the relation; when that subject is not
        # present, allow genuinely cross-domain evidence only if its object
        # overlap is materially strong.  This keeps useful attributed
        # extensions possible without turning an unrelated index/standard into
        # direct support for a different document object.
        relation = re.search(
            r"(?:主要)?(?:包括|涵盖|配备|设置|要求|规定|应当|应|须|为|是)",
            target,
        )
        if relation is not None:
            local_subject = re.split(
                r"[。！？；;\n]", target[: relation.start()]
            )[-1]
            relation_object = target[relation.end() :]
            subject_atoms = _distinct_atoms(local_subject)
            object_atoms = _distinct_atoms(relation_object)
            subject_overlap = subject_atoms & claim_atoms
            object_overlap = object_atoms & claim_atoms
            subject_aligned = bool(
                len(subject_overlap) >= 2
                or len(subject_overlap) / max(1, len(subject_atoms)) >= 0.25
            )
            object_aligned = bool(
                len(object_overlap) >= 3
                and len(object_overlap) / max(1, len(object_atoms)) >= 0.18
            )
            if len(subject_atoms) >= 3 and not subject_aligned and not object_aligned:
                return False
    overlap = claim_atoms & target_atoms
    if len(overlap) >= 3:
        return True
    return bool(
        len(overlap) >= 2
        and len(overlap) / max(1, min(len(claim_atoms), len(target_atoms))) >= 0.12
    )


def _specific_change_support_reason(
    claim: str,
    task: Hypothesis,
    bundle: AISearchEvidenceBundle,
) -> str:
    """Require direct evidence for a narrow fact replacement.

    Hypothesis may propose a corrected value in ``target_text`` while retaining
    almost all of the original ``source_claim``.  In that case, topical overlap
    is not enough to make a source sentence writable: the sentence must contain
    the proposed value and enough unchanged context to identify the same fact.

    This is intentionally derived from the two texts instead of a vocabulary of
    document-specific entities.  It therefore covers names, regions, numbers,
    levels and similar narrow replacements without hard-coding the current
    talent-program sample.
    """

    original = _normalized(task.source_claim)
    proposed = _normalized(bundle.target_text or task.text)
    if not original or not proposed or original == proposed:
        return ""
    matcher = SequenceMatcher(a=original, b=proposed, autojunk=False)
    if matcher.ratio() < 0.72:
        # A broad evidence enhancement is not an exact-value correction.  Its
        # admissibility continues to use the normal target relevance contract.
        return ""

    anchors: list[str] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal" or j1 == j2:
            continue
        inserted = proposed[j1:j2]
        if len(inserted) >= 2:
            anchors.append(inserted)
            continue
        # Single-character replacements such as 国际级 -> 国家级 need a
        # small local phrase; the changed character alone is not meaningful.
        left = max(0, j1 - 1)
        right = min(len(proposed), j2 + 2)
        anchors.append(proposed[left:right])
    anchors = list(dict.fromkeys(value for value in anchors if value))
    if not anchors:
        return ""

    normalized_claim = _normalized(claim)
    if not any(anchor in normalized_claim for anchor in anchors):
        return "PROPOSED_VALUE_NOT_IN_CLAIM"

    changed_atoms = set().union(*(_atoms(anchor) for anchor in anchors))
    stable_target_atoms = _atoms(proposed) - changed_atoms
    stable_overlap = stable_target_atoms & _atoms(normalized_claim)
    if len(stable_target_atoms) >= 2 and len(stable_overlap) < 2:
        return "PROPOSED_VALUE_CONTEXT_MISMATCH"
    return ""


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
    answer_scopes = {
        marker for marker in _NAMED_SCOPE_MARKERS if marker in answer_sentence
    }
    if any(marker not in source_text for marker in answer_scopes):
        return False, "ANSWER_SCOPE_NOT_IN_SOURCE"
    return True, ""


def _scope_mismatch(claim: str, task: Hypothesis) -> list[str]:
    contract = task.contract
    if contract is None:
        return []
    required = contract.required_scope
    dimensions: list[str] = []
    for field in ("education_level", "region", "institution_type", "target_institution"):
        expected = str(getattr(required, field, "ANY") or "ANY").strip()
        if expected.casefold() == "any" or expected in claim:
            continue
        explicit_other = [marker for marker in _NAMED_SCOPE_MARKERS if marker in claim]
        if explicit_other:
            dimensions.append(field)
    expected_region = str(required.region or "ANY").strip()
    target = " ".join(
        task.contract.target_fact_atoms
        if task.contract is not None and task.contract.target_fact_atoms
        else [task.source_claim]
    )
    region_sensitive_target = not (
        task.contract is not None
        and task.contract.authority_policy is HypothesisAuthorityPolicy.INDUSTRY_AUTHORITATIVE
        and re.search(r"(?:OPC|模型|算法|服务器|数据集|工业数据|技术规范)", target, re.I)
        and not re.search(r"(?:当地|本地|区域|产业需求|合作企业|实训基地)", target)
    )
    if (
        region_sensitive_target
        and expected_region.casefold() != "any"
        and expected_region not in claim
    ):
        named_places = {
            value
            for value in _NAMED_PLACE_RE.findall(claim)
            if value not in {"各地区", "本地区", "该地区"}
        }
        if named_places and "region" not in dimensions:
            dimensions.append("region")
    return dimensions


def _authority_allowed(task: Hypothesis, authority_type: str) -> bool:
    policy = task.contract.authority_policy if task.contract is not None else None
    if policy is HypothesisAuthorityPolicy.HARD_OFFICIAL:
        return authority_type in {"MINISTRY", "LOCAL_AUTHORITY", "STANDARD_BODY"}
    if policy is HypothesisAuthorityPolicy.OFFICIAL_OR_TARGET_INSTITUTION:
        return authority_type in {
            "MINISTRY", "LOCAL_AUTHORITY", "STANDARD_BODY", "UNIVERSITY"
        }
    if policy is HypothesisAuthorityPolicy.EDUCATION_RESEARCH:
        return authority_type in {
            "MINISTRY", "LOCAL_AUTHORITY", "STANDARD_BODY", "UNIVERSITY"
        }
    return True


def _claim_id(task_id: str, source_id: str, text: str) -> str:
    digest = hashlib.sha256(f"{task_id}\0{source_id}\0{text}".encode()).hexdigest()[:20]
    return f"claim-{digest}"


def build_verified_evidence_packet(
    bundle: AISearchEvidenceBundle,
    task: Hypothesis,
) -> VerifiedEvidencePacket:
    """Verify Answer against source summaries and retain summary-only Claims."""

    claims: list[EvidenceClaim] = []
    source_claims: list[tuple[object, str, EvidenceClaimAdmission, str, str, list[str]]] = []
    query_restatement_count = 0
    for source in bundle.sources:
        url = str(source.url or "").strip()
        base_admission, authority_type, authority_reason = source_claim_admission(
            source, claim_type=task.claim_type_hint
        )
        for sentence in _sentences(source.summary or source.snippet):
            reasons: list[str] = []
            admission = base_admission
            mismatch = _scope_mismatch(f"{sentence} {source.title}", task)
            target_context = " ".join(
                task.contract.target_fact_atoms
                if task.contract is not None and task.contract.target_fact_atoms
                else [task.source_claim, bundle.target_text]
            )
            if _is_query_restatement(sentence, bundle):
                admission = EvidenceClaimAdmission.REJECTED
                reasons.append("QUERY_RESTATEMENT")
                query_restatement_count += 1
            elif not url:
                admission = EvidenceClaimAdmission.REJECTED
                reasons.append("MISSING_SOURCE_URL")
            elif not _looks_factual(sentence):
                admission = EvidenceClaimAdmission.REFERENCE_ONLY
                reasons.append("NO_DIRECT_FACTUAL_RELATION")
            elif _DOCUMENT_EXISTENCE_ONLY_RE.fullmatch(sentence.strip()):
                admission = EvidenceClaimAdmission.REFERENCE_ONLY
                reasons.append("DOCUMENT_EXISTENCE_ONLY")
            elif _DOCUMENT_PURPOSE_ONLY_RE.search(sentence) and not re.search(
                r"(?:应当|应|须|必须|优先|选用|程序|比例|条件|要求)",
                sentence,
            ):
                admission = EvidenceClaimAdmission.REFERENCE_ONLY
                reasons.append("DOCUMENT_PURPOSE_ONLY")
            elif _SCORING_RUBRIC_METRIC_RE.match(sentence):
                admission = EvidenceClaimAdmission.REFERENCE_ONLY
                reasons.append("SCORING_RUBRIC_METRIC")
            elif not _target_relevant(sentence, task, bundle):
                admission = EvidenceClaimAdmission.REFERENCE_ONLY
                reasons.append("TASK_TARGET_MISMATCH")
            elif _nontransferable_institution_metric(sentence, source.title):
                admission = EvidenceClaimAdmission.REFERENCE_ONLY
                reasons.append("CROSS_INSTITUTION_METRIC")
            elif _cross_institution_case(sentence, target_context):
                admission = EvidenceClaimAdmission.REFERENCE_ONLY
                reasons.append("CROSS_INSTITUTION_CASE")
            elif change_reason := _specific_change_support_reason(
                sentence,
                task,
                bundle,
            ):
                admission = EvidenceClaimAdmission.REFERENCE_ONLY
                reasons.append(change_reason)
            elif mismatch:
                admission = EvidenceClaimAdmission.SUPPORT_ONLY
                reasons.append("SCOPE_MISMATCH")
            elif not _authority_allowed(task, authority_type):
                admission = EvidenceClaimAdmission.SUPPORT_ONLY
                reasons.append("AUTHORITY_POLICY_MISMATCH")
            elif admission is not EvidenceClaimAdmission.WRITABLE:
                reasons.append(authority_reason)
            else:
                reasons.append("VERIFIED_SOURCE_SUMMARY")
            source_claims.append(
                (
                    source,
                    sentence,
                    admission,
                    authority_type,
                    reasons[-1] if reasons else authority_reason,
                    mismatch,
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
        index, (source, summary, admission, authority, admission_reason, mismatch) = best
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
                derived_from=EvidenceDerivedFrom.ANSWER_AND_SOURCE_SUMMARY,
                admission=admission,
                target_subject=(task.contract.target_fact_atoms[0] if task.contract and task.contract.target_fact_atoms else ""),
                admission_reasons=[
                    "ANSWER_SUPPORTED_BY_SOURCE_SUMMARY",
                    *(
                        [admission_reason]
                        if admission is not EvidenceClaimAdmission.WRITABLE
                        else []
                    ),
                ],
                scope_mismatch_dimensions=mismatch,
                rejection_reason=("SCOPE_MISMATCH" if mismatch else ""),
            )
        )

    for index, (source, sentence, admission, authority, admission_reason, mismatch) in enumerate(source_claims):
        if index in matched_answer_indices:
            continue
        reason = (
            "SCOPE_MISMATCH" if mismatch else admission_reason
            if admission is not EvidenceClaimAdmission.WRITABLE else ""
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
                derived_from=EvidenceDerivedFrom.SOURCE_SUMMARY_ONLY,
                admission=admission,
                admission_reasons=[reason] if reason else ["VERIFIED_SOURCE_SUMMARY"],
                scope_mismatch_dimensions=mismatch,
                rejection_reason=reason,
            )
        )

    deduped: dict[tuple[str, str], EvidenceClaim] = {}
    for claim in claims:
        deduped.setdefault((claim.source_id, _normalized(claim.claim_text)), claim)
    claim_rows = list(deduped.values())[:24]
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
        verification_notes=[f"query_restatement_rejected={query_restatement_count}"],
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
