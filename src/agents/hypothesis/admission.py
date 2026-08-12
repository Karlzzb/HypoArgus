"""Deterministic Step 1 hypothesis admission and clean query construction.

This is the single production gate between a model proposal and an executable
Search task.  It does not inspect evidence and does not authorize a rewrite.
"""

from __future__ import annotations

import re
from collections import Counter

from agents.hypothesis.contract import AtomicCandidate, CandidateIssue, HypothesisProposal
from domain import (
    HypothesisAdmissionConflict,
    HypothesisAdmissionStatus,
    HypothesisAuthorityPolicy,
    HypothesisContract,
    HypothesisEvidenceOutcome,
    HypothesisOrigin,
    HypothesisProblemAtom,
    HypothesisQueryPlan,
    HypothesisScope,
    HypothesisTargetSpan,
    HypothesisVerificationRoute,
    SessionContext,
)

__all__ = [
    "admit_hypothesis_contract",
    "external_source_claim_is_substantive",
    "normalize_and_atomize_proposal",
    "summarize_step1_contracts",
]


_SPACE_RE = re.compile(r"\s+")
_HTML_RE = re.compile(r"<\s*(?:table|tr|td|th|thead|tbody|tfoot|br)\b", re.I)
_TABLE_ROW_RE = re.compile(r"(?m)^\s*\|[^\n]+\|\s*$")
_WRITING_RE = re.compile(
    r"(?:优化|润色|改写|重写|改善措辞|提升表达|make\s+clearer|polish|rewrite|improve\s+wording)",
    re.I,
)
_VAGUE_ONLY_RE = re.compile(
    r"^(?:请|建议|需要|应当)?(?:进一步)?(?:优化|润色|改写|重写|改善|增强|提升)(?:该|本)?(?:段落|表述|措辞|内容)?[。.!！]?$",
    re.I,
)
_PREDECIDED_RE = re.compile(
    r"(?:降低|提高|上调|下调|改为|调整为|证明.{0,12}(?:错误|不符合)|"
    r"find\s+evidence\s+(?:to|that)|change\s+to)\s*\d*",
    re.I,
)
_QUESTION_RE = re.compile(r"(?:什么|哪些|是否|如何|何种|关系|要求|规定|标准|\?|？)")
_LOCAL_CONFIGURATION_RE = re.compile(
    r"(?:学分|学时|课时|教学周|必修|选修|限选|任选|课程属性|课程总量|本校课程|培养方案内)",
    re.I,
)
_INTERNAL_DEFECT_RE = re.compile(
    r"(?:错字|错别字|截断|重复|合计(?:错误|冲突|不一致)|算术|加总|文内矛盾|名称不一致|术语不一致)",
    re.I,
)
_EXTERNAL_SIGNAL_RE = re.compile(
    r"(?:法律|法规|规章|政策|教育部|国家|行业标准|专业标准|职业标准|官方|"
    r"资格|证书|统计|机构|企业|院校|现行|当前适用|规范|办法|指南)",
    re.I,
)
_NORMATIVE_QUANTIFIED_RE = re.compile(
    r"(?:不得|必须|应当|应|须|不少于|不低于|至少).{0,48}(?:\d+(?:\.\d+)?\s*[%％]|比例)",
    re.I,
)
_TEACHING_RESOURCE_RE = re.compile(
    r"(?:教师|师资|教学团队|教材|教科书|教学资源|实训基地|图书)", re.I
)
_EDUCATION_LEVEL_RE = re.compile(
    r"(?:中职|高职|高等职业|职业本科|本科|专科|研究生|职业教育)"
)
_DOCUMENT_TITLE_RE = re.compile(r"《[^》]{2,60}》")
_TERM_RE = re.compile(r"[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9（）()·-]{1,23}")
_RELATION_RE = re.compile(
    r"(?:不低于|不少于|不得低于|至少|必须|应当|应|须|要求|规定|适用于|"
    r"属于|面向|服务于|对接|对应|从事|承担|具有|具备|包含|包括|"
    r"合作|共建|联合|参与|支持|依托|用于|选用|优先|获得|获批|认证|"
    r"认定|达到|保持|建立|建设|打造|称为|完成|解决|实现|提供|掌握|熟悉|了解|能够|占(?:比|比例)?|"
    r"cooperat(?:e|es|ed|ion)|require(?:s|d)?|appl(?:y|ies)|has|is|are)",
    re.I,
)
_EVALUATIVE_ONLY_RE = re.compile(
    r"^(?:是否)?(?:合理|正确|一致|适当|准确|完整|有效|可行|"
    r"看起来合理|内容完整)(?:性)?$",
    re.I,
)
_FACT_VALUE_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:[%％]|年|月|学分|学时|课时|人|项|次|门)?|"
    r"《[^》]{2,60}》",
    re.I,
)
_EMBEDDED_BARE_NENG_RE = re.compile(
    r"(?<=[\u4e00-\u9fff])能(?!够|力|源|效|否)(?=[\u4e00-\u9fff])"
)
_HTML_ROW_CAPTURE_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr\s*>", re.I | re.S)
_HTML_CELL_CAPTURE_RE = re.compile(
    r"<(?:td|th)\b[^>]*>(.*?)</(?:td|th)\s*>", re.I | re.S
)
_TAG_RE = re.compile(r"<[^>]+>")
_INTERNAL_ATOMS = frozenset(
    {
        HypothesisProblemAtom.EXACT_TYPO,
        HypothesisProblemAtom.EXACT_DUPLICATION,
        HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT,
        HypothesisProblemAtom.INTERNAL_CONFIGURATION_CONFLICT,
        HypothesisProblemAtom.INCONSISTENT_TERM,
        HypothesisProblemAtom.STRUCTURE_DEFECT,
    }
)
_EXTERNAL_ATOMS = frozenset(
    {
        HypothesisProblemAtom.UNSUPPORTED_EXTERNAL_ASSERTION,
        HypothesisProblemAtom.POSSIBLY_OUTDATED_NORMATIVE_REQUIREMENT,
        HypothesisProblemAtom.POSSIBLE_SCOPE_MISMATCH,
        HypothesisProblemAtom.MISSING_APPLICABLE_AUTHORITY,
    }
)
_ALL_EXTERNAL_OUTCOMES = tuple(HypothesisEvidenceOutcome)


def _norm(value: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", value or "").casefold()


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = _SPACE_RE.sub(" ", str(value or "")).strip(" ，,；;。.!！？?|'\"")
        key = _norm(cleaned)
        if cleaned and key and key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _alignment_score(left: str, right: str) -> float:
    """Return bounded character-bigram overlap for compact query fields."""

    def grams(value: str) -> set[str]:
        normalized = _norm(value)
        return {
            normalized[index : index + 2]
            for index in range(max(0, len(normalized) - 1))
        }

    left_grams, right_grams = grams(left), grams(right)
    if not left_grams or not right_grams:
        return 0.0
    return len(left_grams & right_grams) / min(len(left_grams), len(right_grams))


def _meaningful_external_fact(value: str, *, source_claim: str) -> bool:
    """Require a source-aligned fact relation, not an evaluation label."""

    fact = _plain_text(value)
    fact_norm = _norm(fact)
    source_norm = _norm(source_claim)
    if len(fact_norm) < 3 or _EVALUATIVE_ONLY_RE.fullmatch(fact):
        return False
    fact_chars = set(fact_norm)
    overlap = len(fact_chars & set(source_norm)) / max(1, len(fact_chars))
    aligned = fact_norm in source_norm or overlap >= 0.45
    has_predicate = bool(
        _RELATION_RE.search(fact)
        or _FACT_VALUE_RE.search(fact)
        or (
            fact_norm in source_norm
            and _RELATION_RE.search(source_claim)
            and len(fact_norm) >= 8
        )
    )
    return aligned and has_predicate


def external_source_claim_is_substantive(
    source_claim: str,
    *,
    original_content: str,
) -> bool:
    """Return whether an EXTERNAL target is an exact factual claim, not a label."""

    source = (source_claim or "").strip()
    plain = _plain_text(source)
    if not source or source not in original_content or len(_norm(plain)) < 6:
        return False
    for line in (original_content or "").splitlines():
        if _norm(_plain_text(line)) != _norm(plain):
            continue
        stripped = line.strip()
        if re.match(r"^#{1,6}\s*", stripped):
            return False
        if re.fullmatch(
            r"(?:[（(]?[一二三四五六七八九十0-9]+[）)、.．]?\s*)?"
            r"[^，,。；;：:]{1,24}",
            plain,
        ) and not (_RELATION_RE.search(plain) or _FACT_VALUE_RE.search(plain)):
            return False
    if re.search(r"<th\b[^>]*>\s*" + re.escape(source) + r"\s*</th\s*>", original_content, re.I):
        return False
    return bool(
        _RELATION_RE.search(plain)
        or _FACT_VALUE_RE.search(plain)
        or (
            len(_norm(plain)) >= 16
            and re.search(r"[，,；;。！？!?]", source)
        )
    )


def _detected_problem_atoms(
    proposal: HypothesisProposal,
    *,
    source_claim: str,
    original_content: str,
) -> list[HypothesisProblemAtom]:
    atoms = list(dict.fromkeys(proposal.problem_atoms))
    combined = " ".join(
        value
        for value in (
            proposal.text,
            proposal.verification_question,
            proposal.verification_query,
            source_claim,
        )
        if value
    )
    if _INTERNAL_DEFECT_RE.search(combined):
        if re.search(r"(?:错字|错别字|截断)", combined):
            atoms.append(HypothesisProblemAtom.EXACT_TYPO)
        if "重复" in combined:
            atoms.append(HypothesisProblemAtom.EXACT_DUPLICATION)
        if re.search(r"(?:合计|算术|加总).{0,12}(?:错误|冲突|不一致)", combined):
            atoms.append(HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT)
        if re.search(r"(?:名称|术语).{0,8}不一致", combined):
            atoms.append(HypothesisProblemAtom.INCONSISTENT_TERM)
    if (
        _LOCAL_CONFIGURATION_RE.search(source_claim)
        and (
            not (_HTML_RE.search(original_content) or _TABLE_ROW_RE.search(original_content))
            or bool(set(atoms) & _INTERNAL_ATOMS)
        )
    ):
        atoms.append(HypothesisProblemAtom.INTERNAL_CONFIGURATION_CONFLICT)
    external_target = " ".join(
        [
            proposal.verification_question,
            proposal.verification_query,
            *proposal.target_fact_atoms,
        ]
    )
    if (
        not (
            (_HTML_RE.search(source_claim) or _TABLE_ROW_RE.search(source_claim))
            and not proposal.target_fact_atoms
        )
        and (
            _EXTERNAL_SIGNAL_RE.search(external_target)
            or (
                _NORMATIVE_QUANTIFIED_RE.search(source_claim)
                and _TEACHING_RESOURCE_RE.search(source_claim)
            )
        )
    ):
        atoms.append(HypothesisProblemAtom.POSSIBLY_OUTDATED_NORMATIVE_REQUIREMENT)
    return list(dict.fromkeys(atoms))


def _self_evident_internal_atoms(
    atoms: set[HypothesisProblemAtom],
    source_claim: str,
) -> set[HypothesisProblemAtom]:
    """Return internal defects that the source text itself conclusively proves.

    A model may attach speculative external atoms to a paragraph that already
    contains an exact duplicate or a closed arithmetic conflict.  Those defects
    neither need Search nor become more reliable after Search.  This check is
    intentionally structural and document-agnostic; it does not infer facts or
    add a document-specific vocabulary.
    """

    proven: set[HypothesisProblemAtom] = set()
    if HypothesisProblemAtom.EXACT_DUPLICATION in atoms:
        units = [
            unit.strip(" \t\r\n。；;，,、")
            for unit in re.split(r"[\n；;，,、]", source_claim or "")
            if len(unit.strip(" \t\r\n。；;，,、")) >= 2
        ]
        if any(units.count(unit) > 1 for unit in units):
            proven.add(HypothesisProblemAtom.EXACT_DUPLICATION)

    if HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT in atoms:
        credit_matches = list(
            re.finditer(r"共\s*(\d+(?:\.\d+)?)\s*学分", source_claim or "")
        )
        if len(credit_matches) >= 3:
            component_total = sum(
                float(match.group(1)) for match in credit_matches[:-1]
            )
            stated_total = float(credit_matches[-1].group(1))
            if abs(component_total - stated_total) > 1e-9:
                proven.add(HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT)
    return proven


def _route(
    proposal: HypothesisProposal,
    *,
    atoms: list[HypothesisProblemAtom],
    source_claim: str,
    original_content: str,
) -> tuple[HypothesisVerificationRoute, list[str]]:
    reasons: list[str] = []
    atom_set = set(atoms)
    combined = " ".join(
        value for value in (proposal.text, proposal.verification_query) if value
    ).strip()
    if proposal.verification_route in {
        HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT,
        HypothesisVerificationRoute.INVALID_HYPOTHESIS,
    }:
        return proposal.verification_route, reasons
    if (
        (_HTML_RE.search(original_content) or _TABLE_ROW_RE.search(original_content))
        and not proposal.target_fact_atoms
        and not atom_set & _INTERNAL_ATOMS
    ):
        return HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT, [
            "NO_ATOMIC_TARGET_EXTRACTED_FROM_STRUCTURED_BLOCK"
        ]
    if (
        _VAGUE_ONLY_RE.fullmatch((proposal.text or "").strip())
        or _VAGUE_ONLY_RE.fullmatch((proposal.verification_query or "").strip())
    ) and not atom_set:
        return HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT, [
            "NO_MACHINE_VERIFIABLE_DEFECT"
        ]
    internal_atoms = atom_set & _INTERNAL_ATOMS
    external_atoms = atom_set & _EXTERNAL_ATOMS
    self_evident_internal = _self_evident_internal_atoms(atom_set, source_claim)
    if self_evident_internal:
        if proposal.verification_route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION:
            reasons.append("SELF_EVIDENT_INTERNAL_DEFECT_REROUTED")
        return HypothesisVerificationRoute.DOCUMENT_INTERNAL, reasons
    if internal_atoms and not external_atoms:
        if proposal.verification_route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION:
            reasons.append("INTERNAL_ISSUE_REROUTED")
        return HypothesisVerificationRoute.DOCUMENT_INTERNAL, reasons
    if _LOCAL_CONFIGURATION_RE.search(source_claim) and not (
        _EXTERNAL_SIGNAL_RE.search(proposal.verification_question)
        and proposal.required_scope.authority_type != "ANY"
    ):
        return HypothesisVerificationRoute.DOCUMENT_INTERNAL, [
            *reasons,
            "LOCAL_CONFIGURATION_IS_DOCUMENT_AUTHORITATIVE",
        ]
    if external_atoms:
        return HypothesisVerificationRoute.EXTERNAL_VERIFICATION, reasons
    if proposal.verification_route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION:
        if _EXTERNAL_SIGNAL_RE.search(
            f"{source_claim} {proposal.verification_question} {proposal.verification_query}"
        ):
            return HypothesisVerificationRoute.EXTERNAL_VERIFICATION, reasons
        return HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT, [
            "NO_ATOMIC_EXTERNALLY_VERIFIABLE_TARGET"
        ]
    if internal_atoms:
        return HypothesisVerificationRoute.DOCUMENT_INTERNAL, reasons
    if _HTML_RE.search(original_content) or _TABLE_ROW_RE.search(original_content):
        return HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT, [
            "NO_ATOMIC_TARGET_EXTRACTED_FROM_STRUCTURED_BLOCK"
        ]
    return HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT, [
        "NO_MACHINE_VERIFIABLE_DEFECT"
    ]


def _bounded_target_for_fact(
    fact: str,
    *,
    source_claim: str,
    original_content: str,
) -> str:
    """Return the smallest exact clause that carries one fact atom."""

    clauses = [
        value.strip()
        for value in re.split(r"(?<=[。！？；])|\r?\n+", original_content or "")
        if value.strip() and not _HTML_RE.search(value)
    ]
    exact = [clause for clause in clauses if fact and fact in clause]
    if exact:
        return min(exact, key=len)[:300]
    fact_terms = {
        _norm(value)
        for value in re.findall(
            r"[\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9]{1,15}|\d+(?:\.\d+)?[%％]?",
            fact or "",
        )
        if len(_norm(value)) >= 2
    }
    ranked: list[tuple[int, int, str]] = []
    for clause in clauses:
        clause_norm = _norm(clause)
        overlap = sum(term in clause_norm for term in fact_terms)
        if overlap:
            ranked.append((-overlap, len(clause), clause))
    if ranked:
        return sorted(ranked)[0][2][:300]
    source = (source_claim or "").strip()
    if source and source in original_content and len(source) <= 300:
        return source
    return ""


def _plain_text(value: str) -> str:
    value = _TAG_RE.sub(" ", value or "")
    value = re.sub(r"[#*_`]+", " ", value)
    return _SPACE_RE.sub(" ", value).strip(" ，,；;。.!！？?|\t")


def _semantic_units(*values: str) -> list[str]:
    """Return bounded prose/table units without treating individual nouns as facts."""

    units: list[str] = []
    for value in values:
        if not value:
            continue
        for row in _HTML_ROW_CAPTURE_RE.findall(value):
            cells = [_plain_text(cell) for cell in _HTML_CELL_CAPTURE_RE.findall(row)]
            joined = "；".join(cell for cell in cells if cell)
            if joined:
                units.append(joined[:300])
        prose = _plain_text(value)
        for sentence in re.split(r"[。！？!?\r\n]+", prose):
            sentence = sentence.strip()
            if not sentence:
                continue
            parts = [part.strip() for part in re.split(r"[，,；;]+", sentence)]
            units.extend(part for part in parts if part)
            if len(parts) > 1:
                units.append(sentence)
    return _unique(unit[:300] for unit in units if len(_norm(unit)) >= 3)


def _relation_frame_for_fact(
    fact: str,
    *,
    proposal_text: str,
    source_claim: str,
    original_content: str,
) -> str:
    """Find the smallest source-backed unit retaining a verifiable relation."""

    fact_norm = _norm(fact)
    if not fact_norm:
        return ""
    fact_chars = set(fact_norm)
    ranked: list[tuple[int, int, str]] = []
    for unit in _semantic_units(proposal_text, source_claim, original_content):
        relation = _RELATION_RE.search(unit)
        if relation is None:
            continue
        unit_norm = _norm(unit)
        exact = fact_norm in unit_norm
        shared = len(fact_chars & set(unit_norm))
        coverage = shared / max(1, len(fact_chars))
        if not exact and coverage < 0.45:
            continue
        score = (1000 if exact else 0) + int(coverage * 100) + shared
        ranked.append((-score, len(unit_norm), unit))
    if ranked:
        return sorted(ranked)[0][2][:240]
    if _RELATION_RE.search(fact):
        return fact[:240]
    return ""


def _shared_relation_frame(
    facts: list[str],
    *,
    proposal_text: str,
    source_claim: str,
    original_content: str,
) -> str:
    if len(facts) < 2:
        return ""
    ranked: list[tuple[int, int, str]] = []
    for unit in _semantic_units(proposal_text, source_claim, original_content):
        if _RELATION_RE.search(unit) is None:
            continue
        unit_norm = _norm(unit)
        matched = 0
        for fact in facts:
            fact_norm = _norm(fact)
            fact_chars = set(fact_norm)
            coverage = len(fact_chars & set(unit_norm)) / max(1, len(fact_chars))
            if fact_norm in unit_norm or coverage >= 0.45:
                matched += 1
        if matched >= 2:
            ranked.append((-matched, len(unit_norm), unit))
    return sorted(ranked)[0][2][:240] if ranked else ""


def _numeric_relation_atoms(value: str) -> set[str]:
    return {
        _norm(match)
        for match in re.findall(
            r"\d+(?:\.\d+)?\s*(?:[%％]|年|月|学分|学时|人|项|次)",
            value or "",
        )
    }


def _relation_parts(frame: str, *, fallback_subject: str) -> tuple[str, str, str]:
    match = _RELATION_RE.search(frame or "")
    if match is None:
        return "", "", ""
    subject = _plain_text(frame[: match.start()])[-80:]
    relation = match.group(0).strip()
    object_value = _plain_text(frame[match.end() :])[:120]
    if not subject:
        subject = _plain_text(fallback_subject)[:80]
    return subject, relation, object_value


def _is_bare_keyword(value: str) -> bool:
    normalized = _norm(value)
    return bool(
        2 <= len(normalized) <= 32
        and not _RELATION_RE.search(value or "")
        and not re.search(r"\d+(?:\.\d+)?\s*(?:[%％]|年|月|学分|学时|人|项)", value or "")
        and not re.search(r"[：:；;，,]", value or "")
    )


def normalize_and_atomize_proposal(
    proposal: HypothesisProposal,
    *,
    candidate_id: str,
    paragraph_id: str,
    origin: HypothesisOrigin,
    source_claim: str,
    original_content: str,
) -> tuple[
    CandidateIssue,
    list[tuple[AtomicCandidate | None, HypothesisProposal]],
    Counter[str],
]:
    """Normalize one model proposal into zero or more single-intent proposals."""

    issue = CandidateIssue(
        candidate_id=candidate_id,
        paragraph_id=paragraph_id,
        raw_problem=proposal.text,
        raw_target=source_claim,
        raw_verification_intent=(
            proposal.verification_question or proposal.verification_query
        ),
        raw_query=proposal.verification_query,
        raw_scope=proposal.required_scope,
        raw_action_hint=proposal.supported_action,
    )
    metrics: Counter[str] = Counter({"proposal_candidate_count": 1})
    supplied_query = proposal.verification_query or proposal.query_terms.final_query
    if supplied_query and _norm(supplied_query) in {
        _norm(source_claim),
        _norm(original_content),
    }:
        metrics["raw_query_rejection_count"] += 1
    if supplied_query and (
        _HTML_RE.search(supplied_query) or _TABLE_ROW_RE.search(supplied_query)
    ):
        metrics["html_query_rejection_count"] += 1
    if supplied_query and _WRITING_RE.search(supplied_query):
        metrics["writing_instruction_query_rejection_count"] += 1
    if proposal.verification_question and _PREDECIDED_RE.search(
        proposal.verification_question
    ):
        metrics["predecided_answer_rejection_count"] += 1
    atoms = _detected_problem_atoms(
        proposal,
        source_claim=source_claim,
        original_content=original_content,
    )
    route, route_reasons = _route(
        proposal,
        atoms=atoms,
        source_claim=source_claim,
        original_content=original_content,
    )
    if (
        route is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT
        and proposal.verification_route
        is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT
    ):
        metrics["no_actionable_candidate_count"] += 1
        explicit_resolution = proposal.model_copy(
            update={
                "normalization_reasons": _unique(
                    [
                        *proposal.normalization_reasons,
                        *route_reasons,
                        "EXPLICIT_NO_ACTIONABLE_DEFECT",
                    ]
                )
            }
        )
        return issue, [(None, explicit_resolution)], metrics
    facts = [
        value
        for value in _unique(proposal.target_fact_atoms)
        if 3 <= len(_norm(value)) <= 80
        and not _WRITING_RE.search(value)
        and not _HTML_RE.search(value)
        and not _TABLE_ROW_RE.search(value)
        and (
            route is not HypothesisVerificationRoute.EXTERNAL_VERIFICATION
            or _meaningful_external_fact(value, source_claim=source_claim)
        )
    ]
    external = route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
    if external and any(
        _EMBEDDED_BARE_NENG_RE.search(value or "")
        for value in (
            proposal.text,
            source_claim,
            *proposal.target_fact_atoms,
        )
    ):
        metrics["relation_false_split_rejection_count"] += 1
    external_atoms = [atom for atom in atoms if atom in _EXTERNAL_ATOMS]
    problem_atom = (
        external_atoms[0]
        if external_atoms
        else atoms[0]
        if atoms
        else HypothesisProblemAtom.UNSUPPORTED_EXTERNAL_ASSERTION
    )
    multi_intent = external and len(facts) > 1
    if multi_intent:
        metrics["multi_intent_candidate_count"] += 1

    normalized: list[tuple[AtomicCandidate | None, HypothesisProposal]] = []
    facts_to_consider = facts[:8] if multi_intent else facts[:1]
    if external and not facts_to_consider:
        facts_to_consider = [
            value
            for value in _unique(
                [
                    *proposal.query_terms.core_terms[:1],
                    *_DOCUMENT_TITLE_RE.findall(source_claim)[:1],
                ]
            )
            if _meaningful_external_fact(value, source_claim=source_claim)
        ]
    if (
        not external
        and route is HypothesisVerificationRoute.DOCUMENT_INTERNAL
        and not facts_to_consider
    ):
        facts_to_consider = [(source_claim or proposal.text)[:80]]

    relation_groups: dict[str, dict[str, object]] = {}
    lost_keyword_facts: list[str] = []
    relation_frames = {
        fact: _relation_frame_for_fact(
            fact,
            proposal_text=proposal.text,
            source_claim=source_claim,
            original_content=original_content,
        )
        for fact in facts_to_consider
    }
    shared_frame = _shared_relation_frame(
        facts_to_consider,
        proposal_text=proposal.text,
        source_claim=source_claim,
        original_content=original_content,
    )
    independent_values = {
        atom
        for frame in relation_frames.values()
        if frame
        for atom in _numeric_relation_atoms(frame)
    }
    group_shared_relation = bool(shared_frame and len(independent_values) <= 1)
    for fact in facts_to_consider:
        if not external:
            key = f"internal:{_norm(fact)}"
            relation_groups.setdefault(
                key,
                {
                    "facts": [fact],
                    "target": fact,
                    "subject": "",
                    "relation": "",
                    "object": "",
                    "preserved": False,
                },
            )
            continue
        frame = shared_frame if group_shared_relation else relation_frames.get(fact, "")
        if not frame:
            if _is_bare_keyword(fact):
                lost_keyword_facts.append(fact)
                continue
            # Broad factual targets remain admissible when they already carry
            # a relation/value even if the relation vocabulary is unfamiliar.
            frame = fact
        subject, relation, object_value = _relation_parts(
            frame,
            fallback_subject=fact,
        )
        preserved = bool(relation and (subject or object_value)) or not _is_bare_keyword(
            fact
        )
        if not preserved and _is_bare_keyword(fact):
            lost_keyword_facts.append(fact)
            continue
        group_key = f"relation:{_norm(frame)}"
        group = relation_groups.setdefault(
            group_key,
            {
                "facts": [],
                "target": frame,
                "subject": subject,
                "relation": relation,
                "object": object_value,
                "preserved": preserved,
            },
        )
        cast_facts = group["facts"]
        if isinstance(cast_facts, list):
            cast_facts.append(fact)

    for fact in lost_keyword_facts:
        metrics["keyword_only_candidate_count"] += 1
        metrics["relation_lost_candidate_count"] += 1
        metrics["no_actionable_candidate_count"] += 1
        unresolved = proposal.model_copy(
            update={
                "verification_route": HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT,
                "target_fact_atoms": [fact],
                "keyword_only": True,
                "relation_preserved": False,
                "normalization_reasons": _unique(
                    [
                        *proposal.normalization_reasons,
                        *route_reasons,
                        "NO_VERIFIABLE_RELATION",
                        "KEYWORD_ONLY_TARGET",
                    ]
                ),
            }
        )
        normalized.append((None, unresolved))

    for index, group in enumerate(relation_groups.values(), start=1):
        raw_facts = [str(value) for value in group["facts"]]
        fact = str(group["target"])
        semantic_subject = str(group["subject"])
        semantic_relation = str(group["relation"])
        semantic_object = str(group["object"])
        relation_preserved = bool(group["preserved"])
        target = _bounded_target_for_fact(
            raw_facts[0] if raw_facts else fact,
            source_claim=source_claim,
            original_content=original_content,
        )
        if not target:
            continue
        atomic_id = f"{candidate_id}:atomic:{index}"
        occurrence = max(1, original_content[: original_content.find(target)].count(target) + 1)
        reasons = [*route_reasons]
        if multi_intent:
            reasons.append("MULTI_INTENT_ATOMIZED")
        if external and relation_preserved:
            reasons.append("VERIFIABLE_RELATION_PRESERVED")
        if external and len(raw_facts) > 1:
            reasons.append("COHERENT_RELATION_GROUPED")
        if target != source_claim:
            reasons.append("BROAD_TARGET_REDUCED")
        semantic_core = _unique(
            [
                semantic_subject,
                semantic_relation,
                semantic_object,
                fact,
            ]
        )
        query_terms = proposal.query_terms.model_copy(
            update={
                "core_terms": semantic_core,
                "final_query": "",
            }
        )
        normalized_proposal = proposal.model_copy(
            update={
                "source_claim": target,
                "verification_route": route,
                "problem_atoms": (
                    [problem_atom]
                    if external
                    else (
                        [atom for atom in atoms if atom in _INTERNAL_ATOMS]
                        or [problem_atom]
                    )
                ),
                "verification_question": (
                    "" if multi_intent else proposal.verification_question
                ),
                # Query construction remains deterministic; retaining the raw
                # value here lets the protection layer audit why it was rebuilt.
                "verification_query": proposal.verification_query,
                "target_fact_atoms": [fact],
                "query_terms": query_terms,
                "semantic_subject": semantic_subject,
                "semantic_relation": semantic_relation,
                "semantic_object": semantic_object,
                "relation_preserved": relation_preserved,
                "keyword_only": False,
                "normalization_reasons": _unique(
                    [*proposal.normalization_reasons, *reasons]
                ),
            }
        )
        atomic = AtomicCandidate(
            atomic_candidate_id=atomic_id,
            paragraph_id=paragraph_id,
            problem_atom=problem_atom,
            target_span=HypothesisTargetSpan(
                span_id=f"{atomic_id}:span:1",
                anchor_text=target,
                surrounding_context=target,
                occurrence=occurrence,
                target_fact_atoms=[fact],
            ),
            raw_fact_atom="；".join(raw_facts),
            target_fact_atom=fact,
            semantic_subject=semantic_subject,
            semantic_relation=semantic_relation,
            semantic_object=semantic_object,
            relation_preserved=relation_preserved,
            keyword_only=False,
            verification_route=route,
            verification_question=normalized_proposal.verification_question,
            required_scope=proposal.required_scope,
            authority_policy=(
                proposal.authority_policy
                or (
                    HypothesisAuthorityPolicy.HARD_OFFICIAL
                    if external
                    else HypothesisAuthorityPolicy.NO_EXTERNAL_AUTHORITY_REQUIRED
                )
            ),
            query_terms=query_terms,
            normalization_reasons=normalized_proposal.normalization_reasons,
        )
        normalized.append((atomic, normalized_proposal))

    if normalized:
        atom_count = sum(atomic is not None for atomic, _proposal in normalized)
        metrics["atomic_candidate_count"] += atom_count
        if external:
            metrics["external_atomic_candidate_count"] += atom_count
            metrics["external_candidate_count"] += atom_count
            metrics["relation_preserved_candidate_count"] += sum(
                bool(atomic and atomic.relation_preserved)
                for atomic, _proposal in normalized
            )
        else:
            metrics["internal_atomic_candidate_count"] += atom_count
            metrics["internal_candidate_count"] += atom_count
        if multi_intent and atom_count:
            metrics["multi_intent_split_success_count"] += 1
        elif multi_intent:
            metrics["multi_intent_split_failure_count"] += 1
        return issue, normalized, metrics

    if multi_intent:
        metrics["multi_intent_split_failure_count"] += 1
    unrecoverable_external = (
        proposal.verification_route
        is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
        and route is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT
        and not _VAGUE_ONLY_RE.fullmatch((proposal.text or "").strip())
        and not (_HTML_RE.search(original_content) or _TABLE_ROW_RE.search(original_content))
    )
    if route is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT and not unrecoverable_external:
        metrics["no_actionable_candidate_count"] += 1
        fallback_route = route
    else:
        metrics["invalid_atomic_candidate_count"] += 1
        fallback_route = HypothesisVerificationRoute.INVALID_HYPOTHESIS
    unresolved = proposal.model_copy(
        update={
            "verification_route": fallback_route,
            "normalization_reasons": _unique(
                [*proposal.normalization_reasons, "INVALID_UNRECOVERABLE_PROPOSAL"]
            ),
        }
    )
    return issue, [(None, unresolved)], metrics


def _scope(
    proposal: HypothesisProposal,
    *,
    source_claim: str,
    session_context: SessionContext | None,
    external: bool,
) -> HypothesisScope:
    scope = proposal.required_scope.model_copy(deep=True)
    if not external:
        return HypothesisScope(
            education_level="CURRENT_DOCUMENT",
            institution_type="CURRENT_DOCUMENT",
            target_institution="CURRENT_DOCUMENT",
            professional_field="CURRENT_DOCUMENT",
            region="CURRENT_DOCUMENT",
            authority_type="CURRENT_DOCUMENT",
            time_scope="CURRENT_DOCUMENT",
            document_type="CURRENT_DOCUMENT",
        )
    level = _EDUCATION_LEVEL_RE.search(source_claim)
    if scope.education_level == "ANY" and level:
        scope.education_level = level.group(0)
    if scope.authority_type == "ANY":
        scope.authority_type = "DIRECTLY_APPLICABLE_OFFICIAL_AUTHORITY"
    if scope.document_type == "ANY":
        scope.document_type = "CURRENT_OFFICIAL_RULE_OR_STANDARD"
    program = session_context.program_context if session_context else None
    if (
        scope.professional_field == "ANY"
        and program is not None
        and program.major_name
        and program.major_name in source_claim
    ):
        scope.professional_field = program.major_name
    return scope


def _authority_policy(
    proposal: HypothesisProposal,
    *,
    source_claim: str,
    external: bool,
) -> HypothesisAuthorityPolicy:
    if not external:
        return HypothesisAuthorityPolicy.NO_EXTERNAL_AUTHORITY_REQUIRED
    if proposal.authority_policy is not None:
        return proposal.authority_policy
    if re.search(r"(?:法律|法规|政策|标准|规范|办法|教育部|国家|应当|必须|不得|不低于|不少于)", source_claim):
        return HypothesisAuthorityPolicy.HARD_OFFICIAL
    return HypothesisAuthorityPolicy.OFFICIAL_OR_TARGET_INSTITUTION


def _neutral_question(
    proposal: HypothesisProposal,
    *,
    source_claim: str,
    target_fact_atoms: list[str],
) -> tuple[str, list[str]]:
    supplied = (proposal.verification_question or "").strip()
    reasons: list[str] = []
    source_atoms = {
        value[index : index + 2]
        for value in re.findall(r"[\u4e00-\u9fff]{2,}", _plain_text(source_claim))
        for index in range(len(value) - 1)
    }
    supplied_atoms = {
        value[index : index + 2]
        for value in re.findall(r"[\u4e00-\u9fff]{2,}", supplied)
        for index in range(len(value) - 1)
    }
    aligned = bool(source_atoms) and (
        len(source_atoms & supplied_atoms) / max(1, min(len(source_atoms), 24))
        >= 0.25
    )
    supplied_is_atomic = (
        len(supplied) <= 180
        and sum(supplied.count(mark) for mark in ("；", ";", "？", "?")) <= 2
    )
    if (
        supplied
        and aligned
        and supplied_is_atomic
        and _QUESTION_RE.search(supplied)
        and not _PREDECIDED_RE.search(supplied)
    ):
        return supplied.rstrip("。") + ("" if supplied.endswith(("?", "？")) else "？"), reasons
    if supplied:
        reasons.append(
            "VERIFICATION_QUESTION_REBUILT_FOR_TARGET_ALIGNMENT"
            if not aligned
            else "VERIFICATION_QUESTION_REBUILT_AS_NEUTRAL"
        )
    subject = _SPACE_RE.sub(" ", _plain_text(source_claim)).strip(" ，,；;。")
    if len(subject) > 180:
        clauses = [
            value.strip()
            for value in re.split(r"[。；;]", subject)
            if value.strip()
        ]
        subject = min(clauses, key=lambda value: abs(len(value) - 100)) if clauses else subject[:180]
    if re.search(r"\d|不少于|不低于|至少|每年|每\d+年", subject):
        question = f"现行权威标准对“{subject[:130]}”规定的具体周期、数量或条件是什么？"
    elif re.search(r"(?:图书|文献|教材).{0,20}(?:包括|配备|选用)", subject):
        question = f"现行专业标准对“{subject[:130]}”要求配备或覆盖哪些具体类别与内容？"
    elif re.search(r"(?:共建|合作|驻校|培训|实训)", subject):
        question = f"权威公开资料能确认“{subject[:130]}”中的哪些具体合作事项已经实际开展？"
    else:
        question = (
            f"现行权威资料可为“{subject[:130]}”提供哪些可直接写入正文的具体要求、"
            "方法、条件或适用边界？"
        )
    return question, reasons


def _query_plan(
    proposal: HypothesisProposal,
    *,
    source_claim: str,
    question: str,
    scope: HypothesisScope,
    authority_policy: HypothesisAuthorityPolicy,
) -> tuple[HypothesisQueryPlan, list[str]]:
    reasons: list[str] = []
    supplied_query = proposal.verification_query or proposal.query_terms.final_query
    if supplied_query and _norm(supplied_query) in {
        _norm(source_claim),
        _norm(source_claim.rstrip("。；;")),
    }:
        reasons.append("RAW_TEXT_QUERY_REBUILT_FROM_ATOMS")
    if supplied_query and (_HTML_RE.search(supplied_query) or _TABLE_ROW_RE.search(supplied_query)):
        reasons.append("HTML_OR_TABLE_QUERY_REBUILT_FROM_ATOMS")
    if supplied_query and _WRITING_RE.search(supplied_query):
        reasons.append("WRITING_INSTRUCTION_REMOVED_FROM_QUERY")

    raw_core = [
        proposal.semantic_subject,
        proposal.semantic_relation,
        proposal.semantic_object,
        *proposal.query_terms.core_terms,
        *_DOCUMENT_TITLE_RE.findall(source_claim),
    ]
    core = _unique(
        value
        for value in raw_core
        if 2 <= len(_norm(value)) <= 48
        and not _HTML_RE.search(value)
        and _alignment_score(value, f"{source_claim} {question}") >= 0.05
    )
    if not core:
        # Extract a bounded subject, never the complete paragraph or table row.
        candidates = [
            value
            for value in _TERM_RE.findall(source_claim)
            if not _WRITING_RE.search(value)
            and len(_norm(value)) >= 3
            and _norm(value) != _norm(source_claim)
        ]
        core = _unique(candidates[:2])
    scope_terms = _unique(
        [
            *proposal.query_terms.scope_terms,
            *[
                value
                for value in (
                    scope.education_level,
                    scope.institution_type,
                    scope.target_institution,
                    scope.professional_field,
                    scope.region,
                    scope.document_type,
                )
                if value not in {"", "ANY", "CURRENT_DOCUMENT"}
            ],
        ]
    )
    authority_terms = _unique(
        [
            *proposal.query_terms.authority_terms,
            (
                "官方 现行 标准"
                if authority_policy is HypothesisAuthorityPolicy.HARD_OFFICIAL
                else "官方 目标机构"
            ),
        ]
    )
    compact_question = _SPACE_RE.sub(" ", _plain_text(question)).strip()[:160]
    final = " ".join(
        _unique([compact_question, *scope_terms[:2], *authority_terms[:1]])
    )
    final = _SPACE_RE.sub(" ", final).strip()[:220]
    return (
        HypothesisQueryPlan(
            core_terms=core[:4],
            scope_terms=scope_terms[:6],
            authority_terms=authority_terms[:3],
            exclusions=_unique(proposal.query_terms.exclusions),
            final_query=final,
        ),
        reasons,
    )


def _external_actions(source_claim: str) -> dict[HypothesisEvidenceOutcome, str]:
    target = source_claim[:120]
    return {
        HypothesisEvidenceOutcome.SUPPORTS_ORIGINAL: (
            f"保留原文目标“{target}”；仅加入诊断已经要求且被直接证据支持的限定说明。"
        ),
        HypothesisEvidenceOutcome.REFUTES_ORIGINAL: (
            f"只有直接适用且可写的权威主张明确否定“{target}”时，才授权纠正对应事实原子。"
        ),
        HypothesisEvidenceOutcome.ORIGINAL_ALREADY_STRICTER: (
            f"保留“{target}”中的原值和规范强度，禁止按较低外部最低值弱化正文。"
        ),
        HypothesisEvidenceOutcome.PARTIALLY_SUPPORTS: (
            f"保留“{target}”中获支持的事实原子，仅收窄未获直接支持的范围或限定条件。"
        ),
        HypothesisEvidenceOutcome.INCONCLUSIVE: (
            f"不引入新事实；保留“{target}”并仅执行诊断允许的文内安全澄清，或标记证据分支未解决。"
        ),
        HypothesisEvidenceOutcome.SCOPE_MISMATCH: (
            f"禁止把不适用来源写入正文；保留“{target}”并请求证据修复或执行预定义文内回退。"
        ),
        HypothesisEvidenceOutcome.NO_ADMISSIBLE_CLAIM: (
            f"禁止编造或引用搜索过程；保留“{target}”并执行预定义安全回退或记录外部证据未解决。"
        ),
    }


def _external_conflicts(
    *,
    original_content: str,
    source_claim: str,
    question: str,
    scope: HypothesisScope,
    query_plan: HypothesisQueryPlan,
    outcome_actions: dict[HypothesisEvidenceOutcome, str],
    target_fact_atoms: list[str],
) -> list[HypothesisAdmissionConflict]:
    conflicts: list[HypothesisAdmissionConflict] = []
    query = query_plan.final_query
    if not question or not _QUESTION_RE.search(question):
        conflicts.append(HypothesisAdmissionConflict.MISSING_VERIFICATION_QUESTION)
    if not source_claim or source_claim not in original_content:
        conflicts.append(HypothesisAdmissionConflict.MISSING_TARGET_SPAN)
    scoped_values = {
        scope.education_level,
        scope.institution_type,
        scope.target_institution,
        scope.professional_field,
        scope.region,
        scope.authority_type,
        scope.document_type,
    } - {"", "ANY"}
    if scope.authority_type == "ANY" or not scoped_values:
        conflicts.append(HypothesisAdmissionConflict.MISSING_REQUIRED_SCOPE)
    if set(outcome_actions) != set(_ALL_EXTERNAL_OUTCOMES) or any(
        not value.strip() for value in outcome_actions.values()
    ):
        conflicts.append(HypothesisAdmissionConflict.MISSING_OUTCOME_ACTION)
    if _HTML_RE.search(query) or _TABLE_ROW_RE.search(query):
        conflicts.append(HypothesisAdmissionConflict.HTML_OR_TABLE_QUERY)
    if _WRITING_RE.search(query):
        conflicts.append(HypothesisAdmissionConflict.WRITING_INSTRUCTION_IN_QUERY)
    if _norm(query) in {_norm(source_claim), _norm(original_content)}:
        conflicts.append(HypothesisAdmissionConflict.RAW_TEXT_QUERY_COPY)
    if query.count("？") + query.count("?") > 1 or len(target_fact_atoms) > 1:
        conflicts.append(HypothesisAdmissionConflict.MULTI_INTENT_QUERY)
    if _PREDECIDED_RE.search(question):
        conflicts.append(HypothesisAdmissionConflict.PREDECIDED_EVIDENCE_OUTCOME)
    if not external_source_claim_is_substantive(
        source_claim,
        original_content=original_content,
    ):
        conflicts.append(HypothesisAdmissionConflict.MISSING_TARGET_SPAN)
    if not target_fact_atoms or not all(
        _meaningful_external_fact(value, source_claim=source_claim)
        for value in target_fact_atoms
    ):
        conflicts.append(HypothesisAdmissionConflict.NO_MEANINGFUL_DOCUMENT_ACTION)
    vague_actions = sum(
        bool(re.search(r"(?:适当|视情况|根据证据优化|酌情)", action))
        for action in outcome_actions.values()
    )
    if vague_actions or not query_plan.core_terms:
        conflicts.append(HypothesisAdmissionConflict.NO_MEANINGFUL_DOCUMENT_ACTION)
    return list(dict.fromkeys(conflicts))


def admit_hypothesis_contract(
    proposal: HypothesisProposal,
    *,
    hypothesis_id: str,
    paragraph_id: str,
    origin: HypothesisOrigin,
    source_claim: str,
    original_content: str,
    session_context: SessionContext | None = None,
) -> HypothesisContract:
    """Build and deterministically admit, reroute, or reject one proposal."""

    atoms = _detected_problem_atoms(
        proposal,
        source_claim=source_claim,
        original_content=original_content,
    )
    route, reasons = _route(
        proposal,
        atoms=atoms,
        source_claim=source_claim,
        original_content=original_content,
    )
    target_fact_atoms = _unique(proposal.target_fact_atoms)
    positions = [
        match.start() for match in re.finditer(re.escape(source_claim), original_content)
    ] if source_claim else []
    if HypothesisProblemAtom.EXACT_DUPLICATION not in atoms:
        positions = positions[:1]
    target_spans = [
        HypothesisTargetSpan(
            span_id=f"{hypothesis_id}:span:{index}",
            anchor_text=source_claim,
            surrounding_context=original_content[
                max(0, position - 60) : position + len(source_claim) + 60
            ],
            occurrence=index,
            target_fact_atoms=target_fact_atoms,
        )
        for index, position in enumerate(positions[:8], start=1)
    ]
    external = route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
    scope = _scope(
        proposal,
        source_claim=source_claim,
        session_context=session_context,
        external=external,
    )
    authority_policy = _authority_policy(
        proposal,
        source_claim=source_claim,
        external=external,
    )
    forbidden_scope = _unique(proposal.forbidden_scope)
    if external and not forbidden_scope:
        forbidden_scope = [
            "不适用教育层级、地区或专业领域的机构个案",
            "商业新闻摘要、问答或无可追溯出处的一般评论",
        ]

    question = ""
    query_plan = HypothesisQueryPlan()
    outcome_actions: dict[HypothesisEvidenceOutcome, str] = {}
    conflicts: list[HypothesisAdmissionConflict] = []
    if external:
        question, question_reasons = _neutral_question(
            proposal,
            source_claim=source_claim,
            target_fact_atoms=target_fact_atoms,
        )
        reasons.extend(question_reasons)
        query_plan, query_reasons = _query_plan(
            proposal,
            source_claim=source_claim,
            question=question,
            scope=scope,
            authority_policy=authority_policy,
        )
        reasons.extend(query_reasons)
        outcome_actions = _external_actions(source_claim)
        conflicts = _external_conflicts(
            original_content=original_content,
            source_claim=source_claim,
            question=question,
            scope=scope,
            query_plan=query_plan,
            outcome_actions=outcome_actions,
            target_fact_atoms=target_fact_atoms,
        )

    if route is HypothesisVerificationRoute.DOCUMENT_INTERNAL:
        status = (
            HypothesisAdmissionStatus.REROUTED_TO_INTERNAL
            if "INTERNAL_ISSUE_REROUTED" in reasons
            else HypothesisAdmissionStatus.ADMITTED
        )
    elif route is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT:
        status = HypothesisAdmissionStatus.NO_ACTIONABLE_DEFECT
    elif route is HypothesisVerificationRoute.INVALID_HYPOTHESIS or conflicts:
        route = HypothesisVerificationRoute.INVALID_HYPOTHESIS
        status = HypothesisAdmissionStatus.REJECTED
        reasons.extend(conflict.value for conflict in conflicts)
    else:
        status = HypothesisAdmissionStatus.ADMITTED

    return HypothesisContract(
        hypothesis_id=hypothesis_id,
        paragraph_id=paragraph_id,
        origin=origin,
        verification_route=route,
        problem_atoms=atoms,
        target_spans=target_spans,
        verification_question=question,
        target_fact_atoms=target_fact_atoms,
        required_scope=scope,
        forbidden_scope=forbidden_scope,
        authority_policy=authority_policy,
        search_query=query_plan.final_query,
        query_terms=query_plan,
        outcome_actions=outcome_actions,
        admission_status=status,
        admission_reasons=_unique([*proposal.normalization_reasons, *reasons]),
        conflicts=conflicts,
    )


def summarize_step1_contracts(
    contracts: list[HypothesisContract],
) -> dict[str, int]:
    """Return truthful contract/admission counters for graph diagnostics."""

    values: Counter[str] = Counter()
    values["hypothesis_candidate_count"] = len(contracts)
    for contract in contracts:
        route = contract.verification_route
        external_candidate = (
            route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
            or (
                route is HypothesisVerificationRoute.INVALID_HYPOTHESIS
                and contract.authority_policy
                is not HypothesisAuthorityPolicy.NO_EXTERNAL_AUTHORITY_REQUIRED
            )
        )
        if route is HypothesisVerificationRoute.DOCUMENT_INTERNAL:
            values["internal_hypothesis_count"] += 1
        if external_candidate:
            values["external_hypothesis_candidate_count"] += 1
        if route is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT:
            values["no_actionable_defect_count"] += 1
        if route is HypothesisVerificationRoute.INVALID_HYPOTHESIS:
            values["invalid_hypothesis_count"] += 1
        if contract.admission_status is HypothesisAdmissionStatus.ADMITTED:
            values["hypothesis_contract_pass_count"] += 1
            if route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION:
                values["external_hypothesis_admitted_count"] += 1
        elif contract.admission_status is HypothesisAdmissionStatus.REROUTED_TO_INTERNAL:
            values["hypothesis_contract_pass_count"] += 1
            values["hypothesis_rerouted_to_internal_count"] += 1
        elif external_candidate:
            values["external_hypothesis_rejected_count"] += 1
        for conflict in contract.conflicts:
            metric = {
                HypothesisAdmissionConflict.RAW_TEXT_QUERY_COPY: "query_raw_copy_rejection_count",
                HypothesisAdmissionConflict.HTML_OR_TABLE_QUERY: "query_html_rejection_count",
                HypothesisAdmissionConflict.WRITING_INSTRUCTION_IN_QUERY: "query_writing_instruction_rejection_count",
                HypothesisAdmissionConflict.MULTI_INTENT_QUERY: "query_multi_intent_rejection_count",
                HypothesisAdmissionConflict.MISSING_VERIFICATION_QUESTION: "missing_verification_question_count",
                HypothesisAdmissionConflict.MISSING_REQUIRED_SCOPE: "missing_scope_constraint_count",
                HypothesisAdmissionConflict.MISSING_OUTCOME_ACTION: "missing_outcome_action_count",
            }.get(conflict)
            if metric:
                values[metric] += 1
    for name in (
        "hypothesis_candidate_count",
        "internal_hypothesis_count",
        "external_hypothesis_candidate_count",
        "external_hypothesis_admitted_count",
        "external_hypothesis_rejected_count",
        "no_actionable_defect_count",
        "invalid_hypothesis_count",
        "hypothesis_rerouted_to_internal_count",
        "query_raw_copy_rejection_count",
        "query_html_rejection_count",
        "query_writing_instruction_rejection_count",
        "query_multi_intent_rejection_count",
        "missing_verification_question_count",
        "missing_scope_constraint_count",
        "missing_outcome_action_count",
        "hypothesis_contract_pass_count",
    ):
        values.setdefault(name, 0)
    return dict(values)
