"""Generate revision hypotheses with an explicit verification route.

Production invariant:

    substantive rewrite -> real hypothesis -> external/internal verification
    -> EvidenceDecision -> Judgment action -> Rewrite Loop

No paragraph is rewritten merely to fill a coverage quota.  Coverage is planned
at hypothesis-generation time. Paragraph-owned candidates may omit
``argument_id``; their Claim Type determines whether external retrieval or
document-internal constraints are authoritative.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

from agents.hypothesis.admission import (
    _self_evident_internal_atoms,
    admit_hypothesis_contract,
    deterministic_duplicate_target,
    normalize_and_atomize_proposal,
    summarize_step1_contracts,
)
from agents.hypothesis.contract import (
    AtomicCandidate,
    CandidateIssue,
    HypothesisGenerationOutcome,
    HypothesisLlmClient,
    HypothesisProposal,
)
from agents.hypothesis.external import (
    claim_anchors,
    content_records,
    paragraph_owner_key,
    paragraph_verifiability_score,
    target_bounds,
)
from agents.hypothesis.table_checks import (
    TABLE_DIAGNOSTIC_GENERATION_METHOD,
    TableCheckDisposition,
    TableInternalCheck,
    evaluate_table_internal_checks,
    table_cell_coverage,
)
from agents.hypothesis.table_context import (
    contract_targets_unit,
    coverage_units,
    enrich_contract_table_targets,
    table_context_json,
)
from agents.judgment.claim_type import (
    classify_claim_type,
)
from agents.judgment.rewrite_policy import (
    inconclusive_action_for_policy,
    select_rewrite_policy,
)
from domain import (
    Argument,
    ArgumentType,
    ClaimProvenance,
    ClaimType,
    EvidenceVerdict,
    Hypothesis,
    HypothesisAdmissionStatus,
    HypothesisAuthorityPolicy,
    HypothesisContract,
    HypothesisCoverageEntry,
    HypothesisCoverageStatus,
    HypothesisOrigin,
    HypothesisProblemAtom,
    HypothesisRelation,
    HypothesisScope,
    HypothesisStatus,
    HypothesisTargetSpan,
    HypothesisType,
    HypothesisVerificationRoute,
    ParagraphRecord,
    RewriteActionType,
    RewritePolicy,
    SessionContext,
    VerificationRoute,
)

__all__ = ["HypothesisCoverageError", "propose_hypotheses"]

_DEFAULT_MAX_CONCURRENCY = 8
# Real qwen-max traces show that 5-8 full owner contracts can produce very
# large tool arguments and an otherwise complete response may lose a closing
# brace.  Keep batches small and use the existing bounded concurrency instead:
# this reduces both output-token pressure and fallback latency without changing
# owner coverage, admission, or the number of downstream Search tasks.
_HYPOTHESIS_BATCH_SIZE = max(
    2,
    min(6, int(os.getenv("HYPOARGUS_HYPOTHESIS_BATCH_SIZE", "5"))),
)
_HYPOTHESIS_TYPES = frozenset({ArgumentType.EVIDENCE, ArgumentType.SUB_CLAIM})
_SPACE_RE = re.compile(r"\s+")
_QUESTION_END_RE = re.compile(r"[?？]+\s*$")
_QUESTION_WORD_RE = re.compile(
    r"(?:是否|能否|可否|有无|是不是|为什么|为何|如何|怎样|怎么|"
    r"多久|多少|哪一?|何时|何地|何种)"
)
_VERIFICATION_REQUEST_RE = re.compile(
    r"(?:请|需|需要|应当|应)?(?:进一步|外部)?(?:核验|验证|核实|确认|查证|检查)"
)
_VERIFICATION_SUFFIX_RE = re.compile(
    r"[，,；;。]?\s*(?:请|需|需要|应当|有待)?(?:进一步|外部)?"
    r"(?:核验|验证|核实|确认|查证|检查).*$"
)
_UNCERTAINTY_ERROR_RE = re.compile(
    r"(?:可能|或许|疑似|似乎|有可能)(?=(?:存在|出现|包含|含有)?"
    r"(?:误差|错误|偏差|矛盾|不一致|不准确|遗漏))"
)
_GENERIC_QUERY_TERMS = (
    "核验", "原文", "主张", "准确性", "适用范围", "时效性", "外部证据",
    "是否", "建议", "增加", "改写", "培养方案",
)
_NUMBER_ATOM_RE = re.compile(
    r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?\s*(?:%|学分|学时|课时|小时|周|月|年|人|次|项|门)?",
    re.I,
)
_COURSE_ATTRIBUTE_RE = re.compile(r"(?:必修|选修|限选|任选|required|elective)", re.I)
_COURSE_ATTRIBUTE_CHANGE_RE = re.compile(
    r"(?:改为|调整为|设为|设置为|变更为|部分|转为|change|convert|make).{0,24}"
    r"(?:必修|选修|限选|任选|required|elective)",
    re.I,
)
_UNSUPPORTED_INTERNAL_ADDITION_RE = re.compile(
    r"(?:新增|增设|增加|补充|引入|建立|设置|填入|填写|add|introduce|create|establish|fill)"
    r".{0,40}(?:课程|政策|制度|机制|机构|岗位|角色|能力|要求|比例|学分|学时|日期|签名|签字|盖章|审批|"
    r"类型|方法|流程|步骤|措施|标准)",
    re.I,
)
_PROTECTED_FORM_FIELD_RE = re.compile(
    r"(?:签名|签字|盖章|印章|审批|审核|负责人|日期|年\s*月\s*日)\s*[:：]?\s*"
    r"(?:[_＿—\-\s]{2,}|[|｜]\s*[|｜]|$)",
    re.I | re.M,
)
_MARKDOWN_HEADING_ONLY_RE = re.compile(r"^\s*#{1,6}\s+[^\n]{1,80}\s*$")
_PERSONAL_ROSTER_OR_APPROVAL_TABLE_RE = re.compile(
    r"(?:姓名|人员姓名).{0,160}(?:工作单位|所在单位|职称|职务)"
    r".{0,240}(?:签名|签字|审批|审核)",
    re.I | re.S,
)
_PROGRAM_MAJOR_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9·]{2,32})专业(?=人才培养方案|名称|[，,。；;：:]|$)"
)
_PROGRAM_REGION_RE = re.compile(
    r"(?:立足|服务于|面向|具有|适配)([\u4e00-\u9fff]{2,12}?)"
    r"(?:产业|实际|特色|区域|地区)"
)
_PROGRAM_YEAR_RE = re.compile(r"(20\d{2})\s*年.{0,24}(?:培养方案|方案)")
_HTML_ROW_CAPTURE_RE = re.compile(r"<tr\b[^>]*>(.*?)</tr\s*>", re.I | re.S)
_HTML_CELL_CAPTURE_RE = re.compile(
    r"<t[dh]\b[^>]*>(.*?)</t[dh]\s*>", re.I | re.S
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


class HypothesisCoverageError(RuntimeError):
    """Raised when an eligible content owner remains semantically unresolved."""


def _should_hypothesize(argument: Argument) -> bool:
    return (
        argument.argument_type in _HYPOTHESIS_TYPES
        and argument.claim_provenance is not ClaimProvenance.UNMAPPED
        and bool(argument.paragraph_id)
        and bool(argument.source_anchor)
        and argument.alignment_confidence >= 0.72
    )


def _norm(value: str) -> str:
    return _SPACE_RE.sub("", value or "").casefold()


def _source_identity(value: str) -> str:
    """Canonicalize punctuation-only anchor differences for task deduplication."""

    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", value or "").casefold()


def _normalize_hypothesis_statement(
    value: str,
    *,
    source_claim: str,
) -> str:
    """Return one declarative proposition for Judgment.

    Retrieval queries may be questions, but ``Hypothesis.text`` is the object
    that Evidence Judge decides.  A question or an instruction such as
    ``需要进一步核实`` has no truth value and previously let Judge decide
    whether a source answered the question instead of whether it supported the
    proposition.  Preserve explicit error/mismatch assertions, remove their
    hedging/request suffix, and otherwise fall back to the exact source claim.
    """

    text = (value or "").strip()
    source = (source_claim or "").strip()
    if not text:
        return source

    # ``可能存在误差，需要核实`` contains a usable falsifiable proposition.
    # Keep that polarity while removing the epistemic hedge and instruction.
    normalized = _UNCERTAINTY_ERROR_RE.sub("", text)
    normalized = _VERIFICATION_SUFFIX_RE.sub("", normalized).strip(" ，,；;。")
    has_error_assertion = bool(
        re.search(r"(?:误差|错误|偏差|矛盾|不一致|不准确|遗漏)", normalized)
    )
    if has_error_assertion and "是否" not in normalized:
        return f"{normalized}。"

    is_question = bool(
        _QUESTION_END_RE.search(text) or _QUESTION_WORD_RE.search(text)
    )
    is_request = bool(_VERIFICATION_REQUEST_RE.search(text))
    if is_question or is_request:
        # The exact source claim is already locatable and declarative.  It is a
        # safer Judgment target than inventing a positive/negative answer to an
        # open question emitted by the proposal model.
        return source

    normalized = _QUESTION_END_RE.sub("", normalized).strip()
    if not normalized or _QUESTION_WORD_RE.search(normalized):
        return source
    return normalized if normalized.endswith(("。", "！", "!")) else f"{normalized}。"


def _claim_query_overlap(claim: str, query: str) -> float:
    """Character-bigram overlap after removing generic retrieval language."""

    def grams(value: str) -> set[str]:
        normalized = _norm(value)
        for term in _GENERIC_QUERY_TERMS:
            normalized = normalized.replace(_norm(term), "")
        return {
            normalized[index : index + 2]
            for index in range(max(0, len(normalized) - 1))
        }

    left, right = grams(claim), grams(query)
    if not left or not right:
        return 0.0
    return len(left & right) / min(len(left), len(right))


def _hypothesis_id(owner_id: str, relation: HypothesisRelation, text: str) -> str:
    digest = hashlib.blake2b(
        f"{owner_id}|{relation.value}|{text}".encode(), digest_size=6
    ).hexdigest()
    return f"h-{digest}"


def _deduplicate_contracts(
    contracts: list[HypothesisContract],
) -> list[HypothesisContract]:
    """Deduplicate executable task identity while preserving distinct queries."""

    seen: set[str] = set()
    retained: list[HypothesisContract] = []
    for contract in contracts:
        if contract.admission_status in {
            HypothesisAdmissionStatus.ADMITTED,
            HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
        }:
            task_identity = {
                "paragraph_id": contract.paragraph_id,
                "verification_route": contract.verification_route.value,
                "anchors": [
                    _source_identity(span.anchor_text)
                    for span in contract.target_spans
                ],
                "problem_atoms": sorted(atom.value for atom in contract.problem_atoms),
                "target_fact_atoms": sorted(
                    _source_identity(value) for value in contract.target_fact_atoms
                ),
                # This is the authoritative differentiator for External tasks.
                # Two checks of one target remain separate when their complete
                # model verification questions differ.
                "search_query": _norm(contract.search_query),
            }
            key = json.dumps(
                task_identity,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            key = json.dumps(
                contract.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        if key in seen:
            continue
        seen.add(key)
        retained.append(contract)
    return retained


def _number_atoms(value: str) -> set[str]:
    return {
        re.sub(r"\s+", "", match.group(0)).casefold()
        for match in _NUMBER_ATOM_RE.finditer(value or "")
        if match.group(0).strip()
    }


def _neutral_external_verification(source_claim: str) -> tuple[str, str, str]:
    """Return target-free external hypothesis fields tied to the original claim."""

    return (
        source_claim,
        (
            f"核验“{source_claim}”的当前适用要求，并判断原文表述是得到支持、被否定，"
            "还是已经严于适用的最低要求。"
        ),
        (
            "比较适用的可写证据与原文；仅在证据直接证明原文矛盾时纠正，"
            "证据支持原文或原文更严格时保持原文。"
        ),
    )


def _invoke_with_user_prompt(
    method: object,
    *args: object,
    user_prompt: str,
) -> object:
    """Use the extended seam while retaining third-party/test adapter support."""

    assert callable(method)
    parameters = inspect.signature(method).parameters.values()
    accepts_prompt = any(
        parameter.name == "user_prompt"
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    if accepts_prompt:
        return method(*args, user_prompt=user_prompt)
    return method(*args)


def _program_context_payload(
    session_context: SessionContext | None,
) -> dict[str, object]:
    program = session_context.program_context if session_context else None
    if program is None:
        return {}
    return {
        key: value
        for key, value in program.model_dump(
            include={
                "scheme_name",
                "major_name",
                "enrollment_year",
                "employment_region",
            }
        ).items()
        if value not in (None, "")
    }


def _invoke_batch_with_context(
    method: object,
    items: list[dict[str, str]],
    *,
    program_context: dict[str, object],
) -> object:
    """Pass shared context only when an adapter supports the compatibility seam."""

    assert callable(method)
    parameters = inspect.signature(method).parameters.values()
    accepts_context = any(
        parameter.name == "program_context"
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    if accepts_context:
        return method(items, program_context=program_context)
    return method(items)


def _program_context_conflict_fields(
    record: ParagraphRecord,
    session_context: SessionContext | None,
) -> list[str]:
    """Detect only explicit slot-value conflicts worth semantic reinspection."""

    program = session_context.program_context if session_context else None
    if program is None:
        return []
    text = record.original_content or ""
    conflicts: list[str] = []
    if program.major_name and program.major_name not in text:
        candidates = {
            match.group(1).strip("#* _")
            for match in _PROGRAM_MAJOR_RE.finditer(text)
        }
        if any(
            candidate
            and candidate not in {"本", "该"}
            and _norm(candidate) != _norm(program.major_name)
            for candidate in candidates
        ):
            conflicts.append("major_name")
    if program.employment_region and program.employment_region not in text:
        expected = re.sub(r"(?:省|市|区|县)$", "", program.employment_region)
        candidates = {match.group(1) for match in _PROGRAM_REGION_RE.finditer(text)}
        if any(_norm(candidate) != _norm(expected) for candidate in candidates):
            conflicts.append("employment_region")
    if program.enrollment_year is not None:
        years = {int(match.group(1)) for match in _PROGRAM_YEAR_RE.finditer(text)}
        if years and program.enrollment_year not in years:
            conflicts.append("enrollment_year")
    if (
        program.scheme_name
        and "方案" in text
        and program.scheme_name not in text
        and re.search(r"(?m)^\s*#{1,6}.*方案", text)
    ):
        conflicts.append("scheme_name")
    return conflicts


def _program_context_conflict_details(
    record: ParagraphRecord,
    session_context: SessionContext | None,
) -> list[dict[str, str]]:
    """Expose exact observed/expected values so the model can inspect the right atom."""

    fields = set(_program_context_conflict_fields(record, session_context))
    program = session_context.program_context if session_context else None
    if program is None or not fields:
        return []
    text = record.original_content or ""
    details: list[dict[str, str]] = []
    if "employment_region" in fields:
        expected = str(program.employment_region or "").strip()
        for match in _PROGRAM_REGION_RE.finditer(text):
            observed = match.group(1).strip()
            if observed and _norm(observed) != _norm(re.sub(r"(?:省|市|区|县)$", "", expected)):
                details.append(
                    {
                        "field": "employment_region",
                        "expected": expected,
                        "observed": observed,
                        "source_excerpt": match.group(0),
                    }
                )
                break
    if "major_name" in fields:
        observed = next(
            (
                match.group(1).strip("#* _")
                for match in _PROGRAM_MAJOR_RE.finditer(text)
                if match.group(1).strip("#* _") not in {"本", "该"}
            ),
            "",
        )
        details.append(
            {
                "field": "major_name",
                "expected": str(program.major_name or ""),
                "observed": observed,
                "source_excerpt": f"{observed}专业" if observed else "",
            }
        )
    if "enrollment_year" in fields:
        observed = next(iter(_PROGRAM_YEAR_RE.findall(text)), "")
        details.append(
            {
                "field": "enrollment_year",
                "expected": str(program.enrollment_year or ""),
                "observed": observed,
                "source_excerpt": observed,
            }
        )
    return details


def _default_requirement() -> str:
    return (
        "能够直接对应当前主体、对象、数值、制度口径或课程能力要求的官方文件、专业标准、"
        "职业标准、学校公开材料、合作主体公开信息或其他可追溯一手来源。"
    )


def _table_cell_source_claim(original: str, *, hint: str) -> str:
    """Select one exact, relation-bearing table cell instead of an HTML dump."""

    candidates: list[tuple[float, int, int, str]] = []
    for raw_row in _HTML_ROW_CAPTURE_RE.findall(original or ""):
        cells = [
            re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", value)).strip()
            for value in _HTML_CELL_CAPTURE_RE.findall(raw_row)
        ]
        cells = [value for value in cells if value]
        if not cells:
            continue
        row_text = " ".join(cells)
        row_overlap = _claim_query_overlap(row_text, hint)
        if row_overlap <= 0:
            continue
        for cell in cells:
            if not (2 <= len(_norm(cell)) <= 300) or original.count(cell) < 1:
                continue
            if re.fullmatch(
                r"(?:序号|名称|姓名|职称/?职务|工作单位|从事专业|签名|"
                r"合作企业名称|合作内容|课程名称/?实训教学)",
                cell,
            ):
                continue
            relation = int(
                bool(
                    re.search(
                        r"(?:共建|合作|参与|负责|适配|面向|配备|要求|支撑|包括|达到|开展|提供)",
                        cell,
                    )
                )
            )
            candidates.append(
                (
                    _claim_query_overlap(cell, hint) + row_overlap,
                    relation,
                    min(len(_norm(cell)), 120),
                    cell,
                )
            )
    if not candidates:
        return ""
    return max(candidates, key=lambda row: row[:3])[3]


def _table_cell_containing(original: str, exact_excerpt: str) -> str:
    """Return the exact visible table cell that owns a known source excerpt."""

    excerpt = (exact_excerpt or "").strip()
    if not excerpt or excerpt not in original:
        return ""
    for raw_cell in _HTML_CELL_CAPTURE_RE.findall(original or ""):
        cell = re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", raw_cell)).strip()
        if excerpt in cell and cell in original:
            return cell
    return ""


def _table_row_organization_for_claim(original: str, claim: str) -> str:
    """Return the organization cell sharing the selected table row, if any."""

    for raw_row in _HTML_ROW_CAPTURE_RE.findall(original or ""):
        cells = [
            re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", value)).strip()
            for value in _HTML_CELL_CAPTURE_RE.findall(raw_row)
        ]
        if claim not in cells:
            continue
        return next(
            (
                cell
                for cell in cells
                if cell != claim
                and re.search(
                    r"(?:大学|学院|学校|研究院|公司|集团|企业|中心|委员会|政府)$",
                    cell,
                )
            ),
            "",
        )
    return ""


def _atomic_external_source_claim(source_claim: str, *, hint: str) -> str:
    """Keep the exact source anchor selected before proposal admission.

    Atomic target selection belongs to the structured proposal/atomization
    step.  A second keyword/overlap ranking here previously changed ownership
    after the model had already supplied its verification question.
    """

    del hint
    return (source_claim or "").strip()


def _exact_source_claim(
    proposed: str,
    *,
    fallback: str,
    original_content: str,
    verification_route: HypothesisVerificationRoute | None = None,
    verification_intent: str = "",
) -> str:
    """Return an exact, locatable source claim for the Rewrite stage.

    ``verification_query`` is optimised for retrieval and may be a question or
    paraphrase.  Rewrite must target text that actually occurs in the immutable
    paragraph.  Prefer the model-provided exact quote, then the parser anchor,
    then the strongest exact sentence extracted from the paragraph.
    """

    original = (original_content or "").strip()
    external = (
        verification_route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
    )
    if external and re.search(r"<table\b|<tr\b|<td\b", original, re.I):
        owned_cell = _table_cell_containing(original, proposed)
        if owned_cell:
            return owned_cell
        table_claim = _table_cell_source_claim(
            original,
            hint=verification_intent or proposed or fallback,
        )
        if table_claim:
            return table_claim
    for value in (proposed, fallback):
        candidate = (value or "").strip().strip("“”\"' ")
        if candidate and original.count(candidate) >= 1:
            if external and (
                _MARKDOWN_HEADING_ONLY_RE.fullmatch(candidate)
                or re.search(r"<table\b|<tr\b|<td\b", candidate, re.I)
            ):
                continue
            return candidate
    anchors = [
        anchor
        for anchor in claim_anchors(original, limit=8)
        if original.count(anchor) == 1
    ]
    if external:
        anchors = [
            anchor
            for anchor in anchors
            if not _MARKDOWN_HEADING_ONLY_RE.fullmatch(anchor)
            and not re.search(r"<table\b|<tr\b|<td\b", anchor, re.I)
        ]
    if not anchors:
        return "" if external else original.strip()
    hint = verification_intent or proposed or fallback
    anchors.sort(
        key=lambda anchor: (
            _claim_query_overlap(anchor, hint),
            len(_norm(anchor)),
        ),
        reverse=True,
    )
    return anchors[0]


def _reject_admitted_contract(
    contract: HypothesisContract,
    reason: str,
) -> HypothesisContract:
    """Make a post-admission safety denial part of the final contract truth."""

    return contract.model_copy(
        update={
            "verification_route": HypothesisVerificationRoute.INVALID_HYPOTHESIS,
            "admission_status": HypothesisAdmissionStatus.REJECTED,
            "admission_reasons": list(
                dict.fromkeys([*contract.admission_reasons, reason])
            ),
        }
    )


def _coerce_proposal(
    proposal: HypothesisProposal,
    *,
    owner_id: str,
    paragraph_id: str,
    argument_id: str,
    origin: HypothesisOrigin,
    fallback_query: str,
    original_content: str,
    session_context: SessionContext | None = None,
    rejection_reasons: Counter[str] | None = None,
) -> tuple[Hypothesis | None, HypothesisContract | None]:
    source_claim = _exact_source_claim(
        proposal.source_claim,
        fallback=fallback_query,
        original_content=original_content,
        verification_route=proposal.verification_route,
        verification_intent=" ".join(
            [
                proposal.text,
                proposal.verification_question,
                proposal.verification_query,
                *proposal.target_fact_atoms,
            ]
        ),
    )
    if (
        proposal.verification_route
        is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
        and not re.search(r"<table\b|<tr\b|<td\b", original_content, re.I)
        and not _self_evident_internal_atoms(
            set(proposal.problem_atoms),
            source_claim,
            original_content,
        )
    ):
        source_claim = _atomic_external_source_claim(
            source_claim,
            hint=" ".join(
                [
                    proposal.text,
                    proposal.verification_question,
                    proposal.verification_query,
                    proposal.supported_action,
                    *proposal.target_fact_atoms,
                ]
            ),
        )
    raw_text = (proposal.text or "").strip()
    text = _normalize_hypothesis_statement(
        raw_text,
        source_claim=source_claim,
    )
    query = (
        proposal.verification_question
        or proposal.verification_query
        or fallback_query
        or raw_text
        or text
    ).strip()
    if (
        proposal.verification_route
        is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
        and not _self_evident_internal_atoms(
            set(proposal.problem_atoms),
            source_claim,
            original_content,
        )
    ):
        aligned_targets = [
            value
            for value in proposal.target_fact_atoms
            if value.strip()
            and not re.search(r"<table\b|<tr\b|<td\b", value, re.I)
        ]
        updates: dict[str, object] = {}
        reasons = list(proposal.normalization_reasons)
        if not aligned_targets:
            updates["target_fact_atoms"] = [source_claim]
            reasons.append("TARGET_FACT_REALIGNED_TO_ATOMIC_SOURCE")
        if updates:
            updates["normalization_reasons"] = list(dict.fromkeys(reasons))
            proposal = proposal.model_copy(update=updates)
    if len(_norm(text)) < 2 or len(_norm(query)) < 2 or len(_norm(source_claim)) < 2:
        return None, None
    if original_content.count(source_claim) < 1:
        return None, None
    supported = (proposal.supported_action or "").strip() or (
        "仅在准入证据直接支持的范围内采用该假说，并保留原文中未被证据触及的内容。"
    )
    refuted = (proposal.refuted_action or "").strip() or (
        "不采用该假说；如反驳证据直接证明原文有误，则删除或纠正对应表述。"
    )
    conflict = (proposal.conflict_action or "").strip() or (
        "按不同口径、适用条件或证据分歧进行并列和平衡表述，不作唯一结论。"
    )
    claim_type_decision = classify_claim_type(
        source_claim,
        paragraph_text=original_content,
        hypothesis_text=text,
        hypothesis_id="",
        paragraph_id=paragraph_id,
    )
    expected_policy = select_rewrite_policy(
        EvidenceVerdict.INCONCLUSIVE,
        claim_type_decision.claim_type,
    )
    inconclusive = inconclusive_action_for_policy(expected_policy, source_claim)
    candidate_id = _hypothesis_id(
        owner_id,
        proposal.relation,
        "|".join(
            [
                text,
                source_claim,
                proposal.verification_route.value
                if proposal.verification_route is not None
                else "AUTO",
                proposal.verification_question,
                proposal.verification_query,
                *[atom.value for atom in proposal.problem_atoms],
                *proposal.target_fact_atoms,
            ]
        ),
    )
    contract = admit_hypothesis_contract(
        proposal,
        hypothesis_id=candidate_id,
        paragraph_id=paragraph_id,
        origin=origin,
        source_claim=source_claim,
        original_content=original_content,
        session_context=session_context,
    )
    if contract.admission_status not in {
        HypothesisAdmissionStatus.ADMITTED,
        HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
    }:
        if rejection_reasons is not None:
            rejection_reasons[contract.admission_status.value] += 1
            rejection_reasons.update(reason for reason in contract.admission_reasons)
        return None, contract
    verification_route = (
        VerificationRoute.EXTERNAL_SEARCH
        if contract.verification_route
        is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
        else VerificationRoute.DOCUMENT_INTERNAL
    )
    combined_action = " ".join(
        value
        for value in (
            raw_text,
            supported,
            proposal.refuted_action,
            proposal.conflict_action,
        )
        if value
    )
    internal_atoms = set(contract.problem_atoms)
    if verification_route is VerificationRoute.DOCUMENT_INTERNAL:
        invalid_internal_reason = ""
        if (
            HypothesisProblemAtom.EXACT_DUPLICATION in internal_atoms
            and HypothesisProblemAtom.EXACT_DUPLICATION
            not in _self_evident_internal_atoms(
                internal_atoms,
                source_claim,
                original_content,
            )
        ):
            invalid_internal_reason = "INTERNAL_DUPLICATION_NOT_OBSERVED"
        elif (
            HypothesisProblemAtom.INCONSISTENT_TERM in internal_atoms
            and (
                bool(re.search(r"<table\b|<tr\b|<td\b", source_claim, re.I))
                or bool(_MARKDOWN_HEADING_ONLY_RE.fullmatch(source_claim))
                or (
                    _norm(text) == _norm(source_claim)
                    and not re.search(
                        r"(?:统一为|替换为|改为|更正为).{1,40}",
                        combined_action,
                    )
                )
            )
        ):
            invalid_internal_reason = "INTERNAL_TERM_CONFLICT_NOT_OBSERVED"
        if invalid_internal_reason:
            if rejection_reasons is not None:
                rejection_reasons[invalid_internal_reason] += 1
            return None, _reject_admitted_contract(
                contract,
                invalid_internal_reason,
            )
    proposed_numbers = _number_atoms(combined_action) - _number_atoms(source_claim)
    if HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT in internal_atoms:
        credit_matches = list(
            re.finditer(r"共\s*(\d+(?:\.\d+)?)\s*学分", source_claim)
        )
        if len(credit_matches) >= 3:
            computed_total = sum(
                float(match.group(1)) for match in credit_matches[:-1]
            )
            proposed_numbers.discard(f"{computed_total:g}学分")
    if (
        verification_route is VerificationRoute.DOCUMENT_INTERNAL
        and proposed_numbers
    ):
        if rejection_reasons is not None:
            rejection_reasons["INTERNAL_UNSUPPORTED_NEW_NUMBER"] += 1
        return None, _reject_admitted_contract(
            contract,
            "INTERNAL_UNSUPPORTED_NEW_NUMBER",
        )
    if (
        verification_route is VerificationRoute.DOCUMENT_INTERNAL
        and _COURSE_ATTRIBUTE_RE.search(original_content)
        and _COURSE_ATTRIBUTE_CHANGE_RE.search(combined_action)
    ):
        if rejection_reasons is not None:
            rejection_reasons["INTERNAL_COURSE_ATTRIBUTE_CHANGE"] += 1
        return None, _reject_admitted_contract(
            contract,
            "INTERNAL_COURSE_ATTRIBUTE_CHANGE",
        )
    if (
        verification_route is VerificationRoute.DOCUMENT_INTERNAL
        and _UNSUPPORTED_INTERNAL_ADDITION_RE.search(combined_action)
    ):
        if rejection_reasons is not None:
            rejection_reasons["INTERNAL_FACT_CLOSED_NEW_FACT"] += 1
        return None, _reject_admitted_contract(
            contract,
            "INTERNAL_FACT_CLOSED_NEW_FACT",
        )
    if (
        claim_type_decision.claim_type is ClaimType.FORM_FIELD
        or _PROTECTED_FORM_FIELD_RE.search(original_content)
        or _PERSONAL_ROSTER_OR_APPROVAL_TABLE_RE.search(original_content)
    ):
        if rejection_reasons is not None:
            rejection_reasons["PROTECTED_FORM_FIELD"] += 1
        return None, _reject_admitted_contract(
            contract,
            "PROTECTED_FORM_FIELD",
        )
    generation_method = "LLM_NORMALIZED" if _norm(text) != _norm(raw_text) else "LLM"
    if verification_route is VerificationRoute.EXTERNAL_SEARCH and proposed_numbers:
        text, query, supported = _neutral_external_verification(source_claim)
        generation_method = "LLM_NEUTRALIZED_TARGET_ASSUMPTION"

    return Hypothesis(
        hypothesis_id=candidate_id,
        argument_id=argument_id,
        paragraph_id=paragraph_id,
        text=text,
        relation=proposal.relation,
        status=HypothesisStatus.PENDING,
        confidence=proposal.confidence,
        hypothesis_type=(
            HypothesisType.EVIDENCE_REVISION
            if origin is HypothesisOrigin.ARGUMENT
            else HypothesisType.PARAGRAPH_EVIDENCE_REVISION
        ),
        origin=origin,
        verification_route=verification_route,
        source_claim=source_claim,
        selected_angle=contract.selected_angle,
        verification_query=(
            contract.search_query
            if verification_route is VerificationRoute.EXTERNAL_SEARCH
            else ""
        ),
        evidence_requirement=(proposal.evidence_requirement or "").strip()
        or _default_requirement(),
        expected_revision_effect=contract.expected_revision_effect,
        routing_reason=contract.routing_reason,
        supported_action=supported,
        refuted_action=refuted,
        conflict_action=conflict,
        inconclusive_action=inconclusive,
        generation_method=generation_method,
        internal_diagnostics=(
            ["EXTERNAL_TARGET_ASSUMPTION_NEUTRALIZED"]
            if generation_method == "LLM_NEUTRALIZED_TARGET_ASSUMPTION"
            else []
        ),
        claim_type_hint=claim_type_decision.claim_type,
        rewrite_risk=(
            (proposal.rewrite_risk or "").strip()
            or claim_type_decision.rationale
        ),
        expected_policy_if_inconclusive=expected_policy,
        contract=contract,
    ), contract


def _best_proposal(
    proposals: list[HypothesisProposal],
    *,
    owner_id: str,
    paragraph_id: str,
    argument_id: str,
    origin: HypothesisOrigin,
    fallback_query: str,
    original_content: str,
    session_context: SessionContext | None = None,
) -> tuple[
    list[Hypothesis],
    Counter[str],
    list[HypothesisContract],
    Counter[str],
    list[CandidateIssue],
    list[AtomicCandidate],
]:
    reasons: Counter[str] = Counter()
    normalization_metrics: Counter[str] = Counter()
    issues: list[CandidateIssue] = []
    atomic_candidates: list[AtomicCandidate] = []
    accepted: list[Hypothesis] = []
    contracts: list[HypothesisContract] = []
    seen: set[
        tuple[str, str, str, str, tuple[str, ...], tuple[str, ...]]
    ] = set()
    for proposal_index, proposal in enumerate(proposals or [], start=1):
        candidate_source = _exact_source_claim(
            proposal.source_claim,
            fallback=fallback_query,
            original_content=original_content,
            verification_route=proposal.verification_route,
            verification_intent=" ".join(
                [
                    proposal.text,
                    proposal.verification_question,
                    proposal.verification_query,
                    *proposal.target_fact_atoms,
                ]
            ),
        )
        candidate_id = _hypothesis_id(
            owner_id,
            proposal.relation,
            f"candidate:{proposal_index}:{proposal.text}:{candidate_source}",
        )
        issue, normalized, atom_metrics = normalize_and_atomize_proposal(
            proposal,
            candidate_id=candidate_id,
            paragraph_id=paragraph_id,
            origin=origin,
            source_claim=candidate_source,
            original_content=original_content,
        )
        issues.append(issue)
        normalization_metrics.update(atom_metrics)
        for atomic, normalized_proposal in normalized:
            if atomic is not None:
                atomic_candidates.append(atomic)
            row, contract = _coerce_proposal(
                normalized_proposal,
                owner_id=owner_id,
                paragraph_id=paragraph_id,
                argument_id=argument_id,
                origin=origin,
                fallback_query=candidate_source or fallback_query,
                original_content=original_content,
                session_context=session_context,
                rejection_reasons=reasons,
            )
            if contract is not None:
                contracts.append(contract)
            if row is None:
                if not any(
                    key
                    for key in reasons
                    if key
                    in {
                        "INTERNAL_UNSUPPORTED_NEW_NUMBER",
                        "INTERNAL_COURSE_ATTRIBUTE_CHANGE",
                        "INTERNAL_FACT_CLOSED_NEW_FACT",
                        "PROTECTED_FORM_FIELD",
                    }
                ):
                    reasons["INVALID_OR_EMPTY_PROPOSAL"] += 1
                continue
            key = (
                _norm(row.text),
                row.verification_route.value,
                _source_identity(row.source_claim),
                _norm(row.verification_query),
                tuple(
                    atom.value
                    for atom in (row.contract.problem_atoms if row.contract else [])
                ),
                tuple(row.contract.target_fact_atoms if row.contract else []),
            )
            if key in seen:
                reasons["DUPLICATE_PROPOSAL"] += 1
                continue
            seen.add(key)
            accepted.append(row)
    accepted.sort(
        key=lambda row: (
            row.confidence,
            len(row.verification_query),
            row.hypothesis_id,
        ),
        reverse=True,
    )
    return (
        accepted,
        reasons,
        contracts,
        normalization_metrics,
        issues,
        atomic_candidates,
    )


def propose_hypotheses(
    argument_tree: list[Argument],
    paragraph_list: list[ParagraphRecord],
    llm: HypothesisLlmClient,
    *,
    max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
    session_context: SessionContext | None = None,
) -> HypothesisGenerationOutcome:
    """Generate atomic contracts and expose only deterministically admitted tasks.

    Candidate coverage is diagnostic only. No internal candidate is promoted
    and no rule fallback is fabricated to meet an external-task quota.
    """

    content_rows = content_records(paragraph_list)
    user_prompt = (session_context.user_prompt if session_context is not None else "").strip()
    shared_program_context = _program_context_payload(session_context)
    content_ids = {row.paragraph_id for row in content_rows}
    paragraph_by_id = {row.paragraph_id: row for row in paragraph_list}
    paragraph_by_argument_id = {
        aid: row for row in paragraph_list for aid in row.argument_tree_ids
    }
    missing_owner_ids = [
        row.argument_id
        for row in argument_tree
        if _should_hypothesize(row) and row.argument_id not in paragraph_by_argument_id
    ]
    if missing_owner_ids:
        raise ValueError(
            "argument not owned by any paragraph: " + ",".join(missing_owner_ids)
        )
    target_min, target_max, paragraph_target = target_bounds(paragraph_list)
    # Coverage is a complete classification ledger, never a percentage quota.
    # The former 50% closure and no-action challenge manufactured hypotheses
    # and created additional semantic repair loops, so both switches are
    # intentionally retired.  Unresolved owners receive exactly one recovery.
    enable_coverage_closure = False
    enable_no_action_challenge = False
    # One selected content paragraph owns exactly one primary hypothesis.
    # Claim Type chooses external or document-internal verification later.

    eligible = [
        row
        for row in argument_tree
        if _should_hypothesize(row) and row.paragraph_id in content_ids
    ]
    diagnostics: dict[str, object] = {
        "eligible_argument_count": len(eligible),
        "argument_proposal_attempted_count": len(eligible),
        "argument_proposal_raw_count": 0,
        "argument_proposal_accepted_count": 0,
        "argument_proposal_error_count": 0,
        "argument_candidate_trimmed_count": 0,
        "paragraph_proposal_attempted_count": 0,
        "paragraph_proposal_llm_accepted_count": 0,
        "paragraph_resolution_repair_attempted_count": 0,
        "paragraph_resolution_repair_attempted_ids": [],
        "paragraph_resolution_repair_resolved_count": 0,
        "paragraph_resolution_repair_unresolved_ids": [],
        "no_action_challenge_candidate_count": 0,
        "no_action_challenge_call_count": 0,
        "no_action_challenge_changed_count": 0,
        "coverage_floor_count": 0,
        "coverage_closure_enabled": enable_coverage_closure,
        "coverage_floor_challenge_candidate_count": 0,
        "coverage_floor_challenge_call_count": 0,
        "coverage_floor_challenge_changed_count": 0,
        "external_search_floor_count": 0,
        "external_coverage_closure_candidate_count": 0,
        "external_coverage_closure_call_count": 0,
        "external_coverage_closure_changed_count": 0,
        "coverage_target_met": False,
        "coverage_target_shortfall_count": 0,
        "external_coverage_target_shortfall_count": 0,
        "coverage_floor_contract_met": False,
        "program_context_conflict_candidate_count": 0,
        "paragraph_rule_fallback_count": 0,
        "paragraph_rule_primary_fallback_count": 0,
        "content_paragraph_count": len(content_rows),
        "total_paragraph_count": len(paragraph_list),
        "target_min_count": target_min,
        "target_max_count": target_max,
        "target_count": paragraph_target,
        "target_external_hypothesis_count": 0,
        "target_primary_hypothesis_count": 0,
        "coverage_ledger_target_count": len(content_rows),
        "external_soft_target_min_count": 0,
        "external_soft_target_max_count": 0,
        "external_candidate_promotion_count": 0,
        "external_soft_target_unmet_count": 0,
        "primary_hypothesis_count": 0,
        "primary_external_hypothesis_count": 0,
        "primary_eligible_paragraph_count": len(content_rows),
        "primary_covered_paragraph_count": 0,
        "primary_uncovered_paragraph_count": 0,
        "primary_uncovered_paragraph_ids": [],
        "primary_uncovered_reasons": {},
        "alternative_external_hypothesis_count": 0,
        "generated_internal_hypothesis_count": 0,
        "generated_internal_hypothesis_paragraph_count": 0,
        "proposal_rejection_reason_counts": {},
        "user_prompt_present": bool(user_prompt),
        "user_prompt_length": len(user_prompt),
        "user_prompt_present_count": int(bool(user_prompt)),
        "hypothesis_batch_size": _HYPOTHESIS_BATCH_SIZE,
        "hypothesis_max_concurrency": max(1, max_concurrency),
        "errors": [],
    }
    rejection_reasons: Counter[str] = Counter()
    normalization_metrics: Counter[str] = Counter()
    candidate_issues: list[CandidateIssue] = []
    atomic_candidates: list[AtomicCandidate] = []

    # Parser-owned grids are evaluated once.  These checks neither call the
    # model nor infer an unknown business value: only ISSUE rows may become a
    # deterministic Internal contract; ambiguous course-attribute/support
    # mappings remain explicit UNSUPPORTED diagnostics.
    table_checks_by_paragraph: dict[str, list[TableInternalCheck]] = {
        record.paragraph_id: evaluate_table_internal_checks(record)
        for record in content_rows
        if record.tables
    }
    all_table_checks = [
        check
        for checks in table_checks_by_paragraph.values()
        for check in checks
    ]
    table_cell_coverage_by_paragraph = {
        paragraph_id: table_cell_coverage(checks)
        for paragraph_id, checks in table_checks_by_paragraph.items()
    }
    diagnostics.update(
        {
            "table_internal_check_count": len(all_table_checks),
            "table_internal_check_issue_count": sum(
                check.disposition is TableCheckDisposition.ISSUE
                for check in all_table_checks
            ),
            "table_internal_check_pass_count": sum(
                check.disposition is TableCheckDisposition.PASS
                for check in all_table_checks
            ),
            "table_internal_check_unsupported_count": sum(
                check.disposition is TableCheckDisposition.UNSUPPORTED
                for check in all_table_checks
            ),
            "table_internal_check_cell_coverage_count": sum(
                len(rows) for rows in table_cell_coverage_by_paragraph.values()
            ),
            "table_internal_checks": [check.as_dict() for check in all_table_checks],
        }
    )

    admitted_contracts: list[HypothesisContract] = []

    def propose_argument_from_raw(
        argument: Argument,
        raw: list[HypothesisProposal] | None,
        preset_error: str | None = None,
    ) -> tuple[
        Argument,
        list[Hypothesis],
        str | None,
        int,
        Counter[str],
        list[HypothesisContract],
        Counter[str],
        list[CandidateIssue],
        list[AtomicCandidate],
    ]:
        record = paragraph_by_argument_id.get(argument.argument_id)
        if record is None:
            return (
                argument,
                [],
                "ARGUMENT_OWNER_NOT_FOUND",
                0,
                Counter(),
                [],
                Counter(),
                [],
                [],
            )
        try:
            if raw is None and preset_error is None:
                raw = _invoke_with_user_prompt(
                    llm.propose,
                    argument,
                    record.summary,
                    record.original_content,
                    user_prompt=user_prompt,
                )
            raw = list(raw or [])
            (
                hypotheses,
                reasons,
                contracts,
                atom_metrics,
                issues,
                atomics,
            ) = _best_proposal(
                raw,
                owner_id=argument.argument_id,
                paragraph_id=record.paragraph_id,
                argument_id=argument.argument_id,
                origin=HypothesisOrigin.ARGUMENT,
                fallback_query=argument.source_anchor or argument.source_text,
                original_content=record.original_content,
                session_context=session_context,
            )
            return (
                argument,
                hypotheses,
                preset_error,
                len(raw),
                reasons,
                contracts,
                atom_metrics,
                issues,
                atomics,
            )
        except Exception as exc:  # noqa: BLE001
            return (
                argument,
                [],
                f"{type(exc).__name__}: {exc}",
                0,
                Counter(),
                [],
                Counter(),
                [],
                [],
            )

    argument_candidates: list[tuple[Argument, Hypothesis]] = []
    if eligible:
        batch_method = getattr(llm, "propose_batch", None)
        argument_results: list[
            tuple[
                Argument,
                list[Hypothesis],
                str | None,
                int,
                Counter[str],
                list[HypothesisContract],
                Counter[str],
                list[CandidateIssue],
                list[AtomicCandidate],
            ]
        ] = []
        if callable(batch_method):
            chunks = [
                eligible[index : index + _HYPOTHESIS_BATCH_SIZE]
                for index in range(0, len(eligible), _HYPOTHESIS_BATCH_SIZE)
            ]

            def propose_argument_batch(
                chunk: list[Argument],
            ) -> tuple[
                list[Argument],
                dict[str, list[HypothesisProposal]],
                str | None,
            ]:
                items = []
                for argument in chunk:
                    record = paragraph_by_argument_id[argument.argument_id]
                    items.append(
                        {
                            "owner_id": argument.argument_id,
                            "kind": "argument",
                            "argument_type": argument.argument_type.value,
                            "paragraph_id": record.paragraph_id,
                            "paragraph_summary": record.summary,
                            "source_anchor": (
                                argument.source_anchor
                                or argument.source_text
                                or ""
                            ),
                            "original_content": record.original_content,
                            "user_prompt": user_prompt,
                        }
                    )
                try:
                    return (
                        chunk,
                        dict(
                            _invoke_batch_with_context(
                                batch_method,
                                items,
                                program_context=shared_program_context,
                            )
                            or {}
                        ),
                        None,
                    )
                except Exception as exc:  # noqa: BLE001
                    return chunk, {}, f"{type(exc).__name__}: {exc}"

            workers = min(max(1, max_concurrency), len(chunks))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(copy_context().run, propose_argument_batch, chunk)
                    for chunk in chunks
                ]
                for future in futures:
                    chunk, values, error = future.result()
                    argument_results.extend(
                        propose_argument_from_raw(
                            argument,
                            values.get(argument.argument_id, []),
                            error,
                        )
                        for argument in chunk
                    )
        else:
            workers = min(max(1, max_concurrency), len(eligible))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        copy_context().run,
                        propose_argument_from_raw,
                        argument,
                        None,
                    )
                    for argument in eligible
                ]
                argument_results = [future.result() for future in futures]

        for (
            argument,
            hypotheses,
            error,
            raw_count,
            reasons,
            contracts,
            atom_metrics,
            issues,
            atomics,
        ) in argument_results:
            diagnostics["argument_proposal_raw_count"] = int(
                diagnostics["argument_proposal_raw_count"]
            ) + raw_count
            rejection_reasons.update(reasons)
            admitted_contracts.extend(contracts)
            normalization_metrics.update(atom_metrics)
            candidate_issues.extend(issues)
            atomic_candidates.extend(atomics)
            if error:
                diagnostics["argument_proposal_error_count"] = int(
                    diagnostics["argument_proposal_error_count"]
                ) + 1
                diagnostics["errors"] = [
                    *list(diagnostics["errors"]),
                    {"owner_id": argument.argument_id, "error": error},
                ]
            argument_candidates.extend((argument, hypothesis) for hypothesis in hypotheses)

    # Rank Argument candidates, retaining separate atomic targets.  A mixed
    # paragraph may legitimately own one internal and one external contract.
    grouped_argument_candidates: dict[str, list[tuple[Argument, Hypothesis]]] = {}
    for argument, hypothesis in argument_candidates:
        grouped_argument_candidates.setdefault(hypothesis.paragraph_id, []).append(
            (argument, hypothesis)
        )
    for values in grouped_argument_candidates.values():
        values.sort(
            key=lambda pair: (
                pair[1].confidence,
                pair[0].argument_weight,
                len(pair[1].verification_query),
                pair[1].hypothesis_id,
            ),
            reverse=True,
        )

    # Do not trim valid paragraph candidates to a document-size quota.  The
    # former ``paragraph_target`` projection silently removed later owners and
    # made Search/Rewrite volume depend on a fixed sample cap.  Keep the target
    # only as a diagnostic planning value; every admitted paragraph remains
    # available to downstream routing.

    # Candidate registry: paragraph -> [(owner_key, hypothesis)].
    candidates_by_paragraph: dict[str, list[tuple[str, Hypothesis]]] = {}
    for paragraph_id, values in grouped_argument_candidates.items():
        seen_atomic_targets: set[
            tuple[str, str, str, tuple[str, ...], tuple[str, ...]]
        ] = set()
        retained: list[tuple[str, Hypothesis]] = []
        for argument, hypothesis in values:
            contract = hypothesis.contract
            atomic_key = (
                hypothesis.verification_route.value,
                _source_identity(hypothesis.source_claim),
                _norm(hypothesis.verification_query),
                tuple(
                    atom.value
                    for atom in (contract.problem_atoms if contract else [])
                ),
                tuple(contract.target_fact_atoms if contract else []),
            )
            if atomic_key in seen_atomic_targets:
                diagnostics["argument_candidate_trimmed_count"] = int(
                    diagnostics["argument_candidate_trimmed_count"]
                ) + 1
                continue
            seen_atomic_targets.add(atomic_key)
            retained.append((argument.argument_id, hypothesis))
        candidates_by_paragraph[paragraph_id] = retained
    diagnostics["argument_proposal_accepted_count"] = sum(
        len(values) for values in candidates_by_paragraph.values()
    )

    paragraph_method = getattr(llm, "propose_paragraph", None)

    def propose_paragraph_record(
        record: ParagraphRecord,
        raw_override: list[HypothesisProposal] | None = None,
        preset_error: str | None = None,
    ) -> tuple[
        ParagraphRecord,
        list[Hypothesis],
        bool,
        str | None,
        Counter[str],
        list[HypothesisContract],
        Counter[str],
        list[CandidateIssue],
        list[AtomicCandidate],
    ]:
        hypotheses: list[Hypothesis] = []
        contracts: list[HypothesisContract] = []
        reasons: Counter[str] = Counter()
        atom_metrics: Counter[str] = Counter()
        issues: list[CandidateIssue] = []
        atomics: list[AtomicCandidate] = []
        error: str | None = preset_error
        # Do not decide the verification route from one rule-selected anchor
        # before the paragraph proposal model sees the full paragraph.  That
        # shortcut collapsed externally verifiable facts into local editorial
        # tasks and made coverage look healthy while Search was bypassed.
        if raw_override is not None:
            raw = list(raw_override)
            (
                hypotheses,
                reasons,
                contracts,
                atom_metrics,
                issues,
                atomics,
            ) = _best_proposal(
                raw,
                owner_id=paragraph_owner_key(record.paragraph_id),
                paragraph_id=record.paragraph_id,
                argument_id="",
                origin=HypothesisOrigin.PARAGRAPH,
                fallback_query=(
                    claim_anchors(record.original_content, limit=1)[0]
                    if claim_anchors(record.original_content, limit=1)
                    else record.original_content[:300]
                ),
                original_content=record.original_content,
                session_context=session_context,
            )
        elif callable(paragraph_method):
            try:
                raw = _invoke_with_user_prompt(
                    paragraph_method,
                    record.paragraph_id,
                    record.summary,
                    record.original_content,
                    user_prompt=user_prompt,
                )
                (
                    hypotheses,
                    reasons,
                    contracts,
                    atom_metrics,
                    issues,
                    atomics,
                ) = _best_proposal(
                    raw,
                    owner_id=paragraph_owner_key(record.paragraph_id),
                    paragraph_id=record.paragraph_id,
                    argument_id="",
                    origin=HypothesisOrigin.PARAGRAPH,
                    fallback_query=(
                        claim_anchors(record.original_content, limit=1)[0]
                        if claim_anchors(record.original_content, limit=1)
                        else record.original_content[:300]
                    ),
                    original_content=record.original_content,
                    session_context=session_context,
                )
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        used_llm = bool(hypotheses)
        if not hypotheses:
            explicitly_no_action = any(
                contract.admission_status
                is HypothesisAdmissionStatus.NO_ACTIONABLE_DEFECT
                for contract in contracts
            )
            return (
                record,
                [],
                False,
                None
                if explicitly_no_action and error is None
                else error or "NO_ADMITTED_HYPOTHESIS_CONTRACT",
                reasons,
                contracts,
                atom_metrics,
                issues,
                atomics,
            )
        return (
            record,
            hypotheses,
            used_llm,
            error,
            reasons,
            contracts,
            atom_metrics,
            issues,
            atomics,
        )

    def deterministic_table_internal_candidates(
        record: ParagraphRecord,
    ) -> list[tuple[Hypothesis, HypothesisContract]]:
        """Materialize one Internal contract per closed table defect.

        This deliberately bypasses the general proposal normalizer.  The
        target was already proven against parser-owned row/cell coordinates,
        while the generic normalizer expects a prose sentence and rejects a
        one-character numeric cell as too short.  No UNSUPPORTED table check is
        promoted into a hypothesis.
        """

        table_by_id = {table.table_id: table for table in record.tables}
        admitted: list[tuple[Hypothesis, HypothesisContract]] = []
        for check in table_checks_by_paragraph.get(record.paragraph_id, []):
            if (
                check.disposition is not TableCheckDisposition.ISSUE
                or check.action_type is None
                or not check.problem_atoms
            ):
                continue
            table = table_by_id.get(check.table_id)
            if table is None:
                continue
            # Mutation contracts use an exact parser-owned row as their
            # executable anchor.  A short cell value (for example ``9``) is
            # not unique enough, while an empty cell must never fall back to
            # the entire table.  ``cell_id`` below retains the precise cell
            # that may change inside this immutable row anchor.
            source_claim = check.action_anchor
            if not source_claim or source_claim not in record.original_content:
                # A mutation must always retain an exact source anchor.  Keep
                # the check in diagnostics but never manufacture a contract.
                continue
            hypothesis_id = _hypothesis_id(
                paragraph_owner_key(record.paragraph_id),
                HypothesisRelation.ADVANCE,
                f"table-internal:{check.check_id}",
            )
            target_atom = check.expected_text or check.expected_change
            span = HypothesisTargetSpan(
                span_id=f"{hypothesis_id}:span:1",
                anchor_text=source_claim,
                surrounding_context=(
                    f"table={check.table_id};row={check.row_id};cell={check.cell_id};"
                    f"reason={check.reason_code}"
                ),
                occurrence=max(1, check.target_occurrence),
                target_fact_atoms=[target_atom] if target_atom else [],
                table_id=check.table_id,
                row_id=check.row_id,
                cell_id=check.cell_id,
            )
            contract = HypothesisContract(
                hypothesis_id=hypothesis_id,
                paragraph_id=record.paragraph_id,
                origin=HypothesisOrigin.PARAGRAPH,
                verification_route=HypothesisVerificationRoute.DOCUMENT_INTERNAL,
                problem_atoms=list(check.problem_atoms),
                target_spans=[span],
                selected_angle=f"TABLE_{check.relation_type.value}",
                verification_question=(
                    "依据同一源表的封闭行列关系复核该缺陷，不调用外部事实。"
                ),
                expected_revision_effect=check.expected_change,
                routing_reason=check.explanation,
                target_fact_atoms=[target_atom] if target_atom else [],
                authority_policy=(
                    HypothesisAuthorityPolicy.NO_EXTERNAL_AUTHORITY_REQUIRED
                ),
                admission_status=HypothesisAdmissionStatus.ADMITTED,
                admission_reasons=[
                    "DETERMINISTIC_INTERNAL_CONTRACT",
                    "DETERMINISTIC_TABLE_INTERNAL_CHECK",
                    check.reason_code,
                ],
            )
            arithmetic = (
                check.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT
            )
            claim_type = (
                ClaimType.INTERNAL_ARITHMETIC
                if arithmetic
                else ClaimType.INTERNAL_CONSISTENCY
            )
            policy = (
                RewritePolicy.INTERNAL_CALCULATION_CORRECTION
                if arithmetic
                else RewritePolicy.INTERNAL_CONSISTENCY_CORRECTION
            )
            hypothesis = Hypothesis(
                hypothesis_id=hypothesis_id,
                argument_id="",
                paragraph_id=record.paragraph_id,
                text=check.explanation,
                relation=HypothesisRelation.ADVANCE,
                status=HypothesisStatus.PENDING,
                confidence=1.0,
                hypothesis_type=HypothesisType.PARAGRAPH_EVIDENCE_REVISION,
                origin=HypothesisOrigin.PARAGRAPH,
                verification_route=VerificationRoute.DOCUMENT_INTERNAL,
                source_claim=source_claim,
                selected_angle=contract.selected_angle,
                evidence_requirement=(
                    "仅使用当前源表中已定位的行、列、单元格与可复算关系。"
                ),
                expected_revision_effect=check.expected_change,
                routing_reason=check.explanation,
                supported_action=check.expected_change,
                refuted_action="若源表行列或分组边界变化，则撤回该动作并保留原文。",
                conflict_action="保留原文并输出表内口径无法封闭的诊断。",
                inconclusive_action="保留原文，不填入或替换未知值。",
                internal_diagnostics=[
                    "DETERMINISTIC_TABLE_INTERNAL_CHECK",
                    f"TABLE_CHECK_ID={check.check_id}",
                    f"TABLE_ID={check.table_id}",
                    f"ROW_ID={check.row_id}",
                    f"CELL_ID={check.cell_id}",
                    f"ACTION_TYPE={check.action_type.value}",
                ],
                generation_method="DETERMINISTIC_TABLE_INTERNAL",
                claim_type_hint=claim_type,
                rewrite_risk=(
                    "只允许执行检查记录给出的单元格或完整冗余行动作；"
                    "表格标签序列、其他数值、课程属性和支撑等级均须保持不变。"
                ),
                expected_policy_if_inconclusive=policy,
                contract=contract,
            )
            admitted.append((hypothesis, contract))
        return admitted

    def deterministic_table_diagnostic_candidate(
        record: ParagraphRecord,
    ) -> Hypothesis | None:
        """Aggregate non-executable table findings for user-facing Judgment.

        ``UNSUPPORTED`` means the parser located a real cell/row concern but
        the source does not prove the replacement value.  It must therefore be
        visible to the user without becoming paragraph coverage, an external
        Search task, or an executable Action.  Raw per-cell checks remain in
        diagnostics; this compact item groups them by reason so Judgment input
        does not grow linearly with a large matrix.
        """

        unsupported = [
            check
            for check in table_checks_by_paragraph.get(record.paragraph_id, [])
            if check.disposition is TableCheckDisposition.UNSUPPORTED
        ]
        if not unsupported:
            return None
        grouped: dict[str, list[TableInternalCheck]] = {}
        for check in unsupported:
            grouped.setdefault(check.reason_code, []).append(check)
        reason_labels = {
            "AMBIGUOUS_MULTIPLE_TOTAL_SCOPES": "多个小计/合计的范围不明确",
            "TOTAL_RELATION_CROSSES_ROWS": "合计关系跨行且目标不唯一",
            "NON_TERMINAL_TOTAL_SCOPE": "合计行后仍有数据，可能是分组小计",
            "INSUFFICIENT_TOTAL_COMPONENTS": "合计分项不足，无法封闭复算",
            "SPANNED_TOTAL_CELL": "合计单元格跨列",
            "MISSING_OR_SPANNED_TOTAL_COMPONENT": "合计分项缺失或跨列",
            "NON_NUMERIC_TOTAL_COMPONENT": "合计列含非数值分项",
            "INCOMPATIBLE_TOTAL_UNITS": "合计列单位不兼容",
            "NON_NUMERIC_TOTAL_TARGET": "合计目标不是纯数值",
            "TOTAL_ACTION_ANCHOR_UNLOCATABLE": "合计行无法安全定位",
            "NO_CLOSED_NUMERIC_TOTAL_COLUMN": "没有可封闭复算的数值列",
            "RATIO_WITHOUT_CLOSED_PARTITION": "比例缺少封闭分组或分母口径",
            "DUPLICATE_ROW_SOURCE_UNLOCATABLE": "疑似重复行无法安全定位",
            "REPEATED_CELL_NOT_EXACT_ROW_DUPLICATION": "单元格重复但整行并不重复",
            "COURSE_ATTRIBUTE_VALUE_MISSING": "课程属性为空或缺失",
            "COURSE_ATTRIBUTE_CONFLICT_NO_CLOSED_CORRECTION": "同一课程属性值冲突",
            "SUPPORT_MATRIX_ROW_WITHOUT_LEVEL": "支撑矩阵行缺少H/M/L等级",
            "SUPPORT_MATRIX_LEVEL_NOT_INTERPRETABLE": "支撑矩阵含未知等级符号",
            "SUPPORT_MATRIX_LABEL_CONFLICT_NO_CLOSED_CORRECTION": "同一标签的支撑映射冲突",
        }

        def coordinate(check: TableInternalCheck) -> str:
            table_match = re.search(r":table:(\d+)$", check.table_id)
            row_match = re.search(r":row:(\d+)$", check.row_id)
            cell_match = re.search(r":r(\d+):c(\d+)$", check.cell_id)
            parts = [
                f"表{table_match.group(1)}" if table_match else "",
                (
                    f"行{int(row_match.group(1)) + 1}"
                    if row_match
                    else f"行{int(cell_match.group(1)) + 1}"
                    if cell_match
                    else ""
                ),
                f"列{int(cell_match.group(2)) + 1}" if cell_match else "",
            ]
            return "".join(value for value in parts if value)

        diagnostic_rows: list[str] = []
        for reason_code, checks in grouped.items():
            coordinates = [
                coordinate(check)
                for check in checks
            ]
            coordinates = list(dict.fromkeys(value for value in coordinates if value))
            coordinate_text = "、".join(coordinates[:3])
            if len(coordinates) > 3:
                coordinate_text = f"{coordinate_text}等{len(coordinates)}处"
            explanation = checks[0].explanation
            diagnostic_rows.append(
                f"{reason_labels.get(reason_code, reason_code)}（{len(checks)}处"
                f"{f'；定位={coordinate_text}' if coordinate_text else ''}）："
                f"{explanation}"
            )
        compact_rows: list[str] = []
        for reason_code, checks in grouped.items():
            locations = list(
                dict.fromkeys(filter(None, map(coordinate, checks)))
            )
            location_text = "、".join(locations[:3])
            if len(locations) > 3:
                location_text = f"{location_text}等{len(locations)}处"
            compact_rows.append(
                f"{reason_labels.get(reason_code, reason_code)}{len(checks)}处"
                f"{f'（{location_text}）' if location_text else ''}"
            )
        summary = (
            "表格需人工核对且不能自动改写："
            + "；".join(compact_rows)
            + "。源表未提供唯一正确值或安全删除目标。"
        )
        owner_id = paragraph_owner_key(record.paragraph_id)
        hypothesis_id = _hypothesis_id(
            owner_id,
            HypothesisRelation.ADVANCE,
            f"table-diagnostic:{record.paragraph_id}:{'|'.join(grouped)}",
        )
        contract = HypothesisContract(
            hypothesis_id=hypothesis_id,
            paragraph_id=record.paragraph_id,
            origin=HypothesisOrigin.PARAGRAPH,
            verification_route=HypothesisVerificationRoute.DOCUMENT_INTERNAL,
            problem_atoms=[],
            target_spans=[],
            selected_angle="TABLE_DIAGNOSTIC_ONLY",
            verification_question=(
                "源表是否提供足以确定唯一修订值或删除目标的封闭信息？"
            ),
            expected_revision_effect=(
                "不生成自动改写；在段落诊断中显示需人工核对的表格项目。"
            ),
            routing_reason=summary,
            authority_policy=(
                HypothesisAuthorityPolicy.NO_EXTERNAL_AUTHORITY_REQUIRED
            ),
            admission_status=HypothesisAdmissionStatus.ADMITTED,
            admission_reasons=[
                "DETERMINISTIC_TABLE_DIAGNOSTIC_ONLY",
                "NON_EXECUTABLE_DIAGNOSTIC",
            ],
        )
        return Hypothesis(
            hypothesis_id=hypothesis_id,
            argument_id="",
            paragraph_id=record.paragraph_id,
            text=summary,
            relation=HypothesisRelation.ADVANCE,
            status=HypothesisStatus.PENDING,
            confidence=1.0,
            hypothesis_type=HypothesisType.PARAGRAPH_EVIDENCE_REVISION,
            origin=HypothesisOrigin.PARAGRAPH,
            verification_route=VerificationRoute.DOCUMENT_INTERNAL,
            source_claim="",
            selected_angle=contract.selected_angle,
            evidence_requirement=(
                "仅保留源表定位与不确定性；禁止外部检索补猜表内值。"
            ),
            expected_revision_effect=contract.expected_revision_effect,
            routing_reason=summary,
            supported_action="",
            refuted_action="保留原文。",
            conflict_action="保留原文并提示人工核对。",
            inconclusive_action="保留原文并显示非执行型表格诊断。",
            internal_diagnostics=diagnostic_rows,
            generation_method=TABLE_DIAGNOSTIC_GENERATION_METHOD,
            is_primary=False,
            claim_type_hint=ClaimType.INTERNAL_CONSISTENCY,
            rewrite_risk="禁止从该诊断生成、替换或删除任何正文内容。",
            expected_policy_if_inconclusive=RewritePolicy.NO_OP,
            contract=contract,
        )

    def deterministic_internal_candidate(
        record: ParagraphRecord,
    ) -> list[tuple[Hypothesis, HypothesisContract]]:
        """Create atomic source-proved duplication/arithmetic contracts.

        Judgment has one Action slot per Item.  Keeping two independently
        verifiable defects in one Hypothesis therefore makes one of the
        document edits disappear before Rewrite.  Emit one internal Item per
        closed defect so that ownership stays one Hypothesis -> one Action.
        """

        original = record.original_content
        duplicate = deterministic_duplicate_target(original)
        credit_matches = list(
            re.finditer(r"共\s*(\d+(?:\.\d+)?)\s*学分", original)
        )
        heading_truncation = re.search(
            r"(?m)^#{1,6}\s*[^\n]*?(能力模)\s*$",
            original,
        )
        expected_total = ""
        if len(credit_matches) >= 3:
            component_total = sum(
                float(match.group(1)) for match in credit_matches[:-1]
            )
            stated_total = float(credit_matches[-1].group(1))
            if abs(component_total - stated_total) > 1e-9:
                expected_total = f"{component_total:g}"
        candidates: list[
            tuple[HypothesisProblemAtom, str, str]
        ] = []
        if heading_truncation:
            candidates.append(
                (
                    HypothesisProblemAtom.EXACT_TYPO,
                    "将标题中的残缺词“能力模”修正为“能力模块”",
                    "能力模应为能力模块",
                )
            )
        if duplicate:
            candidates.append(
                (
                    HypothesisProblemAtom.EXACT_DUPLICATION,
                    f"删除完全重复的“{duplicate}”，仅保留一次",
                    duplicate,
                )
            )
        if expected_total:
            stated = credit_matches[-1].group(0)
            candidates.append(
                (
                    HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT,
                    f"按同段分项加总，将段末“{stated}”修正为“共{expected_total}学分”",
                    f"{stated}应为共{expected_total}学分",
                )
            )
        admitted: list[tuple[Hypothesis, HypothesisContract]] = []
        for atom, action, target_atom in candidates:
            source_claim = duplicate if atom is HypothesisProblemAtom.EXACT_DUPLICATION else original
            proposal = HypothesisProposal(
                text=f"{action}。",
                relation=HypothesisRelation.ADVANCE,
                confidence=1.0,
                source_claim=source_claim,
                supported_action=action,
                refuted_action="保留原文并记录内部核验未通过。",
                conflict_action="按原文可复算结果解决冲突。",
                inconclusive_action="保留原文，不引入外部事实。",
                verification_route=HypothesisVerificationRoute.DOCUMENT_INTERNAL,
                problem_atoms=[atom],
                target_fact_atoms=[target_atom],
                normalization_reasons=["DETERMINISTIC_INTERNAL_CONTRACT"],
            )
            hypothesis, contract = _coerce_proposal(
                proposal,
                owner_id=paragraph_owner_key(record.paragraph_id),
                paragraph_id=record.paragraph_id,
                argument_id="",
                origin=HypothesisOrigin.PARAGRAPH,
                fallback_query=original,
                original_content=original,
                session_context=session_context,
                rejection_reasons=rejection_reasons,
            )
            if hypothesis is not None and contract is not None:
                admitted.append((hypothesis, contract))
        return admitted

    def deterministic_program_context_candidate(
        record: ParagraphRecord,
    ) -> tuple[Hypothesis, HypothesisContract] | None:
        """Route an explicit source/target context mismatch to Search.

        ProgramContext comes from the API request, but it is not evidence that
        an old region can be mechanically replaced.  The deterministic part is
        limited to locating the mismatch; Search must still establish the
        target-region facts that Judgment may authorize for Rewrite.
        """

        details = _program_context_conflict_details(record, session_context)
        detail = next(
            (
                row
                for row in details
                if row.get("field") == "employment_region"
                and row.get("expected")
                and row.get("observed")
                and row.get("source_excerpt")
            ),
            None,
        )
        if detail is None:
            return None
        program = session_context.program_context if session_context else None
        major = str(program.major_name or "当前专业") if program else "当前专业"
        expected = detail["expected"]
        observed = detail["observed"]
        excerpt = detail["source_excerpt"]
        capability_target = f"{expected}{major}的产业场景、岗位任务与能力要求"
        question = (
            f"{expected}面向{major}的现行产业政策、规划或权威岗位资料，明确提出哪些"
            "可写入人才培养方案的产业场景、岗位任务和能力要求？"
        )
        action = (
            f"仅依据准入证据，将“{excerpt}”改写为适用于{expected}{major}的具体能力或"
            "产业场景表述；不得把地区名称机械替换为未核验事实。"
        )
        proposal = HypothesisProposal(
            text=(
                f"原文面向{observed}的地区适配表述与接口目标地区{expected}不一致，"
                "需要检索目标地区的可写岗位或产业事实。"
            ),
            relation=HypothesisRelation.ADVANCE,
            confidence=1.0,
            source_claim=excerpt,
            verification_query=question,
            evidence_requirement=(
                f"{expected}主管部门、权威行业机构或可信企业公开资料中，与{major}"
                "岗位能力或产业应用直接相关的可追溯事实。"
            ),
            supported_action=action,
            refuted_action="保留原文事实，不机械替换地区。",
            conflict_action="并列说明不同地区适用边界，只写入各自证据直接支持的事实。",
            inconclusive_action="保留原文并在诊断中说明目标地区证据不足。",
            verification_route=HypothesisVerificationRoute.EXTERNAL_VERIFICATION,
            problem_atoms=[HypothesisProblemAtom.POSSIBLE_SCOPE_MISMATCH],
            verification_question=question,
            target_fact_atoms=[capability_target],
            required_scope=HypothesisScope(
                professional_field=major,
                region=expected,
                document_type="目标专业相关产业政策、规划或权威岗位资料",
            ),
            normalization_reasons=["PROGRAM_CONTEXT_MISMATCH_TO_EXTERNAL_SEARCH"],
        )
        return _coerce_proposal(
            proposal,
            owner_id=paragraph_owner_key(record.paragraph_id),
            paragraph_id=record.paragraph_id,
            argument_id="",
            origin=HypothesisOrigin.PARAGRAPH,
            fallback_query=excerpt,
            original_content=record.original_content,
            session_context=session_context,
            rejection_reasons=rejection_reasons,
        )

    def deterministic_explicit_external_candidate(
        record: ParagraphRecord,
    ) -> tuple[Hypothesis | None, HypothesisContract | None] | None:
        """Route explicit enterprise and teaching-resource facts to Search.

        This function detects retrieval capability, not the answer.  A named
        organization's claimed cooperation and a document's externally defined
        resource categories are inherently open-world facts; Qwen need not
        rediscover that routing decision on every run.
        """

        original = record.original_content or ""
        source_claim = ""
        question = ""
        action = ""
        requirement = ""
        if re.search(r"<table\b", original, re.I):
            for raw_row in _HTML_ROW_CAPTURE_RE.findall(original):
                cells = [
                    re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", value)).strip()
                    for value in _HTML_CELL_CAPTURE_RE.findall(raw_row)
                ]
                organization = next(
                    (
                        value
                        for value in cells
                        if re.search(
                            r"(?:股份有限公司|有限责任公司|有限公司|集团公司)$",
                            value,
                        )
                    ),
                    "",
                )
                relation = next(
                    (
                        value
                        for value in cells
                        if value != organization
                        and 6 <= len(_norm(value)) <= 180
                        and re.search(
                            r"(?:合作|共建|联合|驻校|培训|实训|项目|岗位实践)",
                            value,
                        )
                    ),
                    "",
                )
                if organization and relation:
                    source_claim = relation
                    question = f"核验{organization}是否实际开展以下事项：{relation}？"
                    action = (
                        f"仅将权威公开资料确认的{organization}合作事项写入“{relation}”，"
                        "删除或收窄未获证据支持的事项。"
                    )
                    requirement = (
                        f"{organization}官网、主管部门、学校或其他可追溯一手资料中，"
                        "能够确认具体合作事项的公开信息。"
                    )
                    break
        if not source_claim and re.search(r"(?:教师|师资|教学团队|专业带头人)", original):
            normative_clauses = [
                value.strip(" \t\r\n，,；;。")
                for value in re.split(r"[；;。\n]+", original)
                if re.search(
                    r"(?:每年|每\d+年|至少|不少于|不低于|应当|必须|须).{0,80}\d|"
                    r"\d.{0,80}(?:每年|至少|不少于|不低于)",
                    value,
                )
            ]
            if normative_clauses:
                source_claim = max(
                    normative_clauses,
                    key=lambda value: (
                        len(_number_atoms(value)),
                        len(_norm(value)),
                    ),
                )
                question = (
                    f"现行职业教育主管部门文件、专业教学标准或教师企业实践规定对"
                    f"“{source_claim}”中的周期、时长、资格和适用条件如何规定？"
                )
                action = (
                    f"依据准入证据校准“{source_claim}”中的周期、时长或适用条件；"
                    "证据支持原文时保留原值并补充必要依据。"
                )
                requirement = (
                    "职业教育主管部门、现行专业教学标准或教师企业实践管理文件中"
                    "可直接核验的具体要求。"
                )
        if not source_claim and re.search(r"(?:图书|文献|教材)", original):
            anchors = [
                value
                for value in claim_anchors(original, limit=10)
                if re.search(r"(?:图书|文献|教材)", value)
                and re.search(r"(?:包括|配备|选用|配置)", value)
            ]
            if anchors:
                source_claim = max(anchors, key=lambda value: len(_norm(value)))
                program = session_context.program_context if session_context else None
                major = str(program.major_name or "当前专业") if program else "当前专业"
                question = (
                    f"现行职业教育专业教学标准对{major}的图书文献、政策法规、行业标准、"
                    "技术规范和技术资料配备有哪些可直接写入正文的具体类别或要求？"
                )
                action = (
                    f"依据准入证据，把“{source_claim}”中的资源类别更新或补充为与{major}"
                    "直接相关的具体内容，保留原文未被证据否定的合理要求。"
                )
                requirement = (
                    f"教育主管部门、{major}专业教学标准或权威行业资料中关于教学资源"
                    "配备的现行具体要求。"
                )
        if not source_claim:
            return None
        proposal = HypothesisProposal(
            text=f"“{source_claim}”包含可由外部一手资料核验并形成正文增量的具体事实。",
            relation=HypothesisRelation.ADVANCE,
            confidence=0.98,
            source_claim=source_claim,
            verification_query=question,
            evidence_requirement=requirement,
            supported_action=action,
            refuted_action="保留原文中未被证据否定的内容，不编造外部事实。",
            conflict_action="按来源、主体或适用范围区分表述。",
            inconclusive_action="保留原文并输出证据不足的诊断。",
            verification_route=HypothesisVerificationRoute.EXTERNAL_VERIFICATION,
            problem_atoms=[HypothesisProblemAtom.UNSUPPORTED_EXTERNAL_ASSERTION],
            verification_question=question,
            target_fact_atoms=[source_claim],
            normalization_reasons=["EXPLICIT_OPEN_WORLD_FACT_TO_EXTERNAL_SEARCH"],
        )
        return _coerce_proposal(
            proposal,
            owner_id=paragraph_owner_key(record.paragraph_id),
            paragraph_id=record.paragraph_id,
            argument_id="",
            origin=HypothesisOrigin.PARAGRAPH,
            fallback_query=source_claim,
            original_content=original,
            session_context=session_context,
            rejection_reasons=rejection_reasons,
        )

    deterministic_internal_ids: set[str] = set()
    for record in content_rows:
        deterministic_candidates = [
            *deterministic_internal_candidate(record),
            *deterministic_table_internal_candidates(record),
        ]
        if not deterministic_candidates:
            continue
        admitted_contracts.extend(
            contract for _, contract in deterministic_candidates
        )
        candidates_by_paragraph[record.paragraph_id] = [
            (paragraph_owner_key(record.paragraph_id), hypothesis)
            for hypothesis, _ in deterministic_candidates
        ]
        deterministic_internal_ids.add(record.paragraph_id)
    diagnostics["deterministic_internal_contract_count"] = len(
        deterministic_internal_ids
    )
    diagnostics["deterministic_table_internal_contract_count"] = sum(
        hypothesis.generation_method == "DETERMINISTIC_TABLE_INTERNAL"
        for rows in candidates_by_paragraph.values()
        for _owner_id, hypothesis in rows
    )

    deterministic_context_ids: set[str] = set()
    if os.environ.get(
        "HYPOARGUS_DETERMINISTIC_PROGRAM_CONTEXT_PREFILL", "0"
    ).strip().casefold() in {"1", "true", "yes", "on"}:
        for record in content_rows:
            if record.paragraph_id in deterministic_internal_ids:
                continue
            context_candidate = deterministic_program_context_candidate(record)
            if context_candidate is None or context_candidate[0] is None:
                continue
            hypothesis, contract = context_candidate
            admitted_contracts.append(contract)
            candidates_by_paragraph[record.paragraph_id] = [
                (paragraph_owner_key(record.paragraph_id), hypothesis)
            ]
            deterministic_context_ids.add(record.paragraph_id)
    # Legacy deterministic external prefill used keyword branches for teacher,
    # enterprise and teaching-resource paragraphs.  It pre-empted the model's
    # semantic reasoning and could turn "教材选用" into a "图书配备" query.
    # Keep it only as an explicit rollback switch; the production default lets
    # the six-angle Hypothesis model understand the paragraph first.
    deterministic_explicit_external_ids: set[str] = set()
    if os.environ.get(
        "HYPOARGUS_DETERMINISTIC_EXTERNAL_PREFILL", "0"
    ).strip().casefold() in {"1", "true", "yes", "on"}:
        for record in content_rows:
            if (
                record.paragraph_id in deterministic_internal_ids
                or record.paragraph_id in deterministic_context_ids
            ):
                continue
            explicit_candidate = deterministic_explicit_external_candidate(record)
            if (
                explicit_candidate is None
                or explicit_candidate[0] is None
                or explicit_candidate[1] is None
            ):
                continue
            hypothesis, contract = explicit_candidate
            candidates_by_paragraph[record.paragraph_id] = [
                (paragraph_owner_key(record.paragraph_id), hypothesis)
            ]
            admitted_contracts.append(contract)
            deterministic_explicit_external_ids.add(record.paragraph_id)
    diagnostics["deterministic_program_context_contract_count"] = len(
        deterministic_context_ids
    )
    diagnostics["deterministic_explicit_external_contract_count"] = len(
        deterministic_explicit_external_ids
    )

    # Paragraph proposals run once for each remaining content paragraph even
    # when a closed internal contract exists.  A table/paragraph can contain a
    # source-proved internal defect and a separate externally verifiable fact;
    # skipping it here made the MIXED ledger state unreachable and silently
    # dropped Search work.
    uncovered = [
        record
        for record in content_rows
        if record.paragraph_id not in deterministic_context_ids
        and record.paragraph_id not in deterministic_explicit_external_ids
    ]
    if uncovered:
        batch_method = getattr(llm, "propose_batch", None)
        if callable(batch_method):
            chunks = [
                uncovered[index : index + _HYPOTHESIS_BATCH_SIZE]
                for index in range(0, len(uncovered), _HYPOTHESIS_BATCH_SIZE)
            ]

            def propose_paragraph_batch(
                chunk: list[ParagraphRecord],
                *,
                resolution_repair: bool = False,
                no_action_challenge: bool = False,
                external_coverage_closure: bool = False,
            ) -> tuple[
                list[ParagraphRecord],
                dict[str, list[HypothesisProposal]],
                str | None,
            ]:
                items = [
                    {
                        "owner_id": paragraph_owner_key(record.paragraph_id),
                        "kind": "paragraph",
                        "argument_type": "",
                        "paragraph_id": record.paragraph_id,
                        "paragraph_summary": record.summary,
                        "source_anchor": "",
                        "original_content": record.original_content,
                        "table_context": table_context_json(record),
                        "user_prompt": user_prompt,
                        "program_context_conflicts": ",".join(
                            _program_context_conflict_fields(record, session_context)
                        ),
                        "program_context_conflict_details": json.dumps(
                            _program_context_conflict_details(record, session_context),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        "resolution_repair": "true" if resolution_repair else "false",
                        "no_action_challenge": (
                            "true" if no_action_challenge else "false"
                        ),
                        "external_coverage_closure": (
                            "true" if external_coverage_closure else "false"
                        ),
                        "skip_unresolved_owner_repair": (
                            "true"
                            if (
                                resolution_repair
                                or no_action_challenge
                                or external_coverage_closure
                            )
                            else "false"
                        ),
                    }
                    for record in chunk
                ]
                try:
                    return (
                        chunk,
                        dict(
                            _invoke_batch_with_context(
                                batch_method,
                                items,
                                program_context=shared_program_context,
                            )
                            or {}
                        ),
                        None,
                    )
                except Exception as exc:  # noqa: BLE001
                    return chunk, {}, f"{type(exc).__name__}: {exc}"

            workers = min(max(1, max_concurrency), len(chunks))
            results = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(copy_context().run, propose_paragraph_batch, chunk)
                    for chunk in chunks
                ]
                for future in futures:
                    chunk, values, error = future.result()
                    results.extend(
                        propose_paragraph_record(
                            record,
                            values.get(
                                paragraph_owner_key(record.paragraph_id),
                                [],
                            ),
                            error,
                        )
                        for record in chunk
                    )
        else:
            workers = min(max(1, max_concurrency), len(uncovered))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        copy_context().run,
                        propose_paragraph_record,
                        record,
                    )
                    for record in uncovered
                ]
                results = [future.result() for future in futures]
        paragraph_candidate_ids: set[str] = set()

        def consume_paragraph_results(
            paragraph_results: list[tuple],
            *,
            count_primary_attempt: bool,
        ) -> None:
            for (
                record,
                hypotheses,
                used_llm,
                error,
                reasons,
                contracts,
                atom_metrics,
                issues,
                atomics,
            ) in paragraph_results:
                if count_primary_attempt:
                    diagnostics["paragraph_proposal_attempted_count"] = int(
                        diagnostics["paragraph_proposal_attempted_count"]
                    ) + 1
                if issues:
                    paragraph_candidate_ids.add(record.paragraph_id)
                rejection_reasons.update(reasons)
                admitted_contracts.extend(contracts)
                normalization_metrics.update(atom_metrics)
                candidate_issues.extend(issues)
                atomic_candidates.extend(atomics)
                if error:
                    diagnostics["errors"] = [
                        *list(diagnostics["errors"]),
                        {
                            "owner_id": paragraph_owner_key(record.paragraph_id),
                            "error": error,
                        },
                    ]
                if not hypotheses:
                    continue
                if used_llm:
                    diagnostics["paragraph_proposal_llm_accepted_count"] = int(
                        diagnostics["paragraph_proposal_llm_accepted_count"]
                    ) + 1
                existing = candidates_by_paragraph.setdefault(record.paragraph_id, [])
                existing_keys = {
                    (
                        row.verification_route.value,
                        _source_identity(row.source_claim),
                        _norm(row.verification_query),
                        tuple(
                            atom.value
                            for atom in (
                                row.contract.problem_atoms if row.contract else []
                            )
                        ),
                        tuple(row.contract.target_fact_atoms if row.contract else []),
                    )
                    for _, row in existing
                }
                for hypothesis in hypotheses:
                    atomic_key = (
                        hypothesis.verification_route.value,
                        _source_identity(hypothesis.source_claim),
                        _norm(hypothesis.verification_query),
                        tuple(
                            atom.value
                            for atom in (
                                hypothesis.contract.problem_atoms
                                if hypothesis.contract
                                else []
                            )
                        ),
                        tuple(
                            hypothesis.contract.target_fact_atoms
                            if hypothesis.contract
                            else []
                        ),
                    )
                    if atomic_key in existing_keys:
                        continue
                    existing.append(
                        (paragraph_owner_key(record.paragraph_id), hypothesis)
                    )
                    existing_keys.add(atomic_key)

        consume_paragraph_results(results, count_primary_attempt=True)

        if callable(batch_method):
            actionable_paragraph_ids = {
                contract.paragraph_id
                for contract in admitted_contracts
                if contract.admission_status
                in {
                    HypothesisAdmissionStatus.ADMITTED,
                    HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
                }
            }
            external_actionable_paragraph_ids = {
                contract.paragraph_id
                for contract in admitted_contracts
                if contract.admission_status is HypothesisAdmissionStatus.ADMITTED
                and contract.verification_route
                is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
            }
            context_conflicts = {
                record.paragraph_id: _program_context_conflict_fields(
                    record,
                    session_context,
                )
                for record in content_rows
                if record.paragraph_id not in external_actionable_paragraph_ids
            }
            challenge_rows = sorted(
                (
                    record
                    for record in content_rows
                    if record.paragraph_id not in external_actionable_paragraph_ids
                    and record.paragraph_id not in actionable_paragraph_ids
                    and (
                        paragraph_verifiability_score(record.original_content) >= 3
                        or bool(context_conflicts.get(record.paragraph_id))
                    )
                ),
                key=lambda record: (
                    -paragraph_verifiability_score(record.original_content),
                    record.paragraph_id,
                ),
            )[:18] if enable_no_action_challenge else []
            diagnostics["program_context_conflict_candidate_count"] = sum(
                bool(values) for values in context_conflicts.values()
            )
            diagnostics["no_action_challenge_candidate_count"] = len(challenge_rows)
            if challenge_rows:
                challenge_chunks = [
                    challenge_rows[index : index + _HYPOTHESIS_BATCH_SIZE]
                    for index in range(
                        0,
                        len(challenge_rows),
                        _HYPOTHESIS_BATCH_SIZE,
                    )
                ]
                diagnostics["no_action_challenge_call_count"] = len(
                    challenge_chunks
                )
                challenge_results = []
                workers = min(max(1, max_concurrency), len(challenge_chunks))
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(
                            copy_context().run,
                            propose_paragraph_batch,
                            chunk,
                            no_action_challenge=True,
                        )
                        for chunk in challenge_chunks
                    ]
                    for future in futures:
                        chunk, values, error = future.result()
                        challenge_results.extend(
                            propose_paragraph_record(
                                record,
                                values.get(
                                    paragraph_owner_key(record.paragraph_id),
                                    [],
                                ),
                                error,
                            )
                            for record in chunk
                        )
                consume_paragraph_results(
                    challenge_results,
                    count_primary_attempt=False,
                )
                diagnostics["no_action_challenge_changed_count"] = sum(
                    bool(candidates_by_paragraph.get(record.paragraph_id))
                    for record in challenge_rows
                )

            resolved_paragraph_ids = {
                contract.paragraph_id
                for contract in admitted_contracts
                if contract.admission_status
                in {
                    HypothesisAdmissionStatus.ADMITTED,
                    HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
                    HypothesisAdmissionStatus.NO_ACTIONABLE_DEFECT,
                }
            }
            semantic_unresolved = [
                record
                for record in content_rows
                if record.paragraph_id not in resolved_paragraph_ids
            ]
            # Every unresolved owner gets one and only one explicit recovery,
            # irrespective of document size.  This closes omissions and
            # post-admission rejection without reviving percentage quotas.
            run_resolution_repair = bool(semantic_unresolved)
            diagnostics["paragraph_resolution_repair_attempted_count"] = (
                len(semantic_unresolved) if run_resolution_repair else 0
            )
            diagnostics["paragraph_resolution_repair_attempted_ids"] = [
                record.paragraph_id for record in semantic_unresolved
            ] if run_resolution_repair else []
            if semantic_unresolved and run_resolution_repair:
                repair_chunks = [
                    semantic_unresolved[index : index + _HYPOTHESIS_BATCH_SIZE]
                    for index in range(0, len(semantic_unresolved), _HYPOTHESIS_BATCH_SIZE)
                ]
                repair_results = []
                workers = min(max(1, max_concurrency), len(repair_chunks))
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(
                            copy_context().run,
                            propose_paragraph_batch,
                            chunk,
                            resolution_repair=True,
                        )
                        for chunk in repair_chunks
                    ]
                    for future in futures:
                        chunk, values, error = future.result()
                        repair_results.extend(
                            propose_paragraph_record(
                                record,
                                values.get(
                                    paragraph_owner_key(record.paragraph_id),
                                    [],
                                ),
                                error,
                            )
                            for record in chunk
                        )
                consume_paragraph_results(
                    repair_results,
                    count_primary_attempt=False,
                )
                repaired_resolution_ids = {
                    contract.paragraph_id
                    for contract in admitted_contracts
                    if contract.admission_status
                    in {
                        HypothesisAdmissionStatus.ADMITTED,
                        HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
                        HypothesisAdmissionStatus.NO_ACTIONABLE_DEFECT,
                    }
                }
                still_unresolved = [
                    record.paragraph_id
                    for record in semantic_unresolved
                    if record.paragraph_id not in repaired_resolution_ids
                ]
                diagnostics["paragraph_resolution_repair_resolved_count"] = (
                    len(semantic_unresolved) - len(still_unresolved)
                )
                diagnostics["paragraph_resolution_repair_unresolved_ids"] = (
                    still_unresolved
                )
            elif semantic_unresolved:
                diagnostics["paragraph_resolution_repair_unresolved_ids"] = [
                    record.paragraph_id for record in semantic_unresolved
                ]

            # Legacy percentage-closure diagnostics remain as zero-valued
            # compatibility fields.  They no longer control generation.
            diagnostics["external_search_floor_count"] = 0
            diagnostics["coverage_target_met"] = False
            diagnostics["coverage_target_shortfall_count"] = 0
            diagnostics["external_coverage_target_shortfall_count"] = 0
            diagnostics["coverage_floor_contract_met"] = True

    # Attach parser-owned table coordinates after all primary/recovery
    # Exact duplicate model proposals may enter through more than one owner
    # seam.  Collapse only fully identical contracts; different authoritative
    # verification questions/search queries must remain independent tasks.
    admitted_contracts = _deduplicate_contracts(admitted_contracts)

    # proposals have been admitted.  The same contract object is also held by
    # each Hypothesis, but enrich both collections explicitly so that callers
    # using either view observe identical provenance.
    for contract in admitted_contracts:
        record = paragraph_by_id.get(contract.paragraph_id)
        if record is not None:
            enrich_contract_table_targets(contract, record)
    for rows in candidates_by_paragraph.values():
        for _owner_key, hypothesis in rows:
            record = paragraph_by_id.get(hypothesis.paragraph_id)
            if record is not None and hypothesis.contract is not None:
                enrich_contract_table_targets(hypothesis.contract, record)

    updates: dict[str, list[Hypothesis]] = {
        row.argument_id: [] for row in eligible
    }
    seen_hypothesis_ids: set[str] = set()
    for paragraph_id in sorted(candidates_by_paragraph):
        for owner_key, hypothesis in candidates_by_paragraph[paragraph_id]:
            if hypothesis.hypothesis_id in seen_hypothesis_ids:
                continue
            seen_hypothesis_ids.add(hypothesis.hypothesis_id)
            updates.setdefault(owner_key, []).append(hypothesis)

    # Admission quality, never a quota, decides whether Search receives a task.
    diagnostics["external_candidate_promotion_count"] = 0

    external_rows = [
        hypothesis
        for rows in updates.values()
        for hypothesis in rows
        if hypothesis.verification_route is VerificationRoute.EXTERNAL_SEARCH
    ]
    all_rows = [
        hypothesis for rows in updates.values() for hypothesis in rows
    ]
    internal_rows = [
        hypothesis
        for hypothesis in all_rows
        if hypothesis.verification_route is VerificationRoute.DOCUMENT_INTERNAL
    ]
    covered = {row.paragraph_id for row in all_rows}
    diagnostics["generated_external_hypothesis_count"] = len(external_rows)
    diagnostics["target_external_hypothesis_count"] = len(external_rows)
    diagnostics["external_hypotheses_per_eligible_paragraph"] = (
        len(external_rows) / len(content_rows) if content_rows else 0.0
    )
    diagnostics["external_contract_count"] = len(external_rows)
    diagnostics["external_soft_target_unmet_count"] = 0
    diagnostics["generated_external_hypothesis_paragraph_count"] = len(
        {row.paragraph_id for row in external_rows}
    )
    diagnostics["generated_internal_hypothesis_count"] = len(internal_rows)
    diagnostics["executable_internal_hypothesis_count"] = len(internal_rows)
    diagnostics["executable_external_hypothesis_count"] = len(external_rows)
    diagnostics["generated_internal_hypothesis_paragraph_count"] = len(
        {row.paragraph_id for row in internal_rows}
    )
    diagnostics["primary_hypothesis_count"] = len(all_rows)
    diagnostics["primary_external_hypothesis_count"] = len(external_rows)
    diagnostics["primary_covered_paragraph_count"] = len(covered)
    uncovered_ids = sorted(content_ids - covered)
    diagnostics["primary_uncovered_paragraph_count"] = len(uncovered_ids)
    diagnostics["primary_uncovered_paragraph_ids"] = uncovered_ids
    diagnostics["alternative_external_hypothesis_count"] = 0
    diagnostics["proposal_rejection_reason_counts"] = dict(rejection_reasons)
    diagnostics.update(summarize_step1_contracts(admitted_contracts))

    normalization_names = (
        "proposal_candidate_count",
        "atomic_candidate_count",
        "relation_preserved_candidate_count",
        "relation_lost_candidate_count",
        "keyword_only_candidate_count",
        "internal_candidate_count",
        "external_candidate_count",
        "multi_intent_candidate_count",
        "multi_intent_split_success_count",
        "multi_intent_split_failure_count",
        "internal_atomic_candidate_count",
        "external_atomic_candidate_count",
        "no_actionable_candidate_count",
        "invalid_atomic_candidate_count",
        "raw_query_rejection_count",
        "html_query_rejection_count",
        "writing_instruction_query_rejection_count",
        "predecided_answer_rejection_count",
        "relation_false_split_rejection_count",
    )
    for name in normalization_names:
        diagnostics[name] = int(normalization_metrics.get(name, 0))
    # Kept as an explicit alias for trace consumers introduced by Step 1.1.
    diagnostics["atomic_candidate_created_count"] = diagnostics[
        "atomic_candidate_count"
    ]
    diagnostics["candidate_count"] = diagnostics["proposal_candidate_count"]
    diagnostics["invalid_candidate_count"] = diagnostics[
        "invalid_atomic_candidate_count"
    ]

    contracts_by_paragraph: dict[str, list[HypothesisContract]] = {}
    for contract in admitted_contracts:
        contracts_by_paragraph.setdefault(contract.paragraph_id, []).append(contract)
    proposal_paragraph_ids = {issue.paragraph_id for issue in candidate_issues}
    executable_contract_ids = {
        row.contract.hypothesis_id
        for row in all_rows
        if row.contract is not None
    }
    admitted_actionable_contract_ids = {
        contract.hypothesis_id
        for contract in admitted_contracts
        if contract.admission_status
        in {
            HypothesisAdmissionStatus.ADMITTED,
            HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
        }
    }
    admitted_without_executable_ids = sorted(
        admitted_actionable_contract_ids - executable_contract_ids
    )
    diagnostics["admitted_without_executable_hypothesis_count"] = len(
        admitted_without_executable_ids
    )
    diagnostics["admitted_without_executable_hypothesis_ids"] = (
        admitted_without_executable_ids
    )
    paragraph_resolution: dict[str, str] = {}
    paragraph_metric_counts: Counter[str] = Counter()
    unresolved_ids: list[str] = []
    for paragraph_id in sorted(content_ids):
        rows = contracts_by_paragraph.get(paragraph_id, [])
        has_internal = any(
            row.verification_route is HypothesisVerificationRoute.DOCUMENT_INTERNAL
            and row.admission_status
            in {
                HypothesisAdmissionStatus.ADMITTED,
                HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
            }
            for row in rows
        )
        has_external = any(
            row.verification_route is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
            and row.admission_status is HypothesisAdmissionStatus.ADMITTED
            for row in rows
        )
        has_no_action = any(
            row.verification_route is HypothesisVerificationRoute.NO_ACTIONABLE_DEFECT
            or row.admission_status is HypothesisAdmissionStatus.NO_ACTIONABLE_DEFECT
            for row in rows
        )
        has_invalid = any(
            row.verification_route is HypothesisVerificationRoute.INVALID_HYPOTHESIS
            or "INVALID_UNRECOVERABLE_PROPOSAL" in row.admission_reasons
            for row in rows
        )
        if has_internal:
            paragraph_metric_counts["paragraph_with_internal_contract_count"] += 1
        if has_external:
            paragraph_metric_counts["paragraph_with_external_contract_count"] += 1
        if has_internal and has_external:
            status = "HAS_MIXED_CONTRACTS"
            paragraph_metric_counts["paragraph_with_mixed_contract_count"] += 1
        elif has_external:
            status = "HAS_EXTERNAL_CONTRACT"
        elif has_internal:
            status = "HAS_INTERNAL_CONTRACT"
        elif has_no_action:
            status = "NO_ACTIONABLE_DEFECT"
            paragraph_metric_counts["paragraph_no_actionable_count"] += 1
        elif has_invalid or paragraph_id in proposal_paragraph_ids:
            status = "INVALID_UNRECOVERABLE_PROPOSAL"
            paragraph_metric_counts["paragraph_invalid_count"] += 1
            unresolved_ids.append(paragraph_id)
        else:
            status = "NO_CANDIDATE"
            paragraph_metric_counts["paragraph_no_candidate_count"] += 1
            unresolved_ids.append(paragraph_id)
        paragraph_resolution[paragraph_id] = status
    for name in (
        "paragraph_with_internal_contract_count",
        "paragraph_with_external_contract_count",
        "paragraph_with_mixed_contract_count",
        "paragraph_no_candidate_count",
        "paragraph_no_actionable_count",
        "paragraph_invalid_count",
        "paragraph_unclassified_count",
    ):
        diagnostics[name] = int(paragraph_metric_counts.get(name, 0))
    diagnostics["paragraph_no_actionable_defect_count"] = diagnostics[
        "paragraph_no_actionable_count"
    ]
    diagnostics["paragraph_invalid_unrecoverable_count"] = diagnostics[
        "paragraph_invalid_count"
    ]
    diagnostics["paragraph_explicitly_resolved_count"] = (
        len(content_ids) - len(unresolved_ids)
    )
    diagnostics["paragraph_unresolved_count"] = len(unresolved_ids)
    diagnostics["paragraph_unresolved_ids"] = unresolved_ids
    diagnostics["paragraph_resolution_reasons"] = paragraph_resolution
    diagnostics["primary_uncovered_reasons"] = {
        paragraph_id: paragraph_resolution[paragraph_id]
        for paragraph_id in uncovered_ids
    }

    repair_attempted_ids = set(
        diagnostics.get("paragraph_resolution_repair_attempted_ids") or []
    )
    coverage_ledger: list[HypothesisCoverageEntry] = []

    def classify_ledger_contracts(
        rows: list[HypothesisContract],
    ) -> tuple[HypothesisCoverageStatus, str, list[str]] | None:
        internal_ids = [
            row.hypothesis_id
            for row in rows
            if row.verification_route
            is HypothesisVerificationRoute.DOCUMENT_INTERNAL
            and row.admission_status
            in {
                HypothesisAdmissionStatus.ADMITTED,
                HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
            }
        ]
        external_ids = [
            row.hypothesis_id
            for row in rows
            if row.verification_route
            is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
            and row.admission_status is HypothesisAdmissionStatus.ADMITTED
        ]
        pass_rows = [
            row
            for row in rows
            if row.admission_status
            is HypothesisAdmissionStatus.NO_ACTIONABLE_DEFECT
        ]
        if internal_ids and external_ids:
            ledger_status = HypothesisCoverageStatus.MIXED
            ledger_reason = "已建立文内核验与外部核验合同。"
            contract_ids = [*internal_ids, *external_ids]
        elif external_ids:
            ledger_status = HypothesisCoverageStatus.EXTERNAL
            ledger_reason = "已建立外部证据核验合同。"
            contract_ids = external_ids
        elif internal_ids:
            ledger_status = HypothesisCoverageStatus.INTERNAL
            ledger_reason = "已建立文档内部核验合同。"
            contract_ids = internal_ids
        elif pass_rows:
            ledger_status = HypothesisCoverageStatus.PASS
            ledger_reason = next(
                (
                    row.routing_reason.strip()
                    for row in pass_rows
                    if row.routing_reason.strip()
                ),
                "",
            )
            contract_ids = [row.hypothesis_id for row in pass_rows]
        else:
            return None
        if not ledger_reason:
            # Defensive only: admission rejects reasonless PASS, so production
            # should never enter this branch.
            return None
        return ledger_status, ledger_reason, list(dict.fromkeys(contract_ids))

    coverage_target_count = 0
    inherited_coverage_count = 0
    directly_located_coverage_count = 0
    for paragraph_id in sorted(content_ids):
        record = paragraph_by_id[paragraph_id]
        units = coverage_units(record)
        coverage_target_count += len(units)
        rows = contracts_by_paragraph.get(paragraph_id, [])
        paragraph_classification = classify_ledger_contracts(rows)
        if paragraph_classification is None:
            # An unresolved paragraph is deliberately not converted into PASS,
            # nor are its table descendants.  The missing-unit metric therefore
            # exposes the full blast radius of the unresolved owner.
            continue
        for unit in units:
            targeted_rows = (
                rows
                if unit.unit_kind == "PARAGRAPH"
                else [
                    row for row in rows if contract_targets_unit(row, unit)
                ]
            )
            direct = bool(targeted_rows)
            classification_source = "DIRECT" if direct else "INHERITED"
            classification = classify_ledger_contracts(targeted_rows)
            local_table_coverage = (
                table_cell_coverage_by_paragraph
                .get(paragraph_id, {})
                .get(unit.cell_id)
                if unit.unit_kind == "CELL" and unit.cell_id
                else None
            )
            if classification is None and local_table_coverage is not None:
                classification = (
                    HypothesisCoverageStatus.PASS,
                    (
                        "表格确定性核验已完成："
                        f"{local_table_coverage.reason}"
                    ),
                    [],
                )
                direct = True
                classification_source = "TABLE_CHECK"
            if classification is None:
                classification = paragraph_classification
                direct = False
                classification_source = "INHERITED"
            ledger_status, ledger_reason, contract_ids = classification
            if direct:
                directly_located_coverage_count += 1
            else:
                inherited_coverage_count += 1
                ledger_reason = (
                    f"继承所属段落的已准入分类：{ledger_reason}"
                    " 当前合同未提供更细的表格目标定位。"
                )
            attempted = paragraph_id in repair_attempted_ids
            coverage_ledger.append(
                HypothesisCoverageEntry(
                    content_unit_id=unit.content_unit_id,
                    paragraph_id=paragraph_id,
                    unit_kind=unit.unit_kind,
                    status=ledger_status,
                    reason=ledger_reason,
                    contract_ids=contract_ids,
                    recovery_attempted=attempted,
                    recovery_outcome="RESOLVED" if attempted else "NOT_REQUIRED",
                    parent_content_unit_id=unit.parent_unit_id,
                    classification_source=classification_source,
                    table_id=unit.table_id,
                    row_id=unit.row_id,
                    cell_id=unit.cell_id,
                )
            )
    diagnostics["coverage_ledger"] = [
        row.model_dump(mode="json") for row in coverage_ledger
    ]
    diagnostics["coverage_ledger_target_count"] = coverage_target_count
    diagnostics["coverage_ledger_count"] = len(coverage_ledger)
    diagnostics["coverage_ledger_direct_count"] = directly_located_coverage_count
    diagnostics["coverage_ledger_inherited_count"] = inherited_coverage_count
    diagnostics["coverage_ledger_missing_count"] = (
        coverage_target_count - len(coverage_ledger)
    )
    diagnostics["coverage_ledger_complete"] = (
        len(coverage_ledger) == coverage_target_count and not unresolved_ids
    )
    diagnostics["coverage_target_met"] = diagnostics[
        "coverage_ledger_complete"
    ]
    diagnostics["coverage_floor_contract_met"] = False
    diagnostics["coverage_floor_retired"] = True

    # Coverage gaps are paragraph-local after the single bounded recovery.
    # Preserve every valid hypothesis and the rejected/unresolved contracts so
    # Search can process the good owners and the common Paragraph Judgment can
    # still diagnose every paragraph.  Escalating one model-owned omission to a
    # graph-level exception discarded all valid work and made the entire job
    # depend on perfect coverage from one completion.
    diagnostics["hypothesis_coverage_complete"] = not unresolved_ids
    diagnostics["hypothesis_coverage_degraded_count"] = int(bool(unresolved_ids))
    if unresolved_ids:
        diagnostics["errors"] = [
            *list(diagnostics["errors"]),
            {
                "error": "HYPOTHESIS_COVERAGE_INCOMPLETE_AFTER_BOUNDED_RECOVERY",
                "owner_ids": list(unresolved_ids),
                "owner_reasons": {
                    paragraph_id: paragraph_resolution[paragraph_id]
                    for paragraph_id in unresolved_ids
                },
            },
        ]

    external_candidate_count = int(
        diagnostics.get("external_hypothesis_candidate_count", 0)
    )
    external_admitted_count = int(
        diagnostics.get("external_hypothesis_admitted_count", 0)
    )
    diagnostics["external_hypothesis_admission_rate"] = (
        external_admitted_count / external_candidate_count
        if external_candidate_count
        else 0.0
    )
    diagnostics["paragraph_external_coverage_rate"] = (
        int(diagnostics["paragraph_with_external_contract_count"])
        / len(content_rows)
        if content_rows
        else 0.0
    )
    recall_collapse = int(
        external_candidate_count > 0 and external_admitted_count == 0
    )
    diagnostics["hypothesis_external_recall_collapse_count"] = recall_collapse
    if recall_collapse:
        diagnostics["errors"] = [
            *list(diagnostics["errors"]),
            {
                "error": "HYPOTHESIS_EXTERNAL_RECALL_COLLAPSE",
                "external_hypothesis_candidate_count": external_candidate_count,
            },
        ]

    # Diagnostic-only table findings join the Judgment input only after Step 1
    # coverage/admission metrics are frozen.  They do not resolve an otherwise
    # uncovered paragraph and are intentionally absent from ``contracts``:
    # their embedded contract is a transport guard, not rewrite authority.
    table_diagnostic_hypotheses = [
        diagnostic
        for record in content_rows
        if (diagnostic := deterministic_table_diagnostic_candidate(record))
        is not None
    ]
    for diagnostic in table_diagnostic_hypotheses:
        updates.setdefault(
            paragraph_owner_key(diagnostic.paragraph_id), []
        ).append(diagnostic)
    diagnostics["table_non_executable_diagnostic_count"] = len(
        table_diagnostic_hypotheses
    )
    diagnostics["table_non_executable_diagnostic_paragraph_count"] = len(
        {row.paragraph_id for row in table_diagnostic_hypotheses}
    )

    return HypothesisGenerationOutcome(
        hypotheses=updates,
        contracts=admitted_contracts,
        candidate_issues=candidate_issues,
        atomic_candidates=atomic_candidates,
        coverage_ledger=coverage_ledger,
        diagnostics=diagnostics,
    )
