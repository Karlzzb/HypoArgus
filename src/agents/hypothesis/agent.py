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

from agents.hypothesis.contract import (
    AtomicCandidate,
    CandidateIssue,
    HypothesisGenerationOutcome,
    HypothesisLlmClient,
    HypothesisProposal,
)
from agents.hypothesis.admission import (
    _self_evident_internal_atoms,
    admit_hypothesis_contract,
    external_source_claim_is_substantive,
    normalize_and_atomize_proposal,
    summarize_step1_contracts,
)
from agents.hypothesis.external import (
    claim_anchors,
    content_records,
    paragraph_owner_key,
    paragraph_verifiability_score,
    target_bounds,
)
from agents.judgment.claim_type import (
    classify_claim_type,
    select_verification_route,
)
from agents.judgment.rewrite_policy import (
    inconclusive_action_for_policy,
    select_rewrite_policy,
)
from domain import (
    Argument,
    ArgumentType,
    ClaimType,
    ClaimProvenance,
    EvidenceVerdict,
    Hypothesis,
    HypothesisAdmissionStatus,
    HypothesisContract,
    HypothesisOrigin,
    HypothesisProblemAtom,
    HypothesisRelation,
    HypothesisScope,
    HypothesisStatus,
    HypothesisType,
    HypothesisVerificationRoute,
    ParagraphRecord,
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
_EXTERNAL_SOFT_MIN_PERCENT = 50
_EXTERNAL_SOFT_MAX_PERCENT = 70
_PRIMARY_COVERAGE_FLOOR_PERCENT = 50
_EXTERNAL_SHARE_OF_COVERAGE_FLOOR_PERCENT = 50
_COVERAGE_FLOOR_MIN_CONTENT_PARAGRAPHS = 8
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
_FACTUAL_LEVEL_CHANGE_RE = re.compile(
    r"(?:改为|更正为|替换为|修正为).{0,16}"
    r"(?:国家级|省级|市级|国际级|校级|院级|部级|行业级)",
    re.I,
)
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
    r"(?:产业|实际|特色|区域|地区|智能制造|工业机器视觉)"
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


def _external_soft_bounds(eligible_content_count: int) -> tuple[int, int]:
    """Return dynamic external-search guidance from eligible content only."""

    minimum = (
        eligible_content_count * _EXTERNAL_SOFT_MIN_PERCENT + 99
    ) // 100
    maximum = max(
        minimum,
        eligible_content_count * _EXTERNAL_SOFT_MAX_PERCENT // 100,
    )
    return minimum, maximum


def _norm(value: str) -> str:
    return _SPACE_RE.sub("", value or "").casefold()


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
            if not (8 <= len(_norm(cell)) <= 300) or original.count(cell) < 1:
                continue
            if re.fullmatch(
                r"(?:序号|名称|合作企业名称|合作内容|课程名称/?实训教学)",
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
    """Reduce a long prose target to one exact, relation-bearing clause.

    The provider sometimes returns an entire paragraph as ``source_claim``.
    That makes the verification question and the Search query multi-intent even
    though the proposal envelope contains only one item.  This normalization
    changes no wording: it selects one verbatim clause from the already located
    claim and leaves short atomic claims untouched.
    """

    claim = (source_claim or "").strip()
    if len(_norm(claim)) <= 140 and sum(claim.count(mark) for mark in "；;。\n") <= 2:
        return claim
    clauses = [
        value.strip(" \t\r\n，,；;。")
        for value in re.split(r"[；;。\n]+", claim)
        if value.strip(" \t\r\n，,；;。")
    ]
    candidates: list[tuple[float, int, int, str]] = []
    for clause in clauses:
        normalized_length = len(_norm(clause))
        if not (10 <= normalized_length <= 180):
            continue
        if _MARKDOWN_HEADING_ONLY_RE.fullmatch(clause):
            continue
        relation_signal = int(
            bool(
                re.search(
                    r"(?:应当|必须|不得|不少于|不低于|至少|每年|每\d+年|"
                    r"包括|配备|要求|达到|开展|提供|适配|面向|负责|参与)",
                    clause,
                )
            )
        )
        quantitative_signal = int(bool(_NUMBER_ATOM_RE.search(clause)))
        candidates.append(
            (
                _claim_query_overlap(clause, hint),
                relation_signal + quantitative_signal,
                -abs(normalized_length - 72),
                clause,
            )
        )
    if not candidates:
        return claim
    selected = max(candidates, key=lambda row: row[:3])[3]
    return selected if selected in claim else claim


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
    invalid_external_exact = ""
    for value in (proposed, fallback):
        candidate = (value or "").strip().strip("“”\"' ")
        if candidate and len(candidate) <= 300 and original.count(candidate) >= 1:
            if external and not external_source_claim_is_substantive(
                candidate,
                original_content=original,
            ):
                invalid_external_exact = invalid_external_exact or candidate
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
            if external_source_claim_is_substantive(
                anchor,
                original_content=original,
            )
        ]
    if not anchors:
        return invalid_external_exact if external else original[:300].strip()
    hint = verification_intent or proposed or fallback
    anchors.sort(
        key=lambda anchor: (
            _claim_query_overlap(anchor, hint),
            len(_norm(anchor)),
        ),
        reverse=True,
    )
    if external and hint and _claim_query_overlap(anchors[0], hint) < 0.05:
        return invalid_external_exact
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
    query = (proposal.verification_query or fallback_query or raw_text or text).strip()
    table_organization = _table_row_organization_for_claim(
        original_content,
        source_claim,
    )
    if (
        proposal.verification_route
        is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
        and table_organization
    ):
        question = f"核验{table_organization}是否实际开展以下合作：{source_claim}？"
        query = question
        proposal = proposal.model_copy(
            update={
                "verification_question": question,
                "verification_query": question,
                "target_fact_atoms": [f"{table_organization}开展{source_claim}"],
            }
        )
    if (
        proposal.verification_route
        is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
        and not _self_evident_internal_atoms(
            set(proposal.problem_atoms),
            source_claim,
        )
    ):
        aligned_targets = [
            value
            for value in proposal.target_fact_atoms
            if len(_norm(value)) <= 180
            and _claim_query_overlap(source_claim, value) >= 0.05
        ]
        supported_action = (proposal.supported_action or "").strip()
        supported_aligned = (
            not supported_action
            or _claim_query_overlap(source_claim, supported_action) >= 0.05
        )
        updates: dict[str, object] = {}
        reasons = list(proposal.normalization_reasons)
        if not aligned_targets:
            updates["target_fact_atoms"] = [source_claim]
            reasons.append("TARGET_FACT_REALIGNED_TO_ATOMIC_SOURCE")
        if not supported_aligned:
            updates["supported_action"] = (
                f"若准入证据提供可写增量，则仅补充或纠正“{source_claim}”及其必要限定，"
                "不得改写同段其他主体或关系。"
            )
            reasons.append("SUPPORTED_ACTION_REALIGNED_TO_ATOMIC_SOURCE")
        if updates:
            updates["normalization_reasons"] = list(dict.fromkeys(reasons))
            proposal = proposal.model_copy(update=updates)
    if len(_norm(text)) < 2 or len(_norm(query)) < 2 or len(_norm(source_claim)) < 2:
        return None, None
    if original_content.count(source_claim) < 1:
        return None, None
    # A retrieval question about Docker/semester 8 must not be attached to an
    # unrelated source sentence merely because both occur in one paragraph.
    if (
        len(_norm(original_content)) >= 30
        and not set(proposal.problem_atoms)
        & {
            HypothesisProblemAtom.EXACT_TYPO,
            HypothesisProblemAtom.EXACT_DUPLICATION,
            HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT,
            HypothesisProblemAtom.INTERNAL_CONFIGURATION_CONFLICT,
            HypothesisProblemAtom.INCONSISTENT_TERM,
            HypothesisProblemAtom.STRUCTURE_DEFECT,
        }
        and "MULTI_INTENT_ATOMIZED" not in proposal.normalization_reasons
        and "BROAD_TARGET_REDUCED" not in proposal.normalization_reasons
        and _claim_query_overlap(source_claim, f"{text} {query}") < 0.05
    ):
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
    # A request to add operational facts that do not already exist in the
    # paragraph is not a closed-world editorial repair.  Route it to the same
    # External Verification capability used by every other factual addition;
    # Rewrite may materialize details only after Search supplies a Claim.
    factual_level_change = bool(
        proposal.verification_route
        is HypothesisVerificationRoute.DOCUMENT_INTERNAL
        and HypothesisProblemAtom.EXACT_TYPO in proposal.problem_atoms
        and _FACTUAL_LEVEL_CHANGE_RE.search(" ".join([raw_text, supported]))
    )
    structural_only_source = bool(
        _MARKDOWN_HEADING_ONLY_RE.fullmatch(source_claim)
        or re.search(r"<table\b|<tr\b|<td\b", source_claim, re.I)
    )
    proposal_adds_content = bool(
        not structural_only_source
        and
        "LOCAL_CONFIGURATION_IS_DOCUMENT_AUTHORITATIVE"
        not in proposal.normalization_reasons
        and
        _norm(text) != _norm(source_claim)
        and (
            _norm(source_claim) in _norm(text)
            or len(_norm(text)) >= len(_norm(source_claim)) + 8
        )
    )
    external_dependency_stated = bool(
        re.search(
            r"(?:需(?:要)?提供|需要查找|查询结果|检索结果|外部证据|官方(?:文件|证明)|"
            r"权威(?:文件|报告|资料)|政策|标准|目标地区|武汉市|当地产业|岗位需求)",
            " ".join(
                [
                    proposal.evidence_requirement,
                    proposal.verification_question,
                    proposal.verification_query,
                    supported,
                    raw_text,
                ]
            ),
            re.I,
        )
    )
    internal_fact_expansion = bool(
        proposal.verification_route
        is HypothesisVerificationRoute.DOCUMENT_INTERNAL
        and (
            bool(
                set(proposal.problem_atoms)
                & {
                    HypothesisProblemAtom.UNSUPPORTED_EXTERNAL_ASSERTION,
                    HypothesisProblemAtom.POSSIBLY_OUTDATED_NORMATIVE_REQUIREMENT,
                    HypothesisProblemAtom.POSSIBLE_SCOPE_MISMATCH,
                    HypothesisProblemAtom.MISSING_APPLICABLE_AUTHORITY,
                }
            )
            or _UNSUPPORTED_INTERNAL_ADDITION_RE.search(
                " ".join(
                    [
                        raw_text,
                        supported,
                        proposal.verification_question,
                        proposal.verification_query,
                        *proposal.target_fact_atoms,
                    ]
                )
            )
            or factual_level_change
            or proposal_adds_content
            or (
                external_dependency_stated
                and "LOCAL_CONFIGURATION_IS_DOCUMENT_AUTHORITATIVE"
                not in proposal.normalization_reasons
                and _norm(text) != _norm(source_claim)
            )
        )
    )
    if internal_fact_expansion:
        text, query, supported = _neutral_external_verification(source_claim)
        proposal = proposal.model_copy(
            update={
                "text": text,
                "verification_route": (
                    HypothesisVerificationRoute.EXTERNAL_VERIFICATION
                ),
                "verification_question": query,
                "verification_query": query,
                "target_fact_atoms": [source_claim],
                "problem_atoms": list(
                    dict.fromkeys(
                        [
                            *proposal.problem_atoms,
                            HypothesisProblemAtom.UNSUPPORTED_EXTERNAL_ASSERTION,
                        ]
                    )
                ),
                "supported_action": supported,
                "normalization_reasons": list(
                    dict.fromkeys(
                        [
                            *proposal.normalization_reasons,
                            "INTERNAL_FACT_EXPANSION_REROUTED_TO_EXTERNAL",
                        ]
                    )
                ),
            }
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
            query,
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
            not in _self_evident_internal_atoms(internal_atoms, source_claim)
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
        verification_query=(
            contract.search_query
            if verification_route is VerificationRoute.EXTERNAL_SEARCH
            else ""
        ),
        evidence_requirement=(proposal.evidence_requirement or "").strip()
        or _default_requirement(),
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
    seen: set[tuple[str, str, str, tuple[str, ...], tuple[str, ...]]] = set()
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
                _norm(row.source_claim),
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
    external_soft_min, external_soft_max = _external_soft_bounds(len(content_rows))
    enable_coverage_closure = os.getenv(
        "HYPOARGUS_HYPOTHESIS_COVERAGE_CLOSURE", "0"
    ).strip().casefold() in {"1", "true", "yes", "on"}
    enable_no_action_challenge = os.getenv(
        "HYPOARGUS_HYPOTHESIS_NO_ACTION_CHALLENGE", "0"
    ).strip().casefold() in {"1", "true", "yes", "on"}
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
        "paragraph_resolution_repair_resolved_count": 0,
        "paragraph_resolution_repair_unresolved_ids": [],
        "no_action_challenge_candidate_count": 0,
        "no_action_challenge_call_count": 0,
        "no_action_challenge_changed_count": 0,
        "coverage_floor_count": (
            (len(content_rows) * _PRIMARY_COVERAGE_FLOOR_PERCENT + 99) // 100
            if enable_coverage_closure
            and len(content_rows) >= _COVERAGE_FLOOR_MIN_CONTENT_PARAGRAPHS
            else 0
        ),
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
        "target_primary_hypothesis_count": paragraph_target,
        "external_soft_target_min_count": external_soft_min,
        "external_soft_target_max_count": external_soft_max,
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

    argument_paragraphs = sorted(
        grouped_argument_candidates,
        key=lambda paragraph_id: (
            grouped_argument_candidates[paragraph_id][0][1].confidence,
            grouped_argument_candidates[paragraph_id][0][0].argument_weight,
            paragraph_verifiability_score(
                paragraph_by_id[paragraph_id].original_content
            ),
            paragraph_id,
        ),
        reverse=True,
    )
    if len(argument_paragraphs) > paragraph_target:
        retained = set(argument_paragraphs[:paragraph_target])
        diagnostics["argument_candidate_trimmed_count"] = sum(
            len(values)
            for paragraph_id, values in grouped_argument_candidates.items()
            if paragraph_id not in retained
        )
        grouped_argument_candidates = {
            paragraph_id: values
            for paragraph_id, values in grouped_argument_candidates.items()
            if paragraph_id in retained
        }

    # Candidate registry: paragraph -> [(owner_key, hypothesis)].
    candidates_by_paragraph: dict[str, list[tuple[str, Hypothesis]]] = {}
    for paragraph_id, values in grouped_argument_candidates.items():
        seen_atomic_targets: set[
            tuple[str, str, tuple[str, ...], tuple[str, ...]]
        ] = set()
        retained: list[tuple[str, Hypothesis]] = []
        for argument, hypothesis in values:
            contract = hypothesis.contract
            atomic_key = (
                hypothesis.verification_route.value,
                _norm(hypothesis.source_claim),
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
        units = [
            unit.strip(" \t\r\n。；;，,、")
            for unit in re.split(r"[\n；;，,、]", original)
            if len(unit.strip(" \t\r\n。；;，,、")) >= 2
        ]
        duplicate = next((unit for unit in units if units.count(unit) > 1), "")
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
            proposal = HypothesisProposal(
                text=f"{action}。",
                relation=HypothesisRelation.ADVANCE,
                confidence=1.0,
                source_claim=original,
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
        capability_target = (
            "工业智能数据对接、OPC设备对接、AI平台运维、工业机器视觉产业岗位需求"
        )
        question = (
            f"{expected}现行人工智能政策明确支持哪些工业应用场景和技术方向，特别是"
            "工业质检、电子信息制造、算力网络、模型部署与数据利用？"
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
                document_type="人工智能产业政策、规划或权威岗位资料",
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
        deterministic_candidates = deterministic_internal_candidate(record)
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

    deterministic_context_ids: set[str] = set()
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
    deterministic_explicit_external_ids: set[str] = set()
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
    # when an Argument proposal exists. Closed internal contracts above are
    # already complete and therefore skip the model call entirely.
    uncovered = [
        record
        for record in content_rows
        if record.paragraph_id not in deterministic_internal_ids
        and record.paragraph_id not in deterministic_context_ids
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
                        _norm(row.source_claim),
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
                        _norm(hypothesis.source_claim),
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
            explicit_no_action_ids = {
                contract.paragraph_id
                for contract in admitted_contracts
                if contract.admission_status
                is HypothesisAdmissionStatus.NO_ACTIONABLE_DEFECT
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
            # Large-document coverage is closed below by the bounded primary and
            # External coverage passes.  The legacy all-unresolved repair has
            # repeatedly resolved zero owners in real traces while adding one
            # large, slow model call and a noisy JSON fallback.  Keep it only for
            # small documents, where the coverage-closure contract is disabled.
            run_resolution_repair = (
                enable_coverage_closure
                and int(diagnostics["coverage_floor_count"]) == 0
            )
            diagnostics["paragraph_resolution_repair_attempted_count"] = (
                len(semantic_unresolved) if run_resolution_repair else 0
            )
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

            def admitted_actionable_paragraph_ids() -> set[str]:
                return {
                    contract.paragraph_id
                    for contract in admitted_contracts
                    if contract.admission_status
                    in {
                        HypothesisAdmissionStatus.ADMITTED,
                        HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
                    }
                }

            def admitted_external_paragraph_ids() -> set[str]:
                return {
                    contract.paragraph_id
                    for contract in admitted_contracts
                    if contract.admission_status is HypothesisAdmissionStatus.ADMITTED
                    and contract.verification_route
                    is HypothesisVerificationRoute.EXTERNAL_VERIFICATION
                }

            def run_coverage_closure(
                rows: list[ParagraphRecord],
                *,
                external_only: bool,
            ) -> tuple[int, int]:
                if not rows:
                    return 0, 0
                chunks = [
                    rows[index : index + _HYPOTHESIS_BATCH_SIZE]
                    for index in range(0, len(rows), _HYPOTHESIS_BATCH_SIZE)
                ]
                closure_results = []
                workers = min(max(1, max_concurrency), len(chunks))
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(
                            copy_context().run,
                            propose_paragraph_batch,
                            chunk,
                            no_action_challenge=not external_only,
                            external_coverage_closure=external_only,
                        )
                        for chunk in chunks
                    ]
                    for future in futures:
                        chunk, values, error = future.result()
                        closure_results.extend(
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
                    closure_results,
                    count_primary_attempt=False,
                )
                changed = sum(
                    bool(candidates_by_paragraph.get(record.paragraph_id))
                    for record in rows
                )
                return len(chunks), changed

            coverage_floor = int(diagnostics["coverage_floor_count"])
            external_floor = (
                coverage_floor * _EXTERNAL_SHARE_OF_COVERAGE_FLOOR_PERCENT + 99
            ) // 100
            diagnostics["external_search_floor_count"] = external_floor

            actionable_ids = admitted_actionable_paragraph_ids()
            primary_needed = max(0, coverage_floor - len(actionable_ids))
            if primary_needed:
                primary_candidates = sorted(
                    (
                        record
                        for record in content_rows
                        if record.paragraph_id not in actionable_ids
                        and paragraph_verifiability_score(record.original_content) > 0
                    ),
                    key=lambda record: (
                        -paragraph_verifiability_score(record.original_content),
                        record.paragraph_id,
                    ),
                )[: primary_needed + 2]
                diagnostics["coverage_floor_challenge_candidate_count"] = len(
                    primary_candidates
                )
                call_count, changed_count = run_coverage_closure(
                    primary_candidates,
                    external_only=False,
                )
                diagnostics["coverage_floor_challenge_call_count"] = call_count
                diagnostics["coverage_floor_challenge_changed_count"] = changed_count

            actionable_ids = admitted_actionable_paragraph_ids()
            external_ids = admitted_external_paragraph_ids()
            external_needed = max(0, external_floor - len(external_ids))
            if external_needed:
                external_candidates = sorted(
                    (
                        record
                        for record in content_rows
                        if record.paragraph_id not in actionable_ids
                        and paragraph_verifiability_score(record.original_content) > 0
                    ),
                    key=lambda record: (
                        -paragraph_verifiability_score(record.original_content),
                        record.paragraph_id,
                    ),
                )[: external_needed + 2]
                diagnostics["external_coverage_closure_candidate_count"] = len(
                    external_candidates
                )
                call_count, changed_count = run_coverage_closure(
                    external_candidates,
                    external_only=True,
                )
                diagnostics["external_coverage_closure_call_count"] = call_count
                diagnostics["external_coverage_closure_changed_count"] = changed_count

            actionable_ids = admitted_actionable_paragraph_ids()
            external_ids = admitted_external_paragraph_ids()
            coverage_met = (
                len(actionable_ids) >= coverage_floor
                and len(external_ids) >= external_floor
            )
            diagnostics["coverage_target_met"] = coverage_met
            diagnostics["coverage_target_shortfall_count"] = max(
                0,
                coverage_floor - len(actionable_ids),
            )
            diagnostics["external_coverage_target_shortfall_count"] = max(
                0,
                external_floor - len(external_ids),
            )
            # Compatibility alias for existing trace consumers.  The percentage
            # is a planning/observability target, not a universal semantic
            # contract: documents differ, and admitted hypotheses must continue
            # to Search even when a bounded LLM closure lands slightly below it.
            diagnostics["coverage_floor_contract_met"] = coverage_met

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
    diagnostics["external_soft_target_unmet_count"] = max(
        0,
        external_soft_min - len(external_rows),
    )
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
    executable_paragraph_ids = {row.paragraph_id for row in all_rows}
    admitted_actionable_paragraph_ids = {
        contract.paragraph_id
        for contract in admitted_contracts
        if contract.admission_status
        in {
            HypothesisAdmissionStatus.ADMITTED,
            HypothesisAdmissionStatus.REROUTED_TO_INTERNAL,
        }
    }
    admitted_without_executable_ids = sorted(
        admitted_actionable_paragraph_ids - executable_paragraph_ids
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
            status = "INVALID_UNRECOVERABLE"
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

    return HypothesisGenerationOutcome(
        hypotheses=updates,
        contracts=admitted_contracts,
        candidate_issues=candidate_issues,
        atomic_candidates=atomic_candidates,
        diagnostics=diagnostics,
    )
