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
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import TYPE_CHECKING, cast

from agents.hypothesis.contract import (
    HypothesisGenerationOutcome,
    HypothesisLlmClient,
    HypothesisProposal,
)
from agents.hypothesis.external import (
    claim_anchors,
    content_records,
    paragraph_owner_key,
    paragraph_verifiability_score,
    select_for_target,
    six_angle_proposal_is_valid,
    target_bounds,
)
from agents.hypothesis.structured_prefetch import (
    prefetch_grounding_ids,
    render_anchor_segment,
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
    ClaimProvenance,
    ClaimType,
    EvidenceVerdict,
    Hypothesis,
    HypothesisOrigin,
    HypothesisRelation,
    HypothesisStatus,
    HypothesisType,
    ParagraphRecord,
    SessionContext,
    VerificationRoute,
)

if TYPE_CHECKING:
    # ``StructuredSnapshotResult`` is the prefetched anchor model (issue #15).
    # Imported only for typing: the hypothesis layer consumes anchors purely
    # through the :mod:`agents.hypothesis.structured_prefetch` helpers, avoiding
    # a runtime dependency on the API-layer DTO module.
    from api_layer.talent_models import StructuredSnapshotResult

__all__ = ["HypothesisCoverageError", "propose_hypotheses"]

_DEFAULT_MAX_CONCURRENCY = 8
_HYPOTHESIS_BATCH_SIZE = 8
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
_EXTERNAL_PROMOTION_MIN_SIGNAL_SCORE = 6
_INTERNAL_ONLY_CLAIM_TYPES = frozenset(
    {
        ClaimType.INTERNAL_ARITHMETIC,
        ClaimType.INTERNAL_CONSISTENCY,
        ClaimType.FORM_FIELD,
    }
)


class HypothesisCoverageError(RuntimeError):
    """Raised when the production node cannot create the minimum external set."""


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


def _external_promotion_score(hypothesis: Hypothesis) -> int | None:
    """Return an existing claim's external-verifiability score, if justified."""

    if (
        hypothesis.verification_route is not VerificationRoute.DOCUMENT_INTERNAL
        or hypothesis.claim_type_hint in _INTERNAL_ONLY_CLAIM_TYPES
    ):
        return None
    score = paragraph_verifiability_score(hypothesis.source_claim)
    return score if score >= _EXTERNAL_PROMOTION_MIN_SIGNAL_SCORE else None


def _promote_external_candidates(
    updates: dict[str, list[Hypothesis]],
    *,
    target_count: int,
) -> int:
    """Promote only existing, externally verifiable primary candidates."""

    external_count = sum(
        hypothesis.verification_route is VerificationRoute.EXTERNAL_SEARCH
        for rows in updates.values()
        for hypothesis in rows
    )
    candidates: list[tuple[int, str, str, str, int]] = []
    for owner_key, rows in updates.items():
        for index, hypothesis in enumerate(rows):
            score = _external_promotion_score(hypothesis)
            if score is not None:
                candidates.append(
                    (
                        -score,
                        hypothesis.paragraph_id,
                        hypothesis.hypothesis_id,
                        owner_key,
                        index,
                    )
                )

    promoted_count = 0
    for _negative_score, _paragraph_id, _hypothesis_id, owner_key, index in sorted(candidates):
        if external_count >= target_count:
            break
        hypothesis = updates[owner_key][index]
        updates[owner_key][index] = hypothesis.model_copy(
            update={"verification_route": VerificationRoute.EXTERNAL_SEARCH}
        )
        external_count += 1
        promoted_count += 1
    return promoted_count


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


def _accepted_kwargs(method: object) -> tuple[set[str], bool]:
    """Return (accepted named params, has **kwargs) for a seam method."""

    assert callable(method)
    parameters = inspect.signature(method).parameters.values()
    accepted = {parameter.name for parameter in parameters}
    has_var_kw = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters
    )
    return accepted, has_var_kw


def _invoke_with_user_prompt(
    method: object,
    *args: object,
    user_prompt: str,
    anchor_segment: str = "",
) -> object:
    """Use the extended seam while retaining third-party/test adapter support.

    ``user_prompt`` is forwarded when the method declares it (or accepts
    ``**kwargs``); ``anchor_segment`` (issue #15 prefetched grounding) is
    forwarded only when declared/variadic AND non-empty, so legacy adapters
    that predate the prefetch seam — and the no-anchor degradation path — are
    unaffected.
    """

    assert callable(method)  # narrows ``method`` for mypy before the call below
    accepted, has_var_kw = _accepted_kwargs(method)
    kwargs: dict[str, object] = {}
    if has_var_kw or "user_prompt" in accepted:
        kwargs["user_prompt"] = user_prompt
    if anchor_segment and (has_var_kw or "anchor_segment" in accepted):
        kwargs["anchor_segment"] = anchor_segment
    return method(*args, **kwargs)


def _invoke_batch(
    method: object,
    items: list[dict[str, str]],
    *,
    anchor_segment: str = "",
) -> dict[str, list[HypothesisProposal]]:
    """Invoke ``propose_batch`` forwarding ``anchor_segment`` when accepted."""

    assert callable(method)  # narrows ``method`` for mypy before the call below
    accepted, has_var_kw = _accepted_kwargs(method)
    if anchor_segment and (has_var_kw or "anchor_segment" in accepted):
        return cast(
            "dict[str, list[HypothesisProposal]]",
            method(items, anchor_segment=anchor_segment),
        )
    return cast("dict[str, list[HypothesisProposal]]", method(items))


def _default_requirement() -> str:
    return (
        "能够直接对应当前主体、对象、数值、制度口径或课程能力要求的官方文件、专业标准、"
        "职业标准、学校公开材料、合作主体公开信息或其他可追溯一手来源。"
    )


def _exact_source_claim(
    proposed: str,
    *,
    fallback: str,
    original_content: str,
) -> str:
    """Return an exact, locatable source claim for the Rewrite stage.

    ``verification_query`` is optimised for retrieval and may be a question or
    paraphrase.  Rewrite must target text that actually occurs in the immutable
    paragraph.  Prefer the model-provided exact quote, then the parser anchor,
    then the strongest exact sentence extracted from the paragraph.
    """

    original = (original_content or "").strip()
    for value in (proposed, fallback):
        candidate = (value or "").strip().strip("“”\"' ")
        if candidate and original.count(candidate) == 1:
            return candidate
    anchors = [
        anchor
        for anchor in claim_anchors(original, limit=8)
        if original.count(anchor) == 1
    ]
    if not anchors:
        return original[:300].strip()
    hint = proposed or fallback
    anchors.sort(
        key=lambda anchor: (
            _claim_query_overlap(anchor, hint),
            len(_norm(anchor)),
        ),
        reverse=True,
    )
    return anchors[0]


def _coerce_proposal(
    proposal: HypothesisProposal,
    *,
    owner_id: str,
    paragraph_id: str,
    argument_id: str,
    origin: HypothesisOrigin,
    fallback_query: str,
    original_content: str,
    valid_grounding_ids: frozenset[str] = frozenset(),
) -> Hypothesis | None:
    source_claim = _exact_source_claim(
        proposal.source_claim,
        fallback=fallback_query,
        original_content=original_content,
    )
    raw_text = (proposal.text or "").strip()
    text = _normalize_hypothesis_statement(
        raw_text,
        source_claim=source_claim,
    )
    query = (proposal.verification_query or fallback_query or raw_text or text).strip()
    if len(_norm(text)) < 8 or len(_norm(query)) < 4 or len(_norm(source_claim)) < 4:
        return None
    # Six-angle structural sanity (issue #14): a proposal that declares an
    # ``angle`` (claims six-angle provenance) must carry a non-empty
    # refute_condition, a legal angle, and evidence_retrievable=True. This is
    # structural hygiene — not a quality judge — and runs on the production
    # path so the spec's "结构卫生 parse 生效" holds, not only in tests.
    # Legacy proposals (blank ``angle``) are unaffected.
    if proposal.angle and not six_angle_proposal_is_valid(
        text=text,
        refute_condition=proposal.refute_condition,
        angle=proposal.angle,
        evidence_retrievable=proposal.evidence_retrievable,
    ):
        return None
    if original_content.count(source_claim) != 1:
        return None
    # A retrieval question about Docker/semester 8 must not be attached to an
    # unrelated source sentence merely because both occur in one paragraph.
    if (
        len(_norm(original_content)) >= 30
        and _claim_query_overlap(source_claim, f"{text} {query}") < 0.05
    ):
        return None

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

    return Hypothesis(
        hypothesis_id=_hypothesis_id(owner_id, proposal.relation, text),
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
        verification_route=select_verification_route(
            claim_type_decision.claim_type,
            relation=proposal.relation,
        ),
        source_claim=source_claim,
        verification_query=query,
        evidence_requirement=(proposal.evidence_requirement or "").strip()
        or _default_requirement(),
        supported_action=supported,
        refuted_action=refuted,
        conflict_action=conflict,
        inconclusive_action=inconclusive,
        generation_method=(
            "LLM_NORMALIZED"
            if _norm(text) != _norm(raw_text)
            else "LLM"
        ),
        claim_type_hint=claim_type_decision.claim_type,
        rewrite_risk=(
            (proposal.rewrite_risk or "").strip()
            or claim_type_decision.rationale
        ),
        expected_policy_if_inconclusive=expected_policy,
        # Six-angle generator fields (issue #14): pass through proposal's
        # refute_condition / web_query / angle / grounding_result_ids.
        refute_condition=(proposal.refute_condition or "").strip(),
        web_query=(proposal.web_query or "").strip(),
        angle=(proposal.angle or "").strip(),
        grounding_result_ids=[
            rid
            for rid in (proposal.grounding_result_ids or [])
            if isinstance(rid, str) and rid and rid in valid_grounding_ids
        ],
    )


def _best_proposal(
    proposals: list[HypothesisProposal],
    *,
    owner_id: str,
    paragraph_id: str,
    argument_id: str,
    origin: HypothesisOrigin,
    fallback_query: str,
    original_content: str,
    valid_grounding_ids: frozenset[str] = frozenset(),
) -> tuple[Hypothesis | None, Counter[str]]:
    reasons: Counter[str] = Counter()
    accepted: list[Hypothesis] = []
    seen: set[str] = set()
    for proposal in proposals or []:
        row = _coerce_proposal(
            proposal,
            owner_id=owner_id,
            paragraph_id=paragraph_id,
            argument_id=argument_id,
            origin=origin,
            fallback_query=fallback_query,
            original_content=original_content,
            valid_grounding_ids=valid_grounding_ids,
        )
        if row is None:
            reasons["INVALID_OR_EMPTY_PROPOSAL"] += 1
            continue
        key = _norm(row.text)
        if key in seen:
            reasons["DUPLICATE_PROPOSAL"] += 1
            continue
        seen.add(key)
        accepted.append(row)
    if not accepted:
        return None, reasons
    accepted.sort(
        key=lambda row: (
            row.confidence,
            len(row.verification_query),
            row.hypothesis_id,
        ),
        reverse=True,
    )
    return accepted[0], reasons


def propose_hypotheses(
    argument_tree: list[Argument],
    paragraph_list: list[ParagraphRecord],
    llm: HypothesisLlmClient,
    *,
    max_concurrency: int = _DEFAULT_MAX_CONCURRENCY,
    session_context: SessionContext | None = None,
    grounding_snapshots: list[StructuredSnapshotResult] | None = None,
) -> HypothesisGenerationOutcome:
    """Plan a complete external Search -> Judgment -> Rewrite candidate set.

    The planner first chooses the distinct content paragraphs required to make
    60-80% full-document and content rewrite coverage possible. It then creates
    enough independent external hypotheses that applying one primary hypothesis
    per selected paragraph lands inside the requested 60-80% hypothesis
    application range. No candidate created here can directly rewrite text.

    ``grounding_snapshots`` (issue #15): prefetched ``StructuredSnapshotResult``
    anchors rendered into the six-angle prompt as an anchor segment. Their ids
    are the only grounding ids a hypothesis may cite (``valid_grounding_ids``);
    empty/no-DB prefetch ⇒ empty anchors and ``web_query`` alone drives
    retrieval.
    """

    content_rows = content_records(paragraph_list)
    user_prompt = (session_context.user_prompt if session_context is not None else "").strip()
    anchor_segment = render_anchor_segment(grounding_snapshots)
    valid_grounding_ids = prefetch_grounding_ids(grounding_snapshots)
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
        "external_primary_hypothesis_rate": 0.0,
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
        "grounding_anchor_present": bool(anchor_segment),
        "valid_grounding_id_count": len(valid_grounding_ids),
        "errors": [],
    }
    rejection_reasons: Counter[str] = Counter()

    def propose_argument_from_raw(
        argument: Argument,
        raw: list[HypothesisProposal] | None,
        preset_error: str | None = None,
    ) -> tuple[Argument, Hypothesis | None, str | None, int, Counter[str]]:
        record = paragraph_by_argument_id.get(argument.argument_id)
        if record is None:
            return argument, None, "ARGUMENT_OWNER_NOT_FOUND", 0, Counter()
        try:
            if raw is None and preset_error is None:
                raw = _invoke_with_user_prompt(
                    llm.propose,
                    argument,
                    record.summary,
                    record.original_content,
                    user_prompt=user_prompt,
                    anchor_segment=anchor_segment,
                )
            raw = list(raw or [])
            hypothesis, reasons = _best_proposal(
                raw,
                owner_id=argument.argument_id,
                paragraph_id=record.paragraph_id,
                argument_id=argument.argument_id,
                origin=HypothesisOrigin.ARGUMENT,
                fallback_query=argument.source_anchor or argument.source_text,
                original_content=record.original_content,
                valid_grounding_ids=valid_grounding_ids,
            )
            return argument, hypothesis, preset_error, len(raw), reasons
        except Exception as exc:  # noqa: BLE001
            return argument, None, f"{type(exc).__name__}: {exc}", 0, Counter()

    argument_candidates: list[tuple[Argument, Hypothesis]] = []
    if eligible:
        batch_method = getattr(llm, "propose_batch", None)
        argument_results: list[
            tuple[Argument, Hypothesis | None, str | None, int, Counter[str]]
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
                    return chunk, dict(_invoke_batch(batch_method, items, anchor_segment=anchor_segment) or {}), None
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

        for argument, hypothesis, error, raw_count, reasons in argument_results:
            diagnostics["argument_proposal_raw_count"] = int(
                diagnostics["argument_proposal_raw_count"]
            ) + raw_count
            rejection_reasons.update(reasons)
            if error:
                diagnostics["argument_proposal_error_count"] = int(
                    diagnostics["argument_proposal_error_count"]
                ) + 1
                diagnostics["errors"] = [
                    *list(diagnostics["errors"]),
                    {"owner_id": argument.argument_id, "error": error},
                ]
            if hypothesis is not None:
                argument_candidates.append((argument, hypothesis))

    # Rank all Argument candidates and retain only the strongest candidate per
    # paragraph.  Additional proposals are audit diagnostics, not executable
    # alternatives and therefore never enter Search/Judgment or the KPI
    # denominator.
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

    selection = select_for_target(
        paragraph_list,
        covered_paragraph_ids=set(grouped_argument_candidates),
    )
    selected_paragraph_ids = {
        *grouped_argument_candidates.keys(),
        *(row.paragraph_id for row in selection.selected),
    }
    # No hard coverage enforcement (issue #14): deleted "每段必有假说" quota.
    # Paragraphs without a hypothesis will be downgraded to KEEP at rewrite time.

    # Candidate registry: paragraph -> [(owner_key, hypothesis)]. Start with the
    # strongest Argument candidate for each covered paragraph.
    candidates_by_paragraph: dict[str, list[tuple[str, Hypothesis]]] = {}
    for paragraph_id, values in grouped_argument_candidates.items():
        argument, hypothesis = values[0]
        candidates_by_paragraph[paragraph_id] = [(argument.argument_id, hypothesis)]
        diagnostics["argument_candidate_trimmed_count"] = int(
            diagnostics["argument_candidate_trimmed_count"]
        ) + max(0, len(values) - 1)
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
        Hypothesis | None,
        bool,
        str | None,
        Counter[str],
    ]:
        hypothesis: Hypothesis | None = None
        reasons: Counter[str] = Counter()
        error: str | None = preset_error
        # No rule-based fallback (issue #14): if LLM produces nothing, the paragraph
        # gets no hypothesis — empty output is downgraded to KEEP at rewrite time.
        if raw_override is not None:
            raw = list(raw_override)
            hypothesis, reasons = _best_proposal(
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
                valid_grounding_ids=valid_grounding_ids,
            )
        elif callable(paragraph_method):
            try:
                raw = _invoke_with_user_prompt(
                    paragraph_method,
                    record.paragraph_id,
                    record.summary,
                    record.original_content,
                    user_prompt=user_prompt,
                    anchor_segment=anchor_segment,
                )
                hypothesis, reasons = _best_proposal(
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
                    valid_grounding_ids=valid_grounding_ids,
                )
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        used_llm = hypothesis is not None
        # No rule-based fallback (issue #14): empty LLM output means no hypothesis.
        # The paragraph will be downgraded to KEEP at rewrite time.
        if hypothesis is None:
            return (
                record,
                None,
                False,
                error or "NO_LLM_HYPOTHESIS_PRODUCED",
                reasons,
            )
        return record, hypothesis, used_llm, error, reasons

    uncovered = [
        paragraph_by_id[paragraph_id]
        for paragraph_id in selected_paragraph_ids
        if paragraph_id not in candidates_by_paragraph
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
                    }
                    for record in chunk
                ]
                try:
                    return chunk, dict(_invoke_batch(batch_method, items, anchor_segment=anchor_segment) or {}), None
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
        for record, hypothesis, used_llm, error, reasons in results:
            diagnostics["paragraph_proposal_attempted_count"] = int(
                diagnostics["paragraph_proposal_attempted_count"]
            ) + 1
            rejection_reasons.update(reasons)
            if error:
                diagnostics["errors"] = [
                    *list(diagnostics["errors"]),
                    {
                        "owner_id": paragraph_owner_key(record.paragraph_id),
                        "error": error,
                    },
                ]
            if hypothesis is None:
                continue
            if used_llm:
                diagnostics["paragraph_proposal_llm_accepted_count"] = int(
                    diagnostics["paragraph_proposal_llm_accepted_count"]
                ) + 1
            # No rule-based fallback path remains (issue #14).
            candidates_by_paragraph[record.paragraph_id] = [
                (paragraph_owner_key(record.paragraph_id), hypothesis)
            ]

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

    diagnostics["external_candidate_promotion_count"] = _promote_external_candidates(
        updates,
        target_count=external_soft_min,
    )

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
    diagnostics["external_primary_hypothesis_rate"] = (
        len(external_rows) / len(content_rows) if content_rows else 0.0
    )
    diagnostics["external_soft_target_unmet_count"] = max(
        0,
        external_soft_min - len(external_rows),
    )
    diagnostics["generated_external_hypothesis_paragraph_count"] = len(
        {row.paragraph_id for row in external_rows}
    )
    diagnostics["generated_internal_hypothesis_count"] = len(internal_rows)
    diagnostics["generated_internal_hypothesis_paragraph_count"] = len(
        {row.paragraph_id for row in internal_rows}
    )
    diagnostics["primary_hypothesis_count"] = len(all_rows)
    diagnostics["primary_external_hypothesis_count"] = len(external_rows)
    diagnostics["primary_covered_paragraph_count"] = len(covered)
    uncovered_ids = sorted(content_ids - covered)
    diagnostics["primary_uncovered_paragraph_count"] = len(uncovered_ids)
    diagnostics["primary_uncovered_paragraph_ids"] = uncovered_ids
    diagnostics["primary_uncovered_reasons"] = {
        paragraph_id: "NO_EXACT_UNIQUE_VERIFICATION_CLAIM"
        for paragraph_id in uncovered_ids
    }
    diagnostics["alternative_external_hypothesis_count"] = 0
    diagnostics["proposal_rejection_reason_counts"] = dict(rejection_reasons)

    return HypothesisGenerationOutcome(
        hypotheses=updates,
        diagnostics=diagnostics,
    )
