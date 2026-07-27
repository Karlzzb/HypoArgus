"""Generate externally verifiable revision hypotheses.

Production invariant:

    substantive rewrite -> real hypothesis -> SearchAgent -> EvidenceDecision
    -> Judgment action -> Rewrite Loop

No paragraph is rewritten merely to fill a coverage quota.  Coverage is planned
at hypothesis-generation time and every selected paragraph receives an external
candidate.  Paragraph-owned candidates may omit ``argument_id`` but they still
use ``VerificationRoute.EXTERNAL_SEARCH``.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from agents.hypothesis.contract import (
    HypothesisGenerationOutcome,
    HypothesisLlmClient,
    HypothesisProposal,
)
from agents.hypothesis.external import (
    application_target_ratio,
    candidate_target_count,
    claim_anchors,
    content_records,
    paragraph_owner_key,
    paragraph_verifiability_score,
    rule_based_external_hypotheses,
    select_for_target,
    target_bounds,
)
from domain import (
    Argument,
    ArgumentType,
    ClaimProvenance,
    Hypothesis,
    HypothesisOrigin,
    HypothesisRelation,
    HypothesisStatus,
    HypothesisType,
    ParagraphRecord,
    VerificationRoute,
)

__all__ = ["HypothesisCoverageError", "propose_hypotheses"]

_DEFAULT_MAX_CONCURRENCY = 8
_HYPOTHESIS_TYPES = frozenset({ArgumentType.EVIDENCE, ArgumentType.SUB_CLAIM})
_SPACE_RE = re.compile(r"\s+")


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


def _norm(value: str) -> str:
    return _SPACE_RE.sub("", value or "").casefold()


def _hypothesis_id(owner_id: str, relation: HypothesisRelation, text: str) -> str:
    digest = hashlib.blake2b(
        f"{owner_id}|{relation.value}|{text}".encode("utf-8"), digest_size=6
    ).hexdigest()
    return f"h-{digest}"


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
        if candidate and candidate in original:
            return candidate
    anchors = claim_anchors(original, limit=1)
    return anchors[0] if anchors else original[:300].strip()


def _coerce_proposal(
    proposal: HypothesisProposal,
    *,
    owner_id: str,
    paragraph_id: str,
    argument_id: str,
    origin: HypothesisOrigin,
    fallback_query: str,
    original_content: str,
) -> Hypothesis | None:
    text = (proposal.text or "").strip()
    query = (proposal.verification_query or fallback_query or text).strip()
    source_claim = _exact_source_claim(
        proposal.source_claim,
        fallback=fallback_query,
        original_content=original_content,
    )
    if len(_norm(text)) < 8 or len(_norm(query)) < 4 or len(_norm(source_claim)) < 4:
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
    inconclusive = (proposal.inconclusive_action or "").strip() or (
        "不采用未经证实的新内容；仅将原文中与该问题对应的绝对化、实际成效或外部归因"
        "调整为限定性、方案性或待核验表述。"
    )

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
        verification_route=VerificationRoute.EXTERNAL_SEARCH,
        source_claim=source_claim,
        verification_query=query,
        evidence_requirement=(proposal.evidence_requirement or "").strip()
        or _default_requirement(),
        supported_action=supported,
        refuted_action=refuted,
        conflict_action=conflict,
        inconclusive_action=inconclusive,
        generation_method="LLM",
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
) -> HypothesisGenerationOutcome:
    """Plan a complete external Search -> Judgment -> Rewrite candidate set.

    The planner first chooses the distinct content paragraphs required to make
    60-80% full-document and content rewrite coverage possible. It then creates
    enough independent external hypotheses that applying one primary hypothesis
    per selected paragraph lands inside the requested 60-80% hypothesis
    application range. No candidate created here can directly rewrite text.
    """

    content_rows = content_records(paragraph_list)
    content_ids = {row.paragraph_id for row in content_rows}
    paragraph_by_id = {row.paragraph_id: row for row in paragraph_list}
    paragraph_by_argument_id = {
        aid: row for row in paragraph_list for aid in row.argument_tree_ids
    }
    target_min, target_max, paragraph_target = target_bounds(paragraph_list)
    external_candidate_target = candidate_target_count(paragraph_target)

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
        "paragraph_rule_secondary_candidate_count": 0,
        "paragraph_secondary_candidate_count": 0,
        "content_paragraph_count": len(content_rows),
        "total_paragraph_count": len(paragraph_list),
        "target_min_count": target_min,
        "target_max_count": target_max,
        "target_count": paragraph_target,
        "target_external_hypothesis_count": external_candidate_target,
        "target_hypothesis_application_ratio": application_target_ratio(),
        "proposal_rejection_reason_counts": {},
        "errors": [],
    }
    rejection_reasons: Counter[str] = Counter()

    def propose_argument(
        argument: Argument,
    ) -> tuple[Argument, Hypothesis | None, str | None, int, Counter[str]]:
        record = paragraph_by_argument_id.get(argument.argument_id)
        if record is None:
            return argument, None, "ARGUMENT_OWNER_NOT_FOUND", 0, Counter()
        try:
            raw = llm.propose(argument, record.summary, record.original_content)
            hypothesis, reasons = _best_proposal(
                raw,
                owner_id=argument.argument_id,
                paragraph_id=record.paragraph_id,
                argument_id=argument.argument_id,
                origin=HypothesisOrigin.ARGUMENT,
                fallback_query=argument.source_anchor or argument.source_text,
                original_content=record.original_content,
            )
            return argument, hypothesis, None, len(raw or []), reasons
        except Exception as exc:  # noqa: BLE001
            return argument, None, f"{type(exc).__name__}: {exc}", 0, Counter()

    argument_candidates: list[tuple[Argument, Hypothesis]] = []
    if eligible:
        workers = min(max(1, max_concurrency), len(eligible))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for argument, hypothesis, error, raw_count, reasons in executor.map(
                propose_argument, eligible
            ):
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

    # Rank all Argument candidates. We first retain one candidate per paragraph;
    # additional candidates are kept in a pool and may be used to reach the
    # candidate/application target without fabricating internal hypotheses.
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
    if len(selected_paragraph_ids) != paragraph_target:
        raise HypothesisCoverageError(
            "unable to select target external-hypothesis paragraphs: "
            f"selected={len(selected_paragraph_ids)}, target={paragraph_target}"
        )

    # Candidate registry: paragraph -> [(owner_key, hypothesis)]. Start with the
    # strongest Argument candidate for each covered paragraph.
    candidates_by_paragraph: dict[str, list[tuple[str, Hypothesis]]] = {}
    extra_argument_pool: list[tuple[str, Hypothesis]] = []
    for paragraph_id, values in grouped_argument_candidates.items():
        argument, hypothesis = values[0]
        candidates_by_paragraph[paragraph_id] = [(argument.argument_id, hypothesis)]
        for extra_argument, extra_hypothesis in values[1:2]:
            extra_argument_pool.append(
                (extra_argument.argument_id, extra_hypothesis)
            )
    diagnostics["argument_proposal_accepted_count"] = sum(
        len(values) for values in candidates_by_paragraph.values()
    )

    paragraph_method = getattr(llm, "propose_paragraph", None)

    def propose_paragraph_record(
        record: ParagraphRecord,
    ) -> tuple[ParagraphRecord, Hypothesis, bool, str | None, Counter[str]]:
        hypothesis: Hypothesis | None = None
        reasons: Counter[str] = Counter()
        error: str | None = None
        if callable(paragraph_method):
            try:
                raw = paragraph_method(
                    record.paragraph_id,
                    record.summary,
                    record.original_content,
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
                )
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
        used_llm = hypothesis is not None
        if hypothesis is None:
            fallback = rule_based_external_hypotheses(record, limit=1)
            if not fallback:
                raise HypothesisCoverageError(
                    f"paragraph {record.paragraph_id} has no external verification claim"
                )
            hypothesis = fallback[0]
        return record, hypothesis, used_llm, error, reasons

    uncovered = [
        paragraph_by_id[paragraph_id]
        for paragraph_id in selected_paragraph_ids
        if paragraph_id not in candidates_by_paragraph
    ]
    if uncovered:
        workers = min(max(1, max_concurrency), len(uncovered))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(propose_paragraph_record, uncovered))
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
            if used_llm:
                diagnostics["paragraph_proposal_llm_accepted_count"] = int(
                    diagnostics["paragraph_proposal_llm_accepted_count"]
                ) + 1
            else:
                diagnostics["paragraph_rule_fallback_count"] = int(
                    diagnostics["paragraph_rule_fallback_count"]
                ) + 1
                diagnostics["paragraph_rule_primary_fallback_count"] = int(
                    diagnostics["paragraph_rule_primary_fallback_count"]
                ) + 1
            candidates_by_paragraph[record.paragraph_id] = [
                (paragraph_owner_key(record.paragraph_id), hypothesis)
            ]

    # Add independent second candidates until one applied primary hypothesis per
    # selected paragraph would yield the configured 60-80% application rate.
    candidate_count = sum(len(values) for values in candidates_by_paragraph.values())
    extra_argument_pool.sort(
        key=lambda pair: (
            pair[1].confidence,
            len(pair[1].verification_query),
            pair[1].hypothesis_id,
        ),
        reverse=True,
    )
    for owner_key, hypothesis in extra_argument_pool:
        if candidate_count >= external_candidate_target:
            break
        rows = candidates_by_paragraph[hypothesis.paragraph_id]
        if len(rows) >= 2:
            continue
        if any(_norm(existing.verification_query) == _norm(hypothesis.verification_query) for _, existing in rows):
            continue
        rows.append((owner_key, hypothesis))
        candidate_count += 1
        diagnostics["paragraph_secondary_candidate_count"] = int(
            diagnostics["paragraph_secondary_candidate_count"]
        ) + 1

    ranked_selected = sorted(
        selected_paragraph_ids,
        key=lambda paragraph_id: (
            paragraph_verifiability_score(
                paragraph_by_id[paragraph_id].original_content
            ),
            paragraph_id,
        ),
        reverse=True,
    )
    while candidate_count < external_candidate_target:
        progressed = False
        for paragraph_id in ranked_selected:
            if candidate_count >= external_candidate_target:
                break
            existing = candidates_by_paragraph[paragraph_id]
            if len(existing) >= 2:
                continue
            record = paragraph_by_id[paragraph_id]
            excluded = {row.verification_query for _, row in existing}
            fallback_rows = rule_based_external_hypotheses(
                record,
                limit=2 - len(existing),
                exclude_queries=excluded,
            )
            if not fallback_rows:
                continue
            for hypothesis in fallback_rows:
                if candidate_count >= external_candidate_target or len(existing) >= 2:
                    break
                existing.append((paragraph_owner_key(paragraph_id), hypothesis))
                candidate_count += 1
                progressed = True
                diagnostics["paragraph_rule_fallback_count"] = int(
                    diagnostics["paragraph_rule_fallback_count"]
                ) + 1
                diagnostics["paragraph_rule_secondary_candidate_count"] = int(
                    diagnostics["paragraph_rule_secondary_candidate_count"]
                ) + 1
                diagnostics["paragraph_secondary_candidate_count"] = int(
                    diagnostics["paragraph_secondary_candidate_count"]
                ) + 1
        if not progressed:
            break

    updates: dict[str, list[Hypothesis]] = {}
    seen_hypothesis_ids: set[str] = set()
    for paragraph_id in sorted(candidates_by_paragraph):
        for owner_key, hypothesis in candidates_by_paragraph[paragraph_id]:
            if hypothesis.hypothesis_id in seen_hypothesis_ids:
                continue
            seen_hypothesis_ids.add(hypothesis.hypothesis_id)
            updates.setdefault(owner_key, []).append(hypothesis)

    external_rows = [
        hypothesis
        for rows in updates.values()
        for hypothesis in rows
        if hypothesis.verification_route is VerificationRoute.EXTERNAL_SEARCH
    ]
    covered = {row.paragraph_id for row in external_rows}
    diagnostics["generated_external_hypothesis_count"] = len(external_rows)
    diagnostics["generated_external_hypothesis_paragraph_count"] = len(covered)
    diagnostics["expected_application_rate_if_one_per_paragraph"] = (
        round(len(covered) / len(external_rows), 4) if external_rows else 0.0
    )
    diagnostics["proposal_rejection_reason_counts"] = dict(rejection_reasons)

    if not target_min <= len(covered) <= target_max:
        raise HypothesisCoverageError(
            "external hypothesis paragraph coverage outside target: "
            f"generated={len(covered)}, range={target_min}-{target_max}, "
            f"content_paragraphs={len(content_rows)}, total_paragraphs={len(paragraph_list)}"
        )
    if len(external_rows) < external_candidate_target:
        raise HypothesisCoverageError(
            "external hypothesis candidate count below application-rate plan: "
            f"generated={len(external_rows)}, target={external_candidate_target}, "
            f"paragraphs={len(covered)}"
        )

    return HypothesisGenerationOutcome(
        hypotheses=updates,
        diagnostics=diagnostics,
    )

