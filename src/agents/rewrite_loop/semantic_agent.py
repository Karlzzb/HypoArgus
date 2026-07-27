"""Verdict-aware paragraph rewrite orchestration.

This module consumes the structured eligibility rows produced after
decision_apply.  It deliberately keeps evidence truth semantics separate from
the business decision to edit a paragraph.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import dataclass, field
from time import perf_counter

from agents.rewrite_loop.contract import (
    ParagraphRewritePlan,
    RewriteLlmClient,
    RewriteLoopOutcome,
    RewriteMetadata,
)
from agents.rewrite_loop.eligibility import compute_single_rewrite_eligibility
from agents.rewrite_loop.quality import (
    ProtectedAssertion,
    RewriteQualityResult,
    classify_paragraph_role,
    content_paragraph,
    deterministic_editorial_fallback,
    editorial_opportunity_score,
    extract_protected_assertions,
    quality_review,
    sanitize_editorial_candidate,
)
from domain import (
    Argument,
    ClaimDirection,
    EvidenceDecision,
    EvidenceVerdict,
    HypothesisStatus,
    MergeAction,
    ParagraphRecord,
    ParagraphRole,
    RewriteBlockReason,
    RewriteCertainty,
    RewriteEligibility,
    RewriteMode,
    SessionContext,
    TimeRange,
    VerificationRoute,
)
from infra.retrieval import Source

__all__ = ["RewriteAcceptanceError", "propose_rewrites", "propose_single_paragraph_rewrite"]

_MODE_PRIORITY = {
    RewriteMode.CORRECTION: 0,
    RewriteMode.BALANCED_REWRITE: 1,
    RewriteMode.EVIDENCE_ENHANCEMENT: 2,
    RewriteMode.CAUTIOUS_REWRITE: 3,
    RewriteMode.KEEP_OR_ENHANCE: 4,
    RewriteMode.EDITORIAL_REWRITE: 5,
    RewriteMode.REJECTED_HYPOTHESIS_CONSTRAINT: 6,
}
_CERTAINTY_PRIORITY = {
    RewriteCertainty.HIGH: 0,
    RewriteCertainty.MEDIUM: 1,
    RewriteCertainty.LOW: 2,
    RewriteCertainty.EDITORIAL: 3,
}


class RewriteAcceptanceError(RuntimeError):
    """Raised only when strict KPI enforcement is explicitly enabled."""


def _markdown_structure_violation(
    original: str,
    proposed: str,
    *,
    allow_list_expansion: bool = False,
) -> str | None:
    original_lines = original.splitlines()
    proposed_lines = proposed.splitlines()
    headings = [line for line in original_lines if re.match(r"^\s*#{1,6}\s+", line)]
    if any(line not in proposed_lines for line in headings):
        return "REWRITE_DROPPED_HEADING"
    images = re.findall(r"!\[[^\]]*]\([^)]+\)", original)
    if any(value not in proposed for value in images):
        return "REWRITE_DROPPED_IMAGE"
    original_table_lines = [
        line for line in original_lines if line.lstrip().startswith("|")
    ]
    proposed_table_lines = [
        line for line in proposed_lines if line.lstrip().startswith("|")
    ]
    if len(original_table_lines) != len(proposed_table_lines):
        if original_table_lines:
            return "REWRITE_CHANGED_TABLE_STRUCTURE"
    if original_table_lines:
        for original_row, proposed_row in zip(
            original_table_lines, proposed_table_lines, strict=True
        ):
            if original_row.count("|") != proposed_row.count("|"):
                return "REWRITE_CHANGED_TABLE_COLUMNS"
        if original.count("<br>") != proposed.count("<br>"):
            return "REWRITE_CHANGED_TABLE_CELL_BREAKS"
        proposed_indices = [
            index
            for index, line in enumerate(proposed_lines)
            if line.lstrip().startswith("|")
        ]
        if proposed_indices:
            start, end = min(proposed_indices), max(proposed_indices)
            if any(
                line.strip() and not line.lstrip().startswith("|")
                for line in proposed_lines[start : end + 1]
            ):
                return "REWRITE_BROKEN_TABLE_ROW"
    original_markers = [
        match.group(1)
        for line in original_lines
        if (match := re.match(r"^\s*((?:[-*+]\s)|(?:\d+[.)]\s))", line))
    ]
    proposed_markers = [
        match.group(1)
        for line in proposed_lines
        if (match := re.match(r"^\s*((?:[-*+]\s)|(?:\d+[.)]\s))", line))
    ]
    if original_markers != proposed_markers and not allow_list_expansion:
        return "REWRITE_CHANGED_LIST_STRUCTURE"
    return None


def _review_candidate(
    original: str,
    proposed: str,
    *,
    plan: ParagraphRewritePlan,
    sources: list[Source],
    deterministic_change_type: str | None = None,
) -> RewriteQualityResult:
    """Run structural and semantic quality gates as one final decision."""

    protected = [
        ProtectedAssertion.model_validate(value)
        for value in plan.protected_assertions
    ]
    result = quality_review(
        original,
        proposed,
        mode=plan.primary_mode,
        sources=sources,
        protected_assertions=protected,
        authorized_corrections=plan.authorized_corrections,
        paragraph_role=plan.paragraph_role,
        certainty_level=plan.certainty_level,
        claim_evidence_map=plan.claim_evidence_map,
        deterministic_change_type=deterministic_change_type,
    )
    if not proposed.strip():
        return result
    structural = _markdown_structure_violation(
        original,
        proposed,
        allow_list_expansion=bool(
            deterministic_change_type
            and deterministic_change_type
            in {
                "COURSE_FIELD_STRUCTURAL_REWRITE",
                "NARRATIVE_REQUIREMENT_RESTRUCTURE",
                "NUMBERED_SECTION_STRUCTURAL_REWRITE",
                "TABLE_SUMMARY_STRUCTURAL_REWRITE",
                "COURSE_SETTING_STRUCTURAL_REWRITE",
                "PRACTICE_SECTION_STRUCTURAL_REWRITE",
                "DENSE_CLAUSE_RESTRUCTURE",
                "ENTITY_LIST_STRUCTURAL_REWRITE",
                "ADMISSION_REQUIREMENT_STRUCTURAL_REWRITE",
                "PROGRAM_DURATION_DEGREE_STRUCTURAL_REWRITE",
                "TABLE_NOTE_STRUCTURAL_REWRITE",
            }
        ),
    )
    if structural is None:
        return result
    return RewriteQualityResult(
        valid=False,
        substantive=result.substantive,
        text=result.text,
        violations=list(dict.fromkeys([*result.violations, structural])),
        assertions_added=result.assertions_added,
        assertion_citation_map=result.assertion_citation_map,
        quality_grade=result.quality_grade,
    )


def _content_paragraph(text: str) -> bool:
    """Compatibility alias for the shared paragraph classifier."""

    return content_paragraph(text)


@dataclass(frozen=True)
class _ParagraphRunResult:
    index: int
    paragraph_id: str
    text: str | None
    calls: int
    failure: str | None
    quality_violations: list[str] = field(default_factory=list)
    assertions_added: list[str] = field(default_factory=list)
    assertion_citation_map: dict[str, list[str]] = field(default_factory=dict)
    fallback_used: bool = False
    returned_text: bool = False
    no_op_observed: bool = False
    quality_grade: str = "NO_OP"
    applied_hypothesis_ids: list[str] = field(default_factory=list)
    applied_route: VerificationRoute | None = None
    applied_mode: RewriteMode | None = None
    action_executor_calls: int = 0
    action_executor_successes: int = 0


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _build_plan(
    paragraph_id: str,
    rows: list[RewriteEligibility],
    decisions: dict[str, EvidenceDecision] | None = None,
) -> ParagraphRewritePlan:
    modes = _unique(
        [row.rewrite_mode.value for row in rows if row.rewrite_mode is not None]
    )
    mode_values = [RewriteMode(value) for value in modes]
    actionable = [
        mode
        for mode in mode_values
        if mode is not RewriteMode.REJECTED_HYPOTHESIS_CONSTRAINT
    ]
    primary = min(
        actionable or [RewriteMode.EDITORIAL_REWRITE],
        key=lambda value: _MODE_PRIORITY[value],
    )
    certainties = [row.certainty_level for row in rows]
    certainty = (
        min(certainties, key=lambda value: _CERTAINTY_PRIORITY[value])
        if certainties
        else RewriteCertainty.EDITORIAL
    )
    decision_rows: list[dict[str, object]] = []
    for row in rows:
        decision = (decisions or {}).get(row.item_id)
        decision_rows.append(
            {
                "item_id": row.item_id,
                "target_text": (
                    row.target_text
                    or (decision.target_text if decision is not None else "")
                ),
                "effective_verdict": (
                    row.effective_verdict.value.upper()
                    if row.effective_verdict is not None
                    else "NO_EVIDENCE"
                ),
                "judgment_mode": (
                    decision.judgment_mode.value if decision is not None else ""
                ),
                "evidence_role": (
                    decision.evidence_role.value if decision is not None else ""
                ),
                "reason": decision.reason if decision is not None else row.trigger_reason,
                "rewrite_mode": (
                    row.rewrite_mode.value if row.rewrite_mode is not None else ""
                ),
                "selected_action": row.selected_action,
                "evidence_requirement": row.evidence_requirement,
                "verification_route": row.verification_route.value,
            }
        )
    forward_decisions = [
        value
        for value, row in zip(decision_rows, rows, strict=True)
        if row.claim_direction is ClaimDirection.FORWARD_ORIGINAL_CLAIM
    ]
    reverse_decisions = [
        value
        for value, row in zip(decision_rows, rows, strict=True)
        if row.claim_direction is ClaimDirection.REVERSE_REVISION_HYPOTHESIS
    ]
    positive_ids = _unique(
        [
            value
            for row in rows
            for value in [
                *row.positive_citation_ids,
                *row.supporting_citation_ids,
            ]
        ]
    )
    negative_ids = _unique(
        [
            value
            for row in rows
            for value in [
                *row.negative_citation_ids,
                *row.refuting_citation_ids,
            ]
        ]
    )
    conflicting_ids = _unique(
        [value for row in rows for value in row.conflicting_citation_ids]
    )
    claim_evidence_map: dict[str, dict[str, object]] = {}
    for row in rows:
        decision = (decisions or {}).get(row.item_id)
        allowed_ids = _unique([
            *row.positive_citation_ids,
            *row.negative_citation_ids,
            *row.conflicting_citation_ids,
        ])
        claim_evidence_map[row.item_id] = {
            "target_text": (
                row.target_text
                or (decision.target_text if decision is not None else "")
            ),
            "effective_verdict": (
                row.effective_verdict.value.upper()
                if row.effective_verdict is not None
                else "NO_EVIDENCE"
            ),
            "claim_direction": row.claim_direction.value,
            "allowed_citation_ids": allowed_ids,
            "judgment_mode": (
                decision.judgment_mode.value if decision is not None else ""
            ),
            "evidence_role": (
                decision.evidence_role.value if decision is not None else ""
            ),
            "rationale_sufficient": (
                bool(decision.rationale_sufficient) if decision is not None else False
            ),
            "selected_action": row.selected_action,
            "evidence_requirement": row.evidence_requirement,
            "verification_route": row.verification_route.value,
        }
    return ParagraphRewritePlan(
        paragraph_id=paragraph_id,
        primary_mode=primary,
        rewrite_modes=mode_values,
        claim_directions=list(
            dict.fromkeys(row.claim_direction for row in rows)
        ),
        forward_item_ids=_unique(
            [
                row.item_id
                for row in rows
                if row.claim_direction is ClaimDirection.FORWARD_ORIGINAL_CLAIM
            ]
        ),
        reverse_hypothesis_ids=_unique(
            [
                row.hypothesis_id
                for row in rows
                if row.claim_direction
                is ClaimDirection.REVERSE_REVISION_HYPOTHESIS
                and row.hypothesis_id
            ]
        ),
        positive_citation_ids=positive_ids,
        negative_citation_ids=negative_ids,
        conflicting_citation_ids=conflicting_ids,
        rejected_hypothesis_ids=_unique(
            [
                row.hypothesis_id
                for row in rows
                if row.rewrite_mode
                is RewriteMode.REJECTED_HYPOTHESIS_CONSTRAINT
                and row.hypothesis_id
            ]
        ),
        allowed_assertions=_unique(
            [value for row in rows for value in row.allowed_assertions]
        ),
        forbidden_assertions=_unique(
            [value for row in rows for value in row.forbidden_assertions]
        ),
        trigger_reasons=_unique([row.trigger_reason for row in rows]),
        certainty_level=certainty,
        diagnosis=_unique([row.trigger_reason for row in rows]),
        forward_decisions=forward_decisions,
        reverse_decisions=reverse_decisions,
        supported_evidence=positive_ids,
        refuting_evidence=negative_ids,
        conflicting_evidence=conflicting_ids,
        claim_evidence_map=claim_evidence_map,
        selected_actions={
            row.item_id: row.selected_action
            for row in rows
            if row.selected_action
        },
        evidence_requirements={
            row.item_id: row.evidence_requirement
            for row in rows
            if row.evidence_requirement
        },
        authorized_corrections=_unique(
            [
                decision.target_text
                for row in rows
                if row.claim_direction is ClaimDirection.FORWARD_ORIGINAL_CLAIM
                and row.effective_verdict is EvidenceVerdict.REFUTED
                and row.negative_citation_ids
                and (decision := (decisions or {}).get(row.item_id)) is not None
                and decision.target_text
            ]
        ),
    )


def _sources_for_plan(
    rows: list[RewriteEligibility],
    citations: dict[str, list[Source]],
    plan: ParagraphRewritePlan,
) -> list[Source]:
    wanted_order = _unique(
        [
            *plan.positive_citation_ids,
            *plan.negative_citation_ids,
            *plan.conflicting_citation_ids,
        ]
    )
    wanted = set(wanted_order)
    found: dict[str, Source] = {}
    for row in rows:
        for source in citations.get(row.item_id, []):
            if (
                source.admission_status == "ACCEPTED"
                and source.source_id in wanted
            ):
                found.setdefault(source.source_id, source)
    return [found[value] for value in wanted_order if value in found]


def _invoke_rewrite(
    llm: RewriteLlmClient,
    *,
    record: ParagraphRecord,
    arguments: list[Argument],
    sources: list[Source],
    session_context: SessionContext,
    query_time_range: TimeRange,
    previous: str | None,
    reasons: dict[str, str],
    plan: ParagraphRewritePlan,
) -> str | None:
    if plan.primary_mode is RewriteMode.EDITORIAL_REWRITE and not sources:
        safe_editorial = getattr(llm, "propose_safe_editorial", None)
        if callable(safe_editorial):
            try:
                return safe_editorial(
                    record.paragraph_id,
                    record.summary,
                    record.original_content,
                    arguments,
                    "；".join(plan.diagnosis or plan.trigger_reasons),
                    "；".join(_unique(list(reasons.values()))),
                    session_context,
                    query_time_range,
                    previous,
                    plan,
                )
            except TypeError:
                try:
                    return safe_editorial(
                        record.paragraph_id,
                        record.summary,
                        record.original_content,
                        arguments,
                        "；".join(plan.diagnosis or plan.trigger_reasons),
                        "；".join(_unique(list(reasons.values()))),
                        session_context,
                        query_time_range,
                        previous,
                    )
                except TypeError:
                    # Older third-party clients may expose a pre-refactor seam.
                    pass
    try:
        return llm.propose_rewrite(
            record.paragraph_id,
            record.summary,
            record.original_content,
            arguments,
            sources,
            session_context,
            query_time_range,
            previous,
            reasons,
            plan,
        )
    except TypeError as exc:
        # Third-party/offline spies written against the previous protocol stay
        # usable while production receives the new structured plan.
        if "positional" not in str(exc) and "rewrite_plan" not in str(exc):
            raise
        return llm.propose_rewrite(
            record.paragraph_id,
            record.summary,
            record.original_content,
            arguments,
            sources,
            session_context,
            query_time_range,
            previous,
            reasons,
        )


def _metadata(
    paragraph_id: str,
    rows: list[RewriteEligibility],
    plan: ParagraphRewritePlan,
    reasons: dict[str, str],
) -> RewriteMetadata:
    source_ids = _unique(
        [
            *plan.positive_citation_ids,
            *plan.negative_citation_ids,
            *plan.conflicting_citation_ids,
        ]
    )
    return RewriteMetadata(
        paragraph_id=paragraph_id,
        rewrite_type="EVIDENCE_BACKED" if source_ids else "SAFE_EDITORIAL",
        rewrite_mode=plan.primary_mode,
        claim_directions=plan.claim_directions,
        hypothesis_ids=_unique([row.hypothesis_id for row in rows]),
        argument_ids=_unique([row.argument_id for row in rows]),
        source_ids=source_ids,
        negative_source_ids=plan.negative_citation_ids,
        conflicting_source_ids=plan.conflicting_citation_ids,
        rejected_hypothesis_ids=plan.rejected_hypothesis_ids,
        decision_reason="；".join(_unique(list(reasons.values()))),
    )


def propose_rewrites(
    argument_tree: list[Argument],
    citations: dict[str, list[Source]],
    evidence_decisions: dict[str, EvidenceDecision],
    paragraph_list: list[ParagraphRecord],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient,
    *,
    rewrite_eligibilities: list[RewriteEligibility],
) -> RewriteLoopOutcome:
    """Generate substantive text only from judged, actionable hypotheses.

    There is no paragraph quota recovery in this function. Every substantive
    candidate must use ``VerificationRoute.EXTERNAL_SEARCH``, have a real
    SearchAgent decision, and be consumed through the corresponding Judgment
    action. A paragraph without that complete chain cannot enter
    ``proposed_rewrites``.
    """

    started = perf_counter()
    deduped: dict[tuple[str, str], RewriteEligibility] = {}
    for row in rewrite_eligibilities:
        identity = (row.paragraph_id, row.hypothesis_id or row.item_id)
        deduped[identity] = row
    rows = list(deduped.values())

    hypothesis_rows_for_gate = [row for row in rows if row.hypothesis_id]
    internal_hypothesis_ids_for_gate = sorted(
        {
            row.hypothesis_id
            for row in hypothesis_rows_for_gate
            if row.verification_route is not VerificationRoute.EXTERNAL_SEARCH
        }
    )
    if internal_hypothesis_ids_for_gate:
        raise RuntimeError(
            "DOCUMENT_INTERNAL_HYPOTHESIS_DISABLED: "
            + ",".join(internal_hypothesis_ids_for_gate)
        )

    external_hypothesis_ids_for_gate = {
        row.hypothesis_id for row in hypothesis_rows_for_gate
    }
    missing_search_decisions = sorted(
        hypothesis_id
        for hypothesis_id in external_hypothesis_ids_for_gate
        if hypothesis_id not in evidence_decisions
        or "MISSING_SEARCH_AGENT_DECISION"
        in set(evidence_decisions[hypothesis_id].warnings)
    )
    if missing_search_decisions:
        raise RuntimeError(
            "EXTERNAL_HYPOTHESIS_SEARCH_INCOMPLETE: "
            + ",".join(missing_search_decisions)
        )

    paragraph_by_id = {row.paragraph_id: row for row in paragraph_list}
    argument_by_id = {row.argument_id: row for row in argument_tree}
    document_context = [row.original_content for row in paragraph_list]

    all_rows_by_paragraph: dict[str, list[RewriteEligibility]] = {}
    for row in rows:
        if row.paragraph_id:
            all_rows_by_paragraph.setdefault(row.paragraph_id, []).append(row)

    actionable_candidates_by_paragraph: dict[str, list[RewriteEligibility]] = {}
    for row in rows:
        if row.eligible and row.hypothesis_id and row.paragraph_id:
            actionable_candidates_by_paragraph.setdefault(
                row.paragraph_id, []
            ).append(row)

    # Rank every actionable external hypothesis per paragraph.  The writer still
    # applies at most one hypothesis to the final paragraph, but when the first
    # candidate produces an empty/no-op/quality-rejected draft the next fully
    # searched and judged candidate is attempted.  The previous implementation
    # discarded those secondary candidates before generation, which made a
    # 42-candidate funnel collapse to only a few successful paragraphs.
    actionable_by_paragraph: dict[str, list[RewriteEligibility]] = {}
    for paragraph_id, candidates in actionable_candidates_by_paragraph.items():
        actionable_by_paragraph[paragraph_id] = sorted(
            candidates,
            key=lambda row: (
                _MODE_PRIORITY.get(row.rewrite_mode, 99),
                _CERTAINTY_PRIORITY.get(row.certainty_level, 99),
                -len(
                    {
                        *row.positive_citation_ids,
                        *row.negative_citation_ids,
                        *row.conflicting_citation_ids,
                    }
                ),
                row.hypothesis_id,
            ),
        )

    max_attempts = max(
        1, int(os.environ.get("HYPOARGUS_MAX_REWRITE_ATTEMPTS_PER_PARAGRAPH", "2"))
    )

    def prepare_plan(
        record: ParagraphRecord,
        selected: list[RewriteEligibility],
    ) -> tuple[ParagraphRewritePlan, list[Source], dict[str, str]]:
        # Forward decisions and explicitly refuted hypotheses may constrain the
        # selected action, but they cannot become applied hypothesis IDs.
        context_rows = [
            row
            for row in all_rows_by_paragraph.get(record.paragraph_id, [])
            if row.claim_direction is ClaimDirection.FORWARD_ORIGINAL_CLAIM
            or row.rewrite_mode is RewriteMode.REJECTED_HYPOTHESIS_CONSTRAINT
        ]
        plan_row_map: dict[tuple[str, str], RewriteEligibility] = {}
        for value in [*selected, *context_rows]:
            plan_row_map[(value.paragraph_id, value.hypothesis_id or value.item_id)] = value
        plan_rows = list(plan_row_map.values())
        plan = _build_plan(record.paragraph_id, plan_rows, evidence_decisions)
        inferred_role = classify_paragraph_role(record.original_content)
        role = (
            inferred_role
            if inferred_role in {ParagraphRole.APPENDIX, ParagraphRole.METADATA}
            else record.role
            if record.role is not ParagraphRole.UNKNOWN
            else inferred_role
        )
        sources = _sources_for_plan(plan_rows, citations, plan)
        plan = plan.model_copy(
            update={
                "paragraph_role": role,
                "citation_map": {
                    source.source_id: {
                        "title": source.title or "",
                        "url": source.locator or "",
                        "quote": source.snippet,
                    }
                    for source in sources
                },
                "protected_assertions": [
                    value.model_dump(mode="json")
                    for value in extract_protected_assertions(
                        record.original_content, document_context=document_context
                    )
                ],
            }
        )
        reasons = {
            row.item_id: evidence_decisions[row.item_id].reason
            for row in plan_rows
            if row.item_id in evidence_decisions
            and evidence_decisions[row.item_id].reason
        }
        return plan, sources, reasons

    def run_one(index: int, record: ParagraphRecord) -> _ParagraphRunResult:
        selected = [
            row
            for row in actionable_by_paragraph.get(record.paragraph_id, [])
            if row.verification_route is VerificationRoute.EXTERNAL_SEARCH
        ]
        arguments = [
            argument_by_id[value]
            for value in record.argument_tree_ids
            if value in argument_by_id
        ]
        returned_text = False
        calls = 0
        failure_trail: list[str] = []
        final_violations: list[str] = []
        action_executor_calls = 0
        action_executor_successes = 0

        # Try ranked, independently searched/judged hypotheses one by one.  A
        # paragraph is counted once and the first quality-passing hypothesis is
        # the sole applied hypothesis.  No direct/original-text fallback exists.
        for candidate_index, row in enumerate(selected):
            plan, sources, reasons = prepare_plan(record, [row])
            last_candidate = ""
            last_violations: list[str] = []
            for attempt in range(1, max_attempts + 1):
                calls += 1
                if attempt == 1:
                    attempt_plan = plan
                else:
                    # The last attempt is action-only: it must visibly execute
                    # the selected Judgment action instead of producing another
                    # broad paraphrase or returning the original paragraph.
                    variant = (
                        "ACTION_ONLY_RETRY"
                        if attempt == max_attempts
                        else "COMPACT_RETRY"
                    )
                    attempt_plan = plan.model_copy(
                        update={
                            "prompt_variant": variant,
                            "retry_candidate": last_candidate,
                            "retry_violations": list(last_violations),
                        }
                    )
                try:
                    proposed = _invoke_rewrite(
                        llm,
                        record=record,
                        arguments=arguments,
                        sources=sources,
                        session_context=session_context,
                        query_time_range=query_time_range,
                        previous=(
                            paragraph_list[index - 1].original_content
                            if index > 0
                            else None
                        ),
                        reasons=reasons,
                        plan=attempt_plan,
                    )
                    candidate = (proposed or "").strip()
                    last_candidate = candidate
                    returned_text = returned_text or bool(candidate)
                    review = _review_candidate(
                        record.original_content,
                        candidate,
                        plan=plan,
                        sources=sources,
                    )
                    last_violations = list(review.violations)
                    final_violations = list(last_violations)
                    if review.valid and review.substantive:
                        return _ParagraphRunResult(
                            index=index,
                            paragraph_id=record.paragraph_id,
                            text=review.text,
                            calls=calls,
                            failure=None,
                            quality_violations=[],
                            assertions_added=review.assertions_added,
                            assertion_citation_map=review.assertion_citation_map,
                            returned_text=returned_text,
                            quality_grade=review.quality_grade,
                            applied_hypothesis_ids=[row.hypothesis_id],
                            applied_route=VerificationRoute.EXTERNAL_SEARCH,
                            applied_mode=plan.primary_mode,
                            action_executor_calls=action_executor_calls,
                            action_executor_successes=action_executor_successes,
                        )
                except Exception as exc:  # noqa: BLE001
                    last_violations = [f"{type(exc).__name__}: {exc}"]
                    final_violations = list(last_violations)

            action_executor = getattr(llm, "execute_judgment_action", None)
            if callable(action_executor):
                action_executor_calls += 1
                calls += 1
                executor_plan = plan.model_copy(
                    update={
                        "prompt_variant": "JUDGMENT_ACTION_EXECUTOR",
                        "retry_candidate": last_candidate,
                        "retry_violations": list(last_violations),
                    }
                )
                try:
                    proposed = action_executor(
                        record.paragraph_id,
                        record.summary,
                        record.original_content,
                        arguments,
                        sources,
                        session_context,
                        query_time_range,
                        (
                            paragraph_list[index - 1].original_content
                            if index > 0
                            else None
                        ),
                        reasons,
                        executor_plan,
                    )
                    candidate = (proposed or "").strip()
                    last_candidate = candidate
                    returned_text = returned_text or bool(candidate)
                    review = _review_candidate(
                        record.original_content,
                        candidate,
                        plan=plan,
                        sources=sources,
                    )
                    last_violations = list(review.violations)
                    final_violations = list(last_violations)
                    if review.valid and review.substantive:
                        action_executor_successes += 1
                        return _ParagraphRunResult(
                            index=index,
                            paragraph_id=record.paragraph_id,
                            text=review.text,
                            calls=calls,
                            failure=None,
                            quality_violations=[],
                            assertions_added=review.assertions_added,
                            assertion_citation_map=review.assertion_citation_map,
                            returned_text=returned_text,
                            quality_grade=review.quality_grade,
                            applied_hypothesis_ids=[row.hypothesis_id],
                            applied_route=VerificationRoute.EXTERNAL_SEARCH,
                            applied_mode=plan.primary_mode,
                            action_executor_calls=action_executor_calls,
                            action_executor_successes=action_executor_successes,
                        )
                except Exception as exc:  # noqa: BLE001
                    last_violations = [f"{type(exc).__name__}: {exc}"]
                    final_violations = list(last_violations)

            failure_trail.append(
                f"{row.hypothesis_id}:"
                + ("|".join(last_violations) or "HYPOTHESIS_ACTION_NOT_APPLIED")
            )
            # Continue to the next fully judged candidate for the same paragraph.
            # This does not inflate applied count because only a successful row
            # is returned and recorded.
            if candidate_index + 1 < len(selected):
                continue

        # DOCUMENT_INTERNAL candidates are intentionally not executable in
        # production. Every substantive rewrite must have passed SearchAgent.
        return _ParagraphRunResult(
            index=index,
            paragraph_id=record.paragraph_id,
            text=None,
            calls=calls,
            failure=";".join(failure_trail) or "HYPOTHESIS_ACTION_NOT_APPLIED",
            quality_violations=final_violations,
            returned_text=returned_text,
            quality_grade="NO_OP",
            action_executor_calls=action_executor_calls,
            action_executor_successes=action_executor_successes,
        )

    completed: dict[int, _ParagraphRunResult] = {}
    work = [
        (index, record)
        for index, record in enumerate(paragraph_list)
        if record.paragraph_id in actionable_by_paragraph
    ]
    configured = max(1, int(os.environ.get("HYPOARGUS_REWRITE_CONCURRENCY", "8")))
    if work:
        with ThreadPoolExecutor(
            max_workers=min(configured, len(work)),
            thread_name_prefix="hypoargus-rewrite",
        ) as executor:
            futures = {
                executor.submit(copy_context().run, run_one, index, record): index
                for index, record in work
            }
            for future in as_completed(futures):
                result = future.result()
                completed[result.index] = result

    proposed = {
        result.paragraph_id: result.text
        for _, result in sorted(completed.items())
        if result.text and result.applied_hypothesis_ids
    }
    metadata: dict[str, RewriteMetadata] = {}
    for result in completed.values():
        if result.paragraph_id not in proposed:
            continue
        applied_rows = [
            row
            for row in actionable_by_paragraph[result.paragraph_id]
            if row.hypothesis_id in set(result.applied_hypothesis_ids)
        ]
        plan, sources, reasons = prepare_plan(
            paragraph_by_id[result.paragraph_id], applied_rows
        )
        if result.applied_route is not VerificationRoute.EXTERNAL_SEARCH:
            raise RuntimeError(
                "SUBSTANTIVE_REWRITE_REQUIRES_EXTERNAL_SEARCH: "
                f"paragraph={result.paragraph_id}, route={result.applied_route}"
            )
        value = _metadata(result.paragraph_id, applied_rows, plan, reasons)
        value = value.model_copy(
            update={
                "rewrite_type": (
                    "EVIDENCE_BACKED" if sources else "JUDGMENT_DRIVEN"
                ),
                "rewrite_mode": result.applied_mode or plan.primary_mode,
                "hypothesis_ids": list(result.applied_hypothesis_ids),
                "argument_ids": _unique([row.argument_id for row in applied_rows]),
                "source_ids": _unique(
                    [
                        *plan.positive_citation_ids,
                        *plan.negative_citation_ids,
                        *plan.conflicting_citation_ids,
                    ]
                ),
                "negative_source_ids": plan.negative_citation_ids,
                "conflicting_source_ids": plan.conflicting_citation_ids,
                "decision_reason": (
                    "；".join(_unique(list(reasons.values())))
                    or "外部检索裁决已授权执行该假说的预声明正文动作。"
                ),
                "quality_status": "PASSED",
                "quality_grade": result.quality_grade,
                "quality_violations": [],
                "assertions_added": result.assertions_added,
                "assertion_citation_map": result.assertion_citation_map,
                "fallback_used": False,
            }
        )
        metadata[result.paragraph_id] = value

    # Production invariant: the document-level pipeline must never report a
    # substantive result from the retired DOCUMENT_INTERNAL route.
    invalid_routes = [
        paragraph_id
        for paragraph_id, value in metadata.items()
        if value.rewrite_type == "DOCUMENT_INTERNAL"
    ]
    if invalid_routes:
        raise RuntimeError(
            "DOCUMENT_INTERNAL_SUBSTANTIVE_REWRITE_DISABLED: "
            + ",".join(sorted(invalid_routes))
        )

    quality_rejections = {
        result.paragraph_id: result.failure
        for result in completed.values()
        if not result.text and result.failure
    }
    runtime_failures = {
        paragraph_id: reason
        for paragraph_id, reason in quality_rejections.items()
        if re.search(r"(?:Error|Exception|Timeout|Connection|Traceback)", reason)
    }
    errors = [
        f"[rewrite_loop] {paragraph_id}: {reason}"
        for paragraph_id, reason in runtime_failures.items()
    ]
    blocked = Counter(
        row.blocked_reason.value
        for row in rows
        if row.blocked_reason is not None
    )
    for reason in quality_rejections.values():
        if "NO_OP_REWRITE" in reason:
            blocked[RewriteBlockReason.NO_OP_REWRITE.value] += 1
        else:
            blocked[RewriteBlockReason.REWRITE_QUALITY_REJECTED.value] += 1

    hypothesis_rows = [row for row in rows if row.hypothesis_id]
    hypothesis_ids = {row.hypothesis_id for row in hypothesis_rows}
    external_ids = {
        row.hypothesis_id
        for row in hypothesis_rows
        if row.verification_route is VerificationRoute.EXTERNAL_SEARCH
    }
    internal_ids = hypothesis_ids - external_ids
    applied_ids = {
        hypothesis_id
        for result in completed.values()
        for hypothesis_id in result.applied_hypothesis_ids
        if result.text
    }
    applied_external = applied_ids & external_ids
    applied_internal = applied_ids & internal_ids
    searched_ids = {
        hypothesis_id
        for hypothesis_id in external_ids & set(evidence_decisions)
        if "MISSING_SEARCH_AGENT_DECISION"
        not in set(evidence_decisions[hypothesis_id].warnings)
    }
    internally_verified_ids = internal_ids & set(evidence_decisions)
    judged_ids = hypothesis_ids & set(evidence_decisions)
    actionable_ids = {row.hypothesis_id for row in hypothesis_rows if row.eligible}
    decision_actionable_ids = {
        row.hypothesis_id for row in hypothesis_rows if row.decision_actionable
    }
    external_decision_actionable = decision_actionable_ids & external_ids
    internal_decision_actionable = decision_actionable_ids & internal_ids
    generated_hypothesis_paragraphs = {
        row.paragraph_id for row in hypothesis_rows if row.paragraph_id
    }
    content_count = sum(
        _content_paragraph(row.original_content) for row in paragraph_list
    )
    proposed_ids = set(proposed)
    substantive_without_hypothesis = sum(
        not metadata[paragraph_id].hypothesis_ids for paragraph_id in proposed
    )

    hypothesis_status_counts = Counter(row.hypothesis_status.value for row in hypothesis_rows)
    direction_counts = Counter(row.claim_direction.value for row in rows)
    forward_verdict_counts: Counter[str] = Counter()
    reverse_verdict_counts: Counter[str] = Counter()
    for row in rows:
        verdict = (
            row.effective_verdict.value.upper()
            if row.effective_verdict is not None
            else "NO_EVIDENCE"
        )
        (
            forward_verdict_counts
            if row.claim_direction is ClaimDirection.FORWARD_ORIGINAL_CLAIM
            else reverse_verdict_counts
        )[verdict] += 1
    decision_counts = Counter(
        decision.effective_verdict for decision in evidence_decisions.values()
    )
    generated_mode_counts = Counter(
        value.rewrite_mode.value
        for value in metadata.values()
        if value.rewrite_mode is not None
    )
    no_rewrite_reasons: dict[str, str] = {}
    for paragraph in paragraph_list:
        if paragraph.paragraph_id in proposed:
            continue
        if paragraph.paragraph_id in quality_rejections:
            no_rewrite_reasons[paragraph.paragraph_id] = quality_rejections[
                paragraph.paragraph_id
            ]
        elif paragraph.paragraph_id not in generated_hypothesis_paragraphs:
            no_rewrite_reasons[paragraph.paragraph_id] = (
                RewriteBlockReason.NO_CANDIDATE_HYPOTHESIS.value
            )
        else:
            no_rewrite_reasons[paragraph.paragraph_id] = (
                RewriteBlockReason.HYPOTHESIS_NOT_SUPPORTED.value
            )

    full_coverage = (
        len(proposed_ids) / len(paragraph_list) if paragraph_list else 0.0
    )
    content_coverage = len(proposed_ids) / content_count if content_count else 0.0
    external_application_rate = (
        len(applied_external) / len(external_ids) if external_ids else 0.0
    )
    acceptance_failures: list[str] = []
    if len(paragraph_list) >= 10:
        if not 0.60 <= full_coverage <= 0.80:
            acceptance_failures.append(
                f"FULL_REWRITE_COVERAGE={full_coverage:.4f}"
            )
        if not 0.60 <= content_coverage <= 0.80:
            acceptance_failures.append(
                f"CONTENT_REWRITE_COVERAGE={content_coverage:.4f}"
            )
        if not 0.60 <= external_application_rate <= 0.80:
            acceptance_failures.append(
                f"EXTERNAL_HYPOTHESIS_APPLICATION_RATE={external_application_rate:.4f}"
            )
        if internal_ids or applied_internal:
            acceptance_failures.append("DOCUMENT_INTERNAL_PATH_USED")
        if substantive_without_hypothesis:
            acceptance_failures.append(
                f"SUBSTANTIVE_WITHOUT_HYPOTHESIS={substantive_without_hypothesis}"
            )
        if len(searched_ids) != len(external_ids):
            acceptance_failures.append(
                f"SEARCH_COMPLETION={len(searched_ids)}/{len(external_ids)}"
            )

    # Coverage/application percentages are launch KPIs, not integrity
    # invariants.  Always return the real result and diagnostics by default so
    # a low-conversion run can be inspected instead of losing its trace.  Teams
    # that need CI-style hard enforcement can opt in explicitly.
    strict_acceptance = str(
        os.environ.get("HYPOARGUS_STRICT_REWRITE_ACCEPTANCE", "0")
    ).strip().casefold() in {"1", "true", "yes", "on"}
    if acceptance_failures and strict_acceptance:
        raise RewriteAcceptanceError(
            "rewrite acceptance target unmet: "
            + "; ".join(acceptance_failures)
            + f"; proposed_paragraphs={len(proposed_ids)}"
            + f"; external_hypotheses={len(external_ids)}"
            + f"; applied_external={len(applied_external)}"
        )

    elapsed_ms = int((perf_counter() - started) * 1000)
    return RewriteLoopOutcome(
        proposed_rewrites=proposed,
        rewrite_metadata=metadata,
        errors=errors,
        paragraph_count=len(paragraph_list),
        total_paragraph_count=len(paragraph_list),
        content_paragraph_count=content_count,
        planned_paragraph_count=len(generated_hypothesis_paragraphs),
        diagnosed_paragraph_count=len(generated_hypothesis_paragraphs),
        argument_count=len(argument_tree),
        hypothesis_count=len(hypothesis_ids),
        reverse_item_count=len(hypothesis_ids),
        task_decision_count=len(evidence_decisions),
        hypothesis_decision_count=len(judged_ids),
        supported_decision_count=decision_counts[EvidenceVerdict.SUPPORTED],
        refuted_decision_count=decision_counts[EvidenceVerdict.REFUTED],
        conflict_decision_count=decision_counts[EvidenceVerdict.CONFLICT],
        inconclusive_decision_count=decision_counts[EvidenceVerdict.INCONCLUSIVE],
        supporting_citation_id_count=len(
            {
                citation_id
                for decision in evidence_decisions.values()
                for citation_id in decision.supporting_citation_ids
            }
        ),
        mapped_source_count=sum(len(value) for value in citations.values()),
        admitted_citation_count=len(
            {
                source.source_id
                for values in citations.values()
                for source in values
                if source.admission_status == "ACCEPTED"
            }
        ),
        supported_hypothesis_count=hypothesis_status_counts[HypothesisStatus.SUPPORTED.value],
        supported_hypothesis_count_after_apply=hypothesis_status_counts[HypothesisStatus.SUPPORTED.value],
        pending_hypothesis_count=hypothesis_status_counts[HypothesisStatus.PENDING.value],
        pending_hypothesis_count_after_apply=hypothesis_status_counts[HypothesisStatus.PENDING.value],
        refuted_hypothesis_count=hypothesis_status_counts[HypothesisStatus.REFUTED.value],
        refuted_hypothesis_count_after_apply=hypothesis_status_counts[HypothesisStatus.REFUTED.value],
        doubtful_hypothesis_count=hypothesis_status_counts[HypothesisStatus.DOUBTFUL.value],
        doubtful_hypothesis_count_after_apply=hypothesis_status_counts[HypothesisStatus.DOUBTFUL.value],
        activated_hypothesis_count=len(actionable_ids),
        eligible_hypothesis_count=len(actionable_ids),
        eligible_paragraph_count=len(actionable_by_paragraph),
        rewrite_candidate_paragraph_count=len(completed),
        generated_rewrite_count=len(proposed),
        returned_text_count=len(proposed),
        substantive_rewrite_count=len(proposed),
        editorial_minor_count=0,
        no_op_rewrite_count=sum(
            "NO_OP_REWRITE" in reason for reason in quality_rejections.values()
        ),
        failed_rewrite_count=len(runtime_failures),
        final_failed_count=len(runtime_failures),
        audited_skip_count=max(0, len(quality_rejections) - len(runtime_failures)),
        quality_retry_count=sum(result.calls > 1 for result in completed.values()),
        initial_generation_rejected_count=sum(
            bool(result.calls and not result.text) for result in completed.values()
        ),
        deterministic_structural_count=len(applied_internal),
        rewritten_paragraph_count=len(proposed),
        paragraph_rewrite_rate=(
            round(len(proposed) / content_count, 4) if content_count else 0.0
        ),
        rewrite_coverage_rate=(
            round(len(proposed) / len(paragraph_list), 4)
            if paragraph_list
            else 0.0
        ),
        llm_call_count=sum(result.calls for result in completed.values()),
        rewrite_llm_call_count=sum(result.calls for result in completed.values()),
        evidence_backed_rewrite_count=len(
            [
                value
                for value in metadata.values()
                if value.rewrite_type == "EVIDENCE_BACKED"
            ]
        ),
        safe_editorial_rewrite_count=len(applied_internal),
        safe_generated_rewrite_count=len(applied_internal),
        safe_candidate_paragraph_count=len(
            {
                row.paragraph_id
                for row in hypothesis_rows
                if row.verification_route is VerificationRoute.DOCUMENT_INTERNAL
            }
        ),
        skipped_paragraph_count=max(
            0, len(paragraph_list) - len(generated_hypothesis_paragraphs)
        ),
        blocked_reason_counts=dict(blocked),
        rewrite_mode_counts={
            mode.value: generated_mode_counts[mode.value] for mode in RewriteMode
        },
        claim_direction_counts=dict(direction_counts),
        forward_verdict_counts=dict(forward_verdict_counts),
        reverse_verdict_counts=dict(reverse_verdict_counts),
        correction_rewrite_count=generated_mode_counts[RewriteMode.CORRECTION.value],
        balanced_rewrite_count=generated_mode_counts[RewriteMode.BALANCED_REWRITE.value],
        cautious_rewrite_count=generated_mode_counts[RewriteMode.CAUTIOUS_REWRITE.value],
        editorial_rewrite_count=generated_mode_counts[RewriteMode.EDITORIAL_REWRITE.value],
        no_evidence_editorial_count=len(applied_internal),
        no_rewrite_reasons=no_rewrite_reasons,
        failed_paragraph_ids=list(runtime_failures),
        failure_reasons=quality_rejections,
        evidence_backed_rewrite_ms=elapsed_ms,
        generated_external_hypothesis_count=len(external_ids),
        generated_internal_hypothesis_count=len(internal_ids),
        generated_hypothesis_count=len(hypothesis_ids),
        generated_hypothesis_paragraph_count=len(generated_hypothesis_paragraphs),
        searched_hypothesis_count=len(searched_ids),
        internally_verified_hypothesis_count=len(internally_verified_ids),
        judged_hypothesis_count=len(judged_ids),
        actionable_hypothesis_count=len(actionable_ids),
        decision_actionable_hypothesis_count=len(decision_actionable_ids),
        decision_action_rate=(
            round(len(decision_actionable_ids) / len(hypothesis_ids), 4)
            if hypothesis_ids
            else 0.0
        ),
        applied_hypothesis_count=len(applied_ids),
        applied_external_hypothesis_count=len(applied_external),
        applied_internal_hypothesis_count=len(applied_internal),
        hypothesis_action_rate=(
            round(len(applied_ids) / len(hypothesis_ids), 4)
            if hypothesis_ids
            else 0.0
        ),
        external_hypothesis_action_rate=(
            round(len(applied_external) / len(external_ids), 4)
            if external_ids
            else 0.0
        ),
        internal_hypothesis_action_rate=(
            round(len(applied_internal) / len(internal_ids), 4)
            if internal_ids
            else 0.0
        ),
        external_decision_action_rate=(
            round(len(external_decision_actionable) / len(external_ids), 4)
            if external_ids
            else 0.0
        ),
        internal_decision_action_rate=(
            round(len(internal_decision_actionable) / len(internal_ids), 4)
            if internal_ids
            else 0.0
        ),
        hypothesis_driven_rewrite_paragraph_count=len(proposed_ids),
        hypothesis_paragraph_coverage=(
            round(len(proposed_ids) / len(paragraph_list), 4)
            if paragraph_list
            else 0.0
        ),
        hypothesis_content_coverage=(
            round(len(proposed_ids) / content_count, 4) if content_count else 0.0
        ),
        substantive_without_hypothesis_count=substantive_without_hypothesis,
        action_executor_call_count=sum(
            result.action_executor_calls for result in completed.values()
        ),
        action_executor_success_count=sum(
            result.action_executor_successes for result in completed.values()
        ),
        acceptance_target_met=not acceptance_failures,
        acceptance_failures=acceptance_failures,
        chain_failed=bool(actionable_by_paragraph and not proposed),
        chain_failure_reason=(
            "NO_HYPOTHESIS_ACTION_APPLIED"
            if actionable_by_paragraph and not proposed
            else None
        ),
    )


def _single_fallback(original: str) -> str:
    """Evidence-free last resort for an explicit paragraph revision request.

    The document-level fallback intentionally declines short metadata-like
    paragraphs.  A single-paragraph API, however, is an explicit edit request,
    so a small whitelist of fact-preserving administrative rewrites is safe and
    useful.  Unknown forms are still returned unchanged rather than padded with
    filler.
    """

    deterministic = deterministic_editorial_fallback(original)
    if deterministic != original:
        return deterministic

    trailing_newline = "\n" if original.endswith("\n") else ""
    lines = original.rstrip().splitlines()
    label_templates = {
        "专业名称": "本专业名称为{value}。",
        "专业代码": "本专业代码为{value}。",
        "标准学制": "本专业标准学制为{value}。",
        "授予学位": "本专业授予{value}。",
        "适用年级": "本培养方案适用于{value}。",
        "入学要求": "本专业的入学要求为：{value}。",
    }
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or raw_line.lstrip().startswith(("#", "|", "![")):
            continue
        matched = re.fullmatch(r"([^：:]{2,12})[：:]\s*(.+?)\s*[。.]?", line)
        if matched and matched.group(1).strip() in label_templates:
            label = matched.group(1).strip()
            value = matched.group(2).strip().rstrip("。")
            indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
            lines[index] = indent + label_templates[label].format(value=value)
            return "\n".join(lines) + trailing_newline

        compact = line.rstrip("。")
        if re.fullmatch(r"标准学制\s*\d+(?:\.\d+)?年[，,]\s*授予.+学位", compact):
            indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
            lines[index] = (
                indent
                + "本专业"
                + compact.replace("标准学制", "标准学制为")
                + "。"
            )
            return "\n".join(lines) + trailing_newline
        if re.fullmatch(r"\d{4}级", compact):
            indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
            lines[index] = f"{indent}本培养方案适用于{compact}学生。"
            return "\n".join(lines) + trailing_newline
        if "毕业" in compact and "同等学力" in compact and "或" in compact:
            indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
            value = compact.replace("普通高级中学毕业", "普通高级中学毕业生")
            value = value.replace("中等职业学校毕业", "中等职业学校毕业生")
            lines[index] = f"{indent}入学申请者应为{value}。"
            return "\n".join(lines) + trailing_newline
    return original


def propose_single_paragraph_rewrite(
    *,
    paragraph_id: str,
    original_content: str,
    citations: list[Source],
    decision: EvidenceDecision | None = None,
    decisions: list[EvidenceDecision] | None = None,
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient,
    explicit_revision_request: bool = True,
) -> RewriteLoopOutcome:
    """Return one bounded rewrite for an explicit single-paragraph request."""

    decision_rows = list(decisions or ([] if decision is None else [decision]))
    gates = [
        compute_single_rewrite_eligibility(
            paragraph_id,
            row.item_id,
            row,
            citations,
            original_content=original_content,
            explicit_revision_request=explicit_revision_request,
        )
        for row in decision_rows
    ]
    if not gates:
        gates = [
            compute_single_rewrite_eligibility(
                paragraph_id,
                "",
                None,
                citations,
                original_content=original_content,
                explicit_revision_request=explicit_revision_request,
            )
        ]
    if not any(gate.eligible for gate in gates):
        reason = next(
            (gate.blocked_reason for gate in gates if gate.blocked_reason is not None),
            RewriteBlockReason.NO_REWRITE_SIGNAL,
        )
        return RewriteLoopOutcome(
            paragraph_count=1,
            content_paragraph_count=int(_content_paragraph(original_content)),
            blocked_reason_counts={reason.value: 1},
            skipped_paragraph_count=1,
        )

    eligibility_rows = [
        RewriteEligibility(
            paragraph_id=paragraph_id,
            item_id=gate.item_id,
            claim_direction=gate.claim_direction,
            rewrite_mode=gate.rewrite_mode,
            trigger_reason=gate.trigger_reason,
            effective_verdict=gate.effective_verdict,
            supporting_citation_ids=gate.supporting_citation_ids,
            refuting_citation_ids=gate.refuting_citation_ids,
            admitted_citation_ids=gate.admitted_citation_ids,
            positive_citation_ids=gate.supporting_citation_ids,
            negative_citation_ids=gate.refuting_citation_ids,
            conflicting_citation_ids=(
                _unique(
                    [
                        *gate.supporting_citation_ids,
                        *gate.refuting_citation_ids,
                    ]
                )
                if gate.effective_verdict is EvidenceVerdict.CONFLICT
                else []
            ),
            allowed_assertions=gate.allowed_assertions,
            forbidden_assertions=gate.forbidden_assertions,
            certainty_level=gate.certainty_level,
            eligible=gate.eligible,
            blocked_reason=gate.blocked_reason,
        )
        for gate in gates
    ]
    single_decisions = {row.item_id: row for row in decision_rows}
    plan = _build_plan(paragraph_id, eligibility_rows, single_decisions)
    admitted = {
        source.source_id: source
        for source in citations
        if source.admission_status == "ACCEPTED"
    }
    wanted = set(
        [
            *plan.positive_citation_ids,
            *plan.negative_citation_ids,
            *plan.conflicting_citation_ids,
        ]
    )
    sources = [source for source_id, source in admitted.items() if source_id in wanted]
    plan = plan.model_copy(
        update={
            "citation_map": {
                source.source_id: {
                    "title": source.title or "",
                    "url": source.locator or "",
                    "quote": source.snippet,
                }
                for source in sources
            },
            "protected_assertions": [
                value.model_dump(mode="json")
                for value in extract_protected_assertions(original_content)
            ],
        }
    )
    record = ParagraphRecord(
        paragraph_id=paragraph_id,
        original_content=original_content,
    )
    reasons = {row.item_id: row.reason for row in decision_rows if row.reason}
    max_attempts = max(
        1, int(os.environ.get("HYPOARGUS_MAX_REWRITE_ATTEMPTS_PER_PARAGRAPH", "2"))
    )
    failure = "REWRITE_LLM_EMPTY_OUTPUT"
    candidate = ""
    last_violations: list[str] = []
    no_op_observed = False
    for _attempt in range(1, max_attempts + 1):
        attempt_plan = (
            plan
            if _attempt == 1
            else plan.model_copy(update={"prompt_variant": "COMPACT_RETRY"})
        )
        try:
            candidate = (
                _invoke_rewrite(
                    llm,
                    record=record,
                    arguments=[],
                    sources=sources,
                    session_context=session_context,
                    query_time_range=query_time_range,
                    previous=None,
                    reasons=reasons,
                    plan=attempt_plan,
                )
                or ""
            ).strip()
            review = _review_candidate(
                original_content,
                candidate,
                plan=plan,
                sources=sources,
            )
            last_violations = review.violations
            no_op_observed = no_op_observed or "NO_OP_REWRITE" in review.violations
            failure = ";".join(review.violations)
            if review.valid and review.substantive:
                candidate = review.text
                break
        except Exception as exc:  # noqa: BLE001
            failure = f"{type(exc).__name__}: {exc}"
            last_violations = [failure]
    else:
        candidate = ""

    fallback = False
    if not candidate:
        candidate = _single_fallback(original_content)
        fallback = True
        fallback_review = quality_review(
            original_content,
            candidate,
            mode=RewriteMode.EDITORIAL_REWRITE,
            sources=[],
            protected_assertions=[
                ProtectedAssertion.model_validate(value)
                for value in plan.protected_assertions
            ],
            authorized_corrections=[],
        )
        if not fallback_review.valid or not fallback_review.substantive:
            candidate = deterministic_editorial_fallback(original_content)
            fallback_review = quality_review(
                original_content,
                candidate,
                mode=RewriteMode.EDITORIAL_REWRITE,
                sources=[],
                protected_assertions=[
                    ProtectedAssertion.model_validate(value)
                    for value in plan.protected_assertions
                ],
            )
        if not fallback_review.valid or not fallback_review.substantive:
            return RewriteLoopOutcome(
                paragraph_count=1,
                total_paragraph_count=1,
                content_paragraph_count=int(_content_paragraph(original_content)),
                planned_paragraph_count=1,
                rewrite_candidate_paragraph_count=1,
                no_op_rewrite_count=int(
                    "NO_OP_REWRITE" in fallback_review.violations
                ),
                failed_rewrite_count=1,
                failed_paragraph_ids=[paragraph_id],
                failure_reasons={
                    paragraph_id: ";".join(fallback_review.violations)
                },
            )
    metadata = _metadata(paragraph_id, eligibility_rows, plan, reasons)
    if not fallback:
        metadata = metadata.model_copy(
            update={
                "quality_status": "PASSED",
                "assertions_added": review.assertions_added,
                "assertion_citation_map": review.assertion_citation_map,
                "protected_assertion_ids": [
                    str(value["assertion_id"])
                    for value in plan.protected_assertions
                    if value.get("assertion_id")
                ],
            }
        )
    if fallback:
        metadata = metadata.model_copy(
            update={
                "rewrite_type": "SAFE_EDITORIAL",
                "source_ids": [],
                "negative_source_ids": [],
                "conflicting_source_ids": [],
                "rewrite_mode": RewriteMode.EDITORIAL_REWRITE,
                "decision_reason": (
                    "模型未产出合规文本，已执行不新增外部事实的确定性编辑回退。"
                ),
                "quality_violations": last_violations,
                "fallback_used": True,
                "protected_assertion_ids": [
                    str(value["assertion_id"])
                    for value in plan.protected_assertions
                    if value.get("assertion_id")
                ],
            }
        )
    return RewriteLoopOutcome(
        proposed_rewrites={paragraph_id: candidate},
        rewrite_metadata={paragraph_id: metadata},
        errors=(
            [f"[rewrite_loop] {paragraph_id}: {failure}"] if fallback else []
        ),
        paragraph_count=1,
        total_paragraph_count=1,
        content_paragraph_count=1,
        planned_paragraph_count=1,
        diagnosed_paragraph_count=int(bool(decision_rows)),
        task_decision_count=len(decision_rows),
        supported_decision_count=sum(
            row.effective_verdict is EvidenceVerdict.SUPPORTED for row in decision_rows
        ),
        refuted_decision_count=sum(
            row.effective_verdict is EvidenceVerdict.REFUTED for row in decision_rows
        ),
        conflict_decision_count=sum(
            row.effective_verdict is EvidenceVerdict.CONFLICT for row in decision_rows
        ),
        inconclusive_decision_count=sum(
            row.effective_verdict is EvidenceVerdict.INCONCLUSIVE
            for row in decision_rows
        ),
        mapped_source_count=len(citations),
        admitted_citation_count=len(admitted),
        eligible_paragraph_count=1,
        rewrite_candidate_paragraph_count=1,
        generated_rewrite_count=1,
        returned_text_count=1,
        substantive_rewrite_count=1,
        no_op_rewrite_count=0,
        failed_rewrite_count=0,
        quality_retry_count=int(_attempt > 1),
        quality_failure_counts=dict(
            Counter(value.split(":", 1)[0] for value in last_violations)
        ),
        rewritten_paragraph_count=1,
        paragraph_rewrite_rate=1.0,
        rewrite_coverage_rate=1.0,
        llm_call_count=_attempt,
        rewrite_llm_call_count=_attempt,
        evidence_backed_rewrite_count=int(metadata.rewrite_type == "EVIDENCE_BACKED"),
        safe_editorial_rewrite_count=int(metadata.rewrite_type == "SAFE_EDITORIAL"),
        safe_generated_rewrite_count=int(metadata.rewrite_type == "SAFE_EDITORIAL"),
        rewrite_mode_counts={
            mode.value: int(metadata.rewrite_mode is mode)
            for mode in RewriteMode
        },
        claim_direction_counts=dict(
            Counter(gate.claim_direction.value for gate in gates)
        ),
        forward_verdict_counts=dict(
            Counter(
                row.effective_verdict.value.upper()
                for row in decision_rows
                if row.claim_direction
                is ClaimDirection.FORWARD_ORIGINAL_CLAIM
            )
        ),
        reverse_verdict_counts=dict(
            Counter(
                row.effective_verdict.value.upper()
                for row in decision_rows
                if row.claim_direction
                is ClaimDirection.REVERSE_REVISION_HYPOTHESIS
            )
        ),
        fallback_generated_paragraph_ids=[paragraph_id] if fallback else [],
        failure_reasons={paragraph_id: failure} if fallback else {},
    )
