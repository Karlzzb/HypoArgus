"""Single source of truth for deciding which hypotheses may be rewritten."""

from __future__ import annotations

from collections import Counter

from domain import (
    Argument,
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    HypothesisStatus,
    MergeAction,
    ParagraphRecord,
    RewriteBlockReason,
    RewriteEligibility,
    RewriteEligibilitySummary,
)
from infra.retrieval import Source

REWRITE_ACTIONS = frozenset(
    {MergeAction.REPLACE, MergeAction.REWRITE, MergeAction.SUPPLEMENT}
)


def compute_rewrite_eligibilities(
    argument_tree: list[Argument],
    citations: dict[str, list[Source]],
    decisions: dict[str, EvidenceDecision],
    paragraph_list: list[ParagraphRecord],
    *,
    all_hypotheses: dict[str, list[Hypothesis]] | None = None,
) -> tuple[list[RewriteEligibility], RewriteEligibilitySummary]:
    """Compute the rewrite gate once from final post-consistency state.

    ``argument_tree`` supplies the final post-Merge action and activation set.
    ``all_hypotheses`` supplies the unpruned, status-updated candidate set. Merge
    intentionally removes refuted/pending candidates from the final tree, but
    eligibility diagnostics must still explain why every proposed hypothesis
    was blocked.

    Citation admission is deliberately item-scoped: a source that exists for a
    different argument/hypothesis does not authorize this hypothesis.
    """

    paragraph_by_argument = {
        argument_id: paragraph.paragraph_id
        for paragraph in paragraph_list
        for argument_id in paragraph.argument_tree_ids
    }
    rows: list[RewriteEligibility] = []
    for argument in argument_tree:
        merge = argument.merge_decision
        action = merge.action if merge is not None else None
        activated = set(merge.activated_hypothesis_ids if merge is not None else [])
        paragraph_id = paragraph_by_argument.get(argument.argument_id, "")
        hypotheses = (
            all_hypotheses.get(argument.argument_id, [])
            if all_hypotheses is not None
            else argument.candidate_hypotheses
        )
        for hypothesis in hypotheses:
            decision = decisions.get(hypothesis.hypothesis_id)
            admitted = list(
                dict.fromkeys(
                    source.source_id
                    for source in citations.get(hypothesis.hypothesis_id, [])
                    if source.admission_status == "ACCEPTED"
                )
            )
            supporting = list(
                dict.fromkeys(decision.supporting_citation_ids if decision is not None else [])
            )
            effective = decision.effective_verdict if decision is not None else None
            blocked: RewriteBlockReason | None = None
            if decision is None:
                blocked = RewriteBlockReason.MISSING_EVIDENCE_DECISION
            elif effective is not EvidenceVerdict.SUPPORTED:
                blocked = RewriteBlockReason.EFFECTIVE_VERDICT_NOT_SUPPORTED
            elif hypothesis.status is not HypothesisStatus.SUPPORTED:
                blocked = RewriteBlockReason.HYPOTHESIS_NOT_SUPPORTED
            elif not supporting:
                blocked = RewriteBlockReason.NO_SUPPORTING_CITATION
            elif not set(supporting).intersection(admitted):
                blocked = RewriteBlockReason.CITATION_NOT_ADMITTED
            elif action is MergeAction.CONFLICT:
                blocked = RewriteBlockReason.CONFLICT_REQUIRES_REVIEW
            elif action not in REWRITE_ACTIONS:
                blocked = RewriteBlockReason.MERGE_ACTION_NOT_REWRITABLE
            elif hypothesis.hypothesis_id not in activated:
                blocked = RewriteBlockReason.HYPOTHESIS_NOT_ACTIVATED
            rows.append(
                RewriteEligibility(
                    paragraph_id=paragraph_id,
                    argument_id=argument.argument_id,
                    hypothesis_id=hypothesis.hypothesis_id,
                    merge_action=action,
                    hypothesis_status=hypothesis.status,
                    effective_verdict=effective,
                    activated=hypothesis.hypothesis_id in activated,
                    supporting_citation_ids=supporting,
                    admitted_citation_ids=admitted,
                    eligible=blocked is None,
                    blocked_reason=blocked,
                )
            )

    blocked_counts: Counter[str] = Counter(
        row.blocked_reason.value for row in rows if row.blocked_reason is not None
    )
    candidate_paragraph_ids = {row.paragraph_id for row in rows if row.paragraph_id}
    paragraphs_without_candidates = sum(
        paragraph.paragraph_id not in candidate_paragraph_ids
        for paragraph in paragraph_list
    )
    if paragraphs_without_candidates:
        blocked_counts[RewriteBlockReason.NO_CANDIDATE_HYPOTHESIS.value] += (
            paragraphs_without_candidates
        )
    eligible = [row for row in rows if row.eligible]
    return rows, RewriteEligibilitySummary(
        total_hypotheses=len(rows),
        total_paragraphs=len(paragraph_list),
        paragraphs_without_candidate_hypothesis=paragraphs_without_candidates,
        eligible_hypotheses=len(eligible),
        eligible_paragraphs=len({row.paragraph_id for row in eligible}),
        blocked_reason_counts=dict(blocked_counts),
    )


__all__ = ["REWRITE_ACTIONS", "compute_rewrite_eligibilities"]
