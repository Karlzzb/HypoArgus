"""Paragraph-level judgment for the simplified full-document route.

This module deliberately does not generate prose.  It aggregates the original
paragraph, document-internal claims, AI Search bundles, and Structured snapshot
references into exactly one decision per paragraph.
"""

from __future__ import annotations

import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Protocol

from agents.retrieval.source_quality import filter_web_bundle_sources
from domain import (
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSourceConfidence,
    Hypothesis,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    SessionContext,
    TimeRange,
)


class ParagraphJudgmentLlmClient(Protocol):
    """Independent, non-generative judgment seam for the full-document path."""

    def judge_paragraph(
        self,
        paragraph: ParagraphRecord,
        internal_claims: list[Hypothesis],
        external_tasks: list[Hypothesis],
        ai_search_bundles: list[AISearchEvidenceBundle],
        structured_snapshots: list[dict[str, object]],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> ParagraphJudgmentDecision: ...


class FakeParagraphJudgmentLlmClient:
    """Deterministic offline fake used by unit tests."""

    def __init__(self, factory=None) -> None:
        self.factory = factory
        self.calls: list[str] = []

    def judge_paragraph(
        self,
        paragraph: ParagraphRecord,
        internal_claims: list[Hypothesis],
        external_tasks: list[Hypothesis],
        ai_search_bundles: list[AISearchEvidenceBundle],
        structured_snapshots: list[dict[str, object]],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> ParagraphJudgmentDecision:
        self.calls.append(paragraph.paragraph_id)
        if self.factory is not None:
            return self.factory(
                paragraph,
                internal_claims,
                external_tasks,
                ai_search_bundles,
                structured_snapshots,
                session_context,
                query_time_range,
            )
        has_web_evidence = any(bundle.sources for bundle in ai_search_bundles)
        rewrite_type = (
            ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
            if has_web_evidence
            else ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
            if internal_claims
            else None
        )
        return ParagraphJudgmentDecision(
            paragraph_id=paragraph.paragraph_id,
            rewrite_required=rewrite_type is not None,
            rewrite_type=rewrite_type,
            reason="FAKE_PARAGRAPH_JUDGMENT",
            basis="fake",
        )


def _by_paragraph(hypotheses: dict[str, list[Hypothesis]]) -> dict[str, list[Hypothesis]]:
    grouped: dict[str, list[Hypothesis]] = defaultdict(list)
    for rows in hypotheses.values():
        for row in rows:
            if row.paragraph_id:
                grouped[row.paragraph_id].append(row)
    return grouped


def _bundle_sources(bundles: list[AISearchEvidenceBundle]) -> tuple[list[str], list[str]]:
    source_ids: list[str] = []
    source_urls: list[str] = []
    for bundle in bundles:
        source_ids.extend(bundle.source_ids)
        source_ids.extend(source.source_id for source in bundle.sources if source.source_id)
        source_urls.extend(bundle.source_urls)
        source_urls.extend(source.url for source in bundle.sources if source.url)
    return list(dict.fromkeys(source_ids))[:5], list(dict.fromkeys(source_urls))[:5]


def _external_evidence_instruction() -> str:
    """Safe minimum instruction when a source-backed Judgment omits one."""

    return (
        "Retain the paragraph's verified local requirements. Use the selected AI Search "
        "evidence to add or qualify only its directly supported factual basis, scope, or "
        "conditions; do not weaken stricter local requirements or add unsupported facts."
    )


def _external_attribution_guard() -> str:
    """Keep source-specific facts from becoming facts about the current programme."""

    return (
        "Attribution guard: identify each selected source's actual institution, programme, "
        "population, region, and policy scope. State a source fact as a current local fact "
        "only when it explicitly concerns this programme or institution, its current region, "
        "or an applicable national scope. Otherwise frame it as an external reference, "
        "comparative example, benchmark, or minimum; never infer a current-institution, "
        "current-programme, or current-city fact from it. An external institution's procedure "
        "is a reference practice whose local implementation follows current institutional rules. "
        "An external outcome, rate, ratio, threshold, credit, class-hour, duration, or staffing "
        "value remains an external example, never a new local achievement, target, minimum, or "
        "mandatory requirement. Preserve stricter original local values and normative "
        "requirements. A single external case shows reference value, not universal effectiveness; "
        "a national source may be described only at national scope unless it directly establishes "
        "local applicability."
    )


def _with_external_attribution_guard(instruction: str) -> str:
    return " ".join(
        part for part in (instruction.strip(), _external_attribution_guard()) if part
    )


def _fallback_decision(
    paragraph: ParagraphRecord,
    internal_claims: list[Hypothesis],
    external_tasks: list[Hypothesis],
    bundles: list[AISearchEvidenceBundle],
    snapshots: list[dict[str, object]],
) -> ParagraphJudgmentDecision:
    source_ids, source_urls = _bundle_sources(bundles)
    has_answer = any((bundle.answer or "").strip() for bundle in bundles)
    has_sources = bool(source_ids)
    if has_sources or snapshots:
        rewrite_type = ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
    elif internal_claims:
        rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
    else:
        rewrite_type = None
    return ParagraphJudgmentDecision(
        paragraph_id=paragraph.paragraph_id,
        rewrite_required=rewrite_type is not None,
        rewrite_type=rewrite_type,
        reason="DETERMINISTIC_PARAGRAPH_JUDGMENT",
        basis="aggregated retrieval and internal claims",
        rewrite_instruction=(
            "Integrate the adopted evidence into a complete revised paragraph."
            if rewrite_type is not None
            else "Preserve the original paragraph."
        ),
        source_ids=source_ids,
        source_urls=source_urls,
        structured_result_ids=[
            str(row["structured_result_id"])
            for row in snapshots
            if row.get("structured_result_id")
        ],
        evidence_type=(
            AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
            if has_sources
            else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
            if has_answer
            else None
        ),
        source_confidence=(
            AISearchSourceConfidence.MULTI_SOURCE
            if has_sources
            else AISearchSourceConfidence.ANSWER_ONLY
            if has_answer
            else AISearchSourceConfidence.UNKNOWN
        ),
    )


def _max_workers() -> int:
    raw = os.getenv("HYPOARGUS_JUDGMENT_CONCURRENCY", "8")
    try:
        return max(1, min(32, int(raw)))
    except ValueError:
        return 8


def judge_paragraphs(
    *,
    paragraph_list: list[ParagraphRecord],
    internal_claims: dict[str, list[Hypothesis]],
    external_search_tasks: dict[str, list[Hypothesis]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    structured_snapshots: list[dict[str, object]],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: ParagraphJudgmentLlmClient | None,
) -> dict[str, ParagraphJudgmentDecision]:
    """Return exactly one decision per input paragraph, with no prose output."""

    internal_by_paragraph = _by_paragraph(internal_claims)
    external_by_paragraph = _by_paragraph(external_search_tasks)
    bundles_by_paragraph: dict[str, list[AISearchEvidenceBundle]] = defaultdict(list)
    for bundle in ai_search_bundles.values():
        if bundle.paragraph_id:
            bundles_by_paragraph[bundle.paragraph_id].append(bundle)
    snapshots_by_paragraph: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in structured_snapshots:
        paragraph_id = str(row.get("paragraph_id") or "")
        if paragraph_id:
            snapshots_by_paragraph[paragraph_id].append(row)

    def judge_one(paragraph: ParagraphRecord) -> ParagraphJudgmentDecision:
        paragraph_id = paragraph.paragraph_id
        claims = internal_by_paragraph.get(paragraph_id, [])
        tasks = external_by_paragraph.get(paragraph_id, [])
        bundles = [
            filter_web_bundle_sources(
                bundle,
                paragraph=paragraph,
                session_context=session_context,
            )[0]
            for bundle in bundles_by_paragraph.get(paragraph_id, [])
        ]
        snapshots = snapshots_by_paragraph.get(paragraph_id, [])
        if llm is None or not (claims or tasks or bundles or snapshots):
            decision = _fallback_decision(paragraph, claims, tasks, bundles, snapshots)
        else:
            decision = llm.judge_paragraph(
                paragraph,
                list(claims),
                list(tasks),
                list(bundles),
                list(snapshots),
                session_context,
                query_time_range,
            )
        source_ids, source_urls = _bundle_sources(bundles)
        valid_source_ids = set(source_ids)
        valid_source_urls = set(source_urls)
        normalized_source_ids = [
            source_id for source_id in decision.source_ids if source_id in valid_source_ids
        ][:5]
        normalized_source_urls = [
            source_url for source_url in decision.source_urls if source_url in valid_source_urls
        ][:5]
        snapshot_result_ids = [
            str(row["structured_result_id"])
            for row in snapshots
            if row.get("structured_result_id")
        ]
        valid_structured_ids = set(snapshot_result_ids)
        structured_result_ids = list(
            dict.fromkeys(
                result_id
                for result_id in decision.structured_result_ids
                if result_id in valid_structured_ids
            )
        )
        rewrite_type = decision.rewrite_type
        rewrite_required = bool(decision.rewrite_required and rewrite_type is not None)
        has_selected_external_evidence = bool(tasks and normalized_source_ids)
        if has_selected_external_evidence:
            # AI Search evidence is a rewrite input, rather than a second gate
            # that can leave a source-backed external task unchanged.  A model
            # may retain FACT_CORRECTION only for a clear contradiction; every
            # other source-backed external decision remains evidence-based.
            rewrite_required = True
            rewrite_type = (
                ParagraphJudgmentRewriteType.FACT_CORRECTION
                if rewrite_type is ParagraphJudgmentRewriteType.FACT_CORRECTION
                else ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
            )
            reason = " | ".join(
                part
                for part in (decision.reason, "EXTERNAL_EVIDENCE_DEFAULT_REWRITE")
                if part
            )
            rewrite_instruction = _with_external_attribution_guard(
                decision.rewrite_instruction or _external_evidence_instruction()
            )
        elif tasks and not normalized_source_ids:
            # For an EXTERNAL_SEARCH task, answer-only/filtered-out evidence
            # cannot authorize either factual or editorial prose changes.
            rewrite_type = None
            rewrite_required = False
            reason = " | ".join(
                part for part in (decision.reason, "NO_EXTERNAL_EVIDENCE") if part
            )
            rewrite_instruction = decision.rewrite_instruction
        elif (
            rewrite_type
            in {
                ParagraphJudgmentRewriteType.FACT_CORRECTION,
                ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
            }
            # ``structured_snapshots`` deliberately retain only outward-facing
            # result metadata.  An id/count is not source material from which a
            # new factual assertion can be derived.  Until a selected structured
            # result is materialized into the evidence map, only selected WEB
            # sources may authorize an external prose rewrite.
            and not normalized_source_ids
        ):
            # AI Search answer-only is a successful retrieval signal, but it
            # is not source-backed evidence for a factual rewrite.
            if claims:
                rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                rewrite_required = True
            else:
                rewrite_type = None
                rewrite_required = False
            reason = " | ".join(
                part for part in (decision.reason, "NO_EXTERNAL_EVIDENCE") if part
            )
            rewrite_instruction = decision.rewrite_instruction
        else:
            reason = decision.reason
            rewrite_instruction = decision.rewrite_instruction
        return decision.model_copy(
            update={
                "paragraph_id": paragraph_id,
                "rewrite_required": rewrite_required,
                "rewrite_type": rewrite_type if rewrite_required else None,
                "reason": reason,
                "rewrite_instruction": rewrite_instruction,
                "internal_claim_ids": [row.hypothesis_id for row in claims],
                "external_task_ids": [row.hypothesis_id for row in tasks],
                "source_ids": normalized_source_ids,
                "source_urls": normalized_source_urls,
                "structured_result_ids": structured_result_ids,
            }
        )

    if len(paragraph_list) <= 1 or _max_workers() == 1:
        ordered = [judge_one(paragraph) for paragraph in paragraph_list]
    else:
        workers = min(_max_workers(), len(paragraph_list))
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="paragraph-judgment",
        ) as executor:
            futures = [
                executor.submit(copy_context().run, judge_one, paragraph)
                for paragraph in paragraph_list
            ]
            ordered = [future.result() for future in futures]
    decisions = {decision.paragraph_id: decision for decision in ordered}
    return decisions


__all__ = [
    "ParagraphJudgmentLlmClient",
    "FakeParagraphJudgmentLlmClient",
    "judge_paragraphs",
]
