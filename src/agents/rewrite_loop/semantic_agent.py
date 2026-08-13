"""Verdict-aware paragraph rewrite orchestration.

This module consumes the structured eligibility rows produced after
decision_apply.  It deliberately keeps evidence truth semantics separate from
the business decision to edit a paragraph.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from dataclasses import dataclass, field
from time import perf_counter

from agents.rewrite_loop.contract import (
    EpistemicOperation,
    JudgmentActionExecutionEnvelope,
    ParagraphRewritePlan,
    RewriteActionUnit,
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
    detect_epistemic_shift,
    deterministic_editorial_fallback,
    deterministic_editorial_rewrite,
    extract_protected_assertions,
    quality_review,
)
from domain import (
    AISearchEvidenceBundle,
    Argument,
    ClaimDirection,
    ClaimType,
    EvidenceDecision,
    EvidenceRole,
    EvidenceVerdict,
    HypothesisStatus,
    ParagraphRecord,
    ParagraphRole,
    RewriteBlockReason,
    RewriteCertainty,
    RewriteEligibility,
    RewriteExecutionKind,
    RewriteMode,
    RewritePolicy,
    SearchRewriteDecision,
    SearchRewriteType,
    SessionContext,
    TimeRange,
    VerificationRoute,
)
from infra.retrieval import RetrievalKind, Source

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
_ACTION_EXECUTOR_POLICIES = {
    RewritePolicy.CAUTIOUS_OUTCOME_REWRITE,
    RewritePolicy.CAUTIOUS_COMPLIANCE_REWRITE,
    RewritePolicy.WEAKEN_CAUSALITY,
    RewritePolicy.CLARIFY_QUANTIFIED_SCOPE,
}
_SEARCH_REWRITE_ACTIONS = {value.value for value in SearchRewriteType}


def _sources_from_ai_search_bundle(bundle: AISearchEvidenceBundle) -> list[Source]:
    sources: list[Source] = []
    for row in bundle.sources:
        # 答案文本不是证据(issue #35):snippet/summary 为空即丢弃,不回落 bundle.answer。
        snippet = row.summary or row.snippet or ""
        if not snippet.strip():
            continue
        sources.append(
            Source(
                source_id=row.source_id,
                kind=RetrievalKind.NETWORK,
                origin="bocha_ai_search",
                title=row.title or None,
                snippet=snippet,
                locator=row.url,
                admission_status="ACCEPTED",
            )
        )
    return sources


def _eligibility_from_search_rewrite_decision(
    decision: SearchRewriteDecision,
) -> RewriteEligibility | None:
    # Unified Judgment is authoritative for the direct route.  KEEP is the
    # only non-action; every other fine-grained type is eligible by default.
    if decision.search_rewrite_type is SearchRewriteType.KEEP:
        return None
    mode = {
        SearchRewriteType.FACT_CORRECTION: RewriteMode.CORRECTION,
        SearchRewriteType.FACT_UPDATE: RewriteMode.EVIDENCE_ENHANCEMENT,
        SearchRewriteType.EVIDENCE_AUGMENT: RewriteMode.EVIDENCE_ENHANCEMENT,
        SearchRewriteType.PARTIAL_SUPPORT_REWRITE: RewriteMode.BALANCED_REWRITE,
        SearchRewriteType.CAUTIOUS_REWRITE: RewriteMode.CAUTIOUS_REWRITE,
        SearchRewriteType.EDITORIAL_REWRITE: RewriteMode.EDITORIAL_REWRITE,
    }.get(decision.search_rewrite_type, RewriteMode.EDITORIAL_REWRITE)
    policy = {
        SearchRewriteType.FACT_CORRECTION: RewritePolicy.EVIDENCE_CORRECTION,
        SearchRewriteType.FACT_UPDATE: RewritePolicy.EVIDENCE_ENHANCEMENT,
        SearchRewriteType.EVIDENCE_AUGMENT: RewritePolicy.EVIDENCE_ENHANCEMENT,
        SearchRewriteType.PARTIAL_SUPPORT_REWRITE: RewritePolicy.BALANCED_REWRITE,
        SearchRewriteType.CAUTIOUS_REWRITE: RewritePolicy.CAUTIOUS_OUTCOME_REWRITE,
        SearchRewriteType.EDITORIAL_REWRITE: RewritePolicy.PRESERVE_AND_CLARIFY,
    }.get(decision.search_rewrite_type, RewritePolicy.PRESERVE_AND_CLARIFY)
    verdict = (
        EvidenceVerdict.INCONCLUSIVE
        if decision.search_rewrite_type is SearchRewriteType.CAUTIOUS_REWRITE
        else EvidenceVerdict.SUPPORTED
    )
    is_internal_direct = (
        str(decision.metadata.get("verification_route") or "")
        == VerificationRoute.DOCUMENT_INTERNAL.value
    )
    return RewriteEligibility(
        paragraph_id=decision.paragraph_id,
        item_id=decision.item_id,
        hypothesis_id=decision.item_id,
        claim_direction=ClaimDirection.REVERSE_REVISION_HYPOTHESIS,
        rewrite_mode=mode,
        trigger_reason=(
            decision.rewrite_instruction
            or decision.reason
            or decision.basis
        ),
        effective_verdict=verdict,
        activated=True,
        supporting_citation_ids=list(decision.source_ids),
        admitted_citation_ids=list(decision.source_ids),
        positive_citation_ids=list(decision.source_ids),
        allowed_assertions=_unique(
            [
                value
                for value in (decision.replacement_fact, decision.answer)
                if value
            ]
        ),
        certainty_level=RewriteCertainty.MEDIUM,
        eligible=True,
        evidence_role=(
            EvidenceRole.CONTEXT_ONLY
            if is_internal_direct
            else EvidenceRole.DIRECT_SUPPORT
        ),
        rationale_sufficient=True,
        verification_route=(
            VerificationRoute.DOCUMENT_INTERNAL
            if is_internal_direct
            else VerificationRoute.EXTERNAL_SEARCH
        ),
        target_text=decision.target_text,
        evidence_requirement=(
            decision.rewrite_instruction
            + (
                f"；replacement_fact={decision.replacement_fact}"
                if decision.replacement_fact
                else ""
            )
        ).strip("；")
        or decision.public_rewrite_type,
        selected_action=decision.search_rewrite_type.value,
        rewrite_instruction=decision.rewrite_instruction,
        replacement_fact=decision.replacement_fact,
        decision_actionable=True,
        rewrite_policy=policy,
        rewrite_execution_kind=(
            RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
            if is_internal_direct
            else RewriteExecutionKind.EVIDENCE_REWRITE
        ),
    )


def _is_direct_search_plan(plan: ParagraphRewritePlan) -> bool:
    return bool(
        any(
            unit.selected_action in _SEARCH_REWRITE_ACTIONS
            for unit in plan.action_units
        )
        or any(
            action in _SEARCH_REWRITE_ACTIONS
            for action in plan.selected_actions.values()
        )
    )


_INTERNAL_SOURCE_MARKER_PATTERNS = (
    # Remove only the internal identifier itself.  Do not consume the remainder
    # of a sentence when a model emits an unclosed ``[[web-...`` marker.
    re.compile(
        r"\[\[\s*(?:webbody|web|bocha(?:-ai)?|source(?:_id)?|candidate(?:_id)?)"
        r"(?:-|:)\s*[A-Za-z0-9_.:-]{4,}\s*(?:]\])?",
        re.I,
    ),
    re.compile(
        r"\[(?:webbody|web|bocha(?:-ai)?|source(?:_id)?|candidate(?:_id)?)"
        r"(?:-|:)\s*[A-Za-z0-9_.:-]{4,}(?:]\]?|])?",
        re.I,
    ),
    re.compile(
        r"(?<![A-Za-z0-9])(?:webbody|bocha-ai|web|source_id|candidate_id)"
        r"(?:-|:)\s*[A-Za-z0-9_.:-]{4,}(?![A-Za-z0-9])",
        re.I,
    ),
)


def _strip_internal_source_markers(text: str) -> str:
    """Remove internal ``[[source_id]]`` tokens from user-visible prose.

    Direct rewrites carry their source IDs in ``RewriteMetadata`` and the
    result DTO.  Requiring or preserving inline internal IDs both leaks
    implementation details and can produce malformed prose.  The public API
    exposes sources structurally, so the paragraph itself must remain clean.
    """

    cleaned = text or ""
    previous = None
    while cleaned != previous:
        previous = cleaned
        for pattern in _INTERNAL_SOURCE_MARKER_PATTERNS:
            cleaned = pattern.sub(" ", cleaned)
    # Remove unmatched bracket debris left by malformed nested markers without
    # touching ordinary Markdown links or Chinese brackets.
    cleaned = re.sub(r"\[\[(?=\s*(?:，|。|；|：|！|？|$))", "", cleaned)
    cleaned = re.sub(r"(?<=[，。；：！？])]]", "", cleaned)
    cleaned = re.sub(
        r"(?:(?<=\s)|^)\]+(?=(?:\s|[，。；：！？、,.!?;:]|$))",
        "",
        cleaned,
    )
    cleaned = re.sub(r"[ \t]+([，。；：！？、,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n[ \t]+", "\n", cleaned)
    return cleaned.strip()


def _review_direct_candidate(
    original: str,
    proposed: str,
    *,
    plan: ParagraphRewritePlan,
) -> RewriteQualityResult:
    """Bounded quality gate for AI Search Direct rewrites.

    Direct mode deliberately skips the legacy evidence/policy gates, but it
    still must preserve the source paragraph.  The previous minimal check
    accepted a 69-character rewrite for a 262-character course description.
    This gate blocks structural truncation and unrelated numeric loss without
    rejecting useful one-word corrections or cautious edits.
    """

    text = _strip_internal_source_markers(proposed)
    violations: list[str] = []
    compact_original = re.sub(r"\s+", "", original or "")
    compact_text = re.sub(r"\s+", "", text)
    if not text:
        violations.append("EMPTY_REWRITE")
    elif compact_text == compact_original:
        violations.append("NO_OP_REWRITE")

    structural = _markdown_structure_violation(original, text)
    if structural is not None:
        violations.append(structural)

    instructions = " ".join(
        filter(
            None,
            [
                unit.rewrite_instruction
                or unit.selected_action
                for unit in plan.action_units
            ],
        )
    )
    explicit_compression = bool(
        re.search(r"(?:删除|删去|去除|压缩|精简|合并重复|缩减|裁剪)", instructions)
    )
    explicit_expansion = bool(
        re.search(r"(?:扩写|扩展|补充|增补|增加|完善缺失)", instructions)
    )
    original_len = len(compact_original)
    proposed_len = len(compact_text)
    if original_len >= 120:
        minimum_ratio = 0.60 if explicit_compression else 0.70
        maximum_ratio = 1.80 if explicit_expansion else 1.50
        if proposed_len < max(80, int(original_len * minimum_ratio)):
            violations.append("EXCESSIVE_CONTENT_LOSS")
        if proposed_len > max(original_len + 120, int(original_len * maximum_ratio)):
            violations.append("EXCESSIVE_CONTENT_EXPANSION")

    # Preserve Markdown/list item cardinality unless the decision explicitly
    # orders deletion.  This catches collapsed course/task enumerations while
    # allowing ordinary prose sentence restructuring.
    original_list_items = len(
        re.findall(r"(?m)^\s*(?:[-*+]\s+|\d+[.、)]\s*|（[一二三四五六七八九十\d]+）)", original or "")
    )
    proposed_list_items = len(
        re.findall(r"(?m)^\s*(?:[-*+]\s+|\d+[.、)]\s*|（[一二三四五六七八九十\d]+）)", text)
    )
    if (
        original_list_items >= 2
        and proposed_list_items < original_list_items
        and not explicit_compression
    ):
        violations.append("DIRECT_LIST_ITEM_LOSS")

    # Numbers and units outside an explicitly targeted fact are immutable.
    number_pattern = re.compile(
        r"(?<![A-Za-z0-9])\d+(?:\.\d+)?(?:%|％|学分|学时|周|年|人|门|项|个|万元?|亿元?|GB|MB|KB)?"
    )
    targeted_replacements = " ".join(
        unit.replacement_fact or "" for unit in plan.action_units
    )
    mutable_numeric_actions = {
        SearchRewriteType.FACT_CORRECTION.value,
        SearchRewriteType.FACT_UPDATE.value,
    }
    mutable_targets = [
        unit.target_text
        for unit in plan.action_units
        if unit.selected_action in mutable_numeric_actions and unit.target_text
    ]
    for token in dict.fromkeys(number_pattern.findall(original or "")):
        if token in text:
            continue
        authorized = any(token in target for target in mutable_targets)
        replacement_mentions_numeric = bool(
            authorized and number_pattern.search(targeted_replacements)
        )
        if not (authorized and replacement_mentions_numeric):
            violations.append("DIRECT_ORIGINAL_NUMERIC_FACT_DROPPED")
            break

    # Preserve quoted names, policy titles and Latin technical identifiers.
    protected_terms = set(re.findall(r"《[^》]{2,80}》|“[^”]{2,80}”", original or ""))
    protected_terms.update(
        term
        for term in re.findall(r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9_.+#/-]{1,30}", original or "")
        if len(term) >= 2
    )
    missing_terms = [term for term in protected_terms if term not in text]
    if protected_terms and len(missing_terms) > max(1, int(len(protected_terms) * 0.25)):
        violations.append("DIRECT_PROTECTED_TERM_DROPPED")

    for unit in plan.action_units:
        if (
            unit.selected_action
            in {
                SearchRewriteType.FACT_CORRECTION.value,
                SearchRewriteType.FACT_UPDATE.value,
            }
            and unit.replacement_fact.strip()
            and re.sub(r"\s+", "", unit.replacement_fact)
            not in compact_text
        ):
            violations.append("DIRECT_REPLACEMENT_NOT_APPLIED")

    if any(
        pattern.search(text) for pattern in _INTERNAL_SOURCE_MARKER_PATTERNS
    ) or re.search(r"\b(?:source_id|candidate_id|webbody-)\b", text, re.I):
        violations.append("INTERNAL_SOURCE_MARKER_LEAK")

    valid = not violations
    return RewriteQualityResult(
        valid=valid,
        substantive=valid,
        text=text,
        violations=list(dict.fromkeys(violations)),
        quality_grade="AI_SEARCH_DIRECT_PRESERVED" if valid else "REJECTED",
    )


def _has_structural_rewrite_opportunity(text: str) -> bool:
    """Return whether a semantic-lock paragraph can support a real rewrite."""

    value = (text or "").strip()
    compact = re.sub(r"\s+", "", value)
    if len(compact) < 90 or value.startswith("|") or "\n|" in value:
        return False
    sentences = [
        part for part in re.split(r"[。！？\n]+", value) if part.strip()
    ]
    return bool(
        any(len(re.sub(r"\s+", "", part)) >= 110 for part in sentences)
        or value.count("，") + value.count("；") >= 7
        or len(sentences) >= 4
        or len(compact) >= 260
    )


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
    action_execution: JudgmentActionExecutionEnvelope | None = None,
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
        source_closed_cautious=bool(
            plan.primary_mode is RewriteMode.CAUTIOUS_REWRITE
            and any(
                unit.effective_verdict is EvidenceVerdict.INCONCLUSIVE
                for unit in plan.action_units
            )
            and not any(
                [
                    *plan.positive_citation_ids,
                    *plan.negative_citation_ids,
                    *plan.conflicting_citation_ids,
                ]
            )
            and plan.primary_execution_kind
            is not RewriteExecutionKind.EVIDENCE_REWRITE
        ),
        deterministic_change_type=deterministic_change_type,
        epistemic_operation=(
            action_execution.epistemic_operation.value
            if action_execution is not None
            and action_execution.epistemic_operation
            is not EpistemicOperation.NO_SAFE_OPERATION
            else None
        ),
        epistemic_target=(
            action_execution.target_before if action_execution is not None else ""
        ),
        epistemic_replacement=(
            action_execution.replacement_text if action_execution is not None else ""
        ),
        claim_type=plan.primary_claim_type,
        rewrite_policy=plan.primary_policy,
    )
    if not proposed.strip():
        return result
    evidence_ids = {
        *plan.positive_citation_ids,
        *plan.negative_citation_ids,
        *plan.conflicting_citation_ids,
        *plan.related_citation_ids,
    }
    used_citation_ids = set(re.findall(r"\[\[([^\]]+)]]", proposed))
    if (
        plan.primary_execution_kind is RewriteExecutionKind.EVIDENCE_REWRITE
        and evidence_ids
        and not (used_citation_ids & evidence_ids)
    ):
        return RewriteQualityResult(
            valid=False,
            substantive=result.substantive,
            text=result.text,
            violations=list(
                dict.fromkeys(
                    [*result.violations, "EVIDENCE_REWRITE_WITHOUT_CITATION"]
                )
            ),
            assertions_added=result.assertions_added,
            assertion_citation_map=result.assertion_citation_map,
            quality_grade=result.quality_grade,
            epistemic_shift_detected=result.epistemic_shift_detected,
            only_degree_word_change=result.only_degree_word_change,
        )
    if (
        plan.primary_execution_kind is RewriteExecutionKind.EVIDENCE_REWRITE
        and any(
            unit.effective_verdict is EvidenceVerdict.INCONCLUSIVE
            for unit in plan.action_units
        )
        and used_citation_ids & evidence_ids
        and not plan.negative_citation_ids
        and not plan.conflicting_citation_ids
        and plan.primary_mode
        not in {
            RewriteMode.CORRECTION,
            RewriteMode.BALANCED_REWRITE,
        }
        and not result.assertions_added
    ):
        # Merely attaching a Citation to information already present in the
        # paragraph does not constitute an evidence-driven rewrite.  The
        # citation must support a newly scoped fact/rationale or an explicit
        # correction/balancing operation.
        return RewriteQualityResult(
            valid=False,
            substantive=result.substantive,
            text=result.text,
            violations=list(
                dict.fromkeys(
                    [
                        *result.violations,
                        "EVIDENCE_REWRITE_WITHOUT_EVIDENCE_DELTA",
                    ]
                )
            ),
            assertions_added=result.assertions_added,
            assertion_citation_map=result.assertion_citation_map,
            quality_grade=result.quality_grade,
            epistemic_shift_detected=result.epistemic_shift_detected,
            only_degree_word_change=result.only_degree_word_change,
        )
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
        epistemic_shift_detected=result.epistemic_shift_detected,
        only_degree_word_change=result.only_degree_word_change,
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
    attempted_inconclusive_ids: list[str] = field(default_factory=list)
    inconclusive_quality_rejections: list[str] = field(default_factory=list)
    epistemic_shift_detected: bool = False
    action_executor_rejection_events: list[str] = field(default_factory=list)
    quality_review_count: int = 0
    paragraph_consistency_failure_count: int = 0
    attempted_hypothesis_ids: list[str] = field(default_factory=list)
    unified_rewrite_candidate_count: int = 0
    unified_rewrite_first_pass_success_count: int = 0
    unified_rewrite_repair_call_count: int = 0
    unified_rewrite_repair_success_count: int = 0


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


_ALLOWED_OPERATIONS_BY_POLICY: dict[
    RewritePolicy, tuple[EpistemicOperation, ...]
] = {
    RewritePolicy.CAUTIOUS_OUTCOME_REWRITE: (
        EpistemicOperation.FACT_TO_GOAL,
        EpistemicOperation.FACT_TO_PLAN,
        EpistemicOperation.FACT_TO_CONDITION,
        EpistemicOperation.ADD_VERIFICATION_BOUNDARY,
    ),
    RewritePolicy.CAUTIOUS_COMPLIANCE_REWRITE: (
        EpistemicOperation.FACT_TO_GOAL,
        EpistemicOperation.FACT_TO_CONDITION,
        EpistemicOperation.ADD_SCOPE_LIMITATION,
        EpistemicOperation.ADD_VERIFICATION_BOUNDARY,
    ),
    RewritePolicy.WEAKEN_CAUSALITY: (
        EpistemicOperation.WEAKEN_CAUSALITY,
        EpistemicOperation.FACT_TO_CONDITION,
    ),
    RewritePolicy.CLARIFY_QUANTIFIED_SCOPE: (
        EpistemicOperation.CLARIFY_STATISTICAL_SCOPE,
        EpistemicOperation.ADD_SCOPE_LIMITATION,
    ),
    RewritePolicy.PRESERVE_NORMATIVE_STRENGTH: (
        EpistemicOperation.SEMANTIC_LOCKED_REWRITE,
    ),
    RewritePolicy.PRESERVE_CONFIGURATION: (
        EpistemicOperation.SEMANTIC_LOCKED_REWRITE,
    ),
    RewritePolicy.PRESERVE_METADATA: (
        EpistemicOperation.SEMANTIC_LOCKED_REWRITE,
    ),
    RewritePolicy.PRESERVE_FORM_FIELD: (
        EpistemicOperation.SEMANTIC_LOCKED_REWRITE,
    ),
    RewritePolicy.PRESERVE_AND_CLARIFY: (
        EpistemicOperation.SEMANTIC_LOCKED_REWRITE,
    ),
}


def _infer_epistemic_operation(
    policy: RewritePolicy,
    target: str,
    replacement: str,
) -> EpistemicOperation:
    """Infer a missing executor operation from policy and the exact target edit."""

    for operation in _ALLOWED_OPERATIONS_BY_POLICY.get(policy, ()):
        shift = detect_epistemic_shift(target, replacement, operation.value)
        if shift.detected and not shift.only_degree_word_change:
            return operation
    return EpistemicOperation.NO_SAFE_OPERATION


def _is_direct_action_unit(unit: RewriteActionUnit) -> bool:
    return unit.selected_action in _SEARCH_REWRITE_ACTIONS


def _direct_replacement_error(
    decision: SearchRewriteDecision,
    target: str,
    replacement: str,
) -> str | None:
    """Validate one sentence-level replacement returned by Unified Judgment."""

    if not target:
        return "UNIFIED_REWRITE_TARGET_EMPTY"
    if not replacement:
        return "UNIFIED_REWRITE_REPLACEMENT_EMPTY"
    if replacement == target:
        return RewriteBlockReason.NO_OP_REWRITE.value
    target_len = len(re.sub(r"\s+", "", target))
    replacement_len = len(re.sub(r"\s+", "", replacement))
    max_ratio = (
        2.0
        if decision.search_rewrite_type is SearchRewriteType.EVIDENCE_AUGMENT
        else 1.65
    )
    max_length = max(
        target_len
        + (
            180
            if decision.search_rewrite_type is SearchRewriteType.EVIDENCE_AUGMENT
            else 100
        ),
        int(target_len * max_ratio),
    )
    minimum_length = max(8, int(target_len * 0.60))
    if replacement_len < minimum_length:
        return "DIRECT_TARGET_CONTENT_LOSS"
    if replacement_len > max_length:
        return "DIRECT_TARGET_OVEREXPANSION"
    return None


def _apply_unified_decision_rewrites(
    original: str,
    decisions: list[SearchRewriteDecision],
) -> tuple[str, list[str]]:
    """Apply all non-overlapping Unified Judgment replacements in code.

    Every decision already contains the final sentence-level rewrite.  Spans
    are resolved against the immutable original paragraph and applied from
    right to left, so one replacement cannot invalidate the location of
    another.  No rewrite model is called on the normal path.
    """

    edits: list[tuple[int, int, str, str]] = []
    errors: list[str] = []
    for decision in decisions:
        if decision.search_rewrite_type is SearchRewriteType.KEEP:
            continue
        target = decision.target_text
        replacement = _strip_internal_source_markers(decision.replacement_text)
        error = _direct_replacement_error(decision, target, replacement)
        if error:
            errors.append(f"{decision.item_id}:{error}")
            continue
        occurrences = original.count(target)
        if occurrences == 0:
            errors.append(
                f"{decision.item_id}:{RewriteBlockReason.TARGET_NOT_FOUND.value}"
            )
            continue
        if occurrences != 1:
            errors.append(
                f"{decision.item_id}:{RewriteBlockReason.TARGET_NOT_UNIQUE.value}"
            )
            continue
        start = original.find(target)
        edits.append((start, start + len(target), replacement, decision.item_id))

    if errors:
        return "", errors
    if not edits:
        return "", ["UNIFIED_REWRITE_NO_APPLICABLE_EDIT"]

    edits.sort(key=lambda row: row[0])
    for previous, current in zip(edits, edits[1:], strict=False):
        if current[0] < previous[1]:
            return "", [
                f"{previous[3]}+{current[3]}:UNIFIED_REWRITE_TARGET_OVERLAP"
            ]

    candidate = original
    for start, end, replacement, _item_id in reversed(edits):
        candidate = candidate[:start] + replacement + candidate[end:]
    return candidate, []


def _apply_action_execution(
    original: str,
    unit: RewriteActionUnit,
    result: JudgmentActionExecutionEnvelope | str | None,
) -> tuple[str, str | None]:
    """Validate and apply one exact-target executor result in code."""

    target = unit.target_text
    occurrences = original.count(target) if target else 0
    if occurrences == 0:
        return "", RewriteBlockReason.TARGET_NOT_FOUND.value
    if occurrences != 1:
        return "", RewriteBlockReason.TARGET_NOT_UNIQUE.value
    if result is None:
        return "", "ACTION_EXECUTOR_EMPTY_OUTPUT"
    if isinstance(result, str):
        # Backward compatibility for test/third-party adapters that still
        # return a full paragraph.  Production uses the structured envelope.
        candidate = result.strip()
        return (
            (candidate, None)
            if candidate
            else ("", "ACTION_EXECUTOR_EMPTY_OUTPUT")
        )
    if result.hypothesis_id != unit.hypothesis_id:
        return "", "HYPOTHESIS_ID_MISMATCH"
    if result.target_before != target:
        return "", "TARGET_TEXT_MISMATCH"
    if not result.executed:
        return "", result.skip_reason.strip() or "ACTION_EXECUTOR_SKIPPED"
    direct_action = _is_direct_action_unit(unit)
    if direct_action:
        allowed_ids = set(unit.supporting_citation_ids)
        if not set(result.used_citation_ids).issubset(allowed_ids):
            return "", "DIRECT_ACTION_USED_UNADMITTED_SOURCE"
    elif result.assertions_added or result.used_citation_ids:
        return "", "INCONCLUSIVE_ACTION_NOT_SOURCE_CLOSED"
    replacement = _strip_internal_source_markers(result.replacement_text.strip())
    if not replacement:
        return "", "ACTION_EXECUTOR_EMPTY_REPLACEMENT"
    if replacement == target:
        return "", RewriteBlockReason.NO_OP_REWRITE.value
    if direct_action:
        target_len = len(re.sub(r"\s+", "", target))
        replacement_len = len(re.sub(r"\s+", "", replacement))
        selected_action = unit.selected_action
        max_ratio = (
            2.0
            if selected_action == SearchRewriteType.EVIDENCE_AUGMENT.value
            else 1.65
        )
        max_length = max(
            target_len + (180 if selected_action == SearchRewriteType.EVIDENCE_AUGMENT.value else 100),
            int(target_len * max_ratio),
        )
        minimum_length = max(8, int(target_len * 0.60))
        if replacement_len < minimum_length:
            return "", "DIRECT_TARGET_CONTENT_LOSS"
        if replacement_len > max_length:
            return "", "DIRECT_TARGET_OVEREXPANSION"
        # Unified Judgment already chose the fact/edit action.  Apply only the
        # exact target and let the Direct paragraph quality gate verify length,
        # structure, numbers and protected terms.
        return original.replace(target, replacement, 1), None
    allowed_operations = _ALLOWED_OPERATIONS_BY_POLICY.get(unit.rewrite_policy)
    if allowed_operations is None:
        return "", "REWRITE_POLICY_NOT_EXECUTABLE"

    effective_operation = result.epistemic_operation
    if effective_operation is EpistemicOperation.NO_SAFE_OPERATION:
        effective_operation = _infer_epistemic_operation(
            unit.rewrite_policy,
            target,
            replacement,
        )
        if effective_operation is EpistemicOperation.NO_SAFE_OPERATION:
            return "", "EPISTEMIC_OPERATION_NOT_VISIBLE"
        # Keep the inferred operation on the envelope so the downstream quality
        # review audits the exact target/replacement pair with the same semantic
        # contract instead of falling back to whole-paragraph similarity.
        result.epistemic_operation = effective_operation

    shift = detect_epistemic_shift(
        target,
        replacement,
        effective_operation.value,
    )
    if shift.only_degree_word_change:
        return "", "ONLY_DEGREE_WORD_CHANGE"
    if effective_operation not in allowed_operations:
        return "", "EPISTEMIC_OPERATION_POLICY_MISMATCH"
    if not shift.detected:
        return "", "EPISTEMIC_OPERATION_NOT_VISIBLE"
    return original.replace(target, replacement, 1), None


def _format_calculation_value(value: float) -> str:
    return f"{value:g}"


def _apply_internal_calculation_correction(
    original: str,
    unit: RewriteActionUnit,
) -> tuple[str, str | None]:
    """Apply one calculator-proven total correction without an LLM."""

    target = unit.target_text
    expected = unit.internal_expected_value
    observed = unit.internal_observed_value
    if expected is None or observed is None:
        return "", "INTERNAL_CALCULATION_VALUE_MISSING"
    if original.count(target) != 1:
        return "", (
            RewriteBlockReason.TARGET_NOT_FOUND.value
            if target not in original
            else RewriteBlockReason.TARGET_NOT_UNIQUE.value
        )
    observed_text = _format_calculation_value(observed)
    expected_text = _format_calculation_value(expected)
    pattern = re.compile(
        rf"(?<![\d.]){re.escape(observed_text)}(?:\.0+)?(?![\d.])"
    )
    matches = list(pattern.finditer(target))
    if len(matches) != 1:
        return "", "INTERNAL_CALCULATION_TARGET_AMBIGUOUS"
    corrected_target = pattern.sub(expected_text, target, count=1)
    if corrected_target == target:
        return "", "NO_OP_REWRITE"
    return original.replace(target, corrected_target, 1), None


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
                "rewrite_instruction": row.rewrite_instruction,
                "replacement_fact": row.replacement_fact,
                "evidence_requirement": row.evidence_requirement,
                "verification_route": row.verification_route.value,
                "allowed_citation_ids": _unique(
                    [
                        *row.positive_citation_ids,
                        *row.negative_citation_ids,
                        *row.conflicting_citation_ids,
                        *(
                            row.related_citation_ids
                            if row.effective_verdict
                            is EvidenceVerdict.INCONCLUSIVE
                            and decision is not None
                            and (
                                decision.evidence_role
                                in {
                                    EvidenceRole.DIRECT_SUPPORT,
                                    EvidenceRole.RATIONALE_SUPPORT,
                                }
                                or decision.rationale_sufficient
                            )
                            else []
                        ),
                    ]
                ),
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
    related_ids = _unique(
        [value for row in rows for value in row.related_citation_ids]
    )
    action_units: list[RewriteActionUnit] = []
    seen_targets: set[str] = set()
    for row in rows:
        if (
            not row.hypothesis_id
            or not row.eligible
            or row.effective_verdict is None
            or row.rewrite_mode is None
            or not row.target_text
            or row.target_text in seen_targets
        ):
            continue
        seen_targets.add(row.target_text)
        action_units.append(
            RewriteActionUnit(
                item_id=row.item_id,
                hypothesis_id=row.hypothesis_id,
                target_text=row.target_text,
                effective_verdict=row.effective_verdict,
                rewrite_mode=row.rewrite_mode,
                selected_action=row.selected_action,
                rewrite_instruction=row.rewrite_instruction,
                replacement_fact=row.replacement_fact,
                allowed_assertions=row.allowed_assertions,
                forbidden_assertions=row.forbidden_assertions,
                supporting_citation_ids=row.positive_citation_ids,
                refuting_citation_ids=row.negative_citation_ids,
                conflicting_citation_ids=row.conflicting_citation_ids,
                related_citation_ids=row.related_citation_ids,
                claim_type=row.claim_type,
                rewrite_policy=row.rewrite_policy,
                rewrite_execution_kind=row.rewrite_execution_kind,
                internal_check_status=row.internal_check_status,
                internal_check_reason=row.internal_check_reason,
                internal_check_expression=row.internal_check_expression,
                internal_expected_value=row.internal_expected_value,
                internal_observed_value=row.internal_observed_value,
                internal_value_unit=row.internal_value_unit,
            )
        )
    claim_evidence_map: dict[str, dict[str, object]] = {}
    for row in rows:
        decision = (decisions or {}).get(row.item_id)
        allowed_ids = _unique([
            *row.positive_citation_ids,
            *row.negative_citation_ids,
            *row.conflicting_citation_ids,
            *(
                row.related_citation_ids
                if row.effective_verdict is EvidenceVerdict.INCONCLUSIVE
                and decision is not None
                and (
                    decision.evidence_role
                    in {
                        EvidenceRole.DIRECT_SUPPORT,
                        EvidenceRole.RATIONALE_SUPPORT,
                    }
                    or decision.rationale_sufficient
                )
                else []
            ),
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
            "related_citation_ids": list(row.related_citation_ids),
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
            "rewrite_instruction": row.rewrite_instruction,
            "replacement_fact": row.replacement_fact,
            "evidence_requirement": row.evidence_requirement,
            "verification_route": row.verification_route.value,
            "claim_type": row.claim_type.value,
            "rewrite_policy": row.rewrite_policy.value,
            "rewrite_execution_kind": row.rewrite_execution_kind.value,
            "internal_check_status": row.internal_check_status,
            "internal_check_reason": row.internal_check_reason,
            "internal_check_expression": row.internal_check_expression,
            "internal_expected_value": row.internal_expected_value,
            "internal_observed_value": row.internal_observed_value,
            "internal_value_unit": row.internal_value_unit,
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
        related_citation_ids=related_ids,
        action_units=action_units,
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
            + [
                _format_calculation_value(row.internal_observed_value)
                for row in rows
                if row.rewrite_policy
                is RewritePolicy.INTERNAL_CALCULATION_CORRECTION
                and row.internal_observed_value is not None
            ]
        ),
        primary_claim_type=(
            action_units[0].claim_type
            if action_units
            else rows[0].claim_type
            if rows
            else ClaimType.DESCRIPTIVE_CONTENT
        ),
        primary_policy=(
            action_units[0].rewrite_policy
            if action_units
            else rows[0].rewrite_policy
            if rows
            else RewritePolicy.NO_OP
        ),
        primary_execution_kind=(
            action_units[0].rewrite_execution_kind
            if action_units
            else rows[0].rewrite_execution_kind
            if rows
            else RewriteExecutionKind.PRESERVE_EXACT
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
            *plan.related_citation_ids,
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
        claim_type=plan.primary_claim_type,
        rewrite_policy=plan.primary_policy,
        rewrite_execution_kind=plan.primary_execution_kind,
    )


def propose_rewrites(
    argument_tree: list[Argument],
    citations: dict[str, list[Source]],
    evidence_decisions: dict[str, EvidenceDecision],
    *positional: object,
    llm: RewriteLlmClient | None = None,
    rewrite_eligibilities: list[RewriteEligibility],
    ai_search_bundles: dict[str, AISearchEvidenceBundle] | None = None,
    search_rewrite_decisions: dict[str, SearchRewriteDecision] | None = None,
) -> RewriteLoopOutcome:
    """Generate text only from judged, actionable hypotheses.

    External claims require a complete SearchAgent decision. Document-internal
    claims require a deterministic semantic-lock or calculation decision. Both
    routes remain hypothesis-driven and pass the same quality gate.
    """

    if (
        len(positional) >= 5
        and isinstance(positional[0], dict)
        and isinstance(positional[1], dict)
        and isinstance(positional[2], list)
    ):
        ai_search_bundles = dict(positional[0])  # type: ignore[arg-type]
        search_rewrite_decisions = dict(positional[1])  # type: ignore[arg-type]
        paragraph_list = positional[2]  # type: ignore[assignment]
        session_context = positional[3]  # type: ignore[assignment]
        query_time_range = positional[4]  # type: ignore[assignment]
        if len(positional) >= 6:
            llm = positional[5]  # type: ignore[assignment]
    elif len(positional) >= 3:
        paragraph_list = positional[0]  # type: ignore[assignment]
        session_context = positional[1]  # type: ignore[assignment]
        query_time_range = positional[2]  # type: ignore[assignment]
        if len(positional) >= 4:
            llm = positional[3]  # type: ignore[assignment]
    else:
        raise TypeError("propose_rewrites requires paragraph/session/time arguments")
    if llm is None:
        raise TypeError("propose_rewrites requires llm")
    ai_search_bundles = ai_search_bundles or {}
    search_rewrite_decisions = search_rewrite_decisions or {}
    # Direct decisions may be keyed either by a revision hypothesis id or by a
    # forward Argument node id.  Keep that distinction explicit: the rewrite
    # engine can use one generic item key internally, but public metadata must
    # never report an Argument id as a hypothesis id.
    argument_by_id = {row.argument_id: row for row in argument_tree}

    started = perf_counter()
    citations = {key: list(value) for key, value in citations.items()}
    for item_id, bundle in ai_search_bundles.items():
        direct_sources = _sources_from_ai_search_bundle(bundle)
        if direct_sources:
            citations.setdefault(item_id, []).extend(direct_sources)
    legacy_row_by_item = {
        (row.item_id or row.hypothesis_id): row
        for row in rewrite_eligibilities
        if row.item_id or row.hypothesis_id
    }
    direct_rows: list[RewriteEligibility] = []
    for decision in search_rewrite_decisions.values():
        row = _eligibility_from_search_rewrite_decision(decision)
        if row is None:
            continue
        legacy = legacy_row_by_item.get(decision.item_id)
        if legacy is not None:
            row = row.model_copy(
                update={
                    "claim_type": legacy.claim_type,
                    "claim_type_confidence": max(0.55, legacy.claim_type_confidence),
                    "claim_type_rationale": legacy.claim_type_rationale,
                    "claim_type_matched_signals": list(legacy.claim_type_matched_signals),
                }
            )
        else:
            # Direct routing succeeded even when the legacy eligibility row was
            # absent.  This is not a classification failure; record an explicit
            # conservative descriptive type with usable confidence.
            row = row.model_copy(
                update={
                    "claim_type": ClaimType.DESCRIPTIVE_CONTENT,
                    "claim_type_confidence": 0.55,
                    "claim_type_rationale": "AI Search Direct 默认描述性分类",
                }
            )
        if decision.item_id in argument_by_id:
            row = row.model_copy(update={"argument_id": decision.item_id})
        direct_rows.append(row)
    deduped: dict[tuple[str, str], RewriteEligibility] = {}
    for row in [*rewrite_eligibilities, *direct_rows]:
        identity = (row.paragraph_id, row.hypothesis_id or row.item_id)
        deduped[identity] = row
    rows = list(deduped.values())
    direct_paragraph_ids = {
        decision.paragraph_id
        for decision in search_rewrite_decisions.values()
        if decision.search_rewrite_type is not SearchRewriteType.KEEP
        and decision.paragraph_id
    }
    # A paragraph with Direct decisions is owned entirely by that branch.
    # Legacy eligibility rows remain available only for paragraphs where AI
    # Search did not succeed.
    rows = [
        row
        for row in rows
        if row.paragraph_id not in direct_paragraph_ids
        or row.item_id in search_rewrite_decisions
    ]

    hypothesis_rows_for_gate = [row for row in rows if row.hypothesis_id]
    external_hypothesis_ids_for_gate = {
        row.hypothesis_id for row in hypothesis_rows_for_gate
    }
    missing_search_decisions = sorted(
        hypothesis_id
        for hypothesis_id in external_hypothesis_ids_for_gate
        if hypothesis_id not in search_rewrite_decisions
        and (
            hypothesis_id not in evidence_decisions
            or "MISSING_SEARCH_AGENT_DECISION"
            in set(evidence_decisions[hypothesis_id].warnings)
        )
    )
    if missing_search_decisions:
        raise RuntimeError(
            "EXTERNAL_HYPOTHESIS_SEARCH_INCOMPLETE: "
            + ",".join(missing_search_decisions)
        )

    paragraph_by_id = {row.paragraph_id: row for row in paragraph_list}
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
        for row in plan_rows:
            direct = search_rewrite_decisions.get(row.item_id)
            if direct is not None and (direct.reason or direct.basis):
                reasons[row.item_id] = direct.reason or direct.basis
        return plan, sources, reasons

    def run_one(index: int, record: ParagraphRecord) -> _ParagraphRunResult:
        selected = [
            row
            for row in actionable_by_paragraph.get(record.paragraph_id, [])
        ]
        direct_selected = [
            row for row in selected if row.item_id in search_rewrite_decisions
        ]
        merged_direct_rows_by_lead: dict[str, list[RewriteEligibility]] = {}
        if direct_selected:
            direct_key = direct_selected[0].hypothesis_id or direct_selected[0].item_id
            merged_direct_rows_by_lead[direct_key] = direct_selected
            selected = [direct_selected[0]]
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
        attempted_inconclusive_ids: list[str] = []
        inconclusive_quality_rejections: list[str] = []
        action_executor_rejection_events: list[str] = []
        quality_review_count = 0
        paragraph_consistency_failure_count = 0
        attempted_hypothesis_ids: list[str] = []
        unified_rewrite_candidate_count = 0
        unified_rewrite_first_pass_success_count = 0
        unified_rewrite_repair_call_count = 0
        unified_rewrite_repair_success_count = 0

        # Try ranked, independently searched/judged hypotheses one by one.  A
        # paragraph is counted once and the first quality-passing hypothesis is
        # the sole applied hypothesis.  No direct/original-text fallback exists.
        for candidate_index, row in enumerate(selected):
            direct_key = row.hypothesis_id or row.item_id
            candidate_rows = merged_direct_rows_by_lead.get(direct_key, [row])
            applied_hypothesis_ids = _unique(
                [value.hypothesis_id or value.item_id for value in candidate_rows]
            )
            attempted_hypothesis_ids.extend(applied_hypothesis_ids)
            plan, sources, reasons = prepare_plan(record, candidate_rows)
            is_direct_plan = _is_direct_search_plan(plan)
            last_candidate = ""
            last_violations: list[str] = []
            is_internal_calculation = (
                row.rewrite_execution_kind
                is RewriteExecutionKind.INTERNAL_VERIFIED_REWRITE
                and row.rewrite_policy
                is RewritePolicy.INTERNAL_CALCULATION_CORRECTION
            )
            is_inconclusive = (
                row.effective_verdict is EvidenceVerdict.INCONCLUSIVE
                and plan.primary_mode is RewriteMode.CAUTIOUS_REWRITE
            )
            evidence_constrained_inconclusive = bool(
                is_inconclusive
                and row.rewrite_execution_kind
                is RewriteExecutionKind.EVIDENCE_REWRITE
            )

            # Direct V5 path: Unified Judgment already returned the final local
            # replacement.  Apply all non-overlapping paragraph decisions in
            # code, review once, and call the rewrite model only for one
            # targeted repair when the first result is not usable.  Direct
            # paragraphs never fall through to the legacy full-paragraph draft.
            if is_direct_plan:
                unified_rewrite_candidate_count += 1
                direct_decisions = [
                    search_rewrite_decisions[value.item_id]
                    for value in candidate_rows
                    if value.item_id in search_rewrite_decisions
                    and search_rewrite_decisions[value.item_id].search_rewrite_type
                    is not SearchRewriteType.KEEP
                ]
                candidate, direct_errors = _apply_unified_decision_rewrites(
                    record.original_content,
                    direct_decisions,
                )
                last_candidate = candidate
                returned_text = returned_text or bool(candidate)
                last_violations = list(direct_errors)
                if candidate and not direct_errors:
                    quality_review_count += 1
                    review = _review_direct_candidate(
                        record.original_content,
                        candidate,
                        plan=plan,
                    )
                    last_violations = list(review.violations)
                    final_violations = list(last_violations)
                    if review.valid and review.substantive:
                        unified_rewrite_first_pass_success_count += 1
                        return _ParagraphRunResult(
                            index=index,
                            paragraph_id=record.paragraph_id,
                            text=review.text,
                            calls=calls,
                            failure=None,
                            quality_violations=[],
                            assertions_added=review.assertions_added,
                            assertion_citation_map=review.assertion_citation_map,
                            returned_text=True,
                            quality_grade=review.quality_grade,
                            applied_hypothesis_ids=applied_hypothesis_ids,
                            applied_route=row.verification_route,
                            applied_mode=plan.primary_mode,
                            attempted_inconclusive_ids=(
                                [row.hypothesis_id] if is_inconclusive else []
                            ),
                            quality_review_count=quality_review_count,
                            attempted_hypothesis_ids=attempted_hypothesis_ids,
                            unified_rewrite_candidate_count=(
                                unified_rewrite_candidate_count
                            ),
                            unified_rewrite_first_pass_success_count=(
                                unified_rewrite_first_pass_success_count
                            ),
                        )

                repair_executor = getattr(llm, "execute_judgment_action", None)
                if (
                    callable(repair_executor)
                    and len(direct_decisions) == 1
                    and len(plan.action_units) == 1
                ):
                    unified_rewrite_repair_call_count += 1
                    calls += 1
                    decision = direct_decisions[0]
                    repair_plan = plan.model_copy(
                        update={
                            "prompt_variant": "UNIFIED_REWRITE_REPAIR",
                            "retry_candidate": decision.replacement_text,
                            "retry_violations": list(last_violations),
                        }
                    )
                    try:
                        execution = repair_executor(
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
                            repair_plan,
                        )
                        repaired, repair_error = _apply_action_execution(
                            record.original_content,
                            plan.action_units[0],
                            execution,
                        )
                        returned_text = returned_text or bool(repaired)
                        if repair_error:
                            last_violations = [repair_error]
                        elif repaired:
                            quality_review_count += 1
                            review = _review_direct_candidate(
                                record.original_content,
                                repaired,
                                plan=plan,
                            )
                            last_violations = list(review.violations)
                            if review.valid and review.substantive:
                                unified_rewrite_repair_success_count += 1
                                return _ParagraphRunResult(
                                    index=index,
                                    paragraph_id=record.paragraph_id,
                                    text=review.text,
                                    calls=calls,
                                    failure=None,
                                    quality_violations=[],
                                    assertions_added=review.assertions_added,
                                    assertion_citation_map=(
                                        review.assertion_citation_map
                                    ),
                                    returned_text=True,
                                    quality_grade=review.quality_grade,
                                    applied_hypothesis_ids=(
                                        applied_hypothesis_ids
                                    ),
                                    applied_route=row.verification_route,
                                    applied_mode=plan.primary_mode,
                                    attempted_inconclusive_ids=(
                                        [row.hypothesis_id]
                                        if is_inconclusive
                                        else []
                                    ),
                                    quality_review_count=quality_review_count,
                                    attempted_hypothesis_ids=(
                                        attempted_hypothesis_ids
                                    ),
                                    unified_rewrite_candidate_count=(
                                        unified_rewrite_candidate_count
                                    ),
                                    unified_rewrite_repair_call_count=(
                                        unified_rewrite_repair_call_count
                                    ),
                                    unified_rewrite_repair_success_count=(
                                        unified_rewrite_repair_success_count
                                    ),
                                )
                    except Exception as exc:  # noqa: BLE001
                        last_violations = [f"{type(exc).__name__}: {exc}"]

                final_violations = list(last_violations) or [
                    "UNIFIED_REWRITE_QUALITY_REJECTED"
                ]
                failure_trail.append(
                    f"{row.hypothesis_id}:" + "|".join(final_violations)
                )
                break

            action_target = (
                plan.action_units[0].target_text if plan.action_units else ""
            ).strip()
            prefer_action_executor = bool(
                action_target
                and len(action_target) <= 2000
                and (
                    is_direct_plan
                    or (
                        is_inconclusive
                        and not evidence_constrained_inconclusive
                        and row.rewrite_policy in _ACTION_EXECUTOR_POLICIES
                    )
                )
            )

            if is_internal_calculation and plan.action_units:
                candidate, correction_error = _apply_internal_calculation_correction(
                    record.original_content,
                    plan.action_units[0],
                )
                returned_text = returned_text or bool(candidate)
                if correction_error:
                    last_violations = [correction_error]
                else:
                    quality_review_count += 1
                    review = _review_candidate(
                        record.original_content,
                        candidate,
                        plan=plan,
                        sources=sources,
                        deterministic_change_type=(
                            "INTERNAL_CALCULATION_CORRECTION"
                        ),
                    )
                    last_violations = list(review.violations)
                    if review.valid and review.substantive:
                        return _ParagraphRunResult(
                            index=index,
                            paragraph_id=record.paragraph_id,
                            text=review.text,
                            calls=calls,
                            failure=None,
                            quality_violations=[],
                            assertions_added=[],
                            assertion_citation_map={},
                            returned_text=returned_text,
                            quality_grade=review.quality_grade,
                            applied_hypothesis_ids=applied_hypothesis_ids,
                            applied_route=row.verification_route,
                            applied_mode=RewriteMode.CORRECTION,
                            quality_review_count=quality_review_count,
                            attempted_hypothesis_ids=attempted_hypothesis_ids,
                        )
                final_violations = list(last_violations)
                failure_trail.append(
                    f"{row.hypothesis_id}:"
                    + (
                        "|".join(last_violations)
                        or "INTERNAL_CALCULATION_NOT_APPLIED"
                    )
                )
                if candidate_index + 1 < len(selected):
                    continue
                break

            # INCONCLUSIVE is a searched/judged business action, not a failed
            # search.  Execute its exact target first and let code perform the
            # replacement; do not spend two broad paragraph generations before
            # trying the constrained action.
            action_executor = getattr(llm, "execute_judgment_action", None)
            if is_inconclusive:
                attempted_inconclusive_ids.append(row.hypothesis_id)
            # Direct actions and source-closed INCONCLUSIVE actions both prefer
            # exact-target execution before any full-paragraph generation.
            # Direct tasks use the exact-target Action Executor.  Legacy
            # citation-constrained tasks may still use the full evidence-aware
            # writer so each adopted local fact can carry its
            # own marker and pass assertion-to-Citation validation.
            if prefer_action_executor:
                if not callable(action_executor) or not plan.action_units:
                    last_violations = ["ACTION_EXECUTOR_UNAVAILABLE"]
                else:
                    # Every actionable Judgment receives one violation-aware
                    # retry. A failed semantic-lock attempt must not be replaced
                    # immediately by punctuation-only deterministic editing.
                    # One constrained action attempt is sufficient.  The prior
                    # unconditional second attempt succeeded rarely and then
                    # still fell through to the paragraph writer, tripling the
                    # latency of the same paragraph.
                    executor_attempts = (1,)
                    for executor_attempt in executor_attempts:
                        action_executor_calls += 1
                        calls += 1
                        executor_plan = plan.model_copy(
                            update={
                                "prompt_variant": (
                                    "JUDGMENT_ACTION_EXECUTOR"
                                    if executor_attempt == 1
                                    else "JUDGMENT_ACTION_EXECUTOR_RETRY"
                                ),
                                "retry_candidate": last_candidate,
                                "retry_violations": list(last_violations),
                            }
                        )
                        execution: JudgmentActionExecutionEnvelope | str | None = None
                        try:
                            execution = action_executor(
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
                            candidate, execution_error = _apply_action_execution(
                                record.original_content,
                                plan.action_units[0],
                                execution,
                            )
                            last_candidate = candidate
                            returned_text = returned_text or bool(candidate)
                            if execution_error:
                                last_violations = [execution_error]
                                final_violations = list(last_violations)
                                action_executor_rejection_events.extend(last_violations)
                                continue
                            quality_review_count += 1
                            review = (
                                _review_direct_candidate(
                                    record.original_content,
                                    candidate,
                                    plan=plan,
                                )
                                if is_direct_plan
                                else _review_candidate(
                                    record.original_content,
                                    candidate,
                                    plan=plan,
                                    sources=sources,
                                    action_execution=(
                                        execution
                                        if isinstance(
                                            execution, JudgmentActionExecutionEnvelope
                                        )
                                        else None
                                    ),
                                )
                            )
                            last_violations = list(review.violations)
                            if any(
                                value.startswith("PARAGRAPH_")
                                or value == "GRAMMAR_PUNCTUATION_ERROR"
                                for value in last_violations
                            ):
                                paragraph_consistency_failure_count += 1
                            final_violations = list(last_violations)
                            action_executor_rejection_events.extend(last_violations)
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
                                    applied_hypothesis_ids=applied_hypothesis_ids,
                                    applied_route=row.verification_route,
                                    applied_mode=plan.primary_mode,
                                    action_executor_calls=action_executor_calls,
                                    action_executor_successes=action_executor_successes,
                                    attempted_inconclusive_ids=attempted_inconclusive_ids,
                                    epistemic_shift_detected=(
                                        review.epistemic_shift_detected
                                    ),
                                    action_executor_rejection_events=(
                                        action_executor_rejection_events
                                    ),
                                    quality_review_count=quality_review_count,
                                    paragraph_consistency_failure_count=(
                                        paragraph_consistency_failure_count
                                    ),
                                    attempted_hypothesis_ids=attempted_hypothesis_ids,
                                )
                        except Exception as exc:  # noqa: BLE001
                            last_violations = [f"{type(exc).__name__}: {exc}"]
                            final_violations = list(last_violations)
                            action_executor_rejection_events.extend(last_violations)
                if (
                    row.rewrite_execution_kind
                    is RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
                ):
                    deterministic = deterministic_editorial_rewrite(
                        record.original_content
                    )
                    if deterministic.applicable:
                        quality_review_count += 1
                        review = _review_candidate(
                            record.original_content,
                            deterministic.text,
                            plan=plan,
                            sources=[],
                            deterministic_change_type=deterministic.change_type,
                        )
                        if review.valid and review.substantive:
                            return _ParagraphRunResult(
                                index=index,
                                paragraph_id=record.paragraph_id,
                                text=review.text,
                                calls=calls,
                                failure=None,
                                quality_violations=[],
                                assertions_added=[],
                                assertion_citation_map={},
                                fallback_used=True,
                                returned_text=True,
                                quality_grade=review.quality_grade,
                                applied_hypothesis_ids=applied_hypothesis_ids,
                                applied_route=row.verification_route,
                                applied_mode=plan.primary_mode,
                                action_executor_calls=action_executor_calls,
                                action_executor_successes=action_executor_successes,
                                attempted_inconclusive_ids=attempted_inconclusive_ids,
                                action_executor_rejection_events=(
                                    action_executor_rejection_events
                                ),
                                quality_review_count=quality_review_count,
                                attempted_hypothesis_ids=attempted_hypothesis_ids,
                            )
                inconclusive_quality_rejections.extend(last_violations)
                if (
                    is_direct_plan
                    and action_target
                    and len(re.sub(r"\s+", "", record.original_content)) > 18000
                ):
                    final_violations = list(last_violations) or [
                        "DIRECT_LONG_PARAGRAPH_LOCAL_ACTION_FAILED"
                    ]
                    failure_trail.append(
                        f"{row.hypothesis_id}:" + "|".join(final_violations)
                    )
                    break
                # A rejected exact-target action is not terminal.  Continue
                # below with the paragraph writer under the same Judgment
                # constraints so a coherent structural rewrite remains
                # possible.

            # Spend the violation-aware second generation on evidence-bearing
            # or corrective work.  Source-closed preserve/clarify tasks already
            # had an Action Executor attempt (when local) and previously
            # consumed two additional full paragraph generations with very low
            # yield, dominating end-to-end latency.
            high_value_retry = bool(
                row.rewrite_execution_kind
                in {
                    RewriteExecutionKind.EVIDENCE_REWRITE,
                    RewriteExecutionKind.INTERNAL_VERIFIED_REWRITE,
                }
                or plan.primary_mode
                in {
                    RewriteMode.CORRECTION,
                    RewriteMode.BALANCED_REWRITE,
                    RewriteMode.EVIDENCE_ENHANCEMENT,
                }
            )
            attempt_limit = (
                1
                if is_direct_plan
                else max_attempts
                if high_value_retry
                else 1
            )
            for attempt in range(1, attempt_limit + 1):
                calls += 1
                if attempt == 1 and not (is_inconclusive and last_violations):
                    attempt_plan = plan
                else:
                    # The last attempt is action-only: it must visibly execute
                    # the selected Judgment action instead of producing another
                    # broad paraphrase or returning the original paragraph.
                    variant = (
                        "ACTION_ONLY_RETRY"
                        if (
                            attempt == attempt_limit
                            and row.rewrite_policy in _ACTION_EXECUTOR_POLICIES
                        )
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
                    quality_review_count += 1
                    review = (
                        _review_direct_candidate(
                            record.original_content,
                            candidate,
                            plan=plan,
                        )
                        if is_direct_plan
                        else _review_candidate(
                            record.original_content,
                            candidate,
                            plan=plan,
                            sources=sources,
                        )
                    )
                    last_violations = list(review.violations)
                    if any(
                        value.startswith("PARAGRAPH_")
                        or value == "GRAMMAR_PUNCTUATION_ERROR"
                        for value in last_violations
                    ):
                        paragraph_consistency_failure_count += 1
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
                            applied_hypothesis_ids=applied_hypothesis_ids,
                            applied_route=row.verification_route,
                            applied_mode=plan.primary_mode,
                            action_executor_calls=action_executor_calls,
                            action_executor_successes=action_executor_successes,
                            attempted_inconclusive_ids=attempted_inconclusive_ids,
                            inconclusive_quality_rejections=inconclusive_quality_rejections,
                            quality_review_count=quality_review_count,
                            paragraph_consistency_failure_count=(
                                paragraph_consistency_failure_count
                            ),
                            attempted_hypothesis_ids=attempted_hypothesis_ids,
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
            attempted_inconclusive_ids=attempted_inconclusive_ids,
            inconclusive_quality_rejections=inconclusive_quality_rejections,
            action_executor_rejection_events=action_executor_rejection_events,
            quality_review_count=quality_review_count,
            paragraph_consistency_failure_count=(
                paragraph_consistency_failure_count
            ),
            attempted_hypothesis_ids=attempted_hypothesis_ids,
            unified_rewrite_candidate_count=unified_rewrite_candidate_count,
            unified_rewrite_first_pass_success_count=(
                unified_rewrite_first_pass_success_count
            ),
            unified_rewrite_repair_call_count=unified_rewrite_repair_call_count,
            unified_rewrite_repair_success_count=(
                unified_rewrite_repair_success_count
            ),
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
        available_source_ids = {
            *plan.positive_citation_ids,
            *plan.negative_citation_ids,
            *plan.conflicting_citation_ids,
            *plan.related_citation_ids,
        }
        actual_source_ids = _unique(
            [
                source_id
                for source_id in re.findall(
                    r"\[\[([^\]]+)]]",
                    result.text or "",
                )
                if source_id in available_source_ids
            ]
        )
        direct_decisions = [
            search_rewrite_decisions[value]
            for value in result.applied_hypothesis_ids
            if value in search_rewrite_decisions
        ]
        direct_source_ids = _unique(
            [
                source_id
                for decision in direct_decisions
                for source_id in decision.source_ids
            ]
        )
        direct_source_urls = _unique(
            [
                source_url
                for decision in direct_decisions
                for source_url in decision.source_urls
            ]
        )
        primary_direct_decision = direct_decisions[0] if direct_decisions else None
        applied_item_ids = list(dict.fromkeys(result.applied_hypothesis_ids))
        applied_argument_ids = [
            item_id for item_id in applied_item_ids if item_id in argument_by_id
        ]
        applied_hypothesis_ids = [
            item_id for item_id in applied_item_ids if item_id not in argument_by_id
        ]
        value = _metadata(result.paragraph_id, applied_rows, plan, reasons)
        value = value.model_copy(
            update={
                "rewrite_type": (
                    primary_direct_decision.public_rewrite_type
                    if primary_direct_decision is not None
                    else
                    "DOCUMENT_INTERNAL"
                    if result.applied_route
                    is VerificationRoute.DOCUMENT_INTERNAL
                    else
                    "EVIDENCE_BACKED"
                    if actual_source_ids
                    else "JUDGMENT_DRIVEN"
                ),
                "rewrite_mode": result.applied_mode or plan.primary_mode,
                "hypothesis_ids": applied_hypothesis_ids,
                "argument_ids": _unique(
                    [row.argument_id for row in applied_rows if row.argument_id]
                    + applied_argument_ids
                ),
                "source_ids": direct_source_ids or actual_source_ids,
                "negative_source_ids": [
                    value
                    for value in plan.negative_citation_ids
                    if value in actual_source_ids
                ],
                "conflicting_source_ids": [
                    value
                    for value in plan.conflicting_citation_ids
                    if value in actual_source_ids
                ],
                # Related sources remain auditable background, but do not make
                # a rewrite evidence-backed unless the text actually cites
                # them and the claim binding admits that use.
                "related_source_ids": plan.related_citation_ids,
                "decision_reason": (
                    "；".join(_unique(list(reasons.values())))
                    or (
                        "文内计算或语义锁已授权执行该假说的约束动作。"
                        if result.applied_route
                        is VerificationRoute.DOCUMENT_INTERNAL
                        else "外部检索裁决已授权执行该假说的预声明正文动作。"
                    )
                ),
                "quality_status": "PASSED",
                "quality_grade": result.quality_grade,
                "quality_violations": [],
                "assertions_added": result.assertions_added,
                "assertion_citation_map": result.assertion_citation_map,
                "fallback_used": False,
                "search_rewrite_type": (
                    primary_direct_decision.search_rewrite_type.value
                    if primary_direct_decision is not None
                    else ""
                ),
                "source_urls": direct_source_urls,
                "evidence_type": (
                    primary_direct_decision.evidence_type.value
                    if primary_direct_decision is not None
                    and primary_direct_decision.evidence_type is not None
                    else ""
                ),
                "source_confidence": (
                    primary_direct_decision.source_confidence.value
                    if primary_direct_decision is not None
                    else ""
                ),
                "direct_decision_source": (
                    str(
                        primary_direct_decision.metadata.get(
                            "direct_decision_source",
                            "BOCHA_AI_SEARCH_UNIFIED_JUDGMENT",
                        )
                    )
                    if primary_direct_decision is not None
                    else ""
                ),
            }
        )
        metadata[result.paragraph_id] = value

    direct_attempted_paragraph_ids = {
        result.paragraph_id
        for result in completed.values()
        if any(
            hypothesis_id in search_rewrite_decisions
            for hypothesis_id in {
                *result.attempted_hypothesis_ids,
                *result.applied_hypothesis_ids,
            }
        )
    }
    direct_rewrite_success_count = sum(
        int(
            result.paragraph_id in direct_attempted_paragraph_ids
            and bool(result.text)
            and not result.fallback_used
        )
        for result in completed.values()
    )
    direct_rewrite_attempt_count = len(direct_attempted_paragraph_ids)
    direct_rewrite_failure_count = (
        direct_rewrite_attempt_count - direct_rewrite_success_count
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
    primary_ids: set[str] = set()
    primary_seen_paragraphs: set[str] = set()
    for row in hypothesis_rows:
        if not row.paragraph_id or row.paragraph_id in primary_seen_paragraphs:
            continue
        primary_seen_paragraphs.add(row.paragraph_id)
        primary_ids.add(row.hypothesis_id)
    primary_external_ids = primary_ids & external_ids
    alternative_external_ids = external_ids - primary_external_ids
    applied_ids = {
        hypothesis_id
        for result in completed.values()
        for hypothesis_id in result.applied_hypothesis_ids
        if result.text
    }
    applied_external = applied_ids & external_ids
    applied_primary_external = applied_ids & primary_external_ids
    applied_internal = applied_ids & internal_ids
    web_citation_grounded_hypothesis_ids = {
        row.hypothesis_id
        for row in hypothesis_rows
        if row.hypothesis_id in primary_external_ids
        and row.rewrite_execution_kind is RewriteExecutionKind.EVIDENCE_REWRITE
        and (
            bool(search_rewrite_decisions.get(row.hypothesis_id).source_ids)
            if row.hypothesis_id in search_rewrite_decisions
            else bool(
                {
                    *row.positive_citation_ids,
                    *row.negative_citation_ids,
                    *row.conflicting_citation_ids,
                    *row.related_citation_ids,
                }
            )
            and any(
                source.admission_status == "ACCEPTED"
                and source.kind.value == "network"
                and source.source_id
                in {
                    *row.positive_citation_ids,
                    *row.negative_citation_ids,
                    *row.conflicting_citation_ids,
                    *row.related_citation_ids,
                }
                for source in citations.get(row.hypothesis_id, [])
            )
        )
    }
    accepted_network_source_ids = {
        source.source_id
        for values in citations.values()
        for source in values
        if source.admission_status == "ACCEPTED"
        and source.kind.value == "network"
    } | {
        source_id
        for decision in search_rewrite_decisions.values()
        for source_id in decision.source_ids
    }
    web_citation_grounded_rewrite_ids = {
        hypothesis_id
        for value in metadata.values()
        for hypothesis_id in value.hypothesis_ids
        if set(value.source_ids) & accepted_network_source_ids
    }
    direct_decision_ids = set(search_rewrite_decisions) & hypothesis_ids
    direct_bundle_ids = set(ai_search_bundles) & hypothesis_ids
    direct_internal_ids = {
        item_id
        for item_id, decision in search_rewrite_decisions.items()
        if str(decision.metadata.get("verification_route") or "")
        == VerificationRoute.DOCUMENT_INTERNAL.value
    } & hypothesis_ids
    searched_ids = {
        hypothesis_id
        for hypothesis_id in external_ids & set(evidence_decisions)
        if "MISSING_SEARCH_AGENT_DECISION"
        not in set(evidence_decisions[hypothesis_id].warnings)
    } | direct_bundle_ids
    internally_verified_ids = (internal_ids & set(evidence_decisions)) | direct_internal_ids
    judged_ids = (hypothesis_ids & set(evidence_decisions)) | direct_decision_ids
    searched_primary_ids = searched_ids & primary_external_ids
    judged_primary_ids = judged_ids & primary_ids
    inconclusive_primary_ids = {
        row.hypothesis_id
        for row in hypothesis_rows
        if row.hypothesis_id in primary_ids
        and row.effective_verdict is EvidenceVerdict.INCONCLUSIVE
    }
    attempted_inconclusive_ids = {
        hypothesis_id
        for result in completed.values()
        for hypothesis_id in result.attempted_inconclusive_ids
    }
    attempted_primary_inconclusive = (
        attempted_inconclusive_ids & inconclusive_primary_ids
    )
    applied_inconclusive_ids = applied_ids & inconclusive_primary_ids
    inconclusive_rejection_counts = Counter(
        reason.split(":", 1)[0]
        for result in completed.values()
        if not result.text
        for reason in result.inconclusive_quality_rejections
    )
    action_executor_rejection_event_counts = Counter(
        reason.split(":", 1)[0]
        for result in completed.values()
        for reason in result.action_executor_rejection_events
    )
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
    content_paragraph_ids = {
        row.paragraph_id
        for row in paragraph_list
        if _content_paragraph(row.original_content)
    }
    primary_covered_paragraph_ids = {
        row.paragraph_id
        for row in hypothesis_rows
        if row.hypothesis_id in primary_ids and row.paragraph_id
    }
    primary_uncovered_ids = sorted(
        content_paragraph_ids - primary_covered_paragraph_ids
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
    hypothesis_row_by_id = {
        row.hypothesis_id: row for row in hypothesis_rows if row.hypothesis_id
    }
    primary_rows = [
        hypothesis_row_by_id[hypothesis_id]
        for hypothesis_id in primary_ids
        if hypothesis_id in hypothesis_row_by_id
    ]
    claim_type_counts = Counter(row.claim_type.value for row in primary_rows)
    policy_counts = Counter(row.rewrite_policy.value for row in primary_rows)
    attempted_hypothesis_ids = [
        hypothesis_id
        for result in completed.values()
        for hypothesis_id in result.attempted_hypothesis_ids
    ]
    policy_attempt_counts = Counter(
        hypothesis_row_by_id[hypothesis_id].rewrite_policy.value
        for hypothesis_id in attempted_hypothesis_ids
        if hypothesis_id in hypothesis_row_by_id
    )
    policy_success_counts = Counter(
        value.rewrite_policy.value for value in metadata.values()
    )
    policy_rejection_counts = Counter(policy_attempt_counts)
    policy_rejection_counts.subtract(policy_success_counts)
    policy_rejection_counts = Counter(
        {
            policy: max(0, count)
            for policy, count in policy_rejection_counts.items()
        }
    )
    policy_rejection_reasons: dict[str, Counter[str]] = {}
    for paragraph_id, reason in quality_rejections.items():
        candidates = actionable_by_paragraph.get(paragraph_id, [])
        if not candidates:
            continue
        policy = candidates[0].rewrite_policy.value
        bucket = policy_rejection_reasons.setdefault(policy, Counter())
        for value in reason.split("|"):
            bucket[value.split(":", 1)[0]] += 1
    internal_check_counts = Counter(
        row.internal_check_status for row in primary_rows if row.internal_check_status
    )
    rejection_events = [
        value
        for result in completed.values()
        for value in result.action_executor_rejection_events
    ]
    policy_preserve_count = sum(
        row.rewrite_execution_kind is RewriteExecutionKind.PRESERVE_EXACT
        for row in primary_rows
    )
    preserve_exact_count = policy_preserve_count
    semantic_locked_rewrite_count = sum(
        value.rewrite_execution_kind
        is RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
        for value in metadata.values()
    )
    external_evidence_rewrite_count = sum(
        value.rewrite_execution_kind is RewriteExecutionKind.EVIDENCE_REWRITE
        for value in metadata.values()
    )
    document_constrained_rewrite_count = sum(
        value.rewrite_execution_kind
        is RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
        for value in metadata.values()
    )
    internal_calculation_rewrite_count = sum(
        value.rewrite_execution_kind
        is RewriteExecutionKind.INTERNAL_VERIFIED_REWRITE
        for value in metadata.values()
    )
    acceptance_failures: list[str] = []
    if len(paragraph_list) >= 10:
        if not 0.50 <= full_coverage <= 0.80:
            acceptance_failures.append(
                f"FULL_REWRITE_COVERAGE={full_coverage:.4f}"
            )
        if not 0.50 <= content_coverage <= 0.80:
            acceptance_failures.append(
                f"CONTENT_REWRITE_COVERAGE={content_coverage:.4f}"
            )
        if substantive_without_hypothesis:
            acceptance_failures.append(
                f"SUBSTANTIVE_WITHOUT_HYPOTHESIS={substantive_without_hypothesis}"
            )
        if len(searched_primary_ids) != len(primary_external_ids):
            acceptance_failures.append(
                "PRIMARY_SEARCH_COMPLETION="
                f"{len(searched_primary_ids)}/{len(primary_external_ids)}"
            )
        if (
            web_citation_grounded_hypothesis_ids
            and len(web_citation_grounded_rewrite_ids)
            / len(web_citation_grounded_hypothesis_ids)
            < 0.50
        ):
            acceptance_failures.append(
                "WEB_CITATION_TO_REWRITE="
                f"{len(web_citation_grounded_rewrite_ids)}/"
                f"{len(web_citation_grounded_hypothesis_ids)}"
            )
    # No rewrite cap is applied here.  Falling short of a launch KPI is an
    # acceptance failure, not evidence that a safety limit was reached.
    safe_rewrite_limit_reached = False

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
            + f"; primary_external_hypotheses={len(primary_external_ids)}"
            + f"; applied_primary_external={len(applied_primary_external)}"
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
        fallback_attempted_count=sum(
            result.fallback_used for result in completed.values()
        ),
        fallback_substantive_count=sum(
            result.fallback_used and bool(result.text)
            for result in completed.values()
        ),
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
        direct_rewrite_attempt_count=direct_rewrite_attempt_count,
        direct_rewrite_success_count=direct_rewrite_success_count,
        direct_rewrite_failure_count=direct_rewrite_failure_count,
        unified_rewrite_candidate_count=sum(
            result.unified_rewrite_candidate_count
            for result in completed.values()
        ),
        unified_rewrite_first_pass_success_count=sum(
            result.unified_rewrite_first_pass_success_count
            for result in completed.values()
        ),
        unified_rewrite_repair_call_count=sum(
            result.unified_rewrite_repair_call_count
            for result in completed.values()
        ),
        unified_rewrite_repair_success_count=sum(
            result.unified_rewrite_repair_success_count
            for result in completed.values()
        ),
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
        inconclusive_cautious_count=len(applied_inconclusive_ids),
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
            round(
                len(applied_primary_external) / len(primary_external_ids),
                4,
            )
            if primary_external_ids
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
        primary_external_hypothesis_count=len(primary_external_ids),
        primary_hypothesis_count=len(primary_ids),
        alternative_external_hypothesis_count=len(alternative_external_ids),
        searched_primary_hypothesis_count=len(searched_primary_ids),
        judged_primary_hypothesis_count=len(judged_primary_ids),
        inconclusive_hypothesis_count=len(inconclusive_primary_ids),
        inconclusive_rewrite_attempt_count=len(attempted_primary_inconclusive),
        inconclusive_action_executor_call_count=sum(
            result.action_executor_calls for result in completed.values()
        ),
        inconclusive_action_executor_success_count=sum(
            result.action_executor_successes for result in completed.values()
        ),
        inconclusive_quality_pass_count=len(applied_inconclusive_ids),
        inconclusive_quality_reject_count=max(
            0, len(attempted_primary_inconclusive) - len(applied_inconclusive_ids)
        ),
        inconclusive_quality_rejection_reasons=dict(inconclusive_rejection_counts),
        claim_type_counts=dict(claim_type_counts),
        claim_type_classification_failure_count=sum(
            row.claim_type_confidence < 0.5 for row in primary_rows
        ),
        policy_counts=dict(policy_counts),
        policy_attempt_counts=dict(policy_attempt_counts),
        policy_success_counts=dict(policy_success_counts),
        policy_rejection_counts=dict(policy_rejection_counts),
        policy_rejection_reasons={
            policy: dict(reasons)
            for policy, reasons in policy_rejection_reasons.items()
        },
        normative_strength_weakened_reject_count=sum(
            "NORMATIVE_STRENGTH_WEAKENED" in value for value in rejection_events
        ),
        configuration_value_changed_reject_count=sum(
            "CONFIGURATION_VALUE_CHANGED" in value for value in rejection_events
        ),
        form_field_changed_reject_count=sum(
            "FORM_FIELD_CHANGED" in value for value in rejection_events
        ),
        metadata_changed_reject_count=sum(
            "METADATA_CHANGED" in value for value in rejection_events
        ),
        internal_calculation_count=sum(internal_check_counts.values()),
        internal_calculation_consistent_count=internal_check_counts["CONSISTENT"],
        internal_calculation_inconsistent_count=internal_check_counts["INCONSISTENT"],
        internal_calculation_uncomputable_count=internal_check_counts["UNCOMPUTABLE"],
        paragraph_consistency_check_count=sum(
            result.quality_review_count for result in completed.values()
        ),
        paragraph_consistency_failure_count=sum(
            result.paragraph_consistency_failure_count
            for result in completed.values()
        ),
        grammar_punctuation_reject_count=sum(
            "GRAMMAR_PUNCTUATION_ERROR" in value for value in rejection_events
        ),
        modality_conflict_reject_count=sum(
            "PARAGRAPH_MODALITY_CONFLICT" in value for value in rejection_events
        ),
        actionable_primary_hypothesis_count=sum(row.eligible for row in primary_rows),
        safe_rewrite_attempt_count=len(attempted_hypothesis_ids),
        policy_preserve_count=policy_preserve_count,
        policy_no_op_count=sum(
            row.rewrite_policy is RewritePolicy.NO_OP for row in primary_rows
        ),
        preserve_exact_count=preserve_exact_count,
        semantic_locked_rewrite_count=semantic_locked_rewrite_count,
        external_evidence_rewrite_count=external_evidence_rewrite_count,
        web_citation_grounded_hypothesis_count=len(
            web_citation_grounded_hypothesis_ids
        ),
        web_citation_grounded_rewrite_count=len(
            web_citation_grounded_rewrite_ids
        ),
        web_citation_to_rewrite_rate=(
            round(
                len(web_citation_grounded_rewrite_ids)
                / len(web_citation_grounded_hypothesis_ids),
                4,
            )
            if web_citation_grounded_hypothesis_ids
            else 0.0
        ),
        document_constrained_rewrite_count=document_constrained_rewrite_count,
        internal_calculation_rewrite_count=internal_calculation_rewrite_count,
        safe_rewrite_limit_reached=safe_rewrite_limit_reached,
        target_not_reached_reason=(
            "; ".join(acceptance_failures)
        ),
        related_citation_count=len(
            {
                citation_id
                for row in hypothesis_rows
                for citation_id in row.related_citation_ids
            }
        ),
        executed_hypothesis_count=len(applied_ids),
        skipped_hypothesis_count=max(0, len(judged_primary_ids - applied_ids)),
        acceptance_target_met=not acceptance_failures,
        acceptance_failures=acceptance_failures,
        primary_eligible_paragraph_count=len(content_paragraph_ids),
        primary_covered_paragraph_count=len(primary_covered_paragraph_ids),
        primary_uncovered_paragraph_count=len(primary_uncovered_ids),
        primary_uncovered_paragraph_ids=primary_uncovered_ids,
        primary_uncovered_reasons={
            paragraph_id: "NO_PRIMARY_HYPOTHESIS"
            for paragraph_id in primary_uncovered_ids
        },
        primary_hypothesis_coverage_rate=(
            round(
                len(primary_covered_paragraph_ids) / len(content_paragraph_ids),
                4,
            )
            if content_paragraph_ids
            else 0.0
        ),
        inconclusive_rewrite_attempt_rate=(
            round(
                len(attempted_primary_inconclusive)
                / len(inconclusive_primary_ids),
                4,
            )
            if inconclusive_primary_ids
            else 0.0
        ),
        inconclusive_action_executor_success_rate=(
            round(
                sum(
                    result.action_executor_successes
                    for result in completed.values()
                )
                / sum(
                    result.action_executor_calls
                    for result in completed.values()
                ),
                4,
            )
            if sum(
                result.action_executor_calls
                for result in completed.values()
            )
            else 0.0
        ),
        inconclusive_quality_pass_rate=(
            round(
                len(applied_inconclusive_ids)
                / len(attempted_primary_inconclusive),
                4,
            )
            if attempted_primary_inconclusive
            else 0.0
        ),
        epistemic_shift_detected_count=sum(
            result.epistemic_shift_detected for result in completed.values()
        ),
        only_degree_word_change_reject_count=action_executor_rejection_event_counts[
            "ONLY_DEGREE_WORD_CHANGE"
        ],
        target_not_found_count=action_executor_rejection_event_counts[
            RewriteBlockReason.TARGET_NOT_FOUND.value
        ]
        + blocked[RewriteBlockReason.TARGET_NOT_FOUND.value],
        target_not_unique_count=action_executor_rejection_event_counts[
            RewriteBlockReason.TARGET_NOT_UNIQUE.value
        ]
        + blocked[RewriteBlockReason.TARGET_NOT_UNIQUE.value],
        protected_assertion_violation_count=sum(
            count
            for reason, count in action_executor_rejection_event_counts.items()
            if reason.startswith(("PROTECTED_ASSERTION_DROPPED", "ORIGINAL_NUMERIC_FACT_DROPPED"))
        ),
        unsupported_assertion_count=sum(
            count
            for reason, count in action_executor_rejection_event_counts.items()
            if "WITHOUT_CITATION" in reason
        ),
        executed_primary_hypothesis_count=len(applied_primary_external),
        executed_primary_hypothesis_rate=(
            round(len(applied_primary_external) / len(primary_external_ids), 4)
            if primary_external_ids
            else 0.0
        ),
        hypothesis_driven_full_coverage_rate=(
            round(len(proposed_ids) / len(paragraph_list), 4)
            if paragraph_list
            else 0.0
        ),
        hypothesis_driven_content_coverage_rate=(
            round(len(proposed_ids) / content_count, 4)
            if content_count
            else 0.0
        ),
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
    search_rewrite_decisions: dict[str, SearchRewriteDecision] = {}
    direct_rewrite_attempted = any(
        row.item_id in search_rewrite_decisions for row in decision_rows
    )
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
                direct_rewrite_attempt_count=int(direct_rewrite_attempted),
                direct_rewrite_success_count=0,
                direct_rewrite_failure_count=int(direct_rewrite_attempted),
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
        direct_rewrite_attempt_count=int(direct_rewrite_attempted),
        direct_rewrite_success_count=int(
            direct_rewrite_attempted and not fallback
        ),
        direct_rewrite_failure_count=int(
            direct_rewrite_attempted and fallback
        ),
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
