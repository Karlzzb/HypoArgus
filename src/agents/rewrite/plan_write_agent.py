"""Lightweight Plan→Write Rewrite path.

This path keeps the product-facing semantic contract, but replaces the old
exact-span rule stack with one reasoning call, one writing call and a small set
of format/ownership invariants.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from agents.rewrite_loop.contract import (
    RewriteLlmClient,
    RewriteMetadata,
    RewritePlanEntry,
    RewritePlanEnvelope,
    RewriteWriteEnvelope,
    ValidationRoute,
)
from domain import (
    AISearchEvidenceBundle,
    Argument,
    ClaimType,
    EvidenceClaim,
    EvidenceClaimAdmission,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    RewriteActionOrigin,
    RewriteActionType,
    RewriteExecutionKind,
    SemanticAcceptancePredicate,
    SemanticMateriality,
    RewriteMode,
    RewritePolicy,
    SemanticPredicateType,
    SemanticRevisionExecution,
    SemanticRevisionVerification,
    SemanticVerificationStatus,
    SessionContext,
    TimeRange,
)
from infra.retrieval import RetrievalKind, Source


@dataclass
class PlanWriteOutcome:
    proposed_rewrites: dict[str, str] = field(default_factory=dict)
    rewrite_metadata: dict[str, RewriteMetadata] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)
    rewrite_route: dict[str, str] = field(default_factory=dict)
    validation_route: dict[str, str] = field(default_factory=dict)
    repair_reason_codes: dict[str, list[str]] = field(default_factory=dict)
    repair_action_ids: dict[str, list[str]] = field(default_factory=dict)
    repair_origin_task_ids: dict[str, list[str]] = field(default_factory=dict)
    rewrite_repair_attempt_count: int = 0
    evidence_repair_attempt_count: int = 0
    recovered_citations: dict[str, list[Source]] = field(default_factory=dict)


def _rewrite_review_enabled() -> bool:
    """Reviewer is an explicit experiment, never a production default layer."""

    return os.environ.get(
        "HYPOARGUS_REWRITE_REVIEW_ENABLED", "0"
    ).strip().casefold() in {"1", "true", "yes", "on"}


def _sources(
    decision: ParagraphJudgmentDecision,
    bundles: dict[str, AISearchEvidenceBundle],
) -> list[Source]:
    wanted = set(decision.source_ids)
    wanted.update(
        claim.source_id for claim in decision.evidence_claims if claim.source_id
    )
    rows: dict[str, Source] = {}
    selected_claim_text_by_source: dict[str, list[str]] = {}
    for claim in decision.evidence_claims:
        if not claim.source_id:
            continue
        text = (claim.atomic_claim_text or claim.claim_text).strip()
        if text:
            selected_claim_text_by_source.setdefault(claim.source_id, []).append(text)
    for bundle in bundles.values():
        if bundle.paragraph_id != decision.paragraph_id:
            continue
        for source in bundle.sources:
            if wanted and source.source_id not in wanted:
                continue
            selected_claim_text = "\n".join(
                dict.fromkeys(selected_claim_text_by_source.get(source.source_id, []))
            )
            content = selected_claim_text or source.summary or source.snippet or ""
            if not content.strip():
                continue
            rows.setdefault(
                source.source_id,
                Source(
                    source_id=source.source_id,
                    kind=RetrievalKind.NETWORK,
                    origin="bocha_ai_search",
                    title=source.title or None,
                    snippet=content,
                    locator=source.url,
                    admission_status="ACCEPTED",
                ),
            )
    # Judgment already selected the Claim/Source ownership.  Do not silently
    # truncate later selected sources before Rewrite planning.
    return list(rows.values())


def _canonical_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold()
    return re.sub(r"[\W_]+", "", text)


def _punctuation_only(original: str, proposal: str) -> bool:
    return _canonical_text(original) == _canonical_text(proposal)


_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _html_structure_signature(value: str) -> tuple[str, ...]:
    """Return the ordered HTML skeleton, excluding all visible cell text."""

    return tuple(
        re.sub(r"\s+", " ", match.group(0).strip()).casefold()
        for match in _HTML_TAG_RE.finditer(value or "")
    )


def _table_text_only_rewrite(original: str, proposal: str) -> str:
    """Project proposal text diffs onto the original table markup.

    Full-paragraph writers sometimes preserve ``<table>`` but collapse inner
    ``<p>`` boundaries.  For table paragraphs, the document contract permits
    content changes but not accidental structural rewrites.  Diff the visible
    text and apply only those text edits to the original raw string, retaining
    every original HTML tag byte-for-byte.
    """

    if "<table" not in original.casefold() or original == proposal:
        return proposal

    def visible_with_boundaries(value: str) -> tuple[str, list[int]]:
        visible: list[str] = []
        boundaries = [0]
        index = 0
        while index < len(value):
            if value[index] == "<":
                close = value.find(">", index + 1)
                if close >= 0:
                    index = close + 1
                    boundaries[-1] = index
                    continue
            visible.append(value[index])
            index += 1
            boundaries.append(index)
        return "".join(visible), boundaries

    original_visible, raw_boundaries = visible_with_boundaries(original)
    proposal_visible = _HTML_TAG_RE.sub("", proposal)
    edits: list[tuple[int, int, str]] = []
    for tag, a1, a2, b1, b2 in SequenceMatcher(
        a=original_visible,
        b=proposal_visible,
        autojunk=False,
    ).get_opcodes():
        if tag == "equal":
            continue
        before = original_visible[a1:a2]
        after = proposal_visible[b1:b2]
        if not (_canonical_text(before) or _canonical_text(after)):
            continue
        edits.append((raw_boundaries[a1], raw_boundaries[a2], after))
    rebuilt = original
    for start, end, replacement in reversed(edits):
        rebuilt = f"{rebuilt[:start]}{replacement}{rebuilt[end:]}"
    return rebuilt


_DOCUMENT_PROCESS_LANGUAGE_RE = re.compile(
    r"(?:请用户|请补充|请明确|"
    r"未(?:能|经)?(?:检索|查询|查到|找到)|没有找到(?:直接)?证据|"
    r"(?:证据|资料).{0,12}(?:不足|不充分|缺失|有限(?!公司))|"
    r"信息(?!技术).{0,12}(?:不足|不充分|缺失|有限(?!公司))|"
    r"外部权威资料未能|给定上下文中?未(?:直接)?提及|"
    r"(?:文中|上下文中)未(?:直接)?提及|可(?:大致|进一步)了解相关要求|"
    r"基于当前教育政策文件(?:的)?解读|"
    r"实际操作中可能存在差异|当前信息主要基于|具体.*?参考最新|"
    r"根据现有资料.*?证据|\（注[:：]|\(注[:：]|"
    r"建议(?:进一步)?(?:调研|研究|核验|查证)|"
    r"根据(?:提供|给定|检索到)的(?:外部)?(?:证据|资料)|"
    r"在原文基础上(?:补充|修改|调整))"
)

_UNPROFESSIONAL_PROSE_RE = re.compile(
    r"(?:建立有|与(?:方案|文档|上下文).{0,12}一致的(?:术语|表述)|"
    r"(?:action|claim|source)[-_ ]?id|approved[_ ]?plan)",
    re.IGNORECASE,
)

_DISCOURSE_MARKER_RE = re.compile(
    r"(?:具体而言|也就是说|换言之|此外|与此同时|同时|因此|因而|从而|"
    r"进一步(?:地)?|并且|而且|需要指出的是|值得注意的是|在此基础上)"
)

_NUMERIC_FACT_RE = re.compile(
    r"(?<![0-9A-Za-z])\d+(?:\.\d+)?(?:\s*(?:%|％|学分|学时|课时|门|名|人|"
    r"年|月|日|周|学期|万元|亿元|:\s*1|：\s*1))?"
)

def _canonical_without_discourse_markers(value: str) -> str:
    return _canonical_text(_DISCOURSE_MARKER_RE.sub("", value or ""))


def _numeric_facts(value: str) -> Counter[str]:
    """Extract factual numbers while ignoring Markdown/list ordinal prefixes."""

    without_ordinals = re.sub(r"(?m)^\s*\d+\s*[\.、]\s*", "", value or "")
    return Counter(
        re.sub(r"\s+", "", match.group(0)).replace("％", "%")
        for match in _NUMERIC_FACT_RE.finditer(without_ordinals)
    )


def _content_materialized(required: str, proposal: str) -> bool:
    """Conservative surface-semantic check for a planned body requirement."""

    wanted = _canonical_text(required)
    body = _canonical_text(proposal)
    if not wanted:
        return True
    if wanted in body:
        return True
    if len(wanted) <= 3:
        return False
    bigrams = {wanted[index : index + 2] for index in range(len(wanted) - 1)}
    if not bigrams:
        return False
    return sum(gram in body for gram in bigrams) / len(bigrams) >= 0.62


def _required_content_grounded(required: str, claims: list[EvidenceClaim]) -> bool:
    """Require evidence-planned prose to retain a material semantic overlap."""

    if not claims:
        return False
    evidence = "\n".join(
        claim.atomic_claim_text or claim.claim_text for claim in claims
    )
    candidate = re.sub(r"(?:可参考|可结合|可借鉴|作为参考)", "", required or "")
    return _content_materialized(candidate, evidence)


def _entry_target_ranges(original: str, entry: RewritePlanEntry) -> list[tuple[int, int]]:
    if entry.full_paragraph_rewrite:
        return [(0, len(original))]
    target = entry.target_text
    if not target:
        return []
    return [match.span() for match in re.finditer(re.escape(target), original)]


def _diff_entry_ids(
    original: str,
    plan: RewritePlanEnvelope,
    start: int,
    end: int,
) -> tuple[list[str], list[str]]:
    action_ids: list[str] = []
    claim_ids: list[str] = []
    for entry in plan.entries:
        ranges = _entry_target_ranges(original, entry)
        owned = any(
            (range_start <= start <= range_end)
            if start == end
            else (start < range_end and end > range_start)
            for range_start, range_end in ranges
        )
        if not owned:
            continue
        action_ids.append(entry.action_id)
        claim_ids.extend(entry.evidence_claim_ids)
    return list(dict.fromkeys(action_ids)), list(dict.fromkeys(claim_ids))


def _contains_document_process_language(value: str) -> bool:
    """Detect backend retrieval/audit wording that cannot enter document prose."""

    return bool(_DOCUMENT_PROCESS_LANGUAGE_RE.search(value or ""))


def _deterministic_term_normalization(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
) -> tuple[RewritePlanEnvelope, RewriteWriteEnvelope] | None:
    """Apply contract-authorized internal term normalization without prose regeneration."""

    contract = decision.semantic_contract
    actions = [action for action in decision.actions if action.document_patch_required]
    if contract is None or not actions or any(
        action.action_type is not RewriteActionType.NORMALIZE_TERM
        or action.selected_claim_ids
        or action.selected_source_ids
        for action in actions
    ):
        return None

    predicate_by_action: dict[str, tuple[str, str]] = {}
    for predicate in contract.plan.required_effects:
        if (
            predicate.predicate_type.value == "EXACT_REPLACEMENT"
            and predicate.action_id
            and predicate.old_text
            and predicate.new_text
        ):
            predicate_by_action[predicate.action_id] = (
                predicate.old_text,
                predicate.new_text,
            )
    if set(predicate_by_action) != {action.action_id for action in actions}:
        return None

    proposed = paragraph.original_content
    entries: list[RewritePlanEntry] = []
    for action in actions:
        old_text, new_text = predicate_by_action[action.action_id]
        if old_text not in proposed:
            return None
        proposed = proposed.replace(old_text, new_text)
        entries.append(
            RewritePlanEntry(
                action_id=action.action_id,
                target_text=old_text,
                defect=f"术语“{old_text}”与文档统一表述不一致。",
                revision_goal=f"统一为“{new_text}”。",
                required_content=[new_text],
                full_paragraph_rewrite=False,
            )
        )
    if proposed == paragraph.original_content:
        return None
    summary = "；".join(
        f"将“{predicate_by_action[action.action_id][0]}”统一为"
        f"“{predicate_by_action[action.action_id][1]}”"
        for action in actions
    )
    return (
        RewritePlanEnvelope(
            paragraph_id=paragraph.paragraph_id,
            entries=entries,
            plan_summary=summary,
        ),
        RewriteWriteEnvelope(
            proposed_text=proposed,
            applied_action_ids=[action.action_id for action in actions],
            change_summary=summary,
        ),
    )


def _replace_last(value: str, old: str, new: str) -> str:
    index = value.rfind(old)
    if index < 0:
        return value
    return f"{value[:index]}{new}{value[index + len(old):]}"


def _reduce_occurrences(value: str, atom: str, expected_count: int) -> str:
    """Reduce an exact repeated atom while preserving its surrounding prose."""

    if not atom or value.count(atom) <= expected_count:
        return value
    result = value
    while result.count(atom) > expected_count:
        matches = list(re.finditer(re.escape(atom), result))
        remove_match = matches[-1]
        start, end = remove_match.span()
        preceding = re.search(r"[、，,；;]\s*$", result[:start])
        following = re.match(r"\s*[、，,；;]", result[end:])
        if preceding is not None:
            start = preceding.start()
        elif following is not None:
            end += following.end()
        result = f"{result[:start]}{result[end:]}"
    return result


def _deterministic_internal_contract_rewrite(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
) -> tuple[RewritePlanEnvelope, RewriteWriteEnvelope] | None:
    """Execute exact, document-internal Actions without asking a prose model.

    This is the useful deterministic-map idea from the reference branch, kept
    deliberately narrow: the Judgment contract must already contain closed,
    machine-verifiable predicates.  It does not infer a new edit or use external
    evidence, so it cannot reduce the model's ability on open-ended rewriting.
    """

    contract = decision.semantic_contract
    actions = [action for action in decision.actions if action.document_patch_required]
    supported_types = {
        RewriteActionType.FIX_TYPO,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
    }
    if (
        contract is None
        or not actions
        or any(
            action.origin_type is not RewriteActionOrigin.DOCUMENT_INTERNAL
            or action.action_type not in supported_types
            or action.selected_claim_ids
            or action.selected_source_ids
            or action.selected_structured_result_ids
            for action in actions
        )
    ):
        return None

    proposed = paragraph.original_content
    entries: list[RewritePlanEntry] = []
    summaries: list[str] = []
    for action in actions:
        predicates = contract.plan.action_acceptance_predicates.get(
            action.action_id, []
        )
        changed = proposed
        required_content: list[str] = []
        if action.action_type in {
            RewriteActionType.FIX_TYPO,
            RewriteActionType.NORMALIZE_TERM,
        }:
            exact = next(
                (
                    predicate
                    for predicate in predicates
                    if predicate.predicate_type is SemanticPredicateType.EXACT_REPLACEMENT
                    and predicate.old_text
                    and predicate.new_text
                ),
                None,
            )
            if exact is None or exact.old_text not in changed:
                return None
            changed = changed.replace(exact.old_text, exact.new_text)
            required_content = [exact.new_text]
            summaries.append(f"将“{exact.old_text}”修正为“{exact.new_text}”")
        elif action.action_type is RewriteActionType.REMOVE_DUPLICATION:
            count_predicate = next(
                (
                    predicate
                    for predicate in predicates
                    if predicate.predicate_type is SemanticPredicateType.COUNT_EQUALS
                    and predicate.old_text
                    and predicate.expected_count is not None
                ),
                None,
            )
            if count_predicate is None:
                return None
            changed = _reduce_occurrences(
                changed,
                count_predicate.old_text,
                count_predicate.expected_count,
            )
            if changed.count(count_predicate.old_text) != count_predicate.expected_count:
                return None
            required_content = (
                [count_predicate.old_text] if count_predicate.expected_count else []
            )
            summaries.append(
                f"将重复内容“{count_predicate.old_text}”保留"
                f"{count_predicate.expected_count}次"
            )
        else:
            old_predicate = next(
                (
                    predicate
                    for predicate in predicates
                    if predicate.predicate_type is SemanticPredicateType.OLD_TEXT_ABSENT
                    and predicate.old_text
                ),
                None,
            )
            new_predicate = next(
                (
                    predicate
                    for predicate in predicates
                    if predicate.predicate_type is SemanticPredicateType.NEW_TEXT_PRESENT
                    and predicate.new_text
                ),
                None,
            )
            numeric = next(
                (
                    predicate
                    for predicate in predicates
                    if predicate.predicate_type is SemanticPredicateType.NUMERIC_SUM_EQUALS
                    and predicate.expected_value
                    and predicate.unit
                ),
                None,
            )
            if old_predicate is None or old_predicate.old_text not in changed:
                return None
            replacement = new_predicate.new_text if new_predicate is not None else ""
            if numeric is not None:
                expected_number = float(numeric.expected_value)
                component_total = sum(float(value) for value in numeric.component_values)
                if abs(component_total - expected_number) > 1e-9:
                    return None
                replacement = re.sub(
                    rf"\d+(?:\.\d+)?\s*{re.escape(numeric.unit)}",
                    f"{numeric.expected_value}{numeric.unit}",
                    old_predicate.old_text,
                    count=1,
                )
            if not replacement:
                return None
            changed = _replace_last(changed, old_predicate.old_text, replacement)
            required_content = [replacement]
            summaries.append(
                f"将“{old_predicate.old_text}”修正为“{replacement}”"
            )

        if changed == proposed:
            return None
        proposed = changed
        entries.append(
            RewritePlanEntry(
                action_id=action.action_id,
                target_text=action.target_text,
                defect=action.expected_change,
                revision_goal=action.expected_change,
                required_content=required_content,
                full_paragraph_rewrite=False,
            )
        )

    summary = "；".join(summaries)
    return (
        RewritePlanEnvelope(
            paragraph_id=paragraph.paragraph_id,
            entries=entries,
            plan_summary=summary,
        ),
        RewriteWriteEnvelope(
            proposed_text=proposed,
            applied_action_ids=[action.action_id for action in actions],
            change_summary=summary,
        ),
    )


def _heading_line(value: str) -> str:
    for line in (value or "").splitlines():
        if re.match(r"^\s*#{1,10}\s+", line):
            return line.rstrip()
    return ""


def _validate_plan(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    plan: RewritePlanEnvelope,
    sources: list[Source],
    session_context: SessionContext,
) -> list[str]:
    # Program-context applicability and cross-source transfer have already
    # been decided once by Paragraph Judgment.  This gate validates only the
    # executable Plan contract; it must not become a second semantic judge.
    del session_context
    reasons: list[str] = []
    if plan.paragraph_id != paragraph.paragraph_id:
        reasons.append("PLAN_PARAGRAPH_MISMATCH")
    if not plan.entries:
        reasons.append("PLAN_EMPTY")
        return reasons
    action_by_id = {
        action.action_id: action
        for action in decision.actions
        if action.document_patch_required
    }
    planned_ids = [entry.action_id for entry in plan.entries]
    unknown_ids = set(planned_ids) - set(action_by_id)
    if unknown_ids:
        reasons.append("PLAN_UNKNOWN_ACTION")
    if set(action_by_id) - set(planned_ids):
        reasons.append("PLAN_ACTION_OMITTED")
    if len(planned_ids) != len(set(planned_ids)):
        reasons.append("PLAN_DUPLICATE_ACTION")
    claim_by_id = {claim.claim_id: claim for claim in decision.evidence_claims}
    valid_structured_ids = set(decision.structured_result_ids)
    valid_source_ids = {source.source_id for source in sources}
    valid_source_ids.update(decision.source_ids)
    for entry in plan.entries:
        if not entry.defect.strip() or not entry.revision_goal.strip():
            reasons.append("PLAN_MISSING_INTENT")
        if not entry.full_paragraph_rewrite and not entry.target_text.strip():
            reasons.append("PLAN_TARGET_REQUIRED")
        if (
            not entry.full_paragraph_rewrite
            and entry.target_text.strip()
            and entry.target_text not in paragraph.original_content
        ):
            reasons.append("PLAN_TARGET_NOT_FOUND")
        if set(entry.evidence_claim_ids) - set(claim_by_id):
            reasons.append("PLAN_UNKNOWN_CLAIM")
        if set(entry.structured_result_ids) - valid_structured_ids:
            reasons.append("PLAN_UNKNOWN_STRUCTURED_RESULT")
        if set(entry.source_ids) - valid_source_ids:
            reasons.append("PLAN_UNKNOWN_SOURCE")
        action = action_by_id.get(entry.action_id)
        entry_claims = [
            claim_by_id[claim_id]
            for claim_id in entry.evidence_claim_ids
            if claim_id in claim_by_id
        ]
        if any(
            claim.admission is not EvidenceClaimAdmission.WRITABLE
            for claim in entry_claims
        ):
            reasons.append("PLAN_NON_WRITABLE_CLAIM")
        if action is not None and (
            set(entry.evidence_claim_ids) - set(action.selected_claim_ids)
        ):
            reasons.append("PLAN_CLAIM_NOT_ACTION_AUTHORIZED")
        if action is not None and any(
            claim.allowed_operations
            and action.action_type not in claim.allowed_operations
            for claim in entry_claims
        ):
            reasons.append("PLAN_CLAIM_OPERATION_NOT_ALLOWED")
        if action is not None and action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH:
            if not entry.required_content:
                reasons.append("PLAN_EXTERNAL_REQUIRED_CONTENT_EMPTY")
            if not (entry.evidence_claim_ids or entry.structured_result_ids):
                reasons.append("PLAN_EXTERNAL_EVIDENCE_REQUIRED")
            if entry.evidence_claim_ids and not entry_claims:
                reasons.append("PLAN_EXTERNAL_CLAIM_UNAVAILABLE")
            if entry_claims and not entry.structured_result_ids:
                for required in entry.required_content:
                    if not _required_content_grounded(required, entry_claims):
                        reasons.append("PLAN_REQUIRED_CONTENT_UNGROUNDED")
                        break
        if (
            action is not None
            and action.action_type is RewriteActionType.REMOVE_DUPLICATION
            and decision.semantic_contract is not None
        ):
            predicates = decision.semantic_contract.plan.action_acceptance_predicates.get(
                action.action_id, []
            )
            duplicate_predicate = next(
                (
                    predicate
                    for predicate in predicates
                    if predicate.predicate_type is SemanticPredicateType.COUNT_EQUALS
                    and predicate.old_text
                    and predicate.expected_count is not None
                ),
                None,
            )
            if (
                duplicate_predicate is None
                or paragraph.original_content.count(duplicate_predicate.old_text)
                <= duplicate_predicate.expected_count
            ):
                reasons.append("PLAN_DUPLICATION_NOT_PROVEN")
        if action is not None and action.selected_claim_ids:
            if not set(action.selected_claim_ids).intersection(entry.evidence_claim_ids):
                reasons.append("PLAN_SELECTED_CLAIM_UNUSED")
        if action is not None and action.selected_structured_result_ids:
            if not set(action.selected_structured_result_ids).intersection(
                entry.structured_result_ids
            ):
                reasons.append("PLAN_SELECTED_STRUCTURED_RESULT_UNUSED")
    return list(dict.fromkeys(reasons))


def _bind_plan_sources_to_claims(
    plan: RewritePlanEnvelope,
    decision: ParagraphJudgmentDecision,
) -> RewritePlanEnvelope:
    """Derive Source ownership from the Claim refs already selected by Plan.

    ``source_ids`` are redundant once a Plan has selected item-owned Claim IDs.
    Asking the model to reproduce both identifiers caused valid plans to fail
    when it emitted a source title or URL in the ID field. This normalization
    changes no evidence choice or prose instruction: it only projects each
    selected Claim's canonical source identifier into the audit field.
    """

    claim_by_id = {claim.claim_id: claim for claim in decision.evidence_claims}
    entries = []
    for entry in plan.entries:
        source_ids = list(
            dict.fromkeys(
                claim_by_id[claim_id].source_id
                for claim_id in entry.evidence_claim_ids
                if claim_id in claim_by_id and claim_by_id[claim_id].source_id
            )
        )
        entries.append(entry.model_copy(update={"source_ids": source_ids}))
    return plan.model_copy(update={"entries": entries})


def _numeric_authorization(
    decision: ParagraphJudgmentDecision,
    plan: RewritePlanEnvelope,
) -> tuple[Counter[str], Counter[str]]:
    """Return independently authorised old/new numeric facts.

    Planner prose is deliberately excluded: only Judgment Actions, admitted
    Claims, structured-result Actions and canonical predicates may authorise a
    numeric mutation.
    """

    claim_by_id = {claim.claim_id: claim for claim in decision.evidence_claims}
    action_by_id = {action.action_id: action for action in decision.actions}
    old_texts: list[str] = []
    new_texts: list[str] = []
    numeric_change_actions = {
        RewriteActionType.FIX_TYPO,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
        RewriteActionType.FACT_CORRECTION,
    }
    for entry in plan.entries:
        action = action_by_id.get(entry.action_id)
        for claim_id in entry.evidence_claim_ids:
            claim = claim_by_id.get(claim_id)
            if claim is not None and claim.admission is EvidenceClaimAdmission.WRITABLE:
                new_texts.append(claim.atomic_claim_text or claim.claim_text)
        if action is None:
            continue
        if action.action_type in numeric_change_actions:
            old_texts.append(action.target_text)
        if action.selected_structured_result_ids:
            new_texts.extend((action.expected_change, *action.required_atoms))
    contract = decision.semantic_contract
    if contract is not None:
        for predicates in contract.plan.action_acceptance_predicates.values():
            for predicate in predicates:
                old_texts.append(predicate.old_text)
                new_texts.extend(
                    (
                        predicate.new_text,
                        predicate.expected_value + predicate.unit,
                        *predicate.required_atoms,
                    )
                )
    return _numeric_facts("\n".join(old_texts)), _numeric_facts("\n".join(new_texts))


def _diff_outside_plan_targets(
    original: str,
    proposal: str,
    plan: RewritePlanEnvelope,
) -> bool:
    for tag, a1, a2, b1, b2 in SequenceMatcher(
        a=original, b=proposal, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        before = original[a1:a2]
        after = proposal[b1:b2]
        if not (_canonical_text(before) or _canonical_text(after)):
            continue
        action_ids, _claim_ids = _diff_entry_ids(original, plan, a1, a2)
        if not action_ids:
            return True
    return False


def _validate_write(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    plan: RewritePlanEnvelope,
    written: RewriteWriteEnvelope,
    sources: list[Source],
    session_context: SessionContext,
) -> list[str]:
    original = paragraph.original_content
    proposal = written.proposed_text.strip()
    reasons: list[str] = []
    if not proposal:
        return ["WRITE_EMPTY"]
    if _canonical_text(original) == _canonical_text(proposal):
        reasons.append("WRITE_NO_SUBSTANTIVE_DIFF")
    if _punctuation_only(original, proposal):
        reasons.append("WRITE_PUNCTUATION_ONLY")
    if (
        _canonical_without_discourse_markers(original)
        == _canonical_without_discourse_markers(proposal)
    ):
        reasons.append("WRITE_DISCOURSE_MARKER_ONLY")
    planned_ids = {entry.action_id for entry in plan.entries}
    if not planned_ids.issubset(set(written.applied_action_ids)):
        reasons.append("WRITE_ACTION_OMITTED")
    if set(written.applied_action_ids) - planned_ids:
        reasons.append("WRITE_UNKNOWN_APPLIED_ACTION")
    planned_claim_ids = {
        claim_id for entry in plan.entries for claim_id in entry.evidence_claim_ids
    }
    if not planned_claim_ids.issubset(set(written.applied_claim_ids)):
        reasons.append("WRITE_EVIDENCE_OMITTED")
    if set(written.applied_claim_ids) - planned_claim_ids:
        reasons.append("WRITE_UNKNOWN_APPLIED_CLAIM")
    planned_structured_ids = {
        result_id for entry in plan.entries for result_id in entry.structured_result_ids
    }
    if not planned_structured_ids.issubset(
        set(written.applied_structured_result_ids)
    ):
        reasons.append("WRITE_STRUCTURED_EVIDENCE_OMITTED")
    if set(written.applied_structured_result_ids) - planned_structured_ids:
        reasons.append("WRITE_UNKNOWN_APPLIED_STRUCTURED_RESULT")
    if any(
        required.strip() and not _content_materialized(required, proposal)
        for entry in plan.entries
        for required in entry.required_content
    ):
        reasons.append("WRITE_REQUIRED_CONTENT_MISSING")
    original_heading = _heading_line(original)
    if original_heading and original_heading not in proposal:
        reasons.append("WRITE_HEADING_DROPPED")
    if "<table" in original.lower():
        lowered = proposal.lower()
        if "<table" not in lowered or lowered.count("<table") != lowered.count("</table>"):
            reasons.append("WRITE_TABLE_BROKEN")
        if _html_structure_signature(original) != _html_structure_signature(proposal):
            reasons.append("WRITE_TABLE_STRUCTURE_CHANGED")
    compact_original = re.sub(r"\s+", "", original)
    compact_proposal = re.sub(r"\s+", "", proposal)
    action_types = {
        action.action_type
        for action in decision.actions
        if action.document_patch_required
    }
    if len(compact_original) >= 80 and len(compact_proposal) < len(compact_original) * 0.45:
        reasons.append("WRITE_EXCESSIVE_DELETION")
    if _contains_document_process_language(proposal):
        reasons.append("WRITE_PROCESS_LANGUAGE")
    if _UNPROFESSIONAL_PROSE_RE.search(proposal):
        reasons.append("WRITE_UNPROFESSIONAL_PROSE")
    if re.search(r"(?:action_id|claim_id|source_id|approved_plan|Judgment|Rewrite)", proposal, re.I):
        reasons.append("WRITE_INTERNAL_LANGUAGE")
    if re.search(r"[，、：；]\s*$", compact_proposal):
        reasons.append("WRITE_SENTENCE_FRAGMENT")
    if _diff_outside_plan_targets(original, proposal, plan):
        reasons.append("WRITE_DIFF_OUTSIDE_PLAN_TARGET")
    actual_action_ids = {
        action_id
        for row in _actual_diff_atoms(original, proposal, plan=plan)
        for action_id in row.get("action_ids", [])
    }
    if planned_ids - actual_action_ids:
        reasons.append("WRITE_ACTION_NOT_MATERIALIZED")
    original_numbers = _numeric_facts(original)
    proposal_numbers = _numeric_facts(proposal)
    authorised_old, authorised_new = _numeric_authorization(decision, plan)
    removed_numbers = original_numbers - proposal_numbers
    added_numbers = proposal_numbers - original_numbers
    if any(
        count > authorised_old.get(number, 0)
        for number, count in removed_numbers.items()
    ) or any(
        count > authorised_new.get(number, 0)
        for number, count in added_numbers.items()
    ):
        reasons.append("WRITE_UNAUTHORIZED_NUMERIC_CHANGE")
    changed_char_count = sum(
        len(re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", chunk))
        for tag, a1, a2, b1, b2 in SequenceMatcher(
            a=original, b=proposal, autojunk=False
        ).get_opcodes()
        if tag != "equal"
        for chunk in (original[a1:a2], proposal[b1:b2])
    )
    substantive_short_fix_types = {
        RewriteActionType.FIX_TYPO,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.FACT_CORRECTION,
    }
    if (
        changed_char_count <= 8
        and not planned_structured_ids
        and not action_types.intersection(substantive_short_fix_types)
    ):
        reasons.append("WRITE_TRIVIAL_DIFF")
    program = session_context.program_context
    target_region = (program.employment_region or "").strip() if program else ""
    if target_region and target_region not in original and target_region in proposal:
        # Region applicability is owned by Judgment, not re-decided here.  The
        # write gate only verifies provenance: a newly materialised region must
        # already be present in an admitted Claim/Source or in the canonical
        # Judgment Action that authorised the paragraph change.  Planner prose
        # is deliberately excluded because it cannot create new authority.
        authorized_text = " ".join(
            [
                *(source.snippet or "" for source in sources),
                *(claim.atomic_claim_text or claim.claim_text for claim in decision.evidence_claims),
                *(
                    " ".join([action.expected_change, *action.required_atoms])
                    for action in decision.actions
                    if action.document_patch_required
                ),
            ]
        )
        if target_region not in authorized_text:
            reasons.append("WRITE_TARGET_REGION_UNGROUNDED")
    return list(dict.fromkeys(reasons))


def _actual_diff_atoms(
    original: str,
    proposal: str,
    *,
    plan: RewritePlanEnvelope,
) -> list[dict[str, object]]:
    matcher = SequenceMatcher(a=original, b=proposal, autojunk=False)
    rows: list[dict[str, object]] = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        before_text = original[a1:a2]
        after_text = proposal[b1:b2]
        if not (_canonical_text(before_text) or _canonical_text(after_text)):
            continue
        action_ids, claim_ids = _diff_entry_ids(original, plan, a1, a2)
        rows.append(
            {
                "operation": tag.upper(),
                "before_text": before_text,
                "after_text": after_text,
                "action_ids": list(action_ids),
                "claim_ids": list(claim_ids),
            }
        )
    return rows


def _diff_reason(diff_atoms: list[dict[str, object]]) -> str:
    """Build the public revision reason exclusively from the accepted diff."""

    material = [
        row
        for row in diff_atoms
        if _canonical_text(str(row.get("before_text", "")))
        or _canonical_text(str(row.get("after_text", "")))
    ]
    if not material:
        return ""

    def compact(value: object, limit: int = 72) -> str:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        return text if len(text) <= limit else f"{text[: limit - 1]}…"

    descriptions: list[str] = []
    for row in material[:3]:
        operation = str(row.get("operation", ""))
        before = compact(row.get("before_text"))
        after = compact(row.get("after_text"))
        if operation == "INSERT":
            descriptions.append(f"补充“{after}”")
        elif operation == "DELETE":
            descriptions.append(f"删除“{before}”")
        else:
            descriptions.append(f"将“{before}”修订为“{after}”")
    suffix = "等实际变化" if len(material) > 3 else ""
    return f"已{'；'.join(descriptions)}{suffix}。"


def _mode(value: ParagraphJudgmentRewriteType | None) -> RewriteMode:
    if value is ParagraphJudgmentRewriteType.FACT_CORRECTION:
        return RewriteMode.CORRECTION
    if value is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE:
        return RewriteMode.EDITORIAL_REWRITE
    return RewriteMode.EVIDENCE_ENHANCEMENT


def _policy(value: ParagraphJudgmentRewriteType | None) -> RewritePolicy:
    if value is ParagraphJudgmentRewriteType.FACT_CORRECTION:
        return RewritePolicy.EVIDENCE_CORRECTION
    if value is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE:
        return RewritePolicy.INTERNAL_CONSISTENCY_CORRECTION
    return RewritePolicy.EVIDENCE_ENHANCEMENT


def _hypothesis_ids(
    decision: ParagraphJudgmentDecision,
    paragraph_id: str,
    arguments: list[Argument],
) -> list[str]:
    if decision.semantic_contract is not None:
        ids = list(decision.semantic_contract.plan.diagnosis_ids)
        if ids:
            return ids
    return list(
        dict.fromkeys(
            hypothesis.hypothesis_id
            for argument in arguments
            if argument.paragraph_id == paragraph_id
            for hypothesis in argument.candidate_hypotheses
        )
    )


def _failed_metadata(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    reasons: list[str],
    hypothesis_ids: list[str],
    *,
    semantic_contract: object | None = None,
) -> RewriteMetadata:
    return RewriteMetadata(
        paragraph_id=paragraph.paragraph_id,
        rewrite_type=(
            "DOCUMENT_INTERNAL"
            if decision.rewrite_type is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
            else "JUDGMENT_DRIVEN"
        ),
        diagnosis_title=decision.diagnosis_title,
        diagnosis_content=decision.diagnosis_content,
        revision_reason_plan=decision.revision_reason_plan,
        revision_basis=decision.revision_basis,
        validation_route=ValidationRoute.HARD_ERROR,
        initial_validation_route=ValidationRoute.HARD_ERROR,
        repair_reason_codes=list(reasons),
        repair_origin_task_ids=list(decision.external_task_ids),
        hypothesis_ids=hypothesis_ids,
        diagnosis_ids=hypothesis_ids,
        quality_status="FAILED",
        quality_grade="REJECTED",
        quality_violations=list(reasons),
        rewrite_mode=_mode(decision.rewrite_type),
        rewrite_policy=_policy(decision.rewrite_type),
        rewrite_execution_kind=RewriteExecutionKind.PRESERVE_EXACT,
        direct_decision_source="PLAN_WRITE_REWRITE",
        semantic_contract=semantic_contract or decision.semantic_contract,
    )


def _predicate_satisfied(
    predicate: SemanticAcceptancePredicate,
    *,
    original: str,
    final_text: str,
    execution: SemanticRevisionExecution,
    decision: ParagraphJudgmentDecision,
    unplanned_diff_atoms: list[dict[str, object]],
) -> bool:
    """Evaluate one canonical predicate from the applied Plan/Write execution.

    The Plan+Write path emits a full paragraph instead of semantic span patches,
    so it cannot reuse the patch executor's declarations as proof.  These checks
    deliberately inspect only the immutable original, the actual final text and
    Python-derived materialization records.
    """

    kind = predicate.predicate_type
    if kind is SemanticPredicateType.EXACT_REPLACEMENT:
        return bool(
            predicate.old_text
            and predicate.new_text
            and predicate.old_text in original
            and predicate.old_text not in final_text
            and predicate.new_text in final_text
            and any(
                predicate.action_id in set(row.get("action_ids") or [])
                and predicate.old_text in str(row.get("before_text") or "")
                and predicate.new_text in str(row.get("after_text") or "")
                for row in execution.actual_diff_atoms
            )
        )
    if kind is SemanticPredicateType.OLD_TEXT_ABSENT:
        return bool(predicate.old_text and predicate.old_text not in final_text)
    if kind is SemanticPredicateType.NEW_TEXT_PRESENT:
        return bool(predicate.new_text and predicate.new_text in final_text)
    if kind is SemanticPredicateType.COUNT_EQUALS:
        return bool(
            predicate.old_text
            and predicate.expected_count is not None
            and final_text.count(predicate.old_text) == predicate.expected_count
        )
    if kind is SemanticPredicateType.NUMERIC_SUM_EQUALS:
        try:
            expected = float(predicate.expected_value)
            components = [float(value) for value in predicate.component_values]
        except (TypeError, ValueError):
            return False
        if not predicate.unit or not components or abs(sum(components) - expected) > 1e-9:
            return False
        final_values = [
            match.group(1)
            for match in re.finditer(
                rf"(\d+(?:\.\d+)?)\s*{re.escape(predicate.unit)}",
                final_text,
                re.I,
            )
        ]
        return bool(
            predicate.expected_value in final_values
            and all(
                final_values.count(value) >= predicate.component_values.count(value)
                for value in set(predicate.component_values)
            )
        )
    if kind is SemanticPredicateType.FACT_ATOM_PRESERVED:
        atom = predicate.old_text or predicate.expected_value
        return bool(atom and atom in final_text)
    if kind is SemanticPredicateType.FACT_ATOM_ADDED_WITH_CLAIM:
        atom = predicate.new_text or predicate.expected_value
        return bool(
            atom
            and atom not in original
            and atom in final_text
            and predicate.claim_id
            and any(
                row.get("claim_id") == predicate.claim_id
                for row in execution.claim_materializations
            )
        )
    if kind is SemanticPredicateType.FACT_ATOM_REMOVED_WITH_AUTHORIZATION:
        atom = predicate.old_text or predicate.expected_value
        return bool(
            atom
            and atom in original
            and atom not in final_text
            and predicate.action_id
            and any(
                predicate.action_id in set(row.get("action_ids") or [])
                for row in execution.actual_diff_atoms
            )
        )
    if kind is SemanticPredicateType.CLAIM_MATERIALIZED:
        if predicate.claim_id:
            return any(
                row.get("claim_id") == predicate.claim_id
                and bool(str(row.get("materialized_text") or "").strip())
                for row in execution.claim_materializations
            )
        action = next(
            (
                item
                for item in (
                    decision.semantic_contract.plan.ordered_actions
                    if decision.semantic_contract is not None
                    else []
                )
                if item.action_id == predicate.action_id
            ),
            None,
        )
        selected = set(action.selected_claim_ids if action is not None else [])
        return bool(
            selected
            and any(
                row.get("claim_id") in selected
                and bool(str(row.get("materialized_text") or "").strip())
                for row in execution.claim_materializations
            )
        )
    if kind is SemanticPredicateType.MINIMUM_MATERIALITY:
        return any(
            predicate.action_id in set(row.get("action_ids") or [])
            and (
                _canonical_text(str(row.get("before_text") or ""))
                != _canonical_text(str(row.get("after_text") or ""))
            )
            for row in execution.actual_diff_atoms
        )
    if kind is SemanticPredicateType.EXISTING_RELATION_LINKED:
        return bool(
            predicate.required_atoms
            and any(
                predicate.action_id in set(row.get("action_ids") or [])
                and all(
                    atom in str(row.get("after_text") or "")
                    for atom in predicate.required_atoms
                )
                and not all(
                    atom in str(row.get("before_text") or "")
                    for atom in predicate.required_atoms
                )
                for row in execution.actual_diff_atoms
            )
        )
    if kind is SemanticPredicateType.NO_UNPLANNED_DIFF:
        return not unplanned_diff_atoms
    if kind is SemanticPredicateType.STRUCTURE_PRESERVED:
        return _structure_preserved(original, final_text)
    if kind is SemanticPredicateType.NORMATIVE_STRENGTH_PRESERVED:
        return _normative_strength_preserved(original, final_text)
    return False


_NORMATIVE_STRENGTH_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (5, re.compile(r"(?:方可|必须|务必|严禁|不得|禁止|须|must|shall|required)", re.I)),
    (4, re.compile(r"(?:应当|应予)", re.I)),
    (3, re.compile(r"(?<!一般)(?<!原则上)应(?:当)?|should", re.I)),
    (2, re.compile(r"(?:一般应|原则上应|通常应)", re.I)),
    (1, re.compile(r"(?:可以|可予|可申请|may|can)", re.I)),
    (0, re.compile(r"(?:建议|鼓励|宜|recommended|encouraged)", re.I)),
)


def _normative_strength_preserved(original: str, proposal: str) -> bool:
    original_strengths = [
        rank for rank, pattern in _NORMATIVE_STRENGTH_PATTERNS if pattern.search(original)
    ]
    proposal_strengths = [
        rank for rank, pattern in _NORMATIVE_STRENGTH_PATTERNS if pattern.search(proposal)
    ]
    return not original_strengths or bool(
        proposal_strengths and max(proposal_strengths) >= max(original_strengths)
    )


def _structure_preserved(original: str, proposal: str) -> bool:
    original_heading = _heading_line(original)
    if original_heading and original_heading not in proposal:
        return False
    if "<table" in original.casefold():
        return _html_structure_signature(original) == _html_structure_signature(proposal)
    return True


def _verify_execution(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    execution: SemanticRevisionExecution,
) -> SemanticRevisionVerification:
    """Derive the canonical Verification without trusting model self-reports."""

    contract = decision.semantic_contract
    if contract is None:
        return SemanticRevisionVerification(
            final_status=SemanticVerificationStatus.HARD_ERROR,
            failure_reasons=["SEMANTIC_CONTRACT_REQUIRED"],
        )
    plan = contract.plan
    original = paragraph.original_content
    final_text = execution.actual_final_text
    action_by_id = {action.action_id: action for action in plan.ordered_actions}
    diff_action_ids = {
        str(action_id)
        for row in execution.actual_diff_atoms
        for action_id in row.get("action_ids") or []
        if action_id
    }
    unplanned_diff_atoms = [
        dict(row)
        for row in execution.actual_diff_atoms
        if not row.get("action_ids")
        or set(str(value) for value in row.get("action_ids") or []) - set(action_by_id)
    ]

    action_results: dict[str, bool] = {}
    failures: list[str] = []
    for action in plan.ordered_actions:
        predicates = plan.action_acceptance_predicates.get(action.action_id, [])
        passed = bool(predicates) and all(
            _predicate_satisfied(
                predicate,
                original=original,
                final_text=final_text,
                execution=execution,
                decision=decision,
                unplanned_diff_atoms=unplanned_diff_atoms,
            )
            for predicate in predicates
        )
        if action.document_patch_required and action.action_id not in diff_action_ids:
            passed = False
        action_results[action.action_id] = passed
        if not passed:
            failures.append(f"ACTION_PREDICATE_FAILED:{action.action_id}")

    required_results = [
        _predicate_satisfied(
            predicate,
            original=original,
            final_text=final_text,
            execution=execution,
            decision=decision,
            unplanned_diff_atoms=unplanned_diff_atoms,
        )
        for predicate in plan.required_effects
    ]
    all_required = bool(required_results) and all(required_results)
    if not all_required:
        failures.append("REQUIRED_EFFECT_MISSING")

    forbidden_absent = all(
        not value.strip()
        or value not in final_text
        or value in original
        for value in plan.forbidden_effects
    )
    if not forbidden_absent:
        failures.append("FORBIDDEN_EFFECT_PRESENT")
    preserved = all(atom in final_text for atom in plan.preserved_fact_atoms)
    if not preserved:
        failures.append("PRESERVED_FACT_ATOM_CHANGED")
    structure_preserved = _structure_preserved(original, final_text)
    if not structure_preserved:
        failures.append("STRUCTURE_NOT_PRESERVED")
    if unplanned_diff_atoms:
        failures.append("UNPLANNED_DIFF")

    actual_diff_exists = bool(
        original != final_text
        and any(
            _canonical_text(str(row.get("before_text") or ""))
            != _canonical_text(str(row.get("after_text") or ""))
            for row in execution.actual_diff_atoms
        )
    )
    if plan.materiality_requirement is SemanticMateriality.PRESERVATION_ONLY:
        materiality = not actual_diff_exists and all(action_results.values())
    else:
        materiality = actual_diff_exists and all(action_results.values())
    if not materiality:
        failures.append("MATERIALITY_NOT_SATISFIED")

    citation_keys = {
        (
            str(row.get("claim_id") or ""),
            str(row.get("source_id") or ""),
            str(row.get("span_id") or ""),
        )
        for row in execution.citation_materializations
    }
    obligations_by_action: dict[str, list[tuple[str, str, str]]] = {}
    for obligation in plan.citation_obligations:
        obligations_by_action.setdefault(obligation.action_id, []).append(
            (obligation.claim_id, obligation.source_id, obligation.span_id)
        )
    citation_grounded = all(
        any(candidate in citation_keys for candidate in candidates)
        for candidates in obligations_by_action.values()
    )
    if plan.citation_obligations and not citation_grounded:
        failures.append("CITATION_OBLIGATION_NOT_MATERIALIZED")

    diagnosis_results = {
        diagnosis_id: all(
            action_results.get(action.action_id, False)
            for index, action in enumerate(plan.ordered_actions)
            if action.origin_type is not RewriteActionOrigin.PROTECTION
            and (
                action.origin_task_id == diagnosis_id
                or (
                    not action.origin_task_id
                    and f"diagnosis-{plan.paragraph_id}-{index}" == diagnosis_id
                )
            )
        )
        for diagnosis_id in plan.diagnosis_ids
    }
    if diagnosis_results and not all(diagnosis_results.values()):
        failures.append("DIAGNOSIS_NOT_SATISFIED")
    failures = list(dict.fromkeys(failures))
    return SemanticRevisionVerification(
        verified_action_results=action_results,
        diagnosis_satisfied_by_id=diagnosis_results,
        all_required_effects_present=all_required,
        all_forbidden_effects_absent=forbidden_absent,
        all_preserved_atoms_preserved=preserved,
        materiality_satisfied=materiality,
        citation_grounded=citation_grounded,
        unplanned_diff_atoms=unplanned_diff_atoms,
        structure_preserved=structure_preserved,
        final_status=(
            SemanticVerificationStatus.ACCEPT
            if not failures
            else SemanticVerificationStatus.REPAIR_REWRITE
        ),
        failure_reasons=failures,
    )


def _materialize_execution(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    plan: RewritePlanEnvelope,
    written: RewriteWriteEnvelope,
    sources: list[Source],
) -> tuple[
    SemanticRevisionExecution,
    SemanticRevisionVerification,
    list[str],
    list[str],
    list[str],
    list[str],
    list[dict[str, str]],
    list[dict[str, str]],
    list[dict[str, str]],
]:
    assert decision.semantic_contract is not None
    diff_atoms = _actual_diff_atoms(
        paragraph.original_content,
        written.proposed_text,
        plan=plan,
    )
    action_ids = list(
        dict.fromkeys(
            action_id
            for row in diff_atoms
            for action_id in row.get("action_ids", [])
        )
    )
    claim_ids = list(
        dict.fromkeys(
            claim_id
            for row in diff_atoms
            for claim_id in row.get("claim_ids", [])
        )
    )
    source_by_id = {source.source_id: source for source in sources}
    claim_by_id = {claim.claim_id: claim for claim in decision.evidence_claims}
    source_ids = list(
        dict.fromkeys(
            [
                *written.applied_source_ids,
                *(claim_by_id[claim_id].source_id for claim_id in claim_ids if claim_id in claim_by_id),
            ]
        )
    )
    source_ids = [source_id for source_id in source_ids if source_id in source_by_id]
    structured_result_ids = list(
        dict.fromkeys(written.applied_structured_result_ids)
    )
    action_materializations = []
    for action_id in action_ids:
        owned = [row for row in diff_atoms if action_id in row.get("action_ids", [])]
        action_materializations.append(
            {
                "action_id": action_id,
                "materialization_kind": "APPLIED",
                "before_text": "".join(str(row["before_text"]) for row in owned),
                "after_text": "".join(str(row["after_text"]) for row in owned),
            }
        )
    claim_materializations = []
    for claim_id in claim_ids:
        owned = [row for row in diff_atoms if claim_id in row.get("claim_ids", [])]
        claim_materializations.append(
            {
                "claim_id": claim_id,
                "source_id": claim_by_id[claim_id].source_id if claim_id in claim_by_id else "",
                "materialized_text": "".join(
                    str(row["after_text"]) for row in owned if row["after_text"]
                ),
            }
        )
    span_by_action = {
        action_id: span.span_id
        for span in decision.semantic_contract.plan.exact_target_spans
        for action_id in span.action_ids
    }
    citation_materializations = []
    for claim_id in claim_ids:
        claim = claim_by_id.get(claim_id)
        if claim is None or not claim.source_id:
            continue
        owned_actions = [
            action_id
            for row in diff_atoms
            if claim_id in row.get("claim_ids", [])
            for action_id in row.get("action_ids", [])
        ]
        citation_materializations.append(
            {
                "claim_id": claim_id,
                "source_id": claim.source_id,
                "source_url": claim.source_url,
                "span_id": next(
                    (
                        span_by_action[action_id]
                        for action_id in owned_actions
                        if action_id in span_by_action
                    ),
                    "",
                ),
            }
        )
    execution = SemanticRevisionExecution(
        actual_final_text=written.proposed_text,
        actual_diff_atoms=diff_atoms,
        action_materializations=action_materializations,
        claim_materializations=claim_materializations,
        citation_materializations=citation_materializations,
    )
    verification = _verify_execution(paragraph, decision, execution)
    return (
        execution,
        verification,
        action_ids,
        claim_ids,
        source_ids,
        structured_result_ids,
        action_materializations,
        claim_materializations,
        citation_materializations,
    )


def _success_metadata(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    plan: RewritePlanEnvelope,
    written: RewriteWriteEnvelope,
    sources: list[Source],
    hypothesis_ids: list[str],
    *,
    materialization: tuple[
        SemanticRevisionExecution,
        SemanticRevisionVerification,
        list[str],
        list[str],
        list[str],
        list[str],
        list[dict[str, str]],
        list[dict[str, str]],
        list[dict[str, str]],
    ] | None = None,
) -> RewriteMetadata:
    assert decision.semantic_contract is not None
    (
        execution,
        verification,
        action_ids,
        claim_ids,
        source_ids,
        structured_result_ids,
        action_materializations,
        claim_materializations,
        citation_materializations,
    ) = materialization or _materialize_execution(
        paragraph, decision, plan, written, sources
    )
    if verification.final_status not in {
        SemanticVerificationStatus.ACCEPT,
        SemanticVerificationStatus.ACCEPT_WITH_WARNING,
    }:
        raise ValueError("success metadata requires accepted semantic verification")
    source_by_id = {source.source_id: source for source in sources}
    diff_atoms = execution.actual_diff_atoms
    source_urls = [
        source_by_id[source_id].locator or ""
        for source_id in source_ids
        if source_id in source_by_id and source_by_id[source_id].locator
    ]
    contract = decision.semantic_contract.model_copy(
        update={"execution": execution, "verification": verification}
    )
    public_type = (
        "DOCUMENT_INTERNAL"
        if decision.rewrite_type is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
        else "EVIDENCE_BACKED"
        if source_ids or decision.structured_result_ids
        else "JUDGMENT_DRIVEN"
    )
    reason = _diff_reason(diff_atoms)
    basis = ""
    if source_ids:
        titles = [source_by_id[source_id].title or source_id for source_id in source_ids]
        basis = f"修订采用了检索证据所支持的专业信息，来源包括：{'、'.join(titles)}。"
    elif structured_result_ids:
        basis = "修订采用了与当前段落主体精确匹配的结构化查询结果。"
    else:
        basis = "修订依据原文内部可验证的问题及 Judgment Action（裁决动作）完成。"
    return RewriteMetadata(
        paragraph_id=paragraph.paragraph_id,
        rewrite_type=public_type,
        diagnosis_title=decision.diagnosis_title,
        diagnosis_content=decision.diagnosis_content,
        revision_reason_plan=reason,
        revision_basis=basis,
        applied_change_summary=reason,
        applied_action_ids=action_ids,
        action_materializations=action_materializations,
        claim_materializations=claim_materializations,
        validation_route=ValidationRoute.ACCEPT,
        initial_validation_route=ValidationRoute.ACCEPT,
        repair_origin_task_ids=list(decision.external_task_ids),
        hypothesis_ids=hypothesis_ids,
        diagnosis_ids=hypothesis_ids,
        source_ids=source_ids,
        source_urls=source_urls,
        structured_result_ids=structured_result_ids,
        decision_reason="PLAN_WRITE_VERIFIED",
        rewrite_mode=_mode(decision.rewrite_type),
        quality_status="PASSED",
        quality_grade=(
            "SUBSTANTIVE_EVIDENCE_REVISION"
            if source_ids or structured_result_ids
            else "SUBSTANTIVE_INTERNAL_CORRECTION"
        ),
        fallback_used=False,
        claim_type=ClaimType.DESCRIPTIVE_CONTENT,
        rewrite_policy=_policy(decision.rewrite_type),
        rewrite_execution_kind=(
            RewriteExecutionKind.EVIDENCE_REWRITE
            if source_ids or structured_result_ids
            else RewriteExecutionKind.INTERNAL_VERIFIED_REWRITE
        ),
        search_rewrite_type=(decision.rewrite_type.value if decision.rewrite_type else ""),
        direct_decision_source="SEMANTIC_REVISION_CONTRACT",
        semantic_contract=contract,
        verified_reason=reason,
        verified_basis=basis,
        actual_diff_atoms=diff_atoms,
        citation_materializations=citation_materializations,
    )


def rewrite_paragraphs_plan_write(
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
    argument_tree: list[Argument],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient,
) -> PlanWriteOutcome:
    del query_time_range  # Planning uses the concrete Session/Program context.
    try:
        configured_workers = int(
            os.environ.get("HYPOARGUS_REWRITE_CONCURRENCY", "2")
        )
    except ValueError:
        configured_workers = 2
    max_workers = max(1, min(4, configured_workers))
    work = [
        paragraph
        for paragraph in paragraph_list
        if (decision := decisions.get(paragraph.paragraph_id)) is not None
        and decision.rewrite_required
        and decision.rewrite_type is not None
    ]
    diagnostics: dict[str, object] = {
        "rewrite_pipeline": "PLAN_WRITE",
        "rewrite_max_concurrency": max_workers,
        "planned_revision_count": len(work),
        "judgment_action_count": sum(
            1
            for paragraph in work
            for action in decisions[paragraph.paragraph_id].actions
            if action.document_patch_required
        ),
        "planned_action_count": 0,
        "materialized_action_count": 0,
        "action_to_plan_drop_count": 0,
        "plan_to_diff_drop_count": 0,
        "rewrite_call_count": len(work),
        "rewrite_plan_call_count": 0,
        "rewrite_write_call_count": 0,
        "rewrite_review_call_count": 0,
        "rewrite_review_change_count": 0,
        "rewrite_review_failure_count": 0,
        "rewrite_llm_call_count": 0,
        "rewrite_repair_call_count": 0,
        "rewrite_repair_success_count": 0,
        "accepted_revision_count": 0,
        "failed_revision_count": 0,
        "substantive_rewrite_count": 0,
        "substantive_evidence_revision_count": 0,
        "substantive_internal_revision_count": 0,
        "rewrite_validation_rejection_count": 0,
        "rewrite_result_drop_count": 0,
        "final_revision_success_count": 0,
        "final_hard_error_count": 0,
        "plan_empty_count": 0,
        "plan_gate_failure_count": 0,
        "write_gate_failure_count": 0,
        "web_citation_grounded_rewrite_count": 0,
        "validation_route_samples": [],
    }
    outcome = PlanWriteOutcome(diagnostics=diagnostics)

    def execute(paragraph: ParagraphRecord) -> dict[str, object]:
        decision = decisions[paragraph.paragraph_id]
        hypotheses = _hypothesis_ids(decision, paragraph.paragraph_id, argument_tree)
        sources = _sources(decision, ai_search_bundles)
        if decision.semantic_contract is None:
            return {
                "paragraph": paragraph,
                "decision": decision,
                "hypotheses": hypotheses,
                "sources": sources,
                "plan_called": 0,
                "write_called": 0,
                "review_called": 0,
                "reasons": ["SEMANTIC_CONTRACT_REQUIRED"],
            }
        deterministic = _deterministic_internal_contract_rewrite(
            paragraph, decision
        ) or _deterministic_term_normalization(paragraph, decision)
        if deterministic is not None:
            plan, written = deterministic
            return {
                "paragraph": paragraph,
                "decision": decision,
                "hypotheses": hypotheses,
                "sources": sources,
                "plan_called": 0,
                "write_called": 0,
                "review_called": 0,
                "plan": plan,
                "written": written,
                "reasons": _validate_write(
                    paragraph,
                    decision,
                    plan,
                    written,
                    sources,
                    session_context,
                ),
            }
        try:
            plan = llm.plan_rewrite(
                paragraph=paragraph,
                decision=decision,
                sources=sources,
                session_context=session_context,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "paragraph": paragraph,
                "decision": decision,
                "hypotheses": hypotheses,
                "sources": sources,
                "plan_called": 1,
                "write_called": 0,
                "review_called": 0,
                "reasons": [f"PLAN_CALL_FAILED:{type(exc).__name__}:{exc}"],
            }
        if plan is None:
            reasons = ["PLAN_EMPTY"]
        else:
            plan = _bind_plan_sources_to_claims(plan, decision)
            reasons = _validate_plan(
                paragraph,
                decision,
                plan,
                sources,
                session_context,
            )
        if reasons:
            return {
                "paragraph": paragraph,
                "decision": decision,
                "hypotheses": hypotheses,
                "sources": sources,
                "plan_called": 1,
                "write_called": 0,
                "plan": plan,
                "reasons": reasons,
            }
        assert plan is not None
        try:
            written = llm.write_rewrite(
                paragraph=paragraph,
                decision=decision,
                rewrite_plan=plan,
                sources=sources,
                session_context=session_context,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "paragraph": paragraph,
                "decision": decision,
                "hypotheses": hypotheses,
                "sources": sources,
                "plan_called": 1,
                "write_called": 1,
                "review_called": 0,
                "plan": plan,
                "reasons": [f"WRITE_CALL_FAILED:{type(exc).__name__}:{exc}"],
            }
        review_called = 0
        review_changed = False
        review_enabled = _rewrite_review_enabled()
        review_method = getattr(llm, "review_rewrite", None)
        if written is not None and review_enabled and callable(review_method):
            try:
                reviewed = review_method(
                    paragraph=paragraph,
                    decision=decision,
                    rewrite_plan=plan,
                    draft=written,
                    sources=sources,
                    session_context=session_context,
                )
                review_called = 1
                if reviewed is None:
                    return {
                        "paragraph": paragraph,
                        "decision": decision,
                        "hypotheses": hypotheses,
                        "sources": sources,
                        "plan_called": 1,
                        "write_called": 1,
                        "review_called": 1,
                        "plan": plan,
                        "written": written,
                        "reasons": ["REVIEW_EMPTY"],
                    }
                review_changed = reviewed.proposed_text.strip() != written.proposed_text.strip()
                written = reviewed
            except Exception as exc:  # noqa: BLE001
                return {
                    "paragraph": paragraph,
                    "decision": decision,
                    "hypotheses": hypotheses,
                    "sources": sources,
                    "plan_called": 1,
                    "write_called": 1,
                    "review_called": 1,
                    "plan": plan,
                    "written": written,
                    "reasons": [f"REVIEW_CALL_FAILED:{type(exc).__name__}:{exc}"],
                }
        if written is not None and "<table" in paragraph.original_content.casefold():
            written = written.model_copy(
                update={
                    "proposed_text": _table_text_only_rewrite(
                        paragraph.original_content,
                        written.proposed_text,
                    )
                }
            )
        reasons = (
            ["WRITE_EMPTY"]
            if written is None
            else _validate_write(
                paragraph,
                decision,
                plan,
                written,
                sources,
                session_context,
            )
        )
        return {
            "paragraph": paragraph,
            "decision": decision,
            "hypotheses": hypotheses,
            "sources": sources,
            "plan_called": 1,
            "write_called": 1,
            "review_called": review_called,
            "review_changed": review_changed,
            "plan": plan,
            "written": written,
            "reasons": reasons,
        }

    if len(work) <= 1 or max_workers == 1:
        results = [execute(paragraph) for paragraph in work]
    else:
        with ThreadPoolExecutor(
            max_workers=min(max_workers, len(work)),
            thread_name_prefix="plan-write-rewrite",
        ) as executor:
            results = [
                future.result()
                for future in [
                    executor.submit(copy_context().run, execute, paragraph)
                    for paragraph in work
                ]
            ]

    for result in results:
        paragraph = result["paragraph"]
        decision = result["decision"]
        hypotheses = result["hypotheses"]
        sources = result["sources"]
        assert isinstance(paragraph, ParagraphRecord)
        assert isinstance(decision, ParagraphJudgmentDecision)
        assert isinstance(hypotheses, list)
        assert isinstance(sources, list)
        paragraph_id = paragraph.paragraph_id
        plan_called = int(result.get("plan_called", 0))
        write_called = int(result.get("write_called", 0))
        review_called = int(result.get("review_called", 0))
        diagnostics["rewrite_plan_call_count"] = int(diagnostics["rewrite_plan_call_count"]) + plan_called
        diagnostics["rewrite_write_call_count"] = int(diagnostics["rewrite_write_call_count"]) + write_called
        diagnostics["rewrite_llm_call_count"] = int(diagnostics["rewrite_llm_call_count"]) + plan_called + write_called
        diagnostics["rewrite_review_call_count"] = int(diagnostics["rewrite_review_call_count"]) + review_called
        diagnostics["rewrite_llm_call_count"] = int(diagnostics["rewrite_llm_call_count"]) + review_called
        diagnostics["rewrite_review_change_count"] = int(diagnostics["rewrite_review_change_count"]) + int(bool(result.get("review_changed")))
        reasons = list(result.get("reasons") or [])
        plan_value = result.get("plan")
        if isinstance(plan_value, RewritePlanEnvelope):
            diagnostics["planned_action_count"] = int(
                diagnostics["planned_action_count"]
            ) + len({entry.action_id for entry in plan_value.entries})
        if reasons:
            if any(reason.startswith("REVIEW_") for reason in reasons):
                diagnostics["rewrite_review_failure_count"] = int(
                    diagnostics["rewrite_review_failure_count"]
                ) + 1
            written = result.get("written")
            if isinstance(written, RewriteWriteEnvelope):
                samples = list(diagnostics.get("write_gate_samples") or [])
                samples.append(
                    {
                        "paragraph_id": paragraph_id,
                        "reasons": list(reasons),
                        "proposed_text": written.proposed_text[:2400],
                        "change_summary": written.change_summary[:600],
                    }
                )
                diagnostics["write_gate_samples"] = samples[:10]
            diagnostics["failed_revision_count"] = int(diagnostics["failed_revision_count"]) + 1
            diagnostics["rewrite_validation_rejection_count"] = int(diagnostics["rewrite_validation_rejection_count"]) + 1
            diagnostics["final_hard_error_count"] = int(diagnostics["final_hard_error_count"]) + 1
            if "PLAN_EMPTY" in reasons:
                diagnostics["plan_empty_count"] = int(diagnostics["plan_empty_count"]) + 1
            if not write_called:
                diagnostics["plan_gate_failure_count"] = int(diagnostics["plan_gate_failure_count"]) + 1
            else:
                diagnostics["write_gate_failure_count"] = int(diagnostics["write_gate_failure_count"]) + 1
            outcome.rewrite_metadata[paragraph_id] = _failed_metadata(
                paragraph, decision, reasons, hypotheses
            )
            outcome.rewrite_route[paragraph_id] = ValidationRoute.HARD_ERROR.value
            outcome.validation_route[paragraph_id] = ValidationRoute.HARD_ERROR.value
            outcome.repair_reason_codes[paragraph_id] = reasons
            outcome.repair_action_ids[paragraph_id] = [
                action.action_id for action in decision.actions if action.document_patch_required
            ]
            outcome.repair_origin_task_ids[paragraph_id] = list(decision.external_task_ids)
            outcome.errors.append(f"[plan_write] {paragraph_id}: {','.join(reasons)}")
            continue
        plan = result["plan"]
        written = result["written"]
        assert isinstance(plan, RewritePlanEnvelope)
        assert isinstance(written, RewriteWriteEnvelope)
        metadata = _success_metadata(
            paragraph, decision, plan, written, sources, hypotheses
        )
        outcome.proposed_rewrites[paragraph_id] = written.proposed_text.strip()
        outcome.rewrite_metadata[paragraph_id] = metadata
        outcome.rewrite_route[paragraph_id] = ValidationRoute.ACCEPT.value
        outcome.validation_route[paragraph_id] = ValidationRoute.ACCEPT.value
        outcome.repair_reason_codes[paragraph_id] = []
        outcome.repair_action_ids[paragraph_id] = []
        outcome.repair_origin_task_ids[paragraph_id] = list(decision.external_task_ids)
        diagnostics["accepted_revision_count"] = int(diagnostics["accepted_revision_count"]) + 1
        diagnostics["final_revision_success_count"] = int(diagnostics["final_revision_success_count"]) + 1
        diagnostics["substantive_rewrite_count"] = int(diagnostics["substantive_rewrite_count"]) + 1
        if metadata.source_ids or metadata.structured_result_ids:
            diagnostics["substantive_evidence_revision_count"] = int(diagnostics["substantive_evidence_revision_count"]) + 1
        if metadata.source_ids:
            diagnostics["web_citation_grounded_rewrite_count"] = int(diagnostics["web_citation_grounded_rewrite_count"]) + 1
        if not (metadata.source_ids or metadata.structured_result_ids):
            diagnostics["substantive_internal_revision_count"] = int(diagnostics["substantive_internal_revision_count"]) + 1

        diagnostics["materialized_action_count"] = int(
            diagnostics["materialized_action_count"]
        ) + len(
            {
                str(row.get("action_id") or "")
                for row in metadata.action_materializations
                if row.get("action_id")
            }
        )

    judgment_action_count = int(diagnostics["judgment_action_count"])
    planned_action_count = int(diagnostics["planned_action_count"])
    materialized_action_count = int(diagnostics["materialized_action_count"])
    diagnostics["action_to_plan_drop_count"] = max(
        0, judgment_action_count - planned_action_count
    )
    diagnostics["plan_to_diff_drop_count"] = max(
        0, planned_action_count - materialized_action_count
    )
    diagnostics["action_to_plan_rate"] = (
        round(planned_action_count / judgment_action_count, 4)
        if judgment_action_count
        else 1.0
    )
    diagnostics["plan_to_diff_rate"] = (
        round(materialized_action_count / planned_action_count, 4)
        if planned_action_count
        else 1.0
    )

    return outcome


__all__ = ["PlanWriteOutcome", "rewrite_paragraphs_plan_write"]
