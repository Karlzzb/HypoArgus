"""Evaluate one completed pipeline state against launch-quality invariants.

This is an offline acceptance/reporting tool, not another production validator.
It never changes a Judgment or Rewrite result and it never calls a provider.
The evaluator makes the end-to-end conservation rules observable before a
real five-document run is accepted.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_DISCOURSE_MARKERS_RE = re.compile(
    r"(?:具体而言|也就是说|换言之|此外|与此同时|同时|因此|因而|从而|"
    r"进一步(?:地)?|并且|而且|需要指出的是|值得注意的是|在此基础上)"
)
_VALID_COVERAGE_STATES = {"INTERNAL", "EXTERNAL", "MIXED", "PASS"}
_ACCEPTED_SEMANTIC_STATUSES = {"ACCEPT", "ACCEPT_WITH_WARNING"}
_ACCEPTED_REWRITE_QUALITY_STATUSES = {"PASSED", "PASSED_REPAIRED"}
_TERMINAL_RETRIEVAL_STATUSES = {
    "SOURCE_CANDIDATES",
    "ANSWER_ONLY",
    "STRUCTURED_RESULT",
    "NO_CANDIDATE",
}


@dataclass(frozen=True)
class AcceptanceViolation:
    code: str
    detail: str
    paragraph_id: str = ""
    item_id: str = ""


@dataclass
class AcceptanceReport:
    passed: bool = False
    metrics: dict[str, int | float | bool] = field(default_factory=dict)
    violations: list[AcceptanceViolation] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "metrics": dict(self.metrics),
            "violations": [asdict(row) for row in self.violations],
        }


def _plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _mapping(value: Any) -> dict[str, Any]:
    value = _plain(value)
    return dict(value) if isinstance(value, Mapping) else {}


def _decode_json_layers(value: Any) -> Any:
    for _ in range(5):
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped or stripped[0] not in "[{\"":
            return value
        try:
            value = json.loads(stripped)
        except (TypeError, ValueError, json.JSONDecodeError):
            return value
    return value


def extract_pipeline_state(payload: Any) -> dict[str, Any]:
    """Accept a direct state or a common exported trace wrapper."""

    value = _decode_json_layers(_plain(payload))
    if isinstance(value, Mapping) and "paragraph_list" in value:
        return dict(value)
    if isinstance(value, Mapping) and "trace" in value:
        return extract_pipeline_state(value["trace"])
    if isinstance(value, Mapping) and "output" in value:
        candidate = _decode_json_layers(value["output"])
        if isinstance(candidate, Mapping) and "paragraph_list" in candidate:
            return dict(candidate)
    if isinstance(value, Mapping):
        traces = value.get("traces")
        if isinstance(traces, Sequence) and not isinstance(traces, (str, bytes)):
            candidates: list[dict[str, Any]] = []
            for trace in traces:
                try:
                    candidates.append(extract_pipeline_state(trace))
                except ValueError:
                    continue
            if candidates:
                return max(
                    candidates,
                    key=lambda row: len(row.get("paragraph_list") or []),
                )
    raise ValueError("input does not contain a completed pipeline graph state")


def _rows_by_owner(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Mapping):
        return []
    return [
        dict(row)
        for rows in value.values()
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes))
        for row in rows
        if isinstance(row, Mapping)
    ]


def _canonical(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value or "").casefold()
    return re.sub(r"[\W_]+", "", normalized)


def _insubstantial_diff(original: str, proposed: str) -> bool:
    if _canonical(original) == _canonical(proposed):
        return True
    return _canonical(_DISCOURSE_MARKERS_RE.sub("", original)) == _canonical(
        _DISCOURSE_MARKERS_RE.sub("", proposed)
    )


def _task_id(row: Mapping[str, Any]) -> str:
    return str(row.get("hypothesis_id") or row.get("task_id") or row.get("item_id") or "")


def _structured_task_ids(rows: Sequence[Any]) -> set[str]:
    task_ids: set[str] = set()
    for value in rows:
        if not isinstance(value, Mapping):
            continue
        for key in ("task_ids", "target_task_ids", "origin_task_ids"):
            raw = value.get(key) or []
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                task_ids.update(str(item) for item in raw if str(item))
        if value.get("task_id"):
            task_ids.add(str(value["task_id"]))
    return task_ids


def _candidate_ledger(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    diagnostics = state.get("retrieval_diagnostics") or {}
    sources = (state, diagnostics if isinstance(diagnostics, Mapping) else {})
    for owner in sources:
        for key in (
            "candidate_url_ledger",
            "candidate_source_ledger",
            "retrieval_candidate_ledger",
        ):
            rows = owner.get(key) if isinstance(owner, Mapping) else None
            if isinstance(rows, list):
                return [dict(row) for row in rows if isinstance(row, Mapping)]
    return []


def _diagnostic_rows(
    state: Mapping[str, Any],
    diagnostics: Mapping[str, Any],
    *keys: str,
) -> list[dict[str, Any]]:
    for owner in (state, diagnostics):
        for key in keys:
            rows = owner.get(key)
            if isinstance(rows, list):
                return [dict(row) for row in rows if isinstance(row, Mapping)]
    return []


def _action_id(value: Any) -> str:
    if isinstance(value, Mapping):
        return str(value.get("action_id") or value.get("id") or "")
    return str(value or "")


def _plan_action_ids(contract: Any) -> set[str]:
    """Read both production SemanticRevisionContract and persisted JSON forms."""

    if not isinstance(contract, Mapping):
        return set()
    plan = contract.get("plan")
    if not isinstance(plan, Mapping):
        return set()
    ordered = plan.get("ordered_actions") or []
    if not isinstance(ordered, Sequence) or isinstance(ordered, (str, bytes)):
        return set()
    return {_action_id(row) for row in ordered if _action_id(row)}


def _executable_action_ids(actions: Any) -> set[str]:
    """Mirror the production executable-Action boundary without a type quota.

    An Action is executable when Judgment marks it as a document patch and it
    is not a protection-only Action.  Using this contract instead of a fixed
    action-type allow-list keeps newly added substantive Actions from silently
    escaping Action -> Plan -> Diff conservation.
    """

    if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes)):
        return set()
    action_ids: set[str] = set()
    for value in actions:
        if not isinstance(value, Mapping):
            continue
        if not bool(value.get("document_patch_required", False)):
            continue
        if str(value.get("origin_type") or "") == "PROTECTION":
            continue
        action_id = _action_id(value)
        if action_id:
            action_ids.add(action_id)
    return action_ids


def _diff_action_ids(metadata: Mapping[str, Any]) -> set[str]:
    rows = metadata.get("actual_diff_atoms") or []
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return set()
    return {
        str(action_id)
        for row in rows
        if isinstance(row, Mapping)
        for action_id in row.get("action_ids") or []
        if str(action_id)
    }


def evaluate_pipeline_state(state: Mapping[str, Any]) -> AcceptanceReport:
    state = _plain(state)
    violations: list[AcceptanceViolation] = []

    def add(
        code: str,
        detail: str,
        *,
        paragraph_id: str = "",
        item_id: str = "",
    ) -> None:
        violations.append(
            AcceptanceViolation(
                code=code,
                detail=detail,
                paragraph_id=paragraph_id,
                item_id=item_id,
            )
        )

    paragraphs = [
        dict(row)
        for row in state.get("paragraph_list") or []
        if isinstance(row, Mapping)
    ]
    paragraph_by_id = {
        str(row.get("paragraph_id") or ""): row
        for row in paragraphs
        if row.get("paragraph_id")
    }
    hypothesis_diagnostics = _mapping(
        state.get("hypothesis_generation_diagnostics")
    )
    retrieval_diagnostics = _mapping(state.get("retrieval_diagnostics"))
    diagnostics = dict(hypothesis_diagnostics)
    diagnostics.update(retrieval_diagnostics)
    diagnostics.update(_mapping(state.get("rewrite_diagnostics")))

    # Coverage Ledger: one terminal state and a reason for every declared unit.
    raw_ledger = state.get("hypothesis_coverage_ledger")
    if not isinstance(raw_ledger, list):
        raw_ledger = (
            hypothesis_diagnostics.get("coverage_ledger")
            or diagnostics.get("hypothesis_coverage_ledger")
            or diagnostics.get("coverage_ledger")
            or []
        )
    ledger = [dict(row) for row in raw_ledger if isinstance(row, Mapping)]
    unit_counts = Counter(str(row.get("content_unit_id") or "") for row in ledger)
    duplicate_units = sorted(
        unit_id for unit_id, count in unit_counts.items() if unit_id and count != 1
    )
    if duplicate_units:
        add("COVERAGE_UNIT_NOT_EXCLUSIVE", f"duplicate content units: {duplicate_units}")
    for row in ledger:
        unit_id = str(row.get("content_unit_id") or "")
        if not unit_id:
            add("COVERAGE_UNIT_ID_MISSING", "coverage row has no content_unit_id")
        if str(row.get("status") or "") not in _VALID_COVERAGE_STATES:
            add(
                "COVERAGE_TERMINAL_STATE_INVALID",
                f"invalid status={row.get('status')!r}",
                paragraph_id=str(row.get("paragraph_id") or ""),
                item_id=unit_id,
            )
        if not str(row.get("reason") or "").strip():
            add(
                "COVERAGE_REASON_MISSING",
                "coverage terminal state has no reason",
                paragraph_id=str(row.get("paragraph_id") or ""),
                item_id=unit_id,
            )
    ledger_paragraph_ids = {str(row.get("paragraph_id") or "") for row in ledger}
    missing_paragraph_coverage = sorted(set(paragraph_by_id) - ledger_paragraph_ids)
    if missing_paragraph_coverage:
        add(
            "PARAGRAPH_COVERAGE_MISSING",
            f"paragraphs missing from coverage ledger: {missing_paragraph_coverage}",
        )
    raw_target_count = diagnostics.get("coverage_ledger_target_count")
    if raw_target_count is None:
        raw_target_count = diagnostics.get("hypothesis_coverage_ledger_target_count")
    target_count = int(raw_target_count if raw_target_count is not None else len(ledger))
    if diagnostics.get("coverage_ledger_complete") is False:
        add(
            "CONTENT_UNIT_COVERAGE_INCOMPLETE",
            "Hypothesis reported coverage_ledger_complete=false",
        )
    if len(ledger) != target_count:
        add(
            "CONTENT_UNIT_COVERAGE_INCOMPLETE",
            f"covered={len(ledger)}, target={target_count}",
        )

    external_tasks = _rows_by_owner(state.get("external_search_tasks") or {})
    external_task_ids = {_task_id(row) for row in external_tasks if _task_id(row)}
    bundles = state.get("ai_search_bundles") or {}
    bundle_rows = list(bundles.values()) if isinstance(bundles, Mapping) else []
    dispatched_ids = {
        _task_id(row)
        for row in bundle_rows
        if isinstance(row, Mapping) and _task_id(row)
    }
    structured_rows = state.get("structured_snapshots") or diagnostics.get(
        "structured_snapshots"
    ) or []
    if isinstance(structured_rows, list):
        dispatched_ids.update(_structured_task_ids(structured_rows))
    # A retrieval attempt can legitimately return no source. Candidate/dispatch
    # ledger rows therefore also prove dispatch without pretending success.
    candidate_rows = _candidate_ledger(state)
    ledger_urls_by_task: dict[str, set[str]] = {}
    for row in candidate_rows:
        candidate_task = str(
            row.get("task_id") or row.get("origin_task_id") or row.get("item_id") or ""
        )
        if candidate_task:
            dispatched_ids.add(candidate_task)
            candidate_url = str(row.get("url") or "").strip()
            if candidate_url:
                ledger_urls_by_task.setdefault(candidate_task, set()).add(candidate_url)
    for bundle in bundle_rows:
        if not isinstance(bundle, Mapping):
            continue
        task_id = _task_id(bundle)
        if not task_id:
            continue
        provider_urls = {
            str(value).strip()
            for value in list(bundle.get("source_urls") or [])
            if str(value).strip()
        }
        provider_urls.update(
            str(source.get("url") or "").strip()
            for source in list(bundle.get("sources") or [])
            if isinstance(source, Mapping) and str(source.get("url") or "").strip()
        )
        metadata = bundle.get("metadata") or {}
        if isinstance(metadata, Mapping):
            provider_urls.update(
                str(source.get("url") or "").strip()
                for source in list(metadata.get("provider_candidate_rows") or [])
                if isinstance(source, Mapping)
                and str(source.get("url") or "").strip()
            )
        missing_provider_urls = sorted(
            provider_urls - ledger_urls_by_task.get(task_id, set())
        )
        if missing_provider_urls:
            add(
                "PROVIDER_CANDIDATE_URL_UNTRACKED",
                "provider-returned URLs are missing from Candidate Ledger: "
                f"{missing_provider_urls}",
                paragraph_id=str(bundle.get("paragraph_id") or ""),
                item_id=task_id,
            )
    query_handoff_rows = _diagnostic_rows(
        state,
        retrieval_diagnostics,
        "query_handoff_ledger",
        "external_task_dispatch_ledger",
    )
    retrieval_outcome_rows = _diagnostic_rows(
        state,
        retrieval_diagnostics,
        "external_task_retrieval_outcomes",
        "external_retrieval_outcomes",
    )
    for row in [*query_handoff_rows, *retrieval_outcome_rows]:
        task_id = _task_id(row)
        if task_id:
            dispatched_ids.add(task_id)
    handoff_owners = Counter(_task_id(row) for row in query_handoff_rows if _task_id(row))
    duplicated_handoffs = sorted(
        task_id for task_id, count in handoff_owners.items() if count != 1
    )
    if duplicated_handoffs:
        add(
            "QUERY_HANDOFF_NOT_EXCLUSIVE",
            f"external tasks have duplicate Query Handoff rows: {duplicated_handoffs}",
        )
    unknown_handoffs = sorted(set(handoff_owners) - external_task_ids)
    if unknown_handoffs:
        add(
            "QUERY_HANDOFF_UNKNOWN_TASK",
            f"Query Handoff rows reference unknown tasks: {unknown_handoffs}",
        )
    missing_handoffs = sorted(external_task_ids - set(handoff_owners))
    if missing_handoffs:
        add(
            "QUERY_HANDOFF_MISSING",
            f"external tasks without Query Handoff rows: {missing_handoffs}",
        )
    for row in query_handoff_rows:
        if not str(
            row.get("query")
            or row.get("final_query")
            or row.get("hypothesis_query")
            or ""
        ).strip():
            add(
                "QUERY_HANDOFF_QUERY_MISSING",
                "Query Handoff row has no executable query",
                paragraph_id=str(row.get("paragraph_id") or ""),
                item_id=_task_id(row),
            )
        if row.get("query_preserved") is False:
            add(
                "QUERY_HANDOFF_NOT_PRESERVED",
                "Provider query neither matches the canonical Hypothesis query nor carries a valid provider-limit derivation",
                paragraph_id=str(row.get("paragraph_id") or ""),
                item_id=_task_id(row),
            )
        if row.get("provider_query_truncation_applied") and not list(
            row.get("provider_query_truncations") or []
        ):
            add(
                "QUERY_PROVIDER_TRUNCATION_UNAUDITED",
                "Provider query truncation has no validated original/limit/reason record",
                paragraph_id=str(row.get("paragraph_id") or ""),
                item_id=_task_id(row),
            )
    missing_dispatch = sorted(external_task_ids - set(handoff_owners))
    if missing_dispatch:
        add(
            "EXTERNAL_TASK_NOT_DISPATCHED",
            f"external tasks without Search/Structured dispatch: {missing_dispatch}",
        )
    retrieval_outcome_ids = {
        _task_id(row) for row in retrieval_outcome_rows if _task_id(row)
    }
    retrieval_outcome_owners = Counter(
        _task_id(row) for row in retrieval_outcome_rows if _task_id(row)
    )
    duplicated_retrieval_outcomes = sorted(
        task_id
        for task_id, count in retrieval_outcome_owners.items()
        if count != 1
    )
    if duplicated_retrieval_outcomes:
        add(
            "EXTERNAL_RETRIEVAL_OUTCOME_NOT_EXCLUSIVE",
            "external tasks have duplicate terminal Retrieval outcomes: "
            f"{duplicated_retrieval_outcomes}",
        )
    unknown_retrieval_outcomes = sorted(retrieval_outcome_ids - external_task_ids)
    if unknown_retrieval_outcomes:
        add(
            "EXTERNAL_RETRIEVAL_OUTCOME_UNKNOWN_TASK",
            "Retrieval outcomes reference unknown external tasks: "
            f"{unknown_retrieval_outcomes}",
        )
    for row in retrieval_outcome_rows:
        status = str(row.get("status") or "")
        if status == "PROVIDER_ERROR":
            add(
                "EXTERNAL_RETRIEVAL_PROVIDER_ERROR",
                "external Retrieval ended in PROVIDER_ERROR",
                paragraph_id=str(row.get("paragraph_id") or ""),
                item_id=_task_id(row),
            )
            continue
        if status not in _TERMINAL_RETRIEVAL_STATUSES:
            add(
                "EXTERNAL_RETRIEVAL_STATUS_INVALID",
                f"invalid terminal Retrieval status={status!r}",
                paragraph_id=str(row.get("paragraph_id") or ""),
                item_id=_task_id(row),
            )
    missing_retrieval_outcomes = sorted(external_task_ids - retrieval_outcome_ids)
    if missing_retrieval_outcomes:
        add(
            "EXTERNAL_RETRIEVAL_OUTCOME_MISSING",
            "external tasks without terminal Retrieval outcome rows: "
            f"{missing_retrieval_outcomes}",
        )

    decisions = {
        str(key): dict(value)
        for key, value in dict(state.get("judgment_decisions") or {}).items()
        if isinstance(value, Mapping)
    }
    for paragraph_id in paragraph_by_id:
        decision = decisions.get(paragraph_id)
        if decision is None:
            add(
                "PARAGRAPH_DIAGNOSIS_MISSING",
                "paragraph has no Judgment decision",
                paragraph_id=paragraph_id,
            )
            continue
        diagnosis = decision.get("diagnosis") or {}
        title = str(decision.get("diagnosis_title") or "")
        content = str(decision.get("diagnosis_content") or "")
        if isinstance(diagnosis, Mapping):
            title = title or str(diagnosis.get("title") or "")
            content = content or str(diagnosis.get("content") or "")
        if not title.strip() or not content.strip():
            add(
                "PARAGRAPH_DIAGNOSIS_MISSING",
                "Judgment decision has no concrete diagnosis title/content",
                paragraph_id=paragraph_id,
            )

    outcome_owners = Counter(
        str(task_id)
        for decision in decisions.values()
        for task_id in dict(decision.get("external_task_outcomes") or {})
    )
    outcome_task_ids = set(outcome_owners)
    duplicate_outcomes = sorted(
        task_id for task_id, count in outcome_owners.items() if count != 1
    )
    if duplicate_outcomes:
        add(
            "EXTERNAL_TASK_OUTCOME_NOT_EXCLUSIVE",
            f"external tasks owned by multiple Judgment decisions: {duplicate_outcomes}",
        )
    missing_outcomes = sorted(external_task_ids - outcome_task_ids)
    if missing_outcomes:
        add(
            "EXTERNAL_TASK_OUTCOME_MISSING",
            f"external tasks without Judgment Outcome: {missing_outcomes}",
        )
    unknown_outcomes = sorted(outcome_task_ids - external_task_ids)
    if unknown_outcomes:
        add(
            "EXTERNAL_TASK_OUTCOME_UNKNOWN",
            f"Judgment Outcomes reference unknown external tasks: {unknown_outcomes}",
        )
    if int(diagnostics.get("judgment_contract_rejected_count") or 0):
        add(
            "JUDGMENT_CONTRACT_REJECTED",
            f"count={diagnostics.get('judgment_contract_rejected_count')}",
        )
    if int(diagnostics.get("external_task_drop_count") or 0):
        add(
            "EXTERNAL_TASK_DROP",
            f"count={diagnostics.get('external_task_drop_count')}",
        )
    if int(diagnostics.get("judgment_actionable_item_drop_count") or 0):
        add(
            "JUDGMENT_ITEM_DROP",
            f"count={diagnostics.get('judgment_actionable_item_drop_count')}",
        )

    proposed = dict(state.get("proposed_rewrites") or {})
    metadata_by_id = {
        str(key): dict(value)
        for key, value in dict(state.get("rewrite_metadata") or {}).items()
        if isinstance(value, Mapping)
    }
    final_contracts = {
        str(key): dict(value)
        for key, value in dict(state.get("semantic_revision_contracts") or {}).items()
        if isinstance(value, Mapping)
    }
    mutating_action_count = 0
    planned_action_count = 0
    applied_action_count = 0
    diff_materialized_action_count = 0
    insubstantial_accept_count = 0
    for paragraph_id, decision in decisions.items():
        decision_actions = decision.get("actions") or []
        mutating_ids = _executable_action_ids(decision_actions)
        all_decision_action_ids = {
            _action_id(row)
            for row in decision_actions
            if isinstance(row, Mapping) and _action_id(row)
        }
        mutating_action_count += len(mutating_ids)
        if not mutating_ids:
            continue
        judgment_contract = decision.get("semantic_contract")
        judgment_plan_ids = _plan_action_ids(judgment_contract)
        if not judgment_contract:
            add(
                "ACTION_WITHOUT_SEMANTIC_PLAN",
                f"mutating Actions lack semantic plan: {sorted(mutating_ids)}",
                paragraph_id=paragraph_id,
            )
        missing_from_judgment_plan = sorted(mutating_ids - judgment_plan_ids)
        planned_action_count += len(mutating_ids & judgment_plan_ids)
        if missing_from_judgment_plan:
            add(
                "ACTION_NOT_IN_SEMANTIC_PLAN",
                f"Actions absent from Judgment semantic plan: {missing_from_judgment_plan}",
                paragraph_id=paragraph_id,
            )
        unknown_plan_ids = sorted(judgment_plan_ids - all_decision_action_ids)
        if unknown_plan_ids:
            add(
                "SEMANTIC_PLAN_ACTION_UNKNOWN",
                f"Judgment semantic plan has no executable Action: {unknown_plan_ids}",
                paragraph_id=paragraph_id,
            )
        metadata = metadata_by_id.get(paragraph_id)
        if metadata is None:
            add(
                "ACTION_REWRITE_RESULT_MISSING",
                f"mutating Actions have no Rewrite metadata: {sorted(mutating_ids)}",
                paragraph_id=paragraph_id,
            )
            continue
        final_contract = metadata.get("semantic_contract") or final_contracts.get(
            paragraph_id
        )
        final_plan_ids = _plan_action_ids(final_contract)
        if not final_contract:
            add(
                "FINAL_SEMANTIC_CONTRACT_MISSING",
                "accepted rewrite has no final SemanticRevisionContract",
                paragraph_id=paragraph_id,
            )
        missing_from_final_plan = sorted(mutating_ids - final_plan_ids)
        if missing_from_final_plan:
            add(
                "ACTION_NOT_IN_FINAL_PLAN",
                f"Actions absent from final semantic plan: {missing_from_final_plan}",
                paragraph_id=paragraph_id,
            )
        applied_ids = {str(value) for value in metadata.get("applied_action_ids") or []}
        missing_applied = sorted(mutating_ids - applied_ids)
        if missing_applied:
            add(
                "ACTION_NOT_MATERIALIZED",
                f"Actions missing from applied_action_ids: {missing_applied}",
                paragraph_id=paragraph_id,
            )
        applied_action_count += len(mutating_ids & applied_ids)
        diff_action_ids = _diff_action_ids(metadata)
        diff_materialized_action_count += len(mutating_ids & diff_action_ids)
        missing_diff_owners = sorted(mutating_ids - diff_action_ids)
        if missing_diff_owners:
            add(
                "ACTION_DIFF_OWNERSHIP_MISSING",
                f"Actions have no owned actual Diff atom: {missing_diff_owners}",
                paragraph_id=paragraph_id,
            )
        uncompleted = sorted(
            mutating_ids.intersection(
                str(value) for value in metadata.get("uncompleted_action_ids") or []
            )
        )
        if uncompleted:
            add(
                "ACTION_UNCOMPLETED",
                f"Rewrite reports uncompleted Actions: {uncompleted}",
                paragraph_id=paragraph_id,
            )
        proposal = str(proposed.get(paragraph_id) or "")
        original = str((paragraph_by_id.get(paragraph_id) or {}).get("original_content") or "")
        if not proposal.strip():
            add(
                "ACTION_DIFF_MISSING",
                "mutating Action produced no proposed paragraph",
                paragraph_id=paragraph_id,
            )
        elif _insubstantial_diff(original, proposal):
            insubstantial_accept_count += 1
            add(
                "INSUBSTANTIAL_REWRITE_ACCEPTED",
                "accepted rewrite changes only punctuation/discourse markers",
                paragraph_id=paragraph_id,
            )
        quality_status = str(metadata.get("quality_status") or "")
        if quality_status not in _ACCEPTED_REWRITE_QUALITY_STATUSES:
            add(
                "REWRITE_QUALITY_NOT_PASSED",
                f"quality_status={quality_status!r}",
                paragraph_id=paragraph_id,
            )
        if not metadata.get("actual_diff_atoms"):
            add(
                "REWRITE_DIFF_AUDIT_MISSING",
                "accepted rewrite has no actual_diff_atoms",
                paragraph_id=paragraph_id,
            )
        if not str(metadata.get("verified_reason") or "").strip() or not str(
            metadata.get("verified_basis") or ""
        ).strip():
            add(
                "DIFF_DERIVED_EXPLANATION_MISSING",
                "accepted rewrite has no verified Reason/Basis",
                paragraph_id=paragraph_id,
            )
        verification = (
            final_contract.get("verification")
            if isinstance(final_contract, Mapping)
            else None
        )
        if not isinstance(verification, Mapping):
            add(
                "SEMANTIC_VERIFICATION_MISSING",
                "final semantic contract has no verification record",
                paragraph_id=paragraph_id,
            )
        else:
            final_status = str(verification.get("final_status") or "")
            if final_status not in _ACCEPTED_SEMANTIC_STATUSES:
                add(
                    "SEMANTIC_VERIFICATION_NOT_ACCEPTED",
                    f"final_status={final_status!r}",
                    paragraph_id=paragraph_id,
                )
            verified_results = {
                str(key): bool(value)
                for key, value in dict(
                    verification.get("verified_action_results") or {}
                ).items()
            }
            failed_or_missing = sorted(
                action_id
                for action_id in mutating_ids
                if verified_results.get(action_id) is not True
            )
            if failed_or_missing:
                add(
                    "ACTION_SEMANTIC_VERIFICATION_FAILED",
                    f"Actions not verified true: {failed_or_missing}",
                    paragraph_id=paragraph_id,
                )
            if verification.get("unplanned_diff_atoms"):
                add(
                    "UNPLANNED_DIFF_PRESENT",
                    "final semantic verification contains unplanned Diff atoms",
                    paragraph_id=paragraph_id,
                )

    for metric_name in (
        "rewrite_result_drop_count",
        "rewrite_zero_drop_invariant_violation_count",
        "final_hard_error_count",
        "action_to_plan_drop_count",
        "plan_to_diff_drop_count",
        "unplanned_diff_count",
        "hard_unplanned_fact_diff_after_final",
        "reason_final_diff_mismatch_count",
        "basis_unused_source_count",
        "claim_materialization_failure_count",
        "citation_materialization_failure_count",
        "external_factual_revision_missing_url_after_final",
    ):
        if int(diagnostics.get(metric_name) or 0):
            add("REWRITE_PIPELINE_HARD_ERROR", f"{metric_name}={diagnostics[metric_name]}")

    candidate_urls = {
        str(row.get("url") or row.get("source_url") or "").strip()
        for row in candidate_rows
        if str(row.get("url") or row.get("source_url") or "").strip()
    }
    bundle_urls_by_task: dict[str, set[str]] = {}
    if isinstance(bundles, Mapping):
        for bundle_key, bundle in bundles.items():
            if not isinstance(bundle, Mapping):
                continue
            task_id = _task_id(bundle) or str(bundle_key)
            bundle_urls_by_task.setdefault(task_id, set()).update(
                str(source.get("url") or "").strip()
                for source in bundle.get("sources") or []
                if isinstance(source, Mapping)
                and str(source.get("url") or "").strip()
            )
    bundle_urls = {
        url for urls in bundle_urls_by_task.values() for url in urls
    }
    ledger_urls_by_task: dict[str, set[str]] = {}
    for row in candidate_rows:
        task_id = _task_id(row)
        url = str(row.get("url") or row.get("source_url") or "").strip()
        if task_id and url:
            ledger_urls_by_task.setdefault(task_id, set()).add(url)
    if external_task_ids and not candidate_rows:
        add(
            "CANDIDATE_URL_LEDGER_MISSING",
            "external retrieval ran without a per-candidate URL ledger",
        )
    candidate_task_ids = {_task_id(row) for row in candidate_rows if _task_id(row)}
    missing_candidate_task_rows = sorted(external_task_ids - candidate_task_ids)
    if missing_candidate_task_rows:
        add(
            "CANDIDATE_TASK_LEDGER_MISSING",
            "external tasks without Candidate Ledger rows: "
            f"{missing_candidate_task_rows}",
        )
    missing_bundle_candidates = sorted(
        f"{task_id}:{url}"
        for task_id, urls in bundle_urls_by_task.items()
        for url in urls - ledger_urls_by_task.get(task_id, set())
    )
    if missing_bundle_candidates:
        add(
            "CANDIDATE_URL_LEDGER_INCOMPLETE",
            "bundle task/URLs absent from ledger: "
            f"{missing_bundle_candidates}",
        )
    for row in candidate_rows:
        task_id = _task_id(row)
        if not task_id:
            add(
                "CANDIDATE_TASK_ID_MISSING",
                "candidate ledger row has no task_id/item_id",
                item_id=str(row.get("url") or row.get("source_url") or ""),
            )
        loaded = row.get("loaded_to_judgment")
        if not isinstance(loaded, bool):
            add(
                "CANDIDATE_LOAD_DECISION_MISSING",
                "candidate ledger row has no boolean loaded_to_judgment decision",
                item_id=str(row.get("url") or row.get("source_url") or task_id),
            )
        reason = str(
            row.get("not_loaded_reason")
            or row.get("exclusion_reason")
            or row.get("decision_reason")
            or ""
        ).strip()
        if loaded is False and not reason:
            add(
                "CANDIDATE_EXCLUSION_REASON_MISSING",
                "candidate was not loaded to Judgment without a reason",
                item_id=str(row.get("url") or row.get("source_url") or ""),
            )

    metrics: dict[str, int | float | bool] = {
        "paragraph_count": len(paragraphs),
        "diagnosed_paragraph_count": len(paragraphs)
        - sum(row.code == "PARAGRAPH_DIAGNOSIS_MISSING" for row in violations),
        "content_unit_target_count": target_count,
        "content_unit_covered_count": len(ledger),
        "content_unit_coverage_rate": len(ledger) / target_count if target_count else 0.0,
        "external_task_count": len(external_task_ids),
        "external_task_dispatched_count": len(external_task_ids & set(handoff_owners)),
        "external_task_outcome_count": len(external_task_ids & outcome_task_ids),
        "external_retrieval_outcome_count": len(
            external_task_ids & retrieval_outcome_ids
        ),
        "candidate_url_count": len(candidate_urls),
        "bundle_url_count": len(bundle_urls),
        "mutating_action_count": mutating_action_count,
        "planned_action_count": planned_action_count,
        "materialized_action_count": applied_action_count,
        "diff_materialized_action_count": diff_materialized_action_count,
        "insubstantial_rewrite_accept_count": insubstantial_accept_count,
        "judgment_contract_rejected_count": int(
            diagnostics.get("judgment_contract_rejected_count") or 0
        ),
        "external_task_drop_count": int(diagnostics.get("external_task_drop_count") or 0),
        "rewrite_result_drop_count": int(diagnostics.get("rewrite_result_drop_count") or 0),
    }
    return AcceptanceReport(
        passed=not violations,
        metrics=metrics,
        violations=violations,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Completed graph state or exported trace JSON")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.input.read_text(encoding="utf-8"))
    state = extract_pipeline_state(payload)
    result = evaluate_pipeline_state(state).as_dict()
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
