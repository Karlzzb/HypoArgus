"""Regression repro for issue #21: all-failed prefetch run records zero error detail.

Confirmed bug (code inspection + production trace):
``StructuredPrefetchSelector.select()`` appends to ``diagnostics["errors"]`` ONLY
in the ``except Exception`` branch around ``self._client.query(...)``. But the
real client ``DorisStructuredPrefetchClient.query`` is contractually never-raise
— it logs and returns ``None`` on timeout/failure. The selector's
``if response is None: continue`` path records nothing.

Production trace: 5/5 queries failed over 52s, yet
``prefetch_diagnostics == {executed_count: 5, succeeded_count: 0,
degraded: True, reason: "ALL_QUERIES_FAILED", errors: []}`` — zero error detail
and no record of which scenario keys were attempted.

These tests drive the selector through the never-raise client seam (the same
contract the real Doris adapter honors) and assert the observable diagnostics
contract: an all-fail run MUST surface actionable per-query failure detail.
They are RED on current code and go GREEN once per-query failures (and the
attempted scenario keys) are recorded in diagnostics.
"""

from __future__ import annotations

from typing import Any

from search_agent.evidence_retrieval.structured.contracts import (
    StructuredQueryResponse,
)

from agents.hypothesis.structured_prefetch import StructuredPrefetchSelector
from domain import DEFAULT_QUERY_TIME_RANGE, ProgramContext

ATTEMPTED_SCENARIO_KEYS = {"scenario_4", "scenario_15", "scenario_8"}


class NeverRaiseDorisLikeClient:
    """Fake honoring the real ``DorisStructuredPrefetchClient`` contract.

    Mirrors the production adapter: an internal failure (timeout / query error)
    is logged-and-swallowed and surfaced to the selector only as ``None`` —
    ``query`` NEVER raises. This is exactly the path that leaves
    ``diagnostics["errors"]`` empty in production.
    """

    def __init__(self, failure: str = "TimeoutError: worker-loop query timed out") -> None:
        self._failure = failure
        self.attempted: list[str] = []

    @property
    def configured(self) -> bool:
        return True

    def query(
        self,
        scenario_key: str,
        params: dict[str, Any],
    ) -> StructuredQueryResponse | None:
        self.attempted.append(scenario_key)
        # Real adapter: try inner query, catch everything, log, return None.
        try:
            raise TimeoutError(self._failure)
        except Exception:  # noqa: BLE001 — never-raise contract
            return None


def _full_context() -> ProgramContext:
    return ProgramContext(
        major_name="计算机",
        employment_region="湖北",
        enrollment_year=2020,
    )


def _recorded_scenario_keys(diagnostics: dict[str, Any]) -> set[str]:
    """Collect scenario keys recorded anywhere in the diagnostics payload."""

    keys: set[str] = set()
    for entry in diagnostics.get("errors") or []:
        if isinstance(entry, dict) and entry.get("scenario_key"):
            keys.add(entry["scenario_key"])
    for field in ("attempted_scenarios", "failed_scenarios", "attempted_scenario_keys"):
        value = diagnostics.get(field)
        if value:
            keys.update(value)
    return keys


def test_all_failed_queries_record_per_query_error_detail() -> None:
    """An all-fail run must not degrade silently: errors must be non-empty.

    RED today: every query fails via the never-raise contract (returns None),
    the ``except`` branch never fires, and ``errors`` stays ``[]`` — the exact
    production shape ``{executed_count: 5, succeeded_count: 0, errors: []}``.
    """

    client = NeverRaiseDorisLikeClient()
    outcome = StructuredPrefetchSelector(client).select(
        _full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-issue21"
    )

    # Sanity: the run did execute every plan and did degrade (these pass today).
    assert client.attempted == ["scenario_4", "scenario_15", "scenario_8"]
    assert outcome.snapshots == []
    assert outcome.diagnostics["executed_count"] == 3
    assert outcome.diagnostics["succeeded_count"] == 0
    assert outcome.diagnostics["degraded"] is True
    assert outcome.diagnostics["reason"] == "ALL_QUERIES_FAILED"

    # The bug: zero actionable failure detail after a fully failed run.
    errors = outcome.diagnostics["errors"]
    assert errors, (
        "prefetch_diagnostics must record per-query failure detail; got "
        f"errors={errors!r} after {outcome.diagnostics['executed_count']} failed "
        "queries — matches the silent production trace for issue #21"
    )


def test_all_failed_queries_record_attempted_scenario_keys() -> None:
    """Diagnostics must name which scenario keys were attempted and failed.

    RED today: no field in diagnostics records the attempted keys (only the
    aggregate counters), so an operator cannot tell which of the 18 scenarios
    failed without re-running plan building by hand.
    """

    client = NeverRaiseDorisLikeClient()
    outcome = StructuredPrefetchSelector(client).select(
        _full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-issue21"
    )

    recorded = _recorded_scenario_keys(outcome.diagnostics)
    assert ATTEMPTED_SCENARIO_KEYS <= recorded, (
        f"diagnostics must record attempted/failed scenario keys; expected at "
        f"least {sorted(ATTEMPTED_SCENARIO_KEYS)}, found {sorted(recorded)} in "
        f"diagnostics keys {sorted(outcome.diagnostics)}"
    )
