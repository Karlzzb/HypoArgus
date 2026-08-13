"""Deterministic ``program_context`` structured prefetch tests (issue #15).

Provider-free, behavior-level: drive the pure selector + helpers with a fake
client, assert the deterministic plan mapping, the ``StructuredSnapshotResult``
anchor shape, and the no-DB / failure graceful-degradation contract. No network,
no real Doris, no LLM.
"""

from __future__ import annotations

from search_agent.evidence_retrieval.structured.contracts import (
    StructuredQueryResponse,
)

from agents.hypothesis.structured_prefetch import (
    FakeStructuredPrefetchClient,
    PrefetchPlan,
    StructuredPrefetchSelector,
    build_prefetch_plans,
    build_prefetch_snapshot,
    prefetch_grounding_ids,
    render_anchor_segment,
)
from domain import DEFAULT_QUERY_TIME_RANGE, ProgramContext

# --------------------------------------------------------------------------- #
# Fakes / fixtures
# --------------------------------------------------------------------------- #


def _table_response(rows: list[dict], columns: list[str]) -> StructuredQueryResponse:
    return StructuredQueryResponse(
        rows=rows,
        columns=columns,
        row_count=len(rows),
    )


def _full_context() -> ProgramContext:
    return ProgramContext(
        major_name="计算机",
        employment_region="湖北",
        enrollment_year=2020,
    )


# --------------------------------------------------------------------------- #
# build_prefetch_plans — deterministic mapping
# --------------------------------------------------------------------------- #


def test_full_program_context_yields_three_deterministic_plans() -> None:
    plans = build_prefetch_plans(_full_context(), DEFAULT_QUERY_TIME_RANGE)

    assert [p.scenario_key for p in plans] == ["scenario_4", "scenario_15", "scenario_8"]

    by_key = {p.scenario_key: p for p in plans}
    # year -> grade string, single-cohort start==end.
    assert by_key["scenario_4"].params == {
        "major_name": "计算机",
        "start_year": "2020级",
        "end_year": "2020级",
    }
    # date range from query_time_range as YYYY-MM-DD.
    assert by_key["scenario_15"].params == {
        "major_name": "计算机",
        "start_date": "2025-01-01",
        "end_date": "2026-12-31",
    }
    # region -> province.
    assert by_key["scenario_8"].params == {
        "start_date": "2025-01-01",
        "end_date": "2026-12-31",
        "province": "湖北",
    }


def test_plans_are_deterministic_across_calls() -> None:
    ctx = _full_context()
    assert build_prefetch_plans(ctx, DEFAULT_QUERY_TIME_RANGE) == build_prefetch_plans(
        ctx, DEFAULT_QUERY_TIME_RANGE
    )


def test_major_without_year_skips_grade_keyed_scenario() -> None:
    ctx = ProgramContext(major_name="计算机")
    plans = build_prefetch_plans(ctx, DEFAULT_QUERY_TIME_RANGE)
    assert [p.scenario_key for p in plans] == ["scenario_15"]


def test_major_with_year_but_no_date_range_yields_only_grade_plan() -> None:
    ctx = ProgramContext(major_name="计算机", enrollment_year=2020)
    plans = build_prefetch_plans(ctx, None)
    assert [p.scenario_key for p in plans] == ["scenario_4"]


def test_region_only_yields_region_plan() -> None:
    ctx = ProgramContext(employment_region="湖北")
    plans = build_prefetch_plans(ctx, DEFAULT_QUERY_TIME_RANGE)
    assert [p.scenario_key for p in plans] == ["scenario_8"]


def test_empty_program_context_yields_no_plans() -> None:
    assert build_prefetch_plans(ProgramContext(), DEFAULT_QUERY_TIME_RANGE) == []


def test_none_program_context_yields_no_plans() -> None:
    assert build_prefetch_plans(None, DEFAULT_QUERY_TIME_RANGE) == []


def test_no_date_range_skips_date_keyed_plans() -> None:
    # major + year present, no time range → only the grade-keyed scenario_4.
    ctx = ProgramContext(major_name="计算机", enrollment_year=2020)
    plans = build_prefetch_plans(ctx, None)
    assert all(p.scenario_key != "scenario_15" for p in plans)
    assert all(p.scenario_key != "scenario_8" for p in plans)


# --------------------------------------------------------------------------- #
# Selector — with-DB produces anchors
# --------------------------------------------------------------------------- #


def _always_respond(_key: str, _params: dict) -> StructuredQueryResponse:
    return _table_response(
        [{"major_name": "计算机", "salary": 5000}],
        ["major_name", "salary"],
    )


def test_with_db_produces_anchors_and_valid_ids() -> None:
    selector = StructuredPrefetchSelector(FakeStructuredPrefetchClient(_always_respond))
    outcome = selector.select(_full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-1")

    assert outcome.diagnostics["degraded"] is False
    assert outcome.diagnostics["plan_count"] == 3
    assert outcome.diagnostics["executed_count"] == 3
    assert outcome.diagnostics["succeeded_count"] == 3
    assert len(outcome.snapshots) == 3

    ids = prefetch_grounding_ids(outcome.snapshots)
    assert len(ids) == 3
    assert all(sid.startswith("sr_") for sid in ids)

    anchor = render_anchor_segment(outcome.snapshots)
    assert anchor  # non-empty
    # every id appears in the anchor block so the model can cite it.
    for sid in ids:
        assert sid in anchor
    # every scenario key is surfaced.
    assert "scenario_4" in anchor
    assert "scenario_8" in anchor


def test_snapshot_is_job_scoped_and_in_memory() -> None:
    """Prefetch anchors are job-scoped (no paragraph) and not Redis-persisted.

    The final result projector requires non-empty ``paragraph_id`` and
    ``redis_key`` for a public snapshot, so leaving them empty keeps prefetch
    anchors out of the per-paragraph DTO while still usable as grounding ids.
    """

    selector = StructuredPrefetchSelector(FakeStructuredPrefetchClient(_always_respond))
    outcome = selector.select(_full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-1")
    for snapshot in outcome.snapshots:
        assert snapshot.paragraph_id == ""
        assert snapshot.redis_key == ""
        assert snapshot.status == "SUCCESS"
        assert snapshot.data_type in {"SCALAR", "LIST", "TABLE"}
        assert snapshot.scenario_key.startswith("scenario_")
        assert snapshot.structured_result_id


def test_result_id_is_stable_for_same_job_and_params() -> None:
    selector = StructuredPrefetchSelector(FakeStructuredPrefetchClient(_always_respond))
    first = selector.select(_full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-1")
    second = selector.select(_full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-1")
    assert prefetch_grounding_ids(first.snapshots) == prefetch_grounding_ids(
        second.snapshots
    )
    # different job → different ids.
    other = selector.select(_full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-2")
    assert prefetch_grounding_ids(first.snapshots).isdisjoint(
        prefetch_grounding_ids(other.snapshots)
    )


# --------------------------------------------------------------------------- #
# Selector — graceful degradation
# --------------------------------------------------------------------------- #


def test_no_client_degrades_to_empty_without_raising() -> None:
    selector = StructuredPrefetchSelector(None)
    outcome = selector.select(_full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-x")
    assert outcome.snapshots == []
    assert outcome.diagnostics["degraded"] is True
    assert outcome.diagnostics["reason"] == "CLIENT_UNCONFIGURED"
    assert prefetch_grounding_ids(outcome.snapshots) == frozenset()
    assert render_anchor_segment(outcome.snapshots) == ""


def test_unconfigured_client_degrades_to_empty() -> None:
    client = FakeStructuredPrefetchClient(_always_respond, configured=False)
    outcome = StructuredPrefetchSelector(client).select(
        _full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-x"
    )
    assert outcome.snapshots == []
    assert outcome.diagnostics["reason"] == "CLIENT_UNCONFIGURED"


def test_all_queries_returning_none_degrades() -> None:
    client = FakeStructuredPrefetchClient(lambda _k, _p: None)
    outcome = StructuredPrefetchSelector(client).select(
        _full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-x"
    )
    assert outcome.snapshots == []
    assert outcome.diagnostics["degraded"] is True
    assert outcome.diagnostics["reason"] == "ALL_QUERIES_FAILED"
    assert outcome.diagnostics["executed_count"] == 3
    assert outcome.diagnostics["succeeded_count"] == 0


def test_partial_failure_keeps_successful_anchors() -> None:
    def responder(key: str, params: dict) -> StructuredQueryResponse | None:
        if key == "scenario_15":
            return None  # one plan unavailable
        if key == "scenario_8":
            raise RuntimeError("doris timed out")  # one plan errors
        return _always_respond(key, params)

    outcome = StructuredPrefetchSelector(
        FakeStructuredPrefetchClient(responder)
    ).select(_full_context(), DEFAULT_QUERY_TIME_RANGE, job_id="job-x")
    # only scenario_4 survived.
    assert [s.scenario_key for s in outcome.snapshots] == ["scenario_4"]
    assert outcome.diagnostics["succeeded_count"] == 1
    assert outcome.diagnostics["degraded"] is False
    # the erroring plan is recorded but did not abort the batch.
    errors = outcome.diagnostics["errors"]
    assert any(e["scenario_key"] == "scenario_8" for e in errors)


def test_empty_program_context_degrades_with_no_plans() -> None:
    outcome = StructuredPrefetchSelector(
        FakeStructuredPrefetchClient(_always_respond)
    ).select(ProgramContext(), DEFAULT_QUERY_TIME_RANGE, job_id="job-x")
    assert outcome.snapshots == []
    assert outcome.diagnostics["reason"] == "NO_PLANS"
    assert outcome.diagnostics["plan_count"] == 0


# --------------------------------------------------------------------------- #
# build_prefetch_snapshot — data_type classification + bounded rendering
# --------------------------------------------------------------------------- #


def _plan(key: str = "scenario_4") -> PrefetchPlan:
    return PrefetchPlan(scenario_key=key, params={"major_name": "计算机"})


def test_classify_scalar_one_row_one_column() -> None:
    snapshot = build_prefetch_snapshot(
        _plan(),
        _table_response([{"count": 7}], ["count"]),
        job_id="job-1",
    )
    assert snapshot is not None
    assert snapshot.data_type == "SCALAR"
    assert snapshot.row_count == 1
    assert snapshot.column_count == 1


def test_classify_list_single_column_many_rows() -> None:
    rows = [{"major_name": name} for name in ["a", "b", "c"]]
    snapshot = build_prefetch_snapshot(
        _plan(),
        _table_response(rows, ["major_name"]),
        job_id="job-1",
    )
    assert snapshot is not None
    assert snapshot.data_type == "LIST"
    assert snapshot.row_count == 3


def test_classify_table_multi_column() -> None:
    snapshot = build_prefetch_snapshot(
        _plan(),
        _table_response(
            [{"a": 1, "b": 2}], ["a", "b"]
        ),
        job_id="job-1",
    )
    assert snapshot is not None
    assert snapshot.data_type == "TABLE"


def test_result_summary_truncates_beyond_five_rows() -> None:
    rows = [{"major_name": name} for name in ["a", "b", "c", "d", "e", "f", "g"]]
    snapshot = build_prefetch_snapshot(
        _plan(),
        _table_response(rows, ["major_name"]),
        job_id="job-1",
    )
    assert snapshot is not None
    assert snapshot.result_summary.endswith("…")
    assert "a" in snapshot.result_summary
    assert "g" not in snapshot.result_summary  # 6th+ row not in preview


def test_render_anchor_segment_empty_for_no_snapshots() -> None:
    assert render_anchor_segment(None) == ""
    assert render_anchor_segment([]) == ""


def test_render_anchor_segment_includes_summary_and_ids() -> None:
    snapshot = build_prefetch_snapshot(
        _plan(),
        _table_response([{"count": 7}], ["count"]),
        job_id="job-1",
    )
    assert snapshot is not None
    anchor = render_anchor_segment([snapshot])
    assert snapshot.structured_result_id in anchor
    assert snapshot.summary in anchor
    assert snapshot.result_summary in anchor


def test_prefetch_grounding_ids_empty_for_no_snapshots() -> None:
    assert prefetch_grounding_ids(None) == frozenset()
    assert prefetch_grounding_ids([]) == frozenset()
