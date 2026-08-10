"""Deterministic ``program_context`` structured prefetch (issue #15).

A pre-hypothesis grounding step: map
:class:`~domain.ProgramContext` (major / region / year) to a small, deterministic
set of Doris scenario queries, reuse the existing 18-scenario substrate
(``load_scenario_templates`` + ``ScenarioTemplate.bind_params`` +
:class:`~DorisQueryClient`) and produce :class:`StructuredSnapshotResult`
anchor segments that are injected into the six-angle hypothesis prompt (#14).

Design notes (PRD #12 §D2):

- **Deterministic.** Plan selection is a pure function of ``ProgramContext`` +
  ``query_time_range`` against the immutable scenario templates. No LLM, no
  paragraph text, no retrieval task ids.
- **Reuses the substrate, not the agent.** :class:`StructuredIntentAgent` is
  paragraph-coupled and runs post-hypothesis; it is neither reused nor modified.
  Only the scenario templates + ``DorisQueryClient`` are reused.
- **Graceful degradation.** No DB / unconfigured client / query failure → empty
  grounding. Hypothesis generation proceeds driven by ``web_query`` alone. The
  selector never raises.
- **Job-scoped, in-memory.** Prefetch snapshots carry ``paragraph_id=""`` and
  ``redis_key=""`` so the final result projector (which requires both non-empty)
  keeps them out of the public per-paragraph snapshot DTO. They live only as
  grounding anchors for the hypothesis prompt + ``valid_grounding_ids``.

Provider-free: the network is behind the :class:`StructuredPrefetchClient` seam,
so the selector and its helpers are unit-testable with a fake client.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

# The vendored search_agent substrate (scenario templates + query response
# contract + stable id helper) is the reuse seam named by PRD #12 §D2. These
# imports are deterministic (YAML/pydantic only; no network, no langchain).
from search_agent.evidence_retrieval.structured.contracts import (
    StructuredQueryResponse,
    stable_structured_result_id,
)
from search_agent.evidence_retrieval.structured.scenario_loader import (
    ScenarioTemplate,
    load_scenario_templates,
)

from domain import ProgramContext, TimeRange

if TYPE_CHECKING:
    # ``StructuredSnapshotResult`` is the canonical snapshot DTO. It lives in
    # the API layer, which (via graph_view → agents.assembly) imports
    # ``agents.hypothesis``; importing it at module load here would form a
    # cycle. The TYPE_CHECKING import satisfies type checkers, and the single
    # runtime use (construction in :func:`build_prefetch_snapshot`) does a
    # local import — by call time every module is fully initialized.
    from api_layer.talent_models import StructuredSnapshotResult

__all__ = [
    "PrefetchPlan",
    "PrefetchOutcome",
    "StructuredPrefetchClient",
    "StructuredPrefetchSelector",
    "FakeStructuredPrefetchClient",
    "build_prefetch_plans",
    "render_anchor_segment",
    "prefetch_grounding_ids",
    "build_prefetch_snapshot",
]


# --------------------------------------------------------------------------- #
# Plan: a deterministic (scenario_key, raw params) pair.
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class PrefetchPlan:
    """One deterministic prefetch query to execute against the Doris substrate.

    ``params`` are raw (un-bound) values; the real :class:`DorisQueryClient`
    applies ``ScenarioTemplate.bind_params`` (defaults, ``wildcard: like``
    ``%``-wrapping, required validation). Keeping the selector out of binding
    avoids double-wrapping and lets a fake client key on raw inputs.
    """

    scenario_key: str
    params: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PrefetchOutcome:
    """Prefetch node result + auditable diagnostics."""

    snapshots: list[StructuredSnapshotResult] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Deterministic plan builder (pure; provider-free).
# --------------------------------------------------------------------------- #


def _grade(year: int) -> str:
    """Map an enrollment year to the grade-string scenarios key on (``2020级``)."""

    return f"{year}级"


def _date_str(value: object) -> str | None:
    if value is None:
        return None
    try:
        return value.isoformat()  # type: ignore[no-any-return,attr-defined]
    except AttributeError:
        return None


def _plan_if_satisfied(
    templates: dict[str, ScenarioTemplate],
    scenario_key: str,
    params: dict[str, Any],
) -> PrefetchPlan | None:
    """Return a plan only when the scenario exists and all required params are present.

    Param eligibility is decided here against the scenario schema so plan
    building is deterministic and provider-free (a missing-required plan never
    reaches the client). Value binding (defaults, ``%``-wrapping) stays in
    :meth:`ScenarioTemplate.bind_params`, which the real client calls.
    """

    template = templates.get(scenario_key)
    if template is None:
        return None
    for name, rule in template.params.items():
        if rule.get("required") and params.get(name) in (None, ""):
            return None
    return PrefetchPlan(scenario_key=scenario_key, params=dict(params))


def build_prefetch_plans(
    program_context: ProgramContext | None,
    query_time_range: TimeRange | None,
) -> list[PrefetchPlan]:
    """Map ``ProgramContext`` + ``query_time_range`` to deterministic prefetch plans.

    The mapping is intentionally small and focused on scenarios whose required
    parameters are fully satisfiable from ``ProgramContext`` (major / region /
    year) plus the session ``query_time_range``. Scenarios that need
    ``school_id`` / ``position_name`` / ``enterprise_name`` (not carried by
    ``ProgramContext``) are never selected — this is the "轻量、确定性" selector,
    not the full retrieval surface.

    Plans are ordered major-cohort → major-market → region-market so the most
    decision-relevant anchors are produced first. Each plan is emitted only when
    its required params are present, so a ``ProgramContext`` with only a major
    still yields major-only plans and a fully empty context yields no plans
    (clean degradation to empty grounding).
    """

    templates = load_scenario_templates()
    plans: list[PrefetchPlan] = []
    if program_context is None:
        return plans

    major = (program_context.major_name or "").strip() or None
    region = (program_context.employment_region or "").strip() or None
    year = program_context.enrollment_year
    start_date = _date_str(query_time_range.start) if query_time_range else None
    end_date = _date_str(query_time_range.end) if query_time_range else None
    has_date_range = bool(start_date and end_date)

    # 1. Major + cohort year → 各专业毕业生实习薪资质量评估 (scenario_4).
    if major and year is not None:
        plan = _plan_if_satisfied(
            templates,
            "scenario_4",
            {
                "major_name": major,
                "start_year": _grade(year),
                "end_year": _grade(year),
            },
        )
        if plan is not None:
            plans.append(plan)

    # 2. Major + market date range → 专业对口岗位薪资排行榜 (scenario_15).
    if major and has_date_range:
        plan = _plan_if_satisfied(
            templates,
            "scenario_15",
            {
                "major_name": major,
                "start_date": start_date,
                "end_date": end_date,
            },
        )
        if plan is not None:
            plans.append(plan)

    # 3. Region + market date range → 区域产业人才需求热力图 (scenario_8).
    if region and has_date_range:
        plan = _plan_if_satisfied(
            templates,
            "scenario_8",
            {
                "start_date": start_date,
                "end_date": end_date,
                "province": region,
            },
        )
        if plan is not None:
            plans.append(plan)

    return plans


# --------------------------------------------------------------------------- #
# Snapshot rendering (response → StructuredSnapshotResult; pure).
# --------------------------------------------------------------------------- #


def _classify(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """Mirror StructuredSnapshotRepository._classify for the prefetch path."""

    column_count = len(columns)
    if len(rows) == 1 and column_count == 1:
        return "SCALAR"
    if column_count == 1:
        return "LIST"
    return "TABLE"


def _render_result_summary(rows: list[dict[str, Any]], columns: list[str]) -> str:
    """Compact, bounded rendering of result rows for the prompt anchor block."""

    if not rows:
        return "（无数据行）"
    preview = rows[:5]
    cells: list[str] = []
    for row in preview:
        parts = [f"{col}={row.get(col)}" for col in columns if col in row]
        cells.append("; ".join(parts) if parts else "(空行)")
    suffix = " …" if len(rows) > len(preview) else ""
    return " | ".join(cells) + suffix


def build_prefetch_snapshot(
    plan: PrefetchPlan,
    response: StructuredQueryResponse,
    *,
    job_id: str,
) -> StructuredSnapshotResult | None:
    """Build a job-scoped :class:`StructuredSnapshotResult` from one query response.

    Returns ``None`` only if the scenario template is no longer registered
    (defensive; should not happen since plans are built from templates).
    ``paragraph_id`` / ``redis_key`` are intentionally empty: prefetch anchors
    are job-scoped, in-memory grounding, not per-paragraph Redis-persisted
    retrieval artifacts, so the final result projector keeps them out of the
    public DTO.
    """

    template = load_scenario_templates().get(plan.scenario_key)
    if template is None:
        return None
    # Local import: see the TYPE_CHECKING note at the top of this module.
    from api_layer.talent_models import StructuredSnapshotResult

    columns = response.columns or list(template.return_columns)
    rows = list(response.rows or [])
    return StructuredSnapshotResult(
        structured_result_id=stable_structured_result_id(
            job_id=job_id,
            task_ids=[],
            scenario_key=plan.scenario_key,
            tool_name=template.name,
            arguments=plan.params,
        ),
        redis_key="",
        paragraph_id="",
        scenario_key=plan.scenario_key,
        tool_name=template.name,
        status="SUCCESS",
        query_summary=f"{template.name} · {plan.params}",
        result_summary=_render_result_summary(rows, columns),
        summary=f"{template.name}（{response.row_count} 行）",
        data_type=_classify(rows, columns),
        row_count=response.row_count,
        column_count=len(columns),
    )


# --------------------------------------------------------------------------- #
# Prompt-injection + id helpers (pure).
# --------------------------------------------------------------------------- #


def prefetch_grounding_ids(
    snapshots: list[StructuredSnapshotResult] | None,
) -> frozenset[str]:
    """Return the stable ids a hypothesis may cite as grounding.

    Passed as ``valid_grounding_ids`` to the six-angle parser/coercer so LLM
    hallucinations of unprefetched ids are filtered. Empty set ⇒ all ids
    filtered (graceful no-anchor degradation).
    """

    if not snapshots:
        return frozenset()
    return frozenset(
        snapshot.structured_result_id
        for snapshot in snapshots
        if snapshot.structured_result_id
    )


def render_anchor_segment(
    snapshots: list[StructuredSnapshotResult] | None,
) -> str:
    """Render prefetch snapshots to a prompt anchor block for the six-angle prompt.

    Empty input ⇒ empty string (no anchor block injected; the prompt's existing
    "grounding_result_ids 留空数组" instruction applies and ``web_query`` alone
    drives retrieval).
    """

    if not snapshots:
        return ""
    lines = [
        "前置数据预取锚点（program_context 驱动；假说可在 grounding_result_ids "
        "引用下列 structured_result_id，未列出的 id 一律丢弃）："
    ]
    for snapshot in snapshots:
        lines.append(
            f"- [{snapshot.scenario_key}] {snapshot.summary}"
            f"（id={snapshot.structured_result_id}）"
        )
        if snapshot.result_summary:
            lines.append(f"    {snapshot.result_summary}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Client seam + selector.
# --------------------------------------------------------------------------- #


class StructuredPrefetchClient(Protocol):
    """Sync prefetch seam over the Doris substrate.

    ``query`` returns ``None`` whenever the backing store is unavailable or the
    query fails — never raises — so the selector can degrade a single plan to
    "no anchor" without aborting the batch. The real adapter
    (:class:`~agents.retrieval.structured_prefetch.DorisStructuredPrefetchClient`)
    bridges to the async :class:`DorisQueryClient` on the retrieval worker loop;
    fakes back this Protocol for provider-free tests.
    """

    @property
    def configured(self) -> bool: ...

    def query(
        self,
        scenario_key: str,
        params: dict[str, Any],
    ) -> StructuredQueryResponse | None: ...


class StructuredPrefetchSelector:
    """Run deterministic prefetch plans against a client seam; never raises.

    Constructed with a :class:`StructuredPrefetchClient` (or ``None`` for the
    stub path). :meth:`select` builds plans from ``ProgramContext`` + time range,
    executes each via the client, and collects :class:`StructuredSnapshotResult`
    anchors. Any failure (unconfigured client, query error, template gone) skips
    that plan; the overall outcome is empty grounding on full degradation — never
    an exception, never blocking hypothesis generation.
    """

    def __init__(self, client: StructuredPrefetchClient | None) -> None:
        self._client = client

    def select(
        self,
        program_context: ProgramContext | None,
        query_time_range: TimeRange | None,
        *,
        job_id: str,
    ) -> PrefetchOutcome:
        diagnostics: dict[str, Any] = {
            "plan_count": 0,
            "executed_count": 0,
            "succeeded_count": 0,
            "degraded": False,
            "errors": [],
        }
        if self._client is None or not self._client.configured:
            diagnostics["degraded"] = True
            diagnostics["reason"] = "CLIENT_UNCONFIGURED"
            return PrefetchOutcome(snapshots=[], diagnostics=diagnostics)

        plans = build_prefetch_plans(program_context, query_time_range)
        diagnostics["plan_count"] = len(plans)
        if not plans:
            # Nothing to ground on (empty ProgramContext / missing time range).
            diagnostics["degraded"] = True
            diagnostics["reason"] = "NO_PLANS"
            return PrefetchOutcome(snapshots=[], diagnostics=diagnostics)

        snapshots: list[StructuredSnapshotResult] = []
        for plan in plans:
            diagnostics["executed_count"] += 1
            try:
                response = self._client.query(plan.scenario_key, plan.params)
            except Exception as exc:  # noqa: BLE001 — degrade, never abort
                diagnostics["errors"].append(
                    {
                        "scenario_key": plan.scenario_key,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue
            if response is None:
                continue
            snapshot = build_prefetch_snapshot(plan, response, job_id=job_id)
            if snapshot is not None:
                snapshots.append(snapshot)
                diagnostics["succeeded_count"] += 1

        if not snapshots:
            diagnostics["degraded"] = True
            diagnostics["reason"] = "ALL_QUERIES_FAILED"
        return PrefetchOutcome(snapshots=snapshots, diagnostics=diagnostics)


class FakeStructuredPrefetchClient:
    """Provider-free, deterministic :class:`StructuredPrefetchClient` for tests.

    ``responder(scenario_key, params) -> StructuredQueryResponse | None`` decides
    per-plan whether a query "succeeds" (returns rows), is unavailable (returns
    ``None``), or raises (to exercise the selector's degrade-on-error path).
    ``configured`` defaults to ``True`` so the selector exercises the execute
    path; set ``False`` to drive the CLIENT_UNCONFIGURED degradation.
    """

    def __init__(
        self,
        responder: Callable[[str, dict[str, Any]], StructuredQueryResponse | None]
        | None = None,
        *,
        configured: bool = True,
    ) -> None:
        self._configured = configured
        self._responder: Callable[
            [str, dict[str, Any]], StructuredQueryResponse | None
        ] = responder or (lambda _key, _params: None)

    @property
    def configured(self) -> bool:
        return self._configured

    def query(
        self,
        scenario_key: str,
        params: dict[str, Any],
    ) -> StructuredQueryResponse | None:
        return self._responder(scenario_key, params)
