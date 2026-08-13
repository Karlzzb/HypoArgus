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
- **Optional LLM scenario selection.** When a scenario-selector LLM client and a
  non-empty ``document_summary`` are provided, plans come from
  :func:`build_prefetch_plans_with_llm` (LLM picks 3-5 of the 18 scenarios);
  any LLM failure or empty result falls back to the deterministic rule-based
  :func:`build_prefetch_plans`. Without the LLM client the selector behaves
  exactly as the original deterministic design.
- **Job-scoped, in-memory.** Prefetch snapshots carry ``paragraph_id=""`` and
  ``redis_key=""`` so the final result projector (which requires both non-empty)
  keeps them out of the public per-paragraph snapshot DTO. They live only as
  grounding anchors for the hypothesis prompt + ``valid_grounding_ids``.

Provider-free: the network is behind the :class:`StructuredPrefetchClient` seam,
so the selector and its helpers are unit-testable with a fake client.
"""

from __future__ import annotations

import logging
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

from domain import (
    PREFETCH_SCENARIO_COUNT_MAX,
    PREFETCH_SCENARIO_COUNT_MIN,
    ProgramContext,
    TimeRange,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from agents.prefetch.scenario_selector_contract import ScenarioSelectorLlmClient

    # ``StructuredSnapshotResult`` is the canonical snapshot DTO. It lives in
    # the API layer, which (via graph_view → agents.assembly) imports
    # ``agents.prefetch``; importing it at module load here would form a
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
    "build_prefetch_plans_with_llm",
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


def build_prefetch_plans_with_llm(
    document_summary: str,
    program_context: ProgramContext | None,
    query_time_range: TimeRange | None,
    llm_client: ScenarioSelectorLlmClient,
    min_count: int = PREFETCH_SCENARIO_COUNT_MIN,
    max_count: int = PREFETCH_SCENARIO_COUNT_MAX,
) -> list[PrefetchPlan]:
    """使用 LLM 从 18 个 scenario 中智能选择最相关的，并构建 prefetch plans（issue #23）。

    Args:
        document_summary: 文档摘要（150-250 字）
        program_context: 程序上下文（major_name / employment_region / enrollment_year）
        query_time_range: 查询时间范围（start / end / rationale）
        llm_client: LLM 客约
        min_count: 最少选择数量（默认 3）
        max_count: 最多选择数量（默认 5）

    Returns:
        PrefetchPlan 列表（3-5 个），每个 plan 包含 scenario_key 和参数绑定

    Raises:
        ValueError: document_summary 为空或 LLM 返回无效结果
    """
    # 导入 scenario_selector（避免循环导入，在函数内 lazy import）
    from agents.prefetch.scenario_selector import select_scenarios_with_llm

    # 1. LLM 选择 scenario_key 列表
    selected_keys = select_scenarios_with_llm(
        document_summary=document_summary,
        program_context=program_context,
        query_time_range=query_time_range,
        llm_client=llm_client,
        min_count=min_count,
        max_count=max_count,
    )

    # 2. 为每个 scenario_key 构建参数
    templates = load_scenario_templates()
    plans: list[PrefetchPlan] = []

    major = (program_context.major_name or "").strip() or None if program_context else None
    region = (program_context.employment_region or "").strip() or None if program_context else None
    year = program_context.enrollment_year if program_context else None
    start_date = _date_str(query_time_range.start) if query_time_range else None
    end_date = _date_str(query_time_range.end) if query_time_range else None

    # 3. 对每个选中的 scenario，尝试绑定参数（满足 required 约束）
    for scenario_key in selected_keys:
        params = _build_params_for_scenario(
            scenario_key=scenario_key,
            major=major,
            region=region,
            year=year,
            start_date=start_date,
            end_date=end_date,
        )
        # _plan_if_satisfied 检查 required 参数是否都存在
        plan = _plan_if_satisfied(templates, scenario_key, params)
        if plan is not None:
            plans.append(plan)

    return plans


def _build_params_for_scenario(
    scenario_key: str,
    major: str | None,
    region: str | None,
    year: int | None,
    start_date: str | None,
    end_date: str | None,
) -> dict[str, Any]:
    """根据 scenario_key 构建参数字典（issue #23）。

    Args:
        scenario_key: scenario 标识（如 "scenario_4"）
        major: 专业名称
        region: 就业地区
        year: 入学年份
        start_date: 查询起始日期（YYYY-MM-DD）
        end_date: 查询结束日期（YYYY-MM-DD）

    Returns:
        参数字典（如 {"major_name": "计算机", "start_year": "2020级", "end_year": "2020级"}）
    """
    params: dict[str, Any] = {}

    # scenario_4: 各专业毕业生实习薪资质量评估
    if scenario_key == "scenario_4":
        if major:
            params["major_name"] = major
        if year is not None:
            params["start_year"] = _grade(year)
            params["end_year"] = _grade(year)

    # scenario_15: 专业对口岗位薪资排行榜
    elif scenario_key == "scenario_15":
        if major:
            params["major_name"] = major
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date

    # scenario_5: 某专业对口岗位近N个月招聘趋势
    elif scenario_key == "scenario_5":
        if major:
            params["major_name"] = major
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date

    # scenario_8: 区域产业人才需求热力图
    elif scenario_key == "scenario_8":
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        if region:
            params["province"] = region

    # scenario_9: 区域行业薪资热力指数
    elif scenario_key == "scenario_9":
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date
        if region:
            params["province"] = region

    # scenario_18: 区域岗位薪资排名
    elif scenario_key == "scenario_18":
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date

    # scenario_10: 查询某专业学生实习岗位分布
    elif scenario_key == "scenario_10":
        if major:
            params["major_name"] = major

    # scenario_13: 企业实习合作规模分布
    elif scenario_key == "scenario_13":
        if major:
            params["major_name"] = major

    # scenario_17: 企业类型与实习生分布
    elif scenario_key == "scenario_17":
        if major:
            params["major_name"] = major

    # scenario_11: 按学年统计某专业下的学生人数
    elif scenario_key == "scenario_11":
        if major:
            params["major_name"] = major
        if year is not None:
            # scenario_11 需要 start_year/end_year 为纯数字字符串（如 "2020"）
            params["start_year"] = str(year)
            params["end_year"] = str(year)

    # scenario_16: 实习报告提交率分析
    elif scenario_key == "scenario_16":
        if major:
            params["major_name"] = major
        if year is not None:
            params["start_year"] = _grade(year)
            params["end_year"] = _grade(year)

    # scenario_14: 行业月度岗位发布趋势
    elif scenario_key == "scenario_14":
        if start_date:
            params["start_date"] = start_date
        if end_date:
            params["end_date"] = end_date

    # scenario_1: 校企合作企业资质背景审查（无必需参数）
    elif scenario_key == "scenario_1":
        pass  # 无必需参数

    # scenario_3: 高新技术企业与其他企业实习薪资差异分析（无必需参数）
    elif scenario_key == "scenario_3":
        pass  # 无必需参数

    # scenario_12: 学生生源地与实习城市分布及就业基地指导（无必需参数）
    elif scenario_key == "scenario_12":
        pass  # 无必需参数

    # scenario_2/6/7 需要 enterprise_name/school_id/position_name，ProgramContext 无法提供
    # 这些 scenario 会在 _plan_if_satisfied 时因缺少 required 参数而被过滤

    return params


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

    Because the never-raise contract conflates timeout / query error /
    unconfigured into a bare ``None``, implementations MAY expose an optional
    ``last_error: str | None`` attribute carrying the most recent swallowed
    failure detail; the selector reads it via ``getattr`` when recording
    per-query diagnostics, so clients without the attribute stay compatible.
    """

    @property
    def configured(self) -> bool: ...

    def query(
        self,
        scenario_key: str,
        params: dict[str, Any],
    ) -> StructuredQueryResponse | None: ...


class StructuredPrefetchSelector:
    """Run prefetch plans against a client seam; never raises.

    Constructed with a :class:`StructuredPrefetchClient` (or ``None`` for the
    stub path) and optionally a scenario-selector LLM client. :meth:`select`
    builds plans — LLM-driven via :func:`build_prefetch_plans_with_llm` when a
    selector LLM and a non-empty ``document_summary`` are available, otherwise
    deterministic via :func:`build_prefetch_plans` — executes each via the
    client, and collects :class:`StructuredSnapshotResult` anchors. Any failure
    (unconfigured client, LLM selection error, query error, template gone)
    degrades to the rule-based path or skips that plan; the overall outcome is
    empty grounding on full degradation — never an exception, never blocking
    hypothesis generation.
    """

    def __init__(
        self,
        client: StructuredPrefetchClient | None,
        scenario_selector_llm: ScenarioSelectorLlmClient | None = None,
    ) -> None:
        self._client = client
        self._scenario_selector_llm = scenario_selector_llm

    def _build_plans(
        self,
        document_summary: str,
        program_context: ProgramContext | None,
        query_time_range: TimeRange | None,
        diagnostics: dict[str, Any],
    ) -> list[PrefetchPlan]:
        """Pick LLM-driven plans when possible; fall back to rule-based plans."""
        if self._scenario_selector_llm is not None and document_summary.strip():
            try:
                plans = build_prefetch_plans_with_llm(
                    document_summary,
                    program_context,
                    query_time_range,
                    self._scenario_selector_llm,
                )
            except Exception as exc:  # noqa: BLE001 — degrade, never abort
                logger.warning(
                    "LLM scenario 选择失败，降级为规则式计划: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                diagnostics["llm_selection_error"] = f"{type(exc).__name__}: {exc}"
            else:
                if plans:
                    diagnostics["plan_source"] = "llm"
                    # 记录 LLM 实际选中的 scenario，便于排查 plan_source="llm" 的运行。
                    diagnostics["llm_selected_scenarios"] = [
                        plan.scenario_key for plan in plans
                    ]
                    return plans
                logger.warning("LLM scenario 选择返回空计划，降级为规则式计划")
                diagnostics["llm_selection_empty"] = True
        diagnostics["plan_source"] = "rule"
        return build_prefetch_plans(program_context, query_time_range)

    def select(
        self,
        program_context: ProgramContext | None,
        query_time_range: TimeRange | None,
        *,
        job_id: str,
        document_summary: str = "",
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

        plans = self._build_plans(
            document_summary, program_context, query_time_range, diagnostics
        )
        diagnostics["plan_count"] = len(plans)
        if not plans:
            # Nothing to ground on (empty ProgramContext / missing time range).
            diagnostics["degraded"] = True
            diagnostics["reason"] = "NO_PLANS"
            return PrefetchOutcome(snapshots=[], diagnostics=diagnostics)

        # 记录本次尝试的 scenario keys（llm / rule 两种 plan 来源都覆盖），
        # 便于全失败时定位是哪些 scenario 失败。
        diagnostics["attempted_scenarios"] = [plan.scenario_key for plan in plans]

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
                # never-raise 契约下客户端以 None 表面失败（超时/查询异常），
                # 必须记录 per-query 失败详情，否则全失败时 errors 为空（issue #21）。
                diagnostics["errors"].append(
                    {
                        "scenario_key": plan.scenario_key,
                        "error": self._client_failure_detail(),
                    }
                )
                continue
            snapshot = build_prefetch_snapshot(plan, response, job_id=job_id)
            if snapshot is not None:
                snapshots.append(snapshot)
                diagnostics["succeeded_count"] += 1

        if not snapshots:
            diagnostics["degraded"] = True
            diagnostics["reason"] = "ALL_QUERIES_FAILED"
        return PrefetchOutcome(snapshots=snapshots, diagnostics=diagnostics)

    def _client_failure_detail(self) -> str:
        """取出客户端 never-raise 契约下静默吞掉的最近一次失败原因。

        客户端可选暴露 ``last_error`` 属性（真实 Doris 适配器会记录
        STRUCTURED_TIMEOUT / STRUCTURED_QUERY_ERROR 等错误码）；没有该属性的
        fake 客户端退回到通用描述，保持向后兼容。
        """

        detail = getattr(self._client, "last_error", None)
        if isinstance(detail, str) and detail:
            return detail
        return "QUERY_FAILED: 客户端静默失败（超时或查询异常，详见 retrieval worker 日志）"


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
