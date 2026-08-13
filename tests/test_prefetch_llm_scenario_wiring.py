"""structured_prefetch LLM scenario 选择接线测试（issue #32）。

锁定四件事：

1. **拓扑**：manifest 中 ``document_summarize`` 挂在 ``hitl1`` 之后，
   ``structured_prefetch`` 依赖 ``document_summarize``，``paragraph_planner`` 单父依赖
   ``structured_prefetch``（langgraph 对不同深度的多父节点会重复执行，单父链是
   有意的 barrier 设计）；issue #34 算术权责倒置后 ``internal_arithmetic_check``
   移到 ``paragraph_planner`` **之后**，``batch_prepare`` 依赖
   ``internal_arithmetic_check``。
2. **selector LLM 路径与降级**：注入 selector LLM 且 ``document_summary`` 非空时走
   :func:`build_prefetch_plans_with_llm`；LLM 异常 / 幻觉 key / 空结果降级规则式
   :func:`build_prefetch_plans`，记 diagnostics 不抛错；未注入时行为与上线前一致。
3. **端到端时序**：stub 流水线中 ``structured_prefetch`` 真实读到
   ``document_summarize`` 写入的 ``document_summary``（拓扑重排后的 channel 时序）。
4. **生产装配**：``server._real_agents`` 的 prefetch 闭包绑定 selector LLM。
"""

from __future__ import annotations

import functools
from typing import Any

import pytest
from search_agent.evidence_retrieval.structured.contracts import StructuredQueryResponse

from agents import assembly
from agents.assembly import MANIFEST, create_stub_agents
from agents.prefetch import (
    FakeStructuredPrefetchClient,
    StructuredPrefetchSelector,
)
from domain import (
    DEFAULT_QUERY_TIME_RANGE,
    DEFAULT_SESSION_CONTEXT,
    PREFETCH_SCENARIO_COUNT_MAX,
    PREFETCH_SCENARIO_COUNT_MIN,
    ProgramContext,
)
from runtime.orchestrator import Orchestrator

# --------------------------------------------------------------------------- #
# Fakes / fixtures
# --------------------------------------------------------------------------- #


def _always_respond(_key: str, _params: dict) -> StructuredQueryResponse:
    return StructuredQueryResponse(
        rows=[{"major_name": "计算机", "salary": 5000}],
        columns=["major_name", "salary"],
        row_count=1,
    )


def _full_context() -> ProgramContext:
    return ProgramContext(
        major_name="计算机",
        employment_region="湖北",
        enrollment_year=2020,
    )


class _FakeScenarioSelectorLlm:
    """实现 ``ScenarioSelectorLlmClient`` 协议的 fake：返回固定 key 或抛错。"""

    def __init__(
        self, selected_keys: list[str] | None = None, *, raises: bool = False
    ) -> None:
        self._selected_keys = selected_keys or []
        self._raises = raises

    def __call__(
        self,
        document_summary: str,
        program_context_summary: str,
        query_time_range_summary: str,
        scenario_catalog: str,
        min_count: int = PREFETCH_SCENARIO_COUNT_MIN,
        max_count: int = PREFETCH_SCENARIO_COUNT_MAX,
    ) -> list[str]:
        if self._raises:
            raise RuntimeError("LLM 服务不可用")
        return self._selected_keys


# --------------------------------------------------------------------------- #
# 1. 拓扑
# --------------------------------------------------------------------------- #


def _entry(name: str) -> Any:
    return next(e for e in MANIFEST if e.name == name)


def test_manifest_topology_prefetch_after_summarize_before_planner() -> None:
    """issue #34：hitl1 → summarize → prefetch → planner → arithmetic → batch_prepare。"""

    assert _entry("document_summarize").deps == ("hitl1",)
    assert _entry("structured_prefetch").deps == ("document_summarize",)
    # 单父依赖：prefetch 传递覆盖 summarize 的输出，planner 恰好执行一次
    assert _entry("paragraph_planner").deps == ("structured_prefetch",)
    # 算术权责倒置（issue #34）：arithmetic 裁决 planner 上报的疑似声明，移到 planner 之后
    assert _entry("internal_arithmetic_check").deps == ("paragraph_planner",)
    assert _entry("batch_prepare").deps == ("internal_arithmetic_check",)


# --------------------------------------------------------------------------- #
# 2. selector LLM 路径与降级
# --------------------------------------------------------------------------- #


def test_selector_with_llm_uses_llm_plans() -> None:
    """注入 selector LLM + 非空摘要 → LLM 选中的 scenario 驱动计划。"""

    selector = StructuredPrefetchSelector(
        FakeStructuredPrefetchClient(_always_respond),
        scenario_selector_llm=_FakeScenarioSelectorLlm(["scenario_4"]),
    )
    outcome = selector.select(
        _full_context(),
        DEFAULT_QUERY_TIME_RANGE,
        job_id="job-1",
        document_summary="计算机专业人才培养方案",
    )

    assert outcome.diagnostics["plan_source"] == "llm"
    assert outcome.diagnostics["plan_count"] == 1
    assert outcome.diagnostics["succeeded_count"] == 1
    assert len(outcome.snapshots) == 1
    assert outcome.snapshots[0].scenario_key == "scenario_4"


def test_selector_llm_error_falls_back_to_rule_plans(caplog: pytest.LogCaptureFixture) -> None:
    """LLM 调用异常 → 降级规则式 3 场景，记 diagnostics + warning，不抛错。"""

    selector = StructuredPrefetchSelector(
        FakeStructuredPrefetchClient(_always_respond),
        scenario_selector_llm=_FakeScenarioSelectorLlm(raises=True),
    )
    with caplog.at_level("WARNING"):
        outcome = selector.select(
            _full_context(),
            DEFAULT_QUERY_TIME_RANGE,
            job_id="job-1",
            document_summary="计算机专业人才培养方案",
        )

    assert outcome.diagnostics["plan_source"] == "rule"
    assert "llm_selection_error" in outcome.diagnostics
    assert outcome.diagnostics["plan_count"] == 3
    assert len(outcome.snapshots) == 3
    assert any("降级为规则式计划" in r.message for r in caplog.records)


def test_selector_hallucinated_keys_fall_back_to_rule_plans(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """LLM 返回幻觉 scenario_key → 选择层 ValueError → 降级规则式，不抛错。"""

    selector = StructuredPrefetchSelector(
        FakeStructuredPrefetchClient(_always_respond),
        scenario_selector_llm=_FakeScenarioSelectorLlm(["scenario_4", "scenario_99"]),
    )
    with caplog.at_level("WARNING"):
        outcome = selector.select(
            _full_context(),
            DEFAULT_QUERY_TIME_RANGE,
            job_id="job-1",
            document_summary="计算机专业人才培养方案",
        )

    assert outcome.diagnostics["plan_source"] == "rule"
    assert "llm_selection_error" in outcome.diagnostics
    assert outcome.diagnostics["plan_count"] == 3
    assert any("降级为规则式计划" in r.message for r in caplog.records)


def test_selector_without_llm_keeps_rule_based_behavior() -> None:
    """未注入 selector LLM（离线/桩路径）→ 规则式计划，行为与上线前一致。"""

    selector = StructuredPrefetchSelector(FakeStructuredPrefetchClient(_always_respond))
    outcome = selector.select(
        _full_context(),
        DEFAULT_QUERY_TIME_RANGE,
        job_id="job-1",
        document_summary="计算机专业人才培养方案",
    )

    assert outcome.diagnostics["plan_source"] == "rule"
    assert outcome.diagnostics["plan_count"] == 3
    assert len(outcome.snapshots) == 3


def test_selector_with_llm_but_empty_summary_uses_rule_plans() -> None:
    """注入了 LLM 但摘要为空（摘要节点降级失败）→ 规则式降级，不调 LLM。"""

    selector = StructuredPrefetchSelector(
        FakeStructuredPrefetchClient(_always_respond),
        scenario_selector_llm=_FakeScenarioSelectorLlm(raises=True),  # 被调即炸
    )
    outcome = selector.select(
        _full_context(),
        DEFAULT_QUERY_TIME_RANGE,
        job_id="job-1",
        document_summary="",
    )

    assert outcome.diagnostics["plan_source"] == "rule"
    assert outcome.diagnostics["plan_count"] == 3


# --------------------------------------------------------------------------- #
# 3. 端到端时序：prefetch 真实读到 summarize 写入的 document_summary
# --------------------------------------------------------------------------- #

_DOC = (
    "# 培养方案修订稿\n"
    "\n"
    "前言：本次修订聚焦培养目标与课程设置。\n"
    "\n"
    "## 一、培养目标\n"
    "\n"
    "本专业培养具备扎实理论基础与实践能力的复合型人才。\n"
)


def test_pipeline_prefetch_consumes_document_summary() -> None:
    """完整 stub 流水线：prefetch 收到的摘要恰为 summarize 节点的输出（时序证据）。"""

    captured: dict[str, Any] = {}
    agents = create_stub_agents()
    stub_prefetch = agents.structured_prefetch

    def capturing_prefetch(
        program_context: Any,
        query_time_range: Any,
        job_id: str,
        document_summary: str,
    ) -> Any:
        captured["document_summary"] = document_summary
        return stub_prefetch(program_context, query_time_range, job_id, document_summary)

    agents.structured_prefetch = capturing_prefetch  # type: ignore[assignment]

    state = Orchestrator(agents=agents).graph.invoke(
        {
            "original_doc": _DOC.encode("utf-8"),
            "session_context": DEFAULT_SESSION_CONTEXT,
        }
    )

    # summarize 桩产占位文本；prefetch 读到同一值 → prefetch 在 summarize 之后执行
    assert captured["document_summary"] == "[文档摘要占位]"
    assert state["document_summary"] == "[文档摘要占位]"
    # 无并发写冲突 / 节点重复执行产生的错误
    assert state["errors"] == []


# --------------------------------------------------------------------------- #
# 4. 生产装配：server._real_agents 绑定 selector LLM
# --------------------------------------------------------------------------- #


def test_spine_real_agents_wires_scenario_selector_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    from api_layer import server
    from infra.llm_adapters import QwenScenarioSelectorLlmClient

    monkeypatch.setattr(server, "build_node_chat_model", lambda node: object())

    agents = server._real_agents()

    prefetch = agents.structured_prefetch
    assert isinstance(prefetch, functools.partial)
    assert prefetch.func is assembly._structured_prefetch_fn
    assert isinstance(
        prefetch.keywords.get("scenario_selector_llm"), QwenScenarioSelectorLlmClient
    )
