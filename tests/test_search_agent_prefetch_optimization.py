"""SearchAgent phase-1 capability split and Structured prefetch regression tests."""

from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager
from types import SimpleNamespace
from typing import Any

import httpx
import pytest


class _SharedLlm:
    def __init__(self) -> None:
        self.close_count = 0

    def bind_tools(self, *args: Any, **kwargs: Any) -> Any:
        return self

    async def aclose(self) -> None:
        self.close_count += 1


def _patch_runtime_llm(monkeypatch: pytest.MonkeyPatch) -> tuple[_SharedLlm, list[_SharedLlm]]:
    import search_agent.tracing as tracing
    from search_agent.evidence_retrieval.providers.openai_compatible_chat import (
        OpenAICompatibleChatClient,
    )

    shared = _SharedLlm()
    created: list[_SharedLlm] = []

    def build(**kwargs: Any) -> _SharedLlm:
        del kwargs
        created.append(shared)
        return shared

    monkeypatch.setattr(OpenAICompatibleChatClient, "from_env", build)
    monkeypatch.setattr(tracing, "get_langfuse_callback", lambda: None)
    return shared, created


@pytest.mark.parametrize(
    ("intent_enabled", "judge_enabled"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_runtime_capability_matrix_uses_at_most_one_shared_llm(
    monkeypatch: pytest.MonkeyPatch,
    intent_enabled: bool,
    judge_enabled: bool,
) -> None:
    from search_agent.api import SearchAgentRuntime
    from search_agent.evidence_retrieval.evidence_judge import (
        DeterministicEvidenceJudge,
        SingleJudgeBatchAdapter,
        StructuredLLMBatchEvidenceJudge,
    )

    shared, created = _patch_runtime_llm(monkeypatch)
    runtime = SearchAgentRuntime.from_env(
        structured_intent_llm_enabled=intent_enabled,
        evidence_judge_llm_enabled=judge_enabled,
    )
    deps = runtime._dependencies

    assert len(created) == int(intent_enabled or judge_enabled)
    assert deps.structured_intent_model is (shared if intent_enabled else None)
    if judge_enabled:
        assert isinstance(deps.batch_judge, StructuredLLMBatchEvidenceJudge)
        assert deps.batch_judge.model is shared
    else:
        assert isinstance(deps.judge, DeterministicEvidenceJudge)
        assert isinstance(deps.batch_judge, SingleJudgeBatchAdapter)
        assert deps.batch_judge.judge is deps.judge

    asyncio.run(runtime.aclose())
    assert shared.close_count == int(intent_enabled or judge_enabled)


def test_legacy_with_llm_switch_remains_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from search_agent.api import SearchAgentRuntime
    from search_agent.evidence_retrieval.evidence_judge import (
        SingleJudgeBatchAdapter,
        StructuredLLMBatchEvidenceJudge,
    )

    shared, created = _patch_runtime_llm(monkeypatch)
    disabled = SearchAgentRuntime.from_env(with_llm=False)
    assert disabled._dependencies.structured_intent_model is None
    assert isinstance(disabled._dependencies.batch_judge, SingleJudgeBatchAdapter)
    assert created == []

    enabled = SearchAgentRuntime.from_env(with_llm=True)
    assert enabled._dependencies.structured_intent_model is shared
    assert isinstance(enabled._dependencies.batch_judge, StructuredLLMBatchEvidenceJudge)
    assert created == [shared]

    asyncio.run(disabled.aclose())
    asyncio.run(enabled.aclose())


def test_environment_flags_are_used_only_when_arguments_are_unspecified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from search_agent.api import SearchAgentRuntime
    from search_agent.evidence_retrieval.evidence_judge import SingleJudgeBatchAdapter

    shared, created = _patch_runtime_llm(monkeypatch)
    monkeypatch.setenv("SEARCH_AGENT_STRUCTURED_INTENT_LLM_ENABLED", "true")
    monkeypatch.setenv("SEARCH_AGENT_EVIDENCE_JUDGE_LLM_ENABLED", "false")

    runtime = SearchAgentRuntime.from_env()
    assert runtime._dependencies.structured_intent_model is shared
    assert isinstance(runtime._dependencies.batch_judge, SingleJudgeBatchAdapter)
    assert created == [shared]
    asyncio.run(runtime.aclose())


def test_missing_llm_configuration_names_the_enabled_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import search_agent.tracing as tracing
    from search_agent.api import SearchAgentConfigurationError, SearchAgentRuntime
    from search_agent.evidence_retrieval.providers.openai_compatible_chat import (
        OpenAICompatibleChatClient,
    )

    monkeypatch.setattr(OpenAICompatibleChatClient, "from_env", lambda **kwargs: None)
    monkeypatch.setattr(tracing, "get_langfuse_callback", lambda: None)
    with pytest.raises(SearchAgentConfigurationError, match="Structured Intent"):
        SearchAgentRuntime.from_env(
            structured_intent_llm_enabled=True,
            evidence_judge_llm_enabled=False,
        )


async def test_hypoargus_lazy_runtime_uses_intent_llm_and_deterministic_judge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from search_agent.api import SearchAgentRuntime

    from agents.retrieval.agent import _LazySearchAgentRuntime

    calls: list[dict[str, Any]] = []

    class Runtime:
        async def ainvoke(self, payload: Any) -> dict[str, Any]:
            return {"payload": payload}

        async def aclose(self) -> None:
            return None

    def from_env(**kwargs: Any) -> Runtime:
        calls.append(kwargs)
        return Runtime()

    monkeypatch.setattr(SearchAgentRuntime, "from_env", from_env)
    lazy = _LazySearchAgentRuntime()
    assert await lazy.ainvoke({"request": 1}) == {"payload": {"request": 1}}
    assert await lazy.ainvoke({"request": 2}) == {"payload": {"request": 2}}
    assert calls == [{
        "structured_intent_llm_enabled": True,
        "evidence_judge_llm_enabled": False,
    }]


async def test_structured_intent_model_binds_required_function_tools() -> None:
    from langchain_core.messages import AIMessage
    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
    from search_agent.evidence_retrieval.structured.intent_agent import StructuredIntentAgent
    from search_agent.evidence_retrieval.structured.registry import (
        build_structured_tool_registry,
    )

    class Bound:
        async def ainvoke(self, prompt: str) -> AIMessage:
            assert "段落：公开市场事实" in prompt
            return AIMessage(
                content="",
                tool_calls=[{
                    "id": "call-1",
                    "name": "no_structured_query",
                    "args": {
                        "reason": "公开事实应走 Web",
                        "evaluated_task_ids": ["task-1"],
                    },
                    "type": "tool_call",
                }],
            )

    class Model:
        def __init__(self) -> None:
            self.tool_names: list[str] = []
            self.bind_kwargs: dict[str, Any] = {}

        def bind_tools(self, tools: list[Any], **kwargs: Any) -> Bound:
            self.tool_names = [tool.name for tool in tools]
            self.bind_kwargs = kwargs
            return Bound()

    model = Model()
    registry = build_structured_tool_registry(object())
    agent = StructuredIntentAgent(model, registry, EvidenceRetrievalConfig())
    task = SimpleNamespace(
        task_id="task-1",
        line_type=SimpleNamespace(value="forward"),
        target_text="公开市场事实",
        required_slots=[],
        atomic_claims=[],
        source_refs=[],
    )

    calls, warnings = await agent.select("公开市场事实", [task])

    assert len(model.tool_names) == 13
    assert "no_structured_query" in model.tool_names
    assert model.bind_kwargs == {"parallel_tool_calls": True, "tool_choice": "required"}
    assert [call.tool_name for call in calls] == ["no_structured_query"]
    assert warnings == []


def _client(
    transport: httpx.AsyncBaseTransport,
    *,
    success_ttl: float = 60.0,
    failure_ttl: float = 10.0,
):
    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
    from search_agent.evidence_retrieval.providers.structured_query import StructuredQueryClient

    config = EvidenceRetrievalConfig(
        structured_base_url="https://structured.test",
        structured_retry_count=0,
        structured_health_cache_ttl_seconds=success_ttl,
        structured_health_failure_cache_ttl_seconds=failure_ttl,
    )
    http = httpx.AsyncClient(base_url=config.structured_base_url, transport=transport)
    return StructuredQueryClient(config, client=http), http


async def test_health_cache_expiry_and_force_use_monotonic_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import search_agent.evidence_retrieval.providers.structured_query as structured_query

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        assert request.url.path == "/health"
        calls += 1
        return httpx.Response(200, json={"status": "ok"})

    now = [100.0]
    monkeypatch.setattr(structured_query, "_monotonic", lambda: now[0])
    client, http = _client(httpx.MockTransport(handler))
    try:
        first, first_meta = await client.healthy_with_meta()
        second, second_meta = await client.healthy_with_meta()
        now[0] = 161.0
        third, third_meta = await client.healthy_with_meta()
        fourth, fourth_meta = await client.healthy_with_meta(force=True)
    finally:
        await http.aclose()

    assert first is second is third is fourth is True
    assert calls == 3
    assert first_meta == {
        "cache_hit": False,
        "check_executed": True,
        "ttl_seconds": 60.0,
        "status": "healthy",
    }
    assert second_meta["cache_hit"] is True
    assert second_meta["check_executed"] is False
    assert third_meta["check_executed"] is True
    assert fourth_meta["check_executed"] is True


async def test_negative_health_cache_expires_and_service_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import search_agent.evidence_retrieval.providers.structured_query as structured_query

    statuses = iter(["down", "ok"])
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"status": next(statuses)})

    now = [50.0]
    monkeypatch.setattr(structured_query, "_monotonic", lambda: now[0])
    client, http = _client(httpx.MockTransport(handler))
    try:
        first, first_meta = await client.healthy_with_meta()
        cached = await client.healthy()
        now[0] = 61.0
        recovered, recovered_meta = await client.healthy_with_meta()
    finally:
        await http.aclose()

    assert first is cached is False
    assert first_meta["ttl_seconds"] == 10.0
    assert recovered is True
    assert recovered_meta["ttl_seconds"] == 60.0
    assert calls == 2


async def test_concurrent_health_checks_collapse_to_one_http_request() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return httpx.Response(200, json={"status": "healthy"})

    client, http = _client(httpx.MockTransport(handler))
    try:
        values = await asyncio.gather(*(client.healthy_with_meta() for _ in range(8)))
    finally:
        await http.aclose()

    assert calls == 1
    assert all(result is True for result, _ in values)
    assert sum(meta["check_executed"] for _, meta in values) == 1
    assert sum(meta["cache_hit"] for _, meta in values) == 7


async def test_structured_client_close_is_idempotent_without_initial_http_client() -> None:
    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
    from search_agent.evidence_retrieval.providers.structured_query import StructuredQueryClient

    client = StructuredQueryClient(EvidenceRetrievalConfig())
    await client.close()
    await client.close()


class _TraceSpan(AbstractAsyncContextManager[dict[str, Any]]):
    def __init__(
        self,
        trace: _RecordingTrace,
        name: str,
        metadata: dict[str, Any],
        kind: str = "span",
        options: dict[str, Any] | None = None,
    ) -> None:
        self.trace = trace
        self.name = name
        self.metadata = metadata
        self.kind = kind
        self.options = options or {}
        self.data: dict[str, Any] = {}

    async def __aenter__(self) -> dict[str, Any]:
        return self.data

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.trace.spans.append((self.name, dict(self.data.get("output", {}))))
        self.trace.observations.append(
            (self.kind, self.name, dict(self.metadata), dict(self.options))
        )


class _RecordingTrace:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs
        self.spans: list[tuple[str, dict[str, Any]]] = []
        self.observations: list[
            tuple[str, str, dict[str, Any], dict[str, Any]]
        ] = []

    def bind_parent(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def span(
        self,
        name: str,
        metadata: dict[str, Any],
        **options: Any,
    ) -> _TraceSpan:
        return _TraceSpan(self, name, metadata, "span", options)

    def generation(
        self,
        name: str,
        metadata: dict[str, Any],
        **options: Any,
    ) -> _TraceSpan:
        return _TraceSpan(self, name, metadata, "generation", options)

    async def emit(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    async def flush(self, *args: Any, **kwargs: Any) -> bool:
        del args, kwargs
        return True

    async def finish(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def external_trace_id(self, request_id: str) -> str:
        return request_id


async def test_prefetch_trace_metadata_and_scenario_cache_are_independent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import search_agent.evidence_retrieval.batch_graph as batch_graph
    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
    from search_agent.evidence_retrieval.providers.structured_query import StructuredScenario

    scenario = StructuredScenario(name="scenario_1")

    class StructuredClient:
        def __init__(self) -> None:
            self.calls = 0

        async def healthy_with_meta(self):
            self.calls += 1
            healthy = self.calls > 1
            return healthy, {
                "cache_hit": self.calls > 1,
                "check_executed": self.calls == 1,
                "ttl_seconds": 60.0 if healthy else 10.0,
                "status": "healthy" if healthy else "unhealthy",
            }

        async def detailed_scenarios(self):
            return {"scenario_1": scenario}

    class Flow:
        seen: list[tuple[bool, bool]] = []

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        async def run(
            self,
            tasks: list[Any],
            scenarios: dict[str, Any],
            *,
            structured_healthy: bool = True,
        ) -> tuple[list[Any], dict[str, Any]]:
            del tasks
            self.seen.append((structured_healthy, scenarios["scenario_1"].healthy))
            return [], {}

    traces: list[_RecordingTrace] = []

    def trace_factory(*args: Any, **kwargs: Any) -> _RecordingTrace:
        trace = _RecordingTrace(*args, **kwargs)
        traces.append(trace)
        return trace

    monkeypatch.setattr(batch_graph, "SafeTraceEmitter", trace_factory)
    monkeypatch.setattr(batch_graph, "ParallelSourcesFlow", Flow)
    dependencies = type(
        "Dependencies",
        (),
        {
            "structured_client": StructuredClient(),
            "web_search": object(),
            "kb_client": object(),
        },
    )()
    graph = batch_graph.build_evidence_retrieval_graph(
        EvidenceRetrievalConfig(),
        dependencies,
    )
    request = {
        "request_id": "req-1",
        "document_id": "doc-1",
        "user_id": "user-1",
        "paragraphs": [{"paragraph_id": "p1", "paragraph_text": "text"}],
    }

    await graph.ainvoke({"request": request})
    await graph.ainvoke({"request": request})

    assert scenario.healthy is True
    assert Flow.seen == [(False, True), (True, True)]
    prefetch = [output for name, output in traces[0].spans if name == "shared.prefetch"]
    assert len(prefetch) == 2
    required = {
        "structured_healthy",
        "structured_scenario_count",
        "structured_health_cache_hit",
        "structured_health_check_executed",
        "structured_health_cache_ttl_seconds",
        "structured_health_status",
    }
    assert required <= prefetch[0].keys()
    assert prefetch[0]["structured_health_check_executed"] is True
    assert prefetch[0]["structured_health_cache_hit"] is False
    assert prefetch[1]["structured_health_check_executed"] is False
    assert prefetch[1]["structured_health_cache_hit"] is True


@pytest.mark.parametrize(
    ("uses_llm", "expected_kind", "expected_metric"),
    [
        (False, "span", "deterministic_batch_evidence_judge"),
        (True, "generation", "llm_batch_evidence_judge"),
    ],
)
async def test_batch_judge_trace_type_matches_real_execution_mode(
    uses_llm: bool,
    expected_kind: str,
    expected_metric: str,
) -> None:
    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
    from search_agent.evidence_retrieval.flows.parallel_sources_flow import (
        ParallelSourcesFlow,
    )

    trace = _RecordingTrace()
    flow = object.__new__(ParallelSourcesFlow)
    flow.config = EvidenceRetrievalConfig(judge_model="qwen-turbo")
    flow.deps = SimpleNamespace(
        batch_judge=type("BatchJudge", (), {"uses_llm": uses_llm})()
    )
    flow.trace = trace
    flow.metrics = {
        "call_counts": {
            "llm_batch_evidence_judge": 0,
            "deterministic_batch_evidence_judge": 0,
        }
    }

    flow._record_batch_judge_call()
    async with flow._batch_judge_observation(
        "batch_judge.batch_1",
        {"request_id": "req-1", "candidate_count": 1},
        parent_run_id=None,
    ):
        pass

    assert flow.metrics["call_counts"][expected_metric] == 1
    other_metric = (
        "deterministic_batch_evidence_judge"
        if expected_metric == "llm_batch_evidence_judge"
        else "llm_batch_evidence_judge"
    )
    assert flow.metrics["call_counts"][other_metric] == 0
    kind, name, metadata, options = trace.observations[-1]
    assert kind == expected_kind
    assert name == "batch_judge.batch_1"
    if uses_llm:
        assert options["model"] == "qwen-turbo"
        assert "judge_mode" not in metadata
    else:
        assert "model" not in options
        assert metadata["judge_mode"] == "deterministic"
