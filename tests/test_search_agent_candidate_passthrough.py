"""HypoArgus mode exports ranked candidates without invoking a V12 Judge."""

from __future__ import annotations

import asyncio
from datetime import datetime

from search_agent.evidence_retrieval.claim_logic import AtomicClaim, ClaimLogicOperator
from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
from search_agent.evidence_retrieval.dependencies import EvidenceRetrievalDependencies
from search_agent.evidence_retrieval.flows.parallel_sources_flow import ParallelSourcesFlow
from search_agent.evidence_retrieval.metrics import TaskMetricsCollector
from search_agent.evidence_retrieval.output_adapter import build_public_output
from search_agent.evidence_retrieval.public_contracts import (
    ParagraphInput,
    SearchAgentInputState,
)
from search_agent.evidence_retrieval.schemas import (
    EvidenceCandidate,
    ForwardItem,
    LineType,
    QueryItem,
    RetrievalGoal,
    RetrievalTask,
    SourceRef,
    SourceType,
    ToolUsage,
)
from search_agent.evidence_retrieval.tracing import SafeTraceEmitter

from agents.retrieval.contract import map_citations
from domain import Argument, ArgumentType, ParagraphRecord, SessionContext, TimeRange
from infra.llm_adapters import _build_judgment_prompt
from infra.retrieval import RetrievalKind


async def test_trace_proxy_keeps_search_events_under_explicit_parent() -> None:
    """A non-Langfuse wrapper must not turn Search spans into root traces."""

    class Recorder:
        def __init__(self) -> None:
            self.starts: list[dict[str, object]] = []
            self.ends: list[dict[str, object]] = []
            self._runs: dict[object, object] = {}

        def on_chain_start(self, _serialized, _inputs, **kwargs):
            self.starts.append(dict(kwargs))

        def on_chain_end(self, _outputs, **kwargs):
            self.ends.append(dict(kwargs))

    class Proxy:
        # Deliberately lives in this test module, like the production counting
        # proxy lives in api_layer.langfuse_wrap.
        def __init__(self, target) -> None:
            self.target = target

        def __getattr__(self, name):
            return getattr(self.target, name)

    recorder = Recorder()
    trace = SafeTraceEmitter(
        EvidenceRetrievalConfig(),
        callbacks=[Proxy(recorder)],
    )
    parent_id = "12345678-1234-5678-1234-567812345678"
    trace.bind_parent("request-parented", {"parent_run_id": parent_id})

    await trace.emit(
        "planner.completed",
        {"request_id": "request-parented", "task_id": "task-1"},
    )

    assert len(recorder.starts) == 2
    assert str(recorder.starts[0]["parent_run_id"]) == parent_id
    assert recorder.starts[1]["parent_run_id"] == recorder.starts[0]["run_id"]


async def test_candidate_passthrough_skips_judge_and_reaches_judgment_prompt() -> None:
    class ForbiddenJudge:
        uses_llm = False

        def __init__(self) -> None:
            self.calls = 0

        async def judge_many(self, groups):
            self.calls += 1
            raise AssertionError(f"Judge must not run in candidate_passthrough: {groups}")

    forbidden_judge = ForbiddenJudge()
    config = EvidenceRetrievalConfig(
        evidence_output_mode="candidate_passthrough",
        shadow_mode=False,
    )
    dependencies = EvidenceRetrievalDependencies(
        web_search=object(),
        web_fetcher=object(),
        kb_client=object(),
        structured_client=object(),
        judge=object(),
        batch_judge=forbidden_judge,
    )
    trace = SafeTraceEmitter(config)
    flow = ParallelSourcesFlow(config, dependencies, trace)
    task = RetrievalTask(
        task_id="request-1:task:1",
        request_id="request-1",
        document_id="document-1",
        user_id="user-1",
        paragraph_id="paragraph-1",
        line_type=LineType.FORWARD,
        node_id="node-1",
        item_id="node-1",
        target_text="远程办公是否提高研发团队交付效率",
        paragraph_text="远程办公显著提高了研发团队交付效率。",
        retrieval_goal=RetrievalGoal.VERIFY_ORIGINAL,
        atomic_claims=[
            AtomicClaim(
                claim_id="claim-1",
                subject="远程办公",
                source_text_span="远程办公提高研发团队交付效率",
            )
        ],
        claim_logic_operator=ClaimLogicOperator.SINGLE,
    )
    candidates = [
        EvidenceCandidate(
            candidate_id="web-1",
            task_id=task.task_id,
            source_type=SourceType.WEB,
            source_name="example.org",
            source_ref=SourceRef(
                url="https://example.org/remote-work",
                query_id="query-web-1",
            ),
            title="Remote work delivery study",
            content="一项公开研究记录了远程办公期间研发团队交付周期的变化。",
            initial_score=0.8,
        ),
        EvidenceCandidate(
            candidate_id="kb-1",
            task_id=task.task_id,
            source_type=SourceType.KNOWLEDGE_BASE,
            source_name="bisheng_vector_retrieve",
            source_ref=SourceRef(
                knowledge_id="knowledge-1",
                file_id="file-1",
                chunk_id="chunk-7",
                query_id="query-kb-1",
            ),
            title="内部研发效能报告",
            content="内部报告汇总了远程办公前后代码审查和交付周期数据。",
            initial_score=0.7,
        ),
    ]
    task_metrics = TaskMetricsCollector(flow.collector, task.task_id)
    task_span = await trace.start_span(
        "task.forward",
        {"request_id": task.request_id, "task_id": task.task_id},
    )
    results = await flow._passthrough_direction([
        (
            task,
            QueryItem(query_id="query-1", query=task.target_text),
            candidates,
            [],
            ToolUsage(),
            True,
            "unavailable",
            task_metrics,
            task_span,
        )
    ])

    assert forbidden_judge.calls == 0
    assert len(results) == 1
    assert len(results[0].evidence_items) == 2
    assert results[0].verification.verdict.value == "INCONCLUSIVE"
    assert all(
        item.metadata["retrieval_candidate_passthrough"] is True
        for item in results[0].evidence_items
    )
    assert all(item.judge_confidence == 0.0 for item in results[0].evidence_items)

    public_input = SearchAgentInputState(
        request_id="request-1",
        document_id="document-1",
        user_id="user-1",
        paragraph=ParagraphInput(
            paragraph_id="paragraph-1",
            paragraph_text=task.paragraph_text,
            forward_items=[
                ForwardItem(item_id="node-1", target_text=task.target_text)
            ],
        ),
    )
    output = build_public_output(
        public_input,
        {
            "paragraph_results": [{
                "paragraph_id": "paragraph-1",
                "results": [results[0].model_dump(mode="json")],
            }],
            "flow_metrics": flow.metrics,
        },
        config,
    )

    assert output.results[0].verdict == "INCONCLUSIVE"
    assert len(output.citations) == 2
    assert all(citation.relation == "SUPPLEMENT" for citation in output.citations)
    assert all(citation.judgment.confidence == 0.0 for citation in output.citations)
    assert all(not citation.judgment.supported_claim_ids for citation in output.citations)
    assert all(not citation.judgment.refuted_claim_ids for citation in output.citations)

    citations = map_citations(output)
    assert set(citations) == {"node-1"}
    assert {source.kind for source in citations["node-1"]} == {
        RetrievalKind.NETWORK,
        RetrievalKind.KNOWLEDGE_BASE,
    }
    assert {source.locator for source in citations["node-1"]} == {
        "https://example.org/remote-work",
        "kb://knowledge-1/file-1/chunk-7",
    }

    prompt = _build_judgment_prompt(
        [Argument(argument_id="node-1", argument_type=ArgumentType.MAIN_CLAIM)],
        {},
        citations,
        [ParagraphRecord(
            paragraph_id="paragraph-1",
            original_content=task.paragraph_text,
            argument_tree_ids=["node-1"],
        )],
        SessionContext(current_time=datetime(2026, 7, 16)),
        TimeRange(),
    )
    for source in citations["node-1"]:
        assert f"citation_id={source.source_id}" in prompt
        assert source.snippet in prompt
        assert source.locator in prompt


def test_runtime_can_disable_both_llm_capabilities_explicitly(monkeypatch) -> None:
    import search_agent.tracing as tracing
    from search_agent.api import SearchAgentRuntime
    from search_agent.evidence_retrieval.providers.openai_compatible_chat import (
        OpenAICompatibleChatClient,
    )

    llm_calls = 0

    def forbidden_llm(**kwargs):
        nonlocal llm_calls
        llm_calls += 1
        raise AssertionError(f"SearchAgent LLM must not be constructed: {kwargs}")

    monkeypatch.setattr(OpenAICompatibleChatClient, "from_env", forbidden_llm)
    monkeypatch.setattr(tracing, "get_langfuse_callback", lambda: None)

    runtime = SearchAgentRuntime.from_env(
        structured_intent_llm_enabled=False,
        evidence_judge_llm_enabled=False,
        evidence_output_mode="candidate_passthrough",
    )

    assert llm_calls == 0
    assert runtime._config.evidence_output_mode == "candidate_passthrough"
    asyncio.run(runtime.aclose())
