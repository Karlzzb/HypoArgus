"""真实检索子智能体单调用测试：真调 ``real_retrieval``（V12 vendored 全网检索）。

属「单调用每个子智能体」类（与 ``test_real_llm_parse.py`` 同形）——不经编排层 ``run_real_pipeline``
也不经 ``_guarded``，直接驱动检索 seam：手构 ``argument_tree`` + ``hypotheses`` + ``paragraph_list``
+ ``session_context`` + ``query_time_range`` → ``real_retrieval(..., runtime=lazy_search_agent_runtime())``
经 daemon worker loop 同步桥接真实 V12 后端产 ``dict[str, list[Source]]``。

替换原 ``tests/test_real_retrieval_e2e.py``（后者跑整条 ``Orchestrator.graph.invoke`` 而非单调用——
违反「单调用每个子智能体」分类、且整条管线 ``_guarded`` 兜底掩盖检索 seam 真实异常）。

**关键**：``real_retrieval`` 自身**不**捕获异常（仅编排层 ``_guarded`` 兜底，单调用不经之）→
检索后端的 ``asyncio.Lock`` 跨事件循环泄漏（handoff bug #3）在此以**完整 traceback** 抛出，
正是定位该 bug 所需的不吞错信号。错误不被忽略。需 ``DASHSCOPE_API_KEY``（解析层不在此，
但产线凭证集同源）+ ``VOLCANO_SEARCH_API_KEY`` + ``BISHENG_BASE_URL`` + 网络，凭证缺则整模块跳过
（离线质量门 ``-m "not real_llm"`` deselected）。
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from _real_subagent_fixtures import (
    default_query_time_range,
    make_argument_tree,
    make_hypotheses,
    make_paragraph_list,
    make_session_context,
)
from langchain_core.language_models import BaseChatModel

from agents.judgment import JudgmentResult
from agents.retrieval import lazy_search_agent_runtime, real_retrieval
from infra.llm_adapters import QwenJudgmentLlmClient
from infra.llm_provider import build_qwen_chat_model
from infra.retrieval import RetrievalKind, Source


class _RedactedCitations(dict[str, list[Source]]):
    """Keep real backend row contents out of pytest failure argument reprs."""

    def __repr__(self) -> str:
        return f"<_RedactedCitations keys={len(self)} sources={sum(map(len, self.values()))}>"

_HAS_KEYS = bool(
    os.environ.get("DASHSCOPE_API_KEY")
    and os.environ.get("VOLCANO_SEARCH_API_KEY")
    and os.environ.get("BISHENG_BASE_URL")
    and os.environ.get("DORIS_HOST")
    and os.environ.get("DORIS_USERNAME")
    and os.environ.get("DORIS_PASSWORD")
)
pytestmark = [
    pytest.mark.real_llm,
    pytest.mark.skipif(
        not _HAS_KEYS,
        reason="needs LLM + Web + KB + Doris credentials and network",
    ),
]


@pytest.fixture(scope="module")
def real_chat_model() -> Iterator[BaseChatModel]:
    """模块级共享 ``ChatOpenAI``；检索仅由 Structured Intent 调用它。"""

    model = build_qwen_chat_model(timeout=120.0, max_tokens=8192)
    yield model


@pytest.fixture(scope="module")
def real_retrieved_citations() -> dict[str, list[Source]]:
    """Run SearchAgent once; both retrieval and downstream Judgment reuse it."""

    return _RedactedCitations(
        real_retrieval(
            make_argument_tree(),
            make_hypotheses(),
            default_query_time_range(),
            make_session_context(),
            make_paragraph_list(),
            runtime=lazy_search_agent_runtime(),
        )
    )


def test_real_retrieval_produces_traceable_citations(
    real_chat_model: BaseChatModel,  # noqa: ARG001 — 同形保留，见 fixture 注释
    real_retrieved_citations: dict[str, list[Source]],
) -> None:
    """真实检索子智能体单调用：产非空 citations、至少一条可溯源。

    契约：
    1. ``real_retrieval`` 不抛——后端真接入、worker loop 桥接成功。若抛 ``RuntimeError``
       （``asyncio.Lock`` bound to a different event loop 等），测试硬失败并保留完整 traceback
       （handoff bug #3 的定位信号；错误不被忽略）。
    2. 产非空 citations（至少一条 ``Source``）——一段实质章文 + 一个 EVIDENCE 节点 + 一条假说
       应驱动 V12 全网检索产结果；空 = 后端未真接入 / 降级。
    3. 至少一条可溯源（``origin`` 与 ``locator`` 非空）。
    """

    all_sources: list[Source] = [
        source
        for sources in real_retrieved_citations.values()
        for source in sources
    ]
    assert all_sources, (
        "真实检索产空 citations——后端未真接入 / 降级（一段实质章文 + EVIDENCE 节点应产结果）"
    )

    traceable = [
        s for s in all_sources if getattr(s, "origin", "") and getattr(s, "locator", "")
    ]
    assert traceable, (
        f"真实 citations 无一可溯源（origin + locator 非空），got {len(all_sources)} 条"
        "但无一兼具 origin 与 locator"
    )
    kinds = {source.kind for source in all_sources}
    assert RetrievalKind.NETWORK in kinds, "Web Search 正常配置时不得返回空 citations"
    assert RetrievalKind.KNOWLEDGE_BASE in kinds, (
        "KB 正常配置时不得返回空 citations；请检查 PUBLIC_KNOWLEDGE_IDS 是否在当前毕昇服务可解析"
    )
    assert RetrievalKind.STRUCTURED in kinds, (
        "Doris 正常配置且 structured_min_tool_calls=1 时必须产生结构化 citations"
    )


@pytest.mark.asyncio
async def test_all_registered_doris_scenarios_execute_without_error() -> None:
    """Doris 健康时，12 个 SearchAgent 只读 Function Tool 均须可执行。"""
    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
    from search_agent.evidence_retrieval.providers.doris_query import DorisQueryClient

    params: dict[str, dict[str, object]] = {
        "scenario_1": {},
        "scenario_2": {"enterprise_name": "", "school_id": ""},
        "scenario_3": {},
        "scenario_4": {"major_name": "", "start_year": "2020", "end_year": "2030"},
        "scenario_5": {"major_name": "", "start_date": "2020-01-01", "end_date": "2030-01-01"},
        "scenario_6": {"my_school_id": "", "peer_level": "", "peer_double": ""},
        "scenario_7": {"position_name": "", "start_date": "2020-01-01", "end_date": "2030-01-01"},
        "scenario_8": {"start_date": "2020-01-01", "end_date": "2030-01-01", "province": "", "city": ""},
        "scenario_9": {"start_date": "2020-01-01", "end_date": "2030-01-01", "province": "", "city": ""},
        "scenario_10": {"major_name": ""},
        "scenario_11": {"major_name": "", "start_year": "2020", "end_year": "2030"},
        "scenario_12": {},
    }
    config = EvidenceRetrievalConfig.from_env(
        structured_retry_count=0,
        structured_timeout_ms=65000,
        structured_max_rows=2,
        doris_read_timeout_seconds=60,
        doris_query_timeout_seconds=60,
    )
    client = DorisQueryClient(config)
    try:
        assert await client.healthy(force=True), "Doris 配置存在但健康检查失败"
        for scenario_key, arguments in params.items():
            await client.query(scenario_key, arguments)
    finally:
        await client.aclose()


def test_real_retrieval_citations_reach_hypoargus_judgment_llm(
    real_chat_model: BaseChatModel,
    real_retrieved_citations: dict[str, list[Source]],
) -> None:
    """Real passthrough materials are consumed by the real parent Judgment LLM."""

    result = QwenJudgmentLlmClient(real_chat_model).judge(
        make_argument_tree(),
        make_hypotheses(),
        real_retrieved_citations,
        make_paragraph_list(),
        make_session_context(),
        default_query_time_range(),
    )

    assert isinstance(result, JudgmentResult)
    assert result.argument_verdicts or result.hypothesis_verdicts, (
        "真实 SearchAgent citations 已非空，但下游 Judgment LLM 未产生任何裁决"
    )
