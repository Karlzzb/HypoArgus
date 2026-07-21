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

import asyncio
import os
from typing import Any

import pytest
from _real_subagent_fixtures import (
    default_query_time_range,
    make_session_context,
)

from agents.retrieval import RetrievalOutcome, lazy_search_agent_runtime, real_retrieval
from domain import (
    Argument,
    ArgumentType,
    Hypothesis,
    HypothesisRelation,
    HypothesisStatus,
    ParagraphRecord,
)
from infra.retrieval import Source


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
def real_retrieval_outcome() -> RetrievalOutcome:
    """用 Doris 可审计单一事实产出 citations + EvidenceDecision + diagnostics。"""

    from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
    from search_agent.evidence_retrieval.providers.doris_query import DorisQueryClient

    async def one_salary_row() -> dict[str, Any]:
        config = EvidenceRetrievalConfig.from_env(
            structured_retry_count=0,
            structured_timeout_ms=65000,
            structured_max_rows=2,
            doris_read_timeout_seconds=60,
            doris_query_timeout_seconds=60,
        )
        client = DorisQueryClient(config)
        try:
            response = await client.query("scenario_3", {})
            assert response.rows, "Doris 场景 3 当前无可用于真实正向验收的聚合行"
            return dict(response.rows[0])
        finally:
            await client.aclose()

    row = asyncio.run(one_salary_row())
    hypothesis = Hypothesis(
        hypothesis_id="h_v7_salary",
        text=(
            f"group_label={row['group_label']}；"
            f"median_salary={row['median_salary']}。"
        ),
        relation=HypothesisRelation.ADVANCE,
        status=HypothesisStatus.PENDING,
    )
    argument = Argument(
        argument_id="a_v7_salary",
        argument_type=ArgumentType.EVIDENCE,
        candidate_hypotheses=[hypothesis],
    )
    paragraph = ParagraphRecord(
        paragraph_id="p_v7_salary",
        summary="高新技术企业与其他企业实习薪资差异分析段落。",
        original_content=(
            "## 高新技术企业与其他企业实习薪资差异分析\n\n"
            "本专业将比较两类企业的实习岗位薪资分布。"
        ),
        argument_tree_ids=[argument.argument_id],
    )

    return real_retrieval(
        [argument],
        {argument.argument_id: [hypothesis]},
        default_query_time_range(),
        make_session_context(),
        [paragraph],
        runtime=lazy_search_agent_runtime(),
    )


def test_real_retrieval_produces_traceable_citations(
    real_retrieval_outcome: RetrievalOutcome,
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
        for sources in real_retrieval_outcome.citations.values()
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
    assert real_retrieval_outcome.diagnostics.web_candidate_count > 0, (
        "Web Search 正常配置时不得返回空候选；是否准入 citation 由 Evidence Judge 决定"
    )
    assert real_retrieval_outcome.diagnostics.kb_candidate_count > 0, (
        "KB 正常配置时不得返回空候选；最终是否进入 citation 由 Evidence Judge 决定"
    )
    assert real_retrieval_outcome.diagnostics.structured_tool_call_count >= 1, (
        "Structured 分支必须执行；无相关场景时允许 no_structured_query，但不得跳过该分支"
    )
    assert real_retrieval_outcome.diagnostics.structured_candidate_count > 0


def test_real_retrieval_produces_search_agent_evidence_decisions(
    real_retrieval_outcome: RetrievalOutcome,
) -> None:
    """Evidence Judge 在 SearchAgent 内完成，HypoArgus 不再重复调用事实 Judgment LLM。"""

    assert real_retrieval_outcome.decisions, "SearchAgent Evidence Judge 未产出 TaskDecision"
    assert set(real_retrieval_outcome.decisions) & set(real_retrieval_outcome.citations), (
        "至少一条 EvidenceDecision 必须与 accepted citations 通过 item_id 对齐"
    )
    assert real_retrieval_outcome.diagnostics.judge_batch_count >= 1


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
