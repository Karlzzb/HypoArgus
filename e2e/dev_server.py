"""E2E 确定性后端（T-07）——镜像 ``api_layer.server.serve()``，但：

- 五条 LLM seam 换成 ``e2e/_fakes.py`` 的 :class:`StreamingFakeChat`（逐字符流式吐 schema
  默认 JSON → ``astream_events`` 产 ``llm_thinking``，前端实时 CoT 数据源）；
- side metadata（session_cache / trace_store）用 InMemory（E2E 单进程即可，断连重放由
  InMemory ``trace_events`` 承载）；
- checkpointer 用真实 Postgres（``interrupt`` 续跑所需，ADR-0022；``.env`` 已配 PG）；
- 可见性全可见（``VisibilityConfig()``），令 ``parse+partition`` 节点可见、其 LLM 流式产
  ``llm_thinking``；生产用仓根 ``config/visibility.yaml``（CoT 来自可见下游节点）。

无网络 / 无 token 消耗、确定性。供 Playwright E2E 经 Vite 代理访问（默认端口 8001）。
启动：``PYTHONPATH=src conda run -n HypoArgus python e2e/dev_server.py``
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import replace
from typing import Any

import uvicorn
from _fakes import StreamingFakeChat, set_canned_override
from dotenv import load_dotenv

from agents.assembly import MANIFEST, create_real_agents
from agents.retrieval import RetrievalDiagnostics, RetrievalOutcome
from api_layer.app import create_app
from api_layer.graph_view import VisibilityConfig
from api_layer.run import RunService, RunServiceConfig
from api_layer.session_cache import InMemorySessionCache
from api_layer.trace_store import InMemoryTraceEventStore
from api_layer.ws import WSSenderService
from domain import (
    Argument,
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    ParagraphRecord,
    SessionContext,
    TimeRange,
)
from infra.llm_adapters import (
    QwenCredibilityJudgeLlmClient,
    QwenDocumentSummarizeLlmClient,
    QwenParagraphPlannerLlmClient,
    QwenParseLlmClient,
    QwenRewriteLlmClient,
    # 私有信封（模块下划线）：E2E 夹具需按 schema 类型注册 canned 覆盖，故直接引用其类对象；
    # 信封形状变更会令本夹具静默失效，属可接受的 E2E 耦合。
    RewriteDraftEnvelope,
    _CredibilityJudgmentEnvelope,
    _DocumentSummaryEnvelope,
    _ParagraphPlanEnvelope,
)
from infra.retrieval import RetrievalKind, Source
from runtime.checkpoint import build_async_checkpointer
from runtime.gates import InterruptHitl1Gate, InterruptHitl2Gate
from runtime.orchestrator import Orchestrator

__all__ = ["serve", "main"]

# S7 确定性夹具常量：
# - rewrite canned：覆盖 RewriteDraftEnvelope.rewritten_text，令 rewrite_loop 对每条触达段产提议
#   → 前端派生 paragraph 子节点（原文 × 提议）。无 ``[[src]]`` 标记，避免审计误判。
_REWRITE_CANNED_TEXT = (
    "（修订提议）本段已补充信源支撑并优化论证层次，使论点更稳健可信。"
)
# planner 链路 canned：令 document_summarize / paragraph_planner / credibility_judge
# 三 seam 在 E2E 下产非空 payload（schema 默认实例为空摘要 / 空改写点，前端无展示物）。
_SUMMARY_CANNED_TEXT = (
    "本文档为培养方案修订稿，围绕培养目标与课程设置两条主线展开："
    "培养目标强调理论基础与实践能力并重的复合型人才定位；"
    "课程设置由通识课程、专业课程与实践环节三部分构成，"
    "整体结构完整、论证链条清晰，可作为后续段落级改写的语境基准。"
)
_PLANNER_CANNED_EDIT_POINT = {
    "edit_class": "KEEP",
    "scope_description": "段落质量良好，保持原文",
}
_JUDGE_CANNED_JUDGMENT = {
    "paragraph_credibility": "credible",
    "edit_point_judgments": [
        {
            "edit_point_index": 0,
            "rewrite_signal": "KEEP",
            "rewrite_reason": "段落与检索证据一致，无需改写",
        }
    ],
}
# judgment：每 _DOUBTFUL_EVERY 条论点（偏移 _DOUBTFUL_OFFSET）判一条 doubtful，
# 令 argument 子节点显紫色「待完善」（S5 延后到 S7 的视觉实证）。
_DOUBTFUL_EVERY = 3
_DOUBTFUL_OFFSET = 1


def _fake_retrieval(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    query_time_range: TimeRange,
    session_context: SessionContext,
    paragraph_list: list[ParagraphRecord],
) -> RetrievalOutcome:
    """S7 确定性检索夹具：每论点产 ``per`` 条 citation，令前端派生 citation 子节点。

    ``per = ceil(len(paragraph_list) / len(argument_tree))``——按段落数缩放每论点信源数，
    仍按 ``argument_id`` 键合（真实检索契约形状 ``dict[item_id, Source[]]`` 不变）：
      - 小文档（9 段 / 9 论点）：per=1 → 9 citation + 9 argument + 9 paragraph ≈ 36 节点 ≤50，不降级；
      - 大文档（48 段 / ~10 论点）：per=5 → 50 citation → 总节点 >50，触发轻量降级。
    不真实联网；返回确定性 Source（域名 / 标题 / 摘要 / 链接），跨论点/批 ``source_id`` 唯一
    （前端按 ``source_id`` 去重）。与 ``_stub_retrieval`` 同形：``hypotheses`` /
    ``query_time_range`` / ``session_context`` / ``paragraph_list`` 仅穿背景、不触发联网。
    """

    n_args = len(argument_tree)
    n_paras = len(paragraph_list)
    # 整数 ceil（避免 math 导入）；n_args==0 时退化为 1 条/论点。
    per = max(1, -(-n_paras // n_args)) if n_args else 1
    out: dict[str, list[Source]] = {}
    decisions: dict[str, EvidenceDecision] = {}
    for idx, arg in enumerate(argument_tree):
        srcs: list[Source] = []
        for j in range(per):
            sid = f"src-{idx:03d}-{j:03d}"
            srcs.append(
                Source(
                    source_id=sid,
                    kind=RetrievalKind.NETWORK,
                    origin=f"example-{idx:02d}-{j:02d}.org",
                    title=f"信源 {idx}·{j} · {arg.argument_id}",
                    snippet=f"为论点 {arg.argument_id} 检索到的支撑片段 {j}（确定性 E2E 夹具）。",
                    locator=f"https://example-{idx:02d}-{j:02d}.org/{sid}",
                )
            )
        out[arg.argument_id] = srcs
        verdict = (
            EvidenceVerdict.CONFLICT
            if idx % _DOUBTFUL_EVERY == _DOUBTFUL_OFFSET
            else EvidenceVerdict.SUPPORTED
        )
        source_ids = [source.source_id for source in srcs]
        decisions[arg.argument_id] = EvidenceDecision(
            item_id=arg.argument_id,
            verdict=verdict,
            confidence=0.9,
            citation_ids=source_ids,
            supporting_citation_ids=source_ids,
            refuting_citation_ids=source_ids if verdict is EvidenceVerdict.CONFLICT else [],
            reason="确定性 E2E Evidence Judge 夹具",
        )
        for hypothesis in hypotheses.get(arg.argument_id, []):
            out[hypothesis.hypothesis_id] = list(srcs)
            decisions[hypothesis.hypothesis_id] = EvidenceDecision(
                item_id=hypothesis.hypothesis_id,
                verdict=EvidenceVerdict.SUPPORTED,
                confidence=0.9,
                citation_ids=source_ids,
                supporting_citation_ids=source_ids,
                reason="确定性 E2E Evidence Judge 夹具",
            )
    return RetrievalOutcome(
        citations=out,
        decisions=decisions,
        diagnostics=RetrievalDiagnostics(active_paragraph_count=len(paragraph_list)),
    )


def _fake_agents() -> Any:
    """五 LLM seam 全换 StreamingFakeChat + InterruptHitl*Gate（与生产同构）。

    S7：注入确定性夹具令思维导图派生非空子节点——
    - retrieval 换 ``_fake_retrieval``（每论点一条 citation）→ citation 子节点；
    - judgment 换 ``_fake_judgment``（每三条论点一条 doubtful）→ argument 子节点带紫色「待完善」；
    - rewrite 经 ``set_canned_override`` 覆盖 ``RewriteDraftEnvelope.rewritten_text`` → paragraph 子节点。
    子节点仍由前端从 ``node_end.output`` 纯派生，不改真实后端事件契约。
    """

    fake = StreamingFakeChat()
    set_canned_override(
        RewriteDraftEnvelope,
        json.dumps({"rewritten_text": _REWRITE_CANNED_TEXT}, ensure_ascii=False),
    )
    set_canned_override(
        _DocumentSummaryEnvelope,
        json.dumps({"summary": _SUMMARY_CANNED_TEXT}, ensure_ascii=False),
    )
    set_canned_override(
        _ParagraphPlanEnvelope,
        json.dumps({"edit_points": [_PLANNER_CANNED_EDIT_POINT]}, ensure_ascii=False),
    )
    set_canned_override(
        _CredibilityJudgmentEnvelope,
        json.dumps(_JUDGE_CANNED_JUDGMENT, ensure_ascii=False),
    )
    agents = create_real_agents(
        llm=QwenParseLlmClient(fake),
        hitl1_gate=InterruptHitl1Gate(),
        rewrite_llm=QwenRewriteLlmClient(fake),
        hitl2_gate=InterruptHitl2Gate(),
        document_summarize_llm=QwenDocumentSummarizeLlmClient(fake),
        paragraph_planner_llm=QwenParagraphPlannerLlmClient(fake),
        credibility_judge_llm=QwenCredibilityJudgeLlmClient(fake),
    )
    return replace(agents, retrieval=_fake_retrieval)


async def serve(host: str = "127.0.0.1", port: int = 8001) -> None:
    """长持所有依赖并跑 ``uvicorn``（E2E 入口）。"""

    # 仓根 .env（HYPOARGUS_PG_DSN 等）——非 pytest 运行时也加载，使 checkpointer 可连 PG。
    load_dotenv()
    async with build_async_checkpointer() as saver:
        await saver.setup()
        session_cache = InMemorySessionCache()
        trace_store = InMemoryTraceEventStore()
        await session_cache.setup()
        await trace_store.setup()
        orch = Orchestrator(agents=_fake_agents(), checkpointer=saver)
        visibility = VisibilityConfig()
        run_service = RunService(
            orch,
            session_cache,
            trace_store=trace_store,
            visibility=visibility,
            config=RunServiceConfig(),
        )
        ws_service = WSSenderService(
            session_cache,
            trace_store,
            manifest=MANIFEST,
            visibility=visibility,
        )
        # visibility_path=None → GET /api/agent/graph 与 WSSenderService graph_static 均全可见。
        app = create_app(run_service, ws_service=ws_service, visibility_path=None)
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, loop="asyncio"))
        await server.serve()


def main() -> None:
    port = int(os.environ.get("HYPOARGUS_E2E_PORT", "8001"))
    host = os.environ.get("HYPOARGUS_E2E_HOST", "127.0.0.1")
    # Windows 上 Python 默认用 ProactorEventLoop,但 psycopg async 模式跟它不兼容
    # (AsyncPostgresSaver 的 connection.connect() 会抛 InterfaceError)。
    # 切到 SelectorEventLoop,见 https://www.psycopg.org/psycopg3/docs/advanced/async.html
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(serve(host=host, port=port))


if __name__ == "__main__":
    main()
