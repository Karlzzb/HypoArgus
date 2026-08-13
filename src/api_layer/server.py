"""HypoArgus 控制面 + WS-sender 装配入口（T-06·ADR-0022 / ADR-0023）。

把 T-03 checkpointer、T-04 控制面（:class:`RunService`）、T-05 翻译层 + ``trace_events``、
T-06 WS-sender（:class:`WSSenderService`）装进一个 FastAPI 应用，经 ``uvicorn`` 跑起：

- ``POST /api/agent/run``（fresh / resume）
- ``GET /api/agent/graph``
- ``WS /ws/agent/stream?session_id=…``（只读尾随 ``trace_events``，WS 断开不中止 run）

复用 :func:`runtime.run_real.create_real_agents` 的真实 LLM adapter + ``InterruptHitl*Gate``
（一期 retrieval 桩、judgment 空裁决 → 无触达段 → 终稿逐字节原文；真实后端 Out of Scope）。

用法（``websockets`` / ``wscat`` 客户端即可演示 WS 尾随）::

    export DASHSCOPE_API_KEY=...
    conda run -n HypoArgus python -m api_layer.server
    # 另一终端：发起 run + 尾随 WS
    curl -X POST http://127.0.0.1:8000/api/agent/run -H 'X-User-Id: u1' \\
        -H 'Content-Type: application/json' \\
        -d '{"session_id":"s1","query":"改","document":"..."}'
    wscat -c 'ws://127.0.0.1:8000/ws/agent/stream?session_id=s1' -H 'X-User-Id: u1'

所有控制面 / 显示层依赖落同一 Postgres（``HYPOARGUS_PG_DSN``，ADR-0022「一期无需 Redis」）。
T-08 运维加固（``/health`` / ``/metrics`` / 扫孤儿 / 超时 / 上限 / 脱敏）在后续切片扩展本入口。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import uvicorn

from agents.assembly import MANIFEST, create_real_agents
from agents.retrieval import lazy_search_agent_runtime
from agents.retrieval.structured_prefetch import build_real_structured_prefetch_client
from api_layer.app import create_app, default_visibility_path
from api_layer.business_events import BusinessWSSenderService
from api_layer.errors import ApiError
from api_layer.graph_view import load_visibility
from api_layer.langfuse_wrap import wrap_langfuse_handler
from api_layer.logging_setup import configure_logging
from api_layer.metrics import OpsMetrics
from api_layer.ops import OpsService
from api_layer.redaction import Redactor, default_redaction_config
from api_layer.run import RunService, RunServiceConfig
from api_layer.session_cache import PostgresSessionCache
from api_layer.talent_jobs import LangGraphBusinessEngine, TalentProgramJobService
from api_layer.trace_store import PostgresTraceEventStore
from api_layer.ws import WSSenderService
from infra.bocha_balance import BochaBalanceService
from infra.doc_parse import parse_file_to_markdown
from infra.llm_adapters import (
    QwenCredibilityJudgeLlmClient,
    QwenDocumentSummarizeLlmClient,
    QwenParagraphJudgmentLlmClient,
    QwenParagraphPlannerLlmClient,
    QwenParagraphRewriteLlmClient,
    QwenParseLlmClient,
    QwenRewriteLlmClient,
    QwenScenarioSelectorLlmClient,
    QwenSearchRewriteJudgmentLlmClient,
)
from infra.llm_provider import build_node_chat_model
from infra.observability import build_langfuse_callback
from runtime.checkpoint import build_async_checkpointer, resolve_pg_dsn
from runtime.gates import InterruptHitl1Gate, InterruptHitl2Gate
from runtime.orchestrator import Orchestrator

__all__ = ["serve", "main"]

_logger = logging.getLogger(__name__)


def _real_agents(
    retrieval_runtime: Any | None = None,
    rewrite_llm: Any | None = None,
    search_rewrite_llm: Any | None = None,
) -> Any:
    """真实四 LLM seam + ``InterruptHitl*Gate`` + 真实检索后端（与
    :func:`runtime.run_real.arun_real_pipeline` 同源；retrieval runtime 进程级单例）。

    四子智能体（parse/hypothesis/judgment/rewrite）各按节点规则建 chat
    (:func:`infra.llm_provider.build_node_chat_model`)：``<NODE>_LLM_*`` 未配置则回退主智能体
    DashScope。spine 启动调一次、跨所有请求复用。
    """

    judgment_chat = None
    rewrite_chat = None
    if (
        rewrite_llm is None
    ):
        rewrite_chat = build_node_chat_model("REWRITE")
    if (
        search_rewrite_llm is None
        or not hasattr(search_rewrite_llm, "judge")
        or not hasattr(search_rewrite_llm, "judge_paragraph")
    ):
        judgment_chat = build_node_chat_model("JUDGMENT")
    resolved_rewrite_llm = rewrite_llm or QwenParagraphRewriteLlmClient(rewrite_chat)
    resolved_paragraph_judgment_llm = (
        search_rewrite_llm
        if hasattr(search_rewrite_llm, "judge_paragraph")
        else QwenParagraphJudgmentLlmClient(judgment_chat)
    )
    resolved_search_rewrite_llm = (
        search_rewrite_llm
        if hasattr(search_rewrite_llm, "judge")
        else QwenSearchRewriteJudgmentLlmClient(judgment_chat)
    )
    _logger.info(
            "Paragraph Judgment wiring: client=%s module=%s",
        type(resolved_paragraph_judgment_llm).__name__,
        type(resolved_paragraph_judgment_llm).__module__,
    )
    return create_real_agents(
        llm=QwenParseLlmClient(build_node_chat_model("PARSE")),
        hitl1_gate=InterruptHitl1Gate(),
        rewrite_llm=resolved_rewrite_llm,
        paragraph_judgment_llm=resolved_paragraph_judgment_llm,
        search_rewrite_llm=resolved_search_rewrite_llm,
        hitl2_gate=InterruptHitl2Gate(),
        # 与 runtime.run_real 同源：真实 Doris 预取 client；缺此注入则回退桩
        # （prefetch_diagnostics reason=STUB），planner 拿不到任何预取锚点。
        structured_prefetch_client=build_real_structured_prefetch_client(),
        # LLM scenario 选择（issue #32）：注入后 structured_prefetch 依 document_summary
        # 从 18 场景选 3-5 个；缺此注入则节点内降级规则式计划，不阻塞流水线。
        scenario_selector_llm=QwenScenarioSelectorLlmClient(
            build_node_chat_model("STRUCTURED_PREFETCH")
        ),
        retrieval_runtime=(
            retrieval_runtime or lazy_search_agent_runtime()
        ),  # spine 进程级单例、daemon worker loop 承载、跨所有请求复用。
        document_summarize_llm=QwenDocumentSummarizeLlmClient(
            build_node_chat_model("DOCUMENT_SUMMARIZE")
        ),
        paragraph_planner_llm=QwenParagraphPlannerLlmClient(
            build_node_chat_model("PARAGRAPH_PLANNER")
        ),
        credibility_judge_llm=QwenCredibilityJudgeLlmClient(
            build_node_chat_model("CREDIBILITY_JUDGE")
        ),
    )


async def _sweep_loop(ops: OpsService, interval: float) -> None:
    """后台 sweep 循环（PRD §9 / §11）：周期清扫孤儿锁 / 过期 pause / 80% 告警。

    单实例一期（PRD §4.4 跨实例扇出属二期）。异常不退出循环——单次 sweep 失败降级记错、
    下个周期继续，保证后台常驻。
    """

    while True:
        await asyncio.sleep(interval)
        try:
            await ops.sweep()
        except Exception:  # noqa: BLE001 — 后台循环须常驻、不因单次失败退出
            _logger.exception("sweep 单次失败——降级、下周期继续")


async def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    """长持所有依赖并跑 ``uvicorn``（生产入口）。

    checkpointer / session_cache / trace_store 各自 ``async with`` 持连接池作用域，在作用域内
    构造 :class:`RunService` + :class:`WSSenderService` + :class:`OpsService` + app 并 serve 请求
    （PRD §10.3 单例）。T-08：装配结构化 JSON 日志、Langfuse 计数代理、脱敏钩子、后台 sweep 循环、
    ``/health`` + ``/metrics`` 端点。
    """

    configure_logging()  # T-08：结构化 JSON 日志（默认脱敏关，PRD §3.3）
    metrics = OpsMetrics()
    bocha_balance_service = BochaBalanceService.from_env(metrics=metrics)
    # ``create_app`` owns the single forced startup preflight in its lifespan.
    # This keeps direct app construction and production ``serve`` aligned
    # without issuing two balance requests during startup.
    redactor = Redactor(default_redaction_config())
    langfuse_handler = wrap_langfuse_handler(build_langfuse_callback(), metrics)

    def langfuse_handler_factory(trace_id: str) -> Any | None:
        return wrap_langfuse_handler(
            build_langfuse_callback(trace_id=trace_id),
            metrics,
        )

    async with (
        build_async_checkpointer() as saver,
        PostgresSessionCache(resolve_pg_dsn()) as session_cache,
        PostgresTraceEventStore(resolve_pg_dsn()) as trace_store,
    ):
        await saver.setup()
        retrieval_runtime = lazy_search_agent_runtime()
        judgment_chat = build_node_chat_model("JUDGMENT")
        rewrite_chat = build_node_chat_model("REWRITE")
        rewrite_llm = QwenRewriteLlmClient(rewrite_chat)
        full_document_rewrite_llm = QwenParagraphRewriteLlmClient(rewrite_chat)
        search_rewrite_llm = QwenParagraphJudgmentLlmClient(judgment_chat)
        orch = Orchestrator(
            agents=_real_agents(
                retrieval_runtime,
                full_document_rewrite_llm,
                search_rewrite_llm,
            ),
            checkpointer=saver,
        )
        vis_path = default_visibility_path()
        visibility = load_visibility(vis_path)  # 缺文件 → 全可见（VisibilityConfig()）
        run_service = RunService(
            orch,
            session_cache,
            trace_store=trace_store,
            langfuse_handler=langfuse_handler,
            visibility=visibility,
            config=RunServiceConfig(),
            metrics=metrics,
            redactor=redactor,
        )
        ws_service = WSSenderService(
            session_cache,
            trace_store,
            manifest=MANIFEST,
            visibility=visibility,
        )
        talent_service = TalentProgramJobService(
            LangGraphBusinessEngine(
                orch,
                langfuse_handler=langfuse_handler,
                langfuse_handler_factory=langfuse_handler_factory,
            ),
            trace_store,
            file_parser=parse_file_to_markdown,
            session_cache=session_cache,
            metrics=metrics,
        )
        talent_ws_service = BusinessWSSenderService(
            trace_store,
            talent_service.authorize,
        )
        ops = OpsService(
            session_cache,
            trace_store,
            metrics=metrics,
            ws_service=ws_service,
            run_service=run_service,
        )
        sweep_task = asyncio.create_task(_sweep_loop(ops, ops.config.sweep_interval_seconds))
        try:
            app = create_app(
                run_service,
                ws_service=ws_service,
                visibility_path=vis_path,
                ops_service=ops,
                talent_service=talent_service,
                talent_ws_service=talent_ws_service,
                retrieval_runtime=retrieval_runtime,
                rewrite_llm=rewrite_llm,
                langfuse_handler=langfuse_handler,
                bocha_balance_service=bocha_balance_service,
            )
            server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, loop="asyncio"))
            await server.serve()
        finally:
            sweep_task.cancel()
            try:
                await sweep_task
            except (asyncio.CancelledError, Exception):
                pass
            try:
                await retrieval_runtime.aclose()
            except Exception:  # noqa: BLE001 — shutdown 尽力释放，不覆盖原退出原因
                _logger.exception("SearchAgent runtime shutdown failed")


def main() -> None:
    """CLI 入口（``python -m api_layer.server``）。

    环境变量覆盖默认 host/port：

    - ``HYPOARGUS_BACKEND_HOST``（默认 ``127.0.0.1``，仅本机）
    - ``HYPOARGUS_BACKEND_PORT``（默认 ``8000``）

    ``dev-serve.sh`` 默认会把后端绑到 ``0.0.0.0``（与 vite 同可见性），同事可经
    本机 LAN IP 直连 8000；``--local`` 模式下两者都回退到 ``127.0.0.1``。
    """

    import asyncio
    import os
    import sys

    # Parser/agent diagnostics contain Chinese text and status symbols.  A
    # Windows service launched with the legacy GBK console encoding must not
    # fail the parse stage merely because a diagnostic print cannot encode.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    # Windows 上 Python 默认用 ProactorEventLoop,但 psycopg async 模式跟它不兼容
    # (psycopg 用 socket select,ProactorEventLoop 用 IOCP,psycopg 的
    # connection.connect() 会抛 InterfaceError)。切到 SelectorEventLoop 即可。
    # 见 https://www.psycopg.org/psycopg3/docs/advanced/async.html
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    host = os.environ.get("HYPOARGUS_BACKEND_HOST") or "127.0.0.1"
    port = int(os.environ.get("HYPOARGUS_BACKEND_PORT") or "8000")
    try:
        asyncio.run(serve(host=host, port=port))
    except ApiError as exc:
        logging.getLogger(__name__).error(
            "Server startup aborted by Bocha preflight: %s", exc.code.value
        )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
