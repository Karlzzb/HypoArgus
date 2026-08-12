"""真实装配入口：把真实 LLM adapter + 交互式 CLI 闸门装进 Orchestrator 跑通。

把 :func:`agents.assembly.create_real_agents` 的真实解析、检索与重写 seam
接入 provider（DashScope 等 OpenAI-compatible），HITL-1 / HITL-2 使用交互式 CLI 闸门。
SearchAgent 在一次报告级 Batch 中真实执行 Web、KB、Structured 与 Evidence Judge，输出
``citations + EvidenceDecision``；HypoArgus ``decision_apply`` 只做确定性状态映射以及
Merge / Impact / Consistency，不再调用第二个事实 Judgment LLM。Rewrite 仅处理通过证据裁决、
业务整合和 Citation 准入三重门控的修改动作。

用法:

.. code-block:: bash

    export DASHSCOPE_API_KEY=...        # 绝不硬编码
    python -m runtime.run_real input.txt -o final.md
    cat input.txt | python -m runtime.run_real > final.md

非交互环境（无 tty）两闸门退化为保守决策，详见 :mod:`runtime.cli_gates`。
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.types import Command

from agents.assembly import create_real_agents
from agents.hitl1 import Hitl1Action, Hitl1Question, Hitl1Reply
from agents.hitl2 import Hitl2Action, Hitl2Question, Hitl2Reply
from agents.retrieval import lazy_search_agent_runtime
from agents.retrieval.structured_prefetch import build_real_structured_prefetch_client
from domain import SessionContext
from infra.llm_adapters import (
    QwenCredibilityJudgeLlmClient,
    QwenDocumentSummarizeLlmClient,
    QwenParagraphJudgmentLlmClient,
    QwenParagraphPlannerLlmClient,
    QwenParagraphRewriteLlmClient,
    QwenParseLlmClient,
    QwenScenarioSelectorLlmClient,
)
from infra.llm_provider import build_node_chat_model, build_qwen_chat_model
from infra.observability import build_langfuse_callback
from runtime.checkpoint import build_async_checkpointer
from runtime.cli_gates import CliHitl1Gate, CliHitl2Gate, owner_paragraph_id
from runtime.gates import InterruptHitl1Gate, InterruptHitl2Gate
from runtime.orchestrator import Orchestrator, RunResult

__all__ = ["run_real_pipeline", "run_resume_loop", "arun_real_pipeline", "main"]

_INPUT_FN = Callable[[str], str]
_OUT_FN = Callable[..., None]


def _is_interactive(flag: bool | None) -> bool:
    if flag is not None:
        return flag
    return sys.stdin.isatty()


def _build_session_config(session_id: str) -> dict[str, object]:
    """装配 ``RunnableConfig``：注入 Langfuse callback + trace 聚合 metadata。

    ``build_langfuse_callback`` 在未配置 Langfuse（缺环境变量）或未安装 SDK 时返回 ``None``——
    此时**不**注入 ``callbacks`` / ``metadata``，``Orchestrator.run_with_report`` 行为与离线态
    完全一致（零侵入，不破坏离线测试）。配置齐全时把 Langfuse handler 与
    ``langfuse_session_id`` / ``langfuse_user_id`` / ``langfuse_tags`` 放入 ``metadata``，
    Langfuse handler 据之落 trace 会话 / 用户 / 标签（见 :mod:`infra.observability`）。
    """

    handler = build_langfuse_callback()
    if handler is None:
        return {}
    return {
        "callbacks": [handler],
        "metadata": {
            "langfuse_session_id": session_id,
            "langfuse_user_id": os.environ.get("HYPOARGUS_USER_ID", "hypoargus"),
            "langfuse_tags": ["real-run"],
        },
    }


def _build_node_chats(
    chat_model: BaseChatModel | None,
) -> tuple[BaseChatModel, BaseChatModel, BaseChatModel]:
    """三个 HypoArgus LLM 子智能体各自的 chat；事实 Judge 在 SearchAgent 内。

    注入 ``chat_model`` 则三者共用(override 整条链路,
    测试 / CLI ``--model`` 用);否则按节点规则各建 ``build_node_chat_model(<NODE>)``——
    ``PARSE``/``JUDGMENT``/``REWRITE`` 命名空间未配置则回退主智能体。
    """

    if chat_model is not None:
        return chat_model, chat_model, chat_model
    return (
        build_node_chat_model("PARSE"),
        build_node_chat_model("JUDGMENT"),
        build_node_chat_model("REWRITE"),
    )


def _build_planner_link_clients(
    chat_model: BaseChatModel | None,
) -> tuple[
    QwenDocumentSummarizeLlmClient,
    QwenParagraphPlannerLlmClient,
    QwenCredibilityJudgeLlmClient,
    QwenScenarioSelectorLlmClient,
]:
    """planner 链路四节点（document_summarize / paragraph_planner / credibility_judge /
    structured_prefetch 的 scenario 选择）的真实 client。

    注入 ``chat_model`` 则四者共用；否则按节点规则各建 ``<NODE>_LLM_*``
    （未配置回退主智能体 DashScope）。
    """

    if chat_model is not None:
        return (
            QwenDocumentSummarizeLlmClient(chat_model),
            QwenParagraphPlannerLlmClient(chat_model),
            QwenCredibilityJudgeLlmClient(chat_model),
            QwenScenarioSelectorLlmClient(chat_model),
        )
    return (
        QwenDocumentSummarizeLlmClient(build_node_chat_model("DOCUMENT_SUMMARIZE")),
        QwenParagraphPlannerLlmClient(build_node_chat_model("PARAGRAPH_PLANNER")),
        QwenCredibilityJudgeLlmClient(build_node_chat_model("CREDIBILITY_JUDGE")),
        QwenScenarioSelectorLlmClient(build_node_chat_model("STRUCTURED_PREFETCH")),
    )


def run_real_pipeline(
    original_doc: bytes,
    *,
    chat_model: BaseChatModel | None = None,
    hitl1_gate: object | None = None,
    hitl2_gate: object | None = None,
    session_context: SessionContext | None = None,
    session_config: dict[str, object] | None = None,
) -> RunResult:
    """驱动「真实 LLM + 交互闸门」整条流水线。

    默认：``chat_model`` 为 None 时三个 HypoArgus LLM 子智能体（parse/judgment/rewrite）各按节点规则
    经 :func:`infra.llm_provider.build_node_chat_model` 解析 ``<NODE>_LLM_*``（未配置则回退
    ``DASHSCOPE_*``）；注入 ``chat_model`` 则三者共用之（测试 / CLI ``--model`` override）。
    两闸门用 CLI 交互式。

    ``session_context`` 缺省时由入口构造（``current_time=datetime.now()``，真实运行时刻由入口
    注入、非节点内取时，ADR-0017；``user_prompt`` 取 ``--prompt``，``session_id``/``user_id``
    取环境或空），与 ``original_doc`` 同入 START、全链只读。

    ``session_config`` 缺省时由 :func:`_build_session_config` 装配 Langfuse callback（配置齐全）
    或空 dict（未配置，零侵入）；调用方可显式注入 fake callback / 覆盖 metadata。Langfuse handler
    经 ``RunnableConfig.callbacks`` 线程贯穿整条 Agent 链路（ADR-0017）。
    """

    parse_chat, judgment_chat, rewrite_chat = _build_node_chats(chat_model)
    (
        summarize_client,
        planner_client,
        judge_client,
        scenario_selector_client,
    ) = _build_planner_link_clients(chat_model)
    agents = create_real_agents(
        llm=QwenParseLlmClient(parse_chat),
        hitl1_gate=hitl1_gate or CliHitl1Gate(),  # type: ignore[arg-type]
        rewrite_llm=QwenParagraphRewriteLlmClient(rewrite_chat),
        paragraph_judgment_llm=QwenParagraphJudgmentLlmClient(judgment_chat),
        hitl2_gate=hitl2_gate or CliHitl2Gate(),  # type: ignore[arg-type]
        retrieval_runtime=lazy_search_agent_runtime(),  # Structured Intent + Evidence Judge 均启用；进程级单例。
        structured_prefetch_client=build_real_structured_prefetch_client(),
        scenario_selector_llm=scenario_selector_client,
        document_summarize_llm=summarize_client,
        paragraph_planner_llm=planner_client,
        credibility_judge_llm=judge_client,
    )
    ctx = session_context or SessionContext(
        session_id=os.environ.get("HYPOARGUS_SESSION_ID", ""),
        user_id=os.environ.get("HYPOARGUS_USER_ID", ""),
        current_time=datetime.now(),
        user_prompt="",
    )
    config = (
        session_config
        if session_config is not None
        else _build_session_config(ctx.session_id or str(uuid.uuid4()))
    )
    return Orchestrator(agents=agents).run_with_report(
        original_doc, session_config=config, session_context=ctx
    )


def _read_input(path: str | None) -> bytes:
    if path is None or path == "-":
        return sys.stdin.buffer.read()
    with open(path, "rb") as fh:
        return fh.read()


def _write_output(path: str | None, data: bytes) -> None:
    if path is None or path == "-":
        sys.stdout.buffer.write(data)
        return
    with open(path, "wb") as fh:
        fh.write(data)


# --------------------------------------------------------------------------- #
# 异步 resume 循环（T-03·ADR-0022 spine）
#
# 图注入 InterruptHitl*Gate + AsyncPostgresSaver：ainvoke → 若 aget_state.next 非空
# （interrupt 暂停）→ 渲染 interrupt 载荷（Hitl*Question）到终端 → 读输入 → 构造
# Hitl*Reply → ainvoke(Command(resume=reply)) → 循环，直至 state.next 空（终态 final_document）。
# thread_id = session_id：跨进程以同 session_id 启动即复用断点（见 test 跨进程续跑）。
#
# 与同步 ``run_real_pipeline`` 的关系：本驱动是 ADR-0022 spine 的 CLI 驱动者；同步
# ``run_real_pipeline``（CliHitl*Gate、无 checkpointer）保留为程序化 / 离线全保真路径
# （Fake / Conservative 闸门、含 ops，供既有 wiring 测试）。
# --------------------------------------------------------------------------- #


def _interrupt_payload(state: object) -> object:
    """从 aget_state 结果取首个 interrupt 的 value（Hitl*Question）；无则 None。"""

    for task in getattr(state, "tasks", ()) or ():
        for intr in getattr(task, "interrupts", ()) or ():
            return getattr(intr, "value", None)
    return None


def _render_hitl1_question(question: Hitl1Question, out: _OUT_FN) -> None:
    out("=== HITL-1 切分确认：解析树 ===")
    if not question.argument_tree:
        out("（空树）")
        return
    for n in question.argument_tree:
        para = owner_paragraph_id(question.paragraph_list, n.argument_id)
        out(
            f"{n.argument_id}\ttype={n.argument_type.value}\tweight={n.argument_weight}"
            f"\tpara={para or '?'}\tparent={n.parent_id}\tstatus={n.status.value}"
        )
    out("[s]kip / [a]ccept / [r]eplay（按 prompt 重跑 parse+partition，有界）")


def _render_hitl2_question(question: Hitl2Question, out: _OUT_FN) -> None:
    review = question.review
    if not review.has_pending:
        out("=== HITL-2：无提议重写，一键通过。 ===")
        return
    out("=== HITL-2 终稿确认：逐段原文 × 提议重写 ===")
    for p in review.paragraphs:
        out(f"\n--- {p.paragraph_id} ---")
        out(f"原文：{p.original_text}")
        out(f"提议：{p.proposed_text}")
    out("一期仅 action-only：[r]eject all（全驳回、原文逐字节保留，默认）")


def _prompt_hitl1(
    question: Hitl1Question,
    *,
    input_fn: _INPUT_FN,
    out_fn: _OUT_FN,
    interactive: bool,
) -> Hitl1Reply:
    _render_hitl1_question(question, out_fn)
    if not interactive:
        out_fn("[非交互] HITL-1 保守 SKIP（不改结构、原文不动）。")
        return Hitl1Reply(action=Hitl1Action.SKIP)
    while True:
        raw = input_fn("[HITL-1] [s]kip/[a]ccept/[r]eplay: ").strip().lower()
        if raw in ("s", "skip"):
            return Hitl1Reply(action=Hitl1Action.SKIP)
        if raw in ("a", "accept"):
            return Hitl1Reply(action=Hitl1Action.ACCEPT)
        if raw in ("r", "replay"):
            return Hitl1Reply(action=Hitl1Action.REPLAY)
        out_fn("未知选项，请输入 s/a/r。")


def _prompt_hitl2(
    question: Hitl2Question,
    *,
    input_fn: _INPUT_FN,
    out_fn: _OUT_FN,
    interactive: bool,
) -> Hitl2Reply:
    review = question.review
    if not review.has_pending:
        # 无待决：一键通过（confirm 的硬闸门校验放行 PASS）。
        return Hitl2Reply(action=Hitl2Action.PASS)
    _render_hitl2_question(question, out_fn)
    if not interactive:
        out_fn("[非交互] HITL-2 有提议重写但无人拍板 → 全驳回、原文逐字节保留。")
        return Hitl2Reply(action=Hitl2Action.DECIDE)
    # 一期 action-only：DECIDE = 全驳回（结构化逐段 confirm/edit 推后）。
    input_fn("[HITL-2] 回车=reject all：")
    return Hitl2Reply(action=Hitl2Action.DECIDE)


async def run_resume_loop(
    orch: Orchestrator,
    original_doc: bytes,
    *,
    session_id: str,
    session_context: SessionContext,
    input_fn: _INPUT_FN = input,
    out_fn: _OUT_FN = print,
    interactive: bool | None = None,
    session_config: dict[str, object] | None = None,
) -> RunResult:
    """驱动 ``interrupt + PostgresSaver`` 图的本地 resume 循环至终态。

    图须已 ``compile(checkpointer=...)``（``Orchestrator(checkpointer=...)``），hitl1/hitl2
    注入 :class:`InterruptHitl1Gate` / :class:`InterruptHitl2Gate`。``session_id`` 作
    ``thread_id``；进程重启后以同 ``session_id`` 重建 Orchestrator + saver、调本循环即可
    见 checkpoint 暂停点并续跑（跨进程续跑）。

    循环：先 ``aget_state`` 判定 fresh vs resume——无 checkpoint（``values`` 空）即 fresh，
    ``ainvoke(input)`` 喂入 ``original_doc`` / ``session_context`` 至首个 interrupt；否则 resume
    （已暂停的断点仍在）、不重喂 input。随后循环：``aget_state``：``next`` 空 → 终态返
    :class:`RunResult`；非空 → 据 ``next`` 节点名（``hitl1`` / ``hitl2``）渲染 interrupt 载荷、
    读输入、构造 ``Hitl*Reply`` → ``ainvoke(Command(resume=reply))`` → 续循环。
    """

    is_interactive = _is_interactive(interactive)
    config: dict[str, Any] = dict(session_config or {})
    configurable: dict[str, Any] = dict(config.get("configurable") or {})
    configurable["thread_id"] = session_id
    config["configurable"] = configurable
    # Langfuse's LangGraph resume linkage reads ``thread_id`` from callback
    # metadata (not only from RunnableConfig.configurable). Supplying it
    # explicitly keeps the initial run and every Command(resume=...) under one
    # trace instead of displaying each HITL phase as a separate top-level task.
    metadata: dict[str, Any] = dict(config.get("metadata") or {})
    metadata["thread_id"] = session_id
    config["metadata"] = metadata
    config.setdefault("recursion_limit", orch._recursion_limit)

    # fresh vs resume：同 thread_id 已有 checkpoint（values 非空）即续跑、不重喂 input；
    # 无 checkpoint 即 fresh run、喂入 original_doc + session_context 至首个 interrupt。
    initial = await orch.graph.aget_state(config)
    if not initial.values:
        await orch.graph.ainvoke(
            {"original_doc": bytes(original_doc), "session_context": session_context},
            config=config,
        )
    while True:
        state = await orch.graph.aget_state(config)
        if not state.next:
            final: bytes = state.values.get("final_document", b"")
            errors: list[str] = list(state.values.get("errors", []))
            rewrite_diagnostics = dict(
                state.values.get("rewrite_diagnostics", {}) or {}
            )
            return RunResult(
                final_document=final,
                errors=errors,
                rewrite_diagnostics=rewrite_diagnostics,
            )
        node = state.next[0]
        payload = _interrupt_payload(state)
        reply: Hitl1Reply | Hitl2Reply
        if node == "hitl1" and isinstance(payload, Hitl1Question):
            reply = _prompt_hitl1(
                payload, input_fn=input_fn, out_fn=out_fn, interactive=is_interactive
            )
        elif node == "hitl2" and isinstance(payload, Hitl2Question):
            reply = _prompt_hitl2(
                payload, input_fn=input_fn, out_fn=out_fn, interactive=is_interactive
            )
        else:
            raise RuntimeError(
                f"resume 循环遇到未知 interrupt 节点 {node!r}（payload={payload!r}）"
            )
        await orch.graph.ainvoke(Command(resume=reply), config=config)


async def arun_real_pipeline(
    original_doc: bytes,
    *,
    chat_model: BaseChatModel | None = None,
    session_context: SessionContext | None = None,
    session_config: dict[str, object] | None = None,
    input_fn: _INPUT_FN = input,
    out_fn: _OUT_FN = print,
    interactive: bool | None = None,
) -> RunResult:
    """异步 resume 循环入口：真实 LLM + InterruptHitl*Gate + AsyncPostgresSaver。

    默认 ``chat_model`` 为 None 时三个 HypoArgus LLM 子智能体各按节点规则解析 ``<NODE>_LLM_*``
    （:func:`infra.llm_provider.build_node_chat_model`）；注入则三者共用。SearchAgent 的 Structured
    Intent 与 Evidence Judge 使用独立的 SearchAgent 配置。两闸门用
    :class:`InterruptHitl1Gate` / :class:`InterruptHitl2Gate`（``interrupt`` 暂停、本驱动
    resume）。``input_fn`` / ``out_fn`` 可注入供单测脚本化驱动。
    """

    parse_chat, judgment_chat, rewrite_chat = _build_node_chats(chat_model)
    (
        summarize_client,
        planner_client,
        judge_client,
        scenario_selector_client,
    ) = _build_planner_link_clients(chat_model)
    agents = create_real_agents(
        llm=QwenParseLlmClient(parse_chat),
        hitl1_gate=InterruptHitl1Gate(),
        rewrite_llm=QwenParagraphRewriteLlmClient(rewrite_chat),
        paragraph_judgment_llm=QwenParagraphJudgmentLlmClient(judgment_chat),
        hitl2_gate=InterruptHitl2Gate(),
        retrieval_runtime=lazy_search_agent_runtime(),  # CLI 一次性路径同样可用真实检索（PRD story 14）。
        structured_prefetch_client=build_real_structured_prefetch_client(),
        scenario_selector_llm=scenario_selector_client,
        document_summarize_llm=summarize_client,
        paragraph_planner_llm=planner_client,
        credibility_judge_llm=judge_client,
    )
    ctx = session_context or SessionContext(
        session_id=os.environ.get("HYPOARGUS_SESSION_ID", ""),
        user_id=os.environ.get("HYPOARGUS_USER_ID", ""),
        current_time=datetime.now(),
        user_prompt="",
    )
    sid = ctx.session_id or str(uuid.uuid4())
    config = session_config if session_config is not None else _build_session_config(sid)
    async with build_async_checkpointer() as saver:
        await saver.setup()
        orch = Orchestrator(agents=agents, checkpointer=saver)
        return await run_resume_loop(
            orch,
            original_doc,
            session_id=sid,
            session_context=ctx,
            input_fn=input_fn,
            out_fn=out_fn,
            interactive=interactive,
            session_config=config,
        )


def main(argv: list[str] | None = None) -> int:
    """CLI 入口：``python -m runtime.run_real [input] [-o output]``（异步 resume 循环）。"""

    parser = argparse.ArgumentParser(
        prog="runtime.run_real",
        description="HypoArgus 真实 LLM 端到端流水线（DashScope / qwen-max · interrupt+PostgresSaver resume 循环）。",
    )
    parser.add_argument("input", nargs="?", default="-", help="输入文档路径，默认 stdin")
    parser.add_argument("-o", "--output", default="-", help="输出终稿路径，默认 stdout")
    parser.add_argument(
        "--model",
        default=None,
        help="HypoArgus 模型覆盖：设此项则 parse/hypothesis/rewrite 共用该模型（DashScope key/端点）；"
        "不设则各子智能体按 .env 的 <NODE>_LLM_MODEL / DASHSCOPE_MODEL 节点规则各自解析",
    )
    parser.add_argument(
        "--prompt",
        default="",
        help="用户修订提示词（写入 session_context.user_prompt，贯穿全链只读）",
    )
    args = parser.parse_args(argv)

    from dotenv import load_dotenv

    load_dotenv()  # 加载 .env（DASHSCOPE_API_KEY / HYPOARGUS_PG_DSN / DOC_PARSE_BASE_URL 等）
    raw = _read_input(args.input)
    # PDF → markdown：parser 只吃 markdown/text bytes（partition_sections 按 # 标题切节段），
    # PDF 经外部 POST /api/parse 转成 markdown 再进流水线。非 PDF（txt/md/docx 走原字节）。
    if args.input and args.input != "-" and args.input.lower().endswith(".pdf"):
        from infra.doc_parse import parse_pdf_to_markdown

        result = parse_pdf_to_markdown(raw, filename=os.path.basename(args.input))
        md = result.markdown
        raw = md.encode("utf-8")
        print(f"📥 PDF→markdown：{len(raw)} 字节，经 {os.environ.get('DOC_PARSE_BASE_URL', '默认')} /api/parse", file=sys.stderr)
    session_id = os.environ.get("HYPOARGUS_SESSION_ID") or str(uuid.uuid4())
    ctx = SessionContext(
        session_id=session_id,
        user_id=os.environ.get("HYPOARGUS_USER_ID", ""),
        current_time=datetime.now(),
        user_prompt=args.prompt,
    )
    # Windows 上 Python 默认用 ProactorEventLoop,但 psycopg async 模式跟它不兼容
    # (AsyncPostgresSaver 的 connection.connect() 会抛 InterfaceError)。
    # 切到 SelectorEventLoop 即可,见 https://www.psycopg.org/psycopg3/docs/advanced/async.html
    if sys.platform == "win32":
        import asyncio as _asyncio

        _asyncio.set_event_loop_policy(_asyncio.WindowsSelectorEventLoopPolicy())

    report = asyncio.run(
        arun_real_pipeline(
            raw,
            chat_model=build_qwen_chat_model(args.model) if args.model else None,
            session_context=ctx,
            session_config=_build_session_config(session_id),
        )
    )
    _write_output(args.output, report.final_document)

    diagnostics = dict(report.rewrite_diagnostics or {})
    if diagnostics:
        total = int(diagnostics.get("total_paragraph_count", 0) or 0)
        content = int(diagnostics.get("content_paragraph_count", 0) or 0)
        substantive = int(diagnostics.get("substantive_rewrite_count", 0) or 0)
        minor = int(diagnostics.get("editorial_minor_count", 0) or 0)
        failed = int(diagnostics.get("failed_rewrite_count", 0) or 0)
        no_op = int(diagnostics.get("no_op_rewrite_count", 0) or 0)
        llm_calls = int(diagnostics.get("rewrite_llm_call_count", 0) or 0)
        retries = int(diagnostics.get("quality_retry_count", 0) or 0)
        initial_rejected = int(
            diagnostics.get("initial_generation_rejected_count", 0) or 0
        )
        deterministic = int(
            diagnostics.get("deterministic_structural_count", 0) or 0
        )
        fallback_attempted = int(
            diagnostics.get("fallback_attempted_count", 0) or 0
        )
        audited_skips = int(diagnostics.get("audited_skip_count", 0) or 0)
        coverage = float(diagnostics.get("rewrite_coverage_rate", 0.0) or 0.0)
        content_rate = float(diagnostics.get("paragraph_rewrite_rate", 0.0) or 0.0)
        generated_hypotheses = int(diagnostics.get("generated_hypothesis_count", 0) or 0)
        searched_hypotheses = int(diagnostics.get("searched_hypothesis_count", 0) or 0)
        judged_hypotheses = int(diagnostics.get("judged_hypothesis_count", 0) or 0)
        applied_hypotheses = int(diagnostics.get("applied_hypothesis_count", 0) or 0)
        action_rate = float(diagnostics.get("hypothesis_action_rate", 0.0) or 0.0)
        external_generated = int(diagnostics.get("generated_external_hypothesis_count", 0) or 0)
        external_applied = int(diagnostics.get("applied_external_hypothesis_count", 0) or 0)
        external_rate = float(diagnostics.get("external_hypothesis_action_rate", 0.0) or 0.0)
        internal_generated = int(diagnostics.get("generated_internal_hypothesis_count", 0) or 0)
        internal_applied = int(diagnostics.get("applied_internal_hypothesis_count", 0) or 0)
        rule_fallback = int(diagnostics.get("paragraph_rule_fallback_count", 0) or 0)
        llm_generated = int(diagnostics.get("paragraph_proposal_llm_accepted_count", 0) or 0)
        generation_errors = list(diagnostics.get("hypothesis_generation_errors", []) or [])
        without_hypothesis = int(diagnostics.get("substantive_without_hypothesis_count", 0) or 0)
        action_executor_calls = int(diagnostics.get("action_executor_call_count", 0) or 0)
        action_executor_successes = int(diagnostics.get("action_executor_success_count", 0) or 0)
        acceptance_target_met = bool(diagnostics.get("acceptance_target_met", True))
        acceptance_failures = list(diagnostics.get("acceptance_failures", []) or [])
        print(
            "📈 Rewrite summary: "
            f"total={total}, content={content}, substantive={substantive}, "
            f"minor={minor}, failed={failed}, no_op={no_op}, "
            f"coverage={coverage:.2%}, content_rate={content_rate:.2%}, "
            f"llm_calls={llm_calls}, retries={retries}, "
            f"initial_rejected={initial_rejected}, deterministic={deterministic}, "
            f"fallback_attempted={fallback_attempted}, audited_skips={audited_skips}, "
            f"action_executor={action_executor_successes}/{action_executor_calls}",
            file=sys.stderr,
        )
        print(
            "🧪 Hypothesis funnel: "
            f"generated={generated_hypotheses}, searched={searched_hypotheses}, "
            f"judged={judged_hypotheses}, applied={applied_hypotheses}, "
            f"action_rate={action_rate:.2%}, "
            f"external={external_applied}/{external_generated} ({external_rate:.2%}), "
            f"paragraph_llm={llm_generated}, rule_external_candidates={rule_fallback}, "
            f"internal={internal_applied}/{internal_generated}, "
            f"substantive_without_hypothesis={without_hypothesis}",
            file=sys.stderr,
        )
        if not acceptance_target_met:
            print(
                "⚠️ Rewrite KPI target not met; result and trace were preserved for diagnosis: "
                + "; ".join(str(value) for value in acceptance_failures),
                file=sys.stderr,
            )
        if external_generated == 0:
            print(
                "❌ No external hypothesis was generated; this run is invalid.",
                file=sys.stderr,
            )
        if searched_hypotheses != external_generated:
            print(
                "❌ Not every external hypothesis reached SearchAgent: "
                f"searched={searched_hypotheses}, generated={external_generated}.",
                file=sys.stderr,
            )
        if internal_generated or deterministic:
            print(
                "❌ Deprecated internal/deterministic substantive path was used; "
                "this run is invalid.",
                file=sys.stderr,
            )
        if generation_errors:
            print(
                f"⚠️ Hypothesis generation reported {len(generation_errors)} errors; "
                "see rewrite_diagnostics.hypothesis_generation_errors.",
                file=sys.stderr,
            )
        if total and not 0.60 <= coverage <= 0.80:
            print(
                "⚠️ Full-document substantive rewrite coverage is outside the 60%–80% acceptance range.",
                file=sys.stderr,
            )
        if generated_hypotheses and action_rate < 0.60:
            print(
                "⚠️ Hypothesis-driven text application rate is below the 60% acceptance floor.",
                file=sys.stderr,
            )
        if external_generated and external_rate < 0.60:
            print(
                "⚠️ External Search/Judgment Hypothesis application rate is below 60%; do not use internal hypotheses to hide this metric.",
                file=sys.stderr,
            )
        if without_hypothesis:
            print(
                "❌ Substantive rewrites without Hypothesis were detected.",
                file=sys.stderr,
            )

    for err in report.errors:
        print(err, file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
