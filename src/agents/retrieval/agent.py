"""检索 Agent 编排：真实适配器 ``real_retrieval`` + daemon worker loop + 延迟单例。

PRD §Q4（loop-affine 纠偏）：vendored V12 的 ``VolcanoWebSearchClient`` /
``BishengRetrieveClient`` 首次请求即绑当时 loop（loop-affine）。故「singleton runtime + 每次节点
调用 ``asyncio.run(runtime.ainvoke(...))``」会坏——spine 里 ``create_real_agents`` 跑在
uvicorn loop、client 绑之；retrieval 节点在 LangGraph threadpool worker 无 loop、``asyncio.run``
开新 loop → ``attached to a different loop``。

决议（(i) 零框架改动）：适配器自持一条**专用长驻 daemon worker event loop**（独立线程
``loop.run_forever()``），runtime 在 worker loop 上建单例（httpx client 首请求即绑 worker loop）；
retrieval 节点（同步 ``NodeFn``、threadpool、无 loop）经
``asyncio.run_coroutine_threadsafe(runtime.ainvoke(payload), worker_loop).result(timeout)``
同步桥接——非-loop 线程向长驻 loop 投递协程的正典，``NodeFn`` 类型不动。

spine（长驻 uvicorn）只建一次 agents → runtime 进程级单例、跨所有请求复用（无 per-request
泄漏、无 loop-bind 炸点）。关闭：worker 线程作 daemon、进程退出即死、OS 回收 socket
（与既有 ``build_qwen_chat_model()`` 不 ``aclose`` 先例同形）；可选 ``atexit`` 尽力 ``aclose()``
（**住在适配器、不碰框架**）。
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import os
import re
import threading
from functools import partial
from time import perf_counter
from typing import Any, cast

from search_agent.evidence_retrieval.public_contracts import SearchAgentOutputState

from agents.retrieval.contract import (
    FakeSearchAgentRuntime,
    RetrievalOutcome,
    RetrievalRuntime,
    build_search_agent_payload,
    map_citations,
    map_decisions,
    map_retrieval_diagnostics,
)
from agents.retrieval.evidence_packet import (
    build_verified_evidence_packet,
    packet_metrics,
)
from agents.retrieval.source_quality import (
    SourceFilterMetrics,
    filter_web_bundle_sources,
    web_source_blacklist_reason,
)
from domain import (
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSourceConfidence,
    Argument,
    Hypothesis,
    ParagraphRecord,
    SessionContext,
    TimeRange,
    VerificationRoute,
)
from infra.retrieval import Source

__all__ = [
    "real_retrieval",
    "build_real_retrieval",
    "real_rewrite_recovery",
    "build_real_rewrite_recovery",
    "lazy_search_agent_runtime",
    "RetrievalRuntime",
    "FakeSearchAgentRuntime",
    "map_citations",
    "build_search_agent_payload",
]


# --------------------------------------------------------------------------- #
# daemon worker event loop（进程级单例、独立线程）
# --------------------------------------------------------------------------- #

_WORKER_LOOP: asyncio.AbstractEventLoop | None = None
_WORKER_THREAD: threading.Thread | None = None
_WORKER_LOCK = threading.Lock()


def _get_worker_loop() -> asyncio.AbstractEventLoop:
    """返回专用长驻 daemon worker event loop（首调惰性起独立线程 ``run_forever``）。

    非-loop 线程（LangGraph threadpool worker / 测试主线程）经
    :func:`asyncio.run_coroutine_threadsafe` 向本 loop 投递协程、同步 ``.result(timeout)`` 桥接。
    线程作 daemon、进程退出即死、OS 回收 socket（不碰框架 shutdown 钩子）。
    """

    global _WORKER_LOOP, _WORKER_THREAD
    if _WORKER_LOOP is not None and not _WORKER_LOOP.is_closed():
        return _WORKER_LOOP
    with _WORKER_LOCK:
        if _WORKER_LOOP is not None and not _WORKER_LOOP.is_closed():
            return _WORKER_LOOP
        loop = asyncio.new_event_loop()
        thread = threading.Thread(
            target=loop.run_forever,
            name="hypoargus-retrieval-worker",
            daemon=True,
        )
        thread.start()
        _WORKER_LOOP = loop
        _WORKER_THREAD = thread
        return loop


# --------------------------------------------------------------------------- #
# 延迟单例 proxy：在 worker loop 上建 vendored SearchAgentRuntime（生产 runtime）
# --------------------------------------------------------------------------- #


def _ensure_search_agent_llm_env() -> None:
    """按节点规则解析检索子智能体（SearchAgent）共享 LLM，populate bare ``LLM_*`` 供 V12 读。

    V12 vendored 包硬读 bare ``LLM_KEY``/``LLM_BASE_URL``/``LLM_MODEL``
    （``OpenAICompatibleChatClient.from_env``）。本 helper 经
    :func:`infra.llm_provider.resolve_node_llm` 按节点规则解析 ``SEARCH_AGENT_LLM_*``
    （未配置则回退主智能体 DashScope 配置），再 populate bare ``LLM_*``。

    bare ``LLM_*`` 仅为 V12 的内部管道变量、不再是用户配置口——节点规则下检索子智能体的
    用户配置口是 ``SEARCH_AGENT_LLM_*``。三者皆空（无 ``SEARCH_AGENT_LLM_*``、无
    ``DASHSCOPE_API_KEY``）→ ``LLM_KEY`` 落空串 → V12 ``from_env`` 返 None → 抛
    :class:`SearchAgentConfigurationError`（Structured Intent 既启用、无任何 LLM 可用即应硬失败，
    非掩盖）；gated 运行（e2e 闸门要求 ``DASHSCOPE_API_KEY``）不会触达此分支。
    """

    from infra.llm_provider import resolve_node_llm

    cfg = resolve_node_llm("SEARCH_AGENT")
    os.environ["LLM_KEY"] = cfg.api_key
    os.environ["LLM_BASE_URL"] = cfg.base_url
    os.environ["LLM_MODEL"] = cfg.model


class _LazySearchAgentRuntime:
    """生产 :class:`RetrievalRuntime`：首 ``ainvoke`` 在 worker loop 上延迟建
    capability-split ``SearchAgentRuntime`` 单例、跨请求复用。

    HypoArgus 集成同时启用 Structured Intent LLM 与 SearchAgent Evidence Judge，使用
    ``judged`` 输出模式。HypoArgus 的 ``decision_apply`` 只映射 SearchAgent 的事实裁决，
    再执行 Merge / Impact / Consistency，不重复调用事实 Judgment LLM。四个
    httpx client 与共享 LLM client 都在 worker loop 上构造并跨请求复用。本 proxy 的
    ``ainvoke`` 经 :func:`run_coroutine_threadsafe` 在同一 loop 上执行，无 loop-bind 炸点。

    ``TaskDecision`` 与 ``CitationRecord`` 分别经 ``map_decisions`` / ``map_citations``
    保持稳定 id 绑定后进入主图。
    """

    def __init__(self) -> None:
        self._runtime: Any = None
        self._lock = threading.Lock()

    def _get_runtime(self) -> Any:
        from search_agent.api import SearchAgentRuntime

        runtime = self._runtime
        if runtime is None:
            with self._lock:
                runtime = self._runtime
                if runtime is None:
                    # 构造在 worker loop（本 ainvoke 即跑在 worker loop 上）。
                    # 先解析子智能体 LLM 配置（未配置则回退主智能体 DashScope LLM）。
                    _ensure_search_agent_llm_env()
                    runtime = SearchAgentRuntime.from_env(
                        structured_intent_llm_enabled=True,
                        evidence_judge_llm_enabled=True,
                        evidence_output_mode="judged",
                        callbacks=[],  # skip V12's auto langfuse — host (HypoArgus) injects its own via contextvar
                    )
                    self._runtime = runtime
        return runtime

    async def _get_runtime_async(self) -> Any:
        """Create the loop-affine vendored runtime on its worker loop.

        The full-document adapter already enters through the worker loop, but
        the synchronous single-paragraph API calls ``ainvoke`` directly from
        the request loop.  Constructing the runtime before crossing that
        boundary would bind Redis/httpx clients to the wrong event loop.
        """

        worker_loop = _get_worker_loop()
        if asyncio.get_running_loop() is worker_loop:
            return self._get_runtime()
        future = asyncio.run_coroutine_threadsafe(
            self._ensure_runtime_on_worker(),
            worker_loop,
        )
        await asyncio.wrap_future(future)
        return self._runtime

    async def _ensure_runtime_on_worker(self) -> Any:
        return self._get_runtime()

    async def _isolated_invoke(
        self,
        awaitable: Any,
        *,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # PRD §Q4 收尾：vendored 检索子图是 stateless/one-shot，绝不可继承主图 orchestrator
        # 的 checkpointer。但 ``run_coroutine_threadsafe`` 会把调用方（主图 threadpool worker、
        # ``var_child_runnable_config`` 已装主图含 AsyncPostgresSaver 的 config）的 contextvar
        # 拷进 worker loop；子图 ``self._graph.ainvoke({"input": ...})`` 无显式 config 时经
        # ``ensure_config`` 取该 leaked config → ``_defaults`` 解析出主图 saver（loop-affine、
        # 绑 uvicorn loop）→ worker loop 上 ``aget_tuple`` 取其 ``asyncio.Lock`` →
        # ``bound to a different event loop``（web-only：CLI/pytest 单 loop 不触发）。
        #
        # 解决方案：取 parent config、过滤保留 callbacks（langfuse handler）、丢弃 configurable
        # （saver / thread_id）和 metadata / tags，把过滤后的 config 写回 contextvar。V12 子图
        # 经 ``ensure_config`` 读 contextvar 拿到只有 callbacks 的 config → langfuse handler 共享
        # 主 trace、saver 不泄漏。比原 ``set(None)`` 更优：原方案彻底丢 callbacks 导致 V12 子图
        # 不进主 trace（要单独去 langfuse 找另一条 evidence_retrieval trace 拼起来看）。
        from langchain_core.runnables.config import var_child_runnable_config

        parent_config = var_child_runnable_config.get()
        explicit_callbacks = (config or {}).get("callbacks") or []
        parent_callbacks = (parent_config or {}).get("callbacks") or []
        callbacks = explicit_callbacks or parent_callbacks
        filtered_config = {"callbacks": callbacks} if callbacks else None
        token = var_child_runnable_config.set(filtered_config)
        try:
            return cast(dict[str, Any], await awaitable)
        finally:
            var_child_runnable_config.reset(token)

    async def ainvoke(
        self,
        payload: Any,
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        worker_loop = _get_worker_loop()
        if asyncio.get_running_loop() is worker_loop:
            runtime = self._get_runtime()
            return await self._isolated_invoke(
                runtime.ainvoke(payload),
                config=config,
            )
        future = asyncio.run_coroutine_threadsafe(
            self._ainvoke_on_worker(payload, config=config),
            worker_loop,
        )
        return cast(dict[str, Any], await asyncio.wrap_future(future))

    async def ainvoke_batch(
        self,
        payloads: list[Any],
        config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        worker_loop = _get_worker_loop()
        if asyncio.get_running_loop() is worker_loop:
            runtime = self._get_runtime()
            return await self._isolated_invoke(
                runtime.ainvoke_batch(payloads),
                config=config,
            )
        future = asyncio.run_coroutine_threadsafe(
            self._ainvoke_batch_on_worker(payloads, config=config),
            worker_loop,
        )
        return cast(dict[str, Any], await asyncio.wrap_future(future))

    def persist_selected_structured_results_sync(
        self,
        *,
        job_id: str,
        provisional_results: list[dict[str, Any]],
        selected_result_ids: list[str],
    ) -> dict[str, Any]:
        """Persist selection on the same worker loop that owns the Redis client."""

        worker_loop = _get_worker_loop()
        future = asyncio.run_coroutine_threadsafe(
            self._persist_selected_on_worker(
                job_id=job_id,
                provisional_results=provisional_results,
                selected_result_ids=selected_result_ids,
            ),
            worker_loop,
        )
        return cast(dict[str, Any], future.result())

    async def _persist_selected_on_worker(
        self,
        *,
        job_id: str,
        provisional_results: list[dict[str, Any]],
        selected_result_ids: list[str],
    ) -> dict[str, Any]:
        runtime = self._get_runtime()
        return cast(
            dict[str, Any],
            await runtime.persist_selected_structured_results(
                job_id=job_id,
                provisional_results=provisional_results,
                selected_result_ids=selected_result_ids,
            ),
        )

    async def _ainvoke_on_worker(
        self,
        payload: Any,
        *,
        config: dict[str, Any] | None,
    ) -> dict[str, Any]:
        runtime = self._get_runtime()
        return await self._isolated_invoke(
            runtime.ainvoke(payload),
            config=config,
        )

    async def _ainvoke_batch_on_worker(
        self,
        payloads: list[Any],
        *,
        config: dict[str, Any] | None,
    ) -> dict[str, Any]:
        runtime = self._get_runtime()
        return await self._isolated_invoke(
            runtime.ainvoke_batch(payloads),
            config=config,
        )

    async def aclose(self) -> None:
        runtime = self._runtime
        if runtime is None:
            return
        worker_loop = _get_worker_loop()
        if asyncio.get_running_loop() is worker_loop:
            await runtime.aclose()
        else:
            # The runtime and all loop-affine clients (including Redis) were
            # created on the daemon worker loop.  Shutdown must run there too.
            future = asyncio.run_coroutine_threadsafe(runtime.aclose(), worker_loop)
            await asyncio.wrap_future(future)
        self._runtime = None


_LAZY_RUNTIME: _LazySearchAgentRuntime | None = None


def lazy_search_agent_runtime() -> RetrievalRuntime:
    """返回进程级单例延迟 proxy（生产 runtime holder、PRD §Q4 进程级单例）。

    供 :func:`create_real_agents` 的 ``retrieval_runtime`` 注入（spine / CLI 同源）；多次调用
    返回同一实例→ runtime 跨所有请求复用、无 per-request 泄漏。
    """

    global _LAZY_RUNTIME
    if _LAZY_RUNTIME is None:
        _LAZY_RUNTIME = _LazySearchAgentRuntime()
    return _LAZY_RUNTIME


# --------------------------------------------------------------------------- #
# 同步桥接：async runtime.ainvoke ← 经 worker loop → 同步结果
# --------------------------------------------------------------------------- #


def _invoke_sync(runtime: RetrievalRuntime, payload: Any) -> Any:
    """在调用方无运行 loop 的前提下，经 worker loop 同步拿到 ``runtime.ainvoke`` 结果。

    正典 ``run_coroutine_threadsafe``：把 async ``ainvoke`` 投递到长驻 worker loop、本线程
    阻塞 ``.result()``。调用方（LangGraph threadpool worker / 测试主线程）无运行 loop
    亦不炸——不取 ``asyncio.run``（会开新 loop、与 loop-affine client 冲突）。
    """

    loop = _get_worker_loop()
    future = asyncio.run_coroutine_threadsafe(runtime.ainvoke(payload), loop)
    return future.result()


async def _ainvoke_batch_compatible(
    runtime: RetrievalRuntime,
    payloads: list[Any],
) -> dict[str, Any]:
    batch = getattr(runtime, "ainvoke_batch", None)
    if callable(batch):
        return cast(dict[str, Any], await batch(payloads))

    # Third-party test/runtime compatibility: still fan out active paragraphs
    # concurrently and cross the worker-loop bridge only once.
    semaphore = asyncio.Semaphore(8)

    async def invoke(payload: Any) -> dict[str, Any]:
        async with semaphore:
            return cast(dict[str, Any], await runtime.ainvoke(payload))

    outputs = await asyncio.gather(*(invoke(payload) for payload in payloads))
    return {
        "request_id": getattr(payloads[0], "request_id", "req") if payloads else "req",
        "document_id": getattr(payloads[0], "document_id", "doc") if payloads else "doc",
        "outputs": outputs,
        "diagnostic_output": {"flow_metrics": {}, "errors": []},
    }


def _invoke_batch_sync(
    runtime: RetrievalRuntime,
    payloads: list[Any],
) -> dict[str, Any]:
    loop = _get_worker_loop()
    future = asyncio.run_coroutine_threadsafe(_ainvoke_batch_compatible(runtime, payloads), loop)
    return cast(dict[str, Any], future.result())


def _merge_ai_search_bundles(rows: list[dict[str, Any]]) -> dict[str, AISearchEvidenceBundle]:
    merged: dict[str, AISearchEvidenceBundle] = {}
    for raw in rows:
        try:
            bundle = AISearchEvidenceBundle.model_validate(raw)
        except Exception:
            continue
        current = merged.get(bundle.item_id)
        if current is None:
            merged[bundle.item_id] = bundle
            continue
        source_ids = list(dict.fromkeys([*current.source_ids, *bundle.source_ids]))
        source_urls = list(dict.fromkeys([*current.source_urls, *bundle.source_urls]))
        sources = {row.source_id: row for row in current.sources}
        for row in bundle.sources:
            sources.setdefault(row.source_id, row)
        answer = current.answer or bundle.answer
        metadata = {**current.metadata, **bundle.metadata}
        provider_candidate_rows = [
            row
            for row in [
                *list(current.metadata.get("provider_candidate_rows") or []),
                *list(bundle.metadata.get("provider_candidate_rows") or []),
            ]
            if isinstance(row, dict)
        ]
        if provider_candidate_rows:
            unique_provider_rows: list[dict[str, Any]] = []
            seen_provider_rows: set[tuple[str, str]] = set()
            for row in provider_candidate_rows:
                key = (
                    str(row.get("url") or "").strip(),
                    str(row.get("candidate_id") or "").strip(),
                )
                if key in seen_provider_rows:
                    continue
                seen_provider_rows.add(key)
                unique_provider_rows.append(dict(row))
            metadata["provider_candidate_rows"] = unique_provider_rows
        evidence_type = (
            AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
            if source_urls
            else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
            if answer
            else current.evidence_type
        )
        source_confidence = (
            AISearchSourceConfidence.MULTI_SOURCE
            if source_urls
            else AISearchSourceConfidence.ANSWER_ONLY
            if answer
            else current.source_confidence
        )
        merged[bundle.item_id] = current.model_copy(
            update={
                "paragraph_id": current.paragraph_id or bundle.paragraph_id,
                "task_id": current.task_id or bundle.task_id,
                "query_id": current.query_id or bundle.query_id,
                "query": current.query or bundle.query,
                "target_text": current.target_text or bundle.target_text,
                "answer": answer,
                "sources": list(sources.values()),
                "source_ids": source_ids,
                "source_urls": source_urls,
                "metadata": metadata,
                "evidence_type": evidence_type,
                "source_confidence": source_confidence,
            }
        )
    return merged


def _execution_task_to_item_id(
    outputs: list[SearchAgentOutputState],
) -> dict[str, str]:
    return {
        str(result.task_id): str(result.item_id)
        for output in outputs
        for result in output.results
        if result.task_id and result.item_id
    }


def _normalized_query_for_audit(value: object) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value or "").casefold())


def _query_handoff_ledger(
    payloads: list[Any],
    *,
    outputs: list[SearchAgentOutputState],
    diagnostic: dict[str, Any],
    task_by_id: dict[str, Hypothesis],
) -> list[dict[str, Any]]:
    """Record the exact Hypothesis query and every provider query attempted."""

    rows: dict[str, dict[str, Any]] = {}
    for payload in payloads:
        paragraph = payload.paragraph
        for item in paragraph.reverse_items:
            task_id = str(item.item_id)
            task = task_by_id.get(task_id)
            final_query = str(item.retrieval_query or "").strip()
            rows[task_id] = {
                "task_id": task_id,
                "item_id": task_id,
                "paragraph_id": str(paragraph.paragraph_id),
                "hypothesis_query": str(
                    (task.verification_query if task is not None else "") or ""
                ).strip(),
                "query": final_query,
                "final_query": final_query,
                "query_preserved": bool(final_query),
                "provider_queries": [],
                "provider_query_ids": [],
                "provider_query_records": [],
                "provider_query_truncation_applied": False,
                "provider_query_truncations": [],
                "dispatch_status": "DISPATCHED",
            }

    execution_to_item = _execution_task_to_item_id(outputs)
    web_task = dict(dict(diagnostic.get("flow_metrics") or {}).get("web_task") or {})
    for execution_task_id, raw_metrics in web_task.items():
        item_id = execution_to_item.get(str(execution_task_id), "")
        if not item_id or item_id not in rows or not isinstance(raw_metrics, dict):
            continue
        query_rows = [
            row
            for row in list(raw_metrics.get("query_variant_list") or [])
            if isinstance(row, dict)
        ]
        for round_row in list(raw_metrics.get("rounds") or []):
            if isinstance(round_row, dict):
                query_rows.extend(
                    row
                    for row in list(round_row.get("query_variant_list") or [])
                    if isinstance(row, dict)
                )
        provider_queries = list(
            dict.fromkeys(
                str(row.get("query") or "").strip()
                for row in query_rows
                if str(row.get("query") or "").strip()
            )
        )
        provider_query_ids = list(
            dict.fromkeys(
                str(row.get("query_id") or "").strip()
                for row in query_rows
                if str(row.get("query_id") or "").strip()
            )
        )
        rows[item_id]["execution_task_id"] = str(execution_task_id)
        rows[item_id]["provider_queries"] = provider_queries
        rows[item_id]["provider_query_ids"] = provider_query_ids
        provider_query_records = [
            {
                "query_id": str(row.get("query_id") or ""),
                "query": str(row.get("query") or ""),
                "purpose": str(row.get("purpose") or ""),
                "original_query": str(row.get("original_query") or ""),
                "provider_limit": row.get("provider_limit"),
                "truncation_applied": bool(row.get("truncation_applied")),
                "truncation_reason": str(row.get("truncation_reason") or ""),
            }
            for row in query_rows
        ]
        rows[item_id]["provider_query_records"] = provider_query_records
        expected = _normalized_query_for_audit(rows[item_id]["final_query"])
        matched = next(
            (
                value
                for value in provider_queries
                if expected and _normalized_query_for_audit(value) == expected
            ),
            "",
        )
        safe_truncations = [
            record
            for record in provider_query_records
            if record["truncation_applied"]
            and record["truncation_reason"] == "PROVIDER_QUERY_MAX_LENGTH"
            and isinstance(record["provider_limit"], int)
            and int(record["provider_limit"]) > 0
            and len(record["query"]) <= int(record["provider_limit"])
            and _normalized_query_for_audit(record["original_query"]) == expected
            and _normalized_query_for_audit(record["original_query"]).startswith(
                _normalized_query_for_audit(record["query"])
            )
        ]
        rows[item_id]["normalized_provider_query_match"] = matched
        rows[item_id]["provider_query_truncation_applied"] = bool(safe_truncations)
        rows[item_id]["provider_query_truncations"] = safe_truncations
        rows[item_id]["query_preserved"] = bool(matched or safe_truncations)
    return list(rows.values())


def _candidate_url_ledger(
    *,
    raw_bundles: dict[str, AISearchEvidenceBundle],
    admitted_bundles: dict[str, AISearchEvidenceBundle],
    legacy_citations: dict[str, list[Source]],
    external_task_ids: list[str],
) -> list[dict[str, Any]]:
    """Audit every returned URL, including deterministic exclusions and misses."""

    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for task_id, bundle in raw_bundles.items():
        admitted = admitted_bundles.get(task_id)
        admitted_ids = {
            str(source.source_id) for source in (admitted.sources if admitted else [])
        }
        admitted_urls = {
            str(source.url or "").strip()
            for source in (admitted.sources if admitted else [])
            if str(source.url or "").strip()
        }
        bundle_source_by_id = {
            str(source.source_id or ""): source for source in bundle.sources
        }
        bundle_source_by_url = {
            str(source.url or "").strip(): source
            for source in bundle.sources
            if str(source.url or "").strip()
        }
        for raw in list(bundle.metadata.get("provider_candidate_rows") or []):
            if not isinstance(raw, dict):
                continue
            url = str(raw.get("url") or "").strip()
            if not url:
                continue
            source_id = str(
                raw.get("candidate_id") or raw.get("provider_source_id") or ""
            )
            key = (task_id, url, source_id)
            if key in seen:
                continue
            seen.add(key)
            normalization_accepted = bool(raw.get("normalization_accepted"))
            source = bundle_source_by_id.get(source_id) or bundle_source_by_url.get(url)
            blacklist_reason = web_source_blacklist_reason(source) if source else None
            loaded = bool(
                normalization_accepted
                and source is not None
                and blacklist_reason is None
                and (source_id in admitted_ids or url in admitted_urls)
            )
            rows.append(
                {
                    "task_id": task_id,
                    "item_id": task_id,
                    "paragraph_id": bundle.paragraph_id,
                    "query_id": bundle.query_id,
                    "query": bundle.query,
                    "candidate_id": source_id,
                    "candidate_kind": "WEB_URL",
                    "source_id": source_id,
                    "url": url,
                    "title": str(raw.get("title") or (source.title if source else "")),
                    "provider": str(bundle.metadata.get("provider") or "web"),
                    "provider_rank": raw.get("provider_rank"),
                    "loaded_to_judgment": loaded,
                    "not_loaded_reason": (
                        ""
                        if loaded
                        else str(raw.get("normalization_exclusion_reason") or "")
                        or blacklist_reason
                        or (
                            "SOURCE_DETAILS_MISSING"
                            if source is None
                            else "DETERMINISTIC_SOURCE_FILTER"
                        )
                    ),
                }
            )
        source_row_urls: set[str] = set()
        for source in bundle.sources:
            source_id = str(source.source_id or "")
            url = str(source.url or "").strip()
            if url:
                source_row_urls.add(url)
            key = (task_id, url, source_id)
            if key in seen:
                continue
            seen.add(key)
            blacklist_reason = web_source_blacklist_reason(source)
            loaded = bool(
                url
                and blacklist_reason is None
                and (source_id in admitted_ids or url in admitted_urls)
            )
            rows.append(
                {
                    "task_id": task_id,
                    "item_id": task_id,
                    "paragraph_id": bundle.paragraph_id,
                    "query_id": bundle.query_id,
                    "query": bundle.query,
                    "candidate_id": source_id,
                    "candidate_kind": "WEB_URL",
                    "source_id": source_id,
                    "url": url,
                    "title": source.title,
                    "provider": str(
                        source.metadata.get("provider")
                        or bundle.metadata.get("provider")
                        or "web"
                    ),
                    "loaded_to_judgment": loaded,
                    "not_loaded_reason": (
                        ""
                        if loaded
                        else blacklist_reason
                        or ("MISSING_SOURCE_URL" if not url else "DETERMINISTIC_SOURCE_FILTER")
                    ),
                }
            )

        # Some provider/runtime envelopes expose a complete source_urls array
        # while omitting a corresponding rich source row.  Those URLs are still
        # provider-returned candidates and must remain reconstructable in the
        # ledger instead of disappearing during bundle validation/projection.
        for index, raw_url in enumerate(bundle.source_urls):
            url = str(raw_url or "").strip()
            if not url or url in source_row_urls:
                continue
            source_id = (
                str(bundle.source_ids[index])
                if index < len(bundle.source_ids) and bundle.source_ids[index]
                else f"url-only-{hashlib.sha256(url.encode('utf-8')).hexdigest()[:20]}"
            )
            key = (task_id, url, source_id)
            if key in seen:
                continue
            seen.add(key)
            loaded = url in admitted_urls
            rows.append(
                {
                    "task_id": task_id,
                    "item_id": task_id,
                    "paragraph_id": bundle.paragraph_id,
                    "query_id": bundle.query_id,
                    "query": bundle.query,
                    "candidate_id": source_id,
                    "candidate_kind": "WEB_URL",
                    "source_id": source_id,
                    "url": url,
                    "title": "",
                    "provider": str(bundle.metadata.get("provider") or "web"),
                    "loaded_to_judgment": loaded,
                    "not_loaded_reason": (
                        "" if loaded else "SOURCE_DETAILS_MISSING"
                    ),
                }
            )

    for task_id, sources in legacy_citations.items():
        for source in sources:
            url = str(source.locator or "").strip()
            source_id = str(source.source_id or "")
            key = (task_id, url, source_id)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "task_id": task_id,
                    "item_id": task_id,
                    "candidate_id": source_id,
                    "candidate_kind": "LEGACY_CITATION",
                    "source_id": source_id,
                    "url": url,
                    "title": source.title,
                    "provider": source.origin,
                    "loaded_to_judgment": False,
                    "not_loaded_reason": "LEGACY_CITATION_NOT_LOADED_TO_UNIFIED_JUDGMENT",
                }
            )

    observed = {str(row["task_id"]) for row in rows}
    for task_id in external_task_ids:
        if task_id in observed:
            continue
        rows.append(
            {
                "task_id": task_id,
                "item_id": task_id,
                "candidate_kind": "NO_CANDIDATE",
                "source_id": "",
                "url": "",
                "title": "",
                "provider": "",
                "loaded_to_judgment": False,
                "not_loaded_reason": "NO_CANDIDATE_RETURNED",
            }
        )
    return rows


def _structured_task_ids(rows: list[dict[str, Any]]) -> set[str]:
    return {
        str(task_id)
        for row in rows
        for key in ("origin_task_ids", "task_ids", "target_task_ids")
        for task_id in list(row.get(key) or [])
        if str(task_id)
    }


def _external_task_retrieval_outcomes(
    *,
    external_tasks: list[Hypothesis],
    bundles: dict[str, AISearchEvidenceBundle],
    structured_snapshots: list[dict[str, Any]],
    candidate_ledger: list[dict[str, Any]],
    query_handoff_ledger: list[dict[str, Any]],
    diagnostic: dict[str, Any],
    execution_task_to_item_id: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    structured_ids = _structured_task_ids(structured_snapshots)
    handoff_by_id = {
        str(row.get("task_id") or ""): row for row in query_handoff_ledger
    }
    flow_metrics = dict(diagnostic.get("flow_metrics") or {})
    execution_to_item = dict(execution_task_to_item_id or {})
    raw_errors = [
        *list(diagnostic.get("errors") or []),
        *list(flow_metrics.get("errors") or []),
        *list(flow_metrics.get("ai_search_provider_errors") or []),
    ]
    known_item_ids = {task.hypothesis_id for task in external_tasks}
    errors_by_item: dict[str, list[str]] = {}
    unattributed_errors: list[str] = []

    def add_error(raw_task_id: object, message: str) -> bool:
        execution_id = str(raw_task_id or "").strip()
        item_id = execution_to_item.get(execution_id, execution_id)
        if item_id not in known_item_ids or not message.strip():
            return False
        errors_by_item.setdefault(item_id, []).append(message.strip())
        return True

    for raw in raw_errors:
        if isinstance(raw, dict):
            message = str(raw.get("reason") or raw.get("code") or raw).strip()
            if message and not add_error(
                raw.get("task_id") or raw.get("item_id"),
                message,
            ):
                unattributed_errors.append(message)
            continue
        message = str(raw).strip()
        matched = False
        for execution_id, item_id in execution_to_item.items():
            if execution_id and execution_id in message:
                matched = add_error(item_id, message) or matched
        for item_id in known_item_ids:
            if item_id and item_id in message:
                matched = add_error(item_id, message) or matched
        if message and not matched:
            unattributed_errors.append(message)

    web_task = dict(flow_metrics.get("web_task") or {})
    for execution_id, raw_metrics in web_task.items():
        if not isinstance(raw_metrics, dict):
            continue
        search_errors = dict(raw_metrics.get("search_errors_by_query") or {})
        for query_id, code in search_errors.items():
            message = f"{query_id}:{code}"
            if not add_error(execution_id, message):
                unattributed_errors.append(message)
    unattributed_errors = list(dict.fromkeys(unattributed_errors))
    outcomes: list[dict[str, Any]] = []
    for task in external_tasks:
        task_id = task.hypothesis_id
        bundle = bundles.get(task_id)
        candidate_rows = [
            row for row in candidate_ledger if str(row.get("task_id") or "") == task_id
        ]
        candidate_url_count = len(
            {
                str(row.get("url") or "")
                for row in candidate_rows
                if str(row.get("url") or "")
            }
        )
        answer_present = bool(bundle and str(bundle.answer or "").strip())
        task_errors = list(dict.fromkeys(errors_by_item.get(task_id, [])))
        # A zero-candidate terminal outcome is valid only after a demonstrably
        # complete provider execution.  If the runtime reports a global or
        # unmapped error, we cannot safely assign it to one task, but neither
        # may every candidate-less task be reported as a successful
        # NO_CANDIDATE. Fail closed for those unresolved tasks while preserving
        # positive source/answer/structured outcomes from unaffected tasks.
        if candidate_url_count == 0 and unattributed_errors:
            task_errors.extend(
                f"UNATTRIBUTED_PROVIDER_ERROR:{message}"
                for message in unattributed_errors
            )
        handoff = handoff_by_id.get(task_id, {})
        if handoff and not bool(handoff.get("query_preserved")):
            task_errors.append("QUERY_HANDOFF_NOT_PRESERVED")
        if task_id in structured_ids:
            status = "STRUCTURED_RESULT"
        elif bundle is not None and bundle.sources:
            status = "SOURCE_CANDIDATES"
        elif answer_present:
            status = "ANSWER_ONLY"
        elif task_errors:
            status = "PROVIDER_ERROR"
        else:
            status = "NO_CANDIDATE"
        outcomes.append(
            {
                "task_id": task_id,
                "item_id": task_id,
                "paragraph_id": task.paragraph_id,
                "query": str(handoff.get("final_query") or task.verification_query),
                "status": status,
                "candidate_url_count": candidate_url_count,
                "loaded_candidate_url_count": sum(
                    bool(row.get("loaded_to_judgment")) and bool(row.get("url"))
                    for row in candidate_rows
                ),
                "answer_present": answer_present,
                "structured_result_count": sum(
                    task_id in _structured_task_ids([row])
                    for row in structured_snapshots
                ),
                "provider_query_count": len(handoff.get("provider_queries") or []),
                "provider_errors": list(dict.fromkeys(task_errors)),
            }
        )
    return outcomes


# --------------------------------------------------------------------------- #
# 真实 RetrievalFn 适配器（实现 agents.assembly.RetrievalFn 5 输入 Protocol）
# --------------------------------------------------------------------------- #


def real_retrieval(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    query_time_range: TimeRange,
    session_context: SessionContext,
    paragraph_list: list[ParagraphRecord],
    *,
    runtime: RetrievalRuntime,
) -> RetrievalOutcome:
    """真实检索 ``RetrievalFn``（5 输入、实现 :class:`agents.assembly.RetrievalFn`）。

    流程：per-段构造 ``SearchAgentInputState``（``build_search_agent_payload``、含脱敏 + id 映射）
    → 经 worker loop 同步桥接 ``runtime.ainvoke`` → ``map_citations`` 汇总为
    ``dict[str, list[Source]]``（key=item_id=argument_id/hypothesis_id）。``query_time_range``
    被 V12 自有 scope_guard 承载（语义 scope、非域名白名单），本适配器不另传。

    异常由 :func:`agents.assembly._guarded` 兜底为空 citations + 日志向前（retrieval 节点 build
    闭包）；真实后端未配置 / 未触达任何段时无 citations → tracer-bullet 字节级承诺继续成立。
    """

    # This adapter is the retrieval boundary for the full-document route.
    # Filter again here even when the caller already partitioned the state: a
    # document-internal claim must be structurally unable to reach WEB or
    # Structured, not merely skipped by a planner prompt.
    external_tasks = {
        owner_id: [
            row
            for row in rows
            if row.verification_route is VerificationRoute.EXTERNAL_SEARCH
        ]
        for owner_id, rows in hypotheses.items()
    }
    external_tasks = {owner_id: rows for owner_id, rows in external_tasks.items() if rows}
    payloads = build_search_agent_payload(
        argument_tree,
        external_tasks,
        session_context,
        paragraph_list,
        query_time_range,
    )
    if not payloads:
        return RetrievalOutcome()
    batch_output = _invoke_batch_sync(runtime, payloads)
    diagnostic = dict(batch_output.get("diagnostic_output") or {})
    outputs = [
        SearchAgentOutputState.model_validate(raw) for raw in batch_output.get("outputs", [])
    ]
    citation_projection_started = perf_counter()
    citations: dict[str, list[Source]] = {}
    decisions = {}
    for output in outputs:
        for item_id, sources in map_citations(output).items():
            citations.setdefault(item_id, []).extend(sources)
        decisions.update(map_decisions(output))
    legacy_citations = citations
    diagnostics = map_retrieval_diagnostics(
        diagnostic,
        outputs,
        active_paragraph_count=len(payloads),
    )
    diagnostics.stage_timings_ms["citation_projection"] = int(
        (perf_counter() - citation_projection_started) * 1000
    )
    web_task_metrics = dict(diagnostic.get("flow_metrics") or {}).get("web_task") or {}
    raw_ai_search_bundles = _merge_ai_search_bundles(
        [
            bundle
            for task_metrics in web_task_metrics.values()
            if isinstance(task_metrics, dict)
            for bundle in list(task_metrics.get("ai_search_bundles") or [])
        ]
    )
    ai_search_bundles = raw_ai_search_bundles
    source_filter_metrics = SourceFilterMetrics()
    curated_bundles: dict[str, AISearchEvidenceBundle] = {}
    for item_id, bundle in ai_search_bundles.items():
        filtered, bundle_metrics = filter_web_bundle_sources(
            bundle,
            paragraph=next(
                (
                    row
                    for row in paragraph_list
                    if row.paragraph_id == bundle.paragraph_id
                ),
                None,
            ),
            session_context=session_context,
        )
        source_filter_metrics.add(bundle_metrics)
        # Python owns only deterministic source safety at this boundary.  Keep
        # every non-blacklisted candidate; semantic relevance, cross-region or
        # cross-major transferability, authority sufficiency and information
        # gain are decided once by Unified Judgment.
        curated_bundles[item_id] = filtered
    ai_search_bundles = curated_bundles
    task_by_id = {
        task.hypothesis_id: task
        for rows in external_tasks.values()
        for task in rows
    }
    query_handoff_ledger = _query_handoff_ledger(
        payloads,
        outputs=outputs,
        diagnostic=diagnostic,
        task_by_id=task_by_id,
    )
    for row in query_handoff_ledger:
        bundle = raw_ai_search_bundles.get(str(row.get("task_id") or ""))
        if bundle is None or not bundle.query:
            continue
        provider_queries = list(row.get("provider_queries") or [])
        if bundle.query not in provider_queries:
            provider_queries.append(bundle.query)
        row["provider_queries"] = provider_queries
        expected = _normalized_query_for_audit(row.get("final_query"))
        matched = next(
            (
                value
                for value in provider_queries
                if expected and _normalized_query_for_audit(value) == expected
            ),
            "",
        )
        row["normalized_provider_query_match"] = matched
        row["query_preserved"] = bool(
            matched or row.get("provider_query_truncation_applied")
        )
    verified_bundles: dict[str, AISearchEvidenceBundle] = {}
    packets = []
    for item_id, bundle in ai_search_bundles.items():
        task = next(
            (
                task_by_id.get(candidate_id)
                for candidate_id in (bundle.item_id, bundle.task_id, bundle.query_id)
                if task_by_id.get(candidate_id) is not None
            ),
            None,
        )
        if task is None:
            verified_bundles[item_id] = bundle
            continue
        packet = build_verified_evidence_packet(bundle, task)
        packets.append(packet)
        verified_bundles[item_id] = bundle.model_copy(
            update={"verified_packet": packet}
        )
    ai_search_bundles = verified_bundles
    ai_search_bundles = {
        item_id: bundle
        for item_id, bundle in ai_search_bundles.items()
        if (bundle.answer or "").strip() or bundle.sources
    }
    # The full-document graph consumes raw WEB bundles and Structured snapshots
    # in its sole paragraph-level Judgment stage.  No retrieval-internal model
    # judgment is permitted on this path.
    citations = {}
    decisions = {}
    diagnostics.search_rewrite_bundle_count = len(ai_search_bundles)
    diagnostics.retrieval_internal_judgment_call_count = 0
    diagnostics.search_rewrite_judgment_attempt_count = 0
    diagnostics.search_rewrite_decision_missing_count = 0
    diagnostics.search_rewrite_judgment_failure_count = 0
    diagnostics.search_rewrite_keep_count = 0
    diagnostics.search_rewrite_required_count = 0
    diagnostics.search_rewrite_decision_count = 0
    diagnostics.web_source_count_before_blacklist = (
        source_filter_metrics.web_source_count_before_blacklist
    )
    diagnostics.web_source_count_after_blacklist = (
        source_filter_metrics.web_source_count_after_blacklist
    )
    diagnostics.web_source_blacklist_rejection_count = (
        source_filter_metrics.web_source_blacklist_rejection_count
    )
    diagnostics.web_source_blacklist_rejection_by_reason = (
        source_filter_metrics.web_source_blacklist_rejection_by_reason
    )
    diagnostics.blacklisted_source_rejection_count = (
        source_filter_metrics.web_source_blacklist_rejection_count
    )
    diagnostics.source_applicability_rejection_count = (
        source_filter_metrics.source_applicability_rejection_count
    )
    diagnostics.source_applicability_rejection_by_reason = (
        source_filter_metrics.source_applicability_rejection_by_reason
    )
    for field, value in packet_metrics(packets).items():
        setattr(diagnostics, field, value)
    diagnostics.ai_search_native_include_task_count = len(packets)
    external_task_rows = list(task_by_id.values())
    candidate_url_ledger = _candidate_url_ledger(
        raw_bundles=raw_ai_search_bundles,
        admitted_bundles=ai_search_bundles,
        legacy_citations=legacy_citations,
        external_task_ids=list(task_by_id),
    )
    retrieval_outcomes = _external_task_retrieval_outcomes(
        external_tasks=external_task_rows,
        bundles=ai_search_bundles,
        structured_snapshots=list(diagnostics.structured_snapshots),
        candidate_ledger=candidate_url_ledger,
        query_handoff_ledger=query_handoff_ledger,
        diagnostic=diagnostic,
        execution_task_to_item_id=_execution_task_to_item_id(outputs),
    )
    provider_error_task_ids = {
        str(row.get("task_id") or "")
        for row in retrieval_outcomes
        if str(row.get("status") or "") == "PROVIDER_ERROR"
    }
    for row in candidate_url_ledger:
        if (
            str(row.get("task_id") or "") in provider_error_task_ids
            and row.get("candidate_kind") == "NO_CANDIDATE"
        ):
            row["candidate_kind"] = "PROVIDER_ERROR"
            row["not_loaded_reason"] = "PROVIDER_EXECUTION_FAILED"
    diagnostics.external_search_task_count = len(external_task_rows)
    diagnostics.external_search_dispatched_count = len(query_handoff_ledger)
    diagnostics.external_task_retrieval_outcome_count = len(retrieval_outcomes)
    diagnostics.query_handoff_ledger = query_handoff_ledger
    diagnostics.candidate_url_ledger = candidate_url_ledger
    diagnostics.external_task_retrieval_outcomes = retrieval_outcomes
    return RetrievalOutcome(
        citations=citations,
        decisions=decisions,
        ai_search_bundles=ai_search_bundles,
        diagnostics=diagnostics,
    )


def build_real_retrieval(
    runtime: RetrievalRuntime,
) -> Any:
    """返回绑定 runtime 的 ``RetrievalFn``（``partial(real_retrieval, runtime=...)`` 形）。

    供 MANIFEST retrieval ``real`` 工厂（``partial(_real_retrieval, runtime=d.retrieval_runtime)``
    同 judgment ``partial(judge_and_adjudicate, llm=d.judgment_llm)`` 形）与测试 ``replace`` 注入。
    """

    return partial(
        real_retrieval,
        runtime=runtime,
    )


def real_rewrite_recovery(
    argument_tree: list[Argument],
    hypotheses: dict[str, list[Hypothesis]],
    query_time_range: TimeRange,
    session_context: SessionContext,
    paragraph_list: list[ParagraphRecord],
    hypothesis_ids: list[str],
    *,
    runtime: RetrievalRuntime,
) -> RetrievalOutcome:
    """Run one targeted SearchAgent pass containing selected reverse items only.

    The first retrieval pass already covered every forward and reverse item.
    Recovery therefore removes forward items and unselected hypotheses before
    invoking the same real Web/KB/Structured + Evidence Judge graph.  Verdicts
    and citations still come exclusively from SearchAgent; no gate is lowered
    and no decision is synthesized here.
    """

    selected = set(hypothesis_ids)
    if not selected:
        return RetrievalOutcome()
    # Recovery is a distinct SearchAgent request.  Reusing the first pass
    # request_id made task IDs collide in traces and could make provider/cache
    # diagnostics indistinguishable even though the recovery query is narrower.
    recovery_context = session_context.model_copy(
        update={"session_id": f"{session_context.session_id or 'anonymous'}:rewrite-recovery"}
    )
    payloads = build_search_agent_payload(
        argument_tree,
        hypotheses,
        recovery_context,
        paragraph_list,
        query_time_range,
    )
    targeted = []
    for payload in payloads:
        reverse_items = [
            item for item in payload.paragraph.reverse_items if item.item_id in selected
        ]
        if not reverse_items:
            continue
        targeted.append(
            payload.model_copy(
                update={
                    "paragraph": payload.paragraph.model_copy(
                        update={"forward_items": [], "reverse_items": reverse_items}
                    ),
                    "retrieval_policy": {
                        **dict(payload.retrieval_policy or {}),
                        "rewrite_evidence_recovery": True,
                        "recovery_hypothesis_ids": [item.item_id for item in reverse_items],
                    },
                }
            )
        )
    if not targeted:
        return RetrievalOutcome()

    batch_output = _invoke_batch_sync(runtime, targeted)
    outputs = [
        SearchAgentOutputState.model_validate(raw) for raw in batch_output.get("outputs", [])
    ]
    citation_projection_started = perf_counter()
    citations: dict[str, list[Source]] = {}
    decisions: dict[str, Any] = {}
    for output in outputs:
        for item_id, sources in map_citations(output).items():
            citations.setdefault(item_id, []).extend(sources)
        decisions.update(map_decisions(output))
    diagnostics = map_retrieval_diagnostics(
        dict(batch_output.get("diagnostic_output") or {}),
        outputs,
        active_paragraph_count=len(targeted),
    )
    diagnostics.stage_timings_ms["citation_projection"] = int(
        (perf_counter() - citation_projection_started) * 1000
    )
    return RetrievalOutcome(
        citations=citations,
        decisions=decisions,
        diagnostics=diagnostics,
    )


def build_real_rewrite_recovery(runtime: RetrievalRuntime) -> Any:
    return partial(real_rewrite_recovery, runtime=runtime)


# --------------------------------------------------------------------------- #
# atexit 尽力 aclose（住在适配器、不碰框架）
# --------------------------------------------------------------------------- #


def _atexit_aclose() -> None:
    """进程退出尽力 ``aclose`` runtime + stop worker loop（best-effort、不抛）。"""

    global _LAZY_RUNTIME
    lazy = _LAZY_RUNTIME
    loop = _WORKER_LOOP
    if lazy is not None and loop is not None and not loop.is_closed():
        try:
            asyncio.run_coroutine_threadsafe(lazy.aclose(), loop).result(timeout=5.0)
        except Exception:  # noqa: BLE001 — atexit best-effort、绝不抛
            pass
        try:
            loop.call_soon_threadsafe(loop.stop)
        except Exception:  # noqa: BLE001
            pass


atexit.register(_atexit_aclose)
