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
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import copy_context
from functools import partial
from time import perf_counter
from typing import Any, cast
from urllib.parse import urlparse

from search_agent.evidence_retrieval.public_contracts import SearchAgentOutputState

from agents.retrieval.contract import (
    FakeSearchAgentRuntime,
    RetrievalOutcome,
    RetrievalRuntime,
    SearchRewriteJudgmentLlmClient,
    build_search_agent_payload,
    map_citations,
    map_decisions,
    map_retrieval_diagnostics,
)
from domain import (
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSourceConfidence,
    Argument,
    Hypothesis,
    ParagraphRecord,
    SearchRewriteDecision,
    SearchRewriteType,
    SessionContext,
    TimeRange,
    VerificationRoute,
    ClaimType,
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



_LOW_QUALITY_SOURCE_PATTERNS = (
    "彩票", "博彩", "下载", "八字", "算命", "网赚", "破解", "资源下载",
    "培训广告", "招生广告", "营销软文", "娱乐资讯",
)
_LOW_QUALITY_HOST_PARTS = (
    "bazi", "lottery", "caipiao", "download", "down.", "xz.", "wenku",
    "docin", "360doc", "baijiahao",
)
_TRUSTED_TECHNICAL_HOSTS = (
    "docs.oracle.com", "openjdk.org", "spring.io", "docs.spring.io",
    "developer.android.com", "developer.huawei.com", "harmonyos.com",
    "vuejs.org", "mysql.com", "dev.mysql.com", "docker.com",
    "docs.docker.com", "kubernetes.io", "python.org", "docs.python.org",
    "w3.org", "ietf.org", "iso.org", "github.com",
)
_OFFICIAL_SOURCE_MARKERS = (
    "教育部", "教育厅", "教育局", "人民政府", "政府网", "国家职业教育",
    "职业教育专业教学标准", "职业教育专业目录", "行业标准", "国家标准",
)
_EDUCATION_LEVEL_MARKERS = (
    "高等职业", "高职", "职业教育", "专科", "职业技术学院", "职业学院",
)


def _source_text(source: Any) -> str:
    return " ".join(
        str(value or "")
        for value in (
            getattr(source, "title", ""),
            getattr(source, "site_name", ""),
            getattr(source, "summary", ""),
            getattr(source, "snippet", ""),
            getattr(source, "url", ""),
        )
    )


def _source_quality_score(
    source: Any,
    *,
    bundle: AISearchEvidenceBundle,
    paragraph: ParagraphRecord,
    session_context: SessionContext,
) -> tuple[float, list[str], bool]:
    """Score source authority and business relevance before Unified Judgment.

    This is intentionally conservative.  Keyword overlap alone is insufficient:
    a lottery/download page or another major's curriculum must not drive a
    factual rewrite merely because it contains a shared term such as “实训”.
    """

    text = _source_text(source)
    host = (urlparse(str(getattr(source, "url", "") or "")).hostname or "").casefold()
    reasons: list[str] = []
    blocked = False
    score = 0.0

    if any(pattern in text for pattern in _LOW_QUALITY_SOURCE_PATTERNS) or any(
        part in host for part in _LOW_QUALITY_HOST_PARTS
    ):
        blocked = True
        reasons.append("LOW_QUALITY_OR_UNSAFE_SOURCE")
        score -= 20.0

    if host.endswith(".gov.cn") or host == "gov.cn":
        score += 8.0
        reasons.append("GOVERNMENT_DOMAIN")
    elif host.endswith(".edu.cn") or host == "edu.cn":
        score += 6.0
        reasons.append("EDUCATION_DOMAIN")
    elif any(marker in text for marker in _OFFICIAL_SOURCE_MARKERS):
        score += 3.0
        reasons.append("OFFICIAL_MARKER")
    if any(host == trusted or host.endswith(f".{trusted}") for trusted in _TRUSTED_TECHNICAL_HOSTS):
        score += 5.0
        reasons.append("TRUSTED_TECHNICAL_DOMAIN")

    program = session_context.program_context
    major_name = (program.major_name if program is not None else "").strip()
    region = (program.employment_region if program is not None else "").strip()
    if major_name and major_name in text:
        score += 5.0
        reasons.append("SAME_MAJOR")
    if region and region not in {"unknown", "未知"} and region in text:
        score += 1.5
        reasons.append("SAME_REGION")
    regional_marker = re.search(
        r"(?:北京市|天津市|上海市|重庆市|[\u4e00-\u9fff]{2,10}(?:省|市|自治区))",
        str(getattr(source, "title", "") or ""),
    )
    is_national_source = any(
        marker in text for marker in ("教育部", "国务院", "国家标准", "全国")
    )
    if (
        regional_marker
        and region
        and region not in {"unknown", "未知"}
        and region not in text
        and not is_national_source
    ):
        score -= 10.0
        reasons.append("CROSS_REGION_POLICY")
        if re.search(r"(?:政策|办法|通知|规定|标准|方案|招生|考试)", text):
            blocked = True
    paragraph_text = paragraph.original_content or ""
    if (
        any(marker in paragraph_text for marker in ("高等职业", "高职", "专科"))
        and any(marker in text for marker in ("普通本科", "本科人才培养", "学士学位"))
        and not any(marker in text for marker in _EDUCATION_LEVEL_MARKERS)
    ):
        score -= 8.0
        reasons.append("EDUCATION_LEVEL_MISMATCH")
        if re.search(r"(?:培养方案|教学标准|招生|毕业|课程设置|学位)", text):
            blocked = True
    if any(marker in text for marker in _EDUCATION_LEVEL_MARKERS):
        score += 2.0
        reasons.append("MATCHED_EDUCATION_LEVEL")

    target = " ".join(
        value
        for value in (bundle.query, bundle.target_text, paragraph.summary)
        if value
    )
    significant_terms = {
        token
        for token in re.findall(r"[\u4e00-\u9fffA-Za-z0-9+#.]{2,16}", target)
        if token not in {"原文", "专业", "课程", "要求", "进行", "相关", "是否"}
    }
    overlap = [term for term in significant_terms if term in text]
    score += min(3.0, 0.45 * len(overlap))
    if overlap:
        reasons.append("QUERY_TARGET_OVERLAP")

    # Another major's curriculum is background at best, not direct evidence for
    # the current major.  Apply a strong penalty unless the source is an official
    # cross-major policy/standard.
    title = str(getattr(source, "title", "") or "")
    curriculum_match = re.search(
        r"([\u4e00-\u9fffA-Za-z0-9+.#（）()·-]{2,24})专业.{0,12}(?:人才培养方案|教学标准)",
        title,
    )
    if curriculum_match and major_name and major_name not in title:
        # Another major's curriculum is never direct evidence for the current
        # major.  Only a national government catalogue/standard may compare
        # multiple majors without being rejected.
        if not (
            host.endswith(".gov.cn")
            and any(marker in text for marker in ("教育部", "国家", "全国"))
        ):
            score -= 12.0
            reasons.append("CROSS_MAJOR_CURRICULUM")
            blocked = True

    # Generic pages that do not match the target, major, level, or an official
    # authority should not be promoted merely because Bocha returned them.
    if not overlap and not any(
        reason in reasons
        for reason in (
            "GOVERNMENT_DOMAIN", "EDUCATION_DOMAIN", "OFFICIAL_MARKER",
            "SAME_MAJOR", "TRUSTED_TECHNICAL_DOMAIN"
        )
    ):
        score -= 3.0
        reasons.append("WEAK_BUSINESS_RELEVANCE")

    return score, reasons, blocked


def _curate_ai_search_bundle(
    bundle: AISearchEvidenceBundle,
    *,
    paragraph: ParagraphRecord,
    session_context: SessionContext,
    max_sources: int = 3,
) -> AISearchEvidenceBundle:
    ranked: list[tuple[float, int, Any, list[str]]] = []
    for index, source in enumerate(bundle.sources):
        score, reasons, blocked = _source_quality_score(
            source,
            bundle=bundle,
            paragraph=paragraph,
            session_context=session_context,
        )
        if blocked:
            continue
        ranked.append((score, -index, source, reasons))
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)

    # Require positive authority/relevance.  If no source qualifies, preserve
    # the AI answer as answer-only evidence; do not force weak URLs into an
    # EVIDENCE_BACKED rewrite.
    # A generic page can gain at most three overlap points.  Requiring four
    # points prevents keyword-only matches from becoming evidence while still
    # admitting government/education pages, same-major official material and
    # first-party technical documentation.
    selected_rows = [row for row in ranked if row[0] >= 4.0][:max_sources]
    selected_sources = [row[2] for row in selected_rows]
    source_ids = [row.source_id for row in selected_sources]
    source_urls = [str(row.url) for row in selected_sources if row.url]
    answer = (bundle.answer or "").strip() or None
    evidence_type = (
        AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
        if selected_sources
        else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
        if answer
        else bundle.evidence_type
    )
    source_confidence = (
        AISearchSourceConfidence.MULTI_SOURCE
        if selected_sources
        else AISearchSourceConfidence.ANSWER_ONLY
        if answer
        else AISearchSourceConfidence.UNKNOWN
    )
    metadata = {
        **bundle.metadata,
        "source_curation": {
            "original_source_count": len(bundle.sources),
            "selected_source_count": len(selected_sources),
            "dropped_source_count": max(0, len(bundle.sources) - len(selected_sources)),
            "selected": [
                {
                    "source_id": source.source_id,
                    "score": score,
                    "reasons": reasons,
                }
                for score, _, source, reasons in selected_rows
            ],
        },
    }
    return bundle.model_copy(
        update={
            "answer": answer,
            "sources": selected_sources,
            "source_ids": list(dict.fromkeys(source_ids)),
            "source_urls": list(dict.fromkeys(source_urls)),
            "evidence_type": evidence_type,
            "source_confidence": source_confidence,
            "metadata": metadata,
        }
    )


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
    search_rewrite_llm: SearchRewriteJudgmentLlmClient | None = None,
) -> RetrievalOutcome:
    """真实检索 ``RetrievalFn``（5 输入、实现 :class:`agents.assembly.RetrievalFn`）。

    流程：per-段构造 ``SearchAgentInputState``（``build_search_agent_payload``、含脱敏 + id 映射）
    → 经 worker loop 同步桥接 ``runtime.ainvoke`` → ``map_citations`` 汇总为
    ``dict[str, list[Source]]``（key=item_id=argument_id/hypothesis_id）。``query_time_range``
    被 V12 自有 scope_guard 承载（语义 scope、非域名白名单），本适配器不另传。

    异常由 :func:`agents.assembly._guarded` 兜底为空 citations + 日志向前（retrieval 节点 build
    闭包）；真实后端未配置 / 未触达任何段时无 citations → tracer-bullet 字节级承诺继续成立。
    """

    payloads = build_search_agent_payload(
        argument_tree,
        hypotheses,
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
    diagnostics = map_retrieval_diagnostics(
        diagnostic,
        outputs,
        active_paragraph_count=len(payloads),
    )
    diagnostics.stage_timings_ms["citation_projection"] = int(
        (perf_counter() - citation_projection_started) * 1000
    )
    web_task_metrics = dict(diagnostic.get("flow_metrics") or {}).get("web_task") or {}
    ai_search_bundles = _merge_ai_search_bundles(
        [
            bundle
            for task_metrics in web_task_metrics.values()
            if isinstance(task_metrics, dict)
            for bundle in list(task_metrics.get("ai_search_bundles") or [])
        ]
    )
    paragraph_by_id = {paragraph.paragraph_id: paragraph for paragraph in paragraph_list}
    ai_search_bundles = {
        item_id: _curate_ai_search_bundle(
            bundle,
            paragraph=paragraph_by_id[bundle.paragraph_id],
            session_context=session_context,
        )
        for item_id, bundle in ai_search_bundles.items()
        if bundle.paragraph_id in paragraph_by_id
        and ((bundle.answer or "").strip() or bundle.sources)
    }
    # Document-internal descriptive/configuration/normative claims still need
    # one Unified Judgment and one Action Rewrite, but they must not spend an
    # AI Search call or fall back to the legacy Evidence Judge.  Build temporary
    # source-free Judgment contracts for those items.  Arithmetic/consistency
    # checks stay on their deterministic internal verifier.
    internal_judgment_bundles: dict[str, AISearchEvidenceBundle] = {}
    for rows in hypotheses.values():
        for hypothesis in rows:
            if (
                not hypothesis.is_primary
                or hypothesis.verification_route is not VerificationRoute.DOCUMENT_INTERNAL
                or hypothesis.claim_type_hint
                in {ClaimType.INTERNAL_ARITHMETIC, ClaimType.INTERNAL_CONSISTENCY}
                or hypothesis.paragraph_id not in paragraph_by_id
            ):
                continue
            paragraph = paragraph_by_id[hypothesis.paragraph_id]
            source_claim = (hypothesis.source_claim or "").strip()
            target_text = (
                source_claim if source_claim and source_claim in paragraph.original_content else ""
            )
            internal_judgment_bundles[hypothesis.hypothesis_id] = AISearchEvidenceBundle(
                item_id=hypothesis.hypothesis_id,
                paragraph_id=hypothesis.paragraph_id,
                task_id=f"internal:{hypothesis.hypothesis_id}",
                query_id=f"internal:{hypothesis.hypothesis_id}",
                query=(hypothesis.verification_query or hypothesis.text).strip(),
                target_text=target_text,
                answer=None,
                sources=[],
                source_ids=[],
                source_urls=[],
                source_confidence=AISearchSourceConfidence.UNKNOWN,
                evidence_type=AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY,
                metadata={
                    "verification_route": VerificationRoute.DOCUMENT_INTERNAL.value,
                    "hypothesis_text": hypothesis.text,
                    "hypothesis_relation": hypothesis.relation.value,
                    "claim_type_hint": hypothesis.claim_type_hint.value,
                    "rewrite_risk": hypothesis.rewrite_risk,
                    "expected_policy_if_inconclusive": (
                        hypothesis.expected_policy_if_inconclusive.value
                    ),
                },
            )

    judgment_bundles = {**ai_search_bundles, **internal_judgment_bundles}
    search_rewrite_decisions: dict[str, SearchRewriteDecision] = {}
    diagnostics.search_rewrite_judgment_attempt_count = len(judgment_bundles)
    if search_rewrite_llm is not None:
        judgment_inputs = [
            (bundle, paragraph_by_id.get(bundle.paragraph_id))
            for bundle in judgment_bundles.values()
        ]
        judgment_inputs = [
            (bundle, paragraph)
            for bundle, paragraph in judgment_inputs
            if paragraph is not None
        ]

        def judge_one(
            bundle: AISearchEvidenceBundle,
            paragraph: ParagraphRecord,
        ) -> tuple[AISearchEvidenceBundle, ParagraphRecord, SearchRewriteDecision]:
            return (
                bundle,
                paragraph,
                search_rewrite_llm.judge(
                    bundle,
                    paragraph,
                    session_context,
                    query_time_range,
                ),
            )

        configured = max(
            1,
            int(os.environ.get("HYPOARGUS_SEARCH_REWRITE_JUDGMENT_CONCURRENCY", "6")),
        )
        judged_rows: list[
            tuple[AISearchEvidenceBundle, ParagraphRecord, SearchRewriteDecision]
        ] = []
        if judgment_inputs:
            with ThreadPoolExecutor(
                max_workers=min(configured, len(judgment_inputs)),
                thread_name_prefix="search-rewrite-judgment",
            ) as executor:
                futures = {
                    executor.submit(
                        copy_context().run,
                        judge_one,
                        bundle,
                        paragraph,
                    ): bundle
                    for bundle, paragraph in judgment_inputs
                }
                for future in as_completed(futures):
                    bundle = futures[future]
                    try:
                        judged_rows.append(future.result())
                    except Exception as exc:
                        diagnostics.search_rewrite_judgment_failure_count += 1
                        diagnostics.errors.append(
                            "SEARCH_REWRITE_UNIFIED_JUDGMENT_FAILED:"
                            f"{bundle.item_id}:{type(exc).__name__}"
                        )

        for bundle, paragraph, decision in judged_rows:
            is_internal_direct = (
                str(bundle.metadata.get("verification_route") or "")
                == VerificationRoute.DOCUMENT_INTERNAL.value
            )
            evidence_actions = {
                SearchRewriteType.FACT_CORRECTION,
                SearchRewriteType.FACT_UPDATE,
                SearchRewriteType.EVIDENCE_AUGMENT,
                SearchRewriteType.PARTIAL_SUPPORT_REWRITE,
            }
            normalized_type = decision.search_rewrite_type
            if is_internal_direct and normalized_type in evidence_actions:
                normalized_type = SearchRewriteType.EDITORIAL_REWRITE
            valid_source_ids = set(bundle.source_ids)
            valid_source_urls = set(bundle.source_urls)
            target_text = (decision.target_text or "").strip()
            if target_text and target_text not in paragraph.original_content:
                fallback_target = (bundle.target_text or "").strip()
                target_text = (
                    fallback_target
                    if fallback_target and fallback_target in paragraph.original_content
                    else ""
                )
            rewrite_instruction = (
                decision.rewrite_instruction
                or decision.reason
                or decision.basis
                or f"执行 {decision.search_rewrite_type.value}，只修改有明确改进价值的内容。"
            ).strip()
            selected_source_ids = list(
                dict.fromkeys(
                    value for value in decision.source_ids if value in valid_source_ids
                )
            )[:3]
            # Evidence actions require real, curated sources.  If the model did
            # not choose any, use the highest-ranked bundle sources.  Answer-only
            # evidence is never promoted to FACT_* or EVIDENCE_AUGMENT.
            if normalized_type in evidence_actions and not selected_source_ids:
                selected_source_ids = list(bundle.source_ids)[:3]
            if normalized_type in evidence_actions and not selected_source_ids:
                normalized_type = (
                    SearchRewriteType.CAUTIOUS_REWRITE
                    if (bundle.answer or "").strip()
                    else SearchRewriteType.EDITORIAL_REWRITE
                )
            source_url_by_id = {
                source.source_id: str(source.url)
                for source in bundle.sources
                if source.url
            }
            selected_source_urls = list(
                dict.fromkeys(
                    source_url_by_id[source_id]
                    for source_id in selected_source_ids
                    if source_id in source_url_by_id
                )
            )[:3]
            # Cautious/editorial decisions remain source-free unless the model
            # explicitly selected a relevant source.
            if normalized_type not in evidence_actions and not decision.source_ids:
                selected_source_ids = []
                selected_source_urls = []
            keep = normalized_type is SearchRewriteType.KEEP
            public_rewrite_type = (
                "EVIDENCE_BACKED"
                if selected_source_ids and normalized_type in evidence_actions
                else "JUDGMENT_DRIVEN"
                if normalized_type is SearchRewriteType.CAUTIOUS_REWRITE
                else "DOCUMENT_INTERNAL"
                if normalized_type is SearchRewriteType.EDITORIAL_REWRITE
                else "SAFE_EDITORIAL"
            )
            normalized = decision.model_copy(
                update={
                    # Stable application-owned IDs always win over model text.
                    "item_id": bundle.item_id,
                    "paragraph_id": bundle.paragraph_id,
                    "search_rewrite_type": normalized_type,
                    "rewrite_required": not keep,
                    "eligible": not keep,
                    "public_rewrite_type": public_rewrite_type,
                    "target_text": target_text,
                    "rewrite_instruction": rewrite_instruction,
                    "replacement_fact": (decision.replacement_fact or "").strip(),
                    "source_ids": selected_source_ids,
                    "source_urls": selected_source_urls,
                    "answer": None if is_internal_direct else bundle.answer,
                    "evidence_type": (
                        None
                        if is_internal_direct
                        else AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
                        if selected_source_ids
                        else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
                        if (bundle.answer or "").strip()
                        else bundle.evidence_type
                    ),
                    "source_confidence": (
                        AISearchSourceConfidence.UNKNOWN
                        if is_internal_direct
                        else AISearchSourceConfidence.MULTI_SOURCE
                        if selected_source_ids
                        else AISearchSourceConfidence.ANSWER_ONLY
                        if (bundle.answer or "").strip()
                        else AISearchSourceConfidence.UNKNOWN
                    ),
                    "metadata": {
                        **bundle.metadata,
                        **decision.metadata,
                        "verification_route": (
                            VerificationRoute.DOCUMENT_INTERNAL.value
                            if is_internal_direct
                            else VerificationRoute.EXTERNAL_SEARCH.value
                        ),
                        "direct_decision_source": (
                            "DOCUMENT_INTERNAL_UNIFIED_JUDGMENT"
                            if is_internal_direct
                            else "BOCHA_AI_SEARCH_UNIFIED_JUDGMENT"
                        ),
                    },
                }
            )
            search_rewrite_decisions[bundle.item_id] = normalized
    elif judgment_bundles:
        diagnostics.errors.append(
            "SEARCH_REWRITE_JUDGMENT_CLIENT_NOT_CONFIGURED"
        )

    # Direct items are an independent route.  Never let the compatibility
    # SearchAgent result re-enter Citation Gate / EvidenceDecision downstream.
    for item_id in judgment_bundles:
        citations.pop(item_id, None)
        decisions.pop(item_id, None)
    diagnostics.search_rewrite_bundle_count = len(ai_search_bundles)
    diagnostics.search_rewrite_decision_count = len(search_rewrite_decisions)
    diagnostics.search_rewrite_decision_missing_count = max(
        0,
        len(judgment_bundles) - len(search_rewrite_decisions),
    )
    if diagnostics.search_rewrite_decision_missing_count:
        diagnostics.errors.append(
            "SEARCH_REWRITE_DECISION_MISSING:"
            f"bundles={len(judgment_bundles)}:"
            f"decisions={len(search_rewrite_decisions)}"
        )
    diagnostics.search_rewrite_keep_count = sum(
        int(
            decision.search_rewrite_type is SearchRewriteType.KEEP
            or not decision.rewrite_required
        )
        for decision in search_rewrite_decisions.values()
    )
    diagnostics.search_rewrite_required_count = sum(
        int(
            decision.search_rewrite_type is not SearchRewriteType.KEEP
            and decision.rewrite_required
        )
        for decision in search_rewrite_decisions.values()
    )
    return RetrievalOutcome(
        citations=citations,
        decisions=decisions,
        ai_search_bundles=ai_search_bundles,
        search_rewrite_decisions=search_rewrite_decisions,
        diagnostics=diagnostics,
    )


def build_real_retrieval(
    runtime: RetrievalRuntime,
    *,
    search_rewrite_llm: SearchRewriteJudgmentLlmClient | None = None,
) -> Any:
    """返回绑定 runtime 的 ``RetrievalFn``（``partial(real_retrieval, runtime=...)`` 形）。

    供 MANIFEST retrieval ``real`` 工厂（``partial(_real_retrieval, runtime=d.retrieval_runtime)``
    同 judgment ``partial(judge_and_adjudicate, llm=d.judgment_llm)`` 形）与测试 ``replace`` 注入。
    """

    return partial(
        real_retrieval,
        runtime=runtime,
        search_rewrite_llm=search_rewrite_llm,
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
