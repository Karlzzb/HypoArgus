"""Real :class:`StructuredPrefetchClient` backed by Doris (issue #15).

Bridges the sync prefetch selector seam to the async
:class:`DorisQueryClient` on the retrieval worker loop — the same loop that
owns the loop-affine retrieval clients — so the prefetch reuses the existing
18-scenario Doris substrate without spinning a second event loop or a second
connection pool that would fight the retrieval path.

The client never raises: an unconfigured Doris, a query error, or a worker-loop
timeout all return ``None`` so the selector degrades that plan to "no anchor"
and hypothesis generation proceeds driven by ``web_query`` alone.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any

from search_agent.evidence_retrieval.config import EvidenceRetrievalConfig
from search_agent.evidence_retrieval.providers.doris_query import DorisQueryClient
from search_agent.evidence_retrieval.structured.contracts import (
    StructuredQueryResponse,
)

from agents.prefetch.structured_prefetch import StructuredPrefetchClient
from agents.retrieval.agent import get_worker_loop

logger = logging.getLogger(__name__)

# Wall-clock ceiling for one prefetch query on the worker loop. Generous vs.
# ``structured_timeout_ms`` (per-attempt) so retries inside DorisQueryClient can
# complete; a stuck query degrades to ``None`` instead of blocking the
# orchestrator node.
_QUERY_TIMEOUT_SLACK_SECONDS = 30.0


class DorisStructuredPrefetchClient:
    """Sync prefetch seam bridging to async :class:`DorisQueryClient`.

    ``DorisQueryClient.__init__`` is loop-agnostic (it only stores config and
    creates lazily-bound ``asyncio.Lock``s); its async engine + singleflight
    bind to whichever loop first calls ``.query()``. Constructing it under a
    threading lock from any thread and running ``.query()`` on the worker loop
    keeps every loop-affine resource on that single loop, consistent with the
    retrieval runtime proxy.
    """

    def __init__(self, config: EvidenceRetrievalConfig | None = None) -> None:
        self._config = config
        self._client: DorisQueryClient | None = None
        self._lock = threading.Lock()
        # never-raise 契约下的诊断出口：最近一次 query 静默吞掉的失败原因，
        # 由 selector 在读不到 response 时写入 prefetch diagnostics（issue #21）。
        self._last_error: str | None = None

    @property
    def last_error(self) -> str | None:
        """最近一次 ``query`` 静默失败的原因（成功或未调用时为 ``None``）。"""

        return self._last_error

    def _ensure_config(self) -> EvidenceRetrievalConfig:
        if self._config is None:
            self._config = EvidenceRetrievalConfig.from_env()
        return self._config

    def _ensure_client(self) -> DorisQueryClient:
        client = self._client
        if client is not None:
            return client
        with self._lock:
            if self._client is None:
                self._client = DorisQueryClient(self._ensure_config())
            return self._client

    @property
    def configured(self) -> bool:
        config = self._ensure_config()
        return bool(
            config.doris_host and config.doris_username and config.doris_password
        )

    def query(
        self,
        scenario_key: str,
        params: dict[str, Any],
    ) -> StructuredQueryResponse | None:
        self._last_error = None
        if not self.configured:
            self._last_error = "CLIENT_UNCONFIGURED: Doris 连接未配置"
            return None
        client = self._ensure_client()
        timeout = self._query_timeout_seconds()
        try:
            loop = get_worker_loop()
            future = asyncio.run_coroutine_threadsafe(
                client.query(scenario_key, params),
                loop,
            )
            return future.result(timeout=timeout)
        except TimeoutError:
            logger.warning(
                "structured prefetch query timed out for %s after %.1fs",
                scenario_key,
                timeout,
            )
            self._last_error = f"STRUCTURED_TIMEOUT: 查询超过 {timeout:.1f}s 未返回"
            return None
        except Exception as exc:  # noqa: BLE001 — degrade, never raise
            logger.warning(
                "structured prefetch query failed for %s: %s: %s",
                scenario_key,
                type(exc).__name__,
                exc,
            )
            self._last_error = f"STRUCTURED_QUERY_ERROR: {type(exc).__name__}: {exc}"
            return None

    def _query_timeout_seconds(self) -> float:
        config = self._ensure_config()
        per_attempt = float(config.structured_timeout_ms) / 1000.0
        # ``structured_retry_count`` is the retry budget; account for the
        # initial attempt plus a wall-clock slack ceiling so a stuck query
        # degrades instead of hanging the orchestrator node.
        attempts = max(1, int(getattr(config, "structured_retry_count", 0)) + 1)
        return float(per_attempt * attempts + _QUERY_TIMEOUT_SLACK_SECONDS)


def build_real_structured_prefetch_client(
    config: EvidenceRetrievalConfig | None = None,
) -> StructuredPrefetchClient:
    """Construct the real Doris-backed prefetch client for ``create_real_agents``."""

    return DorisStructuredPrefetchClient(config)
