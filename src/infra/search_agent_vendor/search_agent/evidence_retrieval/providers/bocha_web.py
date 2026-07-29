"""Bocha Web/AI Search providers with normalized, traceable candidates.

Both provider summaries and AI answers are discovery material only.  A WEB
candidate remains ``snippet_only`` until :class:`WebContentFetcher` retrieves
the source body; this keeps generated summaries out of the Citation Gate.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from ..config import EvidenceRetrievalConfig
from ..errors import ErrorCode, RetrievalError
from ..schemas import (
    EvidenceCandidate,
    QueryItem,
    SourceRef,
    SourceType,
    stable_json_hash,
)


class BochaWebSearchClient:
    """Use Bocha semantic Web Search as the primary WEB retrieval provider."""

    provider_name = "bocha_web_search"

    def __init__(
        self,
        config: EvidenceRetrievalConfig,
        client: httpx.AsyncClient | None = None,
        *,
        runtime_state: dict[str, Any] | None = None,
    ):
        self.config = config
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(
            base_url=config.bocha_base_url,
            timeout=config.web_search_timeout_ms / 1000,
            follow_redirects=False,
            trust_env=False,
        )
        self.diagnostics_by_query: dict[tuple[str, str], dict[str, Any]] = {}
        self._runtime_state = runtime_state or {
            "disabled_reason": None,
            "disabled_details": {},
            "backoff_until": 0.0,
            "request_gate": asyncio.Semaphore(config.bocha_request_concurrency),
        }

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    @staticmethod
    def _response_details(response: httpx.Response) -> dict[str, Any]:
        """Return a small, secret-free provider error envelope."""

        payload: Any = None
        try:
            payload = response.json()
        except ValueError:
            payload = None
        message = ""
        provider_code = ""
        log_id = ""
        if isinstance(payload, dict):
            message = str(
                payload.get("message")
                or payload.get("msg")
                or payload.get("error")
                or ""
            ).strip()
            provider_code = str(payload.get("code") or "").strip()
            log_id = str(payload.get("log_id") or payload.get("logId") or "").strip()
        return {
            "http_status": response.status_code,
            "provider_code": provider_code[:80],
            "provider_message": message[:240],
            "provider_log_id": log_id[:120],
        }

    @staticmethod
    def _quota_exhausted(details: dict[str, Any]) -> bool:
        message = str(details.get("provider_message") or "").casefold()
        return any(
            marker in message
            for marker in (
                "not have enough money",
                "package quota",
                "insufficient balance",
                "quota exhausted",
                "余额不足",
                "配额不足",
                "套餐",
            )
        )

    def _disable_runtime(self, reason: str, details: dict[str, Any]) -> None:
        self._runtime_state["disabled_reason"] = reason
        self._runtime_state["disabled_details"] = dict(details)

    def _disabled_error(self) -> RetrievalError | None:
        reason = str(self._runtime_state.get("disabled_reason") or "")
        if not reason:
            return None
        details = dict(self._runtime_state.get("disabled_details") or {})
        details["provider_availability"] = reason
        return RetrievalError(
            ErrorCode.WEB_PROVIDER_ERROR,
            f"Bocha unavailable for this runtime: {reason}",
            "bocha_web_search",
            self.provider_name,
            retryable=False,
            details=details,
        )

    async def _post(
        self,
        path: str,
        *,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> httpx.Response:
        disabled = self._disabled_error()
        if disabled is not None:
            raise disabled
        delay = float(self._runtime_state.get("backoff_until") or 0.0) - time.monotonic()
        if delay > 0:
            await asyncio.sleep(min(delay, 5.0))
        gate = self._runtime_state["request_gate"]
        async with gate:
            disabled = self._disabled_error()
            if disabled is not None:
                raise disabled
            return await self.client.post(path, json=payload, headers=headers)

    def _http_error(
        self,
        response: httpx.Response,
        *,
        node: str,
    ) -> RetrievalError:
        details = self._response_details(response)
        status = response.status_code
        quota_exhausted = self._quota_exhausted(details)
        if quota_exhausted:
            self._disable_runtime("QUOTA_EXHAUSTED", details)
        elif status == 401:
            self._disable_runtime("AUTHENTICATION_FAILED", details)
        elif status == 403 and node == "bocha_web_search":
            self._disable_runtime("WEB_SEARCH_FORBIDDEN", details)
        if status == 429:
            retry_after = response.headers.get("retry-after")
            try:
                seconds = max(0.25, min(float(retry_after or 1.0), 5.0))
            except ValueError:
                seconds = 1.0
            self._runtime_state["backoff_until"] = time.monotonic() + seconds
        retryable = status == 429 or status >= 500
        availability = str(self._runtime_state.get("disabled_reason") or "")
        message = availability or f"HTTP_{status}"
        return RetrievalError(
            ErrorCode.WEB_PROVIDER_ERROR,
            f"Bocha request rejected: {message}",
            node,
            self.provider_name,
            retryable=retryable and not availability,
            details={**details, "provider_availability": availability or "AVAILABLE"},
        )

    async def search(
        self,
        task_id: str,
        query: QueryItem,
    ) -> list[EvidenceCandidate]:
        key = self.config.bocha_api_key
        if key is None:
            raise RetrievalError(
                ErrorCode.WEB_PROVIDER_ERROR,
                "Bocha web search credential is not configured",
                "bocha_web_search",
                self.provider_name,
            )
        payload = {
            "query": query.query,
            "freshness": self.config.bocha_freshness,
            "summary": self.config.bocha_summary,
            "count": self.config.web_doc_count,
        }
        headers = {"Authorization": f"Bearer {key.get_secret_value()}"}
        last: Exception | None = None
        for attempt in range(self.config.web_retry_count + 1):
            try:
                response = await self._post(
                    self.config.bocha_search_path,
                    payload=payload,
                    headers=headers,
                )
                if response.is_error:
                    raise self._http_error(response, node="bocha_web_search")
                return self._normalize(
                    task_id,
                    query.query_id,
                    response.json(),
                    http_status=response.status_code,
                )
            except httpx.TimeoutException as exc:
                last = exc
            except RetrievalError as exc:
                last = exc
                if not exc.retryable:
                    raise
            except (httpx.HTTPError, ValueError) as exc:
                last = exc
            if attempt < self.config.web_retry_count:
                await asyncio.sleep(0.05 * (2**attempt))
        if isinstance(last, RetrievalError):
            raise last
        code = (
            ErrorCode.WEB_TIMEOUT
            if isinstance(last, httpx.TimeoutException)
            else ErrorCode.WEB_PROVIDER_ERROR
        )
        raise RetrievalError(
            code,
            "Bocha web search request failed",
            "bocha_web_search",
            self.provider_name,
            code == ErrorCode.WEB_TIMEOUT,
            details={
                "exception_type": type(last).__name__ if last is not None else "unknown",
                "provider_availability": str(
                    self._runtime_state.get("disabled_reason") or "AVAILABLE"
                ),
            },
        ) from last

    @staticmethod
    def _result_rows(payload: Any) -> tuple[list[Any], str]:
        if not isinstance(payload, dict):
            return [], ""
        candidates: tuple[tuple[Any, ...], ...] = (
            ("data", "webPages", "value"),
            ("webPages", "value"),
            ("data", "web_pages", "value"),
            ("data", "results"),
            ("results",),
        )
        for path in candidates:
            value: Any = payload
            for key in path:
                if not isinstance(value, dict):
                    value = None
                    break
                value = value.get(key)
            if isinstance(value, list):
                return value, ".".join(path)
        return [], ""

    def _normalize(
        self,
        task_id: str,
        query_id: str,
        payload: Any,
        *,
        http_status: int | None = None,
    ) -> list[EvidenceCandidate]:
        if isinstance(payload, dict):
            code = payload.get("code")
            if code not in (None, 0, 200, "0", "200"):
                raise RetrievalError(
                    ErrorCode.WEB_PROVIDER_ERROR,
                    "Bocha returned an error envelope",
                    "bocha_web_search",
                    self.provider_name,
                    retryable=True,
                    details={"provider_code": str(code)[:80]},
                )
        rows, recognized_path = self._result_rows(payload)
        if not recognized_path and payload not in (None, {}, [], ""):
            raise RetrievalError(
                ErrorCode.WEB_RESPONSE_PARSE_ERROR,
                "Bocha returned an unrecognized response",
                "bocha_web_search",
                self.provider_name,
            )

        out: list[EvidenceCandidate] = []
        seen: set[str] = set()
        invalid_count = 0
        for index, row in enumerate(rows[: self.config.web_doc_count]):
            if not isinstance(row, dict):
                invalid_count += 1
                continue
            url = str(row.get("url") or row.get("link") or "").strip()
            parts = urlsplit(url)
            host = (parts.hostname or "").casefold().rstrip(".")
            if (
                not url
                or url in seen
                or parts.scheme not in {"http", "https"}
                or not host
                or parts.username
                or parts.password
            ):
                invalid_count += 1
                continue
            blocked = {
                value.casefold().lstrip(".")
                for value in [
                    *self.config.web_blocked_domains,
                    *self.config.denylist_domains,
                ]
            }
            if any(host == domain or host.endswith("." + domain) for domain in blocked):
                invalid_count += 1
                continue
            if self.config.web_whitelist_enabled:
                allowed = {
                    value.casefold().lstrip(".")
                    for value in self.config.web_allowed_domains
                }
                if not any(
                    host == domain or host.endswith("." + domain)
                    for domain in allowed
                ):
                    invalid_count += 1
                    continue

            seen.add(url)
            snippet = str(row.get("snippet") or row.get("description") or "").strip()
            summary = str(row.get("summary") or "").strip()
            content = summary or snippet
            rank = index + 1
            provider_score = row.get("score") or row.get("rerankScore")
            try:
                initial_score = float(provider_score)
            except (TypeError, ValueError):
                initial_score = 1.0 / rank
            initial_score = max(0.0, min(1.0, initial_score))
            out.append(
                EvidenceCandidate(
                    candidate_id=(
                        f"web-{stable_json_hash([task_id, query_id, url])[:20]}"
                    ),
                    task_id=task_id,
                    source_type=SourceType.WEB,
                    source_name=self.provider_name,
                    source_ref=SourceRef(url=url, query_id=query_id),
                    title=str(row.get("name") or row.get("title") or "").strip(),
                    # Bocha's semantic summary is useful to rank candidates
                    # before Fetch. Keep more context than a conventional
                    # search snippet, while still bounding prompt size.
                    content=content[: self.config.bocha_summary_max_chars],
                    metadata={
                        "rank": rank,
                        "site_name": str(row.get("siteName") or "").strip(),
                        "published_at": row.get("datePublished")
                        or row.get("published_at"),
                        "provider": "bocha",
                        "provider_summary_available": bool(summary),
                        "provider_raw_result_count": len(rows),
                        "provider_parsed_result_count": 0,
                        "provider_parse_error_count": invalid_count,
                    },
                    initial_score=initial_score,
                    # Provider summaries improve ranking but are not verbatim
                    # source quotations. The existing Fetch and Citation Gate
                    # must still obtain a locatable body excerpt.
                    snippet_only=True,
                )
            )

        diagnostics = {
            "provider": "bocha",
            "http_status": http_status,
            "recognized_result_path": recognized_path or None,
            "raw_result_count": len(rows),
            "parsed_result_count": len(out),
            "parse_error_count": invalid_count + int(not bool(recognized_path)),
        }
        self.diagnostics_by_query[(task_id, query_id)] = diagnostics
        for candidate in out:
            candidate.metadata.update(
                {
                    **diagnostics,
                    "provider_parsed_result_count": len(out),
                    "provider_parse_error_count": diagnostics["parse_error_count"],
                }
            )
        return out


def _canonical_url(value: str) -> str:
    """Canonical key used only to merge two Bocha discovery channels."""

    try:
        parts = urlsplit(value.strip())
    except ValueError:
        return value.strip()
    host = (parts.hostname or "").casefold().rstrip(".")
    if not host:
        return value.strip()
    port = parts.port
    netloc = host if port in (None, 80, 443) else f"{host}:{port}"
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.casefold(), netloc, path, parts.query, ""))


def _json_object(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


class BochaAISearchClient(BochaWebSearchClient):
    """Use Bocha AI Search as a second semantic discovery channel.

    Some Bocha plans expose Web Search but not AI Search.  The first 401/403 is
    therefore remembered for the lifetime of the shared runtime provider so a
    document with dozens of SearchTasks does not repeat a known-forbidden call.
    Other failures stay retryable and do not disable the channel.
    """

    provider_name = "bocha_ai_search"

    def __init__(
        self,
        config: EvidenceRetrievalConfig,
        client: httpx.AsyncClient | None = None,
        *,
        runtime_state: dict[str, Any] | None = None,
    ):
        super().__init__(config, client, runtime_state=runtime_state)
        self._entitlement: bool | None = None
        self._entitlement_lock = asyncio.Lock()

    @staticmethod
    def _messages(payload: Any) -> list[dict[str, Any]]:
        if not isinstance(payload, dict):
            return []
        for value in (
            payload.get("messages"),
            (payload.get("data") or {}).get("messages")
            if isinstance(payload.get("data"), dict)
            else None,
        ):
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
        return []

    @classmethod
    def _ai_result_rows(cls, payload: Any) -> tuple[list[Any], str, str]:
        # Some deployments return the Bing-compatible ``webPages`` envelope
        # even for AI Search, so keep the parent parser as the first seam.
        rows, path = cls._result_rows(payload)
        if rows:
            return rows, path, ""

        answer = ""
        for message in cls._messages(payload):
            message_type = str(message.get("type") or "").casefold()
            content_type = str(
                message.get("content_type") or message.get("contentType") or ""
            ).casefold()
            content = _json_object(message.get("content"))
            if message_type == "answer":
                answer = (
                    str(content.get("text") or content.get("value") or "")
                    if isinstance(content, dict)
                    else str(content or "")
                )
                continue
            if message_type != "source" or content_type not in {
                "webpage",
                "webpages",
                "web",
            }:
                continue
            candidates: list[Any] = []
            if isinstance(content, list):
                candidates = content
            elif isinstance(content, dict):
                direct = content.get("value") or content.get("results")
                web_pages = content.get("webPages") or content.get("web_pages")
                if isinstance(direct, list):
                    candidates = direct
                elif isinstance(web_pages, dict) and isinstance(
                    web_pages.get("value"), list
                ):
                    candidates = web_pages["value"]
            if candidates:
                return candidates, "messages.source.webpage", answer
        return [], "", answer

    async def _request(
        self,
        task_id: str,
        query: QueryItem,
    ) -> list[EvidenceCandidate]:
        key = self.config.bocha_api_key
        if key is None:
            return []
        headers = {"Authorization": f"Bearer {key.get_secret_value()}"}
        payload = {
            "query": query.query,
            "freshness": self.config.bocha_freshness,
            "count": self.config.bocha_ai_search_count,
            "answer": self.config.bocha_ai_search_answer,
            "stream": False,
        }
        try:
            response = await self._post(
                self.config.bocha_ai_search_path,
                payload=payload,
                headers=headers,
            )
        except httpx.TimeoutException as exc:
            raise RetrievalError(
                ErrorCode.WEB_TIMEOUT,
                "Bocha AI Search request timed out",
                "bocha_ai_search",
                self.provider_name,
                True,
            ) from exc
        if response.status_code in {401, 403}:
            details = self._response_details(response)
            if self._quota_exhausted(details) or response.status_code == 401:
                raise self._http_error(response, node="bocha_ai_search")
            self._entitlement = False
            self.diagnostics_by_query[(task_id, query.query_id)] = {
                "provider": "bocha_ai",
                "http_status": response.status_code,
                "disabled_for_runtime": True,
                "reason": "AI_SEARCH_NOT_ENTITLED",
                **details,
            }
            return []
        if response.is_error:
            raise self._http_error(response, node="bocha_ai_search")
        try:
            payload_value = response.json()
        except ValueError as exc:
            raise RetrievalError(
                ErrorCode.WEB_RESPONSE_PARSE_ERROR,
                "Bocha AI Search returned invalid JSON",
                "bocha_ai_search",
                self.provider_name,
                False,
                details=self._response_details(response),
            ) from exc

        rows, recognized_path, answer = self._ai_result_rows(payload_value)
        if not recognized_path and payload_value not in (None, {}, [], ""):
            raise RetrievalError(
                ErrorCode.WEB_RESPONSE_PARSE_ERROR,
                "Bocha AI Search returned an unrecognized response",
                "bocha_ai_search",
                self.provider_name,
            )
        # Reuse the hardened URL/domain normalization by presenting the rows in
        # the same response shape as Web Search.
        normalized = self._normalize(
            task_id,
            query.query_id,
            {"data": {"webPages": {"value": rows}}},
            http_status=response.status_code,
        )
        for row in normalized:
            row.source_name = self.provider_name
            row.metadata.update(
                {
                    "provider": "bocha_ai",
                    "provider_channel": "AI_SEARCH",
                    # The answer helps diagnose/plan retrieval but is never
                    # copied into candidate.content and can never be a quote.
                    "ai_answer_available": bool(answer),
                    "ai_answer_preview": answer[
                        : self.config.bocha_ai_answer_diagnostic_chars
                    ],
                    "recognized_result_path": recognized_path,
                }
            )
        self._entitlement = True
        return normalized

    async def search(
        self,
        task_id: str,
        query: QueryItem,
    ) -> list[EvidenceCandidate]:
        if not self.config.bocha_ai_search_enabled or self._entitlement is False:
            return []
        if self._entitlement is None:
            async with self._entitlement_lock:
                if self._entitlement is False:
                    return []
                if self._entitlement is None:
                    return await self._request(task_id, query)
        return await self._request(task_id, query)


class BochaHybridSearchClient:
    """Run Web Search and AI Search concurrently, then merge by canonical URL."""

    provider_name = "bocha_hybrid_search"

    def __init__(
        self,
        web: BochaWebSearchClient,
        ai: BochaAISearchClient,
    ):
        self.web = web
        self.ai = ai
        # Both semantic channels consume the same account quota and therefore
        # share one limiter/circuit even when callers constructed them
        # independently.
        self.ai._runtime_state = self.web._runtime_state
        self.diagnostics_by_query: dict[tuple[str, str], dict[str, Any]] = {}

    async def search(
        self,
        task_id: str,
        query: QueryItem,
    ) -> list[EvidenceCandidate]:
        web_result, ai_result = await asyncio.gather(
            self.web.search(task_id, query),
            self.ai.search(task_id, query),
            return_exceptions=True,
        )
        errors = [
            value
            for value in (web_result, ai_result)
            if isinstance(value, BaseException)
        ]
        web_rows = [] if isinstance(web_result, BaseException) else web_result
        ai_rows = [] if isinstance(ai_result, BaseException) else ai_result
        if not web_rows and not ai_rows and errors:
            first = errors[0]
            if isinstance(first, RetrievalError):
                raise first
            raise RetrievalError(
                ErrorCode.WEB_PROVIDER_ERROR,
                "Both Bocha search channels failed",
                "bocha_hybrid_search",
                self.provider_name,
                True,
            ) from first

        merged: dict[str, EvidenceCandidate] = {}
        order: list[str] = []
        for channel, rows in (("WEB_SEARCH", web_rows), ("AI_SEARCH", ai_rows)):
            for row in rows:
                key = _canonical_url(row.source_ref.url or row.candidate_id)
                if key not in merged:
                    merged[key] = row
                    order.append(key)
                    row.metadata["provider_channels"] = [channel]
                    continue
                current = merged[key]
                channels = list(current.metadata.get("provider_channels") or [])
                if channel not in channels:
                    channels.append(channel)
                current.metadata["provider_channels"] = channels
                current.metadata["dual_channel_match"] = len(channels) > 1
                current.initial_score = min(
                    1.0,
                    max(current.initial_score, row.initial_score)
                    + self.web.config.bocha_dual_channel_rank_boost,
                )
                if not current.content and row.content:
                    current.content = row.content
                if not current.title and row.title:
                    current.title = row.title

        result = [merged[key] for key in order]
        result.sort(
            key=lambda row: (
                bool(row.metadata.get("dual_channel_match")),
                row.initial_score,
                -int(row.metadata.get("rank") or 999),
            ),
            reverse=True,
        )
        self.diagnostics_by_query[(task_id, query.query_id)] = {
            "provider": "bocha_hybrid",
            "web_result_count": len(web_rows),
            "ai_result_count": len(ai_rows),
            "merged_result_count": len(result),
            "channel_error_count": len(errors),
            "channel_errors": [
                {
                    "type": type(error).__name__,
                    "code": (
                        error.code.value
                        if isinstance(error, RetrievalError)
                        else "UNEXPECTED_ERROR"
                    ),
                    "message": (
                        error.message
                        if isinstance(error, RetrievalError)
                        else str(error)[:160]
                    ),
                    "retryable": (
                        error.retryable
                        if isinstance(error, RetrievalError)
                        else False
                    ),
                    "details": (
                        dict(error.details or {})
                        if isinstance(error, RetrievalError)
                        else {}
                    ),
                }
                for error in errors
            ],
            "ai_search_disabled": self.ai._entitlement is False,
            "provider_availability": str(
                self.web._runtime_state.get("disabled_reason") or "AVAILABLE"
            ),
        }
        for rank, row in enumerate(result, start=1):
            row.metadata.update(
                {
                    "hybrid_rank": rank,
                    "provider": "bocha_hybrid",
                    "provider_raw_result_count": len(web_rows) + len(ai_rows),
                    "provider_parsed_result_count": len(result),
                    "provider_parse_error_count": 0,
                    "bocha_web_result_count": len(web_rows),
                    "bocha_ai_result_count": len(ai_rows),
                }
            )
        return result

    async def close(self) -> None:
        await asyncio.gather(self.web.close(), self.ai.close())


class FallbackWebSearchClient:
    """Use the secondary provider only when the primary call fails or is empty."""

    provider_name = "web_search_with_fallback"

    def __init__(self, primary: Any, fallback: Any):
        self.primary = primary
        self.fallback = fallback
        self.diagnostics_by_query: dict[tuple[str, str], dict[str, Any]] = {}

    async def search(
        self,
        task_id: str,
        query: QueryItem,
    ) -> list[EvidenceCandidate]:
        primary_error: RetrievalError | None = None
        try:
            rows = await self.primary.search(task_id, query)
            if rows:
                self.diagnostics_by_query[(task_id, query.query_id)] = {
                    "fallback_used": False,
                    "primary_provider": getattr(
                        self.primary, "provider_name", type(self.primary).__name__
                    ),
                }
                return rows
        except RetrievalError as exc:
            primary_error = exc
        try:
            rows = await self.fallback.search(task_id, query)
        except RetrievalError as exc:
            details = dict(exc.details or {})
            if primary_error is not None:
                details.update(
                    {
                        "primary_error_code": primary_error.code.value,
                        "primary_error_message": primary_error.message,
                        "primary_error_details": dict(primary_error.details or {}),
                    }
                )
            exc.details = details
            raise
        for row in rows:
            row.metadata["provider_fallback_used"] = True
            if primary_error is not None:
                row.metadata["primary_provider_error"] = primary_error.code.value
                row.metadata["primary_provider_availability"] = str(
                    (primary_error.details or {}).get("provider_availability") or ""
                )
        self.diagnostics_by_query[(task_id, query.query_id)] = {
            "fallback_used": True,
            "fallback_result_count": len(rows),
            "primary_provider": getattr(
                self.primary, "provider_name", type(self.primary).__name__
            ),
            "fallback_provider": getattr(
                self.fallback, "provider_name", type(self.fallback).__name__
            ),
            "primary_error_code": (
                primary_error.code.value if primary_error is not None else "EMPTY_RESULT"
            ),
            "primary_error_message": (
                primary_error.message if primary_error is not None else ""
            ),
            "primary_error_details": (
                dict(primary_error.details or {}) if primary_error is not None else {}
            ),
        }
        return rows

    async def close(self) -> None:
        for client in (self.primary, self.fallback):
            close = getattr(client, "close", None)
            if close is None:
                continue
            result = close()
            if hasattr(result, "__await__"):
                await result
