"""Bocha Web/AI Search providers with normalized, traceable candidates.

AI Search is the default external-search route for HypoArgus.  Its answer and
webpage source bundle are handed directly to Unified Judgment.  Conventional
Web Search candidates remain ``snippet_only`` and are fetched only when AI
Search is unavailable or returns neither an answer nor sources.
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


AI_SEARCH_ALLOWED_INCLUDE = (
    "gov.cn", "osta.mohrss.gov.cn", "政务", "edu.cn", "ac.cn", "org.cn", "mil.cn", "net.cn", "公益",
    "bj.cn", "sh.cn", "tj.cn", "cq.cn", "he.cn", "sx.cn", "nm.cn", "ln.cn",
    "jl.cn", "hl.cn", "js.cn", "zj.cn", "ah.cn", "fj.cn", "jx.cn", "sd.cn",
    "ha.cn", "hb.cn", "hn.cn", "gd.cn", "hi.cn", "sc.cn", "gz.cn", "yn.cn",
    "sn.cn", "gs.cn", "qh.cn", "tw.cn", "gx.cn", "xz.cn", "nx.cn", "xj.cn",
    "hk.cn", "mo.cn",
)
AI_SEARCH_INCLUDE = "|".join(AI_SEARCH_ALLOWED_INCLUDE)


class BochaWebSearchClient:
    """Use conventional Bocha Web Search only as the AI-empty/error fallback."""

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
            "disabled_until": 0.0,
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
        # Quota may be restored while the process is alive.  Never make a
        # transient balance condition a process-lifetime permanent circuit.
        self._runtime_state["disabled_until"] = (
            time.monotonic() + 30.0 if reason == "QUOTA_EXHAUSTED" else float("inf")
        )

    def _disabled_error(self) -> RetrievalError | None:
        reason = str(self._runtime_state.get("disabled_reason") or "")
        if not reason:
            return None
        disabled_until = float(self._runtime_state.get("disabled_until") or 0.0)
        if reason == "QUOTA_EXHAUSTED" and time.monotonic() >= disabled_until:
            self._runtime_state["disabled_reason"] = None
            self._runtime_state["disabled_details"] = {}
            self._runtime_state["disabled_until"] = 0.0
            return None
        details = dict(self._runtime_state.get("disabled_details") or {})
        details["provider_availability"] = reason
        details["retry_after_seconds"] = (
            max(0.0, disabled_until - time.monotonic())
            if disabled_until != float("inf")
            else None
        )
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
        diagnostic_key = (task_id, query.query_id)
        key = self.config.bocha_api_key
        if key is None:
            diagnostic = {
                "provider": "bocha_web",
                "web_search_attempted": False,
                "web_search_success": False,
                "reason": "CREDENTIAL_NOT_CONFIGURED",
                "provider_availability": "CREDENTIAL_NOT_CONFIGURED",
            }
            self.diagnostics_by_query[diagnostic_key] = diagnostic
            raise RetrievalError(
                ErrorCode.WEB_PROVIDER_ERROR,
                "Bocha web search credential is not configured",
                "bocha_web_search",
                self.provider_name,
                retryable=False,
                details=diagnostic,
            )
        payload = {
            "query": query.query,
            "freshness": self.config.bocha_freshness,
            "summary": self.config.bocha_summary,
            "count": self.config.web_doc_count,
        }
        headers = {
            "Authorization": f"Bearer {key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        started = time.monotonic()
        last: Exception | None = None
        for attempt in range(self.config.web_retry_count + 1):
            try:
                response = await self._post(
                    self.config.bocha_search_path,
                    payload=payload,
                    headers=headers,
                )
                if response.is_error:
                    error = self._http_error(response, node="bocha_web_search")
                    diagnostic = {
                        "provider": "bocha_web",
                        "web_search_attempted": True,
                        "web_search_success": False,
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                        **self._response_details(response),
                        **dict(error.details or {}),
                    }
                    self.diagnostics_by_query[diagnostic_key] = diagnostic
                    raise error
                try:
                    payload_value = response.json()
                except ValueError as exc:
                    diagnostic = {
                        "provider": "bocha_web",
                        "web_search_attempted": True,
                        "web_search_success": False,
                        "reason": "INVALID_JSON",
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                        **self._response_details(response),
                    }
                    self.diagnostics_by_query[diagnostic_key] = diagnostic
                    raise RetrievalError(
                        ErrorCode.WEB_RESPONSE_PARSE_ERROR,
                        "Bocha Web Search returned invalid JSON",
                        "bocha_web_search",
                        self.provider_name,
                        retryable=False,
                        details=diagnostic,
                    ) from exc
                rows = self._normalize(
                    task_id,
                    query.query_id,
                    payload_value,
                    http_status=response.status_code,
                )
                diagnostic = dict(self.diagnostics_by_query.get(diagnostic_key, {}))
                diagnostic.update(
                    {
                        "provider": "bocha_web",
                        "web_search_attempted": True,
                        "web_search_success": bool(rows),
                        "elapsed_ms": int((time.monotonic() - started) * 1000),
                    }
                )
                self.diagnostics_by_query[diagnostic_key] = diagnostic
                return rows
            except httpx.TimeoutException as exc:
                last = exc
            except RetrievalError as exc:
                last = exc
                if not exc.retryable:
                    raise
            except httpx.HTTPError as exc:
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
        diagnostic = {
            "provider": "bocha_web",
            "web_search_attempted": True,
            "web_search_success": False,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "exception_type": type(last).__name__ if last is not None else "unknown",
            "exception_message": str(last or "")[:240],
            "provider_availability": str(
                self._runtime_state.get("disabled_reason") or "AVAILABLE"
            ),
        }
        self.diagnostics_by_query[diagnostic_key] = diagnostic
        raise RetrievalError(
            code,
            "Bocha web search request failed",
            "bocha_web_search",
            self.provider_name,
            code == ErrorCode.WEB_TIMEOUT,
            details=diagnostic,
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
        provider_candidate_rows: list[dict[str, Any]] = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                invalid_count += 1
                continue
            url = str(row.get("url") or row.get("link") or "").strip()
            parts = urlsplit(url)
            host = (parts.hostname or "").casefold().rstrip(".")
            candidate_id = f"web-{stable_json_hash([task_id, query_id, url])[:20]}"

            def record_candidate(reason: str) -> None:
                provider_candidate_rows.append(
                    {
                        "candidate_id": candidate_id,
                        "provider_source_id": str(row.get("id") or "").strip(),
                        "url": url,
                        "title": str(row.get("name") or row.get("title") or "").strip(),
                        "provider_rank": index + 1,
                        "normalization_accepted": not bool(reason),
                        "normalization_exclusion_reason": reason,
                    }
                )

            invalid_reason = (
                "MISSING_SOURCE_URL"
                if not url
                else "DUPLICATE_URL"
                if url in seen
                else "INVALID_URL_SCHEME"
                if parts.scheme not in {"http", "https"}
                else "INVALID_URL_HOST"
                if not host
                else "URL_CONTAINS_CREDENTIALS"
                if parts.username or parts.password
                else ""
            )
            if invalid_reason:
                record_candidate(invalid_reason)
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
                record_candidate(f"BLOCKED_DOMAIN:{host}")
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
                    record_candidate(f"NOT_ALLOWLISTED_DOMAIN:{host}")
                    invalid_count += 1
                    continue

            seen.add(url)
            record_candidate("")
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
                        candidate_id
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
                        "provider_source_id": str(row.get("id") or "").strip(),
                        "rank": rank,
                        "site_name": str(row.get("siteName") or "").strip(),
                        "site_icon": str(row.get("siteIcon") or row.get("icon") or "").strip(),
                        "published_at": row.get("datePublished")
                        or row.get("published_at"),
                        "crawled_at": row.get("dateLastCrawled")
                        or row.get("crawled_at"),
                        "display_url": str(row.get("displayUrl") or "").strip(),
                        "provider_snippet": snippet[: self.config.bocha_summary_max_chars],
                        "provider_summary": summary[: self.config.bocha_summary_max_chars],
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
            "provider_candidate_rows": provider_candidate_rows,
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

    Entitlement and quota failures are surfaced per request.  They are not
    cached for the lifetime of the process because plan/credit changes can take
    effect without restarting HypoArgus.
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
        """Extract the complete AI answer and webpage sources.

        Bocha has returned both a Bing-compatible ``webPages`` envelope and a
        message stream whose ``content`` may itself be JSON text.  Keep the
        parser deliberately tolerant while accepting only actual webpage rows.
        """

        messages = cls._messages(payload)
        answer = ""

        def answer_text(value: Any) -> str:
            value = _json_object(value)
            if isinstance(value, dict):
                return str(
                    value.get("text")
                    or value.get("value")
                    or value.get("answer")
                    or value.get("content")
                    or ""
                ).strip()
            if isinstance(value, list):
                return "\n".join(str(item) for item in value if item).strip()
            return str(value or "").strip()

        for message in messages:
            if str(message.get("type") or "").casefold() == "answer":
                answer = answer_text(message.get("content")) or answer
        if not answer and isinstance(payload, dict):
            answer = answer_text(payload.get("answer"))
            data = payload.get("data")
            if not answer and isinstance(data, dict):
                answer = answer_text(data.get("answer"))

        rows, path = cls._result_rows(payload)
        if rows:
            return rows, path, answer

        def source_values(value: Any) -> list[Any]:
            value = _json_object(value)
            if isinstance(value, list):
                return value
            if not isinstance(value, dict):
                return []
            for key in ("value", "results", "sources", "webpages"):
                candidate = value.get(key)
                if isinstance(candidate, list):
                    return candidate
            for key in ("webPages", "web_pages", "data"):
                candidate = value.get(key)
                if isinstance(candidate, dict):
                    nested = source_values(candidate)
                    if nested:
                        return nested
            return []

        source_rows: list[Any] = []
        for message in messages:
            message_type = str(message.get("type") or "").casefold()
            content_type = str(
                message.get("content_type") or message.get("contentType") or ""
            ).casefold()
            if message_type == "answer":
                continue
            content = _json_object(message.get("content"))
            looks_like_web_source = (
                message_type == "source"
                and content_type in {"", "webpage", "webpages", "web"}
            )
            candidates = source_values(content) if looks_like_web_source else []
            if candidates:
                source_rows.extend(candidates)
        return source_rows, "messages.source.webpage" if source_rows else "", answer

    async def _request(
        self,
        task_id: str,
        query: QueryItem,
    ) -> list[EvidenceCandidate]:
        diagnostic_key = (task_id, query.query_id)
        key = self.config.bocha_api_key
        if key is None:
            diagnostic = {
                "provider": "bocha_ai",
                "ai_search_attempted": False,
                "ai_search_success": False,
                "ai_search_failure": True,
                "reason": "CREDENTIAL_NOT_CONFIGURED",
                "provider_availability": "CREDENTIAL_NOT_CONFIGURED",
            }
            self.diagnostics_by_query[diagnostic_key] = diagnostic
            raise RetrievalError(
                ErrorCode.WEB_PROVIDER_ERROR,
                "Bocha AI Search credential is not configured",
                "bocha_ai_search",
                self.provider_name,
                retryable=False,
                details=diagnostic,
            )

        headers = {
            "Authorization": f"Bearer {key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        request_payload = {
            "query": query.query,
            "freshness": self.config.bocha_freshness,
            "count": self.config.bocha_ai_search_count,
            "answer": self.config.bocha_ai_search_answer,
            "stream": False,
            "include": AI_SEARCH_INCLUDE,
        }
        base_diagnostic: dict[str, Any] = {
            "provider": "bocha_ai",
            "provider_channel": "AI_SEARCH",
            "ai_search_attempted": True,
            "ai_search_success": False,
            "ai_search_failure": True,
            "request_path": self.config.bocha_ai_search_path,
            "answer_requested": bool(self.config.bocha_ai_search_answer),
            "ai_search_include_applied": True,
            "ai_search_include_entry_count": len(AI_SEARCH_ALLOWED_INCLUDE),
        }
        response: httpx.Response | None = None
        last_error: Exception | None = None
        started = time.monotonic()
        for attempt in range(self.config.web_retry_count + 1):
            try:
                response = await self._post(
                    self.config.bocha_ai_search_path,
                    payload=request_payload,
                    headers=headers,
                )
                break
            except httpx.TimeoutException as exc:
                last_error = exc
            except httpx.HTTPError as exc:
                last_error = exc
            if attempt < self.config.web_retry_count:
                await asyncio.sleep(0.05 * (2**attempt))

        if response is None:
            diagnostic = {
                **base_diagnostic,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "failure_type": type(last_error).__name__ if last_error else "UNKNOWN",
                "exception_message": str(last_error or "")[:240],
                "provider_availability": str(
                    self._runtime_state.get("disabled_reason") or "AVAILABLE"
                ),
            }
            self.diagnostics_by_query[diagnostic_key] = diagnostic
            raise RetrievalError(
                ErrorCode.WEB_TIMEOUT
                if isinstance(last_error, httpx.TimeoutException)
                else ErrorCode.WEB_PROVIDER_ERROR,
                "Bocha AI Search request failed",
                "bocha_ai_search",
                self.provider_name,
                retryable=True,
                details=diagnostic,
            ) from last_error

        response_details = self._response_details(response)
        if response.status_code in {401, 403}:
            diagnostic = {
                **base_diagnostic,
                **response_details,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            }
            if self._quota_exhausted(response_details) or response.status_code == 401:
                error = self._http_error(response, node="bocha_ai_search")
                diagnostic.update(dict(error.details or {}))
                self.diagnostics_by_query[diagnostic_key] = diagnostic
                raise error
            diagnostic.update(
                {
                    "disabled_for_runtime": False,
                    "reason": "AI_SEARCH_NOT_ENTITLED",
                    "provider_availability": "AI_SEARCH_NOT_ENTITLED",
                }
            )
            self.diagnostics_by_query[diagnostic_key] = diagnostic
            raise RetrievalError(
                ErrorCode.WEB_PROVIDER_ERROR,
                "Bocha AI Search is not entitled for this request",
                "bocha_ai_search",
                self.provider_name,
                retryable=False,
                details=diagnostic,
            )
        if response.is_error:
            error = self._http_error(response, node="bocha_ai_search")
            diagnostic = {
                **base_diagnostic,
                **response_details,
                **dict(error.details or {}),
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            }
            self.diagnostics_by_query[diagnostic_key] = diagnostic
            raise error

        try:
            payload_value = response.json()
        except ValueError as exc:
            diagnostic = {
                **base_diagnostic,
                **response_details,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "reason": "INVALID_JSON",
            }
            self.diagnostics_by_query[diagnostic_key] = diagnostic
            raise RetrievalError(
                ErrorCode.WEB_RESPONSE_PARSE_ERROR,
                "Bocha AI Search returned invalid JSON",
                "bocha_ai_search",
                self.provider_name,
                False,
                details=diagnostic,
            ) from exc

        if isinstance(payload_value, dict):
            envelope_code = payload_value.get("code")
            if envelope_code not in (None, 0, 200, "0", "200"):
                diagnostic = {
                    **base_diagnostic,
                    **response_details,
                    "provider_code": str(envelope_code)[:80],
                    "provider_message": str(
                        payload_value.get("message")
                        or payload_value.get("msg")
                        or payload_value.get("error")
                        or ""
                    )[:240],
                    "provider_log_id": str(
                        payload_value.get("log_id") or payload_value.get("logId") or ""
                    )[:120],
                    "elapsed_ms": int((time.monotonic() - started) * 1000),
                    "reason": "PROVIDER_ERROR_ENVELOPE",
                }
                self.diagnostics_by_query[diagnostic_key] = diagnostic
                raise RetrievalError(
                    ErrorCode.WEB_PROVIDER_ERROR,
                    "Bocha AI Search returned an error envelope",
                    "bocha_ai_search",
                    self.provider_name,
                    retryable=False,
                    details=diagnostic,
                )

        rows, recognized_path, answer = self._ai_result_rows(payload_value)
        if (
            not recognized_path
            and not answer
            and payload_value not in (None, {}, [], "")
        ):
            diagnostic = {
                **base_diagnostic,
                **response_details,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "reason": "UNRECOGNIZED_RESPONSE",
                "payload_keys": sorted(payload_value)[:20]
                if isinstance(payload_value, dict)
                else [type(payload_value).__name__],
            }
            self.diagnostics_by_query[diagnostic_key] = diagnostic
            raise RetrievalError(
                ErrorCode.WEB_RESPONSE_PARSE_ERROR,
                "Bocha AI Search returned an unrecognized response",
                "bocha_ai_search",
                self.provider_name,
                False,
                details=diagnostic,
            )

        normalized = self._normalize(
            task_id,
            query.query_id,
            {"data": {"webPages": {"value": rows}}},
            http_status=response.status_code,
        )
        normalization_diagnostic = dict(
            self.diagnostics_by_query.get(diagnostic_key, {})
        )
        source_rows: list[dict[str, Any]] = []
        for row in normalized:
            row.source_name = self.provider_name
            source_row = {
                "source_id": row.candidate_id,
                "url": row.source_ref.url,
                "title": row.title,
                "snippet": str(row.metadata.get("provider_snippet") or row.content),
                "summary": str(row.metadata.get("provider_summary") or row.content),
                "site_name": row.metadata.get("site_name", ""),
                "published_at": row.metadata.get("published_at"),
                "crawled_at": row.metadata.get("crawled_at"),
                "display_url": row.metadata.get("display_url", ""),
                "site_icon": row.metadata.get("site_icon", ""),
                "provider_source_id": row.metadata.get("provider_source_id", ""),
            }
            source_rows.append(source_row)
            row.metadata.update(
                {
                    "provider": "bocha_ai",
                    "provider_channel": "AI_SEARCH",
                    "provider_channels": ["AI_SEARCH"],
                    "ai_search_attempted": True,
                    "ai_search_success": bool(answer or normalized),
                    "ai_answer_available": bool(answer),
                    "ai_answer": answer,
                    "ai_answer_preview": answer[
                        : self.config.bocha_ai_answer_diagnostic_chars
                    ],
                    "recognized_result_path": recognized_path,
                }
            )
        self._entitlement = True
        diagnostic = {
            "provider": "bocha_ai",
            "provider_channel": "AI_SEARCH",
            "http_status": response.status_code,
            "provider_code": response_details.get("provider_code", ""),
            "provider_message": response_details.get("provider_message", ""),
            "provider_log_id": response_details.get("provider_log_id", ""),
            "ai_search_attempted": True,
            "recognized_result_path": recognized_path or None,
            "ai_answer_available": bool(answer),
            "ai_answer_preview": answer[: self.config.bocha_ai_answer_diagnostic_chars],
            "ai_answer": answer,
            "ai_source_bundle_count": len(normalized),
            "ai_source_rows": source_rows,
            "ai_search_success": bool(answer or normalized),
            "ai_search_failure": not bool(answer or normalized),
            "ai_search_answer_only": bool(answer and not normalized),
            "elapsed_ms": int((time.monotonic() - started) * 1000),
            "provider_availability": "AVAILABLE",
            "ai_search_include_applied": True,
            "ai_search_include_entry_count": len(AI_SEARCH_ALLOWED_INCLUDE),
            "provider_candidate_rows": list(
                normalization_diagnostic.get("provider_candidate_rows") or []
            ),
            "provider_raw_result_count": int(
                normalization_diagnostic.get("raw_result_count", len(rows))
            ),
            "provider_parsed_result_count": int(
                normalization_diagnostic.get("parsed_result_count", len(normalized))
            ),
            "provider_parse_error_count": int(
                normalization_diagnostic.get("parse_error_count", 0)
            ),
        }
        self.diagnostics_by_query[diagnostic_key] = diagnostic
        return normalized

    async def search(
        self,
        task_id: str,
        query: QueryItem,
    ) -> list[EvidenceCandidate]:
        diagnostic_key = (task_id, query.query_id)
        if not self.config.bocha_ai_search_enabled:
            self.diagnostics_by_query[diagnostic_key] = {
                "provider": "bocha_ai",
                "ai_search_attempted": False,
                "ai_search_success": False,
                "ai_search_failure": False,
                "reason": "AI_SEARCH_DISABLED_BY_CONFIG",
            }
            return []
        return await self._request(task_id, query)


class BochaHybridSearchClient:
    """Run AI Search first and use Web Search only as an empty/error fallback."""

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
        diagnostic_key = (task_id, query.query_id)
        ai_errors: list[Exception] = []
        try:
            ai_rows = await self.ai.search(task_id, query)
        except Exception as exc:
            ai_errors.append(exc)
            ai_rows = []
        ai_diag = dict(self.ai.diagnostics_by_query.get(diagnostic_key, {}))
        ai_success = bool(
            ai_rows
            or ai_diag.get("ai_search_success")
            or ai_diag.get("ai_answer")
            or ai_diag.get("ai_source_rows")
        )

        direct_only = bool(self.web.config.ai_search_direct_rewrite_enabled)
        web_rows: list[EvidenceCandidate] = []
        web_errors: list[Exception] = []
        web_diag: dict[str, Any] = {}
        if not ai_success and not direct_only:
            try:
                web_rows = await self.web.search(task_id, query)
            except Exception as exc:
                web_errors.append(exc)
                web_rows = []
            web_diag = dict(self.web.diagnostics_by_query.get(diagnostic_key, {}))

        errors = [*ai_errors, *web_errors]

        def error_row(error: BaseException) -> dict[str, Any]:
            if isinstance(error, RetrievalError):
                return {
                    "type": type(error).__name__,
                    "code": error.code.value,
                    "message": error.message,
                    "retryable": error.retryable,
                    "details": dict(error.details or {}),
                }
            return {
                "type": type(error).__name__,
                "code": "UNEXPECTED_ERROR",
                "message": str(error)[:240],
                "retryable": False,
                "details": {},
            }

        merged: dict[str, EvidenceCandidate] = {}
        order: list[str] = []
        for channel, rows in (("AI_SEARCH", ai_rows), ("WEB_SEARCH", web_rows)):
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
        diagnostic = {
            "provider": "bocha_hybrid",
            "provider_route": (
                "AI_SEARCH_DIRECT"
                if ai_success
                else "AI_SEARCH_DIRECT_FAILED"
                if direct_only
                else "BOCHA_WEB_FALLBACK"
            ),
            "ai_search_attempted": bool(ai_diag.get("ai_search_attempted"))
            or bool(ai_errors),
            "web_search_attempted": bool(not ai_success and not direct_only),
            "web_result_count": len(web_rows),
            "ai_result_count": len(ai_rows),
            "merged_result_count": len(result),
            "channel_error_count": len(errors),
            "channel_errors": [error_row(error) for error in errors],
            "ai_search_disabled": self.ai._entitlement is False,
            "ai_search_success": ai_success,
            "ai_search_failure": not ai_success,
            "ai_search_answer_only": bool(ai_diag.get("ai_search_answer_only")),
            "ai_search_answer_available": bool(ai_diag.get("ai_answer_available")),
            "ai_search_answer": ai_diag.get("ai_answer"),
            "ai_search_sources": list(ai_diag.get("ai_source_rows") or []),
            "ai_answer_available": bool(ai_diag.get("ai_answer_available")),
            "ai_answer": ai_diag.get("ai_answer"),
            "ai_source_rows": list(ai_diag.get("ai_source_rows") or []),
            "ai_source_bundle_count": int(ai_diag.get("ai_source_bundle_count") or 0),
            "recognized_result_path": ai_diag.get("recognized_result_path"),
            "ai_search_fallback_web": bool(not ai_success and not direct_only),
            "provider_availability": str(
                ai_diag.get("provider_availability")
                or self.web._runtime_state.get("disabled_reason")
                or "AVAILABLE"
            ),
            "ai_search_diagnostic": ai_diag,
            "web_search_diagnostic": web_diag,
        }
        self.diagnostics_by_query[diagnostic_key] = diagnostic

        if direct_only and not ai_success:
            if errors:
                first = errors[0]
                if isinstance(first, RetrievalError):
                    details = dict(first.details or {})
                    details.update(
                        {
                            "ai_search_diagnostic": ai_diag,
                            "channel_errors": diagnostic["channel_errors"],
                            "direct_route_required": True,
                        }
                    )
                    first.details = details
                    raise first
                raise RetrievalError(
                    ErrorCode.WEB_PROVIDER_ERROR,
                    "Bocha AI Search Direct failed",
                    "bocha_ai_search",
                    self.provider_name,
                    retryable=False,
                    details={
                        "ai_search_diagnostic": ai_diag,
                        "channel_errors": diagnostic["channel_errors"],
                        "direct_route_required": True,
                    },
                ) from first
            return []

        if not result and errors:
            first = errors[0]
            if isinstance(first, RetrievalError):
                details = dict(first.details or {})
                details.update(
                    {
                        "ai_search_diagnostic": ai_diag,
                        "web_search_diagnostic": web_diag,
                        "channel_errors": diagnostic["channel_errors"],
                    }
                )
                first.details = details
                raise first
            raise RetrievalError(
                ErrorCode.WEB_PROVIDER_ERROR,
                "Both Bocha search channels failed",
                "bocha_hybrid_search",
                self.provider_name,
                True,
                details={
                    "ai_search_diagnostic": ai_diag,
                    "web_search_diagnostic": web_diag,
                    "channel_errors": diagnostic["channel_errors"],
                },
            ) from first

        for rank, row in enumerate(result, start=1):
            row.metadata.update(
                {
                    "hybrid_rank": rank,
                    "provider": "bocha_hybrid",
                    "provider_route": diagnostic["provider_route"],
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

    def _direct_only(self) -> bool:
        primary_web = getattr(self.primary, "web", None)
        config = getattr(primary_web, "config", None) or getattr(
            self.primary, "config", None
        )
        return bool(
            config is not None
            and getattr(config, "ai_search_direct_rewrite_enabled", False)
        )

    async def search(
        self,
        task_id: str,
        query: QueryItem,
    ) -> list[EvidenceCandidate]:
        diagnostic_key = (task_id, query.query_id)
        primary_error: RetrievalError | None = None
        primary_diagnostic: dict[str, Any] = {}
        try:
            rows = await self.primary.search(task_id, query)
            primary_diagnostic = dict(
                getattr(self.primary, "diagnostics_by_query", {}).get(
                    diagnostic_key,
                    {},
                )
            )
            if rows or primary_diagnostic.get("ai_search_success"):
                self.diagnostics_by_query[diagnostic_key] = {
                    **primary_diagnostic,
                    "fallback_used": False,
                    "provider_route": primary_diagnostic.get("provider_route")
                    or "PRIMARY",
                    "primary_provider": getattr(
                        self.primary, "provider_name", type(self.primary).__name__
                    ),
                }
                return rows
        except RetrievalError as exc:
            primary_error = exc
            # The primary provider records the useful HTTP/provider envelope
            # before raising.  Read it here as well; the old code only read
            # diagnostics after successful calls and therefore hid the root
            # Bocha failure behind a successful Volcano fallback.
            primary_diagnostic = dict(
                getattr(self.primary, "diagnostics_by_query", {}).get(
                    diagnostic_key,
                    {},
                )
            )
            if not primary_diagnostic:
                primary_diagnostic = dict(exc.details or {})
        if self._direct_only():
            diagnostic = {
                **primary_diagnostic,
                "fallback_used": False,
                "provider_route": "AI_SEARCH_DIRECT_FAILED",
                "direct_route_required": True,
                "primary_error_code": (
                    primary_error.code.value
                    if primary_error is not None
                    else "EMPTY_AI_SEARCH_RESULT"
                ),
                "primary_error_message": (
                    primary_error.message if primary_error is not None else ""
                ),
                "primary_error_details": (
                    dict(primary_error.details or {})
                    if primary_error is not None
                    else {}
                ),
            }
            self.diagnostics_by_query[diagnostic_key] = diagnostic
            if primary_error is not None:
                raise primary_error
            return []
        try:
            rows = await self.fallback.search(task_id, query)
            fallback_diagnostic = dict(
                getattr(self.fallback, "diagnostics_by_query", {}).get(
                    diagnostic_key,
                    {},
                )
            )
        except RetrievalError as exc:
            details = dict(exc.details or {})
            if primary_error is not None:
                details.update(
                    {
                        "primary_error_code": primary_error.code.value,
                        "primary_error_message": primary_error.message,
                        "primary_error_details": dict(primary_error.details or {}),
                        "primary_diagnostic": primary_diagnostic,
                    }
                )
            exc.details = details
            self.diagnostics_by_query[diagnostic_key] = {
                **primary_diagnostic,
                "fallback_used": True,
                "fallback_failed": True,
                "fallback_error_code": exc.code.value,
                "fallback_error_message": exc.message,
                "fallback_error_details": details,
            }
            raise
        for row in rows:
            row.metadata["provider_fallback_used"] = True
            if primary_error is not None:
                row.metadata["primary_provider_error"] = primary_error.code.value
                row.metadata["primary_provider_availability"] = str(
                    (primary_error.details or {}).get("provider_availability") or ""
                )
        self.diagnostics_by_query[diagnostic_key] = {
            **primary_diagnostic,
            "fallback_used": True,
            "provider_route": "VOLCANO_WEB_FALLBACK",
            "ai_search_fallback_web": True,
            "fallback_result_count": len(rows),
            "primary_provider": getattr(
                self.primary, "provider_name", type(self.primary).__name__
            ),
            "fallback_provider": getattr(
                self.fallback, "provider_name", type(self.fallback).__name__
            ),
            "fallback_diagnostic": fallback_diagnostic,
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
