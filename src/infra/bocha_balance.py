"""Concurrency-safe Bocha account-balance preflight.

The balance endpoint is a control-plane dependency, not part of SearchAgent's
retrieval graph.  Startup always performs a real request; job creation may
reuse the last result for a short bounded interval.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import httpx

from api_layer.errors import ApiError, ErrorCode

__all__ = ["BochaBalanceService", "BochaBalanceSnapshot"]

_logger = logging.getLogger(__name__)
_SUCCESS_CODES = {0, 200, "0", "200"}
_INSUFFICIENT_MARKERS = (
    "insufficient balance",
    "not have enough money",
    "arrears",
    "overdue",
    "quota exhausted",
    "disabled",
    "inactive",
    "suspended",
    "余额不足",
    "欠费",
    "欠款",
    "停用",
    "已禁用",
)
_AUTH_MARKERS = (
    "authentication",
    "unauthorized",
    "invalid api key",
    "invalid token",
    "鉴权",
    "认证失败",
    "密钥无效",
)


class _Counter(Protocol):
    def inc(self, n: int = 1) -> None: ...


@dataclass(frozen=True)
class BochaBalanceSnapshot:
    """Secret-free cached preflight outcome."""

    checked_at: float
    error_code: ErrorCode | None = None
    message: str = ""

    @property
    def sufficient(self) -> bool:
        return self.error_code is None


class BochaBalanceService:
    """Query ``GET /v1/fund/remaining`` and fail closed on unsafe states."""

    def __init__(
        self,
        *,
        api_key: str | None,
        base_url: str = "https://api.bochaai.com",
        balance_path: str = "/v1/fund/remaining",
        cache_ttl_seconds: float = 30.0,
        timeout_seconds: float = 10.0,
        client: httpx.AsyncClient | None = None,
        metrics: object | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self._balance_path = balance_path
        self._cache_ttl_seconds = max(0.0, float(cache_ttl_seconds))
        self._clock = clock
        self._metrics = metrics
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            follow_redirects=False,
            trust_env=False,
        )
        self._request_lock = asyncio.Lock()
        self._state_lock = threading.RLock()
        self._cached: BochaBalanceSnapshot | None = None

    @classmethod
    def from_env(
        cls,
        *,
        metrics: object | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> BochaBalanceService:
        api_key = next(
            (
                os.environ[name]
                for name in (
                    "BOCHA_SEARCH_API_KEY",
                    "BOCHA_AI_SEARCH_API_KEY",
                    "BOCHA_API_KEY",
                    "EVIDENCE_RETRIEVAL_BOCHA_API_KEY",
                )
                if os.environ.get(name)
            ),
            None,
        )
        base_url = next(
            (
                os.environ[name]
                for name in (
                    "BOCHA_SEARCH_BASE_URL",
                    "BOCHA_AI_SEARCH_BASE_URL",
                    "BOCHA_BASE_URL",
                    "EVIDENCE_RETRIEVAL_BOCHA_BASE_URL",
                )
                if os.environ.get(name)
            ),
            "https://api.bochaai.com",
        )
        return cls(
            api_key=api_key,
            base_url=base_url,
            balance_path=os.environ.get(
                "BOCHA_BALANCE_PATH", "/v1/fund/remaining"
            ),
            cache_ttl_seconds=_float_env(
                "BOCHA_BALANCE_CACHE_TTL_SECONDS", 30.0
            ),
            timeout_seconds=_float_env("BOCHA_BALANCE_TIMEOUT_SECONDS", 10.0),
            client=client,
            metrics=metrics,
        )

    def _inc(self, name: str) -> None:
        metric = getattr(self._metrics, name, None)
        if metric is not None and hasattr(metric, "inc"):
            metric.inc()

    def _cached_snapshot(self) -> BochaBalanceSnapshot | None:
        with self._state_lock:
            cached = self._cached
            if (
                cached is not None
                and self._clock() - cached.checked_at <= self._cache_ttl_seconds
            ):
                return cached
            return None

    def _store(self, snapshot: BochaBalanceSnapshot) -> None:
        with self._state_lock:
            self._cached = snapshot

    @staticmethod
    def _raise_snapshot(snapshot: BochaBalanceSnapshot) -> None:
        if snapshot.error_code is not None:
            raise ApiError(snapshot.error_code, snapshot.message)

    async def preflight(self, *, use_cache: bool = True) -> None:
        """Validate account availability without exposing the exact balance."""

        if use_cache:
            cached = self._cached_snapshot()
            if cached is not None:
                self._inc("bocha_balance_cache_hit_count")
                if cached.error_code is ErrorCode.BOCHA_INSUFFICIENT_BALANCE:
                    self._inc("bocha_insufficient_balance_block_count")
                self._raise_snapshot(cached)
                return

        async with self._request_lock:
            if use_cache:
                cached = self._cached_snapshot()
                if cached is not None:
                    self._inc("bocha_balance_cache_hit_count")
                    if cached.error_code is ErrorCode.BOCHA_INSUFFICIENT_BALANCE:
                        self._inc("bocha_insufficient_balance_block_count")
                    self._raise_snapshot(cached)
                    return
            snapshot = await self._real_check()
            self._store(snapshot)
            if snapshot.error_code is ErrorCode.BOCHA_INSUFFICIENT_BALANCE:
                self._inc("bocha_insufficient_balance_block_count")
            self._raise_snapshot(snapshot)

    async def _real_check(self) -> BochaBalanceSnapshot:
        self._inc("bocha_balance_check_count")
        checked_at = self._clock()
        if not self._api_key:
            self._inc("bocha_balance_check_failure_count")
            _logger.error("Bocha balance preflight failed: credential is not configured")
            return BochaBalanceSnapshot(
                checked_at=checked_at,
                error_code=ErrorCode.BOCHA_AUTHENTICATION_FAILED,
                message="Bocha authentication failed. Check the configured API credential.",
            )
        try:
            response = await self._client.get(
                self._balance_path,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Accept": "application/json",
                },
            )
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            self._inc("bocha_balance_check_failure_count")
            _logger.error(
                "Bocha balance preflight request failed: %s", type(exc).__name__
            )
            return BochaBalanceSnapshot(
                checked_at=checked_at,
                error_code=ErrorCode.BOCHA_BALANCE_CHECK_FAILED,
                message="Unable to verify the Bocha account balance. Try again later.",
            )

        try:
            payload = response.json()
        except ValueError:
            payload = None
        message = _provider_message(payload)
        message_folded = message.casefold()

        response_code = payload.get("code") if isinstance(payload, dict) else None
        if (
            response.status_code in {401, 403}
            or response_code in {401, 403, "401", "403"}
            or any(marker in _flatten_text(payload).casefold() for marker in _AUTH_MARKERS)
        ):
            self._inc("bocha_balance_check_failure_count")
            _logger.error(
                "Bocha balance preflight authentication failed status=%d",
                response.status_code,
            )
            return BochaBalanceSnapshot(
                checked_at=checked_at,
                error_code=ErrorCode.BOCHA_AUTHENTICATION_FAILED,
                message="Bocha authentication failed. Check the configured API credential.",
            )
        if any(marker in message_folded for marker in _INSUFFICIENT_MARKERS):
            self._inc("bocha_balance_check_success_count")
            _logger.error("Bocha balance preflight blocked an unavailable account")
            return _insufficient_snapshot(checked_at)
        if response.is_error:
            self._inc("bocha_balance_check_failure_count")
            _logger.error(
                "Bocha balance preflight returned HTTP %d", response.status_code
            )
            return BochaBalanceSnapshot(
                checked_at=checked_at,
                error_code=ErrorCode.BOCHA_BALANCE_CHECK_FAILED,
                message="Unable to verify the Bocha account balance. Try again later.",
            )
        if not isinstance(payload, dict):
            return self._invalid_snapshot(checked_at)

        code = payload.get("code")
        success = payload.get("success")
        if success is not True or code not in _SUCCESS_CODES:
            if any(
                marker in _flatten_text(payload).casefold()
                for marker in _INSUFFICIENT_MARKERS
            ):
                self._inc("bocha_balance_check_success_count")
                return _insufficient_snapshot(checked_at)
            return self._invalid_snapshot(checked_at)
        data = payload.get("data")
        if not isinstance(data, dict):
            return self._invalid_snapshot(checked_at)
        remaining = data.get("remaining")
        if isinstance(remaining, bool) or not isinstance(remaining, (int, float)):
            return self._invalid_snapshot(checked_at)
        status_text = _flatten_text(
            {
                key: value
                for key, value in data.items()
                if key.casefold() in {"status", "state", "accountstatus", "enabled"}
            }
        ).casefold()
        explicitly_disabled = any(
            data.get(key) is False for key in ("enabled", "active", "available")
        )
        if remaining <= 0 or explicitly_disabled or any(
            marker in status_text for marker in _INSUFFICIENT_MARKERS
        ):
            self._inc("bocha_balance_check_success_count")
            _logger.error("Bocha balance preflight found insufficient account funds")
            return _insufficient_snapshot(checked_at)

        self._inc("bocha_balance_check_success_count")
        _logger.info("Bocha balance preflight succeeded")
        return BochaBalanceSnapshot(checked_at=checked_at)

    def _invalid_snapshot(self, checked_at: float) -> BochaBalanceSnapshot:
        self._inc("bocha_balance_check_failure_count")
        _logger.error("Bocha balance preflight returned an invalid response envelope")
        return BochaBalanceSnapshot(
            checked_at=checked_at,
            error_code=ErrorCode.BOCHA_BALANCE_RESPONSE_INVALID,
            message="Bocha returned an invalid balance response. Try again later.",
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _provider_message(payload: object) -> str:
    if not isinstance(payload, dict):
        return ""
    return str(
        payload.get("message")
        or payload.get("msg")
        or payload.get("error")
        or ""
    ).strip()


def _flatten_text(value: object) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten_text(item) for item in value.values())
    if isinstance(value, (list, tuple, set)):
        return " ".join(_flatten_text(item) for item in value)
    return str(value or "")


def _insufficient_snapshot(checked_at: float) -> BochaBalanceSnapshot:
    return BochaBalanceSnapshot(
        checked_at=checked_at,
        error_code=ErrorCode.BOCHA_INSUFFICIENT_BALANCE,
        message=(
            "Bocha account balance is insufficient. Please recharge the account "
            "before creating a new revision job."
        ),
    )
