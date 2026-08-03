"""Redis-backed snapshots for complete Structured Query results.

Only Structured rows live here.  Job state, checkpoints, projected results and
business events remain in the existing LangGraph/PostgreSQL path.
"""

from __future__ import annotations

import json
import math
import os
import uuid
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, SecretStr


STRUCTURED_RESULT_TTL_SECONDS = 5_184_000


class StructuredSnapshotError(RuntimeError):
    """A Structured result could not be persisted or read safely."""


class StructuredDataType(StrEnum):
    SCALAR = "SCALAR"
    LIST = "LIST"
    TABLE = "TABLE"


class StructuredRedisConfig(BaseModel):
    host: str
    port: int = Field(default=6379, ge=1, le=65535)
    password: SecretStr | None = None
    database: int = Field(default=2, ge=0)
    timeout_ms: int = Field(default=10000, ge=100)
    ssl: bool = False
    prefix: str = "hypoargus:structured"
    ttl_seconds: int = Field(default=STRUCTURED_RESULT_TTL_SECONDS, ge=60)
    page_size: int = Field(default=100, ge=1, le=10000)

    @classmethod
    def from_env(cls) -> StructuredRedisConfig | None:
        host = os.environ.get("HYPOARGUS_REDIS_HOST", "").strip()
        if not host:
            return None
        return cls(
            host=host,
            port=int(os.environ.get("HYPOARGUS_REDIS_PORT", "6379")),
            password=os.environ.get("HYPOARGUS_REDIS_PASSWORD") or None,
            database=int(os.environ.get("HYPOARGUS_REDIS_DB", "2")),
            timeout_ms=int(os.environ.get("HYPOARGUS_REDIS_TIMEOUT_MS", "10000")),
            ssl=os.environ.get("HYPOARGUS_REDIS_SSL", "false").lower()
            in {"1", "true", "yes", "on"},
            prefix=os.environ.get(
                "HYPOARGUS_STRUCTURED_REDIS_PREFIX", "hypoargus:structured"
            ).rstrip(":"),
            ttl_seconds=int(
                os.environ.get(
                    "HYPOARGUS_STRUCTURED_RESULT_TTL_SECONDS",
                    str(STRUCTURED_RESULT_TTL_SECONDS),
                )
            ),
            page_size=int(os.environ.get("HYPOARGUS_STRUCTURED_PAGE_SIZE", "100")),
        )


class StructuredSnapshotMeta(BaseModel):
    structured_result_id: str
    redis_key: str | None = None
    data_type: StructuredDataType
    row_count: int
    column_count: int
    columns: list[str] = Field(default_factory=list)
    page_size: int
    page_count: int
    value: Any | None = None
    unit: str | None = None


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    raise TypeError(f"unsupported Structured JSON value: {type(value).__name__}")


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def _classify(rows: list[dict[str, Any]], columns: list[str]) -> StructuredDataType:
    column_count = len(columns)
    if len(rows) == 1 and column_count == 1:
        return StructuredDataType.SCALAR
    if column_count == 1:
        return StructuredDataType.LIST
    return StructuredDataType.TABLE


class StructuredSnapshotRepository:
    """Async redis-py repository with one lazily-created event-loop-local pool."""

    def __init__(self, config: StructuredRedisConfig, *, client: Any | None = None) -> None:
        self.config = config
        self._client = client
        self._owns_client = client is None

    @classmethod
    def from_env(cls) -> StructuredSnapshotRepository | None:
        config = StructuredRedisConfig.from_env()
        return cls(config) if config is not None else None

    def _redis(self) -> Any:
        if self._client is None:
            try:
                from redis.asyncio import Redis
            except ImportError as exc:  # pragma: no cover - deployment dependency check
                raise StructuredSnapshotError(
                    "redis[hiredis] dependency is not installed"
                ) from exc
            timeout_seconds = self.config.timeout_ms / 1000
            self._client = Redis(
                host=self.config.host,
                port=self.config.port,
                db=self.config.database,
                password=(
                    self.config.password.get_secret_value()
                    if self.config.password is not None
                    else None
                ),
                ssl=self.config.ssl,
                socket_timeout=timeout_seconds,
                socket_connect_timeout=timeout_seconds,
                decode_responses=True,
                max_connections=20,
            )
        return self._client

    def _meta_key(self, result_id: str) -> str:
        return f"{self.config.prefix}:{result_id}:meta"

    def _page_key(self, result_id: str, page: int) -> str:
        return f"{self.config.prefix}:{result_id}:page:{page}"

    def selected_result_key(self, job_id: str, result_id: str) -> str:
        return f"{self.config.prefix}:{job_id}:{result_id}"

    async def ping(self) -> bool:
        try:
            return bool(await self._redis().ping())
        except Exception as exc:
            raise StructuredSnapshotError("Redis PING failed") from exc

    async def save_result(
        self,
        rows: list[dict[str, Any]],
        columns: list[str] | None = None,
        *,
        unit: str | None = None,
        structured_result_id: str | None = None,
    ) -> StructuredSnapshotMeta:
        result_id = structured_result_id or f"sr_{uuid.uuid4().hex}"
        normalized_columns = list(columns or [])
        if not normalized_columns:
            normalized_columns = list(dict.fromkeys(key for row in rows for key in row))
        data_type = _classify(rows, normalized_columns)
        scalar_value = None
        page_count = 0
        if data_type is StructuredDataType.SCALAR:
            raw_scalar = rows[0].get(normalized_columns[0]) if normalized_columns else None
            # Keep the returned metadata identical to its Redis JSON representation.
            scalar_value = json.loads(_dumps(raw_scalar))
        elif rows:
            page_count = math.ceil(len(rows) / self.config.page_size)
        meta = StructuredSnapshotMeta(
            structured_result_id=result_id,
            redis_key=self._meta_key(result_id),
            data_type=data_type,
            row_count=len(rows),
            column_count=len(normalized_columns),
            columns=normalized_columns,
            page_size=self.config.page_size,
            page_count=page_count,
            value=scalar_value,
            unit=unit,
        )
        keys = [self._meta_key(result_id)]
        keys.extend(self._page_key(result_id, page) for page in range(1, page_count + 1))
        redis = self._redis()
        try:
            pipe = redis.pipeline(transaction=True)
            pipe.set(keys[0], _dumps(meta.model_dump(mode="json")), ex=self.config.ttl_seconds)
            for page in range(1, page_count + 1):
                start = (page - 1) * self.config.page_size
                page_rows = rows[start : start + self.config.page_size]
                payload = {
                    "page": page,
                    "page_size": self.config.page_size,
                    "total_rows": len(rows),
                    "rows": page_rows,
                }
                pipe.set(
                    self._page_key(result_id, page),
                    _dumps(payload),
                    ex=self.config.ttl_seconds,
                )
            await pipe.execute()
        except Exception as exc:
            try:
                await redis.delete(*keys)
            except Exception:
                pass
            raise StructuredSnapshotError("Structured Redis snapshot write failed") from exc
        return meta

    async def save_selected_result(
        self,
        *,
        job_id: str,
        provisional_result: dict[str, Any],
    ) -> StructuredSnapshotMeta:
        """Atomically persist one Judgment-selected complete result under one key."""

        result_id = str(provisional_result.get("structured_result_id") or "").strip()
        if not result_id:
            raise StructuredSnapshotError("selected Structured result has no stable ID")
        rows = list(provisional_result.get("rows") or [])
        columns = list(provisional_result.get("columns") or [])
        if not columns:
            columns = list(dict.fromkeys(key for row in rows for key in row))
        data_type = _classify(rows, columns)
        page_count = math.ceil(len(rows) / self.config.page_size) if rows else 0
        redis_key = self.selected_result_key(job_id, result_id)
        meta = StructuredSnapshotMeta(
            structured_result_id=result_id,
            redis_key=redis_key,
            data_type=data_type,
            row_count=len(rows),
            column_count=len(columns),
            columns=columns,
            page_size=self.config.page_size,
            page_count=page_count,
            value=(
                json.loads(_dumps(rows[0].get(columns[0])))
                if data_type is StructuredDataType.SCALAR and columns
                else None
            ),
            unit=provisional_result.get("unit"),
        )
        payload = {
            "schema_version": "structured-selected-result/v1",
            "job_id": job_id,
            "structured_result_id": result_id,
            "redis_key": redis_key,
            "task_id": next(
                iter(provisional_result.get("task_ids") or []),
                None,
            ),
            "task_ids": list(provisional_result.get("task_ids") or []),
            "paragraph_id": provisional_result.get("paragraph_id"),
            "scenario_key": provisional_result.get("scenario_key"),
            "tool_name": provisional_result.get("tool_name"),
            "query_arguments": dict(provisional_result.get("arguments") or {}),
            "status": "SUCCESS",
            "query_summary": provisional_result.get("query_summary"),
            "summary": provisional_result.get("result_summary")
            or provisional_result.get("query_summary"),
            "data_type": meta.data_type.value,
            "columns": columns,
            "row_count": meta.row_count,
            "column_count": meta.column_count,
            "meta": meta.model_dump(mode="json"),
            "rows": rows,
            "created_at": datetime.now(UTC).isoformat(),
            "expires_in_seconds": self.config.ttl_seconds,
        }
        redis = self._redis()
        try:
            pipe = redis.pipeline(transaction=True)
            pipe.set(redis_key, _dumps(payload), ex=self.config.ttl_seconds)
            await pipe.execute()
        except Exception as exc:
            try:
                await redis.delete(redis_key)
            except Exception:
                pass
            raise StructuredSnapshotError("selected Structured Redis write failed") from exc
        return meta

    async def get_selected_result(self, redis_key: str) -> dict[str, Any] | None:
        expected_prefix = f"{self.config.prefix}:"
        if not redis_key.startswith(expected_prefix):
            raise ValueError("redis_key is outside the Structured result namespace")
        try:
            raw = await self._redis().get(redis_key)
        except Exception as exc:
            raise StructuredSnapshotError("selected Structured Redis read failed") from exc
        return json.loads(raw) if raw else None

    async def get_meta(self, structured_result_id: str) -> StructuredSnapshotMeta | None:
        try:
            raw = await self._redis().get(self._meta_key(structured_result_id))
        except Exception as exc:
            raise StructuredSnapshotError("Structured Redis meta read failed") from exc
        return StructuredSnapshotMeta.model_validate_json(raw) if raw else None

    async def get_page(self, structured_result_id: str, page: int) -> dict[str, Any] | None:
        if page < 1:
            raise ValueError("page must be >= 1")
        try:
            raw = await self._redis().get(self._page_key(structured_result_id, page))
        except Exception as exc:
            raise StructuredSnapshotError("Structured Redis page read failed") from exc
        return json.loads(raw) if raw else None

    async def materialize_result(self, structured_result_id: str) -> dict[str, Any] | None:
        """Read all legacy paged rows, failing closed if any page is missing."""

        meta = await self.get_meta(structured_result_id)
        if meta is None:
            return None
        if meta.data_type is StructuredDataType.SCALAR:
            rows = [{meta.columns[0]: meta.value}] if meta.columns else []
        else:
            rows: list[dict[str, Any]] = []
            for page in range(1, meta.page_count + 1):
                value = await self.get_page(structured_result_id, page)
                if value is None:
                    return None
                rows.extend(value.get("rows") or [])
        return {"meta": meta.model_dump(mode="json"), "rows": rows}

    async def delete_result(self, structured_result_id: str) -> None:
        meta = await self.get_meta(structured_result_id)
        keys = [self._meta_key(structured_result_id)]
        if meta is not None:
            keys.extend(
                self._page_key(structured_result_id, page)
                for page in range(1, meta.page_count + 1)
            )
        try:
            await self._redis().delete(*keys)
        except Exception as exc:
            raise StructuredSnapshotError("Structured Redis snapshot delete failed") from exc

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
        self._client = None


async def persist_selected_structured_results(
    *,
    job_id: str,
    provisional_results: list[dict[str, Any]],
    selected_result_ids: list[str],
    repository: StructuredSnapshotRepository | None,
) -> dict[str, Any]:
    """Persist only explicitly selected provisional results, degrading per result."""

    selected_ids = list(dict.fromkeys(value for value in selected_result_ids if value))
    provisional_by_id = {
        str(row.get("structured_result_id")): row
        for row in provisional_results
        if row.get("status") == "SUCCESS" and row.get("structured_result_id")
    }
    final_snapshots: list[dict[str, Any]] = []
    warnings: list[str] = []
    attempt_count = 0
    failure_count = 0
    for result_id in selected_ids:
        row = provisional_by_id.get(result_id)
        if row is None:
            warnings.append(f"STRUCTURED_SELECTED_RESULT_MISSING:{result_id}")
            continue
        attempt_count += 1
        if repository is None:
            failure_count += 1
            warnings.append(f"STRUCTURED_REDIS_NOT_CONFIGURED:{result_id}")
            continue
        try:
            meta = await repository.save_selected_result(
                job_id=job_id,
                provisional_result=row,
            )
        except Exception as exc:  # one failed result must not cancel the others
            failure_count += 1
            warnings.append(f"STRUCTURED_REDIS_WRITE_FAILED:{result_id}:{type(exc).__name__}")
            continue
        final_snapshots.append(
            {
                "structured_result_id": result_id,
                "redis_key": meta.redis_key,
                "task_id": next(
                    iter(row.get("task_ids") or row.get("target_task_ids") or []),
                    None,
                ),
                "paragraph_id": str(row.get("paragraph_id") or ""),
                "task_ids": list(row.get("task_ids") or row.get("target_task_ids") or []),
                "scenario_key": str(row.get("scenario_key") or ""),
                "tool_name": str(row.get("tool_name") or ""),
                "status": "SUCCESS",
                "query_summary": str(row.get("query_summary") or ""),
                "result_summary": str(row.get("result_summary") or ""),
                "summary": str(row.get("result_summary") or row.get("query_summary") or ""),
                "data_type": meta.data_type.value,
                "row_count": meta.row_count,
                "column_count": meta.column_count,
                "page_size": meta.page_size,
                "page_count": meta.page_count,
            }
        )
    return {
        "selected_count": len(selected_ids),
        "attempt_count": attempt_count,
        "success_count": len(final_snapshots),
        "failure_count": failure_count,
        "final_snapshots": final_snapshots,
        "warnings": warnings,
    }


__all__ = [
    "STRUCTURED_RESULT_TTL_SECONDS",
    "StructuredDataType",
    "StructuredRedisConfig",
    "StructuredSnapshotError",
    "StructuredSnapshotMeta",
    "StructuredSnapshotRepository",
    "persist_selected_structured_results",
]
