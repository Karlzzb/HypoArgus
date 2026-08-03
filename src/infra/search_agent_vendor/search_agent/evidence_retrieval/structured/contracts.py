"""Structured Tool Calling schemas shared by registry, executor and tracing."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import Field

from ..schemas import StrictModel


def stable_structured_result_id(
    *,
    job_id: str,
    task_ids: list[str],
    scenario_key: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> str:
    """Return the business-stable ID used from provisional result to API output."""

    normalized = {
        "job_id": str(job_id).strip(),
        "task_ids": sorted({str(value).strip() for value in task_ids if str(value).strip()}),
        "scenario_key": str(scenario_key).strip(),
        "tool_name": str(tool_name).strip(),
        "arguments": arguments,
    }
    payload = json.dumps(
        normalized,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return f"sr_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:32]}"


class StructuredToolResult(StrictModel):
    tool_call_id: str
    tool_name: str
    scenario_key: str
    status: Literal["SUCCESS", "NO_DATA", "INVALID_ARGUMENT", "PERMISSION_DENIED", "TOOL_ERROR"]
    query_summary: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    dataset_id: str | None = None
    query_execution_id: str | None = None
    server_elapsed_ms: int | None = None
    target_task_ids: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    structured_result_id: str | None = None
    structured_data_type: Literal["SCALAR", "LIST", "TABLE"] | None = None
    structured_column_count: int | None = None
    structured_page_size: int | None = None
    structured_page_count: int | None = None


class StructuredToolCallRecord(StrictModel):
    tool_call_id: str
    tool_name: str
    scenario_key: str
    paragraph_id: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: str = "PENDING"
    target_task_ids: list[str] = Field(default_factory=list)
    started_at: str | None = None
    ended_at: str | None = None
    elapsed_ms: int = 0
    error: str | None = None
    row_count: int = 0
    dataset_id: str | None = None
    query_execution_id: str | None = None
    server_elapsed_ms: int | None = None
    structured_result_id: str | None = None
    structured_data_type: Literal["SCALAR", "LIST", "TABLE"] | None = None
    structured_column_count: int | None = None
    structured_page_size: int | None = None
    structured_page_count: int | None = None


class StructuredQueryResponse(StrictModel):
    """Authoritative response envelope returned by the Structured HTTP API."""

    rows: list[dict[str, Any]] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    row_count: int = 0
    dataset_id: str | None = None
    query_execution_id: str | None = None
    server_elapsed_ms: int | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class NoStructuredQueryArgs(StrictModel):
    reason: str = Field(description="为什么该段落不适用于任何已注册结构化场景")
    evaluated_task_ids: list[str] = Field(description="已经评估的全部 SearchAgent task_id")

    tool_call_id: str | None = Field(default=None, description="Internal ToolNode call identifier; callers must omit it.")


def utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


__all__ = [
    "NoStructuredQueryArgs", "StructuredQueryResponse", "StructuredToolCallRecord", "StructuredToolResult",
    "stable_structured_result_id", "utc_now",
]
