"""Auditable ObservationPool for the shared ReAct retrieval kernel."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import Field

from .schemas import StrictModel


class ObservationStatus(StrEnum):
    PLANNED = "PLANNED"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    EMPTY = "EMPTY"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class ObservationRecord(StrictModel):
    observation_id: str
    task_id: str
    iteration: int = Field(ge=0)
    tool_family: str
    tool_name: str
    status: ObservationStatus
    query: dict[str, Any] | str | None = None
    result_refs: list[dict[str, Any] | str] = Field(default_factory=list)
    error_code: str | None = None


class ObservationPool:
    """Request-local append-only observations.

    The pool intentionally has no timeout status.  Transport failures are
    represented as FAILED observations and remain visible to the Planner and
    Evidence Judge.
    """

    def __init__(self) -> None:
        self._rows: list[ObservationRecord] = []

    def append(self, record: ObservationRecord) -> ObservationRecord:
        self._rows.append(record)
        return record

    def add(
        self,
        *,
        observation_id: str,
        task_id: str,
        iteration: int,
        tool_family: str,
        tool_name: str,
        status: ObservationStatus,
        query: dict[str, Any] | str | None = None,
        result_refs: list[dict[str, Any] | str] | None = None,
        error_code: str | None = None,
    ) -> ObservationRecord:
        return self.append(
            ObservationRecord(
                observation_id=observation_id,
                task_id=task_id,
                iteration=iteration,
                tool_family=tool_family,
                tool_name=tool_name,
                status=status,
                query=query,
                result_refs=list(result_refs or []),
                error_code=error_code,
            )
        )

    def snapshot(self, *, task_id: str | None = None) -> list[dict[str, Any]]:
        rows = self._rows
        if task_id is not None:
            rows = [row for row in rows if row.task_id == task_id]
        return [row.model_dump(mode="json") for row in rows]

    def __len__(self) -> int:
        return len(self._rows)


__all__ = ["ObservationPool", "ObservationRecord", "ObservationStatus"]
