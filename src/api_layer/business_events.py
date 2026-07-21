"""Business-event whitelist, durable projection and V1 WebSocket sender."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Protocol

from api_layer.trace_store import EventType, TraceEvent, TraceEventStoreBase

BUSINESS_EVENT_TYPES = frozenset(
    {
        EventType.JOB_STARTED,
        EventType.STAGE_STARTED,
        EventType.STAGE_PROGRESS,
        EventType.STAGE_COMPLETED,
        EventType.LOG,
        EventType.JOB_WARNING,
        EventType.RESULT_READY,
        EventType.JOB_COMPLETED,
        EventType.JOB_FAILED,
    }
)


def business_trace_id(job_id: str) -> str:
    return f"{job_id}:business"


class BusinessEventProjector:
    """Expose only explicitly authored business events, never raw graph payloads."""

    def project(self, job_id: str, event: TraceEvent) -> dict[str, Any] | None:
        if event.trace_id != business_trace_id(job_id):
            return None
        if event.event_type not in BUSINESS_EVENT_TYPES:
            return None
        return {
            "job_id": job_id,
            "event_seq": event.event_seq,
            "event_type": event.event_type.value,
            "timestamp": event.ts.astimezone(UTC).isoformat(),
            "payload": event.payload,
        }

    def heartbeat(self, job_id: str) -> dict[str, Any]:
        return {
            "job_id": job_id,
            "event_seq": -1,
            "event_type": "heartbeat",
            "timestamp": datetime.now(tz=UTC).isoformat(),
            "payload": {},
        }


class _WebSocket(Protocol):
    async def accept(self) -> None: ...

    async def send_text(self, data: str) -> None: ...

    async def close(self, code: int = ...) -> None: ...


class BusinessWSSenderService:
    """Replay and tail the business trace; a slow/disconnected client never owns the job."""

    def __init__(
        self,
        trace_store: TraceEventStoreBase,
        authorize: Callable[[str, str], Awaitable[bool]],
        *,
        heartbeat_interval_seconds: float = 30.0,
        projector: BusinessEventProjector | None = None,
    ) -> None:
        self._store = trace_store
        self._authorize = authorize
        self._heartbeat = heartbeat_interval_seconds
        self._projector = projector or BusinessEventProjector()

    async def serve(self, websocket: _WebSocket, job_id: str, user_id: str) -> None:
        await websocket.accept()
        if not user_id or not await self._authorize(job_id, user_id):
            await websocket.close(code=4001)
            return
        subscription = await self._store.subscribe(job_id)
        seen = -1
        try:
            for event in await self._store.events_for_session(job_id):
                message = self._projector.project(job_id, event)
                if message is None or event.event_seq <= seen:
                    continue
                await websocket.send_text(json.dumps(message, ensure_ascii=False))
                seen = event.event_seq
            while True:
                try:
                    event = await asyncio.wait_for(
                        subscription.__anext__(), timeout=self._heartbeat
                    )
                except TimeoutError:
                    await websocket.send_text(
                        json.dumps(self._projector.heartbeat(job_id), ensure_ascii=False)
                    )
                    continue
                message = self._projector.project(job_id, event)
                if message is None or event.event_seq <= seen:
                    continue
                await websocket.send_text(json.dumps(message, ensure_ascii=False))
                seen = event.event_seq
        except (asyncio.CancelledError, StopAsyncIteration):
            raise
        except Exception:
            return
        finally:
            await subscription.close()
            try:
                await websocket.close()
            except Exception:
                pass


__all__ = [
    "BUSINESS_EVENT_TYPES",
    "BusinessEventProjector",
    "BusinessWSSenderService",
    "business_trace_id",
]
