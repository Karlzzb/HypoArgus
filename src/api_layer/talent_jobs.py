"""Background job runner for the V1 business API.

V9 stops after result projection at the existing HITL-2 pause.  The business
result is exposed as ``RESULT_READY`` for the Java downstream; this runner does
not auto-confirm rewrites or mark the graph ``COMPLETED``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, Protocol

from langgraph.types import Command

from agents.hitl1 import Hitl1Action, Hitl1Reply
from agents.hitl2 import Hitl2Reply
from api_layer.business_events import business_trace_id
from api_layer.errors import ApiError, ErrorCode
from api_layer.result_projector import (
    DiagnosisResultProjector,
    ResultProjectionError,
    validate_result_integrity,
)
from api_layer.session_cache import SessionCacheBase
from api_layer.talent_models import (
    BusinessStageCode,
    CreateRevisionJobResponse,
    RevisionJobResult,
    RevisionJobStatus,
    RevisionJobStatusResponse,
)
from api_layer.trace_store import EventType, TraceEvent, TraceEventStoreBase
from domain import ProgramContext, RewriteEligibilitySummary, SessionContext
from runtime.orchestrator import Orchestrator

MAX_PDF_BYTES = 50 * 1024 * 1024
_HYPOARGUS_RESULT_MAX_BYTES = int(os.environ.get("HYPOARGUS_RESULT_MAX_BYTES", "2097152"))
_logger = logging.getLogger(__name__)


def looks_like_binary_document_text(value: str) -> bool:
    """Reject ZIP/DOCX bytes or NUL-heavy binary data misrouted through ``text``."""

    normalized = (value or "").lstrip("\ufeff \t\r\n")
    return normalized.startswith(("PK\x03\x04", "PK\x05\x06", "PK\x07\x08")) or (
        "\x00" in normalized[:1024]
    )

STAGES: dict[BusinessStageCode, tuple[str, int, int, int]] = {
    BusinessStageCode.DOCUMENT_PARSE: ("解析原文", 1, 0, 20),
    BusinessStageCode.STRUCTURE_ANALYSIS: ("拆分章节结构", 2, 20, 35),
    BusinessStageCode.COMPLIANCE_CHECK: ("合规性检测", 3, 35, 90),
    BusinessStageCode.FULL_DIAGNOSIS: ("全文诊断", 4, 90, 100),
}


def _result_timing_metrics(
    state: dict[str, Any],
    *,
    pdf_parse_ms: int,
    result_projection_ms: int,
    total_ms: int,
) -> dict[str, int]:
    node = dict(state.get("timings_ms") or {})
    retrieval = dict(state.get("retrieval_diagnostics") or {})
    sources = dict(retrieval.get("source_timings_ms") or {})
    stages = dict(retrieval.get("stage_timings_ms") or {})
    return {
        "pdf_parse_ms": pdf_parse_ms,
        "structure_analysis_ms": int(node.get("structure_analysis_ms", 0)),
        "hypothesis_generation_ms": int(node.get("hypothesis_generation_ms", 0)),
        "web_retrieval_ms": int(sources.get("web", 0)),
        "kb_retrieval_ms": int(sources.get("knowledge_base", 0)),
        "structured_retrieval_ms": int(sources.get("structured", 0)),
        "evidence_judge_ms": int(sources.get("evidence_judge", 0)),
        "citation_projection_ms": int(stages.get("citation_projection", 0)),
        "recovery_ms": int(node.get("recovery_ms", 0)),
        "evidence_backed_rewrite_ms": int(node.get("evidence_backed_rewrite_ms", 0)),
        "safe_editorial_rewrite_ms": int(node.get("safe_editorial_rewrite_ms", 0)),
        "result_projection_ms": result_projection_ms,
        "total_ms": total_ms,
    }


StageCallback = Callable[[str], Awaitable[None]]
ResultJobRunner = Callable[[str], Awaitable[RevisionJobResult]]


class BusinessPipelineEngine(Protocol):
    async def run_until_complete(
        self,
        job_id: str,
        markdown: str,
        session_context: SessionContext,
        on_node_started: StageCallback,
    ) -> dict[str, Any]: ...

    async def get_state(self, job_id: str) -> dict[str, Any]: ...


class LangGraphBusinessEngine:
    """Drive the existing checkpointed graph to the HITL-2 result pause."""

    def __init__(self, orchestrator: Orchestrator) -> None:
        self._orchestrator = orchestrator

    def _config(self, job_id: str) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": job_id},
            "recursion_limit": self._orchestrator._recursion_limit,
        }

    async def _drive(
        self,
        value: dict[str, Any] | Command[Any],
        config: dict[str, Any],
        callback: StageCallback,
    ) -> None:
        async for event in self._orchestrator.graph.astream_events(
            value, config=config, version="v2"
        ):
            if event.get("event") != "on_chain_start":
                continue
            name = str(event.get("name") or "")
            if name:
                await callback(name)

    async def run_until_complete(
        self,
        job_id: str,
        markdown: str,
        session_context: SessionContext,
        on_node_started: StageCallback,
    ) -> dict[str, Any]:
        """Drive the graph through rewrite_loop and stop at the HITL-2 pause."""

        config = self._config(job_id)
        await self._drive(
            {
                "original_doc": markdown.encode("utf-8"),
                "session_context": session_context,
                "program_context": session_context.program_context,
            },
            config,
            on_node_started,
        )
        state = await self._orchestrator.graph.aget_state(config)
        if not state.next or state.next[0] != "hitl1":
            raise RuntimeError(f"expected HITL-1 pause, got {state.next!r}")
        await self._drive(
            Command(resume=Hitl1Reply(action=Hitl1Action.ACCEPT)),
            config,
            on_node_started,
        )
        state = await self._orchestrator.graph.aget_state(config)
        if not state.next or state.next[0] != "hitl2":
            raise RuntimeError(f"expected HITL-2 pause, got {state.next!r}")
        # result_project 由调用方在该暂停点执行；V1 不自动 resume HITL-2。
        return dict(state.values)

    async def resume_hitl2(
        self,
        job_id: str,
        reply: Hitl2Reply,
    ) -> dict[str, Any]:
        """Resume from HITL-2 pause to terminal state; returns final state dict."""

        config = self._config(job_id)
        await self._orchestrator.graph.ainvoke(Command(resume=reply), config=config)
        state = await self._orchestrator.graph.aget_state(config)
        if state.next:
            raise RuntimeError(f"hitl2 resume did not reach terminal state: {state.next!r}")
        return dict(state.values)

    async def get_state(self, job_id: str) -> dict[str, Any]:
        state = await self._orchestrator.graph.aget_state(self._config(job_id))
        return dict(state.values)


@dataclass
class RevisionJobRecord:
    job_id: str
    user_id: str
    filename: str
    program_context: ProgramContext
    file_bytes: bytes = b""  # pdf/docx 原始 bytes（file 路径）；text 路径为空
    file_kind: str = ""  # "pdf" / "docx"；text 路径为空
    markdown: str = ""  # text 路径直传的 markdown（不转换）；file 路径为空
    status: RevisionJobStatus = RevisionJobStatus.CREATED
    current_stage: BusinessStageCode | None = None
    progress: int = 0
    warning_count: int = 0
    error_count: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=UTC))
    completed_at: datetime | None = None
    result: RevisionJobResult | None = None
    event_seq: int = -1
    task: asyncio.Task[None] | None = None


class TalentProgramJobService:
    """Own the business lifecycle; Redis is deliberately absent from this store."""

    def __init__(
        self,
        engine: BusinessPipelineEngine,
        trace_store: TraceEventStoreBase,
        *,
        file_parser: Callable[..., Any] | None = None,
        pdf_parser: Callable[..., Any] | None = None,
        projector: DiagnosisResultProjector | None = None,
        session_cache: SessionCacheBase | None = None,
    ) -> None:
        self._engine = engine
        self._trace_store = trace_store
        if file_parser is not None and pdf_parser is not None:
            raise ValueError("file_parser 与兼容参数 pdf_parser 不能同时传入")
        self._file_parser = file_parser or pdf_parser
        if self._file_parser is None:
            raise ValueError("必须配置 file_parser")
        self._projector = projector or DiagnosisResultProjector()
        self._session_cache = session_cache
        self._jobs: dict[str, RevisionJobRecord] = {}

    async def create_job(
        self,
        *,
        user_id: str,
        filename: str,
        program_context: ProgramContext,
        file_bytes: bytes = b"",
        file_kind: str = "",
        markdown: str = "",
    ) -> CreateRevisionJobResponse:
        if not user_id.strip():
            raise ApiError(ErrorCode.FORBIDDEN, "缺少 X-User-Id")
        # 路由层负责用户输入校验；服务层仍保持严格二选一，防止其他调用方绕过契约。
        if bool(file_bytes) == bool(markdown.strip()):
            raise ApiError(ErrorCode.PARAM_ERROR, "file 与 text 必须且只能传一个")
        if markdown and looks_like_binary_document_text(markdown):
            raise ApiError(
                ErrorCode.UNSUPPORTED_FILE_TYPE,
                "text 只能传 Markdown/纯文本，检测到 ZIP/DOCX 二进制内容",
            )
        if file_bytes:
            if file_kind not in ("pdf", "docx"):
                raise ApiError(ErrorCode.UNSUPPORTED_FILE_TYPE, "file_kind 必须为 pdf 或 docx")
            if len(file_bytes) > MAX_PDF_BYTES:
                raise ApiError(ErrorCode.FILE_TOO_LARGE, "文件超过 50MB")
        job_id = f"job_{uuid.uuid4().hex}"
        record = RevisionJobRecord(
            job_id=job_id,
            user_id=user_id,
            filename=filename,
            file_bytes=file_bytes,
            file_kind=file_kind,
            markdown=markdown,
            program_context=program_context,
        )
        self._jobs[job_id] = record
        if self._session_cache is not None:
            await self._session_cache.set_session_owner(job_id, user_id)
            await self._session_cache.touch_session_owner(job_id)
        try:
            record.task = asyncio.create_task(self._run(record), name=f"talent-program-{job_id}")
        except Exception:
            self._jobs.pop(job_id, None)
            raise ApiError(ErrorCode.INTERNAL_ERROR, "后台任务启动失败") from None
        return CreateRevisionJobResponse(job_id=job_id, status=record.status)

    async def create_result_job(
        self,
        *,
        user_id: str,
        program_context: ProgramContext,
        runner: ResultJobRunner,
        filename: str = "",
    ) -> CreateRevisionJobResponse:
        """Create a background job whose runner returns an API-ready result.

        This is used by the single-paragraph flow.  It deliberately shares the
        same job registry, ownership, status/result endpoints and business
        event stream as full-document revision jobs.
        """

        if not user_id.strip():
            raise ApiError(ErrorCode.FORBIDDEN, "缺少 X-User-Id")
        job_id = f"job_{uuid.uuid4().hex}"
        record = RevisionJobRecord(
            job_id=job_id,
            user_id=user_id,
            filename=filename,
            program_context=program_context,
        )
        self._jobs[job_id] = record
        if self._session_cache is not None:
            await self._session_cache.set_session_owner(job_id, user_id)
            await self._session_cache.touch_session_owner(job_id)
        try:
            record.task = asyncio.create_task(
                self._run_result_job(record, runner),
                name=f"talent-program-{job_id}",
            )
        except Exception:
            self._jobs.pop(job_id, None)
            raise ApiError(ErrorCode.INTERNAL_ERROR, "后台任务启动失败") from None
        return CreateRevisionJobResponse(job_id=job_id, status=record.status)

    async def authorize(self, job_id: str, user_id: str) -> bool:
        if not user_id:
            return False
        record = self._jobs.get(job_id)
        if record is not None:
            return record.user_id == user_id
        if self._session_cache is None:
            return False
        owner = await self._session_cache.get_session_owner(job_id)
        return bool(owner == user_id)

    async def _owned(self, job_id: str, user_id: str) -> RevisionJobRecord:
        record = self._jobs.get(job_id)
        if record is None:
            record = await self._recover(job_id, user_id)
        if not user_id or record.user_id != user_id:
            raise ApiError(ErrorCode.FORBIDDEN, "无权访问该任务")
        if self._session_cache is not None:
            await self._session_cache.touch_session_owner(job_id)
        return record

    async def _recover(self, job_id: str, user_id: str) -> RevisionJobRecord:
        """Rehydrate a completed job from PostgreSQL-backed seams after restart."""

        if self._session_cache is None:
            raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务不存在")
        owner = await self._session_cache.get_session_owner(job_id)
        if owner is None:
            raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务不存在")
        if not user_id or owner != user_id:
            raise ApiError(ErrorCode.FORBIDDEN, "无权访问该任务")
        events = [
            event
            for event in await self._trace_store.events_for_session(job_id)
            if event.trace_id == business_trace_id(job_id)
        ]
        if not events:
            raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务事件不存在")
        snapshot_event = next(
            (
                event
                for event in reversed(events)
                if event.event_type is EventType.RESULT_SNAPSHOT
            ),
            None,
        )
        snapshot_result: RevisionJobResult | None = None
        state: dict[str, Any] = {}
        if snapshot_event is not None:
            try:
                snapshot_result = RevisionJobResult.model_validate(
                    snapshot_event.payload["result"]
                )
            except (KeyError, TypeError, ValueError):
                raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务结果快照损坏") from None
            program_context = snapshot_result.scheme
        else:
            get_state = getattr(self._engine, "get_state", None)
            if get_state is None:
                raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务状态无法恢复")
            state = await get_state(job_id)
            session_context = state.get("session_context")
            program_context = getattr(session_context, "program_context", None)
            if program_context is None:
                raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务状态不存在")
        event_types = {event.event_type for event in events}
        status = (
            RevisionJobStatus.RESULT_READY
            if EventType.RESULT_READY in event_types
            else RevisionJobStatus.COMPLETED
            if EventType.JOB_COMPLETED in event_types
            else RevisionJobStatus.FAILED
            if EventType.JOB_FAILED in event_types
            else RevisionJobStatus.RUNNING
        )
        last_stage = next(
            (
                event.payload.get("stage", {}).get("code")
                for event in reversed(events)
                if event.event_type
                in {EventType.STAGE_STARTED, EventType.STAGE_PROGRESS, EventType.STAGE_COMPLETED}
                and isinstance(event.payload.get("stage"), dict)
            ),
            None,
        )
        progress = max(int(event.payload.get("progress", 0)) for event in events)
        record = RevisionJobRecord(
            job_id=job_id,
            user_id=owner,
            filename="",
            file_bytes=b"",
            file_kind="",
            markdown="",
            program_context=program_context,
            status=status,
            current_stage=BusinessStageCode(last_stage) if last_stage else None,
            progress=progress,
            warning_count=sum(event.event_type is EventType.JOB_WARNING for event in events),
            error_count=sum(event.event_type is EventType.JOB_FAILED for event in events),
            created_at=events[0].ts,
            completed_at=(events[-1].ts if status is RevisionJobStatus.COMPLETED else None),
            event_seq=max(event.event_seq for event in events),
        )
        if status in {RevisionJobStatus.RESULT_READY, RevisionJobStatus.COMPLETED}:
            result_ready_event = next(
                (event for event in events if event.event_type is EventType.RESULT_READY),
                None,
            )
            try:
                if snapshot_result is not None:
                    record.result = snapshot_result.model_copy(
                        update={"job_id": job_id, "status": status},
                        deep=True,
                    )
                else:
                    record.result = self._projector.project(
                        job_id=job_id,
                        program_context=program_context,
                        state=state,
                        diagnosed_at=(result_ready_event.ts if result_ready_event else None),
                    )
                    validate_result_integrity(record.result, state)
            except ResultProjectionError:
                # 历史/损坏 checkpoint 不得让 GET status 泄漏为裸 500。
                # 保留任务记录并降级为 FAILED，GET /result 随后稳定返回 409。
                _logger.exception(
                    "recovered talent job has invalid result job_id=%s",
                    job_id,
                )
                record.status = RevisionJobStatus.FAILED
                record.result = None
                record.error_count += 1
        self._jobs[job_id] = record
        return record

    async def _run_result_job(
        self,
        record: RevisionJobRecord,
        runner: ResultJobRunner,
    ) -> None:
        """Run a non-LangGraph producer under the shared revision-job contract."""

        started = perf_counter()
        record.status = RevisionJobStatus.RUNNING
        try:
            await self._emit(record, EventType.JOB_STARTED, {"progress": 0})
            await self._transition(record, BusinessStageCode.COMPLIANCE_CHECK)
            await self._progress(
                record,
                45,
                code="PARAGRAPH_REVISION_STARTED",
                message="正在执行单段落检索、证据裁决与重写。",
            )
            result = await runner(record.job_id)
            result = result.model_copy(
                update={
                    "job_id": record.job_id,
                    "status": RevisionJobStatus.RESULT_READY,
                    "scheme": record.program_context,
                },
                deep=True,
            )
            if result.summary.paragraph_count != len(result.paragraphs):
                raise ResultProjectionError("单段落结果 paragraph_count 与 paragraphs 不一致")
            if result.summary.diagnosis_count != len(result.diagnoses):
                raise ResultProjectionError("单段落结果 diagnosis_count 与 diagnoses 不一致")
            if result.summary.revision_count != len(result.revisions):
                raise ResultProjectionError("单段落结果 revision_count 与 revisions 不一致")
            timings_ms = dict(result.timings_ms)
            timings_ms.setdefault("total_ms", int((perf_counter() - started) * 1000))
            result.timings_ms = timings_ms
            payload_bytes = result.model_dump_json().encode("utf-8")
            if len(payload_bytes) > _HYPOARGUS_RESULT_MAX_BYTES:
                raise ResultProjectionError(
                    f"Result 响应体过大：{len(payload_bytes)} bytes"
                )
            record.result = result

            # Persist the complete already-projected result for restart recovery.
            # BusinessWSSenderService does not expose this internal event.
            await self._emit(
                record,
                EventType.RESULT_SNAPSHOT,
                {"result": result.model_dump(mode="json")},
            )
            await self._transition(record, BusinessStageCode.FULL_DIAGNOSIS)
            await self._progress(
                record,
                95,
                code="PARAGRAPH_RESULT_PROJECTED",
                message="单段落修订结果已生成。",
            )
            _, _, _, end = STAGES[BusinessStageCode.FULL_DIAGNOSIS]
            record.progress = end
            await self._emit(
                record,
                EventType.STAGE_COMPLETED,
                {
                    "stage": self._stage_payload(
                        BusinessStageCode.FULL_DIAGNOSIS, "COMPLETED"
                    ),
                    "progress": 100,
                },
            )
            record.status = RevisionJobStatus.RESULT_READY
            await self._emit(
                record,
                EventType.RESULT_READY,
                {
                    "progress": 100,
                    "diagnosis_count": result.summary.diagnosis_count,
                    "revision_count": result.summary.revision_count,
                    "paragraph_count": len(result.paragraphs),
                    "affected_paragraph_count": result.summary.affected_paragraph_count,
                },
            )
        except asyncio.CancelledError:
            record.status = RevisionJobStatus.FAILED
            record.error_count += 1
            await self._emit(
                record,
                EventType.JOB_FAILED,
                {"error": "JOB_CANCELLED", "message": "任务已取消"},
            )
            raise
        except Exception as exc:
            record.status = RevisionJobStatus.FAILED
            record.error_count += 1
            code = exc.code.value if isinstance(exc, ApiError) else ErrorCode.JOB_FAILED.value
            _logger.exception(
                "paragraph revision job failed job_id=%s error_code=%s",
                record.job_id,
                code,
            )
            await self._emit(
                record,
                EventType.JOB_FAILED,
                {"error": code, "message": "任务执行失败"},
            )

    async def status(self, job_id: str, user_id: str) -> RevisionJobStatusResponse:
        record = await self._owned(job_id, user_id)
        return RevisionJobStatusResponse(
            job_id=record.job_id,
            status=record.status,
            current_stage=record.current_stage,
            progress=record.progress,
            warning_count=record.warning_count,
            error_count=record.error_count,
            created_at=record.created_at,
            completed_at=record.completed_at,
        )

    async def result(self, job_id: str, user_id: str) -> RevisionJobResult:
        record = await self._owned(job_id, user_id)
        if record.status not in {
            RevisionJobStatus.RESULT_READY,
            RevisionJobStatus.COMPLETED,
        } or record.result is None:
            raise ApiError(ErrorCode.RESULT_NOT_READY, "诊断结果尚未准备完成")
        return record.result.model_copy(update={"status": record.status}, deep=True)

    async def _emit(
        self, record: RevisionJobRecord, event_type: EventType, payload: dict[str, Any]
    ) -> None:
        record.event_seq += 1
        await self._trace_store.append(
            TraceEvent(
                session_id=record.job_id,
                trace_id=business_trace_id(record.job_id),
                event_seq=record.event_seq,
                event_type=event_type,
                payload=payload,
                ts=datetime.now(tz=UTC),
            )
        )

    async def _transition(self, record: RevisionJobRecord, stage: BusinessStageCode) -> None:
        if record.current_stage is stage:
            return
        if record.current_stage is not None:
            _, _, _, end = STAGES[record.current_stage]
            record.progress = end
            await self._emit(
                record,
                EventType.STAGE_COMPLETED,
                {
                    "stage": self._stage_payload(record.current_stage, "COMPLETED"),
                    "progress": end,
                },
            )
        record.current_stage = stage
        _, _, start, _ = STAGES[stage]
        record.progress = start
        await self._emit(
            record,
            EventType.STAGE_STARTED,
            {
                "stage": self._stage_payload(stage, "RUNNING"),
                "progress": start,
            },
        )

    async def _progress(
        self,
        record: RevisionJobRecord,
        progress: int,
        *,
        code: str,
        message: str,
    ) -> None:
        """Persist a coarse business milestone without leaking graph internals."""

        record.progress = max(record.progress, min(progress, 100))
        await self._emit(
            record,
            EventType.STAGE_PROGRESS,
            {
                "stage": (
                    self._stage_payload(record.current_stage, "RUNNING")
                    if record.current_stage is not None
                    else None
                ),
                "progress": record.progress,
                "code": code,
                "message": message,
            },
        )

    @staticmethod
    def _stage_payload(stage: BusinessStageCode, status: str) -> dict[str, Any]:
        name, index, _, _ = STAGES[stage]
        return {
            "code": stage.value,
            "name": name,
            "index": index,
            "total": 4,
            "status": status,
        }

    async def _on_node_started(self, record: RevisionJobRecord, node_name: str) -> None:
        if node_name in {"hypothesis_propose", "retrieval", "decision_apply"}:
            await self._transition(record, BusinessStageCode.COMPLIANCE_CHECK)
            node_progress = {
                "hypothesis_propose": 45,
                "retrieval": 60,
                "decision_apply": 82,
            }[node_name]
            await self._progress(
                record,
                node_progress,
                code="COMPLIANCE_PROGRESS",
                message="正在完成取证与证据裁决。",
            )
        elif node_name == "rewrite_loop":
            await self._transition(record, BusinessStageCode.FULL_DIAGNOSIS)
            await self._progress(
                record,
                95,
                code="REWRITE_ELIGIBILITY_STARTED",
                message="正在计算可修订项。",
            )

    async def _emit_rewrite_outcome(
        self, record: RevisionJobRecord, state: dict[str, Any]
    ) -> None:
        summary_obj = state.get("rewrite_eligibility_summary")
        summary = (
            summary_obj.model_dump(mode="json")
            if isinstance(summary_obj, RewriteEligibilitySummary)
            else dict(summary_obj or {})
        )
        diagnostics = dict(state.get("rewrite_diagnostics") or {})
        retrieval = dict(state.get("retrieval_diagnostics") or {})
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                "level": "INFO",
                "code": "CITATION_GATE_COMPLETED",
                "message": (
                    f"已映射{int(retrieval.get('mapped_source_count', 0))}条来源，"
                    f"其中{int(retrieval.get('admitted_citation_count', 0))}条进入支持证据。"
                ),
                "metrics": {
                    key: retrieval.get(key, 0)
                    for key in (
                        "retrieval_candidate_count",
                        "raw_citation_record_count",
                        "citation_with_task_ids_count",
                        "task_to_item_mapping_count",
                        "unmatched_citation_task_id_count",
                        "decision_supporting_citation_id_count",
                        "missing_supporting_source_id_count",
                        "mapped_source_count",
                        "admitted_citation_count",
                        "citation_accepted_count",
                        "citation_degraded_count",
                        "citation_rejection_reason_counts",
                    )
                },
            },
        )
        if bool(state.get("rewrite_recovery_attempted", False)):
            recovery_ids = list(state.get("rewrite_recovery_hypothesis_ids") or [])
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "level": "INFO",
                    "code": "EVIDENCE_RECOVERY_STARTED",
                    "message": f"已对{len(recovery_ids)}条高优先级假设执行一次定向补证。",
                    "metrics": {"hypothesis_ids": recovery_ids},
                },
            )
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "level": "INFO",
                    "code": "EVIDENCE_RECOVERY_COMPLETED",
                    "message": (
                        "定向补证完成："
                        f"{int(state.get('rewrite_recovery_supported_count', 0))}条获得支持。"
                    ),
                    "metrics": {
                        "decision_count": int(
                            state.get("rewrite_recovery_decision_count", 0)
                        ),
                        "supported_count": int(
                            state.get("rewrite_recovery_supported_count", 0)
                        ),
                    },
                },
            )
        eligible_hypotheses = int(summary.get("eligible_hypotheses", 0))
        eligible_paragraphs = int(summary.get("eligible_paragraphs", 0))
        generated_hypotheses = int(diagnostics.get("generated_hypothesis_count", 0))
        searched_hypotheses = int(diagnostics.get("searched_hypothesis_count", 0))
        internally_verified = int(diagnostics.get("internally_verified_hypothesis_count", 0))
        judged_hypotheses = int(diagnostics.get("judged_hypothesis_count", 0))
        decision_actionable = int(diagnostics.get("decision_actionable_hypothesis_count", 0))
        applied_hypotheses = int(diagnostics.get("applied_hypothesis_count", 0))
        hypothesis_action_rate = float(diagnostics.get("hypothesis_action_rate", 0.0))
        external_action_rate = float(diagnostics.get("external_hypothesis_action_rate", 0.0))
        generated = int(diagnostics.get("generated_rewrite_count", 0))
        substantive = int(diagnostics.get("substantive_rewrite_count", generated))
        planned = int(diagnostics.get("planned_paragraph_count", eligible_paragraphs))
        evidence_backed = int(diagnostics.get("evidence_backed_rewrite_count", 0))
        safe_generated = int(diagnostics.get("safe_editorial_rewrite_count", 0))
        safe_calls = int(diagnostics.get("safe_rewrite_llm_call_count", 0))
        safe_candidates = int(diagnostics.get("safe_candidate_paragraph_count", 0))
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                "level": "INFO",
                "code": "HYPOTHESIS_FUNNEL_COMPLETED",
                "message": (
                    f"假说漏斗：生成{generated_hypotheses}条，外部检索{searched_hypotheses}条，"
                    f"文内验证{internally_verified}条，完成裁决{judged_hypotheses}条，"
                    f"形成裁决动作{decision_actionable}条，最终影响正文{applied_hypotheses}条。"
                ),
                "metrics": {
                    "generated_hypothesis_count": generated_hypotheses,
                    "generated_external_hypothesis_count": int(diagnostics.get("generated_external_hypothesis_count", 0)),
                    "generated_internal_hypothesis_count": int(diagnostics.get("generated_internal_hypothesis_count", 0)),
                    "searched_hypothesis_count": searched_hypotheses,
                    "internally_verified_hypothesis_count": internally_verified,
                    "judged_hypothesis_count": judged_hypotheses,
                    "decision_actionable_hypothesis_count": decision_actionable,
                    "applied_hypothesis_count": applied_hypotheses,
                    "hypothesis_action_rate": hypothesis_action_rate,
                    "external_hypothesis_action_rate": external_action_rate,
                    "internal_hypothesis_action_rate": float(diagnostics.get("internal_hypothesis_action_rate", 0.0)),
                    "substantive_without_hypothesis_count": int(diagnostics.get("substantive_without_hypothesis_count", 0)),
                },
            },
        )
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                "level": "INFO",
                "code": "REWRITE_ELIGIBILITY_COMPLETED",
                "message": (
                    f"已规划{planned}个正文段落，其中{eligible_paragraphs}个进入生成。"
                ),
                "metrics": {
                    "eligible_hypothesis_count": eligible_hypotheses,
                    "eligible_paragraph_count": eligible_paragraphs,
                    "planned_paragraph_count": planned,
                    "blocked_reason_counts": summary.get("blocked_reason_counts", {}),
                },
            },
        )
        if eligible_paragraphs == 0:
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "level": "INFO",
                    "code": "NO_REWRITE_ELIGIBLE_HYPOTHESIS",
                    "message": "本次没有通过全部证据准入条件的可修订假设。",
                },
            )
        if eligible_paragraphs > 0:
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "level": "INFO",
                    "code": "REWRITE_LLM_STARTED",
                    "message": "正在按Hypothesis裁决动作生成段落修订建议。",
                    "metrics": {
                        "eligible_hypothesis_count": eligible_hypotheses,
                        "eligible_paragraph_count": eligible_paragraphs,
                    },
                },
            )
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                "level": "INFO",
                "code": "REWRITE_LLM_COMPLETED",
                "message": (
                    f"已返回{generated}段文本，其中{substantive}段通过质量校验。"
                ),
                "metrics": diagnostics,
            },
        )
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                "level": "INFO",
                "code": "EVIDENCE_BACKED_REWRITE_COMPLETED",
                "message": f"已生成{evidence_backed}条证据支持型修订建议。",
                "metrics": {
                    "evidence_backed_rewrite_count": evidence_backed,
                    "rewrite_llm_call_count": int(
                        diagnostics.get("rewrite_llm_call_count", 0)
                    ),
                },
            },
        )
        if safe_candidates or safe_calls:
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "level": "INFO",
                    "code": "SAFE_EDITORIAL_REWRITE_STARTED",
                    "message": f"正在执行{safe_candidates}个已通过文内裁决的结构型Hypothesis。",
                    "metrics": {
                        "safe_candidate_paragraph_count": safe_candidates,
                    },
                },
            )
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "level": "INFO",
                    "code": "SAFE_EDITORIAL_REWRITE_COMPLETED",
                    "message": f"文内结构Hypothesis执行完成，已生成{safe_generated}条实质修订。",
                    "metrics": {
                        "safe_candidate_paragraph_count": safe_candidates,
                        "safe_rewrite_llm_call_count": safe_calls,
                        "safe_generated_rewrite_count": safe_generated,
                    },
                },
            )
        empty_ids = list(diagnostics.get("empty_generation_paragraph_ids") or [])
        errors = list(diagnostics.get("errors") or [])
        if generated == 0 or empty_ids or errors:
            record.warning_count += 1
            code = (
                "SAFE_REWRITE_EMPTY_OUTPUT"
                if safe_calls and safe_generated == 0
                else "REWRITE_LLM_EMPTY_OUTPUT"
                if empty_ids or generated == 0
                else "REWRITE_LLM_PARTIAL_FAILED"
            )
            await self._emit(
                record,
                EventType.JOB_WARNING,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "code": code,
                    "message": (
                        "存在可操作诊断，但保守修订建议未能生成。"
                        if safe_calls and safe_generated == 0
                        else "已形成可修订依据，但自动重写未完整生成。"
                    ),
                    "metrics": diagnostics,
                },
            )

    async def _run(self, record: RevisionJobRecord) -> None:
        total_started = perf_counter()
        record.status = RevisionJobStatus.RUNNING
        try:
            await self._emit(record, EventType.JOB_STARTED, {"progress": 0})
            await self._transition(record, BusinessStageCode.DOCUMENT_PARSE)
            pdf_parse_started = perf_counter()
            if record.file_bytes:
                # file 路径：pdf/docx 经转换服务 → markdown
                file_bytes = record.file_bytes
                file_kind = record.file_kind or "pdf"
                record.file_bytes = b""
                try:
                    parse_result = await asyncio.to_thread(
                        self._file_parser,
                        file_bytes,
                        filename=record.filename,
                    )
                    # ``ParseResult`` 是当前正式契约；str 分支仅兼容升级前的注入式 parser。
                    markdown = (
                        parse_result
                        if isinstance(parse_result, str)
                        else parse_result.markdown
                    )
                    mineru_task_id = (
                        None
                        if isinstance(parse_result, str)
                        else parse_result.task_id
                    )
                    record.program_context = record.program_context.model_copy(
                        update={"task_id": mineru_task_id}
                    )
                except Exception as exc:
                    raise ApiError(ErrorCode.PDF_PARSE_FAILED, f"{file_kind} 文件解析失败") from exc
                if not markdown.strip():
                    raise ApiError(ErrorCode.PDF_PARSE_FAILED, f"{file_kind} 解析结果为空")
                if looks_like_binary_document_text(markdown):
                    raise ApiError(ErrorCode.PDF_PARSE_FAILED, f"{file_kind} 解析结果疑似 ZIP 二进制")
                pdf_parse_ms = int((perf_counter() - pdf_parse_started) * 1000)
                await self._progress(
                    record,
                    15,
                    code="FILE_PARSED",
                    message=f"{file_kind} 文件解析完成。",
                )
                await self._emit(
                    record,
                    EventType.LOG,
                    {
                        "stage_code": BusinessStageCode.DOCUMENT_PARSE.value,
                        "level": "INFO",
                        "code": "FILE_PARSE_COMPLETED",
                        "message": f"{file_kind} 已转换为 Markdown。",
                    },
                )
            else:
                # text 路径：markdown 直传，不走转换服务
                markdown = record.markdown
                record.markdown = ""
                if not markdown.strip():
                    raise ApiError(ErrorCode.FILE_EMPTY, "markdown 文本为空")
                if looks_like_binary_document_text(markdown):
                    raise ApiError(
                        ErrorCode.UNSUPPORTED_FILE_TYPE,
                        "text 只能传 Markdown/纯文本，检测到 ZIP/DOCX 二进制内容",
                    )
                pdf_parse_ms = 0
                await self._progress(
                    record,
                    15,
                    code="MARKDOWN_LOADED",
                    message="Markdown 文本已加载。",
                )
                await self._emit(
                    record,
                    EventType.LOG,
                    {
                        "stage_code": BusinessStageCode.DOCUMENT_PARSE.value,
                        "level": "INFO",
                        "code": "MARKDOWN_LOADED",
                        "message": "Markdown 文本直接加载（未走转换服务）。",
                    },
                )
            await self._transition(record, BusinessStageCode.STRUCTURE_ANALYSIS)
            session_context = SessionContext(
                session_id=record.job_id,
                user_id=record.user_id,
                current_time=datetime.now(tz=UTC),
                user_prompt=(
                    f"培养方案：{record.program_context.scheme_name}；"
                    f"专业：{record.program_context.major_name}；"
                    f"入学年份：{record.program_context.enrollment_year}；"
                    f"就业区域：{record.program_context.employment_region}"
                ),
                program_context=record.program_context,
            )
            # 1) 驱动图到 hitl2 pause（rewrite_loop 已跑完，proposed_rewrites 在 state）
            state = await self._engine.run_until_complete(
                record.job_id,
                markdown,
                session_context,
                lambda node: self._on_node_started(record, node),
            )
            if record.current_stage is BusinessStageCode.STRUCTURE_ANALYSIS:
                await self._transition(record, BusinessStageCode.COMPLIANCE_CHECK)
            if record.current_stage is BusinessStageCode.COMPLIANCE_CHECK:
                await self._transition(record, BusinessStageCode.FULL_DIAGNOSIS)
            await self._emit_rewrite_outcome(record, state)
            # 2) result_project 必须先完成（在 hitl2 pause 时投影，结果写 record.result）
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "level": "INFO",
                    "code": "RESULT_PROJECTION_STARTED",
                    "message": "正在生成三列诊断结果。",
                },
            )
            try:
                result_projection_started = perf_counter()
                result = self._projector.project(
                    job_id=record.job_id,
                    program_context=record.program_context,
                    state=state,
                )
                validate_result_integrity(result, state)
                result_projection_ms = int(
                    (perf_counter() - result_projection_started) * 1000
                )
            except Exception as exc:
                await self._emit(
                    record,
                    EventType.LOG,
                    {
                        "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                        "level": "ERROR",
                        "code": "RESULT_PROJECTION_FAILED",
                        "message": f"诊断结果投影失败：{type(exc).__name__}",
                    },
                )
                raise
            timings_ms = _result_timing_metrics(
                state,
                pdf_parse_ms=pdf_parse_ms,
                result_projection_ms=result_projection_ms,
                total_ms=int((perf_counter() - total_started) * 1000),
            )
            result.timings_ms = timings_ms
            # 3) Result 响应体大小闸门
            payload_bytes = result.model_dump_json().encode("utf-8")
            if len(payload_bytes) > _HYPOARGUS_RESULT_MAX_BYTES:
                await self._emit(
                    record,
                    EventType.LOG,
                    {
                        "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                        "level": "ERROR",
                        "code": "RESULT_PROJECTION_FAILED",
                        "message": (
                            f"Result 响应体过大：{len(payload_bytes)} bytes "
                            f"(> {_HYPOARGUS_RESULT_MAX_BYTES})"
                        ),
                    },
                )
                raise ResultProjectionError(
                    f"Result 响应体过大：{len(payload_bytes)} bytes"
                )
            record.result = result
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "level": "INFO",
                    "code": "RESULT_PROJECTION_COMPLETED",
                    "message": (
                        f"结果已生成：{len(result.outline)}个章节、"
                        f"{len(result.paragraphs)}个全文段落、"
                        f"{len(result.diagnoses)}条诊断、"
                        f"{len(result.revisions)}条修订建议。"
                    ),
                    "metrics": {
                        "outline_count": len(result.outline),
                        "paragraph_count": len(result.paragraphs),
                        "affected_paragraph_count": result.summary.affected_paragraph_count,
                        "diagnosis_count": len(result.diagnoses),
                        "revision_count": len(result.revisions),
                        "response_bytes": len(payload_bytes),
                        **timings_ms,
                    },
                },
            )
            # 4) V9 在 HITL-2 pause 停止：结果交给 Java 下游继续处理。
            _, _, _, end = STAGES[BusinessStageCode.FULL_DIAGNOSIS]
            record.progress = end
            await self._emit(
                record,
                EventType.STAGE_COMPLETED,
                {
                    "stage": self._stage_payload(BusinessStageCode.FULL_DIAGNOSIS, "COMPLETED"),
                    "progress": 100,
                },
            )
            record.status = RevisionJobStatus.RESULT_READY
            await self._emit(
                record,
                EventType.RESULT_READY,
                {
                    "progress": 100,
                    "diagnosis_count": result.summary.diagnosis_count,
                    "revision_count": result.summary.revision_count,
                    "paragraph_count": len(result.paragraphs),
                    "affected_paragraph_count": result.summary.affected_paragraph_count,
                },
            )
        except asyncio.CancelledError:
            record.status = RevisionJobStatus.FAILED
            record.error_count += 1
            await self._emit(
                record,
                EventType.JOB_FAILED,
                {"error": "JOB_CANCELLED", "message": "任务已取消"},
            )
            raise
        except Exception as exc:
            record.status = RevisionJobStatus.FAILED
            record.error_count += 1
            code = exc.code.value if isinstance(exc, ApiError) else ErrorCode.JOB_FAILED.value
            _logger.exception(
                "talent revision job failed job_id=%s error_code=%s",
                record.job_id,
                code,
            )
            await self._emit(
                record,
                EventType.JOB_FAILED,
                {"error": code, "message": "任务执行失败"},
            )

    async def aclose(self) -> None:
        tasks = [record.task for record in self._jobs.values() if record.task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


__all__ = [
    "BusinessPipelineEngine",
    "LangGraphBusinessEngine",
    "MAX_PDF_BYTES",
    "TalentProgramJobService",
]
