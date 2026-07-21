"""Background job runner for the V1 business API.

V8 Result 轻量化：V1 业务 Job Runner 自动穿透 HITL-2（Java/前端不感知），流程为
``rewrite_loop → result_project → hitl2 → 自动 ConfirmRewriteOp → End``。图到达 End
后才将任务状态设为 ``COMPLETED`` 并发送 ``result_ready``。``final_document`` 仅作
内部图终态产物、不对外返回、不视为用户确认、不覆盖业务原文。V1 路由删除
``/review`` 与 ``/final-document``；旧 ``/api/agent/*`` 人工 HITL-2 行为不受影响。
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from langgraph.types import Command

from agents.hitl1 import Hitl1Action, Hitl1Reply
from agents.hitl2 import ConfirmRewriteOp, Hitl2Action, Hitl2Reply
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

STAGES: dict[BusinessStageCode, tuple[str, int, int, int]] = {
    BusinessStageCode.DOCUMENT_PARSE: ("解析原文", 1, 0, 20),
    BusinessStageCode.STRUCTURE_ANALYSIS: ("拆分章节结构", 2, 20, 35),
    BusinessStageCode.COMPLIANCE_CHECK: ("合规性检测", 3, 35, 90),
    BusinessStageCode.FULL_DIAGNOSIS: ("全文诊断", 4, 90, 100),
}


StageCallback = Callable[[str], Awaitable[None]]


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
    """Drive the existing checkpointed graph; V1 auto-passthrough HITL-2.

    保留主图 HITL-2 节点不变；仅 V1 业务 Job Runner 自动构造真实
    ``ConfirmRewriteOp`` 并 Resume。``final_document`` 留在 LangGraph checkpoint
    作为图终态产物，不对外返回。旧 ``/api/agent/*`` 的 ``run_until_review`` +
    ``resume_review`` 仍可独立提供（此处未删，保留给旧控制面使用）。
    """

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
        """Drive rewrite_loop → result_project → hitl2 → auto-Confirm → End.

        HITL-2 pause 处由调用方（``TalentProgramJobService._run``）先做 result_project
        再回填到本方法 resume；本方法只负责图驱动。
        """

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
        # result_project 在调用方进行；调用方写 record.result 后回来 resume hitl2。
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
    pdf_bytes: bytes
    program_context: ProgramContext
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
        pdf_parser: Callable[..., str],
        projector: DiagnosisResultProjector | None = None,
        session_cache: SessionCacheBase | None = None,
    ) -> None:
        self._engine = engine
        self._trace_store = trace_store
        self._pdf_parser = pdf_parser
        self._projector = projector or DiagnosisResultProjector()
        self._session_cache = session_cache
        self._jobs: dict[str, RevisionJobRecord] = {}

    async def create_job(
        self,
        *,
        user_id: str,
        filename: str,
        pdf_bytes: bytes,
        program_context: ProgramContext,
    ) -> CreateRevisionJobResponse:
        if not user_id.strip():
            raise ApiError(ErrorCode.FORBIDDEN, "缺少 X-User-Id")
        if not pdf_bytes:
            raise ApiError(ErrorCode.FILE_EMPTY, "PDF 文件不能为空")
        if not filename.lower().endswith(".pdf") or b"%PDF-" not in pdf_bytes[:1024]:
            raise ApiError(ErrorCode.UNSUPPORTED_FILE_TYPE, "仅支持有效的 PDF 文件")
        if len(pdf_bytes) > MAX_PDF_BYTES:
            raise ApiError(ErrorCode.FILE_TOO_LARGE, "PDF 文件超过 50MB")
        job_id = f"job_{uuid.uuid4().hex}"
        record = RevisionJobRecord(
            job_id=job_id,
            user_id=user_id,
            filename=filename,
            pdf_bytes=pdf_bytes,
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
        get_state = getattr(self._engine, "get_state", None)
        if get_state is None:
            raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务状态无法恢复")
        state = await get_state(job_id)
        session_context = state.get("session_context")
        program_context = getattr(session_context, "program_context", None)
        if program_context is None:
            raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务状态不存在")
        events = [
            event
            for event in await self._trace_store.events_for_session(job_id)
            if event.trace_id == business_trace_id(job_id)
        ]
        if not events:
            raise ApiError(ErrorCode.JOB_NOT_FOUND, "任务事件不存在")
        event_types = {event.event_type for event in events}
        status = (
            RevisionJobStatus.COMPLETED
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
            pdf_bytes=b"",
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
        if status is RevisionJobStatus.COMPLETED:
            result_ready_event = next(
                (event for event in events if event.event_type is EventType.RESULT_READY),
                None,
            )
            record.result = self._projector.project(
                job_id=job_id,
                program_context=program_context,
                state=state,
                diagnosed_at=(result_ready_event.ts if result_ready_event else None),
            )
            validate_result_integrity(record.result, state)
        self._jobs[job_id] = record
        return record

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
        if record.status is not RevisionJobStatus.COMPLETED or record.result is None:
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
                "code": "CITATION_MAPPING_COMPLETED",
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
                    "code": "REWRITE_EVIDENCE_RECOVERY_STARTED",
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
                    "code": "REWRITE_EVIDENCE_RECOVERY_COMPLETED",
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
        generated = int(diagnostics.get("generated_rewrite_count", 0))
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                "level": "INFO",
                "code": "REWRITE_ELIGIBILITY_COMPLETED",
                "message": (
                    f"已识别{eligible_hypotheses}个可修订假设，"
                    f"覆盖{eligible_paragraphs}个段落。"
                ),
                "metrics": {
                    "eligible_hypothesis_count": eligible_hypotheses,
                    "eligible_paragraph_count": eligible_paragraphs,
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
            return
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                "level": "INFO",
                "code": "REWRITE_LLM_STARTED",
                "message": "正在生成段落级修订建议。",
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
                "message": f"已生成{generated}条修订建议。",
                "metrics": diagnostics,
            },
        )
        empty_ids = list(diagnostics.get("empty_generation_paragraph_ids") or [])
        errors = list(diagnostics.get("errors") or [])
        if generated == 0 or empty_ids or errors:
            record.warning_count += 1
            code = (
                "REWRITE_LLM_EMPTY_OUTPUT"
                if empty_ids or generated == 0
                else "REWRITE_LLM_PARTIAL_FAILED"
            )
            await self._emit(
                record,
                EventType.JOB_WARNING,
                {
                    "stage_code": BusinessStageCode.FULL_DIAGNOSIS.value,
                    "code": code,
                    "message": "已形成可修订依据，但自动重写未完整生成。",
                    "metrics": diagnostics,
                },
            )

    async def _run(self, record: RevisionJobRecord) -> None:
        record.status = RevisionJobStatus.RUNNING
        try:
            await self._emit(record, EventType.JOB_STARTED, {"progress": 0})
            await self._transition(record, BusinessStageCode.DOCUMENT_PARSE)
            pdf_bytes = record.pdf_bytes
            record.pdf_bytes = b""
            try:
                markdown = await asyncio.to_thread(
                    self._pdf_parser,
                    pdf_bytes,
                    filename=record.filename,
                )
            except Exception as exc:
                raise ApiError(ErrorCode.PDF_PARSE_FAILED, "PDF 文件解析失败") from exc
            if not markdown.strip():
                raise ApiError(ErrorCode.PDF_PARSE_FAILED, "PDF 解析结果为空")
            if markdown.startswith("PK"):
                raise ApiError(ErrorCode.PDF_PARSE_FAILED, "PDF 解析结果疑似 ZIP 二进制")
            await self._progress(
                record,
                15,
                code="PDF_PARSED",
                message="PDF 解析完成。",
            )
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.DOCUMENT_PARSE.value,
                    "level": "INFO",
                    "code": "PDF_PARSE_COMPLETED",
                    "message": "PDF 已转换为 Markdown。",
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
                result = self._projector.project(
                    job_id=record.job_id,
                    program_context=record.program_context,
                    state=state,
                )
                validate_result_integrity(result, state)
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
                        f"{len(result.content_fragments)}个问题片段、"
                        f"{len(result.diagnoses)}条诊断、"
                        f"{len(result.revisions)}条修订建议。"
                    ),
                    "metrics": {
                        "outline_count": len(result.outline),
                        "fragment_count": len(result.content_fragments),
                        "diagnosis_count": len(result.diagnoses),
                        "revision_count": len(result.revisions),
                        "response_bytes": len(payload_bytes),
                    },
                },
            )
            # 4) 自动穿透 HITL-2：构造真实 ConfirmRewriteOp 并 Resume
            proposed = dict(state.get("proposed_rewrites") or {})
            if proposed:
                reply = Hitl2Reply(
                    action=Hitl2Action.DECIDE,
                    ops=[
                        ConfirmRewriteOp(paragraph_id=pid) for pid in proposed.keys()
                    ],
                )
            else:
                reply = Hitl2Reply(action=Hitl2Action.PASS)
            resume_coro = getattr(self._engine, "resume_hitl2", None)
            if callable(resume_coro):
                state = await resume_coro(record.job_id, reply)
            # 5) 图到达 End 后，将任务状态设为 COMPLETED 并发送 result_ready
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
            record.status = RevisionJobStatus.COMPLETED
            record.completed_at = datetime.now(tz=UTC)
            if self._session_cache is not None:
                await self._session_cache.delete_pause_meta(record.job_id)
            await self._emit(
                record,
                EventType.JOB_COMPLETED,
                {
                    "progress": 100,
                    "completed_at": record.completed_at.isoformat(),
                },
            )
            await self._emit(
                record,
                EventType.RESULT_READY,
                {
                    "progress": 100,
                    "diagnosis_count": result.summary.diagnosis_count,
                    "revision_count": result.summary.revision_count,
                    "fragment_count": len(result.content_fragments),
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
