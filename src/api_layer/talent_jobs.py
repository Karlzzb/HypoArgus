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
    align_revision_pairs,
    validate_result_integrity,
)
from api_layer.session_cache import SessionCacheBase
from api_layer.talent_models import (
    BusinessStageCode,
    CreateRevisionJobResponse,
    RevisionJobResult,
    RevisionJobStatus,
    RevisionJobStatusResponse,
    RevisionJobType,
)
from api_layer.trace_store import EventType, TraceEvent, TraceEventStoreBase
from domain import ProgramContext, SessionContext
from infra.doc_parse import (
    DocumentProfile,
    MarkdownProfile,
    profile_pdf_document,
    validate_parsed_markdown,
)
from runtime.orchestrator import Orchestrator
from runtime.parse_cache import ParseCache

MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_USER_PROMPT_CHARS = 4000
_HYPOARGUS_RESULT_MAX_BYTES = int(os.environ.get("HYPOARGUS_RESULT_MAX_BYTES", "2097152"))
_logger = logging.getLogger(__name__)


def looks_like_binary_document_text(value: str) -> bool:
    """Reject ZIP/DOCX bytes or NUL-heavy binary data misrouted through ``text``."""

    normalized = (value or "").lstrip("\ufeff \t\r\n")
    return normalized.startswith(("PK\x03\x04", "PK\x05\x06", "PK\x07\x08")) or (
        "\x00" in normalized[:1024]
    )


def normalize_user_prompt(value: str | None) -> str:
    """Normalize the existing SessionContext instruction field at the API seam."""

    normalized = (value or "").strip()
    if not normalized:
        return ""
    if len(normalized) > MAX_USER_PROMPT_CHARS:
        raise ApiError(
            ErrorCode.PARAM_ERROR,
            f"user_prompt 不能超过 {MAX_USER_PROMPT_CHARS} 个字符",
        )
    if looks_like_binary_document_text(normalized):
        raise ApiError(
            ErrorCode.PARAM_ERROR,
            "user_prompt 必须是文本，不能包含二进制文件内容",
        )
    return normalized


@dataclass(frozen=True)
class BusinessStageDefinition:
    code: BusinessStageCode
    name: str
    index: int
    start_progress: int
    end_progress: int


@dataclass(frozen=True)
class WorkflowProfile:
    code: str
    version: str
    job_type: RevisionJobType
    stages: tuple[BusinessStageDefinition, ...]

    def stage(self, code: BusinessStageCode) -> BusinessStageDefinition:
        for stage in self.stages:
            if stage.code is code:
                return stage
        raise KeyError(f"stage {code.value} is not part of workflow {self.code}")


FULL_DOCUMENT_WORKFLOW = WorkflowProfile(
    code="FULL_DOCUMENT_REVISION_V2",
    version="2.0",
    job_type=RevisionJobType.FULL_DOCUMENT_REVISION,
    stages=(
        BusinessStageDefinition(BusinessStageCode.DOCUMENT_PARSE, "解析文档", 1, 0, 8),
        BusinessStageDefinition(BusinessStageCode.CHAPTER_RECOGNITION, "识别章节结构", 2, 8, 16),
        BusinessStageDefinition(BusinessStageCode.SOURCE_LOCATION_CHECK, "校对原文位置", 3, 16, 22),
        BusinessStageDefinition(BusinessStageCode.CONTENT_SEGMENTATION, "拆分文档内容", 4, 22, 32),
        BusinessStageDefinition(BusinessStageCode.CONTENT_ALIGNMENT, "对齐内容结构", 5, 32, 40),
        BusinessStageDefinition(BusinessStageCode.STRUCTURE_VALIDATION, "检查结构质量", 6, 40, 48),
        BusinessStageDefinition(BusinessStageCode.CLAIM_EXTRACTION, "提取待核验内容", 7, 48, 58),
        BusinessStageDefinition(BusinessStageCode.SOURCE_RETRIEVAL, "检索相关资料", 8, 58, 80),
        BusinessStageDefinition(BusinessStageCode.EVIDENCE_AND_REWRITE, "核验证据并生成修订", 9, 80, 95),
        BusinessStageDefinition(BusinessStageCode.RESULT_VALIDATION, "校验并整理结果", 10, 95, 100),
    ),
)

SINGLE_PARAGRAPH_WORKFLOW = WorkflowProfile(
    code="SINGLE_PARAGRAPH_REVISION_V2",
    version="2.0",
    job_type=RevisionJobType.SINGLE_PARAGRAPH_REVISION,
    stages=(
        BusinessStageDefinition(BusinessStageCode.PARAGRAPH_LOAD, "读取所选段落", 1, 0, 8),
        BusinessStageDefinition(BusinessStageCode.CLAIM_EXTRACTION, "提取待核验内容", 2, 8, 22),
        BusinessStageDefinition(BusinessStageCode.SOURCE_RETRIEVAL, "检索相关资料", 3, 22, 62),
        BusinessStageDefinition(BusinessStageCode.EVIDENCE_JUDGMENT, "核验证据", 4, 62, 78),
        BusinessStageDefinition(BusinessStageCode.PARAGRAPH_REWRITE, "生成修订建议", 5, 78, 94),
        BusinessStageDefinition(BusinessStageCode.RESULT_VALIDATION, "校验并整理结果", 6, 94, 100),
    ),
)

WORKFLOW_PROFILES: dict[RevisionJobType, WorkflowProfile] = {
    FULL_DOCUMENT_WORKFLOW.job_type: FULL_DOCUMENT_WORKFLOW,
    SINGLE_PARAGRAPH_WORKFLOW.job_type: SINGLE_PARAGRAPH_WORKFLOW,
}

_STAGE_ACTIVITY_MESSAGES: dict[BusinessStageCode, tuple[str, ...]] = {
    BusinessStageCode.DOCUMENT_PARSE: (
        "正在读取文档正文、标题和表格内容。",
        "文档解析仍在进行，复杂版式可能需要更多时间。",
    ),
    BusinessStageCode.CHAPTER_RECOGNITION: (
        "正在识别章节层级和主要内容。",
        "正在分析章节之间的结构关系。",
    ),
    BusinessStageCode.SOURCE_LOCATION_CHECK: (
        "正在核对分析结果与原文位置。",
        "正在修复部分内容的原文定位。",
    ),
    BusinessStageCode.CONTENT_SEGMENTATION: (
        "正在拆分正文、列表和表格内容。",
        "正在处理较长章节并检查内容边界。",
    ),
    BusinessStageCode.CONTENT_ALIGNMENT: (
        "正在建立章节、段落与论点之间的关联。",
        "正在核对内容之间的对应关系。",
    ),
    BusinessStageCode.STRUCTURE_VALIDATION: (
        "正在检查文档结构分析是否完整。",
        "正在优化需要重新处理的内容块。",
    ),
    BusinessStageCode.CLAIM_EXTRACTION: (
        "正在提取需要核验的关键表述。",
        "正在分析可能需要补充或调整的内容。",
    ),
    BusinessStageCode.SOURCE_RETRIEVAL: (
        "正在查询与当前内容相关的资料。",
        "多个资料源正在并行检索。",
        "正在筛选不同来源中的有效信息。",
    ),
    BusinessStageCode.EVIDENCE_AND_REWRITE: (
        "正在核对资料与原文表述是否一致。",
        "正在根据证据判断生成修订建议。",
    ),
    BusinessStageCode.RESULT_VALIDATION: (
        "正在检查修订内容并整理诊断结果。",
        "正在完成结果一致性校验。",
    ),
    BusinessStageCode.PARAGRAPH_LOAD: (
        "正在读取并准备所选段落。",
    ),
    BusinessStageCode.EVIDENCE_JUDGMENT: (
        "正在判断资料能否支持当前表述。",
        "正在核对不同资料之间的一致性。",
    ),
    BusinessStageCode.PARAGRAPH_REWRITE: (
        "正在根据核验结果生成段落修订建议。",
        "正在检查修订内容是否保持原意。",
    ),
}

try:
    _ACTIVITY_INTERVAL_SECONDS = max(
        5.0, float(os.environ.get("HYPOARGUS_WS_ACTIVITY_INTERVAL_SECONDS", "10"))
    )
except ValueError:
    _ACTIVITY_INTERVAL_SECONDS = 10.0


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
        "unified_judgment_ms": int(stages.get("unified_judgment_ms", 0)),
        "citation_projection_ms": int(stages.get("citation_projection", 0)),
        "recovery_ms": int(node.get("recovery_ms", 0)),
        "evidence_backed_rewrite_ms": int(node.get("evidence_backed_rewrite_ms", 0)),
        "safe_editorial_rewrite_ms": int(node.get("safe_editorial_rewrite_ms", 0)),
        "result_projection_ms": result_projection_ms,
        "total_ms": total_ms,
    }


StageCallback = Callable[[str], Awaitable[None]]
ResultJobRunner = Callable[[str, "JobProgressReporter"], Awaitable[RevisionJobResult]]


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
    """Drive the existing checkpointed graph to the HITL-2 result pause.

    The business API is a separate entry point from ``runtime.run_real``.  It
    therefore has to inject the Langfuse callback explicitly when driving the
    graph; otherwise API-created jobs are invisible in Langfuse even though
    direct CLI runs are traced.
    """

    def __init__(
        self,
        orchestrator: Orchestrator,
        *,
        langfuse_handler: Any | None = None,
        langfuse_handler_factory: Callable[[str], Any | None] | None = None,
    ) -> None:
        self._orchestrator = orchestrator
        self._langfuse_handler = langfuse_handler
        self._langfuse_handler_factory = langfuse_handler_factory

    def _state_config(self, job_id: str) -> dict[str, Any]:
        """Minimal checkpoint config used by state reads and recovery."""

        return {
            "configurable": {"thread_id": job_id},
            "recursion_limit": self._orchestrator._recursion_limit,
        }

    def _drive_config(
        self,
        job_id: str,
        *,
        user_id: str,
        phase: str,
        langfuse_handler: Any | None = None,
    ) -> dict[str, Any]:
        """Graph execution config with optional Langfuse observability.

        A full-document API job currently drives the graph twice because of the
        HITL-1 interrupt/resume boundary.  Both root runs use ``job_id`` as the
        Langfuse session id, so Langfuse groups them under one business job while
        the ``phase`` metadata keeps the two execution segments distinguishable.
        """

        config = self._state_config(job_id)
        config["run_name"] = f"talent-program-full-document-{phase}"
        handler = (
            langfuse_handler
            if langfuse_handler is not None
            else self._langfuse_handler
        )
        if handler is not None:
            config["callbacks"] = [handler]
            config["metadata"] = {
                "langfuse_session_id": job_id,
                "langfuse_user_id": user_id or "anonymous",
                "langfuse_tags": [
                    "talent-program",
                    "full-document-revision",
                    phase,
                ],
                "job_id": job_id,
                "job_type": RevisionJobType.FULL_DOCUMENT_REVISION.value,
                "workflow_code": FULL_DOCUMENT_WORKFLOW.code,
                "phase": phase,
            }
        return config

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

        state_config = self._state_config(job_id)
        # A request-scoped handler with a deterministic trace id keeps the two
        # graph invocations around HITL-1 in one Langfuse trace.  A process-wide
        # stateful CallbackHandler cannot safely parent concurrent jobs.
        handler = (
            self._langfuse_handler_factory(job_id)
            if self._langfuse_handler_factory is not None
            else self._langfuse_handler
        )
        await self._drive(
            {
                "original_doc": markdown.encode("utf-8"),
                "session_context": session_context,
                "program_context": session_context.program_context,
            },
            self._drive_config(
                job_id,
                user_id=session_context.user_id,
                phase="document-structure",
                langfuse_handler=handler,
            ),
            on_node_started,
        )
        state = await self._orchestrator.graph.aget_state(state_config)
        if not state.next or state.next[0] != "hitl1":
            raise RuntimeError(f"expected HITL-1 pause, got {state.next!r}")
        await self._drive(
            Command(resume=Hitl1Reply(action=Hitl1Action.ACCEPT)),
            self._drive_config(
                job_id,
                user_id=session_context.user_id,
                phase="evidence-revision",
                langfuse_handler=handler,
            ),
            on_node_started,
        )
        state = await self._orchestrator.graph.aget_state(state_config)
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

        state_config = self._state_config(job_id)
        before = await self._orchestrator.graph.aget_state(state_config)
        session_context = dict(before.values).get("session_context")
        user_id = str(getattr(session_context, "user_id", "") or "")
        handler = (
            self._langfuse_handler_factory(job_id)
            if self._langfuse_handler_factory is not None
            else self._langfuse_handler
        )
        await self._orchestrator.graph.ainvoke(
            Command(resume=reply),
            config=self._drive_config(
                job_id,
                user_id=user_id,
                phase="hitl2-resume",
                langfuse_handler=handler,
            ),
        )
        state = await self._orchestrator.graph.aget_state(state_config)
        if state.next:
            raise RuntimeError(f"hitl2 resume did not reach terminal state: {state.next!r}")
        return dict(state.values)

    async def get_state(self, job_id: str) -> dict[str, Any]:
        state = await self._orchestrator.graph.aget_state(self._state_config(job_id))
        return dict(state.values)


@dataclass
class RevisionJobRecord:
    job_id: str
    user_id: str
    filename: str
    program_context: ProgramContext
    job_type: RevisionJobType
    file_bytes: bytes = b""  # pdf/docx 原始 bytes（file 路径）；text 路径为空
    file_kind: str = ""  # "pdf" / "docx"；text 路径为空
    markdown: str = ""  # text 路径直传的 markdown（不转换）；file 路径为空
    user_prompt: str = ""
    input_mode: str = ""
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
    event_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    stage_started_at: float = field(default_factory=perf_counter, repr=False)
    last_visible_event_at: float = field(default_factory=perf_counter, repr=False)
    activity_cursor: int = 0
    emitted_stage_events: set[tuple[str, str]] = field(default_factory=set, repr=False)
    structure_retry_round: int = 0
    structure_retry_announced: bool = False


class JobProgressReporter:
    """Small callback facade used by non-LangGraph jobs such as paragraph revision."""

    def __init__(self, service: TalentProgramJobService, record: RevisionJobRecord) -> None:
        self._service = service
        self._record = record

    async def start_stage(
        self,
        stage: BusinessStageCode,
        *,
        code: str,
        message: str,
        progress: int | None = None,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        await self._service._transition(self._record, stage)
        if progress is not None:
            await self._service._progress(
                self._record,
                progress,
                code=code,
                message=message,
                metrics=metrics,
            )

    async def progress(
        self,
        progress: int,
        *,
        code: str,
        message: str,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        await self._service._progress(
            self._record,
            progress,
            code=code,
            message=message,
            metrics=metrics,
        )

    async def activity(
        self,
        *,
        code: str,
        message: str,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        await self._service._activity(
            self._record,
            code=code,
            message=message,
            metrics=metrics,
        )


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
        metrics: object | None = None,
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
        self._metrics = metrics
        self._jobs: dict[str, RevisionJobRecord] = {}

    def _inc_metric(self, name: str) -> None:
        metric = getattr(self._metrics, name, None)
        if metric is not None and hasattr(metric, "inc"):
            metric.inc()

    async def create_job(
        self,
        *,
        user_id: str,
        filename: str,
        program_context: ProgramContext,
        file_bytes: bytes = b"",
        file_kind: str = "",
        markdown: str = "",
        user_prompt: str = "",
    ) -> CreateRevisionJobResponse:
        if not user_id.strip():
            raise ApiError(ErrorCode.FORBIDDEN, "缺少 X-User-Id")
        # 路由层负责用户输入校验；服务层仍保持严格二选一，防止其他调用方绕过契约。
        has_file = bool(file_bytes)
        has_text = bool(markdown.strip())
        if has_file and has_text:
            raise ApiError(
                ErrorCode.PARAM_ERROR,
                "file 与 text 不能同时传；请只保留一种输入方式",
            )
        if not has_file and not has_text:
            raise ApiError(
                ErrorCode.PARAM_ERROR,
                "未收到 file 或 text；文件模式请确认 multipart/form-data 中已发送有效文件内容",
            )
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
        user_prompt = normalize_user_prompt(user_prompt)
        job_id = f"job_{uuid.uuid4().hex}"
        record = RevisionJobRecord(
            job_id=job_id,
            user_id=user_id,
            filename=filename,
            file_bytes=file_bytes,
            file_kind=file_kind,
            markdown=markdown,
            user_prompt=user_prompt,
            input_mode="file" if file_bytes else "text",
            program_context=program_context,
            job_type=RevisionJobType.FULL_DOCUMENT_REVISION,
        )
        self._jobs[job_id] = record
        if markdown.strip():
            self._inc_metric("text_mode_job_count")
            if any(
                value is None
                for value in (
                    program_context.scheme_name,
                    program_context.major_name,
                    program_context.enrollment_year,
                    program_context.employment_region,
                )
            ):
                self._inc_metric("text_mode_missing_scheme_metadata_count")
        if user_prompt:
            self._inc_metric("user_prompt_present_count")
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
        user_prompt: str = "",
    ) -> CreateRevisionJobResponse:
        """Create a background job whose runner returns an API-ready result.

        This is used by the single-paragraph flow.  It deliberately shares the
        same job registry, ownership, status/result endpoints and business
        event stream as full-document revision jobs.
        """

        if not user_id.strip():
            raise ApiError(ErrorCode.FORBIDDEN, "缺少 X-User-Id")
        user_prompt = normalize_user_prompt(user_prompt)
        job_id = f"job_{uuid.uuid4().hex}"
        record = RevisionJobRecord(
            job_id=job_id,
            user_id=user_id,
            filename=filename,
            user_prompt=user_prompt,
            input_mode="paragraph",
            program_context=program_context,
            job_type=RevisionJobType.SINGLE_PARAGRAPH_REVISION,
        )
        self._jobs[job_id] = record
        if user_prompt:
            self._inc_metric("user_prompt_present_count")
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
        started_event = next(
            (event for event in events if event.event_type is EventType.JOB_STARTED),
            None,
        )
        raw_job_type = (
            started_event.payload.get("job_type")
            if started_event is not None
            else None
        )
        try:
            job_type = RevisionJobType(str(raw_job_type))
        except (TypeError, ValueError):
            # V10 business events did not carry a job type. Historical
            # single-paragraph jobs always persisted a result snapshot.
            job_type = (
                RevisionJobType.SINGLE_PARAGRAPH_REVISION
                if snapshot_event is not None and not state
                else RevisionJobType.FULL_DOCUMENT_REVISION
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
        progress_values = [
            int(value)
            for event in events
            if isinstance((value := event.payload.get("progress")), (int, float))
        ]
        progress = max(progress_values, default=0)
        record = RevisionJobRecord(
            job_id=job_id,
            user_id=owner,
            filename="",
            file_bytes=b"",
            file_kind="",
            markdown="",
            user_prompt=(
                str(getattr(state.get("session_context"), "user_prompt", "") or "")
                if state
                else ""
            ),
            input_mode=(
                str(started_event.payload.get("input_mode") or "")
                if started_event is not None
                else ""
            ),
            program_context=program_context,
            job_type=job_type,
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
                    record.result = align_revision_pairs(snapshot_result).model_copy(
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
        pulse_stop = asyncio.Event()
        pulse_task: asyncio.Task[None] | None = None
        try:
            await self._emit(
                record,
                EventType.JOB_STARTED,
                self._job_started_payload(record),
            )
            await self._transition(record, BusinessStageCode.PARAGRAPH_LOAD)
            pulse_task = asyncio.create_task(
                self._activity_loop(record, pulse_stop),
                name=f"talent-program-activity-{record.job_id}",
            )
            await self._progress(
                record,
                5,
                code="PARAGRAPH_LOADED",
                message="已读取所选段落，正在准备分析。",
            )
            reporter = JobProgressReporter(self, record)
            result = await runner(record.job_id, reporter)
            await self._transition(record, BusinessStageCode.RESULT_VALIDATION)
            await self._progress(
                record,
                97,
                code="PARAGRAPH_RESULT_VALIDATION_STARTED",
                message="正在校验并整理单段落修订结果。",
            )
            result = align_revision_pairs(result).model_copy(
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
            result.summary.total_ms = timings_ms["total_ms"]
            result.summary.user_prompt_present_count = int(bool(record.user_prompt))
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
            await self._progress(
                record,
                99,
                code="PARAGRAPH_RESULT_PROJECTED",
                message="单段落诊断与修订建议已整理完成。",
                metrics={
                    "diagnosis_count": result.summary.diagnosis_count,
                    "pass_diagnosis_count": result.summary.pass_diagnosis_count,
                    "actionable_diagnosis_count": result.summary.actionable_diagnosis_count,
                    "revision_count": result.summary.revision_count,
                    "source_count": len(result.sources),
                },
            )
            record.status = RevisionJobStatus.RESULT_READY
            await self._complete_current_stage(record)
            await self._emit(
                record,
                EventType.RESULT_READY,
                {
                    "progress": 100,
                    "diagnosis_count": result.summary.diagnosis_count,
                    "pass_diagnosis_count": result.summary.pass_diagnosis_count,
                    "actionable_diagnosis_count": result.summary.actionable_diagnosis_count,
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
        finally:
            pulse_stop.set()
            if pulse_task is not None:
                await asyncio.gather(pulse_task, return_exceptions=True)

    async def status(self, job_id: str, user_id: str) -> RevisionJobStatusResponse:
        record = await self._owned(job_id, user_id)
        profile = self._profile(record)
        return RevisionJobStatusResponse(
            job_id=record.job_id,
            status=record.status,
            job_type=record.job_type,
            workflow_code=profile.code,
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

    @staticmethod
    def _profile(record: RevisionJobRecord) -> WorkflowProfile:
        return WORKFLOW_PROFILES[record.job_type]

    def _job_started_payload(self, record: RevisionJobRecord) -> dict[str, Any]:
        profile = self._profile(record)
        return {
            "progress": 0,
            "job_type": record.job_type.value,
            "input_mode": record.input_mode,
            "user_prompt_present": bool(record.user_prompt),
            "user_prompt_length": len(record.user_prompt),
            "workflow": {
                "code": profile.code,
                "version": profile.version,
                "total": len(profile.stages),
                "stages": [
                    {
                        "code": stage.code.value,
                        "name": stage.name,
                        "index": stage.index,
                        "start_progress": stage.start_progress,
                        "end_progress": stage.end_progress,
                    }
                    for stage in profile.stages
                ],
            },
        }

    async def _emit(
        self, record: RevisionJobRecord, event_type: EventType, payload: dict[str, Any]
    ) -> None:
        # Activity pulses run concurrently with the main pipeline. Serialize
        # sequence allocation and append so replay order remains deterministic.
        async with record.event_lock:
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
            if event_type is not EventType.RESULT_SNAPSHOT:
                record.last_visible_event_at = perf_counter()

    async def _transition(self, record: RevisionJobRecord, stage: BusinessStageCode) -> None:
        if record.current_stage is stage:
            return
        profile = self._profile(record)
        target = profile.stage(stage)
        if record.current_stage is not None:
            current = profile.stage(record.current_stage)
            if target.index < current.index:
                # Parser retries revisit segment/align internally. Keep the
                # user-facing workflow monotonic and report the retry as activity.
                await self._activity(
                    record,
                    code="STAGE_RETRY_RUNNING",
                    message="检测到部分内容需要重新处理，正在继续优化。",
                )
                return
            record.progress = max(record.progress, current.end_progress)
            await self._emit(
                record,
                EventType.STAGE_COMPLETED,
                {
                    "stage": self._stage_payload(record, current.code, "COMPLETED"),
                    "progress": record.progress,
                },
            )

            # Some nested LangGraph implementations expose only their outer
            # node through ``astream_events``. If a downstream node starts, all
            # intervening workflow stages have necessarily completed. Emit
            # compact start/completed pairs so the UI never leaves holes in the
            # dynamic workflow, while keeping the sequence monotonic.
            for skipped in profile.stages[current.index : target.index - 1]:
                record.current_stage = skipped.code
                record.progress = max(record.progress, skipped.start_progress)
                await self._emit(
                    record,
                    EventType.STAGE_STARTED,
                    {
                        "stage": self._stage_payload(record, skipped.code, "RUNNING"),
                        "progress": record.progress,
                        "auto_bridged": True,
                    },
                )
                record.progress = max(record.progress, skipped.end_progress)
                await self._emit(
                    record,
                    EventType.STAGE_COMPLETED,
                    {
                        "stage": self._stage_payload(record, skipped.code, "COMPLETED"),
                        "progress": record.progress,
                        "auto_bridged": True,
                    },
                )
        record.current_stage = stage
        record.progress = max(record.progress, target.start_progress)
        record.stage_started_at = perf_counter()
        record.activity_cursor = 0
        record.emitted_stage_events.clear()
        if stage is BusinessStageCode.STRUCTURE_VALIDATION:
            record.structure_retry_round = 0
            record.structure_retry_announced = False
        await self._emit(
            record,
            EventType.STAGE_STARTED,
            {
                "stage": self._stage_payload(record, stage, "RUNNING"),
                "progress": record.progress,
            },
        )

    async def _complete_current_stage(self, record: RevisionJobRecord) -> None:
        if record.current_stage is None:
            return
        definition = self._profile(record).stage(record.current_stage)
        record.progress = max(record.progress, definition.end_progress)
        await self._emit(
            record,
            EventType.STAGE_COMPLETED,
            {
                "stage": self._stage_payload(record, record.current_stage, "COMPLETED"),
                "progress": record.progress,
            },
        )

    async def _progress(
        self,
        record: RevisionJobRecord,
        progress: int,
        *,
        code: str,
        message: str,
        metrics: dict[str, Any] | None = None,
        progress_mode: str = "DETERMINATE",
        deduplicate: bool = True,
    ) -> None:
        """Persist a user-facing business milestone without leaking graph internals.

        LangGraph may expose both an outer node and its nested node with the same
        business meaning.  De-duplicate milestone codes within the current stage
        so the user does not see identical messages twice.
        """

        event_key = (EventType.STAGE_PROGRESS.value, code)
        if deduplicate and event_key in record.emitted_stage_events:
            return
        if deduplicate:
            record.emitted_stage_events.add(event_key)
        record.progress = max(record.progress, min(progress, 100))
        payload: dict[str, Any] = {
            "stage": (
                self._stage_payload(record, record.current_stage, "RUNNING")
                if record.current_stage is not None
                else None
            ),
            "progress": record.progress,
            "progress_mode": progress_mode,
            "code": code,
            "message": message,
        }
        if metrics:
            payload["metrics"] = metrics
        await self._emit(record, EventType.STAGE_PROGRESS, payload)

    async def _activity(
        self,
        record: RevisionJobRecord,
        *,
        code: str,
        message: str,
        metrics: dict[str, Any] | None = None,
        deduplicate: bool = True,
    ) -> None:
        """Emit an idle-window update without inventing additional progress."""

        event_key = (EventType.STAGE_PROGRESS.value, code)
        if deduplicate and event_key in record.emitted_stage_events:
            return
        if deduplicate:
            record.emitted_stage_events.add(event_key)
        payload: dict[str, Any] = {
            "stage": (
                self._stage_payload(record, record.current_stage, "RUNNING")
                if record.current_stage is not None
                else None
            ),
            "progress": record.progress,
            "progress_mode": "INDETERMINATE",
            "activity": True,
            "code": code,
            "message": message,
            "elapsed_seconds": max(0, int(perf_counter() - record.stage_started_at)),
        }
        if metrics:
            payload["metrics"] = metrics
        # Reuse stage_progress so both existing UI consumers immediately receive
        # activity text without requiring a new WebSocket event type.
        await self._emit(record, EventType.STAGE_PROGRESS, payload)

    async def _activity_loop(
        self,
        record: RevisionJobRecord,
        stop_event: asyncio.Event,
    ) -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=1.0)
                return
            except TimeoutError:
                pass
            if record.status is not RevisionJobStatus.RUNNING or record.current_stage is None:
                continue
            now = perf_counter()
            if now - record.last_visible_event_at < _ACTIVITY_INTERVAL_SECONDS:
                continue
            messages = _STAGE_ACTIVITY_MESSAGES.get(record.current_stage)
            if not messages:
                continue
            message = messages[record.activity_cursor % len(messages)]
            record.activity_cursor += 1
            await self._activity(
                record,
                code="STAGE_STILL_RUNNING",
                message=message,
                deduplicate=False,
            )

    def _stage_payload(
        self,
        record: RevisionJobRecord,
        stage: BusinessStageCode,
        status: str,
    ) -> dict[str, Any]:
        profile = self._profile(record)
        definition = profile.stage(stage)
        return {
            "code": stage.value,
            "name": definition.name,
            "index": definition.index,
            "total": len(profile.stages),
            "status": status,
        }

    async def _on_node_started(self, record: RevisionJobRecord, node_name: str) -> None:
        if node_name in {"parse+partition", "parse_tree"}:
            await self._transition(record, BusinessStageCode.CHAPTER_RECOGNITION)
            await self._progress(
                record,
                11,
                code="CHAPTER_RECOGNITION_STARTED",
                message="正在识别章节层级和主要内容。",
            )
        elif node_name == "repair_anchors":
            await self._transition(record, BusinessStageCode.SOURCE_LOCATION_CHECK)
            await self._progress(
                record,
                18,
                code="SOURCE_LOCATION_CHECK_STARTED",
                message="正在核对分析结果与原文位置。",
            )
        elif node_name == "segment":
            if record.current_stage is BusinessStageCode.STRUCTURE_VALIDATION:
                record.structure_retry_round += 1
                if not record.structure_retry_announced:
                    record.structure_retry_announced = True
                    await self._activity(
                        record,
                        code="STRUCTURE_OPTIMIZATION_STARTED",
                        message="检测到部分内容需要调整，正在优化拆分和关联结果。",
                        metrics={"retry_round": record.structure_retry_round},
                    )
            else:
                await self._transition(record, BusinessStageCode.CONTENT_SEGMENTATION)
                await self._progress(
                    record,
                    25,
                    code="CONTENT_SEGMENTATION_STARTED",
                    message="正在拆分正文、列表和表格内容。",
                )
        elif node_name == "align":
            if record.current_stage is not BusinessStageCode.STRUCTURE_VALIDATION:
                await self._transition(record, BusinessStageCode.CONTENT_ALIGNMENT)
                await self._progress(
                    record,
                    35,
                    code="CONTENT_ALIGNMENT_STARTED",
                    message="正在建立章节、段落与论点之间的关联。",
                )
        elif node_name == "evaluate":
            first_check = record.current_stage is not BusinessStageCode.STRUCTURE_VALIDATION
            await self._transition(record, BusinessStageCode.STRUCTURE_VALIDATION)
            if first_check:
                await self._progress(
                    record,
                    43,
                    code="STRUCTURE_VALIDATION_STARTED",
                    message="正在检查内容拆分和结构关联是否完整。",
                )
        elif node_name == "post_process":
            await self._transition(record, BusinessStageCode.STRUCTURE_VALIDATION)
            await self._progress(
                record,
                47,
                code="STRUCTURE_VALIDATION_COMPLETING",
                message=(
                    "结构优化完成，正在整理分析结果。"
                    if record.structure_retry_announced
                    else "结构检查完成，正在整理分析结果。"
                ),
                metrics=(
                    {"retry_rounds": record.structure_retry_round}
                    if record.structure_retry_round
                    else None
                ),
            )
        elif node_name == "hypothesis_propose":
            await self._transition(record, BusinessStageCode.CLAIM_EXTRACTION)
            await self._progress(
                record,
                52,
                code="CLAIM_EXTRACTION_STARTED",
                message="正在提取需要核验的关键表述。",
            )
        elif node_name == "parallel_retrieval":
            await self._transition(record, BusinessStageCode.SOURCE_RETRIEVAL)
            await self._progress(
                record,
                62,
                code="SOURCE_RETRIEVAL_STARTED",
                message="博查检索与结构化查询正在并行执行。",
            )
        elif node_name == "judgment":
            await self._transition(record, BusinessStageCode.EVIDENCE_AND_REWRITE)
            await self._progress(
                record,
                84,
                code="EVIDENCE_JUDGMENT_COMPLETED",
                message="资料核验已完成，正在归纳判断结果。",
            )
        elif node_name == "rewrite":
            await self._transition(record, BusinessStageCode.EVIDENCE_AND_REWRITE)
            await self._progress(
                record,
                87,
                code="REWRITE_STARTED",
                message="正在依据段落判断一次性生成修订建议。",
            )

    async def _emit_rewrite_outcome(
        self, record: RevisionJobRecord, state: dict[str, Any]
    ) -> None:
        diagnostics = dict(state.get("rewrite_diagnostics") or {})
        retrieval = dict(state.get("retrieval_diagnostics") or {})
        decisions = dict(state.get("judgment_decisions") or {})
        ai_search_bundles = dict(state.get("ai_search_bundles") or {})
        structured_snapshots = list(state.get("structured_snapshots") or [])
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.EVIDENCE_AND_REWRITE.value,
                "level": "INFO",
                "code": "PARALLEL_RETRIEVAL_COMPLETED",
                "message": (
                    f"博查检索返回{len(ai_search_bundles)}项结果，"
                    f"结构化查询成功保存{len(structured_snapshots)}项快照。"
                ),
                "metrics": {
                    "ai_search_bundle_count": len(ai_search_bundles),
                    "structured_snapshot_count": len(structured_snapshots),
                    "web_search_call_count": int(retrieval.get("web_search_call_count", 0)),
                },
            },
        )
        eligible_paragraphs = sum(
            int(bool(getattr(value, "rewrite_required", False) if not isinstance(value, dict) else value.get("rewrite_required")))
            for value in decisions.values()
        )
        planned = len(decisions)
        await self._emit(
            record,
            EventType.LOG,
            {
                "stage_code": BusinessStageCode.EVIDENCE_AND_REWRITE.value,
                "level": "INFO",
                "code": "PARAGRAPH_JUDGMENT_COMPLETED",
                "message": (
                    f"已完成{planned}个段落的统一判断，"
                    f"其中{eligible_paragraphs}个进入一次性重写。"
                ),
                "metrics": {
                    "judgment_decision_count": planned,
                    "rewrite_required_paragraph_count": eligible_paragraphs,
                    "actionable_internal_item_count": int(
                        retrieval.get("actionable_internal_item_count", 0)
                    ),
                    "actionable_external_item_count": int(
                        retrieval.get("actionable_external_item_count", 0)
                    ),
                    "actionable_item_to_rewrite_paragraph_count": int(
                        retrieval.get(
                            "actionable_item_to_rewrite_paragraph_count", 0
                        )
                    ),
                    "judgment_actionable_item_drop_count": int(
                        retrieval.get("judgment_actionable_item_drop_count", 0)
                    ),
                },
            },
        )
        await self._progress(
            record,
            89,
            code="PARAGRAPH_JUDGMENT_COMPLETED",
            message=(
                f"已确定{eligible_paragraphs}个需要生成修订建议的段落。"
                if eligible_paragraphs
                else "未发现满足自动修订条件的正文内容。"
            ),
            metrics={
                "eligible_paragraph_count": eligible_paragraphs,
                "planned_paragraph_count": planned,
            },
        )

        rewrite_calls = int(diagnostics.get("rewrite_llm_call_count", 0))
        generated = int(diagnostics.get("generated_rewrite_count", 0))
        substantive = int(diagnostics.get("substantive_rewrite_count", generated))
        evidence_backed = int(diagnostics.get("evidence_backed_rewrite_count", 0))
        returned_text_count = int(diagnostics.get("returned_text_count", generated))
        failed_rewrite_count = int(diagnostics.get("failed_rewrite_count", 0))
        empty_ids = list(diagnostics.get("empty_generation_paragraph_ids") or [])
        errors = list(diagnostics.get("errors") or [])
        chain_failed = bool(diagnostics.get("chain_failed", False))
        target_count = eligible_paragraphs

        public_rewrite_metrics = {
            "target_count": target_count,
            "rewrite_llm_call_count": rewrite_calls,
            "returned_text_count": returned_text_count,
            "generated_rewrite_count": generated,
            "substantive_rewrite_count": substantive,
            "evidence_backed_rewrite_count": evidence_backed,
            "failed_rewrite_count": failed_rewrite_count,
            "empty_generation_count": len(empty_ids),
            "error_count": len(errors),
        }

        if eligible_paragraphs > 0:
            await self._progress(
                record,
                91,
                code="REWRITE_GENERATION_STARTED",
                message="正在依据核验结果生成段落修订建议。",
                metrics={
                    "eligible_paragraph_count": eligible_paragraphs,
                    "judgment_decision_count": planned,
                },
            )
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.EVIDENCE_AND_REWRITE.value,
                    "level": "INFO",
                    "code": "REWRITE_LLM_COMPLETED",
                    "message": f"已生成{generated}段文本，其中{substantive}段通过质量校验。",
                    "metrics": public_rewrite_metrics,
                },
            )
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.EVIDENCE_AND_REWRITE.value,
                    "level": "INFO",
                    "code": "EVIDENCE_BACKED_REWRITE_COMPLETED",
                    "message": f"已生成{evidence_backed}条有资料依据的修订建议。",
                    "metrics": {
                        "evidence_backed_rewrite_count": evidence_backed,
                        "rewrite_llm_call_count": rewrite_calls,
                    },
                },
            )
        else:
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.EVIDENCE_AND_REWRITE.value,
                    "level": "INFO",
                    "code": "NO_REWRITE_TARGET",
                    "message": "本次未发现满足自动修订条件的正文内容，未调用重写模型。",
                    "metrics": {
                        "planned_paragraph_count": planned,
                        "eligible_paragraph_count": eligible_paragraphs,
                    },
                },
            )

        attempted = (
            target_count > 0
            or eligible_paragraphs > 0
            or rewrite_calls > 0
        )
        failed = (
            chain_failed
            or bool(errors)
            or bool(empty_ids)
            or failed_rewrite_count > 0
            or (eligible_paragraphs > 0 and rewrite_calls == 0 and generated == 0)
            or (rewrite_calls > 0 and generated == 0)
        )
        if attempted and failed:
            record.warning_count += 1
            if generated == 0:
                warning_code = "REWRITE_LLM_EMPTY_OUTPUT"
                warning_message = "部分内容已进入自动修订，但未生成可用文本。"
            else:
                warning_code = "REWRITE_LLM_PARTIAL_FAILED"
                warning_message = "部分自动修订未完整生成，已保留其余可用结果。"
            await self._emit(
                record,
                EventType.JOB_WARNING,
                {
                    "stage_code": BusinessStageCode.EVIDENCE_AND_REWRITE.value,
                    "code": warning_code,
                    "message": warning_message,
                    "metrics": public_rewrite_metrics,
                },
            )

        await self._progress(
            record,
            94,
            code=(
                "REWRITE_GENERATION_COMPLETED"
                if eligible_paragraphs > 0
                else "REWRITE_GENERATION_SKIPPED"
            ),
            message=(
                f"修订建议生成完成，共获得{substantive}条可用结果。"
                if eligible_paragraphs > 0
                else "无需生成自动修订，正在整理诊断结果。"
            ),
            metrics={
                "substantive_rewrite_count": substantive,
                "eligible_paragraph_count": eligible_paragraphs,
            },
        )

    async def _run(self, record: RevisionJobRecord) -> None:
        total_started = perf_counter()
        record.status = RevisionJobStatus.RUNNING
        pulse_stop = asyncio.Event()
        pulse_task: asyncio.Task[None] | None = None
        try:
            await self._emit(
                record,
                EventType.JOB_STARTED,
                self._job_started_payload(record),
            )
            await self._transition(record, BusinessStageCode.DOCUMENT_PARSE)
            pulse_task = asyncio.create_task(
                self._activity_loop(record, pulse_stop),
                name=f"talent-program-activity-{record.job_id}",
            )
            pdf_parse_started = perf_counter()
            if record.file_bytes:
                # file 路径：pdf/docx 经转换服务 → markdown
                file_bytes = record.file_bytes
                file_kind = record.file_kind or "pdf"
                record.file_bytes = b""
                document_profile: DocumentProfile | None = (
                    profile_pdf_document(file_bytes) if file_kind == "pdf" else None
                )
                markdown_profile: MarkdownProfile
                if document_profile is not None:
                    await self._emit(
                        record,
                        EventType.LOG,
                        {
                            "stage_code": BusinessStageCode.DOCUMENT_PARSE.value,
                            "level": "INFO",
                            "code": "DOCUMENT_PROFILED",
                            "message": "PDF 文本层画像已完成。",
                            "metrics": {
                                **document_profile.as_dict(),
                                "local_preflight_capability": "TEXT_LAYER_AND_IMAGE_RESOURCES",
                                "ocr_orientation_crop_boundary": "REMOTE_PARSE_SERVICE",
                            },
                        },
                    )
                try:
                    parse_cache = ParseCache()
                    cached = await asyncio.to_thread(
                        parse_cache.load,
                        file_bytes,
                        filename=record.filename,
                        document_profile=document_profile,
                    )
                    cache_hit = cached is not None
                    if cached is not None:
                        markdown = str(cached["markdown"])
                        mineru_task_id = cached.get("parser_task_id")
                        # Cache.load 已执行同一门禁；这里再次形成结构化 Trace 画像。
                        markdown_profile = validate_parsed_markdown(
                            markdown,
                            document_profile=document_profile,
                            source="parse-cache-hit",
                        )
                    else:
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
                        returned_document_profile = (
                            None
                            if isinstance(parse_result, str)
                            else getattr(parse_result, "document_profile", None)
                        )
                        if document_profile is None and isinstance(
                            returned_document_profile, DocumentProfile
                        ):
                            document_profile = returned_document_profile
                        # 不信任注入式 parser 或远程服务的自报状态：在缓存写入前以
                        # 原始 PDF 画像独立验证，图片壳/低 OCR 正文不会污染缓存。
                        markdown_profile = validate_parsed_markdown(
                            markdown,
                            document_profile=document_profile,
                            source="file-parse-result",
                        )
                        await asyncio.to_thread(
                            parse_cache.store,
                            file_bytes,
                            filename=record.filename,
                            markdown=markdown,
                            parser_task_id=mineru_task_id,
                            document_profile=document_profile,
                            markdown_profile=markdown_profile,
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
                    7,
                    code="FILE_PARSED",
                    message=f"{file_kind} 文件解析完成。",
                    metrics={
                        "character_count": len(markdown),
                        "effective_text_character_count": (
                            markdown_profile.effective_text_character_count
                        ),
                        "image_reference_count": markdown_profile.image_reference_count,
                        "document_text_profile": (
                            document_profile.text_mode.value
                            if document_profile is not None
                            else "NOT_APPLICABLE"
                        ),
                        "ocr_required": (
                            document_profile.ocr_required
                            if document_profile is not None
                            else False
                        ),
                        "profile_page_count": (
                            document_profile.page_count
                            if document_profile is not None
                            else 0
                        ),
                        "profile_text_page_count": (
                            document_profile.text_page_count
                            if document_profile is not None
                            else 0
                        ),
                        "profile_scanned_page_count": (
                            document_profile.scanned_page_count
                            if document_profile is not None
                            else 0
                        ),
                        "profile_analysis_failed": (
                            document_profile.analysis_failed
                            if document_profile is not None
                            else False
                        ),
                        "parse_cache_hit": cache_hit,
                        "parse_cache_key": parse_cache.key(
                            file_bytes, filename=record.filename
                        ),
                    },
                )
                await self._emit(
                    record,
                    EventType.LOG,
                    {
                        "stage_code": BusinessStageCode.DOCUMENT_PARSE.value,
                        "level": "INFO",
                        "code": "FILE_PARSE_CACHE_HIT" if cache_hit else "FILE_PARSE_COMPLETED",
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
                    7,
                    code="MARKDOWN_LOADED",
                    message="文档文本已加载。",
                    metrics={"character_count": len(markdown)},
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
            await self._transition(record, BusinessStageCode.CHAPTER_RECOGNITION)
            session_context = SessionContext(
                session_id=record.job_id,
                user_id=record.user_id,
                current_time=datetime.now(tz=UTC),
                user_prompt=record.user_prompt,
                program_context=record.program_context,
            )
            # 1) 驱动图到 hitl2 pause（rewrite_loop 已跑完，proposed_rewrites 在 state）
            state = await self._engine.run_until_complete(
                record.job_id,
                markdown,
                session_context,
                lambda node: self._on_node_started(record, node),
            )
            current_index = (
                self._profile(record).stage(record.current_stage).index
                if record.current_stage is not None
                else 0
            )
            evidence_stage = self._profile(record).stage(
                BusinessStageCode.EVIDENCE_AND_REWRITE
            )
            if current_index < evidence_stage.index:
                await self._transition(record, BusinessStageCode.EVIDENCE_AND_REWRITE)
                await self._progress(
                    record,
                    90,
                    code="REWRITE_GENERATION_COMPLETING",
                    message="正在整理证据判断和修订建议。",
                )
            await self._emit_rewrite_outcome(record, state)

            # 2) result_project 必须先完成（在 hitl2 pause 时投影，结果写 record.result）
            await self._transition(record, BusinessStageCode.RESULT_VALIDATION)
            await self._progress(
                record,
                96,
                code="RESULT_PROJECTION_STARTED",
                message="正在校验修订内容并整理诊断结果。",
            )
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.RESULT_VALIDATION.value,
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
                        "stage_code": BusinessStageCode.RESULT_VALIDATION.value,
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
            result.summary.total_ms = timings_ms["total_ms"]
            result.summary.text_mode_job_count = int(record.input_mode == "text")
            result.summary.text_mode_missing_scheme_metadata_count = int(
                record.input_mode == "text"
                and any(
                    value is None
                    for value in (
                        record.program_context.scheme_name,
                        record.program_context.major_name,
                        record.program_context.enrollment_year,
                        record.program_context.employment_region,
                    )
                )
            )
            result.summary.user_prompt_present_count = int(bool(record.user_prompt))
            # 3) Result 响应体大小闸门
            payload_bytes = result.model_dump_json().encode("utf-8")
            if len(payload_bytes) > _HYPOARGUS_RESULT_MAX_BYTES:
                await self._emit(
                    record,
                    EventType.LOG,
                    {
                        "stage_code": BusinessStageCode.RESULT_VALIDATION.value,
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
            # Persist the final projected response so restart recovery retains
            # its total timing and safe input-mode/user-prompt observability.
            # This internal event is intentionally not emitted on the business
            # WebSocket.
            await self._emit(
                record,
                EventType.RESULT_SNAPSHOT,
                {"result": result.model_dump(mode="json")},
            )
            await self._emit(
                record,
                EventType.LOG,
                {
                    "stage_code": BusinessStageCode.RESULT_VALIDATION.value,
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
                        "pass_diagnosis_count": result.summary.pass_diagnosis_count,
                        "actionable_diagnosis_count": result.summary.actionable_diagnosis_count,
                        "revision_count": len(result.revisions),
                        "response_bytes": len(payload_bytes),
                        **timings_ms,
                    },
                },
            )
            await self._progress(
                record,
                99,
                code="RESULT_VALIDATION_COMPLETED",
                message=(
                    f"已完成{len(result.diagnoses)}条诊断和"
                    f"{len(result.revisions)}条修订建议的整理。"
                ),
                metrics={
                    "paragraph_count": len(result.paragraphs),
                    "diagnosis_count": len(result.diagnoses),
                    "pass_diagnosis_count": result.summary.pass_diagnosis_count,
                    "actionable_diagnosis_count": result.summary.actionable_diagnosis_count,
                    "revision_count": len(result.revisions),
                },
            )
            # 4) V9 在 HITL-2 pause 停止：结果交给 Java 下游继续处理。
            record.status = RevisionJobStatus.RESULT_READY
            await self._complete_current_stage(record)
            await self._emit(
                record,
                EventType.RESULT_READY,
                {
                    "progress": 100,
                    "diagnosis_count": result.summary.diagnosis_count,
                    "pass_diagnosis_count": result.summary.pass_diagnosis_count,
                    "actionable_diagnosis_count": result.summary.actionable_diagnosis_count,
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
        finally:
            pulse_stop.set()
            if pulse_task is not None:
                await asyncio.gather(pulse_task, return_exceptions=True)

    async def aclose(self) -> None:
        tasks = [record.task for record in self._jobs.values() if record.task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


__all__ = [
    "BusinessPipelineEngine",
    "FULL_DOCUMENT_WORKFLOW",
    "JobProgressReporter",
    "LangGraphBusinessEngine",
    "MAX_PDF_BYTES",
    "SINGLE_PARAGRAPH_WORKFLOW",
    "TalentProgramJobService",
]
