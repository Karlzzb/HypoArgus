"""FastAPI 控制面应用（T-04·ADR-0022 / ADR-0024）。

``create_app`` 装配一个 :class:`api_layer.run.RunService`（图驱动 + side metadata）为
FastAPI 应用，挂两个路由：

- ``POST /api/agent/run``：fresh（``query``）与 resume（``human_response``）二态驱动；
- ``GET /api/agent/graph``：复用 T-02 :func:`api_layer.graph_view.build_graph_view`，
  单一源拓扑，HTTP 层不另写。

鉴权 / 所有权（PRD §3.2）：一期信任 Nginx 注入的 ``X-User-Id`` 头；user_id 抽取集中在
依赖 :func:`_user_id`，所有权校验集中在 :meth:`RunService._enforce_ownership`
（控制面层、非散落路由）。``session_id`` 首见登记绑定；已登记不匹配 → ``403 FORBIDDEN``。

错误响应统一：:class:`api_layer.errors.ApiError` → JSON ``{error, message}`` + 映射 HTTP 状态
（:data:`api_layer.errors.ERROR_HTTP_STATUS`）。非 ``ApiError`` 异常 → ``500``。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from fastapi import FastAPI, File, Form, Header, Request, UploadFile, WebSocket, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel

from agents.assembly import MANIFEST
from agents.hitl2.contract import Hitl2GateError
from api_layer.business_events import BusinessWSSenderService
from api_layer.documents import DocumentContent, DocumentSummary, list_documents, read_document
from api_layer.errors import ERROR_HTTP_STATUS, ApiError, ErrorCode
from api_layer.evidence_api import register_evidence_routes
from api_layer.graph_view import (
    GraphView,
    VisibilityConfig,
    build_graph_view,
    load_visibility,
)
from api_layer.paragraph_revision_api import register_paragraph_revision_routes
from api_layer.run import RunRequest, RunResponse, RunService
from api_layer.talent_jobs import (
    MAX_PDF_BYTES,
    MAX_USER_PROMPT_CHARS,
    TalentProgramJobService,
    looks_like_binary_document_text,
    normalize_user_prompt,
)
from api_layer.talent_models import (
    CreateRevisionJobResponse,
    RevisionJobResult,
    RevisionJobStatusResponse,
)
from api_layer.user_instruction_api import register_user_instruction_routes
from api_layer.ws import WSSenderService
from domain import ProgramContext
from infra.bocha_balance import BochaBalanceService

if TYPE_CHECKING:
    from api_layer.ops import OpsService

__all__ = ["GraphResponse", "create_app", "default_documents_dir", "default_visibility_path"]


def default_visibility_path() -> Path:
    """``config/visibility.yaml`` 的仓根相对路径（``src/api_layer`` 上溯两级）。"""

    return Path(__file__).resolve().parents[2] / "config" / "visibility.yaml"


def default_documents_dir() -> Path:
    """``markdown/`` 用户文档库的仓根相对路径（``src/api_layer`` 上溯两级）。

    S1 复用既有真实 LLM 测试夹具库作演示文档源（PRD §7.4）；日后分离用户内容时迁
    ``documents/``，端点改源即可（端点屏蔽路径细节）。
    """

    return Path(__file__).resolve().parents[2] / "markdown"


# --------------------------------------------------------------------------- #
# 响应模型
# --------------------------------------------------------------------------- #


class GraphNodeOut(BaseModel):
    id: str
    label: str
    type: str
    color: str | None = None
    visible: bool
    interrupt: bool


class GraphEdgeOut(BaseModel):
    source: str
    target: str
    cond: str | None = None
    max: int | None = None


class GraphResponse(BaseModel):
    """``GET /api/agent/graph`` 输出（PRD §5.4 形状）：节点 / 边 / 可见性告警。"""

    nodes: list[GraphNodeOut]
    edges: list[GraphEdgeOut]
    warnings: list[str]


@dataclass(frozen=True)
class _AppDeps:
    """装配应用所需依赖（图驱动服务 + WS-sender + 可见性配置路径 + 文档库目录 + 运维服务）。"""

    run_service: RunService
    ws_service: WSSenderService | None
    visibility_path: Path | None
    documents_dir: Path | None
    ops_service: OpsService | None
    talent_service: TalentProgramJobService | None
    talent_ws_service: BusinessWSSenderService | None
    bocha_balance_service: BochaBalanceService | None


def _graph_view_to_response(gv: GraphView) -> GraphResponse:
    return GraphResponse(
        nodes=[
            GraphNodeOut(
                id=n.id,
                label=n.label,
                type=n.type,
                color=n.color,
                visible=n.visible,
                interrupt=n.interrupt,
            )
            for n in gv.nodes
        ],
        edges=[
            GraphEdgeOut(source=e.source, target=e.target, cond=e.cond, max=e.max)
            for e in gv.edges
        ],
        warnings=list(gv.warnings),
    )


# --------------------------------------------------------------------------- #
# 应用工厂
# --------------------------------------------------------------------------- #


def create_app(
    run_service: RunService,
    *,
    ws_service: WSSenderService | None = None,
    visibility_path: Path | None = None,
    documents_dir: Path | None = None,
    ops_service: OpsService | None = None,
    talent_service: TalentProgramJobService | None = None,
    talent_ws_service: BusinessWSSenderService | None = None,
    retrieval_runtime: object | None = None,
    rewrite_llm: object | None = None,
    langfuse_handler: object | None = None,
    bocha_balance_service: BochaBalanceService | None = None,
) -> FastAPI:
    """装配 FastAPI 应用。

    ``run_service`` 已注入 ``Orchestrator``（checkpointer + InterruptHitl*Gate）+
    :class:`SessionCacheBase`；本函数只挂路由 + 错误处理 + user_id 抽取依赖。
    ``ws_service`` 注入则挂 ``/ws/agent/stream`` WS-sender 路由（T-06·ADR-0023：只读尾随
    ``trace_events``，WS 断开不中止 run）；缺省 ``None`` 不挂 WS 路由（T-06 前的离线态）。
    ``visibility_path`` 缺省 ``None`` → 全可见（``VisibilityConfig()``），故 ``hitl1→parse+partition``
    回放边出现（PRD §5.4）；传入路径则按部署 override 隐藏节点（文件缺失 → 全可见，不抛）。
    ``documents_dir`` 缺省 ``None`` → 列仓库根 ``markdown/``（:func:`default_documents_dir`），
    供前端文档选择器（S1·PRD §4.9）；传入路径则改源（日后迁 ``documents/`` 即可）。
    ``ops_service`` 注入则挂 ``GET /health`` + ``GET /metrics``（T-08·PRD §11）；缺省不挂。
    ``langfuse_handler`` 透传给单段落修订链路，使 Evidence Extraction、SearchAgent 和
    Rewrite LLM 与全文接口一样按 ``job_id`` 聚合到 Langfuse session。
    """

    deps = _AppDeps(
        run_service=run_service,
        ws_service=ws_service,
        visibility_path=visibility_path,
        documents_dir=documents_dir,
        ops_service=ops_service,
        talent_service=talent_service,
        talent_ws_service=talent_ws_service,
        bocha_balance_service=bocha_balance_service,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            if deps.bocha_balance_service is not None:
                # Startup never trusts a previous job-level cache entry.
                await deps.bocha_balance_service.preflight(use_cache=False)
            yield
        finally:
            if deps.talent_service is not None:
                await deps.talent_service.aclose()
            if deps.bocha_balance_service is not None:
                await deps.bocha_balance_service.aclose()

    app = FastAPI(title="HypoArgus 控制面", version="1.0.0", lifespan=lifespan)
    app.state.deps = deps

    @app.exception_handler(ApiError)
    async def _api_error_handler(_req: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            status_code=ERROR_HTTP_STATUS.get(exc.code, status.HTTP_500_INTERNAL_SERVER_ERROR),
            content={"error": exc.code.value, "message": exc.message},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        _req: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": ErrorCode.PARAM_ERROR.value, "message": "请求参数不完整或格式错误"},
        )

    @app.exception_handler(Hitl2GateError)
    async def _hitl2_gate_error_handler(_req: Request, exc: Hitl2GateError) -> JSONResponse:
        return JSONResponse(
            status_code=ERROR_HTTP_STATUS[ErrorCode.HITL2_GATE_REJECTED],
            content={
                "error": ErrorCode.HITL2_GATE_REJECTED.value,
                "message": str(exc) or ErrorCode.HITL2_GATE_REJECTED.value,
            },
        )

    @app.get("/api/agent/graph", response_model=GraphResponse)
    async def get_graph() -> GraphResponse:
        """返回图结构（PRD §5.4）：来自 ``build_graph_view``，含 ``hitl1→parse+partition`` 回放边。"""

        vis = (
            load_visibility(deps.visibility_path)
            if deps.visibility_path is not None
            else VisibilityConfig()
        )
        gv = build_graph_view(MANIFEST, vis)
        return _graph_view_to_response(gv)

    @app.get("/api/agent/documents", response_model=list[DocumentSummary])
    async def list_documents_endpoint() -> list[DocumentSummary]:
        """列 ``markdown/*.md`` 供前端选择器（S1·PRD §4.9）：id / 文件名 / 大小 / 首行预览。

        ``documents_dir`` 为 ``None`` 时回退仓根 ``markdown/``（缺失 → 空列表）。
        """

        doc_dir = deps.documents_dir
        if doc_dir is None:
            doc_dir = default_documents_dir()
        return list_documents(doc_dir)

    @app.get("/api/agent/documents/{doc_id}", response_model=DocumentContent)
    async def get_document_endpoint(doc_id: str) -> DocumentContent:
        """按 id 取文档全文（S1·PRD §4.9）；未知 id → ``404 NOT_FOUND``。"""

        doc_dir = deps.documents_dir
        if doc_dir is None:
            doc_dir = default_documents_dir()
        content = read_document(doc_dir, doc_id)
        if content is None:
            raise ApiError(ErrorCode.NOT_FOUND, f"文档不存在：{doc_id}")
        return content

    @app.post("/api/agent/upload", response_model=DocumentSummary)
    async def upload_document(
        file: Annotated[UploadFile, File()],
    ) -> DocumentSummary:
        """上传文档（PDF 自动转 Markdown），存入 ``markdown/`` 后返回摘要。

        支持 ``.pdf`` / ``.md`` / ``.txt``。PDF 经外部 ``/api/parse`` 转 Markdown；
        ``.md`` / ``.txt`` 直接存。存入后出现在 ``GET /api/agent/documents`` 列表中。
        """
        from pathlib import Path as PathSync

        doc_dir = deps.documents_dir
        if doc_dir is None:
            doc_dir = default_documents_dir()
        doc_dir.mkdir(parents=True, exist_ok=True)

        raw = await file.read()
        filename = file.filename or "uploaded.md"
        lower = filename.lower()

        if lower.endswith(".pdf"):
            from infra.doc_parse import parse_pdf_to_markdown

            md_text = parse_pdf_to_markdown(raw, filename=filename).markdown
            save_name = PathSync(filename).stem + ".md"
            save_path = doc_dir / save_name
            save_path.write_text(md_text, encoding="utf-8")
        elif lower.endswith((".md", ".txt")):
            save_path = doc_dir / filename
            save_path.write_bytes(raw)
        else:
            raise ApiError(
                ErrorCode.PARAM_ERROR, f"不支持的文件类型：{filename}（仅 .pdf/.md/.txt）"
            )

        text = save_path.read_text(encoding="utf-8", errors="replace")
        first_line = text.splitlines()[0] if text else ""
        raw_saved = save_path.read_bytes()
        return DocumentSummary(
            id=f"upload_{filename}",
            name=save_path.name,
            size=len(raw_saved),
            preview=first_line,
        )

    @app.post("/api/agent/run", response_model=RunResponse)
    async def post_run(
        request: RunRequest,
        x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    ) -> RunResponse:
        """fresh（``query``）/ resume（``human_response``）二态驱动至终止态或暂停。"""

        return await deps.run_service.run(request, user_id=x_user_id or "")

    @app.websocket("/ws/agent/stream")
    async def ws_stream(websocket: WebSocket) -> None:
        """WS-sender（T-06·ADR-0023）：``?session_id=`` + ``X-User-Id`` 头 → 只读尾随 ``trace_events``。

        ``ws_service`` 未注入（T-06 前离线态）→ 1008 关闭；注入则委托 :meth:`WSSenderService.serve`。
        """

        if deps.ws_service is None:
            await websocket.accept()
            await websocket.close(code=1008)
            return
        session_id = websocket.query_params.get("session_id") or ""
        user_id = websocket.headers.get("x-user-id") or websocket.headers.get("X-User-Id") or ""
        await deps.ws_service.serve(websocket, session_id, user_id)

    if deps.talent_service is not None:
        talent = deps.talent_service

        @app.post(
            "/api/v1/talent-program/revision-jobs",
            status_code=status.HTTP_202_ACCEPTED,
            response_model=CreateRevisionJobResponse,
        )
        async def create_revision_job(
            scheme_name: Annotated[str | None, Form()] = None,
            major_name: Annotated[str | None, Form()] = None,
            enrollment_year: Annotated[int | None, Form()] = None,
            employment_region: Annotated[str | None, Form()] = None,
            file: Annotated[UploadFile | None, File()] = None,
            text: Annotated[str | None, Form()] = None,
            user_prompt: Annotated[
                str | None,
                Form(max_length=MAX_USER_PROMPT_CHARS),
            ] = None,
            x_user_id: str | None = Header(default=None, alias="X-User-Id"),
        ) -> CreateRevisionJobResponse:
            if not x_user_id or not x_user_id.strip():
                raise ApiError(ErrorCode.FORBIDDEN, "缺少 X-User-Id")
            values = {
                "scheme_name": scheme_name.strip() if scheme_name else None,
                "major_name": major_name.strip() if major_name else None,
                "employment_region": (
                    employment_region.strip() if employment_region else None
                ),
            }
            if enrollment_year is not None and not 1900 <= enrollment_year <= 2200:
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "enrollment_year 必须为 1900 至 2200 之间的四位年份",
                )
            normalized_user_prompt = normalize_user_prompt(user_prompt)

            has_file = file is not None
            has_text = bool(text and text.strip())
            if has_file and has_text:
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "file 与 text 不能同时传；请只保留一种输入方式",
                )
            if not has_file and not has_text:
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "未收到 file 或 text；文件模式请确认 multipart/form-data 中已启用并实际发送 file",
                )
            if has_file and (
                not all(values.values()) or enrollment_year is None
            ):
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "file 模式必须同时提供 scheme_name、major_name、"
                    "enrollment_year、employment_region",
                )

            file_bytes = b""
            file_kind = ""
            filename = ""
            markdown = ""
            if has_file:
                assert file is not None
                raw = await file.read(MAX_PDF_BYTES + 1)
                if not raw:
                    raise ApiError(ErrorCode.FILE_EMPTY, "上传文件为空")
                if len(raw) > MAX_PDF_BYTES:
                    raise ApiError(ErrorCode.FILE_TOO_LARGE, "文件超过 50MB")
                filename = file.filename or "upload"
                ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
                if ext == "pdf":
                    if b"%PDF-" not in raw[:1024]:
                        raise ApiError(ErrorCode.UNSUPPORTED_FILE_TYPE, "非有效 PDF 文件")
                    file_kind = "pdf"
                elif ext == "docx":
                    file_kind = "docx"
                else:
                    raise ApiError(ErrorCode.UNSUPPORTED_FILE_TYPE, "file 仅支持 .pdf / .docx")
                file_bytes = raw
            else:
                assert text is not None
                markdown = text.strip()
                if looks_like_binary_document_text(markdown):
                    raise ApiError(
                        ErrorCode.UNSUPPORTED_FILE_TYPE,
                        "text 只能传 Markdown/纯文本，检测到 ZIP/DOCX 二进制内容",
                    )

            if deps.bocha_balance_service is not None:
                await deps.bocha_balance_service.preflight()

            return await talent.create_job(
                user_id=x_user_id,
                filename=filename,
                program_context=ProgramContext(
                    scheme_name=values["scheme_name"],
                    major_name=values["major_name"],
                    enrollment_year=enrollment_year,
                    employment_region=values["employment_region"],
                ),
                file_bytes=file_bytes,
                file_kind=file_kind,
                markdown=markdown,
                user_prompt=normalized_user_prompt,
            )

        @app.get(
            "/api/v1/talent-program/revision-jobs/{job_id}",
            response_model=RevisionJobStatusResponse,
        )
        async def get_revision_job(
            job_id: str,
            x_user_id: str | None = Header(default=None, alias="X-User-Id"),
        ) -> RevisionJobStatusResponse:
            return await talent.status(job_id, x_user_id or "")

        @app.get(
            "/api/v1/talent-program/revision-jobs/{job_id}/result",
            response_model=RevisionJobResult,
        )
        async def get_revision_result(
            job_id: str,
            x_user_id: str | None = Header(default=None, alias="X-User-Id"),
        ) -> RevisionJobResult:
            return await talent.result(job_id, x_user_id or "")

    @app.websocket("/ws/v1/talent-program/revision-jobs/{job_id}")
    async def talent_program_ws(websocket: WebSocket, job_id: str) -> None:
        if deps.talent_ws_service is None:
            await websocket.accept()
            await websocket.close(code=1008)
            return
        user_id = websocket.headers.get("x-user-id") or ""
        await deps.talent_ws_service.serve(websocket, job_id, user_id)

    # T-08·PRD §11：运维端点（/health + /metrics）。未注入 ``ops_service`` 则不挂。
    if deps.ops_service is not None:
        ops = deps.ops_service

        @app.get("/health")
        async def get_health() -> JSONResponse:
            """``{db, active_sessions, active_locks, ws_connections}``（PRD §11）。"""

            return JSONResponse(await ops.health())

        @app.get("/metrics")
        async def get_metrics() -> PlainTextResponse:
            """Prometheus 文本（PRD §11.1 全量指标）。"""

            return PlainTextResponse(
                await ops.metrics_text(), media_type="text/plain; version=0.0.4"
            )

    # 段落论据提取（evidence_extraction）HTTP 接口——独立于 talent/ops service，
    # 自带 chat_model（build_node_chat_model("EVIDENCE_EXTRACTION")），始终挂载
    register_evidence_routes(app)
    register_paragraph_revision_routes(
        app,
        talent_service=deps.talent_service,
        retrieval_runtime=retrieval_runtime,
        rewrite_llm=rewrite_llm,
        langfuse_handler=langfuse_handler,
        bocha_balance_service=deps.bocha_balance_service,
    )
    register_user_instruction_routes(
        app,
        rewrite_llm=rewrite_llm,
        langfuse_handler=langfuse_handler,
    )

    return app
