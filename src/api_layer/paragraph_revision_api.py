"""Single-paragraph revision API backed by the shared ReAct SearchAgent."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Header, Request, status
from pydantic import BaseModel, Field

from agents.judgment import apply_single_evidence_decision
from agents.retrieval import (
    build_single_search_agent_payload,
    map_citations,
    map_decisions,
)
from agents.rewrite_loop import propose_single_paragraph_rewrite
from api_layer.errors import ApiError, ErrorCode
from api_layer.evidence_api import _get_chat
from api_layer.result_projector import (
    _complete_user_facing_text,
    _fallback_pass_diagnosis,
    _normalized_rewrite_text,
    _public_diagnosis_content,
    _revision_basis,
    _revision_reason,
    align_revision_pairs,
)
from api_layer.talent_jobs import (
    MAX_USER_PROMPT_CHARS,
    JobProgressReporter,
    TalentProgramJobService,
    normalize_user_prompt,
)
from api_layer.talent_models import (
    BusinessStageCode,
    CreateRevisionJobResponse,
    DiagnosisItem,
    DiagnosisStatus,
    DiagnosisTag,
    EvidenceSource,
    FindingType,
    ParagraphType,
    ResultParagraph,
    ResultSummary,
    ResultWarning,
    RevisionAction,
    RevisionJobResult,
    RevisionJobStatus,
    RevisionSuggestion,
    RewriteType,
)
from domain import DEFAULT_QUERY_TIME_RANGE, ParagraphRecord, ProgramContext, SessionContext
from infra.bocha_balance import BochaBalanceService
from infra.retrieval import Source

_SINGLE_PARAGRAPH_MULTIPART_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["paragraph_id", "paragraph_text"],
                    "properties": {
                        "request_id": {"type": "string"},
                        "document_id": {
                            "type": "string",
                            "default": "single-paragraph",
                        },
                        "paragraph_id": {"type": "string", "minLength": 1},
                        "paragraph_text": {"type": "string", "minLength": 1},
                        "original_items": {
                            "type": "string",
                            "description": "JSON array string containing evidence objects",
                        },
                        "scheme_name": {"type": "string"},
                        "major_name": {"type": "string"},
                        "enrollment_year": {
                            "type": "integer",
                            "minimum": 1900,
                            "maximum": 2200,
                        },
                        "employment_region": {"type": "string"},
                        "user_prompt": {
                            "type": "string",
                            "maxLength": MAX_USER_PROMPT_CHARS,
                            "description": "Optional high-level revision instruction",
                        },
                        "keep_original_if_no_issue": {
                            "type": "boolean",
                            "default": False,
                        },
                    },
                }
            }
        },
    }
}


class SingleParagraphRevisionRequest(BaseModel):
    request_id: str | None = None
    document_id: str = "single-paragraph"
    paragraph_id: str = Field(min_length=1)
    paragraph_text: str = Field(min_length=1)
    # When omitted, the colleague's extraction prompt is called first.
    original_items: list[dict[str, Any]] = Field(default_factory=list)
    scheme: ProgramContext | None = None
    user_prompt: str = ""
    # Explicit opt-out for callers that only want diagnosis.  The default API
    # contract is revision-oriented and therefore returns one revised version.
    keep_original_if_no_issue: bool = False


def _source_dto(source: Source) -> EvidenceSource:
    return EvidenceSource(
        source_id=source.source_id,
        source_type=source.kind.value,
        admission_status=source.admission_status,
        title=source.title,
        url=source.locator if source.locator and "://" not in source.locator else source.locator,
        snippet=source.snippet,
    )


def _status_for_verdict(verdict: str) -> DiagnosisStatus:
    verdict = verdict.upper()
    if verdict == "SUPPORTED":
        return DiagnosisStatus.PASS
    if verdict == "INCONCLUSIVE":
        return DiagnosisStatus.OPTIMIZE
    return DiagnosisStatus.FIX


def _finding_for_verdict(verdict: str) -> FindingType:
    verdict = verdict.upper()
    if verdict == "SUPPORTED":
        return FindingType.STRENGTH
    if verdict == "INCONCLUSIVE":
        return FindingType.OPTIMIZATION
    return FindingType.PROBLEM


def _status_name(status: DiagnosisStatus) -> str:
    return {
        DiagnosisStatus.PASS: "通过",
        DiagnosisStatus.OPTIMIZE: "优化",
        DiagnosisStatus.FIX: "修正",
    }[status]


def _langfuse_config(
    handler: Any | None,
    *,
    job_id: str,
    user_id: str,
    phase: str,
) -> dict[str, Any]:
    """Build one direct-call RunnableConfig for the paragraph API.

    The paragraph flow does not enter the full-document LangGraph, so callback
    propagation has to be explicit for Evidence Extraction and SearchAgent.
    All phases share ``job_id`` as Langfuse session id and are grouped together
    in the Langfuse UI.
    """

    if handler is None:
        return {}
    return {
        "callbacks": [handler],
        "run_name": f"talent-program-paragraph-{phase}",
        "metadata": {
            "langfuse_session_id": job_id,
            "langfuse_user_id": user_id or "anonymous",
            "langfuse_tags": [
                "talent-program",
                "single-paragraph-revision",
                phase,
            ],
            "job_id": job_id,
            "job_type": "SINGLE_PARAGRAPH_REVISION",
            "workflow_code": "SINGLE_PARAGRAPH_REVISION_V2",
            "phase": phase,
        },
    }


async def run_single_paragraph_revision(
    req: SingleParagraphRevisionRequest,
    *,
    user_id: str,
    retrieval_runtime: Any,
    rewrite_llm: Any | None,
    progress_reporter: JobProgressReporter | None = None,
    langfuse_handler: Any | None = None,
) -> RevisionJobResult:
    request_id = req.request_id or f"single_{uuid4().hex}"
    item_rows = list(req.original_items)
    extraction_warnings: list[ResultWarning] = []
    if progress_reporter is not None:
        await progress_reporter.start_stage(
            BusinessStageCode.CLAIM_EXTRACTION,
            progress=11,
            code="CLAIM_EXTRACTION_STARTED",
            message="正在提取段落中的关键表述。",
        )
    if not item_rows:
        from agents.evidence_extraction import extract_paragraph_evidence

        extracted = await extract_paragraph_evidence(
            req.paragraph_id,
            req.paragraph_text,
            _get_chat(),
            config=_langfuse_config(
                langfuse_handler,
                job_id=request_id,
                user_id=user_id,
                phase="evidence-extraction",
            ),
        )
        item_rows = [
            {
                "item_id": item.evidence_id,
                "content": item.content,
                "source_anchor": item.source_anchor,
            }
            for item in extracted
        ]
        if not item_rows:
            extraction_warnings.append(
                ResultWarning(
                    code="NO_ORIGINAL_EVIDENCE",
                    message="单段落未抽取到可核验的原文论据。",
                    paragraph_ids=[req.paragraph_id],
                )
            )
    if progress_reporter is not None:
        await progress_reporter.progress(
            20,
            code="CLAIM_EXTRACTION_COMPLETED",
            message=(
                f"已提取{len(item_rows)}项待核验内容。"
                if item_rows
                else "未提取到可核验内容，将按原文进行保守分析。"
            ),
            metrics={"item_count": len(item_rows)},
        )

    output = None
    citations_by_item: dict[str, list[Source]] = {}
    raw_decisions: dict[str, Any] = {}
    if progress_reporter is not None:
        await progress_reporter.start_stage(
            BusinessStageCode.SOURCE_RETRIEVAL,
            progress=25,
            code="SOURCE_RETRIEVAL_STARTED",
            message=(
                f"正在检索{len(item_rows)}项内容的相关资料。"
                if item_rows
                else "当前没有可检索的核验项，正在继续整理分析结果。"
            ),
            metrics={"item_count": len(item_rows)},
        )
    if item_rows:
        payload = build_single_search_agent_payload(
            request_id=request_id,
            document_id=req.document_id,
            paragraph_id=req.paragraph_id,
            paragraph_text=req.paragraph_text,
            original_items=item_rows,
            user_id=user_id,
        )
        try:
            raw_output = await retrieval_runtime.ainvoke(
                payload,
                config=_langfuse_config(
                    langfuse_handler,
                    job_id=request_id,
                    user_id=user_id,
                    phase="source-retrieval",
                ),
            )
        except TypeError as exc:
            # Preserve compatibility with lightweight/offline runtimes whose
            # historical ``ainvoke`` seam accepted only the payload.
            if "config" not in str(exc):
                raise
            raw_output = await retrieval_runtime.ainvoke(payload)
        from search_agent.evidence_retrieval.public_contracts import SearchAgentOutputState

        output = SearchAgentOutputState.model_validate(raw_output)
        citations_by_item = map_citations(output)
        raw_decisions = map_decisions(output)
    if progress_reporter is not None:
        await progress_reporter.progress(
            60,
            code="SOURCE_RETRIEVAL_COMPLETED",
            message=(
                f"资料检索完成，已获得{sum(len(rows) for rows in citations_by_item.values())}条可映射来源。"
                if item_rows
                else "无需执行外部资料检索。"
            ),
            metrics={
                "item_count": len(item_rows),
                "task_result_count": len(raw_decisions),
                "source_count": sum(len(rows) for rows in citations_by_item.values()),
            },
        )

    if progress_reporter is not None:
        await progress_reporter.start_stage(
            BusinessStageCode.EVIDENCE_JUDGMENT,
            progress=66,
            code="EVIDENCE_JUDGMENT_STARTED",
            message="正在核对资料与段落表述是否一致。",
        )
    decisions = {
        item_id: apply_single_evidence_decision(
            decision,
            citations_by_item.get(item_id, []),
        )
        for item_id, decision in raw_decisions.items()
    }
    all_sources: dict[str, Source] = {
        source.source_id: source
        for sources in citations_by_item.values()
        for source in sources
    }
    if progress_reporter is not None:
        await progress_reporter.progress(
            76,
            code="EVIDENCE_JUDGMENT_COMPLETED",
            message=f"已完成{len(decisions)}项证据判断。",
            metrics={
                "decision_count": len(decisions),
                "unique_source_count": len(all_sources),
            },
        )

    if progress_reporter is not None:
        await progress_reporter.start_stage(
            BusinessStageCode.PARAGRAPH_REWRITE,
            progress=82,
            code="PARAGRAPH_REWRITE_STARTED",
            message="正在根据核验结果生成段落修订建议。",
        )
    rewrite = None
    effective_rewrite_llm = rewrite_llm
    if langfuse_handler is not None and rewrite_llm is not None:
        with_observability = getattr(rewrite_llm, "with_observability", None)
        if callable(with_observability):
            rewrite_config = _langfuse_config(
                langfuse_handler,
                job_id=request_id,
                user_id=user_id,
                phase="paragraph-rewrite",
            )
            effective_rewrite_llm = with_observability(
                callbacks=list(rewrite_config.get("callbacks") or []),
                metadata=dict(rewrite_config.get("metadata") or {}),
                run_name=str(rewrite_config.get("run_name") or ""),
            )
    if effective_rewrite_llm is not None:
        rewrite = await asyncio.to_thread(
            propose_single_paragraph_rewrite,
            paragraph_id=req.paragraph_id,
            original_content=req.paragraph_text,
            citations=list(all_sources.values()),
            decisions=list(decisions.values()),
            session_context=SessionContext(
                session_id=request_id,
                user_id=user_id,
                current_time=datetime.now(),
                user_prompt=req.user_prompt,
                program_context=req.scheme,
            ),
            query_time_range=DEFAULT_QUERY_TIME_RANGE,
            llm=effective_rewrite_llm,
            explicit_revision_request=not req.keep_original_if_no_issue,
        )
    if progress_reporter is not None:
        generated_count = len(rewrite.proposed_rewrites) if rewrite is not None else 0
        await progress_reporter.progress(
            92,
            code="PARAGRAPH_REWRITE_COMPLETED",
            message=(
                "段落修订建议已生成。"
                if generated_count
                else "段落分析完成，当前未生成可用的自动修订文本。"
            ),
            metrics={"generated_rewrite_count": generated_count},
        )

    diagnosis_rows: list[DiagnosisItem] = []
    def public_text(value: object, limit: int) -> str:
        text, _, _ = _complete_user_facing_text(value, limit)
        return text
    for index, decision in enumerate(decisions.values()):
        verdict = decision.effective_verdict.value
        diagnosis_status = _status_for_verdict(verdict)
        diagnosis_rows.append(
            DiagnosisItem(
                diagnosis_id=f"{request_id}:diagnosis:{index + 1}",
                paragraph_id=req.paragraph_id,
                argument_id=decision.item_id,
                target_text=decision.target_text,
                finding_type=_finding_for_verdict(verdict),
                tag=DiagnosisTag(code=f"EVIDENCE_{verdict}", name="证据判断"),
                status=diagnosis_status,
                status_name=_status_name(diagnosis_status),
                title=public_text("原文论据核验", 40).rstrip("。"),
                content=public_text(
                    _public_diagnosis_content(
                        decision,
                        decision.target_text,
                        decision.target_text,
                    ),
                    280,
                ),
                effective_verdict=verdict,
                confidence=decision.confidence,
                source_ids=list(decision.citation_ids),
            )
        )

    proposed = dict(rewrite.proposed_rewrites) if rewrite is not None else {}
    revisions = []
    reason_fallback = False
    basis_fallback = False
    if (
        req.paragraph_id in proposed
        and _normalized_rewrite_text(req.paragraph_text)
        != _normalized_rewrite_text(proposed[req.paragraph_id])
    ):
        metadata = rewrite.rewrite_metadata.get(req.paragraph_id) if rewrite else None
        source_ids = list(metadata.source_ids) if metadata is not None else []
        rewrite_type = (
            RewriteType(metadata.rewrite_type)
            if metadata is not None
            else RewriteType.SAFE_EDITORIAL
        )
        paragraph_record = ParagraphRecord(
            paragraph_id=req.paragraph_id,
            original_content=req.paragraph_text,
        )
        revision_reason, reason_fallback = _revision_reason(
            metadata,
            None,
            req.paragraph_text,
            proposed[req.paragraph_id],
        )
        revision_basis, basis_fallback = _revision_basis(
            metadata=metadata,
            judgment=None,
            rewrite_type=rewrite_type,
            paragraph=paragraph_record,
            source_ids=source_ids,
            source_by_id=all_sources,
            structured_result_ids=[],
            structured_by_id={},
        )
        revisions.append(
            RevisionSuggestion(
                revision_id=f"{request_id}:revision:1",
                paragraph_id=req.paragraph_id,
                rewrite_type=rewrite_type,
                action=RevisionAction.REPLACE,
                target=req.paragraph_text,
                original_text=req.paragraph_text,
                proposed_text=proposed[req.paragraph_id],
                reason=public_text(revision_reason, 180),
                basis=public_text(revision_basis, 240),
                source_ids=source_ids,
            )
        )

    if not diagnosis_rows:
        paragraph_record = ParagraphRecord(
            paragraph_id=req.paragraph_id,
            original_content=req.paragraph_text,
        )
        if revisions:
            revision = revisions[0]
            diagnosis_status = DiagnosisStatus.OPTIMIZE
            diagnosis_title = "明确问题并优化段落"
            diagnosis_content = (
                f"原文当前表述为“{req.paragraph_text[:100]}”。"
                f"修订依据具体说明“{revision.basis}”；实际采用“{revision.reason}”所述方式完成调整，"
                "并保留原文未受影响的主体、数值、范围和规范强度。"
            )
        else:
            diagnosis_status = DiagnosisStatus.PASS
            diagnosis_title, diagnosis_content = _fallback_pass_diagnosis(
                paragraph_record
            )
        diagnosis_rows.append(
            DiagnosisItem(
                diagnosis_id=f"{request_id}:diagnosis:1",
                paragraph_id=req.paragraph_id,
                argument_id=None,
                diagnosis_origin="PARAGRAPH_JUDGMENT",
                target_text=req.paragraph_text,
                finding_type=(
                    FindingType.STRENGTH
                    if diagnosis_status is DiagnosisStatus.PASS
                    else FindingType.OPTIMIZATION
                ),
                tag=DiagnosisTag(
                    code=(
                        "CONTENT_STRENGTH"
                        if diagnosis_status is DiagnosisStatus.PASS
                        else "PARAGRAPH_STRUCTURE"
                    ),
                    name=(
                        "内容良好"
                        if diagnosis_status is DiagnosisStatus.PASS
                        else "结构优化"
                    ),
                ),
                status=diagnosis_status,
                status_name=_status_name(diagnosis_status),
                title=public_text(diagnosis_title, 40).rstrip("。"),
                content=public_text(diagnosis_content, 280),
                effective_verdict=(
                    "SUPPORTED"
                    if diagnosis_status is DiagnosisStatus.PASS
                    else "INCONCLUSIVE"
                ),
                confidence=0.72,
                revision_id=(revisions[0].revision_id if revisions else None),
            )
        )

    paragraph_status = (
        DiagnosisStatus.FIX
        if any(row.status is DiagnosisStatus.FIX for row in diagnosis_rows)
        else DiagnosisStatus.OPTIMIZE
        if any(row.status is DiagnosisStatus.OPTIMIZE for row in diagnosis_rows)
        else DiagnosisStatus.PASS
    )

    warnings = extraction_warnings + [
        ResultWarning(
            code=warning.code,
            message=warning.message,
            paragraph_ids=[req.paragraph_id],
        )
        for warning in (output.warnings if output is not None else [])
    ]
    scheme = req.scheme or ProgramContext()
    result = RevisionJobResult(
        job_id=request_id,
        status=RevisionJobStatus.RESULT_READY,
        scheme=scheme,
        diagnosed_at=datetime.now(tz=UTC),
        summary=ResultSummary(
            paragraph_count=1,
            diagnosis_count=len(diagnosis_rows),
            pass_diagnosis_count=sum(
                row.status is DiagnosisStatus.PASS for row in diagnosis_rows
            ),
            actionable_diagnosis_count=sum(
                row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
                for row in diagnosis_rows
            ),
            affected_paragraph_count=int(
                any(
                    row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
                    for row in diagnosis_rows
                )
            ),
            revision_count=len(revisions),
            warning_count=len(warnings),
            generic_revision_reason_fallback_count=int(reason_fallback),
            generic_revision_basis_fallback_count=int(basis_fallback),
        ),
        paragraphs=[
            ResultParagraph(
                paragraph_id=req.paragraph_id,
                order=0,
                paragraph_type=ParagraphType.PARAGRAPH,
                original_content=req.paragraph_text,
                status=paragraph_status,
                diagnosis_ids=[row.diagnosis_id for row in diagnosis_rows],
                revision_id=revisions[0].revision_id if revisions else None,
                proposed_content=revisions[0].proposed_text if revisions else None,
            )
        ],
        diagnoses=diagnosis_rows,
        revisions=revisions,
        sources=[_source_dto(source) for source in all_sources.values()],
        warnings=warnings,
    )
    return align_revision_pairs(result)


def register_paragraph_revision_routes(
    app: FastAPI,
    *,
    talent_service: TalentProgramJobService | None,
    retrieval_runtime: Any | None,
    rewrite_llm: Any | None,
    langfuse_handler: Any | None = None,
    bocha_balance_service: BochaBalanceService | None = None,
) -> None:
    @app.post(
        "/api/v1/talent-program/paragraph-revisions",
        status_code=status.HTTP_202_ACCEPTED,
        response_model=CreateRevisionJobResponse,
        tags=["talent-program"],
        summary="单段落修订（Evidence Extraction + react_search_agent）",
        openapi_extra=_SINGLE_PARAGRAPH_MULTIPART_SCHEMA,
    )
    async def revise_paragraph(
        request: Request,
        x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    ) -> CreateRevisionJobResponse:
        if not x_user_id:
            raise ApiError(ErrorCode.FORBIDDEN, "缺少 X-User-Id")
        if talent_service is None:
            raise ApiError(ErrorCode.INTERNAL_ERROR, "revision job service 未配置")
        if retrieval_runtime is None:
            raise ApiError(ErrorCode.INTERNAL_ERROR, "react_search_agent runtime 未配置")
        content_type = request.headers.get("content-type", "").lower()
        if not content_type.startswith("multipart/form-data"):
            raise ApiError(
                ErrorCode.PARAM_ERROR,
                "Content-Type 必须为 multipart/form-data",
            )
        form = await request.form()

        def form_text(
            name: str,
            *,
            required: bool = False,
            preserve_whitespace: bool = False,
        ) -> str | None:
            value = form.get(name)
            if value is None:
                if required:
                    raise ApiError(ErrorCode.PARAM_ERROR, f"缺少 {name}")
                return None
            if not isinstance(value, str):
                raise ApiError(ErrorCode.PARAM_ERROR, f"{name} 必须是文本字段")
            value = value.strip()
            if required and not value:
                raise ApiError(ErrorCode.PARAM_ERROR, f"{name} 不能为空")
            if preserve_whitespace:
                original_value = form.get(name)
                assert isinstance(original_value, str)
                return original_value if original_value.strip() else None
            return value or None

        paragraph_id = form_text("paragraph_id", required=True)
        paragraph_text = form_text(
            "paragraph_text",
            required=True,
            preserve_whitespace=True,
        )
        assert paragraph_id is not None
        assert paragraph_text is not None
        document_id = form_text("document_id") or "single-paragraph"
        request_id = form_text("request_id")
        original_items = form_text("original_items")
        user_prompt = normalize_user_prompt(form_text("user_prompt"))
        scheme_name = form_text("scheme_name")
        major_name = form_text("major_name")
        employment_region = form_text("employment_region")
        enrollment_year_text = form_text("enrollment_year")
        enrollment_year: int | None = None
        if enrollment_year_text is not None:
            try:
                enrollment_year = int(enrollment_year_text)
            except ValueError:
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "enrollment_year 必须是整数",
                ) from None
            if enrollment_year < 1900 or enrollment_year > 2200:
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "enrollment_year 必须在 1900 至 2200 之间",
                )
        keep_original_text = (form_text("keep_original_if_no_issue") or "false").lower()
        if keep_original_text in {"true", "1", "yes", "on"}:
            keep_original_if_no_issue = True
        elif keep_original_text in {"false", "0", "no", "off"}:
            keep_original_if_no_issue = False
        else:
            raise ApiError(
                ErrorCode.PARAM_ERROR,
                "keep_original_if_no_issue 必须是布尔值",
            )

        item_rows: list[dict[str, Any]] = []
        if original_items and original_items.strip():
            try:
                parsed_items = json.loads(original_items)
            except json.JSONDecodeError:
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "original_items 必须是合法的 JSON 数组字符串",
                ) from None
            if not isinstance(parsed_items, list) or not all(
                isinstance(item, dict) for item in parsed_items
            ):
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "original_items 必须是由对象组成的 JSON 数组",
                )
            normalized_items: list[dict[str, Any]] = []
            for index, item in enumerate(parsed_items, start=1):
                item_id = item.get("item_id") or item.get("evidence_id")
                content = item.get("content")
                source_anchor = item.get("source_anchor")
                if not isinstance(item_id, str) or not item_id.strip():
                    raise ApiError(
                        ErrorCode.PARAM_ERROR,
                        f"original_items[{index}] 必须提供非空 item_id 或 evidence_id",
                    )
                if not isinstance(content, str) or not content.strip():
                    raise ApiError(
                        ErrorCode.PARAM_ERROR,
                        f"original_items[{index}].content 必须是非空字符串",
                    )
                if source_anchor is not None and not isinstance(source_anchor, str):
                    raise ApiError(
                        ErrorCode.PARAM_ERROR,
                        f"original_items[{index}].source_anchor 必须是字符串",
                    )
                normalized_items.append(
                    {
                        "item_id": item_id.strip(),
                        "content": content.strip(),
                        "source_anchor": (source_anchor.strip() if source_anchor else None),
                    }
                )
            item_rows = normalized_items

        scheme_fields = (scheme_name, major_name, enrollment_year, employment_region)
        if any(value is not None for value in scheme_fields):
            if (
                not scheme_name
                or not scheme_name.strip()
                or not major_name
                or not major_name.strip()
                or enrollment_year is None
                or not employment_region
                or not employment_region.strip()
            ):
                raise ApiError(
                    ErrorCode.PARAM_ERROR,
                    "scheme_name、major_name、enrollment_year、employment_region 必须同时提供",
                )
            scheme = ProgramContext(
                scheme_name=scheme_name.strip(),
                major_name=major_name.strip(),
                enrollment_year=enrollment_year,
                employment_region=employment_region.strip(),
            )
        else:
            scheme = ProgramContext()

        req = SingleParagraphRevisionRequest(
            request_id=request_id,
            document_id=document_id,
            paragraph_id=paragraph_id,
            paragraph_text=paragraph_text,
            original_items=item_rows,
            scheme=scheme,
            user_prompt=user_prompt,
            keep_original_if_no_issue=keep_original_if_no_issue,
        )

        async def runner(
            job_id: str,
            progress_reporter: JobProgressReporter,
        ) -> RevisionJobResult:
            effective_request = req.model_copy(
                update={"request_id": job_id, "scheme": scheme},
                deep=True,
            )
            return await run_single_paragraph_revision(
                effective_request,
                user_id=x_user_id,
                retrieval_runtime=retrieval_runtime,
                rewrite_llm=rewrite_llm,
                progress_reporter=progress_reporter,
                langfuse_handler=langfuse_handler,
            )

        if bocha_balance_service is not None:
            await bocha_balance_service.preflight()

        return await talent_service.create_result_job(
            user_id=x_user_id,
            program_context=scheme,
            runner=runner,
            filename=f"paragraph:{req.document_id}:{req.paragraph_id}",
            user_prompt=user_prompt,
        )


__all__ = [
    "SingleParagraphRevisionRequest",
    "register_paragraph_revision_routes",
    "run_single_paragraph_revision",
]
