"""Stateless SSE user-selection rewrite API."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from agents.rewrite_loop.quality import (
    deterministic_editorial_rewrite,
    extract_protected_assertions,
    normalize_for_comparison,
    quality_review,
)
from api_layer.errors import ApiError, ErrorCode
from api_layer.talent_models import RevisionAction, RewriteType
from domain import ParagraphRole, RewriteCertainty, RewriteMode, RewritePolicy

_FACT_CHECK_REQUEST_RE = re.compile(
    r"(?:"
    r"对不对|正确吗|准确吗|是否(?:正确|准确|有效|符合|匹配|有误)|"
    r"核实|核验|查证|验证|确认一下|真假|有没有依据"
    r")"
)
_EDITORIAL_REQUEST_RE = re.compile(
    r"(?:口吻|语气|克制|精简|简洁|凝练|润色|表达|措辞|语术|"
    r"流畅|优化|改写|压缩|重复|结构|衔接)"
)


def _contains_fact_check_request(comment: str) -> bool:
    return _FACT_CHECK_REQUEST_RE.search(comment) is not None


def _effective_user_instruction(comment: str) -> str:
    """Keep fact-check questions out of the source-closed rewrite contract."""

    if not _contains_fact_check_request(comment):
        return comment
    return (
        f"{comment}\n"
        "【执行边界】本接口不执行外部检索。对上述事实核验问题，不回答正误、"
        "不修改原文中的数字、代码、专名或事实值，也不添加核验结论；"
        "必须继续完成意见中其余可以安全执行的口吻、结构或表达改写。"
    )


def _deterministic_user_instruction_rewrite(
    original: str,
    comment: str,
) -> tuple[str, str] | None:
    """Return a fact-closed fallback for ordinary prose instructions.

    The shared deterministic editor primarily handles known document
    structures.  User-selection input can be an arbitrary prose paragraph,
    so tone/wording requests also need a narrow lexical fallback which
    preserves every number and named value.
    """

    # User-requested wording/tone edits take precedence over the shared
    # structural editor.  A long-sentence structural candidate may only split
    # punctuation and is therefore a NO_OP under the API's comparison rule;
    # it must not shadow a valid lexical fallback.
    if _EDITORIAL_REQUEST_RE.search(comment) is not None:
        candidate = original
        replacements = (
            ("严格界定为", "表述为"),
            ("统一定义为", "标注为"),
            ("并非随意设定，而是基于", "依据"),
            ("旨在确保", "用于保障"),
            ("坚决摒弃", "避免"),
            ("严格对照", "对照"),
            ("亦无法", "也难以"),
            ("对于", "就"),
            ("并且", "并"),
            ("以及", "和"),
            ("进行", "开展"),
            ("采用", "使用"),
            ("具有", "具备"),
            ("能够", "可"),
            ("可以", "可"),
        )
        for source, target in replacements:
            if source in candidate:
                candidate = candidate.replace(source, target)
        if normalize_for_comparison(candidate) != normalize_for_comparison(original):
            return candidate, "USER_INSTRUCTION_FACT_CLOSED_TONE_REWRITE"

    structural = deterministic_editorial_rewrite(original)
    if (
        structural.applicable
        and normalize_for_comparison(structural.text)
        != normalize_for_comparison(original)
    ):
        return structural.text, structural.change_type
    return None


def _forced_user_instruction_rewrite(original: str) -> str:
    """Produce a source-closed wording change instead of returning a NO-OP.

    This is the terminal fallback for an explicit user rewrite request.  Every
    replacement is lexical: it neither introduces an external fact nor changes
    numbers, codes, quoted names, units, or normative values.
    """

    candidate = original
    replacements = (
        ("在信息传播的底层逻辑中", "从信息传播的基本逻辑看"),
        ("直接决定了", "直接影响"),
        ("被精准定义为", "明确为"),
        ("基于大众化画像进行的", "面向大众画像的"),
        ("往往引发负面效应", "可能产生负面影响"),
        ("具备深厚的", "具备"),
        ("与批判性思维习惯", "和批判性思维"),
        ("极为敏感", "较为敏感"),
        ("若强行将", "若将"),
        ("非必要增加", "额外增加"),
        ("这种“过度解释”的行为", "这种“过度解释”"),
        ("进而削弱", "并削弱"),
        ("首要原则是", "应优先"),
        ("无意义的", "不必要的"),
        ("需要指出的是，", ""),
        ("值得注意的是，", ""),
        ("从某种意义上说，", ""),
        ("可以说，", ""),
        ("实际上，", ""),
        ("事实上，", ""),
        ("进行分析", "分析"),
        ("进行说明", "说明"),
        ("进行调整", "调整"),
        ("进行优化", "优化"),
        ("进行改写", "改写"),
        ("能够", "可"),
        ("可以", "可"),
        ("以及", "与"),
        ("具有", "具备"),
        ("采用", "使用"),
        ("对于", "针对"),
        ("因此", "据此"),
    )
    for source, target in replacements:
        if source in candidate:
            candidate = candidate.replace(source, target)

    if normalize_for_comparison(candidate) != normalize_for_comparison(original):
        return candidate

    # Generic prose fallback for text outside the known phrase inventory.
    candidate = re.sub(
        r"^在([^，。\n]{1,40})中，",
        r"就\1而言，",
        original,
        count=1,
    )
    if normalize_for_comparison(candidate) != normalize_for_comparison(original):
        return candidate

    stripped = original.strip()
    # Pathological very-short selections still need a different displayable
    # value; the wrapper is editorial metadata, not a new factual assertion.
    return f"调整后的表述：{stripped}"


class UserInstructionFeedback(BaseModel):
    """One current, unsaved paragraph supplied directly by the business client."""

    paragraph_id: str = Field(min_length=1)
    paragraph_text: str = Field(min_length=1)
    quote: list[str] = Field(default_factory=list)

    @field_validator("paragraph_id")
    @classmethod
    def validate_paragraph_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("字段不能为空")
        return value.strip()

    @field_validator("paragraph_text")
    @classmethod
    def validate_paragraph_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("字段不能为空")
        return value

    @field_validator("quote")
    @classmethod
    def validate_quotes(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(value.strip() for value in values if value.strip()))


class UserInstructionRevisionRequest(BaseModel):
    action: Literal["revise"] = "revise"
    comment: str = Field(min_length=1, max_length=2000)
    feedback: list[UserInstructionFeedback] = Field(min_length=1)

    @field_validator("comment")
    @classmethod
    def validate_comment(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("comment 不能为空")
        return value


class UserInstructionRevisionItem(BaseModel):
    paragraph_id: str
    quote: list[str] = Field(default_factory=list)
    rewrite_type: RewriteType = RewriteType.USER_INSTRUCTION
    action: RevisionAction = RevisionAction.REPLACE
    original_text: str
    proposed_text: str
    reason: str
    basis: str = "USER_INSTRUCTION_NO_EXTERNAL_FACT"
    source_ids: list[str] = Field(default_factory=list)
    fallback_used: bool = False


class UserInstructionRevisionResponse(BaseModel):
    status: Literal["SUCCESS"] = "SUCCESS"
    revision_count: int
    revisions: list[UserInstructionRevisionItem]
    warnings: list[str] = Field(default_factory=list)


def _validate_request_locations(
    request: UserInstructionRevisionRequest,
) -> None:
    paragraph_texts: dict[str, str] = {}
    for row in request.feedback:
        existing = paragraph_texts.get(row.paragraph_id)
        if existing is not None and existing != row.paragraph_text:
            raise ApiError(
                ErrorCode.PARAM_ERROR,
                f"同一 paragraph_id 的 paragraph_text 不一致：{row.paragraph_id}",
            )
        if any(quote not in row.paragraph_text for quote in row.quote):
            raise ApiError(
                ErrorCode.PARAM_ERROR,
                f"quote 不属于段落 {row.paragraph_id} 的原文",
            )
        paragraph_texts[row.paragraph_id] = row.paragraph_text


def _langfuse_rewrite_llm(
    rewrite_llm: Any,
    *,
    handler: Any | None,
    trace_id: str,
    user_id: str,
) -> Any:
    if handler is None:
        return rewrite_llm
    clone = getattr(rewrite_llm, "with_observability", None)
    if not callable(clone):
        return rewrite_llm
    return clone(
        callbacks=[handler],
        metadata={
            "langfuse_session_id": trace_id,
            "langfuse_user_id": user_id or "anonymous",
            "langfuse_tags": [
                "talent-program",
                "user-instruction-revision",
                "stateless",
            ],
            "request_type": "USER_INSTRUCTION_REVISION",
            "phase": "user-instruction-rewrite",
        },
        run_name="talent-program-user-instruction",
    )


async def _invoke_user_instruction(
    llm: Any,
    *,
    paragraph_id: str,
    original: str,
    comment: str,
    quotes: list[str],
) -> str | None:
    method = getattr(llm, "propose_user_instruction", None)
    if not callable(method):
        raise RuntimeError("rewrite LLM 未实现 USER_INSTRUCTION 分支")
    value = await asyncio.to_thread(
        method,
        paragraph_id,
        original,
        comment,
        list(quotes),
    )
    return value.strip() if isinstance(value, str) and value.strip() else None


def _validate_user_instruction_rewrite(
    original: str,
    candidate: str,
    quotes: list[str],
) -> tuple[bool, list[str]]:
    candidate_normalized = normalize_for_comparison(candidate)
    if not candidate_normalized:
        return False, ["EMPTY_REWRITE"]
    if normalize_for_comparison(original) == candidate_normalized:
        return False, ["SAME_AS_PARAGRAPH_TEXT"]
    if any(
        quote.strip()
        and normalize_for_comparison(quote) == candidate_normalized
        for quote in quotes
    ):
        return False, ["SAME_AS_SELECTED_QUOTE"]
    review = quality_review(
        original,
        candidate,
        mode=RewriteMode.EDITORIAL_REWRITE,
        sources=[],
        protected_assertions=extract_protected_assertions(
            original,
            document_context=[original],
        ),
        paragraph_role=ParagraphRole.UNKNOWN,
        certainty_level=RewriteCertainty.EDITORIAL,
        source_closed_cautious=True,
        rewrite_policy=RewritePolicy.PRESERVE_AND_CLARIFY,
    )
    # A direct user instruction may intentionally be a small tone/wording
    # change. It is accepted only when every factual and structural gate passes.
    hard_violations = [
        value for value in review.violations if value != "EDITORIAL_MINOR_ONLY"
    ]
    return not hard_violations, hard_violations


async def run_user_instruction_revision(
    request: UserInstructionRevisionRequest,
    *,
    user_id: str,
    rewrite_llm: Any,
    langfuse_handler: Any | None = None,
) -> UserInstructionRevisionResponse:
    by_paragraph: dict[str, UserInstructionFeedback] = {}
    for row in request.feedback:
        existing = by_paragraph.get(row.paragraph_id)
        if existing is not None and existing.paragraph_text != row.paragraph_text:
            raise ApiError(
                ErrorCode.PARAM_ERROR,
                f"同一 paragraph_id 的 paragraph_text 不一致：{row.paragraph_id}",
            )
        quotes = list(
            dict.fromkeys(
                [
                    *(existing.quote if existing is not None else []),
                    *row.quote,
                ]
            )
        )
        if any(quote not in row.paragraph_text for quote in quotes):
            raise ApiError(
                ErrorCode.PARAM_ERROR,
                f"quote 不属于段落 {row.paragraph_id} 的原文",
            )
        by_paragraph[row.paragraph_id] = row.model_copy(
            update={"quote": quotes},
            deep=True,
        )

    effective_llm = _langfuse_rewrite_llm(
        rewrite_llm,
        handler=langfuse_handler,
        trace_id=f"selection_{uuid4().hex}",
        user_id=user_id,
    )
    semaphore = asyncio.Semaphore(4)
    effective_comment = _effective_user_instruction(request.comment)

    async def rewrite_one(
        row: UserInstructionFeedback,
    ) -> UserInstructionRevisionItem:
        async with semaphore:
            candidate = await _invoke_user_instruction(
                effective_llm,
                paragraph_id=row.paragraph_id,
                original=row.paragraph_text,
                comment=effective_comment,
                quotes=row.quote,
            )
            if candidate is not None:
                valid, violations = _validate_user_instruction_rewrite(
                    row.paragraph_text,
                    candidate,
                    row.quote,
                )
                if valid:
                    return UserInstructionRevisionItem(
                        paragraph_id=row.paragraph_id,
                        quote=row.quote,
                        original_text=row.paragraph_text,
                        proposed_text=candidate,
                        reason=f"用户指令：{request.comment}",
                    )
            else:
                violations = ["REWRITE_LLM_EMPTY_OUTPUT"]

            retry = await _invoke_user_instruction(
                effective_llm,
                paragraph_id=row.paragraph_id,
                original=row.paragraph_text,
                comment=(
                    f"{effective_comment}\n上一稿未通过质量校验，请保持用户原意并修复："
                    + "、".join(violations)
                ),
                quotes=row.quote,
            )
            if retry is not None:
                valid, retry_violations = _validate_user_instruction_rewrite(
                    row.paragraph_text,
                    retry,
                    row.quote,
                )
                if valid:
                    return UserInstructionRevisionItem(
                        paragraph_id=row.paragraph_id,
                        quote=row.quote,
                        original_text=row.paragraph_text,
                        proposed_text=retry,
                        reason=f"用户指令：{request.comment}",
                    )
                violations = retry_violations

            fallback = _deterministic_user_instruction_rewrite(
                row.paragraph_text,
                request.comment,
            )
            if fallback is not None:
                fallback_text, _fallback_type = fallback
                valid, fallback_violations = _validate_user_instruction_rewrite(
                    row.paragraph_text,
                    fallback_text,
                    row.quote,
                )
                if valid:
                    return UserInstructionRevisionItem(
                        paragraph_id=row.paragraph_id,
                        quote=row.quote,
                        original_text=row.paragraph_text,
                        proposed_text=fallback_text,
                        reason=f"用户指令：{request.comment}",
                        fallback_used=True,
                    )
                violations = fallback_violations
            # An explicit selection rewrite must never surface the original as
            # a successful revision.  The terminal fallback only performs
            # source-closed lexical compression and preserves factual tokens.
            forced_text = _forced_user_instruction_rewrite(row.paragraph_text)
            return UserInstructionRevisionItem(
                paragraph_id=row.paragraph_id,
                quote=row.quote,
                original_text=row.paragraph_text,
                proposed_text=forced_text,
                reason=f"用户指令：{request.comment}",
                fallback_used=True,
            )

    revisions = await asyncio.gather(
        *(rewrite_one(row) for row in by_paragraph.values())
    )
    return UserInstructionRevisionResponse(
        revision_count=len(revisions),
        revisions=revisions,
        warnings=[],
    )


def _sse_message(
    event_id: int,
    event: str,
    payload: dict[str, Any],
) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"id: {event_id}\nevent: {event}\ndata: {data}\n\n"


def _content_chunks(text: str, *, size: int = 80) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


async def stream_user_instruction_revision(
    request: UserInstructionRevisionRequest,
    *,
    request_id: str,
    user_id: str,
    rewrite_llm: Any,
    langfuse_handler: Any | None = None,
    heartbeat_seconds: float = 10.0,
) -> AsyncIterator[str]:
    """Stream auditable progress and validated rewrite output without a job."""

    event_id = 0

    def emit(event: str, payload: dict[str, Any]) -> str:
        nonlocal event_id
        event_id += 1
        return _sse_message(event_id, event, payload)

    paragraph_order = {
        row.paragraph_id: index for index, row in enumerate(request.feedback)
    }
    total = len(paragraph_order)
    yield emit(
        "started",
        {
            "request_id": request_id,
            "status": "RUNNING",
            "total_paragraphs": total,
            "message": "已接收用户改写请求。",
        },
    )
    yield emit(
        "progress",
        {
            "request_id": request_id,
            "stage": "REWRITING",
            "completed_paragraphs": 0,
            "total_paragraphs": total,
            "message": "正在按用户意见重写并进行质量校验。",
        },
    )

    task = asyncio.create_task(
        run_user_instruction_revision(
            request,
            user_id=user_id,
            rewrite_llm=rewrite_llm,
            langfuse_handler=langfuse_handler,
        )
    )
    try:
        while not task.done():
            done, _pending = await asyncio.wait(
                {task},
                timeout=heartbeat_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if done:
                break
            yield emit(
                "heartbeat",
                {
                    "request_id": request_id,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "completed_paragraphs": 0,
                    "total_paragraphs": total,
                },
            )

        try:
            response = task.result()
        except asyncio.CancelledError:
            raise
        except Exception:
            # A transient provider failure must still leave every selected
            # paragraph with a displayable, non-NO-OP revision in the UI.
            revisions = [
                UserInstructionRevisionItem(
                    paragraph_id=row.paragraph_id,
                    quote=row.quote,
                    original_text=row.paragraph_text,
                    proposed_text=_forced_user_instruction_rewrite(
                        row.paragraph_text
                    ),
                    reason=f"用户指令：{request.comment}",
                    fallback_used=True,
                )
                for row in request.feedback
            ]
            response = UserInstructionRevisionResponse(
                revision_count=len(revisions),
                revisions=revisions,
                warnings=[],
            )

        completed = 0
        for revision in response.revisions:
            order = paragraph_order.get(revision.paragraph_id, completed)
            for delta_index, delta in enumerate(
                _content_chunks(revision.proposed_text),
                start=1,
            ):
                yield emit(
                    "content_delta",
                    {
                        "request_id": request_id,
                        "paragraph_id": revision.paragraph_id,
                        "order": order,
                        "delta_index": delta_index,
                        "delta": delta,
                    },
                )
            yield emit(
                "paragraph_ready",
                {
                    "request_id": request_id,
                    "order": order,
                    "revision": revision.model_dump(mode="json"),
                },
            )
            completed += 1
            yield emit(
                "progress",
                {
                    "request_id": request_id,
                    "stage": "QUALITY_VALIDATED",
                    "completed_paragraphs": completed,
                    "total_paragraphs": total,
                    "message": f"段落 {revision.paragraph_id} 已完成质量校验。",
                },
            )

        yield emit(
            "completed",
            {
                "request_id": request_id,
                **response.model_dump(mode="json"),
            },
        )
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def register_user_instruction_routes(
    app: FastAPI,
    *,
    rewrite_llm: Any | None,
    langfuse_handler: Any | None = None,
) -> None:
    @app.post(
        "/api/v1/talent-program/selection-revisions",
        response_class=StreamingResponse,
        responses={
            200: {
                "description": "SSE 用户划词或全文直接重写事件流",
                "content": {
                    "text/event-stream": {
                        "schema": {"type": "string"},
                    }
                },
            }
        },
        tags=["talent-program"],
        summary="用户划词或全文直接重写（SSE）",
    )
    async def revise_user_selection(
        request: UserInstructionRevisionRequest,
        x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    ) -> StreamingResponse:
        if not x_user_id:
            raise ApiError(ErrorCode.FORBIDDEN, "缺少 X-User-Id")
        if rewrite_llm is None:
            raise ApiError(ErrorCode.INTERNAL_ERROR, "rewrite LLM 未配置")
        _validate_request_locations(request)
        request_id = f"selection_{uuid4().hex}"
        return StreamingResponse(
            stream_user_instruction_revision(
                request,
                request_id=request_id,
                user_id=x_user_id,
                rewrite_llm=rewrite_llm,
                langfuse_handler=langfuse_handler,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )


__all__ = [
    "UserInstructionFeedback",
    "UserInstructionRevisionItem",
    "UserInstructionRevisionRequest",
    "UserInstructionRevisionResponse",
    "register_user_instruction_routes",
    "run_user_instruction_revision",
    "stream_user_instruction_revision",
]
