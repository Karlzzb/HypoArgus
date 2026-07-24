"""段落论据提取 HTTP 接口（evidence_extraction service）。

POST /api/v1/talent-program/evidence-extraction
  入参：paragraphs[{paragraph_id, text}] + options{max_concurrency}
  出参：evidence[EvidenceItem] + total + by_paragraph + warnings

容错：个别段 LLM 失败不返 5xx，该段计 0 + warnings 列出，整体仍 200。
LLM 经 build_node_chat_model("EVIDENCE_EXTRACTION")（.env 设
EVIDENCE_EXTRACTION_LLM_MODEL 可覆盖，缺省回退主智能体 DASHSCOPE_*），模块级缓存。
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from agents.evidence_extraction import EvidenceItem, dedup_evidence, extract_paragraph_evidence
from domain import ArgumentStatus  # noqa: F401  供 response_model 序列化

__all__ = ["register_evidence_routes"]

logger = logging.getLogger(__name__)

_MAX_SEGMENTS = 200
_MAX_SEGMENT_CHARS = 8192
_DEFAULT_CONCURRENCY = 4


class ParagraphInput(BaseModel):
    paragraph_id: str = Field(description="段落 canonical id，如 1.1 / 23")
    text: str = Field(description="该段原文（整段 original_content）")


class EvidenceOptions(BaseModel):
    max_concurrency: int = Field(default=_DEFAULT_CONCURRENCY, ge=1, le=16)


class EvidenceExtractionRequest(BaseModel):
    paragraphs: list[ParagraphInput] = Field(default_factory=list)
    options: EvidenceOptions = Field(default_factory=EvidenceOptions)


class EvidenceWarning(BaseModel):
    paragraph_id: str
    reason: str


class EvidenceExtractionResponse(BaseModel):
    evidence: list[EvidenceItem]
    total: int
    by_paragraph: dict[str, int]
    warnings: list[EvidenceWarning] = Field(default_factory=list)


# 模块级缓存 chat_model（build 一次复用，省冷启）
_CHAT: Any = None


def _get_chat() -> Any:
    global _CHAT
    if _CHAT is None:
        from infra.llm_provider import build_node_chat_model

        _CHAT = build_node_chat_model("EVIDENCE_EXTRACTION")
    return _CHAT


async def _extract_tolerant(
    paragraphs: list[ParagraphInput], max_concurrency: int
) -> tuple[list[EvidenceItem], list[EvidenceWarning]]:
    """并发提取，个别段失败计 0 + warning，不抛。"""

    sem = asyncio.Semaphore(max_concurrency)
    chat = _get_chat()

    async def _one(p: ParagraphInput) -> tuple[str, Any]:
        async with sem:
            try:
                items = await extract_paragraph_evidence(p.paragraph_id, p.text, chat)
                return ("ok", items)
            except Exception as exc:  # noqa: BLE001 — 个别段失败不阻塞整体
                logger.warning(
                    "evidence_extraction[%s] failed: %s: %s",
                    p.paragraph_id,
                    type(exc).__name__,
                    exc,
                )
                return ("warn", EvidenceWarning(paragraph_id=p.paragraph_id, reason=type(exc).__name__))

    raw = await asyncio.gather(*(_one(p) for p in paragraphs))
    items: list[EvidenceItem] = []
    warnings: list[EvidenceWarning] = []
    for tag, payload in raw:
        if tag == "ok":
            items.extend(payload)
        else:
            warnings.append(payload)
    return items, warnings


def register_evidence_routes(app: FastAPI) -> None:
    """在 app 上注册段落论据提取路由。create_app 调一次。"""

    @app.post(
        "/api/v1/talent-program/evidence-extraction",
        response_model=EvidenceExtractionResponse,
        tags=["talent-program"],
        summary="段落论据提取（evidence_extraction）",
    )
    async def extract_evidence(
        req: EvidenceExtractionRequest,
        x_user_id: str | None = Header(default=None, alias="X-User-Id"),
    ) -> EvidenceExtractionResponse:
        if not req.paragraphs:
            raise HTTPException(status_code=400, detail="paragraphs 不能为空")
        if len(req.paragraphs) > _MAX_SEGMENTS:
            raise HTTPException(
                status_code=422,
                detail=f"paragraphs 超过单次上限 {_MAX_SEGMENTS}，请分批",
            )
        for p in req.paragraphs:
            if len(p.text) > _MAX_SEGMENT_CHARS:
                raise HTTPException(
                    status_code=422,
                    detail=f"段落 {p.paragraph_id} 文本超过 {_MAX_SEGMENT_CHARS} 字符上限",
                )

        items, warnings = await _extract_tolerant(req.paragraphs, req.options.max_concurrency)
        # 跨段去重：逐段独立提取会产重复（如多段都提"平时40%考试60%"），按 content 去重
        items = dedup_evidence(items)
        by_paragraph: dict[str, int] = {p.paragraph_id: 0 for p in req.paragraphs}
        for it in items:
            by_paragraph[it.paragraph_id] = by_paragraph.get(it.paragraph_id, 0) + 1
        return EvidenceExtractionResponse(
            evidence=items,
            total=len(items),
            by_paragraph=by_paragraph,
            warnings=warnings,
        )
