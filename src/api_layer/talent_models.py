"""Typed public contract for the talent-program revision V1 API.

V8 Result 轻量化：删除整篇原文返回，改为 `content_fragments` 只投影受诊断/修订影响的
段落原文片段。删除 HITL-2 Review 相关 DTO 与 final-document DTO（V1 业务自动穿透 HITL-2，
Java/前端不感知；旧 `/api/agent/*` 仍走自己的控制面）。
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from domain import ProgramContext
from infra.retrieval import StructuredResultReference


class RevisionJobStatus(StrEnum):
    CREATED = "CREATED"
    RUNNING = "RUNNING"
    RESULT_READY = "RESULT_READY"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class BusinessStageCode(StrEnum):
    DOCUMENT_PARSE = "DOCUMENT_PARSE"
    STRUCTURE_ANALYSIS = "STRUCTURE_ANALYSIS"
    COMPLIANCE_CHECK = "COMPLIANCE_CHECK"
    FULL_DIAGNOSIS = "FULL_DIAGNOSIS"


class DiagnosisStatus(StrEnum):
    PASS = "PASS"
    OPTIMIZE = "OPTIMIZE"
    FIX = "FIX"


class FindingType(StrEnum):
    STRENGTH = "STRENGTH"
    OPTIMIZATION = "OPTIMIZATION"
    PROBLEM = "PROBLEM"


class RevisionAction(StrEnum):
    REPLACE = "REPLACE"
    INSERT = "INSERT"
    DELETE = "DELETE"


class FragmentType(StrEnum):
    """受影响段落的片段类型。表格行/列表项/标题/普通段落/其它。"""

    PARAGRAPH = "PARAGRAPH"
    TABLE_ROWS = "TABLE_ROWS"
    LIST_ITEMS = "LIST_ITEMS"
    HEADING = "HEADING"
    OTHER = "OTHER"


class CreateRevisionJobResponse(BaseModel):
    job_id: str
    status: RevisionJobStatus


class RevisionJobStatusResponse(BaseModel):
    job_id: str
    status: RevisionJobStatus
    current_stage: BusinessStageCode | None = None
    progress: int = Field(default=0, ge=0, le=100)
    warning_count: int = 0
    error_count: int = 0
    created_at: datetime
    completed_at: datetime | None = None


class DiagnosisTag(BaseModel):
    code: str
    name: str = Field(max_length=12)


class OutlineSection(BaseModel):
    section_id: str
    parent_id: str | None = None
    level: int = Field(ge=1, le=6)
    title: str
    order: int = Field(ge=0)
    paragraph_ids: list[str] = Field(default_factory=list)
    fragment_ids: list[str] = Field(default_factory=list)
    status: DiagnosisStatus = DiagnosisStatus.PASS
    diagnosis_count: int = 0


class ContentFragment(BaseModel):
    """受诊断/修订影响的段落原文片段 + 建议修改内容。

    `original_excerpt` 必须来自 `ParagraphRecord.original_content` 真实原文（可前后裁剪、
    可长度截断），不得由 LLM 概括或改写。`proposed_text` 来自 rewrite_loop 的
    `proposed_rewrites[paragraph_id]`，未触达段落不产片段。
    """

    fragment_id: str
    section_id: str | None = None
    paragraph_id: str
    order: int = Field(ge=0)
    fragment_type: FragmentType
    original_excerpt: str = Field(min_length=1)
    proposed_text: str | None = None
    diagnosis_ids: list[str] = Field(default_factory=list)
    revision_id: str | None = None


class DiagnosisItem(BaseModel):
    diagnosis_id: str
    section_id: str | None = None
    paragraph_id: str
    fragment_id: str
    argument_id: str
    finding_type: FindingType
    tag: DiagnosisTag
    status: DiagnosisStatus
    status_name: str
    title: str = Field(max_length=40)
    content: str = Field(max_length=300)
    effective_verdict: str
    confidence: float = Field(ge=0, le=1)
    source_ids: list[str] = Field(default_factory=list)
    revision_id: str | None = None


class RevisionSuggestion(BaseModel):
    revision_id: str
    fragment_id: str
    section_id: str | None = None
    paragraph_id: str
    action: RevisionAction
    target: str
    original_text: str
    proposed_text: str
    reason: str
    basis: str
    source_ids: list[str] = Field(default_factory=list)


class EvidenceSource(BaseModel):
    source_id: str
    source_type: str
    title: str | None = None
    url: str | None = None
    snippet: str
    file_id: str | None = None
    chunk_id: str | None = None
    summary: str | None = None
    structured_result: StructuredResultReference | None = None


class ResultSummary(BaseModel):
    diagnosis_count: int = 0
    pass_count: int = 0
    optimize_count: int = 0
    fix_count: int = 0
    revision_count: int = 0
    warning_count: int = 0


class RevisionJobResult(BaseModel):
    job_id: str
    status: RevisionJobStatus
    scheme: ProgramContext
    diagnosed_at: datetime
    summary: ResultSummary
    outline: list[OutlineSection] = Field(default_factory=list)
    content_fragments: list[ContentFragment] = Field(default_factory=list)
    diagnoses: list[DiagnosisItem] = Field(default_factory=list)
    revisions: list[RevisionSuggestion] = Field(default_factory=list)
    sources: list[EvidenceSource] = Field(default_factory=list)


__all__ = [
    "BusinessStageCode",
    "ContentFragment",
    "CreateRevisionJobResponse",
    "DiagnosisItem",
    "DiagnosisStatus",
    "DiagnosisTag",
    "EvidenceSource",
    "FindingType",
    "FragmentType",
    "OutlineSection",
    "ResultSummary",
    "RevisionAction",
    "RevisionJobResult",
    "RevisionJobStatus",
    "RevisionJobStatusResponse",
    "RevisionSuggestion",
]
