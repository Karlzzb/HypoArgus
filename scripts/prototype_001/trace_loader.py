"""trace 文档加载器。

从 Langfuse 导出的 trace JSON（``logs/trace-f699a11a…json``）抽取原型所需的源文档、
段落表、program_context 与按段聚合的证据池。trace JSON 的 ``trace.output`` 是双重
JSON 编码串——外层是 JSON 串、内层是真实 PipelineState 快照的 JSON 串，故需两层
``json.loads``。

证据池来自 ``ai_search_bundles[*].sources``（trace ``f699a11a`` 的顶层 ``citations``
为空，真实素材落在此处）：按 ``source_id`` 去重、丢弃空 snippet，按 ``paragraph_id``
聚合，作为 plan 调用的 ``allowed_citation_ids`` 与 ``snippet`` 来源。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Evidence:
    """plan 调用可引用的一条证据素材。"""

    source_id: str
    title: str
    snippet: str
    origin: str  # url / host
    site_name: str = ""

    @property
    def snippet_norm(self) -> str:
        """规范化 snippet 用于 ``delta_fact ⊆ snippet`` 子串比对（去空白、统一大小写）。"""
        return _normalize(self.snippet)


@dataclass(frozen=True)
class Paragraph:
    """trace 段落表中的一段。"""

    paragraph_id: str
    summary: str
    original_content: str
    role: str

    @property
    def is_heading(self) -> bool:
        return self.role == "HEADING"


@dataclass(frozen=True)
class ProgramContext:
    """修订对象身份（专业/地区/年份）——错域过滤与 prompt 上下文用。"""

    major_name: str = ""
    employment_region: str = ""
    enrollment_year: int | None = None
    scheme_name: str = ""
    raw: dict = field(default_factory=dict)


@dataclass
class TraceDoc:
    """一份 trace 配套的源文档 + 段落 + 证据 + 身份。"""

    original_doc: str
    paragraphs: list[Paragraph]
    program_context: ProgramContext
    evidence_by_paragraph: dict[str, list[Evidence]]
    judgment_decisions: dict[str, dict]
    trace_id: str = ""

    def evidence_for(self, paragraph_id: str) -> list[Evidence]:
        return self.evidence_by_paragraph.get(paragraph_id, [])

    def evidence_id_set(self, paragraph_id: str) -> set[str]:
        return {e.source_id for e in self.evidence_for(paragraph_id)}

    def snippet_by_id(self, paragraph_id: str) -> dict[str, str]:
        return {e.source_id: e.snippet for e in self.evidence_for(paragraph_id)}

    def content_paragraphs(self) -> list[Paragraph]:
        """非标题段（plan 调用只对实质段跑）。"""
        return [p for p in self.paragraphs if not p.is_heading and p.original_content.strip()]


def _normalize(text: str) -> str:
    """去所有空白字符、统一大小写，用于子串/子集比对。"""
    return "".join(text.split()).casefold()


def _coerce_str(value: object) -> str:
    if isinstance(value, str):
        return value
    return ""


def _build_program_context(raw: dict) -> ProgramContext:
    return ProgramContext(
        major_name=_coerce_str(raw.get("major_name")),
        employment_region=_coerce_str(raw.get("employment_region")),
        enrollment_year=raw.get("enrollment_year") if isinstance(raw.get("enrollment_year"), int) else None,
        scheme_name=_coerce_str(raw.get("scheme_name")),
        raw=dict(raw) if isinstance(raw, dict) else {},
    )


def _build_paragraphs(paragraph_list: list) -> list[Paragraph]:
    out: list[Paragraph] = []
    for entry in paragraph_list:
        if not isinstance(entry, dict):
            continue
        out.append(
            Paragraph(
                paragraph_id=_coerce_str(entry.get("paragraph_id")) or _coerce_str(entry.get("id")),
                summary=_coerce_str(entry.get("summary")),
                original_content=_coerce_str(entry.get("original_content")),
                role=_coerce_str(entry.get("role")) or "NARRATIVE",
            )
        )
    return out


def _build_evidence_by_paragraph(state: dict) -> dict[str, list[Evidence]]:
    """从 ``ai_search_bundles`` 抽证据，按 ``paragraph_id`` 聚合、按 source_id 去重。"""
    bundles = state.get("ai_search_bundles") or {}
    by_paragraph: dict[str, dict[str, Evidence]] = {}
    if isinstance(bundles, dict):
        iterable = bundles.values()
    elif isinstance(bundles, list):
        iterable = bundles
    else:
        iterable = []
    for bundle in iterable:
        if not isinstance(bundle, dict):
            continue
        paragraph_id = _coerce_str(bundle.get("paragraph_id"))
        if not paragraph_id:
            continue
        bucket = by_paragraph.setdefault(paragraph_id, {})
        for src in bundle.get("sources") or []:
            if not isinstance(src, dict):
                continue
            sid = _coerce_str(src.get("source_id"))
            snippet = _coerce_str(src.get("snippet"))
            if not sid or not snippet.strip():
                continue
            if sid in bucket:
                continue
            bucket[sid] = Evidence(
                source_id=sid,
                title=_coerce_str(src.get("title")),
                snippet=snippet,
                origin=_coerce_str(src.get("url")) or _coerce_str(src.get("site_name")),
                site_name=_coerce_str(src.get("site_name")),
            )
    return {pid: list(bucket.values()) for pid, bucket in by_paragraph.items()}


def load_trace(path: str | Path) -> TraceDoc:
    """加载 trace JSON → TraceDoc。

    ``trace.output`` 是双重 JSON 编码串（外层 JSON 串包内层 state JSON 串）。
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    trace = raw.get("trace") if isinstance(raw, dict) else None
    if not isinstance(trace, dict) or "output" not in trace:
        raise ValueError(f"trace JSON 缺少 trace.output：{path}")
    output = trace["output"]
    if not isinstance(output, str):
        raise ValueError(f"trace.output 不是字符串：{path}")
    # 双重 JSON：output 本身是 JSON 串，内层才是 state 串（trace f699a11a 形态）。
    inner = json.loads(output)
    state = json.loads(inner) if isinstance(inner, str) else inner
    if not isinstance(state, dict):
        raise ValueError(f"trace.output 解析后非对象：{path}")
    return TraceDoc(
        original_doc=_coerce_str(state.get("original_doc")),
        paragraphs=_build_paragraphs(state.get("paragraph_list") or []),
        program_context=_build_program_context(state.get("program_context") or {}),
        evidence_by_paragraph=_build_evidence_by_paragraph(state),
        judgment_decisions={
            _coerce_str(k): v for k, v in (state.get("judgment_decisions") or {}).items()
        },
        trace_id=_coerce_str(trace.get("id") or trace.get("name")),
    )
