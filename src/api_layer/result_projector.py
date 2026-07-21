"""Deterministic product projection from PipelineState to the three-column V1 DTO.

V8 Result 轻量化：不再投影整篇原文到 ``document.blocks``；只为有诊断/修订的段落产
``ContentFragment``。``original_excerpt`` 直接来自 ``ParagraphRecord.original_content``
真实原文（可裁剪），不得由 LLM 概括或改写。
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime
from typing import Any

from api_layer.talent_models import (
    ContentFragment,
    DiagnosisItem,
    DiagnosisStatus,
    DiagnosisTag,
    EvidenceSource,
    FindingType,
    FragmentType,
    OutlineSection,
    ResultSummary,
    RevisionAction,
    RevisionJobResult,
    RevisionJobStatus,
    RevisionSuggestion,
)
from domain import (
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    MergeAction,
    ParagraphRecord,
    ProgramContext,
    RewriteEligibility,
)
from infra.retrieval import RetrievalKind, Source

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_CHINESE_HEADING_RE = re.compile(r"^\s*([一二三四五六七八九十百]+)[、.．]\s*(.+?)\s*$")
_CHINESE_SUBHEADING_RE = re.compile(
    r"^\s*[（(]([一二三四五六七八九十百]+)[）)]\s*(.+?)\s*$"
)
_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,5})[、.．]?\s+(.+?)\s*$")

_HYPOARGUS_RESULT_FRAGMENT_MAX_CHARS = int(
    os.environ.get("HYPOARGUS_RESULT_FRAGMENT_MAX_CHARS", "2000")
)


class ResultProjectionError(RuntimeError):
    """Pipeline state cannot be projected into a truthful business result."""


def _heading_info(text: str) -> tuple[int, str] | None:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    markdown = re.match(r"^(#{1,6})\s+(.+?)\s*$", first_line)
    if markdown is not None:
        return len(markdown.group(1)), markdown.group(2).strip()
    chinese = _CHINESE_HEADING_RE.match(first_line)
    if chinese is not None:
        return 1, first_line
    chinese_sub = _CHINESE_SUBHEADING_RE.match(first_line)
    if chinese_sub is not None:
        return 2, first_line
    numbered = _NUMBERED_HEADING_RE.match(first_line)
    if numbered is not None:
        return numbered.group(1).count(".") + 1, first_line
    return None


def _decode_original(value: bytes) -> str:
    return value.decode("utf-8", errors="surrogateescape")


def _paragraphs_from_state(
    state: dict[str, Any],
    eligibilities: list[RewriteEligibility],
) -> list[ParagraphRecord]:
    """Return renderable paragraphs even for a checkpoint-recovered job.

    ``paragraph_list`` is the preferred parsed representation.  The immutable
    ``original_paragraphs`` store is the byte-level source of truth and remains
    in the checkpoint even when a partial/legacy checkpoint has lost the parsed
    projection.  Falling back to it restores document rendering without
    inventing any content or diagnosis.
    """

    rows = [
        row if isinstance(row, ParagraphRecord) else ParagraphRecord.model_validate(row)
        for row in (state.get("paragraph_list") or [])
    ]
    if rows:
        return rows

    original = state.get("original_paragraphs")
    paragraph_ids = getattr(original, "paragraph_ids", None)
    get_paragraph = getattr(original, "get", None)
    if not callable(paragraph_ids) or not callable(get_paragraph):
        return []

    argument_ids_by_paragraph: dict[str, list[str]] = {}
    for eligibility in eligibilities:
        if eligibility.paragraph_id and eligibility.argument_id:
            values = argument_ids_by_paragraph.setdefault(eligibility.paragraph_id, [])
            if eligibility.argument_id not in values:
                values.append(eligibility.argument_id)
    return [
        ParagraphRecord(
            paragraph_id=paragraph_id,
            original_content=_decode_original(get_paragraph(paragraph_id)),
            argument_tree_ids=argument_ids_by_paragraph.get(paragraph_id, []),
        )
        for paragraph_id in paragraph_ids()
    ]


def _hypotheses_from_state(state: dict[str, Any]) -> dict[str, list[Hypothesis]]:
    """Read the unpruned hypothesis channel used by decision_apply.

    Merge intentionally removes non-activated candidates from ``argument_tree``.
    Product projection must therefore use the independent ``hypotheses`` state
    channel to retain their decision, paragraph and audit trail.
    """

    return {
        str(argument_id): [
            row if isinstance(row, Hypothesis) else Hypothesis.model_validate(row)
            for row in (hypotheses or [])
        ]
        for argument_id, hypotheses in dict(state.get("hypotheses") or {}).items()
    }


def _verdict(decision: EvidenceDecision) -> EvidenceVerdict:
    return decision.effective_verdict or decision.verdict


def _diagnosis_shape(verdict: EvidenceVerdict) -> tuple[DiagnosisStatus, FindingType, str, str]:
    if verdict is EvidenceVerdict.SUPPORTED:
        return DiagnosisStatus.PASS, FindingType.STRENGTH, "政策匹配", "核验通过"
    if verdict is EvidenceVerdict.REFUTED:
        return DiagnosisStatus.FIX, FindingType.PROBLEM, "逻辑一致性", "事实核验异常"
    if verdict is EvidenceVerdict.CONFLICT:
        return DiagnosisStatus.OPTIMIZE, FindingType.OPTIMIZATION, "数据矛盾", "证据存在冲突"
    return DiagnosisStatus.OPTIMIZE, FindingType.OPTIMIZATION, "证据不足", "证据尚不充分"


def _fragment_type(text: str) -> FragmentType:
    """Map a paragraph's original content to a fragment type for the UI."""
    stripped = text.lstrip()
    if _heading_info(stripped) is not None:
        return FragmentType.HEADING
    if stripped.startswith("```"):
        return FragmentType.OTHER
    if stripped.startswith("|") and "|" in stripped[1:]:
        return FragmentType.TABLE_ROWS
    if stripped.startswith(("- ", "* ", "+ ")) or re.match(r"\d+[.)]\s", stripped):
        return FragmentType.LIST_ITEMS
    return FragmentType.PARAGRAPH if stripped else FragmentType.OTHER


def _excerpt(original_content: str) -> str:
    """Trim to the configured fragment max chars; never empty (caller filters)."""
    text = original_content.strip()
    if len(text) <= _HYPOARGUS_RESULT_FRAGMENT_MAX_CHARS:
        return text
    return text[:_HYPOARGUS_RESULT_FRAGMENT_MAX_CHARS]


def _outline(
    paragraphs: list[ParagraphRecord],
) -> tuple[list[OutlineSection], dict[str, str]]:
    sections: list[OutlineSection] = []
    paragraph_section: dict[str, str] = {}
    stack: list[tuple[int, str]] = []
    current: str | None = None
    for paragraph in paragraphs:
        heading = _heading_info(paragraph.original_content)
        if heading is not None:
            level, title = heading
            while stack and stack[-1][0] >= level:
                stack.pop()
            section_id = f"section_{len(sections) + 1:03d}"
            parent_id = stack[-1][1] if stack else None
            sections.append(
                OutlineSection(
                    section_id=section_id,
                    parent_id=parent_id,
                    level=level,
                    title=title,
                    order=len(sections) + 1,
                    paragraph_ids=[paragraph.paragraph_id],
                )
            )
            stack.append((level, section_id))
            current = section_id
        else:
            if current is None:
                current = "section_root"
                sections.append(
                    OutlineSection(
                        section_id=current,
                        level=1,
                        title="正文",
                        order=1,
                    )
                )
                stack = [(1, current)]
            section = next(row for row in sections if row.section_id == current)
            section.paragraph_ids.append(paragraph.paragraph_id)
        paragraph_section[paragraph.paragraph_id] = current
    return sections, paragraph_section


def _source_dto(source: Source) -> EvidenceSource:
    source_type = {
        RetrievalKind.NETWORK: "WEB",
        RetrievalKind.KNOWLEDGE_BASE: "KNOWLEDGE_BASE",
        RetrievalKind.STRUCTURED: "STRUCTURED",
    }[source.kind]
    file_id = chunk_id = None
    if source.kind is RetrievalKind.KNOWLEDGE_BASE and source.locator:
        parts = source.locator.removeprefix("kb://").split("/")
        if len(parts) >= 2:
            file_id = parts[-2]
            chunk_id = parts[-1]
    return EvidenceSource(
        source_id=source.source_id,
        source_type=source_type,
        title=source.title,
        url=source.locator if source.kind is RetrievalKind.NETWORK else None,
        snippet=source.snippet,
        file_id=file_id,
        chunk_id=chunk_id,
        summary=source.snippet[:160] if source.kind is RetrievalKind.STRUCTURED else None,
        structured_result=source.structured_result,
    )


def validate_result_integrity(
    result: RevisionJobResult,
    state: dict[str, Any],
) -> None:
    """Reject a product DTO that lost truth already present in graph state.

    V8 改为基于 ``content_fragments`` 校验：受诊断/修订的段落必须产片段；片段
    ``original_excerpt`` 必须是真实原文、不得为 ZIP 二进制；``diagnosis.fragment_id``
    与 ``revision.fragment_id`` 必须命中片段集合。
    """

    original_doc = state.get("original_doc")
    if isinstance(original_doc, bytes):
        has_original_doc = bool(original_doc.strip())
    else:
        has_original_doc = bool(str(original_doc or "").strip())

    paragraph_rows = list(state.get("paragraph_list") or [])
    original_paragraphs = state.get("original_paragraphs")
    paragraph_ids = getattr(original_paragraphs, "paragraph_ids", None)
    has_paragraphs = bool(paragraph_rows) or bool(
        list(paragraph_ids()) if callable(paragraph_ids) else []
    )
    decisions = dict(state.get("evidence_decisions") or {})
    citation_count = sum(len(rows or []) for rows in dict(state.get("citations") or {}).values())
    proposed_rewrites = dict(state.get("proposed_rewrites") or {})

    if has_original_doc and not result.outline:
        raise ResultProjectionError("原文非空，但 Result 中没有生成 outline")
    if has_paragraphs and not result.outline:
        raise ResultProjectionError("paragraph_list 非空，但 Result 中没有生成 outline")
    if decisions and not result.diagnoses:
        raise ResultProjectionError("evidence_decisions 非空，但 Result 中没有生成 diagnoses")
    if len(result.diagnoses) != len(decisions):
        raise ResultProjectionError(
            "EvidenceDecision 未完整投影："
            f"state={len(decisions)}, result={len(result.diagnoses)}"
        )
    if citation_count and not result.sources:
        raise ResultProjectionError("citations 非空，但 Result 中没有生成 sources")

    fragment_ids = {row.fragment_id for row in result.content_fragments}
    if len(fragment_ids) != len(result.content_fragments):
        raise ResultProjectionError("Result.content_fragments 存在重复 fragment_id")
    if proposed_rewrites and not result.content_fragments:
        raise ResultProjectionError(
            "proposed_rewrites 非空，但 Result 中没有生成 content_fragments"
        )
    if decisions and not result.content_fragments:
        raise ResultProjectionError(
            "evidence_decisions 非空，但 Result 中没有生成 content_fragments"
        )
    for fragment in result.content_fragments:
        excerpt = fragment.original_excerpt.strip()
        if not excerpt:
            raise ResultProjectionError(
                f"片段 {fragment.fragment_id} original_excerpt 为空"
            )
        if excerpt.startswith("PK"):
            raise ResultProjectionError(
                f"片段 {fragment.fragment_id} 疑似 ZIP 二进制内容"
            )
        if "\x00" in excerpt[:1000]:
            raise ResultProjectionError(
                f"片段 {fragment.fragment_id} 含异常二进制字符"
            )

    if result.summary.diagnosis_count != len(result.diagnoses):
        raise ResultProjectionError("summary.diagnosis_count 与 diagnoses 数量不一致")
    if result.summary.revision_count != len(result.revisions):
        raise ResultProjectionError("summary.revision_count 与 revisions 数量不一致")
    expected_status_counts = {
        status: sum(row.status is status for row in result.diagnoses)
        for status in DiagnosisStatus
    }
    if result.summary.pass_count != expected_status_counts[DiagnosisStatus.PASS]:
        raise ResultProjectionError("summary.pass_count 与 diagnoses 不一致")
    if result.summary.optimize_count != expected_status_counts[DiagnosisStatus.OPTIMIZE]:
        raise ResultProjectionError("summary.optimize_count 与 diagnoses 不一致")
    if result.summary.fix_count != expected_status_counts[DiagnosisStatus.FIX]:
        raise ResultProjectionError("summary.fix_count 与 diagnoses 不一致")

    source_ids = {row.source_id for row in result.sources}
    if len(source_ids) != len(result.sources):
        raise ResultProjectionError("Result.sources 存在重复 source_id")
    if any(not set(row.source_ids).issubset(source_ids) for row in result.diagnoses):
        raise ResultProjectionError("diagnoses 引用了 Result.sources 中不存在的 source_id")
    if any(not set(row.source_ids).issubset(source_ids) for row in result.revisions):
        raise ResultProjectionError("revisions 引用了 Result.sources 中不存在的 source_id")

    revisions = {row.revision_id: row for row in result.revisions}
    if len(revisions) != len(result.revisions):
        raise ResultProjectionError("Result.revisions 存在重复 revision_id")
    fragments_by_paragraph = {row.paragraph_id: row for row in result.content_fragments}
    for revision in result.revisions:
        fragment = fragments_by_paragraph.get(revision.paragraph_id)
        if (
            fragment is None
            or fragment.revision_id != revision.revision_id
            or not (fragment.proposed_text or "").strip()
        ):
            raise ResultProjectionError(
                f"修订 {revision.revision_id} 未完整投影到 content_fragments"
            )
    for fragment in result.content_fragments:
        if fragment.revision_id and fragment.revision_id not in revisions:
            raise ResultProjectionError(
                f"片段 {fragment.fragment_id} 引用了不存在的 revision_id"
            )
    for diagnosis in result.diagnoses:
        if diagnosis.fragment_id not in fragment_ids:
            raise ResultProjectionError(
                f"诊断 {diagnosis.diagnosis_id} 引用了不存在的 fragment_id"
            )
    for revision in result.revisions:
        if revision.fragment_id not in fragment_ids:
            raise ResultProjectionError(
                f"修订 {revision.revision_id} 引用了不存在的 fragment_id"
            )

    outline_fragment_ids = {
        fragment_id
        for section in result.outline
        for fragment_id in section.fragment_ids
    }
    if not outline_fragment_ids.issubset(fragment_ids):
        raise ResultProjectionError("outline.fragment_ids 引用了不存在的 fragment_id")


class DiagnosisResultProjector:
    """Pure projection; never changes a verdict or invents a source/revision."""

    def project(
        self,
        *,
        job_id: str,
        program_context: ProgramContext,
        state: dict[str, Any],
        diagnosed_at: datetime | None = None,
    ) -> RevisionJobResult:
        decisions: dict[str, EvidenceDecision] = dict(state.get("evidence_decisions") or {})
        citations: dict[str, list[Source]] = dict(state.get("citations") or {})
        proposed: dict[str, str] = dict(state.get("proposed_rewrites") or {})
        arguments = list(state.get("argument_tree") or [])
        eligibilities = [
            row if isinstance(row, RewriteEligibility) else RewriteEligibility.model_validate(row)
            for row in (state.get("rewrite_eligibilities") or [])
        ]
        paragraphs = _paragraphs_from_state(state, eligibilities)
        hypotheses_by_argument = _hypotheses_from_state(state)
        outline, paragraph_section = _outline(paragraphs)
        item_to_paragraph: dict[str, str] = {}
        hypothesis_to_argument: dict[str, str] = {}
        for paragraph in paragraphs:
            for argument_id in paragraph.argument_tree_ids:
                item_to_paragraph[argument_id] = paragraph.paragraph_id
        for argument in arguments:
            for hypothesis in argument.candidate_hypotheses:
                hypothesis_to_argument[hypothesis.hypothesis_id] = argument.argument_id
                paragraph_id = item_to_paragraph.get(argument.argument_id)
                if paragraph_id:
                    item_to_paragraph[hypothesis.hypothesis_id] = paragraph_id

        for row in eligibilities:
            if row.argument_id and row.paragraph_id:
                item_to_paragraph.setdefault(row.argument_id, row.paragraph_id)
            if row.hypothesis_id:
                hypothesis_to_argument.setdefault(row.hypothesis_id, row.argument_id)
                if row.paragraph_id:
                    item_to_paragraph.setdefault(row.hypothesis_id, row.paragraph_id)

        for argument_id, hypotheses in hypotheses_by_argument.items():
            paragraph_id = item_to_paragraph.get(argument_id)
            for hypothesis in hypotheses:
                hypothesis_to_argument.setdefault(hypothesis.hypothesis_id, argument_id)
                if paragraph_id:
                    item_to_paragraph.setdefault(hypothesis.hypothesis_id, paragraph_id)

        source_by_id = {source.source_id: source for rows in citations.values() for source in rows}
        paragraph_by_id = {row.paragraph_id: row for row in paragraphs}
        hypothesis_by_id: dict[str, Hypothesis] = {
            hypothesis.hypothesis_id: hypothesis
            for argument in arguments
            for hypothesis in argument.candidate_hypotheses
        }
        hypothesis_by_id.update(
            {
                hypothesis.hypothesis_id: hypothesis
                for hypotheses in hypotheses_by_argument.values()
                for hypothesis in hypotheses
            }
        )

        # --- 先构造 revisions（需 revision_id 以供 fragment 反向引用）---
        revisions: list[RevisionSuggestion] = []
        revision_by_paragraph: dict[str, str] = {}
        eligible_rows_by_paragraph: dict[str, list[RewriteEligibility]] = {}
        for row in eligibilities:
            if row.eligible and row.paragraph_id:
                eligible_rows_by_paragraph.setdefault(row.paragraph_id, []).append(row)
        for paragraph_id, proposed_text in proposed.items():
            paragraph = paragraph_by_id.get(paragraph_id)
            if paragraph is None or not proposed_text.strip():
                continue
            eligible_rows = eligible_rows_by_paragraph.get(paragraph_id, [])
            source_ids = list(dict.fromkeys(
                source_id
                for row in eligible_rows
                for source_id in row.supporting_citation_ids
                if source_id in row.admitted_citation_ids and source_id in source_by_id
            ))
            if not source_ids:
                continue
            revision_id = f"rev_{len(revisions) + 1:03d}"
            revision_by_paragraph[paragraph_id] = revision_id
            hypotheses_for_revision = [
                hypothesis_by_id[row.hypothesis_id]
                for row in eligible_rows
                if row.hypothesis_id in hypothesis_by_id
            ]
            reasons = [
                decisions[row.hypothesis_id].reason.strip()
                for row in eligible_rows
                if row.hypothesis_id in decisions and decisions[row.hypothesis_id].reason.strip()
            ]
            basis_parts = [
                (
                    source_by_id[source_id].snippet
                    or source_by_id[source_id].title
                    or source_by_id[source_id].origin
                ).strip()
                for source_id in source_ids
            ]
            merge_actions = {row.merge_action for row in eligible_rows}
            revision_action = (
                RevisionAction.INSERT
                if merge_actions == {MergeAction.SUPPLEMENT}
                else RevisionAction.REPLACE
            )
            revisions.append(
                RevisionSuggestion(
                    revision_id=revision_id,
                    fragment_id="",  # 填在片段构造后
                    section_id=paragraph_section.get(paragraph_id),
                    paragraph_id=paragraph_id,
                    action=revision_action,
                    target="；".join(h.text for h in hypotheses_for_revision),
                    original_text=paragraph.original_content,
                    proposed_text=proposed_text,
                    reason=(
                        "；".join(reasons)
                        or "；".join(
                            f"{row.hypothesis_id} 经证据判定为 SUPPORTED，合并动作为 {row.merge_action.value}"
                            for row in eligible_rows
                            if row.merge_action is not None
                        )
                    ),
                    basis="；".join(part for part in basis_parts if part),
                    source_ids=source_ids,
                )
            )

        # --- 先构造 diagnoses（需 diagnosis_id 以供 fragment 反向引用）---
        diagnoses: list[DiagnosisItem] = []
        diagnosis_ids_by_paragraph: dict[str, list[str]] = {}
        for item_id, decision in decisions.items():
            paragraph_id = item_to_paragraph.get(item_id)
            if paragraph_id is None:
                continue
            verdict = _verdict(decision)
            status, finding, tag_name, title = _diagnosis_shape(verdict)
            source_ids = list(
                dict.fromkeys(
                    sid
                    for sid in [*decision.supporting_citation_ids, *decision.citation_ids]
                    if sid in source_by_id
                )
            )
            content = (decision.reason or title).strip()
            if verdict is EvidenceVerdict.INCONCLUSIVE and "证据不足" not in content:
                content = f"证据不足，建议人工复核。{content}"
            diagnosis_id = f"diag_{len(diagnoses) + 1:03d}"
            diagnoses.append(
                DiagnosisItem(
                    diagnosis_id=diagnosis_id,
                    section_id=paragraph_section.get(paragraph_id),
                    paragraph_id=paragraph_id,
                    fragment_id="",  # 填在片段构造后
                    argument_id=hypothesis_to_argument.get(item_id, item_id),
                    finding_type=finding,
                    tag=DiagnosisTag(code=tag_name, name=tag_name[:6]),
                    status=status,
                    status_name={
                        DiagnosisStatus.PASS: "符合",
                        DiagnosisStatus.OPTIMIZE: "优化",
                        DiagnosisStatus.FIX: "修改",
                    }[status],
                    title=title[:20],
                    content=content[:150],
                    effective_verdict=verdict.value.upper(),
                    confidence=decision.confidence,
                    source_ids=source_ids,
                    revision_id=revision_by_paragraph.get(paragraph_id),
                )
            )
            diagnosis_ids_by_paragraph.setdefault(paragraph_id, []).append(diagnosis_id)

        # --- 构造 content_fragments：只投影受诊断/修订影响的段落 ---
        affected_paragraph_ids = set(diagnosis_ids_by_paragraph.keys()) | set(
            revision_by_paragraph.keys()
        )
        fragments: list[ContentFragment] = []
        fragment_by_paragraph: dict[str, ContentFragment] = {}
        for index, paragraph in enumerate(paragraphs, start=1):
            if paragraph.paragraph_id not in affected_paragraph_ids:
                continue
            original_content = paragraph.original_content
            if not original_content.strip():
                continue
            fragment_id = f"fragment_{len(fragments) + 1:03d}"
            fragment = ContentFragment(
                fragment_id=fragment_id,
                section_id=paragraph_section.get(paragraph.paragraph_id),
                paragraph_id=paragraph.paragraph_id,
                order=index,
                fragment_type=_fragment_type(original_content),
                original_excerpt=_excerpt(original_content),
                proposed_text=proposed.get(paragraph.paragraph_id),
                diagnosis_ids=list(diagnosis_ids_by_paragraph.get(paragraph.paragraph_id, [])),
                revision_id=revision_by_paragraph.get(paragraph.paragraph_id),
            )
            fragments.append(fragment)
            fragment_by_paragraph[paragraph.paragraph_id] = fragment

        # --- 回填 diagnosis.fragment_id 与 revision.fragment_id ---
        for diagnosis in diagnoses:
            fragment = fragment_by_paragraph.get(diagnosis.paragraph_id)
            if fragment is not None:
                diagnosis.fragment_id = fragment.fragment_id
        for revision in revisions:
            fragment = fragment_by_paragraph.get(revision.paragraph_id)
            if fragment is not None:
                revision.fragment_id = fragment.fragment_id

        # --- 回填 outline.fragment_ids ---
        fragment_ids_by_section: dict[str, list[str]] = {}
        for fragment in fragments:
            if fragment.section_id:
                fragment_ids_by_section.setdefault(fragment.section_id, []).append(
                    fragment.fragment_id
                )
        for section in outline:
            section.fragment_ids = list(
                dict.fromkeys(fragment_ids_by_section.get(section.section_id, []))
            )

        status_rank = {
            DiagnosisStatus.PASS: 0,
            DiagnosisStatus.OPTIMIZE: 1,
            DiagnosisStatus.FIX: 2,
        }
        for section in outline:
            section_diagnoses = [row for row in diagnoses if row.section_id == section.section_id]
            section.diagnosis_count = len(section_diagnoses)
            section.status = max(
                (row.status for row in section_diagnoses),
                key=lambda value: status_rank[value],
                default=DiagnosisStatus.PASS,
            )

        unique_sources = [_source_dto(source) for source in source_by_id.values()]
        counts = {status: 0 for status in DiagnosisStatus}
        for row in diagnoses:
            counts[row.status] += 1
        warnings = list(state.get("errors") or [])
        result = RevisionJobResult(
            job_id=job_id,
            status=RevisionJobStatus.RESULT_READY,
            scheme=program_context,
            diagnosed_at=diagnosed_at or datetime.now(tz=UTC),
            summary=ResultSummary(
                diagnosis_count=len(diagnoses),
                pass_count=counts[DiagnosisStatus.PASS],
                optimize_count=counts[DiagnosisStatus.OPTIMIZE],
                fix_count=counts[DiagnosisStatus.FIX],
                revision_count=len(revisions),
                warning_count=len(warnings),
            ),
            outline=outline,
            content_fragments=fragments,
            diagnoses=diagnoses,
            revisions=revisions,
            sources=unique_sources,
        )
        validate_result_integrity(result, state)
        return result


__all__ = [
    "DiagnosisResultProjector",
    "ResultProjectionError",
    "validate_result_integrity",
]
