"""Deterministic V10 projection from PipelineState to the public Result DTO."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from agents.rewrite_loop.contract import RewriteMetadata
from api_layer.talent_models import (
    DiagnosisItem,
    DiagnosisStatus,
    DiagnosisTag,
    EvidenceSource,
    FindingType,
    OutlineSection,
    ParagraphType,
    ResultParagraph,
    ResultSummary,
    ResultWarning,
    RevisionAction,
    RevisionJobResult,
    RevisionJobStatus,
    RevisionSuggestion,
    RewriteType,
    StructuredSnapshotResult,
)
from domain import (
    Argument,
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    ParagraphRecord,
    ProgramContext,
    RewriteEligibility,
)
from infra.retrieval import RetrievalKind, Source

_CHINESE_HEADING_RE = re.compile(r"^\s*([一二三四五六七八九十百]+)[、.．]\s*(.+?)\s*$")
_CHINESE_SUBHEADING_RE = re.compile(
    r"^\s*[（(]([一二三四五六七八九十百]+)[）)]\s*(.+?)\s*$"
)
_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,5})[、.．]?\s+(.+?)\s*$")


class ResultProjectionError(RuntimeError):
    """Pipeline state cannot be projected into a truthful business result."""


def _heading_info(text: str) -> tuple[int, str] | None:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    markdown = re.match(r"^(#{1,6})\s+(.+?)\s*$", first_line)
    if markdown is not None:
        return len(markdown.group(1)), markdown.group(2).strip()
    if _CHINESE_HEADING_RE.match(first_line):
        return 1, first_line
    if _CHINESE_SUBHEADING_RE.match(first_line):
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


def _arguments_from_state(state: dict[str, Any]) -> list[Argument]:
    return [
        row if isinstance(row, Argument) else Argument.model_validate(row)
        for row in (state.get("argument_tree") or [])
    ]


def _hypotheses_from_state(state: dict[str, Any]) -> dict[str, list[Hypothesis]]:
    return {
        str(argument_id): [
            row if isinstance(row, Hypothesis) else Hypothesis.model_validate(row)
            for row in (hypotheses or [])
        ]
        for argument_id, hypotheses in dict(state.get("hypotheses") or {}).items()
    }


def _normalized_text(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def _argument_owner_map(
    arguments: list[Argument], paragraphs: list[ParagraphRecord]
) -> dict[str, str]:
    paragraph_by_id = {paragraph.paragraph_id: paragraph for paragraph in paragraphs}
    referenced_owners: dict[str, str] = {}
    for paragraph in paragraphs:
        for argument_id in paragraph.argument_tree_ids:
            previous = referenced_owners.get(argument_id)
            if previous is not None and previous != paragraph.paragraph_id:
                raise ResultProjectionError(
                    f"argument {argument_id} 同时属于段落 {previous} 和 {paragraph.paragraph_id}"
                )
            referenced_owners[argument_id] = paragraph.paragraph_id

    owners: dict[str, str] = {}
    for argument in arguments:
        paragraph_id = argument.paragraph_id
        if not paragraph_id:
            raise ResultProjectionError(
                f"Argument {argument.argument_id} 缺少 canonical paragraph_id"
            )
        paragraph = paragraph_by_id.get(paragraph_id)
        if paragraph is None:
            raise ResultProjectionError(
                f"Argument {argument.argument_id} 引用了不存在的段落 {paragraph_id}"
            )
        if referenced_owners.get(argument.argument_id) != paragraph_id:
            raise ResultProjectionError(
                f"Argument {argument.argument_id} 的直接 paragraph_id 与 "
                "ParagraphRecord.argument_tree_ids 不一致"
            )
        anchor = _normalized_text(argument.source_anchor)
        if not anchor:
            raise ResultProjectionError(
                f"Argument {argument.argument_id} 缺少可核验的 source_anchor"
            )
        if anchor not in _normalized_text(paragraph.original_content):
            raise ResultProjectionError(
                f"Argument {argument.argument_id} 的 source_anchor 无法在段落 "
                f"{paragraph_id} 的 original_content 中定位"
            )
        owners[argument.argument_id] = paragraph_id
    return owners


def _verdict(decision: EvidenceDecision) -> EvidenceVerdict:
    return decision.effective_verdict or decision.verdict


def _diagnosis_shape(
    verdict: EvidenceVerdict,
) -> tuple[DiagnosisStatus, FindingType, str, str]:
    if verdict is EvidenceVerdict.SUPPORTED:
        return DiagnosisStatus.PASS, FindingType.STRENGTH, "政策匹配", "核验通过"
    if verdict is EvidenceVerdict.REFUTED:
        return DiagnosisStatus.FIX, FindingType.PROBLEM, "逻辑一致性", "事实核验异常"
    if verdict is EvidenceVerdict.CONFLICT:
        return DiagnosisStatus.OPTIMIZE, FindingType.OPTIMIZATION, "数据矛盾", "证据存在冲突"
    return DiagnosisStatus.OPTIMIZE, FindingType.OPTIMIZATION, "证据不足", "证据尚不充分"


def _paragraph_type(text: str) -> ParagraphType:
    stripped = text.lstrip()
    if _heading_info(stripped) is not None:
        nonempty = [line for line in stripped.splitlines() if line.strip()]
        return ParagraphType.HEADING if len(nonempty) == 1 else ParagraphType.SECTION_BLOCK
    images = re.findall(r"!\[[^\]]*\]\([^\)]+\)", stripped)
    if images and not re.sub(r"!\[[^\]]*\]\([^\)]+\)", "", stripped).strip():
        return ParagraphType.IMAGE
    if stripped.startswith("|") and "|" in stripped[1:]:
        return ParagraphType.TABLE
    if stripped.startswith(("- ", "* ", "+ ")) or re.match(r"\d+[.)]\s", stripped):
        return ParagraphType.LIST
    if stripped.startswith("```"):
        return ParagraphType.OTHER
    return ParagraphType.PARAGRAPH if stripped else ParagraphType.OTHER


def _outline(
    paragraphs: list[ParagraphRecord],
) -> tuple[list[OutlineSection], dict[str, str]]:
    sections: list[OutlineSection] = []
    by_id: dict[str, OutlineSection] = {}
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
            section = OutlineSection(
                section_id=section_id,
                parent_id=stack[-1][1] if stack else None,
                level=level,
                title=title,
                order=len(sections) + 1,
                paragraph_ids=[paragraph.paragraph_id],
            )
            sections.append(section)
            by_id[section_id] = section
            stack.append((level, section_id))
            current = section_id
        else:
            if current is None:
                current = "section_root"
                section = OutlineSection(
                    section_id=current,
                    level=1,
                    title="正文",
                    order=1,
                )
                sections.append(section)
                by_id[current] = section
                stack = [(1, current)]
            by_id[current].paragraph_ids.append(paragraph.paragraph_id)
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
            file_id, chunk_id = parts[-2], parts[-1]
    return EvidenceSource(
        source_id=source.source_id,
        source_type=source_type,
        admission_status=source.admission_status,
        title=source.title,
        url=source.locator if source.kind is RetrievalKind.NETWORK else None,
        snippet=source.snippet,
        file_id=file_id,
        chunk_id=chunk_id,
        structured_result_id=(
            source.structured_result.structured_result_id
            if source.kind is RetrievalKind.STRUCTURED and source.structured_result is not None
            else None
        ),
    )


def _warnings_from_state(state: dict[str, Any]) -> list[ResultWarning]:
    diagnostics = dict(state.get("rewrite_diagnostics") or {})
    retry_ids = list(dict.fromkeys(diagnostics.get("retry_attempted_paragraph_ids") or []))
    failed_ids = list(dict.fromkeys(diagnostics.get("failed_paragraph_ids") or []))
    fallback_ids = list(
        dict.fromkeys(diagnostics.get("fallback_generated_paragraph_ids") or [])
    )
    warnings: list[ResultWarning] = []
    if retry_ids:
        warnings.append(
            ResultWarning(
                code="REWRITE_LLM_PARTIAL_FAILED",
                message=f"{len(retry_ids)}个问题段落第一次重写失败，已执行重试。",
                paragraph_ids=retry_ids,
                details={"retry_count": 1},
            )
        )
    if failed_ids:
        recovered_ids = [paragraph_id for paragraph_id in failed_ids if paragraph_id in fallback_ids]
        warnings.append(
            ResultWarning(
                code="REWRITE_LLM_RETRY_FAILED",
                message=(
                    f"{len(failed_ids)}个问题段落重试后仍未生成合规文本，"
                    f"其中{len(recovered_ids)}个已使用结构保全的保守兜底建议。"
                ),
                paragraph_ids=failed_ids,
                details={
                    "retry_count": 1,
                    "fallback_generated_paragraph_ids": recovered_ids,
                    "failure_reasons": [
                        f"{paragraph_id}: {dict(diagnostics.get('failure_reasons') or {}).get(paragraph_id, 'unknown')}"
                        for paragraph_id in failed_ids
                    ],
                },
            )
        )
    return warnings


def validate_result_integrity(result: RevisionJobResult, state: dict[str, Any]) -> None:
    eligibilities = [
        row if isinstance(row, RewriteEligibility) else RewriteEligibility.model_validate(row)
        for row in (state.get("rewrite_eligibilities") or [])
    ]
    state_paragraphs = _paragraphs_from_state(state, eligibilities)
    state_paragraph_by_id = {row.paragraph_id: row for row in state_paragraphs}
    if state_paragraphs and not result.outline:
        raise ResultProjectionError("paragraph_list 非空，但 Result.outline 为空")
    if len(result.paragraphs) != len(state_paragraphs):
        raise ResultProjectionError("Result.paragraphs 未完整返回 paragraph_list")

    paragraph_by_id = {row.paragraph_id: row for row in result.paragraphs}
    if len(paragraph_by_id) != len(result.paragraphs):
        raise ResultProjectionError("Result.paragraphs 存在重复 paragraph_id")
    for paragraph_id, state_paragraph in state_paragraph_by_id.items():
        paragraph = paragraph_by_id.get(paragraph_id)
        if paragraph is None or paragraph.original_content != state_paragraph.original_content:
            raise ResultProjectionError(f"段落 {paragraph_id} 未保留真实 original_content")
        if paragraph.original_content.startswith("PK") or "\x00" in paragraph.original_content[:1000]:
            raise ResultProjectionError(f"段落 {paragraph_id} 疑似二进制内容")

    outline_paragraph_ids = {
        paragraph_id for section in result.outline for paragraph_id in section.paragraph_ids
    }
    if not outline_paragraph_ids.issubset(paragraph_by_id):
        raise ResultProjectionError("outline.paragraph_ids 引用了不存在的 paragraph_id")

    arguments = _arguments_from_state(state)
    argument_by_id = {row.argument_id: row for row in arguments}
    owner_by_argument = _argument_owner_map(arguments, state_paragraphs)
    decisions = dict(state.get("evidence_decisions") or {})
    argument_decision_ids = set(argument_by_id).intersection(decisions)
    if len(result.diagnoses) != len(argument_decision_ids):
        raise ResultProjectionError("原文 Argument Decision 未完整投影")

    diagnosis_by_id = {row.diagnosis_id: row for row in result.diagnoses}
    revision_by_id = {row.revision_id: row for row in result.revisions}
    if len(diagnosis_by_id) != len(result.diagnoses):
        raise ResultProjectionError("Result.diagnoses 存在重复 diagnosis_id")
    if len(revision_by_id) != len(result.revisions):
        raise ResultProjectionError("Result.revisions 存在重复 revision_id")

    source_by_id = {row.source_id: row for row in result.sources}
    if len(source_by_id) != len(result.sources):
        raise ResultProjectionError("Result.sources 存在重复 source_id")
    referenced_source_ids = {
        source_id for diagnosis in result.diagnoses for source_id in diagnosis.source_ids
    } | {source_id for revision in result.revisions for source_id in revision.source_ids}
    if set(source_by_id) != referenced_source_ids:
        raise ResultProjectionError("Result.sources 必须且只能包含被诊断或修订引用的来源")
    for source in result.sources:
        if source.source_type == "STRUCTURED" and not source.structured_result_id:
            raise ResultProjectionError("STRUCTURED Source 缺少 structured_result_id")
        if source.source_type != "STRUCTURED" and source.structured_result_id is not None:
            raise ResultProjectionError("非 STRUCTURED Source 不得返回 structured_result_id")

    snapshot_ids = [row.structured_result_id for row in result.structured_snapshots]
    if len(snapshot_ids) != len(set(snapshot_ids)):
        raise ResultProjectionError("Result.structured_snapshots 存在重复 structured_result_id")
    for snapshot in result.structured_snapshots:
        if not snapshot.structured_result_id:
            raise ResultProjectionError("Structured snapshot 缺少 structured_result_id")
        if snapshot.paragraph_id not in paragraph_by_id:
            raise ResultProjectionError(
                f"Structured snapshot 引用了不存在的段落 {snapshot.paragraph_id}"
            )

    for diagnosis in result.diagnoses:
        expected_paragraph_id = owner_by_argument.get(diagnosis.argument_id)
        if expected_paragraph_id is None or diagnosis.paragraph_id != expected_paragraph_id:
            raise ResultProjectionError(
                f"诊断 {diagnosis.diagnosis_id} 未按 Argument 原始归属定位"
            )
        paragraph = paragraph_by_id[diagnosis.paragraph_id]
        if not _normalized_text(diagnosis.target_text) or _normalized_text(
            diagnosis.target_text
        ) not in _normalized_text(paragraph.original_content):
            raise ResultProjectionError(
                f"诊断 {diagnosis.diagnosis_id} 的 target_text 无法在对应段落原文中定位"
            )
        if diagnosis.section_id != paragraph.section_id:
            raise ResultProjectionError(f"诊断 {diagnosis.diagnosis_id} section_id 错误")
        if not set(diagnosis.source_ids).issubset(source_by_id):
            raise ResultProjectionError(f"诊断 {diagnosis.diagnosis_id} 引用了不存在的 Source")

    for paragraph in result.paragraphs:
        if not set(paragraph.diagnosis_ids).issubset(diagnosis_by_id):
            raise ResultProjectionError(f"段落 {paragraph.paragraph_id} diagnosis_ids 无效")
        for diagnosis_id in paragraph.diagnosis_ids:
            if diagnosis_by_id[diagnosis_id].paragraph_id != paragraph.paragraph_id:
                raise ResultProjectionError(f"诊断 {diagnosis_id} 归档到错误段落")
        if paragraph.revision_id:
            revision = revision_by_id.get(paragraph.revision_id)
            if revision is None or revision.paragraph_id != paragraph.paragraph_id:
                raise ResultProjectionError(f"段落 {paragraph.paragraph_id} revision_id 无效")
            if not paragraph.proposed_content:
                raise ResultProjectionError(f"段落 {paragraph.paragraph_id} proposed_content 为空")
        elif paragraph.proposed_content is not None:
            raise ResultProjectionError(f"段落 {paragraph.paragraph_id} 有建议但没有 revision_id")

    for revision in result.revisions:
        paragraph = paragraph_by_id[revision.paragraph_id]
        state_paragraph = state_paragraph_by_id[revision.paragraph_id]
        if revision.action is not RevisionAction.REPLACE:
            raise ResultProjectionError("V10 Revision.action 必须为 REPLACE")
        if revision.original_text != state_paragraph.original_content:
            raise ResultProjectionError(f"修订 {revision.revision_id} original_text 不完整")
        if revision.proposed_text != paragraph.proposed_content:
            raise ResultProjectionError(f"修订 {revision.revision_id} proposed_text 不一致")
        if not set(revision.source_ids).issubset(source_by_id):
            raise ResultProjectionError(f"修订 {revision.revision_id} 引用了不存在的 Source")

    affected = [
        row for row in result.paragraphs if row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
    ]
    if any(not row.diagnosis_ids or not row.revision_id or not row.proposed_content for row in affected):
        raise ResultProjectionError("存在 OPTIMIZE/FIX 段落但没有完整段落修改建议")
    if len(affected) != len(result.revisions):
        raise ResultProjectionError("affected_paragraph_count 必须等于 revision_count")
    if result.summary.paragraph_count != len(result.paragraphs):
        raise ResultProjectionError("summary.paragraph_count 不一致")
    if result.summary.diagnosis_count != len(result.diagnoses):
        raise ResultProjectionError("summary.diagnosis_count 不一致")
    if result.summary.affected_paragraph_count != len(affected):
        raise ResultProjectionError("summary.affected_paragraph_count 不一致")
    if result.summary.revision_count != len(result.revisions):
        raise ResultProjectionError("summary.revision_count 不一致")
    if result.summary.warning_count != len(result.warnings):
        raise ResultProjectionError("summary.warning_count 不一致")


class DiagnosisResultProjector:
    """Pure projection; never changes a verdict or invents evidence."""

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
        rewrite_metadata = {
            str(paragraph_id): (
                value if isinstance(value, RewriteMetadata) else RewriteMetadata.model_validate(value)
            )
            for paragraph_id, value in dict(state.get("rewrite_metadata") or {}).items()
        }
        eligibilities = [
            row if isinstance(row, RewriteEligibility) else RewriteEligibility.model_validate(row)
            for row in (state.get("rewrite_eligibilities") or [])
        ]
        paragraphs = _paragraphs_from_state(state, eligibilities)
        arguments = _arguments_from_state(state)
        argument_by_id = {row.argument_id: row for row in arguments}
        owner_by_argument = _argument_owner_map(arguments, paragraphs)
        missing_owners = set(argument_by_id).difference(owner_by_argument)
        if missing_owners:
            raise ResultProjectionError(
                f"Argument 缺少原始段落归属: {sorted(missing_owners)}"
            )
        outline, paragraph_section = _outline(paragraphs)

        hypotheses_by_argument = _hypotheses_from_state(state)
        hypothesis_by_id = {
            row.hypothesis_id: row
            for rows in hypotheses_by_argument.values()
            for row in rows
        }
        hypothesis_owner: dict[str, tuple[str, str]] = {}
        for argument_id, rows in hypotheses_by_argument.items():
            argument = argument_by_id.get(argument_id)
            if argument is None:
                raise ResultProjectionError(
                    f"Hypothesis 集合引用了不存在的 Argument {argument_id}"
                )
            for hypothesis in rows:
                if hypothesis.argument_id != argument_id:
                    raise ResultProjectionError(
                        f"Hypothesis {hypothesis.hypothesis_id} 的 argument_id 未原样传递"
                    )
                if hypothesis.paragraph_id != argument.paragraph_id:
                    raise ResultProjectionError(
                        f"Hypothesis {hypothesis.hypothesis_id} 的 paragraph_id 未原样传递"
                    )
                hypothesis_owner[hypothesis.hypothesis_id] = (
                    argument_id,
                    hypothesis.paragraph_id,
                )
        for argument in arguments:
            for hypothesis in argument.candidate_hypotheses:
                if hypothesis.argument_id != argument.argument_id:
                    raise ResultProjectionError(
                        f"Hypothesis {hypothesis.hypothesis_id} 的 argument_id 未原样传递"
                    )
                if hypothesis.paragraph_id != argument.paragraph_id:
                    raise ResultProjectionError(
                        f"Hypothesis {hypothesis.hypothesis_id} 的 paragraph_id 未原样传递"
                    )
                hypothesis_by_id.setdefault(hypothesis.hypothesis_id, hypothesis)
                hypothesis_owner.setdefault(
                    hypothesis.hypothesis_id,
                    (argument.argument_id, hypothesis.paragraph_id),
                )

        for item_id, decision in decisions.items():
            expected_paragraph_id = owner_by_argument.get(item_id)
            if expected_paragraph_id is None and item_id in hypothesis_owner:
                expected_paragraph_id = hypothesis_owner[item_id][1]
            if expected_paragraph_id is None:
                raise ResultProjectionError(
                    f"EvidenceDecision {item_id} 无法追溯到 Argument/Hypothesis"
                )
            if not decision.paragraph_id or decision.paragraph_id != expected_paragraph_id:
                raise ResultProjectionError(
                    f"EvidenceDecision {item_id} 的 paragraph_id 未原样传递；"
                    f"expected={expected_paragraph_id!r}, actual={decision.paragraph_id!r}"
                )

        source_by_id = {source.source_id: source for rows in citations.values() for source in rows}
        renderable_source_by_id = {
            source_id: source
            for source_id, source in source_by_id.items()
            if source.kind is not RetrievalKind.STRUCTURED or source.structured_result is not None
        }
        admitted_source_by_id = {
            source_id: source
            for source_id, source in renderable_source_by_id.items()
            if source.admission_status == "ACCEPTED"
        }

        diagnoses: list[DiagnosisItem] = []
        diagnosis_ids_by_paragraph: dict[str, list[str]] = {}
        for argument_id in [row.argument_id for row in arguments]:
            decision = decisions.get(argument_id)
            if decision is None:
                continue
            paragraph_id = owner_by_argument[argument_id]
            argument = argument_by_id[argument_id]
            verdict = _verdict(decision)
            status, finding, tag_name, title = _diagnosis_shape(verdict)
            source_ids = list(
                dict.fromkeys(
                    source_id
                    for source_id in [*decision.supporting_citation_ids, *decision.citation_ids]
                    if source_id in renderable_source_by_id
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
                    argument_id=argument_id,
                    target_text=argument.source_anchor,
                    finding_type=finding,
                    tag=DiagnosisTag(code=tag_name, name=tag_name[:6]),
                    status=status,
                    status_name={
                        DiagnosisStatus.PASS: "符合",
                        DiagnosisStatus.OPTIMIZE: "优化",
                        DiagnosisStatus.FIX: "修改",
                    }[status],
                    title=title[:40],
                    content=content[:300],
                    effective_verdict=verdict.value.upper(),
                    confidence=decision.confidence,
                    source_ids=source_ids,
                )
            )
            diagnosis_ids_by_paragraph.setdefault(paragraph_id, []).append(diagnosis_id)

        eligible_by_paragraph: dict[str, list[RewriteEligibility]] = {}
        for row in eligibilities:
            if row.eligible:
                eligible_by_paragraph.setdefault(row.paragraph_id, []).append(row)
        revisions: list[RevisionSuggestion] = []
        revision_by_paragraph: dict[str, str] = {}
        revision_text_by_paragraph: dict[str, str] = {}
        for paragraph in paragraphs:
            paragraph_id = paragraph.paragraph_id
            proposed_text = (proposed.get(paragraph_id) or "").strip()
            if not proposed_text:
                continue
            metadata = rewrite_metadata.get(paragraph_id)
            if metadata is not None:
                for argument_id in metadata.argument_ids:
                    argument = argument_by_id.get(argument_id)
                    if argument is None or argument.paragraph_id != paragraph_id:
                        raise ResultProjectionError(
                            f"Revision metadata argument {argument_id} 不属于段落 {paragraph_id}"
                        )
                for metadata_hypothesis_id in metadata.hypothesis_ids:
                    owner = hypothesis_owner.get(metadata_hypothesis_id)
                    if owner is None or owner[1] != paragraph_id:
                        raise ResultProjectionError(
                            f"Revision metadata hypothesis {metadata_hypothesis_id} "
                            f"不属于段落 {paragraph_id}"
                        )
            rewrite_type = RewriteType(
                metadata.rewrite_type if metadata is not None else "EVIDENCE_BACKED"
            )
            eligible_rows = eligible_by_paragraph.get(paragraph_id, [])
            source_ids = list(
                dict.fromkeys(
                    metadata.source_ids
                    if metadata is not None
                    else [
                        source_id
                        for row in eligible_rows
                        for source_id in row.supporting_citation_ids
                    ]
                )
            )
            source_ids = [source_id for source_id in source_ids if source_id in admitted_source_by_id]
            if rewrite_type is RewriteType.EVIDENCE_BACKED and not source_ids:
                continue
            if rewrite_type is RewriteType.SAFE_EDITORIAL:
                source_ids = []
            hypothesis_id = (
                metadata.hypothesis_ids[0]
                if metadata is not None and metadata.hypothesis_ids
                else eligible_rows[0].hypothesis_id
                if eligible_rows
                else None
            )
            reasons = [
                decisions[row.hypothesis_id].reason
                for row in eligible_rows
                if row.hypothesis_id in decisions and decisions[row.hypothesis_id].reason
            ]
            basis = (
                "当前未形成准入外部证据，建议降低表述确定性并补充权威来源。"
                if rewrite_type is RewriteType.SAFE_EDITORIAL
                else "；".join(
                    (admitted_source_by_id[source_id].snippet or "").strip()
                    for source_id in source_ids
                    if admitted_source_by_id[source_id].snippet
                )
            )
            revision_id = f"rev_{len(revisions) + 1:03d}"
            revision_by_paragraph[paragraph_id] = revision_id
            revision_text_by_paragraph[paragraph_id] = proposed_text
            revisions.append(
                RevisionSuggestion(
                    revision_id=revision_id,
                    section_id=paragraph_section.get(paragraph_id),
                    paragraph_id=paragraph_id,
                    hypothesis_id=hypothesis_id,
                    rewrite_type=rewrite_type,
                    action=RevisionAction.REPLACE,
                    target=f"完整段落 {paragraph_id}",
                    original_text=paragraph.original_content,
                    proposed_text=proposed_text,
                    reason=(
                        metadata.decision_reason
                        if metadata is not None and metadata.decision_reason
                        else "；".join(reasons)
                        or "根据段落诊断生成完整段落修改建议。"
                    ),
                    basis=basis,
                    source_ids=source_ids,
                )
            )

        diagnosis_by_id = {row.diagnosis_id: row for row in diagnoses}
        for diagnosis in diagnoses:
            diagnosis.revision_id = revision_by_paragraph.get(diagnosis.paragraph_id)

        status_rank = {
            DiagnosisStatus.PASS: 0,
            DiagnosisStatus.OPTIMIZE: 1,
            DiagnosisStatus.FIX: 2,
        }
        result_paragraphs: list[ResultParagraph] = []
        for index, paragraph in enumerate(paragraphs, start=1):
            diagnosis_ids = diagnosis_ids_by_paragraph.get(paragraph.paragraph_id, [])
            status = max(
                (diagnosis_by_id[value].status for value in diagnosis_ids),
                key=lambda value: status_rank[value],
                default=DiagnosisStatus.PASS,
            )
            paragraph_revision_id = revision_by_paragraph.get(paragraph.paragraph_id)
            if paragraph_revision_id and status is DiagnosisStatus.PASS:
                status = DiagnosisStatus.OPTIMIZE
            result_paragraphs.append(
                ResultParagraph(
                    paragraph_id=paragraph.paragraph_id,
                    section_id=paragraph_section.get(paragraph.paragraph_id),
                    order=index,
                    paragraph_type=_paragraph_type(paragraph.original_content),
                    original_content=paragraph.original_content,
                    status=status,
                    diagnosis_ids=diagnosis_ids,
                    revision_id=paragraph_revision_id,
                    proposed_content=revision_text_by_paragraph.get(paragraph.paragraph_id),
                )
            )

        result_paragraph_by_id = {row.paragraph_id: row for row in result_paragraphs}
        for section in outline:
            section_rows = [
                result_paragraph_by_id[paragraph_id]
                for paragraph_id in section.paragraph_ids
                if paragraph_id in result_paragraph_by_id
            ]
            section.status = max(
                (row.status for row in section_rows),
                key=lambda value: status_rank[value],
                default=DiagnosisStatus.PASS,
            )
            section.diagnosis_count = sum(len(row.diagnosis_ids) for row in section_rows)

        referenced_source_ids = {
            source_id for diagnosis in diagnoses for source_id in diagnosis.source_ids
        } | {source_id for revision in revisions for source_id in revision.source_ids}
        sources = [
            _source_dto(source)
            for source_id, source in renderable_source_by_id.items()
            if source_id in referenced_source_ids
        ]
        warnings = _warnings_from_state(state)
        raw_retrieval_diagnostics = state.get("retrieval_diagnostics") or {}
        if hasattr(raw_retrieval_diagnostics, "model_dump"):
            raw_retrieval_diagnostics = raw_retrieval_diagnostics.model_dump(mode="json")
        structured_snapshots = [
            StructuredSnapshotResult.model_validate(row)
            for row in dict(raw_retrieval_diagnostics).get("structured_snapshots", [])
        ]
        affected_count = sum(
            row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
            for row in result_paragraphs
        )
        result = RevisionJobResult(
            job_id=job_id,
            status=RevisionJobStatus.RESULT_READY,
            scheme=program_context,
            diagnosed_at=diagnosed_at or datetime.now(tz=UTC),
            summary=ResultSummary(
                paragraph_count=len(result_paragraphs),
                diagnosis_count=len(diagnoses),
                affected_paragraph_count=affected_count,
                revision_count=len(revisions),
                warning_count=len(warnings),
            ),
            outline=outline,
            paragraphs=result_paragraphs,
            diagnoses=diagnoses,
            revisions=revisions,
            sources=sources,
            structured_snapshots=structured_snapshots,
            warnings=warnings,
        )
        validate_result_integrity(result, state)
        return result


__all__ = [
    "DiagnosisResultProjector",
    "ResultProjectionError",
    "validate_result_integrity",
]
