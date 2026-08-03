"""Deterministic V10 projection from PipelineState to the public Result DTO."""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime
from typing import Any

from agents.retrieval.source_quality import web_source_blacklist_reason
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
    AISearchEvidenceBundle,
    Argument,
    EvidenceDecision,
    EvidenceVerdict,
    Hypothesis,
    HypothesisOrigin,
    ParagraphRecord,
    ProgramContext,
    RewriteEligibility,
    RewriteExecutionKind,
    RewritePolicy,
    SearchRewriteDecision,
    SearchRewriteType,
)
from infra.retrieval import RetrievalKind, Source

_CHINESE_HEADING_RE = re.compile(r"^\s*([一二三四五六七八九十百]+)[、.．]\s*(.+?)\s*$")
_CHINESE_SUBHEADING_RE = re.compile(
    r"^\s*[（(]([一二三四五六七八九十百]+)[）)]\s*(.+?)\s*$"
)
_NUMBERED_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,5})[、.．]?\s+(.+?)\s*$")


class ResultProjectionError(RuntimeError):
    """Pipeline state cannot be projected into a truthful business result."""


_PUBLIC_INTERNAL_MARKER_PATTERNS = (
    re.compile(
        r"\[\[\s*(?:webbody|web|bocha(?:-ai)?|source(?:_id)?|candidate(?:_id)?)"
        r"(?:-|:)\s*[A-Za-z0-9_.:-]{4,}\s*(?:]\])?",
        re.I,
    ),
    re.compile(
        r"\[(?:webbody|web|bocha(?:-ai)?|source(?:_id)?|candidate(?:_id)?)"
        r"(?:-|:)\s*[A-Za-z0-9_.:-]{4,}(?:]\]?|])?",
        re.I,
    ),
    re.compile(
        r"(?<![A-Za-z0-9])(?:webbody|bocha-ai|web|source_id|candidate_id)"
        r"(?:-|:)\s*[A-Za-z0-9_.:-]{4,}(?![A-Za-z0-9])",
        re.I,
    ),
)


def _sanitize_public_rewrite_text(text: str) -> str:
    cleaned = text or ""
    previous = None
    while cleaned != previous:
        previous = cleaned
        for pattern in _PUBLIC_INTERNAL_MARKER_PATTERNS:
            cleaned = pattern.sub(" ", cleaned)
    cleaned = re.sub(
        r"(?:(?<=\s)|^)\]+(?=(?:\s|[，。；：！？、,.!?;:]|$))",
        "",
        cleaned,
    )
    cleaned = re.sub(r"[ \t]+([，。；：！？、,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def _direct_diagnosis_verdict(
    decision: SearchRewriteDecision | None,
) -> tuple[EvidenceVerdict, float]:
    if decision is None:
        return EvidenceVerdict.INCONCLUSIVE, 0.5
    if decision.search_rewrite_type in {
        SearchRewriteType.FACT_CORRECTION,
        SearchRewriteType.FACT_UPDATE,
        SearchRewriteType.EVIDENCE_AUGMENT,
        SearchRewriteType.PARTIAL_SUPPORT_REWRITE,
    } and decision.source_ids:
        return EvidenceVerdict.SUPPORTED, 0.85
    if decision.search_rewrite_type is SearchRewriteType.KEEP:
        return EvidenceVerdict.INCONCLUSIVE, 0.5
    return EvidenceVerdict.INCONCLUSIVE, 0.7


def align_revision_pairs(result: RevisionJobResult) -> RevisionJobResult:
    """Keep the two public paragraph/revision views on one canonical text.

    ``paragraphs[].original_content`` is the source-of-truth text supplied by
    the parser (or by the single-paragraph request).  Older jobs and some
    recovery paths can carry a rewrite payload produced from a normalized
    Markdown view, which may add a heading or an image marker.  Exposing that
    value as ``revisions[].original_text`` makes the two API views disagree.
    Always project the revision's original text from the same paragraph row and
    mirror the accepted proposal back to ``proposed_content``.
    """

    paragraph_by_id = {row.paragraph_id: row for row in result.paragraphs}
    revision_by_paragraph: dict[str, RevisionSuggestion] = {}
    revisions: list[RevisionSuggestion] = []
    for revision in result.revisions:
        paragraph = paragraph_by_id.get(revision.paragraph_id)
        if paragraph is None:
            revisions.append(revision)
            continue
        canonical_original = paragraph.original_content
        aligned = revision.model_copy(
            update={
                "original_text": canonical_original,
                "target": canonical_original,
            },
            deep=True,
        )
        revisions.append(aligned)
        revision_by_paragraph[revision.paragraph_id] = aligned

    paragraphs = [
        paragraph.model_copy(
            update={
                "proposed_content": (
                    revision_by_paragraph[paragraph.paragraph_id].proposed_text
                    if paragraph.paragraph_id in revision_by_paragraph
                    else paragraph.proposed_content
                )
            },
            deep=True,
        )
        for paragraph in result.paragraphs
    ]
    return result.model_copy(
        update={"paragraphs": paragraphs, "revisions": revisions},
        deep=True,
    )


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


def _hypothesis_owner_map(
    hypotheses: dict[str, list[Hypothesis]],
    arguments: list[Argument],
    paragraphs: list[ParagraphRecord],
) -> dict[str, tuple[str | None, str]]:
    argument_by_id = {row.argument_id: row for row in arguments}
    paragraph_ids = {row.paragraph_id for row in paragraphs}
    owners: dict[str, tuple[str | None, str]] = {}
    for owner_key, rows in hypotheses.items():
        for hypothesis in rows:
            if hypothesis.paragraph_id not in paragraph_ids:
                raise ResultProjectionError(
                    f"Hypothesis {hypothesis.hypothesis_id} 引用了不存在的段落 "
                    f"{hypothesis.paragraph_id}"
                )
            if hypothesis.origin is HypothesisOrigin.PARAGRAPH:
                if hypothesis.argument_id:
                    raise ResultProjectionError(
                        f"Paragraph Hypothesis {hypothesis.hypothesis_id} 不得伪造 Argument"
                    )
                owner = (None, hypothesis.paragraph_id)
            else:
                argument_id = hypothesis.argument_id or owner_key
                argument = argument_by_id.get(argument_id)
                if argument is None:
                    raise ResultProjectionError(
                        f"Hypothesis {hypothesis.hypothesis_id} 引用了不存在的 Argument "
                        f"{argument_id}"
                    )
                if hypothesis.paragraph_id != argument.paragraph_id:
                    raise ResultProjectionError(
                        f"Hypothesis {hypothesis.hypothesis_id} 的 paragraph_id 未原样传递"
                    )
                owner = (argument_id, hypothesis.paragraph_id)
            previous = owners.get(hypothesis.hypothesis_id)
            if previous is not None and previous != owner:
                raise ResultProjectionError(
                    f"Hypothesis {hypothesis.hypothesis_id} 存在多个归属"
                )
            owners[hypothesis.hypothesis_id] = owner
    return owners


def _normalize_revision_metadata_ownership(
    metadata: RewriteMetadata,
    *,
    paragraph_id: str,
    argument_by_id: dict[str, Argument],
    hypothesis_owner: dict[str, tuple[str | None, str]],
    is_direct_rewrite: bool,
) -> RewriteMetadata:
    """Validate and normalize public rewrite ownership metadata.

    Direct forward-claim decisions are keyed by ``Argument.argument_id``.  The
    rewrite engine historically reused its generic ``hypothesis_ids`` execution
    slot for those keys.  Reclassify same-paragraph Argument ids here while
    preserving strict rejection for genuinely cross-paragraph or unknown ids.
    """

    normalized_argument_ids: list[str] = []
    normalized_hypothesis_ids: list[str] = []
    for argument_id in metadata.argument_ids:
        argument = argument_by_id.get(argument_id)
        if argument is None or argument.paragraph_id != paragraph_id:
            raise ResultProjectionError(
                f"Revision metadata argument {argument_id} 不属于段落 {paragraph_id}"
            )
        normalized_argument_ids.append(argument_id)
    for metadata_hypothesis_id in metadata.hypothesis_ids:
        owner = hypothesis_owner.get(metadata_hypothesis_id)
        if owner is not None and owner[1] == paragraph_id:
            normalized_hypothesis_ids.append(metadata_hypothesis_id)
            continue
        direct_argument = argument_by_id.get(metadata_hypothesis_id)
        if (
            is_direct_rewrite
            and direct_argument is not None
            and direct_argument.paragraph_id == paragraph_id
        ):
            normalized_argument_ids.append(metadata_hypothesis_id)
            continue
        raise ResultProjectionError(
            f"Revision metadata hypothesis {metadata_hypothesis_id} "
            f"不属于段落 {paragraph_id}"
        )
    normalized_argument_ids = list(dict.fromkeys(normalized_argument_ids))
    normalized_hypothesis_ids = list(dict.fromkeys(normalized_hypothesis_ids))
    if (
        normalized_argument_ids == metadata.argument_ids
        and normalized_hypothesis_ids == metadata.hypothesis_ids
    ):
        return metadata
    return metadata.model_copy(
        update={
            "argument_ids": normalized_argument_ids,
            "hypothesis_ids": normalized_hypothesis_ids,
        }
    )


def _normalized_text(value: str) -> str:
    return re.sub(r"\s+", "", value or "")


def _normalized_rewrite_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value or "")
    return "".join(
        char
        for char in normalized
        if not char.isspace()
        and not unicodedata.category(char).startswith(("P", "S"))
    ).casefold()


_PUBLIC_REWRITE_REASONS: dict[RewritePolicy, str] = {
    RewritePolicy.EVIDENCE_ENHANCEMENT: "根据已核验资料补充并明确相关表述。",
    RewritePolicy.EVIDENCE_CORRECTION: "根据已核验资料修正原文中不准确的表述。",
    RewritePolicy.BALANCED_REWRITE: "综合不同来源的结论，改为有条件、分情形的表述。",
    RewritePolicy.CAUTIOUS_OUTCOME_REWRITE: "将尚未得到充分证明的成效表述调整为可验证的目标或预期。",
    RewritePolicy.CAUTIOUS_COMPLIANCE_REWRITE: "对尚未核实的合规性表述限定适用范围，避免作出无依据的确定结论。",
    RewritePolicy.WEAKEN_CAUSALITY: "删除或调整缺少充分依据的强因果表达，保留原文可确认的信息。",
    RewritePolicy.CLARIFY_QUANTIFIED_SCOPE: "补充数字指标的统计范围和适用口径，避免过度概括。",
    RewritePolicy.INTERNAL_CALCULATION_CORRECTION: "根据文内数据重新核算并修正相关数值。",
    RewritePolicy.INTERNAL_CONSISTENCY_CORRECTION: "根据文内上下文修正前后不一致的表述。",
    RewritePolicy.PRESERVE_NORMATIVE_STRENGTH: "保留原有规范强度，优化句式和逻辑层次。",
    RewritePolicy.PRESERVE_CONFIGURATION: "保留原有配置值，优化其表达和说明方式。",
    RewritePolicy.PRESERVE_METADATA: "保留原有元数据值，统一并规范字段表述。",
    RewritePolicy.PRESERVE_FORM_FIELD: "保留原有表单字段和值，优化字段说明。",
    RewritePolicy.PRESERVE_AND_CLARIFY: "在保持原意的前提下压缩重复内容，并明确句间逻辑。",
    RewritePolicy.KEEP_OR_ENHANCE: "保留已得到支持的核心表述，并优化其清晰度。",
}


def _public_revision_reason(
    metadata: RewriteMetadata | None,
    rewrite_type: RewriteType,
) -> str:
    if rewrite_type is RewriteType.EVIDENCE_BACKED:
        if (
            metadata is not None
            and metadata.rewrite_policy is RewritePolicy.EVIDENCE_CORRECTION
        ):
            return "根据已核验资料修正原文中不准确的表述。"
        return "根据已核验资料对相关表述作局部补充、限定或澄清，并保留原文可确认的信息。"
    if metadata is not None:
        reason = _PUBLIC_REWRITE_REASONS.get(metadata.rewrite_policy)
        if reason:
            return reason
    if rewrite_type is RewriteType.DOCUMENT_INTERNAL:
        return "根据原文上下文调整结构并修正前后不一致之处。"
    if rewrite_type is RewriteType.JUDGMENT_DRIVEN:
        return "调整缺少充分依据的确定性表述，并保留原文可确认的信息。"
    return "优化句式、结构和表达清晰度，不新增外部事实。"


def _public_revision_basis(rewrite_type: RewriteType) -> str:
    return {
        RewriteType.EVIDENCE_BACKED: "已核验的外部资料",
        RewriteType.DOCUMENT_INTERNAL: "原文内容与文内一致性检查",
        RewriteType.JUDGMENT_DRIVEN: "原文内容与审慎性检查",
        RewriteType.SAFE_EDITORIAL: "原文内容与表达质量检查",
        RewriteType.USER_INSTRUCTION: "用户修改意见与原文内容",
    }[rewrite_type]


def _public_diagnosis_content(
    decision: EvidenceDecision,
    fallback: str,
    target_text: str = "",
) -> str:
    if decision.effective_verdict is EvidenceVerdict.SUPPORTED:
        return "检索资料与该表述一致，可在修订时保留或进一步明确。"
    if decision.effective_verdict is EvidenceVerdict.REFUTED:
        return "检索资料与该表述存在明确不一致，建议依据可核验资料修正。"
    if decision.effective_verdict is EvidenceVerdict.CONFLICT:
        return "不同来源对该表述存在分歧，建议限定适用范围或并列说明。"
    if decision.effective_verdict is EvidenceVerdict.INCONCLUSIVE:
        target = re.sub(r"\s+", " ", target_text or decision.target_text or "").strip()
        if len(target) > 72:
            target = f"{target[:72].rstrip('，。；：、 ')}……"
        if target:
            return (
                f"“{target}”尚未获得可直接核验的外部依据；"
                "修订仅优化其结构、适用边界或论证方式，不把未核实内容写成事实。"
            )
        return "该表述尚未获得可直接核验的外部依据，修订时不新增未经核实的事实。"
    return fallback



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


def _direct_ai_search_sources(state: dict[str, Any]) -> dict[str, Source]:
    """Project Bocha AI Search sources without re-entering Citation Gate.

    AI Search Direct deliberately bypasses ``CitationRecord`` and admission
    filtering.  Its sources live in ``ai_search_bundles`` rather than the
    legacy ``citations`` channel.  Treating those sources as if they had to be
    admitted by Citation Gate caused a valid Direct rewrite to fail during
    result projection with ``缺少准入 Source``.

    These rows are not invented evidence: they are the title/URL/summary rows
    returned by Bocha and carried through the bundle.  ``ACCEPTED`` here means
    "accepted by the Direct route", not "passed the legacy Citation Gate".
    """

    raw_bundles = dict(state.get("ai_search_bundles") or {})
    sources: dict[str, Source] = {}
    for raw in raw_bundles.values():
        try:
            bundle = (
                raw
                if isinstance(raw, AISearchEvidenceBundle)
                else AISearchEvidenceBundle.model_validate(raw)
            )
        except Exception:
            # Projection must remain truthful.  Invalid bundle rows are simply
            # unavailable as public sources; the caller can still expose an
            # answer-only Judgment-driven revision.
            continue
        for row in bundle.sources:
            source_id = (row.source_id or "").strip()
            if not source_id or web_source_blacklist_reason(row) is not None:
                continue
            snippet = (
                row.summary
                or row.snippet
                or bundle.answer
                or "Bocha AI Search returned this source for Unified Judgment."
            ).strip()
            sources[source_id] = Source(
                source_id=source_id,
                kind=RetrievalKind.NETWORK,
                origin="bocha_ai_search_direct",
                title=row.title or None,
                snippet=snippet,
                locator=row.url,
                admission_status="ACCEPTED",
            )
    return sources


def _warnings_from_state(state: dict[str, Any]) -> list[ResultWarning]:
    diagnostics = dict(state.get("rewrite_diagnostics") or {})
    retry_ids = list(dict.fromkeys(diagnostics.get("retry_attempted_paragraph_ids") or []))
    failed_ids = list(dict.fromkeys(diagnostics.get("failed_paragraph_ids") or []))
    fallback_ids = list(
        dict.fromkeys(diagnostics.get("fallback_generated_paragraph_ids") or [])
    )
    warnings: list[ResultWarning] = []
    if retry_ids:
        recovered_retry_ids = [
            paragraph_id for paragraph_id in retry_ids if paragraph_id in fallback_ids
        ]
        warnings.append(
            ResultWarning(
                code="REWRITE_LLM_PARTIAL_FAILED",
                message=(
                    f"{len(retry_ids)}个段落第一次生成未通过质量校验，已执行精简重试；"
                    f"其中{len(recovered_retry_ids)}个使用确定性编辑兜底。"
                ),
                paragraph_ids=retry_ids,
                details={
                    "retry_count": 1,
                    "fallback_generated_paragraph_ids": recovered_retry_ids,
                },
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
    structured_redis_warnings = [
        str(value)
        for value in diagnostics.get("warnings", [])
        if str(value).startswith(
            ("STRUCTURED_REDIS_WRITE_FAILED:", "STRUCTURED_REDIS_NOT_CONFIGURED:")
        )
    ]
    if structured_redis_warnings:
        warnings.append(
            ResultWarning(
                code="STRUCTURED_REDIS_WRITE_FAILED",
                message="部分已选结构化结果未能写入 Redis，相关引用已从修订和最终快照中移除。",
                details={"failures": structured_redis_warnings},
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
    state_hypotheses = _hypotheses_from_state(state)
    owner_by_hypothesis = _hypothesis_owner_map(
        state_hypotheses, arguments, state_paragraphs
    )
    for argument in arguments:
        for hypothesis in argument.candidate_hypotheses:
            owner_by_hypothesis.setdefault(
                hypothesis.hypothesis_id,
                (argument.argument_id, hypothesis.paragraph_id),
            )
    decisions = dict(state.get("evidence_decisions") or {})
    argument_decision_ids = set(argument_by_id).intersection(decisions)
    projected_decision_ids = {
        diagnosis.argument_id
        for diagnosis in result.diagnoses
        if diagnosis.argument_id in argument_decision_ids
    }
    if projected_decision_ids != argument_decision_ids:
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
    } | {
        source_id
        for diagnosis in result.diagnoses
        for source_id in diagnosis.related_source_ids
    } | {
        source_id for revision in result.revisions for source_id in revision.source_ids
    } | {
        source_id
        for revision in result.revisions
        for source_id in revision.related_source_ids
    }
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
        if not snapshot.redis_key:
            raise ResultProjectionError("Structured snapshot missing redis_key")
        if not snapshot.structured_result_id:
            raise ResultProjectionError("Structured snapshot 缺少 structured_result_id")
        if snapshot.paragraph_id not in paragraph_by_id:
            raise ResultProjectionError(
                f"Structured snapshot 引用了不存在的段落 {snapshot.paragraph_id}"
            )

    referenced_structured_ids = {
        result_id
        for revision in result.revisions
        for result_id in revision.structured_result_ids
    }
    if not referenced_structured_ids.issubset(set(snapshot_ids)):
        raise ResultProjectionError("Revision references a missing Structured snapshot")

    for diagnosis in result.diagnoses:
        expected_paragraph_id = (
            owner_by_argument.get(diagnosis.argument_id)
            if diagnosis.argument_id
            else None
        )
        if expected_paragraph_id is None and diagnosis.hypothesis_id:
            owner = owner_by_hypothesis.get(diagnosis.hypothesis_id)
            expected_paragraph_id = owner[1] if owner is not None else None
        if expected_paragraph_id is None or diagnosis.paragraph_id != expected_paragraph_id:
            raise ResultProjectionError(
                f"诊断 {diagnosis.diagnosis_id} 未按 Argument/Hypothesis 原始归属定位"
            )
        if diagnosis.argument_id is None and diagnosis.hypothesis_id is None:
            raise ResultProjectionError(
                f"诊断 {diagnosis.diagnosis_id} 缺少可追溯 Argument/Hypothesis"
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
        if not set(diagnosis.related_source_ids).issubset(source_by_id):
            raise ResultProjectionError(
                f"诊断 {diagnosis.diagnosis_id} 引用了不存在的 Related Source"
            )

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
        if not revision.hypothesis_id:
            raise ResultProjectionError(f"修订 {revision.revision_id} 缺少 Hypothesis")
        hypothesis_owner = owner_by_hypothesis.get(revision.hypothesis_id)
        if hypothesis_owner is None or hypothesis_owner[1] != revision.paragraph_id:
            raise ResultProjectionError(
                f"修订 {revision.revision_id} 的 Hypothesis 归属错误"
            )
        if not set(revision.source_ids).issubset(source_by_id):
            raise ResultProjectionError(f"修订 {revision.revision_id} 引用了不存在的 Source")
        if not set(revision.related_source_ids).issubset(source_by_id):
            raise ResultProjectionError(
                f"修订 {revision.revision_id} 引用了不存在的 Related Source"
            )

    affected = [
        row for row in result.paragraphs if row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
    ]
    if any(not row.diagnosis_ids for row in affected):
        raise ResultProjectionError("存在 OPTIMIZE/FIX 段落但没有诊断依据")
    # 新 Rewrite 契约中，诊断覆盖与有效重写覆盖是两个独立指标：问题段落可因
    # 质量门禁、覆盖率上限等原因暂时没有 revision，不能因此让整个 Job 投影失败。
    # 已返回的 revision 仍必须完整，并且只能归属于 OPTIMIZE/FIX 段落。
    affected_ids = {row.paragraph_id for row in affected}
    if any(row.paragraph_id not in affected_ids for row in result.revisions):
        raise ResultProjectionError("Revision 必须归属于 OPTIMIZE/FIX 段落")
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
        direct_decisions = {
            str(item_id): (
                value
                if isinstance(value, SearchRewriteDecision)
                else SearchRewriteDecision.model_validate(value)
            )
            for item_id, value in dict(
                state.get("search_rewrite_decisions") or {}
            ).items()
        }
        direct_external_decision_count = sum(
            1
            for decision in direct_decisions.values()
            if str(decision.metadata.get("verification_route") or "")
            != "DOCUMENT_INTERNAL"
        )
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
        hypothesis_owner = _hypothesis_owner_map(
            hypotheses_by_argument, arguments, paragraphs
        )
        for argument in arguments:
            for hypothesis in argument.candidate_hypotheses:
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

        source_by_id = {
            source.source_id: source
            for rows in citations.values()
            for source in rows
            if source.kind is not RetrievalKind.NETWORK
            or web_source_blacklist_reason(source) is None
        }
        # Direct AI Search sources are intentionally not written to the legacy
        # CitationRecord channel.  Merge them only for public projection and
        # integrity validation; this does not reactivate Citation Gate.
        direct_source_by_id = _direct_ai_search_sources(state)
        source_by_id.update(direct_source_by_id)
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
            direct_candidates = (
                decision.supporting_citation_ids
                if verdict is EvidenceVerdict.SUPPORTED
                else decision.refuting_citation_ids
                if verdict is EvidenceVerdict.REFUTED
                else [
                    *decision.supporting_citation_ids,
                    *decision.refuting_citation_ids,
                ]
                if verdict is EvidenceVerdict.CONFLICT
                else []
            )
            source_ids = [
                source_id
                for source_id in dict.fromkeys(direct_candidates)
                if source_id in admitted_source_by_id
            ]
            related_source_ids = list(
                dict.fromkeys(
                    source_id
                    for source_id in [
                        *decision.supplementary_citation_ids,
                        *decision.citation_ids,
                    ]
                    if source_id in admitted_source_by_id
                    and source_id not in set(source_ids)
                )
            )
            content = _public_diagnosis_content(
                decision,
                (decision.reason or title).strip(),
                argument.source_anchor,
            )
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
                    related_source_ids=related_source_ids,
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
        legacy_revision_paragraph_ids: set[str] = set()
        for paragraph in paragraphs:
            paragraph_id = paragraph.paragraph_id
            proposed_text = _sanitize_public_rewrite_text(
                proposed.get(paragraph_id) or ""
            )
            if not proposed_text:
                continue
            # Persisted jobs may contain proposals created before the current
            # quality gate. Never expose unchanged or punctuation-only text as
            # a user-visible revision, and never count it as successful.
            if _normalized_rewrite_text(
                paragraph.original_content
            ) == _normalized_rewrite_text(proposed_text):
                continue
            metadata = rewrite_metadata.get(paragraph_id)
            is_direct_rewrite = bool(
                metadata is not None
                and (
                    metadata.direct_decision_source
                    in {
                        "BOCHA_AI_SEARCH_UNIFIED_JUDGMENT",
                        "DOCUMENT_INTERNAL_UNIFIED_JUDGMENT",
                        "PARAGRAPH_JUDGMENT",
                    }
                    or metadata.search_rewrite_type
                )
            )
            if metadata is not None:
                metadata = _normalize_revision_metadata_ownership(
                    metadata,
                    paragraph_id=paragraph_id,
                    argument_by_id=argument_by_id,
                    hypothesis_owner=hypothesis_owner,
                    is_direct_rewrite=is_direct_rewrite,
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
            if metadata is None and not source_ids:
                source_ids = list(
                    dict.fromkeys(
                        source_id
                        for decision in decisions.values()
                        if decision.paragraph_id == paragraph_id
                        for source_id in [
                            *decision.supporting_citation_ids,
                            *decision.refuting_citation_ids,
                        ]
                    )
                )
            # Legacy evidence rewrites must still use Citation-Gate-admitted
            # sources. Direct rewrites use Bocha bundle sources and therefore
            # bypass that gate by design.
            allowed_source_ids = (
                set(direct_source_by_id)
                if is_direct_rewrite
                else set(admitted_source_by_id)
            )
            source_ids = [
                source_id for source_id in source_ids if source_id in allowed_source_ids
            ]
            related_source_ids = list(
                dict.fromkeys(
                    metadata.related_source_ids
                    if metadata is not None
                    else [
                        source_id
                        for row in eligible_rows
                        for source_id in row.related_citation_ids
                    ]
                )
            )
            related_source_ids = [
                source_id
                for source_id in related_source_ids
                if source_id
                in (
                    direct_source_by_id
                    if is_direct_rewrite
                    else admitted_source_by_id
                )
                and source_id not in set(source_ids)
            ]
            structured_result_ids = list(
                dict.fromkeys(
                    metadata.structured_result_ids if metadata is not None else []
                )
            )
            if (
                rewrite_type is RewriteType.EVIDENCE_BACKED
                and not source_ids
                and not structured_result_ids
            ):
                if is_direct_rewrite:
                    # Answer-only Direct judgments are valid, but they are not
                    # public evidence-backed revisions because no URL source is
                    # available. Downgrade the public label instead of failing
                    # an otherwise valid job.
                    rewrite_type = RewriteType.JUDGMENT_DRIVEN
                else:
                    raise ResultProjectionError(
                        f"证据型修订段落 {paragraph_id} 缺少准入 Source"
                    )
            if rewrite_type in {
                RewriteType.JUDGMENT_DRIVEN,
                RewriteType.DOCUMENT_INTERNAL,
                RewriteType.SAFE_EDITORIAL,
            }:
                source_ids = []
            if metadata is not None and not metadata.hypothesis_ids:
                raise ResultProjectionError(
                    f"实质修订段落 {paragraph_id} 的 RewriteMetadata 缺少 Hypothesis"
                )
            hypothesis_id = (
                metadata.hypothesis_ids[0]
                if metadata is not None
                else eligible_rows[0].hypothesis_id
                if eligible_rows and eligible_rows[0].hypothesis_id
                else None
            )
            if metadata is None and not hypothesis_id:
                hypothesis_id = next(
                    (
                        candidate_id
                        for candidate_id, owner in hypothesis_owner.items()
                        if owner[1] == paragraph_id
                    ),
                    None,
                )
            if not hypothesis_id:
                raise ResultProjectionError(
                    f"实质修订段落 {paragraph_id} 缺少可追溯 Hypothesis"
                )
            owner = hypothesis_owner.get(hypothesis_id)
            if owner is None or owner[1] != paragraph_id:
                raise ResultProjectionError(
                    f"修订段落 {paragraph_id} 的 Hypothesis {hypothesis_id} 归属错误"
                )
            basis = _public_revision_basis(rewrite_type)
            revision_id = f"rev_{len(revisions) + 1:03d}"
            revision_by_paragraph[paragraph_id] = revision_id
            revision_text_by_paragraph[paragraph_id] = proposed_text
            if metadata is None:
                legacy_revision_paragraph_ids.add(paragraph_id)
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
                    reason=_public_revision_reason(metadata, rewrite_type),
                    basis=basis,
                    source_ids=source_ids,
                    related_source_ids=related_source_ids,
                    structured_result_ids=structured_result_ids,
                )
            )

        # Every substantive revision receives a diagnosis tied to the exact
        # hypothesis that authorised it.  A paragraph hypothesis may legitimately
        # have no Argument; an Argument hypothesis must preserve its real owner.
        paragraph_by_id = {row.paragraph_id: row for row in paragraphs}
        revision_by_paragraph_id = {row.paragraph_id: row for row in revisions}
        for paragraph_id, revision_id in revision_by_paragraph.items():
            revision = revision_by_paragraph_id[paragraph_id]
            hypothesis_id = revision.hypothesis_id
            if not hypothesis_id:
                raise ResultProjectionError(
                    f"实质修订段落 {paragraph_id} 缺少可追溯 Hypothesis"
                )
            if any(
                diagnosis.hypothesis_id == hypothesis_id
                for diagnosis in diagnoses
            ):
                continue
            if paragraph_id in legacy_revision_paragraph_ids and any(
                diagnosis.paragraph_id == paragraph_id for diagnosis in diagnoses
            ):
                continue
            owner = hypothesis_owner.get(hypothesis_id)
            if owner is None or owner[1] != paragraph_id:
                raise ResultProjectionError(
                    f"修订段落 {paragraph_id} 的 Hypothesis {hypothesis_id} 归属错误"
                )
            owner_argument_id, _ = owner
            argument = argument_by_id.get(owner_argument_id) if owner_argument_id else None
            paragraph = paragraph_by_id[paragraph_id]
            direct_decision = direct_decisions.get(hypothesis_id)
            target_text = (
                direct_decision.target_text
                if direct_decision is not None
                and direct_decision.target_text
                and _normalized_text(direct_decision.target_text)
                in _normalized_text(paragraph.original_content)
                else argument.source_anchor
                if argument is not None
                and argument.source_anchor
                and _normalized_text(argument.source_anchor)
                in _normalized_text(paragraph.original_content)
                else paragraph.original_content.strip()
            )
            decision = decisions.get(hypothesis_id)
            if decision is not None:
                verdict = decision.effective_verdict
                diagnosis_confidence = decision.confidence
            else:
                verdict, diagnosis_confidence = _direct_diagnosis_verdict(
                    direct_decision
                )
            diagnosis_id = f"diag_{len(diagnoses) + 1:03d}"
            source_ids = list(revision.source_ids)
            related_source_ids = list(revision.related_source_ids)
            origin = (
                "ARGUMENT_HYPOTHESIS"
                if owner_argument_id is not None
                else "PARAGRAPH_HYPOTHESIS"
            )
            diagnoses.append(
                DiagnosisItem(
                    diagnosis_id=diagnosis_id,
                    section_id=paragraph_section.get(paragraph_id),
                    paragraph_id=paragraph_id,
                    argument_id=owner_argument_id,
                    hypothesis_id=hypothesis_id,
                    diagnosis_origin=origin,
                    target_text=target_text,
                    finding_type=FindingType.OPTIMIZATION,
                    tag=DiagnosisTag(
                        code=(
                            "EVIDENCE_REVISION"
                            if source_ids
                            else "JUDGMENT_CAUTION"
                            if owner_argument_id is not None
                            else "PARAGRAPH_STRUCTURE"
                        ),
                        name=(
                            "证据修订"
                            if source_ids
                            else "审慎修订"
                            if owner_argument_id is not None
                            else "结构优化"
                        ),
                    ),
                    status=DiagnosisStatus.OPTIMIZE,
                    status_name="优化",
                    title=(
                        "基于证据修订"
                        if source_ids
                        else "基于裁决审慎修订"
                        if owner_argument_id is not None
                        else "表达与结构优化"
                    ),
                    content=(
                        _public_diagnosis_content(
                            decision,
                            revision.reason,
                            target_text,
                        )[:300]
                        if decision is not None
                        else revision.reason[:300]
                    ),
                    effective_verdict=verdict.value.upper(),
                    confidence=diagnosis_confidence,
                    source_ids=source_ids,
                    related_source_ids=related_source_ids,
                    revision_id=revision_id,
                )
            )
            diagnosis_ids_by_paragraph.setdefault(paragraph_id, []).append(
                diagnosis_id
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
        } | {
            source_id
            for diagnosis in diagnoses
            for source_id in diagnosis.related_source_ids
        } | {
            source_id for revision in revisions for source_id in revision.source_ids
        } | {
            source_id
            for revision in revisions
            for source_id in revision.related_source_ids
        }
        sources = [
            _source_dto(source)
            for source_id, source in renderable_source_by_id.items()
            if source_id in referenced_source_ids
        ]
        warnings = _warnings_from_state(state)
        raw_retrieval_diagnostics = state.get("retrieval_diagnostics") or {}
        if hasattr(raw_retrieval_diagnostics, "model_dump"):
            raw_retrieval_diagnostics = raw_retrieval_diagnostics.model_dump(mode="json")
        flow_metrics = {
            **dict(raw_retrieval_diagnostics),
            **dict(state.get("rewrite_diagnostics") or {}),
        }
        structured_snapshots = [
            StructuredSnapshotResult.model_validate(row)
            for row in list(state.get("structured_snapshots") or [])
        ]
        flow_metrics["structured_revision_reference_count"] = sum(
            len(row.structured_result_ids) for row in revisions
        )
        affected_count = sum(
            row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
            for row in result_paragraphs
        )
        accepted_paragraph_ids = {row.paragraph_id for row in revisions}
        accepted_metadata = [
            metadata
            for paragraph_id, metadata in rewrite_metadata.items()
            if paragraph_id in accepted_paragraph_ids
        ]
        actual_external_evidence_count = sum(
            row.rewrite_type is RewriteType.EVIDENCE_BACKED
            and bool(row.source_ids or row.structured_result_ids)
            for row in revisions
        )
        actual_document_constrained_count = sum(
            row.rewrite_type is RewriteType.DOCUMENT_INTERNAL for row in revisions
        )
        actual_semantic_locked_count = sum(
            row.rewrite_execution_kind
            is RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
            for row in accepted_metadata
        )
        actual_internal_calculation_count = sum(
            row.rewrite_execution_kind
            is RewriteExecutionKind.INTERNAL_VERIFIED_REWRITE
            for row in accepted_metadata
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
                internal_claim_count=int(flow_metrics.get("internal_claim_count", 0)),
                external_search_task_count=int(flow_metrics.get("external_search_task_count", 0)),
                web_search_call_count=int(flow_metrics.get("web_search_call_count", 0)),
                web_search_success_count=int(
                    flow_metrics.get("web_search_success_count", flow_metrics.get("ai_search_success_count", 0))
                ),
                structured_scene_llm_call_count=int(flow_metrics.get("structured_scene_llm_call_count", 0)),
                structured_tool_call_count=int(flow_metrics.get("structured_tool_call_count", 0)),
                structured_provisional_count=int(flow_metrics.get("structured_provisional_count", 0)),
                structured_judgment_selected_count=int(flow_metrics.get("structured_judgment_selected_count", 0)),
                structured_redis_write_attempt_count=int(flow_metrics.get("structured_redis_write_attempt_count", 0)),
                structured_redis_write_success_count=int(flow_metrics.get("structured_redis_write_success_count", 0)),
                structured_redis_write_failure_count=int(flow_metrics.get("structured_redis_write_failure_count", 0)),
                structured_final_snapshot_count=len(structured_snapshots),
                structured_revision_reference_count=int(flow_metrics.get("structured_revision_reference_count", 0)),
                structured_snapshot_count=int(flow_metrics.get("structured_snapshot_count", 0)),
                structured_no_match_count=int(flow_metrics.get("structured_no_match_count", 0)),
                structured_no_data_count=int(flow_metrics.get("structured_no_data_count", 0)),
                judgment_decision_count=int(flow_metrics.get("judgment_decision_count", 0)),
                judgment_keep_count=int(flow_metrics.get("judgment_keep_count", 0)),
                judgment_rewrite_count=int(flow_metrics.get("judgment_rewrite_count", 0)),
                rewrite_call_count=int(flow_metrics.get("rewrite_call_count", 0)),
                rewrite_success_count=int(flow_metrics.get("rewrite_success_count", 0)),
                rewrite_validation_rejection_count=int(
                    flow_metrics.get("rewrite_validation_rejection_count", 0)
                ),
                title_removed_rejection_count=int(flow_metrics.get("title_removed_rejection_count", 0)),
                excessive_deletion_rejection_count=int(flow_metrics.get("excessive_deletion_rejection_count", 0)),
                core_content_dropped_rejection_count=int(flow_metrics.get("core_content_dropped_rejection_count", 0)),
                protected_value_changed_rejection_count=int(flow_metrics.get("protected_value_changed_rejection_count", 0)),
                stricter_local_requirement_weakened_rejection_count=int(
                    flow_metrics.get(
                        "stricter_local_requirement_weakened_rejection_count", 0
                    )
                ),
                unsupported_numeric_addition_rejection_count=int(
                    flow_metrics.get("unsupported_numeric_addition_rejection_count", 0)
                ),
                unsupported_external_fact_rejection_count=int(flow_metrics.get("unsupported_external_fact_rejection_count", 0)),
                unsupported_course_content_rejection_count=int(
                    flow_metrics.get("unsupported_course_content_rejection_count", 0)
                ),
                normative_strength_changed_rejection_count=int(flow_metrics.get("normative_strength_changed_rejection_count", 0)),
                insubstantive_rewrite_rejection_count=int(flow_metrics.get("insubstantive_rewrite_rejection_count", 0)),
                user_prompt_present_count=int(
                    flow_metrics.get("user_prompt_present_count", 0)
                ),
                web_source_count_before_blacklist=int(flow_metrics.get("web_source_count_before_blacklist", 0)),
                web_source_count_after_blacklist=int(flow_metrics.get("web_source_count_after_blacklist", 0)),
                web_source_blacklist_rejection_count=int(flow_metrics.get("web_source_blacklist_rejection_count", 0)),
                web_source_blacklist_rejection_by_reason=dict(flow_metrics.get("web_source_blacklist_rejection_by_reason") or {}),
                blacklisted_source_rejection_count=int(flow_metrics.get("blacklisted_source_rejection_count", 0)),
                source_applicability_rejection_count=int(flow_metrics.get("source_applicability_rejection_count", 0)),
                source_applicability_rejection_by_reason=dict(flow_metrics.get("source_applicability_rejection_by_reason") or {}),
                internal_claim_rewrite_count=int(flow_metrics.get("internal_claim_rewrite_count", 0)),
                judgment_ms=int(flow_metrics.get("judgment_ms", 0)),
                rewrite_ms=int(flow_metrics.get("rewrite_ms", 0)),
                parallel_retrieval_ms=int(flow_metrics.get("parallel_retrieval_ms", 0)),
                total_ms=int(
                    dict(state.get("timings_ms") or {}).get(
                        "total_ms", flow_metrics.get("total_ms", 0)
                    )
                ),
                generated_external_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("generated_external_hypothesis_count", 0)),
                generated_internal_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("generated_internal_hypothesis_count", 0)),
                generated_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("generated_hypothesis_count", 0)),
                generated_hypothesis_paragraph_count=int(dict(state.get("rewrite_diagnostics") or {}).get("generated_hypothesis_paragraph_count", 0)),
                searched_hypothesis_count=max(
                    int(
                        dict(state.get("rewrite_diagnostics") or {}).get(
                            "searched_hypothesis_count", 0
                        )
                    ),
                    direct_external_decision_count,
                ),
                internally_verified_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("internally_verified_hypothesis_count", 0)),
                judged_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("judged_hypothesis_count", 0)),
                actionable_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("actionable_hypothesis_count", 0)),
                decision_actionable_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("decision_actionable_hypothesis_count", 0)),
                decision_action_rate=float(dict(state.get("rewrite_diagnostics") or {}).get("decision_action_rate", 0.0)),
                applied_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("applied_hypothesis_count", 0)),
                applied_external_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("applied_external_hypothesis_count", 0)),
                applied_internal_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("applied_internal_hypothesis_count", 0)),
                hypothesis_action_rate=float(dict(state.get("rewrite_diagnostics") or {}).get("hypothesis_action_rate", 0.0)),
                external_hypothesis_action_rate=float(dict(state.get("rewrite_diagnostics") or {}).get("external_hypothesis_action_rate", 0.0)),
                internal_hypothesis_action_rate=float(dict(state.get("rewrite_diagnostics") or {}).get("internal_hypothesis_action_rate", 0.0)),
                hypothesis_driven_rewrite_paragraph_count=int(dict(state.get("rewrite_diagnostics") or {}).get("hypothesis_driven_rewrite_paragraph_count", 0)),
                hypothesis_paragraph_coverage=float(dict(state.get("rewrite_diagnostics") or {}).get("hypothesis_paragraph_coverage", 0.0)),
                hypothesis_content_coverage=float(dict(state.get("rewrite_diagnostics") or {}).get("hypothesis_content_coverage", 0.0)),
                substantive_without_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("substantive_without_hypothesis_count", 0)),
                substantive_rewrite_count=len(revisions),
                rewrite_coverage_rate=(
                    len(revisions) / len(result_paragraphs)
                    if result_paragraphs
                    else 0.0
                ),
                claim_type_counts=dict(dict(state.get("rewrite_diagnostics") or {}).get("claim_type_counts") or {}),
                claim_type_classification_failure_count=int(dict(state.get("rewrite_diagnostics") or {}).get("claim_type_classification_failure_count", 0)),
                policy_counts=dict(dict(state.get("rewrite_diagnostics") or {}).get("policy_counts") or {}),
                policy_attempt_counts=dict(dict(state.get("rewrite_diagnostics") or {}).get("policy_attempt_counts") or {}),
                policy_success_counts=dict(dict(state.get("rewrite_diagnostics") or {}).get("policy_success_counts") or {}),
                policy_rejection_counts=dict(dict(state.get("rewrite_diagnostics") or {}).get("policy_rejection_counts") or {}),
                normative_strength_weakened_reject_count=int(dict(state.get("rewrite_diagnostics") or {}).get("normative_strength_weakened_reject_count", 0)),
                configuration_value_changed_reject_count=int(dict(state.get("rewrite_diagnostics") or {}).get("configuration_value_changed_reject_count", 0)),
                form_field_changed_reject_count=int(dict(state.get("rewrite_diagnostics") or {}).get("form_field_changed_reject_count", 0)),
                metadata_changed_reject_count=int(dict(state.get("rewrite_diagnostics") or {}).get("metadata_changed_reject_count", 0)),
                internal_calculation_count=int(dict(state.get("rewrite_diagnostics") or {}).get("internal_calculation_count", 0)),
                internal_calculation_consistent_count=int(dict(state.get("rewrite_diagnostics") or {}).get("internal_calculation_consistent_count", 0)),
                internal_calculation_inconsistent_count=int(dict(state.get("rewrite_diagnostics") or {}).get("internal_calculation_inconsistent_count", 0)),
                internal_calculation_uncomputable_count=int(dict(state.get("rewrite_diagnostics") or {}).get("internal_calculation_uncomputable_count", 0)),
                paragraph_consistency_check_count=int(dict(state.get("rewrite_diagnostics") or {}).get("paragraph_consistency_check_count", 0)),
                paragraph_consistency_failure_count=int(dict(state.get("rewrite_diagnostics") or {}).get("paragraph_consistency_failure_count", 0)),
                actionable_primary_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("actionable_primary_hypothesis_count", 0)),
                primary_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("primary_hypothesis_count", 0)),
                safe_rewrite_attempt_count=int(dict(state.get("rewrite_diagnostics") or {}).get("safe_rewrite_attempt_count", 0)),
                rewrite_llm_call_count=int(dict(state.get("rewrite_diagnostics") or {}).get("rewrite_llm_call_count", 0)),
                action_executor_call_count=int(dict(state.get("rewrite_diagnostics") or {}).get("action_executor_call_count", 0)),
                unified_rewrite_candidate_count=int(dict(state.get("rewrite_diagnostics") or {}).get("unified_rewrite_candidate_count", 0)),
                unified_rewrite_first_pass_success_count=int(dict(state.get("rewrite_diagnostics") or {}).get("unified_rewrite_first_pass_success_count", 0)),
                unified_rewrite_first_pass_success_rate=(
                    float(dict(state.get("rewrite_diagnostics") or {}).get("unified_rewrite_first_pass_success_count", 0))
                    / float(dict(state.get("rewrite_diagnostics") or {}).get("unified_rewrite_candidate_count", 0))
                    if int(dict(state.get("rewrite_diagnostics") or {}).get("unified_rewrite_candidate_count", 0))
                    else 0.0
                ),
                unified_rewrite_repair_call_count=int(dict(state.get("rewrite_diagnostics") or {}).get("unified_rewrite_repair_call_count", 0)),
                unified_rewrite_repair_success_count=int(dict(state.get("rewrite_diagnostics") or {}).get("unified_rewrite_repair_success_count", 0)),
                policy_preserve_count=int(dict(state.get("rewrite_diagnostics") or {}).get("policy_preserve_count", 0)),
                preserve_exact_count=int(dict(state.get("rewrite_diagnostics") or {}).get("preserve_exact_count", 0)),
                semantic_locked_rewrite_count=actual_semantic_locked_count,
                external_evidence_rewrite_count=actual_external_evidence_count,
                web_citation_grounded_hypothesis_count=int(
                    dict(state.get("rewrite_diagnostics") or {}).get(
                        "web_citation_grounded_hypothesis_count", 0
                    )
                ),
                web_citation_grounded_rewrite_count=int(
                    dict(state.get("rewrite_diagnostics") or {}).get(
                        "web_citation_grounded_rewrite_count", 0
                    )
                ),
                web_citation_to_rewrite_rate=float(
                    dict(state.get("rewrite_diagnostics") or {}).get(
                        "web_citation_to_rewrite_rate", 0.0
                    )
                ),
                document_constrained_rewrite_count=actual_document_constrained_count,
                internal_calculation_rewrite_count=actual_internal_calculation_count,
                safe_rewrite_limit_reached=bool(dict(state.get("rewrite_diagnostics") or {}).get("safe_rewrite_limit_reached", False)),
                target_not_reached_reason=str(dict(state.get("rewrite_diagnostics") or {}).get("target_not_reached_reason", "")),
            ),
            outline=outline,
            paragraphs=result_paragraphs,
            diagnoses=diagnoses,
            revisions=revisions,
            sources=sources,
            structured_snapshots=structured_snapshots,
            warnings=warnings,
        )
        result = align_revision_pairs(result)
        validate_result_integrity(result, state)
        return result


__all__ = [
    "DiagnosisResultProjector",
    "ResultProjectionError",
    "align_revision_pairs",
    "validate_result_integrity",
]
