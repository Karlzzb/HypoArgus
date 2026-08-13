"""Deterministic V10 projection from PipelineState to the public Result DTO."""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import UTC, datetime
from difflib import SequenceMatcher
from typing import Any

from agents.judgment.paragraph import (
    _pass_explanation as _judgment_pass_explanation,
)
from agents.judgment.paragraph import (
    _repair_pass_explanation as _judgment_repair_pass_explanation,
)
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
    EvidenceOutcome,
    EvidenceVerdict,
    Hypothesis,
    HypothesisOrigin,
    ParagraphRecord,
    ParagraphJudgmentDecision,
    ParagraphJudgmentDecisionKind,
    ParagraphJudgmentRewriteType,
    ProgramContext,
    RewriteEligibility,
    RewriteExecutionKind,
    SearchRewriteDecision,
    SearchRewriteType,
    SemanticRevisionContract,
    SemanticVerificationStatus,
    VerificationRoute,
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


def _normalize_final_structured_snapshots(rows: list[object]) -> list[dict[str, Any]]:
    """Return only Redis-persisted Structured snapshots safe for public DTOs.

    Retrieval emits provisional successful rows before Judgment selects and
    persists them.  Those rows intentionally have no ``redis_key`` and may lack
    public-only metadata such as ``data_type``.  They must never be projected as
    final snapshots.  Older persisted rows with a missing ``data_type`` are
    normalized conservatively instead of failing an otherwise valid job.
    """

    normalized_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw in rows:
        if hasattr(raw, "model_dump"):
            row = raw.model_dump(mode="json")
        elif isinstance(raw, dict):
            row = dict(raw)
        else:
            continue

        if str(row.get("status") or "SUCCESS").upper() != "SUCCESS":
            continue
        structured_result_id = str(row.get("structured_result_id") or "").strip()
        redis_key = str(row.get("redis_key") or "").strip()
        paragraph_id = str(row.get("paragraph_id") or "").strip()
        scenario_key = str(row.get("scenario_key") or "").strip()
        if not (structured_result_id and redis_key and paragraph_id and scenario_key):
            # Provisional/unpersisted or malformed rows are diagnostic state, not
            # public StructuredSnapshotResult objects.
            continue
        if structured_result_id in seen_ids:
            continue

        data_type = str(row.get("data_type") or "").strip().upper()
        if data_type not in {"SCALAR", "LIST", "TABLE"}:
            row_count = int(row.get("row_count") or 0)
            column_count = int(row.get("column_count") or 0)
            if column_count > 1 or row_count > 1:
                data_type = "TABLE"
            elif row_count == 1:
                data_type = "SCALAR"
            else:
                data_type = "LIST"

        row.update(
            {
                "structured_result_id": structured_result_id,
                "redis_key": redis_key,
                "paragraph_id": paragraph_id,
                "scenario_key": scenario_key,
                "data_type": data_type,
                "task_ids": list(row.get("task_ids") or []),
                "tool_name": str(row.get("tool_name") or ""),
                "status": "SUCCESS",
                "query_summary": str(row.get("query_summary") or ""),
                "result_summary": str(row.get("result_summary") or row.get("summary") or ""),
                "summary": str(row.get("summary") or row.get("result_summary") or ""),
                "row_count": int(row.get("row_count") or 0),
                "column_count": int(row.get("column_count") or 0),
                "page_size": int(row.get("page_size") or 100),
                "page_count": int(row.get("page_count") or 0),
            }
        )
        normalized_rows.append(row)
        seen_ids.add(structured_result_id)
    return normalized_rows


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


def _semantic_contract_owner_map(
    state: dict[str, Any],
    paragraphs: list[ParagraphRecord],
) -> dict[str, tuple[str | None, str]]:
    """Expose deterministic contract diagnoses as paragraph-owned hypotheses."""

    paragraph_ids = {row.paragraph_id for row in paragraphs}
    owners: dict[str, tuple[str | None, str]] = {}
    for paragraph_id, raw in dict(
        state.get("semantic_revision_contracts") or {}
    ).items():
        contract = (
            raw
            if isinstance(raw, SemanticRevisionContract)
            else SemanticRevisionContract.model_validate(raw)
        )
        owner_paragraph_id = str(paragraph_id)
        if contract.plan.paragraph_id != owner_paragraph_id:
            raise ResultProjectionError(
                f"Semantic contract {contract.plan.contract_id} paragraph ownership mismatch"
            )
        if owner_paragraph_id not in paragraph_ids:
            raise ResultProjectionError(
                f"Semantic contract {contract.plan.contract_id} references unknown paragraph"
            )
        for diagnosis_id in contract.plan.diagnosis_ids:
            owners[str(diagnosis_id)] = (None, owner_paragraph_id)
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


_GENERIC_EXPLANATION_MARKERS = (
    "根据已核验资料",
    "局部补充、限定或澄清",
    "已核验的外部资料",
    "原文内容与文内一致性检查",
    "在保持原意的前提下",
    "优化了表达和逻辑",
    "进行了适当调整",
    "相关完整表述",
    "依据原文内部工作项与段落一致性检查",
    "已移除或恢复校验发现的高风险改动",
    "已采用事实封闭的保守编辑",
    "最终仅整理原文已有句式、标点或衔接",
    "开展结构、语义衔接与重复表达检查",
    "最终修订只处理这些既有内容的组织和表达",
)

_USER_FACING_TECHNICAL_PATTERNS = (
    r"\bSECTION_BLOCK\b",
    r"\bHEADING\b",
    r"层级标识\s*#{1,6}",
    r"事项\s*\d+\s*[:：]?",
    r"内部主张",
    r"\binternal\s+claim\b",
    r"\b(?:peh|h)-[a-z0-9]+\b",
    r"\bsr_[a-z0-9]+\b",
    r"\bjob_[a-z0-9]+:task:\d+\b",
    r"\btask[_:-][a-z0-9:_-]+\b",
    r"\bcandidate[_:-][a-z0-9:_-]+\b",
    r"\bscenario[_:-]?[a-z0-9_-]+\b",
    r"\bquery_[a-z0-9_]+\b",
    r"\b(?:hypothesis|candidate|task|scenario|tool|structured_result)_(?:id|name)\s*[:=][^，。；\s]+",
    r"\bredis(?:_key|\s+key)?\s*[:=][^，。；\s]+",
    r"\bhypoargus:structured:[^\s，。；]+",
    r"\bDOCUMENT_INTERNAL\b",
    r"\bValidator\b",
    r"\bfallback\b",
    r"\bfact_closed\b",
    r"\bvalidator_subrule\b",
    r"事实封闭修订",
    r"内部意见指出",
    r"内部建议指出",
    r"候选(?:内容|文本|结果|改动|中)",
    r"(?:高风险|不安全)改动",
    r"校验(?:发现|结果|规则|问题|子规则)",
    r"(?:无法安全保留|超出来源可写范围)",
    r"(?:已撤回|被撤回)",
)

_PASS_PRESERVATION_CONCLUSION_RE = re.compile(
    r"(?:因此)?(?:建议)?(?:完整)?保留(?:原文|原标题|原表|原清单)|"
    r"(?:无需|无须)(?:修改|调整)|建议维持现有表述"
)


def _deduplicate_user_facing_sentences(value: str) -> str:
    sentences = [
        row.strip()
        for row in re.findall(r"[^。！？]+[。！？]?", value or "")
        if row.strip()
    ]
    seen: set[str] = set()
    preservation_seen = False
    result: list[str] = []
    for sentence in sentences:
        normalized = re.sub(r"[\s，。；：、！？]", "", sentence)
        if not normalized or normalized in seen:
            continue
        is_preservation = bool(_PASS_PRESERVATION_CONCLUSION_RE.search(sentence))
        if is_preservation and preservation_seen:
            continue
        seen.add(normalized)
        preservation_seen = preservation_seen or is_preservation
        result.append(sentence if sentence[-1] in "。！？" else f"{sentence}。")
    return "".join(result)


def _deduplicate_user_facing_clauses(value: str) -> str:
    sentences = re.findall(r"[^。！？]+[。！？]?", value or "")
    cleaned: list[str] = []
    for sentence in sentences:
        ending = sentence[-1] if sentence and sentence[-1] in "。！？" else ""
        body = sentence[:-1] if ending else sentence
        clauses = [row.strip(" ，；：") for row in re.split(r"[；]+", body) if row.strip(" ，；：")]
        unique: list[str] = []
        for clause in clauses:
            clause = re.sub(
                r"^(但|但是|然而)[，、]?",
                "",
                clause,
            ) if not unique else clause
            clause = re.sub(
                r"(异地来源只能保留为有归属的参考)[，；]\1",
                r"\1",
                clause,
            )
            normalized = re.sub(r"[\s，。；：、！？]", "", clause)
            if not normalized or any(
                normalized == re.sub(r"[\s，。；：、！？]", "", existing)
                for existing in unique
            ):
                continue
            unique.append(clause)
        if unique:
            cleaned.append("；".join(unique) + (ending or "。"))
    return "".join(cleaned)


def _sanitize_user_facing_text(value: object) -> tuple[str, int]:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    replacements = {
        "SECTION_BLOCK": "章节内容",
        "HEADING": "章节标题",
        "内部主张": "原文内部问题",
        "internal claim": "原文内部问题",
    }
    changed = 0
    for old, new in replacements.items():
        count = text.count(old)
        if count:
            text = text.replace(old, new)
            changed += count
    text, count = re.subn(r"层级标识\s*#{1,6}", "标题层级", text)
    changed += count
    text, count = re.subn(r"(?m)(^|[\s“\"（(])#{1,6}\s*", r"\1", text)
    changed += count
    text, count = re.subn(r"#{2,6}", "", text)
    changed += count
    text, count = re.subn(
        r"(^|[。；])\s*(?:搜索(?:结果|摘要)?|信息名称|附件\s*\d+)\s*[:：]?",
        r"\1",
        text,
    )
    changed += count
    for pattern in _USER_FACING_TECHNICAL_PATTERNS[3:]:
        text, count = re.subn(pattern, "", text, flags=re.IGNORECASE)
        changed += count
    text, count = re.subn(
        r"\[\s*\{.*?\}\s*(?:,\s*\{.*?\}\s*)*\]",
        "结构化样本结果",
        text,
    )
    changed += count
    text, count = re.subn(r"\{\s*\"[^\n]{20,}?\}", "结构化样本结果", text)
    changed += count
    text = re.sub(r"([，；：])\s*[，；：]+", r"\1", text)
    text = text.replace("所选公开资料所选公开资料", "所选公开资料")
    text = re.sub(r"^(?:但|但是|然而)[，、]?", "", text)
    text = re.sub(r"“\s*”|\"\s*\"", "", text)
    text = re.sub(r"\s+([，。；：])", r"\1", text)
    text = re.sub(r"([，；：])([。])", r"\2", text)
    text = text.strip(" ，；：")
    if text.count("“") != text.count("”"):
        text = text.replace("“", "").replace("”", "")
        changed += 1
    if text.count('"') % 2:
        text = text.replace('"', "")
        changed += 1
    if text.count("'") % 2:
        text = text.replace("'", "")
        changed += 1
    if text.endswith(("……", "...")):
        text = text.rstrip("…. ")
        changed += 1
    text, count = re.subn(r"。\s*[”\"]\s*。", "”。", text)
    changed += count
    clause_deduplicated = _deduplicate_user_facing_clauses(text)
    if clause_deduplicated != text:
        changed += 1
        text = clause_deduplicated
    deduplicated = _deduplicate_user_facing_sentences(text)
    if deduplicated != text:
        changed += 1
        text = deduplicated
    if text and text[-1] not in "。！？":
        text = f"{text.rstrip('，；：')}。"
    return text, changed


def _clip_complete_clause(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    units = [
        row.strip()
        for row in re.findall(r"[^，。！？；：]+[，。！？；：]?", value)
        if row.strip()
    ]
    selected: list[str] = []
    used = 0
    for unit in units:
        candidate = unit if unit[-1] in "，。！？；：" else f"{unit}。"
        if len(candidate) > limit:
            continue
        if selected and used + len(candidate) > limit:
            break
        selected.append(candidate)
        used += len(candidate)
    result = "".join(selected).rstrip("，；：")
    if result and result[-1] not in "。！？":
        result = f"{result}。"
    return result


def _complete_user_facing_text(value: object, limit: int) -> tuple[str, int, bool]:
    text, sanitized_count = _sanitize_user_facing_text(value)
    if len(text) <= limit:
        return text, sanitized_count, False
    sentences = [
        row.strip()
        for row in re.findall(r"[^。！？；]+[。！？；]?", text)
        if row.strip()
    ]
    clauses = [
        row.strip()
        for row in re.findall(r"[^，。！？；]+[，。！？；]?", text)
        if row.strip()
    ]
    selected: list[str] = []
    if sentences:
        selected.extend(sentences[:2])
    for markers in (
        ("建议", "本次", "因此", "无须", "无需", "应当"),
        ("保留", "保持", "不能", "不得", "不代表", "不新增"),
    ):
        preferred = next(
            (clause for clause in clauses if any(marker in clause for marker in markers)),
            "",
        )
        if preferred:
            selected.append(preferred)
    if sentences:
        selected.append(sentences[-1])
    selected = sorted(
        dict.fromkeys(selected),
        key=lambda piece: text.find(piece),
    )
    if not selected:
        selected = [text]
    allowance = max(28, (limit - 2) // len(selected))
    compact = "".join(_clip_complete_clause(sentence, allowance) for sentence in selected)
    if len(compact) > limit:
        compact = _clip_complete_clause(compact, limit)
    compact, extra_sanitized = _sanitize_user_facing_text(compact)
    return compact, sanitized_count + extra_sanitized, True


def _contains_user_facing_technical_text(value: str) -> bool:
    return any(re.search(pattern, value or "", flags=re.IGNORECASE) for pattern in _USER_FACING_TECHNICAL_PATTERNS) or bool(
        re.search(r"\[\s*\{|\{\s*\"", value or "")
    )


def _explanation_excerpt(value: object, limit: int = 76) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip(" ，。；：、")
    if len(text) <= limit:
        return text
    complete = _clip_complete_clause(text, limit).strip(" ，。；：、")
    return complete or "相关完整表述"


def _is_generic_explanation(value: str) -> bool:
    text = re.sub(r"\s+", "", value or "")
    unconditional = (
        "相关完整表述",
        "依据原文内部工作项与段落一致性检查",
    )
    return (
        not text
        or any(marker in text for marker in unconditional)
        or (
            len(text) <= 72
            and any(
                marker.replace(" ", "") in text
                for marker in _GENERIC_EXPLANATION_MARKERS
            )
        )
    )


def _paragraph_explanation_topic(value: str) -> str:
    heading = next(
        (
            re.sub(r"^#{1,6}\s*", "", line.strip()).strip(" ，。；：、")
            for line in (value or "").splitlines()
            if line.strip().startswith("#")
        ),
        "",
    )
    if heading:
        return heading
    units = [
        row.strip(" ，。；：、")
        for row in re.split(r"[。！？；\n]+", value or "")
        if row.strip(" ，。；：、")
    ]
    if not units:
        return "本段内容"
    clauses = [
        row.strip(" ，。；：、")
        for row in re.split(r"[，,：:]+", units[0])
        if row.strip(" ，。；：、")
    ]
    return next((row for row in clauses if 4 <= len(row) <= 36), "本段核心内容")


def _paragraph_basis_anchors(value: str, maximum: int = 2) -> list[str]:
    body = re.sub(r"(?m)^\s*#{1,6}\s*[^\n]+\n?", "", value or "", count=1)
    units = [
        row.strip(" ，。；：、")
        for row in re.split(r"[。！？；\n]+", body)
        if row.strip(" ，。；：、")
    ]
    anchors: list[str] = []
    for unit in units:
        clauses = [
            row.strip(" ，。；：、")
            for row in re.split(r"[，,：:]+", unit)
            if row.strip(" ，。；：、")
        ]
        candidate = next((row for row in clauses if 6 <= len(row) <= 52), "")
        if candidate and candidate not in anchors:
            anchors.append(candidate)
        if len(anchors) >= maximum:
            break
    return anchors


def _change_fragments(original_text: str, proposed_text: str) -> tuple[str, str]:
    """Return complete changed units; never manufacture a sliced fragment."""

    def containing_unit(text: str, start: int, end: int) -> str:
        left = max((text.rfind(mark, 0, start) for mark in "\n。！？；，"), default=-1)
        right_candidates = [
            position
            for mark in "\n。！？；，"
            if (position := text.find(mark, max(start, end))) >= 0
        ]
        right = min(right_candidates) + 1 if right_candidates else len(text)
        unit = text[left + 1 : right].strip(" \r\n，。；：、")
        return unit if 4 <= len(unit) <= 58 else ""

    matcher = SequenceMatcher(a=original_text or "", b=proposed_text or "", autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        raw_old = (original_text or "")[i1:i2]
        raw_new = (proposed_text or "")[j1:j2]
        meaningful = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", f"{raw_old}{raw_new}")
        if not meaningful:
            continue
        old = containing_unit(original_text or "", i1, i2)
        new = containing_unit(proposed_text or "", j1, j2)
        if old and new:
            return old, new
    return "", ""


def _diff_profile(original_text: str, proposed_text: str) -> dict[str, object]:
    def units(value: str) -> list[str]:
        body = re.sub(r"(?m)^\s*#{1,6}\s*[^\n]+\n?", "", value or "", count=1)
        return [
            row.strip(" \r\n，。；：、")
            for row in re.split(r"[。！？；\n]+", body)
            if 6 <= len(row.strip(" \r\n，。；：、")) <= 72
        ]

    original_units = units(original_text)
    proposed_units = units(proposed_text)
    normalize = lambda value: re.sub(  # noqa: E731
        r"[^\u4e00-\u9fffA-Za-z0-9]", "", value or ""
    ).casefold()
    original_norms = [normalize(value) for value in original_units]
    proposed_norms = [normalize(value) for value in proposed_units]
    removed = [
        value for value, normalized in zip(original_units, original_norms, strict=False)
        if normalized not in set(proposed_norms)
    ]
    added = [
        value for value, normalized in zip(proposed_units, proposed_norms, strict=False)
        if normalized not in set(original_norms)
    ]
    original_heading = next(
        (line.strip() for line in original_text.splitlines() if line.strip().startswith("#")),
        "",
    )
    proposed_heading = next(
        (line.strip() for line in proposed_text.splitlines() if line.strip().startswith("#")),
        "",
    )
    return {
        "semantic_equal": _normalized_rewrite_text(original_text) == _normalized_rewrite_text(proposed_text),
        "original_units": original_units,
        "proposed_units": proposed_units,
        "removed": removed,
        "added": added,
        "title_changed": bool(original_heading and original_heading != proposed_heading),
    }


def _summary_matches_final_diff(
    summary: str,
    original_text: str,
    proposed_text: str,
) -> bool:
    profile = _diff_profile(original_text, proposed_text)
    if not summary or _contains_user_facing_technical_text(summary):
        return False
    if summary.count("“") != summary.count("”") or summary.count('"') % 2 or summary.count("'") % 2:
        return False
    if not profile["title_changed"] and re.search(r"(?:标题|题目).{0,12}(?:修改|调整|变更|替换|改为)", summary):
        return False
    added = list(profile["added"])
    removed = list(profile["removed"])
    if re.search(r"(?:补充|新增|增加|加入|引入)了", summary) and (not added or removed):
        return False
    if re.search(r"(?:删除|移除|删去)了", summary) and (not removed or added):
        return False
    if "拆分" in summary and len(list(profile["proposed_units"])) <= len(list(profile["original_units"])):
        return False
    if "合并" in summary and len(list(profile["proposed_units"])) >= len(list(profile["original_units"])):
        return False
    if profile["semantic_equal"] and re.search(r"补充|新增|增加|删除|移除|恢复.*(?:数值|要求)", summary):
        return False
    return True


def _fallback_revision_reason(
    original_text: str,
    proposed_text: str,
    metadata: RewriteMetadata | None = None,
    judgment: ParagraphJudgmentDecision | None = None,
) -> str:
    topic = _paragraph_explanation_topic(original_text)
    profile = _diff_profile(original_text, proposed_text)
    old, new = _change_fragments(original_text, proposed_text)
    issue = (
        judgment.diagnosis_title.strip()
        if judgment is not None and judgment.diagnosis_title
        else topic
    )
    issue, _ = _sanitize_user_facing_text(issue)
    issue = issue.rstrip("。") or topic
    if profile["semantic_equal"]:
        before = len(list(profile["original_units"]))
        after = len(list(profile["proposed_units"]))
        action = (
            "拆分了原文中的过载句，使既有信息分别成句"
            if after > before
            else "合并了语义紧密的句子，减少重复衔接"
            if before > after
            else "调整了标点、句界或段内停顿，未补充或删除实质内容"
        )
    elif old and new:
        action = f"将“{old}”调整为“{new}”"
    elif profile["added"] and not profile["removed"]:
        action = f"补充了“{list(profile['added'])[0]}”"
    elif profile["removed"] and not profile["added"]:
        action = f"删除了“{list(profile['removed'])[0]}”"
    elif profile["title_changed"]:
        action = "调整了标题，并同步保持正文主题一致"
    else:
        action = "重新组织了原文已有措辞与句间衔接"
    return (
        f"为处理“{issue}”所指向的问题，{action}；"
        "原有主体、数值、职责、适用范围和规范强度保持不变。"
    )


def _revision_reason(
    metadata: RewriteMetadata | None,
    judgment: ParagraphJudgmentDecision | None,
    original_text: str,
    proposed_text: str,
) -> tuple[str, bool]:
    applied = (
        metadata.applied_change_summary.strip()
        if metadata is not None
        else ""
    )
    has_future_plan_language = bool(
        re.search(r"计划(?:补充|调整|修改)|建议后续|拟通过|可考虑", applied)
    )
    used_fallback = bool(
        metadata is None
        or _is_generic_explanation(applied)
        or has_future_plan_language
        or _contains_user_facing_technical_text(applied)
        or not _summary_matches_final_diff(applied, original_text, proposed_text)
    )
    if used_fallback:
        reason = _fallback_revision_reason(
            original_text,
            proposed_text,
            metadata,
            judgment,
        )
        return reason, True
    if not any(marker in applied for marker in ("保留", "保持", "未改变", "不变")):
        protected = [
            _explanation_excerpt(value, 28)
            for value in (judgment.protected_constraints if judgment is not None else [])[:2]
            if value
        ]
        boundary = (
            f"受保护内容“{'、'.join(protected)}”保持不变"
            if protected
            else "未受影响的主体、明确数值、适用范围和规范强度保持不变"
        )
        applied = f"{applied.rstrip('。')}；{boundary}。"
    return applied, False


def _usable_basis_value(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip(" ，。；：、")
    if len(text) > 160:
        units = [
            row.strip(" ，。；：、")
            for row in re.split(r"[。！？；]+", text)
            if 6 <= len(row.strip(" ，。；：、")) <= 110
        ]
        text = "；".join(units[:2])
    if (
        len(text) < 6
        or "相关完整表述" in text
        or re.fullmatch(r"附件\s*\d*[:：]?", text)
        or _contains_user_facing_technical_text(text)
    ):
        return ""
    return text


def _basis_issue_from_judgment(
    judgment: ParagraphJudgmentDecision | None,
    paragraph: ParagraphRecord,
) -> str:
    candidates = [
        judgment.diagnosis_content if judgment is not None else "",
        judgment.revision_reason_plan if judgment is not None else "",
        judgment.diagnosis_title if judgment is not None else "",
    ]
    for value in candidates:
        clean, _ = _sanitize_user_facing_text(value)
        for sentence in re.findall(r"[^。！？；]+[。！？；]?", clean):
            sentence = sentence.strip(" ，。；：、")
            if 12 <= len(sentence) <= 100 and any(
                marker in sentence
                for marker in (
                    "长句", "重复", "衔接", "层次", "句式", "术语", "结构", "标点",
                    "缺口", "未说明", "未明确", "需要", "需", "证据", "依据",
                )
            ):
                return sentence
    anchors = _paragraph_basis_anchors(paragraph.original_content, maximum=1)
    return anchors[0] if anchors else _paragraph_explanation_topic(paragraph.original_content)


def _fallback_revision_basis(
    *,
    rewrite_type: RewriteType,
    paragraph: ParagraphRecord,
    judgment: ParagraphJudgmentDecision | None,
    source_ids: list[str],
    source_by_id: dict[str, Source],
    structured_result_ids: list[str],
    structured_by_id: dict[str, dict[str, Any]],
) -> str:
    contract = dict(
        judgment.metadata.get("evidence_scope_contract") or {}
        if judgment is not None
        else {}
    )
    claims = list(
        dict.fromkeys(
            claim
            for claim in (
                _usable_basis_value(value)
                for value in (contract.get("allowed_evidence_claims") or [])
            )
            if claim
        )
    )
    limitations = list(
        dict.fromkeys(
            limit
            for limit in (
                _usable_basis_value(value)
                for value in (contract.get("forbidden_transfers") or [])
            )
            if limit
        )
    )
    topic = _paragraph_explanation_topic(paragraph.original_content)
    if structured_result_ids:
        rows = [structured_by_id[value] for value in structured_result_ids if value in structured_by_id]
        if rows:
            row = rows[0]
            raw = row.get("result_summary") or row.get("summary")
            parsed_rows: list[dict[str, Any]] = []
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                except (TypeError, ValueError, json.JSONDecodeError):
                    parsed = None
                if isinstance(parsed, list):
                    parsed_rows = [value for value in parsed if isinstance(value, dict)]
                elif isinstance(parsed, dict):
                    parsed_rows = [parsed]
            months = sorted(
                str(value.get("publish_month"))
                for value in parsed_rows
                if value.get("publish_month")
            )
            industries = list(
                dict.fromkeys(
                    str(value.get("industry_name"))
                    for value in parsed_rows
                    if value.get("industry_name")
                )
            )
            counts = [
                int(value["job_count"])
                for value in parsed_rows
                if str(value.get("job_count") or "").isdigit()
            ]
            parts = []
            if months:
                parts.append(f"时间覆盖{months[0]}至{months[-1]}")
            if industries:
                parts.append(f"涉及{_explanation_excerpt('、'.join(industries), 42)}")
            if counts:
                parts.append(f"展示样本共{sum(counts)}条")
            result = "，".join(parts) or f"当前查询返回{int(row.get('row_count') or 0)}条样本记录"
            dimensions = list(
                dict(contract.get("scope_constraints") or {}).get(
                    "structured_dimensions", []
                )
                or []
            )
            support = f"；可直接使用“{'；'.join(claims[:2])}”" if claims else ""
            dimension_text = (
                f"，查询维度为{'、'.join(str(value) for value in dimensions)}"
                if dimensions
                else ""
            )
            boundary = "；".join(limitations[:2]) or "结果只反映已收录样本，不能代表未覆盖总体"
            return (
                f"依据当前数据库为“{topic}”返回的样本，{result}{dimension_text}{support}。"
                f"{boundary}。"
            )
    selected_sources = [source_by_id[value] for value in source_ids if value in source_by_id]
    if selected_sources:
        selected = selected_sources[:2]
        contract_titles = [
            _usable_basis_value(value)
            for value in (contract.get("selected_source_titles") or [])
        ]
        source_titles = [
            _usable_basis_value(source.title or source.origin or "")
            for source in selected
        ]
        title_values = list(
            dict.fromkeys(value for value in [*contract_titles, *source_titles] if value)
        )[:2]
        titles = "、".join(f"“{value}”" for value in title_values) or "所选公开资料"
        authority_text = " ".join(
            f"{source.title} {source.origin} {source.locator}" for source in selected
        )
        authority = (
            "政府部门或国家政策资料"
            if any(marker in authority_text for marker in ("教育部", "人民政府", "国务院", "gov.cn"))
            else "国家或行业标准资料"
            if any(marker in authority_text for marker in ("国家标准", "GB/T", "行业标准"))
            else "院校公开资料"
            if any(marker in authority_text for marker in ("大学", "学院", "学校", "教务处"))
            else "公开资料"
        )
        if claims:
            boundary = "；".join(limitations[:2]) or (
                "资料只适用于其明确地区、教育层次、机构类型和政策权限"
            )
            return (
                f"依据{authority}{titles}，可安全用于“{topic}”的内容是“{'；'.join(claims[:2])}”。"
                f"本次仅在这一证据范围内组织表述；{boundary}。"
            )
        anchors = _paragraph_basis_anchors(paragraph.original_content)
        anchor_text = "、".join(f"“{value}”" for value in anchors) or f"“{topic}”"
        boundary = "；".join(limitations[:2]) or (
            "资料的地区、教育层次、机构类型或政策权限与当前段落未形成可直接迁移的结论"
        )
        return (
            f"所选{authority}{titles}用于核对“{topic}”，但当前没有形成可安全写入本段的适用结论。"
            f"最终修订只依据原文已有的{anchor_text}处理表达；{boundary}，所选来源不作为新增事实依据。"
        )
    anchors = _paragraph_basis_anchors(paragraph.original_content)
    anchor_text = "与".join(f"“{value}”" for value in anchors) or f"“{topic}”"
    issue = _basis_issue_from_judgment(judgment, paragraph)
    return (
        f"依据“{topic}”原文中的{anchor_text}进行判断。具体问题是：{issue}。"
        "本次仅据此调整既有句式、层次或衔接，不使用外部资料，也不新增政策、数据或事实，"
        "原有主体、明确数值和规范强度保持不变。"
    )


def _revision_basis(
    *,
    metadata: RewriteMetadata | None,
    judgment: ParagraphJudgmentDecision | None,
    rewrite_type: RewriteType,
    paragraph: ParagraphRecord,
    source_ids: list[str],
    source_by_id: dict[str, Source],
    structured_result_ids: list[str],
    structured_by_id: dict[str, dict[str, Any]],
) -> tuple[str, bool]:
    raw_candidate = (
        metadata.revision_basis
        if metadata is not None and metadata.revision_basis
        else judgment.revision_basis
        if judgment is not None and judgment.revision_basis
        else judgment.basis
        if judgment is not None
        else ""
    ).strip()
    candidate, _ = _sanitize_user_facing_text(raw_candidate)
    candidate = _deduplicate_user_facing_clauses(candidate)
    candidate = _deduplicate_user_facing_sentences(candidate)
    candidate_is_clean = (
        len(candidate) >= 42
        and not _is_generic_explanation(candidate)
        and not _contains_user_facing_technical_text(raw_candidate)
        and not re.match(r"^(?:但|但是|然而)", candidate)
        and "所选公开资料所选公开资料" not in raw_candidate
    )
    if structured_result_ids:
        candidate_is_adequate = (
            candidate_is_clean
            and "依据" in candidate
            and any(marker in candidate for marker in ("样本", "数据"))
            and any(marker in candidate for marker in ("只反映", "不能代表", "范围", "未覆盖"))
        )
    elif source_ids:
        selected_titles = [
            _usable_basis_value(source_by_id[value].title or source_by_id[value].origin or "")
            for value in source_ids
            if value in source_by_id
        ]
        selected_titles = [value for value in selected_titles if value]
        mentions_named_source = any(value in candidate for value in selected_titles)
        candidate_is_adequate = (
            candidate_is_clean
            and (mentions_named_source or "依据" in candidate)
            and any(marker in candidate for marker in ("支持", "说明", "表明", "可用于", "核对"))
        )
    else:
        candidate_is_adequate = (
            candidate_is_clean
            and "原文" in candidate
            and any(marker in candidate for marker in ("长句", "重复", "衔接", "层次", "句式", "术语", "结构", "标点", "表达"))
        )
    if candidate_is_adequate:
        if source_ids and not any(
            marker in candidate
            for marker in ("范围", "仅限", "不能", "不代表", "不等同", "适用于", "作为参考")
        ):
            contract = dict(
                judgment.metadata.get("evidence_scope_contract") or {}
                if judgment is not None
                else {}
            )
            limitation = next(
                (
                    _usable_basis_value(value)
                    for value in (contract.get("forbidden_transfers") or [])
                    if _usable_basis_value(value)
                ),
                "资料仅用于其明确支持的内容，不据此改变原文未被证据否定的主体、数值和规范要求",
            )
            candidate = f"{candidate.rstrip('。')}；{limitation}。"
        elif not source_ids and not any(
            marker in candidate for marker in ("不使用外部", "未使用外部", "仅依据原文", "不新增")
        ):
            candidate = (
                f"{candidate.rstrip('。')}；本次仅依据原文现有信息进行编辑，"
                "不使用外部资料，也不新增事实或改变原有规范强度。"
            )
        return candidate, False
    fallback = _fallback_revision_basis(
        rewrite_type=rewrite_type,
        paragraph=paragraph,
        judgment=judgment,
        source_ids=source_ids,
        source_by_id=source_by_id,
        structured_result_ids=structured_result_ids,
        structured_by_id=structured_by_id,
    )
    return fallback, True


def _public_diagnosis_content(
    decision: EvidenceDecision,
    fallback: str,
    target_text: str = "",
) -> str:
    target = _explanation_excerpt(target_text or decision.target_text, 88)
    rationale = _explanation_excerpt(decision.reason or fallback, 112)
    if decision.effective_verdict is EvidenceVerdict.SUPPORTED:
        return f"针对“{target}”，现有核验结果明确支持该表述，具体依据为“{rationale}”。原有对象、条件和结论之间能够相互对应，未发现需要纠正的事实冲突；如段落无需其他调整，应保留这一已获支持的内容。"
    if decision.effective_verdict is EvidenceVerdict.REFUTED:
        return f"针对“{target}”，核验结果指出“{rationale}”，与原文当前表述存在可定位的不一致。修订应只纠正被证据否定的部分，并保留未受影响的主体、条件、数值和规范要求。"
    if decision.effective_verdict is EvidenceVerdict.CONFLICT:
        return f"针对“{target}”，现有来源形成“{rationale}”所述分歧，原文尚未区分不同结论的主体和适用范围。建议并列说明差异或增加范围限定，同时保留各来源能够共同确认的内容。"
    if decision.effective_verdict is EvidenceVerdict.INCONCLUSIVE:
        if target:
            return (
                f"针对“{target}”，当前核验仅能确认“{rationale}”，尚不足以把相关内容作为已证实事实。"
                "如需调整，应明确条件、适用边界或论证关系，并保留原文已可确认的信息，不补写证据未覆盖的结论。"
            )
        return f"当前核验仅能确认“{rationale}”，不足以支持新增事实；后续只能处理原文内部结构和边界。"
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


def _fallback_pass_diagnosis(paragraph: ParagraphRecord) -> tuple[str, str]:
    """Checkpoint fallback delegates semantic construction to Judgment."""

    return _judgment_pass_explanation(paragraph)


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
    judgment_rejections: dict[str, dict[str, str]] = {}
    for paragraph_id, raw in dict(state.get("judgment_decisions") or {}).items():
        try:
            decision = (
                raw
                if isinstance(raw, ParagraphJudgmentDecision)
                else ParagraphJudgmentDecision.model_validate(raw)
            )
        except Exception:
            continue
        if not decision.metadata.get("judgment_contract_rejected"):
            continue
        judgment_rejections[str(paragraph_id)] = {
            "code": str(
                decision.metadata.get("judgment_contract_error_code") or ""
            ),
            "detail": str(
                decision.metadata.get("judgment_contract_error_detail") or ""
            ),
            "llm_reported_decision": str(
                decision.metadata.get("llm_reported_decision") or ""
            ),
        }
    if judgment_rejections:
        warnings.append(
            ResultWarning(
                code="JUDGMENT_CONTRACT_REJECTED",
                message=(
                    f"{len(judgment_rejections)}个段落的单次 LLM Judgment 输出未满足结构化契约；"
                    "相关 Action 已禁止执行，其余段落继续处理。"
                ),
                paragraph_ids=list(judgment_rejections),
                details={"rejections": judgment_rejections},
            )
        )
    semantic_failures: dict[str, list[str]] = {}
    for paragraph_id, raw in dict(state.get("rewrite_metadata") or {}).items():
        try:
            metadata = (
                raw if isinstance(raw, RewriteMetadata) else RewriteMetadata.model_validate(raw)
            )
        except Exception:  # noqa: BLE001 - malformed metadata is surfaced elsewhere
            continue
        if metadata.quality_status == "FAILED":
            semantic_failures[str(paragraph_id)] = list(metadata.quality_violations)
    if semantic_failures:
        warnings.append(
            ResultWarning(
                code="SEMANTIC_REVISION_HARD_ERROR",
                message=f"{len(semantic_failures)}个计划修订未通过语义闭环，未生成虚假 Revision。",
                paragraph_ids=list(semantic_failures),
                details={"failure_reasons": semantic_failures},
            )
        )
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
    for hypothesis_id, owner in _semantic_contract_owner_map(
        state, state_paragraphs
    ).items():
        owner_by_hypothesis.setdefault(hypothesis_id, owner)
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
        if diagnosis.diagnosis_origin == "PARAGRAPH_JUDGMENT":
            if diagnosis.argument_id is not None or diagnosis.hypothesis_id is not None:
                raise ResultProjectionError(
                    f"段落级诊断 {diagnosis.diagnosis_id} 不得伪造 Argument/Hypothesis 归属"
                )
            if diagnosis.paragraph_id not in paragraph_by_id:
                raise ResultProjectionError(
                    f"段落级诊断 {diagnosis.diagnosis_id} 引用了不存在的段落"
                )
        else:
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
    if any(not row.diagnosis_ids for row in result.paragraphs):
        raise ResultProjectionError("存在段落没有 PASS/OPTIMIZE/FIX 诊断")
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
    pass_diagnosis_count = sum(
        row.status is DiagnosisStatus.PASS for row in result.diagnoses
    )
    actionable_diagnosis_count = sum(
        row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
        for row in result.diagnoses
    )
    if result.summary.pass_diagnosis_count != pass_diagnosis_count:
        raise ResultProjectionError("summary.pass_diagnosis_count 不一致")
    if result.summary.actionable_diagnosis_count != actionable_diagnosis_count:
        raise ResultProjectionError("summary.actionable_diagnosis_count 不一致")
    if result.summary.diagnosis_count != (
        result.summary.pass_diagnosis_count
        + result.summary.actionable_diagnosis_count
    ):
        raise ResultProjectionError("summary 诊断分类计数不闭合")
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
        paragraph_judgments = {
            str(paragraph_id): (
                value
                if isinstance(value, ParagraphJudgmentDecision)
                else ParagraphJudgmentDecision.model_validate(value)
            )
            for paragraph_id, value in dict(
                state.get("judgment_decisions") or {}
            ).items()
        }
        generic_diagnosis_fallback_count = 0
        generic_revision_reason_fallback_count = 0
        generic_revision_basis_fallback_count = 0
        def clean_title(value: object) -> str:
            text, _, _ = _complete_user_facing_text(value, 40)
            return text.rstrip("。")

        def clean_diagnosis_content(value: object) -> str:
            text, _, _ = _complete_user_facing_text(value, 280)
            return text

        def clean_reason(value: object) -> str:
            text, _, _ = _complete_user_facing_text(value, 180)
            return text

        def clean_basis(value: object) -> str:
            text, _, _ = _complete_user_facing_text(value, 240)
            return text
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
        for hypothesis_id, owner in _semantic_contract_owner_map(
            state, paragraphs
        ).items():
            hypothesis_owner.setdefault(hypothesis_id, owner)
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
        raw_structured_snapshots = _normalize_final_structured_snapshots(
            list(state.get("structured_snapshots") or [])
        )
        structured_by_id = {
            str(row.get("structured_result_id")): row
            for row in raw_structured_snapshots
            if row.get("structured_result_id")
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
            paragraph_judgment = paragraph_judgments.get(paragraph_id)
            semantic_content = (
                paragraph_judgment.diagnosis_content.strip()
                if paragraph_judgment is not None
                else ""
            )
            if not semantic_content:
                generic_diagnosis_fallback_count += 1
                content = _public_diagnosis_content(
                    decision,
                    (decision.reason or title).strip(),
                    argument.source_anchor,
                )
            else:
                content = semantic_content
            semantic_title = (
                paragraph_judgment.diagnosis_title.strip()
                if paragraph_judgment is not None
                else ""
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
                    title=clean_title(semantic_title or title),
                    content=clean_diagnosis_content(content),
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
        explicit_failed_rewrite_ids: set[str] = set()
        verified_preservation_ids: set[str] = set()
        for paragraph in paragraphs:
            paragraph_id = paragraph.paragraph_id
            is_mandatory_rewrite = bool(
                (judgment := paragraph_judgments.get(paragraph_id)) is not None
                and judgment.rewrite_required
                and judgment.rewrite_type is not None
            )
            proposed_text = _sanitize_public_rewrite_text(
                proposed.get(paragraph_id) or ""
            )
            metadata = rewrite_metadata.get(paragraph_id)
            if proposed_text:
                if metadata is None or metadata.semantic_contract is None:
                    raise ResultProjectionError(
                        f"修订段落 {paragraph_id} 缺少 canonical semantic contract"
                    )
                contract = metadata.semantic_contract
                if (
                    contract.verification.final_status
                    is not SemanticVerificationStatus.ACCEPT
                ):
                    # Defense in depth for a stale reducer/checkpoint value:
                    # never project an unverified Revision, while allowing
                    # other independently verified paragraphs to return.
                    explicit_failed_rewrite_ids.add(paragraph_id)
                    continue
                if _sanitize_public_rewrite_text(
                    contract.execution.actual_final_text
                ) != proposed_text:
                    raise ResultProjectionError(
                        f"修订段落 {paragraph_id} 的投影文本与 verified final diff 不一致"
                    )
                if contract.verification.unplanned_diff_atoms:
                    raise ResultProjectionError(
                        f"修订段落 {paragraph_id} 含未授权 Diff"
                    )
            if not proposed_text:
                if is_mandatory_rewrite:
                    # Evidence Repair may deterministically reclassify an
                    # initial REWRITE as preservation-only.  Accept that route
                    # only when the canonical contract verifies an empty Diff;
                    # never project unchanged text as a fake Revision.
                    if (
                        metadata is not None
                        and metadata.quality_status == "PASSED_PRESERVATION"
                        and metadata.semantic_contract is not None
                        and metadata.semantic_contract.verification.final_status
                        is SemanticVerificationStatus.ACCEPT
                        and not metadata.semantic_contract.execution.actual_diff_atoms
                        and _sanitize_public_rewrite_text(
                            metadata.semantic_contract.execution.actual_final_text
                        )
                        == _sanitize_public_rewrite_text(paragraph.original_content)
                    ):
                        verified_preservation_ids.add(paragraph_id)
                        continue
                    # A failed candidate remains explicit and auditable, but is
                    # not projected as punctuation or original-text Revision.
                    if (
                        metadata is not None
                        and metadata.quality_status == "FAILED"
                        and bool(metadata.quality_violations)
                    ):
                        explicit_failed_rewrite_ids.add(paragraph_id)
                        continue
                    raise ResultProjectionError(
                        f"Judgment REWRITE 段落缺少零丢失 Rewrite 结果: {paragraph_id}"
                    )
                continue
            # Persisted jobs may contain proposals created before the current
            # quality gate. Never expose unchanged or punctuation-only text as
            # a user-visible revision, and never count it as successful.
            if _normalized_rewrite_text(
                paragraph.original_content
            ) == _normalized_rewrite_text(proposed_text) and not is_mandatory_rewrite:
                continue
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
                set(direct_source_by_id) | set(admitted_source_by_id)
                if metadata is not None
                and metadata.direct_decision_source == "SEMANTIC_REVISION_CONTRACT"
                else set(direct_source_by_id)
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
            paragraph_judgment = paragraph_judgments.get(paragraph_id)
            reason = metadata.verified_reason if metadata is not None else ""
            basis = metadata.verified_basis if metadata is not None else ""
            if not reason or not basis:
                raise ResultProjectionError(
                    f"修订段落 {paragraph_id} 缺少 verified Reason/Basis"
                )
            reason_fallback = False
            basis_fallback = False
            generic_revision_reason_fallback_count += int(reason_fallback)
            generic_revision_basis_fallback_count += int(basis_fallback)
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
                    target="；".join(
                        str(row.get("before_text") or "")[:120]
                        for row in (metadata.actual_diff_atoms if metadata else [])[:3]
                    )
                    or f"段落 {paragraph_id} 的授权 span",
                    original_text=paragraph.original_content,
                    proposed_text=proposed_text,
                    reason=clean_reason(reason),
                    basis=clean_basis(basis),
                    source_ids=source_ids,
                    related_source_ids=related_source_ids,
                    structured_result_ids=structured_result_ids,
                )
            )

        mandatory_rewrite_ids = {
            paragraph_id
            for paragraph_id, judgment in paragraph_judgments.items()
            if judgment.rewrite_required and judgment.rewrite_type is not None
        }
        missing_revision_ids = mandatory_rewrite_ids.difference(
            revision_by_paragraph
        ).difference(explicit_failed_rewrite_ids).difference(
            verified_preservation_ids
        )
        if missing_revision_ids:
            raise ResultProjectionError(
                "零丢失 Rewrite 不变量未闭合，缺少 Revision: "
                f"{sorted(missing_revision_ids)}"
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
            structured_result_ids = list(revision.structured_result_ids)
            paragraph_judgment = paragraph_judgments.get(paragraph_id)
            semantic_content = (
                paragraph_judgment.diagnosis_content.strip()
                if paragraph_judgment is not None
                else f"{revision.reason}；{revision.basis}"
                if revision.reason and revision.basis
                else ""
            )
            if not semantic_content:
                generic_diagnosis_fallback_count += 1
                semantic_content = (
                    f"原文“{_explanation_excerpt(target_text, 92)}”存在需要处理的具体问题。"
                    f"本次诊断依据为“{_explanation_excerpt(revision.basis, 116)}”；"
                    f"建议按“{_explanation_excerpt(revision.reason, 116)}”完成调整，并保留原文未受影响的主体、数值、范围和规范强度。"
                )
            is_fix = bool(
                paragraph_judgment is not None
                and paragraph_judgment.rewrite_type
                is ParagraphJudgmentRewriteType.FACT_CORRECTION
            )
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
                    finding_type=(FindingType.PROBLEM if is_fix else FindingType.OPTIMIZATION),
                    tag=DiagnosisTag(
                        code=(
                            "STRUCTURED_EVIDENCE"
                            if structured_result_ids
                            else "EVIDENCE_REVISION"
                            if source_ids
                            else "JUDGMENT_CAUTION"
                            if owner_argument_id is not None
                            else "PARAGRAPH_STRUCTURE"
                        ),
                        name=(
                            "结构化证据"
                            if structured_result_ids
                            else "证据修订"
                            if source_ids
                            else "审慎修订"
                            if owner_argument_id is not None
                            else "结构优化"
                        ),
                    ),
                    status=(DiagnosisStatus.FIX if is_fix else DiagnosisStatus.OPTIMIZE),
                    status_name=("修改" if is_fix else "优化"),
                    title=clean_title(
                        paragraph_judgment.diagnosis_title[:40]
                        if paragraph_judgment is not None
                        and paragraph_judgment.diagnosis_title
                        else "补充结构化数据依据"
                        if structured_result_ids
                        else "基于证据修订"
                        if source_ids
                        else "基于裁决审慎修订"
                        if owner_argument_id is not None
                        else "表达与结构优化"
                    ),
                    content=clean_diagnosis_content(semantic_content),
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

        # Paragraph-level Judgment is authoritative for the product explanation.
        # Ensure KEEP paragraphs and rejected rewrites both retain one visible
        # diagnosis without manufacturing a Revision object.
        for paragraph in paragraphs:
            paragraph_id = paragraph.paragraph_id
            if diagnosis_ids_by_paragraph.get(paragraph_id):
                continue
            judgment = paragraph_judgments.get(paragraph_id)
            revision = revision_by_paragraph_id.get(paragraph_id)
            is_rewrite = bool(
                judgment is not None
                and (
                    (
                        judgment.rewrite_required
                        and judgment.rewrite_type is not None
                    )
                    or judgment.metadata.get("judgment_contract_rejected")
                    and judgment.decision is ParagraphJudgmentDecisionKind.REWRITE
                )
            )
            is_fix = bool(
                is_rewrite
                and judgment is not None
                and judgment.rewrite_type
                is ParagraphJudgmentRewriteType.FACT_CORRECTION
            )
            semantic_content = (
                judgment.diagnosis_content.strip() if judgment is not None else ""
            )
            if not semantic_content:
                generic_diagnosis_fallback_count += 1
                if not is_rewrite:
                    fallback_title, semantic_content = _fallback_pass_diagnosis(paragraph)
                else:
                    fallback_title = (
                        "纠正可核验事实偏差" if is_fix else "明确问题并优化段落"
                    )
                    basis = (
                        judgment.revision_basis
                        if judgment is not None
                        else revision.basis
                        if revision is not None
                        else ""
                    )
                    plan = (
                        judgment.revision_reason_plan
                        if judgment is not None
                        else revision.reason
                        if revision is not None
                        else ""
                    )
                    semantic_content = (
                        f"原文当前表述为“{_explanation_excerpt(paragraph.original_content, 104)}”。"
                        f"现有判断依据具体指出“{_explanation_excerpt(basis, 112)}”；"
                        f"因此需要按“{_explanation_excerpt(plan, 112)}”处理可定位的问题，"
                        "同时保留未受影响的主体、数值、适用边界和规范强度。"
                    )
            else:
                fallback_title = ""
            diagnosis_title = (
                judgment.diagnosis_title.strip()
                if judgment is not None and judgment.diagnosis_title
                else fallback_title
            )
            verified_metadata = rewrite_metadata.get(paragraph_id)
            selected_source_ids = [
                value
                for value in (
                    verified_metadata.source_ids
                    if verified_metadata is not None
                    and verified_metadata.semantic_contract is not None
                    else judgment.source_ids
                    if judgment is not None
                    else []
                )
                if value in renderable_source_by_id
            ]
            has_structured = bool(
                judgment is not None and judgment.structured_result_ids
            )
            diagnosis_id = f"diag_{len(diagnoses) + 1:03d}"
            status = (
                DiagnosisStatus.FIX
                if is_fix
                else DiagnosisStatus.OPTIMIZE
                if is_rewrite
                else DiagnosisStatus.PASS
            )
            diagnoses.append(
                DiagnosisItem(
                    diagnosis_id=diagnosis_id,
                    section_id=paragraph_section.get(paragraph_id),
                    paragraph_id=paragraph_id,
                    argument_id=None,
                    hypothesis_id=None,
                    diagnosis_origin="PARAGRAPH_JUDGMENT",
                    target_text=paragraph.original_content,
                    finding_type=(
                        FindingType.PROBLEM
                        if is_fix
                        else FindingType.OPTIMIZATION
                        if is_rewrite
                        else FindingType.STRENGTH
                    ),
                    tag=DiagnosisTag(
                        code=(
                            "FACT_CORRECTION"
                            if is_fix
                            else "STRUCTURED_EVIDENCE"
                            if has_structured
                            else "EVIDENCE_REVISION"
                            if selected_source_ids
                            else "PARAGRAPH_STRUCTURE"
                            if is_rewrite
                            else "CONTENT_STRENGTH"
                        ),
                        name=(
                            "事实修正"
                            if is_fix
                            else "结构化证据"
                            if has_structured
                            else "证据修订"
                            if selected_source_ids
                            else "结构优化"
                            if is_rewrite
                            else "内容良好"
                        ),
                    ),
                    status=status,
                    status_name={
                        DiagnosisStatus.PASS: "符合",
                        DiagnosisStatus.OPTIMIZE: "优化",
                        DiagnosisStatus.FIX: "修改",
                    }[status],
                    title=clean_title(diagnosis_title or "段落诊断结论"),
                    content=clean_diagnosis_content(semantic_content),
                    effective_verdict=(
                        "REFUTED"
                        if is_fix
                        else "SUPPORTED"
                        if selected_source_ids or has_structured or not is_rewrite
                        else "INCONCLUSIVE"
                    ),
                    confidence=(judgment.confidence if judgment is not None else 0.72),
                    source_ids=selected_source_ids,
                    related_source_ids=[],
                    revision_id=(revision.revision_id if revision is not None else None),
                )
            )
            diagnosis_ids_by_paragraph.setdefault(paragraph_id, []).append(
                diagnosis_id
            )

        # PASS explanations cannot participate in Judgment.  Normalize them
        # only after every decision and Revision has been frozen so this
        # quality guard cannot change KEEP/REWRITE routing or output counts.
        for diagnosis in diagnoses:
            if diagnosis.status is not DiagnosisStatus.PASS:
                continue
            judgment = paragraph_judgments.get(diagnosis.paragraph_id)
            paragraph = paragraph_by_id.get(diagnosis.paragraph_id)
            if (
                paragraph is None
                or judgment is None
                or judgment.rewrite_required
            ):
                continue
            title, content, used_fallback = _judgment_repair_pass_explanation(
                paragraph,
                diagnosis.title,
                diagnosis.content,
            )
            if title == diagnosis.title and content == diagnosis.content:
                continue
            if used_fallback and not _is_generic_explanation(diagnosis.content):
                generic_diagnosis_fallback_count += 1
            diagnosis.title = clean_title(title)
            diagnosis.content = clean_diagnosis_content(content)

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
            for row in raw_structured_snapshots
        ]
        flow_metrics["structured_revision_reference_count"] = sum(
            len(row.structured_result_ids) for row in revisions
        )
        affected_count = sum(
            row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
            for row in result_paragraphs
        )
        pass_diagnosis_count = sum(
            row.status is DiagnosisStatus.PASS for row in diagnoses
        )
        actionable_diagnosis_count = sum(
            row.status in {DiagnosisStatus.OPTIMIZE, DiagnosisStatus.FIX}
            for row in diagnoses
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
        # Derive closure metrics from the canonical decisions and accepted
        # revisions.  The Plan/Write route does not populate several legacy
        # rewrite diagnostics, which previously made a healthy real run appear
        # as zero actionable/applied hypotheses and zero materialized citations.
        judged_hypothesis_ids = {
            hypothesis_id
            for decision in paragraph_judgments.values()
            for hypothesis_id in (
                *decision.internal_claim_ids,
                *decision.external_task_ids,
            )
        }
        actionable_hypothesis_ids = {
            action.origin_task_id
            for decision in paragraph_judgments.values()
            if decision.rewrite_required
            for action in decision.actions
            if action.document_patch_required and action.origin_task_id
        }
        applied_hypothesis_ids = {
            hypothesis_id
            for metadata in accepted_metadata
            for hypothesis_id in metadata.hypothesis_ids
        }
        applied_external_hypothesis_ids = {
            hypothesis_id
            for hypothesis_id in applied_hypothesis_ids
            if hypothesis_id in hypothesis_by_id
            and hypothesis_by_id[hypothesis_id].verification_route
            is VerificationRoute.EXTERNAL_SEARCH
        }
        applied_internal_hypothesis_ids = applied_hypothesis_ids - applied_external_hypothesis_ids
        non_grounding_outcomes = {
            EvidenceOutcome.INCONCLUSIVE,
            EvidenceOutcome.NO_ADMISSIBLE_DIRECT_CLAIM,
            EvidenceOutcome.INSUFFICIENT,
            EvidenceOutcome.SCOPE_MISMATCH,
        }
        grounded_external_task_ids = {
            task_id
            for decision in paragraph_judgments.values()
            for task_id, outcome in decision.external_task_outcomes.items()
            if outcome not in non_grounding_outcomes
        }
        citation_obligations = [
            obligation
            for metadata in accepted_metadata
            if metadata.semantic_contract is not None
            for obligation in metadata.semantic_contract.plan.citation_obligations
        ]
        citation_materializations = [
            row
            for metadata in accepted_metadata
            for row in metadata.citation_materializations
        ]
        generated_external_count = int(
            dict(state.get("rewrite_diagnostics") or {}).get(
                "generated_external_hypothesis_count", 0
            )
        )
        generated_internal_count = int(
            dict(state.get("rewrite_diagnostics") or {}).get(
                "generated_internal_hypothesis_count", 0
            )
        )
        flow_metrics.update(
            {
                "judged_hypothesis_count": len(judged_hypothesis_ids),
                "actionable_hypothesis_count": len(actionable_hypothesis_ids),
                "decision_actionable_hypothesis_count": len(actionable_hypothesis_ids),
                "decision_action_rate": (
                    len(actionable_hypothesis_ids) / len(judged_hypothesis_ids)
                    if judged_hypothesis_ids
                    else 0.0
                ),
                "applied_hypothesis_count": len(applied_hypothesis_ids),
                "applied_external_hypothesis_count": len(applied_external_hypothesis_ids),
                "applied_internal_hypothesis_count": len(applied_internal_hypothesis_ids),
                "hypothesis_action_rate": (
                    len(applied_hypothesis_ids)
                    / max(1, generated_external_count + generated_internal_count)
                ),
                "external_hypothesis_action_rate": (
                    len(applied_external_hypothesis_ids) / generated_external_count
                    if generated_external_count
                    else 0.0
                ),
                "internal_hypothesis_action_rate": (
                    len(applied_internal_hypothesis_ids) / generated_internal_count
                    if generated_internal_count
                    else 0.0
                ),
                "hypothesis_driven_rewrite_paragraph_count": len(
                    {metadata.paragraph_id for metadata in accepted_metadata if metadata.hypothesis_ids}
                ),
                "external_task_grounded_count": len(grounded_external_task_ids),
                "citation_obligation_count": len(citation_obligations),
                "citation_materialized_count": len(citation_materializations),
                "citation_materialization_required_count": len(citation_obligations),
                "citation_materialization_success_count": len(citation_materializations),
                "citation_materialization_failure_count": max(
                    0, len(citation_obligations) - len(citation_materializations)
                ),
            }
        )
        result = RevisionJobResult(
            job_id=job_id,
            status=RevisionJobStatus.RESULT_READY,
            scheme=program_context,
            diagnosed_at=diagnosed_at or datetime.now(tz=UTC),
            summary=ResultSummary(
                paragraph_count=len(result_paragraphs),
                diagnosis_count=len(diagnoses),
                pass_diagnosis_count=pass_diagnosis_count,
                actionable_diagnosis_count=actionable_diagnosis_count,
                affected_paragraph_count=affected_count,
                revision_count=len(revisions),
                warning_count=len(warnings),
                generic_diagnosis_fallback_count=generic_diagnosis_fallback_count,
                generic_revision_reason_fallback_count=generic_revision_reason_fallback_count,
                generic_revision_basis_fallback_count=generic_revision_basis_fallback_count,
                internal_claim_count=int(flow_metrics.get("internal_claim_count", 0)),
                external_search_task_count=int(flow_metrics.get("external_search_task_count", 0)),
                ai_search_call_count=int(flow_metrics.get("ai_search_call_count", 0)),
                ai_search_success_count=int(flow_metrics.get("ai_search_success_count", 0)),
                ai_search_failure_count=int(flow_metrics.get("ai_search_failure_count", 0)),
                web_search_call_count=int(flow_metrics.get("web_search_call_count", 0)),
                web_search_success_count=int(
                    flow_metrics.get("web_search_success_count", 0)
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
                judgment_contract_rejected_count=int(
                    flow_metrics.get("judgment_contract_rejected_count", 0)
                ),
                actionable_internal_item_count=int(
                    flow_metrics.get("actionable_internal_item_count", 0)
                ),
                actionable_external_item_count=int(
                    flow_metrics.get("actionable_external_item_count", 0)
                ),
                actionable_item_to_rewrite_paragraph_count=int(
                    flow_metrics.get(
                        "actionable_item_to_rewrite_paragraph_count", 0
                    )
                ),
                judgment_actionable_item_drop_count=int(
                    flow_metrics.get("judgment_actionable_item_drop_count", 0)
                ),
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
                judged_hypothesis_count=int(flow_metrics.get("judged_hypothesis_count", 0)),
                actionable_hypothesis_count=int(flow_metrics.get("actionable_hypothesis_count", 0)),
                decision_actionable_hypothesis_count=int(flow_metrics.get("decision_actionable_hypothesis_count", 0)),
                decision_action_rate=float(flow_metrics.get("decision_action_rate", 0.0)),
                applied_hypothesis_count=int(flow_metrics.get("applied_hypothesis_count", 0)),
                applied_external_hypothesis_count=int(flow_metrics.get("applied_external_hypothesis_count", 0)),
                applied_internal_hypothesis_count=int(flow_metrics.get("applied_internal_hypothesis_count", 0)),
                hypothesis_action_rate=float(flow_metrics.get("hypothesis_action_rate", 0.0)),
                external_hypothesis_action_rate=float(flow_metrics.get("external_hypothesis_action_rate", 0.0)),
                internal_hypothesis_action_rate=float(flow_metrics.get("internal_hypothesis_action_rate", 0.0)),
                hypothesis_driven_rewrite_paragraph_count=int(flow_metrics.get("hypothesis_driven_rewrite_paragraph_count", 0)),
                hypothesis_paragraph_coverage=float(dict(state.get("rewrite_diagnostics") or {}).get("hypothesis_paragraph_coverage", 0.0)),
                hypothesis_content_coverage=float(dict(state.get("rewrite_diagnostics") or {}).get("hypothesis_content_coverage", 0.0)),
                substantive_without_hypothesis_count=int(dict(state.get("rewrite_diagnostics") or {}).get("substantive_without_hypothesis_count", 0)),
                substantive_rewrite_count=int(
                    dict(state.get("rewrite_diagnostics") or {}).get(
                        "substantive_rewrite_count", 0
                    )
                ),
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
                rewrite_plan_call_count=int(dict(state.get("rewrite_diagnostics") or {}).get("rewrite_plan_call_count", 0)),
                rewrite_write_call_count=int(dict(state.get("rewrite_diagnostics") or {}).get("rewrite_write_call_count", 0)),
                rewrite_review_call_count=int(dict(state.get("rewrite_diagnostics") or {}).get("rewrite_review_call_count", 0)),
                rewrite_review_change_count=int(dict(state.get("rewrite_diagnostics") or {}).get("rewrite_review_change_count", 0)),
                rewrite_review_failure_count=int(dict(state.get("rewrite_diagnostics") or {}).get("rewrite_review_failure_count", 0)),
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
                planned_revision_count=int(flow_metrics.get("planned_revision_count", 0)),
                accepted_revision_count=int(flow_metrics.get("accepted_revision_count", 0)),
                failed_revision_count=int(flow_metrics.get("failed_revision_count", 0)),
                rewrite_result_drop_count=int(flow_metrics.get("rewrite_result_drop_count", 0)),
                rewrite_zero_drop_invariant_violation_count=int(
                    flow_metrics.get("rewrite_zero_drop_invariant_violation_count", 0)
                ),
                external_task_planned_count=int(flow_metrics.get("external_task_planned_count", 0)),
                external_task_grounded_count=int(flow_metrics.get("external_task_grounded_count", 0)),
                external_task_resolved_count=int(flow_metrics.get("external_task_resolved_count", 0)),
                external_task_drop_count=int(flow_metrics.get("external_task_drop_count", 0)),
                diagnosis_contract_count=int(flow_metrics.get("diagnosis_contract_count", 0)),
                diagnosis_satisfied_count=int(flow_metrics.get("diagnosis_satisfied_count", 0)),
                unplanned_diff_count=int(flow_metrics.get("unplanned_diff_count", 0)),
                citation_obligation_count=int(flow_metrics.get("citation_obligation_count", 0)),
                citation_materialized_count=int(flow_metrics.get("citation_materialized_count", 0)),
                claim_materialization_required_count=int(flow_metrics.get("claim_materialization_required_count", 0)),
                claim_materialization_success_count=int(flow_metrics.get("claim_materialization_success_count", 0)),
                claim_materialization_failure_count=int(flow_metrics.get("claim_materialization_failure_count", 0)),
                citation_materialization_required_count=int(flow_metrics.get("citation_materialization_required_count", 0)),
                citation_materialization_success_count=int(flow_metrics.get("citation_materialization_success_count", 0)),
                citation_materialization_failure_count=int(flow_metrics.get("citation_materialization_failure_count", 0)),
                external_factual_revision_missing_url_after_final=int(flow_metrics.get("external_factual_revision_missing_url_after_final", 0)),
                rewrite_v1_call_count=int(flow_metrics.get("rewrite_v1_call_count", 0)),
                rewrite_v1_accept_count=int(flow_metrics.get("rewrite_v1_accept_count", 0)),
                rewrite_repair_call_count=int(flow_metrics.get("rewrite_repair_call_count", 0)),
                rewrite_repair_success_count=int(flow_metrics.get("rewrite_repair_success_count", 0)),
                rewrite_repair_failure_count=int(flow_metrics.get("rewrite_repair_failure_count", 0)),
                validator_pass_count=int(flow_metrics.get("validator_pass_count", 0)),
                validator_accept_with_warning_count=int(flow_metrics.get("validator_accept_with_warning_count", 0)),
                validator_hard_failure_count=int(flow_metrics.get("validator_hard_failure_count", 0)),
                validator_soft_defect_count=int(flow_metrics.get("validator_soft_defect_count", 0)),
                span_overlap_detected_count=int(flow_metrics.get("span_overlap_detected_count", 0)),
                span_overlap_merged_count=int(flow_metrics.get("span_overlap_merged_count", 0)),
                span_overlap_unresolved_count=int(flow_metrics.get("span_overlap_unresolved_count", 0)),
                required_effect_missing_after_final=int(flow_metrics.get("required_effect_missing_after_final", 0)),
                hard_protected_fact_violation_after_final=int(flow_metrics.get("hard_protected_fact_violation_after_final", 0)),
                hard_unplanned_fact_diff_after_final=int(flow_metrics.get("hard_unplanned_fact_diff_after_final", 0)),
                external_claim_required_but_not_materialized_after_final=int(flow_metrics.get("external_claim_required_but_not_materialized_after_final", 0)),
                reason_final_diff_mismatch_count=int(flow_metrics.get("reason_final_diff_mismatch_count", 0)),
                basis_unused_source_count=int(flow_metrics.get("basis_unused_source_count", 0)),
                exact_fix_revision_count=int(flow_metrics.get("exact_fix_revision_count", 0)),
                minor_editorial_revision_count=int(flow_metrics.get("minor_editorial_revision_count", 0)),
                substantive_internal_revision_count=int(flow_metrics.get("substantive_internal_revision_count", 0)),
                substantive_evidence_revision_count=int(flow_metrics.get("substantive_evidence_revision_count", 0)),
                substantive_structure_revision_count=int(flow_metrics.get("substantive_structure_revision_count", 0)),
                preservation_contract_count=int(flow_metrics.get("preservation_contract_count", 0)),
                preservation_contract_satisfied_count=int(flow_metrics.get("preservation_contract_satisfied_count", 0)),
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
