"""Paragraph-level judgment for the simplified full-document route.

This module deliberately does not generate prose.  It aggregates the original
paragraph, document-internal claims, AI Search bundles, and Structured snapshot
references into exactly one decision per paragraph.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Protocol

from agents.hypothesis.table_checks import TABLE_DIAGNOSTIC_GENERATION_METHOD
from agents.retrieval.source_quality import (
    filter_web_bundle_sources,
    source_claim_admission,
)
from domain import (
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSourceConfidence,
    ClaimType,
    EvidenceClaim,
    EvidenceClaimAdmission,
    EvidenceOutcome,
    Hypothesis,
    HypothesisProblemAtom,
    ParagraphJudgmentAction,
    ParagraphJudgmentDecision,
    ParagraphJudgmentDecisionKind,
    ParagraphJudgmentDiagnosis,
    ParagraphJudgmentItemDecision,
    ParagraphJudgmentItemOrigin,
    ParagraphJudgmentRewritePlan,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    RewriteActionContract,
    RewriteActionOrigin,
    RewriteActionPriority,
    RewriteActionType,
    SemanticAcceptancePredicate,
    SemanticCitationObligation,
    SemanticMateriality,
    SemanticPredicateType,
    SemanticRevisionContract,
    SemanticRevisionPlan,
    SemanticTargetSpan,
    SessionContext,
    TimeRange,
)

_logger = logging.getLogger(__name__)


def _is_table_non_executable_diagnostic(item: Hypothesis) -> bool:
    return bool(
        item.generation_method == TABLE_DIAGNOSTIC_GENERATION_METHOD
        and item.contract is not None
        and "NON_EXECUTABLE_DIAGNOSTIC" in item.contract.admission_reasons
    )


class ParagraphJudgmentLlmClient(Protocol):
    """Independent, non-generative judgment seam for the full-document path."""

    def judge_paragraph(
        self,
        paragraph: ParagraphRecord,
        internal_claims: list[Hypothesis],
        external_tasks: list[Hypothesis],
        ai_search_bundles: list[AISearchEvidenceBundle],
        structured_snapshots: list[dict[str, object]],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> ParagraphJudgmentDecision: ...


class FakeParagraphJudgmentLlmClient:
    """Deterministic offline fake used by unit tests."""

    def __init__(self, factory=None) -> None:
        self.factory = factory
        self.calls: list[str] = []

    def judge_paragraph(
        self,
        paragraph: ParagraphRecord,
        internal_claims: list[Hypothesis],
        external_tasks: list[Hypothesis],
        ai_search_bundles: list[AISearchEvidenceBundle],
        structured_snapshots: list[dict[str, object]],
        session_context: SessionContext,
        query_time_range: TimeRange,
    ) -> ParagraphJudgmentDecision:
        self.calls.append(paragraph.paragraph_id)
        if self.factory is not None:
            return self.factory(
                paragraph,
                internal_claims,
                external_tasks,
                ai_search_bundles,
                structured_snapshots,
                session_context,
                query_time_range,
            )
        actionable_internal = [
            item
            for item in internal_claims
            if not _is_table_non_executable_diagnostic(item)
        ]
        diagnostic_internal = [
            item
            for item in internal_claims
            if _is_table_non_executable_diagnostic(item)
        ]
        rewrite_type = (
            ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
            if actionable_internal
            else None
        )
        title = (
            "表格存在待人工核对项"
            if diagnostic_internal and rewrite_type is None
            else "段落内容保持完整"
            if rewrite_type is None
            else "段落问题需要处理"
        )
        content = (
            "；".join(item.text for item in diagnostic_internal)
            if diagnostic_internal and rewrite_type is None
            else "本段主题、事实边界和表达关系清楚，与当前方案上下文一致，无需改写。"
            if rewrite_type is None
            else "本段存在上游已定位的内部问题，需要按所选动作局部处理并保留其余内容。"
        )
        item_ref_map = {
            f"I{index}": item.hypothesis_id
            for index, item in enumerate(internal_claims, start=1)
        }
        item_decisions = []
        for index, item in enumerate(internal_claims, start=1):
            diagnostic_only = _is_table_non_executable_diagnostic(item)
            item_decisions.append(
                ParagraphJudgmentItemDecision(
                    item_ref=f"I{index}",
                    origin=ParagraphJudgmentItemOrigin.INTERNAL_ISSUE,
                    outcome=(
                        EvidenceOutcome.INCONCLUSIVE
                        if diagnostic_only
                        else EvidenceOutcome.CONFIRMED
                    ),
                    action=(
                        None
                        if diagnostic_only
                        else ParagraphJudgmentAction(
                            type=RewriteActionType.RESTRUCTURE_SENTENCE,
                            target_text=(
                                item.source_claim or paragraph.original_content
                            ),
                            instruction=item.text,
                        )
                    ),
                )
            )
        decision_kind = (
            ParagraphJudgmentDecisionKind.REWRITE
            if rewrite_type is not None
            else ParagraphJudgmentDecisionKind.KEEP
        )
        return ParagraphJudgmentDecision(
            paragraph_id=paragraph.paragraph_id,
            decision=decision_kind,
            diagnosis=ParagraphJudgmentDiagnosis(title=title, content=content),
            item_decisions=item_decisions,
            rewrite_plan=(
                ParagraphJudgmentRewritePlan(
                    reason="处理已确认的段落内部问题。",
                    basis="依据当前段落中的上游问题定位。",
                )
                if rewrite_type is not None
                else None
            ),
            rewrite_required=rewrite_type is not None,
            rewrite_type=rewrite_type,
            diagnosis_title=title,
            diagnosis_content=content,
            revision_reason_plan="处理已确认的段落内部问题。" if rewrite_type else "",
            revision_basis="依据当前段落中的上游问题定位。" if rewrite_type else "",
            reason="FAKE_PARAGRAPH_JUDGMENT",
            basis="fake",
            rewrite_instruction=(
                "按所选动作局部处理当前段落。"
                if rewrite_type is not None
                else ""
            ),
            metadata={
                "canonical_judgment_v2": True,
                "judgment_provider": "fake",
                "item_ref_map": item_ref_map,
                "claim_ref_map": {},
                "structured_ref_map": {},
            },
        )


def _by_paragraph(hypotheses: dict[str, list[Hypothesis]]) -> dict[str, list[Hypothesis]]:
    grouped: dict[str, list[Hypothesis]] = defaultdict(list)
    for rows in hypotheses.values():
        for row in rows:
            if row.paragraph_id:
                grouped[row.paragraph_id].append(row)
    return grouped


def _bundle_sources(bundles: list[AISearchEvidenceBundle]) -> tuple[list[str], list[str]]:
    source_ids: list[str] = []
    source_urls: list[str] = []
    for bundle in bundles:
        source_ids.extend(bundle.source_ids)
        source_ids.extend(source.source_id for source in bundle.sources if source.source_id)
        source_urls.extend(bundle.source_urls)
        source_urls.extend(source.url for source in bundle.sources if source.url)
    return list(dict.fromkeys(source_ids))[:5], list(dict.fromkeys(source_urls))[:5]


def _external_evidence_instruction() -> str:
    """Safe minimum instruction when a source-backed Judgment omits one."""

    return (
        "Retain the paragraph's verified local requirements. Use the selected AI Search "
        "evidence to add or qualify only its directly supported factual basis, scope, or "
        "conditions; do not weaken stricter local requirements or add unsupported facts."
    )


def _external_attribution_guard() -> str:
    """Keep source-specific facts from becoming facts about the current programme."""

    return (
        "Attribution guard: identify each selected source's actual institution, programme, "
        "population, region, and policy scope. State a source fact as a current local fact "
        "only when it explicitly concerns this programme or institution, its current region, "
        "or an applicable national scope. Otherwise frame it as an external reference, "
        "comparative example, benchmark, or minimum; never infer a current-institution, "
        "current-programme, or current-city fact from it. An external institution's procedure "
        "is a reference practice whose local implementation follows current institutional rules. "
        "An external outcome, rate, ratio, threshold, credit, class-hour, duration, or staffing "
        "value remains an external example, never a new local achievement, target, minimum, or "
        "mandatory requirement. Preserve stricter original local values and normative "
        "requirements. A single external case shows reference value, not universal effectiveness; "
        "a national source may be described only at national scope unless it directly establishes "
        "local applicability."
    )


def _with_external_attribution_guard(instruction: str) -> str:
    return " ".join(
        part for part in (instruction.strip(), _external_attribution_guard()) if part
    )


def _with_all_internal_items(
    instruction: str,
    internal_claims: list[Hypothesis],
) -> str:
    """Append every accepted paragraph-local item after the decision is frozen."""

    items = list(
        dict.fromkeys(
            _short(claim.text, 180)
            for claim in internal_claims
            if claim.text.strip()
        )
    )
    if not items:
        return instruction.strip()
    merged = "；".join(
        f"内部事项{index + 1}：{value}" for index, value in enumerate(items)
    )
    return " ".join(
        part
        for part in (
            instruction.strip(),
            f"在同一次完整段落修订中合并处理全部内部事项：{merged}。",
        )
        if part
    )


_ADDITIVE_INSTRUCTION_RE = re.compile(
    r"(?:新增|增加|添加|增设|引入|建立|设立|创建|补充(?!说明)|制定|配备|"
    r"add|introduce|establish|create|set\s+up|supplement)",
    re.I,
)
_NEW_FACT_OBJECT_RE = re.compile(
    r"(?:机制|委员会|措施|政策|制度|流程|程序|门槛|阈值|课程|证书|技术|地区|"
    r"机构|岗位|责任|职责|补贴|津贴|标准|日期|学分|学时|考核|审批|评审|备案)"
)


def _normalize_fact_closed_instruction(
    instruction: str,
    internal_claims: list[Hypothesis],
    paragraph: ParagraphRecord,
) -> tuple[str, list[str]]:
    """Turn fact-closed requests into executable editorial operations.

    Additive wording is never forwarded to Rewrite.  Items asking for a new
    institutional object absent from the paragraph remain observable as
    conflicts, while the paragraph keeps its existing Judgment disposition.
    """

    original = paragraph.original_content.casefold()
    conflicts: list[str] = []
    candidates = [("decision_instruction", instruction), *(
        (claim.hypothesis_id, claim.text) for claim in internal_claims
    )]
    for item_id, value in candidates:
        if not _ADDITIVE_INSTRUCTION_RE.search(value or ""):
            continue
        objects = {
            match.group(0).casefold()
            for match in _NEW_FACT_OBJECT_RE.finditer(value or "")
        }
        if objects and any(atom not in original for atom in objects):
            conflicts.append(item_id)

    normalized = (
        "执行事实封闭的段落编辑：仅可合并重复表述、拆分过载句、调整原有要素顺序、"
        "澄清指代和衔接、统一原文已有术语，并且只可显化原文直接蕴含的关系；"
        "不得新增原文没有的措施、机制、主体、职责、流程、门槛、日期、数值或外部事实。"
    )
    conflict_set = set(conflicts)
    executable_items = [
        _short(claim.text, 96)
        for claim in internal_claims
        if claim.hypothesis_id not in conflict_set and _short(claim.text, 96)
    ]
    if executable_items:
        normalized += (
            "处理重点仅限于原文可支持的以下表达问题："
            + "；".join(executable_items)
            + "。"
        )
    if conflicts:
        normalized += (
            "内部事项中的新增内容请求缺少可用事实依据，不得执行该新增动作；"
            "仍只对原文已有内容进行上述编辑。"
        )
    return normalized, list(dict.fromkeys(conflicts))


def _short(value: object, limit: int = 72) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip(" ，。；：、")
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*(?:[-*+]\s+|\d+[.)、]\s*)", "", text)
    if len(text) <= limit:
        return text
    clipped = text[:limit]
    boundary = max(clipped.rfind(mark) for mark in "，、；：")
    if boundary >= max(12, limit // 2):
        clipped = clipped[:boundary]
    clipped = clipped.rstrip("“”\"，。；：、 ")
    return f"{clipped}等"


def _heading_topic(paragraph: ParagraphRecord) -> str:
    first_line = next(
        (line.strip() for line in paragraph.original_content.splitlines() if line.strip()),
        paragraph.original_content.strip(),
    )
    topic = re.sub(r"^#{1,6}\s*", "", first_line)
    topic = re.sub(r"^\d+(?:\.\d+){0,5}[、.．]?\s*", "", topic)
    return topic.strip(" ，。；：、") or "本节主题"


def _distributed(values: list[str], maximum: int = 4) -> list[str]:
    values = list(dict.fromkeys(value for value in values if value))
    if len(values) <= maximum:
        return values
    last = len(values) - 1
    indexes = [round(last * index / (maximum - 1)) for index in range(maximum)]
    return [values[index] for index in dict.fromkeys(indexes)]


def _specific_pass_title(paragraph: ParagraphRecord, kind: str) -> str:
    topic = _heading_topic(paragraph)
    if kind not in {"HEADING", "SECTION_BLOCK"}:
        first_unit = next(iter(_paragraph_elements(paragraph)), "")
        subject_match = re.match(
            r"^(?:本段|该段|原文|本节)?\s*(.+?)(?:主要|依次|包括|涵盖|由|围绕|说明|"
            r"设置|明确|采用|按照|分为|形成|用于|是|为|应当|应|需)",
            first_unit,
        )
        if subject_match:
            topic = subject_match.group(1).strip(" ，。；：、") or topic
    text = paragraph.original_content
    if kind == "HEADING":
        suffix = "并列主题范围清楚" if re.search(r"[与及、]", topic) else "章节内容指向明确"
    elif kind == "TABLE":
        suffix = "表头与数据口径对应"
    elif kind == "LIST":
        suffix = "分类边界与并列关系清楚"
    elif re.search(r"名称|代码|编码|目录", text):
        suffix = "名称代码与管理口径对应"
    elif re.search(r"教育类型|学历层次|专科|高职", text):
        suffix = "类型定位与培养层次一致"
    elif re.search(r"修业年限|弹性学制|学分制|学籍", text):
        suffix = "学制安排与管理机制衔接"
    elif re.search(r"岗位|职业面向|工作任务|职业能力", text):
        suffix = "岗位任务与能力要求对应"
    elif re.search(r"培养目标|培养规格|素质|知识|能力", text):
        suffix = "培养目标与规格要素贯通"
    elif any(marker in text for marker in ("评价", "审核", "监控", "改进", "反馈")):
        suffix = "评价与反馈关系闭合"
    elif any(marker in text for marker in ("课程", "教学", "实训", "能力")):
        suffix = "课程内容与学习结果对应"
    elif any(marker in text for marker in ("要求", "规定", "必须", "须", "不得")):
        suffix = "要求与适用边界明确"
    elif any(marker in text for marker in ("档案", "记录", "材料", "历史")):
        suffix = "材料与留痕关系明确"
    else:
        suffix = "核心要点与结论衔接清楚"
    candidate = f"{topic}{suffix}"
    if len(candidate) <= 40:
        return candidate
    # A long prose line is not a safe title source. Prefer a complete subject
    # phrase captured before its predicate; never character-slice the topic.
    subject_match = re.match(
        r"^(?:本段|该段|原文|本节)?\s*(.+?)(?:主要|依次|包括|涵盖|由|围绕|说明|"
        r"设置|明确|采用|按照|分为|形成|用于|是|为|应当|应|需)",
        topic,
    )
    subject = subject_match.group(1).strip(" ，。；：、") if subject_match else ""
    return f"{subject}{suffix}" if subject and len(subject) + len(suffix) <= 40 else suffix


def _paragraph_kind(paragraph: ParagraphRecord) -> str:
    text = paragraph.original_content.lstrip()
    if paragraph.role.value in {"HEADING", "TABLE"}:
        return paragraph.role.value
    if re.match(r"^(?:#{1,6}\s+|\d+(?:\.\d+){0,5}[、.．]?\s+)", text):
        return "HEADING" if len([row for row in text.splitlines() if row.strip()]) == 1 else "SECTION_BLOCK"
    if text.startswith("|") and "|" in text[1:]:
        return "TABLE"
    if text.startswith(("- ", "* ", "+ ")) or re.match(r"\d+[.)、]\s*", text):
        return "LIST"
    return "PARAGRAPH"


def _paragraph_elements(paragraph: ParagraphRecord) -> list[str]:
    def complete_unit(value: object) -> str:
        unit = re.sub(r"\s+", " ", str(value or "")).strip(" ，。；：、")
        unit = re.sub(r"^(?:例如|同时|其中|此外|并且|以及)[，、：]?\s*", "", unit)
        if len(unit) < 4:
            return ""
        pairs = (("（", "）"), ("(", ")"), ("“", "”"), ("《", "》"))
        if any(unit.count(left) != unit.count(right) for left, right in pairs):
            return ""
        if re.fullmatch(r"(?:例如|同时|其中|此外|以及|等)", unit):
            return ""
        return unit

    def complete_clauses(value: str) -> list[str]:
        sentences = [
            complete_unit(row)
            for row in re.split(r"[。！？；;\n]+", value)
            if row.strip()
        ]
        result: list[str] = []
        for sentence in sentences:
            if not sentence:
                continue
            if len(sentence) <= 64:
                result.append(sentence)
                continue
            clauses = [
                complete_unit(row)
                for row in re.split(r"[，,：:]+", sentence)
                if row.strip()
            ]
            result.extend(row for row in clauses if row)
        return result

    kind = _paragraph_kind(paragraph)
    if kind == "TABLE":
        rows = [row for row in paragraph.original_content.splitlines() if "|" in row]
        values = [
            complete_unit(value)
            for row in rows
            for value in row.strip(" |").split("|")
            if value.strip() and not re.fullmatch(r"[-: ]+", value)
        ]
    elif kind == "LIST":
        values = [
            complete_unit(re.sub(r"^(?:[-*+]\s+|\d+[.)、]\s*)", "", row.strip()))
            for row in paragraph.original_content.splitlines()
            if re.match(r"^\s*(?:[-*+]\s+|\d+[.)、]\s*)", row)
        ]
    elif kind == "HEADING":
        marker = re.match(r"^(#{1,6})", paragraph.original_content.lstrip())
        level = len(marker.group(1)) if marker else 0
        natural_level = {
            1: "一级标题",
            2: "二级标题",
            3: "三级标题",
            4: "四级小节标题",
            5: "五级小节标题",
            6: "六级小节标题",
        }.get(level, "章节标题")
        values = [_heading_topic(paragraph), natural_level]
    else:
        body = "\n".join(
            line
            for index, line in enumerate(paragraph.original_content.splitlines())
            if not (index == 0 and re.match(r"^\s*#{1,6}\s+", line))
        )
        values = complete_clauses(body)
    values = list(dict.fromkeys(value for value in values if value))
    values = _distributed(values, 4)
    return values[:4]


def _pass_explanation(paragraph: ParagraphRecord) -> tuple[str, str]:
    kind = _paragraph_kind(paragraph)
    elements = [value for value in _paragraph_elements(paragraph) if len(value) <= 58]
    first = elements[0] if elements else _heading_topic(paragraph)
    title = _specific_pass_title(paragraph, kind)

    def quote(value: str) -> str:
        return f"“{value.replace('“', '‘').replace('”', '’')}”"

    named = "、".join(quote(value) for value in elements[:4]) or quote(first)
    text = paragraph.original_content
    if kind == "HEADING":
        content = (
            f"“{first}”准确标示了本节的讨论主题及其章节位置。"
            "标题的概念范围与当前层级相符，没有混入正文结论，读者可以据此识别后续内容边界。"
            "现有标题无需承担额外论证功能，应保留原标题。"
        )
    elif kind == "TABLE":
        content = (
            f"该表完整呈现{named}等可核对维度，表头、数据项与行列位置能够对应。"
            "现有单位、统计范围和比较口径未见相互冲突，既可逐项读取，也可横向核对。"
            "表格信息结构已经满足阅读与复核需要，应保留原表。"
        )
    elif kind == "LIST":
        content = (
            f"该清单并列列出{named}，各项均以完整条目表达对象或职责。"
            "条目层级一致、分类边界可辨，彼此之间未见明显重叠，也没有破坏整体覆盖的关键缺项。"
            "现有清单可直接作为分类说明，应保留原清单。"
        )
    elif any(marker in text for marker in ("评价", "审核", "监控", "改进", "反馈")):
        content = (
            f"本节围绕“{_heading_topic(paragraph)}”具体说明了{named}。"
            "这些要素从评价依据推进到执行、记录或反馈，能够形成可追踪的闭环，且未见责任或范围冲突。"
            "现有论证已覆盖该机制的关键环节，应保留原文。"
        )
    elif any(marker in text for marker in ("课程", "教学", "实训", "能力")):
        content = (
            f"本节围绕“{_heading_topic(paragraph)}”完整呈现{named}。"
            "课程或教学内容与所要形成的知识、能力或学习结果能够相互对应，主要要素之间不存在明显断层。"
            "现有内容已足以说明培养逻辑，应保留原文。"
        )
    elif any(marker in text for marker in ("要求", "规定", "必须", "须", "不得")):
        content = (
            f"本节针对“{_heading_topic(paragraph)}”明确列出{named}。"
            "相关表述能够对应适用对象、具体要求及执行边界，未见关键条件遗漏或规范强度冲突。"
            "现有要求具备直接执行和核对基础，应保留原文。"
        )
    elif kind == "SECTION_BLOCK":
        content = (
            f"本节围绕“{_heading_topic(paragraph)}”依次说明{named}。"
            "这些要素从主题界定推进到具体安排与结果说明，能够共同支撑本节结论，未见关键关系断裂。"
            "现有段落已经形成完整说明，应保留原文。"
        )
    else:
        content = (
            f"原文围绕“{_heading_topic(paragraph)}”说明{named}。"
            "主要信息在对象、条件和结论之间能够相互印证，未见关键要素遗漏、前后冲突或范围扩张。"
            "现有论述已足以支撑读者理解，应保留原文。"
        )
    return title, content


def _valid_pass_semantics(title: str, content: str) -> bool:
    title = re.sub(r"\s+", " ", title or "").strip()
    content = re.sub(r"\s+", " ", content or "").strip()
    if not title or not content or len(title) > 40 or len(content) < 48:
        return False
    if re.search(
        r"SECTION_BLOCK|HEADING|层级标识|事项\s*\d+|(?:task|candidate|scenario|query)_|"
        r"\[\s*\{|\{\s*\"",
        f"{title} {content}",
        re.I,
    ):
        return False
    if re.search(r"(?:等\s*[—>-]|[—>-]\s*等)|(?:例如|同时|其中)等", content):
        return False
    # PASS wording is downstream metadata for an already frozen KEEP decision.
    # Any request for another edit contradicts that decision, even if the
    # response later appends a stock preservation sentence.
    if re.search(
        r"(?:需要|需|应当|应|建议)(?:根据[^。；]{0,24})?"
        r"(?:进一步|继续|适当)?(?:调整|修改|优化|补充|完善|明确|改进|纠正|修订|处理|关注)|"
        r"(?<!不)存在[^。；]{0,30}(?:问题|不足|缺失|冲突)",
        content,
    ):
        return False
    if any(
        content.count(left) != content.count(right)
        for left, right in (("（", "）"), ("(", ")"), ("“", "”"), ("《", "》"))
    ):
        return False
    return any(
        marker in content
        for marker in (
            "保留原文",
            "保留原标题",
            "保留原表",
            "保留原清单",
            "无需修改",
            "无须调整",
            "无需调整",
            "维持现有表述",
            "保持现有表述",
            "不作修改",
        )
    )


def _remove_pass_contradictory_sentences(content: str) -> str:
    """Remove only sentences that request an unresolved edit from a KEEP explanation."""

    contradiction = re.compile(
        r"(?:需要|需|应当|应|建议)(?:根据[^。！？；]{0,24})?"
        r"(?:进一步|继续|适当)?(?:调整|修改|优化|补充|完善|明确|改进|纠正|修订|处理|关注)|"
        r"(?<!不)存在[^。！？；]{0,30}(?:问题|不足|缺失|冲突)"
    )
    sentences = [
        row.strip()
        for row in re.findall(r"[^。！？；]+[。！？；]?", content or "")
        if row.strip()
    ]
    kept = [row for row in sentences if not contradiction.search(row)]
    return "".join(
        row if row[-1] in "。！？" else f"{row.rstrip('；')}。"
        for row in kept
    )


def _repair_pass_explanation(
    paragraph: ParagraphRecord,
    title: str,
    content: str,
) -> tuple[str, str, bool]:
    """Sanitize presentation without second-guessing a usable LLM diagnosis."""

    clean_title = re.sub(r"\s+", " ", title or "").strip()
    clean_content = re.sub(r"\s+", " ", content or "").strip()
    internal_artifact = re.compile(
        r"SECTION_BLOCK|HEADING|事项\s*\d+|(?:task|candidate|scenario|query)_|"
        r"\[\s*\{|\{\s*\"",
        re.I,
    )
    content_unusable = (
        not clean_content
        or internal_artifact.search(clean_content)
        or any(
            clean_content.count(left) != clean_content.count(right)
            for left, right in (("（", "）"), ("(", ")"), ("“", "”"), ("《", "》"))
        )
    )
    if content_unusable:
        fallback_title, fallback_content = _pass_explanation(paragraph)
        return fallback_title, fallback_content, True
    title_unusable = not clean_title or bool(internal_artifact.search(clean_title))
    if title_unusable:
        clean_title = _specific_pass_title(paragraph, _paragraph_kind(paragraph))
    return clean_title, clean_content, title_unusable


def _pass_title_matches_paragraph(paragraph: ParagraphRecord, title: str) -> bool:
    """Reject fluent but unrelated PASS titles without changing KEEP itself."""

    original = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", paragraph.original_content)
    subject = re.sub(
        r"(?:主题与层级定位清晰|数据维度对应清晰|条目分类覆盖完整|"
        r"要素与流程衔接完整|论述关系完整|内容完整|无需修改)$",
        "",
        re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", title or ""),
    )
    if not original or not subject:
        return False
    if subject in original:
        return True
    generic = (
        "明确", "清晰", "完整", "对应", "衔接", "一致", "规范", "闭合", "贯通",
        "主题", "要素", "流程", "关系", "内容", "定位", "范围", "边界",
    )
    subject_core = subject
    for token in generic:
        subject_core = subject_core.replace(token, "")
    if len(subject_core) >= 2 and subject_core in original:
        return True
    shingles = {
        subject_core[index : index + 2]
        for index in range(max(0, len(subject_core) - 1))
        if len(subject_core[index : index + 2]) == 2
    }
    return bool(shingles) and sum(piece in original for piece in shingles) >= min(2, len(shingles))


def _internal_issue_summary(internal_claims: list[Hypothesis]) -> tuple[str, str]:
    issues: list[str] = []
    actions: list[str] = []
    for claim in internal_claims:
        text = re.sub(r"\s+", " ", claim.text).strip()
        target_match = re.search(r"原文[“\"](.+?)[”\"]", text)
        target = _short(target_match.group(1) if target_match else text, 54)
        if "分项、合计或占比" in text or "可复算" in text:
            issue = f"“{target}”中的分项、合计或占比需要保持文内可复算一致"
            action = "核对并统一相关数据口径"
        elif "拆分长句" in text or "压缩重复" in text:
            issue = f"“{target}”信息密度较高，存在长句、重复或衔接不够清楚的问题"
            action = "拆分长句、压缩重复并理顺句间关系"
        elif "优化表达结构" in text or "规范表述" in text:
            issue = f"“{target}”的句式和层次仍可进一步理顺"
            action = "调整句式层次并明确并列或递进关系"
        else:
            issue = f"“{target}”存在可定位的内部表达或一致性问题"
            action = "按原文信息边界完成局部结构调整"
        issues.append(issue)
        actions.append(action)
    return "；".join(dict.fromkeys(issues)), "、".join(dict.fromkeys(actions))


def _source_authority(sources: list[object]) -> str:
    text = " ".join(
        str(
            getattr(source, "title", "")
            or getattr(source, "site_name", "")
            or getattr(source, "url", "")
        )
        for source in sources
    )
    if any(marker in text for marker in ("教育部", "人民政府", "国务院", "gov.cn")):
        return "国家或政府部门公开资料"
    if any(marker in text for marker in ("国家标准", "GB/T", "行业标准")):
        return "国家或行业标准资料"
    if any(marker in text for marker in ("大学", "学院", "学校", "教务处")):
        return "院校公开资料"
    return "公开资料"


def _source_scope_boundary(sources: list[object]) -> str:
    text = " ".join(
        str(getattr(source, "title", ""))
        + " "
        + str(getattr(source, "summary", "") or getattr(source, "snippet", ""))
        for source in sources
    )
    limits: list[str] = []
    if "本科" in text:
        limits.append("其中本科教育内容不能直接移用于高职专科")
    if any(marker in text for marker in ("大学", "学院", "学校", "教务处")):
        limits.append("院校做法不等同于普遍强制要求")
    if re.search(r"(北京|上海|重庆|天津|广东|浙江|江苏|山东|陕西|四川|湖南|河南|河北|安徽|福建|江西|辽宁|吉林|黑龙江|广西|云南|贵州|甘肃|青海|宁夏|新疆|西藏|内蒙古|海南|山西)", text):
        limits.append("外地实施办法仅可作为当地案例")
    if not limits:
        limits.append("资料只适用于其明确覆盖的地区、教育层次、机构类型和政策权限")
    return "；".join(dict.fromkeys(limits))


def _structured_data_summary(snapshot: dict[str, object]) -> str:
    raw = snapshot.get("result_summary") or snapshot.get("summary")
    rows: list[dict[str, object]] = []
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = None
        if isinstance(parsed, list):
            rows = [row for row in parsed if isinstance(row, dict)]
        elif isinstance(parsed, dict):
            rows = [parsed]
    elif isinstance(raw, list):
        rows = [row for row in raw if isinstance(row, dict)]
    if rows:
        industries = list(
            dict.fromkeys(str(row.get("industry_name")) for row in rows if row.get("industry_name"))
        )
        months = sorted(str(row.get("publish_month")) for row in rows if row.get("publish_month"))
        counts = [
            int(row["job_count"])
            for row in rows
            if str(row.get("job_count") or "").isdigit()
        ]
        salaries: list[float] = []
        for row in rows:
            try:
                salaries.append(float(str(row.get("avg_salary") or "")))
            except ValueError:
                continue
        parts = []
        if months:
            parts.append(f"{months[0]}至{months[-1]}")
        if industries:
            parts.append(f"{_short('、'.join(industries), 36)}")
        if counts:
            parts.append(f"展示样本共{sum(counts)}条")
        if salaries:
            parts.append(f"样本平均薪资约{min(salaries):.0f}至{max(salaries):.0f}元")
        if parts:
            return "，".join(parts)
    row_count = int(snapshot.get("row_count") or 0)
    return f"当前数据库返回{row_count}条相关样本记录" if row_count else "当前数据库返回相关样本结果"


_REGION_NAMES = (
    "北京", "上海", "天津", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江",
    "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南", "广东",
    "海南", "四川", "贵州", "云南", "陕西", "甘肃", "青海", "台湾", "内蒙古", "广西",
    "西藏", "宁夏", "新疆", "香港", "澳门",
)
_EDUCATION_SCOPE_MARKERS = (
    "高职专科", "高等职业", "高职", "专科", "职业教育", "中等职业", "中职",
    "普通本科", "本科", "研究生", "硕士", "博士", "普通高中", "高中", "初中", "义务教育",
)
_INSTITUTION_SCOPE_MARKERS = (
    "政府咨询委员会", "政府顾问委员会", "行业协会", "企业", "研究机构", "大学", "本科院校",
    "高职院校", "职业技术学院", "职业学院", "学校专业建设委员会", "专业建设委员会", "中小学",
)
_BUSINESS_SCOPE_MARKERS = (
    "招生管理", "就业统计", "岗位分析", "课程评价", "实习管理", "版本管理", "专业建设",
    "政府咨询", "软件项目", "学校治理", "人才培养", "学籍管理", "毕业资格",
)


def _complete_claim(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip(" ，。；：、")
    sentences = [row.strip(" ，。；：、") for row in re.split(r"[。！？；]+", text) if row.strip()]
    if not sentences:
        return ""
    first = sentences[0]
    if len(first) > 100:
        clauses = [row.strip(" ，。；：、") for row in re.split(r"[，,：:]+", first) if row.strip()]
        first = "，".join(clauses[:2]) if clauses else first
    return first


def _scope_markers(text: str, markers: tuple[str, ...]) -> list[str]:
    return list(dict.fromkeys(marker for marker in markers if marker in text))


_GENERIC_CITY_PREFIXES = {
    "我", "本", "全", "该", "某", "城市", "智慧城", "数字城", "未来城", "生态城",
    "文明城", "卫生城", "园林城", "创新城", "中心城", "海绵城", "低碳城", "宜居城",
}
_ADMIN_REGION_CONTEXT_RE = re.compile(
    r"(?:人民政府|政府|教育局|教育厅|人社局|行政区|地区|地方|辖区|"
    r"大学|学院|学校|职业院校|中小学|某大学|某学院)"
)


def _regions(text: str, *, known_regions: tuple[str, ...] = ()) -> tuple[list[str], int]:
    """Extract administrative regions without accepting arbitrary ``…市`` compounds."""

    values: list[str] = []
    prevented = 0
    known = tuple(value for value in (*_REGION_NAMES, *known_regions) if value)
    normalized_known = {_normalized_region(value) for value in known}
    for name in known:
        if name in text:
            values.append(name)
    for match in re.finditer(r"[\u4e00-\u9fff]{2,6}市", text or ""):
        candidate = match.group(0)
        prefix = candidate[:-1]
        before = text[max(0, match.start() - 8) : match.start()]
        after = text[match.end() : match.end() + 10]
        generic = (
            candidate.endswith("城市")
            or prefix in _GENERIC_CITY_PREFIXES
            or any(prefix.endswith(value) for value in _GENERIC_CITY_PREFIXES)
        )
        contextual = bool(_ADMIN_REGION_CONTEXT_RE.search(f"{before} {after}"))
        # Unknown suffix-only compounds are not regions.  An unknown city is
        # admitted only in explicit administrative context; the current
        # programme region and the project province lexicon remain exact.
        if not generic and (
            _normalized_region(candidate) in normalized_known
            or (contextual and len(prefix) <= 4)
        ):
            values.append(candidate)
        elif candidate not in values:
            prevented += 1
    return list(dict.fromkeys(values)), prevented


def _normalized_region(value: str) -> str:
    return re.sub(r"(?:省|市|自治区|自治州|特别行政区)$", "", value or "").strip()


_TIME_CANDIDATE_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")
_REAL_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?:年)?(?!\d)")
_IDENTIFIER_CONTEXT_RE = re.compile(
    r"(?:专业代码|代码|编码|编号|文号|文件号|版本|version|\bid)\s*[:：#-]?\s*"
    r"[A-Za-z0-9._/-]+",
    re.I,
)
_URL_RE = re.compile(r"(?:https?://|www\.)[^\s，。；、]+", re.I)


def _time_scopes(text: str) -> tuple[list[str], int]:
    """Keep real year scopes while excluding URLs, codes and identifiers."""

    raw = text or ""
    scrubbed = _URL_RE.sub(" ", raw)
    scrubbed = _IDENTIFIER_CONTEXT_RE.sub(" ", scrubbed)
    accepted = [match.group(0) for match in _REAL_YEAR_RE.finditer(scrubbed)]
    broad_candidates = _TIME_CANDIDATE_RE.findall(raw)
    prevented = max(0, len(broad_candidates) - len(accepted))
    return list(dict.fromkeys(accepted)), prevented


_PAGE_RESIDUE_RE = re.compile(
    r"(?:记者\s|通讯员\s|责任编辑|来源[:：]|原标题[:：]|中国网|点击查看|"
    r"上一篇|下一篇|版权所有|ICP备|登录|注册|首页\s*[>＞])",
    re.I,
)
_TRUNCATED_FRAGMENT_RE = re.compile(r"(?:[一二三四五六七八九十着于为与及和的]\d|[…\.]{2,})$")


def _claim_sentences(value: object, *, limit: int = 4) -> list[str]:
    """Return clean, bounded atomic claims; never return a raw page blob."""

    text = re.sub(r"<[^>]+>", " ", str(value or "")).replace("｡", "。")
    text = re.sub(r"\s+", " ", text).strip(" ，。；：、")
    if not text:
        return []
    claims: list[str] = []
    for raw in re.split(r"[。！？；\n]+|(?<=[.!?])\s+", text):
        claim = raw.strip(" ，。；：、")
        if not 6 <= len(claim) <= 220:
            continue
        if _PAGE_RESIDUE_RE.search(claim) or _TRUNCATED_FRAGMENT_RE.search(claim):
            continue
        # A claim must contain an independent predicate or a quantitative fact.
        if not re.search(
            r"(?:是|为|有|达|占|需|应|可|能|不得|必须|包括|要求|规定|"
            r"提高|降低|超过|不少于|不低于|\d+(?:\.\d+)?\s*(?:%|学分|学时|人|年))",
            claim,
        ):
            continue
        claims.append(claim)
    return list(dict.fromkeys(claims))[:limit]


def _claim_authority(claim: str, source_context: str) -> str:
    """Classify authority per claim so a local example cannot taint its source peers."""

    if any(marker in claim for marker in ("教育部", "国务院", "国家标准", "国家规定")):
        return (
            "national_guidance"
            if any(marker in claim for marker in ("指导", "指南", "意见"))
            else "national_requirement"
        )
    if any(marker in claim for marker in ("人民政府", "教育厅", "教育局", "地方实施", "实施办法")):
        return "local_rule"
    if any(marker in claim for marker in ("该校", "大学", "学院", "学校", "教务处")):
        return "school_example"
    if any(marker in claim for marker in ("行业协会", "行业实践")):
        return "industry_practice"
    return _policy_authority(source_context)


def _canonical_scope_groups(values: list[str], kind: str) -> set[str]:
    groups: set[str] = set()
    for value in values:
        if kind == "education":
            if any(marker in value for marker in ("高等职业", "高职", "专科")):
                groups.add("higher_vocational")
            elif any(marker in value for marker in ("中等职业", "中职")):
                groups.add("secondary_vocational")
            elif any(marker in value for marker in ("普通本科", "本科")):
                groups.add("undergraduate")
            elif any(marker in value for marker in ("研究生", "硕士", "博士")):
                groups.add("postgraduate")
            elif any(marker in value for marker in ("普通高中", "高中", "初中", "义务教育")):
                groups.add("general_school")
            elif value == "职业教育":
                groups.add("vocational_unspecified")
        elif kind == "institution":
            if any(marker in value for marker in ("高职院校", "职业技术学院", "职业学院")):
                groups.add("higher_vocational_institution")
            elif any(marker in value for marker in ("本科院校", "大学")):
                groups.add("university")
            else:
                groups.add(value)
        else:
            groups.add(value)
    return groups


def _scope_intersection_mismatch(
    current: list[str], incoming: list[str], *, kind: str
) -> bool:
    if not current or not incoming:
        return False
    current_groups = _canonical_scope_groups(current, kind)
    incoming_groups = _canonical_scope_groups(incoming, kind)
    if kind == "education" and "vocational_unspecified" in incoming_groups:
        incoming_groups.add("higher_vocational")
        incoming_groups.add("secondary_vocational")
    return not bool(current_groups.intersection(incoming_groups))


def _structured_rows(snapshot: dict[str, object]) -> list[dict[str, object]]:
    raw = snapshot.get("result_summary") or snapshot.get("summary")
    if isinstance(raw, list):
        return [row for row in raw if isinstance(row, dict)]
    if isinstance(raw, dict):
        return [raw]
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            return []
        if isinstance(parsed, list):
            return [row for row in parsed if isinstance(row, dict)]
        if isinstance(parsed, dict):
            return [parsed]
    return []


def _policy_authority(source_text: str) -> str:
    if any(marker in source_text for marker in ("教育部", "国务院", "国家标准", "国家规定")):
        return "national_guidance" if any(marker in source_text for marker in ("指导", "指南", "意见")) else "national_requirement"
    if any(marker in source_text for marker in ("人民政府", "教育厅", "教育局", "地方实施", "实施办法")):
        return "local_rule"
    if any(marker in source_text for marker in ("大学", "学院", "学校", "教务处")):
        return "school_example"
    if any(marker in source_text for marker in ("行业协会", "行业实践")):
        return "industry_practice"
    return "public_reference"


_TASK_TOKEN_STOP = {
    "原文",
    "内容",
    "要求",
    "相关",
    "是否",
    "进行",
    "可以",
    "需要",
    "课程",
    "专业",
}


def _task_relevant(claim: str, target_text: str, evidence_requirement: str) -> bool:
    """Conservative lexical gate before a claim can affect one specific task."""

    task_text = f"{target_text} {evidence_requirement}"
    target_units = {
        unit.casefold() for _value, unit in _MEASURE_RE.findall(target_text)
    }
    claim_units = {unit.casefold() for _value, unit in _MEASURE_RE.findall(claim)}
    if target_units and not target_units.intersection(claim_units):
        return False
    claim_numbers = set(re.findall(r"\d+(?:\.\d+)?", claim))
    task_numbers = set(re.findall(r"\d+(?:\.\d+)?", task_text))
    if claim_numbers.intersection(task_numbers):
        return True

    def tokens(value: str) -> set[str]:
        result: set[str] = set()
        for run in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z]{3,}", value):
            if run in _TASK_TOKEN_STOP:
                continue
            if re.fullmatch(r"[\u4e00-\u9fff]+", run):
                result.update(run[index : index + 2] for index in range(len(run) - 1))
            else:
                result.add(run.casefold())
        return result

    overlap = tokens(claim).intersection(tokens(task_text))
    target_relations = {
        marker
        for marker in ("比例", "占比", "不低于", "不少于", "至少", "学分", "学时", "毕业", "聘任", "评价")
        if marker in target_text
    }
    if target_relations and not any(marker in claim for marker in target_relations):
        # 比例/占比 are equivalent relation words.
        if not ({"比例", "占比"}.intersection(target_relations) and re.search(r"(?:比例|占比|%)", claim)):
            return False
    return len(overlap) >= 2


def _atomic_claim_fields(
    claim_text: str,
    *,
    subject: str = "",
) -> dict[str, object]:
    measure = re.search(
        r"(\d+(?:\.\d+)?)\s*(%|学分|学时|课时|小时|周|月|年|人|次|"
        r"credits?|hours?|weeks?|months?|years?)",
        claim_text,
        re.I,
    )
    if any(marker in claim_text for marker in ("不低于", "不少于", "至少", "最低")):
        relation = "MINIMUM_REQUIREMENT"
    elif any(marker in claim_text for marker in ("不得", "禁止", "严禁")):
        relation = "PROHIBITS"
    elif any(marker in claim_text for marker in ("必须", "应当", "要求")):
        relation = "REQUIRES"
    elif any(marker in claim_text for marker in ("建议", "宜", "可")):
        relation = "RECOMMENDS_OR_PERMITS"
    else:
        relation = "STATES"
    return {
        "atomic_claim_text": claim_text,
        "subject": subject,
        "relation": relation,
        "object": claim_text,
        "value": measure.group(1) if measure else "",
        "unit": measure.group(2) if measure else "",
    }


def _build_evidence_scope_contract(
    *,
    paragraph: ParagraphRecord,
    sources: list[object],
    snapshots: list[dict[str, object]],
    session_context: SessionContext,
    claim_type: ClaimType = ClaimType.DESCRIPTIVE_CONTENT,
    origin_task_id: str = "",
    target_text: str = "",
    evidence_requirement: str = "",
    verified_claims: list[EvidenceClaim] | None = None,
) -> dict[str, object]:
    paragraph_text = f"{paragraph.original_content} {paragraph.summary}"
    program_context = session_context.program_context
    current_region = (
        (program_context.employment_region or "").strip()
        if program_context is not None
        else ""
    )
    current_education = _scope_markers(paragraph_text, _EDUCATION_SCOPE_MARKERS)
    current_institutions = _scope_markers(paragraph_text, _INSTITUTION_SCOPE_MARKERS)
    current_business = _scope_markers(paragraph_text, _BUSINESS_SCOPE_MARKERS)
    current_region_normalized = _normalized_region(current_region)
    selected_claims: list[dict[str, object]] = []
    admitted_claims: list[dict[str, object]] = []
    mismatch_dimensions: set[str] = set()
    rejected_scope_atoms: set[str] = set()
    region_false_positive_prevented_count = 0
    time_false_positive_prevented_count = 0

    for verified in verified_claims or []:
        row = verified.model_dump(mode="json")
        row.update(
            {
                "claim": verified.claim_text,
                "source_title": verified.source_title or None,
                "policy_authority": verified.authority_type,
                "professional_field": verified.professional_scope,
                "applicable": verified.admission is EvidenceClaimAdmission.WRITABLE,
                "writable": verified.admission is EvidenceClaimAdmission.WRITABLE,
                "admission": verified.admission.value,
                "claim_class": verified.admission.value,
                "citation_required": verified.admission is EvidenceClaimAdmission.WRITABLE,
            }
        )
        selected_claims.append(row)
        if verified.admission is EvidenceClaimAdmission.WRITABLE:
            admitted_claims.append(row)
        else:
            mismatch_dimensions.update(verified.scope_mismatch_dimensions)

    for source in sources:
        source_id = str(getattr(source, "source_id", "") or "")
        source_url = str(getattr(source, "url", "") or "")
        source_title = str(getattr(source, "title", "") or "").strip()
        source_context = " ".join(
            str(getattr(source, field, "") or "")
            for field in ("title", "site_name", "url")
        )
        claim_texts = _claim_sentences(
            getattr(source, "summary", "") or getattr(source, "snippet", "")
        )
        source_admission, authority_type, authority_reason = source_claim_admission(
            source,
            claim_type=claim_type,
        )
        for claim_index, claim in enumerate(claim_texts):
            scoped_text = f"{claim} {source_context}"
            regions, region_prevented = _regions(
                scoped_text,
                known_regions=(current_region,) if current_region else (),
            )
            times, time_prevented = _time_scopes(scoped_text)
            region_false_positive_prevented_count += region_prevented
            time_false_positive_prevented_count += time_prevented
            education = _scope_markers(scoped_text, _EDUCATION_SCOPE_MARKERS)
            institutions = _scope_markers(scoped_text, _INSTITUTION_SCOPE_MARKERS)
            business = _scope_markers(scoped_text, _BUSINESS_SCOPE_MARKERS)
            authority = _claim_authority(claim, source_context)
            normalized_regions = {_normalized_region(value) for value in regions}
            explicit_local_subject = authority in {"local_rule", "school_example"}
            region_mismatch = bool(
                current_region_normalized
                and (
                    (normalized_regions and current_region_normalized not in normalized_regions)
                    or (
                        explicit_local_subject
                        and current_region_normalized not in _normalized_region(scoped_text)
                    )
                )
            )
            dimensions: list[str] = []
            if region_mismatch:
                dimensions.append("region")
            if _scope_intersection_mismatch(
                current_education, education, kind="education"
            ):
                dimensions.append("education_level")
            if _scope_intersection_mismatch(
                current_institutions, institutions, kind="institution"
            ):
                dimensions.append("institution_type")
            if _scope_intersection_mismatch(
                current_business, business, kind="business"
            ):
                dimensions.append("business_scenario")
            if authority == "school_example" and claim_type in {
                ClaimType.NORMATIVE_REQUIREMENT,
                ClaimType.PROGRAM_CONFIGURATION,
                ClaimType.EXTERNAL_COMPLIANCE,
            }:
                dimensions.append("institution_specific_rule")
            # A source-specific local example may remain selected for audit,
            # but it is not a writable claim when its explicit scope differs.
            admission = source_admission
            if dimensions:
                admission = EvidenceClaimAdmission.SUPPORT_ONLY
            relevance_mismatch = bool(
                origin_task_id
                and not _task_relevant(claim, target_text, evidence_requirement)
            )
            if relevance_mismatch:
                admission = EvidenceClaimAdmission.REJECTED
            elif authority in {"school_example", "public_reference"} and claim_type in {
                ClaimType.EXTERNAL_QUANTIFIED_CLAIM,
                ClaimType.EXTERNAL_COMPLIANCE,
                ClaimType.NORMATIVE_REQUIREMENT,
                ClaimType.PROGRAM_CONFIGURATION,
            }:
                # A news report or another school's rule can contextualise a
                # decision, but may not be transferred into the current plan.
                admission = EvidenceClaimAdmission.SUPPORT_ONLY
            writable = bool(claim) and admission is EvidenceClaimAdmission.WRITABLE
            target_subject = (
                program_context.major_name or "" if program_context is not None else ""
            )
            claim_row: dict[str, object] = {
                "claim_id": (
                    f"claim-{origin_task_id or 'unscoped'}-{source_id or 'source'}-{claim_index}"
                ),
                "origin_task_id": origin_task_id,
                "claim": claim,
                **_atomic_claim_fields(claim, subject=target_subject),
                "source_id": source_id,
                "source_url": source_url,
                "source_title": source_title or None,
                "source_summary": claim,
                "region": regions,
                "education_level": education,
                "institution_type": institutions,
                "entity_scope": next(iter(institutions), "") or target_subject,
                "policy_authority": authority,
                "authority_type": authority_type,
                "professional_field": (
                    program_context.major_name if program_context is not None else None
                ),
                "business_scenario": business,
                "time_scope": times,
                "sample_scope": "source_specific_example"
                if authority in {"school_example", "industry_practice", "public_reference"}
                else None,
                "applicable": writable,
                "writable": writable,
                "admission": admission.value,
                "allowed_operations": (
                    ["FACT_CORRECTION", "INSERT_EVIDENCE"] if writable else []
                ),
                "target_subject": target_subject,
                "claim_class": admission.value,
                "citation_required": admission is EvidenceClaimAdmission.WRITABLE,
                "rejection_reason": (
                    "TASK_TARGET_MISMATCH"
                    if relevance_mismatch
                    else "SCOPE_MISMATCH"
                    if dimensions
                    else authority_reason
                ),
                "scope_mismatch_dimensions": dimensions,
            }
            selected_claims.append(claim_row)
            if writable:
                admitted_claims.append(claim_row)
            else:
                mismatch_dimensions.update(dimensions)
                if "education_level" in dimensions:
                    rejected_scope_atoms.update(education)
                if "institution_type" in dimensions:
                    rejected_scope_atoms.update(institutions)
                if "business_scenario" in dimensions:
                    rejected_scope_atoms.update(business)

    selected_structured: list[dict[str, object]] = []
    structured_dimensions: list[str] = []
    structured_times: list[str] = []
    allow_time_trend = False
    for snapshot in snapshots:
        rows = _structured_rows(snapshot)
        dimensions = list(
            dict.fromkeys(
                str(key)
                for row in rows
                for key in row
                if str(key)
            )
        )
        structured_dimensions.extend(dimensions)
        summary = _structured_data_summary(snapshot)
        months = {str(row.get("publish_month")) for row in rows if row.get("publish_month")}
        structured_times.extend(sorted(months))
        numeric_count = sum("job_count" in row for row in rows)
        grouping_keys = [key for key in dimensions if key not in {"publish_month", "job_count", "avg_salary"}]
        grouped: dict[tuple[object, ...], int] = {}
        for row in rows:
            group = tuple(row.get(key) for key in grouping_keys)
            grouped[group] = grouped.get(group, 0) + 1
        allow_time_trend = allow_time_trend or bool(
            len(months) >= 2 and numeric_count >= 2 and any(count >= 2 for count in grouped.values())
        )
        selected_structured.append(
            {
                "structured_result_id": snapshot.get("structured_result_id"),
                "row_count": snapshot.get("row_count"),
                "returned_dimensions": dimensions,
                "allowed_summary": summary,
                "sample_scope": "selected_rows_only",
            }
        )
        if summary and rows:
            structured_relevance_mismatch = bool(
                origin_task_id
                and not _task_relevant(summary, target_text, evidence_requirement)
            )
            structured_admission = (
                EvidenceClaimAdmission.REJECTED
                if structured_relevance_mismatch
                else EvidenceClaimAdmission.WRITABLE
            )
            claim_row = {
                "claim_id": f"claim-{snapshot.get('structured_result_id') or 'structured'}",
                "origin_task_id": origin_task_id,
                "claim": summary,
                **_atomic_claim_fields(
                    summary,
                    subject=(
                        program_context.major_name or ""
                        if program_context is not None
                        else ""
                    ),
                ),
                "source_id": str(snapshot.get("structured_result_id") or ""),
                "source_title": "selected_structured_result",
                "region": [],
                "education_level": [],
                "institution_type": [],
                "entity_scope": (
                    program_context.major_name or "" if program_context is not None else ""
                ),
                "policy_authority": "sample_data",
                "authority_type": "FIRST_PARTY",
                "professional_field": (
                    program_context.major_name if program_context is not None else None
                ),
                "business_scenario": [],
                "time_scope": sorted(months),
                "sample_scope": "selected_rows_only",
                "returned_dimensions": dimensions,
                "applicable": not structured_relevance_mismatch,
                "writable": not structured_relevance_mismatch,
                "admission": structured_admission.value,
                "claim_class": structured_admission.value,
                "citation_required": not structured_relevance_mismatch,
                "allowed_operations": (
                    ["FACT_CORRECTION", "INSERT_EVIDENCE"]
                    if not structured_relevance_mismatch
                    else []
                ),
                "target_subject": (
                    program_context.major_name or ""
                    if program_context is not None
                    else ""
                ),
                "rejection_reason": (
                    "TASK_TARGET_MISMATCH"
                    if structured_relevance_mismatch
                    else "ADMITTED"
                ),
                "scope_mismatch_dimensions": [],
            }
            selected_claims.append(claim_row)
            if not structured_relevance_mismatch:
                admitted_claims.append(claim_row)
    structured_dimensions = list(dict.fromkeys(structured_dimensions))
    allowed_claims = list(
        dict.fromkeys(
            str(row.get("claim") or "") for row in admitted_claims if row.get("claim")
        )
    )
    admitted_authorities = {
        str(row.get("policy_authority") or "") for row in admitted_claims
    }
    admitted_regions = list(
        dict.fromkeys(
            str(region)
            for row in admitted_claims
            for region in list(row.get("region") or [])
            if region
        )
    )
    admitted_education = list(
        dict.fromkeys(
            str(value)
            for row in admitted_claims
            for value in list(row.get("education_level") or [])
            if value
        )
    )
    admitted_institutions = list(
        dict.fromkeys(
            str(value)
            for row in admitted_claims
            for value in list(row.get("institution_type") or [])
            if value
        )
    )
    admitted_business = list(
        dict.fromkeys(
            str(value)
            for row in admitted_claims
            for value in list(row.get("business_scenario") or [])
            if value
        )
    )
    forbidden_transfers: list[str] = []
    if "region" in mismatch_dimensions:
        forbidden_transfers.append(
            f"异地来源只能保留为有归属的参考，不得写成{current_region}的现行规则或事实"
        )
    if "education_level" in mismatch_dimensions:
        forbidden_transfers.append(
            f"不匹配的教育层次不得转写为{'、'.join(current_education)}要求"
        )
    if "institution_type" in mismatch_dimensions:
        forbidden_transfers.append(
            f"不匹配的机构规则不得转写为{'、'.join(current_institutions)}制度"
        )
    if "business_scenario" in mismatch_dimensions:
        forbidden_transfers.append(
            f"不匹配的业务场景不得跨场景转写为{'、'.join(current_business)}事实或规则"
        )
    if admitted_authorities.intersection(
        {"school_example", "industry_practice", "public_reference"}
    ):
        forbidden_transfers.append("来源仅可作为有明确归属的参考案例，不得表述为普遍强制要求")
    if snapshots:
        forbidden_transfers.append(
            "结构化结果只能支持返回列和已收录样本，不得推断未返回的类别、地区总体或人群总体"
        )
    if not admitted_claims:
        forbidden_transfers.append(
            "DOCUMENT_INTERNAL 为事实封闭修订，只能重组原文，不得新增日期、数值、政策、地区、机构或管理规则"
        )
    allow_normative_transfer = bool(
        "national_requirement" in admitted_authorities
        or "local_rule" in admitted_authorities
    )
    admitted_text = " ".join(allowed_claims)
    forbidden_atoms = sorted(
        atom
        for atom in rejected_scope_atoms
        if atom not in admitted_text and atom not in paragraph_text
    )
    return {
        "admitted_claims": admitted_claims,
        "selected_claims": selected_claims,
        "allowed_evidence_claims": allowed_claims,
        "selected_source_titles": list(
            dict.fromkeys(
                str(getattr(source, "title", "") or "").strip()
                for source in sources
                if str(getattr(source, "title", "") or "").strip()
            )
        ),
        "scope_constraints": {
            "current_region": current_region or None,
            "source_regions": admitted_regions,
            "current_education_levels": current_education,
            "source_education_levels": admitted_education,
            "current_institution_types": current_institutions,
            "source_institution_types": admitted_institutions,
            "policy_authority": (
                next(iter(admitted_authorities))
                if len(admitted_authorities) == 1
                else "mixed_claim_level"
                if admitted_authorities
                else "document_internal"
            ),
            "professional_field": (
                program_context.major_name if program_context is not None else None
            ),
            "source_professional_fields": [],
            "current_business_scenarios": current_business,
            "source_business_scenarios": admitted_business,
            "time_scope": list(dict.fromkeys([
                *(
                    str(value)
                    for row in admitted_claims
                    for value in list(row.get("time_scope") or [])
                    if value
                ),
                *structured_times,
            ])),
            "sample_scope": "selected_rows_only" if snapshots else None,
            "structured_dimensions": structured_dimensions,
            "allow_time_trend": allow_time_trend,
            "allow_normative_transfer": allow_normative_transfer,
            "region_mismatch": "region" in mismatch_dimensions,
            "education_level_mismatch": "education_level" in mismatch_dimensions,
            "institution_type_mismatch": "institution_type" in mismatch_dimensions,
            "business_scenario_mismatch": "business_scenario" in mismatch_dimensions,
        },
        "forbidden_transfers": list(dict.fromkeys(forbidden_transfers)),
        "forbidden_atoms": forbidden_atoms,
        "structured_evidence": selected_structured,
        "fact_closed": not admitted_claims,
        "has_safe_allowed_claim": bool(admitted_claims),
        "scope_mismatch_dimensions": sorted(mismatch_dimensions),
        "region_false_positive_prevented_count": region_false_positive_prevented_count,
        "time_false_positive_prevented_count": time_false_positive_prevented_count,
    }


def _public_basis_piece(value: object, *, title: bool = False) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip(" ，。；：、")
    if not text or re.match(r"^(?:附件\s*\d*|信息名称|搜索|各二级学院)", text, re.I):
        return ""
    if re.search(
        r"DOCUMENT_INTERNAL|fact_closed|validator|scenario|redis|query_|task_|\{\s*\"",
        text,
        re.I,
    ):
        return ""
    if not title and len(re.findall(r"[A-Za-z]", text)) > len(re.findall(r"[\u4e00-\u9fff]", text)):
        return ""
    return text if len(text) <= (72 if title else 96) else ""


def _public_limitations(values: object) -> list[str]:
    rows = values if isinstance(values, list) else []
    cleaned: list[str] = []
    for value in rows:
        text = re.sub(r"\s+", " ", str(value or "")).strip(" ，。；：、")
        if not text:
            continue
        if "DOCUMENT_INTERNAL" in text or "事实封闭" in text:
            text = "最终表述仅限原文已有事实与要求，不得新增外部规则"
        if text not in cleaned:
            cleaned.append(text)
    # Several mismatch dimensions can emit the same leading restriction with
    # different tails. Keep the more informative complete clause only once.
    result: list[str] = []
    for text in cleaned:
        if any(text in existing for existing in result):
            continue
        result = [existing for existing in result if existing not in text]
        result.append(text)
    return result[:2]


def _scope_contract_basis(contract: dict[str, object], *, topic: str = "当前段落") -> str:
    claims = list(
        dict.fromkeys(
            text
            for text in (
                _public_basis_piece(value)
                for value in (contract.get("allowed_evidence_claims") or [])
            )
            if text
        )
    )
    constraints = dict(contract.get("scope_constraints") or {})
    limitations = _public_limitations(contract.get("forbidden_transfers"))
    source_titles = list(
        dict.fromkeys(
            text
            for text in (
                _public_basis_piece(value, title=True)
                for value in (contract.get("selected_source_titles") or [])
            )
            if text
        )
    )[:2]
    if contract.get("structured_evidence"):
        support = "；".join(claims) or "当前数据库返回选定样本"
        boundary = "；".join(limitations) or "结果只适用于已收录样本，不能代表未覆盖总体"
        return (
            f"依据当前数据库已选样本，数据支持“{support}”。"
            f"返回维度为{'、'.join(str(value) for value in constraints.get('structured_dimensions', [])) or '现有查询列'}；"
            f"{boundary}。"
        )
    if claims:
        authority_names = {
            "national_requirement": "国家规范资料",
            "national_guidance": "国家指导性资料",
            "local_rule": "地方实施资料",
            "school_example": "院校公开案例",
            "industry_practice": "行业实践资料",
            "public_reference": "公开参考资料",
        }
        authority = authority_names.get(str(constraints.get("policy_authority")), "公开资料")
        source_label = (
            "“" + "、".join(source_titles[:2]) + "”"
            if source_titles
            else ""
        )
        support = "；".join(claims[:2])
        boundary = "；".join(limitations) or "资料只适用于其明确地区、教育层次、机构类型和政策权限"
        return f"依据所选{authority}{source_label}，资料直接支持“{support}”。{boundary}。"
    if source_titles:
        boundary = "；".join(limitations) or "资料的适用范围不足以支持向当前段落迁移新事实"
        return (
            f"所选资料“{'、'.join(source_titles)}”仅用于核对“{topic}”的适用范围，"
            f"未形成可直接写入的新结论。{boundary}；最终编辑仍以原文已有事实和要求为依据。"
        )
    return (
        "依据原文内部结构与一致性检查。本次修订不使用外部资料，只能调整原有表达和组织，"
        "不得新增原文没有的事实、数值、政策、地区或制度要求。"
    )


def _scope_contract_instruction(contract: dict[str, object]) -> str:
    claims = [str(value) for value in contract.get("allowed_evidence_claims", []) if value]
    forbidden = [str(value) for value in contract.get("forbidden_transfers", []) if value]
    allowed_text = "；".join(claims) if claims else "仅使用原文已有事实"
    forbidden_text = "；".join(forbidden)
    return (
        f"可执行证据范围：只可使用“{allowed_text}”。"
        f"强制限制：{forbidden_text or '不得新增未获来源支持的事实或要求'}。"
    )


def _rewrite_explanation(
    paragraph: ParagraphRecord,
    internal_claims: list[Hypothesis],
    bundles: list[AISearchEvidenceBundle],
    snapshots: list[dict[str, object]],
    *,
    selected_source_ids: set[str] | None = None,
    selected_structured_ids: set[str] | None = None,
    scope_contract: dict[str, object] | None = None,
) -> tuple[str, str, str, str]:
    elements = _paragraph_elements(paragraph)
    first = elements[0] if elements else _short(paragraph.original_content, 48)
    second = elements[1] if len(elements) > 1 else "原有要求"
    sources = [
        source
        for bundle in bundles
        for source in bundle.sources
        if selected_source_ids is None or source.source_id in selected_source_ids
    ]
    selected_snapshots = [
        snapshot
        for snapshot in snapshots
        if selected_structured_ids is None
        or str(snapshot.get("structured_result_id") or "") in selected_structured_ids
    ]
    if selected_snapshots:
        snapshot = selected_snapshots[0]
        summary = _structured_data_summary(snapshot)
        basis = (
            _scope_contract_basis(scope_contract, topic=_heading_topic(paragraph))
            if scope_contract is not None
            else f"依据当前数据库样本，{summary}。该结果可用于补充当前段落中的区域或行业观察，但只反映已收录样本，不能代表全部企业、地区、月份或总体薪资水平。"
        )
        return (
            f"{_short(_heading_topic(paragraph), 12)}样本依据需明确",
            f"当前数据库样本显示，{summary}。原文已经说明“{first}”和“{second}”，但尚未交代这一观察的数据口径。建议将结果作为样本性补充，并明确时间和样本范围；该数据不能代表未覆盖地区、机构、月份或行业总体，也不得改变原有要求。",
            f"补充“{summary}”这一数据库观察及其时间、样本边界，同时保留“{first}”和原有规范强度。",
            basis,
        )
    if sources:
        selected = sources[:2]
        authority = _source_authority(selected)
        clean_names = list(
            dict.fromkeys(
                name
                for name in (
                    _public_basis_piece(
                        source.title or source.site_name or source.url,
                        title=True,
                    )
                    for source in selected
                )
                if name
            )
        )
        source_names = "、".join(f"“{name}”" for name in clean_names) or "所选外部资料"
        contract_claims = [
            _public_basis_piece(value)
            for value in (
                scope_contract.get("allowed_evidence_claims", [])
                if scope_contract is not None
                else []
            )
        ]
        contract_claims = [value for value in contract_claims if value]
        support = "；".join(contract_claims[:2])
        contract_limits = (
            _public_limitations(scope_contract.get("forbidden_transfers"))
            if scope_contract is not None
            else []
        )
        scope_boundary = "；".join(contract_limits) or _source_scope_boundary(selected)
        basis = (
            _scope_contract_basis(scope_contract, topic=_heading_topic(paragraph))
            if scope_contract is not None
            else f"依据{authority}{source_names}。资料明确支持“{support}”，可用于补充当前段落的相关依据；{scope_boundary}，且不能据此改变未被证据否定的对象、数值或本地要求。"
        )
        if not support:
            return (
                f"{_short(_heading_topic(paragraph), 12)}外部依据适用性不足",
                f"原文已经说明“{first}”和“{second}”。所选{authority}{source_names}可用于核对背景，"
                f"但未形成可直接迁移到本段的新结论；本次仅整理原文已有表达与衔接。{scope_boundary}，"
                "原有主体、数值、职责和规范强度保持不变。",
                f"仅整理“{first}”与“{second}”的表达关系，不写入未获直接支持的外部事实。",
                basis,
            )
        return (
            f"{_short(_heading_topic(paragraph), 12)}证据结论与范围需衔接",
            f"原文已说明“{first}”和“{second}”，所选{authority}{source_names}直接支持“{support}”。"
            f"当前缺口是证据结论尚未与本段对象及适用范围准确衔接；本次只补充来源明确支持的内容。"
            f"{scope_boundary}，原有主体、数值和更严格要求保持不变。",
            f"将“{support}”与原文相关论述衔接，并明确其地区、教育层次或机构范围；保留原有数值及规范强度。",
            basis,
        )
    issue, action = _internal_issue_summary(internal_claims)
    issue = issue or "段落句间结构与语义衔接存在可定位的内部问题"
    action = action or "按原文信息边界完成局部结构调整"
    title = (
        "数据口径需保持一致"
        if "可复算" in issue
        else "长句与重复表述需理顺"
        if any(marker in issue for marker in ("长句", "重复"))
        else f"{_short(_heading_topic(paragraph), 12)}表达层次需优化"
    )
    return (
        title,
        f"原文内部检查发现，{issue}。段落已经涵盖“{first}”和“{second}”，核心信息并不缺失，但表达层次仍需处理。本次应{action}；原有责任主体、课程或事项名称、明确数值、适用范围和规范强度必须保持不变。",
        f"{action}，并重新组织“{first}”与“{second}”的衔接；原有主体、数值、适用范围和强制性要求保持不变。",
        f"依据原文内部结构检查，{issue}。本次仅调整句式、标点或内容组织，不使用外部资料，也不新增政策、数据、事实或改变原有规范强度。",
    )


def _valid_revision_basis_text(
    value: str,
    *,
    has_external: bool,
    source_titles: list[str],
) -> bool:
    """Accept model-authored public basis when it is specific and display-safe."""

    text = re.sub(r"\s+", " ", value or "").strip()
    if not 48 <= len(text) <= 420:
        return False
    if re.search(
        r"SECTION_BLOCK|HEADING|DOCUMENT_INTERNAL|Validator|fallback|fact_closed|"
        r"内部主张|内部意见指出|内部建议指出|(?:task|candidate|scenario|query)_|"
        r"\[\s*\{|\{\s*\"|相关完整表述|附件\s*\d*[:：]?",
        text,
        re.I,
    ):
        return False
    if any(
        text.count(left) != text.count(right)
        for left, right in (("（", "）"), ("(", ")"), ("“", "”"), ("《", "》"))
    ):
        return False
    if has_external:
        mentions_source = any(title and title in text for title in source_titles)
        return mentions_source or (
            "依据" in text
            and any(marker in text for marker in ("资料", "文件", "标准", "来源", "数据", "样本"))
            and any(marker in text for marker in ("支持", "说明", "表明", "用于", "核对"))
        )
    return (
        "原文" in text
        and any(marker in text for marker in ("长句", "重复", "衔接", "层次", "句式", "术语", "结构", "标点"))
        and any(marker in text for marker in ("不使用外部", "未使用外部", "仅依据", "不新增", "保持不变"))
    )


_BOUND_RE = re.compile(
    r"(?:不低于|不少于|至少|最低|minimum(?:\s+of)?|at\s+least)\s*"
    r"(\d+(?:\.\d+)?)\s*(%|学分|学时|课时|小时|周|月|年|人|次|credits?|hours?|weeks?|years?)",
    re.I,
)
_COURSE_ATTRIBUTE_MARKERS = ("必修", "选修", "限选", "任选", "required", "elective")
_PROTECTED_FORM_RE = re.compile(
    r"(?:签名|签字|盖章|印章|审批|审核|负责人|日期|年\s*月\s*日)\s*[:：]?\s*"
    r"(?:[_＿—\-\s]{2,}|[|｜]\s*[|｜]|$)",
    re.I | re.M,
)
_EXECUTABLE_ACTIONS = frozenset(
    {
        RewriteActionType.FIX_TYPO,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESTRUCTURE_SENTENCE,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.REPAIR_STRUCTURE,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
        RewriteActionType.FACT_CORRECTION,
        RewriteActionType.INSERT_EVIDENCE,
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
        RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
        RewriteActionType.NARROW_CLAIM,
        RewriteActionType.STATE_EVIDENCE_BOUNDARY,
        RewriteActionType.ADD_SCOPE_BOUNDARY,
        RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
        RewriteActionType.LINK_EXISTING_REQUIREMENTS,
    }
)


def _typed_evidence_claims(contract: dict[str, object]) -> list[EvidenceClaim]:
    claims: list[EvidenceClaim] = []
    for index, raw in enumerate(contract.get("selected_claims", [])):
        if not isinstance(raw, dict):
            continue
        admission_raw = str(raw.get("admission") or "REJECTED")
        try:
            admission = EvidenceClaimAdmission(admission_raw)
        except ValueError:
            admission = EvidenceClaimAdmission.REJECTED
        allowed_operations: list[RewriteActionType] = []
        for value in raw.get("allowed_operations", []):
            try:
                allowed_operations.append(RewriteActionType(str(value)))
            except ValueError:
                continue

        def first(raw_row: dict[str, object], name: str) -> str:
            value = raw_row.get(name)
            if isinstance(value, list):
                return str(value[0]) if value else ""
            return str(value or "")

        claim_text = str(raw.get("claim") or raw.get("atomic_claim_text") or "")
        subject = str(raw.get("subject") or raw.get("target_subject") or "")
        atomic = _atomic_claim_fields(claim_text, subject=subject)
        claims.append(
            EvidenceClaim(
                claim_id=str(raw.get("claim_id") or f"claim-{index}"),
                origin_task_id=str(raw.get("origin_task_id") or ""),
                source_id=str(raw.get("source_id") or ""),
                source_url=str(raw.get("source_url") or ""),
                source_title=str(raw.get("source_title") or ""),
                source_summary=str(raw.get("source_summary") or ""),
                derived_from=str(raw.get("derived_from") or "SOURCE_SUMMARY_ONLY"),
                claim_text=claim_text,
                atomic_claim_text=str(
                    raw.get("atomic_claim_text") or atomic["atomic_claim_text"]
                ),
                subject=subject,
                relation=str(raw.get("relation") or atomic["relation"]),
                object=str(raw.get("object") or atomic["object"]),
                value=str(raw.get("value") or atomic["value"]),
                unit=str(raw.get("unit") or atomic["unit"]),
                authority_type=str(raw.get("authority_type") or "OTHER"),
                education_level=first(raw, "education_level"),
                region=first(raw, "region"),
                institution_type=first(raw, "institution_type"),
                entity_scope=str(raw.get("entity_scope") or first(raw, "institution_type")),
                professional_scope=str(raw.get("professional_field") or ""),
                time_scope=first(raw, "time_scope") or "UNKNOWN",
                normative_strength=(
                    "MUST"
                    if any(x in str(raw.get("claim") or "") for x in ("必须", "应当", "不得"))
                    else "SHOULD"
                    if any(x in str(raw.get("claim") or "") for x in ("建议", "宜", "应"))
                    else "CASE"
                ),
                admission=admission,
                claim_class=admission,
                allowed_operations=allowed_operations,
                citation_required=bool(raw.get("citation_required", admission is EvidenceClaimAdmission.WRITABLE)),
                target_subject=subject,
                target_relation=str(raw.get("target_relation") or ""),
                admission_reasons=[str(value) for value in raw.get("admission_reasons", [])],
                scope_mismatch_dimensions=[
                    str(value) for value in raw.get("scope_mismatch_dimensions", [])
                ],
                rejection_reason=str(raw.get("rejection_reason") or ""),
            )
        )
    return claims


_MEASURE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(%|学分|学时|课时|小时|周|月|年|人|次|credits?|hours?|weeks?|years?)",
    re.I,
)


def _claim_match_atoms(value: str) -> set[str]:
    result = {
        token.casefold()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", value)
    }
    for run in re.findall(r"[\u4e00-\u9fff]{2,}", value):
        result.update(run[index : index + 2] for index in range(len(run) - 1))
    return result


def _claim_target_relevance(target: str, claim: EvidenceClaim) -> int:
    """Rank an atomic Claim against the exact document target, not its Source."""

    target_atoms = _claim_match_atoms(target)
    claim_atoms = _claim_match_atoms(claim.claim_text)
    overlap = len(target_atoms.intersection(claim_atoms))
    if not overlap:
        return 0
    score = overlap
    target_measure_contexts = [
        target[max(0, match.start() - 12) : match.end() + 12]
        for match in _MEASURE_RE.finditer(target)
    ]
    claim_measure_contexts = [
        claim.claim_text[max(0, match.start() - 12) : match.end() + 12]
        for match in _MEASURE_RE.finditer(claim.claim_text)
    ]
    if target_measure_contexts and claim_measure_contexts:
        score += max(
            len(_claim_match_atoms(left).intersection(_claim_match_atoms(right)))
            for left in target_measure_contexts
            for right in claim_measure_contexts
        ) * 4
    if any(marker in target for marker in ("不低于", "不得低于", "至少", "要求")) and any(
        marker in claim.claim_text for marker in ("不低于", "不得低于", "至少", "超过", "要求")
    ):
        score += 12
    return score


def _most_relevant_claims(
    target: str,
    claims: list[EvidenceClaim],
    *,
    evidence_requirement: str = "",
) -> list[EvidenceClaim]:
    requirement = evidence_requirement.strip()
    enforce_requirement = bool(
        requirement
        and "可追溯一手来源" not in requirement
        and "直接对应原文主体" not in requirement
        and not any(claim.source_url for claim in claims)
    )
    target_atoms = _claim_match_atoms(target)
    requirement_atoms = _claim_match_atoms(requirement) - target_atoms
    scored: list[tuple[EvidenceClaim, int]] = []
    for claim in claims:
        score = _claim_target_relevance(target, claim)
        if enforce_requirement and len(requirement_atoms) >= 4:
            requirement_hits = requirement_atoms.intersection(
                _claim_match_atoms(claim.claim_text)
            )
            if len(requirement_hits) < 2:
                score = 0
            else:
                score += len(requirement_hits) * 6
        scored.append((claim, score))
    best = max((score for _, score in scored), default=0)
    return [claim for claim, score in scored if best > 0 and score == best]


def _select_action_claims(
    target: str,
    claims: list[EvidenceClaim],
    *,
    evidence_requirement: str = "",
    target_fact_atoms: list[str] | tuple[str, ...] = (),
) -> tuple[list[EvidenceClaim], dict[str, object]]:
    """Select every evidence Claim needed by one executable Action.

    ``_most_relevant_claims`` intentionally returns only the highest-scoring
    Claims because it is also used to classify the task-level evidence
    outcome.  Action authorization has a different obligation: a compound
    target must retain one (or more) Claims for *each* covered fact atom.  The
    old ``direct_*[:1]`` projection silently discarded the other atoms.  This
    helper therefore performs a small, deterministic coverage pass over the
    original admission-filtered candidates and emits an audit record.
    """

    available = list(dict.fromkeys(claim.claim_id for claim in claims if claim.claim_id))
    atoms = list(
        dict.fromkeys(
            str(value).strip()
            for value in target_fact_atoms
            if str(value).strip()
        )
    )
    units = atoms or [target.strip()]
    selected_ids: list[str] = []
    covered: list[str] = []
    uncovered: list[str] = []

    if atoms:
        strategy = "FACT_ATOM_COVERAGE"
        for unit in units:
            scored = [
                (claim, _claim_target_relevance(unit, claim))
                for claim in claims
            ]
            best = max((score for _, score in scored), default=0)
            winners = [claim for claim, score in scored if best > 0 and score == best]
            if winners:
                covered.append(unit)
                for claim in winners:
                    if claim.claim_id and claim.claim_id not in selected_ids:
                        selected_ids.append(claim.claim_id)
            else:
                uncovered.append(unit)
        # If atom extraction produced no usable match, do not authorize an
        # unrelated lower-quality Claim merely because it exists.  This is a
        # fail-closed path and is explicitly visible in the audit below.
    else:
        strategy = "TARGET_TOP_SCORE_ALL_TIES"
        winners = _most_relevant_claims(
            target,
            claims,
            evidence_requirement=evidence_requirement,
        )
        for claim in winners:
            if claim.claim_id and claim.claim_id not in selected_ids:
                selected_ids.append(claim.claim_id)
        if winners:
            covered.append(target.strip())
        else:
            uncovered.append(target.strip())

    selected = [claim for claim in claims if claim.claim_id in set(selected_ids)]
    omitted = [claim_id for claim_id in available if claim_id not in set(selected_ids)]
    omission_reasons = {
        claim_id: (
            "NO_TARGET_COVERAGE"
            if uncovered and not selected_ids
            else "LOWER_RELEVANCE_OR_NOT_REQUIRED"
        )
        for claim_id in omitted
    }
    audit: dict[str, object] = {
        "available_claim_ids": available,
        "selected_claim_ids": [claim.claim_id for claim in selected],
        "omitted_claim_ids": omitted,
        "omission_reasons": omission_reasons,
        "target_fact_atoms": atoms,
        "covered_target_fact_atoms": covered,
        "uncovered_target_fact_atoms": uncovered,
        "selection_strategy": strategy,
        "fail_closed": bool(uncovered and not selected_ids),
    }
    return selected, audit


def _task_evidence_outcome(
    paragraph: ParagraphRecord,
    task: Hypothesis,
    claims: list[EvidenceClaim],
) -> EvidenceOutcome:
    """Resolve one explicit outcome for one external task; never collapse tasks."""

    usable = [
        claim
        for claim in claims
        if claim.admission
        in {EvidenceClaimAdmission.WRITABLE, EvidenceClaimAdmission.SUPPORT_ONLY}
    ]
    if not usable:
        if any(claim.rejection_reason == "SCOPE_MISMATCH" for claim in claims):
            return EvidenceOutcome.SCOPE_MISMATCH
        return EvidenceOutcome.NO_ADMISSIBLE_DIRECT_CLAIM

    target = task.source_claim if task.source_claim in paragraph.original_content else paragraph.original_content
    direct_usable = _most_relevant_claims(
        target,
        usable,
        evidence_requirement=task.evidence_requirement,
    )
    if not direct_usable:
        return EvidenceOutcome.NO_ADMISSIBLE_DIRECT_CLAIM
    if (
        not any(
            claim.admission is EvidenceClaimAdmission.WRITABLE
            for claim in direct_usable
        )
        and any(claim.rejection_reason == "SCOPE_MISMATCH" for claim in direct_usable)
    ):
        return EvidenceOutcome.SCOPE_MISMATCH
    direct_writable = [
        claim
        for claim in direct_usable
        if claim.admission is EvidenceClaimAdmission.WRITABLE
    ]
    # Resolve target-level partiality before numeric equality/strictness. A
    # matching value for one target atom must not make a multi-atom target look
    # fully supported while another target atom is unresolved.
    contract_fact_atoms = [
        str(value).strip()
        for value in list(
            getattr(task.contract, "target_fact_atoms", [])
            if task.contract is not None
            else []
        )
        if str(value).strip()
    ]
    fact_atoms = list(dict.fromkeys(contract_fact_atoms))
    supported_fact_atoms: list[str] = []
    unresolved_fact_atoms: list[str] = []
    for fact_atom in fact_atoms:
        matched = _most_relevant_claims(
            fact_atom,
            claims,
            evidence_requirement="",
        )
        if any(
            claim.admission is EvidenceClaimAdmission.WRITABLE
            for claim in matched
        ):
            supported_fact_atoms.append(fact_atom)
        else:
            unresolved_fact_atoms.append(fact_atom)
    target_tokens = _claim_match_atoms(target)
    supported_tokens = set().union(
        *(
            _claim_match_atoms(claim.claim_text).intersection(target_tokens)
            for claim in direct_writable
        ),
        set(),
    )
    unresolved_tokens = set().union(
        *(
            _claim_match_atoms(claim.claim_text).intersection(target_tokens)
            for claim in claims
            if claim.admission is not EvidenceClaimAdmission.WRITABLE
            and _claim_target_relevance(target, claim) > 0
        ),
        set(),
    ) - supported_tokens
    genuinely_partial = bool(
        direct_writable
        and (
            supported_fact_atoms
            and unresolved_fact_atoms
            or len(target_tokens) >= 4
            and len(supported_tokens) >= 2
            and len(unresolved_tokens) >= 2
        )
    )
    if genuinely_partial:
        return EvidenceOutcome.PARTIALLY_SUPPORTS
    original_measures = {
        (unit.casefold(), float(value)) for value, unit in _MEASURE_RE.findall(target)
    }
    evidence_measures = {
        (unit.casefold(), float(value))
        for claim in direct_writable
        for value, unit in _MEASURE_RE.findall(claim.claim_text)
    }
    for unit, original_value in sorted(original_measures, key=lambda row: -row[1]):
        comparable = [value for claim_unit, value in evidence_measures if claim_unit == unit]
        if comparable:
            evidence_value = max(comparable)
            if original_value > evidence_value:
                return EvidenceOutcome.ORIGINAL_ALREADY_STRICTER
            if original_value == evidence_value:
                return EvidenceOutcome.SUPPORTS_ORIGINAL

    claim_text = " ".join(claim.claim_text for claim in direct_writable)
    if any(marker in claim_text for marker in ("不支持", "无法支持", "与其相反", "并非")):
        return EvidenceOutcome.REFUTES_HYPOTHESIS
    if direct_writable:
        return EvidenceOutcome.SUPPORTS_HYPOTHESIS
    if any(claim.rejection_reason == "SCOPE_MISMATCH" for claim in claims):
        return EvidenceOutcome.SCOPE_MISMATCH
    return EvidenceOutcome.INCONCLUSIVE


def _internal_actions(
    paragraph: ParagraphRecord,
    claims: list[Hypothesis],
) -> list[RewriteActionContract]:
    actions: list[RewriteActionContract] = []
    original = paragraph.original_content
    protected = [match.group(0) for match in _BOUND_RE.finditer(original)]

    def add_deterministic(
        action_type: RewriteActionType,
        target: str,
        expected: str,
    ) -> None:
        if any(action.action_type is action_type and action.target_text == target for action in actions):
            return
        actions.append(
            RewriteActionContract(
                action_id=f"action-{paragraph.paragraph_id}-deterministic-{len(actions)}",
                action_type=action_type,
                origin_type=RewriteActionOrigin.DOCUMENT_INTERNAL,
                priority=(
                    RewriteActionPriority.PRIMARY
                    if not actions
                    else RewriteActionPriority.SECONDARY
                ),
                target_text=target,
                expected_change=expected,
                must_preserve=protected,
                forbidden_changes=["新增原文没有的事实", "改变课程属性或规范强度"],
            )
        )

    # General heading truncation: a heading ending in “能力模” is an incomplete
    # lexical unit, independently observable without relying on an LLM hypothesis.
    heading_typo = re.search(r"(?m)^#{1,6}\s*[^\n]*?(能力模)\s*$", original)
    if heading_typo:
        add_deterministic(RewriteActionType.FIX_TYPO, "能力模", "能力模块")

    duplicate = ""
    logical_units = re.split(r"(?:</p>|[。；\n])", original, flags=re.I)
    for logical_unit in logical_units:
        parenthetical_units = re.findall(
            r"[\u4e00-\u9fffA-Za-z0-9]+(?:（[^）\n]{2,40}）|\([^\)\n]{2,40}\))",
            logical_unit,
        )
        duplicate = next(
            (unit for unit in parenthetical_units if parenthetical_units.count(unit) > 1),
            "",
        )
        if duplicate:
            break
    if duplicate:
        add_deterministic(
            RewriteActionType.REMOVE_DUPLICATION,
            duplicate,
            "删除完全重复项，仅保留一次完整表述",
        )

    credit_matches = list(re.finditer(r"共\s*(\d+(?:\.\d+)?)\s*学分", original))
    if len(credit_matches) >= 3:
        component_total = sum(float(match.group(1)) for match in credit_matches[:-1])
        stated_total = float(credit_matches[-1].group(1))
        if component_total != stated_total:
            expected_total = f"{component_total:g}"
            add_deterministic(
                RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
                credit_matches[-1].group(0),
                f"按前述分项合计，将段末总学分由{stated_total:g}修正为{expected_total}学分",
            )

    for index, claim in enumerate(claims):
        if _is_table_non_executable_diagnostic(claim):
            continue
        target = (claim.source_claim or "").strip()
        if not target or target not in original:
            continue
        instruction = " ".join(
            value
            for value in (claim.text, claim.supported_action, claim.inconclusive_action)
            if value
        )
        action_type: RewriteActionType | None = None
        expected = ""
        required_atoms: list[str] = []
        replacement = re.search(
            r"[‘“\"']([^’”\"']+)[’”\"']\s*(?:改为|更正为|替换为)\s*"
            r"[‘“\"']([^’”\"']+)[’”\"']",
            instruction,
        )
        if replacement:
            action_type = RewriteActionType.FIX_TYPO
            target = replacement.group(1)
            expected = replacement.group(2)
        elif claim.claim_type_hint is ClaimType.INTERNAL_ARITHMETIC or any(
            marker in instruction for marker in ("计算冲突", "合计冲突", "总计错误", "文内矛盾")
        ):
            action_type = RewriteActionType.RESOLVE_INTERNAL_CONFLICT
            expected = claim.supported_action or "消除可确定的文内计算冲突"
        elif "重复" in instruction:
            # A model allegation is not deterministic proof.  Reuse the same
            # structural verifier as Hypothesis Admission so a recurring term
            # in different semantic roles cannot become a deletion Action.
            from agents.hypothesis.admission import deterministic_duplicate_target

            proven_duplicate = deterministic_duplicate_target(original)
            duplicate_target = (
                target
                if proven_duplicate and original.count(target) > 1
                else proven_duplicate
            )
            if duplicate_target:
                action_type = RewriteActionType.REMOVE_DUPLICATION
                target = duplicate_target
                expected = "删除一个完全重复项，并保留一次完整表述"
        elif any(marker in instruction for marker in ("标题不完整", "层级错误", "结构错误", "修复标题")):
            action_type = RewriteActionType.REPAIR_STRUCTURE
            expected = claim.supported_action or "修复明确的结构问题"
        elif any(marker in instruction for marker in ("术语不一致", "术语统一", "规范术语")):
            action_type = RewriteActionType.NORMALIZE_TERM
            expected = claim.supported_action or "统一目标术语"
        elif any(
            marker in instruction
            for marker in (
                "未明确说明如何确保",
                "未说明如何确保",
                "缺少具体措施",
                "未明确具体措施",
                "缺少衔接关系",
                "未形成闭环",
            )
        ):
            sentences = [
                row.strip()
                for row in re.split(r"(?<=[。！？；])|\n+", original)
                if row.strip() and not row.strip().startswith("#")
            ]
            action_markers = (
                "审核",
                "评价",
                "管理",
                "保障",
                "落实",
                "监控",
                "检查",
                "审查",
            )
            target_sentence = next(
                (
                    sentence
                    for sentence in reversed(sentences)
                    if any(marker in sentence for marker in action_markers)
                ),
                "",
            )
            target_index = (
                sentences.index(target_sentence) if target_sentence in sentences else -1
            )
            context_sentence = next(
                (
                    sentence
                    for sentence in reversed(sentences[:target_index])
                    if re.search(r"(?:应|需|必须|要求|原则)", sentence)
                ),
                "",
            )
            subject_match = re.search(
                r"([\u4e00-\u9fffA-Za-z0-9]{2,16})(?:应|需|必须|要求)",
                context_sentence,
            )
            context_atom = subject_match.group(1) if subject_match else ""
            action_atom = next(
                (marker for marker in action_markers if marker in target_sentence),
                "",
            )
            if (
                target_sentence
                and context_atom
                and action_atom
                and context_atom not in target_sentence
            ):
                action_type = RewriteActionType.LINK_EXISTING_REQUIREMENTS
                target = target_sentence
                required_atoms = [context_atom, action_atom]
                expected = (
                    f"在目标句中明确“{action_atom}”覆盖前文已有的“{context_atom}”要求，"
                    "形成可读的内部落实关系；不得新增主体、制度、标准、频次、数值或外部事实"
                )
        elif any(marker in instruction for marker in ("长句", "衔接", "句式", "语序", "层次不清")):
            # Readability prose such as "优化句式/衔接" has no deterministic
            # completion predicate.  Until Judgment supplies a concrete
            # split/merge/order contract, it is a diagnosis note rather than an
            # executable Action; otherwise synonym swaps become fake revisions.
            continue
        if action_type is None:
            continue
        if actions and action_type is RewriteActionType.RESTRUCTURE_SENTENCE:
            # Do not let a vague paraphrase displace a concrete deterministic issue.
            continue
        actions.append(
            RewriteActionContract(
                action_id=f"action-{paragraph.paragraph_id}-internal-{index}",
                action_type=action_type,
                origin_task_id=claim.hypothesis_id,
                origin_type=RewriteActionOrigin.DOCUMENT_INTERNAL,
                priority=(
                    RewriteActionPriority.PRIMARY
                    if not actions
                    else RewriteActionPriority.SECONDARY
                ),
                target_text=target,
                expected_change=expected,
                required_atoms=required_atoms,
                must_preserve=protected,
                forbidden_changes=["新增原文没有的事实", "改变课程属性或规范强度"],
            )
        )
    return actions


def _judgment_actions(
    paragraph: ParagraphRecord,
    internal_claims: list[Hypothesis],
    external_tasks: list[Hypothesis],
    evidence_claims_by_task: dict[str, list[EvidenceClaim]],
    outcomes: dict[str, EvidenceOutcome],
    *,
    selection_audits: dict[str, dict[str, object]] | None = None,
) -> list[RewriteActionContract]:
    actions = _internal_actions(paragraph, internal_claims)
    for task in external_tasks:
        task_id = task.hypothesis_id
        target = (task.source_claim or "").strip() or paragraph.original_content
        if target not in paragraph.original_content:
            raise ValueError(
                f"external task {task_id} lacks an exact paragraph target"
            )
        outcome = outcomes[task_id]
        task_claims = evidence_claims_by_task.get(task_id, [])
        writable = [
            claim
            for claim in task_claims
            if claim.admission is EvidenceClaimAdmission.WRITABLE
        ]
        usable = [
            claim
            for claim in task_claims
            if claim.admission
            in {EvidenceClaimAdmission.WRITABLE, EvidenceClaimAdmission.SUPPORT_ONLY}
        ]
        target_fact_atoms = list(
            dict.fromkeys(
                str(value).strip()
                for value in (
                    list(getattr(task.contract, "target_fact_atoms", []))
                    if task.contract is not None
                    else []
                )
                if str(value).strip()
            )
        )
        selected_audit: dict[str, object] = {}
        forced_document_patch: bool | None = None
        diagnosis_valid = bool(
            task.contract is not None
            and task.contract.problem_atoms
            and task.contract.admission_status.value == "ADMITTED"
            and outcome is not EvidenceOutcome.REFUTES_HYPOTHESIS
        )
        if outcome is EvidenceOutcome.SUPPORTS_HYPOTHESIS:
            action_type = (
                RewriteActionType.FACT_CORRECTION
                if task.relation.value == "oppose"
                else RewriteActionType.STRENGTHEN_WITH_EVIDENCE
            )
            expected = "依据准入的原子证据修正目标事实，不复制来源页文或新增未证实细节"
            selected_claims, selected_audit = _select_action_claims(
                target,
                writable,
                evidence_requirement=task.evidence_requirement,
                target_fact_atoms=target_fact_atoms,
            )
            selected = [claim.claim_id for claim in selected_claims]
        elif outcome is EvidenceOutcome.REFUTES_HYPOTHESIS:
            action_type = RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS
            expected = "撤回该修订假设，保留原文事实并删除与反证冲突的外部归因"
            selected_claims, selected_audit = _select_action_claims(
                target,
                usable,
                evidence_requirement=task.evidence_requirement,
                target_fact_atoms=target_fact_atoms,
            )
            selected = [claim.claim_id for claim in selected_claims]
        elif outcome is EvidenceOutcome.SUPPORTS_ORIGINAL:
            action_type = RewriteActionType.STRENGTHEN_WITH_EVIDENCE
            expected = "保持原文结论，只补充与目标直接相关且可归因的简洁证据语境"
            selected_claims, selected_audit = _select_action_claims(
                target,
                usable,
                evidence_requirement=task.evidence_requirement,
                target_fact_atoms=target_fact_atoms,
            )
            selected = [claim.claim_id for claim in selected_claims]
        elif outcome is EvidenceOutcome.ORIGINAL_ALREADY_STRICTER:
            action_type = RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT
            expected = "保留原文更严格的数值要求；仅说明外部材料是较低基线，不得下调原值"
            selected_claims, selected_audit = _select_action_claims(
                target,
                usable,
                evidence_requirement=task.evidence_requirement,
                target_fact_atoms=target_fact_atoms,
            )
            selected = [claim.claim_id for claim in selected_claims]
        elif outcome is EvidenceOutcome.PARTIALLY_SUPPORTS:
            action_type = RewriteActionType.NARROW_CLAIM
            expected = "将目标表述收窄到证据实际支持的主体、范围和条件，并保留未决边界"
            # A partial outcome authorises only the target-relevant writable
            # atom. Reference-only/rejected claims may explain the boundary,
            # but must never become the source of a正文 mutation.
            selected_claims, selected_audit = _select_action_claims(
                target,
                writable,
                evidence_requirement=task.evidence_requirement,
                target_fact_atoms=target_fact_atoms,
            )
            selected = [claim.claim_id for claim in selected_claims]
        elif outcome is EvidenceOutcome.SCOPE_MISMATCH:
            problem_atoms = {
                str(getattr(atom, "value", atom)).upper()
                for atom in (
                    task.contract.problem_atoms
                    if task.contract is not None
                    else []
                )
            }
            unsupported_assertion = bool(
                any(
                    marker in problem
                    for problem in problem_atoms
                    for marker in (
                        "UNSUPPORTED",
                        "EXTERNAL_ASSERTION",
                        "OVERCLAIM",
                        "SCOPE",
                    )
                )
                and re.search(
                    r"(?:已|目前|现有|建成|建有|拥有|打造了|国际级|国家级|省级|唯一|全部)",
                    target,
                )
            )
            if diagnosis_valid and unsupported_assertion:
                action_type = RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION
                expected = (
                    "仅处理目标中无法跨范围验证的既成事实：将其改为本方案可执行的建设目标、"
                    "实施安排或明确条件；不得添加‘在本方案现有范围内’等空泛限定语，"
                    "不得写入外校事实、检索过程或来源适用性说明"
                )
                forced_document_patch = True
            else:
                action_type = RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS
                expected = (
                    "证据适用范围与目标不一致，且没有安全、具体的正文改进获授权；保留原文，"
                    "不得插入通用范围短语或外部事实"
                )
                forced_document_patch = False
            selected = []
        elif outcome is EvidenceOutcome.INCONCLUSIVE:
            action_type = RewriteActionType.STATE_EVIDENCE_BOUNDARY
            expected = (
                "仅用原文事实重述目标句，去除没有原文依据的绝对化或外部归因；"
                "正文不得提及检索、证据不足、来源或待核验"
            )
            selected_claims, selected_audit = _select_action_claims(
                target,
                usable,
                evidence_requirement=task.evidence_requirement,
                target_fact_atoms=target_fact_atoms,
            )
            selected = [claim.claim_id for claim in selected_claims]
        else:
            action_type = RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION
            expected = (
                "将目标句改写为主体明确的本方案表述，仅重组原文已有事实；"
                "不得新增事实，也不得在正文提及检索、证据、来源或核验过程"
            )
            selected = []
        selected_claims = [
            claim for claim in task_claims if claim.claim_id in set(selected)
        ]
        if selection_audits is not None and selected_audit:
            selection_audits[task_id] = selected_audit
        # Evidence sufficiency selects the direction and authorises external
        # atoms; it does not erase an independently admitted document defect.
        # When evidence is inconclusive/mismatched, execute only the bounded
        # document-facing qualification encoded above.
        document_patch_required = (
            forced_document_patch
            if forced_document_patch is not None
            else bool(
                diagnosis_valid
                or selected
                and action_type
                in {
                    RewriteActionType.FACT_CORRECTION,
                    RewriteActionType.INSERT_EVIDENCE,
                    RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
                    RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
                    RewriteActionType.NARROW_CLAIM,
                }
            )
        )
        actions.append(
            RewriteActionContract(
                action_id=f"action-{paragraph.paragraph_id}-external-{task_id}",
                action_type=action_type,
                origin_task_id=task_id,
                origin_type=RewriteActionOrigin.EXTERNAL_SEARCH,
                evidence_outcome=outcome,
                priority=RewriteActionPriority.PRIMARY,
                target_text=target,
                expected_change=expected,
                must_preserve=["未被证据触及的原文内容、结构、数值和规范强度"],
                forbidden_changes=[
                    "跨主体、跨地区、跨学校或跨教育层次外推",
                    "复制记者电头、网页正文、截断片段或完整来源摘要",
                ],
                selected_claim_ids=selected,
                selected_source_ids=list(
                    dict.fromkeys(claim.source_id for claim in selected_claims if claim.source_id)
                ),
                selected_source_urls=list(
                    dict.fromkeys(claim.source_url for claim in selected_claims if claim.source_url)
                ),
                required_atoms=[
                    "DIAGNOSIS_VALID" if diagnosis_valid else "DIAGNOSIS_INVALID",
                    (
                        "EVIDENCE_SUFFICIENT"
                        if any(claim.admission is EvidenceClaimAdmission.WRITABLE for claim in selected_claims)
                        else "EVIDENCE_INSUFFICIENT"
                    ),
                ],
                document_patch_required=document_patch_required,
            )
        )
    attributes = [
        marker for marker in _COURSE_ATTRIBUTE_MARKERS if marker.casefold() in paragraph.original_content.casefold()
    ]
    if attributes:
        actions.append(
            RewriteActionContract(
                action_id=f"action-{paragraph.paragraph_id}-preserve-course-attribute",
                action_type=RewriteActionType.PRESERVE_COURSE_ATTRIBUTE,
                origin_type=RewriteActionOrigin.PROTECTION,
                priority=RewriteActionPriority.PROTECTION,
                target_text="、".join(attributes),
                expected_change="保持课程属性不变",
                must_preserve=attributes,
                document_patch_required=False,
            )
        )
    if _PROTECTED_FORM_RE.search(paragraph.original_content):
        actions.append(
            RewriteActionContract(
                action_id=f"action-{paragraph.paragraph_id}-protect-field",
                action_type=RewriteActionType.PROTECT_FIELD,
                origin_type=RewriteActionOrigin.PROTECTION,
                priority=RewriteActionPriority.PROTECTION,
                target_text=_PROTECTED_FORM_RE.search(paragraph.original_content).group(0),
                expected_change="保持人工填写字段为空",
                forbidden_changes=["填写签名、盖章、审批或人工日期"],
                document_patch_required=False,
            )
        )
    return actions


def _selected_action_sources(
    actions: list[RewriteActionContract],
    claims: list[EvidenceClaim],
    valid_source_ids: set[str],
    bundles: list[AISearchEvidenceBundle],
) -> tuple[list[EvidenceClaim], list[str], list[str]]:
    """Reconstruct final sources solely from claims used by body patches."""

    used_claim_ids = {
        claim_id
        for action in actions
        if action.document_patch_required
        for claim_id in action.selected_claim_ids
    }
    used_claims = [claim for claim in claims if claim.claim_id in used_claim_ids]
    source_ids = list(
        dict.fromkeys(
            sorted(
                claim.source_id
                for claim in used_claims
                if claim.source_id and claim.source_id in valid_source_ids
            )
        )
    )[:5]
    selected = set(source_ids)
    source_urls = list(
        dict.fromkeys(
            [
                *(
                    claim.source_url
                    for claim in used_claims
                    if claim.source_id in selected and claim.source_url
                ),
                *(
                    str(source.url)
                    for bundle in bundles
                    for source in bundle.sources
                    if source.source_id in selected and source.url
                ),
            ]
        )
    )[:5]
    return used_claims, source_ids, source_urls


def _align_rewrite_explanations(
    diagnosis_title: str,
    diagnosis_content: str,
    revision_reason_plan: str,
    reason: str,
    actions: list[RewriteActionContract],
) -> tuple[str, str, str, str]:
    """Remove KEEP prose when executable actions authorize a body rewrite."""

    if not actions:
        return diagnosis_title, diagnosis_content, revision_reason_plan, reason
    contradictory_keep = re.compile(
        r"(?:应|建议|无需|不必)?(?:继续)?保留原文|无需修改|不作修改|保持不变"
    )
    action_summary = "、".join(
        dict.fromkeys(action.action_type.value for action in actions)
    )
    if contradictory_keep.search(diagnosis_content):
        diagnosis_content = (
            f"该段已授权执行{action_summary}；修订仅限动作合同指定的目标文本和保护约束。"
        )
    if contradictory_keep.search(diagnosis_title):
        diagnosis_title = "执行已授权的局部修订"
    if contradictory_keep.search(revision_reason_plan):
        revision_reason_plan = (
            f"按已授权的{action_summary}修改目标内容，并保持未授权事实、数值和结构不变。"
        )
    if contradictory_keep.search(reason):
        reason = f"AUTHORIZED_REWRITE_ACTIONS:{action_summary}"
    return diagnosis_title, diagnosis_content, revision_reason_plan, reason


_EXACT_SEMANTIC_ACTIONS = frozenset(
    {
        RewriteActionType.FIX_TYPO,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
    }
)
_CLAIM_MATERIALIZING_ACTIONS = frozenset(
    {
        RewriteActionType.FACT_CORRECTION,
        RewriteActionType.INSERT_EVIDENCE,
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
        RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
        RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
        RewriteActionType.NARROW_CLAIM,
        RewriteActionType.STATE_EVIDENCE_BOUNDARY,
        RewriteActionType.ADD_SCOPE_BOUNDARY,
        RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
    }
)


def _action_expected_literal(action: RewriteActionContract) -> str:
    expected = action.expected_change.strip()
    if action.action_type in {RewriteActionType.FIX_TYPO, RewriteActionType.NORMALIZE_TERM}:
        match = re.search(
            r"(?:改为|更正为|替换为|修改为|统一为)\s*[‘“\"']?([^’”\"'；。]+)", expected
        )
        return (match.group(1) if match else expected).strip(" ‘“\"'’”")
    if action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT:
        match = re.search(
            r"(?:修正|更正|调整)[^。；]{0,48}?(?:为|至)\s*[‘“\"']?(?:共\s*)?"
            r"(\d+(?:\.\d+)?\s*(?:学分|学时|课时|小时|周|月|年|%))|"
            r"(?:总(?:计|学分)(?:为|至))\s*"
            r"(\d+(?:\.\d+)?\s*(?:学分|学时|课时|小时|周|月|年|%))",
            expected,
        )
        if match:
            return next(
                value.replace(" ", "") for value in match.groups() if value
            )
        return ""
    return ""


def _action_replacement_pair(action: RewriteActionContract) -> tuple[str, str] | None:
    if action.action_type not in {
        RewriteActionType.FIX_TYPO,
        RewriteActionType.NORMALIZE_TERM,
    }:
        return None
    match = re.search(
        r"(?:将|把)\s*[‘“\"'](?P<old>[^’”\"']{1,80})[’”\"']"
        r"[^。；]{0,40}?(?:改为|更正为|替换为|修改为|统一为)\s*"
        r"[‘“\"'](?P<new>[^’”\"']{1,80})[’”\"']",
        action.expected_change or "",
    )
    if match is None:
        return None
    old = match.group("old").strip()
    new = match.group("new").strip()
    return (old, new) if old and new and old != new else None


def _remove_entire_target_requested(expected_change: str) -> bool:
    value = re.sub(r"\s+", "", expected_change or "")
    return bool(
        re.search(r"(?:删除|移除|删去)(?:该|此|上述|重复的)?(?:整句|句子|表述|内容)", value)
        or re.search(r"(?:删除|移除|删去)重复的句子", value)
    )


def _repeated_action_atom(paragraph: ParagraphRecord, action: RewriteActionContract) -> str:
    """Recover the repeated atomic unit from an LLM's wider target span."""

    candidates = re.findall(
        r"[\u4e00-\u9fffA-Za-z0-9]+(?:（[^）\n]{2,80}）|\([^\)\n]{2,80}\))",
        action.target_text,
    )
    repeated = next(
        (
            value
            for value in candidates
            if candidates.count(value) > 1
            and paragraph.original_content.count(value) > 1
        ),
        "",
    )
    return repeated or action.target_text


def _local_numeric_components(
    original: str,
    *,
    target_start: int,
    expected_change: str,
    unit: str,
) -> list[str]:
    """Select the nearby components named by the Action, not every prior number."""

    prefix = original[:target_start]
    clauses = [
        row.strip()
        for row in re.split(r"[；;。\n]+", prefix)
        if row.strip()
    ]
    meaningful = {
        token
        for run in re.findall(r"[\u4e00-\u9fff]{3,}", expected_change)
        for token in (run[index : index + 2] for index in range(len(run) - 1))
        if token not in {"更正", "学分", "总数", "匹配", "前文", "提到", "具体", "数目", "之和"}
    }
    scored: list[tuple[int, int, str]] = []
    for index, clause in enumerate(clauses):
        values = [
            match.group(1)
            for match in _MEASURE_RE.finditer(clause)
            if match.group(2).casefold() == unit.casefold()
        ]
        if not values:
            continue
        score = sum(token in clause for token in meaningful)
        if score:
            scored.extend((score, index, value) for value in values)
    focused = [row for row in scored if row[0] >= 2]
    if len(focused) >= 2:
        return [row[2] for row in sorted(focused, key=lambda row: row[1])]
    nearby = [
        match.group(1)
        for match in _MEASURE_RE.finditer("；".join(clauses[-3:]))
        if match.group(2).casefold() == unit.casefold()
    ]
    # A terminal total commonly sums three adjacent semicolon-delimited
    # components.  Truncating this list to two made a valid 4+4+4=12 contract
    # internally impossible.  The three-clause window above is already the
    # locality bound, so retain every same-unit component in that window.
    return nearby


def _local_target_anchor(
    paragraph: ParagraphRecord,
    action: RewriteActionContract,
    diagnosis_text: str,
) -> str:
    target = action.target_text.strip()
    original = paragraph.original_content
    replacement_source = re.search(
        r"(?:将|把)(?:提到的|原文中的)?\s*[‘“\"']?([^’”\"'，,；。]{1,80})"
        r"[’”\"']?\s*(?:替换|改|更正)(?:为|成)",
        action.expected_change,
    )
    if replacement_source:
        old_text = replacement_source.group(1).strip()
        if old_text and old_text not in target and old_text in original:
            for row in re.split(r"(?<=[。！？；])|\n+", original):
                if old_text in row and row.strip():
                    return re.sub(r"^#+\s*", "", row.strip())
    if target and target in original and target != original and len(target) <= 900:
        return target
    candidates = [
        row.strip()
        for row in re.split(r"(?<=[。！？；])|\n+", original)
        if 8 <= len(row.strip()) <= 900 and not row.strip().startswith("#")
    ]
    if not candidates:
        return target or original

    def tokens(value: str) -> set[str]:
        result: set[str] = set()
        for run in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z]{3,}", value):
            if re.fullmatch(r"[\u4e00-\u9fff]+", run):
                result.update(run[index : index + 2] for index in range(len(run) - 1))
            else:
                result.add(run.casefold())
        return result

    wanted = tokens(f"{diagnosis_text} {action.expected_change}")
    return max(candidates, key=lambda row: (len(tokens(row) & wanted), len(row)))


def _complete_sentence_anchor(original: str, anchor: str) -> str:
    """Expand a clause-level boundary target to its containing prose sentence."""

    if not anchor or re.search(r"[。！？；]$", anchor):
        return anchor
    start = original.find(anchor)
    if start < 0:
        return anchor
    end = start + len(anchor)
    right_match = re.search(r"[。！？；]", original[end:])
    if right_match is None:
        return anchor
    sentence_end = end + right_match.end()
    next_tag = original.find("<", end)
    if next_tag >= 0 and next_tag < sentence_end:
        # Do not cross an HTML cell boundary to manufacture a larger target.
        return anchor
    left_candidates = [
        original.rfind(marker, 0, start)
        for marker in ("。", "！", "？", "；", "\n", ">")
    ]
    sentence_start = max(left_candidates) + 1
    expanded = original[sentence_start:sentence_end].strip()
    if anchor not in expanded or len(expanded) > 900:
        return anchor
    return expanded


def _action_target_occurrences(
    actions: list[RewriteActionContract],
    items: list[Hypothesis],
) -> dict[str, int]:
    """Carry parser-proven target occurrences into the executable plan.

    ``RewriteActionContract`` intentionally keeps the public Action shape
    compact, while Hypothesis already owns parser-proven row/cell coordinates.
    Join them by ``origin_task_id`` so a repeated short value or identical HTML
    row can never silently collapse to the first textual occurrence.
    """

    item_by_id = {item.hypothesis_id: item for item in items}
    occurrences: dict[str, int] = {}
    for action in actions:
        item = item_by_id.get(action.origin_task_id)
        if item is None or item.contract is None:
            continue
        target = action.target_text.strip()
        matching = {
            span.occurrence
            for span in item.contract.target_spans
            if span.anchor_text.strip() == target
        }
        if len(matching) == 1:
            occurrences[action.action_id] = next(iter(matching))
    return occurrences


def _nth_occurrence_start(text: str, anchor: str, occurrence: int) -> int:
    """Return the start of one 1-based exact occurrence, or ``-1``."""

    cursor = 0
    for _ in range(max(1, occurrence)):
        start = text.find(anchor, cursor)
        if start < 0:
            return -1
        cursor = start + len(anchor)
    return start


def _semantic_contract_for_decision(
    paragraph: ParagraphRecord,
    *,
    decision: ParagraphJudgmentDecision,
    actions: list[RewriteActionContract],
    evidence_claims: list[EvidenceClaim],
    task_outcomes: dict[str, EvidenceOutcome],
    action_target_occurrences: dict[str, int] | None = None,
) -> SemanticRevisionContract | None:
    """Compile Judgment output into the only executable production contract."""

    ordered = [action for action in actions if action.action_type in _EXECUTABLE_ACTIONS]
    if not ordered:
        return None
    claim_by_id = {claim.claim_id: claim for claim in evidence_claims}
    occurrence_by_action = dict(action_target_occurrences or {})
    span_by_anchor: dict[tuple[str, int], SemanticTargetSpan] = {}
    action_span: dict[str, str] = {}
    for action in ordered:
        anchor = _local_target_anchor(
            paragraph,
            action,
            f"{decision.diagnosis_title} {decision.diagnosis_content}",
        )
        if action.action_type in {
            RewriteActionType.ADD_SCOPE_BOUNDARY,
            RewriteActionType.STATE_EVIDENCE_BOUNDARY,
            RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
        }:
            anchor = _complete_sentence_anchor(paragraph.original_content, anchor)
        if not anchor or anchor not in paragraph.original_content:
            continue
        declared_occurrence = (
            occurrence_by_action.get(action.action_id)
            if anchor == action.target_text.strip()
            else None
        )
        if declared_occurrence is not None:
            occurrence = max(1, declared_occurrence)
            start = _nth_occurrence_start(
                paragraph.original_content,
                anchor,
                occurrence,
            )
        else:
            # Non-table legacy/prose Actions do not carry parser coordinates.
            # Retain their established first-occurrence semantics. Table
            # Actions always enter through ``declared_occurrence`` above, so a
            # repeated short cell or duplicate row cannot use this fallback.
            occurrence = 1
            start = paragraph.original_content.find(anchor)
        if start < 0:
            continue
        span_key = (anchor, occurrence)
        span = span_by_anchor.get(span_key)
        if span is None:
            span = SemanticTargetSpan(
                span_id=f"span-{paragraph.paragraph_id}-{len(span_by_anchor)}",
                anchor=anchor,
                occurrence=max(1, occurrence),
                prefix_context=paragraph.original_content[max(0, start - 32) : start],
                suffix_context=paragraph.original_content[
                    start + len(anchor) : start + len(anchor) + 32
                ],
                action_ids=[],
            )
            span_by_anchor[span_key] = span
        span.action_ids.append(action.action_id)
        action_span[action.action_id] = span.span_id

    predicates_by_action: dict[str, list[SemanticAcceptancePredicate]] = {}
    effects: list[SemanticAcceptancePredicate] = []
    obligations: list[SemanticCitationObligation] = []
    for action in ordered:
        span_id = action_span.get(action.action_id, "")
        literal = _action_expected_literal(action)
        predicates: list[SemanticAcceptancePredicate] = []
        if not action.document_patch_required:
            preservation_atoms = (
                [value for value in action.must_preserve if value]
                if action.origin_type is RewriteActionOrigin.PROTECTION
                and action.must_preserve
                else [action.target_text]
            )
            predicates.extend(
                SemanticAcceptancePredicate(
                    predicate_id=f"predicate-{action.action_id}-preserve-{index}",
                    predicate_type=SemanticPredicateType.FACT_ATOM_PRESERVED,
                    action_id=action.action_id,
                    span_id=span_id,
                    old_text=atom,
                )
                for index, atom in enumerate(preservation_atoms)
            )
        elif action.action_type in {RewriteActionType.FIX_TYPO, RewriteActionType.NORMALIZE_TERM}:
            replacement_pair = _action_replacement_pair(action)
            exact_old, exact_new = (
                replacement_pair
                if replacement_pair is not None
                and paragraph.original_content.count(replacement_pair[0]) == 1
                else (action.target_text, literal)
            )
            predicates.append(
                SemanticAcceptancePredicate(
                    predicate_id=f"predicate-{action.action_id}-exact",
                    predicate_type=SemanticPredicateType.EXACT_REPLACEMENT,
                    action_id=action.action_id,
                    span_id=span_id,
                    old_text=exact_old,
                    new_text=exact_new,
                )
            )
        elif action.action_type is RewriteActionType.REMOVE_DUPLICATION:
            repeated_atom = _repeated_action_atom(paragraph, action)
            predicates.append(
                SemanticAcceptancePredicate(
                    predicate_id=f"predicate-{action.action_id}-count",
                    predicate_type=SemanticPredicateType.COUNT_EQUALS,
                    action_id=action.action_id,
                    span_id=span_id,
                    old_text=repeated_atom,
                    expected_count=(
                        0
                        if paragraph.original_content.count(repeated_atom) == 1
                        and _remove_entire_target_requested(action.expected_change)
                        else 1
                    ),
                )
            )
        elif action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT:
            conflict_predicates = [
                    SemanticAcceptancePredicate(
                        predicate_id=f"predicate-{action.action_id}-old-absent",
                        predicate_type=SemanticPredicateType.OLD_TEXT_ABSENT,
                        action_id=action.action_id,
                        span_id=span_id,
                        old_text=action.target_text,
                    ),
                    SemanticAcceptancePredicate(
                        predicate_id=f"predicate-{action.action_id}-new-present",
                        predicate_type=SemanticPredicateType.NEW_TEXT_PRESENT,
                        action_id=action.action_id,
                        span_id=span_id,
                        new_text=literal,
                    ),
                ]
            expected_measure = _MEASURE_RE.search(literal)
            target_start = paragraph.original_content.rfind(action.target_text)
            if expected_measure and target_start >= 0:
                expected_unit = expected_measure.group(2)
                component_values = _local_numeric_components(
                    paragraph.original_content,
                    target_start=target_start,
                    expected_change=action.expected_change,
                    unit=expected_unit,
                )
                if len(component_values) >= 2:
                    conflict_predicates.append(
                        SemanticAcceptancePredicate(
                            predicate_id=f"predicate-{action.action_id}-numeric-sum",
                            predicate_type=SemanticPredicateType.NUMERIC_SUM_EQUALS,
                            action_id=action.action_id,
                            span_id=span_id,
                            expected_value=expected_measure.group(1),
                            component_values=component_values,
                            unit=expected_unit,
                        )
                    )
            predicates.extend(conflict_predicates)
        elif action.action_type is RewriteActionType.LINK_EXISTING_REQUIREMENTS:
            predicates.extend(
                [
                    SemanticAcceptancePredicate(
                        predicate_id=f"predicate-{action.action_id}-materiality",
                        predicate_type=SemanticPredicateType.MINIMUM_MATERIALITY,
                        action_id=action.action_id,
                        span_id=span_id,
                        old_text=action.target_text,
                    ),
                    SemanticAcceptancePredicate(
                        predicate_id=f"predicate-{action.action_id}-relation",
                        predicate_type=SemanticPredicateType.EXISTING_RELATION_LINKED,
                        action_id=action.action_id,
                        span_id=span_id,
                        old_text=action.target_text,
                        required_atoms=list(action.required_atoms),
                    ),
                ]
            )
        else:
            predicates.append(
                SemanticAcceptancePredicate(
                    predicate_id=f"predicate-{action.action_id}-materiality",
                    predicate_type=SemanticPredicateType.MINIMUM_MATERIALITY,
                    action_id=action.action_id,
                    span_id=span_id,
                    old_text=next(
                        (
                            value.anchor
                            for value in span_by_anchor.values()
                            if value.span_id == span_id
                        ),
                        "",
                    ),
                )
            )
        materializable_claim_ids: list[str] = []
        for claim_id in action.selected_claim_ids:
            claim = claim_by_id.get(claim_id)
            if (
                claim is None
                or claim.admission is not EvidenceClaimAdmission.WRITABLE
                or not action.document_patch_required
                or action.action_type not in _CLAIM_MATERIALIZING_ACTIONS
            ):
                continue
            materializable_claim_ids.append(claim_id)
            if claim.source_id and claim.citation_required:
                obligations.append(
                    SemanticCitationObligation(
                        obligation_id=f"citation-{action.action_id}-{claim_id}",
                        action_id=action.action_id,
                        claim_id=claim_id,
                        source_id=claim.source_id,
                        span_id=span_id,
                    )
                )
        if materializable_claim_ids:
            # selected_claim_ids are the evidence candidates authorized by
            # Judgment. Rewrite chooses the smallest sufficient subset and the
            # validator proves that at least one chosen Claim is present in the
            # actual diff. Requiring every candidate caused evidence stuffing.
            predicates.append(
                SemanticAcceptancePredicate(
                    predicate_id=f"predicate-{action.action_id}-claim-any",
                    predicate_type=SemanticPredicateType.CLAIM_MATERIALIZED,
                    action_id=action.action_id,
                    span_id=span_id,
                )
            )
        predicates_by_action[action.action_id] = predicates
        effects.extend(predicates)

    # Universal closure checks are plan effects, not model-authored self checks.
    effects.extend(
        [
            SemanticAcceptancePredicate(
                predicate_id=f"predicate-{paragraph.paragraph_id}-no-unplanned",
                predicate_type=SemanticPredicateType.NO_UNPLANNED_DIFF,
            ),
            SemanticAcceptancePredicate(
                predicate_id=f"predicate-{paragraph.paragraph_id}-structure",
                predicate_type=SemanticPredicateType.STRUCTURE_PRESERVED,
            ),
            SemanticAcceptancePredicate(
                predicate_id=f"predicate-{paragraph.paragraph_id}-normative",
                predicate_type=SemanticPredicateType.NORMATIVE_STRENGTH_PRESERVED,
            ),
        ]
    )
    mutating_ordered = [action for action in ordered if action.document_patch_required]
    exact_only = bool(mutating_ordered) and all(
        action.action_type in _EXACT_SEMANTIC_ACTIONS for action in mutating_ordered
    )
    materiality = (
        SemanticMateriality.PRESERVATION_ONLY
        if not mutating_ordered
        else SemanticMateriality.EXACT_FIX
        if exact_only
        else SemanticMateriality.CLAIM_GROUNDED_CHANGE
        if obligations
        else SemanticMateriality.STRUCTURAL_CHANGE
    )
    locked = [
        line.strip()
        for line in paragraph.original_content.splitlines()
        if line.strip().startswith("#")
    ]
    html_tags = re.findall(
        r"</?(?:table|thead|tbody|tr|td|th)\b[^>]*>", paragraph.original_content, re.I
    )
    if html_tags:
        locked.append("HTML_TAG_SEQUENCE:" + "|".join(tag.casefold() for tag in html_tags))
    diagnosis_ids = list(
        dict.fromkeys(
            action.origin_task_id or f"diagnosis-{paragraph.paragraph_id}-{index}"
            for index, action in enumerate(ordered)
            if action.origin_type is not RewriteActionOrigin.PROTECTION
        )
    )
    preserved = list(
        dict.fromkeys(
            [
                *[match.group(0) for match in _BOUND_RE.finditer(paragraph.original_content)],
                *(
                    value
                    for action in actions
                    for value in action.must_preserve
                    if value and value in paragraph.original_content
                ),
            ]
        )
    )
    authorized_claims = [
        claim
        for claim in evidence_claims
        if claim.claim_id
        in {claim_id for action in ordered for claim_id in action.selected_claim_ids}
        and claim.admission
        in {EvidenceClaimAdmission.WRITABLE, EvidenceClaimAdmission.SUPPORT_ONLY}
    ]
    claim_operations: dict[str, list[RewriteActionType]] = {}
    for claim in authorized_claims:
        selected_action_types = [
            action.action_type
            for action in ordered
            if claim.claim_id in action.selected_claim_ids
        ]
        claim_operations[claim.claim_id] = (
            list(dict.fromkeys([*claim.allowed_operations, *selected_action_types]))
            if claim.admission is EvidenceClaimAdmission.WRITABLE
            else [
                operation
                for operation in claim.allowed_operations
                if operation
                in {
                    RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
                    RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
                    RewriteActionType.STATE_EVIDENCE_BOUNDARY,
                    RewriteActionType.NARROW_CLAIM,
                }
            ]
        )
    plan = SemanticRevisionPlan(
        contract_id=f"semantic-{paragraph.paragraph_id}",
        paragraph_id=paragraph.paragraph_id,
        diagnosis_ids=diagnosis_ids,
        origin_task_ids=list(
            dict.fromkeys(action.origin_task_id for action in ordered if action.origin_task_id)
        ),
        problem_atoms=[action.action_type.value for action in ordered],
        exact_target_spans=list(span_by_anchor.values()),
        required_effects=effects,
        forbidden_effects=list(
            dict.fromkeys(
                value for action in actions for value in action.forbidden_changes if value
            )
        ),
        preserved_fact_atoms=preserved,
        materiality_requirement=materiality,
        external_task_outcomes=task_outcomes,
        authorized_claims=authorized_claims,
        claim_allowed_operations=claim_operations,
        citation_obligations=obligations,
        ordered_actions=ordered,
        action_acceptance_predicates=predicates_by_action,
        locked_structure=locked,
    )
    return SemanticRevisionContract(plan=plan)


def _fallback_decision(
    paragraph: ParagraphRecord,
    internal_claims: list[Hypothesis],
    external_tasks: list[Hypothesis],
    bundles: list[AISearchEvidenceBundle],
    snapshots: list[dict[str, object]],
) -> ParagraphJudgmentDecision:
    source_ids, source_urls = _bundle_sources(bundles)
    has_answer = any((bundle.answer or "").strip() for bundle in bundles)
    has_sources = bool(source_ids)
    if has_sources or snapshots:
        rewrite_type = ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
    elif internal_claims:
        rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
    else:
        rewrite_type = None
    if rewrite_type is None:
        diagnosis_title, diagnosis_content = _pass_explanation(paragraph)
        revision_reason_plan = ""
        revision_basis = ""
    else:
        (
            diagnosis_title,
            diagnosis_content,
            revision_reason_plan,
            revision_basis,
        ) = _rewrite_explanation(paragraph, internal_claims, bundles, snapshots)
    return ParagraphJudgmentDecision(
        paragraph_id=paragraph.paragraph_id,
        rewrite_required=rewrite_type is not None,
        rewrite_type=rewrite_type,
        diagnosis_title=diagnosis_title,
        diagnosis_content=diagnosis_content,
        revision_reason_plan=revision_reason_plan,
        revision_basis=revision_basis,
        reason="DETERMINISTIC_PARAGRAPH_JUDGMENT",
        basis="aggregated retrieval and internal claims",
        rewrite_instruction=(
            "Integrate the adopted evidence into a complete revised paragraph."
            if rewrite_type is not None
            else "Preserve the original paragraph."
        ),
        confidence=0.78,
        source_ids=source_ids,
        source_urls=source_urls,
        structured_result_ids=[
            str(row["structured_result_id"])
            for row in snapshots
            if row.get("structured_result_id")
        ],
        evidence_type=(
            AISearchEvidenceType.MULTI_SOURCE_SYNTHESIS
            if has_sources
            else AISearchEvidenceType.AI_SYNTHESIS_ANSWER_ONLY
            if has_answer
            else None
        ),
        source_confidence=(
            AISearchSourceConfidence.MULTI_SOURCE
            if has_sources
            else AISearchSourceConfidence.ANSWER_ONLY
            if has_answer
            else AISearchSourceConfidence.UNKNOWN
        ),
    )


def _max_workers() -> int:
    raw = os.getenv("HYPOARGUS_JUDGMENT_CONCURRENCY", "8")
    try:
        return max(1, min(32, int(raw)))
    except ValueError:
        return 8


def _failed_item_retry_count() -> int:
    """Retries only paragraphs that failed with a transient provider error.

    The first pass remains concurrent.  Failed items are retried sequentially
    so a provider-side batching incident is not immediately reproduced by the
    same burst.  This is not a KEEP/REWRITE fallback: a decision is returned
    only after the Judgment model succeeds.
    """

    raw = os.getenv("HYPOARGUS_JUDGMENT_FAILED_ITEM_RETRY_COUNT", "2")
    try:
        return max(0, min(4, int(raw)))
    except ValueError:
        return 2


def _retry_base_delay_seconds() -> float:
    raw = os.getenv("HYPOARGUS_JUDGMENT_RETRY_BASE_DELAY_MS", "800")
    try:
        return max(0.0, min(10_000.0, float(raw))) / 1000.0
    except ValueError:
        return 0.8


def _exception_chain_text(exc: BaseException) -> str:
    parts: list[str] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return " | ".join(parts).casefold()


def _is_retryable_judgment_error(exc: BaseException) -> bool:
    """Classify only transient transport/model-serving failures as retryable."""

    status_code = getattr(exc, "status_code", None)
    if status_code in {408, 409, 429, 500, 502, 503, 504}:
        return True
    text = _exception_chain_text(exc)
    return any(
        marker in text
        for marker in (
            "receive batching backend response failed",
            "internalerror.algo",
            "model serving",
            "apitimeouterror",
            "apiconnectionerror",
            "connection reset",
            "connection aborted",
            "temporarily unavailable",
            "service unavailable",
            "gateway timeout",
            "timed out",
            "timeout",
            "<500>",
            "<502>",
            "<503>",
            "<504>",
        )
    )


def _legacy_judge_paragraphs_non_authoritative(
    *,
    paragraph_list: list[ParagraphRecord],
    internal_claims: dict[str, list[Hypothesis]],
    external_search_tasks: dict[str, list[Hypothesis]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    structured_snapshots: list[dict[str, object]],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: ParagraphJudgmentLlmClient | None,
) -> dict[str, ParagraphJudgmentDecision]:
    """Return exactly one decision per input paragraph, with no prose output."""

    internal_by_paragraph = _by_paragraph(internal_claims)
    external_by_paragraph = _by_paragraph(external_search_tasks)
    bundles_by_paragraph: dict[str, list[AISearchEvidenceBundle]] = defaultdict(list)
    for bundle in ai_search_bundles.values():
        if bundle.paragraph_id:
            bundles_by_paragraph[bundle.paragraph_id].append(bundle)
    snapshots_by_paragraph: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in structured_snapshots:
        paragraph_id = str(row.get("paragraph_id") or "")
        if paragraph_id:
            snapshots_by_paragraph[paragraph_id].append(row)

    def judge_one(paragraph: ParagraphRecord) -> ParagraphJudgmentDecision:
        paragraph_id = paragraph.paragraph_id
        claims = internal_by_paragraph.get(paragraph_id, [])
        tasks = external_by_paragraph.get(paragraph_id, [])
        bundles = [
            filter_web_bundle_sources(
                bundle,
                paragraph=paragraph,
                session_context=session_context,
            )[0]
            for bundle in bundles_by_paragraph.get(paragraph_id, [])
        ]
        snapshots = snapshots_by_paragraph.get(paragraph_id, [])
        if llm is None or not (claims or tasks or bundles or snapshots):
            decision = _fallback_decision(paragraph, claims, tasks, bundles, snapshots)
        else:
            decision = llm.judge_paragraph(
                paragraph,
                list(claims),
                list(tasks),
                list(bundles),
                list(snapshots),
                session_context,
                query_time_range,
            )
        source_ids, source_urls = _bundle_sources(bundles)
        valid_source_ids = set(source_ids)
        valid_source_urls = set(source_urls)
        normalized_source_ids = [
            source_id for source_id in decision.source_ids if source_id in valid_source_ids
        ][:5]
        normalized_source_urls = [
            source_url for source_url in decision.source_urls if source_url in valid_source_urls
        ][:5]
        snapshot_result_ids = [
            str(row["structured_result_id"])
            for row in snapshots
            if row.get("structured_result_id")
        ]
        valid_structured_ids = set(snapshot_result_ids)
        structured_result_ids = list(
            dict.fromkeys(
                result_id
                for result_id in decision.structured_result_ids
                if result_id in valid_structured_ids
            )
        )
        selected_sources = [
            source
            for bundle in bundles
            for source in bundle.sources
            if source.source_id in set(normalized_source_ids)
        ]
        selected_snapshots = [
            snapshot
            for snapshot in snapshots
            if str(snapshot.get("structured_result_id") or "")
            in set(structured_result_ids)
        ]
        scope_contract = _build_evidence_scope_contract(
            paragraph=paragraph,
            sources=selected_sources,
            snapshots=selected_snapshots,
            session_context=session_context,
            claim_type=(
                tasks[0].claim_type_hint
                if tasks
                else claims[0].claim_type_hint
                if claims
                else ClaimType.DESCRIPTIVE_CONTENT
            ),
        )
        rewrite_type = decision.rewrite_type
        rewrite_required = bool(decision.rewrite_required and rewrite_type is not None)
        decision_reason = decision.reason
        decision_basis = decision.basis
        has_selected_external_evidence = bool(
            (normalized_source_ids or structured_result_ids)
            and (
                tasks
                or rewrite_type
                in {
                    ParagraphJudgmentRewriteType.FACT_CORRECTION,
                    ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
                }
            )
        )
        has_safe_external_claim = bool(
            has_selected_external_evidence
            and scope_contract.get("has_safe_allowed_claim")
        )
        external_no_safe_allowed_claim = bool(
            has_selected_external_evidence and not has_safe_external_claim
        )
        if has_safe_external_claim:
            # AI Search evidence is a rewrite input, rather than a second gate
            # that can leave a source-backed external task unchanged.  A model
            # may retain FACT_CORRECTION only for a clear contradiction; every
            # other source-backed external decision remains evidence-based.
            rewrite_required = True
            rewrite_type = (
                ParagraphJudgmentRewriteType.FACT_CORRECTION
                if rewrite_type is ParagraphJudgmentRewriteType.FACT_CORRECTION
                else ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
            )
            reason = " | ".join(
                part
                for part in (decision_reason, "EXTERNAL_EVIDENCE_DEFAULT_REWRITE")
                if part
            )
            rewrite_instruction = _with_external_attribution_guard(
                decision.rewrite_instruction or _external_evidence_instruction()
            )
        elif external_no_safe_allowed_claim:
            # A selected Source ID is not write authorization.  Reference-only
            # evidence can accompany diagnosis, but only an independent,
            # executable document-internal action may keep this paragraph in
            # Rewrite.
            rewrite_required = bool(claims)
            rewrite_type = (
                ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                if rewrite_required
                else None
            )
            reason = " | ".join(
                part
                for part in (
                    decision_reason,
                    "EXTERNAL_NO_SAFE_ALLOWED_CLAIM",
                    "INTERNAL_CLAIM_REWRITE" if claims else "",
                )
                if part
            )
            rewrite_instruction = decision.rewrite_instruction if claims else ""
        elif tasks and not normalized_source_ids and not structured_result_ids:
            # For an EXTERNAL_SEARCH task, answer-only/filtered-out evidence
            # cannot authorize factual prose changes. It must not erase an
            # independent paragraph-internal item targeting the same paragraph.
            if not rewrite_required and claims:
                rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                rewrite_required = True
            reason = " | ".join(
                part
                for part in (
                    decision_reason,
                    "NO_EXTERNAL_EVIDENCE",
                    "INTERNAL_CLAIM_REWRITE"
                    if claims
                    and rewrite_type
                    is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                    else "SAFE_REWRITE_WITH_EVIDENCE_WARNING"
                    if rewrite_required
                    else "",
                )
                if part
            )
            rewrite_instruction = decision.rewrite_instruction
        elif (
            rewrite_type
            in {
                ParagraphJudgmentRewriteType.FACT_CORRECTION,
                ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
            }
            and not normalized_source_ids
            and not structured_result_ids
        ):
            # AI Search answer-only is a successful retrieval signal, but it
            # is not source-backed evidence for a factual rewrite.
            if rewrite_required:
                reason = " | ".join(
                    part
                    for part in (decision_reason, "NO_EXTERNAL_EVIDENCE_SAFE_REWRITE")
                    if part
                )
                rewrite_instruction = decision.rewrite_instruction
            elif claims:
                rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                rewrite_required = True
                reason = " | ".join(
                    part for part in (decision_reason, "NO_EXTERNAL_EVIDENCE") if part
                )
                rewrite_instruction = decision.rewrite_instruction
            else:
                rewrite_type = None
                rewrite_required = False
                reason = " | ".join(
                    part for part in (decision_reason, "NO_EXTERNAL_EVIDENCE") if part
                )
                rewrite_instruction = decision.rewrite_instruction
        else:
            reason = decision_reason
            rewrite_instruction = decision.rewrite_instruction
        internal_instruction_conflict_ids: list[str] = []
        non_executable_internal_claim_ids: list[str] = []
        if rewrite_required:
            if bool(scope_contract.get("fact_closed")):
                rewrite_instruction, internal_instruction_conflict_ids = (
                    _normalize_fact_closed_instruction(
                        rewrite_instruction,
                        claims,
                        paragraph,
                    )
                )
                conflict_claim_ids = set(internal_instruction_conflict_ids).intersection(
                    claim.hypothesis_id for claim in claims
                )
                if conflict_claim_ids and len(conflict_claim_ids) == len(claims):
                    non_executable_internal_claim_ids = sorted(conflict_claim_ids)
                    reason = " | ".join(
                        part for part in (
                            reason,
                            "FACT_CLOSED_INTERNAL_ITEM_NON_EXECUTABLE",
                        )
                        if part
                    )
            elif claims:
                rewrite_instruction = _with_all_internal_items(
                    rewrite_instruction,
                    claims,
                )
        if rewrite_required:
            rewrite_instruction = " ".join(
                part
                for part in (
                    rewrite_instruction.strip(),
                    _scope_contract_instruction(scope_contract),
                )
                if part
            )
        if not rewrite_required:
            # PASS explanation is downstream metadata for an already frozen
            # KEEP result; it is never an input to the decision.
            diagnosis_title, diagnosis_content, _ = _repair_pass_explanation(
                paragraph,
                decision.diagnosis_title,
                decision.diagnosis_content,
            )
            revision_reason_plan = ""
            revision_basis = ""
        else:
            fallback_title, fallback_content, fallback_plan, fallback_basis = (
                _rewrite_explanation(
                    paragraph,
                    claims,
                    bundles,
                    snapshots,
                    selected_source_ids=set(normalized_source_ids),
                    selected_structured_ids=set(structured_result_ids),
                    scope_contract=scope_contract,
                )
            )
            diagnosis_title = decision.diagnosis_title or fallback_title
            diagnosis_content = decision.diagnosis_content or fallback_content
            revision_reason_plan = decision.revision_reason_plan or fallback_plan
            selected_titles = list(
                dict.fromkeys(
                    str(source.title or "").strip()
                    for bundle in bundles
                    for source in bundle.sources
                    if source.source_id in set(normalized_source_ids)
                    and str(source.title or "").strip()
                )
            )
            model_basis = decision.revision_basis.strip()
            if normalized_source_ids or structured_result_ids:
                # The scope contract remains the machine-readable safety source,
                # while a valid model-authored explanation is preserved for the
                # user-facing Basis.  Do not replace good prose merely because
                # selected evidence exists.
                revision_basis = (
                    model_basis
                    if _valid_revision_basis_text(
                        model_basis,
                        has_external=True,
                        source_titles=selected_titles,
                    )
                    else fallback_basis
                )
                decision_basis = fallback_basis
            else:
                revision_basis = (
                    model_basis
                    if _valid_revision_basis_text(
                        model_basis,
                        has_external=False,
                        source_titles=[],
                    )
                    else fallback_basis
                )
        decision_metadata = dict(decision.metadata)
        decision_metadata["evidence_scope_contract"] = scope_contract
        decision_metadata["structured_evidence"] = list(
            scope_contract.get("structured_evidence", [])
        )
        decision_metadata["internal_instruction_conflict_ids"] = list(
            dict.fromkeys(internal_instruction_conflict_ids)
        )
        decision_metadata["non_executable_internal_claim_ids"] = (
            non_executable_internal_claim_ids
        )
        decision_metadata["external_no_safe_allowed_claim"] = (
            external_no_safe_allowed_claim
        )
        task_scope_contracts: dict[str, dict[str, object]] = {}
        evidence_claims_by_task: dict[str, list[EvidenceClaim]] = {}
        task_outcomes: dict[str, EvidenceOutcome] = {}
        for task in tasks:
            task_id = task.hypothesis_id
            matching_bundles = [
                bundle
                for bundle in bundles
                if task_id in {bundle.item_id, bundle.task_id, bundle.query_id}
            ]
            packet_claims = [
                claim
                for bundle in matching_bundles
                if bundle.verified_packet is not None
                for claim in bundle.verified_packet.claims
                if claim.origin_task_id == task_id
            ]
            task_contract = _build_evidence_scope_contract(
                paragraph=paragraph,
                sources=(
                    []
                    if packet_claims
                    else [source for bundle in matching_bundles for source in bundle.sources]
                ),
                snapshots=[],
                session_context=session_context,
                claim_type=task.claim_type_hint,
                origin_task_id=task_id,
                target_text=task.source_claim,
                evidence_requirement=(
                    task.evidence_requirement or task.verification_query
                ),
                verified_claims=packet_claims,
            )
            task_claims = _typed_evidence_claims(task_contract)
            task_scope_contracts[task_id] = task_contract
            evidence_claims_by_task[task_id] = task_claims
            task_outcomes[task_id] = _task_evidence_outcome(
                paragraph,
                task,
                task_claims,
            )
        if task_scope_contracts:
            task_selected_claims = [
                row
                for contract in task_scope_contracts.values()
                for row in contract.get("selected_claims", [])
                if isinstance(row, dict)
            ]
            task_admitted_claims = [
                row
                for contract in task_scope_contracts.values()
                for row in contract.get("admitted_claims", [])
                if isinstance(row, dict)
            ]
            scope_contract.update(
                {
                    "selected_claims": task_selected_claims,
                    "admitted_claims": task_admitted_claims,
                    "allowed_evidence_claims": list(
                        dict.fromkeys(
                            str(row.get("claim") or "")
                            for row in task_admitted_claims
                            if row.get("claim")
                        )
                    ),
                    "has_safe_allowed_claim": bool(task_admitted_claims),
                    "fact_closed": not task_admitted_claims,
                }
            )
        evidence_claims = [
            claim
            for task in tasks
            for claim in evidence_claims_by_task.get(task.hypothesis_id, [])
        ] or _typed_evidence_claims(scope_contract)
        evidence_outcome = (
            task_outcomes[tasks[0].hypothesis_id]
            if tasks
            else EvidenceOutcome.NO_ADMISSIBLE_DIRECT_CLAIM
        )
        external_claim_selection_audit: dict[str, dict[str, object]] = {}
        actions = _judgment_actions(
            paragraph,
            claims,
            tasks,
            evidence_claims_by_task,
            task_outcomes,
            selection_audits=external_claim_selection_audit,
        )
        writable_claim_ids = {
            claim.claim_id
            for claim in evidence_claims
            if claim.admission is EvidenceClaimAdmission.WRITABLE
        }
        used_claims, normalized_source_ids, normalized_source_urls = (
            _selected_action_sources(
                actions,
                evidence_claims,
                valid_source_ids,
                bundles,
            )
        )
        executable_actions = [
            action for action in actions if action.action_type in _EXECUTABLE_ACTIONS
        ]
        mutating_actions = [
            action for action in executable_actions if action.document_patch_required
        ]
        all_external_actions = [
            action
            for action in executable_actions
            if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
        ]
        external_actions = [
            action
            for action in mutating_actions
            if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
        ]
        internal_actions = [
            action for action in mutating_actions if action not in external_actions
        ]
        claim_by_id = {claim.claim_id: claim for claim in evidence_claims}
        external_factual_actions = [
            action
            for action in all_external_actions
            if action.action_type in _CLAIM_MATERIALIZING_ACTIONS
            and action.selected_claim_ids
        ]
        query_restatement_used = sum(
            1
            for action in external_factual_actions
            for claim_id in action.selected_claim_ids
            if claim_by_id.get(claim_id) is not None
            and claim_by_id[claim_id].rejection_reason == "QUERY_RESTATEMENT"
        )
        scope_mismatch_used_as_writable = sum(
            claim.admission is EvidenceClaimAdmission.WRITABLE
            and (
                claim.rejection_reason == "SCOPE_MISMATCH"
                or bool(claim.scope_mismatch_dimensions)
            )
            for claim in evidence_claims
        )
        scope_mismatch_citation = sum(
            claim.citation_required
            and (
                claim.rejection_reason == "SCOPE_MISMATCH"
                or bool(claim.scope_mismatch_dimensions)
            )
            for claim in evidence_claims
        )
        ungrounded_external = sum(
            1
            for action in external_factual_actions
            for claim_id in action.selected_claim_ids
            if claim_by_id.get(claim_id) is None
            or claim_by_id[claim_id].admission is not EvidenceClaimAdmission.WRITABLE
            or not claim_by_id[claim_id].source_id
            or not claim_by_id[claim_id].source_url
        )
        external_factual_missing_url = sum(
            not action.selected_source_urls for action in external_factual_actions
        )
        expected_action_types = {
            EvidenceOutcome.SUPPORTS_HYPOTHESIS: {
                RewriteActionType.FACT_CORRECTION,
                RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
            },
            EvidenceOutcome.REFUTES_HYPOTHESIS: {
                RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
            },
            EvidenceOutcome.SUPPORTS_ORIGINAL: {
                RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
            },
            EvidenceOutcome.ORIGINAL_ALREADY_STRICTER: {
                RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
            },
            EvidenceOutcome.PARTIALLY_SUPPORTS: {RewriteActionType.NARROW_CLAIM},
            EvidenceOutcome.SCOPE_MISMATCH: {
                RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
                RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
                RewriteActionType.NARROW_CLAIM,
            },
            EvidenceOutcome.INCONCLUSIVE: {RewriteActionType.STATE_EVIDENCE_BOUNDARY},
            EvidenceOutcome.NO_ADMISSIBLE_DIRECT_CLAIM: {
                RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
            },
        }
        evidence_action_conflicts = sum(
            action.action_type not in expected_action_types.get(
                action.evidence_outcome, {action.action_type}
            )
            for action in all_external_actions
        )
        diagnosis_valid_task_ids = {
            task.hypothesis_id
            for task in tasks
            if task.contract is not None
            and task.contract.problem_atoms
            and task.contract.admission_status.value == "ADMITTED"
            and task_outcomes.get(task.hypothesis_id)
            is not EvidenceOutcome.REFUTES_HYPOTHESIS
        }
        problem_pass_conflicts = len(
            diagnosis_valid_task_ids
            - {
                action.origin_task_id
                for action in external_actions
                if action.document_patch_required
            }
        )
        # Action admission, rather than a model's generic rewrite flag or a
        # Source ID, is authoritative at the Rewrite boundary.
        rewrite_required = bool(mutating_actions)
        if external_actions:
            evidence_backed_external = [
                action
                for action in external_actions
                if set(action.selected_claim_ids).intersection(writable_claim_ids)
            ]
            rewrite_type = (
                ParagraphJudgmentRewriteType.FACT_CORRECTION
                if any(
                    action.action_type is RewriteActionType.FACT_CORRECTION
                    for action in external_actions
                )
                else ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
                if evidence_backed_external
                else ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
            )
        elif internal_actions:
            rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
            normalized_source_ids = []
            normalized_source_urls = []
            structured_result_ids = []
        else:
            rewrite_type = None
            normalized_source_ids = []
            normalized_source_urls = []
            structured_result_ids = []
            rewrite_instruction = ""
            revision_reason_plan = ""
            revision_basis = ""
            reason = " | ".join(
                part
                for part in (
                    reason,
                    evidence_outcome.value,
                    "NO_EXECUTABLE_REWRITE_ACTION",
                )
                if part
            )
        if mutating_actions:
            rewrite_instruction = "；".join(
                f"{action.action_type.value}: 对“{action.target_text}”执行“{action.expected_change}”"
                for action in mutating_actions
            )
            (
                diagnosis_title,
                diagnosis_content,
                revision_reason_plan,
                reason,
            ) = _align_rewrite_explanations(
                diagnosis_title,
                diagnosis_content,
                revision_reason_plan,
                reason,
                mutating_actions,
            )
            if all_external_actions:
                if used_claims and normalized_source_ids:
                    used_claim_text = "；".join(
                        claim.claim_text[:120] for claim in used_claims
                    )
                    revision_basis = (
                        "仅依据授权 Action 实际选中的准入 Claim："
                        f"{used_claim_text}；source_id={','.join(normalized_source_ids)}。"
                    )
                else:
                    revision_basis = (
                        "外部结果未授权可写入正文的 Claim；本次动作仅处理原文中已确认的具体问题，"
                        "不采用范围不匹配的外部事实。"
                    )
                decision_basis = revision_basis
        decision_metadata["evidence_outcome"] = evidence_outcome.value
        decision_metadata["external_task_outcomes"] = {
            task_id: outcome.value for task_id, outcome in task_outcomes.items()
        }
        decision_metadata["external_task_scope_contracts"] = task_scope_contracts
        decision_metadata["external_claim_selection_audit"] = (
            external_claim_selection_audit
        )
        decision_metadata["external_task_outcome_count"] = len(task_outcomes)
        decision_metadata["external_task_action_count"] = len(all_external_actions)
        decision_metadata["external_task_applied_or_planned_count"] = len(
            {action.origin_task_id for action in all_external_actions}
        )
        decision_metadata["external_task_drop_count"] = len(
            set(task_outcomes)
            - {action.origin_task_id for action in all_external_actions}
        )
        decision_metadata.update(
            {
                "query_restatement_used_as_evidence_count": query_restatement_used,
                "scope_mismatch_used_as_writable_count": scope_mismatch_used_as_writable,
                "scope_mismatch_citation_obligation_count": scope_mismatch_citation,
                "ungrounded_external_claim_used_count": ungrounded_external,
                "judgment_problem_pass_conflict_count": problem_pass_conflicts,
                "evidence_action_conflict_count": evidence_action_conflicts,
                "external_factual_action_missing_url_count": external_factual_missing_url,
                "external_factual_action_count": len(external_factual_actions),
                "grounded_external_task_ids": sorted(
                    {
                        action.origin_task_id
                        for action in external_factual_actions
                        if action.selected_source_ids and action.selected_source_urls
                    }
                ),
            }
        )
        decision_metadata["rewrite_action_ids"] = [
            action.action_id for action in actions
        ]
        contract_decision = decision.model_copy(
            update={
                "diagnosis_title": diagnosis_title,
                "diagnosis_content": diagnosis_content,
                "reason": reason,
            }
        )
        semantic_contract = _semantic_contract_for_decision(
            paragraph,
            decision=contract_decision,
            actions=actions,
            evidence_claims=evidence_claims,
            task_outcomes=task_outcomes,
            action_target_occurrences=_action_target_occurrences(
                actions,
                [*claims, *tasks],
            ),
        )
        rewrite_required = bool(rewrite_required and semantic_contract is not None)
        return decision.model_copy(
            update={
                "paragraph_id": paragraph_id,
                "rewrite_required": rewrite_required,
                "rewrite_type": rewrite_type if rewrite_required else None,
                "diagnosis_title": diagnosis_title,
                "diagnosis_content": diagnosis_content,
                "revision_reason_plan": revision_reason_plan,
                "revision_basis": revision_basis,
                "reason": reason,
                "basis": decision_basis,
                "rewrite_instruction": rewrite_instruction,
                "protected_constraints": list(
                    dict.fromkeys(
                        [
                            *decision.protected_constraints,
                            *(
                                value
                                for action in actions
                                for value in [*action.must_preserve, *action.forbidden_changes]
                            ),
                        ]
                    )
                ),
                "internal_claim_ids": [row.hypothesis_id for row in claims],
                "external_task_ids": [row.hypothesis_id for row in tasks],
                "source_ids": normalized_source_ids,
                "source_urls": normalized_source_urls,
                "structured_result_ids": structured_result_ids,
                "evidence_outcome": evidence_outcome,
                "external_task_outcomes": task_outcomes,
                "evidence_claims": evidence_claims,
                "actions": actions,
                "semantic_contract": semantic_contract,
                "metadata": decision_metadata,
            }
        )

    ordered: list[ParagraphJudgmentDecision | None] = [None] * len(paragraph_list)
    retryable_failures: list[tuple[int, ParagraphRecord, BaseException]] = []

    if len(paragraph_list) <= 1 or _max_workers() == 1:
        for index, paragraph in enumerate(paragraph_list):
            try:
                ordered[index] = judge_one(paragraph)
            except Exception as exc:  # noqa: BLE001
                if not _is_retryable_judgment_error(exc):
                    raise
                retryable_failures.append((index, paragraph, exc))
    else:
        workers = min(_max_workers(), len(paragraph_list))
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="paragraph-judgment",
        ) as executor:
            futures = [
                executor.submit(copy_context().run, judge_one, paragraph)
                for paragraph in paragraph_list
            ]
            # Resolve every submitted item independently.  A single transient
            # provider 500 must not discard successful decisions from the same
            # batch or abort before the failed paragraph can be retried.
            for index, (paragraph, future) in enumerate(
                zip(paragraph_list, futures, strict=True)
            ):
                try:
                    ordered[index] = future.result()
                except Exception as exc:  # noqa: BLE001
                    if not _is_retryable_judgment_error(exc):
                        raise
                    retryable_failures.append((index, paragraph, exc))

    pending = retryable_failures
    retry_count = _failed_item_retry_count()
    base_delay = _retry_base_delay_seconds()
    for retry_round in range(1, retry_count + 1):
        if not pending:
            break
        next_pending: list[tuple[int, ParagraphRecord, BaseException]] = []
        for position, (index, paragraph, previous_exc) in enumerate(pending):
            delay = base_delay * retry_round + min(0.5, position * 0.05)
            if delay > 0:
                time.sleep(delay)
            _logger.warning(
                "paragraph Judgment transient provider failure; retrying "
                "paragraph_id=%s retry=%d/%d previous=%s",
                paragraph.paragraph_id,
                retry_round,
                retry_count,
                _exception_chain_text(previous_exc)[:600],
            )
            try:
                ordered[index] = judge_one(paragraph)
            except Exception as exc:  # noqa: BLE001
                if not _is_retryable_judgment_error(exc):
                    raise
                next_pending.append((index, paragraph, exc))
        pending = next_pending

    if pending:
        failed_ids = [paragraph.paragraph_id for _, paragraph, _ in pending]
        last_exc = pending[-1][2]
        raise RuntimeError(
            "paragraph Judgment provider remained unavailable after targeted "
            f"retries; paragraph_ids={failed_ids}"
        ) from last_exc

    completed = [decision for decision in ordered if decision is not None]
    if len(completed) != len(paragraph_list):
        missing_ids = [
            paragraph.paragraph_id
            for paragraph, decision in zip(paragraph_list, ordered, strict=True)
            if decision is None
        ]
        raise RuntimeError(
            f"paragraph Judgment did not return all decisions: {missing_ids}"
        )
    decisions = {decision.paragraph_id: decision for decision in completed}
    expected_task_ids = [
        task.hypothesis_id
        for rows in external_search_tasks.values()
        for task in rows
    ]
    outcome_task_ids = {
        task_id
        for decision in decisions.values()
        for task_id in decision.external_task_outcomes
    }
    external_action_task_ids = [
        action.origin_task_id
        for decision in decisions.values()
        for action in decision.actions
        if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
    ]
    expected_set = set(expected_task_ids)
    action_set = set(external_action_task_ids)
    missing_outcomes = sorted(expected_set - outcome_task_ids)
    missing_actions = sorted(expected_set - action_set)
    duplicate_actions = sorted(
        task_id
        for task_id in action_set
        if external_action_task_ids.count(task_id) != 1
    )
    unexpected_actions = sorted(action_set - expected_set)
    if missing_outcomes or missing_actions or duplicate_actions or unexpected_actions:
        raise RuntimeError(
            "external task zero-drop contract violated: "
            f"missing_outcomes={missing_outcomes}, missing_actions={missing_actions}, "
            f"duplicate_actions={duplicate_actions}, unexpected_actions={unexpected_actions}"
        )
    return decisions


_NON_MUTATING_LLM_ACTIONS = {
    RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
    RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
    RewriteActionType.PRESERVE_VALUE,
    RewriteActionType.PRESERVE_COURSE_ATTRIBUTE,
    RewriteActionType.PROTECT_FIELD,
}


def _compile_llm_judgment(
    *,
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    internal_items: list[Hypothesis],
    external_items: list[Hypothesis],
    bundles: list[AISearchEvidenceBundle],
) -> ParagraphJudgmentDecision:
    """Map short references into the existing Rewrite contract without re-judging."""

    if not decision.metadata.get("canonical_judgment_v2"):
        raise ValueError("production paragraph Judgment must use the canonical v2 output")
    item_ref_map = {
        str(ref): str(item_id)
        for ref, item_id in dict(decision.metadata.get("item_ref_map") or {}).items()
    }
    claim_ref_map = {
        str(ref): str(claim_id)
        for ref, claim_id in dict(decision.metadata.get("claim_ref_map") or {}).items()
    }
    structured_ref_map = {
        str(ref): str(result_id)
        for ref, result_id in dict(
            decision.metadata.get("structured_ref_map") or {}
        ).items()
    }
    claims_by_id = {
        claim.claim_id: claim
        for bundle in bundles
        if bundle.verified_packet is not None
        for claim in bundle.verified_packet.claims
    }
    diagnostic_item_ids = {
        item.hypothesis_id
        for item in internal_items
        if _is_table_non_executable_diagnostic(item)
    }
    actions: list[RewriteActionContract] = []
    external_task_outcomes: dict[str, EvidenceOutcome] = {}
    used_claim_ids: list[str] = []
    used_structured_ids: list[str] = []
    for index, item in enumerate(decision.item_decisions):
        origin_item_id = (
            item_ref_map.get(item.item_ref or "", "")
            if item.item_ref is not None
            else f"paragraph-direct-{paragraph.paragraph_id}-{index}"
        )
        if item.item_ref is not None and not origin_item_id:
            raise ValueError(f"unknown Judgment item_ref: {item.item_ref}")
        if item.origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE:
            external_task_outcomes[origin_item_id] = item.outcome
        if origin_item_id in diagnostic_item_ids and item.action is not None:
            raise ValueError(
                "NON_EXECUTABLE table diagnostic cannot carry a Judgment Action"
            )
        if item.action is None:
            continue
        if (
            decision.decision is ParagraphJudgmentDecisionKind.KEEP
            and item.action.type not in _NON_MUTATING_LLM_ACTIONS
        ):
            raise ValueError("KEEP Judgment cannot carry a mutating Action")
        selected_claim_ids = [
            claim_ref_map[ref]
            for ref in item.action.used_claim_refs
            if ref in claim_ref_map
        ]
        if len(selected_claim_ids) != len(item.action.used_claim_refs):
            raise ValueError("Judgment Action contains an unmapped Claim ref")
        selected_claims = [
            claims_by_id[claim_id]
            for claim_id in selected_claim_ids
            if claim_id in claims_by_id
        ]
        if len(selected_claims) != len(selected_claim_ids):
            raise ValueError("Judgment Claim ref no longer exists in prepared evidence")
        selected_structured_ids = [
            structured_ref_map[ref]
            for ref in item.action.used_structured_refs
            if ref in structured_ref_map
        ]
        if len(selected_structured_ids) != len(item.action.used_structured_refs):
            raise ValueError("Judgment Action contains an unmapped Structured ref")
        used_claim_ids.extend(selected_claim_ids)
        used_structured_ids.extend(selected_structured_ids)
        rewrite_plan = decision.rewrite_plan
        actions.append(
            RewriteActionContract(
                action_id=f"action-{paragraph.paragraph_id}-llm-{index}",
                action_type=item.action.type,
                origin_task_id=origin_item_id,
                origin_type=(
                    RewriteActionOrigin.EXTERNAL_SEARCH
                    if item.origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
                    else RewriteActionOrigin.DOCUMENT_INTERNAL
                ),
                evidence_outcome=item.outcome,
                priority=RewriteActionPriority.PRIMARY,
                target_text=item.action.target_text,
                expected_change=item.action.instruction,
                must_preserve=list(rewrite_plan.must_preserve if rewrite_plan else []),
                forbidden_changes=list(
                    rewrite_plan.forbidden_changes if rewrite_plan else []
                ),
                selected_claim_ids=selected_claim_ids,
                selected_structured_result_ids=selected_structured_ids,
                selected_source_ids=list(
                    dict.fromkeys(
                        claim.source_id for claim in selected_claims if claim.source_id
                    )
                ),
                selected_source_urls=list(
                    dict.fromkeys(
                        claim.source_url for claim in selected_claims if claim.source_url
                    )
                ),
                document_patch_required=(
                    decision.decision is ParagraphJudgmentDecisionKind.REWRITE
                    and item.action.type not in _NON_MUTATING_LLM_ACTIONS
                ),
            )
        )

    selected_claims = [
        claims_by_id[claim_id]
        for claim_id in dict.fromkeys(used_claim_ids)
    ]
    selected_source_ids = list(
        dict.fromkeys(claim.source_id for claim in selected_claims if claim.source_id)
    )
    selected_source_urls = list(
        dict.fromkeys(claim.source_url for claim in selected_claims if claim.source_url)
    )
    rewrite_instruction = "；".join(
        item.action.instruction
        for item in decision.item_decisions
        if item.action is not None
    )
    semantic_contract: SemanticRevisionContract | None = None
    if decision.decision is ParagraphJudgmentDecisionKind.REWRITE:
        if not any(action.document_patch_required for action in actions):
            raise ValueError("REWRITE Judgment requires a mutating Action")
        semantic_contract = _semantic_contract_for_decision(
            paragraph,
            decision=decision,
            actions=actions,
            evidence_claims=selected_claims,
            task_outcomes=external_task_outcomes,
            action_target_occurrences=_action_target_occurrences(
                actions,
                [*internal_items, *external_items],
            ),
        )
        if semantic_contract is None:
            raise ValueError("REWRITE Judgment did not compile to an executable contract")

    metadata = dict(decision.metadata)
    metadata.update(
        {
            "external_task_outcomes": {
                task_id: outcome.value
                for task_id, outcome in external_task_outcomes.items()
            },
            "external_task_outcome_count": len(external_task_outcomes),
            "external_task_action_count": sum(
                item.origin is ParagraphJudgmentItemOrigin.EXTERNAL_EVIDENCE
                and item.action is not None
                for item in decision.item_decisions
            ),
            "external_task_drop_count": len(
                {item.hypothesis_id for item in external_items}
                - set(external_task_outcomes)
            ),
            "table_non_executable_diagnostic_count": len(
                diagnostic_item_ids
            ),
            "non_executable_internal_claim_ids": sorted(
                diagnostic_item_ids
            ),
            "rewrite_action_ids": [action.action_id for action in actions],
        }
    )
    first_outcome = next(
        iter(external_task_outcomes.values()), EvidenceOutcome.INSUFFICIENT
    )
    return decision.model_copy(
        update={
            "rewrite_required": decision.decision
            is ParagraphJudgmentDecisionKind.REWRITE,
            "rewrite_type": decision.rewrite_type,
            "diagnosis_title": decision.diagnosis.title if decision.diagnosis else "",
            "diagnosis_content": (
                decision.diagnosis.content if decision.diagnosis else ""
            ),
            "revision_reason_plan": (
                decision.rewrite_plan.reason if decision.rewrite_plan else ""
            ),
            "revision_basis": (
                decision.rewrite_plan.basis if decision.rewrite_plan else ""
            ),
            "reason": decision.rewrite_plan.reason
            if decision.rewrite_plan
            else decision.diagnosis_content,
            "basis": decision.rewrite_plan.basis
            if decision.rewrite_plan
            else decision.diagnosis_content,
            "rewrite_instruction": rewrite_instruction,
            "protected_constraints": list(
                dict.fromkeys(
                    [
                        *(
                            decision.rewrite_plan.must_preserve
                            if decision.rewrite_plan
                            else []
                        ),
                        *(
                            decision.rewrite_plan.forbidden_changes
                            if decision.rewrite_plan
                            else []
                        ),
                    ]
                )
            ),
            "internal_claim_ids": [item.hypothesis_id for item in internal_items],
            "external_task_ids": [item.hypothesis_id for item in external_items],
            "source_ids": selected_source_ids,
            "source_urls": selected_source_urls,
            "structured_result_ids": list(dict.fromkeys(used_structured_ids)),
            "evidence_outcome": first_outcome,
            "external_task_outcomes": external_task_outcomes,
            "evidence_claims": selected_claims,
            "actions": actions,
            "semantic_contract": semantic_contract,
            "metadata": metadata,
        }
    )


def _judge_paragraphs_llm_authority(
    *,
    paragraph_list: list[ParagraphRecord],
    internal_claims: dict[str, list[Hypothesis]],
    external_search_tasks: dict[str, list[Hypothesis]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    structured_snapshots: list[dict[str, object]],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: ParagraphJudgmentLlmClient | None,
) -> dict[str, ParagraphJudgmentDecision]:
    """Invoke the same LLM Judgment capability exactly once for every paragraph."""

    if llm is None:
        raise RuntimeError("paragraph Judgment LLM is required for every valid paragraph")
    internal_by_paragraph = _by_paragraph(internal_claims)
    external_by_paragraph = _by_paragraph(external_search_tasks)
    bundles_by_paragraph: dict[str, list[AISearchEvidenceBundle]] = defaultdict(list)
    for bundle in ai_search_bundles.values():
        if bundle.paragraph_id:
            bundles_by_paragraph[bundle.paragraph_id].append(bundle)
    snapshots_by_paragraph: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in structured_snapshots:
        paragraph_id = str(row.get("paragraph_id") or "")
        if paragraph_id:
            snapshots_by_paragraph[paragraph_id].append(row)

    def deterministic_internal_decision(
        paragraph: ParagraphRecord,
        items: list[Hypothesis],
    ) -> ParagraphJudgmentDecision | None:
        """Close only machine-verifiable document-internal defects.

        This is the narrow Deterministic Map（确定性映射）borrowed from the
        reference architecture.  It bypasses Judgment LLM only when every item
        was explicitly admitted as a deterministic internal contract and the
        paragraph itself proves the typo, duplication, arithmetic conflict,
        term inconsistency, or structure defect.  Open-world facts, Search
        evidence and prose-quality judgments always remain model decisions.
        """

        if not items:
            return None
        diagnostic_items = [
            item for item in items if _is_table_non_executable_diagnostic(item)
        ]
        actionable_items = [
            item for item in items if not _is_table_non_executable_diagnostic(item)
        ]
        allowed_atoms = {
            HypothesisProblemAtom.EXACT_TYPO,
            HypothesisProblemAtom.EXACT_DUPLICATION,
            HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT,
            HypothesisProblemAtom.INTERNAL_CONFIGURATION_CONFLICT,
            HypothesisProblemAtom.INCONSISTENT_TERM,
            HypothesisProblemAtom.STRUCTURE_DEFECT,
        }
        if any(
            item.contract is None
            or "DETERMINISTIC_INTERNAL_CONTRACT"
            not in item.contract.admission_reasons
            or not item.contract.problem_atoms
            or not set(item.contract.problem_atoms).issubset(allowed_atoms)
            for item in actionable_items
        ):
            return None
        if any(
            item.contract is None
            or item.contract.problem_atoms
            or "NON_EXECUTABLE_DIAGNOSTIC"
            not in item.contract.admission_reasons
            for item in diagnostic_items
        ):
            return None
        actions = _internal_actions(paragraph, actionable_items)
        if actionable_items and not actions:
            return None

        def item_for_action(
            action: RewriteActionContract,
            covered_ids: set[str],
        ) -> Hypothesis | None:
            preferred: tuple[HypothesisProblemAtom, ...]
            if action.action_type is RewriteActionType.REMOVE_DUPLICATION:
                preferred = (HypothesisProblemAtom.EXACT_DUPLICATION,)
            elif action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT:
                preferred = (
                    HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT,
                    HypothesisProblemAtom.INTERNAL_CONFIGURATION_CONFLICT,
                )
            elif action.action_type is RewriteActionType.FIX_TYPO:
                preferred = (HypothesisProblemAtom.EXACT_TYPO,)
            elif action.action_type is RewriteActionType.NORMALIZE_TERM:
                preferred = (HypothesisProblemAtom.INCONSISTENT_TERM,)
            else:
                preferred = (HypothesisProblemAtom.STRUCTURE_DEFECT,)
            return next(
                (
                    item
                    for item in actionable_items
                    if item.hypothesis_id not in covered_ids
                    if item.contract is not None
                    and any(atom in item.contract.problem_atoms for atom in preferred)
                ),
                None,
            )

        owned_actions: list[RewriteActionContract] = []
        covered_ids: set[str] = set()
        for action in actions:
            owner = item_for_action(action, covered_ids)
            if owner is None:
                continue
            covered_ids.add(owner.hypothesis_id)
            owned_actions.append(
                action.model_copy(update={"origin_task_id": owner.hypothesis_id})
            )
        if covered_ids != {item.hypothesis_id for item in actionable_items}:
            return None

        changes = "；".join(action.expected_change for action in owned_actions)
        diagnostic_notes = list(
            dict.fromkeys(item.text.strip() for item in diagnostic_items if item.text.strip())
        )
        diagnostic_text = "；".join(diagnostic_notes)
        has_rewrite = bool(owned_actions)
        if has_rewrite:
            diagnosis_content = f"依据当前段落可直接确认：{changes}。"
            if diagnostic_text:
                diagnosis_content = (
                    f"{diagnosis_content} 另有非执行型人工核对项："
                    f"{diagnostic_text}"
                )
            diagnosis_title = "原文内部存在可直接核验的问题"
        else:
            diagnosis_title = "表格存在待人工核对项（未自动改写）"
            diagnosis_content = diagnostic_text
        diagnosis = ParagraphJudgmentDiagnosis(
            title=diagnosis_title,
            content=diagnosis_content,
        )
        item_ref_by_id = {
            item.hypothesis_id: f"I{index}"
            for index, item in enumerate(items, start=1)
        }
        action_by_owner = {
            action.origin_task_id: action for action in owned_actions
        }
        item_decisions = []
        for item in items:
            action = action_by_owner.get(item.hypothesis_id)
            item_decisions.append(
                ParagraphJudgmentItemDecision(
                    item_ref=item_ref_by_id[item.hypothesis_id],
                    origin=ParagraphJudgmentItemOrigin.INTERNAL_ISSUE,
                    outcome=(
                        EvidenceOutcome.CONFIRMED
                        if action is not None
                        else EvidenceOutcome.INCONCLUSIVE
                    ),
                    action=(
                        ParagraphJudgmentAction(
                            type=action.action_type,
                            target_text=action.target_text,
                            instruction=action.expected_change,
                        )
                        if action is not None
                        else None
                    ),
                )
            )
        internal_basis = (
            "依据原文内部可复核的文字、重复项或计算关系完成修订。"
        )
        decision = ParagraphJudgmentDecision(
            paragraph_id=paragraph.paragraph_id,
            decision=(
                ParagraphJudgmentDecisionKind.REWRITE
                if has_rewrite
                else ParagraphJudgmentDecisionKind.KEEP
            ),
            diagnosis=diagnosis,
            item_decisions=item_decisions,
            rewrite_plan=(
                ParagraphJudgmentRewritePlan(
                    reason=changes,
                    basis=internal_basis,
                    must_preserve=[],
                    forbidden_changes=[
                        "新增原文没有的事实",
                        "改变课程属性或规范强度",
                    ],
                )
                if has_rewrite
                else None
            ),
            rewrite_required=has_rewrite,
            rewrite_type=(
                ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                if has_rewrite
                else None
            ),
            diagnosis_title=diagnosis.title,
            diagnosis_content=diagnosis.content,
            revision_reason_plan=changes if has_rewrite else "",
            revision_basis=internal_basis if has_rewrite else "",
            reason=diagnosis.content,
            basis=(internal_basis if has_rewrite else "源表信息不足以确定唯一修订值。"),
            rewrite_instruction=changes if has_rewrite else "",
            internal_claim_ids=[item.hypothesis_id for item in items],
            actions=owned_actions,
            metadata={
                "canonical_judgment_v2": True,
                "judgment_provider": "DETERMINISTIC_INTERNAL_MAP",
                "deterministic_internal_contract": True,
                "judgment_contract_rejected": False,
                "table_non_executable_diagnostic_count": len(
                    diagnostic_items
                ),
                "non_executable_internal_claim_ids": [
                    item.hypothesis_id for item in diagnostic_items
                ],
                "item_ref_map": {
                    ref: item_id for item_id, ref in item_ref_by_id.items()
                },
            },
        )
        if not has_rewrite:
            return decision
        contract = _semantic_contract_for_decision(
            paragraph,
            decision=decision,
            actions=owned_actions,
            evidence_claims=[],
            task_outcomes={},
            action_target_occurrences=_action_target_occurrences(
                owned_actions,
                items,
            ),
        )
        if contract is None:
            return None
        return decision.model_copy(update={"semantic_contract": contract})

    def judge_one(paragraph: ParagraphRecord) -> ParagraphJudgmentDecision:
        paragraph_id = paragraph.paragraph_id
        internal_items = list(internal_by_paragraph.get(paragraph_id, []))
        external_items = list(external_by_paragraph.get(paragraph_id, []))
        bundles = list(bundles_by_paragraph.get(paragraph_id, []))
        if not external_items:
            deterministic = deterministic_internal_decision(
                paragraph,
                internal_items,
            )
            if deterministic is not None:
                return deterministic
        raw_decision = llm.judge_paragraph(
            paragraph,
            internal_items,
            external_items,
            bundles,
            list(snapshots_by_paragraph.get(paragraph_id, [])),
            session_context,
            query_time_range,
        )
        if raw_decision.metadata.get("judgment_contract_rejected"):
            # The same real LLM call still supplied the diagnosis/decision,
            # but its tool payload is deliberately non-executable. Do not run
            # semantic compilation or manufacture a Python fallback Action.
            return raw_decision
        return _compile_llm_judgment(
            paragraph=paragraph,
            decision=raw_decision,
            internal_items=internal_items,
            external_items=external_items,
            bundles=bundles,
        )

    if len(paragraph_list) <= 1 or _max_workers() == 1:
        completed = [judge_one(paragraph) for paragraph in paragraph_list]
    else:
        workers = min(_max_workers(), len(paragraph_list))
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="paragraph-judgment",
        ) as executor:
            futures = [
                executor.submit(copy_context().run, judge_one, paragraph)
                for paragraph in paragraph_list
            ]
            completed = [future.result() for future in futures]
    if len(completed) != len(paragraph_list):
        raise RuntimeError("paragraph Judgment did not return all decisions")
    return {decision.paragraph_id: decision for decision in completed}


# The legacy function remains importable only for checkpoint archaeology. The
# production symbol below makes its Python semantic routing non-authoritative.
judge_paragraphs = _judge_paragraphs_llm_authority


__all__ = [
    "ParagraphJudgmentLlmClient",
    "FakeParagraphJudgmentLlmClient",
    "judge_paragraphs",
]
