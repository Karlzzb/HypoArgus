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
from typing import Any, Protocol

from agents.retrieval.source_quality import filter_web_bundle_sources
from domain import (
    AISearchEvidenceBundle,
    AISearchEvidenceType,
    AISearchSourceConfidence,
    Hypothesis,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    SessionContext,
    TimeRange,
)

_logger = logging.getLogger(__name__)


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
        has_web_evidence = any(bundle.sources for bundle in ai_search_bundles)
        rewrite_type = (
            ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
            if has_web_evidence
            else ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
            if internal_claims
            else None
        )
        if rewrite_type is None:
            title, content = _pass_explanation(paragraph)
            plan = basis = ""
        else:
            title, content, plan, basis = _rewrite_explanation(
                paragraph,
                internal_claims,
                ai_search_bundles,
                structured_snapshots,
            )
        return ParagraphJudgmentDecision(
            paragraph_id=paragraph.paragraph_id,
            rewrite_type=rewrite_type,
            diagnosis_title=title,
            diagnosis_content=content,
            revision_reason_plan=plan,
            revision_basis=basis,
            reason="FAKE_PARAGRAPH_JUDGMENT",
            basis="fake",
            rewrite_instruction=(
                "将每个已接受的工作事项整合为一段完整的修订段落。"
                if rewrite_type is not None
                else "保留原段落。"
            ),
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
        "保留段落中已核实的本地要求。仅使用所选 AI Search 证据补充或限定其直接支持的"
        "事实依据、范围或条件；不得削弱更严格的本地要求，也不得添加无证据支持的事实。"
    )


def _external_attribution_guard() -> str:
    """Keep source-specific facts from becoming facts about the current programme."""

    return (
        "归属守卫：识别每个所选来源实际的机构、专业、人群、地区与政策适用范围。"
        "仅当来源事实明确涉及本专业或本机构、当前所在地区、或适用的国家层面范围时，"
        "才能将其表述为当前本地事实；否则应将其定位为外部参考、比较案例、基准或下限，"
        "绝不能由此推断出当前机构、当前专业或当前城市的事实。"
        "外部机构的流程只是参考做法，本地实施须遵循本机构现行规则。"
        "外部的成果、比率、比例、阈值、学分、学时、时长或编制数值始终保持为外部示例，"
        "绝不成为本地的新成就、目标、下限或强制要求。"
        "保留原文中更严格的本地数值与规范性要求。"
        "单个外部案例只体现参考价值，不代表普遍有效性；"
        "国家层面来源只能按国家范围描述，除非其直接确立了对本地的适用性。"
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
            for row in rows[:3]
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
    """Preserve usable Judgment semantics and repair only their PASS conclusion."""

    clean_title = re.sub(r"\s+", " ", title or "").strip()
    clean_content = re.sub(r"\s+", " ", content or "").strip()
    contradictory = bool(
        re.search(
            r"(?:需要|需|应当|应|建议)(?:根据[^。；]{0,24})?"
            r"(?:进一步|继续|适当)?(?:调整|修改|优化|补充|完善|明确|改进|纠正|修订|处理|关注)|"
            r"(?<!不)存在[^。；]{0,30}(?:问题|不足|缺失|冲突)",
            clean_content,
        )
    )
    content_malformed = (
        not clean_content
        or len(clean_content) < 42
        or re.search(
            r"准确标示了本节的讨论主题及其章节位置|"
            r"正文从.+?与.+?展开具体说明",
            clean_content,
        )
        or re.search(
            r"SECTION_BLOCK|HEADING|事项\s*\d+|(?:task|candidate|scenario|query)_|"
            r"\[\s*\{|\{\s*\"",
            clean_content,
            re.I,
        )
        or any(
            clean_content.count(left) != clean_content.count(right)
            for left, right in (("（", "）"), ("(", ")"), ("“", "”"), ("《", "》"))
        )
    )
    if contradictory and not content_malformed:
        repaired = _remove_pass_contradictory_sentences(clean_content)
        if len(repaired) >= 42:
            clean_content = repaired
        else:
            content_malformed = True
    if content_malformed:
        fallback_title, fallback_content = _pass_explanation(paragraph)
        return fallback_title, fallback_content, True
    title_malformed = (
        not clean_title
        or len(clean_title) > 40
        or re.search(
            r"(?:要素与流程衔接完整|主题与层级定位清晰|内容结构完整)$",
            clean_title,
        )
        or re.search(
            r"SECTION_BLOCK|HEADING|事项\s*\d+|(?:task|candidate|scenario|query)_|"
            r"\[\s*\{|\{\s*\"",
            clean_title,
            re.I,
        )
        or not _pass_title_matches_paragraph(paragraph, clean_title)
    )
    if title_malformed:
        clean_title = _specific_pass_title(paragraph, _paragraph_kind(paragraph))
    if not _valid_pass_semantics(clean_title, clean_content):
        conclusion = {
            "HEADING": "上述主题与层级无需调整，应保留原标题。",
            "TABLE": "上述表格关系无需调整，应保留原表。",
            "LIST": "上述分类关系无需调整，应保留原清单。",
        }.get(_paragraph_kind(paragraph), "上述内容未形成可执行缺口，应保留原文。")
        clean_content = f"{clean_content.rstrip('。！？；')}。{conclusion}"
    return clean_title, clean_content, title_malformed or contradictory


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


def _claim_sentences(value: object, *, limit: int = 4) -> list[str]:
    """Return bounded, independently scoped claims instead of one source blob."""

    text = re.sub(r"\s+", " ", str(value or "")).strip(" ，。；：、")
    if not text:
        return []
    claims = [
        row.strip(" ，。；：、")
        for row in re.split(r"[。！？；\n]+", text)
        if len(row.strip(" ，。；：、")) >= 6
    ]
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


def _build_evidence_scope_contract(
    *,
    paragraph: ParagraphRecord,
    sources: list[object],
    snapshots: list[dict[str, object]],
    session_context: SessionContext,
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

    for source in sources:
        source_id = str(getattr(source, "source_id", "") or "")
        source_title = str(getattr(source, "title", "") or "").strip()
        source_context = " ".join(
            str(getattr(source, field, "") or "")
            for field in ("title", "site_name", "url")
        )
        claim_texts = _claim_sentences(
            getattr(source, "summary", "") or getattr(source, "snippet", "")
        )
        for claim in claim_texts:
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
            # A source-specific local example may remain selected for audit,
            # but it is not a writable claim when its explicit scope differs.
            writable = bool(claim) and not dimensions
            claim_row: dict[str, object] = {
                "claim": claim,
                "source_id": source_id,
                "source_title": source_title or None,
                "region": regions,
                "education_level": education,
                "institution_type": institutions,
                "policy_authority": authority,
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
            claim_row = {
                "claim": summary,
                "source_id": str(snapshot.get("structured_result_id") or ""),
                "source_title": "selected_structured_result",
                "region": [],
                "education_level": [],
                "institution_type": [],
                "policy_authority": "sample_data",
                "professional_field": (
                    program_context.major_name if program_context is not None else None
                ),
                "business_scenario": [],
                "time_scope": sorted(months),
                "sample_scope": "selected_rows_only",
                "returned_dimensions": dimensions,
                "applicable": True,
                "writable": True,
                "scope_mismatch_dimensions": [],
            }
            selected_claims.append(claim_row)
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
        rewrite_type=rewrite_type,
        diagnosis_title=diagnosis_title,
        diagnosis_content=diagnosis_content,
        revision_reason_plan=revision_reason_plan,
        revision_basis=revision_basis,
        reason="DETERMINISTIC_PARAGRAPH_JUDGMENT",
        basis="汇总检索结果与内部主张",
        rewrite_instruction=(
            "将已采纳的证据整合为一段完整的修订段落。"
            if rewrite_type is not None
            else "保留原段落。"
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


def _credibility_adjudication_decision(
    paragraph: ParagraphRecord,
    edit_points: list[dict[str, Any]],
    credibility: dict[str, Any],
    bundles: list[AISearchEvidenceBundle],
) -> ParagraphJudgmentDecision:
    """依据 credibility_judge 逐 EditPoint 的 KEEP/REWRITE 信号做段落级裁决（issue #21）。

    非生成式：不调用 LLM，只把 credibility_judge 已给出的逐点信号聚合为一个
    段落裁决——任一 EditPoint 被判 REWRITE 则本段改写，全部 KEEP 则保留原文。
    """

    paragraph_id = paragraph.paragraph_id

    def edit_point_for(row: dict[str, Any]) -> dict[str, Any]:
        index = row.get("edit_point_index")
        if isinstance(index, int) and 0 <= index < len(edit_points):
            return edit_points[index]
        return {}

    ep_judgments = [
        row
        for row in credibility.get("edit_point_judgments", [])
        if isinstance(row, dict)
    ]
    rewrite_rows = [
        row for row in ep_judgments if row.get("rewrite_signal") == "REWRITE"
    ]
    source_ids, source_urls = _bundle_sources(bundles)
    if not rewrite_rows:
        diagnosis_title, diagnosis_content = _pass_explanation(paragraph)
        keep_reasons = list(
            dict.fromkeys(
                reason
                for row in ep_judgments
                if (reason := str(row.get("rewrite_reason") or "").strip())
            )
        )
        return ParagraphJudgmentDecision(
            paragraph_id=paragraph_id,
            rewrite_type=None,
            diagnosis_title=diagnosis_title,
            diagnosis_content=diagnosis_content,
            reason="CREDIBILITY_JUDGMENT_ADJUDICATED",
            basis="；".join(keep_reasons[:3]) or "可信度判断未给出改写信号",
            rewrite_instruction="保留原段落。",
            confidence=0.9,
            source_ids=source_ids,
            source_urls=source_urls,
        )

    # edit_class → rewrite_type：RETRIEVAL_AUGMENTED 且证据不足/无关 → 事实修正；
    # RETRIEVAL_AUGMENTED 且证据可用 → 证据增强；其余 → 编辑性改写。
    # 多个 REWRITE 信号并存时按 FACT_CORRECTION > EVIDENCE_ENHANCEMENT >
    # EDITORIAL_REWRITE 取最强裁决。
    rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
    for row in rewrite_rows:
        if str(edit_point_for(row).get("edit_class") or "") != "RETRIEVAL_AUGMENTED":
            continue
        if row.get("citation_quality") in {"insufficient", "irrelevant"}:
            rewrite_type = ParagraphJudgmentRewriteType.FACT_CORRECTION
            break
        rewrite_type = ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT

    def row_instruction(row: dict[str, Any]) -> str:
        refined = str(row.get("refined_rewrite_instruction") or "").strip()
        if refined:
            return refined
        reason = str(row.get("rewrite_reason") or "").strip()
        if reason:
            return reason
        return str(edit_point_for(row).get("scope_description") or "").strip()

    items = list(
        dict.fromkeys(
            value for row in rewrite_rows if (value := row_instruction(row))
        )
    )
    rewrite_instruction = (
        f"据可信度判断的改写信号处理本段全部改写点：{'；'.join(items)}。"
        if items
        else "据可信度判断的改写信号改写本段。"
    )
    reasons = list(
        dict.fromkeys(
            reason
            for row in rewrite_rows
            if (reason := str(row.get("rewrite_reason") or "").strip())
        )
    )
    reason_summary = "；".join(reasons[:3])
    topic = _short(_heading_topic(paragraph), 12)
    return ParagraphJudgmentDecision(
        paragraph_id=paragraph_id,
        rewrite_type=rewrite_type,
        diagnosis_title=f"{topic}表述需改写",
        diagnosis_content=(
            f"可信度判断对本段 {len(rewrite_rows)} 处改写点给出 REWRITE 信号"
            + (f"：{reason_summary}。" if reason_summary else "。")
            + "其余未见缺陷的部分保持原文。"
        ),
        revision_reason_plan=rewrite_instruction,
        revision_basis=reason_summary or "依据 credibility_judge 的逐点可信度判断",
        reason="CREDIBILITY_JUDGMENT_ADJUDICATED",
        basis=reason_summary or "依据 credibility_judge 的逐点 REWRITE 信号裁决",
        rewrite_instruction=rewrite_instruction,
        confidence=0.9,
        source_ids=source_ids,
        source_urls=source_urls,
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


def judge_paragraphs(
    *,
    paragraph_list: list[ParagraphRecord],
    internal_claims: dict[str, list[Hypothesis]],
    external_search_tasks: dict[str, list[Hypothesis]],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    structured_snapshots: list[dict[str, object]],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: ParagraphJudgmentLlmClient | None,
    paragraph_edit_points: dict[str, list[dict[str, Any]]] | None = None,
    credibility_judgments: dict[str, dict[str, Any]] | None = None,
) -> dict[str, ParagraphJudgmentDecision]:
    """Return exactly one decision per input paragraph, with no prose output.

    issue #21 拓扑下（``credibility_judgments`` 非空且覆盖该段），judgment 只做
    非生成式段落级裁决：把 credibility_judge 的逐 EditPoint KEEP/REWRITE 信号
    聚合为一个段落裁决；#21 channel 缺失（None/空）时保持 legacy
    hypothesis 五合一裁决路径不变。
    """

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
        credibility = (credibility_judgments or {}).get(paragraph_id)
        if credibility_judgments and isinstance(credibility, dict):
            # issue #21 拓扑：credibility_judge 已完成逐 EditPoint KEEP/REWRITE
            # 判断，judgment 据此做确定性段落级 adjudication；legacy
            # hypothesis channel 恒空，不走五合一裁决与后续证据归一化。
            return _credibility_adjudication_decision(
                paragraph,
                list((paragraph_edit_points or {}).get(paragraph_id, [])),
                credibility,
                bundles,
            )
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
        )
        rewrite_type = decision.rewrite_type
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
            # Evidence limitations constrain what Rewrite may say; they do not
            # cancel a final Search-backed REWRITE obligation.  Keep the
            # external route and let the single Rewrite call produce a
            # document-constrained candidate/fallback.
            rewrite_type = (
                rewrite_type
                if rewrite_type
                in {
                    ParagraphJudgmentRewriteType.FACT_CORRECTION,
                    ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
                }
                else ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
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
            rewrite_instruction = _with_external_attribution_guard(
                decision.rewrite_instruction or _external_evidence_instruction()
            )
        elif tasks and not normalized_source_ids and not structured_result_ids:
            # For an EXTERNAL_SEARCH task, answer-only/filtered-out evidence
            # cannot authorize factual prose changes. It must not erase an
            # independent paragraph-internal item targeting the same paragraph.
            if rewrite_type is None and claims:
                rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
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
                    if rewrite_type is not None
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
            if rewrite_type is not None:
                reason = " | ".join(
                    part
                    for part in (decision_reason, "NO_EXTERNAL_EVIDENCE_SAFE_REWRITE")
                    if part
                )
                rewrite_instruction = decision.rewrite_instruction
            elif claims:
                rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                reason = " | ".join(
                    part for part in (decision_reason, "NO_EXTERNAL_EVIDENCE") if part
                )
                rewrite_instruction = decision.rewrite_instruction
            else:
                rewrite_type = None
                reason = " | ".join(
                    part for part in (decision_reason, "NO_EXTERNAL_EVIDENCE") if part
                )
                rewrite_instruction = decision.rewrite_instruction
        else:
            reason = decision_reason
            rewrite_instruction = decision.rewrite_instruction
        internal_instruction_conflict_ids: list[str] = []
        non_executable_internal_claim_ids: list[str] = []
        if rewrite_type is not None:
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
                            "FACT_CLOSED_INTERNAL_ITEM_USE_SAFE_REWRITE",
                        )
                        if part
                    )
            elif claims:
                rewrite_instruction = _with_all_internal_items(
                    rewrite_instruction,
                    claims,
                )
        if rewrite_type is not None:
            rewrite_instruction = " ".join(
                part
                for part in (
                    rewrite_instruction.strip(),
                    _scope_contract_instruction(scope_contract),
                )
                if part
            )
        if rewrite_type is None:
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
        return decision.model_copy(
            update={
                "paragraph_id": paragraph_id,
                "rewrite_type": rewrite_type,
                "diagnosis_title": diagnosis_title,
                "diagnosis_content": diagnosis_content,
                "revision_reason_plan": revision_reason_plan,
                "revision_basis": revision_basis,
                "reason": reason,
                "basis": decision_basis,
                "rewrite_instruction": rewrite_instruction,
                "internal_claim_ids": [row.hypothesis_id for row in claims],
                "external_task_ids": [row.hypothesis_id for row in tasks],
                "source_ids": normalized_source_ids,
                "source_urls": normalized_source_urls,
                "structured_result_ids": structured_result_ids,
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
    return decisions


__all__ = [
    "ParagraphJudgmentLlmClient",
    "FakeParagraphJudgmentLlmClient",
    "judge_paragraphs",
]
