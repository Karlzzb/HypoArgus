"""Paragraph-level judgment for the simplified full-document route.

This module deliberately does not generate prose.  It aggregates the original
paragraph, document-internal claims, AI Search bundles, and Structured snapshot
references into exactly one decision per paragraph.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Protocol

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
            rewrite_required=rewrite_type is not None,
            rewrite_type=rewrite_type,
            diagnosis_title=title,
            diagnosis_content=content,
            revision_reason_plan=plan,
            revision_basis=basis,
            reason="FAKE_PARAGRAPH_JUDGMENT",
            basis="fake",
            rewrite_instruction=(
                "Integrate every accepted work item into one complete revised paragraph."
                if rewrite_type is not None
                else "Preserve the original paragraph."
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
    suffix = {
        "HEADING": "主题与层级定位清晰",
        "TABLE": "数据维度对应清晰",
        "LIST": "条目分类覆盖完整",
        "SECTION_BLOCK": "要素与流程衔接完整",
    }.get(kind, "论述关系完整")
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
    elements = _paragraph_elements(paragraph)
    first = elements[0] if elements else _heading_topic(paragraph)
    second = elements[1] if len(elements) > 1 else "原有信息边界"
    title = _specific_pass_title(paragraph, kind)
    named = "、".join(f"“{value}”" for value in elements[:4]) or f"“{first}”"
    if kind == "HEADING":
        content = (
            f"“{first}”作为{second}，能够直接概括本节讨论对象并明确其在全文中的位置。"
            "标题用语集中、层次自然，没有混入正文论证或重复下级内容，能够稳定承接所属章节。"
            "现有主题和层级均无须调整，因此应保留原标题。"
        )
    elif kind == "TABLE":
        content = (
            f"该表围绕{named}组织信息，表头、数据项和比较口径能够逐列对应。"
            "行列关系清楚，现有单位与范围没有相互冲突，读者可以直接完成横向比较和逐项核对。"
            "继续调整不会增加有效信息，因此建议保留原表。"
        )
    elif kind == "LIST":
        content = (
            f"该清单并列呈现{named}，各条目的对象和功能彼此区分。"
            "这些条目共同形成边界清楚的分类集合，没有明显交叉、重复或缺项。"
            "分类边界已经清楚，无须通过改写重新组织，建议保留原清单。"
        )
    elif kind == "SECTION_BLOCK":
        content = (
            f"本节围绕“{_heading_topic(paragraph)}”展开，重点涵盖{named}。"
            "各部分从主要要求推进到实施、程序或适用边界，形成前后衔接的完整说明。"
            "现有内容未发现关键环节缺失、要求冲突或范围扩张，因此建议保留原文。"
        )
    else:
        content = (
            f"原文围绕{named}展开，核心表述、补充说明和适用边界能够相互对应。"
            "各项内容在对象、条件和结果之间衔接完整，没有出现关键要素遗漏或要求冲突。"
            "现有文字已经足以支撑读者理解，因此建议保留原文。"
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
    if any(
        content.count(left) != content.count(right)
        for left, right in (("（", "）"), ("(", ")"), ("“", "”"), ("《", "》"))
    ):
        return False
    return any(
        marker in content
        for marker in ("保留原文", "保留原标题", "保留原表", "保留原清单", "无需修改", "无须调整", "维持现有表述")
    )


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


def _regions(text: str) -> list[str]:
    explicit = re.findall(r"[\u4e00-\u9fff]{2,6}市(?!场|级)", text)
    named = [name for name in _REGION_NAMES if name in text]
    return list(dict.fromkeys([*explicit, *named]))


def _normalized_region(value: str) -> str:
    return re.sub(r"(?:省|市|自治区|自治州|特别行政区)$", "", value or "").strip()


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
    source_text = " ".join(
        " ".join(
            str(getattr(source, field, "") or "")
            for field in ("title", "site_name", "summary", "snippet", "url")
        )
        for source in sources
    )
    source_regions = _regions(source_text)
    source_education = _scope_markers(source_text, _EDUCATION_SCOPE_MARKERS)
    source_institutions = _scope_markers(source_text, _INSTITUTION_SCOPE_MARKERS)
    source_business = _scope_markers(source_text, _BUSINESS_SCOPE_MARKERS)
    authority = _policy_authority(source_text) if sources else "sample_data" if snapshots else "document_internal"
    allowed_claims = list(
        dict.fromkeys(
            claim
            for claim in (
                _complete_claim(
                    getattr(source, "summary", "") or getattr(source, "snippet", "")
                )
                for source in sources
            )
            if claim
        )
    )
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
        if summary:
            allowed_claims.append(summary)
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
                "result_summary": snapshot.get("result_summary") or snapshot.get("summary"),
                "query_summary": snapshot.get("query_summary"),
                "row_count": snapshot.get("row_count"),
                "returned_dimensions": dimensions,
                "allowed_summary": summary,
            }
        )
    structured_dimensions = list(dict.fromkeys(structured_dimensions))
    allowed_claims = list(dict.fromkeys(claim for claim in allowed_claims if claim))

    current_region_normalized = _normalized_region(current_region)
    source_region_normalized = {_normalized_region(value) for value in source_regions}
    region_mismatch = bool(
        current_region_normalized
        and source_region_normalized
        and current_region_normalized not in source_region_normalized
    )
    education_mismatch = bool(
        current_education
        and source_education
        and not set(current_education).intersection(source_education)
    )
    institution_mismatch = bool(
        current_institutions
        and source_institutions
        and not set(current_institutions).intersection(source_institutions)
    )
    business_mismatch = bool(
        current_business
        and source_business
        and not set(current_business).intersection(source_business)
    )
    forbidden_transfers: list[str] = []
    forbidden_atoms: list[str] = []
    if region_mismatch:
        forbidden_transfers.append(
            f"来源涉及{'、'.join(source_regions)}，只能作为当地案例，不得写成{current_region}的现行规则或事实"
        )
    if education_mismatch:
        forbidden_atoms.extend(source_education)
        forbidden_transfers.append(
            f"来源适用于{'、'.join(source_education)}，不得转写为{'、'.join(current_education)}要求"
        )
    if institution_mismatch:
        forbidden_atoms.extend(source_institutions)
        forbidden_transfers.append(
            f"来源中的{'、'.join(source_institutions)}规则不得转写为{'、'.join(current_institutions)}制度"
        )
    if business_mismatch:
        forbidden_atoms.extend(source_business)
        forbidden_transfers.append(
            f"来源讨论{'、'.join(source_business)}，不得跨场景转写为{'、'.join(current_business)}事实或规则"
        )
    if authority in {"school_example", "industry_practice", "public_reference"}:
        forbidden_transfers.append("来源仅可作为有明确归属的参考案例，不得表述为普遍强制要求")
    if snapshots:
        forbidden_transfers.append(
            "结构化结果只能支持返回列和已收录样本，不得推断未返回的类别、地区总体或人群总体"
        )
    if not sources and not snapshots:
        forbidden_transfers.append(
            "DOCUMENT_INTERNAL 为事实封闭修订，只能重组原文，不得新增日期、数值、政策、地区、机构或管理规则"
        )
    allow_normative_transfer = bool(
        authority == "national_requirement"
        or (authority == "local_rule" and current_region_normalized and not region_mismatch)
    )
    return {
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
            "source_regions": source_regions,
            "current_education_levels": current_education,
            "source_education_levels": source_education,
            "current_institution_types": current_institutions,
            "source_institution_types": source_institutions,
            "policy_authority": authority,
            "professional_field": (
                program_context.major_name if program_context is not None else None
            ),
            "source_professional_fields": [],
            "current_business_scenarios": current_business,
            "source_business_scenarios": source_business,
            "time_scope": list(
                dict.fromkeys(
                    [
                        *re.findall(r"\d{4}(?:[-年]\d{1,2})?(?:[-月]\d{1,2}日?)?", source_text),
                        *structured_times,
                    ]
                )
            ),
            "sample_scope": "selected_rows_only" if snapshots else None,
            "structured_dimensions": structured_dimensions,
            "allow_time_trend": allow_time_trend,
            "allow_normative_transfer": allow_normative_transfer,
            "region_mismatch": region_mismatch,
            "education_level_mismatch": education_mismatch,
            "institution_type_mismatch": institution_mismatch,
            "business_scenario_mismatch": business_mismatch,
        },
        "forbidden_transfers": list(dict.fromkeys(forbidden_transfers)),
        "forbidden_atoms": list(dict.fromkeys(forbidden_atoms)),
        "structured_evidence": selected_structured,
        "fact_closed": not sources and not snapshots,
    }


def _scope_contract_basis(contract: dict[str, object]) -> str:
    claims = [str(value) for value in contract.get("allowed_evidence_claims", []) if value]
    constraints = dict(contract.get("scope_constraints") or {})
    limitations = [str(value) for value in contract.get("forbidden_transfers", []) if value]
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
        source_titles = [
            str(value) for value in contract.get("selected_source_titles", []) if value
        ]
        source_label = (
            "“" + "、".join(source_titles[:2]) + "”"
            if source_titles
            else ""
        )
        support = "；".join(claims[:2])
        boundary = "；".join(limitations) or "资料只适用于其明确地区、教育层次、机构类型和政策权限"
        return f"依据所选{authority}{source_label}，资料直接支持“{support}”。{boundary}。"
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
            _scope_contract_basis(scope_contract)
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
        source_names = "、".join(
            f"“{_short(source.title or source.site_name or source.url or '所选来源', 32)}”"
            for source in selected
        )
        support = "；".join(_short(source.summary or source.snippet, 56) for source in selected)
        contract_limits = (
            [str(value) for value in scope_contract.get("forbidden_transfers", []) if value]
            if scope_contract is not None
            else []
        )
        scope_boundary = "；".join(contract_limits) or _source_scope_boundary(selected)
        basis = (
            _scope_contract_basis(scope_contract)
            if scope_contract is not None
            else f"依据{authority}{source_names}。资料明确支持“{support}”，可用于补充当前段落的相关依据；{scope_boundary}，且不能据此改变未被证据否定的对象、数值或本地要求。"
        )
        return (
            f"{_short(_heading_topic(paragraph), 12)}依据边界需明确",
            f"所选{authority}支持“{support}”。原文已说明“{first}”和“{second}”，但尚未把证据结论与当前对象及适用范围准确衔接。建议只补充来源能够直接证明的内容并标明其层级；{scope_boundary}，也不得改变原有主体、数值或更严格要求。",
            f"将{authority}直接支持的结论与原文衔接，明确政策层级、地区、教育层次和机构适用范围；保留“{first}”、原有数值及规范强度。",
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
        rewrite_type = decision.rewrite_type
        rewrite_required = bool(decision.rewrite_required and rewrite_type is not None)
        decision_reason = decision.reason
        decision_basis = decision.basis
        has_selected_external_evidence = bool(
            tasks and (normalized_source_ids or structured_result_ids)
        )
        if has_selected_external_evidence:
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
        elif tasks and not normalized_source_ids and not structured_result_ids:
            # For an EXTERNAL_SEARCH task, answer-only/filtered-out evidence
            # cannot authorize factual prose changes. It must not erase an
            # independent paragraph-internal item targeting the same paragraph.
            rewrite_type = (
                ParagraphJudgmentRewriteType.EDITORIAL_REWRITE if claims else None
            )
            rewrite_required = bool(claims)
            reason = " | ".join(
                part
                for part in (
                    decision_reason,
                    "NO_EXTERNAL_EVIDENCE",
                    "INTERNAL_CLAIM_REWRITE" if claims else "",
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
            if claims:
                rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
                rewrite_required = True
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
        if rewrite_required and claims:
            rewrite_instruction = _with_all_internal_items(
                rewrite_instruction,
                claims,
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
        scope_contract: dict[str, object] | None = None
        if rewrite_required:
            scope_contract = _build_evidence_scope_contract(
                paragraph=paragraph,
                sources=selected_sources,
                snapshots=selected_snapshots,
                session_context=session_context,
            )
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
            if _valid_pass_semantics(
                decision.diagnosis_title,
                decision.diagnosis_content,
            ):
                diagnosis_title = decision.diagnosis_title.strip()
                diagnosis_content = decision.diagnosis_content.strip()
            else:
                diagnosis_title, diagnosis_content = _pass_explanation(paragraph)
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
            if normalized_source_ids or structured_result_ids:
                # Public basis, Rewrite instructions and Validator consume the
                # same selected-evidence scope contract.
                revision_basis = fallback_basis
                decision_basis = fallback_basis
            else:
                revision_basis = decision.revision_basis or fallback_basis
        decision_metadata = dict(decision.metadata)
        if scope_contract is not None:
            decision_metadata["evidence_scope_contract"] = scope_contract
            decision_metadata["structured_evidence"] = list(
                scope_contract.get("structured_evidence", [])
            )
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
                "internal_claim_ids": [row.hypothesis_id for row in claims],
                "external_task_ids": [row.hypothesis_id for row in tasks],
                "source_ids": normalized_source_ids,
                "source_urls": normalized_source_urls,
                "structured_result_ids": structured_result_ids,
                "metadata": decision_metadata,
            }
        )

    if len(paragraph_list) <= 1 or _max_workers() == 1:
        ordered = [judge_one(paragraph) for paragraph in paragraph_list]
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
            ordered = [future.result() for future in futures]
    decisions = {decision.paragraph_id: decision for decision in ordered}
    return decisions


__all__ = [
    "ParagraphJudgmentLlmClient",
    "FakeParagraphJudgmentLlmClient",
    "judge_paragraphs",
]
