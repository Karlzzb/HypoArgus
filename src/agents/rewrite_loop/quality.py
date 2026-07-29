"""Deterministic rewrite planning and quality safeguards.

The LLM may improve wording, but it may not decide whether an unchanged,
fact-dropping, or citation-mismatched result counts as a successful rewrite.
This module owns those mechanical, auditable checks.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from agents.verification.paragraph_consistency import check_paragraph_consistency
from domain import (
    ClaimType,
    ParagraphRole,
    RewriteCertainty,
    RewriteMode,
    RewritePolicy,
)
from infra.retrieval import Source

__all__ = [
    "ProtectedAssertion",
    "DeterministicRewrite",
    "RewriteQualityResult",
    "EpistemicShiftResult",
    "classify_paragraph_role",
    "content_paragraph",
    "deterministic_editorial_fallback",
    "deterministic_editorial_rewrite",
    "editorial_diagnostics",
    "editorial_opportunity_score",
    "editorial_rewrite_worthy",
    "extract_protected_assertions",
    "normalize_for_comparison",
    "quality_review",
    "detect_epistemic_shift",
    "sanitize_editorial_candidate",
]

_HEADING_ONLY_RE = re.compile(r"^\s*#{1,6}\s+[^\n]+\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$")
_PURE_NUMBER_RE = re.compile(r"^\s*[（(]?[一二三四五六七八九十百\d]+[)）.、]?\s*$")
_TOC_RE = re.compile(r"^\s*.+(?:\.{3,}|…{2,})\s*\d+\s*$")
_METADATA_RE = re.compile(
    r"^\s*(?:目\s*录|编制单位|发布日期|版本号|文档编号)\s*(?:[:：].*)?$"
)
_NUMBER_RE = re.compile(
    r"(?<![\d.])(?:\d{4}年|\d+(?:\.\d+)?(?:%|％|学分|学时|周|个月|门|项|人|元)?)"
)
_CITATION_RE = re.compile(r"\[\[([^\]]+)]]")
_TECH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z][A-Za-z0-9]*(?:[+.#/-][A-Za-z0-9]+)*|"
    r"[A-Z]{2,}(?:/[A-Z0-9]{2,})+)(?![A-Za-z0-9])"
)
_FIELD_LABEL_RE = re.compile(
    r"^(校企共建单位|共建企业|典型工作任务|典型任务|教学内容|课程目标|"
    r"学分标准|硬性毕业门槛|毕业硬性条件|学位授予|学分调剂规则)"
    r"(?:包括|涵盖)?[：:]"
)
_TECH_EQUIVALENTS: dict[str, set[str]] = {
    "ts": {"typescript"},
    "typescript": {"ts"},
    "js": {"javascript"},
    "javascript": {"js"},
    "k8s": {"kubernetes"},
    "kubernetes": {"k8s"},
}
_ORG_RE = re.compile(
    r"(?:教育部|国家[\u4e00-\u9fff]{0,12}(?:委员会|部门|中心)|"
    r"[\u4e00-\u9fffA-Za-z0-9·（）()]{2,36}(?:大学|学院|研究院|公司|集团|"
    r"协会|委员会|学会|学校|实验室)|华为|腾讯|阿里|AWS|Microsoft|Google)"
)
_AUTHORITY_MARKERS = (
    "官方推荐",
    "官方要求",
    "权威认证",
    "最新行业标准",
    "国家标准",
    "政策要求",
    "教育部要求",
    "必须",
    "规定",
)
_EXTERNAL_MARKERS = (
    "研究表明",
    "数据显示",
    "行业趋势",
    "政策",
    "标准",
    "官方",
    "权威",
    "发布",
    "要求",
    "推荐",
)
_RELATION_MARKERS = (
    "要求",
    "规定",
    "支持",
    "表明",
    "显示",
    "达到",
    "占",
    "高于",
    "低于",
    "提升",
    "降低",
    "推荐",
)
_ATTRIBUTION_MARKERS = ("根据", "依据", "按照", "依照", "遵循", "参照")
_NORMATIVE_MARKERS = (
    "应当",
    "应增加",
    "应设置",
    "建议增加",
    "建议调整为必修",
    "调整为必修",
    "纳入课程",
    "列为必修",
    "作为毕业要求",
    "必须取得",
)
_CAUTIOUS_MARKERS = (
    "可考虑",
    "建议评估",
    "可结合",
    "可根据实际",
    "可在条件具备时",
)
_ACHIEVED_EFFECT_MARKERS = (
    "强化了",
    "提升了",
    "促进了",
    "实现了",
    "增强了",
    "达到了",
    "形成了",
    "建立了",
    "完成了",
    "设置了",
    "开设了",
    "纳入了",
)
_NOVEL_ASSERTION_ACTION_MARKERS = (
    "新增",
    "增加",
    "引入",
    "建设",
    "配备",
    "建立",
    "形成",
    "获得",
    "提升",
    "促进",
    "适应",
    "增强",
    "有助于",
    "建议",
    "考虑",
    "应当",
    "应",
    "需",
    "需要",
    "能够",
    "将能",
)
_NOVEL_ASSERTION_MIN_LEN = 10
_NOVEL_ASSERTION_MIN_COVERAGE = 0.28
_TRIVIAL_PREFIX_RE = re.compile(
    r"^(?:具体而言|进一步而言|需要指出的是|值得注意的是|"
    r"总体来看|总体而言)[，,:：]?"
)
_GENERIC_FILLER_SENTENCES = (
    "各项内容沿用表内原有分类与计量口径",
    "具体内容按原有信息进一步梳理",
    "本节内容按该主题展开",
    "相关内容在原有基础上进一步明确",
)
_DOC_TITLE_RE = re.compile(r"《([^》]{2,80})》")
_GOV_ORG_RE = re.compile(
    r"(?:中华人民共和国)?(?:教育部|工业和信息化部|人力资源和社会保障部|"
    r"国家发展和改革委员会|国家市场监督管理总局|国家统计局|国务院|"
    r"[\u4e00-\u9fff]{2,20}(?:厅|局|委员会))"
)
_LOCAL_RESULT_MARKERS = (
    "本专业", "本校", "我校", "本院", "当前", "现有", "开出率", "完成率",
    "通过率", "覆盖率", "占", "达到", "已实现", "已完成",
)
_SOURCE_NORMATIVE_MARKERS = (
    "要求", "规定", "应当", "应", "不得", "原则上", "不低于", "不少于",
    "不高于", "不超过", "办法", "标准", "通知", "指导意见",
)

_FORMAL_STYLE_FORBIDDEN = (
    "我们", "我们的", "他们", "学生们", "毕业后，他们", "致力于",
    "旨在培养出", "能够参与到", "中去",
)
_BROKEN_CJK_SPACE_RE = re.compile(r"[\u4e00-\u9fff][ \t]+[\u4e00-\u9fff]")
_CRITICAL_LITERAL_PHRASES = (
    "坚定理想信念",
    "社会使命感",
    "自觉遵守",
    "产教孪生",
    "厂中校模式",
    "直接参与",
    "较复杂问题",
    "较复杂操作",
    "完整DevOps流水线",
    "完整经历",
    "全部执行",
    "华南唯一",
)
_CRITICAL_SEMANTIC_PATTERNS = (
    re.compile(r"[\u4e00-\u9fffA-Za-z0-9+/.-]{2,18}(?:孪生|模式|机制|门槛|流水线)"),
    re.compile(r"(?:较复杂问题|较复杂操作|直接参与|完整经历|全部执行|华南唯一)"),
    re.compile(r"[“‘]([^”’]{2,30})[”’]"),
)
_RECOMMENDATION_INTENT_MARKERS = (
    "建议", "可考虑", "可评估", "宜", "应增加", "应纳入", "需要增加",
    "进一步说明", "补充说明", "引入", "增设", "纳入课程", "设置课程",
)
_EDUCATION_SCOPE_MARKERS = (
    "课程", "教学", "培养方案", "人才培养", "专业标准", "课程标准",
    "能力要求", "岗位能力", "教学内容", "课程体系", "学时", "学分",
)
_RECOMMENDATION_SUPPORT_MARKERS = (
    "建议", "应当", "应纳入", "应设置", "应增加", "应强化", "应明确",
    "需要", "要求", "宜", "必须", "有必要", "人才需求", "岗位需求",
    "岗位能力", "能力缺口",
)
_DETERMINISTIC_CHANGE_TYPES = frozenset({
    "INTERNAL_CALCULATION_CORRECTION",
    "SHORT_ADMIN_NORMALIZATION",
    "LONG_SENTENCE_RESTRUCTURE",
    "DENSE_CLAUSE_RESTRUCTURE",
    "COURSE_FIELD_STRUCTURAL_REWRITE",
    "NARRATIVE_REQUIREMENT_RESTRUCTURE",
    "NUMBERED_SECTION_STRUCTURAL_REWRITE",
    "TABLE_SUMMARY_STRUCTURAL_REWRITE",
    "COURSE_SETTING_STRUCTURAL_REWRITE",
    "PRACTICE_SECTION_STRUCTURAL_REWRITE",
    "ENTITY_LIST_STRUCTURAL_REWRITE",
    "ADMISSION_REQUIREMENT_STRUCTURAL_REWRITE",
    "PROGRAM_DURATION_DEGREE_STRUCTURAL_REWRITE",
    "TABLE_NOTE_STRUCTURAL_REWRITE",
    "TABLE_CELL_HIERARCHY_REWRITE",
})
_DETERMINISTIC_MINOR_CHANGE_TYPES = frozenset({
    "COURSE_FIELD_NORMALIZATION",
    "NUMBERED_SECTION_CLARIFICATION",
    "TABLE_SUMMARY_RESTRUCTURE",
    "APPENDIX_PURPOSE_CLARIFICATION",
    "FORMAL_GRAMMAR_NORMALIZATION",
})
_INTERNAL_ORIGIN_MARKERS = (
    "current_document",
    "original_document",
    "document_internal",
    "document_snapshot",
)
_SOURCE_ACTUAL_MARKERS = (
    "达到", "为", "占", "开出率", "完成率", "通过率", "覆盖率", "年度",
    "所有学部", "本校", "我校", "本院",
)
_NORMATIVE_STRENGTH_MARKERS = (
    "应", "须", "必须", "要求", "执行", "达到", "引导", "遵守", "掌握", "具备",
    "不得", "方可", "至少", "不低于", "不高于", "红线",
)
_NORMATIVE_WEAKENING_MARKERS = (
    "可能", "通常", "一般情况下", "努力", "预期", "个人差异", "待核验", "探索",
    "计划为", "目标",
)
_CONFIGURATION_FORBIDDEN_ADDITIONS = (
    "通常", "一般情况下", "以招生简章为准", "招生简章", "计划为", "待核验",
)
_FORM_FIELD_MARKERS = (
    "审批栏", "签字栏", "上传要求", "会议纪要", "纪要上传", "附录表", "审批表",
)


class ProtectedAssertion(BaseModel):
    """A document-internal fact that a rewrite is not allowed to erase."""

    assertion_id: str
    text: str
    verification_type: str
    required_tokens: list[str] = Field(default_factory=list)
    source_scope: str = "CURRENT_PARAGRAPH"


@dataclass(frozen=True)
class RewriteQualityResult:
    """Final deterministic quality decision for one generated paragraph."""

    valid: bool
    substantive: bool
    text: str
    violations: list[str] = field(default_factory=list)
    assertions_added: list[str] = field(default_factory=list)
    assertion_citation_map: dict[str, list[str]] = field(default_factory=dict)
    quality_grade: str = "NO_OP"
    epistemic_shift_detected: bool = False
    only_degree_word_change: bool = False


@dataclass(frozen=True)
class EpistemicShiftResult:
    """Deterministic audit of a local uncertainty/scope transformation."""

    detected: bool
    only_degree_word_change: bool = False
    reasons: list[str] = field(default_factory=list)


_DEGREE_WORDS = (
    "显著", "明显", "大幅", "充分", "全面", "高度", "较为", "更加", "进一步",
    "有效", "切实", "积极", "持续",
)
_ABSOLUTE_OR_ACHIEVEMENT_MARKERS = (
    "全部", "全面", "完全", "唯一", "必然", "确保", "均已", "已经", "已形成", "已实现",
    "已达到", "已完成", "取得", "显著提升", "100%",
)
_GOAL_OR_PLAN_MARKERS = (
    "目标", "计划", "拟", "力求", "旨在", "作为", "用于", "预期", "逐步",
)
_CONDITION_OR_SCOPE_MARKERS = (
    "在", "条件下", "视", "根据", "结合", "范围内", "口径", "截至", "其中",
    "可能", "可", "原则上", "具体以", "以最终", "待核验", "需核实",
)


def _strip_degree_words(text: str) -> str:
    value = normalize_for_comparison(text)
    for marker in _DEGREE_WORDS:
        value = value.replace(normalize_for_comparison(marker), "")
    return value


def detect_epistemic_shift(
    original_target: str,
    replacement_text: str,
    operation: str | None = None,
) -> EpistemicShiftResult:
    """Recognise a real epistemic change, not a degree-word-only paraphrase."""

    original = (original_target or "").strip()
    replacement = (replacement_text or "").strip()
    if not original or not replacement:
        return EpistemicShiftResult(False, reasons=["EMPTY_TARGET_OR_REPLACEMENT"])
    original_norm = normalize_for_comparison(original)
    replacement_norm = normalize_for_comparison(replacement)
    if original_norm == replacement_norm:
        return EpistemicShiftResult(False, reasons=["NO_OP"])
    only_degree = (
        _strip_degree_words(original) == _strip_degree_words(replacement)
        and original_norm != replacement_norm
    )
    if only_degree:
        return EpistemicShiftResult(
            False,
            only_degree_word_change=True,
            reasons=["ONLY_DEGREE_WORD_CHANGE"],
        )

    removed_certainty = any(
        marker in original and marker not in replacement
        for marker in _ABSOLUTE_OR_ACHIEVEMENT_MARKERS
    )
    added_plan = any(
        marker in replacement and marker not in original
        for marker in _GOAL_OR_PLAN_MARKERS
    )
    added_boundary = any(
        marker in replacement and marker not in original
        for marker in _CONDITION_OR_SCOPE_MARKERS
    )
    mechanical_boundary_append = bool(
        added_boundary
        and replacement_norm.startswith(original_norm)
        and not removed_certainty
        and not added_plan
    )
    if mechanical_boundary_append:
        added_boundary = False
    weakened_causality = bool(
        re.search(r"(?:导致|决定|必然带来|直接促进)", original)
        and not re.search(r"(?:导致|决定|必然带来|直接促进)", replacement)
        and re.search(r"(?:有助于|可能|可为|相关)", replacement)
    )
    clarified_statistics = bool(
        set(_numbers(original))
        and set(_numbers(original)).issubset(set(_numbers(replacement)))
        and re.search(r"(?:口径|占比|统计|截至|合计|其中)", replacement)
        and normalize_for_comparison(original) not in normalize_for_comparison(replacement)
    )
    operation_name = str(operation or "").upper()
    operation_signal = {
        "WEAKEN_ABSOLUTE_CLAIM": removed_certainty,
        "FACT_TO_GOAL": removed_certainty and added_plan,
        "FACT_TO_PLAN": removed_certainty and added_plan,
        "FACT_TO_CONDITION": added_boundary,
        "ADD_SCOPE_LIMITATION": added_boundary,
        "ADD_VERIFICATION_BOUNDARY": added_boundary,
        "WEAKEN_CAUSALITY": weakened_causality,
        "CLARIFY_STATISTICAL_SCOPE": clarified_statistics,
        "SEMANTIC_LOCKED_REWRITE": (
            original_norm != replacement_norm and not only_degree
        ),
    }.get(operation_name)
    semantic_signal = any(
        (removed_certainty, added_plan, added_boundary, weakened_causality, clarified_statistics)
    )
    # If a structured operation was supplied it must match the visible edit.
    detected = bool(operation_signal if operation_name else semantic_signal)
    reasons = [
        name
        for name, enabled in (
            ("REMOVED_CERTAINTY", removed_certainty),
            ("ADDED_PLAN_OR_GOAL", added_plan),
            ("ADDED_SCOPE_OR_VERIFICATION_BOUNDARY", added_boundary),
            ("WEAKENED_CAUSALITY", weakened_causality),
            ("CLARIFIED_STATISTICAL_SCOPE", clarified_statistics),
        )
        if enabled
    ]
    if operation_name and operation_signal is False:
        reasons.append("OPERATION_NOT_VISIBLE")
    if mechanical_boundary_append:
        reasons.append("MECHANICAL_BOUNDARY_APPEND")
    return EpistemicShiftResult(detected, reasons=reasons)


@dataclass(frozen=True)
class DeterministicRewrite:
    """A code-generated, fact-preserving editorial candidate and its audit type."""

    text: str
    change_type: str | None = None

    @property
    def applicable(self) -> bool:
        return bool(self.change_type and self.text)


def normalize_for_comparison(text: str) -> str:
    """Normalize typography so punctuation-only edits do not count as rewrites."""

    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = _CITATION_RE.sub("", normalized)
    return "".join(
        char
        for char in normalized
        if not char.isspace()
        and not unicodedata.category(char).startswith(("P", "S"))
    ).casefold()


def classify_paragraph_role(text: str) -> ParagraphRole:
    """Classify a paragraph using only immutable document structure."""

    stripped = (text or "").strip()
    if not stripped:
        return ParagraphRole.UNKNOWN
    if _HEADING_ONLY_RE.fullmatch(stripped):
        return ParagraphRole.HEADING
    if stripped.startswith("|") or "\n|" in stripped:
        if any(token in stripped for token in ("毕业", "证书", "学分要求")):
            return ParagraphRole.GRADUATION_REQUIREMENT
        return ParagraphRole.TABLE
    if any(token in stripped[:80] for token in ("附录", "附件")):
        return ParagraphRole.APPENDIX
    if re.match(r"^#\s+[^\n]{0,60}人才培养方案", stripped) or any(
        label in stripped[:180]
        for label in ("专业负责人：", "审 核：", "审核：", "专业代码：", "适用年级")
    ):
        return ParagraphRole.METADATA
    if any(token in stripped for token in ("毕业要求", "毕业条件", "证书要求", "学位授予")):
        return ParagraphRole.GRADUATION_REQUIREMENT
    if re.search(r"(?:课程名称|典型工作任务|教学内容|课程目标|共建企业)", stripped):
        return ParagraphRole.COURSE_DESCRIPTION
    return ParagraphRole.NARRATIVE


def content_paragraph(text: str) -> bool:
    """Return whether a parsed node is eligible for paragraph-level planning."""

    role = classify_paragraph_role(text)
    if role in {ParagraphRole.UNKNOWN, ParagraphRole.HEADING}:
        return False
    stripped = (text or "").strip()
    if _TABLE_SEPARATOR_RE.fullmatch(stripped):
        return False
    if _PURE_NUMBER_RE.fullmatch(stripped):
        return False
    if _TOC_RE.fullmatch(stripped) or _METADATA_RE.fullmatch(stripped):
        return False
    if re.fullmatch(r"!\[[^\]]*]\([^)]+\)", stripped):
        return False
    return True


def editorial_opportunity_score(text: str) -> float:
    """Rank content for the bounded 50%-80% document rewrite window."""

    stripped = (text or "").strip()
    score = min(len(stripped), 1200) / 80.0
    score += min(stripped.count("，"), 20) * 0.45
    score += min(stripped.count("；"), 12) * 0.35
    score += sum(stripped.count(value) for value in ("必须", "确保", "全面", "显著"))
    if "\n|" in stripped or stripped.startswith("|"):
        score -= 2.0
    if len(stripped) < 40:
        score -= 4.0
    return score


def editorial_diagnostics(text: str) -> list[str]:
    """Describe concrete, citation-free edit opportunities for the prompt.

    Synthetic editorial plans used to carry only a generic trigger.  That made
    the model satisfy the request by adding filler such as ``具体而言``.  The
    diagnostics below are deterministic and intentionally limited to changes
    that can be made without introducing any new fact.
    """

    stripped = (text or "").strip()
    if not stripped:
        return []
    diagnostics: list[str] = []
    prose_lines = [
        line.strip()
        for line in stripped.splitlines()
        if line.strip()
        and not line.lstrip().startswith(("#", "|", "!["))
        and not _TABLE_SEPARATOR_RE.fullmatch(line.strip())
    ]
    if any(len(line) >= 120 for line in prose_lines):
        diagnostics.append("LONG_SENTENCE_SEGMENTATION")
    if sum(stripped.count(value) for value in ("，", "；")) >= 6:
        diagnostics.append("DENSE_CLAUSE_PARALLELISM")
    if re.search(
        r"(?:能够|具备|掌握|具有).{0,18}(?:能够|具备|掌握|具有)",
        stripped,
    ):
        diagnostics.append("REPETITIVE_MODAL_COMPRESSION")
    if len(re.findall(r"(?:必须|确保|全面|显著|完整|全部)", stripped)) >= 2:
        diagnostics.append("ABSOLUTE_LANGUAGE_CALIBRATION")
    if re.search(r"(?:以及|并且|同时|此外).{0,8}(?:以及|并且|同时|此外)", stripped):
        diagnostics.append("CONNECTOR_DEDUPLICATION")
    if any(line.count("：") >= 2 or line.count(":") >= 2 for line in prose_lines):
        diagnostics.append("HIERARCHY_CLARIFICATION")
    if any(line.lstrip().startswith("|") for line in stripped.splitlines()):
        if any(prose_lines):
            diagnostics.append("TABLE_ACCOMPANYING_PROSE_REFINEMENT")
    if prose_lines and not diagnostics and len(normalize_for_comparison(stripped)) >= 90:
        diagnostics.append("CLARITY_AND_CONCISION")
    return diagnostics


def editorial_rewrite_worthy(text: str) -> bool:
    """Return whether an evidence-free paragraph has a real edit opportunity."""

    if not content_paragraph(text):
        return False
    normalized = normalize_for_comparison(text)
    if len(normalized) < 45:
        return False
    diagnostics = editorial_diagnostics(text)
    if diagnostics:
        return True
    return editorial_opportunity_score(text) >= 1.5


def _numbers(text: str) -> list[str]:
    return list(dict.fromkeys(_NUMBER_RE.findall(unicodedata.normalize("NFKC", text))))


def _keywords(text: str, *, limit: int = 6) -> list[str]:
    cleaned = re.sub(r"[\d\s\W_]+", " ", unicodedata.normalize("NFKC", text))
    words = re.findall(r"[\u4e00-\u9fff]{2,8}|[A-Za-z]{2,20}", cleaned)
    stop = {
        "其中",
        "以及",
        "相关",
        "进行",
        "达到",
        "包括",
        "内容",
        "课程",
        "合计",
    }
    return [word for word in dict.fromkeys(words) if word not in stop][:limit]


def _semantic_bigrams(text: str) -> set[str]:
    compact = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", text).casefold()
    stop = {"本专", "专业", "课程", "内容", "相关", "进行", "要求"}
    return {
        compact[index : index + 2]
        for index in range(max(0, len(compact) - 1))
        if compact[index : index + 2] not in stop
    }


def _technical_terms(text: str) -> set[str]:
    """Return exact code/product/acronym tokens whose loss changes meaning.

    The project works on software-engineering curricula, where identifiers such
    as ``DevOps``, ``CI/CD``, ``SpringBoot`` and ``HCCDE`` are factual content,
    not disposable style.  NFKC/casefold keeps the comparison deterministic
    while preserving punctuation that distinguishes compound terms.
    """

    normalized = unicodedata.normalize("NFKC", text or "")
    return {
        token.casefold()
        for token in _TECH_TOKEN_RE.findall(normalized)
        if len(token) >= 2 and not re.fullmatch(r"n\d+\.[a-z]+", token.casefold())
    }


def _assertion_grounding_score(assertion: str, originals: list[str]) -> float:
    """Measure how much a revised assertion is grounded in one original unit.

    This is deliberately a *containment* score rather than a symmetric
    similarity score: a concise paraphrase may omit redundant original words,
    but a newly invented sentence has almost no character-bigram support in any
    original sentence/row/list item.
    """

    assertion_bigrams = _semantic_bigrams(_CITATION_RE.sub("", assertion))
    if not assertion_bigrams:
        return 1.0
    best = 0.0
    for original in originals:
        original_bigrams = _semantic_bigrams(_CITATION_RE.sub("", original))
        if not original_bigrams:
            continue
        overlap = len(assertion_bigrams & original_bigrams)
        revised_coverage = overlap / max(1, len(assertion_bigrams))
        shorter_coverage = overlap / max(
            1, min(len(assertion_bigrams), len(original_bigrams))
        )
        # The revised-side coverage catches appended facts; shorter-side
        # coverage tolerates concise paraphrases of a longer source sentence.
        score = max(revised_coverage, shorter_coverage * 0.72)
        best = max(best, score)
    return best


def _novel_assertions(original: str, revised: str) -> list[str]:
    """Return content-bearing assertions not grounded in the original.

    Recommendation wording is treated as semantic novelty even when most
    nouns already occur in the source paragraph.  For example, a table that
    mentions ``实验实训项目`` does not itself authorise the new assertion
    ``可考虑进一步说明项目类别``.  This closes the loophole where cautious
    phrasing evaded the evidence gate because of high lexical overlap.
    """

    originals = _split_assertions(original)
    original_norm = normalize_for_comparison(original)
    original_plain = _CITATION_RE.sub("", original or "")
    novel: list[str] = []
    for assertion in _split_assertions(revised):
        plain = _CITATION_RE.sub("", assertion).strip()
        normalized = normalize_for_comparison(plain)
        if len(normalized) < _NOVEL_ASSERTION_MIN_LEN:
            continue
        if normalized in original_norm:
            continue

        introduced_recommendation = any(
            marker in plain and marker not in original_plain
            for marker in _RECOMMENDATION_INTENT_MARKERS
        )
        introduced_implementation = bool(
            re.search(
                r"(?:课程|培养方案|专业).{0,24}(?:已|已经|增加了|设置了|纳入了|开设了|完成了)",
                plain,
            )
        ) and not bool(
            re.search(
                r"(?:课程|培养方案|专业).{0,24}(?:已|已经|增加了|设置了|纳入了|开设了|完成了)",
                original_plain,
            )
        )
        if introduced_recommendation or introduced_implementation:
            novel.append(assertion)
            continue

        # Markdown table rows are checked structurally and semantically as
        # complete rows. A row that preserves its contents should have strong
        # grounding even when punctuation changes.
        score = _assertion_grounding_score(plain, originals)
        threshold = (
            0.52
            if any(marker in plain for marker in _NOVEL_ASSERTION_ACTION_MARKERS)
            else max(0.34, _NOVEL_ASSERTION_MIN_COVERAGE)
        )
        if score < threshold:
            novel.append(assertion)
    return list(dict.fromkeys(novel))


def _violation_excerpt(text: str, *, limit: int = 72) -> str:
    plain = re.sub(r"\s+", " ", _CITATION_RE.sub("", text or "")).strip()
    plain = plain.replace(";", "；").replace("\n", " ")
    return plain[:limit]


def _missing_technical_terms(
    original: str,
    revised: str,
    *,
    authorized_corrections: list[str] | None = None,
) -> list[str]:
    original_terms = _technical_terms(original)
    revised_terms = _technical_terms(revised)
    authorized = _technical_terms("\n".join(authorized_corrections or []))
    missing: list[str] = []
    for term in sorted(original_terms - revised_terms - authorized):
        if _TECH_EQUIVALENTS.get(term, set()) & revised_terms:
            continue
        missing.append(term)
    return missing


def _field_labels(text: str) -> list[str]:
    labels: list[str] = []
    for line in (text or "").splitlines():
        match = _FIELD_LABEL_RE.match(line.strip())
        if match:
            label = match.group(1)
            if label == "典型工作任务":
                label = "典型任务"
            labels.append(label)
    return labels


def _course_structure_violations(original: str, revised: str) -> list[str]:
    """Protect course-entry fields and their order.

    Merging ``典型任务`` into ``教学内容`` or dropping a field silently
    changes the curriculum schema even when the prose remains fluent.
    """

    expected = _field_labels(original)
    if not expected:
        return []
    actual = _field_labels(revised)
    if expected != actual:
        return ["REWRITE_CHANGED_COURSE_FIELD_STRUCTURE"]
    violations: list[str] = []
    revised_bigrams = _semantic_bigrams(revised)
    for line in original.splitlines():
        stripped = line.strip()
        if not _FIELD_LABEL_RE.match(stripped):
            continue
        payload = re.split(r"[：:]", stripped, maxsplit=1)[-1]
        for raw_item in re.split(r"[、，,；;]", payload):
            item = raw_item.strip().strip("。")
            item = re.sub(r"^(?:包括|涵盖|以及|和|等|要求学生|要求)", "", item)
            item = re.sub(
                r"(?:的学习|的掌握|实现|开发|能力|技能|技术|流程|项目)$",
                "",
                item,
            )
            normalized = normalize_for_comparison(item)
            if not (2 <= len(normalized) <= 32):
                continue
            # Exact code/product tokens are protected separately with alias
            # support (TS↔TypeScript, K8s↔Kubernetes, ...).
            if len(_technical_terms(item)) == 1 and re.fullmatch(
                r"[A-Za-z0-9+.#/-]+", item
            ):
                continue
            item_bigrams = _semantic_bigrams(item)
            if not item_bigrams:
                continue
            bigram_coverage = len(item_bigrams & revised_bigrams) / len(item_bigrams)
            item_chars = set(re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", item).casefold())
            revised_chars = set(
                re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", revised).casefold()
            )
            char_coverage = len(item_chars & revised_chars) / max(1, len(item_chars))
            if max(bigram_coverage, char_coverage * 0.80) < 0.55:
                violations.append(
                    f"ORIGINAL_COURSE_ITEM_DROPPED:{_violation_excerpt(item, limit=36)}"
                )
    return list(dict.fromkeys(violations))


def _table_structure_violations(original: str, revised: str) -> list[str]:
    """Validate physical Markdown table integrity, including cell ``<br>``.

    Counting only lines that start with ``|`` misses a common corruption: the
    model inserts a raw newline inside a cell and later closes the row with a
    trailing ``|``.  This function requires each table block to remain a
    contiguous sequence of complete physical rows with matching column counts.
    """

    original_lines = original.splitlines()
    revised_lines = revised.splitlines()
    original_rows = [line for line in original_lines if line.lstrip().startswith("|")]
    revised_rows = [line for line in revised_lines if line.lstrip().startswith("|")]
    if not original_rows:
        return []
    violations: list[str] = []
    if len(original_rows) != len(revised_rows):
        violations.append("REWRITE_CHANGED_TABLE_STRUCTURE")
        return violations
    for original_row, revised_row in zip(original_rows, revised_rows, strict=True):
        if original_row.count("|") != revised_row.count("|"):
            violations.append("REWRITE_CHANGED_TABLE_COLUMNS")
            break
    # Dense list cells use <br> as their record delimiter.  Replacing it with
    # raw newlines is not a style edit; it breaks the row in many renderers.
    if original.count("<br>") != revised.count("<br>"):
        violations.append("REWRITE_CHANGED_TABLE_CELL_BREAKS")

    def _table_block_has_raw_continuation(lines: list[str]) -> bool:
        indices = [index for index, line in enumerate(lines) if line.lstrip().startswith("|")]
        if not indices:
            return False
        start, end = min(indices), max(indices)
        return any(
            line.strip() and not line.lstrip().startswith("|")
            for line in lines[start : end + 1]
        )

    if _table_block_has_raw_continuation(revised_lines):
        violations.append("REWRITE_BROKEN_TABLE_ROW")
    return list(dict.fromkeys(violations))


def _strip_trivial_editorial_changes(text: str) -> str:
    """Remove known filler edits before measuring semantic change."""

    kept: list[str] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            kept.append("")
            continue
        plain = re.sub(r"^[>\-*+\d.（）()、\s]+", "", line)
        plain = plain.rstrip("。；; ")
        if any(plain == value for value in _GENERIC_FILLER_SENTENCES):
            continue
        if re.match(r"^本表(?:用于|针对|说明|展示)", plain):
            continue
        if not line.startswith(("#", "|", "![")):
            line = _TRIVIAL_PREFIX_RE.sub("", line)
            line = re.sub(r"^(?:同时|此外)[，,:：]", "", line)
            line = re.sub(
                r"^((?:典型任务|典型工作任务|教学内容)[：:])(?:包括|涵盖)",
                r"\1",
                line,
            )
            line = re.sub(r"([；;])(?:课程要求|能力要求)[：:]?", r"\1", line)
        kept.append(line)
    return "\n".join(kept)


def _changed_character_count(original: str, revised: str) -> int:
    matcher = SequenceMatcher(None, original, revised, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    return max(len(original), len(revised)) - matched


def _meaningful_structural_edit(original: str, revised: str) -> bool:
    """Recognise genuine long-sentence restructuring with identical tokens."""

    normalized_length = len(normalize_for_comparison(original))
    dense_parallel_clauses = original.count("；") >= 2
    if normalized_length < 120 and not dense_parallel_clauses:
        return False
    original_sentences = len(re.findall(r"[。！？；]", original))
    revised_sentences = len(re.findall(r"[。！？；]", revised))
    # Newlines alone are formatting, not substantive editing.  Require at least
    # two newly explicit sentence/clause boundaries for long prose, or one for
    # a genuinely dense semicolon chain.
    required_delta = 1 if dense_parallel_clauses else 2
    return revised_sentences >= original_sentences + required_delta


def _table_lines(text: str) -> list[str]:
    return [
        normalize_for_comparison(line)
        for line in (text or "").splitlines()
        if line.lstrip().startswith("|") and not _TABLE_SEPARATOR_RE.fullmatch(line.strip())
    ]


def _known_short_form_rewrite(original: str, revised: str) -> bool:
    """Accept only exact, fact-preserving short administrative rewrites."""

    original_text = original.strip().rstrip("。")
    revised_core = normalize_for_comparison(revised)
    label_templates = {
        "专业名称": "本专业名称为{value}。",
        "专业代码": "本专业代码为{value}。",
        "标准学制": "本专业标准学制为{value}。",
        "授予学位": "本专业授予{value}。",
        "适用年级": "本培养方案适用于{value}。",
        "入学要求": "本专业的入学要求为：{value}。",
    }
    matched = re.fullmatch(r"([^：:]{2,12})[：:]\s*(.+?)\s*", original_text)
    if matched and matched.group(1).strip() in label_templates:
        label = matched.group(1).strip()
        value = matched.group(2).strip()
        expected = label_templates[label].format(value=value)
        return revised_core == normalize_for_comparison(expected)

    if re.fullmatch(r"标准学制\s*\d+(?:\.\d+)?年[，,]\s*授予.+学位", original_text):
        expected = "本专业" + original_text.replace("标准学制", "标准学制为") + "。"
        return revised_core == normalize_for_comparison(expected)
    if re.fullmatch(r"\d{4}级", original_text):
        return revised_core == normalize_for_comparison(
            f"本培养方案适用于{original_text}学生。"
        )
    if "毕业" in original_text and "同等学力" in original_text and "或" in original_text:
        value = original_text.replace("普通高级中学毕业", "普通高级中学毕业生")
        value = value.replace("中等职业学校毕业", "中等职业学校毕业生")
        return revised_core == normalize_for_comparison(f"入学申请者应为{value}。")
    return False


def _substantive_change(
    original: str,
    revised: str,
    *,
    mode: RewriteMode,
    validated_external_assertion: bool,
) -> bool:
    """Reject connector-only, note-only and punctuation-only pseudo rewrites."""

    original_core = normalize_for_comparison(_strip_trivial_editorial_changes(original))
    revised_core = normalize_for_comparison(_strip_trivial_editorial_changes(revised))
    if not original_core:
        return False
    if original_core == revised_core:
        # Punctuation, whitespace and line-break changes are presentation edits,
        # not substantive paragraph rewrites. They must never inflate the
        # product rewrite count.
        return False
    if _known_short_form_rewrite(original, revised):
        return True

    # Appending a generic note to an unchanged table is not a rewrite.
    original_table = _table_lines(original)
    revised_table = _table_lines(revised)
    if original_table and original_table == revised_table:
        original_prose = "\n".join(
            line for line in original.splitlines() if not line.lstrip().startswith("|")
        )
        revised_prose = "\n".join(
            line for line in revised.splitlines() if not line.lstrip().startswith("|")
        )
        if normalize_for_comparison(
            _strip_trivial_editorial_changes(original_prose)
        ) == normalize_for_comparison(_strip_trivial_editorial_changes(revised_prose)):
            return False

    ratio = SequenceMatcher(None, original_core, revised_core, autojunk=False).ratio()
    changed = _changed_character_count(original_core, revised_core)
    length = max(len(original_core), len(revised_core))
    sentence_delta = abs(
        len(re.findall(r"[。！？；]", original))
        - len(re.findall(r"[。！？；]", revised))
    )

    # A correctly supported new assertion or an evidence-driven correction may
    # be locally small but is still substantively important.
    if validated_external_assertion:
        return changed >= 6
    if mode in {
        RewriteMode.CORRECTION,
        RewriteMode.BALANCED_REWRITE,
        RewriteMode.EVIDENCE_ENHANCEMENT,
    }:
        return changed >= 6 and (ratio <= 0.985 or sentence_delta > 0)

    if length < 80:
        return (changed >= 8 and ratio <= 0.90) or (
            sentence_delta >= 1 and changed >= 3
        )
    if length < 300:
        return (changed >= 10 and ratio <= 0.97) or (
            sentence_delta >= 1 and changed >= 5
        )
    return (changed >= 20 and ratio <= 0.98) or (
        sentence_delta >= 1 and changed >= 8
    )


def _introduced_duplicate_content(original: str, candidate: str) -> bool:
    """Detect newly duplicated clauses or list items hidden inside a rewrite."""

    def unit_list(text: str) -> list[str]:
        values: list[str] = []
        for raw in re.split(r"[\n。！？；]+", text or ""):
            normalized = normalize_for_comparison(
                re.sub(r"^\s*(?:[-*]|\(?\d+[.)、）]?)\s*", "", raw)
            )
            if 18 <= len(normalized) <= 260:
                values.append(normalized)
        return values

    before_values = unit_list(original)
    after_values = unit_list(candidate)
    before = Counter(before_values)
    after = Counter(after_values)
    if any(
        count >= 2 and count > before.get(unit, 0)
        for unit, count in after.items()
    ):
        return True

    def near_duplicate_count(values: list[str]) -> int:
        count = 0
        for index, left in enumerate(values):
            for right in values[index + 1 :]:
                length_ratio = min(len(left), len(right)) / max(
                    len(left), len(right)
                )
                if length_ratio < 0.72:
                    continue
                if (
                    SequenceMatcher(
                        None, left, right, autojunk=False
                    ).ratio()
                    >= 0.88
                ):
                    count += 1
        return count

    return near_duplicate_count(after_values) > near_duplicate_count(before_values)


def _semantic_locked_action_has_value(
    target: str,
    replacement: str,
    policy: RewritePolicy,
) -> bool:
    """Reject synonym shuffling while retaining real local restructuring."""

    original_core = normalize_for_comparison(target)
    revised_core = normalize_for_comparison(replacement)
    if not original_core or not revised_core or original_core == revised_core:
        return False
    if _known_short_form_rewrite(target, replacement):
        return True
    if _introduced_duplicate_content(target, replacement):
        return False

    ratio = SequenceMatcher(
        None,
        original_core,
        revised_core,
        autojunk=False,
    ).ratio()
    changed = _changed_character_count(original_core, revised_core)
    length = max(len(original_core), len(revised_core))
    sentence_delta = abs(
        len(re.findall(r"[。！？；]", target))
        - len(re.findall(r"[。！？；]", replacement))
    )
    list_delta = abs(
        len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)、])\s+", target))
        - len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)、])\s+", replacement))
    )
    paragraph_delta = abs(
        len(re.findall(r"\n\s*\n", target))
        - len(re.findall(r"\n\s*\n", replacement))
    )
    compression = max(0.0, (len(original_core) - len(revised_core)) / len(original_core))
    changed_ratio = changed / length if length else 0.0
    structural = sentence_delta >= 1 or list_delta >= 1 or paragraph_delta >= 1
    structural_change_floor = (
        6
        if length < 80
        else 10
        if length < 300
        else max(20, int(length * 0.025))
    )
    meaningful_structural = bool(
        structural
        and changed >= structural_change_floor
        and ratio <= (0.97 if length >= 300 else 0.96)
    )
    substantial_reordering = ratio <= 0.78 and changed_ratio >= 0.20

    if policy is RewritePolicy.PRESERVE_AND_CLARIFY:
        return (
            meaningful_structural
            or compression >= 0.06
            or substantial_reordering
        )
    if policy is RewritePolicy.PRESERVE_NORMATIVE_STRENGTH:
        return (
            meaningful_structural
            or compression >= 0.05
            or (ratio <= 0.82 and changed_ratio >= 0.15)
        )

    if policy in {
        RewritePolicy.PRESERVE_METADATA,
        RewritePolicy.PRESERVE_CONFIGURATION,
        RewritePolicy.PRESERVE_FORM_FIELD,
    }:
        return meaningful_structural or compression >= 0.04 or (
            changed >= 8 and ratio <= 0.85
        )
    if length < 80:
        return (changed >= 10 and ratio <= 0.86) or (
            sentence_delta >= 1 and changed >= 6
        )
    if length < 300:
        return (
            changed >= max(14, int(length * 0.06)) and ratio <= 0.92
        ) or (sentence_delta >= 1 and changed >= 6)
    return (
        changed >= max(28, int(length * 0.045))
        and ratio <= 0.955
    ) or (sentence_delta >= 2 and changed >= 16) or (
        list_delta >= 2 and changed >= 20
    )


_STRONG_REQUIREMENT_MARKERS = (
    "强制要求",
    "硬性要求",
    "必须",
    "不得",
    "方可",
    "方能",
    "须",
    "至少",
    "不低于",
    "不高于",
    "毕业要求",
    "红线",
)
_OUTCOME_FACT_MARKERS = (
    "已形成",
    "已建立",
    "已实现",
    "已完成",
    "已达到",
    "取得了",
    "显著提升",
    "全面满足",
    "实际完成",
    "实际达到",
)
_OUTCOME_GOAL_MARKERS = (
    "目标",
    "计划",
    "拟",
    "力求",
    "预期",
    "逐步",
    "待评价",
)
_COMPLIANCE_SCOPE_MARKERS = (
    "部分符合",
    "一定程度",
    "在适用条件下",
    "在适用范围内",
    "具体以",
    "需结合",
    "需核实",
    "根据实际",
    "可作为参考",
    "对照",
)


def _policy_action_violations(
    target: str,
    replacement: str,
    policy: RewritePolicy,
) -> list[str]:
    """Validate that the policy's promised business action is actually visible."""

    original = str(target or "")
    revised = str(replacement or "")
    violations: list[str] = []
    if policy is RewritePolicy.CAUTIOUS_OUTCOME_REWRITE:
        if any(marker in original for marker in _STRONG_REQUIREMENT_MARKERS):
            violations.append("OUTCOME_POLICY_APPLIED_TO_NORMATIVE_REQUIREMENT")
        original_outcomes = {
            marker for marker in _OUTCOME_FACT_MARKERS if marker in original
        }
        removed_outcomes = {
            marker for marker in original_outcomes if marker not in revised
        }
        introduced_goals = {
            marker
            for marker in _OUTCOME_GOAL_MARKERS
            if marker in revised and marker not in original
        }
        if not original_outcomes or not removed_outcomes or not introduced_goals:
            violations.append("OUTCOME_REWRITE_ACTION_NOT_VISIBLE")
    elif policy is RewritePolicy.CAUTIOUS_COMPLIANCE_REWRITE:
        if (
            "对接" in original
            and any(marker in revised for marker in ("符合", "满足", "匹配"))
            and not any(marker in original for marker in ("符合", "满足", "匹配"))
        ):
            violations.append("COMPLIANCE_CLAIM_STRENGTHENED")
        if not any(marker in revised for marker in _COMPLIANCE_SCOPE_MARKERS):
            violations.append("COMPLIANCE_SCOPE_LIMITATION_NOT_VISIBLE")
    return list(dict.fromkeys(violations))


def _source_text(source: Source) -> str:
    return unicodedata.normalize(
        "NFKC",
        " ".join(
            value
            for value in (
                source.title or "",
                source.snippet,
                source.origin,
                source.locator or "",
            )
            if value
        ),
    )


def _claim_entities(text: str) -> set[str]:
    entities = set(_ORG_RE.findall(text))
    entities.update(_GOV_ORG_RE.findall(text))
    return {value.strip() for value in entities if value.strip()}


def _document_titles(text: str) -> set[str]:
    return {value.strip() for value in _DOC_TITLE_RE.findall(text) if value.strip()}


def _calculation_verified(sentence: str, document_numbers: list[float]) -> bool:
    percentages = [
        float(value)
        for value in re.findall(r"(\d+(?:\.\d+)?)\s*[%％]", sentence)
    ]
    if not percentages:
        return False
    values = [value for value in document_numbers if value > 0]
    for percentage in percentages:
        for numerator in values:
            for denominator in values:
                if numerator >= denominator:
                    continue
                if math.isclose(
                    numerator / denominator * 100.0,
                    percentage,
                    abs_tol=0.15,
                ):
                    return True
    return False


def _assertion_required_tokens(assertion_text: str) -> list[str]:
    """Return exact facts that must survive wording changes.

    Numeric values, units, document titles and named organisations are stable
    facts.  Generic Chinese keywords are intentionally excluded because they
    caused legitimate paraphrases to be rejected as fact loss.
    """

    tokens: list[str] = [*_numbers(assertion_text)]
    tokens.extend(f"《{value}》" for value in _document_titles(assertion_text))
    tokens.extend(sorted(_claim_entities(assertion_text)))
    return list(dict.fromkeys(value for value in tokens if value))


def extract_protected_assertions(
    text: str,
    *,
    document_context: list[str] | None = None,
) -> list[ProtectedAssertion]:
    """Extract every document-internal numeric/entity fact conservatively.

    A numeric assertion does not need an external citation to deserve
    preservation.  Unverified original numbers are marked
    ``ORIGINAL_NUMERIC_ASSERTION`` and may only be changed when the rewrite plan
    explicitly authorises a correction of the overlapping forward claim.
    """

    context = "\n".join(document_context) if document_context is not None else text
    normalized_context = unicodedata.normalize("NFKC", context)
    numeric_values = [
        float(value)
        for value in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)(?![\d.])", context)
    ]
    candidates: list[tuple[str, str, list[str]]] = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or _TABLE_SEPARATOR_RE.fullmatch(stripped):
            continue
        if stripped.startswith("|") and _numbers(stripped):
            candidates.append(
                (
                    stripped,
                    "INTERNAL_FACT_VERIFIED",
                    _assertion_required_tokens(stripped),
                )
            )
            continue
        # Preserve numbered/list facts as atomic lines even when they do not end
        # in Chinese sentence punctuation.
        if _numbers(stripped) and re.match(r"^(?:[-*+]\s|\d+[.)、]\s*|[（(]?\d+[)）])", stripped):
            candidates.append(
                (
                    stripped,
                    "ORIGINAL_NUMERIC_ASSERTION",
                    _assertion_required_tokens(stripped),
                )
            )

    # Split at semicolons as well as sentence boundaries so a long summary such
    # as "1386学时；2106学时；1482学时；624学时" protects every clause.
    for sentence in re.split(r"(?<=[。！？；;\n])", text):
        sentence = sentence.strip()
        nums = _numbers(sentence)
        if not nums:
            continue
        calculated = _calculation_verified(sentence, numeric_values)
        repeated_in_context = all(
            normalized_context.count(unicodedata.normalize("NFKC", number))
            > unicodedata.normalize("NFKC", sentence).count(
                unicodedata.normalize("NFKC", number)
            )
            for number in nums
        )
        verification = (
            "DOCUMENT_CALCULATION_VERIFIED"
            if calculated
            else "INTERNAL_FACT_VERIFIED"
            if repeated_in_context
            else "ORIGINAL_NUMERIC_ASSERTION"
        )
        candidates.append(
            (sentence, verification, _assertion_required_tokens(sentence))
        )

    out: list[ProtectedAssertion] = []
    seen: set[str] = set()
    for assertion_text, verification, required in candidates:
        normalized = normalize_for_comparison(assertion_text)
        if not normalized or normalized in seen or not required:
            continue
        seen.add(normalized)
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:12]
        out.append(
            ProtectedAssertion(
                assertion_id=f"pa-{digest}",
                text=assertion_text,
                verification_type=verification,
                required_tokens=required,
            )
        )
    return out


def _split_assertions(text: str) -> list[str]:
    rows: list[str] = []
    # Models commonly place ``[[source_id]]`` immediately after sentence-end
    # punctuation.  Attach those markers to the preceding sentence before
    # splitting; otherwise the semantic gate would incorrectly report an
    # uncited claim and treat the marker as a separate assertion.
    prepared = re.sub(
        r"([。！？；])((?:\s*\[\[[^\]]+]])+)",
        r"\2\1",
        text,
    )
    for part in re.split(r"(?<=[。！？；])|\n+", prepared):
        cleaned = part.strip()
        if not cleaned or _TABLE_SEPARATOR_RE.fullmatch(cleaned):
            continue
        if re.fullmatch(r"#{1,6}\s+.+", cleaned):
            continue
        rows.append(cleaned)
    return rows


def _added_assertions(original: str, revised: str) -> list[str]:
    original_norm = normalize_for_comparison(original)
    added: list[str] = []
    for assertion in _split_assertions(revised):
        plain = _CITATION_RE.sub("", assertion)
        normalized = normalize_for_comparison(plain)
        if len(normalized) < 4 or normalized in original_norm:
            continue
        added.append(assertion)
    return added


def _authority_domain(source: Source) -> bool:
    locator = source.locator or ""
    host = (urlparse(locator).hostname or "").lower()
    origin = (source.origin or "").lower()
    return (
        host.endswith(".gov.cn")
        or host.endswith(".edu.cn")
        or "moe.gov.cn" in host
        or origin.endswith(".gov.cn")
        or origin.endswith(".edu.cn")
    )


def _document_internal_source(source: Source) -> bool:
    origin = (source.origin or "").casefold()
    return any(marker in origin for marker in _INTERNAL_ORIGIN_MARKERS)


def _claim_scope_kind(claim: str) -> str:
    plain = _CITATION_RE.sub("", claim)
    normative = any(marker in plain for marker in _SOURCE_NORMATIVE_MARKERS)
    actual = any(marker in plain for marker in _LOCAL_RESULT_MARKERS)
    if normative:
        return "NORMATIVE"
    if actual:
        return "LOCAL_ACTUAL"
    return "GENERAL"


def _source_scope_kind(source: Source) -> str:
    text = _source_text(source)
    normative = any(marker in text for marker in _SOURCE_NORMATIVE_MARKERS)
    actual = any(marker in text for marker in _SOURCE_ACTUAL_MARKERS)
    if normative and not actual:
        return "NORMATIVE"
    if actual and not normative:
        return "EXTERNAL_ACTUAL"
    if normative and actual:
        return "MIXED"
    return "GENERAL"


def _citation_scope_compatible(claim: str, source: Source) -> bool:
    """Distinguish policy requirements, external cases and local results."""

    claim_kind = _claim_scope_kind(claim)
    source_kind = _source_scope_kind(source)
    claim_entities = _claim_entities(claim)
    source_entities = _claim_entities(_source_text(source))

    if claim_kind == "LOCAL_ACTUAL":
        # Structured/KB material may be an internal snapshot.  Public network
        # material proves a local result only when the claim names the same
        # subject explicitly; an implicit current-programme claim must rely on
        # document-internal data rather than another school's case or a policy.
        if _document_internal_source(source):
            return True
        if source_kind == "NORMATIVE":
            return False
        if not claim_entities:
            return False
        return claim_entities.issubset(source_entities)

    if claim_kind == "NORMATIVE":
        # A single institution's achieved result is not a policy requirement.
        if source_kind == "EXTERNAL_ACTUAL" and not _authority_domain(source):
            return False
        return source_kind in {"NORMATIVE", "MIXED"} or _authority_domain(source)

    return True


def _citation_semantically_supports(claim: str, source: Source) -> bool:
    """Conservative subject/object/relation/scope check; the LLM cannot waive it."""

    claim_plain = _CITATION_RE.sub("", unicodedata.normalize("NFKC", claim))
    source_text = _source_text(source)
    if not _citation_scope_compatible(claim_plain, source):
        return False
    claim_orgs = _claim_entities(claim_plain)
    if any(org.casefold() not in source_text.casefold() for org in claim_orgs):
        return False
    for title in _document_titles(claim_plain):
        if title.casefold() not in source_text.casefold():
            return False
    for number in _numbers(claim_plain):
        if number not in source_text:
            return False
    attributed = any(marker in claim_plain for marker in _ATTRIBUTION_MARKERS)
    authority_claim = any(marker in claim_plain for marker in _AUTHORITY_MARKERS)
    if attributed and (claim_orgs or _document_titles(claim_plain)):
        if not _authority_domain(source):
            return False
    if authority_claim:
        if not _authority_domain(source):
            return False
        if not any(
            marker in source_text
            for marker in (*_AUTHORITY_MARKERS, "通知", "办法", "标准", "指南")
        ):
            return False
    normative = any(marker in claim_plain for marker in _NORMATIVE_MARKERS)
    cautious = any(marker in claim_plain for marker in _CAUTIOUS_MARKERS)
    if normative and not cautious and not _authority_domain(source):
        return False
    achieved_effect = any(marker in claim_plain for marker in _ACHIEVED_EFFECT_MARKERS)
    if achieved_effect and not claim_orgs and source.kind.value == "network":
        return False
    relations = [marker for marker in _RELATION_MARKERS if marker in claim_plain]
    if relations and not any(marker in source_text for marker in relations):
        return False
    claim_terms = set(_keywords(claim_plain, limit=12))
    term_overlap = sum(term in source_text for term in claim_terms)
    claim_bigrams = _semantic_bigrams(claim_plain)
    source_bigrams = _semantic_bigrams(source_text)
    bigram_overlap = len(claim_bigrams & source_bigrams)
    minimum_bigram_overlap = max(2, min(8, math.ceil(len(claim_bigrams) * 0.10)))
    if claim_terms and term_overlap < 2 and bigram_overlap < minimum_bigram_overlap:
        return False
    return True


def _correction_overlaps(assertion: ProtectedAssertion, corrections: list[str]) -> bool:
    if not corrections:
        return False
    assertion_numbers = set(_numbers(assertion.text))
    assertion_terms = set(_keywords(assertion.text, limit=12))
    for correction in corrections:
        correction_numbers = set(_numbers(correction))
        correction_terms = set(_keywords(correction, limit=12))
        if assertion_numbers and assertion_numbers & correction_numbers:
            return True
        if len(assertion_terms & correction_terms) >= 2:
            return True
    return False


def _protected_violations(
    revised: str,
    assertions: list[ProtectedAssertion],
    *,
    authorized_corrections: list[str] | None = None,
) -> list[str]:
    revised_normalized = unicodedata.normalize("NFKC", revised)
    violations: list[str] = []
    corrections = list(authorized_corrections or [])
    for assertion in assertions:
        required = [token for token in assertion.required_tokens if token]
        missing = [
            token
            for token in required
            if unicodedata.normalize("NFKC", token) not in revised_normalized
        ]
        if not missing:
            continue
        if _correction_overlaps(assertion, corrections):
            continue
        violations.append(f"PROTECTED_ASSERTION_DROPPED:{assertion.assertion_id}")
    return violations


def _number_authorized(number: str, corrections: list[str]) -> bool:
    return any(number in correction for correction in corrections)


def _metadata_role_violation(original: str, candidate: str) -> bool:
    original_lines = [line.strip() for line in original.splitlines() if line.strip()]
    candidate_lines = [line.strip() for line in candidate.splitlines() if line.strip()]
    if not original_lines or not candidate_lines:
        return True
    # Metadata may be normalized, but it may not gain a new argumentative line
    # or attach claims/citations to names, reviewers, codes or dates.
    if _CITATION_RE.search(candidate):
        return True
    original_labels: dict[str, tuple[str, str]] = {}
    for line in original_lines:
        if re.match(r"^#{1,6}\s+", line):
            continue
        if "：" in line or ":" in line:
            label, value = re.split(r"[：:]", line, maxsplit=1)
            label_norm = normalize_for_comparison(label)
            original_labels[label_norm] = (
                label.strip().lstrip("#").strip(),
                normalize_for_comparison(value),
            )
    candidate_norm = normalize_for_comparison(candidate)
    for label_norm, (label, original_value) in original_labels.items():
        if original_value and original_value not in candidate_norm:
            return True
        semantic_label = label.replace("审 核", "审核")
        if (
            label_norm not in candidate_norm
            and normalize_for_comparison(semantic_label) not in candidate_norm
        ):
            return True
    # Metadata normalization may turn ``字段：值`` into a short sentence, but
    # it may not add another claim-bearing line.
    candidate_non_headings = [
        line for line in candidate_lines if not re.match(r"^#{1,6}\s+", line)
    ]
    original_non_headings = [
        line for line in original_lines if not re.match(r"^#{1,6}\s+", line)
    ]
    if len(candidate_non_headings) > len(original_non_headings) + 1:
        return True
    return False


def _configuration_lock_violation(original: str, candidate: str) -> bool:
    """Lock value/meaning pairs, not merely the set of numeric tokens."""

    duration = re.search(r"标准学制\D{0,6}(\d+(?:\.\d+)?)\s*年", original)
    if duration and not re.search(
        rf"标准学制\D{{0,8}}{re.escape(duration.group(1))}\s*年",
        candidate,
    ):
        return True
    degree = re.search(
        r"授予\D{0,8}((?:工学|理学|文学|管理学|经济学|教育学|法学|医学|农学)?"
        r"(?:学士|硕士|博士)学位)",
        original,
    )
    if degree and degree.group(1) not in candidate:
        return True
    original_values = Counter(
        re.findall(r"(\d+(?:\.\d+)?)\s*(学分|学时|周|个月)", original)
    )
    candidate_values = Counter(
        re.findall(r"(\d+(?:\.\d+)?)\s*(学分|学时|周|个月)", candidate)
    )
    if original_values - candidate_values:
        return True
    for match in re.finditer(
        r"([\u4e00-\u9fffA-Za-z0-9（）()·]{2,30})\s*(必修|选修)",
        original,
    ):
        name = normalize_for_comparison(match.group(1))
        attribute = match.group(2)
        if name and not re.search(
            rf"{re.escape(match.group(1))}\s*{attribute}",
            candidate,
        ):
            return True
    return False


def _critical_semantic_phrases(text: str) -> set[str]:
    phrases: set[str] = set()
    normalized = unicodedata.normalize("NFKC", text or "")
    for literal in _CRITICAL_LITERAL_PHRASES:
        if literal in normalized:
            phrases.add(literal)
    for pattern in _CRITICAL_SEMANTIC_PATTERNS:
        for match in pattern.finditer(normalized):
            value = match.group(1) if match.lastindex else match.group(0)
            value = value.strip()
            if len(normalize_for_comparison(value)) >= 3:
                phrases.add(value)
    return phrases


def _semantic_term_violations(original: str, candidate: str) -> list[str]:
    candidate_norm = unicodedata.normalize("NFKC", candidate or "")
    violations: list[str] = []
    for phrase in sorted(_critical_semantic_phrases(original)):
        if unicodedata.normalize("NFKC", phrase) not in candidate_norm:
            violations.append(f"ORIGINAL_DOMAIN_TERM_DROPPED:{phrase}")
    if "较复杂" in original and "较复杂" not in candidate and "复杂" in candidate:
        violations.append("SEMANTIC_INTENSITY_CHANGED:较复杂")
    return violations


def _formal_style_violations(original: str, candidate: str) -> list[str]:
    violations: list[str] = []
    for punctuation in ("。。", "；；", "，，", "：："):
        if punctuation in candidate and punctuation not in original:
            violations.append(f"DUPLICATE_PUNCTUATION:{punctuation}")
    for marker in _FORMAL_STYLE_FORBIDDEN:
        if marker in candidate and marker not in original:
            violations.append(f"FORMAL_STYLE_VIOLATION:{marker}")
    if _BROKEN_CJK_SPACE_RE.search(candidate) and not _BROKEN_CJK_SPACE_RE.search(original):
        violations.append("BROKEN_CJK_TOKEN_SPACING")
    if (
        re.search(r"(?:这一体现了|这体现了了|该体现了了)", candidate)
        and not re.search(r"(?:这一体现了|这体现了了|该体现了了)", original)
    ):
        violations.append("MALFORMED_DEMONSTRATIVE")
    return violations


def _assertion_statement_type(text: str) -> str:
    plain = _CITATION_RE.sub("", text or "")
    if re.search(r"(?:课程|培养方案|专业).{0,18}(?:已|已经|增加了|设置了|纳入了|开设了|完成了)", plain):
        return "IMPLEMENTED_STATE"
    if any(marker in plain for marker in ("建议", "可考虑", "可评估", "宜", "应增加", "应纳入", "需要增加")):
        return "RECOMMENDATION"
    return "DESCRIPTIVE"


def _deterministic_change_substantive(
    original: str,
    candidate: str,
    change_type: str | None,
) -> bool:
    """Classify only auditable structural recovery as substantive.

    A deterministic candidate is not substantive merely because it added
    ``包括``/``本表用于`` or replaced semicolons with periods.  To count
    toward the production coverage KPI it must create a visible hierarchy,
    reorganise several factual units, or materially repair a dense sentence.
    """

    if change_type in _DETERMINISTIC_MINOR_CHANGE_TYPES or not change_type:
        return False
    if change_type not in _DETERMINISTIC_CHANGE_TYPES:
        return False
    if change_type == "INTERNAL_CALCULATION_CORRECTION":
        original_numbers = _numbers(original)
        candidate_numbers = _numbers(candidate)
        return (
            original_numbers != candidate_numbers
            and len(original_numbers) == len(candidate_numbers)
        )
    if normalize_for_comparison(original) == normalize_for_comparison(candidate):
        # Lexically identical text may still be a meaningful structural edit,
        # but only when multiple factual units become separately addressable.
        added_lines = max(0, len(candidate.splitlines()) - len(original.splitlines()))
        added_list_units = max(
            0,
            len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)、])\s+", candidate))
            - len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)、])\s+", original)),
        )
        if change_type in {
            "COURSE_FIELD_STRUCTURAL_REWRITE",
            "NARRATIVE_REQUIREMENT_RESTRUCTURE",
            "NUMBERED_SECTION_STRUCTURAL_REWRITE",
            "PRACTICE_SECTION_STRUCTURAL_REWRITE",
            "DENSE_CLAUSE_RESTRUCTURE",
        }:
            return added_lines >= 2 and added_list_units >= 2
        if change_type == "TABLE_SUMMARY_STRUCTURAL_REWRITE":
            return _table_lines(original) == _table_lines(candidate) and added_lines >= 2
        if change_type == "TABLE_NOTE_STRUCTURAL_REWRITE":
            return (
                _table_lines(original) == _table_lines(candidate)
                and added_lines >= 1
                and added_list_units >= 2
            )
        if change_type == "TABLE_CELL_HIERARCHY_REWRITE":
            labels = ("素质目标：", "知识目标：", "通用基础能力：", "专业核心能力：")
            return (
                len(_table_lines(original)) == len(_table_lines(candidate))
                and original.count("<br>") == candidate.count("<br>")
                and sum(f"**{label}**" in candidate for label in labels) >= 3
            )
        if change_type == "LONG_SENTENCE_RESTRUCTURE":
            return (
                len(normalize_for_comparison(original)) >= 180
                and candidate.count("。") >= original.count("。") + 2
            )
        return False

    changed = _changed_character_count(
        normalize_for_comparison(original), normalize_for_comparison(candidate)
    )
    ratio = SequenceMatcher(
        None,
        normalize_for_comparison(original),
        normalize_for_comparison(candidate),
        autojunk=False,
    ).ratio()
    added_lines = max(0, len(candidate.splitlines()) - len(original.splitlines()))
    added_list_units = max(
        0,
        len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)、])\s+", candidate))
        - len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)、])\s+", original)),
    )

    if change_type == "SHORT_ADMIN_NORMALIZATION":
        return _known_short_form_rewrite(original, candidate)
    if change_type == "LONG_SENTENCE_RESTRUCTURE":
        return (
            len(normalize_for_comparison(original)) >= 160
            and candidate.count("。") >= original.count("。") + 2
            and (changed >= 8 or ratio <= 0.97)
        )
    if change_type == "DENSE_CLAUSE_RESTRUCTURE":
        return (
            len(normalize_for_comparison(original)) >= 100
            and added_lines >= 2
            and added_list_units >= 2
        )
    if change_type == "COURSE_FIELD_STRUCTURAL_REWRITE":
        return (
            _field_labels(original) == _field_labels(candidate)
            and added_lines >= 3
            and added_list_units >= 3
        )
    if change_type == "NARRATIVE_REQUIREMENT_RESTRUCTURE":
        return added_lines >= 2 and added_list_units >= 2
    if change_type == "NUMBERED_SECTION_STRUCTURAL_REWRITE":
        return added_lines >= 2 and (added_list_units >= 2 or changed >= 8)
    if change_type == "PRACTICE_SECTION_STRUCTURAL_REWRITE":
        return added_lines >= 3 and changed >= 8
    if change_type == "TABLE_SUMMARY_STRUCTURAL_REWRITE":
        return (
            _table_lines(original) == _table_lines(candidate)
            and added_lines >= 2
            and added_list_units >= 2
        )
    if change_type == "COURSE_SETTING_STRUCTURAL_REWRITE":
        return added_lines >= 3 and added_list_units >= 2
    if change_type in {
        "ENTITY_LIST_STRUCTURAL_REWRITE",
        "ADMISSION_REQUIREMENT_STRUCTURAL_REWRITE",
        "PROGRAM_DURATION_DEGREE_STRUCTURAL_REWRITE",
    }:
        return added_lines >= 2 and added_list_units >= 2
    if change_type == "TABLE_NOTE_STRUCTURAL_REWRITE":
        return (
            _table_lines(original) == _table_lines(candidate)
            and added_lines >= 1
            and added_list_units >= 2
        )
    if change_type == "TABLE_CELL_HIERARCHY_REWRITE":
        labels = ("素质目标：", "知识目标：", "通用基础能力：", "专业核心能力：")
        emphasized = sum(
            f"**{label}**" in candidate and label in original for label in labels
        )
        return (
            _table_lines(original) != []
            and len(_table_lines(original)) == len(_table_lines(candidate))
            and original.count("<br>") == candidate.count("<br>")
            and emphasized >= 3
        )
    return False


def _certainty_escalated(original: str, candidate: str) -> bool:
    original_plain = _CITATION_RE.sub("", original)
    candidate_plain = _CITATION_RE.sub("", candidate)
    new_universal = any(
        marker in candidate_plain and marker not in original_plain
        for marker in ("所有", "全部", "均已", "均达到", "全面实现", "已经实现", "已达到")
    )
    new_authority = any(
        marker in candidate_plain and marker not in original_plain
        for marker in ("官方要求", "明确规定", "权威认证", "最新行业标准", "必须")
    )
    new_achieved_state = any(
        marker in candidate_plain and marker not in original_plain
        for marker in _ACHIEVED_EFFECT_MARKERS
    )
    return new_universal or new_authority or new_achieved_state


def _claim_overlap(assertion: str, target: str) -> float:
    a = _semantic_bigrams(_CITATION_RE.sub("", assertion))
    b = _semantic_bigrams(target)
    if not a or not b:
        return 0.0
    return len(a & b) / max(1, min(len(a), len(b)))


def _source_closed_cautious_assertion_allowed(
    assertion: str,
    *,
    original: str,
    claim_evidence_map: dict[str, dict[str, object]] | None,
) -> bool:
    """Allow only source-closed limitation of an INCONCLUSIVE claim.

    A cautious rewrite may lower certainty or mark a claim for verification
    without inventing external facts.  It is not an editorial rewrite and does
    not require a citation when it remains inside the exact source paragraph.
    New numbers, entities, document titles, technical terms, implementation
    states or curriculum recommendations remain forbidden.
    """

    plain = _CITATION_RE.sub("", assertion or "").strip()
    if not plain or not claim_evidence_map:
        return False

    original_plain = _CITATION_RE.sub("", original or "")
    if set(_numbers(plain)) - set(_numbers(original_plain)):
        return False
    if _claim_entities(plain) - _claim_entities(original_plain):
        return False
    if _document_titles(plain) - _document_titles(original_plain):
        return False
    if _technical_terms(plain) - _technical_terms(original_plain):
        return False
    if _certainty_escalated(original_plain, plain):
        return False
    if any(
        marker in plain and marker not in original_plain
        for marker in _RECOMMENDATION_INTENT_MARKERS
    ):
        return False
    if bool(
        re.search(
            r"(?:课程|培养方案|专业).{0,24}(?:已|已经|增加了|设置了|纳入了|开设了|完成了)",
            plain,
        )
    ) and not bool(
        re.search(
            r"(?:课程|培养方案|专业).{0,24}(?:已|已经|增加了|设置了|纳入了|开设了|完成了)",
            original_plain,
        )
    ):
        return False

    original_assertions = _split_assertions(original_plain)
    original_norm = normalize_for_comparison(original_plain)
    for row in claim_evidence_map.values():
        verdict = str(row.get("effective_verdict") or "").upper()
        if verdict != "INCONCLUSIVE":
            continue
        target = str(row.get("target_text") or "").strip()
        if not target:
            continue
        target_norm = normalize_for_comparison(target)
        if not target_norm or target_norm not in original_norm:
            continue
        if (
            _claim_overlap(plain, target) >= 0.20
            or _assertion_grounding_score(plain, original_assertions) >= 0.34
        ):
            return True
    return False


def _recommendation_evidence_compatible(
    assertion: str,
    target: str,
    source: Source,
) -> bool:
    """Require evidence about education/curriculum, not merely the technology.

    A technical article that explains Istio or microservices is topical
    background.  It does not by itself justify a curriculum recommendation.
    Recommendation evidence must explicitly discuss teaching, curriculum,
    programme standards, competency requirements, talent demand or a concrete
    educational gap, and must express a need/recommendation/requirement rather
    than only describing the technology.
    """

    assertion_plain = _CITATION_RE.sub("", assertion or "")
    target_plain = _CITATION_RE.sub("", target or "")
    source_text = _source_text(source)
    educational_claim = any(
        marker in assertion_plain or marker in target_plain
        for marker in _EDUCATION_SCOPE_MARKERS
    )
    if not educational_claim:
        return True
    has_education_scope = any(marker in source_text for marker in _EDUCATION_SCOPE_MARKERS)
    has_recommendation_basis = any(
        marker in source_text for marker in _RECOMMENDATION_SUPPORT_MARKERS
    )
    if not (has_education_scope and has_recommendation_basis):
        return False

    # Public commercial course promotion is not sufficient to prescribe a
    # university curriculum unless the cited passage itself states an
    # educational standard/requirement or a documented competency gap.
    commercial_markers = ("培训", "招生", "就业薪资", "课程体系全解读", "报名")
    standard_markers = (
        "教育部", "专业标准", "课程标准", "行业标准", "职业标准",
        "岗位能力", "岗位需求", "人才需求", "能力要求", "能力缺口",
        "培养标准", "教学要求", "调研报告",
    )
    if not any(marker in source_text for marker in standard_markers):
        return False
    if source.kind.value == "network" and any(
        marker in source_text for marker in commercial_markers
    ):
        return False
    return True


def _citation_allowed_for_assertion(
    assertion: str,
    source_id: str,
    claim_evidence_map: dict[str, dict[str, object]],
    source_by_id: dict[str, Source] | None = None,
) -> bool:
    assertion_type = _assertion_statement_type(assertion)
    source = (source_by_id or {}).get(source_id)
    for row in claim_evidence_map.values():
        allowed = {str(value) for value in row.get("allowed_citation_ids", [])}
        if source_id not in allowed:
            continue
        target = str(row.get("target_text") or "").strip()
        verdict = str(row.get("effective_verdict") or "").upper()
        if verdict not in {"SUPPORTED", "REFUTED", "CONFLICT", "INCONCLUSIVE"}:
            continue
        judgment_mode = str(row.get("judgment_mode") or "").upper()
        evidence_role = str(row.get("evidence_role") or "").upper()
        rationale_sufficient = bool(row.get("rationale_sufficient", False))
        rationale_mode = (
            judgment_mode == "RECOMMENDATION_RATIONALE"
            or evidence_role == "RATIONALE_SUPPORT"
        )
        if rationale_mode:
            if assertion_type == "IMPLEMENTED_STATE":
                continue
            if assertion_type != "RECOMMENDATION":
                continue
            # For a fully SUPPORTED recommendation the aggregate rationale flag
            # remains mandatory.  An INCONCLUSIVE task may nevertheless use one
            # admitted RATIONALE_SUPPORT quote to justify a scoped "可考虑/建议
            # 评估" sentence; it must not be rewritten as an implemented state.
            if verdict != "INCONCLUSIVE" and not rationale_sufficient:
                continue
            if source is None or not _recommendation_evidence_compatible(
                assertion, target, source
            ):
                continue
        if target and (
            normalize_for_comparison(target) in normalize_for_comparison(assertion)
            or normalize_for_comparison(assertion) in normalize_for_comparison(target)
            or _claim_overlap(assertion, target) >= 0.34
        ):
            return True
    return False


def _quality_grade(
    original: str,
    candidate: str,
    *,
    substantive: bool,
    validated_external_assertion: bool,
    deterministic_change_type: str | None = None,
) -> str:
    if deterministic_change_type in _DETERMINISTIC_MINOR_CHANGE_TYPES:
        return "EDITORIAL_MINOR"
    if deterministic_change_type in _DETERMINISTIC_CHANGE_TYPES:
        return (
            "SUBSTANTIVE"
            if _deterministic_change_substantive(
                original, candidate, deterministic_change_type
            )
            else "EDITORIAL_MINOR"
        )
    if not substantive:
        return "NO_OP"
    if validated_external_assertion:
        return "SUBSTANTIVE"

    original_core = normalize_for_comparison(original)
    revised_core = normalize_for_comparison(candidate)
    ratio = SequenceMatcher(None, original_core, revised_core, autojunk=False).ratio()
    changed = _changed_character_count(original_core, revised_core)
    lexical_changed = _changed_character_count(
        normalize_for_comparison(_strip_trivial_editorial_changes(original)),
        normalize_for_comparison(_strip_trivial_editorial_changes(candidate)),
    )
    added_lines = max(0, len(candidate.splitlines()) - len(original.splitlines()))
    added_list_units = max(
        0,
        len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)、])\s+", candidate))
        - len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)、])\s+", original)),
    )
    # A visible multi-unit hierarchy is substantive even when every lexical
    # token is preserved.  A single line wrap or punctuation swap is not.
    if added_lines >= 2 and added_list_units >= 2:
        return "SUBSTANTIVE"
    if ratio > 0.965 and lexical_changed < max(16, len(original_core) * 0.035):
        return "EDITORIAL_MINOR"
    if changed < 14 and ratio > 0.93:
        return "EDITORIAL_MINOR"
    return "SUBSTANTIVE"


def quality_review(
    original: str,
    revised: str,
    *,
    mode: RewriteMode,
    sources: list[Source],
    protected_assertions: list[ProtectedAssertion],
    authorized_corrections: list[str] | None = None,
    paragraph_role: ParagraphRole = ParagraphRole.UNKNOWN,
    certainty_level: RewriteCertainty = RewriteCertainty.LOW,
    claim_evidence_map: dict[str, dict[str, object]] | None = None,
    source_closed_cautious: bool | None = None,
    deterministic_change_type: str | None = None,
    epistemic_operation: str | None = None,
    epistemic_target: str = "",
    epistemic_replacement: str = "",
    claim_type: ClaimType = ClaimType.DESCRIPTIVE_CONTENT,
    rewrite_policy: RewritePolicy = RewritePolicy.NO_OP,
) -> RewriteQualityResult:
    """Validate substantive change, protected facts and Citation entailment."""

    candidate = (revised or "").strip()
    corrections = list(authorized_corrections or [])
    if not candidate:
        return RewriteQualityResult(
            valid=False,
            substantive=False,
            text="",
            violations=["REWRITE_LLM_EMPTY_OUTPUT"],
        )
    effective_original = _strip_trivial_editorial_changes(original)
    effective_candidate = _strip_trivial_editorial_changes(candidate)
    exact_semantic_action_has_value = bool(
        str(epistemic_operation or "").upper() == "SEMANTIC_LOCKED_REWRITE"
        and epistemic_target
        and epistemic_replacement
        and _semantic_locked_action_has_value(
            epistemic_target,
            epistemic_replacement,
            rewrite_policy,
        )
    )
    if (
        normalize_for_comparison(effective_original)
        == normalize_for_comparison(effective_candidate)
        and not exact_semantic_action_has_value
    ):
        early_violations = [
            "NO_OP_REWRITE",
            *_formal_style_violations(original, candidate),
        ]
        return RewriteQualityResult(
            valid=False,
            substantive=False,
            text=candidate,
            violations=list(dict.fromkeys(early_violations)),
        )

    violations = _protected_violations(
        candidate,
        protected_assertions,
        authorized_corrections=corrections,
    )
    role = (
        paragraph_role
        if paragraph_role is not ParagraphRole.UNKNOWN
        else classify_paragraph_role(original)
    )
    if role is ParagraphRole.METADATA and _metadata_role_violation(original, candidate):
        violations.append("PARAGRAPH_ROLE_MISMATCH:METADATA")
    if role in {ParagraphRole.TABLE, ParagraphRole.GRADUATION_REQUIREMENT}:
        violations.extend(_table_structure_violations(original, candidate))
    if role is ParagraphRole.COURSE_DESCRIPTION:
        violations.extend(_course_structure_violations(original, candidate))
    if certainty_level in {
        RewriteCertainty.LOW,
        RewriteCertainty.EDITORIAL,
    } and _certainty_escalated(original, candidate):
        violations.append("CERTAINTY_ESCALATION")
    # Numeric facts are protected in every mode.  A genuine correction may
    # change only numbers that overlap an explicitly refuted forward target.
    for number in _numbers(original):
        if number not in candidate and not _number_authorized(number, corrections):
            violations.append(f"ORIGINAL_NUMERIC_FACT_DROPPED:{number}")
    for term in _missing_technical_terms(
        original,
        candidate,
        authorized_corrections=corrections,
    ):
        violations.append(f"ORIGINAL_TECHNICAL_TERM_DROPPED:{term}")
    violations.extend(_semantic_term_violations(original, candidate))
    violations.extend(_formal_style_violations(original, candidate))
    consistency = check_paragraph_consistency(original, candidate)
    if consistency.modality_conflicts:
        violations.append("PARAGRAPH_MODALITY_CONFLICT")
    if consistency.numeric_conflicts:
        violations.append("PARAGRAPH_NUMERIC_CONFLICT")
    if consistency.semantic_conflicts:
        violations.append("PARAGRAPH_SEMANTIC_CONFLICT")
    if consistency.grammar_punctuation_errors:
        violations.append("GRAMMAR_PUNCTUATION_ERROR")
    if _introduced_duplicate_content(original, candidate):
        violations.append("REWRITE_DUPLICATED_CONTENT")

    if rewrite_policy is RewritePolicy.PRESERVE_NORMATIVE_STRENGTH:
        missing_normative = [
            marker
            for marker in _NORMATIVE_STRENGTH_MARKERS
            if marker in original and marker not in candidate
        ]
        introduced_weakening = [
            marker
            for marker in _NORMATIVE_WEAKENING_MARKERS
            if marker in candidate and marker not in original
        ]
        if missing_normative or introduced_weakening:
            violations.append("NORMATIVE_STRENGTH_WEAKENED")
    if rewrite_policy is RewritePolicy.CAUTIOUS_COMPLIANCE_REWRITE:
        strengthened_compliance = (
            "对接" in original
            and any(marker in candidate for marker in ("符合", "满足", "匹配"))
            and not any(marker in original for marker in ("符合", "满足", "匹配"))
        ) or any(
            marker in candidate and marker not in original
            for marker in ("完全符合", "严格符合", "全面满足", "逐项符合")
        )
        if strengthened_compliance:
            violations.append("COMPLIANCE_CLAIM_STRENGTHENED")
    if rewrite_policy is RewritePolicy.PRESERVE_CONFIGURATION:
        forbidden_configuration = [
            marker
            for marker in _CONFIGURATION_FORBIDDEN_ADDITIONS
            if marker in candidate and marker not in original
        ]
        if forbidden_configuration or _configuration_lock_violation(
            original, candidate
        ):
            violations.append("CONFIGURATION_VALUE_CHANGED")
    if rewrite_policy is RewritePolicy.PRESERVE_FORM_FIELD:
        missing_fields = [
            marker
            for marker in _FORM_FIELD_MARKERS
            if marker in original and marker not in candidate
        ]
        if missing_fields or (
            "待核验" in candidate and "待核验" not in original
        ):
            violations.append("FORM_FIELD_CHANGED")
    if rewrite_policy is RewritePolicy.PRESERVE_METADATA:
        if _metadata_role_violation(original, candidate):
            violations.append("METADATA_CHANGED")

    source_by_id = {source.source_id: source for source in sources}
    used = set(_CITATION_RE.findall(candidate))
    unknown = used - set(source_by_id)
    if unknown:
        violations.append("REWRITE_FORGED_CITATION")

    # ``_added_assertions`` is intentionally permissive for paraphrases.  The
    # novelty detector is the hard semantic-closure gate used below.
    deterministic_fact_closed = bool(
        deterministic_change_type
        and deterministic_change_type
        in (_DETERMINISTIC_CHANGE_TYPES | _DETERMINISTIC_MINOR_CHANGE_TYPES)
    )
    added = [] if deterministic_fact_closed else _added_assertions(original, candidate)
    novel = [] if deterministic_fact_closed else _novel_assertions(original, candidate)
    assertion_map: dict[str, list[str]] = {}
    editorial = mode is RewriteMode.EDITORIAL_REWRITE
    # Related/background citations do not authorise external assertions and
    # must not disable the source-closed INCONCLUSIVE quality path.
    source_closed_cautious = (
        bool(source_closed_cautious)
        if source_closed_cautious is not None
        else mode is RewriteMode.CAUTIOUS_REWRITE and not sources
    )

    # Validate every cited assertion, including unchanged original text with a
    # newly appended marker.  This closes the loophole where an external policy
    # or another school's result was attached to a current-programme fact.
    for assertion in _split_assertions(candidate):
        cited = list(dict.fromkeys(_CITATION_RE.findall(assertion)))
        if not cited:
            continue
        if editorial:
            violations.append("EDITORIAL_REWRITE_ASSERTION_ADDED")
        for source_id in cited:
            source = source_by_id.get(source_id)
            if source is None:
                continue
            if not _citation_semantically_supports(assertion, source):
                violations.append(f"CITATION_CLAIM_MISMATCH:{source_id}")
            if claim_evidence_map and not _citation_allowed_for_assertion(
                assertion, source_id, claim_evidence_map, source_by_id
            ):
                violations.append(f"CITATION_NOT_BOUND_TO_CLAIM:{source_id}")

    for assertion in added:
        cited = list(dict.fromkeys(_CITATION_RE.findall(assertion)))
        plain_assertion = _CITATION_RE.sub("", assertion)
        if source_closed_cautious and _source_closed_cautious_assertion_allowed(
            assertion,
            original=original,
            claim_evidence_map=claim_evidence_map,
        ):
            continue
        claim_orgs = _claim_entities(plain_assertion)
        new_orgs = claim_orgs - _claim_entities(original)
        new_titles = _document_titles(plain_assertion) - _document_titles(original)
        new_numbers = set(_numbers(plain_assertion)) - set(_numbers(original))
        hard_external = (
            bool(new_numbers)
            or bool(new_orgs)
            or bool(new_titles)
            or bool(cited)
        )
        soft_external = (
            any(marker in plain_assertion for marker in _NORMATIVE_MARKERS)
            or any(
                marker in plain_assertion and marker not in original
                for marker in _EXTERNAL_MARKERS
            )
        )
        # Editorial paraphrases may legitimately replace an imperative with a
        # synonymous modal (e.g. "全部执行" → "均需遵循").  Semantic novelty
        # is handled separately below, so soft markers alone are not enough to
        # reject an otherwise grounded editorial sentence.
        external = hard_external or (soft_external and not editorial)
        if editorial:
            if external:
                violations.append("EDITORIAL_REWRITE_ASSERTION_ADDED")
            continue
        if not external:
            continue
        if not cited:
            violations.append("EXTERNAL_ASSERTION_WITHOUT_CITATION")
            continue
        assertion_map[assertion] = cited

    # Semantic closure is stricter than marker-based external-fact detection.
    # A new teacher/base/technology/benefit statement is still a new assertion
    # even when it contains no number, named organisation or policy keyword,
    # and even when it is softened with "可能/可考虑/尚待论证".
    for assertion in novel:
        cited = list(dict.fromkeys(_CITATION_RE.findall(assertion)))
        excerpt = _violation_excerpt(assertion)
        if source_closed_cautious and _source_closed_cautious_assertion_allowed(
            assertion,
            original=original,
            claim_evidence_map=claim_evidence_map,
        ):
            continue
        if editorial:
            violations.append(f"EDITORIAL_NOVEL_ASSERTION:{excerpt}")
            continue
        if not cited:
            violations.append(f"NOVEL_ASSERTION_WITHOUT_CITATION:{excerpt}")
            continue
        for source_id in cited:
            source = source_by_id.get(source_id)
            if source is None:
                continue
            if not _citation_semantically_supports(assertion, source):
                violations.append(f"CITATION_CLAIM_MISMATCH:{source_id}")
            if claim_evidence_map and not _citation_allowed_for_assertion(
                assertion, source_id, claim_evidence_map, source_by_id
            ):
                violations.append(f"CITATION_NOT_BOUND_TO_CLAIM:{source_id}")
        if cited:
            assertion_map.setdefault(assertion, cited)

    epistemic_shift = detect_epistemic_shift(
        epistemic_target,
        epistemic_replacement,
        epistemic_operation,
    )
    operation_name = str(epistemic_operation or "").upper()
    if epistemic_target and epistemic_replacement:
        violations.extend(
            _policy_action_violations(
                epistemic_target,
                epistemic_replacement,
                rewrite_policy,
            )
        )
    force_epistemic_substantive = (
        source_closed_cautious
        and epistemic_shift.detected
        and operation_name != "SEMANTIC_LOCKED_REWRITE"
    )
    # The Action Executor intentionally edits one exact target inside a much
    # larger paragraph.  Measuring only whole-paragraph similarity made valid
    # local semantic-lock rewrites look insignificant.  Promote the result only
    # when the replacement is itself substantive relative to that exact target;
    # degree-word and punctuation-only edits remain rejected.
    force_semantic_action_substantive = (
        operation_name == "SEMANTIC_LOCKED_REWRITE"
        and epistemic_shift.detected
        and (
            len(normalize_for_comparison(original)) < 120
            or len(normalize_for_comparison(epistemic_target))
            / max(1, len(normalize_for_comparison(original)))
            >= 0.20
        )
        and _semantic_locked_action_has_value(
            epistemic_target,
            epistemic_replacement,
            rewrite_policy,
        )
    )
    if (
        operation_name == "SEMANTIC_LOCKED_REWRITE"
        and epistemic_shift.detected
        and not force_semantic_action_substantive
    ):
        violations.append("LOW_VALUE_SEMANTIC_LOCKED_REWRITE")
    if epistemic_shift.only_degree_word_change:
        violations.append("ONLY_DEGREE_WORD_CHANGE")

    # A source-closed INCONCLUSIVE edit is substantive when it visibly changes
    # the claim's epistemic status. Similarity remains useful for ordinary
    # paraphrases, but must not erase a valid local scope/goal/condition shift.
    if force_epistemic_substantive:
        intentional_markers = {
            marker
            for marker in _ABSOLUTE_OR_ACHIEVEMENT_MARKERS
            if marker in epistemic_target and marker not in epistemic_replacement
        }
        violations = [
            violation
            for violation in violations
            if not (
                violation.startswith("ORIGINAL_DOMAIN_TERM_DROPPED:")
                and any(
                    marker in violation.split(":", 1)[1]
                    for marker in intentional_markers
                )
            )
        ]

    preliminary_substantive = _substantive_change(
        original,
        candidate,
        mode=mode,
        validated_external_assertion=bool(assertion_map) and not violations,
    )
    grade = _quality_grade(
        original,
        candidate,
        substantive=preliminary_substantive,
        validated_external_assertion=bool(assertion_map) and not violations,
        deterministic_change_type=deterministic_change_type,
    )
    if force_epistemic_substantive or force_semantic_action_substantive:
        grade = "SUBSTANTIVE"
        violations = [
            violation
            for violation in violations
            if violation not in {"INSUBSTANTIVE_REWRITE", "EDITORIAL_MINOR_ONLY"}
        ]
    substantive = grade == "SUBSTANTIVE"
    if grade == "NO_OP":
        violations.append("INSUBSTANTIVE_REWRITE")
    elif grade == "EDITORIAL_MINOR":
        violations.append("EDITORIAL_MINOR_ONLY")

    return RewriteQualityResult(
        valid=not violations,
        substantive=substantive,
        text=candidate,
        violations=list(dict.fromkeys(violations)),
        assertions_added=[] if editorial else list(assertion_map),
        assertion_citation_map=assertion_map,
        quality_grade=grade,
        epistemic_shift_detected=epistemic_shift.detected,
        only_degree_word_change=epistemic_shift.only_degree_word_change,
    )



def sanitize_editorial_candidate(original: str, revised: str) -> str:
    """Remove unsupported semantic additions from an editorial candidate.

    This is a conservative recovery step, not a generator.  It deletes only
    assertions that the same semantic-closure detector identifies as absent
    from the original, then lets :func:`quality_review` validate the remaining
    text again.  It never repairs table/course structure or manufactures a
    replacement assertion.
    """

    candidate = (revised or "").strip()
    if not candidate:
        return ""
    novel = _novel_assertions(original, candidate)
    if not novel and not _CITATION_RE.search(candidate):
        return candidate
    for assertion in novel:
        candidate = candidate.replace(assertion, "")
    # Editorial output cannot retain an orphaned citation marker.
    candidate = _CITATION_RE.sub("", candidate)
    cleaned_lines: list[str] = []
    previous_blank = False
    for line in candidate.splitlines():
        stripped_right = line.rstrip()
        blank = not stripped_right.strip()
        if blank and previous_blank:
            continue
        cleaned_lines.append(stripped_right)
        previous_blank = blank
    return "\n".join(cleaned_lines).strip()

def _join_chinese_items(items: list[str]) -> str:
    values = [value.strip().strip("。") for value in items if value.strip()]
    if len(values) <= 1:
        return "".join(values)
    if len(values) == 2:
        return f"{values[0]}和{values[1]}"
    return "、".join(values[:-1]) + f"和{values[-1]}"


def _formal_grammar_normalize(line: str) -> str:
    replacements = (
        ("有关实习和工程实践基础上", "有关实习和工程实践的基础上"),
        ("知识、能力、素质", "知识、能力和素质"),
        ("岗位(群)需要的", "岗位（群）所需的"),
        ("岗位（群）需要的", "岗位（群）所需的"),
        ("社会责任感、社会使命感", "社会责任感和社会使命感"),
        ("努力为社会主义现代化建设贡献自己的力量", "为社会主义现代化建设贡献力量"),
        ("所必需的", "所需的"),
        ("具有能够解决", "具备解决"),
        ("可以使用适宜的方法学会并使用", "能够采用适宜方法学习并运用"),
        ("能够积极、主动学习", "能够积极主动地学习"),
        ("进行合理分析", "开展合理分析"),
        ("国家/省级", "国家或省级"),
        ("专业课双师比例80%", "专业课双师比例为80%"),
        ("生均教学设备价值2.48万元", "生均教学设备价值为2.48万元"),
        ("专业资源库总量12000条", "专业资源库总量为12000条"),
        ("分析学情、教学数据持续优化", "分析学情和教学数据，持续优化"),
        ("收集岗位能力需求反向调整", "收集岗位能力需求，并据此反向调整"),
        ("并且", "并"),
    )
    value = line
    for old, new in replacements:
        value = value.replace(old, new)
    return value


def _split_field_items(payload: str) -> list[str]:
    """Split a compact field payload without changing any item text."""

    return [
        value.strip().rstrip("。")
        for value in re.split(r"[、，,]", payload or "")
        if value.strip().rstrip("。")
    ]


def _split_task_units(payload: str) -> list[str]:
    """Split a task field without detaching a modifier from its item list."""

    text = (payload or "").strip().rstrip("。")
    comma_units = [value.strip() for value in re.split(r"[，,]", text) if value.strip()]
    # A comma often separates a complete activity from a following enumerated
    # module group, for example ``生产线系统开发，表单、库存、质检模块实现``.
    # Keep the internal ``、`` group intact in that case.
    if len(comma_units) == 2 and "、" in comma_units[1]:
        return comma_units
    return _split_field_items(text)


def _balanced_item_groups(items: list[str], *, group_count: int = 2) -> list[list[str]]:
    if not items:
        return []
    group_count = max(1, min(group_count, len(items)))
    base, remainder = divmod(len(items), group_count)
    groups: list[list[str]] = []
    cursor = 0
    for index in range(group_count):
        size = base + (1 if index < remainder else 0)
        groups.append(items[cursor : cursor + size])
        cursor += size
    return [group for group in groups if group]


def _bulletise_clauses(clauses: list[str], *, indent: str = "") -> list[str]:
    values = [value.strip().rstrip("。；") for value in clauses if value.strip()]
    return [f"{indent}- {value}{'；' if index < len(values) - 1 else '。'}" for index, value in enumerate(values)]


def deterministic_editorial_rewrite(original: str) -> DeterministicRewrite:
    """Generate a fact-closed structural rewrite without an LLM.

    Production recovery is intentionally structural rather than cosmetic.
    It may expose an existing hierarchy, split a dense requirement into
    auditable units, or separate a course field into task/content/ability
    units.  It never adds a technology, number, recommendation, effect or
    Citation, and appendix label padding is classified as minor elsewhere.
    """

    trailing_newline = "\n" if original.endswith("\n") else ""
    lines = original.rstrip().splitlines()
    role = classify_paragraph_role(original)
    non_heading = [
        (index, line.strip())
        for index, line in enumerate(lines)
        if line.strip() and not line.lstrip().startswith("#")
    ]

    # A plain list of partner organisations can be made auditable without
    # inventing a category or changing any entity name.
    if any("合作龙头企业及学院" in line for line in lines if line.lstrip().startswith("#")):
        if len(non_heading) == 1:
            body_index, body = non_heading[0]
            entities = [value.strip() for value in body.rstrip("。").split("、") if value.strip()]
            if len(entities) >= 4:
                lines[body_index : body_index + 1] = [
                    "相关单位如下：",
                    *[f"{idx}. {value}{'；' if idx < len(entities) else '。'}" for idx, value in enumerate(entities, start=1)],
                ]
                return DeterministicRewrite(
                    "\n".join(lines) + trailing_newline,
                    "ENTITY_LIST_STRUCTURAL_REWRITE",
                )

    # Admission alternatives are an explicit OR condition.  Expose each
    # original alternative separately and preserve the logical relation.
    if any("入学要求" in line for line in lines if line.lstrip().startswith("#")):
        if len(non_heading) == 1:
            body_index, body = non_heading[0]
            if all(value in body for value in ("普通高级中学毕业", "中等职业学校毕业", "同等学力")):
                lines[body_index : body_index + 1] = [
                    "入学申请者应符合以下条件之一：",
                    "1. 普通高级中学毕业；",
                    "2. 中等职业学校毕业；",
                    "3. 具备同等学力。",
                ]
                return DeterministicRewrite(
                    "\n".join(lines) + trailing_newline,
                    "ADMISSION_REQUIREMENT_STRUCTURAL_REWRITE",
                )

    # Programme duration and degree are independent requirements, not one
    # compressed sentence.
    if any("学制学位" in line for line in lines if line.lstrip().startswith("#")):
        if len(non_heading) == 1:
            body_index, body = non_heading[0]
            match = re.fullmatch(r"标准学制\s*(\d+(?:\.\d+)?)年[，,]\s*授予(.+?学位)[。.]?", body)
            if match:
                years, degree = match.groups()
                lines[body_index : body_index + 1] = [
                    "本专业的学制与学位要求如下：",
                    f"1. 标准学制：{years}年；",
                    f"2. 授予学位：{degree}。",
                ]
                return DeterministicRewrite(
                    "\n".join(lines) + trailing_newline,
                    "PROGRAM_DURATION_DEGREE_STRUCTURAL_REWRITE",
                )

    # Preserve every table row byte-for-byte while converting explanatory
    # notes below the table into separately auditable items.
    table_indexes = [idx for idx, raw in enumerate(lines) if raw.lstrip().startswith("|")]
    if table_indexes:
        for index, raw in enumerate(lines):
            stripped = raw.strip()
            if not stripped.startswith("注：") or "(1)" not in stripped:
                continue
            note_rows = [stripped]
            cursor = index + 1
            while cursor < len(lines) and re.match(r"^\s*\(\d+\)", lines[cursor]):
                note_rows.append(lines[cursor].strip())
                cursor += 1
            payload = "\n".join(note_rows)
            first = re.search(r"\(1\)\s*(.+?)(?=\n\(2\)|$)", payload, flags=re.S)
            second = re.search(r"\(2\)\s*(.+)$", payload, flags=re.S)
            if first and second:
                replacement = [
                    "注：",
                    f"1. {first.group(1).strip().rstrip('。')}；",
                    f"2. {second.group(1).strip().rstrip('。')}。",
                ]
                lines[index:cursor] = replacement
                return DeterministicRewrite(
                    "\n".join(lines) + trailing_newline,
                    "TABLE_NOTE_STRUCTURAL_REWRITE",
                )

        # Some large requirement tables already contain section labels inside
        # one cell.  Emphasising existing labels improves hierarchy while
        # preserving rows, columns, <br> count and every factual token.
        labels = ("素质目标：", "知识目标：", "通用基础能力：", "专业核心能力：")
        present = [label for label in labels if label in original]
        if len(present) >= 3:
            candidate = original
            for label in present:
                candidate = candidate.replace(label, f"**{label}**", 1)
            return DeterministicRewrite(candidate, "TABLE_CELL_HIERARCHY_REWRITE")

    # Exact short administrative templates remain available to the explicit
    # single-paragraph API.  They are never used as generic quota padding.
    if len(non_heading) == 1:
        body_index, body = non_heading[0]
        if re.fullmatch(r"\d{4}级", body):
            lines[body_index] = f"本培养方案适用于{body}学生。"
            return DeterministicRewrite(
                "\n".join(lines) + trailing_newline,
                "SHORT_ADMIN_NORMALIZATION",
            )
        if "普通高级中学毕业" in body and "中等职业学校毕业" in body and "同等学力" in body:
            value = body.replace("普通高级中学毕业", "普通高级中学毕业生")
            value = value.replace("中等职业学校毕业", "中等职业学校毕业生")
            lines[body_index] = f"入学申请者应为{value}。"
            return DeterministicRewrite(
                "\n".join(lines) + trailing_newline,
                "SHORT_ADMIN_NORMALIZATION",
            )

    # Cultivation specification overview: expose the three existing
    # requirements as parallel auditable units without adding any new goal.
    if any("培养规格" in line for line in lines if line.lstrip().startswith("#")):
        for index, raw in enumerate(lines):
            body = raw.strip().rstrip("。")
            if raw.lstrip().startswith("#") or "总体上须达到以下要求" not in body:
                continue
            prefix, _tail = body.split("，总体上须达到以下要求", 1)
            parts = [part.strip() for part in prefix.split("，") if part.strip()]
            if len(parts) >= 4:
                context = "，".join(parts[:2])
                requirements = parts[2:]
                replacement = [
                    f"{context}，总体上须达到以下要求：",
                    *_bulletise_clauses(requirements),
                ]
                lines[index : index + 1] = replacement
                return DeterministicRewrite(
                    "\n".join(lines) + trailing_newline,
                    "NARRATIVE_REQUIREMENT_RESTRUCTURE",
                )

    # Course descriptions: preserve heading, field labels, order and every
    # listed item, but expose task/content/ability units as an auditable list.
    if role is ParagraphRole.COURSE_DESCRIPTION:
        rewritten: list[str] = []
        structural_units = 0
        for raw in lines:
            stripped = raw.strip()
            match = re.match(r"^(典型工作任务|典型任务)[：:](.+)$", stripped)
            if match:
                label, payload = match.groups()
                items = _split_task_units(payload)
                if len(items) >= 2:
                    rewritten.append(f"{label}：")
                    for index, group in enumerate(_balanced_item_groups(items, group_count=2), start=1):
                        suffix = "；" if index == 1 else "。"
                        rewritten.append(f"{index}. {'、'.join(group)}{suffix}")
                    structural_units += 2
                    continue
            match = re.match(r"^教学内容[：:](.+)$", stripped)
            if match:
                sections = [
                    part.strip().rstrip("。")
                    for part in match.group(1).split("；")
                    if part.strip()
                ]
                if len(sections) >= 2:
                    rewritten.append("教学内容：")
                    rewritten.append(f"1. {sections[0]}；")
                    for index, section in enumerate(sections[1:], start=2):
                        suffix = "；" if index < len(sections) else "。"
                        rewritten.append(f"{index}. {section}{suffix}")
                    structural_units += len(sections)
                    continue
                items = _split_field_items(match.group(1))
                if len(items) >= 6:
                    rewritten.append("教学内容：")
                    groups = _balanced_item_groups(items, group_count=2)
                    for index, group in enumerate(groups, start=1):
                        suffix = "；" if index < len(groups) else "。"
                        rewritten.append(f"{index}. {'、'.join(group)}{suffix}")
                    structural_units += len(groups)
                    continue
            rewritten.append(raw)
        if structural_units >= 3:
            return DeterministicRewrite(
                "\n".join(rewritten) + trailing_newline,
                "COURSE_FIELD_STRUCTURAL_REWRITE",
            )

    # Long narrative objectives: split the full comma chain into three formal
    # sentences while preserving every lexical unit and degree qualifier.
    if (
        role is ParagraphRole.NARRATIVE
        and len(non_heading) == 1
        and not any(
            marker in line
            for line in lines
            for marker in ("思政要求", "素质要求")
            if line.lstrip().startswith("#")
        )
    ):
        body_index, body = non_heading[0]
        body_plain = body.rstrip("。")
        if len(body_plain) >= 180 and body_plain.count("，") >= 7:
            comma_positions = [match.start() for match in re.finditer("，", body_plain)]
            targets = (len(body_plain) / 3, len(body_plain) * 2 / 3)
            selected: list[int] = []
            for target in targets:
                candidates = [
                    position
                    for position in comma_positions
                    if all(abs(position - existing) >= 36 for existing in selected)
                ]
                if not candidates:
                    break
                selected.append(min(candidates, key=lambda value: abs(value - target)))
            selected.sort()
            if len(selected) == 2:
                first, second = selected
                chunks = [
                    body_plain[:first].rstrip("，"),
                    body_plain[first + 1 : second].strip("，"),
                    body_plain[second + 1 :].lstrip("，"),
                ]
                if all(len(chunk) >= 40 for chunk in chunks):
                    lines[body_index] = "\n".join(f"{chunk}。" for chunk in chunks)
                    return DeterministicRewrite(
                        "\n".join(lines) + trailing_newline,
                        "LONG_SENTENCE_RESTRUCTURE",
                    )

    # Thought/political requirements: keep every sentence, but make the three
    # independent requirement groups explicit.  No sentence is compressed.
    if any("思政要求" in line for line in lines if line.lstrip().startswith("#")):
        for index, raw in enumerate(lines):
            if raw.lstrip().startswith("#") or not raw.strip():
                continue
            assertions = [
                part.strip().rstrip("。") + "。"
                for part in re.split(r"(?<=。)", raw.strip())
                if part.strip().rstrip("。")
            ]
            if len(assertions) >= 3:
                lines[index : index + 1] = [f"- {value}" for value in assertions]
                return DeterministicRewrite(
                    "\n".join(lines) + trailing_newline,
                    "NARRATIVE_REQUIREMENT_RESTRUCTURE",
                )

    # The opening paragraph of the quality requirements contains six parallel
    # requirements before the numbered sub-sections.  Expose those requirements
    # as bullets and leave every subsequent numbered item untouched.
    if any("素质要求" in line for line in lines if line.lstrip().startswith("#")):
        first_body = next(
            (
                index
                for index, raw in enumerate(lines)
                if raw.strip() and not raw.lstrip().startswith("#")
            ),
            None,
        )
        if first_body is not None and "；" in lines[first_body]:
            clauses = [part.strip() for part in lines[first_body].rstrip("。").split("；") if part.strip()]
            if len(clauses) >= 5:
                lines[first_body : first_body + 1] = _bulletise_clauses(clauses)
                return DeterministicRewrite(
                    "\n".join(lines) + trailing_newline,
                    "NARRATIVE_REQUIREMENT_RESTRUCTURE",
                )

    # Course-setting overview: the first sentence already defines a two-level
    # taxonomy.  Expose that taxonomy without changing any category or credit.
    if any("课程设置" in line for line in lines if line.lstrip().startswith("#")):
        for index, raw in enumerate(lines):
            stripped = raw.strip()
            match = re.match(
                r"^本专业的课程类别包括(.+?)和专业课程(.+?)两大类，课程性质分为(.+?)。?$",
                stripped,
            )
            if not match:
                continue
            public_part, professional_part, nature = match.groups()
            replacement = [
                "课程类别分为两大类：",
                f"- {public_part.rstrip()}；",
                f"- 专业课程{professional_part.rstrip()}。",
                f"课程性质分为{nature.rstrip('。')}。",
            ]
            lines[index : index + 1] = replacement
            return DeterministicRewrite(
                "\n".join(lines) + trailing_newline,
                "COURSE_SETTING_STRUCTURAL_REWRITE",
            )

    # Markdown tables remain byte-for-byte unchanged.  Only accompanying
    # summaries are expanded into separately auditable metric lines.
    if role in {ParagraphRole.TABLE, ParagraphRole.GRADUATION_REQUIREMENT}:
        for index, raw in enumerate(lines):
            stripped = raw.strip()
            if stripped.startswith("补充：") and stripped.count("；") >= 2:
                clauses = [
                    part.strip().rstrip("。")
                    for part in stripped.removeprefix("补充：").split("；")
                    if part.strip()
                ]
                if len(clauses) >= 3:
                    lines[index : index + 1] = ["补充说明：", *_bulletise_clauses(clauses)]
                    return DeterministicRewrite(
                        "\n".join(lines) + trailing_newline,
                        "TABLE_SUMMARY_STRUCTURAL_REWRITE",
                    )
            if stripped.startswith("合计：") and stripped.count("，") >= 3:
                clauses = [
                    part.strip().rstrip("。")
                    for part in stripped.removeprefix("合计：").split("，")
                    if part.strip()
                ]
                if len(clauses) >= 4:
                    lines[index : index + 1] = ["教学周合计：", *_bulletise_clauses(clauses)]
                    return DeterministicRewrite(
                        "\n".join(lines) + trailing_newline,
                        "TABLE_SUMMARY_STRUCTURAL_REWRITE",
                    )

    # Concentrated-practice entries use a title followed by one dense sentence.
    # Separate existing activity and outcome clauses with explicit labels.
    if any("集中实践教学预期成效" in line for line in lines if line.lstrip().startswith("#")):
        rewritten = list(lines)
        offset = 0
        changed_entries = 0
        title_indexes = [
            index
            for index, raw in enumerate(lines[:-1])
            if re.match(r"^\s*\d+\.\s+.+$", raw)
        ]
        for original_index in title_indexes:
            body_index = original_index + 1 + offset
            raw = rewritten[body_index]
            clauses = [part.strip().rstrip("。") for part in raw.split("；") if part.strip()]
            if len(clauses) < 2:
                clauses = [
                    part.strip().rstrip("。")
                    for part in re.split(
                        r"，(?=(?:掌握|提升|强化|具备|完成|解决|积累|匹配))",
                        raw,
                        maxsplit=1,
                    )
                    if part.strip()
                ]
            if len(clauses) < 2:
                continue
            replacement = [f"实践安排：{clauses[0]}。", f"预期成效：{'；'.join(clauses[1:])}。"]
            rewritten[body_index : body_index + 1] = replacement
            offset += 1
            changed_entries += 1
        if changed_entries >= 2:
            return DeterministicRewrite(
                "\n".join(rewritten) + trailing_newline,
                "PRACTICE_SECTION_STRUCTURAL_REWRITE",
            )

    # Graduation requirements: expose the credit threshold and its
    # components while preserving every number, certificate and substitution rule.
    if any("毕业要求与学位授予" in line for line in lines if line.lstrip().startswith("#")):
        rewritten = list(lines)
        changed = 0
        for index, raw in enumerate(list(rewritten)):
            stripped = raw.strip()
            if stripped.startswith("1. 学分标准：") and "；" in stripped:
                label, payload = stripped.split("：", 1)
                clauses = [part.strip().rstrip("。") for part in payload.split("；") if part.strip()]
                rewritten[index : index + 1] = [f"{label}：", *_bulletise_clauses(clauses, indent="  ")]
                changed += 1
                break
        for index, raw in enumerate(rewritten):
            stripped = raw.strip()
            if stripped.startswith("分项最低学分：") and stripped.count("、") >= 3:
                label, payload = stripped.split("：", 1)
                items = [part.strip().rstrip("。") for part in payload.split("、") if part.strip()]
                groups = _balanced_item_groups(items, group_count=2)
                replacement = [f"{label}："] + [
                    f"  - {'、'.join(group)}{'；' if idx < len(groups) - 1 else '。'}"
                    for idx, group in enumerate(groups)
                ]
                rewritten[index : index + 1] = replacement
                changed += 1
                break
        if changed >= 2:
            return DeterministicRewrite(
                "\n".join(rewritten) + trailing_newline,
                "NUMBERED_SECTION_STRUCTURAL_REWRITE",
            )

    # Compact teaching-process description: separate taxonomy, semester order
    # and notation rules into independent auditable lines.
    if any("完整教学进程课程表" in line for line in lines if line.lstrip().startswith("#")):
        rewritten: list[str] = []
        changed = 0
        for raw in lines:
            body = raw.strip()
            if "全部按原文学期周课时" in body:
                before, after = body.split("全部按", 1)
                rewritten.extend(
                    [
                        f"课程类别：{before.rstrip('，')}。",
                        f"排布要求：全部按{after.rstrip('：')}。",
                    ]
                )
                changed += 1
            elif re.match(r"^1-2学期", body):
                rewritten.append(f"学期安排：{body.rstrip('。')}。")
                changed += 1
            elif body.startswith("课程分类标识：") and body.count("；") >= 2:
                parts = [part.strip().rstrip("。") for part in body.split("；") if part.strip()]
                rewritten.extend(parts[:-1] + [parts[-1] + "。"])
                changed += 1
            else:
                rewritten.append(raw)
        if changed >= 2:
            return DeterministicRewrite(
                "\n".join(rewritten) + trailing_newline,
                "NUMBERED_SECTION_STRUCTURAL_REWRITE",
            )

    # Numbered resource/quality sections: retain the top-level item label and
    # expose every semicolon-separated factual unit as a sub-bullet.
    numbered_indexes = [
        index
        for index, raw in enumerate(lines)
        if re.match(r"^\s*\d+\.\s*[^：:\n]{1,40}[：:]", raw)
    ]
    if len(numbered_indexes) >= 2:
        rewritten = list(lines)
        offset = 0
        structural_units = 0
        for original_index in numbered_indexes:
            index = original_index + offset
            raw = rewritten[index]
            match = re.match(r"^(\s*\d+\.\s*[^：:\n]{1,40}[：:])(.+)$", raw)
            if not match:
                continue
            label, payload = match.groups()
            clauses = [part.strip().rstrip("。") for part in payload.split("；") if part.strip()]
            if len(clauses) < 2:
                continue
            replacement = [label, *_bulletise_clauses(clauses, indent="  ")]
            rewritten[index : index + 1] = replacement
            offset += len(replacement) - 1
            structural_units += len(clauses)
        if structural_units >= 4:
            return DeterministicRewrite(
                "\n".join(rewritten) + trailing_newline,
                "NUMBERED_SECTION_STRUCTURAL_REWRITE",
            )

    # Dense single-paragraph sections with at least three clauses become a
    # bullet list.  Unlike the old fallback, this is not a punctuation swap.
    if len(non_heading) == 1:
        body_index, body = non_heading[0]
        clauses = [part.strip().rstrip("。") for part in body.split("；") if part.strip()]
        if len(clauses) >= 3:
            lines[body_index : body_index + 1] = _bulletise_clauses(clauses)
            return DeterministicRewrite(
                "\n".join(lines) + trailing_newline,
                "DENSE_CLAUSE_RESTRUCTURE",
            )

    # Minor-only normalisations are returned for single-paragraph endpoints,
    # but document coverage recovery will not count them as substantive.
    minor_lines = list(lines)
    grammar_changed = False
    for index, raw in enumerate(minor_lines):
        if raw.lstrip().startswith(("#", "|", "![")):
            continue
        transformed = _formal_grammar_normalize(raw)
        if transformed != raw:
            minor_lines[index] = transformed
            grammar_changed = True
    if grammar_changed:
        return DeterministicRewrite(
            "\n".join(minor_lines) + trailing_newline,
            "FORMAL_GRAMMAR_NORMALIZATION",
        )

    if role is ParagraphRole.APPENDIX:
        for index, raw in enumerate(lines):
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("记录"):
                lines[index] = "本表用于" + stripped.rstrip("。") + "。"
                return DeterministicRewrite(
                    "\n".join(lines) + trailing_newline,
                    "APPENDIX_PURPOSE_CLARIFICATION",
                )

    return DeterministicRewrite(original, None)



def structural_rewrite_opportunity(original: str) -> bool:
    """Return whether the paragraph has a source-closed substantive operation.

    This predicate is shared by paragraph-hypothesis generation and internal
    judgment, so coverage cannot be manufactured later inside Rewrite Loop.
    """

    deterministic = deterministic_editorial_rewrite(original)
    return bool(
        deterministic.applicable
        and _deterministic_change_substantive(
            original, deterministic.text, deterministic.change_type
        )
    )

def deterministic_editorial_fallback(original: str) -> str:
    """Backward-compatible text-only wrapper for deterministic recovery."""

    return deterministic_editorial_rewrite(original).text
