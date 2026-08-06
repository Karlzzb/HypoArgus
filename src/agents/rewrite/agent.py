"""The only prose-generating stage in the simplified full-document graph."""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from agents.rewrite_loop.contract import (
    ParagraphRewritePlan,
    RewriteActionUnit,
    RewriteLlmClient,
    RewriteMetadata,
)
from domain import (
    AISearchEvidenceBundle,
    Argument,
    ClaimDirection,
    ClaimType,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    RewriteCertainty,
    RewriteExecutionKind,
    RewriteMode,
    RewritePolicy,
    SessionContext,
    TimeRange,
)
from infra.retrieval import RetrievalKind, Source

_VALIDATION_REJECTION_COUNTERS = {
    "EVIDENCE_REWRITE_WITHOUT_EVIDENCE": "rewrite_validation_rejection_count",
    "TITLE_REMOVED": "title_removed_rejection_count",
    "EXCESSIVE_DELETION": "excessive_deletion_rejection_count",
    "CORE_CONTENT_DROPPED": "core_content_dropped_rejection_count",
    "PROTECTED_VALUE_CHANGED": "protected_value_changed_rejection_count",
    "STRICTER_LOCAL_REQUIREMENT_WEAKENED": (
        "stricter_local_requirement_weakened_rejection_count"
    ),
    "UNSUPPORTED_NUMERIC_ADDITION": "unsupported_numeric_addition_rejection_count",
    "UNSUPPORTED_EXTERNAL_FACT": "unsupported_external_fact_rejection_count",
    "UNSUPPORTED_COURSE_CONTENT": "unsupported_course_content_rejection_count",
    "NORMATIVE_STRENGTH_CHANGED": "normative_strength_changed_rejection_count",
    "INSUBSTANTIVE_OR_NO_OP": "insubstantive_rewrite_rejection_count",
    "MALFORMED_STRUCTURE": "malformed_structure_rejection_count",
}
_SUPERFICIAL_CANONICAL_FORMS = (
    ("in order to ensure", "ensure"),
    ("remain unchanged", "keep unchanged"),
    ("shall", "must"),
    ("为了确保", "确保"),
    ("保持不变", "维持不变"),
)
_STRONG_NORMATIVE_MARKERS = (
    "严格禁止", "严禁", "不得", "禁止", "必须", "应当", "负责",
    "mandatory", "must not", "must", "shall", "required", "responsible for",
)
_WEAK_NORMATIVE_MARKERS = (
    "建议", "鼓励", "宜", "可", "recommended", "encouraged", "discouraged", "should", "may", "participate in",
)
_UNSUPPORTED_ADDITION_MARKERS = (
    "postgresql", "postgre sql", "人工智能", "大数据", "区块链", "云计算",
    "business analysis", "product management", "institutional policy", "新增课程",
    "开设课程", "公文模板", "政策依据",
)
_RAW_CITATION_MARKER_RE = re.compile(
    r"(?:[\[【]\s*(?:引用|引文|citation)\s*"
    r"(?:(?:[:：]\s*)?\d+(?:\s*[,，;；]\s*\d+)*)?\s*[\]】]"
    r"|[\[【]\s*(?:来源|source)\s*[:：]\s*[\]】]"
    r"|[（(]\s*(?:来源|source)\s*[:：]\s*[）)]"
    r"|(?:来源|source)\s*[:：]\s*(?=(?:[。；，、！？.!?]|$)))",
    re.I,
)
_NUMBER_WITH_UNIT_RE = re.compile(
    # ``\w`` includes Chinese characters, so it incorrectly hides values in
    # ordinary phrases such as ``不少于20周``.  Exclude only ASCII identifier
    # neighbours while still protecting codes/version fragments.
    r"(?<![A-Za-z0-9_.])\d+(?:\.\d+)?(?:\s*[–—~-]\s*\d+(?:\.\d+)?)?"
    r"\s*(?:%|credits?|class\s*hours?|hours?|weeks?|months?|years?|times?|"
    r"学分|课时|学时|小时|周|个月|月|年|人|次|元|万元|条|项|个|名|家|份)?(?![A-Za-z0-9_.])",
    re.I,
)
_DATE_ATOM_RE = re.compile(
    r"(?:\d{4}年(?:\d{1,2}月(?:\d{1,2}日)?)?|\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?)"
)
_VERSION_ATOM_RE = re.compile(r"(?<![\w.])(?:v(?:ersion)?\s*)?\d+(?:\.\d+){1,3}(?![\w.])", re.I)
_CHINESE_NUMBER_UNIT_RE = re.compile(
    r"[零一二三四五六七八九十百千万两]+\s*(?:%|学分|课时|学时|学期|小时|周|个月|月|年|人|次|元|万元|条|项|个|名|家|份)"
)
_LOWER_BOUND_RE = re.compile(
    r"(?:不低于|不少于|至少|最低|minimum(?:\s+of)?|at\s+least|not\s+less\s+than)"
    r"\s*(\d+(?:\.\d+)?)\s*(%|学分|课时|学时|小时|周|个月|月|年|人|次|"
    r"credits?|hours?|weeks?|months?|years?)",
    re.I,
)
_UPPER_BOUND_RE = re.compile(
    r"(?:不高于|不超过|至多|最高|maximum(?:\s+of)?|at\s+most|not\s+more\s+than)"
    r"\s*(\d+(?:\.\d+)?)\s*(%|学分|课时|学时|小时|周|个月|月|年|人|次|"
    r"credits?|hours?|weeks?|months?|years?)",
    re.I,
)
_COURSE_ADDITION_RE = re.compile(
    r"(?:新增|增设|增加|开设|纳入|引入|add|introduce|offer|include)"
    r"[^。！？；;.!?\n]{0,50}"
    r"(?:课程|模块|实训|技术|平台|course|module|training|technology)",
    re.I,
)
_EXTERNAL_FACT_MARKERS = (
    "政策要求",
    "法规规定",
    "标准要求",
    "官方数据显示",
    "行业数据显示",
    "已经实施",
    "已经建立",
    "policy requires",
    "regulation requires",
    "official data",
    "industry data",
    "has implemented",
)
_REGION_ATOM_RE = re.compile(r"[\u4e00-\u9fff]{2,6}市(?!场|级)")
_REGION_ATOM_NAMES = (
    "北京", "上海", "天津", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江",
    "江苏", "浙江", "安徽", "福建", "江西", "山东", "河南", "湖北", "湖南", "广东",
    "海南", "四川", "贵州", "云南", "陕西", "甘肃", "青海", "台湾", "内蒙古", "广西",
    "西藏", "宁夏", "新疆", "香港", "澳门",
)
_EDUCATION_ATOMS = (
    "高职专科", "高等职业", "高职", "专科", "职业教育", "中等职业", "中职", "普通本科",
    "本科", "研究生", "硕士", "博士", "普通高中", "高中", "初中", "义务教育",
)
_INSTITUTION_ATOMS = (
    "政府咨询委员会", "政府顾问委员会", "行业协会", "研究机构", "大学", "本科院校",
    "高职院校", "职业技术学院", "职业学院", "学校专业建设委员会", "专业建设委员会", "中小学",
)
_MANAGEMENT_ATOMS = (
    "同行评议", "专家评审", "专家论证", "第三方评价", "双导师", "年度考核", "定期检查",
    "准入机制", "退出机制", "淘汰机制", "审批机制", "备案制度", "专家邀请", "邀请专家",
    "委员会审议", "委员会审批", "固定审批", "强制评审",
)
_NAMED_SCOPE_ATOM_RE = re.compile(
    r"《[^》]{2,60}》|[\u4e00-\u9fffA-Za-z0-9+#]{2,24}"
    r"(?:委员会|协会|大学|学院|学校|研究院|岗位|角色|类别|专业|证书|"
    r"机制|制度|程序|规则|办法|条例|规定|意见|指南|标准)"
)
_NORMATIVE_ATOMS = (
    "必须", "应当", "不得", "严禁", "禁止", "要求", "只限", "仅限", "不低于", "不少于",
    "不高于", "不超过", "至少", "至多", "must", "shall", "required", "prohibited",
    "not less than", "not more than", "only",
)
_TREND_ATOMS = ("增长", "上升", "下降", "增加", "减少", "逐月", "同比", "环比", "趋势")
_GENERALIZATION_ATOMS = ("全部企业", "所有企业", "全部学生", "所有学生", "全市", "全省", "普遍", "总体")
_INSTITUTIONAL_OBJECT_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z]{2,24}(?:委员会|补贴|津贴|弹性排班|灵活排班|"
    r"审批步骤|审批流程|评审流程|管理措施|管理机制|管理制度|责任|职责)"
)
_STRICT_INSTITUTIONAL_SUFFIXES = (
    "委员会", "补贴", "津贴", "审批步骤", "审批流程", "评审流程", "责任", "职责",
)
_SEMANTIC_EQUIVALENT_SUFFIXES = (
    "机制", "制度", "程序", "流程", "规则", "标准", "体系", "办法",
)
_PRECISE_REQUIREMENT_RE = re.compile(
    r"第[零一二三四五六七八九十百千万两\d]+学期|"
    r"(?:不低于|不少于|至少|不高于|不超过|至多)"
    r"[^。；，,]{0,18}(?:个月|月|学期|学时|课时|小时|周|年|%|人|次)|"
    r"[\u4e00-\u9fffA-Za-z]{2,20}(?:委员会|教务处|审批部门|评审机构)"
)
_VAGUE_REQUIREMENT_MARKERS = (
    "最后阶段", "最终阶段", "适当期限", "适当时间", "一定期限", "一定时间",
    "相关部门", "有关部门", "相应机构", "有关机构", "适当机构",
)
_IMPLEMENTATION_VERBS = ("践行", "落实", "贯彻", "执行", "实施", "履行", "practice", "implement")
_SUPPORT_ONLY_VERBS = ("支持", "认同", "关注", "倡导", "了解", "support")
_STRUCTURED_CATEGORY_MARKERS = ("岗位类别", "岗位类型", "职业类别", "工种类别")


@dataclass
class ParagraphRewriteOutcome:
    proposed_rewrites: dict[str, str] = field(default_factory=dict)
    rewrite_metadata: dict[str, RewriteMetadata] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class _ValidationResult:
    reason: str | None = None
    subrule: str = ""
    added_numeric_atoms: tuple[str, ...] = ()
    added_scoped_atoms: tuple[str, ...] = ()
    matched_forbidden_atoms: tuple[str, ...] = ()
    scope_mismatch_dimensions: tuple[str, ...] = ()
    lexical_only_atoms_ignored: tuple[str, ...] = ()


def _mode(rewrite_type: ParagraphJudgmentRewriteType) -> RewriteMode:
    return {
        ParagraphJudgmentRewriteType.FACT_CORRECTION: RewriteMode.CORRECTION,
        ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT: RewriteMode.EVIDENCE_ENHANCEMENT,
        ParagraphJudgmentRewriteType.EDITORIAL_REWRITE: RewriteMode.EDITORIAL_REWRITE,
    }[rewrite_type]


def _policy(rewrite_type: ParagraphJudgmentRewriteType) -> RewritePolicy:
    return {
        ParagraphJudgmentRewriteType.FACT_CORRECTION: RewritePolicy.EVIDENCE_CORRECTION,
        ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT: RewritePolicy.EVIDENCE_ENHANCEMENT,
        ParagraphJudgmentRewriteType.EDITORIAL_REWRITE: RewritePolicy.PRESERVE_AND_CLARIFY,
    }[rewrite_type]


def _public_rewrite_type(decision: ParagraphJudgmentDecision) -> str:
    if decision.rewrite_type is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE:
        return "DOCUMENT_INTERNAL"
    return (
        "EVIDENCE_BACKED"
        if decision.source_ids or decision.structured_result_ids
        else "JUDGMENT_DRIVEN"
    )


def _explanation_excerpt(value: str, limit: int = 58) -> str:
    text = re.sub(r"\s+", " ", value or "").strip(" ，。；：、")
    if len(text) <= limit:
        return text
    return next(
        (
            row.strip(" ，。；：、")
            for row in re.split(r"[。！？；，,]+", text)
            if 6 <= len(row.strip(" ，。；：、")) <= limit
        ),
        "",
    )


def _final_diff_change_summary(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
) -> str:
    """Describe only operations visible between the original and final text."""

    def normalize(value: str) -> str:
        return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", value or "").casefold()

    def units(value: str) -> list[str]:
        body = re.sub(r"(?m)^\s*#{1,6}\s*[^\n]+\n?", "", value or "", count=1)
        return list(
            dict.fromkeys(
                row.strip(" \r\n，。；：、")
                for row in re.split(r"[。！？；\n]+", body)
                if 6 <= len(row.strip(" \r\n，。；：、")) <= 72
            )
        )

    original_units = units(original)
    final_units = units(proposal)
    original_by_norm = {normalize(value): value for value in original_units}
    final_by_norm = {normalize(value): value for value in final_units}
    removed = [value for key, value in original_by_norm.items() if key not in final_by_norm]
    added = [value for key, value in final_by_norm.items() if key not in original_by_norm]
    original_heading = next(
        (line.strip() for line in original.splitlines() if line.strip().startswith("#")),
        "",
    )
    final_heading = next(
        (line.strip() for line in proposal.splitlines() if line.strip().startswith("#")),
        "",
    )
    topic = re.sub(r"^#{1,6}\s*", "", original_heading).strip() or _explanation_excerpt(original, 32) or "本段"
    issue = re.sub(
        r"SECTION_BLOCK|HEADING|DOCUMENT_INTERNAL|Validator|fallback|fact_closed",
        "",
        decision.diagnosis_title or "",
        flags=re.I,
    ).strip(" ，。；：、")
    lead = f"为处理“{issue or topic}”所指向的具体问题，"
    if original_heading and final_heading and original_heading != final_heading:
        action = f"调整了标题，由“{original_heading.lstrip('# ').strip()}”改为“{final_heading.lstrip('# ').strip()}”"
    elif normalize(original) == normalize(proposal):
        if len(original_units) < len(final_units):
            action = "拆分了原文中的过载句，使各项既有信息分别成句"
        elif len(original_units) > len(final_units):
            action = "合并了语义重复或紧密相连的句子，使段落衔接更紧凑"
        else:
            action = "调整了标点、句界或段内停顿，未改变任何实质表述"
    elif added and removed:
        action = f"将“{removed[0]}”调整为“{added[0]}”"
    elif added:
        action = f"补充了最终文本中可见的完整表述“{added[0]}”"
    elif removed:
        action = f"删除了原文中的完整表述“{removed[0]}”"
    elif [normalize(value) for value in original_units] != [normalize(value) for value in final_units]:
        action = "重新组织了原有句子顺序和衔接关系"
    else:
        action = "调整了原文已有措辞和句间衔接"
    protected = [
        _explanation_excerpt(value, 30)
        for value in decision.protected_constraints[:2]
        if _explanation_excerpt(value, 30)
    ]
    boundary = (
        f"受保护内容“{'、'.join(protected)}”保持不变"
        if protected
        else "原有主体、数值、职责、适用范围和规范强度保持不变"
    )
    return f"{lead}{action}；{boundary}。"


def _fallback_applied_change_summary(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
) -> str:
    """Describe an accepted plain-text Rewrite without inventing a change."""

    return _final_diff_change_summary(original, proposal, decision)


def _sources(
    decision: ParagraphJudgmentDecision,
    bundles: dict[str, AISearchEvidenceBundle],
) -> list[Source]:
    wanted = set(decision.source_ids)
    # An empty selection must not silently turn the paragraph's complete source
    # pool into evidence.  Source-to-change alignment starts with the Judgment
    # node explicitly selecting the sources that support its allowed change.
    if not wanted:
        return []
    rows: list[Source] = []
    for bundle in bundles.values():
        if bundle.paragraph_id != decision.paragraph_id:
            continue
        for source in bundle.sources:
            if wanted and source.source_id not in wanted:
                continue
            content = source.summary or source.snippet or bundle.answer or ""
            if not content.strip():
                continue
            rows.append(
                Source(
                    source_id=source.source_id,
                    kind=RetrievalKind.NETWORK,
                    origin="bocha_ai_search",
                    title=source.title or None,
                    snippet=content,
                    locator=source.url,
                    admission_status="ACCEPTED",
                )
            )
    unique: dict[str, Source] = {}
    for row in rows:
        unique.setdefault(row.source_id, row)
    return list(unique.values())[:5]


def _strip_raw_citation_markers(value: str) -> str:
    """Remove unresolved inline citation placeholders, not source metadata."""

    return _RAW_CITATION_MARKER_RE.sub("", value or "").strip()


def _is_substantive(
    original: str,
    proposal: str,
    rewrite_type: ParagraphJudgmentRewriteType,
) -> bool:
    original_compact = "".join((original or "").split())
    proposal_compact = "".join((proposal or "").split())
    if not proposal_compact or proposal_compact == original_compact:
        return False
    if _canonical_superficial_text(original) == _canonical_superficial_text(proposal):
        return False
    # A fact correction may legitimately replace a single number or name.  The
    # other two types must change more than a punctuation/single-character edit.
    if rewrite_type is ParagraphJudgmentRewriteType.FACT_CORRECTION:
        return True
    matcher = SequenceMatcher(a=original_compact, b=proposal_compact)
    changed = sum(
        max(i2 - i1, j2 - j1)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes()
        if tag != "equal"
    )
    if changed < 2:
        return False
    if rewrite_type is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE:
        # A short synonym swap can look substantial to a character diff while
        # preserving the same claim entirely.  Require a small semantic-unit
        # delta for editorial work; evidence-backed corrections are exempt
        # above because a single verified value may be the whole change.
        semantic_delta = _semantic_unit_tokens(original).symmetric_difference(
            _semantic_unit_tokens(proposal)
        )
        if len(semantic_delta) <= 2 and matcher.ratio() >= 0.75:
            return False
    return True


def _canonical_superficial_text(value: str) -> str:
    normalized = (value or "").casefold()
    for replacement, canonical in _SUPERFICIAL_CANONICAL_FORMS:
        normalized = normalized.replace(replacement, canonical)
    return re.sub(r"[\W_]+", "", normalized)


def _protected_values(original: str, decision: ParagraphJudgmentDecision) -> set[str]:
    values = {
        match.group(0).strip()
        for match in re.finditer(
            r"\b\d+(?:\.\d+)?\s*(?:%|credits?|class\s*hours?|hours?|weeks?|months?|years?|times?)\b|"
            r"\d+(?:\.\d+)?\s*(?:%|学分|课时|学时|小时|周|个月|月|年|人|次)",
            original or "",
            re.I,
        )
    }
    values.update(
        match.group(0).strip()
        for match in re.finditer(
            r"(?:不低于|不少于|不得超过|至少|每隔|每)[^。；，,]{0,12}(?:一次|次|年|月|周|学时|小时|人|%)",
            original or "",
        )
    )
    values.update(
        constraint
        for constraint in decision.protected_constraints
        if constraint and constraint in (original or "")
    )
    return values


def _semantic_unit_tokens(value: str) -> set[str]:
    tokens: set[str] = set()
    for word in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]{2,}|[\u4e00-\u9fff]{2,}", value or ""):
        if re.fullmatch(r"[\u4e00-\u9fff]+", word):
            tokens.update(word[index : index + 2] for index in range(len(word) - 1))
        else:
            tokens.add(word.casefold())
    return {
        token
        for token in tokens
        if token not in {
            "本专业", "专业", "课程", "教学", "学生", "要求", "相关", "进行", "通过", "能力",
            "培养", "可以", "应当", "the", "and", "for", "with", "that",
        }
    }


_ORDERED_LIST_RE = re.compile(r"^\s*(?P<marker>\d+[.)、])\s*(?P<body>.*)$")
_BULLET_LIST_RE = re.compile(r"^\s*[-*+]\s+(?P<body>.*)$")
_BOLD_FIELD_RE = re.compile(r"\*\*([^*\n]+)\*\*")


def _has_markdown_structure(value: str) -> bool:
    return any(
        line.strip().startswith(("#", "|"))
        or _ORDERED_LIST_RE.match(line) is not None
        or _BULLET_LIST_RE.match(line) is not None
        for line in (value or "").splitlines()
    )


def _markdown_structure_issue(original: str, proposal: str) -> str | None:
    """Return a precise reason when a rewrite damages Markdown structure.

    The full-document contract requires headings, list items, labeled fields,
    and table shape to survive a rewrite.  Semantic token overlap alone cannot
    detect cases such as an empty ``1.`` item or a dropped eligibility bullet.
    """

    original_lines = [line.rstrip("\r") for line in (original or "").splitlines()]
    proposal_lines = [line.rstrip("\r") for line in (proposal or "").splitlines()]

    original_headings = [
        line.strip()
        for line in original_lines
        if line.strip().startswith("#")
    ]
    proposal_text = proposal or ""
    if any(heading not in proposal_text for heading in original_headings):
        return "HEADING_REMOVED"

    original_ordered = [
        match
        for line in original_lines
        if (match := _ORDERED_LIST_RE.match(line)) is not None
    ]
    proposal_ordered = [
        match
        for line in proposal_lines
        if (match := _ORDERED_LIST_RE.match(line)) is not None
    ]
    if len(original_ordered) != len(proposal_ordered):
        return "ORDERED_LIST_ITEM_COUNT_CHANGED"
    if original_ordered:
        original_markers = [match.group("marker") for match in original_ordered]
        proposal_markers = [match.group("marker") for match in proposal_ordered]
        if original_markers != proposal_markers:
            return "ORDERED_LIST_MARKER_CHANGED"
        if any(not match.group("body").strip() for match in proposal_ordered):
            return "EMPTY_ORDERED_LIST_ITEM"

    original_bullets = [
        match
        for line in original_lines
        if (match := _BULLET_LIST_RE.match(line)) is not None
    ]
    proposal_bullets = [
        match
        for line in proposal_lines
        if (match := _BULLET_LIST_RE.match(line)) is not None
    ]
    if len(original_bullets) != len(proposal_bullets):
        return "BULLET_LIST_ITEM_COUNT_CHANGED"
    if any(not match.group("body").strip() for match in proposal_bullets):
        return "EMPTY_BULLET_LIST_ITEM"

    # Labeled list fields such as ``1. **教材选用规范**`` are semantic anchors.
    # A rewrite may edit their body, but it must not silently remove the label.
    required_labels = list(
        dict.fromkeys(
            label.strip()
            for line in original_lines
            if _ORDERED_LIST_RE.match(line) or _BULLET_LIST_RE.match(line)
            for label in _BOLD_FIELD_RE.findall(line)
            if label.strip()
        )
    )
    proposal_labels = {
        label.strip() for label in _BOLD_FIELD_RE.findall(proposal_text)
    }
    if any(label not in proposal_labels for label in required_labels):
        return "LABELED_FIELD_REMOVED"

    original_table = [line for line in original_lines if line.strip().startswith("|")]
    proposal_table = [line for line in proposal_lines if line.strip().startswith("|")]
    if len(original_table) != len(proposal_table):
        return "TABLE_ROW_COUNT_CHANGED"
    if original_table and any(
        original_row.count("|") != proposal_row.count("|")
        for original_row, proposal_row in zip(original_table, proposal_table, strict=True)
    ):
        return "TABLE_COLUMN_COUNT_CHANGED"
    return None


def _drops_core_content(original: str, proposal: str) -> bool:
    """Detect loss of several independent clauses without relying on length."""

    units = [
        _semantic_unit_tokens(unit)
        for unit in re.split(r"[。！？；;.!?\n]+", original or "")
        if len(re.sub(r"\s+", "", unit)) >= 10
    ]
    units = [unit for unit in units if unit]
    if len(units) < 3:
        return False
    proposal_tokens = _semantic_unit_tokens(proposal)
    covered = sum(bool(unit.intersection(proposal_tokens)) for unit in units)
    return covered < max(2, (len(units) * 3 + 4) // 5)


def _weakens_normative_strength(original: str, proposal: str) -> bool:
    original_text = (original or "").casefold()
    proposal_text = (proposal or "").casefold()
    original_strong = any(marker.casefold() in original_text for marker in _STRONG_NORMATIVE_MARKERS)
    proposal_strong = any(marker.casefold() in proposal_text for marker in _STRONG_NORMATIVE_MARKERS)
    proposal_weak = any(marker.casefold() in proposal_text for marker in _WEAK_NORMATIVE_MARKERS)
    if original_strong and not proposal_strong and proposal_weak:
        return True
    original_implements = any(value in original_text for value in _IMPLEMENTATION_VERBS)
    proposal_implements = any(value in proposal_text for value in _IMPLEMENTATION_VERBS)
    proposal_supports_only = any(value in proposal_text for value in _SUPPORT_ONLY_VERBS)
    return bool(
        original_implements and not proposal_implements and proposal_supports_only
    )


def _precision_loss_atoms(original: str, proposal: str) -> set[str]:
    proposal_compact = re.sub(r"\s+", "", proposal or "").casefold()
    original_atoms = {
        re.sub(r"\s+", "", match.group(0)).casefold()
        for match in _PRECISE_REQUIREMENT_RE.finditer(original or "")
    }
    lost = {atom for atom in original_atoms if atom not in proposal_compact}
    if not lost:
        return set()
    proposal_folded = (proposal or "").casefold()
    return lost if any(marker in proposal_folded for marker in _VAGUE_REQUIREMENT_MARKERS) else set()


def _explicitly_authorizes_normative_change(
    decision: ParagraphJudgmentDecision,
    has_external_evidence: bool,
) -> bool:
    return bool(
        has_external_evidence
        and decision.rewrite_type is ParagraphJudgmentRewriteType.FACT_CORRECTION
        and re.search(
            r"(?:原要求无效|原要求不适用|invalid local requirement|no longer applicable)",
            f"{decision.basis} {decision.rewrite_instruction}",
            re.I,
        )
    )


def _numeric_tokens(value: str) -> set[str]:
    tokens = {
        re.sub(r"\s+", "", match.group(0)).casefold()
        for match in _NUMBER_WITH_UNIT_RE.finditer(value or "")
        if match.group(0).strip()
    }
    for pattern in (_DATE_ATOM_RE, _VERSION_ATOM_RE, _CHINESE_NUMBER_UNIT_RE):
        tokens.update(
            re.sub(r"\s+", "", match.group(0)).casefold()
            for match in pattern.finditer(value or "")
            if match.group(0).strip()
        )
    return tokens


def _evidence_text(
    decision: ParagraphJudgmentDecision,
    sources: list[Source],
) -> str:
    contract = dict(decision.metadata.get("evidence_scope_contract") or {})
    admitted_claims = [
        str(row.get("claim") or "")
        for row in contract.get("admitted_claims", [])
        if isinstance(row, dict)
        and row.get("claim")
        and row.get("writable", True)
    ]
    # Backward-compatible internal contracts may not yet carry claim objects;
    # only their explicit allowed list is evidence.  Raw source snippets,
    # basis text and instructions never authorize generated facts.
    allowed_claims = admitted_claims or [
        str(value)
        for value in contract.get("allowed_evidence_claims", [])
        if value
    ]
    structured_rows = [
        row
        for row in contract.get("structured_evidence", [])
        if isinstance(row, dict)
    ]
    return " ".join(
        [
            *allowed_claims,
            *(
                " ".join(
                    str(row.get(key) or "")
                    for key in (
                        "allowed_summary",
                        "returned_dimensions",
                    )
                )
                for row in structured_rows
            ),
        ]
    )


def _scope_contract(decision: ParagraphJudgmentDecision) -> dict[str, object]:
    return dict(decision.metadata.get("evidence_scope_contract") or {})


def _scoped_factual_atoms(value: str) -> set[str]:
    text = value or ""
    atoms = {
        atom
        for atom in _REGION_ATOM_RE.findall(text)
        if not atom.endswith("城市")
        and atom not in {"我市", "本市", "全市", "该市", "某市"}
    }
    atoms.update(marker for marker in _REGION_ATOM_NAMES if marker in text)
    atoms.update(marker for marker in _EDUCATION_ATOMS if marker in text)
    atoms.update(marker for marker in _INSTITUTION_ATOMS if marker in text)
    atoms.update(marker for marker in _MANAGEMENT_ATOMS if marker in text)
    atoms.update(match.group(0) for match in _NAMED_SCOPE_ATOM_RE.finditer(text))
    atoms.update(match.group(0) for match in _INSTITUTIONAL_OBJECT_RE.finditer(text))
    return {atom.strip() for atom in atoms if atom.strip()}


def _semantic_atom_core(atom: str) -> str:
    return re.sub(
        r"(?:委员会|协会|大学|学院|学校|研究院|岗位|角色|类别|专业|证书|"
        r"机制|制度|体系|程序|流程|规则|办法|条例|规定|意见|指南|标准)$",
        "",
        re.sub(r"\s+", "", atom or "").casefold(),
    )


def _lexical_only_equivalent(atom: str, original: str) -> bool:
    if any(atom.endswith(suffix) for suffix in _STRICT_INSTITUTIONAL_SUFFIXES):
        return False
    if not any(atom.endswith(suffix) for suffix in _SEMANTIC_EQUIVALENT_SUFFIXES):
        return False
    core = _semantic_atom_core(atom)
    if len(core) < 3:
        return False
    original_compact = re.sub(r"\s+", "", original or "").casefold()
    if core not in original_compact:
        return False
    return any(
        f"{core}{suffix}" in original_compact
        for suffix in _SEMANTIC_EQUIVALENT_SUFFIXES
    )


def _atom_supported(atom: str, evidence_text: str) -> bool:
    atom_folded = re.sub(r"\s+", "", atom or "").casefold()
    evidence_folded = re.sub(r"\s+", "", evidence_text or "").casefold()
    if atom_folded and atom_folded in evidence_folded:
        return True
    core = _semantic_atom_core(atom_folded)
    if len(core) >= 2 and core in evidence_folded:
        return True
    for separator in ("显示", "包括", "涉及", "设置", "建立", "新增", "采用", "组织", "面向", "依据"):
        if separator in core:
            tail = core.rsplit(separator, 1)[-1]
            if len(tail) >= 2 and tail in evidence_folded:
                return True
    return False


def _scoped_addition_analysis(
    original: str,
    proposal: str,
    evidence_text: str,
) -> tuple[set[str], set[str]]:
    added = _scoped_factual_atoms(proposal) - _scoped_factual_atoms(original)
    unsupported: set[str] = set()
    lexical_only: set[str] = set()
    for atom in added:
        if _atom_supported(atom, evidence_text):
            continue
        if _lexical_only_equivalent(atom, original):
            lexical_only.add(atom)
            continue
        unsupported.add(atom)
    return unsupported, lexical_only


def _unsupported_scoped_addition(
    original: str,
    proposal: str,
    evidence_text: str,
) -> bool:
    unsupported, _ignored = _scoped_addition_analysis(
        original, proposal, evidence_text
    )
    return bool(unsupported)


def _new_markers(original: str, proposal: str, markers: tuple[str, ...]) -> set[str]:
    original_folded = (original or "").casefold()
    proposal_folded = (proposal or "").casefold()
    return {
        marker
        for marker in markers
        if marker.casefold() in proposal_folded and marker.casefold() not in original_folded
    }


def _scope_contract_violation(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    evidence_text: str,
) -> tuple[str, tuple[str, ...], tuple[str, ...]] | None:
    contract = _scope_contract(decision)
    if not contract:
        return None
    constraints = dict(contract.get("scope_constraints") or {})
    original_folded = (original or "").casefold()
    proposal_folded = (proposal or "").casefold()
    mismatch_dimensions = tuple(
        str(value)
        for value in contract.get("scope_mismatch_dimensions", [])
        if value
    )
    matched_forbidden: list[str] = []
    for atom in contract.get("forbidden_atoms", []):
        value = str(atom or "").casefold()
        if value and value in proposal_folded and value not in original_folded:
            matched_forbidden.append(str(atom))
    if matched_forbidden:
        return (
            "FORBIDDEN_SCOPE_ATOM_ADDED",
            tuple(sorted(set(matched_forbidden))),
            mismatch_dimensions,
        )

    added_normative = _new_markers(original, proposal, _NORMATIVE_ATOMS)
    # ``要求`` may be a backward reference ("原有/上述要求") rather than a
    # newly imposed obligation.  Do not turn that harmless noun phrase into a
    # scope violation; imperative markers and genuinely new requirements stay
    # covered by the remaining atoms and semantic-strength checks.
    if "要求" in added_normative and re.search(
        r"(?:原有|既有|上述|前述|该|本)要求", proposal or ""
    ):
        added_normative.discard("要求")
    if added_normative and not bool(constraints.get("allow_normative_transfer")):
        return (
            "UNAUTHORIZED_NORMATIVE_ASSERTION",
            tuple(sorted(added_normative)),
            mismatch_dimensions,
        )

    current_region = str(constraints.get("current_region") or "").strip()
    if current_region and bool(constraints.get("region_mismatch")):
        original_clauses = {
            re.sub(r"\s+", "", clause)
            for clause in re.split(r"[。！？；\n]+", original or "")
            if clause.strip()
        }
        for clause in re.split(r"[。！？；\n]+", proposal or ""):
            if current_region not in clause:
                continue
            compact = re.sub(r"\s+", "", clause)
            if compact in original_clauses:
                continue
            if any(
                marker in clause
                for marker in ("规定", "要求", "实施", "必须", "应当", "建立", "采用", "执行", "现行")
            ):
                return (
                    "REGION_MISMATCH_LOCALIZED_AS_CURRENT",
                    (current_region,),
                    mismatch_dimensions or ("region",),
                )

    reference_claim_text = " ".join(
        str(row.get("claim") or "")
        for row in contract.get("admitted_claims", [])
        if isinstance(row, dict)
        and str(row.get("policy_authority") or "")
        in {"school_example", "industry_practice", "public_reference"}
    )
    if reference_claim_text:
        added_scoped = _scoped_factual_atoms(proposal) - _scoped_factual_atoms(original)
        for atom in added_scoped:
            if not _atom_supported(atom, reference_claim_text):
                continue
            clause = next(
                (row for row in re.split(r"[。！？；\n]+", proposal or "") if atom in row),
                "",
            )
            if clause and not any(
                marker in clause
                for marker in ("案例", "示例", "参考", "该校", "该地", "来源", "外部", "某大学", "某学院")
            ):
                return (
                    "REFERENCE_CLAIM_MISSING_ATTRIBUTION",
                    (atom,),
                    mismatch_dimensions,
                )

    structured = list(contract.get("structured_evidence") or [])
    if structured:
        if _new_markers(original, proposal, _GENERALIZATION_ATOMS):
            return (
                "STRUCTURED_SAMPLE_GENERALIZED",
                tuple(sorted(_new_markers(original, proposal, _GENERALIZATION_ATOMS))),
                ("sample_scope",),
            )
        if _new_markers(original, proposal, _TREND_ATOMS) and not bool(
            constraints.get("allow_time_trend")
        ):
            return (
                "STRUCTURED_TREND_NOT_RETURNED",
                tuple(sorted(_new_markers(original, proposal, _TREND_ATOMS))),
                ("time_scope",),
            )
        returned_dimensions = {
            str(value).casefold()
            for value in constraints.get("structured_dimensions", [])
            if value
        }
        category_dimensions = {
            "job_category", "job_type", "occupation_category", "position_category"
        }
        if (
            _new_markers(original, proposal, _STRUCTURED_CATEGORY_MARKERS)
            and not returned_dimensions.intersection(category_dimensions)
        ):
            return (
                "STRUCTURED_DIMENSION_NOT_RETURNED",
                tuple(
                    sorted(
                        _new_markers(
                            original, proposal, _STRUCTURED_CATEGORY_MARKERS
                        )
                    )
                ),
                ("returned_dimensions",),
            )
        structured_evidence = " ".join(
            " ".join(str(value) for value in row.values())
            for row in structured
            if isinstance(row, dict)
        )
        added_scoped = _scoped_factual_atoms(proposal) - _scoped_factual_atoms(original)
        if any(not _atom_supported(atom, structured_evidence) for atom in added_scoped):
            return (
                "STRUCTURED_SCOPED_ATOM_NOT_RETURNED",
                tuple(
                    sorted(
                        atom
                        for atom in added_scoped
                        if not _atom_supported(atom, structured_evidence)
                    )
                ),
                ("returned_dimensions",),
            )
    return None


def _violates_scope_contract(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    evidence_text: str,
) -> bool:
    return _scope_contract_violation(
        original, proposal, decision, evidence_text
    ) is not None


def _unsupported_numeric_addition(
    original: str,
    proposal: str,
    evidence_text: str,
) -> bool:
    added = _numeric_tokens(proposal) - _numeric_tokens(original)
    if not added:
        return False
    compact_evidence = re.sub(r"\s+", "", evidence_text or "").casefold()
    return any(value not in compact_evidence for value in added)


def _requirement_bounds(
    value: str,
    pattern: re.Pattern[str],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for match in pattern.finditer(value or ""):
        unit = match.group(2).casefold()
        result[unit] = float(match.group(1))
    return result


def _weakens_stricter_local_requirement(original: str, proposal: str) -> bool:
    original_lower = _requirement_bounds(original, _LOWER_BOUND_RE)
    proposal_lower = _requirement_bounds(proposal, _LOWER_BOUND_RE)
    if any(
        unit in proposal_lower and proposal_lower[unit] < number
        for unit, number in original_lower.items()
    ):
        return True
    original_upper = _requirement_bounds(original, _UPPER_BOUND_RE)
    proposal_upper = _requirement_bounds(proposal, _UPPER_BOUND_RE)
    return any(
        unit in proposal_upper and proposal_upper[unit] > number
        for unit, number in original_upper.items()
    )


def _unsupported_course_content(
    original: str,
    proposal: str,
    evidence_text: str,
) -> bool:
    original_folded = (original or "").casefold()
    evidence_folded = (evidence_text or "").casefold()
    added_markers = [
        marker
        for marker in _UNSUPPORTED_ADDITION_MARKERS
        if marker in (proposal or "").casefold() and marker not in original_folded
    ]
    if any(marker not in evidence_folded for marker in added_markers):
        return True
    return any(
        match.group(0).casefold() not in evidence_folded
        for match in _COURSE_ADDITION_RE.finditer(proposal or "")
        if match.group(0).casefold() not in original_folded
    )


def _unsupported_external_addition(
    original: str,
    proposal: str,
    evidence_text: str,
) -> bool:
    original_folded = (original or "").casefold()
    proposal_folded = (proposal or "").casefold()
    evidence_folded = (evidence_text or "").casefold()
    return any(
        marker in proposal_folded
        and marker not in original_folded
        and marker not in evidence_folded
        for marker in _EXTERNAL_FACT_MARKERS
    )


def _unsupported_internal_addition(original: str, proposal: str) -> bool:
    original_text = (original or "").casefold()
    proposal_text = (proposal or "").casefold()
    if set(re.findall(r"(?<!\w)\d+(?:\.\d+)?%?(?!\w)", proposal_text)) - set(
        re.findall(r"(?<!\w)\d+(?:\.\d+)?%?(?!\w)", original_text)
    ):
        return True
    if any(marker in proposal_text and marker not in original_text for marker in _UNSUPPORTED_ADDITION_MARKERS):
        return True
    external_markers = ("policy", "regulation", "standard", "guideline", "official data", "政策", "法规", "标准", "指南")
    return any(
        marker in proposal_text and marker not in original_text
        for marker in external_markers
    )


def _max_workers() -> int:
    raw = os.getenv("HYPOARGUS_REWRITE_CONCURRENCY", "8")
    try:
        return max(1, min(32, int(raw)))
    except ValueError:
        return 8


def _deterministic_quality_result(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    sources: list[Source] | None = None,
) -> _ValidationResult:
    """Validate the single Rewrite result without another model call."""

    rewrite_type = decision.rewrite_type
    if rewrite_type is None:
        return _ValidationResult("MISSING_REWRITE_TYPE", "MISSING_REWRITE_TYPE")
    contract = _scope_contract(decision)
    selected_external = bool(sources or decision.structured_result_ids)
    has_external_evidence = bool(
        selected_external
        and (
            contract.get("has_safe_allowed_claim")
            if contract
            else True
        )
    )
    evidence_text = _evidence_text(decision, list(sources or []))
    if (
        rewrite_type
        in {
            ParagraphJudgmentRewriteType.FACT_CORRECTION,
            ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
        }
        and not has_external_evidence
    ):
        return _ValidationResult(
            "EVIDENCE_REWRITE_WITHOUT_EVIDENCE",
            "EVIDENCE_REWRITE_WITHOUT_EVIDENCE",
        )
    # Insubstantiality is advisory and must not mask a protected-number,
    # normative, scope, or unsupported-fact finding.  Evaluate it only after
    # all safety checks have had the opportunity to classify the candidate.
    insubstantial = not _is_substantive(original, proposal, rewrite_type)

    original_compact = "".join((original or "").split())
    proposal_compact = "".join((proposal or "").split())
    if len(original_compact) >= 40 and len(proposal_compact) < int(len(original_compact) * 0.6):
        return _ValidationResult("EXCESSIVE_DELETION", "EXCESSIVE_DELETION")

    original_lines = [line.strip() for line in (original or "").splitlines() if line.strip()]
    if original_lines and original_lines[0].startswith("#"):
        if original_lines[0] not in (proposal or ""):
            return _ValidationResult("TITLE_REMOVED", "TITLE_REMOVED")

    structure_issue = _markdown_structure_issue(original, proposal)
    if structure_issue is not None:
        return _ValidationResult("MALFORMED_STRUCTURE", structure_issue)
    if _drops_core_content(original, proposal):
        return _ValidationResult("CORE_CONTENT_DROPPED", "CORE_CONTENT_DROPPED")
    if _weakens_stricter_local_requirement(original, proposal):
        return _ValidationResult(
            "STRICTER_LOCAL_REQUIREMENT_WEAKENED",
            "NUMERIC_BOUND_WEAKENED",
        )
    precision_loss = _precision_loss_atoms(original, proposal)
    if precision_loss:
        return _ValidationResult(
            "PROTECTED_VALUE_CHANGED",
            "PRECISE_REQUIREMENT_BECAME_VAGUE",
            matched_forbidden_atoms=tuple(sorted(precision_loss)),
        )
    added_numeric = _numeric_tokens(proposal) - _numeric_tokens(original)
    unsupported_numeric = {
        value
        for value in added_numeric
        if value not in re.sub(r"\s+", "", evidence_text or "").casefold()
    }
    if unsupported_numeric:
        return _ValidationResult(
            "UNSUPPORTED_NUMERIC_ADDITION",
            "NUMERIC_ATOM_NOT_AUTHORIZED",
            added_numeric_atoms=tuple(sorted(unsupported_numeric)),
        )
    if _unsupported_course_content(original, proposal, evidence_text):
        return _ValidationResult(
            "UNSUPPORTED_COURSE_CONTENT", "COURSE_CONTENT_NOT_AUTHORIZED"
        )
    scope_violation = _scope_contract_violation(
        original, proposal, decision, evidence_text
    )
    if scope_violation is not None:
        subrule, matched, dimensions = scope_violation
        return _ValidationResult(
            "UNSUPPORTED_EXTERNAL_FACT",
            subrule,
            matched_forbidden_atoms=matched,
            scope_mismatch_dimensions=dimensions,
        )
    unsupported_scoped, lexical_only = _scoped_addition_analysis(
        original, proposal, evidence_text
    )
    if unsupported_scoped:
        return _ValidationResult(
            "UNSUPPORTED_EXTERNAL_FACT",
            "SEMANTIC_SCOPED_FACT_NOT_AUTHORIZED",
            added_scoped_atoms=tuple(sorted(unsupported_scoped)),
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )
    if _unsupported_external_addition(original, proposal, evidence_text):
        return _ValidationResult(
            "UNSUPPORTED_EXTERNAL_FACT",
            "EXTERNAL_ASSERTION_MARKER_NOT_AUTHORIZED",
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )

    explicit_protected = [
        constraint
        for constraint in decision.protected_constraints
        if constraint and constraint in original
    ]
    if any(constraint not in proposal for constraint in explicit_protected):
        return _ValidationResult(
            "PROTECTED_VALUE_CHANGED",
            "EXPLICIT_PROTECTED_CONSTRAINT_CHANGED",
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )
    protected = _protected_values(original, decision)
    if any(value not in proposal for value in protected):
        correction_supported = bool(
            rewrite_type is ParagraphJudgmentRewriteType.FACT_CORRECTION
            and has_external_evidence
            and (_numeric_tokens(proposal) - _numeric_tokens(original))
            and not _unsupported_numeric_addition(original, proposal, evidence_text)
        )
        if not correction_supported:
            return _ValidationResult(
                "PROTECTED_VALUE_CHANGED",
                "PROTECTED_VALUE_CHANGED",
                lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
            )
    if not has_external_evidence:
        if _unsupported_internal_addition(original, proposal):
            return _ValidationResult(
                "UNSUPPORTED_EXTERNAL_FACT",
                "FACT_CLOSED_INTERNAL_ADDITION",
                lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
            )
    if _weakens_normative_strength(original, proposal) and not _explicitly_authorizes_normative_change(
        decision,
        has_external_evidence,
    ):
        return _ValidationResult(
            "NORMATIVE_STRENGTH_CHANGED",
            "NORMATIVE_SEMANTIC_STRENGTH_CHANGED",
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )

    if not has_external_evidence:
        normative = re.compile(r"(?:必须|不得|严禁|不低于|不少于|mandatory|must not)")
        if any(marker not in proposal for marker in normative.findall(original)):
            return _ValidationResult(
                "NORMATIVE_STRENGTH_CHANGED",
                "NORMATIVE_MARKER_REMOVED",
                lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
            )
        number_pattern = r"(?<!\w)\d+(?:\.\d+)?%?(?!\w)"
        if set(re.findall(number_pattern, original or "")) != set(
            re.findall(number_pattern, proposal or "")
        ):
            return _ValidationResult(
                "PROTECTED_VALUE_CHANGED",
                "FACT_CLOSED_NUMERIC_VALUE_CHANGED",
                lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
            )
        external_markers = re.compile(r"(?:政策|法规|标准|指南|industry data|official data)", re.I)
        added_external_markers = set(external_markers.findall(proposal)) - set(
            external_markers.findall(original)
        )
        if added_external_markers:
            return _ValidationResult(
                "UNSUPPORTED_EXTERNAL_FACT",
                "FACT_CLOSED_EXTERNAL_MARKER_ADDED",
                lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
            )
    if re.search(r"(?:[，。；：、！？]){3,}|[（\[【][^）\]】]*$", proposal):
        return _ValidationResult(
            "MALFORMED_STRUCTURE",
            "MALFORMED_STRUCTURE",
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )
    if insubstantial:
        return _ValidationResult(
            "INSUBSTANTIVE_OR_NO_OP",
            "INSUBSTANTIVE_OR_NO_OP",
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )
    return _ValidationResult(
        lexical_only_atoms_ignored=tuple(sorted(lexical_only))
    )


def _deterministic_quality_error(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    sources: list[Source] | None = None,
) -> str | None:
    return _deterministic_quality_result(
        original, proposal, decision, sources
    ).reason


def _deterministic_safe_fallback(original: str) -> str:
    """Produce a complete, fact-preserving editorial fallback without an LLM."""

    if not original:
        return "修订文本。"
    lines = original.splitlines(keepends=True)
    for index, line in enumerate(lines):
        ending = "\n" if line.endswith("\n") else ""
        body = line[:-1] if ending else line
        stripped = body.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("|"):
            continue
        prefix = body[: len(body) - len(body.lstrip())]
        content = body.lstrip()
        bullet = ""
        match = re.match(r"(?:[-*+]\s+|\d+[.)、]\s*)", content)
        if match:
            bullet = match.group(0)
            content = content[match.end() :]
        if "；" in content:
            revised = content.replace("；", "。", 1)
        elif "，" in content:
            revised = content.replace("，", "；", 1)
        elif re.search(r"[\u4e00-\u9fff]", content):
            revised = f"具体而言，{content}"
        elif re.search(r"[A-Za-z]", content):
            revised = f"Specifically, {content}"
        else:
            continue
        lines[index] = f"{prefix}{bullet}{revised}{ending}"
        candidate = "".join(lines)
        if candidate != original:
            return candidate
    return original


def _remove_unsupported_units(
    original: str,
    proposal: str,
    validation: _ValidationResult,
) -> str | None:
    atoms = tuple(
        dict.fromkeys(
            [
                *validation.added_scoped_atoms,
                *validation.matched_forbidden_atoms,
            ]
        )
    )
    if not atoms:
        return None
    # Never delete sentence-sized units from structured Markdown.  Earlier
    # behavior could remove a whole bullet/list field merely because one added
    # atom was unsupported, producing outputs such as an empty ``1.`` item.
    # Structured candidates are rejected and handled by the complete-text
    # fallback instead, which preserves every original item.
    if (
        _markdown_structure_issue(original, proposal) is not None
        or _has_markdown_structure(original)
        or _has_markdown_structure(proposal)
    ):
        return None
    units = re.split(r"(?<=[。！？；.!?])|\n", proposal or "")
    kept: list[str] = []
    removed = False
    for unit in units:
        if unit and any(atom in unit for atom in atoms) and unit.strip() not in original:
            removed = True
            continue
        kept.append(unit)
    corrected = "".join(kept).strip()
    return corrected if removed and corrected else None


def _restore_single_numeric_change(original: str, proposal: str) -> str | None:
    removed = _numeric_tokens(original) - _numeric_tokens(proposal)
    added = _numeric_tokens(proposal) - _numeric_tokens(original)
    if len(removed) != 1 or len(added) != 1:
        return None
    old_value = next(iter(removed))
    new_value = next(iter(added))
    match = next(
        (
            row
            for row in _NUMBER_WITH_UNIT_RE.finditer(proposal or "")
            if re.sub(r"\s+", "", row.group(0)).casefold() == new_value
        ),
        None,
    )
    if match is None:
        return None
    original_match = next(
        (
            row.group(0)
            for row in _NUMBER_WITH_UNIT_RE.finditer(original or "")
            if re.sub(r"\s+", "", row.group(0)).casefold() == old_value
        ),
        old_value,
    )
    return f"{proposal[:match.start()]}{original_match}{proposal[match.end():]}"


def _deterministic_candidate_correction(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    sources: list[Source],
    validation: _ValidationResult,
) -> str | None:
    corrected: str | None = None
    if validation.reason == "TITLE_REMOVED":
        title = next(
            (line for line in original.splitlines() if line.strip().startswith("#")),
            "",
        )
        if title and title not in proposal:
            corrected = f"{title}\n{proposal.lstrip()}"
    elif validation.reason in {
        "PROTECTED_VALUE_CHANGED",
        "UNSUPPORTED_NUMERIC_ADDITION",
        "STRICTER_LOCAL_REQUIREMENT_WEAKENED",
    }:
        corrected = _restore_single_numeric_change(original, proposal)
    elif validation.reason in {
        "UNSUPPORTED_EXTERNAL_FACT",
        "UNSUPPORTED_COURSE_CONTENT",
    }:
        corrected = _remove_unsupported_units(original, proposal, validation)
    if not corrected or not corrected.strip():
        return None
    follow_up = _deterministic_quality_result(
        original, corrected, decision, sources
    )
    if follow_up.reason not in {None, "INSUBSTANTIVE_OR_NO_OP"}:
        return None
    return corrected


def _fallback_rewrite_metadata(
    decision: ParagraphJudgmentDecision,
    *,
    original_text: str,
    final_text: str,
    warning: str,
    corrected: bool,
) -> RewriteMetadata:
    assert decision.rewrite_type is not None
    rewrite_type = decision.rewrite_type
    mode = _mode(rewrite_type)
    policy = _policy(rewrite_type)
    return RewriteMetadata(
        paragraph_id=decision.paragraph_id,
        rewrite_type=_public_rewrite_type(decision),
        diagnosis_title=decision.diagnosis_title,
        diagnosis_content=decision.diagnosis_content,
        revision_reason_plan=decision.revision_reason_plan or decision.reason,
        revision_basis=decision.revision_basis or decision.basis,
        applied_change_summary=_final_diff_change_summary(
            original_text,
            final_text,
            decision,
        ),
        applied_change_summary_fallback=True,
        hypothesis_ids=list(
            dict.fromkeys(
                [*decision.internal_claim_ids, *decision.external_task_ids]
            )
        ),
        source_ids=list(decision.source_ids),
        structured_result_ids=list(decision.structured_result_ids),
        decision_reason=decision.reason,
        rewrite_mode=mode,
        quality_status="PASSED_WITH_WARNING",
        quality_grade="CORRECTED" if corrected else "CONSERVATIVE_FALLBACK",
        quality_violations=[warning] if warning else [],
        fallback_used=not corrected,
        claim_type=ClaimType.DESCRIPTIVE_CONTENT,
        rewrite_policy=policy,
        rewrite_execution_kind=RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE,
        search_rewrite_type=rewrite_type.value,
        source_urls=list(decision.source_urls),
        evidence_type=decision.evidence_type.value if decision.evidence_type else "",
        source_confidence=decision.source_confidence.value,
        direct_decision_source="PARAGRAPH_JUDGMENT",
    )


def ensure_zero_drop_rewrites(
    outcome: ParagraphRewriteOutcome,
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
) -> ParagraphRewriteOutcome:
    """Assembly boundary: every final REWRITE owns exactly one non-empty proposal."""

    paragraphs = {row.paragraph_id: row for row in paragraph_list}
    required = {
        paragraph_id: decision
        for paragraph_id, decision in decisions.items()
        if decision.rewrite_required and decision.rewrite_type is not None
    }
    missing = [
        paragraph_id
        for paragraph_id in required
        if not str(outcome.proposed_rewrites.get(paragraph_id) or "").strip()
    ]
    for paragraph_id in missing:
        decision = required[paragraph_id]
        original = paragraphs.get(paragraph_id)
        original_text = original.original_content if original is not None else ""
        final_text = _deterministic_safe_fallback(original_text)
        outcome.proposed_rewrites[paragraph_id] = final_text
        outcome.rewrite_metadata[paragraph_id] = _fallback_rewrite_metadata(
            decision,
            original_text=original_text,
            final_text=final_text,
            warning="ASSEMBLY_ZERO_DROP_FALLBACK",
            corrected=False,
        )
    diagnostics = outcome.diagnostics
    diagnostics["rewrite_zero_drop_invariant_violation_count"] = int(
        diagnostics.get("rewrite_zero_drop_invariant_violation_count", 0)
    ) + len(missing)
    diagnostics["rewrite_fallback_count"] = int(
        diagnostics.get("rewrite_fallback_count", 0)
    ) + len(missing)
    diagnostics["rewrite_call_count"] = len(required)
    diagnostics["rewrite_success_count"] = len(required)
    diagnostics["generated_rewrite_count"] = len(required)
    diagnostics["rewrite_result_drop_count"] = sum(
        not str(outcome.proposed_rewrites.get(paragraph_id) or "").strip()
        for paragraph_id in required
    )
    return outcome


def rewrite_paragraphs(
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
    argument_tree: list[Argument],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient | None,
) -> ParagraphRewriteOutcome:
    """Generate at most one candidate per non-KEEP paragraph decision."""

    outcome = ParagraphRewriteOutcome(
        diagnostics={
            "rewrite_llm_call_count": 0,
            "rewrite_call_count": 0,
            "generated_rewrite_count": 0,
            "substantive_rewrite_count": 0,
            "deterministic_validation_failure_count": 0,
            "rewrite_validation_rejection_count": 0,
            "title_removed_rejection_count": 0,
            "excessive_deletion_rejection_count": 0,
            "core_content_dropped_rejection_count": 0,
            "protected_value_changed_rejection_count": 0,
            "stricter_local_requirement_weakened_rejection_count": 0,
            "unsupported_numeric_addition_rejection_count": 0,
            "unsupported_external_fact_rejection_count": 0,
            "unsupported_course_content_rejection_count": 0,
            "normative_strength_changed_rejection_count": 0,
            "insubstantive_rewrite_rejection_count": 0,
            "malformed_structure_rejection_count": 0,
            "rewrite_success_count": 0,
            "rewrite_max_concurrency": _max_workers(),
            "repair_call_count": 0,
            "legacy_draft_call_count": 0,
            "action_executor_call_count": 0,
            "safe_editorial_call_count": 0,
            "unified_first_apply_count": 0,
            "generic_revision_reason_fallback_count": 0,
            "internal_instruction_conflict_count": sum(
                len(
                    dict(decision.metadata or {}).get(
                        "internal_instruction_conflict_ids", []
                    )
                )
                for decision in decisions.values()
            ),
            "external_no_safe_allowed_claim_count": sum(
                bool(
                    dict(decision.metadata or {}).get(
                        "external_no_safe_allowed_claim"
                    )
                )
                for decision in decisions.values()
            ),
            "scope_region_false_positive_prevented_count": sum(
                int(
                    dict(
                        dict(decision.metadata or {}).get(
                            "evidence_scope_contract", {}
                        )
                    ).get("region_false_positive_prevented_count", 0)
                )
                for decision in decisions.values()
            ),
            "scope_time_false_positive_prevented_count": sum(
                int(
                    dict(
                        dict(decision.metadata or {}).get(
                            "evidence_scope_contract", {}
                        )
                    ).get("time_false_positive_prevented_count", 0)
                )
                for decision in decisions.values()
            ),
            "validator_lexical_only_atom_ignored_count": 0,
            "validator_semantic_external_fact_rejection_count": 0,
            "validator_normative_semantic_change_rejection_count": 0,
            "validator_precision_loss_rejection_count": 0,
            "validation_rejection_samples": [],
            "rewrite_result_drop_count": 0,
            "rewrite_fallback_count": 0,
            "rewrite_validator_warning_count": 0,
            "rewrite_candidate_corrected_count": 0,
            "rewrite_candidate_preserved_after_warning_count": 0,
            "rewrite_zero_drop_invariant_violation_count": 0,
        }
    )
    arguments_by_paragraph: dict[str, list[Argument]] = {}
    for argument in argument_tree:
        arguments_by_paragraph.setdefault(argument.paragraph_id, []).append(argument)

    work = [
        paragraph
        for paragraph in paragraph_list
        if (
            (decision := decisions.get(paragraph.paragraph_id)) is not None
            and decision.rewrite_required
            and decision.rewrite_type is not None
        )
    ]

    def rewrite_one(
        paragraph: ParagraphRecord,
    ) -> tuple[
        str,
        str | None,
        RewriteMetadata | None,
        str | None,
        bool,
        dict[str, object],
    ]:
        decision = decisions.get(paragraph.paragraph_id)
        assert decision is not None and decision.rewrite_type is not None
        rewrite_type = decision.rewrite_type
        sources = _sources(decision, ai_search_bundles)
        mode = _mode(rewrite_type)
        policy = _policy(rewrite_type)
        scope_contract = _scope_contract(decision)
        has_external_evidence = bool(
            (sources or decision.structured_result_ids)
            and (
                scope_contract.get("has_safe_allowed_claim")
                if scope_contract
                else True
            )
        )
        allowed_assertions = [
            str(value)
            for value in scope_contract.get("allowed_evidence_claims", [])
            if value
        ]
        forbidden_assertions = list(
            dict.fromkeys(
                [
                    *decision.protected_constraints,
                    *(
                        str(value)
                        for value in scope_contract.get("forbidden_transfers", [])
                        if value
                    ),
                ]
            )
        )
        action = RewriteActionUnit(
            item_id=(decision.external_task_ids or decision.internal_claim_ids or [paragraph.paragraph_id])[0],
            hypothesis_id=(decision.external_task_ids or decision.internal_claim_ids or [paragraph.paragraph_id])[0],
            target_text="",
            effective_verdict=(
                "supported" if rewrite_type is not ParagraphJudgmentRewriteType.EDITORIAL_REWRITE else "inconclusive"
            ),
            rewrite_mode=mode,
            selected_action=rewrite_type.value,
            rewrite_instruction=decision.rewrite_instruction,
            supporting_citation_ids=list(decision.source_ids),
            allowed_assertions=allowed_assertions,
            forbidden_assertions=forbidden_assertions,
            claim_type=ClaimType.DESCRIPTIVE_CONTENT,
            rewrite_policy=policy,
            rewrite_execution_kind=(
                RewriteExecutionKind.EVIDENCE_REWRITE
                if has_external_evidence
                else RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
            ),
        )
        plan = ParagraphRewritePlan(
            paragraph_id=paragraph.paragraph_id,
            primary_mode=mode,
            rewrite_modes=[mode],
            claim_directions=[ClaimDirection.REVERSE_REVISION_HYPOTHESIS],
            reverse_hypothesis_ids=[*decision.internal_claim_ids, *decision.external_task_ids],
            positive_citation_ids=list(decision.source_ids),
            action_units=[action],
            allowed_assertions=allowed_assertions,
            forbidden_assertions=forbidden_assertions,
            trigger_reasons=[decision.reason],
            certainty_level=RewriteCertainty.MEDIUM,
            diagnosis=[decision.reason],
            selected_actions={action.item_id: rewrite_type.value},
            primary_policy=policy,
            primary_execution_kind=action.rewrite_execution_kind,
        )
        called = False
        provider_error = ""
        proposal: object = ""
        try:
            if llm is None:
                provider_error = "Rewrite LLM is not configured"
            elif hasattr(llm, "rewrite_paragraph"):
                called = True
                proposal = llm.rewrite_paragraph(
                    paragraph=paragraph,
                    decision=decision,
                    sources=sources,
                    session_context=session_context,
                    query_time_range=query_time_range,
                )
            else:
                # Test fakes and external adapters retain the established seam;
                # production full-document wiring uses ``rewrite_paragraph``
                # above, which makes exactly one provider call.
                called = True
                proposal = llm.propose_rewrite(
                    paragraph.paragraph_id,
                    paragraph.summary,
                    paragraph.original_content,
                    list(arguments_by_paragraph.get(paragraph.paragraph_id, [])),
                    sources,
                    session_context,
                    query_time_range,
                    None,
                    {paragraph.paragraph_id: decision.rewrite_instruction or decision.reason},
                    plan,
                )
        except Exception as exc:  # noqa: BLE001
            provider_error = f"{type(exc).__name__}: {exc}"
        applied_change_summary = str(
            getattr(proposal, "applied_change_summary", "") or ""
        ).strip()
        proposal_text = _strip_raw_citation_markers(str(proposal or ""))
        validation = (
            _deterministic_quality_result(
                paragraph.original_content,
                proposal_text,
                decision,
                sources,
            )
            if proposal_text
            else _ValidationResult(
                "EMPTY_REWRITE_CANDIDATE", "EMPTY_REWRITE_CANDIDATE"
            )
        )
        warning = provider_error or str(validation.reason or "")
        corrected = False
        fallback_applied = False
        candidate_preserved = False
        final_text = proposal_text
        if warning:
            if (
                validation.reason == "INSUBSTANTIVE_OR_NO_OP"
                and proposal_text
                and proposal_text != paragraph.original_content
            ):
                candidate_preserved = True
            else:
                corrected_text = (
                    _deterministic_candidate_correction(
                        paragraph.original_content,
                        proposal_text,
                        decision,
                        sources,
                        validation,
                    )
                    if proposal_text
                    else None
                )
                if corrected_text:
                    if corrected_text == paragraph.original_content:
                        final_text = _deterministic_safe_fallback(
                            paragraph.original_content
                        )
                        fallback_applied = True
                    else:
                        final_text = corrected_text
                        corrected = True
                else:
                    final_text = _deterministic_safe_fallback(
                        paragraph.original_content
                    )
                    fallback_applied = True
        validation_diagnostic = {
            "validator_subrule": validation.subrule,
            "added_numeric_atoms": list(validation.added_numeric_atoms)[:8],
            "added_scoped_atoms": list(validation.added_scoped_atoms)[:8],
            "matched_forbidden_atoms": list(validation.matched_forbidden_atoms)[:8],
            "scope_mismatch_dimensions": list(validation.scope_mismatch_dimensions)[:8],
            "lexical_only_atoms_ignored": list(
                validation.lexical_only_atoms_ignored
            )[:8],
            "fact_closed": bool(scope_contract.get("fact_closed")),
            "has_safe_allowed_claim": bool(
                scope_contract.get("has_safe_allowed_claim")
            ),
            "route": "internal"
            if rewrite_type is ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
            else "external",
            "rewrite_type": rewrite_type.value,
            "validation_reason": warning,
            "provider_error": provider_error,
            "fallback_applied": fallback_applied,
            "candidate_corrected": corrected,
            "candidate_preserved_after_warning": candidate_preserved,
        }
        if warning:
            metadata = _fallback_rewrite_metadata(
                decision,
                original_text=paragraph.original_content,
                final_text=final_text,
                warning=warning,
                corrected=corrected,
            )
            if candidate_preserved:
                metadata = metadata.model_copy(
                    update={
                        "fallback_used": False,
                        "quality_grade": "CANDIDATE_PRESERVED",
                        "applied_change_summary": applied_change_summary
                        or _fallback_applied_change_summary(
                            paragraph.original_content,
                            final_text,
                            decision,
                        ),
                        "applied_change_summary_fallback": not bool(
                            applied_change_summary
                        ),
                    }
                )
        else:
            applied_change_summary_fallback = not bool(applied_change_summary)
            if applied_change_summary_fallback:
                applied_change_summary = _fallback_applied_change_summary(
                    paragraph.original_content,
                    final_text,
                    decision,
                )
            metadata = RewriteMetadata(
                paragraph_id=paragraph.paragraph_id,
                rewrite_type=_public_rewrite_type(decision),
                diagnosis_title=decision.diagnosis_title,
                diagnosis_content=decision.diagnosis_content,
                revision_reason_plan=decision.revision_reason_plan or decision.reason,
                revision_basis=decision.revision_basis or decision.basis,
                applied_change_summary=applied_change_summary,
                applied_change_summary_fallback=applied_change_summary_fallback,
                hypothesis_ids=list(dict.fromkeys([*decision.internal_claim_ids, *decision.external_task_ids])),
                source_ids=list(decision.source_ids),
                structured_result_ids=list(decision.structured_result_ids),
                decision_reason=decision.reason,
                rewrite_mode=mode,
                quality_status="PASSED",
                quality_grade="SUBSTANTIVE",
                claim_type=ClaimType.DESCRIPTIVE_CONTENT,
                rewrite_policy=policy,
                rewrite_execution_kind=action.rewrite_execution_kind,
                search_rewrite_type=rewrite_type.value,
                source_urls=list(decision.source_urls),
                evidence_type=decision.evidence_type.value if decision.evidence_type else "",
                source_confidence=decision.source_confidence.value,
                direct_decision_source="PARAGRAPH_JUDGMENT",
            )
        return (
            paragraph.paragraph_id,
            final_text,
            metadata,
            warning or None,
            called,
            validation_diagnostic,
        )

    if len(work) <= 1 or _max_workers() == 1:
        results = [rewrite_one(paragraph) for paragraph in work]
    else:
        workers = min(_max_workers(), len(work))
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="paragraph-rewrite",
        ) as executor:
            futures = [
                executor.submit(copy_context().run, rewrite_one, paragraph)
                for paragraph in work
            ]
            # Resolve in submission order so result projection stays stable.
            results = [future.result() for future in futures]

    for paragraph_id, proposal, metadata, error, called, validation_diagnostic in results:
        outcome.diagnostics["rewrite_call_count"] = (
            int(outcome.diagnostics["rewrite_call_count"]) + 1
        )
        if called:
            outcome.diagnostics["rewrite_llm_call_count"] = (
                int(outcome.diagnostics["rewrite_llm_call_count"]) + 1
            )
        outcome.diagnostics["validator_lexical_only_atom_ignored_count"] = int(
            outcome.diagnostics["validator_lexical_only_atom_ignored_count"]
        ) + len(validation_diagnostic.get("lexical_only_atoms_ignored", []))
        if error is not None:
            outcome.diagnostics["rewrite_validator_warning_count"] = int(
                outcome.diagnostics["rewrite_validator_warning_count"]
            ) + 1
            rejection_counter = _VALIDATION_REJECTION_COUNTERS.get(error)
            if rejection_counter is not None:
                outcome.diagnostics["deterministic_validation_failure_count"] = (
                    int(outcome.diagnostics["deterministic_validation_failure_count"]) + 1
                )
                outcome.diagnostics["rewrite_validation_rejection_count"] = (
                    int(outcome.diagnostics["rewrite_validation_rejection_count"]) + 1
                )
                if rejection_counter != "rewrite_validation_rejection_count":
                    outcome.diagnostics[rejection_counter] = (
                        int(outcome.diagnostics[rejection_counter]) + 1
                    )
                subrule = str(validation_diagnostic.get("validator_subrule") or "")
                if error == "UNSUPPORTED_EXTERNAL_FACT":
                    outcome.diagnostics[
                        "validator_semantic_external_fact_rejection_count"
                    ] = int(
                        outcome.diagnostics[
                            "validator_semantic_external_fact_rejection_count"
                        ]
                    ) + 1
                if error == "NORMATIVE_STRENGTH_CHANGED":
                    outcome.diagnostics[
                        "validator_normative_semantic_change_rejection_count"
                    ] = int(
                        outcome.diagnostics[
                            "validator_normative_semantic_change_rejection_count"
                        ]
                    ) + 1
                if subrule == "PRECISE_REQUIREMENT_BECAME_VAGUE":
                    outcome.diagnostics[
                        "validator_precision_loss_rejection_count"
                    ] = int(
                        outcome.diagnostics[
                            "validator_precision_loss_rejection_count"
                        ]
                    ) + 1
                samples = list(
                    outcome.diagnostics.get("validation_rejection_samples", [])
                )
                if len(samples) < 20:
                    samples.append(
                        {
                            "paragraph_id": paragraph_id,
                            "validation_reason": error,
                            **validation_diagnostic,
                        }
                    )
                    outcome.diagnostics["validation_rejection_samples"] = samples
            else:
                samples = list(
                    outcome.diagnostics.get("validation_rejection_samples", [])
                )
                if len(samples) < 20:
                    samples.append(
                        {
                            "paragraph_id": paragraph_id,
                            "validation_reason": error,
                            **validation_diagnostic,
                        }
                    )
                    outcome.diagnostics["validation_rejection_samples"] = samples
        if validation_diagnostic.get("fallback_applied"):
            outcome.diagnostics["rewrite_fallback_count"] = int(
                outcome.diagnostics["rewrite_fallback_count"]
            ) + 1
        if validation_diagnostic.get("candidate_corrected"):
            outcome.diagnostics["rewrite_candidate_corrected_count"] = int(
                outcome.diagnostics["rewrite_candidate_corrected_count"]
            ) + 1
        if validation_diagnostic.get("candidate_preserved_after_warning"):
            outcome.diagnostics[
                "rewrite_candidate_preserved_after_warning_count"
            ] = int(
                outcome.diagnostics[
                    "rewrite_candidate_preserved_after_warning_count"
                ]
            ) + 1
        assert proposal is not None and metadata is not None
        outcome.proposed_rewrites[paragraph_id] = proposal
        outcome.rewrite_metadata[paragraph_id] = metadata
        if metadata.applied_change_summary_fallback:
            outcome.diagnostics["generic_revision_reason_fallback_count"] = (
                int(outcome.diagnostics["generic_revision_reason_fallback_count"])
                + 1
            )
        outcome.diagnostics["generated_rewrite_count"] = (
            int(outcome.diagnostics["generated_rewrite_count"]) + 1
        )
        outcome.diagnostics["substantive_rewrite_count"] = (
            int(outcome.diagnostics["substantive_rewrite_count"]) + 1
        )
        outcome.diagnostics["rewrite_success_count"] = (
            int(outcome.diagnostics["rewrite_success_count"]) + 1
        )
    return ensure_zero_drop_rewrites(
        outcome,
        decisions=decisions,
        paragraph_list=paragraph_list,
    )


__all__ = [
    "ParagraphRewriteOutcome",
    "ensure_zero_drop_rewrites",
    "rewrite_paragraphs",
]
