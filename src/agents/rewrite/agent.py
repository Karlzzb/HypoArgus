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
    "建议", "鼓励", "宜", "可", "recommended", "encouraged", "should", "participate in",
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
    r"(?<![\w.])\d+(?:\.\d+)?(?:\s*[–—~-]\s*\d+(?:\.\d+)?)?"
    r"\s*(?:%|credits?|class\s*hours?|hours?|weeks?|months?|years?|times?|"
    r"学分|课时|学时|小时|周|个月|月|年|人|次|元|万元|条|项|个|名|家|份)?(?![\w.])",
    re.I,
)
_DATE_ATOM_RE = re.compile(
    r"(?:\d{4}年(?:\d{1,2}月(?:\d{1,2}日)?)?|\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?)"
)
_VERSION_ATOM_RE = re.compile(r"(?<![\w.])(?:v(?:ersion)?\s*)?\d+(?:\.\d+){1,3}(?![\w.])", re.I)
_CHINESE_NUMBER_UNIT_RE = re.compile(
    r"[零一二三四五六七八九十百千万两]+\s*(?:%|学分|课时|学时|小时|周|个月|月|年|人|次|元|万元|条|项|个|名|家|份)"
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


@dataclass
class ParagraphRewriteOutcome:
    proposed_rewrites: dict[str, str] = field(default_factory=dict)
    rewrite_metadata: dict[str, RewriteMetadata] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)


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
    return text if len(text) <= limit else f"{text[:limit].rstrip('，。；：、 ')}……"


def _fallback_applied_change_summary(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
) -> str:
    """Describe an accepted plain-text Rewrite without inventing a change."""

    original_excerpt = _explanation_excerpt(original)
    proposal_excerpt = _explanation_excerpt(proposal)
    plan = _explanation_excerpt(
        decision.revision_reason_plan
        or decision.rewrite_instruction
        or decision.reason,
        78,
    )
    constraints = "、".join(
        _explanation_excerpt(value, 32)
        for value in decision.protected_constraints[:2]
        if value
    )
    preserved = (
        f"受保护内容“{constraints}”保持不变"
        if constraints
        else "原文主体、明确数值及规范强度均未被扩大或削弱"
    )
    return (
        f"原文以“{original_excerpt}”展开；本次按照“{plan or '既定修订要求'}”完成实际修改，"
        f"最终表述调整为“{proposal_excerpt}”。{preserved}。"
    )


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
    return original_strong and (not proposal_strong or proposal_weak)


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
    allowed_claims = [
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
            *(f"{source.title or ''} {source.snippet}" for source in sources),
            *allowed_claims,
            *(
                " ".join(
                    str(row.get(key) or "")
                    for key in (
                        "result_summary",
                        "query_summary",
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
    atoms = set(_REGION_ATOM_RE.findall(text))
    atoms.update(marker for marker in _REGION_ATOM_NAMES if marker in text)
    atoms.update(marker for marker in _EDUCATION_ATOMS if marker in text)
    atoms.update(marker for marker in _INSTITUTION_ATOMS if marker in text)
    atoms.update(marker for marker in _MANAGEMENT_ATOMS if marker in text)
    atoms.update(match.group(0) for match in _NAMED_SCOPE_ATOM_RE.finditer(text))
    return {atom.strip() for atom in atoms if atom.strip()}


def _atom_supported(atom: str, evidence_text: str) -> bool:
    atom_folded = re.sub(r"\s+", "", atom or "").casefold()
    evidence_folded = re.sub(r"\s+", "", evidence_text or "").casefold()
    if atom_folded and atom_folded in evidence_folded:
        return True
    core = re.sub(
        r"(?:委员会|协会|大学|学院|学校|研究院|岗位|角色|类别|专业|证书|"
        r"机制|制度|程序|规则|办法|条例|规定|意见|指南|标准)$",
        "",
        atom_folded,
    )
    if len(core) >= 2 and core in evidence_folded:
        return True
    for separator in ("显示", "包括", "涉及", "设置", "建立", "新增", "采用", "组织", "面向", "依据"):
        if separator in core:
            tail = core.rsplit(separator, 1)[-1]
            if len(tail) >= 2 and tail in evidence_folded:
                return True
    return False


def _unsupported_scoped_addition(
    original: str,
    proposal: str,
    evidence_text: str,
) -> bool:
    added = _scoped_factual_atoms(proposal) - _scoped_factual_atoms(original)
    return any(not _atom_supported(atom, evidence_text) for atom in added)


def _new_markers(original: str, proposal: str, markers: tuple[str, ...]) -> set[str]:
    original_folded = (original or "").casefold()
    proposal_folded = (proposal or "").casefold()
    return {
        marker
        for marker in markers
        if marker.casefold() in proposal_folded and marker.casefold() not in original_folded
    }


def _violates_scope_contract(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    evidence_text: str,
) -> bool:
    contract = _scope_contract(decision)
    if not contract:
        return False
    constraints = dict(contract.get("scope_constraints") or {})
    original_folded = (original or "").casefold()
    proposal_folded = (proposal or "").casefold()
    for atom in contract.get("forbidden_atoms", []):
        value = str(atom or "").casefold()
        if value and value in proposal_folded and value not in original_folded:
            return True

    added_normative = _new_markers(original, proposal, _NORMATIVE_ATOMS)
    if added_normative and not bool(constraints.get("allow_normative_transfer")):
        return True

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
                return True

    authority = str(constraints.get("policy_authority") or "")
    if authority in {"school_example", "industry_practice", "public_reference"}:
        added_scoped = _scoped_factual_atoms(proposal) - _scoped_factual_atoms(original)
        for atom in added_scoped:
            if not _atom_supported(atom, evidence_text):
                continue
            clause = next(
                (row for row in re.split(r"[。！？；\n]+", proposal or "") if atom in row),
                "",
            )
            if clause and not any(
                marker in clause
                for marker in ("案例", "示例", "参考", "该校", "该地", "来源", "外部", "某大学", "某学院")
            ):
                return True

    structured = list(contract.get("structured_evidence") or [])
    if structured:
        if _new_markers(original, proposal, _GENERALIZATION_ATOMS):
            return True
        if _new_markers(original, proposal, _TREND_ATOMS) and not bool(
            constraints.get("allow_time_trend")
        ):
            return True
        structured_evidence = " ".join(
            " ".join(str(value) for value in row.values())
            for row in structured
            if isinstance(row, dict)
        )
        added_scoped = _scoped_factual_atoms(proposal) - _scoped_factual_atoms(original)
        if any(not _atom_supported(atom, structured_evidence) for atom in added_scoped):
            return True
    return False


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


def _deterministic_quality_error(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    sources: list[Source] | None = None,
) -> str | None:
    """Validate the single Rewrite result without another model call."""

    rewrite_type = decision.rewrite_type
    if rewrite_type is None:
        return "MISSING_REWRITE_TYPE"
    has_external_evidence = bool(sources or decision.structured_result_ids)
    evidence_text = _evidence_text(decision, list(sources or []))
    if (
        rewrite_type
        in {
            ParagraphJudgmentRewriteType.FACT_CORRECTION,
            ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
        }
        and not has_external_evidence
    ):
        return "EVIDENCE_REWRITE_WITHOUT_EVIDENCE"
    if not _is_substantive(original, proposal, rewrite_type):
        return "INSUBSTANTIVE_OR_NO_OP"

    original_compact = "".join((original or "").split())
    proposal_compact = "".join((proposal or "").split())
    if len(original_compact) >= 40 and len(proposal_compact) < int(len(original_compact) * 0.6):
        return "EXCESSIVE_DELETION"

    original_lines = [line.strip() for line in (original or "").splitlines() if line.strip()]
    if original_lines and original_lines[0].startswith("#"):
        if original_lines[0] not in (proposal or ""):
            return "TITLE_REMOVED"

    if _drops_core_content(original, proposal):
        return "CORE_CONTENT_DROPPED"
    if _weakens_stricter_local_requirement(original, proposal):
        return "STRICTER_LOCAL_REQUIREMENT_WEAKENED"
    if _unsupported_numeric_addition(original, proposal, evidence_text):
        return "UNSUPPORTED_NUMERIC_ADDITION"
    if _unsupported_course_content(original, proposal, evidence_text):
        return "UNSUPPORTED_COURSE_CONTENT"
    if _violates_scope_contract(original, proposal, decision, evidence_text):
        return "UNSUPPORTED_EXTERNAL_FACT"
    if _unsupported_scoped_addition(original, proposal, evidence_text):
        return "UNSUPPORTED_EXTERNAL_FACT"
    if _unsupported_external_addition(original, proposal, evidence_text):
        return "UNSUPPORTED_EXTERNAL_FACT"

    explicit_protected = [
        constraint
        for constraint in decision.protected_constraints
        if constraint and constraint in original
    ]
    if any(constraint not in proposal for constraint in explicit_protected):
        return "PROTECTED_VALUE_CHANGED"
    protected = _protected_values(original, decision)
    if any(value not in proposal for value in protected):
        correction_supported = bool(
            rewrite_type is ParagraphJudgmentRewriteType.FACT_CORRECTION
            and has_external_evidence
            and (_numeric_tokens(proposal) - _numeric_tokens(original))
            and not _unsupported_numeric_addition(original, proposal, evidence_text)
        )
        if not correction_supported:
            return "PROTECTED_VALUE_CHANGED"
    if not has_external_evidence:
        if _unsupported_internal_addition(original, proposal):
            return "UNSUPPORTED_EXTERNAL_FACT"
    if _weakens_normative_strength(original, proposal) and not _explicitly_authorizes_normative_change(
        decision,
        has_external_evidence,
    ):
        return "NORMATIVE_STRENGTH_CHANGED"

    if not has_external_evidence:
        normative = re.compile(r"(?:必须|不得|严禁|不低于|不少于|mandatory|must not)")
        if any(marker not in proposal for marker in normative.findall(original)):
            return "NORMATIVE_STRENGTH_CHANGED"
        number_pattern = r"(?<!\w)\d+(?:\.\d+)?%?(?!\w)"
        if set(re.findall(number_pattern, original or "")) != set(
            re.findall(number_pattern, proposal or "")
        ):
            return "PROTECTED_VALUE_CHANGED"
        external_markers = re.compile(r"(?:政策|法规|标准|指南|industry data|official data)", re.I)
        added_external_markers = set(external_markers.findall(proposal)) - set(
            external_markers.findall(original)
        )
        if added_external_markers:
            return "UNSUPPORTED_EXTERNAL_FACT"
    if re.search(r"(?:[，。；：、！？]){3,}|[（\[【][^）\]】]*$", proposal):
        return "MALFORMED_STRUCTURE"
    return None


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
    ) -> tuple[str, str | None, RewriteMetadata | None, str | None, bool]:
        decision = decisions.get(paragraph.paragraph_id)
        assert decision is not None and decision.rewrite_type is not None
        rewrite_type = decision.rewrite_type
        if (
            rewrite_type
            in {
                ParagraphJudgmentRewriteType.FACT_CORRECTION,
                ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
            }
            and not (decision.source_ids or decision.structured_result_ids)
        ):
            return (
                paragraph.paragraph_id,
                None,
                None,
                "EVIDENCE_REWRITE_WITHOUT_EVIDENCE",
                False,
            )
        if llm is None:
            return (
                paragraph.paragraph_id,
                None,
                None,
                "Rewrite LLM is not configured",
                False,
            )
        sources = _sources(decision, ai_search_bundles)
        if (
            rewrite_type
            in {
                ParagraphJudgmentRewriteType.FACT_CORRECTION,
                ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT,
            }
            and not (sources or decision.structured_result_ids)
        ):
            return (
                paragraph.paragraph_id,
                None,
                None,
                "EVIDENCE_REWRITE_WITHOUT_EVIDENCE",
                False,
            )
        mode = _mode(rewrite_type)
        policy = _policy(rewrite_type)
        has_external_evidence = bool(sources or decision.structured_result_ids)
        scope_contract = _scope_contract(decision)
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
        try:
            if hasattr(llm, "rewrite_paragraph"):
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
            return (
                paragraph.paragraph_id,
                None,
                None,
                f"{type(exc).__name__}: {exc}",
                True,
            )
        applied_change_summary = str(
            getattr(proposal, "applied_change_summary", "") or ""
        ).strip()
        proposal_text = _strip_raw_citation_markers(str(proposal or ""))
        validation_error = _deterministic_quality_error(
            paragraph.original_content,
            proposal_text,
            decision,
            sources,
        )
        if validation_error is not None:
            return (
                paragraph.paragraph_id,
                None,
                None,
                validation_error,
                True,
            )
        applied_change_summary_fallback = not bool(applied_change_summary)
        if applied_change_summary_fallback:
            applied_change_summary = _fallback_applied_change_summary(
                paragraph.original_content,
                proposal_text,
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
        return paragraph.paragraph_id, proposal_text, metadata, None, True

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

    for paragraph_id, proposal, metadata, error, called in results:
        if called:
            outcome.diagnostics["rewrite_llm_call_count"] = (
                int(outcome.diagnostics["rewrite_llm_call_count"]) + 1
            )
            outcome.diagnostics["rewrite_call_count"] = (
                int(outcome.diagnostics["rewrite_call_count"]) + 1
            )
        if error is not None:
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
            else:
                outcome.errors.append(f"[rewrite] {paragraph_id}: {error}")
            continue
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
    return outcome


__all__ = ["ParagraphRewriteOutcome", "rewrite_paragraphs"]
