"""The only prose-generating stage in the simplified full-document graph."""

from __future__ import annotations

import json
import os
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from agents.rewrite_loop.contract import (
    ParagraphRewritePlan,
    RewriteActionUnit,
    RewriteLlmClient,
    RewriteMetadata,
    RewriteRepairRequest,
    RewriteRepairSettings,
    ValidationAffectedSpan,
    ValidationRoute,
    ValidationRouterResult,
)
from domain import (
    AISearchEvidenceBundle,
    Argument,
    ClaimDirection,
    ClaimType,
    EvidenceClaim,
    EvidenceClaimAdmission,
    EvidenceOutcome,
    Hypothesis,
    ParagraphJudgmentDecision,
    ParagraphJudgmentRewriteType,
    ParagraphRecord,
    RewriteCertainty,
    RewriteExecutionKind,
    RewriteMode,
    RewritePolicy,
    RewriteActionType,
    RewriteActionContract,
    RewriteActionOrigin,
    SemanticAcceptancePredicate,
    SemanticCitationObligation,
    SemanticMateriality,
    SemanticPatchEnvelope,
    SemanticPredicateType,
    SemanticRevisionContract,
    SemanticRevisionExecution,
    SemanticRevisionVerification,
    SemanticSpanPatch,
    SemanticTargetSpan,
    SemanticVerificationStatus,
    SessionContext,
    TimeRange,
)
from agents.retrieval.source_quality import (
    source_applicability_reason,
    source_claim_admission,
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
    "PROTECTED_COURSE_ATTRIBUTE_CHANGED": "protected_course_attribute_rejection_count",
    "PROTECTED_FORM_FIELD_FILLED": "protected_form_field_rejection_count",
    "ACTION_INCOMPLETE": "action_incomplete_rejection_count",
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
_SEARCH_PROCESS_LANGUAGE_RE = re.compile(
    r"(?:未(?:找到|发现|检索到).{0,12}(?:证据|依据)|证据不足|无直接证据|"
    r"外部(?:权威)?资料.{0,12}(?:未能|不能)(?:提供)?(?:具体)?(?:支持|反驳|证据)|"
    r"外部(?:权威)?资料.{0,12}(?:可参考|可用于).{0,16}(?:完善|补充|修订|调整)|"
    r"(?:根据|基于)当前[^。；]{0,16}政策文件的解读|"
    r"外部(?:规则|来源|证据).{0,8}(?:不适用|不适用于)|不适用于其他学校|"
    r"需要(?:本地|进一步).{0,8}(?:核验|验证)|检索结果|搜索结果)",
    re.I,
)
_UNSUPPORTED_ATTRIBUTION_RE = re.compile(
    r"(?:根据|参考|借鉴|依据|按照|基于)《[^》]{2,80}》|"
    r"(?:根据|参考|借鉴|依据|按照|基于)[^。；]{0,40}(?:高校|院校|学校|机构|地区|政策|文件|标准|案例|经验|做法|资料|成果)|"
    r"(?:其他|外部)(?:高校|院校|学校|机构)的(?:成功)?(?:案例|经验|做法|课程标准|标准)",
    re.I,
)
_DOCUMENT_META_LANGUAGE_RE = re.compile(
    r"(?:根据|按照|依据)(?:本方案|本培养方案)[，,:：]?|"
    r"(?:本方案|本培养方案)(?:现有范围内|中)?|"
    r"保持(?:现有|当前|原有)(?:课程|安排|设置|内容)[^。；]{0,12}(?:不变|保留)|"
    r"确保(?:原有|现有|当前)[^。；]{0,16}(?:不变|保留)|"
    r"(?:与上下文一致的术语|统一目标术语|目标术语|正确术语|修正后的术语|带书名号的)|"
    r"将[‘“\"'][^’”\"']+[’”\"'](?:统一|修改|替换)为[‘“\"']|"
    r"(?:添加|补充)[^。；]{0,24}(?:结束标签|闭合标签)|以保持术语的?一致性",
    re.I,
)
_RAW_SOURCE_RESIDUE_RE = re.compile(
    r"(?:记者\s|通讯员\s|责任编辑|来源[:：]|原标题[:：]|点击查看|上一篇|下一篇|"
    r"版权所有|ICP备|https?://|www\.)",
    re.I,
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
_COURSE_ATTRIBUTE_TOKENS = ("必修", "选修", "限选", "任选", "required", "elective")
_EMPTY_FORM_FIELD_RE = re.compile(
    r"(?:签名|签字|盖章|印章|审批|审核|负责人|日期|年\s*月\s*日)\s*[:：]?\s*"
    r"(?:[_＿—\-\s]{2,}|[|｜]\s*[|｜]|$)",
    re.I | re.M,
)
_NON_EXECUTABLE_ACTION_TYPES = frozenset(
    {
        RewriteActionType.PRESERVE_VALUE,
        RewriteActionType.PRESERVE_COURSE_ATTRIBUTE,
        RewriteActionType.PROTECT_FIELD,
    }
)


@dataclass
class ParagraphRewriteOutcome:
    proposed_rewrites: dict[str, str] = field(default_factory=dict)
    rewrite_metadata: dict[str, RewriteMetadata] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)
    rewrite_route: dict[str, str] = field(default_factory=dict)
    validation_route: dict[str, str] = field(default_factory=dict)
    repair_reason_codes: dict[str, list[str]] = field(default_factory=dict)
    repair_action_ids: dict[str, list[str]] = field(default_factory=dict)
    repair_origin_task_ids: dict[str, list[str]] = field(default_factory=dict)
    rewrite_repair_attempt_count: int = 0
    evidence_repair_attempt_count: int = 0
    recovered_citations: dict[str, list[Source]] = field(default_factory=dict)


@dataclass(frozen=True)
class _ValidationResult:
    reason: str | None = None
    subrule: str = ""
    added_numeric_atoms: tuple[str, ...] = ()
    added_scoped_atoms: tuple[str, ...] = ()
    matched_forbidden_atoms: tuple[str, ...] = ()
    scope_mismatch_dimensions: tuple[str, ...] = ()
    lexical_only_atoms_ignored: tuple[str, ...] = ()


@dataclass(frozen=True)
class _ExactExecution:
    text: str
    applied_action_ids: tuple[str, ...] = ()
    materializations: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class _PhysicalSpanPlan:
    decision: ParagraphJudgmentDecision
    overlap_detected_count: int = 0
    overlap_merged_count: int = 0
    overlap_unresolved_count: int = 0


@dataclass(frozen=True)
class _ExecutionEvidence:
    declared: bool = False
    applied_action_ids: tuple[str, ...] = ()
    uncompleted_action_ids: tuple[str, ...] = ()
    action_materializations: tuple[dict[str, str], ...] = ()
    claim_materializations: tuple[dict[str, str], ...] = ()
    self_check: dict[str, bool] = field(default_factory=dict)


_ACTION_ORDER = {
    RewriteActionType.FIX_TYPO: 0,
    RewriteActionType.NORMALIZE_TERM: 0,
    RewriteActionType.REMOVE_DUPLICATION: 1,
    RewriteActionType.RESOLVE_INTERNAL_CONFLICT: 2,
    RewriteActionType.REPAIR_STRUCTURE: 3,
    RewriteActionType.FACT_CORRECTION: 4,
    RewriteActionType.INSERT_EVIDENCE: 4,
    RewriteActionType.STRENGTHEN_WITH_EVIDENCE: 4,
    RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS: 4,
    RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT: 4,
    RewriteActionType.NARROW_CLAIM: 4,
    RewriteActionType.STATE_EVIDENCE_BOUNDARY: 4,
    RewriteActionType.ADD_SCOPE_BOUNDARY: 4,
    RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION: 4,
    RewriteActionType.LINK_EXISTING_REQUIREMENTS: 4,
    RewriteActionType.RESTRUCTURE_SENTENCE: 5,
}


def _action_order_key(action: RewriteActionUnit) -> tuple[int, int, str]:
    priority = 0 if action.priority.value == "PRIMARY" else 1
    return (_ACTION_ORDER.get(action.action_type, 6), priority, action.item_id)


def _expected_literal(action_type: RewriteActionType, expected_change: str) -> str:
    expected = (expected_change or "").strip()
    if action_type in {RewriteActionType.FIX_TYPO, RewriteActionType.NORMALIZE_TERM}:
        replacement = re.search(
            r"(?:改为|更正为|替换为|修改为|统一为)\s*[‘“\"']?([^’”\"'；。]+)", expected
        )
        return (replacement.group(1) if replacement else expected).strip(" ‘“\"'’”")
    if action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT:
        replacement = re.search(
            r"(?:修正|更正|调整)[^。；]{0,48}?(?:为|至)\s*"
            r"(\d+(?:\.\d+)?\s*(?:学分|学时|课时|小时|周|月|年|%))|"
            r"(?:总(?:计|学分)(?:为|至))\s*"
            r"(\d+(?:\.\d+)?\s*(?:学分|学时|课时|小时|周|月|年|%))",
            expected,
        )
        if replacement:
            return next(
                value.replace(" ", "")
                for value in replacement.groups()
                if value
            )
        return ""
    return ""


def _expected_replacement_pair(expected_change: str) -> tuple[str, str] | None:
    """Extract an explicit local ``old -> new`` term replacement."""

    match = re.search(
        r"(?:将|把)\s*[‘“\"'](?P<old>[^’”\"']{1,80})[’”\"']"
        r"[^。；]{0,40}?(?:改为|更正为|替换为|修改为|统一为)\s*"
        r"[‘“\"'](?P<new>[^’”\"']{1,80})[’”\"']",
        expected_change or "",
    )
    if match is None:
        return None
    old = match.group("old").strip()
    new = match.group("new").strip()
    return (old, new) if old and new and old != new else None


def _expected_total_literal(expected_change: str) -> str:
    """Return an explicitly requested paragraph/module total."""

    match = re.search(
        r"(?:总学分|学分总计|总计学分)[^。；]{0,24}?(?:修正|更正|调整|改)?为?\s*"
        r"(?P<total>\d+(?:\.\d+)?\s*学分)",
        expected_change or "",
    )
    return match.group("total").replace(" ", "") if match else ""


def _replace_last_explicit_credit_total(text: str, total: str) -> str:
    """Replace only the terminal ``共 N 学分`` when Judgment names a total."""

    matches = list(re.finditer(r"共\s*\d+(?:\.\d+)?\s*学分", text))
    if not matches or not total:
        return text
    match = matches[-1]
    replacement = f"共{total}"
    if match.group(0).replace(" ", "") == replacement:
        return text
    return f"{text[:match.start()]}{replacement}{text[match.end():]}"


def _remove_entire_target_requested(expected_change: str) -> bool:
    """Recognise an explicit Judgment instruction to delete the whole target."""

    value = re.sub(r"\s+", "", expected_change or "")
    return bool(
        re.search(r"(?:删除|移除|删去)(?:该|此|上述|重复(?:的)?)?(?:整句|句子|表述|内容)", value)
        or re.search(r"(?:删除|移除|删去)重复的句子", value)
        or re.search(
            r"(?:删除|移除|删去).{0,32}(?:完全相同|重复).{0,24}(?:条款|要求|目标|文本|段落)",
            value,
        )
    )


def _completion_test(action: RewriteActionUnit) -> str:
    if action.action_type in {RewriteActionType.FIX_TYPO, RewriteActionType.NORMALIZE_TERM}:
        return "target_text absent and expected_text present"
    if action.action_type is RewriteActionType.REMOVE_DUPLICATION:
        return "target occurrence count reduced to one"
    if action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT:
        return "old total absent, deterministic total present, component values preserved"
    if action.action_type in {
        RewriteActionType.FACT_CORRECTION,
        RewriteActionType.INSERT_EVIDENCE,
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
    }:
        return "authorized claim semantics present in final target region"
    return "target region substantively revised and all protected facts preserved"


def _resolved_expected_change(action_type: RewriteActionType, expected_change: str) -> str:
    """Remove conditional Judgment prose before it reaches Rewrite."""

    expected = (expected_change or "").strip()
    if not re.search(r"(?:如果|若|可能|可以考虑|视情况|if\b|possibly|consider)", expected, re.I):
        return expected
    if action_type is RewriteActionType.RESTRUCTURE_SENTENCE:
        return "仅重组目标句已有事实，明确主谓和衔接；不得新增示例、标准、机制或外部事实"
    if action_type in {
        RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
        RewriteActionType.ADD_SCOPE_BOUNDARY,
        RewriteActionType.STATE_EVIDENCE_BOUNDARY,
    }:
        return "仅用原文已有主体和事实改写目标句，不写入检索、证据或适用性说明"
    return "执行已确定的目标动作；不得根据条件分支新增原文或准入 Claim 之外的事实"


def _remove_duplicate_in_logical_unit(text: str, target: str) -> str | None:
    parts = re.split(r"(</p>|[。；\n])", text, flags=re.I)
    for index in range(0, len(parts), 2):
        part = parts[index]
        if part.count(target) <= 1:
            continue
        first_end = part.find(target) + len(target)
        head, tail = part[:first_end], part[first_end:]
        tail, count = re.subn(
            rf"\s*[、，,]\s*{re.escape(target)}",
            "",
            tail,
        )
        if count:
            parts[index] = f"{head}{tail}"
            return "".join(parts)
    if target and text.count(target) > 1:
        duplicate_index = text.find(target, text.find(target) + len(target))
        if duplicate_index >= 0:
            return f"{text[:duplicate_index]}{text[duplicate_index + len(target):]}"
    return None


_DUPLICATE_ATOM_SEPARATOR_RE = re.compile(r"[、，,；;。\r\n]+")


def _duplicate_atom_for_action(original: str, target: str) -> str:
    """Resolve the exact repeated unit without treating a composite span as it.

    Judgment may correctly anchor the whole affected list.  Completion and
    deterministic execution, however, must count the repeated list atom, not
    that once-occurring anchor.  An ambiguous composite target deliberately
    resolves to an empty string so it cannot be called ``ALREADY_APPLIED``.
    """

    target = (target or "").strip()
    if not target:
        return ""
    units = [
        unit.strip()
        for unit in _DUPLICATE_ATOM_SEPARATOR_RE.split(target)
        if unit.strip()
    ]
    repeated_units = {
        unit
        for unit in units
        if units.count(unit) > 1 and original.count(unit) > 1
    }
    if repeated_units:
        return max(repeated_units, key=lambda unit: (len(unit), -target.find(unit)))
    if original.count(target) > 1:
        return target
    if len(units) == 1 and units[0] == target and original.count(target) == 1:
        return target
    return ""


def _apply_exact_actions(text: str, decision: ParagraphJudgmentDecision) -> _ExactExecution:
    current = text
    applied: list[str] = []
    materializations: list[dict[str, str]] = []
    actions = sorted(
        (
            action
            for action in decision.actions
            if action.action_type
            in {
                RewriteActionType.FIX_TYPO,
                RewriteActionType.NORMALIZE_TERM,
                RewriteActionType.REMOVE_DUPLICATION,
                RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
            }
        ),
        key=lambda action: (_ACTION_ORDER.get(action.action_type, 6), action.action_id),
    )
    for action in actions:
        before = current
        expected_text = _expected_literal(action.action_type, action.expected_change)
        replacement_text = expected_text
        replacement_pair = _expected_replacement_pair(action.expected_change)
        materialized_before = action.target_text
        materialized_after = replacement_text or action.target_text
        if (
            replacement_pair is not None
            and action.target_text
            and replacement_pair[0] in action.target_text
        ):
            replacement_text = action.target_text.replace(
                replacement_pair[0], replacement_pair[1], 1
            )
        duplicate_atom = (
            _duplicate_atom_for_action(before, action.target_text)
            if action.action_type is RewriteActionType.REMOVE_DUPLICATION
            else ""
        )
        if action.action_type in {RewriteActionType.FIX_TYPO, RewriteActionType.NORMALIZE_TERM}:
            if (
                replacement_pair is not None
                and replacement_pair[0] not in action.target_text
                and current.count(replacement_pair[0]) == 1
            ):
                # Prefer the explicit unique term pair when the model anchored
                # an adjacent cell. Replacing the anchor with the new term
                # would corrupt the table while leaving the real term intact.
                materialized_before, materialized_after = replacement_pair
                current = current.replace(
                    replacement_pair[0], replacement_pair[1], 1
                )
            elif action.target_text and replacement_text and action.target_text in current:
                current = current.replace(action.target_text, replacement_text, 1)
                materialized_after = replacement_text
            elif (
                replacement_pair is not None
                and current.count(replacement_pair[0]) == 1
            ):
                # Judgment occasionally anchors the containing table cell or
                # adjacent label while still naming one unambiguous old/new
                # term pair. Execute that exact pair rather than asking the
                # model to rewrite the wrong cell or copying its instruction
                # prose into the document.
                materialized_before, materialized_after = replacement_pair
                current = current.replace(
                    replacement_pair[0], replacement_pair[1], 1
                )
        elif action.action_type is RewriteActionType.REMOVE_DUPLICATION:
            corrected = None
            if (
                action.target_text
                and current.count(action.target_text) == 1
                and _remove_entire_target_requested(action.expected_change)
            ):
                corrected = current.replace(action.target_text, "", 1)
            elif duplicate_atom:
                corrected = _remove_duplicate_in_logical_unit(current, duplicate_atom)
            if corrected is not None:
                current = _replace_last_explicit_credit_total(
                    corrected,
                    _expected_total_literal(action.expected_change),
                )
        elif action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT:
            if action.target_text and expected_text and action.target_text in current:
                replacement = re.sub(
                    r"\d+(?:\.\d+)?\s*(?:学分|学时|课时|小时|周|月|年|%)",
                    expected_text,
                    action.target_text,
                    count=1,
                )
                current = current.replace(action.target_text, replacement, 1)
        if current != before:
            applied.append(action.action_id)
            after_text = (
                ""
                if action.action_type is RewriteActionType.REMOVE_DUPLICATION
                else replacement_text or action.target_text
            )
            materializations.append(
                {
                    "action_id": action.action_id,
                    "before_text": duplicate_atom or materialized_before,
                    "after_text": (
                        after_text
                        if action.action_type is RewriteActionType.REMOVE_DUPLICATION
                        else materialized_after
                    ),
                    "materialization_kind": "APPLIED",
                }
            )
        elif (
            (
                action.action_type
                in {RewriteActionType.FIX_TYPO, RewriteActionType.NORMALIZE_TERM}
                and replacement_text
                and replacement_text in current
                and action.target_text not in current
            )
            or (
                action.action_type is RewriteActionType.REMOVE_DUPLICATION
                and duplicate_atom
                and before.count(duplicate_atom) == 1
            )
            or (
                action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT
                and expected_text
                and expected_text in current
                and action.target_text not in current
            )
        ):
            applied.append(action.action_id)
            materializations.append(
                {
                    "action_id": action.action_id,
                    "before_text": replacement_text or duplicate_atom or action.target_text,
                    "after_text": replacement_text or duplicate_atom or action.target_text,
                    "materialization_kind": "ALREADY_APPLIED",
                }
            )
    return _ExactExecution(
        text=current,
        applied_action_ids=tuple(applied),
        materializations=tuple(materializations),
    )


def _semantic_patch_envelope(value: object) -> SemanticPatchEnvelope:
    """Accept only the canonical patch transport; full-paragraph text is invalid."""

    if isinstance(value, SemanticPatchEnvelope):
        return value
    if isinstance(value, dict):
        return SemanticPatchEnvelope.model_validate(value)
    raise ValueError("SEMANTIC_PATCH_OUTPUT_REQUIRED")


def _nth_occurrence(value: str, anchor: str, occurrence: int) -> tuple[int, int] | None:
    start = -1
    cursor = 0
    for _index in range(max(1, occurrence)):
        start = value.find(anchor, cursor)
        if start < 0:
            return None
        cursor = start + len(anchor)
    return start, start + len(anchor)


def _overlap_safe_execution_plan(
    original: str,
    decision: ParagraphJudgmentDecision,
) -> _PhysicalSpanPlan:
    """Compile logical Judgment spans into non-overlapping physical spans.

    Judgment remains the owner of logical Actions.  This execution view only
    merges intersecting/nested anchors and remaps every predicate/citation to
    the composite span, preserving all Action and diagnosis identifiers.
    """

    contract = decision.semantic_contract
    if contract is None:
        return _PhysicalSpanPlan(decision=decision, overlap_unresolved_count=1)
    plan = contract.plan
    located: list[tuple[int, int, SemanticTargetSpan]] = []
    unresolved: list[SemanticTargetSpan] = []
    for span in plan.exact_target_spans:
        location = _nth_occurrence(original, span.anchor, span.occurrence)
        if location is None:
            unresolved.append(span)
            continue
        located.append((*location, span))
    located.sort(key=lambda row: (row[0], row[1], row[2].span_id))
    groups: list[list[tuple[int, int, SemanticTargetSpan]]] = []
    for row in located:
        if not groups or row[0] >= max(item[1] for item in groups[-1]):
            groups.append([row])
        else:
            groups[-1].append(row)
    span_map: dict[str, str] = {}
    physical: list[SemanticTargetSpan] = []
    detected = 0
    merged = 0
    for group_index, group in enumerate(groups):
        if len(group) == 1:
            span = group[0][2]
            physical.append(span)
            span_map[span.span_id] = span.span_id
            continue
        detected += len(group) - 1
        merged += len(group) - 1
        start = min(row[0] for row in group)
        end = max(row[1] for row in group)
        span_id = f"span-{plan.paragraph_id}-physical-{group_index}"
        action_ids = list(
            dict.fromkeys(
                action_id
                for _start, _end, span in group
                for action_id in span.action_ids
            )
        )
        physical.append(
            SemanticTargetSpan(
                span_id=span_id,
                anchor=original[start:end],
                occurrence=1,
                prefix_context=original[max(0, start - 32) : start],
                suffix_context=original[end : end + 32],
                action_ids=action_ids,
            )
        )
        for _start, _end, span in group:
            span_map[span.span_id] = span_id
    physical.extend(unresolved)
    for span in unresolved:
        span_map[span.span_id] = span.span_id

    def remap_predicate(
        predicate: SemanticAcceptancePredicate,
    ) -> SemanticAcceptancePredicate:
        return predicate.model_copy(
            update={"span_id": span_map.get(predicate.span_id, predicate.span_id)}
        )

    remapped_action_predicates = {
        action_id: [remap_predicate(predicate) for predicate in predicates]
        for action_id, predicates in plan.action_acceptance_predicates.items()
    }
    remapped_effects = [remap_predicate(predicate) for predicate in plan.required_effects]
    remapped_obligations = [
        obligation.model_copy(
            update={"span_id": span_map.get(obligation.span_id, obligation.span_id)}
        )
        for obligation in plan.citation_obligations
    ]
    physical_plan = plan.model_copy(
        update={
            "exact_target_spans": physical,
            "required_effects": remapped_effects,
            "citation_obligations": remapped_obligations,
            "action_acceptance_predicates": remapped_action_predicates,
        }
    )
    physical_contract = contract.model_copy(update={"plan": physical_plan})
    return _PhysicalSpanPlan(
        decision=decision.model_copy(update={"semantic_contract": physical_contract}),
        overlap_detected_count=detected,
        overlap_merged_count=merged,
        overlap_unresolved_count=len(unresolved),
    )


def _claim_semantics_materialized(claim: EvidenceClaim, replacement: str) -> bool:
    """Compare atomic factual content, not source-summary string coverage."""

    claim_text = claim.claim_text.strip()
    if not claim_text or not replacement.strip():
        return False
    claim_numbers = _numeric_tokens(claim_text)
    if claim_numbers and not claim_numbers.issubset(_numeric_tokens(replacement)):
        return False
    claim_tokens = _semantic_unit_tokens(claim_text)
    replacement_tokens = _semantic_unit_tokens(replacement)
    if not claim_tokens:
        return _canonical_superficial_text(claim_text) in _canonical_superficial_text(
            replacement
        )
    overlap_tokens = claim_tokens & replacement_tokens
    if len(overlap_tokens) < 2:
        return False
    structured_text = " ".join(
        value
        for value in (
            claim.subject,
            claim.object,
            claim.value,
            claim.unit,
        )
        if value
    )
    structured_tokens = _semantic_unit_tokens(structured_text)
    if structured_tokens and not (structured_tokens & replacement_tokens):
        return False
    relation = (claim.relation or "").upper()
    if relation == "MINIMUM_REQUIREMENT" and not _LOWER_BOUND_RE.search(replacement):
        return False
    if relation in {"REQUIRES", "PROHIBITS"} and not any(
        marker in replacement
        for marker in ("应", "须", "必须", "应当", "不得", "禁止", "严禁")
    ):
        return False
    # Long provider summaries routinely contain provenance/context outside the
    # atomic proposition.  Two matching semantic units plus every protected
    # numeric/relation atom is sufficient; verbatim copying is neither needed
    # nor desirable in formal document prose.
    overlap = len(overlap_tokens) / max(1, len(claim_tokens))
    if len(claim_text) > 220 and len(overlap_tokens) >= 5:
        # Some admitted search claims are long atomic projections rather than
        # clean sentences.  A bounded set of distinctive shared units plus all
        # numeric/relation atoms is stronger evidence than a percentage over
        # the provider's surrounding blob.
        return True
    if len(claim_text) >= 120 and len(overlap_tokens) >= 12:
        return True
    return overlap >= (0.14 if claim_numbers else 0.18)


def _claim_materialized_excerpt(claim: EvidenceClaim, replacement: str) -> str:
    """Return the smallest sentence that still proves Claim materialization."""

    candidates = [
        match.group(0).strip()
        for match in re.finditer(r"[^。！？；]+[。！？；]?", replacement or "")
        if match.group(0).strip()
    ]
    eligible = [
        candidate
        for candidate in candidates
        if _claim_semantics_materialized(claim, candidate)
    ]
    if not eligible:
        return replacement
    claim_tokens = _semantic_unit_tokens(claim.claim_text)
    return max(
        eligible,
        key=lambda candidate: (
            len(claim_tokens & _semantic_unit_tokens(candidate)),
            -len(candidate),
        ),
    )


def _claim_relevant_to_action(
    claim: EvidenceClaim,
    action: RewriteActionContract,
) -> bool:
    """Ensure a materialized Claim supports the Action, not merely the prose."""

    action_text = " ".join(
        [action.target_text, action.expected_change, *action.required_atoms]
    )
    claim_text = " ".join(
        value
        for value in (
            claim.atomic_claim_text or claim.claim_text,
            claim.subject,
            claim.object,
            claim.value,
            claim.unit,
        )
        if value
    )
    if not action_text.strip() or not claim_text.strip():
        return False
    action_numbers = _numeric_tokens(action_text)
    claim_numbers = _numeric_tokens(claim_text)
    if action_numbers and action_numbers.intersection(claim_numbers):
        return True
    action_tokens = _semantic_unit_tokens(action_text)
    claim_tokens = _semantic_unit_tokens(claim_text)
    overlap = action_tokens.intersection(claim_tokens)
    return len(overlap) >= 3 and len(overlap) / max(1, len(action_tokens)) >= 0.08


def _derive_unplanned_diff_atoms(
    original: str,
    decision: ParagraphJudgmentDecision,
    execution: SemanticRevisionExecution,
) -> list[dict[str, object]]:
    """Derive unauthorized factual effects from applied patches, never self-report."""

    contract = decision.semantic_contract
    if contract is None:
        return [{"reason": "SEMANTIC_CONTRACT_REQUIRED"}]
    actions = {action.action_id: action for action in contract.plan.ordered_actions}
    claims = {claim.claim_id: claim for claim in contract.plan.authorized_claims}
    materialized_claim_ids = {
        str(row.get("claim_id") or "") for row in execution.claim_materializations
    }
    exact_types = {
        RewriteActionType.FIX_TYPO,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
    }
    fact_replacing_types = {
        RewriteActionType.FACT_CORRECTION,
        RewriteActionType.NARROW_CLAIM,
    }
    issues: list[dict[str, object]] = []

    def add(reason: str, row: dict[str, object], atoms: set[str] | None = None) -> None:
        issues.append(
            {
                "reason": reason,
                "patch_id": str(row.get("patch_id") or ""),
                "span_id": str(row.get("span_id") or ""),
                "action_ids": list(row.get("action_ids") or []),
                "atoms": sorted(atoms or set()),
            }
        )

    for raw in execution.actual_diff_atoms:
        row = dict(raw)
        action_ids = [str(value) for value in row.get("action_ids") or []]
        row_actions = [actions.get(action_id) for action_id in action_ids]
        if not action_ids or any(action is None for action in row_actions):
            add("DIFF_WITHOUT_AUTHORIZED_ACTION", row)
            continue
        typed_actions = [action for action in row_actions if action is not None]
        action_types = {action.action_type for action in typed_actions}
        # Frozen exact operations are independently checked by exact predicates;
        # their patch content never originates from model prose.
        if action_types and action_types.issubset(exact_types):
            continue
        before = str(row.get("before_text") or "")
        after = str(row.get("after_text") or "")
        selected_claim_ids = {
            claim_id for action in typed_actions for claim_id in action.selected_claim_ids
        }
        declared_claim_ids = {str(value) for value in row.get("claim_ids") or []}
        if not declared_claim_ids.issubset(selected_claim_ids):
            add("DIFF_REFERENCES_UNAUTHORIZED_CLAIM", row, declared_claim_ids - selected_claim_ids)
        selected_claims = [claims[claim_id] for claim_id in selected_claim_ids if claim_id in claims]
        irrelevant_claim_ids = {
            claim_id
            for claim_id in declared_claim_ids
            if claim_id in claims
            and not any(
                claim_id in action.selected_claim_ids
                and _claim_relevant_to_action(claims[claim_id], action)
                for action in typed_actions
            )
        }
        if irrelevant_claim_ids:
            add("ACTION_IRRELEVANT_CLAIM", row, irrelevant_claim_ids)
        materialized_for_row = declared_claim_ids.intersection(materialized_claim_ids)
        claim_text = " ".join(claim.claim_text for claim in selected_claims)
        planned_change_text = " ".join(
            [
                *(action.expected_change for action in typed_actions),
                *(
                    atom
                    for action in typed_actions
                    for atom in action.required_atoms
                ),
            ]
        )

        added_numeric = _numeric_tokens(after) - _numeric_tokens(before)
        removed_numeric = _numeric_tokens(before) - _numeric_tokens(after)
        authorized_numeric = _numeric_tokens(f"{claim_text} {planned_change_text}")
        if added_numeric - authorized_numeric:
            add("UNAUTHORIZED_NUMERIC_ADDITION", row, added_numeric - authorized_numeric)
        if removed_numeric and not (
            action_types.intersection(fact_replacing_types) and materialized_for_row
        ):
            add("UNAUTHORIZED_NUMERIC_REMOVAL", row, removed_numeric)

        added_scopes = _scoped_factual_atoms(after) - _scoped_factual_atoms(before)
        unsupported_scopes = {
            atom
            for atom in added_scopes
            if not _atom_supported(atom, claim_text)
            and not _atom_supported(atom, planned_change_text)
            and not _factually_equivalent_atom(atom, before, after)
            and not (
                RewriteActionType.LINK_EXISTING_REQUIREMENTS in action_types
                and atom in original
            )
        }
        if unsupported_scopes:
            add("UNAUTHORIZED_SCOPE_ADDITION", row, unsupported_scopes)
        removed_scopes = _scoped_factual_atoms(before) - _scoped_factual_atoms(after)
        unsupported_removals = {
            atom
            for atom in removed_scopes
            if not any(
                _semantic_atom_core(atom) == _semantic_atom_core(candidate)
                for candidate in _scoped_factual_atoms(after)
            )
            and not (
                action_types.intersection(
                    {
                        RewriteActionType.FACT_CORRECTION,
                        RewriteActionType.NARROW_CLAIM,
                        RewriteActionType.ADD_SCOPE_BOUNDARY,
                        RewriteActionType.STATE_EVIDENCE_BOUNDARY,
                        RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
                    }
                )
                and _atom_supported(atom, planned_change_text)
            )
        }
        if unsupported_removals and not (
            action_types.intersection(fact_replacing_types) and materialized_for_row
        ):
            add("UNAUTHORIZED_SCOPE_REMOVAL", row, unsupported_removals)
        if _precision_loss_atoms(before, after):
            add("PRECISE_REQUIREMENT_LOST", row, _precision_loss_atoms(before, after))
        if _drops_core_content(before, after):
            add("TARGET_CORE_CONTENT_DROPPED", row)
        if (
            _UNSUPPORTED_ATTRIBUTION_RE.search(after)
            and not _UNSUPPORTED_ATTRIBUTION_RE.search(before)
            and not _UNSUPPORTED_ATTRIBUTION_RE.search(original)
            and not materialized_for_row
        ):
            add("UNSUPPORTED_EXTERNAL_ATTRIBUTION", row)
    unique: dict[str, dict[str, object]] = {}
    for issue in issues:
        key = json.dumps(issue, ensure_ascii=False, sort_keys=True, default=str)
        unique.setdefault(key, issue)
    return list(unique.values())


def _semantic_execution_from_patches(
    original: str,
    decision: ParagraphJudgmentDecision,
    envelope: SemanticPatchEnvelope,
    exact: _ExactExecution,
    *,
    required_action_ids: set[str] | None = None,
    prior_patches: list[SemanticSpanPatch] | None = None,
) -> tuple[SemanticRevisionExecution | None, list[str]]:
    """Apply authorized spans to a locked base and derive all materializations."""

    contract = decision.semantic_contract
    if contract is None:
        return None, ["SEMANTIC_CONTRACT_REQUIRED"]
    plan = contract.plan
    spans = {span.span_id: span for span in plan.exact_target_spans}
    actions = {action.action_id: action for action in plan.ordered_actions}
    authorized_claims = {claim.claim_id: claim for claim in plan.authorized_claims}
    preapplied = set(exact.applied_action_ids)
    required = (
        set(actions) - preapplied
        if required_action_ids is None
        else set(required_action_ids)
    )
    combined: dict[str, SemanticSpanPatch] = {
        patch.span_id: patch for patch in (prior_patches or [])
    }
    for patch in envelope.patches:
        combined[patch.span_id] = patch
    errors: list[str] = []
    seen_actions: set[str] = set()
    resolved: list[tuple[int, int, SemanticSpanPatch, str]] = []
    for span_id, patch in combined.items():
        span = spans.get(span_id)
        if span is None:
            errors.append(f"UNAUTHORIZED_SPAN:{span_id}")
            continue
        allowed_action_ids = set(span.action_ids) - preapplied
        patch_action_ids = set(patch.action_ids)
        if not patch_action_ids or not patch_action_ids.issubset(allowed_action_ids):
            errors.append(f"UNAUTHORIZED_PATCH_ACTION:{patch.patch_id}")
            continue
        if seen_actions.intersection(patch_action_ids):
            errors.append(f"DUPLICATE_ACTION_PATCH:{patch.patch_id}")
            continue
        selected_claim_ids = {
            claim_id
            for action_id in patch_action_ids
            for claim_id in actions[action_id].selected_claim_ids
            if action_id in actions
        }
        if not set(patch.claim_ids).issubset(selected_claim_ids):
            errors.append(f"UNAUTHORIZED_PATCH_CLAIM:{patch.patch_id}")
            continue
        if not patch.replacement_text.strip():
            deletion_actions = [
                actions[action_id]
                for action_id in patch_action_ids
                if action_id in actions
            ]
            deletion_authorized = bool(deletion_actions) and all(
                action.action_type is RewriteActionType.REMOVE_DUPLICATION
                and _remove_entire_target_requested(action.expected_change)
                for action in deletion_actions
            )
            if not deletion_authorized:
                errors.append(f"EMPTY_SPAN_REPLACEMENT:{patch.patch_id}")
                continue
        location = _nth_occurrence(exact.text, span.anchor, span.occurrence)
        if location is None:
            errors.append(f"SPAN_ANCHOR_NOT_FOUND:{span_id}")
            continue
        start, end = location
        if (
            not exact.applied_action_ids
            and span.prefix_context
            and not exact.text[:start].endswith(span.prefix_context)
        ):
            errors.append(f"SPAN_PREFIX_MISMATCH:{span_id}")
            continue
        if (
            not exact.applied_action_ids
            and span.suffix_context
            and not exact.text[end:].startswith(span.suffix_context)
        ):
            errors.append(f"SPAN_SUFFIX_MISMATCH:{span_id}")
            continue
        resolved.append((start, end, patch, span.anchor))
        seen_actions.update(patch_action_ids)
    for first, second in zip(
        sorted(resolved, key=lambda row: row[0]),
        sorted(resolved, key=lambda row: row[0])[1:],
    ):
        if first[1] > second[0]:
            errors.append(f"OVERLAPPING_SPAN_PATCHES:{first[2].span_id}:{second[2].span_id}")
    missing = required - seen_actions
    if missing:
        errors.extend(f"MISSING_ACTION_PATCH:{action_id}" for action_id in sorted(missing))
    if errors:
        return None, errors

    final_text = exact.text
    for start, end, patch, _before in sorted(resolved, key=lambda row: row[0], reverse=True):
        final_text = f"{final_text[:start]}{patch.replacement_text}{final_text[end:]}"
    # ``exact.text`` already contains every frozen deterministic action. Do not
    # apply them a second time: prefix typos such as 能力模 -> 能力模块 are not
    # idempotent and a second pass would produce 能力模块块.
    semantic_materializations: list[dict[str, str]] = []
    actual_diff_atoms: list[dict[str, object]] = []
    claim_materializations: list[dict[str, str]] = []
    citation_materializations: list[dict[str, str]] = []
    for _start, _end, patch, before in sorted(resolved, key=lambda row: row[0]):
        actual_diff_atoms.append(
            {
                "patch_id": patch.patch_id,
                "span_id": patch.span_id,
                "before_text": before,
                "after_text": patch.replacement_text,
                "action_ids": list(patch.action_ids),
                "claim_ids": list(patch.claim_ids),
            }
        )
        for action_id in patch.action_ids:
            semantic_materializations.append(
                {
                    "action_id": action_id,
                    "before_text": before,
                    "after_text": patch.replacement_text,
                    "span_id": patch.span_id,
                }
            )
        for claim_id in patch.claim_ids:
            claim = authorized_claims.get(claim_id)
            if claim is None or not _claim_semantics_materialized(
                claim, patch.replacement_text
            ):
                continue
            materialized_excerpt = _claim_materialized_excerpt(
                claim, patch.replacement_text
            )
            claim_materializations.append(
                {
                    "claim_id": claim_id,
                    "materialized_text": materialized_excerpt,
                    "span_id": patch.span_id,
                }
            )
            if claim.source_id and claim.source_url and claim.citation_required:
                citation_materializations.append(
                    {
                        "claim_id": claim_id,
                        "source_id": claim.source_id,
                        "source_url": claim.source_url,
                        "source_title": claim.source_title,
                        "materialized_text": materialized_excerpt,
                        "span_id": patch.span_id,
                    }
                )
    changed_exact_materializations = [
        row
        for row in exact.materializations
        if row.get("materialization_kind") != "ALREADY_APPLIED"
    ]
    deterministic_patches = [
        SemanticSpanPatch(
            patch_id=f"patch-frozen-{index}",
            span_id=next(
                (
                    span.span_id
                    for span in plan.exact_target_spans
                    if str(row.get("action_id") or "") in span.action_ids
                ),
                f"span-frozen-{index}",
            ),
            action_ids=[str(row.get("action_id") or "")],
            replacement_text=str(row.get("after_text") or ""),
        )
        for index, row in enumerate(changed_exact_materializations)
    ]
    deterministic_materializations = [
        {
            **dict(row),
            "span_id": next(
                (
                    span.span_id
                    for span in plan.exact_target_spans
                    if str(row.get("action_id") or "") in span.action_ids
                ),
                "",
            ),
        }
        for row in exact.materializations
    ]
    return (
        SemanticRevisionExecution(
            deterministic_patches=deterministic_patches,
            semantic_span_patches=[row[2] for row in sorted(resolved, key=lambda row: row[0])],
            applied_patch_order=[
                *[patch.patch_id for patch in deterministic_patches],
                *[row[2].patch_id for row in sorted(resolved, key=lambda row: row[0])],
            ],
            actual_final_text=final_text,
            actual_diff_atoms=[
                *(
                    {
                        "patch_id": patch.patch_id,
                        "span_id": patch.span_id,
                        "before_text": str(row.get("before_text") or ""),
                        "after_text": str(row.get("after_text") or ""),
                        "action_ids": list(patch.action_ids),
                        "claim_ids": [],
                    }
                    for patch, row in zip(
                        deterministic_patches, changed_exact_materializations
                    )
                ),
                *actual_diff_atoms,
            ],
            action_materializations=[
                *deterministic_materializations,
                *semantic_materializations,
            ],
            claim_materializations=claim_materializations,
            citation_materializations=citation_materializations,
        ),
        [],
    )


def _compile_semantic_patch_envelope(
    decision: ParagraphJudgmentDecision,
    envelope: SemanticPatchEnvelope,
    required_action_ids: set[str],
) -> SemanticPatchEnvelope:
    """Compile atomic physical-span ownership before any Repair attempt.

    All executable Actions on one physical span travel together.  Their IDs are
    routing metadata only: completion and Claim use are still proven from the
    actual final text by the universal validator.
    """

    contract = decision.semantic_contract
    if contract is None:
        return envelope
    actions = {action.action_id: action for action in contract.plan.ordered_actions}
    spans = {span.span_id: span for span in contract.plan.exact_target_spans}
    compiled: list[SemanticSpanPatch] = []
    for patch in envelope.patches:
        span = spans.get(patch.span_id)
        if span is None:
            compiled.append(patch)
            continue
        action_ids = [
            action_id
            for action_id in span.action_ids
            if action_id in required_action_ids and action_id in actions
        ] or list(patch.action_ids)
        # Claim IDs are evidence-use declarations, not routing metadata.  Keep
        # only the Claims the model says it actually materialised; the
        # validator proves their semantics from the final diff below.  Auto-
        # attaching every candidate Claim created false citations in V10.
        claim_ids = list(dict.fromkeys(patch.claim_ids))
        compiled.append(
            patch.model_copy(
                update={"action_ids": action_ids, "claim_ids": claim_ids}
            )
        )
    return envelope.model_copy(update={"patches": compiled})


def _predicate_satisfied(
    predicate: SemanticAcceptancePredicate,
    *,
    original: str,
    final_text: str,
    execution: SemanticRevisionExecution,
    decision: ParagraphJudgmentDecision,
    unplanned_diff_atoms: list[dict[str, object]],
) -> bool:
    kind = predicate.predicate_type
    if kind is SemanticPredicateType.EXACT_REPLACEMENT:
        materialized = any(
            str(row.get("action_id") or "") == predicate.action_id
            and (
                str(row.get("materialization_kind") or "") == "ALREADY_APPLIED"
                or str(row.get("before_text") or "") == predicate.old_text
                and str(row.get("after_text") or "") == predicate.new_text
            )
            for row in execution.action_materializations
        )
        return bool(
            predicate.old_text
            and predicate.new_text
            and predicate.new_text in final_text
            and materialized
        )
    if kind is SemanticPredicateType.OLD_TEXT_ABSENT:
        return bool(predicate.old_text and predicate.old_text not in final_text)
    if kind is SemanticPredicateType.NEW_TEXT_PRESENT:
        return bool(predicate.new_text and predicate.new_text in final_text)
    if kind is SemanticPredicateType.COUNT_EQUALS:
        counted_atom = (
            predicate.old_text
            if predicate.expected_count == 0
            else _duplicate_atom_for_action(original, predicate.old_text)
        )
        return bool(
            counted_atom
            and final_text.count(counted_atom) == predicate.expected_count
        )
    if kind is SemanticPredicateType.NUMERIC_SUM_EQUALS:
        try:
            components = [float(value) for value in predicate.component_values]
            expected = float(predicate.expected_value)
        except (TypeError, ValueError):
            return False
        if not components or abs(sum(components) - expected) > 1e-9:
            return False
        final_values = [
            match.group(1)
            for match in re.finditer(
                rf"(\d+(?:\.\d+)?)\s*{re.escape(predicate.unit)}",
                final_text,
                re.I,
            )
        ]
        return bool(
            predicate.unit
            and predicate.expected_value in final_values
            and all(
                final_values.count(value) >= predicate.component_values.count(value)
                for value in set(predicate.component_values)
            )
        )
    if kind is SemanticPredicateType.CLAIM_MATERIALIZED:
        if not predicate.claim_id and predicate.action_id:
            action = next(
                (
                    item
                    for item in decision.semantic_contract.plan.ordered_actions
                    if item.action_id == predicate.action_id
                ),
                None,
            ) if decision.semantic_contract is not None else None
            candidate_ids = set(action.selected_claim_ids if action is not None else [])
            return any(
                row.get("claim_id") in candidate_ids
                for row in execution.claim_materializations
            )
        return any(
            row.get("claim_id") == predicate.claim_id
            for row in execution.claim_materializations
        )
    if kind is SemanticPredicateType.FACT_ATOM_PRESERVED:
        atom = predicate.old_text or predicate.expected_value
        return bool(atom and atom in final_text)
    if kind is SemanticPredicateType.MINIMUM_MATERIALITY:
        rows = [
            row
            for row in execution.actual_diff_atoms
            if predicate.action_id in set(row.get("action_ids") or [])
        ]
        action = next(
            (
                item
                for item in (
                    decision.semantic_contract.plan.ordered_actions
                    if decision.semantic_contract is not None
                    else []
                )
                if item.action_id == predicate.action_id
            ),
            None,
        )
        if action is None or not rows:
            return False
        if re.search(r"(?:空格|制表符|缩进|多余格式|whitespace|tab)", action.expected_change, re.I):
            return any(
                str(row.get("before_text") or "")
                != str(row.get("after_text") or "")
                and "\t" not in str(row.get("after_text") or "")
                and _semantic_unit_tokens(str(row.get("before_text") or ""))
                == _semantic_unit_tokens(str(row.get("after_text") or ""))
                for row in rows
            )
        exact_or_minor = {
            RewriteActionType.FIX_TYPO,
            RewriteActionType.NORMALIZE_TERM,
            RewriteActionType.REMOVE_DUPLICATION,
            RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
        }
        if action.action_type in exact_or_minor:
            return any(
                _canonical_superficial_text(str(row.get("before_text") or ""))
                != _canonical_superficial_text(str(row.get("after_text") or ""))
                for row in rows
            )
        if action.action_type in {
            RewriteActionType.ADD_SCOPE_BOUNDARY,
            RewriteActionType.STATE_EVIDENCE_BOUNDARY,
            RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
        }:
            boilerplate = re.compile(
                r"^(?:在(?:本方案)?(?:现有)?范围内|根据本方案|按照本方案|本方案中|具体而言)"
                r"[，,:：\s]*"
            )
            low_value_annotation = re.compile(
                r"(?:在(?:本方案)?(?:现有)?范围内[，,：:]*)?"
                r"(?:这|该要求)(?:是|属于)?(?:合理|必要|适当|可行)的?(?:要求|安排|做法)?[。；;]*"
            )
            for row in rows:
                before = str(row.get("before_text") or "").strip()
                after = str(row.get("after_text") or "").strip()
                if not before or not after:
                    continue
                semantic_after = low_value_annotation.sub("", boilerplate.sub("", after))
                if _canonical_superficial_text(semantic_after) == _canonical_superficial_text(before):
                    continue
                added_scope = _semantic_unit_tokens(after) - _semantic_unit_tokens(before)
                if added_scope or any(
                    marker in after and marker not in before
                    for marker in (
                        "仅限", "适用于", "面向", "本专业", "本方案", "计划",
                        "拟", "目标", "重点", "结合实际", "按照需要",
                    )
                ):
                    return True
            return False
        return any(
            _is_substantive(
                str(row.get("before_text") or ""),
                str(row.get("after_text") or ""),
                decision.rewrite_type or ParagraphJudgmentRewriteType.EDITORIAL_REWRITE,
            )
            for row in rows
        )
    if kind is SemanticPredicateType.EXISTING_RELATION_LINKED:
        rows = [
            row
            for row in execution.actual_diff_atoms
            if predicate.action_id in set(row.get("action_ids") or [])
        ]
        return bool(
            predicate.required_atoms
            and rows
            and any(
                all(
                    atom in str(row.get("after_text") or "")
                    for atom in predicate.required_atoms
                )
                and not all(
                    atom in str(row.get("before_text") or "")
                    for atom in predicate.required_atoms
                )
                for row in rows
            )
        )
    if kind is SemanticPredicateType.STRUCTURE_PRESERVED:
        return _markdown_structure_issue(original, final_text) is None
    if kind is SemanticPredicateType.NORMATIVE_STRENGTH_PRESERVED:
        return not _weakens_normative_strength(original, final_text)
    if kind is SemanticPredicateType.NO_UNPLANNED_DIFF:
        return not unplanned_diff_atoms
    return False


def _rewrite_quality_failures(
    decision: ParagraphJudgmentDecision,
    execution: SemanticRevisionExecution,
) -> list[str]:
    """Reject low-value prose changes that can satisfy no product purpose."""

    if decision.semantic_contract is None:
        return []
    actions = {
        action.action_id: action
        for action in decision.semantic_contract.plan.ordered_actions
    }
    spans = {
        span.span_id: span for span in decision.semantic_contract.plan.exact_target_spans
    }
    exact_types = {
        RewriteActionType.FIX_TYPO,
        RewriteActionType.NORMALIZE_TERM,
        RewriteActionType.REMOVE_DUPLICATION,
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
    }
    failures: list[str] = []
    boilerplate = re.compile(
        r"^(?:具体而言|进一步(?:而言|来说)?|总体而言|就此而言|本方案(?:中)?|"
        r"根据本方案|在(?:本方案)?(?:现有)?范围内)[，,:：\s]*"
    )
    punctuation = re.compile(r"[\s，。；：、！？,.!?;:（）()【】\[\]“”‘’\-—]+")
    boundary_language = re.compile(
        r"(?:仅|只限|限于|范围内|不能据此|不足以|不代表|未(?:能|提供|证明)|"
        r"证据范围|适用范围|地域限制|不适用于|可结合|可参考|可借鉴|可用于|作为.{0,16}参考)"
    )
    connector_or_punctuation = re.compile(
        r"(?:并且|同时|此外|以及|并|且|与|及|和|、|，|。|；|：|,|\.|;|:|\s)+"
    )
    incomplete_clause = re.compile(
        r"(?:为[^。；，,]{0,24}提供|用于|包括|涵盖|以及|并|与|及|和|为|以|通过|根据|依据)$"
    )
    generic_purpose = re.compile(
        r"(?:旨在|从而|以此|进而).{0,32}(?:提升|增强|促进|保障|确保).{0,24}$"
    )
    generic_suffix = re.compile(
        r"(?:等)?(?:多方面的|相关的|相应的)?(?:支持|保障|工作|举措|内容|要求)$"
    )
    generic_scope_disclaimer = re.compile(
        r"(?:此描述基于其他地区案例|具体合作细节可能有所不同|"
        r"具体情况可能有所不同|实际(?:操作|应用|执行)中可能存在(?:的)?差异|"
        r"最终以实际为准)"
    )
    duplicated_domain_phrase = re.compile(
        r"(?:实训基地实训基地|课程设置课程设置|培养方案培养方案|"
        r"专业建设专业建设|教学要求教学要求)"
    )
    prose_enumeration_verbs = re.compile(
        r"(?:掌握|熟悉|了解|能够|具备|要求|养成|胜任|主持|开展|打造|"
        r"建立|完善|强化|推动|促进|参考|结合|支持|说明|强调)"
    )

    def protected_list_items(value: str) -> list[str]:
        """Return items from true list clauses, excluding prose enumerations."""

        protected: list[str] = []
        for clause in re.split(r"[；;。]", value):
            if clause.count("、") < 2 or prose_enumeration_verbs.search(clause):
                continue
            protected.extend(
                item.strip(" ，。；：、")
                for item in clause.split("、")
                if len(item.strip(" ，。；：、")) >= 4
            )
        return protected

    def insubstantive_term_expansion(old: str, new: str) -> bool:
        """Detect connector/repetition-only term expansion with no new meaning."""

        ignored = set("和及与并且、，。；：,.!?！？;:（）()【】[]‘’“” \t\r\n")
        old_chars = [char for char in old if char not in ignored]
        new_chars = [char for char in new if char not in ignored]
        return bool(
            old_chars
            and len(new_chars) > len(old_chars)
            and set(new_chars).issubset(set(old_chars))
        )

    def region_specific_label_transferred(
        action: RewriteActionContract,
        before: str,
        after: str,
    ) -> bool:
        """Reject relabelling an old-region programme as if it belonged to the new one."""

        replacement = re.search(
            r"[将把].*?[‘“\"'](?P<old>[^’”\"']{2,20})[’”\"']"
            r".*?替换为[‘“\"'](?P<new>[^’”\"']{2,20})[’”\"']",
            action.expected_change,
        )
        if replacement is None:
            return False
        old = replacement.group("old").strip()
        new = replacement.group("new").strip()
        if not old or not new or old == new or old not in before or new not in after:
            return False
        named_label = re.search(
            re.escape(old)
            + r".{0,16}?(?P<label>[“‘][^”’\n]{2,40}[”’]\s*"
            r"(?:产业体系|体系|规划|工程|计划|政策|标准|项目))",
            before,
        )
        if named_label is None:
            return False
        label = named_label.group("label")
        return bool(
            label in after
            and re.search(re.escape(new) + r".{0,16}?" + re.escape(label), after)
        )

    for row in execution.actual_diff_atoms:
        row_actions = [
            actions[action_id]
            for action_id in row.get("action_ids") or []
            if action_id in actions
        ]
        if row_actions and all(action.action_type in exact_types for action in row_actions):
            for action in row_actions:
                if action.action_type is not RewriteActionType.NORMALIZE_TERM:
                    continue
                materializations = [
                    materialization
                    for materialization in execution.action_materializations
                    if str(materialization.get("action_id") or "") == action.action_id
                ]
                if any(
                    insubstantive_term_expansion(
                        str(materialization.get("before_text") or ""),
                        str(materialization.get("after_text") or ""),
                    )
                    for materialization in materializations
                ):
                    failures.append("INSUBSTANTIVE_TERM_NORMALIZATION")
            continue
        before = str(row.get("before_text") or "").strip()
        after = str(row.get("after_text") or "").strip()
        if not before or not after:
            continue
        planned_text = " ".join(action.expected_change for action in row_actions)
        if (
            connector_or_punctuation.sub("", before)
            == connector_or_punctuation.sub("", after)
        ):
            failures.append("CONNECTOR_ONLY_REWRITE")
            continue
        if incomplete_clause.search(after.rstrip("。；，, ")):
            failures.append("INCOMPLETE_CLAUSE")
            continue
        purpose = generic_purpose.search(after.rstrip("。；，, "))
        if purpose and purpose.group(0) not in planned_text:
            failures.append("UNPLANNED_GENERIC_PURPOSE")
            continue
        suffix_stripped = generic_suffix.sub("", after.rstrip("。；，, "))
        if (
            suffix_stripped != after.rstrip("。；，, ")
            and _canonical_superficial_text(suffix_stripped)
            == _canonical_superficial_text(before)
        ):
            failures.append("GENERIC_SUFFIX_ONLY_REWRITE")
            continue
        if generic_scope_disclaimer.search(after) and not generic_scope_disclaimer.search(
            before
        ):
            failures.append("GENERIC_SCOPE_DISCLAIMER")
            continue
        if duplicated_domain_phrase.search(after) and not duplicated_domain_phrase.search(
            before
        ):
            failures.append("DUPLICATED_DOMAIN_PHRASE")
            continue
        before_list_items = protected_list_items(before)
        missing_list_items = [
            item
            for item in before_list_items
            if item not in after and item not in planned_text
        ]
        if (
            len(before_list_items) >= 3
            and missing_list_items
            and not re.search(r"(?<![不未勿])(?:删除|移除|删去|去除)", planned_text)
        ):
            failures.append("UNAUTHORIZED_LIST_ITEM_REMOVAL")
            continue
        span = spans.get(str(row.get("span_id") or ""))
        if (
            span is not None
            and re.search(r"[。！？；;]$", after)
            and re.match(r"\s*[，,；;：:]", span.suffix_context or "")
        ):
            failures.append("MALFORMED_PUNCTUATION_BOUNDARY")
            continue
        if any(
            region_specific_label_transferred(action, before, after)
            for action in row_actions
        ):
            failures.append("REGION_SPECIFIC_LABEL_TRANSFER")
            continue
        if (
            re.search(r"(?:我们|咱们|本人|我省)", after)
            and not re.search(r"(?:我们|咱们|本人|我省)", before)
        ):
            failures.append("INFORMAL_FIRST_PERSON_VOICE")
            continue
        if _DOCUMENT_META_LANGUAGE_RE.search(after) and not _DOCUMENT_META_LANGUAGE_RE.search(
            before
        ):
            failures.append("DOCUMENT_META_LANGUAGE")
            continue
        if re.search(
            r"(?:目标文本|原始文本|target_text|replacement_text|\bAction\b|\bClaim\b|\bspan\b)",
            after,
            re.I,
        ) and not re.search(
            r"(?:目标文本|原始文本|target_text|replacement_text|\bAction\b|\bClaim\b|\bspan\b)",
            before,
            re.I,
        ):
            failures.append("DOCUMENT_META_LANGUAGE")
            continue
        if re.search(r"(?:来源事实|相关事实|上述事实)", after) and not re.search(
            r"(?:来源事实|相关事实|上述事实)", before
        ):
            failures.append("VAGUE_EVIDENCE_META_OBJECT")
            continue
        if (
            "包括但不限于" in after
            and "包括但不限于" not in before
            and not any(
                re.search(r"(?:非穷尽|开放范围|包括但不限于)", action.expected_change)
                for action in row_actions
            )
        ):
            failures.append("UNNECESSARY_OPEN_ENDED_BOILERPLATE")
            continue
        if any(
            action.evidence_outcome is EvidenceOutcome.SCOPE_MISMATCH
            and action.action_type
            in {
                RewriteActionType.ADD_SCOPE_BOUNDARY,
                RewriteActionType.STATE_EVIDENCE_BOUNDARY,
            }
            for action in row_actions
        ) and not boundary_language.search(after):
            failures.append("SCOPE_MISMATCH_BOUNDARY_MISSING")
            continue
        stripped_after = boilerplate.sub("", after)
        if (
            stripped_after != after
            and _canonical_superficial_text(stripped_after)
            == _canonical_superficial_text(before)
        ):
            failures.append("BOILERPLATE_ONLY_REWRITE")
            continue
        formatting_authorized = any(
            re.search(
                r"(?:空格|制表符|缩进|多余格式|whitespace|tab)",
                action.expected_change,
                re.I,
            )
            for action in row_actions
        )
        if (
            not formatting_authorized
            and before != after
            and punctuation.sub("", before) == punctuation.sub("", after)
        ):
            failures.append("PUNCTUATION_ONLY_REWRITE")
    return list(dict.fromkeys(failures))


def _verify_semantic_contract(
    original: str,
    decision: ParagraphJudgmentDecision,
    execution: SemanticRevisionExecution,
) -> SemanticRevisionVerification:
    contract = decision.semantic_contract
    if contract is None:
        return SemanticRevisionVerification(
            final_status=SemanticVerificationStatus.HARD_ERROR,
            failure_reasons=["SEMANTIC_CONTRACT_REQUIRED"],
        )
    plan = contract.plan
    final_text = execution.actual_final_text
    mutating_action_ids = {
        action.action_id
        for action in plan.ordered_actions
        if action.origin_type is not RewriteActionOrigin.PROTECTION
        and action.document_patch_required
    }
    action_by_id = {action.action_id: action for action in plan.ordered_actions}

    def material_diff(row: dict[str, object]) -> bool:
        before = str(row.get("before_text") or "")
        after = str(row.get("after_text") or "")
        if _canonical_superficial_text(before) != _canonical_superficial_text(after):
            return True
        return bool(
            before != after
            and any(
                re.search(
                    r"(?:空格|制表符|缩进|多余格式|whitespace|tab)",
                    action_by_id[action_id].expected_change,
                    re.I,
                )
                for action_id in row.get("action_ids") or []
                if action_id in action_by_id
            )
        )

    actual_diff_exists = bool(
        original != final_text
        and any(material_diff(dict(row)) for row in execution.actual_diff_atoms)
    )
    unplanned_diff_atoms = _derive_unplanned_diff_atoms(original, decision, execution)
    failures: list[str] = []
    if mutating_action_ids and not actual_diff_exists:
        failures.append("MUTATING_REWRITE_NO_ACTUAL_DIFF")
    action_results: dict[str, bool] = {}
    for action in plan.ordered_actions:
        predicates = plan.action_acceptance_predicates.get(action.action_id, [])
        passed = bool(predicates) and all(
            _predicate_satisfied(
                predicate,
                original=original,
                final_text=final_text,
                execution=execution,
                decision=decision,
                unplanned_diff_atoms=unplanned_diff_atoms,
            )
            for predicate in predicates
        )
        action_results[action.action_id] = passed
        if not passed:
            failures.append(f"ACTION_PREDICATE_FAILED:{action.action_id}")
    required_results = [
        _predicate_satisfied(
            predicate,
            original=original,
            final_text=final_text,
            execution=execution,
            decision=decision,
            unplanned_diff_atoms=unplanned_diff_atoms,
        )
        for predicate in plan.required_effects
    ]
    all_required = bool(required_results) and all(required_results)
    if not all_required:
        failures.append("REQUIRED_EFFECT_MISSING")
    if unplanned_diff_atoms:
        failures.append("UNPLANNED_DIFF")
    failures.extend(_rewrite_quality_failures(decision, execution))
    structure_preserved = _markdown_structure_issue(original, final_text) is None
    if not structure_preserved:
        failures.append("STRUCTURE_NOT_PRESERVED")
    preserved = all(atom in final_text for atom in plan.preserved_fact_atoms)
    if not preserved:
        failures.append("PRESERVED_FACT_ATOM_CHANGED")
    forbidden_absent = not bool(
        _RAW_SOURCE_RESIDUE_RE.search(final_text)
        and not _RAW_SOURCE_RESIDUE_RE.search(original)
    )
    if not forbidden_absent:
        failures.append("RAW_SOURCE_RESIDUE")
    if _SEARCH_PROCESS_LANGUAGE_RE.search(final_text) and not _SEARCH_PROCESS_LANGUAGE_RE.search(
        original
    ):
        forbidden_absent = False
        failures.append("SEARCH_PROCESS_LANGUAGE_IN_DOCUMENT")
    if _weakens_stricter_local_requirement(original, final_text):
        forbidden_absent = False
        failures.append("STRICTER_LOCAL_REQUIREMENT_WEAKENED")
    if _weakens_normative_strength(original, final_text):
        forbidden_absent = False
        failures.append("NORMATIVE_STRENGTH_CHANGED")
    if _form_field_changed(original, final_text):
        forbidden_absent = False
        failures.append("FORM_FIELD_CHANGED")
    original_attributes = {
        token for token in _COURSE_ATTRIBUTE_TOKENS if token.casefold() in original.casefold()
    }
    final_attributes = {
        token for token in _COURSE_ATTRIBUTE_TOKENS if token.casefold() in final_text.casefold()
    }
    if original_attributes != final_attributes:
        forbidden_absent = False
        failures.append("COURSE_ATTRIBUTE_CHANGED")
    scope_violation = _scope_contract_violation(
        original, final_text, decision, _evidence_text(decision, [])
    )
    if scope_violation is not None:
        forbidden_absent = False
        failures.append(f"EVIDENCE_SCOPE_VIOLATION:{scope_violation[0]}")
    added_numeric = _numeric_tokens(final_text) - _numeric_tokens(original)
    authorized_numeric = _numeric_tokens(
        " ".join(
            [
                *(claim.claim_text for claim in plan.authorized_claims),
                *(action.expected_change for action in plan.ordered_actions),
                *(
                    atom
                    for action in plan.ordered_actions
                    for atom in action.required_atoms
                ),
            ]
        )
    )
    if (
        added_numeric
        and not added_numeric.issubset(authorized_numeric)
        and not any(
            action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT
            and action_results.get(action.action_id, False)
            for action in plan.ordered_actions
        )
    ):
        forbidden_absent = False
        failures.append("UNAUTHORIZED_NUMERIC_DIFF")
    materiality = (
        not execution.actual_diff_atoms and all(action_results.values())
        if plan.materiality_requirement is SemanticMateriality.PRESERVATION_ONLY
        else actual_diff_exists and all(action_results.values())
        if plan.materiality_requirement is SemanticMateriality.EXACT_FIX
        else actual_diff_exists
        and all(
            action_results.get(action.action_id, False)
            for action in plan.ordered_actions
        )
    )
    if not materiality:
        failures.append("MATERIALITY_NOT_SATISFIED")
    citation_keys = {
        (row.get("claim_id"), row.get("source_id"), row.get("span_id"))
        for row in execution.citation_materializations
    }
    obligations_by_action: dict[str, list[SemanticCitationObligation]] = {}
    for item in plan.citation_obligations:
        obligations_by_action.setdefault(item.action_id, []).append(item)
    citation_grounded = all(
        any(
            (item.claim_id, item.source_id, item.span_id) in citation_keys
            for item in candidates
        )
        for candidates in obligations_by_action.values()
    )
    if plan.citation_obligations and not citation_grounded:
        failures.append("CITATION_OBLIGATION_NOT_MATERIALIZED")
    diagnosis_results = {
        diagnosis_id: all(
            action_results.get(action.action_id, False)
            for index, action in enumerate(plan.ordered_actions)
            if action.origin_type is not RewriteActionOrigin.PROTECTION
            and (
                action.origin_task_id == diagnosis_id
                or (
                    not action.origin_task_id
                    and f"diagnosis-{plan.paragraph_id}-{index}" == diagnosis_id
                )
            )
        )
        for diagnosis_id in plan.diagnosis_ids
    }
    if not all(diagnosis_results.values()):
        failures.append("DIAGNOSIS_NOT_SATISFIED")
    failures = list(dict.fromkeys(failures))
    warnings: list[str] = []
    if not failures:
        if re.search(r"[，,]{2,}|[。；;]{2,}", final_text):
            warnings.append("MINOR_PUNCTUATION_REDUNDANCY")
        if any(
            final_text.count(marker) > original.count(marker) + 1
            for marker in ("进一步", "具体而言", "同时", "此外")
        ):
            warnings.append("MINOR_STYLE_REDUNDANCY")
    return SemanticRevisionVerification(
        verified_action_results=action_results,
        diagnosis_satisfied_by_id=diagnosis_results,
        all_required_effects_present=all_required,
        all_forbidden_effects_absent=forbidden_absent,
        all_preserved_atoms_preserved=preserved,
        materiality_satisfied=materiality,
        citation_grounded=citation_grounded,
        unplanned_diff_atoms=unplanned_diff_atoms,
        structure_preserved=structure_preserved,
        final_status=(
            SemanticVerificationStatus.ACCEPT_WITH_WARNING
            if not failures and warnings
            else SemanticVerificationStatus.ACCEPT
            if not failures
            else SemanticVerificationStatus.REPAIR_EVIDENCE
            if any(
                "CLAIM_AUTHORIZATION" in value
                or "EVIDENCE_SOURCE" in value
                for value in failures
            )
            else SemanticVerificationStatus.REPAIR_REWRITE
        ),
        failure_reasons=failures,
        warning_reasons=warnings,
    )


def _verification_accepted(verification: SemanticRevisionVerification) -> bool:
    return verification.final_status in {
        SemanticVerificationStatus.ACCEPT,
        SemanticVerificationStatus.ACCEPT_WITH_WARNING,
    }


def _accepted_validation_route(
    verification: SemanticRevisionVerification,
) -> ValidationRoute:
    return (
        ValidationRoute.ACCEPT_WITH_WARNING
        if verification.final_status
        is SemanticVerificationStatus.ACCEPT_WITH_WARNING
        else ValidationRoute.ACCEPT
    )


def _structure_locks(value: str) -> list[str]:
    locks = [
        line.strip()
        for line in (value or "").splitlines()
        if line.strip().startswith("#")
        or _ORDERED_LIST_RE.match(line)
        or _BULLET_LIST_RE.match(line)
    ]
    html_tags = re.findall(r"</?(?:table|thead|tbody|tr|td|th)\b[^>]*>", value or "", re.I)
    if html_tags:
        locks.append("HTML_TAG_SEQUENCE:" + "|".join(tag.casefold() for tag in html_tags))
    return locks


def _localized_reconstruct(
    base_text: str,
    candidate: str,
    materializations: list[dict[str, str]],
    *,
    preapplied_action_ids: set[str],
) -> str:
    reconstructed = base_text
    applied = False
    for row in materializations:
        action_id = str(row.get("action_id") or "")
        if action_id in preapplied_action_ids:
            continue
        before = str(row.get("before_text") or "")
        after = str(row.get("after_text") or "")
        if not before or not after or after not in candidate:
            continue
        if reconstructed.count(before) != 1:
            continue
        reconstructed = reconstructed.replace(before, after, 1)
        applied = True
    return reconstructed if applied else candidate


def _restore_leading_heading_block(reference: str, candidate: str) -> str:
    leading: list[str] = []
    for line in (reference or "").splitlines():
        stripped = line.strip()
        if not stripped:
            if leading:
                continue
            continue
        if stripped.startswith("#"):
            leading.append(line)
            continue
        break
    missing = [heading for heading in leading if heading.strip() not in candidate]
    if not missing:
        return candidate
    prefix = "\n\n".join(missing)
    return f"{prefix}\n\n{candidate.lstrip()}"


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


def _canonical_meaningful_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").casefold()
    text = _DOCUMENT_META_LANGUAGE_RE.sub("", text)
    text = re.sub(r"^\s*#{1,10}\s*", "", text, flags=re.M)
    for word in ("以及", "并且", "同时", "并", "及", "与", "和"):
        text = text.replace(word, "和")
    return re.sub(r"[\W_]+", "", text)


def _is_substantive(
    original: str,
    proposal: str,
    rewrite_type: ParagraphJudgmentRewriteType,
) -> bool:
    original_compact = "".join((original or "").split())
    proposal_compact = "".join((proposal or "").split())
    duplicate_issue = _duplicate_block_issue(original, proposal)
    if duplicate_issue is not None:
        return False
    if _RAW_SOURCE_RESIDUE_RE.search(proposal or "") and not _RAW_SOURCE_RESIDUE_RE.search(
        original or ""
    ):
        return False
    if not proposal_compact or proposal_compact == original_compact:
        return False
    if _canonical_meaningful_text(original) == _canonical_meaningful_text(proposal):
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
    # Numeric facts are compared as normalized atoms elsewhere. Requiring the
    # original numeral spelling here caused equivalent ``五年`` -> ``5年``
    # paraphrases to fail exact-string preservation.
    return {
        constraint
        for constraint in decision.protected_constraints
        if constraint and constraint in (original or "")
    }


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

    heading_pattern = re.compile(r"^\s*(#{1,})\s*(.*)$")
    original_headings = [
        match.group(1)
        for line in original_lines
        if (match := heading_pattern.match(line)) is not None
    ]
    proposal_headings = [
        match.group(1)
        for line in proposal_lines
        if (match := heading_pattern.match(line)) is not None
    ]
    # Text inside a heading may itself be an authorised target.  Structure is
    # the ordered marker/level sequence; exact heading prose is protected by
    # span ownership and the unplanned-diff validator, not by a global string
    # lock that makes legitimate heading repair impossible.
    if original_headings != proposal_headings:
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
    proposal_labels = {label.strip() for label in _BOLD_FIELD_RE.findall(proposal)}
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
    html_pattern = re.compile(r"</?(?:table|thead|tbody|tr|td|th)\b[^>]*>", re.I)
    original_html = [
        re.match(r"</?\w+", tag).group(0).casefold()
        for tag in html_pattern.findall(original or "")
    ]
    proposal_html = [
        re.match(r"</?\w+", tag).group(0).casefold()
        for tag in html_pattern.findall(proposal or "")
    ]
    if original_html != proposal_html:
        return "HTML_TABLE_STRUCTURE_CHANGED"
    return None


def _normalized_block(value: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", value or "").casefold())


def _block_similarity(left: str, right: str) -> float:
    left_tokens = _semantic_unit_tokens(left)
    right_tokens = _semantic_unit_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _duplicate_block_issue(original: str, proposal: str) -> str | None:
    """Catch repeated/moved major blocks without document-specific IDs or text."""

    original_headings = [
        line.strip() for line in (original or "").splitlines() if line.strip().startswith("#")
    ]
    proposal_lines = (proposal or "").splitlines()
    first_content_index = next(
        (index for index, line in enumerate(proposal_lines) if line.strip()),
        None,
    )
    if original_headings and first_content_index is not None:
        first_heading = original_headings[0]
        first_line = proposal_lines[first_content_index].strip()
        if first_line != first_heading and first_heading in proposal:
            heading_index = next(
                (
                    index
                    for index, line in enumerate(proposal_lines)
                    if line.strip() == first_heading
                ),
                first_content_index,
            )
            prefix = "\n".join(proposal_lines[:heading_index])
            if len(_normalized_block(prefix)) >= 24:
                trailing_blocks = [
                    block
                    for block in re.split(r"\n\s*\n+", proposal[proposal.index(first_heading) :])
                    if len(_normalized_block(block)) >= 24
                ]
                if any(_block_similarity(prefix, block) >= 0.58 for block in trailing_blocks):
                    return "DUPLICATED_PREFIX_BEFORE_HEADING"
            return "HEADING_MOVED"

    original_blocks = [
        _normalized_block(block)
        for block in re.split(r"\n\s*\n+", original or "")
        if len(_normalized_block(block)) >= 32
    ]
    proposal_blocks = [
        _normalized_block(block)
        for block in re.split(r"\n\s*\n+", proposal or "")
        if len(_normalized_block(block)) >= 32
    ]
    for block in set(proposal_blocks):
        if proposal_blocks.count(block) > max(1, original_blocks.count(block)):
            return "DUPLICATED_MAJOR_BLOCK"
    for index, left in enumerate(proposal_blocks):
        for right in proposal_blocks[index + 1 :]:
            if left != right and SequenceMatcher(a=left, b=right).ratio() >= 0.92:
                return "DUPLICATED_HIGH_OVERLAP_BLOCK"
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


_NORMATIVE_STRENGTH_PATTERNS: tuple[tuple[int, re.Pattern[str]], ...] = (
    (5, re.compile(r"(?:方可|只有[^。；]{0,30}才(?:可|能)|必须|务必|严禁|不得|禁止|须|must|shall|required)", re.I)),
    (4, re.compile(r"(?:应当|应予|should be required)", re.I)),
    (3, re.compile(r"(?<!一般)(?<!原则上)应(?:当)?|should", re.I)),
    (2, re.compile(r"(?:一般应|原则上应|通常应)", re.I)),
    (1, re.compile(r"(?:可以|可予|可申请|may|can)", re.I)),
    (0, re.compile(r"(?:建议|鼓励|宜|recommended|encouraged)", re.I)),
)


def _normative_strengths(value: str) -> list[int]:
    text = value or ""
    return [rank for rank, pattern in _NORMATIVE_STRENGTH_PATTERNS if pattern.search(text)]


def _normative_strength(value: str) -> int | None:
    strengths = _normative_strengths(value)
    return max(strengths) if strengths else None


def _weakens_normative_strength(original: str, proposal: str) -> bool:
    original_strengths = _normative_strengths(original)
    proposal_strengths = _normative_strengths(proposal)
    if original_strengths and proposal_strengths and max(proposal_strengths) < max(original_strengths):
        return True
    if original_strengths and not proposal_strengths:
        return True
    proposal_clauses = [
        clause
        for clause in re.split(r"[。！？；;.!?\n]+", proposal or "")
        if clause.strip()
    ]
    for original_clause in re.split(r"[。！？；;.!?\n]+", original or ""):
        original_rank = _normative_strength(original_clause)
        original_tokens = _semantic_unit_tokens(original_clause)
        if original_rank is None or not original_tokens:
            continue
        aligned: list[tuple[float, str]] = []
        for proposal_clause in proposal_clauses:
            proposal_tokens = _semantic_unit_tokens(proposal_clause)
            if not proposal_tokens:
                continue
            overlap = len(original_tokens & proposal_tokens) / len(original_tokens)
            if overlap >= 0.45:
                aligned.append((overlap, proposal_clause))
        if not aligned:
            continue
        proposal_rank = _normative_strength(max(aligned, key=lambda row: row[0])[1])
        if proposal_rank is None or proposal_rank < original_rank:
            return True
    original_text = (original or "").casefold()
    proposal_text = (proposal or "").casefold()
    original_implements = any(value in original_text for value in _IMPLEMENTATION_VERBS)
    proposal_implements = any(value in proposal_text for value in _IMPLEMENTATION_VERBS)
    proposal_supports_only = any(value in proposal_text for value in _SUPPORT_ONLY_VERBS)
    return bool(original_implements and not proposal_implements and proposal_supports_only)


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


_FACT_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_.])(?P<number>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>%|学分|课时|学时|学期|小时|周|个月|月|年|人|次|元|万元|条|项|个|名|家|份)"
    r"(?![A-Za-z0-9_.])",
    re.I,
)
_CHINESE_FACT_NUMBER_RE = re.compile(
    r"(?P<number>[零〇一二三四五六七八九十百千万两]+)\s*"
    r"(?P<unit>%|学分|课时|学时|学期|小时|周|个月|月|年|人|次|元|万元|条|项|个|名|家|份)"
)
_CHINESE_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
                   "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CHINESE_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def _chinese_number_value(value: str) -> int | None:
    if not value:
        return None
    if all(char in _CHINESE_DIGITS for char in value):
        return int("".join(str(_CHINESE_DIGITS[char]) for char in value))
    total = 0
    section = 0
    number = 0
    for char in value:
        if char in _CHINESE_DIGITS:
            number = _CHINESE_DIGITS[char]
            continue
        unit = _CHINESE_UNITS.get(char)
        if unit is None:
            return None
        if unit == 10000:
            section = (section + number) * unit
            total += section
            section = 0
        else:
            section += (number or 1) * unit
        number = 0
    return total + section + number


def _canonical_number(number: str, unit: str) -> str:
    parsed = float(number)
    rendered = str(int(parsed)) if parsed.is_integer() else str(parsed).rstrip("0").rstrip(".")
    return f"{rendered}{unit.casefold()}"


def _numeric_tokens(value: str) -> set[str]:
    """Return factual number+unit atoms, excluding headings, row indices and IDs."""

    text = unicodedata.normalize("NFKC", value or "")
    tokens = {
        _canonical_number(match.group("number"), match.group("unit"))
        for match in _FACT_NUMBER_RE.finditer(text)
    }
    for match in _CHINESE_FACT_NUMBER_RE.finditer(text):
        # Parenthesized unit headers such as ``（万元）`` are metadata, not a
        # numeric fact.  Treating the bare ``万`` as a Chinese number produced
        # a phantom ``0元`` obligation and rejected correctly materialized
        # evidence from tabular source summaries.
        if (
            match.start() > 0
            and match.end() < len(text)
            and text[match.start() - 1] in "(（"
            and text[match.end()] in ")）"
        ):
            continue
        parsed = _chinese_number_value(match.group("number"))
        if parsed is not None:
            tokens.add(f"{parsed}{match.group('unit').casefold()}")
    tokens.update(
        re.sub(r"\s+", "", match.group(0)).casefold()
        for match in _DATE_ATOM_RE.finditer(text)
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
    writable_claims = [
        claim.claim_text
        for claim in decision.evidence_claims
        if claim.admission is EvidenceClaimAdmission.WRITABLE and claim.claim_text
    ]
    structured_rows = [
        row
        for row in contract.get("structured_evidence", [])
        if isinstance(row, dict)
    ]
    return " ".join(
        [
            *allowed_claims,
            *writable_claims,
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
    for match in _NAMED_SCOPE_ATOM_RE.finditer(text):
        atom = match.group(0)
        # The broad suffix matcher also sees discourse fragments such as
        # “并且这些岗位” and “这体现了对专业”. They are not named factual
        # scopes and previously produced false UNPLANNED_DIFF failures.
        if re.match(
            r"^(?:并且|同时|此外|这些|该|本|现有(?:证据|材料)|证据(?:仅|只)|"
            r"不能据此|不足以|不代表|未(?:能|提供|证明)|"
            r"这(?:体现|说明|表明))",
            atom,
        ):
            continue
        atoms.add(atom)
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
    atom_folded = re.sub(r"[\s《》〈〉]", "", atom or "").casefold()
    evidence_folded = re.sub(r"[\s《》〈〉]", "", evidence_text or "").casefold()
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


def _canonical_fact_text(value: str) -> str:
    text = re.sub(r"[*_`\s，,。；;：:、（）()]+", "", value or "").casefold()
    for source, target in (
        ("人才培养方案", "方案"),
        ("本方案", "方案"),
        ("既有", ""),
        ("以及", "和"),
        ("及", "和"),
        ("与", "和"),
        ("并且", ""),
        ("同时", ""),
        ("并", ""),
        ("具备", "具有"),
        ("制订", "制定"),
        ("相衔接", "关联"),
        ("体现", "关联"),
        ("服务", "用于"),
    ):
        text = text.replace(source, target)
    return text


def _factually_equivalent_atom(atom: str, original: str, proposal: str = "") -> bool:
    atom_canonical = _canonical_fact_text(atom)
    original_canonical = _canonical_fact_text(original)
    if atom_canonical and atom_canonical in original_canonical:
        return True
    if any(atom.endswith(suffix) for suffix in _STRICT_INSTITUTIONAL_SUFFIXES):
        return False
    # “本方案/既有” narrows a sentence back to this document; it does not add
    # an external scope.  Treat that document-facing qualification as an alias
    # only when the scoped object already exists and no hard atom is introduced.
    if (
        ("本方案" in atom or "既有" in atom)
        and any(
            marker in atom and marker in original
            for marker in ("岗位", "专业", "规定", "办法", "课程")
        )
        and not (_numeric_tokens(atom) - _numeric_tokens(original))
        and not _new_markers(original, atom, _NORMATIVE_ATOMS)
    ):
        return True
    atom_tokens = _semantic_unit_tokens(atom_canonical)
    original_tokens = _semantic_unit_tokens(original_canonical)
    if not atom_tokens:
        return False
    coverage = len(atom_tokens.intersection(original_tokens)) / len(atom_tokens)
    new_numbers = _numeric_tokens(atom) - _numeric_tokens(original)
    new_normative = _new_markers(original, atom, _NORMATIVE_ATOMS)
    if coverage >= 0.8 and not new_numbers and not new_normative:
        return True
    proposal_clause = next(
        (
            clause
            for clause in re.split(r"[。！？；\n]+", proposal or "")
            if atom and atom in clause
        ),
        "",
    )
    clause_tokens = _semantic_unit_tokens(_canonical_fact_text(proposal_clause))
    clause_coverage = (
        len(clause_tokens & original_tokens) / len(clause_tokens)
        if clause_tokens
        else 0.0
    )
    return clause_coverage >= 0.62 and not new_numbers and not new_normative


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
        if _lexical_only_equivalent(atom, original) or _factually_equivalent_atom(
            atom, original, proposal
        ):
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
    if _numeric_tokens(proposal_text) - _numeric_tokens(original_text):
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


def _internal_conflict_numeric_authorized(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
) -> bool:
    changed = _numeric_tokens(original) ^ _numeric_tokens(proposal)
    if not changed:
        return False
    return any(
        action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT
        and all(
            atom in re.sub(r"\s+", "", action.expected_change).casefold()
            for atom in (_numeric_tokens(proposal) - _numeric_tokens(original))
        )
        for action in decision.actions
    )


def _evidence_numeric_authorized(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
) -> bool:
    writable_by_id = {
        claim.claim_id: claim
        for claim in decision.evidence_claims
        if claim.admission is EvidenceClaimAdmission.WRITABLE
    }
    selected = {
        claim_id
        for action in decision.actions
        if action.action_type
        in {RewriteActionType.FACT_CORRECTION, RewriteActionType.INSERT_EVIDENCE}
        for claim_id in action.selected_claim_ids
        if claim_id in writable_by_id
    }
    added = _numeric_tokens(proposal) - _numeric_tokens(original)
    authorized = _numeric_tokens(
        " ".join(writable_by_id[claim_id].claim_text for claim_id in selected)
    )
    return bool(added and added.issubset(authorized))


def _action_completion_issue(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    execution: _ExecutionEvidence | None = None,
) -> str | None:
    """Return the first machine-readable incomplete/unauthorised action reason."""

    writable_claim_ids = {
        claim.claim_id
        for claim in decision.evidence_claims
        if claim.admission.value == "WRITABLE"
    }
    execution = execution or _ExecutionEvidence()
    executable_actions = [
        action
        for action in decision.actions
        if action.action_type not in _NON_EXECUTABLE_ACTION_TYPES
    ]
    materialized_by_id = {
        str(row.get("action_id") or ""): row
        for row in execution.action_materializations
        if row.get("action_id")
    }
    if execution.declared:
        required_ids = {action.action_id for action in executable_actions}
        applied_ids = set(execution.applied_action_ids)
        if execution.uncompleted_action_ids:
            return "ACTION_PARTIALLY_EXECUTED:UNCOMPLETED_ACTION_IDS"
        if required_ids - applied_ids:
            return "OUTPUT_SCHEMA_INVALID:MISSING_APPLIED_ACTION_IDS"
        if any(value is False for value in execution.self_check.values()):
            return "OUTPUT_SCHEMA_INVALID:SELF_CHECK_FAILED"
        for action in executable_actions:
            row = materialized_by_id.get(action.action_id)
            if row is None:
                return f"OUTPUT_SCHEMA_INVALID:MISSING_MATERIALIZATION:{action.action_id}"
            before_text = str(row.get("before_text") or "")
            after_text = str(row.get("after_text") or "")
            if before_text and before_text not in original and before_text != action.target_text:
                return f"OUTPUT_SCHEMA_INVALID:BEFORE_TEXT_MISMATCH:{action.action_id}"
            if after_text and after_text not in proposal:
                return f"ACTION_NOT_EXECUTED:MATERIALIZATION_NOT_IN_TEXT:{action.action_id}"
        claim_materialized_ids = {
            str(row.get("claim_id") or "")
            for row in execution.claim_materializations
            if row.get("claim_id")
            and str(row.get("materialized_text") or "") in proposal
        }
        for action in executable_actions:
            if action.action_type in {
                RewriteActionType.FACT_CORRECTION,
                RewriteActionType.INSERT_EVIDENCE,
                RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
            } and action.selected_claim_ids and not set(action.selected_claim_ids).intersection(
                claim_materialized_ids
            ):
                return f"CLAIM_NOT_MATERIALIZED:{action.action_id}"
    completed = 0
    for action in decision.actions:
        action_type = action.action_type
        if action_type is RewriteActionType.PRESERVE_VALUE:
            if any(value and value not in proposal for value in action.must_preserve):
                return "ACTION_INCOMPLETE:PRESERVE_VALUE"
            continue
        if action_type is RewriteActionType.PRESERVE_COURSE_ATTRIBUTE:
            if any(value and value.casefold() not in proposal.casefold() for value in action.must_preserve):
                return "ACTION_INCOMPLETE:PRESERVE_COURSE_ATTRIBUTE"
            continue
        if action_type is RewriteActionType.PROTECT_FIELD:
            if action.target_text and action.target_text not in proposal:
                return "ACTION_INCOMPLETE:PROTECT_FIELD"
            continue
        if action.target_text and action.target_text not in original:
            return "ACTION_TARGET_NOT_FOUND"
        if action_type in {RewriteActionType.FACT_CORRECTION, RewriteActionType.INSERT_EVIDENCE}:
            if not action.selected_claim_ids or not set(action.selected_claim_ids).issubset(writable_claim_ids):
                return "ACTION_WITHOUT_WRITABLE_CLAIM"
        if action_type in {RewriteActionType.FIX_TYPO, RewriteActionType.NORMALIZE_TERM}:
            expected_text = _expected_literal(action_type, action.expected_change)
            done = action.target_text not in proposal and bool(
                expected_text and expected_text in proposal
            )
        elif action_type is RewriteActionType.REMOVE_DUPLICATION:
            done = (
                original.count(action.target_text) > proposal.count(action.target_text) >= 1
            )
        elif action_type in {
            RewriteActionType.RESTRUCTURE_SENTENCE,
            RewriteActionType.REPAIR_STRUCTURE,
        }:
            done = bool(action.target_text and action.target_text not in proposal and proposal != original)
        elif action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT:
            expected_text = _expected_literal(action_type, action.expected_change)
            done = bool(
                action.target_text not in proposal
                and expected_text
                and expected_text in re.sub(r"\s+", "", proposal)
            )
        elif action_type in {
            RewriteActionType.PRESERVE_ORIGINAL_AGAINST_HYPOTHESIS,
            RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
            RewriteActionType.NARROW_CLAIM,
            RewriteActionType.STATE_EVIDENCE_BOUNDARY,
            RewriteActionType.ADD_SCOPE_BOUNDARY,
            RewriteActionType.QUALIFY_UNSUPPORTED_ASSERTION,
        }:
            declared_done = action.action_id in materialized_by_id
            done = bool(
                declared_done
                or (
                    proposal != original
                    and action.target_text
                    and action.target_text not in proposal
                    and not _SEARCH_PROCESS_LANGUAGE_RE.search(proposal)
                )
            )
        else:
            expected_tokens = _semantic_unit_tokens(action.expected_change)
            proposal_tokens = _semantic_unit_tokens(proposal)
            token_overlap = (
                len(expected_tokens & proposal_tokens) / len(expected_tokens)
                if expected_tokens
                else 0.0
            )
            expected_numbers = _numeric_tokens(action.expected_change)
            target_condition = (
                True
                if action_type is RewriteActionType.INSERT_EVIDENCE
                else action.target_text not in proposal
            )
            done = bool(
                target_condition
                and (
                    token_overlap >= 0.35
                    or (expected_numbers and expected_numbers.issubset(_numeric_tokens(proposal)))
                )
            )
        if execution.declared and action.action_id in materialized_by_id and action_type not in {
            RewriteActionType.FIX_TYPO,
            RewriteActionType.NORMALIZE_TERM,
            RewriteActionType.REMOVE_DUPLICATION,
            RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
        }:
            done = True
        if not done:
            return f"ACTION_INCOMPLETE:{action_type.value}"
        completed += 1
    if decision.rewrite_required and completed == 0:
        return "NO_EXECUTABLE_REWRITE_ACTION"
    return None


def _deterministic_quality_result(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    sources: list[Source] | None = None,
    execution: _ExecutionEvidence | None = None,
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
            bool(contract.get("has_safe_allowed_claim"))
            or any(
                claim.admission is EvidenceClaimAdmission.WRITABLE
                for claim in decision.evidence_claims
            )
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
    exact_structure_execution = _apply_exact_actions(original, decision)
    structure_reference = exact_structure_execution.text
    authorized_exact_candidate = bool(
        exact_structure_execution.applied_action_ids
        and _canonical_superficial_text(structure_reference)
        == _canonical_superficial_text(proposal)
    )
    if (
        not authorized_exact_candidate
        and len(original_compact) >= 40
        and len(proposal_compact) < int(len(original_compact) * 0.6)
    ):
        return _ValidationResult("EXCESSIVE_DELETION", "EXCESSIVE_DELETION")

    original_lines = [
        line.strip() for line in (structure_reference or "").splitlines() if line.strip()
    ]
    if original_lines and original_lines[0].startswith("#"):
        if original_lines[0] not in (proposal or ""):
            return _ValidationResult("TITLE_REMOVED", "TITLE_REMOVED")

    structure_issue = _markdown_structure_issue(structure_reference, proposal)
    if structure_issue is not None:
        return _ValidationResult("MALFORMED_STRUCTURE", structure_issue)
    if not authorized_exact_candidate and _drops_core_content(original, proposal):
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
    internal_numeric_authorized = _internal_conflict_numeric_authorized(
        original, proposal, decision
    )
    added_numeric = _numeric_tokens(proposal) - _numeric_tokens(original)
    evidence_numeric = _numeric_tokens(evidence_text)
    unsupported_numeric = added_numeric - evidence_numeric
    if unsupported_numeric and not internal_numeric_authorized:
        return _ValidationResult(
            "UNSUPPORTED_NUMERIC_ADDITION",
            "NUMERIC_ATOM_NOT_AUTHORIZED",
            added_numeric_atoms=tuple(sorted(unsupported_numeric)),
        )
    if _unsupported_course_content(original, proposal, evidence_text):
        return _ValidationResult(
            "UNSUPPORTED_COURSE_CONTENT", "COURSE_CONTENT_NOT_AUTHORIZED"
        )
    if _SEARCH_PROCESS_LANGUAGE_RE.search(proposal or "") and not _SEARCH_PROCESS_LANGUAGE_RE.search(
        original or ""
    ):
        return _ValidationResult(
            "UNSUPPORTED_EXTERNAL_FACT", "SEARCH_PROCESS_LANGUAGE_IN_DOCUMENT"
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
    if (
        any(constraint not in proposal for constraint in explicit_protected)
        and not internal_numeric_authorized
    ):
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
        if not correction_supported and not internal_numeric_authorized:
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
        if not internal_numeric_authorized and _numeric_tokens(original) != _numeric_tokens(
            proposal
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
    original_attributes = {
        token for token in _COURSE_ATTRIBUTE_TOKENS if token.casefold() in original.casefold()
    }
    proposal_attributes = {
        token for token in _COURSE_ATTRIBUTE_TOKENS if token.casefold() in proposal.casefold()
    }
    if original_attributes != proposal_attributes:
        return _ValidationResult(
            "PROTECTED_COURSE_ATTRIBUTE_CHANGED",
            "COURSE_ATTRIBUTE_CHANGED",
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )
    empty_fields = [match.group(0) for match in _EMPTY_FORM_FIELD_RE.finditer(original)]
    if any(field not in proposal for field in empty_fields):
        return _ValidationResult(
            "PROTECTED_FORM_FIELD_FILLED",
            "FORM_FIELD_CHANGED",
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )
    action_issue = _action_completion_issue(original, proposal, decision, execution)
    if action_issue is not None:
        return _ValidationResult(
            "ACTION_INCOMPLETE",
            action_issue,
            lexical_only_atoms_ignored=tuple(sorted(lexical_only)),
        )
    narrow_action_completed = bool(
        decision.actions
        and all(
            action.action_type
            in {
                RewriteActionType.FIX_TYPO,
                RewriteActionType.REMOVE_DUPLICATION,
                RewriteActionType.NORMALIZE_TERM,
                RewriteActionType.REPAIR_STRUCTURE,
                RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
            }
            for action in decision.actions
            if action.action_type not in _NON_EXECUTABLE_ACTION_TYPES
        )
    )
    executable_action_ids = {
        action.action_id
        for action in decision.actions
        if action.action_type not in _NON_EXECUTABLE_ACTION_TYPES
    }
    materialized_action_ids = {
        str(row.get("action_id") or "")
        for row in (execution.action_materializations if execution else ())
        if row.get("action_id")
        and str(row.get("after_text") or "")
        and str(row.get("after_text") or "") in proposal
    }
    structured_action_completed = bool(
        execution
        and execution.declared
        and not execution.uncompleted_action_ids
        and executable_action_ids
        and executable_action_ids.issubset(set(execution.applied_action_ids))
        and executable_action_ids.issubset(materialized_action_ids)
        and proposal_compact != original_compact
    )
    if insubstantial and not narrow_action_completed:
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
    if follow_up.reason is not None:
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
        quality_grade="CORRECTED",
        quality_violations=[warning] if warning else [],
        fallback_used=False,
        claim_type=ClaimType.DESCRIPTIVE_CONTENT,
        rewrite_policy=policy,
        rewrite_execution_kind=RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE,
        search_rewrite_type=rewrite_type.value,
        source_urls=list(decision.source_urls),
        evidence_type=decision.evidence_type.value if decision.evidence_type else "",
        source_confidence=decision.source_confidence.value,
        direct_decision_source="PARAGRAPH_JUDGMENT",
    )


def _failed_rewrite_metadata(
    decision: ParagraphJudgmentDecision,
    *,
    failure_reason: str,
    validation_route: ValidationRoute = ValidationRoute.HARD_ERROR,
    initial_validation_route: ValidationRoute = ValidationRoute.HARD_ERROR,
    repair_reason_codes: list[str] | None = None,
    repair_action_ids: list[str] | None = None,
    repair_origin_task_ids: list[str] | None = None,
    rewrite_repair_attempt_count: int = 0,
    evidence_repair_attempt_count: int = 0,
) -> RewriteMetadata:
    """Represent one completed attempt that produced no acceptable Revision."""

    rewrite_type = decision.rewrite_type
    return RewriteMetadata(
        paragraph_id=decision.paragraph_id,
        rewrite_type=(
            _public_rewrite_type(decision)
            if rewrite_type is not None
            else "PRESERVATION_ONLY"
        ),
        diagnosis_title=decision.diagnosis_title,
        diagnosis_content=decision.diagnosis_content,
        revision_reason_plan=decision.revision_reason_plan or decision.reason,
        revision_basis=decision.revision_basis or decision.basis,
        applied_change_summary="",
        applied_change_summary_fallback=False,
        validation_route=validation_route,
        initial_validation_route=initial_validation_route,
        repair_reason_codes=list(repair_reason_codes or [failure_reason]),
        repair_action_ids=list(repair_action_ids or []),
        repair_origin_task_ids=list(repair_origin_task_ids or []),
        rewrite_repair_attempt_count=rewrite_repair_attempt_count,
        evidence_repair_attempt_count=evidence_repair_attempt_count,
        hypothesis_ids=list(
            dict.fromkeys([*decision.internal_claim_ids, *decision.external_task_ids])
        ),
        source_ids=list(decision.source_ids),
        structured_result_ids=list(decision.structured_result_ids),
        decision_reason=decision.reason,
        rewrite_mode=_mode(rewrite_type) if rewrite_type is not None else None,
        quality_status="FAILED",
        quality_grade="REJECTED",
        quality_violations=[failure_reason],
        fallback_used=False,
        claim_type=ClaimType.DESCRIPTIVE_CONTENT,
        rewrite_policy=(
            _policy(rewrite_type)
            if rewrite_type is not None
            else RewritePolicy.NO_OP
        ),
        rewrite_execution_kind=RewriteExecutionKind.PRESERVE_EXACT,
        search_rewrite_type=rewrite_type.value if rewrite_type is not None else "",
        source_urls=list(decision.source_urls),
        evidence_type=decision.evidence_type.value if decision.evidence_type else "",
        source_confidence=decision.source_confidence.value,
        direct_decision_source="PARAGRAPH_JUDGMENT",
    )


def _proposal_candidate(
    proposal: object,
    *,
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    exact_execution: _ExactExecution,
) -> tuple[str, _ExecutionEvidence, str, bool]:
    summary = str(getattr(proposal, "applied_change_summary", "") or "").strip()
    action_materializations = [
        dict(row)
        for row in getattr(proposal, "action_materializations", []) or []
        if isinstance(row, dict)
    ]
    claim_materializations = [
        dict(row)
        for row in getattr(proposal, "claim_materializations", []) or []
        if isinstance(row, dict)
    ]
    applied_action_ids = [
        str(value)
        for value in getattr(proposal, "applied_action_ids", []) or []
        if value
    ]
    uncompleted_action_ids = [
        str(value)
        for value in getattr(proposal, "uncompleted_action_ids", []) or []
        if value
    ]
    self_check = dict(getattr(proposal, "self_check", {}) or {})
    declared = bool(
        applied_action_ids
        or uncompleted_action_ids
        or action_materializations
        or claim_materializations
        or self_check
    )
    text = _strip_raw_citation_markers(str(proposal or ""))
    if text and action_materializations:
        text = _localized_reconstruct(
            exact_execution.text,
            text,
            action_materializations,
            preapplied_action_ids=set(exact_execution.applied_action_ids),
        )
    corrected = False
    if text:
        enforced = _apply_exact_actions(text, decision)
        text = enforced.text
        restored = _restore_leading_heading_block(exact_execution.text, text)
        corrected = restored != text
        text = restored
    else:
        enforced = _ExactExecution(text="")
    execution = _ExecutionEvidence(
        declared=declared,
        applied_action_ids=tuple(
            dict.fromkeys(
                [
                    *applied_action_ids,
                    *exact_execution.applied_action_ids,
                    *enforced.applied_action_ids,
                ]
            )
        ),
        uncompleted_action_ids=tuple(uncompleted_action_ids),
        action_materializations=tuple(
            [
                *action_materializations,
                *[dict(row) for row in exact_execution.materializations],
                *[dict(row) for row in enforced.materializations],
            ]
        ),
        claim_materializations=tuple(claim_materializations),
        self_check={str(key): bool(value) for key, value in self_check.items()},
    )
    return text, execution, summary, corrected


def _failed_action_ids(
    decision: ParagraphJudgmentDecision,
    proposal: str,
    validation: _ValidationResult,
) -> list[str]:
    subrule = validation.subrule
    explicit = [
        action.action_id for action in decision.actions if action.action_id and action.action_id in subrule
    ]
    if explicit:
        return explicit
    if validation.reason == "ACTION_INCOMPLETE":
        action_name = subrule.rsplit(":", 1)[-1]
        matched = [
            action.action_id
            for action in decision.actions
            if action.action_type.value == action_name
        ]
        if matched:
            return matched
    likely = [
        action.action_id
        for action in decision.actions
        if action.action_type not in _NON_EXECUTABLE_ACTION_TYPES
        and (not proposal or action.target_text in proposal)
    ]
    return likely or [
        action.action_id
        for action in decision.actions
        if action.action_type not in _NON_EXECUTABLE_ACTION_TYPES
    ]


def validate_and_route(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    sources: list[Source] | None = None,
    execution: _ExecutionEvidence | None = None,
    *,
    provider_error: str = "",
) -> tuple[ValidationRouterResult, _ValidationResult]:
    """Classify one V1 candidate; never silently convert a failure to KEEP."""

    if not original.strip():
        validation = _ValidationResult("MISSING_ORIGINAL_PARAGRAPH", "MISSING_ORIGINAL_PARAGRAPH")
        return ValidationRouterResult(
            route=ValidationRoute.HARD_ERROR,
            reason_codes=[validation.reason],
            repair_instruction="原段落缺失，无法安全修复",
        ), validation
    missing_anchors = [
        action.action_id
        for action in decision.actions
        if action.action_type not in _NON_EXECUTABLE_ACTION_TYPES
        and action.target_text
        and action.target_text not in original
    ]
    if missing_anchors:
        validation = _ValidationResult("MISSING_ACTION_ANCHOR", "MISSING_ACTION_ANCHOR")
        return ValidationRouterResult(
            route=ValidationRoute.HARD_ERROR,
            reason_codes=[validation.reason],
            failed_action_ids=missing_anchors,
            repair_instruction="Action Contract 的原文锚点不存在",
        ), validation
    validation = (
        _ValidationResult("PROVIDER_ERROR", provider_error)
        if provider_error
        else _deterministic_quality_result(original, proposal, decision, sources, execution)
        if proposal
        else _ValidationResult("EMPTY_REWRITE_CANDIDATE", "EMPTY_REWRITE_CANDIDATE")
    )
    if validation.reason is None:
        return ValidationRouterResult(route=ValidationRoute.ACCEPT), validation
    reason_codes = list(
        dict.fromkeys(value for value in (validation.reason, validation.subrule) if value)
    )
    failed_ids = _failed_action_ids(decision, proposal, validation)
    writable_claim_ids = {
        claim.claim_id
        for claim in decision.evidence_claims
        if claim.admission is EvidenceClaimAdmission.WRITABLE
    }
    missing_claim_ids = list(
        dict.fromkeys(
            claim_id
            for action in decision.actions
            for claim_id in action.selected_claim_ids
            if claim_id not in writable_claim_ids
        )
    )
    needs_evidence = bool(
        validation.reason == "EVIDENCE_REWRITE_WITHOUT_EVIDENCE"
        or "ACTION_WITHOUT_WRITABLE_CLAIM" in validation.subrule
        or missing_claim_ids
        and any(
            action.action_type
            in {RewriteActionType.FACT_CORRECTION, RewriteActionType.INSERT_EVIDENCE}
            for action in decision.actions
        )
    )
    route = ValidationRoute.REPAIR_EVIDENCE if needs_evidence else ValidationRoute.REPAIR_REWRITE
    affected = [
        ValidationAffectedSpan(
            original_text=action.target_text,
            candidate_text=next(
                (
                    str(row.get("after_text") or "")
                    for row in (execution.action_materializations if execution else ())
                    if row.get("action_id") == action.action_id
                ),
                "",
            ),
        )
        for action in decision.actions
        if action.action_id in failed_ids
    ]
    protected = list(
        dict.fromkeys(
            [
                *decision.protected_constraints,
                *_protected_values(original, decision),
                *_numeric_tokens(original),
                *(
                    token
                    for token in _COURSE_ATTRIBUTE_TOKENS
                    if token.casefold() in original.casefold()
                ),
            ]
        )
    )
    instruction = (
        "修复 Claim 准入或范围关系并重建受影响 Action Contract；不得改变 origin_task_id"
        if needs_evidence
        else "只修复列出的执行、结构、保护值、规范强度或实质性缺陷；保留候选中已正确完成的动作"
    )
    return ValidationRouterResult(
        route=route,
        reason_codes=reason_codes,
        failed_action_ids=failed_ids,
        affected_spans=affected,
        protected_items_to_restore=protected,
        missing_claim_ids=missing_claim_ids,
        evidence_problem=validation.subrule if needs_evidence else None,
        repair_instruction=instruction,
    ), validation


def _form_field_changed(original: str, proposal: str) -> bool:
    empty_fields = [match.group(0) for match in _EMPTY_FORM_FIELD_RE.finditer(original)]
    if any(field not in proposal for field in empty_fields):
        return True
    if re.search(r"(?:签名|签字|盖章|审批|审核)", original):
        empty_cell = re.compile(r"<td(?:\s[^>]*)?>\s*(?:<p>\s*</p>\s*)?</td>", re.I)
        if len(empty_cell.findall(proposal)) < len(empty_cell.findall(original)):
            return True
    return False


def minimal_hard_validate(
    original: str,
    proposal: str,
    decision: ParagraphJudgmentDecision,
    sources: list[Source] | None,
    execution: _ExecutionEvidence,
) -> _ValidationResult:
    """One post-repair pass; it cannot route back into another repair."""

    if not proposal.strip():
        return _ValidationResult("EMPTY_REWRITE_CANDIDATE", "EMPTY_AFTER_REPAIR")
    duplicate = _duplicate_block_issue(original, proposal)
    if duplicate:
        return _ValidationResult("MALFORMED_STRUCTURE", duplicate)
    structure = _markdown_structure_issue(_apply_exact_actions(original, decision).text, proposal)
    if structure:
        return _ValidationResult("MALFORMED_STRUCTURE", structure)
    if (
        _numeric_tokens(original) != _numeric_tokens(proposal)
        and not _internal_conflict_numeric_authorized(original, proposal, decision)
        and not _evidence_numeric_authorized(original, proposal, decision)
    ):
        return _ValidationResult("PROTECTED_VALUE_CHANGED", "FACTUAL_NUMERIC_ATOM_CHANGED")
    if _weakens_normative_strength(original, proposal):
        return _ValidationResult("NORMATIVE_STRENGTH_CHANGED", "NORMATIVE_SEMANTIC_STRENGTH_CHANGED")
    original_attributes = {
        token for token in _COURSE_ATTRIBUTE_TOKENS if token.casefold() in original.casefold()
    }
    proposal_attributes = {
        token for token in _COURSE_ATTRIBUTE_TOKENS if token.casefold() in proposal.casefold()
    }
    if original_attributes != proposal_attributes:
        return _ValidationResult("PROTECTED_COURSE_ATTRIBUTE_CHANGED", "COURSE_ATTRIBUTE_CHANGED")
    if _form_field_changed(original, proposal):
        return _ValidationResult("PROTECTED_FORM_FIELD_FILLED", "FORM_FIELD_CHANGED")
    if (
        _RAW_SOURCE_RESIDUE_RE.search(proposal)
        or _SEARCH_PROCESS_LANGUAGE_RE.search(proposal)
    ) and not (
        _RAW_SOURCE_RESIDUE_RE.search(original)
        or _SEARCH_PROCESS_LANGUAGE_RE.search(original)
    ):
        return _ValidationResult("UNSUPPORTED_EXTERNAL_FACT", "RAW_SOURCE_OR_SEARCH_RESIDUE")
    evidence_text = _evidence_text(decision, list(sources or []))
    unsupported, lexical = _scoped_addition_analysis(original, proposal, evidence_text)
    if unsupported:
        return _ValidationResult(
            "UNSUPPORTED_EXTERNAL_FACT",
            "UNAUTHORIZED_FACTUAL_ATOM",
            added_scoped_atoms=tuple(sorted(unsupported)),
            lexical_only_atoms_ignored=tuple(sorted(lexical)),
        )
    action_issue = _action_completion_issue(original, proposal, decision, execution)
    if action_issue:
        return _ValidationResult("ACTION_INCOMPLETE", action_issue)
    if not _is_substantive(original, proposal, decision.rewrite_type):
        return _ValidationResult("INSUBSTANTIVE_OR_NO_OP", "INSUBSTANTIVE_AFTER_REPAIR")
    return _ValidationResult()


def _repair_request(
    paragraph: ParagraphRecord,
    decision: ParagraphJudgmentDecision,
    plan: ParagraphRewritePlan,
    previous_candidate: str,
    route: ValidationRouterResult,
) -> RewriteRepairRequest:
    claims_by_id = {claim.claim_id: claim for claim in decision.evidence_claims}
    return RewriteRepairRequest(
        original_paragraph=paragraph.original_content,
        action_plan=[unit.model_dump(mode="json") for unit in plan.action_units],
        previous_candidate=previous_candidate,
        validation_reason_codes=route.reason_codes,
        failed_action_ids=route.failed_action_ids,
        affected_spans=route.affected_spans,
        protected_items_to_restore=route.protected_items_to_restore,
        locked_structure=list(plan.structure_locks),
        authorized_claims=[
            {
                "claim_id": claim_id,
                "source_id": claims_by_id[claim_id].source_id,
                "claim": claims_by_id[claim_id].claim_text,
            }
            for unit in plan.action_units
            for claim_id in unit.selected_claim_ids
            if claim_id in claims_by_id
            and claims_by_id[claim_id].admission is EvidenceClaimAdmission.WRITABLE
        ],
        repair_instruction=route.repair_instruction,
    )


def _external_tasks_for_decision(
    decision: ParagraphJudgmentDecision,
    external_search_tasks: dict[str, list[Hypothesis]] | None,
) -> list[Hypothesis]:
    """Resolve the original typed tasks; task identity is never inferred from prose."""

    wanted = set(decision.external_task_ids)
    by_id = {
        task.hypothesis_id: task
        for tasks in (external_search_tasks or {}).values()
        for task in tasks
        if task.hypothesis_id in wanted
    }
    return [by_id[task_id] for task_id in decision.external_task_ids if task_id in by_id]


def _reuse_existing_evidence(
    decision: ParagraphJudgmentDecision,
    paragraph: ParagraphRecord,
    external_tasks: list[Hypothesis],
) -> ParagraphJudgmentDecision | None:
    if not decision.evidence_claims:
        return None
    return _apply_recovered_claims(
        decision,
        list(decision.evidence_claims),
        [],
        paragraph=paragraph,
        external_tasks=external_tasks,
    )


def _claims_from_recovery(
    recovery: object,
    decision: ParagraphJudgmentDecision,
    paragraph: ParagraphRecord,
    session_context: SessionContext,
) -> tuple[list[EvidenceClaim], list[Source]]:
    citations = dict(getattr(recovery, "citations", {}) or {})
    task_sources = [
        (task_id, source)
        for task_id in decision.external_task_ids
        for source in citations.get(task_id, [])
        if isinstance(source, Source)
    ]
    claims = _claims_from_task_sources(
        task_sources, decision, paragraph, session_context
    )
    unique_sources: dict[str, Source] = {}
    for _task_id, source in task_sources:
        unique_sources.setdefault(source.source_id, source)
    return claims, list(unique_sources.values())


def _claims_from_task_sources(
    task_sources: list[tuple[str, Source]],
    decision: ParagraphJudgmentDecision,
    paragraph: ParagraphRecord,
    session_context: SessionContext,
) -> list[EvidenceClaim]:
    claims: list[EvidenceClaim] = []
    from agents.judgment.paragraph import _atomic_claim_fields

    target = " ".join(action.target_text for action in decision.actions if action.target_text)
    target_tokens = _semantic_unit_tokens(target)
    target_subject = (
        session_context.program_context.major_name or ""
        if session_context.program_context is not None
        else ""
    )
    for index, (task_id, source) in enumerate(task_sources):
        admission, authority, reason = source_claim_admission(
            source, claim_type=ClaimType.EXTERNAL_COMPLIANCE
        )
        applicability = source_applicability_reason(
            source, paragraph=paragraph, session_context=session_context
        )
        claim_text = re.split(r"[。！？；\n]+", source.snippet or "")[0].strip()
        overlap = len(target_tokens & _semantic_unit_tokens(claim_text))
        if applicability or overlap < 2:
            admission = EvidenceClaimAdmission.REJECTED
            reason = applicability or "TASK_TARGET_MISMATCH"
        if not claim_text:
            continue
        atomic = _atomic_claim_fields(claim_text, subject=target_subject)
        claims.append(
            EvidenceClaim(
                claim_id=f"repair-{task_id or decision.paragraph_id}-{source.source_id}-{index}",
                origin_task_id=task_id,
                source_id=source.source_id,
                claim_text=claim_text,
                atomic_claim_text=str(atomic["atomic_claim_text"]),
                subject=target_subject,
                relation=str(atomic["relation"]),
                object=str(atomic["object"]),
                value=str(atomic["value"]),
                unit=str(atomic["unit"]),
                authority_type=authority,
                admission=admission,
                claim_class=admission,
                allowed_operations=(
                    [RewriteActionType.FACT_CORRECTION]
                    if admission is EvidenceClaimAdmission.WRITABLE
                    else []
                ),
                citation_required=admission
                in {
                    EvidenceClaimAdmission.WRITABLE,
                    EvidenceClaimAdmission.SUPPORT_ONLY,
                },
                target_subject=target_subject,
                rejection_reason=reason,
            )
        )
    return claims


def _claims_from_existing_sources(
    decision: ParagraphJudgmentDecision,
    paragraph: ParagraphRecord,
    bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
) -> tuple[list[EvidenceClaim], list[Source]]:
    wanted = set(decision.source_ids)
    task_sources: list[tuple[str, Source]] = []
    seen: set[tuple[str, str]] = set()
    for bundle in bundles.values():
        if bundle.paragraph_id != paragraph.paragraph_id:
            continue
        task_id = bundle.task_id or bundle.item_id
        if decision.external_task_ids and task_id not in set(decision.external_task_ids):
            continue
        for row in bundle.sources:
            if wanted and row.source_id not in wanted:
                continue
            content = row.summary or row.snippet or bundle.answer or ""
            key = (task_id, row.source_id)
            if not content.strip() or key in seen:
                continue
            seen.add(key)
            task_sources.append(
                (
                    task_id,
                    Source(
                        source_id=row.source_id,
                        kind=RetrievalKind.NETWORK,
                        origin="bocha_ai_search",
                        title=row.title or None,
                        snippet=content,
                        locator=row.url,
                        admission_status="ACCEPTED",
                    ),
                )
            )
    return (
        _claims_from_task_sources(
            task_sources, decision, paragraph, session_context
        ),
        [source for _task_id, source in task_sources],
    )


def _apply_recovered_claims(
    decision: ParagraphJudgmentDecision,
    claims: list[EvidenceClaim],
    sources: list[Source],
    *,
    paragraph: ParagraphRecord | None = None,
    external_tasks: list[Hypothesis] | None = None,
) -> ParagraphJudgmentDecision | None:
    """Re-run the canonical task decision instead of equating a source with support.

    Evidence Repair may change a task to any EvidenceOutcome, including a
    preservation-only result.  Its Action and contract must therefore be rebuilt
    by the same deterministic compiler used at the Judgment boundary.
    """

    tasks = list(external_tasks or [])
    if paragraph is None or not tasks:
        return None
    expected_ids = set(decision.external_task_ids)
    if {task.hypothesis_id for task in tasks} != expected_ids:
        return None

    combined_by_id = {claim.claim_id: claim for claim in decision.evidence_claims}
    combined_by_id.update({claim.claim_id: claim for claim in claims})
    combined_claims = list(combined_by_id.values())
    claims_by_task = {
        task.hypothesis_id: [
            claim
            for claim in combined_claims
            if claim.origin_task_id == task.hypothesis_id
        ]
        for task in tasks
    }
    # Lazy import avoids a module cycle while guaranteeing one semantic policy.
    from agents.judgment.paragraph import _judgment_actions, _task_evidence_outcome

    outcomes = {
        task.hypothesis_id: _task_evidence_outcome(
            paragraph,
            task,
            claims_by_task[task.hypothesis_id],
        )
        for task in tasks
    }
    rebuilt_external_actions = [
        action
        for action in _judgment_actions(
            paragraph,
            [],
            tasks,
            claims_by_task,
            outcomes,
        )
        if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
    ]
    preserved_actions = [
        action
        for action in decision.actions
        if action.origin_type is not RewriteActionOrigin.EXTERNAL_SEARCH
    ]
    actions = [*preserved_actions, *rebuilt_external_actions]
    mutating_actions = [action for action in actions if action.document_patch_required]
    external_mutating = [
        action
        for action in mutating_actions
        if action.origin_type is RewriteActionOrigin.EXTERNAL_SEARCH
    ]
    if any(
        action.action_type is RewriteActionType.FACT_CORRECTION
        for action in external_mutating
    ):
        rewrite_type = ParagraphJudgmentRewriteType.FACT_CORRECTION
    elif external_mutating:
        rewrite_type = ParagraphJudgmentRewriteType.EVIDENCE_ENHANCEMENT
    elif mutating_actions:
        rewrite_type = ParagraphJudgmentRewriteType.EDITORIAL_REWRITE
    else:
        rewrite_type = None

    scope_contract = dict(decision.metadata.get("evidence_scope_contract") or {})
    admitted_claims = [
        *(
            {
                "claim_id": claim.claim_id,
                "source_id": claim.source_id,
                "claim": claim.claim_text,
                "writable": claim.admission is EvidenceClaimAdmission.WRITABLE,
                "origin_task_id": claim.origin_task_id,
            }
            for claim in combined_claims
            if claim.admission
            in {EvidenceClaimAdmission.WRITABLE, EvidenceClaimAdmission.SUPPORT_ONLY}
        ),
    ]
    allowed_claims = [
        claim.claim_text
        for claim in combined_claims
        if claim.admission is EvidenceClaimAdmission.WRITABLE
    ]
    metadata = {
        **decision.metadata,
        "external_task_outcomes": {
            task_id: outcome.value for task_id, outcome in outcomes.items()
        },
        "external_task_outcome_count": len(outcomes),
        "external_task_action_count": len(rebuilt_external_actions),
        "external_task_applied_or_planned_count": len(
            {action.origin_task_id for action in rebuilt_external_actions}
        ),
        "external_task_drop_count": len(
            expected_ids
            - {action.origin_task_id for action in rebuilt_external_actions}
        ),
        "evidence_scope_contract": {
            **scope_contract,
            "admitted_claims": admitted_claims,
            "allowed_evidence_claims": list(dict.fromkeys(allowed_claims)),
            "has_safe_allowed_claim": bool(allowed_claims),
        },
    }
    source_ids = list(
        dict.fromkeys(
            [
                *decision.source_ids,
                *(
                    claim.source_id
                    for claim in combined_claims
                    if claim.admission is EvidenceClaimAdmission.WRITABLE
                    and claim.source_id
                ),
                *(row.source_id for row in sources),
            ]
        )
    )
    return decision.model_copy(
        update={
            "actions": actions,
            "evidence_claims": combined_claims,
            "source_ids": source_ids,
            "source_urls": list(
                dict.fromkeys([*decision.source_urls, *[row.locator or "" for row in sources if row.locator]])
            ),
            "rewrite_required": bool(mutating_actions),
            "rewrite_type": rewrite_type,
            "evidence_outcome": outcomes[tasks[0].hypothesis_id],
            "external_task_outcomes": outcomes,
            "semantic_contract": None,
            "metadata": metadata,
        }
    )


def ensure_zero_drop_rewrites(
    outcome: ParagraphRewriteOutcome,
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
) -> ParagraphRewriteOutcome:
    """Every initial REWRITE resolves to Revision, verified preservation, or failure."""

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
        and paragraph_id not in outcome.rewrite_metadata
    ]
    for paragraph_id in missing:
        decision = required[paragraph_id]
        outcome.rewrite_metadata[paragraph_id] = _failed_rewrite_metadata(
            decision, failure_reason="ASSEMBLY_MISSING_REWRITE_RESULT"
        )
        outcome.errors.append(
            f"[rewrite] {paragraph_id}: ASSEMBLY_MISSING_REWRITE_RESULT"
        )
        outcome.rewrite_route[paragraph_id] = ValidationRoute.HARD_ERROR.value
        outcome.validation_route[paragraph_id] = ValidationRoute.HARD_ERROR.value
        outcome.repair_reason_codes[paragraph_id] = [
            "ASSEMBLY_MISSING_REWRITE_RESULT"
        ]
        outcome.repair_action_ids[paragraph_id] = []
        outcome.repair_origin_task_ids[paragraph_id] = list(
            decision.external_task_ids
        )
    diagnostics = outcome.diagnostics
    verified_preservations = {
        paragraph_id
        for paragraph_id in required
        if paragraph_id in outcome.rewrite_metadata
        and outcome.rewrite_metadata[paragraph_id].quality_status
        == "PASSED_PRESERVATION"
    }
    diagnostics["rewrite_call_count"] = len(required) - len(verified_preservations)
    diagnostics["rewrite_success_count"] = sum(
        bool(str(outcome.proposed_rewrites.get(paragraph_id) or "").strip())
        for paragraph_id in required
    )
    diagnostics["generated_rewrite_count"] = diagnostics["rewrite_success_count"]
    diagnostics["rewrite_failed_count"] = sum(
        paragraph_id in outcome.rewrite_metadata
        and outcome.rewrite_metadata[paragraph_id].quality_status == "FAILED"
        for paragraph_id in required
    )
    failed_ids = {
        paragraph_id
        for paragraph_id in required
        if paragraph_id in outcome.rewrite_metadata
        and outcome.rewrite_metadata[paragraph_id].quality_status == "FAILED"
    }
    unresolved_ids = set(missing) | failed_ids
    diagnostics["rewrite_zero_drop_invariant_violation_count"] = len(unresolved_ids)
    diagnostics["rewrite_result_drop_count"] = len(unresolved_ids)
    diagnostics["rewrite_result_dropped_ids"] = sorted(unresolved_ids)
    return outcome


def _rewrite_paragraphs_reject_drop_legacy(
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
    argument_tree: list[Argument],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient | None,
) -> ParagraphRewriteOutcome:
    """Pre-Step-2.3 implementation retained only for checkpoint compatibility."""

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
            "protected_course_attribute_rejection_count": 0,
            "protected_form_field_rejection_count": 0,
            "action_incomplete_rejection_count": 0,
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
            "rewrite_failed_count": 0,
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
        exact_execution = _apply_exact_actions(paragraph.original_content, decision)
        rewrite_input_paragraph = paragraph.model_copy(
            update={"original_content": exact_execution.text}
        )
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
        action_units = [
            RewriteActionUnit(
                item_id=contract.action_id,
                hypothesis_id=contract.action_id,
                target_text=contract.target_text,
                effective_verdict=(
                    "supported"
                    if contract.evidence_outcome
                    in {
                        EvidenceOutcome.SUPPORTS_HYPOTHESIS,
                        EvidenceOutcome.SUPPORTS_ORIGINAL,
                        EvidenceOutcome.ORIGINAL_ALREADY_STRICTER,
                    }
                    or contract.action_type
                    in {
                        RewriteActionType.FACT_CORRECTION,
                        RewriteActionType.INSERT_EVIDENCE,
                        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
                    }
                    else "refuted"
                    if contract.evidence_outcome is EvidenceOutcome.REFUTES_HYPOTHESIS
                    else "conflict"
                    if contract.evidence_outcome is EvidenceOutcome.PARTIALLY_SUPPORTS
                    else "inconclusive"
                ),
                rewrite_mode=mode,
                selected_action=contract.action_type.value,
                action_type=contract.action_type,
                origin_task_id=contract.origin_task_id,
                origin_type=contract.origin_type,
                evidence_outcome=contract.evidence_outcome,
                priority=contract.priority,
                rewrite_instruction=decision.rewrite_instruction,
                expected_change=contract.expected_change,
                expected_text=_expected_literal(
                    contract.action_type, contract.expected_change
                ),
                completion_test="",
                must_preserve=list(contract.must_preserve),
                selected_claim_ids=list(contract.selected_claim_ids),
                supporting_citation_ids=(
                    list(decision.source_ids) if contract.selected_claim_ids else []
                ),
                allowed_assertions=allowed_assertions,
                forbidden_assertions=list(
                    dict.fromkeys([*forbidden_assertions, *contract.forbidden_changes])
                ),
                claim_type=ClaimType.DESCRIPTIVE_CONTENT,
                rewrite_policy=policy,
                rewrite_execution_kind=(
                    RewriteExecutionKind.EVIDENCE_REWRITE
                    if contract.selected_claim_ids
                    else RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
                ),
            )
            for contract in decision.actions
            if contract.action_type
            not in {
                RewriteActionType.PRESERVE_VALUE,
                RewriteActionType.PRESERVE_COURSE_ATTRIBUTE,
                RewriteActionType.PROTECT_FIELD,
            }
        ]
        action_units.sort(key=_action_order_key)
        duplicate_action_ids = [
            action.item_id
            for action in action_units
            if action.action_type is RewriteActionType.REMOVE_DUPLICATION
        ]
        action_units = [
            action.model_copy(
                update={
                    "completion_test": _completion_test(action),
                    "depends_on_action_ids": (
                        duplicate_action_ids
                        if action.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT
                        else []
                    ),
                    "deterministically_applied": (
                        action.item_id in set(exact_execution.applied_action_ids)
                    ),
                }
            )
            for action in action_units
        ]
        if not action_units:
            return (
                paragraph.paragraph_id,
                None,
                _failed_rewrite_metadata(
                    decision, failure_reason="NO_EXECUTABLE_REWRITE_ACTION"
                ),
                "NO_EXECUTABLE_REWRITE_ACTION",
                False,
                {"validation_reason": "NO_EXECUTABLE_REWRITE_ACTION"},
            )
        plan = ParagraphRewritePlan(
            paragraph_id=paragraph.paragraph_id,
            primary_mode=mode,
            rewrite_modes=[mode],
            claim_directions=[ClaimDirection.REVERSE_REVISION_HYPOTHESIS],
            reverse_hypothesis_ids=[*decision.internal_claim_ids, *decision.external_task_ids],
            positive_citation_ids=list(decision.source_ids),
            action_units=action_units,
            action_order=[action.item_id for action in action_units],
            preapplied_action_ids=list(exact_execution.applied_action_ids),
            preapplied_materializations=[
                dict(row) for row in exact_execution.materializations
            ],
            protected_content=list(
                dict.fromkeys(
                    [
                        *decision.protected_constraints,
                        *(
                            value
                            for action in decision.actions
                            for value in action.must_preserve
                            if value
                        ),
                    ]
                )
            ),
            structure_locks=_structure_locks(exact_execution.text),
            allowed_assertions=allowed_assertions,
            forbidden_assertions=forbidden_assertions,
            trigger_reasons=[decision.reason],
            certainty_level=RewriteCertainty.MEDIUM,
            diagnosis=[decision.reason],
            selected_actions={
                action.item_id: action.selected_action for action in action_units
            },
            primary_policy=policy,
            primary_execution_kind=action_units[0].rewrite_execution_kind,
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
                    paragraph=rewrite_input_paragraph,
                    decision=decision,
                    rewrite_plan=plan,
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
                    exact_execution.text,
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
        raw_action_materializations = [
            dict(row)
            for row in getattr(proposal, "action_materializations", []) or []
            if isinstance(row, dict)
        ]
        raw_claim_materializations = [
            dict(row)
            for row in getattr(proposal, "claim_materializations", []) or []
            if isinstance(row, dict)
        ]
        raw_applied_action_ids = [
            str(value)
            for value in getattr(proposal, "applied_action_ids", []) or []
            if value
        ]
        raw_uncompleted_action_ids = [
            str(value)
            for value in getattr(proposal, "uncompleted_action_ids", []) or []
            if value
        ]
        raw_self_check = dict(getattr(proposal, "self_check", {}) or {})
        execution_declared = bool(
            raw_applied_action_ids
            or raw_uncompleted_action_ids
            or raw_action_materializations
            or raw_claim_materializations
            or raw_self_check
        )
        proposal_text = _strip_raw_citation_markers(str(proposal or ""))
        if proposal_text and raw_action_materializations:
            proposal_text = _localized_reconstruct(
                exact_execution.text,
                proposal_text,
                raw_action_materializations,
                preapplied_action_ids=set(exact_execution.applied_action_ids),
            )
        if proposal_text:
            enforced_exact = _apply_exact_actions(proposal_text, decision)
            proposal_text = enforced_exact.text
            prepared_text = _restore_leading_heading_block(
                exact_execution.text, proposal_text
            )
            prevalidation_corrected = prepared_text != proposal_text
            proposal_text = prepared_text
        else:
            enforced_exact = _ExactExecution(text="")
            prevalidation_corrected = False
        execution = _ExecutionEvidence(
            declared=execution_declared,
            applied_action_ids=tuple(
                dict.fromkeys(
                    [
                        *raw_applied_action_ids,
                        *exact_execution.applied_action_ids,
                        *enforced_exact.applied_action_ids,
                    ]
                )
            ),
            uncompleted_action_ids=tuple(raw_uncompleted_action_ids),
            action_materializations=tuple(
                [
                    *raw_action_materializations,
                    *[dict(row) for row in exact_execution.materializations],
                    *[dict(row) for row in enforced_exact.materializations],
                ]
            ),
            claim_materializations=tuple(raw_claim_materializations),
            self_check={str(key): bool(value) for key, value in raw_self_check.items()},
        )
        validation = (
            _deterministic_quality_result(
                paragraph.original_content,
                proposal_text,
                decision,
                sources,
                execution,
            )
            if proposal_text
            else _ValidationResult(
                "EMPTY_REWRITE_CANDIDATE", "EMPTY_REWRITE_CANDIDATE"
            )
        )
        warning = provider_error or str(validation.reason or "")
        corrected = prevalidation_corrected
        final_text: str | None = proposal_text
        if warning:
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
                final_text = corrected_text
                corrected = True
            else:
                final_text = None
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
            "fallback_applied": False,
            "candidate_corrected": corrected,
            "candidate_preserved_after_warning": False,
        }
        if warning:
            if corrected and final_text is not None:
                metadata = _fallback_rewrite_metadata(
                    decision,
                    original_text=paragraph.original_content,
                    final_text=final_text,
                    warning=warning,
                    corrected=True,
                )
            else:
                metadata = _failed_rewrite_metadata(
                    decision,
                    failure_reason=warning,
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
                applied_action_ids=list(execution.applied_action_ids),
                uncompleted_action_ids=list(execution.uncompleted_action_ids),
                action_materializations=[
                    dict(row) for row in execution.action_materializations
                ],
                claim_materializations=[
                    dict(row) for row in execution.claim_materializations
                ],
                rewrite_self_check=dict(execution.self_check),
                hypothesis_ids=list(dict.fromkeys([*decision.internal_claim_ids, *decision.external_task_ids])),
                source_ids=list(decision.source_ids),
                structured_result_ids=list(decision.structured_result_ids),
                decision_reason=decision.reason,
                rewrite_mode=mode,
                quality_status="PASSED",
                quality_grade="SUBSTANTIVE",
                claim_type=ClaimType.DESCRIPTIVE_CONTENT,
                rewrite_policy=policy,
                rewrite_execution_kind=action_units[0].rewrite_execution_kind,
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
        assert metadata is not None
        if proposal is not None and str(proposal).strip():
            outcome.proposed_rewrites[paragraph_id] = proposal
        else:
            outcome.errors.append(f"[rewrite] {paragraph_id}: {error or 'REWRITE_FAILED'}")
        outcome.rewrite_metadata[paragraph_id] = metadata
        if metadata.applied_change_summary_fallback:
            outcome.diagnostics["generic_revision_reason_fallback_count"] = (
                int(outcome.diagnostics["generic_revision_reason_fallback_count"])
                + 1
            )
        if proposal is not None and str(proposal).strip():
            outcome.diagnostics["generated_rewrite_count"] = (
                int(outcome.diagnostics["generated_rewrite_count"]) + 1
            )
            outcome.diagnostics["substantive_rewrite_count"] = (
                int(outcome.diagnostics["substantive_rewrite_count"]) + 1
            )
            outcome.diagnostics["rewrite_success_count"] = (
                int(outcome.diagnostics["rewrite_success_count"]) + 1
            )
        else:
            outcome.diagnostics["rewrite_failed_count"] = (
                int(outcome.diagnostics["rewrite_failed_count"]) + 1
            )
    return ensure_zero_drop_rewrites(
        outcome,
        decisions=decisions,
        paragraph_list=paragraph_list,
    )


def _rewrite_paragraphs_router_legacy_disabled(
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
    argument_tree: list[Argument],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient | None,
    external_search_tasks: dict[str, list[Hypothesis]] | None = None,
    evidence_repair: object | None = None,
    settings: RewriteRepairSettings | None = None,
) -> ParagraphRewriteOutcome:
    """Rewrite V1 followed by one typed route and at most one targeted repair."""

    diagnostics: dict[str, object] = {
        "rewrite_llm_call_count": 0,
        "rewrite_call_count": 0,
        "rewrite_v1_call_count": 0,
        "rewrite_v1_accept_count": 0,
        "rewrite_v1_accept_rate": 0.0,
        "generated_rewrite_count": 0,
        "substantive_rewrite_count": 0,
        "required_effect_missing_after_final": 0,
        "hard_protected_fact_violation_after_final": 0,
        "hard_unplanned_fact_diff_after_final": 0,
        "external_claim_required_but_not_materialized_after_final": 0,
        "reason_final_diff_mismatch_count": 0,
        "basis_unused_source_count": 0,
        "rewrite_success_count": 0,
        "rewrite_failed_count": 0,
        "rewrite_validation_rejection_count": 0,
        "validator_accept_route_count": 0,
        "validator_repair_rewrite_route_count": 0,
        "validator_repair_evidence_route_count": 0,
        "validator_hard_error_route_count": 0,
        "rewrite_repair_call_count": 0,
        "rewrite_repair_success_count": 0,
        "rewrite_repair_failure_count": 0,
        "evidence_repair_reuse_count": 0,
        "evidence_repair_search_call_count": 0,
        "evidence_repair_success_count": 0,
        "repair_limit_reached_count": 0,
        "final_revision_success_count": 0,
        "final_hard_error_count": 0,
        "action_executor_call_count": 0,
        "action_executor_success_count": 0,
        "rewrite_fallback_count": 0,
        "generic_revision_reason_fallback_count": 0,
        "rewrite_result_drop_count": 0,
        "rewrite_zero_drop_invariant_violation_count": 0,
        "validation_route_samples": [],
        "validation_rejection_samples": [],
        "rewrite_max_concurrency": _max_workers(),
    }
    outcome = ParagraphRewriteOutcome(diagnostics=diagnostics)
    work = [
        paragraph
        for paragraph in paragraph_list
        if (
            (decision := decisions.get(paragraph.paragraph_id)) is not None
            and decision.rewrite_required
            and decision.rewrite_type is not None
        )
    ]
    try:
        repair_settings = settings or RewriteRepairSettings.from_env()
    except Exception as exc:  # noqa: BLE001 - invalid bounded config is a hard state
        reason = f"CONFIGURATION_CORRUPTION:{type(exc).__name__}:{exc}"
        for paragraph in work:
            decision = decisions[paragraph.paragraph_id]
            outcome.rewrite_metadata[paragraph.paragraph_id] = _failed_rewrite_metadata(
                decision,
                failure_reason=reason,
                validation_route=ValidationRoute.HARD_ERROR,
                repair_reason_codes=["CONFIGURATION_CORRUPTION"],
            )
            outcome.validation_route[paragraph.paragraph_id] = ValidationRoute.HARD_ERROR.value
            outcome.rewrite_route[paragraph.paragraph_id] = ValidationRoute.HARD_ERROR.value
            outcome.repair_reason_codes[paragraph.paragraph_id] = [
                "CONFIGURATION_CORRUPTION"
            ]
            outcome.repair_action_ids[paragraph.paragraph_id] = []
            outcome.repair_origin_task_ids[paragraph.paragraph_id] = list(
                decision.external_task_ids
            )
            outcome.errors.append(f"[rewrite] {paragraph.paragraph_id}: {reason}")
        diagnostics["validator_hard_error_route_count"] = len(work)
        diagnostics["final_hard_error_count"] = len(work)
        return ensure_zero_drop_rewrites(
            outcome, decisions=decisions, paragraph_list=paragraph_list
        )

    arguments_by_paragraph: dict[str, list[Argument]] = {}
    for argument in argument_tree:
        arguments_by_paragraph.setdefault(argument.paragraph_id, []).append(argument)

    def build_plan(
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        exact: _ExactExecution,
    ) -> ParagraphRewritePlan | None:
        scope = _scope_contract(decision)
        allowed = [
            str(value) for value in scope.get("allowed_evidence_claims", []) if value
        ]
        forbidden = list(
            dict.fromkeys(
                [
                    *decision.protected_constraints,
                    *(
                        str(value)
                        for value in scope.get("forbidden_transfers", [])
                        if value
                    ),
                ]
            )
        )
        units = [
            RewriteActionUnit(
                item_id=contract.action_id,
                hypothesis_id=contract.action_id,
                target_text=contract.target_text,
                effective_verdict=(
                    "supported"
                    if contract.evidence_outcome
                    in {
                        EvidenceOutcome.SUPPORTS_HYPOTHESIS,
                        EvidenceOutcome.SUPPORTS_ORIGINAL,
                        EvidenceOutcome.ORIGINAL_ALREADY_STRICTER,
                    }
                    or contract.action_type
                    in {
                        RewriteActionType.FACT_CORRECTION,
                        RewriteActionType.INSERT_EVIDENCE,
                        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
                    }
                    else "refuted"
                    if contract.evidence_outcome is EvidenceOutcome.REFUTES_HYPOTHESIS
                    else "conflict"
                    if contract.evidence_outcome is EvidenceOutcome.PARTIALLY_SUPPORTS
                    else "inconclusive"
                ),
                rewrite_mode=_mode(decision.rewrite_type),
                selected_action=contract.action_type.value,
                action_type=contract.action_type,
                origin_task_id=contract.origin_task_id,
                origin_type=contract.origin_type,
                evidence_outcome=contract.evidence_outcome,
                priority=contract.priority,
                rewrite_instruction=decision.rewrite_instruction,
                expected_change=_resolved_expected_change(
                    contract.action_type, contract.expected_change
                ),
                expected_text=_expected_literal(
                    contract.action_type, contract.expected_change
                ),
                must_preserve=list(contract.must_preserve),
                selected_claim_ids=list(contract.selected_claim_ids),
                supporting_citation_ids=(
                    list(decision.source_ids) if contract.selected_claim_ids else []
                ),
                allowed_assertions=allowed,
                forbidden_assertions=list(
                    dict.fromkeys([*forbidden, *contract.forbidden_changes])
                ),
                claim_type=ClaimType.DESCRIPTIVE_CONTENT,
                rewrite_policy=_policy(decision.rewrite_type),
                rewrite_execution_kind=(
                    RewriteExecutionKind.EVIDENCE_REWRITE
                    if contract.selected_claim_ids
                    else RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
                ),
            )
            for contract in decision.actions
            if contract.action_type not in _NON_EXECUTABLE_ACTION_TYPES
        ]
        units.sort(key=_action_order_key)
        duplicate_ids = [
            unit.item_id
            for unit in units
            if unit.action_type is RewriteActionType.REMOVE_DUPLICATION
        ]
        units = [
            unit.model_copy(
                update={
                    "completion_test": _completion_test(unit),
                    "depends_on_action_ids": (
                        duplicate_ids
                        if unit.action_type is RewriteActionType.RESOLVE_INTERNAL_CONFLICT
                        else []
                    ),
                    "deterministically_applied": unit.item_id
                    in set(exact.applied_action_ids),
                }
            )
            for unit in units
        ]
        if not units:
            return None
        return ParagraphRewritePlan(
            paragraph_id=paragraph.paragraph_id,
            primary_mode=_mode(decision.rewrite_type),
            rewrite_modes=[_mode(decision.rewrite_type)],
            claim_directions=[ClaimDirection.REVERSE_REVISION_HYPOTHESIS],
            reverse_hypothesis_ids=[
                *decision.internal_claim_ids,
                *decision.external_task_ids,
            ],
            positive_citation_ids=list(decision.source_ids),
            action_units=units,
            action_order=[unit.item_id for unit in units],
            preapplied_action_ids=list(exact.applied_action_ids),
            preapplied_materializations=[dict(row) for row in exact.materializations],
            protected_content=list(
                dict.fromkeys(
                    [
                        *decision.protected_constraints,
                        *(
                            value
                            for action in decision.actions
                            for value in action.must_preserve
                            if value
                        ),
                    ]
                )
            ),
            structure_locks=_structure_locks(exact.text),
            allowed_assertions=allowed,
            forbidden_assertions=forbidden,
            trigger_reasons=[decision.reason],
            certainty_level=RewriteCertainty.MEDIUM,
            diagnosis=[decision.reason],
            selected_actions={unit.item_id: unit.selected_action for unit in units},
            primary_policy=_policy(decision.rewrite_type),
            primary_execution_kind=units[0].rewrite_execution_kind,
        )

    def invoke_rewrite(
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        plan: ParagraphRewritePlan,
        sources: list[Source],
        repair_request: RewriteRepairRequest | None = None,
    ) -> tuple[object, str, bool]:
        if llm is None:
            return "", "Rewrite LLM is not configured", False
        try:
            if hasattr(llm, "rewrite_paragraph"):
                kwargs: dict[str, object] = {
                    "paragraph": paragraph,
                    "decision": decision,
                    "rewrite_plan": plan,
                    "sources": sources,
                    "session_context": session_context,
                    "query_time_range": query_time_range,
                }
                if repair_request is not None:
                    kwargs["repair_request"] = repair_request
                return llm.rewrite_paragraph(**kwargs), "", True
            if repair_request is not None:
                return "", "Rewrite client does not support targeted repair", False
            return (
                llm.propose_rewrite(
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
                ),
                "",
                True,
            )
        except Exception as exc:  # noqa: BLE001
            return "", f"{type(exc).__name__}: {exc}", True

    def rewrite_one(paragraph: ParagraphRecord) -> dict[str, object]:
        initial_decision = decisions[paragraph.paragraph_id]
        active_decision = initial_decision
        exact_action_ids = {
            action.action_id
            for action in initial_decision.actions
            if action.action_type
            in {
                RewriteActionType.FIX_TYPO,
                RewriteActionType.NORMALIZE_TERM,
                RewriteActionType.REMOVE_DUPLICATION,
                RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
            }
        }
        exact = _apply_exact_actions(paragraph.original_content, active_decision)
        exact_executor_called = bool(exact_action_ids)
        exact_executor_success = bool(
            exact_action_ids and exact_action_ids.issubset(set(exact.applied_action_ids))
        )
        plan = build_plan(paragraph, active_decision, exact)
        local: dict[str, int] = {
            "v1_call": 0,
            "repair_call": 0,
            "rewrite_repair_attempt": 0,
            "evidence_repair_attempt": 0,
            "evidence_reuse": 0,
            "evidence_search": 0,
            "evidence_success": 0,
            "repair_success": 0,
            "repair_failure": 0,
            "repair_limit": 0,
            "executor_call": int(exact_executor_called),
            "executor_success": int(exact_executor_success),
        }
        if plan is None:
            hard = ValidationRouterResult(
                route=ValidationRoute.HARD_ERROR,
                reason_codes=["NO_EXECUTABLE_REWRITE_ACTION"],
                repair_instruction="Judgment 未提供可执行动作",
            )
            metadata = _failed_rewrite_metadata(
                active_decision,
                failure_reason="NO_EXECUTABLE_REWRITE_ACTION",
                validation_route=ValidationRoute.HARD_ERROR,
                initial_validation_route=ValidationRoute.HARD_ERROR,
                repair_reason_codes=hard.reason_codes,
            )
            return {
                "paragraph_id": paragraph.paragraph_id,
                "text": None,
                "metadata": metadata,
                "initial_route": hard,
                "final_route": ValidationRoute.HARD_ERROR,
                "initial_validation": _ValidationResult(
                    "NO_EXECUTABLE_REWRITE_ACTION", "NO_EXECUTABLE_REWRITE_ACTION"
                ),
                "final_validation": _ValidationResult(
                    "NO_EXECUTABLE_REWRITE_ACTION", "NO_EXECUTABLE_REWRITE_ACTION"
                ),
                "local": local,
            }
        sources = _sources(active_decision, ai_search_bundles)
        input_paragraph = paragraph.model_copy(update={"original_content": exact.text})
        proposal, provider_error, called = invoke_rewrite(
            input_paragraph, active_decision, plan, sources
        )
        local["v1_call"] = int(called)
        candidate, execution, summary, corrected = _proposal_candidate(
            proposal,
            paragraph=paragraph,
            decision=active_decision,
            exact_execution=exact,
        )
        initial_route, initial_validation = validate_and_route(
            paragraph.original_content,
            candidate,
            active_decision,
            sources,
            execution,
            provider_error=provider_error,
        )
        final_route = initial_route.route
        final_validation = initial_validation
        final_text: str | None = candidate if final_route is ValidationRoute.ACCEPT else None
        final_execution = execution
        final_summary = summary
        evidence_sources: list[Source] = []

        if final_route is ValidationRoute.REPAIR_EVIDENCE:
            repair_tasks = _external_tasks_for_decision(
                active_decision, external_search_tasks
            )
            repaired_decision = _reuse_existing_evidence(
                active_decision,
                paragraph,
                repair_tasks,
            )
            if repaired_decision is not None:
                local["evidence_reuse"] = 1
                local["evidence_success"] = 1
                active_decision = repaired_decision
            else:
                existing_claims, existing_sources = _claims_from_existing_sources(
                    active_decision,
                    paragraph,
                    ai_search_bundles,
                    session_context,
                )
                repaired_decision = _apply_recovered_claims(
                    active_decision,
                    existing_claims,
                    existing_sources,
                    paragraph=paragraph,
                    external_tasks=repair_tasks,
                )
                if repaired_decision is not None:
                    local["evidence_reuse"] = 1
                    local["evidence_success"] = 1
                    active_decision = repaired_decision
                    evidence_sources = existing_sources
            if repaired_decision is None and (
                repair_settings.evidence_repair_max_attempts > 0
                and evidence_repair is not None
                and callable(evidence_repair)
            ):
                local["evidence_repair_attempt"] = 1
                local["evidence_search"] = 1
                try:
                    recovery = evidence_repair(
                        argument_tree,
                        external_search_tasks or {},
                        query_time_range,
                        session_context,
                        paragraph_list,
                        list(
                            dict.fromkeys(
                                [
                                    *active_decision.external_task_ids,
                                    *(
                                        action.origin_task_id
                                        for action in active_decision.actions
                                        if action.origin_task_id
                                    ),
                                ]
                            )
                        ),
                    )
                    claims, evidence_sources = _claims_from_recovery(
                        recovery, active_decision, paragraph, session_context
                    )
                    repaired_decision = _apply_recovered_claims(
                        active_decision,
                        claims,
                        evidence_sources,
                        paragraph=paragraph,
                        external_tasks=repair_tasks,
                    )
                    if repaired_decision is not None:
                        active_decision = repaired_decision
                        local["evidence_success"] = 1
                except Exception:  # noqa: BLE001 - explicit hard route below
                    repaired_decision = None
            elif repaired_decision is None:
                local["repair_limit"] = 1
                repaired_decision = None
            if repaired_decision is not None:
                final_route = ValidationRoute.REPAIR_REWRITE
                exact = _apply_exact_actions(paragraph.original_content, active_decision)
                plan = build_plan(paragraph, active_decision, exact)
                sources = [*sources, *evidence_sources]
            else:
                final_route = ValidationRoute.HARD_ERROR
                final_validation = _ValidationResult(
                    "EVIDENCE_REPAIR_UNRESOLVED", "EVIDENCE_REPAIR_UNRESOLVED"
                )

        if final_route is ValidationRoute.REPAIR_REWRITE:
            if repair_settings.rewrite_repair_max_attempts <= 0 or plan is None:
                local["repair_limit"] = 1
                final_route = ValidationRoute.HARD_ERROR
                final_validation = _ValidationResult(
                    "REWRITE_REPAIR_LIMIT_REACHED", "REWRITE_REPAIR_LIMIT_REACHED"
                )
            else:
                local["rewrite_repair_attempt"] = 1
                local["repair_call"] = 1
                request = _repair_request(
                    paragraph, active_decision, plan, candidate, initial_route
                )
                repaired_proposal, repair_error, _repair_called = invoke_rewrite(
                    paragraph.model_copy(update={"original_content": exact.text}),
                    active_decision,
                    plan,
                    sources,
                    request,
                )
                repaired_text, repaired_execution, repaired_summary, repaired_corrected = (
                    _proposal_candidate(
                        repaired_proposal,
                        paragraph=paragraph,
                        decision=active_decision,
                        exact_execution=exact,
                    )
                )
                corrected = corrected or repaired_corrected
                final_validation = (
                    _ValidationResult("PROVIDER_ERROR", repair_error)
                    if repair_error
                    else minimal_hard_validate(
                        paragraph.original_content,
                        repaired_text,
                        active_decision,
                        sources,
                        repaired_execution,
                    )
                )
                if final_validation.reason is None:
                    final_route = ValidationRoute.ACCEPT
                    final_text = repaired_text
                    final_execution = repaired_execution
                    final_summary = repaired_summary
                    local["repair_success"] = 1
                else:
                    final_route = ValidationRoute.HARD_ERROR
                    final_text = None
                    local["repair_failure"] = 1

        if final_route is ValidationRoute.ACCEPT and final_text:
            summary_fallback = not bool(final_summary)
            if summary_fallback:
                final_summary = _fallback_applied_change_summary(
                    paragraph.original_content, final_text, active_decision
                )
            metadata = RewriteMetadata(
                paragraph_id=paragraph.paragraph_id,
                rewrite_type=_public_rewrite_type(active_decision),
                diagnosis_title=active_decision.diagnosis_title,
                diagnosis_content=active_decision.diagnosis_content,
                revision_reason_plan=active_decision.revision_reason_plan
                or active_decision.reason,
                revision_basis=active_decision.revision_basis or active_decision.basis,
                applied_change_summary=final_summary,
                applied_change_summary_fallback=summary_fallback,
                applied_action_ids=list(final_execution.applied_action_ids),
                uncompleted_action_ids=list(final_execution.uncompleted_action_ids),
                action_materializations=[
                    dict(row) for row in final_execution.action_materializations
                ],
                claim_materializations=[
                    dict(row) for row in final_execution.claim_materializations
                ],
                rewrite_self_check=dict(final_execution.self_check),
                validation_route=ValidationRoute.ACCEPT,
                initial_validation_route=initial_route.route,
                repair_reason_codes=initial_route.reason_codes,
                repair_action_ids=initial_route.failed_action_ids,
                repair_origin_task_ids=list(active_decision.external_task_ids),
                rewrite_repair_attempt_count=local["rewrite_repair_attempt"],
                evidence_repair_attempt_count=local["evidence_repair_attempt"],
                hypothesis_ids=list(
                    dict.fromkeys(
                        [
                            *active_decision.internal_claim_ids,
                            *active_decision.external_task_ids,
                        ]
                    )
                ),
                source_ids=list(active_decision.source_ids),
                structured_result_ids=list(active_decision.structured_result_ids),
                decision_reason=active_decision.reason,
                rewrite_mode=_mode(active_decision.rewrite_type),
                quality_status=(
                    "PASSED_REPAIRED"
                    if local["rewrite_repair_attempt"]
                    else "PASSED"
                ),
                quality_grade="SUBSTANTIVE",
                quality_violations=[],
                claim_type=ClaimType.DESCRIPTIVE_CONTENT,
                rewrite_policy=_policy(active_decision.rewrite_type),
                rewrite_execution_kind=plan.action_units[0].rewrite_execution_kind,
                search_rewrite_type=active_decision.rewrite_type.value,
                source_urls=list(active_decision.source_urls),
                evidence_type=(
                    active_decision.evidence_type.value
                    if active_decision.evidence_type
                    else ""
                ),
                source_confidence=active_decision.source_confidence.value,
                direct_decision_source="PARAGRAPH_JUDGMENT",
            )
        else:
            reason = final_validation.reason or "HARD_ERROR"
            metadata = _failed_rewrite_metadata(
                active_decision,
                failure_reason=reason,
                validation_route=ValidationRoute.HARD_ERROR,
                initial_validation_route=initial_route.route,
                repair_reason_codes=initial_route.reason_codes,
                repair_action_ids=initial_route.failed_action_ids,
                repair_origin_task_ids=list(active_decision.external_task_ids),
                rewrite_repair_attempt_count=local["rewrite_repair_attempt"],
                evidence_repair_attempt_count=local["evidence_repair_attempt"],
            )
        return {
            "paragraph_id": paragraph.paragraph_id,
            "text": final_text,
            "metadata": metadata,
            "initial_route": initial_route,
            "final_route": final_route,
            "initial_validation": initial_validation,
            "final_validation": final_validation,
            "local": local,
            "candidate_corrected": corrected,
        }

    if len(work) <= 1 or _max_workers() == 1:
        results = [rewrite_one(paragraph) for paragraph in work]
    else:
        workers = min(_max_workers(), len(work))
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="paragraph-rewrite-router"
        ) as executor:
            results = [
                future.result()
                for future in [
                    executor.submit(copy_context().run, rewrite_one, paragraph)
                    for paragraph in work
                ]
            ]

    for result in results:
        paragraph_id = str(result["paragraph_id"])
        text = result["text"]
        metadata = result["metadata"]
        initial_route = result["initial_route"]
        final_route = result["final_route"]
        initial_validation = result["initial_validation"]
        final_validation = result["final_validation"]
        local = result["local"]
        assert isinstance(metadata, RewriteMetadata)
        assert isinstance(initial_route, ValidationRouterResult)
        assert isinstance(final_route, ValidationRoute)
        assert isinstance(initial_validation, _ValidationResult)
        assert isinstance(final_validation, _ValidationResult)
        assert isinstance(local, dict)
        diagnostics["rewrite_v1_call_count"] = int(diagnostics["rewrite_v1_call_count"]) + int(local["v1_call"])
        diagnostics["rewrite_llm_call_count"] = int(diagnostics["rewrite_llm_call_count"]) + int(local["v1_call"]) + int(local["repair_call"])
        diagnostics["rewrite_repair_call_count"] = int(diagnostics["rewrite_repair_call_count"]) + int(local["repair_call"])
        diagnostics["rewrite_repair_success_count"] = int(diagnostics["rewrite_repair_success_count"]) + int(local["repair_success"])
        diagnostics["rewrite_repair_failure_count"] = int(diagnostics["rewrite_repair_failure_count"]) + int(local["repair_failure"])
        diagnostics["evidence_repair_reuse_count"] = int(diagnostics["evidence_repair_reuse_count"]) + int(local["evidence_reuse"])
        diagnostics["evidence_repair_search_call_count"] = int(diagnostics["evidence_repair_search_call_count"]) + int(local["evidence_search"])
        diagnostics["evidence_repair_success_count"] = int(diagnostics["evidence_repair_success_count"]) + int(local["evidence_success"])
        diagnostics["repair_limit_reached_count"] = int(diagnostics["repair_limit_reached_count"]) + int(local["repair_limit"])
        diagnostics["action_executor_call_count"] = int(diagnostics["action_executor_call_count"]) + int(local["executor_call"])
        diagnostics["action_executor_success_count"] = int(diagnostics["action_executor_success_count"]) + int(local["executor_success"])
        outcome.rewrite_repair_attempt_count += int(local["rewrite_repair_attempt"])
        outcome.evidence_repair_attempt_count += int(local["evidence_repair_attempt"])
        if initial_route.route is ValidationRoute.ACCEPT:
            diagnostics["validator_accept_route_count"] = int(diagnostics["validator_accept_route_count"]) + 1
            diagnostics["rewrite_v1_accept_count"] = int(diagnostics["rewrite_v1_accept_count"]) + 1
        elif initial_route.route is ValidationRoute.REPAIR_REWRITE:
            diagnostics["validator_repair_rewrite_route_count"] = int(diagnostics["validator_repair_rewrite_route_count"]) + 1
        elif initial_route.route is ValidationRoute.REPAIR_EVIDENCE:
            diagnostics["validator_repair_evidence_route_count"] = int(diagnostics["validator_repair_evidence_route_count"]) + 1
        else:
            diagnostics["validator_hard_error_route_count"] = int(diagnostics["validator_hard_error_route_count"]) + 1
        if final_route is ValidationRoute.HARD_ERROR:
            diagnostics["validator_hard_error_route_count"] = int(diagnostics["validator_hard_error_route_count"]) + int(initial_route.route is not ValidationRoute.HARD_ERROR)
            diagnostics["final_hard_error_count"] = int(diagnostics["final_hard_error_count"]) + 1
            diagnostics["rewrite_validation_rejection_count"] = int(diagnostics["rewrite_validation_rejection_count"]) + 1
            diagnostics["rewrite_failed_count"] = int(diagnostics["rewrite_failed_count"]) + 1
            outcome.errors.append(
                f"[rewrite] {paragraph_id}: HARD_ERROR:{final_validation.reason or 'UNKNOWN'}"
            )
        else:
            diagnostics["final_revision_success_count"] = int(diagnostics["final_revision_success_count"]) + 1
            diagnostics["rewrite_success_count"] = int(diagnostics["rewrite_success_count"]) + 1
            diagnostics["generated_rewrite_count"] = int(diagnostics["generated_rewrite_count"]) + 1
            diagnostics["substantive_rewrite_count"] = int(diagnostics["substantive_rewrite_count"]) + 1
            outcome.proposed_rewrites[paragraph_id] = str(text)
        if metadata.applied_change_summary_fallback:
            diagnostics["generic_revision_reason_fallback_count"] = int(diagnostics["generic_revision_reason_fallback_count"]) + 1
        outcome.rewrite_metadata[paragraph_id] = metadata
        outcome.rewrite_route[paragraph_id] = final_route.value
        outcome.validation_route[paragraph_id] = initial_route.route.value
        outcome.repair_reason_codes[paragraph_id] = list(initial_route.reason_codes)
        outcome.repair_action_ids[paragraph_id] = list(initial_route.failed_action_ids)
        outcome.repair_origin_task_ids[paragraph_id] = list(
            metadata.repair_origin_task_ids
        )
        samples = list(diagnostics["validation_route_samples"])
        if len(samples) < 24:
            samples.append(
                {
                    "paragraph_id": paragraph_id,
                    "initial_route": initial_route.route.value,
                    "final_route": final_route.value,
                    "reason_codes": list(initial_route.reason_codes),
                    "failed_action_ids": list(initial_route.failed_action_ids),
                    "final_reason": final_validation.reason,
                }
            )
            diagnostics["validation_route_samples"] = samples
    diagnostics["rewrite_v1_accept_rate"] = (
        int(diagnostics["rewrite_v1_accept_count"])
        / int(diagnostics["rewrite_v1_call_count"])
        if int(diagnostics["rewrite_v1_call_count"])
        else 0.0
    )
    return ensure_zero_drop_rewrites(
        outcome, decisions=decisions, paragraph_list=paragraph_list
    )


def _rewrite_plan_from_semantic(
    decision: ParagraphJudgmentDecision,
    exact: _ExactExecution,
) -> ParagraphRewritePlan:
    contract = decision.semantic_contract
    if contract is None or decision.rewrite_type is None:
        raise ValueError("SEMANTIC_CONTRACT_REQUIRED")
    plan = contract.plan
    units = [
        RewriteActionUnit(
            item_id=action.action_id,
            hypothesis_id=action.action_id,
            target_text=action.target_text,
            effective_verdict="supported",
            rewrite_mode=_mode(decision.rewrite_type),
            selected_action=action.action_type.value,
            action_type=action.action_type,
            origin_task_id=action.origin_task_id,
            origin_type=action.origin_type,
            evidence_outcome=action.evidence_outcome,
            priority=action.priority,
            expected_change=action.expected_change,
            expected_text=_expected_literal(action.action_type, action.expected_change),
            must_preserve=list(action.must_preserve),
            selected_claim_ids=list(action.selected_claim_ids),
            supporting_citation_ids=[
                claim.source_id
                for claim in plan.authorized_claims
                if claim.claim_id in action.selected_claim_ids and claim.source_id
            ],
            allowed_assertions=[claim.claim_text for claim in plan.authorized_claims],
            forbidden_assertions=list(action.forbidden_changes),
            completion_test="; ".join(
                predicate.predicate_type.value
                for predicate in plan.action_acceptance_predicates.get(action.action_id, [])
            ),
            deterministically_applied=action.action_id in set(exact.applied_action_ids),
            claim_type=ClaimType.DESCRIPTIVE_CONTENT,
            rewrite_policy=_policy(decision.rewrite_type),
            rewrite_execution_kind=(
                RewriteExecutionKind.EVIDENCE_REWRITE
                if action.selected_claim_ids
                else RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
            ),
        )
        for action in plan.ordered_actions
    ]
    return ParagraphRewritePlan(
        paragraph_id=decision.paragraph_id,
        primary_mode=_mode(decision.rewrite_type),
        rewrite_modes=[_mode(decision.rewrite_type)],
        claim_directions=[ClaimDirection.REVERSE_REVISION_HYPOTHESIS],
        reverse_hypothesis_ids=list(plan.diagnosis_ids),
        positive_citation_ids=list(
            dict.fromkeys(claim.source_id for claim in plan.authorized_claims if claim.source_id)
        ),
        action_units=units,
        action_order=[action.action_id for action in plan.ordered_actions],
        preapplied_action_ids=list(exact.applied_action_ids),
        preapplied_materializations=[dict(row) for row in exact.materializations],
        protected_content=list(plan.preserved_fact_atoms),
        structure_locks=list(plan.locked_structure),
        allowed_assertions=[claim.claim_text for claim in plan.authorized_claims],
        forbidden_assertions=list(plan.forbidden_effects),
        trigger_reasons=list(plan.problem_atoms),
        certainty_level=RewriteCertainty.HIGH,
        diagnosis=list(plan.problem_atoms),
        selected_actions={action.action_id: action.action_type.value for action in plan.ordered_actions},
        primary_policy=_policy(decision.rewrite_type),
        primary_execution_kind=(
            units[0].rewrite_execution_kind
            if units
            else RewriteExecutionKind.PRESERVE_EXACT
        ),
    )


def _verified_explanations(
    decision: ParagraphJudgmentDecision,
    execution: SemanticRevisionExecution,
) -> tuple[str, str, list[str], list[str], dict[str, list[str]]]:
    """Render product text only from verified diff and grounded citations."""

    changes = [
        (
            str(row.get("before_text") or "").strip(),
            str(row.get("after_text") or "").strip(),
        )
        for row in execution.actual_diff_atoms
        if str(row.get("before_text") or "").strip()
        != str(row.get("after_text") or "").strip()
    ]
    rendered_rows: list[str] = []
    for before, after in changes[:3]:
        if before and not after:
            rendered_rows.append(f"删除重复出现的“{before[:80]}”，保留其有效一次")
        elif after and not before:
            rendered_rows.append(f"新增“{after[:80]}”")
        else:
            rendered_rows.append(f"将“{before[:80]}”改为“{after[:80]}”")
    rendered = "；".join(rendered_rows)
    action_by_id = {
        action.action_id: action
        for action in (
            decision.semantic_contract.plan.ordered_actions
            if decision.semantic_contract
            else []
        )
    }
    changed_action_ids = list(
        dict.fromkeys(
            str(action_id)
            for row in execution.actual_diff_atoms
            for action_id in row.get("action_ids") or []
        )
    )
    action_labels = {
        RewriteActionType.FIX_TYPO: "修复截断或错误术语",
        RewriteActionType.NORMALIZE_TERM: "统一目标术语",
        RewriteActionType.REMOVE_DUPLICATION: "删除完全重复内容",
        RewriteActionType.RESOLVE_INTERNAL_CONFLICT: "消除分项与合计冲突",
        RewriteActionType.LINK_EXISTING_REQUIREMENTS: "建立原文既有要求与落实动作的明确关系",
        RewriteActionType.FACT_CORRECTION: "按准入 Claim 纠正事实",
        RewriteActionType.INSERT_EVIDENCE: "补入准入 Claim",
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE: "补强已有主张的证据",
        RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT: "保留更严格原值并补充证据语境",
        RewriteActionType.NARROW_CLAIM: "将主张限定到 Claim 支持的范围",
    }
    diagnoses = list(
        dict.fromkeys(
            action_labels.get(action_by_id[action_id].action_type, action_by_id[action_id].action_type.value)
            for action_id in changed_action_ids
            if action_id in action_by_id
        )
    )
    diagnosis = "、".join(diagnoses) or "已验证语义 Action"
    reason = f"为完成“{diagnosis}”，{rendered}。" if rendered else ""
    citation_map: dict[str, list[str]] = {}
    citation_rows: list[tuple[str, str, str, str]] = []
    for row in execution.citation_materializations:
        text = str(row.get("materialized_text") or "").strip()
        source_id = str(row.get("source_id") or "").strip()
        source_url = str(row.get("source_url") or "").strip()
        source_title = str(row.get("source_title") or "").strip()
        if text and source_id and source_url:
            citation_map.setdefault(text, []).append(source_id)
            citation_rows.append((text, source_id, source_url, source_title))
    source_ids = list(
        dict.fromkeys(
            source_id
            for values in citation_map.values()
            for source_id in values
        )
    )
    source_urls = list(dict.fromkeys(row[2] for row in citation_rows))
    if citation_rows:
        claim_rows = "；".join(
            f"最终表述“{text[:90]}”由《{title or source_id}》支持（{source_url}）"
            for text, source_id, source_url, title in citation_rows[:3]
        )
        basis = f"依据已验证的 Claim—正文映射：{claim_rows}。"
    else:
        action_types = list(
            dict.fromkeys(
                action_labels.get(
                    action_by_id[action_id].action_type,
                    action_by_id[action_id].action_type.value,
                )
                for action_id in changed_action_ids
                if action_id in action_by_id
            )
        )
        basis = (
            "依据原文内部可确定的"
            + "、".join(action_types)
            + "动作及实际 Diff 验证；未使用外部事实。"
        )
    return reason, basis, source_ids, source_urls, citation_map


def _revision_effect_class(
    decision: ParagraphJudgmentDecision,
    execution: SemanticRevisionExecution,
) -> str:
    """Classify materiality from verified actions and the actual final Diff."""

    if decision.semantic_contract is None:
        return "MINOR_EDITORIAL"
    changed_ids = {
        str(action_id)
        for row in execution.actual_diff_atoms
        if str(row.get("before_text") or "") != str(row.get("after_text") or "")
        for action_id in row.get("action_ids") or []
    }
    action_types = {
        action.action_type
        for action in decision.semantic_contract.plan.ordered_actions
        if action.action_id in changed_ids
    }
    if action_types and action_types.issubset(
        {RewriteActionType.FIX_TYPO, RewriteActionType.NORMALIZE_TERM}
    ):
        return "EXACT_FIX"
    if action_types.intersection(
        {RewriteActionType.REMOVE_DUPLICATION, RewriteActionType.RESOLVE_INTERNAL_CONFLICT}
    ):
        return "SUBSTANTIVE_INTERNAL_CORRECTION"
    if execution.citation_materializations:
        return "SUBSTANTIVE_EVIDENCE_REVISION"
    if action_types.intersection(
        {
            RewriteActionType.RESTRUCTURE_SENTENCE,
            RewriteActionType.REPAIR_STRUCTURE,
            RewriteActionType.LINK_EXISTING_REQUIREMENTS,
        }
    ):
        return "SUBSTANTIVE_STRUCTURE_REVISION"
    return "MINOR_EDITORIAL"


def _verified_preservation_explanations(
    contract: SemanticRevisionContract,
) -> tuple[str, str, list[str]]:
    """Explain a verified no-change decision from typed outcomes and Claims."""

    outcome_labels = {
        EvidenceOutcome.REFUTES_HYPOTHESIS: "外部证据否定了修改假设，保留原文",
        EvidenceOutcome.SUPPORTS_ORIGINAL: "外部证据支持原文，保留原文",
        EvidenceOutcome.ORIGINAL_ALREADY_STRICTER: "原文要求高于外部最低基线，保留较严格原值",
        EvidenceOutcome.SCOPE_MISMATCH: "证据适用范围与目标不一致，不写入正文",
        EvidenceOutcome.INCONCLUSIVE: "证据结论不确定，不写入正文",
        EvidenceOutcome.NO_ADMISSIBLE_DIRECT_CLAIM: "没有可直接写入目标句的准入 Claim，不改正文",
    }
    outcome_rows = [
        f"{task_id}：{outcome_labels.get(outcome, outcome.value)}"
        for task_id, outcome in contract.plan.external_task_outcomes.items()
    ]
    reason = "；".join(outcome_rows) or "保护性 Action 已验证，原文无需修改"
    claims = list(contract.plan.authorized_claims)
    source_ids = list(
        dict.fromkeys(claim.source_id for claim in claims if claim.source_id)
    )
    if claims:
        claim_rows = "；".join(
            f"{claim.origin_task_id or '任务'} 使用 Claim“{claim.claim_text[:100]}”"
            f"（source_id={claim.source_id}）"
            for claim in claims[:3]
        )
        basis = f"任务级 Evidence Outcome 由准入 Claim 判定：{claim_rows}。"
    else:
        basis = "任务级 Evidence Outcome 未授权任何 Claim 写入正文；实际 Diff 为空且保护项保持不变。"
    return reason, basis, source_ids


def _preservation_execution(
    original: str,
    contract: SemanticRevisionContract,
) -> SemanticRevisionExecution:
    span_by_action = {
        action_id: span.span_id
        for span in contract.plan.exact_target_spans
        for action_id in span.action_ids
    }
    return SemanticRevisionExecution(
        actual_final_text=original,
        action_materializations=[
            {
                "action_id": action.action_id,
                "before_text": action.target_text,
                "after_text": action.target_text,
                "span_id": span_by_action.get(action.action_id, ""),
                "materialization_kind": "VERIFIED_PRESERVATION",
            }
            for action in contract.plan.ordered_actions
            if not action.document_patch_required
        ],
    )


def _semantic_failure_metadata(
    decision: ParagraphJudgmentDecision,
    contract: SemanticRevisionContract,
    verification: SemanticRevisionVerification,
    *,
    initial_status: SemanticVerificationStatus,
    rewrite_repair_attempt_count: int,
    evidence_repair_attempt_count: int,
) -> RewriteMetadata:
    metadata = _failed_rewrite_metadata(
        decision,
        failure_reason=(verification.failure_reasons[0] if verification.failure_reasons else "HARD_ERROR"),
        validation_route=ValidationRoute.HARD_ERROR,
        initial_validation_route=(
            ValidationRoute.REPAIR_EVIDENCE
            if initial_status is SemanticVerificationStatus.REPAIR_EVIDENCE
            else ValidationRoute.REPAIR_REWRITE
            if initial_status is SemanticVerificationStatus.REPAIR_REWRITE
            else ValidationRoute.HARD_ERROR
        ),
        repair_reason_codes=list(verification.failure_reasons),
        repair_action_ids=[
            action_id
            for action_id, passed in verification.verified_action_results.items()
            if not passed
        ],
        repair_origin_task_ids=list(contract.plan.origin_task_ids),
        rewrite_repair_attempt_count=rewrite_repair_attempt_count,
        evidence_repair_attempt_count=evidence_repair_attempt_count,
    )
    return metadata.model_copy(
        update={
            "source_ids": [],
            "source_urls": [],
            "structured_result_ids": [],
            "semantic_contract": contract,
            "actual_diff_atoms": list(contract.execution.actual_diff_atoms),
            "citation_materializations": [],
        }
    )


def _semantic_evidence_issues(
    decision: ParagraphJudgmentDecision,
) -> list[str]:
    contract = decision.semantic_contract
    if contract is None:
        return ["SEMANTIC_CONTRACT_REQUIRED"]
    claims = {claim.claim_id: claim for claim in contract.plan.authorized_claims}
    issues: list[str] = []
    factual_actions = {
        RewriteActionType.FACT_CORRECTION,
        RewriteActionType.INSERT_EVIDENCE,
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
        RewriteActionType.PRESERVE_VALUE_WITH_EVIDENCE_CONTEXT,
        RewriteActionType.NARROW_CLAIM,
    }
    writable_required = {
        RewriteActionType.FACT_CORRECTION,
        RewriteActionType.INSERT_EVIDENCE,
        RewriteActionType.STRENGTHEN_WITH_EVIDENCE,
        RewriteActionType.NARROW_CLAIM,
    }
    for action in contract.plan.ordered_actions:
        if (
            action.document_patch_required
            and _UNSUPPORTED_ATTRIBUTION_RE.search(action.expected_change)
            and not action.selected_claim_ids
        ):
            issues.append(
                f"ACTION_REQUIRES_UNAVAILABLE_EXTERNAL_FACT:{action.action_id}"
            )
        if not action.document_patch_required or action.action_type not in factual_actions:
            continue
        selected = [claims.get(claim_id) for claim_id in action.selected_claim_ids]
        if not selected or any(claim is None for claim in selected):
            issues.append(f"CLAIM_AUTHORIZATION_MISSING:{action.action_id}")
            continue
        if action.action_type in writable_required and any(
            claim is not None and claim.admission is not EvidenceClaimAdmission.WRITABLE
            for claim in selected
        ):
            issues.append(f"CLAIM_AUTHORIZATION_NOT_WRITABLE:{action.action_id}")
        if action.action_type is RewriteActionType.FACT_CORRECTION:
            replacement_pair = _expected_replacement_pair(action.expected_change)
            selected_text = " ".join(
                " ".join(
                    (
                        claim.claim_text,
                        claim.atomic_claim_text,
                        claim.source_summary,
                    )
                )
                for claim in selected
                if claim is not None
            )
            if (
                replacement_pair is not None
                and replacement_pair[1] not in selected_text
            ):
                issues.append(
                    f"FACT_CORRECTION_VALUE_NOT_AUTHORIZED:{action.action_id}"
                )
        if any(
            claim is not None
            and claim.origin_task_id
            and action.origin_task_id
            and claim.origin_task_id != action.origin_task_id
            for claim in selected
        ):
            issues.append(f"CLAIM_AUTHORIZATION_TASK_MISMATCH:{action.action_id}")
        if any(claim is not None and not claim.source_id for claim in selected):
            issues.append(f"EVIDENCE_SOURCE_MISSING:{action.action_id}")
        if any(claim is not None and not claim.source_url for claim in selected):
            issues.append(f"EVIDENCE_SOURCE_URL_MISSING:{action.action_id}")
    return issues


def _refresh_semantic_contract_evidence(
    paragraph: ParagraphRecord,
    recovered: ParagraphJudgmentDecision,
) -> ParagraphJudgmentDecision:
    """Compile a fresh canonical contract after a task-level Evidence decision."""

    from agents.judgment.paragraph import _semantic_contract_for_decision

    contract = _semantic_contract_for_decision(
        paragraph,
        decision=recovered,
        actions=list(recovered.actions),
        evidence_claims=list(recovered.evidence_claims),
        task_outcomes=dict(recovered.external_task_outcomes),
    )
    return recovered.model_copy(
        update={
            "semantic_contract": contract,
        }
    )


def rewrite_paragraphs(
    *,
    decisions: dict[str, ParagraphJudgmentDecision],
    paragraph_list: list[ParagraphRecord],
    argument_tree: list[Argument],
    ai_search_bundles: dict[str, AISearchEvidenceBundle],
    session_context: SessionContext,
    query_time_range: TimeRange,
    llm: RewriteLlmClient | None,
    external_search_tasks: dict[str, list[Hypothesis]] | None = None,
    evidence_repair: object | None = None,
    settings: RewriteRepairSettings | None = None,
) -> ParagraphRewriteOutcome:
    """Canonical Diagnosis→Claim→Action→Span Patch→Diff→Citation executor."""

    pipeline = os.environ.get("HYPOARGUS_REWRITE_PIPELINE", "plan_write").strip().lower()
    if (
        pipeline != "semantic_patch"
        and llm is not None
        and hasattr(llm, "plan_rewrite")
        and hasattr(llm, "write_rewrite")
    ):
        from agents.rewrite.plan_write_agent import rewrite_paragraphs_plan_write

        return rewrite_paragraphs_plan_write(
            decisions=decisions,
            paragraph_list=paragraph_list,
            argument_tree=argument_tree,
            ai_search_bundles=ai_search_bundles,
            session_context=session_context,
            query_time_range=query_time_range,
            llm=llm,
        )

    repair_settings = settings or RewriteRepairSettings.from_env()
    work = [
        paragraph
        for paragraph in paragraph_list
        if (decision := decisions.get(paragraph.paragraph_id)) is not None
        and decision.rewrite_required
        and decision.rewrite_type is not None
    ]
    diagnostics: dict[str, object] = {
        "rewrite_call_count": len(work),
        "rewrite_llm_call_count": 0,
        "rewrite_v1_call_count": 0,
        "rewrite_v1_accept_count": 0,
        "rewrite_v1_accept_rate": 0.0,
        "rewrite_repair_call_count": 0,
        "rewrite_repair_success_count": 0,
        "rewrite_repair_failure_count": 0,
        "evidence_repair_search_call_count": 0,
        "evidence_repair_success_count": 0,
        "evidence_repair_reuse_count": 0,
        "rewrite_success_count": 0,
        "rewrite_failed_count": 0,
        "rewrite_validation_rejection_count": 0,
        "final_revision_success_count": 0,
        "final_hard_error_count": 0,
        "action_executor_call_count": 0,
        "action_executor_success_count": 0,
        "rewrite_fallback_count": 0,
        "generic_revision_reason_fallback_count": 0,
        "rewrite_result_drop_count": 0,
        "rewrite_zero_drop_invariant_violation_count": 0,
        "planned_revision_count": len(work),
        "accepted_revision_count": 0,
        "failed_revision_count": 0,
        "diagnosis_contract_count": sum(
            len(decision.semantic_contract.plan.diagnosis_ids)
            for decision in decisions.values()
            if decision.semantic_contract is not None
        ),
        "diagnosis_satisfied_count": 0,
        "external_task_planned_count": len(
            {
                task_id
                for decision in decisions.values()
                if decision.semantic_contract is not None
                for task_id in decision.semantic_contract.plan.origin_task_ids
            }
        ),
        "external_task_grounded_count": 0,
        "unplanned_diff_count": 0,
        "citation_obligation_count": sum(
            len(
                {
                    item.action_id
                    for item in decision.semantic_contract.plan.citation_obligations
                }
            )
            for decision in decisions.values()
            if decision.semantic_contract is not None
        ),
        "citation_materialized_count": 0,
        "claim_materialization_required_count": 0,
        "claim_materialization_success_count": 0,
        "claim_materialization_failure_count": 0,
        "citation_materialization_required_count": 0,
        "citation_materialization_success_count": 0,
        "citation_materialization_failure_count": 0,
        "external_factual_revision_missing_url_after_final": 0,
        "validator_pass_count": 0,
        "validator_accept_with_warning_count": 0,
        "validator_hard_failure_count": 0,
        "validator_soft_defect_count": 0,
        "span_overlap_detected_count": 0,
        "span_overlap_merged_count": 0,
        "span_overlap_unresolved_count": 0,
        "exact_fix_revision_count": 0,
        "minor_editorial_revision_count": 0,
        "substantive_internal_revision_count": 0,
        "substantive_evidence_revision_count": 0,
        "substantive_structure_revision_count": 0,
        "substantive_rewrite_count": 0,
        "required_effect_missing_after_final": 0,
        "hard_protected_fact_violation_after_final": 0,
        "hard_unplanned_fact_diff_after_final": 0,
        "external_claim_required_but_not_materialized_after_final": 0,
        "reason_final_diff_mismatch_count": 0,
        "basis_unused_source_count": 0,
        "preservation_contract_count": 0,
        "preservation_contract_satisfied_count": 0,
        "external_task_resolved_count": 0,
        "web_citation_grounded_hypothesis_count": 0,
        "web_citation_grounded_rewrite_count": 0,
        "web_citation_to_rewrite_rate": 0.0,
        "validation_route_samples": [],
    }
    outcome = ParagraphRewriteOutcome(diagnostics=diagnostics)
    paragraph_by_id = {paragraph.paragraph_id: paragraph for paragraph in paragraph_list}
    resolved_external_tasks: set[str] = set()
    for paragraph_id, decision in decisions.items():
        contract = decision.semantic_contract
        if contract is None or decision.rewrite_required:
            continue
        paragraph = paragraph_by_id.get(paragraph_id)
        if paragraph is None:
            continue
        diagnostics["preservation_contract_count"] = int(
            diagnostics["preservation_contract_count"]
        ) + 1
        execution = _preservation_execution(paragraph.original_content, contract)
        verification = _verify_semantic_contract(
            paragraph.original_content,
            decision,
            execution,
        )
        verified_contract = contract.model_copy(
            update={"execution": execution, "verification": verification}
        )
        if _verification_accepted(verification):
            preservation_reason, preservation_basis, preservation_sources = (
                _verified_preservation_explanations(verified_contract)
            )
            diagnostics["preservation_contract_satisfied_count"] = int(
                diagnostics["preservation_contract_satisfied_count"]
            ) + 1
            diagnostics["diagnosis_satisfied_count"] = int(
                diagnostics["diagnosis_satisfied_count"]
            ) + sum(verification.diagnosis_satisfied_by_id.values())
            resolved_external_tasks.update(contract.plan.origin_task_ids)
            metadata = RewriteMetadata(
                paragraph_id=paragraph_id,
                rewrite_type="PRESERVATION_ONLY",
                diagnosis_title=decision.diagnosis_title,
                diagnosis_content=decision.diagnosis_content,
                revision_reason_plan=preservation_reason,
                revision_basis=preservation_basis,
                applied_change_summary=preservation_reason,
                applied_action_ids=[
                    action_id
                    for action_id, passed in verification.verified_action_results.items()
                    if passed
                ],
                action_materializations=list(execution.action_materializations),
                validation_route=ValidationRoute.ACCEPT,
                initial_validation_route=ValidationRoute.ACCEPT,
                repair_origin_task_ids=list(decision.external_task_ids),
                diagnosis_ids=list(contract.plan.diagnosis_ids),
                hypothesis_ids=list(contract.plan.diagnosis_ids),
                source_ids=preservation_sources,
                decision_reason="SEMANTIC_PRESERVATION_VERIFIED",
                quality_status="PASSED_PRESERVATION",
                quality_grade="VERIFIED_NO_DOCUMENT_CHANGE",
                fallback_used=False,
                rewrite_policy=RewritePolicy.NO_OP,
                rewrite_execution_kind=RewriteExecutionKind.PRESERVE_EXACT,
                direct_decision_source="SEMANTIC_REVISION_CONTRACT",
                semantic_contract=verified_contract,
                verified_reason=preservation_reason,
                verified_basis=preservation_basis,
            )
            outcome.rewrite_route[paragraph_id] = ValidationRoute.ACCEPT.value
            outcome.validation_route[paragraph_id] = ValidationRoute.ACCEPT.value
        else:
            metadata = _semantic_failure_metadata(
                decision,
                verified_contract,
                verification,
                initial_status=verification.final_status,
                rewrite_repair_attempt_count=0,
                evidence_repair_attempt_count=0,
            )
            outcome.rewrite_route[paragraph_id] = ValidationRoute.HARD_ERROR.value
            outcome.validation_route[paragraph_id] = ValidationRoute.HARD_ERROR.value
            outcome.errors.append(
                f"[semantic_preservation] {paragraph_id}: "
                + ",".join(verification.failure_reasons or ["HARD_ERROR"])
            )
        outcome.rewrite_metadata[paragraph_id] = metadata
        outcome.repair_reason_codes[paragraph_id] = list(
            verification.failure_reasons
        )
        outcome.repair_action_ids[paragraph_id] = [
            action_id
            for action_id, passed in verification.verified_action_results.items()
            if not passed
        ]
        outcome.repair_origin_task_ids[paragraph_id] = list(
            decision.external_task_ids
        )

    def call_patch_llm(
        paragraph: ParagraphRecord,
        decision: ParagraphJudgmentDecision,
        plan: ParagraphRewritePlan,
        sources: list[Source],
        repair_request: RewriteRepairRequest | None = None,
    ) -> tuple[SemanticPatchEnvelope | None, str, bool]:
        if llm is None or not hasattr(llm, "rewrite_paragraph"):
            return None, "SEMANTIC_PATCH_LLM_REQUIRED", False
        try:
            value = llm.rewrite_paragraph(
                paragraph=paragraph,
                decision=decision,
                rewrite_plan=plan,
                sources=sources,
                session_context=session_context,
                query_time_range=query_time_range,
                repair_request=repair_request,
            )
            return _semantic_patch_envelope(value), "", True
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}:{exc}", True

    def rewrite_one(paragraph: ParagraphRecord) -> dict[str, object]:
        decision = decisions[paragraph.paragraph_id]
        physical_span_plan = _PhysicalSpanPlan(decision=decision)
        decision_external_tasks = _external_tasks_for_decision(
            decision, external_search_tasks
        )
        if decision.semantic_contract is None:
            verification = SemanticRevisionVerification(
                final_status=SemanticVerificationStatus.HARD_ERROR,
                failure_reasons=["SEMANTIC_CONTRACT_REQUIRED"],
            )
            return {
                "paragraph_id": paragraph.paragraph_id,
                "text": None,
                "metadata": _failed_rewrite_metadata(
                    decision, failure_reason="SEMANTIC_CONTRACT_REQUIRED"
                ),
                "verification": verification,
                "initial_status": verification.final_status,
                "v1_call": 0,
                "repair_call": 0,
                "repair_success": 0,
                "executor_call": 0,
                "executor_success": 0,
                "evidence_attempt": 0,
                "evidence_search": 0,
                "evidence_reuse": 0,
                "evidence_success": 0,
                "recovered_sources": [],
            }
        evidence_attempt = 0
        evidence_search = 0
        evidence_reuse = 0
        evidence_success = 0
        recovered_sources: list[Source] = []
        evidence_issues = _semantic_evidence_issues(decision)
        initial_evidence_issues = list(evidence_issues)
        if evidence_issues and repair_settings.evidence_repair_max_attempts > 0:
            evidence_attempt = 1
            reused = _reuse_existing_evidence(
                decision,
                paragraph,
                decision_external_tasks,
            )
            if reused is not None:
                reused = _refresh_semantic_contract_evidence(paragraph, reused)
                if not _semantic_evidence_issues(reused):
                    decision = reused
                    evidence_reuse = 1
                    evidence_success = 1
            # Rewrite never invents a new evidence route or launches a second
            # Search. It may only reuse evidence already returned by Plan 2.
            # Missing authorization is a deterministic contract-readiness
            # failure and must return to the next product run, not mutate the
            # Judgment Action inside Rewrite.
        evidence_issues = _semantic_evidence_issues(decision)
        if evidence_issues:
            verification = SemanticRevisionVerification(
                final_status=SemanticVerificationStatus.HARD_ERROR,
                failure_reasons=evidence_issues,
            )
            contract = decision.semantic_contract
            assert contract is not None
            return {
                "paragraph_id": paragraph.paragraph_id,
                "text": None,
                "metadata": _semantic_failure_metadata(
                    decision,
                    contract,
                    verification,
                    initial_status=SemanticVerificationStatus.REPAIR_EVIDENCE,
                    rewrite_repair_attempt_count=0,
                    evidence_repair_attempt_count=evidence_attempt,
                ),
                "verification": verification,
                "initial_status": SemanticVerificationStatus.REPAIR_EVIDENCE,
                "v1_call": 0,
                "repair_call": 0,
                "repair_success": 0,
                "executor_call": 0,
                "executor_success": 0,
                "evidence_attempt": evidence_attempt,
                "evidence_search": evidence_search,
                "evidence_reuse": evidence_reuse,
                "evidence_success": evidence_success,
                "recovered_sources": recovered_sources,
            }
        physical_span_plan = _overlap_safe_execution_plan(
            paragraph.original_content, decision
        )
        decision = physical_span_plan.decision
        contract = decision.semantic_contract
        assert contract is not None
        if contract.plan.materiality_requirement is SemanticMateriality.PRESERVATION_ONLY:
            execution = _preservation_execution(paragraph.original_content, contract)
            verification = _verify_semantic_contract(
                paragraph.original_content,
                decision,
                execution,
            )
            verified_contract = contract.model_copy(
                update={"execution": execution, "verification": verification}
            )
            initial_status = (
                SemanticVerificationStatus.REPAIR_EVIDENCE
                if evidence_attempt
                else verification.final_status
            )
            if _verification_accepted(verification):
                preservation_reason, preservation_basis, preservation_sources = (
                    _verified_preservation_explanations(verified_contract)
                )
                metadata = RewriteMetadata(
                    paragraph_id=paragraph.paragraph_id,
                    rewrite_type="PRESERVATION_ONLY",
                    diagnosis_title=decision.diagnosis_title,
                    diagnosis_content=decision.diagnosis_content,
                    revision_reason_plan=preservation_reason,
                    revision_basis=preservation_basis,
                    applied_change_summary=preservation_reason,
                    applied_action_ids=[
                        action_id
                        for action_id, passed in verification.verified_action_results.items()
                        if passed
                    ],
                    action_materializations=list(execution.action_materializations),
                    validation_route=ValidationRoute.ACCEPT,
                    initial_validation_route=(
                        ValidationRoute.REPAIR_EVIDENCE
                        if evidence_attempt
                        else ValidationRoute.ACCEPT
                    ),
                    repair_reason_codes=(
                        initial_evidence_issues if evidence_attempt else []
                    ),
                    repair_origin_task_ids=list(contract.plan.origin_task_ids),
                    evidence_repair_attempt_count=evidence_attempt,
                    diagnosis_ids=list(contract.plan.diagnosis_ids),
                    hypothesis_ids=list(contract.plan.diagnosis_ids),
                    source_ids=preservation_sources,
                    decision_reason="SEMANTIC_PRESERVATION_VERIFIED_AFTER_EVIDENCE_DECISION",
                    quality_status="PASSED_PRESERVATION",
                    quality_grade="VERIFIED_NO_DOCUMENT_CHANGE",
                    fallback_used=False,
                    rewrite_policy=RewritePolicy.NO_OP,
                    rewrite_execution_kind=RewriteExecutionKind.PRESERVE_EXACT,
                    direct_decision_source="SEMANTIC_REVISION_CONTRACT",
                    semantic_contract=verified_contract,
                    verified_reason=preservation_reason,
                    verified_basis=preservation_basis,
                )
                final_text: str | None = None
                preservation = True
            else:
                verification = verification.model_copy(
                    update={"final_status": SemanticVerificationStatus.HARD_ERROR}
                )
                verified_contract = contract.model_copy(
                    update={"execution": execution, "verification": verification}
                )
                metadata = _semantic_failure_metadata(
                    decision,
                    verified_contract,
                    verification,
                    initial_status=initial_status,
                    rewrite_repair_attempt_count=0,
                    evidence_repair_attempt_count=evidence_attempt,
                )
                final_text = None
                preservation = False
            return {
                "paragraph_id": paragraph.paragraph_id,
                "text": final_text,
                "preservation": preservation,
                "metadata": metadata,
                "verification": verification,
                "initial_status": initial_status,
                "v1_call": 0,
                "repair_call": 0,
                "repair_success": 0,
                "executor_call": 0,
                "executor_success": 0,
                "evidence_attempt": evidence_attempt,
                "evidence_search": evidence_search,
                "evidence_reuse": evidence_reuse,
                "evidence_success": evidence_success,
                "recovered_sources": recovered_sources,
                "span_overlap_detected": physical_span_plan.overlap_detected_count,
                "span_overlap_merged": physical_span_plan.overlap_merged_count,
                "span_overlap_unresolved": physical_span_plan.overlap_unresolved_count,
            }
        exact = _apply_exact_actions(paragraph.original_content, decision)
        exact_ids = {
            action.action_id
            for action in contract.plan.ordered_actions
            if action.action_type in {
                RewriteActionType.FIX_TYPO,
                RewriteActionType.NORMALIZE_TERM,
                RewriteActionType.REMOVE_DUPLICATION,
                RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
            }
        }
        semantic_ids = {
            action.action_id
            for action in contract.plan.ordered_actions
            if action.document_patch_required
            and action.action_type
            not in {
                RewriteActionType.FIX_TYPO,
                RewriteActionType.NORMALIZE_TERM,
                RewriteActionType.REMOVE_DUPLICATION,
                RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
            }
        }
        materially_applied_exact_ids = {
            str(row.get("action_id") or "")
            for row in exact.materializations
            if row.get("materialization_kind") == "APPLIED"
        }
        repairable_action_ids = semantic_ids | (
            exact_ids - materially_applied_exact_ids
        )
        plan = _rewrite_plan_from_semantic(decision, exact)
        sources = list(
            {
                source.source_id: source
                for source in [*_sources(decision, ai_search_bundles), *recovered_sources]
            }.values()
        )
        v1_call = 0
        repair_call = 0
        repair_success = 0
        provider_error = ""
        if semantic_ids:
            envelope, provider_error, called = call_patch_llm(
                paragraph.model_copy(update={"original_content": exact.text}),
                decision,
                plan,
                sources,
            )
            v1_call = int(called)
        else:
            envelope = SemanticPatchEnvelope()
        if envelope is None:
            execution = SemanticRevisionExecution(actual_final_text=exact.text)
            verification = SemanticRevisionVerification(
                final_status=SemanticVerificationStatus.REPAIR_REWRITE,
                failure_reasons=[provider_error or "EMPTY_SEMANTIC_PATCH_OUTPUT"],
            )
            apply_errors: list[str] = []
        else:
            envelope = _compile_semantic_patch_envelope(
                decision, envelope, semantic_ids
            )
            execution, apply_errors = _semantic_execution_from_patches(
                paragraph.original_content,
                decision,
                envelope,
                exact,
                required_action_ids=semantic_ids,
            )
            if execution is None:
                execution = SemanticRevisionExecution(actual_final_text=exact.text)
                verification = SemanticRevisionVerification(
                    final_status=SemanticVerificationStatus.REPAIR_REWRITE,
                    failure_reasons=apply_errors,
                )
            else:
                verification = _verify_semantic_contract(
                    paragraph.original_content, decision, execution
                )
        initial_status = (
            SemanticVerificationStatus.REPAIR_EVIDENCE
            if evidence_attempt
            else verification.final_status
        )
        initial_failure_reasons = list(
            dict.fromkeys([*initial_evidence_issues, *verification.failure_reasons])
        )
        if (
            verification.final_status is SemanticVerificationStatus.REPAIR_REWRITE
            and repairable_action_ids
            and repair_settings.rewrite_repair_max_attempts > 0
        ):
            initially_failed_ids = {
                action_id
                for action_id, passed in verification.verified_action_results.items()
                if not passed and action_id in repairable_action_ids
            } or set(repairable_action_ids)
            failed_span_ids = {
                span.span_id
                for span in contract.plan.exact_target_spans
                if set(span.action_ids).intersection(initially_failed_ids)
            }
            # A span patch is atomic.  Replacing a failed span must carry every
            # semantic Action assigned to that span, otherwise the new patch
            # overwrites previously passed effects and creates a false failure.
            failed_ids = {
                action_id
                for span in contract.plan.exact_target_spans
                if span.span_id in failed_span_ids
                for action_id in span.action_ids
                if action_id in repairable_action_ids
            } or set(initially_failed_ids)
            affected = [
                ValidationAffectedSpan(
                    original_text=span.anchor,
                    candidate_text=next(
                        (
                            patch.replacement_text
                            for patch in execution.semantic_span_patches
                            if patch.span_id == span.span_id
                        ),
                        "",
                    ),
                )
                for span in contract.plan.exact_target_spans
                if span.span_id in failed_span_ids
            ]
            request = RewriteRepairRequest(
                original_paragraph="\n".join(
                    span.original_text for span in affected
                ),
                action_plan=[
                    action.model_dump(mode="json")
                    for action in contract.plan.ordered_actions
                    if action.action_id in failed_ids
                ],
                previous_candidate="\n".join(
                    span.candidate_text for span in affected if span.candidate_text
                ),
                validation_reason_codes=list(verification.failure_reasons),
                failed_action_ids=sorted(failed_ids),
                affected_spans=affected,
                protected_items_to_restore=list(contract.plan.preserved_fact_atoms),
                locked_structure=list(contract.plan.locked_structure),
                authorized_claims=[
                    claim.model_dump(mode="json")
                    for claim in contract.plan.authorized_claims
                    if any(
                        claim.claim_id in action.selected_claim_ids
                        for action in contract.plan.ordered_actions
                        if action.action_id in failed_ids
                    )
                ],
                repair_instruction=(
                    "只替换列出的失败物理 span，已通过的 span 必须原样保留。"
                    "每个 span 用一个连贯的 replacement_text 完成其中全部 Action 和验收谓词。"
                    "事实型 Action 必须自然表达所选原子 Claim 的语义，并填写实际使用的 claim_id。"
                    "不得复制来源摘要、检索过程文字、span 外标题或整个段落。"
                ),
            )
            repaired, repair_error, called = call_patch_llm(
                paragraph.model_copy(update={"original_content": exact.text}),
                decision,
                plan,
                sources,
                request,
            )
            repair_call = int(called)
            if repaired is not None:
                repaired = _compile_semantic_patch_envelope(
                    decision, repaired, failed_ids
                )
                repaired_exact_ids = failed_ids.intersection(exact_ids)
                repair_exact = _ExactExecution(
                    text=exact.text,
                    applied_action_ids=tuple(
                        action_id
                        for action_id in exact.applied_action_ids
                        if action_id not in repaired_exact_ids
                    ),
                    materializations=tuple(
                        row
                        for row in exact.materializations
                        if str(row.get("action_id") or "") not in repaired_exact_ids
                    ),
                )
                repaired_execution, repair_apply_errors = _semantic_execution_from_patches(
                    paragraph.original_content,
                    decision,
                    repaired,
                    repair_exact,
                    required_action_ids=semantic_ids | repaired_exact_ids,
                    prior_patches=list(execution.semantic_span_patches),
                )
                if repaired_execution is not None:
                    repaired_verification = _verify_semantic_contract(
                        paragraph.original_content, decision, repaired_execution
                    )
                    execution = repaired_execution
                    verification = repaired_verification
                    repair_success = int(_verification_accepted(verification))
                else:
                    verification = SemanticRevisionVerification(
                        final_status=SemanticVerificationStatus.HARD_ERROR,
                        failure_reasons=repair_apply_errors,
                    )
            else:
                verification = SemanticRevisionVerification(
                    final_status=SemanticVerificationStatus.HARD_ERROR,
                    failure_reasons=[repair_error or "REWRITE_REPAIR_FAILED"],
                )
        if not _verification_accepted(verification):
            verification = verification.model_copy(
                update={"final_status": SemanticVerificationStatus.HARD_ERROR}
            )
        verified_contract = contract.model_copy(
            update={"execution": execution, "verification": verification}
        )
        if _verification_accepted(verification):
            reason, basis, source_ids, source_urls, citation_map = _verified_explanations(
                decision, execution
            )
            effect_class = _revision_effect_class(decision, execution)
            metadata = RewriteMetadata(
                paragraph_id=paragraph.paragraph_id,
                rewrite_type=_public_rewrite_type(decision),
                diagnosis_title=decision.diagnosis_title,
                diagnosis_content=decision.diagnosis_content,
                revision_reason_plan=reason,
                revision_basis=basis,
                applied_change_summary=reason,
                applied_change_summary_fallback=False,
                applied_action_ids=[
                    action_id
                    for action_id, passed in verification.verified_action_results.items()
                    if passed
                ],
                action_materializations=list(execution.action_materializations),
                claim_materializations=list(execution.claim_materializations),
                validation_route=_accepted_validation_route(verification),
                initial_validation_route=(
                    ValidationRoute.ACCEPT_WITH_WARNING
                    if initial_status
                    is SemanticVerificationStatus.ACCEPT_WITH_WARNING
                    else ValidationRoute.ACCEPT
                    if initial_status is SemanticVerificationStatus.ACCEPT
                    else ValidationRoute.REPAIR_EVIDENCE
                    if initial_status is SemanticVerificationStatus.REPAIR_EVIDENCE
                    else ValidationRoute.REPAIR_REWRITE
                ),
                repair_reason_codes=(
                    []
                    if initial_status
                    in {
                        SemanticVerificationStatus.ACCEPT,
                        SemanticVerificationStatus.ACCEPT_WITH_WARNING,
                    }
                    else initial_failure_reasons
                ),
                repair_action_ids=[],
                repair_origin_task_ids=list(decision.external_task_ids),
                rewrite_repair_attempt_count=repair_call,
                evidence_repair_attempt_count=evidence_attempt,
                diagnosis_ids=list(contract.plan.diagnosis_ids),
                hypothesis_ids=list(contract.plan.diagnosis_ids),
                source_ids=source_ids,
                structured_result_ids=[],
                decision_reason="SEMANTIC_CONTRACT_VERIFIED",
                rewrite_mode=_mode(decision.rewrite_type),
                quality_status="PASSED_REPAIRED" if repair_call else "PASSED",
                quality_grade=effect_class,
                assertions_added=list(citation_map),
                assertion_citation_map=citation_map,
                fallback_used=False,
                claim_type=ClaimType.DESCRIPTIVE_CONTENT,
                rewrite_policy=_policy(decision.rewrite_type),
                rewrite_execution_kind=(
                    RewriteExecutionKind.EVIDENCE_REWRITE
                    if source_ids
                    else RewriteExecutionKind.SEMANTIC_LOCKED_REWRITE
                ),
                search_rewrite_type=decision.rewrite_type.value,
                source_urls=source_urls,
                evidence_type=decision.evidence_type.value if decision.evidence_type else "",
                source_confidence=decision.source_confidence.value,
                direct_decision_source="SEMANTIC_REVISION_CONTRACT",
                semantic_contract=verified_contract,
                verified_reason=reason,
                verified_basis=basis,
                actual_diff_atoms=list(execution.actual_diff_atoms),
                citation_materializations=list(execution.citation_materializations),
            )
            final_text: str | None = execution.actual_final_text
        else:
            metadata = _semantic_failure_metadata(
                decision,
                verified_contract,
                verification,
                initial_status=initial_status,
                rewrite_repair_attempt_count=repair_call,
                evidence_repair_attempt_count=evidence_attempt,
            )
            final_text = None
        return {
            "paragraph_id": paragraph.paragraph_id,
            "text": final_text,
            "metadata": metadata,
            "verification": verification,
            "initial_status": initial_status,
            "v1_call": v1_call,
            "repair_call": repair_call,
            "repair_success": repair_success,
            "executor_call": int(bool(exact_ids)),
            "executor_success": int(exact_ids.issubset(set(exact.applied_action_ids))),
            "evidence_attempt": evidence_attempt,
            "evidence_search": evidence_search,
            "evidence_reuse": evidence_reuse,
            "evidence_success": evidence_success,
            "recovered_sources": recovered_sources,
            "span_overlap_detected": physical_span_plan.overlap_detected_count,
            "span_overlap_merged": physical_span_plan.overlap_merged_count,
            "span_overlap_unresolved": physical_span_plan.overlap_unresolved_count,
        }

    if len(work) <= 1 or _max_workers() == 1:
        results = [rewrite_one(paragraph) for paragraph in work]
    else:
        with ThreadPoolExecutor(
            max_workers=min(_max_workers(), len(work)),
            thread_name_prefix="semantic-span-rewrite",
        ) as executor:
            results = [
                future.result()
                for future in [
                    executor.submit(copy_context().run, rewrite_one, paragraph)
                    for paragraph in work
                ]
            ]
    grounded_tasks: set[str] = set()
    for result in results:
        paragraph_id = str(result["paragraph_id"])
        metadata = result["metadata"]
        verification = result["verification"]
        initial_status = result["initial_status"]
        assert isinstance(metadata, RewriteMetadata)
        assert isinstance(verification, SemanticRevisionVerification)
        assert isinstance(initial_status, SemanticVerificationStatus)
        diagnostics["rewrite_v1_call_count"] = int(diagnostics["rewrite_v1_call_count"]) + int(result["v1_call"])
        diagnostics["rewrite_llm_call_count"] = int(diagnostics["rewrite_llm_call_count"]) + int(result["v1_call"]) + int(result["repair_call"])
        diagnostics["rewrite_repair_call_count"] = int(diagnostics["rewrite_repair_call_count"]) + int(result["repair_call"])
        diagnostics["rewrite_repair_success_count"] = int(diagnostics["rewrite_repair_success_count"]) + int(result["repair_success"])
        diagnostics["rewrite_repair_failure_count"] = int(diagnostics["rewrite_repair_failure_count"]) + int(bool(result["repair_call"]) and not bool(result["repair_success"]))
        diagnostics["action_executor_call_count"] = int(diagnostics["action_executor_call_count"]) + int(result["executor_call"])
        diagnostics["action_executor_success_count"] = int(diagnostics["action_executor_success_count"]) + int(result["executor_success"])
        outcome.rewrite_repair_attempt_count += int(result["repair_call"])
        outcome.evidence_repair_attempt_count += int(result["evidence_attempt"])
        diagnostics["evidence_repair_search_call_count"] = int(diagnostics["evidence_repair_search_call_count"]) + int(result["evidence_search"])
        diagnostics["evidence_repair_reuse_count"] = int(diagnostics["evidence_repair_reuse_count"]) + int(result["evidence_reuse"])
        diagnostics["evidence_repair_success_count"] = int(diagnostics["evidence_repair_success_count"]) + int(result["evidence_success"])
        diagnostics["span_overlap_detected_count"] = int(
            diagnostics["span_overlap_detected_count"]
        ) + int(result.get("span_overlap_detected", 0))
        diagnostics["span_overlap_merged_count"] = int(
            diagnostics["span_overlap_merged_count"]
        ) + int(result.get("span_overlap_merged", 0))
        diagnostics["span_overlap_unresolved_count"] = int(
            diagnostics["span_overlap_unresolved_count"]
        ) + int(result.get("span_overlap_unresolved", 0))
        recovered_result_sources = list(result["recovered_sources"])
        if recovered_result_sources:
            task_id = next(iter(metadata.repair_origin_task_ids), paragraph_id)
            outcome.recovered_citations.setdefault(task_id, []).extend(
                source for source in recovered_result_sources if isinstance(source, Source)
            )
        outcome.rewrite_metadata[paragraph_id] = metadata
        if bool(result.get("preservation")):
            contract = metadata.semantic_contract
            diagnostics["planned_revision_count"] = max(
                0, int(diagnostics["planned_revision_count"]) - 1
            )
            diagnostics["rewrite_call_count"] = max(
                0, int(diagnostics["rewrite_call_count"]) - 1
            )
            diagnostics["preservation_contract_count"] = int(
                diagnostics["preservation_contract_count"]
            ) + 1
            diagnostics["preservation_contract_satisfied_count"] = int(
                diagnostics["preservation_contract_satisfied_count"]
            ) + 1
            diagnostics["diagnosis_satisfied_count"] = int(
                diagnostics["diagnosis_satisfied_count"]
            ) + sum(verification.diagnosis_satisfied_by_id.values())
            if contract is not None:
                resolved_external_tasks.update(contract.plan.origin_task_ids)
            accepted_route = _accepted_validation_route(verification)
            outcome.rewrite_route[paragraph_id] = accepted_route.value
            outcome.validation_route[paragraph_id] = (
                ValidationRoute.REPAIR_EVIDENCE.value
                if initial_status is SemanticVerificationStatus.REPAIR_EVIDENCE
                else accepted_route.value
            )
        elif result["text"] is not None:
            outcome.proposed_rewrites[paragraph_id] = str(result["text"])
            accepted_route = _accepted_validation_route(verification)
            outcome.rewrite_route[paragraph_id] = accepted_route.value
            outcome.validation_route[paragraph_id] = (
                accepted_route.value
                if initial_status
                in {
                    SemanticVerificationStatus.ACCEPT,
                    SemanticVerificationStatus.ACCEPT_WITH_WARNING,
                }
                else ValidationRoute.REPAIR_EVIDENCE.value
                if initial_status is SemanticVerificationStatus.REPAIR_EVIDENCE
                else ValidationRoute.REPAIR_REWRITE.value
            )
            diagnostics["rewrite_success_count"] = int(diagnostics["rewrite_success_count"]) + 1
            diagnostics["final_revision_success_count"] = int(diagnostics["final_revision_success_count"]) + 1
            diagnostics["accepted_revision_count"] = int(diagnostics["accepted_revision_count"]) + 1
            diagnostics["diagnosis_satisfied_count"] = int(diagnostics["diagnosis_satisfied_count"]) + sum(verification.diagnosis_satisfied_by_id.values())
            diagnostics["citation_materialized_count"] = int(diagnostics["citation_materialized_count"]) + len(metadata.citation_materializations)
            final_contract = metadata.semantic_contract
            claim_required = (
                sum(
                    predicate.predicate_type
                    is SemanticPredicateType.CLAIM_MATERIALIZED
                    for predicates in final_contract.plan.action_acceptance_predicates.values()
                    for predicate in predicates
                )
                if final_contract is not None
                else 0
            )
            claim_success = len(
                {
                    str(row.get("claim_id") or "")
                    for row in metadata.claim_materializations
                    if str(row.get("claim_id") or "")
                }
            )
            citation_required = (
                len(
                    {
                        item.action_id
                        for item in final_contract.plan.citation_obligations
                    }
                )
                if final_contract is not None
                else 0
            )
            citation_keys = {
                (
                    str(row.get("claim_id") or ""),
                    str(row.get("source_id") or ""),
                    str(row.get("span_id") or ""),
                )
                for row in metadata.citation_materializations
            }
            citation_success = (
                sum(
                    any(
                        (
                            item.claim_id,
                            item.source_id,
                            item.span_id,
                        )
                        in citation_keys
                        for item in final_contract.plan.citation_obligations
                        if item.action_id == action_id
                    )
                    for action_id in {
                        item.action_id
                        for item in final_contract.plan.citation_obligations
                    }
                )
                if final_contract is not None
                else 0
            )
            diagnostics["claim_materialization_required_count"] = int(
                diagnostics["claim_materialization_required_count"]
            ) + claim_required
            diagnostics["claim_materialization_success_count"] = int(
                diagnostics["claim_materialization_success_count"]
            ) + claim_success
            diagnostics["claim_materialization_failure_count"] = int(
                diagnostics["claim_materialization_failure_count"]
            ) + max(0, claim_required - claim_success)
            diagnostics["citation_materialization_required_count"] = int(
                diagnostics["citation_materialization_required_count"]
            ) + citation_required
            diagnostics["citation_materialization_success_count"] = int(
                diagnostics["citation_materialization_success_count"]
            ) + citation_success
            diagnostics["citation_materialization_failure_count"] = int(
                diagnostics["citation_materialization_failure_count"]
            ) + max(0, citation_required - citation_success)
            diagnostics["external_factual_revision_missing_url_after_final"] = int(
                diagnostics["external_factual_revision_missing_url_after_final"]
            ) + sum(
                1
                for row in metadata.citation_materializations
                if not str(row.get("source_url") or "").strip()
            )
            effect_counter = {
                "EXACT_FIX": "exact_fix_revision_count",
                "MINOR_EDITORIAL": "minor_editorial_revision_count",
                "SUBSTANTIVE_INTERNAL_CORRECTION": "substantive_internal_revision_count",
                "SUBSTANTIVE_EVIDENCE_REVISION": "substantive_evidence_revision_count",
                "SUBSTANTIVE_STRUCTURE_REVISION": "substantive_structure_revision_count",
            }.get(metadata.quality_grade)
            if effect_counter:
                diagnostics[effect_counter] = int(diagnostics[effect_counter]) + 1
            changed_rows = [
                row
                for row in metadata.actual_diff_atoms
                if str(row.get("before_text") or "")
                != str(row.get("after_text") or "")
            ]
            if changed_rows and not metadata.verified_reason.strip():
                diagnostics["reason_final_diff_mismatch_count"] = int(
                    diagnostics["reason_final_diff_mismatch_count"]
                ) + 1
            actual_source_ids = {
                str(row.get("source_id") or "")
                for row in metadata.citation_materializations
                if str(row.get("source_id") or "")
            }
            if set(metadata.source_ids) - actual_source_ids:
                diagnostics["basis_unused_source_count"] = int(
                    diagnostics["basis_unused_source_count"]
                ) + 1
            if metadata.citation_materializations:
                diagnostics["web_citation_grounded_rewrite_count"] = int(diagnostics["web_citation_grounded_rewrite_count"]) + 1
                grounded_tasks.update(metadata.repair_origin_task_ids)
            contract = metadata.semantic_contract
            if contract is not None:
                resolved_external_tasks.update(contract.plan.origin_task_ids)
            if initial_status in {
                SemanticVerificationStatus.ACCEPT,
                SemanticVerificationStatus.ACCEPT_WITH_WARNING,
            }:
                diagnostics["rewrite_v1_accept_count"] = int(diagnostics["rewrite_v1_accept_count"]) + 1
        else:
            outcome.rewrite_route[paragraph_id] = ValidationRoute.HARD_ERROR.value
            outcome.validation_route[paragraph_id] = (
                ValidationRoute.REPAIR_EVIDENCE.value
                if initial_status is SemanticVerificationStatus.REPAIR_EVIDENCE
                else ValidationRoute.REPAIR_REWRITE.value
            )
            diagnostics["rewrite_failed_count"] = int(diagnostics["rewrite_failed_count"]) + 1
            diagnostics["rewrite_validation_rejection_count"] = int(diagnostics["rewrite_validation_rejection_count"]) + 1
            diagnostics["final_hard_error_count"] = int(diagnostics["final_hard_error_count"]) + 1
            diagnostics["failed_revision_count"] = int(diagnostics["failed_revision_count"]) + 1
            outcome.errors.append(
                f"[semantic_contract] {paragraph_id}: "
                + ",".join(verification.failure_reasons or ["HARD_ERROR"])
            )
            failure_codes = set(verification.failure_reasons)
            diagnostics["required_effect_missing_after_final"] = int(
                diagnostics["required_effect_missing_after_final"]
            ) + int("REQUIRED_EFFECT_MISSING" in failure_codes)
            diagnostics["hard_protected_fact_violation_after_final"] = int(
                diagnostics["hard_protected_fact_violation_after_final"]
            ) + int("PRESERVED_FACT_ATOM_CHANGED" in failure_codes)
            diagnostics["hard_unplanned_fact_diff_after_final"] = int(
                diagnostics["hard_unplanned_fact_diff_after_final"]
            ) + int("UNPLANNED_DIFF" in failure_codes)
            diagnostics[
                "external_claim_required_but_not_materialized_after_final"
            ] = int(
                diagnostics[
                    "external_claim_required_but_not_materialized_after_final"
                ]
            ) + int("CITATION_OBLIGATION_NOT_MATERIALIZED" in failure_codes)
        if verification.final_status is SemanticVerificationStatus.ACCEPT:
            diagnostics["validator_pass_count"] = int(
                diagnostics["validator_pass_count"]
            ) + 1
        elif verification.final_status is SemanticVerificationStatus.ACCEPT_WITH_WARNING:
            diagnostics["validator_accept_with_warning_count"] = int(
                diagnostics["validator_accept_with_warning_count"]
            ) + 1
            diagnostics["validator_soft_defect_count"] = int(
                diagnostics["validator_soft_defect_count"]
            ) + len(verification.warning_reasons)
        else:
            diagnostics["validator_hard_failure_count"] = int(
                diagnostics["validator_hard_failure_count"]
            ) + 1
        outcome.repair_reason_codes[paragraph_id] = list(verification.failure_reasons)
        outcome.repair_action_ids[paragraph_id] = [
            action_id
            for action_id, passed in verification.verified_action_results.items()
            if not passed
        ]
        outcome.repair_origin_task_ids[paragraph_id] = list(metadata.repair_origin_task_ids)
        diagnostics["unplanned_diff_count"] = int(diagnostics["unplanned_diff_count"]) + len(verification.unplanned_diff_atoms)
    diagnostics["external_task_grounded_count"] = len(grounded_tasks)
    diagnostics["external_task_resolved_count"] = len(resolved_external_tasks)
    diagnostics["web_citation_grounded_hypothesis_count"] = len(grounded_tasks)
    grounded_rewrites = int(diagnostics["web_citation_grounded_rewrite_count"])
    diagnostics["web_citation_to_rewrite_rate"] = (
        grounded_rewrites / int(diagnostics["accepted_revision_count"])
        if int(diagnostics["accepted_revision_count"])
        else 0.0
    )
    diagnostics["rewrite_v1_accept_rate"] = (
        int(diagnostics["rewrite_v1_accept_count"])
        / int(diagnostics["rewrite_v1_call_count"])
        if int(diagnostics["rewrite_v1_call_count"])
        else 1.0 if work else 0.0
    )
    diagnostics["substantive_rewrite_count"] = sum(
        int(diagnostics[key])
        for key in (
            "substantive_internal_revision_count",
            "substantive_evidence_revision_count",
            "substantive_structure_revision_count",
        )
    )
    return ensure_zero_drop_rewrites(
        outcome, decisions=decisions, paragraph_list=paragraph_list
    )


__all__ = [
    "ParagraphRewriteOutcome",
    "ensure_zero_drop_rewrites",
    "minimal_hard_validate",
    "rewrite_paragraphs",
    "validate_and_route",
]
