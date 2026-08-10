"""准入错域过滤（#4 侧量）。

现状（trace f699a11a 的 eligibility）：仅按源类型（gov.cn/edu.cn/knowledge_base/structured）
剥非权威源，**无实体/地区/层次 token 匹配**——这是错域胡编的入口。本模块给原型加一道
确定性冲突型错域过滤（不要求必提实体，只丢**冲突**型），在 trace 真实证据上量「确定性丢
多少条、丢的都是什么」。

冲突型三类：
- 地区冲突：program_context.employment_region 设了，而该证据明显是别省/外地素材。
- 层次冲突：program 层次（据专业代码判本科/高职专科/中职）与证据素材的层次撞色。
- 站点冲突：民事诉讼/法律咨询/律师站点（与公文规范事实无关的错域站点）。

只丢冲突型，不要求「必须提及实体」——本科结果在比较语境提「中职」不误杀（PRD Q10）。
「丢的有没有好结果」需人审，故本模块**原样列出被丢条目**供人审，机器只报丢的条数与率。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .trace_loader import Evidence, ProgramContext

# 中国省级行政区名（去「省/市/自治区/特别行政区」后缀的简称 + 全称混排）。
_PROVINCES: tuple[str, ...] = (
    "北京", "天津", "上海", "重庆",
    "河北", "山西", "辽宁", "吉林", "黑龙江", "江苏", "浙江", "安徽", "福建", "江西",
    "山东", "河南", "湖北", "湖南", "广东", "海南", "四川", "贵州", "云南", "陕西",
    "甘肃", "青海", "台湾",
    "内蒙古", "广西", "西藏", "宁夏", "新疆", "香港", "澳门",
    "石家庄", "武汉", "广州", "深圳", "成都", "杭州", "南京", "西安", "济南", "郑州", "长沙",
)

_LEGAL_SITE_WRONG_DOMAIN_TOKENS: tuple[str, ...] = (
    "民事诉讼", "法律咨询", "律师事务所", "律师在线", "找法网", "华律网", "110.com",
)

# 层次 token：用于层次冲突判别。
_LEVEL_TOKENS_HIGHER = ("本科", "学士学位", "普通本科", "应用型本科")
_LEVEL_TOKENS_MID = ("高职", "专科", "高等职业", "大专", "高专")
_LEVEL_TOKENS_LOWER = ("中职", "中专", "职业高中", "技工学校", "技校")

# 510201 是「计算机应用技术」的高等职业教育（高职专科）专业代码。
_VOCATIONAL_CODE_PREFIXES: tuple[str, ...] = ("51", "52", "53", "54", "55", "56", "57")
_UNDERGRAD_CODE_PREFIXES: tuple[str, ...] = ("0809", "0806", "08", "0701")  # 普通本科代码粗判


@dataclass(frozen=True)
class ProgramLevel:
    """据专业代码/名判定的程序层次（粗判，供错域过滤用）。"""

    level: str  # "undergrad" | "vocational" | "secondary" | "unknown"
    label: str  # 人类可读

    @property
    def conflict_tokens(self) -> tuple[str, ...]:
        """与该程序层次冲突的对立层次 token（用于丢冲突型错域）。"""
        if self.level == "undergrad":
            return _LEVEL_TOKENS_MID + _LEVEL_TOKENS_LOWER
        if self.level == "vocational":
            return _LEVEL_TOKENS_HIGHER + _LEVEL_TOKENS_LOWER
        if self.level == "secondary":
            return _LEVEL_TOKENS_HIGHER + _LEVEL_TOKENS_MID
        return ()


def infer_program_level(program_context: ProgramContext, *, code: str = "") -> ProgramLevel:
    """据专业代码/名粗判程序层次。无依据 → unknown（不丢层次冲突）。"""
    c = code.strip()
    if c:
        if c.startswith(_UNDERGRAD_CODE_PREFIXES) and not c.startswith(_VOCATIONAL_CODE_PREFIXES):
            return ProgramLevel("undergrad", "本科")
        if c.startswith(_VOCATIONAL_CODE_PREFIXES):
            return ProgramLevel("vocational", "高职专科")
    name = program_context.major_name or ""
    if "本科" in name:
        return ProgramLevel("undergrad", "本科")
    return ProgramLevel("unknown", "未知")


@dataclass
class DroppedEvidence:
    """被丢的一条证据 + 丢因。"""

    evidence: Evidence
    reason: str


@dataclass
class ConflictFilterResult:
    """错域过滤结果。"""

    kept: list[Evidence] = field(default_factory=list)
    dropped: list[DroppedEvidence] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.kept) + len(self.dropped)

    @property
    def drop_rate(self) -> float:
        return (len(self.dropped) / self.total) if self.total else 0.0


def _region_conflict(evidence: Evidence, program_region: str) -> bool:
    """地区冲突：program 设了地区，而证据素材里出现**别的**省/市名。

    注意：只在能确认是「外地」时丢——program_region 出现在 snippet 里不算冲突（本地素材）。
    比较语境里提外地（如「与 X 省不同」）按 PRD 不丢，故仅当 snippet 出现别的省名且不含
    本地 region 时判冲突。
    """
    if not program_region:
        return False
    text = evidence.snippet + evidence.title + evidence.origin
    region_present = program_region in text
    other_provinces = [p for p in _PROVINCES if p != program_region and p in text]
    # 出现外地省名且未提本地 region → 错域；提了本地（比较语境）不丢。
    return bool(other_provinces) and not region_present


def _level_conflict(evidence: Evidence, program_level: ProgramLevel) -> bool:
    """层次冲突：程序层次已知，证据素材撞对立层次。"""
    conflict_tokens = program_level.conflict_tokens
    if not conflict_tokens:
        return False
    text = evidence.snippet + evidence.title
    return any(tok in text for tok in conflict_tokens)


def _site_conflict(evidence: Evidence) -> bool:
    """站点冲突：民事诉讼/法律咨询/律师站点。"""
    text = evidence.origin + evidence.site_name + evidence.title
    return any(tok in text for tok in _LEGAL_SITE_WRONG_DOMAIN_TOKENS)


def apply_conflict_filter(
    evidence: list[Evidence],
    program_context: ProgramContext,
    *,
    code: str = "",
) -> ConflictFilterResult:
    """对证据池跑冲突型错域过滤。返回 kept/dropped + 丢因。"""
    program_level = infer_program_level(program_context, code=code)
    result = ConflictFilterResult()
    for ev in evidence:
        reasons: list[str] = []
        if _region_conflict(ev, program_context.employment_region):
            reasons.append(f"地区冲突（程序={program_context.employment_region}）")
        if _level_conflict(ev, program_level):
            reasons.append(f"层次冲突（程序={program_level.label}）")
        if _site_conflict(ev):
            reasons.append("站点冲突（法律咨询/民事诉讼）")
        if reasons:
            result.dropped.append(DroppedEvidence(evidence=ev, reason="；".join(reasons)))
        else:
            result.kept.append(ev)
    return result
