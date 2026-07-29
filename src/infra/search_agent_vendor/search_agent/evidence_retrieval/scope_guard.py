"""Deterministic claim-level scope compatibility guard."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schemas import (
    ClaimJudgeResult, EvidenceCandidate, EvidenceRelation, EvidenceRole,
    JudgeResult, JudgmentMode, NeutralReason, RetrievalTask,
)


@dataclass(slots=True)
class ScopeCompatibility:
    compatible: bool
    mismatch_reasons: list[str] = field(default_factory=list)
    target_scope: dict[str, list[str]] = field(default_factory=dict)
    evidence_scope: dict[str, list[str]] = field(default_factory=dict)


_REGIONS = {
    "GLOBAL": ("全球", "全世界", "worldwide", "global"),
    "CHINA": ("中国大陆", "中国市场", "中国", "china"),
    "US": ("美国", "united states", "u.s."),
    "EUROPE": ("欧洲", "欧盟", "europe"),
    "APAC": ("亚太", "asia-pacific", "apac"),
    "JAPAN": ("日本", "japan"),
    "KOREA": ("韩国", "korea"),
    "INDIA": ("印度", "india"),
}
_SUBJECTS = {
    "EMBODIED_INTELLIGENCE": ("具身智能", "embodied intelligence"),
    "HUMANOID_ROBOT": ("人形机器人", "人型机器人", "humanoid robot"),
    "ROBOT_INDUSTRY": ("机器人行业", "机器人产业", "robotics industry"),
    "CORE_COMPONENT": ("核心零部件", "关键零部件", "核心部件", "component market"),
    "COMPLETE_MACHINE": ("整机市场", "整机", "complete robot"),
}
_EDU_LOCAL_RESULT_RE = re.compile(
    r"(?:课程|教学|实验|实训|师资|教师|学生|毕业|就业).{0,18}"
    r"(?:开出率|完成率|通过率|覆盖率|达成率|占比|人数|学时|学分|生师比)"
)
_NORMATIVE_TEXT_RE = re.compile(
    r"(?:应当|应|要求|规定|必须|不得|原则上|不低于|不少于|不高于|不超过|标准|办法|通知)"
)
_ORGANIZATION_RE = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9·（）()]{2,36}(?:大学|学院|学校|公司|集团|协会|委员会)"
)
_NEGATED_THRESHOLD_RE = re.compile(
    r"(?:未达到|没有达到|(?<!不)低于|(?<!不)少于|不足|不符合|并非)"
)

# Population-scoped rules must not be generalized to all students/employees.
# This guard is deliberately deterministic because a lexical Judge can easily
# mistake a policy for retired soldiers, disabled students or a pilot cohort
# as evidence for a programme-wide rule.
_GENERAL_POPULATION_RE = re.compile(
    r"(?:所有|全部|全体|任何)?(?:学生|学员|在校生|毕业生|学习者)"
)
_SPECIAL_POPULATION_GROUPS: dict[str, tuple[str, ...]] = {
    "RETIRED_SERVICE": ("退役士兵", "退役军人", "自主就业退役士兵"),
    "DISABILITY": ("残疾学生", "残障学生", "残疾人"),
    "POVERTY_SUPPORT": ("家庭经济困难学生", "脱贫家庭学生", "低保学生"),
    "PILOT_COHORT": ("试点学生", "试点班", "实验班", "首批学员"),
    "SPECIFIC_MAJOR": ("本专业学生", "该专业学生"),
}
_LOCAL_PROGRAM_RULE_RE = re.compile(
    r"(?:本校|我校|本专业|本方案|本项目).{0,40}"
    r"(?:允许|接受|认可|免修|免考|学分认定|替代|规定|实行|设置|要求)"
)
_NATIONAL_NORMATIVE_SOURCE_RE = re.compile(
    r"(?:教育部|国务院|全国人民代表大会|国家标准|法律|行政法规).{0,40}"
    r"(?:规定|要求|办法|条例|标准|通知)"
)


def _norm_relation_text(text: str) -> str:
    value = str(text or "").casefold().replace("％", "%")
    for old, new in (("不少于", "不低于"), ("至少", "不低于"), ("不得低于", "不低于")):
        value = value.replace(old, new)
    return re.sub(r"\s+", "", value)


def _repair_obvious_polarity(
    claim_text: str,
    evidence_text: str,
    judgment: ClaimJudgeResult,
) -> ClaimJudgeResult:
    """Repair only an exact restatement that the model labelled REFUTE."""

    if (
        judgment.judgment_mode != JudgmentMode.FACT_VERIFICATION
        or judgment.relation != EvidenceRelation.REFUTE
    ):
        return judgment
    target = _norm_relation_text(claim_text)
    evidence = _norm_relation_text(evidence_text)
    if not target or target not in evidence or _NEGATED_THRESHOLD_RE.search(evidence):
        return judgment
    return judgment.model_copy(
        update={
            "relation": EvidenceRelation.SUPPORT,
            "evidence_role": EvidenceRole.DIRECT_SUPPORT,
            "neutral_reason": None,
            "override_reason": "POLARITY_GUARD_REFUTE_TO_SUPPORT",
            "reason": "POLARITY_GUARD: 引文与主张同向",
        }
    )


def _implicit_local_education_result(text: str) -> bool:
    value = str(text or "")
    return bool(_EDU_LOCAL_RESULT_RE.search(value) and not _NORMATIVE_TEXT_RE.search(value))


def _organization_entities(text: str) -> set[str]:
    return {value.strip() for value in _ORGANIZATION_RE.findall(str(text or "")) if value.strip()}


_METRICS = {
    "SHIPMENT": ("出货量", "出货", "shipment"),
    "INVENTORY": ("保有量", "存量", "installed base"),
    "SALES_VOLUME": ("销量", "销售量", "sales volume"),
    "MARKET_SIZE": ("市场规模", "market size"),
    "ENTERPRISE_COUNT": ("企业数量", "企业数", "公司数量"),
    "FINANCING": ("融资规模", "融资金额", "financing"),
    "PRICE": ("产品价格", "售价", "单价", "price"),
    "GROWTH": ("同比增长", "增长率", "增速", "growth rate"),
    "SHARE": ("市场份额", "企业份额", "出货量份额", "占比", "share"),
    "RECRUITMENT_PLAN": ("招聘计划", "计划招聘", "recruitment plan"),
    "ACTUAL_INTERN_COUNT": ("实际接收", "实习生人数", "intern count"),
    "SALARY": ("薪资", "工资", "salary"),
}


def _labels(text: str, mapping: dict[str, tuple[str, ...]]) -> list[str]:
    folded = f" {str(text or '').casefold()} "
    return [name for name, terms in mapping.items() if any(term.casefold() in folded for term in terms)]


def _years(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", str(text or ""))))


def _unit_kinds(text: str) -> list[str]:
    output: list[str] = []
    value = text or ""
    if re.search(r"\d[\d,.]*(?:\.\d+)?\s*(?:万|亿|千|百)?\s*(?:台|套|辆|架|艘|件)", value):
        output.append("COUNT_DEVICE")
    if re.search(r"\d[\d,.]*(?:\.\d+)?\s*(?:万|亿|千|百)?\s*(?:家|所)", value):
        output.append("COUNT_ENTITY")
    if re.search(r"\d[\d,.]*(?:\.\d+)?\s*(?:万|亿|千|百)?\s*人", value):
        output.append("COUNT_PERSON")
    if re.search(r"\d[\d,.]*(?:\.\d+)?\s*(?:万|亿|千|百)?\s*(?:个|座|只)", value):
        output.append("COUNT_GENERIC")
    if re.search(r"\d[\d,.]*(?:\.\d+)?\s*(?:万亿|亿|万)?(?:美元|人民币|元|欧元|日元|港元)", value):
        output.append("CURRENCY")
    if re.search(r"%|％|百分之", value):
        output.append("PERCENTAGE")
    return output


def _currency_kinds(text: str) -> list[str]:
    value = str(text or "")
    output: list[str] = []
    for name, pattern in (
        ("USD", r"美元|USD|US\$"),
        ("EUR", r"欧元|EUR|€"),
        ("JPY", r"日元|JPY|¥(?=\s*\d)"),
        ("HKD", r"港元|HKD|HK\$"),
        ("CNY", r"人民币|CNY|RMB|(?<!美)(?<!欧)(?<!日)(?<!港)元"),
    ):
        if re.search(pattern, value, re.I):
            output.append(name)
    return output


def extract_scope(text: str) -> dict[str, list[str]]:
    value = str(text or "")
    return {
        "years": _years(value),
        "regions": _labels(value, _REGIONS),
        "subjects": _labels(value, _SUBJECTS),
        "metrics": _labels(value, _METRICS),
        "unit_kinds": _unit_kinds(value),
        "currencies": _currency_kinds(value),
        "forecast_years": _years(value) if re.search(r"预测|预计|预期|forecast", value, re.I) else [],
        "statistical_scope": (
            ["ORGANIZATION"] if re.search(r"本校|我校|本单位|本企业", value)
            else ["PLATFORM"] if re.search(r"全平台|全行业|全国院校|所有院校", value)
            else []
        ),
    }


def check_scope_compatibility(target_text: str, evidence_text: str) -> ScopeCompatibility:
    target, evidence = extract_scope(target_text), extract_scope(evidence_text)
    reasons: list[str] = []
    if target["years"] and evidence["years"] and not set(target["years"]) & set(evidence["years"]):
        reasons.append("WRONG_TIME_SCOPE")
    if target["forecast_years"] and evidence["forecast_years"] and not set(target["forecast_years"]) & set(evidence["forecast_years"]):
        reasons.append("WRONG_FORECAST_YEAR")
    for field_name, reason in (
        ("regions", "WRONG_REGION_SCOPE"),
        ("subjects", "WRONG_SUBJECT_SCOPE"),
        ("metrics", "WRONG_METRIC_SCOPE"),
        ("unit_kinds", "INCOMPARABLE_UNIT"),
        ("currencies", "INCOMPARABLE_UNIT"),
        ("statistical_scope", "WRONG_STATISTICAL_SCOPE"),
    ):
        if target[field_name] and evidence[field_name] and not set(target[field_name]) & set(evidence[field_name]):
            reasons.append(reason)

    target_value = str(target_text or "")
    evidence_value = str(evidence_text or "")
    target_population_groups = {
        name
        for name, markers in _SPECIAL_POPULATION_GROUPS.items()
        if any(marker in target_value for marker in markers)
    }
    evidence_population_groups = {
        name
        for name, markers in _SPECIAL_POPULATION_GROUPS.items()
        if any(marker in evidence_value for marker in markers)
    }
    if (
        _GENERAL_POPULATION_RE.search(target_value)
        and evidence_population_groups
        and not target_population_groups
    ):
        reasons.append("WRONG_STATISTICAL_SCOPE")
    elif (
        target_population_groups
        and evidence_population_groups
        and not target_population_groups.intersection(evidence_population_groups)
    ):
        reasons.append("WRONG_STATISTICAL_SCOPE")

    # A rule published by another school can be useful background, but it
    # cannot establish that the current programme already permits or requires
    # the same action. National universally applicable normative text remains
    # eligible and is checked by the ordinary subject/slot rules.
    if (
        _LOCAL_PROGRAM_RULE_RE.search(target_value)
        and not _NATIONAL_NORMATIVE_SOURCE_RE.search(evidence_value)
    ):
        target_entities = _organization_entities(target_value)
        evidence_entities = _organization_entities(evidence_value)
        if evidence_entities and (
            not target_entities or not target_entities.intersection(evidence_entities)
        ):
            reasons.append("WRONG_SUBJECT_SCOPE")

    # Education-plan claims often omit “本校/本专业” because the current
    # document supplies that subject implicitly. A policy target or another
    # institution's achieved rate cannot establish the current plan's actual
    # achieved result.
    if _implicit_local_education_result(target_text):
        target_entities = _organization_entities(target_text)
        evidence_entities = _organization_entities(evidence_text)
        if _NORMATIVE_TEXT_RE.search(str(evidence_text or "")):
            reasons.append("WRONG_STATISTICAL_SCOPE")
        elif not target_entities and evidence_entities:
            reasons.append("WRONG_STATISTICAL_SCOPE")
        elif target_entities and not target_entities.issubset(evidence_entities):
            reasons.append("WRONG_SUBJECT_SCOPE")
    return ScopeCompatibility(
        compatible=not reasons,
        mismatch_reasons=list(dict.fromkeys(reasons)),
        target_scope=target,
        evidence_scope=evidence,
    )


def _neutral_reason(reasons: list[str]) -> NeutralReason:
    mapping = {
        "WRONG_TIME_SCOPE": NeutralReason.WRONG_YEAR,
        "WRONG_FORECAST_YEAR": NeutralReason.WRONG_YEAR,
        "WRONG_REGION_SCOPE": NeutralReason.WRONG_REGION,
        "WRONG_SUBJECT_SCOPE": NeutralReason.WRONG_ENTITY,
        "WRONG_METRIC_SCOPE": NeutralReason.WRONG_METRIC,
        "WRONG_STATISTICAL_SCOPE": NeutralReason.WRONG_STATISTICAL_SCOPE,
        "INCOMPARABLE_UNIT": NeutralReason.UNIT_MISMATCH,
    }
    return next((mapping[row] for row in reasons if row in mapping), NeutralReason.IRRELEVANT)


def _recommendation_requires_strict_scope(claim_text: str) -> bool:
    """Only enforce fact-style scope when the proposed action depends on it."""

    value = str(claim_text or "")
    return bool(
        re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", value)
        or re.search(
            r"\d+(?:\.\d+)?\s*(?:门|项|个|人|家|所|学分|课时|小时|%|％|倍)",
            value,
        )
        or re.search(
            r"(?:仅限|限定|必须在|截至|面向特定|仅适用于|按照.+(?:政策|标准|条文))",
            value,
        )
    )


def apply_claim_scope_guard(
    claim: object,
    candidate: EvidenceCandidate,
    judgment: ClaimJudgeResult,
) -> ClaimJudgeResult:
    claim_text = str(
        getattr(claim, "source_text_span", None)
        or getattr(claim, "qualifier", None)
        or getattr(claim, "subject", None)
        or ""
    )
    evidence_span = " ".join(value for value in judgment.quoted_spans if value).strip()
    evidence_context = " ".join(
        value
        for value in (
            candidate.title,
            evidence_span,
            candidate.content,
            candidate.source_ref.url or "",
        )
        if value
    ).strip()
    judgment = _repair_obvious_polarity(
        claim_text,
        evidence_context,
        judgment,
    )
    if (
        judgment.judgment_mode == JudgmentMode.RECOMMENDATION_RATIONALE
        and judgment.evidence_role == EvidenceRole.RATIONALE_SUPPORT
        and not _recommendation_requires_strict_scope(claim_text)
        and judgment.neutral_reason
        not in {
            NeutralReason.WRONG_ENTITY,
            NeutralReason.WRONG_METRIC,
            NeutralReason.WRONG_MARKET_SCOPE,
            NeutralReason.WRONG_STATISTICAL_SCOPE,
            NeutralReason.UNIT_MISMATCH,
        }
    ):
        # Recommendation rationale is not a fact identity check: evidence may
        # establish an industry trend, curriculum gap, necessity or expected
        # value without repeating the proposed institution/year/region.
        return judgment.model_copy(
            update={
                "scope_compatible": True,
                "scope_mismatch_reasons": [],
                "matched_claim_id": judgment.claim_id,
                "numeric_override_allowed": True,
            }
        )
    report = check_scope_compatibility(claim_text, evidence_context)
    explicit = {
        NeutralReason.WRONG_ENTITY: "WRONG_SUBJECT_SCOPE",
        NeutralReason.WRONG_YEAR: "WRONG_TIME_SCOPE",
        NeutralReason.WRONG_REGION: "WRONG_REGION_SCOPE",
        NeutralReason.WRONG_METRIC: "WRONG_METRIC_SCOPE",
        NeutralReason.WRONG_MARKET_SCOPE: "WRONG_REGION_SCOPE",
        NeutralReason.WRONG_STATISTICAL_SCOPE: "WRONG_STATISTICAL_SCOPE",
        NeutralReason.UNIT_MISMATCH: "INCOMPARABLE_UNIT",
    }.get(judgment.neutral_reason)
    if explicit and explicit not in report.mismatch_reasons:
        report.mismatch_reasons.append(explicit)
        report.compatible = False
    reasons = list(dict.fromkeys(report.mismatch_reasons))
    if report.compatible:
        return judgment.model_copy(update={
            "scope_compatible": True,
            "scope_mismatch_reasons": [],
            "matched_claim_id": judgment.claim_id,
            "numeric_override_allowed": True,
        })
    relation = judgment.relation
    if relation in {EvidenceRelation.SUPPORT, EvidenceRelation.REFUTE}:
        relation = EvidenceRelation.NEUTRAL
    return judgment.model_copy(update={
        "relation": relation,
        "confidence": 0.0 if relation == EvidenceRelation.NEUTRAL else min(judgment.confidence, 0.39),
        "directness": 0.0 if relation == EvidenceRelation.NEUTRAL else min(judgment.directness, 0.39),
        "quoted_spans": [] if relation == EvidenceRelation.NEUTRAL else judgment.quoted_spans,
        "scope_compatible": False,
        "scope_mismatch_reasons": reasons,
        "neutral_reason": _neutral_reason(reasons),
        "reason": "SCOPE_COMPATIBILITY_GUARD: " + ", ".join(reasons),
        "matched_claim_id": judgment.claim_id,
        "numeric_override_allowed": False,
    })


def apply_scope_guard(
    task: RetrievalTask,
    candidate: EvidenceCandidate,
    judgment: JudgeResult,
    *,
    atomic_claims: list | None = None,
) -> JudgeResult:
    """Backward-compatible candidate guard; V12 decisions use the claim API."""
    claims = atomic_claims or []
    target = (
        getattr(claims[0], "source_text_span", "")
        if len(claims) == 1 else task.target_text
    )
    report = check_scope_compatibility(target, candidate.content)
    if report.compatible:
        return judgment.model_copy(update={"scope_compatible": True, "scope_mismatch_reasons": []})
    relation = judgment.relation
    if relation in {EvidenceRelation.SUPPORT, EvidenceRelation.REFUTE}:
        relation = EvidenceRelation.NEUTRAL
    return judgment.model_copy(update={
        "relation": relation,
        "final_relation": relation,
        "confidence": 0.0 if relation == EvidenceRelation.NEUTRAL else min(judgment.confidence, 0.39),
        "directness": 0.0 if relation == EvidenceRelation.NEUTRAL else min(judgment.directness, 0.39),
        "quoted_spans": [] if relation == EvidenceRelation.NEUTRAL else judgment.quoted_spans,
        "neutral_reason": _neutral_reason(report.mismatch_reasons),
        "override_reason": "SCOPE_COMPATIBILITY_GUARD",
        "scope_compatible": False,
        "scope_mismatch_reasons": report.mismatch_reasons,
    })


__all__ = [
    "ScopeCompatibility", "apply_claim_scope_guard", "apply_scope_guard",
    "check_scope_compatibility", "extract_scope",
]
