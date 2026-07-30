"""Deterministic Claim Type classification for rewrite-policy routing."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from domain import ClaimType, VerificationRoute

__all__ = [
    "ClaimTypeDecision",
    "classify_claim_type",
    "select_verification_route",
]


class ClaimTypeDecision(BaseModel):
    item_id: str = ""
    hypothesis_id: str = ""
    paragraph_id: str = ""
    source_claim: str = ""
    claim_type: ClaimType = ClaimType.DESCRIPTIVE_CONTENT
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str = ""
    matched_signals: list[str] = Field(default_factory=list)
    context_excerpt: str = ""


_FORM_FIELD = (
    "审批栏", "签字栏", "上传要求", "会议纪要", "纪要上传", "附录表",
    "用于新增", "用于删减", "用于变更", "审批表",
)
_METADATA = (
    "专业代码", "专业名称", "适用年级", "专业负责人", "负责人", "审核：",
    "审 核", "编制单位", "发布日期", "版本号",
)
_INTERNAL_ARITHMETIC = (
    "合计", "总计", "占比", "小计", "加总", "总学分", "总学时",
    "学分合计", "学时合计", "周数合计", "总周数", "总教学计划周数",
    "理论学时", "实践学时",
)
_PROGRAM_CONFIGURATION = (
    "标准学制", "授予", "学士学位", "学分", "学时", "周数", "教学周",
    "学期安排", "课程设置", "必修", "选修", "岗位实习", "毕业设计",
)
_NORMATIVE = (
    "应当", "须", "要求", "引导", "遵守", "执行", "掌握", "具备", "达到",
    "培养", "不得", "必须", "全部执行", "硬性要求",
)
_EXTERNAL_COMPLIANCE = (
    "符合国家", "符合行业", "符合专业", "满足行业", "满足产业", "满足岗位",
    "匹配行业", "匹配岗位", "对接标准", "达到相关规范", "职业技能等级对应",
    "依据国家", "依据教育部", "根据国家", "根据教育部", "教育部发布",
    "国家职业教育专业目录", "职业教育专业目录", "最新版教学标准",
)
_CAUSAL = (
    "确保", "必然导致", "直接提升", "直接促进", "从而提升", "决定了",
)
_EMPIRICAL = (
    "已形成", "已建立", "已实现", "已完成", "已达到", "取得", "显著提升",
    "全面满足", "实际开出率", "实际完成率", "满意度提高",
)
_EXTERNAL_QUANTIFIED_RE = re.compile(
    r"(?:实际|完成率|达标率|满意度|开出率|就业率).{0,16}\d+(?:\.\d+)?%"
)
_EXTERNAL_RESOURCE_NUMBER_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:人|名|家|个|项|门|册|万册|万元|亿元|㎡|平方米|%|％)"
)
_EXTERNAL_RESOURCE_MARKERS = (
    "教师", "师资", "基地", "企业", "工作室", "实训室", "工位", "设备",
    "藏书", "资源库", "精品课程", "在线课", "平台课程", "教学团队",
    "高层次人才", "成果", "获奖", "就业率", "满意度", "开出率", "双师比例",
)
_EXTERNAL_COMPLIANCE_RE = re.compile(
    r"(?:符合|满足|匹配|对接|达到|依据|根据|遵循).{0,24}"
    r"(?:国家|教育部|政策|标准|规范|目录|行业|产业|岗位|职业|能力要求)"
)
_INTERNAL_RELATION_RE = re.compile(
    r"(?:理论|实践|分项|各学期|课堂教学).{0,30}(?:合计|总计|等于|占比|之和)"
)
_NORMATIVE_SHOULD_RE = re.compile(
    r"(?<![适响反相呼对回])应(?:当|做到|掌握|具备|达到|遵守|执行|完成|坚持|能够|具有|将)?"
)
_PROGRAM_VALUE_RE = re.compile(
    r"(?:第?[一二三四五六七八九十\d]+学期|\d+(?:\.\d+)?\s*(?:学分|学时|周))"
)
_STRONG_NORMATIVE_CONTEXT = (
    "硬性毕业门槛",
    "硬性要求",
    "强制要求",
    "毕业要求",
    "必须取得",
    "至少一项",
    "在校期间取得",
    "方可毕业",
    "方能毕业",
    "不可置换",
    "不得",
    "须取得",
    "应掌握",
    "应具备",
    "全部执行",
)
_METADATA_HEADINGS = (
    "专业名称及代码",
    "适用年级",
    "专业负责人",
    "审核",
    "版本信息",
)
_EXTERNAL_VERIFICATION_TYPES = {
    ClaimType.METADATA_FACT,
    ClaimType.EMPIRICAL_OUTCOME,
    ClaimType.EXTERNAL_COMPLIANCE,
    ClaimType.CAUSAL_CLAIM,
    ClaimType.EXTERNAL_QUANTIFIED_CLAIM,
}
_DOCUMENT_INTERNAL_TYPES = {
    ClaimType.INTERNAL_ARITHMETIC,
    ClaimType.INTERNAL_CONSISTENCY,
}


def select_verification_route(
    claim_type: ClaimType,
    *,
    relation: str = "",
) -> VerificationRoute:
    """Route only claims that genuinely require outside facts to AI Search.

    ``advance`` and ``expand`` describe how a proposed revision relates to the
    source paragraph; they do *not* prove that an external fact is needed.  The
    previous relation-based override sent ordinary descriptive, configuration
    and normative editing tasks to AI Search, producing a 76:4 external/internal
    split.  Verification is now determined by the claim itself.
    """

    del relation  # retained for protocol compatibility
    if claim_type in _EXTERNAL_VERIFICATION_TYPES:
        return VerificationRoute.EXTERNAL_SEARCH
    return VerificationRoute.DOCUMENT_INTERNAL


def _local_context(claim: str, paragraph_text: str, radius: int = 220) -> str:
    paragraph = paragraph_text or ""
    index = paragraph.find(claim) if claim else -1
    if index < 0:
        return paragraph[: radius * 2]
    start = max(0, index - radius)
    end = min(len(paragraph), index + len(claim) + radius)
    heading_lines = [
        line.strip()
        for line in paragraph[:index].splitlines()
        if line.lstrip().startswith("#")
    ][-2:]
    return "\n".join([*heading_lines, paragraph[start:end]]).strip()


def _has_computable_arithmetic(claim: str, paragraph: str) -> bool:
    if re.search(r"\d+(?:\.\d+)?\s*(?:学分|学时|周|个|家)?\s*[+＋]", paragraph):
        return True
    if "|" in paragraph and re.search(r"(?:合计|总计|总学分|总学时|总周数)", paragraph):
        numeric_rows = [
            line
            for line in paragraph.splitlines()
            if "|" in line
            and not re.search(r"\|\s*:?-{3,}", line)
            and re.search(r"\d+(?:\.\d+)?", line)
        ]
        if len(numeric_rows) >= 3:
            return True
    total_match = re.search(
        r"(?:合计|总计)\s*(\d+(?:\.\d+)?)\s*(个|家|学分|学时|周|个月)?",
        claim,
    )
    if total_match is not None:
        before = claim[: total_match.start()]
        parts = re.findall(
            r"(\d+(?:\.\d+)?)\s*(个|家|学分|学时|周|个月)",
            before,
        )
        count_units = {"个", "家"}
        total_unit = total_match.group(2) or ""
        compatible = [
            value
            for value, unit in parts
            if unit == total_unit or {unit, total_unit}.issubset(count_units)
        ]
        if len(compatible) >= 2:
            return True
    return bool(_INTERNAL_RELATION_RE.search(claim))


def _matches(text: str, signals: tuple[str, ...]) -> list[str]:
    return [signal for signal in signals if signal in text]


def _compact_length(text: str) -> int:
    return len(re.sub(r"\s+", "", text or ""))


def _field_like_claim(
    claim: str,
    signals: tuple[str, ...],
    *,
    max_length: int,
) -> list[str]:
    """Match administrative fields without classifying an entire prose section.

    A long curriculum paragraph may mention a professional name, code, reviewer
    or course setting incidentally.  Those tokens do not make the paragraph a
    metadata/configuration field.
    """

    matched = _matches(claim, signals)
    if not matched or _compact_length(claim) > max_length:
        return []
    sentence_count = len(
        [value for value in re.split(r"[。！？；\n]+", claim) if value.strip()]
    )
    return matched if sentence_count <= 2 else []


def classify_claim_type(
    source_claim: str,
    *,
    paragraph_text: str = "",
    hypothesis_text: str = "",
    heading_path: str = "",
    item_id: str = "",
    hypothesis_id: str = "",
    paragraph_id: str = "",
) -> ClaimTypeDecision:
    """Classify an exact claim with conservative, ordered deterministic rules."""

    claim = (source_claim or "").strip()
    local_context = _local_context(claim, paragraph_text)
    context = "\n".join(
        value
        for value in (heading_path, local_context, claim, hypothesis_text)
        if value
    )

    rules: list[tuple[ClaimType, list[str], str]] = []
    rules.append(
        (
            ClaimType.FORM_FIELD,
            _field_like_claim(claim, _FORM_FIELD, max_length=120),
            "命中审批、签字、上传或附录字段",
        )
    )
    rules.append(
        (
            ClaimType.METADATA_FACT,
            _field_like_claim(claim, _METADATA, max_length=100),
            "命中专业或文档元数据字段",
        )
    )
    arithmetic_signals = _matches(claim, _INTERNAL_ARITHMETIC)
    if arithmetic_signals and _has_computable_arithmetic(claim, paragraph_text):
        rules.append(
            (
                ClaimType.INTERNAL_ARITHMETIC,
                arithmetic_signals,
                "主张可由当前段落或表格内部计算",
            )
        )
    normative_context_signals = _matches(local_context, _STRONG_NORMATIVE_CONTEXT)
    if normative_context_signals:
        rules.append(
            (
                ClaimType.NORMATIVE_REQUIREMENT,
                normative_context_signals,
                "目标位于毕业门槛、强制要求或制度执行语境",
            )
        )
    # Metadata context is derived from the heading only.  Looking for words
    # such as “审核” in the whole paragraph/hypothesis caused ordinary
    # curriculum rules and certificate claims to be misclassified as metadata.
    heading_context = "\n".join(
        [
            heading_path,
            *[
                line.strip()
                for line in paragraph_text.splitlines()
                if line.lstrip().startswith("#")
            ][-2:],
        ]
    )
    metadata_context_signals = _matches(heading_context, _METADATA_HEADINGS)
    metadata_value_like = bool(
        _field_like_claim(claim, _METADATA, max_length=100)
        or re.fullmatch(
            r"(?:[\u4e00-\u9fffA-Za-z（）()·\s]{2,30}\s*)?"
            r"(?:\d{4,6}|[A-Za-z]{1,8}\d{2,8})",
            claim,
        )
    )
    if (
        metadata_context_signals
        and metadata_value_like
        and len(re.sub(r"\s+", "", claim)) <= 40
    ):
        rules.append(
            (
                ClaimType.METADATA_FACT,
                metadata_context_signals,
                "目标位于专业名称、代码、适用年级或负责人元数据语境",
            )
        )
    rules.append(
        (
            ClaimType.EXTERNAL_QUANTIFIED_CLAIM,
            list(
                dict.fromkeys(
                    [
                        *(
                            [_EXTERNAL_QUANTIFIED_RE.search(claim).group(0)]
                            if _EXTERNAL_QUANTIFIED_RE.search(claim)
                            else []
                        ),
                        *(
                            [_EXTERNAL_RESOURCE_NUMBER_RE.search(claim).group(0)]
                            if (
                                _EXTERNAL_RESOURCE_NUMBER_RE.search(claim)
                                and any(
                                    marker in claim
                                    for marker in _EXTERNAL_RESOURCE_MARKERS
                                )
                            )
                            else []
                        ),
                    ]
                )
            ),
            "命中需要实际执行记录验证的外部量化结果",
        )
    )
    rules.append(
        (
            ClaimType.EXTERNAL_COMPLIANCE,
            list(
                dict.fromkeys(
                    [
                        *_matches(claim, _EXTERNAL_COMPLIANCE),
                        *(
                            [_EXTERNAL_COMPLIANCE_RE.search(claim).group(0)]
                            if _EXTERNAL_COMPLIANCE_RE.search(claim)
                            else []
                        ),
                    ]
                )
            ),
            "命中与外部政策、标准或岗位要求的匹配结论",
        )
    )
    rules.append(
        (
            ClaimType.CAUSAL_CLAIM,
            _matches(claim, _CAUSAL),
            "命中强因果或结果保证表达",
        )
    )
    rules.append(
        (
            ClaimType.EMPIRICAL_OUTCOME,
            _matches(claim, _EMPIRICAL),
            "命中已经发生或取得的经验性成效",
        )
    )
    program_signals = _field_like_claim(
        claim,
        _PROGRAM_CONFIGURATION,
        max_length=180,
    )
    program_value = _PROGRAM_VALUE_RE.search(claim)
    if program_value:
        program_signals.append(program_value.group(0))
    rules.append(
        (
            ClaimType.PROGRAM_CONFIGURATION,
            list(dict.fromkeys(program_signals)),
            "命中培养方案自身的学制、学位、学分、学时或课程配置",
        )
    )
    normative_signals = _matches(claim, _NORMATIVE)
    normative_should = _NORMATIVE_SHOULD_RE.search(claim)
    if normative_should:
        normative_signals.append(normative_should.group(0))
    rules.append(
        (
            ClaimType.NORMATIVE_REQUIREMENT,
            list(dict.fromkeys(normative_signals)),
            "命中应、须、要求、执行、掌握等规范性模态",
        )
    )

    for claim_type, signals, rationale in rules:
        if signals:
            return ClaimTypeDecision(
                item_id=item_id,
                hypothesis_id=hypothesis_id,
                paragraph_id=paragraph_id,
                source_claim=claim,
                claim_type=claim_type,
                confidence=0.96,
                rationale=rationale,
                matched_signals=list(dict.fromkeys(signals)),
                context_excerpt=local_context[:500],
            )
    return ClaimTypeDecision(
        item_id=item_id,
        hypothesis_id=hypothesis_id,
        paragraph_id=paragraph_id,
        source_claim=claim,
        claim_type=ClaimType.DESCRIPTIVE_CONTENT,
        confidence=0.55,
        rationale="未命中高置信规则，保守归为描述性内容",
        context_excerpt=local_context[:500],
    )
