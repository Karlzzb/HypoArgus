"""六角度可证伪假说生成器（移植自 HypoArgus-Writer ``framework_orchestrator.py``）。

prompt 文本、六角度枚举、``_ANGLE_GUIDE``、结构卫生 parse（缺 text/refute_condition、
非法 angle、``evidence_retrievable≠true`` 丢弃）全部逐字移植参考实现，保证原型量的
「可证伪假说产出率」与未来 P1 端口同源、可比。``web_query`` 合法性（≤120 字、不是假说
表述本身、落点为具体实体+口径+数值+年份）做机器可判的代理量：非空、≤120、≠text、
含数字/年份——真值仍需人审，但代理量足够判「模型有没有按约束产出」。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .llm_json import JSON_ONLY_RULE, invoke_json

HYPOTHESIS_ANGLES: tuple[str, ...] = (
    "假设",
    "失效模式",
    "边界条件",
    "竞争解释",
    "预言",
    "反事实",
)

_ANGLE_GUIDE = (
    "六角度含义：\n"
    "- 假设：论点成立必须预先为真的前提信念，每条都是可能为假的承重信念；\n"
    "- 失效模式：论点在实践中可能出错或适得其反的具体方式；\n"
    "- 边界条件：论点在何地、何时、对谁成立与失效，偏向边缘情形；\n"
    "- 竞争解释：能解释同样现象的对立主张，论点存在竞争者；\n"
    "- 预言：论点为真时必然出现的可观察、可核查的后果；\n"
    "- 反事实：若论点为假，世界会呈现的样子。"
)

_DIGIT_RE = re.compile(r"\d")
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_NUMERIC_WITH_UNIT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|个|家|项|门|学分|学时|周|万|亿|元|吨|人|分)")
_WEB_QUERY_MAX = 120


@dataclass(frozen=True)
class ParsedHypothesis:
    """结构卫生 parse 后的假说五元组（+ 原始 evidence_retrievable 标志）。"""

    text: str
    refute_condition: str
    angle: str
    grounding_result_ids: list[str] = field(default_factory=list)
    web_query: str = ""
    evidence_retrievable: bool = True


@dataclass(frozen=True)
class FalsifiabilityCheck:
    """单条假说的可证伪性代理量（机器可判部分）。"""

    refute_condition_nonempty: bool
    angle_legal: bool
    web_query_present: bool
    web_query_within_120: bool
    web_query_not_self: bool
    web_query_has_entity_or_metric: bool  # 含年份 或 数值+单位（具体实体+口径+数值+年份的代理）

    @property
    def is_falsifiable(self) -> bool:
        """通过结构卫生即视为可证伪（refute_condition 非空 + angle 合法）。

        web_query 各项作为产出质量代理量单独报，不参与「可证伪」硬判——
        与 PRD「假说不做质量过滤只做结构卫生」一致。
        """
        return self.refute_condition_nonempty and self.angle_legal

    @property
    def web_query_well_formed(self) -> bool:
        return (
            self.web_query_present
            and self.web_query_within_120
            and self.web_query_not_self
            and self.web_query_has_entity_or_metric
        )

    @property
    def is_falsifiable_with_webquery(self) -> bool:
        """#13 把 web_query 合规也计入「可证伪假说」口径——

        结构卫生（refute_condition + angle）AND web_query 合规。供与「只结构卫生」
        口径（``is_falsifiable``）并列报，让 keystone 决策看到两条口径的差。
        """
        return self.is_falsifiable and self.web_query_well_formed


@dataclass
class HypothesisMetrics:
    """一段的假说产出度量。"""

    raw_count: int = 0  # LLM 原始返回条数
    parsed_count: int = 0  # 过结构卫生后条数
    falsifiable_count: int = 0  # refute_condition 非空 + angle 合法（== parsed_count）
    falsifiable_with_webquery_count: int = 0  # 结构卫生 AND web_query 合规（#13 口径）
    web_query_well_formed_count: int = 0
    max_count: int = 0

    @property
    def yield_rate(self) -> float:
        """可证伪假说产出率（结构卫生口径）= parsed / max_count。"""
        return (self.parsed_count / self.max_count) if self.max_count else 0.0

    @property
    def yield_rate_with_webquery(self) -> float:
        """可证伪假说产出率（#13 口径，含 web_query 合规）= falsifiable_wq / max_count。"""
        return (self.falsifiable_with_webquery_count / self.max_count) if self.max_count else 0.0

    @property
    def web_query_rate(self) -> float:
        return (self.web_query_well_formed_count / self.parsed_count) if self.parsed_count else 0.0


def six_angle_system(max_count: int) -> str:
    """六角度假说生成 system prompt（逐字移植参考实现）。"""
    return (
        "你是假说生成器。针对章节语境下的单个论点，从六角度发散生成可证伪的假说："
        "假设、失效模式、边界条件、竞争解释、预言、反事实。\n"
        + _ANGLE_GUIDE
        + "\n硬性要求：每条假说必须可证伪并声明具体证伪条件——"
        "没有失效条件的命题是观点而非假说，必须锐化或舍弃；"
        "全组做差异去重，每条与其余各条在主张上不同，而非措辞不同；"
        "逐条自评证据可检索性：公开网络或文献能否检索到支撑或反驳该假说的证据。"
        f"数量不超过 {max_count} 条。"
        "若用户消息列出了「数据事实锚点」（前置数据画像预取结果，形如 [id] 描述），"
        "假说凡能锚定其中一条前置数据的，在 grounding_result_ids 中列出其 [id]；"
        "锚定不到任何前置数据的假说 grounding_result_ids 留空数组。不得引用未列出的 id。"
        "同时为每条假说给出 web_query：一条可直接上网检索的具体事实查询串，"
        "落点为具体实体加口径 / 数值 / 年份（如「武汉市 2024 年新能源汽车产量」），"
        "不超过 120 字，不是假说表述本身；假说为抽象、条件或反事实命题"
        "（网上无直接事实可检索）时给空串。"
        "输出 JSON 数组，逐条一项，形如："
        '[{"text": "假说表述", "refute_condition": "证伪条件", '
        '"angle": "六角度之一", "evidence_retrievable": true|false, '
        '"grounding_result_ids": ["锚点 id", ...], '
        '"web_query": "具体事实查询串或空串"}, ...]。' + JSON_ONLY_RULE
    )


def six_angle_user_prompt(
    point_text: str,
    *,
    genre: str = "人才培养方案",
    major: str = "",
    region: str = "",
    year: int | None = None,
    data_anchor_section: str = "",
) -> str:
    """六角度假说生成 user prompt。注入 program_context 作章节语境，无 DB 锚点时省略。"""
    lines: list[str] = []
    if data_anchor_section:
        lines.append(data_anchor_section)
    lines.append(f"文章品类：{genre or '（未识别）'}")
    if major:
        lines.append(f"专业：{major}")
    if region:
        lines.append(f"地区：{region}")
    if year is not None:
        lines.append(f"年份：{year}")
    lines.append("")
    lines.append(f"待发散的论点：{point_text}")
    return "\n".join(lines)


def _resolve_six_angle(item: dict[str, Any]) -> str | None:
    """六角度生成器：angle 字段必须命中 HYPOTHESIS_ANGLES，否则丢弃。"""
    angle = item.get("angle")
    if isinstance(angle, str) and angle.strip() in HYPOTHESIS_ANGLES:
        return angle.strip()
    return None


def parse_hypotheses(
    payload: list[Any],
    *,
    max_count: int,
    valid_grounding_ids: frozenset[str] = frozenset(),
) -> list[ParsedHypothesis]:
    """结构卫生 parse（移植参考实现 ``_parse_hypotheses``）。

    丢弃：非 dict；text 缺失/非字符串/空白；refute_condition 缺失/非字符串/空白；
    ``evidence_retrievable is not True``；angle 非法。grounding_result_ids 只保留真实
    存在于 valid_grounding_ids 的 id（滤幻觉）。web_query 缺省空串，不因缺 web_query 丢弃。
    """
    hypotheses: list[ParsedHypothesis] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        refute_condition = item.get("refute_condition")
        if not (isinstance(text, str) and text.strip()):
            continue
        if not (isinstance(refute_condition, str) and refute_condition.strip()):
            continue
        if item.get("evidence_retrievable") is not True:
            continue
        angle = _resolve_six_angle(item)
        if angle is None:
            continue
        raw_ids = item.get("grounding_result_ids")
        grounding_ids: list[str] = []
        if isinstance(raw_ids, list):
            for rid in raw_ids:
                if isinstance(rid, str) and rid in valid_grounding_ids:
                    grounding_ids.append(rid)
        raw_web_query = item.get("web_query")
        web_query = raw_web_query.strip() if isinstance(raw_web_query, str) else ""
        hypotheses.append(
            ParsedHypothesis(
                text=text.strip(),
                refute_condition=refute_condition.strip(),
                angle=angle,
                grounding_result_ids=grounding_ids,
                web_query=web_query,
                evidence_retrievable=True,
            )
        )
    return hypotheses[:max_count]


def check_falsifiability(h: ParsedHypothesis) -> FalsifiabilityCheck:
    """机器可判的可证伪性代理量。

    ``web_query_has_entity_or_metric``：含年份 OR 数值+单位（口径/数值/年份的代理），
    比单「含数字」严——「同一句」无年份无数值+单位则不算。
    """
    from .util import normalize as _norm

    wq = h.web_query
    text_norm = _norm(h.text)
    wq_norm = _norm(wq)
    has_entity_or_metric = bool(
        _YEAR_RE.search(wq) or _NUMERIC_WITH_UNIT_RE.search(wq)
    )
    return FalsifiabilityCheck(
        refute_condition_nonempty=bool(h.refute_condition.strip()),
        angle_legal=h.angle in HYPOTHESIS_ANGLES,
        web_query_present=bool(wq.strip()),
        web_query_within_120=len(wq) <= _WEB_QUERY_MAX,
        web_query_not_self=bool(wq_norm) and wq_norm != text_norm,
        web_query_has_entity_or_metric=has_entity_or_metric,
    )


def measure_hypotheses(parsed: list[ParsedHypothesis], *, max_count: int) -> HypothesisMetrics:
    """聚合一段的假说度量。"""
    metrics = HypothesisMetrics(max_count=max_count)
    metrics.raw_count = len(parsed)  # 注：raw 已在 parse 截断，等同 parsed
    metrics.parsed_count = len(parsed)
    for h in parsed:
        chk = check_falsifiability(h)
        if chk.is_falsifiable:
            metrics.falsifiable_count += 1
        if chk.is_falsifiable_with_webquery:
            metrics.falsifiable_with_webquery_count += 1
        if chk.web_query_well_formed:
            metrics.web_query_well_formed_count += 1
    return metrics


def generate_six_angle(
    chat,
    *,
    point_text: str,
    max_count: int = 6,
    genre: str = "人才培养方案",
    major: str = "",
    region: str = "",
    year: int | None = None,
    data_anchor_section: str = "",
    valid_grounding_ids: frozenset[str] = frozenset(),
) -> list[ParsedHypothesis]:
    """真调 LLM 跑六角度生成 → 结构卫生 parse。``chat`` 是（可已 bind thinking 的）BaseChatModel。"""
    payload = invoke_json(
        chat,
        step="论点假说生成",
        system=six_angle_system(max_count),
        user=six_angle_user_prompt(
            point_text,
            genre=genre,
            major=major,
            region=region,
            year=year,
            data_anchor_section=data_anchor_section,
        ),
        expect=list,
        item_key="text",
    )
    return parse_hypotheses(payload, max_count=max_count, valid_grounding_ids=valid_grounding_ids)
