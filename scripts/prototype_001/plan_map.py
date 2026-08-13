"""plan 调用：产出 ``rewrite_map`` 并照 map 正向校验合法性（不变量① + 引用绑定 + delta⊆snippet）。

map 条 schema（决策级形状，见 PRD #12）::

    {
      "original_span":   "<被改的原句/原 span>",
      "defect":          "<该原句的缺陷陈述，非动作描述>",
      "action":          "<对该 span 的修订动作意图>",
      "evidence_kind":   "external_citation | internal_arithmetic",
      "bound_evidence_id": "<allowed_citation_ids 内的 source_id；
                             internal_arithmetic 时为 none>",
      "delta_fact":      "<相对原文的新增量；external 须 ⊆ 该 evidence 的 snippet；
                          internal 须 == 计算器重算值>",
      "new_phrasing":    "<替换该 span 的新措辞，含 [[bound_evidence_id]] 标记
                          （internal 无标记）>"
    }

合法性判据（机器可判）：
- 6 字段 + evidence_kind 齐全非空（bound_evidence_id 对 internal_arithmetic 可为 ``none``）。
- external_citation：bound_evidence_id ∈ allowed_citation_ids；delta_fact ⊆ snippet；
  new_phrasing 含 ``[[bound_evidence_id]]`` 标记，且无其他 id 角标。
- internal_arithmetic：bound_evidence_id == ``none``；delta_fact == 重算值（由本模块对账）；
  new_phrasing 无 ``[[...]]`` 标记。
- 不变量①：未在 map 里出现的原句必须在 new_paragraph_text 中逐字保留。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .llm_json import JSON_ONLY_RULE, invoke_json
from .util import normalize as _norm

EVIDENCE_KINDS = ("external_citation", "internal_arithmetic")
_CITATION_MARKER_RE = re.compile(r"\[\[([^\[\]]+?)\]\]")
_SENTENCE_SPLIT_RE = re.compile(r"[。；！？\n]")


@dataclass(frozen=True)
class RewriteMapEntry:
    """一条 rewrite_map 条目（解析自 LLM JSON）。"""

    original_span: str
    defect: str
    action: str
    evidence_kind: str
    bound_evidence_id: str
    delta_fact: str
    new_phrasing: str

    @property
    def is_internal_arithmetic(self) -> bool:
        return self.evidence_kind == "internal_arithmetic"


@dataclass(frozen=True)
class MapEntryLegality:
    """单条 map 合法性裁决。"""

    legal: bool
    reasons: list[str] = field(default_factory=list)

    def with_reason(self, reason: str) -> MapEntryLegality:
        return MapEntryLegality(legal=False, reasons=[*self.reasons, reason])


@dataclass
class MapMetrics:
    """一段的 map 度量。"""

    entry_count: int = 0
    legal_entry_count: int = 0
    invariant1_violations: int = 0  # 未在 map 的原句未逐字保留的句数
    invariant1_checked_sentences: int = 0
    honest_empty: bool = False  # plan 返回空 map（honest no-op → KEEP）

    @property
    def legal_entry_rate(self) -> float:
        return (self.legal_entry_count / self.entry_count) if self.entry_count else 0.0


def plan_system() -> str:
    """plan 调用 system prompt（照 PRD map schema + 不变量① + 逃逸阀）。"""
    return (
        "你是公文修订 plan 子智能体。读入一段原文与可引证据池，产出一张逐句的 rewrite_map"
        "（被改原句 → 缺陷 → 动作 → 绑定证据 → 增量事实 → 新措辞），并按 map 出改写后的整段散文。\n"
        "铁律：\n"
        "1. 每条 map 条的 original_span 必须是原文中逐字出现的原句片段（不得改写、不得凭空）。\n"
        "2. 每条必须可证可查：external_citation 条的 bound_evidence_id 必须从证据池里选一个真实 source_id，"
        "且 delta_fact 必须是该证据 snippet 中真实出现的事实增量（delta_fact ⊆ snippet），"
        "new_phrasing 中以 [[bound_evidence_id]] 角标标出引用位置。\n"
        "3. internal_arithmetic 条仅在原文有内部算术错误（学分/学时/占比合计对不上）时产出，"
        "bound_evidence_id 填 none，delta_fact 填文内重算的正确数值，new_phrasing 不带角标。\n"
        "4. defect 必须陈述原句的缺陷（如「未给出处」「把规范要求写成已达成」「长句嵌套三层」），"
        "不是动作描述；action 才是修订动作意图。\n"
        "5. 不变量①：未出现在任何 map 条 original_span 里的原句，必须在改写后散文中逐字保留"
        "（输出 = 原文 + 一组命中的 span 替换，diff 语义）。\n"
        "6. 逃逸阀：若没有任何证据支撑的安全修订动作，返回空 rewrite_map 且 new_paragraph_text 等于原文逐字"
        "（honest no-op，绝不编造、绝不做同义替换凑数）。\n"
        "输出 JSON 对象，形如："
        '{"rewrite_map": ['
        '{"original_span":"...","defect":"...","action":"...",'
        '"evidence_kind":"external_citation|internal_arithmetic",'
        '"bound_evidence_id":"source_id 或 none","delta_fact":"...","new_phrasing":"..."}'
        "], \"new_paragraph_text\": \"...\"}。" + JSON_ONLY_RULE
    )


def plan_user_prompt(
    original_content: str,
    evidence_pool: list[dict],  # [{source_id, title, snippet, origin}]
    *,
    major: str = "",
    region: str = "",
    year: int | None = None,
    paragraph_summary: str = "",
) -> str:
    """plan 调用 user prompt：原文 + 证据池 + 身份。"""
    lines: list[str] = []
    if paragraph_summary:
        lines.append(f"段落摘要：{paragraph_summary}")
    if major:
        lines.append(f"专业：{major}")
    if region:
        lines.append(f"地区：{region}")
    if year is not None:
        lines.append(f"年份：{year}")
    lines.append("")
    lines.append("【原文段落】")
    lines.append(original_content)
    lines.append("")
    if evidence_pool:
        lines.append("【可引证据池】（source_id | title | snippet）")
        for ev in evidence_pool:
            lines.append(
                f"- [source_id={ev.get('source_id','')}] {ev.get('title','')}\n"
                f"  snippet: {ev.get('snippet','')}"
            )
    else:
        lines.append("【可引证据池】（空——无外部证据；若有内部算术错误仍可产 internal_arithmetic 条，否则返回空 map）")
    lines.append("")
    lines.append("请按 system 铁律产出 rewrite_map 与 new_paragraph_text。")
    return "\n".join(lines)


def parse_map(payload: Any) -> tuple[list[RewriteMapEntry], str]:
    """解析 LLM JSON 对象 → (map 条列表, new_paragraph_text)。"""
    if not isinstance(payload, dict):
        return [], ""
    raw_entries = payload.get("rewrite_map")
    new_text = payload.get("new_paragraph_text")
    if not isinstance(new_text, str):
        new_text = ""
    entries: list[RewriteMapEntry] = []
    if isinstance(raw_entries, list):
        for item in raw_entries:
            if not isinstance(item, dict):
                continue
            entries.append(
                RewriteMapEntry(
                    original_span=_s(item.get("original_span")),
                    defect=_s(item.get("defect")),
                    action=_s(item.get("action")),
                    evidence_kind=_s(item.get("evidence_kind")),
                    bound_evidence_id=_s(item.get("bound_evidence_id")),
                    delta_fact=_s(item.get("delta_fact")),
                    new_phrasing=_s(item.get("new_phrasing")),
                )
            )
    return entries, new_text


def _s(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def check_entry_legality(
    entry: RewriteMapEntry,
    *,
    allowed_citation_ids: set[str],
    snippet_by_id: dict[str, str],
    paragraph_text: str = "",
) -> MapEntryLegality:
    """单条 map 合法性裁决。

    external_citation：bound ∈ 池、delta ⊆ snippet、new_phrasing 的角标**全部**等于
    bound_evidence_id（PRD Q5：每个 [[id]] 标记 = 该条 bound_evidence_id）。
    internal_arithmetic：bound==none、无角标、且**重跑计算器**对账 delta == 重算值
    （PRD Q9：validator 重跑计算器校验 map 声称值 == 重算值）；原文无算术错误或算不动
    → 该条非法（LLM 不应凭空产 internal_arithmetic 条）。
    """
    result = MapEntryLegality(legal=True)

    # 1. 字段齐全
    for name in ("original_span", "defect", "action", "delta_fact", "new_phrasing"):
        if not getattr(entry, name):
            result = result.with_reason(f"字段 {name} 空")
    if entry.evidence_kind not in EVIDENCE_KINDS:
        result = result.with_reason(f"evidence_kind 非法：{entry.evidence_kind!r}")
        return result  # kind 非法无法分支判，直接返
    if not entry.bound_evidence_id:
        result = result.with_reason("bound_evidence_id 空")
        return result

    # 2. defect 是缺陷非动作
    if entry.defect and entry.action and _norm(entry.defect) == _norm(entry.action):
        result = result.with_reason("defect 与 action 相同（defect 应陈述缺陷非动作）")

    markers = _CITATION_MARKER_RE.findall(entry.new_phrasing)

    if entry.is_internal_arithmetic:
        # 3a. internal_arithmetic 分支
        if entry.bound_evidence_id != "none":
            result = result.with_reason("internal_arithmetic 的 bound_evidence_id 应为 none")
        if markers:
            result = result.with_reason("internal_arithmetic 的 new_phrasing 不应含 [[...]] 角标")
        # 重跑计算器对账（PRD Q9）。原文无算术错误 / 算不动 → 条非法。
        recompute_ok, recompute_reason = _recompute_internal_claim(entry, paragraph_text)
        if not recompute_ok:
            result = result.with_reason(f"重跑计算器对账失败：{recompute_reason}")
    else:
        # 3b. external_citation 分支
        if entry.bound_evidence_id not in allowed_citation_ids:
            result = result.with_reason(
                f"bound_evidence_id 不在证据池：{entry.bound_evidence_id}"
            )
        else:
            snippet = snippet_by_id.get(entry.bound_evidence_id, "")
            if not _delta_in_snippet(entry.delta_fact, snippet):
                result = result.with_reason("delta_fact 不 ⊆ snippet")
        # PRD Q5：角标 = 该条 bound_evidence_id。须出现且**不得有**其它 id 角标。
        if entry.bound_evidence_id not in markers:
            result = result.with_reason(
                f"new_phrasing 未含 [[{entry.bound_evidence_id}]] 角标"
            )
        extra_markers = [m for m in markers if m != entry.bound_evidence_id]
        if extra_markers:
            result = result.with_reason(
                f"new_phrasing 含非该条 bound 的角标：{extra_markers}"
            )
    return result


def _recompute_internal_claim(
    entry: RewriteMapEntry, paragraph_text: str
) -> tuple[bool, str]:
    """重跑计算器对账 internal_arithmetic 条：delta 的数值 == 重算 expected_value。

    原文必须真有算术错误（INCONSISTENT）且重算值与 delta_fact 中的数值一致；
    CONSISTENT（无错）/ UNCOMPUTABLE（算不动）→ 条非法（LLM 不该凭空产算术条）。
    """
    delta_num = _extract_number(entry.delta_fact)
    if delta_num is None:
        return False, f"delta_fact 无可对账数值：{entry.delta_fact!r}"
    if not paragraph_text:
        paragraph_text = entry.original_span
    # 局部导入避免在纯 checker 单测里强依赖生产包（arithmetic_map 已 import）。
    from agents.verification.internal_calculator import calculate_internal_claim

    result = calculate_internal_claim("recheck", entry.original_span, paragraph_text)
    if result.status != "INCONSISTENT":
        return False, f"原文非 INCONSISTENT（{result.status}），无算术错误可改"
    if result.expected_value is None:
        return False, "计算器未给出 expected_value"
    if abs(float(result.expected_value) - delta_num) > 0.05:
        return (
            False,
            f"delta={delta_num} ≠ 重算 expected={result.expected_value}",
        )
    return True, ""


def _extract_number(text: str) -> float | None:
    """从 delta_fact 抽首个数值（学分/占比等带单位的也能抽）。"""
    import re

    match = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return float(match.group(0)) if match else None


def _delta_in_snippet(delta_fact: str, snippet: str) -> bool:
    """delta_fact ⊆ snippet：先试规范化子串（严格），再退到有意义 token 子集。

    token 子集用 ≥2 字符的连续字母数字段或 ≥2 字 CJK 段（而非单字符），避免
    「25%」对任意含 2/5 的 snippet 蒙混过关。
    """
    if not delta_fact:
        return False
    delta_norm = _norm(delta_fact)
    snippet_norm = _norm(snippet)
    if not snippet_norm:
        return False
    if delta_norm in snippet_norm:
        return True
    delta_tokens = [t for t in _meaningful_tokens(delta_fact) if t]
    snippet_tokens = set(_meaningful_tokens(snippet))
    if not delta_tokens:
        return False
    return all(tok in snippet_tokens for tok in delta_tokens)


def _meaningful_tokens(text: str) -> list[str]:
    """切出有意义的 token：连续字母数字段（≥2）或 CJK 双字滑窗。

    单字符 token 会让子集判定过松（任何含该字的 snippet 都过），故 CJK 走双字滑窗、
    字母数字走 ≥2 连续段。
    """
    import re

    tokens: list[str] = []
    norm = _norm(text)
    for match in re.finditer(r"[a-z0-9]{2,}", norm):
        tokens.append(match.group(0))
    # CJK 双字滑窗（norm 后非字母数字段）。
    cjk = re.sub(r"[a-z0-9]+", "", norm)
    for i in range(0, max(0, len(cjk) - 1)):
        tokens.append(cjk[i : i + 2])
    if not tokens and cjk:
        tokens.append(cjk)  # 极短回退
    return tokens


def _split_sentences(text: str) -> list[str]:
    """按 。；！？\\n 切句，去空白，丢弃空句。"""
    parts = _SENTENCE_SPLIT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def _span_covers_sentence(sentence: str, entries: list[RewriteMapEntry]) -> bool:
    """该原句是否被某条 map 的 original_span 覆盖。

    判定方向：span 是原文的逐字子串，故「span ⊆ sentence」即该 span 改的是本句
    （`span_norm in s_norm`）。反向 `s_norm in span_norm` 仅在 span 足够长（≥4 字）
    时采信，避免短 span 把无关原句误判为已覆盖、漏掉不变量①违 规。span==sentence 也算覆盖。
    """
    s_norm = _norm(sentence)
    if not s_norm:
        return False
    for entry in entries:
        span_norm = _norm(entry.original_span)
        if not span_norm:
            continue
        if span_norm == s_norm or span_norm in s_norm:
            return True
        # span 比 sentence 长：只在 span 本身有相当长度时采信，防 1-2 字 span 误覆盖。
        if len(span_norm) >= 4 and s_norm in span_norm:
            return True
    return False


def invariant1_violations(
    original_content: str,
    entries: list[RewriteMapEntry],
    new_paragraph_text: str,
) -> list[str]:
    """不变量①：未在 map 的原句必须在 new_paragraph_text 中逐字保留。返回违规原句列表。"""
    new_norm = _norm(new_paragraph_text)
    violations: list[str] = []
    for sentence in _split_sentences(original_content):
        if _span_covers_sentence(sentence, entries):
            continue  # 被某条 span 覆盖 → 允许改
        if _norm(sentence) not in new_norm:
            violations.append(sentence)
    return violations


def measure_map(
    entries: list[RewriteMapEntry],
    *,
    allowed_citation_ids: set[str],
    snippet_by_id: dict[str, str],
    original_content: str,
    new_paragraph_text: str,
) -> MapMetrics:
    """聚合一段的 map 度量：合法条率 + 不变量① 违规数。

    空 map（honest no-op → KEEP）也要查不变量①：new_paragraph_text 必须保留全部
    原句逐字，否则记违规（与有 map 条时同一裁决）。
    """
    metrics = MapMetrics()
    metrics.entry_count = len(entries)
    if not entries:
        metrics.honest_empty = True
    for entry in entries:
        legality = check_entry_legality(
            entry,
            allowed_citation_ids=allowed_citation_ids,
            snippet_by_id=snippet_by_id,
            paragraph_text=original_content,
        )
        if legality.legal:
            metrics.legal_entry_count += 1
    sentences = _split_sentences(original_content)
    metrics.invariant1_checked_sentences = len(sentences)
    violations = invariant1_violations(original_content, entries, new_paragraph_text)
    metrics.invariant1_violations = len(violations)
    return metrics


def generate_plan(
    chat,
    *,
    original_content: str,
    evidence_pool: list[dict],
    major: str = "",
    region: str = "",
    year: int | None = None,
    paragraph_summary: str = "",
) -> tuple[list[RewriteMapEntry], str]:
    """真调 LLM 跑 plan → (map 条列表, new_paragraph_text)。"""
    payload = invoke_json(
        chat,
        step="rewrite_map 生成",
        system=plan_system(),
        user=plan_user_prompt(
            original_content,
            evidence_pool,
            major=major,
            region=region,
            year=year,
            paragraph_summary=paragraph_summary,
        ),
        expect=dict,
    )
    return parse_map(payload)
