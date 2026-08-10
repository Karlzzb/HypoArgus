"""内部算术 map 条生成器（#2 侧量）。

复用现有确定性计算器 ``agents.verification.internal_calculator.calculate_internal_claim``：
对原文中含算术约束的段（学分/学时/占比/合计）重算，INCONSISTENT 时直产一条
``evidence_kind=internal_arithmetic`` 的 map 条（``bound_evidence_id=none``，
``delta_fact=<重算正确值>``），不进 LLM plan 调用——计算器就是 plan。

「稳定性」= 确定性：同输入两次跑结果一致；并量「检出率 / 可算率 / 可产 map 条率」。
validator 侧对账（``map 声称值 == 重算值``）由 plan_map.check_entry_legality 的
internal_arithmetic 分支兜底（本模块产出的 delta_fact 天然 == 重算值）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 复用现有确定性计算器（不进 LLM）。
from agents.verification.internal_calculator import (  # noqa: E402 — 生产包裸导入
    InternalCalculationResult,
    calculate_internal_claim,
)

from .plan_map import RewriteMapEntry

_ARITHMETIC_HINT_TOKENS: tuple[str, ...] = (
    "学分", "学时", "占比", "合计", "总学分", "必修", "选修", "百分比", "比例",
)


@dataclass
class ArithmeticParagraphResult:
    """单段算术计算结果。"""

    paragraph_id: str
    claim_text: str
    verdict: str  # CONSISTENT / INCONSISTENT / UNCOMPUTABLE
    expected_value: object = None
    observed_value: object = None
    unit: str = ""
    expression: str = ""
    reason: str = ""
    map_entry: RewriteMapEntry | None = None

    @property
    def produced_map_entry(self) -> bool:
        return self.map_entry is not None


@dataclass
class ArithmeticMetrics:
    """全段算术 map 度量。"""

    detected_count: int = 0  # 含算术 token 的段数
    computable_count: int = 0  # CONSISTENT + INCONSISTENT
    consistent_count: int = 0
    inconsistent_count: int = 0  # → 可产 map 条
    uncomputable_count: int = 0
    map_entry_count: int = 0  # 实际产出 internal_arithmetic map 条数
    stability_pass: bool = True  # 两次重算 verdict 一致
    per_paragraph: list[ArithmeticParagraphResult] = field(default_factory=list)

    @property
    def map_entry_rate(self) -> float:
        """可产 map 条率 = map_entry_count / detected（检出段中能直产 map 条的比）。"""
        return (self.map_entry_count / self.detected_count) if self.detected_count else 0.0


def looks_arithmetic(paragraph_text: str) -> bool:
    """粗判该段是否含算术约束（供侧量挑段用）。"""
    if not any(tok in paragraph_text for tok in _ARITHMETIC_HINT_TOKENS):
        return False
    # 必须同时含数字才算可能可算。
    return any(ch.isdigit() for ch in paragraph_text)


def _build_map_entry(
    paragraph_id: str,
    claim_text: str,
    result: InternalCalculationResult,
    original_content: str,
) -> RewriteMapEntry:
    """INCONSISTENT 时直产 internal_arithmetic map 条（delta_fact = 重算正确值）。"""
    delta = _format_delta(result)
    defect = f"原文「{claim_text.strip()[:40]}」的算术值与文内可复算结果不一致"
    action = f"依据文内计算将值纠正为 {delta}"
    new_phrasing = f"{claim_text.strip()}（经复核为 {delta}）"
    return RewriteMapEntry(
        original_span=claim_text,
        defect=defect,
        action=action,
        evidence_kind="internal_arithmetic",
        bound_evidence_id="none",
        delta_fact=delta,
        new_phrasing=new_phrasing,
    )


def _format_delta(result: InternalCalculationResult) -> str:
    expected = result.expected_value
    unit = result.unit or ""
    if expected is None:
        return ""
    if unit:
        return f"{expected}{unit}"
    return str(expected)


def run_calculator(
    paragraph_id: str,
    claim_text: str,
    paragraph_text: str,
) -> InternalCalculationResult:
    """对账计算器（确定性，两次调用结果一致）。"""
    return calculate_internal_claim(paragraph_id, claim_text, paragraph_text)


def measure_arithmetic_stability(
    paragraphs: list[tuple[str, str, str]],  # (paragraph_id, claim_text, paragraph_text)
) -> ArithmeticMetrics:
    """对候选算术段跑计算器，量稳定性与 map 条产出率。

    ``claim_text`` 未知时取 ``paragraph_text`` 整段作 claim（计算器内部会扫文）。
    """
    metrics = ArithmeticMetrics()
    for paragraph_id, claim_text, paragraph_text in paragraphs:
        if not looks_arithmetic(paragraph_text):
            continue
        metrics.detected_count += 1
        claim = claim_text or paragraph_text
        first = run_calculator(paragraph_id, claim, paragraph_text)
        second = run_calculator(paragraph_id, claim, paragraph_text)
        if first.status != second.status:
            metrics.stability_pass = False
        result = first
        entry_result = ArithmeticParagraphResult(
            paragraph_id=paragraph_id,
            claim_text=claim,
            verdict=result.status,
            expected_value=result.expected_value,
            observed_value=result.observed_value,
            unit=result.unit,
            expression=result.expression,
            reason=result.reason,
        )
        if result.status == "CONSISTENT":
            metrics.consistent_count += 1
            metrics.computable_count += 1
        elif result.status == "INCONSISTENT":
            metrics.inconsistent_count += 1
            metrics.computable_count += 1
            entry_result.map_entry = _build_map_entry(
                paragraph_id, claim, result, paragraph_text
            )
            metrics.map_entry_count += 1
        else:
            metrics.uncomputable_count += 1
        metrics.per_paragraph.append(entry_result)
    return metrics
