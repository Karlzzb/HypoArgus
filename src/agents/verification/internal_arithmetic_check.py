"""段落级内部算术核验(issue #29 / #34)。

issue #34 根因三(算术权责倒置)后的双通道设计:

1. **LLM 发现通道(主)**:paragraph_planner 的 LLM 在规划时上报疑似算术声明
   (分项数值、声称的合计/占比、出处原文片段),本模块用确定性代码逐条裁决
   (解析数字、重算、判 CONSISTENT/INCONSISTENT);
2. **关键词触发探测器(独立信号,保留)**:逐段调
   :func:`agents.verification.internal_calculator.calculate_internal_claim`
   盲扫「合计/总计/总学分/总学时」类模式。

两通道收敛的 ``INCONSISTENT`` 结果写入 ``arithmetic_errors`` channel
(``paragraph_id → ArithmeticError``)。本节点在 paragraph_planner **之后**运行,
裁决结果供 credibility_judge / rewrite 可见;LLM 发现的声明与关键词探测结果
冲突时以 LLM 发现通道的裁决为准(它带有 LLM 定位的出处片段)。
"""

from __future__ import annotations

from agents.verification.internal_calculator import (
    InternalCalculationResult,
    InternalCalculationStatus,
    adjudicate_suspected_claim,
    calculate_internal_claim,
)
from domain import ParagraphRecord
from planner_model import ArithmeticClaim

__all__ = [
    "ArithmeticError",
    "NO_ARITHMETIC_ERROR_TEXT",
    "check_internal_arithmetic",
    "render_arithmetic_error",
]

# channel 值形状:全字符串字段,可直接 JSON 序列化进 checkpoint / prompt 渲染。
# 键集合:status / expression / expected / observed / unit / reason。
ArithmeticError = dict[str, str]

#: 无算术错误段的统一渲染文本(单一出处:credibility_judge 契约默认值、
#: LLM adapter 签名默认值与本模块渲染共用,避免字面量跨文件漂移)。
NO_ARITHMETIC_ERROR_TEXT = "（无算术错误）"


def render_arithmetic_error(error: ArithmeticError | None) -> str:
    """渲染算术错误为自然语言描述(供 judge / rewrite 的 LLM prompt 注入)。

    已知形状渲染为可读详情:
    ``算术错误:文内分项加总为12个,与列示合计19个不一致(算式 3 + 3 + 6 = 12个,文内写作 19个)``;
    缺省 / 未知形状回退通用渲染。
    """
    if not error:
        return NO_ARITHMETIC_ERROR_TEXT

    reason = error.get("reason", "")
    expression = error.get("expression", "")
    expected = error.get("expected", "")
    observed = error.get("observed", "")
    unit = error.get("unit", "")
    if reason and expression and expected and observed:
        return (
            f"算术错误：{reason}"
            f"（算式 {expression} = {expected}{unit}，文内写作 {observed}{unit}）"
        )
    return f"算术错误：{error}"


def _error_entry(result: InternalCalculationResult) -> ArithmeticError:
    expected = f"{result.expected_value:g}" if result.expected_value is not None else ""
    observed = f"{result.observed_value:g}" if result.observed_value is not None else ""
    return {
        "status": result.status.value,
        "expression": result.expression,
        "expected": expected,
        "observed": observed,
        "unit": result.unit,
        "reason": result.reason,
    }


def check_internal_arithmetic(
    paragraph_list: list[ParagraphRecord],
    suspected_claims: dict[str, list[ArithmeticClaim]] | None = None,
) -> dict[str, ArithmeticError]:
    """逐段确定性算术核验,收敛 ``INCONSISTENT`` 段落为错误映射。

    无 LLM 调用、无检索依赖。``CONSISTENT`` 与 ``UNCOMPUTABLE`` 不产条目
    ——channel 缺省为空意味着「未发现算术不一致」。

    Args:
        paragraph_list: 段落聚合根列表(``original_content`` 为该段原文)。
        suspected_claims: planner 上报的疑似算术声明(``paragraph_id → claims``),
            逐条经 :func:`adjudicate_suspected_claim` 确定性裁决。

    Returns:
        ``paragraph_id → ArithmeticError``,仅含算术不一致段落。
    """

    claims_by_paragraph = suspected_claims or {}
    errors: dict[str, ArithmeticError] = {}
    for record in paragraph_list:
        # 通道一:LLM 发现的疑似声明 → 确定性裁决(优先,带出处片段)。
        for claim in claims_by_paragraph.get(record.paragraph_id, []):
            result = adjudicate_suspected_claim(claim)
            if result.status is InternalCalculationStatus.INCONSISTENT:
                errors[record.paragraph_id] = _error_entry(result)
                break
        if record.paragraph_id in errors:
            continue
        # 通道二:关键词触发探测器(独立信号)。
        result = calculate_internal_claim(
            record.paragraph_id,
            "",
            record.original_content,
        )
        if result.status is InternalCalculationStatus.INCONSISTENT:
            errors[record.paragraph_id] = _error_entry(result)
    return errors
