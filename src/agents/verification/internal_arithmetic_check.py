"""段落级内部算术核验（issue #29）。

对每段做确定性的文档内部算术核验，产出 ``arithmetic_errors`` channel
（``paragraph_id → ArithmeticError``），供 ``paragraph_planner`` 在 prompt 中渲染
真实算术错误详情。

归属决策（issue #29 实现要点）：本模块只做**段落级错误探测**——逐段调用
:func:`agents.verification.internal_calculator.calculate_internal_claim`、收敛
``INCONSISTENT`` 结果为 channel 条目。judgment 内的 ``_internal_arithmetic_verdict``
（``agents/judgment/agent.py``）是**假说级裁决映射**——把计算器结论映射为
``EvidenceVerdict`` 以终态化 ``DOCUMENT_INTERNAL`` 假说，两者关注点不同、无重复
实现，故保持现状不收敛。
"""

from __future__ import annotations

from agents.verification.internal_calculator import (
    InternalCalculationStatus,
    calculate_internal_claim,
)
from domain import ParagraphRecord

__all__ = [
    "ArithmeticError",
    "check_internal_arithmetic",
]

# channel 值形状：全字符串字段，可直接 JSON 序列化进 checkpoint / prompt 渲染。
# 键集合：status / expression / expected / observed / unit / reason。
ArithmeticError = dict[str, str]


def check_internal_arithmetic(
    paragraph_list: list[ParagraphRecord],
) -> dict[str, ArithmeticError]:
    """逐段确定性算术核验，收敛 ``INCONSISTENT`` 段落为错误映射。

    无 LLM 调用、无检索依赖。``CONSISTENT`` 与 ``UNCOMPUTABLE`` 段落不产条目
    ——channel 缺省为空意味着「未发现算术不一致」，planner 对缺失段落渲染
    「无算术错误」，行为与此节点上线前一致。

    Args:
        paragraph_list: 段落聚合根列表（``original_content`` 为该段原文）。

    Returns:
        ``paragraph_id → ArithmeticError``，仅含算术不一致段落。
    """

    errors: dict[str, ArithmeticError] = {}
    for record in paragraph_list:
        result = calculate_internal_claim(
            record.paragraph_id,
            "",
            record.original_content,
        )
        if result.status is not InternalCalculationStatus.INCONSISTENT:
            continue
        expected = (
            f"{result.expected_value:g}" if result.expected_value is not None else ""
        )
        observed = (
            f"{result.observed_value:g}" if result.observed_value is not None else ""
        )
        errors[record.paragraph_id] = {
            "status": result.status.value,
            "expression": result.expression,
            "expected": expected,
            "observed": observed,
            "unit": result.unit,
            "reason": result.reason,
        }
    return errors
