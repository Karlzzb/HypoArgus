"""Conservative document-internal arithmetic verification."""

from __future__ import annotations

import math
import re
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from planner_model import ArithmeticClaim

__all__ = [
    "InternalCalculationResult",
    "InternalCalculationStatus",
    "adjudicate_suspected_claim",
    "calculate_internal_claim",
    "format_corrected_value",
]


class InternalCalculationStatus(StrEnum):
    CONSISTENT = "CONSISTENT"
    INCONSISTENT = "INCONSISTENT"
    UNCOMPUTABLE = "UNCOMPUTABLE"


class InternalCalculationResult(BaseModel):
    paragraph_id: str = ""
    claim_text: str = ""
    status: InternalCalculationStatus = InternalCalculationStatus.UNCOMPUTABLE
    expression: str = ""
    expected_value: float | None = None
    observed_value: float | None = None
    unit: str = ""
    reason: str = ""


_NUMBER = r"(\d+(?:\.\d+)?)"
_COUNT_UNITS = {"个", "家", "项", "门"}

# 合计裁决容差（绝对值）：分项加总与声称合计在此差值内视为一致。
# 容忍 LLM 摘取分项时的四舍五入噪声（如 2.5 学分写成 3），远小于任何真实错误量级。
_TOTAL_ABS_TOL = 0.05
# 占比裁决容差（百分点）：重算占比与声称占比在此差值内视为一致。
# 占比由除法重算、与文内取整表述间存在固有舍入间隙；取值小于取整噪声量级，
# 仅吸收浮点/摘取噪声，任何实质偏差都判不一致。
_SHARE_ABS_TOL = 0.15


def _table_last_column_values(text: str) -> list[float]:
    values: list[float] = []
    for line in (text or "").splitlines():
        if "|" not in line or re.search(r"\|\s*:?-{3,}", line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        first = cells[0].replace(" ", "")
        if len(cells) < 2 or first in {"学期", "合计", "总计"}:
            continue
        match = re.fullmatch(r"\d+(?:\.\d+)?(?:周|学分|学时)?", cells[-1])
        if match:
            number = re.search(_NUMBER, cells[-1])
            if number:
                values.append(float(number.group(1)))
    return values


def _observed_total(claim: str) -> float | None:
    patterns = (
        rf"(?:总教学计划周数|总教学周数|总教学周|总周数)(?:为|是|：|:)?\s*{_NUMBER}",
        rf"(?:合计|总计)(?:为|是|：|:)?\s*{_NUMBER}\s*(?:周|学分|学时)?(?:[。；;]|$)",
        rf"{_NUMBER}\s*(?:周|学分|学时)\s*(?:合计|总计)",
    )
    for pattern in patterns:
        match = re.search(pattern, claim)
        if match:
            return float(match.group(1))
    return None


def _compatible_unit(left: str, right: str) -> bool:
    return left == right or {left, right}.issubset(_COUNT_UNITS)


def _natural_language_total(
    claim: str,
    paragraph: str,
) -> tuple[list[float], float, str] | None:
    """Extract ``A 3个、B 3个、C 6家，合计19个`` style arithmetic."""

    candidates = [claim, *re.split(r"[\r\n；;。]", paragraph)]
    for value in candidates:
        total_match = re.search(
            r"(?:合计|总计)(?:为)?\s*(\d+(?:\.\d+)?)\s*"
            r"(个|家|项|门|学分|学时|周|个月)",
            value,
        )
        if total_match is None:
            continue
        observed = float(total_match.group(1))
        total_unit = total_match.group(2)
        before = value[: total_match.start()]
        parts = [
            float(number)
            for number, unit in re.findall(
                r"(\d+(?:\.\d+)?)\s*(个|家|项|门|学分|学时|周|个月)",
                before,
            )
            if _compatible_unit(unit, total_unit)
        ]
        if len(parts) >= 2:
            return parts, observed, total_unit

    # Totals are often stated before their components in programme prose:
    # ``总学分162；必修134.5，选修27.5``.
    for value in candidates:
        total_match = re.search(
            r"总(学分|学时|周数)(?:为)?\s*(\d+(?:\.\d+)?)",
            value,
        )
        if total_match is None:
            continue
        total_unit = {
            "学分": "学分",
            "学时": "学时",
            "周数": "周",
        }[total_match.group(1)]
        observed = float(total_match.group(2))
        after = value[total_match.end() :]
        parts = [
            float(number)
            for number, unit in re.findall(
                r"(\d+(?:\.\d+)?)\s*(学分|学时|周)",
                after,
            )
            if _compatible_unit(unit, total_unit)
        ]
        if len(parts) >= 2:
            return parts, observed, total_unit
    return None


def calculate_internal_claim(
    paragraph_id: str,
    claim_text: str,
    paragraph_text: str,
) -> InternalCalculationResult:
    """Verify only arithmetic that is fully observable in the current text."""

    claim = claim_text or ""
    paragraph = paragraph_text or ""
    table_values = _table_last_column_values(paragraph)
    observed = _observed_total(claim) or _observed_total(paragraph)
    if len(table_values) >= 2 and observed is not None:
        expected = sum(table_values)
        consistent = math.isclose(expected, observed, abs_tol=0.05)
        return InternalCalculationResult(
            paragraph_id=paragraph_id,
            claim_text=claim,
            status=(
                InternalCalculationStatus.CONSISTENT
                if consistent
                else InternalCalculationStatus.INCONSISTENT
            ),
            expression=" + ".join(f"{value:g}" for value in table_values),
            expected_value=expected,
            observed_value=observed,
            unit="",
            reason=(
                "表格逐行总周数之和与列示总计一致"
                if consistent
                else "表格逐行总周数之和与列示总计不一致"
            ),
        )

    natural_total = _natural_language_total(claim, paragraph)
    if natural_total is not None:
        parts, observed, unit = natural_total
        expected = sum(parts)
        consistent = math.isclose(expected, observed, abs_tol=0.05)
        return InternalCalculationResult(
            paragraph_id=paragraph_id,
            claim_text=claim,
            status=(
                InternalCalculationStatus.CONSISTENT
                if consistent
                else InternalCalculationStatus.INCONSISTENT
            ),
            expression=" + ".join(f"{value:g}" for value in parts),
            expected_value=expected,
            observed_value=observed,
            unit=unit,
            reason=(
                f"文内分项加总与列示合计{observed:g}{unit}一致"
                if consistent
                else f"文内分项加总为{expected:g}{unit}，与列示合计"
                f"{observed:g}{unit}不一致"
            ),
        )

    sum_match = re.search(
        rf"{_NUMBER}\s*(?:学时|学分)?\s*[+＋]\s*{_NUMBER}\s*(?:学时|学分)?"
        rf"\s*[=＝]\s*{_NUMBER}",
        paragraph,
    )
    if sum_match:
        left, right, stated = map(float, sum_match.groups())
        expected = left + right
        consistent = math.isclose(expected, stated, abs_tol=0.01)
        return InternalCalculationResult(
            paragraph_id=paragraph_id,
            claim_text=claim,
            status=(
                InternalCalculationStatus.CONSISTENT
                if consistent
                else InternalCalculationStatus.INCONSISTENT
            ),
            expression=f"{left:g} + {right:g}",
            expected_value=expected,
            observed_value=stated,
            unit="",
            reason="文内加总一致" if consistent else "文内加总不一致",
        )

    percentage = re.search(
        rf"(?:实践|其中实践)\D{{0,8}}{_NUMBER}\s*学时"
        rf".{{0,40}}(?:总学时|合计)\D{{0,8}}{_NUMBER}\s*学时"
        rf".{{0,30}}(?:占|占比)\D{{0,4}}{_NUMBER}\s*%",
        paragraph,
    )
    if percentage:
        part, total, stated = map(float, percentage.groups())
        expected = part / total * 100 if total else float("nan")
        consistent = bool(total) and math.isclose(expected, stated, abs_tol=0.15)
        return InternalCalculationResult(
            paragraph_id=paragraph_id,
            claim_text=claim,
            status=(
                InternalCalculationStatus.CONSISTENT
                if consistent
                else InternalCalculationStatus.INCONSISTENT
            ),
            expression=f"{part:g} / {total:g} * 100",
            expected_value=expected if total else None,
            observed_value=stated,
            unit="%",
            reason="文内占比一致" if consistent else "文内占比不一致",
        )

    return InternalCalculationResult(
        paragraph_id=paragraph_id,
        claim_text=claim,
        status=InternalCalculationStatus.UNCOMPUTABLE,
        reason="当前段落缺少可唯一确定的分项、合计或计算口径",
    )


def _first_number(text: str) -> float | None:
    """片段中的第一个数字；无数字返回 None。"""

    match = re.search(_NUMBER, text or "")
    return float(match.group(1)) if match else None


def _unit_after_number(text: str) -> str:
    """数字后紧跟的单位（学分/学时/% 等）；无则空串。"""

    match = re.search(
        rf"{_NUMBER}\s*(学分|学时|周|个月|个|家|项|门|%)", text or ""
    )
    return match.group(2) if match else ""


def adjudicate_suspected_claim(claim: ArithmeticClaim) -> InternalCalculationResult:
    """裁决 planner 上报的疑似算术声明（issue #34 根因三：算术权责倒置）。

    LLM 负责发现（分项数值、声称的合计/占比、出处片段），本函数负责裁决：
    解析数字、重算、与声称比对，判 CONSISTENT / INCONSISTENT。
    数字无法解析时 UNCOMPUTABLE（不产生错误条目）。
    """

    paragraph_id = claim.get("paragraph_id", "")
    excerpt = claim.get("source_excerpt", "")
    numbers = [
        value
        for value in (_first_number(item) for item in claim.get("items", []))
        if value is not None
    ]
    claimed_total = claim.get("claimed_total")
    claimed_share = claim.get("claimed_share")
    share_basis = claim.get("share_basis")

    if claimed_total:
        observed = _first_number(claimed_total)
        if observed is not None and len(numbers) >= 2:
            expected = sum(numbers)
            consistent = math.isclose(expected, observed, abs_tol=_TOTAL_ABS_TOL)
            unit = _unit_after_number(claimed_total)
            return InternalCalculationResult(
                paragraph_id=paragraph_id,
                claim_text=excerpt,
                status=(
                    InternalCalculationStatus.CONSISTENT
                    if consistent
                    else InternalCalculationStatus.INCONSISTENT
                ),
                expression=" + ".join(f"{value:g}" for value in numbers),
                expected_value=expected,
                observed_value=observed,
                unit=unit,
                reason=(
                    f"文内分项加总与列示合计{observed:g}{unit}一致"
                    if consistent
                    else f"文内分项加总为{expected:g}{unit}，与列示合计"
                    f"{observed:g}{unit}不一致"
                ),
            )

    if claimed_share and share_basis:
        stated = _first_number(claimed_share)
        basis = _first_number(share_basis)
        if numbers and basis and stated is not None:
            part = sum(numbers)
            expected = part / basis * 100
            consistent = math.isclose(expected, stated, abs_tol=_SHARE_ABS_TOL)
            return InternalCalculationResult(
                paragraph_id=paragraph_id,
                claim_text=excerpt,
                status=(
                    InternalCalculationStatus.CONSISTENT
                    if consistent
                    else InternalCalculationStatus.INCONSISTENT
                ),
                expression=f"{part:g} / {basis:g} * 100",
                expected_value=expected,
                observed_value=stated,
                unit="%",
                reason="文内占比一致" if consistent else "文内占比不一致",
            )

    return InternalCalculationResult(
        paragraph_id=paragraph_id,
        claim_text=excerpt,
        status=InternalCalculationStatus.UNCOMPUTABLE,
        reason="疑似算术声明缺少可解析的分项、合计或分母数字，无法裁决",
    )


def format_corrected_value(result: InternalCalculationResult) -> str:
    """Format the deterministically recomputed correct value for a map entry's ``delta_fact``.

    Returns an empty string when the result is not INCONSISTENT or has no
    ``expected_value`` (UNCOMPUTABLE path).  The caller should only call this
    for INCONSISTENT results; the guard is a safety belt.
    """

    if result.status is not InternalCalculationStatus.INCONSISTENT:
        return ""
    expected = result.expected_value
    if expected is None:
        return ""
    unit = result.unit or ""
    if unit:
        return f"{expected:g}{unit}"
    return f"{expected:g}"
