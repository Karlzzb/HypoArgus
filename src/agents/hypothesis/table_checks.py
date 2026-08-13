"""Closed-world checks for parser-owned table structure.

The parser already preserves rows, cells, headers and structural relations.  A
relation is not itself evidence of an error, though: two equal cell values can
be legitimate, and a percentage does not imply that an arbitrary group must
sum to 100.  This module therefore evaluates only relationships whose scope is
fully determined by the source table.

An ``ISSUE`` is safe to turn into one document-internal hypothesis and one
rewrite-action input.  ``PASS`` means that the named deterministic invariant
was actually checked.  ``UNSUPPORTED`` is also terminal and auditable, but it
must never authorize a rewrite because the source does not determine the
correct replacement value.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from domain import (
    HypothesisProblemAtom,
    ParagraphRecord,
    RewriteActionType,
    TableCellRecord,
    TableRecord,
    TableRelationType,
)

__all__ = [
    "TABLE_DIAGNOSTIC_GENERATION_METHOD",
    "TableCheckDisposition",
    "TableCellCoverage",
    "TableInternalCheck",
    "evaluate_table_internal_checks",
    "table_cell_coverage",
]


TABLE_DIAGNOSTIC_GENERATION_METHOD = "DETERMINISTIC_TABLE_DIAGNOSTIC"


class TableCheckDisposition(StrEnum):
    PASS = "PASS"
    ISSUE = "ISSUE"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True, slots=True)
class TableInternalCheck:
    """One independently auditable table invariant."""

    check_id: str
    table_id: str
    relation_type: TableRelationType
    disposition: TableCheckDisposition
    reason_code: str
    explanation: str
    row_id: str = ""
    cell_id: str = ""
    source_cell_ids: tuple[str, ...] = ()
    target_cell_ids: tuple[str, ...] = ()
    problem_atoms: tuple[HypothesisProblemAtom, ...] = ()
    action_type: RewriteActionType | None = None
    action_anchor: str = ""
    target_text: str = ""
    target_occurrence: int = 1
    expected_text: str = ""
    expected_change: str = ""

    @property
    def covered_cell_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.source_cell_ids, *self.target_cell_ids)))

    def as_dict(self) -> dict[str, object]:
        return {
            "check_id": self.check_id,
            "table_id": self.table_id,
            "relation_type": self.relation_type.value,
            "disposition": self.disposition.value,
            "reason_code": self.reason_code,
            "explanation": self.explanation,
            "row_id": self.row_id,
            "cell_id": self.cell_id,
            "source_cell_ids": list(self.source_cell_ids),
            "target_cell_ids": list(self.target_cell_ids),
            "problem_atoms": [atom.value for atom in self.problem_atoms],
            "action_type": self.action_type.value if self.action_type else "",
            "action_anchor": self.action_anchor,
            "target_text": self.target_text,
            "target_occurrence": self.target_occurrence,
            "expected_text": self.expected_text,
            "expected_change": self.expected_change,
        }


@dataclass(frozen=True, slots=True)
class TableCellCoverage:
    """Direct PASS accounting for a cell inspected by a table check."""

    cell_id: str
    reason: str
    check_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _NumericAtom:
    value: Decimal
    unit: str
    raw_number: str
    raw_unit: str
    unit_gap: str


_SPACE_RE = re.compile(r"\s+")
_TABLE_ROW_TOKEN_RE = re.compile(r"</?(?:table|tr)\b[^>]*>", re.I)
_NUMERIC_RE = re.compile(
    r"^(?P<number>[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?P<unit>%|学分|学时|课时|小时|周|月|年|人|项|门|个|元|万元|亿元)?$",
    re.I,
)
_NUMERIC_SURFACE_RE = re.compile(
    r"^(?P<number>[+\-＋－]?(?:[\d０-９]{1,3}(?:[,，][\d０-９]{3})+|[\d０-９]+)"
    r"(?:[.．][\d０-９]+)?)(?P<gap>\s*)"
    r"(?P<unit>%|％|学分|学时|课时|小时|周|月|年|人|项|门|个|元|万元|亿元)?$",
    re.I,
)
_FULLWIDTH_TRANSLATION = str.maketrans(
    "０１２３４５６７８９．，％＋－",
    "0123456789.,%+-",
)
_ASCII_DIGITS_TO_FULLWIDTH = str.maketrans("0123456789", "０１２３４５６７８９")
_SUPPORT_HEADER_TERMS = ("支撑", "指标", "毕业要求")
_SUPPORT_LEVELS = frozenset({"H", "M", "L"})


def _check_id(table_id: str, kind: str, key: str) -> str:
    digest = hashlib.sha1(f"{table_id}|{kind}|{key}".encode()).hexdigest()[:12]
    return f"{table_id}:check:{digest}"


def _row_id(table: TableRecord, row_index: int) -> str:
    row = next((item for item in table.rows if item.row_index == row_index), None)
    return row.row_id if row is not None else f"{table.table_id}:row:{row_index}"


def _parse_numeric(value: str) -> _NumericAtom | None:
    raw = str(value or "").strip()
    surface = _NUMERIC_SURFACE_RE.fullmatch(raw)
    if surface is None:
        return None
    compact = _SPACE_RE.sub("", raw.translate(_FULLWIDTH_TRANSLATION))
    match = _NUMERIC_RE.fullmatch(compact)
    if match is None:
        return None
    try:
        number = Decimal(match.group("number").replace(",", ""))
    except InvalidOperation:
        return None
    raw_unit = surface.group("unit") or ""
    normalized_unit = raw_unit.translate(_FULLWIDTH_TRANSLATION)
    return _NumericAtom(
        value=number,
        unit="%" if normalized_unit == "%" else normalized_unit.casefold(),
        raw_number=surface.group("number"),
        raw_unit=raw_unit,
        unit_gap=surface.group("gap"),
    )


def _decimal_text(value: Decimal) -> str:
    normalized = format(value, "f")
    if "." in normalized:
        normalized = normalized.rstrip("0").rstrip(".")
    return normalized or "0"


def _numeric_text_like(value: Decimal, target: _NumericAtom | None) -> str:
    """Render an exact computed value in the target cell's surface notation.

    Arithmetic compatibility comes from the whole column, but only the target
    cell authorises its own presentation.  Keep its explicit unit, whitespace,
    decimal precision, digit width and full-width/thousands punctuation.  If
    the exact result needs more decimal places than the old value, expand the
    precision instead of rounding the correction.
    """

    if target is None:
        return _decimal_text(value)

    raw_number = target.raw_number
    normalized = raw_number.translate(_FULLWIDTH_TRANSLATION)
    unsigned = normalized.lstrip("+-")
    target_integer, dot, target_fraction = unsigned.partition(".")
    exact = _decimal_text(value.copy_abs())
    exact_integer, exact_dot, exact_fraction = exact.partition(".")
    decimal_places = max(
        len(target_fraction) if dot else 0,
        len(exact_fraction) if exact_dot else 0,
    )
    rendered = format(value.copy_abs(), f".{decimal_places}f")
    integer, rendered_dot, fraction = rendered.partition(".")

    grouped = "," in unsigned
    target_plain_integer = target_integer.replace(",", "")
    if (
        not grouped
        and len(target_plain_integer) > 1
        and target_plain_integer.startswith("0")
    ):
        integer = integer.zfill(len(target_plain_integer))
    if grouped:
        integer = f"{int(integer):,}"

    uses_fullwidth_digits = bool(re.search(r"[０-９]", raw_number))
    if uses_fullwidth_digits:
        integer = integer.translate(_ASCII_DIGITS_TO_FULLWIDTH)
        fraction = fraction.translate(_ASCII_DIGITS_TO_FULLWIDTH)
    grouping_separator = "，" if "，" in raw_number else ","
    if grouped and grouping_separator != ",":
        integer = integer.replace(",", grouping_separator)

    decimal_separator = ""
    if rendered_dot:
        if "．" in raw_number:
            decimal_separator = "．"
        elif "." in raw_number:
            decimal_separator = "."
        else:
            decimal_separator = "．" if uses_fullwidth_digits else "."

    sign = ""
    if value < 0:
        sign = "－" if raw_number.startswith("－") or uses_fullwidth_digits else "-"
    elif value > 0 and raw_number.startswith(("+", "＋")):
        sign = "＋" if raw_number.startswith("＋") else "+"

    return (
        f"{sign}{integer}{decimal_separator}{fraction}"
        f"{target.unit_gap}{target.raw_unit}"
    )


def _cells_by_row(table: TableRecord) -> dict[int, list[TableCellRecord]]:
    values: dict[int, list[TableCellRecord]] = defaultdict(list)
    for cell in table.cells:
        values[cell.row_index].append(cell)
    for row in values.values():
        row.sort(key=lambda item: (item.column_index, item.cell_id))
    return dict(values)


def _covering_cell(
    rows: dict[int, list[TableCellRecord]],
    row_index: int,
    column_index: int,
) -> TableCellRecord | None:
    matches = [
        cell
        for cell in rows.get(row_index, [])
        if cell.column_index <= column_index < cell.column_index + cell.colspan
    ]
    return matches[0] if len(matches) == 1 else None


def _top_level_row_blocks(
    record: ParagraphRecord,
    table: TableRecord,
) -> dict[int, str]:
    """Map parser row indexes to exact, closed top-level ``<tr>`` blocks.

    Malformed or unclosed HTML remains parseable upstream, but it is not a
    sufficiently precise mutation target.  In that case this function returns
    an empty mapping and the corresponding check becomes ``UNSUPPORTED``.
    """

    block = record.original_content[table.source_start : table.source_end]
    table_depth = 0
    row_start: int | None = None
    rows: list[str] = []
    for match in _TABLE_ROW_TOKEN_RE.finditer(block):
        token = match.group(0)
        closing = token.lstrip().startswith("</")
        name_match = re.match(r"</?\s*([A-Za-z]+)", token)
        name = name_match.group(1).casefold() if name_match else ""
        if name == "table":
            if closing:
                table_depth = max(0, table_depth - 1)
            else:
                table_depth += 1
            continue
        if name != "tr" or table_depth != 1:
            continue
        if not closing:
            if row_start is not None:
                return {}
            row_start = match.start()
        elif row_start is not None:
            rows.append(block[row_start : match.end()])
            row_start = None
    if row_start is not None or len(rows) != len(table.rows):
        return {}
    ordered_indexes = [row.row_index for row in sorted(table.rows, key=lambda row: row.row_index)]
    return dict(zip(ordered_indexes, rows, strict=True))


def _cell_occurrence(table: TableRecord, target: TableCellRecord) -> int:
    same = [
        cell
        for cell in sorted(
            table.cells,
            key=lambda item: (item.row_index, item.column_index, item.cell_id),
        )
        if cell.text == target.text
    ]
    try:
        return same.index(target) + 1
    except ValueError:
        return 1


def _row_anchor_occurrence(
    record: ParagraphRecord,
    table: TableRecord,
    row_blocks: dict[int, str],
    row_index: int,
) -> int:
    """Return the source occurrence for one exact parser-owned row anchor."""

    anchor = row_blocks.get(row_index, "")
    if not anchor:
        return 1
    table_block = record.original_content[table.source_start : table.source_end]
    cursor = 0
    relative_start = -1
    for current_index in sorted(row_blocks):
        current = row_blocks[current_index]
        position = table_block.find(current, cursor)
        if position < 0:
            return 1
        if current_index == row_index:
            relative_start = position
            break
        cursor = position + len(current)
    if relative_start < 0:
        return 1
    absolute_start = table.source_start + relative_start
    return record.original_content[:absolute_start].count(anchor) + 1


def _unsupported_total(
    table: TableRecord,
    *,
    relation_key: str,
    reason_code: str,
    explanation: str,
    cell_ids: tuple[str, ...],
    row_id: str = "",
) -> TableInternalCheck:
    return TableInternalCheck(
        check_id=_check_id(table.table_id, "TOTAL", f"{relation_key}:{reason_code}"),
        table_id=table.table_id,
        relation_type=TableRelationType.TOTAL,
        disposition=TableCheckDisposition.UNSUPPORTED,
        reason_code=reason_code,
        explanation=explanation,
        row_id=row_id,
        source_cell_ids=cell_ids,
    )


def _total_checks(
    record: ParagraphRecord,
    table: TableRecord,
) -> list[TableInternalCheck]:
    relations = [
        relation
        for relation in table.relations
        if relation.relation_type is TableRelationType.TOTAL
    ]
    if not relations:
        return []
    cells = {cell.cell_id: cell for cell in table.cells}
    rows = _cells_by_row(table)
    relation_rows: list[tuple[object, int]] = []
    for relation in relations:
        indexes = {
            cells[cell_id].row_index
            for cell_id in (*relation.source_cell_ids, *relation.target_cell_ids)
            if cell_id in cells
        }
        if len(indexes) == 1:
            relation_rows.append((relation, next(iter(indexes))))
        else:
            relation_rows.append((relation, -1))

    if len(relations) != 1:
        covered = tuple(
            dict.fromkeys(
                cell_id
                for relation in relations
                for cell_id in (*relation.source_cell_ids, *relation.target_cell_ids)
            )
        )
        return [
            _unsupported_total(
                table,
                relation_key="table",
                reason_code="AMBIGUOUS_MULTIPLE_TOTAL_SCOPES",
                explanation=(
                    "同一表内存在多个小计/合计边界，源表没有提供可确定的分组起止；"
                    "未跨分组加总，也未生成修订动作。"
                ),
                cell_ids=covered,
            )
        ]

    relation, total_row_index = relation_rows[0]
    all_relation_cells = tuple(
        dict.fromkeys((*relation.source_cell_ids, *relation.target_cell_ids))
    )
    if total_row_index < 0:
        return [
            _unsupported_total(
                table,
                relation_key=relation.relation_id,
                reason_code="TOTAL_RELATION_CROSSES_ROWS",
                explanation="合计关系跨越多个逻辑行，无法确定唯一的合计单元格。",
                cell_ids=all_relation_cells,
            )
        ]

    later_rows = [
        row_index
        for row_index, row_cells in rows.items()
        if row_index > total_row_index
        and row_index not in table.header_row_indices
        and any(cell.text for cell in row_cells)
    ]
    if later_rows:
        return [
            _unsupported_total(
                table,
                relation_key=relation.relation_id,
                reason_code="NON_TERMINAL_TOTAL_SCOPE",
                explanation=(
                    "合计行之后仍有数据行，当前关系可能是分组小计；源表未给出封闭范围，"
                    "未生成跨组计算或修订。"
                ),
                cell_ids=all_relation_cells,
                row_id=_row_id(table, total_row_index),
            )
        ]

    data_row_indexes = [
        row_index
        for row_index in sorted(rows)
        if row_index < total_row_index
        and row_index not in table.header_row_indices
        and any(cell.text for cell in rows[row_index])
    ]
    if len(data_row_indexes) < 2:
        return [
            _unsupported_total(
                table,
                relation_key=relation.relation_id,
                reason_code="INSUFFICIENT_TOTAL_COMPONENTS",
                explanation="合计行之前不足两个可归属分项，不能建立封闭加总。",
                cell_ids=all_relation_cells,
                row_id=_row_id(table, total_row_index),
            )
        ]

    checks: list[TableInternalCheck] = []
    label_ids = set(relation.source_cell_ids)
    target_cells = [
        cells[cell_id]
        for cell_id in relation.target_cell_ids
        if cell_id in cells and cell_id not in label_ids
    ]
    numeric_column_found = False
    for target in target_cells:
        if target.colspan != 1:
            checks.append(
                _unsupported_total(
                    table,
                    relation_key=target.cell_id,
                    reason_code="SPANNED_TOTAL_CELL",
                    explanation="合计单元格跨列，无法确定它对应的唯一分项列。",
                    cell_ids=(target.cell_id,),
                    row_id=_row_id(table, total_row_index),
                )
            )
            continue
        component_cells: list[TableCellRecord] = []
        component_atoms: list[_NumericAtom] = []
        failed_reason = ""
        for row_index in data_row_indexes:
            component = _covering_cell(rows, row_index, target.column_index)
            if component is None or component.colspan != 1 or not component.text:
                failed_reason = "MISSING_OR_SPANNED_TOTAL_COMPONENT"
                break
            atom = _parse_numeric(component.text)
            if atom is None:
                failed_reason = "NON_NUMERIC_TOTAL_COMPONENT"
                break
            component_cells.append(component)
            component_atoms.append(atom)
        target_atom = _parse_numeric(target.text) if target.text else None
        if failed_reason:
            # A non-numeric column in the same total row is usually a note, not
            # an arithmetic target.  Keep it auditable without calling it wrong.
            checks.append(
                _unsupported_total(
                    table,
                    relation_key=target.cell_id,
                    reason_code=failed_reason,
                    explanation=(
                        "该合计列包含空白、跨列或非纯数值分项，无法在不解释业务口径的"
                        "前提下复算；未生成修订动作。"
                    ),
                    cell_ids=tuple(
                        dict.fromkeys(
                            [target.cell_id, *[cell.cell_id for cell in component_cells]]
                        )
                    ),
                    row_id=_row_id(table, total_row_index),
                )
            )
            continue
        numeric_column_found = True
        nonempty_units = {atom.unit for atom in component_atoms if atom.unit}
        if target_atom is not None and target_atom.unit:
            nonempty_units.add(target_atom.unit)
        if len(nonempty_units) > 1:
            checks.append(
                _unsupported_total(
                    table,
                    relation_key=target.cell_id,
                    reason_code="INCOMPATIBLE_TOTAL_UNITS",
                    explanation="同一合计列出现不兼容的显式单位，未进行单位换算或修订。",
                    cell_ids=tuple(
                        [*[cell.cell_id for cell in component_cells], target.cell_id]
                    ),
                    row_id=_row_id(table, total_row_index),
                )
            )
            continue

        computed = sum((atom.value for atom in component_atoms), Decimal("0"))
        # A replacement inherits only the target cell's surface notation.  The
        # component column establishes arithmetic compatibility, but it does
        # not authorize changing a unitless target such as ``9`` into
        # ``8学分``.  A blank target likewise receives only the computed value.
        expected_text = _numeric_text_like(computed, target_atom)
        component_ids = tuple(cell.cell_id for cell in component_cells)
        target_ids = (target.cell_id,)
        row_id = _row_id(table, total_row_index)
        if target_atom is None and target.text:
            checks.append(
                _unsupported_total(
                    table,
                    relation_key=target.cell_id,
                    reason_code="NON_NUMERIC_TOTAL_TARGET",
                    explanation=(
                        "分项可计算，但合计目标不是纯数值；该符号可能表示缺省或不适用，"
                        "无法安全替换。"
                    ),
                    cell_ids=tuple((*component_ids, target.cell_id)),
                    row_id=row_id,
                )
            )
            continue
        if target_atom is not None and target_atom.value == computed:
            checks.append(
                TableInternalCheck(
                    check_id=_check_id(table.table_id, "TOTAL", target.cell_id),
                    table_id=table.table_id,
                    relation_type=TableRelationType.TOTAL,
                    disposition=TableCheckDisposition.PASS,
                    reason_code="TOTAL_RECOMPUTED_CONSISTENT",
                    explanation=(
                        f"该列{len(component_atoms)}个分项之和与合计单元格"
                        f"“{target.text}”一致。"
                    ),
                    row_id=row_id,
                    cell_id=target.cell_id,
                    source_cell_ids=component_ids,
                    target_cell_ids=target_ids,
                    target_text=target.text,
                    target_occurrence=_cell_occurrence(table, target),
                    expected_text=expected_text,
                )
            )
            continue

        target_label = f"“{target.text}”" if target.text else "空白单元格"
        verb = "填入" if not target.text else "修正为"
        row_blocks = _top_level_row_blocks(record, table)
        action_anchor = row_blocks.get(total_row_index, "")
        if not action_anchor:
            checks.append(
                _unsupported_total(
                    table,
                    relation_key=target.cell_id,
                    reason_code="TOTAL_ACTION_ANCHOR_UNLOCATABLE",
                    explanation=(
                        "分项与合计可以复算，但合计行在源HTML中没有形成唯一、闭合的"
                        "完整行锚点；为避免退化为整表替换，本次不生成修订动作。"
                    ),
                    cell_ids=tuple((*component_ids, target.cell_id)),
                    row_id=row_id,
                )
            )
            continue
        checks.append(
            TableInternalCheck(
                check_id=_check_id(table.table_id, "TOTAL", target.cell_id),
                table_id=table.table_id,
                relation_type=TableRelationType.TOTAL,
                disposition=TableCheckDisposition.ISSUE,
                reason_code="TOTAL_RECOMPUTED_MISMATCH",
                explanation=(
                    f"该列{len(component_atoms)}个分项之和为{expected_text}，"
                    f"与合计行的{target_label}不一致。"
                ),
                row_id=row_id,
                cell_id=target.cell_id,
                source_cell_ids=component_ids,
                target_cell_ids=target_ids,
                problem_atoms=(HypothesisProblemAtom.INTERNAL_ARITHMETIC_CONFLICT,),
                action_type=RewriteActionType.RESOLVE_INTERNAL_CONFLICT,
                action_anchor=action_anchor,
                target_text=target.text,
                target_occurrence=_row_anchor_occurrence(
                    record,
                    table,
                    row_blocks,
                    total_row_index,
                ),
                expected_text=expected_text,
                expected_change=(
                    f"按同列{len(component_atoms)}个分项重新加总，将合计单元格"
                    f"{target_label}{verb}“{expected_text}”；只改该单元格文本，"
                    "保持表格标签、行列、课程属性及其余单元格不变。"
                ),
            )
        )

    if numeric_column_found:
        return checks
    return checks or [
        _unsupported_total(
            table,
            relation_key=relation.relation_id,
            reason_code="NO_CLOSED_NUMERIC_TOTAL_COLUMN",
            explanation="合计关系中没有可封闭复算的纯数值列。",
            cell_ids=all_relation_cells,
            row_id=_row_id(table, total_row_index),
        )
    ]


def _ratio_checks(
    table: TableRecord,
    total_checks: list[TableInternalCheck],
) -> list[TableInternalCheck]:
    total_by_cell: dict[str, list[TableInternalCheck]] = defaultdict(list)
    for check in total_checks:
        for cell_id in check.covered_cell_ids:
            total_by_cell[cell_id].append(check)
    checks: list[TableInternalCheck] = []
    for relation in table.relations:
        if relation.relation_type is not TableRelationType.RATIO:
            continue
        cell_id = next(iter(relation.source_cell_ids), "")
        linked = total_by_cell.get(cell_id, [])
        if linked and any(
            check.reason_code
            in {"TOTAL_RECOMPUTED_CONSISTENT", "TOTAL_RECOMPUTED_MISMATCH"}
            for check in linked
        ):
            checks.append(
                TableInternalCheck(
                    check_id=_check_id(table.table_id, "RATIO", cell_id),
                    table_id=table.table_id,
                    relation_type=TableRelationType.RATIO,
                    disposition=TableCheckDisposition.PASS,
                    reason_code="RATIO_INCLUDED_IN_CLOSED_TOTAL",
                    explanation=(
                        "该比例单元格已作为同列封闭分项或合计参与复算；"
                        "未额外假定任意比例组必须等于100%。"
                    ),
                    cell_id=cell_id,
                    source_cell_ids=(cell_id,) if cell_id else (),
                )
            )
        else:
            checks.append(
                TableInternalCheck(
                    check_id=_check_id(table.table_id, "RATIO", cell_id or relation.relation_id),
                    table_id=table.table_id,
                    relation_type=TableRelationType.RATIO,
                    disposition=TableCheckDisposition.UNSUPPORTED,
                    reason_code="RATIO_WITHOUT_CLOSED_PARTITION",
                    explanation=(
                        "源表只给出比例值，没有唯一的分子、分母或封闭分组边界；"
                        "未擅自要求其等于100%，也未生成修订动作。"
                    ),
                    cell_id=cell_id,
                    source_cell_ids=(cell_id,) if cell_id else (),
                )
            )
    return checks


def _duplicate_checks(
    record: ParagraphRecord,
    table: TableRecord,
) -> list[TableInternalCheck]:
    relations = [
        relation
        for relation in table.relations
        if relation.relation_type is TableRelationType.EXACT_DUPLICATE
    ]
    if not relations:
        return []
    row_blocks = _top_level_row_blocks(record, table)
    rows = _cells_by_row(table)
    if not row_blocks:
        covered = tuple(
            dict.fromkeys(cell_id for relation in relations for cell_id in relation.source_cell_ids)
        )
        return [
            TableInternalCheck(
                check_id=_check_id(table.table_id, "DUPLICATE", "unlocatable"),
                table_id=table.table_id,
                relation_type=TableRelationType.EXACT_DUPLICATE,
                disposition=TableCheckDisposition.UNSUPPORTED,
                reason_code="DUPLICATE_ROW_SOURCE_UNLOCATABLE",
                explanation=(
                    "可见单元格存在相同值，但源HTML行未形成一一对应的闭合定位；"
                    "未授权删除任何行。"
                ),
                source_cell_ids=covered,
            )
        ]

    groups: dict[str, list[int]] = defaultdict(list)
    for row in table.rows:
        if row.is_header or row.row_index not in row_blocks:
            continue
        row_cells = rows.get(row.row_index, [])
        if not row_cells or not any(cell.text for cell in row_cells):
            continue
        signature = _SPACE_RE.sub(" ", row_blocks[row.row_index]).strip()
        groups[signature].append(row.row_index)

    checks: list[TableInternalCheck] = []
    duplicate_cell_ids: set[str] = set()
    for row_indexes in groups.values():
        if len(row_indexes) < 2:
            continue
        retained_index = row_indexes[0]
        retained_ids = tuple(cell.cell_id for cell in rows.get(retained_index, []))
        for duplicate_index in row_indexes[1:]:
            duplicate_cells = rows.get(duplicate_index, [])
            target_ids = tuple(cell.cell_id for cell in duplicate_cells)
            duplicate_cell_ids.update((*retained_ids, *target_ids))
            target = row_blocks[duplicate_index]
            checks.append(
                TableInternalCheck(
                    check_id=_check_id(
                        table.table_id,
                        "DUPLICATE_ROW",
                        f"{retained_index}:{duplicate_index}",
                    ),
                    table_id=table.table_id,
                    relation_type=TableRelationType.EXACT_DUPLICATE,
                    disposition=TableCheckDisposition.ISSUE,
                    reason_code="EXACT_ROW_DUPLICATION_CONFIRMED",
                    explanation=(
                        f"逻辑行{duplicate_index + 1}与逻辑行{retained_index + 1}的"
                        "完整HTML及逐单元格内容完全相同，可确定为冗余行。"
                    ),
                    row_id=_row_id(table, duplicate_index),
                    source_cell_ids=retained_ids,
                    target_cell_ids=target_ids,
                    problem_atoms=(
                        HypothesisProblemAtom.EXACT_DUPLICATION,
                        HypothesisProblemAtom.STRUCTURE_DEFECT,
                    ),
                    action_type=RewriteActionType.REPAIR_STRUCTURE,
                    action_anchor=target,
                    target_text=target,
                    target_occurrence=_row_anchor_occurrence(
                        record,
                        table,
                        row_blocks,
                        duplicate_index,
                    ),
                    expected_change=(
                        f"结构错误：移除逻辑行{duplicate_index + 1}这一完整冗余行，"
                        f"保留逻辑行{retained_index + 1}；不得合并、改写或删除其他行。"
                    ),
                )
            )

    for relation in relations:
        relation_ids = tuple(relation.source_cell_ids)
        if set(relation_ids).issubset(duplicate_cell_ids):
            continue
        checks.append(
            TableInternalCheck(
                check_id=_check_id(table.table_id, "DUPLICATE_CELL", relation.relation_id),
                table_id=table.table_id,
                relation_type=TableRelationType.EXACT_DUPLICATE,
                disposition=TableCheckDisposition.UNSUPPORTED,
                reason_code="REPEATED_CELL_NOT_EXACT_ROW_DUPLICATION",
                explanation=(
                    "同列出现相同单元格值，但所在完整行并不完全相同；"
                    "该值可能跨学期、类别或用途合法复现，未授权删除。"
                ),
                source_cell_ids=relation_ids,
            )
        )
    return checks


def _course_attribute_checks(table: TableRecord) -> list[TableInternalCheck]:
    relations = [
        relation
        for relation in table.relations
        if relation.relation_type is TableRelationType.COURSE_ATTRIBUTE
    ]
    cells = {cell.cell_id: cell for cell in table.cells}
    rows = _cells_by_row(table)
    attribute_columns: dict[int, tuple[str, ...]] = {}
    for relation in relations:
        for source_id in relation.source_cell_ids:
            header = cells.get(source_id)
            if header is None:
                continue
            for column in range(header.column_index, header.column_index + header.colspan):
                attribute_columns[column] = tuple(relation.source_cell_ids)
    # A completely blank attribute column produces no COURSE_ATTRIBUTE edge
    # because relation targets intentionally omit empty cells.  The explicit
    # header still determines ownership, so retain it for a missing-value
    # diagnosis without enumerating or guessing the allowed attribute values.
    for header in table.cells:
        if (
            not header.is_header
            or header.row_index not in table.header_row_indices
            or "课程" not in header.text
            or not any(term in header.text for term in ("属性", "性质"))
        ):
            continue
        for column in range(header.column_index, header.column_index + header.colspan):
            attribute_columns.setdefault(column, (header.cell_id,))
    if not attribute_columns:
        return []

    checks: list[TableInternalCheck] = []
    identity_groups: dict[tuple[tuple[int, str], ...], list[tuple[int, tuple[str, ...]]]] = defaultdict(list)
    for row_index in sorted(rows):
        if row_index in table.header_row_indices:
            continue
        row_cells = rows[row_index]
        identity = tuple(
            (cell.column_index, _SPACE_RE.sub(" ", cell.text).strip())
            for cell in row_cells
            if cell.column_index not in attribute_columns and cell.text
        )
        if not identity:
            continue
        values: list[str] = []
        for column, header_ids in sorted(attribute_columns.items()):
            attribute = _covering_cell(rows, row_index, column)
            if attribute is None or not attribute.text:
                covered = tuple(
                    dict.fromkeys(
                        [*header_ids, *[cell.cell_id for cell in row_cells]]
                    )
                )
                checks.append(
                    TableInternalCheck(
                        check_id=_check_id(table.table_id, "COURSE_ATTRIBUTE", f"missing:{row_index}:{column}"),
                        table_id=table.table_id,
                        relation_type=TableRelationType.COURSE_ATTRIBUTE,
                        disposition=TableCheckDisposition.UNSUPPORTED,
                        reason_code="COURSE_ATTRIBUTE_VALUE_MISSING",
                        explanation=(
                            "该数据行的课程属性单元格为空或缺失；源表不能确定应填属性，"
                            "因此仅输出定位诊断，不生成正文值或修订动作。"
                        ),
                        row_id=_row_id(table, row_index),
                        cell_id=attribute.cell_id if attribute is not None else "",
                        source_cell_ids=covered,
                    )
                )
                values.append("")
                continue
            values.append(_SPACE_RE.sub(" ", attribute.text).strip())
            checks.append(
                TableInternalCheck(
                    check_id=_check_id(table.table_id, "COURSE_ATTRIBUTE", attribute.cell_id),
                    table_id=table.table_id,
                    relation_type=TableRelationType.COURSE_ATTRIBUTE,
                    disposition=TableCheckDisposition.PASS,
                    reason_code="COURSE_ATTRIBUTE_PRESENT_AND_PROTECTED",
                    explanation=(
                        "课程属性值已明确归属于表头和当前行；确定性检查只保护该值，"
                        "不枚举属性词表，也不擅自变更必修/选修性质。"
                    ),
                    row_id=_row_id(table, row_index),
                    cell_id=attribute.cell_id,
                    source_cell_ids=tuple(header_ids),
                    target_cell_ids=(attribute.cell_id,),
                    target_text=attribute.text,
                )
            )
        identity_groups[identity].append((row_index, tuple(values)))

    for identity, occurrences in identity_groups.items():
        distinct_values = {values for _, values in occurrences}
        if len(occurrences) < 2 or len(distinct_values) < 2:
            continue
        covered = tuple(
            cell.cell_id
            for row_index, _values in occurrences
            for cell in rows.get(row_index, [])
        )
        checks.append(
            TableInternalCheck(
                check_id=_check_id(table.table_id, "COURSE_ATTRIBUTE", f"conflict:{identity}"),
                table_id=table.table_id,
                relation_type=TableRelationType.COURSE_ATTRIBUTE,
                disposition=TableCheckDisposition.UNSUPPORTED,
                reason_code="COURSE_ATTRIBUTE_CONFLICT_NO_CLOSED_CORRECTION",
                explanation=(
                    "除课程属性外完全相同的行给出了不同属性值。冲突可定位，"
                    "但源表不能证明哪一个值正确；仅诊断，禁止自动改写。"
                ),
                source_cell_ids=covered,
            )
        )
    return checks


def _header_text_by_column(table: TableRecord) -> dict[int, str]:
    labels: dict[int, list[str]] = defaultdict(list)
    for cell in table.cells:
        if not cell.is_header or cell.row_index not in table.header_row_indices:
            continue
        for column in range(cell.column_index, cell.column_index + cell.colspan):
            labels[column].append(cell.text)
    return {
        column: _SPACE_RE.sub(" ", " ".join(values)).strip()
        for column, values in labels.items()
    }


def _support_matrix_checks(table: TableRecord) -> list[TableInternalCheck]:
    relations = [
        relation
        for relation in table.relations
        if relation.relation_type is TableRelationType.SUPPORT_MATRIX
    ]
    header_text = _header_text_by_column(table)
    support_columns = {
        column
        for column, label in header_text.items()
        if any(term in label for term in _SUPPORT_HEADER_TERMS)
    }
    cells = {cell.cell_id: cell for cell in table.cells}
    support_columns.update(
        cells[cell_id].column_index
        for relation in relations
        for cell_id in relation.target_cell_ids
        if cell_id in cells
    )
    if not support_columns:
        return []
    rows = _cells_by_row(table)
    relation_by_row: dict[int, object] = {}
    for relation in relations:
        indexes = {
            cells[cell_id].row_index
            for cell_id in (*relation.source_cell_ids, *relation.target_cell_ids)
            if cell_id in cells
        }
        if len(indexes) == 1:
            relation_by_row[next(iter(indexes))] = relation

    checks: list[TableInternalCheck] = []
    label_groups: dict[tuple[str, ...], list[tuple[int, tuple[tuple[int, str], ...]]]] = defaultdict(list)
    for row_index in sorted(rows):
        if row_index in table.header_row_indices:
            continue
        row_cells = rows[row_index]
        label_cells = [
            cell
            for cell in row_cells
            if cell.column_index not in support_columns and cell.text
        ]
        if not label_cells:
            continue
        support_cells = [
            _covering_cell(rows, row_index, column)
            for column in sorted(support_columns)
        ]
        visible = [cell for cell in support_cells if cell is not None and cell.text]
        valid = [
            cell
            for cell in visible
            if _SPACE_RE.sub("", cell.text).upper() in _SUPPORT_LEVELS
        ]
        covered = tuple(
            dict.fromkeys(
                [
                    *[cell.cell_id for cell in label_cells],
                    *[cell.cell_id for cell in support_cells if cell is not None],
                ]
            )
        )
        if not visible:
            checks.append(
                TableInternalCheck(
                    check_id=_check_id(table.table_id, "SUPPORT_MATRIX", f"missing:{row_index}"),
                    table_id=table.table_id,
                    relation_type=TableRelationType.SUPPORT_MATRIX,
                    disposition=TableCheckDisposition.UNSUPPORTED,
                    reason_code="SUPPORT_MATRIX_ROW_WITHOUT_LEVEL",
                    explanation=(
                        "该支撑矩阵数据行没有可见支撑等级；源表不能推导应填H/M/L，"
                        "因此仅输出定位诊断，不生成修订值。"
                    ),
                    row_id=_row_id(table, row_index),
                    source_cell_ids=covered,
                )
            )
        elif len(valid) != len(visible):
            checks.append(
                TableInternalCheck(
                    check_id=_check_id(table.table_id, "SUPPORT_MATRIX", f"unknown:{row_index}"),
                    table_id=table.table_id,
                    relation_type=TableRelationType.SUPPORT_MATRIX,
                    disposition=TableCheckDisposition.UNSUPPORTED,
                    reason_code="SUPPORT_MATRIX_LEVEL_NOT_INTERPRETABLE",
                    explanation=(
                        "支撑列含有H/M/L以外的非空符号。该符号可能来自另一套量表，"
                        "未硬编码替换或删除。"
                    ),
                    row_id=_row_id(table, row_index),
                    source_cell_ids=covered,
                )
            )
        else:
            relation = relation_by_row.get(row_index)
            relation_ids = (
                tuple(relation.source_cell_ids)
                if relation is not None
                else tuple(cell.cell_id for cell in label_cells)
            )
            checks.append(
                TableInternalCheck(
                    check_id=_check_id(table.table_id, "SUPPORT_MATRIX", f"row:{row_index}"),
                    table_id=table.table_id,
                    relation_type=TableRelationType.SUPPORT_MATRIX,
                    disposition=TableCheckDisposition.PASS,
                    reason_code="SUPPORT_MATRIX_ROW_STRUCTURALLY_COMPLETE",
                    explanation=(
                        "该行具有明确行标签和至少一个可见H/M/L支撑等级；"
                        "检查只确认结构完整性，不评价支撑强弱是否合理。"
                    ),
                    row_id=_row_id(table, row_index),
                    source_cell_ids=relation_ids,
                    target_cell_ids=tuple(cell.cell_id for cell in valid),
                )
            )
        label_signature = tuple(
            _SPACE_RE.sub(" ", cell.text).strip() for cell in label_cells
        )
        mapping = tuple(
            (cell.column_index, _SPACE_RE.sub("", cell.text).upper())
            for cell in valid
        )
        if label_signature and mapping:
            label_groups[label_signature].append((row_index, mapping))

    for label, occurrences in label_groups.items():
        if len(occurrences) < 2 or len({mapping for _, mapping in occurrences}) < 2:
            continue
        covered = tuple(
            cell.cell_id
            for row_index, _mapping in occurrences
            for cell in rows.get(row_index, [])
        )
        checks.append(
            TableInternalCheck(
                check_id=_check_id(table.table_id, "SUPPORT_MATRIX", f"conflict:{label}"),
                table_id=table.table_id,
                relation_type=TableRelationType.SUPPORT_MATRIX,
                disposition=TableCheckDisposition.UNSUPPORTED,
                reason_code="SUPPORT_MATRIX_LABEL_CONFLICT_NO_CLOSED_CORRECTION",
                explanation=(
                    "相同行标签对应不同H/M/L映射。冲突可定位，但当前表不能证明"
                    "哪组映射正确；仅诊断，禁止自动改写。"
                ),
                source_cell_ids=covered,
            )
        )
    return checks


def evaluate_table_internal_checks(record: ParagraphRecord) -> list[TableInternalCheck]:
    """Evaluate every supported deterministic relationship in source order."""

    checks: list[TableInternalCheck] = []
    for table in sorted(record.tables, key=lambda value: value.ordinal):
        totals = _total_checks(record, table)
        checks.extend(totals)
        checks.extend(_ratio_checks(table, totals))
        checks.extend(_duplicate_checks(record, table))
        checks.extend(_course_attribute_checks(table))
        checks.extend(_support_matrix_checks(table))
    return checks


def table_cell_coverage(
    checks: list[TableInternalCheck],
) -> dict[str, TableCellCoverage]:
    """Return direct PASS rows for checked cells not owned by an ISSUE target.

    ISSUE targets are deliberately omitted because their admitted Internal
    contract owns the ledger entry.  Source/component cells of an ISSUE were
    nevertheless checked and receive a direct PASS explanation.
    """

    entries: dict[str, list[TableInternalCheck]] = defaultdict(list)
    issue_targets = {
        cell_id
        for check in checks
        if check.disposition is TableCheckDisposition.ISSUE
        for cell_id in check.target_cell_ids
    }
    for check in checks:
        candidate_ids = (
            check.source_cell_ids
            if check.disposition is TableCheckDisposition.ISSUE
            else check.covered_cell_ids
        )
        for cell_id in candidate_ids:
            if cell_id and cell_id not in issue_targets:
                entries[cell_id].append(check)

    result: dict[str, TableCellCoverage] = {}
    for cell_id, values in entries.items():
        ordered = sorted(
            values,
            key=lambda item: (
                item.disposition is not TableCheckDisposition.UNSUPPORTED,
                item.check_id,
            ),
        )
        reason_parts = [
            f"{item.reason_code}: {item.explanation}"
            for item in ordered
        ]
        result[cell_id] = TableCellCoverage(
            cell_id=cell_id,
            reason="；".join(dict.fromkeys(reason_parts)),
            check_ids=tuple(dict.fromkeys(item.check_id for item in ordered)),
        )
    return result
