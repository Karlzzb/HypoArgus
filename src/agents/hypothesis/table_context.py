"""Deterministic table context and hypothesis target localization.

The Hypothesis model still reviews one source-owned paragraph at a time.  A
paragraph may, however, own several tables and hundreds of independently
addressable rows/cells.  This module keeps those structural units visible
without adding one LLM call per cell: it serializes the parser-owned grid for
the model and maps admitted verbatim target spans back to stable table IDs.

Only source structure is inferred here.  Whether a cell is semantically
correct, applicable, or useful remains a model/Judgment responsibility.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass

from domain import HypothesisContract, ParagraphRecord, TableCellRecord, TableRecord

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\u4e00-\u9fffA-Za-z0-9]+")


@dataclass(frozen=True, slots=True)
class CoverageUnit:
    """One source-owned unit that must appear in the Coverage Ledger."""

    content_unit_id: str
    paragraph_id: str
    unit_kind: str
    table_id: str = ""
    row_id: str = ""
    cell_id: str = ""
    parent_unit_id: str = ""


def _plain(value: str) -> str:
    return _SPACE_RE.sub(
        " ", html.unescape(_TAG_RE.sub(" ", str(value or "")))
    ).strip()


def _norm(value: str) -> str:
    return _NON_WORD_RE.sub("", _plain(value)).casefold()


def _row_id(table: TableRecord, row_index: int) -> str:
    for row in table.rows:
        if row.row_index == row_index:
            return row.row_id
    return f"{table.table_id}:row:{row_index}"


def coverage_units(record: ParagraphRecord) -> list[CoverageUnit]:
    """Enumerate paragraph, table, row and cell units in stable source order."""

    units = [
        CoverageUnit(
            content_unit_id=record.paragraph_id,
            paragraph_id=record.paragraph_id,
            unit_kind="PARAGRAPH",
        )
    ]
    for table in sorted(record.tables, key=lambda value: value.ordinal):
        units.append(
            CoverageUnit(
                content_unit_id=table.table_id,
                paragraph_id=record.paragraph_id,
                unit_kind="TABLE",
                table_id=table.table_id,
                parent_unit_id=record.paragraph_id,
            )
        )
        for row in sorted(table.rows, key=lambda value: value.row_index):
            units.append(
                CoverageUnit(
                    content_unit_id=row.row_id,
                    paragraph_id=record.paragraph_id,
                    unit_kind="ROW",
                    table_id=table.table_id,
                    row_id=row.row_id,
                    parent_unit_id=table.table_id,
                )
            )
        for cell in sorted(
            table.cells,
            key=lambda value: (value.row_index, value.column_index, value.cell_id),
        ):
            row_id = _row_id(table, cell.row_index)
            units.append(
                CoverageUnit(
                    content_unit_id=cell.cell_id,
                    paragraph_id=record.paragraph_id,
                    unit_kind="CELL",
                    table_id=table.table_id,
                    row_id=row_id,
                    cell_id=cell.cell_id,
                    parent_unit_id=row_id,
                )
            )
    return units


def table_context_json(record: ParagraphRecord) -> str:
    """Return compact parser-owned table context for the Hypothesis prompt.

    The source paragraph remains the verbatim truth source.  This projection
    adds coordinates, headers and deterministic relations so a short cell such
    as an occupation code is not interpreted without its row/column context.
    """

    payload: list[dict[str, object]] = []
    for table in sorted(record.tables, key=lambda value: value.ordinal):
        cells_by_id = {cell.cell_id: cell for cell in table.cells}
        rows = []
        for row in sorted(table.rows, key=lambda value: value.row_index):
            row_cells = [
                cells_by_id[cell_id]
                for cell_id in row.cell_ids
                if cell_id in cells_by_id
            ]
            rows.append(
                {
                    "row_id": row.row_id,
                    "row_index": row.row_index,
                    "is_header": row.is_header,
                    "cells": [
                        {
                            "cell_id": cell.cell_id,
                            "column_index": cell.column_index,
                            "text": cell.text,
                            "is_header": cell.is_header,
                            "header_ids": list(cell.header_ids),
                            "rowspan": cell.rowspan,
                            "colspan": cell.colspan,
                        }
                        for cell in row_cells
                    ],
                }
            )
        payload.append(
            {
                "table_id": table.table_id,
                "caption": table.caption,
                "page_number": table.page_number,
                "header_row_indices": list(table.header_row_indices),
                "rows": rows,
                "relations": [
                    relation.model_dump(mode="json") for relation in table.relations
                ],
            }
        )
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _matching_cells(
    table: TableRecord,
    *,
    anchor: str,
    fact_atoms: list[str],
) -> tuple[list[TableCellRecord], list[TableCellRecord]]:
    anchor_norm = _norm(anchor)
    fact_norms = [value for value in (_norm(item) for item in fact_atoms) if value]
    exact: list[TableCellRecord] = []
    contained: list[TableCellRecord] = []
    for cell in table.cells:
        cell_norm = _norm(cell.text)
        if not cell_norm:
            continue
        if cell_norm == anchor_norm or cell_norm in fact_norms:
            exact.append(cell)
            continue
        if (
            len(cell_norm) >= 3
            and anchor_norm
            and cell_norm in anchor_norm
        ) or any(
            len(value) >= 3 and (cell_norm in value or value in cell_norm)
            for value in fact_norms
        ):
            contained.append(cell)
    return exact, contained


def enrich_contract_table_targets(
    contract: HypothesisContract,
    record: ParagraphRecord,
) -> HypothesisContract:
    """Attach stable table/row/cell coordinates to admitted target spans.

    Ambiguity is kept visible: a span covering several rows receives only a
    table ID, while an exact repeated cell uses the span occurrence to select
    the corresponding source cell.  No semantic guess is made.
    """

    if not record.tables or not contract.target_spans:
        return contract
    updated = []
    for span in contract.target_spans:
        if span.cell_id or span.row_id or span.table_id:
            updated.append(span)
            continue
        table_matches: list[
            tuple[TableRecord, list[TableCellRecord], list[TableCellRecord]]
        ] = []
        anchor_norm = _norm(span.anchor_text)
        for table in record.tables:
            source_text = record.original_content[table.source_start : table.source_end]
            source_norm = _norm(source_text)
            exact, contained = _matching_cells(
                table,
                anchor=span.anchor_text,
                fact_atoms=span.target_fact_atoms,
            )
            source_hit = bool(
                anchor_norm
                and source_norm
                and (
                    anchor_norm in source_norm
                    or (len(source_norm) >= 4 and source_norm in anchor_norm)
                )
            )
            if source_hit or exact or contained:
                table_matches.append((table, exact, contained))
        if len(table_matches) != 1:
            updated.append(span)
            continue
        table, exact, contained = table_matches[0]
        chosen_cell: TableCellRecord | None = None
        candidates = exact or contained
        if exact:
            exact_anchor = [cell for cell in exact if _norm(cell.text) == anchor_norm]
            ordered_exact = exact_anchor or exact
            if len(ordered_exact) == 1:
                chosen_cell = ordered_exact[0]
            elif 1 <= span.occurrence <= len(ordered_exact):
                chosen_cell = ordered_exact[span.occurrence - 1]
        elif len(contained) == 1:
            chosen_cell = contained[0]

        table_id = table.table_id
        row_id = ""
        cell_id = ""
        if chosen_cell is not None:
            row_id = _row_id(table, chosen_cell.row_index)
            cell_id = chosen_cell.cell_id
        elif candidates:
            row_indexes = {cell.row_index for cell in candidates}
            if len(row_indexes) == 1:
                row_id = _row_id(table, next(iter(row_indexes)))
        updated.append(
            span.model_copy(
                update={
                    "table_id": table_id,
                    "row_id": row_id,
                    "cell_id": cell_id,
                }
            )
        )
    contract.target_spans = updated
    return contract


def contract_targets_unit(contract: HypothesisContract, unit: CoverageUnit) -> bool:
    """Return whether a contract has a span at or below ``unit``."""

    if unit.unit_kind == "PARAGRAPH":
        return contract.paragraph_id == unit.paragraph_id
    for span in contract.target_spans:
        # Respect the most precise coordinate supplied by the contract.  A
        # cell-level defect still targets its owning row/table aggregate, but
        # must not make every sibling cell in the table look directly covered.
        if unit.unit_kind == "TABLE":
            if span.table_id and span.table_id == unit.table_id:
                return True
            continue
        if unit.unit_kind == "ROW":
            if span.row_id and span.row_id == unit.row_id:
                return True
            if not span.row_id and not span.cell_id and span.table_id == unit.table_id:
                return True
            continue
        if unit.unit_kind == "CELL":
            if span.cell_id:
                if span.cell_id == unit.cell_id:
                    return True
                continue
            if span.row_id:
                if span.row_id == unit.row_id:
                    return True
                continue
            if span.table_id and span.table_id == unit.table_id:
                return True
    return False


__all__ = [
    "CoverageUnit",
    "contract_targets_unit",
    "coverage_units",
    "enrich_contract_table_targets",
    "table_context_json",
]
