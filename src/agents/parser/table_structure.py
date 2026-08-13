"""Deterministic table structure recovery from parser Markdown/HTML.

The external document parser currently represents tables as HTML embedded in
Markdown.  Passing that HTML through as one narrative paragraph destroys row,
column, span, and header ownership.  This module recovers only visible source
structure; it deliberately makes no policy/applicability/rewrite decision.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from html.parser import HTMLParser

from domain import (
    TableCellRecord,
    TableRecord,
    TableRelationRecord,
    TableRelationType,
    TableRowRecord,
)

__all__ = ["extract_table_records"]


_TABLE_TOKEN_RE = re.compile(r"</?table\b[^>]*>", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_NUMERIC_RE = re.compile(r"^[\s\d.,%:+\-–—/]+$")
_TOTAL_RE = re.compile(r"(?:^|\s)(?:合计|小计|总计|总学分|总学时)(?:\s|$)")
_OCCUPATION_HEADER_TERMS = ("职业", "工种", "岗位")
_CODE_HEADER_TERMS = ("代码", "编码")
_SUPPORT_HEADER_TERMS = ("支撑", "指标", "毕业要求")
_SUPPORT_LEVELS = frozenset({"H", "M", "L"})
_MAX_ROWSPAN = 256
_MAX_COLSPAN = 64
_MAX_TABLE_ROWS = 4096
_MAX_CELLS_PER_ROW = 512
_MAX_GRID_COLUMNS = 512


def _text(value: str) -> str:
    return _SPACE_RE.sub(" ", value or "").strip()


def _positive_span(
    attrs: dict[str, str | None], name: str, *, maximum: int
) -> int:
    try:
        return min(maximum, max(1, int(str(attrs.get(name) or "1"))))
    except (TypeError, ValueError):
        return 1


def _table_blocks(text: str) -> list[tuple[int, int, str]]:
    """Return balanced outer table blocks, tolerating an unclosed final table.

    A non-greedy regular expression stops at the first nested ``</table>`` and
    corrupts the outer source span.  A tiny depth scanner is deterministic,
    keeps sequential tables separate, and treats a final missing close tag as
    extending to end-of-paragraph instead of raising.
    """

    blocks: list[tuple[int, int, str]] = []
    depth = 0
    start: int | None = None
    for match in _TABLE_TOKEN_RE.finditer(text or ""):
        token = match.group(0).lstrip()
        closing = token.startswith("</")
        if closing:
            if depth == 0:
                continue
            depth -= 1
            if depth == 0 and start is not None:
                blocks.append((start, match.end(), text[start : match.end()]))
                start = None
            continue
        if depth == 0:
            start = match.start()
        depth += 1
    if depth > 0 and start is not None:
        blocks.append((start, len(text), text[start:]))
    return blocks


class _TableHtmlParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict[str, object]]] = []
        self._row: list[dict[str, object]] | None = None
        self._cell: dict[str, object] | None = None
        self._cell_parts: list[str] = []
        self._table_depth = 0

    def _finish_cell(self) -> None:
        if self._cell is None:
            return
        self._cell["text"] = _text("".join(self._cell_parts))
        if self._row is not None and len(self._row) < _MAX_CELLS_PER_ROW:
            self._row.append(self._cell)
        self._cell = None
        self._cell_parts = []

    def _finish_row(self) -> None:
        self._finish_cell()
        if (
            self._row
            and len(self.rows) < _MAX_TABLE_ROWS
        ):
            self.rows.append(self._row)
        self._row = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lowered = tag.casefold()
        if lowered == "table":
            self._table_depth += 1
            if self._table_depth > 1 and self._cell is not None:
                self._cell_parts.append(" ")
            return
        if self._table_depth != 1:
            if lowered in {"br", "p", "div", "li"} and self._cell is not None:
                self._cell_parts.append(" ")
            return
        if lowered == "tr":
            self._finish_row()
            self._row = []
        elif lowered in {"td", "th"}:
            if self._row is None:
                self._row = []
            # HTMLParser does not implicitly close malformed sibling cells.
            self._finish_cell()
            attr_map = {key.casefold(): value for key, value in attrs}
            self._cell = {
                "rowspan": _positive_span(
                    attr_map, "rowspan", maximum=_MAX_ROWSPAN
                ),
                "colspan": _positive_span(
                    attr_map, "colspan", maximum=_MAX_COLSPAN
                ),
                "explicit_header": lowered == "th",
            }
            self._cell_parts = []
        elif lowered in {"br", "p", "div", "li"} and self._cell is not None:
            self._cell_parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        lowered = tag.casefold()
        if lowered == "table":
            if self._table_depth == 1:
                self._finish_row()
            if self._table_depth > 0:
                self._table_depth -= 1
            return
        if self._table_depth != 1:
            return
        if lowered in {"td", "th"}:
            self._finish_cell()
        elif lowered == "tr":
            self._finish_row()

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell_parts.append(data)

    def finish(self) -> None:
        """Flush a final malformed cell/row after ``feed`` reaches EOF."""

        self._finish_row()


def _caption_before(text: str, start: int) -> str:
    before = text[max(0, start - 500) : start]
    lines = [_text(line) for line in before.splitlines()]
    for line in reversed(lines):
        if not line or line.startswith("<"):
            continue
        return re.sub(r"^#{1,6}\s*", "", line)[:240]
    return ""


def _infer_header_rows(
    raw_rows: list[list[dict[str, object]]],
) -> set[int]:
    explicit = {
        index
        for index, row in enumerate(raw_rows)
        if any(bool(cell.get("explicit_header")) for cell in row)
    }
    if explicit:
        return explicit
    if not raw_rows:
        return set()

    first = raw_rows[0]
    # Two-column key/value tables normally use a row header in every row, not a
    # single global header row.  The first-column headers are assigned later.
    if len(first) <= 2 and all(len(row) <= 2 for row in raw_rows[:8]):
        return set()

    later_values = [
        _text(str(cell.get("text") or ""))
        for row in raw_rows[1:6]
        for cell in row
    ]
    later_has_number = any(_NUMERIC_RE.fullmatch(value) for value in later_values if value)
    first_non_numeric = all(
        not _NUMERIC_RE.fullmatch(_text(str(cell.get("text") or "")))
        for cell in first
        if _text(str(cell.get("text") or ""))
    )
    if first_non_numeric or later_has_number or any(int(cell.get("colspan") or 1) > 1 for cell in first):
        headers = {0}
        # A spanning first row followed by a second row is a deterministic
        # multi-level header shape.
        if len(raw_rows) > 1 and any(int(cell.get("colspan") or 1) > 1 for cell in first):
            headers.add(1)
        return headers
    return set()


def _stable_relation_id(table_id: str, kind: TableRelationType, key: str) -> str:
    digest = hashlib.sha1(f"{table_id}|{kind.value}|{key}".encode()).hexdigest()[:12]
    return f"{table_id}:rel:{digest}"


def _build_relations(
    table_id: str,
    cells: list[TableCellRecord],
    header_rows: set[int],
) -> list[TableRelationRecord]:
    relations: list[TableRelationRecord] = []
    by_column: dict[int, list[TableCellRecord]] = defaultdict(list)
    by_row: dict[int, list[TableCellRecord]] = defaultdict(list)
    for cell in cells:
        by_column[cell.column_index].append(cell)
        by_row[cell.row_index].append(cell)

    # Column headers own the cells beneath their spanned grid columns.
    for header in [cell for cell in cells if cell.is_header and cell.row_index in header_rows]:
        targets = [
            cell.cell_id
            for column in range(header.column_index, header.column_index + header.colspan)
            for cell in by_column[column]
            if cell.row_index > header.row_index and not cell.is_header
        ]
        if targets:
            relations.append(
                TableRelationRecord(
                    relation_id=_stable_relation_id(table_id, TableRelationType.HEADER, header.cell_id),
                    table_id=table_id,
                    relation_type=TableRelationType.HEADER,
                    source_cell_ids=[header.cell_id],
                    target_cell_ids=list(dict.fromkeys(targets)),
                    label=header.text,
                )
            )

    # In two-column key/value shapes, the first visible cell is the row header.
    if by_row and max((len(row) for row in by_row.values()), default=0) <= 2:
        for row_index, row in by_row.items():
            ordered = sorted(row, key=lambda cell: cell.column_index)
            if len(ordered) == 2 and ordered[0].text and not _NUMERIC_RE.fullmatch(ordered[0].text):
                ordered[0].is_header = True
                ordered[1].header_ids = list(dict.fromkeys([*ordered[1].header_ids, ordered[0].cell_id]))
                relations.append(
                    TableRelationRecord(
                        relation_id=_stable_relation_id(table_id, TableRelationType.HEADER, f"row:{row_index}"),
                        table_id=table_id,
                        relation_type=TableRelationType.HEADER,
                        source_cell_ids=[ordered[0].cell_id],
                        target_cell_ids=[ordered[1].cell_id],
                        label=ordered[0].text,
                    )
                )

    for row_index, row in by_row.items():
        labels = [cell for cell in row if _TOTAL_RE.search(cell.text)]
        if labels:
            label_ids = [cell.cell_id for cell in labels]
            targets = [cell.cell_id for cell in row if cell.cell_id not in set(label_ids)]
            relations.append(
                TableRelationRecord(
                    relation_id=_stable_relation_id(table_id, TableRelationType.TOTAL, str(row_index)),
                    table_id=table_id,
                    relation_type=TableRelationType.TOTAL,
                    source_cell_ids=label_ids,
                    target_cell_ids=targets,
                    label=" / ".join(cell.text for cell in labels),
                )
                )

    header_cells = [
        cell for cell in cells if cell.is_header and cell.row_index in header_rows
    ]
    header_text_by_column: dict[int, str] = defaultdict(str)
    for header in header_cells:
        for column in range(header.column_index, header.column_index + header.colspan):
            header_text_by_column[column] = _text(
                f"{header_text_by_column[column]} {header.text}"
            )

    # A code mapping is a visible, same-row relationship only when the table
    # headers jointly identify an occupation/trade/job field and a code field.
    # Cell contents are deliberately not pattern-matched as occupation codes:
    # deciding what a code means or whether it is current belongs downstream.
    occupation_columns = {
        column
        for column, label in header_text_by_column.items()
        if any(term in label for term in _OCCUPATION_HEADER_TERMS)
        and not any(term in label for term in _CODE_HEADER_TERMS)
    }
    code_columns = {
        column
        for column, label in header_text_by_column.items()
        if any(term in label for term in _CODE_HEADER_TERMS)
    }
    table_has_occupation_header = any(
        any(term in label for term in _OCCUPATION_HEADER_TERMS)
        for label in header_text_by_column.values()
    )
    if table_has_occupation_header and occupation_columns and code_columns:
        for row_index, row in by_row.items():
            if row_index in header_rows:
                continue
            sources = [
                cell.cell_id
                for cell in row
                if cell.column_index in occupation_columns and cell.text
            ]
            targets = [
                cell.cell_id
                for cell in row
                if cell.column_index in code_columns and cell.text
            ]
            if sources and targets:
                relations.append(
                    TableRelationRecord(
                        relation_id=_stable_relation_id(
                            table_id, TableRelationType.CODE_MAPPING, str(row_index)
                        ),
                        table_id=table_id,
                        relation_type=TableRelationType.CODE_MAPPING,
                        source_cell_ids=sources,
                        target_cell_ids=targets,
                        label="职业/工种/岗位名称与代码的同一行结构映射",
                    )
                )

    # Support matrices expose their meaning through a support/indicator header
    # and H/M/L values.  Link the row's non-level label cells to those visible
    # levels without interpreting the educational adequacy of the mapping.
    has_support_header = any(
        any(term in label for term in _SUPPORT_HEADER_TERMS)
        for label in header_text_by_column.values()
    )
    if has_support_header:
        for row_index, row in by_row.items():
            if row_index in header_rows:
                continue
            level_cells = [
                cell
                for cell in row
                if _text(cell.text).upper() in _SUPPORT_LEVELS
            ]
            label_cells = [
                cell
                for cell in row
                if cell.text and cell not in level_cells
            ]
            if level_cells and label_cells:
                relations.append(
                    TableRelationRecord(
                        relation_id=_stable_relation_id(
                            table_id, TableRelationType.SUPPORT_MATRIX, str(row_index)
                        ),
                        table_id=table_id,
                        relation_type=TableRelationType.SUPPORT_MATRIX,
                        source_cell_ids=[cell.cell_id for cell in label_cells],
                        target_cell_ids=[cell.cell_id for cell in level_cells],
                        label="支撑矩阵行标签与H/M/L等级的可见结构关系",
                    )
                )

    # Course-attribute columns are auditable ownership edges from their header
    # to each value beneath it.  This remains useful even when the value is
    # unfamiliar; Python does not enumerate or judge possible attributes.
    course_attribute_headers = [
        header
        for header in header_cells
        if "课程" in header.text and any(term in header.text for term in ("属性", "性质"))
    ]
    for header in course_attribute_headers:
        targets = [
            cell.cell_id
            for column in range(header.column_index, header.column_index + header.colspan)
            for cell in by_column[column]
            if cell.row_index > header.row_index and not cell.is_header and cell.text
        ]
        if targets:
            relations.append(
                TableRelationRecord(
                    relation_id=_stable_relation_id(
                        table_id, TableRelationType.COURSE_ATTRIBUTE, header.cell_id
                    ),
                    table_id=table_id,
                    relation_type=TableRelationType.COURSE_ATTRIBUTE,
                    source_cell_ids=[header.cell_id],
                    target_cell_ids=list(dict.fromkeys(targets)),
                    label=header.text,
                )
            )

    for cell in cells:
        if "%" in cell.text:
            relations.append(
                TableRelationRecord(
                    relation_id=_stable_relation_id(table_id, TableRelationType.RATIO, cell.cell_id),
                    table_id=table_id,
                    relation_type=TableRelationType.RATIO,
                    source_cell_ids=[cell.cell_id],
                    label=cell.text,
                )
            )

    # Exact duplicates are deterministic and useful for internal checks.
    for column, column_cells in by_column.items():
        groups: dict[str, list[str]] = defaultdict(list)
        for cell in column_cells:
            normalized = _text(cell.text).casefold()
            if normalized and not cell.is_header:
                groups[normalized].append(cell.cell_id)
        for normalized, ids in groups.items():
            if len(ids) > 1:
                relations.append(
                    TableRelationRecord(
                        relation_id=_stable_relation_id(
                            table_id, TableRelationType.EXACT_DUPLICATE, f"{column}:{normalized}"
                        ),
                        table_id=table_id,
                        relation_type=TableRelationType.EXACT_DUPLICATE,
                        source_cell_ids=ids,
                        label=normalized,
                    )
                )
    return relations


def _table_record(
    paragraph_id: str,
    ordinal: int,
    html: str,
    *,
    caption: str,
    source_start: int,
    source_end: int,
) -> TableRecord:
    parser = _TableHtmlParser()
    parser.feed(html)
    parser.close()
    parser.finish()
    raw_rows = parser.rows
    table_id = f"{paragraph_id}:table:{ordinal}"
    header_rows = _infer_header_rows(raw_rows)

    # Track only the last occupied row per column.  Expanding every
    # rowspan*colspan slot makes a malformed huge span a memory/time bomb.
    occupied_until: dict[int, int] = {}
    rows: list[TableRowRecord] = []
    cells: list[TableCellRecord] = []
    for row_index, raw_row in enumerate(raw_rows):
        column_index = 0
        row_cell_ids: list[str] = []
        for raw_cell in raw_row:
            while (
                column_index < _MAX_GRID_COLUMNS
                and occupied_until.get(column_index, -1) >= row_index
            ):
                column_index += 1
            if column_index >= _MAX_GRID_COLUMNS:
                break
            rowspan = int(raw_cell.get("rowspan") or 1)
            colspan = min(
                int(raw_cell.get("colspan") or 1),
                _MAX_GRID_COLUMNS - column_index,
            )
            cell_id = f"{table_id}:r{row_index}:c{column_index}"
            is_header = bool(raw_cell.get("explicit_header")) or row_index in header_rows
            cells.append(
                TableCellRecord(
                    cell_id=cell_id,
                    table_id=table_id,
                    row_index=row_index,
                    column_index=column_index,
                    text=_text(str(raw_cell.get("text") or "")),
                    rowspan=rowspan,
                    colspan=colspan,
                    is_header=is_header,
                )
            )
            row_cell_ids.append(cell_id)
            occupied_through = row_index + rowspan - 1
            for cc in range(column_index, column_index + colspan):
                occupied_until[cc] = max(
                    occupied_until.get(cc, -1), occupied_through
                )
            column_index += colspan
        rows.append(
            TableRowRecord(
                row_id=f"{table_id}:row:{row_index}",
                table_id=table_id,
                row_index=row_index,
                cell_ids=row_cell_ids,
                is_header=row_index in header_rows,
            )
        )

    relations = _build_relations(table_id, cells, header_rows)
    header_by_column: dict[int, list[str]] = defaultdict(list)
    for cell in cells:
        if cell.is_header and cell.row_index in header_rows:
            for column in range(cell.column_index, cell.column_index + cell.colspan):
                header_by_column[column].append(cell.cell_id)
    for cell in cells:
        if not cell.is_header:
            cell.header_ids = list(
                dict.fromkeys(
                    [*cell.header_ids, *header_by_column.get(cell.column_index, [])]
                )
            )

    return TableRecord(
        table_id=table_id,
        paragraph_id=paragraph_id,
        ordinal=ordinal,
        caption=caption,
        source_start=source_start,
        source_end=source_end,
        header_row_indices=sorted(header_rows),
        rows=rows,
        cells=cells,
        relations=relations,
    )


def extract_table_records(paragraph_id: str, text: str) -> list[TableRecord]:
    """Recover every outer HTML table in one immutable paragraph."""

    records: list[TableRecord] = []
    for ordinal, (source_start, source_end, html) in enumerate(
        _table_blocks(text or ""), start=1
    ):
        records.append(
            _table_record(
                paragraph_id,
                ordinal,
                html,
                caption=_caption_before(text, source_start),
                source_start=source_start,
                source_end=source_end,
            )
        )
    return records
