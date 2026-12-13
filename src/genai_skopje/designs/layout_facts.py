"""The `layout` kind: how the workbook is laid out. Which sheet holds the data (its rows of data and filled columns with
values and the range), the declared extent and the formatted empty cells compared with the data range (empty formatted rows
below the data, columns inside the extent with no value), the sheets with no values, and the blank cells inside a named
range or the data range."""

from genai_skopje.designs.entities import Part, cue, stems_of
from genai_skopje.designs.load import (WORKBOOK, Design, SheetLayout, Table, column_letters, column_number,
                                       sheet_row_ref)
from genai_skopje.designs.render import fact, listing, plural, span_text
from genai_skopje.designs.words import Words
from genai_skopje.gtfs.facts import Fact


def _data_table(design: Design, part: Part) -> Table | None:
    """The workbook table the part is about: the sheet it names, else the primary table when it is a workbook sheet,
    else the first workbook sheet that qualifies."""
    sheets = [item for item in design.tables if item.kind == WORKBOOK]
    named = next((item for item in sheets if item.sheet in part.m.sheets), None)
    return named or next(iter(sheets), None)


def _bounds(layout: SheetLayout) -> tuple[int, int, int, int]:
    """(first column, first row, last column, last row) of the cells with a value (a sheet of a table has some)."""
    rows = [row for row, _ in layout.values]
    columns = [column for _, column in layout.values]
    return min(columns), min(rows), max(columns), max(rows)


def _rows_cited(layout: SheetLayout, rows: list[int]) -> list:
    """The first and the last of the rows that hold a value (a place that is empty cannot be cited)."""
    wanted = sorted(set(rows) & {row for row, _ in layout.values})
    return [sheet_row_ref(layout, row) for row in dict.fromkeys(wanted[:1] + wanted[-1:])]


def data_sheet(table: Table, layout: SheetLayout) -> Fact:
    first, last = table.letters[0], table.letters[-1]
    last_row = table.rows[-1].number
    span = f"{first}{table.header_row}:{last}{last_row}"
    samples, columns = len(table.rows), len(table.columns)
    sentence = (f"The data are on sheet {table.sheet} of {table.name}: {plural(samples, 'row')} of data and "
                f"{plural(columns, 'filled column')}, in the range {span}, with the column names in row "
                f"{table.header_row}.")
    refs = [sheet_row_ref(layout, table.header_row), sheet_row_ref(layout, table.rows[0].number),
            sheet_row_ref(layout, last_row)]
    return fact("layout data sheet", sentence, refs, (table.sheet, str(samples), str(columns), span))


def _below_and_empty(table: Table, layout: SheetLayout) -> tuple[list[int], list[int]]:
    """(the empty formatted rows below the data, the columns inside the extent with no value)."""
    first_column, _, last_column, _ = _bounds(layout)
    below = sorted(row for row in layout.styled_rows if row > table.rows[-1].number)
    low_column = min([first_column, *(layout.styled_columns), *([layout.dimension[0]] if layout.dimension else [])])
    high_column = max([last_column, *(layout.styled_columns), *([layout.dimension[2]] if layout.dimension else [])])
    held = {column for _, column in layout.values}
    return below, [column for column in range(low_column, high_column + 1) if column not in held]


def _clauses(below: list[int], empty: list[int]) -> tuple[str, str, str, str]:
    """(the clause of the rows below, their span, the clause of the empty columns, their letters); "none" for no span."""
    if below:
        rows_text = f"{below[0]} to {below[-1]}" if below[0] != below[-1] else str(below[0])
        rows = f"{plural(len(below), 'empty formatted row')} below the data hold no value (rows {rows_text})"
    else:
        rows_text, rows = "none", "no empty formatted row lies below the data"
    if empty:
        columns = span_text(empty, column_letters)
        cols = f"{plural(len(empty), 'column')} inside the extent have no value ({columns})"
    else:
        columns, cols = "none", "every column inside the extent holds a value"
    return rows, rows_text, cols, columns


def extent(table: Table, layout: SheetLayout) -> Fact:
    data_range = f"{table.letters[0]}{table.header_row}:{table.letters[-1]}{table.rows[-1].number}"
    declared = layout.dimension_text
    below, empty = _below_and_empty(table, layout)
    rows, rows_text, cols, _ = _clauses(below, empty)
    shown = f"the extent {declared}" if declared else "no extent"
    sentence = f"Sheet {table.sheet} declares {shown}; the data range is {data_range}; {rows}; {cols}."
    keys = (declared, str(len(below)), rows_text if below else "", str(len(empty)))
    return fact("layout extent", sentence, [sheet_row_ref(layout, table.rows[-1].number)], [item for item in keys if item])


def other_sheets(design: Design, table: Table, layout: SheetLayout, w: Words) -> Fact | None:
    sheets = [item for item in design.sheets if item.key == layout.key]
    if len(sheets) < 2:
        return None
    parts, empty = [], []
    for item in sheets:
        if item is layout:
            parts.append(f"{item.name} (the data)")
            continue
        rows = item.value_rows
        if rows:
            parts.append(f"{item.name} ({plural(len(rows), 'row')} with values)")
        else:
            empty.append(item.name)
            parts.append(f"{item.name} (no values)")
    sentence = (f"The workbook {table.name} has {plural(len(sheets), 'sheet')}: {listing(parts, w.list_limit)}; "
                f"{plural(len(empty), 'sheet')} with no value" + (f" ({', '.join(empty)})." if empty else "."))
    refs = [sheet_row_ref(item, item.value_rows[0]) for item in sheets if item.value_rows and item is not layout]
    return fact("layout other sheets", sentence, refs[:w.refs_per_fact], (str(len(sheets)), str(len(empty)), *empty[:2]))


def blank_cells(table: Table, layout: SheetLayout, chosen, with_extent: bool = False) -> Fact:
    """The blank cells inside a named range of the sheet, or inside the data range when `chosen` is None; with
    `with_extent` the same fact also says the empty formatted rows below the data and the columns with no value."""
    if chosen is None:
        first_column, last_column = layout_columns(table)
        first_row, last_row = table.header_row, table.rows[-1].number
        text = f"{table.letters[0]}{table.header_row}:{table.letters[-1]}{last_row}"
    else:
        first_column, last_column = sorted((chosen.first_column, chosen.last_column))
        rows = layout.value_rows
        first_row = chosen.first_row if chosen.first_row is not None else min(rows)
        last_row = chosen.last_row if chosen.last_row is not None else max(rows)
        first_row, last_row = sorted((first_row, last_row))
        text = chosen.text
    total = (last_column - first_column + 1) * (last_row - first_row + 1)
    held = sum(1 for row, column in layout.values if first_row <= row <= last_row and first_column <= column <= last_column)
    blank = total - held
    sentence = (f"Inside the range {text} of sheet {table.sheet}, {blank} of {total} cells are blank and {held} hold a "
                f"value")
    keys = (text, f"{blank} of {total}")
    if with_extent:
        rows, rows_text, cols, columns = _clauses(*_below_and_empty(table, layout))
        sentence += f"; {rows}; {cols}"
        keys = (f"{blank} of {total}", rows_text, columns)
    sentence += "."
    refs = _rows_cited(layout, [row for row, column in layout.values
                                if first_row <= row <= last_row and first_column <= column <= last_column])
    return fact("layout blank cells", sentence, refs, keys)


def layout_columns(table: Table) -> tuple[int, int]:
    columns = [column_number(item) for item in table.letters]
    return min(columns), max(columns)


def layout(design: Design, part: Part, w: Words) -> list[Fact]:
    """The facts of the layout kind; the one the part asks for first (blank cells when it names a range or asks about
    blank cells, the extent when it asks about formatting, else the data sheet)."""
    table = _data_table(design, part)
    if table is None:
        return []
    sheet = design.layout_of(table)
    if sheet is None:  # pragma: no cover - a table always comes from a sheet of the layout
        return []
    stems = stems_of(part.text)
    # A named range with a word of the rows below or of other columns: the first fact answers all of it.
    wide = bool(part.m.ranges) and cue(part.text, stems, w.range_extent_words)
    found: dict[str, list[Fact]] = {
        "data": [data_sheet(table, sheet)], "extent": [extent(table, sheet)],
        "other": [item] if (item := other_sheets(design, table, sheet, w)) else [],
        "blank": [blank_cells(table, sheet, item, index == 0 and wide)
                  for index, item in enumerate(part.m.ranges[:w.max_pairs])] or [blank_cells(table, sheet, None)]}
    order = ["data", "extent", "other", "blank"]
    asked_data = cue(part.text, stems, w.data_words)
    if part.m.ranges:
        order = ["blank", *(item for item in order if item != "blank")]
    elif cue(part.text, stems, w.extent_words) and not asked_data:
        order = ["extent", *(item for item in order if item != "extent")]
    elif cue(part.text, stems, w.blank_words) and not asked_data:
        order = ["blank", *(item for item in order if item != "blank")]
    return [item for key in order for item in found.get(key, [])]
