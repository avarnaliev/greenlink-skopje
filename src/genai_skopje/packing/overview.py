"""The overview of a sheet (package V2, 16.11.2026): a line with its name, row count and title, then for each block
its header row and its rows, each with its label, the text column A shows and the projected cells:

    [S1 sheet Results, 66 rows] Water use (ML)
    columns of row 2: A=Area | Z=2031 | AA=2032
    [E7] row 9: A=Total | Z=4,273 (stored 4273.2) | AA=4,419 (stored 4418.93)

The projection of a block: the columns, outside A, whose heading holds a word or an ID token of the question (a year
stored as a number in the header too), at most projection_max_columns in column order; without one, the rows show
column A only. The rows: those whose column-A label holds a word or ID of the question; else those of the blocks
whose label does (such as a block per city); else all; at most projection_max_rows, the rest dropped and counted.

A row is labelled E<n> and each projected cell E<n>:<COL>, cited as that cell; a row whose sheet name cannot be
written as a row locator gets only its cell labels, and nothing is labelled that cannot be cited. A row is never
cut: it fits whole within overview_max_tokens and the evidence budget, or it is dropped and counted. The header line
of a block goes with its first row that fits, and the sheet's first line with its first row: a sheet none of whose
rows fits gives nothing and is not shown; one without rows to show gives its first line alone (review round 1,
16.11.2026).

A hit on a sheet row gives that row whole, apart from any overview (hit_row; review round 4, 16.11.2026):

    [E7] S1 Results row 9: A[Area]=Total | AA[2032]=4,419 (stored 4418.93) | B[2010]=3,150 | …
"""

from collections.abc import Mapping

from genai_skopje.locators import Cell, SheetRow, can_format
from genai_skopje.packing.config import PackingSettings
from genai_skopje.packing.model import Label, SourceAlias
from genai_skopje.packing.overflow import Evidence
from genai_skopje.packing.shapes import CUT
from genai_skopje.packing.tokens import estimate_tokens
from genai_skopje.packing.workbook import COLUMN_A, Block, SheetMap, row_place
from genai_skopje.retrieval.query import Query, id_tokens, words


def matches(text: str, query: Query) -> bool:
    tokens = set(words(text)) | set(id_tokens(text, 1))
    return any(term in tokens for term in query.terms + query.ids)


def projection(block: Block, query: Query, settings: PackingSettings) -> list[str]:
    found = [column for column, heading in block.headings.items() if column != COLUMN_A and matches(heading, query)]
    return found[:settings.projection_max_columns]


def _rows(sheet: SheetMap, query: Query) -> list[tuple[Block, int]]:
    rows = [(block, row) for block in sheet.blocks() for row in block.rows]
    by_label = [(block, row) for block, row in rows if matches(sheet.labels.get(row, ""), query)]
    by_block = [(block, row) for block, row in rows if matches(block.label, query)]
    return by_label or by_block or rows


def header_line(block: Block, columns: list[str]) -> str:
    """The line of a block's header row; none for the rows of a sheet without a header."""
    if block.header is None:
        return ""
    return f"columns of row {block.header}: " + " | ".join(f"{column}={block.headings[column]}"
                                                            for column in [COLUMN_A] + columns
                                                            if column in block.headings) + "\n"


def row_line(alias: SourceAlias, sheet: SheetMap, row: int, columns: list[str],
             label: str) -> tuple[str, list[Label]] | None:
    """The line of a row and its labels: the row's and those of its cells in `columns`; None when it shows
    nothing."""
    cells = sheet.cells[row]
    text = " | ".join(f"{column}={cells[column]}" for column in [COLUMN_A] + columns if column in cells)
    if not text:
        return None
    labels = []
    locator = SheetRow(sheet.name, row)
    if sheet.citable and can_format(locator):
        labels.append(Label(label, alias.source_id, alias.file, locator, text))
    for column in (column for column in columns if column in cells):
        cell = Cell(sheet.name, f"{column}{row}")
        if can_format(cell):
            labels.append(Label(f"{label}:{column}", alias.source_id, alias.file, cell, cells[column]))
    return (f"[{label}] " if labels else "") + f"row {row}: {text}\n", labels


def overview(alias: SourceAlias, sheet: SheetMap, query: Query, evidence: Evidence, settings: PackingSettings) -> bool:
    """Adds the overview of a sheet; False when none of its rows fits (or, without rows to show, its first line)."""
    used = 0

    def add(block: str, labels: list[Label]) -> bool:
        nonlocal used
        before = evidence.tokens
        if not evidence.add(block, labels, cap=settings.overview_max_tokens - used):
            return False
        used += evidence.tokens - before
        return True

    title = f"[{alias.alias} sheet {sheet.name}, {sheet.rows} rows]" + (f" {sheet.title}" if sheet.title else "")
    title += "\n"
    rows = _rows(sheet, query)
    lines = []
    for block, row in rows[:settings.projection_max_rows]:
        columns = projection(block, query, settings)
        line = row_line(alias, sheet, row, columns, evidence.peek())
        if line is not None:
            lines.append((block, columns, row))
    if not lines:
        return add(title, [])
    evidence.dropped += max(0, len(rows) - settings.projection_max_rows)
    shown, current = False, None
    for block, columns, row in lines:
        header = header_line(block, columns) if block is not current else ""
        line = row_line(alias, sheet, row, columns, evidence.peek())
        if add(("" if shown else title) + header + line[0], line[1]):
            shown, current = True, block
    return shown


def row_number(labels: Mapping[str, Label], source_id: str, sheet: str, row: int) -> int | None:
    """The E number a row of a sheet already has, from its own label or a label of one of its cells."""
    for label in labels.values():
        place = row_place(label.locator)
        if label.label.startswith("E") and label.source_id == source_id and place and place[:2] == (sheet, row):
            return int(label.label[1:].partition(":")[0])
    return None


def hit_row(alias: SourceAlias, sheet: SheetMap, row: int, block: Block | None, query: Query, evidence: Evidence,
            settings: PackingSettings) -> None:
    """A hit on a sheet row gives the whole row, whether or not its header was found (the owner's decision of
    16.11.2026, review round 4): every cell as COL=value, with its heading as context where the row's block has one
    ("B[Loans]=1"), each under its own label E<n>:<COL> cited as that cell. Column A comes first, then the columns
    whose heading holds a word of the question, then the rest in column order; at most hit_row_max_cells cells
    within piece_max_tokens, the rest cut with "… N more". A row labelled before keeps its number."""
    cells = sheet.cells[row]
    headings = block.headings if block is not None else {}
    matched = [column for column in cells if column != COLUMN_A and matches(headings.get(column, ""), query)]
    order = [column for column in cells if column == COLUMN_A] + matched + [
        column for column in cells if column != COLUMN_A and column not in matched]
    known = row_number(evidence.labels, alias.source_id, sheet.name, row)
    number = known or evidence.number + 1
    head = f"[E{number}] {alias.alias} {sheet.name} row {row}: "
    parts = [f"{column}" + (f"[{headings[column]}]" if headings.get(column) else "") + f"={cells[column]}"
             for column in order[:settings.hit_row_max_cells]]

    def line(count: int) -> str:
        left = len(order) - count
        return " | ".join(parts[:count] + ([f"{CUT} {left} more"] if left else []))

    # The most cells whose whole line, with its cut mark and line end, fits piece_max_tokens; at least one (review
    # round 5, 16.11.2026). A shorter line may hold more cells, as the mark goes once none is left.
    count = next((count for count in range(len(parts), 0, -1)
                  if estimate_tokens(head + line(count) + "\n", settings) <= settings.piece_max_tokens), 1)
    shown_columns, left, text = order[:count], len(order) - count, line(count)
    labels = []
    locator = SheetRow(sheet.name, row)
    if known is None and sheet.citable and can_format(locator):
        labels.append(Label(f"E{number}", alias.source_id, alias.file, locator, text))
    for column in shown_columns:
        cell = Cell(sheet.name, f"{column}{row}")
        if f"E{number}:{column}" not in evidence.labels and can_format(cell):
            labels.append(Label(f"E{number}:{column}", alias.source_id, alias.file, cell, cells[column]))
    evidence.add(head + text + "\n", labels, cut=left > 0, numbered=known is None)
