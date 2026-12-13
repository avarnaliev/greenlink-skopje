"""The measurement of the catalogue and the lookups on Train and dev (B2, #679, 19.11.2026).

    python dev/tools/lookup_eval.py [measure | gold-build | gold-check] [--holdout] [--show]

For every gold place of the Train and dev questions (gold.targets: a cell, row, note, record key or column), it asks:

- covered: does the source's catalogue show the labels of that place (place: the sheet, the row label, the column
  label within the same block; the note number in the notes sheet; the field of a table), and do they match the gold
  labels of lookup_gold.toml (label_key)? A missing one is no_sheet, no_row, no_column, no_note or no_field; one left
  out for the size of the catalogue is sheet_cut or row_cut;
- after the budget: the same over the catalogues of the question's sources after the fitter cuts them to their token
  budget; not_applied without a fitter;
- lookup: does the lookup by the catalogue's labels give exactly that place (check): cited by the gold locator in a
  gold source, with what the source holds there, read here and never through the tools (_expected): a cell's stored
  number (or, without one, its text), a note's text, a record's key, every cell a row lookup gives, a column's values
  (review round 1, 20.11.2026); the reason of a miss is the tool's error kind, a crash by its class, wrong_place,
  wrong_block or wrong_value;
- raw labels: the same lookup by the labels of lookup_gold.toml, as the model would write them from the question.

The gold labels of a cell are read from the raw sheet (raw_labels). The cell's table starts at its label columns:
the run of cells with a text (or a year) nearest to the left of the cell in its row (column A for most sheets, AE
for the second table of a sheet beside the first). The row labels are the texts (or years) of the row from there to
the cell, every label column of it (a code and its name, a year and a service type); the column label is the first
text or year above the cell in its column, in its header row; a marker such as "[x]" and a number that is no year are
passed over. When that heading comes more than once in the column (stacked tables) or in the header row (tables side
by side), the block is the header row's text in the table's first label column (an area such as "Helsinki");
otherwise the block is "" (review round 1, 20.11.2026: the block was always column A). Tables side by side (the
heading comes more than once in the header row) can hold the same blocks, rows and years and differ only in what they
measure, such as a total in GWh and a value per resident in kWh; the table label is then the title over the table:
the first text of the rows above the cell's first heading, from the table's first label column leftwards to the
first label column of the table before it, skipping a text the same rows repeat (a note over every table). The gold
keeps it as `table`, the top level of the column's headings (ColumnLabel.labels run from the top header row down),
so a catalogue matches when its column labels hold it too, and a raw request also asks for the column as
"table|column" (label_key folds "|" to a space); the lookup by the catalogue's labels asks for it the same way, with
the title as the catalogue shows it. Decision of 20.11.2026. Known limits (review round 2): a first table
whose title stands right of its first label column (in B1 over a table from A) gets "", and a second table without
a title of its own then takes that B1 title, which lies left of its first label column. A catalogue matches the gold
labels when its row label is any of the row labels (or, made unique by joining its label columns with " | ", such as
"2025 | Commercial", every part of it is one; decision of 20.11.2026), its column labels hold the column label and,
for a stacked sheet, its block label is the block; the lookup keeps the catalogue's row label as it is. A raw lookup
asks by each row label, with the block (or, without one, with each other label column as the block), and counts when
any request gives the cell (raw_requests). gold-build writes the labels to dev/lookup_gold.toml, which is reviewed
once by eye; gold-check builds them again and compares (exit 1 when they differ). The block and every row label
column were added after the review of the gold file (19.11.2026); row_alt may also hold descriptive text columns of
the row (a status, a measure), so catalogue coverage counts a row label that matches any of them (decision of
20.11.2026).

Twins (decision of 20.11.2026): the other cells of the same sheet, in any column (review round 1), whose raw labels
(block, row labels, column label) are the gold cell's, such as the totals of the two stacked tables of one area. A
twin with the same value (the same stored number to 9 significant digits, or the same text) is the right place too,
checked against its own value; a twin with another value makes the gold place ambiguous_gold, a miss whatever the
lookup gives, and the report lists it.

The tools come from the tool packages through load_toolset (#678), each made once with the run's ToolContext: the
data folder, the reader and tool settings and the cache folder as the config file and the environment give them, the
sources of the questions, and the IndexStore this tool opens for Train and dev; a package not merged yet is
not_available. A cell of a stacked table is right only when the result's Subject.block is the gold block (label_key),
else wrong_block. The value mode of each case is the spec's (dev/questions.toml): "displayed"
is the contract's "shown". The default run reads Train.csv and dev.csv; --holdout reads holdout.csv only. No model is
called and no cloud session is used. It prints per source and overall; --show adds every miss with its reasons.

Exit codes: 0 done, 1 gold-check found differences, 2 a configuration or data error.
"""

import argparse
import json
import math
import os
import sys
import time
import tomllib
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TextIO

from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, load_reader_settings, resolve_cache_dir,
                                 resolve_data_dir)
from genai_skopje.dataset import DataError, Source, TrainExample, load_manifest
from genai_skopje.locators import Cell, Column, Key, Locator, Note, SheetRow, format_locator
from genai_skopje.readers import Input
from genai_skopje.readers.tables import records
from genai_skopje.readers.ods import sheet_rows as ods_rows
from genai_skopje.readers.xlsx import sheet_rows as xlsx_rows
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.sources import source_path
from genai_skopje.tools import (CellLookup, FieldLookup, LookupResult, NoteLookup, RecordLookup, RowLookup,
                                SheetBlock, SourceCatalogue, ToolError, Value, label_key)
from genai_skopje.tools.config import ToolSettings, load_tool_settings
from genai_skopje.tools.registry import TOOL_MODULES, ToolContext, Toolset, load_toolset
from gold import Target, targets
from recipes import SpecError, column, note_text, read_cell
from retrieval_eval import DEV_DIR, _examples

GOLD_FILE = "lookup_gold.toml"
SPEC_FILE = "questions.toml"
NOT_AVAILABLE = "not_available"
NOT_APPLIED = "not_applied"
OK = "ok"
AMBIGUOUS = "ambiguous_gold"
# Two stored numbers are the same value to this relative tolerance: a sum kept twice differs in its last bits.
SAME_VALUE = 1e-9
# The years a heading may be: a whole number in this range is a heading, any other number is data.
YEARS = (1900, 2100)
_STEP = "g"
_LOOKUP_KINDS = {CellLookup: "cell", RowLookup: "row", NoteLookup: "note", RecordLookup: "record",
                 FieldLookup: "field"}
_MODES = {"displayed": "shown", "stored": "stored"}
_COLUMN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class GoldLabel:
    source_id: str
    sheet: str
    cell: str
    # The first label column of the row; the others in row_alt, left to right. row_alt may hold descriptive text
    # columns too (a status, a measure); catalogue coverage counts a match with any of them (20.11.2026).
    row_label: str
    column_label: str
    # Column A of the header row of a stacked table; "" for a sheet of one table.
    block: str = ""
    row_alt: tuple[str, ...] = ()
    # The title of the cell's table among tables side by side; "" for a sheet of one table across.
    table: str = ""


# Gold labels from the raw sheet.

def _split(ref: str) -> tuple[str, int]:
    letters = ref.rstrip("0123456789")
    return letters, int(ref[len(letters):])


def _letters(number: int) -> str:
    text = ""
    while number:
        number, rest = divmod(number - 1, 26)
        text = _COLUMN_LETTERS[rest] + text
    return text


def _number(letters: str) -> int:
    total = 0
    for char in letters:
        total = total * 26 + _COLUMN_LETTERS.index(char) + 1
    return total


def _heading(stored: float | None, shown: str | None) -> str:
    if stored is not None:
        return str(int(stored)) if stored.is_integer() and YEARS[0] <= stored <= YEARS[1] else ""
    text = (shown or "").strip()
    return "" if text.startswith("[") and text.endswith("]") else text


@lru_cache(maxsize=None)
def _grid(path: Path) -> dict[str, dict[int, dict[str, tuple[float | None, str]]]]:
    """Every cell of a workbook as {sheet: {row: {column letters: (stored number or None, shown text)}}}, read once
    with the sheet readers."""
    rows = ods_rows if path.suffix.lower() == ".ods" else xlsx_rows
    grid: dict[str, dict[int, dict[str, tuple[float | None, str]]]] = {}
    for sheet, row, cells in rows(Input.from_path(path), load_reader_settings()):
        grid.setdefault(sheet, {})[row] = {
            _split(item.ref)[0]: (float(item.stored) if isinstance(item.stored, (int, float)) and
                                  not isinstance(item.stored, bool) else None, item.shown) for item in cells}
    return grid


def _start(heading: Callable[[int, int], str], row: int, before: int) -> int | None:
    """The first label column of the table: the run of label cells nearest to the left of a column in a row."""
    start = next((column for column in range(before - 1, 0, -1) if heading(row, column)), None)
    while start is not None and start > 1 and heading(row, start - 1):
        start -= 1
    return start


@lru_cache(maxsize=None)
def raw_labels(path: Path, sheet: str, cell: str) -> tuple[str, tuple[str, ...], str]:
    """(block, row labels, column label) of a cell, read from the sheet itself."""
    letters, row = _split(cell)
    grid = _grid(path).get(sheet, {})

    def heading(at: int, column: int) -> str:
        return _heading(*grid.get(at, {}).get(_letters(column), (None, "")))

    number = _number(letters)
    start = _start(heading, row, number) or 1
    rows = tuple(text for column in range(start, number) if (text := heading(row, column)))
    header = next((above for above in range(row - 1, 0, -1) if heading(above, number)), None)
    if header is None:
        return "", rows, ""
    column_label = heading(header, number)
    repeated = sum(heading(at, number) == column_label for at in grid) > 1 or \
        sum(heading(header, _number(other)) == column_label for other in grid[header]) > 1
    return (heading(header, start) if repeated else ""), rows, column_label


def _title(grid: dict, at: int, column: int) -> str:
    """A text of a title row: a cell with text, no number and no marker."""
    stored, shown = grid.get(at, {}).get(_letters(column), (None, ""))
    text = (shown or "").strip()
    return "" if stored is not None or (text.startswith("[") and text.endswith("]")) else text


@lru_cache(maxsize=None)
def table_label(path: Path, sheet: str, cell: str) -> str:
    """The title over the cell's table when tables stand side by side; "" otherwise or without one."""
    letters, row = _split(cell)
    grid = _grid(path).get(sheet, {})

    def heading(at: int, column: int) -> str:
        return _heading(*grid.get(at, {}).get(_letters(column), (None, "")))

    number = _number(letters)
    header = next((above for above in range(row - 1, 0, -1) if heading(above, number)), None)
    if header is None:
        return ""
    column_label = heading(header, number)
    if sum(heading(header, _number(other)) == column_label for other in grid[header]) < 2:
        return ""
    start = _start(heading, row, number) or 1
    previous = _start(heading, row, start) or 0
    first = min(at for at in grid if heading(at, number))
    for at in sorted(at for at in grid if at < first):
        texts = Counter(_title(grid, at, _number(column)) for column in grid[at])
        for column in range(start, previous, -1):
            text = _title(grid, at, column)
            if text and texts[text] == 1:
                return text
    return ""


def render_gold(labels: Iterable[GoldLabel]) -> str:
    lines = ["# The labels of each gold workbook cell of Train and dev, read from the raw sheet by",
             "# `python dev/tools/lookup_eval.py gold-build` (#679, 19.11.2026); reviewed once by eye, never edited",
             "# by hand: gold-check builds them again and compares."]
    for item in labels:
        lines += ["", "[[cell]]"] + [f"{name} = {json.dumps(_plain(getattr(item, attr)), ensure_ascii=False)}"
                                     for name, attr in (("source", "source_id"), ("sheet", "sheet"), ("cell", "cell"),
                                                        ("table", "table"), ("block", "block"), ("row", "row_label"),
                                                        ("row_alt", "row_alt"), ("column", "column_label"))]
    return "\n".join(lines) + "\n"


def _plain(value: object) -> object:
    return list(value) if isinstance(value, tuple) else value


def parse_gold(text: str) -> dict[tuple[str, str, str], GoldLabel]:
    labels = (GoldLabel(item["source"], item["sheet"], item["cell"], item["row"], item["column"],
                        item.get("block", ""), tuple(item.get("row_alt", [])), item.get("table", ""))
              for item in tomllib.loads(text).get("cell", []))
    return {(label.source_id, label.sheet, label.cell): label for label in labels}


def gold_labels(examples: Iterable[TrainExample], manifest: Mapping[str, Source],
                data_dir: Path) -> list[GoldLabel]:
    places = sorted({(t.source_ids[0], t.locator.sheet, t.locator.cell) for e in examples
                     for t in targets(e, manifest) if isinstance(t.locator, Cell)})
    labels = []
    for source, sheet, cell in places:
        path = source_path(data_dir, manifest[source])
        block, rows, column = raw_labels(path, sheet, cell)
        labels.append(GoldLabel(source, sheet, cell, rows[0] if rows else "", column, block, rows[1:],
                                table_label(path, sheet, cell)))
    return labels


def raw_requests(alias: str, label: GoldLabel) -> list[CellLookup]:
    """The lookups by the gold labels of a cell: each row label, with the block, or without one with no block and
    with each other label column as the block; the column as it is, and under its table's title when it has one."""
    rows = [label.row_label, *label.row_alt]
    blocks = [label.block] if label.block else ["", *label.row_alt]
    columns = [label.column_label] + ([f"{label.table}|{label.column_label}"] if label.table else [])
    return [CellLookup(_STEP, alias, label.sheet, row, column, block) for row in rows for block in blocks
            if block != row for column in columns]


# Where the catalogue shows a gold place.

def _block_of(sheet_blocks: tuple[SheetBlock, ...], row: int) -> SheetBlock | None:
    shown = next((block for block in sheet_blocks if any(label.row == row for label in block.rows)), None)
    if shown is not None:
        return shown
    above = [block for block in sheet_blocks if block.header_rows and min(block.header_rows) <= row]
    return above[-1] if above else None


def _row(catalogue: SourceCatalogue, sheet: str, row: int) -> tuple[str, SheetBlock | None, str]:
    """(reason, block, row label) of a row of a sheet."""
    found = next((item for item in catalogue.sheets if item.name == sheet), None)
    if found is None:
        return ("sheet_cut" if catalogue.cut else "no_sheet"), None, ""
    block = _block_of(found.blocks, row)
    label = next((item.text for item in block.rows if item.row == row), None) if block else None
    if label is None:
        return ("row_cut" if block is not None and block.rows_cut else "no_row"), None, ""
    return OK, block, label


def _row_matches(row_label: str, gold: GoldLabel) -> bool:
    """Whether a catalogue row label is a gold row label, or joins label columns with " | " (a repeated row label
    made unique) whose every part is one; a label cell may hold "|" itself (decision of 20.11.2026)."""
    rows = {label_key(text) for text in (gold.row_label, *gold.row_alt)}
    return label_key(row_label) in rows or all(label_key(part) in rows for part in row_label.split(" | "))


def _cell(catalogue: SourceCatalogue, locator: Cell, gold: GoldLabel | None) -> tuple[str, CellLookup | None]:
    letters, row = _split(locator.cell)
    reason, block, row_label = _row(catalogue, locator.sheet, row)
    if block is None:
        return reason, None
    column = next((item for item in block.columns if item.column == letters), None)
    if column is None or not column.labels:
        return "no_column", None
    heading = column.labels[-1]
    if gold is not None:
        wanted = label_key(gold.column_label)
        matching = [label for label in column.labels if label_key(label) == wanted]
        titles = [label for label in column.labels if gold.table and label_key(label) == label_key(gold.table)]
        if not _row_matches(row_label, gold) or not matching or \
                (gold.block and label_key(block.label) != label_key(gold.block)) or (gold.table and not titles):
            return "label_mismatch", None
        # Under its table's title, as the catalogue shows it, so tables side by side are told apart (20.11.2026).
        heading = f"{titles[0]}|{matching[0]}" if titles else matching[0]
    return OK, CellLookup(_STEP, catalogue.alias, locator.sheet, row_label, heading, block.label)


def _field(catalogue: SourceCatalogue, name: str) -> bool:
    return any(item.name == name for table in catalogue.tables for item in table.fields)


def place(catalogue: SourceCatalogue, locator: Locator | None,
          gold: Mapping[tuple[str, str, str], GoldLabel]) -> tuple[str, object]:
    """(OK and the lookup step by the catalogue's labels, or the reason none can be made)."""
    if catalogue.kind == "unreadable":
        return "source_unreadable", None
    workbook = catalogue.kind == "workbook"
    match locator:
        case None:
            return "unparsed", None
        case Cell() | SheetRow() | Note() if not workbook:
            return "wrong_source_kind", None
        case Key() | Column() if catalogue.kind != "table":
            return "wrong_source_kind", None
        case Cell(sheet, cell):
            return _cell(catalogue, locator, gold.get((catalogue.source_id, sheet, cell)))
        case SheetRow(sheet, row):
            reason, block, label = _row(catalogue, sheet, row)
            return (reason, None) if block is None else (OK, RowLookup(_STEP, catalogue.alias, sheet, label,
                                                                       block.label))
        case Note(sheet, number):
            if catalogue.notes_sheet != sheet or all(note.number != number for note in catalogue.notes):
                return "no_note", None
            return OK, NoteLookup(_STEP, catalogue.alias, sheet, number)
        case Key(name, value):
            return (OK, RecordLookup(_STEP, catalogue.alias, (name, value), name)) if _field(catalogue, name) else \
                ("no_field", None)
        case Column(name):
            return (OK, FieldLookup(_STEP, catalogue.alias, name)) if _field(catalogue, name) else ("no_field", None)
    return "unsupported", None


# Whether a lookup gives exactly the gold place.

def _same(locator: Locator, wanted: Locator) -> bool:
    if isinstance(locator, Key) and isinstance(wanted, Key):
        return locator.field == wanted.field and locator.value.casefold() == wanted.value.casefold()
    return locator == wanted


def _same_value(first: tuple[float | None, str], second: tuple[float | None, str]) -> bool:
    if first[0] is not None and second[0] is not None:
        return math.isclose(first[0], second[0], rel_tol=SAME_VALUE)
    return first == second


def twins(path: Path, sheet: str, cell: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the other cells of the sheet with the cell's raw labels and its value, those with another value); none for a
    cell without a column label."""
    letters, row = _split(cell)
    grid = _grid(path).get(sheet, {})
    labels = raw_labels(path, sheet, cell), table_label(path, sheet, cell)
    if not labels[0][2]:
        return (), ()
    own = grid.get(row, {}).get(letters, (None, ""))
    same: list[str] = []
    other: list[str] = []
    for at in sorted(grid):
        for column in sorted(grid[at], key=_number):
            ref = f"{column}{at}"
            if ref == cell or (raw_labels(path, sheet, ref), table_label(path, sheet, ref)) != labels:
                continue
            (same if _same_value(grid[at][column], own) else other).append(ref)
    return tuple(same), tuple(other)


def _text(value: object) -> str:
    return "" if value is None else str(value)


def _words(value: Value) -> str:
    """The text of a value with its white space collapsed: its stored text, else the text it shows."""
    return " ".join((value.stored if isinstance(value.stored, str) else value.shown).split())


def _cell_holds(value: Value, expected: tuple[float | None, str | None] | None) -> bool:
    """Whether a value is what the cell holds: its stored number, or the text of a cell without one."""
    if expected is None:
        return False
    stored, shown = expected
    return value.stored == stored if stored is not None else value.shown == shown


def check(result: LookupResult | ToolError, target: Target, expected: object, accepted: Mapping | None = None,
          block: str | None = None) -> str:
    """OK, or why the result is not exactly the gold place. `expected` is what the source holds there, as _expected
    reads it (None: not checked); `accepted` the twins with the same value, each with its own (stored, shown);
    `block` the gold block of a cell of a stacked table ("" or None: none)."""
    if isinstance(result, ToolError):
        return f"tool_error:{result.kind}"
    wanted = target.locator
    if isinstance(wanted, Column):
        found = result.series
        if found is None or found.cited.source_id not in target.source_ids or found.cited.locator != wanted:
            return "wrong_place"
        return OK if expected is None or tuple(_text(item) for item in found.values) == expected else "wrong_value"
    if isinstance(wanted, SheetRow):
        if not result.values or not all(v.cited.source_id in target.source_ids and isinstance(v.cited.locator, Cell)
                                        and v.cited.locator.sheet == wanted.sheet and
                                        _split(v.cited.locator.cell)[1] == wanted.row for v in result.values):
            return "wrong_place"
        return OK if expected is None or all(_cell_holds(v, expected.get(_split(v.cited.locator.cell)[0]))
                                             for v in result.values) else "wrong_value"
    accepted = accepted or {}
    if len(result.values) != 1 or result.values[0].cited.source_id not in target.source_ids:
        return "wrong_place"
    found = result.values[0].cited.locator
    if not _same(found, wanted):
        if found not in accepted:
            return "wrong_place"
        expected = accepted[found]
    if block and label_key(result.values[0].subject.block) != label_key(block):
        return "wrong_block"
    if expected is None:
        return OK
    got = result.values[0]
    if isinstance(wanted, Cell):
        return OK if _cell_holds(got, expected) else "wrong_value"
    return OK if _words(got) == " ".join(expected.split()) else "wrong_value"


# The measurement.

@dataclass(frozen=True)
class Outcome:
    target: Target
    file: str
    covered: str
    fitted: str
    lookup: str
    raw: str
    # The twins of a gold cell with another value: the gold place is ambiguous.
    ambiguous: tuple[str, ...] = ()


def read_modes(text: str) -> dict[str, str]:
    """The contract's value mode of each case of the spec."""
    cases = tomllib.loads(text).get("cases", {})
    return {case: _MODES.get(table.get("values"), "stored") for case, table in cases.items()}


def _record_key(path: Path, source: Source, key: Key) -> str | None:
    """The key of the one record whose key field has that value, read with the dev readers; None without one."""
    prefix, rows = records(path, source.original_file)
    name = key.field[len(prefix):] if key.field.startswith(prefix) else key.field
    found = [row for row in rows if _text(row.get(name)) == key.value]
    return _text(found[0][name]) if len(found) == 1 else None


def _expected(target: Target, manifest: Mapping[str, Source], data_dir: Path) -> object:
    """What the source holds at a gold place, read here: a cell's (stored, shown), a note's text (None when the notes
    sheet has no such note), a record's key, a row's cells as {column letters: (stored, shown)}, a column's values as
    texts ("" for an empty one); None when it cannot be read (review round 1, 20.11.2026)."""
    source = manifest[target.source_ids[0]]
    try:
        path = source_path(data_dir, source)
        match target.locator:
            case Cell(sheet, cell):
                return read_cell(path, sheet, cell)
            case Note(sheet, number):
                return note_text(path, sheet, number)
            case SheetRow(sheet, row):
                return dict(_grid(path).get(sheet, {}).get(row, {})) or None
            case Key():
                return _record_key(path, source, target.locator)
            case Column(name):
                # A Column locator names a GeoJSON property with its prefix ("properties.reference"), which
                # recipes.column adds itself; a GeoPackage column is "table.column" (review round 2, 20.11.2026).
                if path.suffix.lower() != ".gpkg":
                    name = name.removeprefix(records(path, source.original_file)[0])
                return tuple(_text(item) for item in column(path, source.original_file, name)[1])
    except (DataError, SpecError):
        return None
    return None


def _twins(target: Target, manifest: Mapping[str, Source], data_dir: Path) -> tuple[dict, tuple[str, ...]]:
    """(the twins with the same value, each with its (stored, shown); the twins with another value)."""
    if not isinstance(target.locator, Cell):
        return {}, ()
    path = source_path(data_dir, manifest[target.source_ids[0]])
    try:
        same, other = twins(path, target.locator.sheet, target.locator.cell)
        return {Cell(target.locator.sheet, ref): read_cell(path, target.locator.sheet, ref) for ref in same}, other
    except (DataError, SpecError):
        return {}, ()


def _run(tools: Toolset, step: object, catalogue: SourceCatalogue, mode: str, target: Target,
         expected: tuple | None) -> str:
    executor = tools.lookups.get(_LOOKUP_KINDS[type(step)])
    if executor is None:
        return NOT_AVAILABLE
    try:
        result = executor(step, catalogue, mode)
    except Exception as error:  # noqa: BLE001 - a crash of a tool is a miss, counted by its class
        return f"crash:{type(error).__name__}"
    return check(result, target, *expected)


def _raw(catalogue: SourceCatalogue, target: Target, gold: Mapping, reason: str,
         step: object) -> tuple[str, list | None]:
    """The lookups by the gold labels of a cell; any other place has no labels of its own to write."""
    if catalogue.kind == "unreadable" or not isinstance(target.locator, Cell):
        return reason, None if step is None else [step]
    label = gold.get((catalogue.source_id, target.locator.sheet, target.locator.cell))
    if label is None:
        return "no_gold", None
    return OK, raw_requests(catalogue.alias, label)


def _run_any(tools: Toolset, steps: list, catalogue: SourceCatalogue, mode: str, target: Target,
             expected: tuple | None) -> str:
    """OK when any of the requests gives the place, else the reason of the first."""
    reasons = []
    for step in steps:
        reasons.append(_run(tools, step, catalogue, mode, target, expected))
        if reasons[-1] == OK:
            return OK
    return reasons[0]


def _catalogues(tools: Toolset, example: TrainExample, manifest: Mapping[str, Source],
                settings: ToolSettings) -> tuple[dict[str, SourceCatalogue], dict[str, SourceCatalogue] | None]:
    catalogues = {source: tools.catalogue(manifest[source], f"S{index}")
                  for index, source in enumerate(example.question.source_ids, 1)}
    if tools.fit is None:
        return catalogues, None
    fitted = tools.fit(tuple(catalogues.values()), settings)
    return catalogues, {item.catalogue.source_id: item.catalogue for item in fitted}


def measure(examples: Iterable[TrainExample], manifest: Mapping[str, Source], data_dir: Path, tools: Toolset,
            gold: Mapping, modes: Mapping[str, str], settings: ToolSettings) -> list[Outcome]:
    outcomes = []
    for example in examples:
        golds = targets(example, manifest)
        catalogues, fitted = _catalogues(tools, example, manifest, settings) if tools.catalogue else ({}, None)
        for target in golds:
            if not target.source_ids:
                outcomes.append(Outcome(target, "(none)", "unparsed", "unparsed", "unparsed", "unparsed"))
                continue
            file = manifest[target.source_ids[0]].original_file
            accepted, ambiguous = _twins(target, manifest, data_dir)
            catalogue = catalogues.get(target.source_ids[0])
            if catalogue is None:
                outcomes.append(Outcome(target, file, *[NOT_AVAILABLE] * 4, ambiguous))
                continue
            covered, step = place(catalogue, target.locator, gold)
            budget = NOT_APPLIED if fitted is None else place(fitted[catalogue.source_id], target.locator, gold)[0]
            label = gold.get((catalogue.source_id, target.locator.sheet, target.locator.cell)) \
                if isinstance(target.locator, Cell) else None
            expected = (_expected(target, manifest, data_dir), accepted, label.block if label else None)
            mode = modes.get(example.question.case_id, "stored")
            raw_reason, raw_steps = _raw(catalogue, target, gold, covered, step)
            lookup = covered if step is None else AMBIGUOUS if ambiguous else \
                _run(tools, step, catalogue, mode, target, expected)
            raw = raw_reason if raw_steps is None else AMBIGUOUS if ambiguous else \
                _run_any(tools, raw_steps, catalogue, mode, target, expected)
            outcomes.append(Outcome(target, file, covered, budget, lookup, raw, ambiguous))
    return outcomes


def _counts(outcomes: list[Outcome]) -> str:
    total = len(outcomes)
    oks = [sum(getattr(o, name) == OK for o in outcomes) for name in ("covered", "fitted", "lookup", "raw")]
    budget = NOT_APPLIED if outcomes and outcomes[0].fitted == NOT_APPLIED else f"{oks[1]}/{total}"
    return f"covered {oks[0]}/{total}, after the budget {budget}, lookup {oks[2]}/{total}, raw labels {oks[3]}/{total}"


def _place_text(target: Target) -> str:
    return "unparsed" if target.locator is None else format_locator(target.locator)


def report(label: str, questions: int, outcomes: list[Outcome], tools: Toolset, seconds: float, show: bool,
           out: TextIO) -> None:
    print(f"Lookup on {label}: {questions} questions, {len(outcomes)} gold places, catalogue "
          f"{'available' if tools.catalogue else NOT_AVAILABLE}, lookups "
          f"{', '.join(sorted(tools.lookups)) or NOT_AVAILABLE}.", file=out)
    for file in sorted({o.file for o in outcomes}):
        own = [o for o in outcomes if o.file == file]
        kinds = Counter("unparsed" if o.target.locator is None else type(o.target.locator).__name__ for o in own)
        print(f"{file}: {len(own)} places ({', '.join(f'{kind} {n}' for kind, n in sorted(kinds.items()))})",
              file=out)
        print(f"  {_counts(own)}", file=out)
    print(f"Overall: {_counts(outcomes)}", file=out)
    ambiguous = [o for o in outcomes if o.ambiguous]
    print(f"Ambiguous gold places: {len(ambiguous)}", file=out)
    for o in ambiguous:
        print(f"  {o.target.question_id} {o.file} {_place_text(o.target)}: also {', '.join(o.ambiguous)} with another "
              f"value", file=out)
    print(f"Seconds: {seconds:.1f}", file=out)
    for o in outcomes if show else []:
        if any(reason != OK for reason in (o.covered, o.fitted, o.lookup, o.raw)):
            print(f"{o.target.question_id} {o.file} {_place_text(o.target)}: catalogue {o.covered}, budget "
                  f"{o.fitted}, lookup {o.lookup}, raw {o.raw}", file=out)


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO, dev_dir: Path = DEV_DIR,
         modules: Sequence[str] = TOOL_MODULES) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/lookup_eval.py")
    parser.add_argument("action", nargs="?", default="measure", choices=("measure", "gold-build", "gold-check"))
    parser.add_argument("--holdout", action="store_true", help="the holdout questions only, for go/no-go")
    parser.add_argument("--show", action="store_true", help="every miss with its reasons")
    args = parser.parse_args(argv)
    gold_file = dev_dir / GOLD_FILE
    try:
        data_dir = resolve_data_dir(environ, config_file)
        manifest = load_manifest(data_dir)
        examples = _examples(data_dir, dev_dir, manifest, args.holdout)
        modes = read_modes((dev_dir / SPEC_FILE).read_text(encoding="utf-8"))
        if args.action != "measure":
            built = gold_labels(examples, manifest, data_dir)
            if args.action == "gold-build":
                gold_file.write_text(render_gold(built), encoding="utf-8", newline="\n")
                print(f"Wrote {len(built)} cells to {gold_file}.", file=out)
                return 0
            have = parse_gold(gold_file.read_text(encoding="utf-8")) if gold_file.is_file() else {}
            want = {(g.source_id, g.sheet, g.cell): g for g in built}
            differ = sum(have.get(key) != want.get(key) for key in set(have) | set(want))
            print(f"{GOLD_FILE} differs from the sources: {differ} cells." if differ else f"{GOLD_FILE} is current.",
                  file=out)
            return 1 if differ else 0
        gold = parse_gold(gold_file.read_text(encoding="utf-8")) if gold_file.is_file() else {}
        readers, retrieval = load_reader_settings(config_file), load_retrieval_settings(config_file)
        settings, cache_dir = load_tool_settings(config_file), resolve_cache_dir(environ, config_file, data_dir)
    except (OSError, ConfigError, DataError, SpecError, tomllib.TOMLDecodeError) as error:
        print(f"Error: {error}", file=out)
        return 2
    start = time.perf_counter()
    sources = {source: manifest[source] for example in examples for source in example.question.source_ids}
    with IndexStore(data_dir, readers, retrieval, cache_dir, settings) as store:
        tools = load_toolset(ToolContext(data_dir, readers, settings, cache_dir, sources, store), modules)
        outcomes = measure(examples, manifest, data_dir, tools, gold, modes, settings)
    report("holdout" if args.holdout else "train + dev", len(examples), outcomes, tools, time.perf_counter() - start,
           args.show, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
