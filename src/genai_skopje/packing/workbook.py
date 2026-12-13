"""The map of a workbook (package V2, 16.11.2026): its sheets in workbook order, each with its cells, title, header
rows, blocks and row labels, from one pass over the pieces of its reader (through the readers' cache when there is
one).

A row piece holds a line "<ref>: <text>" per cell with a value; a line that does not start with a reference of that
row goes on with the cell before it (a cell of several lines), and a piece that goes on from the one before joins it
without a break. A cell's text is what the program shows, with the stored value after it where they differ:
"4,763 (stored 4762.815394)"; both are kept.

Header rows (the owner's decisions of 16.11.2026). A block starts at the first row of the sheet, a row after one
or more empty rows, or a row after sparse rows (titles and notes: fewer cells than header_min_fill_share of the
widest row between the same empty rows, the share a header needs) that follow such a start; a sparse row inside a
block starts nothing. (a) The first header is the first block start with at least header_min_fill_share of the
cells of the widest row; after it (b) a block start whose cells outside column A are at least header_min_text_share
text, with two or more text cells, none repeated (a row of "[z]" markers or a note "4 | text" is data; decision of
16.11.2026), or (c) any row that repeats at least header_repeat_min_share of the shown headings of any earlier
header outside column A, each in its column, such as tables stacked by area under the same years, but not one that
repeats the row above it; the earlier headers are kept as their distinct kinds with an index, so each row costs
only its own cells (review round 5, 16.11.2026). An earlier header counts once a data row follows it, and at most
header_repeat_max_kinds kinds share one heading (review round 6, 16.11.2026). A candidate is never a header when a text value of it comes again
in its column in a row below it that is not the same row, up to the next empty row and at most header_scan_max_rows
rows: a long table without a header ("North | Energy | GWh | 2031 | 123") has none. A header whose block has no
data row is data. The rows before the first header are the title; each header starts a block that runs to the next
one, and a sheet without a header is one block of data rows without one. Each step is one pass over the rows
(review round 4, 16.11.2026): a sheet of 60,000 rows is mapped in seconds.

As the readers resolve it, a cited sheet name names the first sheet of that name: a later sheet with the same name,
seen when the name comes back after another sheet or its row numbers start again, is left out. A sheet over
sheet_max_cells keeps its row count only.
"""

import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Source
from genai_skopje.locators import Cell, Locator, SheetRow
from genai_skopje.packing.config import PackingSettings
from genai_skopje.packing.shapes import CUT
from genai_skopje.readers import Piece
from genai_skopje.readers.dispatch import read_source
from genai_skopje.readers.numfmt import NOT_SHOWN

COLUMN_A = "A"
_LINE = re.compile(r"(?P<column>[A-Z]{1,3})(?P<row>[1-9]\d*): ")
_STORED = re.compile(rf"(?P<shown>.*) \((?:stored (?P<stored>[^()\n]*)|{re.escape(NOT_SHOWN)})\)", re.DOTALL)
_DIGITS = "0123456789"
_TITLE_ROWS = " · "


def split_cell(text: str) -> tuple[str, str | None]:
    """(what the program shows, the stored value where it differs, else None) of a cell's text."""
    match = _STORED.fullmatch(text)
    return (match["shown"], match["stored"]) if match else (text, None)


def shown(text: str) -> str:
    return split_cell(text)[0]


def cut_text(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1] + CUT


@dataclass(frozen=True)
class Block:
    # None for the rows of a sheet without a header.
    header: int | None
    # Column A of the header row, such as the city a block is about.
    label: str
    # Column -> the heading the header row shows.
    headings: Mapping[str, str]
    rows: tuple[int, ...]


@dataclass(frozen=True)
class SheetMap:
    name: str
    # Its rows are cited "<sheet> row <n>"; else the sheet name cannot be written so, and only cells are cited.
    citable: bool
    rows: int
    # False over sheet_max_cells: no cells, title, headers or labels are kept.
    complete: bool
    # Row -> column -> the cell's text.
    cells: Mapping[int, Mapping[str, str]]
    title: str
    headers: tuple[int, ...]
    # Row -> the text column A shows, cut to overview_label_max_chars.
    labels: Mapping[int, str]

    def blocks(self) -> tuple[Block, ...]:
        order = sorted(self.cells)
        if not self.headers:
            return (Block(None, "", {}, tuple(order)),) if order else ()
        # One pass: each row goes to the block of the last header above it; rows above the first header are the title.
        rows: dict[int, list[int]] = {header: [] for header in self.headers}
        headers, current = set(self.headers), None
        for row in order:
            if row in headers:
                current = row
            elif current is not None:
                rows[current].append(row)
        return tuple(Block(header, self.labels.get(header, ""),
                           {column: shown(text) for column, text in self.cells[header].items()}, tuple(rows[header]))
                     for header in self.headers)


@dataclass(frozen=True)
class WorkbookMap:
    sheets: tuple[SheetMap, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sheet.name for sheet in self.sheets)

    def sheet(self, name: str) -> SheetMap | None:
        return next((sheet for sheet in self.sheets if sheet.name == name), None)


@dataclass
class _Sheet:
    name: str
    citable: bool
    settings: PackingSettings
    rows: int = 0
    count: int = 0
    complete: bool = True
    cells: dict[int, dict[str, str]] = field(default_factory=dict)
    texts: dict[int, set[str]] = field(default_factory=dict)

    def add(self, row: int, text: str, fields: tuple) -> None:
        self.rows += 1
        if not self.complete:
            return
        cells = row_cells(row, text)
        self.count += len(cells)
        if self.count > self.settings.sheet_max_cells:
            self.complete = False
            self.cells, self.texts = {}, {}
            return
        self.cells[row] = cells
        self.texts[row] = {ref.rstrip(_DIGITS) for ref, stored in fields if isinstance(stored, str)}

    def finished(self) -> SheetMap:
        if not self.complete:
            return SheetMap(self.name, self.citable, self.rows, False, {}, "", (), {})
        settings, order = self.settings, sorted(self.cells)
        self._shown_rows = {row: {column: shown(text) for column, text in cells.items()}
                            for row, cells in self.cells.items()}
        widest = max(len(cells) for cells in self.cells.values())
        starts = self._starts(order)
        kinds = _Kinds(settings.header_repeat_min_share, settings.header_repeat_max_kinds)
        headers: list[int] = []
        # The last header found, until a data row follows it: only then does its kind count for rule (c) (review
        # round 6, 16.11.2026), so a header left without data rows makes no later row a header.
        pending: int | None = None
        for position, row in enumerate(order):
            if not headers:
                candidate = starts[position] and len(self.cells[row]) >= settings.header_min_fill_share * widest
            else:
                candidate = (starts[position] and self._text_header(row)) or (
                    self._shown_rows[row] != self._shown_rows[order[position - 1]]
                    and kinds.repeats(self._outside_a(row)))
            # The scan below a row runs last, for a candidate only: it is the costly test on a long sheet.
            if candidate and not self._data_below(order, position):
                headers.append(row)
                pending = row
            elif pending is not None:
                kinds.add(self._outside_a(pending))
                pending = None
        headers = _with_data(headers, order)
        before = [row for row in order if headers and row < headers[0]]
        title = _TITLE_ROWS.join(" ".join(shown(text) for text in self.cells[row].values())
                                 for row in before[:settings.overview_title_rows])
        labels = {row: cut_text(shown(cells[COLUMN_A]), settings.overview_label_max_chars)
                  for row, cells in self.cells.items() if COLUMN_A in cells}
        return SheetMap(self.name, self.citable, self.rows, True, self.cells,
                        cut_text(title, settings.overview_title_max_chars), tuple(headers), labels)

    def _starts(self, order: list[int]) -> list[bool]:
        """Whether each row starts a block, in one pass: the first row, a row after empty rows, or a row after
        sparse rows (titles) that follow such a start. A sparse row inside a block starts nothing."""
        sparse, starts = self._sparse(order), []
        for position, row in enumerate(order):
            previous = order[position - 1] if position else None
            starts.append(previous is None or row - previous > 1 or (previous in sparse and starts[-1]))
        return starts

    def _sparse(self, order: list[int]) -> set[int]:
        """The rows with fewer cells than header_min_fill_share of the widest row of their part of the sheet, between
        empty rows: title and note rows, too sparse to be a header (decision A of 16.11.2026)."""
        found: set[int] = set()
        part: list[int] = []
        for row in order + [None]:
            if part and (row is None or row - part[-1] > 1):
                widest = max(len(self.cells[member]) for member in part)
                found |= {member for member in part
                          if len(self.cells[member]) < self.settings.header_min_fill_share * widest}
                part = []
            if row is not None:
                part.append(row)
        return found

    def _data_below(self, order: list[int], position: int) -> bool:
        """Whether a text value of the row comes again in its column in a row below it that is not the same row, up
        to the next empty row and at most header_scan_max_rows rows: then the row is data, as in a long table without
        a header."""
        row = order[position]
        shown_row = self._shown_rows[row]
        values = {column: text for column, text in shown_row.items() if column in self.texts[row]}
        end = position + 1 + self.settings.header_scan_max_rows
        for above, below in zip(order[position:end], order[position + 1:end]):
            if below - above > 1:
                break
            cells = self._shown_rows[below]
            if cells != shown_row and any(cells.get(column) == text for column, text in values.items()):
                return True
        return False

    def _outside_a(self, row: int) -> frozenset[tuple[str, str]]:
        return frozenset((column, text) for column, text in self._shown_rows[row].items() if column != COLUMN_A)

    def _text_header(self, row: int) -> bool:
        outside = [column for column in self.cells[row] if column != COLUMN_A]
        texts = [self._shown_rows[row][column] for column in outside if column in self.texts[row]]
        return (len(texts) >= 2 and len(set(texts)) == len(texts)
                and len(texts) >= self.settings.header_min_text_share * len(outside))


class _Kinds:
    """The distinct kinds of header seen so far, each the set of its (column, heading) outside column A, with an index
    (column, heading) -> kinds. A row repeats a header when it shows at least header_repeat_min_share of the headings
    of one kind, each in its column: compared with every earlier header, yet each row costs only its own cells, as
    stacked tables share a few kinds (the owner's decision of 16.11.2026, review round 5). A kind is remembered only
    while each of its headings is shared by fewer than `most` kinds, so no row ever costs more than its cells times
    `most`, however many headers repeat one heading such as "Unit" (review round 6, 16.11.2026); the cap is per
    heading, not in total, so the kinds of unrelated tables of a sheet never crowd each other out."""

    def __init__(self, share: float, most: int) -> None:
        self.share = share
        self.most = most
        self.sizes: list[int] = []
        self.seen: set[frozenset[tuple[str, str]]] = set()
        self.index: dict[tuple[str, str], list[int]] = {}

    def add(self, headings: frozenset[tuple[str, str]]) -> None:
        if (headings and headings not in self.seen
                and all(len(self.index.get(pair, ())) < self.most for pair in headings)):
            self.seen.add(headings)
            for pair in headings:
                self.index.setdefault(pair, []).append(len(self.sizes))
            self.sizes.append(len(headings))

    def repeats(self, cells: frozenset[tuple[str, str]]) -> bool:
        same: dict[int, int] = {}
        for pair in cells:
            for kind in self.index.get(pair, ()):
                same[kind] = same.get(kind, 0) + 1
        return any(count >= self.share * self.sizes[kind] for kind, count in same.items())


def _with_data(headers: list[int], order: list[int]) -> list[int]:
    """The headers with a data row in their block, in one pass. A header with none is data. Removing one never
    empties another, so each is decided against the next header found (review round 4, 16.11.2026)."""
    position, kept = 0, []
    for number, header in enumerate(headers):
        end = headers[number + 1] if number + 1 < len(headers) else None
        while position < len(order) and order[position] <= header:
            position += 1
        if position < len(order) and (end is None or order[position] < end):
            kept.append(header)
    return kept


def row_cells(row: int, text: str) -> dict[str, str]:
    cells: dict[str, str] = {}
    column = None
    for line in text.split("\n"):
        match = _LINE.match(line)
        if match and int(match["row"]) == row:
            column = match["column"]
            cells[column] = line[match.end():]
        elif column is not None:
            cells[column] += "\n" + line
    return cells


def row_place(locator: Locator) -> tuple[str, int, bool] | None:
    """(sheet, row, whether the row is cited as a row) of a row piece; None for any other piece."""
    if isinstance(locator, SheetRow):
        return locator.sheet, locator.row, True
    if isinstance(locator, Cell):
        return locator.sheet, int(locator.cell.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")), False
    return None


def _rows(pieces: Iterable[Piece]) -> Iterator[tuple[str, int, bool, str, tuple]]:
    """(sheet, row, cited as a row, whole text, fields) of each row of the first sheet of each cited name."""
    current, last, skip, seen = None, 0, False, set()
    pending: list | None = None
    for piece in pieces:
        place = row_place(piece.locator)
        if place is None:
            continue
        name, row, citable = place
        if piece.continued and pending is not None and pending[:2] == [name, row]:
            pending[3] += piece.text
            continue
        if pending is not None:
            yield tuple(pending)
            pending = None
        if name != current:
            current, last, skip = name, 0, name in seen
            seen.add(name)
        elif row <= last:
            skip = True
        if not skip:
            last = row
            pending = [name, row, citable, piece.text, piece.fields]
    if pending is not None:
        yield tuple(pending)


def map_pieces(pieces: Iterable[Piece], settings: PackingSettings) -> WorkbookMap:
    sheets: dict[str, _Sheet] = {}
    for name, row, citable, text, fields in _rows(pieces):
        sheets.setdefault(name, _Sheet(name, citable, settings)).add(row, text, fields)
    return WorkbookMap(tuple(sheet.finished() for sheet in sheets.values()))


def read_workbook(data_dir: Path, source: Source, readers: ReaderSettings, cache_dir: Path | None,
                  settings: PackingSettings) -> WorkbookMap:
    """The map of a workbook source, read by its reader through the cache when there is one."""
    return map_pieces((chunk.piece for chunk in read_source(data_dir, source, readers, cache_dir)), settings)
