"""Follow-up requests of the model (package V2, 16.11.2026).

After reading the pack the model may ask for more of a workbook, as a JSON object {"requests": [...]} or a bare list:

    {"kind": "sheet", "source": "S2", "sheet": "T01a"}
    {"kind": "cells", "source": "S2", "sheet": "T01a", "cells": ["F17", "B30:C30"]}

A range is read in either order, row by row. The kinds row, key, rows_where and search are for a later package
(not_yet); any other kind is unknown_kind and a request of another shape malformed. At most follow_up_max_requests
requests and follow_up_max_cells cells per request are taken; a bad cell is left out, the others stay. A problem
names its request by position (1 for the first, 0 for the whole answer) and a code of REQUEST_PROBLEMS, never any
content.

follow_up() adds what they ask for after the pack, in at most follow_up_max_rounds rounds and follow_up_max_tokens
over all of them. The sheet is found by its name as the readers cite it, its spaces collapsed and its case folded
("Data|2024" is "data 2024"); none or two such sheets is unknown_sheet. A sheet is given as an overview with its
projection (overview.py), its labels after those of the pack; a sheet shown before costs nothing (already_shown).
Cells are given by row, after the row's label: "[E9] S2 T01a row 17: A=2055 | F=4,763 (stored 4762.815394)",
each under the label E9:F; a row labelled before keeps its number and a cell labelled before its label. An empty
cell gets no label (empty_cell); a row that does not fit is over_tokens.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import replace

from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.locators import Cell, Locator, SheetRow
from genai_skopje.packing.config import PackingSettings
from genai_skopje.packing.model import CellsRequest, Label, Packed, Request, RequestProblem, SheetRequest, SourceAlias
from genai_skopje.packing.overflow import Evidence
from genai_skopje.packing.overview import overview
from genai_skopje.packing.pack import WORKBOOK_READERS
from genai_skopje.packing.workbook import COLUMN_A, SheetMap, row_cells
from genai_skopje.readers.cache import lookup
from genai_skopje.readers.dispatch import choose_reader, resolve_source, source_input
from genai_skopje.readers.xlsx import cited_sheet, column_letters, column_number
from genai_skopje.retrieval.store import IndexStore

_DIGITS = "0123456789"

LATER_KINDS = ("row", "key", "rows_where", "search")
_CELL = r"[A-Z]{1,3}[1-9]\d*"
_RANGE = re.compile(rf"(?P<first>{_CELL})(?::(?P<last>{_CELL}))?")


def _position(ref: str) -> tuple[int, int]:
    letters = ref.rstrip("0123456789")
    return int(ref[len(letters):]), column_number(letters)


def _cells(text: str) -> Iterator[str] | None:
    """The cells of "F17" or "B30:C31", row by row, as they are needed: a huge range is never unpacked whole."""
    match = _RANGE.fullmatch(text.strip().upper())
    if match is None:
        return None
    (row_a, col_a), (row_b, col_b) = _position(match["first"]), _position(match["last"] or match["first"])
    return (f"{column_letters(column)}{row}" for row in range(min(row_a, row_b), max(row_a, row_b) + 1)
            for column in range(min(col_a, col_b), max(col_a, col_b) + 1))


def _text(item: dict, key: str) -> str | None:
    value = item.get(key)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _request(item: object, position: int, settings: PackingSettings) -> tuple[Request | None, list[str]]:
    if not isinstance(item, dict) or not isinstance(item.get("kind"), str):
        return None, ["malformed"]
    kind = item["kind"]
    if kind in LATER_KINDS:
        return None, ["not_yet"]
    if kind not in ("sheet", "cells"):
        return None, ["unknown_kind"]
    source, sheet = _text(item, "source"), _text(item, "sheet")
    if source is None or sheet is None:
        return None, ["malformed"]
    if kind == "sheet":
        return SheetRequest(source.upper(), sheet, position), []
    asked = item.get("cells")
    if not isinstance(asked, list) or not asked or not all(isinstance(cell, str) for cell in asked):
        return None, ["malformed"]
    cells: list[str] = []
    reasons: list[str] = []
    for text in asked:
        found = _cells(text)
        if found is None:
            reasons.append("bad_cell")
            continue
        for cell in found:
            if len(cells) == settings.follow_up_max_cells:
                reasons.append("over_cells")
                break
            if cell not in cells:
                cells.append(cell)
    reasons = list(dict.fromkeys(reasons))
    return (CellsRequest(source.upper(), sheet, tuple(cells), position) if cells else None), reasons


def _normal(name: str) -> str:
    """A sheet name as it is compared: cited as the readers cite it, its spaces collapsed, its case folded."""
    return " ".join(cited_sheet(name).split()).casefold()


def _last_number(packed: Packed) -> int:
    numbers = [int(label[1:].partition(":")[0]) for label in packed.labels if label.startswith("E")]
    return max(numbers, default=0)


class _Round:
    """One follow-up round: its evidence within what is left of follow_up_max_tokens, and its problems."""

    def __init__(self, packed: Packed, store: IndexStore, settings: PackingSettings) -> None:
        self.packed, self.store, self.settings = packed, store, settings
        self.evidence = Evidence(settings, settings.follow_up_max_tokens - packed.follow_up_tokens,
                                 _last_number(packed))
        self.evidence.labels = dict(packed.labels)
        self.shown = set(packed._shown)
        self.problems: list[RequestProblem] = []

    def sheet(self, position: int, request: Request) -> tuple[SourceAlias, SheetMap] | None:
        """The alias and map of the sheet a request names, or None with its problem noted."""
        alias = next((alias for alias in self.packed.aliases if alias.alias == request.source), None)
        book = self.packed._books.get(alias.source_id) if alias is not None else None
        if alias is None:
            reason = "unknown_source"
        elif alias.reader not in WORKBOOK_READERS or book is None:
            reason = "not_a_workbook"
        else:
            found = [sheet for sheet in book.sheets if _normal(sheet.name) == _normal(request.sheet)]
            if len(found) == 1:
                return alias, found[0]
            reason = "unknown_sheet"
        self.problems.append(RequestProblem(position, reason))
        return None

    def overview(self, position: int, alias: SourceAlias, sheet: SheetMap) -> None:
        if (alias.source_id, sheet.name) in self.shown:
            self.problems.append(RequestProblem(position, "already_shown"))
        elif overview(alias, sheet, self.packed.query, self.evidence, self.settings):
            self.shown.add((alias.source_id, sheet.name))
        else:
            self.problems.append(RequestProblem(position, "over_tokens"))

    def _read(self, source: Source, sheet: SheetMap, refs: Sequence[str]) -> dict[str, str | None]:
        """The text of each cell, None when it is empty, each by _cell_text; a source that cannot be read again gives
        empty cells."""
        try:
            rows = self._row_pieces(source, sheet, refs)
            return {ref: self._cell_text(source, sheet, ref, rows) for ref in refs}
        except DataError:
            return dict.fromkeys(refs)

    def _row_pieces(self, source: Source, sheet: SheetMap, refs: Sequence[str]) -> dict[int, str]:
        """Row -> the whole text of its piece, for the rows of the cells, read with one lookup in the cache. A row is
        found by its row locator, or in a sheet whose rows are cited as cells by its first cell, which the map knows.
        Without a cache, or when the cache cannot hold the source, none; a row the map does not know is left out."""
        store = self.store
        if store.cache_dir is None:
            return {}
        locators = {row: locator for row in sorted({_position(ref)[0] for ref in refs})
                    if (locator := self._row_locator(sheet, row)) is not None}
        if not locators:
            return {}
        inp = source_input(store.data_dir, source, store.reader_settings, store.cache_dir)
        spec = choose_reader(inp, store.reader_settings)
        found = lookup(store.cache_dir, source.sha256, spec, inp, store.reader_settings, list(locators.values()))
        return {} if found is None else {row: found.get(locator, "") for row, locator in locators.items()}

    def _cell_text(self, source: Source, sheet: SheetMap, ref: str, rows: dict[int, str]) -> str | None:
        """The text of one cell, the one way every path takes (review round 3, 16.11.2026): split with row_cells from
        its row's piece when that is at hand, else read as that one cell by the reader, without the cache, whose
        pieces are rows. Never a whole row."""
        row = _position(ref)[0]
        if row in rows:
            return row_cells(row, rows[row]).get(ref.rstrip(_DIGITS))
        store = self.store
        return resolve_source(store.data_dir, source, Cell(sheet.name, ref), store.reader_settings, None)

    @staticmethod
    def _row_locator(sheet: SheetMap, row: int) -> Locator | None:
        """The locator of a row's piece: the row, or its first cell when rows are cited as cells; None when the map
        does not know that cell."""
        if sheet.citable:
            return SheetRow(sheet.name, row)
        first = next(iter(sheet.cells.get(row, {})), None)
        return Cell(sheet.name, f"{first}{row}") if first is not None else None

    def _row_number(self, source_id: str, sheet: str, row: int) -> int | None:
        """The E number a row of the sheet already has, from its own label or a label of its cells."""
        for label in self.evidence.labels.values():
            locator = label.locator
            if label.source_id == source_id and getattr(locator, "sheet", None) == sheet and (
                    locator == SheetRow(sheet, row) or (isinstance(locator, Cell)
                                                        and _position(locator.cell)[0] == row)):
                return int(label.label[1:].partition(":")[0])
        return None

    def cells(self, position: int, alias: SourceAlias, sheet: SheetMap, refs: tuple[str, ...]) -> None:
        texts = self._read(self.packed._sources[alias.source_id], sheet, refs)
        reasons = []
        if any(not text for text in texts.values()):
            reasons.append("empty_cell")
        by_row: dict[int, list[str]] = {}
        for ref in refs:
            if texts[ref]:
                by_row.setdefault(_position(ref)[0], []).append(ref)
        for row, row_refs in by_row.items():
            row_refs.sort(key=lambda ref: _position(ref)[1])
            known = self._row_number(alias.source_id, sheet.name, row)
            number = known or self.evidence.number + 1
            # The row's label goes first, unless its cell in column A is asked for.
            asked_a = any(ref.rstrip(_DIGITS) == COLUMN_A for ref in row_refs)
            parts = [f"{COLUMN_A}={sheet.labels[row]}"] if row in sheet.labels and not asked_a else []
            labels = []
            for ref in row_refs:
                column, label = ref.rstrip(_DIGITS), f"E{number}:{ref.rstrip(_DIGITS)}"
                parts.append(f"{column}={texts[ref]}")
                if label not in self.evidence.labels:
                    labels.append(Label(label, alias.source_id, alias.file, Cell(sheet.name, ref), texts[ref]))
            line = f"[E{number}] {alias.alias} {sheet.name} row {row}: " + " | ".join(parts) + "\n"
            if not self.evidence.add(line, labels, numbered=known is None):
                reasons.append("over_tokens")
        self.problems += [RequestProblem(position, reason) for reason in dict.fromkeys(reasons)]

    def packed_after(self) -> Packed:
        added = "".join(self.evidence.blocks)
        return replace(self.packed, added_text=self.packed.added_text + added, labels=self.evidence.labels,
                       rounds=self.packed.rounds + 1,
                       follow_up_tokens=self.packed.follow_up_tokens + self.evidence.tokens,
                       problems=tuple(self.problems), _shown=frozenset(self.shown))


def follow_up(question: Question, packed: Packed, requests: Sequence[Request], *, store: IndexStore,
              settings: PackingSettings) -> Packed:
    """The pack with what the requests ask for added (see the module). The problems are those of this round; a round
    over follow_up_max_rounds changes nothing else."""
    if question.id != packed.question_id:
        raise ValueError("follow_up() continues the pack of the same question.")
    if not requests:
        return packed
    if packed.rounds >= settings.follow_up_max_rounds:
        return replace(packed, problems=tuple(RequestProblem(request.position, "over_rounds")
                                              for request in requests))
    current = _Round(packed, store, settings)
    for request in requests:
        position = request.position
        found = current.sheet(position, request)
        if found is None:
            continue
        if isinstance(request, SheetRequest):
            current.overview(position, *found)
        else:
            current.cells(position, *found, request.cells)
    return current.packed_after()


def parse_requests(data: object, settings: PackingSettings) -> tuple[tuple[Request, ...], tuple[RequestProblem, ...]]:
    items = data.get("requests") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return (), (RequestProblem(0, "malformed"),)
    requests: list[Request] = []
    problems: list[RequestProblem] = []
    for position, item in enumerate(items, start=1):
        if position > settings.follow_up_max_requests:
            problems.append(RequestProblem(position, "over_requests"))
            continue
        request, reasons = _request(item, position, settings)
        requests += [request] if request is not None else []
        problems += [RequestProblem(position, reason) for reason in reasons]
    return tuple(requests), tuple(problems)
