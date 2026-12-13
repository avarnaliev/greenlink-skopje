"""The requirements workbook of the IFC family (K11, 1.12.2026): the rows of a workbook that state a requirement for a
property the model has (by its name, with "-", "_", spaces and dots made equal), with the header of their table, so
that the facts can set what the workbook requires beside what the model holds. Nothing here knows a sheet, header or
property of a particular workbook: a requirement table is found from the property names of the model."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input
from genai_skopje.readers.xlsx import column_letters, column_number, sheet_rows

_CELL_REF = re.compile(r"([A-Z]{1,3})(\d+)")
_SEPARATORS = re.compile(r"[\s_\-.]+")
# A cell whose text has no letter or digit (a mark such as a dot or a symbol) carries no value for a sentence.
_VALUE = re.compile(r"[^\W_]")


def norm_name(name: str) -> str:
    """A property name for a loose match: lower case, without "-", "_", spaces and dots."""
    return _SEPARATORS.sub("", name).casefold()


@dataclass(frozen=True)
class BookRow:
    sheet: str
    row: int
    # (column letters, text) of each cell with a value, in column order.
    cells: tuple[tuple[str, str], ...]

    def text(self, column: str) -> str:
        return next((text for letters, text in self.cells if letters == column), "")


@dataclass(frozen=True)
class Requirement:
    """A row of a requirement table: its sheet and row, the property name as the workbook writes it, the column of
    the name, and (header, value) of the other cells of the table in that row."""
    sheet: str
    row: int
    name: str
    column: str
    fields: tuple[tuple[str, str], ...]

    def field(self, *headers: str) -> str:
        """The value under the first header that holds one of `headers` (lower case words), "" when none."""
        for header, value in self.fields:
            low = header.casefold()
            if any(word in low for word in headers):
                return value
        return ""


@dataclass(frozen=True)
class Book:
    rows: tuple[BookRow, ...]

    def sheets(self) -> list[str]:
        return list(dict.fromkeys(row.sheet for row in self.rows))

    def requirements(self, names: Iterable[str]) -> list[Requirement]:
        """The requirement rows of every property name in `names` (loosely matched), in the order of the workbook: a
        row whose cell is such a name, with the fields of the header row of its table (the nearest row above that has
        a text in the name's column and is not itself a property row)."""
        wanted = {norm_name(name) for name in names if norm_name(name)}
        found: list[Requirement] = []
        by_sheet: dict[str, list[BookRow]] = {}
        for row in self.rows:
            by_sheet.setdefault(row.sheet, []).append(row)
        for sheet, rows in by_sheet.items():
            for index, row in enumerate(rows):
                for letters, text in row.cells:
                    if norm_name(text) not in wanted:
                        continue
                    header = _header_above(rows, index, letters, wanted)
                    found.append(Requirement(sheet, row.row, text.strip(), letters, _fields(row, letters, header)))
                    break
        return found


_PROP_PREFIX = re.compile(r"^\d+[_-]")


def _header_above(rows: Sequence[BookRow], index: int, column: str, wanted: set[str]) -> BookRow | None:
    for above in reversed(rows[:index]):
        text = above.text(column)
        if text and norm_name(text) not in wanted and not _PROP_PREFIX.match(text.strip()):
            return above
    return None


def _fields(row: BookRow, column: str, header: BookRow | None) -> tuple[tuple[str, str], ...]:
    """(header, value) of the cells right of the name column in the run of header cells without a gap."""
    if header is None:
        return ()
    heads = {letters: text for letters, text in header.cells}
    start = column_number(column)
    found: list[tuple[str, str]] = []
    number = start + 1
    while True:
        letters = column_letters(number)
        if letters not in heads:
            break
        value = row.text(letters).strip()
        if value and _VALUE.search(value):
            found.append((heads[letters].strip(), value))
        number += 1
    return tuple(found)


def read_book(path: Path, settings: ReaderSettings, name: str | None = None) -> Book:
    """Every row with a value of every sheet of an .xlsx workbook."""
    rows: list[BookRow] = []
    for sheet, number, cells in sheet_rows(Input.from_path(path, name), settings):
        found = []
        for cell in cells:
            match = _CELL_REF.fullmatch(cell.ref)
            if match is not None and cell.shown.strip():
                found.append((match.group(1), cell.shown.strip()))
        if found:
            rows.append(BookRow(sheet, number, tuple(found)))
    return Book(tuple(rows))
