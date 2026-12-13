"""The OpenDocument spreadsheet (.ods) reader (package B1b, 15.11.2026).

content.xml is streamed through the safe XML parser. Rows and cells are as in the .xlsx reader: a piece per row with
a value, cited by its real number. A cell shows the text of its paragraphs (spaces, tabs and line breaks as the
program writes them); its stored value is office:value, office:date-value, office:time-value or
office:boolean-value, by its value type. Annotations are not text. A covered cell, hidden under a merged one,
takes a column. Repeated empty rows and cells are counted, never unpacked: files end with a million empty rows.
A repeated row or cell with a value is unpacked up to max_repeated_rows or max_repeated_columns times; more is
too_large.
"""

from collections.abc import Iterator

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Locator
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError, Scalar
from genai_skopje.readers.xlsx import (SheetCell, SheetRows, cell_text, cited_sheet, column_letters,
                                       resolve_rows, row_pieces, xml_number)
from genai_skopje.readers.xmlsafe import START, TEXT, namespace_prefix, xml_events
from genai_skopje.readers.ziplimits import SafeZip

_CONTENT = "content.xml"
_OFFICE = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
_TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
# The usual prefixes, for a document that does not declare its namespaces on the root.
_USUAL = {_OFFICE: "office:", _TABLE: "table:", _TEXT: "text:"}
_NUMBER_TYPES = ("float", "percentage", "currency")
# Value type -> the attribute (without its prefix) that stores the value.
_STORED = {"date": "date-value", "time": "time-value", "boolean": "boolean-value", "string": "string-value"}
_TRUE = "true"


class _Cell:
    """One table cell as it is read: its attributes, its paragraphs and how many columns it takes."""

    def __init__(self, attributes: dict[str, str], repeat: int) -> None:
        self.attributes, self.repeat = attributes, repeat
        self.paragraphs: list[list[str]] = []


class _Reader:
    def __init__(self, inp: Input, settings: ReaderSettings) -> None:
        self.inp, self.settings = inp, settings
        self.office = self.table = self.text = ""
        # The cells with a value the current sheet has unpacked from its repeats.
        self.sheet_cells = 0

    def rows(self, events: Iterator[tuple]) -> SheetRows:
        sheet, name, row = -1, "", 0
        cells: list[_Cell] | None = None
        cell: _Cell | None = None
        paragraph: list[str] | None = None
        annotation = 0
        for event in events:
            if event[0] == TEXT:
                if paragraph is not None and not annotation:
                    paragraph.append(event[1])
                continue
            tag = event[1]
            if event[0] == START:
                attributes = event[2]
                if tag.endswith(":document-content") or tag == "document-content":
                    self._prefixes(attributes)
                elif tag == f"{self.office}annotation":
                    annotation += 1
                elif annotation:
                    continue
                elif tag == f"{self.table}table":
                    sheet, row, self.sheet_cells = sheet + 1, 0, 0
                    name = cited_sheet(attributes.get(f"{self.table}name", ""))
                    yield sheet, name, 0, []
                elif tag == f"{self.table}table-row":
                    cells = []
                    repeat_rows = self._repeat(attributes, "number-rows-repeated", sheet)
                elif tag in (f"{self.table}table-cell", f"{self.table}covered-table-cell") and cells is not None:
                    cell = _Cell(attributes, self._repeat(attributes, "number-columns-repeated", sheet))
                    cells.append(cell)
                elif tag == f"{self.text}p" and cell is not None:
                    paragraph = []
                    cell.paragraphs.append(paragraph)
                elif paragraph is not None:
                    paragraph.append(self._inline(tag, attributes, sheet))
                continue
            if tag == f"{self.office}annotation":
                annotation -= 1
            elif annotation:
                continue
            elif tag == f"{self.text}p":
                paragraph = None
            elif tag in (f"{self.table}table-cell", f"{self.table}covered-table-cell"):
                cell = None
            elif tag == f"{self.table}table-row" and cells is not None:
                yield from self._unpacked(sheet, name, row, cells, repeat_rows)
                row += repeat_rows
                cells = None

    def _prefixes(self, attributes: dict[str, str]) -> None:
        self.office, self.table, self.text = (namespace_prefix(attributes, uri) or usual
                                              for uri, usual in _USUAL.items())

    def _repeat(self, attributes: dict[str, str], name: str, sheet: int) -> int:
        raw = attributes.get(f"{self.table}{name}", "1")
        if not raw.isdigit() or int(raw) < 1:
            raise ReadError("damaged", f"{self.inp.name}: sheet {sheet + 1} has a repeat count that is no number.")
        return int(raw)

    def _inline(self, tag: str, attributes: dict[str, str], sheet: int) -> str:
        # Runs of spaces, tabs and line breaks are elements in ODF (review, 15.11.2026).
        if tag == f"{self.text}s":
            count = attributes.get(f"{self.text}c", "1")
            if not count.isdigit():
                raise ReadError("damaged", f"{self.inp.name}: sheet {sheet + 1} has a space count that is no "
                                           f"number.")
            return " " * int(count)
        return {f"{self.text}tab": "\t", f"{self.text}line-break": "\n"}.get(tag, "")

    def _unpacked(self, sheet: int, name: str, first: int, cells: list[_Cell],
                  repeat: int) -> Iterator[tuple[int, str, int, list[SheetCell]]]:
        if not any(self._has_value(cell) for cell in cells):
            return
        if repeat > self.settings.max_repeated_rows:
            raise ReadError("too_large", f"{self.inp.name}: sheet {sheet + 1} repeats a row with a value {repeat} "
                                         f"times, over the limit of {self.settings.max_repeated_rows}.")
        # Counted before anything is unpacked: the row and column limits alone allow a million cells per row
        # element (decision of 15.11.2026). Only the cells the repeats add count, beyond the cell elements written
        # in the file, so a large sheet of plain cells still reads (review, 15.11.2026).
        valued = [cell for cell in cells if self._has_value(cell)]
        self.sheet_cells += repeat * sum(cell.repeat for cell in valued) - len(valued)
        if self.sheet_cells > self.settings.max_sheet_cells:
            raise ReadError("too_large", f"{self.inp.name}: sheet {sheet + 1} unpacks more than "
                                         f"{self.settings.max_sheet_cells} cells from repeats.")
        for row in range(first + 1, first + repeat + 1):
            yield sheet, name, row, self._row_cells(sheet, row, cells)

    def _row_cells(self, sheet: int, row: int, cells: list[_Cell]) -> list[SheetCell]:
        found, column = [], 0
        for cell in cells:
            if not self._has_value(cell):
                column += cell.repeat
                continue
            if cell.repeat > self.settings.max_repeated_columns:
                raise ReadError("too_large", f"{self.inp.name}: sheet {sheet + 1} repeats a cell with a value "
                                             f"{cell.repeat} times, over the limit of "
                                             f"{self.settings.max_repeated_columns}.")
            for _ in range(cell.repeat):
                column += 1
                found.append(self._sheet_cell(sheet, f"{column_letters(column)}{row}", cell))
        return found

    def _has_value(self, cell: _Cell) -> bool:
        return f"{self.office}value-type" in cell.attributes or any("".join(p) for p in cell.paragraphs)

    def _sheet_cell(self, sheet: int, ref: str, cell: _Cell) -> SheetCell:
        shown = "\n".join("".join(paragraph) for paragraph in cell.paragraphs)
        stored = self._stored(sheet, ref, cell, shown)
        return SheetCell(ref, stored, shown, cell_text(shown, stored))

    def _stored(self, sheet: int, ref: str, cell: _Cell, shown: str) -> Scalar:
        kind = cell.attributes.get(f"{self.office}value-type")
        if kind in _NUMBER_TYPES:
            # A finite XML number only: never "inf", "NaN" or "1_000" (review, 15.11.2026).
            number = xml_number(cell.attributes.get(f"{self.office}value"))
            if number is None:
                raise ReadError("damaged", f"{self.inp.name}: cell {ref} of sheet {sheet + 1} is a number cell "
                                           f"without a stored value.")
            return number
        if kind == "boolean":
            return cell.attributes.get(f"{self.office}boolean-value", "") == _TRUE
        if kind in _STORED:
            return cell.attributes.get(f"{self.office}{_STORED[kind]}", shown)
        return shown


def _rows(inp: Input, settings: ReaderSettings) -> SheetRows:
    with SafeZip(inp, settings) as package, package.open(_CONTENT) as stream:
        yield from _Reader(inp, settings).rows(xml_events(stream, f"{inp.name}: {_CONTENT}", settings))


def sheet_rows(inp: Input, settings: ReaderSettings) -> Iterator[tuple[str, int, list[SheetCell]]]:
    """(cited sheet name, row number, cells with a value) of every row that has one."""
    return ((name, row, cells) for _, name, row, cells in _rows(inp, settings) if row)


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    return row_pieces(_rows(inp, settings), inp, settings)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    rows = _rows(inp, settings)
    try:
        return resolve_rows(rows, locator, settings)
    finally:
        rows.close()


ODS = ReaderSpec("ods", 1, _read, _resolve)
