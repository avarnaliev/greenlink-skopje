"""The .xlsx and .xlsm reader, and what it shares with the .ods reader (package B1b, 15.11.2026).

A piece per row of each sheet that holds a value, cited as "<sheet> row <n>" by the row's real number: unlike a CSV
row, empty rows are counted, as the program numbers them. The text has a line "B5: <value>" per cell with a value.
A sheet name with "|", a line break or spaces at its ends is cited with those made spaces and trimmed; a name that
still cannot cite a row cites the row's first cell, "sheet <name>, cell <ref>". Two sheets whose cited names are the
same resolve to the first.

The package is opened within the zip limits and its parts parsed with the safe XML parser: workbook.xml for the
sheets, its relationships for their parts and for the shared strings (the usual path when no relationship names
them). Phonetic runs (rPh) are not text. A row or cell without its reference takes the next place.

A number shows as its cell style's number format says (numfmt.py; General without styles), with the stored value
after it where the two differ: "B5: 2,198 (stored 2197.786121)"; a format that is not shown gives the stored value
and a marker. Text, booleans (TRUE, FALSE) and errors (#DIV/0!) show as they are stored.
"""

import math
import posixpath
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Cell, Locator, Note, SheetRow, can_format
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError, Scalar
from genai_skopje.readers.numfmt import BUILT_IN, GENERAL, NOT_SHOWN, NotShown, display
from genai_skopje.readers.xmlsafe import START, TEXT, namespace_prefix, xml_events
from genai_skopje.readers.ziplimits import SafeZip
from genai_skopje.sheets import note_text

_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_RELATIONSHIPS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_WORKBOOK = "xl/workbook.xml"
_WORKBOOK_RELS = "xl/_rels/workbook.xml.rels"
_FOLDER = "xl"
_SHARED_STRINGS = ("/sharedStrings", "xl/sharedStrings.xml")
_STYLES = ("/styles", "xl/styles.xml")
_DEFAULT_RELATIONSHIP_PREFIX = "r:"
_CELL_REF = re.compile(r"(?P<letters>[A-Z]{1,3})(?P<digits>[1-9]\d*)")
_TRUE = ("1", "true")
# Cell types whose <v> is text: an error, a formula's string, an ISO date.
_TEXT_KINDS = ("e", "str", "d")
# Breaks an evidence line (locators.py); made a space in a cited sheet name.
_UNCITABLE = re.compile(r"[|\r\n]")
# A number as XML Schema writes it (xsd:double without INF and NaN): Python's float() also reads "inf", "nan" and
# "1_000", which no workbook stores (review, 15.11.2026); and ASCII digits only, not an Arabic-Indic
# three, U+0663 (review round 2, 15.11.2026).
_XML_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_XML_SPACE = " \t\r\n"


@dataclass(frozen=True)
class SheetCell:
    ref: str
    stored: Scalar
    # What the program shows.
    shown: str
    # The shown text, with the stored value or a marker where it differs: the text of the piece.
    text: str


# (sheet number from 0, cited sheet name, row number, cells with a value); row 0 with no cells starts a sheet.
SheetRows = Iterator[tuple[int, str, int, list[SheetCell]]]


def cited_sheet(name: str) -> str:
    return _UNCITABLE.sub(" ", name).strip()


def column_letters(number: int) -> str:
    letters = ""
    while number:
        number, rest = divmod(number - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return letters


def column_number(letters: str) -> int:
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - ord("A") + 1
    return number


def xml_number(raw: str | None) -> float | None:
    """The stored number of a cell, or None when the text is not a finite XML number."""
    text = (raw or "").strip(_XML_SPACE)
    if not _XML_NUMBER.fullmatch(text):
        return None
    number = float(text)
    return number if math.isfinite(number) else None


def number_text(value: float) -> str:
    """The shortest text of a stored number: 12.5, -3, 2197.786121."""
    text = repr(value)
    return text[:-2] if text.endswith(".0") else text


def scalar_text(value: Scalar) -> str:
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return number_text(value) if isinstance(value, float) else str(value)


def cell_text(shown: str, stored: Scalar, marker: str | None = None) -> str:
    if marker:
        return f"{shown} ({marker})"
    stored_text = scalar_text(stored)
    return shown if shown == stored_text else f"{shown} (stored {stored_text})"


def _row_locator(name: str, inp: Input) -> Callable[[int, list[SheetCell]], Locator]:
    if can_format(SheetRow(name, 1)):
        return lambda row, cells: SheetRow(name, row)
    if can_format(Cell(name, "A1")):
        return lambda row, cells: Cell(name, cells[0].ref)
    raise ReadError("damaged", f"{inp.name} has a sheet whose name cannot be cited.")


def row_text(cells: list[SheetCell]) -> str:
    return "\n".join(f"{cell.ref}: {cell.text}" for cell in cells)


def row_pieces(rows: SheetRows, inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    limit, locate = settings.max_chunk_chars, None
    for _, name, row, cells in rows:
        if row == 0:
            locate = _row_locator(name, inp)
            continue
        text, fields = row_text(cells), tuple((cell.ref, cell.stored) for cell in cells)
        locator = locate(row, cells)
        # A long row is cut into pieces of the same row; its fields go with the first, as in a CSV row.
        for start in range(0, len(text), limit):
            yield Piece(locator, text[start:start + limit], fields if start == 0 else (), start > 0)


def resolve_rows(rows: SheetRows, locator: Locator, settings: ReaderSettings) -> str | None:
    """The text at a Cell, SheetRow or Note locator of a workbook; a cited name names its first sheet."""
    if not isinstance(locator, (Cell, SheetRow, Note)):
        return None
    sheet: int | None = None
    notes: dict[str, str] = {}
    want_row, want_ref = _wanted(locator)
    for index, name, row, cells in rows:
        if row == 0:
            if sheet is None and name == locator.sheet:
                sheet = index
            elif sheet is not None:
                break
            continue
        if index != sheet:
            continue
        if isinstance(locator, Note):
            notes |= {cell.ref: cell.shown for cell in cells if cell.ref in (f"A{row}", f"B{row}")}
        elif row == want_row:
            if isinstance(locator, SheetRow):
                return row_text(cells)[:settings.max_chunk_chars]
            return next((cell.text for cell in cells if cell.ref == want_ref), None)
        elif row > want_row:
            return None
    return note_text(notes.get, locator.note) if isinstance(locator, Note) and sheet is not None else None


def _wanted(locator: Locator) -> tuple[int, str]:
    match locator:
        case Cell(_, ref):
            return int(_CELL_REF.fullmatch(ref)["digits"]), ref
        case SheetRow(_, row):
            return row, ""
    return 0, ""


@dataclass
class _Book:
    sheets: list[tuple[str, str]]
    shared: str | None
    styles: str | None
    date1904: bool


def _workbook(package: SafeZip, inp: Input, settings: ReaderSettings) -> _Book:
    main, relationship, entries, date1904 = "", _DEFAULT_RELATIONSHIP_PREFIX, [], False
    for event in _events(package, _WORKBOOK, inp, settings):
        if event[0] != START:
            continue
        _, tag, attributes = event
        if tag.endswith("workbook"):
            main = namespace_prefix(attributes, _MAIN) or ""
            relationship = namespace_prefix(attributes, _RELATIONSHIPS) or relationship
        elif tag == f"{main}sheet":
            entries.append((attributes.get("name", ""), attributes.get(f"{relationship}id", "")))
        elif tag == f"{main}workbookPr":
            date1904 = attributes.get("date1904", "").strip().lower() in _TRUE
    targets = _relationships(package, inp, settings)
    sheets = []
    for name, rid in entries:
        if rid not in targets:
            raise ReadError("damaged", f"{inp.name} names a sheet part that is not in its relationships.")
        sheets.append((name, targets[rid][1]))
    return _Book(sheets, _part(package, targets, *_SHARED_STRINGS), _part(package, targets, *_STYLES), date1904)


def _relationships(package: SafeZip, inp: Input, settings: ReaderSettings) -> dict[str, tuple[str, str]]:
    """Id -> (type, part) of the workbook's relationships to parts inside the package."""
    found = {}
    for event in _events(package, _WORKBOOK_RELS, inp, settings):
        if event[0] == START and event[1].rpartition(":")[2] == "Relationship":
            attributes = event[2]
            if attributes.get("TargetMode") == "External":
                continue
            target = attributes.get("Target", "")
            part = target[1:] if target.startswith("/") else posixpath.normpath(posixpath.join(_FOLDER, target))
            found[attributes.get("Id", "")] = (attributes.get("Type", ""), part)
    return found


def _part(package: SafeZip, targets: dict[str, tuple[str, str]], kind: str, usual: str) -> str | None:
    named = next((part for part_kind, part in targets.values() if part_kind.endswith(kind)), None)
    return named or (usual if package.has(usual) else None)


def _events(package: SafeZip, part: str, inp: Input, settings: ReaderSettings):
    with package.open(part) as stream:
        yield from xml_events(stream, f"{inp.name}: {part}", settings)


def _shared_strings(package: SafeZip, part: str, inp: Input, settings: ReaderSettings) -> list[str]:
    strings, parts, main, phonetic, inside = [], [], "", 0, False
    for event in _events(package, part, inp, settings):
        if event[0] == START:
            tag = event[1]
            if tag.endswith("sst"):
                main = namespace_prefix(event[2], _MAIN) or ""
            elif tag == f"{main}rPh":
                phonetic += 1
            inside = tag == f"{main}t" and not phonetic
        elif event[0] == TEXT:
            if inside:
                parts.append(event[1])
        else:
            tag = event[1]
            inside = False
            if tag == f"{main}rPh":
                phonetic -= 1
            elif tag == f"{main}si":
                strings.append("".join(parts))
                parts = []
    return strings


def _styles(package: SafeZip, part: str, inp: Input, settings: ReaderSettings) -> list[str | None]:
    """The number format code of each cell style (cellXfs), by its index; None for a built-in format not shown."""
    main, custom, formats, in_cell_styles = "", {}, [], False
    for event in _events(package, part, inp, settings):
        if event[0] == START:
            tag, attributes = event[1], event[2]
            if tag.endswith("styleSheet"):
                main = namespace_prefix(attributes, _MAIN) or ""
            elif tag == f"{main}numFmt":
                custom[attributes.get("numFmtId", "")] = attributes.get("formatCode", "")
            elif tag == f"{main}cellXfs":
                in_cell_styles = True
            elif tag == f"{main}xf" and in_cell_styles:
                formats.append(attributes.get("numFmtId", "0"))
        elif event[0] != TEXT and event[1] == f"{main}cellXfs":
            in_cell_styles = False
    return [custom.get(number) or (BUILT_IN.get(int(number)) if number.isdigit() else None) for number in formats]


class _SheetReader:
    """Turns the events of one worksheet into rows of cells with a value."""

    def __init__(self, inp: Input, number: int, shared: list[str], formats: list[str | None],
                 date1904: bool) -> None:
        self.inp, self.number, self.shared, self.formats, self.date1904 = inp, number, shared, formats, date1904

    def rows(self, events: Iterator[tuple]) -> Iterator[tuple[int, list[SheetCell]]]:
        main, row, column, cells = "", 0, 0, []
        kind = style = None
        value: list[str] | None = None
        inline: list[str] | None = None
        collect: list[str] | None = None
        phonetic = 0
        for event in events:
            if event[0] == TEXT:
                if collect is not None:
                    collect.append(event[1])
                continue
            tag = event[1]
            if event[0] == START:
                attributes = event[2]
                if tag.endswith("worksheet"):
                    main = namespace_prefix(attributes, _MAIN) or ""
                elif tag == f"{main}row":
                    row, column, cells = self._row_number(attributes, row), 0, []
                elif tag == f"{main}c":
                    column = self._column(attributes, column)
                    kind, style, value, inline = attributes.get("t"), attributes.get("s"), None, None
                elif tag == f"{main}v":
                    value = collect = []
                elif tag == f"{main}is":
                    inline = []
                elif tag == f"{main}rPh":
                    phonetic += 1
                elif tag == f"{main}t" and inline is not None and not phonetic:
                    collect = inline
                continue
            collect = None
            if tag == f"{main}rPh":
                phonetic -= 1
            elif tag == f"{main}c":
                cell = self._cell(row, column, kind, style, value, inline)
                if cell is not None:
                    cells.append(cell)
            elif tag == f"{main}row" and cells:
                yield row, cells

    def _row_number(self, attributes: dict[str, str], previous: int) -> int:
        if "r" not in attributes:
            return previous + 1
        if not attributes["r"].isdigit() or int(attributes["r"]) < 1:
            raise ReadError("damaged", f"{self.inp.name}: sheet {self.number} has a row number that is no "
                                       f"number.")
        return int(attributes["r"])

    def _column(self, attributes: dict[str, str], previous: int) -> int:
        if "r" not in attributes:
            return previous + 1
        match = _CELL_REF.fullmatch(attributes["r"])
        if match is None:
            raise ReadError("damaged", f"{self.inp.name}: sheet {self.number} has a cell reference that is no cell.")
        return column_number(match["letters"])

    def _cell(self, row: int, column: int, kind: str | None, style: str | None, value: list[str] | None,
              inline: list[str] | None) -> SheetCell | None:
        ref = f"{column_letters(column)}{row}"
        stored = self._stored(ref, kind, None if value is None else "".join(value), inline)
        if stored is None or stored == "":
            return None
        if not isinstance(stored, float):
            shown = scalar_text(stored)
            return SheetCell(ref, stored, shown, cell_text(shown, stored))
        try:
            code = self._format(ref, style)
            if code is None:
                raise NotShown(NOT_SHOWN)
            shown = display(stored, code, self.date1904)
        except NotShown as not_shown:
            shown = number_text(stored)
            return SheetCell(ref, stored, shown, cell_text(shown, stored, not_shown.marker))
        return SheetCell(ref, stored, shown, cell_text(shown, stored))

    def _format(self, ref: str, style: str | None) -> str | None:
        # Without styles every number is General, as the program shows it.
        if style is None or not self.formats:
            return GENERAL
        if not style.isdigit() or int(style) >= len(self.formats):
            raise ReadError("damaged", f"{self.inp.name}: cell {ref} of sheet {self.number} names style "
                                       f"{style[:20]} of {len(self.formats)}.")
        return self.formats[int(style)]

    def _stored(self, ref: str, kind: str | None, raw: str | None, inline: list[str] | None) -> Scalar:
        where = f"{self.inp.name}: cell {ref} of sheet {self.number}"
        if kind == "inlineStr":
            return "".join(inline or [])
        # An empty <v/> holds nothing: an empty cell, not a damaged one (review, 15.11.2026).
        if raw is None or (kind not in _TEXT_KINDS and not raw.strip()):
            return None
        if kind == "s":
            if not raw.strip().isdigit() or int(raw) >= len(self.shared):
                raise ReadError("damaged", f"{where} names shared string {raw.strip()[:20]} of "
                                           f"{len(self.shared)}.")
            return self.shared[int(raw)]
        if kind == "b":
            return raw.strip() in _TRUE
        if kind in _TEXT_KINDS:
            return raw
        number = xml_number(raw)
        if number is None:
            raise ReadError("damaged", f"{where} holds no number.")
        return number


def _rows(inp: Input, settings: ReaderSettings) -> SheetRows:
    with SafeZip(inp, settings) as package:
        book = _workbook(package, inp, settings)
        shared = _shared_strings(package, book.shared, inp, settings) if book.shared else []
        formats = _styles(package, book.styles, inp, settings) if book.styles else []
        for index, (name, part) in enumerate(book.sheets):
            cited = cited_sheet(name)
            yield index, cited, 0, []
            reader = _SheetReader(inp, index + 1, shared, formats, book.date1904)
            for row, cells in reader.rows(_events(package, part, inp, settings)):
                yield index, cited, row, cells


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


# 2: numbers shown as their format, with the stored value where it differs; 3: dates and times as ISO text, in the
# workbook's date system (package B1b, 15.11.2026).
XLSX = ReaderSpec("xlsx", 3, _read, _resolve)
