"""Where a piece of a source is: the locator after `file, ` in an evidence line. Each form is a frozen dataclass;
format_locator writes it and parse_locator reads it back. The forms the dev set writes moved here from devset.py
unchanged (package B1a, 15.11.2026)."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Source


class LocatorError(ValueError):
    """A locator text has no known form, or a locator cannot be written so that it reads back the same. The
    message never quotes the locator: its parts come from the source (review, 15.11.2026)."""


@dataclass(frozen=True)
class Cell:
    sheet: str
    cell: str


@dataclass(frozen=True)
class SheetRow:
    sheet: str
    row: int


@dataclass(frozen=True)
class Note:
    sheet: str
    note: int


@dataclass(frozen=True)
class Column:
    name: str


@dataclass(frozen=True)
class Key:
    field: str
    value: str


@dataclass(frozen=True)
class Line:
    line: int


@dataclass(frozen=True)
class Lines:
    first: int
    last: int


@dataclass(frozen=True)
class Section:
    title: str
    first: int
    last: int


@dataclass(frozen=True)
class Header:
    pass


@dataclass(frozen=True)
class Row:
    row: int


@dataclass(frozen=True)
class Feature:
    feature: int


@dataclass(frozen=True)
class Pointer:
    tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class TableHeader:
    table: str


@dataclass(frozen=True)
class TableRow:
    table: str
    row: int


@dataclass(frozen=True)
class TableCell:
    table: str
    row: int
    column: str


@dataclass(frozen=True)
class Entity:
    entity: int


# A page of a PDF document, a line of a page and lines of a page, counted from 1 (#670, 19.11.2026).
@dataclass(frozen=True)
class Page:
    page: int


@dataclass(frozen=True)
class PageLine:
    page: int
    line: int


@dataclass(frozen=True)
class PageLines:
    page: int
    first: int
    last: int


@dataclass(frozen=True)
class PageTable:
    page: int
    table: int


@dataclass(frozen=True)
class PageTableRow:
    page: int
    table: int
    row: int


# The model's description of an image (page None) or of a scanned page of a PDF document (round 013, 23.11.2026).
@dataclass(frozen=True)
class Description:
    page: int | None = None


InnerLocator = (Cell | SheetRow | Note | Column | Key | Line | Lines | Section | Header | Row | Feature | Pointer
                | TableHeader | TableRow | TableCell | Entity)
InnerLocator = InnerLocator | Page | PageLine | PageLines | PageTable | PageTableRow


@dataclass(frozen=True)
class Member:
    member: str
    locator: InnerLocator


Locator = InnerLocator | Member | Description

# These would break the `SRC | file, locator | claim` line of the submission.
_FORBIDDEN = ("|", "\n", "\r")
_HEADER = "header"
_TOP_LEVEL = "top level"
# A range is written with a hyphen; an en dash is read too (15.11.2026).
_RANGE = r"(?P<first>\d+)[-–](?P<last>\d+)"
_LINE = re.compile(r"line (?P<n>\d+)")
_LINES = re.compile(rf"lines {_RANGE}")
_SECTION = re.compile(rf'section "(?P<title>[^"]*)" \(lines {_RANGE}\)')
_ROW = re.compile(r"row (?P<n>\d+)")
_FEATURE = re.compile(r"feature (?P<n>\d+)")
_TABLE_HEADER = re.compile(r"table (?P<table>[^,=\s](?:[^,=]*[^,=\s])?) header")
_TABLE_ROW = re.compile(r"table (?P<table>[^,=\s](?:[^,=]*[^,=\s])?), row (?P<n>\d+)")
_TABLE_CELL = re.compile(
    r"table (?P<table>[^,=|\r\n\s](?:[^,=|\r\n]*[^,=|\r\n\s])?), row (?P<n>\d+), "
    r"column (?P<column>[^,=|\r\n\s](?:[^,=|\r\n]*[^,=|\r\n\s])?)"
)
_ENTITY = re.compile(r"entity #(?P<n>\d+)")
_PAGE = re.compile(r"page (?P<page>\d+)")
_PAGE_LINE = re.compile(r"page (?P<page>\d+), line (?P<n>\d+)")
_PAGE_LINES = re.compile(rf"page (?P<page>\d+), lines {_RANGE}")
_PAGE_TABLE = re.compile(r"page (?P<page>\d+), table (?P<table>\d+)")
_PAGE_TABLE_ROW = re.compile(r"page (?P<page>\d+), table (?P<table>\d+), row (?P<n>\d+)")
_DESCRIPTION = "description"
_PAGE_DESCRIPTION = re.compile(r"page (?P<page>\d+), description")
_MEMBER = re.compile(r'member "(?P<member>[^"]+)", (?P<rest>.+)')
_BAD_ESCAPE = re.compile(r"~(?![01])")
_CELL = re.compile(r"sheet (?P<sheet>.+), cell (?P<cell>[A-Z]{1,3}[1-9]\d*)")
# No "=" in the sheet: "reference=Plot row 3" is a key whose value ends in "row 3" (review, 15.11.2026).
_SHEET_ROW = re.compile(r"(?P<sheet>[^,=]+) row (?P<row>[1-9]\d*)")
_NOTE = re.compile(r"(?P<sheet>[^,]+), note (?P<note>\d+)")
_COLUMN = re.compile(r"(?P<name>[^,=]+) column")
_KEY = re.compile(r"(?P<field>[^,=]+)=(?P<value>.+)")


def format_locator(locator: Locator) -> str:
    """The locator's text. Refused (LocatorError) when it would break an evidence line or would not read back as
    the same locator, e.g. a section title with a quote or a field that starts with "/"; a reader then cites
    lines, a row or a parent instead (15.11.2026)."""
    text = _text(locator)
    kind = type(locator).__name__
    if any(mark in text for mark in _FORBIDDEN) or text != text.strip():
        raise LocatorError(f"A {kind} locator with '|', a line break or spaces at its ends would break an evidence "
                           f"line.")
    if parse_locator(text) != locator:
        raise LocatorError(f"A {kind} locator would read back as another locator.")
    return text


def can_format(locator: Locator) -> bool:
    try:
        format_locator(locator)
    except LocatorError:
        return False
    return True


def _text(locator: Locator) -> str:
    match locator:
        case Cell(sheet, cell):
            return f"sheet {sheet}, cell {cell}"
        case SheetRow(sheet, row):
            return f"{sheet} row {row}"
        case Note(sheet, note):
            return f"{sheet}, note {note}"
        case Column(name):
            return f"{name} column"
        case Key(field, value):
            return f"{field}={value}"
        case Line(line):
            return f"line {line}"
        case Lines(first, last):
            return f"lines {first}-{last}"
        case Section(title, first, last):
            return f'section "{title}" (lines {first}-{last})'
        case Header():
            return _HEADER
        case Row(row):
            return f"row {row}"
        case Feature(feature):
            return f"feature {feature}"
        case Pointer(tokens):
            # RFC 6901: "~" is written "~0" and "/" is written "~1".
            return "".join("/" + t.replace("~", "~0").replace("/", "~1") for t in tokens) or _TOP_LEVEL
        case TableHeader(table):
            return f"table {table} header"
        case TableRow(table, row):
            return f"table {table}, row {row}"
        case TableCell(table, row, column):
            return f"table {table}, row {row}, column {column}"
        case Entity(entity):
            return f"entity #{entity}"
        case Page(page):
            return f"page {page}"
        case PageLine(page, line):
            return f"page {page}, line {line}"
        case PageLines(page, first, last):
            return f"page {page}, lines {first}-{last}"
        case PageTable(page, table):
            return f"page {page}, table {table}"
        case PageTableRow(page, table, row):
            return f"page {page}, table {table}, row {row}"
        case Description(None):
            return _DESCRIPTION
        case Description(page):
            return f"page {page}, {_DESCRIPTION}"
        case Member(member, inner):
            if not isinstance(member, str) or not member or member != member.strip() or '"' in member:
                raise LocatorError("A Member locator has an unusable member name.")
            if isinstance(inner, Member):
                raise LocatorError("A Member locator cannot wrap another Member.")
            if isinstance(inner, Description):
                raise LocatorError("A Member locator cannot wrap a description.")
            return f'member "{member}", {format_locator(inner)}'
    raise LocatorError(f"A {type(locator).__name__} is not a locator.")


def parse_locator(text: str) -> Locator:
    if text == _HEADER:
        return Header()
    if text == _TOP_LEVEL:
        return Pointer()
    if text == _DESCRIPTION:
        return Description()
    if text.startswith("/"):
        return _pointer(text)
    if match := _LINE.fullmatch(text):
        return Line(_ordinal(match["n"]))
    if match := _LINES.fullmatch(text):
        return Lines(*_range(match))
    if match := _SECTION.fullmatch(text):
        return Section(match["title"], *_range(match))
    if match := _ROW.fullmatch(text):
        return Row(_ordinal(match["n"]))
    if match := _FEATURE.fullmatch(text):
        return Feature(_ordinal(match["n"]))
    if match := _TABLE_HEADER.fullmatch(text):
        return TableHeader(match["table"])
    if match := _TABLE_ROW.fullmatch(text):
        return TableRow(match["table"], _ordinal(match["n"]))
    if match := _TABLE_CELL.fullmatch(text):
        return TableCell(match["table"], _ordinal(match["n"]), match["column"])
    if match := _ENTITY.fullmatch(text):
        return Entity(_ordinal(match["n"]))
    if match := _PAGE.fullmatch(text):
        return Page(_ordinal(match["page"]))
    if match := _PAGE_LINE.fullmatch(text):
        return PageLine(_ordinal(match["page"]), _ordinal(match["n"]))
    if match := _PAGE_LINES.fullmatch(text):
        return PageLines(_ordinal(match["page"]), *_range(match))
    if match := _PAGE_TABLE.fullmatch(text):
        return PageTable(_ordinal(match["page"]), _ordinal(match["table"]))
    if match := _PAGE_TABLE_ROW.fullmatch(text):
        return PageTableRow(_ordinal(match["page"]), _ordinal(match["table"]), _ordinal(match["n"]))
    if match := _PAGE_DESCRIPTION.fullmatch(text):
        return Description(_ordinal(match["page"]))
    if match := _MEMBER.fullmatch(text):
        return _member(match["member"], match["rest"])
    if match := _CELL.fullmatch(text):
        return Cell(match["sheet"], match["cell"])
    if match := _SHEET_ROW.fullmatch(text):
        return SheetRow(match["sheet"], int(match["row"]))
    if match := _NOTE.fullmatch(text):
        return Note(match["sheet"], int(match["note"]))
    if match := _COLUMN.fullmatch(text):
        return Column(match["name"])
    if match := _KEY.fullmatch(text):
        return Key(match["field"], match["value"])
    raise LocatorError("The text is an unknown locator form.")


def evidence_problem(line: str, sources: Mapping[str, Source], data_dir: Path, settings: ReaderSettings,
                     cache_dir: Path | None = None) -> str | None:
    """Why the evidence line `SOURCE_ID | file, locator | claim` does not point at a real, non-empty place of its
    source, or None. The source is found by its ID, so two sources with the same file name are told apart, and
    the place is read by that source's reader (package B1a, 15.11.2026), through the cache when a folder is given
    (package B1b, 15.11.2026). The claim itself is not checked."""
    parts = [part.strip() for part in line.split("|")]
    if len(parts) != 3 or not all(parts):
        return f"{line}: not 'SOURCE_ID | file, locator | claim'."
    source_id, cited, _ = parts
    if source_id not in sources:
        return f"{line}: unknown source {source_id}."
    source = sources[source_id]
    prefix = f"{source.original_file}, "
    if not cited.startswith(prefix):
        return f"{source_id}: '{cited}' does not start with '{prefix}'."
    try:
        locator = parse_locator(cited[len(prefix):])
        # Imported here: the readers build on this module.
        from genai_skopje.readers.dispatch import resolve_source
        text = resolve_source(data_dir, source, locator, settings, cache_dir)
    except (DataError, LocatorError) as error:
        return f"{source_id}: {error}"
    if text is None:
        return f"{source_id} | {cited}: {source.original_file} has no such place."
    return None if text.strip() else f"{source_id} | {cited}: the place is empty."


def _ordinal(digits: str) -> int:
    if int(digits) < 1:
        raise LocatorError("Lines, rows and features are counted from 1.")
    return int(digits)


def _range(match: re.Match) -> tuple[int, int]:
    first, last = _ordinal(match["first"]), _ordinal(match["last"])
    if last < first:
        raise LocatorError("A range of lines ends before it starts.")
    return first, last


def _pointer(text: str) -> Pointer:
    tokens = text[1:].split("/")
    if any(_BAD_ESCAPE.search(token) for token in tokens):
        raise LocatorError("In a JSON Pointer '~' is followed by 0 or 1.")
    return Pointer(tuple(t.replace("~1", "/").replace("~0", "~") for t in tokens))


def _member(member: str, rest: str) -> Member:
    if member != member.strip():
        raise LocatorError("A Member locator cannot have spaces at the ends of its member name.")
    inner = parse_locator(rest)
    if isinstance(inner, Member):
        raise LocatorError("A Member locator cannot wrap another Member.")
    if isinstance(inner, Description):
        raise LocatorError("A Member locator cannot wrap a description.")
    return Member(member, inner)
