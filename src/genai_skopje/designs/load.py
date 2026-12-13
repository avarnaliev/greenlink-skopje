"""Recognising and reading a design table from the sources of a question.

A *design table* is a table of settings of a simulation or an experiment in which every column is a variable of a
published *variable catalogue* (a JSON document with a list `variables`; each item has at least `name` and `role`).
The same table may be given twice: as a workbook (`.xlsx`) and as a delimited text file (`.csv`). Text documents of the
question (a guide, notes) say how to read it. Only the sources of the question itself are looked at: `sources` may be a
whole manifest and is only indexed by the question's ids.

A table qualifies when its header names are all catalogue variables with the role Feature or Target, at least one is a
Target, and every data cell is a number. Nothing here knows any name, sheet, file or value of a particular data set.

Row numbers: a workbook row keeps its worksheet number (the header is a row too); a CSV row keeps the number the
package reader gives a record (the header is 0, the first data record 1), the number its `Row` locator resolves.

Places (`RowRef`, resolved by `designs.provider`): `RowRef(source_id, row, field)` where `field` is "" for a CSV row (row
None: the header), "row" + SEP + sheet for a worksheet row, "cell" + SEP + sheet + SEP + cell for a cell, "ptr" + SEP +
tokens joined by SEP for a JSON Pointer of the catalogue, and "line" for a line of a text document (row = the line).
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.designs.words import Words
from genai_skopje.families.provider import NotRecognized
from genai_skopje.gtfs.facts import RowRef
from genai_skopje.readers import tables as table_reader
from genai_skopje.readers import xlsx as xlsx_reader
from genai_skopje.readers.dispatch import source_input
from genai_skopje.readers.encoding import text_lines
from genai_skopje.readers.xmlsafe import START
from genai_skopje.readers.ziplimits import SafeZip

NO_CATALOGUE = "no_catalogue"
NO_TABLE = "no_design_table"
TOO_BIG = "too_big"
UNREADABLE = "unreadable"

FEATURE, TARGET = "Feature", "Target"
WORKBOOK, CSV, CATALOGUE, GUIDE = "workbook", "csv", "catalogue", "guide"
SEP = "\x1f"
_WORKBOOK_SUFFIXES = (".xlsx", ".xlsm")
_CSV_SUFFIXES = (".csv", ".tsv")
_TEXT_SUFFIXES = (".txt", ".md")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?")
_REF = re.compile(r"([A-Z]{1,3})([1-9]\d*)")
_CACHE_SIZE = 4


class _TooBig(Exception):
    pass


class _Rejected(Exception):
    """A table whose header is made of catalogue variables but which is not accepted as a design table."""


@dataclass(frozen=True)
class Variable:
    """A variable of the catalogue; `pointer` is the JSON Pointer of its object; `units` is None when not given."""
    name: str
    role: str
    type: str
    description: str
    units: str | None
    missing: str | None
    pointer: tuple[str, ...]


@dataclass(frozen=True)
class Field:
    """A scalar field of the data-set object of the catalogue (number of instances, a flag, ...)."""
    name: str
    value: object
    pointer: tuple[str, ...]


@dataclass(frozen=True)
class TextField:
    """A long text of the catalogue (a summary, say) and its pointer: read by the guide kind."""
    pointer: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Catalogue:
    key: str
    variables: tuple[Variable, ...]
    fields: tuple[Field, ...] = ()
    texts: tuple[TextField, ...] = ()

    @property
    def by_name(self) -> Mapping[str, Variable]:
        return {item.name: item for item in reversed(self.variables)}

    def role_of(self, name: str) -> str:
        found = self.by_name.get(name)
        return found.role if found else ""


@dataclass(frozen=True)
class Row:
    """A data row: its physical number, the value of each column as a float (None: blank) and as stored text ("" blank)."""
    number: int
    values: tuple[float | None, ...]
    texts: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    """A qualifying table. `columns` are the catalogue variable names in header order; for a workbook `letters` are the
    column letters, `header_row` the header's worksheet number and `sheet` the cited sheet name; for a CSV `name` is the
    file name and `sheet` is ""."""
    key: str
    kind: str
    name: str
    sheet: str
    columns: tuple[str, ...]
    letters: tuple[str, ...]
    header_row: int
    rows: tuple[Row, ...]

    def index(self, name: str) -> int | None:
        return self.columns.index(name) if name in self.columns else None

    @property
    def label(self) -> str:
        return f"sheet {self.sheet} of {self.name}" if self.kind == WORKBOOK else self.name


@dataclass(frozen=True)
class SheetLayout:
    """What a worksheet holds and how it is formatted (every sheet of every workbook, qualifying or not)."""
    key: str
    index: int
    name: str
    values: frozenset[tuple[int, int]]  # (row, column) of the cells that hold a value
    dimension: tuple[int, int, int, int] | None  # declared extent (first column, first row, last column, last row)
    dimension_text: str
    styled_rows: frozenset[int]  # worksheet rows with a formatted cell (empty or not)
    styled_columns: frozenset[int]

    @property
    def value_rows(self) -> tuple[int, ...]:
        return tuple(sorted({row for row, _ in self.values}))


@dataclass(frozen=True)
class Document:
    key: str
    name: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class FileInfo:
    key: str
    source: Source
    role: str  # workbook, csv, catalogue, guide


@dataclass(frozen=True)
class Design:
    """The catalogue, the qualifying tables (the primary first, the others are its copies), every worksheet layout and
    the text documents of a question."""
    catalogue: Catalogue
    tables: tuple[Table, ...]
    sheets: tuple[SheetLayout, ...]
    documents: tuple[Document, ...]
    files: tuple[FileInfo, ...]

    @property
    def primary(self) -> Table:
        return self.tables[0]

    @property
    def copies(self) -> tuple[Table, ...]:
        return self.tables[1:]

    def info(self, key: str) -> FileInfo | None:
        return next((item for item in self.files if item.key == key), None)

    def layout_of(self, table: Table) -> SheetLayout | None:
        return next((item for item in self.sheets if item.key == table.key and item.name == table.sheet), None)

    def roles(self, role: str) -> tuple[str, ...]:
        """The catalogue names of the primary table's columns with a role."""
        return tuple(name for name in self.primary.columns if self.catalogue.role_of(name) == role)


# ------------------------------------------------------------------------------------------------ references


def column_number(letters: str) -> int:
    return xlsx_reader.column_number(letters)


def column_letters(number: int) -> str:
    return xlsx_reader.column_letters(number)


def split_ref(ref: str) -> tuple[int, int] | None:
    """(row, column) of a cell reference such as B7; None when it is not one."""
    match = _REF.fullmatch(ref)
    return (int(match[2]), column_number(match[1])) if match else None


def cell_ref(row: int, column: int) -> str:
    return f"{column_letters(column)}{row}"


def row_ref(table: Table, row: Row) -> RowRef:
    """The place of a data row of a table."""
    if table.kind == WORKBOOK:
        return RowRef(table.key, row.number, f"row{SEP}{table.sheet}")
    return RowRef(table.key, row.number)


def header_ref(table: Table) -> RowRef:
    if table.kind == WORKBOOK:
        return RowRef(table.key, table.header_row, f"row{SEP}{table.sheet}")
    return RowRef(table.key, None)


def cell_place(table: Table, row: Row, column: int) -> RowRef:
    """The place of one cell: a workbook cell, or the row of a CSV (which has no cell locator)."""
    if table.kind == WORKBOOK:
        return RowRef(table.key, None, f"cell{SEP}{table.sheet}{SEP}{table.letters[column]}{row.number}")
    return RowRef(table.key, row.number)


def sheet_row_ref(layout: SheetLayout, row: int) -> RowRef:
    return RowRef(layout.key, row, f"row{SEP}{layout.name}")


def pointer_ref(key: str, pointer: Sequence[str]) -> RowRef:
    return RowRef(key, None, SEP.join(("ptr", *pointer)))


def line_ref(key: str, line: int) -> RowRef:
    return RowRef(key, line, "line")


# ------------------------------------------------------------------------------------------------ the catalogue


def _text(value: object) -> str:
    return "" if value is None else str(value)


def _missing(value: object) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value) or None
    return str(value)


def _units(value: object) -> str | None:
    text = _text(value).strip()
    return text or None


def _variable_list(value: object) -> bool:
    return (isinstance(value, list) and any(isinstance(item, dict) and isinstance(item.get("name"), str)
                                            and isinstance(item.get("role"), str) for item in value))


def _find_list(data: object, path: tuple[str, ...], depth: int) -> tuple[tuple[str, ...], list, dict | None] | None:
    """(pointer of the list, the list, the object that holds it or None) of the variable list of a JSON value."""
    if _variable_list(data):
        return path, data, None
    if depth <= 0 or not isinstance(data, dict):
        return None
    if _variable_list(data.get("variables")):
        return (*path, "variables"), data["variables"], data
    for name, value in data.items():
        if isinstance(value, dict):
            found = _find_list(value, (*path, str(name)), depth - 1)
            if found:
                return found
    return None


def _long_texts(value: object, path: tuple[str, ...], skip: tuple[str, ...], minimum: int, out: list[TextField],
                depth: int = 4) -> None:
    if path == skip or depth < 0:
        return
    if isinstance(value, str):
        if len(value.strip()) >= minimum:
            out.append(TextField(path, value.strip()))
    elif isinstance(value, dict):
        for name, item in value.items():
            _long_texts(item, (*path, str(name)), skip, minimum, out, depth - 1)
    elif isinstance(value, list):
        for number, item in enumerate(value):
            _long_texts(item, (*path, str(number)), skip, minimum, out, depth - 1)


def read_catalogue(key: str, data: object, w: Words) -> Catalogue | None:
    """The catalogue of a parsed JSON document, None when it has no variable list with names and roles."""
    found = _find_list(data, (), w.catalogue_depth)
    if found is None:
        return None
    path, items, owner = found
    variables = []
    for number, item in enumerate(items[:w.max_variables]):
        if isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("role"), str):
            variables.append(Variable(item["name"], item["role"], _text(item.get("type")),
                                      _text(item.get("description")).strip(), _units(item.get("units")),
                                      _missing(item.get("missing_values")), (*path, str(number))))
    fields: list[Field] = []
    texts: list[TextField] = []
    root = owner if owner is not None else {}
    base = path[:-1] if owner is not None else ()
    for name, value in root.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            fields.append(Field(str(name), value, (*base, str(name))))
    _long_texts(root, base, path, w.guide_text_min_chars, texts)
    return Catalogue(key, tuple(variables), tuple(fields), tuple(texts))


# ------------------------------------------------------------------------------------------------ the tables


def _qualifies(names: Sequence[str], catalogue: Catalogue, w: Words) -> bool:
    if len(names) > w.max_columns:
        raise _TooBig
    if not names or len(set(names)) != len(names):
        return False
    roles = [catalogue.role_of(name) for name in names]
    return all(role in (FEATURE, TARGET) for role in roles) and TARGET in roles


def _declined(names: Sequence[str], catalogue: Catalogue) -> None:
    """Not a design table: ignored when its header is not made of catalogue variables, else rejected."""
    if names and all(name in catalogue.by_name for name in names):
        raise _Rejected
    return None


def _number(text: str, comma: bool) -> float | None:
    text = text.strip()
    if not _NUMBER.fullmatch(text):
        return None
    if "," in text:
        if not comma or "." in text or text.count(",") > 1:
            return None
        text = text.replace(",", ".")
    value = float(text)
    return value if value == value and abs(value) != float("inf") else None


def _csv_table(source: Source, inp, readers: ReaderSettings, catalogue: Catalogue, w: Words) -> Table | None:
    names: list[str] = []
    rows: list[Row] = []
    comma = table_reader._delimiter(inp, readers) != ","
    for number, record in table_reader._records(inp, readers):
        if number == 0:
            names = [item.strip() for item in record]
            if not _qualifies(names, catalogue, w):
                return _declined(names, catalogue)
            continue
        if len(rows) >= w.max_rows or (len(rows) + 2) * len(names) > w.max_cells:
            raise _TooBig
        if len(record) > len(names):
            raise _Rejected
        texts = [item.strip() for item in record] + [""] * (len(names) - len(record))
        values = []
        for text in texts:
            if not text:
                values.append(None)
                continue
            value = _number(text, comma)
            if value is None:
                raise _Rejected
            values.append(value)
        rows.append(Row(number, tuple(values), tuple(texts)))
    if not names:
        return None
    if not rows:
        raise _Rejected
    return Table(source.source_id, CSV, source.original_file, "", tuple(names), (), 0, tuple(rows))


def _sheet_table(source: Source, name: str, cells: Mapping[int, Mapping[int, object]], catalogue: Catalogue,
                 w: Words) -> Table | None:
    if not cells:
        return None
    header_number = min(cells)
    header = cells[header_number]
    columns = sorted(header)
    names = []
    for column in columns:
        stored = header[column].stored
        if not isinstance(stored, str) or not stored.strip():
            return None
        names.append(stored.strip())
    if not _qualifies(names, catalogue, w):
        return _declined(names, catalogue)
    rows = []
    for number in sorted(cells):
        if number == header_number:
            continue
        if len(rows) >= w.max_rows:
            raise _TooBig
        line = cells[number]
        if set(line) - set(columns):
            raise _Rejected
        values, texts = [], []
        for column in columns:
            cell = line.get(column)
            if cell is None:
                values.append(None)
                texts.append("")
                continue
            stored = cell.stored
            if isinstance(stored, bool) or not isinstance(stored, float):
                raise _Rejected
            values.append(stored)
            texts.append(xlsx_reader.number_text(stored))
        rows.append(Row(number, tuple(values), tuple(texts)))
    if not rows:
        raise _Rejected
    letters = tuple(column_letters(column) for column in columns)
    return Table(source.source_id, WORKBOOK, source.original_file, name, tuple(names), letters, header_number,
                 tuple(rows))


def _local(tag: str) -> str:
    return tag.rpartition(":")[2]


def _range(text: str) -> tuple[int, int, int, int] | None:
    first, _, last = text.strip().partition(":")
    one, two = split_ref(first), split_ref(last or first)
    if one is None or two is None:
        return None
    return one[1], one[0], two[1], two[0]


def _formatting(inp, readers: ReaderSettings, budget: int) -> list[tuple[str, tuple | None, frozenset[int], frozenset[int]]]:
    """(dimension text, extent, formatted rows, formatted columns) of each sheet, from the worksheet parts: a cell with a
    style counts, empty or not, which the package reader does not show."""
    found = []
    with SafeZip(inp, readers) as package:
        book = xlsx_reader._workbook(package, inp, readers)
        for _, part in book.sheets:
            dimension, rows, columns = "", set(), set()
            for event in xlsx_reader._events(package, part, inp, readers):
                if event[0] != START:
                    continue
                tag, attributes = _local(event[1]), event[2]
                if tag == "dimension":
                    dimension = attributes.get("ref", "")
                elif tag == "c" and attributes.get("s") is not None:
                    place = split_ref(attributes.get("r", ""))
                    if place:
                        rows.add(place[0])
                        columns.add(place[1])
                        if len(rows) + len(columns) > budget:
                            raise _TooBig
            found.append((dimension, _range(dimension) if dimension else None, frozenset(rows), frozenset(columns)))
    return found


def _read_workbook(source: Source, inp, readers: ReaderSettings, catalogue: Catalogue, w: Words
                   ) -> tuple[list[Table], list[SheetLayout]]:
    sheets: list[tuple[str, dict[int, dict[int, object]]]] = []
    total = 0
    for _, name, row, cells in xlsx_reader._rows(inp, readers):
        if row == 0:
            sheets.append((name, {}))
            continue
        total += len(cells)
        if total > w.max_cells:
            raise _TooBig
        line = sheets[-1][1].setdefault(row, {})
        for cell in cells:
            match = _REF.fullmatch(cell.ref)
            line[column_number(match[1])] = cell
    format_info = _formatting(inp, readers, w.max_cells)
    tables, layouts = [], []
    for index, (name, cells) in enumerate(sheets):
        values = frozenset((row, column) for row, line in cells.items() for column in line)
        dimension, extent, rows, columns = format_info[index] if index < len(format_info) else ("", None, frozenset(),
                                                                                              frozenset())
        layouts.append(SheetLayout(source.source_id, index, name, values, extent, dimension, rows, columns))
        table = _sheet_table(source, name, cells, catalogue, w)
        if table is not None:
            tables.append(table)
    return tables, layouts


# ------------------------------------------------------------------------------------------------ the question


@dataclass
class _Loaded:
    catalogue: Catalogue | None = None
    tables: list[Table] = field(default_factory=list)
    sheets: list[SheetLayout] = field(default_factory=list)
    documents: list[Document] = field(default_factory=list)
    files: list[FileInfo] = field(default_factory=list)
    problem: str = ""
    # Why a table source of the question could not be used (unreadable, too big, not a design table): never replaced
    # by another copy of the table.
    table_problem: str = ""
    catalogue_seen: bool = False


_cache: dict[tuple, _Loaded] = {}


def _suffix(source: Source) -> str:
    return PurePosixPath(source.original_file.replace("\\", "/")).suffix.lower()


def _read_json(source: Source, inp, w: Words, readers: ReaderSettings) -> object:
    if inp.size > readers.max_json_bytes:
        raise _TooBig
    with inp.open() as handle:
        return json.loads(handle.read().decode("utf-8-sig"))


def _load(question: Question, sources: Mapping[str, Source], data_dir: Path, readers: ReaderSettings, w: Words,
          cache_dir: Path | None) -> _Loaded:
    chosen = [sources[item] for item in dict.fromkeys(question.source_ids) if item in sources]
    key = (str(data_dir), w.max_file_bytes, w.max_rows, w.max_cells, tuple((item.source_id, item.sha256) for item in chosen))
    if key in _cache:
        return _cache[key]
    loaded = _Loaded()
    json_sources: list[tuple[Source, object]] = []
    table_sources: list[Source] = []
    for source in chosen:
        suffix = _suffix(source)
        if suffix not in (*_WORKBOOK_SUFFIXES, *_CSV_SUFFIXES, ".json", *_TEXT_SUFFIXES):
            continue
        try:
            if source.bytes > w.max_file_bytes:
                raise _TooBig
            inp = source_input(data_dir, source, readers, cache_dir)
            if suffix == ".json":
                json_sources.append((source, _read_json(source, inp, w, readers)))
            elif suffix in _TEXT_SUFFIXES:
                loaded.documents.append(Document(source.source_id, source.original_file,
                                                 tuple(text_lines(inp, readers))))
                loaded.files.append(FileInfo(source.source_id, source, GUIDE))
            else:
                table_sources.append(source)
        except _TooBig:
            loaded.problem = loaded.problem or TOO_BIG
            if suffix in (*_WORKBOOK_SUFFIXES, *_CSV_SUFFIXES):
                loaded.table_problem = loaded.table_problem or TOO_BIG
        except (DataError, OSError, ValueError, RecursionError):
            # A damaged guide is only not read; a damaged catalogue or table is the reason of an unreadable question.
            if suffix not in _TEXT_SUFFIXES:
                loaded.problem = loaded.problem or UNREADABLE
            if suffix in (*_WORKBOOK_SUFFIXES, *_CSV_SUFFIXES):
                loaded.table_problem = loaded.table_problem or UNREADABLE
    for source, data in json_sources:
        catalogue = read_catalogue(source.source_id, data, w)
        if catalogue is not None and catalogue.variables:
            loaded.catalogue = catalogue
            loaded.files.append(FileInfo(source.source_id, source, CATALOGUE))
            break
    if loaded.catalogue is not None:
        for source in table_sources:
            try:
                inp = source_input(data_dir, source, readers, cache_dir)
                if _suffix(source) in _WORKBOOK_SUFFIXES:
                    tables, layouts = _read_workbook(source, inp, readers, loaded.catalogue, w)
                    role = WORKBOOK
                else:
                    table = _csv_table(source, inp, readers, loaded.catalogue, w)
                    tables, layouts, role = ([table] if table else []), [], CSV
            except _TooBig:
                loaded.problem = loaded.problem or TOO_BIG
                loaded.table_problem = loaded.table_problem or TOO_BIG
                continue
            except _Rejected:
                loaded.table_problem = loaded.table_problem or NO_TABLE
                continue
            except (DataError, OSError, ValueError, KeyError, IndexError, RecursionError):
                loaded.problem = loaded.problem or UNREADABLE
                loaded.table_problem = loaded.table_problem or UNREADABLE
                continue
            loaded.tables.extend(tables)
            loaded.sheets.extend(layouts)
            loaded.files.append(FileInfo(source.source_id, source, role))
    if len(_cache) >= _CACHE_SIZE:
        _cache.pop(next(iter(_cache)))
    _cache[key] = loaded
    return loaded


def _named(text: str, names: Sequence[str]) -> str | None:
    """The longest name that stands in the text as a whole word (any case)."""
    best = None
    for name in names:
        if name and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.IGNORECASE):
            if best is None or len(name) > len(best):
                best = name
    return best


def find_design(question: Question, sources: Mapping[str, Source], data_dir: Path, readers: ReaderSettings, w: Words,
                cache_dir: Path | None = None) -> Design:
    """The design of a question, or NotRecognized: `no_catalogue` without a variable catalogue among the question's
    sources, `no_design_table` without a qualifying table, `too_big` or `unreadable` when a file of the question over a
    limit or damaged is the reason, and also `no_design_table` when a table of the question has catalogue variables for its
    header but is not accepted (a text cell, a role other than Feature and Target): no copy takes its place. The primary table is the workbook sheet the Context names when it qualifies, else
    the first qualifying workbook sheet, else the first qualifying CSV."""
    loaded = _load(question, sources, data_dir, readers, w, cache_dir)
    if loaded.catalogue is None:
        raise NotRecognized(loaded.problem or NO_CATALOGUE)
    if loaded.table_problem:
        # A table of the question that cannot be used is never replaced by its copy.
        raise NotRecognized(loaded.table_problem)
    if not loaded.tables:
        raise NotRecognized(loaded.problem or NO_TABLE)
    workbook = [item for item in loaded.tables if item.kind == WORKBOOK]
    csv_tables = [item for item in loaded.tables if item.kind == CSV]
    named = _named(question.context, [item.sheet for item in workbook])
    ordered = workbook + csv_tables
    first = next((item for item in workbook if item.sheet == named), None) if named else None
    first = first or ordered[0]
    tables = (first, *(item for item in ordered if item is not first))
    return Design(loaded.catalogue, tables, tuple(loaded.sheets), tuple(loaded.documents), tuple(loaded.files))
