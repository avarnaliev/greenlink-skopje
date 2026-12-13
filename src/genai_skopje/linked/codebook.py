"""The codebook reader of the linked-tables family (F03, 30.11.2026, experiment): a workbook or CSV with rows
"table, field, code, label, note" becomes a `Codebook` that tells the label of a code and which codes mean "no data".

Every sheet is read, whatever its name says; the sheet name and the row stay on each entry. Entries of the same table,
field and code with different labels (for example two versions of a code list) are never merged: `Codebook.codes` joins
the labels as "<a> | <b>" and `Codebook.conflicts` lists them. A code that means "no data" is found by its LABEL, never
by its number. Nothing here knows a table, field, code or label of a particular data set; the words that find the header
and the "no data" labels are `CodebookSettings`.
"""

import csv
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import chain, islice
from pathlib import PurePath

from genai_skopje.config import ReaderSettings
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.codes import CodeMap, MissingCodes, canonical_code
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.encoding import raw_lines
from genai_skopje.readers.xlsx import column_number, sheet_rows

ROLES = ("table", "field", "code", "label", "note")
_REQUIRED_ROLES = ("field", "code", "label")
_NOT_WORD = re.compile(r"[\W_]+")
# The text between two labels of one code that has more than one (`Codebook.codes`); label filters split on it.
LABEL_SEPARATOR = " | "


@dataclass(frozen=True)
class CodebookSettings:
    """Words that find the header columns (a header cell is compared after lower-casing and dropping punctuation),
    how far down the header may be, and the labels that mean "no data"."""
    table_words: tuple[str, ...] = ("table", "file", "dataset", "data set", "sheet", "entity")
    field_words: tuple[str, ...] = ("field", "variable", "column", "attribute", "item")
    code_words: tuple[str, ...] = ("code", "value", "key", "id")
    label_words: tuple[str, ...] = ("label", "description", "meaning", "name", "text", "definition")
    note_words: tuple[str, ...] = ("note", "notes", "comment", "comments", "remark", "remarks", "version")
    # A header may be on any of the first this many rows of a sheet.
    max_header_rows: int = 10
    # Cells of a workbook right of this column count are ignored (a stray far cell must not widen every row).
    max_columns: int = 50
    # A codebook file larger than this many bytes is not read.
    max_bytes: int = 20_000_000
    # A label that holds one of these phrases (whole words) means "no data / unknown / out of range / not applicable".
    missing_phrases: tuple[str, ...] = (
        "unknown", "not known", "missing", "no data", "not stated", "not recorded", "not applicable", "n/a",
        "not available", "out of range", "invalid", "undefined", "unspecified", "not reported", "no information",
        "don't know", "not specified", "not given")

    def words(self, role: str) -> tuple[str, ...]:
        return getattr(self, f"{role}_words")


@dataclass(frozen=True)
class CodeEntry:
    """One row of a codebook: `table` is "" when the entry applies to every table; `code` is canonical; `sheet` is ""
    for a CSV; `row` is the row number in the sheet (the header row counts); of a CSV the number of the table reader
    (the first record is row 0)."""
    table: str
    field: str
    code: str
    label: str
    note: str
    sheet: str
    row: int


@dataclass(frozen=True)
class Conflict:
    """One code of one field (of one table) that has more than one distinct label, with the entries that say so."""
    table: str
    field: str
    code: str
    labels: tuple[str, ...]
    entries: tuple[CodeEntry, ...]


def normalize_text(text: str) -> str:
    """Lower case, every run of punctuation and blanks one space, trimmed: how labels and words are compared."""
    return _NOT_WORD.sub(" ", text.casefold()).strip()


def table_names(table: str, names: Iterable[str]) -> set[str]:
    """Inputs: a table name and the table names of a codebook (lower case). Returns those that stand for the table:
    the same name (case ignored), else those that contain it or are contained in it; empty set when none."""
    wanted = table.strip().lower()
    known = set(names)
    if wanted in known:
        return {wanted}
    if not wanted:
        return set()
    return {name for name in known if name in wanted or wanted in name}


def _distinct_labels(entries: Iterable[CodeEntry]) -> tuple[str, ...]:
    seen: dict[str, str] = {}
    for entry in entries:
        seen.setdefault(normalize_text(entry.label), entry.label)
    return tuple(seen.values())


def _code_order(code: str) -> tuple[int, int, str]:
    return (0, int(code), code) if re.fullmatch(r"-?[0-9]+", code) else (1, 0, code)


def _name_words(name: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", name.lower()))


def _closest(name: str, owners: Sequence[str]) -> str:
    """The one of `owners` whose name shares most words with `name` (the only owner is always it); "" on a tie or when
    none shares a word."""
    if len(owners) == 1:
        return owners[0]
    shared = sorted(((len(_name_words(name) & _name_words(owner)), owner) for owner in owners), reverse=True)
    best = shared[0]
    return best[1] if best[0] > 0 and best[0] > shared[1][0] else ""


@dataclass(frozen=True)
class Codebook:
    """The entries of a codebook in the order read. `source` is the file stem of the workbook or CSV; `skipped` names
    the sheets without a recognisable header (or the reason the file could not be read)."""
    source: str
    entries: tuple[CodeEntry, ...] = ()
    skipped: tuple[str, ...] = ()
    settings: CodebookSettings = field(default_factory=CodebookSettings, compare=False, repr=False)

    @cached_property
    def _by_field(self) -> dict[str, tuple[CodeEntry, ...]]:
        grouped: dict[str, list[CodeEntry]] = {}
        for entry in self.entries:
            grouped.setdefault(entry.field, []).append(entry)
        return {name: tuple(rows) for name, rows in grouped.items()}

    @property
    def conflicts(self) -> tuple[Conflict, ...]:
        """Every (table, field, code) whose entries give more than one distinct label, in the order first seen."""
        grouped: dict[tuple[str, str, str], list[CodeEntry]] = {}
        for entry in self.entries:
            grouped.setdefault((entry.table, entry.field, entry.code), []).append(entry)
        found = []
        for (table, name, code), rows in grouped.items():
            labels = _distinct_labels(rows)
            if len(labels) > 1:
                found.append(Conflict(table, name, code, labels, tuple(rows)))
        return tuple(found)

    def ref(self, entry: CodeEntry) -> RowRef:
        """Where the entry is: the file "<stem>:<sheet>" (the stem for a CSV) and the row; field "" as for a cell."""
        file = f"{self.source}:{entry.sheet}" if entry.sheet else self.source
        return RowRef(file=file, row=entry.row, field="")

    def entries_of(self, table: str, field: str) -> dict[str, tuple[CodeEntry, ...]]:
        """Inputs: a table name and a field. Returns the entries that hold for the field of the table, by canonical
        code. Entries with no table apply to every table; entries of a table that stands for `table` (same name, else
        one contains the other) replace them for the codes they define. {} when nothing is known; never raises."""
        rows = self._by_field.get(field.strip().lower(), ())
        names = table_names(table, (entry.table for entry in rows if entry.table))
        result: dict[str, list[CodeEntry]] = {}
        for entry in rows:
            if not entry.table:
                result.setdefault(entry.code, []).append(entry)
        own: dict[str, list[CodeEntry]] = {}
        for entry in rows:
            if entry.table and entry.table in names:
                own.setdefault(entry.code, []).append(entry)
        result.update(own)
        return {code: tuple(found) for code, found in result.items()}

    def codes(self, table: str, field: str) -> CodeMap:
        """Inputs: the name of a table (file stem) and a field. Returns canonical code -> label for that field; a
        code with two different labels has the label "<a> | <b>" (see `conflicts`). {} when the codebook has none."""
        return {code: LABEL_SEPARATOR.join(_distinct_labels(found))
                for code, found in self.entries_of(table, field).items()}

    def missing(self, table: str, field: str) -> MissingCodes:
        """Inputs: a table and a field. Returns the canonical codes whose label (any of its labels) holds one of the
        settings' "no data" phrases, such as "unknown" or "out of range": found by the label, never by the number."""
        phrases = [f" {normalize_text(phrase)} " for phrase in self.settings.missing_phrases if phrase.strip()]
        found = set()
        for code, rows in self.entries_of(table, field).items():
            for entry in rows:
                label = f" {normalize_text(entry.label)} "
                if any(phrase in label for phrase in phrases):
                    found.add(code)
        return frozenset(found)

    def adapted(self, tables: Mapping[str, Iterable[str]]) -> "Codebook":
        """Inputs: the question's tables, name -> column names. Returns the codebook where a field whose entries ALL
        name a table that stands for no table of the question also holds, for every question table that has the
        column, a copy of the entries of the codebook table that gives it: the only one, else the one whose name shares
        most words with the table's name (no copy on a tie or when none shares a word). Else the codebook itself."""
        names = {name.strip().lower(): {column.strip().lower() for column in columns}
                 for name, columns in tables.items()}
        extra: list[CodeEntry] = []
        for column, rows in self._by_field.items():
            owners = {entry.table for entry in rows}
            if "" in owners or any(table_names(name, [owner]) for name in names for owner in owners):
                continue
            for name, columns in names.items():
                if column not in columns:
                    continue
                owner = _closest(name, sorted(owners))
                extra += [replace(entry, table=name) for entry in rows if entry.table == owner]
        return replace(self, entries=self.entries + tuple(extra)) if extra else self

    def conflicts_of(self, table: str, field: str) -> tuple[Conflict, ...]:
        """Inputs: a table and a field. Returns the codes of the field that have more than one distinct label, each
        with its labels and the codebook entries (their sheets and rows)."""
        return tuple(Conflict(table.strip().lower(), field.strip().lower(), code, _distinct_labels(rows), rows)
                     for code, rows in self.entries_of(table, field).items() if len(_distinct_labels(rows)) > 1)


def _header_roles(cells: Sequence[str], settings: CodebookSettings) -> dict[str, int] | None:
    """Role -> column index of a header row, or None when the field, code and label columns are not all found.
    A header cell that equals a header word takes its role first; then a cell that holds one as a word."""
    texts = [normalize_text(cell) for cell in cells]
    roles: dict[str, int] = {}
    taken: set[int] = set()
    for exact in (True, False):
        for role in ROLES:
            if role in roles:
                continue
            words = {normalize_text(word) for word in settings.words(role)}
            for index, text in enumerate(texts):
                if index in taken or not text:
                    continue
                if (text in words) if exact else bool(words & set(text.split())):
                    roles[role] = index
                    taken.add(index)
                    break
    return roles if all(role in roles for role in _REQUIRED_ROLES) else None


def _cell(row: Sequence[str], index: int | None) -> str:
    return row[index].strip() if index is not None and index < len(row) else ""


def codebook_from_rows(source: str, sheets: Mapping[str, Sequence[tuple[int, Sequence[str]]]],
                       settings: CodebookSettings = CodebookSettings()) -> Codebook:
    """Inputs: the file stem and, per sheet name, its (row number, cell texts) rows in order (a CSV: one sheet named
    ""). Finds the header row among the rows numbered up to `max_header_rows` of each sheet and reads the rows under it.
    Returns a Codebook; sheets with no recognisable header are named in `skipped`. A row without a code is left out;
    a blank field takes the field of the row above, and its table too when that is blank as well (merged cells); a blank table with a field
    means "every table"."""
    entries: list[CodeEntry] = []
    skipped: list[str] = []
    for sheet, rows in sheets.items():
        header: dict[str, int] | None = None
        start = 0
        for position, (number, cells) in enumerate(rows):
            if number > settings.max_header_rows:
                break
            header = _header_roles(cells, settings)
            if header is not None:
                start = position + 1
                break
        if header is None:
            skipped.append(sheet)
            continue
        current_table = current = ""
        for number, cells in rows[start:]:
            name = _cell(cells, header["field"]).lower()
            table = _cell(cells, header.get("table")).lower()
            if not name:
                name, table = current, table or current_table
            code = canonical_code(_cell(cells, header["code"]))
            if not name or not code:
                continue
            current, current_table = name, table
            entries.append(CodeEntry(table=table, field=name, code=code,
                                     label=_cell(cells, header["label"]), note=_cell(cells, header.get("note")),
                                     sheet=sheet, row=number))
    return Codebook(source=source, entries=tuple(entries), skipped=tuple(skipped), settings=settings)


def _xlsx_texts(inp: Input, reader_settings: ReaderSettings,
                settings: CodebookSettings) -> dict[str, list[tuple[int, list[str]]]]:
    sheets: dict[str, list[tuple[int, list[str]]]] = {}
    for sheet, number, cells in sheet_rows(inp, reader_settings):
        texts: list[str] = []
        for cell in cells:
            letters = re.match(r"[A-Z]+", cell.ref)
            if letters is None:
                continue
            index = column_number(letters.group()) - 1
            if index >= settings.max_columns:
                continue
            texts.extend([""] * (index + 1 - len(texts)))
            stored = cell.stored
            texts[index] = str(int(stored)) if isinstance(stored, float) and stored.is_integer() else cell.shown
        sheets.setdefault(sheet, []).append((number, texts))
    return sheets


def _csv_texts(inp: Input, reader_settings: ReaderSettings) -> dict[str, list[tuple[int, list[str]]]]:
    """The records of a CSV numbered as the table reader numbers them (the first record is row 0; a blank line or a
    record of empty fields has no number), read with its encoding detection. The delimiter is the one most of the first
    lines have: a title above the header must not hide it."""
    lines = raw_lines(inp, reader_settings)
    head = list(islice(lines, 50))
    sample = [line for line in head if line.strip()]
    delimiter = max(",;	", key=lambda mark: (sum(mark in line for line in sample),
                                              sum(line.count(mark) for line in sample)))
    previous = csv.field_size_limit(reader_settings.max_csv_field_chars)
    try:
        records = (record for record in csv.reader(chain(head, lines), delimiter=delimiter)
                   if any(field.strip() for field in record))
        return {"": list(enumerate(records))}
    finally:
        csv.field_size_limit(previous)


def read_codebook(inp: Input, reader_settings: ReaderSettings,
                  settings: CodebookSettings = CodebookSettings()) -> Codebook:
    """Inputs: a codebook file as an `Input` (.csv, else a workbook: .xlsx or .xlsm), the reader settings and the
    codebook settings. Returns the Codebook of the file (source = the lower-case file stem); a file that cannot be
    read gives an empty Codebook whose `skipped` says so. Never raises for a bad file."""
    stem = PurePath(inp.name).stem.lower()
    if inp.size > settings.max_bytes:
        return Codebook(source=stem, skipped=(f"unreadable: the file is {inp.size} bytes, more than the limit of "
                                              f"{settings.max_bytes}",), settings=settings)
    try:
        sheets = (_csv_texts(inp, reader_settings) if inp.suffix == ".csv"
                  else _xlsx_texts(inp, reader_settings, settings))
    except (ReadError, OSError, ValueError, csv.Error) as error:
        return Codebook(source=stem, skipped=(f"unreadable: {error}",), settings=settings)
    return codebook_from_rows(stem, sheets, settings)


def codebook_facts(codebook: Codebook, table: str, field: str, limit: int) -> list[Fact]:
    """Inputs: a codebook, a table name, a field and the most codes to list. Returns facts (topic "codebook"): how
    many codes the field has, each code with its label (first `limit` codes, in numeric order, with the codebook rows
    as refs and the notes), the codes that mean "no data" by their label, and the codes with conflicting labels (the
    labels, the rows and the sheets they come from). [] when the codebook knows nothing of the field."""
    found = codebook.entries_of(table, field)
    if not found:
        return []
    where = f"field {field.strip().lower()} of table {table.strip().lower() or '(any)'}"
    facts = [Fact("codebook", f"number of codes of {where}", len(found), "count",
                  sentence=f"The codebook lists {len(found)} codes for {where}.")]
    for code in sorted(found, key=_code_order)[:max(limit, 0)]:
        rows = found[code]
        notes = "; ".join(dict.fromkeys(entry.note for entry in rows if entry.note))
        label = LABEL_SEPARATOR.join(_distinct_labels(rows))
        facts.append(Fact("codebook", f"label of code {code} of {where}", label,
                          refs=tuple(codebook.ref(entry) for entry in rows), note=notes,
                          sentence=f"In {where}, code {code} means {label}" + (f" ({notes})" if notes else "") + "."))
    missing = sorted(codebook.missing(table, field), key=_code_order)
    if missing:
        refs = tuple(codebook.ref(entry) for code in missing for entry in found[code])
        named = ", ".join(f"{code} ({LABEL_SEPARATOR.join(_distinct_labels(found[code]))})" for code in missing)
        facts.append(Fact("codebook", f"codes of {where} whose label means no data", ", ".join(missing), refs=refs,
                          note="found by the label, not by the number",
                          sentence=f"In {where}, the codes that mean no data (by their label) are: {named}."))
    for conflict in codebook.conflicts_of(table, field):
        sheets = ", ".join(dict.fromkeys(entry.sheet or codebook.source for entry in conflict.entries))
        facts.append(Fact("codebook", f"conflicting labels of code {conflict.code} of {where}",
                          LABEL_SEPARATOR.join(conflict.labels), refs=tuple(codebook.ref(e) for e in conflict.entries),
                          note=f"the codebook says different things in: {sheets}",
                          sentence=f"In {where}, code {conflict.code} has conflicting labels "
                                   f"({' versus '.join(conflict.labels)}): the codebook says different things in "
                                   f"{sheets}."))
    return facts
