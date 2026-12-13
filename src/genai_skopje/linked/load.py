"""Recognising and reading the codebook and the linked tables of a question (family F03, 30.11.2026, experiment).

A question is of this family when its sources (never a guide) hold a codebook that `read_codebook` reads into at least
`min_entries` entries, and at least one CSV table with a column that is a field of the codebook, or a table of changes
(long form: key, variable, old value, new value, date of change; its columns may have older names than the other
tables, so no shared key is looked for). Links between tables are an option, not a condition. Only `.csv` files are
tables: a text extracted from a document and an HTML page are documents of the question. Recognition is cheap when it
fails: only the workbooks and the small CSV files are tried as a codebook, and no table is read before the codebook is
found and the sizes of the tables are within the limits.

The values are the text of the CSV, read with the table reader of the package (its encoding detection and its row
numbers: the header is row 0, a blank line gets no number), so data row n is index n-1 of every column. Nothing here
knows the name of any table, column or code of a particular data set.
"""

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.linked.changes import ChangeColumns, guess_change_columns
from genai_skopje.linked.codebook import Codebook, CodebookSettings, read_codebook
from genai_skopje.linked.table import Table, TableSet
from genai_skopje.readers import ReadError
from genai_skopje.readers.dispatch import source_input
from genai_skopje.readers.tables import _rows
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.guides import is_guide

# The reasons a question has no linked tables with a codebook, as short codes of the trace.
NO_CODEBOOK = "no_codebook"
NO_LINKED_TABLES = "no_linked_tables"
LINKED_UNREADABLE = "linked_unreadable"
LINKED_TOO_LARGE = "linked_too_large"
_BOOKS = (".xlsx", ".xlsm")
_CACHE_SIZE = 2
# The CSV files a question has when one of them is the codebook: it and at least one table.
_CSV_WITH_BOOK = 2


class LinkedError(Exception):
    """The question has no linked tables with a codebook that can be used; `code` says why."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class LoadedLinked:
    """The tables (with the codes of the codebook for their columns), the codebook and where each comes from."""
    tables: TableSet
    codebook: Codebook
    codebook_source: Source
    # table name (lower-case file stem) -> its source.
    files: Mapping[str, Source]
    # The tables of changes (long form) among the tables, by name, with the roles of their columns.
    changes: Mapping[str, ChangeColumns] = field(default_factory=dict)


@dataclass(frozen=True)
class LinkedLimits:
    """The limits of one read: bytes of one table file, rows of all tables, bytes of a CSV and of a workbook that may
    be a codebook, and the fewest entries a codebook has."""
    max_file_bytes: int
    max_rows: int
    max_codebook_csv_bytes: int
    max_codebook_bytes: int
    min_entries: int


def _stem(source: Source) -> str:
    return PurePath(source.original_file).stem.strip().lower()


def _suffix(source: Source) -> str:
    return PurePath(source.original_file).suffix.lower()


def _usable(question: Question, manifest: Mapping[str, Source], retrieval: RetrievalSettings,
            skip_ids: frozenset[str]) -> list[Source]:
    """The sources of the question that are not guides, in the order of the question."""
    found = []
    for source_id in question.source_ids:
        source = manifest.get(source_id)
        if source is not None and source_id not in skip_ids and not is_guide(source, retrieval):
            found.append(source)
    return found


def _find_codebook(sources: Sequence[Source], data_dir, readers: ReaderSettings, limits: LinkedLimits, cache_dir
                   ) -> tuple[Source, Codebook] | None:
    """The first workbook (not over `max_codebook_bytes`), or small CSV, that reads into enough entries. A CSV is
    tried only when there are at least three CSV files: the codebook and two tables."""
    csv_files = sum(_suffix(source) == ".csv" for source in sources)
    for source in sources:
        suffix = _suffix(source)
        small_book = suffix in _BOOKS and source.bytes <= limits.max_codebook_bytes
        small_csv = suffix == ".csv" and csv_files >= _CSV_WITH_BOOK and source.bytes <= limits.max_codebook_csv_bytes
        if not (small_book or small_csv):
            continue
        try:
            book = read_codebook(source_input(data_dir, source, readers, cache_dir), readers, CodebookSettings())
        except (DataError, OSError):
            continue
        if len(book.entries) >= limits.min_entries:
            return source, book
    return None


def _table(source: Source, data_dir, readers: ReaderSettings, allowance: list[int], cache_dir) -> Table:
    columns: dict[str, list[str]] = {}
    for number, names, fields in _rows(source_input(data_dir, source, readers, cache_dir), readers):
        if number == 0:
            for name in names:
                base = key = name.strip().lower()
                count = 1
                while key in columns:
                    count += 1
                    key = f"{base}_{count}"
                columns[key] = []
            continue
        if allowance[0] <= 0:
            raise LinkedError(LINKED_TOO_LARGE)
        allowance[0] -= 1
        # By position: names that differ only by case are different columns, each with its own values.
        for index, key in enumerate(columns):
            columns[key].append(sys.intern(fields[index][1].strip() if index < len(fields) else ""))
    return Table(_stem(source), columns)


def _table_sources(sources: Sequence[Source], codebook_id: str) -> dict[str, Source]:
    """The CSV sources by table name; a later source with the stem of an earlier one is left out (no choice)."""
    found: dict[str, Source] = {}
    for source in sources:
        if _suffix(source) == ".csv" and source.source_id != codebook_id:
            found.setdefault(_stem(source), source)
    return found


def _with_codes(tables: Mapping[str, Table], codebook: Codebook) -> TableSet:
    codes, missing = {}, {}
    for name, table in tables.items():
        for column in table.columns:
            found = codebook.codes(name, column)
            if found:
                codes[(name, column)] = found
                missing[(name, column)] = codebook.missing(name, column)
    return TableSet(dict(tables), codes, missing)


def change_tables(tables: TableSet) -> dict[str, ChangeColumns]:
    """The tables that look like a table of changes: key, variable and an old or a new value (generic header words)."""
    found = {}
    for name, table in tables.tables.items():
        spec = guess_change_columns(table.columns)
        if spec is not None and (spec.old or spec.new):
            # The key columns in order of their distinct values, the main key (most distinct values) first; a tie
            # keeps the order of the table.
            ranked = sorted(spec.keys, key=lambda column: -len(set(table.columns[column])))
            found[name] = replace(spec, keys=tuple(ranked))
    return found


def read_linked(sources: Sequence[Source], data_dir, readers: ReaderSettings, limits: LinkedLimits,
                cache_dir=None) -> LoadedLinked:
    """The codebook and the tables among `sources` (no guides); LinkedError with the reason when there are none."""
    if not any(_suffix(source) == ".csv" for source in sources):
        raise LinkedError(NO_LINKED_TABLES)  # no workbook is read to find that out
    book = _find_codebook(sources, data_dir, readers, limits, cache_dir)
    if book is None:
        raise LinkedError(NO_CODEBOOK)
    codebook_source, codebook = book
    candidates = _table_sources(sources, codebook_source.source_id)
    if not candidates:
        raise LinkedError(NO_LINKED_TABLES)
    if any(source.bytes > limits.max_file_bytes for source in candidates.values()):
        raise LinkedError(LINKED_TOO_LARGE)
    allowance = [limits.max_rows]
    tables: dict[str, Table] = {}
    try:
        for name, source in candidates.items():
            tables[name] = _table(source, data_dir, readers, allowance, cache_dir)
    except ReadError as error:
        raise LinkedError(LINKED_TOO_LARGE if error.kind == "too_large" else LINKED_UNREADABLE) from error
    except (DataError, OSError, ValueError) as error:
        raise LinkedError(LINKED_UNREADABLE) from error
    # A field the codebook gives to a table the question does not have reaches the tables that have the column.
    codebook = codebook.adapted({name: table.columns for name, table in tables.items()})
    tableset = _with_codes(tables, codebook)
    changes = change_tables(tableset)
    if not tableset.codes and not changes:
        raise LinkedError(NO_LINKED_TABLES)  # no column of any table is a field of the codebook
    return LoadedLinked(tableset, codebook, codebook_source, candidates, changes)


_cache: dict[tuple, LoadedLinked | str] = {}


def find_linked(question: Question, manifest: Mapping[str, Source], data_dir, readers: ReaderSettings,
                retrieval: RetrievalSettings, limits: LinkedLimits, cache_dir=None,
                skip_ids: frozenset[str] = frozenset()) -> LoadedLinked:
    """The codebook and the linked tables of the question, read; LinkedError with the reason when there are none. The
    result, a failure too, is kept for the next question with the same sources."""
    sources = _usable(question, manifest, retrieval, skip_ids)
    key = (str(Path(data_dir)), limits, tuple((source.source_id, source.sha256) for source in sources))
    if key not in _cache:
        if len(_cache) >= _CACHE_SIZE:
            _cache.pop(next(iter(_cache)))
        try:
            _cache[key] = read_linked(sources, data_dir, readers, limits, cache_dir)
        except LinkedError as error:
            _cache[key] = error.code
    found = _cache[key]
    if isinstance(found, str):
        raise LinkedError(found)
    return found
