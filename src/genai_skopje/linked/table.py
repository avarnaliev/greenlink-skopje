"""Columnar tables for the linked-tables family (F03, 30.11.2026, experiment): a table read from CSV (or built from
columns), with lazy caches of canonical codes, numbers, keys and indexes, and the `TableSet` that the fact functions
of `relations`, `compute` and `lookup` take.

Nothing here knows the name of any table, column or code: names, ways and filters come from the caller at answer
time. No function raises for a missing table or column; it returns None (or an empty result) and the fact functions
turn that into a fact that says "cannot be determined".
"""

import csv
import io
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from genai_skopje.config import ReaderSettings, load_reader_settings
from genai_skopje.dataset import DataError
from genai_skopje.linked.codes import CodeMap, Columns, MissingCodes, canonical_code, column_of
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.encoding import detect_encoding

# A key of a way: the canonical codes of the way's columns for one row.
Key = tuple[str, ...]
_DELIMITERS = (",", ";", "\t", "|")


def _delimiter_of(text: str) -> str:
    header = text.split("\n", 1)[0]
    return max(_DELIMITERS, key=lambda d: (header.count(d), d == ","))


class Table:
    """A table: a name and `Columns` (all of the same length). Row n (1-based) is index n-1 of every column.

    The caches (canonical codes, numbers, keys, indexes) are built on first use and kept, so a computation after the
    first one only walks lists. A key with an empty part (a cell with no value) never links to anything."""

    def __init__(self, name: str, columns: Columns) -> None:
        lengths = {len(values) for values in columns.values()}
        if len(lengths) > 1:
            raise ValueError(f"columns of table {name!r} differ in length: {sorted(lengths)}")
        self.name = name.strip().lower()
        self.columns = columns
        self.n_rows = lengths.pop() if lengths else 0
        self._canon: dict[str, list[str]] = {}
        self._numbers: dict[str, list[float | None]] = {}
        self._keys: dict[tuple[str, ...], list[Key | None]] = {}
        self._indexes: dict[tuple[str, ...], dict[Key, list[int]]] = {}
        self._counts: dict[tuple[str, ...], Mapping[Key, int]] = {}

    @staticmethod
    def from_csv_text(name: str, text: str, delimiter: str | None = None) -> "Table":
        """A table from CSV text. The delimiter is the one of `,` `;` tab `|` that is most frequent in the header
        line, unless given. Column names become lower case and stripped (a repeated name gets `_2`, `_3`; a column
        with no name is dropped); values are stripped and interned; short rows are padded with "", blank lines
        skipped."""
        text = text.lstrip("﻿")
        reader = csv.reader(io.StringIO(text), delimiter=delimiter or _delimiter_of(text))
        header = next(reader, [])
        names: list[str | None] = []
        seen: dict[str, int] = {}
        for raw in header:
            base = raw.strip().lower()
            if not base:
                names.append(None)
                continue
            seen[base] = seen.get(base, 0) + 1
            names.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
        columns: dict[str, list[str]] = {n: [] for n in names if n}
        for record in reader:
            if not record:
                continue
            for position, column_name in enumerate(names):
                if column_name:
                    cell = record[position].strip() if position < len(record) else ""
                    columns[column_name].append(sys.intern(cell))
        return Table(name, columns)

    @staticmethod
    def from_csv_path(path: str | Path, name: str | None = None, delimiter: str | None = None,
                      reader_settings: ReaderSettings | None = None) -> "Table":
        """A table from a CSV file; the name is the file stem unless given. The encoding is found as the readers
        of the project do (byte order mark, else the configured encodings), and the bytes are decoded strictly.
        A file that cannot be read, decoded or parsed raises `DataError` with the file name."""
        file = Path(path)
        try:
            inp = Input.from_path(file)
            encoding = detect_encoding(inp, reader_settings or load_reader_settings())
            text = file.read_bytes().decode(encoding)
            return Table.from_csv_text(name or file.stem, text, delimiter)
        except (OSError, ReadError, UnicodeError, csv.Error) as error:
            raise DataError(f"{file.name}: cannot be read as a table ({error}).") from error

    def column(self, name: str) -> Sequence[str] | None:
        """The raw text of a column (case ignored), or None."""
        return column_of(self.columns, name)

    def has_columns(self, names: Sequence[str]) -> bool:
        return bool(names) and all(self.column(n) is not None for n in names)

    def canon(self, name: str) -> list[str] | None:
        """The column as canonical codes (`canonical_code` of every cell), cached; None for a missing column."""
        key = name.strip().lower()
        if key not in self._canon:
            values = self.column(key)
            if values is None:
                return None
            memo: dict[str, str] = {}  # a column holds few distinct texts: normalise each one once
            self._canon[key] = [memo[v] if v in memo else memo.setdefault(v, canonical_code(v)) for v in values]
        return self._canon[key]

    def numbers(self, name: str) -> list[float | None] | None:
        """The column as numbers, cached; None in place of a cell that is empty or not a finite number."""
        key = name.strip().lower()
        if key not in self._numbers:
            values = self.column(key)
            if values is None:
                return None
            self._numbers[key] = [_number(v) for v in values]
        return self._numbers[key]

    def keys(self, way: Sequence[str]) -> list[Key | None] | None:
        """The key of every row for a way (columns): canonical codes, None when a part is empty; cached."""
        names = tuple(n.strip().lower() for n in way)
        if names not in self._keys:
            if not self.has_columns(names):
                return None
            parts = [self.canon(n) for n in names]
            if len(parts) == 1:
                self._keys[names] = [(v,) if v else None for v in parts[0]]  # type: ignore[index]
            else:
                self._keys[names] = [k if all(k) else None for k in zip(*parts)]  # type: ignore[arg-type]
        return self._keys[names]

    def key_counts(self, way: Sequence[str]) -> Mapping[Key, int] | None:
        """Key -> how many rows have it, for a way (columns); rows with an empty part are left out; cached. Cheaper
        than `index` when only the counts matter. None for a missing column."""
        names = tuple(n.strip().lower() for n in way)
        if names not in self._counts:
            keys = self.keys(names)
            if keys is None:
                return None
            counts = Counter(keys)
            counts.pop(None, None)  # type: ignore[call-overload]
            self._counts[names] = counts  # type: ignore[assignment]
        return self._counts[names]

    def index(self, way: Sequence[str]) -> dict[Key, list[int]] | None:
        """Key -> the row indexes (ascending) that have it, for a way (columns); cached. None for a missing column."""
        names = tuple(n.strip().lower() for n in way)
        if names not in self._indexes:
            keys = self.keys(names)
            if keys is None:
                return None
            built: dict[Key, list[int]] = {}
            for row, key in enumerate(keys):
                if key is not None:
                    built.setdefault(key, []).append(row)
            self._indexes[names] = built
        return self._indexes[names]


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class TableSet:
    """The tables of one data set by lower-case name, and what the codebook says about their coded columns:
    `codes[(table, column)]` is the CodeMap and `missing[(table, column)]` the MissingCodes of that column."""
    tables: Mapping[str, Table]
    codes: Mapping[tuple[str, str], CodeMap] = field(default_factory=dict)
    missing: Mapping[tuple[str, str], MissingCodes] = field(default_factory=dict)

    def table(self, name: str) -> Table | None:
        return self.tables.get(name.strip().lower())

    def code_map(self, table: str, column: str) -> CodeMap | None:
        return self.codes.get((table.strip().lower(), column.strip().lower()))

    def missing_codes(self, table: str, column: str) -> MissingCodes:
        return self.missing.get((table.strip().lower(), column.strip().lower()), frozenset())
