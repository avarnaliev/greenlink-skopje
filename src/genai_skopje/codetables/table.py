"""The data layer of the codetables family: CSV registers read as streams, never as whole files in memory.

One pass over a file gives its encoding, its delimiter and a profile of every column (blanks, distinct values,
numbers, decimal commas, zeros, signs). Further streaming functions count key combinations, complete pairs, rows
that hold given values and the overlap of the keys of two files. The program computes every number here; no
function calls a model. The code knows no particular column: names come as parameters. An odd row never raises: a
ragged row counts with its missing fields as blank and extra fields are ignored.

Column names: `Table.header` is exactly the header of the file (BOM removed, ends stripped). A name that repeats
gets the suffix "#2" (then "#3", ...) for its later occurrences wherever a column is named (profiles, the
functions below); see `unique_names`.
"""

import codecs
import csv
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

# Bump when the profile or its JSON changes: it is part of the key of the cache on disk.
VERSION = 1

_CHUNK = 1 << 20
_SNIFF_BYTES = 1 << 16
_DELIMITERS = (",", ";", "\t", "|")
_MEMO_LIMIT = 256
_FIELD_LIMIT = 1 << 25
_T = TypeVar("_T")

csv.field_size_limit(max(csv.field_size_limit(), _FIELD_LIMIT))

_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_GROUPED = re.compile(r"^[+-]?\d{1,3}( \d{3})+([.,]\d+)?$")
_THOUSANDS = re.compile(r"^[+-]?\d{1,3}([.,]\d{3})+$")
_INTEGER = re.compile(r"^[+-]?\d+$")
_NON_ASCII_WORD_CHAR = re.compile(r"[^\x00-\x7f\W]")
_NON_WORD = re.compile(r"\W")
_NAME_CASE = re.compile(r"([a-z0-9])([A-Z])")
_NAME_SPLIT = re.compile(r"[^A-Za-z0-9]+")
_SAMPLE_WORD_MAX = 40


class TableError(Exception):
    """A file cannot be used as a table; `code` says why ("too_large", "no_header", "encoding", "unreadable",
    "no_column", "columns", "too_many_rows")."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


# ---------------------------------------------------------------------------------------------------- numbers


def _number(raw: str) -> tuple[float | None, bool]:
    """The number written in `raw` and whether its decimal mark is a comma; (None, False) when it is no number."""
    text = raw.strip().replace(" ", " ").replace(" ", " ")
    if not text:
        return None, False
    if " " in text:
        if not _GROUPED.match(text):
            return None, False
        text = text.replace(" ", "")
    comma, dot = text.rfind(","), text.rfind(".")
    decimal = ""
    if comma >= 0 and dot >= 0:
        decimal = "," if comma > dot else "."
    elif comma >= 0:
        decimal = "," if text.count(",") == 1 else ""
    elif dot >= 0:
        decimal = "." if text.count(".") == 1 else ""
    integer, _, fraction = text.rpartition(decimal) if decimal else (text, "", "")
    if any(mark in integer.lstrip("+-") for mark in ",."):
        if not _THOUSANDS.match(integer):
            return None, False
        integer = integer.replace(",", "").replace(".", "")
    text = integer + "." + fraction if decimal else integer
    if not _NUMBER.match(text):
        return None, False
    return float(text), decimal == ","


def parse_number(raw: str) -> float | None:
    """The number written in `raw`, or None for a blank or non-numeric value.

    Spaces at the ends are ignored. "11,00" is a decimal comma. With both "," and ".", the last one is the decimal
    mark ("1 234,5" and "1,234.5" are the same number); a mark repeated alone ("1,234,567") is a thousands mark."""
    return _number(raw)[0]


def decimal_comma(raw: str) -> bool:
    """Whether `raw` is a number written with a comma as its decimal mark ("11,00", "1.234,5")."""
    return _number(raw)[1]


# -------------------------------------------------------------------------------------------------- encodings


@dataclass(frozen=True)
class Encoding:
    """How a file is decoded. `utf8_ok` says strict UTF-8 read the whole file; if not, `first_bad_offset` is the
    byte offset of its first invalid byte and `name` is the fallback that decoded the file. `sample_word` is the
    first word with a non-ASCII letter, decoded with `name` (empty when there is none)."""

    name: str
    utf8_ok: bool
    first_bad_offset: int | None
    sample_word: str = ""


class _WordFinder:
    """Finds the first word with a non-ASCII letter in decoded text that arrives in pieces, in linear time and
    bounded memory (at most _SAMPLE_WORD_MAX characters buffered across chunks)."""

    def __init__(self) -> None:
        self.word = ""
        self._pending = ""
        self._tail_prefix = ""

    def feed(self, text: str, final: bool = False) -> None:
        if self.word:
            return
        if self._pending:
            need = _SAMPLE_WORD_MAX - len(self._pending)
            head = text[:need + 1]
            stop = _NON_WORD.search(head)
            if stop is not None:
                self.word = (self._pending + head[:stop.start()])[:_SAMPLE_WORD_MAX]
                self._pending = ""
            elif len(self._pending) + len(head) >= _SAMPLE_WORD_MAX or final:
                self.word = (self._pending + head)[:_SAMPLE_WORD_MAX]
                self._pending = ""
            else:
                self._pending += head
            return
        found = _NON_ASCII_WORD_CHAR.search(text)
        if found is None:
            if final:
                self._tail_prefix = ""
                return
            if not text:
                return
            if _NON_WORD.match(text[-1]):
                self._tail_prefix = ""
                return
            last_sep = _NON_WORD.search(text[::-1])
            if last_sep is None:
                if len(self._tail_prefix) < _SAMPLE_WORD_MAX:
                    self._tail_prefix = (self._tail_prefix + text)[:_SAMPLE_WORD_MAX]
            else:
                start = len(text) - last_sep.start()
                self._tail_prefix = text[start:start + _SAMPLE_WORD_MAX]
            return
        pos = found.start()
        left_sep = _NON_WORD.search(text[:pos][::-1])
        if left_sep is None:
            prefix = (self._tail_prefix + text[:pos])[:_SAMPLE_WORD_MAX]
        else:
            prefix = text[pos - left_sep.start():pos][:_SAMPLE_WORD_MAX]
        self._tail_prefix = ""
        if len(prefix) >= _SAMPLE_WORD_MAX:
            self.word = prefix[:_SAMPLE_WORD_MAX]
            return
        need = _SAMPLE_WORD_MAX - len(prefix)
        tail = text[pos:pos + need + 1]
        right_sep = _NON_WORD.search(tail)
        if right_sep is not None:
            self.word = (prefix + tail[:right_sep.start()])[:_SAMPLE_WORD_MAX]
        elif len(prefix) + len(tail) >= _SAMPLE_WORD_MAX or final:
            self.word = (prefix + tail)[:_SAMPLE_WORD_MAX]
        else:
            self._pending = prefix + tail


def _decode_whole(path: Path, codec: str, skip: int, finder: _WordFinder) -> int | None:
    """Decode the whole file strictly; the offset of the first invalid byte, or None when all of it decodes."""
    decoder = codecs.getincrementaldecoder(codec)("strict")
    position = skip
    with path.open("rb") as handle:
        handle.seek(skip)
        while chunk := handle.read(_CHUNK):
            buffered = len(decoder.getstate()[0])
            try:
                finder.feed(decoder.decode(chunk, final=False))
            except UnicodeDecodeError as error:
                return position - buffered + error.start
            position += len(chunk)
        buffered = len(decoder.getstate()[0])
        try:
            finder.feed(decoder.decode(b"", final=True), final=True)
        except UnicodeDecodeError as error:
            return position - buffered + error.start
    return None


def detect_encoding(path: Path, fallback_encodings: Sequence[str] = ("cp1252",)) -> Encoding:
    """UTF-8 (strictly, over the whole file, "utf-8-sig" after a BOM), else the first fallback that decodes it all."""
    try:
        with path.open("rb") as handle:
            bom = handle.read(3) == codecs.BOM_UTF8
        name = "utf-8-sig" if bom else "utf-8"
        skip = 3 if bom else 0
        finder = _WordFinder()
        bad = _decode_whole(path, "utf-8", skip, finder)
        if bad is None:
            return Encoding(name, True, None, finder.word)
        for fallback in fallback_encodings:
            finder = _WordFinder()
            try:
                if _decode_whole(path, fallback, 0, finder) is None:
                    return Encoding(fallback, False, bad, finder.word)
            except LookupError:
                continue
    except OSError as error:
        raise TableError("unreadable") from error
    raise TableError("encoding")


def sniff_delimiter(header_line: str) -> str:
    """The delimiter among "," ";" tab "|" that occurs most in the header line outside quotes ("," when none)."""
    counts = dict.fromkeys(_DELIMITERS, 0)
    quoted = False
    for char in header_line:
        if char == '"':
            quoted = not quoted
        elif not quoted and char in counts:
            counts[char] += 1
        elif not quoted and char in "\r\n":
            break
    best = max(_DELIMITERS, key=lambda d: counts[d])
    return best if counts[best] else ","


# --------------------------------------------------------------------------------------------------- profiles


@dataclass(frozen=True)
class ColumnProfile:
    """What one column holds. `distinct` counts non-blank stripped values (None above the cap); `values` lists all
    of them with their counts, most common first, ties in order of first appearance (empty above the cap)."""

    name: str
    blank: int
    distinct: int | None
    values: tuple[tuple[str, int], ...]
    numeric: int
    non_numeric: int
    decimal_comma: int
    zero: int
    negative: int
    positive: int
    first_value: str | None
    min: float | None
    max: float | None


@dataclass(frozen=True)
class Table:
    """A CSV file with its profile. `rows` counts data records (a quoted field with newlines is one record)."""

    source_id: str
    file: str
    path: Path
    header: tuple[str, ...]
    rows: int
    encoding: Encoding
    delimiter: str
    profiles: Mapping[str, ColumnProfile]


def unique_names(header: Sequence[str]) -> tuple[str, ...]:
    """The header with each repeated name suffixed "#2", "#3", ... from its second occurrence."""
    seen: Counter[str] = Counter()
    names = []
    for name in header:
        seen[name] += 1
        names.append(name if seen[name] == 1 else f"{name}#{seen[name]}")
    return tuple(names)


class _Column:
    """Running statistics of one column."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.blank = 0
        self.counts: dict[str, int] | None = {}
        self.first: str | None = None
        self.numeric = self.non_numeric = self.comma = self.zero = self.negative = self.positive = 0
        self.low: float | None = None
        self.high: float | None = None

    def add(self, value: str) -> None:
        if not value:
            self.blank += 1
            return
        if self.first is None:
            self.first = value
        if self.counts is None:
            self._number(value, 1)
            return
        self.counts[value] = self.counts.get(value, 0) + 1
        if len(self.counts) > self.cap:
            for seen, count in self.counts.items():
                self._number(seen, count)
            self.counts = None

    def _number(self, value: str, count: int) -> None:
        number, comma = _number(value)
        if number is None:
            self.non_numeric += count
            return
        self.numeric += count
        self.comma += count if comma else 0
        if number == 0:
            self.zero += count
        elif number < 0:
            self.negative += count
        else:
            self.positive += count
        self.low = number if self.low is None else min(self.low, number)
        self.high = number if self.high is None else max(self.high, number)

    def profile(self, name: str) -> ColumnProfile:
        values: tuple[tuple[str, int], ...] = ()
        distinct = None
        if self.counts is not None:
            for seen, count in self.counts.items():
                self._number(seen, count)
            values = tuple(sorted(self.counts.items(), key=lambda item: -item[1]))
            distinct = len(values)
        return ColumnProfile(name, self.blank, distinct, values, self.numeric, self.non_numeric, self.comma,
                             self.zero, self.negative, self.positive, self.first, self.low, self.high)


def _records(path: Path, encoding: str, delimiter: str) -> Iterator[list[str]]:
    """The records of the file, empty lines skipped; the header is the first one."""
    try:
        with path.open("r", encoding=encoding, newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            while True:
                try:
                    record = next(reader)
                except (StopIteration, csv.Error, UnicodeError):
                    return
                if record:
                    yield record
    except (OSError, UnicodeError) as error:
        raise TableError("unreadable") from error


def _padded(record: list[str], width: int) -> list[str]:
    """The record cut or filled with blanks to `width` fields, each stripped."""
    fields = [field.strip() for field in record[:width]]
    return fields + [""] * (width - len(fields))


def _scan(path: Path, fallback_encodings: Sequence[str], distinct_cap: int) -> dict[str, Any]:
    """The one streaming pass: encoding, delimiter, header, row count and the profiles, as plain data."""
    encoding = detect_encoding(path, fallback_encodings)
    with path.open("r", encoding=encoding.name, errors="replace", newline="") as handle:
        delimiter = sniff_delimiter(handle.read(_SNIFF_BYTES))
    records = _records(path, encoding.name, delimiter)
    first = next(records, None)
    if first is None or not any(field.strip() for field in first):
        raise TableError("no_header")
    header = tuple(field.strip().lstrip("﻿").strip() for field in first)
    columns = [_Column(distinct_cap) for _ in header]
    rows = 0
    for record in records:
        rows += 1
        for column, value in zip(columns, _padded(record, len(header)), strict=True):
            column.add(value)
    names = unique_names(header)
    return {"header": list(header), "rows": rows, "encoding": _encoding_json(encoding), "delimiter": delimiter,
            "profiles": [_profile_json(column.profile(name)) for column, name in zip(columns, names, strict=True)]}


def _encoding_json(encoding: Encoding) -> dict[str, Any]:
    return {"name": encoding.name, "utf8_ok": encoding.utf8_ok, "first_bad_offset": encoding.first_bad_offset,
            "sample_word": encoding.sample_word}


def _profile_json(profile: ColumnProfile) -> dict[str, Any]:
    return {"name": profile.name, "blank": profile.blank, "distinct": profile.distinct,
            "values": [list(item) for item in profile.values], "numeric": profile.numeric,
            "non_numeric": profile.non_numeric, "decimal_comma": profile.decimal_comma, "zero": profile.zero,
            "negative": profile.negative, "positive": profile.positive, "first_value": profile.first_value,
            "min": profile.min, "max": profile.max}


def _profile_from_json(data: Mapping[str, Any]) -> ColumnProfile:
    values = tuple((str(value), int(count)) for value, count in data["values"])
    return ColumnProfile(data["name"], data["blank"], data["distinct"], values, data["numeric"], data["non_numeric"],
                         data["decimal_comma"], data["zero"], data["negative"], data["positive"],
                         data["first_value"], data["min"], data["max"])


def _table_from_json(data: Mapping[str, Any], path: Path, source_id: str, file: str) -> Table:
    profiles = [_profile_from_json(item) for item in data["profiles"]]
    return Table(source_id, file, path, tuple(data["header"]), data["rows"], Encoding(**data["encoding"]),
                 data["delimiter"], {profile.name: profile for profile in profiles})


_PROFILES: dict[str, dict[str, Any]] = {}
_MEMO: dict[Hashable, Any] = {}


def clear_memory() -> None:
    """Forget everything kept in this process (profiles and memoised counts); the cache on disk stays."""
    _PROFILES.clear()
    _MEMO.clear()


def _stat(path: Path) -> os.stat_result:
    try:
        return path.stat()
    except OSError as error:
        raise TableError("unreadable") from error


def open_table(path: Path, source_id: str, file: str, *, fallback_encodings: Sequence[str] = ("cp1252",),
               distinct_cap: int = 5000, max_bytes: int, cache_dir: Path | None = None) -> Table:
    """Read `path` in one streaming pass and return its Table.

    Raises TableError("too_large") over `max_bytes`, TableError("no_header") without a header line and
    TableError("encoding") when neither UTF-8 nor a fallback decodes the file. The profile is cached in this
    process and, with `cache_dir`, as JSON there; the key holds the resolved path, size, mtime, the parameters
    and VERSION, so a changed file is read again."""
    info = _stat(path)
    if info.st_size > max_bytes:
        raise TableError("too_large")
    key = hashlib.sha256(json.dumps([str(path.resolve()), info.st_size, info.st_mtime_ns, list(fallback_encodings),
                                     distinct_cap, VERSION]).encode()).hexdigest()
    data = _PROFILES.get(key)
    cache_file = cache_dir / f"table-{key}.json" if cache_dir is not None else None
    if data is None and cache_file is not None and cache_file.is_file():
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            _table_from_json(data, path, source_id, file)
        except (OSError, ValueError, KeyError, TypeError):
            data = None
    if data is None:
        data = _scan(path, fallback_encodings, distinct_cap)
        if cache_file is not None:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(data), encoding="utf-8")
            except OSError:
                pass
    _PROFILES[key] = data
    return _table_from_json(data, path, source_id, file)


# ---------------------------------------------------------------------------------------- streaming functions


def _signature(table: Table) -> tuple[str, int, int, str, str]:
    info = _stat(table.path)
    return str(table.path), info.st_size, info.st_mtime_ns, table.delimiter, table.encoding.name


def _memo(kind: str, tables: Sequence[Table], args: Hashable, compute: Callable[[], _T]) -> _T:
    key = (kind, tuple(_signature(table) for table in tables), args)
    if key in _MEMO:
        return _MEMO[key]
    value = compute()
    if len(_MEMO) >= _MEMO_LIMIT:
        _MEMO.pop(next(iter(_MEMO)))
    _MEMO[key] = value
    return value


def _indexes(table: Table, columns: Sequence[str]) -> list[int]:
    names = unique_names(table.header)
    try:
        return [names.index(column) for column in columns]
    except ValueError as error:
        raise TableError("no_column") from error


def _stripped_rows(table: Table, limit: int | None = None) -> Iterator[list[str]]:
    """The data records of `table` as lists of stripped fields, as many as the header has."""
    records = _records(table.path, table.encoding.name, table.delimiter)
    next(records, None)
    for number, record in enumerate(records):
        if limit is not None and number >= limit:
            return
        yield _padded(record, len(table.header))


@dataclass(frozen=True)
class KeyCount:
    """Distinct combinations of some columns. Blank values count as the empty string, so a row with blanks
    still has a combination; `rows_with_blank` says how many rows have a blank in the columns."""

    rows: int
    distinct: int
    repeated_keys: int
    extra_rows: int
    rows_with_blank: int


def key_count(table: Table, columns: Sequence[str]) -> KeyCount:
    """Count the distinct combinations of `columns` (stripped, kept as text: "007" is not "7")."""
    wanted = tuple(columns)

    def compute() -> KeyCount:
        picks = _indexes(table, wanted)
        seen: set[tuple[str, ...]] = set()
        repeated: set[tuple[str, ...]] = set()
        rows = blank = 0
        for row in _stripped_rows(table):
            key = tuple(row[i] for i in picks)
            rows += 1
            blank += "" in key
            if key in seen:
                repeated.add(key)
            else:
                seen.add(key)
        return KeyCount(rows, len(seen), len(repeated), rows - len(seen), blank)

    return _memo("key_count", [table], wanted, compute)


@dataclass(frozen=True)
class PairCount:
    """Rows by which of two columns are filled."""

    both: int
    only_a: int
    only_b: int
    neither: int


def pair_count(table: Table, a: str, b: str) -> PairCount:
    """Count the rows with both columns non-blank, only `a`, only `b`, neither."""

    def compute() -> PairCount:
        first, second = _indexes(table, [a, b])
        both = only_a = only_b = neither = 0
        for row in _stripped_rows(table):
            if row[first] and row[second]:
                both += 1
            elif row[first]:
                only_a += 1
            elif row[second]:
                only_b += 1
            else:
                neither += 1
        return PairCount(both, only_a, only_b, neither)

    return _memo("pair_count", [table], (a, b), compute)


def rows_where(table: Table, column: str, wanted: Sequence[str],
               fold: Callable[[str], str] | None = None) -> dict[str, int]:
    """Rows whose value in `column` equals each wanted value, after strip and after `fold` on both sides when given.

    Every wanted value is a key of the result, 0 when absent. The memo is keyed by the `fold` object itself."""
    values = tuple(wanted)

    def compute() -> dict[str, int]:
        (index,) = _indexes(table, [column])
        apply = fold or (lambda text: text)
        counts = Counter(apply(row[index]) for row in _stripped_rows(table))
        return {value: counts.get(apply(value.strip()), 0) for value in values}

    return dict(_memo("rows_where", [table], (column, values, fold), compute))


@dataclass(frozen=True)
class Overlap:
    """Distinct keys of two tables and how they meet. The row counts are of rows with a complete key."""

    left_rows: int
    left_distinct: int
    right_rows: int
    right_distinct: int
    both: int
    only_left: int
    only_right: int


def _normal_id(value: str) -> str:
    return str(int(value)) if _INTEGER.match(value) else value


def _keys(table: Table, columns: Sequence[str], numeric_ids: bool) -> tuple[int, set[tuple[str, ...]]]:
    picks = _indexes(table, columns)
    rows = 0
    keys: set[tuple[str, ...]] = set()
    for row in _stripped_rows(table):
        key = tuple(row[i] for i in picks)
        if "" in key:
            continue
        rows += 1
        keys.add(tuple(_normal_id(part) for part in key) if numeric_ids else key)
    return rows, keys


def key_overlap(left: Table, left_cols: Sequence[str], right: Table, right_cols: Sequence[str], *,
                numeric_ids: bool = False) -> Overlap:
    """How the distinct stripped key combinations of two tables meet; combinations with a blank are left out.

    By default identifiers stay strings, so "007" and "7" differ. With `numeric_ids` the parts that are whole
    numbers compare as integers, so "007" equals "7"."""
    lcols, rcols = tuple(left_cols), tuple(right_cols)
    if len(lcols) != len(rcols):
        raise TableError("columns")

    def compute() -> Overlap:
        left_rows, left_keys = _keys(left, lcols, numeric_ids)
        right_rows, right_keys = _keys(right, rcols, numeric_ids)
        both = len(left_keys & right_keys)
        return Overlap(left_rows, len(left_keys), right_rows, len(right_keys), both,
                       len(left_keys) - both, len(right_keys) - both)

    return _memo("key_overlap", [left, right], (lcols, rcols, numeric_ids), compute)


def name_words(name: str) -> frozenset[str]:
    """The lower-case words of a column name, split on "_", spaces, other signs and case changes."""
    return frozenset(word.lower() for word in _NAME_SPLIT.split(_NAME_CASE.sub(r"\1 \2", name)) if word)


def read_rows(table: Table, limit: int) -> list[dict[str, str]]:
    """All rows of a small table as dicts keyed by column name, plus "_row", the 1-based record number as text.

    Raises TableError("too_many_rows") when the table has more than `limit` rows."""
    if table.rows > limit:
        raise TableError("too_many_rows")

    def compute() -> tuple[tuple[tuple[str, str], ...], ...]:
        names = unique_names(table.header)
        return tuple(tuple(zip(names, row, strict=True)) + (("_row", str(number)),)
                     for number, row in enumerate(_stripped_rows(table), start=1))

    return [dict(row) for row in _memo("read_rows", [table], limit, compute)]


_COMMA_ONE_OR_TWO = re.compile(r"^[+-]?\d[\d.]*,\d{1,2}$")
_COMMA_THREE = re.compile(r"^[+-]?\d[\d.,]*,\d{3}$")


def comma_digit_counts(table: Table, column: str) -> tuple[int, int, str | None]:
    """(values that are a number with a comma followed by one or two digits, values with a comma followed by three
    digits, the first value of the first kind in file order or None) for a column."""

    def compute() -> tuple[int, int, str | None]:
        (index,) = _indexes(table, [column])
        short = long = 0
        first: str | None = None
        for row in _stripped_rows(table):
            value = row[index]
            if _COMMA_ONE_OR_TWO.match(value):
                short += 1
                first = first or value
            elif _COMMA_THREE.match(value):
                long += 1
        return short, long, first

    return _memo("comma_digit_counts", [table], column, compute)


def value_pairs(table: Table, a: str, b: str) -> dict[tuple[str, str], int]:
    """The distinct (value of `a`, value of `b`) pairs of the rows, both non-blank and stripped, with their counts."""

    def compute() -> dict[tuple[str, str], int]:
        first, second = _indexes(table, [a, b])
        counts: Counter[tuple[str, str]] = Counter()
        for row in _stripped_rows(table):
            if row[first] and row[second]:
                counts[(row[first], row[second])] += 1
        return dict(counts)

    return dict(_memo("value_pairs", [table], (a, b), compute))
