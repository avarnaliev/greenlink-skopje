"""Tables in text: CSV, and GTFS or other delimited .txt files (package B1a, 15.11.2026)."""

import csv
import io
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from genai_skopje.config import ReaderSettings, load_reader_settings
from genai_skopje.dataset import DataError
from genai_skopje.locators import Column, Header, Key, Locator, Row
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.encoding import detect_encoding, head_text, raw_lines
from genai_skopje.readers.jsondoc import geojson_features


def sniff_table(text: str, settings: ReaderSettings, *, complete: bool = True,
                strict_header: bool = False) -> str | None:
    """The delimiter that makes `text` a table, or None. A table has a header of at least csv_min_columns fields
    and at least one record; at least csv_consistent_share of its records have the header's number of fields.
    When several delimiters fit, the one with more columns wins. `complete` is False when `text` is only the
    start of the file, so its last record may be cut; `strict_header` asks for distinct, non-blank names, as a
    .txt file must have to count as a table."""
    best: tuple[int, str] | None = None
    for delimiter in settings.csv_delimiters:
        try:
            records = [record for record in csv.reader(io.StringIO(text), delimiter=delimiter) if record]
        except csv.Error:
            # A field over the csv module's limit: not a table with this delimiter.
            continue
        if not complete:
            records = records[:-1]
        if len(records) < 2 or len(records[0]) < settings.csv_min_columns:
            continue
        width = len(records[0])
        if sum(len(record) == width for record in records[1:]) < settings.csv_consistent_share * (len(records) - 1):
            continue
        names = [name.strip() for name in records[0]]
        if strict_header and (not all(names) or len(set(names)) < width):
            continue
        if best is None or width > best[0]:
            best = (width, delimiter)
    return best[1] if best else None


def _delimiter(inp: Input, settings: ReaderSettings) -> str:
    # A .csv file is a table even when the window does not show it; then the first configured delimiter.
    text, whole = head_text(inp, settings)
    return sniff_table(text, settings, complete=whole) or settings.csv_delimiters[0]


def _names(header: list[str]) -> list[str]:
    # An empty name is called by its column; a repeated one gets its count, "name (2)" (15.11.2026).
    names: list[str] = []
    seen: Counter = Counter()
    for number, name in enumerate(header, start=1):
        name = name if name.strip() else f"column {number}"
        seen[name] += 1
        names.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return names


def _records(inp: Input, settings: ReaderSettings) -> Iterator[tuple[int, list[str]]]:
    """(row number, fields) of each record that holds a value, the header as row 0. A blank line or a record of
    empty fields (",,") is not a row and gets no number (review, 15.11.2026). Read as a stream: the file is never
    held whole (package B1a plan, 15.11.2026)."""
    delimiter = _delimiter(inp, settings)
    # The csv field limit is global; it is set for this read and always put back.
    previous = csv.field_size_limit(settings.max_csv_field_chars)
    try:
        number = -1
        for record in csv.reader(raw_lines(inp, settings), delimiter=delimiter):
            if not any(field.strip() for field in record):
                continue
            number += 1
            if any("\x00" in field for field in record):
                raise ReadError("damaged", f"{inp.name} has a NUL character in row {number}.")
            yield number, record
    except csv.Error as error:
        raise ReadError("damaged", f"{inp.name} cannot be read as a table: {error}.") from error
    finally:
        csv.field_size_limit(previous)


def _rows(inp: Input, settings: ReaderSettings) -> Iterator[tuple[int, list[str], list[tuple[str, str]]]]:
    """(row number, header names, fields by name); extra fields are named "column N" by their position."""
    names: list[str] = []
    for number, record in _records(inp, settings):
        if number == 0:
            names = _names(record)
            yield 0, names, []
            continue
        yield number, names, [(names[i] if i < len(names) else f"column {i + 1}", value)
                              for i, value in enumerate(record)]


def _header_text(names: list[str]) -> str:
    return "; ".join(names)


def _row_text(fields: list[tuple[str, str]]) -> str:
    return "\n".join(f"{name}: {value}" for name, value in fields if value.strip())


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    limit = settings.max_chunk_chars
    for number, names, fields in _rows(inp, settings):
        locator, text = (Header(), _header_text(names)) if number == 0 else (Row(number), _row_text(fields))
        # A long row is cut into pieces of the same row; its fields go with the first (15.11.2026).
        for start in range(0, max(len(text), 1), limit):
            yield Piece(locator, text[start:start + limit], tuple(fields) if start == 0 else (), start > 0)


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    for number, names, fields in _rows(inp, settings):
        match locator:
            case Header():
                return _header_text(names)[:settings.max_chunk_chars]
            case Column(name):
                return name if name in names else None
            case Row(row) if number == row:
                return _row_text(fields)[:settings.max_chunk_chars]
            case Key(field, value) if (field, value) in fields:
                return _row_text(fields)[:settings.max_chunk_chars]
            case Row() | Key():
                continue
        return None
    return None


TABLE = ReaderSpec("table", 1, _read, _resolve, detect_encoding)


def records(path: Path, file: str, settings: ReaderSettings | None = None) -> tuple[str, list[dict]]:
    """(field prefix, records) of a CSV (its rows) or a GeoJSON file (its features' properties), for the dev set.
    Moved from dev/tools/recipes.py; the delimiter of a CSV is now sniffed, so a ";" file reads too (package B1a,
    15.11.2026). UTF-8 only, as before."""
    if path.suffix.lower() == ".geojson":
        return "properties.", [f["properties"] for f in geojson_features(path, file)]
    settings = settings or load_reader_settings()
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            text = handle.read()
    except UnicodeDecodeError as error:
        raise DataError(f"{file} is not UTF-8 text ({error.reason}).") from error
    window = text[:settings.sniff_bytes]
    delimiter = sniff_table(window, settings, complete=window == text) or settings.csv_delimiters[0]
    return "", list(csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter))
