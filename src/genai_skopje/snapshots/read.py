"""The readers of the snapshots family (1.12.2026, experiment): CSV tables and GeoJSON collections that are snapshots of
one year, a wide table with a column per year, and the text documents of the question (their conventions). Everything
is detected from the data; no file name, column name or value of a particular data set is written here. Cells stay as
the file has them (text); a blank cell is "" and is never read as zero."""

import csv
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.snapshots.words import NUMBER_WORDS, UNIT_TOKENS, fold
from genai_skopje.sources import source_path, verify_sha256

MAX_FILE_BYTES = 12_000_000
MAX_ROWS = 200_000
MAX_NUM_DIGITS = 28
HASH_BLOCK = 1 << 20
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_YEAR_HEADER = re.compile(r"(?:19|20)\d{2}")
_NUMBER = re.compile(r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_DECIMALS = re.compile(r"\b(\d+|one|two|three|four|five|six)\s+decimals?\b", re.IGNORECASE)
_EPOCH_WORDS = re.compile(r"\bplus\b.*\bdays?\b|\bdays?\s+(?:after|since|from)\b|\bday\s+(?:zero|0)\b"
                          r"|\b(?:counting\s+from|starting\s+at)\b", re.IGNORECASE | re.DOTALL)
_WORD = re.compile(r"[^\W\d_]+")
_ID_HEADER = re.compile(r"(?:.*\b)?(?:id|identifier)(?:\b.*)?", re.IGNORECASE)
AREA_UNITS = ("m²", "m2", "km²", "km2", "ha", "sqm")
DEFAULT_DECIMALS = 2
MIN_WIDE_YEARS = 2
MIN_NAME_CHARS = 3


def parse_num(text: str) -> Decimal | None:
    """The number a cell holds (spaces and non-breaking spaces stripped), None for a blank, a non-number, or a number
    exceeding safe Decimal digit precision."""
    cleaned = "".join(text.split()).replace("\xa0", "")
    if not cleaned or _NUMBER.fullmatch(cleaned) is None:
        return None
    plain = cleaned.replace(",", "")
    if sum(char.isdigit() for char in plain) > MAX_NUM_DIGITS:
        return None
    try:
        return Decimal(plain)
    except InvalidOperation:
        return None


def clean(cell: object) -> str:
    return "" if cell is None else str(cell).replace("\xa0", " ").strip()


@dataclass(frozen=True)
class Table:
    """One snapshot: the cells of every row in the order of `header`; row i is the data record (feature) i + 1."""
    source_id: str
    year: int | None
    fmt: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def column(self, name: str) -> list[str]:
        place = self.header.index(name)
        return [row[place] for row in self.rows]

    def cell(self, index: int, name: str) -> str:
        return self.rows[index][self.header.index(name)]


@dataclass(frozen=True)
class GeoInfo:
    source_id: str
    year: int | None
    features: int
    geometries: int
    has_crs: bool


@dataclass(frozen=True)
class Wide:
    """A table with a label in its first column and a column per year; `year_cols` maps a year to its column."""
    source_id: str
    header: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    year_cols: Mapping[int, int]
    totals_row: int | None

    @property
    def years(self) -> list[int]:
        return sorted(self.year_cols)

    def label(self, index: int) -> str:
        return self.rows[index][0]


@dataclass(frozen=True)
class Doc:
    source_id: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class Conventions:
    """What the text documents of the question say: the epoch of serial dates (and where), the decimals to report."""
    epoch: date | None = None
    epoch_ref: tuple[str, int] | None = None
    decimals: int = DEFAULT_DECIMALS
    decimals_ref: tuple[str, int] | None = None


@dataclass
class Loaded:
    tables: list[Table] = field(default_factory=list)
    wides: list[Wide] = field(default_factory=list)
    geos: list[GeoInfo] = field(default_factory=list)
    docs: list[Doc] = field(default_factory=list)
    truncated: bool = False
    unreadable: list[str] = field(default_factory=list)


def year_of(name: str) -> int | None:
    found = _YEAR.findall(name)
    return int(found[0]) if found else None


def _read_csv(text: str, max_rows: int = MAX_ROWS) -> tuple[tuple[str, ...], list[tuple[str, ...]], bool]:
    """The header, the data records (each padded or cut to the header, empty lines skipped), and whether the table
    exceeded `max_rows` (in which case no partial table is returned). Malformed CSV returns empty without raising."""
    reader = csv.reader(io.StringIO(text.lstrip("﻿")), strict=True)
    header: tuple[str, ...] | None = None
    rows: list[tuple[str, ...]] = []
    try:
        for record in reader:
            if not any(cell.strip() for cell in record):
                continue
            cells = [clean(cell) for cell in record]
            if header is None:
                header = tuple(cells)
                continue
            if len(rows) >= max_rows:
                return (), [], True
            cells = (cells + [""] * len(header))[:len(header)]
            rows.append(tuple(cells))
    except csv.Error:
        return (), [], False
    return header or (), rows, False


def read_csv_text(text: str, max_rows: int | None = None) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
    """The header and the data records of a CSV text, each padded or cut to the header; empty lines are skipped.
    Returns empty when the CSV is malformed or exceeds the row limit."""
    header, rows, _ = _read_csv(text, MAX_ROWS if max_rows is None else max_rows)
    return header, rows


def as_wide(source_id: str, header: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> Wide | None:
    """The table as a wide table: a first header cell that is no year, at least two year headers, two rows with a label
    that is no number, and year columns that hold numbers or blanks only."""
    if len(header) < 3 or len(rows) < 2 or _YEAR_HEADER.fullmatch(header[0]):
        return None
    year_cols = {int(cell): place for place, cell in enumerate(header) if place and _YEAR_HEADER.fullmatch(cell)}
    if len(year_cols) < MIN_WIDE_YEARS:
        return None
    labels = [row[0] for row in rows]
    if any(not label or parse_num(label) is not None for label in labels):
        return None
    for place in year_cols.values():
        if any(row[place] and parse_num(row[place]) is None for row in rows):
            return None
    totals = [index for index, label in enumerate(labels) if label.casefold().startswith("total")]
    return Wide(source_id, header, tuple(rows), year_cols, totals[0] if totals else None)


def _geo_table(source: Source, document: dict) -> tuple[GeoInfo, Table | None]:
    features = [item for item in document.get("features", []) if isinstance(item, dict)]
    year = year_of(source.original_file)
    info = GeoInfo(source.source_id, year, len(features), sum(1 for item in features if item.get("geometry")),
                   "crs" in document)
    properties = [item.get("properties") if isinstance(item.get("properties"), dict) else {} for item in features]
    header: list[str] = []
    for item in properties:
        header.extend(key for key in item if key not in header)
    if year is None or not header:
        return info, None
    rows = tuple(tuple("" if isinstance(item.get(key), (dict, list)) else clean(item.get(key)) for key in header)
                 for item in properties)
    return info, Table(source.source_id, year, "geojson", tuple(header), rows)


def _read_text(path: Path, source: Source, cache_dir: Path | None) -> str | None:
    if path.stat().st_size > MAX_FILE_BYTES:
        return None
    verify_sha256(path, source, HASH_BLOCK, cache_dir)
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None


def load_sources(question: Question, sources: Mapping[str, Source], data_dir: Path,
                 cache_dir: Path | None = None) -> Loaded:
    """Read the files of the question that are tables, GeoJSON collections or text documents; any other file is left
    out. Any CSV or GeoJSON source that cannot be read or holds no data rows/features is recorded in `unreadable`."""
    loaded = Loaded()
    for source_id in question.source_ids:
        source = sources.get(source_id)
        if source is None:
            continue
        suffix = Path(source.original_file.casefold()).suffix
        if suffix not in (".csv", ".geojson", ".md", ".txt"):
            continue
        tabular = suffix in (".csv", ".geojson")
        try:
            text = _read_text(source_path(data_dir, source), source, cache_dir)
        except (DataError, OSError):
            if tabular:
                loaded.unreadable.append(source_id)
            continue
        if text is None:
            if tabular:
                loaded.unreadable.append(source_id)
            continue
        if suffix in (".md", ".txt"):
            loaded.docs.append(Doc(source_id, tuple(text.splitlines())))
        elif suffix == ".csv":
            header, rows, truncated = _read_csv(text, MAX_ROWS)
            if truncated:
                loaded.truncated = True
                continue
            wide = as_wide(source_id, header, rows)
            if wide is not None:
                loaded.wides.append(wide)
            elif header and rows:
                loaded.tables.append(Table(source_id, year_of(source.original_file), "csv", header, tuple(rows)))
            else:
                loaded.unreadable.append(source_id)
        else:
            try:
                document = json.loads(text)
            except (ValueError, RecursionError):
                loaded.unreadable.append(source_id)
                continue
            if not (isinstance(document, dict) and document.get("type") == "FeatureCollection"
                    and isinstance(document.get("features"), list)):
                loaded.unreadable.append(source_id)
                continue
            if len(document["features"]) > MAX_ROWS:
                loaded.truncated = True
                continue
            info, table = _geo_table(source, document)
            if not info.features:
                loaded.unreadable.append(source_id)
                continue
            loaded.geos.append(info)
            if table is not None:
                loaded.tables.append(table)
    return loaded


def conventions(docs: Sequence[Doc]) -> Conventions:
    """The conventions of the documents: a sentence with an ISO date and "plus ... days" gives the epoch; "two
    decimals" or "2 decimals" gives the decimals; the first one found counts."""
    epoch = epoch_ref = decimals_ref = None
    decimals = DEFAULT_DECIMALS
    for doc in docs:
        for number, line in enumerate(doc.lines, start=1):
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                found = _ISO_DATE.search(sentence)
                if epoch is None and found and _EPOCH_WORDS.search(sentence):
                    try:
                        epoch, epoch_ref = date(int(found[1]), int(found[2]), int(found[3])), (doc.source_id, number)
                    except ValueError:
                        pass
                match = _DECIMALS.search(sentence)
                if decimals_ref is None and match:
                    word = match[1].lower()
                    decimals = int(word) if word.isdigit() else NUMBER_WORDS[word]
                    decimals_ref = (doc.source_id, number)
    return Conventions(epoch, epoch_ref, decimals, decimals_ref)


# The layout of a group of snapshots: the roles of the columns, read from the data and the headers.

def header_unit(header: str) -> str:
    """The unit written in a header: the token with a "/" (a rate), else a token that is an area or an energy unit,
    else ""."""
    parts = header.split()[1:]
    rates = [part for part in parts if "/" in part]
    if rates:
        return rates[0]
    return next((part for part in parts if part.casefold() in (*AREA_UNITS, "kwh", "mwh", "gwh", "%")), "")


KNOWN_UNITS = frozenset(("kwh", "mwh", "gwh", "twh", "kg", "g", "t", "j", "kj", "mj", "gj", "w", "kw", "mw", "m", "km",
                         "m²", "m2", "km²", "km2", "ha", "l", "%", "tonne", "tonnes"))


def unit_tokens(header: str) -> list[str]:
    """The tokens of a header that look like a unit: a known measurement unit, a token of letters and digits (such as a
    chemical formula or "m2"), or a token with a "/" (a rate). A bare number is not one."""
    found = []
    for token in header.split():
        letters = any(char.isalpha() for char in token)
        digits = any(char.isdigit() for char in token)
        if token.casefold() in KNOWN_UNITS or "/" in token or "²" in token or (letters and digits):
            found.append(token)
    return found


def denominators(header: str) -> list[str]:
    """The rate denominators written in a header: for "kWh/m²/yr" it is "/m²/yr"."""
    return [token[token.index("/"):] for token in header.split() if "/" in token]


def significant_words(header: str) -> frozenset[str]:
    """The words of a header that name the quantity: letters only, at least four, the unit tokens left out."""
    found = set()
    for part in header.split():
        if any(mark in part for mark in "/²³%") or any(char.isdigit() for char in part) \
                or part.casefold() in UNIT_TOKENS:
            continue
        found.update(fold(word) for word in _WORD.findall(part) if len(word) >= 4)
    return frozenset(found)


@dataclass(frozen=True)
class Layout:
    header: tuple[str, ...]
    name: str
    id_col: str | None
    numeric: frozenset[str]
    area: str | None
    per_area: tuple[str, ...]


def layout_of(tables: Sequence[Table]) -> Layout | None:
    """The roles of the columns of snapshots that share a header, None when no column holds unique names."""
    header = tables[0].header
    numeric = frozenset(name for name in header
                        if any(parse_num(value) is not None for table in tables for value in table.column(name))
                        and all(not value or parse_num(value) is not None
                                for table in tables for value in table.column(name)))
    names = []
    for name in header:
        if name in numeric or not name:
            continue
        columns = [table.column(name) for table in tables]
        if all(all(value and len(value) >= MIN_NAME_CHARS for value in column) and len(set(column)) == len(column)
               for column in columns):
            size = max(sum(len(column) for column in columns), 1)
            names.append((sum(len(value) for column in columns for value in column) / size, name))
    if not names:
        return None
    name = max(names, key=lambda item: item[0])[1]
    id_like = [col for col in header if col != name and _ID_HEADER.fullmatch(col.strip())]
    id_col = id_like[0] if id_like else (header[0] if header[0] != name else None)
    area = next((col for col in header if col in numeric and "/" not in col
                 and any(part.casefold() in AREA_UNITS for part in col.split()[1:])), None)
    per_area = tuple(col for col in header if col in numeric
                     and any(item.casefold().lstrip("/").split("/")[0] in AREA_UNITS for item in denominators(col)))
    return Layout(header, name, id_col, numeric, area, per_area)
