"""Reading the files of a period series (line K12, 1.12.2026): the spreadsheets as Tables, the data dictionary as
entries, the catalogue record and the reading guide. Everything is read through the repo's readers (size and SHA256 are
checked by `source_input`); nothing here knows a column title, a unit or a file name of a particular dataset.

A spreadsheet is kept as a Table only when the labels of its label column are periods (`period_key`). Which column is a
percent column (stored as a fraction, shown x100) and which unit it has come from its header and, when the dictionary
has an entry of that title, from the entry.
"""

import math
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePath

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Source
from genai_skopje.locators import Page
from genai_skopje.readers import ReadError
from genai_skopje.readers.dispatch import choose_reader, read_source, source_input
from genai_skopje.readers.jsondoc import load_json
# The workbook reader has no public API that gives the cells of every sheet with their row numbers and the sheet
# geometry, so the private helpers below are used (checked by the tests of this family).
from genai_skopje.readers.xlsx import XLSX, _events, _rows, _workbook, column_letters, column_number
from genai_skopje.readers.xmlsafe import START, namespace_prefix
from genai_skopje.readers.ziplimits import SafeZip
from genai_skopje.retrieval.guides import Guide
from genai_skopje.series.docs import Catalogue, DictEntry, read_catalogue, read_dictionary
from genai_skopje.series.table import Column, Row, Table, century_of, period_key

MIN_PERIODS = 5
MIN_NUMERIC_COLUMNS = 2
# Spreadsheets bigger than this are not read as a series (a series is a small table of periods).
MAX_SPREADSHEET_BYTES = 25_000_000
MAX_CATALOGUE_BYTES = 5_000_000
# A column named percent is a stored fraction when its values stay within this many whole units (a share of 1 is 100%).
FRACTION_LIMIT = 10.0
_SPREADSHEET_SUFFIXES = (".xlsx", ".xlsm")
_UNIT_BRACKET = re.compile(r"\(([^()]+)\)")
MAX_UNIT_WORDS = 2
MAX_UNIT_LENGTH = 12
_PERCENT_HEADER = re.compile(r"%|\bpercent", re.IGNORECASE)
CACHE_SIZE = 8
_CACHE: OrderedDict[tuple, "Loaded"] = OrderedDict()
_PLAIN_YEAR = re.compile(r"\d{4}")


@dataclass(frozen=True)
class Loaded:
    """The files of a question as the family reads them."""
    tables: tuple[Table, ...]
    entries: tuple[DictEntry, ...]
    catalogue: Catalogue | None
    catalogue_document: object
    dictionary_sources: tuple[str, ...]
    # The sources by key: every spreadsheet, dictionary and catalogue source that was read.
    sources: Mapping[str, Source]
    supplied: tuple[str, ...]


def unit_of(text: str, single_word: bool = False) -> str | None:
    """The unit written in brackets in a header or dictionary text: "Demand (kVA)" -> "kVA". A bracket that holds a
    percent sign, a digit or an equals sign is no unit; nor is one longer than MAX_UNIT_WORDS words (one word when
    `single_word`). None when there is none."""
    for found in _UNIT_BRACKET.finditer(text or ""):
        inner = " ".join(found.group(1).split())
        words = inner.split(" ")
        if (inner and inner[0].isalpha() and len(inner) <= MAX_UNIT_LENGTH and not re.search(r"[%=\d]", inner)
                and len(words) <= (1 if single_word else MAX_UNIT_WORDS)):
            return inner
    return None


def is_percent_header(title: str) -> bool:
    return _PERCENT_HEADER.search(title or "") is not None


def _label_text(value: object) -> str | None:
    """A cell as a possible period label: its text, or a whole number of four digits as a plain calendar year."""
    if isinstance(value, float) and value == int(value) and 1000 <= value <= 2999:
        return str(int(value))
    return value.strip() if isinstance(value, str) and value.strip() else None


def _number(value: object) -> float | None:
    """A cell as a number: a stored number, or text that is one ("1,234.5"); None for anything else."""
    if isinstance(value, float):
        return value
    if isinstance(value, str):
        try:
            parsed = float(value.strip().replace(",", ""))
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None
    return None


def _is_header(cells: Mapping[int, object]) -> bool:
    """A header row: at least two cells and mostly text."""
    words = sum(1 for value in cells.values() if isinstance(value, str) and value.strip())
    return len(cells) >= 2 and words * 2 > len(cells)


def _sheet_geometry(inp, settings: ReaderSettings, index: int) -> tuple[str | None, int]:
    """The declared dimension and the last row number present in the XML of sheet number `index`."""
    dimension, last, row = None, 0, 0
    with SafeZip(inp, settings) as package:
        part = _workbook(package, inp, settings).sheets[index][1]
        main = ""
        for event in _events(package, part, inp, settings):
            if event[0] != START:
                continue
            tag, attributes = event[1], event[2]
            if tag.endswith("worksheet"):
                main = namespace_prefix(attributes, "http://schemas.openxmlformats.org/spreadsheetml/2006/main") or ""
            elif tag == f"{main}dimension":
                dimension = attributes.get("ref") or None
            elif tag == f"{main}row":
                given = attributes.get("r", "")
                row = int(given) if given.isdigit() else row + 1
                last = max(last, row)
    return dimension, last


def read_table(inp, key: str, settings: ReaderSettings) -> Table | None:
    """The sheet of a workbook with the most period labels as a Table; None when no sheet has MIN_PERIODS of them."""
    sheets: dict[int, tuple[str, list[tuple[int, dict[int, object]]]]] = {}
    for index, name, row, cells in _rows(inp, settings):
        sheet = sheets.setdefault(index, (name, []))
        if row:
            sheet[1].append((row, {column_number(re.match(r"[A-Z]+", cell.ref)[0]) - 1: cell.stored for cell in cells}))
    best = None
    for index, (name, rows) in sheets.items():
        made = _table_of(key, name, rows, inp)
        if made is not None and (best is None or len(made[0].rows) > len(best[0][0].rows)):
            best = (made, index)
    if best is None:
        return None
    (table, _), index = best
    dimension, last = _sheet_geometry(inp, settings, index)
    return replace(table, dimension=dimension, last_row=max(last, table.last_row))


def _table_of(key: str, sheet: str, rows: list[tuple[int, dict[int, object]]], inp) -> tuple[Table, int] | None:
    if len(rows) < 2:
        return None
    first = next((place for place, (_, cells) in enumerate(rows) if _is_header(cells)), 0)
    header_row, header = rows[first]
    data = rows[first + 1:]
    labels_by_column: dict[int, int] = {}
    plain_years: dict[int, list[int]] = {}
    century = century_of(text for _, cells in data for value in cells.values() if (text := _label_text(value)))
    for _, cells in data:
        for column, value in cells.items():
            text = _label_text(value)
            if text is not None and period_key(text, century) is not None:
                labels_by_column[column] = labels_by_column.get(column, 0) + 1
                if _PLAIN_YEAR.fullmatch(text):
                    plain_years.setdefault(column, []).append(int(text))
    for column, years in plain_years.items():  # a column of plain years is a label column only when they increase
        if any(b <= a for a, b in zip(years, years[1:])):
            labels_by_column[column] -= len(years)
    labels_by_column = {column: count for column, count in labels_by_column.items() if count > 0}
    if not labels_by_column:
        return None
    label_column = max(labels_by_column, key=lambda column: (labels_by_column[column], -column))
    if labels_by_column[label_column] < MIN_PERIODS:
        return None
    width = max(max(cells, default=0) for _, cells in rows) + 1
    kept: list[Row] = []
    for number, cells in data:
        text = _label_text(cells.get(label_column))
        if text is None or period_key(text, century) is None or (
                _PLAIN_YEAR.fullmatch(text) and label_column not in plain_years):
            continue
        values = tuple(None if column == label_column else _number(cells.get(column)) for column in range(width))
        texts = tuple((column, cells[column].strip()) for column in sorted(cells) if column != label_column
                      and isinstance(cells[column], str) and cells[column].strip() and values[column] is None)
        kept.append(Row(text, number, values, texts))
    columns = []
    for column in sorted(header):
        title = _label_text(header[column])
        if column == label_column or title is None:
            continue
        stored = [row.values[column] for row in kept if row.values[column] is not None]
        percent = is_percent_header(title) and (not stored or max(abs(v) for v in stored) <= FRACTION_LIMIT)
        columns.append(Column(column, column_letters(column + 1), title, percent, "%" if percent else unit_of(title)))
    return Table(key, tuple(_role_words(inp.name)), sheet, tuple(columns), tuple(kept), None,
                 max(number for number, _ in rows), _label_text(header.get(label_column)) or ""), header_row


def _role_words(file_name: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", PurePath(file_name).stem.lower())


def _numeric_columns(table: Table) -> int:
    return sum(any(row.values[col.index] is not None for row in table.rows) for col in table.columns)


def has_data(table: Table) -> bool:
    """A Table worth keeping: enough period labels and a numeric column."""
    return len(table.rows) >= MIN_PERIODS and _numeric_columns(table) >= 1


def has_series(table: Table) -> bool:
    """A Table that makes the files a period series: enough period labels and at least two numeric columns."""
    return len(table.rows) >= MIN_PERIODS and _numeric_columns(table) >= MIN_NUMERIC_COLUMNS


def _with_dictionary(table: Table, entries: Sequence[DictEntry]) -> Table:
    by_title = {entry.title: entry for entry in entries}
    columns = []
    for col in table.columns:
        entry = by_title.get(col.title)
        if entry is None:
            columns.append(col)
            continue
        stored = [row.values[col.index] for row in table.rows if row.values[col.index] is not None]
        percent = col.percent or (entry.percent and (not stored or max(abs(v) for v in stored) <= FRACTION_LIMIT))
        unit = "%" if percent else (col.unit or unit_of(entry.title) or unit_of(entry.text, True))
        columns.append(replace(col, percent=percent, unit=unit))
    return replace(table, columns=tuple(columns))


def _pages(data_dir: Path, source: Source, settings: ReaderSettings, cache_dir: Path | None) -> list[tuple[int, str]]:
    pages = []
    for chunk in read_source(data_dir, source, settings, cache_dir):
        place = chunk.piece.locator
        if isinstance(place, Page):
            pages.append((place.page, chunk.piece.text))
    return pages


def load(sources: Mapping[str, Source], data_dir: Path, settings: ReaderSettings,
         cache_dir: Path | None = None) -> Loaded:
    """The tables, dictionary entries and catalogue record of the sources, read once per set of files."""
    ordered = sorted(sources.values(), key=lambda item: item.source_id)
    cache_key = (str(data_dir), tuple((item.source_id, item.sha256) for item in ordered))
    if cache_key in _CACHE:
        _CACHE.move_to_end(cache_key)
        return _CACHE[cache_key]
    tables: list[Table] = []
    pdfs: list[tuple[Source, list[tuple[int, str]]]] = []
    catalogue_source: Source | None = None
    catalogue: Catalogue | None = None
    document: object = None
    for source in ordered:
        suffix = PurePath(source.original_file).suffix.lower()
        try:
            if suffix in _SPREADSHEET_SUFFIXES and source.bytes <= MAX_SPREADSHEET_BYTES:
                inp = source_input(data_dir, source, settings, cache_dir)
                if choose_reader(inp, settings) is XLSX:
                    table = read_table(inp, source.source_id, settings)
                    if table is not None:
                        tables.append(table)
            elif suffix == ".pdf":
                pages = _pages(data_dir, source, settings, cache_dir)
                if pages:
                    pdfs.append((source, pages))
            elif suffix == ".json" and source.bytes <= MAX_CATALOGUE_BYTES and catalogue is None:
                inp = source_input(data_dir, source, settings, cache_dir)
                parsed = load_json(inp, settings)
                found = read_catalogue(parsed, source.source_id)
                if found is not None:
                    catalogue, catalogue_source, document = found, source, parsed
        except (ReadError, DataError, ValueError, OSError, RecursionError):
            continue
    tables = [table for table in tables if has_data(table)]
    titles = [col.title for table in tables for col in table.columns]
    entries: list[DictEntry] = []
    for source, pages in pdfs:
        entries.extend(read_dictionary(pages, titles, source.source_id))
    dictionary_sources = tuple(dict.fromkeys(entry.source for entry in entries))
    tables = [_with_dictionary(table, entries) for table in tables]
    kept = {table.key: sources[table.key] for table in tables}
    kept.update({key: sources[key] for key in dictionary_sources})
    if catalogue_source is not None:
        kept[catalogue_source.source_id] = catalogue_source
    loaded = Loaded(tuple(tables), tuple(entries), catalogue, document, dictionary_sources, kept,
                    tuple(item.original_file for item in ordered))
    _CACHE[cache_key] = loaded
    while len(_CACHE) > CACHE_SIZE:
        _CACHE.popitem(last=False)
    return loaded


def guide_texts(guides: Sequence[Guide]) -> tuple[str, ...]:
    """The texts of the guide chunks, one each, in order."""
    return tuple(chunk.piece.text for guide in guides for chunk in guide.chunks if chunk.piece.text.strip())


def clear_cache() -> None:
    _CACHE.clear()
