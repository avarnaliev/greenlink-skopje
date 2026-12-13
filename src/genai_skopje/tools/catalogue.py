"""Workbook catalogue builder and token-budget fitter (#683, 19.11.2026).

Builds a per-sheet structural catalogue for .xlsx and .ods workbooks from one pass over their reader pieces plus
safe metadata for empty sheets and merged cells, using the contract types in genai_skopje.tools.contract.
No generative model is called here.
"""

from bisect import bisect_left, bisect_right
import json
import math
import posixpath
import re
import zlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Source
from genai_skopje.packing.workbook import COLUMN_A, _Kinds, _with_data, cut_text, row_cells, row_place, shown
from genai_skopje.readers import Input, Piece
from genai_skopje.readers.dispatch import choose_reader, read_source, source_input
from genai_skopje.readers.xlsx import cited_sheet, column_letters, column_number
from genai_skopje.readers.xmlsafe import END, START, namespace_prefix, xml_events
from genai_skopje.readers.ziplimits import SafeZip
from genai_skopje.tools.config import ToolSettings
from genai_skopje.tools.contract import (CatalogueProvider, ColumnLabel, NoteEntry, RowLabel, SheetBlock,
                                         SheetCatalogue, SourceCatalogue, note_entry)
from genai_skopje.tools.registry import CatalogueFitter, Fitted, ToolContext
from genai_skopje.tools.text import catalogue_text

MergeRange = tuple[int, int, int, int]

_XLSX_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_XLSX_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_XLSX_WORKBOOK = "xl/workbook.xml"
_XLSX_RELS = "xl/_rels/workbook.xml.rels"
_ODS_CONTENT = "content.xml"
_TITLE_JOIN = " · "
_DIGITS = frozenset("0123456789")
_TOKEN_PLACES = 9
_CELL_REF = re.compile(r"([A-Z]{1,3})([1-9]\d*)")
_YEAR = re.compile(r"(?:19|20)\d{2}")
_NOTE_NUMBER = re.compile(r"\[?\s*note\s+([1-9]\d*)\s*\]?", re.IGNORECASE)
_BRACKET_MARKER = re.compile(r"\[[A-Za-z]{1,4}\]")
_NOTE_REF = re.compile(r"\[note\s+\d+\]", re.IGNORECASE)
_SYMBOL_MARKERS = frozenset({"..", "...", "-", "–", "—", ":", "*", "N/A", "n/a", "NA", "na", "nil", "."})
_BOOLEAN_WORDS = frozenset({"yes", "no", "true", "false", "да", "не", "kyllä", "ei"})
_MIN_GROUP_REPEATS = 2  # A repeated horizontal column group must appear at least twice.
_NOTE_KEYWORDS = ("note", "notes", "footnote", "endnote", "белеш", "забелеш", "huomaut", "viitt", "selit")
_NOTES_EXACT_NAMES = frozenset({"notes", "note", "footnotes", "endnotes", "белешки", "забелешки", "белешка",
                                "viitteet", "huomautukset", "selitteet"})

_EXACT_UNITS = frozenset({
    "Wh", "kWh", "MWh", "GWh", "TWh", "J", "kJ", "MJ", "GJ", "TJ", "W", "kW", "MW", "GW",
    "g", "kg", "t", "kt", "Mt", "L", "mL", "ML", "m3", "m³", "mm", "cm", "m", "km", "mi",
    "m2", "m²", "ha", "km2", "km²", "%", "EUR", "GBP", "USD", "MKD", "£", "€", "$",
    "кВтч", "МВтч", "ГВтч", "м", "км", "м2", "м²", "ха", "т", "кг", "МКД", "ден.",
})
_WORD_UNITS = {
    "%": "%", "percent": "%", "percentage": "%", "percentages": "%",
    "percentage point": "percentage points", "percentage points": "percentage points",
    "million": "millions", "millions": "millions",
    "billion": "billions", "billions": "billions",
    "thousand": "thousands", "thousands": "thousands",
    "hectare": "hectares", "hectares": "hectares",
}
_CURRENCIES = frozenset({"£", "€", "$", "EUR", "GBP", "USD", "MKD", "ден."})
_PAREN_GROUP = re.compile(r"(?P<prefix>[£€$])?\s*\((?P<inner>[^()]+)\)")


@dataclass(frozen=True)
class WorkbookCatalogue:
    """The sheets, detected notes sheet, notes and sheet-cut count of one workbook."""
    sheets: tuple[SheetCatalogue, ...]
    notes_sheet: str | None = None
    notes: tuple[NoteEntry, ...] = ()
    cut: int = 0


def to_source_catalogue(alias: str, source: Source, workbook: WorkbookCatalogue) -> SourceCatalogue:
    """Wraps a WorkbookCatalogue into a contract SourceCatalogue (falling back to text for 0-sheet workbooks)."""
    if not workbook.sheets:
        return SourceCatalogue(alias, source.source_id, source.original_file, "text")
    return SourceCatalogue(alias, source.source_id, source.original_file, "workbook", sheets=workbook.sheets,
                           cut=workbook.cut, notes_sheet=workbook.notes_sheet, notes=workbook.notes)


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _is_marker_only(text: str) -> bool:
    stripped = _NOTE_REF.sub("", _BRACKET_MARKER.sub("", text))
    return not stripped.strip(" ,;.")


def _parse_note_number(text: str) -> int | None:
    collapsed = _collapse(text)
    if collapsed.isascii() and collapsed.isdigit():
        num = int(collapsed)
        return num if num >= 1 else None
    match = _NOTE_NUMBER.fullmatch(collapsed)
    return int(match.group(1)) if match else None


def _parse_unit_expr(expr: str) -> str:
    token = _collapse(expr)
    if not token:
        return ""
    if token in _EXACT_UNITS:
        return token
    lower = token.casefold()
    if lower in _WORD_UNITS:
        return _WORD_UNITS[lower]
    parts = token.split()
    if len(parts) == 2 and parts[0] in _CURRENCIES and parts[1].casefold() in _WORD_UNITS:
        return f"{parts[0]} {_WORD_UNITS[parts[1].casefold()]}"
    return ""


def extract_unit(text: str) -> str:
    """Extracts a recognized measurement/currency/scale unit from a heading or title, rejecting acronyms."""
    cleaned = _collapse(_NOTE_REF.sub("", _BRACKET_MARKER.sub("", text)))
    if not cleaned:
        return ""
    if direct := _parse_unit_expr(cleaned):
        return direct
    for match in reversed(list(_PAREN_GROUP.finditer(cleaned))):
        inner_unit = _parse_unit_expr(match["inner"])
        if inner_unit:
            if match["prefix"] and match["prefix"] not in inner_unit:
                return f"{match['prefix']} {inner_unit}"
            return inner_unit
    return ""


def _parse_merge_ref(ref: str) -> MergeRange | None:
    start, sep, end = ref.partition(":")
    if not sep:
        return None
    m1, m2 = _CELL_REF.fullmatch(start.upper()), _CELL_REF.fullmatch(end.upper())
    if m1 is None or m2 is None:
        return None
    r1, c1 = int(m1.group(2)), column_number(m1.group(1))
    r2, c2 = int(m2.group(2)), column_number(m2.group(1))
    if r2 < r1 or c2 < c1 or (r1 == r2 and c1 == c2):
        return None
    return r1, c1, r2, c2


def _read_xlsx_meta(package: SafeZip, inp: Input, settings: ReaderSettings, *,
                    max_merges: int | None = None) -> tuple[tuple[str, ...], dict[str, tuple[MergeRange, ...]]]:
    entries: list[tuple[str, str]] = []
    rel_prefix = "r:"
    main_prefix = ""
    with package.open(_XLSX_WORKBOOK) as stream:
        for _, tag, attrs in _start_events(stream, f"{inp.name}: {_XLSX_WORKBOOK}", settings):
            if tag.endswith("workbook"):
                main_prefix = namespace_prefix(attrs, _XLSX_MAIN) or ""
                rel_prefix = namespace_prefix(attrs, _XLSX_REL) or rel_prefix
            elif tag == f"{main_prefix}sheet":
                entries.append((cited_sheet(attrs.get("name", "")), attrs.get(f"{rel_prefix}id", "")))
    targets: dict[str, str] = {}
    with package.open(_XLSX_RELS) as stream:
        for _, tag, attrs in _start_events(stream, f"{inp.name}: {_XLSX_RELS}", settings):
            if tag.rpartition(":")[2] == "Relationship" and attrs.get("TargetMode") != "External":
                target = attrs.get("Target", "")
                part = target[1:] if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
                targets[attrs.get("Id", "")] = part
    names: list[str] = []
    merges: dict[str, tuple[MergeRange, ...]] = {}
    seen: set[str] = set()
    for name, rid in entries:
        if name in seen:
            continue
        seen.add(name)
        names.append(name)
        part = targets.get(rid)
        if not part or not package.has(part):
            continue
        found: list[MergeRange] = []
        with package.open(part) as stream:
            for _, tag, attrs in _start_events(stream, f"{inp.name}: {part}", settings):
                if tag.rpartition(":")[2] == "mergeCell":
                    span = _parse_merge_ref(attrs.get("ref", ""))
                    if span is not None:
                        found.append(span)
                        if max_merges is not None and len(found) > max_merges:
                            break
        if found:
            merges[name] = tuple(found)
    return tuple(names), merges


def _read_ods_meta(package: SafeZip, inp: Input, settings: ReaderSettings, *,
                   max_merges: int | None = None) -> tuple[tuple[str, ...], dict[str, tuple[MergeRange, ...]]]:
    names: list[str] = []
    merges: dict[str, tuple[MergeRange, ...]] = {}
    seen: set[str] = set()
    active_name: str | None = None
    active_merges: list[MergeRange] = []
    row_pos = row_repeat = col_pos = annotation = 0
    with package.open(_ODS_CONTENT) as stream:
        for kind, tag, *rest in xml_events(stream, f"{inp.name}: {_ODS_CONTENT}", settings):
            local = tag.rpartition(":")[2]
            if kind == START:
                attrs = rest[0]
                if local == "annotation":
                    annotation += 1
                elif annotation:
                    continue
                elif local == "table":
                    cited = cited_sheet(_attr_value(attrs, "name"))
                    if cited not in seen:
                        seen.add(cited)
                        names.append(cited)
                        active_name, active_merges = cited, []
                    else:
                        active_name = None
                    row_pos = 0
                elif active_name is not None and local == "table-row":
                    row_pos += 1
                    raw_rep = _attr_value(attrs, "number-rows-repeated")
                    row_repeat = int(raw_rep) if raw_rep.isdigit() and int(raw_rep) >= 1 else 1
                    col_pos = 0
                elif active_name is not None and local in ("table-cell", "covered-table-cell"):
                    raw_col = _attr_value(attrs, "number-columns-repeated")
                    col_rep = int(raw_col) if raw_col.isdigit() and int(raw_col) >= 1 else 1
                    if local == "table-cell":
                        cs_raw = _attr_value(attrs, "number-columns-spanned")
                        rs_raw = _attr_value(attrs, "number-rows-spanned")
                        c_span = int(cs_raw) if cs_raw.isdigit() and int(cs_raw) >= 1 else 1
                        r_span = int(rs_raw) if rs_raw.isdigit() and int(rs_raw) >= 1 else 1
                        if (c_span > 1 or r_span > 1) and (max_merges is None or len(active_merges) <= max_merges):
                            active_merges.append((row_pos, col_pos + 1, row_pos + r_span - 1, col_pos + c_span))
                    col_pos += col_rep
            elif kind == END:
                if local == "annotation":
                    annotation -= 1
                elif annotation:
                    continue
                elif active_name is not None and local == "table-row":
                    row_pos += row_repeat - 1
                elif active_name is not None and local == "table":
                    if active_merges:
                        merges[active_name] = tuple(active_merges)
                    active_name = None
    return tuple(names), merges


def workbook_meta(inp: Input, settings: ReaderSettings, *,
                  max_merges: int | None = None) -> tuple[tuple[str, ...], dict[str, tuple[MergeRange, ...]]]:
    """(cited sheet names in workbook order, explicit merged cell ranges per cited sheet)."""
    spec = choose_reader(inp, settings)
    if spec.name not in ("xlsx", "ods"):
        return (), {}
    with SafeZip(inp, settings) as package:
        if spec.name == "xlsx":
            return _read_xlsx_meta(package, inp, settings, max_merges=max_merges)
        return _read_ods_meta(package, inp, settings, max_merges=max_merges)


def workbook_sheet_names(inp: Input, settings: ReaderSettings) -> tuple[str, ...]:
    """The cited sheet names of an .xlsx or .ods workbook in workbook order, first occurrence kept."""
    return workbook_meta(inp, settings)[0]


def read_workbook_merges(inp: Input, settings: ReaderSettings) -> dict[str, tuple[MergeRange, ...]]:
    """Explicit merged cell ranges per cited sheet of an .xlsx or .ods workbook."""
    return workbook_meta(inp, settings)[1]


def _start_events(stream, label: str, settings: ReaderSettings) -> Iterator[tuple]:
    for event in xml_events(stream, label, settings):
        if event[0] == START:
            yield event


def _attr_value(attrs: Mapping[str, str], local: str) -> str:
    suffix = f":{local}"
    return next((val for key, val in attrs.items() if key == local or key.endswith(suffix)), "")


@dataclass
class _SheetData:
    name: str
    settings: ToolSettings
    merges: tuple[MergeRange, ...] = ()
    rows: int = 0
    count: int = 0
    complete: bool = True
    cells: dict[int, dict[str, str]] = field(default_factory=dict)
    texts: dict[int, set[str]] = field(default_factory=dict)
    numerics: dict[int, set[str]] = field(default_factory=dict)
    merged_cells: set[tuple[int, str]] = field(default_factory=set)

    def __post_init__(self) -> None:
        if len(self.merges) > self.settings.sheet_max_merges:
            self.complete = False
            self.merges = ()

    def add(self, row: int, text: str, fields: tuple) -> None:
        self.rows += 1
        if not self.complete:
            return
        cells = row_cells(row, text)
        self.count += len(cells)
        if self.count > self.settings.sheet_max_cells:
            self.complete = False
            self.cells, self.texts, self.numerics = {}, {}, {}
            return
        self.cells[row] = cells
        self.texts[row] = {ref.rstrip("0123456789") for ref, stored in fields if isinstance(stored, str)}
        self.numerics[row] = {ref.rstrip("0123456789") for ref, stored in fields if isinstance(stored, float)}

    def _expand_merges(self, order: list[int]) -> None:
        if not self.merges:
            return
        max_col = max(column_number(col) for cols in self.cells.values() for col in cols)
        col_names = {c: column_letters(c) for c in range(1, max_col + 1)}
        for top, left, bottom, right in self.merges:
            top_col = column_letters(left)
            if top not in self.cells or top_col not in self.cells[top]:
                continue
            val = self.cells[top][top_col]
            is_text = top_col in self.texts[top]
            is_num = top_col in self.numerics[top]
            lo = bisect_left(order, top)
            hi = bisect_right(order, bottom)
            end_c = min(right, max_col)
            for r in order[lo:hi]:
                row_map = self.cells[r]
                row_texts = self.texts[r]
                row_numerics = self.numerics[r]
                for c in range(left, end_c + 1):
                    col = col_names[c]
                    if col in row_map:
                        if r == top and c == left:
                            self.merged_cells.add((r, col))
                        continue
                    if self.count >= self.settings.sheet_max_cells:
                        return
                    row_map[col] = val
                    self.count += 1
                    self.merged_cells.add((r, col))
                    if is_text:
                        row_texts.add(col)
                    if is_num:
                        row_numerics.add(col)

    def build(self, allow_notes: bool) -> tuple[SheetCatalogue, tuple[NoteEntry, ...] | None]:
        if not self.complete:
            return SheetCatalogue(self.name, "", self.rows, (), complete=False, markers=()), None
        if not self.cells:
            is_notes = allow_notes and _collapse(self.name).casefold() in _NOTES_EXACT_NAMES
            return SheetCatalogue(self.name, "", 0, (), complete=True, markers=()), (() if is_notes else None)

        order = sorted(self.cells)
        self._expand_merges(order)
        shown_rows = {row: {col: shown(txt) for col, txt in cols.items()} for row, cols in self.cells.items()}

        if allow_notes:
            notes_result = self._extract_notes(order, shown_rows)
            if notes_result is not None:
                notes, title = notes_result
                return SheetCatalogue(self.name, title, self.rows, (), complete=True, markers=()), notes

        headers = self._headers(order, shown_rows)
        blocks_raw = self._partition_blocks(order, headers)
        band_info, extra_notes, consumed_rows = self._header_bands(order, blocks_raw, shown_rows)
        title = self._title(order, headers[0] if headers else None, consumed_rows, extra_notes, shown_rows)
        pre_first = [r for r in order if headers and r < headers[0] and r not in consumed_rows]
        sheet_unit = _rows_unit(pre_first, shown_rows) or _texts_unit(extra_notes)
        blocks = tuple(self._make_block(band, pre_rows, data_rows, shown_rows, sheet_unit, primary_header)
                       for (primary_header, data_rows), (band, pre_rows) in zip(blocks_raw, band_info))
        marker_blocks = [(band[0] if band else None, d_rows)
                         for (_, d_rows), (band, _) in zip(blocks_raw, band_info)]
        markers = self._markers(marker_blocks, order, headers, shown_rows)
        return SheetCatalogue(self.name, title, self.rows, blocks, complete=True, markers=markers), None

    def _extract_notes(self, order: list[int],
                       shown_rows: dict[int, dict[str, str]]) -> tuple[tuple[NoteEntry, ...], str] | None:
        has_extra_cols = any(col not in (COLUMN_A, "B") for cols in self.cells.values() for col in cols)
        numbered: list[tuple[int, int, str]] = []
        pre_texts: list[str] = []
        title_rows: list[int] = []
        for row in order:
            a_text = _collapse(shown_rows[row].get(COLUMN_A, ""))
            b_shown = shown_rows[row].get("B", "")
            note_num = _parse_note_number(a_text) if a_text else None
            if note_num is not None:
                if any(col != COLUMN_A and col in self.numerics[row] for col in self.cells[row]):
                    return None
                numbered.append((row, note_num, b_shown))
            elif numbered:
                break
            else:
                row_texts = [_collapse(txt) for txt in shown_rows[row].values() if _collapse(txt)]
                pre_texts.extend(row_texts)
                if len(shown_rows[row]) == 1 and a_text:
                    title_rows.append(row)
        numbers = [num for _, num, _ in numbered]
        if len(set(numbers)) != len(numbers):
            return None
        has_keyword = any(kw in text.casefold() for text in (self.name, *pre_texts) for kw in _NOTE_KEYWORDS)
        exact_name = _collapse(self.name).casefold() in _NOTES_EXACT_NAMES
        if has_extra_cols and not has_keyword:
            return None
        sequential = numbers == list(range(1, len(numbers) + 1))
        if numbered and (has_keyword or (not pre_texts and sequential)):
            entries = tuple(note_entry(num, text, self.settings) for _, num, text in numbered)
            return entries, self._join_rows(title_rows, shown_rows)
        if not numbered and exact_name:
            return (), self._join_rows(title_rows, shown_rows)
        return None

    def _min_fill(self, widest: int) -> float:
        min_cols = self.settings.header_min_columns
        limit = self.settings.header_min_fill_share * widest
        return max(float(min_cols), limit) if widest >= min_cols else limit

    def _same_merge(self, r1: int, col1: str, r2: int, col2: str) -> bool:
        c1, c2 = column_number(col1), column_number(col2)
        return any(top <= r1 <= bottom and top <= r2 <= bottom and left <= c1 <= right and left <= c2 <= right
                   for top, left, bottom, right in self.merges)

    def _defers_to_next(self, order: list[int], pos: int, shown_rows: dict[int, dict[str, str]]) -> bool:
        if pos + 2 >= len(order):
            return False
        row, nxt = order[pos], order[pos + 1]
        if nxt != row + 1 or shown_rows[row] == shown_rows[nxt]:
            return False
        if not self._text_header(nxt, shown_rows) or self._data_below(order, pos + 1, shown_rows):
            return False
        has_h_merge = any(top <= row <= bottom and left != right for top, left, bottom, right in self.merges)
        return (has_h_merge
                or len(set(shown_rows[row].values())) < len(shown_rows[row])
                or len(shown_rows[row]) < len(shown_rows[nxt]))

    def _headers(self, order: list[int], shown_rows: dict[int, dict[str, str]]) -> tuple[int, ...]:
        widest = max(len(cols) for cols in self.cells.values())
        starts = self._starts(order)
        kinds = _Kinds(self.settings.header_repeat_min_share, self.settings.header_repeat_max_kinds)
        headers: list[int] = []
        pending: int | None = None
        for pos, row in enumerate(order):
            if not headers:
                candidate = starts[pos] and len(self.cells[row]) >= self._min_fill(widest)
                if candidate and self._defers_to_next(order, pos, shown_rows):
                    starts[pos + 1] = True
                    candidate = False
            else:
                candidate = (starts[pos] and self._text_header(row, shown_rows)) or (
                    shown_rows[row] != shown_rows[order[pos - 1]]
                    and (kinds.repeats(self._outside_a(row, shown_rows))
                         or any(self._same_corner_header(h, row, shown_rows) for h in headers)))
            if candidate and not self._data_below(order, pos, shown_rows):
                headers.append(row)
                pending = row
            elif pending is not None:
                kinds.add(self._outside_a(pending, shown_rows))
                pending = None
        return tuple(_with_data(headers, order))

    def _starts(self, order: list[int]) -> list[bool]:
        sparse, starts = self._sparse(order), []
        for pos, row in enumerate(order):
            prev = order[pos - 1] if pos else None
            starts.append(prev is None or row - prev > 1 or (prev in sparse and starts[-1]))
        return starts

    def _sparse(self, order: list[int]) -> set[int]:
        found: set[int] = set()
        part: list[int] = []
        for row in [*order, None]:
            if part and (row is None or row - part[-1] > 1):
                widest = max(len(self.cells[m]) for m in part)
                min_fill = self._min_fill(widest)
                found |= {m for m in part if len(self.cells[m]) < min_fill}
                part = []
            if row is not None:
                part.append(row)
        return found

    def _data_below(self, order: list[int], pos: int, shown_rows: dict[int, dict[str, str]]) -> bool:
        row = order[pos]
        shown_row = shown_rows[row]
        outside = self._outside_a(row, shown_rows)
        heading_band = self._heading_band_outside_a(row, shown_rows)
        values = {col: txt for col, txt in shown_row.items()
                  if col in self.texts[row] and not (heading_band and col == COLUMN_A)}
        end = pos + 1 + self.settings.header_scan_max_rows
        saw_data = False
        for above, below in zip(order[pos:end], order[pos + 1:end]):
            if below - above > 1:
                break
            cells = shown_rows[below]
            if cells == shown_row:
                continue
            below_outside = self._outside_a(below, shown_rows)
            if saw_data and (
                (len(outside) >= 2
                 and len(outside & below_outside) >= self.settings.header_repeat_min_share * len(outside))
                or self._same_corner_header(row, below, shown_rows)
            ):
                continue
            if any(cells.get(col) == txt and not self._same_merge(row, col, below, col)
                   for col, txt in values.items()):
                return True
            saw_data = True
        return False

    def _outside_a(self, row: int, shown_rows: dict[int, dict[str, str]]) -> frozenset[tuple[str, str]]:
        return frozenset((col, txt) for col, txt in shown_rows[row].items() if col != COLUMN_A)

    def _heading_band_outside_a(self, row: int, shown_rows: dict[int, dict[str, str]]) -> bool:
        outside = [col for col in self.cells[row] if col != COLUMN_A]
        headings = []
        for col in outside:
            collapsed = _collapse(shown_rows[row][col])
            if collapsed and not _is_marker_only(collapsed) and (col in self.texts[row] or _YEAR.fullmatch(collapsed)):
                headings.append(collapsed)
        return (len(headings) >= self.settings.header_min_columns and len(set(headings)) >= 2
                and len(headings) >= self.settings.header_min_text_share * len(outside))

    def _same_corner_header(self, r1: int, r2: int, shown_rows: dict[int, dict[str, str]]) -> bool:
        a1 = _collapse(shown_rows[r1].get(COLUMN_A, ""))
        a2 = _collapse(shown_rows[r2].get(COLUMN_A, ""))
        return (bool(a1) and a1 == a2
                and COLUMN_A in self.texts[r1] and COLUMN_A in self.texts[r2]
                and not self._same_merge(r1, COLUMN_A, r2, COLUMN_A)
                and self._heading_band_outside_a(r1, shown_rows)
                and self._heading_band_outside_a(r2, shown_rows))

    def _text_header(self, row: int, shown_rows: dict[int, dict[str, str]]) -> bool:
        outside = [col for col in self.cells[row] if col != COLUMN_A]
        texts = [_collapse(shown_rows[row][col]) for col in outside
                 if col in self.texts[row] and not _is_marker_only(_collapse(shown_rows[row][col]))]
        return (len(texts) >= self.settings.header_min_columns and len(set(texts)) >= 2
                and len(texts) >= self.settings.header_min_text_share * len(outside))

    def _partition_blocks(self, order: list[int], headers: tuple[int, ...]) -> list[tuple[int | None, list[int]]]:
        if not headers:
            return [(None, order)] if order else []
        groups: dict[int, list[int]] = {h: [] for h in headers}
        header_set, current = set(headers), None
        for row in order:
            if row in header_set:
                current = row
            elif current is not None:
                groups[current].append(row)
        min_fill = self._min_fill(max(len(cols) for cols in self.cells.values()))
        for idx in range(len(headers) - 1):
            tail = groups[headers[idx]]
            cut = len(tail)
            while cut > 0 and len(self.cells[tail[cut - 1]]) < min_fill:
                cut -= 1
            prev_row = tail[cut - 1] if cut > 0 else headers[idx]
            if cut < len(tail) and tail[cut] - prev_row > 1:
                groups[headers[idx]] = tail[:cut]
        return [(h, groups[h]) for h in headers]

    def _horizontal_groups(self, header: int, shown_rows: dict[int, dict[str, str]]) -> list[list[str]]:
        h_cols = sorted(shown_rows[header], key=column_number)
        min_cols = self.settings.header_min_columns
        min_group_cols = _MIN_GROUP_REPEATS * min_cols
        if len(h_cols) < min_group_cols:
            return []
        runs: list[list[str]] = []
        for col in h_cols:
            if runs and column_number(col) == column_number(runs[-1][-1]) + 1:
                runs[-1].append(col)
            else:
                runs.append([col])
        if len(runs) >= _MIN_GROUP_REPEATS and all(len(run) >= min_cols for run in runs):
            first_set = {_collapse(shown_rows[header][c]) for c in runs[0][1:]}
            if first_set and all(
                len(first_set & {_collapse(shown_rows[header][c]) for c in run[1:]})
                >= self.settings.header_repeat_min_share * len(first_set)
                for run in runs[1:]
            ):
                return runs
        start_min = 1 if COLUMN_A in shown_rows[header] else 0
        for start in range(start_min, len(h_cols) - min_group_cols + 1):
            tail = h_cols[start:]
            for k in range(_MIN_GROUP_REPEATS, len(tail) // min_cols + 1):
                if len(tail) % k:
                    continue
                size = len(tail) // k
                seq0 = [_collapse(shown_rows[header][c]) for c in tail[:size]]
                if all([_collapse(shown_rows[header][c]) for c in tail[i * size:(i + 1) * size]] == seq0
                       for i in range(1, k)):
                    return [tail[i * size:(i + 1) * size] for i in range(k)]
        return []

    def _upper_candidates(self, row: int, shown_rows: dict[int, dict[str, str]]) -> tuple[dict[str, str], list[str]]:
        cands: dict[str, str] = {}
        notes: list[str] = []
        for col in sorted(shown_rows[row], key=column_number):
            txt = _collapse(shown_rows[row][col])
            if not txt:
                continue
            if len(txt) <= self.settings.header_group_max_chars:
                cands[col] = txt
            else:
                notes.append(txt)
        return cands, list(dict.fromkeys(notes))

    def _map_upper_row(self, upper: int, header: int, groups: list[list[str]], block_cols: list[str],
                       shown_rows: dict[int, dict[str, str]]) -> tuple[dict[str, str] | None,
                                                                        list[tuple[tuple[str, ...], str]],
                                                                        list[str]]:
        cands, notes = self._upper_candidates(upper, shown_rows)
        if not cands:
            return None, [], notes
        cand_cols = sorted(cands, key=column_number)
        if groups and len(cand_cols) == len(groups):
            mapping = {col: cands[cand_col] for cand_col, grp in zip(cand_cols, groups) for col in grp}
            saved = [(tuple(grp), cands[cand_col]) for cand_col, grp in zip(cand_cols, groups)]
            return mapping, saved, notes
        has_h_merge = any(r <= upper <= b and l != right for r, l, b, right in self.merges)
        outside_cands = [col for col in cand_cols if col != block_cols[0]]
        if len(outside_cands) >= 2 or has_h_merge:
            cand_items = [(c, column_number(c), cands[c]) for c in cand_cols]
            mapping = {}
            used_cands: set[str] = set()
            for col in block_cols:
                num = column_number(col)
                if col in cands:
                    mapping[col] = cands[col]
                    used_cands.add(col)
                elif not ((upper, col) in self.merged_cells):
                    lefts = [(c_col, text) for c_col, c_num, text in cand_items if c_num <= num]
                    if lefts:
                        used_cands.add(lefts[-1][0])
                        mapping[col] = lefts[-1][1]
            notes = list(dict.fromkeys([*notes, *(cands[c] for c in cand_cols if c not in used_cands)]))
            return mapping, [], notes
        return None, [], notes

    def _is_unit_subheader(self, row: int, data_rows: list[int], cols: list[str],
                           shown_rows: dict[int, dict[str, str]]) -> bool:
        if len(data_rows) < 2 or data_rows[0] != row:
            return False
        if any(col not in self.texts[row] for col in self.cells[row]):
            return False
        outside = [col for col in cols[1:] if col in shown_rows[row]]
        return bool(outside) and all(bool(extract_unit(shown_rows[row][col])) for col in outside)

    def _header_bands(self, order: list[int], blocks_raw: list[tuple[int | None, list[int]]],
                      shown_rows: dict[int, dict[str, str]]
                      ) -> tuple[list[tuple[list[tuple[int, dict[str, str]]], list[int]]], list[str], set[int]]:
        """Computes per-block `(band_rows, pre_header_rows)` and sheet-level title extras / consumed rows."""
        order_idx = {r: i for i, r in enumerate(order)}
        band_info: list[tuple[list[tuple[int, dict[str, str]]], list[int]]] = []
        extra_notes: list[str] = []
        consumed: set[int] = set()
        inherited_super: list[tuple[int, list[tuple[tuple[str, ...], str]]]] = []

        for b_idx, (header, data_rows) in enumerate(blocks_raw):
            if header is None:
                pre = [r for r in order if r < data_rows[0]] if data_rows else []
                band_info.append(([], pre))
                continue
            prev_end = blocks_raw[b_idx - 1][1][-1] if b_idx > 0 and blocks_raw[b_idx - 1][1] else 0
            block_cols = sorted({col for r in [header, *data_rows] for col in self.cells[r]}, key=column_number)
            groups = self._horizontal_groups(header, shown_rows)

            upper_layers: list[tuple[int, dict[str, str]]] = []
            max_upper = self.settings.header_max_rows - 1
            pos = order_idx[header] - 1
            cur = header - 1
            while pos >= 0 and order[pos] == cur and cur > prev_end and len(upper_layers) < max_upper:
                mapping, saved, notes = self._map_upper_row(cur, header, groups, block_cols, shown_rows)
                if mapping is None:
                    break
                upper_layers.append((cur, mapping))
                consumed.add(cur)
                for note in notes:
                    if note not in extra_notes:
                        extra_notes.append(note)
                if b_idx == 0 and saved:
                    inherited_super.append((cur, saved))
                pos -= 1
                cur -= 1
            upper_layers.reverse()

            if b_idx > 0 and not upper_layers and inherited_super:
                block_col_set = set(block_cols)
                for s_row, saved in inherited_super[:max_upper]:
                    if all(set(grp) <= block_col_set for grp, _ in saved):
                        upper_layers.append((s_row, {col: txt for grp, txt in saved for col in grp}))

            primary_map = {col: _collapse(shown_rows[header][col])
                           for col in sorted(shown_rows[header], key=column_number)}
            layers: list[tuple[int, dict[str, str]]] = [*upper_layers, (header, primary_map)]

            if len(layers) < self.settings.header_max_rows and data_rows and self._is_unit_subheader(
                    data_rows[0], data_rows, block_cols, shown_rows):
                unit_row = data_rows.pop(0)
                consumed.add(unit_row)
                unit_map = {col: _collapse(shown_rows[unit_row][col])
                            for col in sorted(shown_rows[unit_row], key=column_number)}
                layers.append((unit_row, unit_map))

            first_band_row = layers[0][0]
            pre = [r for r in order if prev_end < r < first_band_row and r not in consumed]
            band_info.append((layers, pre))
        return band_info, extra_notes, consumed

    def _title(self, order: list[int], first_header: int | None, consumed: set[int],
               extra_notes: list[str], shown_rows: dict[int, dict[str, str]]) -> str:
        if first_header is None:
            return ""
        before = [row for row in order if row < first_header and row not in consumed]
        lines = [_collapse(" ".join(_collapse(txt) for txt in shown_rows[row].values()))
                 for row in before[:self.settings.catalogue_title_rows]]
        lines.extend(extra_notes)
        joined = _TITLE_JOIN.join(line for line in lines if line)
        return cut_text(joined, self.settings.catalogue_title_max_chars)

    def _join_rows(self, rows: Sequence[int], shown_rows: dict[int, dict[str, str]]) -> str:
        lines = [_collapse(" ".join(_collapse(txt) for txt in shown_rows[row].values()))
                 for row in rows[:self.settings.catalogue_title_rows]]
        joined = _TITLE_JOIN.join(line for line in lines if line)
        return cut_text(joined, self.settings.catalogue_title_max_chars)

    def _make_block(self, band: list[tuple[int, dict[str, str]]], pre_rows: list[int],
                    data_rows: list[int], shown_rows: dict[int, dict[str, str]],
                    sheet_unit: str = "", primary_header: int | None = None) -> SheetBlock:
        all_band_rows = [r for r, _ in band]
        active_rows = [primary_header, *data_rows] if primary_header is not None else data_rows
        cols = sorted({col for r in active_rows for col in self.cells[r]}, key=column_number)

        primary_layer = next((m for r, m in reversed(band) if not self._is_unit_layer(r, m, cols)), band[-1][1]) \
            if band else {}
        block_label = ""
        if primary_layer and cols[0] in primary_layer:
            block_label = cut_text(primary_layer[cols[0]], self.settings.catalogue_label_max_chars)
        elif band:
            first_num = column_number(cols[0])
            for r, layer_map in reversed(band):
                if cols[0] in layer_map and layer_map[cols[0]] and not any(
                        top <= r <= bottom and left == first_num < right for top, left, bottom, right in self.merges):
                    block_label = cut_text(layer_map[cols[0]], self.settings.catalogue_label_max_chars)
                    break

        prefix = self._label_columns(cols, primary_layer, data_rows, shown_rows)
        prefix_set = set(prefix) if len(cols) > 1 else set()

        pre_unit = _rows_unit(pre_rows, shown_rows)

        col_labels_raw: list[tuple[str, tuple[str, ...], str]] = []
        for col in cols:
            parts: list[str] = []
            for _, layer_map in band:
                if col in layer_map and layer_map[col]:
                    part = cut_text(layer_map[col], self.settings.catalogue_label_max_chars)
                    if not parts or parts[-1] != part:
                        parts.append(part)
            col_unit = ""
            if col not in prefix_set:
                for _, layer_map in reversed(band):
                    if col in layer_map:
                        if found := extract_unit(layer_map[col]):
                            col_unit = found
                            break
            col_labels_raw.append((col, tuple(parts), col_unit))

        measure_units = [u for col, _, u in col_labels_raw if col not in prefix_set]
        non_empty_units = [u for u in measure_units if u]
        block_unit = pre_unit
        if not block_unit and non_empty_units and len(set(non_empty_units)) == 1:
            block_unit = non_empty_units[0]
        if not block_unit:
            block_unit = sheet_unit
        col_labels = tuple(
            ColumnLabel(col, labels, col_unit or ("" if col in prefix_set else block_unit))
            for col, labels, col_unit in col_labels_raw
        )

        all_labels = self._row_labels(prefix, data_rows, shown_rows)
        kept_labels, rows_cut = _trim_rows(all_labels, self.settings.catalogue_max_block_rows)
        return SheetBlock(tuple(all_band_rows), block_label, col_labels, kept_labels, block_unit, rows_cut)

    @staticmethod
    def _is_unit_layer(row: int, layer_map: Mapping[str, str], cols: list[str]) -> bool:
        del row
        outside = [layer_map[c] for c in cols[1:] if c in layer_map]
        return bool(outside) and all(bool(extract_unit(v)) for v in outside)

    def _label_columns(self, cols: list[str], header_map: Mapping[str, str], data_rows: list[int],
                       shown_rows: dict[int, dict[str, str]]) -> list[str]:
        prefix = [cols[0]]
        for idx in range(1, min(len(cols) - 1, self.settings.row_label_max_columns)):
            col = cols[idx]
            if col in header_map:
                head = header_map[col].casefold()
                if head in _NOTES_EXACT_NAMES or _YEAR.fullmatch(head):
                    break
            col_vals = [shown_rows[r][col] for r in data_rows if col in shown_rows[r]]
            if not col_vals:
                break
            if any(col not in self.texts[r] for r in data_rows if col in shown_rows[r]):
                break
            if any(_collapse(v).casefold() in _BOOLEAN_WORDS for v in col_vals):
                break
            if not any(not _is_marker_only(_collapse(v)) for v in col_vals):
                break
            prefix.append(col)
        return prefix

    def _row_labels(self, prefix: list[str], data_rows: list[int],
                    shown_rows: dict[int, dict[str, str]]) -> tuple[RowLabel, ...]:
        """Builds per-row labels: uses the most-distinct prefix column when unique in the block, or joins all
        non-marker prefix columns with ' | ' (deduplicating repeated values) when that primary label repeats."""
        distinct = [
            (len({txt for r in data_rows if (txt := _collapse(shown_rows[r].get(col, "")))
                  and not _is_marker_only(txt)}), idx, col)
            for idx, col in enumerate(prefix)
        ]
        ordered = [col for _, _, col in sorted(distinct, key=lambda item: (item[0], item[1]), reverse=True)]
        raw: list[tuple[int, str]] = []
        for row in data_rows:
            chosen = next(
                (txt for col in ordered
                 if (txt := _collapse(shown_rows[row].get(col, ""))) and not _is_marker_only(txt)),
                "",
            )
            if not chosen:
                chosen = next((txt for col in prefix if (txt := _collapse(shown_rows[row].get(col, "")))), "")
            if not chosen:
                continue
            raw.append((row, cut_text(chosen, self.settings.catalogue_label_max_chars)))
        counts: dict[str, int] = {}
        for _, label in raw:
            counts[label] = counts.get(label, 0) + 1
        labels: list[RowLabel] = []
        for row, label in raw:
            if counts[label] > 1 and len(prefix) > 1:
                parts = list(dict.fromkeys(
                    txt for col in prefix
                    if (txt := _collapse(shown_rows[row].get(col, ""))) and not _is_marker_only(txt)
                ))
                if parts:
                    label = cut_text(" | ".join(parts), self.settings.catalogue_label_max_chars)
            labels.append(RowLabel(row, label))
        return tuple(labels)

    def _markers(self, blocks: list[tuple[int | None, list[int]]], order: list[int],
                 headers: tuple[int, ...], shown_rows: dict[int, dict[str, str]]) -> tuple[str, ...]:
        scan_rows = [r for _, rows in blocks for r in rows] if headers else order
        numeric_cols = {col for r in scan_rows for col in self.numerics.get(r, ())}
        found: dict[str, None] = {}
        for row in scan_rows:
            for col in sorted(shown_rows[row], key=column_number):
                text = shown_rows[row][col]
                for match in _BRACKET_MARKER.findall(text):
                    found.setdefault(match, None)
                    if len(found) >= self.settings.catalogue_max_markers:
                        return tuple(found)
                if col in numeric_cols and col in self.texts[row]:
                    stripped = text.strip()
                    if stripped in _SYMBOL_MARKERS or stripped.startswith("#"):
                        found.setdefault(stripped, None)
                        if len(found) >= self.settings.catalogue_max_markers:
                            return tuple(found)
        return tuple(found)


def _texts_unit(texts: Sequence[str]) -> str:
    for text in reversed(texts):
        if found := extract_unit(text):
            return found
    return ""


def _rows_unit(rows: Sequence[int], shown_rows: dict[int, dict[str, str]]) -> str:
    return _texts_unit([" ".join(_collapse(txt) for txt in shown_rows[r].values()) for r in rows])


def _trim_rows(rows: tuple[RowLabel, ...], limit: int) -> tuple[tuple[RowLabel, ...], int]:
    if len(rows) <= limit:
        return rows, 0
    head = (limit + 1) // 2
    tail = limit - head
    kept = rows[:head] + (rows[-tail:] if tail else ())
    return kept, len(rows) - len(kept)


class WorkbookCollector:
    """Incremental single-pass collector of a workbook's row pieces into a WorkbookCatalogue."""

    def __init__(self, settings: ToolSettings, *, merges: Mapping[str, Sequence[MergeRange]] | None = None,
                 sheet_names: Sequence[str] = ()) -> None:
        self.settings = settings
        self.merge_map = merges or {}
        self.sheets_by_name: dict[str, _SheetData] = {
            name: _SheetData(name, settings, tuple(self.merge_map.get(name, ())))
            for name in dict.fromkeys(sheet_names)
        }
        self._current: str | None = None
        self._last = 0
        self._skip = False
        self._seen: set[str] = set()
        self._pending: list | None = None

    def _flush(self) -> None:
        if self._pending is not None:
            name, row, text, fields = self._pending
            sheet = self.sheets_by_name.get(name)
            if sheet is None:
                sheet = _SheetData(name, self.settings, tuple(self.merge_map.get(name, ())))
                self.sheets_by_name[name] = sheet
            sheet.add(row, text, fields)
            self._pending = None

    def add_piece(self, piece: Piece) -> None:
        place = row_place(piece.locator)
        if place is None:
            return
        name, row, _ = place
        if piece.continued and self._pending is not None and self._pending[:2] == [name, row]:
            self._pending[2] += piece.text
            return
        self._flush()
        if name != self._current:
            self._current, self._last, self._skip = name, 0, name in self._seen
            self._seen.add(name)
        elif row <= self._last:
            self._skip = True
        if not self._skip:
            self._last = row
            self._pending = [name, row, piece.text, piece.fields]

    def finish(self) -> WorkbookCatalogue:
        self._flush()
        built_sheets: list[SheetCatalogue] = []
        notes_sheet: str | None = None
        notes: tuple[NoteEntry, ...] = ()
        for sheet in self.sheets_by_name.values():
            catalogue, found_notes = sheet.build(allow_notes=notes_sheet is None)
            built_sheets.append(catalogue)
            if found_notes is not None and notes_sheet is None:
                notes_sheet = catalogue.name
                notes = found_notes

        limit = self.settings.catalogue_max_sheets
        cut = 0
        if len(built_sheets) > limit:
            cut = len(built_sheets) - limit
            kept = built_sheets[:limit]
            if notes_sheet is not None and all(s.name != notes_sheet for s in kept):
                if limit >= 2:
                    notes_entry = next(s for s in built_sheets if s.name == notes_sheet)
                    kept[-1] = notes_entry
                else:
                    notes_sheet = None
                    notes = ()
            built_sheets = kept
        return WorkbookCatalogue(tuple(built_sheets), notes_sheet, notes, cut)


def encode_workbook_catalogue(catalogue: WorkbookCatalogue) -> bytes:
    """Serializes a WorkbookCatalogue as zlib-compressed UTF-8 JSON for SQLite index caching."""
    payload = {
        "notes_sheet": catalogue.notes_sheet,
        "notes": [[note.number, note.text] for note in catalogue.notes],
        "cut": catalogue.cut,
        "sheets": [
            {
                "name": sheet.name,
                "title": sheet.title,
                "rows": sheet.rows,
                "complete": sheet.complete,
                "markers": list(sheet.markers),
                "blocks": [
                    {
                        "header_rows": list(block.header_rows),
                        "label": block.label,
                        "unit": block.unit,
                        "rows_cut": block.rows_cut,
                        "columns": [[col.column, list(col.labels), col.unit] for col in block.columns],
                        "rows": [[row.row, row.text] for row in block.rows],
                    }
                    for block in sheet.blocks
                ],
            }
            for sheet in catalogue.sheets
        ],
    }
    return zlib.compress(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), level=1)


def decode_workbook_catalogue(data: bytes) -> WorkbookCatalogue:
    """Decodes a cached zlib-compressed WorkbookCatalogue; raises ValueError on any corruption."""
    try:
        raw = json.loads(zlib.decompress(data).decode("utf-8"))
        sheets = tuple(
            SheetCatalogue(
                s["name"],
                s["title"],
                s["rows"],
                tuple(
                    SheetBlock(
                        tuple(b["header_rows"]),
                        b["label"],
                        tuple(ColumnLabel(c[0], tuple(c[1]), c[2]) for c in b["columns"]),
                        tuple(RowLabel(r[0], r[1]) for r in b["rows"]),
                        b["unit"],
                        b["rows_cut"],
                    )
                    for b in s["blocks"]
                ),
                complete=s["complete"],
                markers=tuple(s["markers"]),
            )
            for s in raw["sheets"]
        )
        notes = tuple(NoteEntry(n[0], n[1]) for n in raw["notes"])
        return WorkbookCatalogue(sheets, raw["notes_sheet"], notes, raw["cut"])
    except (zlib.error, UnicodeDecodeError, KeyError, TypeError, AttributeError, IndexError, ValueError) as error:
        raise ValueError(f"damaged workbook catalogue cache: {error}") from error


def map_workbook_catalogue(pieces: Iterable[Piece], settings: ToolSettings, *,
                           merges: Mapping[str, Sequence[MergeRange]] | None = None,
                           sheet_names: Sequence[str] = ()) -> WorkbookCatalogue:
    """Builds a WorkbookCatalogue from reader row pieces, optional merges and workbook sheet order."""
    collector = WorkbookCollector(settings, merges=merges, sheet_names=sheet_names)
    for piece in pieces:
        collector.add_piece(piece)
    return collector.finish()


def read_workbook_catalogue(data_dir: Path, source: Source, readers: ReaderSettings, cache_dir: Path | None,
                            settings: ToolSettings) -> WorkbookCatalogue:
    """Reads and maps a workbook source into a WorkbookCatalogue."""
    inp = source_input(data_dir, source, readers, cache_dir)
    names, merges = workbook_meta(inp, readers, max_merges=settings.sheet_max_merges)
    pieces = (chunk.piece for chunk in read_source(data_dir, source, readers, cache_dir))
    return map_workbook_catalogue(pieces, settings, merges=merges, sheet_names=names)


def catalogue_tokens(text: str, settings: ToolSettings) -> int:
    """Estimates the tokens of `text` without a model tokenizer: digits count 1, others 1/chars_per_token."""
    digits = sum(char in _DIGITS for char in text)
    estimate = (digits + (len(text) - digits) / settings.chars_per_token) * (1 + settings.token_margin)
    return math.ceil(round(estimate, _TOKEN_PLACES))


def source_catalogue_tokens(catalogue: SourceCatalogue, settings: ToolSettings) -> int:
    """Estimates the rendered token count of one SourceCatalogue via tools.text.catalogue_text."""
    return catalogue_tokens(catalogue_text(catalogue), settings)


@dataclass(frozen=True)
class SizedCatalogues:
    """Question source catalogues fitted within budget, with per-source token estimates."""
    catalogues: tuple[SourceCatalogue, ...]
    tokens_by_source: Mapping[str, int]
    total_tokens: int
    over_budget: bool = False


def _sized(items: Sequence[SourceCatalogue], counts: Sequence[int], budget: int) -> SizedCatalogues:
    total = sum(counts)
    return SizedCatalogues(tuple(items), {cat.source_id: tok for cat, tok in zip(items, counts)}, total,
                           total > budget)


def _cap_block_rows(block: SheetBlock, cap: int) -> SheetBlock:
    if len(block.rows) <= cap:
        return block
    kept, trimmed = _trim_rows(block.rows, cap)
    return replace(block, rows=kept, rows_cut=block.rows_cut + trimmed)


def _cap_all(items: Sequence[SourceCatalogue], cap: int,
             settings: ToolSettings) -> tuple[list[SourceCatalogue], list[int]]:
    capped = [
        cat if cat.kind != "workbook" else replace(
            cat, sheets=tuple(replace(s, blocks=tuple(_cap_block_rows(b, cap) for b in s.blocks)) for s in cat.sheets))
        for cat in items
    ]
    return capped, [source_catalogue_tokens(cat, settings) for cat in capped]


def _waterfill_rows(items: list[SourceCatalogue], best_cap: int, best_items: list[SourceCatalogue],
                    best_counts: list[int], settings: ToolSettings,
                    budget: int) -> tuple[list[SourceCatalogue], list[int]]:
    """Raises individual trimmed blocks from `best_cap` to `best_cap + 1`, largest blocks first."""
    candidates = [
        (len(orig_block.rows), c_idx, s_idx, b_idx, orig_block)
        for c_idx, orig_cat in enumerate(items)
        for s_idx, orig_sheet in enumerate(orig_cat.sheets)
        for b_idx, orig_block in enumerate(orig_sheet.blocks)
        if len(orig_block.rows) > best_cap
    ]
    candidates.sort(key=lambda item: (-item[0], item[1], item[2], item[3]))
    for _, c_idx, s_idx, b_idx, orig_block in candidates:
        upgraded = _cap_block_rows(orig_block, best_cap + 1)
        cur_cat = best_items[c_idx]
        cur_sheet = cur_cat.sheets[s_idx]
        new_blocks = (*cur_sheet.blocks[:b_idx], upgraded, *cur_sheet.blocks[b_idx + 1:])
        new_cat = replace(cur_cat, sheets=(*cur_cat.sheets[:s_idx], replace(cur_sheet, blocks=new_blocks),
                                           *cur_cat.sheets[s_idx + 1:]))
        cand_tok = source_catalogue_tokens(new_cat, settings)
        if sum(best_counts) - best_counts[c_idx] + cand_tok <= budget:
            best_items[c_idx] = new_cat
            best_counts[c_idx] = cand_tok
    return best_items, best_counts


def _shorten_note_words(text: str, max_words: int) -> str:
    if max_words <= 0:
        return ""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(".,;:\u2026") + "\u2026"


def _cap_all_notes(items: Sequence[SourceCatalogue], max_words: int,
                   settings: ToolSettings) -> tuple[list[SourceCatalogue], list[int]]:
    capped = [
        replace(cat, notes=tuple(replace(n, text=_shorten_note_words(n.text, max_words)) for n in cat.notes))
        if cat.notes else cat
        for cat in items
    ]
    return capped, [source_catalogue_tokens(cat, settings) for cat in capped]


def _longest_titled(items: Sequence[SourceCatalogue]) -> tuple[int, int] | None:
    best: tuple[int, int, int] | None = None
    for c_idx, cat in enumerate(items):
        for s_idx, sheet in enumerate(cat.sheets):
            if sheet.title and (best is None or len(sheet.title) > best[0]):
                best = (len(sheet.title), c_idx, s_idx)
    return (best[1], best[2]) if best is not None else None


def _fit_items(catalogues: Sequence[SourceCatalogue],
               settings: ToolSettings) -> tuple[list[SourceCatalogue], list[int]]:
    items = list(catalogues)
    counts = [source_catalogue_tokens(cat, settings) for cat in items]
    budget = settings.catalogue_max_tokens
    if sum(counts) <= budget:
        return items, counts

    # Stage 1: trim SheetBlock.rows (largest blocks first); titles, sheets, blocks and notes stay intact.
    max_rows = max((len(b.rows) for cat in items for s in cat.sheets for b in s.blocks), default=0)
    if max_rows > 0:
        zero_items, zero_counts = _cap_all(items, 0, settings)
        if sum(zero_counts) <= budget:
            lo, hi, best_cap = 1, max_rows - 1, 0
            best_items, best_counts = zero_items, zero_counts
            while lo <= hi:
                mid = (lo + hi) // 2
                cand_items, cand_counts = _cap_all(items, mid, settings)
                if sum(cand_counts) <= budget:
                    best_cap, best_items, best_counts = mid, cand_items, cand_counts
                    lo = mid + 1
                else:
                    hi = mid - 1
            return _waterfill_rows(items, best_cap, best_items, best_counts, settings, budget)
        items, counts = zero_items, zero_counts

    # Stage 2: shorten note texts down to catalogue_min_note_words (never deleting notes) before titles or sheets.
    min_words = settings.catalogue_min_note_words
    max_words = max((len(n.text.split()) for cat in items for n in cat.notes), default=0)
    if max_words > min_words:
        floor_items, floor_counts = _cap_all_notes(items, min_words, settings)
        if sum(floor_counts) <= budget:
            lo, hi = min_words + 1, max_words - 1
            best_items, best_counts = floor_items, floor_counts
            while lo <= hi:
                mid = (lo + hi) // 2
                cand_items, cand_counts = _cap_all_notes(items, mid, settings)
                if sum(cand_counts) <= budget:
                    best_items, best_counts = cand_items, cand_counts
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best_items, best_counts
        items, counts = floor_items, floor_counts

    # Stage 3: clear longest non-empty sheet titles before dropping any data sheet or stacked block.
    while sum(counts) > budget:
        pos = _longest_titled(items)
        if pos is None:
            break
        c_idx, s_idx = pos
        cat = items[c_idx]
        new_sheets = (*cat.sheets[:s_idx], replace(cat.sheets[s_idx], title=""), *cat.sheets[s_idx + 1:])
        items[c_idx] = replace(cat, sheets=new_sheets, cut=cat.cut + 1)
        counts[c_idx] = source_catalogue_tokens(items[c_idx], settings)
    if sum(counts) <= budget:
        return items, counts

    # Stage 4: drop trailing non-notes data sheets, then trailing stacked blocks (keeping >= 1 block/sheet).
    while sum(counts) > budget:
        candidates = [
            (len(idxs), idx, idxs[-1])
            for idx, cat in enumerate(items)
            if len(idxs := [s_i for s_i, s in enumerate(cat.sheets) if s.name != cat.notes_sheet]) > 1
        ]
        if not candidates:
            break
        _, idx, drop_i = max(candidates, key=lambda item: (item[0], -item[1]))
        cat = items[idx]
        items[idx] = replace(cat, sheets=(*cat.sheets[:drop_i], *cat.sheets[drop_i + 1:]), cut=cat.cut + 1)
        counts[idx] = source_catalogue_tokens(items[idx], settings)
    if sum(counts) <= budget:
        return items, counts

    while sum(counts) > budget:
        multi_block = [(len(s.blocks), c_i, s_i)
                       for c_i, cat in enumerate(items) for s_i, s in enumerate(cat.sheets) if len(s.blocks) > 1]
        if not multi_block:
            break
        _, idx, s_idx = max(multi_block)
        cat = items[idx]
        sheet = cat.sheets[s_idx]
        new_sheets = (*cat.sheets[:s_idx], replace(sheet, blocks=sheet.blocks[:-1]), *cat.sheets[s_idx + 1:])
        items[idx] = replace(cat, sheets=new_sheets, cut=cat.cut + 1)
        counts[idx] = source_catalogue_tokens(items[idx], settings)
    if sum(counts) <= budget:
        return items, counts

    # Stage 5: minimal skeleton -- strip remaining note texts (keeping numbers), then drop remaining blocks.
    if any(n.text for cat in items for n in cat.notes):
        items, counts = _cap_all_notes(items, 0, settings)
        if sum(counts) <= budget:
            return items, counts

    while sum(counts) > budget:
        populated = [(c_i, s_i) for c_i, cat in enumerate(items)
                     for s_i, s in enumerate(cat.sheets) if s.blocks]
        if not populated:
            break
        c_idx, s_idx = max(populated, key=lambda pair: (counts[pair[0]], -pair[0], -pair[1]))
        cat = items[c_idx]
        new_sheets = (*cat.sheets[:s_idx], replace(cat.sheets[s_idx], blocks=(), markers=()),
                      *cat.sheets[s_idx + 1:])
        items[c_idx] = replace(cat, sheets=new_sheets, cut=cat.cut + 1)
        counts[c_idx] = source_catalogue_tokens(items[c_idx], settings)
    return items, counts


def _cuts_between(before: SourceCatalogue, after: SourceCatalogue) -> int:
    orig_sheets = {s.name: s for s in before.sheets}
    rows_cut = sum(
        len(orig_b.rows) - len(b.rows)
        for s in after.sheets
        for orig_b, b in zip(orig_sheets[s.name].blocks, s.blocks)
    )
    return (after.cut - before.cut) + rows_cut


def fit_source_catalogues(catalogues: Sequence[SourceCatalogue], settings: ToolSettings) -> tuple[Fitted, ...]:
    """Fits question catalogues within `catalogue_max_tokens`, returning per-source `Fitted` records."""
    after_items, after_counts = _fit_items(catalogues, settings)
    return tuple(Fitted(after, tok, _cuts_between(before, after))
                 for before, after, tok in zip(catalogues, after_items, after_counts))


def fit_catalogues(catalogues: Sequence[SourceCatalogue], settings: ToolSettings) -> SizedCatalogues:
    """Trims workbook catalogues toward `catalogue_max_tokens`, reporting tokens and `over_budget`."""
    fitted = fit_source_catalogues(catalogues, settings)
    return _sized([item.catalogue for item in fitted], [item.tokens for item in fitted], settings.catalogue_max_tokens)


def make_executors(context: ToolContext) -> Mapping[str, object]:
    """A1 builds and fits catalogues; lookup and operation executors live in A2-A6."""
    del context
    return MappingProxyType({})


def make_catalogue(context: ToolContext) -> CatalogueProvider | None:
    """Makes a CatalogueProvider bound to `context.index`, or None when no index store is open."""
    if context.index is None:
        return None
    if context.index.tool_settings != context.tool_settings:
        raise ValueError("The index store's tool settings differ from the tool context's tool settings.")
    index = context.index
    memo: dict[str, SourceCatalogue] = {}

    def provide(source: Source, alias: str) -> SourceCatalogue:
        cached = memo.get(source.source_id)
        if cached is not None:
            return cached if cached.alias == alias else replace(cached, alias=alias)
        built = index.catalogue(source, alias)
        memo[source.source_id] = built
        return built

    return provide


def make_fit(context: ToolContext) -> CatalogueFitter:
    """Makes a CatalogueFitter for `load_toolset(context)`."""
    del context
    return fit_source_catalogues
