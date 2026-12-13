"""The recipes of the dev question set: each computes the values of one answer from the Train sources and records
the locators it read, as evidence. Moved out of devset.py (review, 15.11.2026), together with the changes approved
in that review, such as the public read_cell and the file name passed to the readers for their messages.
"""

import re
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from genai_skopje.dataset import DataError, Source
from genai_skopje.geo import polygon_area, wgs84_to_bng
# The CSV and GeoJSON readers of the dev set moved into the package (package B1a, 15.11.2026).
from genai_skopje.readers.jsondoc import geojson_features
from genai_skopje.readers.tables import records
from genai_skopje import sheets
from genai_skopje.sources import source_path

VALUE_MODES = ("stored", "displayed")
# The shorthand of the England bus workbooks for "no number here": not applicable, confidential, not available.
MARKERS = ("[z]", "[x]", "[c]")
NOTES_SHEET = "Notes"
KEY_FIELD = "reference"
SQUARE_METRES_PER_HECTARE = 10_000
# "*.column" in a GeoPackage key: the column of its only feature table.
ONLY_FEATURE_TABLE = "*"
# The Train contexts ask for two decimals unless the question says otherwise.
LARGEST_DECIMALS = 2
# The Liverpool files: ISO dates in the order register CSV, day/month/year with a time in the GeoJSON (15.11.2026).
DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y %H:%M:%S")
# A displayed number: "2,198", "22.3", "-5"; never "25%" or "[z]".
_DISPLAYED_NUMBER = re.compile(r"-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?")


class SpecError(Exception):
    """The question spec is malformed or asks for something the rules forbid."""


@dataclass(frozen=True)
class Outcome:
    """A recipe's result: the values for the answer template, the locators it read and their raw cell values."""
    values: dict
    kind: str
    evidence: tuple[str, ...]
    raw: tuple[str, ...]
    template: str | None = None


@dataclass
class _Reading:
    data_dir: Path
    manifest: dict[str, Source]
    source_ids: tuple[str, ...]
    mode: str | None
    evidence: list[str] = field(default_factory=list)
    raw: list[str] = field(default_factory=list)
    kind: str = ""
    template: str | None = None

    def path(self, source_id: str) -> Path:
        # The evidence must cite the question's own sources (load_dev checks it too).
        if source_id not in self.source_ids:
            raise SpecError(f"the recipe reads {source_id}, which is not among the question's sources.")
        return source_path(self.data_dir, self.manifest[source_id])

    def cite(self, locator: str) -> None:
        if locator not in self.evidence:
            self.evidence.append(locator)

    def read(self, params: dict, cell: str | dict) -> tuple[str, str, float | None, str | None]:
        """(source ID, locator, stored, displayed) of a cell given as "A1" (on the question's source and sheet) or
        as {source, sheet, cell}."""
        where = cell if isinstance(cell, dict) else {"cell": cell}
        source, sheet, ref = where.get("source", params["source"]), where.get("sheet", params["sheet"]), where["cell"]
        stored, shown = read_cell(self.path(source), sheet, ref)
        locator = f"{self.manifest[source].original_file}, sheet {sheet}, cell {ref.upper()}"
        self.cite(locator)
        self.raw.append(f"{locator}: stored {stored!r}, displayed {shown!r}")
        return source, locator, stored, shown

    def number(self, params: dict, cell: str | dict) -> float:
        source, locator, stored, shown = self.read(params, cell)
        name = self.manifest[source].original_file
        if self.mode not in VALUE_MODES:
            raise SpecError(f"{name}: the case has no values mode (stored or displayed) for its cells.")
        if self.mode == "displayed" and Path(name).suffix.lower() != ".ods":
            raise SpecError(f"{name}: displayed values are read from .ods workbooks only.")
        value = stored if self.mode == "stored" else _displayed_number(shown)
        if value is None:
            raise DataError(f"{locator} shows {shown!r}, not a number.")
        return value


def read_cell(path: Path, sheet: str, ref: str) -> tuple[float | None, str | None]:
    """sheets.read_cell, moved into the package (package B1b, 15.11.2026); a malformed reference is a SpecError."""
    try:
        return sheets.read_cell(path, sheet, ref)
    except ValueError as error:
        # A reference such as "C0" is a mistake in the spec (review, 15.11.2026).
        raise SpecError(str(error)) from error


def note_text(path: Path, sheet: str, note: int) -> str | None:
    """sheets.note_text over the cells of one sheet of a workbook file."""
    return sheets.note_text(lambda ref: read_cell(path, sheet, ref)[1], note)


def _marker(reading: _Reading, params: dict) -> dict:
    markers: list[str] = []
    for cell in params["cells"]:
        _, locator, stored, shown = reading.read(params, cell)
        if stored is not None:
            raise DataError(f"{locator} holds the number {stored:g}, not a marker.")
        if shown not in MARKERS:
            raise DataError(f"{locator} shows {shown!r}, not a marker.")
        markers += [shown] if shown not in markers else []
    source, name = params["source"], reading.manifest[params["source"]].original_file
    # Train cites the header row that explains the shorthand (review, 15.11.2026).
    for row in params.get("rows", []):
        locator = f"{name}, {params['sheet']} row {row}"
        if not row_filled(reading.path(source), params["sheet"], row):
            raise DataError(f"{locator} is empty in column A.")
        reading.cite(locator)
    note = params["note"]
    text = _cite_note(reading, source, params.get("notes_sheet", NOTES_SHEET), note)
    return {"marker": " and ".join(markers), "note": note, "note_text": text}


def row_filled(path: Path, sheet: str, row: int) -> bool:
    """A cited row holds something in column A, where these workbooks write their headers and notes."""
    stored, shown = read_cell(path, sheet, f"A{row}")
    return stored is not None or bool(shown)


def _cite_note(reading: _Reading, source: str, sheet: str, note: int) -> str:
    name = reading.manifest[source].original_file
    text = note_text(reading.path(source), sheet, note)
    if text is None:
        raise DataError(f"{name} has no note {note} in sheet {sheet}.")
    reading.cite(f"{name}, {sheet}, note {note}")
    return text


def _cite_notes(reading: _Reading, params: dict) -> None:
    # Any recipe may cite notes of a Notes sheet, e.g. the method behind a per-unit estimate, as Train evidence does
    # (review, 15.11.2026). A note is a number on the recipe's source, or {source, note, sheet}.
    notes = params.get("notes", [])
    if not isinstance(notes, list):
        raise SpecError("notes must be a list of note numbers or {source, note, sheet} tables.")
    for item in notes:
        where = item if isinstance(item, dict) else {"note": item}
        source = where.get("source", params.get("source"))
        if source is None:
            # A set recipe has its sources on its sides, not one of its own (review, 15.11.2026).
            raise SpecError(f"note {where['note']} needs a source: the recipe has none of its own.")
        _cite_note(reading, source, where.get("sheet", NOTES_SHEET), where["note"])


def _only(reading: _Reading, name: str, where: str, found: list[dict]) -> dict:
    # A key that names two records does not say which one the question means (15.11.2026).
    if not found:
        raise DataError(f"{name} has no record with {where}.")
    if len(found) > 1:
        raise DataError(f"{name} has {len(found)} records with {where}.")
    reading.cite(f"{name}, {where}")
    return found[0]


def _record(reading: _Reading, source: str, field_name: str, key: str) -> tuple[str, str, dict]:
    """(file name, field prefix, the one record whose field equals key)."""
    name = reading.manifest[source].original_file
    prefix, rows = records(reading.path(source), name)
    return name, prefix, _only(reading, name, f"{prefix}{field_name}={key}",
                               [row for row in rows if row.get(field_name) == key])


def column(path: Path, file: str, name: str) -> tuple[str, list]:
    """(locator name, values) of a key column: a CSV column, a GeoJSON property or a GeoPackage "table.column"."""
    if path.suffix.lower() == ".gpkg":
        return name, _gpkg_column(path, file, name)
    prefix, rows = records(path, file)
    if not any(name in row for row in rows):
        raise DataError(f"{file} has no column {prefix}{name}.")
    return prefix + name, [row.get(name) for row in rows]


def _gpkg_column(path: Path, file: str, name: str) -> list:
    table, _, field_name = name.rpartition(".")
    # Read only: the source files are never changed (CLAUDE.md, 15.11.2026).
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            tables = {row[0] for row in db.execute("select name from sqlite_master where type = 'table'")}
            if table == ONLY_FEATURE_TABLE:
                table = _feature_table(db, tables, file)
            fields = {row[1] for row in db.execute(f'pragma table_info("{table}")')} if table in tables else set()
            if field_name not in fields:
                raise DataError(f"{file} has no column {name}.")
            # The names were checked against the schema above, so quoting them is safe.
            return [row[0] for row in db.execute(f'select "{field_name}" from "{table}"')]
    except sqlite3.DatabaseError as error:
        raise DataError(f"{file} cannot be read as a GeoPackage: {error}") from error


def _feature_table(db: sqlite3.Connection, tables: set[str], file: str) -> str:
    # A table name can be a brand name, which never goes into our code or spec; "*" reads it from the file
    # (review, 15.11.2026).
    query = "select table_name from gpkg_contents where data_type = 'features'"
    found = [row[0] for row in db.execute(query)] if "gpkg_contents" in tables else []
    if len(found) != 1:
        raise DataError(f"{file} has {len(found)} feature tables; {ONLY_FEATURE_TABLE} needs exactly one.")
    return found[0]


def _set(reading: _Reading, params: dict) -> dict:
    values: dict = {}
    sets: dict[str, set] = {}
    files: dict[str, str] = {}
    for side in ("a", "b"):
        source, key = params[side]["source"], params[side]["key"]
        file = files[side] = reading.manifest[source].original_file
        name, keys = column(reading.path(source), file, key)
        reading.cite(f"{file}, {name} column")
        # An empty CSV cell and a GeoJSON or SQL null are both a missing key, kept out of the sets (15.11.2026).
        present = Counter(k for k in keys if k not in (None, ""))
        if not present:
            raise DataError(f"{file} has no keys in {name}.")
        sets[side] = set(present)
        duplicates = {k for k, times in present.items() if times > 1}
        values |= {f"count_{side}": len(keys), f"nulls_{side}": len(keys) - present.total(),
                   f"duplicates_{side}": _listed(duplicates), f"n_duplicates_{side}": len(duplicates)}
    # CSV text "1" never equals a GeoPackage integer 1: every key would differ silently (review, 15.11.2026).
    types = {side: ", ".join(sorted({type(k).__name__ for k in keys})) for side, keys in sets.items()}
    if types["a"] != types["b"]:
        raise DataError(f"set: the keys are {types['a']} in {files['a']} but {types['b']} in {files['b']}.")
    only_a, only_b = sets["a"] - sets["b"], sets["b"] - sets["a"]
    return values | {"only_a": _listed(only_a), "only_b": _listed(only_b),
                     "n_only_a": len(only_a), "n_only_b": len(only_b)}


def _listed(keys: set) -> str:
    return ", ".join(sorted(map(str, keys))) or "none"


def _area(reading: _Reading, params: dict) -> dict:
    source, reference, key_field = params["source"], params["reference"], params.get("key_field", KEY_FIELD)
    name, where = reading.manifest[source].original_file, f"properties.{key_field}={reference}"
    found = [f for f in geojson_features(reading.path(source), name) if f["properties"].get(key_field) == reference]
    geometry = _only(reading, name, where, found)["geometry"] or {"type": "None"}
    if geometry["type"] != "Polygon":
        raise DataError(f"{name}, {where} is a {geometry['type']}, not a Polygon.")
    # GeoJSON is WGS84 longitude/latitude (RFC 7946); the Train case asks for British National Grid metres.
    rings = [[wgs84_to_bng(point[0], point[1]) for point in ring] for ring in geometry["coordinates"]]
    return {"reference": reference, "hectares": polygon_area(rings) / SQUARE_METRES_PER_HECTARE}


def _date(reading: _Reading, params: dict) -> dict:
    key, start, end, key_field = params["key"], params["start"], params["end"], params.get("key_field", KEY_FIELD)
    name, prefix, record = _record(reading, params["source"], key_field, key)
    for date_field in (start, end):
        reading.cite(f"{name}, {prefix}{date_field} column")
    where = f"{name}, {prefix}{key_field}={key}"
    # A field the file does not have is a mistake in the spec, not a date that was not recorded (review, 15.11.2026).
    absent = [date_field for date_field in (start, end) if date_field not in record]
    if absent:
        raise DataError(f"{where}: the record has no field {prefix}{absent[0]}.")
    reading.raw.append(f"{where}: {start} {record[start]!r}, {end} {record[end]!r}")
    missing = [date_field for date_field in (start, end) if not record[date_field]]
    if missing:
        if "not_recorded" not in params:
            raise SpecError(f"{key} has no {' and '.join(missing)}; give the question a not_recorded answer.")
        reading.kind, reading.template = "not recorded", params["not_recorded"]
        return {"key": key, "missing": " and ".join(missing)}
    first, last = (_parse_date(record[date_field], f"{where}: {date_field}") for date_field in (start, end))
    if last < first:
        raise DataError(f"{where}: {end} {last} is before {start} {first}.")
    # Calendar days without the start day: 20 April to 25 May is 35 (Train case, 15.11.2026).
    return {"key": key, "start": first, "end": last, "days": (last - first).days,
            "start_text": f"{first.day} {first:%B %Y}", "end_text": f"{last.day} {last:%B %Y}"}


def _parse_date(text: str, where: str) -> date:
    for pattern in DATE_FORMATS:
        try:
            return datetime.strptime(text.strip(), pattern).date()
        except ValueError:
            pass
    raise DataError(f"{where} {text!r} is not a date in a known format.")


def _displayed_number(shown: str) -> float | None:
    # The England bus workbooks show "2,198" for a stored 2197.786...; the Train answers use the shown number
    # (Train case context, 15.11.2026).
    text = shown.strip()
    return float(text.replace(",", "")) if _DISPLAYED_NUMBER.fullmatch(text) else None


# Measure -> (its cells in order, the name of its result, the computation from the parameters and cell values).
_MEASURES = {
    "difference": (("new", "old"), "difference", lambda p, new, old: new - old),
    "percent_change": (("new", "old"), "percent", lambda p, new, old: 100 * (new - old) / old),
    "share": (("part", "whole"), "share", lambda p, part, whole: 100 * part / whole),
    "ratio_to_base": (("value", "base"), "ratio", lambda p, value, base: 100 * value / base),
    # scale converts units, e.g. 1000 for kilometres in billions per journeys in millions (15.11.2026).
    "per_unit": (("total", "count"), "per_unit", lambda p, total, count: total * p.get("scale", 1) / count),
}
# "Which is largest" also compares plain cells.
_LARGEST_MEASURES = _MEASURES | {"value": (("value",), "value", lambda p, value: value)}


def _compute(reading: _Reading, params: dict, measure: str, cells: list) -> dict:
    names, result, compute = _LARGEST_MEASURES[measure]
    values = {name: reading.number(params, cell) for name, cell in zip(names, cells)}
    try:
        return values | {result: compute(params, *values.values())}
    except ZeroDivisionError:
        raise DataError(f"recipe {reading.kind} divides by zero: {', '.join(reading.evidence)}.") from None


def _measure(name: str) -> tuple:
    cells = _MEASURES[name][0]
    return (lambda reading, params: _compute(reading, params, name, [params[c] for c in cells]),
            ("source", "sheet") + cells)


def _largest(reading: _Reading, params: dict) -> dict:
    measure = params.get("measure", "value")
    if measure not in _LARGEST_MEASURES:
        raise SpecError(f"largest: unknown measure '{measure}'.")
    if not isinstance(params["items"], dict):
        raise SpecError("largest: items must be a table of name = cells.")
    if not params["items"]:
        raise SpecError("largest needs at least one item to compare.")
    names, result, _ = _LARGEST_MEASURES[measure]
    scores = {}
    for item, cells in params["items"].items():
        if len(cells) != len(names):
            raise SpecError(f"largest: item {item} needs {len(names)} cell(s) for {measure}, not {len(cells)}.")
        scores[item] = _compute(reading, params, measure, cells)[result]
    (first, top), *rest = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    # An answer must name one winner; values that look the same at the reported decimals are a tie, and a tie
    # needs another question (review, 15.11.2026).
    decimals = params.get("decimals", LARGEST_DECIMALS)
    tied = [item for item, value in rest if round(value, decimals) == round(top, decimals)]
    if tied:
        raise SpecError(f"largest: {' and '.join([first] + tied)} tie at {top:.{decimals}f} ({decimals} decimals).")
    return {"name": first, "value": top}


def _pp_difference(reading: _Reading, params: dict) -> dict:
    share_a, share_b = (_compute(reading, params, "share", [params[part], params[whole]])["share"]
                        for part, whole in (("part_a", "whole_a"), ("part_b", "whole_b")))
    return {"share_a": share_a, "share_b": share_b, "pp": share_a - share_b}


# Recipe name -> (function, required parameters).
RECIPES = {name: _measure(name) for name in _MEASURES} | {
    "pp_difference": (_pp_difference, ("source", "sheet", "part_a", "whole_a", "part_b", "whole_b")),
    "largest": (_largest, ("source", "sheet", "items")),
    "marker": (_marker, ("source", "sheet", "cells", "note")),
    "date": (_date, ("source", "key", "start", "end")),
    "area": (_area, ("source", "reference")),
    "set": (_set, ("a", "b")),
}


def run_recipe(name: str, params: dict, data_dir: Path, manifest: dict[str, Source], source_ids: tuple[str, ...],
               mode: str | None) -> Outcome:
    reading = _Reading(data_dir, manifest, source_ids, mode, kind=name)
    values = RECIPES[name][0](reading, params)
    _cite_notes(reading, params)
    return Outcome(values, reading.kind, tuple(reading.evidence), tuple(reading.raw), reading.template)
