"""Cached per-source SQLite materialization for tabular open-data formats (Round 001).

Materializes CSV/TSV/GTFS text tables, GTFS/tabular ZIP archives, SQLite databases, GeoPackages, GeoJSON feature
properties, JSON record arrays, and XLSX/ODS workbooks into one read-only cached SQLite database per source using
only Python's standard library `sqlite3` and existing project readers. Non-tabular sources return zero tables so the
caller keeps them visible as document sources.
"""

import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Source
from genai_skopje.locators import SheetRow, can_format
from genai_skopje.packing.workbook import _rows as workbook_rows
from genai_skopje.packing.workbook import row_cells, shown
from genai_skopje.readers import Input, Piece, ReadError
from genai_skopje.readers.archive import (_Budget, _PathRegistry, _prepare_member, _validate_archive_infos)
from genai_skopje.readers.dispatch import choose_reader, source_input
from genai_skopje.readers.jsondoc import _features, is_geojson, is_records, load_json
from genai_skopje.readers.jsonstream import _Stream, _items
from genai_skopje.readers.sqlite import (_gpkg_geometry_lines, _iter_table_rows, _load_schema, _SqlText, _with_db,
                                         _decode_text)
from genai_skopje.readers.tables import _rows as table_rows
from genai_skopje.readers.xlsx import column_number
from genai_skopje.readers.ziplimits import SafeZip
from genai_skopje.sql.geometry import (GeomMetrics, geojson_metrics, gpkg_wkb_metrics, is_wkt_sample, merge_bboxes,
                                       normalize_crs_link, resolve_layer_crs, wkt_metrics, wkt_srid)
from genai_skopje.tools.catalogue import WorkbookCatalogue, WorkbookCollector, workbook_meta
from genai_skopje.tools.config import ToolSettings

SQL_STORE_VERSION = 17
_DEFAULT_MAX_VALUE_BYTES = 65536
_DEFAULT_WKT_SNIFF_ROWS = 50
_DEFAULT_INDEX_MIN_ROWS = 2000
_DEFAULT_INDEX_MAX_COLS = 6
_DEFAULT_INDEX_LARGE_ROWS = 250000
_DEFAULT_INDEX_LARGE_MAX_COLS = 3
_DEFAULT_KEY_EXACT_NAMES = ("id",)
_DEFAULT_KEY_SUFFIXES = ("_id", "_code", "_key", "_no", "_num", "_ref", "_sec")
_DEFAULT_KEY_PREFIXES = ("id_", "num_", "cod_")
_DEFAULT_IFC_MAX_ENTITIES = 200000
_DEFAULT_IFC_MAX_PROPERTIES = 500000
_DEFAULT_IFC_MAX_QUANTITIES = 500000
_DEFAULT_IFC_MAX_RELATIONS = 500000
_BATCH_SIZE = 2000
_MAX_IDENT_LEN = 60
_MAX_BLOCK_TITLE_CHARS = 80
_MAX_TRAILING_TITLE_ROWS = 2
_INT_MIN, _INT_MAX = -(1 << 63), (1 << 63) - 1
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")
_STRICT_INT = re.compile(r"^[+-]?(?:0|[1-9]\d*)$")
_STRICT_FLOAT = re.compile(r"^[+-]?(?:(?:0|[1-9]\d*)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$")
_LEADING_ZERO = re.compile(r"^[+-]?0\d+$")
_EN_THOUS_INT = re.compile(r"^[+-]?[1-9]\d{0,2}(?:[,\u00a0\u202f ]\d{3})+$")
_EN_THOUS_FLOAT = re.compile(r"^[+-]?[1-9]\d{0,2}(?:[,\u00a0\u202f ]\d{3})+\.\d+$")
_AMBIG_DOT3 = re.compile(r"^[+-]?[1-9]\d{0,2}\.\d{3}$")
_EU_THOUS_INT = re.compile(r"^[+-]?[1-9]\d{0,2}(?:\.\d{3}){2,}$")
_EU_DEC = re.compile(r"^[+-]?(?:[1-9]\d{0,2}(?:[.\u00a0\u202f ]\d{3})+|\d+),\d+$")
_ISO_DATE_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?$|^\d{2}:\d{2}:\d{2}$")
_HMS_TIME_RE = re.compile(r"^(\d{1,3}):([0-5]\d):([0-5]\d)$")
_ASCII_DIGITS_RE = re.compile(r"[0-9]+")
_BRACKET_MARKER_RE = re.compile(r"^(?:\[[^\]]+\]\s*)+$")
_WHOLE_MARKER_RE = re.compile(r"^(?:\[[^\]]{1,20}\]|\*{1,3}|[†‡¹²³⁴⁵⁶⁷⁸⁹⁰])+$")
_EN_STRIP = str.maketrans("", "", ", \u00a0\u202f")
_EU_STRIP = str.maketrans("", "", ". \u00a0\u202f")
_MISSING_SENTINELS = frozenset({
    "na", "n/a", "nan", "null", "none", "-", "--", "..", "...", "[z]", "[x]", "[c]", "[u]", "[r]", "*",
})
_GEOM_UNITS = {"geom_area_m2": "m2", "geom_length_m": "m"}
# Package B (25.11.2026): a date written day-first or month-first, with one separator and a 4-digit year, and an
# optional time; the unit of its ISO companion column names the order it was read in.
_DM_DATE_RE = re.compile(r"^(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$")
ISO_DATE_UNITS = {"iso_date_dmy": "day-first", "iso_date_mdy": "month-first"}
_DIGITS = "0123456789"


def _compute_code_fingerprint(
    extra_paths: tuple[Path, ...] = (), *, pkg_root: Path | None = None,
) -> str:
    hasher = hashlib.sha256()
    root = Path(__file__).resolve().parent.parent if pkg_root is None else pkg_root
    for path in sorted((*root.rglob("*.py"), root / "sql" / "epsg_crs.toml")):
        rel = path.relative_to(root).as_posix()
        hasher.update(rel.encode("utf-8"))
        hasher.update(path.read_bytes())
    for path in extra_paths:
        if path.is_file():  # pragma: no branch
            hasher.update(path.name.encode("utf-8"))
            hasher.update(path.read_bytes())
    return hasher.hexdigest()[:16]


_CODE_FINGERPRINT = _compute_code_fingerprint()
_SQL_KEYWORDS = frozenset({
    "add", "all", "alter", "and", "as", "asc", "between", "by", "case", "check", "column", "commit", "constraint",
    "create", "cross", "default", "delete", "desc", "distinct", "drop", "else", "end", "except", "exists", "foreign",
    "from", "full", "group", "having", "in", "index", "inner", "insert", "intersect", "into", "is", "join", "key",
    "left", "like", "limit", "not", "null", "offset", "on", "or", "order", "outer", "primary", "references", "right",
    "select", "set", "table", "then", "to", "union", "unique", "update", "using", "values", "when", "where", "with",
})
_META_DDL = """
CREATE TABLE _sql_meta (
    table_name TEXT PRIMARY KEY,
    original_name TEXT NOT NULL,
    locator_kind TEXT NOT NULL,
    member_path TEXT NOT NULL,
    sheet_name TEXT NOT NULL,
    pointer_prefix TEXT NOT NULL,
    row_count INTEGER NOT NULL,
    sample_row INTEGER NOT NULL,
    sample_cell TEXT NOT NULL,
    title TEXT NOT NULL,
    unit TEXT NOT NULL,
    columns_json TEXT NOT NULL
)
"""
_SOURCE_META_DDL = "CREATE TABLE _sql_source (has_documents INTEGER NOT NULL)"


@dataclass(frozen=True)
class ColumnMeta:
    name: str
    sql_type: str
    original: str = ""
    unit: str = ""


@dataclass(frozen=True)
class TableMeta:
    name: str
    original_name: str
    locator_kind: str
    row_count: int
    columns: tuple[ColumnMeta, ...]
    member_path: str = ""
    sheet_name: str = ""
    pointer_prefix: tuple[str, ...] = ()
    sample_row: int = 1
    sample_cell: str = ""
    title: str = ""
    unit: str = ""


@dataclass(frozen=True)
class SourceSql:
    source_id: str
    original_file: str
    reader: str
    db_path: Path | None
    tables: tuple[TableMeta, ...]
    has_documents: bool = False


def sanitize_ident(raw: str, fallback: str = "col") -> str:
    """Converts an arbitrary label into a safe, unquoted-friendly lowercase SQLite identifier (folding Latin accents)."""
    folded = "".join(ch for ch in unicodedata.normalize("NFKD", raw) if unicodedata.category(ch) != "Mn")
    cleaned = _NON_ALNUM.sub("_", folded.replace("%", " pct ").strip()).strip("_").lower()
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"c_{cleaned}"
    if cleaned in _SQL_KEYWORDS:
        cleaned = f"{cleaned}_col"
    return cleaned[:_MAX_IDENT_LEN].rstrip("_") or fallback


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _unique_name(raw: str, used: set[str], fallback: str = "col") -> str:
    base = sanitize_ident(raw, fallback)
    cand = base
    n = 2
    while cand in used:
        suffix = f"_{n}"
        cand = f"{base[:_MAX_IDENT_LEN - len(suffix)]}{suffix}"
        n += 1
    used.add(cand)
    return cand


class _ColAnalyzer:
    """O(1)-memory full-column type, numeric-locale, and HH:MM:SS time analyzer across all rows."""

    __slots__ = (
        "non_empty", "failed", "saw_float", "saw_en_dot",
        "saw_en_thous", "saw_ambig_comma3", "saw_ambig_dot3", "saw_eu_thous", "saw_eu_dec",
        "hms_ok", "hms_count", "max_str_len",
    )

    def __init__(self) -> None:
        self.non_empty = 0
        self.failed = False
        self.saw_float = False
        self.saw_en_dot = False
        self.saw_en_thous = False
        self.saw_ambig_comma3 = False
        self.saw_ambig_dot3 = False
        self.saw_eu_thous = False
        self.saw_eu_dec = False
        self.hms_ok = True
        self.hms_count = 0
        self.max_str_len = 0

    def feed(self, val: object) -> None:
        if val is None:
            return
        if isinstance(val, str):
            s_trim = val.strip()
            if s_trim and s_trim.lower() not in _MISSING_SENTINELS:
                if len(s_trim) > self.max_str_len:
                    self.max_str_len = len(s_trim)
                if self.hms_ok:
                    if ":" in s_trim and 7 <= len(s_trim) <= 9 and _HMS_TIME_RE.fullmatch(s_trim):
                        self.hms_count += 1
                    else:
                        self.hms_ok = False
        elif not isinstance(val, bool):
            self.hms_ok = False
        if self.failed:
            return
        if isinstance(val, bool):
            self.failed = True
            self.hms_ok = False
            return
        if isinstance(val, int):
            self.non_empty += 1
            if not (_INT_MIN <= val <= _INT_MAX):
                self.saw_float = True
            return
        if isinstance(val, float):
            self.non_empty += 1
            if not math.isfinite(val):
                self.failed = True
            else:
                self.saw_float = True
                self.saw_en_dot = True
            return
        text = str(val).strip()
        if not text or text.lower() in _MISSING_SENTINELS:
            return
        self.non_empty += 1
        if _LEADING_ZERO.fullmatch(text):
            self.failed = True
            return
        if _STRICT_INT.fullmatch(text):
            if not (_INT_MIN <= int(text) <= _INT_MAX):
                self.saw_float = True
            return
        if _EU_THOUS_INT.fullmatch(text):
            self.saw_eu_thous = True
            return
        if _AMBIG_DOT3.fullmatch(text):
            self.saw_ambig_dot3 = True
            return
        if _STRICT_FLOAT.fullmatch(text):
            if not math.isfinite(float(text)):
                self.failed = True
                return
            self.saw_float = True
            if "." in text:
                self.saw_en_dot = True
            return
        if _EN_THOUS_FLOAT.fullmatch(text):
            self.saw_en_thous = True
            self.saw_en_dot = True
            self.saw_float = True
            return
        if _EN_THOUS_INT.fullmatch(text):
            if "," in text and text.count(",") == 1 and " " not in text and "\u00a0" not in text and "\u202f" not in text:
                self.saw_ambig_comma3 = True
            else:
                self.saw_en_thous = True
            return
        if _EU_DEC.fullmatch(text):
            self.saw_eu_dec = True
            return
        self.failed = True

    def is_hms_time(self) -> bool:
        return self.hms_ok and self.hms_count > 0

    def finish(self) -> tuple[str, str]:
        if self.failed or self.non_empty == 0:
            return "TEXT", ""
        if self.saw_eu_dec:
            if self.saw_en_dot or self.saw_en_thous:
                return "TEXT", ""
            return "REAL", "eu"
        if self.saw_eu_thous:
            if self.saw_en_dot or self.saw_en_thous or self.saw_ambig_comma3 or self.saw_float:
                return "TEXT", ""
            return "INTEGER", "eu"
        if self.saw_ambig_dot3:
            if self.saw_en_dot or self.saw_en_thous:
                return "REAL", ("en" if self.saw_en_thous else "")
            return "TEXT", "ambig_dot3"
        if self.saw_ambig_comma3:
            if self.saw_en_thous:
                return ("REAL" if self.saw_float else "INTEGER"), "en"
            return "TEXT", "ambig_comma3"
        if self.saw_en_thous:
            return ("REAL" if self.saw_float else "INTEGER"), "en"
        return ("REAL" if self.saw_float else "INTEGER"), ""


def parse_hms_seconds(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip()
    if ":" not in s or not (7 <= len(s) <= 9):
        return None
    parts = s.split(":")
    if len(parts) != 3 or not (parts[0].isdigit() and len(parts[1]) == 2 and parts[1].isdigit()
                               and len(parts[2]) == 2 and parts[2].isdigit()):
        return None
    mm, ss = int(parts[1]), int(parts[2])
    if mm >= 60 or ss >= 60:
        return None
    return int(parts[0]) * 3600 + mm * 60 + ss


def _resolve_analyzer_specs(analyzers: Sequence[_ColAnalyzer]) -> tuple[list[str], list[str], list[str]]:
    """Resolves `(sql_types, styles, unit_hints)` per column without cross-column locale assumptions."""
    types: list[str] = []
    styles: list[str] = []
    units: list[str] = []
    for an in analyzers:
        t, st = an.finish()
        if st == "ambig_comma3":
            types.append("TEXT")
            styles.append("")
            units.append("comma_digits")
        elif st == "ambig_dot3":
            types.append("TEXT")
            styles.append("")
            units.append("dot_digits")
        else:
            types.append(t)
            styles.append(st)
            units.append("")
    return types, styles, units


def _is_auto_index_key_col(
    col_name: str,
    exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
) -> bool:
    cn = col_name.lower()
    return cn in exact_names or cn.endswith(suffixes) or cn.startswith(prefixes)


def _create_auto_indexes(
    conn: sqlite3.Connection,
    table_name: str,
    cols_meta: Sequence[ColumnMeta],
    max_lens: Mapping[str, int],
    row_count: int,
    *,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    gtfs_indexes: bool = True,
) -> None:
    gtfs_skip: frozenset[str] = frozenset()
    if gtfs_indexes:
        from genai_skopje.sql.shape import GTFS_JOIN_KEY_SET
        if any(c.name.lower() in GTFS_JOIN_KEY_SET for c in cols_meta):
            gtfs_skip = GTFS_JOIN_KEY_SET
    created = 0
    if index_max_cols > 0 and row_count >= min(index_min_rows, 50):
        key_cols: list[tuple[int, ColumnMeta]] = []
        for pos, col in enumerate(cols_meta):
            cn = col.name.lower()
            if cn in gtfs_skip or not _is_auto_index_key_col(cn, key_exact_names, key_suffixes, key_prefixes):
                continue
            if col.sql_type == "TEXT" and max_lens.get(col.name, 0) > 80:
                continue
            if row_count < index_min_rows and not cn.endswith("_id"):
                continue
            key_cols.append((pos, col))
        cap_cols = min(index_max_cols, index_large_max_cols) if row_count > index_large_rows else index_max_cols
        for pos, col in key_cols[:cap_cols]:
            idx_name = sanitize_ident(f"idx_{table_name}_{pos}_{col.name}", f"idx_{pos}")
            qcol = _quote(col.name)
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS {_quote(idx_name)} ON {_quote(table_name)} ({qcol}) WHERE {qcol} IS NOT NULL"
            )
            created += 1
    if gtfs_skip:
        from genai_skopje.sql.shape import create_gtfs_indexes
        create_gtfs_indexes(conn, table_name, cols_meta)
    elif created and row_count <= index_large_rows:
        conn.execute(f"ANALYZE {_quote(table_name)}")


def _infer_sql_type(samples: list[object]) -> str:
    an = _ColAnalyzer()
    for val in samples:
        an.feed(val)
    return an.finish()[0]


def _safe_utf8(text: str) -> str:
    return text if text.isascii() else text.encode("utf-8", errors="replace").decode("utf-8")


def _truncate_text_bytes(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text if text.isascii() else raw.decode("utf-8")
    suffix = f"… [truncated {len(raw)} bytes]"
    sfx_bytes = suffix.encode("utf-8")
    keep = max(0, max_bytes - len(sfx_bytes))
    head = raw[:keep].decode("utf-8", errors="ignore")
    return head + suffix


def _coerce_value(val: object, sql_type: str, *, style: str = "",
                  max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES) -> object:
    if val is None:
        return None
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, int):
        if sql_type == "INTEGER" and _INT_MIN <= val <= _INT_MAX:
            return val
        if sql_type == "REAL":
            return float(val)
        return _truncate_text_bytes(str(val), max_value_bytes)
    if isinstance(val, float):
        if not math.isfinite(val):
            return _truncate_text_bytes(str(val), max_value_bytes)
        if sql_type == "TEXT":
            return _truncate_text_bytes(str(val), max_value_bytes)
        return val
    text = str(val).strip()
    if not text:
        return None
    if sql_type in ("INTEGER", "REAL") and text.lower() in _MISSING_SENTINELS:
        return None
    cleaned = text
    if style == "en":
        cleaned = text.translate(_EN_STRIP)
    elif style == "eu":
        cleaned = text.translate(_EU_STRIP).replace(",", ".")
    if sql_type == "INTEGER" and _STRICT_INT.fullmatch(cleaned):
        num = int(cleaned)
        if _INT_MIN <= num <= _INT_MAX:
            return num
    if sql_type == "REAL" and _STRICT_FLOAT.fullmatch(cleaned):
        fval = float(cleaned)
        if math.isfinite(fval):
            return fval
    return _truncate_text_bytes(text, max_value_bytes)


def _columns_json(columns: Sequence[ColumnMeta]) -> str:
    return json.dumps([[c.name, c.sql_type, _safe_utf8(c.original), _safe_utf8(c.unit)] for c in columns],
                      ensure_ascii=False)


def _write_meta(conn: sqlite3.Connection, meta: TableMeta) -> None:
    ptr_payload = [_safe_utf8(p) for p in meta.pointer_prefix]
    conn.execute(
        "INSERT INTO _sql_meta VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            meta.name, _safe_utf8(meta.original_name), meta.locator_kind, _safe_utf8(meta.member_path),
            _safe_utf8(meta.sheet_name), json.dumps(ptr_payload, ensure_ascii=False), meta.row_count,
            meta.sample_row, _safe_utf8(meta.sample_cell), _safe_utf8(meta.title), _safe_utf8(meta.unit),
            _columns_json(meta.columns),
        ),
    )


def _read_meta(db_path: Path) -> tuple[tuple[TableMeta, ...], bool]:
    with closing(sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)) as conn:
        rows = conn.execute(
            "SELECT table_name, original_name, locator_kind, member_path, sheet_name, pointer_prefix, "
            "row_count, sample_row, sample_cell, title, unit, columns_json FROM _sql_meta ORDER BY rowid"
        ).fetchall()
        flag_row = conn.execute("SELECT has_documents FROM _sql_source LIMIT 1").fetchone()
    tables: list[TableMeta] = []
    for row in rows:
        cols = tuple(ColumnMeta(c[0], c[1], c[2], c[3]) for c in json.loads(row[11]))
        tables.append(TableMeta(
            name=row[0], original_name=row[1], locator_kind=row[2], member_path=row[3], sheet_name=row[4],
            pointer_prefix=tuple(json.loads(row[5])), row_count=row[6], sample_row=row[7], sample_cell=row[8],
            title=row[9], unit=row[10], columns=cols,
        ))
    return tuple(tables), bool(flag_row and flag_row[0])


def _date_parts(text: str, order: str) -> str | None:
    """`text` as an ISO date (and time) read in `order` ("dmy" or "mdy"); None when it is no such valid date."""
    match = _DM_DATE_RE.fullmatch(text)
    if match is None:
        return None
    first, second, year = int(match[1]), int(match[3]), int(match[4])
    day, month = (first, second) if order == "dmy" else (second, first)
    try:
        when = date(year, month, day)
    except ValueError:
        return None
    if match[5] is None:
        return when.isoformat()
    hour, minute, sec = int(match[5]), int(match[6]), match[7]
    if hour > 23 or minute > 59 or (sec is not None and int(sec) > 59):
        return None
    return f"{when.isoformat()} {hour:02d}:{minute:02d}" + (f":{sec}" if sec is not None else "")


def _date_order(values: Iterator[object]) -> str | None:
    """The one order every value of a column is a valid date in: "dmy" when some first part is above 12, "mdy" when
    some second part is; None when a value is no such date, the separators differ, or neither or both orders show."""
    texts: list[str] = []
    sep = ""
    day_first = month_first = False
    for val in values:
        if not isinstance(val, str):
            return None
        text = val.strip()
        if text.lower() in _MISSING_SENTINELS:
            continue
        match = _DM_DATE_RE.fullmatch(text)
        if match is None or (sep and match[2] != sep):
            return None
        sep = match[2]
        day_first = day_first or int(match[1]) > 12
        month_first = month_first or int(match[3]) > 12
        texts.append(text)
    if day_first == month_first:
        return None
    order = "dmy" if day_first else "mdy"
    return order if all(_date_parts(text, order) is not None for text in texts) else None


def _add_iso_date_columns(conn: sqlite3.Connection, meta: TableMeta) -> TableMeta:
    """Adds `<name>_iso` (YYYY-MM-DD, and the time when there is one) after the columns of `meta` for each TEXT column
    whose every value is a date in one unambiguous order (package B, 25.11.2026); the original column stays."""
    table = _quote(meta.name)
    used = {c.name for c in meta.columns}
    added: list[ColumnMeta] = []
    for col in meta.columns:
        if col.sql_type != "TEXT" or col.name == "_row":
            continue
        cursor = conn.execute(f"SELECT DISTINCT {_quote(col.name)} FROM {table} WHERE {_quote(col.name)} IS NOT NULL")
        order = _date_order(row[0] for row in cursor)
        if order is None:
            continue
        iso_name = _unique_name(f"{col.name}_iso", used)
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {_quote(iso_name)} TEXT")
        conn.execute(f"UPDATE {table} SET {_quote(iso_name)} = _iso_date_{order}({_quote(col.name)})")
        added.append(ColumnMeta(iso_name, "TEXT", f"{col.original or col.name} (ISO)", f"iso_date_{order}"))
    if not added:
        return meta
    updated = replace(meta, columns=(*meta.columns, *added))
    conn.execute("UPDATE _sql_meta SET columns_json = ? WHERE table_name = ?", (_columns_json(updated.columns),
                                                                                 meta.name))
    return updated


def _iso_or_none(order: str) -> Callable[[object], str | None]:
    return lambda val: _date_parts(val.strip(), order) if isinstance(val, str) else None


def _stem(name: str) -> str:
    return Path(name).stem or "table"


def _create_and_stream_rows(
    conn: sqlite3.Connection,
    table_name: str,
    raw_headers: list[str],
    rows_source: Callable[[], Iterator[tuple[int | None, list[object]]]] | Iterator[tuple[int | None, list[object]]],
    *,
    original_name: str,
    locator_kind: str,
    member_path: str = "",
    sheet_name: str = "",
    pointer_prefix: tuple[str, ...] = (),
    title: str = "",
    unit: str = "",
    wkt_detect: bool = False,
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
    wkt_sniff_rows: int = _DEFAULT_WKT_SNIFF_ROWS,
    crs_override: tuple[str, str] | None = None,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    gtfs_indexes: bool = True,
) -> TableMeta | None:
    """Two-pass O(1)-memory table materializer: pass 1 infers exact types over ALL rows; pass 2 streams batches."""
    if callable(rows_source):
        make_iter = rows_source
    else:
        cached_rows = list(rows_source)
        make_iter = lambda: iter(cached_rows)

    width = len(raw_headers)
    analyzers = [_ColAnalyzer() for _ in range(width)]
    wkt_samples: list[list[object]] = [[] for _ in range(width)] if wkt_detect else []
    row_count_pass1 = 0
    sample_row = 1
    saw_real_row = False
    for row_num, vals in make_iter():
        if not saw_real_row and row_num is not None:
            sample_row = row_num
            saw_real_row = True
        row_count_pass1 += 1
        if len(vals) > width:
            for _ in range(len(vals) - width):
                analyzers.append(_ColAnalyzer())
                if wkt_detect:
                    wkt_samples.append([])
            width = len(vals)
        for i, val in enumerate(vals):
            analyzers[i].feed(val)
            if wkt_detect and len(wkt_samples[i]) < wkt_sniff_rows and isinstance(val, str) and val.strip():
                wkt_samples[i].append(val)

    if width == 0:
        return None
    headers = list(raw_headers) + [f"column_{i + 1}" for i in range(len(raw_headers), width)]
    col_types, col_styles, col_unit_hints = _resolve_analyzer_specs(analyzers)

    hms_cols = [i for i in range(width) if col_types[i] == "TEXT" and analyzers[i].is_hms_time()]

    # Detect OGC WKT geometry column (pass 1b if present) and resolve CRS via `resolve_layer_crs` (Rules 1-6).
    wkt_col: int | None = None
    wkt_add_area = False
    wkt_add_len = False
    wkt_layer_bbox: tuple[float, float, float, float] | None = None
    wkt_has_explicit_srid = False
    used_ctx_crs = False
    ctx_crs_label = ""
    if wkt_detect and row_count_pass1 > 0:
        for i in range(width):
            if col_types[i] == "TEXT" and is_wkt_sample(wkt_samples[i]):
                wkt_col = i
                break
        if wkt_col is not None:
            for _, vals in make_iter():
                raw_wkt = str(vals[wkt_col]) if wkt_col < len(vals) and vals[wkt_col] is not None else ""
                if not raw_wkt:
                    continue
                if wkt_srid(raw_wkt) is not None:
                    wkt_has_explicit_srid = True
                m0 = wkt_metrics(raw_wkt)
                if m0 is not None:
                    wkt_layer_bbox = merge_bboxes(wkt_layer_bbox, m0.bbox)
            for _, vals in make_iter():
                raw_wkt = str(vals[wkt_col]) if wkt_col < len(vals) and vals[wkt_col] is not None else ""
                if not raw_wkt:
                    continue
                rsrid = wkt_srid(raw_wkt)
                m0 = wkt_metrics(raw_wkt)
                rdec = resolve_layer_crs(
                    "wkt", source_crs_hint=rsrid, layer_bbox=wkt_layer_bbox, context_crs=crs_override,
                    layer_has_explicit_srid=wkt_has_explicit_srid, row_bbox=m0.bbox if m0 is not None else None,
                )
                if rdec.suppress_metrics:
                    m = replace(m0, area_m2=None, length_m=None) if m0 is not None else None
                else:
                    m = wkt_metrics(raw_wkt, crs_hint=None if rsrid is not None else rdec.crs_hint)
                if m is not None:
                    if m.area_m2 is not None:
                        wkt_add_area = True
                    if m.length_m is not None:
                        wkt_add_len = True
                    if rdec.used_context and (m.area_m2 is not None or m.length_m is not None):
                        used_ctx_crs = True
                        ctx_crs_label = rdec.context_label
                if wkt_add_area and wkt_add_len and (used_ctx_crs or crs_override is None):
                    break
            headers.append("geom_type")
            col_types.append("TEXT")
            col_styles.append("")
            col_unit_hints.append("")
            if wkt_add_area:
                headers.append("geom_area_m2")
                col_types.append("REAL")
                col_styles.append("")
                col_unit_hints.append("")
            if wkt_add_len:
                headers.append("geom_length_m")
                col_types.append("REAL")
                col_styles.append("")
                col_unit_hints.append("")
            for bcol in ("bbox_min_x", "bbox_min_y", "bbox_max_x", "bbox_max_y"):
                headers.append(bcol)
                col_types.append("REAL")
                col_styles.append("")
                col_unit_hints.append("")

    for hi in hms_cols:
        headers.append(f"{headers[hi]}_sec")
        col_types.append("INTEGER")
        col_styles.append("")
        col_unit_hints.append("s")

    base_width = width
    total_width = len(headers)
    used_cols = {"_row"}
    col_names = [_unique_name(h, used_cols, f"col_{i + 1}") for i, h in enumerate(headers)]
    col_defs = ", ".join(["_row INTEGER", *(f"{_quote(c)} {t}" for c, t in zip(col_names, col_types))])
    conn.execute(f"CREATE TABLE {_quote(table_name)} ({col_defs})")
    insert_sql = f"INSERT INTO {_quote(table_name)} VALUES ({', '.join('?' for _ in range(total_width + 1))})"

    count = 0
    batch: list[tuple] = []
    for row_num, vals in make_iter():
        out: list[object] = [row_num]
        for i in range(base_width):
            raw_v = vals[i] if i < len(vals) else None
            out.append(_coerce_value(raw_v, col_types[i], style=col_styles[i], max_value_bytes=max_value_bytes))
        if wkt_col is not None:
            raw_wkt = str(vals[wkt_col]) if wkt_col < len(vals) and vals[wkt_col] is not None else ""
            if raw_wkt:
                rsrid = wkt_srid(raw_wkt)
                m0 = wkt_metrics(raw_wkt)
                rdec = resolve_layer_crs(
                    "wkt", source_crs_hint=rsrid, layer_bbox=wkt_layer_bbox, context_crs=crs_override,
                    layer_has_explicit_srid=wkt_has_explicit_srid, row_bbox=m0.bbox if m0 is not None else None,
                )
                if rdec.suppress_metrics:
                    m = replace(m0, area_m2=None, length_m=None) if m0 is not None else None
                else:
                    m = wkt_metrics(raw_wkt, crs_hint=None if rsrid is not None else rdec.crs_hint)
            else:
                m = None
            out.append(m.geom_type if m else None)
            if wkt_add_area:
                out.append(round(m.area_m2, 4) if (m and m.area_m2 is not None) else None)
            if wkt_add_len:
                out.append(round(m.length_m, 4) if (m and m.length_m is not None) else None)
            out.extend(m.bbox if (m and m.bbox is not None) else (None, None, None, None))
        for hi in hms_cols:
            out.append(parse_hms_seconds(vals[hi] if hi < len(vals) else None))
        batch.append(tuple(out))
        if len(batch) >= _BATCH_SIZE:
            conn.executemany(insert_sql, batch)
            count += len(batch)
            batch = []
    if batch:
        conn.executemany(insert_sql, batch)
        count += len(batch)

    final_title = f"{title} · CRS from context: {ctx_crs_label}".strip(" ·") if used_ctx_crs else title
    cols_meta = (ColumnMeta("_row", "INTEGER", "_row"),) + tuple(
        ColumnMeta(c, t, h, _GEOM_UNITS.get(c, uh)) for c, t, h, uh in zip(col_names, col_types, headers, col_unit_hints)
    )
    max_lens = {col_names[i]: analyzers[i].max_str_len for i in range(base_width)}
    if wkt_col is not None:
        max_lens[col_names[wkt_col]] = max(max_lens.get(col_names[wkt_col], 0), 1000)
    _create_auto_indexes(
        conn, table_name, cols_meta, max_lens, count, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
        index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    meta = TableMeta(
        name=table_name, original_name=original_name, locator_kind=locator_kind, row_count=count,
        columns=cols_meta, member_path=member_path, sheet_name=sheet_name, pointer_prefix=pointer_prefix,
        sample_row=sample_row, title=final_title, unit=unit,
    )
    _write_meta(conn, meta)
    return meta


def _materialize_dict_records(
    conn: sqlite3.Connection,
    table_name: str,
    records_source: Callable[[], Iterator[tuple[int, dict[str, object]]]] | Iterator[tuple[int, dict[str, object]]],
    *,
    original_name: str,
    locator_kind: str,
    member_path: str = "",
    pointer_prefix: tuple[str, ...] = (),
    title: str = "",
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    gtfs_indexes: bool = True,
) -> TableMeta | None:
    """Two-pass O(1)-memory dict-record materializer: discovers ALL keys and exact types across every row."""
    if callable(records_source):
        make_iter = records_source
    else:
        cached = list(records_source)
        make_iter = lambda: iter(cached)

    key_order: list[str] = []
    analyzers: dict[str, _ColAnalyzer] = {}
    sample_row = 1
    seen_any = False
    for row_num, rec in make_iter():
        if not seen_any:
            sample_row = row_num
            seen_any = True
        for k, val in rec.items():
            an = analyzers.get(k)
            if an is None:
                an = _ColAnalyzer()
                analyzers[k] = an
                key_order.append(k)
            an.feed(val)
    if not seen_any:
        return None

    used_cols = {"_row"}
    col_names = [_unique_name(k, used_cols) for k in key_order]
    an_list = [analyzers[k] for k in key_order]
    col_types, col_styles, col_unit_hints = _resolve_analyzer_specs(an_list)
    col_defs = ", ".join(["_row INTEGER", *(f"{_quote(c)} {t}" for c, t in zip(col_names, col_types))])
    conn.execute(f"CREATE TABLE {_quote(table_name)} ({col_defs})")
    insert_sql = f"INSERT INTO {_quote(table_name)} VALUES ({', '.join('?' for _ in range(len(key_order) + 1))})"

    count = 0
    batch: list[tuple] = []
    for row_num, rec in make_iter():
        batch.append((row_num, *(_coerce_value(rec.get(k), t, style=st, max_value_bytes=max_value_bytes)
                                 for k, t, st in zip(key_order, col_types, col_styles))))
        if len(batch) >= _BATCH_SIZE:
            conn.executemany(insert_sql, batch)
            count += len(batch)
            batch = []
    if batch:
        conn.executemany(insert_sql, batch)
        count += len(batch)

    cols_meta = (ColumnMeta("_row", "INTEGER", "_row"),) + tuple(
        ColumnMeta(c, t, k, _GEOM_UNITS.get(c, uh)) for c, t, k, uh in zip(col_names, col_types, key_order, col_unit_hints)
    )
    max_lens = {c: an.max_str_len for c, an in zip(col_names, an_list)}
    _create_auto_indexes(
        conn, table_name, cols_meta, max_lens, count, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
        index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    meta = TableMeta(
        name=table_name, original_name=original_name, locator_kind=locator_kind, row_count=count,
        columns=cols_meta, member_path=member_path, pointer_prefix=pointer_prefix, sample_row=sample_row, title=title,
    )
    _write_meta(conn, meta)
    return meta


def _flatten_dict(record: dict[str, object]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val in record.items():
        if isinstance(val, dict):
            for sub_k, sub_v in val.items():
                flat_k = f"{key}_{sub_k}"
                out[flat_k] = json.dumps(sub_v, ensure_ascii=False) if isinstance(sub_v, (dict, list)) else sub_v
        elif isinstance(val, list):
            out[key] = json.dumps(val, ensure_ascii=False)
        else:
            out[key] = val
    return out


def _geojson_crs_hint(doc: dict) -> tuple[str | None, bool]:
    """Returns `(crs_hint, is_explicit)` for a GeoJSON document."""
    if "crs" not in doc:
        return "RFC7946:CRS84", False
    crs = doc.get("crs")
    if isinstance(crs, dict):
        props = crs.get("properties")
        if isinstance(props, dict) and isinstance(props.get("name"), str) and props["name"].strip():
            return props["name"].strip(), True
        if str(crs.get("type", "")).strip().lower() == "link":
            href = props.get("href") if isinstance(props, dict) else None
            href_s = href.strip() if isinstance(href, str) and href.strip() else "unknown_link_crs"
            return (normalize_crs_link(href_s) or href_s), True
    return None, False


def _feature_record(
    feature: dict,
    *,
    src_crs: str | None = None,
    layer_bbox: tuple[float, float, float, float] | None = None,
    crs_override: tuple[str, str] | None = None,
    ctx_used_out: list[str] | None = None,
    spatial_geom: bool = False,
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
) -> dict[str, object]:
    rec: dict[str, object] = {}
    if "id" in feature and not isinstance(feature["id"], (dict, list)):
        rec["feature_id"] = feature["id"]
    geom = feature.get("geometry")
    metrics: GeomMetrics | None = None
    eff_crs_hint: str | None = None
    if isinstance(geom, dict):
        m0 = geojson_metrics(geom)
        rdec = resolve_layer_crs(
            "geojson", source_crs_hint=src_crs, layer_bbox=layer_bbox, context_crs=crs_override,
            row_bbox=m0.bbox if m0 is not None else None,
        )
        eff_crs_hint = rdec.crs_hint
        if rdec.suppress_metrics:
            metrics = replace(m0, area_m2=None, length_m=None) if m0 is not None else None
        else:
            metrics = geojson_metrics(geom, crs_hint=eff_crs_hint)
        if ctx_used_out is not None and rdec.used_context and metrics is not None and (
            metrics.area_m2 is not None or metrics.length_m is not None
        ):
            ctx_used_out.append(rdec.context_label)
    if metrics is not None:
        rec["geometry_type"] = metrics.geom_type
        if metrics.area_m2 is not None:
            rec["geom_area_m2"] = round(metrics.area_m2, 4)
        if metrics.length_m is not None:
            rec["geom_length_m"] = round(metrics.length_m, 4)
    props = feature.get("properties")
    if isinstance(props, dict):
        rec.update(_flatten_dict(props))
    if spatial_geom and isinstance(geom, dict):
        from genai_skopje.sql.spatial import geojson_to_wkt
        wkt_val = geojson_to_wkt(geom, eff_crs_hint, max_bytes=max_value_bytes)
        if wkt_val is not None:
            low_keys = {k.lower() for k in rec}
            wkt_key = "geom" if "geom" not in low_keys else "geom_wkt"
            rec.setdefault(wkt_key, wkt_val)
    if metrics is not None and metrics.bbox is not None:
        for bcol, bval in zip(("bbox_min_x", "bbox_min_y", "bbox_max_x", "bbox_max_y"), metrics.bbox):
            rec.setdefault(bcol, bval)
    return rec


def _scan_geojson_layer(
    inp: Input, settings: ReaderSettings,
) -> tuple[str | None, tuple[float, float, float, float] | None]:
    """Scans a GeoJSON source (in-memory or streamed) to extract explicit `crs` (even after `features`) and layer bbox."""
    if inp.size <= settings.max_json_bytes:
        doc = load_json(inp, settings)
        assert isinstance(doc, dict)
        crs_hint, explicit = _geojson_crs_hint(doc)
        bbox: tuple[float, float, float, float] | None = None
        for feat in _features(doc, inp.name):
            geom = feat.get("geometry")
            if isinstance(geom, dict):
                m = geojson_metrics(geom)
                if m is not None:
                    bbox = merge_bboxes(bbox, m.bbox)
        return (crs_hint if explicit else None), bbox
    stream = _Stream(inp, settings)
    stream.take("{")
    src_crs: str | None = None
    bbox = None
    while True:
        key = stream.value()
        stream.take(":")
        if key == "crs":
            crs_hint, explicit = _geojson_crs_hint({"crs": stream.value()})
            if explicit:
                src_crs = crs_hint
        elif key == "features":
            stream.take("[")
            for _ in _items(stream):
                feat = stream.value()
                if isinstance(feat, dict):
                    geom = feat.get("geometry")
                    if isinstance(geom, dict):
                        m = geojson_metrics(geom)
                        if m is not None:
                            bbox = merge_bboxes(bbox, m.bbox)
        else:
            stream.value()
        if stream.take(",}") == "}":
            break
    return src_crs, bbox


def _stream_geojson_features(
    inp: Input, settings: ReaderSettings, *,
    src_crs: str | None = None,
    layer_bbox: tuple[float, float, float, float] | None = None,
    crs_override: tuple[str, str] | None = None,
    ctx_used_out: list[str] | None = None,
    spatial_geom: bool = False,
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
) -> Iterator[tuple[int, dict[str, object]]]:
    if inp.size <= settings.max_json_bytes:
        doc = load_json(inp, settings)
        assert isinstance(doc, dict)
        for num, feat in enumerate(_features(doc, inp.name), start=1):
            yield num, _feature_record(
                feat, src_crs=src_crs, layer_bbox=layer_bbox, crs_override=crs_override, ctx_used_out=ctx_used_out,
                spatial_geom=spatial_geom, max_value_bytes=max_value_bytes,
            )
        return
    stream = _Stream(inp, settings)
    stream.take("{")
    while True:
        key = stream.value()
        stream.take(":")
        if key == "features":
            stream.take("[")
            for num, _ in enumerate(_items(stream), start=1):
                feat = stream.value()
                if isinstance(feat, dict):
                    yield num, _feature_record(
                        feat, src_crs=src_crs, layer_bbox=layer_bbox, crs_override=crs_override,
                        ctx_used_out=ctx_used_out, spatial_geom=spatial_geom, max_value_bytes=max_value_bytes,
                    )
        else:
            stream.value()
        if stream.take(",}") == "}":
            break


def _materialize_table(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str],
                       *, member_path: str = "", max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
                       wkt_sniff_rows: int = _DEFAULT_WKT_SNIFF_ROWS,
                       crs_override: tuple[str, str] | None = None,
                       index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
                       index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
                       index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
                       index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
                       key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
                       key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
                       key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
                       gtfs_indexes: bool = True) -> list[TableMeta]:
    it = table_rows(inp, settings)
    first = next(it, None)
    if first is None:
        return []
    _, headers, _ = first

    def _rows_factory() -> Iterator[tuple[int, list[object]]]:
        stream = table_rows(inp, settings)
        next(stream, None)
        for num, _, fields in stream:
            yield num, [val for _, val in fields]

    tname = _unique_name(_stem(member_path or inp.name), used, "table")
    loc_kind = "member_row" if member_path else "row"
    meta = _create_and_stream_rows(
        conn, tname, headers, _rows_factory,
        original_name=member_path or inp.name, locator_kind=loc_kind, member_path=member_path, wkt_detect=True,
        max_value_bytes=max_value_bytes, wkt_sniff_rows=wkt_sniff_rows, crs_override=crs_override,
        index_min_rows=index_min_rows, index_max_cols=index_max_cols,
        index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    return [meta] if meta is not None else []


def _materialize_geojson(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str],
                         *, member_path: str = "", max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
                         crs_override: tuple[str, str] | None = None,
                         index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
                         index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
                         index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
                         index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
                         key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
                         key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
                         key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
                         gtfs_indexes: bool = True,
                         spatial_geom: bool = False) -> list[TableMeta]:
    tname = _unique_name(_stem(member_path or inp.name), used, "features")
    loc_kind = "member_feature" if member_path else "feature"
    src_crs, layer_bbox = _scan_geojson_layer(inp, settings)
    ctx_used: list[str] = []
    meta = _materialize_dict_records(
        conn, tname,
        lambda: _stream_geojson_features(
            inp, settings, src_crs=src_crs, layer_bbox=layer_bbox, crs_override=crs_override, ctx_used_out=ctx_used,
            spatial_geom=spatial_geom, max_value_bytes=max_value_bytes,
        ),
        original_name=member_path or inp.name, locator_kind=loc_kind, member_path=member_path,
        max_value_bytes=max_value_bytes, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
        index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    if meta is not None and ctx_used:
        has_metrics = any(c.name in ("geom_area_m2", "geom_length_m") for c in meta.columns)
        if has_metrics:
            ctx_title = f"{meta.title} · CRS from context: {ctx_used[0]}".strip(" ·")
            meta = TableMeta(
                name=meta.name, original_name=meta.original_name, locator_kind=meta.locator_kind,
                row_count=meta.row_count, columns=meta.columns, member_path=meta.member_path,
                sheet_name=meta.sheet_name, pointer_prefix=meta.pointer_prefix, sample_row=meta.sample_row,
                sample_cell=meta.sample_cell, title=ctx_title, unit=meta.unit,
            )
            conn.execute("DELETE FROM _sql_meta WHERE table_name = ?", (meta.name,))
            _write_meta(conn, meta)
    return [meta] if meta is not None else []


def _is_keyed_records(node: object) -> bool:
    """True when `node` is a uniform dict-of-dicts table (e.g. CityJSON CityObjects) with shared keys."""
    if not isinstance(node, dict) or len(node) < 2 or is_geojson(node):
        return False
    values = list(node.values())
    if not all(isinstance(v, dict) and v for v in values):
        return False
    seen: set[str] = set()
    for v in values[:20]:
        keys = set(v.keys())
        if seen & keys:
            return True
        seen.update(keys)
    return False


def _find_json_tables(node: object, prefix: tuple[str, ...] = (), max_depth: int = 4
                      ) -> Iterator[tuple[tuple[str, ...], str, object]]:
    """Yields `(pointer_prefix, kind, payload)` where `kind` is `'array'` or `'keyed'`."""
    if is_records(node):
        yield prefix, "array", node
        return
    if prefix and _is_keyed_records(node):
        yield prefix, "keyed", node
        return
    if isinstance(node, dict) and len(prefix) < max_depth:
        for key, val in node.items():
            yield from _find_json_tables(val, (*prefix, key), max_depth)


def _materialize_json(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str],
                      *, member_path: str = "", max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
                      index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
                      index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
                      index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
                      index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
                      key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
                      key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
                      key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
                      gtfs_indexes: bool = True) -> list[TableMeta]:
    loc_kind = "member_pointer" if member_path else "pointer"
    if inp.size > settings.max_json_bytes:
        start = inp.head(settings.sniff_bytes).decode("utf-8", errors="ignore").lstrip()
        if not start.startswith("["):
            return []

        def _arr_gen() -> Iterator[tuple[int, dict[str, object]]]:
            stream = _Stream(inp, settings)
            stream.take("[")
            for idx, _ in enumerate(_items(stream)):
                item = stream.value()
                if isinstance(item, dict):
                    yield idx, _flatten_dict(item)

        tname = _unique_name(_stem(member_path or inp.name), used, "records")
        meta = _materialize_dict_records(
            conn, tname, _arr_gen, original_name=member_path or inp.name, locator_kind=loc_kind,
            member_path=member_path, pointer_prefix=(), max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        )
        return [meta] if meta is not None else []

    doc = load_json(inp, settings)
    out: list[TableMeta] = []
    for prefix, kind, payload in _find_json_tables(doc):
        raw_name = "_".join(prefix) if prefix else _stem(member_path or inp.name)
        tname = _unique_name(raw_name, used, "records")
        if kind == "array":
            assert isinstance(payload, list)
            recs: Iterator[tuple[int, dict[str, object]]] = ((idx, _flatten_dict(item)) for idx, item in enumerate(payload))
            lk = loc_kind
        else:
            assert isinstance(payload, dict)
            recs = ((idx, {"item_key": str(k), **_flatten_dict(v)}) for idx, (k, v) in enumerate(payload.items()))
            lk = "member_pointer_prefix" if member_path else "pointer_prefix"
        meta = _materialize_dict_records(
            conn, tname, recs, original_name="/".join(prefix) or (member_path or inp.name),
            locator_kind=lk, member_path=member_path, pointer_prefix=prefix, max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        )
        assert meta is not None
        out.append(meta)
    return out


def _load_gpkg_crs_defs(src_conn: sqlite3.Connection, inp_name: str, settings: ReaderSettings,
                        srs_map: dict[int, str]) -> dict[int, str]:
    """Combines GeoPackage authority/name hints with full OGC WKT definitions from `gpkg_spatial_ref_sys`."""
    combined = dict(srs_map)
    try:
        rows = src_conn.execute("SELECT srs_id, definition FROM gpkg_spatial_ref_sys").fetchall()
    except sqlite3.Error:
        return combined
    for srs_id, raw_def in rows:
        if not isinstance(srs_id, int) or srs_id <= 0:
            continue
        wkt = _decode_text(raw_def, inp_name, settings).strip() if isinstance(raw_def, _SqlText) else (
            raw_def.strip() if isinstance(raw_def, str) else ""
        )
        if not wkt or wkt.lower() == "undefined":
            continue
        prefix = combined.get(srs_id, "")
        combined[srs_id] = f"{prefix} {wkt}".strip() if prefix else wkt
    return combined


def _gpkg_crs_hint(blob: bytes, crs_defs: dict[int, str]) -> tuple[int | None, str | None]:
    if blob.startswith(b"GP") and len(blob) >= 8:
        endian = "<" if (blob[3] & 0x01) else ">"
        (srs_id,) = struct.unpack_from(f"{endian}i", blob, 4)
        return srs_id, crs_defs.get(srs_id)
    return None, None


def _materialize_sqlite(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str],
                        *, member_path: str = "", max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
                        crs_override: tuple[str, str] | None = None,
                        index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
                        index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
                        index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
                        index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
                        key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
                        key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
                        key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
                        gtfs_indexes: bool = True,
                        spatial_geom: bool = False) -> list[TableMeta]:
    tables_out: list[TableMeta] = []
    loc_kind = "member_table_row" if member_path else "table_row"

    def _copy(src_conn: sqlite3.Connection) -> Iterator[TableMeta]:
        user_tables, srs_map, geom_cols, _ = _load_schema(src_conn, inp, settings)
        crs_defs = _load_gpkg_crs_defs(src_conn, inp.name, settings, srs_map)
        for tbl in user_tables:
            tname = _unique_name(tbl.cited_name, used, "table")
            tbl_has_geom = any((tbl.raw_name.casefold(), rc.casefold()) in geom_cols for rc in tbl.raw_cols)
            g_bbox: tuple[float, float, float, float] | None = None
            g_has_explicit_srid = False
            g_ctx_used: list[str] = []
            if tbl_has_geom:
                for _, raw_row in _iter_table_rows(src_conn, tbl):
                    for raw_col, val in zip(tbl.raw_cols, raw_row):
                        is_geom = (tbl.raw_name.casefold(), raw_col.casefold()) in geom_cols
                        if isinstance(val, bytes) and (is_geom or val.startswith(b"GP")):
                            sid, _ = _gpkg_crs_hint(val, crs_defs)
                            if sid is not None and sid > 0:
                                g_has_explicit_srid = True
                            m0 = gpkg_wkb_metrics(val)
                            if m0 is not None:
                                g_bbox = merge_bboxes(g_bbox, m0.bbox)
                            break

            def _raw_iter(
                t=tbl, has_g=tbl_has_geom, lb=g_bbox, has_exp=g_has_explicit_srid, ctx_box=g_ctx_used,
            ) -> Iterator[tuple[int, list[object], GeomMetrics | None, str | None]]:
                for row_num, raw_row in _iter_table_rows(src_conn, t):
                    converted: list[object] = []
                    row_metrics: GeomMetrics | None = None
                    row_wkt: str | None = None
                    for raw_col, val in zip(t.raw_cols, raw_row):
                        is_geom = (t.raw_name.casefold(), raw_col.casefold()) in geom_cols
                        if val is None:
                            converted.append(None)
                        elif isinstance(val, _SqlText):
                            converted.append(_decode_text(val, inp.name, settings))
                        elif isinstance(val, bytes):
                            if is_geom or val.startswith(b"GP"):
                                if has_g and row_metrics is None:
                                    sid, scrs = _gpkg_crs_hint(val, crs_defs)
                                    m0 = gpkg_wkb_metrics(val)
                                    rdec = resolve_layer_crs(
                                        "gpkg", source_crs_hint=scrs, layer_bbox=lb, context_crs=crs_override,
                                        gpkg_srs_id=sid, layer_has_explicit_srid=has_exp,
                                        row_bbox=m0.bbox if m0 is not None else None,
                                    )
                                    if rdec.suppress_metrics:
                                        row_metrics = (
                                            replace(m0, area_m2=None, length_m=None) if m0 is not None else None
                                        )
                                    else:
                                        row_metrics = gpkg_wkb_metrics(val, crs_hint=rdec.crs_hint)
                                    if spatial_geom:
                                        from genai_skopje.sql.spatial import gpkg_wkb_to_wkt
                                        row_wkt = gpkg_wkb_to_wkt(
                                            val, rdec.crs_hint or "", max_bytes=max_value_bytes
                                        )
                                    if rdec.used_context and row_metrics is not None and (
                                        row_metrics.area_m2 is not None or row_metrics.length_m is not None
                                    ):
                                        ctx_box.append(rdec.context_label)
                                try:
                                    converted.append("; ".join(
                                        _gpkg_geometry_lines(val, srs_map, inp.name, settings.max_markup_depth)
                                    ))
                                except ReadError:
                                    converted.append(f"<{len(val)} bytes>")
                            else:
                                converted.append(f"<{len(val)} bytes>")
                        else:
                            converted.append(val)
                    yield row_num, converted, row_metrics, row_wkt

            headers = list(tbl.cited_cols)
            add_area = False
            add_len = False
            if tbl_has_geom:
                add_type = False
                add_wkt = False
                for _, _, m, wkt_s in _raw_iter():
                    if m is not None:
                        add_type = True
                        if m.area_m2 is not None:
                            add_area = True
                        if m.length_m is not None:
                            add_len = True
                    if wkt_s is not None:
                        add_wkt = True
                    if add_type and add_area and add_len and (add_wkt or not spatial_geom):
                        break
                if add_wkt:
                    existing_low = {h.lower() for h in headers}
                    headers.append("geom" if "geom" not in existing_low else "geom_wkt")
                if add_type:
                    headers.append("geom_type")
                if add_area:
                    headers.append("geom_area_m2")
                if add_len:
                    headers.append("geom_length_m")
                if add_type:
                    headers.extend(("bbox_min_x", "bbox_min_y", "bbox_max_x", "bbox_max_y"))

                def _rows_factory_g(at=add_type, aa=add_area, al=add_len, aw=add_wkt) -> Iterator[
                    tuple[int, list[object]]
                ]:
                    for rn, vals, m, wkt_s in _raw_iter():
                        if aw:
                            vals.append(wkt_s)
                        if at:
                            vals.append(m.geom_type if m else None)
                        if aa:
                            vals.append(round(m.area_m2, 4) if (m and m.area_m2 is not None) else None)
                        if al:
                            vals.append(round(m.length_m, 4) if (m and m.length_m is not None) else None)
                        if at:
                            vals.extend(m.bbox if (m and m.bbox is not None) else (None, None, None, None))
                        yield rn, vals

                rows_factory: Callable[[], Iterator[tuple[int, list[object]]]] = _rows_factory_g
            else:
                rows_factory = lambda: ((rn, vals) for rn, vals, _, _ in _raw_iter())

            tbl_title = f"CRS from context: {g_ctx_used[0]}" if (g_ctx_used and (add_area or add_len)) else ""
            meta = _create_and_stream_rows(
                conn, tname, headers, rows_factory,
                original_name=tbl.cited_name, locator_kind=loc_kind,
                member_path=member_path, sheet_name=tbl.cited_name, title=tbl_title,
                max_value_bytes=max_value_bytes, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
                index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
                gtfs_indexes=gtfs_indexes,
            )
            assert meta is not None
            yield meta

    tables_out.extend(_with_db(inp, settings, _copy))
    return tables_out


def _cell_stored_map(fields: tuple) -> dict[str, object]:
    return {ref.rstrip(_DIGITS): stored for ref, stored in fields}


def _sheet_cell_value(shown_text: str, stored_val: object) -> tuple[object, bool, bool]:
    """Returns `(value, is_numeric, is_pct)`: preserves ISO dates as TEXT and % cells at displayed percentage scale."""
    text = shown(shown_text).strip()
    if text and _ISO_DATE_TIME.fullmatch(text):
        return text, False, False
    if isinstance(stored_val, (int, float)) and not isinstance(stored_val, bool) and math.isfinite(stored_val):
        if text.endswith("%"):
            return round(stored_val * 100.0, 10), True, True
        return stored_val, True, False
    return (text if text else None), False, False


def _is_marker_str(val: object) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    return bool(s) and (s.lower() in _MISSING_SENTINELS or _BRACKET_MARKER_RE.fullmatch(s) is not None)


def _notes_row_numbers(notes_map: dict[int, tuple[dict[str, str], dict[str, object]]],
                       notes: tuple) -> dict[int, int]:
    """Maps each note number to its real spreadsheet row in the notes sheet using ASCII digits only."""
    wanted = {n.number for n in notes}
    found: dict[int, int] = {}
    for row_num in sorted(notes_map):
        a_text = shown(notes_map[row_num][0].get("A", "")).strip()
        m = _ASCII_DIGITS_RE.search(a_text)
        if m is not None:
            num = int(m.group(0))
            if num in wanted and num not in found:
                found[num] = row_num
    return found


def _materialize_workbook(conn: sqlite3.Connection, inp: Input, spec_name: str,
                          readers: ReaderSettings, tools: ToolSettings, used: set[str],
                          *, member_path: str = "", max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
                          index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
                          index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
                          index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
                          index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
                          key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
                          key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
                          key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
                          gtfs_indexes: bool = True) -> list[TableMeta]:
    from genai_skopje.readers.ods import ODS
    from genai_skopje.readers.xlsx import XLSX

    spec = XLSX if spec_name == "xlsx" else ODS
    names, merges = workbook_meta(inp, readers, max_merges=tools.sheet_max_merges)
    collector = WorkbookCollector(tools, merges=merges, sheet_names=names)
    sheet_data: dict[str, dict[int, tuple[dict[str, str], dict[str, object]]]] = {}

    def _collect_pieces() -> Iterator[Piece]:
        for piece in spec.read(inp, readers):
            collector.add_piece(piece)
            yield piece

    for s_name, r_num, _citable, text, fields in workbook_rows(_collect_pieces()):
        sheet_data.setdefault(s_name, {})[r_num] = (row_cells(r_num, text), _cell_stored_map(fields))

    cat: WorkbookCatalogue = collector.finish()
    tables_out: list[TableMeta] = []
    markers_rows: list[tuple[int, str, str, str, str]] = []

    if cat.notes_sheet and cat.notes:
        tname = _unique_name("notes", used, "notes")
        citable_notes = can_format(SheetRow(cat.notes_sheet, 1))
        loc_kind = ("member_sheet_row" if member_path else "sheet_row") if citable_notes else (
            "member_sheet_cell" if member_path else "sheet_cell"
        )
        notes_map = sheet_data.get(cat.notes_sheet, {})
        note_row_lookup = _notes_row_numbers(notes_map, cat.notes)
        note_rows = ((note_row_lookup.get(n.number), [n.number, n.text]) for n in cat.notes)
        meta = _create_and_stream_rows(
            conn, tname, ["note_number", "note_text"], note_rows,
            original_name=cat.notes_sheet, locator_kind=loc_kind,
            member_path=member_path, sheet_name=cat.notes_sheet, max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        )
        assert meta is not None
        tables_out.append(meta)

    for sheet in cat.sheets:
        if sheet.name == cat.notes_sheet and cat.notes:
            continue
        rows_map = sheet_data.get(sheet.name)
        if not rows_map:
            continue
        order = sorted(rows_map)
        citable_row = can_format(SheetRow(sheet.name, 1))
        base_loc = ("member_sheet_row" if member_path else "sheet_row") if citable_row else (
            "member_sheet_cell" if member_path else "sheet_cell"
        )
        if sheet.blocks:
            tables_out.extend(_materialize_workbook_sheet(
                conn, sheet, rows_map, order, used, base_loc, member_path, markers_rows,
                max_value_bytes=max_value_bytes, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
                index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
                key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
                gtfs_indexes=gtfs_indexes,
            ))
        else:
            all_cols = sorted({c for cells, _ in rows_map.values() for c in cells}, key=column_number)
            tname = _unique_name(sheet.name, used, "sheet")
            raw_iter = (
                (r, [_sheet_cell_value(rows_map[r][0].get(c, ""), rows_map[r][1].get(c))[0] for c in all_cols])
                for r in order
            )
            meta = _create_and_stream_rows(
                conn, tname, [f"col_{c.lower()}" for c in all_cols], raw_iter,
                original_name=sheet.name, locator_kind=base_loc, member_path=member_path,
                sheet_name=sheet.name, title=sheet.title, max_value_bytes=max_value_bytes,
                index_min_rows=index_min_rows, index_max_cols=index_max_cols,
                index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
                key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
                gtfs_indexes=gtfs_indexes,
            )
            assert meta is not None
            tables_out.append(meta)

    if markers_rows:
        tname = _unique_name("markers", used, "markers")
        citable_mark = can_format(SheetRow(markers_rows[0][1], 1))
        loc_kind = ("member_sheet_row" if member_path else "sheet_row") if citable_mark else (
            "member_sheet_cell" if member_path else "sheet_cell"
        )
        meta = _create_and_stream_rows(
            conn, tname, ["sheet", "col_name", "row_label", "marker"],
            ((r, [s, c, lbl, m]) for r, s, c, lbl, m in markers_rows),
            original_name="markers", locator_kind=loc_kind, member_path=member_path,
            sheet_name=markers_rows[0][1], title="Non-numeric cell markers from predominantly numeric columns",
            max_value_bytes=max_value_bytes, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        )
        assert meta is not None
        tables_out.append(meta)

    return tables_out


def _row_title_text(rows_map: dict[int, tuple[dict[str, str], dict[str, object]]], row_nums: list[int]) -> str:
    for r in reversed(row_nums):
        shown_cells = rows_map[r][0]
        parts = [
            " ".join(shown(shown_cells[c]).split())
            for c in sorted(shown_cells, key=column_number)
            if shown(shown_cells[c]).strip()
        ]
        if parts:
            return " ".join(dict.fromkeys(parts))[:_MAX_BLOCK_TITLE_CHARS]
    return ""


def _is_pre_header_title_row(blk, shown_cells: dict[str, str], stored_cells: dict[str, object]) -> bool:
    if len(blk.columns) < 2:
        return False
    measure_cols = [c.column for c in blk.columns[1:]]
    if any(shown(shown_cells.get(c, "")).strip() or stored_cells.get(c) is not None for c in measure_cols):
        return False
    non_empty = [v for c in sorted(shown_cells, key=column_number) if (v := shown(shown_cells[c]).strip())]
    return len(non_empty) == 1


def _resolve_block_labels(
    block_ranges: list[tuple[int, object, list[int], str]], measure_prefixes: Sequence[str] = (),
) -> list[str]:
    skip_layers = {p.strip().casefold() for p in measure_prefixes if p.strip()}
    labels = [(blk.label or "").strip() for _, blk, _, _ in block_ranges]
    counts = Counter(lbl.casefold() for lbl in labels if lbl)
    if any(not lbl or counts[lbl.casefold()] > 1 for lbl in labels):
        for i, (_, _, _, pre_title) in enumerate(block_ranges):
            if pre_title and (not labels[i] or counts[labels[i].casefold()] > 1):
                base = labels[i]
                labels[i] = f"{pre_title} - {base}" if base and pre_title.casefold() != base.casefold() else pre_title

    counts = Counter(lbl.casefold() for lbl in labels if lbl)
    for dup_key, cnt in list(counts.items()):
        if cnt <= 1:
            continue
        idxs = [i for i, lbl in enumerate(labels) if lbl.casefold() == dup_key]
        layered = [
            " - ".join(dict.fromkeys(
                p.strip() for p in block_ranges[i][1].columns[0].labels
                if p.strip() and p.strip().casefold() not in skip_layers
            ))
            if block_ranges[i][1].columns else ""
            for i in idxs
        ]
        if len({ly.casefold() for ly in layered if ly}) > 1:
            for i, ly in zip(idxs, layered):
                if ly:
                    labels[i] = ly

    out: list[str] = []
    seen: dict[str, int] = {}
    for (b_idx, _, _, _), lbl in zip(block_ranges, labels):
        base = lbl or f"block_{b_idx + 1}"
        key = base.casefold()
        occ = seen.get(key, 0) + 1
        seen[key] = occ
        out.append(base if occ == 1 else f"{base} ({occ})")
    return out


def _materialize_workbook_sheet(
    conn: sqlite3.Connection,
    sheet,
    rows_map: dict[int, tuple[dict[str, str], dict[str, object]]],
    order: list[int],
    used: set[str],
    loc_kind: str,
    member_path: str,
    markers_rows: list[tuple[int, str, str, str, str]],
    *,
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    gtfs_indexes: bool = True,
) -> list[TableMeta]:
    n_blocks = len(sheet.blocks)
    pre_rows_by_idx: dict[int, list[int]] = {}
    if sheet.blocks[0].header_rows:
        first_hdr = min(sheet.blocks[0].header_rows)
        pre_rows_by_idx[0] = [r for r in order if r < first_hdr]

    raw_ranges: list[tuple[int, object, list[int]]] = []
    for idx, blk in enumerate(sheet.blocks):
        hdr_set = set(blk.header_rows)
        start_r = max(blk.header_rows) if blk.header_rows else 0
        next_start: int | None = None
        if idx + 1 < n_blocks and sheet.blocks[idx + 1].header_rows:
            next_hdrs = sheet.blocks[idx + 1].header_rows
            later = [r for r in next_hdrs if r > start_r]
            next_start = min(later) if later else max(next_hdrs)
        data_rows = [r for r in order if r > start_r and (next_start is None or r < next_start) and r not in hdr_set]
        if idx + 1 < n_blocks and len(data_rows) > 1:
            trailing_titles: list[int] = []
            while len(data_rows) > 1 and len(trailing_titles) < _MAX_TRAILING_TITLE_ROWS:
                cand_r = data_rows[-1]
                if _is_pre_header_title_row(blk, rows_map[cand_r][0], rows_map[cand_r][1]):
                    trailing_titles.append(data_rows.pop())
                else:
                    break
            if trailing_titles:
                trailing_titles.reverse()
                pre_rows_by_idx[idx + 1] = trailing_titles
        if data_rows:
            raw_ranges.append((idx, blk, data_rows))
    if not raw_ranges:
        return []

    all_ranges = [
        (idx, blk, data_rows, _row_title_text(rows_map, pre_rows_by_idx.get(idx, [])))
        for idx, blk, data_rows in raw_ranges
    ]
    meta = _materialize_block_group(
        conn, sheet, sheet.name, all_ranges, rows_map, used, loc_kind, member_path, markers_rows,
        max_value_bytes=max_value_bytes, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
        index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    return [meta]


def _materialize_block_group(
    conn: sqlite3.Connection,
    sheet,
    raw_tname: str,
    block_ranges: list[tuple[int, object, list[int], str]],
    rows_map: dict[int, tuple[dict[str, str], dict[str, object]]],
    used: set[str],
    loc_kind: str,
    member_path: str,
    markers_rows: list[tuple[int, str, str, str, str]],
    *,
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    gtfs_indexes: bool = True,
) -> TableMeta:
    multi_block = len(block_ranges) > 1
    measure_prefixes: list[str] = []

    def _clean_col_label(blk, col_idx: int, unify_corner: bool, blk_corner: str) -> str:
        col_lbl = blk.columns[col_idx]
        if unify_corner and col_idx == 0:
            return "row_label"
        parts = list(col_lbl.labels)
        measures = blk.columns[1:] if len(blk.columns) > 1 else blk.columns
        if (col_idx > 0 or len(blk.columns) == 1) and len(parts) >= 2 and all(
                len(c.labels) >= 2 and c.labels[0] == parts[0] for c in measures):
            if parts[0] not in measure_prefixes:
                measure_prefixes.append(parts[0])
            parts = parts[1:]
        if unify_corner and col_idx > 0 and blk_corner and parts and parts[-1].casefold() == blk_corner:
            parts[-1] = "row_label"
        return " - ".join(parts).strip() or f"col_{col_lbl.column.lower()}"

    first_labels = {
        (blk.columns[0].labels[-1].casefold() if blk.columns and blk.columns[0].labels else "")
        for _, blk, _, _ in block_ranges
    }
    blk_names = {(blk.label or "").strip().casefold() for _, blk, _, _ in block_ranges if (blk.label or "").strip()}
    unify_corner = multi_block and (len(first_labels) > 1 or bool(first_labels & blk_names))

    used_cols = {"_row"}
    if multi_block:
        used_cols.add("_block")
    col_specs: list[tuple[str, str, str]] = []
    label_to_idx: dict[str, int] = {}
    block_col_maps: list[dict[str, int]] = []

    for _, blk, _, _ in block_ranges:
        col_map: dict[str, int] = {}
        seen_in_block: set[str] = set()
        blk_corner = blk.columns[0].labels[-1].casefold() if (blk.columns and blk.columns[0].labels) else ""
        for col_idx, col_lbl in enumerate(blk.columns):
            label = _clean_col_label(blk, col_idx, unify_corner, blk_corner)
            key = label.casefold()
            if key in seen_in_block:
                key = f"{key}__{col_lbl.column.lower()}"
            seen_in_block.add(key)
            if key not in label_to_idx:
                sql_col = _unique_name(label, used_cols, f"col_{col_lbl.column.lower()}")
                leaf = col_lbl.labels[-1] if col_lbl.labels else ""
                col_unit = "%" if "%" in leaf else col_lbl.unit
                label_to_idx[key] = len(col_specs)
                col_specs.append((sql_col, label, col_unit))
            col_map[col_lbl.column] = label_to_idx[key]
        block_col_maps.append(col_map)

    ncols = len(col_specs)
    raw_rows: list[tuple[int, str, list[tuple[object, bool]], str]] = []
    num_counts = [0] * ncols
    pct_counts = [0] * ncols
    non_empty_counts = [0] * ncols
    resolved_blk_labels = _resolve_block_labels(block_ranges, measure_prefixes)

    for (_, blk, data_rows, _), col_map, blk_label in zip(block_ranges, block_col_maps, resolved_blk_labels):
        first_col = blk.columns[0].column if blk.columns else "A"
        for r in data_rows:
            shown_cells, stored_cells = rows_map[r]
            vals: list[tuple[object, bool]] = [(None, False)] * ncols
            for excel_col, c_idx in col_map.items():
                if excel_col in shown_cells or excel_col in stored_cells:
                    val, is_num, is_pct = _sheet_cell_value(shown_cells.get(excel_col, ""), stored_cells.get(excel_col))
                    vals[c_idx] = (val, is_num)
                    if val is not None and not _is_marker_str(val):
                        non_empty_counts[c_idx] += 1
                        if is_num:
                            num_counts[c_idx] += 1
                        if is_pct:
                            pct_counts[c_idx] += 1
            row_label = shown(shown_cells.get(first_col, "")).strip()
            raw_rows.append((r, blk_label, vals, row_label))

    predom_num = [num_counts[i] > 0 and num_counts[i] * 2 >= non_empty_counts[i] for i in range(ncols)]
    for i in range(ncols):
        if predom_num[i] and num_counts[i] > 0 and pct_counts[i] * 2 >= num_counts[i]:
            col_specs[i] = (col_specs[i][0], col_specs[i][1], "%")
    col_types: list[str] = []
    for i in range(ncols):
        if predom_num[i]:
            num_vals = [vals[i][0] for _, _, vals, _ in raw_rows if vals[i][1]]
            all_whole = all(isinstance(v, int) or (isinstance(v, float) and v.is_integer() and _INT_MIN <= v <= _INT_MAX)
                            for v in num_vals)
            col_types.append("INTEGER" if all_whole else "REAL")
        else:
            col_types.append("TEXT")

    tname = _unique_name(raw_tname, used, "sheet")
    extra_cols = ["_block TEXT"] if multi_block else []
    col_defs = ", ".join(["_row INTEGER", *extra_cols,
                          *(f"{_quote(spec[0])} {t}" for spec, t in zip(col_specs, col_types))])
    conn.execute(f"CREATE TABLE {_quote(tname)} ({col_defs})")

    insert_sql = f"INSERT INTO {_quote(tname)} VALUES ({', '.join('?' for _ in range(1 + len(extra_cols) + ncols))})"
    batch: list[tuple] = []
    for r, blk_label, vals, row_label in raw_rows:
        row_out: list[object] = [r]
        if multi_block:
            row_out.append(_truncate_text_bytes(blk_label, max_value_bytes))
        for i in range(ncols):
            val, is_num = vals[i]
            if predom_num[i]:
                if is_num:
                    row_out.append(int(val) if col_types[i] == "INTEGER" else float(val))
                else:
                    if val is not None:
                        markers_rows.append((r, sheet.name, col_specs[i][0], row_label, str(val)))
                    row_out.append(None)
            else:
                row_out.append(None if val is None else _truncate_text_bytes(str(val), max_value_bytes))
        batch.append(tuple(row_out))
        if len(batch) >= _BATCH_SIZE:
            conn.executemany(insert_sql, batch)
            batch = []
    if batch:
        conn.executemany(insert_sql, batch)

    first_row = raw_rows[0][0]
    first_cols = sorted(rows_map[first_row][0], key=column_number)
    sample_cell = f"{first_cols[0]}{first_row}" if first_cols else f"A{first_row}"
    sheet_unit = next((b.unit for b in sheet.blocks if b.unit), "")
    title_parts = [p for p in (*measure_prefixes, sheet.title) if p]
    sheet_title = " · ".join(dict.fromkeys(title_parts))
    cols_meta = [ColumnMeta("_row", "INTEGER", "_row")]
    if multi_block:
        cols_meta.append(ColumnMeta("_block", "TEXT", "_block"))
    cols_meta.extend(ColumnMeta(s[0], t, s[1], s[2]) for s, t in zip(col_specs, col_types))
    cols_tuple = tuple(cols_meta)
    max_lens = {"_block": max((len(r[1]) for r in raw_rows), default=0)} if multi_block else {}
    for i, (sql_col, _, _) in enumerate(col_specs):
        if col_types[i] == "TEXT":
            max_lens[sql_col] = max((len(str(r[2][i][0])) for r in raw_rows if r[2][i][0] is not None), default=0)
    _create_auto_indexes(
        conn, tname, cols_tuple, max_lens, len(raw_rows), index_min_rows=index_min_rows, index_max_cols=index_max_cols,
        index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    meta = TableMeta(
        name=tname, original_name=sheet.name, locator_kind=loc_kind, row_count=len(raw_rows),
        columns=cols_tuple, member_path=member_path, sheet_name=sheet.name,
        sample_row=first_row, sample_cell=sample_cell, title=sheet_title, unit=sheet_unit,
    )
    _write_meta(conn, meta)
    return meta


def _parse_grid_cell(raw_cell: str) -> tuple[str, bool, tuple[str, ...], bool]:
    """Returns `(numeric_or_text, has_pct, attached_footnotes, is_whole_marker)` for an HTML/PDF table cell."""
    from genai_skopje.readers.html import strip_value_footnotes

    s = raw_cell.strip()
    if not s:
        return "", False, (), False
    if _is_marker_str(s) or _WHOLE_MARKER_RE.fullmatch(s) is not None:
        return s, False, (), True
    core, fnotes = strip_value_footnotes(s)
    has_pct = core.endswith("%") and len(core) > 1
    num_cand = core[:-1].strip() if has_pct else core
    probe = _ColAnalyzer()
    probe.feed(num_cand)
    if not probe.failed and probe.non_empty == 1:
        return num_cand, has_pct, fnotes, False
    return s, False, (), False


def _materialize_tabular_grid(
    conn: sqlite3.Connection,
    raw_tname: str,
    raw_headers: Sequence[str],
    data_rows: Sequence[Sequence[str]],
    used: set[str],
    *,
    original_name: str,
    locator_kind: str,
    max_columns: int,
    member_path: str = "",
    sheet_name: str = "",
    title: str = "",
    markers_out: list[tuple[int, str, str, str, str, str]] | None = None,
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    gtfs_indexes: bool = True,
) -> TableMeta | None:
    from genai_skopje.readers.html import strip_header_footnotes

    width = len(raw_headers)
    # The SQL table adds its row number to the columns; one over SQLite's limit leaves the table out (round 019b).
    if width == 0 or not data_rows or width + 1 > max_columns:
        return None
    clean_headers: list[str] = []
    hdr_pct: list[bool] = []
    for j, h in enumerate(raw_headers):
        ch, _ = strip_header_footnotes(h)
        ch = ch or f"col_{j + 1}"
        clean_headers.append(ch)
        hdr_pct.append("%" in ch)

    parsed_grid = [
        [_parse_grid_cell(row[j] if j < len(row) else "") for j in range(width)]
        for row in data_rows
    ]

    analyzers: list[_ColAnalyzer] = []
    non_empty_counts: list[int] = []
    pct_counts: list[int] = []
    max_str_lens: list[int] = [0] * width
    for j in range(width):
        an = _ColAnalyzer()
        non_empty = 0
        pct_count = 0
        for r_idx, raw_row in enumerate(data_rows):
            orig_s = raw_row[j].strip() if j < len(raw_row) else ""
            if len(orig_s) > max_str_lens[j]:
                max_str_lens[j] = len(orig_s)
            val_s, has_pct, _, is_wmark = parsed_grid[r_idx][j]
            if not val_s or is_wmark:
                continue
            non_empty += 1
            if has_pct:
                pct_count += 1
            an.feed(val_s)
        analyzers.append(an)
        non_empty_counts.append(non_empty)
        pct_counts.append(pct_count)

    tbl_en = any(a.saw_en_dot or a.saw_en_thous for a in analyzers)
    tbl_eu = any(a.saw_eu_dec or a.saw_eu_thous for a in analyzers)
    col_types: list[str] = []
    col_styles: list[str] = []
    col_units: list[str] = []
    for j, an in enumerate(analyzers):
        t, st = an.finish()
        if st == "ambig_comma3" and not tbl_eu:
            t, st = ("REAL" if an.saw_float else "INTEGER"), "en"
        elif st == "ambig_dot3" and tbl_eu and not tbl_en:
            t, st = "INTEGER", "eu"
        mixed_pct = 0 < pct_counts[j] < non_empty_counts[j] and not hdr_pct[j]
        if not mixed_pct and t in ("INTEGER", "REAL"):
            col_types.append(t)
            col_styles.append(st)
            col_units.append("%" if (hdr_pct[j] or pct_counts[j] > 0) else "")
        else:
            col_types.append("TEXT")
            col_styles.append("")
            col_units.append("comma_digits" if st == "ambig_comma3" else ("dot_digits" if st == "ambig_dot3" else ""))

    used_cols = {"_row"}
    col_names = [_unique_name(ch, used_cols, f"col_{j + 1}") for j, ch in enumerate(clean_headers)]
    tname = _unique_name(raw_tname, used, f"table_{sheet_name or '1'}")
    col_defs = ", ".join(["_row INTEGER", *(f"{_quote(c)} {t}" for c, t in zip(col_names, col_types))])
    conn.execute(f"CREATE TABLE {_quote(tname)} ({col_defs})")
    insert_sql = f"INSERT INTO {_quote(tname)} VALUES ({', '.join('?' for _ in range(width + 1))})"

    batch: list[tuple[object, ...]] = []
    for r_idx, raw_row in enumerate(data_rows):
        r_num = r_idx + 1
        row_label = raw_row[0].strip() if raw_row else ""
        out_row: list[object] = [r_num]
        for j in range(width):
            val_s, _, fnotes, is_wmark = parsed_grid[r_idx][j]
            if col_types[j] in ("INTEGER", "REAL"):
                if is_wmark:
                    out_row.append(None)
                    if markers_out is not None:
                        markers_out.append((r_num, sheet_name, tname, col_names[j], row_label, val_s))
                elif not val_s:
                    out_row.append(None)
                else:
                    out_row.append(_coerce_value(
                        val_s, col_types[j], style=col_styles[j], max_value_bytes=max_value_bytes,
                    ))
                    if markers_out is not None and fnotes:
                        for mk in fnotes:
                            markers_out.append((r_num, sheet_name, tname, col_names[j], row_label, mk))
            else:
                orig_cell = raw_row[j].strip() if j < len(raw_row) else ""
                out_row.append(_coerce_value(orig_cell, "TEXT", max_value_bytes=max_value_bytes) if orig_cell else None)
        batch.append(tuple(out_row))
        if len(batch) >= _BATCH_SIZE:
            conn.executemany(insert_sql, batch)
            batch = []
    if batch:
        conn.executemany(insert_sql, batch)

    cols_meta = (ColumnMeta("_row", "INTEGER", "_row"),) + tuple(
        ColumnMeta(cn, ct, ch, cu) for cn, ct, ch, cu in zip(col_names, col_types, clean_headers, col_units)
    )
    max_lens = {col_names[j]: max_str_lens[j] for j in range(width) if col_types[j] == "TEXT"}
    _create_auto_indexes(
        conn, tname, cols_meta, max_lens, len(data_rows),
        index_min_rows=index_min_rows, index_max_cols=index_max_cols,
        index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
        key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        gtfs_indexes=gtfs_indexes,
    )
    meta = TableMeta(
        name=tname, original_name=original_name, locator_kind=locator_kind, row_count=len(data_rows),
        columns=cols_meta, member_path=member_path, sheet_name=sheet_name, sample_row=1, title=title,
    )
    _write_meta(conn, meta)
    return meta


def _materialize_html(
    conn: sqlite3.Connection,
    inp: Input,
    readers: ReaderSettings,
    used: set[str],
    *,
    member_path: str = "",
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    gtfs_indexes: bool = True,
) -> tuple[list[TableMeta], bool]:
    from genai_skopje.readers.html import extract_html_tables

    html_tables = extract_html_tables(inp, readers)
    if not html_tables:
        return [], True
    loc_kind = "member_html_table" if member_path else "html_table"
    stem = _stem(member_path or inp.name)
    tables_out: list[TableMeta] = []
    markers_rows: list[tuple[int, str, str, str, str, str]] = []
    for tbl in html_tables:
        raw_tname = tbl.title or (stem if len(html_tables) == 1 else f"{stem}_{tbl.index}")
        meta = _materialize_tabular_grid(
            conn, raw_tname, tbl.headers, tbl.rows, used,
            original_name=f"table {tbl.index}", locator_kind=loc_kind,
            max_columns=readers.max_sqlite_columns,
            member_path=member_path, sheet_name=str(tbl.index), title=tbl.title,
            markers_out=markers_rows, max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        )
        if meta is not None:
            tables_out.append(meta)

    if markers_rows:
        tname_m = _unique_name("markers", used, "markers")
        meta_m = _create_and_stream_rows(
            conn, tname_m, ["table_name", "col_name", "row_label", "marker"],
            ((r_num, [tn, cn, lbl, mk]) for r_num, _s, tn, cn, lbl, mk in markers_rows),
            original_name="markers", locator_kind=loc_kind,
            member_path=member_path, sheet_name=markers_rows[0][1],
            title="Footnote and non-numeric cell markers from HTML tables",
            max_value_bytes=max_value_bytes, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        )
        assert meta_m is not None
        tables_out.append(meta_m)
    return tables_out, True


def _materialize_pdf(
    conn: sqlite3.Connection,
    inp: Input,
    readers: ReaderSettings,
    used: set[str],
    *,
    member_path: str = "",
    max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
    index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
    index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
    index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
    index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
    gtfs_indexes: bool = True,
) -> tuple[list[TableMeta], bool]:
    from genai_skopje.readers.pdf import extract_pdf_tables

    found = extract_pdf_tables(inp, readers)
    if not found:
        return [], False
    loc_kind = "member_pdf_table" if member_path else "pdf_table"
    stem = _stem(member_path or inp.name)
    tables_out: list[TableMeta] = []
    markers_rows: list[tuple[int, str, str, str, str, str]] = []
    for tbl in found:
        sheet_ref = f"{tbl.page}:{tbl.table}"
        raw_tname = tbl.title or (stem if len(found) == 1 else f"{stem}_p{tbl.page}_t{tbl.table}")
        meta = _materialize_tabular_grid(
            conn, raw_tname, tbl.headers, tbl.rows, used,
            original_name=f"page {tbl.page}, table {tbl.table}", locator_kind=loc_kind,
            max_columns=readers.max_sqlite_columns,
            member_path=member_path, sheet_name=sheet_ref, title=tbl.title,
            markers_out=markers_rows, max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        )
        if meta is not None:
            tables_out.append(meta)

    if markers_rows:
        tname_m = _unique_name("markers", used, "markers")
        meta_m = _create_and_stream_rows(
            conn, tname_m, ["table_name", "col_name", "row_label", "marker"],
            ((r_num, [tn, cn, lbl, mk]) for r_num, _s, tn, cn, lbl, mk in markers_rows),
            original_name="markers", locator_kind=loc_kind,
            member_path=member_path, sheet_name=markers_rows[0][1],
            title="Footnote and non-numeric cell markers from PDF tables",
            max_value_bytes=max_value_bytes, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        )
        assert meta_m is not None
        tables_out.append(meta_m)
    return tables_out, True


# SQLite errors of the table itself, with their extended codes. An error without a code is Python's own, such as too
# many columns, and is of the table too. Every other error, of the disk, the memory or the database, is raised and never
# cached as "no tables" (decision of 25.11.2026).
_TABLE_SQLITE_CODES = frozenset({sqlite3.SQLITE_ERROR, sqlite3.SQLITE_TOOBIG, sqlite3.SQLITE_CONSTRAINT,
                                 sqlite3.SQLITE_MISMATCH, sqlite3.SQLITE_RANGE})


def _is_table_sqlite_error(error: sqlite3.Error) -> bool:
    code = getattr(error, "sqlite_errorcode", None)
    return not isinstance(code, int) or (code & 0xFF) in _TABLE_SQLITE_CODES


def _document_tables(
    conn: sqlite3.Connection, build: Callable[[], tuple[list[TableMeta], bool]],
) -> tuple[list[TableMeta], bool]:
    """The tables of an HTML or PDF document. A ReadError or an SQLite error of the table while they are built leaves
    the source a plain document: the tables it had made are rolled back, and the text is read as before. Any other
    SQLite error, or a rollback that fails, raises the error of the build (round 019b, 25.11.2026)."""
    conn.execute("SAVEPOINT document_tables")
    try:
        built = build()
    except (ReadError, sqlite3.Error) as error:
        try:
            conn.execute("ROLLBACK TO document_tables")
            conn.execute("RELEASE document_tables")
        except sqlite3.Error:
            raise error
        if isinstance(error, sqlite3.Error) and not _is_table_sqlite_error(error):
            raise
        return [], True
    conn.execute("RELEASE document_tables")
    return built


def _materialize_zip(conn: sqlite3.Connection, inp: Input, readers: ReaderSettings, tools: ToolSettings,
                     used: set[str], *, max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
                     wkt_sniff_rows: int = _DEFAULT_WKT_SNIFF_ROWS,
                     crs_override: tuple[str, str] | None = None,
                     index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
                     index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
                     index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
                     index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
                     key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
                     key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
                     key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
                     ifc_max_entities: int = _DEFAULT_IFC_MAX_ENTITIES,
                     ifc_max_properties: int = _DEFAULT_IFC_MAX_PROPERTIES,
                     ifc_max_quantities: int = _DEFAULT_IFC_MAX_QUANTITIES,
                     ifc_max_relations: int = _DEFAULT_IFC_MAX_RELATIONS,
                     html_tables: bool = True,
                     pdf_tables: bool = True,
                     gtfs_indexes: bool = True,
                     spatial_geom: bool = False) -> tuple[list[TableMeta], bool]:
    tables_out: list[TableMeta] = []
    has_docs = False
    failed_members = 0
    registry, budget = _PathRegistry(), _Budget()

    def _scan_pkg(package: SafeZip, prefix: str, depth: int, *, replaced_size: int | None = None) -> None:
        nonlocal has_docs, failed_members
        files = _validate_archive_infos(package, readers, prefix, registry, budget, replaced_size=replaced_size)
        for info, full_path in files:
            member_inp, spec, nested, note = _prepare_member(package, info, full_path, readers)
            if nested:
                if depth >= readers.max_zip_depth:
                    failed_members += 1
                    continue
                try:
                    with SafeZip(member_inp, readers) as nested_pkg:
                        _scan_pkg(nested_pkg, full_path, depth + 1, replaced_size=info.file_size)
                except ReadError:
                    failed_members += 1
                continue
            if note is not None or spec is None:
                failed_members += 1
                continue
            try:
                mem_tables, mem_docs = _materialize_input(
                    conn, member_inp, spec.name, readers, tools, used, member_path=full_path,
                    max_value_bytes=max_value_bytes, wkt_sniff_rows=wkt_sniff_rows, crs_override=crs_override,
                    index_min_rows=index_min_rows, index_max_cols=index_max_cols,
                    index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
                    key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
                    ifc_max_entities=ifc_max_entities, ifc_max_properties=ifc_max_properties,
                    ifc_max_quantities=ifc_max_quantities, ifc_max_relations=ifc_max_relations,
                    html_tables=html_tables, pdf_tables=pdf_tables, gtfs_indexes=gtfs_indexes,
                    spatial_geom=spatial_geom,
                )
            except ReadError:
                failed_members += 1
                continue
            if mem_tables:
                tables_out.extend(mem_tables)
                has_docs = has_docs or mem_docs
            else:
                has_docs = True

    with SafeZip(inp, readers) as outer_pkg:
        _scan_pkg(outer_pkg, "", 0)
    if not tables_out and not has_docs and failed_members > 0:
        raise ReadError("damaged", f"{inp.name} has no readable archive members.")
    return tables_out, has_docs


def _materialize_input(conn: sqlite3.Connection, inp: Input, reader_name: str, readers: ReaderSettings,
                       tools: ToolSettings, used: set[str], *, member_path: str = "",
                       max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
                       wkt_sniff_rows: int = _DEFAULT_WKT_SNIFF_ROWS,
                       crs_override: tuple[str, str] | None = None,
                       index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
                       index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
                       index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
                       index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
                       key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
                       key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
                       key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
                       ifc_max_entities: int = _DEFAULT_IFC_MAX_ENTITIES,
                       ifc_max_properties: int = _DEFAULT_IFC_MAX_PROPERTIES,
                       ifc_max_quantities: int = _DEFAULT_IFC_MAX_QUANTITIES,
                       ifc_max_relations: int = _DEFAULT_IFC_MAX_RELATIONS,
                       html_tables: bool = True,
                       pdf_tables: bool = True,
                       gtfs_indexes: bool = True,
                       spatial_geom: bool = False) -> tuple[list[TableMeta], bool]:
    if reader_name == "table":
        return _materialize_table(
            conn, inp, readers, used, member_path=member_path,
            max_value_bytes=max_value_bytes, wkt_sniff_rows=wkt_sniff_rows, crs_override=crs_override,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        ), False
    if reader_name == "geojson":
        return _materialize_geojson(
            conn, inp, readers, used, member_path=member_path, max_value_bytes=max_value_bytes,
            crs_override=crs_override, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes, spatial_geom=spatial_geom,
        ), False
    if reader_name == "json":
        return _materialize_json(
            conn, inp, readers, used, member_path=member_path, max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        ), False
    if reader_name in ("sqlite", "gpkg"):
        return _materialize_sqlite(
            conn, inp, readers, used, member_path=member_path, max_value_bytes=max_value_bytes,
            crs_override=crs_override, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes, spatial_geom=spatial_geom,
        ), False
    if reader_name in ("xlsx", "ods"):
        return _materialize_workbook(
            conn, inp, reader_name, readers, tools, used, member_path=member_path, max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        ), False
    if reader_name == "ifc":
        from genai_skopje.sql.ifc import materialize_ifc
        return materialize_ifc(
            conn, inp, readers, used, member_path=member_path, max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            max_entities=ifc_max_entities, max_properties=ifc_max_properties,
            max_quantities=ifc_max_quantities, max_relations=ifc_max_relations,
            gtfs_indexes=gtfs_indexes,
        ), False
    if (reader_name == "html" and html_tables) or (reader_name == "pdf" and pdf_tables):
        build = _materialize_html if reader_name == "html" else _materialize_pdf
        return _document_tables(conn, lambda: build(
            conn, inp, readers, used, member_path=member_path, max_value_bytes=max_value_bytes,
            index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            gtfs_indexes=gtfs_indexes,
        ))
    if reader_name == "zip" and not member_path:
        return _materialize_zip(
            conn, inp, readers, tools, used, max_value_bytes=max_value_bytes, wkt_sniff_rows=wkt_sniff_rows,
            crs_override=crs_override, index_min_rows=index_min_rows, index_max_cols=index_max_cols,
            index_large_rows=index_large_rows, index_large_max_cols=index_large_max_cols,
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            ifc_max_entities=ifc_max_entities, ifc_max_properties=ifc_max_properties,
            ifc_max_quantities=ifc_max_quantities, ifc_max_relations=ifc_max_relations,
            html_tables=html_tables, pdf_tables=pdf_tables, gtfs_indexes=gtfs_indexes,
            spatial_geom=spatial_geom,
        )
    if reader_name == "geotiff":
        # Imported here: the raster tables build on this module (round 012, 23.11.2026).
        from genai_skopje.sql.raster import materialize_geotiff
        return materialize_geotiff(conn, inp, readers, used, member_path=member_path), False
    if reader_name == "las":
        # Imported here like the raster tables (round 012, 23.11.2026).
        from genai_skopje.sql.raster import materialize_las
        return materialize_las(conn, inp, readers, used, member_path=member_path), False
    if reader_name == "jpeg":
        # Imported here like the raster tables (round 012, 23.11.2026).
        from genai_skopje.sql.raster import materialize_jpeg
        return materialize_jpeg(conn, inp, readers, used, member_path=member_path), not member_path
    if reader_name == "gml":
        # Imported here like the raster tables (round 012, 23.11.2026).
        from genai_skopje.sql.gml import materialize_gml
        return materialize_gml(
            conn, inp, readers, used, member_path=member_path, crs_override=crs_override,
            spatial_geom=spatial_geom, max_value_bytes=max_value_bytes, gtfs_indexes=gtfs_indexes,
        ), False
    return [], False


class SqlStore:
    """Builds and caches one read-only SQLite database per tabular source."""

    def __init__(self, data_dir: Path, reader_settings: ReaderSettings, tool_settings: ToolSettings,
                 cache_dir: Path | None = None, *, max_value_bytes: int = _DEFAULT_MAX_VALUE_BYTES,
                 wkt_sniff_rows: int = _DEFAULT_WKT_SNIFF_ROWS,
                 index_min_rows: int = _DEFAULT_INDEX_MIN_ROWS,
                 index_max_cols: int = _DEFAULT_INDEX_MAX_COLS,
                 index_large_rows: int = _DEFAULT_INDEX_LARGE_ROWS,
                 index_large_max_cols: int = _DEFAULT_INDEX_LARGE_MAX_COLS,
                 key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
                 key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
                 key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
                 ifc_max_entities: int = _DEFAULT_IFC_MAX_ENTITIES,
                 ifc_max_properties: int = _DEFAULT_IFC_MAX_PROPERTIES,
                 ifc_max_quantities: int = _DEFAULT_IFC_MAX_QUANTITIES,
                 ifc_max_relations: int = _DEFAULT_IFC_MAX_RELATIONS,
                 html_tables: bool = True,
                 pdf_tables: bool = True,
                 date_iso_columns: bool = False,
                 gtfs_indexes: bool = True,
                 spatial_geom: bool = False) -> None:
        self.data_dir = data_dir
        self.reader_settings = reader_settings
        self.tool_settings = tool_settings
        self._cache_dir = cache_dir
        self.max_value_bytes = max_value_bytes
        self.wkt_sniff_rows = wkt_sniff_rows
        self.index_min_rows = index_min_rows
        self.index_max_cols = index_max_cols
        self.index_large_rows = index_large_rows
        self.index_large_max_cols = index_large_max_cols
        self.key_exact_names = key_exact_names
        self.key_suffixes = key_suffixes
        self.key_prefixes = key_prefixes
        self.ifc_max_entities = ifc_max_entities
        self.ifc_max_properties = ifc_max_properties
        self.ifc_max_quantities = ifc_max_quantities
        self.ifc_max_relations = ifc_max_relations
        self.html_tables = html_tables
        self.pdf_tables = pdf_tables
        # Package B (25.11.2026): an ISO companion column for dates written day-first or month-first.
        self.date_iso_columns = date_iso_columns
        self.gtfs_indexes = gtfs_indexes
        self.spatial_geom = spatial_geom
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._memo: dict[tuple[str, tuple[str, str] | None], SourceSql] = {}

    def __enter__(self) -> "SqlStore":
        if self._cache_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="genai_sql_")
        return self

    def __exit__(self, *exc: object) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    def _base_dir(self) -> Path:
        if self._cache_dir is not None:
            path = self._cache_dir / "sql"
            path.mkdir(parents=True, exist_ok=True)
            return path
        assert self._temp_dir is not None
        return Path(self._temp_dir.name)

    def _cache_key(self, source: Source, reader_name: str,
                   crs_override: tuple[str, str] | None = None) -> str:
        payload: dict[str, object] = {
            "v": SQL_STORE_VERSION,
            "code": _CODE_FINGERPRINT,
            "sha256": source.sha256,
            "original_file": source.original_file,
            "reader": reader_name,
            "readers": asdict(self.reader_settings),
            "tools": asdict(self.tool_settings),
            "max_value_bytes": self.max_value_bytes,
            "wkt_sniff_rows": self.wkt_sniff_rows,
            "index_min_rows": self.index_min_rows,
            "index_max_cols": self.index_max_cols,
            "index_large_rows": self.index_large_rows,
            "index_large_max_cols": self.index_large_max_cols,
            "key_exact_names": list(self.key_exact_names),
            "key_suffixes": list(self.key_suffixes),
            "key_prefixes": list(self.key_prefixes),
            "ifc_max_entities": self.ifc_max_entities,
            "ifc_max_properties": self.ifc_max_properties,
            "ifc_max_quantities": self.ifc_max_quantities,
            "ifc_max_relations": self.ifc_max_relations,
            "html_tables": self.html_tables,
            "pdf_tables": self.pdf_tables,
            "date_iso_columns": self.date_iso_columns,
            "gtfs_indexes": self.gtfs_indexes,
            "spatial_geom": self.spatial_geom,
        }
        if crs_override is not None:
            payload["crs_override"] = list(crs_override)
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]

    def materialize(self, source: Source, *, crs_override: tuple[str, str] | None = None) -> SourceSql:
        """Returns the cached or freshly built SQLite database descriptor for `source`."""
        memo_key = (source.source_id, crs_override)
        cached = self._memo.get(memo_key)
        if cached is not None:
            return cached
        if crs_override is not None:
            base_res = self.materialize(source, crs_override=None)
            if not any(c.name in ("geom_type", "geometry_type") for t in base_res.tables for c in t.columns):
                self._memo[memo_key] = base_res
                return base_res
        inp = source_input(self.data_dir, source, self.reader_settings, self._cache_dir)
        spec = choose_reader(inp, self.reader_settings)
        base = self._base_dir()
        key = self._cache_key(source, spec.name, crs_override)
        db_path = base / f"{key}.sqlite"
        notable_path = base / f"{key}.notable"

        if db_path.is_file():
            try:
                tables, has_docs = _read_meta(db_path)
                res = SourceSql(source.source_id, source.original_file, spec.name, db_path, tables, has_docs)
                self._memo[memo_key] = res
                return res
            except (sqlite3.Error, ValueError, json.JSONDecodeError):
                db_path.unlink(missing_ok=True)

        if notable_path.is_file():
            res = SourceSql(source.source_id, source.original_file, spec.name, None, ())
            self._memo[memo_key] = res
            return res

        tmp_path = base / f"{key}.{os.getpid()}.tmp"
        tmp_path.unlink(missing_ok=True)
        used_tables: set[str] = {"_sql_meta", "_sql_source"}
        tables_list: list[TableMeta] = []
        has_docs = False
        try:
            with closing(sqlite3.connect(str(tmp_path))) as conn:
                conn.execute("PRAGMA synchronous = OFF")
                conn.execute("PRAGMA journal_mode = MEMORY")
                conn.execute("PRAGMA temp_store = MEMORY")
                conn.execute("PRAGMA cache_size = -65536")
                conn.execute(_META_DDL)
                conn.execute(_SOURCE_META_DDL)
                with conn:
                    tables_list, has_docs = _materialize_input(
                        conn, inp, spec.name, self.reader_settings, self.tool_settings, used_tables,
                        max_value_bytes=self.max_value_bytes, wkt_sniff_rows=self.wkt_sniff_rows,
                        crs_override=crs_override, index_min_rows=self.index_min_rows,
                        index_max_cols=self.index_max_cols, index_large_rows=self.index_large_rows,
                        index_large_max_cols=self.index_large_max_cols, key_exact_names=self.key_exact_names,
                        key_suffixes=self.key_suffixes, key_prefixes=self.key_prefixes,
                        ifc_max_entities=self.ifc_max_entities, ifc_max_properties=self.ifc_max_properties,
                        ifc_max_quantities=self.ifc_max_quantities, ifc_max_relations=self.ifc_max_relations,
                        html_tables=self.html_tables, pdf_tables=self.pdf_tables,
                        gtfs_indexes=self.gtfs_indexes, spatial_geom=self.spatial_geom,
                    )
                    if self.date_iso_columns:
                        for order in ("dmy", "mdy"):
                            conn.create_function(f"_iso_date_{order}", 1, _iso_or_none(order), deterministic=True)
                        tables_list = [_add_iso_date_columns(conn, meta) for meta in tables_list]
                    conn.execute("INSERT INTO _sql_source VALUES (?)", (int(has_docs),))
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        if not tables_list:
            tmp_path.unlink(missing_ok=True)
            notable_tmp = base / f"{key}.{os.getpid()}.notable.tmp"
            notable_tmp.write_text('{"tables":0}\n', encoding="utf-8")
            os.replace(notable_tmp, notable_path)
            res = SourceSql(source.source_id, source.original_file, spec.name, None, ())
        else:
            os.replace(tmp_path, db_path)
            res = SourceSql(source.source_id, source.original_file, spec.name, db_path, tuple(tables_list), has_docs)
        self._memo[memo_key] = res
        return res
