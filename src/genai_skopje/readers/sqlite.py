"""Streamed read-only SQLite and OGC GeoPackage readers using the standard library (#653, 18.11.2026).

Reads user tables one row at a time with PRAGMA query_only=ON and PRAGMA trusted_schema=OFF, skipping sqlite_*
metadata, virtual tables (RTree/FTS) with their shadow tables, OGC GeoPackage system tables, and tile pyramids.
Geometries in GeoPackage Binary format are summarized by geometry type, point count, SRS label, and bounding box
without emitting raw coordinate arrays.
"""

import itertools
import math
import re
import sqlite3
import struct
from collections.abc import Callable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Column, Key, Locator, LocatorError, TableHeader, TableRow, can_format
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError, Scalar
from genai_skopje.readers.jsondoc import scalar_text as json_scalar_text
from genai_skopje.readers.xlsx import number_text, scalar_text

_SQLITE_MAGIC = b"SQLite format 3\x00"
_SQLITE_HEADER_BYTES = 100
_LIMIT_REASON_PREFIXES = (
    "too many columns on ",
    "too many columns in ",
    "Expression tree is too large (maximum depth ",
)
_GPKG_APP_IDS = (b"GPKG", b"GP10")
_GPB_MAGIC = b"GP"
_BAD_TABLE_CHARS = re.compile(r"[|,=\r\n]+")
_ENV_DOUBLES = {0: 0, 1: 4, 2: 6, 3: 6, 4: 8}
_GPKG_SYSTEM_TABLES = frozenset({
    "gpkg_spatial_ref_sys", "gpkg_contents", "gpkg_geometry_columns", "gpkg_tile_matrix_set", "gpkg_tile_matrix",
    "gpkg_extensions", "gpkg_ogr_contents", "gpkg_metadata", "gpkg_metadata_reference", "gpkg_data_columns",
    "gpkg_data_column_constraints",
})
_SHADOW_SUFFIXES = ("rowid", "node", "parent", "data", "idx", "content", "docsize", "config", "segdir", "segments",
                    "stat")
_WKB_TYPES = {
    1: "Point", 2: "LineString", 3: "Polygon", 4: "MultiPoint", 5: "MultiLineString", 6: "MultiPolygon",
    7: "GeometryCollection", 8: "CircularString", 9: "CompoundCurve", 10: "CurvePolygon", 11: "MultiCurve",
    12: "MultiSurface", 15: "PolyhedralSurface", 16: "TIN", 17: "Triangle",
}
_POINT_SEQS = frozenset({2, 8})
_RING_SEQS = frozenset({3, 17})


def is_geopackage(inp: Input, settings: ReaderSettings) -> bool:
    """Whether `inp` is an OGC GeoPackage by its SQLite header application ID or a `gpkg_contents` table."""
    head = inp.head(_SQLITE_HEADER_BYTES)
    if len(head) < 72 or not head.startswith(_SQLITE_MAGIC):
        return False
    if head[68:72] in _GPKG_APP_IDS:
        return True
    if inp.size > settings.max_sqlite_bytes:
        return False
    try:
        with closing(_connect_readonly(inp.path, _read_mem_bytes(inp))) as conn:
            _apply_limits(conn, settings)
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND lower(name) = 'gpkg_contents' LIMIT 1"
            ).fetchone()
            return row is not None
    except sqlite3.Error:
        return False


@dataclass(frozen=True)
class _TableMeta:
    raw_name: str
    cited_name: str
    raw_cols: tuple[str, ...]
    cited_cols: tuple[str, ...]


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _try_decode(raw: bytes, encodings: tuple[str, ...]) -> str | None:
    for encoding in encodings:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return None


def _decode_text(raw: bytes, filename: str, settings: ReaderSettings) -> str:
    text = _try_decode(raw, settings.text_encodings)
    if text is None:
        raise ReadError("encoding", f"{filename} has text fitting none of {', '.join(settings.text_encodings)}.")
    return text


def _meta_str(val: object, settings: ReaderSettings) -> str | None:
    return _try_decode(val, settings.text_encodings) if isinstance(val, bytes) else None


def _citable_part(name: str) -> bool:
    return (bool(name) and name != "*" and not name.startswith("*.")
            and can_format(TableHeader(name)) and can_format(TableRow(name, 1))
            and can_format(Column(name)) and can_format(Key(name, "v")))


def _assign_names(raw_names: list[str], fallback_fmt: str) -> tuple[str, ...]:
    reserved = {name for name in raw_names if _citable_part(name)}
    assigned: list[str] = []
    taken: set[str] = set()
    for idx, raw in enumerate(raw_names, start=1):
        if _citable_part(raw) and raw not in taken:
            chosen = raw
        else:
            cleaned = " ".join(_BAD_TABLE_CHARS.sub(" ", raw).split())
            if _citable_part(cleaned):
                candidates = (cleaned if n == 1 else f"{cleaned} ({n})" for n in itertools.count(1))
            else:
                candidates = (fallback_fmt.format(n) for n in itertools.chain((idx,), itertools.count(1)))
            chosen = next(cand for cand in candidates if cand not in reserved and cand not in taken)
        taken.add(chosen)
        assigned.append(chosen)
    return tuple(assigned)


class _SqlText(bytes):
    """Raw UTF-8/8-bit bytes of an SQLite TEXT cell, distinct from plain BLOB bytes."""


def _connect_readonly(path: Path | None, data: bytes | None) -> sqlite3.Connection:
    if path is not None:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    else:
        assert data is not None
        conn = sqlite3.connect(":memory:")
        conn.deserialize(data)
    conn.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
    conn.execute("PRAGMA mmap_size = 0")
    conn.execute("PRAGMA query_only = ON")
    conn.execute("PRAGMA trusted_schema = OFF")
    conn.text_factory = _SqlText
    return conn


def _apply_limits(conn: sqlite3.Connection, settings: ReaderSettings) -> None:
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, settings.max_sqlite_value_bytes)
    conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, settings.max_sqlite_sql_bytes)
    conn.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, settings.max_sqlite_columns)
    conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, settings.max_sqlite_expr_depth)


def _probe_schema_ok(path: Path | None, data: bytes | None, settings: ReaderSettings | None) -> bool:
    try:
        with closing(_connect_readonly(path, data)) as probe:
            if settings is not None:
                _apply_limits(probe, settings)
            probe.execute("SELECT count(*) FROM sqlite_master").fetchall()
        return True
    except sqlite3.Error:
        return False


def _is_sqlite_limit_error(
    exc: Exception,
    *,
    path: Path | None = None,
    data: bytes | None = None,
    settings: ReaderSettings | None = None,
) -> bool:
    if not isinstance(exc, sqlite3.Error):
        return False
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(exc, sqlite3.DataError) or code == sqlite3.SQLITE_TOOBIG:
        return True
    if code == sqlite3.SQLITE_ERROR:
        return str(exc).startswith(_LIMIT_REASON_PREFIXES)
    if code == sqlite3.SQLITE_CORRUPT and settings is not None:
        return _probe_schema_ok(path, data, None) and not _probe_schema_ok(path, data, settings)
    return False


_T = TypeVar("_T")


def _read_mem_bytes(inp: Input) -> bytes | None:
    if inp.path is not None:
        return None
    with inp.open() as handle:
        raw = handle.read()
    if len(raw) >= 20 and (raw[18] == 2 or raw[19] == 2):
        buf = bytearray(raw)
        buf[18:20] = bytes(1 if b == 2 else b for b in buf[18:20])
        raw = bytes(buf)
    return raw


def _open_db(inp: Input, settings: ReaderSettings) -> closing[sqlite3.Connection]:
    conn = _connect_readonly(inp.path, _read_mem_bytes(inp))
    _apply_limits(conn, settings)
    return closing(conn)


def _with_db(
    inp: Input, settings: ReaderSettings, body: Callable[[sqlite3.Connection], Iterator[_T]],
) -> Iterator[_T]:
    if inp.size > settings.max_sqlite_bytes:
        raise ReadError("too_large", f"{inp.name} has {inp.size} bytes, over the limit of "
                                     f"{settings.max_sqlite_bytes}.")
    if inp.size < len(_SQLITE_MAGIC) or not inp.head(len(_SQLITE_MAGIC)).startswith(_SQLITE_MAGIC):
        raise ReadError("damaged", f"{inp.name} is not an SQLite database.")
    conn: sqlite3.Connection | None = None
    data: bytes | None = None
    failure: tuple[str, str] | None = None
    try:
        data = _read_mem_bytes(inp)
        conn = _connect_readonly(inp.path, data)
        _apply_limits(conn, settings)
        yield from body(conn)
    except (sqlite3.Error, OSError) as exc:
        if _is_sqlite_limit_error(exc, path=inp.path, data=data, settings=settings):
            failure = ("too_large", f"{inp.name} exceeds an SQLite reader limit.")
        else:
            failure = ("damaged", f"{inp.name} cannot be read as an SQLite database.")
    finally:
        if conn is not None:
            conn.close()
    if failure is not None:
        raise ReadError(*failure)


def _table_columns(conn: sqlite3.Connection, table: str, filename: str, settings: ReaderSettings) -> list[str]:
    rows = conn.execute(f"PRAGMA table_info({_quote_ident(table)})").fetchall()
    return [_decode_text(row[1], filename, settings) for row in rows]


def _meta_table(conn: sqlite3.Connection, present_folded: dict[str, str], table: str, required: set[str],
                filename: str, settings: ReaderSettings) -> str | None:
    actual = present_folded.get(table)
    if actual is None:
        return None
    cols = {c.casefold() for c in _table_columns(conn, actual, filename, settings)}
    return actual if required <= cols else None


def _load_schema(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings) -> tuple[
    list[_TableMeta], dict[int, str], set[tuple[str, str]], list[str]
]:
    master = conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY rowid").fetchall()
    all_tables = []
    vtabs: set[str] = set()
    for bname, bsql in master:
        name = _decode_text(bname, inp.name, settings)
        sql = _decode_text(bsql, inp.name, settings) if bsql is not None else ""
        all_tables.append(name)
        if sql.lstrip().upper().startswith("CREATE VIRTUAL TABLE"):
            vtabs.add(name.casefold())
    present_folded = {name.casefold(): name for name in all_tables}

    tile_tables: set[str] = set()
    feature_tables: list[str] = []
    if (tbl := _meta_table(conn, present_folded, "gpkg_contents", {"table_name", "data_type"}, inp.name, settings)):
        for btname, bdtype in conn.execute(f"SELECT table_name, data_type FROM {_quote_ident(tbl)}"):
            tname_str = _meta_str(btname, settings)
            dtype_str = _meta_str(bdtype, settings)
            if not (tname_str and dtype_str):
                continue
            tname = tname_str.casefold()
            dtype = dtype_str.strip().lower()
            if dtype == "tiles":
                tile_tables.add(tname)
            elif dtype == "features":
                feature_tables.append(tname)

    srs_map: dict[int, str] = {}
    if (tbl := _meta_table(conn, present_folded, "gpkg_spatial_ref_sys",
                           {"srs_id", "organization", "organization_coordsys_id", "srs_name"}, inp.name, settings)):
        query = f"SELECT srs_id, organization, organization_coordsys_id, srs_name FROM {_quote_ident(tbl)}"
        for srs_id, borg, org_id, bsrs_name in conn.execute(query):
            if not isinstance(srs_id, int) or srs_id <= 0:
                continue
            org = (_meta_str(borg, settings) or "").strip()
            srs_name = (_meta_str(bsrs_name, settings) or "").strip()
            if org and org.upper() != "NONE" and isinstance(org_id, int) and org_id > 0:
                srs_map[srs_id] = f"{org}:{org_id}"
            elif srs_name:
                srs_map[srs_id] = srs_name

    geom_cols: set[tuple[str, str]] = set()
    if (tbl := _meta_table(conn, present_folded, "gpkg_geometry_columns",
                           {"table_name", "column_name"}, inp.name, settings)):
        for btname, bcname in conn.execute(f"SELECT table_name, column_name FROM {_quote_ident(tbl)}"):
            tname_str = _meta_str(btname, settings)
            cname_str = _meta_str(bcname, settings)
            if tname_str and cname_str:
                geom_cols.add((tname_str.casefold(), cname_str.casefold()))

    raw_user: list[str] = []
    for raw_name in all_tables:
        folded = raw_name.casefold()
        if (folded.startswith("sqlite_") or folded in _GPKG_SYSTEM_TABLES or folded in tile_tables
                or folded in vtabs or any(folded == f"{vt}_{s}" for vt in vtabs for s in _SHADOW_SUFFIXES)):
            continue
        if len(raw_user) == settings.max_sqlite_tables:
            raise ReadError("too_large", f"{inp.name} has more than {settings.max_sqlite_tables} tables.")
        raw_user.append(raw_name)

    if not raw_user:
        raise ReadError("damaged", f"{inp.name} has no readable tables.")
    cited_tables = _assign_names(raw_user, "table_{}")
    user_tables: list[_TableMeta] = []
    for raw_name, cited in zip(raw_user, cited_tables):
        raw_cols = _table_columns(conn, raw_name, inp.name, settings)
        user_tables.append(_TableMeta(raw_name, cited, tuple(raw_cols), _assign_names(raw_cols, "column {}")))

    all_full = [f"{t.cited_name}.{c}" for t in user_tables for c in t.cited_cols]
    single_clash = (len(user_tables) == 1
                    and bool({f"{user_tables[0].cited_name}.{c}" for c in user_tables[0].cited_cols}
                             & set(user_tables[0].cited_cols)))
    if len(set(all_full)) != len(all_full) or single_clash:
        raise ReadError("damaged", f"{inp.name} has ambiguous table.column names.")
    present_users = {u.raw_name.casefold() for u in user_tables}
    feature_tables = [ft for ft in feature_tables if ft in present_users]
    return user_tables, srs_map, geom_cols, feature_tables


class _WkbReader:
    def __init__(self, blob: bytes, pos: int, name: str, max_depth: int) -> None:
        self.blob, self.pos, self.name, self.max_depth = blob, pos, name, max_depth
        self.pts = 0
        self.box: list[float] | None = None

    def read(self) -> tuple[str, int, list[float] | None]:
        kind = self._read_geom(0)
        return kind, self.pts, self.box

    def _unpack(self, fmt: str) -> tuple:
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.blob):
            raise ReadError("damaged", f"{self.name} has truncated WKB geometry.")
        vals = struct.unpack_from(fmt, self.blob, self.pos)
        self.pos += size
        return vals

    def _add_point(self, x: float, y: float) -> None:
        self.pts += 1
        if self.box is None:
            self.box = [x, y, x, y]
        else:
            self.box[0] = min(self.box[0], x)
            self.box[1] = min(self.box[1], y)
            self.box[2] = max(self.box[2], x)
            self.box[3] = max(self.box[3], y)

    def _consume_points(self, endian: str, dims: int, count: int) -> None:
        need = count * dims * 8
        if need > len(self.blob) - self.pos:
            raise ReadError("damaged", f"{self.name} has truncated WKB coordinates.")
        for idx in range(count):
            pt = struct.unpack_from(f"{endian}{dims}d", self.blob, self.pos + idx * dims * 8)
            x, y = pt[0], pt[1]
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ReadError("damaged", f"{self.name} has non-finite WKB coordinates.")
            self._add_point(x, y)
        self.pos += need

    def _read_geom(self, depth: int) -> str:
        if depth > self.max_depth:
            raise ReadError("damaged", f"{self.name} geometry is nested deeper than {self.max_depth} levels.")
        order = self._unpack("B")[0]
        if order not in (0, 1):
            raise ReadError("damaged", f"{self.name} has unknown WKB byte order.")
        endian = "<" if order == 1 else ">"
        raw_type = self._unpack(f"{endian}I")[0]
        has_srid = bool(raw_type & 0x20000000)
        ewkb_z = bool(raw_type & 0x80000000)
        ewkb_m = bool(raw_type & 0x40000000)
        dim_code, code = divmod(raw_type & 0x0FFFFFFF, 1000)
        dim_code *= 1000
        if dim_code not in (0, 1000, 2000, 3000) or code not in _WKB_TYPES:
            raise ReadError("damaged", f"{self.name} has an unknown WKB geometry type.")
        if has_srid:
            self._unpack(f"{endian}I")
        dims = 2 + int(ewkb_z or dim_code in (1000, 3000)) + int(ewkb_m or dim_code in (2000, 3000))
        if code == 1:
            pt = self._unpack(f"{endian}{dims}d")
            x, y = pt[0], pt[1]
            if math.isfinite(x) and math.isfinite(y):
                self._add_point(x, y)
            elif not (math.isnan(x) and math.isnan(y)):
                raise ReadError("damaged", f"{self.name} has non-finite WKB point.")
        elif code in _POINT_SEQS:
            count = self._unpack(f"{endian}I")[0]
            self._consume_points(endian, dims, count)
        elif code in _RING_SEQS:
            rings = self._unpack(f"{endian}I")[0]
            if rings * 4 > len(self.blob) - self.pos:
                raise ReadError("damaged", f"{self.name} has truncated WKB polygon rings.")
            for _ in range(rings):
                count = self._unpack(f"{endian}I")[0]
                self._consume_points(endian, dims, count)
        else:
            count = self._unpack(f"{endian}I")[0]
            if count * 5 > len(self.blob) - self.pos:
                raise ReadError("damaged", f"{self.name} has truncated WKB geometry collection.")
            for _ in range(count):
                self._read_geom(depth + 1)
        return _WKB_TYPES[code]


def _gpkg_geometry_lines(blob: bytes, srs_map: dict[int, str], filename: str, max_depth: int) -> list[str]:
    if len(blob) < 8 or blob[:2] != _GPB_MAGIC:
        raise ReadError("damaged", f"{filename} has an invalid GeoPackage geometry header.")
    flags = blob[3]
    endian = "<" if (flags & 1) else ">"
    env_ind = (flags >> 1) & 0x07
    if env_ind not in _ENV_DOUBLES:
        raise ReadError("damaged", f"{filename} has an invalid GeoPackage envelope indicator.")
    empty_flag = bool((flags >> 4) & 1)
    srs_id = struct.unpack_from(f"{endian}i", blob, 4)[0]
    env_count = _ENV_DOUBLES[env_ind]
    offset = 8 + env_count * 8
    if offset > len(blob):
        raise ReadError("damaged", f"{filename} has a truncated GeoPackage geometry envelope.")
    if env_count:
        env = struct.unpack_from(f"{endian}{env_count}d", blob, 8)
        if any(math.isinf(v) for v in env):
            raise ReadError("damaged", f"{filename} has a non-finite GeoPackage envelope.")
    srs_label = srs_map.get(srs_id)
    srs_suffix = f" ({srs_label})" if srs_label else ""
    if offset == len(blob) and empty_flag:
        return [f"geometry: empty with 0 points{srs_suffix}"]
    kind, pts, box = _WkbReader(blob, offset, filename, max_depth).read()
    unit = "point" if pts == 1 else "points"
    lines = [f"geometry: {kind} with {pts} {unit}{srs_suffix}"]
    if box is not None:
        lines.append("bbox: " + ", ".join(number_text(v) for v in box))
    return lines


def _format_cell(col_name: str, val: object, is_geom: bool, srs_map: dict[int, str],
                 filename: str, settings: ReaderSettings) -> tuple[str | None, Scalar | None, bool]:
    if val is None:
        return ("geometry: none", None, False) if is_geom else (None, None, False)
    if isinstance(val, int):
        return f"{col_name}: {val}", val, True
    if isinstance(val, float):
        if math.isfinite(val):
            return f"{col_name}: {number_text(val)}", val, True
        text = str(val)
        return f"{col_name}: {text}", text, True
    if isinstance(val, _SqlText):
        cleaned = " ".join(_decode_text(val, filename, settings).split())
        if not cleaned:
            return None, None, False
        return f"{col_name}: {cleaned}", cleaned, True
    assert isinstance(val, bytes)
    if is_geom:
        return "\n".join(_gpkg_geometry_lines(val, srs_map, filename, settings.max_markup_depth)), None, False
    if val.startswith(_GPB_MAGIC):
        try:
            return "\n".join(_gpkg_geometry_lines(val, srs_map, filename, settings.max_markup_depth)), None, False
        except ReadError:
            pass
    return f"{col_name}: <{len(val)} bytes>", None, False


def _row_content(table: _TableMeta, raw_row: tuple, geom_cols: set[tuple[str, str]], srs_map: dict[int, str],
                 filename: str, settings: ReaderSettings) -> tuple[str, tuple[tuple[str, Scalar], ...]]:
    if all(v is None for v in raw_row):
        return "", ()
    lines: list[str] = []
    fields: list[tuple[str, Scalar]] = []
    for raw_col, cited_col, val in zip(table.raw_cols, table.cited_cols, raw_row):
        is_geom = (table.raw_name.casefold(), raw_col.casefold()) in geom_cols
        line, field_val, keep_field = _format_cell(cited_col, val, is_geom, srs_map, filename, settings)
        if line is not None:
            lines.append(line)
        if keep_field:
            fields.append((f"{table.cited_name}.{cited_col}", field_val))
    return "\n".join(lines), tuple(fields)


def _iter_table_rows(conn: sqlite3.Connection, table: _TableMeta) -> Iterator[tuple[int, tuple]]:
    cols = ", ".join(_quote_ident(c) for c in table.raw_cols)
    cursor = conn.execute(f"SELECT {cols} FROM {_quote_ident(table.raw_name)}")
    for row_num, raw_row in enumerate(cursor, start=1):
        yield row_num, raw_row


def _bounded_rows(conn: sqlite3.Connection, tables: list[_TableMeta], filename: str,
                  limit: int) -> Iterator[tuple[_TableMeta, int, tuple]]:
    total_rows = 0
    for table in tables:
        for row_num, raw_row in _iter_table_rows(conn, table):
            total_rows += 1
            if total_rows > limit:
                raise ReadError("too_large", f"{filename} has more than {limit} rows.")
            yield table, row_num, raw_row


def _chunked(locator: Locator, text: str, fields: tuple[tuple[str, Scalar], ...], limit: int) -> Iterator[Piece]:
    for start in range(0, len(text), limit):
        yield Piece(locator, text[start:start + limit], fields if start == 0 else (), start > 0)


def _read_conn(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    limit = settings.max_chunk_chars
    total_rows = 0
    tables, srs_map, geom_cols, _ = _load_schema(conn, inp, settings)
    for table in tables:
        header_text = f"{table.cited_name} header: {'; '.join(table.cited_cols)}"
        yield from _chunked(TableHeader(table.cited_name), header_text, (), limit)
        for row_num, raw_row in _iter_table_rows(conn, table):
            total_rows += 1
            if total_rows > settings.max_sqlite_rows:
                raise ReadError("too_large", f"{inp.name} has more than {settings.max_sqlite_rows} rows.")
            text, fields = _row_content(table, raw_row, geom_cols, srs_map, inp.name, settings)
            if text:
                yield from _chunked(TableRow(table.cited_name, row_num), text, fields, limit)


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    return _with_db(inp, settings, lambda conn: _read_conn(conn, inp, settings))


def _target_table(tables: list[_TableMeta], feature_tables: list[str],
                  name: str) -> tuple[_TableMeta, str] | None:
    if name.startswith("*."):
        if len(feature_tables) != 1:
            return None
        feat = next(t for t in tables if t.raw_name.casefold() == feature_tables[0])
        col = name[2:]
        return (feat, col) if col in feat.cited_cols else None
    for table in tables:
        prefix = f"{table.cited_name}."
        if name.startswith(prefix) and (col := name[len(prefix):]) in table.cited_cols:
            return table, col
    if len(tables) == 1 and name in tables[0].cited_cols:
        return tables[0], name
    return None


def _resolve_conn(
    conn: sqlite3.Connection, inp: Input, locator: Locator, settings: ReaderSettings,
) -> str | None:
    tables, srs_map, geom_cols, feature_tables = _load_schema(conn, inp, settings)
    match locator:
        case TableHeader(table_name):
            found = next((t for t in tables if t.cited_name == table_name), None)
            if found is None:
                return None
            return f"{found.cited_name} header: {'; '.join(found.cited_cols)}"[:settings.max_chunk_chars]
        case Column(name):
            target = _target_table(tables, feature_tables, name)
            return name if target is not None else None
        case TableRow(table_name, want_row):
            for table, row_num, raw_row in _bounded_rows(conn, tables, inp.name, settings.max_sqlite_rows):
                if table.cited_name == table_name and row_num == want_row:
                    text, _ = _row_content(table, raw_row, geom_cols, srs_map, inp.name, settings)
                    return text[:settings.max_chunk_chars] if text else None
            return None
        case Key(field, value):
            target = _target_table(tables, feature_tables, field)
            if target is None:
                if "." not in field and len(tables) > 1:
                    raise LocatorError(f"{inp.name}: key {field} is ambiguous without a table prefix.")
                return None
            target_table, col_name = target
            full_field = f"{target_table.cited_name}.{col_name}"
            for table, _, raw_row in _bounded_rows(conn, tables, inp.name, settings.max_sqlite_rows):
                if table is target_table:
                    text, fields = _row_content(table, raw_row, geom_cols, srs_map, inp.name, settings)
                    if any(fk == full_field and value in (scalar_text(fv), json_scalar_text(fv)) for fk, fv in fields):
                        return text[:settings.max_chunk_chars]
            return None
    return None


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    return next(_with_db(inp, settings, lambda conn: iter((_resolve_conn(conn, inp, locator, settings),))))


SQLITE = ReaderSpec("sqlite", 1, _read, _resolve, None)
GPKG = ReaderSpec("gpkg", 1, _read, _resolve, None)
