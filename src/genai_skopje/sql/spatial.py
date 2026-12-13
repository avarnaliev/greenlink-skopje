"""Deterministic pure-stdlib spatial functions and EWKT serialization for SQLite (Package C, 25.11.2026).

Uses only the Python standard library and existing project coordinate modules (`genai_skopje.geo`,
`genai_skopje.sql.geometry`, and `genai_skopje.tools.geometry`) — zero third-party packages.
"""

from __future__ import annotations

import bisect
import functools
import json
import math
import re
import sqlite3
import struct
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeVar

from genai_skopje.geo import line_length, osgb36_to_bng, polygon_area, utm_zone, wgs84_to_bng, wgs84_to_utm
from genai_skopje.sql.geometry import (
    VERIFIED_CRS_TABLE,
    VerifiedCrs,
    _ENV_BYTES,
    _OUTER_GEOG_RE,
    _OUTER_PROJ_RE,
    _PROJ_NAME_RE,
    _WGS84_GEOG_NAME_RE,
    _WGS84_R_MEAN,
    _WKT_CANON,
    _WKT_HEAD,
    Point2D,
    _WkbCursor,
    _classify_crs,
    _collect_geojson,
    _extract_outer_wkt_epsg,
    _in_lonlat_bounds,
    _inspect_geog_wkt,
    _inspect_linear_unit,
    _line_length,
    _parse_wkb,
    _parse_wkt_coords,
    _poly_area,
    _pts_bbox,
    _split_top_level,
    _unproject_web_mercator,
    _unwrap_parens,
    inspect_context_crs,
    normalize_crs_link,
)
from genai_skopje.tools.geometry import (
    _GB_POLYGON,
    _OSGB36_GEO_CRS,
    _UTM_LAT_MAX,
    _UTM_LAT_MIN,
    _UTM_MAX_HALF_SPAN,
    _point_in_polygon as _pip_simple,
    normalize_crs,
)

_DEFAULT_MAX_WKT_BYTES = 65536
_DEFAULT_MAX_SEG_OPS = 100000
_DEFAULT_MAX_CACHE_VERTICES = 200000
_DEFAULT_GEODESIC_FINE_PAIRS = 2500
_DEFAULT_BARE_PROJ_MIN_COORD = 1000.0
_TRUNC_MARKER = "\u2026 [truncated"
_CTX_PROJ_RE = re.compile(r"^CONTEXT_PROJ:(.+):([+-]?(?:\d+(?:\.\d*)?|\.\d+))$", re.IGNORECASE)
_HEAD_EPSG_RE = re.compile(
    r"^\s*(?:EPSG\s*:{1,2}\s*(\d{4,6})|SRID\s*=\s*(\d{4,6})|urn:ogc:def:crs:epsg:[^:]*:(\d{4,6}))\b",
    re.IGNORECASE,
)
_EXACT_SRID_OR_EPSG_RE = re.compile(r"^(?:EPSG\s*:{1,2}\s*|SRID\s*=\s*)(\d{4,6})$", re.IGNORECASE)
_HEAD_CRS84_RE = re.compile(
    r"(?:\b(?:RFC7946:CRS84|OGC:CRS84|CRS84)\b|\+proj=(?:longlat|latlong)\b)",
    re.IGNORECASE,
)
_GPKG_POINT_SUMMARY_RE = re.compile(
    r"^geometry:\s*Point\s+with\s+1\s+point(?:\s*\(([^)]+)\))?\s*;\s*bbox:\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*,\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*,\s*\2\s*,\s*\3\s*$",
    re.IGNORECASE,
)
_PURE_EPSG_RE = re.compile(r"^EPSG:(\d+)$")
_SIGNED_INT_RE = re.compile(r"^[+-]?\d+$")
_ZERO_SRID_STR_RE = re.compile(r"^\+?0+$")
_NONINT_NUM_RE = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf(?:inity)?)$",
    re.IGNORECASE,
)
_NONPOS_EPSG_RE = re.compile(
    r"^(?:epsg\s*:{1,2}\s*(?:0+|-\d+)|"
    r"https?://(?:www\.)?opengis\.net/def/crs/epsg/[^/\s]+/(?:0+|-\d+)(?:/|$|\?))$",
    re.IGNORECASE,
)
_CRS_PREFIX_RE = re.compile(r"^CRS=([^;]+);\s*", re.IGNORECASE)
_CANON_SUFFIX_RE = re.compile(r"(?:\|pm=[^|]+)?\|(?:m=[^|]+|u=[^|]+|ang=[^|]+|deg|unknown)$")
_FAST_WKT_PT_RE = re.compile(
    r"^(?:SRID=(\d+);|CRS=([^;]+);)?POINT\s*\(\s*"
    r"([+-]?(?:\d{1,24}(?:\.\d{0,24})?|\.\d{1,24})(?:[eE][+-]?\d{1,3})?)\s+"
    r"([+-]?(?:\d{1,24}(?:\.\d{0,24})?|\.\d{1,24})(?:[eE][+-]?\d{1,3})?)\s*\)$",
    re.IGNORECASE,
)
_NO_CRS = object()
_SPATIAL_GEOM_COL_NAMES = frozenset({
    "geom", "geom_wkt", "wkt", "geometry", "geom_type", "geometry_type", "bbox_min_x",
})
_EPS = 1e-9

if TYPE_CHECKING:  # pragma: no cover
    from genai_skopje.sql.engine import SessionTable

SPATIAL_SCHEMA_NOTE = (
    "Spatial SQLite functions (deterministic, metres / m\u00b2; "
    "EWKT serializes geometries as SRID=<code>;WKT or CRS=<encoded>;WKT; "
    "SRID=0 and CRS argument 0 mean no SRID (bare geometry); "
    "unknown SRID/CRS values are preserved and compared planarly "
    "when both sides share the same canonical CRS (code and unit), "
    "returning NULL on unsupported projection or unknown metric unit; "
    "coordinate args use x = lon/easting, y = lat/northing; "
    "bare lon/lat default to EPSG:4326 unless a geographic context CRS overrides, so pass crs/pt_crs for projected "
    "or non-WGS84 coordinates without context CRS): "
    "ST_Distance(g1, g2[, crs]) / ST_Distance(x1, y1, x2, y2[, crs]) -> m, "
    "ST_DWithin(g1, g2, dist_m[, crs]) -> 0/1, "
    "ST_Contains(outer_geom, inner_geom) / ST_Within(inner_geom, outer_geom) -> 0/1, "
    "ST_PointInPolygon(x, y, poly_geom[, pt_crs]) -> 0/1, "
    "ST_Intersects(g1, g2) -> 0/1, "
    "ST_Area(geom[, crs]) -> m\u00b2, ST_Length(geom[, crs]) -> m, ST_Perimeter(geom[, crs]) -> m, "
    "ST_Point(x, y[, crs]), ST_Centroid(geom), ST_X(pt), ST_Y(pt), ST_GeometryType(geom), "
    "ST_GeomFromText(wkt[, crs]), ST_GeomFromGeoJSON(json), ST_SetSRID(geom, crs)."
)


def has_spatial_columns(tables: Sequence[SessionTable]) -> bool:
    """Whether any table in `tables` exposes geometry or coordinate-pair columns suitable for `ST_*`."""
    for st in tables:
        lows = {c.name.lower() for c in st.meta.columns if c.name != "_row"}
        if lows & _SPATIAL_GEOM_COL_NAMES or any(cn.startswith("geom_") for cn in lows):
            return True
        has_lat = any(cn in ("lat", "latitude") or cn.endswith(("_lat", "_latitude")) for cn in lows)
        has_lon = any(cn in ("lon", "lng", "longitude") or cn.endswith(("_lon", "_lng", "_longitude")) for cn in lows)
        if has_lat and has_lon:
            return True
        has_east = any(cn == "easting" or cn.endswith("_easting") for cn in lows)
        has_north = any(cn == "northing" or cn.endswith("_northing") for cn in lows)
        if has_east and has_north:
            return True
        if ("x" in lows and "y" in lows) or (
            any(cn.endswith("_x") and not cn.startswith("bbox_") for cn in lows)
            and any(cn.endswith("_y") and not cn.startswith("bbox_") for cn in lows)
        ):
            return True
    return False


@dataclass(frozen=True)
class ParsedGeom:
    geom_type: str
    points: tuple[Point2D, ...] = ()
    lines: tuple[tuple[Point2D, ...], ...] = ()
    polys: tuple[tuple[tuple[Point2D, ...], ...], ...] = ()
    crs: str | None = None
    bbox_val: tuple[float, float, float, float] | None = None
    _hash: int = field(init=False, repr=False, compare=False)
    n_vertices: int = field(init=False, repr=False, compare=False)
    op_count: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "_hash", hash((self.geom_type, self.points, self.lines, self.polys, self.crs, self.bbox_val)),
        )
        n_v = len(self.points)
        seg_cnt = 0
        for ln in self.lines:
            n_v += len(ln)
            seg_cnt += max(0, len(ln) - 1)
        for poly in self.polys:
            for r in poly:
                n_v += len(r)
                seg_cnt += len(r) - 1 if (len(r) > 1 and r[0] == r[-1]) else len(r)
        object.__setattr__(self, "n_vertices", max(1, n_v))
        object.__setattr__(self, "op_count", max(1, len(self.points) + seg_cnt))

    def __hash__(self) -> int:
        return self._hash

    def all_points(self) -> list[Point2D]:
        pts: list[Point2D] = list(self.points)
        for ln in self.lines:
            pts.extend(ln)
        for poly in self.polys:
            for ring in poly:
                pts.extend(ring)
        return pts

    def bbox(self) -> tuple[float, float, float, float] | None:
        return self.bbox_val if self.bbox_val is not None else _pts_bbox(self.all_points())

    def map_points(self, fn: Callable[[float, float], Point2D], new_crs: str | None) -> ParsedGeom:
        if self.geom_type == "Point":
            px, py = fn(self.points[0][0], self.points[0][1])
            return ParsedGeom("Point", points=((px, py),), crs=new_crs, bbox_val=(px, py, px, py))
        new_pts = tuple(fn(x, y) for x, y in self.points)
        new_lns = tuple(tuple(fn(x, y) for x, y in ln) for ln in self.lines)
        new_pls = tuple(tuple(tuple(fn(x, y) for x, y in ring) for ring in poly) for poly in self.polys)
        flat: list[Point2D] = list(new_pts)
        for ln in new_lns:
            flat.extend(ln)
        for poly in new_pls:
            for ring in poly:
                flat.extend(ring)
        return ParsedGeom(
            geom_type=self.geom_type,
            points=new_pts,
            lines=new_lns,
            polys=new_pls,
            crs=new_crs,
            bbox_val=_pts_bbox(flat),
        )


def _fmt_num(val: float) -> str:
    if val == 0.0:
        return "0"
    if val.is_integer() and abs(val) < 1e15:
        return str(int(val))
    return repr(val)


def _fmt_pt(pt: Point2D) -> str:
    return f"{_fmt_num(pt[0])} {_fmt_num(pt[1])}"


def _is_zero_srid_arg(crs_arg: object) -> bool:
    if isinstance(crs_arg, bool):
        return False
    if isinstance(crs_arg, (int, float)):
        return crs_arg == 0.0
    if isinstance(crs_arg, str):
        return _ZERO_SRID_STR_RE.match(crs_arg.strip()) is not None
    return False


@functools.lru_cache(maxsize=256, typed=True)
def _normalize_crs_arg(crs_arg: object) -> str | None:
    if crs_arg is None or isinstance(crs_arg, bool):
        return None
    if isinstance(crs_arg, (int, float)):
        if not math.isfinite(crs_arg) or float(crs_arg) != int(crs_arg) or int(crs_arg) <= 0:
            return None
        return f"EPSG:{int(crs_arg)}"
    s = str(crs_arg).strip()
    if not s or s.lower() == "undefined":
        return None
    if _SIGNED_INT_RE.match(s) is not None:
        ival = int(s)
        return f"EPSG:{ival}" if ival > 0 else None
    if _NONINT_NUM_RE.match(s) is not None:
        return None
    if _CTX_PROJ_RE.match(s) is not None:
        return s
    s = normalize_crs_link(s) or s
    if s.upper() == "RFC7946:CRS84":
        return "OGC:CRS84"
    res = normalize_crs(s)
    return None if _NONPOS_EPSG_RE.match(res) is not None else res


@functools.lru_cache(maxsize=256, typed=True)
def _resolve_srid_code(crs_hint: object) -> int | None:
    norm = _normalize_crs_arg(crs_hint)
    if norm is None:
        return None
    m_ctx = _CTX_PROJ_RE.match(norm)
    if m_ctx is not None:
        return _resolve_srid_code(m_ctx.group(1))
    head = norm.split("[", 1)[0].strip()
    if _HEAD_CRS84_RE.search(head) is not None:
        return 4326
    m_lead = _HEAD_EPSG_RE.match(head)
    if m_lead is not None:
        code = int(m_lead.group(1) or m_lead.group(2) or m_lead.group(3))
        return code if code > 0 else None
    return _extract_outer_wkt_epsg(norm)


def _has_valid_ring(ring: Sequence[Point2D]) -> bool:
    pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
    return len(pts) >= 3


def _geom_from_parts(
    gtype: str,
    points: Sequence[Point2D],
    lines: Sequence[Sequence[Point2D]],
    polys: Sequence[Sequence[Sequence[Point2D]]],
    crs: str | None,
) -> ParsedGeom | None:
    if gtype == "GeometryCollection":
        buckets = int(bool(points)) + int(bool(lines)) + int(bool(polys))
        if buckets != 1:
            return None
        if points:
            gtype = "Point" if len(points) == 1 else "MultiPoint"
        elif lines:
            gtype = "LineString" if len(lines) == 1 else "MultiLineString"
        else:
            gtype = "Polygon" if len(polys) == 1 else "MultiPolygon"

    if gtype == "Point":
        return (
            ParsedGeom("Point", points=(points[0],), crs=crs, bbox_val=(points[0][0], points[0][1], points[0][0], points[0][1]))
            if len(points) == 1 else None
        )
    if gtype == "MultiPoint":
        pts_t = tuple(points)
        return ParsedGeom("MultiPoint", points=pts_t, crs=crs, bbox_val=_pts_bbox(pts_t)) if pts_t else None
    if gtype == "LineString":
        return (
            ParsedGeom("LineString", lines=(tuple(lines[0]),), crs=crs, bbox_val=_pts_bbox(lines[0]))
            if len(lines) == 1 and len(lines[0]) >= 2
            else None
        )
    if gtype == "MultiLineString":
        valid_l = tuple(tuple(ln) for ln in lines if len(ln) >= 2)
        return (
            ParsedGeom("MultiLineString", lines=valid_l, crs=crs, bbox_val=_pts_bbox(p for ln in valid_l for p in ln))
            if valid_l and len(valid_l) == len(lines) else None
        )
    if gtype == "Polygon":
        if len(polys) != 1 or not polys[0]:
            return None
        rings = tuple(tuple(r) for r in polys[0] if _has_valid_ring(r))
        return (
            ParsedGeom("Polygon", polys=(rings,), crs=crs, bbox_val=_pts_bbox(p for r in rings for p in r))
            if len(rings) == len(polys[0]) else None
        )
    if gtype == "MultiPolygon":
        if not polys:
            return None
        valid_p: list[tuple[tuple[Point2D, ...], ...]] = []
        for poly in polys:
            rings = tuple(tuple(r) for r in poly if _has_valid_ring(r))
            if not rings or len(rings) != len(poly):
                return None
            valid_p.append(rings)
        vp_t = tuple(valid_p)
        return ParsedGeom("MultiPolygon", polys=vp_t, crs=crs, bbox_val=_pts_bbox(p for pl in vp_t for r in pl for p in r))
    return None


def _parsed_to_wkt(geom: ParsedGeom, *, srid: int | None = None, max_bytes: int = _DEFAULT_MAX_WKT_BYTES) -> str | None:
    gt = geom.geom_type
    if gt == "Point":
        body = f"POINT ({_fmt_pt(geom.points[0])})"
    elif gt == "MultiPoint":
        body = f"MULTIPOINT ({', '.join(f'({_fmt_pt(p)})' for p in geom.points)})"
    elif gt == "LineString":
        body = f"LINESTRING ({', '.join(_fmt_pt(p) for p in geom.lines[0])})"
    elif gt == "MultiLineString":
        body = f"MULTILINESTRING ({', '.join(f'({', '.join(_fmt_pt(p) for p in ln)})' for ln in geom.lines)})"
    elif gt == "Polygon":
        body = f"POLYGON ({', '.join(f'({', '.join(_fmt_pt(p) for p in r)})' for r in geom.polys[0])})"
    else:
        polys_s = ", ".join(
            f"({', '.join(f'({', '.join(_fmt_pt(p) for p in r)})' for r in poly)})"
            for poly in geom.polys
        )
        body = f"MULTIPOLYGON ({polys_s})"
    full = f"SRID={srid};{body}" if srid is not None else body
    if max_bytes > 0 and len(full.encode("utf-8")) > max_bytes:
        return None
    return full


def _encode_ewkt_crs(crs: str) -> str:
    return crs.replace("%", "%25").replace(";", "%3B").replace("\r", "%0D").replace("\n", "%0A")


def _decode_ewkt_crs(encoded: str) -> str:
    return encoded.replace("%0A", "\n").replace("%0D", "\r").replace("%3B", ";").replace("%25", "%")


def _serialize_geom_wkt(geom: ParsedGeom | None) -> str | None:
    """Losslessly serializes `geom` with its exact stored CRS (`SRID=<code>;` or `CRS=<encoded>;`), never deciding CRS."""
    if geom is None:
        return None
    if geom.crs is None:
        return _parsed_to_wkt(geom, srid=None, max_bytes=0)
    m_ep = _PURE_EPSG_RE.match(geom.crs)
    if m_ep is not None:
        return _parsed_to_wkt(geom, srid=int(m_ep.group(1)), max_bytes=0)
    body = _parsed_to_wkt(geom, srid=None, max_bytes=0)
    assert body is not None
    return f"CRS={_encode_ewkt_crs(geom.crs)};{body}"


def _extract_geojson_crs(doc: dict) -> str | None:
    crs_obj = doc.get("crs")
    if isinstance(crs_obj, dict):
        props = crs_obj.get("properties")
        if isinstance(props, dict) and isinstance(props.get("name"), str):
            return props["name"].strip() or None
    return None


def _parse_geojson_dict(doc: object, crs_hint: str | None = None) -> ParsedGeom | None:
    if not isinstance(doc, dict):
        return None
    eff_crs = crs_hint or _extract_geojson_crs(doc)
    target: object = doc
    if doc.get("type") == "Feature":
        target = doc.get("geometry")
        if isinstance(target, dict) and eff_crs is None:
            eff_crs = _extract_geojson_crs(target)
    points: list[Point2D] = []
    lines: list[list[Point2D]] = []
    polys: list[list[list[Point2D]]] = []
    gtype = _collect_geojson(target, points, lines, polys)
    if gtype is None:
        return None
    return _geom_from_parts(gtype, points, lines, polys, _normalize_crs_arg(eff_crs))


def _serialize_ewkt_with_crs(
    parsed: ParsedGeom,
    raw_crs: str | None,
    *,
    fallback_srid: int | None = None,
    max_bytes: int = _DEFAULT_MAX_WKT_BYTES,
) -> str | None:
    norm_crs = _normalize_crs_arg(raw_crs)
    srid = _resolve_srid_code(raw_crs)
    box = parsed.bbox()
    if norm_crs is not None:
        r_full = _resolve_crs(norm_crs, box)
        if r_full.kind == "invalid":
            return _parsed_to_wkt(parsed, srid=None, max_bytes=max_bytes)
        cand_srid = srid if srid is not None else (fallback_srid if (fallback_srid and fallback_srid > 0) else None)
        if cand_srid is not None:
            r_srid = _resolve_crs(f"EPSG:{cand_srid}", box)
            if srid is not None and (r_srid.kind, r_srid.canon, r_srid.scale) == (
                r_full.kind,
                r_full.canon,
                r_full.scale,
            ):
                return _parsed_to_wkt(parsed, srid=cand_srid, max_bytes=max_bytes)
            if (
                srid is None
                and r_full.kind in ("projected", "web_mercator", "geographic")
                and r_srid.kind == r_full.kind
                and abs(r_srid.scale - r_full.scale) <= 1e-12
            ):
                return _parsed_to_wkt(parsed, srid=cand_srid, max_bytes=max_bytes)
        body = _parsed_to_wkt(parsed, srid=None, max_bytes=0)
        assert body is not None
        full = f"CRS={_encode_ewkt_crs(norm_crs)};{body}"
        return None if (max_bytes > 0 and len(full.encode("utf-8")) > max_bytes) else full
    srid_out = fallback_srid if (fallback_srid and fallback_srid > 0) else None
    return _parsed_to_wkt(parsed, srid=srid_out, max_bytes=max_bytes)


def geojson_to_wkt(
    geom: object, crs_hint: str | None = None, *, max_bytes: int = _DEFAULT_MAX_WKT_BYTES,
) -> str | None:
    """Serializes a GeoJSON geometry dict into EWKT (`SRID=<code>;...`, `CRS=<encoded>;...`) or bare WKT."""
    parsed = _parse_geojson_dict(geom, crs_hint)
    if parsed is None:
        return None
    eff_raw = crs_hint if crs_hint is not None else parsed.crs
    return _serialize_ewkt_with_crs(parsed, eff_raw, max_bytes=max_bytes)


def gpkg_wkb_to_wkt(
    blob: bytes, crs_hint: str | None = None, *, max_bytes: int = _DEFAULT_MAX_WKT_BYTES,
) -> str | None:
    """Serializes a GeoPackage Binary (`GP`) or WKB/EWKB blob into EWKT or bare WKT."""
    if not isinstance(blob, (bytes, bytearray)) or not blob:
        return None
    raw = bytes(blob)
    offset = 0
    gp_srid: int | None = None
    if raw.startswith(b"GP"):
        if len(raw) < 8 or (raw[3] & 0x10):
            return None
        env_bytes = _ENV_BYTES.get((raw[3] >> 1) & 0x07)
        if env_bytes is None or 8 + env_bytes >= len(raw):
            return None
        gp_endian = "<" if (raw[3] & 0x01) else ">"
        (gp_srid,) = struct.unpack_from(f"{gp_endian}i", raw, 4)
        offset = 8 + env_bytes
    points: list[Point2D] = []
    lines: list[list[Point2D]] = []
    polys: list[list[list[Point2D]]] = []
    try:
        gname, ewkb_srid = _parse_wkb(_WkbCursor(raw, offset), points, lines, polys)
    except (ValueError, struct.error):
        return None
    parsed = _geom_from_parts(gname, points, lines, polys, None)
    if parsed is None:
        return None
    fb_srid = (
        (ewkb_srid if (ewkb_srid and ewkb_srid > 0) else gp_srid)
        if (crs_hint is None or _normalize_crs_arg(crs_hint) is not None)
        else None
    )
    return _serialize_ewkt_with_crs(parsed, crs_hint, fallback_srid=fb_srid, max_bytes=max_bytes)


def _bare_point_crs(
    x: float,
    y: float,
    *,
    default_crs: str | None = None,
    allow_lonlat_wgs84: bool = False,
) -> str | None:
    """Single source of truth for the CRS of a bare point `(x, y)` without an explicit SRID."""
    in_ll = -180.0 <= x <= 180.0 and -90.0 <= y <= 90.0
    if default_crs:
        res = _resolve_crs_cached(default_crs, in_ll, None)
        if res.kind == "geographic" and in_ll:
            return _normalize_crs_arg(default_crs)
        if res.kind in ("projected", "web_mercator") and not in_ll:
            return _normalize_crs_arg(default_crs)
    if not in_ll:
        return None
    return "EPSG:4326" if allow_lonlat_wgs84 else None


def _promote_bare_point(geom: ParsedGeom, *, default_crs: str | None) -> ParsedGeom:
    if geom.geom_type != "Point":
        return geom
    crs = _bare_point_crs(
        geom.points[0][0],
        geom.points[0][1],
        default_crs=default_crs,
        allow_lonlat_wgs84=True,
    )
    return ParsedGeom("Point", geom.points, crs=crs, bbox_val=geom.bbox_val) if crs is not None else geom


def _build_point(
    x: object,
    y: object,
    *,
    crs_override: object = _NO_CRS,
    default_crs: str | None = None,
) -> ParsedGeom | None:
    """Single point constructor returning `ParsedGeom` (never text) for `ST_Point`, `PIP`, `ST_Distance`, and parser."""
    fx, fy = _finite_float(x), _finite_float(y)
    if fx is None or fy is None:
        return None
    if crs_override is not _NO_CRS and not _is_zero_srid_arg(crs_override):
        norm = _normalize_crs_arg(crs_override)
        if norm is None:
            return None
        return ParsedGeom("Point", points=((fx, fy),), crs=norm, bbox_val=(fx, fy, fx, fy))
    pt_crs = _bare_point_crs(fx, fy, default_crs=default_crs)
    return ParsedGeom("Point", points=((fx, fy),), crs=pt_crs, bbox_val=(fx, fy, fx, fy))


def _apply_default_crs(geom: ParsedGeom, default_crs: str | None) -> ParsedGeom:
    if geom.crs is not None or not default_crs:
        return geom
    box = geom.bbox()
    res = _resolve_crs(default_crs, box)
    if res.kind not in ("geographic", "projected", "web_mercator") or (
        res.kind in ("projected", "web_mercator") and _in_lonlat_bounds(box)
    ):
        return geom
    return ParsedGeom(geom.geom_type, geom.points, geom.lines, geom.polys, _normalize_crs_arg(default_crs), box)


def _fast_parse_coords(text: str) -> list[Point2D]:
    if "(" in text or ")" in text:
        return _parse_wkt_coords(text)
    pts: list[Point2D] = []
    for item in text.split(","):
        toks = item.split()
        if len(toks) < 2 or not (math.isfinite(x := float(toks[0])) and math.isfinite(y := float(toks[1]))):
            raise ValueError("bad coord")
        pts.append((x, y))
    return pts


_T = TypeVar("_T")


class SpatialCache:
    """Session-scoped vertex-bounded LRU cache for parsed/projected geometries and sweep indexes."""

    def __init__(self, max_vertices: int = _DEFAULT_MAX_CACHE_VERTICES) -> None:
        self.max_vertices = max(0, max_vertices)
        self._entries: OrderedDict[tuple[object, ...], tuple[object, int]] = OrderedDict()
        self._total_vertices = 0
        self.hits = 0
        self.misses = 0
        self._marks: dict[str, None] = {}

    @property
    def marks(self) -> list[str]:
        return list(self._marks)

    def add_mark(self, mark: str) -> None:
        self._marks[mark] = None

    @property
    def total_vertices(self) -> int:
        return self._total_vertices

    def get(self, key: tuple[object, ...]) -> tuple[bool, object]:
        item = self._entries.get(key)
        if item is None:
            self.misses += 1
            return False, None
        self._entries.move_to_end(key)
        self.hits += 1
        return True, item[0]

    def put(self, key: tuple[object, ...], value: object, weight: int) -> None:
        if value is None:
            return
        w = max(1, weight)
        if self.max_vertices <= 0 or w > self.max_vertices:
            return
        old = self._entries.pop(key, None)
        if old is not None:
            self._total_vertices -= old[1]
        while self._entries and self._total_vertices + w > self.max_vertices:
            _, (_, old_w) = self._entries.popitem(last=False)
            self._total_vertices -= old_w
        self._entries[key] = (value, w)
        self._total_vertices += w

    def get_or_put(
        self,
        key: tuple[object, ...],
        compute: Callable[[], _T],
        weight: int | Callable[[_T], int] = 1,
    ) -> _T:
        hit, cached = self.get(key)
        if hit:
            return cached  # type: ignore[return-value]
        val = compute()
        self.put(key, val, weight(val) if callable(weight) else weight)
        return val

    def clear(self) -> None:
        self._entries.clear()
        self._total_vertices = 0


_DISABLED_CACHE = SpatialCache(max_vertices=0)


def _parse_geom_text_uncached(
    raw: object, *, crs_override: object = None, default_crs: str | None = None,
) -> ParsedGeom | None:
    if isinstance(raw, (bytes, bytearray)):
        wkt_from_b = gpkg_wkb_to_wkt(bytes(raw), None, max_bytes=0)
        if wkt_from_b is None:
            return None
        text = wkt_from_b
    else:
        text = str(raw).strip()
    if not text or _TRUNC_MARKER in text:
        return None

    clear_crs = _is_zero_srid_arg(crs_override)
    ov_crs = None if clear_crs else _normalize_crs_arg(crs_override)
    if crs_override is not None and not clear_crs and ov_crs is None:
        return None

    if text.startswith("{"):
        try:
            doc = json.loads(text)
        except ValueError:
            return None
        gj = _parse_geojson_dict(doc, None)
        if gj is None:
            return None
        eff_gj_crs = (
            None
            if clear_crs
            else (ov_crs or gj.crs or ("EPSG:4326" if _in_lonlat_bounds(gj.bbox()) else None))
        )
        if gj.geom_type == "Point":
            return _build_point(
                gj.points[0][0], gj.points[0][1], crs_override=eff_gj_crs or _NO_CRS, default_crs=default_crs,
            )
        return _apply_default_crs(
            ParsedGeom(gj.geom_type, gj.points, gj.lines, gj.polys, eff_gj_crs, gj.bbox_val), default_crs,
        )

    m_gp = _GPKG_POINT_SUMMARY_RE.match(text)
    if m_gp is not None:
        srs_lbl, xs, ys = m_gp.group(1), m_gp.group(2), m_gp.group(3)
        pt_crs = None if clear_crs else (ov_crs or _normalize_crs_arg(srs_lbl))
        return _build_point(xs, ys, crs_override=pt_crs or _NO_CRS, default_crs=default_crs)

    emb_crs: str | None = None
    m_cpfx = _CRS_PREFIX_RE.match(text)
    if m_cpfx is not None:
        emb_crs = _normalize_crs_arg(_decode_ewkt_crs(m_cpfx.group(1)))
        if emb_crs is None:
            return None
        text = text[m_cpfx.end():]
    match = _WKT_HEAD.match(text)
    if match is None or (emb_crs is not None and match.group(1) is not None):
        return None
    srid_str, raw_type, _ = match.groups()
    body = text[match.end():].strip()
    if not body or body.upper() == "EMPTY":
        return None
    gtype = _WKT_CANON[raw_type.upper()]
    srid_val = int(srid_str) if srid_str else 0
    eff_crs = None if clear_crs else (ov_crs or emb_crs or (f"EPSG:{srid_val}" if srid_val > 0 else None))
    points: list[Point2D] = []
    lines: list[list[Point2D]] = []
    polys: list[list[list[Point2D]]] = []
    try:
        inner = _unwrap_parens(body)
        if gtype in ("Point", "MultiPoint"):
            points = _fast_parse_coords(inner)
        elif gtype == "LineString":
            lines = [_fast_parse_coords(inner)]
        elif gtype == "MultiLineString":
            lines = [_fast_parse_coords(_unwrap_parens(p)) for p in _split_top_level(inner)]
        elif gtype == "Polygon":
            if len(inner) >= 2 and inner[0] == "(" and inner[-1] == ")" and "(" not in inner[1:-1]:
                polys = [[_fast_parse_coords(inner[1:-1])]]
            else:
                polys = [[_fast_parse_coords(_unwrap_parens(r)) for r in _split_top_level(inner)]]
        else:
            polys = [
                [_fast_parse_coords(_unwrap_parens(r)) for r in _split_top_level(_unwrap_parens(poly_part))]
                for poly_part in _split_top_level(inner)
            ]
    except ValueError:
        return None
    parsed = _geom_from_parts(gtype, points, lines, polys, eff_crs)
    if parsed is None:
        return None
    if parsed.geom_type == "Point":
        return _build_point(
            parsed.points[0][0], parsed.points[0][1], crs_override=eff_crs or _NO_CRS, default_crs=default_crs,
        )
    return _apply_default_crs(parsed, default_crs)


def _parse_geom_text(
    raw: object,
    *,
    crs_override: object = None,
    default_crs: str | None = None,
    cache: SpatialCache = _DISABLED_CACHE,
) -> ParsedGeom | None:
    if raw is None or isinstance(raw, (bool, int, float)) or isinstance(crs_override, bool):
        return None
    if crs_override is None and isinstance(raw, str):
        m_fpt = _FAST_WKT_PT_RE.match(raw.strip())
        if m_fpt is not None:
            srid_grp, crs_grp, xs, ys = m_fpt.groups()
            if crs_grp:
                pt_ov: object = _normalize_crs_arg(_decode_ewkt_crs(crs_grp))
                if pt_ov is None:
                    return None
            else:
                srid_num = int(srid_grp) if srid_grp else 0
                pt_ov = f"EPSG:{srid_num}" if srid_num > 0 else _NO_CRS
            return _build_point(float(xs), float(ys), crs_override=pt_ov, default_crs=default_crs)
    raw_units = ((len(raw) if isinstance(raw, (bytes, bytearray)) else len(str(raw))) + 63) // 64
    return cache.get_or_put(
        ("parse", raw, crs_override, default_crs),
        lambda: _parse_geom_text_uncached(raw, crs_override=crs_override, default_crs=default_crs),
        lambda res: max(res.n_vertices, raw_units) if res is not None else 0,
    )


def _finite_float(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(str(val).strip())
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _base_crs_code(canon: str) -> str:
    return _CANON_SUFFIX_RE.sub("", canon)


def _canon_for_kind(kind: str, base_code: str, scale: float, extra_tag: str = "") -> str:
    if kind in ("projected", "web_mercator"):
        return base_code if abs(scale - 1.0) <= 1e-12 else f"{base_code}|m={scale:.12g}"
    if kind == "geographic":
        return f"{base_code}|deg"
    return f"{base_code}|{extra_tag}" if extra_tag else f"{base_code}|unknown"


@dataclass(frozen=True)
class ResolvedCrs:
    kind: str
    canon: str
    scale: float
    same_as_context: bool
    geodesic_ok: bool = False

    @property
    def code(self) -> str:
        return _base_crs_code(self.canon)


def _same_crs(r1: ResolvedCrs, r2: ResolvedCrs) -> bool:
    return r1.kind != "invalid" and r2.kind != "invalid" and bool(r1.canon) and r1.canon == r2.canon


def _resolve_crs_uncached(
    crs: object,
    in_lonlat: bool,
    default_crs: str | None,
) -> ResolvedCrs:
    if crs is None or (isinstance(crs, str) and not crs.strip()):
        return ResolvedCrs("none", "", 1.0, False)
    norm = _normalize_crs_arg(crs)
    if norm is None:
        return ResolvedCrs("invalid", "", 1.0, False)

    geodesic_ok = False
    extra_tag = ""
    m_ctx = _CTX_PROJ_RE.match(norm)
    if m_ctx is not None:
        inner = _resolve_crs_cached(m_ctx.group(1), True, None)
        c_scale = float(m_ctx.group(2))
        if (
            not (math.isfinite(c_scale) and c_scale > 0.0)
            or inner.kind in ("invalid", "geographic")
            or not inner.code
        ):
            return ResolvedCrs("invalid", "", 1.0, False)
        base_code = inner.code
        scale = 1.0 if abs(c_scale - 1.0) <= 1e-12 else c_scale
        explicit_unit = True
        verified = VERIFIED_CRS_TABLE.get(base_code)
        if verified is not None and verified.kind == "world_mercator":
            kind = "unknown"
        else:
            kind = "web_mercator" if inner.kind == "web_mercator" else "projected"
    else:
        srid = _resolve_srid_code(norm)
        base_code = f"EPSG:{srid}" if srid else norm
        has_proj_wkt = _OUTER_PROJ_RE.search(norm) is not None
        has_geog_wkt = _OUTER_GEOG_RE.search(norm) is not None and not has_proj_wkt
        has_lin_unit, lin_scale = _inspect_linear_unit(norm)
        m_proj = _PROJ_NAME_RE.search(norm)
        verified = VERIFIED_CRS_TABLE.get(base_code)
        if has_geog_wkt:
            g_stat, a_scale, pm_lon = _inspect_geog_wkt(norm)
            if g_stat == "invalid":
                return ResolvedCrs("invalid", "", 1.0, False)
            explicit_unit = True
            pm_prefix = f"pm={pm_lon:.12g}|" if abs(pm_lon) > 1e-9 else ""
            if g_stat == "deg" and not pm_prefix:
                if not srid and _WGS84_GEOG_NAME_RE.search(norm) is not None:
                    base_code = "EPSG:4326"
                if not in_lonlat:
                    return ResolvedCrs("invalid", "", 1.0, False)
                kind, scale = "geographic", 1.0
                geodesic_ok = verified.geodesic_ok if verified is not None else (base_code != _OSGB36_GEO_CRS)
            else:
                kind, scale = "unknown", 1.0
                u_tok = "deg" if g_stat == "deg" else f"ang={a_scale:.12g}"
                extra_tag = f"{pm_prefix}{u_tok}"
        elif has_lin_unit or (m_proj is not None and m_proj.group(1).lower() not in ("longlat", "latlong")):
            is_nonlin_geog = not has_proj_wkt and verified is not None and verified.kind == "geographic" and (
                m_proj is None or m_proj.group(1).lower() in ("longlat", "latlong")
            )
            if lin_scale is None or is_nonlin_geog:
                return ResolvedCrs("invalid", "", 1.0, False)
            mode, _ = _classify_crs(None, norm)
            if mode == "web_mercator":
                kind, base_code = "web_mercator", "EPSG:3857"
                scale = 1.0 if abs(lin_scale - 1.0) <= 1e-12 else lin_scale
                explicit_unit = True
            elif mode == "projected":
                kind = "projected"
                scale = 1.0 if abs(lin_scale - 1.0) <= 1e-12 else lin_scale
                explicit_unit = True
            else:
                kind, scale, explicit_unit = "unknown", 1.0, has_lin_unit
                if has_lin_unit:
                    u_norm = 1.0 if abs(lin_scale - 1.0) <= 1e-12 else lin_scale
                    extra_tag = f"u={u_norm:.12g}"
        else:
            if (
                verified is not None
                and verified.kind != "world_mercator"
                and (not has_proj_wkt or verified.kind != "geographic")
            ):
                if verified.kind == "geographic" and not in_lonlat:
                    return ResolvedCrs("invalid", "", 1.0, False)
                kind, base_code = verified.kind, verified.canon
                scale, geodesic_ok = verified.scale, verified.geodesic_ok
                explicit_unit = m_proj is not None
            else:
                kind, scale, explicit_unit = "unknown", 1.0, False

    canon = _canon_for_kind(kind, base_code, scale, extra_tag)
    if default_crs:
        ctx = _resolve_crs_cached(default_crs, True, None)
        if ctx.kind != "invalid" and ctx.code and base_code == ctx.code:
            kind_conflict = verified is not None and (
                (verified.kind == "geographic") != (ctx.kind == "geographic")
            )
            if not kind_conflict:
                if not explicit_unit and ctx.canon != f"{ctx.code}|unknown":
                    if ctx.kind == "geographic" and not in_lonlat:
                        return ResolvedCrs("invalid", "", 1.0, False)
                    return ResolvedCrs(ctx.kind, ctx.canon, ctx.scale, True, ctx.geodesic_ok)
                return ResolvedCrs(kind, canon, scale, canon == ctx.canon, geodesic_ok)
    return ResolvedCrs(kind, canon, scale, False, geodesic_ok)


@functools.lru_cache(maxsize=512, typed=True)
def _resolve_crs_cached(
    crs: object,
    in_lonlat: bool,
    default_crs: str | None,
) -> ResolvedCrs:
    return _resolve_crs_uncached(crs, in_lonlat, default_crs)


def _resolve_crs(
    crs: object,
    bbox: tuple[float, float, float, float] | None = None,
    *,
    default_crs: str | None = None,
) -> ResolvedCrs:
    """Single CRS resolver: returns `(kind, canon, scale, same_as_context, geodesic_ok)` across all `ST_*` ops."""
    return _resolve_crs_cached(crs, _in_lonlat_bounds(bbox), default_crs)


def _geom_op_count(geom: ParsedGeom) -> int:
    return geom.op_count


def _geom_in_gb(geom: ParsedGeom, cache: SpatialCache = _DISABLED_CACHE) -> bool:
    box = geom.bbox()
    assert box is not None
    if box[0] < -9.0 or box[2] > 2.5 or box[1] < 49.5 or box[3] > 61.5:
        return False
    if geom.geom_type == "Point":
        return _pip_simple(geom.points[0][0], geom.points[0][1], _GB_POLYGON)
    return cache.get_or_put(
        ("gb", geom),
        lambda: all(_pip_simple(x, y, _GB_POLYGON) for x, y in geom.all_points()),
        geom.n_vertices,
    )


def _project_geom_impl(
    geom: ParsedGeom,
    target_crs: str,
    proj_kind: str,
    zone: int = 0,
    northern: bool = True,
    scale: float = 1.0,
) -> ParsedGeom:
    if proj_kind == "wgs84_bng":
        return geom.map_points(wgs84_to_bng, target_crs)
    if proj_kind == "osgb36_bng":
        return geom.map_points(osgb36_to_bng, target_crs)
    if proj_kind == "utm":
        return geom.map_points(lambda lon, lat: wgs84_to_utm(lon, lat, zone, northern=northern), target_crs)
    if proj_kind == "unwebmerc":
        return geom.map_points(lambda x, y: _unproject_web_mercator((x, y)), target_crs)
    return geom.map_points(lambda x, y: (x * scale, y * scale), target_crs)


def _project_geom(
    geom: ParsedGeom,
    target_crs: str,
    proj_kind: str,
    zone: int = 0,
    northern: bool = True,
    scale: float = 1.0,
    *,
    cache: SpatialCache = _DISABLED_CACHE,
) -> ParsedGeom:
    if geom.geom_type == "Point":
        return _project_geom_impl(geom, target_crs, proj_kind, zone, northern, scale)
    return cache.get_or_put(
        ("proj", geom, target_crs, proj_kind, zone, northern, scale),
        lambda: _project_geom_impl(geom, target_crs, proj_kind, zone, northern, scale),
        lambda proj: proj.n_vertices,
    )


def _prepare_crs(
    geom: ParsedGeom,
    *,
    default_crs: str | None = None,
    cache: SpatialCache = _DISABLED_CACHE,
) -> tuple[ParsedGeom, ResolvedCrs]:
    res = _resolve_crs(geom.crs, geom.bbox(), default_crs=default_crs)
    if res.kind == "web_mercator":
        wm_geom = (
            _project_geom(geom, "EPSG:3857", "scale", scale=res.scale, cache=cache)
            if res.scale != 1.0
            else geom
        )
        return (
            _project_geom(wm_geom, "EPSG:4326", "unwebmerc", cache=cache),
            ResolvedCrs("geographic", "EPSG:4326|deg", 1.0, res.same_as_context, True),
        )
    if res.kind == "projected" and res.scale != 1.0:
        return (
            _project_geom(geom, res.code, "scale", scale=res.scale, cache=cache),
            ResolvedCrs("projected", res.code, 1.0, res.same_as_context),
        )
    return geom, res


def _utm_zone_for_crs(v_target: VerifiedCrs) -> tuple[int, bool]:
    if v_target.utm_zone is not None:
        return v_target.utm_zone, True
    if not (v_target.code.startswith("EPSG:") and v_target.code[5:].isdigit()):
        return 0, True
    epsg = int(v_target.code[5:])
    for base, north in ((32600, True), (32700, False), (25800, True)):
        zone = epsg - base
        if 1 <= zone <= 60:
            return zone, north
    return 0, True


def _wgs84_to_target_projected(
    geom: ParsedGeom,
    geog_canon: str,
    target_canon: str,
    cache: SpatialCache = _DISABLED_CACHE,
) -> ParsedGeom | None:
    geog_code = _base_crs_code(geog_canon)
    target_code = _base_crs_code(target_canon)
    box = geom.bbox()
    assert box is not None
    if target_code == "EPSG:27700":
        if not _geom_in_gb(geom, cache=cache):
            return None
        p_kind = "osgb36_bng" if geog_code == _OSGB36_GEO_CRS else "wgs84_bng"
        return _project_geom(geom, target_code, p_kind, cache=cache)
    v_target = VERIFIED_CRS_TABLE.get(target_code)
    if geog_code == _OSGB36_GEO_CRS or v_target is None:
        return None
    zone, northern = _utm_zone_for_crs(v_target)
    if not zone or box[1] < _UTM_LAT_MIN or box[3] > _UTM_LAT_MAX:
        return None
    lon0 = (zone - 1) * 6.0 - 180.0 + 3.0
    if max(abs(box[0] - lon0), abs(box[2] - lon0)) > _UTM_MAX_HALF_SPAN:
        return None
    return _project_geom(geom, target_code, "utm", zone, northern, cache=cache)


def _project_geographic_pair(
    g1: ParsedGeom,
    g2: ParsedGeom,
    *,
    c1: str = "EPSG:4326",
    c2: str = "EPSG:4326",
    cache: SpatialCache = _DISABLED_CACHE,
) -> tuple[ParsedGeom, ParsedGeom] | None:
    code1, code2 = _base_crs_code(c1), _base_crs_code(c2)
    in_gb = _geom_in_gb(g1, cache=cache) and _geom_in_gb(g2, cache=cache)
    if code1 == _OSGB36_GEO_CRS or code2 == _OSGB36_GEO_CRS:
        if code1 != code2 or not in_gb:
            return None
        return (
            _project_geom(g1, "EPSG:27700", "osgb36_bng", cache=cache),
            _project_geom(g2, "EPSG:27700", "osgb36_bng", cache=cache),
        )
    if in_gb:
        return (
            _project_geom(g1, "EPSG:27700", "wgs84_bng", cache=cache),
            _project_geom(g2, "EPSG:27700", "wgs84_bng", cache=cache),
        )
    b1, b2 = g1.bbox(), g2.bbox()
    assert b1 is not None and b2 is not None
    min_lon, max_lon = min(b1[0], b2[0]), max(b1[2], b2[2])
    min_lat, max_lat = min(b1[1], b2[1]), max(b1[3], b2[3])
    if min_lat < _UTM_LAT_MIN or max_lat > _UTM_LAT_MAX:
        return None
    zone = utm_zone((min_lon + max_lon) * 0.5)
    lon0 = (zone - 1) * 6.0 - 180.0 + 3.0
    if max(abs(min_lon - lon0), abs(max_lon - lon0)) > _UTM_MAX_HALF_SPAN:
        return None
    northern = (min_lat + max_lat) * 0.5 >= 0.0
    crs_u = f"EPSG:{(32600 if northern else 32700) + zone}"
    return (
        _project_geom(g1, crs_u, "utm", zone, northern, cache=cache),
        _project_geom(g2, crs_u, "utm", zone, northern, cache=cache),
    )


def _align_for_metric(
    g1: ParsedGeom,
    g2: ParsedGeom,
    *,
    default_crs: str | None = None,
    cache: SpatialCache = _DISABLED_CACHE,
) -> tuple[ParsedGeom, ParsedGeom, str] | None:
    """Aligns `(g1, g2)` into a common metric plane `('planar')` or geographic Haversine fallback `('geodesic')`."""
    if g1.crs is None and g2.crs is None:
        if g1.geom_type == "Point" and g2.geom_type == "Point":
            g1 = _promote_bare_point(g1, default_crs=default_crs)
            g2 = _promote_bare_point(g2, default_crs=default_crs)
    elif g1.crs is None:
        g1 = _promote_bare_point(g1, default_crs=default_crs)
    elif g2.crs is None:
        g2 = _promote_bare_point(g2, default_crs=default_crs)

    a1, r1 = _prepare_crs(g1, default_crs=default_crs, cache=cache)
    a2, r2 = _prepare_crs(g2, default_crs=default_crs, cache=cache)
    if r1.kind not in ("projected", "geographic") or r2.kind not in ("projected", "geographic"):
        return None

    if r1.kind == "projected" and r2.kind == "projected":
        return (a1, a2, "planar") if _same_crs(r1, r2) else None

    if r1.kind == "geographic" and r2.kind == "projected":
        p1 = _wgs84_to_target_projected(a1, r1.canon, r2.canon, cache=cache)
        return (p1, a2, "planar") if p1 is not None else None

    if r1.kind == "projected" and r2.kind == "geographic":
        p2 = _wgs84_to_target_projected(a2, r2.canon, r1.canon, cache=cache)
        return (a1, p2, "planar") if p2 is not None else None

    proj_pair = _project_geographic_pair(a1, a2, c1=r1.canon, c2=r2.canon, cache=cache)
    if proj_pair is not None:
        return proj_pair[0], proj_pair[1], "planar"
    return (a1, a2, "geodesic") if (r1.geodesic_ok and r2.geodesic_ok) else None


def _is_obviously_projected_bbox(box: tuple[float, float, float, float], min_coord: float) -> bool:
    return (
        box[0] >= min_coord
        or box[2] <= -min_coord
        or box[1] >= min_coord
        or box[3] <= -min_coord
    )


def _align_for_topology(
    g1: ParsedGeom,
    g2: ParsedGeom,
    *,
    default_crs: str | None = None,
    bare_proj_min_coord: float = _DEFAULT_BARE_PROJ_MIN_COORD,
    cache: SpatialCache = _DISABLED_CACHE,
) -> tuple[ParsedGeom, ParsedGeom] | None:
    if g1.crs is None and g2.crs is None:
        b1, b2 = g1.bbox(), g2.bbox()
        assert b1 is not None and b2 is not None
        in_ll1, in_ll2 = _in_lonlat_bounds(b1), _in_lonlat_bounds(b2)
        if in_ll1 != in_ll2:
            b_other = b2 if in_ll1 else b1
            if _is_obviously_projected_bbox(b_other, bare_proj_min_coord):
                return None
        return g1, g2
    if g1.crs is None:
        g1 = _promote_bare_point(g1, default_crs=default_crs)
    elif g2.crs is None:
        g2 = _promote_bare_point(g2, default_crs=default_crs)
    if g1.crs is None or g2.crs is None:
        return None
    r1 = _resolve_crs(g1.crs, g1.bbox(), default_crs=default_crs)
    r2 = _resolve_crs(g2.crs, g2.bbox(), default_crs=default_crs)
    if _same_crs(r1, r2):
        return g1, g2
    if r1.kind == "invalid" or r2.kind == "invalid":
        return None
    aligned = _align_for_metric(g1, g2, default_crs=default_crs, cache=cache)
    return (aligned[0], aligned[1]) if aligned is not None else None


def _closed_ring(ring: Sequence[Point2D]) -> list[Point2D]:
    pts = list(ring)
    if pts and pts[0] != pts[-1]:
        pts.append(pts[0])
    return pts


_XSeg = tuple[float, float, float, float, float, float, float, float]


@dataclass(frozen=True)
class _RingIndex:
    bbox: tuple[float, float, float, float]
    y_segs: tuple[tuple[float, float, float, float, float, float], ...]
    min_ys: tuple[float, ...]
    max_span_y: float


@dataclass(frozen=True)
class _GeomIndex:
    x_segs: tuple[_XSeg, ...]
    min_xs: tuple[float, ...]
    max_span_x: float
    polys_idx: tuple[tuple[_RingIndex, ...], ...]


def _build_ring_index(ring: Sequence[Point2D]) -> _RingIndex:
    pts = _closed_ring(ring)
    bbox = _pts_bbox(pts)
    assert bbox is not None
    raw_y = [
        (min(y1, y2), max(y1, y2), x1, y1, x2, y2)
        for (x1, y1), (x2, y2) in zip(pts, pts[1:])
    ]
    raw_y.sort(key=lambda s: s[0])
    y_segs = tuple(raw_y)
    min_ys = tuple(s[0] for s in y_segs)
    max_span_y = max((s[1] - s[0] for s in y_segs), default=0.0)
    return _RingIndex(bbox, y_segs, min_ys, max_span_y)


_EMPTY_GEOM_INDEX = _GeomIndex((), (), 0.0, ())


def _build_geom_index(geom: ParsedGeom) -> _GeomIndex:
    raw_x: list[_XSeg] = []
    for ln in geom.lines:
        for (x1, y1), (x2, y2) in zip(ln, ln[1:]):
            raw_x.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), x1, y1, x2, y2))
    polys_idx: list[tuple[_RingIndex, ...]] = []
    for poly in geom.polys:
        p_ridxs: list[_RingIndex] = []
        for ring in poly:
            p_ridxs.append(_build_ring_index(ring))
            pts = _closed_ring(ring)
            for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
                raw_x.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), x1, y1, x2, y2))
        polys_idx.append(tuple(p_ridxs))
    raw_x.sort(key=lambda s: s[0])
    x_segs = tuple(raw_x)
    min_xs = tuple(s[0] for s in x_segs)
    max_span_x = max((s[2] - s[0] for s in x_segs), default=0.0)
    return _GeomIndex(x_segs, min_xs, max_span_x, tuple(polys_idx))


def _geom_index(geom: ParsedGeom, cache: SpatialCache = _DISABLED_CACHE) -> _GeomIndex:
    if geom.geom_type in ("Point", "MultiPoint"):
        return _EMPTY_GEOM_INDEX
    return cache.get_or_put(("idx", geom), lambda: _build_geom_index(geom), geom.n_vertices)


def _point_on_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> bool:
    dx, dy = x2 - x1, y2 - y1
    len2 = dx * dx + dy * dy
    if len2 == 0.0:
        return math.hypot(px - x1, py - y1) <= _EPS
    cross = abs((px - x1) * dy - (py - y1) * dx)
    if cross > _EPS * math.sqrt(len2):
        return False
    t = ((px - x1) * dx + (py - y1) * dy) / len2
    return -_EPS <= t <= 1.0 + _EPS


def _point_on_any_xseg(px: float, py: float, gidx: _GeomIndex) -> bool:
    x_segs = gidx.x_segs
    start = bisect.bisect_left(gidx.min_xs, px - gidx.max_span_x - _EPS)
    for idx in range(start, len(x_segs)):
        sx0, sy0, sx1, sy1, x1, y1, x2, y2 = x_segs[idx]
        if sx0 > px + _EPS:
            break
        if sx1 >= px - _EPS and sy0 - _EPS <= py <= sy1 + _EPS and _point_on_segment(px, py, x1, y1, x2, y2):
            return True
    return False


def _point_in_ring_idx(px: float, py: float, ridx: _RingIndex) -> int:
    bx0, by0, bx1, by1 = ridx.bbox
    if px < bx0 - _EPS or px > bx1 + _EPS or py < by0 - _EPS or py > by1 + _EPS:
        return 0
    y_segs = ridx.y_segs
    start = bisect.bisect_left(ridx.min_ys, py - ridx.max_span_y - _EPS)
    inside = False
    for idx in range(start, len(y_segs)):
        min_y, max_y, x1, y1, x2, y2 = y_segs[idx]
        if min_y > py + _EPS:
            break
        if max_y >= py - _EPS and _point_on_segment(px, py, x1, y1, x2, y2):
            return 2
        if (y1 > py) != (y2 > py):
            x_int = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            if px < x_int:
                inside = not inside
    return 1 if inside else 0


def _point_in_ring(px: float, py: float, ring: Sequence[Point2D]) -> int:
    """Returns `2` on boundary, `1` strictly inside, `0` outside."""
    return _point_in_ring_idx(px, py, _build_ring_index(ring))


def _point_in_single_poly_idx(px: float, py: float, rings_idx: Sequence[_RingIndex]) -> bool:
    st_outer = _point_in_ring_idx(px, py, rings_idx[0])
    if st_outer == 0:
        return False
    if st_outer == 2:
        return True
    for hole_idx in rings_idx[1:]:
        st_h = _point_in_ring_idx(px, py, hole_idx)
        if st_h == 2:
            return True
        if st_h == 1:
            return False
    return True


def _segments_intersect(a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D) -> bool:
    def _orient(p: Point2D, q: Point2D, r: Point2D) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    if (
        _point_on_segment(a1[0], a1[1], b1[0], b1[1], b2[0], b2[1])
        or _point_on_segment(a2[0], a2[1], b1[0], b1[1], b2[0], b2[1])
        or _point_on_segment(b1[0], b1[1], a1[0], a1[1], a2[0], a2[1])
        or _point_on_segment(b2[0], b2[1], a1[0], a1[1], a2[0], a2[1])
    ):
        return True
    o1, o2 = _orient(a1, a2, b1), _orient(a1, a2, b2)
    o3, o4 = _orient(b1, b2, a1), _orient(b1, b2, a2)
    return (o1 > 0.0) != (o2 > 0.0) and (o3 > 0.0) != (o4 > 0.0)


def _point_to_seg_dist(pt: Point2D, s1: Point2D, s2: Point2D) -> float:
    dx, dy = s2[0] - s1[0], s2[1] - s1[1]
    len2 = dx * dx + dy * dy
    if len2 == 0.0:
        return math.hypot(pt[0] - s1[0], pt[1] - s1[1])
    t = max(0.0, min(1.0, ((pt[0] - s1[0]) * dx + (pt[1] - s1[1]) * dy) / len2))
    return math.hypot(pt[0] - (s1[0] + t * dx), pt[1] - (s1[1] + t * dy))


def _seg_to_seg_dist(a1: Point2D, a2: Point2D, b1: Point2D, b2: Point2D) -> float:
    return min(
        _point_to_seg_dist(a1, b1, b2),
        _point_to_seg_dist(a2, b1, b2),
        _point_to_seg_dist(b1, a1, a2),
        _point_to_seg_dist(b2, a1, a2),
    )


def _xsegs_intersect(idx1: _GeomIndex, idx2: _GeomIndex) -> bool:
    idx_a, idx_b = (idx1, idx2) if len(idx1.x_segs) <= len(idx2.x_segs) else (idx2, idx1)
    b_segs = idx_b.x_segs
    b_min_xs = idx_b.min_xs
    b_span = idx_b.max_span_x
    for ax0, ay0, ax1, ay1, x1, y1, x2, y2 in idx_a.x_segs:
        j0 = bisect.bisect_left(b_min_xs, ax0 - b_span - _EPS)
        for j in range(j0, len(b_segs)):
            bx0, by0, bx1, by1, u1, v1, u2, v2 = b_segs[j]
            if bx0 > ax1 + _EPS:
                break
            if bx1 < ax0 - _EPS or by1 < ay0 - _EPS or by0 > ay1 + _EPS:
                continue
            if _segments_intersect((x1, y1), (x2, y2), (u1, v1), (u2, v2)):
                return True
    return False


def _planar_intersects(g1: ParsedGeom, g2: ParsedGeom, cache: SpatialCache = _DISABLED_CACHE) -> bool:
    b1, b2 = g1.bbox(), g2.bbox()
    assert b1 is not None and b2 is not None
    if b1[2] + _EPS < b2[0] or b2[2] + _EPS < b1[0] or b1[3] + _EPS < b2[1] or b2[3] + _EPS < b1[1]:
        return False
    pts1, pts2 = g1.all_points(), g2.all_points()
    idx1, idx2 = _geom_index(g1, cache=cache), _geom_index(g2, cache=cache)
    for px, py in pts1:
        if any(_point_in_single_poly_idx(px, py, poly_idx) for poly_idx in idx2.polys_idx):
            return True
        if idx2.x_segs and _point_on_any_xseg(px, py, idx2):
            return True
        if any(math.hypot(px - qx, py - qy) <= _EPS for qx, qy in g2.points):
            return True
    for qx, qy in pts2:
        if any(_point_in_single_poly_idx(qx, qy, poly_idx) for poly_idx in idx1.polys_idx):
            return True
        if idx1.x_segs and _point_on_any_xseg(qx, qy, idx1):
            return True
    return _xsegs_intersect(idx1, idx2)


def _planar_distance(g1: ParsedGeom, g2: ParsedGeom, cache: SpatialCache = _DISABLED_CACHE) -> float:
    if _planar_intersects(g1, g2, cache=cache):
        return 0.0
    idx1, idx2 = _geom_index(g1, cache=cache), _geom_index(g2, cache=cache)
    s1, s2 = idx1.x_segs, idx2.x_segs
    best = math.inf
    for p1 in g1.points:
        for p2 in g2.points:
            best = min(best, math.hypot(p1[0] - p2[0], p1[1] - p2[1]))
        j0 = bisect.bisect_left(idx2.min_xs, p1[0] - idx2.max_span_x - best)
        for j in range(j0, len(s2)):
            bx0, by0, bx1, by1, u1, v1, u2, v2 = s2[j]
            if bx0 - p1[0] >= best:
                break
            if p1[0] - bx1 >= best or by0 - p1[1] >= best or p1[1] - by1 >= best:
                continue
            best = min(best, _point_to_seg_dist(p1, (u1, v1), (u2, v2)))
    for p2 in g2.points:
        i0 = bisect.bisect_left(idx1.min_xs, p2[0] - idx1.max_span_x - best)
        for i in range(i0, len(s1)):
            ax0, ay0, ax1, ay1, x1, y1, x2, y2 = s1[i]
            if ax0 - p2[0] >= best:
                break
            if p2[0] - ax1 >= best or ay0 - p2[1] >= best or p2[1] - ay1 >= best:
                continue
            best = min(best, _point_to_seg_dist(p2, (x1, y1), (x2, y2)))
    if s1 and s2:
        b2 = g2.bbox()
        assert b2 is not None
        b2x0, b2y0, b2x1, b2y1 = b2
        ordered_s1 = sorted(
            (
                (math.hypot(max(0.0, b2x0 - a[2], a[0] - b2x1), max(0.0, b2y0 - a[3], a[1] - b2y1)), a)
                for a in s1
            ),
            key=lambda item: item[0],
        )
        b_min_xs, b_span = idx2.min_xs, idx2.max_span_x
        for lb_b2, (ax0, ay0, ax1, ay1, x1, y1, x2, y2) in ordered_s1:
            if lb_b2 >= best:
                break
            j0 = bisect.bisect_left(b_min_xs, ax0 - b_span - best)
            for j in range(j0, len(s2)):
                bx0, by0, bx1, by1, u1, v1, u2, v2 = s2[j]
                if bx0 - ax1 >= best:
                    break
                if ax0 - bx1 >= best or by0 - ay1 >= best or ay0 - by1 >= best:
                    continue
                best = min(best, _seg_to_seg_dist((x1, y1), (x2, y2), (u1, v1), (u2, v2)))
    return best


def _ll_to_vec3(p: Point2D) -> tuple[float, float, float]:
    lon, lat = math.radians(p[0]), math.radians(p[1])
    clat = math.cos(lat)
    return (clat * math.cos(lon), clat * math.sin(lon), math.sin(lat))


def _cross3(u: tuple[float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


def _dot3(u: tuple[float, float, float], v: tuple[float, float, float]) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


_Arc3 = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float] | None,
    tuple[float, float, float],
    float, float, float, float, float, float,
]


def _build_arc3_index(gidx: _GeomIndex) -> tuple[list[_Arc3], list[float], float]:
    arcs: list[_Arc3] = []
    for _, _, _, _, x1, y1, x2, y2 in gidx.x_segs:
        va, vb = _ll_to_vec3((x1, y1)), _ll_to_vec3((x2, y2))
        dx, dy, dz = va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]
        c2 = dx * dx + dy * dy + dz * dz
        pad = 0.3 * c2 if c2 <= 3.24 else 2.0
        nv = _cross3(va, vb)
        n_norm = math.sqrt(_dot3(nv, nv))
        nh = (nv[0] / n_norm, nv[1] / n_norm, nv[2] / n_norm) if n_norm > 1e-12 else None
        sum_ab = (va[0] + vb[0], va[1] + vb[1], va[2] + vb[2])
        arcs.append((
            va, vb, nh, sum_ab,
            min(va[0], vb[0]) - pad, min(va[1], vb[1]) - pad, min(va[2], vb[2]) - pad,
            max(va[0], vb[0]) + pad, max(va[1], vb[1]) + pad, max(va[2], vb[2]) + pad,
        ))
    arcs.sort(key=lambda a: a[4])
    x0s = [a[4] for a in arcs]
    max_span = max((a[7] - a[4] for a in arcs), default=0.0)
    return arcs, x0s, max_span


def _tighten_pt_arcs(
    vp: tuple[float, float, float],
    arcs: Sequence[_Arc3],
    x0s: Sequence[float],
    max_span: float,
    best: float,
) -> float:
    vx, vy, vz = vp
    j0 = bisect.bisect_left(x0s, vx - max_span - best)
    for j in range(j0, len(arcs)):
        va, vb, nh, sum_ab, ax0, ay0, az0, ax1, ay1, az1 = arcs[j]
        if ax0 - vx >= best:
            break
        if vx - ax1 >= best or ay0 - vy >= best or vy - ay1 >= best or az0 - vz >= best or vz - az1 >= best:
            continue
        best = min(
            best,
            math.hypot(vx - va[0], vy - va[1], vz - va[2]),
            math.hypot(vx - vb[0], vy - vb[1], vz - vb[2]),
        )
        if nh is not None:
            dot_pn = _dot3(vp, nh)
            qv = (vx - dot_pn * nh[0], vy - dot_pn * nh[1], vz - dot_pn * nh[2])
            q_norm = math.sqrt(_dot3(qv, qv))
            if q_norm > 1e-12:
                qh = (qv[0] / q_norm, qv[1] / q_norm, qv[2] / q_norm)
                if (
                    _dot3(_cross3(va, qh), nh) >= -1e-12
                    and _dot3(_cross3(qh, vb), nh) >= -1e-12
                    and _dot3(qh, sum_ab) >= 0.0
                ):
                    ang = abs(math.asin(max(-1.0, min(1.0, dot_pn))))
                    best = min(best, 2.0 * math.sin(0.5 * ang))
    return best


def _geodesic_distance(
    g1: ParsedGeom,
    g2: ParsedGeom,
    *,
    geodesic_fine_pairs: int = _DEFAULT_GEODESIC_FINE_PAIRS,
    cache: SpatialCache = _DISABLED_CACHE,
) -> float:
    if _planar_intersects(g1, g2, cache=cache):
        return 0.0
    v1 = [_ll_to_vec3(p) for p in g1.all_points()]
    v2 = sorted((_ll_to_vec3(p) for p in g2.all_points()), key=lambda u: u[0])
    v2_xs = [u[0] for u in v2]
    best = math.hypot(v1[0][0] - v2[0][0], v1[0][1] - v2[0][1], v1[0][2] - v2[0][2])
    for ux, uy, uz in v1:
        j0 = bisect.bisect_left(v2_xs, ux - best)
        for j in range(j0, len(v2)):
            vx, vy, vz = v2[j]
            if vx - ux >= best:
                break
            if abs(vy - uy) < best and abs(vz - uz) < best:
                best = min(best, math.hypot(ux - vx, uy - vy, uz - vz))
    idx1, idx2 = _geom_index(g1, cache=cache), _geom_index(g2, cache=cache)
    arcs1, x0s1, span1 = _build_arc3_index(idx1)
    arcs2, x0s2, span2 = _build_arc3_index(idx2)
    if arcs2:
        for vp in v1:
            best = _tighten_pt_arcs(vp, arcs2, x0s2, span2, best)
    if arcs1:
        for vp in v2:
            best = _tighten_pt_arcs(vp, arcs1, x0s1, span1, best)
    if arcs1 and arcs2:
        ts = (0.25, 0.5, 0.75) if len(arcs1) * len(arcs2) <= geodesic_fine_pairs else (0.5,)
        for _, _, _, _, x1, y1, x2, y2 in idx1.x_segs:
            for t in ts:
                vm = _ll_to_vec3((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
                best = _tighten_pt_arcs(vm, arcs2, x0s2, span2, best)
    return 2.0 * _WGS84_R_MEAN * math.asin(min(1.0, 0.5 * best))


def _point_in_strict_poly_idx(px: float, py: float, rings_idx: Sequence[_RingIndex]) -> bool:
    if _point_in_ring_idx(px, py, rings_idx[0]) != 1:
        return False
    return all(_point_in_ring_idx(px, py, hole_idx) == 0 for hole_idx in rings_idx[1:])


def _interior_point_of_ring(ring: Sequence[Point2D]) -> Point2D | None:
    area, cx, cy = _ring_signed_area_and_centroid(ring)
    if area <= 1e-12:
        return None
    ridx = _build_ring_index(ring)
    if _point_in_ring_idx(cx, cy, ridx) == 1:
        return (cx, cy)
    ys = sorted({p[1] for p in ring})
    pts = _closed_ring(ring)
    for y0, y1 in zip(ys, ys[1:]):
        ym = (y0 + y1) * 0.5
        xs = sorted(
            x1 + (ym - ry1) * (x2 - x1) / (ry2 - ry1)
            for (x1, ry1), (x2, ry2) in zip(pts, pts[1:])
            if (ry1 > ym) != (ry2 > ym)
        )
        for xa, xb in zip(xs[::2], xs[1::2]):
            if xb - xa > _EPS:
                xm = (xa + xb) * 0.5
                if _point_in_ring_idx(xm, ym, ridx) == 1:
                    return (xm, ym)
    return None  # pragma: no cover


def _segment_inside_polys(a: Point2D, b: Point2D, outer_idx: _GeomIndex) -> bool:
    mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
    if not any(_point_in_single_poly_idx(mid[0], mid[1], p_idx) for p_idx in outer_idx.polys_idx):
        return False
    dx, dy = b[0] - a[0], b[1] - a[1]
    if dx * dx + dy * dy <= _EPS * _EPS:
        return True
    ax0, ay0, ax1, ay1 = min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])
    o_segs = outer_idx.x_segs
    j0 = bisect.bisect_left(outer_idx.min_xs, ax0 - outer_idx.max_span_x - _EPS)
    ts = [0.0, 1.0]
    for j in range(j0, len(o_segs)):
        bx0, by0, bx1, by1, r1x, r1y, r2x, r2y = o_segs[j]
        if bx0 > ax1 + _EPS:
            break
        if bx1 < ax0 - _EPS or by1 < ay0 - _EPS or by0 > ay1 + _EPS:
            continue
        if not _segments_intersect(a, b, (r1x, r1y), (r2x, r2y)):
            continue
        rx, ry = r2x - r1x, r2y - r1y
        denom = dx * ry - dy * rx
        if abs(denom) > _EPS:
            t = ((r1x - a[0]) * ry - (r1y - a[1]) * rx) / denom
            if 0.0 < t < 1.0:
                ts.append(t)
    ts.sort()
    for t1, t2 in zip(ts, ts[1:]):
        if t2 - t1 > 1e-6:
            tm = (t1 + t2) * 0.5
            mx, my = a[0] + tm * dx, a[1] + tm * dy
            if not any(_point_in_single_poly_idx(mx, my, p_idx) for p_idx in outer_idx.polys_idx):
                return False
    return True


def _planar_contains(outer: ParsedGeom, inner: ParsedGeom, cache: SpatialCache = _DISABLED_CACHE) -> bool:
    bo, bi = outer.bbox(), inner.bbox()
    assert bo is not None and bi is not None
    if bi[0] < bo[0] - _EPS or bi[2] > bo[2] + _EPS or bi[1] < bo[1] - _EPS or bi[3] > bo[3] + _EPS:
        return False
    if outer.polys:
        outer_idx = _geom_index(outer, cache=cache)
        if any(not any(_point_in_single_poly_idx(px, py, p_idx) for p_idx in outer_idx.polys_idx) for px, py in inner.all_points()):
            return False
        if inner.lines or inner.polys:
            inner_idx = _geom_index(inner, cache=cache)
            if not all(
                _segment_inside_polys((s[4], s[5]), (s[6], s[7]), outer_idx)
                for s in inner_idx.x_segs
            ):
                return False
        if inner.polys:
            inner_idx = _geom_index(inner, cache=cache)
            for opoly in outer.polys:
                for hole in opoly[1:]:
                    if any(
                        any(_point_in_strict_poly_idx(hx, hy, ip_idx) for ip_idx in inner_idx.polys_idx)
                        for hx, hy in hole
                    ):
                        return False
                    hip = _interior_point_of_ring(hole)
                    if hip is not None and any(_point_in_strict_poly_idx(hip[0], hip[1], ip_idx) for ip_idx in inner_idx.polys_idx):
                        return False
        return True
    if outer.lines and not inner.polys:
        outer_idx = _geom_index(outer, cache=cache)
        return all(_point_on_any_xseg(px, py, outer_idx) for px, py in inner.all_points())
    if outer.points and not inner.lines and not inner.polys:
        return all(
            any(math.hypot(px - ox, py - oy) <= _EPS for ox, oy in outer.points)
            for px, py in inner.points
        )
    return False


def _measure_single(
    geom: ParsedGeom,
    kind: str,
    cache: SpatialCache = _DISABLED_CACHE,
    *,
    default_crs: str | None = None,
) -> float | None:
    geom, res = _prepare_crs(geom, default_crs=default_crs, cache=cache)
    if res.kind not in ("projected", "geographic"):
        return None

    prof = res.kind
    if prof == "geographic":
        proj_self = _project_geographic_pair(geom, geom, c1=res.canon, c2=res.canon, cache=cache)
        if proj_self is not None:
            geom = proj_self[0]
            prof = "projected"
        elif not res.geodesic_ok:
            return None

    if kind == "area":
        if not geom.polys:
            return 0.0
        if any(not _has_valid_ring(r) for p in geom.polys for r in p):
            return None
        if prof == "geographic":
            return sum(_poly_area(p, True) for p in geom.polys)
        return sum(max(0.0, polygon_area(p)) for p in geom.polys)

    if kind == "length":
        if not geom.lines:
            return 0.0
        if prof == "geographic":
            return sum(_line_length(ln, True) for ln in geom.lines)
        return sum(line_length(ln) for ln in geom.lines)

    if not geom.polys:
        return 0.0
    rings_all = [_closed_ring(r) for poly in geom.polys for r in poly]
    if prof == "geographic":
        return sum(_line_length(r, True) for r in rings_all)
    return sum(line_length(r) for r in rings_all)


def _ring_signed_area_and_centroid(ring: Sequence[Point2D]) -> tuple[float, float, float]:
    pts = _closed_ring(ring)
    acc_a = 0.0
    acc_cx = 0.0
    acc_cy = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        cross = x1 * y2 - x2 * y1
        acc_a += cross
        acc_cx += (x1 + x2) * cross
        acc_cy += (y1 + y2) * cross
    area = acc_a * 0.5
    if abs(area) <= 1e-12:
        return 0.0, 0.0, 0.0
    return abs(area), acc_cx / (3.0 * acc_a), acc_cy / (3.0 * acc_a)


def _compute_centroid(geom: ParsedGeom) -> str | None:
    if geom.lines and not geom.polys:
        tot_len = 0.0
        wx = 0.0
        wy = 0.0
        for ln in geom.lines:
            for p1, p2 in zip(ln, ln[1:]):
                seg_l = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                tot_len += seg_l
                wx += (p1[0] + p2[0]) * 0.5 * seg_l
                wy += (p1[1] + p2[1]) * 0.5 * seg_l
        if tot_len > 1e-12:
            return _serialize_geom_wkt(ParsedGeom("Point", points=((wx / tot_len, wy / tot_len),), crs=geom.crs))
    if geom.polys:
        tot_w = 0.0
        wx = 0.0
        wy = 0.0
        for poly in geom.polys:
            oa, ocx, ocy = _ring_signed_area_and_centroid(poly[0])
            tot_w += oa
            wx += oa * ocx
            wy += oa * ocy
            for hole in poly[1:]:
                ha, hcx, hcy = _ring_signed_area_and_centroid(hole)
                tot_w -= ha
                wx -= ha * hcx
                wy -= ha * hcy
        if tot_w > 1e-12:
            return _serialize_geom_wkt(ParsedGeom("Point", points=((wx / tot_w, wy / tot_w),), crs=geom.crs))
    pts = geom.all_points()
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return _serialize_geom_wkt(ParsedGeom("Point", points=((cx, cy),), crs=geom.crs))


def _normalize_default_crs(default_crs: str | None) -> tuple[str | None, str | None]:
    if not default_crs or not default_crs.strip():
        return None, None
    raw = default_crs.strip()
    m_ctx = _CTX_PROJ_RE.match(raw)
    if m_ctx is not None:
        inner_raw = m_ctx.group(1)
        srid_c = _resolve_srid_code(inner_raw)
        inner_norm = f"EPSG:{srid_c}" if srid_c else (_normalize_crs_arg(inner_raw) or "")
        v_ent = VERIFIED_CRS_TABLE.get(inner_norm)
        if v_ent is not None and v_ent.kind == "geographic":
            mark_id = f"epsg_{srid_c}" if srid_c else re.sub(r"[^a-z0-9]+", "_", inner_norm.lower()).strip("_")
            return None, f"{mark_id}_unit_conflict"
        return raw, None
    dec = inspect_context_crs(raw)
    if dec.rejected_mark is not None:
        return None, dec.rejected_mark
    if dec.crs is not None:
        return dec.crs[0], None
    if _EXACT_SRID_OR_EPSG_RE.fullmatch(raw) is not None:
        srid_code = _resolve_srid_code(raw)
        if srid_code is not None:
            srid_norm = f"EPSG:{srid_code}"
            v_srid = VERIFIED_CRS_TABLE.get(srid_norm)
            return (v_srid.canon if v_srid is not None else srid_norm), None
    norm = _normalize_crs_arg(raw)
    if norm is None:
        return None, None
    v_norm = VERIFIED_CRS_TABLE.get(norm)
    if v_norm is not None:
        return v_norm.canon, None
    if _PURE_EPSG_RE.match(norm) is not None:
        return norm, None
    return None, None


def register_spatial_functions(
    conn: sqlite3.Connection,
    *,
    default_crs: str | None = None,
    max_seg_ops: int = _DEFAULT_MAX_SEG_OPS,
    max_cache_vertices: int = _DEFAULT_MAX_CACHE_VERTICES,
    geodesic_fine_pairs: int = _DEFAULT_GEODESIC_FINE_PAIRS,
    bare_proj_min_coord: float = _DEFAULT_BARE_PROJ_MIN_COORD,
    cache: SpatialCache | None = None,
) -> None:
    """Registers deterministic OGC-style `ST_*` spatial functions on `conn`."""
    eff_cache = cache if cache is not None else SpatialCache(max_vertices=max_cache_vertices)
    default_crs, rej_mark = _normalize_default_crs(default_crs)
    if rej_mark is not None:
        eff_cache.add_mark(rej_mark)
    if default_crs:
        _resolve_crs_cached(default_crs, True, None)

    def _parse(raw: object) -> ParsedGeom | None:
        return _parse_geom_text(raw, crs_override=None, default_crs=default_crs, cache=eff_cache)

    def _parse_with_crs(raw: object, crs: object) -> ParsedGeom | None:
        return _parse_geom_text(
            raw, crs_override="" if crs is None else crs, default_crs=default_crs, cache=eff_cache,
        )

    def _make_point_2(x: object, y: object) -> str | None:
        return _serialize_geom_wkt(_build_point(x, y, default_crs=default_crs))

    def _make_point_3(x: object, y: object, crs: object) -> str | None:
        return _serialize_geom_wkt(_build_point(x, y, crs_override=crs, default_crs=default_crs))

    def _geom_from_text_1(wkt_raw: object) -> str | None:
        return _serialize_geom_wkt(_parse(wkt_raw))

    def _geom_from_text_2(wkt_raw: object, crs: object) -> str | None:
        return _serialize_geom_wkt(_parse_with_crs(wkt_raw, crs))

    def _geom_from_geojson(gj_raw: object) -> str | None:
        if not isinstance(gj_raw, str) or not gj_raw.strip().startswith("{"):
            return None
        return _geom_from_text_1(gj_raw.strip())

    def _st_x(geom_raw: object) -> float | None:
        g = _parse(geom_raw)
        return g.points[0][0] if (g is not None and g.geom_type == "Point") else None

    def _st_y(geom_raw: object) -> float | None:
        g = _parse(geom_raw)
        return g.points[0][1] if (g is not None and g.geom_type == "Point") else None

    def _st_centroid(geom_raw: object) -> str | None:
        g = _parse(geom_raw)
        return _compute_centroid(g) if g is not None else None

    def _st_geom_type(geom_raw: object) -> str | None:
        g = _parse(geom_raw)
        return g.geom_type if g is not None else None

    def _dist_geoms(g1: ParsedGeom | None, g2: ParsedGeom | None) -> float | None:
        if g1 is None or g2 is None or _geom_op_count(g1) * _geom_op_count(g2) > max_seg_ops:
            return None
        aligned = _align_for_metric(g1, g2, default_crs=default_crs, cache=eff_cache)
        if aligned is None:
            return None
        a1, a2, mode = aligned
        return (
            _planar_distance(a1, a2, cache=eff_cache)
            if mode == "planar"
            else _geodesic_distance(a1, a2, geodesic_fine_pairs=geodesic_fine_pairs, cache=eff_cache)
        )

    def _dwithin_geoms(g1: ParsedGeom | None, g2: ParsedGeom | None, fd: float) -> int | None:
        if g1 is None or g2 is None or _geom_op_count(g1) * _geom_op_count(g2) > max_seg_ops:
            return None
        aligned = _align_for_metric(g1, g2, default_crs=default_crs, cache=eff_cache)
        if aligned is None:
            return None
        a1, a2, mode = aligned
        if mode == "planar":
            b1, b2 = a1.bbox(), a2.bbox()
            assert b1 is not None and b2 is not None
            pad = fd + _EPS
            if b1[2] + pad < b2[0] or b2[2] + pad < b1[0] or b1[3] + pad < b2[1] or b2[3] + pad < b1[1]:
                return 0
            return 1 if _planar_distance(a1, a2, cache=eff_cache) <= fd else 0
        return 1 if _geodesic_distance(a1, a2, geodesic_fine_pairs=geodesic_fine_pairs, cache=eff_cache) <= fd else 0

    def _st_distance_2(a: object, b: object) -> float | None:
        return _dist_geoms(_parse(a), _parse(b))

    def _st_distance_3(a: object, b: object, crs: object) -> float | None:
        return _dist_geoms(_parse_with_crs(a, crs), _parse_with_crs(b, crs))

    def _st_distance_4(x1: object, y1: object, x2: object, y2: object) -> float | None:
        return _dist_geoms(
            _build_point(x1, y1, default_crs=default_crs),
            _build_point(x2, y2, default_crs=default_crs),
        )

    def _st_distance_5(x1: object, y1: object, x2: object, y2: object, crs: object) -> float | None:
        return _dist_geoms(
            _build_point(x1, y1, crs_override=crs, default_crs=default_crs),
            _build_point(x2, y2, crs_override=crs, default_crs=default_crs),
        )

    def _contains_geoms(g1: ParsedGeom | None, g2: ParsedGeom | None) -> int | None:
        if g1 is None or g2 is None or _geom_op_count(g1) * _geom_op_count(g2) > max_seg_ops:
            return None
        pair = _align_for_topology(
            g1, g2, default_crs=default_crs, bare_proj_min_coord=bare_proj_min_coord, cache=eff_cache,
        )
        return (1 if _planar_contains(pair[0], pair[1], cache=eff_cache) else 0) if pair is not None else None

    def _st_contains(a: object, b: object) -> int | None:
        return _contains_geoms(_parse(a), _parse(b))

    def _st_within(a: object, b: object) -> int | None:
        return _contains_geoms(_parse(b), _parse(a))

    def _st_pip_3(x: object, y: object, poly_raw: object) -> int | None:
        return _contains_geoms(_parse(poly_raw), _build_point(x, y, default_crs=default_crs))

    def _st_pip_4(x: object, y: object, poly_raw: object, pt_crs: object) -> int | None:
        return _contains_geoms(_parse(poly_raw), _build_point(x, y, crs_override=pt_crs, default_crs=default_crs))

    def _st_intersects(a: object, b: object) -> int | None:
        g1 = _parse(a)
        g2 = _parse(b)
        if g1 is None or g2 is None or _geom_op_count(g1) * _geom_op_count(g2) > max_seg_ops:
            return None
        pair = _align_for_topology(
            g1, g2, default_crs=default_crs, bare_proj_min_coord=bare_proj_min_coord, cache=eff_cache,
        )
        return (1 if _planar_intersects(pair[0], pair[1], cache=eff_cache) else 0) if pair is not None else None

    def _st_dwithin_3(a: object, b: object, dist_m: object) -> int | None:
        fd = _finite_float(dist_m)
        if fd is None or fd < 0.0:
            return None
        return _dwithin_geoms(_parse(a), _parse(b), fd)

    def _st_dwithin_4(a: object, b: object, dist_m: object, crs: object) -> int | None:
        fd = _finite_float(dist_m)
        if fd is None or fd < 0.0:
            return None
        return _dwithin_geoms(_parse_with_crs(a, crs), _parse_with_crs(b, crs), fd)

    def _st_measure_1(geom_raw: object, kind: str) -> float | None:
        g = _parse(geom_raw)
        return _measure_single(g, kind, cache=eff_cache, default_crs=default_crs) if g is not None else None

    def _st_measure_2(geom_raw: object, crs: object, kind: str) -> float | None:
        g = _parse_with_crs(geom_raw, crs)
        return _measure_single(g, kind, cache=eff_cache, default_crs=default_crs) if g is not None else None

    for fn_name in ("ST_Point", "ST_MakePoint"):
        conn.create_function(fn_name, 2, _make_point_2, deterministic=True)
        conn.create_function(fn_name, 3, _make_point_3, deterministic=True)
    conn.create_function("ST_SetSRID", 2, _geom_from_text_2, deterministic=True)
    conn.create_function("ST_GeomFromText", 1, _geom_from_text_1, deterministic=True)
    conn.create_function("ST_GeomFromText", 2, _geom_from_text_2, deterministic=True)
    conn.create_function("ST_GeomFromGeoJSON", 1, _geom_from_geojson, deterministic=True)
    conn.create_function("ST_X", 1, _st_x, deterministic=True)
    conn.create_function("ST_Y", 1, _st_y, deterministic=True)
    conn.create_function("ST_Centroid", 1, _st_centroid, deterministic=True)
    conn.create_function("ST_GeometryType", 1, _st_geom_type, deterministic=True)
    conn.create_function("ST_Distance", 2, _st_distance_2, deterministic=True)
    conn.create_function("ST_Distance", 3, _st_distance_3, deterministic=True)
    conn.create_function("ST_Distance", 4, _st_distance_4, deterministic=True)
    conn.create_function("ST_Distance", 5, _st_distance_5, deterministic=True)
    conn.create_function("ST_Contains", 2, _st_contains, deterministic=True)
    conn.create_function("ST_Within", 2, _st_within, deterministic=True)
    conn.create_function("ST_PointInPolygon", 3, _st_pip_3, deterministic=True)
    conn.create_function("ST_PointInPolygon", 4, _st_pip_4, deterministic=True)
    conn.create_function("ST_Intersects", 2, _st_intersects, deterministic=True)
    conn.create_function("ST_DWithin", 3, _st_dwithin_3, deterministic=True)
    conn.create_function("ST_DWithin", 4, _st_dwithin_4, deterministic=True)
    conn.create_function("ST_Area", 1, lambda g: _st_measure_1(g, "area"), deterministic=True)
    conn.create_function("ST_Area", 2, lambda g, c: _st_measure_2(g, c, "area"), deterministic=True)
    conn.create_function("ST_Length", 1, lambda g: _st_measure_1(g, "length"), deterministic=True)
    conn.create_function("ST_Length", 2, lambda g, c: _st_measure_2(g, c, "length"), deterministic=True)
    conn.create_function("ST_Perimeter", 1, lambda g: _st_measure_1(g, "perimeter"), deterministic=True)
    conn.create_function("ST_Perimeter", 2, lambda g, c: _st_measure_2(g, c, "perimeter"), deterministic=True)
