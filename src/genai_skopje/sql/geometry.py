"""Pure-stdlib geometry metrics (area in m^2, length in m, bounding box) for GeoJSON, GeoPackage WKB, and OGC WKT.

Uses exact 2D Shoelace / Euclidean formulas for projected metre coordinate systems and WGS84 ellipsoidal authalic
area / Haversine geodesic length for geographic lon/lat degrees — zero third-party packages.
"""

import math
import re
import struct
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path
from types import MappingProxyType

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = 2.0 * _WGS84_F - _WGS84_F * _WGS84_F
_WGS84_E = math.sqrt(_WGS84_E2)
_WGS84_QP = (1.0 - _WGS84_E2) * (
    1.0 / (1.0 - _WGS84_E2) - (1.0 / (2.0 * _WGS84_E)) * math.log((1.0 - _WGS84_E) / (1.0 + _WGS84_E))
)
_WGS84_R_Q = _WGS84_A * math.sqrt(_WGS84_QP / 2.0)
_WGS84_R_MEAN = 6371008.7714

_ENV_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
_WKB_TYPE_NAMES = {
    1: "Point", 2: "LineString", 3: "Polygon", 4: "MultiPoint",
    5: "MultiLineString", 6: "MultiPolygon", 7: "GeometryCollection",
}
_WKT_HEAD = re.compile(
    r"^\s*(?:SRID=(\d+)\s*;\s*)?"
    r"(MULTI(?:POINT|LINESTRING|POLYGON)|POINT|LINESTRING|POLYGON)\s*"
    r"(?:(ZM|Z|M)\b\s*)?",
    re.IGNORECASE,
)
_WKT_CANON = {
    "POINT": "Point", "LINESTRING": "LineString", "POLYGON": "Polygon",
    "MULTIPOINT": "MultiPoint", "MULTILINESTRING": "MultiLineString", "MULTIPOLYGON": "MultiPolygon",
}
_EXPECTED_UNIT_FOR_KIND: dict[str, str] = {
    "geographic": "degree",
    "projected": "metre",
    "web_mercator": "metre",
    "world_mercator": "metre",
}


@dataclass(frozen=True)
class VerifiedCrs:
    code: str
    kind: str
    unit: str
    canon: str
    scale: float
    geodesic_ok: bool
    name: str
    utm_zone: int | None = None


def load_epsg_crs_table(path: Path | None = None) -> Mapping[str, VerifiedCrs]:
    """Loads and validates `epsg_crs.toml` eagerly, enforcing `unit` <-> `kind` and `canon` integrity."""
    target = resources.files(__package__).joinpath("epsg_crs.toml") if path is None else path
    if not target.is_file():
        raise FileNotFoundError(f"Missing verified CRS table: {target}")
    raw = target.read_text(encoding="utf-8")
    try:
        doc = tomllib.loads(raw)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Malformed verified CRS table TOML: {exc}") from exc
    crs_tbl = doc.get("crs")
    if not isinstance(crs_tbl, dict) or not crs_tbl:
        raise ValueError("Verified CRS table must contain a non-empty [crs] table")
    out: dict[str, VerifiedCrs] = {}
    explicit_geod: dict[str, bool] = {}
    for code, entry in crs_tbl.items():
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid CRS entry for {code}: expected table")
        kind = entry.get("kind")
        unit = entry.get("unit")
        name = entry.get("name")
        if kind not in _EXPECTED_UNIT_FOR_KIND:
            raise ValueError(f"Invalid kind {kind!r} for {code}")
        expected_unit = _EXPECTED_UNIT_FOR_KIND[kind]
        if unit != expected_unit:
            raise ValueError(
                f"CRS {code} unit/kind mismatch: kind={kind!r} requires unit={expected_unit!r}, got {unit!r}"
            )
        if kind in ("web_mercator", "world_mercator") and (not code.startswith("EPSG:") or not code[5:].isdigit()):
            raise ValueError(f"CRS {code}: {kind} code must be EPSG:<digits>")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing official name for {code}")
        raw_canon = entry.get("canon", code)
        if not isinstance(raw_canon, str) or not raw_canon.strip():
            raise ValueError(f"Invalid canon target {raw_canon!r} for {code}")
        canon = raw_canon.strip()
        if "geodesic_ok" in entry:
            raw_geod = entry["geodesic_ok"]
            if not isinstance(raw_geod, bool):
                raise ValueError(f"CRS {code}: geodesic_ok must be a boolean")
            geodesic_ok = raw_geod
            explicit_geod[code] = geodesic_ok
        else:
            geodesic_ok = kind == "geographic"
        if kind != "geographic" and geodesic_ok:
            raise ValueError(f"CRS {code}: geodesic_ok=true is valid only for geographic CRS")
        utm_zone = entry.get("utm_zone")
        if utm_zone is not None and (
            isinstance(utm_zone, bool)
            or not isinstance(utm_zone, int)
            or not (1 <= utm_zone <= 60)
            or kind != "projected"
        ):
            raise ValueError(f"CRS {code}: utm_zone must be an integer in 1..60 on a projected CRS")
        out[code] = VerifiedCrs(
            code=code,
            kind=kind,
            unit=unit,
            canon=canon,
            scale=1.0,
            geodesic_ok=geodesic_ok,
            name=name.strip(),
            utm_zone=utm_zone,
        )
    for code, vcrs in list(out.items()):
        target_crs = out.get(vcrs.canon)
        if target_crs is None:
            raise ValueError(f"CRS {code}: canon target {vcrs.canon!r} does not exist in verified CRS table")
        if target_crs.canon != target_crs.code:
            raise ValueError(
                f"CRS {code}: canon target {vcrs.canon!r} must be a canonical root, got {target_crs.canon!r}"
            )
        if target_crs.kind != vcrs.kind:
            raise ValueError(
                f"CRS {code}: canon target {vcrs.canon!r} has kind {target_crs.kind!r}, expected {vcrs.kind!r}"
            )
        if code in explicit_geod and vcrs.geodesic_ok != target_crs.geodesic_ok:
            raise ValueError(
                f"CRS {code}: geodesic_ok={vcrs.geodesic_ok} contradicts canon target {vcrs.canon!r}"
            )
        if vcrs.geodesic_ok != target_crs.geodesic_ok:
            out[code] = replace(vcrs, geodesic_ok=target_crs.geodesic_ok)
    if not any(vcrs.kind == "web_mercator" for vcrs in out.values()):
        raise ValueError("Verified CRS table must contain at least one web_mercator entry")
    return MappingProxyType(out)


def _wm_codes_pat(table: Mapping[str, VerifiedCrs]) -> str:
    return "|".join(re.escape(c.removeprefix("EPSG:")) for c, v in table.items() if v.kind == "web_mercator")


def _build_web_mercator_re(table: Mapping[str, VerifiedCrs], wm_pat: str | None = None) -> re.Pattern[str]:
    pat = _wm_codes_pat(table) if wm_pat is None else wm_pat
    return re.compile(
        rf"(?:"
        rf"\bepsg\s*:{{1,2}}\s*(?:{pat})\b"
        rf"|urn:ogc:def:crs:epsg:[^:]*:(?:{pat})\b"
        rf"|\b(?:authority|id)\s*\[\s*\"epsg\"\s*,\s*\"?(?:{pat})\"?\s*\]"
        rf"|pseudo[-_\s]*mercator|web[-_\s]*mercator|mercator[-_\s]+auxiliary[-_\s]+sphere"
        rf")",
        re.I,
    )


VERIFIED_CRS_TABLE: Mapping[str, VerifiedCrs] = load_epsg_crs_table()
_WM_CODES_PAT = _wm_codes_pat(VERIFIED_CRS_TABLE)
_WEB_MERCATOR_RE = _build_web_mercator_re(VERIFIED_CRS_TABLE, _WM_CODES_PAT)
_OUTER_PROJ_RE = re.compile(r"\bPROJ(?:CRS|CS)\s*\[", re.I)
_OUTER_GEOG_RE = re.compile(r"\bGEOG(?:CRS|CS)\s*\[", re.I)
_OUTER_WKT_CRS_HEAD_RE = re.compile(r"\b(?:PROJ|GEOG)(?:CRS|CS)\s*\[", re.I)
_AUTH_KV_RE = re.compile(r'^\s*"EPSG"\s*,\s*"?(\d{1,7})"?\b', re.I)
_NESTED_GEOG_HEAD_RE = re.compile(
    r"\b(?:BASEGEOGCRS|GEOGCRS|GEOGCS|ELLIPSOID|SPHEROID|PRIMEM|PARAMETER)\s*\[",
    re.I,
)
_WKT_PROJ_METHOD_RE = re.compile(r"\b(?:PROJECTION|METHOD)\s*\[\s*\"([^\"]+)\"", re.I)
_WKT_UNIT_RE = re.compile(
    r"\b(?:(LENGTH|ANGLE|SCALE))?UNIT\s*\[\s*\"([^\"]+)\"\s*,\s*"
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)",
    re.I,
)
_ANGULAR_UNITS = frozenset({"degree", "degrees", "grad", "grade", "radian", "radians"})
_CRS84_OR_LL_RE = re.compile(
    r"(?:\b(?:rfc7946:crs84|ogc:crs84|crs84)\b|urn:ogc:def:crs:ogc:[^:]*:crs84\b|\+proj=(?:longlat|latlong)\b)",
    re.I,
)
_NON_AUX_MERC_PROJ_RE = re.compile(r"\+proj=merc\b", re.I)
_SPHERICAL_MERC_PROJ_RE = re.compile(r"\+nadgrids=@null\b", re.I)
_SPHERICAL_MERC_AB_RE = re.compile(r"(?=.*\+a=6378137(?:\.0+)?\b)(?=.*\+b=6378137(?:\.0+)?\b)", re.I)
_DEG_TO_RAD = math.pi / 180.0
_PROJ_TO_METER_RE = re.compile(
    r"\+to_meter=([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\b",
    re.I,
)
_PROJ_UNITS_RE = re.compile(r"\+units=([a-z0-9_-]+)\b", re.I)
_PROJ_NAME_RE = re.compile(r"\+proj=([a-z0-9_]+)\b", re.I)
_NON_LINEAR_PROJ_NAMES = frozenset({"longlat", "latlong", "latlon", "lonlat", "geocent", "merc", "noop"})
_GEOG_SUBBLOCK_RE = re.compile(r"\b(?:ELLIPSOID|SPHEROID|PRIMEM|PARAMETER)\s*\[", re.I)
_PRIMEM_RE = re.compile(
    r'\bPRIMEM\s*\[\s*"[^"]*"\s*,\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)',
    re.I,
)
_WGS84_GEOG_NAME_RE = re.compile(
    r"\b(?:wgs[_\s-]*1984|wgs[_\s-]*84|world\s+geodetic\s+system\s+1984|crs\s*84)\b",
    re.I,
)
_PROJ_UNIT_SCALES: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "km": 1000.0,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
    "us-ft": 1200.0 / 3937.0,
    "cm": 0.01,
    "mm": 0.001,
}
_DEG_UNIT_NAMES = frozenset({"degree", "degrees", "deg", "decimal degree", "decimal_degree"})
_NON_DEG_ANGULAR_NAMES = frozenset({"radian", "radians", "rad", "grad", "grade", "gon", "grads", "gons"})
_LINEAR_WKT_UNIT_NAMES = frozenset(_PROJ_UNIT_SCALES) | {
    "kilometre", "kilometres", "kilometer", "kilometers",
    "centimetre", "centimetres", "centimeter", "centimeters",
    "millimetre", "millimetres", "millimeter", "millimeters",
    "us survey foot", "us_survey_foot", "foot_us", "yard", "yards", "mile", "miles", "link", "chain",
}
_CTX_EPSG_RE = re.compile(r"(?:\bepsg\s*:{1,2}\s*(\d{4,6})\b|urn:ogc:def:crs:epsg:[^:]*:(\d{4,6})\b)", re.I)
_CTX_EPSG_UNIT_RE = re.compile(
    r"(?:(?:\bepsg\s*:{1,2}\s*(\d{4,6})|urn:ogc:def:crs:epsg:[^:]*:(\d{4,6}))"
    r"\s*(?:\(|\[|,|-|/|\bin\b)*\s*"
    r"(metres?|meters?|m|kilometres?|kilometers?|km|feet|foot|ft|degrees?|deg|radians?|rad|grads?|gons?)\b"
    r"|\b(metres?|meters?|kilometres?|kilometers?|feet|degrees?|radians?|grads?)"
    r"\s*\(\s*epsg\s*:{1,2}\s*(\d{4,6})\s*\))",
    re.I,
)
_CTX_LINEAR_UNIT_SCALES: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "metre": 1.0,
    "metres": 1.0,
    "km": 1000.0,
    "kilometer": 1000.0,
    "kilometers": 1000.0,
    "kilometre": 1000.0,
    "kilometres": 1000.0,
    "ft": 0.3048,
    "foot": 0.3048,
    "feet": 0.3048,
}
_OGC_CRS_URL_RE = re.compile(r"https?://(?:www\.)?opengis\.net/def/crs/epsg/[^/\s]+/(\d{4,6})(?:/|$|\?)", re.I)
_OGC_CRS84_URL_RE = re.compile(r"https?://(?:www\.)?opengis\.net/def/crs/ogc/[^/\s]+/crs84(?:/|$|\?)", re.I)
_SPATIALREF_EPSG_URL_RE = re.compile(r"(?:https?://)?(?:www\.)?spatialreference\.org/ref/epsg/(\d{4,6})(?:/|$|\?)", re.I)


def normalize_crs_link(href: str) -> str | None:
    """Extracts canonical EPSG / CRS84 hint from standard OGC or spatialreference.org CRS link URLs."""
    text = href.strip()
    if not text:
        return None
    m_ogc = _OGC_CRS_URL_RE.search(text)
    if m_ogc is not None:
        return f"EPSG:{m_ogc.group(1)}"
    if _OGC_CRS84_URL_RE.search(text) is not None:
        return "RFC7946:CRS84"
    m_sr = _SPATIALREF_EPSG_URL_RE.search(text)
    if m_sr is not None:
        return f"EPSG:{m_sr.group(1)}"
    return None

Point2D = tuple[float, float]


@dataclass(frozen=True)
class GeomMetrics:
    geom_type: str
    area_m2: float | None = None
    length_m: float | None = None
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class LayerCrsDecision:
    """Single CRS decision applied uniformly across every geometry in one layer."""
    crs_hint: str | None
    used_context: bool = False
    context_label: str = ""
    suppress_metrics: bool = False


def merge_bboxes(
    a: tuple[float, float, float, float] | None,
    b: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def wkt_srid(text: str) -> str | None:
    """Returns `EPSG:<code>` when an OGC WKT string carries an explicit `SRID=<code>;` prefix, else None."""
    match = _WKT_HEAD.match(text)
    if match is None or not match.group(1):
        return None
    return f"EPSG:{match.group(1)}"


def _context_overrides_bare_crs_unit(source_crs_hint: str, context_crs: tuple[str, str] | None) -> bool:
    """Whether `context_crs` gives `CONTEXT_PROJ` for bare `source_crs_hint` with a unit different from the table."""
    if context_crs is None:
        return False
    ctx_raw = context_crs[0].strip()
    if not ctx_raw.upper().startswith("CONTEXT_PROJ:"):
        return False
    inner_hint, scale_str = ctx_raw[13:].rsplit(":", 1)
    c_scale = float(scale_str)
    m_ctx = _CTX_EPSG_RE.search(inner_hint)
    ctx_key = f"EPSG:{int(m_ctx.group(1) or m_ctx.group(2))}" if m_ctx is not None else inner_hint.split()[0]
    ctx_ent = VERIFIED_CRS_TABLE.get(ctx_key)
    if ctx_ent is None or not (math.isfinite(c_scale) and c_scale > 0.0) or abs(c_scale - ctx_ent.scale) <= 1e-12:
        return False
    hint = normalize_crs_link(source_crs_hint.strip()) or source_crs_hint.strip()
    if (
        not hint
        or _OUTER_PROJ_RE.search(hint) is not None
        or _OUTER_GEOG_RE.search(hint) is not None
        or _PROJ_NAME_RE.search(hint) is not None
        or _inspect_linear_unit(hint)[0]
    ):
        return False
    m_src = _CTX_EPSG_RE.search(hint)
    src_key = f"EPSG:{int(m_src.group(1) or m_src.group(2))}" if m_src is not None else hint.split()[0]
    src_ent = VERIFIED_CRS_TABLE.get(src_key)
    return src_ent is not None and src_ent.canon == ctx_ent.canon


def resolve_layer_crs(
    kind: str,
    *,
    source_crs_hint: str | None,
    layer_bbox: tuple[float, float, float, float] | None,
    context_crs: tuple[str, str] | None,
    gpkg_srs_id: int | None = None,
    layer_has_explicit_srid: bool = False,
    row_bbox: tuple[float, float, float, float] | None = None,
) -> LayerCrsDecision:
    """Applies all 6 points of the CRS decision (`'geojson'|'gpkg'|'wkt'`), including mixed-SRID layers.

    1. GeoJSON without `crs` and GPKG with `srs_id = 0` default to CRS84 when coordinates fit `±180 / ±90`;
       otherwise Context CRS (if projected/Web Mercator) applies.
    2. Context CRS already enforces explicit unit adjacency to a single EPSG code (`extract_context_crs`).
    3. Source's own CRS (`source_crs_hint`) always wins and Context never overrides it.
    4. Unknown CRS yields `crs_hint=None` (`area_m2=None`, `length_m=None`).
    5. WKT without SRID (and GPKG with undefined non-zero `srs_id`): when coordinates fit `±180 / ±90`,
       projected Context CRS does not apply (`crs_hint=None`, no guessing).
    6. Mixed layers: (a) a row declaring its own CRS (WKT `SRID=` or GPKG `srs_id`, including explicit `0`)
       uses its own CRS; (b) a row without its own CRS in `±180 / ±90` never gets a projected CRS (`NULL`);
       (c) a row without SRID in a layer where other rows declare an explicit SRID gets `NULL` without guessing.
    """
    if source_crs_hint is not None:
        return LayerCrsDecision(
            source_crs_hint, False,
            suppress_metrics=_context_overrides_bare_crs_unit(source_crs_hint, context_crs),
        )
    is_gpkg_srs0 = kind == "gpkg" and gpkg_srs_id == 0
    if layer_has_explicit_srid and not is_gpkg_srs0:
        suppress = (
            kind == "gpkg"
            and gpkg_srs_id is not None
            and gpkg_srs_id > 0
            and _context_overrides_bare_crs_unit(f"EPSG:{gpkg_srs_id}", context_crs)
        )
        return LayerCrsDecision(None, False, suppress_metrics=suppress)
    is_geog_default = kind == "geojson" or is_gpkg_srs0
    eff_bbox = row_bbox if row_bbox is not None else layer_bbox
    if eff_bbox is None:
        return LayerCrsDecision("RFC7946:CRS84" if is_geog_default else None, False)
    row_in_ll = _in_lonlat_bounds(eff_bbox)
    layer_in_ll = _in_lonlat_bounds(layer_bbox) if layer_bbox is not None else row_in_ll
    if is_gpkg_srs0:
        if row_in_ll:
            return LayerCrsDecision("RFC7946:CRS84", False)
        if not layer_has_explicit_srid and context_crs is not None and (
            _classify_crs(eff_bbox, context_crs[0])[0] in ("projected", "web_mercator")
        ):
            return LayerCrsDecision(context_crs[0], True, context_crs[1])
        return LayerCrsDecision(None, False)
    if kind == "geojson":
        if layer_in_ll:
            return LayerCrsDecision("RFC7946:CRS84", False)
        if row_in_ll:
            return LayerCrsDecision(None, False)
        if context_crs is not None and _classify_crs(eff_bbox, context_crs[0])[0] in ("projected", "web_mercator"):
            return LayerCrsDecision(context_crs[0], True, context_crs[1])
        return LayerCrsDecision(None, False)
    if context_crs is not None:
        ctx_kind, _ = _classify_crs(eff_bbox, context_crs[0])
        if ctx_kind not in ("unknown", "world_mercator") and not (
            row_in_ll and ctx_kind in ("projected", "web_mercator")
        ):
            return LayerCrsDecision(context_crs[0], True, context_crs[1])
    return LayerCrsDecision(None, False)


def _authalic_lat(phi: float) -> float:
    s = math.sin(phi)
    es = _WGS84_E * s
    q = (1.0 - _WGS84_E2) * (s / (1.0 - es * es) - (1.0 / (2.0 * _WGS84_E)) * math.log((1.0 - es) / (1.0 + es)))
    return math.asin(max(-1.0, min(1.0, q / _WGS84_QP)))


def _in_lonlat_bounds(bbox: tuple[float, float, float, float] | None) -> bool:
    if bbox is None:
        return True
    min_x, min_y, max_x, max_y = bbox
    return -180.0 <= min_x <= 180.0 and -180.0 <= max_x <= 180.0 and -90.0 <= min_y <= 90.0 and -90.0 <= max_y <= 90.0


def _strip_nested_wkt_blocks(wkt: str, head_re: re.Pattern[str] = _NESTED_GEOG_HEAD_RE) -> str:
    """Removes nested WKT blocks matched by `head_re` so only outer CRS tokens/units remain."""
    out: list[str] = []
    pos = 0
    n = len(wkt)
    while pos < n:
        m = head_re.search(wkt, pos)
        if m is None:
            out.append(wkt[pos:])
            break
        out.append(wkt[pos:m.start()])
        depth = 1
        idx = m.end()
        while idx < n and depth > 0:
            if wkt[idx] == "[":
                depth += 1
            elif wkt[idx] == "]":
                depth -= 1
            idx += 1
        pos = idx
    return "".join(out)


def _inspect_linear_unit(crs_text: str) -> tuple[bool, float | None]:
    """Returns `(has_explicit_unit, scale_m_or_none)` for WKT `PROJCS`/`PROJCRS` or PROJ linear unit flags."""
    if _OUTER_PROJ_RE.search(crs_text) is not None:
        units = _WKT_UNIT_RE.findall(_strip_nested_wkt_blocks(crs_text))
        if not units:
            return False, 1.0
        lin = [
            float(uval)
            for ukind, uname, uval in units
            if ukind.upper() not in ("ANGLE", "SCALE") and uname.strip().lower() not in _ANGULAR_UNITS
        ]
        if not lin:
            return True, None
        scale = lin[-1]
        return True, (scale if (math.isfinite(scale) and scale > 0.0) else None)
    m_tm = _PROJ_TO_METER_RE.search(crs_text)
    if m_tm is not None:
        tm_val = float(m_tm.group(1))
        return True, (tm_val if (math.isfinite(tm_val) and tm_val > 0.0) else None)
    m_u = _PROJ_UNITS_RE.search(crs_text)
    if m_u is not None:
        return True, _PROJ_UNIT_SCALES.get(m_u.group(1).lower())
    return False, 1.0


def _inspect_geog_wkt(wkt: str) -> tuple[str, float, float]:
    """Returns `('deg'|'non_deg'|'invalid', rad_per_unit, primem_lon)` for an outer `GEOGCS`/`GEOGCRS`."""
    m_pm = _PRIMEM_RE.search(wkt)
    pm_lon = float(m_pm.group(1)) if m_pm is not None else 0.0
    units = _WKT_UNIT_RE.findall(_strip_nested_wkt_blocks(wkt, _GEOG_SUBBLOCK_RE))
    if not units:
        return "deg", _DEG_TO_RAD, pm_lon
    ukind, uname, uval_s = units[-1]
    uval = float(uval_s)
    uk_up = ukind.upper()
    un_low = uname.strip().lower()
    if not (math.isfinite(uval) and uval > 0.0) or uk_up in ("LENGTH", "SCALE") or un_low in _LINEAR_WKT_UNIT_NAMES:
        return "invalid", 0.0, pm_lon
    is_deg_factor = abs(uval - _DEG_TO_RAD) / _DEG_TO_RAD <= 1e-3
    if un_low in _DEG_UNIT_NAMES:
        return ("deg", _DEG_TO_RAD, pm_lon) if is_deg_factor else ("invalid", 0.0, pm_lon)
    return (
        ("deg", _DEG_TO_RAD, pm_lon)
        if (is_deg_factor and un_low not in _NON_DEG_ANGULAR_NAMES)
        else ("non_deg", uval, pm_lon)
    )


def _extract_top_level_wkt_blocks(wkt: str) -> list[tuple[bool, str, int | None]]:
    blocks: list[tuple[bool, str, int | None]] = []
    n = len(wkt)
    pos = 0
    while m := _OUTER_WKT_CRS_HEAD_RE.search(wkt, pos):
        is_proj = wkt[m.start() : m.end()].lstrip()[:4].upper() == "PROJ"
        idx = m.end()
        tok_start = idx
        in_quote = False
        found: int | None = None
        while idx < n:
            ch = wkt[idx]
            if ch == '"':
                in_quote = not in_quote
                idx += 1
            elif in_quote:
                idx += 1
            elif ch == ",":
                idx += 1
                tok_start = idx
            elif ch == "[":
                kw = wkt[tok_start:idx].strip().upper()
                sub_start = idx + 1
                depth = 1
                idx += 1
                sub_quote = False
                while idx < n and depth > 0:
                    c2 = wkt[idx]
                    if c2 == '"':
                        sub_quote = not sub_quote
                    elif not sub_quote:
                        if c2 == "[":
                            depth += 1
                        elif c2 == "]":
                            depth -= 1
                    idx += 1
                if kw in ("AUTHORITY", "ID"):
                    m_id = _AUTH_KV_RE.match(wkt[sub_start : idx - 1])
                    if m_id is not None and (code := int(m_id.group(1))) > 0:
                        found = code
                tok_start = idx
            elif ch == "]":
                idx += 1
                break
            else:
                idx += 1
        blocks.append((is_proj, wkt[m.start() : idx], found))
        pos = idx
    return blocks


def _extract_outer_wkt_epsg(wkt: str) -> int | None:
    blocks = _extract_top_level_wkt_blocks(wkt)
    return blocks[0][2] if blocks else None


@dataclass(frozen=True)
class ContextCrsDecision:
    crs: tuple[str, str] | None
    rejected_mark: str | None = None


def inspect_context_crs(context: str | None) -> ContextCrsDecision:
    """Inspects question Context for an unambiguous CRS and records a mark if the unit contradicts `epsg_crs.toml`."""
    if not context or not context.strip():
        return ContextCrsDecision(None)
    text = context.strip()
    wkt_blocks = _extract_top_level_wkt_blocks(text)
    if wkt_blocks:
        if len(wkt_blocks) > 1:
            return ContextCrsDecision(None)
        is_proj, wkt_block, outer_code = wkt_blocks[0]
        outside_text = text.replace(wkt_block, " ", 1)
        outside_epsg = {int(m.group(1) or m.group(2)) for m in _CTX_EPSG_RE.finditer(outside_text)}
        eff_code = outer_code
        if eff_code is not None:
            if outside_epsg - {eff_code}:
                return ContextCrsDecision(None)
        elif len(outside_epsg) > 1:
            return ContextCrsDecision(None)
        elif outside_epsg:
            eff_code = next(iter(outside_epsg))
        entry = VERIFIED_CRS_TABLE.get(f"EPSG:{eff_code}") if eff_code is not None else None
        if entry is not None and (
            (is_proj and entry.kind == "geographic") or (not is_proj and entry.kind != "geographic")
        ):
            return ContextCrsDecision(None, f"epsg_{eff_code}_wkt_kind_conflict")
        return ContextCrsDecision(
            (wkt_block, "WKT CRS from context") if _classify_crs(None, wkt_block)[0] != "unknown" else None
        )
    epsg_codes = {int(m.group(1) or m.group(2)) for m in _CTX_EPSG_RE.finditer(text)}
    if len(epsg_codes) > 1:
        return ContextCrsDecision(None)
    if len(epsg_codes) == 1:
        code = next(iter(epsg_codes))
        label = f"EPSG:{code}"
        entry = VERIFIED_CRS_TABLE.get(label)
        if entry is None or entry.kind == "world_mercator":
            return ContextCrsDecision(None)
        m_u = _CTX_EPSG_UNIT_RE.search(text)
        if m_u is None:
            return ContextCrsDecision(None)
        unit_tok = (m_u.group(3) or m_u.group(4)).lower()
        if unit_tok.startswith("deg"):
            if entry.kind == "geographic":
                return ContextCrsDecision((entry.canon, label))
            return ContextCrsDecision(None, f"epsg_{code}_unit_conflict")
        if unit_tok.startswith(("rad", "grad", "gon")) or entry.kind == "geographic":
            return ContextCrsDecision(None, f"epsg_{code}_unit_conflict")
        scale = _CTX_LINEAR_UNIT_SCALES[unit_tok]
        if entry.kind == "web_mercator" and scale == 1.0:
            return ContextCrsDecision((entry.canon, label))
        return ContextCrsDecision((f"CONTEXT_PROJ:{label}:{scale}", label))
    if re.search(r"\+proj=[a-z0-9_]+\b", text, re.I) and _classify_crs(None, text)[0] != "unknown":
        return ContextCrsDecision((text, "PROJ CRS from context"))
    return ContextCrsDecision(None)


def extract_context_crs(
    context: str, *, marks_out: list[str] | None = None,
) -> tuple[str, str] | None:
    """Extracts `(crs_hint, display_label)` from question Context per `epsg_crs.toml`, else None."""
    decision = inspect_context_crs(context)
    if decision.rejected_mark is not None and marks_out is not None:
        marks_out.append(decision.rejected_mark)
    return decision.crs


def _classify_crs(bbox: tuple[float, float, float, float] | None, crs_hint: str | None) -> tuple[str, float]:
    """Classifies CRS into `('geographic'|'projected'|'web_mercator'|'world_mercator'|'unknown', unit_scale_m)`.

    Never guesses CRS from coordinate magnitudes alone: unknown CRS yields `'unknown'` -> `None` area/length.
    """
    if not crs_hint:
        return ("unknown", 1.0)
    hint = crs_hint.strip()
    norm_link = normalize_crs_link(hint)
    if norm_link is not None:
        hint = norm_link
    if not hint or hint.lower() == "undefined":
        return ("unknown", 1.0)
    if hint.upper().startswith("CONTEXT_PROJ:"):
        inner_hint, scale_str = hint[13:].rsplit(":", 1)
        c_scale = float(scale_str)
        if not (math.isfinite(c_scale) and c_scale > 0.0):
            return ("unknown", 1.0)
        if _WEB_MERCATOR_RE.search(inner_hint):
            return ("web_mercator", c_scale)
        m_in = _CTX_EPSG_RE.search(inner_hint)
        in_key = f"EPSG:{int(m_in.group(1) or m_in.group(2))}" if m_in is not None else inner_hint.split()[0]
        in_ent = VERIFIED_CRS_TABLE.get(in_key)
        if in_ent is not None and in_ent.kind == "world_mercator":
            return ("world_mercator", c_scale)
        return ("projected", c_scale)
    is_sph_merc = bool(
        _WEB_MERCATOR_RE.search(hint)
        or (
            _NON_AUX_MERC_PROJ_RE.search(hint)
            and (_SPHERICAL_MERC_PROJ_RE.search(hint) or _SPHERICAL_MERC_AB_RE.search(hint))
        )
    )
    if is_sph_merc:
        _, wm_scale = _inspect_linear_unit(hint)
        return ("web_mercator", wm_scale) if wm_scale is not None else ("unknown", 1.0)
    has_proj_wkt = _OUTER_PROJ_RE.search(hint) is not None
    has_geog_wkt = _OUTER_GEOG_RE.search(hint) is not None
    if has_geog_wkt and not has_proj_wkt:
        g_stat, _, pm_lon = _inspect_geog_wkt(hint)
        return (
            ("geographic", 1.0)
            if (g_stat == "deg" and abs(pm_lon) <= 1e-9 and _in_lonlat_bounds(bbox))
            else ("unknown", 1.0)
        )
    if has_proj_wkt:
        outer = _strip_nested_wkt_blocks(hint)
        for pm in _WKT_PROJ_METHOD_RE.findall(outer):
            if re.match(r"^\s*mercator(?:$|[^a-z])", pm, re.I) and not re.search(r"auxiliary|pseudo", pm, re.I):
                return ("unknown", 1.0)
        has_u, p_scale = _inspect_linear_unit(hint)
        return ("projected", p_scale) if (has_u and p_scale is not None) else ("unknown", 1.0)
    has_u, p_scale = _inspect_linear_unit(hint)
    m_ep = _CTX_EPSG_RE.search(hint)
    crs_key = f"EPSG:{int(m_ep.group(1) or m_ep.group(2))}" if m_ep is not None else hint.split()[0]
    v_ent = VERIFIED_CRS_TABLE.get(crs_key)
    is_ver_geog = v_ent is not None and v_ent.kind == "geographic" and v_ent.geodesic_ok
    if _CRS84_OR_LL_RE.search(hint) or (is_ver_geog and _PROJ_NAME_RE.search(hint) is None):
        return ("geographic", 1.0) if (not has_u and _in_lonlat_bounds(bbox)) else ("unknown", 1.0)
    m_proj = _PROJ_NAME_RE.search(hint)
    if m_proj is not None:
        if m_proj.group(1).lower() in _NON_LINEAR_PROJ_NAMES or p_scale is None:
            return ("unknown", 1.0)
        return ("projected", p_scale)
    if v_ent is not None and v_ent.kind in ("projected", "world_mercator"):
        return (v_ent.kind, p_scale if has_u else v_ent.scale) if p_scale is not None else ("unknown", 1.0)
    if has_u and p_scale is not None and m_ep is None:
        return ("projected", p_scale)
    return ("unknown", 1.0)


def _unproject_web_mercator(pt: Point2D) -> Point2D:
    x, y = pt
    lon = math.degrees(x / _WGS84_A)
    lat = math.degrees(2.0 * math.atan(math.exp(max(-50.0, min(50.0, y / _WGS84_A)))) - math.pi * 0.5)
    return (lon, lat)


def _pts_bbox(pts: Iterable[Point2D]) -> tuple[float, float, float, float] | None:
    it = iter(pts)
    first = next(it, None)
    if first is None:
        return None
    min_x = max_x = first[0]
    min_y = max_y = first[1]
    for x, y in it:
        if x < min_x:
            min_x = x
        elif x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        elif y > max_y:
            max_y = y
    return (min_x, min_y, max_x, max_y)


def _ring_area(ring: Sequence[Point2D], geographic: bool) -> float:
    n = len(ring)
    if n < 3:
        return 0.0
    if not geographic:
        acc = 0.0
        for i in range(n):
            x1, y1 = ring[i]
            x2, y2 = ring[(i + 1) % n]
            acc += x1 * y2 - x2 * y1
        return abs(acc) * 0.5
    acc = 0.0
    for i in range(n):
        lon1, lat1 = math.radians(ring[i][0]), _authalic_lat(math.radians(ring[i][1]))
        lon2, lat2 = math.radians(ring[(i + 1) % n][0]), _authalic_lat(math.radians(ring[(i + 1) % n][1]))
        acc += (lon2 - lon1) * (2.0 + math.sin(lat1) + math.sin(lat2))
    return abs(acc * _WGS84_R_Q * _WGS84_R_Q * 0.5)


def _poly_area(rings: Sequence[Sequence[Point2D]], geographic: bool) -> float:
    if not rings:
        return 0.0
    outer = _ring_area(rings[0], geographic)
    holes = sum(_ring_area(r, geographic) for r in rings[1:])
    return max(0.0, outer - holes)


def _line_length(pts: Sequence[Point2D], geographic: bool) -> float:
    if len(pts) < 2:
        return 0.0
    if not geographic:
        return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))
    total = 0.0
    for i in range(len(pts) - 1):
        lon1, lat1 = math.radians(pts[i][0]), math.radians(pts[i][1])
        lon2, lat2 = math.radians(pts[i + 1][0]), math.radians(pts[i + 1][1])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat * 0.5) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon * 0.5) ** 2
        total += 2.0 * _WGS84_R_MEAN * math.asin(min(1.0, math.sqrt(max(0.0, a))))
    return total


def _to_point(obj: object) -> Point2D | None:
    if isinstance(obj, (list, tuple)) and len(obj) >= 2:
        x, y = obj[0], obj[1]
        if (isinstance(x, (int, float)) and not isinstance(x, bool)
                and isinstance(y, (int, float)) and not isinstance(y, bool)
                and math.isfinite(x) and math.isfinite(y)):
            return (float(x), float(y))
    return None


def _to_ring(obj: object) -> list[Point2D]:
    if not isinstance(obj, (list, tuple)):
        return []
    out: list[Point2D] = []
    for item in obj:
        pt = _to_point(item)
        if pt is not None:
            out.append(pt)
    return out


def _metrics_from_parts(geom_type: str, points: Sequence[Point2D], lines: Sequence[Sequence[Point2D]],
                        polys: Sequence[Sequence[Sequence[Point2D]]], crs_hint: str | None) -> GeomMetrics:
    all_pts: list[Point2D] = list(points)
    for ln in lines:
        all_pts.extend(ln)
    for poly in polys:
        for ring in poly:
            all_pts.extend(ring)
    bbox = _pts_bbox(all_pts)
    mode, scale = _classify_crs(bbox, crs_hint)
    if mode in ("unknown", "world_mercator"):
        return GeomMetrics(geom_type, None, None, bbox)
    if mode == "web_mercator":
        u_lines = [
            [_unproject_web_mercator((pt[0] * scale, pt[1] * scale)) for pt in ln]
            for ln in lines
        ]
        u_polys = [
            [[_unproject_web_mercator((pt[0] * scale, pt[1] * scale)) for pt in r] for r in poly]
            for poly in polys
        ]
        area = sum(_poly_area(p, True) for p in u_polys) if u_polys else None
        length = sum(_line_length(ln, True) for ln in u_lines) if u_lines else None
        return GeomMetrics(geom_type, area, length, bbox)
    geographic = mode == "geographic"
    area = (sum(_poly_area(p, geographic) for p in polys) * (scale * scale)) if polys else None
    length = (sum(_line_length(ln, geographic) for ln in lines) * scale) if lines else None
    return GeomMetrics(geom_type, area, length, bbox)


def _collect_geojson(geom: object, points: list[Point2D], lines: list[list[Point2D]],
                     polys: list[list[list[Point2D]]], depth: int = 0) -> str | None:
    if not isinstance(geom, dict) or depth > 16:
        return None
    gtype = geom.get("type")
    if not isinstance(gtype, str) or not gtype:
        return None
    if gtype == "GeometryCollection":
        for member in geom.get("geometries") or ():
            _collect_geojson(member, points, lines, polys, depth + 1)
        return gtype
    coords = geom.get("coordinates")
    if gtype == "Point":
        pt = _to_point(coords)
        if pt is not None:
            points.append(pt)
    elif gtype == "MultiPoint":
        points.extend(_to_ring(coords))
    elif gtype == "LineString":
        ln = _to_ring(coords)
        if ln:
            lines.append(ln)
    elif gtype == "MultiLineString" and isinstance(coords, list):
        for part in coords:
            ln = _to_ring(part)
            if ln:
                lines.append(ln)
    elif gtype == "Polygon" and isinstance(coords, list):
        rings = [r for r in (_to_ring(part) for part in coords) if r]
        if rings:
            polys.append(rings)
    elif gtype == "MultiPolygon" and isinstance(coords, list):
        for poly in coords:
            if isinstance(poly, list):
                rings = [r for r in (_to_ring(part) for part in poly) if r]
                if rings:
                    polys.append(rings)
    return gtype


def geojson_metrics(geom: object, *, crs_hint: str | None = None) -> GeomMetrics | None:
    """Computes `GeomMetrics` for a GeoJSON geometry object."""
    points: list[Point2D] = []
    lines: list[list[Point2D]] = []
    polys: list[list[list[Point2D]]] = []
    gtype = _collect_geojson(geom, points, lines, polys)
    if gtype is None:
        return None
    return _metrics_from_parts(gtype, points, lines, polys, crs_hint)


class _WkbCursor:
    def __init__(self, data: bytes, offset: int) -> None:
        self.data = data
        self.pos = offset

    def unpack(self, fmt: str) -> tuple:
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.data):
            raise ValueError("truncated wkb")
        vals = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += size
        return vals

    def read_points(self, endian: str, count: int, dims: int) -> list[Point2D]:
        step = 8 * dims
        if count < 0 or self.pos + count * step > len(self.data):
            raise ValueError("truncated points")
        pts: list[Point2D] = []
        fmt = f"{endian}dd"
        for _ in range(count):
            x, y = struct.unpack_from(fmt, self.data, self.pos)
            self.pos += step
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
        return pts


def _parse_wkb(cur: _WkbCursor, points: list[Point2D], lines: list[list[Point2D]],
               polys: list[list[list[Point2D]]], depth: int = 0) -> tuple[str, int | None]:
    if depth > 16:
        raise ValueError("wkb depth exceeded")
    (byte_order,) = cur.unpack("<B")
    if byte_order not in (0, 1):
        raise ValueError("invalid wkb byte order")
    endian = "<" if byte_order == 1 else ">"
    (raw_type,) = cur.unpack(f"{endian}I")
    has_srid = bool(raw_type & 0x20000000)
    ewkb_z = bool(raw_type & 0x80000000)
    ewkb_m = bool(raw_type & 0x40000000)
    masked = raw_type & 0x0FFFFFFF
    iso_dim = masked // 1000
    base_type = masked % 1000
    dims = 2 + (1 if (ewkb_z or iso_dim in (1, 3)) else 0) + (1 if (ewkb_m or iso_dim in (2, 3)) else 0)
    srid: int | None = None
    if has_srid:
        (srid,) = cur.unpack(f"{endian}I")
    gname = _WKB_TYPE_NAMES.get(base_type)
    if gname is None:
        raise ValueError("unsupported wkb type")
    if base_type == 1:
        pts = cur.read_points(endian, 1, dims)
        points.extend(pts)
    elif base_type == 2:
        (n_pts,) = cur.unpack(f"{endian}I")
        ln = cur.read_points(endian, n_pts, dims)
        if ln:
            lines.append(ln)
    elif base_type == 3:
        (n_rings,) = cur.unpack(f"{endian}I")
        rings: list[list[Point2D]] = []
        for _ in range(n_rings):
            (n_pts,) = cur.unpack(f"{endian}I")
            ring = cur.read_points(endian, n_pts, dims)
            if ring:
                rings.append(ring)
        if rings:
            polys.append(rings)
    else:
        (n_parts,) = cur.unpack(f"{endian}I")
        for _ in range(n_parts):
            _parse_wkb(cur, points, lines, polys, depth + 1)
    return gname, srid


def gpkg_wkb_metrics(blob: bytes, *, crs_hint: str | None = None) -> GeomMetrics | None:
    """Computes `GeomMetrics` from a GeoPackage Binary (`GP`) or raw WKB/EWKB byte string."""
    if not blob:
        return None
    offset = 0
    srs_id: int | None = None
    if blob.startswith(b"GP"):
        if len(blob) < 8:
            return None
        flags = blob[3]
        if flags & 0x10:  # empty geometry flag
            return None
        env_code = (flags >> 1) & 0x07
        env_bytes = _ENV_BYTES.get(env_code)
        if env_bytes is None:
            return None
        endian = "<" if (flags & 0x01) else ">"
        (srs_id,) = struct.unpack_from(f"{endian}i", blob, 4)
        offset = 8 + env_bytes
        if offset >= len(blob):
            return None

    points: list[Point2D] = []
    lines: list[list[Point2D]] = []
    polys: list[list[list[Point2D]]] = []
    try:
        gname, ewkb_srid = _parse_wkb(_WkbCursor(blob, offset), points, lines, polys)
    except (ValueError, struct.error):
        return None
    hint = crs_hint or (f"EPSG:{ewkb_srid or srs_id}" if (ewkb_srid or srs_id) else None)
    return _metrics_from_parts(gname, points, lines, polys, hint)


def _split_top_level(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced parens")
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if depth != 0:
        raise ValueError("unclosed parens")
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _unwrap_parens(text: str) -> str:
    s = text.strip()
    if len(s) < 2 or s[0] != "(" or s[-1] != ")":
        raise ValueError("missing parens")
    return s[1:-1].strip()


def _parse_wkt_coords(text: str) -> list[Point2D]:
    pts: list[Point2D] = []
    for item in _split_top_level(text):
        item = item.strip()
        if item.startswith("(") and item.endswith(")"):
            item = item[1:-1].strip()
        toks = item.split()
        if len(toks) < 2:
            raise ValueError("bad coord")
        x, y = float(toks[0]), float(toks[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("non-finite coord")
        pts.append((x, y))
    return pts


def wkt_metrics(text: str, *, crs_hint: str | None = None) -> GeomMetrics | None:
    """Computes `GeomMetrics` from an OGC Well-Known Text geometry string, or None if invalid/empty."""
    if not text:
        return None
    match = _WKT_HEAD.match(text)
    if match is None:
        return None
    srid_str, raw_type, _ = match.groups()
    body = text[match.end():].strip()
    if not body or body.upper() == "EMPTY":
        return None
    gtype = _WKT_CANON[raw_type.upper()]
    points: list[Point2D] = []
    lines: list[list[Point2D]] = []
    polys: list[list[list[Point2D]]] = []
    try:
        inner = _unwrap_parens(body)
        if gtype == "Point":
            points.extend(_parse_wkt_coords(inner))
        elif gtype == "MultiPoint":
            points.extend(_parse_wkt_coords(inner))
        elif gtype == "LineString":
            lines.append(_parse_wkt_coords(inner))
        elif gtype == "MultiLineString":
            for part in _split_top_level(inner):
                lines.append(_parse_wkt_coords(_unwrap_parens(part)))
        elif gtype == "Polygon":
            polys.append([_parse_wkt_coords(_unwrap_parens(r)) for r in _split_top_level(inner)])
        else:
            for poly_part in _split_top_level(inner):
                rings = [_parse_wkt_coords(_unwrap_parens(r)) for r in _split_top_level(_unwrap_parens(poly_part))]
                polys.append(rings)
    except ValueError:
        return None
    srid_hint = f"EPSG:{srid_str}" if srid_str else None
    if srid_hint is not None:
        return _metrics_from_parts(gtype, points, lines, polys, srid_hint)
    return _metrics_from_parts(gtype, points, lines, polys, crs_hint)


def is_wkt_sample(samples: Sequence[object]) -> bool:
    """Whether a column's sample values contain at least one valid OGC WKT geometry."""
    for val in samples:
        if isinstance(val, str) and _WKT_HEAD.match(val) is not None and wkt_metrics(val) is not None:
            return True
    return False
