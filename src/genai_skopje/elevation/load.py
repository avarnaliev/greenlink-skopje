"""Loading and structural validation for the elevation (lidar & terrain) family.

Reads only the sources listed in `question.source_ids`, enforces size/row limits, parses embedded OGC WKT CRS
definitions without hardcoded EPSG literals, verifies projected CRS against `VERIFIED_CRS_TABLE` and file-embedded
WKT, pairs aligned single-band floating-point GeoTIFF rasters, and loads polygon zones, cost CSVs, and metadata/guide
documents under a single error boundary.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.geotiff import Affine, RasterImage, open_raster
from genai_skopje.readers.las import LasCloud, open_las, read_vlrs
from genai_skopje.readers.tiff import LINEAR_UNITS, GeoCrs, byte_source
from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE

_MAX_INT_DIGITS = 18
_MAX_DEC_CHARS = 48
_MAX_CONVENTION_LINE_CHARS = 4096
UNREADABLE_ERRORS = (ValueError, RecursionError, ReadError, OSError, csv.Error, ArithmeticError, MemoryError)
_LAS_EXTS = frozenset({".las", ".laz"})
_TIF_EXTS = frozenset({".tif", ".tiff"})
_GEOJSON_EXTS = frozenset({".geojson", ".json"})
_CSV_EXTS = frozenset({".csv"})
_XML_EXTS = frozenset({".xml"})
_DOC_EXTS = frozenset({".md", ".txt"})
_LAS_WKT_USER_ID = "LASF_Projection"
_LAS_WKT_RECORD_ID = 2112
_MERCATOR_TOKENS = ("mercator", "pseudo-mercator", "popular visualisation")
_EPSG_CODE_RE = re.compile(r"EPSG[:\s]+(\d{1,10})", re.IGNORECASE)
_WKT_AUTH_RE = re.compile(r'AUTHORITY\s*\[\s*"EPSG"\s*,\s*"(\d{1,10})"\s*\]', re.IGNORECASE)
_WKT_UNIT_RE = re.compile(
    r'UNIT\s*\[\s*"([^"]{1,80})"\s*,\s*([0-9]{1,18}(?:\.[0-9]{1,18})?(?:[eE][+-]?[0-9]{1,4})?)'
    r'(?:\s*,\s*AUTHORITY\s*\[\s*"EPSG"\s*,\s*"(\d{1,10})"\s*\])?\s*\]',
    re.IGNORECASE,
)
_WKT_PROJ_RE = re.compile(r'PROJECTION\s*\[\s*"([^"]{1,80})"\s*\]', re.IGNORECASE)
_WKT_DATUM_RE = re.compile(r'VERT_DATUM\s*\[\s*"([^"]{1,100})"', re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_COMPACT_DATE_RE = re.compile(r"\b(\d{4})(\d{2})(\d{2})\b")
_NOMINAL_PPM_RE = re.compile(
    r"(\d{1,6}(?:\.\d{1,4})?)\s*(?:points?\s+per\s+square\s+met(?:re|er)|ppsm|ppm)\b",
    re.IGNORECASE,
)
_DATE_SPAN_RE = re.compile(
    r"\bbetween\s+([A-Z][a-z]{2,9}(?:\s+\d{1,2})?(?:,?\s*\d{4})?)\s+and\s+"
    r"([A-Z][a-z]{2,9}(?:\s+\d{1,2})?(?:,?\s*\d{4})?)\b"
)
_NAME_FIELDS = ("name", "title", "label", "area_name", "zone_name", "site_name", "id")
_SCOPE_FIELDS = ("scope", "note", "notes", "description", "caveat")


def safe_int(text: str) -> int | None:
    """Parse an ASCII base-10 integer safely with a length bound."""
    s = text.strip()
    if not s:
        return None
    sign = 1
    if s[0] in "+-":
        sign = -1 if s[0] == "-" else 1
        s = s[1:]
    if not s or len(s) > _MAX_INT_DIGITS or not (s.isascii() and s.isdecimal()):
        return None
    return sign * int(s)


def safe_decimal(text: str) -> Decimal | None:
    """Parse a finite Decimal with a length bound, returning None on invalid or non-finite values."""
    s = text.strip().replace(",", "")
    if not s or len(s) > _MAX_DEC_CHARS:
        return None
    try:
        val = Decimal(s)
    except InvalidOperation:
        return None
    return val if val.is_finite() else None


def safe_float(text: str) -> float | None:
    """Parse a finite float safely."""
    dec = safe_decimal(text)
    if dec is None:
        return None
    val = float(dec)
    return val if math.isfinite(val) else None


def _make_input(path: Path) -> Input:
    return Input(path.name, path.stat().st_size, lambda: path.open("rb"))


@dataclass(frozen=True)
class CrsSpec:
    """Resolved coordinate reference system for a file (projected, geographic, or unknown)."""
    epsg: int | None
    kind: str  # "projected", "geographic", "web_mercator", "unknown"
    name: str
    unit_name: str
    unit_scale: float | None  # metres per linear unit
    unit_epsg: int | None
    area_ok: bool


@dataclass(frozen=True)
class VertCrsSpec:
    """Vertical coordinate reference system parsed from WKT or metadata."""
    epsg: int | None
    name: str
    datum: str
    unit_name: str
    unit_scale: float | None


@dataclass(frozen=True)
class CloudInfo:
    """Loaded LAS/LAZ point cloud header and CRS metadata."""
    source: Source
    path: Path
    cloud: LasCloud
    wkt: str
    horiz_crs: CrsSpec
    vert_crs: VertCrsSpec | None
    creation_date: date | None


@dataclass(frozen=True)
class RasterLayer:
    """One loaded single-band floating-point GeoTIFF header and resolved CRS."""
    source: Source
    path: Path
    image: RasterImage
    crs: CrsSpec
    role_hint: str  # "surface", "terrain", or ""


@dataclass(frozen=True)
class RasterPair:
    """Two aligned single-band floating-point GeoTIFFs on an identical grid and CRS."""
    upper: RasterLayer
    lower: RasterLayer
    crs: CrsSpec
    transform: Affine
    width: int
    height: int


@dataclass(frozen=True)
class ZoneFeature:
    """One polygon/multipolygon study zone from GeoJSON."""
    source: Source
    feature_index: int  # 1-based for Feature(n) locator
    feature_id: str
    name: str
    scope: str
    # Sequence of polygons; each polygon is (exterior_ring, tuple_of_hole_rings).
    polygons: tuple[tuple[tuple[tuple[float, float], ...], tuple[tuple[tuple[float, float], ...], ...]], ...]
    crs: CrsSpec
    geom_area_m2: float | None
    hole_areas_m2: tuple[float, ...]


@dataclass(frozen=True)
class CostEntry:
    """One row of a cost table matching a zone."""
    source: Source
    row_index: int  # 1-based data row for Row(n) locator
    feature_id: str
    zone_name: str
    cost: Decimal
    cost_column: str


@dataclass(frozen=True)
class DocLine:
    """One non-empty line of a text/markdown guide or report."""
    source: Source
    line_no: int
    text: str


@dataclass(frozen=True)
class SurveyMetadata:
    """Dates, nominal specs, and classification definitions extracted from XML/JSON metadata."""
    acq_start: str = ""
    acq_end: str = ""
    acq_text: str = ""
    acq_ref: tuple[str, int | None, str] | None = None
    pub_date: str = ""
    pub_ref: tuple[str, int | None, str] | None = None
    xml_pub_date: str = ""
    xml_pub_ref: tuple[str, int | None, str] | None = None
    nominal_ppm: float | None = None
    nominal_ppm_ref: tuple[str, int | None, str] | None = None
    notes: str = ""
    notes_ref: tuple[str, int | None, str] | None = None
    xml_horiz_units: str = ""
    xml_vert_units: str = ""
    xml_vert_datum: str = ""
    xml_crs_ref: tuple[str, int | None, str] | None = None
    class_defs: Mapping[int, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.class_defs is None:
            object.__setattr__(self, "class_defs", {})


@dataclass(frozen=True)
class ElevationPacket:
    """All elevation/lidar sources of one question."""
    sources: Mapping[str, Source]
    cloud: CloudInfo | None
    rasters: tuple[RasterLayer, ...]
    pair: RasterPair | None
    zones: tuple[ZoneFeature, ...]
    zones_source: Source | None
    costs: tuple[CostEntry, ...]
    costs_source: Source | None
    docs: tuple[DocLine, ...]
    metadata: SurveyMetadata
    admissible_range: tuple[float, float] | None
    admissible_ref: tuple[str, int | None, str] | None
    guide_class_defs: Mapping[int, str]


_WKT_STRUCT_RE = re.compile(r'["\[\]()]')
_WKT_BRACKET_RE = re.compile(r'["\[\]]')


def _extract_wkt_block(wkt: str, keyword: str) -> str:
    """Extract a balanced `KEYWORD[...]` block from OGC WKT, respecting quoted strings (single-pass O(n))."""
    idx = wkt.upper().find(f"{keyword.upper()}[")
    if idx < 0:
        return ""
    start = wkt.find("[", idx)
    depth = 0
    quoted = False
    for m in _WKT_BRACKET_RE.finditer(wkt, start):
        ch = m.group(0)
        if ch == '"':
            quoted = not quoted
        elif not quoted:
            if ch == "[":
                depth += 1
            else:
                depth -= 1
                if depth == 0:
                    return wkt[idx:m.end()]
    return ""


def _wkt_outer_name(block: str) -> str:
    m = re.match(r'[A-Z_]+\s*\[\s*"([^"]{1,160})"', block, re.IGNORECASE)
    return m.group(1).strip() if m else ""


def _advance_wkt_depth(block: str, start: int, end: int, depth: int, quoted: bool) -> tuple[int, bool]:
    """Advance WKT bracket/quote nesting state from `start` to `end` in a single O(end - start) pass."""
    for m in _WKT_STRUCT_RE.finditer(block, start, end):
        ch = m.group(0)
        if ch == '"':
            quoted = not quoted
        elif not quoted:
            if ch in "[(":
                depth += 1
            else:
                depth -= 1
    return depth, quoted


def _wkt_outer_epsg(block: str) -> int | None:
    """Return the EPSG code attached directly at depth 1 inside `block` (single-pass O(n))."""
    if not block:
        return None
    found: int | None = None
    pos = 0
    depth = 0
    quoted = False
    for m in _WKT_AUTH_RE.finditer(block):
        start = m.start()
        depth, quoted = _advance_wkt_depth(block, pos, start, depth, quoted)
        pos = start
        if depth == 1 and not quoted:
            code = safe_int(m.group(1))
            if code is not None:
                found = code
    return found


def _wkt_outer_unit(block: str) -> tuple[str, float | None, int | None]:
    """Return (unit_name, metres_per_unit, unit_epsg) at depth 1 inside `block` (single-pass O(n))."""
    if not block:
        return "", None, None
    pos = 0
    depth = 0
    quoted = False
    for m in _WKT_UNIT_RE.finditer(block):
        start = m.start()
        depth, quoted = _advance_wkt_depth(block, pos, start, depth, quoted)
        pos = start
        if depth == 1 and not quoted:
            name = m.group(1).strip()
            scale = safe_float(m.group(2))
            epsg = safe_int(m.group(3)) if m.group(3) else None
            return name, scale, epsg
    return "", None, None


def wkt_compound_info(wkt: str) -> tuple[bool, int | None]:
    """Return (has_compd_cs, outer_epsg) by inspecting an embedded OGC COMPD_CS WKT block."""
    if not wkt or not wkt.strip():
        return False, None
    compd_block = _extract_wkt_block(wkt, "COMPD_CS")
    if not compd_block:
        return False, None
    return True, _wkt_outer_epsg(compd_block)


def parse_wkt_crs(wkt: str) -> tuple[CrsSpec | None, VertCrsSpec | None]:
    """Parse horizontal (PROJCS/GEOGCS) and vertical (VERT_CS) CRS specs from an OGC WKT string."""
    if not wkt or not wkt.strip():
        return None, None
    proj_block = _extract_wkt_block(wkt, "PROJCS")
    vert_block = _extract_wkt_block(wkt, "VERT_CS")
    horiz: CrsSpec | None = None
    if proj_block:
        name = _wkt_outer_name(proj_block)
        epsg = _wkt_outer_epsg(proj_block)
        u_name, u_scale, u_epsg = _wkt_outer_unit(proj_block)
        proj_m = _WKT_PROJ_RE.search(proj_block)
        proj_name = (proj_m.group(1).lower() if proj_m else "")
        is_merc = (
            ("mercator" in proj_name and "transverse" not in proj_name and "oblique" not in proj_name)
            or "popular visualisation" in proj_name
            or "popular visualization" in proj_name
        )
        kind = "web_mercator" if is_merc else "projected"
        area_ok = (kind == "projected") and (u_scale is not None) and (u_scale > 0)
        horiz = CrsSpec(epsg, kind, name, u_name, u_scale, u_epsg, area_ok)
    else:
        geog_block = _extract_wkt_block(wkt, "GEOGCS")
        if geog_block:
            name = _wkt_outer_name(geog_block)
            epsg = _wkt_outer_epsg(geog_block)
            horiz = CrsSpec(epsg, "geographic", name, "degree", None, None, False)

    vert: VertCrsSpec | None = None
    if vert_block:
        v_name = _wkt_outer_name(vert_block)
        v_epsg = _wkt_outer_epsg(vert_block)
        v_uname, v_scale, _ = _wkt_outer_unit(vert_block)
        dm = _WKT_DATUM_RE.search(vert_block)
        datum = dm.group(1).strip() if dm else ""
        vert = VertCrsSpec(v_epsg, v_name, datum, v_uname, v_scale)
    return horiz, vert


def _metre_unit_code() -> int | None:
    return next((code for code, (label, _) in LINEAR_UNITS.items() if label == "metre"), None)


def crs_from_verified(code: str, companion: CrsSpec | None = None) -> CrsSpec:
    """Resolve an authority string via VERIFIED_CRS_TABLE or a companion file WKT."""
    norm = code.strip().upper()
    m = _EPSG_CODE_RE.search(norm)
    epsg = safe_int(m.group(1)) if m else None
    key = f"EPSG:{epsg}" if epsg is not None else norm
    entry = VERIFIED_CRS_TABLE.get(key)
    if entry is not None:
        scale = entry.scale if entry.kind == "projected" else None
        area_ok = entry.kind == "projected" and scale is not None and scale > 0
        return CrsSpec(epsg, entry.kind, entry.name or key, entry.unit, scale,
                       _metre_unit_code() if entry.unit == "metre" else None, area_ok)
    if companion is not None and epsg is not None and companion.epsg == epsg:
        return companion
    return CrsSpec(epsg, "unknown", key, "", None, None, False)


def crs_from_geocrs(gc: GeoCrs, companion: CrsSpec | None = None) -> CrsSpec:
    """Convert a GeoTIFF/LAS GeoCrs into a resolved CrsSpec, consulting VERIFIED_CRS_TABLE and companion WKT."""
    if gc.epsg is not None:
        table_entry = VERIFIED_CRS_TABLE.get(f"EPSG:{gc.epsg}")
        if table_entry is not None:
            name = gc.citation or table_entry.name or f"EPSG:{gc.epsg}"
            scale = gc.unit_scale if gc.unit_scale is not None else (
                table_entry.scale if table_entry.kind == "projected" else None
            )
            u_code = gc.unit_code if gc.unit_code is not None else (
                _metre_unit_code() if table_entry.unit == "metre" else None
            )
            area_ok = table_entry.kind == "projected" and scale is not None and scale > 0
            return CrsSpec(gc.epsg, table_entry.kind, name, table_entry.unit, scale, u_code, area_ok)
        if companion is not None and companion.epsg == gc.epsg:
            return CrsSpec(
                gc.epsg,
                companion.kind,
                companion.name or gc.citation,
                companion.unit_name,
                companion.unit_scale,
                companion.unit_epsg,
                companion.area_ok,
            )
    u_name = LINEAR_UNITS[gc.unit_code][0] if gc.unit_code in LINEAR_UNITS else ""
    area_ok = gc.area_ok and gc.unit_scale is not None
    return CrsSpec(gc.epsg, gc.kind, gc.citation, u_name, gc.unit_scale, gc.unit_code, area_ok)


def _creation_date(year: int, day_of_year: int) -> date | None:
    if not (1970 <= year <= 2100 and 1 <= day_of_year <= 366):
        return None
    d = date(year, 1, 1) + timedelta(days=day_of_year - 1)
    return d if d.year == year else None


def _load_cloud(source: Source, path: Path, rsettings: ReaderSettings) -> CloudInfo:
    with byte_source(_make_input(path), rsettings, rsettings.max_raster_memory_bytes) as bs:
        cloud = open_las(bs, rsettings, path.name)
        vlrs = read_vlrs(bs, cloud.header, rsettings, path.name)
    wkt = ""
    for vlr in vlrs:
        if vlr.user_id == _LAS_WKT_USER_ID and vlr.record_id == _LAS_WKT_RECORD_ID and vlr.data:
            wkt = vlr.data.split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()
            break
    wkt_horiz, wkt_vert = parse_wkt_crs(wkt)
    horiz = wkt_horiz if wkt_horiz is not None else crs_from_geocrs(cloud.crs)
    created = _creation_date(cloud.header.creation_year, cloud.header.creation_day)
    return CloudInfo(source, path, cloud, wkt, horiz, wkt_vert, created)


def _role_hint(name: str, surface_tokens: Sequence[str], terrain_tokens: Sequence[str]) -> str:
    tokens = set(re.findall(r"[a-z0-9]+", Path(name).stem.lower()))
    surf = any(tok in tokens for tok in surface_tokens)
    terr = any(tok in tokens for tok in terrain_tokens)
    if surf and not terr:
        return "surface"
    if terr and not surf:
        return "terrain"
    return ""


def _grids_match(a: RasterLayer, b: RasterLayer) -> bool:
    """Two rasters may be subtracted only when width, height, affine transform, and CRS match identically."""
    if a.image.width != b.image.width or a.image.height != b.image.height:
        return False
    ta, tb = a.image.transform, b.image.transform
    if ta is None or tb is None:
        return False
    if not all(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)
               for x, y in ((ta.a, tb.a), (ta.b, tb.b), (ta.d, tb.d), (ta.e, tb.e), (ta.f, tb.f), (ta.h, tb.h))):
        return False
    if a.crs.kind != b.crs.kind:
        return False
    if a.crs.epsg is not None and b.crs.epsg is not None and a.crs.epsg != b.crs.epsg:
        return False
    if (a.crs.unit_scale is not None) != (b.crs.unit_scale is not None):
        return False
    if a.crs.unit_scale is not None and b.crs.unit_scale is not None:
        if not math.isclose(a.crs.unit_scale, b.crs.unit_scale, rel_tol=1e-9, abs_tol=1e-12):
            return False
    return True


def _sample_raster_mean(layer: RasterLayer, rsettings: ReaderSettings) -> float | None:
    """Decode only the first chunk of a raster to disambiguate upper vs lower elevation when filenames are opaque."""
    from genai_skopje.readers.geotiff import decode_chunk, nodata_filter
    if not layer.image.offsets:
        return None
    with byte_source(_make_input(layer.path), rsettings, rsettings.max_raster_memory_bytes) as bs:
        chunks = decode_chunk(bs, layer.image, 0)
    keep = nodata_filter(layer.image)
    vals = keep(chunks[0][5])
    return (sum(vals) / len(vals)) if vals else None


def _pair_rasters(layers: Sequence[RasterLayer], rsettings: ReaderSettings) -> RasterPair | None:
    """Find an aligned pair of single-band float rasters and assign upper (surface/max) vs lower (terrain/min)."""
    if len(layers) < 2:
        return None
    for i in range(len(layers)):
        for j in range(i + 1, len(layers)):
            a, b = layers[i], layers[j]
            if not _grids_match(a, b):
                continue
            if a.role_hint == "surface" and b.role_hint != "surface":
                upper, lower = a, b
            elif b.role_hint == "surface" and a.role_hint != "surface":
                upper, lower = b, a
            elif a.role_hint == "terrain" and b.role_hint != "terrain":
                upper, lower = b, a
            elif b.role_hint == "terrain" and a.role_hint != "terrain":
                upper, lower = a, b
            else:
                ma = _sample_raster_mean(a, rsettings)
                mb = _sample_raster_mean(b, rsettings)
                if ma is not None and mb is not None and mb > ma:
                    upper, lower = b, a
                else:
                    upper, lower = a, b
            assert upper.image.transform is not None
            return RasterPair(upper, lower, upper.crs, upper.image.transform, upper.image.width, upper.image.height)
    return None


def _ring_area(ring: Sequence[tuple[float, float]]) -> float:
    if len(ring) < 4:
        return 0.0
    total = 0.0
    for idx in range(len(ring) - 1):
        x1, y1 = ring[idx]
        x2, y2 = ring[idx + 1]
        total += x1 * y2 - x2 * y1
    return abs(total) * 0.5


def _parse_ring(raw: object) -> tuple[tuple[float, float], ...] | None:
    if not isinstance(raw, list) or len(raw) < 4:
        return None
    pts: list[tuple[float, float]] = []
    for pt in raw:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        x, y = pt[0], pt[1]
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return None
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            return None
        pts.append((fx, fy))
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    return tuple(pts)


def _parse_polygons(geom: object) -> tuple[tuple[tuple[tuple[float, float], ...], tuple[tuple[tuple[float, float], ...], ...]], ...] | None:
    if not isinstance(geom, dict):
        return None
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not isinstance(coords, list):
        return None
    raw_polys: list[object]
    if gtype == "Polygon":
        raw_polys = [coords]
    elif gtype == "MultiPolygon":
        raw_polys = coords
    else:
        return None
    out = []
    for poly in raw_polys:
        if not isinstance(poly, list) or not poly:
            return None
        ext = _parse_ring(poly[0])
        if ext is None:
            return None
        holes = []
        for raw_h in poly[1:]:
            h = _parse_ring(raw_h)
            if h is None:
                return None
            holes.append(h)
        out.append((ext, tuple(holes)))
    return tuple(out) if out else None


def _load_zones(
    source: Source,
    data: dict,
    companion_crs: CrsSpec | None,
    max_zones: int,
) -> tuple[ZoneFeature, ...] | None:
    if data.get("type") != "FeatureCollection":
        return None
    feats = data.get("features")
    if not isinstance(feats, list) or not feats:
        return None
    if len(feats) > max_zones:
        raise NotRecognized("too_many_zones")
    crs_spec = crs_from_verified("OGC:CRS84", companion_crs)
    raw_crs = data.get("crs")
    if isinstance(raw_crs, dict):
        props = raw_crs.get("properties")
        if isinstance(props, dict) and isinstance(props.get("name"), str):
            crs_spec = crs_from_verified(props["name"], companion_crs)
    zones: list[ZoneFeature] = []
    for idx, feat in enumerate(feats, start=1):
        if not isinstance(feat, dict) or feat.get("type") != "Feature":
            continue
        polys = _parse_polygons(feat.get("geometry"))
        if polys is None:
            continue
        props = feat.get("properties") if isinstance(feat.get("properties"), dict) else {}
        fid = str(feat.get("id", "")).strip()
        name = ""
        for nf in _NAME_FIELDS:
            val = props.get(nf)
            if isinstance(val, str) and val.strip():
                name = val.strip()
                break
        if not name:
            name = fid or f"Zone {idx}"
        scope = ""
        for sf in _SCOPE_FIELDS:
            val = props.get(sf)
            if isinstance(val, str) and val.strip():
                scope = val.strip()
                break
        if crs_spec.area_ok and crs_spec.unit_scale is not None:
            sq = crs_spec.unit_scale ** 2
            ext_sum = sum(_ring_area(ext) * sq for ext, _ in polys)
            h_areas = tuple(_ring_area(h) * sq for _, hs in polys for h in hs)
            g_area: float | None = max(0.0, ext_sum - sum(h_areas))
        else:
            g_area = None
            h_areas = ()
        zones.append(ZoneFeature(source, idx, fid, name, scope, polys, crs_spec, g_area, h_areas))
    return tuple(zones) if zones else None


def _load_costs(
    source: Source,
    path: Path,
    zones: Sequence[ZoneFeature],
    max_rows: int,
) -> tuple[CostEntry, ...]:
    raw = path.read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(raw)))
    if not rows:
        return ()
    if len(rows) > max_rows:
        raise NotRecognized("too_many_cost_rows")
    headers = [h for h in (rows[0].keys()) if h is not None]
    if len(headers) < 2:
        return ()
    zone_ids = {z.feature_id.lower(): z for z in zones if z.feature_id}
    zone_names = {z.name.lower(): z for z in zones if z.name}

    id_col = ""
    name_col = ""
    num_col = ""
    for col in headers:
        vals = [(r.get(col) or "").strip() for r in rows]
        non_empty = [v for v in vals if v]
        if not non_empty:
            continue
        if not id_col and zone_ids and sum(v.lower() in zone_ids for v in non_empty) >= max(1, len(non_empty) // 2):
            id_col = col
            continue
        if not name_col and zone_names and sum(v.lower() in zone_names for v in non_empty) >= max(1, len(non_empty) // 2):
            name_col = col
            continue
        if all(safe_decimal(v) is not None for v in non_empty):
            num_col = col
    if not num_col or (not id_col and not name_col):
        return ()
    entries: list[CostEntry] = []
    for row_idx, row in enumerate(rows, start=1):
        dec = safe_decimal(row.get(num_col) or "")
        if dec is None:
            continue
        fid = (row.get(id_col) or "").strip() if id_col else ""
        zname = (row.get(name_col) or "").strip() if name_col else ""
        matched = zone_ids.get(fid.lower()) or zone_names.get(zname.lower())
        if matched is not None:
            fid = fid or matched.feature_id
            zname = matched.name
        entries.append(CostEntry(source, row_idx, fid, zname, dec, num_col))
    return tuple(entries)


def _format_yyyymmdd(raw: str) -> str:
    s = raw.strip()
    m = _COMPACT_DATE_RE.fullmatch(s)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    m2 = _ISO_DATE_RE.search(s)
    return m2.group(0) if m2 else s


def _find_line(lines: Sequence[str], needle: str) -> int | None:
    low = needle.lower()
    for idx, line in enumerate(lines, start=1):
        if low in line.lower():
            return idx
    return None


def _xml_path_of(root: ET.Element, target: ET.Element) -> str:
    """Return slash-joined XML Pointer path matching readers/xml.py (`root/child/0/grandchild/0`)."""
    def _walk(node: ET.Element, prefix: list[str]) -> list[str] | None:
        if node is target:
            return prefix
        counts: dict[str, int] = {}
        for child in node:
            tag = child.tag.split("}", 1)[-1]
            idx = counts.get(tag, 0)
            counts[tag] = idx + 1
            found = _walk(child, [*prefix, tag, str(idx)])
            if found is not None:
                return found
        return None
    root_tag = root.tag.split("}", 1)[-1]
    found = _walk(root, [root_tag])
    return "/".join(found) if found else ""


def _parse_xml_metadata(source: Source, text: str, meta: dict) -> None:
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return
    beg_el = root.find(".//rngdates/begdate")
    if beg_el is None:
        beg_el = root.find(".//begdate")
    end_el = root.find(".//rngdates/enddate")
    if end_el is None:
        end_el = root.find(".//enddate")
    if beg_el is not None and end_el is not None and beg_el.text and end_el.text and not meta.get("acq_start"):
        meta["acq_start"] = _format_yyyymmdd(beg_el.text)
        meta["acq_end"] = _format_yyyymmdd(end_el.text)
        meta["acq_ref"] = (source.source_id, None, _xml_path_of(root, beg_el))
    pub_el = root.find(".//citeinfo/pubdate")
    if pub_el is None:
        pub_el = root.find(".//pubdate")
    if pub_el is not None and pub_el.text and not meta.get("xml_pub_date"):
        meta["xml_pub_date"] = _format_yyyymmdd(pub_el.text)
        meta["xml_pub_ref"] = (source.source_id, None, _xml_path_of(root, pub_el))
    plandu_el = root.find(".//plandu")
    altunits_el = root.find(".//altunits")
    altdatum_el = root.find(".//altdatum")
    if plandu_el is not None and plandu_el.text:
        meta["xml_horiz_units"] = plandu_el.text.strip()
        meta["xml_crs_ref"] = (source.source_id, None, _xml_path_of(root, plandu_el))
    if altunits_el is not None and altunits_el.text:
        meta["xml_vert_units"] = altunits_el.text.strip()
    if altdatum_el is not None and altdatum_el.text:
        meta["xml_vert_datum"] = altdatum_el.text.strip()
    cdefs: dict[int, str] = meta.setdefault("class_defs", {})
    for lc in root.findall(".//lasclass"):
        c_raw = (lc.findtext("clascode") or "").strip()
        c_item = (lc.findtext("clasitem") or "").strip()
        code = safe_int(c_raw)
        if code is not None and c_item:
            cdefs[code] = c_item


def _parse_json_metadata(source: Source, data: dict, meta: dict) -> None:
    # Support flat catalogue JSON (publicationDate) and CKAN-style {"result": {...}} JSON
    inner = data.get("result") if isinstance(data.get("result"), dict) else data
    prefix = ("result",) if inner is not data else ()

    pub = inner.get("publicationDate") or inner.get("publication_date")
    if isinstance(pub, str) and pub.strip():
        meta["pub_date"] = _format_yyyymmdd(pub)
        key = "publicationDate" if "publicationDate" in inner else "publication_date"
        meta["pub_ref"] = (source.source_id, None, "/".join((*prefix, key)))

    t_from = (
        inner.get("temporal_coverage-from")
        or inner.get("collection_start")
        or inner.get("start_date")
    )
    t_to = (
        inner.get("temporal_coverage-to")
        or inner.get("collection_end")
        or inner.get("end_date")
    )
    if isinstance(t_from, list) and t_from and isinstance(t_from[0], str):
        t_from = t_from[0]
    if isinstance(t_to, list) and t_to and isinstance(t_to[0], str):
        t_to = t_to[0]
    if isinstance(t_from, str) and isinstance(t_to, str) and t_from.strip() and t_to.strip():
        meta["acq_start"] = _format_yyyymmdd(t_from)
        meta["acq_end"] = _format_yyyymmdd(t_to)
        from_key = (
            "temporal_coverage-from" if "temporal_coverage-from" in inner
            else ("collection_start" if "collection_start" in inner else "start_date")
        )
        meta["acq_ref"] = (source.source_id, None, "/".join((*prefix, from_key)))

    notes = inner.get("notes") or inner.get("summary")
    notes_key = "notes" if "notes" in inner else "summary"
    if isinstance(notes, str) and notes.strip():
        meta["notes"] = notes.strip()
        meta["notes_ref"] = (source.source_id, None, "/".join((*prefix, notes_key)))
        if not meta.get("acq_text"):
            sm = _DATE_SPAN_RE.search(notes)
            if sm:
                meta["acq_text"] = f"{sm.group(1)} to {sm.group(2)}"
        pm = _NOMINAL_PPM_RE.search(notes)
        if pm:
            val = safe_float(pm.group(1))
            if val is not None:
                meta["nominal_ppm"] = val
                meta["nominal_ppm_ref"] = (source.source_id, None, "/".join((*prefix, notes_key)))


_ADMISSIBLE_RE = re.compile(
    r"(?<![0-9])(-?\d{1,12}(?:\.\d{1,6})?)[ \t]{0,4}(?:<=|≤)[ \t]{0,4}"
    r"[A-Za-z0-9_\- ]{1,24}[ \t]{0,4}(?:<=|≤)[ \t]{0,4}(-?\d{1,12}(?:\.\d{1,6})?)(?![0-9])"
)
_CLASS_LIST_RE = re.compile(r"\b(\d{1,3})[ \t]{1,4}([A-Za-z][A-Za-z \-]{2,36})(?:[;.]|$)")


def _parse_docs_conventions(
    docs: Sequence[DocLine],
) -> tuple[tuple[float, float] | None, tuple[str, int | None, str] | None, dict[int, str]]:
    adm_range: tuple[float, float] | None = None
    adm_ref: tuple[str, int | None, str] | None = None
    cdefs: dict[int, str] = {}
    for dl in docs:
        if len(dl.text) > _MAX_CONVENTION_LINE_CHARS:
            continue
        low = dl.text.lower()
        if adm_range is None and ("<=" in dl.text or "≤" in dl.text) and (
            "admissible" in low or "retain" in low or "filter" in low
        ):
            m = _ADMISSIBLE_RE.search(dl.text)
            if m:
                lo, hi = safe_float(m.group(1)), safe_float(m.group(2))
                if lo is not None and hi is not None and lo < hi:
                    adm_range = (lo, hi)
                    adm_ref = (dl.source.source_id, dl.line_no, "")
        if "classification" in low and ":" in dl.text:
            after = dl.text.split(":", 1)[1]
            for cm in _CLASS_LIST_RE.finditer(after):
                code = safe_int(cm.group(1))
                label = cm.group(2).strip()
                if code is not None and label and "http" not in label.lower():
                    cdefs.setdefault(code, label)
    return adm_range, adm_ref, cdefs


def load_packet(
    question: Question,
    sources: Mapping[str, Source],
    data_dir: Path,
    rsettings: ReaderSettings,
    asettings: AnsweringSettings,
) -> ElevationPacket:
    """Load the elevation sources referenced by `question.source_ids` under a single error boundary."""
    try:
        return _load_packet_inner(question, sources, data_dir, rsettings, asettings)
    except NotRecognized:
        raise
    except (KeyError, TypeError, *UNREADABLE_ERRORS) as exc:
        raise NotRecognized("unreadable_source") from exc


def _read_text_strict(path: Path, rsettings: ReaderSettings) -> str:
    """Decode text strictly using the configured reader encodings (e.g. utf-8-sig, then cp1252)."""
    raw = path.read_bytes()
    encodings = ("utf-8-sig", *(enc for enc in rsettings.text_encodings if enc.lower() != "utf-8"))
    last_err: UnicodeDecodeError | None = None
    for enc in encodings:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError as exc:
            last_err = exc
    raise last_err if last_err is not None else ValueError("unreadable text encoding")


def _load_packet_inner(
    question: Question,
    sources: Mapping[str, Source],
    data_dir: Path,
    rsettings: ReaderSettings,
    asettings: AnsweringSettings,
) -> ElevationPacket:
    own_ids = tuple(dict.fromkeys(question.source_ids))
    own_sources: dict[str, Source] = {}
    for sid in own_ids:
        if sid not in sources:
            raise NotRecognized("missing_source")
        own_sources[sid] = sources[sid]

    # Quick shape pre-check before opening any large file: must have a .las/.laz or at least two .tif/.tiff files.
    exts = [Path(src.file).suffix.lower() for src in own_sources.values()]
    has_las = any(e in _LAS_EXTS for e in exts)
    tif_count = sum(1 for e in exts if e in _TIF_EXTS)
    if not has_las and tif_count < 2:
        raise NotRecognized("no_elevation_sources")

    max_bytes = asettings.elevation_max_file_bytes
    max_doc_bytes = asettings.elevation_max_doc_bytes

    cloud: CloudInfo | None = None
    raster_candidates: list[tuple[Source, Path, RasterImage]] = []
    json_payloads: list[tuple[Source, Path, object]] = []
    csv_files: list[tuple[Source, Path]] = []
    docs: list[DocLine] = []
    meta_dict: dict = {}

    for src in own_sources.values():
        path = data_dir / src.file
        if not path.is_file():
            raise NotRecognized("missing_file")
        size = path.stat().st_size
        if size > max_bytes:
            raise NotRecognized("file_too_large")
        ext = path.suffix.lower()
        if ext in _LAS_EXTS:
            if cloud is None:
                cloud = _load_cloud(src, path, rsettings)
        elif ext in _TIF_EXTS:
            with byte_source(_make_input(path), rsettings, rsettings.max_raster_memory_bytes) as bs:
                img = open_raster(bs, rsettings, path.name)
            # Only single-band floating-point rasters are elevation surfaces.
            if img.bands == 1 and img.sample_format == "float":
                raster_candidates.append((src, path, img))
        elif ext in _GEOJSON_EXTS:
            if size > max_doc_bytes:
                continue
            parsed = json.loads(path.read_text(encoding="utf-8-sig"))
            json_payloads.append((src, path, parsed))
        elif ext in _CSV_EXTS:
            if size > max_doc_bytes:
                raise NotRecognized("file_too_large")
            csv_files.append((src, path))
        elif ext in _XML_EXTS:
            if size <= max_doc_bytes:
                _parse_xml_metadata(src, _read_text_strict(path, rsettings), meta_dict)
        elif ext in _DOC_EXTS:
            if size <= max_doc_bytes:
                for line_no, line in enumerate(_read_text_strict(path, rsettings).splitlines(), start=1):
                    s = line.strip()
                    if s:
                        docs.append(DocLine(src, line_no, s))

    companion_crs = cloud.horiz_crs if (cloud is not None and cloud.horiz_crs.kind != "unknown") else None
    rasters = tuple(
        RasterLayer(
            src,
            path,
            img,
            crs_from_geocrs(img.crs, companion_crs),
            _role_hint(src.original_file or path.name, asettings.elevation_surface_tokens,
                       asettings.elevation_terrain_tokens),
        )
        for src, path, img in raster_candidates
    )
    pair = _pair_rasters(rasters, rsettings)
    if cloud is None and pair is None:
        raise NotRecognized("no_elevation_sources")

    raster_crs = pair.crs if pair is not None else (rasters[0].crs if rasters else companion_crs)
    zones: tuple[ZoneFeature, ...] = ()
    zones_source: Source | None = None
    for src, _path, payload in json_payloads:
        if isinstance(payload, dict):
            if payload.get("type") == "FeatureCollection" and not zones:
                loaded = _load_zones(src, payload, raster_crs, asettings.elevation_max_zones)
                if loaded:
                    zones = loaded
                    zones_source = src
                    continue
            _parse_json_metadata(src, payload, meta_dict)

    costs: tuple[CostEntry, ...] = ()
    costs_source: Source | None = None
    for src, path in csv_files:
        if zones and not costs:
            loaded_costs = _load_costs(src, path, zones, asettings.elevation_max_cost_rows)
            if loaded_costs:
                costs = loaded_costs
                costs_source = src

    adm_range, adm_ref, guide_cdefs = _parse_docs_conventions(docs)
    metadata = SurveyMetadata(**meta_dict)
    return ElevationPacket(
        sources=own_sources,
        cloud=cloud,
        rasters=rasters,
        pair=pair,
        zones=zones,
        zones_source=zones_source,
        costs=costs,
        costs_source=costs_source,
        docs=tuple(docs),
        metadata=metadata,
        admissible_range=adm_range,
        admissible_ref=adm_ref,
        guide_class_defs=guide_cdefs,
    )
