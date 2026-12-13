"""Dates and geometry operation executors (#688, 20.11.2026): days_between, years_between, area and length in metric
CRS (with documented reprojection from WGS84/OSGB36 or explicit refusal, never guessed). Standard library only.
"""

import math
import re
from collections.abc import Callable, Mapping
from datetime import date, time
from types import MappingProxyType

from genai_skopje.geo import line_length, osgb36_to_bng, polygon_area, utm_zone, wgs84_to_bng, wgs84_to_utm
from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE
from genai_skopje.tools.config import ToolSettings
from genai_skopje.tools.contract import (VALUE_MODES, Cited, Geometry, LookupResult, Operand, Operands,
                                         OperationExecutor, OperationResult, OperationStep, QuestionNumber, ToolError,
                                         Value, shared_subject)
from genai_skopje.tools.registry import ToolContext

_MONTHS: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_TIME_SUFFIX = r"(?:[T\s]+(?P<h>\d{1,2}):(?P<mi>\d{2})(?::(?P<s>\d{2})(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
_ISO_YMD = re.compile(rf"(?P<y>\d{{4}})(?P<sep>[-/])(?P<m>\d{{2}})(?P=sep)(?P<d>\d{{2}}){_TIME_SUFFIX}", re.ASCII)
_DMY_OR_MDY = re.compile(
    rf"(?P<p1>\d{{1,2}})(?P<sep>[/.\-])(?P<p2>\d{{1,2}})(?P=sep)(?P<y>\d{{4}})\.?(?:{_TIME_SUFFIX})", re.ASCII)
_D_MON_Y = re.compile(r"(?P<d>\d{1,2})[\s\-]+(?P<mon>[A-Za-z]+)[\s\-]+(?P<y>\d{4})", re.ASCII)
_MON_D_Y = re.compile(r"(?P<mon>[A-Za-z]+)\s+(?P<d>\d{1,2}),?\s+(?P<y>\d{4})", re.ASCII)

_EPSG_CODE = re.compile(
    r"(?:epsg:|urn:ogc:def:crs:epsg:[^:]*:|https?://www\.opengis\.net/def/crs/epsg/[^/]+/)(?P<code>\d+)",
    re.IGNORECASE | re.ASCII,
)
_CRS84 = re.compile(
    r"(?:ogc:crs84|crs84|urn:ogc:def:crs:ogc:[^:]*:crs84|https?://www\.opengis\.net/def/crs/ogc/[^/]+/crs84)",
    re.IGNORECASE,
)

_OSGB36_GEO_CRS = "EPSG:4277"

# Great Britain validity polygon (lon, lat in degrees) for OSGB36 / BNG: covers mainland England, Wales, Scotland and
# their islands (Scilly, Wight, Anglesey, Hebrides, Orkney, Shetland) while excluding Ireland, Northern Ireland and
# northern France, which project to WGS84/UTM instead (review 1, 20.11.2026).
_GB_POLYGON: tuple[tuple[float, float], ...] = (
    (-6.6, 49.8), (-5.2, 49.8), (-2.0, 50.2), (0.5, 50.5), (1.55, 51.05), (2.1, 51.6),
    (2.1, 53.0), (0.5, 55.5), (0.5, 61.0), (-2.5, 61.0), (-8.0, 58.6), (-8.8, 57.6),
    (-7.7, 56.8), (-7.2, 56.3), (-6.7, 55.55), (-6.0, 55.45), (-5.85, 55.25),
    (-5.3, 54.6), (-5.2, 53.0), (-5.6, 51.7),
)
_UTM_LAT_MIN, _UTM_LAT_MAX = -80.0, 84.0
_UTM_MAX_HALF_SPAN = 6.0

_AREA_DIVISORS: Mapping[str, float] = {"m2": 1.0, "ha": 10_000.0, "km2": 1_000_000.0}
_LENGTH_DIVISORS: Mapping[str, float] = {"m": 1.0, "km": 1_000.0}


def _valid_time(match: re.Match[str]) -> bool:
    hour = match.groupdict().get("h")
    if hour is None:
        return True
    minute = match.group("mi")
    second = match.group("s")
    try:
        time(int(hour), int(minute), 0 if second is None else int(second))
    except ValueError:
        return False
    return True


def _make_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(raw: str) -> date | None:
    """Parse a calendar date in the formats used by municipal sources, or None if invalid.

    Supported formats (ASCII digits only; datetimes take the local calendar date written in the string without
    converting any timezone offset):
    - ISO 8601 `YYYY-MM-DD` and `YYYY/MM/DD` (with optional time, fractional seconds, and `Z`/`±HH:MM` offset)
    - Numeric `DD/MM/YYYY`, `DD.MM.YYYY` (with optional trailing dot), `DD-MM-YYYY` (with optional time).
      Owner decision (20.11.2026): when both parts are <= 12 (e.g. `04/05/2024`), day-first is used; month-first is
      accepted only when unambiguous (second part > 12, e.g. `04/20/2024`).
    - Named English month `D Month YYYY`, `D-Mon-YYYY`, `Month D, YYYY` (locale-independent)
    """
    text = " ".join(raw.strip().split())
    if not text:
        return None
    iso = _ISO_YMD.fullmatch(text)
    if iso is not None:
        return _make_date(int(iso["y"]), int(iso["m"]), int(iso["d"])) if _valid_time(iso) else None
    num = _DMY_OR_MDY.fullmatch(text)
    if num is not None:
        if not _valid_time(num):
            return None
        p1, p2, year = int(num["p1"]), int(num["p2"]), int(num["y"])
        if 1 <= p2 <= 12:
            return _make_date(year, p2, p1)
        if p2 > 12 and 1 <= p1 <= 12:
            return _make_date(year, p1, p2)
        return None
    for pattern in (_D_MON_Y, _MON_D_Y):
        match = pattern.fullmatch(text)
        if match is not None:
            month = _MONTHS.get(match["mon"].casefold())
            if month is None:
                return None
            return _make_date(int(match["y"]), month, int(match["d"]))
    return None


def normalize_crs(crs: str) -> str:
    """Canonicalize an EPSG or OGC CRS84 identifier (short code, URN, or OGC HTTP(S) URI)."""
    text = crs.strip()
    if _CRS84.fullmatch(text):
        return "OGC:CRS84"
    match = _EPSG_CODE.fullmatch(text)
    if match is not None:
        return f"EPSG:{int(match['code'])}"
    return text


def _check_values_mode(values: str) -> None:
    if values not in VALUE_MODES:
        raise ValueError(f"Unknown values mode {values!r}; expected one of {', '.join(VALUE_MODES)}.")


def _merge_cites(*groups: tuple[Cited, ...]) -> tuple[Cited, ...]:
    return tuple(dict.fromkeys(cited for group in groups for cited in group))


def _read_date_value(item: Value) -> tuple[date, tuple[Cited, ...]] | ToolError:
    # Owner decision (20.11.2026): dates never depend on stored/shown mode; read from `stored` when it is a date
    # string, otherwise fall back to `shown` (e.g. xlsx date cells where `stored` is a serial float and `shown` is ISO).
    if item.kind not in ("date", "text"):
        return ToolError("bad_date", 0, "args", item.shown)
    if isinstance(item.stored, str):
        parsed = parse_date(item.stored)
        if parsed is not None:
            return parsed, (item.cited,)
    parsed = parse_date(item.shown)
    if parsed is not None:
        return parsed, (item.cited,)
    raw = item.stored if isinstance(item.stored, str) and item.stored.strip() else item.shown
    return ToolError("bad_date", 0, "args", raw)


def _read_date_operand(operand: Operand) -> tuple[date, tuple[Cited, ...]] | ToolError:
    if isinstance(operand, QuestionNumber):
        return ToolError("bad_date", 0, "args", operand.text)
    if isinstance(operand, OperationResult):
        return ToolError("bad_date", 0, "args", str(operand.value))
    if operand.series is not None or len(operand.values) != 1:
        return ToolError("wrong_operands", 0, "args")
    return _read_date_value(operand.values[0])


def _anniversary(start: date, years: int) -> date:
    target_year = start.year + years
    try:
        return date(target_year, start.month, start.day)
    except ValueError:
        # 29 February in a non-leap year maps to 28 February so each calendar year is monotonic.
        return date(target_year, 2, 28)


def _years_between(start: date, end: date) -> float:
    years = end.year - start.year
    if _anniversary(start, years) > end:
        years -= 1
    prev = _anniversary(start, years)
    nxt = _anniversary(start, years + 1)
    return years + (end - prev).days / (nxt - prev).days


def _date_executor(name: str, compute: Callable[[date, date], int | float], unit: str) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        _check_values_mode(values)
        if len(operands) != 2:
            return ToolError("wrong_operands", 0, "args")
        first = _read_date_operand(operands[0])
        if isinstance(first, ToolError):
            return first
        second = _read_date_operand(operands[1])
        if isinstance(second, ToolError):
            return second
        start, cites_start = first
        end, cites_end = second
        if end < start:
            return ToolError("bad_date", 0, "args", f"{start.isoformat()} > {end.isoformat()}")
        return OperationResult(step.id, name, compute(start, end), "number", unit,
                               _merge_cites(cites_start, cites_end), shared_subject(operands))

    return execute


def _extract_2d_sequence(positions: tuple, limit: int, count: int) -> tuple[list[tuple[float, float]], int] | ToolError:
    new_count = count + len(positions)
    if new_count > limit:
        return ToolError("over_limit", 0, "args", str(new_count))
    points: list[tuple[float, float]] = []
    for pos in positions:
        if len(pos) < 2:
            return ToolError("malformed", 0, "args")
        x, y = float(pos[0]), float(pos[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return ToolError("malformed", 0, "args")
        points.append((x, y))
    return points, new_count


def _extract_polygon_rings(polygon: tuple, limit: int,
                           count: int) -> tuple[list[list[tuple[float, float]]], int] | ToolError:
    rings: list[list[tuple[float, float]]] = []
    for ring in polygon:
        extracted = _extract_2d_sequence(ring, limit, count)
        if isinstance(extracted, ToolError):
            return extracted
        pts, count = extracted
        rings.append(pts)
    return rings, count


def _point_in_polygon(x: float, y: float, poly: tuple[tuple[float, float], ...]) -> bool:
    inside = False
    x1, y1 = poly[-1]
    for x2, y2 in poly:
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _projector(crs: str,
               points: list[tuple[float, float]]) -> Callable[[float, float], tuple[float, float]] | ToolError:
    canonical = normalize_crs(crs)
    entry = VERIFIED_CRS_TABLE.get(canonical)
    if entry is None:
        return ToolError("unsupported_crs", 0, "args", crs)
    if entry.kind == "projected":
        return lambda x, y: (x, y)
    if entry.kind != "geographic":
        return ToolError("unsupported_crs", 0, "args", crs)
    lons = [x for x, _ in points]
    lats = [y for _, y in points]
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    if min_lon < -180.0 or max_lon > 180.0 or min_lat < -90.0 or max_lat > 90.0:
        return ToolError("malformed", 0, "args")
    in_gb = all(_point_in_polygon(x, y, _GB_POLYGON) for x, y in points)
    if entry.canon == _OSGB36_GEO_CRS:
        return osgb36_to_bng if in_gb else ToolError("unsupported_crs", 0, "args", crs)
    if not entry.geodesic_ok:
        return ToolError("unsupported_crs", 0, "args", crs)
    if in_gb:
        return wgs84_to_bng
    if min_lat < _UTM_LAT_MIN or max_lat > _UTM_LAT_MAX:
        return ToolError("unsupported_crs", 0, "args", crs)
    mid_lon = (min_lon + max_lon) / 2.0
    zone = utm_zone(mid_lon)
    lon0 = (zone - 1) * 6.0 - 180.0 + 3.0
    if max(abs(lon - lon0) for lon in (min_lon, max_lon)) > _UTM_MAX_HALF_SPAN:
        return ToolError("unsupported_crs", 0, "args", crs)
    northern = (min_lat + max_lat) / 2.0 >= 0.0
    return lambda lon, lat: wgs84_to_utm(lon, lat, zone, northern=northern)


def _measure_area(geom: Geometry, limit: int, count: int) -> tuple[float, int] | ToolError:
    if geom.kind not in ("Polygon", "MultiPolygon"):
        return ToolError("wrong_operands", 0, "args", geom.kind)
    raw_polygons = (geom.coordinates,) if geom.kind == "Polygon" else geom.coordinates
    polygons: list[list[list[tuple[float, float]]]] = []
    all_points: list[tuple[float, float]] = []
    for raw_poly in raw_polygons:
        extracted = _extract_polygon_rings(raw_poly, limit, count)
        if isinstance(extracted, ToolError):
            return extracted
        rings, count = extracted
        polygons.append(rings)
        for ring in rings:
            all_points.extend(ring)
    proj = _projector(geom.crs, all_points)
    if isinstance(proj, ToolError):
        return proj
    areas: list[float] = []
    for rings in polygons:
        projected_rings = [[proj(x, y) for x, y in ring] for ring in rings]
        try:
            poly_area = polygon_area(projected_rings)
        except ValueError:
            return ToolError("malformed", 0, "args")
        if poly_area < 0.0:
            return ToolError("malformed", 0, "args")
        areas.append(poly_area)
    return math.fsum(areas), count


def _measure_length(geom: Geometry, limit: int, count: int) -> tuple[float, int] | ToolError:
    if geom.kind not in ("LineString", "MultiLineString"):
        return ToolError("wrong_operands", 0, "args", geom.kind)
    raw_lines = (geom.coordinates,) if geom.kind == "LineString" else geom.coordinates
    lines: list[list[tuple[float, float]]] = []
    all_points: list[tuple[float, float]] = []
    for raw_line in raw_lines:
        extracted = _extract_2d_sequence(raw_line, limit, count)
        if isinstance(extracted, ToolError):
            return extracted
        pts, count = extracted
        lines.append(pts)
        all_points.extend(pts)
    proj = _projector(geom.crs, all_points)
    if isinstance(proj, ToolError):
        return proj
    lengths: list[float] = []
    for pts in lines:
        projected = [proj(x, y) for x, y in pts]
        try:
            lengths.append(line_length(projected))
        except ValueError:
            return ToolError("malformed", 0, "args")
    return math.fsum(lengths), count


def _collect_geometries(operands: Operands, values: str,
                        max_items: int) -> tuple[list[Geometry], tuple[Cited, ...]] | ToolError:
    _check_values_mode(values)
    if len(operands) != 1 or not isinstance(operands[0], LookupResult):
        return ToolError("wrong_operands", 0, "args")
    only = operands[0]
    if only.series is not None:
        if len(only.series.values) > max_items:
            return ToolError("over_limit", 0, "args", str(len(only.series.values)))
        geoms: list[Geometry] = []
        for item in only.series.values:
            if item is None:
                continue
            if not isinstance(item, Geometry):
                return ToolError("wrong_operands", 0, "args")
            geoms.append(item)
        if not geoms:
            return ToolError("empty", 0, "args")
        return geoms, (only.series.cited,)
    if len(only.values) != 1 or only.values[0].kind != "geometry" or only.values[0].geometry is None:
        return ToolError("wrong_operands", 0, "args")
    return [only.values[0].geometry], (only.values[0].cited,)


def _geometry_executor(name: str, measure: Callable[[Geometry, int, int], tuple[float, int] | ToolError],
                       divisors: Mapping[str, float], settings: ToolSettings) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        collected = _collect_geometries(operands, values, settings.geometry_max_items)
        if isinstance(collected, ToolError):
            return collected
        geoms, cites = collected
        total_parts: list[float] = []
        vertex_count = 0
        for geom in geoms:
            measured = measure(geom, settings.geometry_max_vertices, vertex_count)
            if isinstance(measured, ToolError):
                return measured
            part, vertex_count = measured
            total_parts.append(part)
        unit = step.unit
        assert unit is not None and unit in divisors
        value = math.fsum(total_parts) / divisors[unit]
        return OperationResult(step.id, name, value, "number", unit, cites, shared_subject(operands))

    return execute


def geometry_executors(settings: ToolSettings) -> dict[str, OperationExecutor]:
    """Build the 4 dates and geometry operation executors configured by `settings`."""
    return {
        "days_between": _date_executor("days_between", lambda start, end: (end - start).days, "days"),
        "years_between": _date_executor("years_between", _years_between, "years"),
        "area": _geometry_executor("area", _measure_area, _AREA_DIVISORS, settings),
        "length": _geometry_executor("length", _measure_length, _LENGTH_DIVISORS, settings),
    }


def make_executors(context: ToolContext) -> Mapping[str, OperationExecutor]:
    """Factory for genai_skopje.tools.registry.load_toolset: builds the 4 dates and geometry executors."""
    return MappingProxyType(geometry_executors(context.tool_settings))
