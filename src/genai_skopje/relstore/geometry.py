"""Verified metric CRS lookup, Transverse Mercator inverse projection, 2D/3D geometry metrics, and safe rounding.

No EPSG code literals appear in Python: all verified codes come from `genai_skopje.sql.geometry.VERIFIED_CRS_TABLE`
and the package data file `projections.toml`.
"""

import math
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import cache
from importlib import resources

from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE

_EPSG_CODE_RE = re.compile(r"\bepsg\s*:{1,2}\s*(\d{4,6})\b", re.IGNORECASE)
_UTM_NAME_RE = re.compile(r"\bUTM\s+zone\s+(\d{1,2})([NS])\b", re.IGNORECASE)
_MAX_DECIMAL_MAGNITUDE = 1e15
_WGS84_A = 6378137.0
_WGS84_INV_F = 298.257223563
_UTM_K0 = 0.9996
_UTM_FE = 500000.0
_UTM_FN_SOUTH = 10000000.0


@dataclass(frozen=True)
class TmParams:
    """Parameters of a Transverse Mercator projected CRS (angles in degrees, linear units in metres)."""
    a: float
    inverse_flattening: float
    lat_origin: float
    lon_origin: float
    scale_factor: float
    false_easting: float
    false_northing: float


@dataclass(frozen=True)
class VerifiedMetricCrs:
    """A verified projected coordinate reference system in metres, with optional inverse TM parameters."""
    code: str
    name: str
    tm: TmParams | None = None


@cache
def load_provider_projections() -> Mapping[str, VerifiedMetricCrs]:
    """Loads provider-local Transverse Mercator projections from `projections.toml`."""
    raw = tomllib.loads(resources.files(__package__).joinpath("projections.toml").read_text(encoding="utf-8"))
    crs_table = raw.get("crs")
    if not isinstance(crs_table, dict):
        return {}
    out: dict[str, VerifiedMetricCrs] = {}
    for code, entry in crs_table.items():
        if not isinstance(entry, dict):
            continue
        if entry.get("kind") != "projected" or entry.get("unit") != "metre":
            continue
        name = str(entry.get("name", code)).strip() or code
        tm: TmParams | None = None
        if entry.get("method") == "transverse_mercator":
            tm = TmParams(
                a=float(entry["a"]),
                inverse_flattening=float(entry["inverse_flattening"]),
                lat_origin=float(entry["lat_origin"]),
                lon_origin=float(entry["lon_origin"]),
                scale_factor=float(entry["scale_factor"]),
                false_easting=float(entry["false_easting"]),
                false_northing=float(entry["false_northing"]),
            )
        out[code] = VerifiedMetricCrs(code=code, name=name, tm=tm)
    return out


def _utm_tm_params(name: str, utm_zone: int | None) -> TmParams | None:
    """Derives Transverse Mercator parameters for a verified UTM projected CRS from its official name/zone."""
    zone = utm_zone
    south = False
    match = _UTM_NAME_RE.search(name)
    if match is not None:
        zone = int(match.group(1))
        south = match.group(2).upper() == "S"
    if zone is None or not (1 <= zone <= 60):
        return None
    lon0 = float((zone - 1) * 6 - 180 + 3)
    return TmParams(
        a=_WGS84_A,
        inverse_flattening=_WGS84_INV_F,
        lat_origin=0.0,
        lon_origin=lon0,
        scale_factor=_UTM_K0,
        false_easting=_UTM_FE,
        false_northing=_UTM_FN_SOUTH if south else 0.0,
    )


def lookup_verified_crs(code: str) -> VerifiedMetricCrs | None:
    """Returns a verified projected metric CRS for `code` (e.g. 'EPSG:xxxx'), or None if unverified/non-projected."""
    norm = code.strip().upper()
    entry = VERIFIED_CRS_TABLE.get(norm)
    if entry is not None:
        if entry.kind != "projected" or entry.unit != "metre":
            return None
        prov = load_provider_projections().get(entry.canon)
        tm = prov.tm if prov is not None else _utm_tm_params(entry.name, entry.utm_zone)
        return VerifiedMetricCrs(code=entry.canon, name=entry.name, tm=tm)
    return load_provider_projections().get(norm)


def extract_epsg_codes(text: str) -> list[str]:
    """Extracts unique canonical EPSG codes (`EPSG:<digits>`) mentioned in `text`, in order of appearance."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _EPSG_CODE_RE.finditer(text):
        digits = match.group(1)
        if len(digits) > 7 or not digits.isascii() or not digits.isdecimal():
            continue
        code = f"EPSG:{int(digits)}"
        if code not in seen:
            seen.add(code)
            found.append(code)
    return found


def resolve_verified_crs(candidates: Sequence[str]) -> VerifiedMetricCrs | None:
    """Resolves a single unambiguous verified projected metric CRS from candidate texts/codes.

    Returns None when no code is found, multiple conflicting verified projected codes appear, or the declared
    code is not a verified projected metre CRS.
    """
    codes: list[str] = []
    seen: set[str] = set()
    for text in candidates:
        if not isinstance(text, str) or not text.strip():
            continue
        for code in extract_epsg_codes(text):
            if code not in seen:
                seen.add(code)
                codes.append(code)
    if not codes:
        return None
    verified: list[VerifiedMetricCrs] = []
    for code in codes:
        crs = lookup_verified_crs(code)
        if crs is not None:
            if all(v.code != crs.code for v in verified):
                verified.append(crs)
        else:
            # Explicit non-projected or unverified EPSG code (e.g. WGS84 lon/lat target mentioned in Context)
            # is ignored only if another verified projected code is present; if alone, return None.
            continue
    if len(verified) != 1:
        return None
    return verified[0]


def inverse_transverse_mercator(easting: float, northing: float, tm: TmParams) -> tuple[float, float] | None:
    """Inverse Transverse Mercator (Kruger 4th-order series) from projected (E, N) metres to (lon, lat) degrees."""
    if not (math.isfinite(easting) and math.isfinite(northing)):
        return None
    if tm.a <= 0.0 or tm.inverse_flattening <= 1.0 or tm.scale_factor <= 0.0:
        return None
    f = 1.0 / tm.inverse_flattening
    n = f / (2.0 - f)
    n2 = n * n
    n3 = n2 * n
    n4 = n2 * n2
    a_rect = (tm.a / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0)
    b1 = 0.5 * n - (2.0 / 3.0) * n2 + (37.0 / 96.0) * n3 - (1.0 / 360.0) * n4
    b2 = (1.0 / 48.0) * n2 + (1.0 / 15.0) * n3 - (437.0 / 1440.0) * n4
    b3 = (17.0 / 480.0) * n3 - (37.0 / 840.0) * n4
    b4 = (4397.0 / 161280.0) * n4
    d1 = 2.0 * n - (2.0 / 3.0) * n2 - 2.0 * n3 + (116.0 / 45.0) * n4
    d2 = (7.0 / 3.0) * n2 - (8.0 / 5.0) * n3 - (227.0 / 45.0) * n4
    d3 = (56.0 / 15.0) * n3 - (136.0 / 35.0) * n4
    d4 = (4279.0 / 630.0) * n4
    lat0_rad = math.radians(tm.lat_origin)
    m0 = 0.0
    if lat0_rad != 0.0:
        e2 = 2.0 * f - f * f
        m0 = tm.a * (
            (1.0 - e2 / 4.0 - 3.0 * e2 * e2 / 64.0 - 5.0 * e2 ** 3 / 256.0) * lat0_rad
            - (3.0 * e2 / 8.0 + 3.0 * e2 * e2 / 32.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(2.0 * lat0_rad)
            + (15.0 * e2 * e2 / 256.0 + 45.0 * e2 ** 3 / 1024.0) * math.sin(4.0 * lat0_rad)
            - (35.0 * e2 ** 3 / 3072.0) * math.sin(6.0 * lat0_rad)
        )
    xi = (northing - tm.false_northing + tm.scale_factor * m0) / (tm.scale_factor * a_rect)
    eta = (easting - tm.false_easting) / (tm.scale_factor * a_rect)
    if abs(xi) > 3.0 or abs(eta) > 3.0:
        return None
    xip = xi - (
        b1 * math.sin(2.0 * xi) * math.cosh(2.0 * eta)
        + b2 * math.sin(4.0 * xi) * math.cosh(4.0 * eta)
        + b3 * math.sin(6.0 * xi) * math.cosh(6.0 * eta)
        + b4 * math.sin(8.0 * xi) * math.cosh(8.0 * eta)
    )
    etap = eta - (
        b1 * math.cos(2.0 * xi) * math.sinh(2.0 * eta)
        + b2 * math.cos(4.0 * xi) * math.sinh(4.0 * eta)
        + b3 * math.cos(6.0 * xi) * math.sinh(6.0 * eta)
        + b4 * math.cos(8.0 * xi) * math.sinh(8.0 * eta)
    )
    sin_chi = max(-1.0, min(1.0, math.sin(xip) / math.cosh(etap)))
    chi = math.asin(sin_chi)
    lat = chi + (
        d1 * math.sin(2.0 * chi)
        + d2 * math.sin(4.0 * chi)
        + d3 * math.sin(6.0 * chi)
        + d4 * math.sin(8.0 * chi)
    )
    lon = math.radians(tm.lon_origin) + math.atan2(math.sinh(etap), math.cos(xip))
    lon_deg, lat_deg = math.degrees(lon), math.degrees(lat)
    if not (math.isfinite(lon_deg) and math.isfinite(lat_deg)):
        return None
    return lon_deg, lat_deg


def distance_2d(p1: tuple[float, float], p2: tuple[float, float]) -> float | None:
    """Euclidean 2D distance between two planar points in metres."""
    if not all(math.isfinite(v) for v in (*p1, *p2)):
        return None
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def bbox_area_m2(box: tuple[float, float, float, float]) -> float | None:
    """Rectangular envelope area in square metres for (min_x, min_y, max_x, max_y)."""
    if not all(math.isfinite(v) for v in box):
        return None
    dx = box[2] - box[0]
    dy = box[3] - box[1]
    if dx < 0.0 or dy < 0.0:
        return None
    return dx * dy


def ring_metrics_3d(coords: Sequence[tuple[float, float, float]]) -> tuple[float, float, float] | None:
    """Computes (area_3d_m2, area_2d_plan_m2, tilt_deg_above_horizontal) for a 3D planar ring via shifted Newell sum."""
    pts = list(coords)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    if len(pts) < 3:
        return None
    for x, y, z in pts:
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            return None
    x0, y0, z0 = pts[0]
    nx = ny = nz = 0.0
    n_pts = len(pts)
    for i in range(n_pts):
        ax, ay, az = pts[i][0] - x0, pts[i][1] - y0, pts[i][2] - z0
        bx, by, bz = pts[(i + 1) % n_pts][0] - x0, pts[(i + 1) % n_pts][1] - y0, pts[(i + 1) % n_pts][2] - z0
        nx += ay * bz - az * by
        ny += az * bx - ax * bz
        nz += ax * by - ay * bx
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    area_3d = 0.5 * norm
    area_2d = 0.5 * abs(nz)
    if norm <= 0.0:
        return 0.0, 0.0, 0.0
    cos_tilt = max(0.0, min(1.0, abs(nz) / norm))
    tilt_deg = math.degrees(math.acos(cos_tilt))
    return area_3d, area_2d, tilt_deg


def format_decimal(value: float, places: int) -> str | None:
    """Safe decimal formatting using ROUND_HALF_UP; returns None for non-finite or extreme magnitudes."""
    if not math.isfinite(value) or abs(value) > _MAX_DECIMAL_MAGNITUDE:
        return None
    if places < 0 or places > 10:
        return None
    try:
        dec = Decimal(f"{value:.12f}")
        quantum = Decimal(1) if places == 0 else Decimal(10) ** (-places)
        return str(dec.quantize(quantum, rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError):
        return None


def safe_int(text: str, *, max_digits: int = 18) -> int | None:
    """Parses a bounded ASCII decimal integer safely without risking int-str DoS."""
    cleaned = text.strip()
    if not cleaned:
        return None
    sign = 1
    if cleaned[0] in ("+", "-"):
        sign = -1 if cleaned[0] == "-" else 1
        cleaned = cleaned[1:]
    if not cleaned or len(cleaned) > max_digits or not (cleaned.isascii() and cleaned.isdecimal()):
        return None
    return sign * int(cleaned)


def safe_float(value: object, *, max_chars: int = 40) -> float | None:
    """Parses a finite numeric scalar (int, float, or short numeric string) safely; booleans return None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or len(cleaned) > max_chars:
            return None
        c0 = cleaned[0]
        if c0 not in "0123456789-+.":
            return None
        try:
            fval = float(cleaned)
        except ValueError:
            return None
        return fval if math.isfinite(fval) else None
    return None
