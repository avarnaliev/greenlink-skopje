"""Plain geometry for the GeoJSON-catalogue family: LV95 projection, areas, validity, distances."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Callable, Iterable, Mapping
from importlib import resources
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar

from genai_skopje.sql import geometry as sql_geometry
from genai_skopje.sql.geometry import VerifiedCrs

K = TypeVar("K")

_EXPECTED_UNIT_FOR_KIND: dict[str, str] = {
    "geographic": "degree",
    "projected": "metre",
    "web_mercator": "metre",
    "world_mercator": "metre",
}


def load_family_crs_table(path: Path | None = None) -> Mapping[str, VerifiedCrs]:
    """Load and validate the family-local CRS table without duplicating any entry from the shared table."""
    target = resources.files(__package__).joinpath("epsg_crs_geocat.toml") if path is None else path
    if not target.is_file():
        raise FileNotFoundError(f"Missing family CRS table: {target}")
    try:
        doc = tomllib.loads(target.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Malformed family CRS table TOML: {exc}") from exc
    crs_tbl = doc.get("crs")
    if not isinstance(crs_tbl, dict) or not crs_tbl:
        raise ValueError("Family CRS table must contain a non-empty [crs] table")
    out: dict[str, VerifiedCrs] = {}
    for code, entry in crs_tbl.items():
        if code in sql_geometry.VERIFIED_CRS_TABLE:
            raise ValueError(f"CRS {code} already exists in the shared table and must not be duplicated")
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid CRS entry for {code}: expected table")
        kind, unit, name = entry.get("kind"), entry.get("unit"), entry.get("name")
        if kind not in _EXPECTED_UNIT_FOR_KIND:
            raise ValueError(f"Invalid kind {kind!r} for {code}")
        if unit != _EXPECTED_UNIT_FOR_KIND[kind]:
            raise ValueError(f"CRS {code} unit/kind mismatch: {kind!r} requires {_EXPECTED_UNIT_FOR_KIND[kind]!r}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing official name for {code}")
        raw_canon = entry.get("canon", code)
        if not isinstance(raw_canon, str) or not raw_canon.strip():
            raise ValueError(f"Invalid canon target {raw_canon!r} for {code}")
        canon = raw_canon.strip()
        geodesic_ok = entry.get("geodesic_ok", kind == "geographic")
        if not isinstance(geodesic_ok, bool) or (kind != "geographic" and geodesic_ok):
            raise ValueError(f"CRS {code}: invalid geodesic_ok {geodesic_ok!r}")
        utm_zone = entry.get("utm_zone")
        if utm_zone is not None and (
            isinstance(utm_zone, bool) or not isinstance(utm_zone, int) or not (1 <= utm_zone <= 60) or kind != "projected"
        ):
            raise ValueError(f"CRS {code}: invalid utm_zone {utm_zone!r}")
        out[code] = VerifiedCrs(
            code=code, kind=kind, unit=unit, canon=canon, scale=1.0,
            geodesic_ok=geodesic_ok, name=name.strip(), utm_zone=utm_zone,
        )
    merged = {**sql_geometry.VERIFIED_CRS_TABLE, **out}
    for code, vcrs in out.items():
        target_crs = merged.get(vcrs.canon)
        if target_crs is None or target_crs.canon != target_crs.code or target_crs.kind != vcrs.kind:
            raise ValueError(f"CRS {code}: invalid canon target {vcrs.canon!r}")
    return MappingProxyType(out)


# Verified table of the family: the shared table merged with the family-local entries (never written back).
FAMILY_CRS_TABLE: Mapping[str, VerifiedCrs] = load_family_crs_table()
CRS_TABLE: Mapping[str, VerifiedCrs] = MappingProxyType({**sql_geometry.VERIFIED_CRS_TABLE, **FAMILY_CRS_TABLE})

# --- WGS84 lon/lat -> LV95 (rigorous, as PROJ: somerc + Bessel + towgs84) ---

_WGS_A = 6378137.0
_WGS_F = 1 / 298.257223563
_BESSEL_A = 6377397.155
_BESSEL_F = 1 / 299.1528128
_TOWGS84 = (674.374, 15.056, 405.346)
_LAT0 = math.radians(46.9524055555556)
_LON0 = math.radians(7.43958333333333)
_X0, _Y0 = 2600000.0, 1200000.0


def _e2(f: float) -> float:
    return 2 * f - f * f


_E2_BESSEL = _e2(_BESSEL_F)
_E_BESSEL = math.sqrt(_E2_BESSEL)
_SIN0 = math.sin(_LAT0)
_R = _BESSEL_A * math.sqrt(1 - _E2_BESSEL) / (1 - _E2_BESSEL * _SIN0**2)
_ALPHA = math.sqrt(1 + _E2_BESSEL / (1 - _E2_BESSEL) * math.cos(_LAT0) ** 4)
_B0 = math.asin(_SIN0 / _ALPHA)


def _isometric(phi: float) -> float:
    s = math.sin(phi)
    return math.log(math.tan(math.pi / 4 + phi / 2)) - _E_BESSEL / 2 * math.log(
        (1 + _E_BESSEL * s) / (1 - _E_BESSEL * s)
    )


_K = math.log(math.tan(math.pi / 4 + _B0 / 2)) - _ALPHA * _isometric(_LAT0)


def to_lv95(lon: float, lat: float) -> tuple[float, float]:
    """WGS84 lon/lat in degrees to LV95 (E, N) in metres."""
    phi, lam = math.radians(lat), math.radians(lon)
    e2 = _e2(_WGS_F)
    s = math.sin(phi)
    n = _WGS_A / math.sqrt(1 - e2 * s * s)
    x = n * math.cos(phi) * math.cos(lam) - _TOWGS84[0]
    y = n * math.cos(phi) * math.sin(lam) - _TOWGS84[1]
    z = n * (1 - e2) * s - _TOWGS84[2]
    # ECEF to geodetic on Bessel (h iterated out)
    lam_b = math.atan2(y, x)
    p = math.hypot(x, y)
    phi_b = math.atan2(z, p * (1 - _E2_BESSEL))
    for _ in range(10):
        sb = math.sin(phi_b)
        nb = _BESSEL_A / math.sqrt(1 - _E2_BESSEL * sb * sb)
        new = math.atan2(z + _E2_BESSEL * nb * sb, p)
        done = abs(new - phi_b) < 1e-14
        phi_b = new
        if done:
            break
    # Oblique Mercator on the sphere of the Gaussian conformal latitude
    big_s = _ALPHA * _isometric(phi_b) + _K
    b = 2 * (math.atan(math.exp(big_s)) - math.pi / 4)
    ell = _ALPHA * (lam_b - _LON0)
    l_hat = math.atan2(
        math.sin(ell), math.sin(_B0) * math.tan(b) + math.cos(_B0) * math.cos(ell)
    )
    b_hat = math.asin(math.cos(_B0) * math.sin(b) - math.sin(_B0) * math.cos(b) * math.cos(ell))
    east = _R * l_hat
    north = _R / 2 * math.log((1 + math.sin(b_hat)) / (1 - math.sin(b_hat)))
    return (_X0 + east, _Y0 + north)


# Implementations are chosen by the official name of the verified table entry, never by a code.
_IMPLEMENTATIONS: dict[str, Callable[[float, float], tuple[float, float]]] = {
    "CH1903+ / LV95".casefold(): to_lv95,
}

_EPSG = re.compile(r"EPSG\s*[:\s]\s*(\d+)", re.IGNORECASE)
_MAX_CRS_DIGITS = 10


def _verified(code: str) -> VerifiedCrs | None:
    if not code or len(code) > _MAX_CRS_DIGITS or not code.isdecimal():
        return None
    entry = CRS_TABLE.get(f"EPSG:{int(code)}")
    return CRS_TABLE.get(entry.canon, entry) if entry is not None else None


def projector(text: str) -> Callable[[float, float], tuple[float, float]] | None:
    """The projection of the one verified projected metre CRS the text names, else None.

    Codes are read with a pattern and looked up in the verified table. A code missing from the table, a text that
    names two different projected CRSs, or a CRS without an implementation gives None. Verified non-projected
    codes (the data's own lon/lat) are ignored.
    """
    found: dict[str, VerifiedCrs] = {}
    for m in _EPSG.finditer(text or ""):
        entry = _verified(m.group(1))
        if entry is None:
            return None
        if entry.kind == "projected" and entry.unit == "metre":
            found[entry.canon] = entry
    if len(found) != 1:
        return None
    return _IMPLEMENTATIONS.get(next(iter(found.values())).name.strip().casefold())


def layers_crs_ok(collections_crs: Iterable[str | None],
                  extents: Iterable[tuple[float, float, float, float] | None] | None = None) -> bool:
    """True when every layer is lon/lat degrees: no declared CRS, or a verified geographic one equal to EPSG:4326, and
    (when the extents (min lon, min lat, max lon, max lat) of the layers are given) every coordinate within
    |lon| <= 180 and |lat| <= 90: a layer with no declared CRS whose numbers lie outside is not lon/lat."""
    for box in extents or ():
        if box is not None and (max(abs(box[0]), abs(box[2])) > 180 or max(abs(box[1]), abs(box[3])) > 90):
            return False
    wgs = CRS_TABLE.get("OGC:CRS84")
    for declared in collections_crs:
        if declared is None:
            continue
        text = declared.strip()
        entry = CRS_TABLE.get(text.upper()) if text.upper().startswith("OGC:") else None
        if entry is None:
            m = re.fullmatch(r"(?:urn:ogc:def:crs:)?EPSG:(?:[^:]*:)?(\d+)", text, re.IGNORECASE)
            entry = _verified(m.group(1)) if m else None
        if entry is None or entry.kind != "geographic" or entry.unit != "degree" or wgs is None:
            return False
        if entry.canon != wgs.canon:
            return False
    return True


# --- polygons ---


def in_float_range(value: int | float) -> bool:
    """True for a finite float and for an int that a float can hold (a huge int is not a usable number)."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_num(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and in_float_range(value)


def _is_pos(value: object) -> bool:
    return isinstance(value, (list, tuple)) and len(value) >= 2 and _is_num(value[0]) and _is_num(value[1])


def rings_of(geometry: dict | None) -> list[list[list[tuple]]]:
    """Polygons of a GeoJSON Polygon/MultiPolygon: polygons, each a list of rings of tuples; [] if malformed."""
    if not isinstance(geometry, dict):
        return []
    kind = geometry.get("type")
    coords = geometry.get("coordinates")
    if not isinstance(coords, (list, tuple)):
        return []
    if kind == "Polygon":
        polys = [coords]
    elif kind == "MultiPolygon":
        polys = coords
    else:
        return []
    out: list[list[list[tuple]]] = []
    for poly in polys:
        if not isinstance(poly, (list, tuple)):
            return []
        rings: list[list[tuple]] = []
        for ring in poly:
            if not isinstance(ring, (list, tuple)):
                return []
            pts: list[tuple] = []
            for c in ring:
                if not _is_pos(c):
                    return []
                pts.append(tuple(float(v) for v in c if _is_num(v)))
            rings.append(pts)
        out.append(rings)
    return out


def _xy(ring: list[tuple], project: Callable) -> list[tuple[float, float]]:
    return [tuple(project(c[0], c[1])) for c in ring]


def _ring_area(pts: list[tuple[float, float]]) -> float:
    if not pts:
        return 0.0
    x0, y0 = pts[0]
    total = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i][0] - x0, pts[i][1] - y0
        x2, y2 = pts[(i + 1) % n][0] - x0, pts[(i + 1) % n][1] - y0
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def planar_area(geometry: dict | None, project: Callable) -> float:
    """Area in square metres of a (Multi)Polygon after projecting every vertex."""
    total = 0.0
    for poly in rings_of(geometry):
        if not poly:
            continue
        rings = [_ring_area(_xy(r, project)) for r in poly]
        total += rings[0] - sum(rings[1:])
    return total


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _on_segment(a, b, p) -> bool:
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def _sign(v: float) -> int:
    return (v > 0) - (v < 0)


def _touch_or_cross(p1, p2, p3, p4) -> bool:
    d1, d2 = _sign(_cross(p3, p4, p1)), _sign(_cross(p3, p4, p2))
    d3, d4 = _sign(_cross(p1, p2, p3)), _sign(_cross(p1, p2, p4))
    if d1 * d2 < 0 and d3 * d4 < 0:
        return True
    return (
        (d1 == 0 and _on_segment(p3, p4, p1))
        or (d2 == 0 and _on_segment(p3, p4, p2))
        or (d3 == 0 and _on_segment(p1, p2, p3))
        or (d4 == 0 and _on_segment(p1, p2, p4))
    )


def _proper_cross(p1, p2, p3, p4) -> bool:
    d1, d2 = _sign(_cross(p3, p4, p1)), _sign(_cross(p3, p4, p2))
    d3, d4 = _sign(_cross(p1, p2, p3)), _sign(_cross(p1, p2, p4))
    return d1 * d2 < 0 and d3 * d4 < 0


def _locate(pt, cycle: list[tuple[float, float]]) -> int:
    """1 inside, 0 on the boundary, -1 outside a ring given as a cycle of vertices."""
    x, y = pt
    inside = False
    n = len(cycle)
    for i in range(n):
        a, b = cycle[i], cycle[(i + 1) % n]
        if _cross(a, b, pt) == 0 and _on_segment(a, b, pt):
            return 0
        if (a[1] > y) != (b[1] > y):
            xi = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if xi > x:
                inside = not inside
    return 1 if inside else -1


def _self_intersection(cycle: list[tuple[float, float]]) -> tuple[int, int] | None:
    """First pair of non-adjacent segments that cross or touch (or adjacent ones that fold back)."""
    n = len(cycle)
    segs = []
    for i in range(n):
        a, b = cycle[i], cycle[(i + 1) % n]
        segs.append((min(a[0], b[0]), max(a[0], b[0]), i, a, b))
    # adjacent segments folding back on each other (spike)
    for i in range(n):
        a, b, c = cycle[i], cycle[(i + 1) % n], cycle[(i + 2) % n]
        if _cross(a, b, c) == 0 and (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) < 0:
            return (i, (i + 1) % n)
    segs.sort()
    for ia in range(len(segs)):
        minx, maxx, ka, a1, a2 = segs[ia]
        for ib in range(ia + 1, len(segs)):
            minx_b, _, kb, b1, b2 = segs[ib]
            if minx_b > maxx:
                break
            if (kb - ka) % n in (1, n - 1):
                continue
            if _touch_or_cross(a1, a2, b1, b2):
                return (min(ka, kb), max(ka, kb))
    return None


def _clean(ring: list[tuple], project: Callable) -> tuple[list[int], list[tuple[float, float]]]:
    idx: list[int] = []
    pts: list[tuple[float, float]] = []
    for i, p in enumerate(_xy(ring, project)):
        if not pts or p != pts[-1]:
            idx.append(i)
            pts.append(p)
    return idx, pts


def _bbox(cycle):
    xs = [p[0] for p in cycle]
    ys = [p[1] for p in cycle]
    return min(xs), min(ys), max(xs), max(ys)


def _shells_overlap(sa, ha, sb, hb) -> bool:
    """Approximate: interiors of two polygons overlap (edge crossing or a vertex inside)."""
    ba, bb = _bbox(sa), _bbox(sb)
    if ba[0] > bb[2] or bb[0] > ba[2] or ba[1] > bb[3] or bb[1] > ba[3]:
        return False
    for i in range(len(sa)):
        for j in range(len(sb)):
            if _proper_cross(sa[i], sa[(i + 1) % len(sa)], sb[j], sb[(j + 1) % len(sb)]):
                return True

    def inside(pt, shell, holes):
        return _locate(pt, shell) == 1 and all(_locate(pt, h) == -1 for h in holes if len(h) >= 3)

    if any(inside(p, sb, hb) for p in sa) or any(inside(p, sa, ha) for p in sb):
        return True
    # identical shells: a midpoint of an edge is inside the other
    mids_a = [((sa[i][0] + sa[(i + 1) % len(sa)][0]) / 2, (sa[i][1] + sa[(i + 1) % len(sa)][1]) / 2)
              for i in range(len(sa))]
    return any(inside(m, sb, hb) for m in mids_a) and any(
        inside(((sb[i][0] + sb[(i + 1) % len(sb)][0]) / 2, (sb[i][1] + sb[(i + 1) % len(sb)][1]) / 2), sa, ha)
        for i in range(len(sb))
    )


def polygon_problems(geometry: dict | None, project: Callable) -> list[str]:
    """OGC-validity problems of a (Multi)Polygon, as short reasons with indexes."""
    problems: list[str] = []
    shells: list[tuple[int, list, list[list]]] = []
    for pi, poly in enumerate(rings_of(geometry)):
        cycles: list[list | None] = []
        for ri, ring in enumerate(poly):
            tag = f"polygon {pi} ring {ri}"
            if len(ring) < 4:
                problems.append(f"{tag}: fewer than 4 points")
            xy = _xy(ring, project)
            closed = bool(xy) and xy[0] == xy[-1]
            if len(ring) >= 1 and not closed:
                problems.append(f"{tag}: ring is not closed")
            idx, pts = _clean(ring, project)
            if len(set(pts)) < 3:
                problems.append(f"{tag}: fewer than 3 distinct points")
                cycles.append(None)
                continue
            cycle = pts[:-1] if closed and len(pts) > 1 else pts
            cyc_idx = idx[: len(cycle)]
            hit = _self_intersection(cycle)
            if hit is not None:
                a, b = hit
                problems.append(
                    f"{tag}: self-intersection between segments at vertices {cyc_idx[a]} and {cyc_idx[b]}"
                )
            cycles.append(cycle)
        shell = cycles[0] if cycles else None
        if shell is None:
            continue
        for ri in range(1, len(cycles)):
            hole = cycles[ri]
            if hole is None:
                continue
            tag = f"polygon {pi} ring {ri}"
            outside = any(_locate(p, shell) == -1 for p in hole)
            crossing = not outside and any(
                _proper_cross(hole[i], hole[(i + 1) % len(hole)], shell[j], shell[(j + 1) % len(shell)])
                for i in range(len(hole))
                for j in range(len(shell))
            )
            if outside or crossing:
                problems.append(f"{tag}: hole lies outside its shell")
        shells.append((pi, shell, [c for c in cycles[1:] if c is not None]))
    for i in range(len(shells)):
        for j in range(i + 1, len(shells)):
            if _shells_overlap(shells[i][1], shells[i][2], shells[j][1], shells[j][2]):
                problems.append(f"parts {shells[i][0]} and {shells[j][0]} overlap")
    return problems


def z_span(geometry: dict | None) -> float | None:
    """Max minus min of the Z values of all coordinates that have one; None without Z."""
    if not isinstance(geometry, dict):
        return None
    zs: list[float] = []
    stack = [geometry.get("coordinates")]
    while stack:
        node = stack.pop()
        if not isinstance(node, (list, tuple)) or not node:
            continue
        if all(_is_num(v) for v in node):
            if len(node) >= 3:
                zs.append(float(node[2]))
        else:
            stack.extend(node)
    return max(zs) - min(zs) if zs else None


def point_lonlat(geometry: dict | None) -> tuple[float, float] | None:
    """Lon/lat of a GeoJSON Point; None for other geometries or malformed coordinates."""
    if not isinstance(geometry, dict) or geometry.get("type") != "Point":
        return None
    c = geometry.get("coordinates")
    if not _is_pos(c):
        return None
    return (float(c[0]), float(c[1]))


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Euclidean distance."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def within(
    anchor: tuple[float, float], points: Iterable[tuple[K, float, float]], radius: float
) -> list[tuple[K, float]]:
    """Keys within the radius (boundary included), by distance then input order."""
    found = []
    for key, x, y in points:
        d = distance(anchor, (x, y))
        if d <= radius + 1e-9:
            found.append((key, d))
    found.sort(key=lambda kd: kd[1])
    return found


def nearest(
    anchor_key: K, anchor: tuple[float, float], points: Iterable[tuple[K, float, float]], k: int = 1
) -> list[tuple[K, float]]:
    """The k nearest points other than the anchor key, by distance then input order."""
    found = [(key, distance(anchor, (x, y))) for key, x, y in points if key != anchor_key]
    found.sort(key=lambda kd: kd[1])
    return found[:k]
