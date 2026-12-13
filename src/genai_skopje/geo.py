"""WGS84 longitude/latitude to British National Grid metres, and polygon areas in that plane.

The datum change is the Ordnance Survey 7-parameter Helmert transformation WGS84 -> OSGB36, good to about 5 m; the
projection is the OS National Grid transverse Mercator. Both follow "A guide to coordinate systems in Great Britain"
(Ordnance Survey). Enough for areas and distances; not for survey-grade positions, which need OSTN15 (15.11.2026).
"""

from collections.abc import Sequence
from math import atan2, cos, floor, fsum, hypot, radians, sin, sqrt, tan

# Ellipsoids: semi-major and semi-minor axes in metres.
WGS84_A = 6378137.000
WGS84_B = 6356752.3142
AIRY1830_A = 6377563.396
AIRY1830_B = 6356256.909

# Helmert WGS84 -> OSGB36: translations in metres, scale in parts per million, rotations in arc seconds.
HELMERT_TX = -446.448
HELMERT_TY = 125.157
HELMERT_TZ = -542.060
HELMERT_SCALE_PPM = 20.4894
HELMERT_RX_SECONDS = -0.1502
HELMERT_RY_SECONDS = -0.2470
HELMERT_RZ_SECONDS = -0.8421

# National Grid: scale on the central meridian, true origin in degrees, false origin in metres.
GRID_SCALE = 0.9996012717
GRID_ORIGIN_LAT = 49.0
GRID_ORIGIN_LON = -2.0
GRID_EASTING = 400000.0
GRID_NORTHING = -100000.0

# UTM: scale on the central meridian, false easting, southern hemisphere false northing in metres.
UTM_SCALE = 0.9996
UTM_EASTING = 500000.0
UTM_SOUTH_NORTHING = 10000000.0

# Iterations for latitude from cartesian coordinates; it settles far below a millimetre after a few.
LATITUDE_ITERATIONS = 10
_ARC_SECOND = radians(1 / 3600)
_PPM = 1e-6


def wgs84_to_bng(lon: float, lat: float) -> tuple[float, float]:
    """(easting, northing) in metres for a WGS84 point in degrees, at the ellipsoid height 0."""
    x, y, z = _cartesian(radians(lat), radians(lon), WGS84_A, WGS84_B)
    lat36, lon36 = _geodetic(*_helmert(x, y, z), AIRY1830_A, AIRY1830_B)
    return _national_grid(lat36, lon36)


def osgb36_to_bng(lon: float, lat: float) -> tuple[float, float]:
    """(easting, northing) in metres for an OSGB36 point in degrees: the projection without the datum change."""
    # Public: the OS worked example starts from OSGB36, so the projection is tested on its own to the millimetre.
    return _national_grid(radians(lat), radians(lon))


def utm_zone(lon: float) -> int:
    """Standard 6-degree UTM zone number (1..60) for a WGS84 longitude in degrees."""
    return min(60, max(1, floor((lon + 180.0) / 6.0) + 1))


def wgs84_to_utm(lon: float, lat: float, zone: int, *, northern: bool = True) -> tuple[float, float]:
    """(easting, northing) in metres for a WGS84 point in degrees projected into the given UTM zone (1..60)."""
    if not 1 <= zone <= 60:
        raise ValueError(f"UTM zone must be 1..60, not {zone}.")
    lon0 = (zone - 1) * 6.0 - 180.0 + 3.0
    northing0 = 0.0 if northern else UTM_SOUTH_NORTHING
    return _transverse_mercator(radians(lat), radians(lon), WGS84_A, WGS84_B, UTM_SCALE, 0.0, radians(lon0),
                                UTM_EASTING, northing0)


def line_length(points: Sequence[tuple[float, float]]) -> float:
    """Euclidean length of a planar polyline in the units of the plane."""
    if len(points) < 2:
        raise ValueError(f"A line needs at least 2 points, not {len(points)}.")
    return fsum(hypot(x2 - x1, y2 - y1) for (x1, y1), (x2, y2) in zip(points, points[1:]))


def polygon_area(rings: Sequence[Sequence[tuple[float, float]]]) -> float:
    """Area of the outer ring minus its holes, in the units of the plane squared. No geometry repair: a ring that
    crosses itself or a hole outside the outer ring gives a wrong area, not an error (15.11.2026)."""
    if not rings:
        raise ValueError("The polygon has no outer ring.")
    outer, *holes = (abs(_ring_area(ring)) for ring in rings)
    return outer - sum(holes)


def _ring_area(ring: Sequence[tuple[float, float]]) -> float:
    # Shoelace; the edge from the last point back to the first closes an open ring, and is empty for a closed one.
    points = list(ring[:-1]) if len(ring) > 1 and ring[0] == ring[-1] else list(ring)
    if len(points) < 3:
        raise ValueError(f"A ring needs at least 3 points, not {len(points)}.")
    return sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])) / 2


def _cartesian(lat: float, lon: float, a: float, b: float) -> tuple[float, float, float]:
    e2 = 1 - b * b / (a * a)
    nu = a / sqrt(1 - e2 * sin(lat) ** 2)
    return nu * cos(lat) * cos(lon), nu * cos(lat) * sin(lon), (1 - e2) * nu * sin(lat)


def _helmert(x: float, y: float, z: float) -> tuple[float, float, float]:
    s = 1 + HELMERT_SCALE_PPM * _PPM
    rx, ry, rz = (r * _ARC_SECOND for r in (HELMERT_RX_SECONDS, HELMERT_RY_SECONDS, HELMERT_RZ_SECONDS))
    return (HELMERT_TX + s * x - rz * y + ry * z,
            HELMERT_TY + rz * x + s * y - rx * z,
            HELMERT_TZ - ry * x + rx * y + s * z)


def _geodetic(x: float, y: float, z: float, a: float, b: float) -> tuple[float, float]:
    e2 = 1 - b * b / (a * a)
    p = sqrt(x * x + y * y)
    lat = atan2(z, p * (1 - e2))
    for _ in range(LATITUDE_ITERATIONS):
        nu = a / sqrt(1 - e2 * sin(lat) ** 2)
        lat = atan2(z + e2 * nu * sin(lat), p)
    return lat, atan2(y, x)


def _national_grid(lat: float, lon: float) -> tuple[float, float]:
    return _transverse_mercator(lat, lon, AIRY1830_A, AIRY1830_B, GRID_SCALE, radians(GRID_ORIGIN_LAT),
                                radians(GRID_ORIGIN_LON), GRID_EASTING, GRID_NORTHING)


def _transverse_mercator(lat: float, lon: float, a: float, b: float, f0: float, lat0: float, lon0: float,
                         e0: float, n0: float) -> tuple[float, float]:
    e2 = 1 - b * b / (a * a)
    n = (a - b) / (a + b)
    sin_lat, cos_lat, tan2 = sin(lat), cos(lat), tan(lat) ** 2
    nu = a * f0 / sqrt(1 - e2 * sin_lat ** 2)
    rho = a * f0 * (1 - e2) / (1 - e2 * sin_lat ** 2) ** 1.5
    eta2 = nu / rho - 1
    d, s = lat - lat0, lat + lat0
    m = b * f0 * ((1 + n + 5 / 4 * n ** 2 + 5 / 4 * n ** 3) * d
                  - (3 * n + 3 * n ** 2 + 21 / 8 * n ** 3) * sin(d) * cos(s)
                  + (15 / 8 * n ** 2 + 15 / 8 * n ** 3) * sin(2 * d) * cos(2 * s)
                  - 35 / 24 * n ** 3 * sin(3 * d) * cos(3 * s))
    i = m + n0
    ii = nu / 2 * sin_lat * cos_lat
    iii = nu / 24 * sin_lat * cos_lat ** 3 * (5 - tan2 + 9 * eta2)
    iiia = nu / 720 * sin_lat * cos_lat ** 5 * (61 - 58 * tan2 + tan2 ** 2)
    iv = nu * cos_lat
    v = nu / 6 * cos_lat ** 3 * (nu / rho - tan2)
    vi = nu / 120 * cos_lat ** 5 * (5 - 18 * tan2 + tan2 ** 2 + 14 * eta2 - 58 * tan2 * eta2)
    dl = lon - lon0
    return (e0 + iv * dl + v * dl ** 3 + vi * dl ** 5,
            i + ii * dl ** 2 + iii * dl ** 4 + iiia * dl ** 6)
