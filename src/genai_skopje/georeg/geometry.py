"""Planar geometry for building footprints: geographic GeoJSON coordinates to projected metres, then areas, gaps and
overlaps.

The projection is the Lambert conic conformal with two standard parallels (formulas of EPSG Guidance Note 7-2); its
parameters (the ellipsoid and the LCC 2SP values) are data of `projections.toml`, keyed by the canonical code of the
verified CRS table of the project (`genai_skopje.sql.geometry.VERIFIED_CRS_TABLE`); no code is written here. Everything
else works on plain metre coordinates. Only the standard library is used. Coordinates are about 7e5 / 7e6 m, so every
area is computed on coordinates shifted by a vertex of the same ring, which keeps the error far below 1e-6 m2.
"""

import tomllib
from collections.abc import Callable, Mapping
from importlib import resources
from math import cos, hypot, inf, isfinite, log, pi, radians, sin, sqrt, tan

XY = tuple[float, float]
Ring = tuple[XY, ...]  # closed (last == first) or open: every function accepts both
Polygon = tuple[Ring, ...]  # outer ring first, then its holes
Shape = tuple[Polygon, ...]  # a (multi)polygon; () for a geometry without area
Triangle = tuple[XY, XY, XY]
Box = tuple[float, float, float, float]


def lcc_2sp(a: float, inverse_flattening: float, lat_origin: float, lon_origin: float, lat_1: float, lat_2: float,
            false_easting: float, false_northing: float) -> Callable[[float, float], XY]:
    """The Lambert conformal conic projection with two standard parallels: a function from a longitude and latitude
    in degrees to (easting, northing) in metres. Angles are in degrees."""
    flattening = 1 / inverse_flattening
    e2 = 2 * flattening - flattening * flattening
    e = sqrt(e2)

    def m(phi: float) -> float:
        return cos(phi) / sqrt(1 - e2 * sin(phi) ** 2)

    def t(phi: float) -> float:
        return tan(pi / 4 - phi / 2) / ((1 - e * sin(phi)) / (1 + e * sin(phi))) ** (e / 2)

    phi1, phi2, phi0, lam0 = radians(lat_1), radians(lat_2), radians(lat_origin), radians(lon_origin)
    n = (log(m(phi1)) - log(m(phi2))) / (log(t(phi1)) - log(t(phi2)))
    ff = m(phi1) / (n * t(phi1) ** n)
    r0 = a * ff * t(phi0) ** n

    def project(lon: float, lat: float) -> XY:
        r = a * ff * t(radians(lat)) ** n
        theta = n * (radians(lon) - lam0)
        return false_easting + r * sin(theta), false_northing + r0 - r * cos(theta)

    return project


def _load() -> dict[str, Callable[[float, float], XY]]:
    raw = tomllib.loads(resources.files(__package__).joinpath("projections.toml").read_text(encoding="utf-8"))
    return {code: lcc_2sp(**params) for code, params in raw["crs"].items()}


_PROJECTIONS = _load()


def projection(canon: str) -> Callable[[float, float], XY] | None:
    """The projection function of a canonical CRS code of the verified table, or None when the data file has none."""
    return _PROJECTIONS.get(canon)


def _xy(value: object) -> XY | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    x, y = value[0], value[1]
    if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return None
    if not (isfinite(x) and isfinite(y)):
        return None
    return float(x), float(y)


def _project_polygon(rings: object, project: Callable[[float, float], XY]) -> Polygon | None:
    if not isinstance(rings, (list, tuple)) or not rings:
        return None
    out = []
    for ring in rings:
        if not isinstance(ring, (list, tuple)):
            return None
        points = [_xy(p) for p in ring]
        if any(p is None for p in points):
            return None
        out.append(tuple(project(*p) for p in points))
    return tuple(out)


def project_geometry(geometry: Mapping, project: Callable[[float, float], XY]) -> tuple[str, Shape, XY | None]:
    """(GeoJSON type, projected Shape, projected point for a Point else None); malformed gives ("", (), None)."""
    try:
        kind = geometry["type"]
        coordinates = geometry["coordinates"]
        if kind == "Polygon":
            polygon = _project_polygon(coordinates, project)
            return ("Polygon", (polygon,), None) if polygon is not None else ("", (), None)
        if kind == "MultiPolygon":
            if not isinstance(coordinates, (list, tuple)):
                return "", (), None
            polygons = [_project_polygon(c, project) for c in coordinates]
            if any(p is None for p in polygons):
                return "", (), None
            return "MultiPolygon", tuple(polygons), None
        if kind == "Point":
            point = _xy(coordinates)
            return ("Point", (), project(*point)) if point is not None else ("", (), None)
        if kind == "LineString":
            return "LineString", (), None
    except (KeyError, TypeError, ValueError, ArithmeticError, IndexError):
        pass
    return "", (), None


def _open(ring: Ring) -> list[XY]:
    points = list(ring)
    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points


def _signed_area(points: list[XY]) -> float:
    """Signed shoelace area (positive counter-clockwise) of an open vertex list, shifted by its first vertex."""
    if len(points) < 3:
        return 0.0
    x0, y0 = points[0]
    total = 0.0
    for i in range(1, len(points) - 1):
        total += (points[i][0] - x0) * (points[i + 1][1] - y0) - (points[i + 1][0] - x0) * (points[i][1] - y0)
    return total / 2


def ring_area(ring: Ring) -> float:
    """Absolute area of a ring, closed or open."""
    return abs(_signed_area(_open(ring)))


def polygon_area(polygon: Polygon) -> float:
    """Outer ring area minus the holes, never below 0."""
    if not polygon:
        return 0.0
    return max(0.0, ring_area(polygon[0]) - sum(ring_area(h) for h in polygon[1:]))


def shape_area(shape: Shape) -> float:
    """Sum of the polygon areas; 0 for ()."""
    return sum(polygon_area(p) for p in shape)


def holes_area(shape: Shape) -> float:
    """Sum of the absolute areas of all holes."""
    return sum(ring_area(h) for p in shape for h in p[1:])


def hole_count(shape: Shape) -> int:
    """Number of holes over all polygons."""
    return sum(max(0, len(p) - 1) for p in shape)


def distance(a: XY, b: XY) -> float:
    """Euclidean distance."""
    return hypot(a[0] - b[0], a[1] - b[1])


def _locate(p: XY, ring: Ring) -> int:
    """1 strictly inside the ring, 0 on its boundary, -1 outside."""
    points = _open(ring)
    n = len(points)
    if n < 3:
        return -1
    px, py = p
    inside = False
    for i in range(n):
        ax, ay = points[i][0] - px, points[i][1] - py
        bx, by = points[(i + 1) % n][0] - px, points[(i + 1) % n][1] - py
        cross = ax * by - ay * bx
        if cross == 0 and min(ax, bx) <= 0 <= max(ax, bx) and min(ay, by) <= 0 <= max(ay, by):
            return 0
        if (ay > 0) != (by > 0):
            x_at = ax + (0 - ay) * (bx - ax) / (by - ay)
            if x_at > 0:
                inside = not inside
    return 1 if inside else -1


def point_in_shape(p: XY, shape: Shape) -> bool:
    """True inside an outer ring and not inside one of its holes; the boundary counts as inside."""
    for polygon in shape:
        if not polygon or _locate(p, polygon[0]) < 0:
            continue
        if all(_locate(p, hole) <= 0 for hole in polygon[1:]):
            return True
    return False


def _edges(shape: Shape) -> list[tuple[XY, XY]]:
    edges = []
    for polygon in shape:
        for ring in polygon:
            points = _open(ring)
            if len(points) < 2:
                continue
            for i, a in enumerate(points):
                edges.append((a, points[(i + 1) % len(points)]))
    return edges


def _bbox(points) -> Box:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _boxes_meet(a: Box, b: Box) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _orient(a: XY, b: XY, c: XY) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a: XY, b: XY, c: XY) -> bool:
    """c is collinear with a-b: is it within the segment's box?"""
    return min(a[0], b[0]) <= c[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= c[1] <= max(a[1], b[1])


def _segments_intersect(a: XY, b: XY, c: XY, d: XY) -> bool:
    o1, o2, o3, o4 = _orient(a, b, c), _orient(a, b, d), _orient(c, d, a), _orient(c, d, b)
    if ((o1 > 0 > o2) or (o1 < 0 < o2)) and ((o3 > 0 > o4) or (o3 < 0 < o4)):
        return True
    return (
        (o1 == 0 and _on_segment(a, b, c))
        or (o2 == 0 and _on_segment(a, b, d))
        or (o3 == 0 and _on_segment(c, d, a))
        or (o4 == 0 and _on_segment(c, d, b))
    )


def _point_segment(p: XY, a: XY, b: XY) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 == 0:
        return distance(p, a)
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy)


def _segment_gap(a: XY, b: XY, c: XY, d: XY) -> float:
    if _segments_intersect(a, b, c, d):
        return 0.0
    return min(_point_segment(a, c, d), _point_segment(b, c, d), _point_segment(c, a, b), _point_segment(d, a, b))


def point_shape_gap(p: XY, shape: Shape) -> float:
    """0 inside (or on the boundary), else the distance to the nearest edge; inf for ()."""
    edges = _edges(shape)
    if not edges:
        return inf
    if point_in_shape(p, shape):
        return 0.0
    return min(_point_segment(p, a, b) for a, b in edges)


def shape_gap(a: Shape, b: Shape) -> float:
    """Shortest distance between two geometries; 0 when they touch, cross or nest; inf when either is ()."""
    edges_a, edges_b = _edges(a), _edges(b)
    if not edges_a or not edges_b:
        return inf
    for one, other in ((a, b), (b, a)):
        for polygon in one:
            for ring in polygon:
                if ring and point_in_shape(ring[0], other):
                    return 0.0
    best = inf
    boxes_b = [_bbox(e) for e in edges_b]
    for ea in edges_a:
        box_a = _bbox(ea)
        for eb, box_b in zip(edges_b, boxes_b, strict=True):
            # Skip pairs whose boxes are already farther apart than the best gap found.
            dx = max(box_a[0] - box_b[2], box_b[0] - box_a[2], 0.0)
            dy = max(box_a[1] - box_b[3], box_b[1] - box_a[3], 0.0)
            if hypot(dx, dy) >= best:
                continue
            best = min(best, _segment_gap(ea[0], ea[1], eb[0], eb[1]))
            if best == 0.0:
                return 0.0
    return best


def _triangles(shape: Shape) -> list[tuple[Triangle, int]]:
    """Fan triangles (counter-clockwise vertices, sign): outer rings counter-clockwise, holes clockwise."""
    result = []
    for polygon in shape:
        for index, ring in enumerate(polygon):
            points = _open(ring)
            if len(points) < 3:
                continue
            area = _signed_area(points)
            if area != 0 and (area < 0) == (index == 0):
                points.reverse()
            for i in range(1, len(points) - 1):
                tri = (points[0], points[i], points[i + 1])
                twice = _orient(*tri)
                if twice == 0:
                    continue
                sign = 1 if twice > 0 else -1
                if twice < 0:
                    tri = (tri[0], tri[2], tri[1])
                result.append((tri, sign))
    return result


def _clip_area(t: Triangle, s: Triangle) -> float:
    """Area of the intersection of two counter-clockwise triangles (Sutherland-Hodgman, shifted by t's first vertex)."""
    ox, oy = t[0]
    subject = [(x - ox, y - oy) for x, y in s]
    clip = [(x - ox, y - oy) for x, y in t]
    for i in range(3):
        a, b = clip[i], clip[(i + 1) % 3]
        if not subject:
            return 0.0
        incoming, subject = subject, []
        prev = incoming[-1]
        prev_side = _orient(a, b, prev)
        for cur in incoming:
            side = _orient(a, b, cur)
            if (side >= 0) != (prev_side >= 0):
                k = prev_side / (prev_side - side)
                subject.append((prev[0] + k * (cur[0] - prev[0]), prev[1] + k * (cur[1] - prev[1])))
            if side >= 0:
                subject.append(cur)
            prev, prev_side = cur, side
    return _signed_area(subject) if len(subject) >= 3 else 0.0


def overlap_area(a: Shape, b: Shape) -> float:
    """Area of the intersection of two shapes, holes respected; the polygons inside one shape are assumed disjoint."""
    tris_a, tris_b = _triangles(a), _triangles(b)
    if not tris_a or not tris_b:
        return 0.0
    boxes_b = [_bbox(t) for t, _ in tris_b]
    total = 0.0
    for t, sign_t in tris_a:
        box_t = _bbox(t)
        for (s, sign_s), box_s in zip(tris_b, boxes_b, strict=True):
            if _boxes_meet(box_t, box_s):
                total += sign_t * sign_s * _clip_area(t, s)
    return max(0.0, total)
