"""Plane and space geometry of the IFC family (K11, 1.12.2026): placements, the world points of a faceted body, the
area of the union of polygons in the XY plane, the axis-aligned bounding rectangle and the shortest distance between
two sets of polygons. Standard library only; lengths in the units of the model (the caller scales them)."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

Point2 = tuple[float, float]
Point3 = tuple[float, float, float]
Ring = tuple[Point2, ...]
# A polygon: its outer ring and its inner rings (holes).
Polygon = tuple[Ring, ...]
_EPS = 1e-9


@dataclass(frozen=True)
class Frame:
    """A placement: the origin and the three axes (unit vectors) in the coordinates of the parent."""
    origin: Point3 = (0.0, 0.0, 0.0)
    x: Point3 = (1.0, 0.0, 0.0)
    y: Point3 = (0.0, 1.0, 0.0)
    z: Point3 = (0.0, 0.0, 1.0)

    def apply(self, point: Point3) -> Point3:
        px, py, pz = point
        return tuple(self.origin[i] + px * self.x[i] + py * self.y[i] + pz * self.z[i] for i in range(3))

    def then(self, parent: "Frame") -> "Frame":
        """This frame placed in `parent` (the frame of the parent in the world)."""
        origin = parent.apply(self.origin)
        return Frame(origin, _rotate(parent, self.x), _rotate(parent, self.y), _rotate(parent, self.z))


def _rotate(frame: Frame, vector: Point3) -> Point3:
    vx, vy, vz = vector
    return tuple(vx * frame.x[i] + vy * frame.y[i] + vz * frame.z[i] for i in range(3))


def _unit(vector: Sequence[float]) -> Point3:
    length = math.sqrt(sum(item * item for item in vector))
    if length < _EPS:
        raise ValueError("zero vector")
    return tuple(item / length for item in vector)


def _cross(a: Point3, b: Point3) -> Point3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def frame_of(origin: Sequence[float], axis: Sequence[float] | None, ref: Sequence[float] | None) -> Frame:
    """The frame of an IfcAxis2Placement3D: Z along `axis` (default up), X along `ref` made normal to Z."""
    z = _unit(axis) if axis is not None else (0.0, 0.0, 1.0)
    guess = _unit(ref) if ref is not None else ((1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0))
    dot = sum(guess[i] * z[i] for i in range(3))
    x = _unit(tuple(guess[i] - dot * z[i] for i in range(3)))
    y = _cross(z, x)
    full = tuple(float(item) for item in origin) + (0.0,) * (3 - len(origin))
    return Frame(full[:3], x, y, z)


def ring_area(ring: Ring) -> float:
    """The signed area of a ring (counter-clockwise positive)."""
    total = 0.0
    for index, (x0, y0) in enumerate(ring):
        x1, y1 = ring[(index + 1) % len(ring)]
        total += x0 * y1 - x1 * y0
    return total / 2.0


def _edges(polygons: Sequence[Polygon]) -> list[list[tuple[Point2, Point2]]]:
    found = []
    for polygon in polygons:
        edges = []
        for ring in polygon:
            for index, start in enumerate(ring):
                end = ring[(index + 1) % len(ring)]
                if start != end:
                    edges.append((start, end))
        found.append(edges)
    return found


def _crossing_x(a: tuple[Point2, Point2], b: tuple[Point2, Point2]) -> float | None:
    (x1, y1), (x2, y2) = a
    (x3, y3), (x4, y4) = b
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < _EPS:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / den
    u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / den
    if -_EPS <= t <= 1 + _EPS and -_EPS <= u <= 1 + _EPS:
        return x1 + t * (x2 - x1)
    return None


def _intervals_at(edges: Sequence[tuple[Point2, Point2]], x: float) -> list[tuple[float, float]]:
    """The y intervals inside a polygon (even-odd) on the vertical line at x (x never at a vertex)."""
    ys = []
    for (x0, y0), (x1, y1) in edges:
        if (x0 < x) != (x1 < x):
            ys.append(y0 + (x - x0) * (y1 - y0) / (x1 - x0))
    ys.sort()
    return [(ys[index], ys[index + 1]) for index in range(0, len(ys) - 1, 2)]


def union_area(polygons: Sequence[Polygon]) -> float:
    """The area of the union of polygons (holes left out), exact up to rounding: slabs between the x of every vertex
    and every crossing of two edges, where the length of the union on a vertical line is linear in x."""
    by_polygon = _edges(polygons)
    every = [edge for edges in by_polygon for edge in edges]
    xs = {point[0] for edge in every for point in edge}
    for index, first in enumerate(every):
        for second in every[index + 1:]:
            crossing = _crossing_x(first, second)
            if crossing is not None:
                xs.add(crossing)
    ordered = sorted(xs)
    total = 0.0
    for left, right in zip(ordered, ordered[1:]):
        if right - left < _EPS:
            continue
        middle = (left + right) / 2.0
        spans = sorted(span for edges in by_polygon for span in _intervals_at(edges, middle))
        length, end = 0.0, -math.inf
        for low, high in spans:
            if high <= end:
                continue
            length += high - max(low, end)
            end = high
        total += length * (right - left)
    return total


def bounding_rectangle(points: Sequence[Point2]) -> tuple[float, float, float, float]:
    """(min x, min y, max x, max y) of the points."""
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _point_segment(point: Point2, start: Point2, end: Point2) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = dx * dx + dy * dy
    t = 0.0 if length < _EPS else max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length))
    return math.hypot(point[0] - start[0] - t * dx, point[1] - start[1] - t * dy)


def _segments_cross(a: tuple[Point2, Point2], b: tuple[Point2, Point2]) -> bool:
    def side(p: Point2, q: Point2, r: Point2) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    d1, d2 = side(b[0], b[1], a[0]), side(b[0], b[1], a[1])
    d3, d4 = side(a[0], a[1], b[0]), side(a[0], a[1], b[1])
    return d1 * d2 < 0 and d3 * d4 < 0


def segment_distance(a: tuple[Point2, Point2], b: tuple[Point2, Point2]) -> float:
    if _segments_cross(a, b):
        return 0.0
    return min(_point_segment(a[0], *b), _point_segment(a[1], *b), _point_segment(b[0], *a), _point_segment(b[1], *a))


def inside(point: Point2, polygon: Polygon) -> bool:
    """Whether a point is inside a polygon (even-odd over all its rings)."""
    x, y = point
    hit = False
    for ring in polygon:
        for index, (x0, y0) in enumerate(ring):
            x1, y1 = ring[(index + 1) % len(ring)]
            if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
                hit = not hit
    return hit


def polygons_distance(first: Sequence[Polygon], second: Sequence[Polygon]) -> float:
    """The shortest planar distance between two sets of polygons: 0 when they touch or overlap."""
    edges_a = [edge for edges in _edges(first) for edge in edges]
    edges_b = [edge for edges in _edges(second) for edge in edges]
    if not edges_a or not edges_b:
        raise ValueError("no edges")
    if any(inside(polygon[0][0], other) for polygon in first for other in second) or any(
            inside(polygon[0][0], other) for polygon in second for other in first):
        return 0.0
    return min(segment_distance(a, b) for a in edges_a for b in edges_b)
