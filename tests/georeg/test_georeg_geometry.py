from math import cos, inf, radians, sin, sqrt

import pytest

from genai_skopje.georeg.geometry import (
    distance,
    hole_count,
    holes_area,
    overlap_area,
    point_in_shape,
    point_shape_gap,
    polygon_area,
    project_geometry,
    projection,
    ring_area,
    shape_area,
    shape_gap,
)

LAMBERT = projection("EPSG:2154")  # the conic of the data file, keyed by a canonical code of the verified table
X0, Y0 = 700000.0, 7000000.0


def rect(x: float, y: float, w: float, h: float, closed: bool = True) -> tuple:
    ring = ((X0 + x, Y0 + y), (X0 + x + w, Y0 + y), (X0 + x + w, Y0 + y + h), (X0 + x, Y0 + y + h))
    return ring + (ring[0],) if closed else ring


def shape_of(*rings: tuple) -> tuple:
    return (tuple(rings),)


def square(x: float, y: float, size: float) -> tuple:
    return shape_of(rect(x, y, size, size))


def l_shape() -> tuple:
    points = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]
    ring = tuple((X0 + x, Y0 + y) for x, y in points)
    return shape_of(ring + (ring[0],))


# lambert93 and projection


def test_lambert93_origin() -> None:
    e, n = LAMBERT(3.0, 46.5)
    assert e == pytest.approx(700000, abs=1e-6)
    assert n == pytest.approx(6600000, abs=1e-6)


def test_lambert93_east_of_the_meridian_is_east() -> None:
    assert LAMBERT(4.0, 47.0)[0] > 700000
    assert LAMBERT(2.0, 47.0)[0] < 700000


def test_lambert93_is_symmetric_about_the_central_meridian() -> None:
    e1, n1 = LAMBERT(3.0 + 1.7, 48.2)
    e2, n2 = LAMBERT(3.0 - 1.7, 48.2)
    assert e1 - 700000 == pytest.approx(700000 - e2, abs=1e-6)
    assert n1 == pytest.approx(n2, abs=1e-6)


@pytest.mark.parametrize("phi", [49.0, 44.0])
def test_scale_is_one_on_a_standard_parallel(phi: float) -> None:
    a, f = 6378137.0, 1 / 298.257222101
    e2 = 2 * f - f * f
    d = 0.001
    arc = a * cos(radians(phi)) / sqrt(1 - e2 * sin(radians(phi)) ** 2) * radians(d)
    p, q = LAMBERT(2.2, phi), LAMBERT(2.2 + d, phi)
    assert distance(p, q) == pytest.approx(arc, rel=1e-6)


def test_projection_lookup() -> None:
    assert LAMBERT is not None
    assert projection("EPSG:2154") is LAMBERT
    assert projection("EPSG:4326") is None


# areas


def test_rectangle_area() -> None:
    assert ring_area(rect(0, 0, 30, 20)) == pytest.approx(600, abs=1e-6)


def test_hole_is_subtracted() -> None:
    shape = shape_of(rect(0, 0, 30, 20), rect(5, 5, 4, 5))
    assert polygon_area(shape[0]) == pytest.approx(580, abs=1e-6)
    assert holes_area(shape) == pytest.approx(20, abs=1e-6)
    assert hole_count(shape) == 1
    assert shape_area(shape) == pytest.approx(580, abs=1e-6)


def test_multipolygon_sums() -> None:
    shape = square(0, 0, 10) + square(50, 0, 3)
    assert shape_area(shape) == pytest.approx(109, abs=1e-6)
    assert hole_count(shape) == 0
    assert holes_area(shape) == 0


def test_open_and_closed_rings_agree() -> None:
    assert ring_area(rect(0, 0, 7, 3, closed=False)) == ring_area(rect(0, 0, 7, 3))


def test_orientation_does_not_change_area() -> None:
    ring = rect(0, 0, 7, 3)
    assert ring_area(ring[::-1]) == pytest.approx(ring_area(ring), abs=1e-9)


def test_concave_l_shape_area() -> None:
    assert shape_area(l_shape()) == pytest.approx(64, abs=1e-6)


def test_empty_shape() -> None:
    assert shape_area(()) == 0
    assert holes_area(()) == 0
    assert hole_count(()) == 0


def test_distance() -> None:
    assert distance((0.0, 0.0), (3.0, 4.0)) == 5.0


# point_in_shape


def test_point_in_shape() -> None:
    shape = shape_of(rect(0, 0, 20, 20), rect(5, 5, 10, 10))
    assert point_in_shape((X0 + 2, Y0 + 2), shape)
    assert not point_in_shape((X0 + 25, Y0 + 2), shape)
    assert not point_in_shape((X0 + 10, Y0 + 10), shape)
    assert point_in_shape((X0 + 20, Y0 + 7), shape)  # on the outer edge
    assert point_in_shape((X0 + 5, Y0 + 7), shape)  # on the edge of the hole
    assert not point_in_shape((X0, Y0), ())


# shape_gap


def test_gap_between_squares() -> None:
    assert shape_gap(square(0, 0, 10), square(17, 0, 10)) == pytest.approx(7, abs=1e-9)


def test_diagonal_gap() -> None:
    assert shape_gap(square(0, 0, 10), square(13, 14, 5)) == pytest.approx(5, abs=1e-9)


def test_touching_and_crossing_gap_is_zero() -> None:
    assert shape_gap(square(0, 0, 10), square(10, 0, 10)) == 0
    assert shape_gap(square(0, 0, 10), square(5, 5, 10)) == 0
    cross = shape_gap(shape_of(rect(0, 4, 30, 2)), shape_of(rect(14, 0, 2, 30)))
    assert cross == 0


def test_nested_gap_is_zero() -> None:
    assert shape_gap(square(0, 0, 20), square(5, 5, 3)) == 0
    assert shape_gap(square(5, 5, 3), square(0, 0, 20)) == 0


def test_gap_inside_a_hole_is_the_distance_to_the_hole_edge() -> None:
    donut = shape_of(rect(0, 0, 20, 20), rect(5, 5, 10, 10))
    assert shape_gap(donut, square(8, 8, 2)) == pytest.approx(3, abs=1e-9)
    assert shape_gap(square(8, 8, 2), donut) == pytest.approx(3, abs=1e-9)


def test_gap_with_an_empty_shape_is_infinite() -> None:
    assert shape_gap((), square(0, 0, 1)) == inf
    assert shape_gap(square(0, 0, 1), ()) == inf


def test_point_shape_gap() -> None:
    donut = shape_of(rect(0, 0, 20, 20), rect(5, 5, 10, 10))
    assert point_shape_gap((X0 + 2, Y0 + 2), donut) == 0
    assert point_shape_gap((X0 + 23, Y0 + 10), donut) == pytest.approx(3, abs=1e-9)
    assert point_shape_gap((X0 + 8, Y0 + 10), donut) == pytest.approx(3, abs=1e-9)
    assert point_shape_gap((X0, Y0), ()) == inf


# overlap_area


def test_overlap_of_shifted_squares() -> None:
    assert overlap_area(square(0, 0, 10), square(4, 3, 10)) == pytest.approx(42, abs=1e-6)


def test_overlap_disjoint_identical_and_empty() -> None:
    assert overlap_area(square(0, 0, 10), square(30, 0, 10)) == 0
    assert overlap_area(l_shape(), l_shape()) == pytest.approx(64, abs=1e-6)
    assert overlap_area((), square(0, 0, 10)) == 0


def test_overlap_with_a_concave_shape() -> None:
    # Square 2..8 over the L: 6 x 2 in the bottom bar plus 2 x 4 in the left bar.
    assert overlap_area(square(2, 2, 6), l_shape()) == pytest.approx(20, abs=1e-6)
    assert overlap_area(l_shape(), square(2, 2, 6)) == pytest.approx(20, abs=1e-6)


def test_overlap_excludes_holes() -> None:
    donut = shape_of(rect(0, 0, 20, 20), rect(5, 5, 5, 5))
    # The square 8..14 is 36 m2; its corner 8..10 x 8..10 (4 m2) lies in the hole.
    assert overlap_area(donut, square(8, 8, 6)) == pytest.approx(32, abs=1e-6)
    assert overlap_area(square(8, 8, 6), donut) == pytest.approx(32, abs=1e-6)


def test_overlap_does_not_depend_on_orientation() -> None:
    a = shape_of(rect(0, 0, 10, 10)[::-1])
    b = shape_of(rect(4, 3, 10, 10)[::-1])
    assert overlap_area(a, b) == pytest.approx(42, abs=1e-6)
    donut = shape_of(rect(0, 0, 20, 20)[::-1], rect(5, 5, 5, 5)[::-1])
    assert overlap_area(donut, square(8, 8, 6)) == pytest.approx(32, abs=1e-6)


# project_geometry


def test_project_polygon_and_multipolygon() -> None:
    ring = [[2.5, 48.0], [2.5004, 48.0], [2.5004, 48.0003], [2.5, 48.0003], [2.5, 48.0]]
    kind, shape, point = project_geometry({"type": "Polygon", "coordinates": [ring]}, LAMBERT)
    assert (kind, point) == ("Polygon", None)
    assert len(shape) == 1 and len(shape[0]) == 1
    assert shape[0][0][0] == LAMBERT(2.5, 48.0)
    kind, shape, point = project_geometry({"type": "MultiPolygon", "coordinates": [[ring], [ring]]}, LAMBERT)
    assert kind == "MultiPolygon" and len(shape) == 2 and point is None


def test_project_point_and_line() -> None:
    point = project_geometry({"type": "Point", "coordinates": [2.5, 48.0]}, LAMBERT)
    assert point == ("Point", (), LAMBERT(2.5, 48.0))
    line = project_geometry({"type": "LineString", "coordinates": [[2.5, 48.0], [2.6, 48.0]]}, LAMBERT)
    assert line == ("LineString", (), None)


@pytest.mark.parametrize(
    "garbage",
    [
        {},
        {"type": "Polygon"},
        {"type": "Polygon", "coordinates": "x"},
        {"type": "Polygon", "coordinates": [[["a", 1], [2, 3], [4, 5]]]},
        {"type": "MultiPolygon", "coordinates": 5},
        {"type": "Point", "coordinates": []},
        {"type": "Hexagon", "coordinates": []},
        None,
    ],
)
def test_garbage_geometry(garbage: object) -> None:
    assert project_geometry(garbage, LAMBERT) == ("", (), None)  # type: ignore[arg-type]


def test_lon_lat_square_area_matches_its_projected_corners() -> None:
    lon, lat, d = 2.5, 49.0, 0.0005
    corners = [(lon, lat), (lon + d, lat), (lon + d, lat + d), (lon, lat + d), (lon, lat)]
    _, shape, _ = project_geometry({"type": "Polygon", "coordinates": [[list(c) for c in corners]]}, LAMBERT)
    by_hand = ring_area(tuple(LAMBERT(x, y) for x, y in corners))
    assert shape_area(shape) == pytest.approx(by_hand, abs=1e-9)
    # About 36.5 m east-west by 55.7 m north-south at this latitude, so roughly 2000 m2.
    assert 1900 < shape_area(shape) < 2150
