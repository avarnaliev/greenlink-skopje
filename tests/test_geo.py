import json
import os
from pathlib import Path

import pytest

from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import load_manifest
from genai_skopje.geo import line_length, osgb36_to_bng, polygon_area, utm_zone, wgs84_to_bng, wgs84_to_utm
from genai_skopje.sources import source_path

SQUARE = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)]
HOLE = [(2.0, 2.0), (2.0, 5.0), (5.0, 5.0), (5.0, 2.0), (2.0, 2.0)]


def degrees(d: int, m: int, s: float) -> float:
    return d + m / 60 + s / 3600


def test_the_ordnance_survey_worked_example_to_the_millimetre() -> None:
    # "A guide to coordinate systems in Great Britain", Ordnance Survey, annex C: OSGB36 52°39'27.2531"N,
    # 1°43'4.5177"E is E 651409.903, N 313177.270 (published numbers, quoted from memory, 15.11.2026).
    east, north = osgb36_to_bng(degrees(1, 43, 4.5177), degrees(52, 39, 27.2531))

    assert east == pytest.approx(651409.903, abs=0.001)
    assert north == pytest.approx(313177.270, abs=0.001)


def test_the_true_origin_is_the_false_origin_offset() -> None:
    # 49°N 2°W is the projection's true origin: E 400000, N -100000 by definition.
    assert osgb36_to_bng(-2.0, 49.0) == (pytest.approx(400000.0, abs=1e-6), pytest.approx(-100000.0, abs=1e-6))


def test_a_wgs84_point_comes_back_to_the_worked_example() -> None:
    # 52°39'28.723"N, 1°42'57.787"E is the worked example taken back to WGS84 with this same Helmert (widely used
    # geodesy references, quoted from memory). So this checks that our Helmert and latitude iteration are
    # consistent, to 5 cm (the residual is about 3 mm); it does not check accuracy against the true position, which
    # the 7-parameter Helmert gives to about 5 m only (review, 15.11.2026).
    east, north = wgs84_to_bng(degrees(1, 42, 57.787), degrees(52, 39, 28.723))

    assert east == pytest.approx(651409.903, abs=0.05)
    assert north == pytest.approx(313177.270, abs=0.05)


def test_wgs84_differs_from_osgb36_by_the_datum_shift() -> None:
    # Guard against a missing Helmert step: the datums differ by roughly 100 m in Great Britain.
    lon, lat = degrees(1, 43, 4.5177), degrees(52, 39, 27.2531)
    shifted, plain = wgs84_to_bng(lon, lat), osgb36_to_bng(lon, lat)

    assert 50 < abs(shifted[0] - plain[0]) + abs(shifted[1] - plain[1]) < 300


def test_the_area_of_a_square() -> None:
    assert polygon_area([SQUARE]) == 100.0


def test_a_hole_is_taken_away_whatever_its_orientation() -> None:
    assert polygon_area([SQUARE, HOLE]) == 91.0
    assert polygon_area([SQUARE, HOLE[::-1]]) == 91.0


def test_a_clockwise_outer_ring_has_the_same_area() -> None:
    assert polygon_area([SQUARE[::-1]]) == 100.0


def test_an_unclosed_ring_is_closed_implicitly() -> None:
    assert polygon_area([SQUARE[:-1], HOLE[:-1]]) == 91.0


@pytest.mark.parametrize("rings", [[[(0.0, 0.0), (1.0, 0.0)]], [[(0.0, 0.0), (1.0, 0.0), (0.0, 0.0)]],
                                   [SQUARE, [(2.0, 2.0), (3.0, 3.0)]]],
                         ids=["two-points", "two-points-closed", "short-hole"])
def test_a_ring_with_fewer_than_three_points_is_an_error(rings: list) -> None:
    with pytest.raises(ValueError, match="at least 3 points"):
        polygon_area(rings)


def test_a_polygon_without_rings_is_an_error() -> None:
    with pytest.raises(ValueError, match="no outer ring"):
        polygon_area([])


def test_utm_zone_from_longitude() -> None:
    assert utm_zone(-180.0) == 1
    assert utm_zone(-3.0) == 30
    assert utm_zone(21.43) == 34
    assert utm_zone(180.0) == 60


def test_wgs84_to_utm_central_meridian_and_hemisphere() -> None:
    # Central meridian of zone 34 is 21°E: at the equator, easting is 500,000 m and northing is 0 m (N) or 10e6 m (S).
    assert wgs84_to_utm(21.0, 0.0, 34, northern=True) == (pytest.approx(500000.0, abs=1e-6),
                                                          pytest.approx(0.0, abs=1e-6))
    assert wgs84_to_utm(21.0, 0.0, 34, northern=False) == (pytest.approx(500000.0, abs=1e-6),
                                                           pytest.approx(10000000.0, abs=1e-6))
    # 1 degree north along the central meridian from the equator is ~110,574 m * 0.9996 = ~110,530 m.
    e_n, n_n = wgs84_to_utm(21.0, 1.0, 34, northern=True)
    assert e_n == pytest.approx(500000.0, abs=1e-6)
    assert n_n == pytest.approx(110530.1, abs=1.0)
    # Invalid UTM zone is refused.
    for bad_zone in (0, 61):
        with pytest.raises(ValueError, match="UTM zone"):
            wgs84_to_utm(0.0, 0.0, bad_zone)


def test_line_length_sums_euclidean_segments() -> None:
    assert line_length([(0.0, 0.0), (3.0, 4.0), (3.0, 14.0)]) == pytest.approx(15.0)
    assert line_length([(5.0, 5.0), (5.0, 5.0)]) == 0.0
    with pytest.raises(ValueError, match="at least 2 points"):
        line_length([(0.0, 0.0)])


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_a_real_zone_area_in_hectares() -> None:
    # Zone 1912/A1 of the Train source zones-2026-06-23.geojson: the planner measured 3.4803 ha (15.11.2026).
    data = Path(os.environ[ENV_VAR])
    source = load_manifest(data)["SRC_4b81bb5b1c48"]
    assert source.source_set == "Train"
    features = json.loads(source_path(data, source).read_text(encoding="utf-8"))["features"]
    [geometry] = [f["geometry"] for f in features if f["properties"].get("reference") == "1912/A1"]
    polygons = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]

    area = sum(polygon_area([[wgs84_to_bng(lon, lat) for lon, lat, *_ in ring] for ring in polygon])
               for polygon in polygons)

    assert round(area / 10_000, 2) == 3.48
