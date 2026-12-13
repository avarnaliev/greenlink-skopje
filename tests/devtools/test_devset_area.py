import json
from pathlib import Path

import pytest

from devfixtures import make_data
from devset import run_recipe
from genai_skopje.dataset import DataError, load_manifest
from genai_skopje.geo import polygon_area, wgs84_to_bng

# About 66 m by 111 m in Liverpool.
SQUARE = [[-2.900, 53.400], [-2.899, 53.400], [-2.899, 53.401], [-2.900, 53.401], [-2.900, 53.400]]


def feature(reference: str, geometry: dict | None) -> dict:
    return {"type": "Feature", "properties": {"reference": reference}, "geometry": geometry}


ZONES = {"type": "FeatureCollection", "features": [
    feature("1/A1", {"type": "Polygon", "coordinates": [SQUARE]}),
    feature("2/G1", {"type": "Polygon", "coordinates": [SQUARE]}), feature("2/G1", {"type": "Polygon",
                                                                                     "coordinates": [SQUARE]}),
    feature("3/P1", {"type": "Point", "coordinates": SQUARE[0]}), feature("4/N1", None)]}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return make_data(tmp_path, {"SRC_g": ("zones.geojson", json.dumps(ZONES).encode())})


def area(data: Path, reference: str):
    params = {"source": "SRC_g", "reference": reference}
    return run_recipe("area", params, data, load_manifest(data), ("SRC_g",), None)


def test_the_area_in_hectares_from_british_national_grid_metres(data: Path) -> None:
    outcome = area(data, "1/A1")

    expected = polygon_area([[wgs84_to_bng(lon, lat) for lon, lat in SQUARE]]) / 10_000
    assert outcome.values["hectares"] == pytest.approx(expected)
    assert 0.6 < outcome.values["hectares"] < 0.9
    assert outcome.values["reference"] == "1/A1"
    assert outcome.kind == "area"
    assert outcome.evidence == ("zones.geojson, properties.reference=1/A1",)


def test_a_missing_reference_is_an_error(data: Path) -> None:
    with pytest.raises(DataError, match="zones.geojson has no record with properties.reference=9/A9"):
        area(data, "9/A9")


def test_two_matches_are_an_error(data: Path) -> None:
    with pytest.raises(DataError, match="zones.geojson has 2 records with properties.reference=2/G1"):
        area(data, "2/G1")


@pytest.mark.parametrize("reference, kind", [("3/P1", "Point"), ("4/N1", "None")])
def test_a_geometry_that_is_not_a_polygon_is_an_error(data: Path, reference: str, kind: str) -> None:
    with pytest.raises(DataError, match=f"properties.reference={reference} is a {kind}, not a Polygon"):
        area(data, reference)


@pytest.mark.parametrize("content", [b'{"type": "FeatureCollection", "features": [', b'{"type": "Feature"}'],
                         ids=["not-json", "no-features"])
def test_a_damaged_geojson_is_a_data_error(tmp_path: Path, content: bytes) -> None:
    data = make_data(tmp_path, {"SRC_g": ("zones.geojson", content)})

    with pytest.raises(DataError, match="zones.geojson cannot be read as GeoJSON"):
        area(data, "1/A1")


def test_a_feature_with_null_properties_is_skipped(tmp_path: Path) -> None:
    # Review, 15.11.2026: RFC 7946 allows "properties": null; it has no reference, so it is never a match.
    zones = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": None, "geometry": None},
                                                       feature("1/A1", {"type": "Polygon", "coordinates": [SQUARE]})]}
    data = make_data(tmp_path, {"SRC_g": ("zones.geojson", json.dumps(zones).encode())})

    assert area(data, "1/A1").values["reference"] == "1/A1"
    with pytest.raises(DataError, match="zones.geojson has no record with properties.reference=9/A9"):
        area(data, "9/A9")
    params = {"source": "SRC_g", "key": "9/A9", "start": "start_date", "end": "entry_date"}
    with pytest.raises(DataError, match="zones.geojson has no record with properties.reference=9/A9"):
        run_recipe("date", params, data, load_manifest(data), ("SRC_g",), None)
