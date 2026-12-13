import json

import pytest

from genai_skopje.locators import Feature, Key, Line, Pointer
from genai_skopje.readers import ReadError
from genai_skopje.readers.jsondoc import GEOJSON, JSON
from readerfixtures import DEFAULTS, given, settings

SQUARE = {"type": "Polygon", "coordinates": [[[21.4, 41.9], [21.5, 41.9], [21.5, 42.0], [21.4, 41.9]]]}
COLLECTION = {"type": "FeatureCollection", "name": "zones", "features": [
    {"type": "Feature", "id": 7, "properties": {"reference": "1/A1", "area": 2.5, "tags": {"kind": "park"}},
     "geometry": SQUARE},
    {"type": "Feature", "properties": None, "geometry": None},
    {"type": "Feature", "properties": {"reference": "2/B"}, "geometry": {"type": "GeometryCollection", "geometries": [
        {"type": "Point", "coordinates": [21.0, 41.0]}, {"type": "LineString", "coordinates": [[21, 41], [22, 42]]}]}},
    {"type": "Feature", "properties": {"reference": "3/C"}, "geometry": {"type": "Blob", "coordinates": [1, 2]}},
], "crs": {"properties": {"name": "EPSG:4326"}}}


def pieces(document: object, name: str = "zones.geojson", spec=GEOJSON, **changes: object) -> list:
    return [(p.locator, p.text, p.fields) for p in spec.read(given(json.dumps(document), name), settings(**changes))]


def test_each_feature_is_a_piece_with_its_properties_as_fields() -> None:
    locator, text, fields = pieces(COLLECTION)[0]

    assert locator == Feature(1)
    assert text == ("id: 7\nreference: 1/A1\narea: 2.5\ntags/kind: park\ngeometry: Polygon with 4 points\n"
                    "bbox: 21.4, 41.9, 21.5, 42.0")
    assert fields == (("id", 7), ("properties.reference", "1/A1"), ("properties.area", 2.5))


def test_null_properties_and_a_null_geometry_give_a_short_piece() -> None:
    assert pieces(COLLECTION)[1] == (Feature(2), "geometry: none", ())


def test_a_geometry_collection_is_summed_up_with_its_members() -> None:
    assert pieces(COLLECTION)[2][1] == ("reference: 2/B\ngeometry: GeometryCollection of Point, LineString with 3 "
                                        "points\nbbox: 21.0, 41.0, 22, 42")


def test_an_unknown_geometry_type_is_named_without_a_box() -> None:
    assert pieces(COLLECTION)[3][1] == "reference: 3/C\ngeometry: Blob, not a GeoJSON geometry type"


def test_a_geometry_without_coordinates_has_no_box() -> None:
    feature = {"type": "Feature", "properties": {}, "geometry": {"type": "Point"}}

    assert pieces(feature) == [(Feature(1), "geometry: Point with 0 points", ())]


def test_the_text_has_no_coordinate_lists() -> None:
    assert not any("[" in text for _, text, _ in pieces(COLLECTION))


def test_the_members_of_the_collection_are_the_last_piece() -> None:
    assert pieces(COLLECTION)[-1] == (Pointer(()), "name: zones\ncrs/properties/name: EPSG:4326", ())
    assert len(pieces(COLLECTION)) == 5
    assert len(pieces({"type": "FeatureCollection", "features": []})) == 0


def test_a_single_feature_is_feature_1() -> None:
    assert pieces({"type": "Feature", "properties": {"a": 1}, "geometry": None}) == [
        (Feature(1), "a: 1\ngeometry: none", (("properties.a", 1),))]


def test_a_json_file_with_a_feature_collection_is_read_as_geojson() -> None:
    assert pieces(COLLECTION, "zones.json", JSON) == pieces(COLLECTION)


@pytest.mark.parametrize("document", [{"type": "FeatureCollection", "features": {"a": 1}},
                                      {"type": "FeatureCollection", "features": [1]}],
                         ids=["not-a-list", "not-objects"])
def test_a_collection_without_a_list_of_features_is_damaged(document: dict) -> None:
    with pytest.raises(ReadError, match="zones.geojson has no list of features") as error:
        pieces(document)

    assert error.value.kind == "damaged"


@pytest.mark.parametrize("locator, start", [
    (Feature(2), "geometry: none"), (Feature(5), None), (Key("properties.reference", "2/B"), "reference: 2/B"),
    (Key("properties.area", "2.5"), "id: 7"), (Key("id", "7"), "id: 7"), (Key("properties.reference", "9/Z"), None),
    (Key("reference", "1/A1"), None), (Pointer(("features", "0", "properties", "reference")), "1/A1"),
    (Pointer(("features", "9")), None), (Line(1), None)],
    ids=["feature", "feature-out-of-range", "property-key", "number-key", "id-key", "key-absent",
         "key-without-prefix", "pointer", "pointer-absent", "other-form"])
def test_resolve_finds_a_feature_a_property_key_or_a_pointer(locator: object, start: str | None) -> None:
    text = GEOJSON.resolve(given(json.dumps(COLLECTION), "zones.geojson"), locator, DEFAULTS)

    assert text == start if start is None else text.startswith(start)
