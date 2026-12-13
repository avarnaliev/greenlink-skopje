import json

import pytest

from genai_skopje.locators import Pointer
from genai_skopje.readers import ReadError
from genai_skopje.readers.jsondoc import CITYJSON, JSON
from readerfixtures import DEFAULTS, given

CITY = {"type": "CityJSON", "version": "2.0", "transform": {"scale": [0.001, 0.001, 0.001]},
        "metadata": {"title": "Centar blocks", "referenceSystem": "EPSG:6316"},
        "CityObjects": {
            "a/b~c": {"type": "Building", "attributes": {"storeys": 4, "use": "housing", "roof": {"kind": "flat"}},
                      "geometry": [{"type": "Solid", "lod": "2.2", "boundaries": [[[[0, 1, 2]]]]},
                                   {"type": "MultiSurface", "lod": 1, "boundaries": [[[0, 1, 2]]]}],
                      "children": ["part-1"]},
            "part-1": {"type": "BuildingPart", "parents": ["a/b~c"]}},
        "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}


def pieces(document: object, spec=CITYJSON) -> list:
    return [(p.locator, p.text, p.fields) for p in spec.read(given(json.dumps(document), "city.json"), DEFAULTS)]


def test_metadata_then_one_piece_per_city_object() -> None:
    assert [locator for locator, _, _ in pieces(CITY)] == [Pointer(("metadata",)), Pointer(("CityObjects", "a/b~c")),
                                                          Pointer(("CityObjects", "part-1"))]
    assert pieces(CITY)[0][1] == "title: Centar blocks\nreferenceSystem: EPSG:6316"


def test_a_city_object_has_its_type_attributes_and_a_geometry_summary() -> None:
    _, text, fields = pieces(CITY)[1]

    assert text == ("id: a/b~c\ntype: Building\nstoreys: 4\nuse: housing\nroof/kind: flat\nchildren: part-1\n"
                    "geometry: Solid LoD 2.2, MultiSurface LoD 1")
    assert fields == (("id", "a/b~c"), ("type", "Building"), ("attributes.storeys", 4), ("attributes.use", "housing"))


def test_a_city_object_without_attributes_or_geometry() -> None:
    assert pieces(CITY)[2] == (Pointer(("CityObjects", "part-1")), "id: part-1\ntype: BuildingPart\nparents: a/b~c",
                               (("id", "part-1"), ("type", "BuildingPart")))


def test_without_metadata_only_the_city_objects() -> None:
    assert pieces({"type": "CityJSON", "CityObjects": {"x": None}}) == [
        (Pointer(("CityObjects", "x")), "id: x\ntype: null", (("id", "x"), ("type", None)))]


def test_the_id_with_a_slash_and_a_tilde_is_escaped_in_the_citation() -> None:
    from genai_skopje.locators import format_locator

    assert format_locator(pieces(CITY)[1][0]) == "/CityObjects/a~1b~0c"


def test_a_json_file_with_cityjson_is_read_as_cityjson() -> None:
    assert pieces(CITY, JSON) == pieces(CITY)


def test_an_id_that_cannot_be_cited_is_cited_by_city_objects_with_its_path() -> None:
    # Review, 15.11.2026: an id with "|" broke the citation.
    found = pieces({"type": "CityJSON", "CityObjects": {"a|b": {"type": "Building"}}})

    assert found == [(Pointer(("CityObjects",)), "a|b/id: a|b\na|b/type: Building",
                      (("id", "a|b"), ("type", "Building")))]


def test_city_objects_that_are_not_an_object_are_damaged() -> None:
    with pytest.raises(ReadError, match="city.json has no object of CityObjects") as error:
        pieces({"type": "CityJSON", "CityObjects": []})

    assert error.value.kind == "damaged"


def test_resolve_follows_a_pointer_into_a_city_object() -> None:
    item = given(json.dumps(CITY), "city.json")

    assert CITYJSON.resolve(item, Pointer(("CityObjects", "a/b~c", "attributes", "use")), DEFAULTS) == "housing"
    assert CITYJSON.resolve(item, Pointer(("CityObjects", "nope")), DEFAULTS) is None
