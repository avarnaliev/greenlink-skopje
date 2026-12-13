import json

import pytest

from genai_skopje.locators import Feature, Pointer
from genai_skopje.readers import ReadError
from genai_skopje.readers.jsondoc import GEOJSON, JSON
from genai_skopje.readers.jsonstream import incomplete, top_level_type
from readerfixtures import DEFAULTS, given, settings

# Small blocks and a small buffer, and a size limit that sends every file to the stream. The window still shows
# the top-level "type", which decides whether a large file is streamed (15.11.2026).
STREAMED = settings(max_json_bytes=10, sniff_bytes=64, json_stream_buffer_bytes=400)
TRICKY = 'a ] "features": [ \\" } { , ~'
COLLECTION = {"type": "FeatureCollection", "name": "zones", "features": [
    {"type": "Feature", "id": i, "properties": {"note": TRICKY, "n": i}, "geometry": {
        "type": "Point", "coordinates": [21.4 + i, 41.9]}} for i in range(5)], "crs": {"name": "EPSG:4326"},
    "bbox": [21, 41, 26, 42]}


def read(data: str, spec=GEOJSON, chosen=STREAMED, name: str = "zones.geojson") -> list:
    return [(p.locator, p.text, p.fields) for p in spec.read(given(data, name), chosen)]


def test_a_streamed_collection_gives_the_same_pieces_as_one_read_whole() -> None:
    data = json.dumps(COLLECTION)

    streamed = read(data)

    assert streamed == read(data, chosen=DEFAULTS)
    assert [p[0] for p in streamed] == [Feature(n) for n in range(1, 6)] + [Pointer()]
    assert TRICKY in streamed[0][1]


def test_a_streamed_array_of_records_gives_the_same_pieces_as_one_read_whole() -> None:
    data = json.dumps([{"id": i, "note": TRICKY} for i in range(4)], indent=2)

    assert read(data, JSON, name="r.json") == read(data, JSON, DEFAULTS, "r.json")


@pytest.mark.parametrize("block", range(2, 9))
def test_a_number_cut_by_a_block_anywhere_is_read_whole(block: int) -> None:
    # Blocks of 2 to 8 characters cut the numbers after a digit, after "." and after "e" (review, 15.11.2026).
    data = "[123456789, 21.5, 12e5, -0.25E-3, 7]"
    whole = read(data, JSON, DEFAULTS, "r.json")

    assert read(data, JSON, settings(max_json_bytes=1, sniff_bytes=block), "r.json") == whole
    assert whole == [(Pointer(()), "0: 123456789\n1: 21.5\n2: 1200000.0\n3: -0.00025\n4: 7", ())]


@pytest.mark.parametrize("data", ['[{"a": 1}, 2, [3]]', '[1, 2, {"b": [4, {"c": 5}]}, "x", null, [[6]]]',
                                  '[[1, 2], [3]]'], ids=["record-value-array", "mixed", "arrays"])
def test_a_streamed_array_that_is_not_only_records_gives_the_same_pieces_as_one_read_whole(data: str) -> None:
    # One rule for both: the same fact gets the same citation whatever the file size (decision of 15.11.2026).
    assert read(data, JSON, name="r.json") == read(data, JSON, DEFAULTS, "r.json")


def test_a_truncated_collection_gives_its_whole_features_then_is_damaged() -> None:
    data = json.dumps(COLLECTION)
    cut = data[:data.index('{"type": "Feature", "id": 3')] + '{"type": "Feature", "id": 3, "prop'
    pieces = GEOJSON.read(given(cut, "z.geojson"), STREAMED)

    assert [next(pieces).locator for _ in range(3)] == [Feature(1), Feature(2), Feature(3)]
    with pytest.raises(ReadError, match="z.geojson is cut off or not valid JSON") as error:
        next(pieces)
    assert error.value.kind == "damaged"


@pytest.mark.parametrize("text, cut", [
    ('{"a": tr', True), ('{"a": 1.', True), ("[1e", True), ("[-", True), ('{"a', True), ('{"a": "x\\u00', True),
    ("{", True), ("[1, ", True), ('{"a": nul', True),
    ('{"a": tru}', False), ('{"a" 1}', False), ("[1 2]", False), ('{"a": "\\u12zz"}', False), ("[1, x]", False)])
def test_a_text_cut_too_early_is_told_from_bad_json(text: str, cut: bool) -> None:
    with pytest.raises(json.JSONDecodeError) as error:
        json.loads(text)

    assert incomplete(error.value, text) is cut


def test_a_corruption_in_the_middle_of_a_stream_is_damaged_not_too_large() -> None:
    # Review, 15.11.2026: "tru}" was read as a value that only needs more text, until the buffer was full.
    # Many features after the bad one: waiting for more text would fill the 400-character buffer.
    many = COLLECTION | {"features": COLLECTION["features"] * 4}
    data = json.dumps(many).replace('"n": 3', '"n": tru', 1)
    pieces = GEOJSON.read(given(data, "z.geojson"), STREAMED)

    assert [next(pieces).locator for _ in range(3)] == [Feature(1), Feature(2), Feature(3)]
    with pytest.raises(ReadError, match="z.geojson is cut off or not valid JSON") as error:
        next(pieces)
    assert error.value.kind == "damaged"


@pytest.mark.parametrize("data", ['{"type": "FeatureCollection", "features": [1]}',
                                  '{"type": "FeatureCollection", "features": {"a": 1}}',
                                  '{"type": "FeatureCollection", "features": [] x',
                                  '{"type": "FeatureCollection", "features": [] } x',
                                  '{"type": "FeatureCollection" "features": []}',
                                  '{"type": "FeatureCollection", 5: []}',
                                  '[1 2]', "[" * 50000 + "]" * 50000],
                         ids=["feature-not-an-object", "features-not-an-array", "no-comma-or-brace",
                              "text-after-the-end", "no-colon", "key-not-a-string", "array-without-comma",
                              "recursion"])
def test_a_malformed_stream_is_damaged(data: str) -> None:
    with pytest.raises(ReadError) as error:
        read(data, chosen=settings(max_json_bytes=10, sniff_bytes=64))

    assert error.value.kind == "damaged"


def test_a_value_nested_deeper_than_the_limit_is_damaged() -> None:
    chosen = settings(max_json_bytes=10, max_json_depth=3)

    with pytest.raises(ReadError, match="nested deeper than 3") as error:
        read('[{"a": {"b": [1]}}]', JSON, chosen, "r.json")

    assert error.value.kind == "damaged"


@pytest.mark.parametrize("data", ['{"type": "Topology", "objects": {}}', '{"features": [], "type": "Feature"}',
                                  '"just a long string"'], ids=["other-object", "single-feature", "scalar"])
def test_large_json_that_is_not_a_collection_or_an_array_is_too_large(data: str) -> None:
    with pytest.raises(ReadError, match="over the limit of 10 for reading it whole") as error:
        read(data)

    assert error.value.kind == "too_large"


def test_resolve_in_a_large_file_is_too_large() -> None:
    # Resolving by streaming is not part of package B1a (15.11.2026).
    with pytest.raises(ReadError) as error:
        GEOJSON.resolve(given(json.dumps(COLLECTION), "z.geojson"), Feature(1), STREAMED)

    assert error.value.kind == "too_large"


def test_one_feature_bigger_than_the_buffer_is_too_large() -> None:
    big = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"x": "y" * 500}}]}

    with pytest.raises(ReadError, match="z.geojson has a value over 400 characters") as error:
        read(json.dumps(big), name="z.geojson")

    assert error.value.kind == "too_large"


@pytest.mark.parametrize("text, kind", [
    ('{"type": "FeatureCollection", "features": [', "FeatureCollection"),
    ('{"name": "a \\" type", "crs": {"type": "x"}, "type": "CityJSON"', "CityJSON"),
    # Escapes decide where a string ends: a backslash before the closing quote, a quote after "{", a quote inside
    # the value (review, 15.11.2026: these fail when the regex forgets escapes).
    ('{"a": "x\\\\", "type": "CityJSON"}', "CityJSON"), ('{"a": "{\\"", "type": "CityJSON"}', "CityJSON"),
    ('{"type": "Feat\\"ure"}', 'Feat"ure'),
    ('{"features": [{"type": "Feature"}], "type": "FeatureCollection"}', "FeatureCollection"),
    ('{"data": {"type": "Feature"}}', None), ('[{"type": "Feature"}]', None), ('{"type": 5}', None),
    ('{"type": "Feat', None)],
    ids=["first", "after-nested-type", "escaped-backslash", "escaped-quote-after-brace", "escaped-quote-in-type",
         "after-the-features", "nested-only", "array", "not-a-string", "cut"])
def test_the_top_level_type_is_read_from_the_start_of_the_text(text: str, kind: str | None) -> None:
    assert top_level_type(text) == kind
