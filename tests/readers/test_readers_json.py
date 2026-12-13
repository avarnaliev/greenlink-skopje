import codecs
import json

import pytest

from genai_skopje.locators import Key, Line, LocatorError, Pointer
from genai_skopje.readers import Chunk, Piece, ReadError
from genai_skopje.readers.jsondoc import JSON
from readerfixtures import DEFAULTS, given, settings

DOC = {"records": [{"id": 1, "name": "Oak", "info": {"city": "Skopje"}}, {"id": 2, "name": "Elm", "info": {}}],
       "meta": {"source": "city", "year": 2024, "open": True, "tags": ["a", "b"]}}


def pieces(data: object, **changes: object) -> list[tuple[object, str, tuple]]:
    raw = data if isinstance(data, bytes) else json.dumps(data).encode()
    return [(p.locator, p.text, p.fields) for p in JSON.read(given(raw, "data.json"), settings(**changes))]


def test_an_array_of_records_gives_a_piece_per_record() -> None:
    assert pieces([{"name": "Oak", "h": 12}, {"name": "Elm", "h": None}]) == [
        (Pointer(("0",)), "name: Oak\nh: 12", (("name", "Oak"), ("h", 12))),
        (Pointer(("1",)), "name: Elm\nh: null", (("name", "Elm"), ("h", None)))]


def test_other_objects_give_their_leaves_grouped_by_parent() -> None:
    assert pieces(DOC) == [
        (Pointer(("records", "0")), "id: 1\nname: Oak\ninfo/city: Skopje", (("id", 1), ("name", "Oak"))),
        (Pointer(("records", "1")), "id: 2\nname: Elm", (("id", 2), ("name", "Elm"))),
        (Pointer(("meta",)), "source: city\nyear: 2024\nopen: true", ()),
        (Pointer(("meta", "tags")), "0: a\n1: b", ())]


AWKWARD = {"a|b": {"c": 1}, "name ": {"d": 2}, "x": {"line\nbreak": {"e": 3}}, "bad|key": [{"id": 1}]}


def test_a_key_that_cannot_be_cited_is_cited_by_the_nearest_citable_parent_with_its_path() -> None:
    # A key with "|", a line break or spaces at its ends would break the evidence line (review, 15.11.2026).
    found = pieces(AWKWARD)

    assert found == [(Pointer(()), "a|b/c: 1", ()), (Pointer(()), "name /d: 2", ()),
                     (Pointer(("x",)), "line\nbreak/e: 3", ()), (Pointer(()), "bad|key/0/id: 1", (("id", 1),))]
    for locator, _, _ in found:
        assert Chunk("SRC_a", "data.json", Piece(locator, "x")).citation.startswith("data.json, ")
        assert JSON.resolve(given(json.dumps(AWKWARD), "data.json"), locator, DEFAULTS)


def test_an_array_is_read_item_by_item_in_order() -> None:
    # An object is a record; a run of values is cited by the array with their indexes; an array goes deeper. The
    # stream reads a large array by the same rule (decision of 15.11.2026).
    assert pieces([{"a": 1}, 2, "x", [3], 4]) == [
        (Pointer(("0",)), "a: 1", (("a", 1),)), (Pointer(()), "1: 2\n2: x", ()), (Pointer(("3",)), "0: 3", ()),
        (Pointer(()), "4: 4", ())]


def test_a_document_that_is_one_value_is_the_top_level() -> None:
    assert pieces("Skopje") == [(Pointer(()), "Skopje", ())]


def test_a_long_record_is_split_into_pieces_of_the_same_pointer() -> None:
    assert [(p[0], p[1]) for p in pieces([{"a": "xxxx", "b": "yyyy"}], max_chunk_chars=8)] == [
        (Pointer(("0",)), "a: xxxx"), (Pointer(("0",)), "b: yyyy")]


def test_a_byte_order_mark_is_allowed() -> None:
    assert pieces(codecs.BOM_UTF8 + b'{"a": 1}') == [(Pointer(()), "a: 1", ())]


@pytest.mark.parametrize("data, message", [
    (b'{"a": }', "data.json is not valid JSON"), (b"", "data.json is empty"), (b" \n ", "data.json is empty"),
    (b"[[[[1]]]]", "data.json is nested deeper than 3"), (b"[" * 100000 + b"]" * 100000, "nested too deeply"),
], ids=["invalid", "empty", "white-space", "deeper-than-the-limit", "recursion"])
def test_json_that_cannot_be_read_is_damaged(data: bytes, message: str) -> None:
    with pytest.raises(ReadError, match=message) as error:
        pieces(data, max_json_depth=3)

    assert error.value.kind == "damaged"


def test_json_exactly_at_the_depth_limit_is_read() -> None:
    assert pieces(b"[[[1]]]", max_json_depth=3) == [(Pointer(("0", "0")), "0: 1", ())]


def test_json_over_the_size_limit_is_too_large() -> None:
    with pytest.raises(ReadError, match="data.json has 9 bytes, over the limit of 8 for reading it whole") as error:
        pieces(b'{"a": 12}', max_json_bytes=8)

    assert error.value.kind == "too_large"


@pytest.mark.parametrize("locator, text", [
    (Pointer(("records", "0", "info", "city")), "Skopje"), (Pointer(("meta", "open")), "true"),
    (Pointer(("meta", "tags")), '["a", "b"]'), (Pointer(("records", "5")), None), (Pointer(("records", "01")), None),
    (Pointer(("records", "x")), None), (Pointer(("nope",)), None), (Pointer(("meta", "year", "x")), None),
    (Key("name", "Elm"), "id: 2\nname: Elm"), (Key("id", "2"), "id: 2\nname: Elm"), (Key("name", "Ash"), None),
    (Line(1), None)],
    ids=["leaf", "boolean", "array", "out-of-range", "leading-zero", "not-an-index", "absent", "below-a-leaf",
         "key", "key-number", "key-absent", "other-form"])
def test_resolve_follows_a_pointer_or_finds_a_record(locator: object, text: str | None) -> None:
    assert JSON.resolve(given(json.dumps(DOC), "data.json"), locator, DEFAULTS) == text


def test_resolve_reads_escaped_pointer_tokens() -> None:
    assert JSON.resolve(given('{"a/b": {"m~n": 1}}', "d.json"), Pointer(("a/b", "m~n")), DEFAULTS) == "1"


def test_a_key_in_a_document_with_two_record_arrays_is_ambiguous() -> None:
    doc = {"trees": [{"id": 1}], "parks": [{"id": 1}]}

    with pytest.raises(LocatorError, match="d.json: the key is ambiguous: the document has 2 arrays of") as error:
        JSON.resolve(given(json.dumps(doc), "d.json"), Key("id", "1"), DEFAULTS)

    assert "id=1" not in str(error.value)


def test_a_key_in_a_document_without_records_resolves_to_nothing() -> None:
    assert JSON.resolve(given('{"id": 1}', "d.json"), Key("id", "1"), DEFAULTS) is None
