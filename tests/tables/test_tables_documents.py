import json

from genai_skopje.tables.base import TableLimits
from genai_skopje.tables.documents import documents_block, flatten_json
from tables.fixtures import METADATA_JSON, README_TEXT


def test_flatten_fixture_metadata():
    lines = flatten_json(METADATA_JSON)
    assert lines == [
        "title = Sample measurements",
        "fields[0].name = alpha", "fields[0].type = integer", "fields[0].unit = units",
        "fields[1].name = beta", "fields[1].type = integer", "fields[1].unit = units",
        "fields[2].name = scaled", "fields[2].type = number", "fields[2].unit = units",
        "scaling.divisor = 4", "scaling.applies_to = scaled",
        "record_count = 240",
    ]


def test_flatten_scalars_empty_containers_and_root_array():
    assert flatten_json('{"a": null, "b": true, "c": false, "d": 1.5, "e": {}, "f": [], "g": 1e3, "h": "x y"}') == [
        "a = null", "b = true", "c = false", "d = 1.5", "e = {}", "f = []", "g = 1000.0", "h = x y"]
    assert flatten_json('[{"k": 1}, [2, 3]]') == ["[0].k = 1", "[1][0] = 2", "[1][1] = 3"]
    assert flatten_json("{}") == []


def test_flatten_returns_none_for_text_scalars_and_damaged_json():
    assert flatten_json(README_TEXT) is None
    assert flatten_json("") is None
    assert flatten_json('{"a": 1') is None
    assert flatten_json("42") is None
    assert flatten_json('"text"') is None
    assert flatten_json('{"a": NaN}') is None
    assert flatten_json("[" * 100000 + "]" * 100000) is None  # too deep for the parser


def test_block_of_json_and_text_documents():
    block = documents_block([("meta.json", METADATA_JSON), ("README.md", README_TEXT)], TableLimits())
    assert block.startswith("== meta.json ==\ntitle = Sample measurements\n")
    assert "fields[0].name = alpha" in block and "scaling.divisor = 4" in block and "record_count = 240" in block
    assert "\n== README.md ==\nNotes on the two files\nThe column scaled is alpha divided by the constant 4.\n" in block
    assert block.endswith("The daily and hourly files should agree on their shared measures.")
    assert "[cut" not in block and "[left out" not in block


def test_block_without_documents_is_empty():
    assert documents_block([], TableLimits()) == ""


def test_each_document_is_cut_at_the_limit():
    limits = TableLimits(max_doc_chars=10)
    exact = documents_block([("a", "0123456789")], limits)
    assert exact == "== a ==\n0123456789"
    over = documents_block([("a", "0123456789X")], limits)
    assert over == "== a ==\n0123456789\n[cut: shown 10 of 11 characters]"
    flat = documents_block([("m", json.dumps({"key": "v" * 30}))], limits)
    assert flat == "== m ==\nkey = vvvv\n[cut: shown 10 of 36 characters]"


def test_whole_block_is_capped_and_left_out_documents_are_named():
    limits = TableLimits(max_doc_chars=100, max_docs_chars=40)
    docs = [("a", "x" * 10), ("b", "y" * 10), ("c", "z" * 10), ("d", "w")]
    # "== a ==\n" is 8 characters: each part is 18; two parts and the newline are 37 <= 40, the third makes 56
    block = documents_block(docs, limits)
    assert block == "== a ==\n" + "x" * 10 + "\n== b ==\n" + "y" * 10 + "\n[left out: c, d]"
    # exactly on the limit: 18 + 1 + 18 = 37 fits with max 37, but not with 36
    assert "== b ==" in documents_block(docs[:2], TableLimits(max_docs_chars=37))
    assert documents_block(docs[:2], TableLimits(max_docs_chars=36)).endswith("[left out: b]")


def test_first_document_too_big_is_left_out_alone():
    limits = TableLimits(max_doc_chars=100, max_docs_chars=5)
    assert documents_block([("a", "x" * 10)], limits) == "[left out: a]"
