"""The codetables family, round four: recognition needs a sure kind with a fact, `format` is general though it is a kind of
its own, and the boundaries of the limits (file size, small table, distinct cap, join share). Invented files only."""

from dataclasses import replace

import pytest
from codetablesfixtures import BENCHES, FILES, corpus_of, recognized, sentences, via_provider

from genai_skopje.families.provider import NotRecognized
from genai_skopje.codetables import recognized as recognized_module
from genai_skopje.codetables.menu import candidate_pairs
from genai_skopje.codetables.table import TableError, open_table


# A. recognition


def test_a_question_whose_parts_have_no_sure_kind_with_a_fact_is_not_recognised(tmp_path):
    with pytest.raises(NotRecognized) as error:
        via_provider(tmp_path, "Tell me about benches.csv.")
    assert error.value.code == "no_sure_facts"


def test_a_sure_kind_with_no_fact_is_not_enough(tmp_path):
    files = {"notes.csv": b"NAME;NOTE\nAlphabetical entry;a long first note\nSecond entry;another long note\n"}
    with pytest.raises(NotRecognized) as error:
        via_provider(tmp_path, "Split notes.csv by code.", files)
    assert error.value.code == "no_sure_facts"


def test_one_part_with_a_sure_kind_and_a_fact_is_enough(tmp_path):
    found = via_provider(tmp_path, "Tell me about benches.csv? Which encoding does benches.csv use?")
    assert found.sure_kinds("Which encoding does benches.csv use?") == ["format"]


def test_the_facts_found_in_recognition_are_not_computed_again(tmp_path, monkeypatch):
    calls = []
    original = recognized_module.facts_of_kind

    def counting(*args, **kwargs):
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(recognized_module, "facts_of_kind", counting)
    text = "Which encoding does benches.csv use?"
    found = via_provider(tmp_path, text)
    before = len(calls)
    limit = found.settings.answering.family_part_facts
    assert found.facts_for("format", text, None, limit) and len(calls) == before and "format" in calls


# B. format is one computation for any file or column


def test_format_answers_two_different_shapes_of_question_on_other_files(tmp_path):
    files = {"cafes.csv": "NAME;PRICE\nCafé;1,50\nBar;2,25\n".encode("cp1252")}
    first = "Which encoding does cafes.csv use?"
    found = via_provider(tmp_path, first, files)
    assert found.sure_kinds(first) == ["format"]
    assert sentences(found.facts_for("format", first, None, 4))[0].startswith(
        "cafes.csv does not decode as UTF-8 (the first invalid byte is at offset 14); it decodes completely as cp1252")
    second = "Does the PRICE column of cafes.csv write numbers with a decimal comma?"
    again = via_provider(tmp_path / "again", second, files)
    assert again.sure_kinds(second)[:1] == ["format"]
    assert ("PRICE: 2 of 2 values are a number with a comma followed by one or two digits, and 0 values have a comma "
            "followed by three digits; the first value '1,50' read with a decimal comma is 1.50") in sentences(
        again.facts_for("format", second, None, 4))[0]


# F. boundaries


def test_a_file_of_exactly_the_size_limit_is_read_and_one_byte_less_is_refused(tmp_path):
    path = tmp_path / "t.csv"
    path.write_bytes(BENCHES.encode())
    size = path.stat().st_size
    assert open_table(path, "S1", "t.csv", max_bytes=size).rows == 8
    with pytest.raises(TableError) as error:
        open_table(path, "S1", "t.csv", max_bytes=size - 1)
    assert error.value.code == "too_large"


def test_a_table_of_exactly_the_small_setting_is_small_and_one_more_record_makes_it_big(tmp_path):
    corpus = corpus_of(tmp_path, {"benches.csv": BENCHES.encode()}, codetables_small_table_rows=8)
    assert corpus.small(corpus.tables[0]) and list(corpus.rows) == ["S1"]
    big = corpus_of(tmp_path / "big", {"benches.csv": BENCHES.encode()}, codetables_small_table_rows=7)
    assert not big.small(big.tables[0]) and big.rows == {}


def test_a_column_with_exactly_the_cap_of_distinct_values_is_listed_and_one_more_is_not(tmp_path):
    path = tmp_path / "t.csv"
    path.write_bytes(BENCHES.encode())
    assert open_table(path, "S1", "t.csv", distinct_cap=3, max_bytes=10**6).profiles["DISTRICT"].distinct == 3
    over = open_table(path, "S1", "t.csv", distinct_cap=2, max_bytes=10**6)
    assert over.profiles["DISTRICT"].distinct is None and over.profiles["DISTRICT"].values == ()


def test_two_columns_that_share_exactly_the_join_share_are_a_pair_and_a_little_more_is_asked_otherwise(tmp_path):
    files = {"left.csv": b"ITEM_REF;X\n1;a\n2;b\n3;c\n4;d\n", "right.csv": b"ITEM_REF;Y\n3;a\n4;b\n5;c\n6;d\n"}
    corpus = corpus_of(tmp_path, files, codetables_small_table_rows=0)
    left, right = corpus.tables
    cfg = corpus.settings
    assert cfg.codetables_join_min_share == 0.5
    assert candidate_pairs(left, right, cfg) == [("ITEM_REF", "ITEM_REF")]
    assert candidate_pairs(left, right, replace(cfg, codetables_join_min_share=0.51)) == []


def test_the_fixture_files_stay_what_the_boundary_tests_count():
    assert len(BENCHES.splitlines()) == 9 and FILES and recognized
