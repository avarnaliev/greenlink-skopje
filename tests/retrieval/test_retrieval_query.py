"""What a question asks for: its words, its ID tokens and the files it names (package V1 plan, 15.11.2026)."""

import sqlite3

import pytest

from genai_skopje.retrieval.query import fts_match, parse_query
from retrievalfixtures import DEFAULTS, settings, source

SOURCES = (source("SRC_a", "trees-dataset-2026-06-23.csv"), source("SRC_b", "plan.csv"))


@pytest.mark.parametrize("text, ids", [
    ("What is the status of 1912/A1?", ("1912/a1",)),
    ("When was TPO453 made?", ("tpo453",)),
    ("Which zones changed on 2026-06-23 and in 2019?", ("2026-06-23", "2019")),
    ("Both 1912/A1 and 1912/a1, then TPO453.", ("1912/a1", "tpo453")),
    ("No identifier here.", ()),
])
def test_id_tokens_keep_slashes_and_hyphens_and_are_folded(text: str, ids: tuple[str, ...]) -> None:
    assert parse_query(text, (), DEFAULTS).ids == ids


def test_terms_are_folded_words_without_stop_words_or_repeats() -> None:
    query = parse_query("What is the Area of the area, in Скопје and СКОПЈЕ? x", (), DEFAULTS)

    assert query.terms == ("area", "скопје")
    assert query.text == "What is the Area of the area, in Скопје and СКОПЈЕ? x"


def test_an_id_token_is_also_cut_into_terms() -> None:
    assert parse_query("status 1912/A1", (), DEFAULTS).terms == ("status", "1912", "a1")


@pytest.mark.parametrize("count, kept", [(32, 32), (33, 32)])
def test_at_most_max_query_terms_are_kept(count: int, kept: int) -> None:
    words = " ".join(f"word{n}" for n in range(count))

    query = parse_query(words, (), DEFAULTS)

    assert len(query.terms) == kept and query.terms[-1] == f"word{kept - 1}"
    assert len(query.ids) == kept


def test_an_empty_question_is_an_empty_query() -> None:
    query = parse_query("", SOURCES, DEFAULTS)

    assert (query.terms, query.ids, query.mentioned) == ((), (), ())


@pytest.mark.parametrize("text, mentioned", [
    ("Which trees in plan.csv?", ("SRC_b",)),
    ("Which trees in PLAN.CSV?", ("SRC_b",)),
    ("Which trees in plan.csvx?", ()),
    ("Which trees in myplan.csv?", ()),
    ("Which trees in plan.csv.bak?", ()),
    ("Which trees in the plan?", ()),
    ("In trees-dataset-2026-06-23 which is oldest?", ("SRC_a",)),
    ("In trees-dataset-2026-06-23.csv and plan.csv?", ("SRC_a", "SRC_b")),
])
def test_a_named_file_is_found_whole_and_case_blind(text: str, mentioned: tuple[str, ...]) -> None:
    assert parse_query(text, SOURCES, DEFAULTS).mentioned == mentioned


@pytest.mark.parametrize("name, found", [("roads.csv", True), ("road.csv", False)])
def test_a_file_stem_counts_from_file_stem_min_chars(name: str, found: bool) -> None:
    sources = (source("SRC_r", name),)
    stem = name.removesuffix(".csv")

    assert parse_query(f"What does {stem} say?", sources, DEFAULTS).mentioned == (("SRC_r",) if found else ())


def test_two_sources_with_the_same_file_name_are_both_named() -> None:
    sources = (source("SRC_1", "SourceGuide.txt"), source("SRC_x", "plan.csv"), source("SRC_2", "SourceGuide.txt"))

    assert parse_query("See SourceGuide.txt", sources, DEFAULTS).mentioned == ("SRC_1", "SRC_2")


def test_dates_in_a_named_file_do_not_become_ids() -> None:
    query = parse_query("In trees-dataset-2026-06-23.csv, when was TPO453 made?", SOURCES, DEFAULTS)

    assert query.ids == ("tpo453",)
    assert query.mentioned == ("SRC_a",)


def test_stop_words_come_from_the_settings() -> None:
    assert parse_query("the area", (), settings(stop_words=())).terms == ("the", "area")
    assert parse_query("the area", (), settings(stop_words=("area",))).terms == ("the",)


def test_short_words_are_not_terms() -> None:
    assert parse_query("a bc d", (), settings(stop_words=(), min_word_chars=2)).terms == ("bc",)


def test_no_terms_make_no_match() -> None:
    assert fts_match(()) is None


SPECIAL = ['"', 'say "hi"', "*", "pre*", "^start", "col:value", "(open", "close)", "NEAR", "NEAR(a b)", "AND",
           "OR", "NOT", "-minus", "a - b", "{x}", "+", "Скопје"]


def test_every_term_is_quoted_so_fts5_never_reads_it_as_syntax() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE VIRTUAL TABLE t USING fts5(text, tokenize='unicode61 remove_diacritics 2')")
    connection.execute("INSERT INTO t VALUES ('near and or not start value скопје hi')")

    for term in SPECIAL:
        match = fts_match([term])
        assert match is not None
        connection.execute("SELECT rowid FROM t WHERE t MATCH ?", (match,)).fetchall()
    rows = connection.execute("SELECT rowid FROM t WHERE t MATCH ?", (fts_match(SPECIAL),)).fetchall()

    assert rows == [(1,)]
    assert fts_match(['say "hi"', "x"]) == '"say ""hi""" OR "x"'


def test_the_terms_of_a_question_with_fts5_syntax_run() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE VIRTUAL TABLE t USING fts5(text, tokenize='unicode61 remove_diacritics 2')")
    connection.execute("INSERT INTO t VALUES ('the zone near the river')")
    query = parse_query('Zone "NEAR" river* AND NOT (x:y) -z ^w?', (), DEFAULTS)

    assert connection.execute("SELECT rowid FROM t WHERE t MATCH ?", (fts_match(query.terms),)).fetchall() == [(1,)]


def test_a_source_without_a_file_name_is_never_named() -> None:
    assert parse_query("Which trees in plan.csv?", (source("SRC_e", ""),), DEFAULTS).mentioned == ()


@pytest.mark.parametrize("text, ids", [
    ("Which zones changed on 23.06.2026?", ("23.06.2026",)),
    ("Is the area 12.5 hectares?", ("12.5",)),
    ("Version 1.2. Then what?", ("1.2",)),
    ("It ended in 2019.", ("2019",)),
    ("Which release is v1.2.3?", ("v1.2.3",)),
    # A dot joins digit to digit only (review round 2, 15.11.2026).
    ("Решение бр.12-345/2 од 2020", ("12-345/2", "2020")),
    ("Permit No.12 is open", ("12",)),
    ("It ended in 2019.The next began", ("2019",)),
])
def test_dots_inside_a_token_keep_it_whole_and_a_final_dot_is_not_part_of_it(text: str, ids: tuple) -> None:
    assert parse_query(text, (), DEFAULTS).ids == ids


def test_a_word_before_a_dot_and_a_number_stays_a_word() -> None:
    assert "бр" in parse_query("Решение бр.12-345/2", (), DEFAULTS).terms


def test_value_grams_leave_out_a_named_file() -> None:
    grams = parse_query("In trees-dataset-2026-06-23.csv which oak?", SOURCES, DEFAULTS).grams

    assert "oak" in grams
    assert not {"2026", "06", "23", "csv", "trees", "dataset"} & set(grams)
