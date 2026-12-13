"""Search in one source: each list ranks the pieces its own way, and the fusion weighs them (package V1 plan,
15.11.2026)."""

from pathlib import Path

import pytest

from genai_skopje.locators import Lines, Row
from genai_skopje.readers import Piece
from genai_skopje.retrieval import search
from genai_skopje.retrieval.index import build_index, open_index
from genai_skopje.retrieval.query import parse_query
from genai_skopje.retrieval.search import ExactMatch, bm25, by_id, exact, scan
from retrievalfixtures import DEFAULTS, settings


def row(n: int, **fields: object) -> Piece:
    return Piece(Row(n), "\n".join(f"{k}: {v}" for k, v in fields.items()), tuple(fields.items()))


@pytest.fixture
def index_of(tmp_path: Path):
    opened = []

    def make(pieces: list[Piece], **changes: object):
        path = tmp_path / f"{len(opened)}.sqlite"
        build_index(iter(pieces), path, settings(**changes))
        opened.append(open_index(path))
        return opened[-1]

    yield make
    for index in opened:
        index.close()


def ask(text: str, **changes: object):
    return parse_query(text, (), settings(**changes))


def test_value_grams_are_word_runs_longest_first_without_bare_stop_words() -> None:
    query = ask("Trees in Gazi Baba?", value_ngram_max=2)

    assert query.grams == ("trees in", "in gazi", "gazi baba", "trees", "gazi", "baba")
    assert ask("x", value_ngram_max=2).grams == ()


def test_an_id_is_found_exactly(index_of) -> None:
    index = index_of([row(1, reference="1912/A1", status="Approved"), row(2, reference="1912/A2", status="Open")])

    assert exact(index, ask("What is the status of 1912/A1?"), DEFAULTS) == [ExactMatch(1, "reference", True)]


def test_a_key_like_field_comes_before_another_field_with_the_same_value(index_of) -> None:
    pieces = [row(n, reference=f"TPO{n}", note="TPO453" if n == 3 else f"note {n % 2}") for n in range(1, 40)]
    pieces.append(row(40, reference="TPO453", note="x"))
    index = index_of(pieces)

    assert exact(index, ask("When was TPO453 made?"), DEFAULTS) == [ExactMatch(40, "reference", True),
                                                                    ExactMatch(3, "note", False)]


def test_a_value_with_fewer_candidates_comes_first(index_of) -> None:
    pieces = [row(n, zone="Centar" if n <= 5 else "Aerodrom", code=f"C{n}") for n in range(1, 21)]
    index = index_of(pieces)

    found = exact(index, ask("Plots of Aerodrom and Centar"), DEFAULTS)

    assert [m.piece_id for m in found] == [1, 2, 3, 4, 5] + list(range(6, 21))


@pytest.mark.parametrize("count, kept", [(3, True), (4, False)])
def test_a_value_with_more_than_exact_max_candidates_is_dropped(index_of, count: int, kept: bool) -> None:
    index = index_of([row(n, zone="Centar", code=f"C{n}") for n in range(1, count + 1)])

    found = exact(index, ask("Plots in Centar"), settings(exact_max_candidates=3))

    assert len(found) == (count if kept else 0)


def test_quotes_and_fts5_syntax_in_the_question_are_harmless(index_of) -> None:
    index = index_of([row(1, reference="A1", text='say "hi"')])
    query = ask('What does "A1" NEAR(say hi) say*? -x ^y')

    assert [m.piece_id for m in exact(index, query, DEFAULTS)] == [1]
    assert by_id(index, query, DEFAULTS) == [1] and bm25(index, query, DEFAULTS) == [1]


def test_by_id_finds_the_id_in_the_text_and_as_a_phrase(index_of) -> None:
    index = index_of([Piece(Lines(1, 2), "Zone 1/T6 is approved."), Piece(Lines(3, 4), "Zone 2/T6 waits."),
                      Piece(Lines(5, 6), "Both 1/T6 and 2/T6 are listed.")])

    assert by_id(index, ask("Compare 1/T6 and 2/T6"), DEFAULTS) == [3, 1, 2]
    assert by_id(index, ask("No id"), DEFAULTS) == []


def test_an_id_in_more_pieces_than_exact_max_candidates_ranks_nothing(index_of) -> None:
    index = index_of([Piece(Lines(n, n), f"In 2019 item {n}.") for n in range(1, 5)])

    assert by_id(index, ask("In 2019"), settings(exact_max_candidates=3)) == []
    assert len(by_id(index, ask("In 2019"), settings(exact_max_candidates=4))) == 4


def test_bm25_ranks_up_to_bm25_candidates(index_of) -> None:
    index = index_of([Piece(Lines(n, n), "oak tree" if n == 7 else f"tree number {n}") for n in range(1, 11)])

    assert bm25(index, ask("oak tree"), DEFAULTS)[0] == 7
    assert len(bm25(index, ask("oak tree"), settings(bm25_candidates=3))) == 3
    assert bm25(index, ask("the"), DEFAULTS) == []


# The scan of a large source (scan_on_miss, off by default: decision of 15.11.2026).

def large(index_of, count: int = 10):
    pieces = [row(n, reference=f"R{n}", remark=f"see AB-{n}" if n in (4, 6, 8) else "nothing") for n in
              range(1, count + 1)]
    return index_of(pieces, full_index_max_pieces=3)


def test_scan_finds_an_id_of_a_non_key_column_in_a_large_source(index_of) -> None:
    index = large(index_of)
    query = ask("Which row mentions AB-6?")

    assert not index.full and exact(index, query, DEFAULTS) == []
    assert scan(index, query, settings(scan_on_miss=True)) == [6]


def test_scan_stops_at_scan_max_hits(index_of) -> None:
    index = large(index_of)
    query = ask("Rows with AB-4 AB-6 AB-8")

    assert scan(index, query, settings(scan_on_miss=True, scan_max_hits=2)) == [4, 6]
    assert scan(index, query, settings(scan_on_miss=True, scan_max_hits=3)) == [4, 6, 8]


def test_scan_stops_without_error_when_its_time_is_up(index_of, monkeypatch: pytest.MonkeyPatch) -> None:
    index = large(index_of)
    clock = iter(range(100))
    monkeypatch.setattr(search.time, "monotonic", lambda: next(clock))

    # Started at 0; pieces 1-5 are read at 1-5, piece 6 at 6 is past the 5 seconds.
    assert scan(index, ask("Rows with AB-4 AB-6 AB-8"), settings(scan_on_miss=True, scan_max_seconds=5)) == [4]


def test_scan_is_off_by_default_and_never_runs_on_a_full_source(index_of) -> None:
    query = ask("Which row mentions AB-6?")

    assert scan(large(index_of), query, DEFAULTS) == []
    full = index_of([row(n, remark=f"see AB-{n}") for n in range(1, 10)])
    assert scan(full, query, settings(scan_on_miss=True)) == []


def test_scan_looks_only_for_ids_without_an_exact_hit(index_of) -> None:
    index = large(index_of)

    assert scan(index, ask("Which row is R4?"), settings(scan_on_miss=True)) == []
    assert scan(index, ask("Which row?"), settings(scan_on_miss=True)) == []


def test_scan_matches_whole_id_tokens_only(index_of) -> None:
    pieces = [row(n, reference=f"R{n}", remark="see AB-60" if n == 2 else "see AB-6" if n == 5 else "x")
              for n in range(1, 8)]
    index = index_of(pieces, full_index_max_pieces=3)

    assert scan(index, ask("Which row mentions AB-6?"), settings(scan_on_miss=True)) == [5]
