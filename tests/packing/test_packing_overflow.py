"""What does not fit the pack (package V2 plan, step 9, 16.11.2026): the hits round-robin by source, a long piece cut
around the question's words, the rest dropped and counted; the guides apart."""

from pathlib import Path

import pytest

from genai_skopje.locators import Line
from genai_skopje.packing import pack
from genai_skopje.packing.overflow import _joined, _windows, cut_around, fit_prefix
from genai_skopje.readers import Chunk, Piece
from genai_skopje.retrieval.guides import Guide
from packingfixtures import COUNTING, hit, question, result, settings, src, store

A, B = src("SRC_a", "a.txt"), src("SRC_b", "b.txt")
SOURCES = {"SRC_a": A, "SRC_b": B}
LISTED = "S1 = a.txt (text)\nS2 = b.txt (text)\n"


def packed(tmp_path: Path, hits: list, limits=COUNTING, guides: tuple[Guide, ...] = ()):
    q = question(("SRC_a", "SRC_b"))
    with store(tmp_path) as opened:
        return pack(q, result(q, SOURCES, hits, guides=guides), SOURCES, store=opened, settings=limits)


def test_hits_are_taken_round_robin_by_source(tmp_path: Path) -> None:
    hits = [hit(A, Piece(Line(1), "a1")), hit(A, Piece(Line(2), "a2")), hit(A, Piece(Line(3), "a3")),
            hit(B, Piece(Line(1), "b1")), hit(B, Piece(Line(2), "b2"))]

    texts = [label.text for label in packed(tmp_path, hits).labels.values()]

    assert texts == ["a1", "b1", "a2", "b2", "a3"]


def test_a_long_piece_is_cut_around_the_words_of_the_question(tmp_path: Path) -> None:
    text = "x" * 300 + " the oak tree " + "y" * 300
    limits = settings(piece_max_tokens=60, cut_window_chars=20)

    pack_ = packed(tmp_path, [hit(A, Piece(Line(7), text), matched=("oak",))], limits)

    label = pack_.labels["E1"]
    assert label.text == "…" + text[295:318] + "…" and "oak" in label.text
    assert pack_.evidence_text == f"[E1] S1 a.txt, line 7\n{label.text}\n"
    assert (pack_.counts.cut, pack_.counts.included) == (1, 1)


def test_windows_around_several_words_are_joined_and_merged(tmp_path: Path) -> None:
    text = "oak " + "x" * 100 + " elm ash " + "y" * 100
    limits = settings(piece_max_tokens=60, cut_window_chars=20)

    label = packed(tmp_path, [hit(A, Piece(Line(1), text), matched=("ash", "elm", "oak"))], limits).labels["E1"]

    assert label.text == text[:13] + "…" + text[95:122] + "…"


def test_windows_stop_at_the_piece_limit(tmp_path: Path) -> None:
    text = "oak " + "x" * 100 + " elm " + "y" * 100
    limits = settings(piece_max_tokens=20, cut_window_chars=20)

    label = packed(tmp_path, [hit(A, Piece(Line(1), text), matched=("oak", "elm"))], limits).labels["E1"]

    assert label.text == text[:13] + "…"


def test_a_long_piece_without_the_words_keeps_its_start(tmp_path: Path) -> None:
    limits = settings(piece_max_tokens=10, cut_window_chars=40)

    label = packed(tmp_path, [hit(A, Piece(Line(1), "abcdefghij" * 5))], limits).labels["E1"]

    assert label.text == "abcdefghi…"


def test_exactly_the_limit_fits_and_one_token_over_drops_a_piece_while_a_smaller_one_fits(tmp_path: Path) -> None:
    first, second = "[E1] S1 a.txt, line 1\n" + "1" * 20 + "\n", "[E2] S2 b.txt, line 1\n" + "2" * 20 + "\n"
    hits = [hit(A, Piece(Line(1), "1" * 20)), hit(B, Piece(Line(1), "2" * 20)), hit(A, Piece(Line(2), "3"))]
    exact = len(LISTED) + len(first) + len(second)

    fits = packed(tmp_path, hits[:2], settings(evidence_max_tokens=exact))
    over = packed(tmp_path, hits, settings(evidence_max_tokens=exact - 1))

    assert fits.evidence_text == first + second and fits.counts.evidence_tokens == exact
    assert over.evidence_text == first + "[E2] S1 a.txt, line 2\n3\n"
    assert (over.counts.included, over.counts.dropped) == (2, 1)


def test_the_guides_do_not_use_the_evidence_budget(tmp_path: Path) -> None:
    first = "[E1] S1 a.txt, line 1\n" + "1" * 20 + "\n"
    guide = Guide("SRC_a", "a.txt", True, (Chunk("SRC_a", "a.txt", Piece(Line(9), "g" * 500)),))

    pack_ = packed(tmp_path, [hit(A, Piece(Line(1), "1" * 20))],
                   settings(evidence_max_tokens=len(LISTED) + len(first)), guides=(guide,))

    assert pack_.evidence_text == first and "G1" in pack_.labels


# The boundaries of the cut (review round 6, 16.11.2026: mutants of every comparison and whole number).

def test_a_text_that_fits_exactly_is_kept_whole() -> None:
    assert fit_prefix("abcdef", 6, str, COUNTING) == "abcdef"
    assert fit_prefix("abcdef", 5, str, COUNTING) == "abcd…"


def test_when_only_the_cut_mark_fits_the_start_is_empty() -> None:
    assert fit_prefix("abc", 1, str, COUNTING) == "…"
    assert fit_prefix("abc", 0, str, COUNTING) is None


def test_the_longest_start_is_found_when_the_mark_costs_less_than_the_last_character() -> None:
    # A digit is a whole token and "…" a part of one: all but the last digit, with the mark, fits.
    assert fit_prefix("aaaaaa1", 2, str, settings(chars_per_token=3.5)) == "aaaaaa…"


def test_windows_that_touch_are_merged() -> None:
    # "a" gives (0, 5) and "b" (5, 10) at a width of 4: one window, no mark between them.
    assert _windows("xxaxxxxbxx", ["a", "b"], 4) == [(0, 10)]
    assert _windows("xxaxxxxxbxx", ["a", "b"], 4) == [(0, 5), (6, 11)]


def test_a_window_inside_the_last_one_keeps_its_end() -> None:
    # "q" (0, 3); "alphabetical" (9, 25) holds the window of "b" (14, 19).
    assert _windows("q          alphabetical zz", ["q", "alphabetical", "b"], 4) == [(0, 3), (9, 25)]


@pytest.mark.parametrize("windows, expected", [([(1, 3)], "…bc…"), ([(0, 2), (4, 6)], "ab…ef"), ([(0, 6)], "abcdef")])
def test_the_marks_of_joined_windows_are_where_text_is_left_out(windows: list, expected: str) -> None:
    assert _joined("abcdef", windows) == expected


@pytest.mark.parametrize("matched, limit, expected", [
    # The whole text at exactly the limit is kept; one under, its window.
    (["e"], 10, "abcdefghij"), (["e"], 9, "…def…"),
    # Two windows at exactly the limit are both kept.
    (["b", "i"], 7, "abc…hij"), (["b", "i"], 6, "abc…"),
    # Not even the first window fits: the text from that window's start, with its mark from 1 on.
    (["b", "i"], 3, "ab…"), (["c"], 4, "…bc…"),
])
def test_a_long_piece_is_cut_exactly_at_its_limit(matched: list, limit: int, expected: str) -> None:
    assert cut_around("abcdefghij", matched, settings(piece_max_tokens=limit, cut_window_chars=2)) == expected
