"""Sentence ranking and matching (invented sentences)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pytest

from genai_skopje.articles.passages import (
    best_sentences,
    fold,
    sentences_with,
    words,
)

EXAMPLE_STOP = ("the", "a", "of", "in", "is", "are", "to", "what", "was")
EXAMPLE_NEG = ("not", "no", "never", "don't", "did not")


@dataclass(frozen=True)
class S:
    text: str
    page: int


def test_fold_case_accents_and_dashes():
    assert fold("Café – Zürich—North−South ‐ x") == "cafe - zurich-north-south - x"
    assert fold("") == ""


def test_words_stop_words_and_numbers():
    assert words("The walk of 12.5 minutes", EXAMPLE_STOP) == ["walk", "12.5", "minut"]
    assert words("In 1,204 trips", ("IN",)) == ["1,204", "trip"]
    assert words("route h5n1b stops", ()) == ["rout", "h5n1b", "stop"]
    assert words("stop stops walk", ("stop",)) == ["walk"]


@pytest.mark.parametrize(
    ("raw", "stem"),
    [
        ("requirements", "requir"),
        ("stops", "stop"),
        ("stopped", "stop"),
        ("stopping", "stop"),
        ("travelled", "travel"),
        ("travels", "travel"),
        ("studies", "study"),
        ("classes", "class"),
        ("benches", "bench"),
        ("boxes", "box"),
        ("bus", "bus"),
        ("analysis", "analysis"),
        ("pass", "pass"),
        ("walking", "walk"),
        ("walked", "walk"),
        ("required", "requir"),
        ("require", "requir"),
        ("string", "string"),
        ("need", "need"),
        ("tool", "tool"),
        ("map", "map"),
        ("ties", "tie"),
    ],
)
def test_stemming(raw, stem):
    assert words(raw, ()) == [stem]


def test_best_sentences_orders_by_bm25_and_drops_zero():
    sentences = [
        S("The ramp is steep near the market.", 1),
        S("Buses stop at the market stop every ten minutes.", 2),
        S("Rain fell all week.", 3),
        S("Each stop has a shelter.", 4),
    ]
    got = best_sentences("Where do buses stop?", sentences, EXAMPLE_STOP + ("where", "do"), 10)
    assert [s.page for s, _ in got] == [2, 4]
    assert all(score > 0 for _, score in got)
    assert got[0][1] > got[1][1]
    assert best_sentences("Where do buses stop?", sentences, EXAMPLE_STOP + ("where", "do"), 1)[0][0].page == 2


def test_best_sentences_exact_score():
    sentences = [S("alpha beta", 1), S("gamma delta", 2), S("alpha alpha gamma gamma", 3)]
    got = best_sentences("alpha", sentences, (), 5)
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    avg = (2 + 2 + 4) / 3

    def bm(tf, dl):
        return idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dl / avg))

    assert [s.page for s, _ in got] == [3, 1]
    assert got[0][1] == pytest.approx(bm(2, 4))
    assert got[1][1] == pytest.approx(bm(1, 2))


def test_best_sentences_ties_keep_page_then_input_order():
    sentences = [S("tram stop here", 3), S("tram stop here", 1), S("tram stop here", 1)]
    got = best_sentences("tram", sentences, (), 5)
    assert [s for s, _ in got] == [sentences[1], sentences[2], sentences[0]]


def test_best_sentences_empty_cases():
    sentences = [S("tram stop", 1)]
    assert best_sentences("tram", sentences, (), 0) == []
    assert best_sentences("the of", sentences, EXAMPLE_STOP, 3) == []
    assert best_sentences("tram", [], (), 3) == []
    assert best_sentences("tram", [S("the of", 1)], EXAMPLE_STOP, 3) == []
    assert best_sentences("lake", sentences, (), 3) == []


def test_best_sentences_repeated_query_word_counts_once():
    sentences = [S("tram stop", 1), S("bus stop", 2)]
    once = best_sentences("tram", sentences, (), 2)
    twice = best_sentences("tram tram", sentences, (), 2)
    assert once == twice


def test_sentences_with_whole_token_numbers():
    sentences = [
        S("The rate was 12.5% overall.", 1),
        S("The rate was 12.5 [10.2–14.9] overall.", 1),
        S("The total was 112.5 units.", 2),
        S("The rate was 12.55 overall.", 2),
        S("It ended at 12.5.", 3),
        S("Values 12,5 appear.", 3),
        S("Code v12.5 appears.", 3),
        S("Range 3.12.5 appears.", 3),
        S("Spread 10.2-12.5 appears.", 4),
    ]
    got = sentences_with(["12.5"], sentences)
    assert [s.text for s in got] == [
        "The rate was 12.5% overall.",
        "The rate was 12.5 [10.2–14.9] overall.",
        "It ended at 12.5.",
        "Spread 10.2-12.5 appears.",
    ]


def test_sentences_with_all_numbers_needed_and_degenerate():
    sentences = [S("It was 41 and 7.5 here", 1), S("It was 41 only", 2)]
    assert sentences_with(["41", "7.5"], sentences) == [sentences[0]]
    assert sentences_with(["41"], sentences) == sentences
    assert sentences_with([], sentences) == []
    assert sentences_with([""], sentences) == []
    assert sentences_with(["9"], sentences) == []
