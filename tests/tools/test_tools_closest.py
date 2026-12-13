"""The closest labels an error gives back to the model, and the key two labels are compared by (#678 plan,
19.11.2026)."""

from difflib import SequenceMatcher

import pytest

from genai_skopje.tools.plan import closest_labels, label_key


@pytest.mark.parametrize(("text", "key"), [("  Total  energy ", "total energy"), ("Data|2024", "data 2024"),
                                           ("Pääkaupunkiseutu", "paakaupunkiseutu"), ("ŠKOPJE", "skopje"),
                                           ("Line\nbreak\tand tab", "line break and tab"), ("", "")])
def test_a_label_key_folds_case_spaces_bars_and_diacritics(text: str, key: str) -> None:
    assert label_key(text) == key


def test_the_closest_labels_come_best_first() -> None:
    assert closest_labels("Totl", ("Area", "Total", "Totals", "Tot"), 2) == ("Total", "Tot")


def test_equally_close_labels_keep_their_order() -> None:
    assert closest_labels("ab", ("ax", "ay", "az"), 3) == ("ax", "ay", "az")


def test_at_most_n_labels_and_each_once() -> None:
    labels = ("Total", "Total", "Totals", "Tot", "Area", "Areas")

    assert closest_labels("Total", labels, 3) == ("Total", "Totals", "Tot")
    assert len(closest_labels("x", labels, 5)) == 5
    assert closest_labels("x", labels, 0) == ()
    assert closest_labels("x", (), 5) == ()


def test_the_labels_are_compared_by_their_keys() -> None:
    # A label differing only in case or diacritics is the closest: 1.0 against the other's less.
    assert closest_labels("paakaupunkiseutu", ("Helsinki", "Pääkaupunkiseutu"), 1) == ("Pääkaupunkiseutu",)


def test_many_labels_are_ranked_without_comparing_each_in_full(monkeypatch: pytest.MonkeyPatch) -> None:
    # Review round 1 of 19.11.2026: 200,000 labels took 3.4 s; a label that cannot beat the n-th best is passed over.
    calls = []
    full = SequenceMatcher.ratio
    monkeypatch.setattr(SequenceMatcher, "ratio", lambda self: calls.append(1) or full(self))
    labels = ["Total"] + [f"x{number:05d}yyyyyyyyyy" for number in range(2000)]

    assert closest_labels("Total", labels, 3) == ("Total", "x00000yyyyyyyyyy", "x00001yyyyyyyyyy")
    assert len(calls) < 50


@pytest.mark.parametrize(("text", "key"), [("СКОПЈЕ", "скопје"), ("Ѓорче Петров", "горче петров"),
                                           ("Ќерка", "керка"), ("Ѕвезда", "ѕвезда"), ("Јужна", "јужна"),
                                           ("Йошкар", "иошкар")])
def test_a_label_key_folds_cyrillic(text: str, key: str) -> None:
    # ѓ and г, ќ and к fold together, as й and и: their marks are combining marks (review round 1, 19.11.2026).
    assert label_key(text) == key
