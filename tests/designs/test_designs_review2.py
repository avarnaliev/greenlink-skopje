"""Second review of the analysis kinds: ratios of settings, the verb "means", very many decimals, long lists, words that
mis-route."""

from pathlib import Path

import pytest

from genai_skopje.designs.entities import mentions
from genai_skopje.designs.words import words
from designs.designsfixtures import facts, recognize
from designs.test_designs_analysis import csv_design

W = words()


def test_a_ratio_of_two_features_on_a_row_is_arithmetic_and_a_true_span_still_groups(tmp_path: Path) -> None:
    for text in ("In row 4, what is the ratio of F4 to F2?", "Give the proportion of F4 to F3 for row 5."):
        _, rec = recognize(tmp_path, text)
        assert mentions(rec.design, text, W).spans == ()
        assert rec.sure_kinds(text)[0] == "arithmetic"
    first = facts(rec, "arithmetic", text)[0]
    assert first.sentence == "On row 5, F4 (Duct Width) (7) divided by F3 (Spacing Ratio) (5) is 1.4000."
    span = "Group the runs by F1 to F3."
    _, rec = recognize(tmp_path, span)
    assert rec.sure_kinds(span)[0] == "structure"
    assert mentions(rec.design, span, W).spans == ("F1", "F2", "F3")
    row = "For row 4, group the runs by F1 to F3."
    _, rec = recognize(tmp_path, row)
    assert rec.sure_kinds(row)[:2] == ["arithmetic", "structure"]


def test_the_verb_means_is_not_a_mean(tmp_path: Path) -> None:
    text = "What does F2 mean?"
    _, rec = recognize(tmp_path, text)
    assert rec.sure_kinds(text)[0] == "catalogue"
    assert "arithmetic" not in rec.sure_kinds(text)
    other = "Which setting means the most for the yield rate?"
    _, rec = recognize(tmp_path, other)
    assert "arithmetic" not in rec.sure_kinds(other)
    both = "Which F1 gives the lowest mean R1 when F2 = 1?"
    _, rec = recognize(tmp_path, both)
    names = [item.name for item in facts(rec, "arithmetic", both)]
    assert names == ["arithmetic mean"]
    assert "F1" not in facts(rec, "arithmetic", both)[0].sentence
    direct = "Give the averaged yield rate when F1 = 10."
    _, rec = recognize(tmp_path, direct)
    assert facts(rec, "arithmetic", direct)[0].keys == ("3.7550",)


def test_very_many_decimals_are_cut_to_the_cap_and_never_raise(tmp_path: Path) -> None:
    total = "What is the total of R1? Give 40 decimals."
    _, rec = recognize(tmp_path, total)
    assert facts(rec, "arithmetic", total)[0].keys == ("34.4550000000",)
    exact = "What is the total of R1? Give 10 decimals."
    _, rec = recognize(tmp_path, exact)
    assert facts(rec, "arithmetic", exact)[0].keys == ("34.4550000000",)
    mean = "Report the mean R1 for F1 = 0, using 40 decimal places."
    _, rec = recognize(tmp_path, mean)
    assert facts(rec, "arithmetic", mean)[0].keys == ("2.6062500000",)
    spread = "With F2 = 1 and F3 = 5, give the spread of R1 across F1, 40 decimals."
    _, rec = recognize(tmp_path, spread)
    assert facts(rec, "extremes", spread)[0].keys[1] == "2.0000000000"
    assert mentions(rec.design, spread, W).decimals == 10
    one_below = "What is the total of R1? Give 9 decimals."
    _, rec = recognize(tmp_path, one_below)
    assert facts(rec, "arithmetic", one_below)[0].keys == ("34.455000000",)


def test_lists_stay_short_when_many_settings_vary(tmp_path: Path) -> None:
    rows = [[i, i % 7, i % 5, i % 3, float(i), float(60 - i)] for i in range(1, 61)]
    for text in ("Which rows are Pareto optimal in R1 and R2, and what is the smallest R1?",
                 "Report the non-dominated rows for R1 and R2 and the lowest R1."):
        rec = csv_design(tmp_path, rows, text)
        kinds = rec.sure_kinds(text)
        assert kinds[0] == "ranking"
        for kind in ("ranking", "extremes"):
            for found in facts(rec, kind, text):
                assert len(found.sentence) <= 600
        pareto = facts(rec, "ranking", text)[0]
        assert pareto.sentence.startswith("60 of 60 rows are not dominated")
        assert pareto.sentence.endswith("and 50 more.")
        found = facts(rec, "extremes", text)
        assert found[0].sentence == ("Among the 60 rows, across all rows, the smallest values are: R1 (Yield Rate) 1.0 (row 1); "
                                     "R2 (Purity Score) 0.0 (row 60).")
        assert found[1].sentence.startswith("Among the 60 rows, across all rows, R1 (Yield Rate) has its minimum 1.0 (row 1)")
        assert [item.name for item in found if item.name.startswith("extremes list")] == []


def test_words_that_are_not_arithmetic(tmp_path: Path) -> None:
    text = "Keep all inputs constant apart from F2, then say whether R1 varies."
    _, rec = recognize(tmp_path, text)
    kinds = rec.sure_kinds(text)
    assert kinds[0] == "structure"
    assert "arithmetic" not in kinds
    assert "extremes" not in kinds
    other = "Which runs hold the data of the first rows?"
    _, rec = recognize(tmp_path, other)
    assert "arithmetic" not in rec.sure_kinds(other)


def test_the_rows_of_an_extreme_over_many_settings_are_cited(tmp_path: Path) -> None:
    rows = [[i, i % 7, i % 5, i % 3, float(i % 4), float(i)] for i in range(1, 13)]
    text = "Which is the smallest R1?"
    rec = csv_design(tmp_path, rows, text)
    found = facts(rec, "extremes", text)[0]
    assert found.sentence == ("Among the 12 rows, across all rows, R1 (Yield Rate) has its minimum 0.0 (rows 4, 8, 12) and its "
                              "maximum 3.0 (rows 3, 7, 11); the spread (maximum minus minimum) is 3.0.")
    for ref in found.refs:
        assert rec.locate(ref) is not None
