"""Routing and recall of the analysis kinds: a range of a variable is not a layout, a ratio of two responses is not a
grouping, means and counts under conditions, and every inflection of minimise and maximise."""

from pathlib import Path

import pytest

from genai_skopje.designs.entities import cue, mentions, stems_of
from genai_skopje.designs.words import words
from designs.designsfixtures import facts, recognize
from designs.test_designs_analysis import TIES, csv_design

W = words()


def test_the_range_of_a_variable_is_an_extremes_part_and_a_range_of_cells_is_a_layout_part(tmp_path: Path) -> None:
    text = "What is the range of R1 when F2 = 1?"
    _, rec = recognize(tmp_path, text)
    kinds = rec.sure_kinds(text)
    assert kinds[0] == "extremes"
    assert "layout" not in kinds
    assert "the spread (maximum minus minimum) is 2.0" in facts(rec, "extremes", text)[0].sentence
    other = "How widely does the yield rate range for F2 = 1 and F3 = 5?"
    _, rec = recognize(tmp_path, other)
    assert rec.sure_kinds(other)[0] == "extremes"
    for sheet in ("Which sheet holds the data range?", "Give the cell range of the data."):
        _, rec = recognize(tmp_path, sheet)
        assert rec.sure_kinds(sheet)[0] == "layout"


def test_a_span_between_two_responses_is_no_grouping_and_their_ratio_is_arithmetic(tmp_path: Path) -> None:
    text = "What is the ratio of R1 to R2 in row 4?"
    _, rec = recognize(tmp_path, text)
    assert mentions(rec.design, text, W).spans == ()
    assert rec.sure_kinds(text)[0] == "arithmetic"
    found = facts(rec, "arithmetic", text)[0]
    assert found.sentence == "On row 4, R1 (Yield Rate) (2.51) divided by R2 (Purity Score) (10.25) is 0.2449."
    assert found.keys == ("0.2449", "row 4")
    other = "In row 5, how large is the purity score relative to the yield rate? Give the ratio of R2 to R1."
    _, rec = recognize(tmp_path, other)
    assert facts(rec, "arithmetic", other)[0].keys == ("4.3659", "row 5")
    spans = "Group the runs by F1 to F3."
    _, rec = recognize(tmp_path, spans)
    assert mentions(rec.design, spans, W).spans == ("F1", "F2", "F3")


def test_the_mean_of_a_response_under_conditions(tmp_path: Path) -> None:
    text = "What is the mean of R1 when F1 = 0?"
    _, rec = recognize(tmp_path, text)
    assert rec.sure_kinds(text)[0] == "arithmetic"
    found = facts(rec, "arithmetic", text)[0]
    assert found.sentence == "The mean of R1 (Yield Rate) over the 4 rows with F1 = 0 is 2.6063."
    assert found.keys == ("2.6063",)
    other = "What is the average yield rate when F1 = 0 and F2 = 2?"
    _, rec = recognize(tmp_path, other)
    assert facts(rec, "arithmetic", other)[0].keys == ("2.7075",)
    rounded = "Average R1 where F1 = 0, to two decimals."
    _, rec = recognize(tmp_path, rounded)
    assert facts(rec, "arithmetic", rounded)[0].keys == ("2.61",)


def test_how_many_rows_meet_a_bound_on_one_response(tmp_path: Path) -> None:
    text = "How many rows have R1 above 3.51?"
    _, rec = recognize(tmp_path, text)
    assert rec.sure_kinds(text)[0] == "ranking"
    found = facts(rec, "ranking", text)[0]
    assert found.sentence == "4 of 10 rows satisfy R1 (Yield Rate) above 3.51."
    assert found.keys == ("4",)
    other = "Count the runs whose yield rate is at least 3.51."
    _, rec = recognize(tmp_path, other)
    assert rec.sure_kinds(other)[0] == "ranking"
    assert facts(rec, "ranking", other)[0].keys == ("5",)


def test_how_many_rows_have_the_settings_given(tmp_path: Path) -> None:
    text = "How many rows have F2 = 2 and F3 = 5?"
    _, rec = recognize(tmp_path, text)
    assert rec.sure_kinds(text)[0] == "arithmetic"
    found = facts(rec, "arithmetic", text)[0]
    assert found.sentence == "2 of 10 rows have F2 = 2 and F3 = 5."
    assert found.keys == ("2 of 10",)
    other = "Count the runs with F1 = 10."
    _, rec = recognize(tmp_path, other)
    assert rec.sure_kinds(other)[0] == "arithmetic"
    assert facts(rec, "arithmetic", other)[0].keys == ("4 of 10",)


@pytest.mark.parametrize("verb", ["minimise", "minimises", "minimised", "minimising", "minimize", "minimizes", "minimized",
                                  "minimizing"])
def test_every_inflection_of_minimise_makes_a_defined_score_an_extremes_part(tmp_path: Path, verb: str) -> None:
    text = f"Let Q = R1 + 2*R2 for F2 = 1. Which setting {verb} Q? Report its value, ties too."
    rec = csv_design(tmp_path, TIES, text)
    assert rec.sure_kinds(text)[0] == "extremes"
    assert facts(rec, "extremes", text)[0].keys[:2] == ("14.0000", "F1 = 10")


@pytest.mark.parametrize("verb", ["maximise", "maximises", "maximised", "maximising", "maximize", "maximizes", "maximized",
                                  "maximizing"])
def test_every_inflection_of_maximise_makes_a_defined_score_an_extremes_part(tmp_path: Path, verb: str) -> None:
    text = f"Let Q = R1 + 2*R2 for F2 = 1. Which setting {verb} Q? Report its value, ties too."
    rec = csv_design(tmp_path, TIES, text)
    assert rec.sure_kinds(text)[0] == "extremes"
    assert facts(rec, "extremes", text)[0].keys[:2] == ("18.0000", "F1 = 0")


def test_a_cue_ending_in_a_star_is_a_prefix_and_words_without_it_are_whole_words() -> None:
    found = stems_of("the optimiser minimisation of costs")
    assert cue("", found, ["minimi*"])
    assert cue("", found, ["optimis*"])
    assert not cue("", found, ["maximi*"])
    assert not cue("", found, ["minimis"])
