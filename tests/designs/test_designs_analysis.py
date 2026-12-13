"""The kinds compare, extremes, arithmetic and ranking on invented designs: the workbook of designsfixtures (rows 3..12, R1 of
row 5 stored as 2.4049999999999998) and small delimited files whose rows are numbered from 1. Each kind with two wordings,
ties, values exactly on a bound, a tie weight exactly at 0 and at 1 and a count exactly at the pairwise cap."""

from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.designs.analysis_facts import arithmetic, compare, extremes, ranking
from genai_skopje.designs.entities import make_part
from genai_skopje.designs.provider import DesignsProvider
from genai_skopje.designs.words import words
from designs.designsfixtures import design_sources, facts, question, recognize, settings, write, csv_text

W = words()

TIES = [[0, 1, 5, 7, 2.0, 8.0], [10, 1, 5, 7, 2.0, 6.0], [20, 1, 5, 7, 4.0, 6.0], [0, 2, 5, 7, 3.0, 8.0],
        [10, 2, 5, 7, 5.0, 9.0], [20, 2, 5, 7, 1.0, 9.0]]
IDENT = [[0, 1, 5, 7, 2.0, 8.0], [0, 1, 5, 7.5, 2.0, 8.0], [0, 1, 6, 9, 2.0, 8.0]]
COUNT = [[0, 1, 5, 7, r1, r2] for r1, r2 in [(2, 3), (4, 4), (5, 1), (6, 6), (3, 9), (7, 2), (8, 1)]]
DUP = [[0, 1, 5, 7, 2.0, 3.0], [10, 1, 5, 7, 2.0, 3.0], [20, 1, 5, 7, 3.0, 2.0]]
GROUPS = [[0, 1, 5, 7, 0.0, 4.0], [0, 1, 5, 7, 2.0, 4.0], [10, 1, 6, 8, 3.0, 5.0], [10, 1, 6, 8, 1.0, 5.0]]


def csv_design(tmp_path: Path, rows: list[list[float]], text: str):
    """The recognised design of a delimited file only (header row 0, data rows 1...)."""
    sources = design_sources(tmp_path, book=False, copy=False, guide=False, extra=False)
    sources["D3"] = write(tmp_path, "D3", "Test_Runs.csv", csv_text(rows, plain=True).encode())
    return DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())


def located(rec, found) -> None:
    for item in found:
        assert item.refs
        for ref in item.refs:
            assert rec.locate(ref) is not None


def first(rec, kind: str, text: str):
    found = facts(rec, kind, text)
    located(rec, found)
    return found[0]


# ------------------------------------------------------------------------------------------------ compare


def test_compare_two_values_of_one_variable_with_the_means_the_change_and_the_other_variables(tmp_path: Path) -> None:
    text = "Compare F1 from 0 to 10 with F2 = 1: how does the yield rate change?"
    _, rec = recognize(tmp_path, text)
    assert rec.sure_kinds(text)[0] == "compare"
    found = facts(rec, "compare", text)
    located(rec, found)
    assert found[0].sentence == (
        "With F2 = 1 fixed, F1 = 0 has 2 rows and F1 = 10 has 2 rows: R1 (Yield Rate) has mean 2.5050 at F1 = 0 and mean "
        "3.5050 at F1 = 10 (second minus first: 1.0000, change relative to the first: 39.9202%).")
    assert found[0].keys == ("2.5050", "3.5050", "39.9202%", "1.0000")
    assert found[1].sentence == (
        "With F2 = 1 fixed, other settings in the two groups: F3 (Spacing Ratio) takes 5, 6 at F1 = 0 and 5, 6 at F1 = 10 "
        "(in common: 5, 6); F4 (Duct Width) takes 7, 8 at F1 = 0 and 7, 8 at F1 = 10 (in common: 7, 8).")


def test_compare_groups_of_one_row_show_the_native_values_and_the_decimals_asked(tmp_path: Path) -> None:
    text = "By how much does the purity score change when the panel angle goes from 0 to 20, with F2 = 1 and F3 = 5?"
    _, rec = recognize(tmp_path, text)
    found = facts(rec, "compare", text)
    located(rec, found)
    assert found[0].sentence == (
        "With F2 = 1 and F3 = 5 fixed, F1 = 0 has 1 row and F1 = 20 has 1 row: R2 (Purity Score) has value 10.25 at F1 = 0 "
        "and value 9.25 at F1 = 20 (second minus first: -1.00, change relative to the first: -9.7561%).")
    assert found[0].keys == ("10.25", "9.25", "-9.7561%", "-1.00")
    fields = [ref.field for ref in found[0].refs]
    assert fields[0] == "cellRunsF3"
    assert "cellRunsF11" in fields
    assert found[1].sentence.endswith("the same in both groups: F4 = 7.")
    asked = text + " Give two decimals."
    _, rec = recognize(tmp_path, asked)
    assert facts(rec, "compare", asked)[0].keys == ("10.25", "9.25", "-9.76%", "-1.00")


def test_compare_values_in_common_none_two_responses_and_a_zero_first_value(tmp_path: Path) -> None:
    text = "Compare R1 at F1 = 0 versus F1 = 10."
    rec = csv_design(tmp_path, GROUPS, text)
    found = facts(rec, "compare", text)
    located(rec, found)
    assert found[0].sentence == ("F1 = 0 has 2 rows and F1 = 10 has 2 rows: R1 (Yield Rate) has mean 1.0000 at F1 = 0 and "
                                 "mean 2.0000 at F1 = 10 (second minus first: 1.0000, change relative to the first: 100.0000%).")
    assert found[1].sentence == ("other settings in the two groups: F3 (Spacing Ratio) takes 5 at F1 = 0 and 6 at F1 = 10 "
                                 "(in common: none); F4 (Duct Width) takes 7 at F1 = 0 and 8 at F1 = 10 (in common: none); "
                                 "the same in both groups: F2 = 1.")
    other = "R2 and R1: show the means for F3 = 5 against F3 = 6."
    rec = csv_design(tmp_path, GROUPS, other)
    first_fact = facts(rec, "compare", other)[0]
    assert first_fact.keys == ("4.0000", "5.0000", "25.0000%", "100.0000%")
    zero = "R1 at F1 = 0 versus at F1 = 10: show the change."
    rec = csv_design(tmp_path, [[0, 1, 5, 7, 0.0, 4.0], [10, 1, 5, 7, 3.0, 5.0]], zero)
    one = facts(rec, "compare", zero)[0]
    assert one.sentence.endswith("change relative to the first: not defined (the first value is 0)).")
    assert one.keys[:2] == ("0.0", "3.0")


def test_compare_with_an_empty_group_only_counts(tmp_path: Path) -> None:
    text = "Show R1 for F1 = 0 against F1 = 30, with the change."
    _, rec = recognize(tmp_path, text)
    found = facts(rec, "compare", text)
    assert found[0].sentence == ("F1 (Panel Angle): F1 = 0 has 4 rows and F1 = 30 has 0 rows, so there is nothing to compare.")
    assert found[0].keys == ("4", "0")
    located(rec, found)


# ------------------------------------------------------------------------------------------------ extremes


def test_extremes_minimum_and_maximum_with_the_setting_and_the_spread(tmp_path: Path) -> None:
    text = "Report min and max of R1 across the panel angle for F2 = 1 and F3 = 5."
    _, rec = recognize(tmp_path, text)
    assert rec.sure_kinds(text)[0] == "extremes"
    found = facts(rec, "extremes", text)
    located(rec, found)
    assert found[0].sentence == (
        "Among the 3 rows with F2 = 1 and F3 = 5, across the settings of F1 (Panel Angle), R1 (Yield Rate) has its minimum "
        "2.5 at F1 = 0 (row 3) and its maximum 4.5 at F1 = 20 (row 11); the spread (maximum minus minimum) is 2.0.")
    assert found[0].keys == ("2.5", "F1 = 0", "4.5", "F1 = 20")
    assert found[1].sentence == "R1 (Yield Rate) by setting: F1 = 0: 2.5; F1 = 10: 3.5; F1 = 20: 4.5."
    other = "Take F2 = 1 and F3 = 5. Report the greatest R1 by F1, along with the spread."
    _, rec = recognize(tmp_path, other)
    second = facts(rec, "extremes", other)[0]
    assert second.keys == ("4.5", "2.0", "2.5", "F1 = 20")
    assert second.sentence.index("maximum 4.5") < second.sentence.index("minimum 2.5")


def test_extremes_two_responses_ties_and_native_values(tmp_path: Path) -> None:
    text = "With F2 = 1, which panel angle gives the smallest yield rate and purity score?"
    rec = csv_design(tmp_path, TIES, text)
    found = facts(rec, "extremes", text)
    located(rec, found)
    assert found[0].sentence == (
        "Among the 3 rows with F2 = 1, across the settings of F1 (Panel Angle), the smallest values are: R1 (Yield Rate) 2.0 "
        "at F1 = 0, 10; R2 (Purity Score) 6.0 at F1 = 10, 20.")
    assert found[0].keys == ("2.0", "6.0", "F1 = 0, 10", "F1 = 10, 20")
    assert found[2].sentence.startswith("Among the 3 rows with F2 = 1, across the settings of F1 (Panel Angle), R2 (Purity "
                                        "Score) has its minimum 6.0 at F1 = 10, 20 (rows 2, 3) and its maximum 8.0 at F1 = 0 "
                                        "(row 1)")
    largest = "For F2 = 2, which panel angle gives the highest R1 and R2?"
    rec = csv_design(tmp_path, TIES, largest)
    both = facts(rec, "extremes", largest)[0]
    assert both.sentence.endswith("the largest values are: R1 (Yield Rate) 5.0 at F1 = 10; R2 (Purity Score) 9.0 at F1 = 10, 20.")
    assert both.keys == ("5.0", "9.0", "F1 = 10", "F1 = 10, 20")
    _, rec = recognize(tmp_path, "What is the smallest R1?")
    assert facts(rec, "extremes", "What is the smallest R1 for F3 = 5 and F2 = 2?")[0].keys[0] == "2.405"


def test_extremes_a_score_defined_in_the_question_and_the_spread_asked(tmp_path: Path) -> None:
    text = "Let Q = R1 + 2*R2. Which F1 gives the lowest Q for F2 = 1?"
    rec = csv_design(tmp_path, TIES, text)
    found = facts(rec, "extremes", text)
    located(rec, found)
    assert found[0].sentence == (
        "Among the 3 rows with F2 = 1, across the settings of F1 (Panel Angle), Q (defined as R1+2*R2) has its minimum "
        "14.0000 at F1 = 10 (row 2) and its maximum 18.0000 at F1 = 0 (row 1); the spread (maximum minus minimum) is 4.0000.")
    assert found[0].keys == ("14.0000", "F1 = 10", "18.0000", "F1 = 0")
    assert found[1].sentence == "Q (defined as R1+2*R2) by setting: F1 = 0: 18.0000; F1 = 10: 14.0000; F1 = 20: 16.0000."
    other = "What is the largest R1 for F2 = 2 by F1 and the spread?"
    rec = csv_design(tmp_path, TIES, other)
    assert facts(rec, "extremes", other)[0].keys == ("5.0", "4.0", "1.0", "F1 = 10")
    decimals = "Let Q = R1 / 3. What is the lowest Q for F2 = 1 by F1? Use two decimals."
    rec = csv_design(tmp_path, TIES, decimals)
    assert facts(rec, "extremes", decimals)[0].keys == ("0.67", "F1 = 0, 10", "1.33", "F1 = 20")


def test_extremes_without_a_named_setting_variable_uses_the_features_that_still_vary(tmp_path: Path) -> None:
    text = "With F1 = 0, what is the smallest R1?"
    rec = csv_design(tmp_path, TIES, text)
    found = facts(rec, "extremes", text)
    assert found[0].sentence.startswith("Among the 2 rows with F1 = 0, across the settings of F2 (Fin Depth), R1 (Yield Rate) "
                                        "has its minimum 2.0 at F2 = 1 (row 1)")
    nothing = "What is the smallest R1 for F1 = 0 and F2 = 1 and F3 = 5?"
    rec = csv_design(tmp_path, TIES, nothing)
    assert facts(rec, "extremes", nothing)[0].sentence.startswith("Among the 1 rows with F1 = 0 and F2 = 1 and F3 = 5, in one setting")


# ------------------------------------------------------------------------------------------------ arithmetic


def test_arithmetic_identity_with_a_tolerance_exactly_at_a_deviation(tmp_path: Path) -> None:
    text = "Does F4 = F3 + 2 hold in every row? Use a tolerance of 0.5."
    rec = csv_design(tmp_path, IDENT, text)
    assert rec.sure_kinds(text)[0] == "arithmetic"
    found = facts(rec, "arithmetic", text)
    located(rec, found)
    assert found[0].sentence == ("The identity F4 = F3+2 (F4 (Duct Width) against the expression) is violated by more than "
                                 "0.5 in 1 of 3 rows; the largest deviation is 1.0000, on row 3.")
    assert found[0].keys == ("1 of 3", "1.0000")
    other = "Which rows violate F4 = F3 + 2 by more than 0.25?"
    rec = csv_design(tmp_path, IDENT, other)
    assert facts(rec, "arithmetic", other)[0].keys == ("2 of 3", "1.0000")
    exact = "Which rows violate F4 = F3 + 2 by more than 1?"
    rec = csv_design(tmp_path, IDENT, exact)
    assert facts(rec, "arithmetic", exact)[0].keys == ("0 of 3", "1.0000")
    _, rec = recognize(tmp_path, "Check F4 = F3 + 2 across all rows with a tolerance of 1e-6.")
    held = facts(rec, "arithmetic", "Check F4 = F3 + 2 across all rows with a tolerance of 1e-6.")[0]
    assert held.keys == ("0 of 10", "0")
    assert held.sentence.endswith("in 0 of 10 rows; the largest deviation is 0, on row 3.")


def test_arithmetic_rows_where_one_response_exceeds_another_with_count_and_percent(tmp_path: Path) -> None:
    text = "How many rows have R1 larger than R2?"
    rec = csv_design(tmp_path, COUNT, text)
    found = facts(rec, "arithmetic", text)
    located(rec, found)
    assert found[0].sentence == ("R1 (Yield Rate) is larger than R2 (Purity Score) in 3 of 7 rows, which is 42.8571% of the "
                                 "rows; they are equal in 2.")
    assert found[0].keys == ("3 of 7", "42.8571%")
    other = "In how many rows is the yield rate below the purity score?"
    rec = csv_design(tmp_path, COUNT, other)
    assert rec.sure_kinds(other)[0] == "arithmetic"
    assert facts(rec, "arithmetic", other)[0].keys == ("2 of 7", "28.5714%")
    reverse = "For how many rows is the purity score larger than the yield rate? Give two decimals."
    rec = csv_design(tmp_path, COUNT, reverse)
    assert facts(rec, "arithmetic", reverse)[0].keys == ("2 of 7", "28.57%")


def test_arithmetic_expressions_of_the_variables_of_named_rows(tmp_path: Path) -> None:
    text = "For row 5, express R1 as a share of R2."
    _, rec = recognize(tmp_path, text)
    found = facts(rec, "arithmetic", text)
    located(rec, found)
    assert found[0].sentence == "On row 5, R1 (Yield Rate) (2.405) is 22.9048% of R2 (Purity Score) (10.5)."
    assert found[0].keys == ("22.9048%", "row 5")
    other = "Express the yield rate of row 5 as a percentage of the purity score, to two decimals."
    _, rec = recognize(tmp_path, other)
    assert facts(rec, "arithmetic", other)[0].keys == ("22.90%", "row 5")
    below = "Row 5: give the amount by which R2 is above F1 + F2."
    _, rec = recognize(tmp_path, below)
    assert facts(rec, "arithmetic", below)[0].sentence == (
        "On row 5, R2 (Purity Score) (10.5) lies 8.5000 above F1+F2 (F1 = 0, F2 = 2), the difference taken as first minus second.")
    above = "In row 5, F1 + F2 falls short of R2 by how much?"
    _, rec = recognize(tmp_path, above)
    assert facts(rec, "arithmetic", above)[0].keys == ("8.5000", "row 5")
    plain = "What are R1 and R2 on row 5 and on row 7?"
    _, rec = recognize(tmp_path, plain)
    values = facts(rec, "arithmetic", plain)
    assert values[0].sentence == "On row 5: R1 = 2.405, R2 = 10.5; R1 minus R2 is -8.095."
    assert [item.keys for item in values] == [("2.405", "10.5"), ("3.5", "9.75")]


def test_arithmetic_a_defined_score_on_named_rows_and_the_total_of_a_column(tmp_path: Path) -> None:
    text = "Define Q = R1 + 3*R2. What is Q in rows 3 and 5?"
    _, rec = recognize(tmp_path, text)
    found = facts(rec, "arithmetic", text)
    located(rec, found)
    assert found[0].sentence == "The score Q, defined as R1+3*R2: on row 3 it is 33.2500; on row 5 it is 33.9050."
    assert found[0].keys == ("33.2500", "33.9050")
    total = "What is the total of R1 over all rows?"
    _, rec = recognize(tmp_path, total)
    found = facts(rec, "arithmetic", total)
    located(rec, found)
    assert found[0].sentence == "The total: R1 (Yield Rate) is 34.4550 (exact 34.455) over 10 rows."
    assert found[0].keys == ("34.4550",)
    other = "Add up the yield rate and the purity score across the rows."
    _, rec = recognize(tmp_path, other)
    assert facts(rec, "arithmetic", other)[0].keys == ("34.4550", "99.2500")
    rounded = "What is the sum of R1? Give two decimals."
    _, rec = recognize(tmp_path, rounded)
    assert facts(rec, "arithmetic", rounded)[0].keys == ("34.46",)
    conditioned = "What is the sum of R1 for F2 = 2?"
    _, rec = recognize(tmp_path, conditioned)
    assert facts(rec, "arithmetic", conditioned)[0].sentence == "The total among the rows with F2 = 2: R1 (Yield Rate) is 13.4250 (exact 13.425) over 4 rows."


# ------------------------------------------------------------------------------------------------ ranking


def test_ranking_rows_that_satisfy_a_bound_and_the_best_by_the_other_response(tmp_path: Path) -> None:
    text = "Among rows where R2 stays at most 9.5, report the smallest R1 and how many such rows exist."
    _, rec = recognize(tmp_path, text)
    assert rec.sure_kinds(text)[0] == "ranking"
    found = facts(rec, "ranking", text)
    located(rec, found)
    assert found[0].sentence == ("3 of 10 rows satisfy R2 (Purity Score) at most 9.5; among them the smallest R1 (Yield Rate) "
                                 "is 3.51, reached by row 8 (R1 = 3.51, R2 = 9.5).")
    assert found[0].keys == ("3", "row 8", "3.51", "9.5")
    strict = "Restrict to R2 below 9.5; the smallest R1 among those rows is on which row?"
    _, rec = recognize(tmp_path, strict)
    assert rec.sure_kinds(strict)[0] == "ranking"
    assert facts(rec, "ranking", strict)[0].keys == ("2", "row 11", "4.5", "9.25")
    largest = "Of the rows with R2 at least 9.5, which has the largest R1?"
    _, rec = recognize(tmp_path, largest)
    assert facts(rec, "ranking", largest)[0].keys == ("8", "row 10", "4.01", "10")


def test_ranking_ties_for_the_best_row_and_no_row_that_satisfies(tmp_path: Path) -> None:
    text = "How many rows satisfy R2 at most 8.0, and which has the smallest R1?"
    rec = csv_design(tmp_path, TIES, text)
    found = facts(rec, "ranking", text)
    assert found[0].sentence == ("4 of 6 rows satisfy R2 (Purity Score) at most 8.0; among them the smallest R1 (Yield Rate) "
                                 "is 2.0, reached by row 1 (R1 = 2.0, R2 = 8.0) and row 2 (R1 = 2.0, R2 = 6.0) (a tie of 2 rows).")
    assert found[0].keys == ("4", "row 1", "2.0", "8.0")
    located(rec, found)
    none = "How many rows satisfy R2 below 6.0, and which has the smallest R1?"
    rec = csv_design(tmp_path, TIES, none)
    assert facts(rec, "ranking", none)[0].sentence == "0 of 6 rows satisfy R2 (Purity Score) below 6.0."
    assert facts(rec, "ranking", none)[0].keys == ("0",)
    two = "How many rows meet R2 <= 8.0 and R1 >= 2.0? Report the largest R1."
    rec = csv_design(tmp_path, TIES, two)
    assert facts(rec, "ranking", two)[0].keys == ("4", "row 3", "4.0", "6.0")


def test_ranking_the_pareto_set_minimising_or_maximising_and_the_cap(tmp_path: Path) -> None:
    text = "Which rows are Pareto optimal in R1 and R2?"
    rec = csv_design(tmp_path, TIES, text)
    assert rec.sure_kinds(text)[0] == "ranking"
    found = facts(rec, "ranking", text)
    located(rec, found)
    assert found[0].sentence == ("2 of 6 rows are not dominated when minimising both R1 (Yield Rate) and R2 (Purity Score): "
                                 "row 2 (2.0, 6.0); row 6 (1.0, 9.0).")
    assert found[0].keys == ("2", "row 2", "row 6")
    other = "Which rows are non-dominated if we maximise R1 and R2?"
    rec = csv_design(tmp_path, TIES, other)
    assert facts(rec, "ranking", other)[0].sentence.startswith("1 of 6 rows are not dominated when maximising both")
    assert facts(rec, "ranking", other)[0].keys == ("1", "row 5")
    rec = csv_design(tmp_path, DUP, text)
    assert facts(rec, "ranking", text)[0].keys == ("3", "row 1", "row 2", "row 3")
    part = make_part(rec.design, text, rec.whole, W)
    assert len(ranking(rec.design, part, replace(W, max_pair_rows=3))) == 1
    assert ranking(rec.design, part, replace(W, max_pair_rows=2)) == []
    bounded = "Which rows with R2 at most 6.0 are Pareto optimal in R1 and R2?"
    rec = csv_design(tmp_path, TIES, bounded)
    assert facts(rec, "ranking", bounded)[0].keys == ("1", "row 2")


def test_ranking_the_weight_where_two_rows_tie_and_the_row_that_is_lower_on_each_side(tmp_path: Path) -> None:
    text = "Report the weight in [0,1] equalising rows 3 and 12 under a*R1+(1-a)*R2. Then the row ahead for small a."
    _, rec = recognize(tmp_path, text)
    follow_up = rec.parts[-1]
    assert rec.sure_kinds(follow_up)[0] == "ranking"
    for part in (rec.parts[0], follow_up):
        found = facts(rec, "ranking", part)
        located(rec, found)
        assert found[0].sentence == (
            "The score a*R1 + (1 - a)*R2 of rows 3 and 12 ties at weight 0.3322 (R1 (Yield Rate) carries the weight; row 3 has "
            "R1 = 2.5 and R2 = 10.25; row 12 has R1 = 4.51 and R2 = 9.25); below it row 12 is lower, above it row 3 is lower.")
        assert found[0].keys == ("0.3322", "row 12", "row 3")
    other = "Take w*R1 + (1 - w)*R2 for rows 12 and 3: at which w do the two scores coincide? Two decimals please."
    _, rec = recognize(tmp_path, other)
    assert facts(rec, "ranking", other)[0].keys == ("0.33", "row 12", "row 3")


def test_ranking_the_tie_weight_exactly_at_zero_and_at_one(tmp_path: Path) -> None:
    at_zero = "Under a*R1 + (1 - a)*R2, at which a do rows 11 and 12 get equal scores?"
    _, rec = recognize(tmp_path, at_zero)
    found = facts(rec, "ranking", at_zero)
    located(rec, found)
    assert found[0].sentence.endswith("below it no weight is left between 0 and 1, above it row 11 is lower.")
    assert found[0].keys == ("0.0000", "row 11")
    at_one = "Under a*R1 + (1 - a)*R2, at which a do rows 1 and 2 get equal scores?"
    rec = csv_design(tmp_path, TIES, at_one)
    found = facts(rec, "ranking", at_one)
    assert found[0].sentence == (
        "The score a*R1 + (1 - a)*R2 of rows 1 and 2 ties at weight 1.0000 (R1 (Yield Rate) carries the weight; row 1 has R1 = "
        "2.0 and R2 = 8.0; row 2 has R1 = 2.0 and R2 = 6.0); below it row 2 is lower, above it no weight is left between 0 and 1.")
    assert found[0].keys == ("1.0000", "row 2")
    inside = "Where do rows 4 and 6 tie for a*R1 + (1 - a)*R2?"
    rec = csv_design(tmp_path, TIES, inside)
    assert facts(rec, "ranking", inside)[0].keys == ("0.3333", "row 4", "row 6")


def test_ranking_rows_that_never_tie_or_are_identical_give_numbers(tmp_path: Path) -> None:
    outside = "Under a*R1 + (1 - a)*R2, at which a do rows 1 and 5 get equal scores?"
    rec = csv_design(tmp_path, TIES, outside)
    found = facts(rec, "ranking", outside)
    located(rec, found)
    assert found[0].sentence == (
        "The score a*R1 + (1 - a)*R2 of rows 1 and 5 never ties for a weight from 0 to 1: row 1 minus row 5 is -1.0 at weight 0 "
        "and -3.0 at weight 1, so row 1 is lower throughout (row 1 has R1 = 2.0 and R2 = 8.0; row 5 has R1 = 5.0 and R2 = 9.0).")
    assert found[0].keys == ("-1.0", "-3.0", "row 1")
    parallel = "Under a*R1 + (1 - a)*R2, at which a do rows 2 and 5 get equal scores?"
    rec = csv_design(tmp_path, TIES, parallel)
    assert facts(rec, "ranking", parallel)[0].keys == ("-3.0", "row 2")
    same = "Under a*R1 + (1 - a)*R2, at which a do rows 1 and 2 get equal scores?"
    rec = csv_design(tmp_path, DUP, same)
    assert facts(rec, "ranking", same)[0].sentence == (
        "The score a*R1 + (1 - a)*R2 of rows 1 and 2 is identical at every weight from 0 to 1, since both rows have the same R1 "
        "(Yield Rate) and R2 (Purity Score) (row 1 has R1 = 2.0 and R2 = 3.0; row 2 has R1 = 2.0 and R2 = 3.0).")
    missing = "Under a*R1 + (1 - a)*R2, at which a do rows 1 and 40 get equal scores?"
    rec = csv_design(tmp_path, TIES, missing)
    assert facts(rec, "ranking", missing) == []


# ------------------------------------------------------------------------------------------------ the shared rules


@pytest.mark.parametrize("function", [compare, extremes, arithmetic, ranking])
def test_a_part_without_what_the_kind_needs_gives_no_fact_and_never_raises(tmp_path: Path, function) -> None:
    _, rec = recognize(tmp_path, "Tell me about the runs.")
    part = make_part(rec.design, "Tell me about the runs.", rec.whole, W)
    assert function(rec.design, part, W) == []


def test_the_keys_are_written_literally_in_the_sentence_and_there_are_at_most_four(tmp_path: Path) -> None:
    cases = [("compare", "Compare F1 from 0 to 10 with F2 = 1: how does the yield rate change?"),
             ("extremes", "For F3 = 5, which fin depth gives the smallest yield rate and purity score?"),
             ("arithmetic", "For row 5, express R1 as a share of R2."),
             ("ranking", "Among rows where R2 stays at most 9.5, report the smallest R1 and how many such rows exist."),
             ("ranking", "Which rows are Pareto optimal in R1 and R2?")]
    for kind, text in cases:
        _, rec = recognize(tmp_path, text)
        main = facts(rec, kind, text)[0]
        assert 0 < len(main.keys) <= 4
        for key in main.keys:
            assert key in main.sentence


def test_a_defined_score_with_a_verb_form_of_minimise_is_an_extremes_part(tmp_path: Path) -> None:
    for verb, word in (("minimises", "smallest"), ("minimizes", "smallest"), ("maximises", "largest"),
                       ("maximizes", "largest")):
        text = f"Let Q = R1 + 2*R2 for F2 = 1. Which setting {verb} Q? Report its value, ties too."
        rec = csv_design(tmp_path, TIES, text)
        assert rec.sure_kinds(text)[0] == "extremes"
        found = facts(rec, "extremes", text)
        assert found[0].keys[:2] == (("14.0000", "F1 = 10") if word == "smallest" else ("18.0000", "F1 = 0"))


def test_compare_names_a_feature_that_is_neither_paired_nor_conditioned(tmp_path: Path) -> None:
    text = "Check R1 over F1 = 0 versus F1 = 10, then tell how the spacing ratio values differ between groups."
    rec = csv_design(tmp_path, GROUPS, text)
    found = facts(rec, "compare", text)
    assert found[0].sentence == (
        "F1 = 0 has 2 rows and F1 = 10 has 2 rows: R1 (Yield Rate) has mean 1.0000 at F1 = 0 and mean 2.0000 at F1 = 10 "
        "(second minus first: 1.0000, change relative to the first: 100.0000%); F3 (Spacing Ratio) takes 5 at F1 = 0 and 6 "
        "at F1 = 10 (in common: none).")
    assert found[0].keys == ("1.0000", "2.0000", "100.0000%", "1.0000")
    assert "F4 (Duct Width) takes 7 at F1 = 0" in found[1].sentence
    other = "Compare R1 at F1 = 0 versus F1 = 10 and report F2 in each group."
    rec = csv_design(tmp_path, GROUPS, other)
    assert facts(rec, "compare", other)[0].sentence.endswith("F2 (Fin Depth) takes 1 at F1 = 0 and 1 at F1 = 10 (in common: 1).")


def test_compare_keys_carry_the_counts_when_the_part_asks_for_them(tmp_path: Path) -> None:
    same = "Compare R1 at F1 = 0 versus F1 = 10 with F2 = 1: how many samples are in each group?"
    _, rec = recognize(tmp_path, same)
    assert facts(rec, "compare", same)[0].keys == ("2.5050", "3.5050", "2 rows")
    different = "How many rows are there when the panel angle goes from 0 to 20, and what is the mean R1?"
    _, rec = recognize(tmp_path, different)
    found = facts(rec, "compare", different)[0]
    assert found.keys == ("2.6063", "4 rows", "4.5050", "2 rows")
    for key in found.keys:
        assert key in found.sentence


def test_compare_a_feature_named_by_one_description_word_is_in_the_first_fact(tmp_path: Path) -> None:
    text = "R1 under F1 = 0 and F1 = 10, plus the spacing values per group."
    rec = csv_design(tmp_path, GROUPS, text)
    found = facts(rec, "compare", text)
    assert found[0].sentence.endswith("F3 (Spacing Ratio) takes 5 at F1 = 0 and 6 at F1 = 10 (in common: none).")
