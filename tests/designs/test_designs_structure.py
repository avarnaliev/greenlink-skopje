"""The structure kind: distinct values, pairs and combinations of the possible, values that occur only with one value of
another, groups by a set of variables and their coverage. The design has F1 in 0, 10, 20, F2 in 1, 2, F3 in 5, 6, without the
two runs F1 = 20, F2 = 2; F4 follows F3 (7 for 5, 8 for 6)."""

from dataclasses import replace
from pathlib import Path

from genai_skopje.designs.entities import make_part, mentions
from genai_skopje.designs.structure_facts import structure
from genai_skopje.designs.words import words
from designs.designsfixtures import facts, recognize, sentences

W = words()


def test_the_distinct_values_come_first_and_the_row_counts_after(tmp_path: Path) -> None:
    for text in ("How many distinct values does F1 take?", "Which values does the panel angle take, and how many runs for each?"):
        _, rec = recognize(tmp_path, text)
        assert rec.sure_kinds(text)[0] == "structure"
        first = facts(rec, "structure", text)[0]
        assert first.sentence == "F1 (Panel Angle) takes 3 distinct values: 0 (4 rows), 10 (4 rows), 20 (2 rows)."
        assert first.keys == ("3", "0 (4 rows), 10 (4 rows), 20 (2 rows)")
        assert [ref.row for ref in first.refs] == [3, 7, 11]
    text = "How many distinct values does F3 take?"
    _, rec = recognize(tmp_path, text)
    first = facts(rec, "structure", text)[0]
    assert first.sentence == "F3 (Spacing Ratio) takes 2 distinct values: 5, 6 (5 rows each)."
    assert first.keys == ("2", "5, 6")


def test_two_variables_named_give_their_pairs_first_with_the_values_that_occur_with_one(tmp_path: Path) -> None:
    for text in ("Of F3 against F4, tally the pairs that appear in the runs.",
                 "Which combinations of the spacing ratio and the duct width are represented?"):
        _, rec = recognize(tmp_path, text)
        assert "structure" in rec.sure_kinds(text)
        first = facts(rec, "structure", text)[0]
        assert first.sentence == ("F3 and F4 occur in 2 distinct pairs of the 4 possible (2 F3 values × 2 F4 values); "
                                  "F3 = 5 occurs only with F4 = 7, F3 = 6 occurs only with F4 = 8, F4 = 7 occurs only with "
                                  "F3 = 5, F4 = 8 occurs only with F3 = 6.")
        assert first.keys == ("2", "4")
    text = "Tally the pairs formed by F1 with F2 in the runs."
    _, rec = recognize(tmp_path, text)
    assert facts(rec, "structure", text)[0].sentence == (
        "F1 and F2 occur in 5 distinct pairs of the 6 possible (3 F1 values × 2 F2 values); F1 = 20 occurs only with "
        "F2 = 1.")


def test_the_combinations_that_occur_out_of_the_possible(tmp_path: Path) -> None:
    for text in ("How many combinations of F1, F2 and F3 occur out of the possible?",
                 "Of all the possible combinations of the panel angle, the fin depth and the spacing ratio, how many are present?"):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "structure", text)[0]
        assert first.sentence == ("The variables F1, F2, F3 occur in 10 of 12 possible combinations (3 x 2 x 2 distinct "
                                  "values), so 2 are absent: (F1 = 20, F2 = 2, F3 = 5), (F1 = 20, F2 = 2, F3 = 6).")
        assert first.keys == ("10", "12")


def test_one_variable_per_value_of_another_and_the_reverse_when_one_stays_fixed(tmp_path: Path) -> None:
    for text in ("For each F4 value, how many different F3 values occur?", "Per duct width value, how many spacing ratio values?"):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "structure", text)[0]
        assert first.sentence == ("Distinct F3 (Spacing Ratio) per F4 value: 1 for each of the 2 F4 values; F3 values that "
                                  "occur with more than one F4 value: 0 of 2; F4 = 7 occurs only with F3 = 5, F4 = 8 "
                                  "occurs only with F3 = 6.")
        assert first.keys == ("1 for each of the 2 F4 values", "0 of 2")
    for text in ("Can F4 vary while F3 stays fixed?", "Can the duct width vary while the spacing ratio is kept fixed?"):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "structure", text)[0]
        assert first.sentence.startswith("F3 values that occur with more than one F4 value: 0 of 2; distinct F3 (Spacing Ratio)")
        assert first.keys[0] == "0 of 2"
    text = "Does F4 = 7 occur only with F3 = 5?"
    _, rec = recognize(tmp_path, text)
    assert facts(rec, "structure", text)[0].keys == ("1 for each of the 2 F4 values", "0 of 2")
    other = "For each fin depth, how many distinct panel angle values occur, and which of them occur with more than one fin depth?"
    _, rec = recognize(tmp_path, other)
    assert facts(rec, "structure", other)[0].sentence == (
        "Distinct F1 (Panel Angle) per F2 value: from 2 to 3 over the 2 F2 values; F1 values that occur with more than one F2 "
        "value: 2 of 3; no F2 value occurs with a single F1 value.")


def test_groups_and_the_coverage_of_the_varied_variable_are_one_fact(tmp_path: Path) -> None:
    for text in ("Take all inputs apart from F2 as the grouping key; count the groups that reach every F2 level.",
                 "Group rows on every feature other than the fin depth and tally the groups holding both of its levels."):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "structure", rec.parts[0])[0]
        assert first.sentence == ("Rows grouped on all inputs but F2 make 6 groups (1 row in 2 groups, 2 rows in 4 "
                                  "groups); groups that cover all 2 values of F2 (Fin Depth) (1, 2): 4 of 6.")
        assert first.keys == ("6", "1 row in 2 groups, 2 rows in 4 groups", "4 of 6")


def test_groups_by_a_span_or_by_named_variables_with_a_grouping_word(tmp_path: Path) -> None:
    text = "Group the runs by F1 to F3 and look at F4."
    _, rec = recognize(tmp_path, text)
    first = facts(rec, "structure", text)[0]
    assert first.sentence == ("Grouping by F1, F2, F3 gives 10 groups of 1 row; groups that cover all 2 values of F4 (Duct Width) "
                              "(7, 8): 0 of 10.")
    assert first.keys == ("10", "1", "0 of 10")
    named = "Group the rows by F1 and F3 for each value of F2."
    _, rec = recognize(tmp_path, named)
    first = facts(rec, "structure", named)[0]
    assert first.sentence.startswith("Grouping by F1, F3 gives 6 groups (1 row in 2 groups, 2 rows in 4 groups); groups that cover all")
    assert first.keys[2] == "4 of 6"
    every = "Group by all features."
    _, rec = recognize(tmp_path, every)
    assert sentences(rec, "structure", every)[0] == "Grouping by F1, F2, F3, F4 gives 10 groups of 1 row."


def test_conditions_select_the_rows_when_another_variable_is_asked_and_are_claims_otherwise(tmp_path: Path) -> None:
    text = "Which values does F2 take when F1 = 20?"
    _, rec = recognize(tmp_path, text)
    assert sentences(rec, "structure", text)[0] == (
        "F2 (Fin Depth) takes 1 distinct value among the 2 rows with F1 = 20: 1 (2 rows each).")
    assert facts(rec, "structure", "Which values does F2 take when F1 = 99?") == []
    claim = "Which values do F1 = 20 and F2 = 1 take?"
    _, rec = recognize(tmp_path, claim)
    assert sentences(rec, "structure", claim)[0].startswith("F1 and F2 occur in 5 distinct pairs of the 6 possible")


def test_a_part_without_a_variable_or_a_group_has_no_structure(tmp_path: Path) -> None:
    _, rec = recognize(tmp_path, "How many things are there?")
    assert facts(rec, "structure", "How many things are there?") == []


def test_a_different_count_with_no_file_word_is_no_files_question(tmp_path: Path) -> None:
    for text in ("Count the different F2 values.", "F1 and F2: tally their different levels."):
        _, rec = recognize(tmp_path, text)
        sure = rec.sure_kinds(text)
        assert "structure" in sure
        assert "files" not in sure


def test_the_kinds_are_chosen_from_the_question_and_not_from_the_context(tmp_path: Path) -> None:
    context = "The workbook sheet Runs and its range B3:H40, row 5, differ from the CSV copy."
    for text in ("How many distinct values does F1 take?", "What does the guide say?"):
        _, rec = recognize(tmp_path, text, context)
        sure = rec.sure_kinds(rec.parts[0])
        assert "layout" not in sure
        assert "files" not in sure
        assert "arithmetic" not in sure
    _, rec = recognize(tmp_path, "Give the units of R1 as a difference.", "Use four decimals.")
    assert rec.context.decimals == 4
    assert rec._part(rec.parts[0]).decimals == 4


def test_the_limits_of_groups_and_of_the_lists(tmp_path: Path) -> None:
    text = "Tally the F1 and F3 combinations out of those possible, then split the runs on all inputs apart from F2."
    _, rec = recognize(tmp_path, text)
    part = make_part(rec.design, text, mentions(rec.design, text, W), W)
    assert [item.name for item in structure(rec.design, part, replace(W, max_groups=6))][0] == "structure groups"
    without = structure(rec.design, part, replace(W, max_groups=5))
    assert [item.name for item in without if item.name.startswith("structure group")] == []
    text = "How many combinations of F1, F2 and F3 occur out of the possible?"
    part = make_part(rec.design, text, mentions(rec.design, text, W), W)
    exact = structure(rec.design, part, replace(W, list_limit=2))[0].sentence
    assert exact.endswith("(F1 = 20, F2 = 2, F3 = 5), (F1 = 20, F2 = 2, F3 = 6).")
    cut = structure(rec.design, part, replace(W, list_limit=1))[0].sentence
    assert cut.endswith("so 2 are absent.")
    values = "How many distinct values does F1 take?"
    part = make_part(rec.design, values, mentions(rec.design, values, W), W)
    first = structure(rec.design, part, replace(W, list_limit=2))[0]
    assert first.sentence.endswith("0 (4 rows), 10 (4 rows) and 1 more.")
    assert first.keys == ("3",)
