"""What a question mentions of a design: variables, conditions, comparators, two values of one variable, rows, cells and
ranges, sheets, defined scores, identities, weighted scores, a tolerance, decimals, spans and exceptions."""

from pathlib import Path

import pytest

from genai_skopje.designs.entities import (Condition, Expression, Mentions, TwoValues, cue, inherit, make_part, mentions,
                                           normalise, stem, stems_of, variable_spans)
from genai_skopje.designs.load import find_design
from genai_skopje.designs.words import words
from designs.designsfixtures import design_sources, js, question, settings, write

W = words()


@pytest.fixture
def design(tmp_path: Path):
    sources = design_sources(tmp_path)
    return find_design(question(sources), sources, tmp_path, settings().readers, W)


def m_of(design, text: str) -> Mentions:
    return mentions(design, text, W)


def test_variables_by_name_and_by_description_in_order_of_mention(design) -> None:
    assert m_of(design, "Compare R2 with F1.").variables == ("R2", "F1")
    assert m_of(design, "How does the panel angle change the purity score?").variables == ("F1", "R2")
    assert m_of(design, "The Panel-Angle and the fin_depth settings.").variables == ("F1", "F2")
    assert m_of(design, "the yield rates at f1").variables == ("R1",)  # a short name is case-sensitive, a description is not
    assert m_of(design, "R10 and F11 and XF1 are not variables.").variables == ()


def test_a_description_shared_by_two_variables_is_not_used(tmp_path: Path) -> None:
    data = {"variables": [{"name": "A1", "role": "Feature", "description": "Pressure"},
                          {"name": "A2", "role": "Feature", "description": "Pressure"},
                          {"name": "T", "role": "Target", "description": "Output Level Of The Whole Plant Today"}]}
    sources = {"D1": write(tmp_path, "D1", "V.json", js(data)),
               "D2": write(tmp_path, "D2", "V.csv", b"A1,A2,T\n1,2,3\n")}
    found = find_design(question(sources), sources, tmp_path, settings().readers, W)
    assert {item.name for item in variable_spans(found.catalogue, "the pressure and the output level of the plant", W)} == {"T"}
    assert variable_spans(found.catalogue, "the pressure", W) == []
    assert [item.name for item in variable_spans(found.catalogue, "A1 and A2", W)] == ["A1", "A2"]


def test_conditions_with_a_symbol_or_a_word(design) -> None:
    assert m_of(design, "R1 where F1 = 10 and F3 = 5.").conditions == (
        Condition("F1", "=", 10.0, "10"), Condition("F3", "=", 5.0, "5"))
    assert m_of(design, "Where the panel angle is set to 20 and F2 equals 1.5").conditions == (
        Condition("F1", "=", 20.0, "20"), Condition("F2", "=", 1.5, "1.5"))
    assert m_of(design, "With F1 = −10 the load") .conditions == (Condition("F1", "=", -10.0, "-10"),)
    assert m_of(design, "A = 3 * F1").conditions == ()


@pytest.mark.parametrize("text, op, number", [
    ("R1 ≤ 7.5", "<=", "7.5"), ("R1 at most 7.5", "<=", "7.5"), ("R1 no more than 7.5", "<=", "7.5"),
    ("R1 < 7.5", "<", "7.5"), ("R1 below 7.5", "<", "7.5"), ("R1 is less than 7.5", "<", "7.5"),
    ("R1 ≥ 7.5", ">=", "7.5"), ("R1 at least 7.5", ">=", "7.5"), ("R1 > 7.5", ">", "7.5"),
    ("R1 above 7.5", ">", "7.5"), ("the yield rate must be exceeding 7.5", ">", "7.5"), ("R1 up to 7", "<=", "7"),
])
def test_comparators_by_symbol_and_by_phrase(design, text, op, number) -> None:
    assert m_of(design, text).comparators == (Condition("R1", op, float(number), number),)
    assert m_of(design, text).conditions == ()


def test_one_variable_at_two_values(design) -> None:
    assert m_of(design, "Report R1 for F1 from 0 to 10.").pairs == (TwoValues("F1", 0.0, 10.0, "0", "10"),)
    assert m_of(design, "Compare F1 = 0 versus 10 for R2").pairs == (TwoValues("F1", 0.0, 10.0, "0", "10"),)
    assert m_of(design, "F2 between 1 and 2").pairs == (TwoValues("F2", 1.0, 2.0, "1", "2"),)
    # two conditions on the same variable are a pair, in the order written
    twice = m_of(design, "F1 = 20 against F1 = 0, with F3 = 5")
    assert twice.pairs == (TwoValues("F1", 20.0, 0.0, "20", "0"),)
    assert [item.variable for item in twice.fixed()] == ["F3"]
    # two different variables are not a pair
    assert m_of(design, "R1 = 2 and R2 = 5").pairs == ()
    assert m_of(design, "R1 = 2 and R2 = 5").fixed() == (Condition("R1", "=", 2.0, "2"), Condition("R2", "=", 5.0, "5"))


def test_rows_cells_ranges_and_sheets(design) -> None:
    assert m_of(design, "In row 14 and rows 3, 5 and 8 and rows 10 to 12").rows == (14, 3, 5, 8, 10, 11, 12)
    assert m_of(design, "Row 3 and then row 3 again").rows == (3,)
    assert m_of(design, "rows 1 to 400").rows == tuple(range(1, 41))
    found = m_of(design, "Cell B3 and E12 and the range B3:H40, and columns M:N, not R1 and not F2 or 7B.")
    assert found.cells == ("B3", "E12")
    assert [(item.text, item.first_column, item.first_row, item.last_column, item.last_row) for item in found.ranges] == [
        ("B3:H40", 2, 3, 8, 40), ("M:N", 13, None, 14, None)]
    assert m_of(design, "A range such as B3:H is odd").ranges == ()
    assert m_of(design, "On the sheet Runs and the Notes tab and the Spare worksheet").sheets == ("Runs", "Notes", "Spare")
    assert m_of(design, "The runs, notes and spare things").sheets == ()


def test_a_score_defined_in_the_question_and_an_identity(design) -> None:
    found = m_of(design, "Define Q = (R1 + 3·R2) / 4 for each row.")
    (definition,) = found.definitions
    assert definition.name == "Q"
    assert definition.expression.variables == ("R1", "R2")
    assert definition.expression.text == "(x0+3*x1)/4"
    assert found.identities == ()
    assert definition.expression.value({"R1": 2.0, "R2": 6.0}.get) == 5.0
    assert definition.expression.value({"R1": 2.0}.get) is None
    (other,) = m_of(design, "Let S = round(R2 / R1, 2) hold").definitions
    assert other.expression.text == "round(x0/x1,2)"
    assert other.expression.variables == ("R2", "R1")
    assert other.expression.value({"R1": 0.0, "R2": 1.0}.get) is None
    (identity,) = m_of(design, "Does F4 = F3 + 3 × F2 hold in every row?").identities
    assert (identity.variable, identity.expression.variables) == ("F4", ("F3", "F2"))
    assert identity.expression.text == "x0+3*x1"
    assert m_of(design, "Does F4 = F3 + 3 x F2 hold?").identities[0].expression.text == "x0+3*x1"
    assert m_of(design, "Does F4 = 3 F3 hold?").identities[0].expression.text == "3*x0"
    assert m_of(design, "F4 = (F3 + ) is odd").identities == ()
    assert m_of(design, "F4 = (F3 + F2 for each").identities == ()
    assert m_of(design, "F4 = F3 * (F2 + 1 for each").identities[0].expression.text == "x0"
    assert m_of(design, "Z = 5 and Y = 7").definitions == ()
    assert m_of(design, "Q = F1 and then").definitions[0].expression.source == "F1"
    assert m_of(design, "Q = round(F1) is").definitions == ()


def test_a_weighted_score_of_two_responses(design) -> None:
    for text, symbol in (("score = aR1 + (1 − a)R2", "a"), ("the weight a in a·R1 + (1 - a)·R2", "a"),
                         ("w R1 + (1 - w) R2", "w")):
        (found,) = m_of(design, text).weighted
        assert (found.first, found.second) == ("R1", "R2")
        assert found.symbol == symbol
    assert m_of(design, "R1 + (1 - R1) R2").weighted == ()
    assert m_of(design, "a R1 + (1 - a) R1").weighted == ()


def test_a_tolerance_and_the_decimals_asked(design) -> None:
    assert (m_of(design, "within a tolerance of 1e−6").tolerance, m_of(design, "tolerance 1e-6").tolerance_text) == (
        1e-06, "1e-6")
    assert m_of(design, "cells that are apart by more than 0.005").tolerance == 0.005
    assert m_of(design, "violations beyond 2.5e-3 of the identity").tolerance_text == "2.5e-3"
    assert m_of(design, "no tolerance is given").tolerance is None
    assert m_of(design, "Give it to four decimals.").decimals == 4
    assert m_of(design, "rounded to 3 decimal places").decimals == 3
    assert m_of(design, "with no decimals").decimals == 0
    assert m_of(design, "nothing asked").decimals is None


def test_spans_every_feature_except_and_all_targets(design) -> None:
    assert m_of(design, "Group by F1 to F3").spans == ("F1", "F2", "F3")
    assert m_of(design, "From F3 through F1").spans == ("F1", "F2", "F3")
    assert m_of(design, "F1 and F3").spans == ()
    found = m_of(design, "Group by every feature except F2.")
    assert (found.all_features, found.excluded, found.all_targets) == (True, ("F2",), False)
    found = m_of(design, "For all the other features other than the fin depth and F3, and both responses")
    assert (found.all_features, found.excluded, found.all_targets) == (True, ("F2", "F3"), True)
    assert m_of(design, "Every run. Except nothing. F1").excluded == ()
    assert m_of(design, "A feature of the design").all_features is False


def test_the_unicode_signs_are_normalised() -> None:
    assert normalise("a − b × c ≤ d ≥ e ÷ f · g") == "a - b * c <= d >= e / f * g"
    assert normalise("3 x 4 and F1 x F2") == "3 * 4 and F1 * F2"
    assert normalise("a x") == "a x"


def test_cue_words_by_stem_and_by_phrase() -> None:
    found = stems_of("How many distinct combinations occur, in all rows?")
    assert {stem("combinations"), stem("rows")} <= found
    assert cue("How many combinations?", found, ["combination"])
    assert not cue("x", stems_of("x"), ["combination"])
    assert cue("the number of features", stems_of("the number of features"), ["number of features"])
    assert not cue("the number of items", stems_of("the number of items"), ["number of features"])
    assert (stem("boxes"), stem("studies"), stem("class"), stem("levels"), stem("ones")) == ("box", "study", "class", "level", "ones")


def test_a_part_uses_its_own_mentions_and_the_questions_when_it_has_none(design) -> None:
    whole = m_of(design, "With F1 = 10 give R1 to four decimals. And what about F3?")
    part = make_part(design, "And what about F3?", whole, W)
    assert part.own.variables == ("F3",)
    assert part.m.variables == ("F3",)
    assert part.m.conditions == whole.conditions
    assert part.asked_decimals == 4
    assert part.decimals == 4
    bare = make_part(design, "Anything else?", Mentions(), W)
    assert bare.m.empty
    assert bare.asked_decimals is None
    assert bare.decimals == W.default_decimals
    zero = make_part(design, "Which one?", m_of(design, "no decimals"), W)
    assert zero.decimals == 0
    assert zero.asked_decimals == 0
    assert inherit(Mentions(all_features=True), Mentions(all_features=False, rows=(3,))).rows == (3,)
    assert not Mentions(tolerance=0.0).empty


def test_an_expression_that_cannot_be_evaluated_gives_none() -> None:
    expression = Expression("x", "x0/x1", ("A", "B"))
    assert expression.value({"A": 1.0, "B": 4.0}.get) == 0.25
    assert expression.value({"A": 1.0, "B": 0.0}.get) is None
