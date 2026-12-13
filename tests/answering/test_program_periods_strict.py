"""Strict years (the owner's decision of 30.11.2026, exp/p4): a number of four digits alone is never a sure year. It is
sure only with a time word, a month, quarter, half or date, an open word, or after "in" or "during" at the end of a
sentence or before a verb; "of N", "for N" and a range without a time word go at most to the model's pick. Invented
questions only."""

import pytest

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_periods import (KEPT, NONE, PICK, PROGRAM, Choice, _part_texts, apply_periods,
                                                    decide_periods, read_expressions)
from genai_skopje.answering.understanding import Filter, Part, Period, Understanding

LEXICON = load_lexicon()
SETTINGS = load_answering_settings()
WORDS = SETTINGS.expected_answer_part_words
YEARS = (SETTINGS.program_periods_min_year, SETTINGS.program_periods_max_year)


def _part(*filters: Filter) -> Part:
    return Part("COUNT", "parks", "park", filters=filters)


def _settle(question: str, *parts: Part) -> tuple[list[str], list[str], Understanding, list]:
    reading = Understanding(parts, "count")
    decisions = decide_periods(reading, question, "", LEXICON, part_words=WORDS, years=YEARS)
    fixed, _ = apply_periods(reading, decisions, LEXICON, ())
    return [item.decision for item in decisions], [item.reason for item in decisions], fixed, list(decisions)


@pytest.mark.parametrize("question", [
    "Which parks have a budget of 2000?",
    "How many parcels have an area between 2000 and 2050?",
    "What is the sum of 2019 and 2020 budgets?",
    "How many permits were issued for 2019?",
    "How many benches were painted between 2019 and 2021?",
])
def test_a_number_after_of_or_for_or_in_a_bare_range_is_never_a_sure_year(question: str) -> None:
    found = read_expressions(question, LEXICON, years=YEARS)

    assert found and not any(item.explicit for item in found)


@pytest.mark.parametrize("question", [
    "Which parks have a budget of 2000?",
    "How many parcels have an area between 2000 and 2050?",
    "What is the sum of 2019 and 2020 budgets?",
    "How many permits were issued for 2019?",
])
def test_a_number_that_is_no_sure_year_never_adds_a_condition_the_model_has_not(question: str) -> None:
    decisions, reasons, fixed, _ = _settle(question, _part())

    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and fixed.parts[0].filters == ()


def test_guard_a_bare_range_against_another_model_period_goes_to_the_model_s_pick() -> None:
    model = Filter("year", "2020")

    decisions, _, _, found = _settle("How many benches were painted between 2019 and 2021?", _part(model))

    assert decisions == [PICK] and Choice(by="model", span=found[0].model.span) in found[0].options
    assert len(found[0].options) == 2


@pytest.mark.parametrize("question", ["2019: how many benches were painted?", "2019 saw how many benches painted?"])
def test_guard_a_number_at_the_start_of_a_question_is_never_a_sure_year(question: str) -> None:
    found = read_expressions(question, LEXICON, years=YEARS)

    assert [(item.text, item.explicit) for item in found] == [("2019", False)]


def test_guard_an_empty_question_has_no_expression_and_no_time_condition() -> None:
    decisions, _, fixed, _ = _settle("", _part())

    assert read_expressions("", LEXICON, years=YEARS) == () and decisions == [NONE] and fixed.parts[0].filters == ()


@pytest.mark.parametrize("question", [
    "How many permits were issued in 2019 in Centar?",
    "How many permits were there in 2019 when the plan changed?",
    "How many benches were painted during 2019 across the city?",
    "How many trees were planted in 2019 or how many were cut?",
])
def test_in_or_during_a_year_before_a_word_that_is_no_verb_is_never_sure(question: str) -> None:
    decisions, reasons, fixed, found = _settle(question, _part())

    assert not any(item.explicit for item in found[0].expressions)
    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and fixed.parts[0].filters == ()


@pytest.mark.parametrize(("question", "text"), [
    ("How many benches were painted between the years 2019 and 2021?", "between the years 2019 and 2021"),
    ("How many benches were painted between years 2019 and 2021?", "between years 2019 and 2021"),
])
def test_a_range_with_a_time_word_is_one_sure_range(question: str, text: str) -> None:
    decisions, _, fixed, found = _settle(question, _part())

    assert [(item.text, item.explicit, item.listed) for item in found[0].expressions] == [(text, True, False)]
    assert decisions == [PROGRAM] and fixed.parts[0].filters == (Filter("date", "", Period("2019-01-01",
                                                                                            "2021-12-31")),)


@pytest.mark.parametrize(("question", "expected"), [
    ("How many trees were planted in 2020?", Filter("year", "2020")),
    ("How many trees were planted during 2020?", Filter("year", "2020")),
    ("How many trees in 2020 were oaks?", Filter("year", "2020")),
    ("In 2020, how many trees were planted?", Filter("year", "2020")),
    ("How many trees were planted in the year 2020?", Filter("year", "2020")),
    ("How many trees were planted since 2019?", Filter("date", "2019-01-01", comparator=">=")),
    ("How many trees were planted in Q1 2020?", Filter("date", "", Period("2020-01-01", "2020-03-31"))),
    ("How many trees were planted in March 2020?", Filter("date", "", Period("2020-03-01", "2020-03-31"))),
    ("How many trees were planted on 2020-03-05?", Filter("date", "2020-03-05")),
    ("How many trees were planted from the year 2015 to 2019?", Filter("date", "", Period("2015-01-01",
                                                                                         "2019-12-31"))),
])
def test_guard_a_year_with_a_time_word_a_date_an_open_word_or_in_at_the_end_or_before_a_verb_is_sure(
        question: str, expected: Filter) -> None:
    decisions, _, fixed, _ = _settle(question, _part())

    assert decisions == [PROGRAM] and fixed.parts[0].filters == (expected,)


@pytest.mark.parametrize(("question", "decision"), [
    # Before a plural noun the number is no time at all; before a singular one it is a time too weak to be sure.
    ("How many trees were planted in 2020 budgets?", NONE),
    ("How many trees were planted in 2020 budget?", KEPT),
])
def test_guard_in_a_year_before_a_noun_is_never_sure(question: str, decision: str) -> None:
    decisions, _, fixed, _ = _settle(question, _part())

    assert decisions == [decision] and fixed.parts[0].filters == ()


@pytest.mark.parametrize("question", ["How many trees were planted in 2019.5?",
                                      "How many trees were planted in 2019,5?"])
def test_in_a_number_with_decimals_is_no_end_of_a_sentence_and_never_sure(question: str) -> None:
    decisions, _, fixed, found = _settle(question, _part())

    assert not any(item.explicit for item in found[0].expressions)
    assert decisions[0] != PROGRAM and fixed.parts[0].filters == ()


# Review 2 of the strict years (30.11.2026): a comma is an end only before a clause word, never before a number.
@pytest.mark.parametrize(("question", "text", "explicit"), [
    ("Trees were planted in 2019. How many?", "in 2019", True),
    ("In 2019, 5 parks were built. How many trees?", "In 2019", False),
    ("How many trees were planted in the year 2020 in Centar?", "year 2020", False),
])
def test_a_year_before_a_full_stop_is_sure_and_before_a_comma_and_a_number_or_a_preposition_is_not(
        question: str, text: str, explicit: bool) -> None:
    found = read_expressions(question, LEXICON, years=YEARS)

    assert [(item.text, item.explicit) for item in found] == [(text, explicit)]


# Review 1 of the strict years (30.11.2026): a range with an open word is sure only when no noun, unit or currency
# follows it, by the same check as "in N".
@pytest.mark.parametrize("question", [
    "How many trees have a height from 1950 to 2000 cm?",
    "How many trees have a height from 1950 to 2000 m?",
    "How many trees are from 1950 to 2000 high?",
    "How many projects cost from 1950 to 2000 MKD?",
    "How many projects cost from 1950 to 2000 EUR in Centar?",
    "How many projects cost from 1950 to 2000 thousand denars?",
    "How many fines from 1950 to 2000 each were issued?",
    "How many trees were planted from 2015 to 2019 budget?",
])
def test_a_range_with_an_open_word_before_a_noun_a_unit_or_a_currency_is_never_sure(question: str) -> None:
    decisions, reasons, fixed, found = _settle(question, _part())

    assert found[0].expressions and not any(item.explicit for item in found[0].expressions)
    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and fixed.parts[0].filters == ()


def _change(*filters: Filter, op: str = "CHANGE") -> Part:
    return Part(op, "bench count", "bench", filters=filters)


def test_a_range_with_a_change_word_before_a_unit_or_a_currency_is_no_sure_old_and_new() -> None:
    decisions, reasons, fixed, _ = _settle("How did the bench budget change between 2015 and 2019 EUR?", _change())

    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


def test_guard_a_bare_range_without_a_change_word_is_no_sure_old_and_new() -> None:
    decisions, reasons, fixed, _ = _settle("What was the difference in benches between 2015 and 2019?", _change())

    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


def test_guard_a_change_word_makes_no_bare_range_a_sure_period_of_a_part_that_is_no_change() -> None:
    decisions, reasons, fixed, _ = _settle("How many benches changed colour between 2015 and 2019?", _part())

    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and fixed.parts[0].filters == ()


def test_guard_a_year_before_when_in_a_change_is_never_sure() -> None:
    decisions, reasons, fixed, _ = _settle(
        "By how much did the benches decrease in 2019 when compared to the year 2015?", _change())

    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


# Review 2 of the strict years (the owner's decision of 30.11.2026): after every sure year or range only a whitelist may
# follow: the end, "?", "!", "." or ";" before a space or the end, a verb of "after_year", a month or quarter, or "," or
# " - " before an allowed word. A currency sign, a bracket, a unit, a noun, a preposition or ", in MKD" never.
@pytest.mark.parametrize("question", [
    "How did the price change between 1950 and 2000 €?",
    "How did the price change between 1950 and 2000€?",
    "How did the price change between 1950 and 2000 $?",
    "How did the price change between 1950 and 2000 (MKD)?",
    "How did the price change between 1950 and 2000, in MKD?",
    "How did the price change from 1950 to 2000 €?",
])
def test_a_range_of_a_change_before_a_currency_a_bracket_or_a_preposition_is_no_sure_old_and_new(question: str) -> None:
    decisions, _, fixed, _ = _settle(question, _change())

    assert decisions == [KEPT] and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


@pytest.mark.parametrize("question", [
    "What was the budget in 2000 €?",
    "What was the budget in 2000€?",
    "How many projects cost after 2000 MKD?",
    "How many trees were planted since 2000 cm?",
    "How many trees were planted between the years 2000 and 2050 m2?",
])
def test_a_year_after_in_an_open_word_or_a_time_word_before_a_currency_or_a_unit_is_never_sure(question: str) -> None:
    decisions, _, fixed, found = _settle(question, _part())

    assert not any(item.explicit for item in found[0].expressions)
    assert decisions == [KEPT] and fixed.parts[0].filters == ()


@pytest.mark.parametrize(("question", "part"), [
    ("How many trees were planted since 2019?", _part()),
    ("How many trees were planted in 2020?", _part()),
    ("In 2020, how many trees were planted?", _part()),
    ("Trees were planted in 2019. How many?", _part()),
    ("How many trees were planted from the year 2015 to 2019?", _part()),
    ("How did the bench count change between the years 2015 and 2019?", _change()),
])
def test_guard_a_sure_year_or_range_before_an_end_or_a_clause_stays_sure(question: str, part: Part) -> None:
    decisions, _, _, _ = _settle(question, part)

    assert decisions == [PROGRAM]


# Review 2 of the strict years (the owner's decision of 30.11.2026): a word of change makes a range a sure old and new
# only in the range's own part and only as a verb; a word of value right before the range ("priced", "cost", "from"
# after "increase") makes it no sure time at all.
@pytest.mark.parametrize("question", [
    "What was the difference in rose bushes between 2015 and 2019?",
    "How did the average price change for plots priced between 1950 and 2000?",
    "Did the number of benches increase from 2000 to 2050?",
    "Did the bench count rise from 1950 to 2000?",
])
def test_a_change_word_that_is_no_verb_or_a_value_word_before_the_range_is_no_sure_old_and_new(question: str) -> None:
    decisions, _, fixed, _ = _settle(question, _change())

    assert decisions == [KEPT] and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


def test_a_range_after_a_value_word_is_never_a_sure_period() -> None:
    decisions, _, fixed, found = _settle("How many projects cost from 1950 to 2000?", _part())

    assert not any(item.explicit for item in found[0].expressions)
    assert decisions == [KEPT] and fixed.parts[0].filters == ()


def test_a_change_word_of_another_part_makes_no_range_a_sure_old_and_new() -> None:
    question = ("How much did the benches increase in Centar, and what was the difference in lamps between 2015 and "
                "2019?")
    lamps = Part("CHANGE", "difference in lamps", "lamp")

    decisions, reasons, fixed, _ = _settle(question, _change(), lamps)

    assert (decisions[1], reasons[1]) == (KEPT, "weak_evidence")
    assert (fixed.parts[1].old, fixed.parts[1].new) == ("", "")


# Review 4 (30.11.2026): a range is no sure old and new without a time word, so the forms of a change word are shown by
# the calendar order of two times.
@pytest.mark.parametrize("question", ["By how much was the bench count reduced in 2019 compared with the year 2015?",
                                      "How fast was the bench count declining in 2019 compared with the year 2015?",
                                      "By how much did the bench count drops in 2019 compared with the year 2015?"])
def test_the_other_forms_of_a_change_word_put_two_times_in_calendar_order(question: str) -> None:
    decisions, _, fixed, _ = _settle(question, _change())

    assert decisions == [PROGRAM] and (fixed.parts[0].old, fixed.parts[0].new) == ("2015", "2019")


def test_guard_a_noun_that_looks_like_a_change_word_makes_no_bare_range_of_a_count_sure() -> None:
    decisions, _, fixed, _ = _settle("How many rose bushes were there between 2015 and 2019?", _part())

    assert decisions == [KEPT] and fixed.parts[0].filters == ()


# Review 3 (30.11.2026): a range before its verb of change, at the start of the question, is no sure old and new.
def test_a_range_at_the_start_of_a_question_before_its_verb_of_change_is_no_sure_old_and_new() -> None:
    decisions, _, fixed, _ = _settle("Between 2015 and 2019, how did the bench count change?", _change())

    assert decisions == [KEPT] and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


# Reviews 3 and 4 of the strict years (the owner's decisions of 30.11.2026): a range without a time word is never a
# sure old and new; these were the ways through the earlier rule of a range right after a verb of change.
@pytest.mark.parametrize("question", [
    "How did the bench count change in parks with a budget between 1950 and 2000?",
    "How did the count of benches change in parcels with an area between 2000 and 2050?",
    "How did the count of benches change in districts with a population between 2000 and 2050?",
    "Did the number of benches increase in parks sized between 2000 and 2050?",
    "Did the number of benches increase in streets with a length between 1900 and 2000?",
    "How did the bench count change in projects with a price of between 1950 and 2000?",
    "How did the bench count change in projects priced at between 1950 and 2000?",
    "How did the bench count change in plots of 1950-2000?",
    "How did the bench count change for plots 1950 to 2000?",
    "Did the count rise by between 1950 and 2000?",
    "What was the change in parcels with an area between 2000 and 2050?",
    "What was the increase in benches between 2015 and 2019?",
    "What was the change in benches between 2015 and 2019?",
    "What was the change between 2015 and 2019?",
    "What was the difference in rose and tulip beds between 2015 and 2019?",
    "What was the difference in rose-bushes between 2015 and 2019?",
])
def test_a_range_not_right_after_a_verb_of_change_is_no_sure_old_and_new(question: str) -> None:
    decisions, _, fixed, _ = _settle(question, _change())

    assert decisions == [KEPT] and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


# Review 3 (the owner's decision of 30.11.2026): after a sure year "and" or ", and" may follow only right before a word
# of "after_clause".
@pytest.mark.parametrize("question", ["How many benches were painted in 2015 and how many lamps were fixed in 2016?",
                                      "How many benches were painted in 2015, and how many lamps were fixed in 2016?"])
def test_a_year_before_and_and_a_question_word_is_sure_in_both_parts(question: str) -> None:
    lamps = Part("COUNT", "lamps", "lamp")

    decisions, _, fixed, _ = _settle(question, Part("COUNT", "benches", "bench"), lamps)

    assert decisions == [PROGRAM, PROGRAM]
    assert [part.filters for part in fixed.parts] == [(Filter("year", "2015"),), (Filter("year", "2016"),)]


@pytest.mark.parametrize("question", ["How many roses were planted in 2019 and tulips?",
                                      "How many roses were planted in 2019, and tulips?"])
def test_guard_a_year_before_and_and_no_question_word_is_never_sure(question: str) -> None:
    found = read_expressions(question, LEXICON, years=YEARS)

    assert [(item.text, item.explicit) for item in found] == [("in 2019", False)]


def test_the_own_text_of_a_part_keeps_a_space_between_the_shared_first_piece_and_its_piece() -> None:
    question = "Between 2015 and 2019 the benches changed, how many in Centar and how many in Aerodrom?"

    texts = _part_texts(question, 2, WORDS)

    assert texts == ["Between 2015 and 2019 the benches changed how many in Centar",
                     "Between 2015 and 2019 the benches changed how many in Aerodrom?"]


# Review 3 (30.11.2026): a range with an open word but no time word is an old and new of a change only right after its
# verb too; for a part that is no change it stays a sure period ("from 2015 to 2019?").
@pytest.mark.parametrize("question", ["How did the bench count change in parks with a value from 1950 to 2000?",
                                      "How did the bench count change in projects priced roughly from 1950 to 2000?"])
def test_an_open_range_of_a_change_not_right_after_its_verb_is_no_sure_old_and_new(question: str) -> None:
    decisions, _, fixed, _ = _settle(question, _change())

    assert decisions == [KEPT] and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


# Review 4 (the owner's decision of 30.11.2026, strict): a range without a time word is never a sure period nor a sure
# old and new, with a word of change or without, after "between" or "from" alike: at most the model picks it.
@pytest.mark.parametrize("question", [
    "Did the budget rise significantly from 1950 to 2000?",
    "What was the budget increase between 1950 and 2000?",
    "What was the net change between 2015 and 2019?",
    "What was the percentage change from 2015 to 2019?",
    "How did the bench count change between 2015 and 2019?",
    "How did the bench count change from 2015 to 2019?",
    "How did the bench count change 2015-2019?",
])
def test_a_range_without_a_time_word_is_never_a_sure_old_and_new(question: str) -> None:
    decisions, reasons, fixed, _ = _settle(question, _change())

    assert (decisions, reasons) == ([KEPT], ["weak_evidence"]) and (fixed.parts[0].old, fixed.parts[0].new) == ("", "")


@pytest.mark.parametrize("question", ["How many trees were planted from 2015 to 2019?",
                                      "How many trees were planted in 2015-2019?"])
def test_a_range_without_a_time_word_is_never_a_sure_period(question: str) -> None:
    decisions, _, fixed, found = _settle(question, _part())

    assert not any(item.explicit for item in found[0].expressions)
    assert decisions == [KEPT] and fixed.parts[0].filters == ()


def test_guard_a_range_without_a_time_word_against_another_model_change_goes_to_the_model_s_pick() -> None:
    model = Part("CHANGE", "bench count", "bench", old="2016", new="2019")

    decisions, _, _, found = _settle("How did the bench count change between 2015 and 2019?", model)

    assert decisions == [PICK] and found[0].options[0] == Choice(old="2015", new="2019")


@pytest.mark.parametrize(("question", "part"), [
    ("How did the bench count change between the years 2015 and 2019?", _change()),
    ("How many trees were planted between the years 2015 and 2019?", _part()),
])
def test_guard_a_range_with_a_time_word_stays_sure(question: str, part: Part) -> None:
    decisions, _, _, _ = _settle(question, part)

    assert decisions == [PROGRAM]
