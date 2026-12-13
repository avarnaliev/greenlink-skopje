"""The program decides the period of each part (exp/p4, the owner's design of 29.11.2026): one sure reading replaces
the model's period (period_program); the same as the model's changes nothing; several readings, or one the model's
period contradicts, go to the model to pick; an expression the program cannot read keeps the model's period
(period_ambiguous). The period goes where the model's goes: a time filter of the part, or old and new of a change.
Invented questions only."""

from datetime import date

import pytest

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_periods import (AGREE, DEPENDENT, KEPT, NONE, PICK, PROGRAM, Choice, Span,
                                                    apply_periods, decide_periods)
from genai_skopje.answering.understanding import EXCLUDE, Filter, Part, Period, Understanding

LEXICON = load_lexicon()
WORDS = load_answering_settings().expected_answer_part_words
CENTAR = Filter("district", "Centar")


def _span(first: str | None, last: str | None) -> Span:
    return Span(date.fromisoformat(first) if first else None, date.fromisoformat(last) if last else None)


def _count(*filters: Filter, op: str = "COUNT", **fields: object) -> Part:
    return Part(op, "benches", "bench", filters=filters, **fields)


def _settle(question: str, *parts: Part, marks: tuple[str, ...] = (), context: str = ""
            ) -> tuple[list[str], Understanding, tuple[str, ...], list]:
    reading = Understanding(parts, "count")
    decisions = decide_periods(reading, question, context, LEXICON, part_words=WORDS)
    fixed, marked = apply_periods(reading, decisions, LEXICON, marks)
    return [item.decision for item in decisions], fixed, marked, list(decisions)


def test_one_sure_reading_replaces_a_model_period_it_cannot_read() -> None:
    model = Filter("painted", "", Period("the first half of 2015", "the first half of 2015"))

    decisions, fixed, marks, _ = _settle("How many benches in Centar were painted in the first half of 2015?",
                                         _count(CENTAR, model), marks=("period_unread",))

    assert decisions == [PROGRAM]
    assert fixed.parts[0].filters == (CENTAR, Filter("painted", "", Period("2015-01-01", "2015-06-30")))
    assert marks == ("period_program",)


def test_the_same_reading_as_the_model_s_changes_nothing() -> None:
    part = _count(CENTAR, Filter("year", "2019"))

    decisions, fixed, marks, _ = _settle("How many benches in Centar were painted in 2019?", part)

    assert decisions == [AGREE] and fixed.parts == (part,) and marks == ()


def test_a_range_the_model_wrote_as_two_bounds_is_the_same_reading() -> None:
    part = _count(Filter("painted", "2015-01-01", comparator=">="), Filter("painted", "2019-12-31", comparator="<="))

    assert _settle("How many benches were painted between 2015 and 2019?", part)[0] == [AGREE]


def test_a_part_without_a_model_period_gets_the_program_s_with_the_lexicon_s_column() -> None:
    _, year, _, _ = _settle("How many benches in Centar were painted in 2019?", _count(CENTAR))
    _, since, _, _ = _settle("How many benches in Centar were painted since May 2019?", _count(CENTAR))

    assert year.parts[0].filters == (CENTAR, Filter("year", "2019"))
    assert since.parts[0].filters == (CENTAR, Filter("date", "2019-05-01", comparator=">="))


def test_the_program_s_reading_replaces_every_time_filter_of_the_model_at_the_first() -> None:
    part = _count(Filter("painted", "2014", comparator=">"), CENTAR, Filter("painted", "", Period("x", "y")))

    _, fixed, marks, _ = _settle("How many benches in Centar were painted from the year 2016 through 2019?", part,
                                 marks=("period_unread", "depends_added"))

    assert fixed.parts[0].filters == (Filter("painted", "", Period("2016-01-01", "2019-12-31")), CENTAR)
    # Another mark stays.
    assert marks == ("depends_added", "period_program")


def test_a_reading_the_model_s_period_contradicts_goes_to_a_pick_with_both() -> None:
    part = _count(Filter("year", "2018"))

    decisions, fixed, marks, found = _settle("How many benches were painted in 2019?", part)

    assert decisions == [PICK] and fixed.parts == (part,) and marks == ()
    assert found[0].options == (Choice(_span("2019-01-01", "2019-12-31")),
                                Choice(_span("2018-01-01", "2018-12-31"), by="model"))


def test_several_readings_go_to_a_pick() -> None:
    _, _, _, found = _settle("How many benches were painted until 2015?", _count())

    assert found[0].decision == PICK
    assert found[0].options == (Choice(_span(None, "2015-12-31")), Choice(_span(None, "2014-12-31")))


def test_an_expression_the_program_cannot_read_keeps_the_model_s_period_and_is_marked() -> None:
    part = _count(Filter("year", "2019"))

    decisions, fixed, marks, found = _settle("How many benches were painted at the end of 2019?", part)

    assert decisions == [KEPT] and found[0].reason == "unread_expression"
    assert fixed.parts == (part,) and marks == ("period_ambiguous",)


def test_without_any_time_words_no_model_period_agrees_and_a_model_period_goes_to_a_pick() -> None:
    assert _settle("How many benches are green?", _count(CENTAR))[0] == [NONE]
    _, _, _, found = _settle("How many benches are green?", _count(Filter("year", "2019")))
    assert found[0].decision == PICK
    assert found[0].options == (Choice(None), Choice(_span("2019-01-01", "2019-12-31"), by="model"))


def test_a_part_without_words_of_time_in_its_piece_keeps_the_model_s() -> None:
    question = "How many benches were painted in 2015, and what share of them were green?"
    share = _count(Filter("year", "2015"), op="SHARE")

    decisions, fixed, _, found = _settle(question, _count(), share)

    # Both parts name benches, so neither owns its piece (review 2 of exp/p4): the model's periods stay.
    assert decisions == [KEPT, AGREE] and found[0].reason == "shared"
    assert fixed.parts[1] == share


def test_a_part_computed_from_others_and_an_excluded_time_are_never_changed() -> None:
    excluded = Filter("year", "2016", polarity=EXCLUDE)
    question = "How many benches were painted in 2015?"

    # Two parts and one piece: the first is given every expression, so it is not sure either (review of exp/p4).
    assert _settle(question, _count(), _count(op="SHARE", depends_on=(1,)))[0] == [KEPT, DEPENDENT]
    _, fixed, _, _ = _settle(question, _count(excluded))
    assert fixed.parts[0].filters == (excluded, Filter("year", "2015"))


def test_a_change_gets_old_and_new_from_the_ends_of_its_range_or_its_two_times_in_order() -> None:
    # A range is sure only with a time word (review 4 of the strict years, 30.11.2026).
    _, ranged, marks, _ = _settle("How did the bench count change from the year 2015 to 2019?", _count(op="CHANGE"))
    _, two, _, _ = _settle("What was the change in benches between 1 March 2016 and 1 May 2016?", _count(op="CHANGE"))
    decisions, agreed, _, _ = _settle("How did the bench count change from 2015 to 2019?",
                                      _count(op="CHANGE", old="2015", new="2019"))
    _, _, _, picked = _settle("How many more benches were there in 2019 than in 2015?",
                              _count(op="CHANGE", old="2015", new="2019"))

    assert (ranged.parts[0].old, ranged.parts[0].new, marks) == ("2015", "2019", ("period_program",))
    assert (two.parts[0].old, two.parts[0].new) == ("2016-03-01", "2016-05-01")
    assert decisions == [AGREE] and agreed.parts[0].filters == ()
    assert picked[0].decision == PICK
    # The order the times appear in is no evidence of old and new (review of exp/p4): both orders, the model's one of
    # them.
    assert picked[0].options == (Choice(old="2019", new="2015"), Choice(old="2015", new="2019"))


def test_a_date_in_numbers_is_read_in_the_context_s_order() -> None:
    question = "How many benches were painted on 3/4/2016?"

    _, dmy, _, _ = _settle(question, _count(), context="Dates are dd/mm/yyyy.")
    _, mdy, _, _ = _settle(question, _count(), context="Dates are mm/dd/yyyy.")
    decisions, _, _, _ = _settle(question, _count())

    assert dmy.parts[0].filters == (Filter("date", "2016-04-03"),)
    assert mdy.parts[0].filters == (Filter("date", "2016-03-04"),)
    assert decisions == [PICK]


def test_period_unread_stays_while_an_excluded_time_stays_unread() -> None:
    excluded = Filter("painted", "", Period("the odd weeks of 2018", "the odd weeks of 2018"), polarity=EXCLUDE)

    _, fixed, marks, _ = _settle("How many benches were painted in 2019?", _count(excluded),
                                 marks=("period_unread",))

    assert fixed.parts[0].filters == (excluded, Filter("year", "2019"))
    assert marks == ("period_unread", "period_program")


@pytest.mark.parametrize(("column", "value"), [("route", "2020"), ("code", "2015")])
def test_a_year_like_value_of_an_identifier_column_is_no_time(column: str, value: str) -> None:
    identifier = Filter(column, value)

    decisions, fixed, _, _ = _settle("How many trips on that line ran in 2019?", _count(identifier))

    assert decisions == [PROGRAM]
    assert fixed.parts[0].filters == (identifier, Filter("year", "2019"))


def test_time_conditions_of_different_columns_are_never_merged_into_one() -> None:
    part = _count(Filter("issued", "2015", comparator=">="), Filter("expires", "2019", comparator="<="))

    decisions, fixed, marks, found = _settle("How many permits were valid from 2016 through 2019?", part)

    assert decisions == [KEPT] and found[0].reason == "several_time_columns"
    assert fixed.parts == (part,) and marks == ("period_ambiguous",)


def test_a_year_that_is_no_explicit_time_phrase_is_never_added_to_a_part() -> None:
    question = "What was the 2019 lamp budget in Lisice?"

    decisions, fixed, _, found = _settle(question, _count())
    agreed, _, _, _ = _settle(question, _count(Filter("year", "2019")))

    assert decisions == [KEPT] and found[0].reason == "weak_evidence" and fixed.parts[0].filters == ()
    assert agreed == [AGREE]


@pytest.mark.parametrize("question", ["How many lamps were fixed in March and May 2019?",
                                      "How many lamps were fixed in 2015 and 2019?",
                                      "How many lamps were fixed in Q4 2019 and Q1 2020?"])
def test_a_part_of_a_list_is_never_a_sure_reading(question: str) -> None:
    decisions, fixed, marks, found = _settle(question, _count())

    assert decisions == [KEPT] and found[0].reason == "list"
    assert fixed.parts[0].filters == () and marks == ("period_ambiguous",)


def test_a_list_of_times_that_follow_each_other_is_offered_whole_against_the_model_s() -> None:
    part = _count(Filter("quarter", "", Period("2019-10-01", "2019-12-31")))

    _, _, _, found = _settle("How many lamps were fixed in Q4 2019 and Q1 2020?", part)

    assert found[0].decision == PICK
    assert found[0].options == (Choice(_span("2019-10-01", "2020-03-31")),
                                Choice(_span("2019-10-01", "2019-12-31"), by="model"))


def test_without_a_change_word_the_order_of_two_times_is_no_old_and_new() -> None:
    decisions, fixed, marks, found = _settle("How many more trees were there in 2019 than in 2015?",
                                             _count(op="CHANGE"))

    assert decisions == [KEPT] and found[0].reason == "change_order"
    assert (fixed.parts[0].old, fixed.parts[0].new) == ("", "") and marks == ("period_ambiguous",)
    assert found[0].candidates == (Choice(old="2019", new="2015"), Choice(old="2015", new="2019"))


# Both years in whitelisted forms (review 2 of exp/p4): "compared with 2015" alone is no sure year; "in 2019" is sure
# before a verb, never before "when" (strict years, the owner's decision of 30.11.2026).
@pytest.mark.parametrize("question", ["How much did the bench count increase in 2019, compared with the count in 2015?",
                                      "By how much did the benches decrease in 2019 compared to the year 2015?"])
def test_with_a_change_word_old_and_new_follow_the_calendar(question: str) -> None:
    decisions, fixed, _, _ = _settle(question, _count(op="CHANGE"))

    assert decisions == [PROGRAM] and (fixed.parts[0].old, fixed.parts[0].new) == ("2015", "2019")


def test_a_part_given_every_expression_keeps_the_model_s_period_so_a_denominator_stays_whole() -> None:
    planted = Part("COUNT", "trees", "tree", filters=(Filter("district", "Centar"), Filter("year", "2019")))
    every = Part("COUNT", "all trees", "tree", filters=(Filter("district", "Centar"),))
    share = Part("SHARE", "share", "tree", depends_on=(1, 2))

    decisions, fixed, _, found = _settle("What share of all trees in Centar were planted in 2019?",
                                         planted, every, share)

    assert decisions == [AGREE, KEPT, DEPENDENT] and found[1].reason == "shared"
    assert fixed.parts == (planted, every, share)


def test_parts_the_model_ordered_otherwise_than_the_question_are_never_sure() -> None:
    question = "How many benches were painted in 2015, and how many lamps were fixed since 2019?"
    lamps, benches = Part("COUNT", "lamps", "lamp"), Part("COUNT", "benches", "bench")

    decisions, fixed, _, found = _settle(question, lamps, benches)

    assert decisions == [KEPT, KEPT] and [item.reason for item in found] == ["shared", "shared"]
    assert fixed.parts == (lamps, benches)
