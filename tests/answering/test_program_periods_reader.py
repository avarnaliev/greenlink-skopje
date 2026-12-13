"""The program reads every time expression of a question (exp/p4, the owner's design of 29.11.2026): each with its
readings in inclusive dates, None for an open end. Invented questions only."""

from datetime import date

import pytest

from importlib import resources

from genai_skopje.answering.lexicon import load_lexicon, parse_lexicon
from genai_skopje.answering.program_periods import Conventions, Span, read_conventions, read_expressions

LEXICON = load_lexicon()


def _readings(question: str, conventions: Conventions = Conventions()) -> list[tuple[str, tuple[Span, ...]]]:
    return [(found.text, found.readings) for found in read_expressions(question, LEXICON, conventions)]


def _span(first: str | None, last: str | None) -> Span:
    return Span(date.fromisoformat(first) if first else None, date.fromisoformat(last) if last else None)


def _one(question: str, conventions: Conventions = Conventions()) -> tuple[Span, ...]:
    found = _readings(question, conventions)
    assert len(found) == 1, found
    return found[0][1]


@pytest.mark.parametrize(("question", "first", "last"), [
    ("How many benches were painted in 2019?", "2019-01-01", "2019-12-31"),
    ("What was the 2019 lamp budget in Lisice?", "2019-01-01", "2019-12-31"),
    ("How many lamps were fixed during calendar year 2021?", "2021-01-01", "2021-12-31"),
    ("How many benches were painted between 2015 and 2019?", "2015-01-01", "2019-12-31"),
    ("How many benches were painted in 2015-2019?", "2015-01-01", "2019-12-31"),
    ("How many benches were painted in 2015–2019?", "2015-01-01", "2019-12-31"),
    ("How many benches were painted from 2015 to 2019?", "2015-01-01", "2019-12-31"),
    ("How many benches were painted from 2015 through 2019?", "2015-01-01", "2019-12-31"),
    ("How many lamps were fixed in March 2016?", "2016-03-01", "2016-03-31"),
    ("How many lamps were fixed in Feb 2016?", "2016-02-01", "2016-02-29"),
    ("How many lamps were fixed between March and May 2016?", "2016-03-01", "2016-05-31"),
    ("How many lamps were fixed from November 2015 through February 2016?", "2015-11-01", "2016-02-29"),
    ("How many lamps were fixed in Q2 2017?", "2017-04-01", "2017-06-30"),
    ("How many lamps were fixed in the third quarter of 2017?", "2017-07-01", "2017-09-30"),
    ("How many lamps were fixed in 2017 Q4?", "2017-10-01", "2017-12-31"),
    ("How many lamps were fixed in the first half of 2018?", "2018-01-01", "2018-06-30"),
    ("How many lamps were fixed in H2 2018?", "2018-07-01", "2018-12-31"),
    ("How many lamps were fixed on 3 March 2016?", "2016-03-03", "2016-03-03"),
    ("How many lamps were fixed on March 3, 2016?", "2016-03-03", "2016-03-03"),
    ("How many lamps were fixed on 2016-03-03?", "2016-03-03", "2016-03-03"),
    ("How many lamps were fixed on 2016/03/03?", "2016-03-03", "2016-03-03"),
    ("How many lamps were fixed from 1 to 15 March 2016?", "2016-03-01", "2016-03-15"),
    ("How many lamps were fixed on 25/12/2016?", "2016-12-25", "2016-12-25"),
    ("How many lamps were fixed on 12/25/2016?", "2016-12-25", "2016-12-25"),
])
def test_each_closed_expression_is_read_with_its_inclusive_dates(question: str, first: str, last: str) -> None:
    assert _one(question) == (_span(first, last),)


def test_a_range_and_a_year_give_their_values_for_a_change() -> None:
    found = read_expressions("How did the bench count change between 2015 and 2019?", LEXICON)
    single = read_expressions("How many benches in 2019 and how many on 3 March 2016?", LEXICON)

    assert [item.ends for item in found] == [("2015", "2019")]
    assert [item.value for item in single] == ["2019", "2016-03-03"]
    # A month is no one value.
    assert [item.value for item in read_expressions("How many benches in May 2019?", LEXICON)] == [None]


def test_every_expression_of_a_question_is_found_in_order() -> None:
    found = _readings("How many benches were painted in 2015, and how many in March 2019?")

    assert [text for text, _ in found] == ["in 2015", "in March 2019"]


@pytest.mark.parametrize("question", [
    "How many lamps were fixed on 31 February 2016?",
    "How many benches were painted between 2019 and 2015?",
    "How many benches were painted in the 2019/20 season?",
    "How many benches were painted at the end of 2019?",
    "How many benches were painted in mid-2019?",
    "How many benches were painted in week 12 of 2020?",
    "How many benches were painted in the last 5 years?",
    # A season the lexicon does not define leaves its year unread, never read as the whole year.
    "How many lamps were fixed in winter 2016?",
])
def test_an_expression_the_program_cannot_read_surely_has_no_reading(question: str) -> None:
    found = _readings(question)

    assert len(found) == 1 and found[0][1] == ()


@pytest.mark.parametrize("question", [
    "",
    "How many parks have more than 2000 trees?",
    "Which parks cover at least 1500 m2?",
    "How many rows are in permits_2019.csv?",
    "What does report 2019.pdf say about lamps?",
])
def test_a_number_that_is_no_time_and_an_undefined_season_are_no_expression(question: str) -> None:
    assert _readings(question) == []


@pytest.mark.parametrize(("question", "text", "spans"), [
    ("How many benches were painted since 2015?", "since 2015", [("2015-01-01", None)]),
    ("How many benches were painted starting from May 2015?", "starting from May 2015", [("2015-05-01", None)]),
    ("How many benches were painted after 2015?", "after 2015", [("2016-01-01", None)]),
    ("How many benches were painted after March 2015?", "after March 2015", [("2015-04-01", None)]),
    ("How many benches were painted after 1 March 2015?", "after 1 March 2015", [("2015-03-02", None)]),
    ("How many benches were painted before 2015?", "before 2015", [(None, "2014-12-31")]),
    ("How many benches were painted before the second quarter of 2015?", "before the second quarter of 2015",
     [(None, "2015-03-31")]),
    ("How many benches were painted on or before 2015?", "on or before 2015", [(None, "2015-12-31")]),
    ("How many benches were painted through June 2015?", "through June 2015", [(None, "2015-06-30")]),
    # English leaves it open whether "until" and "by" take their time in: both readings.
    ("How many benches were painted until 2015?", "until 2015", [(None, "2015-12-31"), (None, "2014-12-31")]),
    ("How many benches were painted by March 2016?", "by March 2016", [(None, "2016-03-31"), (None, "2016-02-29")]),
    # "from" alone: from it on, or the year itself.
    ("How many benches from 2015 were painted?", "from 2015", [("2015-01-01", None), ("2015-01-01", "2015-12-31")]),
    ("How many benches were painted from 2015 onwards?", "from 2015 onwards", [("2015-01-01", None)]),
    ("How many benches were painted in 2015 or later?", "in 2015 or later", [("2015-01-01", None)]),
    ("How many benches were painted in 2015 or earlier?", "in 2015 or earlier", [(None, "2015-12-31")]),
])
def test_an_open_word_opens_the_period_with_or_without_its_time(question: str, text: str,
                                                                spans: list[tuple[str | None, str | None]]) -> None:
    found = read_expressions(question, LEXICON)

    assert [(item.text, item.readings) for item in found] == [(text, tuple(_span(*span) for span in spans))]
    assert found[0].bound and found[0].value is None and found[0].ends is None


def test_a_range_is_never_opened_and_an_unclear_time_stays_unread() -> None:
    assert _readings("How many benches were painted from 2015 until 2019?") == [
        ("from 2015 until 2019", (_span("2015-01-01", "2019-12-31"),))]
    assert _readings("How many benches were painted since the end of 2019?") == [("since the end of 2019", ())]


@pytest.mark.parametrize(("context", "orders", "order"), [
    ("Dates are written dd/mm/yyyy.", frozenset(), "dmy"),
    ("Dates are written month-first.", frozenset(), "mdy"),
    ("Dates are dd/mm/yyyy here and mm/dd/yyyy there.", frozenset(), ""),
    ("", frozenset(), ""),
    # The order of the source's date columns comes before the Context's.
    ("Dates are written dd/mm/yyyy.", frozenset({"mdy"}), "mdy"),
    ("", frozenset({"dmy", "mdy"}), ""),
])
def test_the_order_of_a_date_in_numbers_comes_from_the_source_else_the_context(context: str, orders: frozenset[str],
                                                                                order: str) -> None:
    assert read_conventions(context, LEXICON, orders).date_order == order


@pytest.mark.parametrize(("order", "spans"), [
    ("dmy", [("2016-04-03", "2016-04-03")]),
    ("mdy", [("2016-03-04", "2016-03-04")]),
    ("", [("2016-04-03", "2016-04-03"), ("2016-03-04", "2016-03-04")]),
])
def test_a_date_whose_parts_do_not_show_the_order_is_read_in_the_known_order_else_both_ways(
        order: str, spans: list[tuple[str, str]]) -> None:
    found = read_expressions("How many lamps were fixed on 3/4/2016?", LEXICON, Conventions(date_order=order))

    assert [item.readings for item in found] == [tuple(_span(*span) for span in spans)]
    assert found[0].value == (spans[0][0] if order else None)


@pytest.mark.parametrize(("context", "start"), [
    ("The fiscal year runs from July to June.", 7),
    ("Amounts are per financial year ending 30 June.", 7),
    ("The fiscal year starts in January.", 1),
    ("Amounts are in denars.", None),
    ("The fiscal year runs from July to June; the FY of the agency starts in April.", None),
])
def test_the_first_month_of_a_fiscal_year_comes_from_the_context(context: str, start: int | None) -> None:
    assert read_conventions(context, LEXICON).fiscal_start == start


@pytest.mark.parametrize(("question", "start", "spans"), [
    ("How much was spent in FY2019/20?", 7, [("2019-07-01", "2020-06-30")]),
    ("How much was spent in the 2019/20 fiscal year?", 7, [("2019-07-01", "2020-06-30")]),
    ("How much was spent in fiscal year 2019?", 7, [("2019-07-01", "2020-06-30"), ("2018-07-01", "2019-06-30")]),
    ("How much was spent in fiscal year 2019?", 1, [("2019-01-01", "2019-12-31")]),
    ("How much was spent in FY2019/21?", 7, []),
    ("How much was spent in FY2019?", None, []),
])
def test_a_fiscal_year_is_read_with_the_first_month_of_the_context(question: str, start: int | None,
                                                                   spans: list[tuple[str, str]]) -> None:
    assert _one(question, Conventions(fiscal_start=start)) == tuple(_span(*span) for span in spans)


@pytest.mark.parametrize(("context", "year"), [
    ("Assume the current year is 2024.", 2024),
    ("Figures are as of 31 December 2023.", 2023),
    ("Figures are as of 2023; the reference year is 2024.", None),
    ("Figures are in denars.", None),
])
def test_the_reference_year_comes_from_the_context_when_it_names_one(context: str, year: int | None) -> None:
    assert read_conventions(context, LEXICON).reference_year == year


@pytest.mark.parametrize(("question", "spans"), [
    ("How many benches were painted in the last 5 years?", [("2020-01-01", "2024-12-31"),
                                                            ("2019-01-01", "2023-12-31")]),
    ("How many benches were painted over the past three years?", [("2022-01-01", "2024-12-31"),
                                                                  ("2021-01-01", "2023-12-31")]),
])
def test_the_last_years_count_back_from_the_reference_year_with_it_or_without_it(
        question: str, spans: list[tuple[str, str]]) -> None:
    assert _one(question, Conventions(reference_year=2024)) == tuple(_span(*span) for span in spans)


def test_a_season_the_lexicon_defines_is_read_and_one_over_the_new_year_both_ways() -> None:
    text = resources.files("genai_skopje.answering").joinpath("lexicon.toml").read_text(encoding="utf-8")
    seasons = parse_lexicon(text.replace("[question_periods.seasons]\n",
                                         "[question_periods.seasons]\nsummer = [6, 8]\nwinter = [12, 2]\n", 1), "x")

    summer = read_expressions("How many lamps were fixed in summer 2016?", seasons)
    winter = read_expressions("How many lamps were fixed in winter 2016?", seasons)

    assert [item.readings for item in summer] == [(_span("2016-06-01", "2016-08-31"),)]
    assert [item.readings for item in winter] == [(_span("2015-12-01", "2016-02-29"),
                                                   _span("2016-12-01", "2017-02-28"))]


@pytest.mark.parametrize(("question", "conventions"), [
    ("How many stops does route 2020 have?", Conventions()),
    ("Which permit has ID 2018?", Conventions()),
    ("Which park has a total of 2019 trees?", Conventions()),
    ("Which park has an area of 2500 m2?", Conventions()),
    ("Which project had a budget of 2000 denars?", Conventions()),
    ("How many benches are there for 1000 residents?", Conventions()),
    ("Which owners hold parcels 2019-2021?", Conventions()),
    ("How many trees are in zone 2019-20?", Conventions(fiscal_start=7)),
])
def test_a_number_after_an_identifier_or_before_a_unit_or_a_counted_noun_is_no_year(
        question: str, conventions: Conventions) -> None:
    assert read_expressions(question, LEXICON, conventions, years=(1900, 2100)) == ()


def test_a_year_outside_the_plausible_range_is_never_a_time() -> None:
    question = "How many benches were painted in 1850?"

    assert read_expressions(question, LEXICON, years=(1900, 2100)) == ()
    assert [item.text for item in read_expressions(question, LEXICON, years=(1800, 2100))] == ["in 1850"]


def test_only_a_time_word_or_a_preposition_before_a_year_makes_it_explicit() -> None:
    found = read_expressions("What was the 2019 lamp budget, and how many lamps were fixed in 2020?", LEXICON,
                             years=(1900, 2100))

    assert [(item.text, item.explicit) for item in found] == [("2019", False), ("in 2020", True)]


@pytest.mark.parametrize(("question", "order", "text", "spans"), [
    ("How many lamps were fixed from 1/3/2019 to 5/3/2019?", "dmy", "from 1/3/2019 to 5/3/2019",
     [("2019-03-01", "2019-03-05")]),
    ("How many lamps were fixed from 1/3/2019 to 5/3/2019?", "", "from 1/3/2019 to 5/3/2019",
     [("2019-03-01", "2019-03-05"), ("2019-01-03", "2019-05-03")]),
    ("How many lamps were fixed between 2019-03-01 and 2019-03-05?", "", "between 2019-03-01 and 2019-03-05",
     [("2019-03-01", "2019-03-05")]),
    ("How many lamps were fixed 25/12/2018-5/1/2019?", "", "25/12/2018-5/1/2019", [("2018-12-25", "2019-01-05")]),
])
def test_two_dates_joined_as_a_range_are_one_range(question: str, order: str, text: str,
                                                   spans: list[tuple[str, str]]) -> None:
    found = read_expressions(question, LEXICON, Conventions(date_order=order))

    assert [(item.text, item.readings) for item in found] == [(text, tuple(_span(*span) for span in spans))]


@pytest.mark.parametrize(("question", "texts"), [
    ("How many lamps were fixed in 2015 and 2019?", ["in 2015", "2019"]),
    ("How many lamps were fixed in March and May 2019?", ["May 2019"]),
    ("How many lamps were fixed in Q4 2019 or Q1 2020?", ["in Q4 2019", "Q1 2020"]),
])
def test_the_times_of_a_list_are_marked_as_listed(question: str, texts: list[str]) -> None:
    found = read_expressions(question, LEXICON)

    assert [(item.text, item.listed) for item in found] == [(text, True) for text in texts]
