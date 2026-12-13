"""Dates written without a year (30.11.2026): the year of the Context, of the calendar, or every candidate."""

from dataclasses import replace
from datetime import date

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.gtfs.entities import extract_mentions
from genai_skopje.gtfs.facts import Feed, Mentions
from genai_skopje.gtfs.gather import gather_facts
from genai_skopje.gtfs.yearless import context_year, yearless_dates
from gtfs.minifeed import TEXTS

CFG = load_run_settings(None).answering
# A calendar from 2026-06-01 to 2027-06-30.
CALENDAR = ("service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WD,1,1,1,1,1,0,0,20260601,20270630\n")
FEED = Feed.from_csv_texts({"calendar": CALENDAR})


def test_the_year_is_the_one_a_sentence_of_the_context_gives() -> None:
    assert context_year("The data is for 2026. Times are local.") == 2026
    assert context_year("Round to one decimal.") is None
    # Two sentences with two years, or one sentence with two: no single year.
    assert context_year("Valid in 2026. Replaced in 2027.") is None
    assert context_year("From 2026 to 2027.") is None


@pytest.mark.parametrize("text", ["on 5 December", "on December 5", "on December 5th", "on the 5th of December",
                                  "on 5 dec."])
def test_a_day_and_a_month_get_the_year_of_the_context(text: str) -> None:
    assert yearless_dates(f"How many trips run {text}?", "The data is for 2026.", None, 8) == [date(2026, 12, 5)]


def test_the_calendar_gives_the_year_when_only_one_year_covers_the_day() -> None:
    assert yearless_dates("Trips on 5 December?", "", FEED, 8) == [date(2026, 12, 5)]
    assert yearless_dates("Trips on March 5?", "", FEED, 8) == [date(2027, 3, 5)]


def test_every_year_the_calendar_covers_is_a_candidate_up_to_the_limit() -> None:
    assert yearless_dates("Trips on 15 June?", "", FEED, 8) == [date(2026, 6, 15), date(2027, 6, 15)]
    assert yearless_dates("Trips on 15 June?", "", FEED, 1) == [date(2026, 6, 15)]


def test_a_day_with_no_year_to_take_is_left_out() -> None:
    assert yearless_dates("Trips on 5 December?", "", None, 8) == []
    assert yearless_dates("Trips on 5 December?", "", Feed({}), 8) == []
    assert yearless_dates("Trips on 5 January?", "", Feed.from_csv_texts({"calendar": CALENDAR.replace("20270630", "20261229")}),
                          8) == []     # outside the calendar
    assert yearless_dates("Trips on 30 February?", "The data is for 2026.", None, 8) == []


def test_a_date_with_a_year_or_a_month_with_a_year_is_not_a_day_without_one() -> None:
    assert yearless_dates("Trips on 5 December 2026, in March 2027 and on 2026-12-05?", "", FEED, 8) == []


def test_the_exception_dates_of_the_calendar_give_their_year_too() -> None:
    feed = Feed.from_csv_texts({"calendar_dates": "service_id,date,exception_type\nWD,20251225,2\n"})
    assert yearless_dates("Trips on 25 December?", "", feed, 8) == [date(2025, 12, 25)]


def test_the_mentions_hold_the_date_without_a_year_and_that_the_question_asked_it() -> None:
    feed = Feed.from_csv_texts(TEXTS)
    found = extract_mentions(feed, "How many trips run on 4 April?", "The extract covers 6 April too.", CFG)

    assert found.dates == (date(2026, 4, 4), date(2026, 4, 6)) and found.question_dates == (date(2026, 4, 4),)


def test_the_days_of_calendar_dates_are_in_the_sheet_without_any_entity() -> None:
    feed = Feed.from_csv_texts(TEXTS)
    names = [fact.name for fact in gather_facts(feed, Mentions(), CFG, "Is there live data?")]

    assert "weekday of 2026-04-04" in names and "weekday of 2026-04-06" in names
    # With more such days than the setting allows they are not all added.
    many = replace(CFG, gtfs_exception_dates_max=1)
    assert "weekday of 2026-04-04" not in [fact.name for fact in gather_facts(feed, Mentions(), many, "")]


def test_may_is_a_month_only_with_a_capital_letter() -> None:
    verb = "Which trips of route 5 may stop at stop 12 may be skipped?"
    assert yearless_dates(verb, "The data is for 2026.", None, 8) == []
    assert yearless_dates("Trips on 5 May?", "The data is for 2026.", None, 8) == [date(2026, 5, 5)]
    assert yearless_dates("Trips on May 5th?", "The data is for 2026.", None, 8) == [date(2026, 5, 5)]
    assert yearless_dates("Trips on the 5th of May?", "The data is for 2026.", None, 8) == [date(2026, 5, 5)]
