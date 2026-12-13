"""A named holiday with a fixed date is a date of the part (30.11.2026): the lexicon is a setting, the year comes from the
Context or from the calendar when it covers one year only; a holiday that moves needs no calculation here."""

from datetime import date

from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.holidays import holiday_dates
from genai_skopje.gtfs.menu import make_scope, sure_kinds_of
from genai_skopje.gtfs.entities import Picked
from gtfs.minifeed import TEXTS
from gtfs.test_gtfs_menu import CFG, FEED, NO_PICK, ask, found_for

LEXICON = ("12-24 christmas eve", "12-25 christmas day", "12-25 christmas", "01-01 new year's day",
           "12-31 new year's eve")


def test_a_holiday_by_its_name_is_a_date_of_the_year_given() -> None:
    assert holiday_dates("Is Christmas Day a working day?", (2026,), LEXICON) == (date(2026, 12, 25),)


def test_the_longest_name_wins_and_the_order_is_that_of_the_text() -> None:
    got = holiday_dates("Compare New Year’s Eve with Christmas Eve, not Christmas.", (2026,), LEXICON)
    assert got == (date(2026, 12, 31), date(2026, 12, 24), date(2026, 12, 25))


def test_no_year_or_an_unknown_name_gives_no_date() -> None:
    assert holiday_dates("Christmas Day", (), LEXICON) == ()
    assert holiday_dates("Easter Sunday", (2026,), LEXICON) == ()
    assert holiday_dates("a christmassy mood", (2026,), LEXICON) == ()


def test_a_malformed_entry_of_the_lexicon_is_left_out() -> None:
    assert holiday_dates("Boxing Day", (2026,), ("13-40 boxing day", "nonsense", "12-26 boxing day")) == (
        date(2026, 12, 26),)


def test_the_part_takes_the_date_of_the_holiday_with_the_year_of_the_context() -> None:
    found = found_for("How many trips run on Christmas Eve?", "The data is for 2027.")
    scope = make_scope(FEED, found, "How many trips run on Christmas Eve?", CFG, Picked())
    assert scope.dates[:1] == (date(2027, 12, 24),) and scope.part_dates == (date(2027, 12, 24),)


def test_the_calendar_gives_the_year_when_it_covers_one_and_the_context_none() -> None:
    sentences = ask("date_service", "How many trips run on Christmas Eve?")
    assert any(text.startswith("On 2026-12-24") for text in sentences)


def test_a_calendar_of_two_years_and_no_year_in_the_context_leaves_the_holiday_out() -> None:
    two = TEXTS["calendar"].replace("20261229", "20271231")
    feed = Feed.from_csv_texts({**TEXTS, "calendar": two, "calendar_dates": "service_id,date,exception_type\n"})
    found = found_for("How many trips run on Christmas Eve?", "", feed)
    scope = make_scope(feed, found, "How many trips run on Christmas Eve?", CFG, Picked())
    assert scope.dates == () and scope.part_dates == ()


def test_a_part_with_a_holiday_is_sure_of_the_kind_for_dates() -> None:
    part = "For Boxing Day, how many trip ids are active?"
    found = found_for(part)
    assert "date_service" in sure_kinds_of(FEED, found, CFG, part)
