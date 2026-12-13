"""The dates the calendar covers (1.12.2026): the latest end_date and the earliest start_date of calendar.txt, as written
in the file and as a date, and how many of the services last until the latest one."""

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.gtfs.entities import Picked, extract_mentions
from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.menu import facts_of_kind
from gtfs.minifeed import TEXTS

CFG = load_answering_settings()
HEAD = "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
CALENDAR = (HEAD + "AA,1,1,1,1,1,0,0,20260105,20261124\nBB,0,0,0,0,0,1,1,20260101,20260630\n"
            "CC,1,0,0,0,0,0,0,20260301,20261124\nDD,1,0,0,0,0,0,0,junk,\n")
FEED = Feed.from_csv_texts({**TEXTS, "calendar": CALENDAR})
LATEST = "calendar.txt ends no later than 20261124 (2026-11-24): that is the greatest end_date among its services."
EARLIEST = "The earliest start_date in calendar.txt is 20260101 (2026-01-01)."
COUNT = "2 of the 4 services in calendar.txt end on 20261124, the latest end_date."


def ask(kind: str, part: str, feed: Feed = FEED) -> list[str]:
    found = extract_mentions(feed, part, "", CFG)
    return [fact.sentence for fact in facts_of_kind(feed, found, CFG, kind, part, 12, lambda own: Picked())]


def test_a_part_about_the_latest_end_date_gets_it_first_in_both_kinds() -> None:
    assert ask("file_counts", "Up to which day do the service windows of calendar.txt reach?")[:3] == [LATEST, EARLIEST, COUNT]
    assert ask("feed_info", "What is the last end_date of the calendar?")[:3] == [LATEST, EARLIEST, COUNT]


def test_a_damaged_date_and_an_empty_one_are_left_out() -> None:
    got = ask("feed_info", "Which dates does the calendar cover?")
    assert LATEST in got and EARLIEST in got and not any("junk" in text for text in got)


def test_a_feed_without_a_calendar_or_with_none_readable_gives_no_such_sentence() -> None:
    bare = Feed.from_csv_texts({key: value for key, value in TEXTS.items() if key != "calendar"})
    assert not any("ends no later than" in text for text in ask("feed_info", "The calendar dates?", bare))
    junk = Feed.from_csv_texts({**TEXTS, "calendar": HEAD + "ZZ,1,0,0,0,0,0,0,junk,junk\n"})
    assert not any("ends no later than" in text for text in ask("file_counts", "The calendar end date?", junk))


def test_guard_a_part_with_no_word_for_the_calendar_keeps_its_own_first_fact() -> None:
    got = ask("file_counts", "How many rows has trips.txt?")
    assert "trips" in got[0].lower() and not any("ends no later than" in text for text in got)
