"""The key values of a fact (1.12.2026): the main fact of every kind carries the values the part asks for, written exactly
as in its sentence, and a trip time puts first the form (UTC or local) the part asks for."""

import pytest

from dataclasses import replace

from genai_skopje.gtfs.entities import Picked, extract_mentions
from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.menu import facts_of_kind
from gtfs.ctxfeed import CFG as CTX_CFG, CONTEXT, FEED as CTX_FEED
from gtfs.test_gtfs_menu import CFG, FEED

CALENDAR = ("service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WD,1,1,1,1,1,0,0,20260101,20261124\n")
KEYED = replace(FEED, tables={**FEED.tables, "calendar": Feed.from_csv_texts({"calendar": CALENDAR}).tables["calendar"]})
CASES = [
    ("date_service", "What runs on 2026-04-04?", "2"),
    ("route_on_date", "How many trips does route X1 run on 2026-04-04?", "2"),
    ("stop_on_date", "How many trips stop at PB1 on 2026-03-30 and when is the last one?", "2"),
    ("trip_times", "When does trip TX1 arrive at Birch Main Platform on 2026-03-30?", "01:10"),
    ("flags", "Can trip TX1 carry bicycles?", "2"),
    ("transfer", "What kind of transfer is there from TX1 to TX2 at PB1?", "4"),
    ("level", "Which level is Alder East Entrance on?", "L0"),
    ("file_counts", "How many rows has trips.txt?", "2"),
    ("feed_info", "Which dates does the calendar cover?", "2026-11-24"),
    ("path_time", "How long is the walk from Alder East Entrance to Alder Main Platform?", "70"),
    ("straight_distance", "What is the distance in a straight line between Alder Hall and Birch Square?", "."),
    ("departure", "Walk from Alder East Entrance to Alder Main Platform, be there by 9:00 with a buffer of 2 minutes.", "70"),
]


@pytest.mark.parametrize(("kind", "part", "wanted"), CASES)
def test_the_main_fact_of_every_kind_has_keys_and_each_is_written_in_its_sentence(kind: str, part: str,
                                                                                wanted: str) -> None:
    found = extract_mentions(KEYED, part, "Trips TX1 and TX2.", CFG)
    facts = facts_of_kind(KEYED, found, CFG, kind, part, 12, lambda own: Picked())
    assert facts, kind
    main = facts[0]
    assert 1 <= len(main.keys) <= 4 and all(key in main.sentence for key in main.keys)
    assert any(wanted in key for key in main.keys), (main.keys, main.sentence)


def test_the_keys_of_a_date_are_its_two_counts_and_not_the_names_of_its_services() -> None:
    found = extract_mentions(FEED, "What runs on 2026-04-04?", "", CFG)
    main = facts_of_kind(FEED, found, CFG, "date_service", "What runs on 2026-04-04?", 12, lambda own: Picked())[0]
    assert main.keys == ("2", "0") and "WD" not in main.keys


def test_no_path_is_a_key_of_a_walk_that_does_not_exist() -> None:
    part = "Walk from PA1 to PC1."
    found = extract_mentions(FEED, part, "", CFG)
    main = facts_of_kind(FEED, found, CFG, "path_time", part, 12, lambda own: Picked())[0]
    assert main.keys == ("no path",) and "no path" in main.sentence.lower()


def ask(part: str, kind: str = "trip_times") -> list:
    found = extract_mentions(CTX_FEED, part, CONTEXT, CTX_CFG)
    return facts_of_kind(CTX_FEED, found, CTX_CFG, kind, part, 12, lambda own: Picked())


def test_a_part_that_asks_for_universal_time_has_it_first_and_the_local_time_marked() -> None:
    last = ask("What is the UTC date and time of the last arrival of the night run?")[1]
    assert last.sentence == ("Last arrival of trip K2 at Birch Main Platform (PB1): 2026-03-31 23:10 UTC (local: "
                             "Wednesday 1 April 2026, 01:10 (24-hour), Europe/Berlin; 25:10:00 in the feed).")
    assert last.keys == ("2026-03-31", "23:10")


def test_a_part_that_asks_for_the_local_date_and_clock_has_the_local_time_first() -> None:
    last = next(fact for fact in ask("When, by the station's own wall clock and on which day, does the night run reach its final stop?")
                if fact.name.startswith("last arrival"))
    assert last.sentence.startswith("Last arrival of trip K2 at Birch Main Platform (PB1): 25:10:00 in the feed = "
                                    "Wednesday 1 April 2026, 01:10 (24-hour) local (Europe/Berlin) = 2026-03-31 23:10 UTC")
    assert last.keys == ("1 April 2026", "01:10")


def test_a_part_with_no_word_for_either_keeps_the_local_form_first() -> None:
    last = ask("When does the night run arrive?")[1]
    assert "01:10 (24-hour) local" in last.sentence and last.keys == ("1 April 2026", "01:10")
