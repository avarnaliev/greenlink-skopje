"""Richer value keys of three GTFS facts under family_value_guard_need "all" (1.12.2026), with no naming of a category by
the words of the part: the counts of the categories and the total (a field divided in one fact), the totals and the
counts of every value (active trips by a flag), the id and the distance of the nearest place; at most four. Under "any"
every key stays as it was. Invented feeds."""

import re
from dataclasses import replace

import pytest

from genai_skopje.gtfs.entities import Picked, extract_mentions
from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.menu import facts_of_kind
from gtfs.minifeed import TEXTS
from gtfs.test_gtfs_menu import CFG, FEED

ALL = replace(CFG, family_value_guard_need="all")
ANY = replace(CFG, family_value_guard_need="any")

# One stop per count: location_type 0 has 1 row, 1 has 2, 2 has 3, 3 has 4 and 4 has 5 rows; 15 in all.
STOPS = "stop_id,stop_name,stop_lat,stop_lon,location_type\n" + "".join(
    f"S{kind}{number},Spot {kind}{number},41.0{kind},21.0{number},{kind}\n" for kind in range(5) for number in range(kind + 1))
DIVIDED = Feed.from_csv_texts({**TEXTS, "stops": STOPS})
# Active on 2026-04-04 (service WD): bikes_allowed 2 x3, 1 x2, empty x1; service SX is not in the calendar: 2 x2, 1 x1.
ROWS = ([("WD", "2")] * 3 + [("WD", "1")] * 2 + [("WD", "")] + [("SX", "2")] * 2 + [("SX", "1")])
TRIPS_HEAD = "route_id,service_id,trip_id,trip_headsign,bikes_allowed\n"
TRIPS = TRIPS_HEAD + "".join(
    f"RX,{service},T{number},North,{bikes}\n" for number, (service, bikes) in enumerate(ROWS))
FLAGGED = Feed.from_csv_texts({**TEXTS, "trips": TRIPS})


def make(feed: Feed, cfg, kind: str, part: str) -> list:
    found = extract_mentions(feed, part, "", cfg)
    return facts_of_kind(feed, found, cfg, kind, part, 30, lambda own: Picked())


def divided(cfg, part: str, feed: Feed = DIVIDED):
    return next(fact for fact in make(feed, cfg, "file_counts", part) if fact.sentence.startswith("Rows of stops.txt by"))


def flagged(cfg, part: str):
    return make(FLAGGED, cfg, "date_service", part)[0]


def assert_written(fact) -> None:
    assert fact.keys and all(key in fact.sentence for key in fact.keys), (fact.keys, fact.sentence)


# ---------------------------------------------------------------- a field divided in one fact

TWO = Feed.from_csv_texts({**TEXTS, "stops": "stop_id,stop_name,stop_lat,stop_lon,location_type\n" + "".join(
    f"S{kind}{number},Spot {kind}{number},41.0{kind},21.0{number},{kind}\n"
    for kind, rows in ((0, 1), (1, 3)) for number in range(rows))})
PART = "How are the rows of stops.txt divided by location_type?"


def test_two_categories_have_their_counts_in_the_order_of_the_sentence_then_the_total() -> None:
    fact = divided(ALL, PART, TWO)
    assert fact.keys == ("1", "3", "4")
    assert_written(fact)


def test_the_keys_of_a_divided_field_do_not_depend_on_the_words_of_the_part() -> None:
    other = divided(ALL, "How many stations are there in stops.txt by location_type?", TWO)
    assert other.keys == divided(ALL, PART, TWO).keys


def test_four_categories_or_more_have_the_first_four_counts_and_no_total() -> None:
    fact = divided(ALL, PART)
    assert fact.keys == ("1", "2", "3", "4")
    assert_written(fact)


def test_under_any_the_keys_of_a_divided_field_are_the_total_alone() -> None:
    assert divided(ANY, PART).keys == ("15",)
    assert divided(ANY, PART, TWO).keys == ("4",)


# ---------------------------------------------------------------- active trips by a flag

# Active on 2026-04-04 (service WD): bikes_allowed 2 x2, empty x1; service SX is not in the calendar: 1 x4.
# The value 1 has no active trip.
INACTIVE = Feed.from_csv_texts({**TEXTS, "trips": TRIPS_HEAD + "".join(
    f"RX,{service},T{number},North,{bikes}\n" for number, (service, bikes) in enumerate(
        [("WD", "2")] * 2 + [("WD", "")] + [("SX", "1")] * 4))})
DAY = "On 2026-04-04, how many trips have bicycles allowed?"


def test_the_flag_fact_has_both_totals_then_the_counts_of_each_value_capped_at_four() -> None:
    fact = flagged(ALL, DAY)
    assert fact.sentence.startswith("Active trips on 2026-04-04 after calendar_dates by bikes_allowed")
    # 6 active, 9 in the file; value 1: 2 active, 3 in the file (the next values are cut)
    assert fact.keys == ("6", "9", "2", "3")
    assert_written(fact)


def test_the_flag_keys_do_not_depend_on_the_words_of_the_part() -> None:
    other = flagged(ALL, "On 2026-04-04, how many bicycles trips run with no bicycles allowed?")
    assert other.keys == flagged(ALL, DAY).keys


def test_a_value_without_active_trips_has_only_its_file_count() -> None:
    fact = make(INACTIVE, ALL, "date_service", DAY)[0]
    # 3 active, 7 in the file; value 1: 4 in the file only; value 2: 2 active and 2 in the file
    assert fact.keys == ("3", "7", "4", "2")
    assert_written(fact)


def test_under_any_the_keys_of_the_flag_fact_are_the_active_total_alone() -> None:
    assert flagged(ANY, DAY).keys == ("6",)


# ---------------------------------------------------------------- the nearest place

NEAREST = "Which entrance is nearest to Alder Main Platform?"


def test_the_nearest_place_has_its_id_then_its_distance_as_written() -> None:
    facts = make(FEED, ALL, "straight_distance", NEAREST)
    assert len(facts) == 2
    for fact in facts:
        written = re.search(r": .*\((?P<id>[^()]+)\), (?P<metres>[\d.]+) metres in a straight line\.$", fact.sentence)
        assert fact.keys == (written["id"], written["metres"])
        assert_written(fact)


def test_under_any_the_keys_of_the_nearest_place_are_its_distance_alone() -> None:
    facts = make(FEED, ANY, "straight_distance", NEAREST)
    assert len(facts) == 2
    for fact in facts:
        assert len(fact.keys) == 1 and re.fullmatch(r"[\d.]+", fact.keys[0])


# ---------------------------------------------------------------- the sentences and the order stay

CASES = [
    (DIVIDED, "file_counts", "How many rows of stops.txt have location_type 1 and 2?"),
    (FLAGGED, "date_service", "On 2026-04-04, how many trips have no bicycles allowed?"),
    (FEED, "straight_distance", NEAREST),
]


@pytest.mark.parametrize(("feed", "kind", "part"), CASES)
def test_the_sentences_and_their_order_are_the_same_under_any_and_all(feed: Feed, kind: str, part: str) -> None:
    assert ([(f.name, f.sentence) for f in make(feed, ANY, kind, part)]
            == [(f.name, f.sentence) for f in make(feed, ALL, kind, part)])
