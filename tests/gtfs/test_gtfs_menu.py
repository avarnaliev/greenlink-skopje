"""The menu of kinds of the GTFS family and its facts as sentences (30.11.2026), on an invented mini feed: strict
entities (a part of a name counts only inside an anchored station), a sentence with its unit and meaning for each kind,
the times past 24:00 with their calendar date and UTC, no matrix of pairs, the nearest two, and the arithmetic."""

import re
from datetime import date

import pytest

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.families.provider import Menu
from genai_skopje.gtfs.entities import Picked, extract_mentions, part_mentions
from genai_skopje.gtfs.facts import Feed, ModeSet
from genai_skopje.gtfs.menu import KINDS, clock_words, facts_of_kind, seconds_text
from genai_skopje.gtfs.provider import GtfsProvider
from gtfs.minifeed import TEXTS, zip_manifest
from gtfs.test_gtfs_flow import NoAsk, StrictAsk, recognized

CFG = load_answering_settings()
STOPS = """stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,level_id,platform_code,stop_code
SA,Alder Hall,41.0000,21.0000,1,,,,0042
EA1,Alder East Entrance,41.0003,21.0000,2,SA,L0,,
EA2,Alder Hall Entrance North,41.0004,21.0000,2,SA,L0,,
EA3,Alder Hall Entrance South,41.0005,21.0000,2,SA,L0,,
NA1,Alder Node,41.0001,21.0000,3,SA,L0,,
LA3,Alder Hall Lift 3,41.0002,21.0000,3,SA,L0,,
PA1,Alder Main Platform,41.0001,21.0001,0,SA,L1,7,
SB,Birch Square,41.0100,21.0100,1,,,,
EB1,Birch East Entrance,41.0101,21.0100,2,SB,L0,,
EB2,Birch Square Entrance North,41.0102,21.0100,2,SB,L0,,
PB1,Birch Main Platform,41.0100,21.0101,0,SB,L1,,
SC,Cedar Gate,41.0200,21.0200,1,,,,
PC1,Cedar Main Platform,41.0200,21.0201,0,SC,L1,,
SD,Saint Mary's Gate,41.0300,21.0300,1,,,,
"""
TRIPS = """route_id,service_id,trip_id,trip_headsign,direction_id,bikes_allowed,wheelchair_accessible
RX,WD,TX1,North,0,2,
RX,WD,TX2,South,1,,1
"""
FEED = Feed.from_csv_texts({**TEXTS, "stops": STOPS, "trips": TRIPS})
NO_PICK = lambda own: Picked()  # noqa: E731


def found_for(question: str, context: str = "", feed: Feed = FEED):
    return extract_mentions(feed, question, context, CFG)


def ask(kind: str, part: str, question: str | None = None, *, context: str = "", limit: int = 12,
        feed: Feed = FEED, picker=NO_PICK) -> list[str]:
    found = found_for(question or part, context, feed)
    return [fact.sentence for fact in facts_of_kind(feed, found, CFG, kind, part, limit, picker)]


# ---------------------------------------------------------------- strict entities

def test_a_part_of_a_name_names_nothing_without_an_anchored_station() -> None:
    assert found_for("Meet at the entrance north, near platform 7 and lift 3.").stops == ()
    assert found_for("Meet at the entrance north.").anchors == ()


def test_a_part_of_a_name_or_a_short_code_names_a_location_inside_an_anchored_station() -> None:
    found = found_for("From Alder Hall take the entrance north, then lift 3 to platform 7.")
    assert found.stops == ("SA", "EA2", "LA3", "PA1") and found.anchors == ("SA",)


def test_an_anchor_by_a_child_id_opens_its_station_and_a_whole_name_works_too() -> None:
    assert found_for("From PA1 use the entrance south.").stops == ("PA1", "EA3")
    assert found_for("From birch square use the ENTRANCE north.").stops == ("SB", "EB2")


def test_a_form_that_names_two_locations_of_the_anchored_stations_names_none() -> None:
    # "entrance north" is in Alder Hall and in Birch Square: with both anchored it is not one location.
    assert found_for("Between Alder Hall and Birch Square, the entrance north.").stops == ("SA", "SB")


def test_a_bare_number_is_not_a_short_code_without_a_word_of_a_kind_before_it() -> None:
    assert found_for("In Alder Hall there are 7 of them and 3 more.").stops == ("SA",)


def test_a_short_form_never_reaches_beyond_the_anchored_station() -> None:
    # Birch Square has an entrance north too, but only Alder Hall is anchored.
    assert found_for("In Alder Hall, the entrance north.").stops == ("SA", "EA2")


def test_the_typographic_apostrophe_is_the_plain_one() -> None:
    assert found_for("Go to Saint Mary’s Gate.").stops == ("SD",)
    assert found_for("Go to saint mary's gate.").stops == ("SD",)


def test_what_the_question_names_comes_before_what_only_the_context_names() -> None:
    found = found_for("Take the entrance south of Alder Hall.", "The platform 7 of Alder Hall is shown.")
    assert found.stops == ("EA3", "SA", "PA1")
    assert set(found.from_question) >= {"SA", "EA3"} and "PA1" not in found.from_question


def test_two_short_forms_of_one_location_name_it_once() -> None:
    feed = Feed.from_csv_texts({**TEXTS, "stops": STOPS.replace("PA1,Alder Main Platform,41.0001,21.0001,0,SA,L1,7,",
                                                                  "PA1,Alder Main Platform,41.0001,21.0001,0,SA,L1,7,B7")})
    found = found_for("In Alder Hall, platform 7 and also platform b7.", feed=feed)
    assert found.stops == ("SA", "PA1")


def test_a_part_names_its_own_entities_with_the_anchors_of_the_question() -> None:
    found = found_for("Alder Hall is the station. Then entrance south.")
    own = part_mentions(FEED, "Then entrance south.", CFG, found.anchors)
    assert own.stops == ("EA3",)
    assert part_mentions(FEED, "Then entrance south.", CFG).stops == ()


# ---------------------------------------------------------------- the menu

def test_the_menu_has_unique_ids_and_descriptions_without_data() -> None:
    ids = [kind.id for kind in KINDS]
    assert len(ids) == len(set(ids)) == 9
    assert not {"departure", "route_on_date", "stop_on_date"} & set(ids)
    values = {value for rows in FEED.tables.values() for row in rows for value in row.values() if len(value) > 2}
    for kind in KINDS:
        assert re.fullmatch(r"[a-z][a-z0-9_]{0,31}", kind.id) and "\n" not in kind.description
        assert "_" not in kind.description and ".txt" not in kind.description
        assert not any(re.search(rf"\b{re.escape(value)}\b", kind.description) for value in values)


def test_an_unknown_kind_and_a_zero_limit_give_nothing() -> None:
    assert ask("no_such_kind", "Trip TX1 on 2026-03-30.") == []
    assert ask("trip_times", "Trip TX1 on 2026-03-30 at PB1.", limit=0) == []


def test_the_provider_is_a_menu_and_asks_no_call_for_a_kind_that_needs_none(tmp_path) -> None:
    text = "Which kind of location is PB1?"
    found = recognized(tmp_path, zip_manifest(tmp_path), text)
    assert isinstance(found, Menu) and [kind.id for kind in found.kinds()] == [kind.id for kind in KINDS]
    sentences = [f.sentence for f in found.facts_for("flags", text, StrictAsk(), 12)]
    assert sentences and all(sentences)
    assert found.facts_for("nothing", "x", NoAsk(), 12) == []
    assert GtfsProvider().name == "gtfs"


# ---------------------------------------------------------------- a sentence per kind, with unit and meaning

def test_flags_say_the_meaning_of_the_code() -> None:
    got = ask("flags", "Can trip TX1 carry bicycles, and trip TX2 a wheelchair?", "Trips TX1 and TX2.")
    assert "Bicycles on trip TX1: not allowed (bikes_allowed = 2)." in got
    assert "Bicycles on trip TX2: no information (bikes_allowed is empty, which means 0)." in got
    assert "Wheelchair access on trip TX2: possible (at least one wheelchair) (wheelchair_accessible = 1)." in got


def test_flags_of_a_location_give_its_kind_parent_level_and_wheelchair_with_inheritance() -> None:
    texts = {**TEXTS, "stops": "stop_id,stop_name,location_type,parent_station,level_id,wheelchair_boarding\n"
                              "SA,Alder Hall,1,,,2\nPA1,Alder Main Platform,0,SA,L1,\n"}
    feed = Feed.from_csv_texts(texts)
    got = ask("flags", "Can a wheelchair board at PA1?", feed=feed)
    assert "Kind of location of Alder Main Platform (PA1): stop or platform (location_type = 0)." in got
    assert "Parent station of Alder Main Platform (PA1): Alder Hall (SA)." in got
    assert any("Wheelchair boarding at Alder Main Platform (PA1): wheelchair boarding not possible (wheelchair_boarding = 2, "
               "taken from its parent station" in text for text in got)
    assert "Level of Alder Main Platform (PA1): level_id L1, level_index -1, level_name Under." in got


def test_a_time_past_24_hours_has_its_calendar_date_local_and_utc() -> None:
    got = ask("trip_times", "When does trip TX1 arrive at Birch Main Platform on 2026-03-30?")
    assert ("Arrival of trip TX1 at Birch Main Platform (PB1): 25:10:00 in the feed = Tuesday 31 March 2026, 01:10 "
            "(24-hour) local (Europe/Berlin) = 2026-03-30 23:10 UTC.") in got
    assert any(text.startswith("Duration of trip TX1") and "4800 seconds (1 hour 20 minutes)" in text for text in got)
    assert any(text.startswith("First departure of trip TX1") and "Monday 30 March 2026, 23:50 (24-hour) local" in text
               for text in got)


def test_a_time_without_a_service_day_says_it_falls_on_the_next_day() -> None:
    got = ask("trip_times", "When does trip TX1 arrive at Birch Main Platform?")
    assert any("25:10:00 in the feed = 01:10 on the day after the service day" in text for text in got)
    assert clock_words("08:00:00", None, "") == "08:00:00 in the feed"
    assert clock_words("junk", None, "") == "junk"
    assert "the feed gives no usable time zone" in clock_words("25:00:00", date(2026, 3, 30), "")
    assert "Tuesday 31 March 2026, 01:00 (24-hour)" in clock_words("25:00:00", date(2026, 3, 30), "Not/AZone")


def test_the_time_of_a_stop_on_a_date_has_its_calendar_date_too() -> None:
    got = ask("stop_on_date", "How many trips stop at PB1 on 2026-03-30 and when is the last one?")
    assert got[0] == "Number of trips active on 2026-03-30 after calendar_dates that stop at stop PB1: 2."
    assert any("25:10:00 in the feed = Tuesday 31 March 2026, 01:10 (24-hour) local (Europe/Berlin) = 2026-03-30 23:10 UTC" in text
               for text in got)


def test_the_walking_time_has_seconds_in_words_and_its_legs() -> None:
    got = ask("path_time", "How long is the walk from Alder East Entrance to Alder Main Platform?")
    assert ("Walking time between Alder East Entrance (EA1) and Alder Main Platform (PA1) using all modes: from EA1 to "
            "PA1 70 seconds (1 minute 10 seconds); from PA1 to EA1 there is no walk that follows the directions of the "
            "pathways.") in got
    assert any(text.startswith("Legs of the walk from Alder East Entrance (EA1)") and "pathway WA1 (walkway)" in text
               for text in got)


def test_a_walk_against_a_one_way_pathway_says_so_and_a_missing_path_says_so() -> None:
    got = ask("path_time", "How long is the walk from Alder Node to Alder East Entrance?")
    assert any("From Alder Node (NA1) to Alder East Entrance (EA1) using all modes: no walk follows the directions of "
               "the pathways; with every pathway walkable both ways it takes 30 seconds." in text for text in got)
    assert ask("path_time", "Walk from PA1 to PC1.") == [
        "There is no path between Alder Main Platform (PA1) and Cedar Main Platform (PC1) using all modes in either "
        "direction, even with every pathway walkable both ways."]


def test_a_mode_set_of_the_optional_call_gives_its_own_walk() -> None:
    picker = lambda own: Picked(mode_sets=(ModeSet("no stairs", frozenset({1, 5})),))  # noqa: E731
    got = ask("path_time", "Walk from Alder East Entrance to Alder Main Platform without stairs.", picker=picker)
    assert any("using no stairs [1 walkway, 5 elevator]: 100 seconds (1 minute 40 seconds)" in text for text in got)


def test_the_best_entrance_of_a_single_location() -> None:
    got = ask("path_time", "Which entrance is best for Birch Main Platform?")
    assert got == ["Best entrance to Birch Main Platform (PB1) using all modes: Birch East Entrance (EB1), a walk of 0 seconds."]


def test_a_distance_has_metres_in_words() -> None:
    got = ask("straight_distance", "How far is Alder East Entrance from Alder Main Platform in a straight line?")
    assert got == ["Distance in a straight line from Alder East Entrance (EA1) to Alder Main Platform (PA1): 23.75 metres "
                   "(geodesic on the WGS84 ellipsoid)."]


def test_the_nearest_gives_only_the_winner_and_the_second() -> None:
    got = ask("straight_distance", "Which entrance is nearest to Alder Main Platform?")
    assert len(got) == 2
    assert got[0].startswith("Nearest location of type entrance/exit to Alder Main Platform (PA1) in its station: ")
    assert got[1].startswith("Second nearest location of type entrance/exit to Alder Main Platform (PA1)")
    assert all("metres in a straight line." in text for text in got)


def test_no_nearest_location_is_said_in_a_sentence() -> None:
    got = ask("straight_distance", "Which boarding area is nearest to Alder Main Platform?")
    assert got == ["No location of type boarding area with coordinates lies in the station of Alder Main Platform (PA1)."]


def test_a_radius_counts_the_locations_in_metres() -> None:
    got = ask("straight_distance", "How many locations are within 100 m of Alder Main Platform?")
    assert got[0].startswith("Number of locations of stops.txt within 100 metres of Alder Main Platform (PA1), "
                             "including itself: ")


def test_locations_of_different_parts_are_never_paired() -> None:
    question = "Is Alder Main Platform near? Is Birch Main Platform near? Is Cedar Main Platform near?"
    found = found_for(question)
    assert found.stops == ("PA1", "PB1", "PC1")
    for kind in ("straight_distance", "path_time"):
        facts = facts_of_kind(FEED, found, CFG, kind, "Is Birch Main Platform near?", 12, NO_PICK)
        assert not any("from Alder" in f.sentence or "to Alder" in f.sentence or "Cedar" in f.sentence for f in facts)
    assert ask("straight_distance", "Is Birch Main Platform near?", question) == []


def test_two_locations_of_the_whole_question_pair_when_the_part_names_neither() -> None:
    got = ask("straight_distance", "What is the straight-line distance between the two?", "Alder East Entrance and Alder Main Platform.")
    assert len(got) == 1 and got[0].startswith("Distance in a straight line from Alder East Entrance (EA1)")


def test_at_most_three_pairs_of_one_part() -> None:
    got = ask("straight_distance", "Distances between Alder East Entrance, Alder Main Platform, Birch Main Platform and Cedar Main Platform?")
    assert len([text for text in got if text.startswith("Distance in a straight line")]) == 3


def test_the_part_names_its_entities_first() -> None:
    question = "Compare trip TX1 with trip TX2. Stop PB1 on 2026-03-30."
    got = ask("trip_times", "When does trip TX2 arrive at Birch Main Platform?", question)
    assert got and "TX2" in got[0]
    assert ask("trip_times", "When does trip TX1 arrive at Birch Main Platform?", question)[0].startswith("Arrival of trip TX1")


def test_the_dates_of_the_part_come_before_the_other_dates() -> None:
    got = ask("date_service", "What runs on 2026-04-04?", "Dates 2026-03-30 and 2026-04-04. What runs on 2026-04-04?")
    assert got[0].startswith("On 2026-04-04 (Saturday): after the exceptions 2 trips")
    assert got[1].startswith("On 2026-03-30 (Monday)")
    assert any(text.startswith("Active trips per route_short_name on 2026-04-04") for text in got)
    assert any(text == "Trips active on 2026-04-04 after calendar_dates: 2." for text in got)


def test_the_services_of_a_date_with_the_exceptions_and_the_rank() -> None:
    got = ask("date_service", "Which services run on 2026-04-06?")
    assert got[0].startswith("On 2026-04-06 (Monday): after the exceptions 0 trips")
    assert "Trips active on 2026-04-06 after calendar_dates: 0." in got[:3]
    assert any(text.startswith("Number of services removed on 2026-04-06 by calendar_dates") and ": 1 " in text
               for text in got)
    got = ask("date_service", "Which line runs the most trips on 2026-04-04?")
    assert any(text.startswith("Most trips on 2026-04-04") and "X1 (2)" in text for text in got)


def test_the_trips_of_a_route_by_direction() -> None:
    got = ask("route_on_date", "How many trips does route X1 run on 2026-04-04?")
    assert got[0] == "Trips of route RX active on 2026-04-04 after calendar_dates: 2 ((flags + added) - removed)."
    assert any("direction_id 0" in text and ": 1 " in text for text in got)
    assert ask("route_on_date", "How many trips on 2026-04-04?")[0].startswith("On 2026-04-04")


def test_the_old_ids_of_the_merged_kinds_are_aliases_of_the_new_ones() -> None:
    part = "How many trips does route X1 run on 2026-04-04?"
    general = ask("date_service", part)
    assert ask("route_on_date", part) == general
    assert general[0] == "Trips of route RX active on 2026-04-04 after calendar_dates: 2 ((flags + added) - removed)."
    assert ask("nothing", part) == []


def test_a_part_with_a_time_and_a_buffer_gives_the_facts_of_a_departure_first_in_path_time() -> None:
    part = "Walk from Alder East Entrance to Alder Main Platform, be there by 9:00 with a buffer of 2 minutes."
    got = ask("path_time", part)
    needed = [number for number, text in enumerate(got) if text.startswith("Time needed from")]
    walks = [number for number, text in enumerate(got) if text.startswith("Walking time between")]
    assert needed and walks and needed[0] < walks[0]
    assert any(text.startswith("Latest start from") for text in got)


def test_a_transfer_says_its_type_and_that_an_empty_time_is_not_zero() -> None:
    got = ask("transfer", "What kind of transfer is there from TX1 to TX2 at PB1?")
    assert any(text.endswith("transfer_type: 4 (in-seat transfer (stay on board)).") for text in got)
    assert any(text.startswith("Minimum transfer time of transfer (row 1") and
               text.endswith("not given (the field is empty, which is not the same as 0 seconds).") for text in got)
    assert any("scheduled gap" in text and "seconds (negative" in text for text in got)


def test_the_levels_and_their_difference() -> None:
    got = ask("level", "How many levels is Alder Main Platform below Alder East Entrance?")
    assert "Level of Alder Main Platform (PA1): level_id L1, level_index -1, level_name Under." in got
    difference = [text for text in got if text.startswith("Level index of")]
    assert len(difference) == 1 and "the difference (second minus first) is 1, so the second is 1 index step higher up" \
        in difference[0]
    assert not any(text.startswith("Level index of") for text in ask("level", "Level of Alder Main Platform?"))


def test_file_counts_name_the_file_in_every_fact() -> None:
    got = ask("file_counts", "How many rows does stops.txt have and how many stops have location_type 2?", limit=12)
    assert got and all(".txt" in text for text in got)
    assert any(text.startswith("Rows in stops (file stops.txt): 14") for text in got)
    assert any("by location_type" in text and "2 (entrance/exit): 5 rows" in text for text in got)


def test_the_feed_info_has_the_agency_the_calendar_and_what_the_feed_lacks() -> None:
    got = ask("feed_info", "Who publishes the feed and does it have fares or live data?")
    assert "Agency AG agency_timezone: Europe/Berlin." in got
    assert "Earliest calendar start_date: 2026-01-01." in got
    assert any(text.startswith("GTFS files that are not in the feed: ") and "fare_rules" in text for text in got)
    assert any(text.startswith("Live data (GTFS Realtime)") for text in got)


# ---------------------------------------------------------------- arithmetic

def test_the_time_needed_and_the_latest_start_are_computed_by_the_program() -> None:
    got = ask("departure", "Walk from Alder East Entrance to Alder Main Platform, be there by 9:00 with a buffer of 2 minutes.")
    assert any(text.startswith("Time needed from Alder East Entrance (EA1) to Alder Main Platform (PA1) using all modes: "
                               "190 seconds (3 minutes 10 seconds) (walking 70 seconds (1 minute 10 seconds) plus a "
                               "buffer of 120 seconds (2 minutes))") for text in got)
    assert any(text.startswith("Latest start from Alder East Entrance (EA1) to be at Alder Main Platform (PA1) by 09:00:00: "
                               "08:56:50") for text in got)


def test_the_latest_start_before_midnight_says_it_falls_on_the_day_before() -> None:
    got = ask("departure", "Walk from Alder East Entrance to Alder Main Platform, be there by 0:01 with a buffer of 5 minutes.")
    assert any("-00:05:10" in text and "day before the service day" in text for text in got)


def test_without_a_time_or_a_buffer_there_is_no_departure() -> None:
    for part in ("Walk from Alder East Entrance to Alder Main Platform, be there by 9:00.",
                 "Walk from Alder East Entrance to Alder Main Platform with a buffer of 2 minutes."):
        assert not any(text.startswith(("Time needed", "Latest start")) for text in ask("path_time", part))


def test_a_departure_with_a_single_location_starts_at_the_best_entrance() -> None:
    got = ask("departure", "Be at Birch Main Platform by 9:00 with a buffer of 60 seconds.")
    assert any("Time needed from Birch East Entrance (EB1) to Birch Main Platform (PB1)" in text and "60 seconds (1 minute)"
               in text for text in got)


def test_the_difference_of_two_times_of_the_part() -> None:
    got = ask("path_time", "How long is it between 8:00 and 9:30?")
    assert got == ["Difference between 08:00:00 and 09:30:00: 5400 seconds (1 hour 30 minutes)."]


def test_seconds_in_words() -> None:
    assert seconds_text(0) == "0 seconds" and seconds_text(1) == "1 second" and seconds_text(59) == "59 seconds"
    assert seconds_text(60) == "60 seconds (1 minute)"
    assert seconds_text(3725) == "3725 seconds (1 hour 2 minutes 5 seconds)"
    assert seconds_text(-90) == "-90 seconds (-1 minute 30 seconds)"


@pytest.mark.parametrize("kind", [kind.id for kind in KINDS])
def test_every_fact_of_every_kind_has_a_sentence_that_ends_with_a_full_stop(kind: str) -> None:
    question = ("Trip TX1 and TX2 on 2026-03-30: Alder East Entrance to Alder Main Platform, be there by 9:00 with a buffer of "
                "2 minutes; route X1 on 2026-04-04; stop PB1; entrance near Alder Main Platform within 100 m; "
                "rows in stops.txt.")
    found = found_for(question)
    got = facts_of_kind(FEED, found, CFG, kind, question, 12, NO_PICK)
    assert got and len(got) <= 12
    for fact in got:
        assert fact.sentence.endswith("."), fact.sentence
        assert not re.search(r"\d\s(s|m)\b", fact.sentence), fact.sentence
