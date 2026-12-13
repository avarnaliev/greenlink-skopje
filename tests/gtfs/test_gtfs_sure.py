"""The kinds the program is sure a part needs (30.11.2026): from the entities the part itself names, and from those of
the Context when it names none (dates always); best first, at most three, [] never for a part of the feed; on the invented
mini feed of test_gtfs_menu."""

from types import SimpleNamespace

from answering.answerfixtures import run_settings
from genai_skopje.dataset import Question
from genai_skopje.gtfs.entities import extract_mentions
from genai_skopje.gtfs.provider import _Recognized
from gtfs.test_gtfs_menu import CFG, FEED


def sure(part: str, question: str | None = None, context: str = "") -> list[str]:
    question = question or part
    found = extract_mentions(FEED, question, context, CFG)
    asked = Question("q1", "c1", "transit", question, context, ())
    return _Recognized(SimpleNamespace(feed=FEED), found, asked, [], run_settings()).sure_kinds(part)


def test_a_date_is_date_service_and_with_a_line_or_a_station_the_kind_of_that_comes_first() -> None:
    assert sure("Which services run on 2026-04-04?") == ["date_service"]
    assert sure("How many trips does line X1 run on 2026-04-04?") == ["date_service"]
    assert sure("How many trips stop at Birch Square on 2026-04-04?") == ["date_service"]
    assert sure("Line X1 and Birch Square on 2026-04-04.") == ["date_service"]


def test_a_trip_is_trip_times_and_flags_and_two_trips_add_transfer() -> None:
    assert sure("When does trip TX1 arrive?") == ["trip_times", "flags"]
    assert sorted(sure("What is the gap between trip TX1 and trip TX2?")) == ["flags", "transfer", "trip_times"]


def test_two_locations_of_one_station_are_path_time_and_straight_distance() -> None:
    assert sure("Alder East Entrance and Alder Main Platform.") == ["path_time", "straight_distance"]
    assert sure("Alder Hall and Alder Main Platform.") == ["path_time", "straight_distance"]


def test_two_locations_of_two_stations_need_a_word_for_the_kind() -> None:
    assert sure("How long is the walk from Alder Hall to Birch Square?") == ["path_time"]
    assert sure("What is the distance between Alder Hall and Birch Square?") == ["straight_distance"]
    assert sure("Alder Hall and Birch Square.") == []


def test_a_transfer_word_is_transfer_and_a_time_with_a_buffer_or_a_duration_is_departure() -> None:
    assert "transfer" in sure("What is the transfer rule at Birch Square?")
    assert sure("Be there by 09:00 with a buffer of 2 minutes.") == ["path_time"]
    assert sure("What is the duration between 08:00 and 09:30?") == ["path_time"]


def test_a_file_or_a_field_name_is_file_counts_and_nothing_at_all_is_feed_info() -> None:
    assert sure("How many rows does stop_times.txt have?") == ["file_counts"]
    assert sure("How many different values has route_type?") == ["file_counts"]
    assert sure("Is it a nice feed?") == ["feed_info"]


def test_a_part_without_entities_takes_those_of_the_context_and_a_part_with_its_own_takes_the_dates() -> None:
    context = "Line X1 and the date 2026-04-04."
    assert sure("How many trips run?", context=context) == ["date_service"]
    assert sure("How many trips stop at Birch Square?", context=context) == ["date_service"]
    assert sure("How many trips does it run?", "How many trips does it run?", "Trip TX1.") == ["trip_times", "flags"]


def test_at_most_three_kinds_best_first() -> None:
    got = sure("Trip TX1 and line X1 and Birch Square on 2026-04-04, with a buffer of 2 minutes, be there by 09:00.")
    assert got[0] == "trip_times" and len(got) == 3


# ---------------------------------------------------------------- round 4: the words of the part order the kinds

def test_a_location_alone_gets_flags_and_level_only_with_a_word_for_access_a_flag_or_a_level() -> None:
    assert sure("What is Birch Main Platform?") == []
    assert sure("Is Birch Main Platform accessible for a wheelchair?") == ["flags", "level"]
    assert sure("On which level is Birch Main Platform?") == ["flags", "level"]


def test_words_of_distance_or_of_a_walk_put_their_kind_first() -> None:
    assert sure("What is the distance between Alder East Entrance and Alder Main Platform?") == ["straight_distance", "path_time"]
    assert sure("How long is the walk between Alder East Entrance and Alder Main Platform?") == ["path_time", "straight_distance"]


def test_a_clock_time_a_date_or_utc_with_a_trip_put_trip_times_first() -> None:
    assert sure("Is trip TX1 a transfer at 08:00 UTC?")[0] == "trip_times"
    assert sure("What is the transfer between trip TX1 and trip TX2 on 2026-04-04?")[0] == "trip_times"
    assert sure("What is the transfer between trip TX1 and trip TX2?")[0] == "transfer"


def test_the_other_kinds_follow_the_match_of_their_description_with_the_words_of_the_part() -> None:
    got = sure("Which services and how many trips run on 2026-04-04 on line X1?")
    assert got == ["date_service"]
