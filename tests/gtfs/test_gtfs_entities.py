"""What a question and its Context mention (30.11.2026), checked against the invented mini feed."""

from dataclasses import replace
from datetime import date

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.gtfs.entities import (buffer_seconds, clock_times, distances_m, extract_mentions, has_entities,
                                        merge_picked, Picked, wanted_location_types)
from genai_skopje.gtfs.facts import Feed, ModeSet
from gtfs.minifeed import TEXTS

CFG = load_answering_settings()
FEED = Feed.from_csv_texts(TEXTS)


def mentions(question: str, context: str = "", feed: Feed = FEED, cfg=CFG):
    return extract_mentions(feed, question, context, cfg)


def test_ids_are_matched_exactly_and_ordered_by_position() -> None:
    found = mentions("Compare trip TX2 with TX1 from PB1 to PA1, on route RX, service WD, pathway WA2, level L1.")
    assert found.trips == ("TX2", "TX1") and found.stops == ("PB1", "PA1")
    assert found.routes == ("RX",) and found.services == ("WD",) and found.pathways == ("WA2",)
    assert found.levels == ("L1",)


def test_an_id_in_another_case_or_inside_a_word_is_not_an_id() -> None:
    found = mentions("What about tx1, PB10 or xPB1?")
    assert found.trips == () and found.stops == ()


def test_names_match_whole_in_any_case_longest_first() -> None:
    found = mentions("Walk from alder east entrance to the birch SQUARE.")
    assert found.stops == ("EA1", "SB")
    # "Alder East Entrance" is matched as a whole: the shorter "Alder Hall" and "Alder Node" are not found inside it.
    assert "SA" not in found.stops
    assert mentions("cedar gate, then Cedar Main Platform").stops == ("SC", "PC1")


def test_a_route_is_found_by_its_short_or_long_name() -> None:
    assert mentions("Is route X1 busy?").routes == ("RX",)
    assert mentions("The Crosstown line.").routes == ("RX",)


def test_an_id_of_digits_needs_a_word_before_it_or_quotes() -> None:
    feed = Feed.from_csv_texts({**TEXTS, "stops": "stop_id,stop_name\n300,Plain\n7,Seven\n"})
    assert mentions("Within 300 metres?", feed=feed).stops == ()
    assert mentions("Details of stop 300.", feed=feed).stops == ("300",)
    assert mentions('Details of "7" please.', feed=feed).stops == ("7",)
    assert mentions("Between 7 and 300 there is a path.", feed=feed).stops == ("7", "300")


def test_dates_times_distances_and_decimals() -> None:
    found = mentions("Trips on 2026-04-04 and 6 April 2026, to be at 8:05 and 25:10:30, within 300 m or 1.5 km.",
                     "Give distances to 2 decimals.")
    assert found.dates == (date(2026, 4, 4), date(2026, 4, 6))
    assert found.times == ("08:05:00", "25:10:30")
    assert found.radii_m == (300.0, 1500.0) and found.decimals == 2


def test_a_date_or_time_is_not_an_id_and_a_quantity_is_not_a_time() -> None:
    feed = Feed.from_csv_texts({**TEXTS, "stops": "stop_id,stop_name\n2026,Year\n05,Five\n"})
    assert mentions("On 2026-04-05 at 08:05.", feed=feed).stops == ()


def test_the_words_of_the_lexicon_give_the_wanted_location_types() -> None:
    assert wanted_location_types("the nearest entrance or exit", CFG) == (2,)
    assert wanted_location_types("which platform, boarding area or generic node, at the station", CFG) == (0, 4, 3, 1)
    assert wanted_location_types("nothing here", CFG) == ()
    custom = replace(CFG, gtfs_words_entrance=("gate",))
    assert wanted_location_types("the gate", custom) == (2,) and wanted_location_types("the entrance", custom) == ()


def test_distance_units_decimal_commas_and_thousands() -> None:
    assert distances_m("1,000 m and 2,5 km and 40 metres, 3 minutes, 5 mm", CFG) == (1000.0, 2500.0, 40.0)
    assert distances_m("no unit 300", CFG) == ()


def test_clock_times_normalise_and_ignore_invalid_ones() -> None:
    assert clock_times("at 7:5, 7:05, 9:61:00 and 23:59:59") == ("07:05:00", "23:59:59")


def test_a_buffer_is_read_from_its_sentence_in_seconds_or_minutes() -> None:
    assert buffer_seconds("Add a buffer of 90 seconds.", CFG) == 90
    assert buffer_seconds("Walk 30 s. Allow a margin of 2 minutes.", CFG) == 120
    assert buffer_seconds("It takes 30 seconds.", CFG) is None


def test_depart_time_needs_a_depart_word_in_its_sentence() -> None:
    assert mentions("You must arrive by 08:30. Lunch is at 12:00.").depart_at == "08:30:00"
    assert mentions("The meeting is at 12:00.").depart_at is None


def test_the_number_of_entities_is_limited_by_the_settings() -> None:
    found = mentions("PA1 PB1 PC1 EA1 EB1", cfg=replace(CFG, gtfs_max_entities=2))
    assert found.stops == ("PA1", "PB1")


def test_merging_what_the_optional_call_gave() -> None:
    base = mentions("Walk 20 s buffer. Leave at 8:00.")
    picked = Picked(dates=(date(2026, 1, 1),), mode_sets=(ModeSet("no stairs", frozenset({1, 5})),), buffer_s=99,
                    depart_at="09:00:00")
    merged = merge_picked(base, picked)
    assert merged.dates == (date(2026, 1, 1),) and merged.mode_sets[0].name == "no stairs"
    # What the program read itself stays.
    assert merged.depart_at == "08:00:00"


def test_a_question_that_mentions_nothing_has_no_entities() -> None:
    assert not has_entities(mentions("Walk 20 s buffer. Leave at 8:00."))
    assert has_entities(mentions("Trips on 2026-04-04?")) and has_entities(mentions("Stop PA1?"))
