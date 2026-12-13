"""The wheelchair flag of a station and of its children (1.12.2026): the station's own value, then one fact for each of
its platforms and stops with the raw and the effective value (a 0 or empty child takes the 1 or 2 of its parent), and the
flag of one named child with the value and the rule of its parent."""

from genai_skopje.gtfs.entities import extract_mentions
from genai_skopje.gtfs.menu import sure_kinds_of
from gtfs.ctxfeed import CFG, CONTEXT, FEED
from gtfs.test_gtfs_tripfacts import ask

STATION_PART = "Hill Road's flag is 0: check its rail platforms and the bus stop."
RULE = "(a location with an empty or 0 value takes the 1 or 2 of its parent station)"


def test_a_station_gives_its_own_flag_then_one_fact_for_each_platform_and_stop() -> None:
    got = ask("flags", STATION_PART)
    assert got[0] == ("Wheelchair boarding at Hill Road (SH): wheelchair boarding not possible (wheelchair_boarding = 2, "
                      "its own value; its own field is 2).")
    assert got[1] == ("Wheelchair boarding at Hill Road Rail One (PH1), platform_code 1: raw empty (empty means 0), "
                      "effective 2 (wheelchair boarding not possible); inherited from the parent station Hill Road (SH), "
                      f"which has 2 {RULE}.")
    assert got[2] == ("Wheelchair boarding at Hill Road Rail Two (PH2), platform_code 2: raw 1, effective 1 (some "
                      "wheelchair boarding possible); its own value (the parent station Hill Road (SH) has 2).")
    assert got[3].startswith("Wheelchair boarding at Hill Road Bus Stop (BH1), platform_code B: raw 0, effective 2")


def test_only_the_platforms_and_stops_are_listed_not_the_lift_and_the_trips_of_the_context_stay_out() -> None:
    got = ask("flags", STATION_PART)
    assert not any("LH1" in text and text.startswith("Wheelchair boarding at Hill Road Lift") for text in got[:4])
    assert not any("trip K1" in text for text in got)


def test_a_child_by_its_role_and_number_gives_its_value_the_value_of_its_parent_and_the_rule() -> None:
    got = ask("flags", "On Hill Road Lift 1 the wheelchair_boarding field is empty; what does the parent say?")
    assert got[0] == ("Wheelchair boarding at Hill Road Lift 1 (LH1): wheelchair boarding not possible "
                      "(wheelchair_boarding = 2, taken from its parent station; its own field is empty, which means 0). "
                      f"The parent station Hill Road (SH) has wheelchair_boarding 2; the rule: {RULE[1:-1]}.")


def test_a_part_with_a_flag_word_and_a_station_of_its_own_is_sure_of_the_flags() -> None:
    found = extract_mentions(FEED, STATION_PART, CONTEXT, CFG)
    assert "flags" in sure_kinds_of(FEED, found, CFG, STATION_PART)
