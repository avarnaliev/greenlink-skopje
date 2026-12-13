"""Walks, departures, circles and nearest places of the GTFS menu, from the bindings and the models of a Context
(01.12.2026). Every id, name, number and phrase is invented; nothing is the text of a real question."""

import re
from dataclasses import replace

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.gtfs.entities import Picked, extract_mentions, merge_picked, with_models
from genai_skopje.gtfs.facts import Feed, ModeSet
from genai_skopje.gtfs.menu import facts_of_kind, sure_kinds_of
from genai_skopje.gtfs.pick import wants
from genai_skopje.gtfs.space import circle_facts, geodesic_m, nearest_facts, stops_by_id

CFG = load_answering_settings()
STOPS = """stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,platform_code
ST,Quill Hall,41.0000,21.0000,1,,
MG1,Moss Gate,41.0001,21.0000,2,ST,
PG4,Pine Gate,41.0004,21.0000,2,ST,
RG5,Rye Gate,41.0010,21.0000,2,ST,
NO1,Quill Hall Node,41.0001,21.0001,3,ST,
PL9,Quill Lower Deck,41.0002,21.0002,0,ST,2
P7,Elm Corner,41.0100,21.0100,0,,
Q1,Elm Bay,41.0103,21.0100,,HUBQ,
Q2,Elm Bay Two,41.0105,21.0100,0,HUBQ,
Q3,Elm Door,41.0104,21.0100,2,HUBQ,
HUBQ,Elm Hub,41.0106,21.0100,1,,
Q4,Elm Far,41.0200,21.0100,0,,
"""
PATHWAYS = """pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time
W1,MG1,NO1,1,1,20
W2,NO1,PL9,2,0,30
W3,NO1,PL9,5,1,70
W4,PL9,NO1,4,0,25
W5,PG4,PL9,1,1,100
W6,RG5,NO1,1,0,10
W8,PL9,MG1,3,0,15
"""
FEED = Feed.from_csv_texts({"stops": STOPS, "pathways": PATHWAYS})
CONTEXT = ("Setup: Moss Gate entrance MG1 towards platform 2, stop PL9. Extra doors: Pine Gate PG4 and Rye Gate RG5. "
           "Circle centre: stop P7. The ramp-only profile accepts modes 1 and 3. The flat profile accepts modes 1, 4, 5 and 6. "
           "By default use the flat profile.")
NOBODY = lambda own: Picked()  # noqa: E731


def facts(kind: str, part: str, context: str = CONTEXT, limit: int = 20, **changes) -> list[str]:
    found = replace(extract_mentions(FEED, part, context, CFG), **changes)
    return [fact.sentence for fact in facts_of_kind(FEED, found, CFG, kind, part, limit, NOBODY)]


def both_ways(sentences: list[str]) -> list[str]:
    return [text for text in sentences if text.startswith("Walking time between")]


# ---------------------------------------------------------------- the models reach the mentions

def test_the_mentions_carry_the_models_of_the_context_and_the_default() -> None:
    found = extract_mentions(FEED, "x", CONTEXT, CFG)
    assert {item.name: item.modes for item in found.mode_sets} == {"ramp-only": frozenset({1, 3}),
                                                                    "flat": frozenset({1, 4, 5, 6})}
    assert found.default_set == "flat"


def test_the_program_reads_the_models_first_and_the_optional_call_only_when_it_found_none() -> None:
    text = "Walk by the ramp-only scheme with stairs"
    assert not wants(FEED, extract_mentions(FEED, "x", CONTEXT, CFG), text, CFG).modes      # the program has the sets
    assert wants(FEED, extract_mentions(FEED, "x", "", CFG), text, CFG).modes               # guard: nothing found
    picked = Picked(mode_sets=(ModeSet("asked", frozenset({1})),))
    assert merge_picked(extract_mentions(FEED, "x", CONTEXT, CFG), picked).mode_sets[0].name == "ramp-only"
    assert merge_picked(extract_mentions(FEED, "x", "", CFG), picked).mode_sets[0].name == "asked"


def test_a_guide_adds_its_models_to_those_of_the_context_and_never_loses_the_default() -> None:
    found = extract_mentions(FEED, "x", CONTEXT, CFG)
    both = with_models(found, CONTEXT + " The quiet scheme allows modes 1 and 7. Dropping lifts removes mode 5.", CFG)
    assert [item.name for item in both.mode_sets][:3] == ["ramp-only", "flat", "quiet"]
    assert "flat without lifts" in [item.name for item in both.mode_sets] and both.default_set == "flat"
    assert with_models(found, "", CFG) == found


# ---------------------------------------------------------------- the walk of a pair, by the sets of modes

def test_one_fact_per_set_with_both_directions_the_default_first_then_the_asked_then_all_modes() -> None:
    sentences = both_ways(facts("path_time", "Walk from the specified Moss Gate entrance to platform 2 by the ramp-only scheme."))
    assert len(sentences) == 3
    assert "using flat [" in sentences[0] and "from MG1 to PL9 90 seconds (1 minute 30 seconds); from PL9 to MG1 45 seconds" in sentences[0]
    assert "using ramp-only [" in sentences[1] and "from MG1 to PL9 there is no walk that follows" in sentences[1]
    assert sentences[1].endswith("from PL9 to MG1 15 seconds.")
    assert "using all modes" in sentences[2] and "from MG1 to PL9 50 seconds" in sentences[2]
    assert "from PL9 to MG1 15 seconds" in sentences[2]
    assert all("PG4" not in text and "RG5" not in text for text in facts("path_time", "Walk from Moss Gate entrance to platform 2"))


def test_a_set_with_every_mode_is_not_given_twice_and_all_modes_stays_last() -> None:
    context = "The open scheme allows every mode. The slim scheme allows modes 1 and 5. Take the slim scheme unless specified."
    sentences = both_ways(facts("path_time", "Walk from MG1 to PL9 by the open scheme.", context))
    assert [re.search(r"using (\S+)", text)[1] for text in sentences] == ["slim", "open"]


def test_the_direction_the_part_asks_for_is_compared_with_every_pathway_walkable_both_ways() -> None:
    ahead = facts("path_time", "Walk from MG1 to PL9 by the ramp-only scheme.")
    loose = [text for text in ahead if "no walk follows the directions" in text]
    assert any("using ramp-only" in text and "with every pathway walkable both ways it takes 15 seconds" in text
               for text in loose)
    back = facts("path_time", "Walk from MG1 to PL9 by the ramp-only scheme and return.")
    assert any(text.startswith("From Quill Lower Deck (PL9) to Moss Gate (MG1) using ramp-only")
               and "the difference is 0 seconds" in text for text in back)
    assert not any(text.startswith("From Moss Gate (MG1) to Quill Lower Deck (PL9) using ramp-only") for text in back)


def test_the_legs_of_the_shortest_walk_are_given_for_the_direction_asked() -> None:
    back = facts("path_time", "How long is the return?")
    legs = [text for text in back if text.startswith("Legs of the walk")]
    assert any(text.startswith("Legs of the walk from Quill Lower Deck (PL9) to Moss Gate (MG1) using all modes: "
                               "pathway W8 (moving sidewalk/travelator) from PL9 to MG1, 15 seconds") for text in legs)
    ahead = facts("path_time", "Walk from MG1 to PL9.")
    assert any("pathway W1 (walkway) from MG1 to NO1, 20 seconds; pathway W2 (stairs)" in text for text in ahead)


def test_a_return_with_no_place_in_the_part_uses_the_pair_of_the_context_and_no_other_door() -> None:
    sentences = facts("path_time", "How long is the return?")
    assert sentences and all("PG4" not in text and "RG5" not in text for text in sentences)


def test_no_walk_at_all_is_a_fact_of_its_own() -> None:
    sentences = facts("path_time", "Walk from Rye Gate to Pine Gate by the tiny scheme.",
                      "The tiny scheme allows modes 7.")
    assert any("using tiny" in text and "no path" in text.lower() and "in either direction" in text
               for text in sentences)


def test_which_entrance_is_fastest_gives_the_best_and_the_second_per_set() -> None:
    sentences = facts("path_time", "Which entrance is the fastest to platform 2?")
    best = [text for text in sentences if text.startswith("Best entrance")]
    assert len(best) == 2
    assert "using flat" in best[0] and "Rye Gate (RG5), a walk of 80 seconds" in best[0] and "Moss Gate (MG1)" in best[0]
    assert "using all modes" in best[1] and "Rye Gate (RG5), a walk of 40 seconds" in best[1]
    assert "second best: Moss Gate (MG1), 50 seconds" in best[1]


# ---------------------------------------------------------------- departure

def test_the_departure_is_the_time_to_be_there_minus_the_walk_of_the_set_and_the_buffer() -> None:
    part = "To be at platform 2 by 10:00:00 with a buffer of 2 minutes, when must I leave the specified Moss Gate entrance?"
    sentences = facts("departure", part)
    assert any(text.startswith("Time needed from Moss Gate (MG1) to Quill Lower Deck (PL9) using flat")
               and "210 seconds" in text for text in sentences)
    assert any(text.startswith("Latest start from Moss Gate (MG1) to be at Quill Lower Deck (PL9) by 10:00:00: 09:56:30")
               for text in sentences)
    assert any("09:57:10 (the time to be there" in text for text in sentences)    # all modes: 50 + 120 seconds


def test_a_departure_goes_from_the_entrance_to_the_platform_even_when_the_text_names_the_platform_first() -> None:
    part = "To be at platform 2 by 10:00:00 with a buffer of 2 minutes, when must I leave?"
    sentences = facts("departure", part)
    assert any("from Moss Gate (MG1) to Quill Lower Deck (PL9)" in text for text in sentences)


# ---------------------------------------------------------------- the circle

def test_the_circle_gives_the_counts_the_stations_and_the_ids_in_sentences() -> None:
    sentences = facts("straight_distance", "How many records lie within 100 metres of the circle centre?")
    text = " ".join(sentences)
    assert "within 100 metres of Elm Corner (P7), including itself: 5." in text
    assert "without itself: 4" in text
    assert "stops or platforms (location_type 0 or empty): 3" in text
    assert "different station keys" in text and ": 2." in next(s for s in sentences if "station keys" in s)
    assert "P7, Q1, Q2, Q3, HUBQ" in text


def test_the_circle_centre_is_the_context_centre_when_the_part_names_no_place_and_the_part_wins_otherwise() -> None:
    assert any("Elm Corner (P7)" in s for s in facts("straight_distance", "How many stops are within 100 metres?"))
    without = CONTEXT.replace("Circle centre: stop P7. ", "")
    assert any("Quill Lower Deck (PL9)" in s
               for s in facts("straight_distance", "Which are within 30 metres of platform 2?", without))
    # The centre of the Context wins over a place the part names.
    assert "Elm Corner (P7)" in facts("straight_distance", "Which are within 30 metres of platform 2?")[0]


def test_the_boundary_counts_and_the_ids_are_cut_at_the_limit() -> None:
    index = stops_by_id(FEED)
    edge = geodesic_m(41.0100, 21.0100, 41.0103, 21.0100)
    exact = {fact.name: fact.value for fact in circle_facts(FEED, "P7", edge, 2, "Elm")}
    assert exact["locations within %g m of P7, including P7" % edge] == 2        # the centre and the one on the line
    below = circle_facts(FEED, "P7", edge - 0.001, 2, "Elm")
    assert below[0].value == 1
    listing = circle_facts(FEED, "P7", 100, 2, "Elm")[-1]
    assert listing.value == "P7, Q1" and "2 of 5" in listing.sentence
    assert circle_facts(FEED, "ZZ", 100, 2, "x") == [] and circle_facts(FEED, "P7", -1, 2, "x") == []
    assert circle_facts(Feed.from_csv_texts({"stops": "stop_id,stop_name\nA,x\n"}), "A", 5, 2, "x") == []
    assert index["P7"]["stop_name"] == "Elm Corner"


# ---------------------------------------------------------------- the nearest entrance

def test_the_nearest_entrance_and_the_second_with_two_decimals() -> None:
    sentences = facts("straight_distance", "Which entrance sits nearest platform 2?")
    nearest = [text for text in sentences if "earest location" in text]
    assert re.search(r"^Nearest location of type entrance/exit to Quill Lower Deck \(PL9\) in its station: "
                     r"Moss Gate \(MG1\), \d+\.\d{2} metres", nearest[0])
    assert nearest[1].startswith("Second nearest") and "Pine Gate (PG4)" in nearest[1]
    three = [text for text in facts("straight_distance", "Which entrance sits nearest platform 2?", decimals=3)
             if "earest location" in text]
    assert re.search(r"\d+\.\d{3} metres", three[0])
    assert nearest_facts(FEED, "PL9", 2, 3, 1)[1].value == round(nearest_facts(FEED, "PL9", 2, 3, 3)[1].value, 1)


# ---------------------------------------------------------------- what the program is sure of

def test_sure_kinds_circle_first_and_the_path_or_the_distance_of_a_single_place() -> None:
    def kinds(part: str) -> list[str]:
        return sure_kinds_of(FEED, extract_mentions(FEED, part, CONTEXT, CFG), CFG, part)
    assert kinds("How many records lie within 100 metres of the circle centre?")[0] == "straight_distance"
    assert kinds("How many are within 100 metres of platform 2?")[0] == "straight_distance"
    assert "path_time" in kinds("Which entrance is the fastest to platform 2?")
    assert "straight_distance" in kinds("Which entrance sits nearest platform 2?")


# ---------------------------------------------------------------- the edges of the best entrance and of a Context

TIE = Feed.from_csv_texts({
    "stops": "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\nS1,Ivy Hall,41.0,21.0,1,\n"
             "E1,Ivy North Entrance,41.0001,21.0,2,S1\nE2,Ivy South Entrance,41.0002,21.0,2,S1\n"
             "P1,Ivy Deck,41.0003,21.0,0,S1\nZ1,Ivy Flat,41.0004,21.0,0,\n",
    "pathways": "pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time\n"
                "A1,E1,P1,1,1,10\nA2,E2,P1,1,1,10\n"})


def tie_facts(part: str, context: str = "") -> list[str]:
    found = extract_mentions(TIE, part, context, CFG)
    return [fact.sentence for fact in facts_of_kind(TIE, found, CFG, "path_time", part, 20, NOBODY)]


def test_two_entrances_with_the_same_time_are_said_to_tie_by_id_and_a_set_that_reaches_none_says_so() -> None:
    sentences = tie_facts("Which entrance is the fastest to P1 by the tiny scheme?", "The tiny scheme allows modes 7.")
    best = [text for text in sentences if text.startswith("Best entrance") or text.startswith("No entrance")]
    assert best[0].startswith("No entrance of the station of Ivy Deck (P1) can walk to it using tiny")
    assert best[1].endswith("Ivy North Entrance (E1), a walk of 10 seconds; second best: Ivy South Entrance (E2), "
                            "10 seconds (the same time as the best).")


def test_a_station_without_an_entrance_gives_no_best_entrance_and_the_best_of_one_has_no_second() -> None:
    assert tie_facts("Which entrance is the fastest to Z1?") == []
    one = Feed.from_csv_texts({"stops": "stop_id,stop_name,location_type,parent_station\n"
                                        "S1,Ivy Hall,1,\nE1,Ivy North Entrance,2,S1\nP1,Ivy Deck,0,S1\n",
                               "pathways": "pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time\n"
                                           "A1,E1,P1,1,1,10\n"})
    part = "Which entrance is the fastest to P1?"
    sentences = [fact.sentence for fact in facts_of_kind(one, extract_mentions(one, part, "", CFG), CFG, "path_time",
                                                         part, 20, NOBODY)]
    assert sentences == ["Best entrance to Ivy Deck (P1) using all modes: Ivy North Entrance (E1), a walk of 10 seconds."]


def test_a_phrase_after_the_id_and_a_lone_name_bind_the_id_and_a_feed_without_pathways_has_no_walk() -> None:
    found = dict(extract_mentions(TIE, "?", "Exit E1 North side. Pine E2.", CFG).aliases)
    assert found["north side"] == "E1" and found["pine"] == "E2" and "exit" not in found
    empty = Feed.from_csv_texts({"stops": "stop_id,stop_name\nA,Alpha\n"})
    assert facts_of_kind(empty, extract_mentions(empty, "Walk from A to A", "", CFG), CFG, "path_time",
                         "Walk from A to A", 5, NOBODY) == []


def test_a_departure_with_no_place_gives_only_the_difference_of_times() -> None:
    part = "How much time between 08:00:00 and 08:30:00?"
    got = facts("path_time", part)[:1]
    assert got == ["Difference between 08:00:00 and 08:30:00: 1800 seconds (30 minutes)."]
