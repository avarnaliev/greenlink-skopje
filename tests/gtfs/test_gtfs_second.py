"""The second round on the walks, the departure, the waypoints and the circle (01.12.2026): general defects found on a
real feed, here on an invented feed with other words."""

import re

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.gtfs.entities import Picked, buffer_seconds, extract_mentions
from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.menu import facts_of_kind
from genai_skopje.gtfs.modes import part_sets, read_models

CFG = load_answering_settings()
STOPS = """stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,platform_code
HA,Larch Hall,41.0000,21.0000,1,,
EN1,Cork Door,41.0001,21.0000,2,HA,
EN2,Fir Door,41.0002,21.0000,2,HA,
CC,Larch Hall Concourse,41.0001,21.0001,3,HA,
LL,Larch Hall Lift Landing,41.0002,21.0001,3,HA,
PA,Larch Hall Deck One,41.0003,21.0001,0,HA,1
PB,Larch Hall Deck Two,41.0003,21.0002,0,HA,2
BS,Larch Hall,41.0500,21.0500,0,,
"""
PATHWAYS = """pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time
P1,EN1,CC,1,1,10
P2,CC,LL,1,1,5
P3,LL,PA,5,1,40
P4,CC,PA,2,1,20
P5,EN2,PA,1,0,100
"""
FEED = Feed.from_csv_texts({"stops": STOPS, "pathways": PATHWAYS})
MODELS = "Available profiles: the calm profile accepts modes 1, 4, 5 and 6; the open profile accepts all modes."
LEGEND = "Legend: Cork Door entrance EN1 to platform 1, stop PA. "
NOBODY = lambda own: Picked()  # noqa: E731


def facts(kind: str, part: str, context: str) -> list[str]:
    found = extract_mentions(FEED, part, context, CFG)
    return [fact.sentence for fact in facts_of_kind(FEED, found, CFG, kind, part, 30, NOBODY)]


def used(sentences: list[str]) -> list[str]:
    """The sets a list of both-ways sentences is for, in order."""
    return [re.search(r"using (.+?)(?: \[|:| in either)", text)[1] for text in sentences
            if text.startswith(("Walking time between", "There is no path between"))]


# ---------------------------------------------------------------- 1. a "without" in the part names the set

def test_a_model_without_a_mode_is_the_model_that_lacks_it_and_a_head_clause_with_the_word_model_does_not_hide_it() -> None:
    assert [item.name for item in read_models(MODELS, CFG).sets] == ["calm", "open"]
    for words in ("using our model without stairs", "taking a route without stairs", "with no stairs"):
        got = used(facts("path_time", f"How long from EN1 to PA {words}?", MODELS))
        assert got == ["calm", "all modes"], words


def test_the_sets_come_in_the_order_of_the_part_and_a_default_the_part_names_stays_where_it_is_named() -> None:
    part = "Between EN1 and PA, give the unrestricted result first and after that the calm profile."
    assert used(facts("path_time", part, MODELS)) == ["all modes", "calm"]
    assert used(facts("path_time", part, MODELS + " Use calm unless specified.")) == ["all modes", "calm"]
    models = read_models(MODELS, CFG)
    assert part_sets("then the calm model, after that without any limit", models, CFG) == [models.sets[0], None]


# ---------------------------------------------------------------- 2. the departure

def test_a_buffer_may_be_written_with_a_hyphen() -> None:
    assert buffer_seconds("A 90-second buffer.", CFG) == 90 and buffer_seconds("A 3-minute buffer.", CFG) == 180


def test_a_departure_from_the_entrance_the_part_names_goes_to_the_platform_of_the_context() -> None:
    part = ("Be there for the 09:30:00 departure from the Cork Door entrance, with a 90-second buffer and our model "
            "without stairs: when is the latest start?")
    sentences = facts("departure", part, LEGEND + MODELS)
    assert any(text.startswith("Time needed from Cork Door (EN1) to Larch Hall Deck One (PA) using calm")
               and "145 seconds" in text for text in sentences)
    assert any("09:27:35 (the time to be there" in text for text in sentences)


# ---------------------------------------------------------------- 3. via

def test_the_places_after_via_are_points_of_the_walk_and_the_pair_is_the_one_of_the_context() -> None:
    context = "Legend: platform 1, stop PA. Cork Door entrance EN1. " + MODELS
    part = "Walk from the platform to the entrance via Larch Hall Lift Landing using the calm model."
    ahead = facts("path_time", part, context)
    assert any(text.startswith("Legs of the walk from Larch Hall Deck One (PA) to Cork Door (EN1) via Larch Hall Lift "
                               "Landing (LL) using calm") for text in ahead)
    back = facts("path_time", part + " And the return.", context)
    legs = next(text for text in back if text.startswith("Legs of the walk from Cork Door (EN1) to Larch Hall Deck One "
                                                         "(PA) via Larch Hall Lift Landing (LL) using calm"))
    assert "pathway P3 (elevator) from LL to PA, 40 seconds" in legs and "in all 55 seconds" in legs
    touch = next(text for text in back if text.startswith("Leg that touches Larch Hall Lift Landing (LL)") and "calm" in text)
    assert "pathway P3 (elevator) from LL to PA, 40 seconds" in touch and "pathway P1" not in touch and "pathway P2" not in touch
    assert all("Larch Hall Lift Landing (LL) and" not in text for text in back)      # the point is no end of a pair


# ---------------------------------------------------------------- 4. the circle

def test_the_context_centre_wins_over_a_name_and_the_circle_is_given_first() -> None:
    context = LEGEND + "Disc centre: stop PA."
    sentences = facts("straight_distance", "How many records lie within 60 metres of Larch Hall?", context)
    assert sentences[0] == ("Number of locations of stops.txt within 60 metres of Larch Hall Deck One (PA), including "
                            "itself: 7.")
    assert "without itself: 6" in sentences[1] and "(location_type 0 or empty): 2" in sentences[2]
    assert sentences[3].endswith("among those stops or platforms: 1.")
    many = facts("straight_distance", "Which entrance is nearest, and how many records lie within 60 metres of PA?", context)
    assert many[0].startswith("Number of locations of stops.txt within 60 metres")


def test_a_role_and_a_number_in_an_anchored_station_is_the_centre_not_a_stop_of_the_same_name() -> None:
    sentences = facts("straight_distance", "How many records lie within 60 metres of Larch Hall platform 2?", "")
    assert sentences[0].startswith("Number of locations of stops.txt within 60 metres of Larch Hall Deck Two (PB)")


# ---------------------------------------------------------------- 5. no path

def test_a_set_derived_by_a_second_exclusion_is_given_and_says_no_path_when_there_is_none() -> None:
    part = "From EN1 to PA, using our model without stairs, and also exclude lifts."
    for context in (MODELS + " Dropping lifts removes mode 5.", MODELS):
        sentences = facts("path_time", part, context)
        assert used(sentences) == ["calm without lifts", "all modes"]
        assert any(text.startswith("There is no path between Cork Door (EN1) and Larch Hall Deck One (PA) using calm "
                                   "without lifts") for text in sentences)


def test_the_departure_keeps_its_platform_when_the_context_binds_more_places() -> None:
    part = "Be there for the 09:30:00 departure from the Cork Door entrance, with a 90-second buffer, using the calm model."
    context = LEGEND + "Extra doors: Fir Door EN2 and Larch Hall Deck Two PB. " + MODELS
    sentences = facts("departure", part, context)
    assert sentences and all("Larch Hall Deck Two" not in text and "Fir Door" not in text for text in sentences)
    assert any(text.startswith("Latest start from Cork Door (EN1) to be at Larch Hall Deck One (PA) by 09:30:00: 09:27:35")
               for text in sentences)
    # An entrance with no platform in its station gives nothing to walk to.
    assert facts("departure", part, "Door: Cork Door entrance EN1. " + MODELS) == []


# ---------------------------------------------------------------- the pair of a part that names one place by its name

def numbered() -> Feed:
    """The invented feed with plain numbers as ids, and a second entrance of the same name in another station."""
    ids = {"HA": "9000", "EN1": "9001", "EN2": "9002", "CC": "9003", "LL": "9004", "PA": "9005", "PB": "9006", "BS": "9007"}
    stops, pathways = STOPS, PATHWAYS
    for old, new in sorted(ids.items(), key=lambda item: -len(item[0])):
        stops = re.sub(rf"(?m)(^|,){old}(?=,|$)", rf"\g<1>{new}", stops)
        pathways = re.sub(rf"(?m)(^|,){old}(?=,|$)", rf"\g<1>{new}", pathways)
    stops += "9011,Birch Hall,41.0600,21.0600,1,,\n9010,Cork Door,41.0601,21.0600,2,9011,\n"
    return Feed.from_csv_texts({"stops": stops, "pathways": pathways})


def test_a_part_that_names_a_place_and_a_bound_platform_gets_that_pair_in_the_order_of_the_part() -> None:
    feed = numbered()
    context = ("Larch Hall: Fir Door entrance 9002 to platform 1, stop 9005. Other entrances: Cork Door 9001 and "
               "Elm Door 9020. " + MODELS + " Dropping lifts removes mode 5.")
    part = ("Cork Door is step-free. Starting at that door, can someone reach deck one while avoiding the lifts, "
            "under the calm profile? What follows from that?")
    found = extract_mentions(feed, part, context, CFG)
    sentences = [fact.sentence for fact in facts_of_kind(feed, found, CFG, "path_time", part, 30, NOBODY)]
    assert any(text.startswith("There is no path between Cork Door (9001) and Larch Hall Deck One (9005) using calm without "
                               "lifts") for text in sentences)
    assert any(text.startswith("Walking time between Cork Door (9001) and Larch Hall Deck One (9005) using all modes: "
                               "from 9001 to 9005 30 seconds") for text in sentences)
    assert not any(text.startswith("Best entrance") or "9010" in text for text in sentences)
    # Only a part that asks which entrance gets the best one.
    which = "Which entrance is the fastest to platform 1?"
    best = [fact.sentence for fact in facts_of_kind(feed, extract_mentions(feed, which, context, CFG), CFG, "path_time",
                                                    which, 30, NOBODY)]
    assert best and all(text.startswith(("Best entrance", "No entrance")) for text in best)


def test_a_part_that_names_its_entrance_is_a_pair_even_with_the_word_what_and_which_entrance_is_a_choice() -> None:
    context = LEGEND + MODELS + " Dropping lifts removes mode 5."
    named = "Cork Door is marked accessible. What can we conclude about a route without lifts from it to platform 1?"
    sentences = facts("path_time", named + " Explain, entrance included.", context)
    assert any(text.startswith("There is no path between Cork Door (EN1) and Larch Hall Deck One (PA) using calm without lifts")
               for text in sentences) and not any(text.startswith("Best entrance") for text in sentences)
    for words in ("Which entrance is the fastest to platform 1?", "What entrance is the fastest to platform 1?"):
        best = facts("path_time", words, context)
        assert best and all(text.startswith(("Best entrance", "No entrance")) for text in best), words
    assert not any(text.startswith("Best entrance") for text in facts("path_time", "What is the walk to platform 1?", context))
