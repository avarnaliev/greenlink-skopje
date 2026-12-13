"""The bindings of a Context (a phrase with a role or a name next to an id) and the anchoring of a station by a word of
its name (01.12.2026), on an invented feed with invented names."""

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.gtfs.entities import anchored_station, extract_mentions, part_mentions
from genai_skopje.gtfs.facts import Feed

CFG = load_answering_settings()
STOPS = """stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,platform_code
ST,Quill Hall,41.0000,21.0000,1,,
MG1,Moss Gate,41.0001,21.0000,2,ST,
MG2,Moss Gate,41.0500,21.0500,2,ST2,
PG4,Pine Gate,41.0002,21.0000,2,ST,
RG5,Rye Gate,41.0003,21.0000,2,ST,
PL9,Quill Lower Deck,41.0001,21.0001,0,ST,2
PL8,Quill Upper Deck,41.0001,21.0002,0,ST,1
ST2,Dune Hall,41.0500,21.0500,1,,
PD1,Dune Deck,41.0501,21.0501,0,ST2,1
P7,Elm Corner,41.0100,21.0100,0,,
P8,Elm Corner Two,41.0101,21.0100,0,,
"""
FEED = Feed.from_csv_texts({"stops": STOPS})
CONTEXT = ("Setup: Moss Gate entrance MG1 towards platform 2, stop PL9. Extra doors: Pine Gate PG4 and Rye Gate RG5. "
           "Circle centre: stop P7.")


def aliases() -> dict[str, str]:
    return dict(extract_mentions(FEED, "Which door is best?", CONTEXT, CFG).aliases)


def test_a_context_phrase_with_a_role_or_a_name_next_to_an_id_is_an_alias_of_the_id() -> None:
    found = aliases()
    assert found["moss gate entrance"] == "MG1" and found["moss gate"] == "MG1"
    assert found["platform 2"] == "PL9"          # the phrase before a bare "stop <id>" after a comma
    assert found["pine gate"] == "PG4" and found["rye gate"] == "RG5"
    assert found["circle centre"] == "P7"        # the phrase before a bare "stop <id>" after a colon
    # A phrase made only of roles, links or digits is no alias, and a lone word of a phrase of several is none.
    assert "stop" not in found and "entrance" not in found and "moss" not in found and "gate entrance" not in found


def test_the_centre_word_of_a_phrase_gives_the_centre_of_a_circle() -> None:
    assert extract_mentions(FEED, "How many?", CONTEXT, CFG).centre == "P7"
    assert extract_mentions(FEED, "How many?", "No ids here.", CFG).centre == ""


def test_a_phrase_that_binds_two_ids_is_dropped_and_an_id_not_in_the_feed_binds_nothing() -> None:
    found = dict(extract_mentions(FEED, "?", "Left: Pine Gate PG4. Right: Pine Gate RG5. Far: Oak Gate ZZ9.", CFG).aliases)
    assert "pine gate" not in found and "oak gate" not in found
    assert extract_mentions(FEED, "?", "Moss Gate near the park.", CFG).aliases == ()


def test_a_part_that_names_the_phrase_takes_the_bound_id_before_any_name_of_the_feed() -> None:
    bound = extract_mentions(FEED, "x", CONTEXT, CFG).aliases
    # "Moss Gate" is the name of two locations; the Context binds one of them to the words of the part.
    assert part_mentions(FEED, "Walk from the specified Moss Gate entrance to platform 2.", CFG, aliases=bound).stops \
        == ("MG1", "PL9")
    assert part_mentions(FEED, "Walk from the specified Moss Gate.", CFG, aliases=bound).stops == ("MG1",)
    assert part_mentions(FEED, "Walk from the specified Moss Gate.", CFG).stops == ("MG1", "MG2")  # guard: no binding


def test_the_alias_is_matched_whole_and_the_longest_first() -> None:
    bound = extract_mentions(FEED, "x", CONTEXT, CFG).aliases
    assert part_mentions(FEED, "the platform 20 and the mossy gate entrances", CFG, aliases=bound).stops == ()
    assert part_mentions(FEED, "PLATFORM 2 then Pine Gate", CFG, aliases=bound).stops == ("PL9", "PG4")


def test_a_question_that_names_the_phrase_gets_the_id_and_its_station_as_an_anchor() -> None:
    found = extract_mentions(FEED, "How long from the Moss Gate entrance to platform 2?", CONTEXT, CFG)
    assert found.stops[:2] == ("MG1", "PL9")
    assert found.anchors == ("ST", "P7")


def test_a_word_that_starts_the_name_of_exactly_one_station_anchors_it() -> None:
    # "Quill" starts the names of the station and of its decks only; "Elm" starts two stand-alone stops (no station).
    assert extract_mentions(FEED, "How many decks has Quill's lower part?", "", CFG).anchors == ("ST",)
    assert part_mentions(FEED, "Quill platform 2 and lift", CFG).anchors == ("ST",)


def test_a_word_of_a_group_of_locations_with_one_parent_anchors_the_parent() -> None:
    feed = Feed.from_csv_texts({"stops": "stop_id,stop_name,location_type,parent_station\n"
                                         "HUB,Central,1,\nA,Garnet North,0,HUB\nB,Garnet South,0,HUB\n"
                                         "C,Garnet Far,0,OTHER\nOTHER,Other,1,\n"})
    assert part_mentions(feed, "Garnet?", CFG).anchors == ()          # two parents: not one group
    feed = Feed.from_csv_texts({"stops": "stop_id,stop_name,location_type,parent_station\n"
                                         "HUB,Central,1,\nA,Garnet North,0,HUB\nB,Garnet South,0,HUB\n"})
    assert part_mentions(feed, "the Garnet's lifts", CFG).anchors == ("HUB",)


def test_a_word_that_starts_two_stations_a_role_a_short_or_a_common_word_anchors_nothing() -> None:
    feed = Feed.from_csv_texts({"stops": "stop_id,stop_name,location_type,parent_station\n"
                                         "S1,Birch North,1,\nS2,Birch South,1,\nS3,Ash Hall,1,\nS4,Platform Hall,1,\n"})
    for text in ("Birch", "Ash", "platform", "the", "birchwood"):
        assert part_mentions(feed, text, CFG).anchors == ()


def test_anchored_station_is_the_one_station_the_mentions_are_anchored_to() -> None:
    assert anchored_station(FEED, part_mentions(FEED, "Quill lift 1", CFG)) == "ST"
    assert anchored_station(FEED, part_mentions(FEED, "nothing here", CFG)) is None
    both = part_mentions(FEED, "Quill and Dune", CFG)
    assert both.anchors == ("ST", "ST2") and anchored_station(FEED, both) is None
    assert anchored_station(Feed.from_csv_texts({}), part_mentions(FEED, "Quill", CFG)) is None
