"""Names and ids of the GTFS entities (30.11.2026, round 4): a stop name counts alone when it has a word that is no word
of a role, no number and at least four letters (no uniqueness: it names every row that carries it); otherwise only
inside a station anchored by an exact id; the ids of the Context come first and are never cut by the limit; a pair is
made of the places the text names, never of the other entrances of their station. On an invented feed of four
stations."""

from dataclasses import replace

from genai_skopje.gtfs.facts import Feed, Mentions
from genai_skopje.gtfs.menu import facts_of_kind
from genai_skopje.gtfs.entities import Picked, extract_mentions
from gtfs.minifeed import TEXTS
from gtfs.test_gtfs_menu import CFG

STOPS = """stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,level_id
SA,Alder Hall,41.0000,21.0000,1,,
EA1,Platform 2,41.0001,21.0000,2,SA,
SB,Birch Square,41.0100,21.0100,1,,
EB1,Platform 2,41.0101,21.0100,2,SB,
SC,Cedar Gate,41.0200,21.0200,1,,
EC1,Platform 2,41.0201,21.0200,2,SC,
SD,Dune Court,41.0300,21.0300,1,,
ED1,Dune North Entrance,41.0301,21.0300,2,SD,
ED2,Dune South Entrance,41.0302,21.0300,2,SD,
ED3,Dune East Entrance,41.0303,21.0300,2,SD,
ED4,Dune West Entrance,41.0304,21.0300,2,SD,
PD1,Dune Platform,41.0305,21.0301,0,SD,
12,Dune Bay,41.0306,21.0301,0,SD,
SE,Zephyr,41.0400,21.0400,1,,
SG,Vesper 3.Gate,41.0500,21.0500,1,,
LZ,Lift,41.0600,21.0600,3,,
EN,Entrance 3,41.0700,21.0700,2,,
MP1,Willow Cross,41.0800,21.0800,0,,
MP2,Willow Cross,41.0801,21.0800,0,,
MP3,Willow Cross,41.0802,21.0800,0,,
"""
PATHWAYS = """pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time
W1,ED1,PD1,1,1,10
W2,ED2,PD1,1,1,20
W3,ED3,PD1,1,1,30
W4,ED4,PD1,1,1,40
"""
ROUTES = """route_id,agency_id,route_short_name,route_long_name,route_type
RX,AG,X1,Crosstown,3
R71,AG,71,,0
R13,AG,13A,,3
"""
FEED = Feed.from_csv_texts({**TEXTS, "stops": STOPS, "pathways": PATHWAYS, "routes": ROUTES})


def found(question: str, context: str = "", cfg=CFG) -> Mentions:
    return extract_mentions(FEED, question, context, cfg)


def test_a_name_shared_by_entrances_of_three_stations_is_no_entity_without_an_anchor() -> None:
    assert found("Meet at Platform 2.").stops == ()


def test_a_name_inside_a_station_anchored_by_an_exact_id_names_only_its_own_stop() -> None:
    assert found("At SA, Platform 2.").stops == ("SA", "EA1")
    assert found("At SB, Platform 2.").stops == ("SB", "EB1")


def test_a_unique_one_word_name_or_one_word_with_a_number_and_a_role_is_an_entity() -> None:
    assert found("Where is Zephyr?").stops == ("SE",)
    assert found("Where is Vesper 3.Gate?").stops == ("SG",)


def test_a_whole_name_shared_by_several_rows_names_all_of_them_without_a_parent() -> None:
    assert found("Where is Willow Cross?").stops == ("MP1", "MP2", "MP3")


def test_a_number_as_a_short_name_of_a_line_is_a_line_after_a_word_for_the_kind_of_line() -> None:
    assert found("When does tram 71 run?").routes == ("R71",)
    assert found("When does the bus 13A run?").routes == ("R13",)
    assert found("When does the u-bahn 71 run?").routes == ("R71",)
    assert found("When does 71 run?").routes == ()


def test_a_name_of_only_a_role_a_number_or_a_short_word_is_no_entity_even_when_unique() -> None:
    assert found("Where is the Lift?").stops == ()
    assert found("Where is Entrance 3?").stops == ()


def test_a_unique_name_with_a_word_that_is_no_role_counts_alone_and_is_found_inside_its_station_too() -> None:
    assert found("Go to Dune Platform.").stops == ("PD1",)
    assert found("Go to Dune Court.").stops == ("SD",)
    assert found("At Dune Court, Dune Platform.").stops == ("SD", "PD1")


def test_the_ids_of_the_context_come_first_and_are_never_cut_by_the_limit() -> None:
    cfg = replace(CFG, gtfs_max_entities=2)
    assert found("Walk to PD1.", "Entrances ED1, ED2 and ED3.", cfg).stops == ("ED1", "ED2", "ED3")
    assert found("Walk to PD1.", "Entrances ED1 and ED2.", cfg).stops == ("ED1", "ED2")
    assert found("Walk to PD1.", "Entrance ED1.", replace(CFG, gtfs_max_entities=3)).stops == ("ED1", "PD1")


def test_a_number_after_a_word_for_a_platform_in_the_context_is_the_id() -> None:
    assert found("Where is it?", "Take platform 12.").stops == ("12",)
    assert found("Where is it?", "Take 12.").stops == ()


def test_the_pair_is_the_entrance_and_the_platform_of_the_context_not_the_other_entrances() -> None:
    question = "How long is the walk between the entrance and the platform of Dune Court?"
    context = "The entrance is ED2 and the platform is PD1."
    mentions = extract_mentions(FEED, question, context, CFG)
    got = [f.sentence for f in facts_of_kind(FEED, mentions, CFG, "path_time", question, 12, lambda own: Picked())]
    assert got and all("ED2" in text and "PD1" in text for text in got[:3])
    assert not any(other in text for text in got for other in ("ED1", "ED3", "ED4"))
