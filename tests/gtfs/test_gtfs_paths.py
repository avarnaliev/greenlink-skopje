"""The facts of path_time (30.11.2026): the two directions, the directions followed against ignored, the legs with
their modes and seconds, the set of modes named with its numbers and the Context's set first, and the pair as the
Context gives it. On the invented mini feed of test_gtfs_menu."""

from genai_skopje.gtfs.entities import Picked
from genai_skopje.gtfs.facts import ModeSet
from gtfs.test_gtfs_menu import ask

NO_STAIRS = lambda own: Picked(mode_sets=(ModeSet("without stairs", frozenset({1, 5})),))  # noqa: E731


def test_the_first_fact_gives_both_directions() -> None:
    got = ask("path_time", "How long is the walk between Alder East Entrance and Alder Main Platform?")
    assert got[0] == ("Walking time between Alder East Entrance (EA1) and Alder Main Platform (PA1) using all modes: from EA1 to "
                      "PA1 70 seconds (1 minute 10 seconds); from PA1 to EA1 there is no walk that follows the "
                      "directions of the pathways.")


def test_the_second_fact_sets_the_directions_followed_against_everything_two_ways() -> None:
    got = ask("path_time", "How long is the walk from Alder Node to Alder East Entrance?")
    assert got[1] == ("From Alder Node (NA1) to Alder East Entrance (EA1) using all modes: no walk follows the directions of "
                      "the pathways; with every pathway walkable both ways it takes 30 seconds.")
    got = ask("path_time", "How long is the walk from Alder East Entrance to Alder Main Platform?")
    assert got[1] == ("From Alder East Entrance (EA1) to Alder Main Platform (PA1) using all modes: 70 seconds (1 minute 10 seconds) "
                      "following the directions of the pathways, 70 seconds (1 minute 10 seconds) with every pathway "
                      "walkable both ways; the difference is 0 seconds.")


def test_the_legs_come_with_their_mode_and_seconds_and_a_named_set_names_its_modes_and_comes_first() -> None:
    got = ask("path_time", "Walk from Alder East Entrance to Alder Main Platform without stairs.", picker=NO_STAIRS)
    assert "using without stairs [1 walkway, 5 elevator]" in got[0]
    assert any(text.startswith("Legs of the walk from Alder East Entrance (EA1)") and "pathway WA1 (walkway)" in text
               and "30 seconds" in text for text in got)
    assert "using all modes" in got[1] or "using all modes" in got[2]


def test_the_pair_is_an_entrance_and_a_platform_not_two_entrances() -> None:
    got = ask("path_time", "Walk between EA1, EA2 and PA1.")
    assert got
    assert not any("Alder East Entrance (EA1) and Alder Hall Entrance North" in text
                   or "Alder East Entrance (EA1) to Alder Hall Entrance North" in text for text in got)
    assert any("Alder Main Platform (PA1)" in text for text in got)
