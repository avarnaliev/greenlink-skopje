"""A role and a number ("platform 7", "lift 3", "entrance north") names a location only inside an anchored station, and
never one of another station; when two children of the station answer to the same words, the id the Context gives
for that role decides (30.11.2026). On the invented mini feed with a second platform coded 7."""

from genai_skopje.gtfs.entities import extract_mentions
from genai_skopje.gtfs.facts import Feed
from gtfs.minifeed import TEXTS
from gtfs.test_gtfs_menu import CFG, FEED, STOPS

TWIN = Feed.from_csv_texts({**TEXTS, "stops": STOPS + "PA2,Alder Main Platform Two,41.0002,21.0001,0,SA,L1,7,\n"})


def found(question: str, context: str = "", feed: Feed = FEED):
    return extract_mentions(feed, question, context, CFG)


def test_a_role_with_a_number_without_an_anchored_station_names_no_location() -> None:
    assert found("Meet at platform 7, lift 3 and entrance north.").stops == ()


def test_a_role_in_an_anchored_station_names_exactly_its_child_and_never_one_of_another_station() -> None:
    assert found("In Alder Hall, platform 7 and lift 3.").stops == ("SA", "PA1", "LA3")
    assert found("In Birch Square, lift 3.").stops == ("SB",)
    assert found("In Alder Hall, the entrance north.").stops == ("SA", "EA2")


def test_two_children_of_one_role_name_nothing_unless_the_context_gives_the_id() -> None:
    assert found("In Alder Hall, platform 7.", feed=TWIN).stops == ("SA",)
    got = found("In Alder Hall, platform 7.", "The platform is PA2.", feed=TWIN)
    assert got.stops == ("PA2", "SA")
