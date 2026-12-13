"""A station anchored by one word and asked for "all its stops", a part with no entity that takes those of the part before
it, and a part about a trip being active (1.12.2026), on the invented feed of the Context."""

from genai_skopje.gtfs.entities import Picked, extract_mentions
from genai_skopje.gtfs.menu import facts_of_kind, sure_kinds_of
from gtfs.ctxfeed import CFG, CONTEXT, FEED

STATION_PART = ("The parent record of Hill carries flag 0. Is that enough to decide accessibility for every child "
                "place: both train platforms and the shuttle-bus stop?")
FIRST = "In seconds, what is the timetabled span of the night run here?"
SECOND = "Is its arrival stamped with the next calendar date?"


def ask(kind: str, part: str, context: str = CONTEXT, earlier: tuple[str, ...] = (), limit: int = 12) -> list[str]:
    found = extract_mentions(FEED, part, context, CFG)
    return [fact.sentence for fact in
            facts_of_kind(FEED, found, CFG, kind, part, limit, lambda own: Picked(), earlier=earlier)]


def test_a_station_anchored_by_a_word_gives_its_flag_then_every_platform_and_stop_by_platform_code() -> None:
    got = ask("flags", STATION_PART)
    assert got[0].startswith("Wheelchair boarding at Hill Road (SH)")
    assert [text.split(":")[0] for text in got[1:4]] == [
        "Wheelchair boarding at Hill Road Rail One (PH1), platform_code 1",
        "Wheelchair boarding at Hill Road Rail Two (PH2), platform_code 2",
        "Wheelchair boarding at Hill Road Bus Stop (BH1), platform_code B"]
    assert not any("trip K1" in text for text in got)


def test_guard_one_stop_asked_for_alone_stays_one_stop_without_a_word_for_all() -> None:
    got = ask("flags", "Hill's flag: is the replacement-bus stop wheelchair accessible?", "")
    assert not any(text.startswith("Wheelchair boarding at Hill Road Rail") for text in got)


def test_guard_a_part_with_a_station_by_a_word_and_a_flag_is_sure_of_the_flags() -> None:
    found = extract_mentions(FEED, STATION_PART, CONTEXT, CFG)
    assert sure_kinds_of(FEED, found, CFG, STATION_PART)[0] == "flags"


def test_a_part_with_no_entity_and_a_pronoun_takes_the_trip_of_the_part_before_it() -> None:
    found = extract_mentions(FEED, f"{FIRST} {SECOND}", CONTEXT, CFG)
    got = [fact.sentence for fact in
           facts_of_kind(FEED, found, CFG, "trip_times", SECOND, 12, lambda own: Picked(), earlier=(FIRST,))]
    assert any("trip K2 falls on Wednesday 1 April 2026" in text for text in got)
    assert not any("trip K1" in text for text in got)
    assert "trip_times" in sure_kinds_of(FEED, found, CFG, SECOND, earlier=(FIRST,))


def test_guard_the_duration_in_seconds_of_the_part_before_is_a_fact_of_its_own_part() -> None:
    got = ask("trip_times", FIRST)
    assert "Duration of trip K2 from its first departure to its last arrival: 4800 seconds (1 hour 20 minutes)." in got


def test_a_part_with_no_pronoun_or_with_entities_of_its_own_does_not_inherit() -> None:
    found = extract_mentions(FEED, f"{FIRST} Is trip K1 late?", CONTEXT, CFG)
    own = facts_of_kind(FEED, found, CFG, "trip_times", "Is trip K1 late?", 12, lambda o: Picked(), earlier=(FIRST,))
    assert own and "K1" in own[0].sentence
    plain = facts_of_kind(FEED, found, CFG, "trip_times", "What is the departure time?", 12, lambda o: Picked(),
                          earlier=(FIRST,))
    assert any("trip N1" in fact.sentence for fact in plain)


def test_the_chain_goes_back_through_parts_that_have_a_pronoun_and_no_entity_either() -> None:
    found = extract_mentions(FEED, "x", CONTEXT, CFG)
    got = facts_of_kind(FEED, found, CFG, "trip_times", "And does it arrive late?", 12, lambda o: Picked(),
                        earlier=(SECOND, FIRST))
    assert got and all("K1" not in fact.sentence for fact in got)


def test_a_part_about_a_trip_being_active_has_that_fact_first() -> None:
    got = ask("trip_times", "Is this trip active, and on which service day?",
              "Detour run: trip K1, service day 2026-03-30.")
    assert got[0].startswith("Trip K1 (service WD) is active on 2026-03-30 (Monday): yes")


def test_a_date_of_the_part_is_the_service_day_asked_instead_of_the_one_of_the_context() -> None:
    got = ask("trip_times", "Is the detour run active on 2026-04-04?")
    assert got[0].startswith("Trip K1 (service WD) is active on 2026-04-04 (Saturday): yes")
    assert "added by calendar_dates: yes" in got[0]
