"""What a Context binds to a trip (1.12.2026): the text before an id of a trip is its label, the date of its sentence is
its service day, and two ids with an arrow or "to" between them are a pair at the place that follows. A part is matched
with a label by the significant words they share, never by a fixed list of roles; with no label shared it takes all."""

from datetime import date

from genai_skopje.gtfs.entities import extract_mentions
from genai_skopje.gtfs.facts import PairBinding, TripBinding
from genai_skopje.gtfs.tripcontext import context_bindings, select_pairs, select_trips
from gtfs.ctxfeed import CFG, CONTEXT, FEED


def found(context: str = CONTEXT):
    return extract_mentions(FEED, "Question about the runs.", context, CFG)


def test_the_text_before_the_colon_is_the_label_and_the_date_of_the_sentence_is_the_service_day() -> None:
    trips = found().trip_bindings
    assert TripBinding("detour run", "K1", date(2026, 3, 30)) in trips
    assert TripBinding("night run", "K2", date(2026, 3, 31)) in trips


def test_a_trip_in_a_sentence_without_a_date_has_no_day_when_the_context_has_several() -> None:
    assert TripBinding("rainy run", "M1", None) in found().trip_bindings


def test_the_one_date_of_a_context_is_the_day_of_a_trip_whose_sentence_has_none() -> None:
    got = found("Rainy run: trip M1. Everything is for the service day 2026-03-28.")
    assert got.trip_bindings == (TripBinding("rainy run", "M1", date(2026, 3, 28)),)


def test_two_ids_with_an_arrow_or_to_between_them_are_a_pair_at_the_place_that_follows() -> None:
    pairs = found().trip_pairs
    assert pairs == (PairBinding("linked runs", "N1", "N2", "SH"), PairBinding("spare link", "N2", "K1", "SH"))


def test_a_pair_binds_its_two_trips_with_its_label_too() -> None:
    assert {(item.label, item.trip) for item in found().trip_bindings} >= {("linked runs", "N1"), ("linked runs", "N2")}


def test_ids_without_an_arrow_or_to_between_are_no_pair() -> None:
    assert found("Detour run: trip K1 and trip K2. Go to K1 now.").trip_pairs == ()


def test_a_context_without_a_trip_binds_nothing() -> None:
    assert found("Nothing here.").trip_bindings == () and found("Nothing here.").trip_pairs == ()
    assert extract_mentions(FEED, "Only a question about K1.", "", CFG).trip_bindings == ()


def test_a_part_takes_the_trips_whose_label_shares_a_significant_word_with_it() -> None:
    trips = found().trip_bindings
    assert [item.trip for item in select_trips(trips, "Is a bicycle allowed on the detour run?", CFG)] == ["K1"]
    assert [item.trip for item in select_trips(trips, "When does the night run arrive?", CFG)] == ["K2"]


def test_a_part_with_no_label_in_common_matches_none() -> None:
    assert select_trips(found().trip_bindings, "What does the flag of the selected trip say?", CFG) == ()


def test_the_label_with_most_words_in_common_wins() -> None:
    trips = (TripBinding("night run", "A", None), TripBinding("second night journey", "B", None))
    assert [item.trip for item in select_trips(trips, "the second night run", CFG)] == ["B"]
    assert [item.trip for item in select_trips(trips, "the night one", CFG)] == ["A", "B"]


def test_a_pair_is_chosen_by_its_label_else_all_pairs_are_taken() -> None:
    pairs = found().trip_pairs
    assert [item.first for item in select_pairs(pairs, "the spare link", CFG)] == ["N2"]
    assert select_pairs(pairs, "can a passenger stay seated across the change from one run to the next", CFG) == pairs
