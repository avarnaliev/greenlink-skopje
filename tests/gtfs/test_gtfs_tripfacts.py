"""The trips and the pairs a Context labels, in the facts of the kinds of trips and transfers (1.12.2026): the part picks
its trips by the words of the label, the times are for the service day of the Context, and the facts say whether the
arrival falls on the day after, whether the trip runs that day, the record of a pair and the gap between its trips."""

from genai_skopje.gtfs.entities import extract_mentions
from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.menu import facts_of_kind, sure_kinds_of
from genai_skopje.gtfs.entities import Picked
from gtfs.ctxfeed import CFG, CONTEXT, FEED, TRANSFERS, STOP_TIMES, TRIPS
from gtfs.minifeed import TEXTS


def ask(kind: str, part: str, context: str = CONTEXT, feed: Feed = FEED, limit: int = 12) -> list[str]:
    found = extract_mentions(feed, f"Question. {part}", context, CFG)
    return [fact.sentence for fact in facts_of_kind(feed, found, CFG, kind, part, limit, lambda own: Picked())]


def test_the_part_takes_the_trip_of_its_label_and_the_times_of_the_service_day_of_the_context() -> None:
    got = ask("trip_times", "From start to finish, how many seconds does the night run last?")
    assert got[0].startswith("First departure of trip K2 from Hill Road Rail One (PH1): 23:50:00 in the feed = Tuesday "
                             "31 March 2026, 23:50 (24-hour) local (Europe/Berlin) = 2026-03-31 21:50 UTC")
    assert got[1].startswith("Last arrival of trip K2 at Birch Main Platform (PB1): 25:10:00 in the feed = Wednesday "
                             "1 April 2026, 01:10 (24-hour) local (Europe/Berlin) = 2026-03-31 23:10 UTC")
    assert got[2] == "Duration of trip K2 from its first departure to its last arrival: 4800 seconds (1 hour 20 minutes)."
    assert not any("K1" in text for text in got)


def test_the_arrival_after_midnight_falls_on_the_day_after_the_service_day() -> None:
    got = ask("trip_times", "Does the arrival of the night run fall on the following date?")
    assert ("Last arrival of trip K2 falls on Wednesday 1 April 2026; the day after the service day 2026-03-31: yes."
            in got[:4])
    got = ask("trip_times", "Does the arrival of the detour run fall on the following date?")
    assert ("Last arrival of trip K1 falls on Monday 30 March 2026; the day after the service day 2026-03-30: no."
            in got[:4])


def test_the_trip_says_whether_it_runs_on_its_service_day_and_which_service_and_weekday() -> None:
    got = ask("trip_times", "Is the night run active on its service day?")
    assert ("Trip K2 (service WD) is active on 2026-03-31 (Tuesday): yes (by the calendar flags: yes; added by "
            "calendar_dates: no; removed by calendar_dates: no).") in got[:5]
    got = ask("trip_times", "Is the rainy run active?", "Rainy run: trip M1. Dates 2026-03-30 and 2026-03-31.")
    assert ("Trip M1 (service WE) is active on 2026-03-30 (Monday): no (by the calendar flags: no; added by "
            "calendar_dates: no; removed by calendar_dates: no).") in got


def test_a_part_with_no_label_in_common_takes_the_trips_of_the_context() -> None:
    got = ask("trip_times", "When does the selected trip depart?")
    assert any("trip K1" in text for text in got) and any("trip K2" in text for text in got)


def test_the_flags_of_the_trip_of_the_label_come_with_meaning_and_raw_value() -> None:
    got = ask("flags", "Is a bicycle allowed on the detour run?")
    assert got[0] == "Bicycles on trip K1: allowed (at least one bicycle) (bikes_allowed = 1)."
    assert got[1] == "Wheelchair access on trip K1: not possible (wheelchair_accessible = 2)."
    assert not any("K2" in text for text in got)


def test_a_part_about_wheelchairs_has_the_wheelchair_flag_first() -> None:
    got = ask("flags", "What does the wheelchair flag say for the detour run?")
    assert got[0].startswith("Wheelchair access on trip K1: not possible")


def test_the_record_of_a_pair_says_its_type_and_that_an_empty_time_is_not_zero_and_the_gap_follows() -> None:
    got = ask("transfer", "Can a passenger stay seated across the change from one run to the next, and what scheduled gap lies "
                          "between the arrival of the first and the departure of the second?")
    assert got[0] == ("transfers.txt record for trip N1 to trip N2 (row 1): transfer_type 4 = in-seat transfer (stay "
                      "on board); min_transfer_time not given (the field is empty, which is not the same as 0 seconds).")
    assert got[1] == ("Scheduled gap at Hill Road Rail One (PH1): trip N1 arrives at 07:55:00 and trip N2 departs at "
                      "08:05:00: 600 seconds (10 minutes).")


def test_a_given_zero_minimum_time_is_zero_seconds_and_the_pair_is_chosen_by_its_label() -> None:
    got = ask("transfer", "What does the spare link need?")
    assert got[0] == ("transfers.txt record for trip N2 to trip K1 (row 2): transfer_type 2 = requires a minimum "
                      "transfer time; min_transfer_time 0 seconds (the field is given).")
    assert got[1].startswith("Scheduled gap at Hill Road Rail One (PH1): trip N2 arrives at 08:00:00 and trip K1 "
                             "departs at 08:00:00: 0 seconds")
    assert not any("trip N1 to trip N2" in text for text in got[:2])


def test_a_pair_without_a_record_says_so_and_its_gap_is_taken_at_the_place_of_the_sentence() -> None:
    got = ask("transfer", "Is the odd link a transfer?", "Odd link N1 -> M1 at Birch Square.")
    assert got[0] == "transfers.txt has no record for trip N1 to trip M1."
    assert got[1] == ("Scheduled gap at Birch Main Platform (PB1): trip N1 arrives at 07:00:00 and trip M1 departs at "
                      "10:00:00: 10800 seconds (3 hours).")


def test_a_feed_without_transfers_says_it_has_no_file() -> None:
    feed = Feed.from_csv_texts({**{k: v for k, v in TEXTS.items() if k != "transfers"}, "trips": TRIPS,
                                "stop_times": STOP_TIMES})
    got = ask("transfer", "Is the linked runs a transfer?", "Linked runs N1 -> N2 at Cedar Gate.", feed)
    assert got[0] == "The feed has no transfers.txt, so it has no record for trip N1 to trip N2."


def test_without_a_pair_in_the_context_the_transfers_of_the_trips_of_the_part_are_as_before() -> None:
    got = ask("transfer", "Is there a transfer between N1 and N2?", "")
    assert any("transfer_type" in text for text in got)
    assert not any(text.startswith("transfers.txt record") for text in got)


def test_a_part_about_staying_on_board_is_sure_of_the_transfer_kind_when_the_context_has_a_pair() -> None:
    part = "Can a passenger stay seated across the change from one run to the next?"
    found = extract_mentions(FEED, part, CONTEXT, CFG)
    assert "transfer" in sure_kinds_of(FEED, found, CFG, part)
    assert TRANSFERS and found.trip_pairs
