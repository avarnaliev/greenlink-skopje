"""Edge cases of the menu of the GTFS family (30.11.2026): a damaged or missing file, a field, a level, a path or a time,
and the optional call of a part; on variants of the invented mini feed."""

from genai_skopje.gtfs.facts import Fact, Feed
from genai_skopje.gtfs.menu import say
from gtfs.minifeed import TEXTS, zip_manifest
from gtfs.test_gtfs_flow import NoAsk, recognized
from gtfs.test_gtfs_menu import FEED, STOPS, TRIPS, ask


def variant(**texts: str) -> Feed:
    return Feed.from_csv_texts({**TEXTS, "stops": STOPS, "trips": TRIPS, **texts})


def test_a_fact_without_a_value_or_with_a_yes_or_no_still_has_a_sentence() -> None:
    assert say(FEED, Fact("x", "answer of the thing", None)).sentence == "Answer of the thing: not given."
    assert say(FEED, Fact("x", "the thing is there", True)).sentence == "The thing is there: yes."
    assert say(FEED, Fact("x", "the thing is there", False)).sentence == "The thing is there: no."
    assert say(FEED, Fact("x", "no path found", None)).sentence == "No path found."
    assert say(FEED, Fact("x", "length", 1, "m")).sentence == "Length: 1 metre."
    assert say(FEED, Fact("x", "length", 12.5, "m")).sentence == "Length: 12.5 metres."
    assert say(FEED, Fact("x", "row 2 min_transfer_time", 30, "s")).sentence == "Minimum transfer time of row 2: " \
        "30 seconds."
    already = Fact("x", "n", 1, sentence="Said already.")
    assert say(FEED, already) is already


def test_without_pathways_there_is_no_walk() -> None:
    feed = variant(pathways="pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time\n")
    assert ask("path_time", "Walk from Alder East Entrance to Alder Main Platform.", feed=feed) == []


def test_an_entrance_that_reaches_nothing_is_said_so() -> None:
    feed = variant(stops=STOPS + "EC1,Cedar Entrance,41.0201,21.0200,2,SC,L0,,\n")
    assert ask("path_time", "Which entrance is best for Cedar Main Platform?", feed=feed) == [
        "No entrance of the station of Cedar Main Platform (PC1) can walk to it using all modes."]


def test_pathways_that_are_not_connections_are_counted() -> None:
    feed = variant(pathways=TEXTS["pathways"] + "WX1,NA1,EA1,1,1,\n")
    got = ask("path_time", "Walk from Alder East Entrance to Alder Main Platform.", feed=feed)
    assert got[-1] == ("1 pathway of the feed are not counted as connections because their traversal_time is empty or "
                       "damaged (empty is not 0 seconds).")


def test_a_departure_without_a_stop_or_without_a_path_says_what_it_can() -> None:
    assert ask("path_time", "Be there by 9:00 with a buffer of 2 minutes.") == []
    got = ask("path_time", "From Alder Main Platform to Cedar Main Platform, be there by 9:00 with a buffer of 2 minutes.")
    assert got[0] == "No path from PA1 to PC1 with modes all modes."


def test_a_trip_without_stop_times_gives_no_times_and_a_first_row_without_a_time_is_left_out() -> None:
    assert ask("trip_times", "When does trip TX1 arrive?", feed=variant(
        stop_times="trip_id,stop_sequence,stop_id,arrival_time,departure_time\nTX2,1,PB1,08:00:00,08:00:00\n")) == []
    feed = variant(stop_times="trip_id,stop_sequence,stop_id,arrival_time,departure_time\n"
                              "TX1,1,PA1,,\nTX1,2,PB1,,\n")
    got = ask("trip_times", "When does trip TX1 run on 2026-03-30?", feed=feed)
    assert got == []


def test_the_stops_of_a_date_are_split_by_line_after_the_total() -> None:
    feed = variant(routes=TEXTS["routes"] + "RY,AG,Y2,Other,3\n", trips=TRIPS + "RY,WD,TY1,East,0,,\n",
                   stop_times=TEXTS["stop_times"] + "TY1,1,PB1,09:00:00,09:00:00\n")
    got = ask("stop_on_date", "How many trips stop at PB1 on 2026-03-30?", feed=feed)
    assert got[0] == "Number of trips active on 2026-03-30 after calendar_dates that stop at stop PB1: 3."
    got = got[:next(number for number, text in enumerate(got) if text.startswith("On 2026-03-30"))]
    by_line = [number for number, text in enumerate(got) if "route_short_name" in text]
    assert by_line and by_line == list(range(by_line[0], len(got)))


def test_flags_of_a_station_without_a_level_and_of_a_damaged_wheelchair_value() -> None:
    got = ask("flags", "Is Alder Hall a station and what is its parent?")
    assert "Kind of location of Alder Hall (SA): station (location_type = 1)." in got
    assert "Alder Hall (SA) has no parent station." in got
    assert not any(text.startswith("Level of") for text in got)
    feed = variant(stops="stop_id,stop_name,location_type,wheelchair_boarding\nPA1,Alder Main Platform,0,x\n")
    got = ask("flags", "Can a wheelchair board at PA1?", feed=feed)
    assert not any(text.startswith("Wheelchair boarding") for text in got)
    feed = variant(stops="stop_id,stop_name,location_type,level_id\nPA1,Alder Main Platform,0,LZ\n")
    assert "Level of Alder Main Platform (PA1): level_id LZ." in ask("flags", "Which level is PA1 on?", feed=feed)


def test_levels_that_are_unknown_or_damaged_give_no_difference() -> None:
    feed = variant(stops="stop_id,stop_name,location_type,level_id\nPA1,Alder Main Platform,0,LZ\nEA1,Alder East Entrance,2,L0\n",
                   levels="level_id,level_index,level_name\nL0,,Street\nL1,-1,Under\n")
    got = ask("level", "How many levels apart are Alder Main Platform and Alder East Entrance?", feed=feed)
    assert got == ["Level of Alder East Entrance (EA1): level_id L0, level_index not given, level_name Street."]
    got = ask("level", "Compare level L0 with level L1.", feed=feed)
    assert len(got) == 2 and not any(text.startswith("Level index of") for text in got)


def test_the_part_of_a_question_that_names_a_day_asks_the_optional_call_once(tmp_path) -> None:
    calls: list[str] = []

    class Asked(NoAsk):
        def __call__(self, system, prompt, schema, max_tokens):
            calls.append(prompt)
            return {"dates": ["2026-04-04"], "mode_sets": [], "buffer_s": None, "depart_at": None}

    text = "How many trips run on Easter?"
    found = recognized(tmp_path, zip_manifest(tmp_path), text + " Trip TX1.")
    first = [f.sentence for f in found.facts_for("date_service", text, Asked(), 12)]
    again = [f.sentence for f in found.facts_for("date_service", text, Asked(), 12)]
    assert first == again and "Trips active on 2026-04-04 after calendar_dates: 2." in first[:3] and len(calls) == 1


def test_the_part_that_asks_no_optional_call_is_not_asked(tmp_path) -> None:
    found = recognized(tmp_path, zip_manifest(tmp_path), "How is trip TX1 doing?", gtfs_pick=False,
                       gtfs_exception_dates_max=1)
    assert found.facts_for("date_service", "Trips on Easter?", NoAsk(), 12) == []
    assert found.sure_kinds("Trips on Easter?") == ["trip_times", "flags"]


def test_a_part_without_a_date_gets_the_dates_of_calendar_dates_when_they_are_few(tmp_path) -> None:
    found = recognized(tmp_path, zip_manifest(tmp_path), "How is trip TX1 doing?", gtfs_pick=False)
    got = [f.sentence for f in found.facts_for("date_service", "Trips on Easter?", NoAsk(), 12)]
    assert any(text.startswith("On 2026-04-04 (Saturday): after the exceptions 2 trips") and "taken from calendar_dates" in text
               for text in got)
    assert any(text.startswith("On 2026-04-06 (Monday): after the exceptions 0 trips") for text in got)
    assert "date_service" in found.sure_kinds("Trips on Easter?")
    assert "date_service" not in found.sure_kinds("How is trip TX1 doing?")


def test_a_part_with_a_date_of_its_own_does_not_take_the_dates_of_calendar_dates(tmp_path) -> None:
    found = recognized(tmp_path, zip_manifest(tmp_path), "How is trip TX1 doing?", gtfs_pick=False)
    got = [f.sentence for f in found.facts_for("date_service", "Trips on 2026-04-04?", NoAsk(), 12)]
    assert not any("2026-04-06" in text for text in got)
