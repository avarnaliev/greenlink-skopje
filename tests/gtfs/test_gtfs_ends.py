"""The trips that start and that end at a station (30.11.2026): the first and the last row of each trip that stops at a
mentioned location are read while streaming stop_times, and counted for a date, with numbers counted by hand on a small
invented feed: a trip that passes through the station, trips that end and start there in both directions, a trip whose
rows are out of order in the file and a trip of a day that does not run."""

import io
from dataclasses import replace
from datetime import date
from pathlib import Path

from answering.answerfixtures import run_settings
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question
from genai_skopje.gtfs.core import stop_end_facts
from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.provider import GtfsProvider
from genai_skopje.families.sheet import build_sheet
from genai_skopje.gtfs.stream import trip_ends
from genai_skopje.readers import Input
from gtfs.minifeed import zip_manifest

TEXTS = {
    "routes": "route_id,route_short_name,route_type\nRA,U1,3\nRB,U2,3\n",
    "calendar": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                "WD,1,1,1,1,1,0,0,20260101,20261229\nWE,0,0,0,0,0,1,1,20260101,20261229\n",
    "trips": "route_id,service_id,trip_id\nRA,WD,T1\nRA,WD,T2\nRA,WD,T3\nRB,WD,T4\nRB,WD,T5\nRB,WD,T6\nRA,WD,T7\n"
             "RA,WE,T8\nRA,WD,T9\n",
    "stops": "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n"
             "ST,Central Hall,41.0,21.0,1,\nP1,Hall Platform,41.0,21.0,0,ST\nP2,West Yard,41.1,21.1,0,\n"
             "P3,East Yard,41.2,21.2,0,\n",
    # T1 passes through P1; T2 and T7 end there; T3 starts there; T4 ends there and T5 starts there (the other way);
    # T6 does not stop there; T7 is written out of order; T8 runs on weekends; T9 has one row, at the station.
    "stop_times": "trip_id,stop_sequence,stop_id,arrival_time,departure_time\n"
                  "T1,1,P2,08:00:00,08:00:00\nT1,2,P1,08:10:00,08:11:00\nT1,3,P3,08:20:00,08:20:00\n"
                  "T2,1,P2,09:00:00,09:00:00\nT2,2,P1,09:10:00,09:10:00\n"
                  "T3,1,P1,10:00:00,10:00:00\nT3,2,P3,10:10:00,10:10:00\n"
                  "T4,1,P3,11:00:00,11:00:00\nT4,2,P1,11:10:00,11:10:00\n"
                  "T5,1,P1,12:00:00,12:00:00\nT5,2,P2,12:10:00,12:10:00\n"
                  "T6,1,P2,13:00:00,13:00:00\nT6,2,P3,13:10:00,13:10:00\n"
                  "T7,5,P1,14:30:00,14:30:00\nT7,1,P2,14:00:00,14:00:00\nT7,3,P3,14:20:00,14:20:00\n"
                  "T8,1,P2,15:00:00,15:00:00\nT8,2,P1,15:10:00,15:10:00\n"
                  "T9,1,P1,16:00:00,16:00:00\n",
}
TUESDAY = date(2026, 4, 7)
QUESTION = "How many trips start and end at Central Hall on 2026-04-07?"
END = "number of trips active on 2026-04-07 after calendar_dates that end at stop ST or its children"
START = "number of trips active on 2026-04-07 after calendar_dates that start at stop ST or its children"
STOP = "number of trips active on 2026-04-07 after calendar_dates that stop at stop ST or its children"


def facts_of(tmp_path: Path, **answering: object) -> dict[str, object]:
    manifest = zip_manifest(tmp_path, texts=TEXTS)
    question = Question("q1", "c1", "transit", QUESTION, "", tuple(manifest))
    settings = run_settings("http://127.0.0.1:9", **({"family_gtfs": True} | answering))

    class NoAsk:
        prompts = None

        def __call__(self, *args):
            return None

    found = GtfsProvider().recognize(question, manifest, tmp_path, [], settings)
    return {fact.name: fact.value for fact in build_sheet(found.facts(NoAsk()), 100_000).facts}


def test_the_trips_that_end_and_start_at_a_station_are_counted_from_the_first_and_last_rows(tmp_path: Path) -> None:
    found = facts_of(tmp_path)
    # Active on Tuesday and stopping at the station: T1, T2, T3, T4, T5, T7, T9 (T8 runs on weekends).
    assert found[STOP] == 7
    # End: T2, T4, T7 (written out of order) and T9 (its only row); start: T3, T5 and T9.
    assert found[END] == 4 and found[START] == 3
    assert found["number of trips of route_short_name U1 active on 2026-04-07 after calendar_dates that end at stop ST "
                 "or its children"] == 3
    assert found["number of trips of route_short_name U2 active on 2026-04-07 after calendar_dates that end at stop "
                 "ST or its children"] == 1
    assert found["number of trips of route_short_name U2 active on 2026-04-07 after calendar_dates that start at "
                 "stop ST or its children"] == 1
    assert found["number of trips of route_short_name U1 active on 2026-04-07 after calendar_dates that start at "
                 "stop ST or its children"] == 2


def test_with_the_rows_of_the_station_over_the_limit_there_are_no_facts_of_ends(tmp_path: Path) -> None:
    found = facts_of(tmp_path, gtfs_max_stop_time_rows=3)
    assert END not in found and START not in found and STOP not in found


def test_the_ends_of_a_feed_are_only_those_that_were_read() -> None:
    feed = Feed.from_csv_texts({k: v for k, v in TEXTS.items() if k != "stop_times"})
    assert stop_end_facts(feed, "ST", TUESDAY, 8) == []
    read = replace(feed, stats={"stop_times": {"ends_complete": 1}}, ends={"T2": ("P2", "P1"), "T3": ("P1", "P3")})
    found = {fact.name: fact.value for fact in stop_end_facts(read, "ST", TUESDAY, 8)}
    assert found[END] == 1 and found[START] == 1
    assert stop_end_facts(read, "NOPE", TUESDAY, 8) == []
    assert stop_end_facts(replace(read, stats={"stop_times": {"ends_complete": 0}}), "ST", TUESDAY, 8) == []
    # The limit of names: none given with a limit of 0.
    assert [fact.name for fact in stop_end_facts(read, "ST", TUESDAY, 0)] == [END, START]


def test_a_damaged_sequence_is_skipped_when_the_ends_are_read(tmp_path: Path) -> None:
    raw = ("trip_id,stop_sequence,stop_id\nT1,x,P9\nT1,2,P1\nT1,1,P2\nT2,3,P3\nOTHER,1,P4\n").encode()
    inp = Input("stop_times.txt", len(raw), lambda: io.BytesIO(raw))
    assert trip_ends(inp, load_reader_settings(), frozenset({"T1", "T2", "T3"})) == {"T1": ("P2", "P1"),
                                                                                       "T2": ("P3", "P3")}
