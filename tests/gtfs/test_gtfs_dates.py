"""The facts of a part with several dates or entities (30.11.2026): the main fact of every combination first and the
combinations in turn, so that the limit keeps the main facts of each; no fact of a route_id with no trips when its
name has some; the difference and the percentage of two counts, worked by hand. On an invented feed."""

from dataclasses import replace

from genai_skopje.gtfs.facts import Feed
from gtfs.minifeed import TEXTS
from gtfs.test_gtfs_menu import STOPS, ask

# 2026-12-07 is a Monday (three trips by the weekday service), 2026-12-12 a Saturday (one trip by the weekend one).
CALENDAR = ("service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WD,1,1,1,1,1,0,0,20260101,20261229\nWE,0,0,0,0,0,1,1,20260101,20261229\n")
TRIPS = ("route_id,service_id,trip_id,trip_headsign,direction_id\nRX,WD,TX1,North,0\nRX,WD,TX2,South,1\n"
         "RX,WD,TX3,North,0\nRX,WE,TW1,North,0\nRZ,WD,TZ1,East,0\n")
ROUTES = ("route_id,agency_id,route_short_name,route_long_name,route_type\nRX,AG,X1,Crosstown,3\n"
          "RY,AG,X1,Crosstown,3\nRZ,AG,Z9,Eastside,3\n")
STOP_TIMES = ("trip_id,stop_sequence,stop_id,arrival_time,departure_time\nTX1,1,PA1,07:00:00,07:00:00\n"
              "TX1,2,PB1,07:10:00,07:10:00\nTX2,1,PB1,08:00:00,08:00:00\nTX2,2,PC1,08:30:00,08:30:00\n"
              "TX3,1,PA1,09:00:00,09:00:00\nTX3,2,PB1,09:10:00,09:10:00\nTW1,1,PA1,10:00:00,10:00:00\n"
              "TW1,2,PB1,10:10:00,10:10:00\nTZ1,1,PC1,11:00:00,11:00:00\nTZ1,2,PB1,11:20:00,11:20:00\n")
_BASE = Feed.from_csv_texts({**TEXTS, "stops": STOPS, "trips": TRIPS, "routes": ROUTES, "calendar": CALENDAR,
                             "calendar_dates": "service_id,date,exception_type\n", "stop_times": STOP_TIMES})
FEED = replace(_BASE, stats={"stop_times": {"stop_rows_complete": 1, "ends_complete": 1}},
               ends={"TX1": ("PA1", "PB1"), "TX2": ("PB1", "PC1"), "TX3": ("PA1", "PB1"), "TW1": ("PA1", "PB1"),
                     "TZ1": ("PC1", "PB1")})


def run(kind: str, part: str, limit: int = 12) -> list[str]:
    return ask(kind, part, feed=FEED, limit=limit)


def test_the_main_fact_of_each_date_comes_first_so_the_limit_keeps_both() -> None:
    got = run("route_on_date", "How many trips does route X1 run on 2026-12-07 and on 2026-12-12?", limit=4)
    assert "2026-12-07" in got[0] and ": 3 " in got[0]
    assert "2026-12-12" in got[1] and ": 1 " in got[1]
    got = run("date_service", "What runs on 2026-12-07 and on 2026-12-12?", limit=4)
    assert sum("2026-12-07" in text for text in got) >= 2 and sum("2026-12-12" in text for text in got) >= 2
    assert got[0].startswith("On 2026-12-07 (Monday): after the exceptions 4 trips")
    assert got[1].startswith("On 2026-12-12 (Saturday): after the exceptions 1 trip ")
    assert got[2].startswith("Trips on 2026-12-07: 4; on 2026-12-12: 1; difference")
    assert got[3].startswith("Active trips per route_short_name on 2026-12-07")


def test_a_stop_gives_its_count_then_the_starts_then_the_ends_then_the_first_and_last_time() -> None:
    got = run("stop_on_date", "How many trips stop at Birch Main Platform on 2026-12-07?")
    heads = [text.split(":")[0] for text in got[:5]]
    assert heads[0].startswith("Number of trips active on 2026-12-07") and "that stop at" in heads[0]
    assert " start at " in heads[1] and " end at " in heads[2]
    assert heads[3].startswith("First time") and heads[4].startswith("Last time")


def test_two_stops_and_two_dates_take_turns() -> None:
    got = run("stop_on_date", "Trips at Birch Main Platform and Alder Main Platform on 2026-12-07 and 2026-12-12.", limit=4)
    assert [("PB1" in text, "PA1" in text) for text in got] == [(True, False), (True, False), (False, True),
                                                                (False, True)]
    assert ["2026-12-07" in text for text in got] == [True, False, True, False]


def test_a_route_id_with_no_trips_is_left_out_when_its_name_has_some() -> None:
    got = run("route_on_date", "How many trips does route X1 run on 2026-12-07?")
    assert got[0].startswith("Trips of all routes with route_short_name X1 (route_id RX, RY) active on 2026-12-07")
    assert ": 3 " in got[0]
    assert all("route RY active" not in text for text in got)
    assert not any("difference" in text for text in got)


def test_a_route_id_with_no_trips_and_no_group_is_kept() -> None:
    got = run("route_on_date", "How many trips does route RZ run on 2026-12-12?")
    assert got[0] == "Trips of route RZ active on 2026-12-12 after calendar_dates: 0 ((flags + added) - removed)."


def test_a_kind_without_the_entity_it_needs_gives_nothing() -> None:
    assert run("trip_times", "When does the first trip arrive on 2026-12-07 at Birch Main Platform?") == []
    assert run("trip_times", "When does it arrive?") == []


# ---------------------------------------------------------------- the difference and the percentage

def test_two_dates_of_a_line_give_the_difference_second_minus_first_and_the_percent_of_the_first() -> None:
    got = run("route_on_date", "Trips of route X1 on 2026-12-12 and on 2026-12-07?")
    assert ("Trips of line X1 on 2026-12-12: 1; on 2026-12-07: 3; difference (2026-12-07 minus 2026-12-12): 2 trips "
            "(200.00 % of 1).") in got


def test_x_compared_to_y_is_x_minus_y_and_the_percent_of_y() -> None:
    got = run("route_on_date", "Trips of route X1 on 2026-12-12 compared to 2026-12-07?")
    assert ("Trips of line X1 on 2026-12-12: 1; on 2026-12-07: 3; difference (2026-12-12 minus 2026-12-07): -2 trips "
            "(-66.67 % of 3).") in got


def test_the_difference_is_in_the_first_few_facts_and_the_decimals_follow_the_context() -> None:
    got = ask("route_on_date", "Trips of route X1 on 2026-12-12 compared to 2026-12-07?", feed=FEED, limit=3,
              context="Round to 3 decimals.")
    assert any("difference" in text and "(-66.667 % of 3)" in text for text in got)


def test_two_dates_of_a_station_and_of_all_the_trips_give_a_difference() -> None:
    got = run("stop_on_date", "Trips at Birch Main Platform on 2026-12-07 and on 2026-12-12?")
    assert ("Trips at stop PB1 on 2026-12-07: 4; on 2026-12-12: 1; difference (2026-12-12 minus 2026-12-07): -3 trips "
            "(-75.00 % of 4).") in got
    got = run("date_service", "What runs on 2026-12-07 and on 2026-12-12?")
    assert ("Trips on 2026-12-07: 4; on 2026-12-12: 1; difference (2026-12-12 minus 2026-12-07): -3 trips "
            "(-75.00 % of 4).") in got


def test_two_stations_or_two_lines_of_one_date_give_a_difference() -> None:
    got = run("stop_on_date", "Trips at Birch Main Platform and Alder Main Platform on 2026-12-07?")
    assert ("Trips at stop PB1 on 2026-12-07: 4; at stop PA1: 2; difference (stop PA1 minus stop PB1): -2 trips "
            "(-50.00 % of 4).") in got
    got = run("route_on_date", "Trips of route RX and route RZ on 2026-12-07?")
    assert ("Trips of line X1 on 2026-12-07: 3; of line Z9: 1; difference (line Z9 minus line X1): -2 trips "
            "(-66.67 % of 3).") in got


def test_a_difference_from_nothing_has_no_percent_and_one_date_has_no_difference() -> None:
    got = run("route_on_date", "Trips of route RZ on 2026-12-12 and on 2026-12-07?")
    assert any("difference (2026-12-07 minus 2026-12-12): 1 trip (no percentage: the base is 0)." in t for t in got)
    assert not any("difference" in text for text in run("route_on_date", "Trips of route X1 on 2026-12-07?"))
