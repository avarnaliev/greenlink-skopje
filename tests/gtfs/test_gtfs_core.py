"""Tests of the GTFS core facts on a small invented feed (family F01). Expected values are worked out by hand."""

from datetime import date

import pytest

from genai_skopje.gtfs import core
from genai_skopje.gtfs.core import (
    date_facts, exception_dates, location_facts, overview_facts, services_on, transfer_facts, trip_facts,
)
from genai_skopje.gtfs.facts import Fact, Feed

TEXTS = {
    "agency": "agency_id,agency_name,agency_url,agency_timezone,agency_fare_url\n"
              "A1,Agency One,http://a.example,Europe/Berlin,http://a.example/fares\n",
    "routes": "route_id,agency_id,route_short_name,route_long_name,route_type\n"
              "R1,A1,1,First line,3\nR2,A1,2,Second line,0\n",
    "calendar": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                "WK,1,1,1,1,1,0,0,20260101,20261229\nWE,0,0,0,0,0,1,1,20260101,20261229\n",
    # 2026-03-29 is a Sunday: WK added. 2026-04-04 is a Saturday: WE removed.
    "calendar_dates": "service_id,date,exception_type\nWK,20260329,1\nWE,20260404,2\n",
    "trips": "route_id,service_id,trip_id,direction_id,trip_headsign,bikes_allowed,wheelchair_accessible\n"
             "R1,WK,T1,0,North,1,1\nR1,WE,T2,1,South,2,\nR2,WE,T3,,Late,,2\n",
    "stops": "stop_id,stop_name,location_type,parent_station,level_id,wheelchair_boarding,platform_code\n"
             "ST,Central,1,,,1,\n"
             "S2,Platform A,0,ST,L1,,A\n"
             "S3,Platform B,0,ST,L2,2,B\n"
             "E1,Entrance,2,ST,L1,0,\n"
             "S1,Lone stop,,,,,\n"
             "ST2,Other station,1,,,2,\n"
             "C2,Child two,0,ST2,,,\n"
             "C3,Child three,0,ST2,,1,\n"
             "C4,Child four,0,ST2,,0,\n",
    "levels": "level_id,level_index,level_name\nL1,0,Street\nL2,-1,Underground\n",
    "stop_times": "trip_id,stop_sequence,stop_id,arrival_time,departure_time\n"
                  "T1,1,S1,08:00:00,08:00:00\nT1,2,S2,08:10:00,08:11:00\nT1,3,S3,08:20:00,\n"
                  "T2,1,S2,08:15:00,08:15:00\nT2,2,S1,08:25:00,\n"
                  "T3,10,S3,25:30:00,\nT3,1,S1,,23:50:00\nT3,2,S2,24:30:00,24:31:00\n",
    "transfers": "from_stop_id,to_stop_id,from_trip_id,to_trip_id,transfer_type,min_transfer_time\n"
                 "S2,S2,T1,T2,4,\nS1,S3,,,2,120\nC2,C3,,,0,60\n",
    "shapes": "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\nh1,1,1,1\nh1,1,2,2\nh1,1,3,3\nh2,2,1,1\nh2,2,2,2\n",
    "pathways": "pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time\n"
                "P1,S2,E1,1,1,0\nP2,S2,S3,4,0,\nP3,S3,E1,2,1,30\n",
}
FEED = Feed.from_csv_texts(TEXTS)


def by_name(facts: list[Fact], name: str) -> Fact:
    found = [f for f in facts if f.name == name]
    assert len(found) == 1, (name, [f.name for f in facts])
    return found[0]


def values(facts: list[Fact], text: str) -> list:
    return [f.value for f in facts if text in f.name]


def berlin_or_skip():
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo("Europe/Berlin")
    except Exception:
        pytest.skip("no time zone database")


# ------------------------------------------------------------------ overview

def test_overview_counts_and_missing_files():
    facts = overview_facts(FEED, 10)
    assert by_name(facts, "rows in stops").value == 9
    assert by_name(facts, "rows in stop_times").value == 8
    # 30 standard files, 11 present (agency, routes, calendar, calendar_dates, trips, stops, levels, stop_times,
    # transfers, shapes, pathways) -> 19 missing
    missing = by_name(facts, "standard GTFS files missing from the feed")
    names = missing.value.split(", ")
    assert missing.note == "19 files" and len(names) == 19 and "fare_products" in names and "stops" not in names
    assert by_name(facts, "the feed has fare tables").value is False


def test_overview_no_fare_fact_when_a_fare_file_exists():
    feed = Feed.from_csv_texts({**TEXTS, "fare_attributes": "fare_id,price\nF,1\n"})
    assert not [f for f in overview_facts(feed, 5) if f.name == "the feed has fare tables"]


def test_overview_agency_calendar_routes_stops():
    facts = overview_facts(FEED, 10)
    assert by_name(facts, "agency A1 agency_timezone").value == "Europe/Berlin"
    assert by_name(facts, "agency A1 agency_fare_url").value == "http://a.example/fares"
    assert by_name(facts, "earliest calendar start_date").value == "2026-01-01"
    assert by_name(facts, "latest calendar end_date").value == "2026-12-29"
    assert by_name(facts, "service WE runs on weekdays").value == "Saturday, Sunday"
    assert by_name(facts, "service WK date range").value == "2026-01-01 to 2026-12-29"
    assert by_name(facts, "routes with route_type 3").note == "bus"
    assert by_name(facts, "route R2").value == "short=2; long=Second line; route_type=0"
    # empty location_type counts as 0: ST, ST2 -> 1; E1 -> 2; S2, S3, S1, C2, C3, C4 -> 0 (6)
    assert by_name(facts, "stops with location_type 0").value == 6
    assert by_name(facts, "stops with location_type 1").value == 2
    assert by_name(facts, "stops with location_type 2").value == 1


def test_overview_route_list_is_cut_by_limit():
    facts = overview_facts(FEED, 1)
    assert not [f for f in facts if f.name.startswith("route R")]
    assert by_name(facts, "routes with route_type 0").value == 1


def test_overview_shapes_trips_pathways_transfers():
    facts = overview_facts(FEED, 10)
    assert by_name(facts, "points in shapes").value == 5
    assert by_name(facts, "distinct shape_id in shapes").value == 2
    assert by_name(facts, "distinct trip_id in trips").value == 3
    # bikes_allowed: T1 1, T2 2, T3 empty
    assert by_name(facts, "trips with bikes_allowed empty").value == 1
    assert by_name(facts, "trips with bikes_allowed 1").note == "at least one bicycle allowed"
    assert by_name(facts, "trips with wheelchair_accessible empty").value == 1
    assert by_name(facts, "pathways with pathway_mode 4").note == "escalator"
    assert by_name(facts, "pathways with is_bidirectional 1").value == 2
    assert by_name(facts, "pathways with traversal_time 0").value == 1
    assert by_name(facts, "pathways with traversal_time empty").value == 1
    # transfer_type: row 1 -> 4, row 2 -> 2, row 3 -> 0
    assert by_name(facts, "transfers with transfer_type 0").value == 1
    assert by_name(facts, "transfers with transfer_type 4").note.startswith("in-seat")
    assert by_name(facts, "transfers with min_transfer_time empty").value == 1


def test_overview_empty_feed_and_missing_columns():
    facts = overview_facts(Feed({}), 5)
    assert by_name(facts, "standard GTFS files missing from the feed").note == "30 files"
    assert by_name(facts, "the feed has fare tables").value is False
    bare = Feed.from_csv_texts({"stops": "stop_id\nA\n", "trips": "trip_id\nT\n", "pathways": "pathway_id\nP\n",
                                "transfers": "from_stop_id\nA\n", "calendar": "service_id\nX\n"})
    names = [f.name for f in overview_facts(bare, 5)]
    assert "distinct trip_id in trips" in names
    assert not [n for n in names if "location_type" in n or "bikes_allowed" in n or "traversal" in n]


# ------------------------------------------------------------------ dates

def test_services_on_flags_added_removed():
    sunday = services_on(FEED, date(2026, 3, 29))
    assert sunday.by_flags == {"WE"} and sunday.added == {"WK"} and sunday.removed == frozenset()
    assert sunday.active == {"WE", "WK"}
    saturday = services_on(FEED, date(2026, 4, 4))
    assert saturday.by_flags == {"WE"} and saturday.removed == {"WE"} and saturday.active == frozenset()
    assert services_on(FEED, date(2025, 12, 31)).active == frozenset()
    assert services_on(Feed({}), date(2026, 1, 1)).active == frozenset()


def test_date_formats_and_damaged_rows():
    feed = Feed.from_csv_texts({
        "calendar": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                    "A,1,1,1,1,1,1,1,2026-01-01,2026-01-31\nB,1,1,1,1,1,1,1,garbage,20261229\n",
        "calendar_dates": "service_id,date,exception_type\nA,2026-02-02,1\nA,bad,1\nA,20260203,\n"})
    assert services_on(feed, date(2026, 1, 15)).active == {"A"}
    assert services_on(feed, date(2026, 2, 2)).added == {"A"}
    assert exception_dates(feed) == [date(2026, 2, 2), date(2026, 2, 3)]


def test_exception_dates_sorted_distinct():
    assert exception_dates(FEED) == [date(2026, 3, 29), date(2026, 4, 4)]
    assert exception_dates(Feed({})) == []


def test_date_facts_sunday_with_exceptions():
    facts = date_facts(FEED, date(2026, 3, 29), 10)
    assert by_name(facts, "weekday of 2026-03-29").value == "Sunday"
    assert by_name(facts, "services active on 2026-03-29 by the calendar flags only").value == "WE"
    assert by_name(facts, "services added on 2026-03-29 by calendar_dates (exception_type 1)").value == "WK"
    assert by_name(facts, "services removed on 2026-03-29 by calendar_dates (exception_type 2)").value == "none"
    assert by_name(facts, "services active on 2026-03-29 after calendar_dates").value == "WE, WK"
    # WE has T2, T3; WK has T1
    assert by_name(facts, "trips active on 2026-03-29 by the calendar flags only").value == 2
    assert by_name(facts, "trips active on 2026-03-29 after calendar_dates").value == 3
    assert by_name(facts, "trips of service WK active on 2026-03-29 after calendar_dates").value == 1
    assert by_name(facts, "trips of service WE active on 2026-03-29 after calendar_dates").value == 2
    # active trips T1 (1,1), T2 (2,empty), T3 (empty,2)
    assert by_name(facts, "trips active on 2026-03-29 after calendar_dates with bikes_allowed empty").value == 1
    assert by_name(facts, "trips active on 2026-03-29 after calendar_dates with wheelchair_accessible 2").value == 1


def test_date_facts_removed_day_and_limit():
    facts = date_facts(FEED, date(2026, 4, 4), 10)
    assert by_name(facts, "trips active on 2026-04-04 by the calendar flags only").value == 2
    assert by_name(facts, "trips active on 2026-04-04 after calendar_dates").value == 0
    limited = date_facts(FEED, date(2026, 3, 29), 1)
    assert by_name(limited, "services active on 2026-03-29 after calendar_dates").value == "WE (+1 more)"
    assert len([f for f in limited if f.name.startswith("trips of service")]) == 1


def test_date_facts_empty_feed():
    facts = date_facts(Feed({}), date(2026, 1, 1), 5)
    assert [f.name for f in facts] == ["weekday of 2026-01-01"]


# ------------------------------------------------------------------ trips

def test_trip_fields_and_activity():
    facts = trip_facts(FEED, "T2", [date(2026, 3, 29), date(2026, 3, 30)], [], 10)
    assert by_name(facts, "trip T2 route_id").value == "R1"
    assert by_name(facts, "trip T2 direction_id").note == "opposite direction (e.g. inbound)"
    assert by_name(facts, "trip T2 bikes_allowed").note == "no bicycles allowed"
    wheel = by_name(facts, "trip T2 wheelchair_accessible")
    assert wheel.value == "empty" and wheel.note.startswith("empty")
    assert by_name(facts, "trip T2 active on 2026-03-29 after calendar_dates").value is True
    # 2026-03-30 is a Monday: WE is not active
    assert by_name(facts, "trip T2 active on 2026-03-30 after calendar_dates").value is False
    assert trip_facts(FEED, "NOPE", [], [], 5) == []
    assert trip_facts(Feed({}), "T2", [], [], 5) == []


def test_trip_times_sorted_numerically_and_duration():
    facts = trip_facts(FEED, "T3", [], [], 10)
    # stop_sequence 1, 2, 10 (numeric): first departure 23:50:00, last arrival 25:30:00
    first = by_name(facts, "trip T3 first departure time (departure_time, as in the feed)")
    last = by_name(facts, "trip T3 last arrival time (arrival_time, as in the feed)")
    assert first.value == "23:50:00" and first.note == ""
    assert last.value == "25:30:00" and last.note == "1 day(s) after the service day"
    # 25:30:00 - 23:50:00 = 91800 - 85800 = 6000
    assert by_name(facts, "trip T3 duration from first departure to last arrival").value == 6000
    assert not [f for f in facts if f.unit == "datetime"]


def test_trip_first_time_falls_back_to_arrival():
    feed = Feed.from_csv_texts({**TEXTS, "stop_times": "trip_id,stop_sequence,stop_id,arrival_time,departure_time\n"
                                                    "T1,1,S1,07:00:00,\nT1,2,S2,,07:30:00\n"})
    facts = trip_facts(feed, "T1", [], [], 5)
    assert by_name(facts, "trip T1 first departure time (arrival_time, as in the feed)").value == "07:00:00"
    assert by_name(facts, "trip T1 last arrival time (departure_time, as in the feed)").value == "07:30:00"
    assert by_name(facts, "trip T1 duration from first departure to last arrival").value == 1800


def test_trip_local_and_utc_on_dst_start_day():
    berlin_or_skip()
    facts = trip_facts(FEED, "T3", [date(2026, 3, 29)], [], 10)
    # 2026-03-29: clocks go 02:00 -> 03:00 at 01:00 UTC. Noon is 12:00 CEST = 10:00 UTC; minus 12 h = 22:00 UTC on
    # the 28th (23:00 CET). 23:50:00 -> 22:00 + 23:50 = 21:50 UTC on the 29th = 23:50 CEST.
    # 25:30:00 -> 22:00 + 25:30 = 23:30 UTC on the 29th = 01:30 CEST on the 30th.
    day = "for service day 2026-03-29"
    assert by_name(facts, f"trip T3 first departure {day}, local time in Europe/Berlin").value == "2026-03-29 23:50:00"
    assert by_name(facts, f"trip T3 first departure {day}, UTC").value == "2026-03-29T21:50:00Z"
    assert by_name(facts, f"trip T3 last arrival {day}, local time in Europe/Berlin").value == "2026-03-30 01:30:00"
    assert by_name(facts, f"trip T3 last arrival {day}, UTC").value == "2026-03-29T23:30:00Z"
    assert by_name(facts, f"trip T3 last arrival {day}, UTC").unit == "datetime"


def test_local_and_utc_is_elapsed_time_since_noon_minus_12h():
    berlin_or_skip()
    from zoneinfo import ZoneInfo
    zone = ZoneInfo("Europe/Berlin")
    # 00:00:00 on the DST start day is 22:00 UTC on the 28th = 23:00 CET on the 28th
    assert core._local_and_utc(date(2026, 3, 29), 0, zone) == ("2026-03-28 23:00:00", "2026-03-28T22:00:00Z")
    # 02:30:00 is 00:30 UTC = 01:30 CET (before the change at 01:00 UTC)
    assert core._local_and_utc(date(2026, 3, 29), 9000, zone) == ("2026-03-29 01:30:00", "2026-03-29T00:30:00Z")
    # an ordinary winter day: noon 11:00 UTC, start 23:00 UTC on the day before; 24:30 -> 23:30 UTC = 00:30 +1 day
    assert core._local_and_utc(date(2026, 1, 15), 88200, zone) == ("2026-01-16 00:30:00", "2026-01-15T23:30:00Z")


def test_trip_without_loadable_zone_skips_utc_without_failing():
    for zone in ("Nowhere/Invalid_Zone", ""):
        texts = {**TEXTS, "agency": f"agency_id,agency_name,agency_timezone\nA1,One,{zone}\n"}
        facts = trip_facts(Feed.from_csv_texts(texts), "T3", [date(2026, 3, 29)], [], 10)
        assert not [f for f in facts if f.unit == "datetime"]
        assert by_name(facts, "trip T3 duration from first departure to last arrival").value == 6000


def test_trip_zone_by_agency_of_route():
    texts = {**TEXTS, "agency": "agency_id,agency_name,agency_timezone\nA1,One,UTC\nA2,Two,Europe/Berlin\n"}
    # route R2 belongs to A1 (UTC): the service day starts at 00:00 UTC, so 23:50:00 stays on the same day
    facts = trip_facts(Feed.from_csv_texts(texts), "T3", [date(2026, 3, 29)], [], 10)
    day = "for service day 2026-03-29"
    assert by_name(facts, f"trip T3 first departure {day}, UTC").value == "2026-03-29T23:50:00Z"
    assert by_name(facts, f"trip T3 first departure {day}, local time in UTC").value == "2026-03-29 23:50:00"
    # without agency_id on the route and two different zones there is no single zone: no local or UTC facts
    no_id = {**texts, "routes": "route_id,route_type\nR1,3\nR2,0\n"}
    assert not [f for f in trip_facts(Feed.from_csv_texts(no_id), "T3", [date(2026, 3, 29)], [], 10)
                if f.unit == "datetime"]


def test_trip_damaged_times_are_left_out():
    feed = Feed.from_csv_texts({**TEXTS, "stop_times": "trip_id,stop_sequence,stop_id,arrival_time,departure_time\n"
                                                    "T1,1,S1,,xx:yy\nT1,x,S2,08:00:00,08:00:00\nT1,3,S3,08:20:00,\n"})
    facts = trip_facts(feed, "T1", [date(2026, 3, 30)], [], 5)
    assert not [f for f in facts if "first departure" in f.name or "duration" in f.name]
    assert by_name(facts, "trip T1 last arrival time (arrival_time, as in the feed)").value == "08:20:00"


def test_trip_stop_visits_with_parent_and_repeats():
    facts = trip_facts(FEED, "T1", [], ["ST", "S1"], 10)
    # ST is the parent of S2, which T1 visits second
    # and S3 (also a child) third, so both visits are listed with their stop_sequence
    where = "trip T1 at stop ST (stop_times stop S2), stop_sequence 2"
    assert by_name(facts, f"{where}: stop_sequence").value == 2
    assert by_name(facts, f"{where}: position in the trip").value == 2
    assert by_name(facts, f"{where}: arrival_time").value == "08:10:00"
    assert by_name(facts, f"{where}: departure_time").value == "08:11:00"
    assert by_name(facts, "trip T1 at stop ST (stop_times stop S3), stop_sequence 3: position in the trip").value == 3
    assert by_name(facts, "trip T1 at stop S1: position in the trip").value == 1
    loop = Feed.from_csv_texts({"trips": "trip_id,service_id\nL,X\n", "stop_times":
                                "trip_id,stop_sequence,stop_id,arrival_time,departure_time\n"
                                "L,1,A,01:00:00,01:00:00\nL,2,B,01:10:00,01:10:00\nL,3,A,01:20:00,01:20:00\n"})
    visits = trip_facts(loop, "L", [], ["A"], 10)
    assert values(visits, "stop_sequence 1: position") == [1] and values(visits, "stop_sequence 3: position") == [3]
    assert len([f for f in trip_facts(loop, "L", [], ["A"], 1) if "position" in f.name]) == 1


# ------------------------------------------------------------------ transfers

def test_transfer_rows_by_stop_and_parent():
    facts = transfer_facts(FEED, ["S2"], [], 10)
    assert by_name(facts, "transfer (row 1: from_stop_id=S2; to_stop_id=S2; from_trip_id=T1; to_trip_id=T2) "
                          "transfer_type").value == 4
    name = "transfer (row 1: from_stop_id=S2; to_stop_id=S2; from_trip_id=T1; to_trip_id=T2)"
    assert by_name(facts, f"{name} transfer_type").note.startswith("in-seat transfer")
    minimum = by_name(facts, f"{name} min_transfer_time")
    assert minimum.value is None and minimum.note == "not given (empty), not zero"
    # via the parent: ST matches S2 (a child); the row of S1 -> S3 matches S3 only through ST as well
    parent = transfer_facts(FEED, ["ST"], [], 10)
    assert len([f for f in parent if f.name.endswith(" fields")]) == 2


def test_transfer_scheduled_gap():
    facts = transfer_facts(FEED, [], ["T1", "T2"], 20)
    # row 1: T2 departs S2 at 08:15:00, T1 arrives S2 at 08:10:00 -> 300 s
    row_gap = [f for f in facts if "scheduled gap (departure of T2 at S2" in f.name]
    assert [f.value for f in row_gap] == [300]
    # pair (T1, T2): S1: T2 at S1 has no departure, uses arrival 08:25:00; T1 arrives 08:00:00 -> 1500 s;
    # S2: 300 s. pair (T2, T1): S1: T1 departs 08:00:00 - T2 arrives 08:25:00 = -1500; S2: 08:11:00 - 08:15:00 = -240
    assert by_name(facts, "scheduled gap at stop S1 (departure of T2 minus arrival of T1)").value == 1500
    assert by_name(facts, "scheduled gap at stop S2 (departure of T2 minus arrival of T1)").value == 300
    negative = by_name(facts, "scheduled gap at stop S1 (departure of T1 minus arrival of T2)")
    assert negative.value == -1500 and negative.note.startswith("negative")
    assert by_name(facts, "scheduled gap at stop S2 (departure of T1 minus arrival of T2)").value == -240


def test_transfer_limit_and_empty_inputs():
    assert len([f for f in transfer_facts(FEED, ["S2", "S1", "C2"], [], 1) if f.name.endswith(" fields")]) == 1
    assert transfer_facts(Feed({}), ["S2"], ["T1"], 5) == []
    assert transfer_facts(FEED, [], [], 5) == []


def test_transfer_damaged_min_time_is_raw():
    feed = Feed.from_csv_texts({"transfers": "from_stop_id,to_stop_id,transfer_type,min_transfer_time\nA,B,2,abc\n"})
    facts = transfer_facts(feed, ["A"], [], 5)
    assert [f.value for f in facts if f.name.endswith("min_transfer_time")] == ["abc"]


# ------------------------------------------------------------------ locations

def test_location_inheritance_of_wheelchair():
    child = location_facts(FEED, "S2", 10)
    assert by_name(child, "stop S2 wheelchair_boarding as given").value is None
    effective = by_name(child, "stop S2 wheelchair_boarding effective")
    assert effective.value == 1 and effective.note.endswith("from parent")
    assert by_name(location_facts(FEED, "S3", 10), "stop S3 wheelchair_boarding effective").note.endswith("from own")
    entrance = by_name(location_facts(FEED, "E1", 10), "stop E1 wheelchair_boarding effective")
    assert entrance.value == 1 and entrance.note.endswith("from parent")
    lone = by_name(location_facts(FEED, "S1", 10), "stop S1 wheelchair_boarding effective")
    assert lone.value == 0 and lone.note == "no information; from own"
    # parent 2: empty child -> 2 (parent), 0 child -> 2 (parent), 1 child -> 1 (own); parent itself keeps 2
    assert by_name(location_facts(FEED, "C2", 10), "stop C2 wheelchair_boarding effective").value == 2
    assert by_name(location_facts(FEED, "C4", 10), "stop C4 wheelchair_boarding effective").value == 2
    own = by_name(location_facts(FEED, "C3", 10), "stop C3 wheelchair_boarding effective")
    assert own.value == 1 and own.note.endswith("from own")
    assert by_name(location_facts(FEED, "ST2", 10), "stop ST2 wheelchair_boarding effective").value == 2


def test_location_parent_without_information_gives_no_information():
    feed = Feed.from_csv_texts({"stops": "stop_id,parent_station,wheelchair_boarding\nP,,\nK,P,\n"})
    facts = location_facts(feed, "K", 5)
    assert by_name(facts, "stop K wheelchair_boarding effective").value == 0
    assert by_name(facts, "stop K wheelchair_boarding effective").note.endswith("from own")


def test_location_basic_fields_type_and_level():
    facts = location_facts(FEED, "S2", 10)
    assert by_name(facts, "stop S2 stop_name").value == "Platform A"
    assert by_name(facts, "stop S2 parent_station").value == "ST"
    assert by_name(facts, "stop S2 platform_code").value == "A"
    assert by_name(facts, "stop S2 level").value == "level_id L1, level_index 0, level_name Street"
    assert by_name(facts, "stop S2 location_type").note == "stop or platform"
    lone = by_name(location_facts(FEED, "S1", 10), "stop S1 location_type")
    assert lone.value is None and lone.note == "stop or platform (empty = 0)"
    assert by_name(location_facts(FEED, "S3", 10), "stop S3 level").value == "level_id L2, level_index -1, " \
                                                                            "level_name Underground"


def test_location_children_of_the_station():
    # through a child: the children of its parent ST: S2, S3 (type 0) and E1 (type 2)
    facts = location_facts(FEED, "S3", 2)
    assert by_name(facts, "children of ST with location_type 0").value == 2
    assert by_name(facts, "children of ST with location_type 2").value == 1
    listed = [f for f in facts if f.name.startswith("child ")]
    assert [f.name for f in listed] == ["child S2 of ST", "child S3 of ST"]
    assert listed[0].value == ("stop_name=Platform A; location_type=0; wheelchair_boarding raw=empty; "
                               "effective=1 from parent; level_id L1, level_index 0, level_name Street")
    # the station itself
    own = location_facts(FEED, "ST", 10)
    assert len([f for f in own if f.name.startswith("child ")]) == 3
    assert not [f for f in location_facts(FEED, "S1", 10) if f.name.startswith("child")]


def test_location_missing_stop_empty_feed_missing_columns():
    assert location_facts(FEED, "NOPE", 5) == []
    assert location_facts(Feed({}), "S1", 5) == []
    thin = Feed.from_csv_texts({"stops": "stop_id\nA\n"})
    assert location_facts(thin, "A", 5) == []
    damaged = Feed.from_csv_texts({"stops": "stop_id,wheelchair_boarding\nA,zzz\n"})
    names = [f.name for f in location_facts(damaged, "A", 5)]
    assert names == ["stop A wheelchair_boarding as given"]
