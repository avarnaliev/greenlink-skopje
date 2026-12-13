"""The facts that cross a route or a stop with a date (30.11.2026), with numbers counted by hand on a small invented
feed: two route_id with one route_short_name, a removed day, an added day, both directions, a time past 24:00."""

from dataclasses import replace
from datetime import date

from genai_skopje.answering.config import load_run_settings
from genai_skopje.gtfs.core import route_date_facts, stop_date_facts
from genai_skopje.gtfs.entities import extract_mentions
from genai_skopje.gtfs.facts import Feed, Mentions
from genai_skopje.gtfs.gather import gather_facts

CFG = load_run_settings(None).answering
TEXTS = {
    "routes": "route_id,route_short_name,route_long_name,route_type\n"
              "RA,7,Seven North,3\nRB,7,Seven South,3\nRC,9,Nine,3\n",
    "calendar": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                "WD,1,1,1,1,1,0,0,20260101,20261229\nWE,0,0,0,0,0,1,1,20260101,20261229\n",
    # 2026-04-04 is a Saturday (WD added), 2026-04-06 a Monday (WD removed), 2026-04-07 a Tuesday.
    "calendar_dates": "service_id,date,exception_type\nWD,20260404,1\nWD,20260406,2\n",
    "trips": "route_id,service_id,trip_id,direction_id\nRA,WD,T1,0\nRA,WD,T2,1\nRA,WE,T3,0\nRB,WD,T4,0\n"
             "RB,WD,T5,0\nRC,WD,T6,1\n",
    "stops": "stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station\n"
             "ST,Station,41.0,21.0,1,\nP1,Platform One,41.0,21.0,0,ST\nP2,Platform Two,41.1,21.1,0,\n",
    "stop_times": "trip_id,stop_sequence,stop_id,arrival_time,departure_time\n"
                  "T1,1,P1,08:00:00,08:05:00\nT1,2,P2,08:10:00,08:10:00\nT2,1,P1,25:10:00,25:10:00\n"
                  "T3,1,P1,07:00:00,07:00:00\nT4,1,P2,09:00:00,09:00:00\nT4,2,P1,09:30:00,09:31:00\n"
                  "T5,1,P2,10:00:00,10:00:00\nT6,1,P1,06:15:00,06:15:00\n",
}
FEED = Feed.from_csv_texts(TEXTS)
TUESDAY, MONDAY, SATURDAY = date(2026, 4, 7), date(2026, 4, 6), date(2026, 4, 4)


def values(facts) -> dict[str, object]:
    return {fact.name: fact.value for fact in facts}


def test_a_route_on_a_day_counts_its_active_trips_in_all_and_by_direction() -> None:
    found = values(route_date_facts(FEED, "RA", TUESDAY))

    assert found["trips of route RA active on 2026-04-07 after calendar_dates"] == 2
    assert found["trips of route RA active on 2026-04-07 after calendar_dates, direction_id 0"] == 1
    assert found["trips of route RA active on 2026-04-07 after calendar_dates, direction_id 1"] == 1


def test_routes_with_one_route_short_name_are_counted_together_and_name_their_route_ids() -> None:
    found = values(route_date_facts(FEED, "RA", TUESDAY))

    label = "all routes with route_short_name 7 (route_id RA, RB)"
    assert found[f"trips of {label} active on 2026-04-07 after calendar_dates"] == 4
    assert found[f"trips of {label} active on 2026-04-07 after calendar_dates, direction_id 0"] == 3
    assert found[f"trips of {label} active on 2026-04-07 after calendar_dates, direction_id 1"] == 1
    # The long names differ, so no group by them; a route of its own short name has no group at all.
    assert not any("route_long_name" in name for name in found)
    assert not any("all routes" in name for name in values(route_date_facts(FEED, "RC", TUESDAY)))


def test_a_removed_day_counts_no_trip_and_an_added_day_counts_the_other_services() -> None:
    removed = values(route_date_facts(FEED, "RA", MONDAY))
    assert removed["trips of route RA active on 2026-04-06 after calendar_dates"] == 0
    # The group has the very trips of the route (none): it is not repeated.
    assert not any("all routes" in name for name in removed)
    added = values(route_date_facts(FEED, "RA", SATURDAY))
    assert added["trips of route RA active on 2026-04-04 after calendar_dates"] == 3
    assert added["trips of route RA active on 2026-04-04 after calendar_dates, direction_id 0"] == 2


def test_the_same_long_name_groups_routes_too() -> None:
    feed = Feed.from_csv_texts(TEXTS | {"routes": TEXTS["routes"].replace("Seven South", "Seven North")})
    found = values(route_date_facts(feed, "RB", TUESDAY))

    assert found["trips of all routes with route_long_name Seven North (route_id RA, RB) active on 2026-04-07 "
                 "after calendar_dates"] == 4


def test_an_unknown_route_or_a_feed_without_trips_gives_nothing() -> None:
    assert route_date_facts(FEED, "NOPE", TUESDAY) == []
    assert route_date_facts(Feed.from_csv_texts({"routes": TEXTS["routes"]}), "RA", TUESDAY) == []


def test_a_station_on_a_day_counts_the_trips_that_stop_at_it_or_its_children() -> None:
    found = values(stop_date_facts(FEED, "ST", TUESDAY, 8))

    label = "trips active on 2026-04-07 after calendar_dates that stop at stop ST or its children"
    assert found[f"number of {label}"] == 4
    assert found[f"first time (departure_time, as in the feed) of the {label}"] == "06:15:00"
    assert found[f"last time (departure_time, as in the feed) of the {label}"] == "25:10:00"
    seven = "trips of route_short_name 7 active on 2026-04-07 after calendar_dates that stop at stop ST or its children"
    assert found[f"number of {seven}"] == 3
    assert found[f"first time (departure_time, as in the feed) of the {seven}"] == "08:05:00"
    assert found[f"last time (departure_time, as in the feed) of the {seven}"] == "25:10:00"
    nine = seven.replace("route_short_name 7", "route_short_name 9")
    assert found[f"number of {nine}"] == 1


def test_a_stop_without_children_and_the_limit_of_the_route_groups() -> None:
    found = values(stop_date_facts(FEED, "P2", TUESDAY, 1))

    assert found["number of trips active on 2026-04-07 after calendar_dates that stop at stop P2"] == 3
    # Every trip there is of route_short_name 7: that group would repeat the first facts.
    assert not any(name.startswith("number of trips of route_short_name") for name in found)
    one = values(stop_date_facts(FEED, "ST", TUESDAY, 1))
    assert [name for name in one if name.startswith("number of trips of route_short_name")] == [
        "number of trips of route_short_name 7 active on 2026-04-07 after calendar_dates that stop at stop ST or its "
        "children"]
    assert stop_date_facts(FEED, "P2", MONDAY, 8)[0].value == 0


def test_no_stop_fact_without_all_the_rows_of_the_stop() -> None:
    partial = replace(FEED, stats={"stop_times": {"stop_rows_complete": 0}})
    assert stop_date_facts(partial, "ST", TUESDAY, 8) == []
    assert stop_date_facts(replace(FEED, tables={k: v for k, v in FEED.tables.items() if k != "stop_times"}),
                           "ST", TUESDAY, 8) == []
    assert stop_date_facts(FEED, "NOPE", TUESDAY, 8) == []
    assert stop_date_facts(replace(FEED, stats={"stop_times": {"stop_rows_complete": 1}}), "ST", TUESDAY, 8)


def test_the_crossed_facts_come_before_the_general_ones_and_the_lists_of_services_are_short() -> None:
    found = Mentions(routes=("RA",), stops=("ST",), dates=(SATURDAY,))
    facts = gather_facts(FEED, found, replace(CFG, gtfs_date_list_limit=1))

    names = [fact.name for fact in facts]
    crossed = [i for i, name in enumerate(names) if name.startswith(("trips of route RA active", "number of trips active"))]
    general = names.index("weekday of 2026-04-04")
    assert crossed and max(crossed) < general
    assert values(facts)["services active on 2026-04-04 after calendar_dates"] == "WD (+1 more)"


def test_a_group_by_name_only_when_the_name_is_written_in_the_text() -> None:
    assert any("all routes" in fact.name for fact in route_date_facts(FEED, "RA", TUESDAY))
    assert any("all routes" in fact.name for fact in route_date_facts(FEED, "RA", TUESDAY, "line 7 on Tuesday"))
    assert not any("all routes" in fact.name for fact in route_date_facts(FEED, "RA", TUESDAY, "route RA on Tuesday"))


def test_what_the_question_names_comes_first_and_the_context_alone_last() -> None:
    feed = Feed.from_csv_texts(TEXTS | {"routes": TEXTS["routes"] + "RD,11,Eleven,3\n"})
    question = "How many trips of route RA run on 2026-04-07?"
    context = ("The extract has routes RA, RB, RC, RD and the days 2026-04-04, 2026-04-06, 2026-04-07, 2026-04-08, "
               "2026-04-09.")
    found = extract_mentions(feed, question, context, CFG)
    assert found.from_question == ("RA",) and found.question_dates == (TUESDAY,)
    assert len(found.routes) == 4 and len(found.dates) == 5

    names = [fact.name for fact in gather_facts(feed, found, CFG, f"{question}\n{context}")]
    # The ranking of the date of the Question first, then the crossed facts of the route and the date it names.
    assert names[0] == "active trips per route_short_name on 2026-04-07 after calendar_dates, most first"
    assert names[4] == "trips of route RA active on 2026-04-07 after calendar_dates"
    rank_late = names.index("active trips per route_short_name on 2026-04-09 after calendar_dates, most first")
    assert rank_late > names.index("trips of route RA active on 2026-04-07 after calendar_dates")
    def at(route: str, day: str) -> int:
        return names.index(f"trips of route {route} active on {day} after calendar_dates")

    weekday = names.index("weekday of 2026-04-07")
    # Both named by the Question first; one of them named by the Question next; the Context alone after the rest.
    assert at("RA", "2026-04-07") < min(at("RB", "2026-04-07"), at("RA", "2026-04-04")) < weekday
    assert max(at("RB", "2026-04-07"), at("RA", "2026-04-04"), at("RD", "2026-04-07")) < weekday
    assert at("RB", "2026-04-04") > weekday and at("RD", "2026-04-09") > weekday
    # No group by the shared short name 7: the text does not write it.
    assert not any("all routes" in name for name in names)
