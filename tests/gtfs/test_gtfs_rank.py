"""The routes ranked against each other on a date (30.11.2026), with numbers counted by hand on a small invented feed:
one route_short_name over two route_id, a tie for the fewest, a route with no trip on the day and a route without a
short name."""

from dataclasses import replace
from datetime import date

from genai_skopje.answering.config import load_run_settings
from genai_skopje.gtfs.core import route_rank_facts
from genai_skopje.gtfs.facts import Feed, Mentions
from genai_skopje.gtfs.gather import gather_facts

CFG = load_run_settings(None).answering
TEXTS = {
    "routes": "route_id,route_short_name,route_long_name,route_type\n"
              "RA,U1,One North,3\nRB,U1,One South,3\nRC,U2,Two,3\nRD,U3,Three,3\nRE,U4,Four,3\nRF,,Nameless,3\n",
    "calendar": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                "WD,1,1,1,1,1,0,0,20260101,20261229\nWE,0,0,0,0,0,1,1,20260101,20261229\n",
    "calendar_dates": "service_id,date,exception_type\nWD,20260406,2\n",
    "trips": "route_id,service_id,trip_id\nRA,WD,A1\nRA,WD,A2\nRA,WD,A3\nRA,WE,A4\nRB,WD,B1\nRB,WD,B2\n"
             "RC,WD,C1\nRD,WE,D1\nRE,WD,E1\nRF,WD,F1\n",
}
FEED = Feed.from_csv_texts(TEXTS)
TUESDAY, SATURDAY = date(2026, 4, 7), date(2026, 4, 11)
MOST = "active trips per route_short_name on {} after calendar_dates, most first"
FEWEST = "fewest trips on {} by route_short_name after calendar_dates (among routes with at least one trip)"


def values(facts) -> dict[str, object]:
    return {fact.name: fact.value for fact in facts}


def test_the_routes_are_ranked_by_short_name_with_the_routes_of_one_name_together() -> None:
    found = values(route_rank_facts(FEED, TUESDAY, 40))
    # U1 = A1, A2, A3 + B1, B2 = 5; U2 = C1; U4 = E1; the route without a short name is not ranked; U3 runs on weekends.
    assert found[MOST.format("2026-04-07")] == "U1 5, U2 1, U4 1"
    assert found["most trips on 2026-04-07 by route_short_name after calendar_dates"] == "U1 (5)"
    assert found[FEWEST.format("2026-04-07")] == "U2 (1), U4 (1)"
    assert found["route_short_name with no active trips on 2026-04-07 after calendar_dates"] == "U3"


def test_a_tie_for_the_most_names_all_and_the_routes_with_no_trip_are_not_the_fewest() -> None:
    found = values(route_rank_facts(FEED, SATURDAY, 40))
    # Saturday: U1 = A4 (1), U3 = D1 (1); U2 and U4 run none.
    assert found[MOST.format("2026-04-11")] == "U1 1, U3 1"
    assert found["most trips on 2026-04-11 by route_short_name after calendar_dates"] == "U1 (1), U3 (1)"
    assert found["route_short_name with no active trips on 2026-04-11 after calendar_dates"] == "U2, U4"
    assert found[FEWEST.format("2026-04-11")] == "U1 (1), U3 (1)"


def test_numbers_are_ordered_as_numbers_and_a_day_with_no_trip_has_no_ranking() -> None:
    texts = TEXTS | {"routes": "route_id,route_short_name\nRA,10\nRB,9\n",
                     "trips": "route_id,service_id,trip_id\nRA,WD,A1\nRB,WD,B1\n"}
    found = values(route_rank_facts(Feed.from_csv_texts(texts), TUESDAY, 40))
    assert found[MOST.format("2026-04-07")] == "9 1, 10 1"
    assert route_rank_facts(FEED, date(2027, 6, 1), 40) == []


def test_the_limit_of_names_and_a_feed_without_routes_or_trips() -> None:
    assert route_rank_facts(FEED, TUESDAY, 3) == [] and route_rank_facts(FEED, TUESDAY, 4) != []
    assert route_rank_facts(Feed.from_csv_texts({"routes": TEXTS["routes"]}), TUESDAY, 40) == []
    assert route_rank_facts(Feed.from_csv_texts({"trips": TEXTS["trips"]}), TUESDAY, 40) == []
    no_names = Feed.from_csv_texts(TEXTS | {"routes": "route_id,route_short_name\nRA,\n"})
    assert route_rank_facts(no_names, TUESDAY, 40) == []


def test_the_ranking_of_the_dates_of_the_question_comes_first_in_the_sheet() -> None:
    found = Mentions(dates=(SATURDAY, TUESDAY), question_dates=(TUESDAY,))
    names = [fact.name for fact in gather_facts(FEED, found, CFG)]
    assert names[0] == MOST.format("2026-04-07")
    assert MOST.format("2026-04-11") in names[1:]
    off = [fact.name for fact in gather_facts(FEED, found, replace(CFG, gtfs_rank_max_routes=0))]
    assert not any(name.startswith("active trips per route_short_name") for name in off)
