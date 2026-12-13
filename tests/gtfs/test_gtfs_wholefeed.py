"""The facts about a feed as a whole (30.11.2026), with numbers counted by hand on a small invented feed."""

from dataclasses import replace

from genai_skopje.answering.config import load_run_settings
from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.wholefeed import whole_feed_facts

CFG = load_run_settings(None).answering
TEXTS = {
    "agency": "agency_id,agency_name,agency_timezone\nAG,Mini Transit,Europe/Berlin\n",
    "routes": "route_id,route_short_name,route_long_name,route_type\nRA,7,Seven,3\nRB,,Eight,3\nRC,9,Nine,0\n",
    "stops": "stop_id,stop_name,location_type,wheelchair_boarding\nS1,One,1,1\nS2,Two,0,\nS3,Three,0,2\nS4,Four,0,1\n",
    "trips": "route_id,service_id,trip_id,direction_id\nRA,WD,T1,0\nRA,WD,T2,1\nRB,WD,T3,\n",
    "calendar_dates": "service_id,date,exception_type\nWD,20260404,1\nWD,20260406,2\nWD,20260407,2\n",
    "pathways": "pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time,length\n"
                "W1,S2,S3,1,1,0,5\nW2,S3,S4,2,0,,0\nW3,S2,S4,1,1,30,\n",
}
FEED = Feed.from_csv_texts(TEXTS)


def values(facts) -> dict[str, object]:
    return {fact.name: fact.value for fact in facts}


def test_the_rows_of_the_small_tables_are_facts_with_their_row() -> None:
    facts = whole_feed_facts(FEED, "", CFG)

    found = values(facts)
    assert found["row 2 of routes"] == "route_id=RB; route_long_name=Eight; route_type=3"
    row = next(fact for fact in facts if fact.name == "row 2 of routes")
    assert [(ref.file, ref.row) for ref in row.refs] == [("routes", 2)]
    # A table over the limit gives no rows.
    short = values(whole_feed_facts(FEED, "", replace(CFG, gtfs_small_table_rows=3)))
    assert "row 1 of routes" in short and "row 1 of stops" not in short


def test_a_table_read_as_a_stream_gives_no_rows() -> None:
    feed = replace(FEED, counts={"routes": 5000})
    assert "row 1 of routes" not in values(whole_feed_facts(feed, "", CFG))


def test_the_records_are_divided_by_the_coded_values_the_overview_lacks() -> None:
    found = values(whole_feed_facts(FEED, "", CFG))

    assert found["stops with wheelchair_boarding 1"] == 2 and found["stops with wheelchair_boarding 2"] == 1
    assert found["stops with wheelchair_boarding 0"] == 1
    assert found["trips with direction_id 0"] == 1 and found["trips with direction_id 1"] == 1
    assert found["pathways with is_bidirectional 1"] == 2 and found["pathways with is_bidirectional 0"] == 1
    assert found["calendar_dates with exception_type 1"] == 1 and found["calendar_dates with exception_type 2"] == 2


def test_zero_and_empty_are_counted_apart_in_the_numeric_fields() -> None:
    found = values(whole_feed_facts(FEED, "", CFG))

    assert found["pathways with traversal_time 0"] == 1 and found["pathways with traversal_time empty"] == 1
    assert found["pathways with length 0"] == 1 and found["pathways with length empty"] == 1
    assert "pathways with stair_count 0" not in found


def test_the_keys_are_counted_and_what_the_feed_lacks_is_a_fact_of_its_own() -> None:
    facts = whole_feed_facts(FEED, "", CFG)
    found = values(facts)

    assert found["distinct route_id in routes"] == 3 and found["distinct service_id in calendar_dates"] == 1
    assert "fare_attributes" in found["GTFS files that are not in the feed"]
    assert "agency" not in found["GTFS files that are not in the feed"].split(", ")
    realtime = next(fact for fact in facts if fact.name.startswith("live data (GTFS Realtime)"))
    assert realtime.value == "none" and "reference" in realtime.note


def test_a_field_and_a_value_in_the_text_count_the_rows_in_every_file_that_has_the_field() -> None:
    written = values(whole_feed_facts(FEED, "How many rows have route_type=0 in the feed?", CFG))
    assert written["rows of routes with route_type 0"] == 1
    spoken = values(whole_feed_facts(FEED, "How many stops have wheelchair_boarding 1?", CFG))
    assert spoken["rows of stops with wheelchair_boarding 1"] == 2
    # A field that two files have: both are counted. An explicit pair with no row counts 0; a spoken one with no row
    # is left out.
    both = values(whole_feed_facts(FEED, "route_id=RA and pathway_mode 7", CFG))
    assert both["rows of routes with route_id RA"] == 1 and both["rows of trips with route_id RA"] == 2
    assert not any("pathway_mode 7" in name for name in both)
    zero = values(whole_feed_facts(FEED, "route_type=11", CFG))
    assert zero["rows of routes with route_type 11"] == 0


def test_a_very_long_word_is_searched_in_linear_time() -> None:
    import time
    started = time.perf_counter()
    whole_feed_facts(FEED, "a" * 50_000, CFG)
    assert time.perf_counter() - started < 1
