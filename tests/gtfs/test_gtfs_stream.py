"""The big files of a feed read as streams (30.11.2026): a feed with many more rows than the limit of rows kept loads,
the counts are exact, only the rows a question needs are kept, and the feed of a question is chosen by its entities.
Invented feeds built in the test; no data of the challenge."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from answering.answerfixtures import run_settings
from genai_skopje.answering.config import load_run_settings
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question
from genai_skopje.gtfs.core import overview_facts
from genai_skopje.gtfs.facts import Feed, Mentions
from genai_skopje.gtfs.load import AMBIGUOUS_FEED, FEED_UNREADABLE, FeedError, add_stop_times, find_feed
from genai_skopje.gtfs.provider import GtfsProvider
from genai_skopje.gtfs.stream import StopTimeFilter, stop_time_filter
from gtfs.minifeed import TEXTS, loose_manifest, zip_manifest

READERS = load_reader_settings()
SETTINGS = load_run_settings(None)
FILLER = 5000
SHAPE_POINTS = 3000


def big_texts() -> dict[str, str]:
    """The mini feed with a stop_times of FILLER more rows (trips of no other file) and a shapes of many points."""
    filler = "".join(f"BG{n % 50},{n % 40 + 1},PC1,09:00:00,09:00:00\n" for n in range(FILLER))
    shapes = "shape_id,shape_pt_lat,shape_pt_lon,shape_pt_sequence\n" + "".join(
        f"SH{n % 3},41.0,21.0,{n}\n" for n in range(SHAPE_POINTS))
    return TEXTS | {"stop_times": TEXTS["stop_times"] + filler, "shapes": shapes}


def load(tmp_path: Path, manifest, text="How many trips run?", **limits):
    question = Question("q1", "c1", "transit", text, "", tuple(manifest))
    args = {"max_file_bytes": 500_000_000, "max_rows": 100} | limits
    return find_feed(question, manifest, tmp_path, READERS, SETTINGS.retrieval, [], **args)


@pytest.mark.parametrize("as_zip", [True, False])
def test_a_feed_with_more_rows_than_the_limit_is_read_with_exact_counts(tmp_path: Path, as_zip: bool) -> None:
    manifest = zip_manifest(tmp_path, texts=big_texts()) if as_zip else loose_manifest(tmp_path, big_texts())
    feed = load(tmp_path, manifest).feed

    assert feed.count("stop_times") == 4 + FILLER and feed.count("shapes") == SHAPE_POINTS
    assert feed.stats["shapes"] == {"points": SHAPE_POINTS, "distinct_shape_id": 3}
    assert feed.rows("stop_times") == () and feed.rows("shapes") == () and feed.has("shapes")
    facts = {fact.name: fact.value for fact in overview_facts(feed, 8)}
    assert facts["rows in stop_times"] == 4 + FILLER and facts["points in shapes"] == SHAPE_POINTS
    assert facts["distinct shape_id in shapes"] == 3


def test_the_rows_kept_of_stop_times_are_those_of_the_trips_with_their_row_numbers(tmp_path: Path) -> None:
    loaded = load(tmp_path, zip_manifest(tmp_path, texts=big_texts()))
    flt = StopTimeFilter(trips=frozenset({"TX1"}), extra_trips=frozenset({"TX2"}), limit=10)
    rows = add_stop_times(loaded, flt, tmp_path, READERS, max_file_bytes=1).feed.rows("stop_times")

    assert [(r["trip_id"], r["_row"]) for r in rows] == [("TX1", "1"), ("TX1", "2"), ("TX2", "3"), ("TX2", "4")]
    assert rows[1]["arrival_time"] == "25:10:00"
    assert loaded.feed.rows("stop_times") == (), "the cached feed stays without the rows of a question"


def test_rows_over_the_limit_are_left_out_not_the_question(tmp_path: Path) -> None:
    loaded = load(tmp_path, zip_manifest(tmp_path, texts=big_texts()))
    over = StopTimeFilter(trips=frozenset({"TX1"}), limit=1)
    assert add_stop_times(loaded, over, tmp_path, READERS, max_file_bytes=1).feed.rows("stop_times") == ()
    # The trips only a transfer names go first: the mentioned trip stays.
    some = StopTimeFilter(trips=frozenset({"TX1"}), extra_trips=frozenset({"TX2"}), limit=3)
    kept = add_stop_times(loaded, some, tmp_path, READERS, max_file_bytes=1).feed.rows("stop_times")
    assert {row["trip_id"] for row in kept} == {"TX1"}
    # The rows of stops: over the limit they are dropped and the stats say so.
    stops = StopTimeFilter(stops=frozenset({"PC1"}), limit=10)
    dropped = add_stop_times(loaded, stops, tmp_path, READERS, max_file_bytes=1).feed
    assert dropped.rows("stop_times") == () and dropped.stats["stop_times"]["stop_rows_complete"] == 0
    enough = StopTimeFilter(stops=frozenset({"PB1"}), limit=10)
    feed = add_stop_times(loaded, enough, tmp_path, READERS, max_file_bytes=1).feed
    assert len(feed.rows("stop_times")) == 2 and feed.stats["stop_times"]["stop_rows_complete"] == 1


def test_an_empty_filter_or_a_feed_without_stop_times_reads_nothing(tmp_path: Path) -> None:
    loaded = load(tmp_path, zip_manifest(tmp_path, texts=big_texts()))
    assert add_stop_times(loaded, StopTimeFilter(), tmp_path, READERS, max_file_bytes=1) is loaded
    bare = load(tmp_path, zip_manifest(tmp_path, "bare.zip", "SB",
                                       {k: v for k, v in TEXTS.items() if k != "stop_times"}))
    assert add_stop_times(bare, StopTimeFilter(trips=frozenset({"TX1"})), tmp_path, READERS,
                          max_file_bytes=1) is bare


def test_a_file_without_the_trip_column_gives_no_rows(tmp_path: Path) -> None:
    texts = TEXTS | {"stop_times": "stop_id,arrival_time\nPA1,08:00:00\n"}
    loaded = load(tmp_path, zip_manifest(tmp_path, texts=texts))
    flt = StopTimeFilter(trips=frozenset({"TX1"}), limit=5)
    assert add_stop_times(loaded, flt, tmp_path, READERS, max_file_bytes=1).feed.rows("stop_times") == ()


def test_the_filter_has_the_mentioned_trips_the_trips_of_their_transfers_and_the_stops() -> None:
    feed = Feed.from_csv_texts(TEXTS)
    by_trip = stop_time_filter(feed, Mentions(trips=("TX1",)), 40, 100)
    assert by_trip.trips == {"TX1"} and by_trip.extra_trips == {"TX2"} and by_trip.stops == frozenset()
    by_stop = stop_time_filter(feed, Mentions(stops=("SB",)), 40, 100)
    assert by_stop.trips == frozenset() and by_stop.extra_trips == {"TX1", "TX2"} and by_stop.stops == {"SB", "EB1", "PB1"}
    quiet = stop_time_filter(feed, Mentions(stops=("SC",)), 40, 100)
    assert quiet.stops == {"SC", "PC1"} and quiet.trips == frozenset() and quiet.extra_trips == frozenset()
    dated = stop_time_filter(feed, Mentions(trips=("TX1",), stops=("SC",), dates=(date(2026, 4, 4),)), 40, 100)
    assert "PC1" in dated.stops and dated.trips == {"TX1"}
    assert stop_time_filter(feed, Mentions(), 40, 100).is_empty()


def test_the_provider_gives_the_facts_of_a_mentioned_trip_of_a_big_feed(tmp_path: Path) -> None:
    manifest = zip_manifest(tmp_path, texts=big_texts())
    question = Question("q1", "c1", "transit", "When does trip TX1 first leave, and how many rows has stop_times?", "",
                        tuple(manifest))
    settings = run_settings("http://127.0.0.1:9", family_gtfs=True, gtfs_pick=False, gtfs_max_rows=100)
    found = GtfsProvider().recognize(question, manifest, tmp_path, [], settings)

    names = {fact.name: fact.value for fact in found.facts(None)}
    assert names["trip TX1 first departure time (departure_time, as in the feed)"] == "23:50:00"
    assert names["rows in stop_times"] == 4 + FILLER


def _other_texts() -> dict[str, str]:
    return TEXTS | {"routes": "route_id,agency_id,route_short_name,route_long_name,route_type\nRY,AG,Y9,Ring,3\n",
                    "trips": "route_id,service_id,trip_id,trip_headsign\nRY,WD,TY1,Ring\n",
                    "stops": TEXTS["stops"].replace("Alder", "Elm")}


def test_with_two_feeds_of_one_period_the_one_that_holds_the_entities_is_chosen(tmp_path: Path) -> None:
    manifest = zip_manifest(tmp_path) | zip_manifest(tmp_path, "second.zip", "SY", _other_texts())
    args = {"max_file_bytes": 500_000_000, "max_rows": 1000}
    cfg = SETTINGS.answering

    def ask(text: str, **more):
        question = Question("q1", "c1", "transit", text, "", tuple(manifest))
        return find_feed(question, manifest, tmp_path, READERS, SETTINGS.retrieval, [], **args, **more)

    assert ask("How many trips does route Y9 run?", mention_cfg=cfg).name == "second.zip"
    assert ask("Where is Elm Hall?", mention_cfg=cfg).name == "second.zip"
    # No entity in either feed, or one both have: still ambiguous; and without the settings the old rule holds.
    for text in ("How many trips run?", "Where is Birch Square?"):
        with pytest.raises(FeedError) as error:
            ask(text, mention_cfg=cfg)
        assert error.value.code == AMBIGUOUS_FEED
    with pytest.raises(FeedError):
        ask("How many trips does route Y9 run?")


def test_a_one_word_station_name_that_only_one_of_two_feeds_has_chooses_that_feed(tmp_path: Path) -> None:
    first = TEXTS | {"stops": TEXTS["stops"].replace("Alder Hall", "Zephyr")}
    second = TEXTS | {"stops": TEXTS["stops"].replace("Alder Hall", "Quillon")}
    manifest = zip_manifest(tmp_path, "first.zip", "SX", first) | zip_manifest(tmp_path, "second.zip", "SY", second)
    args = {"max_file_bytes": 500_000_000, "max_rows": 1000}
    question = Question("q1", "c1", "transit", "Where is Quillon?", "", tuple(manifest))
    loaded = find_feed(question, manifest, tmp_path, READERS, SETTINGS.retrieval, [], **args,
                       mention_cfg=SETTINGS.answering)
    assert loaded.name == "second.zip"


def test_a_feed_is_named_without_its_suffix_or_the_prefix_before_two_underscores(tmp_path: Path) -> None:
    manifest = zip_manifest(tmp_path) | zip_manifest(tmp_path, "pre__second.zip", "SY", _other_texts())
    for text in ("Use second.", "Use pre__second.zip please."):
        question = Question("q1", "c1", "transit", text, "", tuple(manifest))
        assert find_feed(question, manifest, tmp_path, READERS, SETTINGS.retrieval, [], max_file_bytes=10**6,
                         max_rows=1000).name == "pre__second.zip"


def test_a_zip_member_is_opened_as_a_stream_not_read_whole(tmp_path: Path) -> None:
    tiny = replace(READERS, max_zip_memory_bytes=100)
    manifest = zip_manifest(tmp_path, texts=big_texts())
    question = Question("q1", "c1", "transit", "x", "", tuple(manifest))
    loaded = find_feed(question, manifest, tmp_path, tiny, SETTINGS.retrieval, [], max_file_bytes=10**9, max_rows=100)
    assert loaded.feed.count("stop_times") == 4 + FILLER


def test_a_damaged_stop_times_member_is_unreadable(tmp_path: Path) -> None:
    texts = TEXTS | {"stop_times": "trip_id,stop_id\nTX1,\x00\n"}
    with pytest.raises(FeedError) as error:
        load(tmp_path, zip_manifest(tmp_path, texts=texts))
    assert error.value.code == FEED_UNREADABLE


def test_two_feeds_of_one_range_are_told_apart_by_the_trips_that_run_on_the_date(tmp_path: Path) -> None:
    # The first feed removes 2026-04-06 (its only service) by calendar_dates; the second does not.
    manifest = zip_manifest(tmp_path) | zip_manifest(tmp_path, "second.zip", "SY",
                                                     TEXTS | {"calendar_dates": "service_id,date,exception_type\n"})
    question = Question("q1", "c1", "transit", "How many trips run on 2026-04-06?", "", tuple(manifest))
    args = {"max_file_bytes": 10**6, "max_rows": 1000}
    for more in ({}, {"mention_cfg": SETTINGS.answering}):
        chosen = find_feed(question, manifest, tmp_path, READERS, SETTINGS.retrieval, [date(2026, 4, 6)], **args, **more)
        assert chosen.name == "second.zip"
    # A date both feeds run on stays ambiguous.
    with pytest.raises(FeedError) as error:
        find_feed(question, manifest, tmp_path, READERS, SETTINGS.retrieval, [date(2026, 4, 7)], **args)
    assert error.value.code == AMBIGUOUS_FEED


def _idle_line_texts() -> dict[str, str]:
    """A feed with the same line X1, which has no trip on any day, and another line that runs on the weekdays."""
    return TEXTS | {"routes": "route_id,agency_id,route_short_name,route_long_name,route_type\n"
                              "RX,AG,X1,Crosstown,3\nRZ,AG,Z1,Elsewhere,3\n",
                    "trips": "route_id,service_id,trip_id,trip_headsign\nRX,OFF,TW1,North\nRZ,WD,TW2,East\n"}


def test_the_feed_where_the_named_line_runs_on_the_date_is_chosen_over_one_where_it_is_idle(tmp_path: Path) -> None:
    manifest = zip_manifest(tmp_path) | zip_manifest(tmp_path, "second.zip", "SY", _idle_line_texts())
    args = {"max_file_bytes": 500_000_000, "max_rows": 1000}
    day = [date(2026, 4, 7)]

    def ask(text: str, manifest=manifest):
        question = Question("q1", "c1", "transit", text, "", tuple(manifest))
        return find_feed(question, manifest, tmp_path, READERS, SETTINGS.retrieval, day, **args,
                         mention_cfg=SETTINGS.answering)

    assert ask("How many trips does route X1 run on 2026-04-07?").name == "mini_feed.zip"


def test_two_feeds_where_the_named_line_runs_or_where_it_is_idle_in_both_stay_ambiguous(tmp_path: Path) -> None:
    args = {"max_file_bytes": 500_000_000, "max_rows": 1000}
    for texts in (TEXTS, _idle_line_texts()):
        manifest = zip_manifest(tmp_path, "first.zip", "SX", texts) | zip_manifest(tmp_path, "second.zip", "SY", texts)
        question = Question("q1", "c1", "transit", "How many trips does route X1 run on 2026-04-07?", "",
                            tuple(manifest))
        with pytest.raises(FeedError) as error:
            find_feed(question, manifest, tmp_path, READERS, SETTINGS.retrieval, [date(2026, 4, 7)], **args,
                      mention_cfg=SETTINGS.answering)
        assert error.value.code == AMBIGUOUS_FEED
