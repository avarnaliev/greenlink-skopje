"""Recognising and reading the feed of a question (30.11.2026): a zip, separate .txt sources, nothing, two feeds, the
exact text of the values, and the limits. Invented sources; no data of the challenge."""

import io
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question
from genai_skopje.gtfs.load import (AMBIGUOUS_FEED, FEED_TOO_LARGE, FEED_UNREADABLE, NO_FEED, FeedError,
                                    add_stop_times, find_feed, period_of)
from genai_skopje.gtfs.stream import StopTimeFilter
from gtfs.minifeed import NAME, TEXTS, loose_manifest, write_source, zip_bytes, zip_manifest

READERS = load_reader_settings()
RETRIEVAL = load_run_settings(None).retrieval
LIMITS = {"max_file_bytes": 10_000_000, "max_rows": 100_000}


def question(manifest, text="How many trips run?", context="") -> Question:
    return Question("q1", "c1", "transit", text, context, tuple(manifest))


def find(tmp_path: Path, manifest, text="How many trips run?", context="", dates=(), **limits):
    return find_feed(question(manifest, text, context), manifest, tmp_path, READERS, RETRIEVAL, list(dates),
                     **(LIMITS | limits))


def test_a_zip_with_gtfs_members_is_a_feed_and_its_values_are_the_exact_text(tmp_path: Path) -> None:
    manifest = zip_manifest(tmp_path)
    loaded = find(tmp_path, manifest)

    stops = {row["stop_id"]: row for row in loaded.feed.rows("stops")}
    assert stops["SA"]["stop_code"] == "0042" and stops["EA1"]["stop_code"] == ""
    # stop_times is a stream: its rows come with the filter of the mentions (phase two), its count at once.
    assert loaded.feed.count("stop_times") == 4 and loaded.feed.rows("stop_times") == ()
    both = add_stop_times(loaded, StopTimeFilter(trips=frozenset({"TX1"}), limit=10), tmp_path, READERS,
                          max_file_bytes=LIMITS["max_file_bytes"])
    times = {(row["trip_id"], row["stop_sequence"]): row for row in both.feed.rows("stop_times")}
    assert times[("TX1", "2")]["arrival_time"] == "25:10:00" and times[("TX1", "1")]["arrival_time"] == ""
    assert loaded.feed.rows("transfers")[0]["min_transfer_time"] == ""
    assert loaded.feed.rows("stops")[0]["_row"] == "1" and loaded.feed.rows("stops")[-1]["_row"] == "9"
    assert loaded.files["stops"] == (manifest["SZ"], "stops.txt")


def test_separate_gtfs_files_as_sources_are_one_feed(tmp_path: Path) -> None:
    manifest = loose_manifest(tmp_path)
    loaded = find(tmp_path, manifest)

    assert loaded.feed.has("stops") and loaded.feed.has("trips") and len(loaded.feed.rows("stops")) == 9
    source, member = loaded.files["stops"]
    assert source.original_file == "stops.txt" and member == ""


def test_a_guide_is_not_part_of_the_feed(tmp_path: Path) -> None:
    # Only stops.txt and a guide: one GTFS file is not a feed.
    manifest = {"SG": write_source(tmp_path, "SG", "FeedGuide.txt", b"Stops are listed here.\n"),
                "SS": write_source(tmp_path, "SS", "stops.txt", TEXTS["stops"].encode())}
    with pytest.raises(FeedError) as error:
        find(tmp_path, manifest)
    assert error.value.code == NO_FEED


def test_no_gtfs_file_is_no_feed(tmp_path: Path) -> None:
    manifest = {"ST": write_source(tmp_path, "ST", "notes.txt", b"just words\n"),
                "SP": write_source(tmp_path, "SP", "permits.csv", b"permit,zone\nP1,1\n")}
    with pytest.raises(FeedError) as error:
        find(tmp_path, manifest)
    assert error.value.code == NO_FEED


def test_a_zip_without_core_files_is_no_feed(tmp_path: Path) -> None:
    manifest = zip_manifest(tmp_path, texts={"agency": TEXTS["agency"], "routes": TEXTS["routes"]})
    with pytest.raises(FeedError) as error:
        find(tmp_path, manifest)
    assert error.value.code == NO_FEED


def test_a_damaged_zip_is_no_feed_and_a_damaged_member_is_unreadable(tmp_path: Path) -> None:
    broken = {"SB": write_source(tmp_path, "SB", "bad.zip", b"not a zip")}
    with pytest.raises(FeedError) as error:
        find(tmp_path, broken)
    assert error.value.code == NO_FEED
    odd = {"SO": write_source(tmp_path, "SO", "odd.zip", zip_bytes({"stops": "a,b\n\x00,1\n", "trips": TEXTS["trips"]}))}
    with pytest.raises(FeedError) as error:
        find(tmp_path, odd)
    assert error.value.code == FEED_UNREADABLE


def _two_feeds(tmp_path: Path, second_range=("20270101", "20271231")) -> dict:
    later = TEXTS["calendar"].replace("20260101", second_range[0]).replace("20261229", second_range[1])
    return zip_manifest(tmp_path) | zip_manifest(tmp_path, "other_feed.zip", "SY", TEXTS | {"calendar": later,
                                                                                               "calendar_dates": "service_id,date,exception_type\n"})


def test_with_two_feeds_the_one_named_in_the_question_is_chosen(tmp_path: Path) -> None:
    manifest = _two_feeds(tmp_path)
    loaded = find(tmp_path, manifest, "How many routes are in other_feed.zip?")
    assert loaded.name == "other_feed.zip"
    loaded = find(tmp_path, manifest, "Using the data", "The file mini_feed.zip is the one.")
    assert loaded.name == NAME


def test_with_two_feeds_the_dates_choose_one_and_no_clue_is_ambiguous(tmp_path: Path) -> None:
    manifest = _two_feeds(tmp_path)
    assert find(tmp_path, manifest, dates=[date(2027, 5, 5)]).name == "other_feed.zip"
    assert find(tmp_path, manifest, dates=[date(2026, 5, 5)]).name == NAME
    for days in ([], [date(2030, 1, 1)]):
        with pytest.raises(FeedError) as error:
            find(tmp_path, manifest, dates=days)
        assert error.value.code == AMBIGUOUS_FEED


def test_a_feed_over_the_row_limit_or_the_file_limit_is_too_large(tmp_path: Path) -> None:
    with pytest.raises(FeedError) as error:
        find(tmp_path, zip_manifest(tmp_path), max_rows=5)
    assert error.value.code == FEED_TOO_LARGE
    with pytest.raises(FeedError) as error:
        find(tmp_path, loose_manifest(tmp_path), max_file_bytes=50)
    assert error.value.code == FEED_TOO_LARGE


def test_a_feed_in_a_folder_of_its_zip_is_read(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        for stem, text in TEXTS.items():
            package.writestr(f"inner/{stem}.txt", text)
    manifest = {"SD": write_source(tmp_path, "SD", "nested.zip", buffer.getvalue())}
    assert find(tmp_path, manifest).files["stops"][1] == "inner/stops.txt"


def test_the_period_is_the_calendar_range_and_the_added_dates(tmp_path: Path) -> None:
    period = period_of(find(tmp_path, zip_manifest(tmp_path)).feed)
    assert period is not None and period.covers(date(2026, 6, 1)) and not period.covers(date(2027, 1, 1))
    assert period.covers(date(2026, 4, 4))
    assert period_of(replace(find(tmp_path, zip_manifest(tmp_path)).feed, tables={})) is None
