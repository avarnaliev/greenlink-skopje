"""Package E4 (29.11.2026): among several GTFS feeds, the one whose period covers the question's dates is listed first
and the other feeds by name only; with no date, no covering feed or more than one, the ranking of package A stays.
Invented feeds and questions; the model is the fake server."""

import hashlib
import io
import json
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.question_values import question_dates
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.dataset import Question, Source
from genai_skopje.model.server import ModelServer
from genai_skopje.config import load_reader_settings
from genai_skopje.sql.feeds import FeedPeriod, feed_for_dates, feed_period
from genai_skopje.sql.store import SqlStore
from genai_skopje.tools.config import load_tool_settings
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

HEADER = "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"


def _feed(start: str | None, end: str = "", extra: str = "") -> bytes:
    """A GTFS zip with one route; a calendar from `start` to `end` unless `start` is None, and calendar_dates with
    `extra` as an added date."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("routes.txt", "route_id,route_short_name\nR1,1\n")
        zf.writestr("trips.txt", "trip_id,route_id,service_id\nT1,R1,WK\n")
        zf.writestr("stop_times.txt", "trip_id,stop_id\nT1,S1\n")
        if start is not None:
            zf.writestr("calendar.txt", f"{HEADER}WK,1,1,1,1,1,1,1,{start},{end}\n")
        if extra:
            zf.writestr("calendar_dates.txt", f"service_id,date,exception_type\nWK,{extra},1\n")
    return buf.getvalue()


def _write(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    full = data_dir / "sources" / name
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def _period(tmp_path: Path, raw: bytes) -> FeedPeriod | None:
    source = _write(tmp_path / "data", "feed.zip", raw, "SF")
    with SqlStore(tmp_path / "data", load_reader_settings(), load_tool_settings(), None) as store:
        return feed_period(store.materialize(source))


# The dates of the question.

def test_question_dates_read_iso_month_names_and_unambiguous_day_first() -> None:
    assert question_dates("Trips on 2025-11-01, on 3 November 2025 and on 25/12/2025?") == {
        date(2025, 11, 1), date(2025, 11, 3), date(2025, 12, 25)}


def test_an_ambiguous_date_gives_both_readings_unless_the_context_states_the_order() -> None:
    assert question_dates("Trips on 01/11/2025?") == {date(2025, 11, 1), date(2025, 1, 11)}
    assert question_dates("Trips on 01/11/2025?", "Dates are dd/mm/yyyy.") == {date(2025, 11, 1)}


def test_a_question_without_a_date_or_with_an_invalid_one_has_no_dates() -> None:
    assert question_dates("How many trips are there?") == frozenset()
    assert question_dates("Trips on 31/02/2025 or 2025-02-30?") == frozenset()


def test_the_dates_of_the_context_count_with_the_same_rules() -> None:
    # Review 1, finding 1 (decision of 29.11.2026): the Context's dates count too, both readings unless it states
    # the order.
    assert question_dates("How many trips ran that day?", "The survey day was 1 November 2025.") == {
        date(2025, 11, 1)}
    assert question_dates("How many trips ran that day?", "Survey: 2025-11-01; also 01/11/2025.") == {
        date(2025, 11, 1), date(2025, 1, 11)}
    assert question_dates("How many trips?", "Dates are dd/mm/yyyy. Survey day 01/11/2025.") == {date(2025, 11, 1)}


# The period of a feed.

def test_the_period_is_the_calendar_range_plus_the_calendar_dates(tmp_path: Path) -> None:
    period = _period(tmp_path, _feed("20251029", "20251104", extra="20251225"))

    assert period == FeedPeriod(date(2025, 10, 29), date(2025, 11, 4), frozenset({date(2025, 12, 25)}))
    assert period.covers(date(2025, 10, 29)) and period.covers(date(2025, 11, 4))
    assert not period.covers(date(2025, 10, 28)) and not period.covers(date(2025, 11, 5))
    assert period.covers(date(2025, 12, 25))


def test_a_feed_with_only_calendar_dates_covers_just_those_dates(tmp_path: Path) -> None:
    period = _period(tmp_path, _feed(None, extra="2025-11-01"))

    assert period == FeedPeriod(None, None, frozenset({date(2025, 11, 1)}))
    assert not period.covers(date(2025, 11, 2))


def test_a_feed_without_calendar_is_not_counted(tmp_path: Path) -> None:
    assert _period(tmp_path, _feed(None)) is None


@pytest.mark.parametrize("start, end", [("soon", "20251104"), ("20251029", "20251399"), ("20251029", "")])
def test_a_damaged_calendar_is_not_counted(tmp_path: Path, start: str, end: str) -> None:
    assert _period(tmp_path, _feed(start, end)) is None


def test_a_calendar_without_its_date_columns_is_not_counted(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("calendar.txt", "service_id,monday\nWK,1\n")
        zf.writestr("trips.txt", "trip_id,service_id\nT1,WK\n")
    assert _period(tmp_path, buf.getvalue()) is None


def test_a_feed_whose_database_is_gone_is_not_counted(tmp_path: Path) -> None:
    source = _write(tmp_path / "data", "feed.zip", _feed("20251029", "20251104"), "SF")
    with SqlStore(tmp_path / "data", load_reader_settings(), load_tool_settings(), None) as store:
        mat = store.materialize(source)
    assert feed_period(replace(mat, db_path=tmp_path / "missing" / "gone.sqlite")) is None
    assert feed_period(replace(mat, db_path=None)) is None


def _zip(members: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)
    return buf.getvalue()


def test_a_removed_day_of_calendar_dates_does_not_cover(tmp_path: Path) -> None:
    # Review 1, finding 3: only exception_type 1 (a service added) puts a date in the period.
    raw = _zip({"trips.txt": "trip_id,service_id\nT1,WK\n",
                "calendar_dates.txt": "service_id,date,exception_type\nWK,20251101,1\nWK,20251102,2\n"})
    period = _period(tmp_path, raw)

    assert period == FeedPeriod(None, None, frozenset({date(2025, 11, 1)}))
    assert not period.covers(date(2025, 11, 2))


def test_calendar_dates_without_exception_type_are_not_counted(tmp_path: Path) -> None:
    raw = _zip({"trips.txt": "trip_id,service_id\nT1,WK\n", "calendar_dates.txt": "service_id,date\nWK,20251101\n"})
    assert _period(tmp_path, raw) is None


CALENDAR = f"{HEADER}WK,1,1,1,1,1,1,1,20251029,20251104\n"
CALENDAR_DATES = "service_id,date,exception_type\nWK,20251225,1\n"


@pytest.mark.parametrize("name, text", [("calendar.txt", CALENDAR), ("calendar_dates.txt", CALENDAR_DATES)])
def test_a_lone_calendar_file_is_no_feed(tmp_path: Path, name: str, text: str) -> None:
    # Review 1, finding 2: a calendar given as a source of its own is no feed for the choice.
    source = _write(tmp_path / "data", name, text.encode(), "SC")
    with SqlStore(tmp_path / "data", load_reader_settings(), load_tool_settings(), None) as store:
        assert feed_period(store.materialize(source)) is None


def test_a_zip_with_only_a_calendar_is_no_feed(tmp_path: Path) -> None:
    assert _period(tmp_path, _zip({"calendar.txt": CALENDAR})) is None


# The choice of the feed.

OCT = FeedPeriod(date(2025, 10, 29), date(2025, 11, 4), frozenset())
NOV = FeedPeriod(date(2025, 11, 5), date(2025, 11, 30), frozenset())
WIDE = FeedPeriod(date(2025, 10, 1), date(2025, 12, 31), frozenset())


def test_the_one_feed_that_covers_every_date_is_chosen() -> None:
    assert feed_for_dates({date(2025, 11, 1)}, {"NOV": NOV, "OCT": OCT}) == "OCT"
    assert feed_for_dates({date(2025, 11, 1), date(2025, 11, 3)}, {"NOV": NOV, "OCT": OCT}) == "OCT"


@pytest.mark.parametrize("days, periods", [
    ({date(2025, 9, 1)}, {"NOV": NOV, "OCT": OCT}),                       # in no feed
    ({date(2025, 11, 1)}, {"OCT": OCT, "WIDE": WIDE}),                    # in two feeds: no guess
    ({date(2025, 11, 1), date(2025, 11, 10)}, {"NOV": NOV, "OCT": OCT}),  # the dates in different feeds
    ({date(2025, 11, 1)}, {"OCT": OCT}),                                  # one feed only
    (set(), {"NOV": NOV, "OCT": OCT}),                                    # no date
])
def test_no_feed_is_chosen_without_exactly_one_covering_feed(days: set[date], periods: dict) -> None:
    assert feed_for_dates(days, periods) is None


# The SQL route.

OTHER = {"S_PM": ("permits.csv", b"permit,zone\nP1,1\nP2,2\n")}


def _listing(tmp_path: Path, fake: FakeServer, text: str, feeds: dict[str, tuple[str, bytes]],
             context: str = "", **answering: object) -> tuple[list[str], str]:
    """The lines of the source listing and the schema of the first SQL prompt of a question over `feeds` and a
    permits table."""
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    manifest = {sid: _write(data_dir, name, raw, sid) for sid, (name, raw) in {**OTHER, **feeds}.items()}
    ready(fake, chat(json.dumps({"action": "sql", "query": "SELECT COUNT(*) AS n FROM permits"})),
          chat(json.dumps({"action": "answer", "text": "There are 2 permits."})))
    settings = run_settings(fake.url, agent=True, sql_agent=True, sql_think=False, **answering)
    inputs = RunInputs(data_dir, tmp_path / "cache", manifest, settings, load_prompts(), "a" * 40, "gpu", "p")
    question = Question("q1", "c1", "transit", text, context, tuple(manifest))
    out = io.StringIO()
    code = run_questions([question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                         out_dir / "predictions.json", out, sleep=lambda _s: None)
    assert code == 0, out.getvalue()
    prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    listing = prompt.split("All sources of this question:\n", 1)[1].split("\n\n", 1)[0].splitlines()
    return listing, prompt.split("SQL schema and sample rows:\n", 1)[1]


FEEDS = {"S_A": ("feed_a.zip", _feed("20251105", "20251130")), "S_B": ("feed_b.zip", _feed("20251029", "20251104"))}


def test_the_feed_that_covers_the_date_is_listed_first_and_the_other_feed_by_name_only(
    tmp_path: Path, fake: FakeServer,
) -> None:
    listing, schema = _listing(tmp_path, fake, "How many trips ran on 1 November 2025?", FEEDS)

    assert listing[0].startswith("S3: feed_b.zip") and listing[0].endswith(" — named in the question")
    assert "Table s3_routes [S3: feed_b.zip" in schema and "Table s2_" not in schema
    other = schema.split("Other tables:\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert sorted(line for line in other if line.startswith("- s2_")) == [
        "- s2_calendar (1 rows)", "- s2_routes (1 rows)", "- s2_stop_times (1 rows)", "- s2_trips (1 rows)"]


def test_loose_gtfs_files_keep_the_ranking_of_package_a(tmp_path: Path, fake: FakeServer) -> None:
    # Review 1, finding 2: calendar.txt and calendar_dates.txt as sources of their own are not two feeds.
    loose = {"S_C": ("calendar.txt", CALENDAR.encode()), "S_D": ("calendar_dates.txt", CALENDAR_DATES.encode())}
    listing, _ = _listing(tmp_path, fake, "How many trips ran on 1 November 2025?", loose)

    assert [line[:2] for line in listing] == ["S1", "S2", "S3"] and "named in the question" not in "\n".join(listing)


def test_a_date_in_the_context_chooses_the_feed(tmp_path: Path, fake: FakeServer) -> None:
    # Review 1, finding 1 (decision of 29.11.2026).
    listing, _ = _listing(tmp_path, fake, "How many trips ran on the survey day?", FEEDS,
                          context="The survey day was 1 November 2025.")

    assert listing[0].startswith("S3: feed_b.zip") and listing[0].endswith(" — named in the question")


def test_a_date_in_no_feed_keeps_the_ranking_of_package_a(tmp_path: Path, fake: FakeServer) -> None:
    listing, _ = _listing(tmp_path, fake, "How many trips ran on 1 September 2025?", FEEDS)

    assert [line[:2] for line in listing] == ["S1", "S2", "S3"] and "named in the question" not in "\n".join(listing)


def test_guard_with_the_setting_off_the_ranking_is_that_of_package_a(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with sql_gtfs_feed_by_date = false the listing is that of exp/build1 (95fd83a).
    listing, _ = _listing(tmp_path, fake, "How many trips ran on 1 November 2025?", FEEDS,
                          sql_gtfs_feed_by_date=False)

    assert [line[:2] for line in listing] == ["S1", "S2", "S3"] and "named in the question" not in "\n".join(listing)
