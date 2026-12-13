"""The audit notes of the SQL agent (family F02 as a help, 1.12.2026): short plain sentences about the date grid, the
agreement of tables, identities, indexes and the unit of a row, built from the tables of a SQL session. The fixture
is tests/tables/fixtures.py; every expected line is the hand-computed fact of that module."""

import hashlib
import re
from contextlib import contextmanager
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.store import SqlStore
from genai_skopje.tables import sqlnotes
from genai_skopje.tables.base import TableLimits, Tables
from genai_skopje.tables.compare import identity_facts
from genai_skopje.tables.sqlnotes import (HEADER, AuditTiming, audit_lines, build_audit_lines, read_session_tables,
                                          render_audit_block)
from genai_skopje.tools.config import load_tool_settings
from tables.fixtures import build_fixture, fixture_texts

QUESTION = "What is the total alpha on 2025-03-04?"
MISSING = "On 2025-03-04, table hourly has no rows for slot labels 3-4."
AGREEMENT = "The per-date sum of alpha differs between tables daily and hourly on 1 date."
AGREEMENT_GAMMA = "The per-date sum of gamma differs between tables daily and hourly on 2 dates."
IDENTITY_DAILY = "In table daily, gamma = alpha + beta in every row."
IDENTITY_HOURLY = "In table hourly, gamma = alpha + beta except in 1 row."
GRID = ("Table hourly has one row per stamp_day and slot; 2 dates have fewer rows than the usual 24; "
        "3 (stamp_day, slot) pairs are missing in all.")
UNIT_DAILY = "One row of table daily is one stamp_day (no sub-key)."
UNIT_HOURLY = "One row of table hourly is one stamp_day and slot pair."
ALL = [MISSING, AGREEMENT, IDENTITY_DAILY, IDENTITY_HOURLY, GRID, UNIT_DAILY, UNIT_HOURLY]


def _source(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    full = data_dir / "sources" / name
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


@contextmanager
def open_session(tmp_path: Path, texts: dict[str, str]):
    data_dir = tmp_path / "data"
    sources = [_source(data_dir, f"{stem}.csv", text.encode("utf-8"), f"SRC_{stem}") for stem, text in texts.items()]
    store = SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache")
    with SqlSession([(f"S{i}", store.materialize(s)) for i, s in enumerate(sources, 1)]) as opened:
        yield opened


@pytest.fixture
def session(tmp_path: Path):
    with open_session(tmp_path, fixture_texts()) as opened:
        yield opened


# --- the adapter ---

def test_the_adapter_reads_the_active_tables_as_text(session) -> None:
    tables = read_session_tables(session, ["hourly", "daily"], 1000)
    assert sorted(tables.tables) == ["daily", "hourly"]
    assert len(tables.rows("hourly")) == 237 and len(tables.rows("daily")) == 10
    first = tables.rows("hourly")[0]
    assert (first["stamp_day"], first["slot"], first["alpha"], first["gamma"], first["_row"]) == (
        "2025-03-01", "0", "1", "1", "1")
    assert all(isinstance(v, str) for row in tables.rows("daily") for v in row.values())


def test_the_adapter_leaves_out_a_table_over_the_row_limit_and_unknown_names(session) -> None:
    assert sorted(read_session_tables(session, ["hourly", "daily", "nothing"], 100).tables) == ["daily"]
    # The limit holds for all tables together: 10 + 237 rows do not fit in 200, the second one is left out.
    assert sorted(read_session_tables(session, ["daily", "hourly"], 200).tables) == ["daily"]
    # Exactly on the limit it fits, one below it does not.
    assert sorted(read_session_tables(session, ["daily", "hourly"], 247).tables) == ["daily", "hourly"]
    assert sorted(read_session_tables(session, ["daily", "hourly"], 246).tables) == ["daily"]


def test_the_adapter_turns_an_empty_cell_into_empty_text(tmp_path: Path) -> None:
    with open_session(tmp_path, {"gaps": "a,b\n1,\n,x\n"}) as opened:
        rows = read_session_tables(opened, ["gaps"], 10).rows("gaps")
    assert [(row["a"], row["b"]) for row in rows] == [("1", ""), ("", "x")]


# --- the lines ---

def test_a_question_with_a_table_column_and_date_gives_every_kind_of_line() -> None:
    assert audit_lines(build_fixture(), QUESTION) == ALL


def test_the_lines_through_a_session(session) -> None:
    assert build_audit_lines(session, QUESTION, ["hourly", "daily"], 1000) == ALL


def test_a_question_that_names_nothing_gives_no_line() -> None:
    assert audit_lines(build_fixture(), "What is the weather in the city?") == []
    # a date that no table has, and words that are not names
    assert audit_lines(build_fixture(), "What happened on 2031-01-02 near the hall?") == []


def test_a_table_name_alone_gives_its_grid_agreement_and_unit_lines_but_no_identity() -> None:
    # idx is a running number in each table: its per-date sums differ for no reason of interest and get no line
    # agreement needs two tables: only hourly is named here, so its sums are not compared with another table
    assert audit_lines(build_fixture(), "Describe the hourly records.") == [GRID, UNIT_HOURLY]
    both = audit_lines(build_fixture(), "Describe the hourly and daily records.")
    assert [AGREEMENT, AGREEMENT_GAMMA] == [x for x in both if x.startswith("The per-date")]


def test_the_agreement_names_only_the_measures_of_the_question_that_differ() -> None:
    lines = audit_lines(build_fixture(), "Compare gamma in daily.")
    assert AGREEMENT_GAMMA in lines and AGREEMENT not in lines
    # beta agrees on every date: it gives no line, and the measures the question did not name are not compared
    lines = audit_lines(build_fixture(), "What is beta in daily?")
    assert [x for x in lines if x.startswith("The per-date")] == []


def test_the_identity_needs_one_of_its_columns_in_the_question() -> None:
    assert IDENTITY_HOURLY in audit_lines(build_fixture(), "What is beta in hourly?")
    assert not any(" = " in line for line in audit_lines(build_fixture(), "Describe the hourly records."))


def test_the_index_line_needs_the_column_in_the_question_and_a_running_number_in_each_table() -> None:
    expected = ("Column idx numbers the rows of each table separately "
                "(value 5 is a different record in daily and hourly).")
    assert expected in audit_lines(build_fixture(), "Which record has idx 5?")
    plain = "Column idx numbers the rows of each table separately."
    assert plain in audit_lines(build_fixture(), "What does idx mean?")
    assert not any(line.startswith("Column idx") for line in audit_lines(build_fixture(), "What is alpha?"))
    assert not any(line.startswith("Column alpha") for line in audit_lines(build_fixture(), "alpha"))
    unordered = Tables.from_csv_texts({"a": "idx,v\n1,x\n2,y\n", "b": "idx,w\n2,x\n1,y\n"})
    assert audit_lines(unordered, "idx")[0] == plain
    gap = Tables.from_csv_texts({"a": "idx,v\n1,x\n2,y\n", "b": "idx,w\n1,x\n3,y\n"})
    assert not any(line.startswith("Column idx") for line in audit_lines(gap, "idx"))
    lone = Tables.from_csv_texts({"a": "idx,v\n1,x\n2,y\n", "b": "w\n1\n"})
    assert not any(line.startswith("Column idx") for line in audit_lines(lone, "idx"))


def test_the_labels_of_a_missing_date_are_compact_ranges_and_capped_at_five() -> None:
    rows = ["d,k,v"] + [f"2025-01-0{day},{k},1" for day in (1, 2) for k in range(1, 10)
                        if not (day == 2 and k in (1, 3, 5, 7, 8, 9))]
    # on 2025-01-02 only the labels 2, 4, 6 are present: 1, 3, 5 and 7-9 are missing (7-9 is one item)
    lines = audit_lines(Tables.from_csv_texts({"t": "\n".join(rows) + "\n"}), "t on 2025-01-02")
    assert lines[0] == "On 2025-01-02, table t has no rows for k labels 1, 3, 5, 7-9."
    many = ["d,k,v"] + [f"2025-01-01,{k},1" for k in range(0, 40, 2)] + ["2025-01-02,0,1"]
    lines = audit_lines(Tables.from_csv_texts({"t": "\n".join(many) + "\n"}), "t on 2025-01-02")
    assert lines[0] == "On 2025-01-02, table t has no rows for k labels 2, 4, 6, 8, 10 and 14 more."


def test_no_date_line_when_the_date_has_all_labels_or_no_sub_key() -> None:
    assert not any(line.startswith("On ") for line in audit_lines(build_fixture(), "alpha on 2025-03-05"))
    daily_only = Tables({"daily": build_fixture().rows("daily")})
    assert not any(line.startswith("On ") for line in audit_lines(daily_only, "daily on 2025-03-04"))


def test_names_match_without_case_and_with_a_space_for_the_underscore() -> None:
    tables = Tables.from_csv_texts({"t": "peak_load,x\n1,2\n2,3\n3,5\n", "u": "peak_load,y\n1,2\n2,3\n3,5\n"})
    line = "Column peak_load numbers the rows of each table separately."
    assert audit_lines(tables, "The PEAK LOAD of both") == [line]
    assert audit_lines(tables, "the peak_load") == [line]
    # a name inside a longer word is not named
    assert audit_lines(tables, "the peak_loading") == []


def test_an_empty_table_does_not_stop_the_others() -> None:
    tables = Tables.from_csv_texts({"empty": "d,k\n", "good": "d,v\n2025-01-01,1\n2025-01-02,2\n"})
    assert audit_lines(tables, "good and empty") == ["One row of table good is one d (no sub-key)."]


# --- the block ---

def test_the_block_is_cut_at_a_line_boundary() -> None:
    lines = [MISSING, AGREEMENT, IDENTITY_DAILY]
    full = "\n".join([HEADER, *lines])
    assert render_audit_block(lines, 600) == full
    assert render_audit_block(lines, len(full)) == full
    # one character short: the last line goes, whole
    assert render_audit_block(lines, len(full) - 1) == "\n".join([HEADER, MISSING, AGREEMENT])
    # the first line alone does not fit: no block at all
    assert render_audit_block(lines, len(HEADER) + len(MISSING)) == ""
    assert render_audit_block([], 600) == ""


def test_the_fixture_block_through_a_session_and_its_cut(session) -> None:
    lines = build_audit_lines(session, QUESTION, ["hourly", "daily"], 1000)
    block = render_audit_block(lines, 600)
    assert block == "\n".join([HEADER, *ALL]) and len(block) <= 600
    short = render_audit_block(lines, 300)
    assert len(short) <= 300 and short.splitlines()[1:] == ALL[:len(short.splitlines()) - 1]
    assert short.splitlines()[-1] != ALL[-1]


def test_a_table_over_the_row_limit_gets_no_notes(session) -> None:
    lines = build_audit_lines(session, QUESTION, ["hourly", "daily"], 100)
    assert all("hourly" not in line for line in lines) and UNIT_DAILY in lines


# --- bounds of the work (review of 1.12.2026): relevance before reading, a cache, a deadline ---

def _spy_reads(monkeypatch) -> list[list[str]]:
    seen: list[list[str]] = []
    real = sqlnotes.read_session_tables

    def spy(session, names, max_rows, *rest):
        seen.append(list(names))
        return real(session, names, max_rows, *rest)

    monkeypatch.setattr(sqlnotes, "read_session_tables", spy)
    return seen


def test_a_question_that_names_nothing_reads_no_rows(session, monkeypatch) -> None:
    def forbidden(*_args, **_kwargs):
        raise AssertionError("no table may be read when the question names nothing of the tables")

    monkeypatch.setattr(sqlnotes, "read_session_tables", forbidden)
    assert build_audit_lines(session, "What is the weather in the city?", ["hourly", "daily"], 1000) == []


def test_only_the_tables_the_question_names_by_table_or_column_are_read(session, monkeypatch) -> None:
    seen = _spy_reads(monkeypatch)
    assert build_audit_lines(session, "Describe the hourly records.", ["daily", "hourly"], 1000) == [GRID, UNIT_HOURLY]
    assert seen == [["hourly"]]
    # a column both tables have names both of them
    seen.clear()
    build_audit_lines(session, "What is the alpha?", ["daily", "hourly"], 1000)
    assert seen == [["daily", "hourly"]]
    # a column of one table only
    seen.clear()
    build_audit_lines(session, "What is the slot?", ["daily", "hourly"], 1000)
    assert seen == [["hourly"]]


def test_a_date_in_the_question_reads_every_active_table(session, monkeypatch) -> None:
    seen = _spy_reads(monkeypatch)
    lines = build_audit_lines(session, "What happened on 2025-03-04?", ["daily", "hourly"], 1000)
    assert lines[0] == MISSING and UNIT_DAILY in lines and UNIT_HOURLY in lines
    assert seen == [["daily", "hourly"]]


def test_the_session_reads_leave_the_columns_read_as_they_were(session) -> None:
    session._current_read_cols = {("daily", "alpha")}
    read_session_tables(session, ["daily"], 100)
    assert session._current_read_cols == {("daily", "alpha")}


def test_identity_with_named_columns_tries_only_the_triples_that_hold_one() -> None:
    tables = Tables.from_csv_texts({"t": "a,b,c,p,q,r\n1,2,3,4,5,9\n2,3,5,1,1,2\n3,3,6,2,2,4\n"})
    every = {f.name for f in identity_facts(tables, TableLimits())}
    assert every == {"rows of table t where c = a + b does not hold", "rows of table t where r = p + q does not hold"}
    only_a = identity_facts(tables, TableLimits(), {"t": {"a"}})
    assert [f.name for f in only_a] == ["rows of table t where c = a + b does not hold"]
    # no table listed, or an empty set: nothing is tried
    assert identity_facts(tables, TableLimits(), {}) == []
    assert identity_facts(tables, TableLimits(), {"t": set()}) == []
    # the others are capped at max_identity_columns: with 0 only the named column is there and no triple
    assert identity_facts(tables, TableLimits(max_identity_columns=0), {"t": {"a"}}) == []
    assert [f.name for f in identity_facts(tables, TableLimits(max_identity_columns=2), {"t": {"a"}})] == [
        "rows of table t where c = a + b does not hold"]


class Clock:
    """A fake clock: every call is one tick."""

    def __init__(self) -> None:
        self.now = -1.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def test_a_deadline_after_the_first_builder_keeps_the_first_lines_only_and_sets_the_flag() -> None:
    tables = build_fixture()
    timing = AuditTiming()
    # the clock says 0 before the date lines, 1 before the next builder: the deadline is 1, so it has passed
    lines = audit_lines(tables, QUESTION, deadline=1.0, clock=Clock(), timing=timing)
    assert lines == [MISSING] and timing.timed_out is True
    # a deadline that is never reached changes nothing, and the flag stays off
    timing = AuditTiming()
    assert audit_lines(tables, QUESTION, deadline=1000.0, clock=Clock(), timing=timing) == ALL
    assert timing.timed_out is False
    assert audit_lines(tables, QUESTION, timing=timing) == ALL and timing.timed_out is False


def test_a_deadline_already_passed_gives_no_lines(session) -> None:
    timing = AuditTiming()
    lines = build_audit_lines(session, QUESTION, ["hourly", "daily"], 1000, max_seconds=0.0, timing=timing)
    assert lines == [] and timing.timed_out is True


def test_a_deadline_between_two_tables_stops_the_reading(session) -> None:
    timing = AuditTiming()
    # ticks: the start (0), then one before each table (1, 2): with 1.5 seconds the second table is not read
    lines = build_audit_lines(session, "alpha", ["daily", "hourly"], 1000, max_seconds=1.5, clock=Clock(),
                              timing=timing)
    assert lines == [] and timing.timed_out is True
    assert build_audit_lines(session, QUESTION, ["hourly", "daily"], 1000, max_seconds=1000.0) == ALL


def test_the_audit_finds_each_date_key_once_and_reads_no_key_values(monkeypatch) -> None:
    import genai_skopje.tables.base as base
    import genai_skopje.tables.mentions as mentions

    def forbidden(*_args, **_kwargs):
        raise AssertionError("the key values of the text columns are not needed by the audit notes")

    keys: list[str] = []
    real = base._find_date_key
    monkeypatch.setattr(mentions, "_key_values", forbidden)
    monkeypatch.setattr(base, "_find_date_key", lambda rows, stem, limits: keys.append(stem) or real(rows, stem, limits))
    assert audit_lines(build_fixture(), "What is the alpha on 2025-03-04, and is gamma = alpha + beta?")
    assert sorted(keys) == ["daily", "hourly"]
