"""Review 4 of phases 5 and 6 (decision of 30.11.2026): the exit gate checks only what the model chose in phase 6, a
column letter, a value letter, other: or a view's column. The program's own binding of the filter in the chosen table
passes as it would without phase 6, and a choice that does not agree leaves it. A view's column the model chose,
without a value, says "no such value" only when the whole view was read. Invented data only."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from sql.test_sql_choose_links import FEED, NONE_P6, _ask, _columns, _letter, _limits, _named, _offer, _valued
from sql.test_sql_plan_d4 import _det_d4_zip, _make_session_db

from genai_skopje.answering.understanding import Filter, Part, Understanding
from genai_skopje.sql.binding import render_understanding
from genai_skopje.sql.engine import SqlSession

TREES = b"tree_id,species,district\nT1,Oak,Centar\nT2,Pine,Karpos\nT3,Oak,Centar\nT4,Oak,Aerodrom\n"
# Words that name no column of trees.csv: the program finds the value by its search of every text column.
NEIGHBOURHOOD = Understanding((Part("COUNT", "trees", "tree", filters=(Filter("neighbourhood", "Centar"),)),), "count")
TABLE_A = {"choices": [{"part": 1, "table": "A"}]}


def _bound(found) -> list[tuple[str, str]]:
    (binding,) = found.bindings
    return [(item.column, item.value) for item in binding.values]


def test_the_programs_binding_without_a_shared_word_stays_when_the_model_picks_none(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"trees.csv": TREES}) as session:
        found, today, _ = _ask(session, NEIGHBOURHOOD, [TABLE_A, NONE_P6])
    assert _bound(found) == [("district", "Centar")]
    assert found.bindings == today
    assert "- trees.district = 'Centar'" in render_understanding(found.reading, found.bindings)


def test_the_programs_binding_without_a_shared_word_stays_when_the_reply_is_invalid(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"trees.csv": TREES}) as session:
        found, today, _ = _ask(session, NEIGHBOURHOOD, [TABLE_A, "no", "no"], limits=_limits(jokers=0))
    assert found.counters.failures == ["p6_not_json", "p6_not_json"]
    assert found.bindings == today


def _pick(column: str = "none", value: str = "none") -> dict:
    return {"parts": [{"part": 1, "measure": "none", "entity": "none",
                       "filters": [{"filter": 1, "column": column, "value": value}]}]}


def test_a_value_the_model_picks_that_does_not_agree_leaves_the_programs_binding(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"trees.csv": TREES}) as session:
        values = _columns(session, NEIGHBOURHOOD, "trees").filters[0].values
        found, today, _ = _ask(session, NEIGHBOURHOOD, [TABLE_A, _pick(value=_valued(values, "district", "Centar"))])
    assert found.bindings == today
    assert found.trace[0]["filters"][0]["binding"]["column"] == "district"


def test_guard_a_view_column_the_model_picks_that_does_not_agree_leaves_the_programs_binding(tmp_path: Path) -> None:
    reading = Understanding((Part("COUNT", "trips", "trip", filters=(Filter("route short name", "13A"),)),), "count")
    with _make_session_db(tmp_path, {"feed.zip": _det_d4_zip(FEED)}) as session:
        view = next(name for name, _, _ in session.helper_views if name.endswith("gtfs_trips"))
        columns = _columns(session, reading, view, top_tables=10).filters[0].columns
        table = _letter(_offer(session, reading, top_tables=10).letters, view)
        found, today, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": table}]},
                                                  _pick(column=_named(columns, "route_type"))],
                               limits=_limits(top_tables=10))
    assert found.bindings == today


def _view_column(tmp_path: Path, value: str, **limits: object):
    """The binding of a text filter on the route's short name once the model chose the trips view in phase 5 and its
    column route_short_name, without a value, in phase 6; the view has three rows."""
    reading = Understanding((Part("COUNT", "trips", "trip", filters=(Filter("route short name", value),)),), "count")
    with _make_session_db(tmp_path, {"feed.zip": _det_d4_zip(FEED)}) as session:
        view = next(name for name, _, _ in session.helper_views if name.endswith("gtfs_trips"))
        columns = _columns(session, reading, view, top_tables=10, **limits).filters[0].columns
        table = _letter(_offer(session, reading, top_tables=10).letters, view)
        found, _, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": table}]},
                                              _pick(column=_named(columns, "route_short_name"))],
                           limits=_limits(top_tables=10, **limits))
    (binding,) = found.bindings
    assert [(item.table, item.column) for item in binding.readings] == [(view, "route_short_name")]
    assert binding.values == ()
    return binding


def test_a_view_column_read_whole_on_the_limit_without_the_value_says_no_such_value(tmp_path: Path) -> None:
    assert _view_column(tmp_path, "Express", view_rows=3).value_status == "unknown"


def test_guard_a_view_column_one_row_above_the_limit_stays_not_sampled(tmp_path: Path) -> None:
    assert _view_column(tmp_path, "Express", view_rows=2).value_status == "not_sampled"


def test_guard_a_view_column_read_whole_that_holds_the_value_stays_not_sampled(tmp_path: Path) -> None:
    assert _view_column(tmp_path, "13A", view_rows=3).value_status == "not_sampled"


def test_guard_a_view_that_cannot_be_read_stays_not_sampled(tmp_path: Path, monkeypatch) -> None:
    read = SqlSession.sample_rows

    def fails(self, name: str, limit: int):
        if name.endswith("gtfs_trips"):
            raise sqlite3.OperationalError("damaged")
        return read(self, name, limit)

    monkeypatch.setattr(SqlSession, "sample_rows", fails)
    assert _view_column(tmp_path, "Express", view_rows=3).value_status == "not_sampled"


def test_guard_a_view_column_for_a_number_has_no_value_status(tmp_path: Path) -> None:
    assert _view_column(tmp_path, "49", max_columns=10).value_status == ""


def test_guard_a_filter_the_program_never_bound_stays_unbound_in_a_view(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("sql.test_sql_choose_links.bind_understanding", lambda *args, **kwargs: ())
    reading = Understanding((Part("COUNT", "trips", "trip", filters=(Filter("route short name", "Express"),)),),
                            "count")
    with _make_session_db(tmp_path, {"feed.zip": _det_d4_zip(FEED)}) as session:
        view = next(name for name, _, _ in session.helper_views if name.endswith("gtfs_trips"))
        table = _letter(_offer(session, reading, top_tables=10).letters, view)
        found, today, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": table}]}, NONE_P6],
                               limits=_limits(top_tables=10))
    assert today == () and found.bindings == ()
    assert found.trace[0]["filters"][0]["binding"] is None
