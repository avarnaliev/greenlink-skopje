"""Guards of phases 5 and 6 (review 4, 30.11.2026): behaviour that was already there and had no test of its own, so that
sql/choose_links.py keeps its branch coverage. Every test here passes from the start. Invented data only."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

from sql.test_sql_choose_links import BENCHES, FEED, NONE_P6, _ask, _limits, _offer, _question
from sql.test_sql_plan_d4 import _det_d4_zip, _make_session_db

from genai_skopje.answering.understanding import Filter, Part, Understanding
from genai_skopje.sql import choose_links as phases
from genai_skopje.sql.store import ColumnMeta
from model.fakeserver import Reply

PARKS = b"park,district,benches\nCity Park,Centar,12\nGradski,Karposh,8\n"


def _table(name: str, *columns: str) -> SimpleNamespace:
    metas = [ColumnMeta(col, "TEXT", col) for col in columns]
    return SimpleNamespace(sql_name=name, meta=SimpleNamespace(columns=metas))


def test_guard_a_wide_view_goes_after_its_table() -> None:
    parks = _table("parks", "park", "district")
    assert phases._anchor("parks_wide", ("park", "y2020"), [_table("trees", "tree"), parks], frozenset()) == (
        parks, False)


def test_guard_a_wide_view_without_its_table_goes_after_the_first_table_it_shares_a_column_with() -> None:
    trees = _table("trees", "tree", "district")
    assert phases._anchor("parks_wide", ("district",), [_table("lakes", "lake"), trees], frozenset()) == (
        trees, False)
    assert phases._anchor("parks_wide", ("bench",), [trees], frozenset()) == (None, False)


def test_guard_a_view_sharing_no_column_with_a_table_is_offered_alone() -> None:
    session = SimpleNamespace(tables=(), helper_views=(("v_days", ("service_date",), "the days"),),
                              gtfs_raw_tables=frozenset())
    (relation,) = phases.rank_relations(session, BENCHES.parts[0], _question(), phases.RankInputs(), 5)
    assert (relation.name, relation.table, relation.note) == ("v_days", None, "the days")


def test_guard_a_reply_the_server_cannot_parse_is_a_protocol_error_and_asked_again(tmp_path: Path) -> None:
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, _, _ = _ask(session, BENCHES, [Reply(raw=b"oops"), {"choices": [{"part": 1, "table": "none"}]}],
                           limits=_limits(jokers=0))
    assert found.counters.failures == ["p5_protocol_error"]
    assert found.trace[0]["table"]["result"] == "none"


def test_guard_a_phrase_without_words_fits_no_column() -> None:
    assert phases._similarity(" - ", ColumnMeta("district", "TEXT", "district")) == 0.0


def test_guard_a_date_unit_makes_a_date_column_without_its_values() -> None:
    assert phases._dated(ColumnMeta("opened", "TEXT", "opened", "iso_date_dmy"), None, set(), 3) is True


def test_guard_the_data_gives_no_values_for_a_view_column_it_lacks_no_count_or_a_failing_read(tmp_path: Path,
                                                                                              monkeypatch) -> None:
    reading = Understanding((Part("COUNT", "trips", "trip"),), "count")
    with _make_session_db(tmp_path, {"feed.zip": _det_d4_zip(FEED)}) as session:
        relations = {item.name: item for item in _offer(session, reading, top_tables=10).relations}
        view = next(name for name, _, _ in session.helper_views if name.endswith("gtfs_trips"))
        on_view = phases._Data(session, relations[view], _limits())
        on_table = phases._Data(session, relations["routes"], _limits())
        assert on_view.distinct("no_such_column", 3) == ()
        assert on_view.distinct("route_short_name", 0) == ()

        def fails(*args, **kwargs):
            raise sqlite3.OperationalError("damaged")

        monkeypatch.setattr(session, "sample_column_values", fails)
        assert on_table.distinct("route_short_name", 3) == ()


def test_guard_a_reply_naming_a_part_not_asked_is_asked_again(tmp_path: Path) -> None:
    bad = {"parts": [{"part": 9, "measure": "none"}]}
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, today, _ = _ask(session, BENCHES, [{"choices": [{"part": 1, "table": "A"}]}, bad, NONE_P6],
                               limits=_limits(jokers=0))
    assert found.counters.failures == ["p6_bad_part"]
    assert found.bindings == today


def test_guard_other_with_the_readings_value_not_in_the_data_is_refused(tmp_path: Path) -> None:
    reading = Understanding((Part("SUM", "benches", "park", filters=(Filter("district", "Butel"),)),), "count")
    reply = {"parts": [{"part": 1, "measure": "none", "entity": "none",
                        "filters": [{"filter": 1, "column": "none", "value": "other:Butel"}]}]}
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        found, today, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": "A"}]}, reply])
        alone, _, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": "A"}]}, reply],
                           limits=_limits(max_columns=0))
    for result in (found, alone):
        assert result.counters.p6_other_rejected == 1
        assert result.trace[0]["filters"][0]["values"]["result"] == "other_rejected"
    assert found.bindings == today
