"""Review 3 of phases 5 and 6 (29.11.2026): one exit gate. Every binding phase 6 makes, from a column letter, a value
letter, other:, a view or the program's binding in the chosen table, is kept only when its column agrees with the
filter's words (sql/agreement.py) against the columns those words name in that table or view; else the program's
binding stays, or the filter stays unbound. Invented data only."""

from __future__ import annotations

from pathlib import Path

from sql.test_sql_choose_links import FEED, _ask, _columns, _limits, _named, _offer, _valued
from sql.test_sql_plan_d4 import _det_d4_zip, _make_session_db

from genai_skopje.answering.understanding import Filter, Part, Understanding


def _count(*filters: Filter) -> Understanding:
    return Understanding((Part("COUNT", "trees", "tree", filters=filters),), "count")


def _pick(column: str = "none", value: str = "none") -> dict:
    return {"parts": [{"part": 1, "measure": "none", "entity": "none",
                       "filters": [{"filter": 1, "column": column, "value": value}]}]}


def _table_letter(session, reading: Understanding, name: str, **limits: object) -> str:
    return next(key for key, item in _offer(session, reading, **limits).letters.items() if item.name == name)


def test_a_value_picked_in_a_column_that_does_not_agree_leaves_the_filter_on_its_column(tmp_path: Path) -> None:
    trees = (b"tree_id,species,district,nursery_origin\nT1,Oak,Centar,Karposh\nT2,Pine,Karposh,Centar\n"
             b"T3,Oak,Aerodrom,Butel\n")
    reading = _count(Filter("district", "Centar"))
    with _make_session_db(tmp_path, {"trees.csv": trees}) as session:
        values = _columns(session, reading, "trees").filters[0].values
        reply = _pick(value=_valued(values, "nursery_origin", "Centar"))
        found, _, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": "A"}]}, reply])
    (binding,) = found.bindings
    assert [(item.column, item.value) for item in binding.values] == [("district", "Centar")]
    assert found.trace[0]["filters"][0]["binding"]["column"] == "district"


def test_a_value_picked_only_in_a_column_that_does_not_agree_leaves_the_programs_binding(tmp_path: Path) -> None:
    # Review 4 (decision of 30.11.2026): the gate checks only the model's choice; the program's own binding, here its
    # search of every text column, stays as without phase 6.
    trees = b"tree_id,species,district,nursery_origin\nT1,Oak,Centar,Gazi Baba\nT2,Pine,Karposh,Butel\n"
    reading = _count(Filter("district", "Gazi Baba"))
    with _make_session_db(tmp_path, {"trees.csv": trees}) as session:
        values = _columns(session, reading, "trees").filters[0].values
        reply = _pick(value=_valued(values, "nursery_origin", "Gazi Baba"))
        found, bindings, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": "A"}]}, reply])
    assert found.bindings == bindings


def test_a_view_column_that_does_not_agree_with_the_filter_is_not_bound(tmp_path: Path) -> None:
    reading = Understanding((Part("COUNT", "trips", "trip", filters=(Filter("route short name", "5"),)),), "count")
    with _make_session_db(tmp_path, {"feed.zip": _det_d4_zip(FEED)}) as session:
        view = next(name for name, _, _ in session.helper_views if name.endswith("gtfs_trips"))
        columns = _columns(session, reading, view, top_tables=10).filters[0].columns
        reply = _pick(column=_named(columns, "route_type"))
        found, _, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": _table_letter(
            session, reading, view, top_tables=10)}]}, reply], limits=_limits(top_tables=10))
    (binding,) = found.bindings
    assert all(item.column != "route_type" for item in binding.readings)
