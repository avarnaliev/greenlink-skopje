"""Review 5 of phases 5 and 6 (30.11.2026): a view's column read whole says "no such value" only when every cell has
nothing in common with the value, so a value of the other polarity stays NOT_SAMPLED; and the program's own binding in
the chosen table, after a reading the program left over two tables, is kept as it binds there. Invented data only."""

from __future__ import annotations

from pathlib import Path

from sql.test_sql_choose_links import NONE_P6, _ask, _columns, _letter, _limits, _named, _offer
from sql.test_sql_plan_d4 import _det_d4_zip, _make_session_db

from genai_skopje.answering.understanding import Filter, Part, Understanding

FEED = {
    "routes.txt": b"route_id,route_short_name,route_type\nR1,Express,3\nR2,Local,0\n",
    "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\nR2,S1,T3,0\n",
    "stop_times.txt": (b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                       b"T1,08:00:00,08:00:00,ST1,1\nT2,09:00:00,09:00:00,ST1,1\nT3,10:00:00,10:00:00,ST1,1\n"),
    "calendar.txt": (b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                     b"S1,1,1,1,1,1,1,1,20261201,20261231\n"),
}


def _view_status(tmp_path: Path, value: str) -> str:
    """The value status of a text filter once the model chose the trips view, read whole (three rows), and its column
    route_short_name without a value."""
    reading = Understanding((Part("COUNT", "trips", "trip", filters=(Filter("route short name", value),)),), "count")
    with _make_session_db(tmp_path, {"feed.zip": _det_d4_zip(FEED)}) as session:
        view = next(name for name, _, _ in session.helper_views if name.endswith("gtfs_trips"))
        columns = _columns(session, reading, view, top_tables=10, view_rows=3).filters[0].columns
        table = _letter(_offer(session, reading, top_tables=10).letters, view)
        found, _, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": table}]},
                                              {"parts": [{"part": 1, "measure": "none", "entity": "none", "filters": [
                                                  {"filter": 1, "column": _named(columns, "route_short_name")}]}]}],
                           limits=_limits(top_tables=10, view_rows=3))
    (binding,) = found.bindings
    assert [(item.table, item.column) for item in binding.readings] == [(view, "route_short_name")]
    return binding.value_status


def test_a_value_of_the_other_polarity_in_a_view_read_whole_stays_not_sampled(tmp_path: Path) -> None:
    assert _view_status(tmp_path, "non-express") == "not_sampled"


def test_a_polar_value_written_nowhere_in_a_view_read_whole_stays_not_sampled(tmp_path: Path) -> None:
    assert _view_status(tmp_path, "non-tram") == "not_sampled"


def test_the_programs_binding_over_two_tables_is_kept_as_it_binds_in_the_chosen_table(tmp_path: Path) -> None:
    trees = b"tree_id,species,district\nT1,Oak,Centar\nT2,Pine,Karpos\n"
    parks = b"park,district,benches\nCity Park,Centar,12\nVodno,Aerodrom,5\n"
    reading = Understanding((Part("COUNT", "trees", "tree", filters=(Filter("neighbourhood", "Centar"),)),), "count")
    with _make_session_db(tmp_path, {"trees.csv": trees, "parks.csv": parks}) as session:
        table = _letter(_offer(session, reading).letters, "trees")
        found, today, _ = _ask(session, reading, [{"choices": [{"part": 1, "table": table}]}, NONE_P6])
    assert today[0].value_status == "ambiguous"
    (binding,) = found.bindings
    assert binding.value_status == "bound"
    assert [(item.table, item.column, item.value) for item in binding.values] == [("trees", "district", "Centar")]
