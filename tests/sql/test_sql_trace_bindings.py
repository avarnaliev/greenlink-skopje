"""The trace of a dev run keeps what phases 5 and 6 are scored on (the owner's decision of 29.11.2026, to measure the
system phase by phase): every binding of the D1 reading, clean ones included, and the table, measure and entity
columns and WHERE filters D4 chose. Trace only: the run log and the answer stay as they were. Invented data only."""

from __future__ import annotations

import json

from sql.test_sql_plan_d4 import _det_d4_zip, _make_session_db, _run_d4_e2e

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.understanding import Filter, Part, Period, Understanding
from genai_skopje.dataset import Question
from genai_skopje.sql.binding import bind_understanding
from genai_skopje.sql.plan_sql import D4Outcome, PlanSqlConfig, run_plan_sql
from genai_skopje.sql.shape_notes import build_shape_notes

LEXICON = load_lexicon()

PARKS = (b"park,district,benches,opened\nCity Park,Centar,12,2015-03-01\nGradski,Karposh,8,2015-06-10\n"
         b"Vodno,Centar,5,2016-01-20\nKej,Centar,3,2015-11-02\n")
READING = {"parts": [{"op": "COUNT", "measure": "parks", "entity": "park",
                      "filters": [{"column": "district", "value": "Centar"},
                                  {"column": "opened", "period": {"start": "2015", "end": "2015"}}],
                      "depends_on": []}], "answer_type": "count"}
SUM_READING = {"parts": [{"op": "SUM", "measure": "benches", "entity": "park",
                          "filters": [{"column": "district", "value": "Centar"}], "depends_on": []}],
               "answer_type": "count"}


def _trace(tmp_path, reading: dict, text: str, answer: str) -> tuple[dict, dict]:
    code, preds, logs, _ = _run_d4_e2e(
        tmp_path, "trace", [("parks.csv", PARKS, "SRC_P")], Question("q_tb", "c1", "parks", text, "", ("SRC_P",)),
        [reading, {"action": "answer", "text": answer}],
        sql_understand=True, sql_plan_execute=True, trace=True, trace_path=tmp_path / "trace.jsonl",
    )
    assert code == 0 and preds["q_tb"]["answer"] == answer
    counters = next(e for e in logs if e.get("type") == "answer")["counters"]
    assert counters["d4_executed"] == 1
    return json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0]), counters


def test_the_trace_keeps_every_filter_binding_and_the_filters_d4_chose(tmp_path) -> None:
    line, _ = _trace(tmp_path, READING, "How many parks in Centar opened in 2015?", "2 parks.")

    filters = [item for item in line["bindings"] if item["role"] == "filter"]
    assert [(item["part"], item["filter"], item["words"]) for item in filters] == [(1, 1, "district"),
                                                                                  (1, 2, "opened")]
    district, opened = filters
    assert (district["table"], district["column"], district["value"], district["bound_value"]) == (
        "parks", "district", "Centar", "Centar")
    assert (district["column_status"], district["value_status"]) == ("bound", "bound")
    assert opened["period"] == ["2015-01-01", "2015-12-31"] and opened["column_status"] == "bound"
    assert (opened["table"], opened["bound_value"]) == ("parks", None)
    chosen = line["d4"]["chosen"]
    assert len(chosen) == 1 and chosen[0]["part"] == 1 and chosen[0]["table"] == "parks"
    assert chosen[0]["measure_column"] is None and chosen[0]["entity_column"] is None
    assert chosen[0]["filters"][0] == {"column": "district", "comparator": "=", "value": "Centar",
                                       "polarity": "include", "date": False}
    assert chosen[0]["filters"][1]["column"].startswith("opened")
    assert chosen[0]["filters"][1]["date"] is True
    assert chosen[0]["filters"][1]["value"] == ["2015-01-01", "2015-12-31"]


def test_the_trace_keeps_the_measure_and_entity_d4_resolved(tmp_path) -> None:
    line, _ = _trace(tmp_path, SUM_READING, "How many benches do the parks in Centar have?", "20 benches.")

    roles = {item["role"]: item for item in line["bindings"] if item["role"] in ("measure", "entity")}
    assert (roles["measure"]["words"], roles["measure"]["table"], roles["measure"]["column"]) == (
        "benches", "parks", "benches")
    assert roles["measure"]["status"] == "bound"
    assert (roles["entity"]["words"], roles["entity"]["column"], roles["entity"]["status"]) == (
        "park", None, "not_chosen")
    assert line["d4"]["chosen"][0]["measure_column"] == "benches"


def _chosen(tmp_path, files: dict[str, bytes], reading: Understanding, question: str = "q") -> D4Outcome:
    with _make_session_db(tmp_path, files) as session:
        found = bind_understanding(reading, session, list(session.tables), LEXICON)
        shape = build_shape_notes(session, question, [t.sql_name for t in session.tables], d1=reading,
                                  d1_bindings=found)
        return run_plan_sql(reading, found, (), session=session, shape=shape, lexicon=LEXICON,
                            cfg=PlanSqlConfig(enabled=True))


def test_a_year_on_a_day_first_column_records_the_iso_column_d4_queries(tmp_path) -> None:
    # Review 1 of the trace change: the year of a day-first column is compared on its ISO companion.
    dmy = b"park,opened\nCity Park,25.03.2015\nGradski,14.06.2015\nVodno,20.01.2016\n"
    reading = Understanding((Part("COUNT", "parks", "park", filters=(Filter("opened", "2015"),)),), "count")
    out = _chosen(tmp_path, {"parks.csv": dmy}, reading)
    assert out.used_d4 is True and out.execution is not None and out.execution.values["count"] == 2
    assert [item["column"] for item in out.chosen[0]["filters"]] == ["opened_iso"]


def test_a_wide_year_change_records_its_old_and_new_columns(tmp_path) -> None:
    wide = b"district,benches_2019,benches_2021,benches_2024\nCentar,10,12,14\nKarposh,5,5,6\n"
    reading = Understanding((Part("CHANGE", "benches", "district", filters=(Filter("district", "Centar"),),
                                  old="2019", new="2024"),), "decimal")
    out = _chosen(tmp_path, {"benches.csv": wide}, reading)
    assert out.used_d4 is True, out.fallback_reason
    assert out.chosen[0]["measure_columns"] == ["benches_2019", "benches_2024"]
    assert out.chosen[0]["measure_column"] == "benches_2024"


def test_a_change_over_rows_labels_the_filter_of_each_branch(tmp_path) -> None:
    rows = b"district,year,benches\nCentar,2019,10\nCentar,2024,14\nKarposh,2019,5\nKarposh,2024,6\n"
    reading = Understanding((Part("CHANGE", "benches", "district", filters=(Filter("district", "Centar"),),
                                  old="2019", new="2024"),), "decimal")
    out = _chosen(tmp_path, {"benches.csv": rows}, reading)
    assert out.used_d4 is True, out.fallback_reason
    branches = [(item["column"], item["value"], item.get("branch")) for item in out.chosen[0]["filters"]]
    assert branches == [("district", "Centar", None), ("year", "2019", "old"), ("year", "2024", "new")]


def test_a_gtfs_trip_count_records_the_trips_table_and_its_filters(tmp_path) -> None:
    feed = _det_d4_zip({
        "routes.txt": b"route_id,route_short_name,route_type\nR1,13A,3\nR2,49,0\n",
        "trips.txt": b"route_id,service_id,trip_id,direction_id\nR1,S1,T1,0\nR1,S1,T2,1\nR2,S1,T3,0\n",
        "stop_times.txt": (b"trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
                           b"T1,08:00:00,08:00:00,ST1,1\nT2,09:00:00,09:00:00,ST1,1\nT3,10:00:00,10:00:00,ST1,1\n"),
        "calendar.txt": (b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                         b"S1,1,1,1,1,1,1,1,20261201,20261231\n"),
    })
    reading = Understanding((Part("COUNT", "scheduled trips", "trip", filters=(
        Filter("route short name", "13A"), Filter("date", period=Period("2026-12-08", "2026-12-08")))),), "count")
    out = _chosen(tmp_path, {"feed.zip": feed}, reading, "trips of 13A on 2026-12-08")
    assert out.used_d4 is True, out.fallback_reason
    assert out.execution is not None and out.execution.values["count"] == 2
    frame = out.chosen[0]
    assert frame["table"] == "trips"
    assert [(item["column"], item["date"]) for item in frame["filters"]] == [("route_short_name", False),
                                                                             ("iso_date", True)]
