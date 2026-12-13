"""D4 diagnostics and source linking after the .19 smoke run (29.11.2026): the fallback says which part, value, source
or period did not link and with what it was compared; the trace keeps the reading of D1; a source the reading names
links by alias, source id, file name with or without its extension, title or table, and else to the one table of the
question that holds the measure. Invented data only."""

from __future__ import annotations

import json

from sql.test_sql_plan_d4 import _make_session_db, _run_d4_e2e

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.understanding import Filter, Part, Period, Understanding
from genai_skopje.dataset import Question
from genai_skopje.sql.binding import AMBIGUOUS, Binding, Reading, bind_understanding
from genai_skopje.sql.plan_sql import PlanSqlConfig, run_plan_sql
from genai_skopje.sql.shape_notes import build_shape_notes

LEXICON = load_lexicon()
PARKS = b"park,district,benches\nCity Park,Centar,12\nGradski,Karposh,8\nVodno,Centar,5\n"
STOPS = b"stop,district,shelters\nS1,Centar,2\nS2,Aerodrom,1\n"
OLD_PARKS = b"park,district,benches\nZena Borec,Centar,3\n"


def _run(tmp_path, files: dict[str, bytes], reading: Understanding, bindings=None, marks=()):
    with _make_session_db(tmp_path, files) as session:
        found = bind_understanding(reading, session, list(session.tables), LEXICON) if bindings is None else bindings
        shape = build_shape_notes(session, "q", [t.sql_name for t in session.tables], d1=reading, d1_bindings=found)
        return run_plan_sql(reading, found, marks, session=session, shape=shape, lexicon=LEXICON,
                            cfg=PlanSqlConfig(enabled=True))


def test_an_unread_period_names_its_part_filter_and_text(tmp_path) -> None:
    reading = Understanding((Part("SUM", "benches", "park", filters=(
        Filter("district", "Centar"), Filter("installed", period=Period("the first half of 2015", "")))),), "count")
    bindings = (Binding(1, 1, (Reading("parks", "district"),)), Binding(1, 2, ()))
    out = _run(tmp_path, {"parks.csv": PARKS}, reading, bindings, marks=("period_unread",))
    assert out.used_d4 is False and out.fallback_reason == "period_unread"
    assert out.detail["items"] == [{"part": 1, "filter": 2, "column": "installed", "value": "",
                                    "period": ["the first half of 2015", ""], "comparator": "="}]


def test_an_ambiguous_column_names_the_columns_it_was_compared_with(tmp_path) -> None:
    reading = Understanding((Part("SUM", "benches", "park", filters=(Filter("area", "Centar"),)),), "count")
    bindings = (Binding(1, 1, (Reading("parks", "park"), Reading("parks", "district"))),)
    out = _run(tmp_path, {"parks.csv": PARKS}, reading, bindings)
    assert out.fallback_reason == "column_ambiguous"
    assert out.detail["items"] == [{"part": 1, "filter": 1, "column": "area", "value": "Centar",
                                    "column_status": AMBIGUOUS, "value_status": "",
                                    "readings": ["parks.park", "parks.district"], "values": []}]


def test_an_unknown_source_names_the_source_and_what_it_was_compared_with(tmp_path) -> None:
    reading = Understanding((Part("SUM", "benches", "park", source="the bus registry"),), "count")
    out = _run(tmp_path, {"parks.csv": PARKS, "parks_old.csv": OLD_PARKS}, reading)
    assert out.fallback_reason == "unknown_source"
    assert out.detail["items"][0]["source"] == "the bus registry"
    compared = {entry["table"]: entry for entry in out.detail["items"][0]["compared"]}
    assert set(compared) == {"parks", "parks_old"}
    assert compared["parks"]["file"] == "parks.csv"


def _sum_with_source(source: str) -> Understanding:
    return Understanding((Part("SUM", "benches", "park", source=source),), "count")


def test_a_source_links_by_its_file_name_with_or_without_extension_source_id_or_table(tmp_path) -> None:
    for idx, source in enumerate(("parks", "PARKS.CSV", "SRC_1", "parks.csv")):
        out = _run(tmp_path / str(idx), {"parks.csv": PARKS, "stops.csv": STOPS}, _sum_with_source(source))
        assert out.used_d4 is True and out.execution is not None, (source, out.fallback_reason)
        assert out.execution.values["value"] == 25


def test_an_unnamed_source_links_to_the_one_table_that_holds_the_measure(tmp_path) -> None:
    out = _run(tmp_path, {"parks.csv": PARKS, "stops.csv": STOPS}, _sum_with_source("the park furniture survey"))
    assert out.used_d4 is True and out.execution is not None and out.execution.values["value"] == 25


def test_an_unnamed_source_with_two_tables_that_hold_the_measure_goes_back_to_the_agent(tmp_path) -> None:
    out = _run(tmp_path, {"parks.csv": PARKS, "parks_old.csv": OLD_PARKS}, _sum_with_source("the park survey"))
    assert out.used_d4 is False and out.fallback_reason == "unknown_source"


def test_the_trace_keeps_the_reading_and_the_d4_fallback(tmp_path) -> None:
    reading = {"parts": [{"op": "SUM", "measure": "benches", "entity": "park", "source": "the bus registry",
                          "filters": [], "depends_on": []}], "answer_type": "count"}
    code, _, _, _ = _run_d4_e2e(
        tmp_path, "trace",
        [("parks.csv", PARKS, "SRC_P"), ("parks_old.csv", OLD_PARKS, "SRC_O")],
        Question("q_tr", "c1", "parks", "How many benches are there?", "", ("SRC_P", "SRC_O")),
        [reading, {"action": "sql", "query": "SELECT SUM(benches) AS n FROM parks"},
         {"action": "answer", "text": "There are 25 benches."}],
        sql_understand=True, sql_plan_execute=True, trace=True,
        trace_path=tmp_path / "trace.jsonl",
    )
    assert code == 0
    line = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["understanding"]["parts"][0]["source"] == "the bus registry"
    assert line["d4"]["fallback_reason"] == "unknown_source"
    assert line["d4"]["detail"]["items"][0]["source"] == "the bus registry"
