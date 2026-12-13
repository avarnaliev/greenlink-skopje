"""D4 never fails a question: any exception while it builds the shape facts or runs its plan sends it back to the agent
with the reason shape_facts_error (29.11.2026; the D3 coder found _detect_totals raising on a REAL column holding
'1,5' or ''; _detect_totals itself is D3's, for build 3). Invented data only."""

from __future__ import annotations

import json
import sqlite3

import pytest
from sql.test_sql_plan_d4 import _run_d4_e2e

import genai_skopje.sql.agent as sql_agent
from genai_skopje.dataset import Question
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.shape_notes import build_shape_notes
from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

PARKS = b"park,district,benches\nCity Park,Centar,12\nGradski,Karposh,8\nVodno,Centar,5\n"
READING = {"parts": [{"op": "SUM", "measure": "benches", "entity": "park", "filters": [], "depends_on": []}],
           "answer_type": "count"}
ANSWER = "There are 25 benches."


def test_guard_a_real_column_holding_text_makes_the_d3_totals_raise(tmp_path) -> None:
    # Guard test: the cause, in D3 and left as it is (build 3): float('1,5') in _detect_totals.
    db = tmp_path / "energy.sqlite"
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE "energy" ("_row" INTEGER, "district" TEXT, "solar" REAL, "wind" REAL, '
                     '"total" REAL)')
        conn.executemany('INSERT INTO "energy" VALUES (?, ?, ?, ?, ?)',
                         [(1, "Centar", "1,5", "", 3.0), (2, "Karposh", 2.0, 1.0, 3.0), (3, "Aerodrom", 1.0, 2.0, 3.0)])
    conn.close()
    meta = TableMeta(name="energy", original_name="energy.csv", row_count=3, locator_kind="row", columns=(
        ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("district", "TEXT", "district"),
        ColumnMeta("solar", "REAL", "solar"), ColumnMeta("wind", "REAL", "wind"), ColumnMeta("total", "REAL", "total")))
    with SqlSession([("S1", SourceSql("SRC_E", "sources/energy.csv", "csv", db, (meta,)))]) as session:
        with pytest.raises(ValueError, match="1,5"):
            build_shape_notes(session, "energy", ["energy"])


def _raise_value_error(*_args: object, **_kwargs: object) -> object:
    raise ValueError("could not convert string to float: '1,5'")


def _raise_runtime_error(*_args: object, **_kwargs: object) -> object:
    raise RuntimeError("plan failed")


@pytest.mark.parametrize(("target", "failing", "exc_name"), [
    ("build_shape_notes", _raise_value_error, "ValueError"),
    ("run_plan_sql", _raise_runtime_error, "RuntimeError"),
])
def test_an_exception_in_the_shape_facts_or_the_plan_sends_d4_back_to_the_agent(
        tmp_path, monkeypatch, target: str, failing, exc_name: str) -> None:
    monkeypatch.setattr(sql_agent, target, failing)
    code, preds, logs, _ = _run_d4_e2e(
        tmp_path, "shape_error",
        [("parks.csv", PARKS, "SRC_P")],
        Question("q_se", "c1", "parks", "How many benches are there?", "", ("SRC_P",)),
        [READING, {"action": "sql", "query": "SELECT SUM(benches) AS n FROM parks"},
         {"action": "answer", "text": ANSWER}],
        sql_understand=True, sql_plan_execute=True, trace=True, trace_path=tmp_path / "trace.jsonl",
    )
    assert code == 0 and preds["q_se"]["answer"] == ANSWER
    counters = next(e for e in logs if e.get("type") == "answer")["counters"]
    assert counters["d4_fallback_reason"] == ["shape_facts_error"]
    line = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["d4"]["fallback_reason"] == "shape_facts_error"
    assert line["d4"]["detail"]["exception"] == exc_name


def test_the_d4_trace_keeps_the_message_of_the_exception(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(sql_agent, "build_shape_notes", _raise_value_error)
    _run_d4_e2e(
        tmp_path, "shape_error_msg",
        [("parks.csv", PARKS, "SRC_P")],
        Question("q_sm", "c1", "parks", "How many benches are there?", "", ("SRC_P",)),
        [READING, {"action": "sql", "query": "SELECT SUM(benches) AS n FROM parks"},
         {"action": "answer", "text": ANSWER}],
        sql_understand=True, sql_plan_execute=True, trace=True, trace_path=tmp_path / "trace.jsonl",
    )
    line = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["d4"]["detail"]["message"] == "could not convert string to float: '1,5'"


def test_shape_notes_that_raise_leave_the_prompt_without_them_and_d4_falls_back(tmp_path, monkeypatch) -> None:
    # Re-review 2 of ctdd/d4-3: with sql_shape_notes on, D3's ValueError crashed the whole run.
    monkeypatch.setattr(sql_agent, "build_shape_notes", _raise_value_error)
    code, preds, logs, bodies = _run_d4_e2e(
        tmp_path, "shape_notes_error",
        [("parks.csv", PARKS, "SRC_P")],
        Question("q_sn", "c1", "parks", "How many benches are there?", "", ("SRC_P",)),
        [READING, {"action": "sql", "query": "SELECT SUM(benches) AS n FROM parks"},
         {"action": "answer", "text": ANSWER}],
        sql_understand=True, sql_shape_notes=True, sql_plan_execute=True, trace=True,
        trace_path=tmp_path / "trace.jsonl",
    )
    assert code == 0 and preds["q_sn"]["answer"] == ANSWER
    assert all("Data shape:" not in body["messages"][1]["content"] for body in bodies)
    counters = next(e for e in logs if e.get("type") == "answer")["counters"]
    assert counters["shape_notes_error"] == 1
    assert counters["d4_fallback_reason"] == ["shape_facts_error"]
    line = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["shape_notes_error"] == {"exception": "ValueError",
                                         "message": "could not convert string to float: '1,5'"}
