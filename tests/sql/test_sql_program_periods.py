"""The program's periods on the SQL route (exp/p4, the owner's design of 29.11.2026): with sql_program_periods on, the
reading of D1 gets the program's period before it is bound, so the Understanding block and D4 use it unchanged; the
pick call counts in the question's budget; the run log counts the phase and the trace keeps, per part, the
expressions, the candidates, the options and the decision. Off, nothing changes. Invented data and questions only."""

from __future__ import annotations

import json

import answering.test_answering_pkg_b_off as pkg_b
import answering.test_answering_pkg_d1_off as pkg_d1
import answering.test_answering_pkg_d1p_off as d1p
import answering.test_understanding_call as call_tests
import pytest
from sql.test_sql_plan_d4 import _run_d4_e2e

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_periods import _LETTERS, _option_text, _shuffled, decide_periods
from genai_skopje.answering.understanding import Filter, Part, Period, Understanding
from genai_skopje.dataset import Question
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

LEXICON = load_lexicon()
PARKS = (b"park,district,benches,opened\nCity Park,Centar,12,2015-03-01\nGradski,Karposh,8,2015-06-10\n"
         b"Vodno,Centar,5,2016-01-20\nKej,Centar,3,2015-11-02\n")
CENTAR = {"column": "district", "value": "Centar"}


def _reading(*filters: dict) -> dict:
    return {"parts": [{"op": "COUNT", "measure": "parks", "entity": "park", "filters": [CENTAR, *filters],
                       "depends_on": []}], "answer_type": "count"}


def _run(tmp_path, text: str, replies: list[dict], *, answered: bool | None = True,
         **settings: object) -> tuple[dict, dict, dict | None, list]:
    trace = tmp_path / "trace.jsonl"
    code, preds, logs, bodies = _run_d4_e2e(
        tmp_path, "pp", [("parks.csv", PARKS, "SRC_P")], Question("q_pp", "c1", "parks", text, "", ("SRC_P",)),
        replies, sql_understand=True, sql_plan_execute=True, trace=True, trace_path=trace, **settings)
    assert answered is None or (code == 0) == answered
    line = next(entry for entry in logs if entry.get("type") == "answer")
    traced = json.loads(trace.read_text(encoding="utf-8").splitlines()[0]) if trace.is_file() else None
    return preds["q_pp"], line, traced, bodies


def test_a_sure_reading_replaces_an_unread_model_period_so_d4_runs(tmp_path) -> None:
    unread = {"column": "opened", "period": {"start": "the spring of 2015 on", "end": ""}, "comparator": ">="}
    text = "How many parks in Centar opened since March 2015?"

    pred, line, traced, bodies = _run(tmp_path, text, [_reading(unread), {"action": "answer", "text": "3 parks."}],
                                      sql_program_periods=True)

    counters = line["counters"]
    assert pred["answer"] == "3 parks." and counters["d4_executed"] == 1
    assert "period_program" in counters["understand_marks"] and "period_unread" not in counters["understand_marks"]
    assert (counters["period_calls"], counters["period_tokens"], counters["period_failures"]) == (0, 0, [])
    assert counters["period_decisions"] == ["program"] and len(bodies) == 2
    opened = traced["understanding"]["parts"][0]["filters"][1]
    assert (opened["value"], opened["comparator"]) == ("2015-03-01", ">=")
    part = traced["periods"]["parts"][0]
    assert part["expressions"] == [{"text": "since March 2015", "kind": "month", "bound": "start_inclusive",
                                    "readings": [["2015-03-01", None]]}]
    assert part["candidates"] == [{"by": "program", "period": ["2015-03-01", None]}]
    assert part["model"] == "unread" and part["decision"] == "program" and part["options"] == []
    assert part["chosen"] == {"by": "program", "period": ["2015-03-01", None]}


def test_off_the_same_run_keeps_the_model_s_period_and_d4_falls_back(tmp_path) -> None:
    unread = {"column": "opened", "period": {"start": "the spring of 2015 on", "end": ""}, "comparator": ">="}
    text = "How many parks in Centar opened since March 2015?"

    # Without D4 the SQL turns get replies this test does not script, so the question ends unanswered, as today.
    _, line, traced, _ = _run(tmp_path, text, [_reading(unread), {"action": "answer", "text": "3 parks."}],
                              answered=False)

    counters = line["counters"]
    assert "period_unread" in counters["understand_marks"] and counters["d4_executed"] == 0
    assert not any(name.startswith("period_") for name in counters) and "periods" not in traced


def test_two_readings_go_to_one_pick_call_within_the_question_s_budget(tmp_path) -> None:
    text = "How many parks in Centar opened until 2015?"
    year = {"column": "opened", "period": {"start": "2015", "end": "2015"}}
    reading = Understanding((Part("COUNT", "parks", "park", filters=(Filter("opened", "", Period("2015", "2015")),)),),
                            "count")
    item = decide_periods(reading, text, "", LEXICON, part_words=load_answering_settings().expected_answer_part_words)
    options = _shuffled("q_pp", item[0])
    letter = next(_LETTERS[index] for index, choice in enumerate(options)
                  if _option_text(choice) == "up to 2015-12-31 (no start)")

    pred, line, traced, bodies = _run(tmp_path, text, [_reading(year), {"1": letter},
                                                       {"action": "answer", "text": "2 parks."}],
                                      sql_program_periods=True)

    counters = line["counters"]
    assert pred["answer"] == "2 parks." and counters["d4_executed"] == 1 and line["calls"] == 3
    assert counters["period_calls"] == 1 and counters["period_decisions"] == ["pick"]
    assert "period_picked" in counters["understand_marks"]
    assert bodies[1]["think"] is False and "Part 1 (COUNT parks)" in bodies[1]["messages"][1]["content"]
    part = traced["periods"]["parts"][0]
    assert part["pick"] == letter and part["decision"] == "pick"
    assert [option["letter"] for option in part["options"]] == ["A", "B", "C"]
    assert {"by": "model", "period": ["2015-01-01", "2015-12-31"]} in [
        {key: value for key, value in option.items() if key != "letter"} for option in part["options"]]
    assert part["chosen"] == {"by": "program", "period": [None, "2015-12-31"]}
    opened = traced["understanding"]["parts"][0]["filters"][1]
    assert (opened["column"], opened["value"], opened["comparator"]) == ("opened", "2015-12-31", "<=")
    assert traced["periods"]["calls"] == 1


@pytest.mark.parametrize("name", sorted(pkg_d1.BASE))
def test_guard_on_without_the_understanding_phase_changes_nothing(tmp_path, fake: FakeServer, name: str) -> None:
    assert pkg_b.digest(tmp_path / "b", fake, name, sql_understand=False, sql_share_denominator_fix=False,
                        sql_program_periods=True) == pkg_d1.BASE[name]


def test_guard_off_the_single_mode_bodies_stay_bit_for_bit(tmp_path, fake: FakeServer) -> None:
    pred, line, bodies = call_tests._run(tmp_path / "single", fake, call_tests._sql(call_tests.READING),
                                         *call_tests.SQL_REPLIES, sql_understand=True, understand_mode="single",
                                         sql_empty_diagnose=False, sql_share_denominator_fix=False,
                                         sql_program_periods=False)

    payload = {"bodies": bodies, "pred": pred,
               "line": {key: line.get(key) for key in ("status", "calls", "tokens", "counters", "hashes")}}
    assert d1p._sha256_json(payload) == d1p.SINGLE_FULL_BODY_DIGEST


def test_on_a_reading_the_program_agrees_with_sends_the_same_bodies(tmp_path, fake: FakeServer) -> None:
    common = {"sql_understand": True, "understand_mode": "single", "sql_empty_diagnose": False,
              "sql_share_denominator_fix": False}
    replies = (call_tests._sql(call_tests.READING), *call_tests.SQL_REPLIES)

    _, off_line, off_bodies = call_tests._run(tmp_path / "off", fake, *replies, **common)
    _, on_line, on_bodies = call_tests._run(tmp_path / "on", fake, *replies, **common, sql_program_periods=True)

    assert on_bodies == off_bodies and on_line["calls"] == off_line["calls"]
    assert on_line["counters"]["period_decisions"] == ["agree"]


def test_the_sql_route_reads_only_the_plausible_years_of_the_settings(tmp_path) -> None:
    _, line, _, _ = _run(tmp_path, "How many parks in Centar opened in 1850?",
                         [_reading(), {"action": "answer", "text": "0 parks."}], answered=None,
                         sql_program_periods=True)

    assert line["counters"]["period_decisions"] == ["none"]
