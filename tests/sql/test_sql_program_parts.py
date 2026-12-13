"""The program's parts on the SQL route (phases 2 and 3, experiment of 29.11.2026): with sql_program_parts on and the
single understanding call, the program's parts go to that call and its reading keeps them; the run log counts the
phases and the trace keeps their candidates and choices and the answer type of each part. Off, the route is that of
the base (cb272d6). Invented data and questions only."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from sql.test_sql_plan_d4 import _run_d4_e2e

import answering.test_answering_pkg_b_off as pkg_b
from answering.answerfixtures import run_settings
from genai_skopje.answering.config import program_parts_run
from genai_skopje.answering.program_parts import option_letters
from genai_skopje.dataset import Question
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

PARKS = (b"park,district,benches,opened\nCity Park,Centar,12,2015-03-01\nGradski,Karposh,8,2015-06-10\n"
         b"Vodno,Centar,5,2016-01-20\nKej,Centar,3,2015-11-02\n")
READING = {"parts": [{"op": "COUNT", "measure": "parks", "entity": "park",
                      "filters": [{"column": "district", "value": "Centar"},
                                  {"column": "opened", "period": {"start": "2015", "end": "2015"}}],
                      "depends_on": []}], "answer_type": "count"}
# Computed at cb272d6, the base of the experiment, by package B's digest() with the understanding call on, and with
# D4 on too.
BASE = {
    ("understand", "count_and_share_of_a_whole"): "84c925f281d088bbefba8d2e0e59a7dde75bdb5aa5ebad12c7ca047f7ca517ef",
    ("understand", "dates_typo_share_give_up"): "ab51f4a961c92e9cdaf7e56d1c7bd96d6bb82a646cc3c1e30171359da213c60a",
    ("understand", "fraction_for_a_count"): "177a5adeac6ff5cb9f7bf88e3fc9cd68fc83cf4aba3d0d59681a8e5e8cd3c81f",
    ("understand", "number_computed_in_text"): "5d41a2510558b9003aac01b05060b15b1db1f6cbefa29e6d8f492a9928410cf0",
    ("d4", "count_and_share_of_a_whole"): "d6ae3b3bfb639e0dce1cc2317bd02822a939463313b20cd062fbf89f900cd967",
    ("d4", "dates_typo_share_give_up"): "78f8a8b92ce79eea67c91c6f9596a3262113a1f8b67c7b32bdd4af80799ee630",
    ("d4", "fraction_for_a_count"): "f628c0d03dc2ed3d147b90878a86ee787a276293b5533f0063d42dcfb712c66d",
    ("d4", "number_computed_in_text"): "db5ad183109a69dd053b185e667198c63e1c98ca20fc5ab56702aeee1dfb5a3f",
}
MODES = {"understand": {"sql_understand": True}, "d4": {"sql_understand": True, "sql_plan_execute": True}}
COUNTERS = ("p2_calls", "p2_certain", "p3_calls", "p3_certain", "p23_mismatch", "p23_again_calls")


@pytest.mark.parametrize(("mode", "name"), sorted(BASE))
def test_guard_with_the_switch_off_the_route_is_that_of_the_base(tmp_path: Path, fake: FakeServer, mode: str,
                                                                 name: str) -> None:
    # Guard test: with sql_program_parts = false nothing differs from cb272d6.
    assert pkg_b.digest(tmp_path, fake, name, sql_program_parts=False, **MODES[mode]) == BASE[(mode, name)]


@pytest.mark.parametrize("name", sorted(pkg_b.SCENARIOS))
def test_with_the_switch_on_each_scenario_differs(tmp_path: Path, fake: FakeServer, name: str) -> None:
    found = pkg_b.seen(tmp_path, fake, name, sql_program_parts=True, **MODES["understand"])

    assert "The program read the question as" in found or "p2_calls" in found


def test_the_phases_run_only_with_the_single_understanding_call() -> None:
    on = run_settings(agent=True, sql_agent=True, sql_understand=True, sql_program_parts=True).answering

    assert program_parts_run(on) is True
    assert program_parts_run(replace(on, understand_mode="subphases")) is False
    assert program_parts_run(replace(on, sql_understand=False)) is False
    assert program_parts_run(replace(on, sql_program_parts=False)) is False


def _run(tmp_path: Path, text: str, replies: list[dict], **settings: object) -> tuple[dict, dict, list[dict]]:
    code, _, logs, bodies = _run_d4_e2e(
        tmp_path, "pp", [("parks.csv", PARKS, "SRC_P")], Question("q_pp", "c1", "parks", text, "", ("SRC_P",)),
        replies, trace=True, trace_path=tmp_path / "trace.jsonl",
        **({"sql_understand": True, "sql_program_parts": True} | settings))
    # A question of two parts may end without a supported answer here: only its reading and counters are read.
    assert code in (0, 1)
    counters = next(e for e in logs if e.get("type") == "answer")["counters"]
    line = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0])
    return counters, line, bodies


def _understanding(body: dict) -> bool:
    return "analytical roles" in body["messages"][0]["content"]


def test_a_certain_question_sends_no_extra_call_and_hands_its_part_to_the_understanding_call(tmp_path: Path) -> None:
    counters, line, bodies = _run(tmp_path, "How many parks in Centar opened in 2015?",
                                  [READING, {"action": "answer", "text": "2 parks."}], sql_plan_execute=True)

    chats = [body for body in bodies if "messages" in body]
    assert _understanding(chats[0])
    assert 'The program read the question as 1 part(s)' in chats[0]["messages"][1]["content"]
    assert '1) "How many parks in Centar opened in 2015?" -> count, op COUNT' in chats[0]["messages"][1]["content"]
    assert {key: counters[key] for key in COUNTERS} == {"p2_calls": 0, "p2_certain": 1, "p3_calls": 0,
                                                       "p3_certain": 1, "p23_mismatch": 0, "p23_again_calls": 0}
    assert "p23_pick_calls" not in counters
    assert counters["d4_executed"] == 1
    assert line["program_parts"]["phase2"]["chosen"] == 1
    assert line["program_parts"]["phase3"]["decision"] == [{"part": 1, "op": "COUNT", "by": "program"}]
    assert line["program_parts"].get("path") == "order"
    assert [part["answer_type"] for part in line["understanding"]["parts"]] == ["count"]
    assert line["understanding"]["answer_type"] == "count"


def test_a_reply_with_another_count_of_parts_is_asked_again_and_a_second_reading_in_order_is_taken(
        tmp_path: Path) -> None:
    again = {"parts": [{"op": "COUNT", "measure": "parks", "entity": "park"},
                       {"op": "SHARE", "measure": "share in Centar", "entity": "park"}], "answer_type": "count"}
    counters, line, bodies = _run(tmp_path, "How many parks opened in 2015, and what share of them are in Centar?",
                                  [READING, again, {"action": "answer", "text": "3 parks; 67 %."}])

    chats = [body for body in bodies if "messages" in body]
    assert _understanding(chats[0])
    assert _understanding(chats[1]) and "must return exactly these 2 parts" in chats[1]["messages"][1]["content"]
    assert counters["p23_mismatch"] == 1 and counters["p2_certain"] == 1 and counters["p23_again_calls"] == 1
    assert "pick" not in line["program_parts"] and line["program_parts"]["again"]["aligned"]
    assert line["program_parts"].get("path") == "again"
    parts = line["understanding"]["parts"]
    assert [(part["op"], part["answer_type"]) for part in parts] == [("COUNT", "count"), ("SHARE", "percentage")]
    assert parts[0]["measure"] == "parks"
    assert line["understanding"]["answer_type"] == "count"


def test_an_open_split_is_chosen_by_the_model_before_the_understanding_call(tmp_path: Path) -> None:
    letter = option_letters("q_pp:p2", 2)[0]
    counters, line, bodies = _run(tmp_path, "How many parks are in Centar? Give the count.",
                                  [{"choice": letter}, READING, {"action": "answer", "text": "3 parks."}])

    chats = [body for body in bodies if "messages" in body]
    assert "The parts of an answer" in chats[0]["messages"][0]["content"] and _understanding(chats[1])
    assert chats[0]["options"]["num_predict"] == 160 and chats[0]["think"] is False
    assert counters["p2_calls"] == 1 and counters["p2_certain"] == 0
    assert line["program_parts"]["phase2"]["choice"] == letter
    assert line["program_parts"]["phase2"]["chosen"] == 1
    assert len(line["program_parts"]["phase2"]["candidates"]) == 2


def test_with_the_switch_off_the_log_has_no_counters_of_the_phases(tmp_path: Path) -> None:
    counters, line, _ = _run(tmp_path, "How many parks in Centar opened in 2015?",
                             [READING, {"action": "answer", "text": "2 parks."}], sql_plan_execute=True,
                             sql_program_parts=False)

    assert not any(key in counters for key in COUNTERS) and "program_parts" not in line
    # Review 1 of phases 2-3: no empty type of a part in the trace either.
    assert all("answer_type" not in part for part in line["understanding"]["parts"])
