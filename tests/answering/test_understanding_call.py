"""Call 1 of the staged answer (package D1, 25.11.2026): with sql_understand on, the SQL route first asks the model,
without thinking and within understand_max_tokens, to read the question into the JSON of roles, with the date notes
and the Context's conventions; a reply cut at its limit or not that JSON is asked again, at most
understand_max_attempts calls. Every call counts in the question's budget, outside the fallback's reserve. When every
attempt fails the route goes on as without it. Invented sources and questions; the model is the fake server."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.config import load_answering_settings, load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.budget import check_run_log
from genai_skopje.config import ConfigError
from genai_skopje.dataset import Question, Source
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture

PERMITS = b"permit,district,issued,area\nP1,Centar,13/2/2008,120\nP2,Aerodrom,1/3/2008,80\nP3,Centar,25/12/2009,40\n"
QUESTION = "How many permits were issued in Centar in February 2008?"
CONTEXT = "Round to 2 decimals. Dates are day-first."
READING = {"parts": [{"op": "COUNT", "measure": "permits", "entity": "permit",
                      "filters": [{"column": "district", "value": "Centar"},
                                  {"column": "issued", "period": {"start": "February 2008", "end": "February 2008"}}]}],
           "answer_type": "count", "decimals": None}
QUERY = "SELECT COUNT(*) AS n FROM permits WHERE district = 'Centar' AND issued_iso LIKE '2008-02-%'"
ANSWER = "1 permit was issued in Centar in February 2008."


def _sql(payload: dict) -> Reply:
    return chat(json.dumps(payload, ensure_ascii=False))


SQL_REPLIES = (_sql({"action": "sql", "query": QUERY}), _sql({"action": "answer", "text": ANSWER}))


def _run(tmp_path: Path, fake: FakeServer, *replies: Reply, question: str = QUESTION,
         **answering: object) -> tuple[dict, dict, list[dict]]:
    """The prediction and the answer line of the question with the SQL agent, and the body of each chat."""
    data_dir, out_dir = tmp_path / "data", tmp_path / "out"
    full = data_dir / "sources" / "permits.csv"
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(PERMITS)
    source = Source("S_PM", "sources/permits.csv", "test", "permits.csv", "pub", "CC0", len(PERMITS),
                    hashlib.sha256(PERMITS).hexdigest())
    ready(fake, *replies)
    before = len(fake.bodies("/api/chat"))
    settings = run_settings(fake.url, agent=True, sql_agent=True, sql_think=False, **answering)
    inputs = RunInputs(data_dir, tmp_path / "cache", {"S_PM": source}, settings, load_prompts(), "a" * 40, "gpu", "p")
    code = run_questions([Question("q1", "c1", "permits", question, CONTEXT, ("S_PM",))], inputs,
                         ModelServer(settings.model), out_dir / "run.jsonl", out_dir / "predictions.json",
                         io.StringIO(), sleep=lambda _s: None)
    assert code == 0
    assert check_run_log(out_dir / "run.jsonl") == []
    preds = json.loads((out_dir / "predictions.json").read_text(encoding="utf-8"))
    lines = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    return preds["q1"], next(entry for entry in lines if entry["type"] == "answer"), fake.bodies("/api/chat")[before:]


def _understanding(body: dict) -> bool:
    return "analytical roles" in body["messages"][0]["content"]


def test_the_reading_at_the_first_try_is_one_call_without_thinking_before_the_sql_turns(tmp_path: Path,
                                                                                        fake: FakeServer) -> None:
    pred, line, bodies = _run(tmp_path, fake, _sql(READING), *SQL_REPLIES, sql_understand=True)

    first = bodies[0]
    assert _understanding(first) and not any(_understanding(body) for body in bodies[1:])
    assert first["think"] is False
    assert first["options"]["num_predict"] == 600
    assert first["format"]["properties"]["parts"]["items"]["properties"]["op"]["enum"][0] == "COUNT"
    user = first["messages"][1]["content"]
    assert QUESTION in user and CONTEXT in user
    assert "rounding=2 decimals" in user
    assert "COUNT: how many, number of, count" in user and "Attempt 1 of 3" in user
    assert pred["answer"] == ANSWER
    assert line["calls"] == 3
    counters = line["counters"]
    assert (counters["understand_calls"], counters["understand_ok"], counters["understand_failures"]) == (1, 1, [])
    assert counters["understand_tokens"] == 20
    assert counters["agent_calls"] == 3


def test_the_program_corrects_the_reading_and_logs_its_marks(tmp_path: Path, fake: FakeServer) -> None:
    # A month of another year in words goes to ISO; no note on the period of the question ("in February 2008") reaches
    # the SQL turns (the owner's decision of 26.11.2026, review 6 of D1).
    other_year = {"parts": [{"op": "SUM", "measure": "permits", "entity": "permit",
                             "filters": [{"column": "issued",
                                          "period": {"start": "February 2009", "end": "February 2009"}}]}],
                  "answer_type": "count"}
    _, line, bodies = _run(tmp_path, fake, _sql(other_year), *SQL_REPLIES, sql_understand=True)

    assert line["counters"]["understand_marks"] == ["period_iso"]
    assert "from 2009-02-01 to 2009-02-28" in bodies[1]["messages"][1]["content"]
    assert not any("the question says" in body["messages"][1]["content"] for body in bodies[1:])


def test_no_reading_logs_no_marks(tmp_path: Path, fake: FakeServer) -> None:
    _, line, _ = _run(tmp_path, fake, chat("no"), *SQL_REPLIES, sql_understand=True, understand_max_attempts=1)

    assert line["counters"]["understand_marks"] == []


def test_the_sql_turns_get_the_understanding_block_with_the_bound_values(tmp_path: Path, fake: FakeServer) -> None:
    reading = {"parts": [{"op": "COUNT", "measure": "permits", "entity": "permit",
                          "filters": [{"column": "district", "value": "centar"},
                                      {"column": "issued", "period": {"start": "2009-02-01", "end": "2009-02-01"}},
                                      {"column": "zone", "value": "Gazi Baba"}]}],
               "answer_type": "count"}
    # Without the Expected answer line of package B2 the block keeps its Answer type (decision of 29.11.2026).
    _, line, bodies = _run(tmp_path, fake, _sql(reading), *SQL_REPLIES, sql_understand=True,
                           expected_answer_type=False)

    turns = [body["messages"][1]["content"] for body in bodies[1:]]
    block = "\n".join([
        "Understanding of the question (read by the model, checked by the program; use the exact columns and values):",
        "(1) COUNT of permits (permit)",
        "    - permits.district = 'Centar'",
        "    - permits.issued_iso from 2009-02-01 to 2009-02-01 (both included)",
        "    - \"zone\" (no column found) = \"Gazi Baba\" (no such value found in the data)",
        "Order of the answer: (1)",
        "Answer type: count"])
    assert all(block in turn for turn in turns)
    assert all(turn.index(block) < turn.index("All sources of this question:") for turn in turns)
    assert line["counters"]["understand_bindings"] == ["column_bound", "value_bound", "column_bound",
                                                       "column_unknown", "value_unknown"]


def test_no_reading_gives_no_block_and_no_bindings(tmp_path: Path, fake: FakeServer) -> None:
    _, line, bodies = _run(tmp_path, fake, chat("no"), *SQL_REPLIES, sql_understand=True, understand_max_attempts=1)

    assert not any("Understanding of the question" in body["messages"][1]["content"] for body in bodies)
    assert line["counters"]["understand_bindings"] == []


def test_the_cap_of_the_call_follows_its_setting(tmp_path: Path, fake: FakeServer) -> None:
    _, _, bodies = _run(tmp_path, fake, _sql(READING), *SQL_REPLIES, sql_understand=True,
                        understand_max_tokens=300)

    assert bodies[0]["options"]["num_predict"] == 300


def test_a_full_date_of_the_question_is_in_the_notes_before_the_call(tmp_path: Path, fake: FakeServer) -> None:
    _, _, bodies = _run(tmp_path, fake, _sql(READING), *SQL_REPLIES, sql_understand=True,
                        question="How many permits were issued in Centar on 13 February 2008?")

    assert _understanding(bodies[0])
    assert "2008-02-13 = 20080213, Wednesday" in bodies[0]["messages"][1]["content"]


def test_a_reply_cut_at_its_cap_is_asked_again(tmp_path: Path, fake: FakeServer) -> None:
    cut = Reply(chat_body('{"parts": [{"op": "COUNT", "measure": "permits permits permits', eval_count=600,
                          prompt_eval_count=900, done_reason="length"))
    pred, line, bodies = _run(tmp_path, fake, cut, _sql(READING), *SQL_REPLIES, sql_understand=True)

    assert [_understanding(body) for body in bodies] == [True, True, False, False]
    again = bodies[1]["messages"][1]["content"]
    assert "Attempt 2 of 3. The problem of the previous reply: length" in again
    counters = line["counters"]
    assert (counters["understand_calls"], counters["understand_ok"]) == (2, 1)
    assert counters["understand_failures"] == ["length"]
    assert counters["understand_tokens"] == 620
    assert pred["answer"] == ANSWER


def test_three_failures_give_no_reading_and_the_route_runs_as_without_it(tmp_path: Path, fake: FakeServer) -> None:
    failures = (chat("The question counts permits."), Reply(chat_body("{", eval_count=600, done_reason="length")),
                _sql({"parts": [{"op": "MEDIAN", "measure": "a", "entity": "b"}], "answer_type": "count"}))
    pred, line, bodies = _run(tmp_path / "on", fake, *failures, *SQL_REPLIES, sql_understand=True)
    off_pred, off_line, off_bodies = _run(tmp_path / "off", fake, *SQL_REPLIES, sql_understand=False)

    assert [_understanding(body) for body in bodies] == [True, True, True, False, False]
    assert "Attempt 3 of 3. The problem of the previous reply: length" in bodies[2]["messages"][1]["content"]
    assert [body["messages"] for body in bodies[3:]] == [body["messages"] for body in off_bodies]
    assert pred == off_pred
    counters = line["counters"]
    assert (counters["understand_calls"], counters["understand_ok"]) == (3, 0)
    assert counters["understand_failures"] == ["not_json", "length", "bad_op"]
    assert line["calls"] == off_line["calls"] + 3
    assert {key: value for key, value in counters.items() if not key.startswith(("understand_", "agent_"))} == {
        key: value for key, value in off_line["counters"].items() if not key.startswith("agent_")}


def test_the_attempts_follow_their_setting(tmp_path: Path, fake: FakeServer) -> None:
    pred, line, bodies = _run(tmp_path, fake, chat("no"), *SQL_REPLIES, sql_understand=True,
                              understand_max_attempts=1)

    assert [_understanding(body) for body in bodies] == [True, False, False]
    assert "Attempt 1 of 1" in bodies[0]["messages"][1]["content"]
    assert line["counters"]["understand_failures"] == ["not_json"]
    assert pred["answer"] == ANSWER


def test_a_refused_request_ends_the_phase_and_the_route_goes_on(tmp_path: Path, fake: FakeServer) -> None:
    refused = Reply({"error": "bad request"}, 400)
    pred, line, bodies = _run(tmp_path, fake, refused, *SQL_REPLIES, sql_understand=True)

    assert [_understanding(body) for body in bodies] == [True, False, False]
    assert line["counters"]["understand_failures"] == ["request_error"]
    assert line["counters"]["understand_calls"] == 1
    assert pred["answer"] == ANSWER


def test_a_reply_that_is_not_done_is_asked_again(tmp_path: Path, fake: FakeServer) -> None:
    broken = Reply(chat_body("{}", done=False))
    _, line, bodies = _run(tmp_path, fake, broken, _sql(READING), *SQL_REPLIES, sql_understand=True)

    assert [_understanding(body) for body in bodies] == [True, True, False, False]
    assert line["counters"]["understand_failures"] == ["protocol_error"]
    assert line["counters"]["understand_ok"] == 1


def test_a_budget_too_small_for_the_call_sends_none(tmp_path: Path, fake: FakeServer) -> None:
    # 12,000 tokens with 11,900 kept for the fallback leave 100, under min_call_tokens (128): no call of the agent.
    _, line, bodies = _run(tmp_path, fake, chat(json.dumps({"answer": "x", "citations": [], "requests": []})),
                           sql_understand=True, fallback_reserve_tokens=11_900)

    assert not any(_understanding(body) for body in bodies)
    counters = line["counters"]
    assert (counters["understand_calls"], counters["understand_ok"], counters["understand_tokens"]) == (0, 0, 0)
    assert counters["understand_failures"] == ["no_room"]


def test_guard_with_the_switch_off_there_is_no_call_and_no_counter(tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: off, the route has no understanding call and logs none of its counters.
    _, line, bodies = _run(tmp_path, fake, *SQL_REPLIES)

    assert not any(_understanding(body) for body in bodies)
    assert not any(key.startswith("understand_") for key in line["counters"])


def test_the_switch_is_off_by_default_and_its_limits_are_checked(tmp_path: Path) -> None:
    settings = load_answering_settings()
    assert (settings.sql_understand, settings.understand_max_tokens, settings.understand_max_attempts) == (False, 600,
                                                                                                          3)
    for text, error in (("sql_understand = 1", "must be true or false"),
                        ("understand_max_attempts = 4", "must be at most 3"),
                        ("understand_max_attempts = 0", "must be above 0"),
                        ("understand_max_tokens = 12001", "at most 12000")):
        path = tmp_path / "config.local.toml"
        path.write_text(f"[answering]\n{text}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match=error):
            load_answering_settings(path)


def test_the_understanding_prompts_count_in_the_hash_only_when_the_phase_can_run(tmp_path: Path) -> None:
    hashes = {"system": "a" * 64, "sql_system": "1" * 64, "sql_turn": "2" * 64, "understand_system": "3" * 64,
              "understand": "4" * 64}
    path = tmp_path / "config.local.toml"
    found = {}
    for name, text in (("off", "sql_understand = false"), ("on", "sql_understand = true"),
                       ("dsl", "sql_understand = true\nsql_agent = false")):
        path.write_text(f"[answering]\nagent = true\n{text}\n", encoding="utf-8")
        found[name] = set(load_run_settings(path).prompt_hashes(hashes))

    assert found["off"] == {"system", "sql_system", "sql_turn"}
    # With the SHA256 of the lexicon (step 7).
    assert found["on"] == {"system", "sql_system", "sql_turn", "understand_system", "understand", "understand_lexicon"}
    assert found["dsl"] == {"system"}
