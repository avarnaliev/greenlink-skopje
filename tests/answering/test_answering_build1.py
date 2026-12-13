"""Build 1 (28.11.2026): packages D1 and B2 together. With sql_understand on and expected_answer_parts on, the SQL turns
get one line of the answer type: the "Expected answer" line of B2 whenever it has one, with what it asks beyond a type
(the type of every part, the values that support a yes/no and what a following request asks for), and the "Understanding
of the question" block (D1) without its "Answer type" line; with no line of B2 the block keeps it (decision of
29.11.2026). Invented sources and questions; the model is the fake server."""

import json
from pathlib import Path

import pytest

from answering.answerfixtures import chat
from answering.test_understanding_call import _run
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

TWO_PARTS = "How many permits were issued in Centar and what percentage of all permits is that?"
READING = {"parts": [{"op": "COUNT", "measure": "permits", "entity": "permit",
                      "filters": [{"column": "district", "value": "Centar"}]},
                     {"op": "SHARE", "measure": "permits", "entity": "permit", "part": "1", "whole": "all permits",
                      "depends_on": [1]}],
           "answer_type": "percentage", "decimals": 2}
QUERY = ("SELECT COUNT(*) AS n, COUNT(*) * 100.0 / (SELECT COUNT(*) FROM permits) AS pct FROM permits "
         "WHERE district = 'Centar'")
ANSWER = "2 permits, 66.67 % of all permits."
EXPECTED = "\nExpected answer: integer count; percentage with 2 decimals\n"
BLOCK = "Understanding of the question (read by the model, checked by the program; use the exact columns and values):"


def _replies() -> tuple:
    return tuple(chat(json.dumps(payload)) for payload in
                 (READING, {"action": "sql", "query": QUERY}, {"action": "answer", "text": ANSWER}))


YES_NO = "Were any permits issued in Centar? Give the total area."
YES_NO_READING = {"parts": [{"op": "COUNT", "measure": "permits", "entity": "permit",
                             "filters": [{"column": "district", "value": "Centar"}]}],
                  "answer_type": "yes_no"}
YES_NO_LINE = "Expected answer: yes/no, with the values that support it, plus the total area"


def _type_lines(turn: str) -> list[str]:
    return [line for line in turn.splitlines() if line.startswith(("Expected answer:", "Answer type:"))]


@pytest.mark.parametrize(("question", "reading", "expected"), [
    (TWO_PARTS, READING, EXPECTED.strip()),
    (YES_NO, YES_NO_READING, YES_NO_LINE),
], ids=["parts", "yes_no"])
def test_with_a_reading_the_sql_turns_get_one_answer_type_that_of_b2_and_the_block_without_its_answer_type(
        tmp_path: Path, fake: FakeServer, question: str, reading: dict, expected: str) -> None:
    replies = (chat(json.dumps(reading)), *_replies()[1:])
    pred, line, bodies = _run(tmp_path, fake, *replies, question=question, sql_understand=True)

    turns = [body["messages"][1]["content"] for body in bodies[1:]]
    assert pred["answer"] == ANSWER and len(turns) == 2
    assert all(BLOCK in turn and "Order of the answer: (1)" in turn for turn in turns)
    assert [_type_lines(turn) for turn in turns] == [[expected]] * 2
    assert line["counters"]["understand_ok"] == 1


def test_guard_with_a_reading_and_no_line_of_b2_the_block_keeps_its_answer_type(
        tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with expected_answer_type false B2 has no line, so the one line is the block's Answer type.
    pred, _, bodies = _run(tmp_path, fake, *_replies(), question=TWO_PARTS, sql_understand=True,
                           expected_answer_type=False)

    turns = [body["messages"][1]["content"] for body in bodies[1:]]
    assert pred["answer"] == ANSWER and len(turns) == 2
    assert all(BLOCK in turn for turn in turns)
    assert [_type_lines(turn) for turn in turns] == [["Answer type: percentage with 2 decimals"]] * 2


def test_guard_without_a_reading_the_sql_turns_keep_the_expected_answer_of_every_part(
        tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: when every attempt of the understanding fails, the one line is that of B2.
    pred, line, bodies = _run(tmp_path, fake, chat("no"), *_replies()[1:], question=TWO_PARTS, sql_understand=True,
                              understand_max_attempts=1)

    turns = [body["messages"][1]["content"] for body in bodies[1:]]
    assert pred["answer"] == ANSWER and len(turns) == 2
    assert all(BLOCK not in turn for turn in turns)
    assert [_type_lines(turn) for turn in turns] == [[EXPECTED.strip()]] * 2
    assert line["counters"]["understand_ok"] == 0


def test_guard_without_understanding_the_sql_turns_keep_the_expected_answer_of_every_part(
        tmp_path: Path, fake: FakeServer) -> None:
    # Guard test: with sql_understand false the prompt is that of B2 alone.
    pred, _, bodies = _run(tmp_path, fake, *_replies()[1:], question=TWO_PARTS)

    turns = [body["messages"][1]["content"] for body in bodies]
    assert pred["answer"] == ANSWER
    assert all(EXPECTED in turn and BLOCK not in turn for turn in turns)
