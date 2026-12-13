"""The calls of phases 2 and 3 (experiment of 29.11.2026): a certain split or op needs no call; otherwise one call, and
one retry, lets the model choose among the program's candidates by letter (shuffled by the question's id) or "none",
without thinking, within program_parts_max_tokens and the question's budget. Invented questions; the model is the fake
server."""

import json

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_parts import PartsLimits, PartWords, option_letters, read_parts
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import QuestionBudget
from genai_skopje.dataset import Question
from genai_skopje.model.server import ModelServer, ServerUnavailable
from genai_skopje.sql.agent import _room
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture

LEXICON = load_lexicon()
PROMPTS = load_prompts()
LIMITS = PartsLimits(attempts=2, max_tokens=160, most=3)
CERTAIN = "How many benches are in the riverside park?"
TWO_SPLITS = "How many kiosks are open? Give the count."
TWO_OPS = "What is the average of the highest readings?"
BOTH = "Which park has the most benches and how many does it have?"


def _reply(payload: dict) -> Reply:
    return chat(json.dumps(payload))


def _read(fake: FakeServer, text: str, *replies: Reply, qid: str = "q1", max_calls: int = 10,
          limits: PartsLimits = LIMITS, reserve_tokens: int = 3072):
    ready(fake, *replies)
    before = len(fake.bodies("/api/chat"))
    settings = run_settings(fake.url, model={"transport_retries": 0}, max_calls_per_question=max_calls,
                            fallback_reserve_tokens=reserve_tokens)
    budget = QuestionBudget(qid, settings.max_calls, settings.model.max_tokens)
    parts, counters, trace = read_parts(
        Question(qid, "c1", "parks", text, "", ()), LEXICON, PartWords.from_settings(settings.answering), PROMPTS,
        ModelServer(settings.model), budget, room=lambda cap: _room(budget, settings, cap)(), limits=limits,
        packing=settings.packing, sleep=lambda _s: None)
    return parts, counters, trace, fake.bodies("/api/chat")[before:]


def _letter(qid: str, phase: str, count: int, index: int) -> str:
    return option_letters(f"{qid}:{phase}", count)[index]


def test_a_certain_split_with_certain_ops_needs_no_call(fake: FakeServer) -> None:
    parts, counters, trace, bodies = _read(fake, CERTAIN)

    assert bodies == []
    assert [(part.answer_type, part.op) for part in parts] == [("count", "COUNT")]
    assert counters.counters() == {"p2_calls": 0, "p2_certain": 1, "p3_calls": 0, "p3_certain": 1,
                                   "p23_mismatch": 0, "p23_again_calls": 0}
    assert trace["phase2"]["certain"] is True and trace["phase2"]["chosen"] == 1
    assert trace["phase3"]["decision"] == [{"part": 1, "op": "COUNT", "by": "program"}]


def test_the_model_chooses_among_the_candidate_splits_by_letter(fake: FakeServer) -> None:
    choice = _letter("q1", "p2", 2, 1)
    parts, counters, trace, bodies = _read(fake, TWO_SPLITS, _reply({"choice": choice}))

    assert len(bodies) == 1
    body = bodies[0]
    assert body["think"] is False and body["options"]["num_predict"] == 160
    assert sorted(body["format"]["properties"]["choice"]["enum"]) == ["A", "B", "none"]
    assert "The parts of an answer" in body["messages"][0]["content"]
    user = body["messages"][1]["content"]
    assert TWO_SPLITS in user and f'{choice}) 2 parts: 1. "How many kiosks are open" -> count' in user
    assert [(part.span, part.op) for part in parts] == [("How many kiosks are open", "COUNT"),
                                                        ("Give the count.", "COUNT")]
    assert counters.counters() == {"p2_calls": 1, "p2_certain": 0, "p3_calls": 0, "p3_certain": 1,
                                   "p23_mismatch": 0, "p23_again_calls": 0}
    assert trace["phase2"]["choice"] == choice and trace["phase2"]["chosen"] == 2
    assert len(trace["phase2"]["candidates"]) == 2


def test_the_letters_are_shuffled_by_the_question_s_id_and_the_same_for_the_same_id() -> None:
    orders = {option_letters(f"q{number}:p2", 3) for number in range(20)}

    assert len(orders) > 1
    assert option_letters("q7:p2", 3) == option_letters("q7:p2", 3)
    assert sorted(option_letters("q7:p2", 3)) == ["A", "B", "C"]


def test_none_leaves_the_question_to_the_understanding_call_as_before(fake: FakeServer) -> None:
    parts, counters, trace, bodies = _read(fake, TWO_SPLITS, _reply({"choice": "none"}))

    assert parts is None and len(bodies) == 1
    assert counters.counters()["p2_calls"] == 1 and trace["phase2"]["chosen"] is None
    assert "phase3" not in trace


def test_an_invalid_reply_is_asked_again_with_its_problem(fake: FakeServer) -> None:
    choice = _letter("q1", "p2", 2, 0)
    parts, counters, trace, bodies = _read(fake, TWO_SPLITS, _reply({"choice": "Q"}), _reply({"choice": choice}))

    assert len(bodies) == 2 and "bad_choice" in bodies[1]["messages"][1]["content"]
    assert [part.span for part in parts] == ["How many kiosks are open? Give the count."]
    assert trace["phase2"]["failures"] == ["bad_choice"]


def test_two_invalid_replies_fall_back_to_the_understanding_call_as_before(fake: FakeServer) -> None:
    parts, counters, trace, bodies = _read(fake, TWO_SPLITS, _reply({"choice": "Q"}), chat("not json"))

    assert parts is None and len(bodies) == 2
    assert counters.counters()["p2_calls"] == 2
    assert trace["phase2"]["failures"][0] == "bad_choice" and len(trace["phase2"]["failures"]) == 2


def test_one_attempt_means_no_retry(fake: FakeServer) -> None:
    parts, _, _, bodies = _read(fake, TWO_SPLITS, _reply({"choice": "Q"}),
                                limits=PartsLimits(attempts=1, max_tokens=160, most=3))

    assert parts is None and len(bodies) == 1


def test_a_call_that_does_not_fit_the_budget_skips_the_phase(fake: FakeServer) -> None:
    # Three calls in all, all three kept for the fallback: no room for the choice.
    parts, counters, trace, bodies = _read(fake, TWO_SPLITS, max_calls=3)

    assert parts is None and bodies == []
    assert trace["phase2"]["failures"] == ["no_room"] and counters.counters()["p2_calls"] == 0


def test_a_refused_request_ends_the_phase(fake: FakeServer) -> None:
    parts, _, trace, bodies = _read(fake, TWO_SPLITS, Reply({"error": "bad request"}, 400))

    assert parts is None and len(bodies) == 1 and trace["phase2"]["failures"] == ["request_error"]


def test_an_unavailable_server_is_left_to_the_run(fake: FakeServer) -> None:
    with pytest.raises(ServerUnavailable):
        _read(fake, TWO_SPLITS, Reply({"error": "overloaded"}, 503))


def test_the_model_chooses_the_op_of_an_open_part_by_letter(fake: FakeServer) -> None:
    letter = _letter("q1", "p3:2", 2, 0)
    parts, counters, trace, bodies = _read(fake, BOTH, _reply({"choices": {"2": letter}}))

    assert len(bodies) == 1
    body = bodies[0]
    assert body["think"] is False and body["format"]["required"] == ["choices"]
    assert body["format"]["properties"]["choices"]["required"] == ["2"]
    user = body["messages"][1]["content"]
    assert "Part 2:" in user and "Part 1:" not in user
    assert [(part.answer_type, part.op) for part in parts] == [("text", "MAX"), ("count", "COUNT")]
    assert counters.counters() == {"p2_calls": 0, "p2_certain": 1, "p3_calls": 1, "p3_certain": 0,
                                   "p23_mismatch": 0, "p23_again_calls": 0}
    assert trace["phase3"]["proposals"] == [{"part": 1, "options": ["MAX"]}, {"part": 2, "options": ["COUNT", "MAX"]}]
    assert trace["phase3"]["decision"] == [{"part": 1, "op": "MAX", "by": "program"},
                                           {"part": 2, "op": "COUNT", "by": "model"}]


def test_none_for_a_part_leaves_its_op_open(fake: FakeServer) -> None:
    parts, _, trace, _ = _read(fake, TWO_OPS, _reply({"choices": {"1": "none"}}))

    assert [part.op for part in parts] == [""]
    assert trace["phase3"]["decision"] == [{"part": 1, "op": "", "by": "none"}]


def test_two_invalid_op_replies_leave_the_open_ops_open(fake: FakeServer) -> None:
    parts, counters, trace, bodies = _read(fake, BOTH, _reply({"choices": {}}), _reply({"choices": {"2": "Z"}}))

    assert len(bodies) == 2 and "bad_choice" in bodies[1]["messages"][1]["content"]
    assert [part.op for part in parts] == ["MAX", ""]
    assert counters.counters()["p3_calls"] == 2
    assert trace["phase3"]["failures"] == ["bad_choice", "bad_choice"]


def test_both_phases_may_call_once_each(fake: FakeServer) -> None:
    text = "What is the average of the highest readings? Give the count."
    parts, counters, _, bodies = _read(fake, text, _reply({"choice": _letter("q1", "p2", 2, 1)}),
                                       _reply({"choices": {"1": _letter("q1", "p3:1", 2, 0)}}))

    assert len(bodies) == 2
    assert counters.counters()["p2_calls"] == 1 and counters.counters()["p3_calls"] == 1
    assert len(parts) == 1


def test_no_split_of_an_empty_question_is_no_reading(fake: FakeServer) -> None:
    parts, _, trace, bodies = _read(fake, "  ")

    assert parts is None and bodies == [] and trace["phase2"]["candidates"] == []


def test_a_cut_reply_and_an_unfinished_reply_are_asked_again(fake: FakeServer) -> None:
    from model.fakeserver import chat_body

    cut = Reply(chat_body('{"choice": ', eval_count=160, done_reason="length"))
    unfinished = Reply(chat_body("{}", eval_count=10, done=False))
    for reply, code in ((cut, "length"), (unfinished, "protocol_error")):
        parts, _, trace, bodies = _read(fake, TWO_SPLITS, reply, _reply({"choice": _letter("q1", "p2", 2, 0)}))

        assert parts is not None and len(bodies) == 2 and trace["phase2"]["failures"] == [code]
        assert f"The problem of the previous reply: {code}." in bodies[1]["messages"][1]["content"]


def test_an_op_without_evidence_is_left_open_without_a_call(fake: FakeServer) -> None:
    # Review 1 of phases 2-3: no phrase means no certain VALUE; the understanding call chooses.
    parts, counters, trace, bodies = _read(fake, "What is the area of the lawn?")

    assert bodies == [] and [part.op for part in parts] == [""]
    assert trace["phase3"]["decision"] == [{"part": 1, "op": "", "by": "open"}]
    assert counters.counters()["p3_certain"] == 0 and counters.counters()["p3_calls"] == 0
