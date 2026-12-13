"""The pick of the program's periods (exp/p4, the owner's design of 29.11.2026): when a part has several readings, or
one the model's period contradicts, one call without thinking picks among them by letter, the letters shuffled by the
question's ID, "none" allowed; a reply that is no pick is asked again once. Without a pick the model's period stays
(period_ambiguous). Every call counts in the question's budget, outside the fallback's reserve. Invented questions;
the model is the fake server."""

import json
import re

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.config import load_answering_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_periods import KEPT, PICK, PROGRAM, settle_periods
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.understanding import Filter, Part, Understanding
from genai_skopje.budget import QuestionBudget
from genai_skopje.dataset import Question
from genai_skopje.model.server import ModelServer, ServerUnavailable
from genai_skopje.sql.agent import _room
from model.fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture

LEXICON = load_lexicon()
PROMPTS = load_prompts()
WORDS = load_answering_settings().expected_answer_part_words
UNTIL = "How many benches were painted until 2015?"


def _reading(*parts: Part) -> Understanding:
    return Understanding(parts or (Part("COUNT", "benches", "bench"),), "count")


def _settle(fake: FakeServer, *replies: Reply, question: str = UNTIL, reading: Understanding | None = None,
            qid: str = "q1", max_calls: int = 10, reserve_calls: int = 1, attempts: int = 2):
    ready(fake, *replies)
    before = len(fake.bodies("/api/chat"))
    settings = run_settings(fake.url, model={"transport_retries": 0}, max_calls_per_question=max_calls,
                            fallback_reserve_calls=reserve_calls)
    budget = QuestionBudget(qid, settings.max_calls, settings.model.max_tokens)
    cap = _room(budget, settings, settings.answering.program_periods_max_tokens)
    found = settle_periods(Question(qid, "c1", "benches", question, "", ()), reading or _reading(), (), LEXICON,
                           PROMPTS, ModelServer(settings.model), budget, cap=cap, attempts=attempts, part_words=WORDS,
                           packing=settings.packing, sleep=lambda _s: None)
    return (*found, fake.bodies("/api/chat")[before:], budget)


def _letter(body: dict, text: str, part: int = 1) -> str:
    """The letter the prompt gives the option of part `part` that reads `text`."""
    content = body["messages"][1]["content"]
    section = content[content.index(f"Part {part} ("):]
    section = section.split("\n\n", 1)[0]
    found = re.search(rf"^([A-Z]): {re.escape(text)}$", section, re.MULTILINE)
    assert found is not None, content
    return found[1]


def _pick(**letters: str) -> Reply:
    return chat(json.dumps({part.removeprefix("p"): letter for part, letter in letters.items()}), eval_count=6)


def _probe(fake: FakeServer, qid: str = "q1") -> dict:
    """The body of the pick call for UNTIL, its reply a failure."""
    return _settle(fake, chat("{}"), chat("{}"), qid=qid)[3][0]


def test_two_readings_of_until_go_to_one_call_without_thinking_and_the_pick_holds(fake: FakeServer) -> None:
    letter = _letter(_probe(fake), "up to 2014-12-31 (no start)")

    reading, marks, counters, bodies, budget = _settle(fake, _pick(p1=letter))

    assert len(bodies) == 1 and bodies[0]["think"] is False
    assert bodies[0]["options"]["num_predict"] == 128
    assert bodies[0]["format"]["properties"]["1"]["enum"] == ["A", "B", "none"]
    user = bodies[0]["messages"][1]["content"]
    assert UNTIL in user and 'Part 1 (COUNT benches): "until 2015"' in user
    assert "up to 2015-12-31 (no start)" in user and "Attempt 1 of 2" in user
    assert reading.parts[0].filters == (Filter("date", "2014-12-31", comparator="<="),)
    assert marks == ("period_picked",)
    assert (counters.calls, counters.tokens, counters.failures) == (1, 6, [])
    assert [(item.decision, item.pick) for item in counters.decisions] == [(PICK, letter)]
    assert budget.calls == 1


def test_the_letters_are_shuffled_by_the_question_id_the_same_way_each_time(fake: FakeServer) -> None:
    first = _probe(fake, "q1")["messages"][1]["content"]

    assert _probe(fake, "q1")["messages"][1]["content"] == first
    orders = {_letter(_probe(fake, qid), "up to 2014-12-31 (no start)") for qid in ("q1", "q2", "q3", "q4", "q5")}
    assert orders == {"A", "B"}


def test_none_keeps_the_model_s_period_and_marks_it(fake: FakeServer) -> None:
    part = Part("COUNT", "benches", "bench", filters=(Filter("year", "2014", comparator="<="),))

    reading, marks, counters, bodies, _ = _settle(fake, _pick(p1="none"), reading=_reading(part))

    assert len(bodies) == 1 and reading.parts == (part,) and marks == ("period_ambiguous",)
    assert [(item.decision, item.reason, item.pick) for item in counters.decisions] == [(KEPT, "no_pick", "none")]


def test_the_model_s_own_option_keeps_its_period_without_a_mark(fake: FakeServer) -> None:
    part = Part("COUNT", "benches", "bench", filters=(Filter("year", "2018"),))
    question = "How many benches were painted in 2019?"
    body = _settle(fake, chat("{}"), chat("{}"), question=question, reading=_reading(part))[3][0]
    letter = _letter(body, "from 2018-01-01 to 2018-12-31")

    reading, marks, counters, _, _ = _settle(fake, _pick(p1=letter), question=question, reading=_reading(part))

    assert reading.parts == (part,) and marks == ()
    assert counters.decisions[0].chosen is not None and counters.decisions[0].chosen.by == "model"


def test_a_reply_that_is_no_pick_is_asked_again_once(fake: FakeServer) -> None:
    letter = _letter(_probe(fake), "up to 2015-12-31 (no start)")

    reading, marks, counters, bodies, _ = _settle(fake, _pick(p1="C"), _pick(p1=letter))

    assert len(bodies) == 2 and "The problem of the previous reply: bad_pick" in bodies[1]["messages"][1]["content"]
    assert reading.parts[0].filters == (Filter("date", "2015-12-31", comparator="<="),)
    assert counters.failures == ["bad_pick"] and marks == ("period_picked",)


def test_two_failed_attempts_keep_today_s_reading_and_mark_it(fake: FakeServer) -> None:
    cut = Reply(chat_body('{"1": ', eval_count=128, done_reason="length"))

    reading, marks, counters, bodies, _ = _settle(fake, chat("no json"), cut)

    assert len(bodies) == 2 and reading == _reading() and marks == ("period_ambiguous",)
    assert counters.failures == ["not_json", "length"] and counters.calls == 2
    assert [(item.decision, item.reason) for item in counters.decisions] == [(KEPT, "no_pick")]


def test_one_attempt_is_one_call(fake: FakeServer) -> None:
    _, marks, counters, bodies, _ = _settle(fake, chat("{}"), attempts=1)

    assert len(bodies) == 1 and counters.failures == ["missing_field"] and marks == ("period_ambiguous",)


def test_no_room_outside_the_fallback_s_reserve_asks_nothing(fake: FakeServer) -> None:
    reading, marks, counters, bodies, _ = _settle(fake, max_calls=1, reserve_calls=1)

    assert bodies == [] and reading == _reading() and marks == ("period_ambiguous",)
    assert counters.failures == ["no_room"] and counters.calls == 0


def test_every_part_to_pick_goes_in_the_one_call(fake: FakeServer) -> None:
    # ", how" and no ", and how": after a sure year only a clause word may follow a comma (strict years, 30.11.2026).
    question = "How many benches were painted until 2015, how many lamps were fixed by 2016?"
    reading = _reading(Part("COUNT", "benches", "bench"), Part("COUNT", "lamps", "lamp"))
    body = _settle(fake, chat("{}"), chat("{}"), question=question, reading=reading)[3][0]
    first = _letter(body, "up to 2015-12-31 (no start)")
    assert _letter(body, "up to 2016-12-31 (no start)", part=2) in ("A", "B")

    fixed, _, counters, bodies, _ = _settle(fake, _pick(p1=first, p2="none"), question=question, reading=reading)

    assert len(bodies) == 1 and set(bodies[0]["format"]["required"]) == {"1", "2"}
    assert fixed.parts[0].filters == (Filter("date", "2015-12-31", comparator="<="),)
    assert [item.decision for item in counters.decisions] == [PICK, KEPT]


def test_a_sure_reading_needs_no_call(fake: FakeServer) -> None:
    reading, marks, counters, bodies, _ = _settle(fake, question="How many benches were painted in 2019?")

    assert bodies == [] and counters.calls == 0 and marks == ("period_program",)
    assert reading.parts[0].filters == (Filter("year", "2019"),)
    assert [item.decision for item in counters.decisions] == [PROGRAM]


def test_a_refused_request_ends_the_pick_and_keeps_the_model_s_period(fake: FakeServer) -> None:
    reading, marks, counters, bodies, _ = _settle(fake, Reply({"error": "bad request"}, 400), _pick(p1="A"))

    assert len(bodies) == 1 and reading == _reading() and marks == ("period_ambiguous",)
    assert counters.failures == ["request_error"] and counters.calls == 1


def test_an_unfinished_reply_is_asked_again_and_an_unavailable_server_is_left_to_the_run(fake: FakeServer) -> None:
    letter = _letter(_probe(fake), "up to 2015-12-31 (no start)")
    unfinished = Reply(chat_body("{}", eval_count=5, done=False))

    reading, _, counters, bodies, _ = _settle(fake, unfinished, _pick(p1=letter))

    assert len(bodies) == 2 and counters.failures == ["protocol_error"]
    assert reading.parts[0].filters == (Filter("date", "2015-12-31", comparator="<="),)
    with pytest.raises(ServerUnavailable):
        _settle(fake, Reply({"error": "overloaded"}, 503))
