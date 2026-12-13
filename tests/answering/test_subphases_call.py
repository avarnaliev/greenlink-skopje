"""Orchestration of subphases P3-P5 with budget shield, retries, and fallback (package D1-P, 27.11.2026).

Uses `FakeServer` and synthetic questions only; verifies 3-call regular path, `think=False`, retries on `length`,
`protocol_error`, and `OutputError`, exact 5-call and 1,200-token boundaries, `monolithic_if_early` vs `none`,
preserving P3+P4 on `p5_failed`, clean stop on `ServerRequestError` (400), and raising `ServerUnavailable` (503).
"""

import json
from dataclasses import replace

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering import subphases_call
from genai_skopje.answering.subphases_call import (
    FALLBACK_MONOLITHIC,
    FALLBACK_NONE,
    SubphaseLimits,
    ask_understanding_subphases,
)
from genai_skopje.answering.understanding import Filter, Period, understanding_notes
from genai_skopje.budget import QuestionBudget
from genai_skopje.dataset import Question
from genai_skopje.model.server import ModelServer, ServerUnavailable
from genai_skopje.sql.agent import _room
from model.fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture

LEXICON = load_lexicon()
PROMPTS = load_prompts()
QUESTION = Question("q1", "c1", "permits", "How many permits in Centar in 2024?", "Round percentages to 2 d.p.", ())

P3_OK = {
    "parts": [{"measure": "permits", "entity": "permit", "source": "", "table": ""}],
    "answer_type": "count",
    "decimals": None,
}
P4_OK = {
    "part_ops": [{
        "part_index": 1,
        "op": "COUNT",
        "depends_on": [],
        "filters": [{"column": "district", "value": "Centar", "polarity": "include", "comparator": "="}],
    }]
}
P5_OK = {
    "has_period": True,
    "periods": [{
        "part_index": 1,
        "column": "year",
        "start": "2024",
        "end": "2024",
        "polarity": "include",
        "comparator": "=",
    }],
}
MONO_OK = {
    "parts": [{"op": "COUNT", "measure": "permits", "entity": "permit", "filters": []}],
    "answer_type": "count",
    "decimals": None,
}


def _json_reply(payload: dict, *, eval_count: int = 20, done_reason: str = "stop") -> Reply:
    return chat(json.dumps(payload, ensure_ascii=False), eval_count=eval_count, done_reason=done_reason)


def _invoke(
    fake: FakeServer,
    *replies: Reply,
    limits: SubphaseLimits = SubphaseLimits(),
    fallback_reserve_tokens: int = 3072,
    max_calls: int = 10,
) -> tuple[object, object, list[dict]]:
    ready(fake, *replies)
    before = len(fake.bodies("/api/chat"))
    settings = run_settings(
        fake.url, model={"transport_retries": 0},
        fallback_reserve_tokens=fallback_reserve_tokens, max_calls_per_question=max_calls,
    )
    budget = QuestionBudget("q1", settings.max_calls, settings.model.max_tokens)
    notes = understanding_notes(QUESTION.question, QUESTION.context, 12)
    ticks = iter([10.0, 10.125])
    reading, counters = ask_understanding_subphases(
        QUESTION,
        LEXICON,
        PROMPTS,
        ModelServer(settings.model),
        budget,
        room=lambda cap: _room(budget, settings, cap)(),
        limits=limits,
        notes=notes,
        packing=settings.packing,
        sleep=lambda _s: None,
        clock=lambda: next(ticks, 10.125),
    )
    return reading, counters, fake.bodies("/api/chat")[before:]


def test_regular_three_call_flow_runs_without_thinking_and_logs_subphase_telemetry(fake: FakeServer) -> None:
    reading, counters, bodies = _invoke(fake, _json_reply(P3_OK), _json_reply(P4_OK), _json_reply(P5_OK))

    assert len(bodies) == 3
    assert [b["think"] for b in bodies] == [False, False, False]
    assert [b["options"]["num_predict"] for b in bodies] == [220, 380, 240]
    assert reading is not None and len(reading.parts) == 1
    assert reading.parts[0].filters == (
        Filter("district", "Centar"),
        Filter("year", "", Period("2024", "2024")),
    )
    rendered = counters.counters()
    assert (rendered["understand_calls"], rendered["understand_tokens"], rendered["understand_ok"]) == (3, 60, 1)
    assert rendered["understand_failures"] == []
    assert rendered["understand_mode"] == ["subphases"]
    assert rendered["understand_ms"] == 125
    assert rendered["understand_stages"] == ["understand_p3", "understand_p4", "understand_p5"]

    # When P3 returns decimals=0 against Context "Round percentages to 2 d.p.", 0 is preserved and marked.
    p3_zero = P3_OK | {"decimals": 0}
    reading_zero, counters_zero, _ = _invoke(fake, _json_reply(p3_zero), _json_reply(P4_OK), _json_reply(P5_OK))
    assert reading_zero is not None and reading_zero.decimals == 0
    assert counters_zero.marks == ["decimals_unmatched"]


def test_retries_recover_from_length_protocol_error_and_output_error_within_five_calls(fake: FakeServer) -> None:
    cut_p3 = Reply(chat_body('{"parts": [', eval_count=220, done_reason="length"))
    proto_p4 = Reply(chat_body("{}", eval_count=10, done=False))
    reading, counters, bodies = _invoke(
        fake, cut_p3, _json_reply(P3_OK), proto_p4, _json_reply(P4_OK), _json_reply(P5_OK),
    )

    assert reading is not None
    assert len(bodies) == 5
    assert "Attempt 2 of 2. Previous reply problem: length" in bodies[1]["messages"][1]["content"]
    assert "Attempt 2 of 2. Previous reply problem: protocol_error" in bodies[3]["messages"][1]["content"]
    assert (counters.calls, counters.ok, counters.failures) == (5, 1, ["length", "protocol_error"])


def test_five_call_ceiling_stops_p5_retry_and_preserves_p3_and_p4(fake: FakeServer) -> None:
    bad_p3 = chat("not json")
    bad_p4 = _json_reply({"part_ops": [{"part_index": 1, "op": "MEDIAN", "depends_on": [], "filters": []}]})
    bad_p5 = _json_reply({"has_period": True, "periods": []})
    reading, counters, bodies = _invoke(
        fake, bad_p3, _json_reply(P3_OK), bad_p4, _json_reply(P4_OK), bad_p5, _json_reply(P5_OK),
    )

    # Call 6 is never sent because understand_subphase_max_calls == 5; P3+P4 reading is preserved.
    assert len(bodies) == 5
    assert reading is not None
    assert reading.parts[0].filters == (Filter("district", "Centar"),)
    assert counters.calls == 5 and counters.ok == 1
    assert counters.failures == ["not_json", "bad_op", "inconsistent_periods", "no_room", "p5_failed"]


def test_token_ceiling_1200_allows_exact_128_boundary_and_blocks_127(fake: FakeServer) -> None:
    limits = SubphaseLimits(max_tokens=1200, p3_max_tokens=600, p4_max_tokens=600, p5_max_tokens=240)
    # 500 + 572 = 1072 tokens -> 128 remaining == min_call_tokens (128): P5 runs capped at 128!
    r_ok, c_ok, b_ok = _invoke(
        fake, _json_reply(P3_OK, eval_count=500), _json_reply(P4_OK, eval_count=572),
        _json_reply(P5_OK, eval_count=128), limits=limits,
    )
    assert r_ok is not None and len(b_ok) == 3
    assert b_ok[2]["options"]["num_predict"] == 128
    assert (c_ok.tokens, c_ok.failures) == (1200, [])

    # 500 + 573 = 1073 tokens -> 127 remaining < min_call_tokens (128): P5 blocked, P3+P4 kept with p5_failed!
    r_cap, c_cap, b_cap = _invoke(
        fake, _json_reply(P3_OK, eval_count=500), _json_reply(P4_OK, eval_count=573),
        _json_reply(P5_OK, eval_count=50), limits=limits,
    )
    assert r_cap is not None and len(b_cap) == 2
    assert c_cap.tokens == 1073 and c_cap.failures == ["no_room", "p5_failed"]

    # Question reserve leaves < 128 tokens before P3: 0 calls sent, reading is None.
    r_none, c_none, b_none = _invoke(fake, _json_reply(P3_OK), fallback_reserve_tokens=11_900)
    assert r_none is None and b_none == []
    assert (c_none.calls, c_none.ok, c_none.failures) == (0, 0, ["no_room"])


def test_early_fallback_monolithic_if_early_vs_none_on_p3_and_p4(fake: FakeServer) -> None:
    # P3 fails twice (2 calls <= 2): monolithic_if_early sends 1 monolithic fallback call (total 3 calls).
    r_fb, c_fb, b_fb = _invoke(
        fake, chat("bad1"), chat("bad2"), _json_reply(MONO_OK),
        limits=SubphaseLimits(fallback=FALLBACK_MONOLITHIC),
    )
    assert r_fb is not None and len(b_fb) == 3
    assert c_fb.stages == ["understand_p3", "understand_p3", "understand"]
    assert c_fb.failures == ["not_json", "not_json"]

    # Same P3 failure with fallback="none": stops immediately at 2 calls, returns None.
    r_no, c_no, b_no = _invoke(
        fake, chat("bad1"), chat("bad2"), _json_reply(MONO_OK),
        limits=SubphaseLimits(fallback=FALLBACK_NONE),
    )
    assert r_no is None and len(b_no) == 2 and c_no.ok == 0

    # P4 fails after 3 calls (P3=1 + P4=2 > 2): monolithic_if_early does NOT spend a 4th call; returns None.
    r_p4_late, c_p4_late, b_p4_late = _invoke(
        fake, _json_reply(P3_OK), chat("bad_p4_1"), chat("bad_p4_2"), _json_reply(MONO_OK),
        limits=SubphaseLimits(fallback=FALLBACK_MONOLITHIC, retries=1),
    )
    assert r_p4_late is None and len(b_p4_late) == 3 and c_p4_late.ok == 0

    # P4 fails at 2 calls when retries=0 (P3=1 + P4=1 <= 2): monolithic_if_early rescues in call 3.
    r_p4_early, c_p4_early, b_p4_early = _invoke(
        fake, _json_reply(P3_OK), chat("bad_p4_1"), _json_reply(MONO_OK),
        limits=replace(SubphaseLimits(), fallback=FALLBACK_MONOLITHIC, retries=0),
    )
    assert r_p4_early is not None and len(b_p4_early) == 3 and c_p4_early.ok == 1


def test_request_error_400_stops_cleanly_and_unavailable_503_propagates(fake: FakeServer) -> None:
    r_400, c_400, b_400 = _invoke(fake, Reply({"error": "bad request"}, 400), _json_reply(P3_OK))
    assert r_400 is None and len(b_400) == 1
    assert c_400.failures == ["request_error"]

    with pytest.raises(ServerUnavailable):
        _invoke(fake, Reply({"error": "overloaded"}, 503))

    doc = subphases_call.__doc__ or ""
    assert "transport_retries" in doc and "by 1 call" not in doc and "QuestionBudget" in doc
    assert "only after P3" in doc
