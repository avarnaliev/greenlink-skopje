"""The rule of 30.11.2026 for the understanding call's reading against the program's parts: a reading in order with
them (as many parts, each certain op of the program at its place; open ops are never compared) takes their types by
place without a call. Any other is asked once more, with the program's parts as mandatory, within the question's
budget; the reply is taken only when it is in order the same way. Otherwise the model's reading stays as it was. The
trace names the path taken: "order", "again" or "model". Invented questions; the model is the fake server."""

import json

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_parts import option_letters, prepare_understanding
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.understanding import Part, Understanding
from genai_skopje.budget import QuestionBudget
from genai_skopje.dataset import Question
from genai_skopje.model.server import ModelServer, ServerUnavailable
from genai_skopje.sql.agent import _room
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture

LEXICON = load_lexicon()
PROMPTS = load_prompts()
# A certain split of two parts: COUNT (count), SHARE (percentage).
TWO = "How many permits were issued in 2021, and what share of them were for schools?"
ONE_PART = Understanding((Part("COUNT", "permits", "permit"),), "count", None)
SHIFTED = Understanding((Part("SHARE", "schools", "permit"), Part("COUNT", "permits", "permit")), "percentage", None)
ALIGNED = Understanding((Part("COUNT", "permits", "permit"), Part("SHARE", "schools", "permit")), "count", 2)
# As many parts, but the second certain op (SHARE) is another.
OTHER_OP = Understanding((Part("COUNT", "permits", "permit"), Part("SUM", "schools", "permit")), "count", None)
LAKE = "Is the north lake deeper than the south lake, and by how much?"
LAKE_READING = Understanding((Part("VALUE", "depth", "north lake"), Part("VALUE", "depth", "south lake"),
                              Part("COMPARE", "depth", "lake", depends_on=(1, 2))), "yes_no", None)
SHARES = "Which ward has the highest share of solar roofs and which the lowest, and what are the shares?"
SHARES_READING = Understanding((Part("MAX", "share of solar roofs", "ward"),
                                Part("MIN", "share of solar roofs", "ward")), "text", None)
PARK = "When was the park opened and who designed it?"
# Part 1 has only MAX (certain); part 2 has COUNT or MAX, an open op.
BENCHES = "Which park has the most benches and how many does it have?"
AREAS = "What are the areas of the north and south parks, respectively?"
AREAS_READING = Understanding((Part("VALUE", "area", "north park"), Part("VALUE", "area", "south park")), "decimal",
                              None)


def _finish(fake: FakeServer, reading: Understanding | None, *replies: Reply, question: str = TWO,
            max_calls: int = 10, p2_calls: int = 0):
    ready(fake, *replies)
    before = len(fake.bodies("/api/chat"))
    settings = run_settings(fake.url, model={"transport_retries": 0}, max_calls_per_question=max_calls,
                            agent=True, sql_agent=True, sql_understand=True, sql_program_parts=True)
    budget = QuestionBudget("q1", settings.max_calls, settings.model.max_tokens)
    notes, finish, counters, trace = prepare_understanding(
        Question("q1", "c1", "permits", question, "", ()), LEXICON, settings.answering, PROMPTS,
        ModelServer(settings.model), budget, room=lambda cap: _room(budget, settings, cap)(), notes="",
        packing=settings.packing, sleep=lambda _s: None)
    assert "part(s)" in notes and counters.p2_calls == p2_calls
    found = finish(reading)
    return found, counters, trace, fake.bodies("/api/chat")[before:]


def _reading(reading: Understanding) -> Reply:
    return chat(json.dumps({"parts": [{"op": part.op, "measure": part.measure, "entity": part.entity,
                                       "depends_on": list(part.depends_on)} for part in reading.parts],
                            "answer_type": reading.answer_type}))


def _understanding(body: dict) -> bool:
    return "analytical roles" in body["messages"][0]["content"]


def test_aligned_readings_take_the_program_s_types_without_a_call(fake: FakeServer) -> None:
    found, counters, trace, bodies = _finish(fake, ALIGNED)

    assert bodies == []
    assert [(part.op, part.answer_type) for part in found.parts] == [("COUNT", "count"), ("SHARE", "percentage")]
    assert found.parts[1].measure == "schools"
    assert counters.counters()["p23_mismatch"] == 0 and counters.counters()["p23_again_calls"] == 0
    assert "again" not in trace


def test_another_count_of_parts_is_asked_again_at_once_and_taken_in_order(fake: FakeServer) -> None:
    found, counters, trace, bodies = _finish(fake, ONE_PART, _reading(ALIGNED))

    assert len(bodies) == 1 and _understanding(bodies[0])
    assert "must return exactly these 2 parts" in bodies[0]["messages"][1]["content"]
    assert '"what share of them were for schools?" -> percentage, op SHARE' in bodies[0]["messages"][1]["content"]
    assert [(part.op, part.answer_type) for part in found.parts] == [("COUNT", "count"), ("SHARE", "percentage")]
    assert counters.counters()["p23_mismatch"] == 1 and counters.counters()["p23_again_calls"] == 1
    assert trace["again"]["aligned"] is True and "pick" not in trace


def test_no_pick_call_is_counted_any_more(fake: FakeServer) -> None:
    _, counters, _, _ = _finish(fake, ONE_PART, _reading(ALIGNED))

    assert "p23_pick_calls" not in counters.counters()


def test_one_certain_op_that_differs_is_asked_again(fake: FakeServer) -> None:
    found, counters, _, bodies = _finish(fake, OTHER_OP, _reading(ALIGNED))

    assert len(bodies) == 1 and _understanding(bodies[0])
    assert [(part.op, part.answer_type) for part in found.parts] == [("COUNT", "count"), ("SHARE", "percentage")]
    assert counters.counters()["p23_mismatch"] == 1


def test_parts_with_the_certain_ops_in_another_order_are_asked_again(fake: FakeServer) -> None:
    found, counters, _, bodies = _finish(fake, SHIFTED, _reading(ALIGNED))

    assert len(bodies) == 1 and _understanding(bodies[0]) and counters.counters()["p23_mismatch"] == 1
    assert [part.op for part in found.parts] == ["COUNT", "SHARE"]


def test_a_reply_again_with_one_certain_op_different_is_not_taken_and_not_asked_a_third_time(
        fake: FakeServer) -> None:
    found, counters, trace, bodies = _finish(fake, ONE_PART, _reading(OTHER_OP))

    assert len(bodies) == 1 and found == ONE_PART
    assert counters.counters()["p23_again_calls"] == 1 and trace["again"]["aligned"] is False


def test_a_lake_comparison_read_as_three_values_stays_untouched_when_the_reply_again_does_not_align(
        fake: FakeServer) -> None:
    found, _, trace, bodies = _finish(fake, LAKE_READING, _reading(LAKE_READING), question=LAKE)

    assert len(bodies) == 1 and found == LAKE_READING
    assert all(part.answer_type == "" for part in found.parts)
    assert trace["again"]["aligned"] is False


def test_the_four_part_shares_read_as_two_stay_untouched(fake: FakeServer) -> None:
    # Phase 3 asks first for the ops of the two shares (MAX or SHARE).
    ops = chat(json.dumps({"choices": {"2": "none", "4": "none"}}))
    found, _, trace, bodies = _finish(fake, SHARES_READING, ops, _reading(SHARES_READING), question=SHARES)

    assert len(bodies) == 2 and _understanding(bodies[1]) and trace["again"]["aligned"] is False
    assert found == SHARES_READING


def test_with_no_certain_op_two_parts_take_the_types_in_order_without_a_call(fake: FakeServer) -> None:
    # The program settles no op of either part, so nothing is compared: the types go by place (decision of 30.11.2026).
    reading = Understanding((Part("VALUE", "designer", "park"), Part("VALUE", "opening date", "park")), "text", None)

    found, counters, _, bodies = _finish(fake, reading, question=PARK)

    assert bodies == [] and counters.counters()["p23_mismatch"] == 0
    assert [part.answer_type for part in found.parts] == ["date", "text"]


def test_with_no_certain_op_another_count_is_asked_again(fake: FakeServer) -> None:
    one = Understanding((Part("VALUE", "opening date", "park"),), "date", None)
    two = Understanding((Part("VALUE", "opening date", "park"), Part("VALUE", "designer", "park")), "text", None)

    found, _, trace, bodies = _finish(fake, one, _reading(two), question=PARK)

    assert len(bodies) == 1 and trace["again"]["aligned"] is True
    assert [part.answer_type for part in found.parts] == ["date", "text"]


def test_areas_respectively_are_in_order_and_keep_the_model_s_decimal(fake: FakeServer) -> None:
    # Respectively is never a certain split: phase 2 asks first; its two untyped parts give no type.
    found, counters, _, bodies = _finish(fake, AREAS_READING,
                                         chat(json.dumps({"choice": option_letters("q1:p2", 2)[0]})),
                                         question=AREAS, p2_calls=1)

    assert len(bodies) == 1 and counters.counters()["p23_mismatch"] == 0
    assert found == AREAS_READING and found.answer_type == "decimal"


def test_no_room_to_ask_again_keeps_the_model_s_original_reading(fake: FakeServer) -> None:
    # Three calls in all, three kept for the fallback: no room for the understanding call again.
    found, counters, trace, bodies = _finish(fake, ONE_PART, max_calls=3)

    assert found == ONE_PART and bodies == []
    assert counters.counters()["p23_again_calls"] == 0 and trace["again"]["aligned"] is False


def test_no_reading_stays_no_reading(fake: FakeServer) -> None:
    found, counters, _, bodies = _finish(fake, None)

    assert found is None and bodies == [] and counters.counters()["p23_mismatch"] == 0


def test_the_trace_names_the_path_in_order_without_a_call(fake: FakeServer) -> None:
    _, _, trace, bodies = _finish(fake, ALIGNED)

    assert bodies == [] and trace.get("path") == "order"


def test_the_trace_names_the_path_of_a_reply_again_that_is_taken(fake: FakeServer) -> None:
    _, _, trace, _ = _finish(fake, ONE_PART, _reading(ALIGNED))

    assert trace.get("path") == "again"


def test_a_reply_again_not_in_order_falls_back_to_the_model_s_reading(fake: FakeServer) -> None:
    found, _, trace, _ = _finish(fake, ONE_PART, _reading(OTHER_OP))

    assert found == ONE_PART and trace.get("path") == "model"


def test_an_invalid_reply_again_is_not_asked_a_third_time_and_falls_back(fake: FakeServer) -> None:
    found, counters, trace, bodies = _finish(fake, ONE_PART, chat("no json at all"))

    assert found == ONE_PART and len(bodies) == 1 and counters.counters()["p23_again_calls"] == 1
    assert trace["again"]["failures"] and trace.get("path") == "model"


def test_a_refused_request_again_falls_back_to_the_model_s_reading(fake: FakeServer) -> None:
    found, _, trace, bodies = _finish(fake, ONE_PART, Reply({"error": "bad request"}, 400))

    assert found == ONE_PART and len(bodies) == 1
    assert trace["again"]["failures"] == ["request_error"] and trace.get("path") == "model"


def test_no_room_to_ask_again_falls_back_without_a_call(fake: FakeServer) -> None:
    found, _, trace, bodies = _finish(fake, ONE_PART, max_calls=3)

    assert found == ONE_PART and bodies == [] and trace.get("path") == "model"


def test_no_reading_of_the_model_stays_none_on_the_model_s_path(fake: FakeServer) -> None:
    found, _, trace, bodies = _finish(fake, None)

    assert found is None and bodies == [] and trace.get("path") == "model"


def test_guard_an_unavailable_server_on_the_call_again_is_left_to_the_run(fake: FakeServer) -> None:
    # Guard test: as every call of the phases, a server that is not there stops the run, not the reading.
    with pytest.raises(ServerUnavailable):
        _finish(fake, ONE_PART, Reply({"error": "overloaded"}, 503))


def test_an_op_the_model_chose_in_phase_3_is_not_a_certain_op_of_the_program(fake: FakeServer) -> None:
    # Review 1 of the rule of 30.11.2026: part 2 has COUNT or MAX, the model chooses COUNT in phase 3; only part 1's MAX
    # is the program's own, so the reading (MAX, VALUE) is in order.
    ops = chat(json.dumps({"choices": {"2": option_letters("q1:p3:2", 2)[0]}}))
    reading = Understanding((Part("MAX", "benches", "park"), Part("VALUE", "benches", "park")), "text", None)

    found, counters, trace, bodies = _finish(fake, reading, ops, _reading(reading), question=BENCHES)

    assert trace["phase3"]["decision"][1] == {"part": 2, "op": "COUNT", "by": "model"}
    assert len(bodies) == 1 and not _understanding(bodies[0])
    assert trace.get("path") == "order" and counters.counters()["p23_again_calls"] == 0
    assert [(part.op, part.answer_type) for part in found.parts] == [("MAX", "text"), ("VALUE", "count")]
