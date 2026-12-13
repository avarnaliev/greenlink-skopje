"""The hand-off of phases 2 and 3 to the understanding call (experiment of 29.11.2026): the call is told the program's
parts and must fill them. A reading is in order with the program's parts (decision of 30.11.2026) when it has as many
parts and each certain op of the program is the op of the model's part at the same place; open ops are never compared.
Then each part takes the type of the program's part at its place when a rule gave that type. Invented questions; the
model is the fake server."""

import json

import pytest

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.program_parts import ProgramPart, in_order, parts_block, type_parts
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.understanding import Filter, Part, Understanding, ask_understanding
from genai_skopje.budget import QuestionBudget
from genai_skopje.dataset import Question
from genai_skopje.model.server import ModelServer
from genai_skopje.sql.agent import _room
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

LEXICON = load_lexicon()
PROMPTS = load_prompts()
PROGRAM = (ProgramPart("Which ward has the highest share of solar roofs", "text", op="MAX"),
           ProgramPart("what are the shares?", "percentage", 1, op="MAX"),
           ProgramPart("which the lowest", "text", op="MIN"),
           ProgramPart("what are the shares?", "percentage", 1, op=""))
DISTRICT = Filter("district", "North")


def test_the_block_names_every_part_with_its_type_and_op() -> None:
    block = parts_block(PROGRAM, PROMPTS)

    assert "as 4 part(s)" in block
    assert '1) "Which ward has the highest share of solar roofs" -> text, op MAX' in block
    assert '2) "what are the shares?" -> percentage with 1 decimal, op MAX' in block
    assert '4) "what are the shares?" -> percentage with 1 decimal, op choose' in block
    assert "Return exactly these parts" in block


TREES = (ProgramPart("How many trees are there", "count", op="COUNT"),
         ProgramPart("what percentage are oaks?", "percentage", op="SHARE"))


def test_a_reading_of_as_many_parts_with_the_certain_ops_in_order_takes_the_types_in_order() -> None:
    # The model's words are in no span: only the places count.
    reading = Understanding((Part("COUNT", "trunks", "plant"),
                             Part("SHARE", "quercus", "plant", part="quercus", whole="trunks")), "list", 2)

    assert in_order(reading, TREES) is True
    found = type_parts(reading, TREES)

    assert [(part.op, part.answer_type) for part in found.parts] == [("COUNT", "count"), ("SHARE", "percentage")]
    assert (found.parts[1].part, found.parts[1].whole) == ("quercus", "trunks")
    assert found.decimals == 2


@pytest.mark.parametrize("reading", [
    # No part at all.
    Understanding((), "count", None),
    # One part fewer.
    Understanding((Part("COUNT", "trees", "tree"),), "count", None),
    # One part more.
    Understanding((Part("COUNT", "trees", "tree"), Part("SHARE", "oaks", "tree"), Part("VALUE", "age", "tree")),
                  "count", None),
    # As many parts, one certain op of the program differs.
    Understanding((Part("COUNT", "trees", "tree"), Part("SUM", "oaks", "tree")), "count", None),
    # As many parts with the program's ops, but not in its order.
    Understanding((Part("SHARE", "oaks", "tree", part="oaks", whole="trees"), Part("COUNT", "trees", "tree")),
                  "count", None),
])
def test_readings_of_another_count_or_another_certain_op_in_order_are_not_in_order(reading: Understanding) -> None:
    assert in_order(reading, TREES) is False


def test_an_open_op_of_the_program_is_never_compared() -> None:
    program = (TREES[0], ProgramPart("what percentage are oaks?", "percentage", op=""))
    reading = Understanding((Part("COUNT", "trees", "tree"), Part("COUNT", "oaks", "tree")), "count", None)

    assert in_order(reading, program) is True
    assert [part.answer_type for part in type_parts(reading, program).parts] == ["count", "percentage"]


def test_with_no_certain_op_a_reading_of_as_many_parts_takes_the_types_in_order() -> None:
    program = (ProgramPart("When was the park opened", "date"), ProgramPart("who designed it?", "text"))
    reading = Understanding((Part("VALUE", "inauguration", "park"), Part("VALUE", "architect", "park")), "text", None)

    assert in_order(reading, program) is True
    assert [part.answer_type for part in type_parts(reading, program).parts] == ["date", "text"]
    assert in_order(Understanding(reading.parts[:1], "text", None), program) is False


def test_untyped_parts_of_one_span_are_in_order_and_keep_the_model_s_whole_type() -> None:
    program = (ProgramPart("What are the areas of the north and south parks, respectively?", "text", typed=False),
               ProgramPart("What are the areas of the north and south parks, respectively?", "text", typed=False))
    reading = Understanding((Part("VALUE", "area", "north park"), Part("VALUE", "area", "south park")), "decimal",
                            None)

    assert in_order(reading, program) is True
    assert type_parts(reading, program) == reading


def test_untyped_parts_give_no_type_to_a_part_or_to_the_whole() -> None:
    program = (ProgramPart("What is the length of the canal", "decimal"),
               ProgramPart("where is its mouth?", "decimal", typed=False))
    reading = Understanding((Part("VALUE", "length", "canal"), Part("VALUE", "mouth", "canal")), "text", None)

    found = type_parts(reading, program)

    assert [part.answer_type for part in found.parts] == ["decimal", ""]
    assert found.answer_type == "decimal"


def test_typed_parts_that_disagree_keep_the_model_s_whole_type() -> None:
    reading = Understanding((Part("COUNT", "trees", "tree"), Part("SHARE", "oaks", "tree")), "list", None)

    assert type_parts(reading, TREES).answer_type == "list"


def test_the_understanding_call_gets_the_block(fake: FakeServer) -> None:
    program = (ProgramPart("How many permits were issued", "count", op="COUNT"),
               ProgramPart("what share of them were for schools?", "percentage", op="SHARE"))
    reply = {"parts": [{"op": "COUNT", "measure": "permits", "entity": "permit"}], "answer_type": "count"}
    ready(fake, chat(json.dumps(reply)))
    settings = run_settings(fake.url, model={"transport_retries": 0})
    budget = QuestionBudget("q1", settings.max_calls, settings.model.max_tokens)
    block = parts_block(program, PROMPTS)

    reading, counters = ask_understanding(
        Question("q1", "c1", "permits", "How many permits were issued, and what share of them were for schools?", "",
                 ()), LEXICON, PROMPTS, ModelServer(settings.model), budget,
        cap=_room(budget, settings, 600), attempts=1, notes=block, packing=settings.packing, sleep=lambda _s: None)

    assert block in fake.bodies("/api/chat")[-1]["messages"][1]["content"]
    assert len(reading.parts) == 1 and counters.ok == 1


@pytest.mark.parametrize(("model_decimals", "expected"), [(3, 2), (None, 2)])
def test_the_program_s_decimals_win_over_the_model_s_or_none(model_decimals: int | None, expected: int) -> None:
    # The most decimals the program's parts found (1 and 2), whatever the model read.
    program = (ProgramPart("What share of the trees are oaks", "percentage", 1, op="SHARE"),
               ProgramPart("and what share are pines?", "percentage", 2, op="SHARE"))
    reading = Understanding((Part("SHARE", "oaks", "tree"), Part("SHARE", "pines", "tree")), "percentage",
                            model_decimals)

    assert type_parts(reading, program).decimals == expected
