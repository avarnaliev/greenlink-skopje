"""A number the question gives, as an operand "q:<number>" (the owner's decision of 19.11.2026): taken only when
that number, as a number, is written in the question or its Context. Invented questions only."""

import pytest

from genai_skopje.tools.contract import OperationStep, QuestionNumber
from toolsfixtures import cell, errors, field, op, parse, plan

QUESTION = "Did total use in 2032 exceed 4,000 ML?\nGive two decimals and use 12.5 as the share."


def greater(arg: str) -> dict:
    return plan(cell("a"), op("g", "greater", "a", arg), answer={"format": "yes_no", "steps": ["g"]})


@pytest.mark.parametrize(("arg", "number", "text"), [("q:4,000", 4000.0, "4,000"), ("q:4000", 4000.0, "4,000"),
                                                     ("q:4\u00a0000", 4000.0, "4,000"), (" Q:4000 ", 4000.0, "4,000"),
                                                     ("q:12.5", 12.5, "12.5"), ("q:2032", 2032.0, "2032")])
def test_a_number_of_the_question(arg: str, number: float, text: str) -> None:
    assert parse(greater(arg), QUESTION).steps[1] == OperationStep("g", "greater",
                                                                   ("a", QuestionNumber(number, text)))


@pytest.mark.parametrize("arg", ["q:4001", "q:400", "q:40,00", "q:12", "q:-4000", "q:", "q:four", "q:4000%",
                                 "q:1e3", "q:4000.0", "q:12.50"])
def test_a_number_the_question_does_not_give(arg: str) -> None:
    found = parse(greater(arg), QUESTION)

    assert [(error.kind, error.position, error.field) for error in found] == [("not_in_question", 2, "args")]
    assert found[0].wanted == arg.strip()
    # The model sees the numbers the question gives, as it writes them.
    assert set(found[0].closest) <= {"2032", "4,000", "12.5"}
    assert found[0].closest


@pytest.mark.parametrize(("question", "arg", "ok"), [
    ("Fell by -5 or more?", "q:-5", True), ("Fell by −5 or more?", "q:-5", True),
    ("Fell by -5 or more?", "q:5", False),
    ("From 2024-2025?", "q:2025", True), ("From 2024-2025?", "q:-2025", False),
    ("Plot 1234/5?", "q:5", True), ("Version 1.2.3?", "q:3", False), ("No number here.", "q:1", False),
])
def test_signs_and_numbers_inside_other_tokens(question: str, arg: str, ok: bool) -> None:
    found = parse(greater(arg), question)

    assert isinstance(found, tuple) != ok


def test_a_question_without_numbers_offers_none() -> None:
    found = parse(greater("q:1"), "No number here.")

    assert (found[0].kind, found[0].closest) == ("not_in_question", ())


def test_a_question_number_is_one_value() -> None:
    assert errors(plan(field("f"), op("n", "count", "q:4,000")), QUESTION) == [("wrong_operands", 2, "args")]
    assert isinstance(parse(plan(cell("a"), op("d", "difference", "a", "q:12.5")), QUESTION).steps[1].args[1],
                      QuestionNumber)


def test_an_answer_never_names_a_question_number() -> None:
    data = plan(cell("a"), answer={"format": "number", "steps": ["q:4000"]})

    assert errors(data, QUESTION) == [("bad_reference", 0, "answer")]


@pytest.mark.parametrize(("question", "arg", "ok"), [
    ("Zone 1912/A1 only?", "q:1", False), ("Zone 1912/A1 only?", "q:1912", True),
    ("Area in km2?", "q:2", False), ("CO2 per head?", "q:2", False), ("Spend in Q3?", "q:3", False),
    ("On 19.11.2026?", "q:19.11", False), ("On 19.11.2026?", "q:19", False), ("On 19.11.2026?", "q:2026", False),
    ("A plot of 1,5 ha?", "q:1", False), ("A plot of 1,5 ha?", "q:5", False), ("A plot of 1,5 ha?", "q:1.5", False),
    ("A value of 1,2345?", "q:1", False), ("A value of 1,2345?", "q:1,234", False),
    ("Over 4\u00a0000 trees?", "q:4", False), ("Over 4\u00a0000 trees?", "q:4000", True),
    ("Over 4\u00a0000 trees?", "q:0", False), ("Over 4\u202f000 trees?", "q:4000", True),
    ("Over 4\u202f000 trees?", "q:4", False),
    # A plain space never joins two numbers (review round 2, 19.11.2026).
    ("Top 5 100-metre segments?", "q:5", True), ("Top 5 100-metre segments?", "q:100", True),
    ("Top 5 100-metre segments?", "q:5100", False), ("The 3 250 ml samples?", "q:3", True),
    ("The 3 250 ml samples?", "q:250", True), ("The 3 250 ml samples?", "q:3250", False),
    ("Over 4.000 trees?", "q:4", False), ("Over 4.000 trees?", "q:4.000", True),
    ("Version 1.2.3?", "q:1.2", False), ("Between 2024 2025?", "q:2024", True),
    ("Between 2024 2025?", "q:2025", True),
])
def test_a_number_is_taken_whole_or_not_at_all(question: str, arg: str, ok: bool) -> None:
    # Review round 1 of 19.11.2026: never a part of a code, a date or another number; thousands written with commas
    # or spaces are one number, and the decimals are compared as written.
    found = parse(greater(arg), question)

    assert isinstance(found, tuple) != ok
