"""parse_plan: the plan the model wrote, as a Plan or as every error found in it (#678 plan, 19.11.2026). Steps,
their fields, the references between them, the operands of each operation and the answer. Invented plans only."""

from dataclasses import replace

import pytest

from genai_skopje.tools.contract import (AnswerSpec, CellLookup, ColumnLookup, FieldLookup, NoteLookup, OperationStep,
                                         Plan, RecordLookup, RowLookup)
from toolsfixtures import SETTINGS, cell, errors, field, op, parse, plan


def test_a_percent_change_of_two_cells() -> None:
    data = plan(cell("a"), cell("b", column="2031"), op("c", "percent_change", "a", "b"),
                answer={"format": "number", "steps": ["c"], "decimals": 2})

    assert parse(data) == Plan("stored", (CellLookup("a", "S1", "Results", "Total", "2032"),
                                          CellLookup("b", "S1", "Results", "Total", "2031"),
                                          OperationStep("c", "percent_change", ("a", "b"))),
                               AnswerSpec("number", ("c",), 2))


def test_the_largest_of_a_row_and_of_a_column() -> None:
    data = plan({"id": "r", "do": "row", "source": "S1", "sheet": "Results", "row": "Total", "block": "Area"},
                {"id": "k", "do": "column", "source": "S1", "sheet": "Results", "column": "2032"},
                op("x", "largest", "r"), op("y", "smallest", "k"),
                answer={"format": "text", "steps": ["x", "y"]}, values="shown")

    found = parse(data)

    assert found.values == "shown"
    assert found.steps[:2] == (RowLookup("r", "S1", "Results", "Total", "Area"),
                               ColumnLookup("k", "S1", "Results", "2032"))
    assert found.answer == AnswerSpec("text", ("x", "y"))


def test_keys_only_in_the_first_of_two_columns() -> None:
    data = plan(field("f"), field("g", "properties.reference", "S3", where="properties.status=felled"),
                op("d", "only_in_first", "f", "g"), answer={"format": "list", "steps": ["d"]})

    assert parse(data).steps[:2] == (FieldLookup("f", "S2", "reference"),
                                     FieldLookup("g", "S3", "properties.reference", ("properties.status", "felled")))


def test_the_area_of_a_record_in_hectares_and_by_default_in_square_metres() -> None:
    record = {"id": "r", "do": "record", "source": "S3", "where": "properties.reference=1912/A1",
              "column": "geometry"}

    found = parse(plan(record, op("h", "area", "r", unit="ha"), op("m", "area", "r")))

    assert found.steps == (RecordLookup("r", "S3", ("properties.reference", "1912/A1"), "geometry"),
                           OperationStep("h", "area", ("r",), "ha"), OperationStep("m", "area", ("r",), "m2"))


def test_a_marker_and_its_note() -> None:
    note = {"id": "n", "do": "note", "source": "S1", "sheet": "Notes", "note": 4}

    found = parse(plan(cell("a"), note, answer={"format": "text", "steps": ["a", "n"]}))

    assert found.steps[1] == NoteLookup("n", "S1", "Notes", 4)


@pytest.mark.parametrize(("steps", "answer"), [
    ([cell("a"), cell("b"), cell("c"), cell("d"), op("s1", "share", "a", "b"), op("s2", "share", "c", "d"),
      op("p", "pp_difference", "s1", "s2")], {"format": "number", "steps": ["p"]}),
    ([cell("a"), cell("b"), op("g", "greater", "a", "b")], {"format": "yes_no", "steps": ["g"]}),
    ([cell("a"), cell("b"), op("s", "sum", "a", "b")], {"format": "number", "steps": ["s"]}),
    ([field("f"), op("n", "count", "f")], {"format": "number", "steps": ["n"]}),
    ([field("f"), op("d", "duplicates", "f")], {"format": "list", "steps": ["d"]}),
    ([{"id": "k", "do": "column", "source": "S1", "sheet": "Results", "column": "2032"}],
     {"format": "list", "steps": ["k"]}),
    # A step the answer does not use is allowed.
    ([cell("a"), cell("b")], {"format": "number", "steps": ["b"]}),
])
def test_valid_plans(steps: list, answer: dict) -> None:
    assert isinstance(parse(plan(*steps, answer=answer)), Plan)


def test_texts_and_ids_are_read_without_their_spaces_and_unknown_keys_are_ignored() -> None:
    data = plan(cell(" a ", row=" Total "), op("b", "difference", " a ", "a", comment="why"),
                answer={"format": "number", "steps": [" b "], "note": "x"})

    found = parse(data)

    assert found.steps == (CellLookup("a", "S1", "Results", "Total", "2032"),
                           OperationStep("b", "difference", ("a", "a")))
    assert found.step("b") == OperationStep("b", "difference", ("a", "a"))
    assert found.answer.steps == ("b",)


@pytest.mark.parametrize("data", [[], "plan", None, 3])
def test_a_plan_that_is_no_object(data: object) -> None:
    assert errors(data) == [("malformed", 0, "plan")]


@pytest.mark.parametrize(("change", "expected"), [
    ({"values": None}, ("missing_field", 0, "values")), ({"values": "both"}, ("malformed", 0, "values")),
    ({"values": ["stored"]}, ("malformed", 0, "values")),
    ({"steps": None}, ("missing_field", 0, "steps")), ({"steps": {"id": "a"}}, ("malformed", 0, "steps")),
    ({"steps": []}, ("malformed", 0, "steps")),
    ({"answer": None}, ("missing_field", 0, "answer")), ({"answer": ["a"]}, ("malformed", 0, "answer"))])
def test_the_parts_of_a_plan(change: dict, expected: tuple) -> None:
    data = plan(cell("a")) | change

    assert errors({key: value for key, value in data.items() if value is not None}) == [expected]


def test_at_most_plan_max_steps_steps() -> None:
    steps = [cell(f"s{number}") for number in range(SETTINGS.plan_max_steps)]

    assert isinstance(parse(plan(*steps)), Plan)
    assert errors(plan(*steps, cell("extra"))) == [("over_steps", 0, "steps")]


@pytest.mark.parametrize(("step", "expected"), [
    ("cell", ("malformed", 2, "steps")),
    ({key: value for key, value in cell("b").items() if key != "id"}, ("missing_field", 2, "id")),
    (cell(3), ("malformed", 2, "id")), (cell(""), ("malformed", 2, "id")), (cell("   "), ("malformed", 2, "id")),
    (cell("x" * 9), ("malformed", 2, "id")), (cell("q:1"), ("malformed", 2, "id")),
    (cell("a"), ("duplicate_id", 2, "id")),
    ({"id": "b"}, ("missing_field", 2, "do")), ({"id": "b", "do": "divide"}, ("unknown_operation", 2, "do")),
    ({"id": "b", "do": 3}, ("unknown_operation", 2, "do")),
])
def test_the_id_and_kind_of_a_step(step: object, expected: tuple) -> None:
    assert errors(plan(cell("a"), step, answer={"format": "number", "steps": ["a"]})) == [expected]


def test_an_id_of_plan_max_id_chars() -> None:
    assert isinstance(parse(plan(cell("x" * SETTINGS.plan_max_id_chars))), Plan)


def test_an_unknown_kind_gets_the_closest_kinds() -> None:
    found = parse(plan(cell("a"), {"id": "b", "do": "diference"}, answer={"format": "number", "steps": ["a"]}))

    assert found[0].wanted == "diference"
    assert found[0].closest[0] == "difference"
    assert len(found[0].closest) == SETTINGS.error_max_closest


@pytest.mark.parametrize(("step", "expected"), [
    ({"id": "b", "do": "cell", "source": "S1", "sheet": "Results", "row": "Total"}, ("missing_field", 2, "column")),
    ({"id": "b", "do": "row", "source": "S1", "sheet": "Results", "row": "Total", "column": "2032"},
     ("unexpected_field", 2, "column")),
    ({"id": "b", "do": "note", "source": "S1", "sheet": "Notes"}, ("missing_field", 2, "note")),
    ({"id": "b", "do": "record", "source": "S2", "where": "reference=T1"}, ("missing_field", 2, "column")),
    ({"id": "b", "do": "field", "source": "S2"}, ("missing_field", 2, "column")),
    (op("b", "difference", "a", "a", source="S1"), ("unexpected_field", 2, "source")),
    (op("b", "difference", "a", "a", unit="ha"), ("unexpected_field", 2, "unit")),
    ({"id": "b", "do": "difference"}, ("missing_field", 2, "args")),
])
def test_the_fields_a_kind_needs_and_takes(step: dict, expected: tuple) -> None:
    assert errors(plan(cell("a"), step, answer={"format": "number", "steps": ["a"]})) == [expected]


@pytest.mark.parametrize(("change", "expected"), [
    ({"row": 3}, ("malformed", 1, "row")), ({"row": ""}, ("malformed", 1, "row")),
    ({"row": "  "}, ("malformed", 1, "row")), ({"row": "x" * 121}, ("malformed", 1, "row")),
    ({"sheet": None}, ("malformed", 1, "sheet")), ({"block": ["Area"]}, ("malformed", 1, "block")),
])
def test_a_text_field_is_short_non_empty_text(change: dict, expected: tuple) -> None:
    assert errors(plan(cell("a") | change)) == [expected]


def test_a_text_field_of_plan_max_text_chars() -> None:
    assert parse(plan(cell("a", row="x" * SETTINGS.plan_max_text_chars))).steps[0].row == "x" * 120


@pytest.mark.parametrize(("note", "ok"), [(1, True), (4, True), (0, False), (-1, False), ("4", False),
                                          (True, False), (1.0, False)])
def test_a_note_is_a_number_from_1(note: object, ok: bool) -> None:
    data = plan({"id": "n", "do": "note", "source": "S1", "sheet": "Notes", "note": note},
                answer={"format": "text", "steps": ["n"]})

    assert isinstance(parse(data), Plan) if ok else errors(data) == [("malformed", 1, "note")]


@pytest.mark.parametrize(("where", "pair"), [("reference=T1", ("reference", "T1")),
                                             (" reference = T 1 ", ("reference", "T 1")),
                                             ("a=b=c", ("a", "b=c")), ("reference", None), ("=T1", None),
                                             ("reference=", None), ("reference= ", None)])
def test_a_where_is_field_equals_value(where: str, pair: tuple | None) -> None:
    data = plan({"id": "r", "do": "record", "source": "S2", "where": where, "column": "status"},
                answer={"format": "text", "steps": ["r"]})

    if pair is None:
        assert errors(data) == [("malformed", 1, "where")]
    else:
        assert parse(data).steps[0].where == pair


@pytest.mark.parametrize(("args", "expected"), [
    ("a", ("malformed", 2, "args")), ([1, "a"], ("malformed", 2, "args")),
    (["a", "c"], ("bad_reference", 2, "args")), (["a", "b"], ("bad_reference", 2, "args")),
    (["a", "zz"], ("bad_reference", 2, "args")),
    # A number typed by the model is never an operand.
    (["a", "4000"], ("bad_reference", 2, "args")), (["a", "4,000"], ("bad_reference", 2, "args")),
])
def test_an_operand_is_an_earlier_step(args: object, expected: tuple) -> None:
    data = plan(cell("a"), {"id": "b", "do": "difference", "args": args}, cell("c"),
                answer={"format": "number", "steps": ["a"]})

    assert errors(data) == [expected]


def test_a_bad_reference_gets_the_earlier_ids() -> None:
    found = parse(plan(cell("total"), cell("homes"), op("d", "difference", "totl", "homes")))

    assert (found[0].wanted, found[0].closest) == ("totl", ("total", "homes"))


@pytest.mark.parametrize(("steps", "position"), [
    ([cell("a"), op("b", "percent_change", "a")], 2),
    ([cell("a"), op("b", "percent_change", "a", "a", "a")], 2),
    ([cell("a"), op("b", "sum", "a")], 2),
    ([cell("a"), op("b", "largest", "a")], 2),
    ([cell("a"), op("b", "count", "a")], 2),
    ([field("f"), op("b", "count", "f", "f")], 2),
    ([cell("a"), cell("b"), op("c", "only_in_first", "a", "b")], 3),
    ([field("f"), op("b", "difference", "f", "f")], 2),
    ([cell("a"), op("b", "area", "a")], 2),
    ([cell("a"), cell("b"), op("g", "greater", "a", "b"), op("d", "difference", "g", "a")], 4),
])
def test_the_operands_an_operation_takes(steps: list, position: int) -> None:
    found = errors(plan(*steps, answer={"format": "number", "steps": [steps[0]["id"]]}))

    assert ("wrong_operands", position, "args") in found


def test_at_most_plan_max_steps_operands() -> None:
    settings = replace(SETTINGS, plan_max_steps=3)

    assert isinstance(parse(plan(cell("a"), op("s", "sum", "a", "a", "a")), settings=settings), Plan)
    assert errors(plan(cell("a"), op("s", "sum", "a", "a", "a", "a")), settings=settings) == [
        ("wrong_operands", 2, "args")]


def test_a_step_that_failed_is_not_checked_again_as_an_operand() -> None:
    data = plan(cell("a"), {"id": "b", "do": "divide"}, op("c", "difference", "b", "a"))

    assert errors(data) == [("unknown_operation", 2, "do")]


@pytest.mark.parametrize("unit", ["acre", "km", 3])
def test_an_area_takes_only_an_area_unit(unit: object) -> None:
    record = {"id": "r", "do": "record", "source": "S3", "where": "properties.reference=1912/A1",
              "column": "geometry"}

    found = parse(plan(record, op("h", "area", "r", unit=unit)))

    assert [(error.kind, error.position, error.field) for error in found] == [("unknown_unit", 2, "unit")]
    assert found[0].closest[0] in ("m2", "ha", "km2")
    assert set(found[0].closest) == {"m2", "ha", "km2"}


@pytest.mark.parametrize(("answer", "expected"), [
    ({"steps": ["a"]}, ("missing_field", 0, "format")), ({"format": "sentence", "steps": ["a"]},
                                                         ("malformed", 0, "format")),
    ({"format": "number"}, ("missing_field", 0, "answer")), ({"format": "number", "steps": []},
                                                             ("malformed", 0, "answer")),
    ({"format": "number", "steps": "a"}, ("malformed", 0, "answer")),
    ({"format": "number", "steps": [3]}, ("malformed", 0, "answer")),
    ({"format": "number", "steps": ["a", "a"]}, ("malformed", 0, "answer")),
    ({"format": "number", "steps": ["a", "b", "c", "d", "e"]}, ("malformed", 0, "answer")),
    ({"format": "number", "steps": ["zz"]}, ("bad_reference", 0, "answer")),
    ({"format": "number", "steps": ["l"]}, ("wrong_format", 0, "format")),
    ({"format": "yes_no", "steps": ["a"]}, ("wrong_format", 0, "format")),
    ({"format": "list", "steps": ["a"]}, ("wrong_format", 0, "format")),
    ({"format": "text", "steps": ["g"]}, ("wrong_format", 0, "format")),
    ({"format": "text", "steps": ["a"], "decimals": 2}, ("wrong_format", 0, "decimals")),
    ({"format": "number", "steps": ["a"], "decimals": 7}, ("malformed", 0, "decimals")),
    ({"format": "number", "steps": ["a"], "decimals": -1}, ("malformed", 0, "decimals")),
    ({"format": "number", "steps": ["a"], "decimals": True}, ("malformed", 0, "decimals")),
    ({"format": "number", "steps": ["a"], "decimals": "2"}, ("malformed", 0, "decimals")),
])
def test_the_answer(answer: dict, expected: tuple) -> None:
    steps = (cell("a"), cell("b"), cell("c"), cell("d"), cell("e"), field("f"), field("f2"),
             op("l", "only_in_first", "f", "f2"), op("g", "greater", "a", "b"))

    assert errors(plan(*steps, answer=answer)) == [expected]


@pytest.mark.parametrize("decimals", [0, 6])
def test_the_answer_at_its_limits(decimals: int) -> None:
    steps = [cell(name) for name in "abcd"]

    found = parse(plan(*steps, answer={"format": "number", "steps": list("abcd"), "decimals": decimals}))

    assert found.answer == AnswerSpec("number", tuple("abcd"), decimals)


def test_an_answer_of_a_step_that_failed_is_not_checked_again() -> None:
    data = plan(cell("a"), {"id": "b", "do": "divide"}, answer={"format": "yes_no", "steps": ["b"]})

    assert errors(data) == [("unknown_operation", 2, "do")]


def test_every_error_of_a_plan_in_its_order() -> None:
    data = plan(cell(""), {"id": "b", "do": "divide"}, op("c", "difference", "zz", "b"), values="both",
                answer={"format": "number", "steps": ["c"], "decimals": 9})

    assert errors(data) == [("malformed", 0, "values"), ("malformed", 1, "id"), ("unknown_operation", 2, "do"),
                            ("bad_reference", 3, "args"), ("malformed", 0, "decimals")]


def test_a_plan_finds_its_steps_by_id() -> None:
    found = parse(plan(cell("a")))

    assert found.step("a") == CellLookup("a", "S1", "Results", "Total", "2032")
    with pytest.raises(KeyError):
        found.step("b")


@pytest.mark.parametrize("keys", [op("d", "only_in_first", "f", "g"), op("d", "in_both", "f", "g"),
                                  op("d", "duplicates", "f")])
def test_the_count_of_a_list_of_keys_is_a_number_answer(keys: dict) -> None:
    # Review round 1 of 19.11.2026, approved by the owner: count takes the list of a key set.
    data = plan(field("f"), field("g", "properties.reference", "S3"), keys, op("n", "count", "d"))

    assert parse(data).steps[-1] == OperationStep("n", "count", ("d",))


def test_a_list_answer_gives_the_records_a_filter_selects() -> None:
    # Review round 1 of 19.11.2026: a list answer may give a series, a number answer never does.
    selected = field("f", where="status=felled")

    assert parse(plan(selected, answer={"format": "list", "steps": ["f"]})).answer == AnswerSpec("list", ("f",))
    assert errors(plan(selected, answer={"format": "number", "steps": ["f"]})) == [("wrong_format", 0, "format")]


@pytest.mark.parametrize(("name", "unit"), [("area", "ha"), ("length", "km")])
def test_the_total_area_or_length_of_the_geometries_of_a_column(name: str, unit: str) -> None:
    data = plan(field("g", "Geometry", "S3", where="properties.status=felled"), op("t", name, "g", unit=unit))

    found = parse(data)

    assert found.steps == (FieldLookup("g", "S3", "geometry", ("properties.status", "felled")),
                           OperationStep("t", name, ("g",), unit))


def test_a_duplicate_answer_step_is_named() -> None:
    found = parse(plan(cell("a"), cell("b"), answer={"format": "number", "steps": ["a", "b", " a "]}))

    assert [(error.kind, error.field, error.wanted) for error in found] == [("malformed", "answer", "a")]


@pytest.mark.parametrize(("steps", "ok"), [
    ([field("g", "geometry", "S3"), op("t", "area", "g")], True),
    ([field("g", "geometry", "S3"), op("t", "count", "g")], False),
    ([field("f", "reference", "S2"), op("t", "area", "f")], False),
    ([field("g", "geometry", "S3"), op("t", "sum", "g")], False),
    ([field("g", "geometry", "S3"), op("t", "mean", "g")], False),
])
def test_a_column_of_geometries_is_its_own_shape(steps: list, ok: bool) -> None:
    # Review round 2 of 19.11.2026: area and length take geometries only; sum, mean and count never take them.
    found = parse(plan(*steps))

    assert isinstance(found, Plan) if ok else [(error.kind, error.position) for error in found] == [
        ("wrong_operands", 2)]
