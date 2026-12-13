"""The executor of a plan (#680 plan, step 6, 20.11.2026): the steps through the tools in their order, a step's
operands from earlier results, and the first failure stops the plan. Invented catalogues and fake tools only."""

from types import MappingProxyType

import pytest

from genai_skopje.answering.execute import Execution, run_plan
from genai_skopje.locators import Cell
from genai_skopje.tools.contract import (Cited, LookupResult, OperationResult, QuestionNumber, Subject, ToolError,
                                         Value)
from genai_skopje.tools.registry import Toolset
from tools.toolsfixtures import CATALOGUES, cell, op, parse, plan

QUESTION = "By how much did the total change, and is it over 4,000?"


def value(step_id: str, stored: float) -> LookupResult:
    cited = Cited("SRC_1", Cell("Results", "C3"), f"{stored}")
    return LookupResult(step_id, (Value("number", stored, f"{stored}", "ML", Subject("SRC_1", "Results", "", "Total"),
                                        cited, heading="2032"),))


def result(step_id: str, name: str, number: float) -> OperationResult:
    return OperationResult(step_id, name, number, "number", "ML", ())


class Calls:
    def __init__(self) -> None:
        self.seen: list[tuple] = []

    def lookup(self, step, catalogue, values):
        self.seen.append(("lookup", step.id, catalogue, values))
        return value(step.id, {"a": 2.5, "b": 2.0}[step.id])

    def difference(self, step, operands, values):
        self.seen.append(("difference", step.id, operands, values))
        return result(step.id, "difference", operands[0].values[0].stored - operands[1].values[0].stored)


def tools(lookups: dict, operations: dict) -> Toolset:
    return Toolset(None, None, MappingProxyType(lookups), MappingProxyType(operations))


def two_cells_and_difference():
    found = parse(plan(cell("a"), cell("b", column="2031"), op("c", "difference", "a", "b"), values="shown"),
                  QUESTION)
    assert not isinstance(found, tuple), found
    return found


def test_the_steps_run_in_order_with_the_full_catalogue_and_the_earlier_results() -> None:
    calls = Calls()
    executed = run_plan(two_cells_and_difference(), tools({"cell": calls.lookup}, {"difference": calls.difference}),
                        CATALOGUES)

    assert executed.status == "ok" and executed.codes == ()
    assert [(kind, step) for kind, step, *_ in calls.seen] == [("lookup", "a"), ("lookup", "b"), ("difference", "c")]
    assert calls.seen[0][2] is CATALOGUES["S1"] and calls.seen[0][3] == "shown"
    assert calls.seen[2][2] == (executed.results["a"], executed.results["b"]) and calls.seen[2][3] == "shown"
    assert executed.results["c"].value == 0.5 and list(executed.results) == ["a", "b", "c"]


def test_a_number_of_the_question_goes_to_its_operation_as_it_is() -> None:
    found = parse({"values": "stored", "steps": [cell("a"), op("c", "greater", "a", "q:4,000")],
                   "answer": {"format": "yes_no", "steps": ["c"]}}, QUESTION)
    seen = []

    def greater(step, operands, values):
        seen.append(operands)
        return OperationResult(step.id, "greater", True, "bool", "", ())

    executed = run_plan(found, tools({"cell": Calls().lookup}, {"greater": greater}), CATALOGUES)

    assert executed.status == "ok" and seen[0][1] == QuestionNumber(4000.0, "4,000")


def test_a_plan_with_a_step_no_tool_executes_runs_nothing() -> None:
    calls = Calls()

    executed = run_plan(two_cells_and_difference(), tools({}, {"difference": calls.difference}), CATALOGUES)

    assert executed == Execution("not_available", {}, ("not_available_at_1", "not_available_at_2"))
    assert calls.seen == []


def test_the_first_error_of_a_tool_stops_the_plan_at_its_position() -> None:
    calls = Calls()

    def lookup(step, catalogue, values):
        return calls.lookup(step, catalogue, values) if step.id == "a" else ToolError("unknown_row", 9, "row", "x")

    executed = run_plan(two_cells_and_difference(), tools({"cell": lookup}, {"difference": calls.difference}),
                        CATALOGUES)

    assert (executed.status, executed.codes, list(executed.results)) == ("failed", ("unknown_row_at_2",), ["a"])
    assert [step for _, step, *_ in calls.seen] == ["a"]


def test_a_tool_that_raises_is_a_crash_of_its_step_and_the_plan_stops() -> None:
    def lookup(step, catalogue, values):
        raise KeyError("a bug in a tool")

    executed = run_plan(two_cells_and_difference(), tools({"cell": lookup}, {"difference": Calls().difference}),
                        CATALOGUES)

    assert (executed.status, executed.codes, dict(executed.results)) == ("crashed", ("tool_crash_at_1",), {})


@pytest.mark.parametrize("wrong", [None, result("a", "difference", 1.0), "4,763"])
def test_a_lookup_that_gives_no_lookup_result_is_a_crash(wrong: object) -> None:
    executed = run_plan(two_cells_and_difference(), tools({"cell": lambda *args: wrong},
                                                          {"difference": Calls().difference}), CATALOGUES)

    assert (executed.status, executed.codes) == ("crashed", ("wrong_result_at_1",))


@pytest.mark.parametrize("wrong", [None, value("c", 1.0)])
def test_an_operation_that_gives_no_operation_result_is_a_crash(wrong: object) -> None:
    executed = run_plan(two_cells_and_difference(), tools({"cell": Calls().lookup},
                                                          {"difference": lambda *args: wrong}), CATALOGUES)

    assert (executed.status, executed.codes, list(executed.results)) == ("crashed", ("wrong_result_at_3",),
                                                                         ["a", "b"])


def test_every_lookup_kind_finds_its_executor() -> None:
    found = parse({"values": "stored", "steps": [
        {"id": "a", "do": "row", "source": "S1", "sheet": "Results", "row": "Total"},
        {"id": "b", "do": "column", "source": "S1", "sheet": "Results", "column": "2032"},
        {"id": "c", "do": "note", "source": "S1", "sheet": "Notes", "note": 1},
        {"id": "d", "do": "record", "source": "S2", "where": "reference=T1", "column": "status"},
        {"id": "e", "do": "field", "source": "S2", "column": "status"}],
        "answer": {"format": "text", "steps": ["c"]}}, QUESTION)
    seen = []

    def lookup(step, catalogue, values):
        seen.append((type(step).__name__, catalogue.alias))
        return value(step.id, 1.0)

    executed = run_plan(found, tools({kind: lookup for kind in ("row", "column", "note", "record", "field")}, {}),
                        CATALOGUES)

    assert executed.status == "ok"
    assert seen == [("RowLookup", "S1"), ("ColumnLookup", "S1"), ("NoteLookup", "S1"), ("RecordLookup", "S2"),
                    ("FieldLookup", "S2")]


# B4 (#681, 20.11.2026): the error of the failed step, for the model's revision.

def test_a_failed_step_gives_its_error_with_the_closest_labels() -> None:
    calls = Calls()

    def lookup(step, catalogue, values):
        if step.id == "a":
            return calls.lookup(step, catalogue, values)
        return ToolError("unknown_row", 2, "row", "Totl", ("Total", "Totals"))

    executed = run_plan(two_cells_and_difference(), tools({"cell": lookup}, {"difference": calls.difference}),
                        CATALOGUES)

    assert executed.error == ToolError("unknown_row", 2, "row", "Totl", ("Total", "Totals"))
    assert executed.codes == ("unknown_row_at_2",)


def test_the_error_of_a_tool_is_placed_at_its_step_whatever_position_the_tool_gave() -> None:
    def difference(step, operands, values):
        return ToolError("unknown_unit", 0, "unit", "kg")

    executed = run_plan(two_cells_and_difference(), tools({"cell": Calls().lookup}, {"difference": difference}),
                        CATALOGUES)

    assert executed.error == ToolError("unknown_unit", 3, "unit", "kg")
    assert executed.codes == ("unknown_unit_at_3",)


def _raises(step, catalogue, values):
    raise KeyError("a bug in a tool")


@pytest.mark.parametrize("lookups, status", [
    ({"cell": Calls().lookup}, "ok"),
    ({}, "not_available"),
    ({"cell": _raises}, "crashed"),
    ({"cell": lambda *args: None}, "crashed"),
])
def test_only_a_tool_error_gives_an_error(lookups: dict, status: str) -> None:
    executed = run_plan(two_cells_and_difference(), tools(lookups, {"difference": Calls().difference}), CATALOGUES)

    assert (executed.status, executed.error) == (status, None)
