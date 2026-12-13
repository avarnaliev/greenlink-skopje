"""Boundary tests for table operations (A5 #687): exact limit boundaries, duplicates threshold, set direction,
bool separation, geometry refusal and canonical sorted output. Invented values only."""

from dataclasses import replace

import pytest

from genai_skopje.locators import Column
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (Cited, Geometry, LookupResult, OperationResult, OperationStep, Series,
                                         ToolError)
from genai_skopje.tools.table import table_executors

SETTINGS = load_tool_settings()
EXECUTORS = table_executors(SETTINGS)
POINT = Geometry("Point", (0.0, 0.0), "EPSG:4326")


def series_of(step: str, values: tuple, *, source: str = "SRC_M1", column: str = "ref") -> LookupResult:
    return LookupResult(step, series=Series(column, values, Cited(source, Column(column), column)))


def run(name: str, *operands: object, values: str = "stored",
        executors: dict | None = None) -> OperationResult | ToolError:
    table = EXECUTORS if executors is None else executors
    args = tuple(getattr(op, "step", "q:1") for op in operands)
    return table[name](OperationStep("m", name, args), operands, values)


@pytest.mark.parametrize("name", ["count", "blank", "distinct", "duplicates"])
def test_exact_table_max_values_allowed_and_one_over_refused(name: str) -> None:
    lim = table_executors(replace(SETTINGS, table_max_values=3))
    ok = run(name, series_of("a", ("A", "B", "A")), executors=lim)
    over = run(name, series_of("a", ("A", "B", "A", "C")), executors=lim)

    assert isinstance(ok, OperationResult)
    assert over == ToolError("over_limit", 0, "args", "4")


@pytest.mark.parametrize("name", ["distinct", "duplicates"])
def test_exact_table_max_keys_allowed_and_one_over_refused(name: str) -> None:
    lim = table_executors(replace(SETTINGS, table_max_keys=2))
    # 5 values but exactly 2 distinct keys -> allowed.
    ok = run(name, series_of("a", ("A", "B", "A", "B", None)), executors=lim)
    over = run(name, series_of("a", ("A", "B", "C")), executors=lim)

    assert isinstance(ok, OperationResult)
    assert over == ToolError("over_limit", 0, "args", "3")


def test_duplicates_excludes_singletons_and_keeps_repeated_keys() -> None:
    res = run("duplicates", series_of("a", ("once", "twice", "twice", "thrice", "thrice", "thrice")))

    assert isinstance(res, OperationResult)
    assert res.value == ("thrice", "twice")


def test_only_in_first_is_directional() -> None:
    a = series_of("a", ("only_a", "shared"), source="SRC_A")
    b = series_of("b", ("shared", "only_b"), source="SRC_B")

    assert run("only_in_first", a, b).value == ("only_a",)
    assert run("only_in_first", b, a).value == ("only_b",)


def test_bool_keys_never_match_numbers_or_strings() -> None:
    assert run("distinct", series_of("a", (True, 1, "1", "True"))).value == 3
    assert run("distinct", series_of("b", (False, 0, "0", "False"))).value == 3
    assert run("in_both", series_of("x", (True,)), series_of("y", (1,))).value == ()
    assert run("in_both", series_of("x", (True,)), series_of("y", ("True",))).value == ()
    assert run("in_both", series_of("x", (False,)), series_of("y", (0,))).value == ()


@pytest.mark.parametrize("name", ["count", "blank", "distinct", "duplicates"])
def test_geometry_series_refused_by_unary_table_ops(name: str) -> None:
    assert run(name, series_of("g", (POINT,), column="geometry")) == ToolError("wrong_operands", 0, "args")


def test_list_result_is_sorted_and_canonical() -> None:
    a = series_of("a", (" z ", 10.0, 2, 1.5, "a"))
    b = series_of("b", ("other",))

    assert run("only_in_first", a, b).value == ("1.5", "10", "2", "a", "z")
