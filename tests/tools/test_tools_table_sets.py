"""Tests for table set operations duplicates, only_in_first, in_both and make_executors / load_toolset integration
(A5 #687): cross-type canonical key matching (CSV text vs GPKG int/float), bool separation, empty/filtered series,
citations, limits and composition with count. Invented values only."""

from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.locators import Cell, Column
from genai_skopje.tools import table as table_module
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (Cited, Geometry, LookupResult, OperationResult, OperationStep, QuestionNumber,
                                         Series, Subject, ToolError, Value)
from genai_skopje.tools.registry import ToolContext, load_toolset
from genai_skopje.tools.table import table_executors

SETTINGS = load_tool_settings()
EXECUTORS = table_executors(SETTINGS)
POINT = Geometry("Point", (1.0, 2.0), "EPSG:4326")


def series_of(step: str, values: tuple, *, source: str = "SRC_T1", column: str = "reference") -> LookupResult:
    cited = Cited(source, Column(column), column)
    return LookupResult(step, series=Series(column, values, cited))


def run(name: str, *operands: object, values: str = "stored",
        executors: dict | None = None) -> OperationResult | ToolError:
    table = EXECUTORS if executors is None else executors
    args = tuple(getattr(op, "step", "q:1") for op in operands)
    return table[name](OperationStep("t", name, args), operands, values)


# --- duplicates ---

def test_duplicates_canonical_keys_sorting_and_bool_separation() -> None:
    col = series_of("a", (" 1 ", 1, 1.0, "TPO2", "TPO2", "TPO1", "tpo1", True, 1, False, 0, -0.0,
                          1.5, "1.5", None, "", "   "))
    res = run("duplicates", col)

    # Duplicates: "0" (0 and -0.0), "1" (" 1 ", 1, 1.0, 1), "1.5" (1.5 and "1.5"), "TPO2".
    # Not duplicates: "TPO1"/"tpo1" (case differs), True (once, != 1), False (once, != 0).
    assert isinstance(res, OperationResult)
    assert res == OperationResult("t", "duplicates", ("0", "1", "1.5", "TPO2"), "list", "", (col.series.cited,), None)


def test_duplicates_bool_repeats_separately() -> None:
    col = series_of("a", (True, True, False, 0, "True"))
    res = run("duplicates", col)

    assert isinstance(res, OperationResult)
    assert res.value == ("True",)


def test_duplicates_no_repeats_returns_empty_tuple_and_empty_series_errors() -> None:
    assert run("duplicates", series_of("a", ("A", "B", "C", None, ""))).value == ()
    assert run("duplicates", series_of("b", ())) == ToolError("empty", 0, "args")
    assert run("duplicates", series_of("c", (None, "", "  "))) == ToolError("empty", 0, "args")


def test_duplicates_rejects_non_series_geometries_and_limits() -> None:
    cell_val = Value("number", 1.0, "1", "", Subject("SRC_W1", "S", "", "R"), Cited("SRC_W1", Cell("S", "B2"), "1"))
    many = LookupResult("m", (cell_val,))
    cited = Cited("SRC_T1", Column("reference"), "reference")
    lst = OperationResult("o", "duplicates", ("A",), "list", "", (cited,), None)
    small_vals = table_executors(replace(SETTINGS, table_max_values=3))
    small_keys = table_executors(replace(SETTINGS, table_max_keys=2))

    assert run("duplicates") == ToolError("wrong_operands", 0, "args")
    assert run("duplicates", series_of("a", ("1",)), series_of("b", ("1",))) == ToolError("wrong_operands", 0, "args")
    assert run("duplicates", many) == ToolError("wrong_operands", 0, "args")
    assert run("duplicates", lst) == ToolError("wrong_operands", 0, "args")
    assert run("duplicates", QuestionNumber(1.0, "1")) == ToolError("wrong_operands", 0, "args")
    assert run("duplicates", series_of("g", (POINT,), column="geometry")) == ToolError("wrong_operands", 0, "args")
    assert run("duplicates", series_of("n", (float("nan"),))) == ToolError("wrong_operands", 0, "args")
    assert run("duplicates", series_of("a", ("1", "2", "3", "4")), executors=small_vals) == ToolError(
        "over_limit", 0, "args", "4")
    assert run("duplicates", series_of("a", ("A", "B", "C")), executors=small_keys) == ToolError(
        "over_limit", 0, "args", "3")
    with pytest.raises(ValueError, match="values mode"):
        run("duplicates", series_of("a", ("1",)), values="bad")


# --- only_in_first ---

def test_only_in_first_cross_type_canonical_matching() -> None:
    csv_col = series_of("a", ("TPO1", "1", " 2 ", "1.5", None, ""), source="SRC_CSV", column="reference")
    gpkg_col = series_of("b", (1, 2.0, 1.5, 3, "TPO1"), source="SRC_GPKG", column="trees.reference")

    res_ab = run("only_in_first", csv_col, gpkg_col)
    res_ba = run("only_in_first", gpkg_col, csv_col)

    assert res_ab == OperationResult("t", "only_in_first", (), "list", "",
                                     (csv_col.series.cited, gpkg_col.series.cited), None)
    assert res_ba == OperationResult("t", "only_in_first", ("3",), "list", "",
                                     (gpkg_col.series.cited, csv_col.series.cited), None)


def test_only_in_first_case_bool_whitespace_and_floats() -> None:
    a = series_of("a", ("TPO1", " 1 ", True, 1.25, -0.0, "extra"), source="SRC_A")
    b = series_of("b", ("tpo1", 1, "True", 1.25, 0), source="SRC_B")

    res = run("only_in_first", a, b)

    # " 1 " == 1, 1.25 == 1.25, -0.0 == 0 -> excluded.
    # "TPO1" != "tpo1", True != "True", "extra" not in b -> kept, sorted canonically.
    assert isinstance(res, OperationResult)
    assert res.value == ("TPO1", "True", "extra")
    assert res.cites == (a.series.cited, b.series.cited)


def test_only_in_first_empty_side_errors_and_self_compare_dedup_cites() -> None:
    a = series_of("a", ("B", "A", None), source="SRC_A")
    empty = series_of("e", (), source="SRC_B")
    all_blank = series_of("bl", (None, "", "  "), source="SRC_C")

    assert run("only_in_first", empty, a) == ToolError("empty", 0, "args")
    assert run("only_in_first", a, empty) == ToolError("empty", 0, "args")
    assert run("only_in_first", all_blank, a) == ToolError("empty", 0, "args")
    assert run("only_in_first", a, all_blank) == ToolError("empty", 0, "args")
    same = run("only_in_first", a, a)
    assert same.value == ()
    assert same.cites == (a.series.cited,)


# --- in_both ---

def test_in_both_cross_type_canonical_matching_and_bool_separation() -> None:
    csv_col = series_of("a", ("TPO1", "1", " 2 ", "only_a", True, 1.75), source="SRC_CSV")
    gpkg_col = series_of("b", (1, 2.0, "TPO1", "only_b", False, "1.75"), source="SRC_GPKG")

    res = run("in_both", csv_col, gpkg_col)

    assert res == OperationResult("t", "in_both", ("1", "1.75", "2", "TPO1"), "list", "",
                                  (csv_col.series.cited, gpkg_col.series.cited), None)

    both_bool = run("in_both", series_of("x", (True, 1)), series_of("y", (True, "1")))
    assert both_bool.value == ("1", "True")

    disjoint = run("in_both", series_of("x", ("A",)), series_of("y", ("B",)))
    assert disjoint.value == ()
    assert run("in_both", series_of("x", ()), series_of("y", ("B",))) == ToolError("empty", 0, "args")
    assert run("in_both", series_of("x", ("A",)), series_of("y", ())) == ToolError("empty", 0, "args")
    assert run("in_both", series_of("x", (None, "  ")), series_of("y", ("B",))) == ToolError("empty", 0, "args")
    assert run("in_both", series_of("x", ("A",)), series_of("y", (None, ""))) == ToolError("empty", 0, "args")


@pytest.mark.parametrize("name", ["only_in_first", "in_both"])
def test_binary_set_ops_errors_and_limits(name: str) -> None:
    a = series_of("a", ("1", "2"))
    b = series_of("b", ("2", "3"))
    cell_val = Value("number", 1.0, "1", "", Subject("SRC_W1", "S", "", "R"), Cited("SRC_W1", Cell("S", "B2"), "1"))
    many = LookupResult("m", (cell_val,))
    small_vals = table_executors(replace(SETTINGS, table_max_values=2))
    small_keys = table_executors(replace(SETTINGS, table_max_keys=2))

    assert run(name, a) == ToolError("wrong_operands", 0, "args")
    assert run(name, a, b, a) == ToolError("wrong_operands", 0, "args")
    assert run(name, many, b) == ToolError("wrong_operands", 0, "args")
    assert run(name, a, many) == ToolError("wrong_operands", 0, "args")
    assert run(name, series_of("g", (POINT,), column="geometry"), b) == ToolError("wrong_operands", 0, "args")
    assert run(name, a, series_of("g", (POINT,), column="geometry")) == ToolError("wrong_operands", 0, "args")
    assert run(name, series_of("n", (float("inf"),)), b) == ToolError("wrong_operands", 0, "args")
    assert run(name, a, series_of("n", (float("-inf"),))) == ToolError("wrong_operands", 0, "args")

    # table_max_values checked on both sides.
    assert run(name, series_of("a", ("1", "2", "3")), b, executors=small_vals) == ToolError(
        "over_limit", 0, "args", "3")
    assert run(name, a, series_of("b", ("1", "2", "3")), executors=small_vals) == ToolError(
        "over_limit", 0, "args", "3")
    # table_max_keys checked on both sides.
    assert run(name, series_of("a", ("1", "2", "3")), b, executors=small_keys) == ToolError(
        "over_limit", 0, "args", "3")
    assert run(name, a, series_of("b", ("1", "2", "3")), executors=small_keys) == ToolError(
        "over_limit", 0, "args", "3")
    with pytest.raises(ValueError, match="values mode"):
        run(name, a, b, values="invalid")


# --- composition and registry ---

def test_count_over_set_op_list_chains_cites() -> None:
    a = series_of("a", ("T1", "T2", "T3"), source="SRC_A", column="ref")
    b = series_of("b", ("T2", "T4"), source="SRC_B", column="order_id")

    diff = run("only_in_first", a, b)
    cnt = run("count", diff)

    assert isinstance(diff, OperationResult) and diff.value == ("T1", "T3")
    assert isinstance(cnt, OperationResult) and cnt.value == 2
    assert cnt.cites == (a.series.cited, b.series.cited)


def test_load_toolset_registers_all_six_table_operations(tmp_path: Path) -> None:
    for forbidden in ("EXECUTORS", "CATALOGUE", "FIT"):
        assert not hasattr(table_module, forbidden)
    ctx = ToolContext(tmp_path, load_reader_settings(), replace(SETTINGS, table_max_values=2), None, {}, None)
    toolset = load_toolset(ctx, modules=("genai_skopje.tools.table",))

    assert set(toolset.operations) == {"count", "blank", "distinct", "duplicates", "only_in_first", "in_both"}
    assert not toolset.lookups
    assert toolset.operations["count"](OperationStep("c", "count", ("a",)),
                                       (series_of("a", ("1", "2", "3")),), "stored") == ToolError(
        "over_limit", 0, "args", "3")
