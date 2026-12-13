"""Tests for table operations count, blank and distinct (A5 #687): SERIES, MANY (stored/shown), LIST (count only),
canonical key normalization, citations, subjects, limits and error handling. Invented values only."""

from dataclasses import replace

import pytest

from genai_skopje.locators import Cell, Column, Key
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (Cited, Geometry, LookupResult, OperationResult, OperationStep, QuestionNumber,
                                         Series, Subject, ToolError, Value)
from genai_skopje.tools.table import table_executors

SETTINGS = load_tool_settings()
EXECUTORS = table_executors(SETTINGS)
POINT = Geometry("Point", (1.0, 2.0), "EPSG:4326")


def series_of(step: str, values: tuple, *, source: str = "SRC_T1", column: str = "reference") -> LookupResult:
    cited = Cited(source, Column(column), column)
    return LookupResult(step, series=Series(column, values, cited))


def cell_val(stored: object, shown: str | None = None, *, kind: str = "number", source: str = "SRC_W1",
             sheet: str = "Data", block: str = "", row: str = "Total", ref: str = "B2",
             heading: str = "2024") -> Value:
    text = "" if shown is None and stored is None else (str(stored) if shown is None else shown)
    cited = Cited(source, Cell(sheet, ref), text)
    return Value(kind, stored, text, "", Subject(source, sheet, block, row), cited, heading=heading)


def record_val(stored: object, shown: str, *, kind: str = "number", source: str = "SRC_T1",
               key_field: str = "reference", key_value: str = "R1") -> Value:
    cited = Cited(source, Key(key_field, key_value), shown)
    return Value(kind, stored, shown, "", Subject(source, row=f"{key_field}={key_value}"), cited)


def run(name: str, *operands: object, values: str = "stored",
        executors: dict | None = None) -> OperationResult | ToolError:
    table = EXECUTORS if executors is None else executors
    args = tuple(getattr(op, "step", "q:1") for op in operands)
    return table[name](OperationStep("t", name, args), operands, values)


# --- count ---

def test_count_series_counts_all_entries_including_blanks() -> None:
    col = series_of("a", ("T1", None, "", "   ", "T2", "T1"))
    res = run("count", col)

    assert isinstance(res, OperationResult)
    assert res == OperationResult("t", "count", 6, "number", "", (col.series.cited,), None)
    assert type(res.value) is int


def test_count_empty_series_is_zero() -> None:
    col = series_of("a", ())
    res = run("count", col)

    assert isinstance(res, OperationResult)
    assert res.value == 0
    assert res.cites == (col.series.cited,)


def test_count_many_counts_all_values_and_keeps_subject_and_cites() -> None:
    v1 = cell_val(10.0, "10", ref="B2")
    v2 = cell_val(None, "", kind="empty", ref="C2")
    v3 = cell_val("  ", "  ", kind="text", ref="D2")
    row = LookupResult("r", (v1, v2, v3))

    res = run("count", row)

    assert isinstance(res, OperationResult)
    assert res.value == 3
    assert res.cites == (v1.cited, v2.cited, v3.cited)
    assert res.subject == Subject("SRC_W1", "Data", "", "Total")


def test_count_list_counts_operation_result_and_preserves_cites() -> None:
    cited = Cited("SRC_T1", Column("reference"), "reference")
    keys = OperationResult("o", "duplicates", ("A", "B", "C"), "list", "", (cited,), None)
    empty = OperationResult("e", "duplicates", (), "list", "", (cited,), None)

    res = run("count", keys)
    res_empty = run("count", empty)

    assert isinstance(res, OperationResult) and res.value == 3 and res.cites == (cited,)
    assert isinstance(res_empty, OperationResult) and res_empty.value == 0 and res_empty.cites == (cited,)


def test_count_rejects_wrong_operands_and_geometries() -> None:
    col = series_of("a", ("T1",))
    num_res = OperationResult("n", "count", 1, "number", "", (col.series.cited,), None)
    bool_res = OperationResult("b", "greater", True, "bool", "", (col.series.cited,), None)
    geom_series = series_of("g", (POINT,), column="geometry")
    geom_val = Value("geometry", None, "Point", "", Subject("SRC_T1", row="id=1"),
                     Cited("SRC_T1", Key("id", "1"), "1"), POINT)

    assert run("count") == ToolError("wrong_operands", 0, "args")
    assert run("count", col, col) == ToolError("wrong_operands", 0, "args")
    assert run("count", QuestionNumber(5.0, "5")) == ToolError("wrong_operands", 0, "args")
    assert run("count", num_res) == ToolError("wrong_operands", 0, "args")
    assert run("count", bool_res) == ToolError("wrong_operands", 0, "args")
    assert run("count", geom_series) == ToolError("wrong_operands", 0, "args")
    assert run("count", LookupResult("gm", (geom_val,))) == ToolError("wrong_operands", 0, "args")


def test_count_respects_table_max_values_limit() -> None:
    small = table_executors(replace(SETTINGS, table_max_values=3))
    cited = Cited("SRC_T1", Column("reference"), "reference")
    assert run("count", series_of("a", ("1", "2", "3")), executors=small).value == 3
    assert run("count", series_of("a", ("1", "2", "3", "4")), executors=small) == ToolError(
        "over_limit", 0, "args", "4")
    many_ok = LookupResult("m", tuple(cell_val(float(i), ref=f"B{i+1}") for i in range(3)))
    many_over = LookupResult("m", tuple(cell_val(float(i), ref=f"B{i+1}") for i in range(4)))
    assert run("count", many_ok, executors=small).value == 3
    assert run("count", many_over, executors=small) == ToolError("over_limit", 0, "args", "4")
    list_over = OperationResult("o", "duplicates", ("a", "b", "c", "d"), "list", "", (cited,), None)
    assert run("count", list_over, executors=small) == ToolError("over_limit", 0, "args", "4")


# --- blank ---

def test_blank_series_counts_none_empty_and_whitespace_only() -> None:
    col = series_of("a", (None, "", "   ", "\t\n", "0", 0, 0.0, False, "T1"))
    res = run("blank", col)

    assert isinstance(res, OperationResult)
    assert res == OperationResult("t", "blank", 4, "number", "", (col.series.cited,), None)
    assert run("blank", series_of("e", ())).value == 0


def test_blank_many_stored_and_shown_modes() -> None:
    # Stored mode: empty, None/whitespace text, whitespace date are blank; 0.0, False, "[z]" are non-blank.
    vals = (
        cell_val(None, "", kind="empty", ref="B2"),
        cell_val("   ", "   ", kind="text", ref="C2"),
        cell_val("", "", kind="date", ref="D2"),
        cell_val(0.0, "0", kind="number", ref="E2"),
        cell_val(False, "FALSE", kind="bool", ref="F2"),
        cell_val("[z]", "[z]", kind="text", ref="G2"),
    )
    row = LookupResult("r", vals)
    assert run("blank", row, values="stored").value == 3

    # Shown mode on workbook cells: cell with stored 5.0 but blank shown text counts as blank; Key record ignores shown.
    hidden = cell_val(5.0, "   ", kind="number", ref="B3")
    rec = record_val(5.0, "   ", kind="number")
    assert run("blank", LookupResult("h", (hidden,)), values="stored").value == 0
    assert run("blank", LookupResult("h", (hidden,)), values="shown").value == 1
    assert run("blank", LookupResult("k", (rec,)), values="shown").value == 0


def test_blank_rejects_list_geometries_and_over_limit() -> None:
    cited = Cited("SRC_T1", Column("reference"), "reference")
    lst = OperationResult("o", "duplicates", ("A",), "list", "", (cited,), None)
    small = table_executors(replace(SETTINGS, table_max_values=2))

    assert run("blank") == ToolError("wrong_operands", 0, "args")
    assert run("blank", series_of("a", ("1",)), series_of("b", ("2",))) == ToolError("wrong_operands", 0, "args")
    assert run("blank", lst) == ToolError("wrong_operands", 0, "args")
    assert run("blank", QuestionNumber(1.0, "1")) == ToolError("wrong_operands", 0, "args")
    assert run("blank", series_of("g", (POINT,), column="geometry")) == ToolError("wrong_operands", 0, "args")
    assert run("blank", series_of("a", ("1", "2", "3")), executors=small) == ToolError("over_limit", 0, "args", "3")


# --- distinct ---

def test_distinct_series_canonical_keys_and_bool_separation() -> None:
    # " 1 ", "1", 1, 1.0 -> "1"; 0, 0.0, -0.0, "0" -> "0"; 1.5, "1.5" -> "1.5"; "TPO1" != "tpo1"; True/False separate.
    col = series_of("a", (" 1 ", "1", 1, 1.0, 0, 0.0, -0.0, "0", 1.5, "1.5", "TPO1", "tpo1",
                          True, False, "True", None, "", "   "))
    res = run("distinct", col)

    # Distinct non-blank keys: "1", "0", "1.5", "TPO1", "tpo1", "True", bool(True), bool(False) -> 8
    assert isinstance(res, OperationResult)
    assert res == OperationResult("t", "distinct", 8, "number", "", (col.series.cited,), None)


def test_distinct_all_blank_or_empty_is_zero() -> None:
    assert run("distinct", series_of("a", (None, "", "  "))).value == 0
    assert run("distinct", series_of("b", ())).value == 0


def test_distinct_many_stored_vs_shown_and_date_separation() -> None:
    c1 = cell_val(1.001, "1", ref="B2")
    c2 = cell_val(1.002, " 1 ", ref="C2")
    c3 = cell_val(None, "", kind="empty", ref="D2")
    row = LookupResult("r", (c1, c2, c3))

    assert run("distinct", row, values="stored").value == 2
    assert run("distinct", row, values="shown").value == 1

    # Date and text with the same string stay distinct in stored mode.
    d1 = cell_val("2024-01-01", "2024-01-01", kind="date", ref="B3")
    t1 = cell_val("2024-01-01", "2024-01-01", kind="text", ref="C3")
    assert run("distinct", LookupResult("dt", (d1, t1)), values="stored").value == 2

    # Key-cited record ignores shown mode.
    r1 = record_val(1.001, "1", key_value="R1")
    r2 = record_val(1.002, "1", key_value="R2")
    assert run("distinct", LookupResult("rk", (r1, r2)), values="shown").value == 2


def test_distinct_errors_and_limits() -> None:
    small_vals = table_executors(replace(SETTINGS, table_max_values=3))
    small_keys = table_executors(replace(SETTINGS, table_max_keys=2))

    assert run("distinct") == ToolError("wrong_operands", 0, "args")
    assert run("distinct", series_of("a", ("1",)), series_of("b", ("2",))) == ToolError("wrong_operands", 0, "args")
    # Non-finite float rejected.
    assert run("distinct", series_of("a", (float("nan"),))) == ToolError("wrong_operands", 0, "args")
    assert run("distinct", series_of("a", (float("inf"),))) == ToolError("wrong_operands", 0, "args")
    bad_cell = cell_val(float("nan"), "NaN", ref="B2")
    assert run("distinct", LookupResult("m", (bad_cell,))) == ToolError("not_a_number", 0, "args", "NaN")

    # table_max_values and table_max_keys boundaries.
    assert run("distinct", series_of("a", ("1", "2", "3", "4")), executors=small_vals) == ToolError(
        "over_limit", 0, "args", "4")
    # 4 total values but only 2 distinct keys -> succeeds with table_max_keys=2.
    assert run("distinct", series_of("a", ("A", "B", "A", "B")), executors=small_keys).value == 2
    # 3 distinct keys -> exceeds table_max_keys=2.
    assert run("distinct", series_of("a", ("A", "B", "C")), executors=small_keys) == ToolError(
        "over_limit", 0, "args", "3")

    # Invalid values mode raises ValueError.
    with pytest.raises(ValueError, match="values mode"):
        run("count", series_of("a", ("1",)), values="displayed")
