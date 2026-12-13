"""Aggregate and extremum scalar operations (A4 #686): sum, mean, largest, smallest, full winning operand and
make_executors registration. Invented values only."""

from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.locators import Cell, Column
from genai_skopje.tools import scalar
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (Cited, Geometry, LookupResult, OperationResult, OperationStep,
                                         QuestionNumber, Series, Subject, ToolError, Value, shared_subject)
from genai_skopje.tools.registry import ToolContext, load_toolset
from genai_skopje.tools.scalar import make_executors, scalar_executors

SETTINGS = load_tool_settings()
EXECUTORS = scalar_executors(SETTINGS)
ROW_SUBJ = Subject("SRC_A", "Summary", "", "Total")
ALL_SCALAR_OPS = {"difference", "percent_change", "share", "ratio", "ratio_to_base", "pp_difference", "per_unit",
                  "greater", "sum", "mean", "largest", "smallest"}


def val(stored: float | str | bool | None, shown: str | None = None, *, unit: str = "ML", source: str = "SRC_A",
        sheet: str = "Summary", block: str = "", row: str = "Total", heading: str = "2024", ref: str = "B2",
        kind: str = "number") -> Value:
    text = repr(stored) if shown is None else shown
    cited = Cited(source, Cell(sheet, ref), text)
    return Value(kind, stored, text, unit, Subject(source, sheet, block, row), cited, heading=heading)


def cell(step: str, stored: float | str | bool | None, shown: str | None = None, **kw: object) -> LookupResult:
    return LookupResult(step, (val(stored, shown, **kw),))


def series_of(items: tuple, *, name: str = "amount", source: str = "SRC_B") -> LookupResult:
    cited = Cited(source, Column(name), name)
    return LookupResult("s", series=Series(name, items, cited))


def run(name: str, *operands: object, values: str = "stored", executors: dict | None = None,
        step_id: str = "op") -> OperationResult | ToolError:
    table = EXECUTORS if executors is None else executors
    args = tuple(getattr(op, "step", "q:1") if not isinstance(op, QuestionNumber) else op for op in operands)
    return table[name](OperationStep(step_id, name, args), operands, values)


@pytest.mark.parametrize(("name", "expected"), [("sum", 60.5), ("mean", 60.5 / 3)])
def test_sum_and_mean_over_many_skip_empty_and_carry_unit_and_cites(name: str, expected: float) -> None:
    v1 = val(10.0, ref="B2", heading="2022")
    empty = val(None, "", ref="C2", heading="2023", kind="empty")
    v2 = val(20.5, ref="D2", heading="2024")
    v3 = val(30.0, ref="E2", heading="2025")
    many = LookupResult("r", (v1, empty, v2, v3))

    res = run(name, many)

    assert isinstance(res, OperationResult)
    assert (res.name, res.kind, res.unit, res.winner) == (name, "number", "ML", None)
    assert res.value == pytest.approx(expected)
    assert res.cites == (v1.cited, v2.cited, v3.cited)
    assert res.subject == ROW_SUBJ


def test_sum_and_mean_over_many_handle_shown_percentages_and_conflicting_units() -> None:
    many = LookupResult("r", (
        val(0.25, "25%", unit="", ref="B2", heading="2023"),
        val(-0.035, "-3.5 %", unit="", ref="C2", heading="2024"),
    ))
    conflict = LookupResult("r2", (
        val(10.0, unit="ML", ref="B2", heading="2023"),
        val(20.0, unit="GWh", ref="C2", heading="2024"),
    ))

    s_shown = run("sum", many, values="shown")
    m_shown = run("mean", many, values="shown")
    s_conflict = run("sum", conflict, values="stored")

    assert isinstance(s_shown, OperationResult) and isinstance(m_shown, OperationResult)
    assert (s_shown.value, s_shown.unit) == (pytest.approx(21.5), "%")
    assert (m_shown.value, m_shown.unit) == (pytest.approx(10.75), "%")
    assert isinstance(s_conflict, OperationResult) and s_conflict.unit == ""


@pytest.mark.parametrize("name", ["sum", "mean"])
def test_sum_and_mean_over_many_reject_empty_and_non_number(name: str) -> None:
    only_empty = LookupResult("r", (val(None, "", ref="B2", kind="empty"),))
    with_marker = LookupResult("r", (val(10.0, ref="B2"), val("[c]", "[c]", ref="C2", kind="text")))

    assert run(name, only_empty) == ToolError("empty", 0, "args")
    assert run(name, with_marker) == ToolError("not_a_number", 0, "args", "[c]")


@pytest.mark.parametrize(("name", "expected"), [("sum", 1254.0), ("mean", 1254.0 / 5)])
def test_sum_and_mean_over_series_parse_numbers_and_skip_blanks(name: str, expected: float) -> None:
    col = series_of((None, "", "   ", 10.0, 2, "1,250.5", "-8\u00a0500", "+8,491.5"))

    for mode in ("stored", "shown"):
        res = run(name, col, values=mode)
        assert isinstance(res, OperationResult)
        assert (res.name, res.kind, res.unit, res.subject) == (name, "number", "", None)
        assert res.cites == (col.series.cited,)
        assert res.value == pytest.approx(expected)


@pytest.mark.parametrize("items", [(), (None, "", "   ")])
def test_sum_and_mean_over_empty_series_return_empty(items: tuple) -> None:
    for name in ("sum", "mean"):
        assert run(name, series_of(items)) == ToolError("empty", 0, "args")


@pytest.mark.parametrize(("bad_item", "wanted"), [
    ("text", "text"), (True, "True"), (Geometry("Point", (1.0, 2.0), "EPSG:27700"), None),
    (float("inf"), "inf"), ("9" * 400, "9" * 400),
])
def test_sum_and_mean_over_series_reject_non_numbers(bad_item: object, wanted: str | None) -> None:
    expected_wanted = str(bad_item) if wanted is None else wanted
    err = run("sum", series_of((1.0, bad_item)))

    assert err == ToolError("not_a_number", 0, "args", expected_wanted)


def test_sum_and_mean_over_multiple_one_operands() -> None:
    c1 = cell("a", 10.0, ref="B2", heading="2023")
    op1 = OperationResult("o", "difference", 15.0, "number", "ML",
                          (Cited("SRC_A", Cell("Summary", "C2"), "15"),), ROW_SUBJ)
    q = QuestionNumber(5.0, "5")

    s = run("sum", c1, op1, q)
    m = run("mean", c1, op1, q)

    assert isinstance(s, OperationResult) and isinstance(m, OperationResult)
    assert (s.value, s.unit, s.subject) == (pytest.approx(30.0), "ML", ROW_SUBJ)
    assert (m.value, m.unit, m.subject) == (pytest.approx(10.0), "ML", ROW_SUBJ)
    assert s.cites == (c1.values[0].cited, op1.cites[0])
    assert run("sum", c1, cell("b", "[z]", "[z]", kind="text", ref="C2")) == ToolError("not_a_number", 0, "args", "[z]")


def test_largest_and_smallest_of_a_row_return_winning_value_and_heading() -> None:
    v1 = val(10.0, ref="B2", heading="2022")
    v2 = val(25.5, ref="C2", heading="2023")
    v3 = val(18.0, ref="D2", heading="2024")
    row = LookupResult("r", (v1, v2, v3))

    big = run("largest", row)
    small = run("smallest", row)

    assert isinstance(big, OperationResult) and isinstance(small, OperationResult)
    assert big.winner is v2
    assert small.winner is v1
    assert (big.value, big.winner.heading, big.unit, big.subject) == (25.5, "2023", "ML", ROW_SUBJ)
    assert (small.value, small.winner.heading, small.unit, small.subject) == (10.0, "2022", "ML", ROW_SUBJ)
    assert big.value == big.winner.stored
    assert small.value == small.winner.stored
    assert big.cites == (v1.cited, v2.cited, v3.cited)


def test_largest_and_smallest_over_column_and_stacked_blocks() -> None:
    rows = LookupResult("col", (
        val(12.0, row="Alpha", heading="2024", ref="B2"),
        val(None, "", row="Blank", heading="2024", ref="B3", kind="empty"),
        val(34.0, row="Beta", heading="2024", ref="B4"),
    ))
    blocks = LookupResult("blk", (
        val(50.0, block="North", row="Total", heading="2024", ref="B2"),
        val(75.0, block="South", row="Total", heading="2024", ref="B9"),
    ))

    big_row = run("largest", rows)
    big_block = run("largest", blocks)

    assert isinstance(big_row, OperationResult) and isinstance(big_block, OperationResult)
    assert big_row.winner.subject.row == "Beta"
    assert big_block.winner.subject.block == "South"
    assert big_block.subject == Subject("SRC_A", "Summary", "", "Total")
    assert big_row.value == big_row.winner.stored
    assert big_block.value == big_block.winner.stored


def test_largest_and_smallest_over_one_operands_and_computed_results() -> None:
    r1 = OperationResult("r1", "percent_change", 12.5, "number", "%",
                         (Cited("SRC_A", Cell("Summary", "B2"), "12.5"),),
                         Subject("SRC_A", "Summary", "North", "Total"))
    r2 = OperationResult("r2", "percent_change", 24.0, "number", "%",
                         (Cited("SRC_A", Cell("Summary", "B9"), "24.0"),),
                         Subject("SRC_A", "Summary", "South", "Total"))
    r_unlabelled = OperationResult("r3", "percent_change", -3.0, "number", "%",
                                   (Cited("SRC_A", Cell("Summary", "B12"), "-3.0"),), None)
    c1 = cell("c1", 8.0, unit="kt", ref="B2", row="Alpha")
    c2 = cell("c2", 19.0, unit="kt", ref="B3", row="Beta")

    big_ops = run("largest", r1, r2, r_unlabelled)
    small_ops = run("smallest", r1, r2, r_unlabelled)
    big_cells = run("largest", c1, c2)

    assert isinstance(big_ops, OperationResult) and isinstance(small_ops, OperationResult)
    assert big_ops.winner is r2 and big_ops.value == big_ops.winner.value
    assert small_ops.winner is r_unlabelled and small_ops.value == small_ops.winner.value
    assert big_ops.subject is None
    assert big_ops.cites == (r1.cites[0], r2.cites[0], r_unlabelled.cites[0])
    assert isinstance(big_cells, OperationResult)
    assert big_cells.winner is c2.values[0] and big_cells.value == big_cells.winner.stored


def test_largest_and_smallest_in_shown_mode_read_percentages() -> None:
    v1 = val(0.25, "25%", unit="", ref="B2", heading="2023")
    v2 = val(-0.035, "-3.5 %", unit="", ref="C2", heading="2024")
    row = LookupResult("r", (v1, v2))

    big = run("largest", row, values="shown")
    small = run("smallest", row, values="shown")

    assert isinstance(big, OperationResult) and isinstance(small, OperationResult)
    assert (big.value, big.unit, big.winner) == (25.0, "%", v1)
    assert (small.value, small.unit, small.winner) == (-3.5, "%", v2)


def test_tie_only_when_the_extreme_value_is_equal() -> None:
    tie_max = LookupResult("r", (val(10.0, ref="B2", heading="2022"), val(25.0, ref="C2", heading="2023"),
                                 val(25.0, ref="D2", heading="2024")))
    tie_min = LookupResult("r", (val(10.0, ref="B2", heading="2022"), val(10.0, ref="C2", heading="2023"),
                                 val(25.0, ref="D2", heading="2024")))
    assert run("largest", tie_max) == ToolError("tie", 0, "args")
    assert run("smallest", tie_min) == ToolError("tie", 0, "args")
    ok_max = run("largest", tie_min)
    ok_min = run("smallest", tie_max)
    assert isinstance(ok_max, OperationResult) and ok_max.value == 25.0
    assert isinstance(ok_min, OperationResult) and ok_min.value == 10.0

    op_eq_a = OperationResult("ea", "difference", 25.0, "number", "ML", (), None)
    op_eq_b = OperationResult("eb", "difference", 25.0, "number", "ML", (), None)
    assert run("largest", op_eq_a, op_eq_b) == ToolError("tie", 0, "args")
    assert run("smallest", op_eq_a, op_eq_b) == ToolError("tie", 0, "args")

    # Same (subject, heading) or subject=None with different values returns the winning operand, never a tie.
    same_cell = LookupResult("r", (val(10.0, ref="B2", heading="2024"), val(25.0, ref="C2", heading="2024")))
    big_same = run("largest", same_cell)
    small_same = run("smallest", same_cell)
    assert isinstance(big_same, OperationResult)
    assert (big_same.value, big_same.winner) == (25.0, same_cell.values[1])
    assert isinstance(small_same, OperationResult)
    assert (small_same.value, small_same.winner) == (10.0, same_cell.values[0])

    op_a = OperationResult("a", "difference", 10.0, "number", "ML", (), ROW_SUBJ)
    op_b = OperationResult("b", "difference", 25.0, "number", "ML", (), ROW_SUBJ)
    big_ab = run("largest", op_a, op_b)
    small_ab = run("smallest", op_a, op_b)
    assert isinstance(big_ab, OperationResult)
    assert (big_ab.value, big_ab.winner, big_ab.subject) == (25.0, op_b, ROW_SUBJ)
    assert isinstance(small_ab, OperationResult) and (small_ab.value, small_ab.winner) == (10.0, op_a)

    op_none_a = OperationResult("na", "difference", 10.0, "number", "ML", (), None)
    op_none_b = OperationResult("nb", "difference", 25.0, "number", "ML", (), None)
    big_none = run("largest", op_none_a, op_none_b)
    assert isinstance(big_none, OperationResult)
    assert (big_none.value, big_none.winner, big_none.subject) == (25.0, op_none_b, None)


def test_empty_cell_one_operands_are_skipped_and_all_empty_fails() -> None:
    c1 = cell("c1", 10.0, "10", ref="B2", row="R1")
    empty1 = cell("e1", None, "", ref="B3", row="R2", kind="empty")
    c2 = cell("c2", 20.0, "20", ref="B4", row="R3")
    empty2 = cell("e2", None, "", ref="B5", row="R4", kind="empty")

    for mode in ("stored", "shown"):
        s = run("sum", c1, empty1, c2, values=mode)
        m = run("mean", c1, empty1, c2, values=mode)
        big = run("largest", c1, empty1, c2, values=mode)
        small = run("smallest", c1, empty1, c2, values=mode)
        expected_cites = (c1.values[0].cited, c2.values[0].cited)
        assert isinstance(s, OperationResult) and s.unit == "ML" and s.cites == expected_cites
        assert s.value == pytest.approx(30.0)
        assert isinstance(m, OperationResult) and m.value == pytest.approx(15.0)
        assert isinstance(big, OperationResult)
        assert (big.value, big.winner, big.cites) == (20.0, c2.values[0], expected_cites)
        assert isinstance(small, OperationResult) and (small.value, small.winner) == (10.0, c1.values[0])
        for name in ("sum", "mean", "largest", "smallest"):
            assert run(name, empty1, empty2, values=mode) == ToolError("empty", 0, "args")

    assert run("largest", empty1, QuestionNumber(5.0, "5")) == ToolError("wrong_operands", 0, "args")
    assert run("difference", c1, empty1) == ToolError("not_a_number", 0, "args", "")


def test_aggregate_and_extremum_wrong_operands_empty_not_a_number_and_over_limit() -> None:
    one = cell("a", 5.0)
    op = OperationResult("o", "difference", 5.0, "number", "ML", (), ROW_SUBJ)
    q = QuestionNumber(5.0, "5")
    many = LookupResult("m", (val(1.0, ref="B2", heading="2022"), val(2.0, ref="C2", heading="2023")))
    series = series_of((1.0, 2.0))

    for name in ("sum", "mean", "largest", "smallest"):
        assert run(name) == ToolError("wrong_operands", 0, "args")
        assert run(name, op) == ToolError("wrong_operands", 0, "args")
        assert run(name, q) == ToolError("wrong_operands", 0, "args")
        assert run(name, many, one) == ToolError("wrong_operands", 0, "args")
        assert run(name, series, one) == ToolError("wrong_operands", 0, "args")

    assert run("largest", series) == ToolError("wrong_operands", 0, "args")
    assert run("smallest", one, q) == ToolError("wrong_operands", 0, "args")
    assert run("largest", LookupResult("e", (val(None, "", ref="B2", kind="empty"),))) == ToolError("empty", 0, "args")
    assert run("largest", LookupResult("m", (val("[z]", "[z]", ref="B2", kind="text"),))) == ToolError(
        "not_a_number", 0, "args", "[z]")
    assert run("largest", one, cell("b", "[z]", "[z]", ref="C2", kind="text")) == ToolError(
        "not_a_number", 0, "args", "[z]")

    limited = scalar_executors(replace(SETTINGS, scalar_max_values=3))
    three_many = LookupResult("m3", tuple(val(float(i), ref=f"B{i + 1}", heading=str(i)) for i in range(3)))
    four_many = LookupResult("m4", tuple(val(float(i), ref=f"B{i + 1}", heading=str(i)) for i in range(4)))
    three_series = series_of((1.0, 2.0, 3.0))
    four_series = series_of((1.0, 2.0, 3.0, 4.0))
    three_ones = tuple(cell(f"c{i}", float(i), ref=f"B{i + 1}", row=f"R{i}") for i in range(3))
    four_ones = tuple(cell(f"c{i}", float(i), ref=f"B{i + 1}", row=f"R{i}") for i in range(4))

    assert isinstance(run("sum", three_many, executors=limited), OperationResult)
    assert run("sum", four_many, executors=limited) == ToolError("over_limit", 0, "args", "4")
    assert isinstance(run("sum", three_series, executors=limited), OperationResult)
    assert run("sum", four_series, executors=limited) == ToolError("over_limit", 0, "args", "4")
    assert isinstance(run("sum", *three_ones, executors=limited), OperationResult)
    assert run("sum", *four_ones, executors=limited) == ToolError("over_limit", 0, "args", "4")
    assert isinstance(run("largest", three_many, executors=limited), OperationResult)
    assert run("largest", four_many, executors=limited) == ToolError("over_limit", 0, "args", "4")
    assert isinstance(run("largest", *three_ones, executors=limited), OperationResult)
    assert run("largest", *four_ones, executors=limited) == ToolError("over_limit", 0, "args", "4")


def test_scalar_module_registers_via_make_executors_factory_without_constants(tmp_path: Path) -> None:
    for forbidden in ("EXECUTORS", "CATALOGUE", "FIT"):
        assert not hasattr(scalar, forbidden)

    custom_settings = replace(SETTINGS, scalar_max_values=2, error_max_closest=2)
    context = ToolContext(tmp_path, load_reader_settings(), custom_settings, None, {}, None)

    made = make_executors(context)
    toolset = load_toolset(context)

    assert set(made) == ALL_SCALAR_OPS
    assert ALL_SCALAR_OPS <= set(toolset.operations)
    three = tuple(cell(f"c{i}", float(i), ref=f"B{i + 1}", row=f"R{i}") for i in range(3))
    assert run("sum", *three, executors=dict(made)) == ToolError("over_limit", 0, "args", "3")
    unit_err = run("per_unit", cell("a", 10.0, unit="widgets"), cell("b", 2.0), executors=dict(made))
    assert isinstance(unit_err, ToolError) and unit_err.kind == "unknown_unit" and len(unit_err.closest) == 2
