"""Scalar operations (A4 #686): binary arithmetic, value modes (stored/shown with %), citations and subjects.
Invented values only."""

import pytest

from genai_skopje.locators import Cell, Column, Key
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (Cited, Geometry, LookupResult, OperationResult, OperationStep,
                                         QuestionNumber, Series, Subject, ToolError, Value, shared_subject)
from genai_skopje.tools.scalar import scalar_executors

SETTINGS = load_tool_settings()
EXECUTORS = scalar_executors(SETTINGS)


def cell(step: str, stored: float | str | bool | None, shown: str | None = None, *, unit: str = "",
         source: str = "SRC_A", sheet: str = "Summary", block: str = "North", row: str = "Total",
         heading: str = "2024", ref: str = "B2", kind: str = "number") -> LookupResult:
    text = repr(stored) if shown is None else shown
    cited = Cited(source, Cell(sheet, ref), text)
    return LookupResult(step, (Value(kind, stored, text, unit, Subject(source, sheet, block, row), cited,
                                     heading=heading),))


def record(step: str, stored: float | str | bool | None, shown: str, *, unit: str = "",
           source: str = "SRC_B", key: str = "id=R1", kind: str = "number") -> LookupResult:
    cited = Cited(source, Key("id", key.partition("=")[2]), shown)
    return LookupResult(step, (Value(kind, stored, shown, unit, Subject(source, row=key), cited),))


def run(name: str, *operands: object, values: str = "stored", step_id: str = "op") -> OperationResult | ToolError:
    args = tuple(getattr(op, "step", "q:1") if not isinstance(op, QuestionNumber) else op for op in operands)
    return EXECUTORS[name](OperationStep(step_id, name, args), operands, values)


@pytest.mark.parametrize(("name", "a", "b", "expected", "unit"), [
    ("difference", 250.5, 200.0, 50.5, "ML"),
    ("difference", 180.0, 200.0, -20.0, "ML"),
    ("difference", 200.0, 200.0, 0.0, "ML"),
    ("percent_change", 250.5, 200.0, 25.25, "%"),
    ("percent_change", 150.0, 200.0, -25.0, "%"),
    ("percent_change", 200.0, 200.0, 0.0, "%"),
    ("share", 80.0, 200.0, 40.0, "%"),
    ("ratio", 9.0, 4.0, 2.25, ""),
    ("ratio_to_base", 250.5, 200.0, 125.25, "%"),
    ("pp_difference", 42.5, 27.5, 15.0, "percentage points"),
    ("pp_difference", 20.0, 35.5, -15.5, "percentage points"),
])
def test_binary_numeric_operations(name: str, a: float, b: float, expected: float, unit: str) -> None:
    res = run(name, cell("a", a, unit="ML", ref="C2"), cell("b", b, unit="ML", ref="B2"))

    assert isinstance(res, OperationResult)
    assert (res.step, res.name, res.kind, res.unit) == ("op", name, "number", unit)
    assert res.value == pytest.approx(expected)


def test_full_precision_is_kept_across_chained_operations() -> None:
    s1 = run("share", cell("p1", 1.0, ref="C2"), cell("w1", 3.0, ref="C3"), step_id="s1")
    s2 = run("share", cell("p2", 1.0, ref="B2"), cell("w2", 6.0, ref="B3"), step_id="s2")
    pp = run("pp_difference", s1, s2, step_id="pp")

    assert isinstance(pp, OperationResult)
    assert pp.value == pytest.approx(100.0 / 3.0 - 100.0 / 6.0)
    assert pp.unit == "percentage points"


@pytest.mark.parametrize(("a", "b", "expected"), [(10.0, 5.0, True), (5.0, 10.0, False), (5.0, 5.0, False),
                                                  (-2.0, -5.0, True), (-5.0, -2.0, False)])
def test_greater_compares_operands_and_returns_bool(a: float, b: float, expected: bool) -> None:
    res = run("greater", cell("a", a, unit="ML", ref="C2"), cell("b", b, unit="ML", ref="B2"))

    assert isinstance(res, OperationResult)
    assert (res.kind, res.value, res.unit) == ("bool", expected, "")


@pytest.mark.parametrize(("unit_a", "unit_b", "expected"), [
    ("ML", "ML", "ML"), ("ML", "", "ML"), ("", "ML", "ML"), ("ML", "GWh", ""), ("", "", ""),
])
def test_difference_carries_unit_only_when_consistent(unit_a: str, unit_b: str, expected: str) -> None:
    res = run("difference", cell("a", 10.0, unit=unit_a, ref="C2"), cell("b", 4.0, unit=unit_b, ref="B2"))

    assert isinstance(res, OperationResult)
    assert res.unit == expected


def test_question_number_as_operand_and_preserved_unit() -> None:
    c = cell("a", 520.0, unit="ML", ref="C2")
    q = QuestionNumber(500.0, "500")

    diff = run("difference", c, q)
    assert isinstance(diff, OperationResult)
    assert (diff.value, diff.unit, diff.cites, diff.subject) == (
        20.0, "ML", (c.values[0].cited,), c.values[0].subject)

    cmp_res = run("greater", q, c)
    assert isinstance(cmp_res, OperationResult)
    assert (cmp_res.value, cmp_res.cites, cmp_res.subject) == (False, (c.values[0].cited,), c.values[0].subject)


def test_stored_versus_shown_value_modes() -> None:
    a = cell("a", 2197.786, "2,198", unit="kt", ref="C2")
    b = cell("b", 1821.4, "1,821", unit="kt", ref="B2")

    stored_res = run("difference", a, b, values="stored")
    shown_res = run("difference", a, b, values="shown")

    assert isinstance(stored_res, OperationResult) and isinstance(shown_res, OperationResult)
    assert stored_res.value == pytest.approx(376.386)
    assert shown_res.value == pytest.approx(377.0)


@pytest.mark.parametrize(("shown", "expected", "expected_unit"), [
    ("0", 0.0, ""), ("42", 42.0, ""), ("22.3", 22.3, ""), ("2,198", 2198.0, ""),
    ("-1,234.5", -1234.5, ""), ("4\u00a0000", 4000.0, ""), ("1\u202f234.5", 1234.5, ""),
    ("-5", -5.0, ""), ("\u22125.25", -5.25, ""), ("+3.5", 3.5, ""), ("  12.5  ", 12.5, ""),
    ("25%", 25.0, "%"), ("-3.5 %", -3.5, "%"), ("1,234.5%", 1234.5, "%"), ("+2.0 %", 2.0, "%"),
])
def test_shown_mode_parses_formatted_numbers_and_percentages(shown: str, expected: float, expected_unit: str) -> None:
    a = cell("a", 0.0, shown, ref="C2")
    b = cell("b", 0.0, "0", ref="B2")

    res = run("difference", a, b, values="shown")

    assert isinstance(res, OperationResult)
    assert res.value == pytest.approx(expected)
    assert res.unit == expected_unit


def test_shown_percentage_cells_compute_pp_difference_and_difference_with_unit() -> None:
    a = cell("a", 0.25, "25%", ref="C2")
    b = cell("b", -0.035, "-3.5 %", ref="B2")

    diff = run("difference", a, b, values="shown")
    pp = run("pp_difference", a, b, values="shown")

    assert isinstance(diff, OperationResult) and isinstance(pp, OperationResult)
    assert (diff.value, diff.unit) == (pytest.approx(28.5), "%")
    assert (pp.value, pp.unit) == (pytest.approx(28.5), "percentage points")


def test_shown_percentage_keeps_explicit_cell_unit() -> None:
    a = cell("a", 0.25, "25%", unit="percentage points", ref="C2")
    b = cell("b", 0.10, "10%", unit="percentage points", ref="B2")

    diff = run("difference", a, b, values="shown")

    assert isinstance(diff, OperationResult)
    assert (diff.value, diff.unit) == (pytest.approx(15.0), "percentage points")


def test_text_cell_with_number_fails_in_stored_mode_and_parses_in_shown_mode() -> None:
    a = cell("a", "25%", "25%", ref="C2", kind="text")
    b = cell("b", 10.0, "10%", ref="B2")

    assert run("difference", a, b, values="stored") == ToolError("not_a_number", 0, "args", "25%")
    res = run("difference", a, b, values="shown")
    assert isinstance(res, OperationResult) and (res.value, res.unit) == (pytest.approx(15.0), "%")


@pytest.mark.parametrize("bad_shown", ["%", "25%%", "%25", "1,23%", "1.2.3", "--5", "[z]", "", "N/A", "9" * 400])
def test_malformed_shown_text_is_not_a_number(bad_shown: str) -> None:
    err = run("difference", cell("a", 1.0, bad_shown, ref="C2"), cell("b", 1.0, "1", ref="B2"), values="shown")

    assert err == ToolError("not_a_number", 0, "args", bad_shown)


@pytest.mark.parametrize("name", ["percent_change", "share", "ratio", "ratio_to_base"])
@pytest.mark.parametrize("zero", [0.0, -0.0])
def test_divide_by_zero(name: str, zero: float) -> None:
    err = run(name, cell("a", 10.0, ref="C2"), cell("b", zero, ref="B2"))

    assert err == ToolError("divide_by_zero", 0, "args")


def test_divisor_zero_respects_value_mode_boundary() -> None:
    near_zero = cell("b", 0.0004, "0", ref="B2")
    exact_zero = cell("b", 0.0, "0.1", ref="B3")
    num = cell("a", 1.0, "1", ref="C2")

    stored_ok = run("ratio_to_base", num, near_zero, values="stored")
    shown_err = run("ratio_to_base", num, near_zero, values="shown")
    stored_err = run("ratio_to_base", num, exact_zero, values="stored")
    shown_ok = run("ratio_to_base", num, exact_zero, values="shown")

    assert isinstance(stored_ok, OperationResult) and stored_ok.value == pytest.approx(250000.0)
    assert shown_err == ToolError("divide_by_zero", 0, "args")
    assert stored_err == ToolError("divide_by_zero", 0, "args")
    assert isinstance(shown_ok, OperationResult) and shown_ok.value == pytest.approx(1000.0)


def test_table_record_and_operation_result_keep_full_precision_in_shown_mode() -> None:
    rec = record("r", 12.345, "12.3", unit="ha")
    prev = OperationResult("p", "difference", 2.345, "number", "ha", (Cited("SRC_A", Cell("S", "A1"), "2.345"),))

    res = run("difference", rec, prev, values="shown")

    assert isinstance(res, OperationResult)
    assert (res.value, res.unit) == (pytest.approx(10.0), "ha")


@pytest.mark.parametrize("bad_record", [
    record("r", "[z]", "[z]", kind="text"),
    record("r", None, "", kind="empty"),
    record("r", "2024-05-01", "2024-05-01", kind="date"),
])
def test_non_numeric_table_record_is_not_a_number_in_both_modes(bad_record: LookupResult) -> None:
    for mode in ("stored", "shown"):
        assert run("difference", bad_record, cell("b", 1.0, "1"), values=mode) == ToolError(
            "not_a_number", 0, "args", bad_record.values[0].shown)


@pytest.mark.parametrize("bad_cell", [
    cell("a", "[z]", "[z]", kind="text"),
    cell("a", "[c]", "[c]", kind="text"),
    cell("a", "Total", "Total", kind="text"),
    cell("a", None, "", kind="empty"),
    cell("a", "2024-01-01", "2024-01-01", kind="date"),
    cell("a", "2024", "2024", kind="date"),
    cell("a", True, "TRUE", kind="bool"),
    cell("a", True, "1", kind="bool"),
    LookupResult("a", (Value("geometry", None, "Polygon", "", Subject("SRC_A"), Cited("SRC_A", Key("id", "1"), "1"),
                             Geometry("Point", (1.0, 2.0), "EPSG:27700")),)),
    cell("a", float("inf"), "inf", kind="number"),
])
def test_non_numeric_operands_return_not_a_number(bad_cell: LookupResult) -> None:
    for mode in ("stored", "shown"):
        err = run("difference", bad_cell, cell("b", 1.0, "1"), values=mode)
        assert err == ToolError("not_a_number", 0, "args", bad_cell.values[0].shown)


@pytest.mark.parametrize("bad_op", [
    OperationResult("g", "greater", True, "bool", "", ()),
    OperationResult("l", "duplicates", ("R1",), "list", "", ()),
    OperationResult("x", "difference", float("nan"), "number", "", ()),
])
def test_non_numeric_operation_result_is_refused(bad_op: OperationResult) -> None:
    assert run("difference", bad_op, cell("b", 1.0)) == ToolError("not_a_number", 0, "args", str(bad_op.value))


def test_wrong_operands_and_invalid_value_mode() -> None:
    one = cell("a", 5.0)
    many = LookupResult("m", one.values + cell("b", 6.0, ref="C2").values)
    series = LookupResult("s", series=Series("col", (1.0, 2.0), Cited("SRC_B", Column("col"), "col")))

    assert run("difference", one) == ToolError("wrong_operands", 0, "args")
    assert run("difference", one, one, one) == ToolError("wrong_operands", 0, "args")
    assert run("difference", many, one) == ToolError("wrong_operands", 0, "args")
    assert run("difference", series, one) == ToolError("wrong_operands", 0, "args")
    with pytest.raises(ValueError, match="values"):
        run("difference", one, one, values="both")


def test_citations_are_deduplicated_in_order_and_subject_is_shared() -> None:
    c1 = Cited("SRC_A", Cell("Summary", "B2"), "10")
    c2 = Cited("SRC_A", Cell("Summary", "C2"), "20")
    c3 = Cited("SRC_A", Cell("Summary", "D2"), "30")
    s1 = OperationResult("s1", "difference", 10.0, "number", "ML", (c1, c2), Subject("SRC_A", "Summary", "North", "T"))
    s2 = OperationResult("s2", "difference", 5.0, "number", "ML", (c2, c3), Subject("SRC_A", "Summary", "South", "T"))

    res = run("difference", s1, s2)

    assert isinstance(res, OperationResult)
    assert res.cites == (c1, c2, c3)
    assert res.subject == shared_subject((s1, s2)) == Subject("SRC_A", "Summary", "", "T")
