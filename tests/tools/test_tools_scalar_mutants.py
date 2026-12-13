"""Boundary tests and mutant table for scalar operations (A4 #686): division by zero, ties/equality, precision/rounding,
signs, limits and units. Invented values only.

Mutant table:
| ID  | Boundary / Target                | Mutant survived without guard                  | Test |
|-----|----------------------------------|------------------------------------------------|------|
| M01 | Divide by zero vs negative       | `b <= 0.0` instead of `b == 0.0`              | `test_m01_negative_divisor` |
| M02 | Divisor zero in right mode       | checking `stored == 0` in `shown` or vice versa| `test_m02_divisor_mode` |
| M03 | per_unit divisor zero            | missing `count == 0.0` check on `per_unit`     | `test_m03_per_unit_zero` |
| M04 | Strict inequality in greater     | `a >= b` instead of `a > b`                    | `test_m04_greater_strict` |
| M05 | Tie only at extremum             | failing on non-extremum tie or 1-item input    | `test_m05_tie_at_extremum` |
| M06 | Tie on value only, not subject   | tying on shared subject/heading or None        | `test_m06_shared_subject` |
| M07 | Full precision across chain      | intermediate rounding of `share`/`pp`          | `test_m07_no_rounding` |
| M08 | Compensated summation (`fsum`)   | `sum()` losing `1.0` in `1e40+1e20+1-1e40-1e20`| `test_m08_fsum_precision` |
| M09 | Mean denominator excludes empty  | dividing by `len(items)` instead of numeric cnt| `test_m09_mean_non_empty` |
| M10 | Mode selection in extremum       | comparing `shown` in `stored` mode or inversely| `test_m10_extremum_mode` |
| M11 | Operand order (`new, old`)       | `b - a` instead of `a - b` in signed ops       | `test_m11_signed_order` |
| M12 | Negative base in percent_change  | dividing by `abs(old)` or `new` instead of old | `test_m12_negative_base` |
| M13 | All-negative extremum            | initializing with `0.0` or comparing `abs(x)`  | `test_m13_all_negative` |
| M14 | Shown sign and `%` parsing       | dropping unary `+`/`-`/`−` or refusing `shown %`| `test_m14_shown_signs` |
| M15 | `scalar_max_values` boundary     | `>=` instead of `>` on exact `scalar_max_values`| `test_m15_limit_boundary` |
| M16 | Unit case and scale direction    | lowercasing `mL`/`ML` or wrong scale direction | `test_m16_units_and_scale` |
"""

from dataclasses import replace

import pytest

from genai_skopje.locators import Cell
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import Cited, LookupResult, OperationResult, OperationStep, Subject, ToolError, Value
from genai_skopje.tools.scalar import scalar_executors

SETTINGS = load_tool_settings()
EXECUTORS = scalar_executors(SETTINGS)


def cell(step: str, stored: float | None, shown: str | None = None, *, unit: str = "", block: str = "",
         row: str = "Total", heading: str = "2024", ref: str = "B2", kind: str = "number") -> LookupResult:
    text = repr(stored) if shown is None else shown
    cited = Cited("SRC_M", Cell("Sheet", ref), text)
    return LookupResult(step, (Value(kind, stored, text, unit, Subject("SRC_M", "Sheet", block, row), cited,
                                     heading=heading),))


def run(name: str, *operands: object, values: str = "stored",
        executors: dict | None = None) -> OperationResult | ToolError:
    table = EXECUTORS if executors is None else executors
    args = tuple(getattr(op, "step", "q:1") for op in operands)
    return table[name](OperationStep("m", name, args), operands, values)


@pytest.mark.parametrize("name", ["percent_change", "share", "ratio", "ratio_to_base"])
def test_m01_negative_divisor(name: str) -> None:
    neg = run(name, cell("a", 8.0, ref="C2"), cell("b", -4.0, ref="B2"))
    assert isinstance(neg, OperationResult) and neg.value < 0
    for zero in (0.0, -0.0):
        assert run(name, cell("a", 8.0, ref="C2"), cell("b", zero, ref="B2")) == ToolError("divide_by_zero", 0, "args")


def test_m02_divisor_mode() -> None:
    near_zero = cell("b", 0.0002, "0", ref="B2")
    exact_zero = cell("b", 0.0, "0.5", ref="B3")
    num = cell("a", 1.0, "1", ref="C2")

    assert isinstance(run("ratio", num, near_zero, values="stored"), OperationResult)
    assert run("ratio", num, near_zero, values="shown") == ToolError("divide_by_zero", 0, "args")
    assert run("ratio", num, exact_zero, values="stored") == ToolError("divide_by_zero", 0, "args")
    assert isinstance(run("ratio", num, exact_zero, values="shown"), OperationResult)


def test_m03_per_unit_zero() -> None:
    assert run("per_unit", cell("a", 50.0, unit="ML"), cell("b", -0.0, unit="thousands")) == ToolError(
        "divide_by_zero", 0, "args")


def test_m04_greater_strict() -> None:
    assert run("greater", cell("a", 7.5, ref="C2"), cell("b", 7.5, ref="B2")).value is False
    assert run("greater", cell("a", -0.0, ref="C2"), cell("b", 0.0, ref="B2")).value is False
    assert run("greater", cell("a", 7.500001, ref="C2"), cell("b", 7.5, ref="B2")).value is True


def test_m05_tie_at_extremum() -> None:
    vals = (cell("a", 10.0, row="A", ref="B2").values[0], cell("b", 10.0, row="B", ref="B3").values[0],
            cell("c", 20.0, row="C", ref="B4").values[0])
    many = LookupResult("col", vals)

    assert run("smallest", many) == ToolError("tie", 0, "args")
    max_res = run("largest", many)
    assert isinstance(max_res, OperationResult) and max_res.value == 20.0
    single = LookupResult("one", (vals[0],))
    assert run("largest", single).value == 10.0


def test_m06_shared_subject() -> None:
    same_id = LookupResult("dup", (cell("a", 5.0, heading="2024", ref="B2").values[0],
                                   cell("b", 8.0, heading="2024", ref="C2").values[0]))
    op_shared = (OperationResult("o1", "difference", 5.0, "number", "ML", (), Subject("SRC_M", "Sheet", "", "Total")),
                 OperationResult("o2", "difference", 8.0, "number", "ML", (), Subject("SRC_M", "Sheet", "", "Total")))
    op_none = (OperationResult("n1", "difference", 5.0, "number", "ML", (), None),
               OperationResult("n2", "difference", 8.0, "number", "ML", (), None))
    tied_vals = LookupResult("tie", (cell("a", 8.0, heading="2023", ref="B2").values[0],
                                     cell("b", 8.0, heading="2024", ref="C2").values[0]))

    assert run("largest", same_id).winner is same_id.values[1]
    assert run("largest", *op_shared).winner is op_shared[1]
    assert run("largest", *op_none).winner is op_none[1]
    assert run("largest", tied_vals) == ToolError("tie", 0, "args")


def test_m07_no_rounding() -> None:
    s1 = run("share", cell("p1", 1.0, ref="B2"), cell("w1", 3.0, ref="B3"))
    s2 = run("share", cell("p2", 1.0, ref="C2"), cell("w2", 6.0, ref="C3"))
    pp = run("pp_difference", s1, s2)

    assert pp.value == pytest.approx(100.0 / 3.0 - 100.0 / 6.0, rel=1e-12)


def test_m08_fsum_precision() -> None:
    vals = tuple(cell(f"x{i}", x, row=f"R{i}", ref=f"B{i+1}").values[0]
                 for i, x in enumerate((1e40, 1e20, 1.0, -1e40, -1e20)))
    many = LookupResult("col", vals)

    assert run("sum", many).value == 1.0
    assert run("mean", many).value == pytest.approx(0.2, rel=1e-12, abs=0.0)


def test_m09_mean_non_empty() -> None:
    many = LookupResult("row", (
        cell("a", 10.0, heading="2022", ref="B2").values[0],
        cell("b", None, "", heading="2023", ref="C2", kind="empty").values[0],
        cell("c", 20.0, heading="2024", ref="D2").values[0],
    ))

    assert run("mean", many).value == pytest.approx(15.0)
    assert run("mean", cell("a", 10.0, ref="B2"), cell("b", None, "", ref="C2", kind="empty"),
               cell("c", 20.0, ref="D2")).value == pytest.approx(15.0)


def test_m10_extremum_mode() -> None:
    row = LookupResult("row", (
        cell("a", 100.4, "100", heading="2023", ref="B2").values[0],
        cell("b", 100.3, "100", heading="2024", ref="C2").values[0],
    ))

    stored_res = run("largest", row, values="stored")
    shown_err = run("largest", row, values="shown")

    assert isinstance(stored_res, OperationResult) and stored_res.value == 100.4
    assert shown_err == ToolError("tie", 0, "args")


def test_m11_signed_order() -> None:
    new, old = cell("n", 80.0, ref="C2"), cell("o", 100.0, ref="B2")

    assert run("difference", new, old).value == -20.0
    assert run("percent_change", new, old).value == -20.0
    assert run("pp_difference", new, old).value == -20.0


def test_m12_negative_base() -> None:
    res = run("percent_change", cell("n", -15.0, ref="C2"), cell("o", -10.0, ref="B2"))

    assert res.value == pytest.approx(50.0)


def test_m13_all_negative() -> None:
    many = LookupResult("row", (
        cell("a", -12.0, heading="2022", ref="B2").values[0],
        cell("b", -3.5, heading="2023", ref="C2").values[0],
        cell("c", -8.0, heading="2024", ref="D2").values[0],
    ))

    assert run("largest", many).value == -3.5
    assert run("smallest", many).value == -12.0


def test_m14_shown_signs() -> None:
    a = cell("a", 0.0, "-3.5 %", ref="B2")
    b = cell("b", 0.0, "\u22124.5", ref="C2")
    c = cell("c", 0.0, "+4.5", ref="D2")

    diff_pct = run("difference", a, cell("z", 0.0, "0%", ref="E2"), values="shown")
    diff_num = run("difference", c, b, values="shown")

    assert (diff_pct.value, diff_pct.unit) == (pytest.approx(-3.5), "%")
    assert diff_num.value == pytest.approx(9.0)


def test_m15_limit_boundary() -> None:
    limited = scalar_executors(replace(SETTINGS, scalar_max_values=2))
    two = LookupResult("r2", (cell("a", 1.0, heading="A", ref="B2").values[0],
                              cell("b", 2.0, heading="B", ref="C2").values[0]))
    three = LookupResult("r3", two.values + (cell("c", 3.0, heading="C", ref="D2").values[0],))

    assert run("sum", two, executors=limited).value == 3.0
    assert run("sum", three, executors=limited) == ToolError("over_limit", 0, "args", "3")


def test_m16_units_and_scale() -> None:
    case_diff = run("per_unit", cell("a", 1.0, unit="ML", ref="C2"), cell("b", 2.0, unit="mL", ref="B2"))
    scaled = run("per_unit", cell("a", 60.0, unit="GWh", ref="C2"), cell("b", 30.0, unit="thousands", ref="B2"))
    mt_ok = run("per_unit", cell("a", 2.0, unit="MtCO2e", ref="C2"), cell("b", 1000.0, unit="ktCO2e", ref="B2"))
    mt_err = run("per_unit", cell("a", 10.0, unit="MTCO2e", ref="C2"), cell("b", 2.0, ref="B2"))
    per_k_kwh = run("per_unit", cell("a", 500.0, unit="€/thousand kWh", ref="C2"),
                    cell("b", 0.5, unit="€/kWh", ref="B2"))
    k_eur = run("per_unit", cell("a", 2.0, unit="thousand €/kWh", ref="C2"), cell("b", 500.0, unit="€/kWh", ref="B2"))
    gbp_m_km = run("per_unit", cell("a", 3.0, unit="£m/km", ref="C2"), cell("b", 2.0, ref="B2"))

    assert (case_diff.value, case_diff.unit) == (pytest.approx(500000000.0), "")
    assert (scaled.value, scaled.unit) == (pytest.approx(0.002), "GWh")
    assert (mt_ok.value, mt_ok.unit) == (pytest.approx(2.0), "")
    assert isinstance(mt_err, ToolError) and mt_err.kind == "unknown_unit"
    assert (per_k_kwh.value, per_k_kwh.unit) == (pytest.approx(1.0), "")
    assert (k_eur.value, k_eur.unit) == (pytest.approx(4.0), "")
    assert (gbp_m_km.value, gbp_m_km.unit) == (pytest.approx(1.5e6), "£/km")
