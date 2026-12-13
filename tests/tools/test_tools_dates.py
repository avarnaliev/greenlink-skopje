"""Specification tests for date parsing, days_between and years_between (A6 #688). Invented dates and sources only."""

from datetime import date

import pytest

from genai_skopje.locators import Cell, Column, Key
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (Cited, Geometry, LookupResult, OperationResult, OperationStep, QuestionNumber,
                                         Series, Subject, ToolError, Value)
from genai_skopje.tools.geometry import geometry_executors, parse_date

SETTINGS = load_tool_settings()
EXECUTORS = geometry_executors(SETTINGS)


def record_date(step: str, text: str | None, *, shown: str | None = None, key_field: str = "reference",
                key_val: str = "ORD-1", field: str = "start_date", kind: str = "date") -> LookupResult:
    display = ("" if text is None else text) if shown is None else shown
    cited = Cited("SRC_T", Key(key_field, key_val), display)
    return LookupResult(step, (Value(kind, text, display, "", Subject("SRC_T", row=f"{key_field}={key_val}"), cited,
                                     heading=field),))


def cell_date(step: str, stored: str | float | None, shown: str | None = None, *, ref: str = "B2",
              row: str = "Permit A", kind: str = "date") -> LookupResult:
    text = "" if stored is None and shown is None else (str(stored) if shown is None else shown)
    cited = Cited("SRC_W", Cell("Register", ref), text)
    return LookupResult(step, (Value(kind, stored, text, "", Subject("SRC_W", "Register", "", row), cited),))


def run(name: str, *operands: object, values: str = "stored") -> OperationResult | ToolError:
    args = tuple(getattr(op, "step", "q:1") for op in operands)
    return EXECUTORS[name](OperationStep("d", name, args), operands, values)


@pytest.mark.parametrize(("raw", "expected"), [
    ("2024-04-20", date(2024, 4, 20)),
    ("  2024-04-20  ", date(2024, 4, 20)),
    ("2024-04-20T14:35:00", date(2024, 4, 20)),
    ("2024-04-20T14:35:00.123456Z", date(2024, 4, 20)),
    ("2024-04-20T14:35:00+02:00", date(2024, 4, 20)),
    ("2024-04-20T14:35:00-0500", date(2024, 4, 20)),
    ("2024-04-20 09:05:12", date(2024, 4, 20)),
    ("2024/04/20", date(2024, 4, 20)),
    ("2024/04/20 09:05:12", date(2024, 4, 20)),
    ("20/04/2024", date(2024, 4, 20)),
    ("5/4/2024", date(2024, 4, 5)),
    ("20/04/2024 00:00:00", date(2024, 4, 20)),
    ("20/04/2024 14:35", date(2024, 4, 20)),
    ("20.04.2024", date(2024, 4, 20)),
    ("20.04.2024.", date(2024, 4, 20)),
    ("20.04.2024 08:15:30", date(2024, 4, 20)),
    ("20-04-2024", date(2024, 4, 20)),
    ("20-04-2024 08:15:30", date(2024, 4, 20)),
    ("20 April 2024", date(2024, 4, 20)),
    ("5 May 2024", date(2024, 5, 5)),
    ("20 Apr 2024", date(2024, 4, 20)),
    ("20-Apr-2024", date(2024, 4, 20)),
    ("April 20, 2024", date(2024, 4, 20)),
    ("Sep 9, 2024", date(2024, 9, 9)),
    ("Sept 9, 2024", date(2024, 9, 9)),
    ("29 Feb 2024", date(2024, 2, 29)),
    # Owner decision (20.11.2026): ambiguous numeric dates (both parts <= 12) are day-first;
    # month-first is accepted only when unambiguous (second part > 12).
    ("04/05/2024", date(2024, 5, 4)),
    ("04.05.2024", date(2024, 5, 4)),
    ("04-05-2024", date(2024, 5, 4)),
    ("04/20/2024", date(2024, 4, 20)),
    ("02/29/2024", date(2024, 2, 29)),
    ("12-31-2024 08:00:00", date(2024, 12, 31)),
])
def test_parse_date_accepts_known_source_formats(raw: str, expected: date) -> None:
    assert parse_date(raw) == expected


@pytest.mark.parametrize("raw", [
    "", "   ", "[z]", "42", "2024", "2024-04", "2023-02-29", "2024-04-31", "31/02/2024",
    "02/29/2023", "04/31/2024", "13/20/2024", "10/00/2024", "2024-13-01", "00/01/2024",
    "2024-04-20 25:00:00", "20/04/2024 12:60:00", "20 Smarch 2024", "2024-04-20 extra", "not a date",
    "\u0662\u0660\u0662\u0664-\u0660\u0664-\u0662\u0660",
    "\u0662\u0660/\u0660\u0664/\u0662\u0660\u0662\u0664",
    "\u0662\u0660 April \u0662\u0660\u0662\u0664",
])
def test_parse_date_rejects_invalid_strings(raw: str) -> None:
    assert parse_date(raw) is None


def test_days_between_counts_calendar_days_without_start_day() -> None:
    start = record_date("s", "2024-04-20", field="ordered")
    end = record_date("e", "25/05/2024 00:00:00", field="confirmed")

    res = run("days_between", start, end)

    assert isinstance(res, OperationResult)
    assert res.step == "d" and res.name == "days_between" and res.kind == "number"
    assert res.value == 35 and type(res.value) is int
    assert res.unit == "days"
    assert res.cites == (start.values[0].cited, end.values[0].cited)
    assert res.subject == Subject("SRC_T", row="reference=ORD-1")


def test_days_between_same_day_is_zero_and_crosses_leap_day() -> None:
    same = run("days_between", record_date("a", "2024-06-01"), record_date("b", "01/06/2024"))
    leap = run("days_between", record_date("a", "2024-02-28"), record_date("b", "2024-03-01"))
    non_leap = run("days_between", record_date("a", "2023-02-28"), record_date("b", "2023-03-01"))

    assert same.value == 0
    assert leap.value == 2
    assert non_leap.value == 1


def test_years_between_exact_anniversaries_and_fractions() -> None:
    one_norm = run("years_between", record_date("a", "2021-01-01"), record_date("b", "2022-01-01"))
    one_leap = run("years_between", record_date("a", "2020-01-01"), record_date("b", "2021-01-01"))
    four = run("years_between", record_date("a", "2020-03-15"), record_date("b", "2024-03-15"))
    same = run("years_between", record_date("a", "2024-05-10"), record_date("b", "2024-05-10"))
    half = run("years_between", record_date("a", "2023-01-01"), record_date("b", "2023-07-02"))
    feb29_to_nonleap = run("years_between", record_date("a", "2024-02-29"), record_date("b", "2025-02-28"))
    feb29_to_leap = run("years_between", record_date("a", "2024-02-29"), record_date("b", "2028-02-29"))

    assert (one_norm.value, one_norm.unit) == (pytest.approx(1.0), "years")
    assert one_leap.value == pytest.approx(1.0)
    assert four.value == pytest.approx(4.0)
    assert same.value == 0.0
    assert half.value == pytest.approx(182.0 / 365.0, rel=1e-12)
    assert feb29_to_nonleap.value == pytest.approx(1.0)
    assert feb29_to_leap.value == pytest.approx(4.0)


@pytest.mark.parametrize("name", ["days_between", "years_between"])
def test_end_before_start_is_bad_date_never_negative(name: str) -> None:
    res = run(name, record_date("s", "2024-05-25"), record_date("e", "2024-04-20"))

    assert isinstance(res, ToolError)
    assert res.kind == "bad_date" and res.field == "args"


def test_dates_do_not_depend_on_value_mode_and_read_xlsx_shown_fallback() -> None:
    # Owner decision (20.11.2026): dates never depend on stored/shown mode; an xlsx date cell with a numeric serial
    # in `stored` and ISO text in `shown` reads `shown` in both modes, while a date string in `stored` wins over a
    # differing `shown` in both modes (including Key records).
    xlsx_start = cell_date("xs", 45402.0, "2024-04-20", ref="B2")
    xlsx_end = cell_date("xe", 45437.0, "2024-05-25", ref="C2")
    assert run("days_between", xlsx_start, xlsx_end, values="stored").value == 35
    assert run("days_between", xlsx_start, xlsx_end, values="shown").value == 35

    str_start = cell_date("s", "2024-01-10", "20/01/2024", ref="B3")
    str_end = cell_date("e", "2024-01-25", "25/01/2024", ref="C3")
    assert run("days_between", str_start, str_end, values="stored").value == 15
    assert run("days_between", str_start, str_end, values="shown").value == 15

    rec_s = record_date("rs", "2024-01-10", shown="20/01/2024")
    rec_e = record_date("re", "2024-01-20", shown="25/01/2024")
    assert run("days_between", rec_s, rec_e, values="stored").value == 10
    assert run("days_between", rec_s, rec_e, values="shown").value == 10


def test_date_operations_validate_operands_and_values_mode() -> None:
    ok = record_date("s", "2024-04-20")
    empty = cell_date("e", None, "", kind="empty")
    num = cell_date("n", 2024.0, "2024", kind="number")
    bad_text = record_date("b", "[z]", kind="text")
    bad_xlsx_date = cell_date("bx", 45402.0, "not a date", kind="date")
    poly = LookupResult("g", (Value("geometry", None, "Polygon", "", Subject("SRC_G", row="id=1"),
                                    Cited("SRC_G", Key("id", "1"), "Polygon"),
                                    Geometry("Polygon", (((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),),
                                             "EPSG:27700")),))
    series = LookupResult("col", series=Series("dates", ("2024-01-01",), Cited("SRC_T", Column("dates"), "dates")))
    many = LookupResult("row", (ok.values[0], ok.values[0]))
    qnum = QuestionNumber(2024.0, "2024")
    op_res = OperationResult("r", "days_between", 10, "number", "days", (ok.values[0].cited,))

    assert run("days_between", ok) == ToolError("wrong_operands", 0, "args")
    assert run("days_between", series, ok) == ToolError("wrong_operands", 0, "args")
    assert run("days_between", many, ok) == ToolError("wrong_operands", 0, "args")
    assert run("days_between", ok, empty).kind == "bad_date"
    assert run("days_between", ok, num).kind == "bad_date"
    assert run("days_between", ok, bad_text).kind == "bad_date"
    assert run("days_between", ok, bad_xlsx_date).kind == "bad_date"
    assert run("days_between", ok, poly).kind == "bad_date"
    assert run("days_between", ok, qnum).kind == "bad_date"
    assert run("days_between", ok, op_res).kind == "bad_date"
    with pytest.raises(ValueError, match="Unknown values mode"):
        run("days_between", ok, ok, values="displayed")
