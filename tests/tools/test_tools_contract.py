"""The types of the tools contract (#678 plan, 19.11.2026): the closed codes, the operation signatures, and the
invariants each type keeps when it is made. Invented values only."""

import re
from dataclasses import replace

import pytest

from genai_skopje.budget import _CODE
from genai_skopje.locators import Cell, Column, Key
from genai_skopje.tools.contract import (ANSWER_FORMATS, LOOKUP_KINDS, MANY, ONE, OPERATIONS, SERIES, TOOL_ERROR_KINDS,
                                         Cited, ColumnLabel, FieldCatalogue, Geometry, LookupResult, OperationResult,
                                         QuestionNumber, RowLabel, Series, SheetBlock, SheetCatalogue, SourceCatalogue,
                                         Subject, TableCatalogue, ToolError, Value, check_executors, error_text)
from recipes import RECIPES
from toolsfixtures import SETTINGS

CELL = Cited("SRC_1", Cell("Results", "B5"), "4,763")
TOTAL = Subject("SRC_1", "Results", "", "Total")
SHEET = SheetCatalogue("Results", "Water use", 40, (SheetBlock((2,), "", (ColumnLabel("B", ("2031",), "ML"),),
                                                              (RowLabel(3, "Total"),), "ML", 0),), True)
TABLE = TableCatalogue(None, 3, (FieldCatalogue("reference", "text", 3, 3, True, ("T1", "T2")),), None, None)


def number(stored: float = 4762.8, cited: Cited = CELL) -> Value:
    return Value("number", stored, "4,763", "ML", TOTAL, cited)


def test_the_closed_sets_are_the_plan_values() -> None:
    assert LOOKUP_KINDS == ("cell", "row", "column", "note", "record", "field")
    assert ANSWER_FORMATS == ("number", "yes_no", "text", "list")
    assert set(OPERATIONS) == {"difference", "percent_change", "share", "ratio", "ratio_to_base", "pp_difference",
                               "sum", "mean", "per_unit", "greater", "largest", "smallest", "count", "blank",
                               "distinct", "duplicates", "only_in_first", "in_both", "days_between", "years_between",
                               "area", "length"}
    # The owner's answers of 19.11.2026: a unit the catalogue does not know, and a number the question does not give.
    assert {"unknown_unit", "not_in_question"} <= set(TOOL_ERROR_KINDS)
    assert not set(LOOKUP_KINDS) & set(OPERATIONS)


def test_the_operations_of_the_dev_recipes_keep_their_names() -> None:
    # The tool packages lift the logic of dev/tools/recipes.py; its names stay (decision of 19.11.2026).
    lifted = {"difference", "percent_change", "share", "ratio_to_base", "per_unit", "pp_difference", "largest", "area"}

    assert lifted <= set(OPERATIONS)
    assert lifted <= set(RECIPES)


@pytest.mark.parametrize(("name", "least", "most", "alone", "accepts", "result"), [
    ("difference", 2, 2, set(), {ONE}, ONE),
    ("percent_change", 2, 2, set(), {ONE}, ONE),
    ("greater", 2, 2, set(), {ONE}, "bool"),
    ("sum", 1, None, {MANY, SERIES}, {ONE}, ONE),
    ("largest", 1, None, {MANY}, {ONE}, ONE),
    ("count", 1, 1, {MANY, SERIES, "list"}, set(), ONE),
    ("duplicates", 1, 1, {SERIES}, set(), "list"),
    ("only_in_first", 2, 2, set(), {SERIES}, "list"),
    ("days_between", 2, 2, set(), {ONE}, ONE),
    ("area", 1, 1, {"geometry", "geometries"}, set(), ONE),
    ("length", 1, 1, {"geometry", "geometries"}, set(), ONE),
])
def test_signatures(name: str, least: int, most: int | None, alone: set, accepts: set, result: str) -> None:
    signature = OPERATIONS[name]

    assert (signature.least, signature.most, set(signature.alone), set(signature.accepts), signature.result) == (
        least, most, alone, accepts, result)


def test_only_area_and_length_take_a_unit() -> None:
    assert {name: signature.units for name, signature in OPERATIONS.items() if signature.units} == {
        "area": ("m2", "ha", "km2"), "length": ("m", "km")}


def test_a_citation_must_be_writable() -> None:
    assert CELL.locator == Cell("Results", "B5")
    with pytest.raises(ValueError, match="cannot be written"):
        Cited("SRC_1", Cell("Res|ults", "B5"), "x")
    with pytest.raises(ValueError, match="source"):
        Cited("", Cell("Results", "B5"), "x")


def test_a_value_keeps_its_kind() -> None:
    assert number().stored == 4762.8
    Value("text", "[z]", "[z]", "", TOTAL, CELL)
    Value("empty", None, "", "", TOTAL, CELL)
    Value("geometry", None, "Polygon", "", Subject("SRC_2", row="reference=T1"),
          Cited("SRC_2", Key("reference", "T1"), "T1"),
          Geometry("Polygon", (((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),), "EPSG:4326"))
    with pytest.raises(ValueError, match="kind"):
        Value("money", 1.0, "1", "", TOTAL, CELL)
    with pytest.raises(ValueError, match="number"):
        Value("number", "4762.8", "4,763", "", TOTAL, CELL)
    with pytest.raises(ValueError, match="number"):
        Value("number", True, "TRUE", "", TOTAL, CELL)
    with pytest.raises(ValueError, match="empty"):
        Value("empty", 0.0, "", "", TOTAL, CELL)
    with pytest.raises(ValueError, match="geometry"):
        Value("geometry", None, "", "", TOTAL, CELL)
    with pytest.raises(ValueError, match="geometry"):
        Value("number", 1.0, "1", "", TOTAL, CELL, Geometry("Point", (0.0, 0.0), "EPSG:27700"))


def test_a_geometry_names_its_kind_and_crs() -> None:
    with pytest.raises(ValueError, match="kind"):
        Geometry("Circle", (), "EPSG:27700")
    with pytest.raises(ValueError, match="CRS"):
        Geometry("Point", (0.0, 0.0), "")


def test_a_series_is_cited_by_its_column() -> None:
    Series("reference", ("T1", None), Cited("SRC_2", Column("reference"), "reference"))
    with pytest.raises(ValueError, match="Column"):
        Series("reference", ("T1",), Cited("SRC_2", Key("reference", "T1"), "T1"))


def test_a_lookup_result_holds_values_or_a_series() -> None:
    series = Series("reference", ("T1",), Cited("SRC_2", Column("reference"), "reference"))

    assert LookupResult("a", (number(),)).values == (number(),)
    assert LookupResult("b", series=series).series == series
    with pytest.raises(ValueError, match="either"):
        LookupResult("a")
    with pytest.raises(ValueError, match="either"):
        LookupResult("a", (number(),), series)


@pytest.mark.parametrize(("name", "kind", "value"), [("difference", "number", 12.5), ("count", "number", 3),
                                                     ("greater", "bool", False), ("duplicates", "list", ("T1", "T2")),
                                                     ("only_in_first", "list", ())])
def test_an_operation_result_keeps_its_kind(name: str, kind: str, value: object) -> None:
    assert OperationResult("c", name, value, kind, "", (CELL,)).value == value


@pytest.mark.parametrize(("name", "kind", "value", "message"), [
    ("divide", "number", 1.0, "operation"), ("difference", "money", 1.0, "kind"),
    ("difference", "number", True, "number"), ("difference", "number", "1", "number"),
    ("greater", "bool", 1.0, "bool"), ("difference", "text", 1.0, "kind"),
    ("duplicates", "list", ["T1"], "list"), ("duplicates", "list", ("T1", 2), "list")])
def test_an_operation_result_refuses_a_value_of_another_kind(name: str, kind: str, value: object,
                                                             message: str) -> None:
    with pytest.raises(ValueError, match=message):
        OperationResult("c", name, value, kind, "", (CELL,))


def test_an_operation_result_cites_only_citations() -> None:
    with pytest.raises(ValueError, match="Cited"):
        OperationResult("c", "difference", 1.0, "number", "", (Cell("Results", "B5"),))


def test_a_question_number_is_a_finite_number() -> None:
    assert QuestionNumber(4000.0, "4,000").number == 4000.0
    with pytest.raises(ValueError, match="finite"):
        QuestionNumber(float("nan"), "nan")


def test_a_tool_error_is_logged_by_kind_and_position_only() -> None:
    error = ToolError("unknown_row", 2, "row", "Totl secret", ("Total", "Totals"))

    assert error.log_code == "unknown_row_at_2"
    assert _CODE.fullmatch(error.log_code)
    assert ToolError("malformed", 0, "plan").log_code == "malformed_at_0"


@pytest.mark.parametrize(("args", "message"), [
    (("unknown", 1, "row"), "kind"), (("malformed", -1, "row"), "position"), (("malformed", 1, "rows"), "field"),
    (("malformed", 1, "row", "x", ["Total"]), "closest"), (("malformed", 1, "row", "x", ("Total", 3)), "closest")])
def test_a_tool_error_keeps_its_codes(args: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ToolError(*args)


def test_the_error_text_names_the_step_the_field_and_the_closest_labels() -> None:
    assert error_text(ToolError("unknown_row", 2, "row", "Totl", ("Total", "Totals")), SETTINGS) == (
        "step 2, row: unknown_row 'Totl'; closest: 'Total', 'Totals'")
    assert error_text(ToolError("malformed", 0, "answer"), SETTINGS) == "plan, answer: malformed"
    # The model's own text is cut, so a long one cannot fill the next prompt.
    for size, shown in ((200, "x" * 59 + "…"), (60, "x" * 60), (61, "x" * 59 + "…")):
        assert error_text(ToolError("malformed", 1, "row", "x" * size), SETTINGS) == (
            f"step 1, row: malformed '{shown}'")


@pytest.mark.parametrize("limit, text, shown", [(10, "x" * 10, "x" * 10), (10, "x" * 11, "x" * 9 + "…"),
                                                (1, "x", "x"), (1, "xy", "…")])
def test_the_text_an_error_repeats_is_cut_to_its_setting(limit: int, text: str, shown: str) -> None:
    # [tools] error_wanted_chars, which was the constant 60 until #680 (the owner's yes of 20.11.2026).
    settings = replace(SETTINGS, error_wanted_chars=limit)

    assert error_text(ToolError("unknown_row", 2, "row", text, (text,)), settings) == (
        f"step 2, row: unknown_row '{shown}'; closest: '{shown}'")


def test_a_source_catalogue_matches_its_kind() -> None:
    SourceCatalogue("S1", "SRC_1", "water.xlsx", "workbook", sheets=(SHEET,))
    SourceCatalogue("S2", "SRC_2", "trees.csv", "table", tables=(TABLE,))
    SourceCatalogue("S3", "SRC_3", "plan.md", "text")
    SourceCatalogue("S4", "SRC_4", "scan.pdf", "unreadable", problem="unsupported")
    for bad in [dict(kind="workbook"), dict(kind="workbook", sheets=(SHEET,), tables=(TABLE,)), dict(kind="table"),
                dict(kind="table", tables=(TABLE,), sheets=(SHEET,)), dict(kind="text", sheets=(SHEET,)),
                dict(kind="text", tables=(TABLE,)), dict(kind="unreadable"),
                dict(kind="text", problem="damaged"), dict(kind="pdf")]:
        with pytest.raises(ValueError):
            SourceCatalogue("S1", "SRC_1", "x", **bad)


def test_a_field_catalogue_has_a_known_kind() -> None:
    with pytest.raises(ValueError, match="kind"):
        FieldCatalogue("reference", "money", 1, 1, True, ())


def test_executors_are_registered_only_under_known_names() -> None:
    check_executors({"cell": object(), "difference": object()})
    with pytest.raises(ValueError, match=re.escape("join_by_key")):
        check_executors({"cell": object(), "join_by_key": object()})


def test_a_series_may_hold_geometries() -> None:
    polygon = Geometry("Polygon", (((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),), "EPSG:27700")

    assert Series("geometry", (polygon, None), Cited("SRC_3", Column("geometry"), "geometry")).values[0] == polygon
