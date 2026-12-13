"""The invariants each type of the contract keeps when it is made (review round 1 of 19.11.2026): codes from their
closed sets, tuples and not lists, citations that are Cited, and a result of the kind its operation gives."""

import pytest

from genai_skopje.locators import Cell, Column
from genai_skopje.tools.contract import (AnswerSpec, CellLookup, Cited, ColumnLabel, FieldCatalogue, FieldLookup,
                                         Geometry, LookupResult, NoteEntry, OperationResult, OperationStep, Plan,
                                         RecordLookup, Series, SheetBlock, SheetCatalogue, SourceCatalogue,
                                         Subject, TableCatalogue, ToolError, Value)

CITED = Cited("SRC_1", Cell("Results", "B5"), "4,763")
COLUMN = Cited("SRC_2", Column("reference"), "reference")
SHEET = SheetCatalogue("Results", "", 3, ())
FIELD = FieldCatalogue("reference", "text", 1, 1, True, ())
TABLE = TableCatalogue(None, 1, (FIELD,), None, None)
SUBJECT = Subject("SRC_1", "Results", "", "Total")
VALUE = Value("number", 1.0, "1", "", SUBJECT, CITED)
ANSWER = AnswerSpec("number", ("a",))


@pytest.mark.parametrize("make", [
    lambda: ColumnLabel("B", ["2031"]),
    lambda: SheetBlock([2], "", (), ()), lambda: SheetBlock((2,), "", [], ()), lambda: SheetBlock((2,), "", (), []),
    lambda: SheetCatalogue("Results", "", 3, []),
    lambda: FieldCatalogue("reference", "text", 1, 1, True, ["T1"]),
    lambda: TableCatalogue(None, 1, [FIELD], None, None),
    lambda: SourceCatalogue("S1", "SRC_1", "x.xlsx", "workbook", sheets=[SHEET]),
    lambda: SourceCatalogue("S2", "SRC_2", "x.csv", "table", tables=[TABLE]),
    lambda: SourceCatalogue("S1", "SRC_1", "x.xlsx", "workbook", sheets=(SHEET,), notes_sheet="Results",
                            notes=[NoteEntry(1, "x")]),
    lambda: Geometry("Point", [0.0, 0.0], "EPSG:27700"),
    lambda: Series("reference", ["T1"], COLUMN),
    lambda: LookupResult("a", [VALUE]),
    lambda: OperationResult("c", "difference", 1.0, "number", "", [CITED]),
    lambda: RecordLookup("r", "S2", ["reference", "T1"], "status"),
    lambda: FieldLookup("f", "S2", "status", ["reference", "T1"]),
    lambda: OperationStep("c", "difference", ["a", "b"]),
    lambda: AnswerSpec("number", ["a"]),
    lambda: Plan("stored", [CellLookup("a", "S1", "Results", "Total", "2032")], ANSWER),
])
def test_a_tuple_field_refuses_a_list(make) -> None:
    with pytest.raises(ValueError, match="tuple"):
        make()


@pytest.mark.parametrize(("wanted", "position"), [(None, 1), (3, 1), ("x", True), ("x", 1.0), ("x", "1")])
def test_a_tool_error_has_text_and_a_whole_position(wanted: object, position: object) -> None:
    with pytest.raises(ValueError, match="wanted|position"):
        ToolError("malformed", position, "row", wanted)


def test_values_and_series_cite_citations() -> None:
    with pytest.raises(ValueError, match="Cited"):
        Value("number", 1.0, "1", "", SUBJECT, Cell("Results", "B5"))
    with pytest.raises(ValueError, match="Cited"):
        Series("reference", ("T1",), Column("reference"))


def test_a_series_holds_values_or_geometries() -> None:
    with pytest.raises(ValueError, match="series"):
        Series("reference", (["T1"],), COLUMN)


@pytest.mark.parametrize("make", [
    lambda: Plan("both", (), ANSWER),
    lambda: AnswerSpec("sentence", ("a",)),
    lambda: AnswerSpec("number", ("a",), -1),
    lambda: AnswerSpec("number", ("a",), True),
    lambda: OperationStep("c", "divide", ("a", "b")),
    lambda: OperationStep("c", "area", ("r",), "acre"),
    lambda: OperationStep("c", "difference", ("a", "b"), "ha"),
])
def test_a_plan_keeps_its_codes(make) -> None:
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize(("name", "kind", "value"), [("difference", "bool", True), ("greater", "number", 1.0),
                                                     ("duplicates", "number", 2), ("count", "list", ("T1",))])
def test_a_result_is_of_the_kind_its_operation_gives(name: str, kind: str, value: object) -> None:
    with pytest.raises(ValueError, match="gives"):
        OperationResult("c", name, value, kind, "", ())


def test_a_result_subject_is_a_subject_or_none() -> None:
    with pytest.raises(ValueError, match="subject"):
        OperationResult("c", "difference", 1.0, "number", "", (), "Total")


def test_a_value_has_a_subject() -> None:
    with pytest.raises(ValueError, match="subject"):
        Value("number", 1.0, "1", "", "Total", CITED)


@pytest.mark.parametrize("fields", [(None,), ("SRC_1", 3), ("SRC_1", "Results", None), ("SRC_1", "", "", 4)])
def test_a_subject_is_text(fields: tuple) -> None:
    with pytest.raises(ValueError, match="subject"):
        Subject(*fields)


@pytest.mark.parametrize("coordinates", [(0.0, "1"), (0.0, True), (((0.0, 0.0), [1.0, 0.0]),), (0.0, None)])
def test_geometry_coordinates_are_nested_tuples_of_numbers(coordinates: tuple) -> None:
    with pytest.raises(ValueError, match="coordinates"):
        Geometry("Polygon", coordinates, "EPSG:27700")


@pytest.mark.parametrize(("kind", "coordinates"), [
    ("Point", ()), ("Polygon", ()), ("Polygon", ((),)), ("Point", ((0.0, 0.0),)),
    ("Polygon", ((0.0, 0.0), (1.0, 0.0))), ("LineString", (0.0, 1.0)), ("MultiPolygon", (((0.0, 0.0),),)),
    ("LineString", ((0.0, 0.0), 1.0)), ("Polygon", (((0.0, 0.0), (1.0, 0.0)), (0.0, 1.0))), ("Point", (0.0, True)),
])
def test_geometry_coordinates_are_nested_as_their_kind_says(kind: str, coordinates: tuple) -> None:
    # Review round 3 of 19.11.2026: no empty coordinates, and as deep as GeoJSON nests the kind.
    with pytest.raises(ValueError, match="coordinates"):
        Geometry(kind, coordinates, "EPSG:27700")


@pytest.mark.parametrize(("kind", "coordinates"), [
    ("Point", (0.0, 1.0)), ("MultiPoint", ((0.0, 1.0),)), ("LineString", ((0.0, 0.0), (1.0, 1.0))),
    ("MultiLineString", (((0.0, 0.0), (1.0, 1.0)),)), ("Polygon", (((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),)),
    ("MultiPolygon", ((((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),),)),
])
def test_each_geometry_kind_at_its_depth(kind: str, coordinates: tuple) -> None:
    assert Geometry(kind, coordinates, "EPSG:27700").coordinates == coordinates
