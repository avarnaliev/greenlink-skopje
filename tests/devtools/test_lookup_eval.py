"""The measurement of the catalogue and the lookups on Train and dev: whether the catalogue shows the labels of each
gold place, before and after its budget, and whether a lookup by those labels gives exactly that place (#679,
19.11.2026)."""

import io
import json
import os
import runpy
import sys
from pathlib import Path

import pytest

import lookup_eval
from conftest import TRAIN_COLUMNS, question_row, write_csv
from devfixtures import hashed_data
from genai_skopje.config import ENV_VAR
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.locators import Cell, Column, Key, Line, Note, SheetRow
from genai_skopje.tools import (CellLookup, Cited, ColumnLabel, FieldCatalogue, FieldLookup, LookupResult, NoteEntry,
                                NoteLookup, RecordLookup, RowLabel, RowLookup, Series, SheetBlock, SheetCatalogue,
                                SourceCatalogue, Subject, TableCatalogue, ToolError, ToolSettings, Value)
from genai_skopje.tools.registry import Fitted
from gold import Target
from lookup_eval import (GoldLabel, check, parse_gold, place, raw_labels, raw_requests, render_gold, table_label,
                         twins)
from test_devset_sets import gpkg_bytes
from test_sheets import build_xlsx
from toolfakes import install


def cells(row_number: int, *values: object) -> str:
    out = "".join(f'<c r="{column}{row_number}"><v>{value}</v></c>' if isinstance(value, (int, float)) else
                  f'<c r="{column}{row_number}" t="inlineStr"><is><t>{value}</t></is></c>'
                  for column, value in zip("ABCDEFGH", values) if value is not None)
    return f'<row r="{row_number}">{out}</row>'


RESULTS = (cells(1, "Water use") + cells(2, "Area", 2010, 2031, 2032) + cells(3, None, None, "[x]")
           + cells(4, "Total", 3150.5, 4273.2, 4418.93) + cells(6, "Northfield", 2010, 2031, 2032)
           + cells(7, "Parks", 611.2, 700, 710) + cells(8, "Lakes", 99) + cells(9, None, 5))
NOTES = cells(1, "1", "First note") + cells(2, "2", "Second note")


def reader(values: dict[str, tuple[float | None, str | None]]):
    return lambda ref: values.get(ref, (None, None))


# Gold labels from the raw sheet.

@pytest.mark.parametrize("cell, expected", [("D4", ("Area", ("Total",), "2032")), ("C4", ("Area", ("Total",), "2031")),
                                            ("C7", ("Northfield", ("Parks",), "2031")),
                                            ("B8", ("Northfield", ("Lakes",), "2010")),
                                            ("B9", ("Northfield", (), "2010")), ("E4", ("", ("Total",), ""))])
def test_the_raw_labels_are_the_block_the_row_texts_and_the_nearest_heading_above(tmp_path: Path, cell: str,
                                                                                    expected: tuple) -> None:
    book = build_xlsx(tmp_path / "book.xlsx", {"Results": RESULTS})

    assert raw_labels(book, "Results", cell) == expected


def test_a_year_is_a_whole_number_from_1900_to_2100_and_a_shown_text_is_a_heading(tmp_path: Path) -> None:
    rows = (cells(1, None, "Year ending", 2101, 1899.5) + cells(2, None, 1900, 7, 2100) + cells(3, "Row", 1, 2, 3))
    book = build_xlsx(tmp_path / "book.xlsx", {"S": rows})

    assert [raw_labels(book, "S", ref) for ref in ("B3", "C3", "D3")] == [("", ("Row",), "1900"), ("", ("Row",), ""),
                                                                          ("", ("Row",), "2100")]


def test_a_row_keeps_every_label_column_and_a_single_table_has_no_block(tmp_path: Path) -> None:
    rows = (cells(1, "Year", "Type", "London") + cells(2, 2025, "Commercial", 5) + cells(3, 2025, "Support", 6))
    book = build_xlsx(tmp_path / "book.xlsx", {"S": rows})

    assert raw_labels(book, "S", "C3") == ("", ("2025", "Support"), "London")
    assert raw_labels(book, "Missing", "C3") == ("", (), "")


def test_the_raw_requests_try_every_row_label_and_a_label_column_as_the_block() -> None:
    label = GoldLabel("SRC_e", "S", "C3", "2025", "London", "", ("Support",))
    stacked = GoldLabel("SRC_e", "Results", "D4", "Total", "2032", "Area")

    assert raw_requests("S1", label) == [CellLookup("g", "S1", "S", "2025", "London", ""),
                                         CellLookup("g", "S1", "S", "2025", "London", "Support"),
                                         CellLookup("g", "S1", "S", "Support", "London", "")]
    assert raw_requests("S1", stacked) == [CellLookup("g", "S1", "Results", "Total", "2032", "Area")]


# Two tables side by side that differ only by the title above them: a total and a value per resident. The title of
# the second stands left of its first label column (as in the Train workbook); a note repeated over both is no title.
UNITS = (cells(1, "Use (GWh)", "Note: averaged.", None, "Per resident (kWh)", "Note: averaged.")
         + cells(2, "Helsinki", 2023, 2024, None, None, "Helsinki", 2023, 2024)
         + cells(3, "Total", 10, 12, None, None, "Total", 1, 2))


@pytest.mark.parametrize("cell, table, found", [("C3", "Use (GWh)", ((), ())), ("H3", "Per resident (kWh)", ((), ())),
                                                ("A3", "", ((), ()))])
def test_tables_side_by_side_are_told_apart_by_their_titles(tmp_path: Path, cell: str, table: str,
                                                           found: tuple) -> None:
    book = build_xlsx(tmp_path / "book.xlsx", {"U": UNITS})

    assert table_label(book, "U", cell) == table
    assert twins(book, "U", cell) == found
    assert raw_labels(book, "U", "H3") == raw_labels(book, "U", "C3") == ("Helsinki", ("Total",), "2024")


def test_a_single_table_and_tables_without_titles_have_no_table_label(tmp_path: Path) -> None:
    untitled = cells(2, "Helsinki", 2023, 2024, None, "Helsinki", 2023, 2024) + cells(3, "Total", 10, 12, None, "Total",
                                                                                         1, 2)
    book = build_xlsx(tmp_path / "book.xlsx", {"S": cells(1, "Use (GWh)") + cells(2, "Area", 2024)
                                               + cells(3, "Total", 5), "N": untitled})

    assert table_label(book, "S", "B3") == ""
    assert table_label(book, "N", "C3") == table_label(book, "N", "G3") == ""
    assert twins(book, "N", "C3") == ((), ("G3",))


def test_a_table_without_a_title_of_its_own_does_not_take_the_title_of_the_table_before_it(tmp_path: Path) -> None:
    rows = (cells(1, "Use (GWh)") + cells(2, "Helsinki", 2023, 2024, None, "Helsinki", 2023, 2024)
            + cells(3, "Total", 10, 12, None, "Total", 1, 2))
    book = build_xlsx(tmp_path / "book.xlsx", {"S": rows})

    assert table_label(book, "S", "C3") == "Use (GWh)"
    assert table_label(book, "S", "G3") == ""


def test_a_raw_request_also_names_the_table_above_the_column() -> None:
    label = GoldLabel("SRC_e", "U", "H3", "Total", "2024", "Helsinki", (), "Per resident (kWh)")

    assert raw_requests("S1", label) == [CellLookup("g", "S1", "U", "Total", "2024", "Helsinki"),
                                         CellLookup("g", "S1", "U", "Total", "Per resident (kWh)|2024", "Helsinki")]


def test_a_catalogue_column_must_carry_the_gold_table() -> None:
    columns = (ColumnLabel("C", ("Use (GWh)", "2024")),)
    book = SourceCatalogue("S1", "SRC_e", "b.xlsx", "workbook", (SheetCatalogue("U", "", 3, (
        SheetBlock((2,), "Helsinki", columns, (RowLabel(3, "Total"),)),)),))
    gold = {("SRC_e", "U", "C3"): GoldLabel("SRC_e", "U", "C3", "Total", "2024", "Helsinki", (), "Use (GWh)")}
    other = {("SRC_e", "U", "C3"): GoldLabel("SRC_e", "U", "C3", "Total", "2024", "Helsinki", (),
                                             "Per resident (kWh)")}

    assert place(book, Cell("U", "C3"), gold) == ("ok", CellLookup("g", "S1", "U", "Total", "Use (GWh)|2024",
                                                                   "Helsinki"))
    assert place(book, Cell("U", "C3"), other) == ("label_mismatch", None)


def test_a_cell_of_tables_side_by_side_is_looked_up_under_the_catalogue_title_of_its_table() -> None:
    columns = (ColumnLabel("C", ("Use (GWh)", "2024")), ColumnLabel("H", ("Per resident (kWh)", "2024")))
    book = SourceCatalogue("S1", "SRC_e", "b.xlsx", "workbook", (SheetCatalogue("U", "", 3, (
        SheetBlock((2,), "Helsinki", columns, (RowLabel(3, "Total"),)),)),))
    gold = {("SRC_e", "U", "C3"): GoldLabel("SRC_e", "U", "C3", "Total", "2024", "Helsinki", (), "Use (GWh)"),
            ("SRC_e", "U", "H3"): GoldLabel("SRC_e", "U", "H3", "Total", "2024", "Helsinki", (),
                                            "PER  resident (kWh)")}

    assert place(book, Cell("U", "C3"), gold) == ("ok", CellLookup("g", "S1", "U", "Total", "Use (GWh)|2024",
                                                                   "Helsinki"))
    assert place(book, Cell("U", "H3"), gold) == ("ok", CellLookup("g", "S1", "U", "Total",
                                                                   "Per resident (kWh)|2024", "Helsinki"))


def test_the_gold_file_renders_and_parses_back() -> None:
    labels = [GoldLabel("SRC_e", "Results", "D4", 'Total "all"', "2032", "Area", ("x", "y"), "Use (GWh)"),
              GoldLabel("SRC_e", "Rés", "B2", "", "")]

    assert parse_gold(render_gold(labels)) == {(g.source_id, g.sheet, g.cell): g for g in labels}
    assert render_gold(labels).startswith("# ")


def test_an_empty_gold_file_has_no_labels() -> None:
    assert parse_gold("") == {}


# Two stacked tables per block: the totals of Helsinki hold the same number (to the last bits of a float), those of
# Espoo differ in 2024; the first total of Vantaa has no 2024 cell at all.
STACKED = (cells(1, "Helsinki", 2023, 2024) + cells(2, "Heat", 1, 2) + cells(3, "Total", 10, 12)
           + cells(4, "Helsinki", 2023, 2024) + cells(5, "Homes", 4, 5) + cells(6, "Total", 10, 12.0000000000001)
           + cells(7, "Espoo", 2023, 2024) + cells(8, "Total", 7, 8) + cells(9, "Espoo", 2023, 2024)
           + cells(10, "Total", 7, 9) + cells(11, "Vantaa", 2023, 2024) + cells(12, "Total", 3)
           + cells(13, "Vantaa", 2023, 2024) + cells(14, "Total", 3, 4))


@pytest.mark.parametrize("cell, expected", [("C3", (("C6",), ())), ("C6", (("C3",), ())), ("C8", ((), ("C10",))),
                                            ("B8", (("B10",), ())), ("C2", ((), ())), ("C1", ((), ())),
                                            ("C14", ((), ())), ("B14", (("B12",), ()))])
def test_cells_with_the_same_labels_are_twins_with_the_same_or_another_value(tmp_path: Path, cell: str,
                                                                            expected: tuple) -> None:
    book = build_xlsx(tmp_path / "book.xlsx", {"T": STACKED})

    assert twins(book, "T", cell) == expected


# Where the catalogue shows a gold place.

COLUMNS = (ColumnLabel("B", ("2010",)), ColumnLabel("C", ("2031",)), ColumnLabel("D", ("Year", "2032")))
SHEET = SheetCatalogue("Results", "Water use", 9, (
    SheetBlock((2,), "Area", COLUMNS, (RowLabel(4, "Total"),)),
    SheetBlock((6,), "Northfield", COLUMNS[:2], (RowLabel(7, "Parks"),), rows_cut=1)))
BOOK = SourceCatalogue("S1", "SRC_e", "water.xlsx", "workbook", (SHEET, SheetCatalogue("Notes", "", 2, ())),
                       notes_sheet="Notes", notes=(NoteEntry(1, "First note"),))
FIELDS = (FieldCatalogue("reference", "text", 3, 3, True, ("TPO1",)),)
TABLE = SourceCatalogue("S2", "SRC_t", "trees.csv", "table", tables=(TableCatalogue(None, 3, FIELDS, None, None),))
UNREADABLE = SourceCatalogue("S3", "SRC_u", "x.pdf", "unreadable", problem="damaged")
GOLD = {("SRC_e", "Results", "D4"): GoldLabel("SRC_e", "Results", "D4", "total", "2032")}


@pytest.mark.parametrize("locator, expected", [
    (Cell("Results", "D4"), ("ok", CellLookup("g", "S1", "Results", "Total", "2032", "Area"))),
    (Cell("Results", "C7"), ("ok", CellLookup("g", "S1", "Results", "Parks", "2031", "Northfield"))),
    (SheetRow("Results", 4), ("ok", RowLookup("g", "S1", "Results", "Total", "Area"))),
    (Note("Notes", 1), ("ok", NoteLookup("g", "S1", "Notes", 1))),
    (Cell("Other", "D4"), ("no_sheet", None)),
    (Cell("Results", "D5"), ("no_row", None)),
    (Cell("Results", "D7"), ("no_column", None)),
    (Cell("Results", "C8"), ("row_cut", None)),
    (SheetRow("Results", 8), ("row_cut", None)),
    (SheetRow("Results", 5), ("no_row", None)),
    (Note("Notes", 2), ("no_note", None)),
    (Note("Results", 1), ("no_note", None)),
    (Key("reference", "TPO1"), ("wrong_source_kind", None)),
    (Line(3), ("unsupported", None)),
    (None, ("unparsed", None)),
])
def test_a_workbook_place_is_found_by_the_labels_of_its_catalogue(locator: object, expected: tuple) -> None:
    assert place(BOOK, locator, GOLD) == expected


def test_a_sheet_left_out_for_the_budget_is_cut() -> None:
    cut = SourceCatalogue("S1", "SRC_e", "water.xlsx", "workbook", (SHEET,), cut=1)

    assert place(cut, Cell("Notes", "A1"), {}) == ("sheet_cut", None)


def test_labels_that_differ_from_the_gold_labels_are_a_mismatch() -> None:
    wrong = {("SRC_e", "Results", "D4"): GoldLabel("SRC_e", "Results", "D4", "Parks", "2032")}
    other = {("SRC_e", "Results", "D4"): GoldLabel("SRC_e", "Results", "D4", "Total", "2010")}

    block = {("SRC_e", "Results", "D4"): GoldLabel("SRC_e", "Results", "D4", "Total", "2032", "Northfield")}

    assert place(BOOK, Cell("Results", "D4"), wrong) == ("label_mismatch", None)
    assert place(BOOK, Cell("Results", "D4"), other) == ("label_mismatch", None)
    assert place(BOOK, Cell("Results", "D4"), block) == ("label_mismatch", None)


def test_a_row_label_of_any_label_column_and_the_gold_block_match() -> None:
    gold = {("SRC_e", "Results", "D4"): GoldLabel("SRC_e", "Results", "D4", "E0601", "2032", "area", ("Total",))}

    assert place(BOOK, Cell("Results", "D4"), gold)[0] == "ok"


@pytest.mark.parametrize("row_label, expected", [
    ("2025 | Commercial", ("ok", CellLookup("g", "S1", "U", "2025 | Commercial", "Use (GWh)", ""))),
    ("2025 | A|B", ("ok", CellLookup("g", "S1", "U", "2025 | A|B", "Use (GWh)", ""))),
    ("2025 | Domestic", ("label_mismatch", None)),
    ("2025 | Commercial | ", ("label_mismatch", None)),
])
def test_a_catalogue_row_label_joined_from_label_columns_matches_when_every_part_is_a_gold_row_label(
        row_label: str, expected: tuple) -> None:
    # The catalogue makes repeated row labels unique by joining its label columns with " | " (decision of
    # 20.11.2026); a label cell may hold "|" itself, and the trailing " | " of the last case leaves an empty part.
    book = SourceCatalogue("S1", "SRC_e", "b.xlsx", "workbook", (SheetCatalogue("U", "", 3, (
        SheetBlock((2,), "", (ColumnLabel("C", ("Use (GWh)",)),), (RowLabel(3, row_label),)),)),))
    gold = {("SRC_e", "U", "C3"): GoldLabel("SRC_e", "U", "C3", "2025", "Use (GWh)", "", ("Commercial", "A|B"))}

    assert place(book, Cell("U", "C3"), gold) == expected


def test_without_a_gold_label_the_last_heading_names_the_column() -> None:
    assert place(BOOK, Cell("Results", "D4"), {})[1].column == "2032"


@pytest.mark.parametrize("locator, expected", [
    (Key("reference", "TPO1"), ("ok", RecordLookup("g", "S2", ("reference", "TPO1"), "reference"))),
    (Column("reference"), ("ok", FieldLookup("g", "S2", "reference"))),
    (Key("species", "Oak"), ("no_field", None)),
    (Column("species"), ("no_field", None)),
    (Cell("Results", "D4"), ("wrong_source_kind", None)),
])
def test_a_table_place_is_found_by_its_field(locator: object, expected: tuple) -> None:
    assert place(TABLE, locator, {}) == expected


def test_an_unreadable_source_has_no_place() -> None:
    assert place(UNREADABLE, Cell("Results", "D4"), {}) == ("source_unreadable", None)


# Whether a lookup gives exactly the gold place.

def value(locator: object, stored: object = 4418.93, shown: str = "4,419", source: str = "SRC_e",
          block: str = "Area") -> Value:
    kind = "number" if isinstance(stored, float) else "text"
    sheet = getattr(locator, "sheet", "")
    return Value(kind, stored, shown, "", Subject(source, sheet, block, "Total"), Cited(source, locator, shown))


D4 = Target("q1", ("SRC_e",), Cell("Results", "D4"))


@pytest.mark.parametrize("result, expected", [
    (LookupResult("g", (value(Cell("Results", "D4")),)), "ok"),
    (LookupResult("g", (value(Cell("Results", "D4"), 4418.93, "x"),)), "ok"),
    (ToolError("unknown_row", 1, "row", "Totl", ("Total",)), "tool_error:unknown_row"),
    (LookupResult("g", (value(Cell("Results", "C4")),)), "wrong_place"),
    (LookupResult("g", (value(Cell("Results", "D4"), source="SRC_x"),)), "wrong_place"),
    (LookupResult("g", (value(Cell("Results", "D4")), value(Cell("Results", "D4")))), "wrong_place"),
    (LookupResult("g", (value(Cell("Results", "D4"), 4418.9),)), "wrong_value"),
    (LookupResult("g", series=Series("r", ("a",), Cited("SRC_e", Column("r"), "r"))), "wrong_place"),
])
def test_a_cell_lookup_must_give_the_gold_cell_with_its_stored_number(result: object, expected: str) -> None:
    assert check(result, D4, (4418.93, None)) == expected


def test_a_twin_with_the_same_value_is_the_right_place_with_its_own_value() -> None:
    target = Target("q1", ("SRC_e",), Cell("T", "C3"))
    twin = {Cell("T", "C6"): (12.0000000000001, None)}

    assert check(LookupResult("g", (value(Cell("T", "C6"), 12.0000000000001),)), target, (12.0, None), twin) == "ok"
    assert check(LookupResult("g", (value(Cell("T", "C6"), 12.0),)), target, (12.0, None), twin) == "wrong_value"
    assert check(LookupResult("g", (value(Cell("T", "C9"), 12.0),)), target, (12.0, None), twin) == "wrong_place"


def test_a_cell_of_a_stacked_table_must_name_the_gold_block() -> None:
    result = LookupResult("g", (value(Cell("Results", "D4"), block="Northfield"),))

    assert check(result, D4, (4418.93, None), block="Area") == "wrong_block"
    assert check(result, D4, (4418.93, None), block="northfield") == "ok"
    assert check(result, D4, (4418.93, None), block="") == "ok"
    assert check(LookupResult("g", (value(Cell("Results", "C4")),)), D4, (4418.93, None), block="X") == "wrong_place"


def test_a_shown_cell_is_compared_by_its_text() -> None:
    result = LookupResult("g", (value(Cell("Results", "D4"), "[z]", "[z]"),))

    assert check(result, D4, (None, "[z]")) == "ok"
    assert check(result, D4, (None, "[x]")) == "wrong_value"


# Side by side: a second table from column E, whose Helsinki total in 2024 differs from the first one's.
SIDE = (cells(1, "Helsinki", 2023, 2024, None, "Helsinki", 2023, 2024)
        + cells(2, "Total", 10, 12, None, "Total", 10, 40))


@pytest.mark.parametrize("cell, labels, found", [("C2", ("Helsinki", ("Total",), "2024"), ((), ("G2",))),
                                                 ("G2", ("Helsinki", ("Total",), "2024"), ((), ("C2",))),
                                                 ("F2", ("Helsinki", ("Total",), "2023"), (("B2",), ()))])
def test_a_table_beside_another_takes_its_block_from_its_own_label_column(tmp_path: Path, cell: str, labels: tuple,
                                                                          found: tuple) -> None:
    book = build_xlsx(tmp_path / "book.xlsx", {"S": SIDE})

    assert raw_labels(book, "S", cell) == labels
    assert twins(book, "S", cell) == found


def test_the_block_of_a_table_beside_another_is_the_header_text_of_its_own_first_label_column(tmp_path: Path) -> None:
    rows = (cells(1, "Helsinki", 2023, 2024, None, "Espoo", 2023, 2024)
            + cells(2, "Total", 10, 12, None, "Total", 10, 40))
    book = build_xlsx(tmp_path / "book.xlsx", {"S": rows})

    assert raw_labels(book, "S", "G2") == ("Espoo", ("Total",), "2024")
    assert raw_labels(book, "S", "C2") == ("Helsinki", ("Total",), "2024")
    assert twins(book, "S", "G2") == ((), ())


def test_a_note_lookup_is_checked_against_the_note_text_read_here() -> None:
    note = Target("q1", ("SRC_e",), Note("Notes", 1))

    assert check(LookupResult("g", (value(Note("Notes", 1), "First  note", "x"),)), note, "First note") == "ok"
    assert check(LookupResult("g", (value(Note("Notes", 1), "garbage", "garbage"),)), note,
                 "First note") == "wrong_value"


def test_a_column_lookup_of_another_column_is_the_wrong_place() -> None:
    other = LookupResult("g", series=Series("name", ("Oak",), Cited("SRC_t", Column("name"), "name")))

    assert check(other, Target("q1", ("SRC_t",), Column("species")), ("Oak",)) == "wrong_place"


def test_a_key_column_and_row_lookup_is_checked_against_the_values_read_here() -> None:
    key = Target("q1", ("SRC_t",), Key("reference", "TPO1"))
    column = Target("q1", ("SRC_t",), Column("species"))
    row = Target("q1", ("SRC_e",), SheetRow("Results", 4))
    cells_of_row = {"A": (None, "Total"), "B": (3150.5, "3150.5"), "D": (4418.93, "4418.93")}

    assert check(LookupResult("g", (value(Key("reference", "TPO1"), "TPO1", source="SRC_t"),)), key, "TPO1") == "ok"
    assert check(LookupResult("g", (value(Key("reference", "TPO1"), "TPO9", source="SRC_t"),)), key,
                 "TPO1") == "wrong_value"
    species = Cited("SRC_t", Column("species"), "species")
    assert check(LookupResult("g", series=Series("species", ("Oak", None), species)), column, ("Oak", "")) == "ok"
    assert check(LookupResult("g", series=Series("species", ("Ash", None), species)), column,
                 ("Oak", "")) == "wrong_value"
    assert check(LookupResult("g", (value(Cell("Results", "B4"), 3150.5), value(Cell("Results", "D4")))), row,
                 cells_of_row) == "ok"
    assert check(LookupResult("g", (value(Cell("Results", "B4"), 1.0),)), row, cells_of_row) == "wrong_value"
    assert check(LookupResult("g", (value(Cell("Results", "E4"), 1.0),)), row, cells_of_row) == "wrong_value"
    assert check(LookupResult("g", (value(Cell("Results", "A4"), "Total", "Total"),)), row, cells_of_row) == "ok"


def test_a_key_column_row_and_note_lookup_must_give_their_place() -> None:
    key = Target("q1", ("SRC_t",), Key("reference", "TPO1"))
    row = Target("q1", ("SRC_e",), SheetRow("Results", 4))

    assert check(LookupResult("g", (value(Key("reference", "tpo1"), "TPO1", source="SRC_t"),)), key, None) == "ok"
    assert check(LookupResult("g", (value(Key("reference", "TPO2"), "TPO2", source="SRC_t"),)), key,
                 None) == "wrong_place"
    assert check(LookupResult("g", series=Series("r", ("a",), Cited("SRC_t", Column("reference"), "r"))),
                 Target("q1", ("SRC_t",), Column("reference")), None) == "ok"
    assert check(LookupResult("g", (value(Cell("Results", "B4")), value(Cell("Results", "D4")))), row, None) == "ok"
    assert check(LookupResult("g", (value(Cell("Results", "B4")), value(Cell("Results", "D7")))), row,
                 None) == "wrong_place"
    assert check(LookupResult("g", (value(Note("Notes", 1), "First note", "First note"),)),
                 Target("q1", ("SRC_e",), Note("Notes", 1)), None) == "ok"


# The tool.

def fake_catalogue(source, alias: str) -> SourceCatalogue:
    if source.original_file == "water.xlsx":
        return SourceCatalogue(alias, source.source_id, "water.xlsx", "workbook", (SHEET,))
    return SourceCatalogue(alias, source.source_id, source.original_file, "unreadable", problem="source")


def fake_cell(step: CellLookup, catalogue: SourceCatalogue, values: str, block: str = "Area") -> LookupResult:
    if step.row != "Total":
        raise RuntimeError("broken")
    column = {"2010": "B", "2031": "C", "2032": "D"}[step.column]
    stored = {"B": 3150.5, "C": 4273.2, "D": 4418.93}[column]
    return LookupResult(step.id, (value(Cell(step.sheet, f"{column}4"), stored if values == "stored" else 1.0,
                                        block=block),))


def cut_all(catalogues: tuple[SourceCatalogue, ...], settings: ToolSettings) -> tuple[Fitted, ...]:
    return tuple(Fitted(SourceCatalogue(c.alias, c.source_id, c.file, c.kind, c.sheets, cut=1)
                        if c.kind == "workbook" else c, 10, 1) for c in catalogues)


def row(qid: str, evidence: list[str], sources: tuple[str, ...] = ("SRC_e",)) -> dict:
    return question_row(qid, list(sources), case="case-e") | {"Answer": "An answer.", "Evidence": json.dumps(evidence)}


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    book = build_xlsx(tmp_path / "built.xlsx", {"Results": RESULTS, "Notes": NOTES}).read_bytes()
    zones = json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"reference": "1/A1", "name": "Park"}, "geometry": None}]}).encode()
    data = hashed_data(tmp_path, {"SRC_e": ("water.xlsx", book, "Train"), "SRC_p": ("plan.pdf", b"%PDF", "Train"),
                                  "SRC_t": ("trees.csv", b"reference,species\nTPO1,Oak\nTPO2,\n", "Train"),
                                  "SRC_g": ("zones.geojson", zones, "Train"),
                                  "SRC_k": ("trees.gpkg", gpkg_bytes(tmp_path, ["T1", "T2"]), "Train")})
    write_csv(data / "Train.csv", TRAIN_COLUMNS, [
        row("t1", ["water.xlsx, sheet Results, cell D4", "water.xlsx, sheet Results, cell C4"]),
        row("t2", ["water.xlsx, sheet Results, cell C7", "plan.pdf, page 2", "nowhere.txt, line 1"],
            ("SRC_e", "SRC_p"))])
    dev = tmp_path / "dev"
    dev.mkdir()
    write_csv(dev / "dev.csv", TRAIN_COLUMNS, [row("d1", ["water.xlsx, sheet Results, cell B4"])])
    (dev / "questions.toml").write_text('[cases."case-e"]\nvalues = "stored"\n', encoding="utf-8")
    return data, dev


def run_tool(folders: tuple[Path, Path], *args: str, modules: tuple[str, ...] = ()) -> tuple[int, str]:
    data, dev = folders
    out = io.StringIO()
    code = lookup_eval.main(list(args), {ENV_VAR: str(data)}, data / "absent.toml", out, dev, modules)
    return code, out.getvalue()


def test_gold_build_writes_the_gold_file_and_check_compares_it(folders: tuple[Path, Path]) -> None:
    code, output = run_tool(folders, "gold-build")

    assert code == 0, output
    gold = parse_gold((folders[1] / "lookup_gold.toml").read_text(encoding="utf-8"))
    assert gold[("SRC_e", "Results", "C7")] == GoldLabel("SRC_e", "Results", "C7", "Parks", "2031", "Northfield")
    assert len(gold) == 4
    assert run_tool(folders, "gold-check")[0] == 0

    (folders[1] / "lookup_gold.toml").write_text("", encoding="utf-8")
    code, output = run_tool(folders, "gold-check")
    assert code == 1 and "lookup_gold.toml differs from the sources: 4 cells" in output


def test_without_tools_every_place_is_not_available(folders: tuple[Path, Path]) -> None:
    code, output = run_tool(folders)

    assert code == 0, output
    assert "Lookup on train + dev: 3 questions, 6 gold places, catalogue not_available, lookups not_available." \
        in output
    assert "water.xlsx" in output and "unparsed" in output


def test_with_tools_it_prints_coverage_and_accuracy_per_source(folders: tuple[Path, Path],
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    run_tool(folders, "gold-build")
    modules = install(monkeypatch, catalogue=fake_catalogue, fit=cut_all, executors={"cell": fake_cell})

    code, output = run_tool(folders, "--show", modules=modules)

    assert code == 0, output
    assert "water.xlsx" in output
    assert "  covered 4/4, after the budget 4/4, lookup 3/4, raw labels 3/4" in output
    assert "t2 water.xlsx sheet Results, cell C7: catalogue ok, budget ok, lookup crash:RuntimeError, " \
           "raw crash:RuntimeError" in output
    assert "t2 plan.pdf page 2: catalogue source_unreadable" in output
    assert "Overall: covered 4/6, after the budget 4/6, lookup 3/6, raw labels 3/6" in output


def test_the_tools_get_the_context_of_the_run_and_a_missing_module_is_not_available(
        folders: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []
    modules = install(monkeypatch, catalogue=fake_catalogue, executors={"cell": fake_cell}, seen=seen)

    code, output = run_tool(folders, modules=modules + ("b2_no_such_tool_module",))

    assert code == 0, output
    assert "catalogue available, lookups cell." in output
    context = seen[0]
    assert isinstance(context.index, IndexStore) and isinstance(context.tool_settings, ToolSettings)
    assert set(context.sources) == {"SRC_e", "SRC_p"} and context.data_dir == folders[0]
    missing = run_tool(folders, modules=("b2_no_such_tool_module",))[1]
    assert "catalogue not_available, lookups not_available." in missing


def test_a_lookup_that_names_another_block_is_a_miss(folders: tuple[Path, Path],
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    run_tool(folders, "gold-build")
    modules = install(monkeypatch, catalogue=fake_catalogue,
                      executors={"cell": lambda step, catalogue, values: fake_cell(step, catalogue, values, "Other")})

    code, output = run_tool(folders, "--show", modules=modules)

    assert code == 0, output
    assert "t1 water.xlsx sheet Results, cell D4: catalogue ok, budget not_applied, lookup wrong_block, " \
           "raw wrong_block" in output


def test_a_raw_lookup_counts_when_any_of_its_requests_gives_the_cell(folders: tuple[Path, Path],
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    gold = render_gold([GoldLabel("SRC_e", "Results", "D4", "Sum", "2032", "", ("Total",))])
    (folders[1] / "lookup_gold.toml").write_text(gold, encoding="utf-8")

    def by_total(step: CellLookup, catalogue: SourceCatalogue, values: str) -> LookupResult | ToolError:
        return fake_cell(step, catalogue, values) if step.row == "Total" else ToolError("ambiguous", 1, "row")

    modules = install(monkeypatch, catalogue=fake_catalogue, executors={"cell": by_total})

    code, output = run_tool(folders, "--show", modules=modules)

    assert code == 0, output
    assert "t1 water.xlsx sheet Results, cell C4: catalogue ok, budget not_applied, lookup ok, raw no_gold" in output
    assert "t1 water.xlsx sheet Results, cell D4: catalogue ok, budget not_applied, lookup ok, raw ok" in output


def test_a_missing_gold_file_skips_the_raw_lookups(folders: tuple[Path, Path],
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    modules = install(monkeypatch, catalogue=fake_catalogue, executors={"cell": fake_cell})

    code, output = run_tool(folders, modules=modules)

    assert code == 0, output
    assert "after the budget not_applied" in output and "raw labels 0/4" in output


def test_a_catalogue_without_lookups_is_not_available(folders: tuple[Path, Path],
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    code, output = run_tool(folders, "--show", modules=install(monkeypatch, catalogue=fake_catalogue))

    assert code == 0, output
    assert "lookup 0/4" in output and "lookup not_available" in output


@pytest.mark.parametrize("source, locator, expected", [
    ("SRC_e", Note("Notes", 1), "First note"),
    ("SRC_e", Note("Notes", 9), None),
    ("SRC_e", SheetRow("Results", 4), {"A": (None, "Total"), "B": (3150.5, "3150.5"), "C": (4273.2, "4273.2"),
                                       "D": (4418.93, "4418.93")}),
    ("SRC_t", Key("reference", "TPO1"), "TPO1"),
    ("SRC_t", Key("reference", "TPO9"), None),
    ("SRC_g", Key("properties.reference", "1/A1"), "1/A1"),
    ("SRC_t", Column("species"), ("Oak", "")),
    ("SRC_t", Column("height"), None),
    ("SRC_g", Column("properties.reference"), ("1/A1",)),
    ("SRC_k", Column("*.reference"), ("T1", "T2")),
    ("SRC_k", Column("trees.reference"), ("T1", "T2")),
    ("SRC_t", Line(2), None),
])
def test_the_expected_value_of_every_kind_of_place_is_read_from_the_source(folders: tuple[Path, Path], source: str,
                                                                          locator: object, expected: object) -> None:
    from genai_skopje.dataset import load_manifest

    found = lookup_eval._expected(Target("q1", (source,), locator), load_manifest(folders[0]), folders[0])

    if isinstance(expected, dict):
        assert {column: stored for column, (stored, _) in found.items()} == \
            {column: stored for column, (stored, _) in expected.items()}
        assert found["A"] == (None, "Total")
    else:
        assert found == expected


def test_every_kind_of_gold_place_gets_an_expected_value(folders: tuple[Path, Path]) -> None:
    """Every kind the gold holds (a cell, a note, a key and a row of a workbook, a key of CSV and GeoJSON, a column of
    CSV, GeoJSON and GeoPackage) is checked against the source, so no kind can skip its check (review round 2)."""
    from genai_skopje.dataset import load_manifest

    places = [("SRC_e", Cell("Results", "D4")), ("SRC_e", Note("Notes", 1)), ("SRC_e", SheetRow("Results", 4)),
              ("SRC_t", Key("reference", "TPO1")), ("SRC_g", Key("properties.reference", "1/A1")),
              ("SRC_t", Column("species")), ("SRC_g", Column("properties.reference")),
              ("SRC_k", Column("*.reference"))]
    manifest = load_manifest(folders[0])

    missing = [(source, locator) for source, locator in places
               if lookup_eval._expected(Target("q1", (source,), locator), manifest, folders[0]) is None]

    assert missing == []


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_every_train_and_dev_gold_place_gets_an_expected_value() -> None:
    """With the real data: every parsed gold place of Train and dev has a value read from its source."""
    from genai_skopje.dataset import load_manifest
    from gold import targets
    from retrieval_eval import DEV_DIR, _examples

    data = Path(os.environ[ENV_VAR])
    manifest = load_manifest(data)
    places = [target for example in _examples(data, DEV_DIR, manifest, False)
              for target in targets(example, manifest) if target.locator is not None]

    missing = [(t.question_id, str(t.locator)) for t in places if lookup_eval._expected(t, manifest, data) is None]

    assert places and missing == []


def test_a_cell_that_cannot_be_read_has_no_expected_value(folders: tuple[Path, Path]) -> None:
    from genai_skopje.dataset import load_manifest

    manifest = load_manifest(folders[0])
    target = Target("q1", ("SRC_e",), Cell("Missing", "A1"))

    assert lookup_eval._expected(target, manifest, folders[0]) is None
    found = lookup_eval._expected(Target("q1", ("SRC_e",), Cell("Results", "D4")), manifest, folders[0])
    assert found == (4418.93, None)
    assert lookup_eval._twins(Target("q1", ("SRC_p",), Cell("S", "A1")), manifest, folders[0]) == ({}, ())


def test_two_texts_are_the_same_value_only_when_equal() -> None:
    assert lookup_eval._same_value((None, "[z]"), (None, "[z]"))
    assert not lookup_eval._same_value((None, "[z]"), (None, "[x]"))
    assert not lookup_eval._same_value((None, "12"), (12.0, "12"))


def stacked_catalogue(source, alias: str) -> SourceCatalogue:
    columns = (ColumnLabel("B", ("2023",)), ColumnLabel("C", ("2024",)))
    sheet = SheetCatalogue("T", "", 10, (SheetBlock((1,), "Helsinki", columns, (RowLabel(3, "Total"),)),
                                         SheetBlock((7,), "Espoo", columns, (RowLabel(8, "Total"),))))
    return SourceCatalogue(alias, source.source_id, source.original_file, "workbook", (sheet,))


def stacked_cell(step: CellLookup, catalogue: SourceCatalogue, values: str) -> LookupResult:
    found = {"Helsinki": ("C6", 12.0000000000001), "Espoo": ("C8", 8.0)}[step.block]
    return LookupResult(step.id, (value(Cell("T", found[0]), found[1], block=step.block),))


@pytest.fixture
def stacked(tmp_path: Path) -> tuple[Path, Path]:
    book = build_xlsx(tmp_path / "built.xlsx", {"T": STACKED}).read_bytes()
    data = hashed_data(tmp_path, {"SRC_e": ("book.xlsx", book, "Train")})
    write_csv(data / "Train.csv", TRAIN_COLUMNS, [row("t1", ["book.xlsx, sheet T, cell C3"])])
    dev = tmp_path / "dev"
    dev.mkdir()
    write_csv(dev / "dev.csv", TRAIN_COLUMNS, [row("d1", ["book.xlsx, sheet T, cell C8"])])
    (dev / "questions.toml").write_text("", encoding="utf-8")
    return data, dev


def test_a_twin_is_accepted_and_labels_of_cells_with_other_values_are_ambiguous(
        stacked: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    modules = install(monkeypatch, catalogue=stacked_catalogue, executors={"cell": stacked_cell})

    code, output = run_tool(stacked, "--show", modules=modules)

    assert code == 0, output
    assert "covered 2/2, after the budget not_applied, lookup 1/2" in output
    assert "d1 book.xlsx sheet T, cell C8: catalogue ok, budget not_applied, lookup ambiguous_gold, raw no_gold" \
        in output
    assert "Ambiguous gold places: 1\n  d1 book.xlsx sheet T, cell C8: also C10 with another value" in output


def test_ambiguous_gold_places_are_listed_without_tools(stacked: tuple[Path, Path]) -> None:
    code, output = run_tool(stacked)

    assert code == 0, output
    assert "Ambiguous gold places: 1\n  d1 book.xlsx sheet T, cell C8: also C10 with another value" in output


def test_a_missing_data_folder_exits_with_2(folders: tuple[Path, Path]) -> None:
    out = io.StringIO()

    assert lookup_eval.main([], {}, folders[0] / "absent.toml", out, folders[1]) == 2
    assert out.getvalue().startswith("Error: ")


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["lookup_eval.py"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(lookup_eval.__file__)), run_name="__main__")

    assert exit_info.value.code == 2
