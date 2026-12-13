"""The text of a catalogue as the model reads it (#680 plan, step 1, 20.11.2026): one function of the contract, so the
fitter of the catalogue package (A1) and the agent's prompt (B3) count the same text. Invented catalogues only."""

from dataclasses import replace

from genai_skopje import tools
from genai_skopje.tools.contract import (ColumnLabel, FieldCatalogue, RowLabel, SheetBlock, SheetCatalogue,
                                         SourceCatalogue, TableCatalogue)
from genai_skopje.tools.text import catalogue_text
from toolsfixtures import CATALOGUES


def test_a_workbook_shows_its_sheets_blocks_markers_and_notes() -> None:
    assert catalogue_text(CATALOGUES["S1"]) == (
        "S1 (water.xlsx) [workbook]\n"
        "  sheet Results: Water use (ML)\n"
        "    markers: [z]\n"
        "    block [ML]\n"
        "      columns: 2031; 2032\n"
        "      rows: Total; Households\n"
        "  sheet Notes\n"
        "  sheet Data 2024\n"
        "    block [ML]\n"
        "      columns: 2031; (same as Results)\n"
        "      rows: Total; Households\n"
        "  notes (Notes):\n"
        "    [1] [z] = not applicable\n"
        "    [4] Estimated from a survey")


def test_a_table_shows_its_fields_with_kind_counts_key_and_samples() -> None:
    assert catalogue_text(CATALOGUES["S2"]) == (
        "S2 (trees.csv) [table]\n"
        "  table (default) (3 records)\n"
        "    reference (text, 3/3, key): T1, T2\n"
        "    status (text, 3/2): standing, felled")
    assert catalogue_text(CATALOGUES["S3"]) == (
        "S3 (zones.geojson) [table]\n"
        "  table (default) (2 records) geometry=Polygon crs=EPSG:4326\n"
        "    properties.reference (text, 2/2, key): 1912/A1")


def test_a_text_source_and_an_unreadable_one_are_one_line() -> None:
    assert catalogue_text(CATALOGUES["S4"]) == "S4 (plan.md) [text]"
    assert catalogue_text(CATALOGUES["S5"]) == "S5 (scan.pdf) [unreadable] problem=unsupported"


def test_cuts_incomplete_sheets_block_labels_and_units_of_their_own_are_shown() -> None:
    block = SheetBlock((1,), "North", (ColumnLabel("A", ("Area",)), ColumnLabel("B", ("2031", "Total"), "t"),
                                       ColumnLabel("C", (), "ML")), (RowLabel(2, "Parks"),), "ML", rows_cut=3)
    sheet = SheetCatalogue("Big", "", 900, (block,), complete=False)
    table = TableCatalogue("trees", 9, (FieldCatalogue("height", "number", 9, 4, False, (), "m"),), None, None)
    book = SourceCatalogue("S7", "SRC_7", "big.ods", "workbook", sheets=(sheet,), cut=2)

    assert catalogue_text(book) == (
        "S7 (big.ods) [workbook] (+2 cut)\n"
        "  sheet Big [incomplete]\n"
        "    block North [ML]\n"
        "      columns: Area; 2031 / Total [t]; C\n"
        "      rows: Parks (+3 cut)")
    assert catalogue_text(SourceCatalogue("S8", "SRC_8", "t.gpkg", "table", tables=(table,))) == (
        "S8 (t.gpkg) [table]\n  table trees (9 records)\n    height (number, 9/4) [m]")


def test_a_block_with_only_cut_rows_or_no_columns_shows_what_it_has() -> None:
    only_cut = SheetBlock((1,), "", (), (), "", rows_cut=5)
    sheet = SheetCatalogue("S", "T", 9, (only_cut,))
    book = SourceCatalogue("S1", "SRC_1", "b.xlsx", "workbook", sheets=(sheet,))

    assert catalogue_text(book) == "S1 (b.xlsx) [workbook]\n  sheet S: T\n    block\n      rows: (+5 cut)"


def test_same_columns_are_named_once_per_block_label() -> None:
    first = SheetBlock((1,), "North", (ColumnLabel("A", ("Area",)), ColumnLabel("B", ("2031",))), ())
    second = replace(first, label="South")
    book = SourceCatalogue("S1", "SRC_1", "b.xlsx", "workbook",
                           sheets=(SheetCatalogue("Stacked", "", 9, (first, second)),))

    assert catalogue_text(book).splitlines()[-1] == "      columns: Area; (same as Stacked:North)"


def test_the_package_gives_it() -> None:
    assert tools.catalogue_text is catalogue_text and "catalogue_text" in tools.__all__


def test_a_block_of_one_column_is_never_named_as_the_same_as_another() -> None:
    one = SheetBlock((1,), "", (ColumnLabel("A", ("Area",)),), ())
    book = SourceCatalogue("S1", "SRC_1", "b.xlsx", "workbook",
                           sheets=(SheetCatalogue("A", "", 1, (one,)), SheetCatalogue("B", "", 1, (one,))))

    assert catalogue_text(book).count("columns: Area") == 2 and "same as" not in catalogue_text(book)
