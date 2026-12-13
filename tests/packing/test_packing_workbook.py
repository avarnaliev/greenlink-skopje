"""The map of a workbook (package V2 plan, step 10, 16.11.2026): its sheets, each with a title, header rows, blocks
and row labels, from one pass over the pieces of its reader. Two common shapes, with invented data: a sheet with the
years as numbers in a header row that repeats per block, and a sheet with a title of several rows over a text
header (neutral fixtures, review round 3, 16.11.2026)."""

import sys
from pathlib import Path

import pytest

from genai_skopje.locators import Cell, SheetRow
from genai_skopje.packing.workbook import Block, cut_text, map_pieces, read_workbook, split_cell
from genai_skopje.readers import Piece
from genai_skopje.readers.xlsx import column_letters
from packingfixtures import COUNTING, READERS, data_folder, settings, sheet_row, xlsx

YEARS = (("B", 2010.0), ("C", 2031.0), ("D", 2032.0), ("E", "Change % 2031-2032"))
WATER = [
    sheet_row("Results", 1, ("A", "Water use (ML)")),
    sheet_row("Results", 2, ("A", "Area"), *YEARS),
    sheet_row("Results", 3, ("A", "Kühlwasser"), ("B", 512.25, "512"), ("C", 1090.25, "1,090"),
              ("D", 1102.5, "1,103"), ("E", 1.0)),
    sheet_row("Results", 4, ("A", "Total"), ("B", 3150.4667, "3,150"), ("C", 4273.2, "4,273"),
              ("D", 4418.93, "4,419"), ("E", 3.41)),
    sheet_row("Results", 6, ("A", "Northfield"), *YEARS),
    sheet_row("Results", 7, ("A", "Parks"), ("B", 611.2, "611"), ("C", 700.0, "700"), ("D", 710.0, "710"),
              ("E", 2.0)),
]
VISITS = [
    sheet_row("T01a", 1, ("A", "Visits to municipal libraries by district")),
    sheet_row("T01a", 2, ("A", "This sheet holds one table.")),
    sheet_row("T01a", 3, ("A", "Shorthand in this table: [n] = no data.")),
    sheet_row("T01a", 4, ("A", "Table T01a")),
    sheet_row("T01a", 8, ("A", "Season ending June"), ("B", "Upper Town"), ("C", "Old Port"), ("D", "All districts")),
    sheet_row("T01a", 9, ("A", 2041.0), ("B", 88.30215, "88"), ("C", 1302.4417, "1,302"), ("D", 4000.0)),
    sheet_row("T01a", 23, ("A", 2055.0), ("B", 91.6, "92"), ("C", 4762.815394, "4,763"), ("D", "[n]")),
]


def test_a_sheet_with_a_numeric_header_repeated_per_block() -> None:
    sheet = map_pieces(WATER, COUNTING).sheet("Results")

    assert sheet.headers == (2, 6)
    assert sheet.title == "Water use (ML)"
    assert sheet.labels == {1: "Water use (ML)", 2: "Area", 3: "Kühlwasser", 4: "Total", 6: "Northfield", 7: "Parks"}
    assert sheet.blocks() == (
        Block(2, "Area", {"A": "Area", "B": "2010", "C": "2031", "D": "2032", "E": "Change % 2031-2032"}, (3, 4)),
        Block(6, "Northfield", {"A": "Northfield", "B": "2010", "C": "2031", "D": "2032", "E": "Change % 2031-2032"},
              (7,)))
    assert sheet.cells[4]["D"] == "4,419 (stored 4418.93)"
    assert (sheet.rows, sheet.citable, sheet.complete) == (6, True, True)


def test_a_repeated_header_may_differ_in_the_label_of_a_table_beside_it() -> None:
    # A second table to the right has its own label column (G), which names the area of each block too (found on
    # the Train run, 16.11.2026).
    years = (("B", 2010.0), ("C", 2031.0), ("D", 2032.0))
    pieces = [sheet_row("R", 2, ("A", "Area"), *years, ("G", "Area"), ("H", 2010.0), ("I", 2032.0)),
              sheet_row("R", 3, ("A", "Total"), ("B", 1.5), ("C", 2.5), ("D", 3.5), ("G", "Total"), ("H", 4.5),
                        ("I", 5.5)),
              sheet_row("R", 6, ("A", "Northfield"), *years, ("G", "Northfield"), ("H", 2010.0), ("I", 2032.0)),
              sheet_row("R", 7, ("A", "Total"), ("B", 1.0), ("C", 2031.0), ("D", 2.0), ("G", "x"), ("H", 3.0),
                        ("I", 4.0))]

    assert map_pieces(pieces, COUNTING).sheet("R").headers == (2, 6)


def test_a_sheet_with_a_title_over_a_text_header() -> None:
    sheet = map_pieces(VISITS, COUNTING).sheet("T01a")

    assert sheet.headers == (8,)
    assert sheet.title == ("Visits to municipal libraries by district · This sheet holds one table. · "
                           "Shorthand in this table: [n] = no data.")
    assert sheet.blocks()[0].rows == (9, 23) and sheet.labels[23] == "2055"


def test_the_title_keeps_its_first_rows_within_its_limit() -> None:
    sheet = map_pieces(VISITS, settings(overview_title_rows=2, overview_title_max_chars=40)).sheet("T01a")

    assert sheet.title == "Visits to municipal libraries by distri…"


def test_a_later_text_header_starts_a_block_but_markers_and_notes_do_not() -> None:
    pieces = VISITS + [
        sheet_row("T01a", 24, ("A", 2056.0), ("B", "[n]"), ("C", "[n]"), ("D", 5.0)),
        sheet_row("T01a", 25, ("A", 4.0), ("B", "Libraries in the centre follow another schedule.")),
        sheet_row("T01a", 30, ("A", "Area"), ("B", "Loans"), ("C", "Costs"), ("D", 2032.0)),
        sheet_row("T01a", 31, ("A", "Upper Town"), ("B", 1.5), ("C", 2.5))]

    sheet = map_pieces(pieces, COUNTING).sheet("T01a")

    assert sheet.headers == (8, 30)
    assert sheet.blocks()[1] == Block(30, "Area", {"A": "Area", "B": "Loans", "C": "Costs", "D": "2032"}, (31,))


def test_a_text_header_needs_its_share_of_text() -> None:
    # Row 31 is the data row the header needs since the owner's decision of 16.11.2026.
    pieces = VISITS + [sheet_row("T01a", 30, ("A", "Area"), ("B", "Loans"), ("C", "Costs"), ("D", 1.0), ("E", 2.0)),
                       sheet_row("T01a", 31, ("A", "Upper Town"), ("B", 1.5))]

    assert map_pieces(pieces, settings(header_min_text_share=0.6)).sheet("T01a").headers == (8,)
    assert map_pieces(pieces, settings(header_min_text_share=0.5)).sheet("T01a").headers == (8, 30)


def test_the_first_header_needs_its_share_of_the_widest_row() -> None:
    # Row 1, the title, has 1 of the 5 cells of the widest row.
    assert map_pieces(WATER, settings(header_min_fill_share=0.5)).sheet("Results").headers == (2, 6)
    assert map_pieces(WATER, settings(header_min_fill_share=0.2)).sheet("Results").headers == (1,)


# The header rules of the owner's decision of 16.11.2026: a header only at the start of a block (the first row, a
# row after empty rows, or after sparse title rows), not when a text value of it repeats in its column below it in
# its block, nor when its block has no data row; a repeated header not when it repeats the row above it.

def rows_of(sheet: str, rows: dict[int, list]) -> list[Piece]:
    return [sheet_row(sheet, number, *[(column_letters(i + 1), value) for i, value in enumerate(values)])
            for number, values in rows.items()]


def test_the_rows_of_a_text_table_are_data_under_its_header() -> None:
    pieces = rows_of("Plan", {1: ["No", "Measure", "Responsible", "Status"],
                              2: [1.0, "Plant street trees", "Parks office", "Open"],
                              3: [2.0, "Fix lamps", "Works", "Done"],
                              4: [3.0, "Paint benches", "Parks office", "Open"]})

    sheet = map_pieces(pieces, COUNTING).sheet("Plan")

    assert sheet.headers == (1,) and sheet.blocks()[0].rows == (2, 3, 4)


def test_a_long_table_without_a_header_has_no_header_and_its_rows_are_data() -> None:
    pieces = rows_of("Long", {1: ["North", "Energy", "GWh", 2031.0, 123.0],
                              2: ["North", "Energy", "GWh", 2032.0, 130.0],
                              3: ["South", "Energy", "GWh", 2031.0, 98.0]})

    sheet = map_pieces(pieces, COUNTING).sheet("Long")

    assert sheet.headers == ()
    assert [(block.header, block.rows) for block in sheet.blocks()] == [(None, (1, 2, 3))]


def test_a_long_table_of_text_only_has_no_header() -> None:
    # Review round 4, 16.11.2026: rows repeating the first row's text are data rows, not the header again.
    pieces = rows_of("Text", {1: ["North", "Energy", "Electricity", "GWh"],
                              2: ["South", "Energy", "Electricity", "GWh"], 3: ["East", "Energy", "Heat", "GWh"]})

    assert map_pieces(pieces, COUNTING).sheet("Text").headers == ()


def test_the_long_format_check_alone_keeps_a_first_data_row_from_being_a_header() -> None:
    # Without the check the first row would be the header (1,): only "North" in column A comes again below it.
    pieces = rows_of("Mixed", {1: ["North", "Energy", "GWh", 2031.0, 123.0], 2: ["South", "Water", "m3", 2031.0, 50.0],
                               3: ["North", "Waste", "t", 2032.0, 9.0]})

    assert map_pieces(pieces, COUNTING).sheet("Mixed").headers == ()


@pytest.mark.parametrize("note, headers", [(["Note"], (3,)), (["Note", "x"], ())])
def test_a_row_exactly_at_the_fill_share_is_not_sparse(note: list, headers: tuple) -> None:
    # Widest row 4, share 0.5: one cell is sparse, two cells (exactly at the share) are not. Row 2 follows a sparse
    # row 1 and starts a block; it is no header itself as "x" comes again below it.
    pieces = rows_of("Edge", {1: ["Title"], 2: note, 3: ["Area", "Loans", "Costs", "Staff"],
                              4: ["North", "x", 1.0, 2.0]})

    assert map_pieces(pieces, settings(header_min_fill_share=0.5)).sheet("Edge").headers == headers


def test_a_second_table_after_an_empty_row_has_its_own_header() -> None:
    pieces = rows_of("Two", {1: ["Area", "Loans", "Costs"], 2: ["North", 1.0, 2.0], 3: ["South", 3.0, 4.0],
                             5: ["Year", "Visits", "Staff"], 6: [2031.0, 5.0, 6.0]})

    assert map_pieces(pieces, COUNTING).sheet("Two").headers == (1, 5)


def test_a_row_that_repeats_the_row_above_is_no_header() -> None:
    # Row 3 repeats header 1 without an empty row above it, a header since the owner's decision B of 16.11.2026;
    # row 5 repeats row 3, the row above it, and stays data.
    pieces = rows_of("Rep", {1: ["Area", 2031.0, 2032.0], 2: ["North", 1.0, 2.0], 3: ["Area", 2031.0, 2032.0],
                             5: ["Area", 2031.0, 2032.0], 6: ["South", 3.0, 4.0]})

    assert map_pieces(pieces, COUNTING).sheet("Rep").headers == (1, 3)


def test_a_sparse_title_row_with_notes_over_a_wide_table_does_not_hide_its_header() -> None:
    # Decision A of 16.11.2026: a title row is a row under header_min_fill_share of the widest row of its block.
    values = [float(value) for value in range(39)]
    pieces = [sheet_row("Wide", 1, ("A", "Use by year"), ("D", "Note on method"), ("AC", "Per resident")),
              *rows_of("Wide", {2: ["Area", *[float(year) for year in range(2001, 2040)]], 3: ["North", *values],
                                4: ["South", *values]})]

    sheet = map_pieces(pieces, COUNTING).sheet("Wide")

    assert (sheet.headers, sheet.title) == ((2,), "Use by year Note on method Per resident")


def test_a_sparse_data_row_inside_a_block_does_not_start_one() -> None:
    pieces = rows_of("Mid", {1: ["Area", "Loans", "Costs", "Staff"], 2: ["North", 1.0, 2.0, 3.0], 3: ["See note 2"],
                             4: ["Year", "Visits", "Rooms", "Desks"], 5: ["South", 4.0, 5.0, 6.0]})

    assert map_pieces(pieces, COUNTING).sheet("Mid").headers == (1,)


def test_stacked_tables_by_region_without_empty_rows_each_get_their_header() -> None:
    # Decision B of 16.11.2026: a repeated header counts without an empty row above it.
    pieces = rows_of("Stack", {1: ["North", 2031.0, 2032.0], 2: ["Loans", 5.0, 6.0], 3: ["Costs", 7.0, 8.0],
                               4: ["South", 2031.0, 2032.0], 5: ["Loans", 1.0, 2.0], 6: ["Costs", 3.0, 4.0],
                               7: ["East", 2031.0, 2032.0], 8: ["Loans", 9.0, 9.5]})

    sheet = map_pieces(pieces, COUNTING).sheet("Stack")

    assert sheet.headers == (1, 4, 7)
    assert [(block.label, block.rows) for block in sheet.blocks()] == [("North", (2, 3)), ("South", (5, 6)),
                                                                       ("East", (8,))]


def test_a_title_row_of_one_cell_directly_above_a_header_does_not_hide_it() -> None:
    pieces = rows_of("Titled", {1: ["Visits by area"], 2: ["Area", "Loans", "Costs"], 3: ["North", 1.0, 2.0]})

    sheet = map_pieces(pieces, COUNTING).sheet("Titled")

    assert (sheet.headers, sheet.title) == ((2,), "Visits by area")


def test_a_header_word_far_below_in_another_block_does_not_make_the_header_data() -> None:
    pieces = rows_of("Far", {1: ["Area", "Status", "Owner"], 2: ["North", "Open", "Parks"],
                             3: ["South", "Done", "Works"], 20: ["Remark", "Status", 5.0]})

    assert map_pieces(pieces, COUNTING).sheet("Far").headers == (1,)


def test_a_header_whose_block_has_no_data_row_is_data() -> None:
    pieces = rows_of("Empty", {1: ["Area", "Loans", "Costs"], 3: ["Year", "Visits", "Staff"], 4: [2031.0, 5.0, 6.0]})

    assert map_pieces(pieces, COUNTING).sheet("Empty").headers == (3,)


def test_a_repeated_header_has_its_own_share() -> None:
    years = (("B", 2010.0), ("C", 2031.0), ("D", 2032.0))
    pieces = [sheet_row("R", 2, ("A", "Area"), *years, ("G", "Area")), sheet_row("R", 3, ("A", "Total"), ("B", 1.5)),
              sheet_row("R", 6, ("A", "Northfield"), *years, ("G", "Northfield")),
              sheet_row("R", 7, ("A", "Total"), ("B", 1.0))]

    assert map_pieces(pieces, settings(header_repeat_min_share=0.75)).sheet("R").headers == (2, 6)
    assert map_pieces(pieces, settings(header_repeat_min_share=0.8)).sheet("R").headers == (2,)


def test_a_second_sheet_with_the_same_cited_name_is_left_out_as_the_reader_does() -> None:
    pieces = [sheet_row("Data", 1, ("A", "first")), sheet_row("Data", 2, ("A", "second")),
              sheet_row("Other", 1, ("A", "other")), sheet_row("Data", 1, ("A", "again")),
              sheet_row("Twice", 5, ("A", "one")), sheet_row("Twice", 3, ("A", "two"))]

    book = map_pieces(pieces, COUNTING)

    assert book.names == ("Data", "Other", "Twice")
    assert book.sheet("Data").labels == {1: "first", 2: "second"}
    assert book.sheet("Twice").labels == {5: "one"} and book.sheet("Missing") is None


def test_a_sheet_whose_rows_are_cited_as_cells() -> None:
    pieces = [sheet_row("Data, 2032", 3, ("A", "x"), ("B", 1.0), locator=Cell("Data, 2032", "A3")),
              sheet_row("Data, 2032", 4, ("B", 2.0), locator=Cell("Data, 2032", "B4"))]

    sheet = map_pieces(pieces, COUNTING).sheet("Data, 2032")

    assert (sheet.citable, sorted(sheet.cells)) == (False, [3, 4])
    assert sheet.cells[4] == {"B": "2"}


def test_a_cell_of_several_lines_and_a_row_cut_in_parts_are_read_whole() -> None:
    pieces = [Piece(SheetRow("Data", 3), "A3: Line one\nline two\nB3: 5\nC3: Tot",
                    (("A3", "Line one\nline two"), ("B3", 5.0), ("C3", "Total"))),
              Piece(SheetRow("Data", 3), "al\nD3: 7", (), True)]

    sheet = map_pieces(pieces, COUNTING).sheet("Data")

    assert sheet.cells[3] == {"A": "Line one\nline two", "B": "5", "C": "Total", "D": "7"}


def test_pieces_that_are_no_rows_and_text_before_the_first_cell_are_left_out() -> None:
    from genai_skopje.locators import Line

    pieces = [Piece(Line(1), "not a sheet"), Piece(SheetRow("Data", 3), "stray\nB3: 5", (("B3", 5.0),))]

    book = map_pieces(pieces, COUNTING)

    assert book.names == ("Data",) and book.sheet("Data").cells == {3: {"B": "5"}}


def test_a_sheet_over_its_cell_limit_keeps_only_its_row_count() -> None:
    sheet = map_pieces(WATER, settings(sheet_max_cells=10)).sheet("Results")

    assert (sheet.rows, sheet.complete, sheet.cells, sheet.headers, sheet.labels) == (6, False, {}, (), {})
    assert sheet.blocks() == ()


# Review round 6, 16.11.2026: boundaries of the map found by mutants of every comparison and whole number.

@pytest.mark.parametrize("most, complete", [(4, True), (3, False)])
def test_a_sheet_of_exactly_its_cell_limit_is_kept(most: int, complete: bool) -> None:
    pieces = [sheet_row("Small", 1, ("A", "Area"), ("B", "Loans")), sheet_row("Small", 2, ("A", "North"), ("B", 1.0))]

    assert map_pieces(pieces, settings(sheet_max_cells=most)).sheet("Small").complete is complete


def test_a_row_number_seen_again_in_a_sheet_starts_a_later_sheet_of_that_name() -> None:
    pieces = [sheet_row("Same", 2, ("A", "first")), sheet_row("Same", 2, ("A", "again"))]

    assert map_pieces(pieces, COUNTING).sheet("Same").cells == {2: {"A": "first"}}


@pytest.mark.parametrize("text, limit, cut", [("abcd", 4, "abcd"), ("abcde", 4, "abc…")])
def test_a_text_is_cut_only_over_its_limit(text: str, limit: int, cut: str) -> None:
    assert cut_text(text, limit) == cut


def test_one_empty_row_ends_the_part_whose_widest_row_makes_a_row_sparse() -> None:
    # Rows 4-6 are a part of their own: row 4 (2 cells of a widest 3) is not sparse, so row 5 starts no block and is
    # data. Counted with the 6 cells of row 8, row 4 would be sparse and row 5 a text header.
    pieces = rows_of("Parts", {1: ["Area", "Loans", "Costs", "Visits", "Staff", "Units"],
                               2: ["N", 1.0, 2.0, 3.0, 4.0, 5.0], 4: ["Memo", "draft"], 5: ["Year", "Visits", "Staff"],
                               6: [2031.0, 5.0, 6.0], 8: ["S", 1.0, 2.0, 3.0, 4.0, 5.0]})

    assert map_pieces(pieces, COUNTING).sheet("Parts").headers == (1,)


def test_a_later_block_start_with_one_text_cell_is_no_text_header() -> None:
    pieces = rows_of("One", {1: ["Area", "Loans", "Costs"], 2: ["North", 1.0, 2.0], 4: ["South", "Visits"],
                             5: ["x", 3.0]})

    assert map_pieces(pieces, COUNTING).sheet("One").headers == (1,)


def test_a_long_row_label_is_cut() -> None:
    sheet = map_pieces(VISITS, settings(overview_label_max_chars=10)).sheet("T01a")

    assert sheet.labels[8] == "Season en…"


@pytest.mark.parametrize("text, parts", [("4,763 (stored 4762.815394)", ("4,763", "4762.815394")),
                                         ("12 (format not shown)", ("12", None)), ("[n]", ("[n]", None)),
                                         ("Line (one)\n(stored x)", ("Line (one)\n(stored x)", None))])
def test_a_cell_text_splits_into_shown_and_stored(text: str, parts: tuple) -> None:
    assert split_cell(text) == parts


def test_a_workbook_is_mapped_from_its_reader(tmp_path: Path) -> None:
    content = xlsx({"Cover": {1: ["About"]}, "Data": {1: ["Area", "2031", "2032"], 2: ["Total", 5.5, 6]}})
    data, sources = data_folder(tmp_path, {"SRC_w": ("book.xlsx", content)})

    book = read_workbook(data, sources["SRC_w"], READERS, None, COUNTING)

    assert book.names == ("Cover", "Data")
    assert book.sheet("Data").cells[2] == {"A": "Total", "B": "5.5", "C": "6"}


def test_a_repeated_header_is_found_against_any_earlier_header() -> None:
    # Review round 5, 16.11.2026: row 8 repeats the first header, row 11 the second one, neither the latest.
    pieces = rows_of("Kinds", {1: ["Region", 2031.0, 2032.0], 2: ["North", 1.0, 2.0], 3: ["South", 3.0, 4.0],
                               5: ["Item", "Loans", "Costs"], 6: ["Desk", 5.0, 6.0], 7: ["Lamp", 7.0, 8.0],
                               8: ["Region", 2031.0, 2032.0], 9: ["North", 9.0, 9.5], 10: ["South", 1.5, 2.5],
                               11: ["Item", "Loans", "Costs"], 12: ["Desk", 3.5, 4.5], 13: ["Lamp", 5.5, 6.5]})

    assert map_pieces(pieces, COUNTING).sheet("Kinds").headers == (1, 5, 8, 11)


@pytest.mark.parametrize("scan, headers", [(3, ()), (2, (1,))])
def test_the_scan_below_a_candidate_ends_exactly_at_its_limit(scan: int, headers: tuple) -> None:
    # "Status" comes again 3 rows below row 1: within a scan of 3 rows the row is data, within 2 it is a header.
    pieces = rows_of("Scan", {1: ["Area", "Status", "Owner"], 2: ["North", "Open", "Parks"],
                              3: ["South", "Done", "Works"], 4: ["East", "Status", "Desk"]})

    assert map_pieces(pieces, settings(header_scan_max_rows=scan)).sheet("Scan").headers == headers


def shared_unit(blocks: int) -> list[Piece]:
    """The review's construction (round 6, 16.11.2026): `blocks` text headers, each its own kind, all with "Unit" in
    column B and each over a data row, apart by empty rows; then twice as many rows with "Unit" in B."""
    rows: dict[int, list] = {}
    for number in range(blocks):
        rows[3 * number + 1] = [f"H{number}", "Unit", f"K{number}"]
        rows[3 * number + 2] = [f"x{number}", 1.0, 2.0]
    first = 3 * blocks + 1
    rows |= {first + number: [f"r{number}", "Unit", 3.0] for number in range(2 * blocks)}
    return rows_of("Units", rows)


def kind_steps(monkeypatch: pytest.MonkeyPatch, pieces: list[Piece]) -> int:
    """The kinds looked at by rule (c) while a sheet is mapped: the index entries of each (column, heading) of a row."""
    workbook = sys.modules["genai_skopje.packing.workbook"]
    steps = []

    class Counting(workbook._Kinds):
        def repeats(self, cells):
            steps.append(sum(len(self.index.get(pair, ())) for pair in cells))
            return super().repeats(cells)

    monkeypatch.setattr(workbook, "_Kinds", Counting)
    map_pieces(pieces, COUNTING)
    return sum(steps)


def test_rule_c_looks_at_a_bounded_number_of_kinds_per_row(monkeypatch: pytest.MonkeyPatch) -> None:
    # Doubling the sheet at most doubles the work, however many kinds share one (column, heading).
    small, large = kind_steps(monkeypatch, shared_unit(200)), kind_steps(monkeypatch, shared_unit(400))

    assert small > 0 and large <= 2.1 * small


def capped_kinds() -> list[Piece]:
    # Three text headers sharing (B, "Unit"), each over a data row; row 10, after an empty row, repeats 2 of the 4
    # headings of the third (C and D) and of no other, and is no text header (2 text cells of 4).
    return rows_of("Capped", {1: ["H0", "Unit", "K0", "L0", "M0"], 2: ["x", 1.0, 2.0, 3.0, 4.0],
                              4: ["H1", "Unit", "K1", "L1", "M1"], 5: ["x", 1.0, 2.0, 3.0, 4.0],
                              7: ["H2", "Unit", "K2", "L2", "M2"], 8: ["x", 1.0, 2.0, 3.0, 4.0],
                              10: ["z", 5.0, "K2", "L2", 6.0], 11: ["y", 7.0, 8.0, 9.0, 10.0]})


@pytest.mark.parametrize("most, headers", [(3, (1, 4, 7, 10)), (2, (1, 4, 7))])
def test_a_kind_is_remembered_while_each_heading_has_fewer_kinds_than_the_limit(most: int, headers: tuple) -> None:
    # Review round 6, 16.11.2026: at header_repeat_max_kinds 2, (B, "Unit") already has two kinds, so the third is
    # not remembered and row 10 is data.
    sheet = map_pieces(capped_kinds(), settings(header_repeat_max_kinds=most)).sheet("Capped")

    assert sheet.headers == headers


def test_the_kind_of_a_header_left_without_data_rows_is_not_remembered() -> None:
    # Review round 6, 16.11.2026: row 3 repeats header 1 and is followed at once by row 4, which does too, so row 3
    # has no data row and is data; its kind (… 7 | 8) must not make row 5 a header.
    pieces = rows_of("Late", {1: ["Region", 2031.0, 2032.0, 2033.0, 2034.0], 2: ["N", 1.0, 2.0, 3.0, 4.0],
                              3: ["Q", 2031.0, 2032.0, 7.0, 8.0], 4: ["P", 2031.0, 2032.0, 5.0, 5.0],
                              5: ["S", 5.0, 6.0, 7.0, 8.0], 6: ["T", 1.0, 1.0, 1.0, 1.0]})

    assert map_pieces(pieces, COUNTING).sheet("Late").headers == (1, 4)


def test_the_review_case_of_a_kind_without_data_rows() -> None:
    # The review's case of round 6. Row 4 is no header any more: the kind of row 3 counts only once row 3 has a data
    # row. Row 3 repeats 2 of the 4 headings of header 1 (header_repeat_min_share 0.5) and rows 4-6 are its data,
    # so by the approved rule (c) it is a header: (1, 3), not (1,) as the review expected.
    pieces = rows_of("Review", {1: ["Region", 2031.0, 2032.0, 2033.0, 2034.0], 2: ["N", 1.0, 2.0, 3.0, 4.0],
                                3: ["Q", 2031.0, 2032.0, 7.0, 8.0], 4: ["S", 5.0, 6.0, 7.0, 8.0],
                                5: ["T", 2031.0, 9.0, 9.0, 9.0], 6: ["U", 1.0, 1.0, 1.0, 1.0]})

    assert map_pieces(pieces, COUNTING).sheet("Review").headers == (1, 3)


# Header detection in linear time (review round 4, 16.11.2026). Each sheet is mapped in a child process with a
# generous bound of SPEED_BOUND_SECONDS, so a quadratic version fails instead of hanging the run.
SPEED_BOUND_SECONDS = 30
SPEED = r"""
import sys, time
from genai_skopje.locators import SheetRow
from genai_skopje.packing.config import load_packing_settings
from genai_skopje.packing.workbook import map_pieces
from genai_skopje.readers import Piece

def piece(row, values):
    letters = "ABCD"
    text = "\n".join(f"{letters[i]}{row}: {value}" for i, value in enumerate(values))
    fields = tuple((f"{letters[i]}{row}", value) for i, value in enumerate(values))
    return Piece(SheetRow("Big", row), text, fields)

kind = sys.argv[1]
if kind == "text":
    # Every row repeats the texts of the first: a long table, whose rows once all became repeated headers.
    rows = [piece(row, [f"Area {row % 50}", "Energy", "Electricity", "GWh"]) for row in range(1, 60001)]
elif kind == "notes":
    # A text table whose rows after a sparse note row each start a block.
    rows = [piece(1, ["No", "Item", "Owner", "Status"])]
    for row in range(2, 60001):
        rows.append(piece(row, [f"Note {row}"]) if row % 2 else
                    piece(row, [float(row), f"Item {row}", f"Owner {row % 7}", "Open"]))
elif kind == "stacked":
    rows = []
    for block in range(1000):
        first = 3 * block + 1
        rows += [piece(first, [f"Region {block}", 2031.0, 2032.0]), piece(first + 1, ["Loans", 1.0, 2.0]),
                 piece(first + 2, ["Costs", 3.0, 4.0])]
else:
    # Header rows only, each repeating the first. The kind of row 1 counts once a data row follows it (review round 6,
    # 16.11.2026), so row 2 is its data row; rows 3 on repeat it, have no data row, and are data under row 1.
    rows = [piece(row, [f"Region {row}", 2031.0, 2032.0]) for row in range(1, 3001)]
start = time.perf_counter()
sheet = map_pieces(rows, load_packing_settings()).sheet("Big")
print(len(sheet.headers), sheet.headers[:2], round(time.perf_counter() - start, 1))
"""


@pytest.mark.parametrize("kind, headers", [("text", "0 ()"), ("notes", "1 (1,)"), ("stacked", "1000 (1, 4)"),
                                           ("headers", "1 (1,)")])
def test_a_60000_row_text_table_and_3000_rows_of_stacked_tables_are_mapped_in_time(kind: str, headers: str) -> None:
    import os
    import subprocess
    import sys

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    done = subprocess.run([sys.executable, "-c", SPEED, kind], capture_output=True, text=True, env=env,
                          timeout=SPEED_BOUND_SECONDS)

    assert done.returncode == 0, done.stderr
    assert done.stdout.rsplit(" ", 1)[0] == headers
