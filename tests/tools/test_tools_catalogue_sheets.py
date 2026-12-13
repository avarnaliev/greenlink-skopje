"""Tests for single-block workbook catalogues, multi-column row labels, notes sheets, cell markers and
boundary limits (#683, 19.11.2026). Invented workbooks only."""

from pathlib import Path

import pytest

from cataloguefixtures import READERS, data_folder, make_ods, make_xlsx, settings
from genai_skopje.locators import SheetRow
from genai_skopje.readers import Piece
from genai_skopje.tools.catalogue import (WorkbookCatalogue, map_workbook_catalogue, read_workbook_catalogue,
                                          to_source_catalogue)
from genai_skopje.tools.contract import ColumnLabel, NoteEntry, RowLabel, SheetBlock, SheetCatalogue, SourceCatalogue


def test_multilingual_xlsx_and_ods_catalogues_keep_titles_labels_and_order(tmp_path: Path) -> None:
    xlsx_bytes = make_xlsx({
        "Empty": {},
        "Tulokset": {
            1: ["Energiankulutus (GWh)"],
            2: ["Kaukolämpö ja kulutus"],
            3: ["Sektori", "2023", "2024"],
            4: ["Sähkölämmitys", (1234.56, "#,##0"), 1300.0],
            5: ["Општина Центар", 42.0, 45.0],
            6: ["Yhteensä", 1276.56, 1345.0],
        },
        "Notes": {
            1: ["Notes table"],
            2: ["This worksheet contains one table."],
            3: ["Note number", "Note text"],
            4: [1, "First   long note\nacross lines"],
            5: [4, "Estimate based on local measurements and municipal census records for 2024."],
        },
    })
    ods_bytes = make_ods({
        "Results": {
            1: ["Municipal bus services"],
            2: ["Passengers (millions)"],
            3: ["Region", "2024", "2025"],
            4: ["Скопје", (2197.78, "2,198"), 2250],
            5: ["Total", 5000, 5100],
        },
        "Notes": {
            1: ["Белешки"],
            2: ["1", "Проценка за 2025 година."],
        },
    })
    data, sources = data_folder(tmp_path, {"SRC_x": ("energy.xlsx", xlsx_bytes), "SRC_o": ("buses.ods", ods_bytes)})
    cfg = settings(catalogue_note_chars=24)

    wb_x = read_workbook_catalogue(data, sources["SRC_x"], READERS, None, cfg)
    cat_x = to_source_catalogue("S1", sources["SRC_x"], wb_x)
    assert isinstance(cat_x, SourceCatalogue) and cat_x.kind == "workbook"
    assert [s.name for s in cat_x.sheets] == ["Empty", "Tulokset", "Notes"]
    assert cat_x.sheets[0] == SheetCatalogue("Empty", "", 0, (), complete=True, markers=())
    tulokset = cat_x.sheets[1]
    assert tulokset.title == "Energiankulutus (GWh) · Kaukolämpö ja kulutus"
    assert tulokset.rows == 6
    assert tulokset.blocks == (
        SheetBlock(
            header_rows=(3,),
            label="Sektori",
            columns=(ColumnLabel("A", ("Sektori",)), ColumnLabel("B", ("2023",), "GWh"),
                     ColumnLabel("C", ("2024",), "GWh")),
            rows=(RowLabel(4, "Sähkölämmitys"), RowLabel(5, "Општина Центар"), RowLabel(6, "Yhteensä")),
            unit="GWh",
        ),
    )
    assert cat_x.notes_sheet == "Notes"
    assert cat_x.notes == (NoteEntry(1, "First long note across …"), NoteEntry(4, "Estimate based on local…"))
    assert cat_x.sheets[2].blocks == ()

    wb_o = read_workbook_catalogue(data, sources["SRC_o"], READERS, None, cfg)
    cat_o = to_source_catalogue("S2", sources["SRC_o"], wb_o)
    assert [r.text for r in cat_o.sheets[0].blocks[0].rows] == ["Скопје", "Total"]
    assert cat_o.notes_sheet == "Notes" and cat_o.notes == (NoteEntry(1, "Проценка за 2025 година."),)


def test_multicolumn_row_labels_skip_markers_notes_and_booleans_and_respect_limit() -> None:
    # A..E are text descriptor columns, F is Notes (skipped), G is a numeric column -> prefix is A..E (5 cols).
    # Also tests row_label_max_columns boundary: limit=2 vs limit=3 on a sheet with 4 text columns.
    wb = make_xlsx({
        "Authorities": {
            1: ["LA Code", "Region", "Authority", "Status", "Metric", "Notes", "2024", "Yes/No"],
            2: ["E01", "North", "Council A", "Active", "Journeys", "[z]", 100, "Yes"],
            3: ["[z]", "All", "England", "Active", "Journeys", "[r] [note 2]", 500, "No"],
            4: ["[x]", "[z]", None, None, None, None, 0, "Yes"],
        },
        "WideKeys": {
            1: ["K1", "K2", "K3", "K4", "Value"],
            2: ["a", "b", "c", "d", 99],
        },
    })
    from genai_skopje.readers.xlsx import XLSX
    from genai_skopje.readers import Input

    pieces = list(XLSX.read(Input.from_bytes(wb, "book.xlsx"), READERS))
    cat = map_workbook_catalogue(pieces, settings(row_label_max_columns=5))
    auth_rows = cat.sheets[0].blocks[0].rows
    assert [r.text for r in auth_rows] == ["Council A", "England", "[x]"]
    assert [r.text for r in cat.sheets[1].blocks[0].rows] == ["d"]

    # Boundary on row_label_max_columns: 2 stops after K2, 3 stops after K3.
    wide_only = make_xlsx({"WideKeys": {1: ["K1", "K2", "K3", "K4", "Value"], 2: ["a", "b", "c", "d", 99]}})
    wide_pieces = list(XLSX.read(Input.from_bytes(wide_only, "w.xlsx"), READERS))
    assert map_workbook_catalogue(wide_pieces, settings(row_label_max_columns=2)).sheets[0].blocks[0].rows == (
        RowLabel(2, "b"),)
    assert map_workbook_catalogue(wide_pieces, settings(row_label_max_columns=3)).sheets[0].blocks[0].rows == (
        RowLabel(2, "c"),)

    # Most distinct values across prefix wins over rightmost repeated category column.
    cat_distinct = make_xlsx({
        "Towns": {
            1: ["Town", "Kind", "2024"],
            2: ["Leeds", "City", 10],
            3: ["York", "City", 20],
            4: ["Bath", "City", 30],
        },
    })
    distinct_pieces = list(XLSX.read(Input.from_bytes(cat_distinct, "towns.xlsx"), READERS))
    assert [r.text for r in map_workbook_catalogue(distinct_pieces, settings()).sheets[0].blocks[0].rows] == [
        "Leeds", "York", "Bath"]

    # Boolean column must not be absorbed into row labels even if stored as text "Yes"/"No".
    bool_wb = make_xlsx({"Choices": {1: ["Item", "Offered", "Count"], 2: ["Pass", "Yes", 12], 3: ["Card", "No", 5]}})
    bool_pieces = list(XLSX.read(Input.from_bytes(bool_wb, "b.xlsx"), READERS))
    assert map_workbook_catalogue(bool_pieces, settings()).sheets[0].blocks[0].rows == (
        RowLabel(2, "Pass"), RowLabel(3, "Card"))


def test_two_column_data_table_and_empty_notes_sheets() -> None:
    from genai_skopje.readers.xlsx import XLSX
    from genai_skopje.readers import Input

    # 1) A 2-column table with non-note headers "Code" | "City" must NOT be mistaken for a notes sheet;
    #    nor may a 1-cell sparse title row above a 2-column table become the header.
    data_book = make_xlsx({
        "Codes": {1: ["Postal directory"], 2: ["Code", "City"], 3: [1000, "Skopje"], 4: [7000, "Bitola"]},
        "Белешки": {1: ["Табела со белешки"], 2: ["Број", "Текст"]},
    })
    cat = map_workbook_catalogue(list(XLSX.read(Input.from_bytes(data_book, "c.xlsx"), READERS)), settings())
    assert cat.notes_sheet == "Белешки" and cat.notes == ()
    assert cat.sheets[0].title == "Postal directory"
    assert cat.sheets[0].blocks == (
        SheetBlock((2,), "Code", (ColumnLabel("A", ("Code",)), ColumnLabel("B", ("City",))),
                   (RowLabel(3, "1000"), RowLabel(4, "7000"))),
    )


def test_markers_collected_in_first_seen_order_and_capped() -> None:
    from genai_skopje.readers.xlsx import XLSX
    from genai_skopje.readers import Input

    book = make_xlsx({
        "Data": {
            1: ["Note shorthand: [u] is shown in the title only."],
            2: ["Area", "2021", "2022", "2023"],
            3: ["North", 10, "[z]", "[x]"],
            4: ["South", "..", "[c]", "[r] [note 5]"],
            5: ["East", "#DIV/0!", 20, "[z]"],
        }
    })
    pieces = list(XLSX.read(Input.from_bytes(book, "m.xlsx"), READERS))
    assert map_workbook_catalogue(pieces, settings(catalogue_max_markers=10)).sheets[0].markers == (
        "[z]", "[x]", "..", "[c]", "[r]", "#DIV/0!")
    assert map_workbook_catalogue(pieces, settings(catalogue_max_markers=3)).sheets[0].markers == ("[z]", "[x]", "..")


def test_boundaries_for_sheet_cells_sheets_block_rows_and_text_cuts() -> None:
    # 1. sheet_max_cells exact boundary (6 cells -> complete=True, 7 cells -> complete=False)
    pieces = [
        Piece(SheetRow("S", 1), "A1: Item\nB1: 2024", (("A1", "Item"), ("B1", 2024.0))),
        Piece(SheetRow("S", 2), "A2: One\nB2: 10", (("A2", "One"), ("B2", 10.0))),
        Piece(SheetRow("S", 3), "A3: Two\nB3: 20", (("A3", "Two"), ("B3", 20.0))),
    ]
    at_limit = map_workbook_catalogue(pieces, settings(sheet_max_cells=6))
    over_limit = map_workbook_catalogue(pieces, settings(sheet_max_cells=5))
    assert at_limit.sheets[0].complete is True and len(at_limit.sheets[0].blocks) == 1
    assert over_limit.sheets[0] == SheetCatalogue("S", "", 3, (), complete=False, markers=())

    # 2. catalogue_max_sheets exact boundary & preserving notes_sheet when cut
    multi = [
        Piece(SheetRow("S1", 1), "A1: K\nB1: V", (("A1", "K"), ("B1", "V"))),
        Piece(SheetRow("S1", 2), "A2: r\nB2: 1", (("A2", "r"), ("B2", 1.0))),
        Piece(SheetRow("S2", 1), "A1: K\nB1: V", (("A1", "K"), ("B1", "V"))),
        Piece(SheetRow("S2", 2), "A2: r\nB2: 2", (("A2", "r"), ("B2", 2.0))),
        Piece(SheetRow("Notes", 1), "A1: 1\nB1: Explanation", (("A1", 1.0), ("B1", "Explanation"))),
    ]
    exact_sheets = map_workbook_catalogue(multi, settings(catalogue_max_sheets=3))
    assert exact_sheets.cut == 0 and len(exact_sheets.sheets) == 3
    cut_keep_notes = map_workbook_catalogue(multi, settings(catalogue_max_sheets=2))
    assert [s.name for s in cut_keep_notes.sheets] == ["S1", "Notes"]
    assert cut_keep_notes.cut == 1 and cut_keep_notes.notes_sheet == "Notes"
    cut_one = map_workbook_catalogue(multi, settings(catalogue_max_sheets=1))
    assert [s.name for s in cut_one.sheets] == ["S1"] and cut_one.cut == 2 and cut_one.notes_sheet is None
    assert cut_one.notes == ()

    # 3. catalogue_max_block_rows exact boundary (4 -> cut=0, 3 -> cut=1 keeping head + tail)
    block_pieces = [Piece(SheetRow("D", 1), "A1: Name\nB1: Val", (("A1", "Name"), ("B1", "Val")))] + [
        Piece(SheetRow("D", r), f"A{r}: R{r}\nB{r}: {r}", ((f"A{r}", f"R{r}"), (f"B{r}", float(r))))
        for r in range(2, 6)
    ]
    fit_rows = map_workbook_catalogue(block_pieces, settings(catalogue_max_block_rows=4)).sheets[0].blocks[0]
    cut_rows = map_workbook_catalogue(block_pieces, settings(catalogue_max_block_rows=3)).sheets[0].blocks[0]
    assert fit_rows.rows_cut == 0 and [r.row for r in fit_rows.rows] == [2, 3, 4, 5]
    assert cut_rows.rows_cut == 1 and [r.row for r in cut_rows.rows] == [2, 3, 5]

    # 4. catalogue_title_max_chars and catalogue_label_max_chars boundaries (L vs L+1)
    text_pieces = [
        Piece(SheetRow("T", 1), "A1: " + "T" * 10, (("A1", "T" * 10),)),
        Piece(SheetRow("T", 2), "A2: " + "H" * 10 + "\nB2: 2024", (("A2", "H" * 10), ("B2", 2024.0))),
        Piece(SheetRow("T", 3), "A3: " + "R" * 11 + "\nB3: 1", (("A3", "R" * 11), ("B3", 1.0))),
    ]
    cat_t = map_workbook_catalogue(text_pieces, settings(catalogue_title_max_chars=10, catalogue_label_max_chars=10))
    assert cat_t.sheets[0].title == "T" * 10
    assert cat_t.sheets[0].blocks[0].label == "H" * 10
    assert cat_t.sheets[0].blocks[0].rows == (RowLabel(3, "R" * 9 + "…"),)
    cat_t_cut = map_workbook_catalogue(text_pieces, settings(catalogue_title_max_chars=9))
    assert cat_t_cut.sheets[0].title == "T" * 8 + "…"


def test_header_fill_share_and_scan_max_rows_boundaries() -> None:
    # header_min_fill_share=0.6 on a 5-col table: 3 cells is >= 0.6*5 (header), 2 cells is < 0.6*5 (sparse).
    # Also header_scan_max_rows=3: a repeated text in row 4 (distance 3) kills candidate at row 1,
    # while in row 5 (distance 4) row 1 remains a header.
    fill_pieces = [
        Piece(SheetRow("S", 1), "A1: Part A\nB1: Part B", (("A1", "Part A"), ("B1", "Part B"))),
        Piece(SheetRow("S", 2), "A2: Col A\nB2: Col B\nC2: Col C",
              (("A2", "Col A"), ("B2", "Col B"), ("C2", "Col C"))),
        Piece(SheetRow("S", 3), "A3: R1\nB3: 1\nC3: 2\nD3: 3\nE3: 4",
              (("A3", "R1"), ("B3", 1.0), ("C3", 2.0), ("D3", 3.0), ("E3", 4.0))),
    ]
    cat_fill = map_workbook_catalogue(fill_pieces, settings(header_min_fill_share=0.6))
    assert cat_fill.sheets[0].title == "Part A Part B"
    assert cat_fill.sheets[0].blocks[0].header_rows == (2,)

    scan_same = [
        Piece(SheetRow("S", 1), "A1: Item\nB1: North", (("A1", "Item"), ("B1", "North"))),
        Piece(SheetRow("S", 2), "A2: x\nB2: South", (("A2", "x"), ("B2", "South"))),
        Piece(SheetRow("S", 3), "A3: y\nB3: West", (("A3", "y"), ("B3", "West"))),
        Piece(SheetRow("S", 4), "A4: z\nB4: North", (("A4", "z"), ("B4", "North"))),
    ]
    assert map_workbook_catalogue(scan_same, settings(header_scan_max_rows=3)).sheets[0].blocks[0].header_rows == ()
    assert map_workbook_catalogue(scan_same, settings(header_scan_max_rows=2)).sheets[0].blocks[0].header_rows == (1,)


def test_duplicate_cited_sheet_names_keep_first_and_sheet_names_preserve_empty_sheets() -> None:
    pieces = [
        Piece(SheetRow("Data", 1), "A1: K\nB1: V", (("A1", "K"), ("B1", "V"))),
        Piece(SheetRow("Data", 2), "A2: First\nB2: 1", (("A2", "First"), ("B2", 1.0))),
        Piece(SheetRow("Other", 1), "A1: K\nB1: V", (("A1", "K"), ("B1", "V"))),
        Piece(SheetRow("Data", 1), "A1: K\nB1: V", (("A1", "K"), ("B1", "V"))),
        Piece(SheetRow("Data", 2), "A2: Duplicate\nB2: 2", (("A2", "Duplicate"), ("B2", 2.0))),
    ]
    cat = map_workbook_catalogue(pieces, settings(), sheet_names=("Intro", "Data", "Other", "Data"))
    assert [s.name for s in cat.sheets] == ["Intro", "Data", "Other"]
    assert cat.sheets[1].blocks[0].rows == (RowLabel(2, "First"),)


def test_edge_cases_for_notes_headers_markers_and_empty_books(tmp_path: Path) -> None:
    from genai_skopje.dataset import Source
    from genai_skopje.readers import Input
    from genai_skopje.tools.catalogue import workbook_sheet_names

    # Non-workbook sheet names and 0-sheet SourceCatalogue fallback.
    assert workbook_sheet_names(Input.from_bytes(b"col1,col2\n1,2\n", "t.csv"), READERS) == ()
    dummy = Source("SRC_1", "sources/SRC_1__book.xlsx", "Train", "book.xlsx", "City", "CC BY 4.0", 4, "0" * 64)
    assert to_source_catalogue("S1", dummy, WorkbookCatalogue(())).kind == "text"

    # Second notes sheet is treated as regular sheet; numeric-B or duplicate note numbers are not notes sheets.
    book = make_xlsx({
        "NumericB": {1: ["Notes"], 2: [1, 100], 3: [2, 200]},
        "DupNotes": {1: ["Notes"], 2: [1, "First"], 3: [1, "Duplicate"]},
        "Sheet1": {1: [1, "Inline note starts at row 1"], 2: [2, "Second inline note"], 3: ["Note", "End"]},
        "Notes": {1: ["Notes"], 2: [1, "Only the first notes sheet counts"]},
        "Split": {
            1: ["Area", "Tag", "M1", "M2"],
            2: ["North", "[z]", "[a]", "[b]"],
            # Row 3 blank gap, row 4 repeats new text headers across columns.
            4: ["Sector", "M1", "M2", "M3"],
            5: ["Housing", 10, 20, 30],
        },
        "EmptyCols": {
            1: ["A", "OnlyHeader", "Values"],
            2: ["R1", None, 5],
            3: [None, None, 6],
        },
        "Headerless": {
            1: ["North", "Energy", 10],
            2: ["South", "Energy", 20],
        },
    })
    data, sources = data_folder(tmp_path, {"SRC_1": ("edge.xlsx", book)})
    cat = read_workbook_catalogue(data, sources["SRC_1"], READERS, None,
                                  settings(catalogue_max_markers=1, catalogue_max_sheets=5))
    assert cat.notes_sheet == "Sheet1"
    assert cat.notes == (NoteEntry(1, "Inline note starts at row 1"), NoteEntry(2, "Second inline note"))
    assert cat.cut == 2
    # Over sheet_max_cells with extra rows after limit still counts rows and skips further cells.
    over_pieces = [
        Piece(SheetRow("S", r), f"A{r}: R{r}\nB{r}: {r}", ((f"A{r}", f"R{r}"), (f"B{r}", float(r))))
        for r in range(1, 5)
    ]
    over = map_workbook_catalogue(over_pieces, settings(sheet_max_cells=5))
    assert over.sheets[0] == SheetCatalogue("S", "", 4, (), complete=False, markers=())

    # Gap inside header_scan_max_rows stops _data_below scan, so row 1 stays header.
    gap_pieces = [
        Piece(SheetRow("G", 1), "A1: Item\nB1: North", (("A1", "Item"), ("B1", "North"))),
        Piece(SheetRow("G", 2), "A2: x\nB2: 1", (("A2", "x"), ("B2", 1.0))),
        Piece(SheetRow("G", 4), "A4: z\nB4: North", (("A4", "z"), ("B4", "North"))),
    ]
    gap_cat = map_workbook_catalogue(gap_pieces, settings(header_scan_max_rows=5))
    assert gap_cat.sheets[0].blocks[0].header_rows == (1,)

    # Text header, marker-only column, empty header-only column, and headerless multi-column sheet.
    split_and_empty = map_workbook_catalogue(
        [
            Piece(SheetRow("Split", 1), "A1: Area\nB1: Tag\nC1: M1\nD1: M2",
                  (("A1", "Area"), ("B1", "Tag"), ("C1", "M1"), ("D1", "M2"))),
            Piece(SheetRow("Split", 2), "A2: North\nB2: [z]\nC2: [a]\nD2: [b]",
                  (("A2", "North"), ("B2", "[z]"), ("C2", "[a]"), ("D2", "[b]"))),
            Piece(SheetRow("Split", 4), "A4: Sector\nB4: M1\nC4: M2\nD4: M3",
                  (("A4", "Sector"), ("B4", "M1"), ("C4", "M2"), ("D4", "M3"))),
            Piece(SheetRow("Split", 5), "A5: Housing\nB5: 10\nC5: 20\nD5: 30",
                  (("A5", "Housing"), ("B5", 10.0), ("C5", 20.0), ("D5", 30.0))),
            Piece(SheetRow("EmptyCols", 1), "A1: A\nB1: OnlyHeader\nC1: Values",
                  (("A1", "A"), ("B1", "OnlyHeader"), ("C1", "Values"))),
            Piece(SheetRow("EmptyCols", 2), "A2: R1\nC2: 5", (("A2", "R1"), ("C2", 5.0))),
            Piece(SheetRow("EmptyCols", 3), "C3: 6", (("C3", 6.0),)),
            Piece(SheetRow("Headerless", 1), "A1: North\nB1: Energy\nC1: 10",
                  (("A1", "North"), ("B1", "Energy"), ("C1", 10.0))),
            Piece(SheetRow("Headerless", 2), "A2: South\nB2: Energy\nC2: 20",
                  (("A2", "South"), ("B2", "Energy"), ("C2", 20.0))),
            Piece(SheetRow("Notes", 1), "A1: 1\nB1: Kept inside limit", (("A1", 1.0), ("B1", "Kept inside limit"))),
            Piece(SheetRow("Tail", 1), "A1: K\nB1: V", (("A1", "K"), ("B1", "V"))),
            Piece(SheetRow("Tail", 2), "A2: X\nB2: 1", (("A2", "X"), ("B2", 1.0))),
        ],
        settings(catalogue_max_markers=1, catalogue_max_sheets=4),
    )
    assert split_and_empty.sheets[0].markers == ("[z]",)
    assert len(split_and_empty.sheets[0].blocks) == 2
    assert split_and_empty.sheets[1].blocks[0].rows == (RowLabel(2, "R1"),)
    assert split_and_empty.sheets[2].blocks[0].header_rows == ()
    assert split_and_empty.cut == 1 and split_and_empty.notes_sheet == "Notes"


def test_catalogue_max_sheets_block_rows_and_text_share_exact_boundaries() -> None:
    # Exact boundaries for catalogue_max_sheets (3 vs 2) and catalogue_max_block_rows (4 vs 3).
    three_sheet_pieces = [
        Piece(SheetRow("S1", 1), "A1: Item\nB1: Value", (("A1", "Item"), ("B1", "Value"))),
        Piece(SheetRow("S1", 2), "A2: R1\nB2: 1", (("A2", "R1"), ("B2", 1.0))),
        Piece(SheetRow("S1", 3), "A3: R2\nB3: 2", (("A3", "R2"), ("B3", 2.0))),
        Piece(SheetRow("S1", 4), "A4: R3\nB4: 3", (("A4", "R3"), ("B4", 3.0))),
        Piece(SheetRow("S1", 5), "A5: R4\nB5: 4", (("A5", "R4"), ("B5", 4.0))),
        Piece(SheetRow("S2", 1), "A1: K\nB1: V", (("A1", "K"), ("B1", "V"))),
        Piece(SheetRow("S2", 2), "A2: X\nB2: 9", (("A2", "X"), ("B2", 9.0))),
        Piece(SheetRow("S3", 1), "A1: K\nB1: V", (("A1", "K"), ("B1", "V"))),
        Piece(SheetRow("S3", 2), "A2: Y\nB2: 8", (("A2", "Y"), ("B2", 8.0))),
    ]
    exact_sheets = map_workbook_catalogue(three_sheet_pieces, settings(catalogue_max_sheets=3))
    assert len(exact_sheets.sheets) == 3 and exact_sheets.cut == 0
    over_sheets = map_workbook_catalogue(three_sheet_pieces, settings(catalogue_max_sheets=2))
    assert len(over_sheets.sheets) == 2 and over_sheets.cut == 1

    exact_rows = map_workbook_catalogue(three_sheet_pieces, settings(catalogue_max_block_rows=4))
    assert len(exact_rows.sheets[0].blocks[0].rows) == 4 and exact_rows.sheets[0].blocks[0].rows_cut == 0
    over_rows = map_workbook_catalogue(three_sheet_pieces, settings(catalogue_max_block_rows=3))
    assert len(over_rows.sheets[0].blocks[0].rows) == 3 and over_rows.sheets[0].blocks[0].rows_cut == 1

    # Exact boundary on header_min_text_share: 4 columns outside A with 3 text headings (3/4 = 0.75).
    text_share_pieces = [
        Piece(SheetRow("T", 1), "A1: Area\nB1: M1\nC1: M2\nD1: M3\nE1: M4",
              (("A1", "Area"), ("B1", "M1"), ("C1", "M2"), ("D1", "M3"), ("E1", "M4"))),
        Piece(SheetRow("T", 2), "A2: North\nB2: 1\nC2: 2\nD2: 3\nE2: 4",
              (("A2", "North"), ("B2", 1.0), ("C2", 2.0), ("D2", 3.0), ("E2", 4.0))),
        Piece(SheetRow("T", 4), "A4: Sector\nB4: X1\nC4: X2\nD4: X3\nE4: 2024",
              (("A4", "Sector"), ("B4", "X1"), ("C4", "X2"), ("D4", "X3"), ("E4", 2024.0))),
        Piece(SheetRow("T", 5), "A5: Buses\nB5: 5\nC5: 6\nD5: 7\nE5: 8",
              (("A5", "Buses"), ("B5", 5.0), ("C5", 6.0), ("D5", 7.0), ("E5", 8.0))),
    ]
    assert len(map_workbook_catalogue(text_share_pieces, settings(header_min_text_share=0.75)).sheets[0].blocks) == 2
    assert len(map_workbook_catalogue(text_share_pieces, settings(header_min_text_share=0.76)).sheets[0].blocks) == 1


def test_notes_sheet_handles_blank_rows_ons_markers_extra_columns_and_sequence_principle(tmp_path: Path) -> None:
    # 3a: blank rows before title, between title and header, and before/within note rows; plus empty notes with gap.
    blank_gap = make_xlsx({
        "Data": {1: ["Item", "2024"], 2: ["Bus", 10]},
        "Notes": {
            2: ["Notes"],
            4: ["Note number", "Note text"],
            6: [1, "First note after blank rows"],
            8: [2, "Second note after internal blank row"],
        },
    })
    # 3b & 3c: ONS "[note N]" numbering and 3rd column "Link" (plus empty notes sheet with blank row).
    ons_and_link = make_xlsx({
        "Data": {1: ["Item", "2024"], 2: ["Rail", 20]},
        "Notes": {
            1: ["Methodology notes"],
            3: ["Note number", "Note text", "Link"],
            4: ["[note 1]", "Revised census series", "https://example.org/n1"],
            5: ["[Note 2]", "Provisional figures", "https://example.org/n2"],
            6: ["Note 3", "Rounded to nearest ten", "https://example.org/n3"],
        },
    })
    empty_gap = make_xlsx({
        "Data": {1: ["Item", "2024"], 2: ["Tram", 5]},
        "Notes": {1: ["Notes"], 3: ["Number", "Description"]},
    })
    # 3c negative: 3 columns with extra data or 3 text cols without a note keyword stay data sheets.
    # 3d: unnamed sheet requires 1..N consecutive.
    sequence_checks = make_xlsx({
        "BadNumericC": {1: ["Notes"], 2: [1, "Skopje", 100], 3: [2, "Bitola", 200]},
        "UnnamedThreeColText": {1: [1, "First text", "Second text"], 2: [2, "Third text", "Fourth text"]},
        "StartsAtTwo": {1: [2, "Starts at two"], 2: [3, "Three"]},
        "HasGap": {1: [1, "One"], 2: [3, "Three"]},
        "OutOfOrder": {1: [2, "Two"], 2: [1, "One"]},
        "Consecutive": {1: [1, "First consecutive"], 2: [2, "Second consecutive"]},
    })
    data, sources = data_folder(tmp_path, {
        "SRC_gap": ("gap.xlsx", blank_gap),
        "SRC_ons": ("ons.xlsx", ons_and_link),
        "SRC_emp": ("empty_notes.xlsx", empty_gap),
        "SRC_seq": ("seq.xlsx", sequence_checks),
    })

    cat_gap = read_workbook_catalogue(data, sources["SRC_gap"], READERS, None, settings())
    assert cat_gap.notes_sheet == "Notes"
    assert cat_gap.sheets[1].title == "Notes"
    assert cat_gap.notes == (NoteEntry(1, "First note after blank rows"),
                             NoteEntry(2, "Second note after internal blank row"))

    cat_ons = read_workbook_catalogue(data, sources["SRC_ons"], READERS, None, settings())
    assert cat_ons.notes_sheet == "Notes"
    assert cat_ons.notes == (NoteEntry(1, "Revised census series"), NoteEntry(2, "Provisional figures"),
                             NoteEntry(3, "Rounded to nearest ten"))

    cat_emp = read_workbook_catalogue(data, sources["SRC_emp"], READERS, None, settings())
    assert cat_emp.notes_sheet == "Notes" and cat_emp.notes == ()

    cat_seq = read_workbook_catalogue(data, sources["SRC_seq"], READERS, None, settings())
    seq_by_name = {s.name: s for s in cat_seq.sheets}
    assert cat_seq.notes_sheet == "Consecutive"
    assert cat_seq.notes == (NoteEntry(1, "First consecutive"), NoteEntry(2, "Second consecutive"))
    for rejected in ("BadNumericC", "UnnamedThreeColText", "StartsAtTwo", "HasGap", "OutOfOrder"):
        assert len(seq_by_name[rejected].blocks) == 1

    named_non_seq = make_xlsx({"Notes": {1: ["Notes"], 2: [1, "One"], 3: [4, "Four"]}})
    data2, sources2 = data_folder(tmp_path / "named", {"SRC_n": ("n.xlsx", named_non_seq)})
    cat_named = read_workbook_catalogue(data2, sources2["SRC_n"], READERS, None, settings())
    assert cat_named.notes_sheet == "Notes" and cat_named.notes == (NoteEntry(1, "One"), NoteEntry(4, "Four"))


def test_general_rules_header_min_columns_and_merge_limits_and_speed(tmp_path: Path) -> None:
    import time
    from genai_skopje.readers import Input
    from genai_skopje.readers.xlsx import XLSX
    from genai_skopje.tools.catalogue import extract_unit

    # Item 8: "no response" is not hardcoded boolean; "revised"/"huom" are not hardcoded non-label headings.
    book = make_xlsx({
        "Survey": {
            1: ["Group", "Reply", "2024"],
            2: ["A1", "No response", 10],
            3: ["A2", "Partial", 20],
        },
        "RevisedCol": {
            1: ["Group", "Revised", "2024"],
            2: ["A1", "Initial", 10],
            3: ["A2", "Updated", 20],
        },
        "Finnish": {
            1: ["Code", "Huom", "2024"],
            2: ["K1", "Huomautus", 50],
            3: ["K2", "Selite", 60],
        },
        "Wide": {
            1: ["Prefix", "Note"],
            2: ["North", 10, 20, 30, 40],
            3: ["South", 50, 60, 70, 80],
        },
    })
    pieces = list(XLSX.read(Input.from_bytes(book, "gen.xlsx"), READERS))
    cat2 = map_workbook_catalogue(pieces, settings(header_min_fill_share=0.3, header_min_columns=2))
    assert cat2.sheets[0].blocks[0].rows == (RowLabel(2, "No response"), RowLabel(3, "Partial"))
    assert cat2.sheets[1].blocks[0].rows == (RowLabel(2, "Initial"), RowLabel(3, "Updated"))
    assert cat2.sheets[2].blocks[0].rows == (RowLabel(2, "Huomautus"), RowLabel(3, "Selite"))
    assert cat2.sheets[3].blocks[0].header_rows == (1,)
    cat3 = map_workbook_catalogue(pieces, settings(header_min_fill_share=0.3, header_min_columns=3))
    assert cat3.sheets[3].blocks[0].header_rows == (2,)
    assert extract_unit("Cost (pence)") == ""

    # Item 9a: sheet_max_merges boundary in xlsx and ods, plus fast sparse merge expansion (2,000 merges).
    merged_xlsx = make_xlsx(
        {
            "M": {
                1: ["Area", "2021", None, "2022", None],
                2: [None, "X", "Y", "X", "Y"],
                3: ["North", 1, 2, 3, 4],
            }
        },
        merges={"M": ["B1:C1", "D1:E1"]},
    )
    merged_ods = make_ods(
        {
            "M": {
                1: ["Area", "2021", None, "2022", None],
                2: [None, "X", "Y", "X", "Y"],
                3: ["North", 1, 2, 3, 4],
            }
        },
        spans={"M": {(1, 2): (2, 1), (1, 4): (2, 1)}},
    )
    data, sources = data_folder(tmp_path, {"SRC_x": ("m.xlsx", merged_xlsx), "SRC_o": ("m.ods", merged_ods)})
    for sid in ("SRC_x", "SRC_o"):
        ok = read_workbook_catalogue(data, sources[sid], READERS, None, settings(sheet_max_merges=2))
        over = read_workbook_catalogue(data, sources[sid], READERS, None, settings(sheet_max_merges=1))
        assert ok.sheets[0].complete is True and len(ok.sheets[0].blocks) == 1
        assert over.sheets[0] == SheetCatalogue("M", "", 3, (), complete=False, markers=())

    # Sparse merges across large row numbers must expand only existing rows (2,000 merges in < 0.5s).
    sparse_pieces = [
        Piece(SheetRow("Fast", 1), "A1: Item\nB1: 2024", (("A1", "Item"), ("B1", 2024.0))),
        Piece(SheetRow("Fast", 2), "A2: North\nB2: 10", (("A2", "North"), ("B2", 10.0))),
        Piece(SheetRow("Fast", 50000), "A50000: South\nB50000: 20", (("A50000", "South"), ("B50000", 20.0))),
    ]
    many_merges = {"Fast": [(r, 1, r + 50, 2) for r in range(3, 2003)]}
    start = time.perf_counter()
    fast_cat = map_workbook_catalogue(sparse_pieces, settings(sheet_max_merges=2000), merges=many_merges)
    assert time.perf_counter() - start < 0.5
    assert fast_cat.sheets[0].complete is True
    assert map_workbook_catalogue(sparse_pieces, settings(sheet_max_merges=1999), merges=many_merges).sheets[0] == (
        SheetCatalogue("Fast", "", 3, (), complete=False, markers=())
    )


def test_duplicate_row_labels_in_block_join_all_prefix_columns_with_pipe(tmp_path: Path) -> None:
    book = make_xlsx({
        "YearAndService": {
            1: ["Year", "Service", "Distance"],
            2: ["2019", "Commercial", 433],
            3: ["2020", "Commercial", 350],
            4: ["2025", "Commercial", 281],
            5: ["2019", "Local authority support", 80],
            6: ["2025", "Local authority support", 53],
            7: ["2026", "Special", 12],
        },
        "CodeAndAuthority": {
            1: ["Code", "Authority", "Journeys"],
            2: ["E06000063", "Cumberland Council", 100],
            3: ["E06000064", "Cumberland Council", 200],
            4: ["E06000014", "York", 300],
            5: ["E06000014", "Leeds", 400],
        },
        "FiveColPrefix": {
            1: ["Code", "Region", "Authority", "Status", "Measure", "Value"],
            2: ["E01", "North West", "Cumberland Council", "Active", "Total journeys", 10],
            3: ["E01", "North West", "Cumberland Council", "Active", "Average per pass", 20],
            4: ["E01", "North West", "Cumberland Council", None, "Total journeys", 30],
            5: ["E02", "South East", "West Sussex", "Active", "Total journeys", 40],
            6: ["E03", "Yorkshire", "York", "Active", "Total journeys", 50],
            7: ["E04", "Yorkshire", "Leeds", "Active", "Average per pass", 60],
        },
        "SinglePrefixDup": {
            1: ["Category", "Value"],
            2: ["Total", 10],
            3: ["Total", 20],
        },
    })
    data, sources = data_folder(tmp_path, {"SRC_dup": ("dup_rows.xlsx", book)})
    cat = read_workbook_catalogue(data, sources["SRC_dup"], READERS, None, settings())
    by_name = {s.name: s for s in cat.sheets}

    assert by_name["YearAndService"].blocks[0].rows == (
        RowLabel(2, "2019 | Commercial"),
        RowLabel(3, "2020"),
        RowLabel(4, "2025 | Commercial"),
        RowLabel(5, "2019 | Local authority support"),
        RowLabel(6, "2025 | Local authority support"),
        RowLabel(7, "2026"),
    )
    assert by_name["CodeAndAuthority"].blocks[0].rows == (
        RowLabel(2, "E06000063 | Cumberland Council"),
        RowLabel(3, "E06000064 | Cumberland Council"),
        RowLabel(4, "York"),
        RowLabel(5, "Leeds"),
    )
    assert by_name["FiveColPrefix"].blocks[0].rows == (
        RowLabel(2, "E01 | North West | Cumberland Council | Active | Total journeys"),
        RowLabel(3, "E01 | North West | Cumberland Council | Active | Average per pass"),
        RowLabel(4, "E01 | North West | Cumberland Council | Total journeys"),
        RowLabel(5, "West Sussex"),
        RowLabel(6, "York"),
        RowLabel(7, "Leeds"),
    )
    assert by_name["SinglePrefixDup"].blocks[0].rows == (
        RowLabel(2, "Total"),
        RowLabel(3, "Total"),
    )

    # Joined duplicate labels still obey catalogue_label_max_chars.
    short_cat = read_workbook_catalogue(data, sources["SRC_dup"], READERS, None,
                                        settings(catalogue_label_max_chars=18))
    short_rows = {s.name: s for s in short_cat.sheets}["YearAndService"].blocks[0].rows
    assert short_rows[0] == RowLabel(2, "2019 | Commercial")
    assert len(short_rows[3].text) == 18 and short_rows[3].text.endswith("\u2026")


def test_duplicate_row_labels_skip_markers_and_deduplicate_repeated_columns(tmp_path: Path) -> None:
    book = make_xlsx({
        "MarkerAndRepeat": {
            1: ["Year", "Flag", "Service", "Distance"],
            2: ["2019", "[x]", "Commercial", 433],
            3: ["2020", "Final", "Commercial", 350],
            4: ["2019", "Final", "Local authority", 80],
            5: ["Total", "Total", "Total", 863],
            6: ["Total", None, "Total", 900],
            7: ["[x]", "[z]", None, 0],
            8: ["[x]", "[z]", None, 1],
            9: ["2021", "Final", "Commercial", 400],
        },
    })
    data, sources = data_folder(tmp_path, {"SRC_mk": ("dup_markers.xlsx", book)})
    cat = read_workbook_catalogue(data, sources["SRC_mk"], READERS, None, settings())
    assert cat.sheets[0].blocks[0].rows == (
        RowLabel(2, "2019 | Commercial"),
        RowLabel(3, "2020"),
        RowLabel(4, "2019 | Final | Local authority"),
        RowLabel(5, "Total"),
        RowLabel(6, "Total"),
        RowLabel(7, "[x]"),
        RowLabel(8, "[x]"),
        RowLabel(9, "2021"),
    )
