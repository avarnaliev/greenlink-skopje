"""Tests for multi-row headers, merged cells, repeated year blocks, stacked tables and units
(#683, 19.11.2026). Invented workbooks only."""

from collections.abc import Callable
from pathlib import Path

import pytest

from cataloguefixtures import READERS, data_folder, make_ods, make_xlsx, settings
from genai_skopje.locators import SheetRow
from genai_skopje.readers import Input, Piece
from genai_skopje.readers.xlsx import column_letters
from genai_skopje.tools.catalogue import (extract_unit, map_workbook_catalogue, read_workbook_catalogue,
                                          read_workbook_merges, workbook_sheet_names)
from genai_skopje.tools.contract import ColumnLabel, RowLabel


def test_xlsx_and_ods_merged_cells_propagate_headers_and_vertical_row_labels(tmp_path: Path) -> None:
    xlsx_bytes = make_xlsx(
        {
            "Merged": {
                1: ["Сектор", "2024", None, None, "Notes"],
                2: [None, "Q1", "Q2", "Total", "Flag"],
                3: ["Скопје", "Housing", 10, 20, 30, "[z]"],
                4: [None, None, 15, 25, 40, None],
            },
            # Merge extending outside populated cols/rows (B1:Z1, A5:A10) stays bounded to actual sheet range.
            "Bounded": {
                1: ["Area", "2024", None],
                2: [None, "Val", "Other"],
                3: ["North", 5, 6],
            },
        },
        merges={
            "Merged": ["A1:A2", "B1:D1", "A3:A4"],
            "Bounded": ["A1:A2", "B1:Z1", "A3:A99"],
        },
    )
    # ODS with preceding repeated empty row & repeated empty column before spanned header & vertical row merge.
    ods_bytes = make_ods(
        {
            "Spanned": {
                2: ["Сектор", "2024", None, None, "Other"],
                3: [None, "Q1", "Q2", "Total", "Note"],
                4: ["Скопје", "Housing", 10, 20, "[z]"],
                5: [None, None, 15, 25, None],
            },
        },
        spans={"Spanned": {(2, 1): (1, 2), (2, 2): (3, 1), (4, 1): (1, 2)}},
    )
    data, sources = data_folder(tmp_path, {"SRC_x": ("merged.xlsx", xlsx_bytes), "SRC_o": ("spanned.ods", ods_bytes)})

    merges_x = read_workbook_merges(Input.from_bytes(xlsx_bytes, "merged.xlsx"), READERS)
    merges_o = read_workbook_merges(Input.from_bytes(ods_bytes, "spanned.ods"), READERS)
    assert merges_x["Merged"] == ((1, 1, 2, 1), (1, 2, 1, 4), (3, 1, 4, 1))
    assert merges_o["Spanned"] == ((2, 1, 3, 1), (2, 2, 2, 4), (4, 1, 5, 1))

    cat_x = read_workbook_catalogue(data, sources["SRC_x"], READERS, None, settings())
    block = cat_x.sheets[0].blocks[0]
    assert block.header_rows == (1, 2)
    assert block.columns[:5] == (
        ColumnLabel("A", ("Сектор",)),
        ColumnLabel("B", ("2024", "Q1")),
        ColumnLabel("C", ("2024", "Q2")),
        ColumnLabel("D", ("2024", "Total")),
        ColumnLabel("E", ("Notes", "Flag")),
    )
    assert block.rows == (RowLabel(3, "Housing"), RowLabel(4, "Скопје"))

    # Bounded sheet stops merge at col C and row 3.
    bounded = cat_x.sheets[1].blocks[0]
    assert [c.column for c in bounded.columns] == ["A", "B", "C"]
    assert bounded.columns[1] == ColumnLabel("B", ("2024", "Val"))
    assert bounded.columns[2] == ColumnLabel("C", ("2024", "Other"))
    assert bounded.rows == (RowLabel(3, "North"),)

    cat_o = read_workbook_catalogue(data, sources["SRC_o"], READERS, None, settings())
    block_o = cat_o.sheets[0].blocks[0]
    assert block_o.header_rows == (2, 3)
    assert block_o.columns[:4] == (
        ColumnLabel("A", ("Сектор",)),
        ColumnLabel("B", ("2024", "Q1")),
        ColumnLabel("C", ("2024", "Q2")),
        ColumnLabel("D", ("2024", "Total")),
    )
    assert block_o.rows == (RowLabel(4, "Housing"), RowLabel(5, "Скопје"))


def test_stacked_tables_without_empty_rows_and_wide_repeated_year_blocks(tmp_path: Path) -> None:
    years = list(range(2003, 2025))  # 22 year columns
    left_cols = [2 + idx for idx in range(len(years))]  # B..W (cols 2..23)
    left_pct = 2 + len(years)  # X (col 24)
    # Col Y (25) intentionally blank separator
    right_label_col = 26  # Z
    right_cols = [27 + idx for idx in range(len(years))]  # AA..AV (cols 27..48)
    right_pct = 27 + len(years)  # AW (col 49 -> past old 40-cell cut!)

    def header_row(area: str) -> dict[int, object]:
        row: dict[int, object] = {1: area}
        for col, yr in zip(left_cols, years):
            row[col] = yr
        row[left_pct] = "Change (%) 2023-2024"
        row[right_label_col] = area
        for col, yr in zip(right_cols, years):
            row[col] = yr
        row[right_pct] = "Change (%) 2023-2024"
        return row

    def data_row(label: str, base: float) -> dict[int, object]:
        row: dict[int, object] = {1: label}
        for idx, col in enumerate(left_cols):
            row[col] = base + idx
        row[left_pct] = 1.5
        row[right_label_col] = label
        for idx, col in enumerate(right_cols):
            row[col] = (base + idx) * 10
        row[right_pct] = -0.5
        return row

    long_note = "Note: five-year moving average is applied to heating across all municipalities."
    assert len(long_note) > 60
    sheet_rows: dict[int, dict[int, object]] = {
        1: {1: "Energy use (GWh)", 4: long_note, 26: "Per resident (kWh)", 28: long_note},
        2: header_row("Region"),
        3: data_row("Heating", 100.0),
        4: data_row("Transport", 200.0),
        5: data_row("Total", 300.0),
        # Stacked block immediately at row 6 (NO blank row between blocks!)
        6: header_row("Capital City"),
        7: data_row("Services", 80.0),
        8: data_row("Total", 180.0),
        # Third block immediately at row 9
        9: header_row("West Town"),
        10: data_row("Industry", 40.0),
    }
    book = make_xlsx({"Annual": sheet_rows})
    data, sources = data_folder(tmp_path, {"SRC_w": ("wide.xlsx", book)})
    cat = read_workbook_catalogue(data, sources["SRC_w"], READERS, None, settings())
    sheet = cat.sheets[0]

    assert long_note in sheet.title
    assert len(sheet.blocks) == 3
    assert [b.label for b in sheet.blocks] == ["Region", "Capital City", "West Town"]
    assert [b.header_rows for b in sheet.blocks] == [(1, 2), (1, 6), (1, 9)]
    for blk in sheet.blocks:
        by_col = {c.column: c for c in blk.columns}
        assert len(by_col) == 48  # All 48 non-empty columns kept, including AW (col 49)!
        assert long_note not in str(blk.columns)
        assert by_col["B"] == ColumnLabel("B", ("Energy use (GWh)", "2003"), "GWh")
        assert by_col["W"] == ColumnLabel("W", ("Energy use (GWh)", "2024"), "GWh")
        assert by_col[column_letters(left_pct)] == ColumnLabel(column_letters(left_pct),
                                                               ("Energy use (GWh)", "Change (%) 2023-2024"), "%")
        assert by_col["Z"] == ColumnLabel("Z", ("Per resident (kWh)", "Region" if blk.label == "Region"
                                                else blk.label), "kWh")
        assert by_col[column_letters(right_cols[-1])] == ColumnLabel(column_letters(right_cols[-1]),
                                                                     ("Per resident (kWh)", "2024"), "kWh")
        assert by_col[column_letters(right_pct)] == ColumnLabel(column_letters(right_pct),
                                                                ("Per resident (kWh)", "Change (%) 2023-2024"), "%")


def test_adjacent_repeated_year_blocks_without_blank_separator_and_unit_subheaders() -> None:
    # Adjacent horizontal repeated sequences (no blank column in between) + super-headers.
    adj = make_xlsx({
        "Adjacent": {
            1: [None, "Passengers (millions)", None, None, "Revenue (£ millions)", None, None],
            2: ["City", 2022, 2023, 2024, 2022, 2023, 2024],
            3: ["Centar", 10, 11, 12, 50, 55, 60],
        },
        "SubUnit": {
            1: ["District", "Area", "Output", "Share"],
            2: ["Unit", "ha", "MWh", "%"],
            3: ["Karpos", 12.5, 450.0, 30.0],
        },
    })
    cat = map_workbook_catalogue(
        list(__import__("genai_skopje.readers.xlsx", fromlist=["XLSX"]).XLSX.read(
            Input.from_bytes(adj, "adj.xlsx"), READERS)),
        settings(),
    )
    b0 = cat.sheets[0].blocks[0]
    assert b0.header_rows == (1, 2)
    assert b0.columns == (
        ColumnLabel("A", ("City",)),
        ColumnLabel("B", ("Passengers (millions)", "2022"), "millions"),
        ColumnLabel("C", ("Passengers (millions)", "2023"), "millions"),
        ColumnLabel("D", ("Passengers (millions)", "2024"), "millions"),
        ColumnLabel("E", ("Revenue (£ millions)", "2022"), "£ millions"),
        ColumnLabel("F", ("Revenue (£ millions)", "2023"), "£ millions"),
        ColumnLabel("G", ("Revenue (£ millions)", "2024"), "£ millions"),
    )

    b1 = cat.sheets[1].blocks[0]
    assert b1.header_rows == (1, 2)
    assert b1.columns == (
        ColumnLabel("A", ("District", "Unit")),
        ColumnLabel("B", ("Area", "ha"), "ha"),
        ColumnLabel("C", ("Output", "MWh"), "MWh"),
        ColumnLabel("D", ("Share", "%"), "%"),
    )
    assert b1.rows == (RowLabel(3, "Karpos"),)


def test_header_max_rows_boundary_and_preheader_block_unit_and_acronym_rejection() -> None:
    # 3-row header band + pre-header unit line: header_max_rows=3 keeps all 3, header_max_rows=2 drops row 1.
    pieces = [
        Piece(SheetRow("S", 1), "A1: Passenger journeys (millions)", (("A1", "Passenger journeys (millions)"),)),
        Piece(SheetRow("S", 2), "B2: Domestic\nD2: International", (("B2", "Domestic"), ("D2", "International"))),
        Piece(SheetRow("S", 3), "A3: Region\nB3: Buses\nC3: Rail\nD3: Total",
              (("A3", "Region"), ("B3", "Buses"), ("C3", "Rail"), ("D3", "Total"))),
        Piece(SheetRow("S", 4), "A4: Unit\nB4: millions\nC4: millions\nD4: millions",
              (("A4", "Unit"), ("B4", "millions"), ("C4", "millions"), ("D4", "millions"))),
        Piece(SheetRow("S", 5), "A5: North\nB5: 10\nC5: 20\nD5: 30",
              (("A5", "North"), ("B5", 10.0), ("C5", 20.0), ("D5", 30.0))),
    ]
    cat3 = map_workbook_catalogue(pieces, settings(header_max_rows=3))
    cat2 = map_workbook_catalogue(pieces, settings(header_max_rows=2))
    assert cat3.sheets[0].blocks[0].header_rows == (2, 3, 4)
    assert cat3.sheets[0].blocks[0].unit == "millions"
    assert cat3.sheets[0].blocks[0].columns[1] == ColumnLabel("B", ("Domestic", "Buses", "millions"), "millions")
    assert cat2.sheets[0].blocks[0].header_rows == (2, 3)

    # Pre-header unit inheritance when there is no unit sub-header row.
    pre_pieces = [
        Piece(SheetRow("P", 1), "A1: Passenger journeys by area", (("A1", "Passenger journeys by area"),)),
        Piece(SheetRow("P", 2), "A2: £ (millions)", (("A2", "£ (millions)"),)),
        Piece(SheetRow("P", 3), "A3: Year\nB3: Local Authority (LA) Code\nC3: North\nD3: Consumer Prices Index (CPI)",
              (("A3", "Year"), ("B3", "Local Authority (LA) Code"), ("C3", "North"),
               ("D3", "Consumer Prices Index (CPI)"))),
        Piece(SheetRow("P", 4), "A4: 2024\nB4: E01\nC4: 150\nD4: 125",
              (("A4", 2024.0), ("B4", "E01"), ("C4", 150.0), ("D4", 125.0))),
    ]
    cat_pre = map_workbook_catalogue(pre_pieces, settings())
    blk = cat_pre.sheets[0].blocks[0]
    assert blk.unit == "£ millions"
    assert blk.columns[1].unit == ""  # LA code is a row-label col
    assert blk.columns[2].unit == "£ millions"
    assert blk.columns[3].unit == "£ millions"


@pytest.mark.parametrize("text, expected", [
    ("Energiankulutus (GWh)", "GWh"),
    ("Asukasta kohti (kWh)", "kWh"),
    ("Water use (ML)", "ML"),
    ("Area (m²)", "m²"),
    ("Distance (km2)", "km2"),
    ("Passenger journeys (millions)", "millions"),
    ("Passenger kilometres (billions)", "billions"),
    ("£ (millions)", "£ millions"),
    ("Vehicles (percentage)", "%"),
    ("Change (%)", "%"),
    ("Muutos-% 2023-2024", ""),
    ("Index (March 2005 = 100)", ""),
    ("Cost (pence)", ""),
    ("Површина (ха)", "ха"),
    ("Cost (   )", ""),
    ("Local Authority (LA) Code", ""),
    ("Consumer Prices Index (CPI)", ""),
    ("Travel Concession Authority (TCA)", ""),
    ("Office for National Statistics (ONS)", ""),
    ("Bus journeys (revised)", ""),
    ("[z]", ""),
    ("Cost ()", ""),
])
def test_extract_unit_recognizes_units_and_rejects_acronyms(text: str, expected: str) -> None:
    assert extract_unit(text) == expected


def test_header_repeat_min_share_boundary_in_stacked_tables() -> None:
    # 5 columns total (A + 4 headings outside A): a second block repeating 2 of 4 (0.5) matches at share=0.5,
    # fails at share=0.51; also row 1 stays header when repeated row 3 has >= share headings.
    pieces = [
        Piece(SheetRow("S", 1), "A1: North\nB1: 2021\nC1: 2022\nD1: 2023\nE1: 2024",
              (("A1", "North"), ("B1", 2021.0), ("C1", 2022.0), ("D1", 2023.0), ("E1", 2024.0))),
        Piece(SheetRow("S", 2), "A2: Bus\nB2: 1\nC2: 2\nD2: 3\nE2: 4",
              (("A2", "Bus"), ("B2", 1.0), ("C2", 2.0), ("D2", 3.0), ("E2", 4.0))),
        Piece(SheetRow("S", 3), "A3: South\nB3: 2021\nC3: 2022\nD3: X\nE3: Y",
              (("A3", "South"), ("B3", 2021.0), ("C3", 2022.0), ("D3", "X"), ("E3", "Y"))),
        Piece(SheetRow("S", 4), "A4: Tram\nB4: 5\nC4: 6\nD4: 7\nE4: 8",
              (("A4", "Tram"), ("B4", 5.0), ("C4", 6.0), ("D4", 7.0), ("E4", 8.0))),
    ]
    assert len(map_workbook_catalogue(pieces, settings(header_repeat_min_share=0.5)).sheets[0].blocks) == 2
    assert len(map_workbook_catalogue(pieces, settings(header_repeat_min_share=0.51)).sheets[0].blocks) == 1


def test_workbook_meta_malformed_merges_annotations_and_numeric_merge_expansion() -> None:
    import io
    import zipfile
    from genai_skopje.locators import Line

    # Raw XLSX with duplicate sheet name, missing rel target and malformed merge refs.
    xlsx_buf = io.BytesIO()
    with zipfile.ZipFile(xlsx_buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types/>")
        zf.writestr("xl/workbook.xml",
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/>'
                    '<sheet name="S1" sheetId="2" r:id="rIdMissing"/>'
                    '<sheet name="Orphan" sheetId="3" r:id="rIdMissing"/></sheets></workbook>')
        zf.writestr("xl/_rels/workbook.xml.rels",
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        zf.writestr("xl/worksheets/sheet1.xml",
                    '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                    '<sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>H</t></is></c></row></sheetData>'
                    '<mergeCells count="4"><mergeCell ref="A1"/><mergeCell ref="0:0"/>'
                    '<mergeCell ref="B2:A1"/><mergeCell ref="A1:A1"/></mergeCells></worksheet>')
    assert read_workbook_merges(Input.from_bytes(xlsx_buf.getvalue(), "bad.xlsx"), READERS) == {}

    # Raw ODS with annotation subtree, duplicate table name, covered cell and row repeat.
    ods_xml = (
        '<office:document-content '
        'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        '<office:body><office:spreadsheet>'
        '<table:table table:name="Main">'
        '<table:table-row table:number-rows-repeated="1">'
        '<table:table-cell office:value-type="string"><text:p>Grp'
        '<office:annotation><table:table table:name="Ignored"/><text:p>Note</text:p></office:annotation>'
        '</text:p></table:table-cell>'
        '<table:covered-table-cell/>'
        '</table:table-row></table:table>'
        '<table:table table:name="Main"><table:table-row><table:table-cell/></table:table-row></table:table>'
        '</office:spreadsheet></office:body></office:document-content>'
    )
    ods_buf = io.BytesIO()
    with zipfile.ZipFile(ods_buf, "w") as zf:
        zf.writestr("mimetype", b"application/vnd.oasis.opendocument.spreadsheet")
        zf.writestr("content.xml", ods_xml)
    assert read_workbook_merges(Input.from_bytes(ods_buf.getvalue(), "ann.ods"), READERS) == {}

    # Merge edge cases: numeric top-left merge, pre-filled target cell, missing top-left, missing middle row,
    # and cell limit hit during merge expansion; also non-row Line piece, continuation, and out-of-order row.
    merge_pieces = [
        Piece(Line(1), "ignored non-row piece", ()),
        Piece(SheetRow("M", 1), "A1: Item\nB1: 2024", (("A1", "Item"), ("B1", 2024.0))),
        Piece(SheetRow("M", 3), "A3: Housing", (("A3", "Housing"),)),
        Piece(SheetRow("M", 3), "\nB3: 10\nC3: 20", (("B3", 10.0), ("C3", 20.0)), continued=True),
        Piece(SheetRow("M", 2), "A2: Late out-of-order", (("A2", "Late out-of-order"),)),
    ]
    merges = {"M": [(1, 2, 1, 3), (1, 1, 3, 1), (5, 1, 6, 1), (3, 1, 3, 2)]}
    cat_m = map_workbook_catalogue(merge_pieces, settings(), merges=merges)
    assert [c.labels for c in cat_m.sheets[0].blocks[0].columns] == [("Item",), ("2024",), ("2024",)]
    tight_m = map_workbook_catalogue(merge_pieces[:3], settings(sheet_max_cells=3), merges={"M": [(1, 2, 1, 3)]})
    assert len(tight_m.sheets[0].blocks[0].columns) == 2
    stop_expand = [
        Piece(SheetRow("S", 1), "A1: Item\nB1: 2024", (("A1", "Item"), ("B1", 2024.0))),
        Piece(SheetRow("S", 3), "A3: North\nD3: 10", (("A3", "North"), ("D3", 10.0))),
    ]
    cat_stop = map_workbook_catalogue(stop_expand, settings(sheet_max_cells=4), merges={"S": [(1, 2, 1, 3)]})
    assert [c.column for c in cat_stop.sheets[0].blocks[0].columns] == ["A", "B", "D"]
    assert workbook_sheet_names(Input.from_bytes(xlsx_buf.getvalue(), "bad.xlsx"), READERS) == ("S1", "Orphan")
    assert workbook_sheet_names(Input.from_bytes(ods_buf.getvalue(), "ann.ods"), READERS) == ("Main",)
    assert workbook_sheet_names(Input.from_bytes(b"plain text", "note.txt"), READERS) == ()


def test_header_band_deferral_prose_above_and_subset_inheritance_edge_cases() -> None:
    # Identical adjacent header rows, non-consecutive deferred header, whitespace/prose upper row,
    # non-repeating horizontal runs, duplicate upper notes, and smaller second block skipping inherited_super.
    pieces = [
        Piece(SheetRow("Edge", 1), "A1: Long explanatory prose note that exceeds the group heading limit in row 1",
              (("A1", "Long explanatory prose note that exceeds the group heading limit in row 1"),)),
        Piece(SheetRow("Edge", 2), "A2: GroupX\nB2: \nC2: Long merged upper text exceeding thirty characters easily",
              (("A2", "GroupX"), ("B2", " "),
               ("C2", "Long merged upper text exceeding thirty characters easily"))),
        Piece(SheetRow("Edge", 3),
              "A3: Item\nB3: Alpha\nC3: Beta\nD3:   \nE3: Gamma\nF3: Delta",
              (("A3", "Item"), ("B3", "Alpha"), ("C3", "Beta"), ("E3", "Gamma"), ("F3", "Delta"))),
        Piece(SheetRow("Edge", 4), "A4: Row1\nB4: 1\nC4: 2\nE4: 3\nF4: 4",
              (("A4", "Row1"), ("B4", 1.0), ("C4", 2.0), ("E4", 3.0), ("F4", 4.0))),
        Piece(SheetRow("ProseOnly", 1),
              "A1: Too long explanatory text above header row\nB1: Too long explanatory text above header row",
              (("A1", "Too long explanatory text above header row"),
               ("B1", "Too long explanatory text above header row"))),
        Piece(SheetRow("ProseOnly", 2), "A2: Item\nB2: 2023\nC2: 2024",
              (("A2", "Item"), ("B2", "2023"), ("C2", "2024"))),
        Piece(SheetRow("ProseOnly", 3), "A3: Buses\nB3: 10\nC3: 20",
              (("A3", "Buses"), ("B3", 10.0), ("C3", 20.0))),
    ]
    cat = map_workbook_catalogue(pieces, settings(header_group_max_chars=30), merges={"Edge": [(2, 3, 2, 4)]})
    assert cat.sheets[0].blocks[0].header_rows == (2, 3)
    assert "Long explanatory prose note" in cat.sheets[0].title
    assert cat.sheets[1].blocks[0].header_rows == (2,)
    assert "Too long explanatory text" in cat.sheets[1].title

    # Deferral blocked by gap (row 1 followed by row 3) or equal row 2, duplicate notes across upper layers,
    # and inherited_super not matching narrower stacked block.
    stacked_pieces = [
        Piece(SheetRow("S", 1), "A1: Macro1\nB1: Duplicate long note over twenty five chars\nF1: Macro2",
              (("A1", "Macro1"), ("B1", "Duplicate long note over twenty five chars"), ("F1", "Macro2"))),
        Piece(SheetRow("S", 2), "A2: Sub1\nB2: Duplicate long note over twenty five chars\nF2: Sub2",
              (("A2", "Sub1"), ("B2", "Duplicate long note over twenty five chars"), ("F2", "Sub2"))),
        Piece(SheetRow("S", 3), "A3: Area\nB3: 2021\nC3: 2022\nD3: 2023\nF3: 2021\nG3: 2022\nH3: 2023",
              (("A3", "Area"), ("B3", 2021.0), ("C3", 2022.0), ("D3", 2023.0),
               ("F3", 2021.0), ("G3", 2022.0), ("H3", 2023.0))),
        Piece(SheetRow("S", 4), "A4: Buses\nB4: 1\nC4: 2\nD4: 3\nF4: 4\nG4: 5\nH4: 6",
              (("A4", "Buses"), ("B4", 1.0), ("C4", 2.0), ("D4", 3.0), ("F4", 4.0), ("G4", 5.0), ("H4", 6.0))),
        Piece(SheetRow("S", 5), "A5: Narrow\nB5: 2021\nC5: 2022\nD5: 2023",
              (("A5", "Narrow"), ("B5", 2021.0), ("C5", 2022.0), ("D5", 2023.0))),
        Piece(SheetRow("S", 6), "A6: Rail\nB6: 7\nC6: 8\nD6: 9",
              (("A6", "Rail"), ("B6", 7.0), ("C6", 8.0), ("D6", 9.0))),
    ]
    stacked = map_workbook_catalogue(stacked_pieces, settings(header_group_max_chars=25, header_max_rows=4))
    assert len(stacked.sheets[0].blocks) == 2
    assert stacked.sheets[0].blocks[0].header_rows == (1, 2, 3)
    assert stacked.sheets[0].blocks[1].header_rows == (5,)

    # Identical adjacent rows inside _data_below scan, plus gap deferral check.
    same_rows = [
        Piece(SheetRow("Same", 1), "A1: Region\nB1: 2023\nC1: 2024",
              (("A1", "Region"), ("B1", "2023"), ("C1", "2024"))),
        Piece(SheetRow("Same", 2), "A2: Region\nB2: 2023\nC2: 2024",
              (("A2", "Region"), ("B2", "2023"), ("C2", "2024"))),
        Piece(SheetRow("Same", 3), "A3: North\nB3: 10\nC3: 20",
              (("A3", "North"), ("B3", 10.0), ("C3", 20.0))),
        Piece(SheetRow("GapDefer", 1), "A1: R\nB1: H1\nC1: H2\nD1: H3",
              (("A1", "R"), ("B1", "H1"), ("C1", "H2"), ("D1", "H3"))),
        Piece(SheetRow("GapDefer", 3), "A3: S\nB3: X\nC3: Y\nD3: Z",
              (("A3", "S"), ("B3", "X"), ("C3", "Y"), ("D3", "Z"))),
        Piece(SheetRow("GapDefer", 4), "A4: D\nB4: 1\nC4: 2\nD4: 3",
              (("A4", "D"), ("B4", 1.0), ("C4", 2.0), ("D4", 3.0))),
    ]
    same_cat = map_workbook_catalogue(same_rows, settings())
    assert same_cat.sheets[0].blocks[0].header_rows == (1,)
    assert same_cat.sheets[1].blocks[0].header_rows == (3,)

    # Non-matching separated runs in _horizontal_groups, plus 2-level merged header with empty column A.
    extra_edges = [
        Piece(SheetRow("DisjointRuns", 1), "B1: TopLeft\nD1: TopRight",
              (("B1", "TopLeft"), ("D1", "TopRight"))),
        Piece(SheetRow("DisjointRuns", 2), "A2: Area\nB2: One\nD2: Other\nE2: Next",
              (("A2", "Area"), ("B2", "One"), ("D2", "Other"), ("E2", "Next"))),
        Piece(SheetRow("DisjointRuns", 3), "A3: N\nB3: 1\nD3: 2\nE3: 3",
              (("A3", "N"), ("B3", 1.0), ("D3", 2.0), ("E3", 3.0))),
        Piece(SheetRow("NoA", 1), "B1: 2021", (("B1", 2021.0),)),
        Piece(SheetRow("NoA", 2), "B2: Mixed\nC2: Recycled", (("B2", "Mixed"), ("C2", "Recycled"))),
        Piece(SheetRow("NoA", 3), "A3: North\nB3: 10\nC3: 20", (("A3", "North"), ("B3", 10.0), ("C3", 20.0))),
    ]
    edge_cat = map_workbook_catalogue(extra_edges, settings(), merges={"NoA": [(1, 2, 1, 3)]})
    assert edge_cat.sheets[0].blocks[0].header_rows == (1, 2)
    assert edge_cat.sheets[1].blocks[0].label == ""
    assert edge_cat.sheets[1].blocks[0].columns[1].labels == ("2021", "Mixed")


def test_two_level_merged_year_headers_keep_repeated_sublabels_in_xlsx_and_ods(tmp_path: Path) -> None:
    cols_expected = (
        ColumnLabel("A", ("Area",)),
        ColumnLabel("B", ("2021", "Mixed")),
        ColumnLabel("C", ("2021", "Recycled")),
        ColumnLabel("D", ("2022", "Mixed")),
        ColumnLabel("E", ("2022", "Recycled")),
    )
    rows_expected = (RowLabel(4, "North"), RowLabel(5, "South"))
    xlsx_bytes = make_xlsx(
        {
            "UnmergedA": {
                1: ["Municipal waste"],
                2: ["Area", "2021", None, "2022", None],
                3: [None, "Mixed", "Recycled", "Mixed", "Recycled"],
                4: ["North", 10, 20, 12, 24],
                5: ["South", 15, 25, 18, 30],
            },
            "MergedA": {
                1: ["Municipal waste"],
                2: ["Area", 2021, None, 2022, None],
                3: [None, "Mixed", "Recycled", "Mixed", "Recycled"],
                4: ["North", 10, 20, 12, 24],
                5: ["South", 15, 25, 18, 30],
            },
        },
        merges={
            "UnmergedA": ["B2:C2", "D2:E2"],
            "MergedA": ["A2:A3", "B2:C2", "D2:E2"],
        },
    )
    ods_bytes = make_ods(
        {
            "UnmergedA": {
                1: ["Municipal waste"],
                2: ["Area", "2021", None, "2022", None],
                3: [None, "Mixed", "Recycled", "Mixed", "Recycled"],
                4: ["North", 10, 20, 12, 24],
                5: ["South", 15, 25, 18, 30],
            },
            "MergedA": {
                1: ["Municipal waste"],
                2: ["Area", 2021, None, 2022, None],
                3: [None, "Mixed", "Recycled", "Mixed", "Recycled"],
                4: ["North", 10, 20, 12, 24],
                5: ["South", 15, 25, 18, 30],
            },
        },
        spans={
            "UnmergedA": {(2, 2): (2, 1), (2, 4): (2, 1)},
            "MergedA": {(2, 1): (1, 2), (2, 2): (2, 1), (2, 4): (2, 1)},
        },
    )
    data, sources = data_folder(tmp_path, {"SRC_x": ("waste.xlsx", xlsx_bytes), "SRC_o": ("waste.ods", ods_bytes)})
    for sid in ("SRC_x", "SRC_o"):
        cat = read_workbook_catalogue(data, sources[sid], READERS, None, settings())
        for sheet in cat.sheets:
            blk = sheet.blocks[0]
            assert sheet.title == "Municipal waste"
            assert blk.header_rows == (2, 3)
            assert blk.label == "Area"
            assert blk.columns == cols_expected
            assert blk.rows == rows_expected


def test_stacked_tables_without_blank_row_split_on_changed_years_with_same_corner(tmp_path: Path) -> None:
    book = make_xlsx({
        "NumericYears": {
            1: ["Sector", 2020, 2021],
            2: ["Housing", 10, 20],
            3: ["Transport", 30, 40],
            4: ["Sector", 2022, 2023],
            5: ["Housing", 15, 25],
            6: ["Transport", 35, 45],
        },
        "TextYears": {
            1: ["Sector", "2020", "2021"],
            2: ["Housing", 10, 20],
            3: ["Transport", 30, 40],
            4: ["Sector", "2022", "2023"],
            5: ["Housing", 15, 25],
            6: ["Transport", 35, 45],
        },
        "Quarters": {
            1: ["Sector", "Q1", "Q2"],
            2: ["Housing", 10, 20],
            3: ["Sector", "Q3", "Q4"],
            4: ["Housing", 15, 25],
        },
        "YearLikeData": {
            1: ["Department", "Metric A", "Metric B"],
            2: ["Roads", 1950, 2010],
            3: ["Parks", 1960, 2020],
        },
        "RepeatedCornerNumericData": {
            1: ["Sector", 2020, 2021],
            2: ["Housing", 10, 20],
            3: ["Sector", 30, 40],
            4: ["Transport", 50, 60],
        },
    })
    data, sources = data_folder(tmp_path, {"SRC_s": ("stacked.xlsx", book)})
    cat = read_workbook_catalogue(data, sources["SRC_s"], READERS, None, settings())
    by_name = {s.name: s for s in cat.sheets}

    for name, c1, c2 in (("NumericYears", ("2020", "2021"), ("2022", "2023")),
                         ("TextYears", ("2020", "2021"), ("2022", "2023"))):
        blocks = by_name[name].blocks
        assert len(blocks) == 2
        assert [b.header_rows for b in blocks] == [(1,), (4,)]
        assert [b.label for b in blocks] == ["Sector", "Sector"]
        assert blocks[0].columns == (ColumnLabel("A", ("Sector",)), ColumnLabel("B", (c1[0],)),
                                     ColumnLabel("C", (c1[1],)))
        assert blocks[1].columns == (ColumnLabel("A", ("Sector",)), ColumnLabel("B", (c2[0],)),
                                     ColumnLabel("C", (c2[1],)))
        assert blocks[0].rows == (RowLabel(2, "Housing"), RowLabel(3, "Transport"))
        assert blocks[1].rows == (RowLabel(5, "Housing"), RowLabel(6, "Transport"))

    q_blocks = by_name["Quarters"].blocks
    assert [b.header_rows for b in q_blocks] == [(1,), (3,)]
    assert [b.rows for b in q_blocks] == [(RowLabel(2, "Housing"),), (RowLabel(4, "Housing"),)]

    assert len(by_name["YearLikeData"].blocks) == 1
    assert len(by_name["RepeatedCornerNumericData"].blocks) == 1
    assert [r.text for r in by_name["RepeatedCornerNumericData"].blocks[0].rows] == ["Housing", "Sector", "Transport"]


def test_sheet_title_unit_inherited_across_all_stacked_blocks(tmp_path: Path) -> None:
    book = make_xlsx({
        "Energy": {
            1: ["Municipal energy consumption (GWh)"],
            2: ["North", 2023, 2024],
            3: ["Heating", 10, 20],
            5: ["South", 2023, 2024],
            6: ["Heating", 30, 40],
            8: ["Per resident (kWh)"],
            9: ["East", 2023, 2024],
            10: ["Heating", 5, 6],
        },
    })
    data, sources = data_folder(tmp_path, {"SRC_u": ("units.xlsx", book)})
    cat = read_workbook_catalogue(data, sources["SRC_u"], READERS, None, settings())
    blocks = cat.sheets[0].blocks
    assert [b.unit for b in blocks] == ["GWh", "GWh", "kWh"]
    assert blocks[0].columns == (ColumnLabel("A", ("North",)), ColumnLabel("B", ("2023",), "GWh"),
                                 ColumnLabel("C", ("2024",), "GWh"))
    assert blocks[1].columns == (ColumnLabel("A", ("South",)), ColumnLabel("B", ("2023",), "GWh"),
                                 ColumnLabel("C", ("2024",), "GWh"))
    assert blocks[2].columns == (ColumnLabel("A", ("East",)), ColumnLabel("B", ("2023",), "kWh"),
                                 ColumnLabel("C", ("2024",), "kWh"))


@pytest.mark.parametrize(("builder", "ext"), [(make_xlsx, "xlsx"), (make_ods, "ods")])
def test_two_level_unmerged_repeated_year_headers_in_xlsx_and_ods(
    tmp_path: Path, builder: Callable[..., bytes], ext: str
) -> None:
    book = builder({
        "TextYears": {
            1: ["Municipal waste"],
            2: ["Area", "2021", "2021", "2022", "2022"],
            3: [None, "Mixed", "Recycled", "Mixed", "Recycled"],
            4: ["North", 10, 20, 30, 40],
            5: ["South", 50, 60, 70, 80],
        },
        "NumericYears": {
            1: ["Municipal waste"],
            2: ["Area", 2021, 2021, 2022, 2022],
            3: [None, "Mixed", "Recycled", "Mixed", "Recycled"],
            4: ["North", 10, 20, 30, 40],
            5: ["South", 50, 60, 70, 80],
        },
    })
    data, sources = data_folder(tmp_path, {f"SRC_{ext}": (f"unmerged.{ext}", book)})
    cat = read_workbook_catalogue(data, sources[f"SRC_{ext}"], READERS, None, settings())
    cols_expected = (
        ColumnLabel("A", ("Area",)),
        ColumnLabel("B", ("2021", "Mixed")),
        ColumnLabel("C", ("2021", "Recycled")),
        ColumnLabel("D", ("2022", "Mixed")),
        ColumnLabel("E", ("2022", "Recycled")),
    )
    rows_expected = (RowLabel(4, "North"), RowLabel(5, "South"))
    for sheet in cat.sheets:
        blk = sheet.blocks[0]
        assert sheet.title == "Municipal waste"
        assert blk.header_rows == (2, 3)
        assert blk.label == "Area"
        assert blk.columns == cols_expected
        assert blk.rows == rows_expected


def test_orphan_upper_note_columns_are_omitted_and_data_upper_column_gets_label(tmp_path: Path) -> None:
    long_note = "Footnote explaining seasonal adjustment methodology across all districts"
    book = make_xlsx(
        {
            "EmptyUpperCols": {
                1: ["Quarterly energy report"],
                2: ["Fuel", "2023", None, "Aside", long_note],
                3: ["Group", "Q1", "Q2", None, None],
                4: ["Gas", 10, 20, None, None],
                5: ["Coal", 30, 40, None, None],
            },
            "DataWithUpperOnly": {
                1: ["Annual summary"],
                2: ["Area", "2023", "Adjusted", "2024", None, "Side note"],
                3: ["Name", "Share", None, "Q1", "Q2", None],
                4: ["North", 10, 100, 5, 6, None],
                5: ["South", 20, 200, 7, 8, None],
            },
        },
        merges={"EmptyUpperCols": ["B2:C2"], "DataWithUpperOnly": ["D2:E2"]},
    )
    data, sources = data_folder(tmp_path, {"SRC_up": ("orphan_upper.xlsx", book)})
    cat = read_workbook_catalogue(data, sources["SRC_up"], READERS, None, settings())
    by_name = {s.name: s for s in cat.sheets}

    empty_sheet = by_name["EmptyUpperCols"]
    assert empty_sheet.blocks[0].columns == (
        ColumnLabel("A", ("Fuel", "Group")),
        ColumnLabel("B", ("2023", "Q1")),
        ColumnLabel("C", ("2023", "Q2")),
    )
    assert "Quarterly energy report" in empty_sheet.title
    assert "Aside" in empty_sheet.title
    assert long_note in empty_sheet.title

    upper_sheet = by_name["DataWithUpperOnly"]
    assert upper_sheet.blocks[0].columns == (
        ColumnLabel("A", ("Area", "Name")),
        ColumnLabel("B", ("2023", "Share")),
        ColumnLabel("C", ("Adjusted",)),
        ColumnLabel("D", ("2024", "Q1")),
        ColumnLabel("E", ("2024", "Q2")),
    )
    assert "Annual summary" in upper_sheet.title
    assert "Side note" in upper_sheet.title
