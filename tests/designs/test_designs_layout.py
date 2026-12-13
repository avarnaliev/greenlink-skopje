"""The layout kind: the sheet with the data, the extent against the data range, the other sheets, blank cells."""

from pathlib import Path

from genai_skopje.designs.provider import DesignsProvider
from designs.designsfixtures import (design_rows, design_sources, facts, question, recognize, runs_cells, sentences,
                                     settings, workbook, write, xlsx_bytes)


def test_the_sheet_with_the_data_its_samples_columns_and_range(tmp_path: Path) -> None:
    for text in ("Name the tab with the table; count its runs; count its filled columns.",
                 "Report the cell range of the data and the number of samples."):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "layout", text)[0]
        assert first.keys == ("Runs", "10", "6", "A2:F12")
        assert first.sentence == ("The data are on sheet Runs of Test_Runs.xlsx: 10 rows of data and 6 filled columns, "
                                  "in the range A2:F12, with the column names in row 2.")
        assert [(ref.row, ref.field.split("\x1f")[0]) for ref in first.refs] == [(2, "row"), (3, "row"), (12, "row")]


def test_the_extent_against_the_data_range(tmp_path: Path) -> None:
    for text in ("How far is the sheet formatted below the data, and which formatted columns are empty?",
                 "What extent does the sheet declare, and are there formatted empty rows beyond the data?"):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "layout", text)[0]
        assert first.keys == ("A1:J40", "28", "13 to 40", "4")
        assert first.sentence == ("Sheet Runs declares the extent A1:J40; the data range is A2:F12; 28 empty formatted rows "
                                  "below the data hold no value (rows 13 to 40); 4 columns inside the extent have no value "
                                  "(G to J).")


def test_the_sheets_without_values(tmp_path: Path) -> None:
    for text in ("Which sheets of the workbook have no values?", "How many sheets does the workbook have, and are any empty of values?"):
        _, rec = recognize(tmp_path, text)
        found = [item for item in facts(rec, "layout", text) if item.name == "layout other sheets"]
        assert found[0].sentence == ("The workbook Test_Runs.xlsx has 3 sheets: Runs (the data), Notes (1 row with values), "
                                     "Spare (no values); 1 sheet with no value (Spare).")
        assert found[0].keys == ("3", "1", "Spare")


def test_blank_cells_inside_a_named_range(tmp_path: Path) -> None:
    for text, keys in (("How many cells are blank in G3:J6?", ("G3:J6", "16 of 16")),
                       ("Count the empty cells within the range B3:C5.", ("B3:C5", "0 of 6")),
                       ("How many cells are empty in columns M:N?", ("22 of 22", "13 to 40", "G to J")),
                       ("Blank cells in D5:H8", ("D5:H8", "8 of 20"))):
        _, rec = recognize(tmp_path, text)
        first = facts(rec, "layout", text)[0]
        assert first.keys == keys
        assert first.name == "layout blank cells"
    assert first.sentence == "Inside the range D5:H8 of sheet Runs, 8 of 20 cells are blank and 12 hold a value."


def test_a_range_given_in_reverse_and_a_range_that_holds_values_cites_rows_with_values(tmp_path: Path) -> None:
    text = "Blank cells in F8:D5?"
    _, rec = recognize(tmp_path, text)
    assert facts(rec, "layout", text)[0].keys == ("F8:D5", "0 of 12")
    first = facts(rec, "layout", "Blank cells in B3:J12?")[0]
    assert first.keys == ("B3:J12", "40 of 90")
    assert [ref.row for ref in first.refs] == [3, 12]


def test_blank_cells_inside_the_data_range(tmp_path: Path) -> None:
    text = "Are there blank cells in the data?"
    _, rec = recognize(tmp_path, text)
    assert facts(rec, "layout", text)[0].keys == ("A2:F12", "0 of 66")
    sources = design_sources(tmp_path)
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", workbook(blank_last=True))
    found = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    assert facts(found, "layout", text)[0].sentence == (
        "Inside the range A2:F12 of sheet Runs, 1 of 66 cells are blank and 65 hold a value.")


def test_a_workbook_without_a_declared_extent_or_other_sheets(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    cells = runs_cells(design_rows(), raw=False)
    cells = {key: value for key, value in cells.items() if value is not None}
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes([("Runs", cells, None)]))
    text = "How is the workbook laid out, with its extent?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    found = sentences(rec, "layout", text)
    assert found[0] == ("Sheet Runs declares no extent; the data range is A2:F12; no empty formatted row lies below the "
                        "data; every column inside the extent holds a value.")
    assert len(found) == 3
    assert "sheets" not in " ".join(found)


def test_two_sheets_of_data_the_named_one_is_described(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    other = [[1, 2, 3, 4, 5.5, 6.5], [2, 2, 3, 4, 5.5, 6.5]]
    sheets = [("Runs", runs_cells(design_rows(), raw=False), "A1:J40"), ("Alt", runs_cells(other, raw=False), None)]
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes(sheets))
    text = "How many samples are on the sheet Alt?"
    rec = DesignsProvider().recognize(question(sources, text), sources, tmp_path, [], settings())
    assert facts(rec, "layout", text)[0].keys == ("Alt", "2", "6", "A2:F4")
    plain = "How many samples are on the sheet?"
    again = DesignsProvider().recognize(question(sources, plain), sources, tmp_path, [], settings())
    assert facts(again, "layout", plain)[0].keys == ("Runs", "10", "6", "A2:F12")


def test_a_csv_alone_has_no_layout(tmp_path: Path) -> None:
    text = "On which sheet are the data?"
    _, rec = recognize(tmp_path, text, book=False)
    assert facts(rec, "layout", text) == []
    assert "layout" not in rec.sure_kinds(text)


def test_layout_is_chosen_by_single_words_of_the_tab_and_its_counts(tmp_path: Path) -> None:
    for text in ("Which tab carries the table? Give its sample count and column count.",
                 "Count samples and columns on the worksheet."):
        _, rec = recognize(tmp_path, text)
        assert rec.sure_kinds(text)[0] == "layout"
        first = facts(rec, "layout", text)[0]
        assert first.name == "layout data sheet"
        assert first.keys == ("Runs", "10", "6", "A2:F12")
