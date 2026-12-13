"""Recognising and reading a design: the catalogue, the tables of a workbook and of a CSV, the layout of the sheets, the
documents, and everything that is not a design (never an exception, a code)."""

from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.designs import load
from genai_skopje.designs.load import (CSV, WORKBOOK, find_design, read_catalogue, split_ref)
from genai_skopje.designs.words import words
from genai_skopje.families.provider import NotRecognized
from designs.designsfixtures import (GUIDE_TEXT, HEADER_ROW, NAMES, csv_text, design_rows, design_sources, js,
                                     question, runs_cells, settings, workbook, write, xlsx_bytes)

W = words()


def design_of(sources, tmp_path: Path, text: str = "Tell me about the runs.", context: str = "", w=W, **kw):
    return find_design(question(sources, text, context, **kw), sources, tmp_path, settings().readers, w)


def code_of(sources, tmp_path: Path, w=W, **kw) -> str:
    with pytest.raises(NotRecognized) as error:
        design_of(sources, tmp_path, w=w, **kw)
    return error.value.code


def test_the_workbook_is_the_primary_table_and_the_csv_its_copy(tmp_path: Path) -> None:
    design = design_of(design_sources(tmp_path), tmp_path)
    first, copy = design.primary, design.copies[0]
    assert (first.kind, first.sheet, first.name, first.columns) == (WORKBOOK, "Runs", "Test_Runs.xlsx", tuple(NAMES))
    assert (first.letters, first.header_row, len(first.rows)) == (tuple("ABCDEF"), HEADER_ROW, 10)
    assert [row.number for row in first.rows] == list(range(3, 13))
    assert (copy.kind, copy.sheet, len(copy.rows), copy.rows[0].number, copy.rows[-1].number) == (CSV, "", 10, 1, 10)
    assert [item.role for item in design.files] == ["guide", "catalogue", "workbook", "csv"]


def test_a_workbook_number_shows_its_shortest_text_and_a_csv_value_as_written(tmp_path: Path) -> None:
    design = design_of(design_sources(tmp_path), tmp_path)
    cell = design.primary.rows[2]
    assert (cell.values[4], cell.texts[4]) == (2.405, "2.405")  # stored 2.4049999999999998
    assert design.copies[0].rows[0].texts[5] == repr(design_rows()[0][5])
    assert design.primary.rows[0].texts[0] == "0"


def test_the_catalogue_is_read_with_pointers_units_and_the_fields_of_its_data_set(tmp_path: Path) -> None:
    cat = design_of(design_sources(tmp_path), tmp_path).catalogue
    first = cat.by_name["F1"]
    assert (first.role, first.type, first.description, first.units, first.missing) == (
        "Feature", "Whole", "Panel Angle", "degrees", "no")
    assert first.pointer == ("payload", "variables", "0")
    assert cat.by_name["F2"].units is None
    assert cat.by_name["R2"].missing == "yes"
    assert cat.role_of("R1") == "Target"
    assert cat.role_of("nope") == ""
    assert [(item.name, item.value, item.pointer) for item in cat.fields][:3] == [
        ("name", "Test Study", ("payload", "name")), ("row_total", 10, ("payload", "row_total")),
        ("input_total", 4, ("payload", "input_total"))]
    assert [item.pointer for item in cat.texts] == [("payload", "abstract")]


def test_a_catalogue_at_the_top_level_is_read_too(tmp_path: Path) -> None:
    cat = design_of(design_sources(tmp_path, wrapped=False), tmp_path).catalogue
    assert cat.by_name["F1"].pointer == ("0",)
    assert cat.fields == ()
    assert cat.texts == ()


def test_missing_values_and_units_of_other_shapes(tmp_path: Path) -> None:
    data = {"variables": [{"name": "A", "role": "Feature", "units": "  ", "missing_values": True},
                          {"name": "B", "role": "Target", "missing_values": ["x", "y"]},
                          {"name": "C", "role": "Target", "missing_values": False, "type": None},
                          {"name": "D", "role": "Target", "missing_values": []}, {"name": 3, "role": "Target"}]}
    cat = read_catalogue("S", data, W)
    assert [(item.units, item.missing) for item in cat.variables] == [(None, "yes"), (None, "x, y"), (None, "no"),
                                                                      (None, None)]
    assert cat.variables[2].type == ""
    assert read_catalogue("S", {"x": [1, 2]}, W) is None
    assert read_catalogue("S", {"a": {"b": {"c": {"d": {"variables": [{"name": "A", "role": "Target"}]}}}}}, W) is None


def test_csv_with_semicolons_and_decimal_commas_reads_right(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, book=False)
    sources["D3"] = write(tmp_path, "D3", "Test_Runs.csv", csv_text(delimiter=";", comma=True).encode())
    table = design_of(sources, tmp_path).primary
    assert (table.kind, table.columns) == (CSV, tuple(NAMES))
    assert (table.rows[2].values[4], table.rows[2].texts[4]) == (2.405, "2,405")
    assert table.rows[5].values[5] == 9.505


def test_a_csv_blank_cell_is_none_and_a_workbook_blank_cell_too(tmp_path: Path) -> None:
    text = "F1,F2,R1\n1,2,3\n4,,6\n7,8\n"
    sources = design_sources(tmp_path, book=False)
    sources["D3"] = write(tmp_path, "D3", "Test_Runs.csv", text.encode())
    table = design_of(sources, tmp_path).primary
    assert [row.values for row in table.rows] == [(1.0, 2.0, 3.0), (4.0, None, 6.0), (7.0, 8.0, None)]
    assert table.rows[1].texts == ("4", "", "6")
    books = design_sources(tmp_path, copy=False)
    books["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", workbook(blank_last=True))
    last = design_of(books, tmp_path).primary.rows[-1]
    assert last.values[5] is None
    assert last.texts[5] == ""


@pytest.mark.parametrize("names, rows, why", [
    (["F1", "F2", "Z9", "R1"], [[1, 2, 3, 4]], "a column of the role ID"),
    (["F1", "F2", "D1", "R1"], [[1, 2, 3, 4]], "a column of the role Other"),
    (["F1", "F2", "F3"], [[1, 2, 3]], "no Target"),
    (["F1", "F2", "Q7", "R1"], [[1, 2, 3, 4]], "a name the catalogue does not know"),
    (["F1", "F1", "R1"], [[1, 2, 3]], "a repeated name"),
    (["F1", "F2", "R1"], [[1, 2, "x"]], "a text cell"),
    (["F1", "F2", "R1"], [], "no data row"),
])
def test_a_table_that_does_not_qualify_is_not_a_design(tmp_path: Path, names, rows, why) -> None:
    cells = {(2, column): name for column, name in enumerate(names, 1)}
    cells.update({(3 + number, column): value for number, row in enumerate(rows) for column, value in enumerate(row, 1)})
    sources = design_sources(tmp_path, copy=False, extra=False)
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes([("Runs", cells, None)]))
    assert code_of(sources, tmp_path) == "no_design_table", why
    sources["D3"] = write(tmp_path, "D3", "Test_Runs.csv", (",".join(names) + "\n" + "\n".join(
        ",".join(str(item) for item in row) for row in rows)).encode())
    del sources["D2"]
    assert code_of(sources, tmp_path) == "no_design_table", why


def test_a_stray_cell_outside_the_header_or_a_boolean_does_not_qualify(tmp_path: Path) -> None:
    for cells in ({(2, 1): "F1", (2, 2): "R1", (3, 1): 1.0, (3, 2): 2.0, (3, 5): 9.0},
                  {(2, 1): "F1", (2, 2): "R1", (3, 1): 1.0, (3, 2): True}):
        sources = design_sources(tmp_path, copy=False, extra=False)
        sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes([("Runs", cells, None)]))
        assert code_of(sources, tmp_path) == "no_design_table"


def test_a_csv_with_an_extra_field_or_a_number_with_two_marks_does_not_qualify(tmp_path: Path) -> None:
    for text in ("F1,R1\n1,2,3\n", 'F1,R1\n"1,5",2\n', "F1,R1\n1,x\n", "F1,R1\n1,1.2.3\n", "F1,R1\n1,nan\n"):
        sources = design_sources(tmp_path, book=False, extra=False)
        sources["D3"] = write(tmp_path, "D3", "Test_Runs.csv", text.encode())
        assert code_of(sources, tmp_path) == "no_design_table", text


def test_without_a_catalogue_or_without_a_table_the_codes_say_so(tmp_path: Path) -> None:
    sources = design_sources(tmp_path)
    assert code_of(sources, tmp_path, ids=("D2", "D3", "D4")) == "no_catalogue"
    assert code_of(sources, tmp_path, ids=("D1", "D4")) == "no_design_table"
    assert code_of(sources, tmp_path, ids=("nothing",)) == "no_catalogue"
    notes = {"D1": write(tmp_path, "D1", "Other.json", js({"variables": [{"name": "A"}]}))}
    assert code_of(notes, tmp_path) == "no_catalogue"


def test_unrelated_sources_of_the_manifest_are_never_looked_at(tmp_path: Path) -> None:
    class Manifest(dict):
        def __iter__(self):
            raise AssertionError("the whole mapping is iterated")

        def items(self):
            raise AssertionError("the whole mapping is iterated")

        def values(self):
            raise AssertionError("the whole mapping is iterated")

    sources = design_sources(tmp_path)
    assert set(sources) == {"D1", "D2", "D3", "D4", "S1", "S2"}
    design = design_of(Manifest(sources), tmp_path, ids=("D1", "D2", "D3", "D4"))
    assert [item.key for item in design.tables] == ["D2", "D3"]
    assert design.catalogue.key == "D1"
    # the damaged workbook and the other catalogue of the manifest are not the question's: asked for, they are
    mixed = question(sources, ids=("S2", "D2", "D3"))
    assert find_design(mixed, sources, tmp_path, settings().readers, W).catalogue.key == "S2"


def test_a_damaged_table_is_unreadable_and_a_damaged_guide_is_only_left_out(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, copy=False, extra=False)
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", b"PK\x03\x04 not really")
    assert code_of(sources, tmp_path) == "unreadable"
    good = design_sources(tmp_path, extra=False)
    good["D4"] = write(tmp_path, "D4", "Test_Guide.txt", b"\x81\x8d\x8f\x90\x9d")
    assert design_of(good, tmp_path).documents == ()
    bad_json = {"D1": write(tmp_path, "D1", "Vars.json", b"{not json")}
    assert code_of(bad_json, tmp_path) == "unreadable"


def test_a_table_that_cannot_be_used_is_never_replaced_by_its_copy(tmp_path: Path) -> None:
    whole = workbook()
    for book in (whole[:len(whole) // 2], b"PK\x03\x04 not really"):
        sources = design_sources(tmp_path, extra=False)
        sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", book)
        assert code_of(sources, tmp_path) == "unreadable"
    damaged_copy = design_sources(tmp_path, extra=False)
    damaged_copy["D3"] = write(tmp_path, "D3", "Test_Runs.csv", b"F1,R1\n1,\x00\n")
    assert code_of(damaged_copy, tmp_path) == "unreadable"


def test_a_workbook_with_a_cell_that_is_not_a_number_is_not_replaced_by_the_csv(tmp_path: Path) -> None:
    for bad in ("text", True):
        rows = design_rows()
        rows[3][4] = bad
        sources = design_sources(tmp_path, extra=False)
        cells = runs_cells(rows, raw=False)
        sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes([("Runs", cells, "A1:J40")]))
        assert code_of(sources, tmp_path) == "no_design_table"
    csv_bad = design_sources(tmp_path, book=False, extra=False)
    csv_bad["D3"] = write(tmp_path, "D3", "Test_Runs.csv", b"F1,R1\n1,x\n")
    csv_bad["D5"] = write(tmp_path, "D5", "Test_Copy.csv", b"F1,R1\n1,2\n")
    assert code_of(csv_bad, tmp_path) == "no_design_table"
    other = design_sources(tmp_path, extra=False)
    other["D5"] = write(tmp_path, "D5", "Other.csv", b"alpha,beta\nx,y\n")
    assert len(design_of(other, tmp_path).tables) == 2


def test_a_file_whose_hash_is_not_the_manifest_s_is_unreadable(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, extra=False)
    path = tmp_path / sources["D1"].file
    path.write_bytes(path.read_bytes().replace(b"Test Study", b"Test Stud!"))
    assert code_of(sources, tmp_path) == "unreadable"


def test_the_limits_make_a_file_too_big(tmp_path: Path) -> None:
    sources = design_sources(tmp_path, extra=False)
    assert code_of(sources, tmp_path, w=replace(W, max_file_bytes=10)) == "too_big"
    assert code_of(sources, tmp_path, w=replace(W, max_rows=5)) == "too_big"
    assert code_of(sources, tmp_path, w=replace(W, max_columns=3)) == "too_big"
    only_csv = {key: value for key, value in sources.items() if key in ("D1", "D3")}
    assert code_of(only_csv, tmp_path, w=replace(W, max_rows=5)) == "too_big"
    # exactly at a limit is still a design
    assert len(design_of(only_csv, tmp_path, w=replace(W, max_rows=10)).primary.rows) == 10
    assert len(design_of(only_csv, tmp_path, w=replace(W, max_columns=6)).primary.columns) == 6
    book_only = {key: value for key, value in sources.items() if key in ("D1", "D2")}
    assert code_of(book_only, tmp_path, w=replace(W, max_cells=20)) == "too_big"
    assert len(design_of(book_only, tmp_path, w=replace(W, max_cells=67)).primary.rows) == 10
    assert code_of(book_only, tmp_path, w=replace(W, max_cells=66)) == "too_big"


def test_the_context_names_the_sheet_of_the_primary_table(tmp_path: Path) -> None:
    other = [[1, 2, 3, 4, 5.5, 6.5]]
    sheets = [("Runs", runs_cells(design_rows(), raw=False), "A1:J40"), ("Alt", runs_cells(other, raw=False), None)]
    sources = design_sources(tmp_path, extra=False)
    sources["D2"] = write(tmp_path, "D2", "Test_Runs.xlsx", xlsx_bytes(sheets))
    assert design_of(sources, tmp_path).primary.sheet == "Runs"
    named = design_of(sources, tmp_path, context="Use the sheet alt for this question.").primary
    assert (named.sheet, len(named.rows)) == ("Alt", 1)
    assert [item.sheet for item in design_of(sources, tmp_path, context="Only the CSV matters.").tables][:2] == [
        "Runs", "Alt"]
    # a name in the question text is not read: only the Context names a sheet
    assert design_of(sources, tmp_path, text="Use the sheet Alt.").primary.sheet == "Runs"


def test_the_layout_of_a_sheet_has_its_extent_and_its_formatted_empty_cells(tmp_path: Path) -> None:
    design = design_of(design_sources(tmp_path), tmp_path)
    runs, notes, spare = design.sheets
    assert (runs.name, runs.dimension, runs.dimension_text) == ("Runs", (1, 1, 10, 40), "A1:J40")
    assert runs.value_rows == tuple(range(2, 13))
    assert len(runs.values) == 66
    assert runs.styled_rows == frozenset(range(2, 41))
    assert runs.styled_columns == frozenset(range(1, 11))
    assert (notes.name, notes.values, notes.dimension) == ("Notes", frozenset({(1, 1)}), (1, 1, 1, 1))
    assert (spare.name, spare.values, spare.dimension, spare.dimension_text) == ("Spare", frozenset(), None, "")
    assert design.layout_of(design.primary) is runs
    assert design.layout_of(design.copies[0]) is None


def test_the_documents_are_the_text_sources_of_the_question(tmp_path: Path) -> None:
    design = design_of(design_sources(tmp_path), tmp_path)
    assert [(item.key, item.name, item.lines) for item in design.documents] == [
        ("D4", "Test_Guide.txt", tuple(GUIDE_TEXT.splitlines()))]
    assert design.roles("Feature") == ("F1", "F2", "F3", "F4")
    assert design.roles("Target") == ("R1", "R2")


def test_cell_references_and_places() -> None:
    assert split_ref("B7") == (7, 2)
    assert split_ref("AA10") == (10, 27)
    assert split_ref("7B") is None
    assert (load.cell_ref(7, 2), load.column_letters(27), load.column_number("AB")) == ("B7", "AA", 28)


def test_the_places_of_the_rows_cells_header_pointers_and_lines(tmp_path: Path) -> None:
    design = design_of(design_sources(tmp_path), tmp_path)
    book, csv = design.primary, design.copies[0]
    assert load.row_ref(book, book.rows[0]) == load.RowRef("D2", 3, f"row{load.SEP}Runs")
    assert load.header_ref(book) == load.RowRef("D2", 2, f"row{load.SEP}Runs")
    assert load.cell_place(book, book.rows[0], 4) == load.RowRef("D2", None, f"cell{load.SEP}Runs{load.SEP}E3")
    assert load.row_ref(csv, csv.rows[1]) == load.RowRef("D3", 2)
    assert load.header_ref(csv) == load.RowRef("D3", None)
    assert load.cell_place(csv, csv.rows[1], 4) == load.RowRef("D3", 2)
    assert load.pointer_ref("D1", ("a", "0")) == load.RowRef("D1", None, f"ptr{load.SEP}a{load.SEP}0")
    assert load.line_ref("D4", 3) == load.RowRef("D4", 3, "line")
    assert load.sheet_row_ref(design.sheets[0], 5) == load.RowRef("D2", 5, f"row{load.SEP}Runs")
