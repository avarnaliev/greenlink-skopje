"""The OpenDocument spreadsheet reader (package B1b, 15.11.2026): content.xml streamed, a piece per row with a
value, repeated rows and columns counted without unpacking the empty ones."""

import os
import time
import zipfile
from pathlib import Path

import pytest

from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import load_manifest
from genai_skopje.locators import Cell, Note, SheetRow
from genai_skopje.readers import Input, Piece, ReadError
from genai_skopje.readers.ods import ODS, sheet_rows
from genai_skopje.sheets import ods_cell
from genai_skopje.sources import source_path
from readerfixtures import DEFAULTS, settings
from test_sheets import ODS_ROWS, build_ods, number, text

ROW_1 = ("A1: 1\nB1: 2.00 (stored 2)\nC1: 2.00 (stored 2)\nD1: 2.00 (stored 2)\nE1: [z]\nF1: £5.00 (stored 5)\n"
         "H1: 25% (stored 0.25)\nI1: two\nlines\nK1: K1")


def ods(tmp_path: Path, sheets: dict[str, str]) -> bytes:
    return build_ods(tmp_path / "book.ods", sheets).read_bytes()


def pieces(data: bytes, chosen=DEFAULTS) -> list[Piece]:
    return list(ODS.read(Input.from_bytes(data, "book.ods"), chosen))


def texts(data: bytes, chosen=DEFAULTS) -> list[tuple[object, str]]:
    return [(piece.locator, piece.text) for piece in pieces(data, chosen)]


def resolve(data: bytes, locator, chosen=DEFAULTS) -> str | None:
    return ODS.resolve(Input.from_bytes(data, "book.ods"), locator, chosen)


def test_a_piece_per_row_with_a_value_shown_as_displayed_with_the_stored_value_where_it_differs(
        tmp_path: Path) -> None:
    start = time.perf_counter()
    found = pieces(ods(tmp_path, {"Notes": "", "Data": ODS_ROWS}))

    # The 1,048,570 empty rows at the end are counted, never unpacked.
    assert time.perf_counter() - start < 2
    assert [(p.locator, p.text) for p in found] == [
        (SheetRow("Data", 1), ROW_1), (SheetRow("Data", 2), "A2: 9"), (SheetRow("Data", 3), "A3: 9"),
        (SheetRow("Data", 4), "A4: 9"), (SheetRow("Data", 5), "A5: after\nB5: 15.11.2026 (stored 2026-11-15)")]
    assert found[0].fields[:2] == (("A1", 1.0), ("B1", 2.0))
    assert dict(found[4].fields) == {"A5": "after", "B5": "2026-11-15"}


def test_an_annotation_is_not_in_the_text(tmp_path: Path) -> None:
    row = ('<table:table-row><table:table-cell office:value-type="string"><office:annotation>'
           '<text:p>ZZ-NOTE</text:p></office:annotation><text:p>shown</text:p></table:table-cell>'
           '<table:table-cell><office:annotation><text:p>ZZ-NOTE</text:p></office:annotation></table:table-cell>'
           f'{text("B")}</table:table-row>')

    assert texts(ods(tmp_path, {"S": row})) == [(SheetRow("S", 1), "A1: shown\nC1: B")]


def test_an_annotation_inside_a_paragraph_is_not_in_the_text(tmp_path: Path) -> None:
    row = ('<table:table-row><table:table-cell office:value-type="string"><text:p>shown<office:annotation>'
           '<text:p>ZZ-NOTE</text:p></office:annotation> more</text:p></table:table-cell></table:table-row>')

    assert texts(ods(tmp_path, {"S": row})) == [(SheetRow("S", 1), "A1: shown more")]


@pytest.mark.parametrize("value", ["inf", "-INF", "NaN", "1_000", "1e999"])
def test_a_stored_value_that_is_no_finite_xml_number_is_damaged(tmp_path: Path, value: str) -> None:
    row = (f'<table:table-row><table:table-cell office:value-type="float" office:value="{value}"><text:p>1</text:p>'
           '</table:table-cell></table:table-row>')

    with pytest.raises(ReadError, match="book.ods: cell A1 of sheet 1 is a number cell without a stored value") \
            as error:
        pieces(ods(tmp_path, {"S": row}))
    assert error.value.kind == "damaged"


@pytest.mark.parametrize("paragraph, shown", [
    ('a<text:s text:c="3"/>b', "a   b"), ("a<text:s/>b", "a b"), ("a<text:tab/>b", "a\tb"),
    ("a<text:line-break/>b", "a\nb"), ('a<text:span>b<text:s text:c="2"/>c</text:span>d', "ab  cd"),
], ids=["spaces", "one-space", "tab", "line-break", "inside-a-span"])
def test_shown_text_keeps_spaces_tabs_and_line_breaks(tmp_path: Path, paragraph: str, shown: str) -> None:
    row = f"<table:table-row><table:table-cell><text:p>{paragraph}</text:p></table:table-cell></table:table-row>"

    assert texts(ods(tmp_path, {"S": row})) == [(SheetRow("S", 1), f"A1: {shown}")]


def test_a_bad_space_count_is_damaged(tmp_path: Path) -> None:
    row = ('<table:table-row><table:table-cell><text:p>a<text:s text:c="x"/></text:p></table:table-cell>'
           "</table:table-row>")

    with pytest.raises(ReadError, match="book.ods: sheet 1 has a space count that is no number") as error:
        pieces(ods(tmp_path, {"S": row}))
    assert error.value.kind == "damaged"


def test_booleans_and_other_types_keep_their_stored_value(tmp_path: Path) -> None:
    row = ('<table:table-row><table:table-cell office:value-type="boolean" office:boolean-value="true">'
           '<text:p>TRUE</text:p></table:table-cell>'
           '<table:table-cell office:value-type="time" office:time-value="PT14H30M00S"><text:p>14:30</text:p>'
           '</table:table-cell></table:table-row>')

    found = pieces(ods(tmp_path, {"S": row}))

    assert found == [Piece(SheetRow("S", 1), "A1: TRUE\nB1: 14:30 (stored PT14H30M00S)",
                           (("A1", True), ("B1", "PT14H30M00S")))]


@pytest.mark.parametrize("limit, too_large", [(3, False), (2, True)], ids=["at-the-limit", "one-above"])
def test_repeated_rows_with_a_value_are_unpacked_up_to_the_limit(tmp_path: Path, limit: int,
                                                                 too_large: bool) -> None:
    data = ods(tmp_path, {"S": f'<table:table-row table:number-rows-repeated="3">{number("9", "9")}'
                               "</table:table-row>"})
    chosen = settings(max_repeated_rows=limit)
    if not too_large:
        assert [p.locator for p in pieces(data, chosen)] == [SheetRow("S", n) for n in (1, 2, 3)]
        return
    with pytest.raises(ReadError, match="book.ods: sheet 1 repeats a row with a value 3 times, over the limit "
                                        "of 2") as error:
        pieces(data, chosen)
    assert error.value.kind == "too_large"


@pytest.mark.parametrize("limit, too_large", [(3, False), (2, True)], ids=["at-the-limit", "one-above"])
def test_repeated_cells_with_a_value_are_unpacked_up_to_the_limit(tmp_path: Path, limit: int,
                                                                  too_large: bool) -> None:
    data = ods(tmp_path, {"S": f'<table:table-row>{number("2", "2", repeat=3)}</table:table-row>'})
    chosen = settings(max_repeated_columns=limit)
    if not too_large:
        assert texts(data, chosen) == [(SheetRow("S", 1), "A1: 2\nB1: 2\nC1: 2")]
        return
    with pytest.raises(ReadError, match="book.ods: sheet 1 repeats a cell with a value 3 times, over the limit "
                                        "of 2") as error:
        pieces(data, chosen)
    assert error.value.kind == "too_large"


def square(rows: int, columns: int) -> str:
    return f'<table:table-row table:number-rows-repeated="{rows}">{number("2", "2", repeat=columns)}</table:table-row>'


@pytest.mark.parametrize("limit, too_large", [(8, False), (7, True)], ids=["at-the-limit", "one-above"])
def test_the_cells_a_sheet_unpacks_from_repeats_are_limited(tmp_path: Path, limit: int, too_large: bool) -> None:
    # Decision of 15.11.2026: the row and column limits alone let a sheet unpack a million cells per row element.
    # One cell element repeated over 3 columns and 3 rows makes 9 cells, 8 of them from the repeats.
    data = ods(tmp_path, {"S": square(3, 3), "T": square(3, 3)})
    chosen = settings(max_sheet_cells=limit)
    if not too_large:
        assert len(pieces(data, chosen)) == 6
        return
    with pytest.raises(ReadError, match="book.ods: sheet 1 unpacks more than 7 cells from repeats") as error:
        pieces(data, chosen)
    assert error.value.kind == "too_large"


def test_cells_written_one_by_one_are_not_limited(tmp_path: Path) -> None:
    # Only what repeats add is counted: a sheet of plain cells reads whatever its size (review, 15.11.2026).
    rows = f"<table:table-row>{number('1', '1') * 3}</table:table-row>" * 4

    assert len(pieces(ods(tmp_path, {"S": rows}), settings(max_sheet_cells=10))) == 4


def test_a_small_file_that_would_unpack_millions_of_cells_stops_at_the_default_limit(tmp_path: Path) -> None:
    # One row element of two cells, each within the column limit, repeated within the row limit: 2,000,000 cells.
    row = f'<table:table-row table:number-rows-repeated="1000">{number("2", "2", repeat=1000) * 2}</table:table-row>'
    data = ods(tmp_path, {"S": row * 3})
    start = time.perf_counter()

    with pytest.raises(ReadError, match="unpacks more than") as error:
        list(ODS.read(Input.from_bytes(data, "book.ods"), DEFAULTS))

    assert error.value.kind == "too_large" and time.perf_counter() - start < 10
    assert len(data) < 10_000


def test_empty_repeated_cells_are_counted_not_unpacked(tmp_path: Path) -> None:
    row = (f'<table:table-row><table:table-cell table:number-columns-repeated="16000"/>{text("far")}'
           "</table:table-row>")

    assert texts(ods(tmp_path, {"S": row}), settings(max_repeated_columns=1)) == [(SheetRow("S", 1), "WQK1: far")]


@pytest.mark.parametrize("damage, message", [
    ("no-content", "book.ods has no part content.xml"),
    ("bad-xml", "book.ods: content.xml is not well-formed XML"),
    ("number-without-value", "book.ods: cell A1 of sheet 1 is a number cell without a stored value"),
    ("bad-repeat", "book.ods: sheet 1 has a repeat count that is no number"),
])
def test_a_damaged_spreadsheet_is_a_damaged_read_error(tmp_path: Path, damage: str, message: str) -> None:
    path = tmp_path / "book.ods"
    if damage in ("no-content", "bad-xml"):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("mimetype", "application/vnd.oasis.opendocument.spreadsheet")
            if damage == "bad-xml":
                archive.writestr("content.xml", "<office:document-content>ZZ-SECRET")
        data = path.read_bytes()
    else:
        cell = ('<table:table-cell office:value-type="float"><text:p>1</text:p></table:table-cell>'
                if damage == "number-without-value" else
                '<table:table-cell table:number-columns-repeated="ZZ-SECRET"/>')
        data = ods(tmp_path, {"S": f"<table:table-row>{cell}</table:table-row>"})

    with pytest.raises(ReadError, match=message) as error:
        pieces(data)
    assert error.value.kind == "damaged" and "ZZ-SECRET" not in str(error.value)


NOTES = (f"<table:table-row>{text('Notes')}</table:table-row>"
         f"<table:table-row>{number('1', '1')}{text('First note.')}</table:table-row>"
         f"<table:table-row>{number('2', '2')}</table:table-row>")


@pytest.mark.parametrize("locator, found", [
    (Cell("Data", "B1"), "2.00 (stored 2)"), (Cell("Data", "E1"), "[z]"), (Cell("Data", "G1"), None),
    (Cell("Data", "A1048575"), None), (Cell("Other", "A1"), None),
    (SheetRow("Data", 5), "A5: after\nB5: 15.11.2026 (stored 2026-11-15)"), (SheetRow("Data", 6), None),
    (Note("Notes", 1), "First note."), (Note("Notes", 2), ""), (Note("Notes", 3), None),
], ids=["number", "marker", "covered", "in-the-empty-tail", "unknown-sheet", "row", "empty-row", "note",
        "note-without-text", "absent-note"])
def test_cells_rows_and_notes_resolve(tmp_path: Path, locator, found: str | None) -> None:
    assert resolve(ods(tmp_path, {"Notes": NOTES, "Data": ODS_ROWS}), locator) == found


def cell_values(path: Path) -> list[tuple[str, str, object, str]]:
    return [(sheet, cell.ref, cell.stored, cell.shown)
            for sheet, _, cells in sheet_rows(Input.from_path(path), DEFAULTS) for cell in cells]


def compared(path: Path, cells: list[tuple[str, str, object, str]]) -> list[bool]:
    # ods_cell gives the stored value of a number cell only.
    return [ods_cell(path, sheet, ref) == (value if isinstance(value, float) else None, shown)
            for sheet, ref, value, shown in cells]


def test_the_values_are_those_of_ods_cell(tmp_path: Path) -> None:
    path = build_ods(tmp_path / "book.ods", {"Notes": NOTES, "Data": ODS_ROWS})

    checks = compared(path, cell_values(path))

    assert len(checks) == 18 and all(checks)


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
@pytest.mark.parametrize("source_id", ["SRC_f9068c4ee468", "SRC_8512b6d57ce4"])
def test_the_values_of_the_train_spreadsheets_are_those_of_ods_cell(source_id: str) -> None:
    # Counts only: no Train text in the test (CLAUDE.md). Every 25th cell, for time.
    data = Path(os.environ[ENV_VAR])
    source = load_manifest(data)[source_id]
    assert source.source_set == "Train"
    path = source_path(data, source)

    checks = compared(path, cell_values(path)[::25])

    assert len(checks) > 20 and all(checks)
