import os
import zipfile
from pathlib import Path

import pytest

from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import DataError, load_manifest
from genai_skopje.sheets import note_text, ods_cell, read_cell, xlsx_cell
from genai_skopje.sources import source_path

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"


def build_xlsx(path: Path, sheets: dict[str, str], shared: list[str] | None = None, target_prefix: str = "") -> Path:
    """A tiny .xlsx: each sheet is given as the XML inside <sheetData>; shared holds raw <si> contents."""
    entries = "".join(f'<sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(sheets, 1))
    rels = "".join(f'<Relationship Id="rId{i}" Type="{REL}/worksheet" '
                   f'Target="{target_prefix}worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("xl/workbook.xml",
                         f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>{entries}</sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{PACKAGE}">{rels}</Relationships>')
        if shared is not None:
            items = "".join(f"<si>{s}</si>" for s in shared)
            archive.writestr("xl/sharedStrings.xml", f'<sst xmlns="{MAIN}">{items}</sst>')
        for i, rows in enumerate(sheets.values(), 1):
            archive.writestr(f"xl/worksheets/sheet{i}.xml",
                             f'<worksheet xmlns="{MAIN}"><sheetData>{rows}</sheetData></worksheet>')
    return path


ROWS = ('<row r="2"><c r="B2" s="1"/><c r="C2" t="e"><v>#DIV/0!</v></c></row>'
        '<row r="9"><c r="A9" t="s"><v>1</v></c><c r="AA9"><v>12.5</v></c><c r="AB9" t="n"><v>-3</v></c>'
        '<c r="AC9" t="inlineStr"><is><t>inline</t></is></c><c r="AD9" t="str"><f>A9</f><v>formula</v></c></row>')


@pytest.fixture
def workbook(tmp_path: Path) -> Path:
    return build_xlsx(tmp_path / "book.xlsx", {"Notes": "", "Data": ROWS},
                      shared=["<t>first</t>", "<r><t>Rich </t></r><r><t>text</t></r>"])


@pytest.mark.parametrize("ref, value", [("AA9", 12.5), ("AB9", -3.0), ("aa9", 12.5)])
def test_a_number_is_returned_as_float(workbook: Path, ref: str, value: float) -> None:
    result = xlsx_cell(workbook, "Data", ref)

    assert result == value and isinstance(result, float)


@pytest.mark.parametrize("ref, value", [("A9", "Rich text"), ("AC9", "inline"), ("AD9", "formula"),
                                        ("C2", "#DIV/0!")])
def test_text_is_returned_as_str(workbook: Path, ref: str, value: str) -> None:
    assert xlsx_cell(workbook, "Data", ref) == value


@pytest.mark.parametrize("ref", ["B2", "A2", "ZZ999"], ids=["empty-cell", "absent-cell", "outside-the-used-range"])
def test_an_empty_or_absent_cell_is_none(workbook: Path, ref: str) -> None:
    assert xlsx_cell(workbook, "Data", ref) is None


def test_a_workbook_without_shared_strings_and_an_absolute_target_is_read(tmp_path: Path) -> None:
    path = build_xlsx(tmp_path / "plain.xlsx", {"S": '<row r="1"><c r="A1"><v>7</v></c></row>'}, target_prefix="/xl/")

    assert xlsx_cell(path, "S", "A1") == 7.0


def test_an_unknown_sheet_is_a_data_error(workbook: Path) -> None:
    with pytest.raises(DataError, match="book.xlsx has no sheet 'Missing'.*Notes, Data"):
        xlsx_cell(workbook, "Missing", "A1")


@pytest.mark.parametrize("ref", ["", "A0", "9A", "A1:B2", "ABCD1"])
def test_a_malformed_cell_reference_is_a_value_error(workbook: Path, ref: str) -> None:
    with pytest.raises(ValueError, match="cell reference"):
        xlsx_cell(workbook, "Data", ref)


def test_a_damaged_file_is_a_data_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.xlsx"
    path.write_bytes(b"PK\x03\x04 not really a zip")

    with pytest.raises(DataError, match="broken.xlsx cannot be read"):
        xlsx_cell(path, "Data", "A1")


@pytest.mark.parametrize("parts", [{"xl/workbook.xml": "<not closed"}, {"other.xml": "<a/>"}],
                         ids=["damaged-xml", "missing-part"])
def test_a_workbook_with_a_bad_part_is_a_data_error(tmp_path: Path, parts: dict[str, str]) -> None:
    path = tmp_path / "book.xlsx"
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in parts.items():
            archive.writestr(name, text)

    with pytest.raises(DataError, match="book.xlsx cannot be read"):
        xlsx_cell(path, "Data", "A1")


def test_a_missing_file_is_a_data_error(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="nope.xlsx cannot be read"):
        xlsx_cell(tmp_path / "nope.xlsx", "Data", "A1")


OFFICE = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
TABLE = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
TEXT = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"


def build_ods(path: Path, sheets: dict[str, str]) -> Path:
    """A tiny .ods: each sheet is given as the XML of its rows."""
    tables = "".join(f'<table:table table:name="{name}">{rows}</table:table>' for name, rows in sheets.items())
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("content.xml", f'<office:document-content xmlns:office="{OFFICE}" xmlns:table="{TABLE}" '
                                        f'xmlns:text="{TEXT}"><office:body><office:spreadsheet>{tables}'
                                        '</office:spreadsheet></office:body></office:document-content>')
    return path


def number(value: str, shown: str, kind: str = "float", repeat: int = 1) -> str:
    return (f'<table:table-cell office:value-type="{kind}" office:value="{value}" '
            f'table:number-columns-repeated="{repeat}"><text:p>{shown}</text:p></table:table-cell>')


def text(shown: str) -> str:
    return f'<table:table-cell office:value-type="string"><text:p>{shown}</text:p></table:table-cell>'


ODS_ROWS = (
    # Row 1: A, then B:D repeated, E a marker, F:G a merged cell (G covered), H a percentage, I two paragraphs.
    f'<table:table-header-rows><table:table-row>{number("1", "1")}{number("2", "2.00", repeat=3)}{text("[z]")}'
    f'<table:table-cell table:number-columns-spanned="2" office:value-type="currency" office:value="5">'
    f'<text:p>£5.00</text:p></table:table-cell><table:covered-table-cell/>{number("0.25", "25%", "percentage")}'
    f'<table:table-cell office:value-type="string"><text:p>two</text:p><text:p>lines</text:p></table:table-cell>'
    f'<table:table-cell/>{text("K1")}</table:table-row></table:table-header-rows>'
    # Rows 2:4 repeated, then row 5, then the long empty tail that the spreadsheet programs write.
    f'<table:table-row table:number-rows-repeated="3">{number("9", "9")}</table:table-row>'
    f'<table:table-row>{text("after")}<table:table-cell office:value-type="date" office:date-value="2026-11-15">'
    f'<text:p>15.11.2026</text:p></table:table-cell></table:table-row>'
    '<table:table-row table:number-rows-repeated="1048570"><table:table-cell table:number-columns-repeated="1024"/>'
    '</table:table-row>')


@pytest.fixture
def spreadsheet(tmp_path: Path) -> Path:
    return build_ods(tmp_path / "book.ods", {"Notes": "", "Data": ODS_ROWS})


@pytest.mark.parametrize("ref, cell", [
    ("A1", (1.0, "1")), ("B1", (2.0, "2.00")), ("D1", (2.0, "2.00")), ("E1", (None, "[z]")),
    ("F1", (5.0, "£5.00")), ("G1", (None, "")), ("H1", (0.25, "25%")), ("I1", (None, "two\nlines")),
    ("J1", (None, "")), ("K1", (None, "K1")),
], ids=["first", "repeat-start", "repeat-end", "one-past-repeat", "currency", "covered", "percentage",
        "paragraphs", "empty", "after-empty"])
def test_columns_are_counted_with_repeats_and_covered_cells(spreadsheet: Path, ref: str,
                                                            cell: tuple[float | None, str]) -> None:
    assert ods_cell(spreadsheet, "Data", ref) == cell


@pytest.mark.parametrize("ref, cell", [
    ("A2", (9.0, "9")), ("A4", (9.0, "9")), ("A5", (None, "after")), ("B5", (None, "15.11.2026")),
    ("Z1048575", (None, "")), ("A1048576", (None, "")), ("ZZ1", (None, "")),
], ids=["repeat-start", "repeat-end", "one-past-repeat", "date", "inside-the-tail", "past-every-row",
        "past-every-column"])
def test_rows_are_counted_with_repeats(spreadsheet: Path, ref: str, cell: tuple[float | None, str]) -> None:
    assert ods_cell(spreadsheet, "Data", ref) == cell


def empty(repeat: int) -> str:
    return f'<table:table-cell table:number-columns-repeated="{repeat}"/>'


# Row 1: A:Y empty, Z and AA distinct numbers, AB:AY empty, AZ a number, BA a text (review, 15.11.2026).
WIDE_ROW = (f'<table:table-row>{empty(25)}{number("26", "26")}{number("27", "27")}{empty(24)}{number("52", "52")}'
            f'{text("BA")}</table:table-row>')


@pytest.mark.parametrize("ref, cell", [
    ("Y1", (None, "")), ("Z1", (26.0, "26")), ("AA1", (27.0, "27")), ("AB1", (None, "")), ("AY1", (None, "")),
    ("AZ1", (52.0, "52")), ("BA1", (None, "BA")),
], ids=["Y", "Z", "AA", "AB", "AY", "AZ", "BA"])
def test_columns_past_z_are_counted_with_two_letters(tmp_path: Path, ref: str,
                                                     cell: tuple[float | None, str]) -> None:
    path = build_ods(tmp_path / "wide.ods", {"Data": WIDE_ROW})

    assert ods_cell(path, "Data", ref) == cell


@pytest.mark.parametrize("kind", ["float", "percentage", "currency"])
def test_a_number_cell_without_a_value_is_a_data_error(tmp_path: Path, kind: str) -> None:
    # float(None) used to raise a bare TypeError (review, 15.11.2026).
    row = f'<table:table-row><table:table-cell office:value-type="{kind}"><text:p>1</text:p></table:table-cell>' \
          '</table:table-row>'
    path = build_ods(tmp_path / "book.ods", {"Data": row})

    with pytest.raises(DataError, match="book.ods: A1 in 'Data' is a number cell without a stored value"):
        ods_cell(path, "Data", "A1")


@pytest.mark.parametrize("paragraph, shown", [
    ('a<text:s text:c="3"/>b', "a   b"), ("a<text:s/>b", "a b"), ("a<text:tab/>b", "a\tb"),
    ("a<text:line-break/>b", "a\nb"), ('a<text:span>b<text:s text:c="2"/>c</text:span>d', "ab  cd"),
], ids=["spaces", "one-space", "tab", "line-break", "inside-a-span"])
def test_displayed_text_keeps_spaces_tabs_and_line_breaks(tmp_path: Path, paragraph: str, shown: str) -> None:
    row = f'<table:table-row><table:table-cell office:value-type="string"><text:p>{paragraph}</text:p>' \
          '</table:table-cell></table:table-row>'
    path = build_ods(tmp_path / "book.ods", {"Data": row})

    assert ods_cell(path, "Data", "A1") == (None, shown)


def test_a_bad_space_count_is_a_data_error(tmp_path: Path) -> None:
    row = ('<table:table-row><table:table-cell><text:p>a<text:s text:c="x"/></text:p></table:table-cell>'
           '</table:table-row>')
    path = build_ods(tmp_path / "book.ods", {"Data": row})

    with pytest.raises(DataError, match="book.ods cannot be read"):
        ods_cell(path, "Data", "A1")


def test_an_unknown_ods_sheet_is_a_data_error(spreadsheet: Path) -> None:
    with pytest.raises(DataError, match="book.ods has no sheet 'Missing'.*Notes, Data"):
        ods_cell(spreadsheet, "Missing", "A1")


@pytest.mark.parametrize("content", [b"PK\x03\x04 not a zip", None], ids=["not-a-zip", "no-content-xml"])
def test_a_damaged_ods_file_is_a_data_error(tmp_path: Path, content: bytes | None) -> None:
    path = tmp_path / "broken.ods"
    if content is None:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("mimetype", "application/vnd.oasis.opendocument.spreadsheet")
    else:
        path.write_bytes(content)

    with pytest.raises(DataError, match="broken.ods cannot be read"):
        ods_cell(path, "Data", "A1")


def test_a_malformed_ods_reference_is_a_value_error(spreadsheet: Path) -> None:
    with pytest.raises(ValueError, match="cell reference"):
        ods_cell(spreadsheet, "Data", "H0")


@pytest.mark.parametrize("ref, cell", [("AA9", (12.5, None)), ("A9", (None, "Rich text")), ("B2", (None, None))],
                         ids=["number", "text", "empty"])
def test_read_cell_gives_the_stored_number_or_the_text_of_an_xlsx_cell(workbook: Path, ref: str, cell) -> None:
    assert read_cell(workbook, "Data", ref) == cell


def test_read_cell_gives_stored_and_displayed_of_an_ods_cell(spreadsheet: Path) -> None:
    assert read_cell(spreadsheet, "Data", "H1") == (0.25, "25%")


@pytest.mark.parametrize("path", ["book.xlsx", "book.ods"])
def test_read_cell_refuses_a_malformed_reference_with_a_value_error(workbook: Path, spreadsheet: Path,
                                                                   path: str) -> None:
    with pytest.raises(ValueError, match="'C0' is not a single cell reference"):
        read_cell(workbook if path.endswith(".xlsx") else spreadsheet, "Data", "C0")


NOTES = {"A1": "Note", "B1": "Text", "A2": "1", "B2": "First.", "A3": " 2 ", "B3": None, "A5": "4", "B5": "After."}


@pytest.mark.parametrize("note, text", [(1, "First."), (2, ""), (3, None), (4, None)],
                         ids=["found", "empty-text", "absent", "after-the-first-empty-row"])
def test_a_note_is_found_in_column_a_until_the_first_empty_row(note: int, text: str | None) -> None:
    # The rule of the England bus workbooks (15.11.2026), now over any cell reader, so the workbook readers
    # resolve a Note locator by the same rule as the dev set (package B1b plan, 15.11.2026).
    assert note_text(NOTES.get, note) == text


def train_source(source_id: str) -> Path:
    """A Train source by its manifest ID; never a glob of sources/, which also matches Test files."""
    data = Path(os.environ[ENV_VAR])
    source = load_manifest(data)[source_id]
    assert source.source_set == "Train"
    return source_path(data, source)


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_real_ods_cells_cited_by_train_answers() -> None:
    # A Train answer gives 82.85% and 87.60%: the displayed 1,821/2,198 and 1,851/2,113 (15.11.2026).
    bus01 = train_source("SRC_f9068c4ee468")
    cells = {ref: ods_cell(bus01, "BUS01a", ref) for ref in ("H23", "T23", "H29", "T29")}
    shown = {ref: int(cell[1].replace(",", "")) for ref, cell in cells.items()}

    assert cells["H23"] == (pytest.approx(2197.786121), "2,198")
    assert all(isinstance(cell[0], float) for cell in cells.values())
    assert round(100 * shown["H29"] / shown["H23"], 2) == 82.85
    assert round(100 * shown["T29"] / shown["T23"], 2) == 87.60
    bus04 = train_source("SRC_8512b6d57ce4")
    assert [ods_cell(bus04, "BUS04aii", ref) for ref in ("C26", "D26")] == [(None, "[z]"), (None, "[z]")]
