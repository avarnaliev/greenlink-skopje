"""The .xlsx reader (package B1b, 15.11.2026): a piece per row of each sheet, cited by its real row number."""

import io
import os
import zipfile
from pathlib import Path

import pytest

from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import load_manifest
from genai_skopje.locators import Cell, Note, Row, SheetRow
from genai_skopje.readers import Input, Piece, ReadError
from genai_skopje.readers.xlsx import XLSX, sheet_rows, xml_number
from genai_skopje.sheets import xlsx_cell
from genai_skopje.sources import source_path
from readerfixtures import DEFAULTS, settings

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"


def book(sheets: dict[str, str], shared: list[str] | None = None, shared_path: str | None = "sharedStrings.xml",
         shared_rel: bool = True, styles: str | None = None, workbook_pr: str = "", prefix: str = "") -> bytes:
    """A small .xlsx: each sheet is the XML inside <sheetData>; `shared` holds raw <si> contents, at `shared_path`
    under xl/, found through a relationship unless shared_rel is False. `prefix` writes the main namespace with a
    prefix instead of as the default namespace."""
    p = f"{prefix}:" if prefix else ""
    ns = f'xmlns{":" + prefix if prefix else ""}="{MAIN}"'
    entries = "".join(f'<{p}sheet name="{name}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(sheets, 1))
    rels = [f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1)]
    if shared is not None and shared_rel:
        rels.append(f'<Relationship Id="rIdS" Type="{REL}/sharedStrings" Target="{shared_path}"/>')
    if styles is not None:
        rels.append(f'<Relationship Id="rIdT" Type="{REL}/styles" Target="styles.xml"/>')
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", f'<{p}workbook {ns} xmlns:r="{REL}">{workbook_pr}<{p}sheets>{entries}'
                                            f'</{p}sheets></{p}workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{PACKAGE}">{"".join(rels)}'
                                                       f'</Relationships>')
        if shared is not None:
            items = "".join(f"<{p}si>{s}</{p}si>" for s in shared)
            archive.writestr(f"xl/{shared_path}", f"<{p}sst {ns}>{items}</{p}sst>")
        if styles is not None:
            archive.writestr("xl/styles.xml", f"<{p}styleSheet {ns}>{styles}</{p}styleSheet>")
        for i, rows in enumerate(sheets.values(), 1):
            archive.writestr(f"xl/worksheets/sheet{i}.xml",
                             f"<{p}worksheet {ns}><{p}sheetData>{rows}</{p}sheetData></{p}worksheet>")
    return buffer.getvalue()


ROWS = ('<row r="2"><c r="B2" s="1"/><c r="C2" t="e"><v>#DIV/0!</v></c></row>'
        '<row r="9"><c r="A9" t="s"><v>1</v></c><c r="AA9"><v>12.5</v></c><c r="AB9" t="n"><v>-3</v></c>'
        '<c r="AC9" t="inlineStr"><is><t>inline</t></is></c><c r="AD9" t="str"><f>A9</f><v>formula</v></c>'
        '<c r="AE9" t="b"><v>1</v></c><c r="AF9" t="b"><v>0</v></c></row>')
SHARED = ["<t>first</t>", "<r><t>Rich </t></r><r><t>text</t></r>"]


def pieces(data: bytes, chosen=DEFAULTS) -> list[Piece]:
    return list(XLSX.read(Input.from_bytes(data, "book.xlsx"), chosen))


def texts(data: bytes, chosen=DEFAULTS) -> list[tuple[object, str]]:
    return [(piece.locator, piece.text) for piece in pieces(data, chosen)]


def resolve(data: bytes, locator, chosen=DEFAULTS) -> str | None:
    return XLSX.resolve(Input.from_bytes(data, "book.xlsx"), locator, chosen)


def test_a_piece_per_row_cited_by_its_real_row_number() -> None:
    found = pieces(book({"Notes": "", "Data": ROWS}, SHARED))

    assert [(p.locator, p.text) for p in found] == [
        (SheetRow("Data", 2), "C2: #DIV/0!"),
        (SheetRow("Data", 9), "A9: Rich text\nAA9: 12.5\nAB9: -3\nAC9: inline\nAD9: formula\nAE9: TRUE\nAF9: FALSE")]
    assert found[1].fields == (("A9", "Rich text"), ("AA9", 12.5), ("AB9", -3.0), ("AC9", "inline"),
                               ("AD9", "formula"), ("AE9", True), ("AF9", False))


@pytest.mark.parametrize("shared_path, shared_rel", [("strings/shared.xml", True), ("sharedStrings.xml", False)],
                         ids=["through-the-relationship", "the-fixed-path-without-one"])
def test_shared_strings_are_found_through_the_relationships_or_at_their_usual_path(shared_path: str,
                                                                                   shared_rel: bool) -> None:
    data = book({"S": '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'}, ["<t>found</t>"], shared_path, shared_rel)

    assert texts(data) == [(SheetRow("S", 1), "A1: found")]


def test_phonetic_runs_are_left_out() -> None:
    reading = '<rPh sb="0" eb="1"><t>ZZ-READING</t></rPh>'
    rows = (f'<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="inlineStr"><is><t>inline</t>{reading}</is></c>'
            '</row>')

    assert texts(book({"S": rows}, [f"<t>kanji</t>{reading}"])) == [(SheetRow("S", 1), "A1: kanji\nB1: inline")]


def test_rows_and_cells_without_a_reference_take_the_next_place() -> None:
    rows = ('<row><c><v>1</v></c><c><v>2</v></c></row><row r="5"><c r="C5"><v>3</v></c><c><v>4</v></c></row>'
            '<row><c t="inlineStr"><is><t>x</t></is></c></row>')

    assert texts(book({"S": rows})) == [(SheetRow("S", 1), "A1: 1\nB1: 2"), (SheetRow("S", 5), "C5: 3\nD5: 4"),
                                        (SheetRow("S", 6), "A6: x")]


def test_the_main_namespace_may_have_a_prefix() -> None:
    rows = '<x:row r="1"><x:c r="A1" t="s"><x:v>0</x:v></x:c></x:row>'

    assert texts(book({"S": rows}, ["<x:t>found</x:t>"], prefix="x")) == [(SheetRow("S", 1), "A1: found")]


def test_an_empty_sheet_or_an_empty_row_gives_no_piece() -> None:
    assert pieces(book({"Empty": "", "Blank": '<row r="1"><c r="A1" s="2"/></row>'})) == []


@pytest.mark.parametrize("damage, message", [
    ("no-sheet-part", "book.xlsx has no part xl/worksheets/sheet1.xml"),
    ("bad-sheet-xml", "book.xlsx: xl/worksheets/sheet1.xml is not well-formed XML"),
    ("bad-shared-index", "book.xlsx: cell A1 of sheet 1 names shared string 5 of 1"),
    ("bad-number", "book.xlsx: cell A1 of sheet 1 holds no number"),
    ("bad-reference", "book.xlsx: sheet 1 has a cell reference that is no cell"),
    ("no-workbook-relationships", "book.xlsx has no part xl/_rels/workbook.xml.rels"),
], ids=["no-sheet-part", "bad-sheet-xml", "bad-shared-index", "bad-number", "bad-reference",
        "no-workbook-relationships"])
def test_a_damaged_workbook_is_a_damaged_read_error(damage: str, message: str) -> None:
    rows = {"bad-shared-index": '<row r="1"><c r="A1" t="s"><v>5</v></c></row>',
            "bad-number": '<row r="1"><c r="A1"><v>ZZ-SECRET</v></c></row>',
            "bad-reference": '<row r="1"><c r="ZZ-SECRET"><v>1</v></c></row>'}.get(damage, "")
    data = book({"S": rows}, ["<t>x</t>"])
    if damage in ("no-sheet-part", "bad-sheet-xml", "no-workbook-relationships"):
        data = rezipped(data, {"no-sheet-part": {"xl/worksheets/sheet1.xml": None},
                               "bad-sheet-xml": {"xl/worksheets/sheet1.xml": b"<worksheet>"},
                               "no-workbook-relationships": {"xl/_rels/workbook.xml.rels": None}}[damage])

    with pytest.raises(ReadError, match=message) as error:
        pieces(data)
    assert error.value.kind == "damaged" and "ZZ-SECRET" not in str(error.value)


@pytest.mark.parametrize("value", ["inf", "-inf", "NaN", "nan", "1_000", "1e999", "0x10", "٣", "1١.5",
                                   "1e٢"])
@pytest.mark.parametrize("style", ["", ' s="1"'], ids=["general", "date-format"])
def test_a_stored_value_that_is_no_finite_xml_number_is_damaged(value: str, style: str) -> None:
    styles = '<cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="14"/></cellXfs>'
    rows = f'<row r="1"><c r="A1"{style}><v>{value}</v></c></row>'

    with pytest.raises(ReadError, match="book.xlsx: cell A1 of sheet 1 holds no number") as error:
        pieces(book({"S": rows}, styles=styles))
    assert error.value.kind == "damaged"


@pytest.mark.parametrize("value", ["٣", "３", "1١"], ids=["arabic-indic", "fullwidth", "mixed"])
def test_digits_other_than_ascii_are_no_xml_number(value: str) -> None:
    # Python's float() and \d read any Unicode digit; an XML number has ASCII digits only (review, 15.11.2026).
    assert xml_number(value) is None


NO_BREAK_SPACE = chr(0xA0)


def test_only_xml_white_space_around_a_number_is_left_out() -> None:
    # Guard (review round 3, 16.11.2026): str.strip() would also take a no-break space away; XML white space is
    # only space, tab, carriage return and line feed.
    assert (xml_number(" 1 "), xml_number("\t2\n")) == (1.0, 2.0)
    assert xml_number(f"{NO_BREAK_SPACE}3") is None
    with pytest.raises(ReadError, match="book.xlsx: cell A1 of sheet 1 holds no number") as error:
        pieces(book({"S": f'<row r="1"><c r="A1"><v>{NO_BREAK_SPACE}3</v></c></row>'}))
    assert error.value.kind == "damaged"


@pytest.mark.parametrize("value", [" 12.5 ", "+1.25E1", ".5", "5."])
def test_every_form_of_an_xml_number_is_read(value: str) -> None:
    assert pieces(book({"S": f'<row r="1"><c r="A1"><v>{value}</v></c></row>'}))[0].fields == (
        ("A1", float(value)),)


@pytest.mark.parametrize("cell", ['<c r="A1"><v></v></c>', '<c r="A1"><v/></c>', '<c r="A1" t="s"><v/></c>',
                                  '<c r="A1" t="b"><v/></c>'], ids=["empty", "self-closing", "shared", "boolean"])
def test_an_empty_value_is_an_empty_cell(cell: str) -> None:
    rows = f'<row r="1">{cell}<c r="B1"><v>2</v></c></row>'

    assert texts(book({"S": rows}, ["<t>x</t>"])) == [(SheetRow("S", 1), "B1: 2")]


def rezipped(data: bytes, changes: dict[str, bytes | None]) -> bytes:
    """The package with some parts replaced, or left out where the change is None."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(buffer, "w") as target:
        for name in source.namelist():
            if name not in changes:
                target.writestr(name, source.read(name))
            elif changes[name] is not None:
                target.writestr(name, changes[name])
    return buffer.getvalue()


@pytest.mark.parametrize("damage, message", [
    ("uncitable-sheet-name", "book.xlsx has a sheet whose name cannot be cited"),
    ("sheet-without-relationship", "book.xlsx names a sheet part that is not in its relationships"),
    ("bad-row-number", "book.xlsx: sheet 1 has a row number that is no number"),
])
def test_a_workbook_with_a_bad_sheet_entry_is_damaged(damage: str, message: str) -> None:
    rows = '<row r="1"><c r="A1"><v>1</v></c></row>'
    if damage == "uncitable-sheet-name":
        data = book({"|": rows})
    elif damage == "bad-row-number":
        data = book({"S": '<row r="0"><c r="A1"><v>1</v></c></row>'})
    else:
        data = rezipped(book({"S": rows}), {"xl/_rels/workbook.xml.rels": (
            f'<Relationships xmlns="{PACKAGE}"><Relationship Id="rId9" Type="{REL}/worksheet" '
            'Target="worksheets/sheet1.xml"/></Relationships>').encode()})

    with pytest.raises(ReadError, match=message) as error:
        pieces(data)
    assert error.value.kind == "damaged"


def test_an_external_relationship_is_not_a_part() -> None:
    data = rezipped(book({"S": '<row r="1"><c r="A1" t="s"><v>0</v></c></row>'}, ["<t>x</t>"]),
                    {"xl/_rels/workbook.xml.rels": (
                        f'<Relationships xmlns="{PACKAGE}"><Relationship Id="rId1" Type="{REL}/worksheet" '
                        'Target="worksheets/sheet1.xml"/><Relationship Id="rIdS" Type="{REL}/sharedStrings" '
                        'Target="https://example.org/strings.xml" TargetMode="External"/></Relationships>').encode()})

    # The external target is left out; the shared strings are found at their usual path.
    assert texts(data) == [(SheetRow("S", 1), "A1: x")]


def test_a_built_in_format_that_is_not_shown_keeps_the_stored_value() -> None:
    styles = '<cellXfs count="1"><xf numFmtId="5"/></cellXfs>'

    assert texts(book({"S": '<row r="1"><c r="A1" s="0"><v>2.5</v></c></row>'}, styles=styles)) == [
        (SheetRow("S", 1), "A1: 2.5 (format not shown)")]


def test_a_locator_of_another_form_is_not_in_a_workbook() -> None:
    assert resolve(book({"Data": ROWS}, SHARED), Row(9)) is None


def test_a_long_row_is_split_and_its_fields_go_with_the_first_piece() -> None:
    rows = '<row r="3">' + "".join(f'<c r="{c}3" t="inlineStr"><is><t>{c * 20}</t></is></c>' for c in "ABC") + "</row>"

    found = pieces(book({"S": rows}), settings(max_chunk_chars=30))

    assert {p.locator for p in found} == {SheetRow("S", 3)}
    assert "".join(p.text for p in found) == "\n".join(f"{c}3: {c * 20}" for c in "ABC")
    assert all(len(p.text) <= 30 for p in found)
    assert len(found[0].fields) == 3 and all(p.fields == () for p in found[1:])


@pytest.mark.parametrize("name, cited", [
    ("a|b\nc ", "a b c"), (" Sheet ", "Sheet"),
], ids=["bar-and-line-break", "edge-spaces"])
def test_a_sheet_name_that_would_break_an_evidence_line_is_normalised(name: str, cited: str) -> None:
    rows = '<row r="1"><c r="A1"><v>1</v></c></row>'
    data = book({name.replace("\n", "&#10;"): rows})

    assert texts(data) == [(SheetRow(cited, 1), "A1: 1")]
    assert resolve(data, Cell(cited, "A1")) == "1"


def test_two_sheets_with_one_normalised_name_resolve_to_the_first() -> None:
    data = book({"a|b": '<row r="1"><c r="A1"><v>1</v></c></row>', "a b": '<row r="1"><c r="A1"><v>2</v></c></row>'})

    assert resolve(data, Cell("a b", "A1")) == "1"


@pytest.mark.parametrize("name", ["Totals, 2024", "a=b", "/x"])
def test_a_sheet_name_that_cannot_cite_a_row_cites_the_first_filled_cell(name: str) -> None:
    rows = '<row r="4"><c r="B4"><v>1</v></c><c r="C4"><v>2</v></c></row>'
    data = book({name: rows})

    assert texts(data) == [(Cell(name, "B4"), "B4: 1\nC4: 2")]
    assert resolve(data, Cell(name, "B4")) == "1"


NOTES = ('<row r="1"><c r="A1" t="inlineStr"><is><t>Notes</t></is></c></row>'
         '<row r="2"><c r="A2"><v>1</v></c><c r="B2" t="inlineStr"><is><t>First note.</t></is></c></row>'
         '<row r="3"><c r="A3"><v>2</v></c></row>')


@pytest.mark.parametrize("locator, text", [
    (Cell("Data", "AA9"), "12.5"), (Cell("Data", "A9"), "Rich text"), (Cell("Data", "B2"), None),
    (Cell("Data", "Z99"), None), (Cell("Other", "A1"), None),
    (SheetRow("Data", 9), "A9: Rich text\nAA9: 12.5\nAB9: -3\nAC9: inline\nAD9: formula\nAE9: TRUE\nAF9: FALSE"),
    (SheetRow("Data", 3), None),
    (Note("Notes", 1), "First note."), (Note("Notes", 2), ""), (Note("Notes", 3), None), (Note("Data", 1), None),
], ids=["number", "shared-text", "empty-cell", "absent-cell", "unknown-sheet", "row", "absent-row", "note",
        "note-without-text", "absent-note", "no-notes-table"])
def test_cells_rows_and_notes_resolve(locator, text: str | None) -> None:
    assert resolve(book({"Notes": NOTES, "Data": ROWS}, SHARED), locator) == text


def test_a_resolved_row_is_cut_at_the_chunk_limit() -> None:
    assert resolve(book({"Data": ROWS}, SHARED), SheetRow("Data", 9), settings(max_chunk_chars=8)) == "A9: Rich"


STYLES = ('<numFmts count="2"><numFmt numFmtId="164" formatCode="#,##0.0"/>'
          '<numFmt numFmtId="165" formatCode="0.0;[Red]-0.0"/></numFmts>'
          '<cellXfs count="5"><xf numFmtId="0"/><xf numFmtId="3"/><xf numFmtId="164"/><xf numFmtId="165"/>'
          '<xf numFmtId="10"/></cellXfs>')
SHOWN = ('<row r="5"><c r="B5" s="1"><v>2197.786121</v></c><c r="C5" s="2"><v>2197.786121</v></c>'
         '<c r="D5" s="3"><v>2197.786121</v></c><c r="E5" s="0"><v>12.5</v></c><c r="F5" s="4"><v>0.25</v></c>'
         '<c r="G5"><v>0.30000000000000004</v></c><c r="H5" s="1" t="inlineStr"><is><t>text</t></is></c></row>')


def test_numbers_show_as_their_format_with_the_stored_value_where_it_differs() -> None:
    found = pieces(book({"S": SHOWN}, styles=STYLES))

    assert [(p.locator, p.text) for p in found] == [(SheetRow("S", 5), "\n".join([
        "B5: 2,198 (stored 2197.786121)", "C5: 2,197.8 (stored 2197.786121)",
        "D5: 2197.786121 (format not shown)", "E5: 12.5", "F5: 25.00% (stored 0.25)",
        "G5: 0.3 (stored 0.30000000000000004)", "H5: text"]))]
    assert found[0].fields[0] == ("B5", 2197.786121)
    assert XLSX.version >= 2


def test_a_cell_resolves_to_its_shown_text() -> None:
    assert resolve(book({"S": SHOWN}, styles=STYLES), Cell("S", "B5")) == "2,198 (stored 2197.786121)"


def test_without_styles_every_number_is_general() -> None:
    rows = '<row r="1"><c r="A1" s="3"><v>0.30000000000000004</v></c><c r="B1"><v>12345678901234</v></c></row>'

    assert texts(book({"S": rows})) == [(SheetRow("S", 1), "A1: 0.3 (stored 0.30000000000000004)\n"
                                                           "B1: 1.2345678901E+13 (stored 12345678901234)")]


def test_styles_at_their_usual_path_without_a_relationship_are_read() -> None:
    data = rezipped(book({"S": SHOWN}, styles=STYLES), {"xl/_rels/workbook.xml.rels": (
        f'<Relationships xmlns="{PACKAGE}"><Relationship Id="rId1" Type="{REL}/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>').encode()})

    assert texts(data)[0][1].startswith("B5: 2,198 (stored 2197.786121)")


def test_a_style_that_is_not_in_the_styles_is_damaged() -> None:
    rows = '<row r="1"><c r="A1" s="9"><v>1</v></c></row>'

    with pytest.raises(ReadError, match="book.xlsx: cell A1 of sheet 1 names style 9 of 5") as error:
        pieces(book({"S": rows}, styles=STYLES))
    assert error.value.kind == "damaged"


DATE_STYLES = ('<numFmts count="1"><numFmt numFmtId="164" formatCode="dd/mm/yyyy hh:mm"/></numFmts>'
               '<cellXfs count="3"><xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="164"/></cellXfs>')


@pytest.mark.parametrize("workbook_pr, value, shown", [
    ("", "46196", "2026-06-23 (stored 46196)"), ('<workbookPr date1904="1"/>', "44734", "2026-06-23 (stored 44734)"),
    ('<workbookPr date1904="true"/>', "44734", "2026-06-23 (stored 44734)"),
    ("", "-1", "-1 (date out of range)"),
], ids=["1900", "1904", "1904-as-true", "out-of-range"])
def test_dates_show_as_iso_text_in_the_date_system_of_the_workbook(workbook_pr: str, value: str, shown: str) -> None:
    rows = (f'<row r="1"><c r="A1" s="1"><v>{value}</v></c><c r="B1" s="2"><v>{float(value) + 0.6041666666666666}'
            '</v></c></row>')

    found = texts(book({"S": rows}, styles=DATE_STYLES, workbook_pr=workbook_pr))

    assert found[0][1].split("\n")[0] == f"A1: {shown}"
    if not shown.endswith("(date out of range)"):
        assert found[0][1].split("\n")[1].startswith("B1: 2026-06-23 14:30:00 (stored ")
    assert XLSX.version >= 3


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_every_number_format_of_the_train_workbook_is_shown() -> None:
    # Counts only: no Train text in the test (CLAUDE.md).
    data = Path(os.environ[ENV_VAR])
    path = source_path(data, load_manifest(data)["SRC_d0ba40e73d2c"])

    cells = [cell for _, _, row in sheet_rows(Input.from_path(path), DEFAULTS) for cell in row]

    assert sum(isinstance(cell.stored, float) for cell in cells) > 50
    assert sum("(format not shown)" in cell.text for cell in cells) == 0


def stored(value: object) -> object:
    # xlsx_cell gives booleans as their stored text "1" or "0".
    return str(int(value)) if isinstance(value, bool) else value


def test_the_stored_values_are_those_of_xlsx_cell(tmp_path: Path) -> None:
    path = tmp_path / "book.xlsx"
    path.write_bytes(book({"Notes": NOTES, "Data": ROWS}, SHARED))

    compared = [(stored(value), xlsx_cell(path, sheet, ref))
                for sheet, _, cells in sheet_rows(Input.from_path(path), DEFAULTS)
                for ref, value in ((cell.ref, cell.stored) for cell in cells)]

    assert len(compared) == 12
    assert all(ours == theirs for ours, theirs in compared)


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_the_stored_values_of_the_train_workbook_are_those_of_xlsx_cell() -> None:
    # Counts only: no Train text in the test (CLAUDE.md). Every 7th cell, for time.
    data = Path(os.environ[ENV_VAR])
    source = load_manifest(data)["SRC_d0ba40e73d2c"]
    assert source.source_set == "Train"
    path = source_path(data, source)

    cells = [(sheet, ref, value) for sheet, _, row in sheet_rows(Input.from_path(path), DEFAULTS)
             for ref, value in ((cell.ref, cell.stored) for cell in row)]
    sample = cells[::7]
    differ = sum(stored(value) != xlsx_cell(path, sheet, ref) for sheet, ref, value in sample)

    assert len(sample) > 50 and differ == 0
