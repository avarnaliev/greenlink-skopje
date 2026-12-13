"""A synthetic codebook workbook for the linked-tables tests (F03, step 1): built in the test, generic invented names.

The workbook file is called `survey_2019.xlsx`; its first sheet's name holds another year (2021). The sheets:
- "Codes 2021": two title rows, the header on row 3; a field whose "no data" code is 7; a field shared by every table
  (blank table, and a blank field on the row below that continues it); numbers stored as numbers.
- "Codes 2018": the header on row 1 with other header words; a second label for loan/kind code 2 with a version note,
  the code written as text "02"; an upper-case field name.
- "Readme": no header at all.
"""

import io
import zipfile
from xml.sax.saxutils import escape

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"


def _cell(column: int, row: int, value: object) -> str:
    ref = f"{chr(ord('A') + column)}{row}"
    if value is None or value == "":
        return ""
    if isinstance(value, (int, float)):
        return f'<c r="{ref}"><v>{value}</v></c>'
    return f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'


def sheet_xml(rows: dict[int, list[object]]) -> str:
    """The inside of <sheetData>: row number -> cell values from column A (None or "" leaves a gap)."""
    return "".join(f'<row r="{number}">{"".join(_cell(i, number, v) for i, v in enumerate(values))}</row>'
                   for number, values in rows.items())


def workbook(sheets: dict[str, dict[int, list[object]]]) -> bytes:
    """A small .xlsx from {sheet name: {row number: [values]}}; text as inline strings, numbers as numbers."""
    entries = "".join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(sheets, 1))
    rels = "".join(f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="worksheets/sheet{i}.xml"/>'
                   for i in range(1, len(sheets) + 1))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>{entries}</sheets>'
                                            f"</workbook>")
        archive.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{PACKAGE}">{rels}</Relationships>')
        for i, rows in enumerate(sheets.values(), 1):
            archive.writestr(f"xl/worksheets/sheet{i}.xml",
                             f'<worksheet xmlns="{MAIN}"><sheetData>{sheet_xml(rows)}</sheetData></worksheet>')
    return buffer.getvalue()


def workbook_of_xml(sheet_data: str, name: str = "s") -> bytes:
    """A one-sheet .xlsx whose <sheetData> inside is given as it is: for cells in any column (`_cell` stops at Z)."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>'
                                            f'<sheet name="{escape(name)}" sheetId="1" r:id="rId1"/></sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{PACKAGE}"><Relationship Id="rId1" '
                                                       f'Type="{REL}/worksheet" Target="worksheets/sheet1.xml"/>'
                                                       f"</Relationships>")
        archive.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{MAIN}"><sheetData>{sheet_data}</sheetData>'
                                                     f"</worksheet>")
    return buffer.getvalue()


WORKBOOK_NAME = "Survey_2019.xlsx"

SHEETS: dict[str, dict[int, list[object]]] = {
    "Codes 2021": {
        1: ["Code lists, edition 2021"],
        3: ["Table", "Variable", "Code", "Meaning", "Remark"],
        4: ["loan", "kind", 1.0, "Novel"],
        5: ["loan", "kind", 2, "Essay"],
        6: ["loan", "kind", 3, "Poetry"],
        7: ["loan", "return_state", 1, "Overdue"],
        8: ["loan", "return_state", 2, "Returned on time"],
        9: ["loan", "return_state", 7, "Not recorded"],
        10: ["book", "audience", 1, "Children"],
        11: ["book", "audience", 2, "Adults"],
        12: ["", "dow", 1, "Monday"],
        13: ["", "", 2, "Tuesday"],
        14: ["", "dow", 8, "Not applicable"],
    },
    "Codes 2018": {
        1: ["Dataset", "Field", "Value", "Description", "Comment"],
        2: ["loan", "kind", "02", "Essay or article", "version 2018"],
        3: ["loan", "KIND", 4, "Other"],
    },
    "Readme": {
        1: ["Notes about this file"],
        2: ["There are no code lists on this sheet"],
    },
}


def workbook_bytes() -> bytes:
    return workbook(SHEETS)
