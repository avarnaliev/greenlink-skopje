"""Reads one stored cell from an .xlsx or .ods workbook with the standard library only.

A cell that is not written in the file, also one outside the sheet's used range, is empty and reads as None: that is
how the spreadsheet programs show it (15.11.2026). A damaged file or an unknown sheet is a DataError, a malformed
cell reference such as "A0" a ValueError.
"""

import re
import zipfile
from collections.abc import Callable
from pathlib import Path
from xml.etree import ElementTree

from genai_skopje.dataset import DataError

_MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_REL_ID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
_PACKAGE = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_XLSX_FOLDER = "xl/"
_OFFICE = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}"
_TABLE = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}"
_TEXT = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
_ODS_CONTENT = "content.xml"
_ODS_CELLS = (f"{_TABLE}table-cell", f"{_TABLE}covered-table-cell")
# A date, time, boolean or text cell has no stored number; its displayed text is still returned.
_ODS_NUMBER_TYPES = ("float", "percentage", "currency")
_ODS_SPACES = f"{_TEXT}s"
_ODS_BREAKS = {f"{_TEXT}tab": "\t", f"{_TEXT}line-break": "\n"}
_CELL_REF = re.compile(r"([A-Z]{1,3})([1-9]\d*)")
_NUMBER_TYPES = (None, "n")


def xlsx_cell(path: Path, sheet: str, ref: str) -> float | str | None:
    """The stored value of one cell: a number as float, text as str (errors such as "#DIV/0!" too), empty as None.

    Not supported (review, 15.11.2026; the one Train .xlsx has none of these): a <c> without an r attribute reads
    as empty, phonetic rPh runs are added to the text, and sharedStrings.xml is read from its fixed path, not found
    through the relationships.
    """
    ref = _normalise(ref)
    try:
        with zipfile.ZipFile(path) as archive:
            target = _xlsx_sheet_part(archive, path, sheet)
            cell = next((c for c in _xml(archive, target).iter(f"{_MAIN}c") if c.get("r") == ref), None)
            if cell is None:
                return None
            kind, value = cell.get("t"), cell.findtext(f"{_MAIN}v")
            if kind == "inlineStr":
                return "".join(t.text or "" for t in cell.iter(f"{_MAIN}t"))
            if value is None:
                return None
            if kind == "s":
                return _shared_strings(archive)[int(value)]
            return float(value) if kind in _NUMBER_TYPES else value
    except (OSError, KeyError, IndexError, ValueError, zipfile.BadZipFile, ElementTree.ParseError) as error:
        raise DataError(f"{path.name} cannot be read as a workbook: {error}") from error


def ods_cell(path: Path, sheet: str, ref: str) -> tuple[float | None, str]:
    """(stored, displayed): the stored number of a numeric cell, else None; the text the cell shows, else ""."""
    row, column = _position(ref)
    try:
        with zipfile.ZipFile(path) as archive:
            content = _xml(archive, _ODS_CONTENT)
        tables = {t.get(f"{_TABLE}name"): t for t in content.iter(f"{_TABLE}table")}
        if sheet not in tables:
            raise DataError(f"{path.name} has no sheet '{sheet}'; it has {', '.join(tables)}.")
        cell = _ods_find(tables[sheet], row, column)
        if cell is None:
            return None, ""
        stored = None
        if cell.get(f"{_OFFICE}value-type") in _ODS_NUMBER_TYPES:
            value = cell.get(f"{_OFFICE}value")
            if value is None:
                raise DataError(f"{path.name}: {ref.upper()} in '{sheet}' is a number cell without a stored value.")
            stored = float(value)
        return stored, "\n".join(_shown(p) for p in cell.findall(f"{_TEXT}p"))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, ElementTree.ParseError) as error:
        raise DataError(f"{path.name} cannot be read as a workbook: {error}") from error


def read_cell(path: Path, sheet: str, ref: str) -> tuple[float | None, str | None]:
    """(stored number or None, displayed text); an .xlsx has no displayed text here, only a stored text. A malformed
    reference is a ValueError. Moved from dev/tools/recipes.py (package B1b, 15.11.2026)."""
    if path.suffix.lower() == ".ods":
        return ods_cell(path, sheet, ref)
    value = xlsx_cell(path, sheet, ref)
    return (value, None) if isinstance(value, float) else (None, value)


def note_text(shown: Callable[[str], str | None], note: int) -> str | None:
    """The text of note N in a notes sheet, read through `shown`, the text a cell reference shows: column A shows
    the number, column B the text. The table ends at the first row with an empty column A, as in the England bus
    workbooks (15.11.2026). Moved from dev/tools/recipes.py, over any cell reader, so the workbook readers resolve a
    Note locator by the same rule (package B1b, 15.11.2026)."""
    row = 1
    while number := shown(f"A{row}"):
        if number.strip() == str(note):
            return shown(f"B{row}") or ""
        row += 1
    return None


def _shown(element: ElementTree.Element) -> str:
    # ODF writes runs of spaces, tabs and line breaks as elements; itertext() would drop them (review, 15.11.2026).
    parts = [element.text or ""]
    for child in element:
        if child.tag == _ODS_SPACES:
            parts.append(" " * int(child.get(f"{_TEXT}c", "1")))
        else:
            parts.append(_ODS_BREAKS.get(child.tag) or _shown(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _ods_find(table: ElementTree.Element, row: int, column: int) -> ElementTree.Element | None:
    # Repeated rows and cells are counted, never unpacked: files end with a million empty rows (15.11.2026).
    first = 1
    for element in table.iter(f"{_TABLE}table-row"):
        after = first + int(element.get(f"{_TABLE}number-rows-repeated", "1"))
        if row < after:
            return _ods_cell_in_row(element, column)
        first = after
    return None


def _ods_cell_in_row(row: ElementTree.Element, column: int) -> ElementTree.Element | None:
    # A covered cell (hidden under a merged one) still takes a column.
    first = 1
    for cell in (c for c in row if c.tag in _ODS_CELLS):
        after = first + int(cell.get(f"{_TABLE}number-columns-repeated", "1"))
        if column < after:
            return cell
        first = after
    return None


def _normalise(ref: str) -> str:
    if not _CELL_REF.fullmatch(ref.upper()):
        raise ValueError(f"'{ref}' is not a single cell reference such as 'AA9'.")
    return ref.upper()


def _position(ref: str) -> tuple[int, int]:
    """1-based (row, column) of a reference: 'AA9' is (9, 27)."""
    letters, digits = _CELL_REF.fullmatch(_normalise(ref)).groups()
    column = 0
    for letter in letters:
        column = column * 26 + ord(letter) - ord("A") + 1
    return int(digits), column


def _xlsx_sheet_part(archive: zipfile.ZipFile, path: Path, sheet: str) -> str:
    sheets = {s.get("name"): s.get(_REL_ID) for s in _xml(archive, "xl/workbook.xml").iter(f"{_MAIN}sheet")}
    if sheet not in sheets:
        raise DataError(f"{path.name} has no sheet '{sheet}'; it has {', '.join(sheets)}.")
    rels = _xml(archive, "xl/_rels/workbook.xml.rels").iter(f"{_PACKAGE}Relationship")
    target = {r.get("Id"): r.get("Target") for r in rels}[sheets[sheet]]
    # Targets are relative to xl/, or absolute inside the package when they start with "/".
    return target[1:] if target.startswith("/") else _XLSX_FOLDER + target


def _shared_strings(archive: zipfile.ZipFile) -> list[str]:
    return ["".join(t.text or "" for t in item.iter(f"{_MAIN}t"))
            for item in _xml(archive, "xl/sharedStrings.xml").iter(f"{_MAIN}si")]


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    return ElementTree.fromstring(archive.read(name))
