"""Invented files for the tests of the period-series family: canal-operations workbooks written with zipfile and
minimal XML, a data dictionary PDF, a four-resource catalogue record and a guide. Nothing here mirrors a real dataset."""

import io
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from answering.answerfixtures import run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.locators import Line
from genai_skopje.readers import Chunk, Piece
from genai_skopje.retrieval.guides import Guide
from genai_skopje.series.load import Loaded, clear_cache, load
from packing.packingfixtures import data_folder
from pdffixtures import text_pdf

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE = "http://schemas.openxmlformats.org/package/2006/relationships"

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

HEADER_A = [
    "Fiscal term", "Active sluices", "Delivered volume (ML)", "Seepage fraction (%)",
    "Intake volume (ML)", "Annual growth (%)", "Pump efficiency", "Turbine head",
]
ROWS_A = [
    ["2041/2042", 40, 180, 0.10, 200, 0.05, None, 50],
    ["2042/2043", 44, 198, 0.10, 220, 0.10, 0.80, 50],
    ["2043/2044", 50, 176, 0.12, 200, 0.0, 0.82, 60],
    ["2044/2045", 60, 217.8, 0.10, 242, 0.21, 0.85, 60],
    ["2045/2046", 62, 200, 0.0476, 210, -0.1322, 0.90, 70],
    ["2046/2047", 64, 240, 0.20, 300, 0.4286, 0.95, 70],
    ["2047/2048", 66, 320, 0.0588, 340, 0.1333, 0.99, 80],
]
HEADER_B = ["Cycle", "Vessel transits"]
ROWS_B = [["42/43", 20], ["43/44", 22], ["44/45", 24], ["45/46", 26], ["46/47", 28], ["47/48", 30]]

DICTIONARY_LINES = [
    "Field name Field type",
    "Active sluices numeric Operating gates counted once per fiscal term.",
    "Delivered volume (ML) numeric Water delivered to irrigation channels in megalitres.",
    "Seepage fraction (%) numeric Share of canal water lost before reaching channels.",
    "Intake volume (ML) numeric Water drawn into the canal at the main weir.",
    "Annual growth (%) numeric Growth of intake volume against the prior term.",
    "Pump efficiency numeric Mechanical efficiency as a fraction. (value x 100 = percent)",
    "Turbine head numeric Hydraulic head (kPa).",
]
CATALOGUE = {"result": {
    "title": "Canal operations registry",
    "notes": "Rebates apply only when a depot stores at most 250 kL per week.",
    "resources": [
        {"name": "Canal flow ledger", "description": "Annual canal flow measurements.", "format": "XLSX",
         "url": "http://example.test/files/canal-flow-ledger.xlsx"},
        {"name": "Lock passages", "description": "Vessel counts at the canal lock.", "format": "XLSX",
         "url": "http://example.test/files/lock-passages.xlsx"},
        {"name": "Dredging invoices", "description": "Contractor charges per cubic metre dredged.", "format": "XLSX",
         "url": "http://example.test/files/dredging-invoices.xlsx"},
        {"name": "Hydrology handbook", "description": "Gauge calibration manual.", "format": "PDF",
         "url": "http://example.test/files/hydrology-handbook.pdf"},
    ]}}
GUIDE_LINES = ["Each line of the flow ledger records one fiscal term.", "Seepage is logged at the main weir."]


def cell(ref: str, value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return f'<c r="{ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
    return f'<c r="{ref}"><v>{value!r}</v></c>'


def sheet_xml(rows: list[list[object]], dimension: str | None, first_row: int = 1, empty_after: int = 0) -> str:
    body = []
    row = first_row
    for values in rows:
        body.append(f'<row r="{row}">' + "".join(cell(f"{LETTERS[i]}{row}", v) for i, v in enumerate(values)) + "</row>")
        row += 1
    for extra in range(empty_after):
        body.append(f'<row r="{row + extra}"/>')
    dim = f'<dimension ref="{dimension}"/>' if dimension else ""
    return f'<worksheet xmlns="{MAIN}">{dim}<sheetData>{"".join(body)}</sheetData></worksheet>'


def workbook(sheets: dict[str, str]) -> bytes:
    """A workbook of the sheets {name: sheet XML}."""
    entries = "".join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(sheets, 1))
    rels = "".join(f'<Relationship Id="rId{i}" Type="{REL}/worksheet" Target="worksheets/sheet{i}.xml"/>'
                   for i in range(1, len(sheets) + 1))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{MAIN}" xmlns:r="{REL}"><sheets>{entries}</sheets>'
                                            f'</workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{PACKAGE}">{rels}</Relationships>')
        for i, xml in enumerate(sheets.values(), 1):
            archive.writestr(f"xl/worksheets/sheet{i}.xml", xml)
    return buffer.getvalue()


def simple_book(header: list[object], rows: list[list[object]], dimension: str | None = None, empty_after: int = 0,
                name: str = "Flows") -> bytes:
    return workbook({name: sheet_xml([header, *rows], dimension, empty_after=empty_after)})


def files() -> dict[str, tuple[str, bytes]]:
    last_a = 1 + len(ROWS_A)
    return {
        "S_A": ("canal-flow-ledger.xlsx", simple_book(HEADER_A, ROWS_A, f"A1:H{last_a + 3}", empty_after=3)),
        "S_B": ("lock-passages.xlsx", simple_book(HEADER_B, ROWS_B, "A1:B7", name="Locks")),
        "S_D": ("canal-dictionary.pdf", text_pdf([DICTIONARY_LINES])),
        "S_C": ("registry.json", json.dumps(CATALOGUE).encode("utf-8")),
        "S_G": ("NotesGuide.txt", "\n".join(GUIDE_LINES).encode("utf-8")),
    }


def sources(tmp_path: Path, extra: dict[str, tuple[str, bytes]] | None = None) -> tuple[Path, dict[str, Source]]:
    return data_folder(tmp_path, {**files(), **(extra or {})})


def guide_of(source: Source, lines: list[str] = GUIDE_LINES) -> Guide:
    chunks = tuple(Chunk(source.source_id, source.original_file, Piece(Line(number), text))
                   for number, text in enumerate(lines, 1))
    return Guide(source.source_id, source.original_file, True, chunks)


def readers():
    return run_settings().readers


def loaded(tmp_path: Path, extra: dict[str, tuple[str, bytes]] | None = None) -> tuple[Loaded, Path, dict[str, Source]]:
    clear_cache()
    data, found = sources(tmp_path, extra)
    keep = {key: item for key, item in found.items() if key != "S_G"}
    return load(keep, data, readers()), data, found


def question(text: str, ids: tuple[str, ...] = ("S_A", "S_B", "S_D", "S_C", "S_G")) -> Question:
    return Question("q1", "case", "domain", text, "", ids)
