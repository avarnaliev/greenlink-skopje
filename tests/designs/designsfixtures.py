"""An invented design for the tests: a variable catalogue (JSON), the same table as a workbook (.xlsx written with zipfile as
minimal SpreadsheetML: shared strings, a declared extent larger than the data, styled empty cells to the right and below, an
empty sheet) and as a CSV in which one target cell differs, and a guide. No name, value or phrase of any real data set.

Layout of the workbook sheet "Runs": the column names are in row 2 (A..F), the ten data rows are 3..12, the declared extent is
A1:J40, the cells G2..J40 and A13..J40 carry a style and no value. The sheet "Notes" has one text cell, "Spare" has no cell.
"""

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from genai_skopje.answering.config import RunSettings, load_run_settings
from genai_skopje.dataset import Question, Source

NAMES = ["F1", "F2", "F3", "F4", "R1", "R2"]
HEADER_ROW, FIRST_ROW = 2, 3
RAW_R1 = "2.4049999999999998"  # stored text of one workbook cell; the float is 2.405
GUIDE_TEXT = ("Reading guide for the runs.\n"
              "The panel angle is varied in steps, and the fin depth and the spacing ratio are crossed with it.\n"
              "Cells below the data are formatting only and carry no meaning.\n"
              "Yield rate is given in kilograms.\n")
ABSTRACT = ("This study varies the panel angle, the fin depth and the spacing ratio to measure a yield rate and a purity "
            "score. The runs form a partial grid of settings.")


def variables() -> list[dict]:
    def one(name, role, kind, description, units=None, missing="no"):
        return {"name": name, "role": role, "type": kind, "description": description, "units": units,
                "missing_values": missing}
    return [one("F1", "Feature", "Whole", "Panel Angle", "degrees"), one("F2", "Feature", "Whole", "Fin Depth"),
            one("F3", "Feature", "Whole", "Spacing Ratio"), one("F4", "Feature", "Whole", "Duct Width"),
            one("R1", "Target", "Real", "Yield Rate", "kg"), one("R2", "Target", "Real", "Purity Score", None, "yes"),
            one("Z9", "ID", "Whole", "Run Identifier"), one("D1", "Other", "Date", "Run Date")]


def catalogue(wrapped: bool = True) -> dict | list:
    if not wrapped:
        return variables()
    return {"code": 1, "payload": {"name": "Test Study", "row_total": 10, "input_total": 4,
                                    "gaps_present": "no", "abstract": ABSTRACT, "variables": variables()}}


def design_rows() -> list[list[float]]:
    """Ten runs: F1 in 0, 10, 20 crossed with F2 in 1, 2 and F3 in 5, 6, without the two runs F1 = 20, F2 = 2; F4 follows F3."""
    rows = []
    for f1, f2, f3 in product((0, 10, 20), (1, 2), (5, 6)):
        if (f1, f2) == (20, 2):
            continue
        rows.append([f1, f2, f3, 7 if f3 == 5 else 8, round(2 + f1 / 10 + 0.5 * f2 + 0.01 * (f3 - 5), 3),
                     round(10 - f1 / 20 + f2 * 0.25, 3)])
    rows[2][4] = 2.405
    rows[5][5] = 9.5
    return rows


@dataclass(frozen=True)
class Raw:
    """A number stored in the workbook as this text."""
    text: str


def _col(number: int) -> str:
    letters = ""
    while number:
        number, rest = divmod(number - 1, 26)
        letters = chr(65 + rest) + letters
    return letters


def sheet_xml(cells: dict[tuple[int, int], object], dimension: str | None, strings: list[str]) -> str:
    rows: dict[int, list[str]] = {}
    for (row, column), value in sorted(cells.items()):
        ref = f"{_col(column)}{row}"
        if value is None:
            xml = f'<c r="{ref}" s="1"/>'
        elif isinstance(value, str):
            strings.append(value)
            xml = f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>'
        elif isinstance(value, bool):
            xml = f'<c r="{ref}" t="b"><v>{int(value)}</v></c>'
        elif isinstance(value, Raw):
            xml = f'<c r="{ref}"><v>{value.text}</v></c>'
        else:
            xml = f'<c r="{ref}"><v>{value!r}</v></c>'
        rows.setdefault(row, []).append(xml)
    body = "".join(f'<row r="{row}">{"".join(items)}</row>' for row, items in rows.items())
    dim = f'<dimension ref="{dimension}"/>' if dimension else ""
    return ('<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"{dim}<sheetData>{body}</sheetData></worksheet>")


def xlsx_bytes(sheets: list[tuple[str, dict[tuple[int, int], object], str | None]]) -> bytes:
    strings: list[str] = []
    parts = [sheet_xml(cells, dimension, strings) for _, cells, dimension in sheets]
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    workbook = (f'<workbook xmlns="{ns_main}" xmlns:r="{ns_rel}"><sheets>'
                + "".join(f'<sheet name="{name}" sheetId="{n}" r:id="rId{n}"/>' for n, (name, _, _) in enumerate(sheets, 1))
                + "</sheets></workbook>")
    count = len(sheets)
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="rId{n}" Type="{ns_rel}/worksheet" Target="worksheets/sheet{n}.xml"/>'
                      for n in range(1, count + 1))
            + f'<Relationship Id="rId{count + 1}" Type="{ns_rel}/sharedStrings" Target="sharedStrings.xml"/>'
            + f'<Relationship Id="rId{count + 2}" Type="{ns_rel}/styles" Target="styles.xml"/></Relationships>')
    shared = (f'<sst xmlns="{ns_main}">' + "".join(f"<si><t>{text}</t></si>" for text in strings) + "</sst>")
    styles = (f'<styleSheet xmlns="{ns_main}"><cellXfs count="2"><xf numFmtId="0"/><xf numFmtId="2"/></cellXfs>'
              "</styleSheet>")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        package.writestr("xl/workbook.xml", workbook)
        package.writestr("xl/_rels/workbook.xml.rels", rels)
        package.writestr("xl/sharedStrings.xml", shared)
        package.writestr("xl/styles.xml", styles)
        for number, xml in enumerate(parts, 1):
            package.writestr(f"xl/worksheets/sheet{number}.xml", xml)
    return out.getvalue()


def runs_cells(rows: list[list[float]], names: list[str] = NAMES, blank_last: bool = False,
               raw: bool = True) -> dict[tuple[int, int], object]:
    cells: dict[tuple[int, int], object] = {}
    for column, name in enumerate(names, 1):
        cells[(HEADER_ROW, column)] = name
    for number, row in enumerate(rows, FIRST_ROW):
        for column, value in enumerate(row, 1):
            cells[(number, column)] = value
    if raw:
        cells[(FIRST_ROW + 2, 5)] = Raw(RAW_R1)
    if blank_last:
        del cells[(FIRST_ROW + len(rows) - 1, 6)]
    for row in range(HEADER_ROW, 41):
        for column in range(7, 11):
            cells.setdefault((row, column), None)
    for row in range(FIRST_ROW + len(rows), 41):
        for column in range(1, 11):
            cells.setdefault((row, column), None)
    return cells


def workbook(rows: list[list[float]] | None = None, **options) -> bytes:
    rows = design_rows() if rows is None else rows
    return xlsx_bytes([("Runs", runs_cells(rows, **options), "A1:J40"), ("Notes", {(1, 1): "Remarks"}, "A1"),
                       ("Spare", {}, None)])


def csv_text(rows: list[list[float]] | None = None, delimiter: str = ",", comma: bool = False,
             names: list[str] = NAMES, plain: bool = False) -> str:
    """The rows as CSV; unless `plain`, the copy of the invented design: R1 of the third row as 2.405 and R2 of the sixth
    row 9.505 (the one cell that differs from the workbook)."""
    rows = design_rows() if rows is None else [list(item) for item in rows]
    lines = [delimiter.join(names)]
    for number, row in enumerate(rows):
        shown = [("2.405" if (number == 2 and index == 4 and not plain) else repr(value) if isinstance(value, float)
                  else str(value)) for index, value in enumerate(row)]
        if number == 5 and not plain:
            shown[5] = "9.505"
        if comma:
            shown = [item.replace(".", ",") for item in shown]
        lines.append(delimiter.join(shown))
    return "\n".join(lines) + "\n"


def write(data_dir: Path, source_id: str, name: str, raw: bytes) -> Source:
    path = data_dir / "sources" / f"{source_id}__{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return Source(source_id, f"sources/{source_id}__{name}", "test", name, "pub", "CC0", len(raw),
                  hashlib.sha256(raw).hexdigest())


def js(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode()


def design_sources(data_dir: Path, *, wrapped: bool = True, book: bool = True, copy: bool = True,
                   guide: bool = True, extra: bool = True) -> dict[str, Source]:
    """The sources by id: D1 the catalogue, D2 the workbook, D3 the CSV copy, D4 the guide; with `extra` also unrelated
    sources of the manifest (a damaged workbook and a second catalogue) that no question lists."""
    out = {"D1": write(data_dir, "D1", "Test_Variables.json", js(catalogue(wrapped)))}
    if book:
        out["D2"] = write(data_dir, "D2", "Test_Runs.xlsx", workbook())
    if copy:
        out["D3"] = write(data_dir, "D3", "Test_Runs.csv", csv_text().encode())
    if guide:
        out["D4"] = write(data_dir, "D4", "Test_Guide.txt", GUIDE_TEXT.encode())
    if extra:
        out["S1"] = write(data_dir, "S1", "Other.xlsx", b"not a workbook")
        out["S2"] = write(data_dir, "S2", "Other.json", js(catalogue()))
    return out


def question(sources: dict[str, Source], text: str = "Tell me about the runs.", context: str = "",
             ids: tuple[str, ...] | None = None) -> Question:
    return Question("q1", "case", "domain", text, context,
                    ids if ids is not None else tuple(item for item in sources if not item.startswith("S")))


def settings(**answering: object) -> RunSettings:
    from dataclasses import replace
    base = load_run_settings(None, {"endpoint": "http://127.0.0.1:11434", "name": "m:3b", "digest": "d" * 64,
                                    "runtime_version": "0.9.1", "retry_wait_seconds": 0})
    return replace(base, answering=replace(base.answering, **{"family_designs": True, **answering}))


def recognize(tmp_path: Path, text: str = "Tell me about the runs.", context: str = "", **options):
    """(sources, recognized) of the invented design with the question `text`."""
    from genai_skopje.designs.provider import DesignsProvider
    sources = design_sources(tmp_path, **options)
    return sources, DesignsProvider().recognize(question(sources, text, context), sources, tmp_path, [], settings())


def facts(rec, kind: str, text: str, limit: int = 30) -> list:
    return rec.facts_for(kind, text, None, limit)


def sentences(rec, kind: str, text: str, limit: int = 30) -> list[str]:
    return [item.sentence for item in facts(rec, kind, text, limit)]
