"""Helpers for the workbook catalogue tests (#683, 19.11.2026): invented .xlsx and .ods builders and data folders.
No binary file is kept in the repository, and no real challenge file is touched."""

import hashlib
import io
import zipfile
from dataclasses import replace
from pathlib import Path
from xml.sax.saxutils import escape

from conftest import MANIFEST_COLUMNS, manifest_row, write_csv
from genai_skopje.config import ReaderSettings, load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.readers.xlsx import column_letters, column_number
from genai_skopje.tools.config import ToolSettings, load_tool_settings

SETTINGS = load_tool_settings()
READERS = load_reader_settings()

_XLSX_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_XLSX_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_XLSX_PKG = "http://schemas.openxmlformats.org/package/2006/relationships"
_ODS_MIMETYPE = b"application/vnd.oasis.opendocument.spreadsheet"
_ODS_NS = ('xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
           'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
           'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"')


def settings(**changes: object) -> ToolSettings:
    return replace(SETTINGS, **changes)


def reader_settings(**changes: object) -> ReaderSettings:
    return replace(READERS, **changes)


def _row_mapping(row_spec: list[object] | dict[str | int, object]) -> dict[int, object]:
    if isinstance(row_spec, dict):
        mapped = {col if isinstance(col, int) else column_number(col): val for col, val in row_spec.items()}
        return {col: val for col, val in sorted(mapped.items()) if val is not None}
    return {col: val for col, val in enumerate(row_spec, 1) if val is not None}


def _xlsx_cell(ref: str, value: object, custom_formats: dict[str, int]) -> str:
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str):
        raw, code = value
        if code not in custom_formats:
            custom_formats[code] = 164 + len(custom_formats)
        style = custom_formats[code] - 163
        return f'<c r="{ref}" s="{style}"><v>{raw!r}</v></c>'
    if isinstance(value, bool):
        return f'<c r="{ref}" t="b"><v>{int(value)}</v></c>'
    if isinstance(value, (int, float)):
        return f'<c r="{ref}"><v>{value!r}</v></c>'
    return f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(str(value))}</t></is></c>'


def make_xlsx(sheets: dict[str, dict[int, list[object] | dict[str | int, object]]],
              *, merges: dict[str, list[str]] | None = None) -> bytes:
    """Builds an invented .xlsx workbook from {sheet: {row_1based: row_values}} and optional {sheet: ['B1:D1']}."""
    merges = merges or {}
    custom_formats: dict[str, int] = {}
    sheet_xmls: list[str] = []
    for name, rows in sheets.items():
        row_xml = []
        for row_num in sorted(rows):
            cells = _row_mapping(rows[row_num])
            if not cells:
                continue
            inner = "".join(_xlsx_cell(f"{column_letters(col)}{row_num}", val, custom_formats)
                            for col, val in cells.items())
            row_xml.append(f'<row r="{row_num}">{inner}</row>')
        merge_refs = merges.get(name, ())
        merge_xml = (f'<mergeCells count="{len(merge_refs)}">'
                     + "".join(f'<mergeCell ref="{escape(ref)}"/>' for ref in merge_refs)
                     + "</mergeCells>") if merge_refs else ""
        sheet_xmls.append(f'<worksheet xmlns="{_XLSX_MAIN}"><sheetData>{"".join(row_xml)}</sheetData>'
                          f'{merge_xml}</worksheet>')
    entries = "".join(f'<sheet name="{escape(name)}" sheetId="{idx}" r:id="rId{idx}"/>'
                      for idx, name in enumerate(sheets, 1))
    rels = [f'<Relationship Id="rId{idx}" Type="{_XLSX_REL}/worksheet" Target="worksheets/sheet{idx}.xml"/>'
            for idx in range(1, len(sheets) + 1)]
    if custom_formats:
        rels.append(f'<Relationship Id="rIdStyles" Type="{_XLSX_REL}/styles" Target="styles.xml"/>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml",
                         f'<workbook xmlns="{_XLSX_MAIN}" xmlns:r="{_XLSX_REL}"><sheets>{entries}</sheets></workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels",
                         f'<Relationships xmlns="{_XLSX_PKG}">{"".join(rels)}</Relationships>')
        if custom_formats:
            num_fmts = "".join(f'<numFmt numFmtId="{fmt_id}" formatCode="{escape(code)}"/>'
                               for code, fmt_id in custom_formats.items())
            xfs = '<xf numFmtId="0"/>' + "".join(f'<xf numFmtId="{fmt_id}"/>' for fmt_id in custom_formats.values())
            archive.writestr("xl/styles.xml",
                             f'<styleSheet xmlns="{_XLSX_MAIN}">'
                             f'<numFmts count="{len(custom_formats)}">{num_fmts}</numFmts>'
                             f'<cellXfs count="{1 + len(custom_formats)}">{xfs}</cellXfs>'
                             f'</styleSheet>')
        for idx, xml in enumerate(sheet_xmls, 1):
            archive.writestr(f"xl/worksheets/sheet{idx}.xml", xml)
    return buf.getvalue()


def _ods_cell(val: object, span: tuple[int, int] | None = None) -> str:
    extra = ""
    if span is not None:
        col_span, row_span = span
        if col_span > 1:
            extra += f' table:number-columns-spanned="{col_span}"'
        if row_span > 1:
            extra += f' table:number-rows-spanned="{row_span}"'
    if val is None:
        return f"<table:table-cell{extra}/>"
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], str):
        raw, shown = val
        return (f'<table:table-cell office:value-type="float" office:value="{raw!r}"{extra}>'
                f'<text:p>{escape(shown)}</text:p></table:table-cell>')
    if isinstance(val, bool):
        token = "true" if val else "false"
        return (f'<table:table-cell office:value-type="boolean" office:boolean-value="{token}"{extra}>'
                f'<text:p>{token.upper()}</text:p></table:table-cell>')
    if isinstance(val, (int, float)):
        return (f'<table:table-cell office:value-type="float" office:value="{val!r}"{extra}>'
                f'<text:p>{val!r}</text:p></table:table-cell>')
    paras = "".join(f"<text:p>{escape(line)}</text:p>" for line in str(val).split("\n"))
    return f'<table:table-cell office:value-type="string"{extra}>{paras}</table:table-cell>'


def make_ods(sheets: dict[str, dict[int, list[object] | dict[str | int, object]]],
             *, spans: dict[str, dict[tuple[int, int], tuple[int, int]]] | None = None,
             row_repeats: dict[str, dict[int, int]] | None = None) -> bytes:
    """Builds an invented .ods workbook; `spans` maps {sheet: {(row_1based, col_1based): (col_span, row_span)}}."""
    spans = spans or {}
    row_repeats = row_repeats or {}
    tables = []
    for name, rows in sheets.items():
        sheet_spans = spans.get(name, {})
        covered: set[tuple[int, int]] = set()
        for (sr, sc), (cs, rs) in sheet_spans.items():
            for dr in range(rs):
                for dc in range(cs):
                    if dr or dc:
                        covered.add((sr + dr, sc + dc))
        sheet_repeats = row_repeats.get(name, {})
        all_rows = sorted(set(rows) | {r for r, _ in covered})
        row_xml: list[str] = []
        current_row = 1
        for row_num in all_rows:
            if row_num > current_row:
                gap = row_num - current_row
                rep = f' table:number-rows-repeated="{gap}"' if gap > 1 else ""
                row_xml.append(f"<table:table-row{rep}><table:table-cell/></table:table-row>")
                current_row = row_num
            cells = _row_mapping(rows.get(row_num, {}))
            max_col = max([*cells.keys(), *(c for r, c in covered if r == row_num)], default=0)
            cell_xml: list[str] = []
            col = 1
            while col <= max_col:
                if (row_num, col) in covered:
                    cell_xml.append("<table:covered-table-cell/>")
                    col += 1
                    continue
                if col in cells or (row_num, col) in sheet_spans:
                    cell_xml.append(_ods_cell(cells.get(col), sheet_spans.get((row_num, col))))
                    col += 1
                    continue
                next_col = min([c for c in [*cells.keys(), *(c for r, c in covered if r == row_num),
                                            *(c for r, c in sheet_spans if r == row_num)] if c > col],
                               default=max_col + 1)
                gap = next_col - col
                rep = f' table:number-columns-repeated="{gap}"' if gap > 1 else ""
                cell_xml.append(f"<table:table-cell{rep}/>")
                col = next_col
            repeat_count = sheet_repeats.get(row_num, 1)
            rep_attr = f' table:number-rows-repeated="{repeat_count}"' if repeat_count > 1 else ""
            row_xml.append(f"<table:table-row{rep_attr}>{''.join(cell_xml)}</table:table-row>")
            current_row = row_num + repeat_count
        tables.append(f'<table:table table:name="{escape(name)}">{"".join(row_xml)}</table:table>')
    content = (f'<?xml version="1.0" encoding="UTF-8"?>'
               f'<office:document-content {_ODS_NS} office:version="1.2">'
               f'<office:body><office:spreadsheet>{"".join(tables)}</office:spreadsheet></office:body>'
               f'</office:document-content>')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr("mimetype", _ODS_MIMETYPE, compress_type=zipfile.ZIP_STORED)
        archive.writestr("content.xml", content)
    return buf.getvalue()


def data_folder(root: Path, sources: dict[str, tuple[str, bytes]],
                source_set: str = "Train") -> tuple[Path, dict[str, Source]]:
    """Builds a temporary challenge folder with manifest entries whose size and SHA256 match `sources`."""
    data = root / "data"
    (data / "sources").mkdir(parents=True, exist_ok=True)
    rows, built = [], {}
    for source_id, (original, content) in sources.items():
        (data / "sources" / f"{source_id}__{original}").write_bytes(content)
        digest = hashlib.sha256(content).hexdigest()
        rows.append(manifest_row(source_id, original, len(content), source_set, digest))
        built[source_id] = Source(source_id, f"sources/{source_id}__{original}", source_set, original, "City",
                                  "CC BY 4.0", len(content), digest)
    write_csv(data / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    return data, built
