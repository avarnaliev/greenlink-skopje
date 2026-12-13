"""Helpers for the packing tests: settings that count one token per character, sources, hits and workbooks built
inside the tests. No binary file is kept in the repo."""

import hashlib
import io
import zipfile
from dataclasses import replace
from pathlib import Path
from xml.sax.saxutils import escape

from conftest import MANIFEST_COLUMNS, manifest_row, write_csv
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.locators import Locator, SheetRow
from genai_skopje.packing.config import PackingSettings, load_packing_settings
from genai_skopje.readers import Chunk, Piece
from genai_skopje.readers.xlsx import column_letters, scalar_text
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.guides import Guide
from genai_skopje.retrieval.query import parse_query
from genai_skopje.retrieval.rank import Hit, RetrievalResult, ScoreParts, SourceMap
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.tools.config import load_tool_settings

DEFAULTS = load_packing_settings()
# One token per character and no margin, so a test can count tokens by hand (package V2 plan, 16.11.2026).
COUNTING = replace(DEFAULTS, chars_per_token=1.0, token_margin=0.0)
READERS = load_reader_settings()
RETRIEVAL = load_retrieval_settings()
_PARTS = ScoreParts(None, None, None, False, 0, False, 0.0)


def settings(**changes: object) -> PackingSettings:
    return replace(COUNTING, **changes)


def src(source_id: str, original: str, content: bytes = b"x") -> Source:
    return Source(source_id, f"sources/{source_id}__{original}", "Train", original, "City", "CC BY 4.0", len(content),
                  hashlib.sha256(content).hexdigest())


def question(source_ids: tuple[str, ...], text: str = "What is the total?", context: str = "",
             qid: str = "q1") -> Question:
    return Question(qid, "case", "domain", text, context, source_ids)


def hit(source: Source, piece: Piece, locator: Locator | None = None, matched: tuple[str, ...] = ()) -> Hit:
    return Hit(Chunk(source.source_id, source.original_file, piece), locator or piece.locator, 1.0, _PARTS, matched)


def source_map(source: Source, reader: str, pieces: int = 1) -> SourceMap:
    return SourceMap(source.source_id, source.original_file, reader, pieces, True, ())


def result(q: Question, sources: dict[str, Source], hits: list[Hit], readers: dict[str, str] | None = None,
           problems: dict[str, str] | None = None, guides: tuple[Guide, ...] = (),
           empty: tuple[str, ...] = ()) -> RetrievalResult:
    """A retrieval result by hand: `readers` maps a source ID to its reader, `problems` to its error kind, and the
    sources in `empty` have no pieces. A source in neither map is read as text."""
    readers, problems = readers or {}, problems or {}
    own = [sources[s] for s in q.source_ids]
    maps = tuple(source_map(s, readers.get(s.source_id, "text"), 0 if s.source_id in empty else 1)
                 for s in own if s.source_id not in problems)
    return RetrievalResult(q.id, parse_query(q.question, own, RETRIEVAL), tuple(hits), guides, maps,
                           tuple(SourceProblem(s, kind) for s, kind in problems.items()), 0.0)


def data_folder(root: Path, sources: dict[str, tuple[str, bytes]]) -> tuple[Path, dict[str, Source]]:
    """A data folder whose manifest has the real size and SHA256 of each source, as {id: (original, content)}."""
    data = root / "data"
    (data / "sources").mkdir(parents=True, exist_ok=True)
    rows, built = [], {}
    for source_id, (original, content) in sources.items():
        (data / "sources" / f"{source_id}__{original}").write_bytes(content)
        rows.append(manifest_row(source_id, original, len(content), "Train", hashlib.sha256(content).hexdigest()))
        built[source_id] = src(source_id, original, content)
    write_csv(data / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    return data, built


def store(data: Path, cache: Path | None = None) -> IndexStore:
    return IndexStore(data, READERS, RETRIEVAL, cache, load_tool_settings())


def sheet_row(sheet: str, row: int, *cells: tuple, locator: Locator | None = None) -> Piece:
    """A row piece as the workbook readers write it: each cell is (column, stored) or (column, stored, shown); a
    number shown otherwise gets " (stored ...)" after it."""
    lines, fields = [], []
    for column, stored, *shown in cells:
        ref = f"{column}{row}"
        text = scalar_text(stored)
        shown_text = shown[0] if shown else text
        lines.append(f"{ref}: {shown_text}" + ("" if shown_text == text else f" (stored {text})"))
        fields.append((ref, stored))
    return Piece(locator or SheetRow(sheet, row), "\n".join(lines), tuple(fields))


def _cell(ref: str, value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f'<c r="{ref}"><v>{value!r}</v></c>'
    return f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'


def xlsx(sheets: dict[str, dict[int, list[object]]]) -> bytes:
    """A small .xlsx without styles: {sheet: {row: [value of A, of B, ...]}}; None leaves a cell empty, a number is
    stored as a number, anything else as inline text."""
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006/relationships"
    entries = "".join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
                      for i, name in enumerate(sheets, 1))
    rels = "".join(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>'
                   for i in range(1, len(sheets) + 1))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>{entries}</sheets>'
                                            f'</workbook>')
        archive.writestr("xl/_rels/workbook.xml.rels", f'<Relationships xmlns="{package}">{rels}</Relationships>')
        for i, rows in enumerate(sheets.values(), 1):
            data = "".join(f'<row r="{row}">' + "".join(_cell(f"{column_letters(c)}{row}", v)
                                                        for c, v in enumerate(values, 1) if v is not None)
                           + "</row>" for row, values in rows.items())
            archive.writestr(f"xl/worksheets/sheet{i}.xml",
                             f'<worksheet xmlns="{main}"><sheetData>{data}</sheetData></worksheet>')
    return buffer.getvalue()
