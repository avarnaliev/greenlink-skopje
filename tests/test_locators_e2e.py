"""Full end-to-end path tests for the new locators and Part 1 readers (Condition 2, #653):
index -> retrieve -> pack -> cite -> Submission.md -> validate -> resolve (cold and cached).
"""

import hashlib
import io
import sqlite3
import zipfile
from pathlib import Path

import pytest

from conftest import MANIFEST_COLUMNS, TEST_COLUMNS, manifest_row, question_row, write_csv
from genai_skopje.answering.citations import evidence_for
from genai_skopje.answering.config import load_run_settings
from genai_skopje.cli import main as cli_main
from genai_skopje.config import ENV_VAR, load_reader_settings
from genai_skopje.dataset import Question, load_manifest
from genai_skopje.locators import (Entity, Feature, Key, Locator, Member, Page, PageLine, PageLines, Pointer, Row,
                                   Section, TableHeader, TableRow, evidence_problem, format_locator)
from genai_skopje.packing import pack
from genai_skopje.readers import Piece, ReaderSpec
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.rank import retrieve
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.submission import Answer, write_submission
from pdffixtures import text_pdf

READERS = load_reader_settings()
RETRIEVAL = load_retrieval_settings()
RUN = load_run_settings()

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _spec_for(name: str, items: list[tuple[Locator, str]]) -> ReaderSpec:
    def read(_inp, _settings):
        return iter(Piece(loc, text) for loc, text in items)

    def resolve(_inp, locator: Locator, settings) -> str | None:
        return next((text[:settings.max_chunk_chars] for loc, text in items if loc == locator), None)

    return ReaderSpec(name, 1, read, resolve, None)


def _setup_data(tmp_path: Path, sources: dict[str, tuple[str, bytes]], questions: list[dict[str, str]]) -> Path:
    data = tmp_path / "data"
    (data / "sources").mkdir(parents=True)
    rows = []
    for sid, (orig, body) in sources.items():
        (data / "sources" / f"{sid}__{orig}").write_bytes(body)
        rows.append(manifest_row(sid, orig, len(body), "Test", hashlib.sha256(body).hexdigest()))
    write_csv(data / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    write_csv(data / "Test.csv", TEST_COLUMNS, questions)
    return data


def _sample_docx() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="{W_NS}"><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Parks Plan</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Canopy target is 28 percent.</w:t></w:r></w:p>'
            '</w:body></w:document>',
        )
    return buf.getvalue()


def _sample_sqlite(*, gpkg: bool) -> bytes:
    conn = sqlite3.connect(":memory:")
    if gpkg:
        conn.execute("CREATE TABLE gpkg_contents(table_name TEXT, data_type TEXT)")
        conn.execute("INSERT INTO gpkg_contents VALUES ('stops', 'features')")
    conn.execute("CREATE TABLE stops(code TEXT PRIMARY KEY, name TEXT)")
    conn.execute("INSERT INTO stops VALUES ('S1', 'Pine Gate'), ('S2', 'Oak Station')")
    raw = bytearray(conn.serialize())
    conn.close()
    if gpkg:
        raw[68:72] = b"GPKG"
    return bytes(raw)


def _sample_ifc() -> bytes:
    return (
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        b"#1=IFCWALL('0WallA',$,'North Wall',$,$,$,$,'W-10');\n"
        b"#2=IFCWALL('0WallB',$,'South Wall',$,$,$,$,'W-20');\n"
        b"ENDSEC;\nEND-ISO-10303-21;\n"
    )


def _sample_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("meadows.csv", b"code,name\nM1,Oak Meadow\nM2,Birch Glade\n")
    return buf.getvalue()


@pytest.mark.parametrize("locator, reader_name, file_name, text, query", [
    (TableHeader("stops"), "sqlite", "transit.sqlite", "stops header: stop_id; stop_name; zone",
     "What are the stops columns?"),
    (TableRow("stops", 3), "sqlite", "transit.sqlite", "stop_id: S3\nstop_name: Green Park",
     "Where is stop S3 Green Park?"),
    (Entity(42), "ifc", "hall.ifc", "IfcWall: North Exterior Wall\nFireRating: REI90",
     "What is FireRating of North Exterior Wall?"),
    (Member("stops.txt", Row(4)), "zip", "feed.zip", "stop_id: S4\nstop_name: Oak Station",
     "What stop is Oak Station?"),
    (Page(2), "pdf", "plan.pdf", "Lawns cover 12 hectares.", "How many hectares do lawns cover?"),
    (PageLine(3, 7), "pdf", "plan.pdf", "Canopy target is 28 percent.", "What is the canopy target?"),
    (PageLines(1, 2, 4), "pdf", "plan.pdf", "Trees planted: 4000\nShrubs planted: 900", "How many trees planted?"),
], ids=["table-header", "table-row", "entity", "member", "page", "page-line", "page-lines"])
def test_new_locator_round_trips_through_pack_submission_validate_and_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, locator: Locator, reader_name: str, file_name: str, text: str,
    query: str,
) -> None:
    qid = "q-loc"
    data = _setup_data(tmp_path, {"SRC_1": (file_name, b"stub")}, [question_row(qid, ["SRC_1"])])
    spec = _spec_for(reader_name, [(locator, text)])
    monkeypatch.setattr("genai_skopje.readers.dispatch.choose_reader", lambda inp, settings: spec)
    monkeypatch.setattr("genai_skopje.retrieval.read.choose_reader", lambda inp, settings: spec)

    manifest = load_manifest(data)
    q = Question(qid, "case", "domain", query, "", ("SRC_1",))
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, RETRIEVAL, cache, RUN.tools) as store:
        result = retrieve(q, manifest, data, store=store, settings=RETRIEVAL)
        packed = pack(q, result, manifest, store=store, settings=RUN.packing)

    assert len(result.hits) == 1 and result.hits[0].locator == locator
    ev = evidence_for("Confirmed fact.", [("E1", "Confirmed from source.")], packed, RUN, guides_only=False)
    expected_prefix = f"SRC_1 | {file_name}, {format_locator(locator)} |"
    assert len(ev.lines) == 1 and ev.lines[0].startswith(expected_prefix)

    sub = write_submission(tmp_path / "Submission.md", [qid], {qid: Answer("Confirmed fact.", ev.lines)})
    out = io.StringIO()
    assert cli_main(["validate", str(sub)], {ENV_VAR: str(data)}, tmp_path / "absent.toml", out) == 0

    cited_lines = [ln[2:] for ln in sub.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]
    assert cited_lines == list(ev.lines)
    assert evidence_problem(cited_lines[0], manifest, data, READERS, cache_dir=None) is None
    assert evidence_problem(cited_lines[0], manifest, data, READERS, cache_dir=cache) is None


@pytest.mark.parametrize("file_name, content, query, expected_type", [
    ("report.html", b"<!DOCTYPE html><html><body><h1>Greenways</h1><p>Length is 18 km.</p></body></html>",
     "What is the Greenways length?", Section),
    ("parks.xml", b'<?xml version="1.0"?><parks><park id="P7"><name>Riverbed</name></park></parks>',
     "What is park Riverbed?", Pointer),
    ("schema.xsd", b'<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">'
                   b'<xs:element name="Corridor" type="xs:string"/></xs:schema>',
     "What is Corridor?", Pointer),
    ("zones.gml", b'<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
                  b'xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:app="urn:p">'
                  b'<wfs:member><app:Zone gml:id="Z4"><app:reference>ZR4</app:reference>'
                  b'<gml:Point><gml:pos>50 60</gml:pos></gml:Point></app:Zone></wfs:member>'
                  b'<wfs:member><app:Zone gml:id="Z5"><app:reference>ZR5</app:reference>'
                  b'<gml:Point><gml:pos>70 80</gml:pos></gml:Point></app:Zone></wfs:member>'
                  b'</wfs:FeatureCollection>',
     "Where is ZR5?", Key),
    ("parks-feat.gml", b'<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
                       b'xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:app="urn:p">'
                       b'<wfs:member><app:Park><app:label>Willow Meadow</app:label>'
                       b'<app:label>South Meadow</app:label>'
                       b'<gml:Point><gml:pos>10 20</gml:pos></gml:Point></app:Park></wfs:member>'
                       b'</wfs:FeatureCollection>',
     "Where is Willow Meadow?", Feature),
    ("plan.docx", _sample_docx(), "What is the canopy target?", Section),
    ("plan.pdf", text_pdf([["Green plan of the city"], ["Canopy target is 28 percent.", "Lawns cover 12 hectares."]],
                          compress=True), "What is the canopy target?", Page),
    ("stops.sqlite", _sample_sqlite(gpkg=False), "Where is stop S2?", Key),
    ("parks.gpkg", _sample_sqlite(gpkg=True), "Where is stop S2?", Key),
    ("hall.ifc", _sample_ifc(), "Where is wall W-20?", Key),
    ("bundle.zip", _sample_zip(), "Where is Oak Meadow?", Member),
], ids=["html", "xml", "xsd", "gml-key", "gml-feature", "docx", "pdf",
        "sqlite-key", "gpkg-key", "ifc-key", "zip-member"])
def test_part1_readers_work_end_to_end_without_mocks(
    tmp_path: Path, file_name: str, content: bytes, query: str, expected_type: type[Locator],
) -> None:
    qid = "q-real"
    data = _setup_data(tmp_path, {"SRC_r": (file_name, content)}, [question_row(qid, ["SRC_r"])])
    manifest = load_manifest(data)
    q = Question(qid, "case", "domain", query, "", ("SRC_r",))
    cache = tmp_path / "cache"
    with IndexStore(data, READERS, RETRIEVAL, cache, RUN.tools) as store:
        result = retrieve(q, manifest, data, store=store, settings=RETRIEVAL)
        packed = pack(q, result, manifest, store=store, settings=RUN.packing)

    assert result.hits and isinstance(result.hits[0].locator, expected_type)
    ev = evidence_for("Confirmed.", [("E1", "Supported.")], packed, RUN, guides_only=False)
    assert len(ev.lines) == 1
    sub = write_submission(tmp_path / "Submission.md", [qid], {qid: Answer("Confirmed.", ev.lines)})
    out = io.StringIO()
    assert cli_main(["validate", str(sub)], {ENV_VAR: str(data)}, tmp_path / "absent.toml", out) == 0
    assert evidence_problem(ev.lines[0], manifest, data, READERS, cache_dir=None) is None
    assert evidence_problem(ev.lines[0], manifest, data, READERS, cache_dir=cache) is None
