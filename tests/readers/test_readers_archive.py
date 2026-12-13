import codecs
import errno
import gc
import io
import json
import random
import sqlite3
import struct
import tracemalloc
import warnings
import zipfile
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.locators import (Column, Entity, Feature, Header, Key, Line, Member, Page, Pointer, Row, Section,
                                   SheetRow, TableHeader, TableRow, format_locator)
from genai_skopje.readers import Input, Piece, ReadError
from genai_skopje.readers.archive import ZIP
from genai_skopje.readers.jsondoc import JSON
from genai_skopje.readers.tables import TABLE
from genai_skopje.readers.ziplimits import SafeZip
from pdffixtures import text_pdf
from readerfixtures import DEFAULTS, given, settings

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
XL_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
OFFICE_NS = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"
LOCAL, CENTRAL = b"PK\x03\x04", b"PK\x01\x02"
ZIP_FIELDS = {"flags": (6, 8), "method": (8, 10), "crc": (14, 16), "compressed": (18, 20), "size": (22, 24)}


def _zipped(entries: dict[str, bytes] | list[tuple[str, bytes]], method: int = zipfile.ZIP_DEFLATED) -> bytes:
    items = list(entries.items()) if isinstance(entries, dict) else entries
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", method) as archive:
        for name, content in items:
            info = zipfile.ZipInfo(name)
            info.filename = name
            archive.writestr(info, content, compress_type=method)
    return buf.getvalue()


def _patched_zip(data: bytes, field: str, value: int, *, local: bool = True) -> bytes:
    buf = bytearray(data)
    at_local, at_central = ZIP_FIELDS[field]
    size = 2 if field in ("flags", "method") else 4
    places = [(buf.find(CENTRAL), at_central)] + ([(buf.find(LOCAL), at_local)] if local else [])
    for start, offset in places:
        buf[start + offset:start + offset + size] = value.to_bytes(size, "little")
    return bytes(buf)


def _patch_member_zip(data: bytes, member: str, field: str, value: int, *, local: bool = True) -> bytes:
    buf = bytearray(data)
    target = member.encode("utf-8")
    at_local, at_central = ZIP_FIELDS[field]
    size = 2 if field in ("flags", "method") else 4
    encoded = value.to_bytes(size, "little")
    places = [(CENTRAL, 28, 46, at_central)] + ([(LOCAL, 26, 30, at_local)] if local else [])
    for sig, fn_off, hdr_len, attr_off in places:
        pos = 0
        while (pos := buf.find(sig, pos)) != -1:
            fn_len = int.from_bytes(buf[pos + fn_off:pos + fn_off + 2], "little")
            if buf[pos + hdr_len:pos + hdr_len + fn_len] == target:
                buf[pos + attr_off:pos + attr_off + size] = encoded
            pos += 4
    return bytes(buf)


def _corrupt_member_payload(data: bytes, member: str, method: int) -> bytes:
    buf = bytearray(data)
    target = member.encode("utf-8")
    pos = 0
    while (pos := buf.find(LOCAL, pos)) != -1:
        fn_len = int.from_bytes(buf[pos + 26:pos + 28], "little")
        extra_len = int.from_bytes(buf[pos + 28:pos + 30], "little")
        if buf[pos + 30:pos + 30 + fn_len] == target:
            start = pos + 30 + fn_len + extra_len
            if method == zipfile.ZIP_BZIP2:
                buf[start:start + 4] = b"XXXX"
            else:
                buf[start + 4] = 0xFF
            return bytes(buf)
        pos += 4
    raise AssertionError(f"member {member} not found")


def _sample_two_sheet_xlsx() -> bytes:
    def sheet(cell_value: str) -> bytes:
        return (
            f'<worksheet xmlns="{XL_MAIN}"><sheetData>'
            f'<row r="1"><c r="A1" t="inlineStr"><is><t>{cell_value}</t></is></c></row>'
            "</sheetData></worksheet>"
        ).encode("utf-8")

    return _zipped({
        "[Content_Types].xml": b"<Types/>",
        "xl/workbook.xml": (
            f'<workbook xmlns="{XL_MAIN}" xmlns:r="{R_NS}">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/>'
            '<sheet name="Sheet2" sheetId="2" r:id="rId2"/></sheets></workbook>'
        ).encode("utf-8"),
        "xl/_rels/workbook.xml.rels": (
            f'<Relationships xmlns="{PKG_REL}">'
            f'<Relationship Id="rId1" Type="{R_NS}/worksheet" Target="worksheets/sheet1.xml"/>'
            f'<Relationship Id="rId2" Type="{R_NS}/worksheet" Target="worksheets/sheet2.xml"/>'
            "</Relationships>"
        ).encode("utf-8"),
        "xl/worksheets/sheet1.xml": sheet("Oak"),
        "xl/worksheets/sheet2.xml": sheet("Pine " * 30),
    })


def _sample_docx() -> bytes:
    return _zipped({
        "_rels/.rels": (
            f'<Relationships xmlns="{PKG_REL}">'
            f'<Relationship Id="rId1" Type="{R_NS}/officeDocument" Target="word/document.xml"/>'
            "</Relationships>"
        ).encode("utf-8"),
        "word/document.xml": (
            f'<w:document xmlns:w="{W_NS}"><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Parks Plan</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Canopy target is 30 percent.</w:t></w:r></w:p>'
            "</w:body></w:document>"
        ).encode("utf-8"),
    })


def _sample_xlsx() -> bytes:
    return _zipped({
        "[Content_Types].xml": b"<Types/>",
        "xl/workbook.xml": (
            f'<workbook xmlns="{XL_MAIN}" xmlns:r="{R_NS}">'
            '<sheets><sheet name="Parks" sheetId="1" r:id="rId1"/></sheets></workbook>'
        ).encode("utf-8"),
        "xl/_rels/workbook.xml.rels": (
            f'<Relationships xmlns="{PKG_REL}">'
            f'<Relationship Id="rId1" Type="{R_NS}/worksheet" Target="worksheets/sheet1.xml"/>'
            "</Relationships>"
        ).encode("utf-8"),
        "xl/worksheets/sheet1.xml": (
            f'<worksheet xmlns="{XL_MAIN}"><sheetData>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>Oak</t></is></c><c r="B2"><v>14</v></c></row>'
            "</sheetData></worksheet>"
        ).encode("utf-8"),
    })


def _sample_ods() -> bytes:
    content = (
        f'<office:document-content xmlns:office="{OFFICE_NS}" xmlns:table="{TABLE_NS}" xmlns:text="{TEXT_NS}">'
        "<office:body><office:spreadsheet>"
        '<table:table table:name="Trees">'
        '<table:table-row><table:table-cell office:value-type="string"><text:p>Elm</text:p>'
        "</table:table-cell></table:table-row>"
        "</table:table></office:spreadsheet></office:body></office:document-content>"
    ).encode("utf-8")
    return _zipped(
        {"mimetype": b"application/vnd.oasis.opendocument.spreadsheet", "content.xml": content},
        zipfile.ZIP_STORED,
    )


def _sample_sqlite(*, gpkg: bool = False) -> bytes:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE stops(id TEXT, name TEXT)")
    conn.execute("INSERT INTO stops VALUES ('S1', 'Green Park')")
    raw = bytearray(conn.serialize())
    conn.close()
    if gpkg:
        raw[68:72] = b"GPKG"
    return bytes(raw)


def _assert_all_pieces_resolve(inp: Input, pieces: list[Piece], chosen=DEFAULTS) -> None:
    assert pieces
    for piece in pieces:
        assert format_locator(piece.locator)
    resolved_by_locator: dict[object, list[str]] = {}
    for piece in pieces:
        resolved_by_locator.setdefault(piece.locator, []).append(piece.text)
    for locator, texts in resolved_by_locator.items():
        if len(texts) == 1:
            assert ZIP.resolve(inp, locator, chosen) == texts[0][:chosen.max_chunk_chars]


def test_archive_spec_metadata() -> None:
    assert (ZIP.name, ZIP.version, ZIP.encoding) == ("zip", 1, None)


def test_archive_reads_and_resolves_text_markdown_and_csv_members() -> None:
    raw = _zipped({
        "notes/readme.txt": b"Line one.\nLine two.\n",
        "docs/guide.md": b"# Canopy\nTarget is 30 percent.\n",
        "data/stops.csv": b"stop_id,name\nS1,Green Park\nS2,River Gate\n",
    })
    inp = given(raw, "bundle.zip")
    got = list(ZIP.read(inp, DEFAULTS))
    _assert_all_pieces_resolve(inp, got)

    assert any(p.locator == Member("notes/readme.txt", Line(1)) or
               isinstance(p.locator, Member) and p.locator.member == "notes/readme.txt" for p in got)
    assert any(isinstance(p.locator, Member) and p.locator == Member("docs/guide.md", Section("Canopy", 1, 2))
               for p in got)
    assert any(p.locator == Member("data/stops.csv", Header()) for p in got)
    assert any(p.locator == Member("data/stops.csv", Row(1)) for p in got)

    assert ZIP.resolve(inp, Member("data/stops.csv", Column("stop_id")), DEFAULTS) == "stop_id"
    assert ZIP.resolve(inp, Member("data/stops.csv", Key("stop_id", "S2")), DEFAULTS) == TABLE.resolve(
        given(b"stop_id,name\nS1,Green Park\nS2,River Gate\n", "stops.csv"), Key("stop_id", "S2"), DEFAULTS
    )
    assert ZIP.resolve(inp, Line(1), DEFAULTS) is None
    assert ZIP.resolve(inp, Member("missing.txt", Line(1)), DEFAULTS) is None


def test_archive_reads_and_resolves_json_geojson_and_cityjson_members() -> None:
    items_bytes = json.dumps([{"id": "A1", "count": 5}]).encode("utf-8")
    city_bytes = json.dumps({
        "type": "CityJSON",
        "version": "1.1",
        "CityObjects": {"B1": {"type": "Building", "attributes": {"height": 12}}},
    }).encode("utf-8")
    raw = _zipped({
        "items.json": items_bytes,
        "parks.geojson": json.dumps({
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "id": "P1", "properties": {"name": "Cedar"},
                          "geometry": {"type": "Point", "coordinates": [21.4, 41.9]}}],
        }).encode("utf-8"),
        "buildings.json": city_bytes,
    })
    inp = given(raw, "gis.zip")
    got = list(ZIP.read(inp, DEFAULTS))
    _assert_all_pieces_resolve(inp, [p for p in got if p.locator.member == "parks.geojson"])

    assert any(p.locator == Member("items.json", Pointer(("0",))) for p in got)
    assert any(p.locator == Member("parks.geojson", Feature(1)) for p in got)
    assert any(p.locator == Member("buildings.json", Pointer(("CityObjects", "B1"))) for p in got)
    assert ZIP.resolve(inp, Member("items.json", Pointer(("0",))), DEFAULTS) == JSON.resolve(
        given(items_bytes, "items.json"), Pointer(("0",)), DEFAULTS
    )
    assert ZIP.resolve(inp, Member("items.json", Key("id", "A1")), DEFAULTS) == "id: A1\ncount: 5"
    assert ZIP.resolve(inp, Member("buildings.json", Pointer(("CityObjects", "B1"))), DEFAULTS) == JSON.resolve(
        given(city_bytes, "buildings.json"), Pointer(("CityObjects", "B1")), DEFAULTS
    )


def test_archive_reads_and_resolves_html_xml_xsd_and_gml_members() -> None:
    raw = _zipped({
        "page.html": b"<!DOCTYPE html><html><body><h1>Parks</h1><p>Open daily.</p></body></html>",
        "items.xml": b'<?xml version="1.0"?><parks><park id="P1"><name>Birch</name></park></parks>',
        "schema.xsd": (
            b'<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">'
            b'<xs:element name="Corridor" type="xs:string"/></xs:schema>'
        ),
        "zones.gml": (
            b'<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0" '
            b'xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:app="urn:p">'
            b'<wfs:member><app:Zone gml:id="Z1"><app:name>North</app:name>'
            b"<gml:Point><gml:pos>10 20</gml:pos></gml:Point></app:Zone></wfs:member>"
            b"</wfs:FeatureCollection>"
        ),
    })
    inp = given(raw, "markup.zip")
    got = list(ZIP.read(inp, DEFAULTS))
    _assert_all_pieces_resolve(inp, got)

    assert any(p.locator == Member("page.html", Section("Parks", 1, 1)) for p in got)
    assert any(p.locator == Member("items.xml", Pointer(("parks",))) for p in got)
    assert any(p.locator == Member("schema.xsd", Pointer(("schema",))) for p in got)
    assert any(p.locator == Member("zones.gml", Feature(1)) for p in got)


def test_archive_reads_and_resolves_docx_xlsx_ods_sqlite_gpkg_and_ifc_members() -> None:
    ifc_bytes = codecs.BOM_UTF8 + (
        b"  \nISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
        b"DATA;\n#1=IFCWALL('G1',$,'South Wall',$,$,$,$,'W-9');\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    beam_ifc = (
        b"  \nISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
        b"DATA;\n#2=IFCBEAM('G2',$,'North Beam',$,$,$,$,'B-1');\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    raw = _zipped({
        "docs/report.docx": _sample_docx(),
        "docs/plan.pdf": text_pdf([["Green corridor"]]),
        "sheets/parks.xlsx": _sample_xlsx(),
        "sheets/trees.ods": _sample_ods(),
        "db/stops.sqlite": _sample_sqlite(gpkg=False),
        "db/zones.gpkg": _sample_sqlite(gpkg=True),
        "bim/wall.ifc": ifc_bytes,
        "bim/beam.ifc": beam_ifc,
    })
    inp = given(raw, "containers.zip")
    got = list(ZIP.read(inp, DEFAULTS))
    _assert_all_pieces_resolve(inp, got)

    assert any(p.locator == Member("docs/report.docx", Section("Parks Plan", 1, 2)) for p in got)
    assert any(p.locator == Member("docs/plan.pdf", Page(1)) and "Green corridor" in p.text for p in got)
    assert any(p.locator == Member("sheets/parks.xlsx", SheetRow("Parks", 2)) for p in got)
    assert any(p.locator == Member("sheets/trees.ods", SheetRow("Trees", 1)) for p in got)
    assert any(p.locator == Member("db/stops.sqlite", TableHeader("stops")) for p in got)
    assert any(p.locator == Member("db/stops.sqlite", TableRow("stops", 1)) for p in got)
    assert any(p.locator == Member("db/zones.gpkg", TableRow("stops", 1)) for p in got)
    assert any(p.locator == Member("bim/wall.ifc", Entity(1)) for p in got)
    assert any(p.locator == Member("bim/beam.ifc", Entity(2)) for p in got)


def test_archive_skips_unsupported_members_with_note_and_reads_others() -> None:
    xlsb = _zipped({"xl/workbook.bin": b"\x01\x02"})
    odt = _zipped({"mimetype": b"application/vnd.oasis.opendocument.text", "content.xml": b"<a/>"}, zipfile.ZIP_STORED)
    bad_mime_zip = _patched_zip(_zipped({"mimetype": b"text/plain", "z.txt": b"hi"}), "method", 9)
    raw = _zipped({
        "scan.pdf": b"%PDF-1.7\n1 0 obj\n",
        "image.tif": b"II*\x00\x08\x00\x00\x00",
        "book.xlsb": xlsb,
        "doc.odt": odt,
        "badmime.zip": bad_mime_zip,
        "ent.xml": b'<!DOCTYPE a [<!ENTITY e "x">]><a>&e;</a>',
        "bin.dat": b"\x00\x01\x02\x03",
        "trees.csv": b"id,species\n1,Oak\n",
    })
    inp = given(raw, "mixed.zip")
    got = list(ZIP.read(inp, DEFAULTS))
    _assert_all_pieces_resolve(inp, got)

    assert any(p.locator == Member("trees.csv", Row(1)) and "Oak" in p.text for p in got)
    for bad_name in ("scan.pdf", "image.tif", "book.xlsb", "doc.odt", "badmime.zip", "ent.xml", "bin.dat"):
        notes = [p for p in got if p.locator == Member(bad_name, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
        assert ZIP.resolve(inp, Member(bad_name, Pointer()), DEFAULTS) == notes[0].text
        assert ZIP.resolve(inp, Member(bad_name, Pointer(("x",))), DEFAULTS) is None
        assert ZIP.resolve(inp, Member(bad_name, Line(1)), DEFAULTS) is None

    small_cfg = settings(max_chunk_chars=25)
    small_pieces = list(ZIP.read(inp, small_cfg))
    for name in ("scan.pdf", "ent.xml"):
        full_note = next(p.text for p in got if p.locator == Member(name, Pointer()))
        chunks = [p for p in small_pieces if p.locator == Member(name, Pointer())]
        assert len(chunks) >= 2
        assert chunks[0].continued is False
        assert all(c.continued is True for c in chunks[1:])
        assert len(chunks[0].text) == 25 and all(len(c.text) <= 25 for c in chunks)
        assert "".join(c.text for c in chunks) == full_note
        assert ZIP.resolve(inp, Member(name, Pointer()), small_cfg) == chunks[0].text
        assert ZIP.resolve(inp, Member(name, Pointer(("x",))), small_cfg) is None


def test_archive_rejects_dotdot_traversal_paths() -> None:
    for bad in ("../evil.txt", "sub/../../evil.txt", "sub/..", "..", "../"):
        inp = given(_zipped({bad: b"" if bad.endswith("/") else b"hello\n"}), "trav.zip")
        with pytest.raises(ReadError) as err_read:
            list(ZIP.read(inp, DEFAULTS))
        assert err_read.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            ZIP.resolve(inp, Member(bad, Line(1)), DEFAULTS)
        assert err_res.value.kind == "damaged"


def test_archive_rejects_absolute_dot_and_empty_segment_paths() -> None:
    for bad in ("/etc/passwd", "/a.txt", "./a.txt", "sub/./a.txt", "sub//a.txt", ""):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr(zipfile.ZipInfo(bad), b"hello\n")
        inp = given(buf.getvalue(), "abs.zip")
        with pytest.raises(ReadError) as err_read:
            list(ZIP.read(inp, DEFAULTS))
        assert err_read.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            ZIP.resolve(inp, Member(bad or "x", Line(1)), DEFAULTS)
        assert err_res.value.kind == "damaged"


def test_archive_rejects_backslash_and_drive_paths_while_allowing_non_drive_colons() -> None:
    base = _zipped({"sub_a.txt": b"hello\n"}, zipfile.ZIP_STORED)
    bad_archives = [
        base.replace(b"sub_a.txt", b"sub\\a.txt"),
        base.replace(b"sub_a.txt", b"sub\x00a.txt"),
        *(_zipped({bad: b"hello\n"}) for bad in ("C:", "C:a.txt", "C:/a.txt", "d:/sub/a.txt")),
    ]
    for raw in bad_archives:
        inp = given(raw, "winpath.zip")
        with pytest.raises(ReadError) as err:
            list(ZIP.read(inp, DEFAULTS))
        assert err.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            ZIP.resolve(inp, Member("a.txt", Line(1)), DEFAULTS)
        assert err_res.value.kind == "damaged"

    good_raw = _zipped({
        "x/a.txt": b"one\n", "sub/log_10:00.txt": b"two\n", "Ж:a.txt": b"three\n", "1:a.txt": b"four\n",
    })
    inp_good = given(good_raw, "okcolon.zip")
    got = list(ZIP.read(inp_good, DEFAULTS))
    _assert_all_pieces_resolve(inp_good, got)
    assert {p.locator.member for p in got} == {"x/a.txt", "sub/log_10:00.txt", "Ж:a.txt", "1:a.txt"}


def test_archive_rejects_uncitable_member_names_and_nonempty_directory_entries() -> None:
    for bad in ('bad"quote.txt', "bad|pipe.txt", " lead.txt", "trail.txt ", "bad\nname.txt"):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr(zipfile.ZipInfo(bad), b"hello\n")
        with pytest.raises(ReadError) as err:
            list(ZIP.read(given(buf.getvalue(), "uncitable.zip"), DEFAULTS))
        assert err.value.kind == "damaged"

    nonempty_dir = io.BytesIO()
    with zipfile.ZipFile(nonempty_dir, "w") as archive:
        archive.writestr("ok.txt", b"hello\n")
        archive.writestr(zipfile.ZipInfo("dir/"), b"x")
    bad_dir_inp = given(nonempty_dir.getvalue(), "baddir.zip")
    with pytest.raises(ReadError) as err_dir:
        list(ZIP.read(bad_dir_inp, DEFAULTS))
    assert err_dir.value.kind == "damaged"
    with pytest.raises(ReadError) as err_dir_res:
        ZIP.resolve(bad_dir_inp, Member("ok.txt", Line(1)), DEFAULTS)
    assert err_dir_res.value.kind == "damaged"

    ok_dir = _patched_zip(_zipped({"dir/": b"", "dir/a.txt": b"inside\n"}), "method", 9)
    got = list(ZIP.read(given(ok_dir, "okdir.zip"), DEFAULTS))
    assert [p.locator for p in got] == [Member("dir/a.txt", Line(1))]


def test_archive_rejects_duplicate_and_prefix_colliding_member_paths() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dup_raw = _zipped([("a.txt", b"one\n"), ("a.txt", b"two\n")])
    with pytest.raises(ReadError) as err_dup:
        list(ZIP.read(given(dup_raw, "dup.zip"), DEFAULTS))
    assert err_dup.value.kind == "damaged"

    file_vs_dir = _zipped([("a", b"one\n"), ("a/b.txt", b"two\n")])
    with pytest.raises(ReadError) as err_fvd:
        list(ZIP.read(given(file_vs_dir, "fvd.zip"), DEFAULTS))
    assert err_fvd.value.kind == "damaged"

    anc_before_file = _zipped([("a/b.txt", b"one\n"), ("a", b"two\n")])
    with pytest.raises(ReadError) as err_abf:
        list(ZIP.read(given(anc_before_file, "abf.zip"), DEFAULTS))
    assert err_abf.value.kind == "damaged"

    dir_before_file = _zipped([("a/", b""), ("a", b"one\n")])
    with pytest.raises(ReadError) as err_dbf:
        list(ZIP.read(given(dir_before_file, "dbf.zip"), DEFAULTS))
    assert err_dbf.value.kind == "damaged"

    nested_inner = _zipped({"x.txt": b"inner\n"})
    outer_clash = _zipped([("sub.zip", nested_inner), ("sub.zip/x.txt", b"outer\n")])
    with pytest.raises(ReadError) as err_nc:
        list(ZIP.read(given(outer_clash, "nclash.zip"), DEFAULTS))
    assert err_nc.value.kind == "damaged"


def test_archive_skips_encrypted_members_and_rejects_corrupt_or_truncated_archives() -> None:
    with io.BytesIO() as buf:
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("secret.txt", b"secret\n")
            zf.writestr("utf8_супер.txt", b"secret utf8\n")
            zf.writestr("enc_inner.zip", _zipped({"x.txt": b"hidden\n"}))
            zf.writestr("flag2.txt", b"plain flag2\n")
            zf.writestr("ok.txt", b"Outer clear.\n")
        mixed_enc = buf.getvalue()
    mixed_enc = _patch_member_zip(mixed_enc, "secret.txt", "flags", 1)
    mixed_enc = _patch_member_zip(mixed_enc, "utf8_супер.txt", "flags", 0x801)
    mixed_enc = _patch_member_zip(mixed_enc, "enc_inner.zip", "flags", 1)
    mixed_enc = _patch_member_zip(mixed_enc, "flag2.txt", "flags", 2)

    with io.BytesIO() as buf2:
        with zipfile.ZipFile(buf2, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("secret_in.txt", b"inner secret\n")
            zf.writestr("in_ok.txt", b"Inner clear.\n")
        nested_mixed = _patch_member_zip(buf2.getvalue(), "secret_in.txt", "flags", 1)

    inp_enc = given(mixed_enc, "enc.zip")
    got_enc = list(ZIP.read(inp_enc, DEFAULTS))
    _assert_all_pieces_resolve(inp_enc, got_enc)
    for enc_name in ("secret.txt", "utf8_супер.txt", "enc_inner.zip"):
        notes = [p for p in got_enc if p.locator == Member(enc_name, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ") and "is encrypted" in notes[0].text
        assert ZIP.resolve(inp_enc, Member(enc_name, Line(1)), DEFAULTS) is None
    assert any(p.locator == Member("flag2.txt", Line(1)) and p.text == "plain flag2" for p in got_enc)
    assert any(p.locator == Member("ok.txt", Line(1)) and p.text == "Outer clear." for p in got_enc)

    nested_inp = given(_zipped({"inner.zip": nested_mixed, "top.txt": b"Top ok.\n"}), "nested_enc.zip")
    got_nested = list(ZIP.read(nested_inp, DEFAULTS))
    _assert_all_pieces_resolve(nested_inp, got_nested)
    in_notes = [p for p in got_nested if p.locator == Member("inner.zip/secret_in.txt", Pointer())]
    assert len(in_notes) == 1 and "is encrypted" in in_notes[0].text
    assert ZIP.resolve(nested_inp, Member("inner.zip/secret_in.txt", Line(1)), DEFAULTS) is None
    assert any(p.locator == Member("inner.zip/in_ok.txt", Line(1)) and p.text == "Inner clear." for p in got_nested)

    good = _zipped({"a.txt": b"hello world\n" * 20})
    big_crc = _patched_zip(_zipped({"big.txt": b"hello world\n" * 10000}), "crc", 12345)
    big_whole_crc = _patched_zip(_zipped({"big.sqlite": b"SQLite format 3\x00" + b"a" * 70000}), "crc", 12345)
    bzip_bad = _corrupt_member_payload(_zipped({"a.txt": b"hello world\n" * 40}, zipfile.ZIP_BZIP2),
                                       "a.txt", zipfile.ZIP_BZIP2)
    lzma_bad = _corrupt_member_payload(_zipped({"a.txt": b"hello world\n" * 40}, zipfile.ZIP_LZMA),
                                       "a.txt", zipfile.ZIP_LZMA)
    flag2_bad = _patched_zip(good, "flags", 2)
    flag2_bad = _patched_zip(flag2_bad, "crc", 12345)
    for bad in (b"not a zip", b"PK\x03\x04" + bytes(30), good[:-10], _patched_zip(good, "crc", 12345),
                _patched_zip(good, "size", 5), big_crc, big_whole_crc, bzip_bad, lzma_bad, flag2_bad):
        inp = given(bad, "bad.zip")
        target = Member("big.txt", Line(10000)) if bad is big_crc else (
            Member("big.sqlite", TableRow("t", 1)) if bad is big_whole_crc else Member("a.txt", Line(1))
        )
        with pytest.raises(ReadError) as err_r:
            list(ZIP.read(inp, DEFAULTS))
        assert err_r.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            ZIP.resolve(inp, target, DEFAULTS)
        assert err_res.value.kind == "damaged"

    mixed_ws = given(_zipped({"ok.txt": b"hello\n", "ws.txt": b"   \n"}), "mixed_ws.zip")
    assert ZIP.resolve(mixed_ws, Member("ws.txt", Line(1)), DEFAULTS) == "   "


def test_archive_empty_or_silent_only_yields_zero_pieces_consistently() -> None:
    samples = (
        _zipped({}), _zipped({"sub/": b""}), _zipped({"empty.txt": b""}),
        _zipped({"ws.txt": b"   \n"}), _zipped({"empty.csv": b""}), _zipped({"empty.json": b"{}"}),
    )
    for raw in samples:
        inp = given(raw, "empty.zip")
        assert list(ZIP.read(inp, DEFAULTS)) == []
        for loc in (Member("empty.txt", Line(1)), Member("empty.csv", Header()), Member("ws.txt", Line(2)), Line(1)):
            assert ZIP.resolve(inp, loc, DEFAULTS) is None

    ok_inp = given(_zipped({"ok.txt": b"hi\n"}), "ok.zip")
    assert ZIP.resolve(ok_inp, Member("missing.txt", Line(1)), DEFAULTS) is None
    assert ZIP.resolve(ok_inp, Line(1), DEFAULTS) is None


def test_archive_nested_zip_depth_one_allowed_and_depth_two_skipped() -> None:
    inner = _zipped({"stops.csv": b"id,name\n1,Elm\n"})
    plain_mime_zip = _zipped({"mimetype": b"text/plain", "note.txt": b"Inside note.\n"})
    empty_sub = _zipped({})
    outer_ok = _zipped({
        "pack/inner.zip": inner,
        "mime.zip": plain_mime_zip,
        "empty_sub.zip": empty_sub,
        "top.txt": b"Top note.\n",
    })
    inp_ok = given(outer_ok, "nested_ok.zip")
    got = list(ZIP.read(inp_ok, DEFAULTS))
    _assert_all_pieces_resolve(inp_ok, got)
    assert {p.locator.member for p in got} == {
        "pack/inner.zip/stops.csv", "mime.zip/mimetype", "mime.zip/note.txt", "top.txt",
    }
    assert any(p.locator == Member("pack/inner.zip/stops.csv", Row(1)) and "Elm" in p.text for p in got)
    assert any(p.locator == Member("mime.zip/note.txt", Line(1)) and "Inside note." in p.text for p in got)
    assert any(p.locator == Member("top.txt", Line(1)) for p in got)

    for lvl2 in (_zipped({"stops.csv": b"id\n1\n"}), _zipped({})):
        lvl1 = _zipped({"l2.zip": lvl2, "ok.txt": b"Ok inside l1.\n"})
        outer_deep = _zipped({"l1.zip": lvl1})
        inp_deep = given(outer_deep, "deep.zip")
        got_deep = list(ZIP.read(inp_deep, DEFAULTS))
        _assert_all_pieces_resolve(inp_deep, got_deep)
        notes = [p for p in got_deep if p.locator == Member("l1.zip/l2.zip", Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
        assert any(p.locator == Member("l1.zip/ok.txt", Line(1)) and p.text == "Ok inside l1." for p in got_deep)
        assert ZIP.resolve(inp_deep, Member("l1.zip/l2.zip/stops.csv", Row(1)), DEFAULTS) is None


def test_archive_safezip_and_nested_member_count_exact_boundary() -> None:
    cfg = settings(max_zip_members=3)
    ok_outer = given(_zipped({"a.txt": b"1\n", "b.txt": b"2\n", "c.txt": b"3\n"}), "count_ok.zip")
    got = list(ZIP.read(ok_outer, cfg))
    assert len(got) == 3
    assert ZIP.resolve(ok_outer, Member("c.txt", Line(1)), cfg) == "3"

    bad_outer = given(_zipped({"a.txt": b"1\n", "b.txt": b"2\n", "c.txt": b"3\n", "d.txt": b"4\n"}), "count_bad.zip")
    with pytest.raises(ReadError) as err_r:
        list(ZIP.read(bad_outer, cfg))
    assert err_r.value.kind == "too_large"
    with pytest.raises(ReadError) as err_res:
        ZIP.resolve(bad_outer, Member("a.txt", Line(1)), cfg)
    assert err_res.value.kind == "too_large"

    inner_2 = _zipped({"in1.txt": b"one\n", "in2.txt": b"two\n"})
    ok_nested = given(_zipped({"inner.zip": inner_2, "top.txt": b"top\n"}), "nested_count_ok.zip")
    got_nested = list(ZIP.read(ok_nested, cfg))
    assert {p.locator for p in got_nested} == {
        Member("inner.zip/in1.txt", Line(1)), Member("inner.zip/in2.txt", Line(1)), Member("top.txt", Line(1)),
    }
    assert ZIP.resolve(ok_nested, Member("inner.zip/in2.txt", Line(1)), cfg) == "two"

    inner_3 = _zipped({"in1.txt": b"1\n", "in2.txt": b"2\n", "in3.txt": b"3\n"})
    bad_nested = given(_zipped({"inner.zip": inner_3, "top.txt": b"top\n"}), "nested_count_bad.zip")
    with pytest.raises(ReadError) as err_nr:
        list(ZIP.read(bad_nested, cfg))
    assert err_nr.value.kind == "too_large"
    with pytest.raises(ReadError) as err_nres:
        ZIP.resolve(bad_nested, Member("inner.zip/in1.txt", Line(1)), cfg)
    assert err_nres.value.kind == "too_large"

    empty_stored = _zipped({}, zipfile.ZIP_STORED)
    stored_ok = given(_zipped({"e.zip": empty_stored, "a.txt": b"1\n", "b.txt": b"2\n"}, zipfile.ZIP_STORED), "sok.zip")
    assert {p.locator for p in ZIP.read(stored_ok, cfg)} == {Member("a.txt", Line(1)), Member("b.txt", Line(1))}
    stored_bad = given(
        _zipped({"e.zip": empty_stored, "a.txt": b"1\n", "b.txt": b"2\n", "c.txt": b"3\n"}, zipfile.ZIP_STORED),
        "sbad.zip",
    )
    with pytest.raises(ReadError) as err_sr:
        list(ZIP.read(stored_bad, cfg))
    assert err_sr.value.kind == "too_large"
    with pytest.raises(ReadError) as err_sres:
        ZIP.resolve(stored_bad, Member("a.txt", Line(1)), cfg)
    assert err_sres.value.kind == "too_large"


def test_archive_safezip_and_nested_total_bytes_exact_boundary() -> None:
    ok_flat = given(_zipped({"a.txt": b"x" * 40, "b.txt": b"y" * 60}), "tot_ok.zip")
    cfg_flat = settings(max_zip_total_bytes=100)
    assert len(list(ZIP.read(ok_flat, cfg_flat))) == 2
    assert ZIP.resolve(ok_flat, Member("b.txt", Line(1)), cfg_flat) == "y" * 60

    bad_flat = given(_zipped({"a.txt": b"x" * 40, "b.txt": b"y" * 61}), "tot_bad.zip")
    with pytest.raises(ReadError) as err_r:
        list(ZIP.read(bad_flat, cfg_flat))
    assert err_r.value.kind == "too_large"

    inner = _zipped({"a.txt": b"x" * 200})
    cfg_nested = settings(max_zip_total_bytes=250)
    ok_nested = given(_zipped({"inner.zip": inner, "top.txt": b"y" * 50}), "nested_tot_ok.zip")
    assert len(list(ZIP.read(ok_nested, cfg_nested))) == 2
    assert ZIP.resolve(ok_nested, Member("inner.zip/a.txt", Line(1)), cfg_nested) == "x" * 200

    bad_nested = given(_zipped({"inner.zip": inner, "top.txt": b"y" * 51}), "nested_tot_bad.zip")
    with pytest.raises(ReadError) as err_nr:
        list(ZIP.read(bad_nested, cfg_nested))
    assert err_nr.value.kind == "too_large"
    with pytest.raises(ReadError) as err_nres:
        ZIP.resolve(bad_nested, Member("inner.zip/a.txt", Line(1)), cfg_nested)
    assert err_nres.value.kind == "too_large"

    inner_stored = _zipped({"a.txt": b"x" * 200}, zipfile.ZIP_STORED)
    stored_outer = given(_zipped({"inner.zip": inner_stored, "top.txt": b"y" * 50}, zipfile.ZIP_STORED), "st.zip")
    stored_limit = len(inner_stored) + 50
    assert stored_limit > 250
    assert len(list(ZIP.read(stored_outer, settings(max_zip_total_bytes=stored_limit)))) == 2
    assert ZIP.resolve(stored_outer, Member("inner.zip/a.txt", Line(1)),
                       settings(max_zip_total_bytes=stored_limit)) == "x" * 200
    with pytest.raises(ReadError) as err_stl:
        list(ZIP.read(stored_outer, settings(max_zip_total_bytes=stored_limit - 1)))
    assert err_stl.value.kind == "too_large"
    with pytest.raises(ReadError) as err_stl_res:
        ZIP.resolve(stored_outer, Member("inner.zip/a.txt", Line(1)), settings(max_zip_total_bytes=stored_limit - 1))
    assert err_stl_res.value.kind == "too_large"

    inner_def = _zipped({"a.txt": b"x" * 500}, zipfile.ZIP_DEFLATED)
    def_in_stored = given(_zipped({"inner.zip": inner_def, "top.txt": b"y" * 50}, zipfile.ZIP_STORED), "dst.zip")
    assert len(inner_def) < 500
    assert len(list(ZIP.read(def_in_stored, settings(max_zip_total_bytes=550)))) == 2
    with pytest.raises(ReadError) as err_dst:
        list(ZIP.read(def_in_stored, settings(max_zip_total_bytes=549)))
    assert err_dst.value.kind == "too_large"


def test_archive_member_bytes_ratio_memory_and_chunk_exact_boundaries() -> None:
    m_cfg = settings(max_zip_member_bytes=100)
    assert len(list(ZIP.read(given(_zipped({"a.txt": b"x" * 100}), "m_ok.zip"), m_cfg))) == 1
    with pytest.raises(ReadError) as err_mb:
        list(ZIP.read(given(_zipped({"a.txt": b"x" * 101}), "m_bad.zip"), m_cfg))
    assert err_mb.value.kind == "too_large"

    ratio_ok = _zipped({"a.txt": b"abcdefghij" * 9})
    ratio_bad = _zipped({"a.txt": b"abcdefghij" * 10})
    cfg_ratio = settings(max_zip_ratio=6, zip_ratio_min_bytes=89)
    assert len(list(ZIP.read(given(ratio_ok, "r_ok.zip"), cfg_ratio))) == 1
    with pytest.raises(ReadError) as err_rb:
        list(ZIP.read(given(ratio_bad, "r_bad.zip"), cfg_ratio))
    assert err_rb.value.kind == "too_large"
    r_min_cfg = settings(max_zip_ratio=6, zip_ratio_min_bytes=100)
    assert len(list(ZIP.read(given(ratio_bad, "r_min.zip"), r_min_cfg))) == 1

    inner = _zipped({"a.txt": b"ok\n"})
    mem_ok = given(_zipped({"inner.zip": inner}), "mem_ok.zip")
    assert len(list(ZIP.read(mem_ok, settings(max_zip_memory_bytes=len(inner))))) == 1
    with pytest.raises(ReadError) as err_mem:
        list(ZIP.read(mem_ok, settings(max_zip_memory_bytes=len(inner) - 1)))
    assert err_mem.value.kind == "too_large"
    with pytest.raises(ReadError) as err_mem_res:
        ZIP.resolve(mem_ok, Member("inner.zip/a.txt", Line(1)), settings(max_zip_memory_bytes=len(inner) - 1))
    assert err_mem_res.value.kind == "too_large"

    sql_raw = _sample_sqlite()
    sql_zip = given(_zipped({"db.sqlite": sql_raw}), "sql_mem.zip")
    assert len(list(ZIP.read(sql_zip, settings(max_zip_memory_bytes=len(sql_raw))))) >= 1
    with pytest.raises(ReadError) as err_sql_mem:
        list(ZIP.read(sql_zip, settings(max_zip_memory_bytes=len(sql_raw) - 1)))
    assert err_sql_mem.value.kind == "too_large"
    with pytest.raises(ReadError) as err_sql_res:
        ZIP.resolve(sql_zip, Member("db.sqlite", TableRow("stops", 1)), settings(max_zip_memory_bytes=len(sql_raw) - 1))
    assert err_sql_res.value.kind == "too_large"

    stream_over_mem = given(_zipped({"big.txt": b"line\n" * 60}), "stream.zip")
    cfg_chunk = settings(max_zip_memory_bytes=20, max_chunk_chars=30)
    pieces = list(ZIP.read(stream_over_mem, cfg_chunk))
    assert len(pieces) > 1
    assert all(len(p.text) <= 30 for p in pieces)
    _assert_all_pieces_resolve(stream_over_mem, pieces, cfg_chunk)


def test_archive_peak_memory_is_bounded_across_many_sqlite_and_nested_zip_members(tmp_path: Path) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE stops(id TEXT, pad TEXT)")
    conn.execute("INSERT INTO stops VALUES ('S1', ?)", ("a" * 900_000,))
    db_raw = conn.serialize()
    conn.close()
    assert len(db_raw) > 900_000

    def write_zip(path: Path, count: int, nested: int) -> None:
        nested_zip = _zipped({"s0.sqlite": db_raw, "s1.sqlite": db_raw})
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for i in range(count):
                zf.writestr(f"m{i:02d}.sqlite", db_raw)
            for j in range(nested):
                zf.writestr(f"n{j}.zip", nested_zip)

    small_path, many_path = tmp_path / "small.zip", tmp_path / "many.zip"
    write_zip(small_path, 2, 0)
    write_zip(many_path, 10, 2)

    sum(1 for _ in ZIP.read(Input.from_path(small_path), DEFAULTS))
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        for _ in ZIP.read(Input.from_path(small_path), DEFAULTS):
            pass
        _, peak_small = tracemalloc.get_traced_memory()

        tracemalloc.reset_peak()
        it = ZIP.read(Input.from_path(many_path), DEFAULTS)
        first = next(it)
        assert first.locator.member == "m00.sqlite"
        _, peak_first = tracemalloc.get_traced_memory()
        remaining = sum(1 for _ in it)
        _, peak_many = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert remaining > 0
    assert peak_first < 5 * 1024 * 1024
    assert peak_many < 5 * 1024 * 1024
    assert peak_many < peak_small + 1_500_000


def test_archive_peak_memory_does_not_grow_with_nested_archives_or_nested_sqlite(tmp_path: Path) -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE stops(id TEXT, pad BLOB)")
    conn.execute("INSERT INTO stops VALUES ('S1', ?)", (b"a" * 1_200_000,))
    db_raw = conn.serialize()
    conn.close()
    nested_zip = _zipped({"s0.sqlite": db_raw, "s1.sqlite": db_raw}, zipfile.ZIP_STORED)

    def make_outer(name: str, nested_count: int) -> Path:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
            for idx in range(nested_count):
                zf.writestr(f"n{idx}.zip", nested_zip)
        return path

    one_path = make_outer("one_nested.zip", 1)
    four_path = make_outer("four_nested.zip", 4)

    def measure(path: Path) -> tuple[int, int, int]:
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            count = sum(1 for _ in ZIP.read(Input.from_path(path), DEFAULTS))
            cur, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            if was_enabled:
                gc.enable()
            gc.collect()
        return count, cur, peak

    sum(1 for _ in ZIP.read(Input.from_path(one_path), DEFAULTS))
    count_one, cur_one, peak_one = measure(one_path)
    count_four, cur_four, peak_four = measure(four_path)
    assert count_one == 4 and count_four == 16
    assert cur_one < 512 * 1024 and cur_four < 512 * 1024
    assert peak_four < 6 * 1024 * 1024
    assert peak_four < peak_one + 1_000_000


def test_archive_resolve_opens_only_cited_member_and_enclosing_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    inner = _zipped({"in1.txt": b"x\n", "in2.csv": b"id,v\n2,in\n"})
    raw = _zipped({
        "m1.txt": b"plain\n",
        "m2.sqlite": _sample_sqlite(),
        "m3.csv": b"id,v\n1,ok\n",
        "pack/inner.zip": inner,
        "doc.docx": _sample_docx(),
    })
    inp = given(raw, "lazy.zip")

    opened: list[tuple[str, str]] = []
    real_open = SafeZip.open

    def spy_open(self: SafeZip, member: str):
        opened.append((self.inp.name, member))
        return real_open(self, member)

    monkeypatch.setattr(SafeZip, "open", spy_open)

    assert ZIP.resolve(inp, Member("m3.csv", Row(1)), DEFAULTS) == "id: 1\nv: ok"
    assert set(opened) == {("lazy.zip", "m3.csv")}

    opened.clear()
    assert ZIP.resolve(inp, Member("pack/inner.zip/in2.csv", Row(1)), DEFAULTS) == "id: 2\nv: in"
    assert {m for _, m in opened} == {"pack/inner.zip", "in2.csv"}

    opened.clear()
    assert ZIP.resolve(inp, Member("missing.txt", Line(1)), DEFAULTS) is None
    assert opened == []

    opened.clear()
    assert ZIP.resolve(inp, Member("m1.txt/sub.txt", Line(1)), DEFAULTS) is None
    assert set(opened) == {("lazy.zip", "m1.txt")}

    opened.clear()
    assert ZIP.resolve(inp, Member("pack/inner.zip", Pointer()), DEFAULTS) is None
    assert {m for _, m in opened} == {"pack/inner.zip"}

    opened.clear()
    assert ZIP.resolve(inp, Line(1), DEFAULTS) is None
    assert opened == []


def test_archive_partially_read_member_emits_partial_note_and_resolves() -> None:
    partial_xlsx = _patch_member_zip(_sample_two_sheet_xlsx(), "xl/worksheets/sheet2.xml", "method", 9)
    inp = given(_zipped({"book.xlsx": partial_xlsx, "after.txt": b"Done.\n"}), "partial.zip")
    got = list(ZIP.read(inp, DEFAULTS))
    _assert_all_pieces_resolve(inp, got)

    assert any(p.locator == Member("book.xlsx", SheetRow("Sheet1", 1)) and p.text == "A1: Oak" for p in got)
    notes = [p for p in got if p.locator == Member("book.xlsx", Pointer())]
    assert len(notes) == 1 and notes[0].text.startswith("partially read member: ")
    assert ZIP.resolve(inp, Member("book.xlsx", Pointer()), DEFAULTS) == notes[0].text
    assert ZIP.resolve(inp, Member("book.xlsx", SheetRow("Sheet2", 1)), DEFAULTS) is None
    assert ZIP.resolve(inp, Member("book.xlsx", Pointer(("x",))), DEFAULTS) is None
    assert any(p.locator == Member("after.txt", Line(1)) and p.text == "Done." for p in got)

    small_cfg = settings(max_chunk_chars=25)
    small_pieces = list(ZIP.read(inp, small_cfg))
    chunks = [p for p in small_pieces if p.locator == Member("book.xlsx", Pointer())]
    assert len(chunks) >= 2 and chunks[0].continued is False and all(c.continued is True for c in chunks[1:])
    assert "".join(c.text for c in chunks) == notes[0].text
    assert ZIP.resolve(inp, Member("book.xlsx", Pointer()), small_cfg) == chunks[0].text


def test_archive_unknown_compression_member_emits_skip_note_and_reads_others() -> None:
    raw = _zipped({
        "m9.txt": b"hello world\n" * 10,
        "m99_aes.txt": b"hello world\n" * 10,
        "m99_plain.txt": b"hello world\n" * 10,
        "ok.txt": b"Kept.\n",
    })
    raw = _patch_member_zip(raw, "m9.txt", "method", 9)
    raw = _patch_member_zip(raw, "m99_aes.txt", "method", 99)
    raw = _patch_member_zip(raw, "m99_aes.txt", "flags", 1)
    raw = _patch_member_zip(raw, "m99_plain.txt", "method", 99)
    inp = given(raw, "methods.zip")
    got = list(ZIP.read(inp, DEFAULTS))
    _assert_all_pieces_resolve(inp, got)

    for bad_name in ("m9.txt", "m99_aes.txt", "m99_plain.txt"):
        notes = [p for p in got if p.locator == Member(bad_name, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
        assert ZIP.resolve(inp, Member(bad_name, Line(1)), DEFAULTS) is None
    assert any(p.locator == Member("ok.txt", Line(1)) and p.text == "Kept." for p in got)


def test_archive_reader_damaged_members_emit_skip_note_while_empty_members_stay_silent() -> None:
    bad_sheet1_xlsx = _patch_member_zip(_sample_xlsx(), "xl/worksheets/sheet1.xml", "method", 9)
    raw = _zipped({
        "empty_tag.xml": b"<a/>",
        "broken.xml": b"<a><b>",
        "bad_utf8.txt": b"\x80\x81",
        "bad_sub.zip": b"PK\x03\x04" + bytes(30),
        "bad_eocd.zip": b"PK\x05\x06" + b"\xff" * 20,
        "bad_sheet.xlsx": bad_sheet1_xlsx,
        "empty.txt": b"",
        "ws.txt": b"   \n",
        "empty.csv": b"",
        "empty.json": b"{}",
        "ok.txt": b"Valid.\n",
    })
    cfg = settings(text_encodings=("utf-8",))
    inp = given(raw, "damaged_members.zip")
    got = list(ZIP.read(inp, cfg))
    _assert_all_pieces_resolve(inp, got, cfg)

    expected_bad = ("empty_tag.xml", "broken.xml", "bad_utf8.txt", "bad_sub.zip", "bad_eocd.zip", "bad_sheet.xlsx")
    assert {p.locator.member for p in got} == {*expected_bad, "ok.txt"}
    for name in expected_bad:
        notes = [p for p in got if p.locator == Member(name, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
        assert ZIP.resolve(inp, Member(name, Pointer()), cfg) == notes[0].text
        assert ZIP.resolve(inp, Member(name, Line(1)), cfg) is None
    assert any(p.locator == Member("ok.txt", Line(1)) and p.text == "Valid." for p in got)
    assert ZIP.resolve(inp, Member("ok.txt", Pointer()), cfg) is None

    tl_inp = given(_zipped({"big.xml": b"<a>hello</a>", "ok.txt": b"hi\n"}), "tl.zip")
    tl_cfg = settings(max_xml_bytes=5)
    with pytest.raises(ReadError) as err_tl:
        list(ZIP.read(tl_inp, tl_cfg))
    assert err_tl.value.kind == "too_large"
    with pytest.raises(ReadError) as err_tl_res:
        ZIP.resolve(tl_inp, Member("big.xml", Pointer()), tl_cfg)
    assert err_tl_res.value.kind == "too_large"
    with pytest.raises(ReadError) as err_tl_mem:
        ZIP.resolve(tl_inp, Member("big.xml", Line(1)), tl_cfg)
    assert err_tl_mem.value.kind == "too_large"


def test_archive_nested_zip_like_members_deeper_than_limit_emit_skip_note() -> None:
    kmz = _zipped({"doc.kml": b"<kml/>"})
    epub = _zipped({"mimetype": b"application/epub+zip", "ch1.xhtml": b"<html/>"}, zipfile.ZIP_STORED)
    pptx = _zipped({"[Content_Types].xml": b"<Types/>", "ppt/presentation.xml": b"<p/>"})
    vsdx = _zipped({"[Content_Types].xml": b"<Types/>", "visio/document.xml": b"<v/>"})
    jar = _zipped({"META-INF/MANIFEST.MF": b"Manifest-Version: 1.0\n"})
    odp = _zipped({"mimetype": b"application/vnd.oasis.opendocument.presentation", "content.xml": b"<x/>"},
                  zipfile.ZIP_STORED)
    inner = _zipped({
        "map.kmz": kmz,
        "book.epub": epub,
        "app.jar": jar,
        "slides.pptx": pptx,
        "diagram.vsdx": vsdx,
        "deck.odp": odp,
        "lvl2.zip": _zipped({"stops.csv": b"id,name\n1,Elm\n"}),
        "empty2.zip": _zipped({}),
        "keep.txt": b"Inner ok.\n",
    })
    inp = given(_zipped({
        "inner.zip": inner, "top.kmz": kmz, "top.epub": epub,
        "top.pptx": pptx, "top.vsdx": vsdx, "top.jar": jar, "top.odp": odp,
        "user_dirs.zip": _zipped({
            "Visio/note.txt": b"Visio folder.\n",
            "PPT/note.txt": b"PPT folder.\n",
            "ppt/only.txt": b"Lower ppt.\n",
        }),
        "top.txt": b"Outer ok.\n",
    }), "deep_kinds.zip")
    got = list(ZIP.read(inp, DEFAULTS))
    _assert_all_pieces_resolve(inp, got)

    for top_pkg in ("top.kmz", "top.epub", "top.pptx", "top.vsdx", "top.jar", "top.odp"):
        notes = [p for p in got if p.locator == Member(top_pkg, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
        assert ZIP.resolve(inp, Member(top_pkg, Pointer()), DEFAULTS) == notes[0].text
    assert any(p.locator == Member("user_dirs.zip/Visio/note.txt", Line(1)) and p.text == "Visio folder." for p in got)
    assert any(p.locator == Member("user_dirs.zip/PPT/note.txt", Line(1)) and p.text == "PPT folder." for p in got)
    assert any(p.locator == Member("user_dirs.zip/ppt/only.txt", Line(1)) and p.text == "Lower ppt." for p in got)
    for rel in ("map.kmz", "book.epub", "app.jar", "slides.pptx", "diagram.vsdx", "deck.odp"):
        path = f"inner.zip/{rel}"
        notes = [p for p in got if p.locator == Member(path, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
        assert "nests a zip archive deeper than" not in notes[0].text
        assert ZIP.resolve(inp, Member(path, Pointer()), DEFAULTS) == notes[0].text
    for rel in ("lvl2.zip", "empty2.zip"):
        path = f"inner.zip/{rel}"
        notes = [p for p in got if p.locator == Member(path, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
        assert "nests a zip archive deeper than" in notes[0].text
        assert ZIP.resolve(inp, Member(path, Pointer()), DEFAULTS) == notes[0].text
    assert ZIP.resolve(inp, Member("inner.zip/lvl2.zip/stops.csv", Row(1)), DEFAULTS) is None
    assert any(p.locator == Member("inner.zip/keep.txt", Line(1)) and p.text == "Inner ok." for p in got)
    assert any(p.locator == Member("top.txt", Line(1)) and p.text == "Outer ok." for p in got)


def _corrupt_local_header_in_archive(data: bytes, member: str, kind: str) -> bytes:
    buf = bytearray(data)
    target = member.encode("utf-8")
    pos, local_pos = 0, None
    while (pos := buf.find(LOCAL, pos)) != -1:
        fn_len = int.from_bytes(buf[pos + 26:pos + 28], "little")
        if buf[pos + 30:pos + 30 + fn_len] == target:
            local_pos = pos
            break
        pos += 4
    assert local_pos is not None
    if kind == "magic":
        buf[local_pos:local_pos + 4] = b"PK\x00\x00"
    elif kind == "differ":
        buf[local_pos + 30] ^= 0x01
    else:
        cpos, other_cds = 0, []
        while (cpos := buf.find(CENTRAL, cpos)) != -1:
            fn_len = int.from_bytes(buf[cpos + 28:cpos + 30], "little")
            if buf[cpos + 46:cpos + 46 + fn_len] != target:
                other_cds.append(cpos)
            cpos += 4
        assert other_cds
        buf[other_cds[-1] + 42:other_cds[-1] + 46] = (local_pos + 1).to_bytes(4, "little")
    return bytes(buf)


def test_archive_corrupt_local_headers_and_nested_mimetype_raise_cleanly() -> None:
    base = _zipped({"p0.txt": b"zero\n", "a.txt": b"one\n"})
    for kind in ("magic", "differ", "overlap"):
        inp = given(_corrupt_local_header_in_archive(base, "a.txt", kind), "badhdr.zip")
        with pytest.raises(ReadError) as err_r:
            list(ZIP.read(inp, DEFAULTS))
        assert err_r.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            ZIP.resolve(inp, Member("a.txt", Line(1)), DEFAULTS)
        assert err_res.value.kind == "damaged"

    mime_zip = _zipped({"mimetype": b"text/plain", "note.txt": b"hi\n"}, zipfile.ZIP_STORED)
    ver99 = bytearray(_zipped({"x.txt": b"hi\n"}))
    ver99_cd = ver99.find(CENTRAL)
    ver99[ver99_cd + 6:ver99_cd + 8] = (99).to_bytes(2, "little")
    outer = _zipped({
        "mime_magic.zip": _corrupt_local_header_in_archive(mime_zip, "mimetype", "magic"),
        "mime_differ.zip": _corrupt_local_header_in_archive(mime_zip, "mimetype", "differ"),
        "mime_overlap.zip": _corrupt_local_header_in_archive(mime_zip, "mimetype", "overlap"),
        "empty_ver99.zip": b"PK\x05\x06" + b"\x00" * 18 + bytes(ver99),
        "ok.txt": b"Fine.\n",
    })
    outer_inp = given(outer, "nested_hdrs.zip")
    got = list(ZIP.read(outer_inp, DEFAULTS))
    _assert_all_pieces_resolve(outer_inp, got)
    for bad in ("mime_magic.zip", "mime_differ.zip", "mime_overlap.zip", "empty_ver99.zip"):
        notes = [p for p in got if p.locator == Member(bad, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
    assert any(p.locator == Member("ok.txt", Line(1)) and p.text == "Fine." for p in got)

    over_empty = b"PK\x05\x06" + b"\x00" * 18 + _zipped({"a.txt": b"1\n", "b.txt": b"2\n"})
    over_inp = given(_zipped({"sub.zip": over_empty}), "over_empty.zip")
    with pytest.raises(ReadError) as err_tl:
        list(ZIP.read(over_inp, settings(max_zip_members=1)))
    assert err_tl.value.kind == "too_large"


def test_archive_propagates_disk_eio_in_read_and_resolve() -> None:
    eio = OSError(errno.EIO, "Input/output error")
    for method in (zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2):
        raw = _zipped({"p0.txt": b"first\n", "a.txt": b"hello world\n" * 100}, method)
        pos, target = 0, b"a.txt"
        while (pos := raw.find(LOCAL, pos)) != -1:
            fn_len = int.from_bytes(raw[pos + 26:pos + 28], "little")
            ex_len = int.from_bytes(raw[pos + 28:pos + 30], "little")
            if raw[pos + 30:pos + 30 + fn_len] == target:
                payload_start = pos + 30 + fn_len + ex_len
                break
            pos += 4
        cd_start = raw.find(CENTRAL)

        class _EIOStream(io.BytesIO):
            def read(self, size: int | None = -1, start: int = payload_start, end: int = cd_start) -> bytes:
                if start <= self.tell() < end:
                    raise eio
                return super().read(size)

        inp = Input("eio.zip", len(raw), lambda data=raw, s=_EIOStream: s(data))
        with pytest.raises(OSError) as err_r:
            list(ZIP.read(inp, DEFAULTS))
        assert err_r.value.errno == errno.EIO
        with pytest.raises(OSError) as err_res:
            ZIP.resolve(inp, Member("a.txt", Line(1)), DEFAULTS)
        assert err_res.value.errno == errno.EIO


@pytest.mark.parametrize("layout", ["direct", "nested"])
@pytest.mark.parametrize("kind", ["valid_sqlite", "corrupt_sqlite", "valid_zip", "corrupt_zip", "corrupt_xlsx"])
def test_archive_memory_peak_bounded_for_twelve_members_direct_and_nested(
    tmp_path: Path, kind: str, layout: str,
) -> None:
    if kind == "valid_sqlite":
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE stops(id TEXT, pad BLOB)")
        conn.execute("INSERT INTO stops VALUES ('S1', ?)", (b"a" * 1_000_000,))
        member_bytes = conn.serialize()
        conn.close()
        ext, inner_loc = "sqlite", TableRow("stops", 1)
    elif kind == "corrupt_sqlite":
        member_bytes = b"SQLite format 3\x00" + b"x" * 1_000_000
        ext, inner_loc = "sqlite", Pointer()
    elif kind == "valid_zip":
        member_bytes = _zipped({"in.txt": b"ok\n", "pad.bin": b"\x00" + b"a" * 1_000_000}, zipfile.ZIP_STORED)
        ext, inner_loc = "zip", Line(1) if layout == "direct" else Pointer()
    elif kind == "corrupt_zip":
        member_bytes = b"PK\x03\x04" + b"x" * 1_000_000
        ext, inner_loc = "zip", Pointer()
    else:
        bad_sheet = (f'<worksheet xmlns="{XL_MAIN}"><sheetData>'
                     '<row r="1"><c r="A1" t="inlineStr"><is><t>Oak</t></is></c></row>'
                     '<broken>').encode("utf-8") + b"x" * 1_000_000
        member_bytes = _zipped({
            "[Content_Types].xml": b"<Types/>",
            "xl/workbook.xml": (f'<workbook xmlns="{XL_MAIN}" xmlns:r="{R_NS}">'
                                '<sheets><sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>'
                                ).encode("utf-8"),
            "xl/_rels/workbook.xml.rels": (f'<Relationships xmlns="{PKG_REL}">'
                                           f'<Relationship Id="rId1" Type="{R_NS}/worksheet" '
                                           'Target="worksheets/sheet1.xml"/></Relationships>').encode("utf-8"),
            "xl/worksheets/sheet1.xml": bad_sheet,
        }, zipfile.ZIP_STORED)
        ext, inner_loc = "xlsx", Pointer()

    nested_blob = _zipped({f"m.{ext}": member_bytes}, zipfile.ZIP_STORED) if layout == "nested" else b""

    def write_outer(n: int) -> Path:
        path = tmp_path / f"{kind}_{layout}_{n}.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
            for idx in range(n):
                if layout == "direct":
                    zf.writestr(f"m{idx:02d}.{ext}", member_bytes)
                else:
                    zf.writestr(f"sub{idx:02d}.zip", nested_blob)
        return path

    def target_loc(idx: int) -> Member:
        if layout == "direct":
            base = f"m{idx:02d}.{ext}"
            return Member(f"{base}/in.txt", inner_loc) if kind == "valid_zip" else Member(base, inner_loc)
        return Member(f"sub{idx:02d}.zip/m.{ext}", inner_loc)

    one_path, twelve_path = write_outer(1), write_outer(12)

    def measure(path: Path, n: int) -> tuple[int, int]:
        gc.enable()
        gc.collect()
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            inp_r = Input.from_path(path)
            got_count = sum(1 for _ in ZIP.read(inp_r, DEFAULTS))
            assert got_count > 0
            _, peak_read = tracemalloc.get_traced_memory()

            tracemalloc.reset_peak()
            inp_res = Input.from_path(path)
            for idx in range(n):
                resolved = ZIP.resolve(inp_res, target_loc(idx), DEFAULTS)
                assert resolved is not None and resolved != ""
            _, peak_res = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak_read, peak_res

    sum(1 for _ in ZIP.read(Input.from_path(one_path), DEFAULTS))
    peak_read_1, peak_res_1 = measure(one_path, 1)
    peak_read_12, peak_res_12 = measure(twelve_path, 12)
    assert peak_read_12 <= peak_read_1 + 1_500_000
    assert peak_res_12 <= peak_res_1 + 1_500_000


def test_archive_raised_errors_retain_no_context_or_inputs() -> None:
    bad_crc = _patched_zip(_zipped({"big.txt": b"x\n" * 500_000}), "crc", 12345)
    tl_xml = _zipped({"big.xml": b"<a>" + b"x" * 200_000 + b"</a>"})
    over_empty = _zipped({"sub.zip": b"PK\x05\x06" + b"\x00" * 18 + _zipped({"a.txt": b"1\n", "b.txt": b"2\n"})})
    cases = [
        (bad_crc, Member("big.txt", Line(499_999)), DEFAULTS),
        (tl_xml, Member("big.xml", Pointer()), settings(max_xml_bytes=5)),
        (over_empty, Member("sub.zip", Pointer()), settings(max_zip_members=1)),
    ]

    gc.collect()
    before_ids = {id(obj) for obj in gc.get_objects() if isinstance(obj, Input)}

    def exercise() -> None:
        for raw, loc, cfg in cases:
            try:
                list(ZIP.read(Input.from_bytes(raw, "err.zip"), cfg))
            except ReadError as err_r:
                assert err_r.__context__ is None and err_r.__cause__ is None
            else:
                raise AssertionError("expected ReadError")

            try:
                ZIP.resolve(Input.from_bytes(raw, "err.zip"), loc, cfg)
            except ReadError as err_res:
                assert err_res.__context__ is None and err_res.__cause__ is None
            else:
                raise AssertionError("expected ReadError")

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        exercise()
        leaked = [obj for obj in gc.get_objects() if isinstance(obj, Input) and id(obj) not in before_ids]
        assert leaked == []
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()


def test_archive_rejects_out_of_range_header_offsets_and_bad_utf8_names(tmp_path: Path) -> None:
    raw = _zipped({"ok.txt": b"First.\n", "second.txt": b"Second.\n"})
    eocd = raw.rfind(b"PK\x05\x06")
    cd_off = int.from_bytes(raw[eocd + 16:eocd + 20], "little")
    neg_off = bytearray(raw)
    neg_off[eocd + 16:eocd + 20] = (cd_off + 1).to_bytes(4, "little")

    c1 = raw.find(CENTRAL)
    c2 = raw.find(CENTRAL, c1 + 4)
    at_size = bytearray(raw)
    at_size[c2 + 42:c2 + 46] = len(raw).to_bytes(4, "little")

    bad_utf8 = bytearray(raw)
    bad_utf8[c1 + 8:c1 + 10] = (0x800).to_bytes(2, "little")
    bad_utf8[c1 + 46] = 0xFF

    for idx, blob in enumerate((bytes(neg_off), bytes(at_size), bytes(bad_utf8))):
        disk = tmp_path / f"outer_bad_{idx}.zip"
        disk.write_bytes(blob)
        for inp in (given(blob, "bad.zip"), Input.from_path(disk)):
            with pytest.raises(ReadError) as err_r:
                list(ZIP.read(inp, DEFAULTS))
            assert err_r.value.kind == "damaged" and err_r.value.__context__ is None
            with pytest.raises(ReadError) as err_res:
                ZIP.resolve(inp, Member("ok.txt", Line(1)), DEFAULTS)
            assert err_res.value.kind == "damaged" and err_res.value.__context__ is None

    outer = _zipped({
        "neg.zip": bytes(neg_off),
        "at_size.zip": bytes(at_size),
        "bad_utf8.zip": bytes(bad_utf8),
        "ok.txt": b"Outer ok.\n",
    })
    outer_inp = given(outer, "nested_bad_meta.zip")
    got = list(ZIP.read(outer_inp, DEFAULTS))
    _assert_all_pieces_resolve(outer_inp, got)
    for bad in ("neg.zip", "at_size.zip", "bad_utf8.zip"):
        notes = [p for p in got if p.locator == Member(bad, Pointer())]
        assert len(notes) == 1 and notes[0].text.startswith("skipped member: ")
    assert any(p.locator == Member("ok.txt", Line(1)) and p.text == "Outer ok." for p in got)

    nested_many = _zipped({"a.txt": b"1\n", "b.txt": b"2\n"})
    outer_many = given(_zipped({"nested.zip": nested_many}), "outer_one.zip")
    with pytest.raises(ReadError) as err_nested_tl:
        list(ZIP.read(outer_many, settings(max_zip_members=1)))
    assert err_nested_tl.value.kind == "too_large" and err_nested_tl.value.__context__ is None
    with pytest.raises(ReadError) as err_nested_res_tl:
        ZIP.resolve(outer_many, Member("nested.zip/a.txt", Line(1)), settings(max_zip_members=1))
    assert err_nested_res_tl.value.kind == "too_large" and err_nested_res_tl.value.__context__ is None


def test_archive_deterministic_fuzz_1000_mutations_only_succeed_or_raise_read_error(tmp_path: Path) -> None:
    sample_xlsx = _sample_xlsx()
    nested = _zipped({"in.txt": b"Inner line.\n"})
    base = _zipped({
        "note.txt": b"Hello world.\n",
        "stops.csv": b"id,name\n1,Elm\n",
        "sub.zip": nested,
        "book.xlsx": sample_xlsx,
        "парк.txt": b"Park.\n",
    })
    fuzz_path = tmp_path / "fuzz.zip"
    rng = random.Random(65307)
    epos_base = base.rfind(b"PK\x05\x06")
    cpos_base = base.find(CENTRAL)
    assert epos_base != -1 and cpos_base != -1

    for idx in range(1000):
        buf = bytearray(base)
        mode = idx % 5
        if mode == 0:
            for _ in range(rng.randint(1, 3)):
                pos = rng.randrange(len(buf))
                buf[pos] ^= rng.randint(1, 255)
        elif mode == 1:
            off = rng.choice((8, 10, 12, 16, 20))
            width = 2 if off in (8, 10, 20) else 4
            val = rng.choice((0, 1, 5, 50, 9999, 0x7FFFFFFF, 0xFFFFFFFF, rng.randrange(len(buf) * 3)))
            buf[epos_base + off:epos_base + off + width] = (val & ((1 << (8 * width)) - 1)).to_bytes(width, "little")
        elif mode == 2:
            pick = rng.randrange(3)
            if pick == 0:
                val = rng.choice((0, 1, 50000, 0xFFFFFFFF, rng.randrange(len(buf) * 2)))
                buf[cpos_base + 42:cpos_base + 46] = val.to_bytes(4, "little")
            elif pick == 1:
                buf[cpos_base + 8:cpos_base + 10] = (0x800).to_bytes(2, "little")
                buf[cpos_base + 46] = 0xFF
            else:
                pos = rng.randrange(cpos_base, len(buf))
                buf[pos] ^= rng.randint(1, 255)
        elif mode == 3:
            buf = buf[:rng.randrange(0, len(buf))]
        else:
            pos = rng.randrange(len(buf))
            buf[pos:pos + 2] = b"\xff\xfe"

        raw = bytes(buf)
        fuzz_path.write_bytes(raw)
        inp = Input.from_bytes(raw, "fuzz.zip") if idx % 2 == 0 else Input.from_path(fuzz_path)
        for op in (
            lambda target_inp=inp: list(ZIP.read(target_inp, DEFAULTS)),
            lambda target_inp=inp: ZIP.resolve(target_inp, Member("note.txt", Line(1)), DEFAULTS),
            lambda target_inp=inp: ZIP.resolve(target_inp, Member("sub.zip/in.txt", Line(1)), DEFAULTS),
            lambda target_inp=inp: ZIP.resolve(target_inp, Member("book.xlsx", SheetRow("Parks", 2)), DEFAULTS),
        ):
            try:
                op()
            except ReadError as err:
                assert err.__context__ is None and err.__cause__ is None


def test_archive_max_zip_depth_exact_boundary_and_one_over() -> None:
    l3 = _zipped({"deep.txt": b"Level 3.\n"})
    l2 = _zipped({"l3.zip": l3, "ok2.csv": b"id,v\n1,Two\n"})
    l1 = _zipped({"l2.zip": l2, "ok1.txt": b"Level 1.\n"})
    outer = given(_zipped({"l1.zip": l1, "top.txt": b"Top.\n"}), "depth.zip")

    cfg1 = settings(max_zip_depth=1)
    got1 = list(ZIP.read(outer, cfg1))
    _assert_all_pieces_resolve(outer, got1, cfg1)
    assert any(p.locator == Member("l1.zip/ok1.txt", Line(1)) and p.text == "Level 1." for p in got1)
    note1 = next(p for p in got1 if p.locator == Member("l1.zip/l2.zip", Pointer()))
    assert note1.text == "skipped member: l1.zip/l2.zip nests a zip archive deeper than 1 level."
    assert ZIP.resolve(outer, Member("l1.zip/l2.zip", Pointer()), cfg1) == note1.text
    assert ZIP.resolve(outer, Member("l1.zip/l2.zip/ok2.csv", Row(1)), cfg1) is None

    cfg2 = settings(max_zip_depth=2)
    got2 = list(ZIP.read(outer, cfg2))
    _assert_all_pieces_resolve(outer, got2, cfg2)
    assert any(p.locator == Member("l1.zip/l2.zip/ok2.csv", Row(1)) and p.text == "id: 1\nv: Two" for p in got2)
    assert ZIP.resolve(outer, Member("l1.zip/l2.zip/ok2.csv", Row(1)), cfg2) == "id: 1\nv: Two"
    assert ZIP.resolve(outer, Member("l1.zip/l2.zip", Pointer()), cfg2) is None
    note2 = next(p for p in got2 if p.locator == Member("l1.zip/l2.zip/l3.zip", Pointer()))
    assert note2.text == "skipped member: l1.zip/l2.zip/l3.zip nests a zip archive deeper than 2 levels."
    assert ZIP.resolve(outer, Member("l1.zip/l2.zip/l3.zip", Pointer()), cfg2) == note2.text
    assert ZIP.resolve(outer, Member("l1.zip/l2.zip/l3.zip/deep.txt", Line(1)), cfg2) is None


def test_archive_sniff_windows_1_to_64_match_default_from_bytes_and_path(tmp_path: Path) -> None:
    ifc_raw = (
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
        b"DATA;\n#1=IFCWALL('G1',$,'Wall',$,$,$,$,'W-1');\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    raw = _zipped({
        "n.zip": _zipped({"in.txt": b"Nested line.\n"}),
        "e.zip": _zipped({}),
        "d.pdf": text_pdf([["Green corridor"]]),
        "db.sqlite": _sample_sqlite(gpkg=False),
        "zones.gpkg": _sample_sqlite(gpkg=True),
        "doc.docx": _sample_docx(),
        "book.xlsx": _sample_xlsx(),
        "sheet.ods": _sample_ods(),
        "wall.ifc": ifc_raw,
        "stops.csv": b"id,name\n1,Oak\n",
        "items.json": b'[{"id": "A1", "count": 5}]',
        "page.html": b"<!DOCTYPE html><html><body><h1>Parks</h1><p>Open.</p></body></html>",
        "top.txt": b"Top note.\n",
    })
    disk = tmp_path / "windows.zip"
    disk.write_bytes(raw)

    expected = list(ZIP.read(given(raw, "windows.zip"), DEFAULTS))
    assert not any(p.text.startswith("skipped member:") for p in expected)
    assert {p.locator.member for p in expected} == {
        "n.zip/in.txt", "d.pdf", "db.sqlite", "zones.gpkg", "doc.docx", "book.xlsx",
        "sheet.ods", "wall.ifc", "stops.csv", "items.json", "page.html", "top.txt",
    }

    for sniff in range(1, 65):
        cfg = settings(sniff_bytes=sniff)
        assert list(ZIP.read(given(raw, "windows.zip"), cfg)) == expected
        assert list(ZIP.read(Input.from_path(disk), cfg)) == expected

    exp_pdf = ZIP.resolve(given(raw, "windows.zip"), Member("d.pdf", Page(1)), DEFAULTS)
    exp_db = ZIP.resolve(given(raw, "windows.zip"), Member("db.sqlite", TableRow("stops", 1)), DEFAULTS)
    assert exp_pdf is not None and exp_db is not None
    for sniff in (1, 2, 3, 4, 15, 16):
        cfg = settings(sniff_bytes=sniff)
        for inp in (given(raw, "windows.zip"), Input.from_path(disk)):
            assert ZIP.resolve(inp, Member("n.zip/in.txt", Line(1)), cfg) == "Nested line."
            assert ZIP.resolve(inp, Member("e.zip", Pointer()), cfg) is None
            assert ZIP.resolve(inp, Member("d.pdf", Page(1)), cfg) == exp_pdf
            assert ZIP.resolve(inp, Member("db.sqlite", TableRow("stops", 1)), cfg) == exp_db


def test_archive_reads_at_max_allowed_zip_depth_32_without_recursion_error(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.toml"
    cfg_path.write_text("[readers]\nmax_zip_depth = 32\n", encoding="utf-8")
    cfg32 = load_reader_settings(cfg_path)

    blob = _zipped({"leaf.txt": b"Too deep.\n"}, zipfile.ZIP_STORED)
    blob = _zipped({"l33.zip": blob, "ok32.txt": b"At 32.\n"}, zipfile.ZIP_STORED)
    for level in range(32, 0, -1):
        blob = _zipped({f"l{level:02d}.zip": blob}, zipfile.ZIP_STORED)
    inp = given(blob, "deep32.zip")

    prefix = "/".join(f"l{level:02d}.zip" for level in range(1, 33))
    got = list(ZIP.read(inp, cfg32))
    _assert_all_pieces_resolve(inp, got, cfg32)
    assert any(p.locator == Member(f"{prefix}/ok32.txt", Line(1)) and p.text == "At 32." for p in got)
    assert ZIP.resolve(inp, Member(f"{prefix}/ok32.txt", Line(1)), cfg32) == "At 32."
    note = next(p for p in got if p.locator == Member(f"{prefix}/l33.zip", Pointer()))
    assert note.text == f"skipped member: {prefix}/l33.zip nests a zip archive deeper than 32 levels."
    assert ZIP.resolve(inp, Member(f"{prefix}/l33.zip", Pointer()), cfg32) == note.text
    assert ZIP.resolve(inp, Member(f"{prefix}/l33.zip/leaf.txt", Line(1)), cfg32) is None
