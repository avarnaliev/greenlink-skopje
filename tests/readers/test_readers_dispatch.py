import codecs
import errno
import io
import json
import re
import sqlite3
import zipfile
from pathlib import Path

import pytest

from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.archive import ZIP
from genai_skopje.readers.dispatch import choose_reader
from genai_skopje.readers.docx import DOCX
from genai_skopje.readers.geotiff import GEOTIFF
from genai_skopje.readers.html import HTML
from genai_skopje.readers.ifc import IFC
from genai_skopje.readers.jpeg import JPEG
from genai_skopje.readers.jsondoc import CITYJSON, GEOJSON, JSON
from genai_skopje.readers.las import LAS
from genai_skopje.readers.ods import ODS
from genai_skopje.readers.pdf import PDF
from genai_skopje.readers.sqlite import GPKG, SQLITE
from genai_skopje.readers.tables import TABLE
from genai_skopje.readers.text import MARKDOWN, TEXT
from genai_skopje.readers.xlsx import XLSX
from genai_skopje.readers.xml import GML, XML, XSD
from pdffixtures import text_pdf
from readerfixtures import DEFAULTS, given, settings
from test_readers_zip import patched


def zipped(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _sqlite_bytes(setup_fn, *, app_id: bytes | None = None) -> bytes:
    conn = sqlite3.connect(":memory:")
    setup_fn(conn)
    raw = bytearray(conn.serialize())
    conn.close()
    if app_id is not None:
        raw[68:72] = app_id
    return bytes(raw)


@pytest.mark.parametrize("content, what, package", [
    # Workbooks, HTML, XML, SQLite/GPKG, IFC, plain ZIP, and PDF are all read; these formats stay for later.
    (zipped({"[Content_Types].xml": b"<x/>", "xl/workbook.bin": b"\x00"}), "an OOXML binary spreadsheet (.xlsb)",
     "a later package"),
    (zipped({"mimetype": b"application/vnd.oasis.opendocument.text", "content.xml": b"<x/>"}),
     "an OpenDocument document", "B2"),
    (zipped({"mimetype": b"application/vnd.oasis.opendocument.presentation", "content.xml": b"<x/>"}),
     "an OpenDocument document", "B2"),
    (zipped({"mimetype": b"application/epub+zip"}), "an EPUB document", "B2"),
    (zipped({"[Content_Types].xml": b"<Types/>", "ppt/presentation.xml": b"<p/>"}),
     "an OOXML presentation (.pptx)", "a later package"),
    (zipped({"[Content_Types].xml": b"<Types/>", "visio/document.xml": b"<v/>"}),
     "an OOXML drawing (.vsdx)", "a later package"),
    (zipped({"[Content_Types].xml": b"<Types/>", "FixedDocSeq.fdseq": b"<x/>"}),
     "an OOXML package", "a later package"),
    (zipped({"mimetype": b"application/vnd.oasis.opendocument.graphics", "content.xml": b"<x/>"}),
     "an OpenDocument document", "B2"),
    (zipped({"META-INF/manifest.xml": b"<manifest/>", "content.xml": b"<x/>"}),
     "an OpenDocument document", "B2"),
    (zipped({"META-INF/MANIFEST.MF": b"Manifest-Version: 1.0\n", "App.class": b"\xca\xfe\xba\xbe"}),
     "a Java archive (.jar)", "a later package"),
    (zipped({"doc.kml": b"<kml/>"}), "a Keyhole Markup Language archive (.kmz)", "a later package"),
    (zipped({"doc.kml": b"<kml/>", "META-INF/MANIFEST.MF": b"Manifest-Version: 1.0\n"}),
     "a Keyhole Markup Language archive (.kmz)", "a later package"),
    (zipped({"parks.KML": b"<kml/>", "files/pin.png": b"x"}), "a Keyhole Markup Language archive (.kmz)",
     "a later package"),
    (b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP203'));\nENDSEC;\nDATA;\n#1=PART('x');\nENDSEC;\nEND-ISO-10303-21;\n",
     "an ISO 10303-21 STEP model", "a later package"),
], ids=["xlsb", "odt", "odp", "epub", "pptx", "vsdx", "ooxml-xps", "odg",
        "odf-manifest", "jar", "kmz-doc", "kmz-with-manifest", "kmz-upper", "step-non-ifc"])
def test_a_format_of_a_later_package_is_unsupported_and_names_it(content: bytes, what: str, package: str) -> None:
    where = package if package == "a later package" else f"package {package}"
    with pytest.raises(ReadError, match=f"file.txt is {re.escape(what)}.*; it is read in {where}") as error:
        choose_reader(given(content, "file.txt"), DEFAULTS)

    assert error.value.kind == "unsupported"


def test_sqlite_and_gpkg_are_chosen_by_content_not_extension() -> None:
    plain_db = _sqlite_bytes(lambda c: c.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, name TEXT)"))
    gpkg_app = _sqlite_bytes(lambda c: c.execute("CREATE TABLE t(id INT)"), app_id=b"GPKG")
    gp10_app = _sqlite_bytes(lambda c: c.execute("CREATE TABLE t(id INT)"), app_id=b"GP10")
    gpkg_tbl = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)"),
        c.execute("CREATE TABLE trees(fid INT)"),
    ))
    corrupt_sql = b"SQLite format 3\x00" + b"\xff" * 100

    for name in ("a.sqlite", "a.gpkg", "a.txt", "noext"):
        assert choose_reader(given(plain_db, name), DEFAULTS) is SQLITE
    assert choose_reader(given(plain_db, "a.sqlite"), settings(sniff_bytes=2)) is SQLITE
    assert choose_reader(given(corrupt_sql, "bad.db"), DEFAULTS) is SQLITE

    for content in (gpkg_app, gp10_app, gpkg_tbl):
        for name in ("layers.sqlite", "layers.txt", "noext"):
            assert choose_reader(given(content, name), DEFAULTS) is GPKG
    assert choose_reader(given(gpkg_app, "map.bin"), settings(sniff_bytes=2)) is GPKG
    assert choose_reader(given(gpkg_tbl, "over.sqlite"), settings(max_sqlite_bytes=100)) is SQLITE


def test_ifc_is_chosen_by_step_header_and_ifc_file_schema() -> None:
    short_lead = [
        (b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
         b"DATA;\n#1=IFCWALL('G');\nENDSEC;\nEND-ISO-10303-21;\n"),
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC2X3'));\nENDSEC;\nDATA;\n#1=IFCWALL('G');\nENDSEC;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4X3_ADD2'));\nENDSEC;\nDATA;\n#1=IFCWALL('G');\nENDSEC;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('ifc4'));\nENDSEC;\nDATA;\n#1=IFCWALL('G');\nENDSEC;\n",
        codecs.BOM_UTF8 + b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\nENDSEC;\n",
        (b"ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('not FILE_SCHEMA((AP203))'),'2;1');\n"
         b"FILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=IFCWALL('G');\nENDSEC;\n"),
    ]
    for content in short_lead:
        for name in ("m.ifc", "m.txt", "m.csv", "m.md", "noext"):
            assert choose_reader(given(content, name), DEFAULTS) is IFC
        assert choose_reader(given(content, "m.txt"), settings(sniff_bytes=4)) is IFC

    commented = (
        codecs.BOM_UTF8 + b"  \n/* lead */\nISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\nENDSEC;\n"
    )
    assert choose_reader(given(commented, "m.txt"), DEFAULTS) is IFC
    assert choose_reader(given(commented, "m.txt"), settings(sniff_bytes=20)) is IFC

    non_ifc = (
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n#1=PART('x');\nENDSEC;\n"
    )
    with pytest.raises(ReadError, match="STEP model") as err_cad:
        choose_reader(given(non_ifc, "cad.ifc"), DEFAULTS)
    assert err_cad.value.kind == "unsupported"

    for bad_hdr in (
        b"ISO-10303-21;\n",
        b"ISO-10303-21;\nHEADER\n",
        b"ISO-10303-21;\nHEADER;",
        b"ISO-10303-21;\nHEADER;\nENDSEC;\n",
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(($));\nENDSEC;\n",
    ):
        with pytest.raises(ReadError) as err_dmg:
            choose_reader(given(bad_hdr, "bad.ifc"), DEFAULTS)
        assert err_dmg.value.kind == "damaged"

    for huge_hdr in (
        b"ISO-10303-21;\n/* " + b"x" * 200,
        b"ISO-10303-21;\nHEADER;\n/* " + b"x" * 200,
    ):
        with pytest.raises(ReadError) as err_tl:
            choose_reader(given(huge_hdr, "huge.ifc"), settings(sniff_bytes=16, max_ifc_bytes=64))
        assert err_tl.value.kind == "too_large" and err_tl.value.__context__ is None

    assert choose_reader(given(b"ISO-10303-21: standard overview\n", "note.txt"), DEFAULTS) is TEXT
    assert choose_reader(given(b"ISO-10303-21 is a STEP standard\n", "note.txt"), DEFAULTS) is TEXT
    assert choose_reader(given(b"ISO", "short.txt"), DEFAULTS) is TEXT
    assert choose_reader(given(b"   " * 20, "spaces.txt"), settings(sniff_bytes=16)) is TEXT
    assert choose_reader(given(b"ISO-10303-21;col2\n1;2\n", "step.csv"), DEFAULTS) is TABLE


def test_plain_zip_and_empty_zip_go_to_zip_reader_while_packages_keep_theirs() -> None:
    plain = zipped({"stops.txt": b"id,name\n1,a\n"})
    empty = zipped({})
    nested_kml = zipped({"sub/map.kml": b"<kml/>"})

    for name in ("feed.zip", "feed.txt", "noext"):
        assert choose_reader(given(plain, name), DEFAULTS) is ZIP
    assert choose_reader(given(plain, "feed.bin"), settings(sniff_bytes=2)) is ZIP
    assert choose_reader(given(empty, "empty.zip"), DEFAULTS) is ZIP
    assert choose_reader(given(empty, "empty.txt"), DEFAULTS) is ZIP
    assert choose_reader(given(nested_kml, "data.zip"), DEFAULTS) is ZIP

    for folder_zip in (
        zipped({"Visio/plan.pdf": text_pdf([["Plan"]]), "notes.txt": b"Note.\n"}),
        zipped({"Visio/only.txt": b"Diagram note.\n"}),
        zipped({"PPT/notes.txt": b"Slide notes.\n", "readme.txt": b"Read me.\n"}),
        zipped({"ppt/notes.txt": b"Only ppt.\n"}),
        zipped({"ppt/presentation.xml": b"<p>xml</p>"}),
        zipped({"visio/document.xml": b"<v>xml</v>"}),
    ):
        assert choose_reader(given(folder_zip, "user.zip"), DEFAULTS) is ZIP


def test_content_to_reader_table_covers_all_eighteen_readers() -> None:
    sample_xlsx = zipped({
        "[Content_Types].xml": b"<Types/>",
        "xl/workbook.xml": b"<workbook/>",
    })
    sample_ods = zipped({
        "mimetype": b"application/vnd.oasis.opendocument.spreadsheet",
        "content.xml": b"<office:document-content/>",
    })
    sample_docx = zipped({
        "[Content_Types].xml": b"<Types/>",
        "_rels/.rels": b"<Relationships/>",
        "word/document.xml": b"<w:document/>",
    })
    sample_pdf = text_pdf([["Canopy target"]])
    sample_sqlite = _sqlite_bytes(lambda c: c.execute("CREATE TABLE t(id INT)"))
    sample_gpkg = _sqlite_bytes(lambda c: c.execute("CREATE TABLE t(id INT)"), app_id=b"GPKG")
    sample_ifc = (
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\n"
        b"DATA;\n#1=IFCWALL('G');\nENDSEC;\nEND-ISO-10303-21;\n"
    )
    sample_zip = zipped({"notes.txt": b"Plain words.\n"})

    cases = [
        (b"Just prose.\n", "doc.bin", TEXT),
        (b"# Heading\nBody text.\n", "doc.bin", MARKDOWN),
        (b"id,name\n1,Oak\n2,Elm\n", "doc.bin", TABLE),
        (b'[{"id": 1}, {"id": 2}]', "doc.bin", JSON),
        (json.dumps({"type": "FeatureCollection", "features": []}).encode(), "doc.bin", GEOJSON),
        (json.dumps({"type": "CityJSON", "CityObjects": {}}).encode(), "doc.bin", CITYJSON),
        (b"<!DOCTYPE html><html><body>Hi</body></html>", "doc.bin", HTML),
        (b'<?xml version="1.0"?><parks><park>Oak</park></parks>', "doc.bin", XML),
        (b'<?xml version="1.0"?><xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"/>', "doc.bin", XSD),
        (b'<?xml version="1.0"?><wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs" '
         b'xmlns:gml="http://www.opengis.net/gml"/>', "doc.bin", GML),
        (sample_docx, "doc.bin", DOCX),
        (sample_xlsx, "doc.bin", XLSX),
        (sample_ods, "doc.bin", ODS),
        (sample_pdf, "doc.bin", PDF),
        (sample_sqlite, "doc.bin", SQLITE),
        (sample_gpkg, "doc.bin", GPKG),
        (sample_ifc, "doc.bin", IFC),
        (sample_zip, "doc.bin", ZIP),
        (zipped({"Visio/plan.pdf": text_pdf([["Plan"]]), "PPT/notes.txt": b"Hi\n"}), "folders.zip", ZIP),
        (zipped({"[Content_Types].xml": b"<Types/>", "ppt/presentation.xml": b"<p/>"}), "slides.pptx", None),
        (zipped({"[Content_Types].xml": b"<Types/>", "visio/document.xml": b"<v/>"}), "diagram.vsdx", None),
        (zipped({"META-INF/MANIFEST.MF": b"Manifest-Version: 1.0\n"}), "app.jar", None),
        (zipped({"mimetype": b"application/vnd.oasis.opendocument.presentation", "content.xml": b"<x/>"}),
         "deck.odp", None),
        (zipped({"mimetype": b"application/vnd.oasis.opendocument.text", "content.xml": b"<x/>"}), "note.odt", None),
        (zipped({"[Content_Types].xml": b"<Types/>", "xl/workbook.bin": b"\x00"}), "book.xlsb", None),
        (zipped({"[Content_Types].xml": b"<Types/>", "3D/3dmodel.model": b"<model/>"}), "mesh.zip", None),
        (zipped({"META-INF/manifest.xml": b"<manifest/>", "content.xml": b"<x/>"}), "doc.zip", None),
    ]
    chosen = []
    for raw, name, expected in cases:
        if expected is None:
            with pytest.raises(ReadError) as err_unsup:
                choose_reader(given(raw, name), DEFAULTS)
            assert err_unsup.value.kind == "unsupported"
        else:
            spec = choose_reader(given(raw, name), DEFAULTS)
            assert spec is expected
            chosen.append(spec.name)
    assert len(set(chosen)) == 18


@pytest.mark.parametrize("header", [b"%PDF-1.4\n", b"%PDF-1.7\n", b"%PDF-2.0\n", b"%PDF-"],
                         ids=["1.4", "1.7", "2.0", "bare-dash"])
@pytest.mark.parametrize("name", ["plan.pdf", "PLAN.PDF", "plan.txt", "noext"])
def test_a_pdf_header_goes_to_the_pdf_reader_whatever_the_name(header: bytes, name: str) -> None:
    # The content decides (#670, 19.11.2026).
    assert choose_reader(given(header + b"%\xe2\xe3\xcf\xd3\n", name), DEFAULTS) is PDF
    assert choose_reader(given(header + b"%\xe2\xe3\xcf\xd3\n\x00", name), DEFAULTS) is PDF
    assert choose_reader(given(header, name), DEFAULTS) is PDF


def test_a_pdf_header_is_seen_through_a_sniff_window_shorter_than_it() -> None:
    assert choose_reader(given(b"%PDF-1.7\n", "plan.pdf"), settings(sniff_bytes=2)) is PDF
    assert choose_reader(given(b"%PDF-1.7\n", "plan.pdf"), settings(sniff_bytes=4)) is PDF


@pytest.mark.parametrize("sniff_bytes", [DEFAULTS.sniff_bytes, 2], ids=["default-window", "two-byte-window"])
@pytest.mark.parametrize("content", [b"%PDF", b"%PDF\n", b"%PDF 1.7\n", b"%PDF\x00"],
                         ids=["four-bytes", "newline", "space", "nul"])
def test_a_pdf_magic_without_the_dash_is_damaged_with_an_exact_message(content: bytes, sniff_bytes: int) -> None:
    # A PDF header has a version after "%PDF-" (review 1, 19.11.2026).
    with pytest.raises(ReadError) as error:
        choose_reader(given(content, "plan.pdf"), settings(sniff_bytes=sniff_bytes))

    assert (error.value.kind, str(error.value)) == ("damaged",
                                                    "plan.pdf starts like a PDF document but has no version.")


@pytest.mark.parametrize("content", [b"%PD-1.7\n", b" %PDF-1.7\n"], ids=["short-magic", "leading-space"])
def test_text_that_only_looks_like_a_pdf_header_is_text(content: bytes) -> None:
    assert choose_reader(given(content, "plan.pdf"), DEFAULTS) is TEXT


@pytest.mark.parametrize("content, name, spec", [
    (zipped({"[Content_Types].xml": b"<x/>", "xl/workbook.xml": b"<w/>"}), "book.xlsx", XLSX),
    (zipped({"[Content_Types].xml": b"<x/>", "xl/workbook.xml": b"<w/>", "xl/vbaProject.bin": b"\x00"}),
     "book.xlsm", XLSX),
    (zipped({"[Content_Types].xml": b"<x/>", "xl/workbook.xml": b"<w/>"}), "noext", XLSX),
    (zipped({"mimetype": b"application/vnd.oasis.opendocument.spreadsheet", "content.xml": b"<x/>"}), "book.ods",
     ODS),
    (zipped({"mimetype": b"application/vnd.oasis.opendocument.spreadsheet", "content.xml": b"<x/>"}), "book.zip",
     ODS),
], ids=["xlsx", "xlsm", "xlsx-without-extension", "ods", "ods-named-zip"])
def test_a_workbook_goes_to_its_reader_by_its_content(content: bytes, name: str, spec: object) -> None:
    assert choose_reader(given(content, name), DEFAULTS) is spec


@pytest.mark.parametrize("content, name, spec", [
    (zipped({"word/document.xml": b"<w:document/>"}), "notes.docx", DOCX),
    (zipped({"word/document.xml": b"<w:document/>"}), "notes.zip", DOCX),
    (b"<!DOCTYPE html><html><body>x</body></html>", "file.txt", HTML),
    (b'<!DOCTYPE html><html><head><meta charset="windows-1251"></head><body>\x81\xee\xf0\xf7\xe5</body></html>',
     "page.html", HTML),
    (b'<!DOCTYPE html><meta charset="windows-1251"><body>\x81\xee\xf0\xf7\xe5</body>', "page.php", HTML),
    (b'<meta charset="windows-1251"><p>\x81\xee\xf0\xf7\xe5</p>', "frag.html", HTML),
    (b"<html><body>x</body></html>", "page.xml", HTML),
    (b"<section><p>Fragment</p></section>", "frag.html", HTML),
    (b'  <?xml version="1.0"?><a/>', "file.txt", XML),
    ('<?xml version="1.0" encoding="windows-1251"?><doc>ЃЌЏ</doc>'.encode("cp1251"), "data.xml", XML),
    ('<?xml version="1.0" encoding="windows-1251"?><doc>ЃЌЏ</doc>'.encode("cp1251"), "data.txt", XML),
    (b'<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"/>', "file.xml", XSD),
    (b'<?xml version="1.0"?><complexType name="A"/>', "types.xsd", XSD),
    (b'<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs" xmlns:gml="http://www.opengis.net/gml"/>',
     "layer.xml", GML),
    (b'<FeatureCollection xmlns="urn:items"><item>1</item></FeatureCollection>', "items.xml", XML),
    (b'<schema xmlns="urn:db"><table/></schema>', "db.xml", XML),
    (b"<kml><Document/></kml>", "map.kml", XML),
], ids=["docx", "docx-named-zip", "html-doctype-in-txt", "html-cp1251-meta", "html-cp1251-php",
        "html-cp1251-meta-frag", "html-root-in-xml", "html-fragment", "xml-prolog-in-txt", "xml-cp1251-decl",
        "xml-cp1251-in-txt", "xsd-ns-in-xml", "xsd-suffix", "gml-ns-in-xml",
        "non-gml-feature-collection-in-xml", "non-xsd-schema-in-xml", "kml-as-xml"])
def test_a_docx_or_markup_source_goes_to_its_reader(content: bytes, name: str, spec: object) -> None:
    inp = given(content, name)
    chosen = choose_reader(inp, DEFAULTS)
    assert chosen is spec
    if name in ("data.xml", "data.txt"):
        assert [p.text for p in chosen.read(inp, DEFAULTS)] == ["ЃЌЏ"]


@pytest.mark.parametrize("field, value, kind, message", [
    ("flags", 1, "damaged", "book.ods: mimetype is encrypted"),
    ("method", 9, "unsupported", "book.ods: mimetype uses a compression method no reader knows"),
    ("method", 99, "unsupported", "book.ods: mimetype uses a compression method no reader knows"),
], ids=["encrypted", "deflate64", "aes"])
def test_a_mimetype_that_cannot_be_read_is_a_read_error(field: str, value: int, kind: str, message: str) -> None:
    content = patched(zipped({"mimetype": b"application/vnd.oasis.opendocument.spreadsheet", "content.xml": b"<x/>"}),
                      field, value)

    with pytest.raises(ReadError, match=message) as error:
        choose_reader(given(content, "book.ods"), DEFAULTS)
    assert error.value.kind == kind


def test_a_damaged_zip_is_damaged() -> None:
    with pytest.raises(ReadError, match="book.xlsx cannot be opened as a zip package") as error:
        choose_reader(given(b"PK\x03\x04" + bytes(30), "book.xlsx"), DEFAULTS)

    assert error.value.kind == "damaged"


def test_zip_dispatch_uses_safezip_for_utf8_offsets_limits_and_disk_eio(tmp_path: Path) -> None:
    base_xlsx = zipped({"[Content_Types].xml": b"<Types/>", "xl/workbook.xml": b"<w/>"})

    bad_utf8 = bytearray(base_xlsx)
    c1 = bad_utf8.find(b"PK\x01\x02")
    bad_utf8[c1 + 8:c1 + 10] = (0x800).to_bytes(2, "little")
    bad_utf8[c1 + 46] = 0xFF
    with pytest.raises(ReadError) as err_utf8:
        choose_reader(given(bytes(bad_utf8), "badutf8.xlsx"), DEFAULTS)
    assert err_utf8.value.kind == "damaged"

    eocd = base_xlsx.rfind(b"PK\x05\x06")
    cd_off = int.from_bytes(base_xlsx[eocd + 16:eocd + 20], "little")
    neg_off = bytearray(base_xlsx)
    neg_off[eocd + 16:eocd + 20] = (cd_off + 1).to_bytes(4, "little")
    neg_path = tmp_path / "neg.xlsx"
    neg_path.write_bytes(bytes(neg_off))
    with pytest.raises(ReadError) as err_neg:
        choose_reader(Input.from_path(neg_path), DEFAULTS)
    assert err_neg.value.kind == "damaged"

    ver99 = bytearray(base_xlsx)
    ver99[c1 + 6:c1 + 8] = (99).to_bytes(2, "little")
    with pytest.raises(ReadError) as err_ver:
        choose_reader(given(bytes(ver99), "ver99.xlsx"), DEFAULTS)
    assert err_ver.value.kind == "unsupported"

    with pytest.raises(ReadError) as err_tl:
        choose_reader(given(base_xlsx, "over.xlsx"), settings(max_zip_members=1))
    assert err_tl.value.kind == "too_large"

    class _EIOStream(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            if self.tell() == c1:
                raise OSError(errno.EIO, "Input/output error")
            return super().read(size)

    eio_inp = Input("eio.xlsx", len(base_xlsx), lambda: _EIOStream(base_xlsx))
    with pytest.raises(OSError) as err_eio:
        choose_reader(eio_inp, DEFAULTS)
    assert err_eio.value.errno == errno.EIO


def test_a_nul_near_the_start_is_a_binary_file() -> None:
    with pytest.raises(ReadError, match="data.csv is a binary file") as error:
        choose_reader(given(b"a,b\n1,\x002\n", "data.csv"), DEFAULTS)

    assert error.value.kind == "unsupported"


@pytest.mark.parametrize("content, name, spec", [
    (codecs.BOM_UTF8 + b'  {"a": 1}', "data.json", JSON),
    (b"[1, 2]", "data", JSON),
    (json.dumps({"type": "FeatureCollection", "features": []}).encode(), "zones.json", GEOJSON),
    (json.dumps({"type": "Feature", "geometry": None}).encode(), "one.json", GEOJSON),
    (json.dumps({"type": "CityJSON", "CityObjects": {}}).encode(), "city.json", CITYJSON),
    (json.dumps({"type": "FeatureCollection", "features": []}).encode(), "zones.csv", GEOJSON),
    (b"stop_id,stop_name\n1,Centar\n2,Aerodrom\n", "stops.TXT", TABLE),
    (b"stop_id;stop_name\n1;Centar\n", "stops", TABLE),
    (b"Trees, parks and lawns.\nThe city, in 2024, planted more.\nAnother line.\n", "notes.txt", TEXT),
    (b"Trees, parks and lawns.\nThe city, in 2024, planted more.\n", "notes.json", TEXT),
    (b"Just words.\n", "README", TEXT),
    (b"# Guide\nRead me.\n", "SourceGuide.txt", MARKDOWN),
    (b"Read me.\n", "guide.md", MARKDOWN),
    (b"single column\nvalue\n", "one.csv", TABLE),
    (codecs.BOM_UTF16_LE + "Шума\nДрво\n".encode("utf-16-le"), "trees.txt", TEXT),
    (codecs.BOM_UTF32_LE + "Шума\nДрво\n".encode("utf-32-le"), "trees32le.txt", TEXT),
    (codecs.BOM_UTF32_BE + "<html><body>Шума</body></html>".encode("utf-32-be"), "page32be.txt", HTML),
], ids=["bom-then-brace", "array-without-extension", "feature-collection-in-json", "single-feature",
        "cityjson", "csv-that-holds-geojson", "upper-case-txt-table", "table-without-extension", "prose-txt",
        "prose-in-json", "prose-without-extension", "txt-with-headings", "md", "csv-one-column", "utf-16",
        "utf-32le", "utf-32be"])
def test_the_content_chooses_the_reader(content: bytes, name: str, spec: object) -> None:
    assert choose_reader(given(content, name), DEFAULTS) is spec


@pytest.mark.parametrize("content, name, spec", [
    (b"[![badge](x)](y)\n\n# Guide\nRead me.\n", "guide.md", MARKDOWN),
    (b"[general]\nname = trees\nsize = 3\n", "settings.txt", TEXT),
    (b"[2024-03-01] planted 12 trees\n[2024-03-02] planted 4 more\n", "log.txt", TEXT),
    (b"[id],[name]\n1,Oak\n2,Elm\n", "trees.csv", TABLE),
    (b"<!-- note -->\n# Guide\nRead me.\n", "guide.md", MARKDOWN),
    (b"<b>bold</b> words in a note\n", "note.txt", TEXT),
    (b"[1, 2,\n 3]\n", "numbers.txt", JSON),
    (b'{"a": [1, 2, 3], "b": "' + b"x" * 100 + b'"}', "cut.txt", JSON),
    (b"<a>x</a>\n", "shapes.gml", GML),
], ids=["md-badge", "ini-section", "dated-log", "bracketed-csv-header", "md-comment", "txt-with-a-tag",
        "json-in-txt", "json-cut-by-the-window", "gml-without-prolog"])
def test_a_bracket_or_angle_bracket_is_json_or_markup_only_when_the_window_really_is(content: bytes, name: str,
                                                                                     spec: object) -> None:
    # Review, 15.11.2026: these went to JSON (damaged) or to "unsupported" by their first character only. The
    # content still beats the extension: JSON in a .txt file is JSON.
    chosen = settings(sniff_bytes=64)
    assert choose_reader(given(content, name), chosen) is spec


def test_a_window_nested_deeper_than_python_reads_is_still_json() -> None:
    assert choose_reader(given(b"[" * 50000 + b"]" * 50000, "deep.txt"), settings(sniff_bytes=200000)) is JSON


@pytest.mark.parametrize("content, spec", [
    (b"".join(b"[2024-03-%02d] planted %d trees\n" % (day, day) for day in range(1, 29)), TEXT),
    (b"[general]\n" + b"".join(b"name%d = tree %d\n" % (n, n) for n in range(40)), TEXT),
    (json.dumps([{"id": n, "name": f"tree {n}"} for n in range(40)]).encode(), JSON),
], ids=["dated-log", "ini-section", "json-array"])
def test_a_window_cut_from_a_larger_txt_file_is_json_only_when_it_starts_like_json(content: bytes,
                                                                                   spec: object) -> None:
    # Guard (review round 2, 15.11.2026): the file is larger than the window, so the window is cut and only a
    # start of JSON may count as JSON.
    chosen = settings(sniff_bytes=64)
    assert len(content) > chosen.sniff_bytes

    assert choose_reader(given(content, "notes.txt"), chosen) is spec


def test_a_geojson_file_whose_window_does_not_show_its_type_is_geojson() -> None:
    content = json.dumps({"name": "x" * 50, "type": "FeatureCollection", "features": []}).encode()

    assert choose_reader(given(content, "zones.geojson"), settings(sniff_bytes=16)) is GEOJSON
    assert choose_reader(given(content, "zones.json"), settings(sniff_bytes=16)) is JSON


def test_a_window_no_encoding_fits_is_an_encoding_error() -> None:
    for content, name in (
        (b"abc\x81def", "notes.txt"),
        (b"plain <meta charset='windows-1251'> \x81", "note.txt"),
        (b"plain <meta charset='windows-1251'> \x81", "note.html"),
        (b"<meta charset='windows-1251'> plain \x81", "note.txt"),
        (b"<p>\x81</p>", "page.html"),
        (b'<?xml version="1.0" encoding="no-such-codec"?><a>\x81</a>', "bad.xml"),
    ):
        with pytest.raises(ReadError) as error:
            choose_reader(given(content, name), DEFAULTS)
        assert error.value.kind == "encoding"


def test_xhtml_meta_and_full_markup_encoding_precedence_matrix() -> None:
    xhtml = (
        '<?xml version="1.0"?>\n'
        '<!DOCTYPE html>\n'
        '<html><head><meta http-equiv="Content-Type" content="text/html; charset=windows-1251"/></head>'
        '<body>Ѓорче Петров</body></html>'
    ).encode("cp1251")
    inp_xhtml = given(xhtml, "page.html")
    chosen_xhtml = choose_reader(inp_xhtml, DEFAULTS)
    assert chosen_xhtml is HTML
    assert [p.text for p in chosen_xhtml.read(inp_xhtml, DEFAULTS)] == ["Ѓорче Петров"]

    pi_stylesheet = (
        '<?xml-stylesheet type="text/xsl" encoding="iso-8859-5"?>\n'
        '<html><head><meta charset="windows-1251"/></head><body>Ѓорче Петров</body></html>'
    ).encode("cp1251")
    assert choose_reader(given(pi_stylesheet, "styled.php"), DEFAULTS) is HTML
    assert [p.text for p in HTML.read(given(pi_stylesheet, "styled.php"), DEFAULTS)] == ["Ѓорче Петров"]

    for raw_ws, name, want_spec, want_text in (
        (b' \n\t<!DOCTYPE html><meta charset="windows-1251"><body>\x81\xee\xf0\xf7\xe5</body>', "ws.php", HTML,
         "Ѓорче"),
        (b' \t\n<meta charset="windows-1251"><p>\x81\xee\xf0\xf7\xe5</p>', "ws_frag.html", HTML, "Ѓорче"),
    ):
        inp_ws = given(raw_ws, name)
        spec_ws = choose_reader(inp_ws, DEFAULTS)
        assert spec_ws is want_spec
        assert [p.text for p in spec_ws.read(inp_ws, DEFAULTS)] == [want_text]

    utf8_xml_meta = '<doc><meta charset="windows-1251"/><item>Ѓорче Петров</item></doc>'.encode("utf-8")
    inp_u = given(utf8_xml_meta, "utf8_meta.xml")
    spec_u = choose_reader(inp_u, DEFAULTS)
    assert spec_u is XML and spec_u.encoding is not None and spec_u.encoding(inp_u, DEFAULTS) == "utf-8"
    assert any("item: Ѓорче Петров" in p.text for p in spec_u.read(inp_u, DEFAULTS))
    assert choose_reader(
        given(codecs.BOM_UTF32_BE + "Шума\n".encode("utf-32-be"), "tiny32.txt"),
        settings(sniff_bytes=2),
    ) is TEXT

    for has_bom in (False, True):
        for xml_decl in ("none", "no_enc", "enc_cp1251"):
            for meta_kind in ("none", "charset", "http_equiv"):
                for suffix in (".html", ".xml", ".php"):
                    decl = {
                        "none": "",
                        "no_enc": '<?xml version="1.0"?>\n',
                        "enc_cp1251": '<?xml version="1.0" encoding="windows-1251"?>\n',
                    }[xml_decl]
                    target_meta = "iso-8859-5" if (has_bom or xml_decl == "enc_cp1251") else "windows-1251"
                    if meta_kind == "none":
                        meta = ""
                    elif meta_kind == "charset":
                        meta = f'<meta charset="{target_meta}"/>'
                    else:
                        meta = f'<meta http-equiv="Content-Type" content="text/html; charset={target_meta}"/>'
                    if suffix == ".xml":
                        text = f"{decl}<doc>{meta}<item>Ѓорче Петров</item></doc>"
                        expected_spec = XML
                        expected_text = "item: Ѓорче Петров"
                        meta_allowed = False
                    else:
                        text = f"{decl}<html><head>{meta}</head><body><p>Ѓорче Петров</p></body></html>"
                        expected_spec = HTML
                        expected_text = "Ѓорче Петров"
                        meta_allowed = True
                    raw = text.encode("utf-8-sig") if has_bom else text.encode("cp1251")
                    inp = given(raw, f"sample{suffix}")
                    if has_bom or xml_decl == "enc_cp1251" or (meta_allowed and meta_kind != "none"):
                        spec = choose_reader(inp, DEFAULTS)
                        assert spec is expected_spec
                        assert spec.encoding is not None
                        expected_enc = "utf-8-sig" if has_bom else "cp1251"
                        assert spec.encoding(inp, DEFAULTS) == expected_enc
                        joined = "\n".join(p.text for p in spec.read(inp, DEFAULTS))
                        assert expected_text in joined
                    else:
                        with pytest.raises(ReadError) as err:
                            choose_reader(inp, DEFAULTS)
                        assert err.value.kind == "encoding"


# Round 012: TIFF and BigTIFF, in either byte order, are read as GeoTIFF rasters whatever the extension.
@pytest.mark.parametrize("magic", [b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"],
                         ids=["tiff-le", "tiff-be", "bigtiff-le", "bigtiff-be"])
def test_tiff_and_bigtiff_choose_the_geotiff_reader(magic: bytes) -> None:
    assert choose_reader(given(magic + bytes(12), "file.txt"), DEFAULTS) is GEOTIFF


# Round 012: a LAS or LAZ point cloud starts with "LASF", whatever the extension.
def test_lasf_chooses_the_las_reader() -> None:
    assert choose_reader(given(b"LASF" + bytes(12), "file.txt"), DEFAULTS) is LAS


# Round 012: a JPEG starts with its start of image and the first marker, whatever the extension.
@pytest.mark.parametrize("head", [b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1", b"\xff\xd8\xff\xdb"],
                         ids=["jfif", "exif", "no-app"])
def test_the_jpeg_magic_chooses_the_jpeg_reader(head: bytes) -> None:
    assert choose_reader(given(head + bytes(8), "file.txt"), DEFAULTS) is JPEG
