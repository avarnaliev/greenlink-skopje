import io
import zipfile

import pytest

from genai_skopje.locators import Line, Lines, Pointer, Section, format_locator
from genai_skopje.readers import ReadError
from genai_skopje.readers.docx import DOCX
from readerfixtures import DEFAULTS, given, settings

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"


def make_docx(
    body_xml: str | None,
    *,
    styles_xml: str | None = None,
    doc_part: str = "word/document.xml",
    rels_xml: str | None = None,
    extra: dict[str, bytes] | None = None,
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        if rels_xml is not None:
            archive.writestr("_rels/.rels", rels_xml.encode("utf-8"))
        elif doc_part:
            archive.writestr(
                "_rels/.rels",
                f'<Relationships xmlns="{PKG_REL}">'
                f'<Relationship Id="rId1" Type="{R_NS}/officeDocument" Target="{doc_part}"/>'
                f"</Relationships>",
            )
        if body_xml is not None:
            archive.writestr(
                doc_part,
                f'<w:document xmlns:w="{W_NS}" xmlns:mc="{MC_NS}"><w:body>{body_xml}</w:body></w:document>',
            )
        if styles_xml is not None:
            archive.writestr("word/styles.xml", f'<w:styles xmlns:w="{W_NS}">{styles_xml}</w:styles>')
        for k, v in (extra or {}).items():
            archive.writestr(k, v)
    return buf.getvalue()


def test_docx_reader_has_none_encoding() -> None:
    assert (DOCX.name, DOCX.encoding) == ("docx", None)


def test_headings_paragraphs_tables_breaks_and_skips_deleted_and_instr_text() -> None:
    styles = (
        '<w:style w:type="paragraph" w:styleId="MainTitle"><w:name w:val="Heading 1"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="SubOutline"><w:pPr><w:outlineLvl w:val="1"/></w:pPr></w:style>'
    )
    body = (
        '<w:p><w:pPr><w:pStyle w:val="MainTitle"/></w:pPr><w:r><w:t>Parks Report</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Trees planted: </w:t></w:r><w:del><w:r><w:delText>99</w:delText></w:r></w:del>'
        '<w:r><w:instrText>PAGE</w:instrText><w:t>120</w:t></w:r>'
        '<w:r><w:tab/><w:t>Zone North</w:t><w:br/><w:t>Phase</w:t><w:noBreakHyphen/><w:t>1</w:t></w:r></w:p>'
        '<mc:AlternateContent><mc:Choice Requires="wps"><w:p><w:r><w:t>Preferred text</w:t></w:r></w:p></mc:Choice>'
        '<mc:Fallback><w:p><w:r><w:t>Duplicate fallback</w:t></w:r></w:p></mc:Fallback></mc:AlternateContent>'
        '<w:p><w:pPr><w:pStyle w:val="SubOutline"/></w:pPr><w:r><w:t>Summary Table</w:t></w:r></w:p>'
        '<w:tbl>'
        '  <w:tr><w:trPr><w:tblHeader/></w:trPr>'
        '    <w:tc><w:p><w:r><w:t>District</w:t></w:r></w:p></w:tc>'
        '    <w:tc><w:p><w:r><w:t>Hectares</w:t></w:r></w:p></w:tc>'
        '  </w:tr>'
        '  <w:tr>'
        '    <w:tc><w:p><w:r><w:t>Center</w:t></w:r></w:p></w:tc>'
        '    <w:tc><w:p><w:r><w:t>14.5</w:t></w:r></w:p></w:tc>'
        '  </w:tr>'
        '</w:tbl>'
        '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Plain</w:t></w:r></w:p></w:tc>'
        '<w:tc><w:p><w:r><w:t>Cell</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
    )
    raw = make_docx(body, styles_xml=styles)
    inp = given(raw, "report.docx")
    got = list(DOCX.read(inp, DEFAULTS))

    joined = "\n".join(p.text for p in got)
    assert "Trees planted: 120\tZone North" in joined
    assert "Phase-1" in joined
    assert "Preferred text" in joined and "Duplicate fallback" not in joined
    assert "99" not in joined and "PAGE" not in joined
    assert "District: Center; Hectares: 14.5" in joined
    assert "Plain | Cell" in joined
    assert any(isinstance(p.locator, Section) and p.locator.title == "Parks Report" for p in got)
    assert any(isinstance(p.locator, Section) and p.locator.title == "Summary Table" for p in got)
    for piece in got:
        assert format_locator(piece.locator)
        assert DOCX.resolve(inp, piece.locator, DEFAULTS) is not None


def test_docx_before_heading_direct_heading_style_and_long_chunk_split() -> None:
    body = (
        '<w:p><w:pPr><w:pStyle w:val="Normal"/><w:outlineLvl w:val="9"/></w:pPr><w:r><w:t>Intro note.</w:t></w:r></w:p>'
        '<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Bad "Quote" Title</w:t></w:r></w:p>'
        f'<w:p><w:r><w:t>{"x" * 95}</w:t></w:r></w:p>'
        '<w:p><w:pPr><w:outlineLvl w:val="0"/></w:pPr><w:r><w:t>Clean Section</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>Body detail.</w:t></w:r></w:p>'
    )
    inp = given(make_docx(body), "chunk.docx")
    cfg = settings(max_chunk_chars=40)
    got = list(DOCX.read(inp, cfg))

    assert got[0].locator == Line(1) and got[0].text == "Intro note."
    assert any(isinstance(p.locator, Line) and p.continued for p in got)
    assert DOCX.resolve(inp, Lines(1, 2), settings(max_chunk_chars=500)) == 'Intro note.\nBad "Quote" Title'
    assert DOCX.resolve(inp, Section("Clean Section", 4, 5), cfg) == "Clean Section\nBody detail."
    assert DOCX.resolve(inp, Section("Clean Section", 1, 5), cfg) is None
    assert DOCX.resolve(inp, Lines(5, 2), cfg) is None
    assert DOCX.resolve(inp, Section("Other", 4, 5), cfg) is None
    assert DOCX.resolve(inp, Line(99), cfg) is None
    assert DOCX.resolve(inp, Pointer(("a",)), cfg) is None


def test_docx_nested_table_and_custom_relationship_path() -> None:
    body = (
        '<w:tbl><w:tr><w:tc><w:p/></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>Outer</w:t></w:r></w:p>'
        '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Inner</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:tc>'
        '</w:tr></w:tbl>'
    )
    doc_rels = (
        f'<Relationships xmlns="{PKG_REL}">'
        f'<Relationship Id="r1" Type="{R_NS}/hyperlink" Target="https://example.invalid" TargetMode="External"/>'
        f'<Relationship Id="r2" Type="{R_NS}/styles" Target="custom_styles.xml"/>'
        "</Relationships>"
    )
    styles = (
        '<w:style w:type="paragraph" w:styleId="BodyNote"><w:name w:val="Normal"/>'
        '<w:pPr><w:outlineLvl w:val="9"/></w:pPr></w:style>'
    )
    raw = make_docx(
        body,
        doc_part="word/custom/doc.xml",
        rels_xml=(
            f'<Relationships xmlns="{PKG_REL}">'
            f'<Relationship Id="r1" Type="{R_NS}/officeDocument" Target="/word/custom/doc.xml"/>'
            "</Relationships>"
        ),
        extra={
            "word/custom/_rels/doc.xml.rels": doc_rels.encode("utf-8"),
            "word/custom/custom_styles.xml": f'<w:styles xmlns:w="{W_NS}">{styles}</w:styles>'.encode("utf-8"),
        },
    )
    got = list(DOCX.read(given(raw, "custom.docx"), DEFAULTS))
    assert any("Outer" in p.text and "Inner" in p.text for p in got)


@pytest.mark.parametrize("raw_fn", [
    lambda: make_docx(""),
    lambda: make_docx("<w:p><w:del><w:r><w:delText>deleted</w:delText></w:r></w:del></w:p>"),
    lambda: make_docx(None, extra={"word/other.xml": b"<x/>"},
                      rels_xml=f'<Relationships xmlns="{PKG_REL}">'
                               f'<Relationship Id="r1" Type="{R_NS}/officeDocument" '
                               f'Target="word/secret_missing.xml"/></Relationships>'),
    lambda: make_docx("", rels_xml=f'<Relationships xmlns="{PKG_REL}">'
                     f'<Relationship Id="r1" Type="{R_NS}/officeDocument" Target="../escape.xml"/></Relationships>'),
], ids=["empty-body", "deleted-only", "missing-document-xml", "path-escape"])
def test_damaged_or_empty_docx_raises_damaged(raw_fn) -> None:
    with pytest.raises(ReadError) as err:
        list(DOCX.read(given(raw_fn(), "bad.docx"), DEFAULTS))
    assert err.value.kind == "damaged"
    assert "secret_missing" not in str(err.value)


def test_docx_paragraph_limit_is_exact_boundary() -> None:
    paras = "".join(f"<w:p><w:r><w:t>Line {i}</w:t></w:r></w:p>" for i in range(4))
    ok = make_docx(paras)
    too_many = make_docx(paras + "<w:p><w:r><w:t>Extra</w:t></w:r></w:p>")
    assert len(list(DOCX.read(given(ok, "ok.docx"), settings(max_docx_paragraphs=4)))) >= 1
    with pytest.raises(ReadError, match="paragraphs") as err:
        list(DOCX.read(given(too_many, "big.docx"), settings(max_docx_paragraphs=4)))
    assert err.value.kind == "too_large"
