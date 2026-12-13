import codecs
import tracemalloc

import pytest

from genai_skopje.locators import Feature, Key, Line, Pointer, format_locator
from genai_skopje.readers import ReadError
from genai_skopje.readers.xml import GML, XML, XSD, _Utf8BlockStream
from readerfixtures import DEFAULTS, CountingInput, given, settings


def xml_pieces(data: bytes | str, name: str = "doc.xml", **changes: object) -> list:
    return list(XML.read(given(data, name), settings(**changes)))


def xsd_pieces(data: bytes | str, name: str = "schema.xsd", **changes: object) -> list:
    return list(XSD.read(given(data, name), settings(**changes)))


def gml_pieces(data: bytes | str, name: str = "map.gml", **changes: object) -> list:
    return list(GML.read(given(data, name), settings(**changes)))


def test_xml_gml_and_xsd_metadata_and_encoding_hooks() -> None:
    from genai_skopje.readers.encoding import detect_xml_encoding

    assert (XML.name, GML.name, XSD.name) == ("xml", "gml", "xsd")
    assert all(spec.encoding is detect_xml_encoding for spec in (XML, GML, XSD))


def test_small_xml_and_large_streaming_xml_produce_citable_pointers_and_resolve() -> None:
    small = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<ns:catalog xmlns:ns="urn:example:cat" version="2">\n'
        '  <ns:item id="I1"><ns:title>North Park</ns:title><ns:area>12.5</ns:area></ns:item>\n'
        '</ns:catalog>\n'
    )
    inp_small = given(small, "cat.xml")
    got_small = list(XML.read(inp_small, DEFAULTS))
    assert len(got_small) == 1
    assert got_small[0].locator == Pointer(("catalog",))
    assert "@version: 2" in got_small[0].text
    assert "item/title: North Park" in got_small[0].text
    resolved_small = XML.resolve(inp_small, got_small[0].locator, DEFAULTS)
    assert resolved_small is not None and "North Park" in resolved_small

    items = "".join(f'<item id="R{i}"><name>Station {i}</name><zone>Z{i % 3}</zone></item>' for i in range(40))
    streamed = f"<dataset><source>Municipal</source><items>{items}</items></dataset>".encode("utf-8")
    counted = CountingInput(streamed, "big.xml")
    cfg = settings(sniff_bytes=128, max_chunk_chars=300)
    got = list(XML.read(counted, cfg))

    assert len(got) >= 10
    assert any(p.locator == Pointer(("dataset", "items", "0", "item", "0")) for p in got)
    assert any(("id", "R0") in p.fields and ("name", "Station 0") in p.fields for p in got)
    assert all(format_locator(p.locator) for p in got)
    assert XML.resolve(given(streamed, "big.xml"), Pointer(("dataset", "items", "0", "item", "15")), cfg) == (
        "@id: R15\nname: Station 15\nzone: Z0"
    )
    assert XML.resolve(given(streamed, "big.xml"), Pointer(("dataset", "items", "0", "item", "999")), cfg) is None
    assert XML.resolve(given(streamed, "big.xml"), Line(1), cfg) is None
    assert counted.read_bytes <= len(streamed) * 2


def test_long_xml_leaf_text_splits_into_continuations_and_resolves() -> None:
    xml = f"<doc><note>{'a' * 90}</note><note>tail</note></doc>".encode("utf-8")
    cfg = settings(max_chunk_chars=40)
    got = list(XML.read(given(xml, "notes.xml"), cfg))

    assert [p.continued for p in got[:3]] == [False, True, True]
    assert got[0].locator == got[1].locator == Pointer(("doc", "note", "0"))
    assert XML.resolve(given(xml, "notes.xml"), Pointer(("doc", "note", "0")), cfg) == "a" * 40


def test_xsd_schema_streams_top_level_definitions() -> None:
    xsd = (
        '<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" targetNamespace="urn:parks">\n'
        '  <xs:element name="Park">\n'
        '    <xs:annotation><xs:documentation>Protected park zone</xs:documentation></xs:annotation>\n'
        '  </xs:element>\n'
        '  <xs:simpleType name="ZoneCode">\n'
        '    <xs:restriction base="xs:string"><xs:maxLength value="12"/></xs:restriction>\n'
        '  </xs:simpleType>\n'
        '</xs:schema>\n'
    )
    got = xsd_pieces(xsd, max_chunk_chars=120)

    assert len(got) >= 2
    assert any(p.locator == Pointer(("schema", "element", "0")) for p in got)
    assert any("Protected park zone" in p.text for p in got)
    assert any("ZoneCode" in p.text for p in got)
    assert XSD.resolve(given(xsd, "s.xsd"), Pointer(("schema", "simpleType", "0")), DEFAULTS) is not None


def test_gml_feature_collection_extracts_properties_and_summarizes_geometries() -> None:
    gml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<wfs:FeatureCollection xmlns:wfs="http://www.opengis.net/wfs/2.0"\n'
        '                       xmlns:gml="http://www.opengis.net/gml/3.2"\n'
        '                       xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"\n'
        '                       xmlns:app="urn:parks" xsi:schemaLocation="urn:parks s.xsd" numberMatched="4">\n'
        '  <gml:boundedBy><gml:Envelope srsName="EPSG:27700">'
        '<gml:lowerCorner>0 0</gml:lowerCorner><gml:upperCorner>100 200</gml:upperCorner>'
        '</gml:Envelope></gml:boundedBy>\n'
        '  <wfs:member>\n'
        '    <app:Tree gml:id="T1">\n'
        '      <app:reference>TPO10</app:reference>\n'
        '      <app:species>Oak</app:species>\n'
        '      <app:meta><app:issuer kind="city">Council</app:issuer><app:blank/></app:meta>\n'
        '      <app:geometry><gml:Point srsName="EPSG:27700"><gml:pos>100 200</gml:pos></gml:Point></app:geometry>\n'
        '    </app:Tree>\n'
        '  </wfs:member>\n'
        '  <gml:featureMember>\n'
        '    <app:Zone fid="Z2">\n'
        '      <app:reference>TPO20</app:reference>\n'
        '      <app:geometry>\n'
        '        <gml:Polygon srsName="EPSG:27700">\n'
        '          <gml:exterior><gml:LinearRing>\n'
        '            <gml:posList srsDimension="3">10 20 5 30 20 5 30 50 5 10 20 5</gml:posList>\n'
        '          </gml:LinearRing></gml:exterior>\n'
        '        </gml:Polygon>\n'
        '      </app:geometry>\n'
        '    </app:Zone>\n'
        '  </gml:featureMember>\n'
        '  <gml:featureMembers>\n'
        '    <app:Path gml:id="P3">\n'
        '      <app:reference>P-3</app:reference>\n'
        '      <app:geometry><gml:MultiPoint><gml:pointMember><gml:Point srsName="EPSG:4326">'
        '<gml:coordinates cs=";" ts="|">1;2|4;6|bad|7</gml:coordinates></gml:Point>'
        '</gml:pointMember></gml:MultiPoint></app:geometry>\n'
        '    </app:Path>\n'
        '    <app:EmptyGeom gml:id="E4">\n'
        '      <app:reference>E-4</app:reference>\n'
        '      <app:geometry><gml:Point><gml:pos></gml:pos><gml:pos>5</gml:pos></gml:Point></app:geometry>\n'
        '    </app:EmptyGeom>\n'
        '  </gml:featureMembers>\n'
        '</wfs:FeatureCollection>\n'
    )
    inp = given(gml, "trees.gml")
    got = list(GML.read(inp, DEFAULTS))

    features = [p for p in got if isinstance(p.locator, Feature)]
    assert [p.locator for p in features] == [Feature(1), Feature(2), Feature(3), Feature(4)]
    assert ("id", "T1") in features[0].fields and ("reference", "TPO10") in features[0].fields
    assert "meta/issuer/@kind: city" in features[0].text
    assert "meta/issuer: Council" in features[0].text
    assert "geometry: Point with 1 points (EPSG:27700)" in features[0].text
    assert "bbox: 100, 200, 100, 200" in features[0].text
    assert "geometry: Polygon with 4 points (EPSG:27700)" in features[1].text
    assert "bbox: 10, 20, 30, 50" in features[1].text
    assert "posList" not in features[1].text
    assert "geometry: MultiPoint with 2 points (EPSG:4326)" in features[2].text
    assert "bbox: 1, 2, 4, 6" in features[2].text
    assert "geometry: Point with 0 points" in features[3].text and "bbox" not in features[3].text
    meta_piece = next(p for p in got if p.locator == Pointer())
    assert "@numberMatched: 4" in meta_piece.text and "schemaLocation" not in meta_piece.text
    assert "boundedBy/Envelope/upperCorner: 100 200" in meta_piece.text

    assert "species: Oak" in (GML.resolve(inp, Feature(1), DEFAULTS) or "")
    assert "bbox: 10, 20, 30, 50" in (GML.resolve(inp, Key("reference", "TPO20"), DEFAULTS) or "")
    assert "@numberMatched: 4" in (GML.resolve(inp, Pointer(()), DEFAULTS) or "")
    assert GML.resolve(inp, Feature(99), DEFAULTS) is None
    assert GML.resolve(inp, Key("reference", "MISSING"), DEFAULTS) is None
    assert GML.resolve(inp, Line(1), DEFAULTS) is None


def test_gml_without_feature_collection_root_falls_back_to_general_xml() -> None:
    inp = given(b"<a>hello</a>", "plain.gml")
    got = list(GML.read(inp, DEFAULTS))
    assert got[0].locator == Pointer(("a",))
    assert got[0].text == "hello"
    assert GML.resolve(inp, Pointer(("a",)), DEFAULTS) == "hello"
    assert GML.resolve(inp, Line(1), DEFAULTS) is None


@pytest.mark.parametrize("bad, expected_kind", [
    (b"", "damaged"),
    (b"   \n", "damaged"),
    (b"<broken>", "damaged"),
    (b"<empty/>", "damaged"),
    (b"<outer><empty/></outer>", "damaged"),
    (b'<!DOCTYPE a [<!ENTITY e "x">]><a>&e;</a>', "unsupported"),
    (b"<a>" + b"<b>" * 6 + b"x" + b"</b>" * 6 + b"</a>", "damaged"),
    (b"\x81\x8d\x8f<a>x</a>", "encoding"),
], ids=["empty", "whitespace", "unclosed", "empty-root", "empty-tree", "entity", "too-deep", "bad-encoding"])
def test_bad_xml_and_gml_fail_loudly_with_read_error(bad: bytes, expected_kind: str) -> None:
    with pytest.raises(ReadError) as err:
        xml_pieces(bad, max_markup_depth=5)
    assert err.value.kind == expected_kind


def test_empty_gml_feature_collection_is_damaged_and_xml_size_limit_is_exact() -> None:
    with pytest.raises(ReadError, match="no features") as err:
        gml_pieces('<FeatureCollection xmlns="http://www.opengis.net/gml"></FeatureCollection>')
    assert err.value.kind == "damaged"

    with pytest.raises(ReadError, match="no features") as err_empty_feat:
        gml_pieces('<FeatureCollection xmlns="http://www.opengis.net/gml"><featureMember><Empty/>'
                   '</featureMember></FeatureCollection>')
    assert err_empty_feat.value.kind == "damaged"

    bad_coords = ('<FeatureCollection xmlns="http://www.opengis.net/gml"><member><P><g>'
                  '<Point><pos>bad nan</pos></Point></g></P></member></FeatureCollection>')
    with pytest.raises(ReadError, match="coordinates") as err_coords:
        gml_pieces(bad_coords)
    assert err_coords.value.kind == "damaged"

    exact = b"<a>ok</a>"
    assert xml_pieces(exact, max_xml_bytes=len(exact))[0].text == "ok"
    with pytest.raises(ReadError, match="over the limit") as err_big:
        xml_pieces(exact + b" ", max_xml_bytes=len(exact))
    assert err_big.value.kind == "too_large"


def test_cp1252_xml_without_prolog_decodes_cleanly() -> None:
    raw = "<item>Caf\xe9\x20Zone</item>".encode("cp1252")
    got = xml_pieces(raw)
    assert got[0].text == "Café Zone"

    declared = ('<?xml version="1.0" encoding="windows-1252"?>'
                '<item>Caf\xe9\x20' + 'x' * 300 + ' Caf\xe9</item>').encode("cp1252")
    got2 = xml_pieces(declared, sniff_bytes=128)
    assert "Café" in got2[0].text

    multi_cp = ("<item>Caf\xe9 " + "y" * 40 + " Caf\xe9</item>").encode("cp1252")
    assert "Café" in xml_pieces(multi_cp, sniff_bytes=16)[0].text


def test_streamed_parent_direct_text_and_nested_promotion() -> None:
    xml = (
        '<root tag="top" blank="   ">\n'
        '  Top direct text\n'
        '  <section id="s1"><empty/><entry>Alpha ' + 'x' * 40 + '</entry>'
        '<entry>Beta ' + 'y' * 40 + '</entry><empty/></section>\n'
        '  <section id="s2"><entry>Gamma ' + 'z' * 40 + '</entry>'
        '<nested><leaf>one<a/>   <b/>two</leaf></nested><empty/></section>\n'
        '  Tail text after children\n'
        '</root>'
    )
    got = xml_pieces(xml, max_chunk_chars=60)
    assert any("Top direct text" in p.text for p in got)
    assert any("Tail text after children" in p.text for p in got)
    assert any("one two" in p.text for p in got)
    assert XML.resolve(given(xml, "m.xml"), Pointer(), DEFAULTS) is None
    assert XML.resolve(given(xml, "m.xml"), Pointer(("root", "section", "0", "empty", "0")), DEFAULTS) is None
    assert XML.resolve(given("<root><empty/><p>ok</p></root>", "o.xml"),
                       Pointer(("root", "empty", "0")), DEFAULTS) is None
    resolved_leaf = XML.resolve(given(xml, "m.xml"),
                                Pointer(("root", "section", "1", "nested", "0", "leaf", "0")), DEFAULTS)
    assert resolved_leaf is not None and "one two" in resolved_leaf

    gml_extra = (
        '<FeatureCollection xmlns="http://www.opengis.net/gml">ignored\n'
        '  <featureMember>ignored<Item gml:id="1">ignored'
        '<tag>First</tag><tag>Second</tag>'
        '<geom><MultiGeometry srsName="EPSG:27700">'
        '<geometryMember><Polygon srsDimension="3"><exterior><LinearRing>'
        '<posList>1 2 99 3 4 99</posList>'
        '</LinearRing></exterior></Polygon></geometryMember>'
        '<geometryMember><LineString srsDimension="²">ignored'
        '<coordinates cs=" " ts=",">10 20,30 40</coordinates>'
        '</LineString></geometryMember>'
        '<geometryMember><Point><coordinates>15,25</coordinates></Point></geometryMember>'
        '</MultiGeometry></geom>'
        '</Item></featureMember>'
        '</FeatureCollection>'
    )
    extra_got = gml_pieces(gml_extra)
    assert len(extra_got) == 1
    assert ("tag", "First") not in extra_got[0].fields and ("id", "1") in extra_got[0].fields
    assert "tag: First" in extra_got[0].text and "tag: Second" in extra_got[0].text
    assert "geometry: MultiGeometry with 5 points (EPSG:27700)" in extra_got[0].text
    assert "bbox: 1, 2, 30, 40" in extra_got[0].text

    for bad_num in ("NaN 10", "inf 10"):
        bad_gml = (
            f'<FeatureCollection xmlns="http://www.opengis.net/gml"><member><P><g>'
            f'<Point><pos>{bad_num}</pos></Point></g></P></member></FeatureCollection>'
        )
        with pytest.raises(ReadError, match="coordinates") as err_nan:
            gml_pieces(bad_gml)
        assert err_nan.value.kind == "damaged"

    with pytest.raises(ReadError, match="no readable content") as err_xml_res:
        XML.resolve(given(b"<empty/>", "e.xml"), Pointer(("empty",)), DEFAULTS)
    assert err_xml_res.value.kind == "damaged"
    with pytest.raises(ReadError, match="no features") as err_gml_res:
        GML.resolve(
            given(b'<FeatureCollection xmlns="http://www.opengis.net/gml"><member><Empty/></member>'
                  b'</FeatureCollection>', "e.gml"),
            Feature(1),
            DEFAULTS,
        )
    assert err_gml_res.value.kind == "damaged"


def test_gml_multiple_geometries_reset_points_and_bbox_and_support_3d_solids() -> None:
    gml = (
        '<FeatureCollection xmlns="http://www.opengis.net/gml/3.2">\n'
        '  <member><Parcel gml:id="P1">'
        '<g1><Point srsName="EPSG:27700"><pos>1 2</pos></Point></g1>'
        '<g2><Point><pos>100 200</pos></Point></g2>'
        '<g3><Point/></g3>'
        '</Parcel></member>\n'
        '  <member><Building gml:id="B1"><shape><Solid srsName="EPSG:27700" srsDimension="3">'
        '<exterior><Shell><surfaceMember><Polygon><exterior><LinearRing>'
        '<posList>10 20 5 30 40 5</posList>'
        '</LinearRing></exterior></Polygon></surfaceMember></Shell></exterior>'
        '</Solid></shape></Building></member>\n'
        '  <member><Wall gml:id="W1"><face><CompositeSurface srsDimension="3">'
        '<surfaceMember><Polygon><exterior><LinearRing><posList>2 3 9 8 11 9</posList>'
        '</LinearRing></exterior></Polygon></surfaceMember>'
        '</CompositeSurface></face></Wall></member>\n'
        '  <member><Block gml:id="K1"><volume><MultiSolid srsDimension="3">'
        '<solidMember><Solid><exterior><Shell><surfaceMember><Polygon><exterior><LinearRing>'
        '<posList>50 60 1 70 80 1</posList>'
        '</LinearRing></exterior></Polygon></surfaceMember></Shell></exterior></Solid></solidMember>'
        '</MultiSolid></volume></Block></member>\n'
        '</FeatureCollection>'
    )
    got = gml_pieces(gml)
    assert len(got) == 4
    p1 = got[0].text
    assert "geometry: Point with 1 points (EPSG:27700)" in p1
    assert "bbox: 1, 2, 1, 2" in p1
    assert "geometry: Point with 1 points\nbbox: 100, 200, 100, 200" in p1
    assert "geometry: Point with 0 points" in p1
    assert "with 2 points" not in p1
    assert "bbox: 1, 2, 100, 200" not in p1
    assert "geometry: Solid with 2 points (EPSG:27700)\nbbox: 10, 20, 30, 40" in got[1].text
    assert "geometry: CompositeSurface with 2 points\nbbox: 2, 3, 8, 11" in got[2].text
    assert "geometry: MultiSolid with 2 points\nbbox: 50, 60, 70, 80" in got[3].text


def test_xml_empty_elements_are_not_buffered_and_element_and_promote_limits_are_exact() -> None:
    many_empty = b"<root>" + b"<e/>" * 30_000 + b"<v>ok</v></root>"
    inp = given(many_empty, "sparse.xml")
    cfg_sparse = settings(sniff_bytes=4096)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        got = list(XML.read(inp, cfg_sparse))
        _, peak_read = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        resolved = XML.resolve(inp, Pointer(("root",)), cfg_sparse)
        _, peak_resolve = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(got) == 1 and got[0].text == "v: ok"
    assert resolved == "v: ok"
    assert peak_read < 1_500_000 and peak_resolve < 1_500_000

    bounded = "<r><a>1</a><b>2</b></r>"
    assert len(xml_pieces(bounded, max_xml_elements=3)) == 1
    with pytest.raises(ReadError, match="more than 2 elements") as err_elems:
        xml_pieces(bounded, max_xml_elements=2)
    assert err_elems.value.kind == "too_large"
    with pytest.raises(ReadError, match="more than 2 elements") as err_res_elems:
        XML.resolve(given(bounded, "b.xml"), Pointer(("r",)), settings(max_xml_elements=2))
    assert err_res_elems.value.kind == "too_large"

    promote_doc = "<root><a>1234</a></root>"
    exact = xml_pieces(promote_doc, max_chunk_chars=8)
    assert [(p.locator, p.text, p.fields) for p in exact] == [(Pointer(("root",)), "a: 1234", (("a", "1234"),))]
    promoted = xml_pieces(promote_doc, max_chunk_chars=7)
    assert [(p.locator, p.text, p.fields) for p in promoted] == [(Pointer(("root", "a", "0")), "1234", ())]


def test_xml_declared_encoding_supports_cp1251_bom_precedence_and_invalid_encoding_errors() -> None:
    cp1251_xml = (
        '<?xml version="1.0" encoding="windows-1251"?>'
        '<doc><item>Ѓорче, Ќерамидница и Џумајлија</item></doc>'
    ).encode("cp1251")
    inp_1251 = given(cp1251_xml, "mk.xml")
    assert [p.text for p in xml_pieces(cp1251_xml)] == ["item: Ѓорче, Ќерамидница и Џумајлија"]
    assert XML.resolve(inp_1251, Pointer(("doc",)), DEFAULTS) == "item: Ѓорче, Ќерамидница и Џумајлија"
    assert XML.encoding is not None and XML.encoding(inp_1251, DEFAULTS) == "cp1251"

    single_q = "<?xml version='1.0' encoding='windows-1251'?><doc>ЃЌЏ</doc>".encode("cp1251")
    assert [p.text for p in xml_pieces(single_q)] == ["ЃЌЏ"]

    bom_xml = b"\xef\xbb\xbf" + '<?xml version="1.0" encoding="windows-1251"?><doc>Ѓорче</doc>'.encode("utf-8")
    inp_bom = given(bom_xml, "bom.xml")
    assert XML.encoding is not None and XML.encoding(inp_bom, DEFAULTS) == "utf-8-sig"
    assert [p.text for p in xml_pieces(bom_xml)] == ["Ѓорче"]

    utf32_bom_xml = codecs.BOM_UTF32_BE + "<doc>Зелен</doc>".encode("utf-32-be")
    assert [p.text for p in xml_pieces(utf32_bom_xml)] == ["Зелен"]
    utf16le_decl_xml = codecs.BOM_UTF16_LE + (
        '<?xml version="1.0" encoding="utf-16-le"?><doc>Ѓорче</doc>'
    ).encode("utf-16-le")
    assert [p.text for p in xml_pieces(utf16le_decl_xml)] == ["Ѓорче"]
    utf16be_bom_xml = codecs.BOM_UTF16_BE + (
        '<?xml version="1.0" encoding="windows-1251"?><doc>Зелен</doc>'
    ).encode("utf-16-be")
    assert [p.text for p in xml_pieces(utf16be_bom_xml)] == ["Зелен"]

    no_enc_attr = '<?xml version="1.0"?><doc>Caf\xe9</doc>'.encode("cp1252")
    assert [p.text for p in xml_pieces(no_enc_attr)] == ["Café"]

    stylesheet_pi = '<?xml-stylesheet type="text/xsl" encoding="windows-1251"?><doc>Ѓорче</doc>'.encode("utf-8")
    assert [p.text for p in xml_pieces(stylesheet_pi)] == ["Ѓорче"]
    stylesheet_bad = b'<?xml-stylesheet type="text/xsl" encoding="no-such-codec"?><doc>ok</doc>'
    assert [p.text for p in xml_pieces(stylesheet_bad)] == ["ok"]

    utf8_with_meta = '<doc><meta charset="windows-1251"/><item>Ѓорче Петров</item></doc>'.encode("utf-8")
    inp_utf8_meta = given(utf8_with_meta, "meta.xml")
    assert XML.encoding is not None and XML.encoding(inp_utf8_meta, DEFAULTS) == "utf-8"
    assert any("item: Ѓорче Петров" in p.text for p in XML.read(inp_utf8_meta, DEFAULTS))
    cp1251_meta_only = '<doc><meta charset="windows-1251"/><item>Ѓорче</item></doc>'.encode("cp1251")
    with pytest.raises(ReadError) as err_meta_xml:
        list(XML.read(given(cp1251_meta_only, "meta_only.xml"), DEFAULTS))
    assert err_meta_xml.value.kind == "encoding"

    aligned_bad = []
    for bad_enc in (
        "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le",
        "cp500", "cp037", "utf-7", "unicode_escape", "raw_unicode_escape",
        "charmap", "mbcs", "oem", "iso-2022-jp", "hz",
    ):
        payload = f'<?xml version="1.0" encoding="{bad_enc}"?><a/>'.encode("ascii")
        pad = (-len(payload)) % 4
        if pad:
            payload = payload[:-2] + b" " * pad + b"/>"
        assert len(payload) % 4 == 0
        aligned_bad.append(payload)

    for bad_xml in (
        b'<?xml version="1.0" encoding="secret-bad-codec"?><a/>',
        b'<?xml version="1.0" encoding="undefined"?><a/>',
        b'<?xml version="1.0" encoding=""?><a/>',
        b'<?xml version="1.0" encoding="123 bad!"?><a/>',
        b'<?xml version="1.0" encoding="windows 1251"?><a>\x81</a>',
        b'<?xml version="1.0" encoding="cp1251!"?><a>\x81</a>',
        b'<?xml version="1.0" encoding="base64"?><a/>',
        b'<?xml version="1.0" encoding="rot13"?><a/>',
        b'<?xml version="1.0" encoding="idna"?><a/>',
        b'<?xml version="1.0" encoding="utf-8"?><a>\x81\xff</a>',
        b'<?xml version="1.0" encoding=unquoted?><a/>',
        *aligned_bad,
    ):
        with pytest.raises(ReadError) as err_bad:
            list(XML.read(given(bad_xml, "bad.xml"), DEFAULTS))
        assert err_bad.value.kind == "encoding"
        assert "secret-bad-codec" not in str(err_bad.value)


def test_xml_bom_with_declaration_matches_defaults_across_small_block_sizes() -> None:
    xml_cases = (
        codecs.BOM_UTF16_LE
        + '<?xml version="1.0" encoding="utf-16"?><doc><item>Ѓорче</item></doc>'.encode("utf-16-le"),
        codecs.BOM_UTF16_LE
        + '<?xml version="1.0" encoding="windows-1251"?><doc><item>Ѓорче</item></doc>'.encode("utf-16-le"),
        codecs.BOM_UTF16_BE
        + '<?xml version="1.0" encoding="windows-1251"?><doc><item>Ѓорче</item></doc>'.encode("utf-16-be"),
        codecs.BOM_UTF8
        + '<?xml version="1.0" encoding="windows-1251"?><doc><item>Ѓорче</item></doc>'.encode("utf-8"),
        codecs.BOM_UTF32_LE
        + '<?xml version="1.0" encoding="windows-1251"?><doc><item>Ѓорче</item></doc>'.encode("utf-32-le"),
    )
    for raw in xml_cases:
        expected = list(XML.read(given(raw, "decl.xml"), DEFAULTS))
        assert [p.text for p in expected] == ["item: Ѓорче"]
        for n in range(1, 65):
            cfg = settings(sniff_bytes=n)
            inp = given(raw, "decl.xml")
            assert list(XML.read(inp, cfg)) == expected
            assert XML.resolve(inp, Pointer(("doc",)), cfg) == "item: Ѓорче"

    for empty_or_truncated in (codecs.BOM_UTF8, codecs.BOM_UTF8 + b"<?xml "):
        with pytest.raises(ReadError) as err_eof:
            list(XML.read(given(empty_or_truncated, "eof.xml"), settings(sniff_bytes=2)))
        assert err_eof.value.kind == "damaged"

    assert _Utf8BlockStream(iter([])).read(8) == b""
    it_tag = iter(["<d", "oc>", "rest"])
    assert _Utf8BlockStream(it_tag).read(2) == b"<d" and next(it_tag) == "oc>"
    it_non = iter(["<document>", "rest"])
    assert _Utf8BlockStream(it_non).read(10) == b"<document>" and next(it_non) == "rest"
    it_pi = iter(["<?xml-", "stylesheet?>"])
    assert _Utf8BlockStream(it_pi).read(6) == b"<?xml-" and next(it_pi) == "stylesheet?>"
    it_done = iter(['<?xml version="1.0"?>', "<doc/>"])
    s_done = _Utf8BlockStream(it_done)
    assert s_done.read(5) == b"<?xml" and next(it_done) == "<doc/>" and s_done.read(64) == b' version="1.0"?>'
    ws_decl = _Utf8BlockStream(iter(["  <?XML ", 'version="1.0" encoding="windows-1251"?>'])).read(100)
    assert b'encoding="utf-8"' in ws_decl
    split_upper = _Utf8BlockStream(iter(["<?XM", "L ", 'version="1.0" encoding="windows-1251"?>'])).read(100)
    assert b'encoding="utf-8"' in split_upper
    it_cap = iter(["<?xml ", " " * 1018, "tail"])
    assert _Utf8BlockStream(it_cap).read(6) == b"<?xml " and next(it_cap) == "tail"
    cdata_xml = (
        codecs.BOM_UTF16_LE
        + ('<?xml version="1.0" encoding="windows-1251"?><doc><![CDATA['
           '<?xml version="1.0" encoding="windows-1251"?>]]></doc>').encode("utf-16-le")
    )
    assert [p.text for p in XML.read(given(cdata_xml, "cd.xml"), settings(sniff_bytes=8))] == [
        '<?xml version="1.0" encoding="windows-1251"?>'
    ]
    s_body = _Utf8BlockStream(iter(["<doc>", '<?xml version="1.0" encoding="windows-1251"?>', "</doc>"]))
    assert s_body.read(5) == b"<doc>"
    assert b'encoding="windows-1251"' in s_body.read(100)
