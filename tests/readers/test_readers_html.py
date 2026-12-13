import codecs
import random
import re
import sys

import pytest

from genai_skopje.locators import Line, Lines, Pointer, Section, format_locator
from genai_skopje.readers import ReadError
from genai_skopje.readers.html import HTML
from readerfixtures import DEFAULTS, CountingInput, given, settings


def pieces(data: bytes | str, name: str = "page.html", **changes: object) -> list:
    return list(HTML.read(given(data, name), settings(**changes)))


def test_html_reader_metadata_and_encoding_hook() -> None:
    from genai_skopje.readers.encoding import detect_html_encoding

    assert HTML.name == "html"
    assert HTML.encoding is detect_html_encoding


def test_headings_paragraphs_lists_and_tables_produce_sections_and_pieces() -> None:
    html = (
        "<!DOCTYPE html>\n"
        "<html><head><title>Ignored Title?</title>\n"
        "<style>.x{color:red}</style><script>var secret='bad';</script></head>\n"
        "<body><!-- comment ignored -->\n"
        "<h1>Overview</h1>\n"
        "<p>Total buses: <b>42</b> &amp; trams: 10.</p>\n"
        "<ul><li>North depot</li><li>South depot</li></ul>\n"
        "<h2>Schedule</h2>\n"
        "<table>\n"
        "  <thead><tr><th>Route</th><th>Frequency</th></tr></thead>\n"
        "  <tbody><tr><td>R1</td><td>12 min</td></tr></tbody>\n"
        "</table>\n"
        "</body></html>\n"
    )
    read = pieces(html)

    assert len(read) >= 2
    assert all(format_locator(p.locator) for p in read)
    combined = "\n".join(p.text for p in read)
    assert "secret" not in combined and "color:red" not in combined and "comment ignored" not in combined
    assert "Total buses: 42 & trams: 10." in combined
    assert "North depot" in combined and "South depot" in combined
    assert "Route: R1; Frequency: 12 min" in combined
    assert any(isinstance(p.locator, Section) and p.locator.title == "Overview" for p in read)
    assert any(isinstance(p.locator, Section) and p.locator.title == "Schedule" for p in read)


def test_text_before_first_heading_uses_line_or_lines_and_table_without_headers_joins_cells() -> None:
    html = (
        "<html><body>\n"
        "<p>Lead note before headings.</p>\n"
        "<table><tr><td>East</td><td>150</td></tr></table>\n"
        "<noscript>JS disabled notice</noscript>\n"
        "<template><p>Hidden template</p></template>\n"
        "<svg><text>SVG text</text></svg>\n"
        "</body></html>\n"
    )
    read = pieces(html)

    assert all(isinstance(p.locator, (Line, Lines)) for p in read)
    joined = "\n".join(p.text for p in read)
    assert "Lead note before headings." in joined
    assert "East | 150" in joined
    assert "JS disabled" not in joined and "Hidden template" not in joined and "SVG text" not in joined


def test_uncitable_heading_title_falls_back_to_line_locators_and_implicit_html_closes() -> None:
    html = (
        '<html><body>\n'
        '<h1>Zone "A" | North</h1>\n'
        '<p>First line<p>Second line\n'
        '<ul><li>Item 1<li>Item 2</ul>\n'
        '<dl><dt>Term<dd>Def</dl>\n'
        '<table><tr><td>C1<td>C2<tr><td>V1<td>V2</table>\n'
        '</body></html>\n'
    )
    read = pieces(html, max_chunk_chars=60)

    assert all(isinstance(p.locator, (Line, Lines)) for p in read)
    assert all(format_locator(p.locator) for p in read)
    joined = "\n".join(p.text for p in read)
    assert "First line" in joined and "Second line" in joined
    assert "Item 1" in joined and "Item 2" in joined
    assert "C1 | C2" in joined and "V1 | V2" in joined


def test_nested_table_and_void_elements_and_line_breaks_resolve_cleanly() -> None:
    html = (
        "<html><body>\n"
        "<p>Line a<br/>Line b</p>\n"
        "<table><tr><th>Outer</th><th>Sub</th></tr>"
        "<tr><td>M1</td><td><table><tr><td>S1</td><td>S2</td></tr></table></td></tr></table>\n"
        "<pre>  keep  spaces\n  here </pre>\n"
        "</body></html>\n"
    )
    inp = given(html, "n.html")
    read = list(HTML.read(inp, DEFAULTS))
    text = "\n".join(p.text for p in read)
    assert "Line a" in text and "Line b" in text
    assert "Outer: M1" in text and "S1 | S2" in text
    for p in read:
        resolved = HTML.resolve(inp, p.locator, DEFAULTS)
        assert resolved is not None and resolved.strip()


def test_cr_and_crlf_line_endings_and_chunk_splitting_resolve_consistently() -> None:
    long_word = "w" * 95
    html = f"<h1>Notes</h1>\r\n<p>{long_word}</p>\r<p>End.</p>\r"
    inp = given(html.encode("utf-8"), "cr.html")
    cfg = settings(sniff_bytes=8, max_chunk_chars=40)
    read = list(HTML.read(inp, cfg))

    assert [p.continued for p in read[1:4]] == [False, True, True]
    assert HTML.resolve(inp, read[1].locator, cfg) == long_word[:40]
    assert HTML.resolve(inp, Line(2), cfg) == long_word[:40]
    assert HTML.resolve(inp, Lines(1, 3), settings(max_chunk_chars=500)) is not None


def test_resolve_rejects_missing_out_of_range_or_cross_section_locators() -> None:
    html = (
        "<html><body>\n"
        "<h1>First</h1>\n"
        "<p>Alpha</p>\n"
        "<h1>Second</h1>\n"
        "<p>Beta</p>\n"
        "</body></html>\n"
    )
    inp = given(html, "s.html")
    assert HTML.resolve(inp, Section("First", 2, 3), DEFAULTS) == "First\nAlpha"
    assert HTML.resolve(inp, Section("First", 2, 5), DEFAULTS) is None
    assert HTML.resolve(inp, Section("Wrong", 2, 3), DEFAULTS) is None
    assert HTML.resolve(inp, Line(99), DEFAULTS) is None
    assert HTML.resolve(inp, Pointer(("a",)), DEFAULTS) is None


def test_boundary_tags_stray_closers_empty_headings_and_split_crlf() -> None:
    html = (
        b"<html><body>\r\n"
        b"<svg><g><br/></g></svg><noscript><br></noscript>\r\n"
        b"<h1><br/>   </h1>\r\n"
        b"<p>First</p>\r\n"
        b"<p>Line a<span> </span><br>Line b</div></p>\r\n"
        b"<ul><li><b>bold<li>next</ul>\r\n"
        b"<table><tr><td></td><td></td></tr><tr><td>One<br/>Two</td></tr></table>\r\n"
        b"</body></html>"
    )
    inp = given(html, "edge.html")
    cfg = settings(sniff_bytes=5)
    got = list(HTML.read(inp, cfg))
    joined = "\n".join(p.text for p in got)
    assert "First" in joined and "Line a" in joined and "Line b" in joined
    assert "bold" in joined and "next" in joined and "One Two" in joined
    assert HTML.resolve(inp, Line(2), cfg) is None
    assert HTML.resolve(inp, Lines(5, 2), cfg) is None
    assert [p.text for p in pieces(b"<p>a\r\nb</p>", sniff_bytes=5)] == ["a b"]
    assert [p.text for p in pieces(b"<p>a\r\rb</p>\n", sniff_bytes=5)] == ["a b"]
    assert [p.text for p in pieces("<li>orphan<li>next")] == ["orphan\nnext"]
    # Regression checks from review: double CR before boundary keeps line count; empty thead does not eat data;
    # unclosed tags at EOF are still flushed.
    boundary_cr = b"<p>One\r\r</p>\n<h1>Head</h1>\n<p>Two</p>"
    got_cr = list(HTML.read(given(boundary_cr, "cr2.html"), settings(sniff_bytes=8)))
    assert got_cr[-1].locator == Section("Head", 4, 5)
    assert HTML.resolve(given(boundary_cr, "cr2.html"), Section("Head", 4, 5), DEFAULTS) == "Head\nTwo"
    empty_thead = "<table><thead></thead><tr><td>D1</td><td>D2</td></tr><tr><td>E1</td><td>E2</td></tr></table>"
    assert pieces(empty_thead)[0].text == "D1 | D2\nE1 | E2"
    assert pieces("<h1>Unclosed heading")[0].text == "Unclosed heading"

    deep_end_ok = "<div>" * 5 + "<img/>" + "</div>" * 5 + "<p>Ok</p>"
    deep_end_bad = "<div>" * 6 + "<img/>" + "</div>" * 6 + "<p>No</p>"
    assert "Ok" in pieces(deep_end_ok, max_markup_depth=6)[-1].text
    with pytest.raises(ReadError, match="deeper than 6"):
        pieces(deep_end_bad, max_markup_depth=6)

    mixed_same_line = (
        "<html><body>\n"
        "<h1>First</h1>\n"
        "\n"
        "<p>Alpha</p><h1>Second</h1>\n"
        "<p>Beta</p>\n"
        "<h1>First</h1>\n"
        "<p>Gamma</p>\n"
        "</body></html>"
    )
    inp2 = given(mixed_same_line, "same.html")
    assert HTML.resolve(inp2, Section("First", 2, 4), DEFAULTS) == "First\nAlpha"
    assert HTML.resolve(inp2, Section("First", 3, 3), DEFAULTS) is None
    assert HTML.resolve(inp2, Section("First", 2, 7), DEFAULTS) is None
    assert HTML.resolve(inp2, Section("First", 6, 7), DEFAULTS) == "First\nGamma"


@pytest.mark.parametrize("bad", [
    b"",
    b"   \n\t ",
    b"<html><head><style>body{}</style><script>1</script></head><body><!-- none --></body></html>",
    b"<html><body><div><span>   </span></div></body></html>",
], ids=["zero-bytes", "whitespace", "script-only", "empty-tags"])
def test_empty_or_non_visible_html_is_damaged(bad: bytes) -> None:
    with pytest.raises(ReadError, match="no readable text") as err:
        pieces(bad)
    assert err.value.kind == "damaged"
    with pytest.raises(ReadError) as err2:
        HTML.resolve(given(bad, "e.html"), Line(1), DEFAULTS)
    assert err2.value.kind == "damaged"


def test_size_and_nesting_depth_limits_are_exact_boundaries() -> None:
    deep_ok = "<div>" * 5 + "<p>Ok</p>" + "</div>" * 5
    deep_bad = "<div>" * 6 + "<p>No</p>" + "</div>" * 6
    assert "Ok" in pieces(deep_ok, max_markup_depth=6)[0].text
    with pytest.raises(ReadError, match="deeper than 6") as err_deep:
        pieces(deep_bad, max_markup_depth=6)
    assert err_deep.value.kind == "damaged"

    exact = b"<p>Hello</p>"
    assert pieces(exact, max_html_bytes=len(exact))[0].text == "Hello"
    with pytest.raises(ReadError, match="over the limit") as err_big:
        pieces(exact + b" ", max_html_bytes=len(exact))
    assert err_big.value.kind == "too_large"


def test_cp1252_and_bad_encoding_and_streaming_open_count() -> None:
    cp1252_html = "<p>Caf\xe9 zone</p>".encode("cp1252")
    assert pieces(cp1252_html)[0].text == "Café zone"
    with pytest.raises(ReadError) as err:
        pieces(b"\x81\x8d\x8f\x90\x9d<p>x</p>")
    assert err.value.kind == "encoding"

    body = ("<html><body>" + "".join(f"<p>Paragraph {i}</p>\n" for i in range(50)) + "</body></html>").encode()
    counted = CountingInput(body, "stream.html")
    out = list(HTML.read(counted, settings(sniff_bytes=64)))
    assert len(out) >= 1 and counted.read_bytes < len(body) * 3


def test_html_meta_charset_and_http_equiv_decode_cp1251_and_bom_precedence() -> None:
    charset_doc = '<meta charset="windows-1251"><p>Зелен катастар</p>'.encode("cp1251")
    inp1 = given(charset_doc, "cyr.html")
    assert [p.text for p in HTML.read(inp1, DEFAULTS)] == ["Зелен катастар"]
    assert HTML.encoding is not None and HTML.encoding(inp1, DEFAULTS) == "cp1251"
    assert HTML.resolve(inp1, Line(1), DEFAULTS) == "Зелен катастар"

    for head_tag in (
        '<meta http-equiv="Content-Type" content="text/html; charset=windows-1251">',
        "<meta content='text/html; charset=cp1251' http-equiv='content-type'/>",
    ):
        mac = f"<html><head>{head_tag}</head><body><p>Ѓорче и Ќерамидница</p></body></html>".encode("cp1251")
        inp_mac = given(mac, "mac.html")
        assert [p.text for p in HTML.read(inp_mac, DEFAULTS)] == ["Ѓорче и Ќерамидница"]
        assert HTML.encoding is not None and HTML.encoding(inp_mac, DEFAULTS) == "cp1251"

    bom_doc = codecs.BOM_UTF8 + '<meta charset="windows-1251"><p>Зелен катастар</p>'.encode("utf-8")
    inp_bom = given(bom_doc, "bom.html")
    assert HTML.encoding is not None and HTML.encoding(inp_bom, DEFAULTS) == "utf-8-sig"
    assert [p.text for p in HTML.read(inp_bom, DEFAULTS)] == ["Зелен катастар"]
    assert HTML.encoding(given(codecs.BOM_UTF32_BE + "<p>Шума</p>".encode("utf-32-be"), "u32.html"),
                         settings(sniff_bytes=1)) == "utf-32"

    commented = b'<!-- <meta charset="windows-1251"> --><p>Caf\xe9</p>'
    assert [p.text for p in pieces(commented)] == ["Café"]
    viewport = b'<meta name="viewport" content="width=device-width"><p>Caf\xe9</p>'
    assert [p.text for p in pieces(viewport)] == ["Café"]
    no_charset = b'<meta http-equiv="Content-Type" content="text/html"><p>Caf\xe9</p>'
    assert [p.text for p in pieces(no_charset)] == ["Café"]
    utf16_meta = b'<meta charset="utf-16"><p>A</p>' + b" " * 17  # 48 bytes (% 4 == 0)
    assert len(utf16_meta) % 4 == 0
    assert [p.text for p in pieces(utf16_meta)] == ["A"]
    utf16le_meta = b'<meta charset="utf-16-le"><p>ok</p>             '  # 48 bytes (% 4 == 0)
    assert len(utf16le_meta) % 4 == 0
    assert [p.text for p in pieces(utf16le_meta)] == ["ok"]
    utf32_meta = b'<meta charset="utf-32"><p>A</p>' + b" " * 17  # 48 bytes (% 4 == 0)
    assert len(utf32_meta) % 4 == 0
    assert [p.text for p in pieces(utf32_meta)] == ["A"]
    utf32le_meta = b'<meta charset="utf-32-le"><p>A</p>              '  # 48 bytes (% 4 == 0)
    assert len(utf32le_meta) % 4 == 0
    assert [p.text for p in pieces(utf32le_meta)] == ["A"]
    assert [p.text for p in pieces('<meta charset="undefined"><p>И</p>'.encode("utf-8"))] == ["И"]
    assert [p.text for p in pieces(b'<meta charset="utf-7"><p>A+AQE-B</p>')] == ["A+AQE-B"]
    assert [p.text for p in pieces(b'<meta charset="unicode_escape"><p>C:\\new \\x41</p>')] == [r"C:\new \x41"]
    assert [p.text for p in pieces(b'<meta charset="raw_unicode_escape"><p>\\u0041</p>')] == [r"\u0041"]
    assert [p.text for p in pieces(b"<meta charset=windows-1251><p>\x81\xee\xf0\xf7\xe5</p>")] == ["Ѓорче"]
    utf32_bom_html = codecs.BOM_UTF32_LE + "<p>Зелен катастар</p>".encode("utf-32-le")
    assert [p.text for p in pieces(utf32_bom_html)] == ["Зелен катастар"]
    for bad_meta in (
        b'<meta charset="undefined"><p>\x81</p>',
        b'<meta charset="base64"><p>\x81</p>',
        b'<meta charset="idna"><p>\x81</p>',
        b'<meta charset="cp500"><p>\x81</p>',
        b'<meta charset="cp037"><p>\x81</p>',
        b'<meta charset="unicode_escape"><p>\x81</p>',
        b'<meta charset="raw_unicode_escape"><p>\x81</p>',
        b'<meta charset="charmap"><p>\x81</p>',
        b'<meta charset="mbcs"><p>\x81</p>',
        b'<meta charset="oem"><p>\x81</p>',
        b'<meta charset="iso-2022-jp"><p>\x81</p>',
        b'<meta charset="windows 1251"><p>\x81</p>',
        b'<meta charset="cp1251!"><p>\x81</p>',
        b'<meta http-equiv="refresh" content="0; charset=windows-1251"><p>\x81</p>',
        b'<meta name="keywords" content="text/html; charset=windows-1251"><p>\x81</p>',
    ):
        with pytest.raises(ReadError) as err_meta:
            pieces(bad_meta)
        assert err_meta.value.kind == "encoding"
    both_attrs = (
        '<meta charset="windows-1251" http-equiv="Content-Type" '
        'content="text/html; charset=iso-8859-5"><p>Ѓорче</p>'
    ).encode("cp1251")
    assert [p.text for p in pieces(both_attrs)] == ["Ѓорче"]
    base64_meta = '<meta charset="base64"><p>И</p>'.encode("utf-8")
    assert [p.text for p in pieces(base64_meta)] == ["И"]
    idna_meta = '<meta charset="idna"><p>И</p>'.encode("utf-8")
    assert [p.text for p in pieces(idna_meta)] == ["И"]
    bad_then_good = (
        '<meta charset="no-such-codec"><meta charset="windows-1251"><p>Ѓорче</p>'
    ).encode("cp1251")
    assert [p.text for p in pieces(bad_then_good)] == ["Ѓорче"]
    stale_meta = '<meta charset="windows-1251"><p>И</p>'.encode("utf-8")
    assert [p.text for p in pieces(stale_meta)] == ["И"]
    assert HTML.encoding is not None and HTML.encoding(given(stale_meta, "u.html"), DEFAULTS) == "utf-8"


def test_html5_implicit_closes_prevent_false_depth_overflow_and_kill_p_mutants() -> None:
    select_html = (
        "<html><body><select>"
        + "".join(f"<option>Option {i}" for i in range(250))
        + "<optgroup label='A'><option>X<optgroup label='B'><option>Y"
        + "</select></body></html>"
    )
    read = pieces(select_html)
    joined = "\n".join(p.text for p in read)
    assert "Option 0" in joined and "Option 249" in joined and "X" in joined and "Y" in joined

    ruby_html = "<ruby>Base" + "<rt>r<rp>(" * 20 + "</ruby>"
    assert "Base" in pieces(ruby_html, max_markup_depth=6)[0].text

    p_repeat = pieces("<p>Item" * 12, max_markup_depth=5)
    assert p_repeat[0].text.count("Item") == 12
    p_inline = pieces("<p><b>Bold" * 10, max_markup_depth=5)
    assert "Bold" in p_inline[0].text
    p_div = pieces("<p>Text<div>Block</div>" * 6, max_markup_depth=5)
    assert "Text\nBlock" in p_div[0].text
    p_hr = pieces("<p>Line<hr/>" * 10 + "<p>Tail", max_markup_depth=5)
    assert "Line" in p_hr[0].text and "Tail" in p_hr[0].text
    assert [p.text for p in pieces("<p><b><i>Text<hr/>After", max_markup_depth=3)] == ["Text\nAfter"]
    assert [p.text for p in pieces("<p><b><i>Text<div>Block</div>", max_markup_depth=3)] == ["Text\nBlock"]
    assert [p.text for p in pieces("<p>Outer <template><p>Hidden</template>After")] == ["Outer After"]
    for scope_tag in ("button", "object", "applet", "marquee"):
        scoped = f"<p>A<{scope_tag}>B<p>C</{scope_tag}>D</p>"
        assert [p.text for p in pieces(scoped)] == ["AB\nC\nD"]


def test_numeric_newline_charrefs_keep_source_line_numbers_and_chunk_limit_is_exact() -> None:
    doc = (
        "<p>Alpha&#10;&#x0a;&#13;Beta &amp; x=1&y=2 &#65;</p>\n"
        "<h1>Next</h1>\n"
        "<p>&#32;&amp; End</p><script>&amp;&#10;</script>\n"
        "<pre>L1&#10;L2</pre>"
    )
    inp = given(doc, "refs.html")
    got = list(HTML.read(inp, DEFAULTS))
    assert got[0].locator == Line(1)
    assert got[0].text == "Alpha Beta & x=1&y=2 A"
    assert got[1].locator == Section("Next", 2, 4)
    assert "& End" in got[1].text
    assert HTML.resolve(inp, Line(5), DEFAULTS) is None
    assert HTML.resolve(given("<pre>L1&#10;L2</pre>", "pre.html"), Line(2), DEFAULTS) is None
    assert [p.locator for p in pieces("<pre>L1&#10;L2</pre>")] == [Line(1)]

    boundary = "<p>aaaa</p>\n<p>bbbbb</p>"
    exact = pieces(boundary, max_chunk_chars=10)
    assert len(exact) == 1 and exact[0].locator == Lines(1, 2) and exact[0].text == "aaaa\nbbbbb"
    split = pieces(boundary, max_chunk_chars=9)
    assert [p.locator for p in split] == [Line(1), Line(2)]
    assert [p.text for p in split] == ["aaaa", "bbbbb"]


def test_charref_edge_cases_and_linear_entity_step_count() -> None:
    literal_hash = pieces("<p>Use &# for hash</p><h1>Title</h1><p>Body</p>")
    assert [(p.locator, p.text) for p in literal_hash] == [
        (Line(1), "Use &# for hash"),
        (Section("Title", 1, 1), "Title\nBody"),
    ]
    assert [p.text for p in pieces("<p>&#65a &#66b</p>")] == ["Aa Bb"]
    assert [p.text for p in pieces("<p>x &amp")] == ["x &"]

    def profile_steps(payload: str) -> int:
        steps = 0

        def trace(_frame: object, event: str, _arg: object) -> None:
            nonlocal steps
            if event in ("call", "c_call"):
                steps += 1

        prev = sys.getprofile()
        sys.setprofile(trace)
        try:
            list(HTML.read(given(payload, "lin.html"), DEFAULTS))
        finally:
            sys.setprofile(prev)
        return steps

    steps_small = profile_steps("<p>item &amp; val</p>\n" * 200)
    steps_large = profile_steps("<p>item &amp; val</p>\n" * 2000)
    assert steps_large < steps_small * 15

    many = pieces("<p>item &amp; val</p>\n" * 20_000)
    assert many and "item & val" in many[0].text


def test_multiline_elements_leading_trailing_newlines_and_charref_boundaries() -> None:
    p_multi = given("<p>L1\nL2\nL3</p>", "multi.html")
    assert [(p.locator, p.text) for p in HTML.read(p_multi, DEFAULTS)] == [(Lines(1, 3), "L1 L2 L3")]
    for line_no in (1, 2, 3):
        assert HTML.resolve(p_multi, Line(line_no), DEFAULTS) == "L1 L2 L3"
    assert HTML.resolve(p_multi, Lines(1, 3), DEFAULTS) == "L1 L2 L3"

    p_lead_trail = given("<p>\n  Text on line 2\n</p>", "lead.html")
    assert [(p.locator, p.text) for p in HTML.read(p_lead_trail, DEFAULTS)] == [(Line(2), "Text on line 2")]
    assert HTML.resolve(p_lead_trail, Line(1), DEFAULTS) is None
    assert HTML.resolve(p_lead_trail, Line(2), DEFAULTS) == "Text on line 2"
    assert HTML.resolve(p_lead_trail, Line(3), DEFAULTS) is None

    nested_lines = given("<html>\n<body>\n<p>\nPara\nmore\n</p>", "nested.html")
    assert [(p.locator, p.text) for p in HTML.read(nested_lines, DEFAULTS)] == [(Lines(4, 5), "Para more")]
    assert HTML.resolve(nested_lines, Line(3), DEFAULTS) is None
    assert HTML.resolve(nested_lines, Line(4), DEFAULTS) == "Para more"
    assert HTML.resolve(nested_lines, Line(5), DEFAULTS) == "Para more"
    assert HTML.resolve(nested_lines, Line(6), DEFAULTS) is None

    assert [(p.locator, p.text) for p in pieces("<p>&#10;\nLine2</p>")] == [(Line(2), "Line2")]
    assert HTML.resolve(given("<p>&#10;\nLine2</p>", "c1.html"), Line(1), DEFAULTS) is None
    assert [(p.locator, p.text) for p in pieces("<p>Line1\n&#10;</p>")] == [(Line(1), "Line1")]
    assert HTML.resolve(given("<p>Line1\n&#10;</p>", "c2.html"), Line(2), DEFAULTS) is None
    assert [(p.locator, p.text) for p in pieces("<p>&#10;w1\nw2&#10;</p>")] == [(Lines(1, 2), "w1 w2")]
    assert [(p.locator, p.text) for p in pieces("<p>Hello\n<!-- multi\nline -->\n</p>")] == [(Line(1), "Hello")]
    assert [(p.locator, p.text) for p in pieces("<p>Hello\n</>\n</p>")] == [(Line(1), "Hello")]
    pre_lead = "<pre>\n  indented\n  </pre>"
    assert [(p.locator, p.text) for p in pieces(pre_lead, sniff_bytes=7)] == [(Line(2), "  indented")]
    assert [(p.locator, p.text) for p in pieces("<pre>  \t\n \n\n  indented\n  </pre>")] == [(Line(4), "  indented")]
    assert [p.text for p in pieces("<div>a   b<pre>  c  </pre></div>")] == ["a b\n  c"]


def test_html_round_trip_and_exact_line_span_invariant() -> None:
    line_marker_re = re.compile(r"(?:w|hdr)\d{4}")
    piece_marker_re = re.compile(r"w\d{4}|hdr\d{4}(?!:)")

    def loc_bounds(loc: object) -> tuple[int, int]:
        if isinstance(loc, Line):
            return loc.line, loc.line
        assert isinstance(loc, (Lines, Section))
        return loc.first, loc.last

    def check_doc(raw: str, cfg: object, name: str) -> None:
        norm = raw.replace("\r\n", "\n").replace("\r", "\n")
        line_of: dict[str, int] = {}
        for ln, text_line in enumerate(norm.split("\n"), 1):
            for m in line_marker_re.findall(text_line):
                line_of[m] = ln
        inp = given(raw.encode("utf-8"), name)
        got = list(HTML.read(inp, cfg))
        assert got
        covered: set[int] = set()
        for piece in got:
            assert HTML.resolve(inp, piece.locator, cfg) == piece.text
            p_first, p_last = loc_bounds(piece.locator)
            markers = piece_marker_re.findall(piece.text)
            assert markers
            expected = (min(line_of[m] for m in markers), max(line_of[m] for m in markers))
            assert (p_first, p_last) == expected
            covered.update(range(p_first, p_last + 1))
        total_lines = len(norm.split("\n"))
        for ln in range(1, total_lines + 1):
            if ln not in covered:
                assert HTML.resolve(inp, Line(ln), cfg) is None

    curated = [
        "<html>\n<body>\n<p>\n  w0001 &amp; w0002\n  w0003&#10;  w0004\n</p>\n</body>\n</html>",
        "<h1>\n w0001\n</h1>\r\n<p>\n\t<b>w0002</b>\r\n\t<span>w0003</span>\r\n</p>\r\n",
        "<pre>\n\n  w0001  w0002\n  w0003&#10;w0004\n\n</pre>",
        "<table>\n<thead>\n<tr>\n<th>hdr0001</th><th>hdr0002</th>\n</tr>\n</thead>\n"
        "<tbody>\n<tr>\n<td>\nw0001\nw0002\n</td>\n<td>w0003</td>\n</tr>\n"
        "<tr><td>w0004</td><td>w0005</td></tr>\n</tbody>\n</table>",
        "<p>&#10;\nw0001\nw0002\n&#x0a;</p>\n<div><!-- skip\nskip -->\n<p>  w0003  </p>\n</div>",
        "<p>w0001<br/>w0002</p>\n<script>\nvar hidden = 'w9999';\n</script>\n<p>w0003</p>",
    ]
    for idx, doc in enumerate(curated):
        for cfg in (DEFAULTS, settings(sniff_bytes=7, max_chunk_chars=240)):
            check_doc(doc, cfg, f"curated_{idx}.html")

    rng = random.Random(20261119)
    eols = ("\n", "\r\n", "\r")
    entities = ("&amp;", "&lt;", "&gt;", "&copy;", "&#65;", "&#10;", "&#x0a;", "&NewLine;")
    for doc_idx in range(30):
        counter = 0

        def next_w(prefix: str = "w") -> str:
            nonlocal counter
            counter += 1
            return f"{prefix}{counter:04d}"

        parts = ["<!DOCTYPE html>", "<html>", "<head><title>Ignored Title</title></head>", "<body>"]
        for _ in range(rng.randint(3, 6)):
            kind = rng.choice(("p", "p_inline", "heading_p", "list", "table", "pre", "blockquote"))
            lead_blank = "\n" * rng.randint(0, 2)
            trail_blank = "\n" * rng.randint(0, 2)
            ent1, ent2 = rng.choice(entities), rng.choice(entities)
            if kind == "p":
                parts.append(f"<p>{lead_blank}  {next_w()} {ent1}\n  {next_w()} {ent2}{trail_blank}</p>")
            elif kind == "p_inline":
                parts.append(
                    f"<p>{lead_blank}<span>{next_w()}\n<b>{next_w()}</b></span><br/>\n{next_w()}{trail_blank}</p>"
                )
            elif kind == "heading_p":
                tag = rng.choice(("h1", "h2", "h3"))
                parts.append(f"<{tag}>\n  {next_w()} Section\n</{tag}>")
                parts.append(f"<p>{lead_blank}{next_w()}\n  {ent1} {next_w()}{trail_blank}</p>")
            elif kind == "list":
                parts.append(
                    f"<ul>\n  <li>{lead_blank}{next_w()}\n  {next_w()}</li>\n"
                    f"  <li>{next_w()}{trail_blank}</li>\n</ul>"
                )
            elif kind == "table":
                parts.append(
                    f"<table>\n  <thead><tr><th>{next_w('hdr')}</th><th>{next_w('hdr')}</th></tr></thead>\n"
                    f"  <tbody>\n    <tr><td>{lead_blank}{next_w()}\n{next_w()}</td><td>{next_w()}</td></tr>\n"
                    f"    <tr><td>{next_w()}</td><td>{next_w()}{trail_blank}</td></tr>\n  </tbody>\n</table>"
                )
            elif kind == "pre":
                parts.append(f"<pre>{lead_blank}  {next_w()}&#10;    {next_w()}\n  {next_w()}{trail_blank}</pre>")
            else:
                parts.append(f"<blockquote>{lead_blank}{next_w()} &amp;\n{next_w()}{trail_blank}</blockquote>")
            if rng.random() < 0.5:
                parts.append(rng.choice((
                    "<!-- skipped\ncomment\nblock -->",
                    "<script>\nconst s = 'x';\n</script>",
                    "<style>\np { margin: 0; }\n</style>",
                )))
        parts.extend(("</body>", "</html>", ""))
        eol = eols[doc_idx % len(eols)]
        doc_str = "\n".join(parts).replace("\n", eol)
        for cfg in (DEFAULTS, settings(sniff_bytes=7, max_chunk_chars=240)):
            check_doc(doc_str, cfg, f"rand_{doc_idx}.html")


def test_extract_html_tables_expands_rowspan_colspan_and_extracts_titles() -> None:
    from genai_skopje.readers.html import extract_html_tables

    html = (
        "<html><body>\n"
        "<h2>Green Inventory</h2>\n"
        "<table>\n"
        "  <thead>\n"
        "    <tr><th rowspan='2'>District</th><th colspan='2'>2024</th></tr>\n"
        "    <tr><th>Trees [1]</th><th>Share (%)*</th></tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr><td rowspan='2'>North</td><td>1,250</td><td>42.5%</td></tr>\n"
        "    <tr><td>800</td><td>27.5%</td></tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "<h2>Budget</h2>\n"
        "<table>\n"
        "  <caption>Annual Spend</caption>\n"
        "  <tr><td>Category</td><td>Amount</td></tr>\n"
        "  <tr><td>Parks</td><td>500</td></tr>\n"
        "</table>\n"
        "</body></html>\n"
    )
    tables = extract_html_tables(given(html, "inv.html"), DEFAULTS)

    assert len(tables) == 2
    t1, t2 = tables
    assert (t1.index, t1.title) == (1, "Green Inventory")
    assert t1.headers == ("District", "2024 - Trees [1]", "2024 - Share (%)*")
    assert t1.rows == (
        ("North", "1,250", "42.5%"),
        ("North", "800", "27.5%"),
    )
    assert (t2.index, t2.title) == (2, "Annual Spend")
    assert t2.headers == ("Category", "Amount")
    assert t2.rows == (("Parks", "500"),)


def test_html_table_edges_empty_rowspan_past_end_nested_and_malformed() -> None:
    from genai_skopje.readers.html import extract_html_tables

    html = (
        "<html><body>\n"
        "<h1>Outer Section</h1>\n"
        "<table></table>\n"
        "<table><tr><th>OnlyHeader</th></tr></table>\n"
        "<table><tr><td>SingleRowNoTh</td></tr></table>\n"
        "<table>\n"
        "  <caption>   </caption>\n"
        "  <tr></tr>\n"
        "  <tr><td>   </td><td></td></tr>\n"
        "  <tr><th colspan='bad' rowspan='-3'>Zone</th><th>Sub</th><th>Count</th></tr>\n"
        "  <tr><td rowspan='2'>East</td><td>A</td><td>10\n"
        "  <tr><td><table><tr><th>SubKey</th><th>SubVal</th></tr><tr><td>K1</td><td>V1</td></tr></table></td><td>15</td>\n"
        "  <tr><td rowspan='0'>West</td><td>B</td><td>20</td></tr>\n"
        "  <tr><td>C</td><td rowspan='99'>30</td></tr>\n"
        "  <tr><td></td><td>   </td></tr>\n"
        "</table>\n"
        "</body></html>\n"
    )
    tables = extract_html_tables(given(html, "edges.html"), DEFAULTS)

    assert [t.index for t in tables] == [1, 2]
    outer, inner = tables
    assert outer.title == "Outer Section"
    assert outer.headers == ("Zone", "Sub", "Count")
    assert outer.rows == (
        ("East", "A", "10"),
        ("East", "", "15"),
        ("West", "B", "20"),
        ("West", "C", "30"),
    )
    assert inner.headers == ("SubKey", "SubVal")
    assert inner.rows == (("K1", "V1"),)

    # Guard against malicious colspan / rowspan / total expanded cells: the table over a limit is left out, without an
    # error (decision of 25.11.2026).
    assert extract_html_tables(
        given("<table><tr><th colspan='20'>A</th></tr><tr><td>1</td></tr></table>", "bigc.html"),
        settings(max_repeated_columns=10),
    ) == []

    assert extract_html_tables(
        given("<table><tr><th rowspan='20'>A</th></tr><tr><td>1</td></tr></table>", "bigr.html"),
        settings(max_repeated_rows=10),
    ) == []

    assert extract_html_tables(
        given("<table>" + "<tr><td rowspan='0'>A</td><td>1</td></tr>" + "<tr><td>2</td></tr>" * 4 + "</table>",
              "r0.html"),
        settings(max_repeated_rows=3),
    ) == []

    # Over the cell limit only that table is left out; no error wipes the others (round 019b, 25.11.2026).
    assert extract_html_tables(
        given(
            "<table><tr><th colspan='4'>A</th></tr>"
            "<tr><td colspan='4'>1</td></tr><tr><td colspan='4'>2</td></tr></table>",
            "bigs.html",
        ),
        settings(max_sheet_cells=8),
    ) == []


def test_html_resolve_supports_table_header_row_and_cell_and_rejects_out_of_range() -> None:
    from genai_skopje.locators import TableCell, TableHeader, TableRow

    html = (
        "<html><body>\n"
        "<p>Intro paragraph.</p>\n"
        "<table><tr><th>EmptyData</th></tr></table>\n"
        "<table>\n"
        "  <tr><th></th><th>Trees [1]</th><th>Notes</th></tr>\n"
        "  <tr><td>Centar</td><td>450</td><td></td></tr>\n"
        "  <tr><td>Karpos</td><td>320</td><td>ok</td></tr>\n"
        "</table>\n"
        "</body></html>\n"
    )
    inp = given(html, "res.html")

    assert HTML.resolve(inp, TableHeader("1"), DEFAULTS) == "col_1 | Trees [1] | Notes"
    assert HTML.resolve(inp, TableRow("1", 1), DEFAULTS) == "Centar | 450 | "
    assert HTML.resolve(inp, TableRow("1", 2), DEFAULTS) == "Karpos | 320 | ok"
    assert HTML.resolve(inp, TableCell("1", 1, "Trees [1]"), DEFAULTS) == "Trees [1]: 450"
    assert HTML.resolve(inp, TableCell("1", 1, "trees"), DEFAULTS) == "Trees [1]: 450"
    assert HTML.resolve(inp, TableCell("1", 2, "notes"), DEFAULTS) == "Notes: ok"
    assert HTML.resolve(inp, TableCell("1", 1, "col_1"), DEFAULTS) == "col_1: Centar"
    assert HTML.resolve(inp, TableCell("1", 1, "col_2"), DEFAULTS) == "Trees [1]: 450"

    # Empty cell, missing column, missing row, missing or non-numeric table id return None.
    assert HTML.resolve(inp, TableCell("1", 1, "Notes"), DEFAULTS) is None
    assert HTML.resolve(inp, TableCell("1", 1, "Unknown"), DEFAULTS) is None
    assert HTML.resolve(inp, TableCell("1", 1, "col_99"), DEFAULTS) is None
    assert HTML.resolve(inp, TableCell("1", 9, "Notes"), DEFAULTS) is None
    assert HTML.resolve(inp, TableRow("1", 3), DEFAULTS) is None
    assert HTML.resolve(inp, TableHeader("2"), DEFAULTS) is None
    assert HTML.resolve(inp, TableHeader("abc"), DEFAULTS) is None
    assert HTML.resolve(inp, TableRow("2", 1), DEFAULTS) is None
    assert HTML.resolve(inp, TableCell("2", 1, "Trees"), DEFAULTS) is None


def test_html_grid_over_the_cell_or_column_limit_gives_no_table_fast_and_keeps_the_text() -> None:
    import time

    from genai_skopje.readers.html import extract_html_tables

    # A first row of many <th> over rows of one <td> each: few written cells, a filled grid of rows x columns.
    wide = "<table><tr>" + "<th>H</th>" * 1500 + "</tr>" + "<tr><td>1</td></tr>" * 4000 + "</table>"
    started = time.perf_counter()
    assert extract_html_tables(given(wide, "wide.html"), DEFAULTS) == []
    assert time.perf_counter() - started < 1.0
    assert any("H: 1" in piece.text for piece in pieces(wide, "wide.html"))

    # Three rows of two columns fill six cells, of which four are written: six is the limit, five is one over.
    small = "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td></tr><tr><td>2</td></tr></table>"
    at_limit = extract_html_tables(given(small, "small.html"), settings(max_sheet_cells=6))
    assert [(t.headers, t.rows) for t in at_limit] == [(("A", "B"), (("1", ""), ("2", "")))]
    assert extract_html_tables(given(small, "small.html"), settings(max_sheet_cells=5)) == []

    # Columns: exactly max_sqlite_columns is a table, one more is none.
    assert len(extract_html_tables(given(small, "small.html"), settings(max_sqlite_columns=2))) == 1
    assert extract_html_tables(given(small, "small.html"), settings(max_sqlite_columns=1)) == []
    many = "<table><tr>" + "<th>H</th>" * 2001 + "</tr><tr>" + "<td>1</td>" * 2001 + "</tr></table>"
    assert extract_html_tables(given(many, "many.html"), DEFAULTS) == []


@pytest.mark.parametrize(("header", "expected"), [
    ("Area [m2]", ("Area [m2]", ())),
    ("Area [ha]", ("Area [ha]", ())),
    ("Share [%]", ("Share [%]", ())),
    ("Share (%)", ("Share (%)", ())),
    ("Share %", ("Share %", ())),
    ("Surface m²", ("Surface m²", ())),
    ("Volume m³", ("Volume m³", ())),
    ("Population [2021]", ("Population [2021]", ())),
    ("Population 2021¹", ("Population 2021", ("¹",))),
    ("Trees¹²", ("Trees", ("¹²",))),
    ("Trees ᵃ", ("Trees ᵃ", ())),
    ("Trees¹²³⁴", ("Trees¹²³⁴", ())),
    ("Value*", ("Value", ("*",))),
    ("Value *", ("Value", ("*",))),
    ("Share (%)*", ("Share (%)", ("*",))),
    ("Volume m³†", ("Volume m³", ("†",))),
    ("Count²*", ("Count²", ("*",))),
    ("Rate 5²", ("Rate 5", ("²",))),
    ("*", ("*", ())),
    ("¹", ("¹", ())),
    # Only one digit from 1 to 9 in brackets right after the text is a footnote (decision of 25.11.2026).
    ("Revenue [1]", ("Revenue", ("[1]",))),
    ("Revenue[9]", ("Revenue", ("[9]",))),
    ("Revenue [0]", ("Revenue [0]", ())),
    ("Area [m2] [1]", ("Area [m2]", ("[1]",))),
    ("Value [1]*", ("Value", ("[1]", "*"))),
    # One letter in brackets is a unit and stays in the header (decision of 25.11.2026).
    ("Trees[a]", ("Trees[a]", ())),
    ("Trees [B]", ("Trees [B]", ())),
    ("Length [m]", ("Length [m]", ())),
    ("Mass [t]", ("Mass [t]", ())),
    ("Площина [м]", ("Площина [м]", ())),
    ("Trees [ab]", ("Trees [ab]", ())),
    ("Trees [12]", ("Trees [12]", ())),
    ("[1]", ("[1]", ())),
])
def test_header_footnotes_are_only_marks_and_short_superscripts_and_units_stay(header: str, expected: tuple) -> None:
    from genai_skopje.readers.html import strip_header_footnotes

    assert strip_header_footnotes(header) == expected


def test_html_passages_of_an_unclosed_caption_are_those_before_round_019_and_the_reader_version_is_2() -> None:
    from genai_skopje.readers.html import extract_html_tables

    # Expected values are what ef14f02, before round 019, read from the same pages.
    unclosed = "<html><body><table><caption>Trees<tr><td>Oak</td><td>5</td></tr></table><p>After.</p></body></html>\n"
    before_head = (
        "<html><body><table><caption>Trees\n<thead><tr><th>Kind</th><th>Count</th></tr></thead>"
        "<tr><td>Oak</td><td>5</td></tr></table></body></html>\n"
    )
    closed = "<html><body><table>\n<caption>Annual Spend</caption>\n<tr><td>Parks</td><td>500</td></tr>\n</table></body></html>\n"
    assert [(p.locator, p.text) for p in pieces(unclosed)] == [(Line(1), "Oak | 5\nAfter.")]
    assert [(p.locator, p.text) for p in pieces(before_head)] == [(Line(2), "Kind; Count\nKind: Oak; Count: 5")]
    assert [(p.locator, p.text) for p in pieces(closed)] == [(Lines(2, 3), "Annual Spend\nParks | 500")]
    assert HTML.version == 2

    # The tables, read only when HTML tables are on, still take an unclosed caption for their title.
    [table] = extract_html_tables(given(before_head, "c.html"), DEFAULTS)
    assert (table.title, table.headers, table.rows) == ("Trees", ("Kind", "Count"), (("Oak", "5"),))


def _grid(rows: int, columns: int) -> str:
    return "<table>" + "".join(
        "<tr>" + "".join(f"<td>{r}{c}</td>" for c in range(columns)) + "</tr>" for r in range(rows)
    ) + "</table>"


_NESTED = "<table><tr><td>x" + _grid(2, 2) + "</td><td>y</td></tr><tr><td>p</td><td>q</td></tr></table>"


@pytest.mark.parametrize(("html", "limit", "expected"), [
    # Two tables of 2 x 3 cells each are each exactly at a limit of six.
    (_grid(2, 3) + _grid(2, 3), 6, [(1, 3, 1), (2, 3, 1)]),
    # A small 2 x 2 table stays; the dense 4 x 4 table after it is over ten and only it is left out.
    (_grid(2, 2) + _grid(4, 4), 10, [(1, 2, 1)]),
    # A 2 x 2 table nested in a cell of a 2 x 2 table: each counts its own four cells.
    (_NESTED, 4, [(1, 2, 1), (2, 2, 1)]),
], ids=["two_at_the_limit", "small_and_dense", "nested"])
def test_the_html_cell_limit_holds_per_table_and_drops_only_the_table_over_it(
    html: str, limit: int, expected: list,
) -> None:
    from genai_skopje.readers.html import extract_html_tables

    found = extract_html_tables(given(f"<p>t</p>{html}", "cells.html"), settings(max_sheet_cells=limit))
    assert [(t.index, len(t.headers), len(t.rows)) for t in found] == expected


@pytest.mark.parametrize("changes", [
    {},  # max_sqlite_columns stops it: the third cell would end at column 3000.
    {"max_sqlite_columns": 10**9, "max_sheet_cells": 5000},  # max_sheet_cells stops it: the sixth cell, 6000 cells.
], ids=["columns", "cells"])
def test_a_wide_colspan_row_is_refused_before_it_is_expanded(changes: dict) -> None:
    import time
    import tracemalloc

    from genai_skopje.readers.html import extract_html_tables

    # 8000 cells of colspan 1000 would expand to eight million entries of one row.
    wide = "<p>t</p><table><tr>" + "<td colspan=1000>a</td>" * 8000 + "</tr><tr><td>1</td></tr></table>"
    started = time.perf_counter()
    assert extract_html_tables(given(wide, "wide.html"), settings(**changes)) == []
    assert time.perf_counter() - started < 3.0
    # Memory is measured in a call of its own: tracing slows the parse down.
    tracemalloc.start()
    try:
        assert extract_html_tables(given(wide, "wide.html"), settings(**changes)) == []
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 20_000_000


_ZONES = "<table><tr><th>Zone</th><th>Trees</th></tr><tr><td>North</td><td>10</td></tr></table>"
_OVER_A_SPAN_LIMIT = [
    "<table><tr><td colspan=1001>a</td></tr><tr><td>1</td></tr></table>",
    "<table><tr><td rowspan=1001>a</td></tr><tr><td>1</td></tr></table>",
    "<table><tr><th>A</th><th>B</th></tr><tr><td rowspan=0>x</td><td>1</td></tr>" + "<tr><td>2</td></tr>" * 1100
    + "</table>",
]


@pytest.mark.parametrize("over", _OVER_A_SPAN_LIMIT, ids=["colspan", "rowspan", "rowspan_0"])
def test_a_table_over_a_span_limit_is_left_out_fast_and_the_other_tables_stay(over: str) -> None:
    import time
    import tracemalloc

    from genai_skopje.readers.html import extract_html_tables

    # Before or after the table over the limit, the normal table stays; no error loses it (decision of 25.11.2026).
    for html in (f"<p>t</p>{_ZONES}{over}", f"<p>t</p>{over}{_ZONES}"):
        started = time.perf_counter()
        found = extract_html_tables(given(html, "spans.html"), DEFAULTS)
        assert time.perf_counter() - started < 1.0
        assert [(t.index, t.headers, t.rows) for t in found] == [(1, ("Zone", "Trees"), (("North", "10"),))]
    tracemalloc.start()
    try:
        extract_html_tables(given(f"<p>t</p>{over}{_ZONES}", "spans.html"), DEFAULTS)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 5_000_000


def test_a_nested_table_over_a_span_limit_is_left_out_on_its_own() -> None:
    from genai_skopje.readers.html import extract_html_tables

    inner_over = "<table><tr><td colspan=1001>a</td></tr><tr><td>1</td></tr></table>"
    # The outer table stays when only the table nested in its cell is over the limit.
    outer = f"<p>t</p><table><tr><th>Zone</th><th>Trees</th></tr><tr><td>North{inner_over}</td><td>10</td></tr></table>"
    found = extract_html_tables(given(outer, "nested.html"), DEFAULTS)
    assert [(t.headers, t.rows) for t in found] == [(("Zone", "Trees"), (("North", "10"),))]
    # A table nested after the cell that takes its outer table over the limit stays.
    over_outer = f"<p>t</p><table><tr><td rowspan=1001>a</td><td>{_ZONES}</td></tr><tr><td>1</td></tr></table>"
    found = extract_html_tables(given(over_outer, "nested.html"), DEFAULTS)
    assert [(t.headers, t.rows) for t in found] == [(("Zone", "Trees"), (("North", "10"),))]


def test_guard_a_table_exactly_at_a_span_limit_stays() -> None:
    from genai_skopje.readers.html import extract_html_tables

    for at_limit in (
        "<table><tr><td colspan=1000>a</td></tr><tr><td>1</td></tr></table>",
        "<table><tr><td rowspan=1000>a</td></tr><tr><td>1</td></tr></table>",
        "<table><tr><th>A</th><th>B</th></tr><tr><td rowspan=0>x</td><td>1</td></tr>" + "<tr><td>2</td></tr>" * 999
        + "</table>",
    ):
        found = extract_html_tables(given(f"<p>t</p>{_ZONES}{at_limit}", "spans.html"), DEFAULTS)
        assert [t.index for t in found] == [1, 2]
