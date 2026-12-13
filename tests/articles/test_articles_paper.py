"""Articles: citations, sentences, layout tables, HTML text, errors, limits and the cache, on invented papers."""

import hashlib
import io
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest
from pdffixtures import positioned_pdf, text_pdf
from pypdf import PdfWriter

from genai_skopje.articles import paper as paper_module
from genai_skopje.articles.paper import (Cell, Citation, PaperError, PaperLimits, citations, cites, open_paper,
                                         parse_cell, read_front)
from genai_skopje.dataset import Source

HEADER = "Invented Journal of Harbour Tests"


def line(*cells: tuple[int, str]) -> list[tuple[int, str]]:
    return list(cells)


def layout_pdf(pages: list[list[list[tuple[int, str]] | None]]) -> bytes:
    """Pages of lines; a line is a list of (x, text) cells printed on one baseline; None leaves a blank line."""
    out = []
    for number, lines in enumerate(pages, start=1):
        items, y = [(40.0, 780.0, HEADER)], 750.0
        for cells in lines:
            for x, text in cells or []:
                items.append((float(x), y, text))
            y -= 14
        items.append((40.0, 30.0, f"Published 1{number} Jan 2030    {number} / {len(pages)}"))
        out.append(items)
    return positioned_pdf(out)


def make_source(root: Path, name: str, data: bytes, **changes) -> Source:
    folder = root / "sources"
    folder.mkdir(exist_ok=True)
    (folder / name).write_bytes(data)
    source = Source("SRC_x", f"sources/{name}", "Test", name, "Pub", "CC BY 4.0", len(data),
                    hashlib.sha256(data).hexdigest())
    return replace(source, **changes)


def prose(*texts: str) -> list[list[tuple[int, str]]]:
    return [line((40, text)) for text in texts]


def parse(root: Path, name: str, pages: list, limits: PaperLimits | None = None):
    return open_paper(make_source(root, name, layout_pdf(pages)), root, limits or PaperLimits(), None)


# A paper of four pages: prose with a table that continues on page 2, a table with group headings, a table of words.
INDEXED_HEAD = line((40, "Ward"), (200, "Visits 2045"), (320, "Share"))
PAGES = [
    [*prose("Methods", "The Redfield survey was run by Dr. Moreau et al. (Fig. 4) and gave 12.5 cases (p < 0.05).",
            "Visitors were counted at the entrance of every ward and the popula-",
            "tion of each ward was taken from the register [3]. Table 2 shows nothing of interest here and",
            "the text goes on in plain words without any columns at all, so this is no table caption."),
     None,
     line((40, "Table 1. Visits per ward and year of the survey.")),
     INDEXED_HEAD,
     line((200, "count")),
     line((40, "1 Redfield"), (200, "27.5[20.1-"), (320, "12.5")),
     line((205, "30.9]")),
     line((40, "2 Stone Hill"), (200, "1,234"), (320, "-3.5%")),
     line((40, "3 Broad Meadow"), (200, "8.0 (6.6, 9.4)"), (320, "4.0")),
     line((48, "Pier"))],
    [line((40, "Table 1. (Continued)")),
     INDEXED_HEAD,
     line((40, "4 Quay"), (200, "30.1[28.2-"), (320, "7")),
     line((205, "31.9]")),
     line((40, "5 Old Mill"), (200, "n/a"), (320, "2.5")),
     line((40, "7 Hightown"), (200, "16.1[14.9–"), (320, "3.9")),
     line((205, "17.3]")),
     line((40, "Values are means over three seasons.")),
     line((40, "Data were checked twice.")),
     line((40, "https://example.org/invented.t001")),
     line((40, "After the table the text goes on and Quay is mentioned again in a long sentence of prose."))],
    [line((40, "Table 3. Households by group (n = 144).")),
     line((40, "Characteristics"), (260, "Count n (%)")),
     line((40, "Housing type")),
     line((40, "Flat"), (260, "40 (44.4)")),
     line((40, "House"), (260, "50 (55.6)")),
     line((40, "Tenure")),
     line((40, "Owner"), (260, "48 (33.3)")),
     line((40, "Renter"), (260, "96 (66.7)")),
     line((40, "Adjusted for age and income.")),
     line((40, "https://example.org/invented.t003"))],
    [line((40, "Table 4. Codes used for sites.")),
     line((40, "Code"), (120, "Site type"), (260, "Notes")),
     line((40, "S.1"), (120, "Market"), (260, "Open on weekdays and")),
     line((260, "on holidays")),
     line((40, "S.2"), (120, "Pier"), (260, "Open all day")),
     line((40, "S.3"), (120, "Quay"), (260, "Closed in winter")),
     line((40, "https://example.org/invented.t004"))],
]


@pytest.fixture(scope="module")
def parsed(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper")
    return parse(root, "inv.pdf", PAGES)


def test_citation_forms():
    text = ("As shown by Moreau et al. (2044) and Moreau et al., 2043, also Duval and Pires (2045), Halden (2042), "
            "(Åberg-Støle et al., 2046) and O'Hare et al., 2041; again Moreau et al. (2044).")
    assert citations(text) == [Citation("Moreau", "2044"), Citation("Moreau", "2043"), Citation("Duval", "2045"),
                               Citation("Åberg-Støle", "2046"), Citation("O'Hare", "2041")]
    assert citations("no years here, Smith said in 1850 (old)") == []
    assert citations("Duval & Pires, 2011a") == [Citation("Duval", "2011")]
    # the year follows "(" or ",": no other form is a citation
    assert citations("Duval & Pires 2011") == []
    assert citations("Rome and Milan 2044 were compared") == []
    assert citations("Name et al 2043 and Name et al (2043)") == [Citation("Name", "2043")]


def test_a_name_and_a_year_alone_is_no_citation():
    # a place and a year, a company and a year: no author form
    assert citations("The city Zorvia (2024) was surveyed.") == []
    assert citations("Zorvia, 2024 and Halden (2042), (Zorvia 2024)") == []
    assert citations("Report for Zorvia in 2024") == []


def test_cites():
    front = "Redfield wards and Zoë Halden-Åberg, published 2044 in the journal."
    assert cites(front, Citation("Halden-Åberg", "2044"))
    assert cites(front, Citation("HALDEN-ABERG", "2044"))
    assert cites(front, Citation("Zoe", "2044"))
    assert not cites(front, Citation("Halden-Åberg", "2043"))
    assert not cites(front, Citation("Halden", "2044"))
    assert not cites(front, Citation("Marsh", "2044"))
    assert not cites("year 20440 and Marsh", Citation("Marsh", "2044"))


def test_parse_cell_forms():
    assert parse_cell("27.5[20.1–30.9]") == Cell("27.5[20.1–30.9]", 27.5, 20.1, 30.9)
    assert parse_cell("3.22 (1.07, 6.48)") == Cell("3.22 (1.07, 6.48)", 3.22, 1.07, 6.48)
    assert parse_cell("0.65 (0.39 to 0.96)").high == 0.96
    assert parse_cell("−22.5 [−25.3, −19.6]") == Cell("−22.5 [−25.3, −19.6]", -22.5, -25.3, -19.6)
    assert parse_cell("1,234.5") == Cell("1,234.5", 1234.5, None, None)
    assert parse_cell("-3.5%") == Cell("-3.5%", -3.5, None, None)
    assert parse_cell("187 (31.0)") == Cell("187 (31.0)", 187.0, None, None)
    assert parse_cell("12.1 ± 0.4") == Cell("12.1 ± 0.4", 12.1, None, None)
    assert parse_cell("12.3") == Cell("12.3", 12.3, None, None)
    assert parse_cell(" n/a ") == Cell("n/a", None, None, None)
    assert parse_cell("27.5[20.1–") == Cell("27.5[20.1–", None, None, None)


def test_pages_and_front(parsed):
    assert [p.number for p in parsed.pages] == [1, 2, 3, 4]
    assert parsed.front == parsed.pages[0].text
    assert parsed.front.startswith(HEADER)
    assert "Redfield survey" in parsed.pages[0].text
    assert "Redfield" in parsed.pages[0].layout


def test_sentences(parsed):
    texts = [s.text for s in parsed.sentences]
    assert "The Redfield survey was run by Dr. Moreau et al. (Fig. 4) and gave 12.5 cases (p < 0.05)." in texts
    assert ("Visitors were counted at the entrance of every ward and the population of each ward was taken from "
            "the register [3].") in texts
    by_text = {s.text: s.page for s in parsed.sentences}
    assert by_text["Methods"] == 1
    assert by_text["After the table the text goes on and Quay is mentioned again in a long sentence of prose."] == 2
    # Running headers and footers, page numbers, table cells and the link under a table are not sentences.
    joined = " ".join(texts)
    for gone in (HEADER, "Published", "example.org", "Redfield 27.5", "Stone Hill", "Renter", "Open all day"):
        assert gone not in joined


def test_numeric_table_with_ranges_and_wraps(parsed):
    table = parsed.tables[0]
    assert (table.number, table.page, table.caption) == (1, 1, "Visits per ward and year of the survey.")
    assert table.columns == ("Visits 2045 count", "Share")
    assert table.label_header == "Ward"
    assert [(r.index, r.label) for r in table.rows] == [
        ("1", "Redfield"), ("2", "Stone Hill"), ("3", "Broad Meadow Pier"), ("4", "Quay"), ("5", "Old Mill"),
        ("7", "Hightown")]
    first = table.rows[0]
    assert first.cells == (Cell("27.5[20.1-30.9]", 27.5, 20.1, 30.9), Cell("12.5", 12.5, None, None))
    assert table.rows[1].cells == (Cell("1,234", 1234.0, None, None), Cell("-3.5%", -3.5, None, None))
    assert table.rows[2].cells[0] == Cell("8.0 (6.6, 9.4)", 8.0, 6.6, 9.4)
    assert table.rows[3].cells == (Cell("30.1[28.2-31.9]", 30.1, 28.2, 31.9), Cell("7", 7.0, None, None))
    assert table.rows[4].cells[0] == Cell("n/a", None, None, None)
    assert table.rows[5].cells[0] == Cell("16.1[14.9–17.3]", 16.1, 14.9, 17.3)
    assert table.notes == "Values are means over three seasons. Data were checked twice."


def test_table_with_group_headings(parsed):
    table = parsed.tables[1]
    assert (table.number, table.page) == (3, 3)
    assert table.columns == ("Count n (%)",)
    assert table.label_header == "Characteristics"
    assert [(r.label, [c.text for c in r.cells]) for r in table.rows] == [
        ("Housing type", [""]), ("Flat", ["40 (44.4)"]), ("House", ["50 (55.6)"]), ("Tenure", [""]),
        ("Owner", ["48 (33.3)"]), ("Renter", ["96 (66.7)"])]
    assert table.rows[1].cells[0].value == 40.0
    assert table.rows[1].index is None
    assert table.notes == "Adjusted for age and income."


def test_table_of_words(parsed):
    table = parsed.tables[2]
    assert (table.number, table.label_header, table.columns) == (4, "Code", ("Site type", "Notes"))
    assert [(r.label, [c.text for c in r.cells]) for r in table.rows] == [
        ("S.1", ["Market", "Open on weekdays and on holidays"]), ("S.2", ["Pier", "Open all day"]),
        ("S.3", ["Quay", "Closed in winter"])]
    assert table.rows[0].cells[0].value is None
    assert table.notes == ""
    assert len(parsed.tables) == 3


def test_group_column_is_carried_down(tmp_path):
    pages = [[line((40, "Table 1. Totals by region and town.")),
              line((40, "Region"), (140, "No."), (220, "Town"), (330, "Total")),
              line((40, "North"), (140, "1"), (220, "Aldwick"), (330, "10.5")),
              line((140, "2"), (220, "Bexley"), (330, "11.5")),
              line((140, "3"), (220, "Corby"), (330, "12.5")),
              line((40, "South"), (140, "4"), (220, "Dunmere"), (330, "13.5")),
              line((140, "5"), (220, "Eastby"), (330, "14.5"))]]
    table = parse(tmp_path, "g.pdf", pages).tables[0]
    assert [(r.group, r.index, r.label) for r in table.rows] == [
        ("North", "1", "Aldwick"), ("North", "2", "Bexley"), ("North", "3", "Corby"), ("South", "4", "Dunmere"),
        ("South", "5", "Eastby")]
    assert table.columns == ("Total",)


def test_total_row_without_a_number_packs_its_values(tmp_path):
    pages = [[line((40, "Table 1. Shares of transport by town.")),
              line((40, "No."), (100, "Town"), (200, "Walk"), (280, "Raft"), (360, "Car")),
              line((40, "Overall"), (200, "40"), (280, "20"), (360, "10")),
              line((40, "1"), (100, "Aldwick"), (200, "41.5"), (280, "21.5"), (360, "11.5")),
              line((40, "2"), (100, "Bexley"), (200, "42.5"), (280, "22.5"), (360, "12.5")),
              line((40, "3"), (100, "Corby"), (200, "43.5"), (280, "23.5"), (360, "13.5"))]]
    table = parse(tmp_path, "t.pdf", pages).tables[0]
    assert [(r.index, r.label) for r in table.rows] == [(None, "Overall"), ("1", "Aldwick"), ("2", "Bexley"),
                                                         ("3", "Corby")]
    assert [c.text for c in table.rows[0].cells] == ["40", "20", "10"]


def test_names_with_number_prefix_in_one_cell(tmp_path):
    pages = [[line((40, "Table 1. Counts by site.")),
              line((40, "Site"), (200, "Count"), (300, "Share")),
              line((40, "4 Riverside"), (200, "5"), (300, "1.5")),
              line((40, "5 Oak Hall"), (200, "6"), (300, "2.5")),
              line((40, "6 Ferry"), (200, "7"), (300, "3.5"))]]
    table = parse(tmp_path, "n.pdf", pages).tables[0]
    assert [(r.index, r.label) for r in table.rows] == [("4", "Riverside"), ("5", "Oak Hall"), ("6", "Ferry")]


def test_captions_over_lines_and_two_tables_on_a_page(tmp_path):
    head = line((40, "Name"), (200, "Value"), (300, "Rate"))

    def body(a: str) -> list:
        return [line((40, f"{a}1"), (200, "1"), (300, "2")), line((40, f"{a}2"), (200, "3"), (300, "4")),
                line((40, f"{a}3"), (200, "5"), (300, "6"))]
    pages = [[line((40, "Table 1. A caption that goes on"), ), line((40, "over two lines of the page.")), head,
              *body("Alpha"), line((40, "Table 2. Second table of the page.")), head, *body("Beta")],
             [line((40, "Table 5. A caption with no stop")), head, *body("Gamma")]]
    tables = parse(tmp_path, "c.pdf", pages).tables
    assert [(t.number, t.caption, [r.label for r in t.rows]) for t in tables] == [
        (1, "A caption that goes on over two lines of the page.", ["Alpha1", "Alpha2", "Alpha3"]),
        (2, "Second table of the page.", ["Beta1", "Beta2", "Beta3"]),
        (5, "A caption with no stop", ["Gamma1", "Gamma2", "Gamma3"])]


def test_caption_without_table_is_not_a_table(tmp_path):
    pages = [[line((40, "Table 1. A caption on its own.")), *prose("Then only prose follows, in sentences."),
              line((40, "Table 2. A caption that never stops and goes on")), *prose("and on", "and on", "and on",
                                                                                    "and on", "and on")]]
    paper = parse(tmp_path, "p.pdf", pages)
    assert paper.tables == ()
    assert "Then only prose follows, in sentences." in [s.text for s in paper.sentences]


def test_table_without_values_is_dropped(tmp_path):
    pages = [[line((40, "Table 1. Empty one.")), line((40, "Head"), (200, "Other")),
              line((40, "a"), (200, "b")), line((40, "c"), (200, "d")), line((40, "e"), (200, "f"))]]
    table = parse(tmp_path, "w.pdf", pages).tables[0]
    assert [(r.label, [c.text for c in r.cells]) for r in table.rows] == [("a", ["b"]), ("c", ["d"]), ("e", ["f"])]


def test_html_paper(tmp_path):
    html = ("<html><head><title>Ignore</title><meta name='citation_title' content='Piers of Redfield'>"
            "<meta name='citation_author' content='Moreau, Jean'><meta name='citation_date' content='2044/05/01'>"
            "<meta name='robots' content='x'><meta name='citation_doi'>"
            "<script>var hidden = 1.5. Hidden;</script><style>p {}</style></head><body><nav>Menu entry.</nav>"
            "<main><h1>Piers of Redfield</h1><p>The first pier opened in 1999. It was small, e.g. a lawn. "
            "See Fig. 3 for a map.</p><p>No stop at the end</p><table><tr><td>Cell A</td><td>Cell B</td></tr>"
            "</table><aside>Related links.</aside></main><footer>Contact us.</footer></body></html>").encode()
    source = make_source(tmp_path, "inv.html", html)
    paper = open_paper(source, tmp_path, PaperLimits(front_chars=40), None)
    assert [(s.text, s.page) for s in paper.sentences] == [
        ("Piers of Redfield", 0), ("The first pier opened in 1999.", 0),
        ("It was small, e.g. a lawn.", 0), ("See Fig. 3 for a map.", 0), ("No stop at the end", 0),
        ("Cell A", 0), ("Cell B", 0)]
    assert paper.pages == () and paper.tables == ()
    assert paper.front == "Piers of Redfield\nMoreau, Jean\n2044/05/01\nPiers of Redfield The first pier opened "
    assert read_front(source, tmp_path, PaperLimits(front_chars=40)) == paper.front


def test_html_without_main_uses_the_body(tmp_path):
    source = make_source(tmp_path, "b.htm", b"<body><p>Hello there. Bye now.</p></body>")
    assert [s.text for s in open_paper(source, tmp_path, PaperLimits(), None).sentences] == [
        "Hello there.", "Bye now."]


def test_read_front_of_a_pdf(tmp_path, parsed):
    source = make_source(tmp_path, "f.pdf", layout_pdf(PAGES))
    assert read_front(source, tmp_path, PaperLimits()) == parsed.pages[0].text


# ------------------------------------------------------------------------------------------------ errors

def test_missing_file_and_wrong_sha_and_wrong_kind(tmp_path):
    source = make_source(tmp_path, "a.pdf", text_pdf([["Some text here."]]))
    with pytest.raises(PaperError) as missing:
        read_front(replace(source, file="sources/none.pdf"), tmp_path, PaperLimits())
    assert missing.value.code == "missing"
    with pytest.raises(PaperError) as wrong:
        open_paper(replace(source, sha256="0" * 64), tmp_path, PaperLimits(), None)
    assert wrong.value.code == "sha_mismatch"
    with pytest.raises(PaperError) as kind:
        open_paper(make_source(tmp_path, "a.txt", b"plain"), tmp_path, PaperLimits(), None)
    assert kind.value.code == "unsupported"


def test_unreadable_pdf_and_empty_pdf_and_empty_html(tmp_path):
    for call in (lambda s: open_paper(s, tmp_path, PaperLimits(), None), lambda s: read_front(s, tmp_path,
                                                                                               PaperLimits())):
        with pytest.raises(PaperError) as bad:
            call(make_source(tmp_path, "bad.pdf", b"this is not a pdf at all"))
        assert bad.value.code == "unreadable"
        with pytest.raises(PaperError) as empty:
            call(make_source(tmp_path, "empty.pdf", text_pdf([[]])))
        assert empty.value.code == "empty"
    with pytest.raises(PaperError) as html:
        open_paper(make_source(tmp_path, "e.html", b"<html><script>x</script></html>"), tmp_path, PaperLimits(), None)
    assert html.value.code == "empty"


def test_pdf_without_pages_and_encrypted_pdf(tmp_path):
    buffer = io.BytesIO()
    PdfWriter().write(buffer)
    with pytest.raises(PaperError) as none:
        open_paper(make_source(tmp_path, "np.pdf", buffer.getvalue()), tmp_path, PaperLimits(), None)
    assert none.value.code == "empty"
    secret = PdfWriter()
    secret.add_blank_page(100, 100)
    secret.encrypt("pw", algorithm="RC4-128")
    out = io.BytesIO()
    secret.write(out)
    with pytest.raises(PaperError) as locked:
        open_paper(make_source(tmp_path, "locked.pdf", out.getvalue()), tmp_path, PaperLimits(), None)
    assert locked.value.code == "encrypted"


def test_unreadable_file_errors(tmp_path, monkeypatch):
    source = make_source(tmp_path, "a.html", b"<p>Some words.</p>")

    def refuse(*args):
        raise OSError("no")
    with monkeypatch.context() as patch:
        patch.setattr(paper_module, "file_sha256", refuse)
        with pytest.raises(PaperError) as hashing:
            open_paper(source, tmp_path, PaperLimits(), None)
    assert hashing.value.code == "unreadable"
    monkeypatch.setattr(Path, "read_bytes", refuse)
    with pytest.raises(PaperError) as reading:
        open_paper(source, tmp_path, PaperLimits(), None)
    assert reading.value.code == "unreadable"


# ------------------------------------------------------------------------------------------------ limits

def test_byte_limit_boundary(tmp_path):
    data = text_pdf([["Some text here."]])
    source = make_source(tmp_path, "s.pdf", data)
    assert read_front(source, tmp_path, PaperLimits(max_bytes=len(data))).startswith("Some text")
    with pytest.raises(PaperError) as over:
        read_front(source, tmp_path, PaperLimits(max_bytes=len(data) - 1))
    assert over.value.code == "too_large"


def test_page_limit_boundary(tmp_path):
    source = make_source(tmp_path, "s.pdf", text_pdf([["One."], ["Two."], ["Three."]]))
    assert len(open_paper(source, tmp_path, PaperLimits(max_pages=3), None).pages) == 3
    for call in (lambda: open_paper(source, tmp_path, PaperLimits(max_pages=2), None),
                 lambda: read_front(source, tmp_path, PaperLimits(max_pages=2))):
        with pytest.raises(PaperError) as over:
            call()
        assert over.value.code == "too_large"


def test_text_limit_boundary(tmp_path):
    source = make_source(tmp_path, "s.pdf", text_pdf([["First page words."], ["Second page words."]]))
    size = sum(len(p.text) for p in open_paper(source, tmp_path, PaperLimits(), None).pages)
    assert size > 20
    assert len(open_paper(source, tmp_path, PaperLimits(max_text_chars=size), None).pages) == 2
    with pytest.raises(PaperError) as over:
        open_paper(source, tmp_path, PaperLimits(max_text_chars=size - 1), None)
    assert over.value.code == "too_large"
    html = make_source(tmp_path, "s.html", b"<p>Twelve chars</p>")
    assert open_paper(html, tmp_path, PaperLimits(max_text_chars=12), None).sentences[0].text == "Twelve chars"
    with pytest.raises(PaperError) as html_over:
        open_paper(html, tmp_path, PaperLimits(max_text_chars=11), None)
    assert html_over.value.code == "too_large"


def test_table_column_limit_boundary(tmp_path):
    source = make_source(tmp_path, "s.pdf", layout_pdf(PAGES[:2]))
    assert len(open_paper(source, tmp_path, PaperLimits(max_table_columns=3), None).tables) == 1
    assert open_paper(source, tmp_path, PaperLimits(max_table_columns=2), None).tables == ()


# ------------------------------------------------------------------------------------------------ cache

def test_cache_is_written_and_reused(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    source = make_source(tmp_path, "s.pdf", layout_pdf(PAGES))
    first = open_paper(source, tmp_path, PaperLimits(), cache)
    stored = paper_module._cache_path(cache, source.sha256, PaperLimits())
    assert stored.parent == cache / "articles" and stored.name.startswith(source.sha256 + "-")
    assert json.loads(stored.read_text(encoding="utf-8"))["version"] == 3
    assert list((cache / "articles").glob("*.tmp")) == []

    def refuse(*args):
        raise AssertionError("parsed again")
    monkeypatch.setattr(paper_module, "_pdf_pages", refuse)
    assert open_paper(source, tmp_path, PaperLimits(), cache) == first


def test_corrupt_cache_is_ignored_and_rewritten(tmp_path):
    cache = tmp_path / "cache"
    source = make_source(tmp_path, "s.html", b"<p>One sentence here.</p>")
    stored = paper_module._cache_path(cache, source.sha256, PaperLimits())
    stored.parent.mkdir(parents=True)
    for bad in ("{not json", "[]", "{}", json.dumps({"version": 99}),
                json.dumps({"version": 1, "pages": [{"x": 1}], "sentences": [], "tables": [], "front": ""})):
        stored.write_text(bad, encoding="utf-8")
        paper = open_paper(source, tmp_path, PaperLimits(), cache)
        assert [s.text for s in paper.sentences] == ["One sentence here."]
        assert json.loads(stored.read_text(encoding="utf-8"))["sentences"] == [
            {"text": "One sentence here.", "page": 0}]


def test_cache_failures_are_no_error(tmp_path, monkeypatch):
    source = make_source(tmp_path, "s.html", b"<p>One sentence here.</p>")
    blocked = tmp_path / "blocked"
    blocked.write_text("a file, not a folder", encoding="utf-8")
    assert open_paper(source, tmp_path, PaperLimits(), blocked).sentences[0].page == 0
    cache = tmp_path / "cache"

    def refuse(*args):
        raise OSError("no")
    monkeypatch.setattr(os, "replace", refuse)
    assert open_paper(source, tmp_path, PaperLimits(), cache).sentences[0].page == 0
    assert list((cache / "articles").glob("*")) == []


def test_a_hash_that_is_no_digest_names_no_cache_file(tmp_path):
    cache = tmp_path / "cache"
    source = make_source(tmp_path, "o.html", b"<p>Other text here.</p>")
    odd = replace(source, sha256="x")
    with pytest.raises(PaperError):
        open_paper(odd, tmp_path, PaperLimits(), cache)
    assert paper_module._cache_path(cache, "x") is None
    assert paper_module._cache_path(None, source.sha256) is None


def test_cells_split_in_odd_ways(tmp_path):
    pages = [[line((40, "Table 1. Counts under limits.")),
              line((40, "Group"), (200, "Total"), (300, "Part A"), (380, "Part B")),
              line((40, "Small (>"), (95, "5)"), (200, "7"), (300, "1.5 2.5")),
              line((40, "Under"), (85, "12"), (200, "8"), (300, "3.5"), (380, "4.5")),
              line((40, "Other"), (200, "9"), (300, "5.5"), (380, "6.5"))]]
    table = parse(tmp_path, "o.pdf", pages).tables[0]
    assert [(r.label, [c.text for c in r.cells]) for r in table.rows] == [
        ("Small (> 5)", ["7", "1.5", "2.5"]), ("Under 12", ["8", "3.5", "4.5"]), ("Other", ["9", "5.5", "6.5"])]


def test_range_closers_that_do_not_match_the_open_cells(tmp_path):
    pages = [[line((40, "Table 1. Two ranges and one closer.")),
              line((40, "Site"), (200, "First"), (300, "Second")),
              line((40, "Aldwick"), (200, "1.0[0.5-"), (300, "2.0[1.5-")),
              line((40, "Hill"), (305, "2.5]")),
              line((40, "Bexley"), (200, "3.0"), (300, "4.0")),
              line((40, "Corby"), (200, "5.0"), (300, "6.0"))]]
    table = parse(tmp_path, "r.pdf", pages).tables[0]
    assert table.rows[0].label == "Aldwick Hill"
    assert [c.text for c in table.rows[0].cells] == ["1.0[0.5-", "2.0[1.5-2.5]"]
    assert [c.value for c in table.rows[0].cells] == [None, 2.0]
    assert table.rows[0].cells[1].low == 1.5


def test_header_of_three_lines(tmp_path):
    pages = [[line((40, "Table 1. Heads over lines.")),
              line((40, "Name"), (200, "Mean"), (300, "Spread")),
              line((205, "of the")), line((205, "whole")),
              line((40, "Aldwick"), (200, "1.0"), (300, "2.0")),
              line((40, "Bexley"), (200, "3.0"), (300, "4.0")),
              line((40, "Corby"), (200, "5.0"), (300, "6.0"))]]
    table = parse(tmp_path, "h.pdf", pages).tables[0]
    assert table.columns == ("Mean of the whole", "Spread")
    assert [r.label for r in table.rows] == ["Aldwick", "Bexley", "Corby"]


def test_total_row_with_the_wrong_number_of_values_stays_in_place(tmp_path):
    pages = [[line((40, "Table 1. Shares by town.")),
              line((40, "No."), (100, "Town"), (200, "Walk"), (280, "Raft"), (360, "Car")),
              line((40, "Overall"), (200, "40"), (280, "20")),
              line((40, "1"), (100, "Aldwick"), (200, "41.5"), (280, "21.5"), (360, "11.5")),
              line((40, "2"), (100, "Bexley"), (200, "42.5"), (280, "22.5"), (360, "12.5")),
              line((40, "3"), (100, "Corby"), (200, "43.5"), (280, "23.5"), (360, "13.5"))]]
    table = parse(tmp_path, "w.pdf", pages).tables[0]
    assert table.rows[0].label == "Overall"
    assert [c.text for c in table.rows[0].cells] == ["40", "20", ""]


def test_link_right_after_a_caption_ends_the_table_early(tmp_path):
    pages = [[line((40, "Table 1. A caption with its link at once.")), line((40, "https://example.org/x.t001")),
              line((40, "Head"), (200, "Other")), line((40, "a"), (200, "1")), line((40, "b"), (200, "2")),
              line((40, "c"), (200, "3"))]]
    assert parse(tmp_path, "l.pdf", pages).tables == ()


def test_table_without_a_header_line(tmp_path):
    pages = [[line((40, "Table 1. Answers of the survey.")),
              line((40, "Question one (n = 50)")),
              line((40, "Yes"), (300, "22 (44.0)")), line((40, "No"), (300, "28 (56.0)")),
              line((40, "Question two (n = 50)")),
              line((40, "Yes"), (300, "10 (20.0)")), line((40, "No"), (300, "40 (80.0)"))]]
    table = parse(tmp_path, "nh.pdf", pages).tables[0]
    assert table.columns == ("",) and table.label_header == ""
    assert [(r.label, [c.text for c in r.cells]) for r in table.rows] == [
        ("Question one (n = 50)", [""]), ("Yes", ["22 (44.0)"]), ("No", ["28 (56.0)"]),
        ("Question two (n = 50)", [""]), ("Yes", ["10 (20.0)"]), ("No", ["40 (80.0)"])]


def test_the_cache_key_holds_the_settings_that_change_the_parse(tmp_path):
    cache = tmp_path / "cache"
    source = make_source(tmp_path, "s.html", b"<p>One sentence is here to read. Another one follows it.</p>"
                                              b"<h2>Notes</h2><p>A last sentence stands after the notes.</p>")
    plain = open_paper(source, tmp_path, PaperLimits(), cache)
    cut = open_paper(source, tmp_path, PaperLimits(end_headings=("notes",)), cache)
    assert len(plain.sentences) == 4 and len(cut.sentences) == 2
    names = sorted(path.name for path in (cache / "articles").glob("*.json"))
    assert len(names) == 2 and all(name.startswith(source.sha256 + "-") for name in names)
    # the same limits give the same file, other limits another
    assert paper_module._cache_path(cache, source.sha256, PaperLimits()) == paper_module._cache_path(
        cache, source.sha256, PaperLimits())
    assert paper_module._cache_path(cache, source.sha256, PaperLimits(max_pages=7)) not in (
        paper_module._cache_path(cache, source.sha256, PaperLimits()),)
    assert open_paper(source, tmp_path, PaperLimits(end_headings=("notes",)), cache) == cut


def test_cites_looks_for_the_surname_in_the_author_block():
    front = "Title of the work\nAda Brant, una lowe\nAbstract\nWe thank Corvin for the data, 2044. Published 2044."
    assert cites(front, Citation("Brant", "2044"))
    assert not cites(front, Citation("Corvin", "2044"))        # after the Abstract heading
    # no heading: the first author_chars characters
    plain = "Ada Brant, Una Lowe. " + "x" * 30 + " Corvin 2044"
    assert cites(plain, Citation("Corvin", "2044"), 60)
    assert not cites(plain, Citation("Corvin", "2044"), 40)
    assert cites(plain, Citation("Corvin", "2044"), len("Ada Brant, Una Lowe. " + "x" * 30 + " Corvin"))
    assert not cites(plain, Citation("Corvin", "2044"), len("Ada Brant, Una Lowe. " + "x" * 30 + " Corvi"))
    # an author identifier glued to the name does not hide it
    assert cites("Title\nUna LoweID 1, Ada Brant\nAbstract 2044", Citation("Lowe", "2044"))
    assert not cites("Title\nUna LoweIDs 1\nAbstract 2044", Citation("Lowe", "2044"))
    # a heading at the very start leaves the first characters
    assert cites("Abstract Ada Brant 2044", Citation("Brant", "2044"))
