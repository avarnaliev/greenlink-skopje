import pytest

from genai_skopje.locators import (Cell, Column, Description, Entity, Feature, Header, Key, Line, Lines, LocatorError,
                                   Member, Note, Page, PageLine, PageLines, Pointer, Row, Section, SheetRow, TableHeader,
                                   TableRow, can_format, format_locator, parse_locator)

# The forms the dev set already writes stay byte for byte the same (package B1a plan, 15.11.2026).
EXISTING = [
    (Cell("Data", "C2"), "sheet Data, cell C2"),
    (Cell("Table 1a", "AB12"), "sheet Table 1a, cell AB12"),
    (SheetRow("BUS", 3), "BUS row 3"),
    (Note("Notes", 2), "Notes, note 2"),
    (Column("made_date"), "made_date column"),
    (Column("properties.reference"), "properties.reference column"),
    (Column("*.reference"), "*.reference column"),
    (Key("reference", "TPO1"), "reference=TPO1"),
    (Key("properties.reference", "1/A1"), "properties.reference=1/A1"),
    (Key("reference", "Plot row 3"), "reference=Plot row 3"),
]


@pytest.mark.parametrize("locator, text", EXISTING, ids=[t for _, t in EXISTING])
def test_an_existing_form_round_trips(locator: object, text: str) -> None:
    assert format_locator(locator) == text
    assert parse_locator(text) == locator


@pytest.mark.parametrize("text", ["chapter 3", "", "sheet Data, cell 3C", "BUS row x"])
def test_an_unknown_form_is_a_locator_error(text: str) -> None:
    with pytest.raises(LocatorError, match="unknown locator form"):
        parse_locator(text)


# The forms of package B1a. Ordinals start at 1; a JSON Pointer counts from 0, as RFC 6901 says (15.11.2026).
NEW = [
    (Line(3), "line 3"),
    (Lines(2, 15), "lines 2-15"),
    (Section("Trees and hedges", 4, 9), 'section "Trees and hedges" (lines 4-9)'),
    (Header(), "header"),
    (Row(3), "row 3"),
    (Feature(12), "feature 12"),
    (Pointer(("records", "3", "name")), "/records/3/name"),
    (Pointer(("a/b", "m~n")), "/a~1b/m~0n"),
    (Pointer(("",)), "/"),
    (Pointer(()), "top level"),
    (TableHeader("stops"), "table stops header"),
    (TableHeader("street trees"), "table street trees header"),
    (TableRow("stops", 3), "table stops, row 3"),
    (Entity(42), "entity #42"),
    (Member("stops.txt", Row(4)), 'member "stops.txt", row 4'),
    (Member("nested/guide.md", Section("Trees", 1, 5)), 'member "nested/guide.md", section "Trees" (lines 1-5)'),
    (Member("a/b.json", Key("id", "7=8")), 'member "a/b.json", id=7=8'),
]


@pytest.mark.parametrize("locator, text", NEW, ids=[t for _, t in NEW])
def test_a_new_form_round_trips(locator: object, text: str) -> None:
    assert format_locator(locator) == text
    assert parse_locator(text) == locator


def test_a_range_may_be_written_with_an_en_dash_but_is_written_with_a_hyphen() -> None:
    assert parse_locator("lines 2–15") == Lines(2, 15)
    assert parse_locator('section "Trees" (lines 4–9)') == Section("Trees", 4, 9)
    assert format_locator(parse_locator("lines 2–15")) == "lines 2-15"


def test_row_without_a_sheet_is_a_data_row_and_with_one_a_sheet_row() -> None:
    assert parse_locator("row 3") == Row(3)
    assert parse_locator("BUS row 3") == SheetRow("BUS", 3)


@pytest.mark.parametrize("text", ["lines 9-5", "line 0", "lines 0-2", "row 0", "feature 0", "table stops, row 0",
                                  "entity #0", 'member "a.txt", row 0', 'member " a.txt", line 1',
                                  'member "a.txt", member "b.txt", line 1', 'section "T" (lines 9-5)', "/a~2b", "/a~"])
def test_an_impossible_place_is_a_locator_error(text: str) -> None:
    with pytest.raises(LocatorError):
        parse_locator(text)


@pytest.mark.parametrize("locator", [
    Section('say "yes"', 1, 2), Key("reference", "a|b"), Key("reference", "a\nb"), Column("x\ry"),
    Key("/id", "3"), Key("reference", "TPO1 "), Line(0), Lines(5, 2), Cell("Data", "c2"), "line 3",
    TableHeader(""), TableHeader(" a"), TableHeader("a,b"), TableHeader("a=b"), TableHeader("a|b"),
    TableRow("stops", 0), TableRow("a,b", 1), TableRow("a=b", 1), TableRow(" a", 1),
    Entity(0), Member("", Line(1)), Member(" a.txt", Line(1)), Member('a"b', Line(1)),
    Member("a|b", Line(1)), Member("a.txt", Line(0)), Member("a.txt", Member("b.txt", Line(1))),
], ids=["quote-in-title", "pipe", "newline", "carriage-return", "field-like-a-pointer", "trailing-space", "line-0",
        "backwards", "lower-case-cell", "not-a-locator", "empty-table", "spaced-table-header", "comma-table-header",
        "eq-table-header", "pipe-table-header", "table-row-0", "comma-table-row", "eq-table-row", "spaced-table-row",
        "entity-0", "empty-member", "spaced-member", "quoted-member", "pipe-member", "member-line-0", "nested-member"])
def test_a_locator_that_would_not_read_back_is_refused(locator: object) -> None:
    # The readers then fall back to lines or row N, so evidence_line never breaks (15.11.2026).
    with pytest.raises(LocatorError):
        format_locator(locator)


@pytest.mark.parametrize("locator", [
    Key("reference", "SECRET|x"), Pointer(("SECRET ",)), Section('SECRET "q"', 1, 2), Pointer(("a", "SECRET\nb")),
    TableHeader("SECRET=x"), TableRow("SECRET,x", 1), Member("SECRET ", Line(1)), Member('SECRET"q', Line(1)),
], ids=["key", "pointer", "section", "nested-pointer", "table-header", "table-row", "member-space", "member-quote"])
def test_a_refusal_never_quotes_the_locator(locator: object) -> None:
    # The parts of a locator come from the source; a message must not carry them (review, 15.11.2026).
    with pytest.raises(LocatorError) as error:
        format_locator(locator)

    assert "SECRET" not in str(error.value)


@pytest.mark.parametrize("text", ["SECRET page 3", "/SECRET~2", "lines 9-5"], ids=["unknown", "escape", "range"])
def test_a_parse_error_never_quotes_the_text(text: str) -> None:
    with pytest.raises(LocatorError) as error:
        parse_locator(text)

    assert "SECRET" not in str(error.value) and "9-5" not in str(error.value)


# The forms of a PDF document: a page, a line of a page and lines of a page, counted from 1 (#670, 19.11.2026).
PAGES = [
    (Page(2), "page 2"),
    (PageLine(3, 7), "page 3, line 7"),
    (PageLines(1, 2, 15), "page 1, lines 2-15"),
    (PageLines(4, 6, 6), "page 4, lines 6-6"),
    (Member("doc.pdf", Page(2)), 'member "doc.pdf", page 2'),
    (Member("doc.pdf", PageLines(2, 1, 4)), 'member "doc.pdf", page 2, lines 1-4'),
]


@pytest.mark.parametrize("locator, text", PAGES, ids=[t for _, t in PAGES])
def test_a_page_form_round_trips(locator: object, text: str) -> None:
    assert format_locator(locator) == text
    assert parse_locator(text) == locator


def test_page_lines_may_be_written_with_an_en_dash_but_are_written_with_a_hyphen() -> None:
    assert parse_locator("page 2, lines 3–9") == PageLines(2, 3, 9)
    assert format_locator(parse_locator("page 2, lines 3–9")) == "page 2, lines 3-9"


def test_a_page_does_not_collide_with_a_sheet_named_page() -> None:
    assert format_locator(SheetRow("page", 3)) == "page row 3"
    assert parse_locator("page row 3") == SheetRow("page", 3)
    assert parse_locator("page 3") == Page(3)
    assert parse_locator("page 3, note 2") == Note("page 3", 2)


@pytest.mark.parametrize("text", ["page 0", "page 1, line 0", "page 0, line 1", "page 0, lines 1-2",
                                  "page 1, lines 0-2", "page 1, lines 5-4", 'member "a.pdf", page 0'])
def test_an_impossible_page_is_a_locator_error_that_never_quotes_the_text(text: str) -> None:
    with pytest.raises(LocatorError) as error:
        parse_locator(text)

    assert text not in str(error.value) and "page" not in str(error.value)


@pytest.mark.parametrize("locator", [Page(0), PageLine(1, 0), PageLine(0, 1), PageLines(0, 1, 2), PageLines(1, 0, 2),
                                     PageLines(1, 5, 4), Member("a.pdf", Page(0))],
                         ids=["page-0", "line-0", "page-line-page-0", "lines-page-0", "lines-first-0", "backwards",
                              "member-page-0"])
def test_a_page_locator_that_would_not_read_back_is_refused(locator: object) -> None:
    with pytest.raises(LocatorError) as error:
        format_locator(locator)

    assert "page" not in str(error.value)


@pytest.mark.parametrize("text", ["page", "page x", "page -1", "page 1, line", "page 1,line 2", "page 1, lines 2",
                                  "pages 1", "page 1 ", " page 1", "page 1, line 2, line 3"])
def test_a_page_text_of_no_known_form_is_unknown(text: str) -> None:
    with pytest.raises(LocatorError, match="unknown locator form"):
        parse_locator(text)


# The description of an image or of a scanned page, written by the model (round 013, 23.11.2026).
DESCRIPTIONS = [
    (Description(None), "description"),
    (Description(3), "page 3, description"),
    (Description(1), "page 1, description"),
]


@pytest.mark.parametrize("locator, text", DESCRIPTIONS, ids=[t for _, t in DESCRIPTIONS])
def test_a_description_form_round_trips(locator: object, text: str) -> None:
    assert format_locator(locator) == text and can_format(locator)
    assert parse_locator(text) == locator


def test_a_description_does_not_collide_with_the_page_and_sheet_forms() -> None:
    assert parse_locator("page 3") == Page(3)
    assert parse_locator("page 3, line 2") == PageLine(3, 2)
    assert parse_locator("description column") == Column("description")
    assert parse_locator("description row 2") == SheetRow("description", 2)
    assert parse_locator("description=a") == Key("description", "a")
    assert parse_locator("page 3, note 1") == Note("page 3", 1)


@pytest.mark.parametrize("text", ["page 0, description"])
def test_a_description_of_page_0_is_refused(text: str) -> None:
    with pytest.raises(LocatorError) as error:
        parse_locator(text)

    assert "description" not in str(error.value)


@pytest.mark.parametrize("text", ["Description", "descriptions", "page 3,description", "page 3, descriptions",
                                  "page x, description", "page -1, description", " description", "description "])
def test_a_description_text_of_no_known_form_is_unknown(text: str) -> None:
    with pytest.raises(LocatorError):
        parse_locator(text)


@pytest.mark.parametrize("locator", [Description(0), Description(-1), Member("a.zip", Description(None)),
                                     Member("a.zip", Description(2))],
                         ids=["page-0", "negative", "member", "member-page"])
def test_a_description_that_would_not_read_back_or_sits_in_a_member_is_refused(locator: object) -> None:
    # Images inside an archive are not described (round 013): a member never holds a description.
    with pytest.raises(LocatorError):
        format_locator(locator)
    assert not can_format(locator)


def test_a_member_text_that_holds_a_description_is_refused() -> None:
    with pytest.raises(LocatorError):
        parse_locator('member "a.zip", description')


def test_table_cell_and_page_table_forms_round_trip() -> None:
    from genai_skopje.locators import PageTable, PageTableRow, TableCell

    cases = [
        (TableCell("1", 3, "Trees"), "table 1, row 3, column Trees"),
        (TableCell("street trees", 12, "Total area (m2)"), "table street trees, row 12, column Total area (m2)"),
        (TableCell("1", 1, "note 2"), "table 1, row 1, column note 2"),
        (PageTable(1, 1), "page 1, table 1"),
        (PageTable(4, 2), "page 4, table 2"),
        (PageTableRow(2, 1, 5), "page 2, table 1, row 5"),
        (Member("report.html", TableCell("2", 4, "Share %")), 'member "report.html", table 2, row 4, column Share %'),
        (Member("doc.pdf", PageTable(3, 1)), 'member "doc.pdf", page 3, table 1'),
        (Member("doc.pdf", PageTableRow(3, 1, 2)), 'member "doc.pdf", page 3, table 1, row 2'),
    ]
    for locator, text in cases:
        assert can_format(locator)
        assert format_locator(locator) == text
        assert parse_locator(text) == locator


def test_invalid_table_cell_and_page_table_are_refused_without_quoting() -> None:
    from genai_skopje.locators import PageTable, PageTableRow, TableCell

    bad_locators = [
        TableCell("", 1, "Col"),
        TableCell(" SECRET", 1, "Col"),
        TableCell("SECRET,x", 1, "Col"),
        TableCell("SECRET=x", 1, "Col"),
        TableCell("1", 0, "SECRET"),
        TableCell("1", -1, "SECRET"),
        TableCell("1", 1, ""),
        TableCell("1", 1, " SECRET"),
        TableCell("1", 1, "SECRET "),
        TableCell("1", 1, "SECRET,x"),
        TableCell("1", 1, "SECRET=x"),
        TableCell("1", 1, "SECRET|x"),
        TableCell("1", 1, "SECRET\nx"),
        TableCell("1", 1, "SECRET\rx"),
        PageTable(0, 1),
        PageTable(1, 0),
        PageTable(-1, 1),
        PageTableRow(0, 1, 1),
        PageTableRow(1, 0, 1),
        PageTableRow(1, 1, 0),
        Member("doc.pdf", PageTable(1, 0)),
        Member("doc.html", TableCell("1", 1, "SECRET,x")),
    ]
    for locator in bad_locators:
        assert not can_format(locator)
        with pytest.raises(LocatorError) as err:
            format_locator(locator)
        assert "SECRET" not in str(err.value) and "page" not in str(err.value)

    bad_texts = [
        "table 1, row 0, column SECRET",
        "table 1, row 1, column ",
        "table 1, row 1, column  SECRET",
        "table 1, row 1, column SECRET ",
        "table 1, row 1, column SECRET,x",
        "table 1, row 1, column SECRET=x",
        "table 1, row 1, column SECRET|x",
        "table 1, row 1, column SECRET\nx",
        "page 0, table 1",
        "page 1, table 0",
        "page 1, table 1, row 0",
        "page 0, table 1, row 1",
        "page 1, table 0, row 1",
    ]
    for text in bad_texts:
        with pytest.raises(LocatorError) as err:
            parse_locator(text)
        assert "SECRET" not in str(err.value) and "page" not in str(err.value)
