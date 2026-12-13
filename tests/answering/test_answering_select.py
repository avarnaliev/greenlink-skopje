"""Stage 1 of the agent (#680 plan, step 5, 20.11.2026): a compact listing of a question's workbooks and tables within
its budget, the schema of the model's picks, the picks read back, and the catalogues narrowed to them. Invented
catalogues only."""

from dataclasses import replace

import pytest

from answerfixtures import run_settings
from genai_skopje.answering.select import listing, narrow, read_picks, select_schema
from genai_skopje.packing import estimate_tokens
from genai_skopje.tools.contract import FieldCatalogue, SheetCatalogue, SourceCatalogue, TableCatalogue
from tools.toolsfixtures import CATALOGUES

SETTINGS = run_settings()
BOOK, TABLE = CATALOGUES["S1"], CATALOGUES["S2"]
LINES = ["S1 = water.xlsx (workbook)", "- S1 · Results: Water use (ML) (4 rows)", "- S1 · Data 2024 (2 rows)",
         "- S2 = trees.csv (table): reference, status"]


def cost(lines: list[str]) -> int:
    return sum(estimate_tokens(line + "\n", SETTINGS.packing) for line in lines)


def test_the_listing_names_each_sheet_and_table_once_without_the_notes_sheet() -> None:
    found = listing([BOOK, TABLE], SETTINGS)

    assert found.text == "\n".join(LINES)
    assert found.keys == ("S1 · Results", "S1 · Data 2024", "S2")
    assert found.places == {"S1 · Results": ("S1", "Results"), "S1 · Data 2024": ("S1", "Data 2024"),
                            "S2": ("S2", None)}
    assert found.left_out == 0


def test_a_title_or_a_field_list_is_cut_to_its_characters() -> None:
    title = "x" * 10
    book = replace(BOOK, sheets=(replace(BOOK.sheets[0], title=title),), notes_sheet=None, notes=())
    fields = tuple(FieldCatalogue(name, "text", 1, 1, False, ()) for name in ("abcd", "efgh"))
    table = replace(TABLE, tables=(TableCatalogue(None, 1, fields, None, None),))

    exact = listing([book, table], replace(SETTINGS, answering=replace(SETTINGS.answering, select_title_chars=10)))
    under = listing([book, table], replace(SETTINGS, answering=replace(SETTINGS.answering, select_title_chars=9)))

    assert exact.text.splitlines()[1:] == [f"- S1 · Results: {title} (4 rows)", "- S2 = trees.csv (table): abcd, efgh"]
    assert under.text.splitlines()[1:] == [f"- S1 · Results: {'x' * 8}… (4 rows)",
                                           "- S2 = trees.csv (table): abcd, ef…"]


@pytest.mark.parametrize("less, listed", [(0, 4), (1, 3)])
def test_the_listing_stops_at_the_first_line_over_its_budget(less: int, listed: int) -> None:
    budget = cost(LINES) - less
    settings = replace(SETTINGS, answering=replace(SETTINGS.answering, select_listing_max_tokens=budget))

    found = listing([BOOK, TABLE], settings)

    assert found.text.splitlines()[:listed] == LINES[:listed]
    assert found.keys == ("S1 · Results", "S1 · Data 2024", "S2")[:listed - 1]
    assert found.left_out == 4 - listed
    assert found.text.endswith("(+1 more not listed)") == bool(less)


def test_the_schema_allows_only_the_listed_keys_up_to_the_picks() -> None:
    schema = select_schema(listing([BOOK, TABLE], SETTINGS), 3)

    assert schema == {"type": "object", "additionalProperties": False, "required": ["pick"],
                      "properties": {"pick": {"type": "array", "minItems": 1, "maxItems": 3,
                                              "items": {"enum": ["S1 · Results", "S1 · Data 2024", "S2"]}}}}


@pytest.mark.parametrize("data, picks", [
    ({"pick": ["S2", " S1 · Results "]}, ("S2", "S1 · Results")),
    ({"pick": ["S2", "S2", "S9", 3, "S1 · Data 2024", "S1 · Results"]}, ("S2", "S1 · Data 2024")),
    ({"pick": "S2"}, ()),
    ({"pick": []}, ()),
    ({}, ()),
])
def test_the_picks_are_the_listed_keys_once_each_up_to_the_most(data: dict, picks: tuple) -> None:
    assert read_picks(data, listing([BOOK, TABLE], SETTINGS), 2) == picks


def test_narrowing_keeps_the_picked_sheets_with_the_notes_sheet_and_whole_picked_tables() -> None:
    found = listing([BOOK, TABLE, CATALOGUES["S3"]], SETTINGS)

    narrowed = narrow({"S1": BOOK, "S2": TABLE, "S3": CATALOGUES["S3"]}, ("S3", "S1 · Data 2024"), found)

    assert list(narrowed) == ["S1", "S3"]
    assert [sheet.name for sheet in narrowed["S1"].sheets] == ["Notes", "Data 2024"]
    assert narrowed["S1"].notes == BOOK.notes and narrowed["S3"] == CATALOGUES["S3"]


def test_a_workbook_without_a_notes_sheet_keeps_only_its_picked_sheets() -> None:
    book = SourceCatalogue("S1", "SRC_1", "b.xlsx", "workbook",
                           sheets=(SheetCatalogue("A", "", 1, ()), SheetCatalogue("B", "", 1, ())))
    found = listing([book], SETTINGS)

    assert [sheet.name for sheet in narrow({"S1": book}, ("S1 · B",), found)["S1"].sheets] == ["B"]
    assert narrow({"S1": book}, (), found) == {}
