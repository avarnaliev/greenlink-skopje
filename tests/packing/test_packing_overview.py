"""Sheet overviews in the pack (package V2 plan, step 11, 16.11.2026): every workbook's sheet names in the source
list, and an overview of the first sheets among the hits, whose rows are never cut."""

import sys
from pathlib import Path

import pytest

from genai_skopje.dataset import DataError
from genai_skopje.locators import Line, SheetRow
from genai_skopje.packing import pack
from genai_skopje.packing.model import Label
from genai_skopje.readers import Piece
from packingfixtures import COUNTING, data_folder, hit, question, result, settings, store, xlsx

BOOK = xlsx({"Cover": {1: ["About these tables"]},
             "Data": {1: ["Water use"], 2: ["Area", "Loans", "Costs"], 3: ["Parks", 5.5, 6],
                      4: ["Total", 10, 12]},
             "Notes": {1: ["Number", "Note"], 2: [1, "Figures are drafts."]}})


@pytest.fixture
def book(tmp_path: Path):
    data, sources = data_folder(tmp_path, {"SRC_w": ("book.xlsx", BOOK), "SRC_n": ("notes.txt", b"a note\n")})
    readers = {"SRC_w": "xlsx", "SRC_n": "text"}

    def packed(hits: list, limits=COUNTING, source_ids=("SRC_w", "SRC_n"), text="What is it?"):
        q = question(source_ids, text=text)
        with store(data) as opened:
            return pack(q, result(q, sources, hits, readers), sources, store=opened, settings=limits)

    packed.source = sources["SRC_w"]
    packed.notes = sources["SRC_n"]
    return packed


ROW_3 = "[E1] S1 Data row 3: A[Area]=Parks | B[Loans]=5.5 | C[Costs]=6\n"


def row(book, sheet: str, number: int) -> object:
    return hit(book.source, Piece(SheetRow(sheet, number), f"A{number}: x"))


def test_the_source_list_names_the_sheets_of_every_workbook(book) -> None:
    packed = book([])

    assert packed.sources_text == "S1 = book.xlsx (xlsx) · sheets: Cover, Data, Notes\nS2 = notes.txt (text)\n"
    assert packed.aliases[0].sheets == ("Cover", "Data", "Notes")
    assert packed.evidence_text == "" and packed.labels == {}


def test_the_sheet_names_stay_within_their_limit(book) -> None:
    packed = book([], settings(catalogue_max_tokens=len("Cover, Data, ")))

    assert packed.sources_text.startswith("S1 = book.xlsx (xlsx) · sheets: Cover, Data, … 1 more\n")
    assert packed.aliases[0].sheets == ("Cover", "Data", "Notes")


def test_once_a_sheet_name_does_not_fit_no_later_workbook_lists_one(tmp_path: Path) -> None:
    # Review round 6, 16.11.2026: at 3.5 characters a token "Cover, " and "Data, " cost 2 each and "X, " 1; after
    # "Notes" does not fit the token left is not used for the next workbook.
    data, sources = data_folder(tmp_path, {"SRC_w": ("book.xlsx", BOOK),
                                           "SRC_x": ("other.xlsx", xlsx({"X": {1: ["About"]}}))})
    q = question(("SRC_w", "SRC_x"), text="What is it?")
    with store(data) as opened:
        packed = pack(q, result(q, sources, [], {"SRC_w": "xlsx", "SRC_x": "xlsx"}), sources, store=opened,
                      settings=settings(chars_per_token=3.5, catalogue_max_tokens=5))

    assert packed.sources_text == ("S1 = book.xlsx (xlsx) · sheets: Cover, Data, … 1 more\n"
                                   "S2 = other.xlsx (xlsx) · sheets: … 1 more\n")


def test_a_sheet_among_the_hits_gets_an_overview_of_its_rows(book) -> None:
    packed = book([row(book, "Data", 4)])

    # The hit row comes again whole after the overview, with its cells (review round 4, 16.11.2026).
    assert packed.evidence_text == ("[S1 sheet Data, 4 rows] Water use\n"
                                    "columns of row 2: A=Area\n[E1] row 3: A=Parks\n[E2] row 4: A=Total\n"
                                    "[E2] S1 Data row 4: A[Area]=Total | B[Loans]=10 | C[Costs]=12\n")
    assert packed.labels["E2"] == Label("E2", "SRC_w", "book.xlsx", SheetRow("Data", 4), "A=Total")
    assert packed.counts.included == 3


def test_only_the_first_sheets_among_the_hits_get_an_overview(book) -> None:
    hits = [row(book, "Notes", 2), hit(book.notes, Piece(Line(1), "a note")), row(book, "Data", 3),
            row(book, "Cover", 1)]

    packed = book(hits, settings(overview_max_sheets=2))

    text = packed.evidence_text
    assert text.index("[S1 sheet Notes, 2 rows]") < text.index("[S1 sheet Data, 4 rows]")
    assert "sheet Cover" not in text and "[E5] S1 Cover row 1: A=About these tables\n" in text
    assert "[E4] S2 notes.txt, line 1\na note\n" in text


def test_an_overview_keeps_whole_rows_within_its_limit(book) -> None:
    head = "[S1 sheet Data, 4 rows] Water use\ncolumns of row 2: A=Area\n[E1] row 3: A=Parks\n"

    packed = book([row(book, "Data", 4)], settings(overview_max_tokens=len(head) + 5))

    # Row 4 does not fit the overview; its hit is given as the whole row after it.
    assert packed.evidence_text == head + "[E2] S1 Data row 4: A[Area]=Total | B[Loans]=10 | C[Costs]=12\n"
    assert (packed.counts.included, packed.counts.dropped) == (2, 1)
    assert packed.labels["E2"].locator == SheetRow("Data", 4)


def test_an_overview_of_exactly_its_limit_fits_and_one_token_over_drops_its_last_row(book) -> None:
    # Review round 1, 16.11.2026: the boundary of overview_max_tokens.
    whole = ("[S1 sheet Data, 4 rows] Water use\ncolumns of row 2: A=Area\n[E1] row 3: A=Parks\n"
             "[E2] row 4: A=Total\n")
    hits = [row(book, "Data", 3)]

    exact = book(hits, settings(overview_max_tokens=len(whole)))
    short = book(hits, settings(overview_max_tokens=len(whole) - 1))

    assert exact.evidence_text == whole + ROW_3 and exact.counts.dropped == 0
    assert short.evidence_text == whole[:-len("[E2] row 4: A=Total\n")] + ROW_3 and short.counts.dropped == 1


def test_an_overview_is_within_the_evidence_budget(book) -> None:
    listed = len("S1 = book.xlsx (xlsx) · sheets: Cover, Data, Notes\nS2 = notes.txt (text)\n")
    head = "[S1 sheet Data, 4 rows] Water use\ncolumns of row 2: A=Area\n[E1] row 3: A=Parks\n"

    packed = book([row(book, "Data", 3)], settings(evidence_max_tokens=listed + len(head)))

    # Row 4 of the overview and the hit row do not fit.
    assert packed.evidence_text == head and packed.counts.dropped == 2


def test_a_workbook_that_cannot_be_read_again_is_listed_without_sheets(book, monkeypatch) -> None:
    def failing(*args, **kwargs):
        raise DataError("SRC_w: gone")

    monkeypatch.setattr(sys.modules["genai_skopje.packing.pack"], "read_workbook", failing)

    packed = book([row(book, "Data", 4)])

    assert packed.sources_text.startswith("S1 = book.xlsx (xlsx)\n") and packed.aliases[0].sheets == ()
    assert packed.evidence_text == "[E1] S1 book.xlsx, Data row 4\nA4: x\n"
