"""Header rows in the pack (the owner's decision of 16.11.2026): the rows of a text table are data with labels, and a
hit on a header row is never dropped silently."""

from pathlib import Path

import pytest

from genai_skopje.locators import Cell, SheetRow, evidence_problem
from genai_skopje.packing import evidence_lines, pack
from genai_skopje.readers import Piece
from packingfixtures import COUNTING, READERS, data_folder, hit, question, result, settings, store, xlsx

BOOK = xlsx({"Plan": {1: ["No", "Measure", "Responsible", "Status"],
                      2: [1, "Plant street trees", "Parks office", "Open"], 3: [2, "Fix lamps", "Works", "Done"],
                      4: [3, "Paint benches", "Parks office", "Open"]},
             "Two": {1: ["Area", "Loans", "Costs"], 2: ["North", 1, 2], 3: ["South", 3, 4],
                     5: ["Year", "Visits", "Staff"], 6: [2031, 5, 6]},
             "Long": {1: ["North", "Energy", "GWh", 2031, 123], 2: ["North", "Energy", "GWh", 2032, 130],
                      3: ["South", "Energy", "GWh", 2031, 98]}})
TWO = ("[S1 sheet Two, 5 rows]\ncolumns of row 1: A=Area\n[E1] row 2: A=North\n[E2] row 3: A=South\n"
       "columns of row 5: A=Year\n[E3] row 6: A=2031\n")
PLAN_ROW_3 = "[E2] S1 Plan row 3: A[No]=2 | B[Measure]=Fix lamps | C[Responsible]=Works | D[Status]=Done\n"


@pytest.fixture
def book(tmp_path: Path):
    data, sources = data_folder(tmp_path, {"SRC_w": ("book.xlsx", BOOK)})

    def packed(sheet: str, row: int, text: str = "What is it?", limits=COUNTING):
        q = question(("SRC_w",), text=text)
        hits = [hit(sources["SRC_w"], Piece(SheetRow(sheet, row), f"A{row}: x"))]
        with store(data) as opened:
            return pack(q, result(q, sources, hits, {"SRC_w": "xlsx"}), sources, store=opened, settings=limits)

    packed.data, packed.sources = data, sources
    return packed


def test_every_row_of_a_text_table_gets_a_label_and_a_hit_on_one_gives_evidence(book) -> None:
    packed = book("Plan", 3, "Which measures are still open?")

    assert {name: label.locator for name, label in packed.labels.items() if ":" not in name} == {
        "E1": SheetRow("Plan", 2), "E2": SheetRow("Plan", 3), "E3": SheetRow("Plan", 4)}
    assert "[E2] row 3: A=2\n" in packed.evidence_text


# A hit row gives all its cells, each with its own label (the owner's decision of 16.11.2026, review round 4).

def cell_labels(packed, number: str) -> dict:
    return {name: (label.locator, label.text) for name, label in packed.labels.items()
            if name.startswith(f"{number}:")}


def test_a_hit_row_gives_every_cell_with_its_own_label_and_its_headings_as_context(book) -> None:
    packed = book("Plan", 3, "Which measures are still open?")

    assert packed.evidence_text.endswith(PLAN_ROW_3)
    assert cell_labels(packed, "E2") == {"E2:A": (Cell("Plan", "A3"), "2"), "E2:B": (Cell("Plan", "B3"), "Fix lamps"),
                                         "E2:C": (Cell("Plan", "C3"), "Works"), "E2:D": (Cell("Plan", "D3"), "Done")}


def test_a_hit_row_of_a_table_without_a_header_gives_its_numbers_with_labels(book) -> None:
    packed = book("Long", 2)

    assert packed.evidence_text.endswith("[E2] S1 Long row 2: A=North | B=Energy | C=GWh | D=2032 | E=130\n")
    assert cell_labels(packed, "E2")["E2:E"] == (Cell("Long", "E2"), "130")


def test_a_hit_on_a_data_row_under_a_header_gives_the_same_cells_with_their_headings(book) -> None:
    packed = book("Two", 2)

    assert packed.evidence_text.endswith("[E1] S1 Two row 2: A[Area]=North | B[Loans]=1 | C[Costs]=2\n")
    assert sorted(cell_labels(packed, "E1")) == ["E1:A", "E1:B", "E1:C"]


def test_the_cells_whose_heading_the_question_names_come_right_after_column_a(book) -> None:
    # Review round 6, 16.11.2026: "status" names the heading of column D, so D comes before B and C.
    packed = book("Plan", 3, "What is the status?")

    assert packed.evidence_text.endswith(
        "[E2] S1 Plan row 3: A[No]=2 | D[Status]=Done | B[Measure]=Fix lamps | C[Responsible]=Works\n")


def test_the_cells_of_a_hit_row_are_cut_exactly_at_their_limit(book) -> None:
    exact = book("Plan", 3, limits=settings(hit_row_max_cells=4))
    over = book("Plan", 3, limits=settings(hit_row_max_cells=3))

    assert exact.evidence_text.endswith(PLAN_ROW_3) and exact.counts.cut == 0
    assert over.evidence_text.endswith("[E2] S1 Plan row 3: A[No]=2 | B[Measure]=Fix lamps | C[Responsible]=Works"
                                       " | … 1 more\n")
    assert "E2:D" not in over.labels and over.counts.cut == 1


PLAN_ROW_3_OF_3 = "[E2] S1 Plan row 3: A[No]=2 | B[Measure]=Fix lamps | C[Responsible]=Works | … 1 more\n"
PLAN_ROW_3_OF_2 = "[E2] S1 Plan row 3: A[No]=2 | B[Measure]=Fix lamps | … 2 more\n"
PLAN_ROW_3_OF_1 = "[E2] S1 Plan row 3: A[No]=2 | … 3 more\n"


@pytest.mark.parametrize("limit, line", [(len(PLAN_ROW_3), PLAN_ROW_3), (len(PLAN_ROW_3) - 1, PLAN_ROW_3_OF_3),
                                         (len(PLAN_ROW_3_OF_2), PLAN_ROW_3_OF_2),
                                         (len(PLAN_ROW_3_OF_2) - 1, PLAN_ROW_3_OF_1)])
def test_a_hit_row_with_its_cut_mark_and_line_end_stays_within_the_piece_limit(book, limit: int, line: str) -> None:
    # Review round 5, 16.11.2026: the mark "… N more" and the line end count against piece_max_tokens.
    packed = book("Plan", 3, limits=settings(piece_max_tokens=limit))

    assert packed.evidence_text.endswith(line) and len(line) <= limit
    assert packed.counts.cut == (line != PLAN_ROW_3)


LONG_NOTE = "Plant street trees along every road of the city centre"


def test_a_hit_row_whose_first_cell_alone_is_over_the_piece_limit_still_shows_that_cell(tmp_path: Path) -> None:
    # Review J6, round 6 (16.11.2026): a row shows at least one cell, whole, with its label, even when that cell
    # alone is longer than piece_max_tokens; the evidence budget still bounds it.
    data, sources = data_folder(tmp_path, {"SRC_n": ("notes.xlsx", xlsx({"Notes": {
        1: ["Note", "Status"], 2: [LONG_NOTE, "Open"], 3: ["Fix lamps", "Done"]}}))})
    q = question(("SRC_n",), text="What is it?")
    hits = [hit(sources["SRC_n"], Piece(SheetRow("Notes", 2), "A2: x"))]
    with store(data) as opened:
        packed = pack(q, result(q, sources, hits, {"SRC_n": "xlsx"}), sources, store=opened,
                      settings=settings(piece_max_tokens=len(LONG_NOTE) - 1))

    assert packed.evidence_text.endswith(f"[E1] S1 Notes row 2: A[Note]={LONG_NOTE} | … 1 more\n")
    assert packed.labels["E1:A"].text == LONG_NOTE and "E1:B" not in packed.labels and packed.counts.cut == 1


def test_every_label_of_hit_rows_resolves_to_its_place(book) -> None:
    packed = book("Plan", 3)

    lines = [line for name in packed.labels for line in evidence_lines([(name, "")], packed, COUNTING).lines]

    assert len(lines) == len(packed.labels) == 7
    assert all(evidence_problem(line, book.sources, book.data, READERS) is None for line in lines)


def test_a_hit_on_a_header_row_gives_the_whole_row_with_a_label_per_cell(book) -> None:
    # Review round 5, 16.11.2026: its cells are headings, their own context.
    packed = book("Two", 5)

    assert packed.evidence_text == TWO + "[E4] S1 Two row 5: A=Year | B=Visits | C=Staff\n"
    assert cell_labels(packed, "E4") == {"E4:A": (Cell("Two", "A5"), "Year"), "E4:B": (Cell("Two", "B5"), "Visits"),
                                         "E4:C": (Cell("Two", "C5"), "Staff")}
    assert packed.counts.dropped == 0


def test_a_hit_on_a_header_row_outside_its_overview_still_gives_the_whole_row(book) -> None:
    head = TWO.split("columns of row 5")[0]

    packed = book("Two", 5, limits=settings(overview_max_tokens=len(head)))

    assert packed.evidence_text == head + "[E3] S1 Two row 5: A=Year | B=Visits | C=Staff\n"
    # Only row 6 of the overview is left out.
    assert packed.counts.dropped == 1
