"""The projection of a sheet in its overview (package V2 plan, step 12, 16.11.2026): the columns whose heading holds a
word or ID of the question, a label per row and per cell, and only the rows whose label matches when some do."""

import re
import sys
from pathlib import Path

import pytest

from genai_skopje.locators import Cell, SheetRow
from genai_skopje.packing import pack
from genai_skopje.packing.model import Label
from genai_skopje.packing.workbook import map_pieces
from genai_skopje.readers import Piece
from packingfixtures import COUNTING, data_folder, hit, question, result, settings, sheet_row, store, xlsx

HEADER = ["Area", 2010, 2031, 2032, "Change % 2031-2032"]
BOOK = xlsx({"Results": {1: ["Water use (ML)"], 2: HEADER, 3: ["Irrigation", 512.25, 1090.25, 1102.5, 1.0],
                         4: ["Total", 3150.5, 4273.2, 4418.93, 3.41], 6: ["Northfield"] + HEADER[1:],
                         7: ["Parks", 611.2, 700, 710, 2]}})
TITLE = "[S1 sheet Results, 6 rows] Water use (ML)\n"


def header_hit(water) -> list:
    """A hit on header row 2 only: the overview, then the header row whole (review round 5)."""
    return [hit(water.source, Piece(SheetRow("Results", 2), "A2: Area"))]


def overview_of(packed) -> str:
    """The evidence up to the first whole hit row ("[E2] S1 Results row 2: ..."): the overview alone."""
    return re.split(r"(?m)^\[E\d+\] S1 .+ row \d+: ", packed.evidence_text)[0]


@pytest.fixture
def water(tmp_path: Path):
    data, sources = data_folder(tmp_path, {"SRC_e": ("water.xlsx", BOOK)})

    def packed(text: str, hits: list | None = None, limits=COUNTING):
        q = question(("SRC_e",), text=text)
        hits = [hit(sources["SRC_e"], Piece(SheetRow("Results", 4), "A4: Total"))] if hits is None else hits
        with store(data) as opened:
            return pack(q, result(q, sources, hits, {"SRC_e": "xlsx"}), sources, store=opened, settings=limits)

    packed.source = sources["SRC_e"]
    return packed


def test_the_columns_of_the_question_and_the_rows_of_its_labels_are_projected(water) -> None:
    packed = water("How much did the total rise from 2031 to 2032?", header_hit(water))

    assert overview_of(packed) == (TITLE + "columns of row 2: A=Area | C=2031 | D=2032 | E=Change % 2031-2032\n"
                                   "[E1] row 4: A=Total | C=4273.2 | D=4418.93 | E=3.41\n")
    assert packed.labels["E1"] == Label("E1", "SRC_e", "water.xlsx", SheetRow("Results", 4),
                                        "A=Total | C=4273.2 | D=4418.93 | E=3.41")
    assert packed.labels["E1:D"] == Label("E1:D", "SRC_e", "water.xlsx", Cell("Results", "D4"), "4418.93")
    assert "E1:B" not in packed.labels and "E1:A" not in packed.labels


def test_without_a_matching_row_label_the_rows_of_a_matching_block_are_given(water) -> None:
    packed = water("What did Northfield use in 2032?", [hit(water.source, Piece(SheetRow("Results", 6), "A6: x"))])

    assert overview_of(packed) == (TITLE + "columns of row 6: A=Northfield | D=2032 | E=Change % 2031-2032\n"
                                   "[E1] row 7: A=Parks | D=710 | E=2\n")


def test_without_a_matching_label_all_rows_are_given(water) -> None:
    packed = water("What changed in 2032?", header_hit(water))

    assert [line.split(":")[0] for line in overview_of(packed).splitlines()[1:]] == [
        "columns of row 2", "[E1] row 3", "[E2] row 4", "columns of row 6", "[E3] row 7"]


def test_without_a_matching_heading_only_the_row_labels_are_given(water) -> None:
    packed = water("What is the total?", header_hit(water))

    assert overview_of(packed) == TITLE + "columns of row 2: A=Area\n[E1] row 4: A=Total\n"
    assert sorted(name for name in packed.labels if name.partition(":")[0] == "E1") == ["E1"]


def test_a_row_without_a_label_or_a_projected_cell_shows_nothing(water, monkeypatch) -> None:
    pieces = [sheet_row("Results", 2, ("A", "Area"), ("B", "Loans"), ("C", "Costs")),
              sheet_row("Results", 3, ("C", 4.0)), sheet_row("Results", 4, ("A", "Total"), ("B", 9.5))]
    monkeypatch.setattr(sys.modules["genai_skopje.packing.pack"], "read_workbook",
                        lambda *args: map_pieces(pieces, COUNTING))

    packed = water("What were the loans?", header_hit(water))

    assert overview_of(packed) == ("[S1 sheet Results, 3 rows]\ncolumns of row 2: A=Area | B=Loans\n"
                                   "[E1] row 4: A=Total | B=9.5\n")


def test_rows_over_the_projection_limit_are_dropped_and_counted(water) -> None:
    packed = water("What changed in 2032?", limits=settings(projection_max_rows=1))

    assert "[E1] row 3" in packed.evidence_text and "row 7" not in packed.evidence_text
    assert packed.counts.dropped == 2


def test_a_hit_on_a_header_row_gives_the_row_whole_after_the_overview(water) -> None:
    # Review round 5, 16.11.2026: the header row's cells are their own headings.
    packed = water("What is the total?", header_hit(water))

    assert packed.evidence_text == (TITLE + "columns of row 2: A=Area\n[E1] row 4: A=Total\n"
                                    "[E2] S1 Results row 2: A=Area | B=2010 | C=2031 | D=2032 | E=Change % 2031-2032\n")
    assert packed.labels["E2:C"].locator == Cell("Results", "C2")


@pytest.mark.parametrize("name, row_label, cell_label", [("Data, 2032", False, True), ("Data|2032", False, False)])
def test_a_sheet_that_cannot_cite_its_rows_or_cells_gets_no_such_labels(water, monkeypatch, name: str,
                                                                        row_label: bool, cell_label: bool) -> None:
    pieces = [sheet_row(name, 2, ("A", "Area"), ("B", 2032.0), locator=Cell(name, "A2")),
              sheet_row(name, 4, ("A", "Total"), ("B", 9.5), locator=Cell(name, "A4"))]
    monkeypatch.setattr(sys.modules["genai_skopje.packing.pack"], "read_workbook",
                        lambda *args: map_pieces(pieces, COUNTING))

    packed = water("What is the total in 2032?", [hit(water.source, Piece(Cell(name, "A2"), "A2: Area"))])

    assert ("E1" in packed.labels, "E1:B" in packed.labels) == (row_label, cell_label)
    assert f"{'[E1] ' if cell_label else ''}row 4: A=Total | B=9.5\n" in packed.evidence_text
