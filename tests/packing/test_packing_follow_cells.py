"""follow_up() for cells (package V2 plan, step 17, 16.11.2026): the cells the model asks for, read with one cache
lookup of their rows, grouped by row with the row's label, each under a cell label."""

import sys
from pathlib import Path

import pytest

from genai_skopje.dataset import DataError
from genai_skopje.locators import Cell, Line, SheetRow
from genai_skopje.packing import pack
from genai_skopje.packing.follow import follow_up
from genai_skopje.packing.model import CellsRequest, RequestProblem
from genai_skopje.readers import Piece
from packingfixtures import COUNTING, data_folder, hit, question, result, settings, store, xlsx

FOLLOW = sys.modules["genai_skopje.packing.follow"]
ROWS = {1: ["Area", 2031, 2032], 2: ["Total", 10, 12], 3: ["North", 4, 5]}
BOOK = xlsx({"Notes": {1: ["Number", "Note"], 2: [1, "Draft figures."]}, "Data": ROWS, "Data, 2032": ROWS})


@pytest.fixture
def setup(tmp_path: Path):
    data, sources = data_folder(tmp_path, {"SRC_w": ("book.xlsx", BOOK), "SRC_n": ("notes.txt", b"a note\n")})

    def packed(cache: Path | None, sheet: str = "Notes", text: str = "What is the note?", limits=COUNTING):
        q = question(("SRC_w", "SRC_n"), text=text)
        opened = store(data, cache)
        hits = [hit(sources["SRC_w"], Piece(SheetRow(sheet, 2), "A2: x")), hit(sources["SRC_n"], Piece(Line(1), "x"))]
        return q, pack(q, result(q, sources, hits, {"SRC_w": "xlsx", "SRC_n": "text"}), sources, store=opened,
                       settings=limits), opened

    return packed


@pytest.mark.parametrize("sheet", ["Data", "Data, 2032"])
@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize("cached", [True, False])
def test_each_cell_gives_its_own_text_in_every_case(setup, tmp_path: Path, sheet: str, complete: bool,
                                                    cached: bool) -> None:
    # Review round 3, 16.11.2026: rows cited as rows or as cells, a map complete or over sheet_max_cells, with or
    # without the cache; the first, a middle and the last cell of a row.
    limits = COUNTING if complete else settings(sheet_max_cells=2)
    q, packed, opened = setup(tmp_path / "cache" if cached else None, limits=limits)

    after = follow_up(q, packed, [CellsRequest("S1", sheet, ("A2", "B2", "C2", "B3", "C3"), 1)], store=opened,
                      settings=limits)

    texts = {label.locator.cell: label.text for name, label in after.labels.items() if name not in packed.labels}
    assert texts == {"A2": "Total", "B2": "10", "C2": "12", "B3": "4", "C3": "5"}
    assert after.problems == ()


def counting(monkeypatch: pytest.MonkeyPatch, name: str) -> list:
    calls, real = [], getattr(FOLLOW, name)
    monkeypatch.setattr(FOLLOW, name, lambda *args: calls.append(args) or real(*args))
    return calls


def test_cells_are_read_with_one_lookup_and_given_by_row(setup, tmp_path: Path, monkeypatch) -> None:
    q, packed, opened = setup(tmp_path / "cache")
    lookups, resolved = counting(monkeypatch, "lookup"), counting(monkeypatch, "resolve_source")

    after = follow_up(q, packed, [CellsRequest("S1", "data", ("C2", "B3", "C3", "D2"), 1)], store=opened,
                      settings=COUNTING)

    assert after.added_text == "[E3] S1 Data row 2: A=Total | C=12\n[E4] S1 Data row 3: A=North | B=4 | C=5\n"
    assert after.labels["E4:B"].locator == Cell("Data", "B3") and after.labels["E3:C"].text == "12"
    # Each label is its own cell, not the first one asked for in its row (review round 1, 16.11.2026).
    assert after.labels["E4:C"].locator == Cell("Data", "C3") and after.labels["E4:C"].text == "5"
    assert "E3" not in after.labels and "E4" not in after.labels
    assert after.problems == (RequestProblem(1, "empty_cell"),)
    assert (len(lookups), len(resolved), after.rounds) == (1, 0, 1)


def test_the_row_of_a_cell_is_found_by_its_row_number_not_its_column(setup, tmp_path: Path, monkeypatch) -> None:
    # Review round 6, 16.11.2026: A3 is row 3 in column 1; its row comes from the cache, not from the reader.
    q, packed, opened = setup(tmp_path / "cache")
    lookups, resolved = counting(monkeypatch, "lookup"), counting(monkeypatch, "resolve_source")

    after = follow_up(q, packed, [CellsRequest("S1", "Data", ("A3",), 1)], store=opened, settings=COUNTING)

    assert after.added_text == "[E3] S1 Data row 3: A=North\n"
    assert (len(lookups), len(resolved)) == (1, 0)


def test_a_follow_up_after_a_pack_without_labels_starts_at_e1(tmp_path: Path) -> None:
    # Review round 6, 16.11.2026: with no hit and no room for an overview, the first label of a follow-up is E1.
    data, sources = data_folder(tmp_path, {"SRC_w": ("book.xlsx", BOOK)})
    q = question(("SRC_w",), text="What is the note?")
    limits = settings(overview_max_tokens=1)
    opened = store(data)
    packed = pack(q, result(q, sources, [], {"SRC_w": "xlsx"}), sources, store=opened, settings=limits)
    assert packed.labels == {}

    after = follow_up(q, packed, [CellsRequest("S1", "Data", ("C2",), 1)], store=opened, settings=limits)

    assert after.added_text == "[E1] S1 Data row 2: A=Total | C=12\n"


def test_without_a_cache_each_cell_is_read_by_its_reader(setup, monkeypatch) -> None:
    q, packed, opened = setup(None)
    resolved = counting(monkeypatch, "resolve_source")

    after = follow_up(q, packed, [CellsRequest("S1", "Data", ("C2", "B3"), 1)], store=opened, settings=COUNTING)

    assert after.added_text == "[E3] S1 Data row 2: A=Total | C=12\n[E4] S1 Data row 3: A=North | B=4\n"
    assert len(resolved) == 2


def test_a_cache_that_cannot_hold_the_source_leaves_the_cells_to_the_reader(setup, tmp_path: Path,
                                                                             monkeypatch) -> None:
    q, packed, opened = setup(tmp_path / "cache")
    monkeypatch.setattr(FOLLOW, "lookup", lambda *args: None)
    resolved = counting(monkeypatch, "resolve_source")

    after = follow_up(q, packed, [CellsRequest("S1", "Data", ("C2",), 1)], store=opened, settings=COUNTING)

    assert after.added_text == "[E3] S1 Data row 2: A=Total | C=12\n" and len(resolved) == 1


@pytest.mark.parametrize("cached", [True, False])
def test_a_sheet_whose_rows_are_cited_as_cells_gives_each_cell_alone(setup, tmp_path: Path, cached: bool) -> None:
    # With the cache the first cell of a row is the row's own locator; its label must still be that cell only
    # (review round 1, 16.11.2026).
    q, packed, opened = setup(tmp_path / "cache" if cached else None)

    after = follow_up(q, packed, [CellsRequest("S1", "Data, 2032", ("A2", "B2", "C3"), 1)], store=opened,
                      settings=COUNTING)

    assert after.added_text == "[E3] S1 Data, 2032 row 2: A=Total | B=10\n[E4] S1 Data, 2032 row 3: A=North | C=5\n"
    assert {name: (label.locator, label.text) for name, label in after.labels.items() if name >= "E3"} == {
        "E3:A": (Cell("Data, 2032", "A2"), "Total"), "E3:B": (Cell("Data, 2032", "B2"), "10"),
        "E4:C": (Cell("Data, 2032", "C3"), "5")}


def test_a_row_the_map_does_not_know_is_read_by_the_reader(setup, tmp_path: Path, monkeypatch) -> None:
    q, packed, opened = setup(tmp_path / "cache")
    resolved = counting(monkeypatch, "resolve_source")

    after = follow_up(q, packed, [CellsRequest("S1", "Data, 2032", ("B2", "B9"), 1)], store=opened, settings=COUNTING)

    assert after.added_text == "[E3] S1 Data, 2032 row 2: A=Total | B=10\n"
    assert after.problems == (RequestProblem(1, "empty_cell"),) and len(resolved) == 1


def test_a_cell_already_labelled_keeps_its_label(setup, tmp_path: Path) -> None:
    q, packed, opened = setup(tmp_path / "cache", sheet="Data", text="What was the total in 2032?")
    assert packed.labels["E1:C"].locator == Cell("Data", "C2")

    after = follow_up(q, packed, [CellsRequest("S1", "Data", ("C2", "B2", "B3"), 1)], store=opened, settings=COUNTING)

    assert after.added_text == "[E1] S1 Data row 2: A=Total | B=10 | C=12\n[E3] S1 Data row 3: A=North | B=4\n"
    assert after.labels["E1:B"].locator == Cell("Data", "B2") and after.labels["E1:C"] == packed.labels["E1:C"]


def test_rows_over_the_token_limit_are_refused(setup, tmp_path: Path) -> None:
    q, packed, opened = setup(tmp_path / "cache")
    first = "[E3] S1 Data row 2: A=Total | C=12\n"

    after = follow_up(q, packed, [CellsRequest("S1", "Data", ("C2", "C3"), 1)], store=opened,
                      settings=settings(follow_up_max_tokens=len(first)))

    assert after.added_text == first and after.problems == (RequestProblem(1, "over_tokens"),)
    assert after.follow_up_tokens == len(first)


def test_a_workbook_that_cannot_be_read_again_gives_empty_cells(setup, tmp_path: Path, monkeypatch) -> None:
    q, packed, opened = setup(tmp_path / "cache")

    def failing(*args):
        raise DataError("SRC_w: changed")

    monkeypatch.setattr(FOLLOW, "source_input", failing)

    after = follow_up(q, packed, [CellsRequest("S1", "Data", ("C2",), 1)], store=opened, settings=COUNTING)

    assert (after.added_text, after.problems) == ("", (RequestProblem(1, "empty_cell"),))
