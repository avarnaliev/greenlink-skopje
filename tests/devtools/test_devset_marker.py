from pathlib import Path

import pytest

from devfixtures import make_data
from devset import SpecError, run_recipe
from genai_skopje.dataset import DataError, load_manifest
from test_sheets import build_ods, number, text


def row(*cells: str) -> str:
    return f"<table:table-row>{''.join(cells)}</table:table-row>"


NOTES = (row(text("Notes table")) + row(text("Note number"), text("Note text")) + row(text("1"), text("First."))
         + row(text("2"), text("Split not possible.")) + row() + row(text("9"), text("After the gap.")))


@pytest.fixture
def data(tmp_path: Path) -> Path:
    sheet = row(text("[z]"), text("[x]"), number("0", "0"), text("n/a"), text("[z]"))
    ods = build_ods(tmp_path / "built.ods", {"BUS": sheet, "Notes": NOTES}).read_bytes()
    return make_data(tmp_path, {"SRC_o": ("bus.ods", ods)})


def marker(data: Path, cells: list[str], note: int = 2):
    params = {"source": "SRC_o", "sheet": "BUS", "cells": cells, "note": note}
    return run_recipe("marker", params, data, load_manifest(data), ("SRC_o",), "displayed")


def test_marker_cells_give_the_marker_and_cite_the_note(data: Path) -> None:
    outcome = marker(data, ["A1", "E1"])

    assert outcome.values == {"marker": "[z]", "note": 2, "note_text": "Split not possible."}
    assert outcome.kind == "marker"
    assert outcome.evidence == ("bus.ods, sheet BUS, cell A1", "bus.ods, sheet BUS, cell E1", "bus.ods, Notes, note 2")


def test_different_markers_are_all_named(data: Path) -> None:
    assert marker(data, ["A1", "B1", "E1"]).values["marker"] == "[z] and [x]"


def test_a_real_zero_is_not_a_marker(data: Path) -> None:
    with pytest.raises(DataError, match="bus.ods, sheet BUS, cell C1 holds the number 0, not a marker"):
        marker(data, ["A1", "C1"])


def test_other_text_is_not_a_marker(data: Path) -> None:
    with pytest.raises(DataError, match="bus.ods, sheet BUS, cell D1 shows 'n/a', not a marker"):
        marker(data, ["D1"])


@pytest.mark.parametrize("note", [3, 9], ids=["absent", "after-the-first-empty-row"])
def test_a_missing_note_is_an_error(data: Path, note: int) -> None:
    with pytest.raises(DataError, match=f"bus.ods has no note {note} in sheet Notes"):
        marker(data, ["A1"], note)


def test_notes_add_note_evidence_to_any_recipe(data: Path) -> None:
    # Review, 15.11.2026: Train evidence cites method notes, e.g. for a per-unit estimate.
    params = {"source": "SRC_o", "sheet": "BUS", "new": "C1", "old": "C1", "notes": [1, {"source": "SRC_o", "note": 2}]}
    outcome = run_recipe("difference", params, data, load_manifest(data), ("SRC_o",), "displayed")

    assert outcome.evidence == ("bus.ods, sheet BUS, cell C1", "bus.ods, Notes, note 1", "bus.ods, Notes, note 2")


def test_a_missing_extra_note_is_an_error(data: Path) -> None:
    params = {"source": "SRC_o", "sheet": "BUS", "new": "C1", "old": "C1", "notes": [3]}

    with pytest.raises(DataError, match="bus.ods has no note 3 in sheet Notes"):
        run_recipe("difference", params, data, load_manifest(data), ("SRC_o",), "displayed")


def test_rows_cite_the_header_rows_of_a_marker(data: Path) -> None:
    # Review, 15.11.2026: Train cites the row that explains the shorthand.
    params = {"source": "SRC_o", "sheet": "BUS", "cells": ["A1"], "note": 2, "rows": [1]}
    outcome = run_recipe("marker", params, data, load_manifest(data), ("SRC_o",), "displayed")

    assert outcome.evidence == ("bus.ods, sheet BUS, cell A1", "bus.ods, BUS row 1", "bus.ods, Notes, note 2")


def test_an_empty_cited_row_is_an_error(data: Path) -> None:
    params = {"source": "SRC_o", "sheet": "BUS", "cells": ["A1"], "note": 2, "rows": [5]}

    with pytest.raises(DataError, match="bus.ods, BUS row 5 is empty in column A"):
        run_recipe("marker", params, data, load_manifest(data), ("SRC_o",), "displayed")


def test_a_note_may_name_its_sheet(tmp_path: Path) -> None:
    # Review, 15.11.2026: note 5 is only on the sheet More, so the sheet field must be used.
    more = row(text("Note number"), text("Note text")) + row(text("5"), text("Fifth."))
    ods = build_ods(tmp_path / "more.ods", {"BUS": row(number("1", "1")), "Notes": NOTES, "More": more}).read_bytes()
    data = make_data(tmp_path, {"SRC_o": ("bus.ods", ods)})
    params = {"source": "SRC_o", "sheet": "BUS", "new": "A1", "old": "A1", "notes": [{"note": 5, "sheet": "More"}]}

    outcome = run_recipe("difference", params, data, load_manifest(data), ("SRC_o",), "displayed")

    assert outcome.evidence == ("bus.ods, sheet BUS, cell A1", "bus.ods, More, note 5")


def test_notes_that_are_not_a_list_are_a_spec_error(data: Path) -> None:
    # Review, 15.11.2026: this raised TypeError.
    params = {"source": "SRC_o", "sheet": "BUS", "cells": ["A1"], "note": 2, "notes": 1}

    with pytest.raises(SpecError, match="notes must be a list"):
        run_recipe("marker", params, data, load_manifest(data), ("SRC_o",), "displayed")
