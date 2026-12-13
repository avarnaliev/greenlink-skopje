from pathlib import Path

import pytest

from devfixtures import make_data, xlsx_bytes
from devset import SpecError, run_recipe
from genai_skopje.dataset import load_manifest
from test_sheets import build_xlsx

XLSX = {"source": "SRC_x", "sheet": "Data"}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return make_data(tmp_path, {"SRC_x": ("book.xlsx", xlsx_bytes(tmp_path))})


def largest(data: Path, items: dict, measure: str | None = None):
    params = XLSX | {"items": items} | ({"measure": measure} if measure else {})
    return run_recipe("largest", params, data, load_manifest(data), ("SRC_x",), "stored")


@pytest.mark.parametrize("measure, items, name, value", [
    (None, {"old": ["B2"], "new": ["C2"], "part": ["C3"]}, "new", 250.5),
    ("difference", {"total": ["C2", "B2"], "part": ["C3", "B3"]}, "total", 50.5),
    ("percent_change", {"total": ["C2", "B2"], "part": ["C3", "B3"]}, "part", 100.4),
], ids=["cells", "difference", "percent-change"])
def test_the_largest_named_item_wins(data: Path, measure: str | None, items: dict, name: str, value: float) -> None:
    outcome = largest(data, items, measure)

    assert outcome.values["name"] == name
    assert outcome.values["value"] == pytest.approx(value)
    assert outcome.kind == "largest"


def test_the_evidence_holds_every_compared_cell(data: Path) -> None:
    outcome = largest(data, {"total": ["C2", "B2"], "part": ["C3", "B3"]}, "difference")

    assert [e.rsplit(" ", 1)[1] for e in outcome.evidence] == ["C2", "B2", "C3", "B3"]


def test_a_tie_is_an_error_never_a_silent_pick(data: Path) -> None:
    with pytest.raises(SpecError, match="largest: a and b tie at 200"):
        largest(data, {"a": ["B2"], "b": ["B2"], "c": ["B3"]})


def test_a_tie_below_the_top_is_fine(data: Path) -> None:
    assert largest(data, {"a": ["B3"], "b": ["B3"], "c": ["C2"]}).values["name"] == "c"


def test_an_unknown_measure_is_refused(data: Path) -> None:
    with pytest.raises(SpecError, match="largest: unknown measure 'median'"):
        largest(data, {"a": ["B2"]}, "median")


def test_an_item_with_the_wrong_number_of_cells_is_refused(data: Path) -> None:
    with pytest.raises(SpecError, match="largest: item total needs 2 cell\\(s\\) for difference, not 1"):
        largest(data, {"total": ["C2"]}, "difference")


def test_largest_without_items_is_refused(data: Path) -> None:
    with pytest.raises(SpecError, match="largest needs at least one item to compare"):
        largest(data, {})


CLOSE = ('<row r="1"><c r="A1"><v>200</v></c><c r="B1"><v>200.004</v></c><c r="C1"><v>200.007</v></c>'
         '<c r="D1"><v>200.012</v></c></row>')


@pytest.fixture
def close(tmp_path: Path) -> Path:
    book = build_xlsx(tmp_path / "close.xlsx", {"Data": CLOSE}).read_bytes()
    return make_data(tmp_path, {"SRC_x": ("book.xlsx", book)})


@pytest.mark.parametrize("cells, decimals, winner", [
    (["A1", "B1"], None, None), (["A1", "C1"], None, "C1"), (["A1", "B1"], 3, "B1"), (["C1", "D1"], 2, None),
], ids=["200.00-and-200.00", "200.00-and-200.01", "200.000-and-200.004", "200.01-and-200.01"])
def test_a_tie_is_judged_at_the_displayed_decimals(close: Path, cells: list[str], decimals: int | None,
                                                   winner: str | None) -> None:
    # Review, 15.11.2026: values that look the same in the answer are a tie, whatever their last digits.
    params = XLSX | {"items": {cell: [cell] for cell in cells}} | ({"decimals": decimals} if decimals else {})
    run = lambda: run_recipe("largest", params, close, load_manifest(close), ("SRC_x",), "stored")  # noqa: E731
    if winner is None:
        with pytest.raises(SpecError, match="tie at"):
            run()
    else:
        assert run().values["name"] == winner


def test_items_given_as_a_list_are_refused(data: Path) -> None:
    # Review, 15.11.2026: this raised AttributeError.
    with pytest.raises(SpecError, match="largest: items must be a table of name = cells"):
        largest(data, [["B2"], ["C2"]])
