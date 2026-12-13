from pathlib import Path

import pytest

from devfixtures import make_data, xlsx_bytes
from devset import SpecError, run_recipe
from genai_skopje.dataset import DataError, load_manifest
from test_sheets import build_ods, number, text

# Row 1: stored decimals behind displayed whole numbers, a real zero, a marker, an empty cell, a decimal, two
# displayed negatives and a displayed percentage.
ODS_ROW = (f'<table:table-row>{number("2197.786", "2,198")}{number("1821.4", "1,821")}{number("0", "0")}'
           f'{text("[z]")}<table:table-cell/>{number("22.3038", "22.3")}{number("-5.2", "-5")}'
           f'{number("-1234.46", "-1,234.5")}{number("0.25", "25%", "percentage")}</table:table-row>')


@pytest.fixture
def data(tmp_path: Path) -> Path:
    ods = build_ods(tmp_path / "built.ods", {"BUS": ODS_ROW}).read_bytes()
    return make_data(tmp_path, {"SRC_x": ("book.xlsx", xlsx_bytes(tmp_path)), "SRC_o": ("bus.ods", ods)})


def run(data: Path, recipe: str, params: dict, mode: str | None = "stored"):
    return run_recipe(recipe, params, data, load_manifest(data), ("SRC_x", "SRC_o"), mode)


XLSX = {"source": "SRC_x", "sheet": "Data"}
ODS = {"source": "SRC_o", "sheet": "BUS"}


@pytest.mark.parametrize("recipe, params, name, value", [
    ("difference", {"new": "C2", "old": "B2"}, "difference", 50.5),
    ("percent_change", {"new": "C2", "old": "B2"}, "percent", 25.25),
    ("share", {"part": "C3", "whole": "C2"}, "share", 40.0),
    ("ratio_to_base", {"value": "C2", "base": "B2"}, "ratio", 125.25),
    ("per_unit", {"total": "C2", "count": "B2"}, "per_unit", 1.2525),
    ("per_unit", {"total": "C2", "count": "B2", "scale": 1000}, "per_unit", 1252.5),
], ids=["difference", "percent-change", "share", "ratio-to-base", "per-unit", "per-unit-scaled"])
def test_each_cell_recipe_computes_its_value(data: Path, recipe: str, params: dict, name: str, value: float) -> None:
    outcome = run(data, recipe, XLSX | params)

    assert outcome.values[name] == pytest.approx(value)
    assert outcome.kind == recipe


def test_the_cells_read_are_values_and_evidence(data: Path) -> None:
    outcome = run(data, "difference", XLSX | {"new": "C2", "old": "B2"})

    assert (outcome.values["new"], outcome.values["old"]) == (250.5, 200.0)
    assert outcome.evidence == ("book.xlsx, sheet Data, cell C2", "book.xlsx, sheet Data, cell B2")
    assert outcome.raw == ("book.xlsx, sheet Data, cell C2: stored 250.5, displayed None",
                           "book.xlsx, sheet Data, cell B2: stored 200.0, displayed None")


def test_percentage_point_difference(data: Path) -> None:
    outcome = run(data, "pp_difference", XLSX | {"part_a": "C3", "whole_a": "C2", "part_b": "B3", "whole_b": "B2"})

    assert outcome.values["share_a"] == pytest.approx(40.0)
    assert outcome.values["share_b"] == pytest.approx(25.0)
    assert outcome.values["pp"] == pytest.approx(15.0)


@pytest.mark.parametrize("mode, value", [("stored", 2197.786 - 1821.4), ("displayed", 377.0)])
def test_the_value_mode_picks_stored_or_displayed_numbers(data: Path, mode: str, value: float) -> None:
    assert run(data, "difference", ODS | {"new": "A1", "old": "B1"}, mode).values["difference"] == pytest.approx(value)


def test_a_cell_may_name_its_own_source_and_sheet(data: Path) -> None:
    params = XLSX | {"total": {"source": "SRC_o", "sheet": "BUS", "cell": "F1"}, "count": "C2", "scale": 1000}
    outcome = run(data, "per_unit", params)

    assert outcome.values["per_unit"] == pytest.approx(22.3038 * 1000 / 250.5)
    assert outcome.evidence == ("bus.ods, sheet BUS, cell F1", "book.xlsx, sheet Data, cell C2")


@pytest.mark.parametrize("recipe, params", [
    ("percent_change", {"new": "A1", "old": "C1"}), ("share", {"part": "A1", "whole": "C1"}),
    ("ratio_to_base", {"value": "A1", "base": "C1"}), ("per_unit", {"total": "A1", "count": "C1"}),
    ("pp_difference", {"part_a": "A1", "whole_a": "A1", "part_b": "A1", "whole_b": "C1"}),
])
def test_division_by_zero_is_an_error(data: Path, recipe: str, params: dict) -> None:
    with pytest.raises(DataError, match=f"recipe {recipe} divides by zero"):
        run(data, recipe, ODS | params, "displayed")


@pytest.mark.parametrize("mode, cell, shown", [("displayed", "D1", "'\\[z\\]'"), ("displayed", "E1", "''"),
                                               ("stored", "D1", "'\\[z\\]'")])
def test_a_cell_without_a_number_is_an_error(data: Path, mode: str, cell: str, shown: str) -> None:
    with pytest.raises(DataError, match=f"bus.ods, sheet BUS, cell {cell} shows {shown}, not a number"):
        run(data, "difference", ODS | {"new": cell, "old": "A1"}, mode)


def test_xlsx_text_is_not_a_number(data: Path) -> None:
    with pytest.raises(DataError, match="book.xlsx, sheet Data, cell A4 shows 'Total', not a number"):
        run(data, "difference", XLSX | {"new": "A4", "old": "B2"})


def test_displayed_values_need_an_ods_workbook(data: Path) -> None:
    with pytest.raises(SpecError, match="book.xlsx: displayed values are read from .ods workbooks only"):
        run(data, "difference", XLSX | {"new": "C2", "old": "B2"}, "displayed")


def test_a_cell_recipe_needs_the_case_value_mode(data: Path) -> None:
    with pytest.raises(SpecError, match="no values mode \\(stored or displayed\\)"):
        run(data, "difference", XLSX | {"new": "C2", "old": "B2"}, None)


def test_a_malformed_cell_reference_is_a_spec_error(data: Path) -> None:
    with pytest.raises(SpecError, match="'C0' is not a single cell reference"):
        run(data, "difference", XLSX | {"new": "C0", "old": "B2"})


def test_displayed_negative_numbers_are_read(data: Path) -> None:
    # Review, 15.11.2026: "-5" and "-1,234.5" are numbers as shown.
    outcome = run(data, "difference", ODS | {"new": "G1", "old": "H1"}, "displayed")

    assert (outcome.values["new"], outcome.values["old"]) == (-5.0, -1234.5)


def test_a_displayed_percentage_is_not_a_number(data: Path) -> None:
    with pytest.raises(DataError, match="bus.ods, sheet BUS, cell I1 shows '25%', not a number"):
        run(data, "difference", ODS | {"new": "I1", "old": "A1"}, "displayed")
