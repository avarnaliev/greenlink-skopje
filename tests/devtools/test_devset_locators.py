from pathlib import Path

import pytest

from devfixtures import make_data, xlsx_bytes
from devset import locator_problem
from genai_skopje.dataset import load_manifest
from genai_skopje.sources import source_path
from test_devset_marker import NOTES, row
from test_devset_sets import geojson_bytes, gpkg_bytes
from test_sheets import build_ods, text


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    ods = build_ods(tmp_path / "built.ods", {"BUS": row(text("x")), "Notes": NOTES}).read_bytes()
    data = make_data(tmp_path, {"SRC_x": ("book.xlsx", xlsx_bytes(tmp_path)), "SRC_o": ("bus.ods", ods),
                                "SRC_c": ("register.csv",
                                          b"reference,made_date\nTPO1,2018-04-20\nPlot row 3,2018-01-01\n"),
                                "SRC_g": ("zones.geojson", geojson_bytes(["1/A1"])),
                                "SRC_p": ("trees.gpkg", gpkg_bytes(tmp_path, ["A"]))})
    manifest = load_manifest(data)
    return {s.original_file: source_path(data, s) for s in manifest.values()}


@pytest.mark.parametrize("item", [
    "book.xlsx, sheet Data, cell C2", "book.xlsx, sheet Data, cell A4", "bus.ods, sheet BUS, cell A1",
    "bus.ods, Notes, note 2", "register.csv, reference=TPO1", "zones.geojson, properties.reference=1/A1",
    "register.csv, made_date column", "zones.geojson, properties.reference column",
    "trees.gpkg, trees.reference column", "trees.gpkg, *.reference column", "bus.ods, BUS row 1",
    "register.csv, reference=Plot row 3",
], ids=["xlsx-number", "xlsx-text", "ods-cell", "note", "csv-key", "geojson-key", "csv-column", "geojson-column",
        "gpkg-column", "gpkg-only-feature-table", "row", "key-value-ending-in-row-n"])
def test_an_existing_locator_has_no_problem(files: dict[str, Path], item: str) -> None:
    assert locator_problem(item, files) is None


@pytest.mark.parametrize("item, problem", [
    ("book.xlsx, sheet Data, cell E2", "the cell is empty"),
    ("bus.ods, sheet BUS, cell B1", "the cell is empty"),
    ("book.xlsx, sheet Other, cell A1", "book.xlsx has no sheet 'Other'"),
    ("bus.ods, Notes, note 7", "bus.ods has no note 7 in sheet Notes"),
    ("register.csv, reference=TPO9", "no record has reference=TPO9"),
    ("zones.geojson, properties.reference=9/A9", "no record has properties.reference=9/A9"),
    ("zones.geojson, reference=1/A1", "no record has reference=1/A1"),
    ("register.csv, confirmed_date column", "register.csv has no column confirmed_date"),
    ("zones.geojson, properties.name column", "zones.geojson has no column properties.name"),
    ("zones.geojson, name column", "zones.geojson has no column name"),
    ("trees.gpkg, trees.name column", "trees.gpkg has no column trees.name"),
    ("bus.ods, BUS row 2", "bus.ods, BUS row 2 is empty in column A"),
    ("register.csv, chapter 3", "unknown locator form"),
    ("plan.pdf, page 3", "names no file of the question"),
], ids=["xlsx-empty", "ods-empty", "no-sheet", "no-note", "csv-key", "geojson-key", "geojson-key-without-prefix",
        "csv-column", "geojson-column", "geojson-column-without-prefix", "gpkg-column", "empty-row", "unknown-form",
        "unknown-file"])
def test_a_locator_that_does_not_resolve_is_a_problem(files: dict[str, Path], item: str, problem: str) -> None:
    assert problem in locator_problem(item, files)
