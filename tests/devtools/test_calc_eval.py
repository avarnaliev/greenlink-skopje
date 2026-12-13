"""The measurement of the operations on Train and dev: whether an operation over the gold places reproduces each
number of a reference answer, with the recipes as the oracle (#679, 19.11.2026)."""

import io
import json
import runpy
import sys
from pathlib import Path

import pytest

import calc_eval
from calc_eval import Op, Plan, build_operands, chain, link, matches, rendered, run_plan, winner_matches
from conftest import TRAIN_COLUMNS, question_row, write_csv
from devfixtures import hashed_data
from genai_skopje.config import ENV_VAR
from genai_skopje.locators import Cell, Column, Key
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.scoring import Number, Verdict
from genai_skopje.tools import (Cited, ColumnLabel, LookupResult, OperationResult, RowLabel, SheetBlock,
                                SheetCatalogue, SourceCatalogue, Subject, ToolError, ToolSettings, Value)
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.scalar import scalar_executors
from test_sheets import build_xlsx
from toolfakes import FAKE_MODULE, install

CELLS = {"source": "SRC_b", "sheet": "Data"}


# Which operations reproduce a value of a recipe.

@pytest.mark.parametrize("recipe, params, name, expected", [
    ("difference", CELLS | {"new": "C2", "old": "B2"}, "difference",
     Plan({"new": ("cell", "SRC_b", "Data", "C2"), "old": ("cell", "SRC_b", "Data", "B2")},
          (Op("r", "difference", ("new", "old")),))),
    ("percent_change", CELLS | {"new": "C2", "old": "B2"}, "percent",
     Plan({"new": ("cell", "SRC_b", "Data", "C2"), "old": ("cell", "SRC_b", "Data", "B2")},
          (Op("r", "percent_change", ("new", "old")),))),
    ("per_unit", CELLS | {"total": {"source": "SRC_c", "sheet": "K", "cell": "e29"}, "count": "P29", "scale": 1000},
     "per_unit", Plan({"total": ("cell", "SRC_c", "K", "E29"), "count": ("cell", "SRC_b", "Data", "P29")},
                      (Op("r", "per_unit", ("total", "count")),), 1000)),
    ("difference", CELLS | {"new": "C2", "old": "B2"}, "new", "lookup_only"),
    ("difference", CELLS | {"new": "C2", "old": "B2"}, "other", "no_operation"),
    ("pp_difference", CELLS | {"part_a": "A1", "whole_a": "A2", "part_b": "B1", "whole_b": "B2"}, "share_b",
     Plan({"part_b": ("cell", "SRC_b", "Data", "B1"), "whole_b": ("cell", "SRC_b", "Data", "B2")},
          (Op("b", "share", ("part_b", "whole_b")),))),
    ("pp_difference", CELLS | {"part_a": "A1", "whole_a": "A2", "part_b": "B1", "whole_b": "B2"}, "pp",
     Plan({"part_a": ("cell", "SRC_b", "Data", "A1"), "whole_a": ("cell", "SRC_b", "Data", "A2"),
           "part_b": ("cell", "SRC_b", "Data", "B1"), "whole_b": ("cell", "SRC_b", "Data", "B2")},
          (Op("a", "share", ("part_a", "whole_a")), Op("b", "share", ("part_b", "whole_b")),
           Op("r", "pp_difference", ("a", "b"))))),
    ("largest", CELLS | {"items": {"X": ["B2"], "Y": ["C2"]}}, "value",
     Plan({"X.value": ("cell", "SRC_b", "Data", "B2"), "Y.value": ("cell", "SRC_b", "Data", "C2")},
          (Op("r", "largest", ("X.value", "Y.value")),))),
    ("largest", CELLS | {"measure": "difference", "items": {"X": ["C2", "B2"], "Y": ["C3", "B3"]}}, "value",
     Plan({"X.new": ("cell", "SRC_b", "Data", "C2"), "X.old": ("cell", "SRC_b", "Data", "B2"),
           "Y.new": ("cell", "SRC_b", "Data", "C3"), "Y.old": ("cell", "SRC_b", "Data", "B3")},
          (Op("m1", "difference", ("X.new", "X.old")), Op("m2", "difference", ("Y.new", "Y.old")),
           Op("r", "largest", ("m1", "m2"))))),
    ("pp_difference", CELLS | {"part_a": "A1", "whole_a": "A2", "part_b": "B1", "whole_b": "B2"}, "x",
     "no_operation"),
    ("largest", CELLS | {"items": {"X": ["B2"]}}, "name", "no_operation"),
    ("date", {"source": "SRC_t", "key": "TPO1", "start": "made", "end": "done"}, "days",
     Plan({"start": ("field", "SRC_t", "reference", "TPO1", "made"),
           "end": ("field", "SRC_t", "reference", "TPO1", "done")}, (Op("r", "days_between", ("start", "end")),))),
    ("date", {"source": "SRC_t", "key": "TPO1", "start": "made", "end": "done"}, "start_text", "lookup_only"),
    ("area", {"source": "SRC_g", "reference": "1/A1"}, "hectares",
     Plan({"geometry": ("geometry", "SRC_g", "reference", "1/A1")}, (Op("r", "area", ("geometry",), "ha"),))),
    ("set", {"a": {"source": "SRC_t", "key": "reference"}, "b": {"source": "SRC_g", "key": "ref"}}, "n_only_b",
     Plan({"a": ("column", "SRC_t", "reference"), "b": ("column", "SRC_g", "ref")},
          (Op("o", "only_in_first", ("b", "a")), Op("r", "count", ("o",))))),
    ("set", {"a": {"source": "SRC_t", "key": "reference"}, "b": {"source": "SRC_g", "key": "ref"}}, "nulls_a",
     Plan({"a": ("column", "SRC_t", "reference"), "b": ("column", "SRC_g", "ref")}, (Op("r", "blank", ("a",)),))),
    ("set", {"a": {"source": "SRC_t", "key": "reference"}, "b": {"source": "SRC_g", "key": "ref"}},
     "n_duplicates_a", Plan({"a": ("column", "SRC_t", "reference"), "b": ("column", "SRC_g", "ref")},
                            (Op("o", "duplicates", ("a",)), Op("r", "count", ("o",))))),
    ("set", {"a": {"source": "SRC_t", "key": "reference"}, "b": {"source": "SRC_g", "key": "ref"}}, "count_b",
     Plan({"a": ("column", "SRC_t", "reference"), "b": ("column", "SRC_g", "ref")}, (Op("r", "count", ("b",)),))),
    ("set", {"a": {"source": "SRC_t", "key": "reference"}, "b": {"source": "SRC_g", "key": "ref"}}, "only_a",
     "no_operation"),
    ("marker", CELLS | {"cells": ["C26"], "note": 4}, "note", "lookup_only"),
    ("unknown", {}, "x", "no_operation"),
])
def test_each_recipe_value_has_its_operations(recipe: str, params: dict, name: str, expected: object) -> None:
    assert chain(recipe, params, name) == expected


# Which value of the oracle each number of the answer is.

def test_the_numbers_of_the_answer_link_to_the_rendered_values_of_the_oracle() -> None:
    found = rendered({"difference": 50.5, "old": 200.0, "name": "X"},
                     ["It rose by {difference:+,.2f} GWh from {old:,.2f}", "{name}", "{missing}"])

    assert found == [("difference", "+50.50"), ("old", "200.00"), ("name", "X")]
    assert link([Verdict("yes"), Number(50.5, 2, True), Number(200.0, 2), Number(7.0, 0)], found) == \
        ["difference", "old", None]


def test_a_number_matches_at_its_decimals_with_its_sign_when_it_has_one() -> None:
    assert matches(50.504, Number(50.5, 2))
    assert not matches(50.506, Number(50.5, 2))
    assert matches(-50.5, Number(50.5, 2))
    assert matches(-50.5, Number(-50.5, 2, True))
    assert not matches(50.5, Number(-50.5, 2, True))
    assert not matches(True, Number(1.0, 0))
    assert not matches("x", Number(1.0, 0))
    assert matches(35, Number(35.0, 0))


# Running the operations.

def number(step, operands, value: float, name: str) -> OperationResult:
    return OperationResult(step.id, name, value, "number", "", ())


def stored(operand) -> float:
    return operand.values[0].stored if isinstance(operand, LookupResult) else operand.value


OPERATIONS = {
    "difference": lambda step, ops, values: number(step, ops, stored(ops[0]) - stored(ops[1]), "difference"),
    "share": lambda step, ops, values: number(step, ops, 100 * stored(ops[0]) / stored(ops[1]), "share"),
    "pp_difference": lambda step, ops, values: ToolError("divide_by_zero", 3, "args"),
}
PP = Plan({}, (Op("a", "share", ("x", "y")), Op("r", "pp_difference", ("a", "a"))))


def test_a_plan_runs_its_operations_in_order() -> None:
    operands = {"x": OperationResult("x", "sum", 1.0, "number", "", ()),
                "y": OperationResult("y", "sum", 4.0, "number", "", ())}

    reason, result = run_plan(Plan({}, (Op("r", "difference", ("x", "y")),)), operands, OPERATIONS, "stored")
    assert (reason, result.value) == ("ok", -3.0)
    assert run_plan(PP, operands, OPERATIONS, "stored") == ("tool_error:divide_by_zero", None)
    assert run_plan(PP, operands, {"share": OPERATIONS["share"]}, "stored") == ("not_available:pp_difference", None)
    assert run_plan(PP, operands, {"share": lambda step, ops, values: 1 / 0}, "stored") == \
        ("crash:ZeroDivisionError", None)


def test_every_operation_gets_the_value_mode_of_the_case() -> None:
    modes: list = []
    record = {"difference": lambda step, ops, values: modes.append(values) or number(step, ops, 1.0, "difference")}
    operands = {"x": OperationResult("x", "sum", 1.0, "number", "", ()),
                "y": OperationResult("y", "sum", 4.0, "number", "", ())}

    run_plan(Plan({}, (Op("r", "difference", ("x", "y")), Op("s", "difference", ("r", "x")))), operands, record,
             "shown")

    assert modes == ["shown", "shown"]


def cell_value(ref: str) -> Value:
    return Value("number", 1.0, "1", "", Subject("SRC_b", "Data"), Cited("SRC_b", Cell("Data", ref), "1"))


def test_the_winner_must_be_the_winning_item() -> None:
    computed = OperationResult("m2", "difference", 5.0, "number", "",
                               (Cited("SRC_b", Cell("Data", "C3"), "x"), Cited("SRC_b", Cell("Data", "B3"), "y")))

    assert winner_matches(cell_value("C2"), {Cell("Data", "C2")})
    assert not winner_matches(cell_value("B2"), {Cell("Data", "C2")})
    assert winner_matches(computed, {Cell("Data", "C3"), Cell("Data", "B3")})
    assert not winner_matches(computed, {Cell("Data", "C2"), Cell("Data", "B2")})
    mixed = OperationResult("m2", "difference", 5.0, "number", "",
                            (Cited("SRC_b", Cell("Data", "C3"), "x"), Cited("SRC_b", Cell("Data", "B2"), "y")))
    assert not winner_matches(mixed, {Cell("Data", "C3"), Cell("Data", "B3")})
    assert not winner_matches(None, {Cell("Data", "C2")})


def test_a_largest_result_is_judged_by_its_value_and_its_winner(data: Path) -> None:
    params = {"source": "SRC_b", "sheet": "Data", "items": {"X": ["B2"], "Y": ["C2"]}}

    def largest(pick: str):
        return {"largest": lambda step, ops, values: OperationResult(
            step.id, "largest", 250.5, "number", "", (), winner=cell_value(pick))}

    right = calc_eval._outcome("q1", Number(250.5, 2), "largest", params, "value", data, manifest(data),
                               largest("C2"), "stored", "Y")
    wrong = calc_eval._outcome("q1", Number(250.5, 2), "largest", params, "value", data, manifest(data),
                               largest("B2"), "stored", "Y")

    assert (right.reason, wrong.reason) == ("ok", "wrong_winner")


# Gold operands, read from the sources here.

def cells(row_number: int, *values: object) -> str:
    out = "".join(f'<c r="{column}{row_number}"><v>{value}</v></c>' if isinstance(value, (int, float)) else
                  f'<c r="{column}{row_number}" t="inlineStr"><is><t>{value}</t></is></c>'
                  for column, value in zip("ABCD", values))
    return f'<row r="{row_number}">{out}</row>'


SQUARE = [[-2.900, 53.400], [-2.899, 53.400], [-2.899, 53.401], [-2.900, 53.401], [-2.900, 53.400]]
ZONES = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "properties": {"reference": "1/A1"}, "geometry": {"type": "Polygon", "coordinates": [SQUARE]}}]}
TREES = b"reference,made,done\nTPO1,2018-04-20,2018-05-25\nTPO2,,\nTPO2,,\n"


@pytest.fixture
def data(tmp_path: Path) -> Path:
    book = build_xlsx(tmp_path / "b.xlsx", {"Data": cells(2, "Total", 200, 250.5, "[z]")}).read_bytes()
    return hashed_data(tmp_path, {"SRC_b": ("book.xlsx", book, "Train"), "SRC_t": ("trees.csv", TREES, "Train"),
                                  "SRC_g": ("zones.geojson", json.dumps(ZONES).encode(), "Train")})


def manifest(data: Path) -> dict:
    from genai_skopje.dataset import load_manifest
    return load_manifest(data)


def test_gold_operands_are_read_from_the_sources(data: Path) -> None:
    plan = Plan({"new": ("cell", "SRC_b", "Data", "C2"), "start": ("field", "SRC_t", "reference", "TPO1", "made"),
                 "zone": ("geometry", "SRC_g", "reference", "1/A1"), "keys": ("column", "SRC_t", "reference")}, ())

    found = build_operands(plan, data, manifest(data))

    assert found["new"].values[0].stored == 250.5 and found["new"].values[0].cited.locator == Cell("Data", "C2")
    assert found["start"].values[0].stored == "2018-04-20"
    assert found["start"].values[0].cited.locator == Key("reference", "TPO1")
    assert found["zone"].values[0].geometry.crs == "EPSG:4326"
    assert found["zone"].values[0].cited.locator == Key("properties.reference", "1/A1")
    assert found["keys"].series.values == ("TPO1", "TPO2", "TPO2")
    assert found["keys"].series.cited.locator == Column("reference")


@pytest.mark.parametrize("spec, reason", [(("cell", "SRC_b", "Data", "D2"), "not_a_number"),
                                          (("field", "SRC_t", "reference", "TPO2", "made"), "oracle_error"),
                                          (("geometry", "SRC_g", "reference", "9/Z9"), "oracle_error"),
                                          (("column", "SRC_t", "species"), "oracle_error")])
def test_an_operand_that_cannot_be_read_is_a_reason(data: Path, spec: tuple, reason: str) -> None:
    assert build_operands(Plan({"x": spec}, ()), data, manifest(data)) == reason


def test_a_computed_number_whose_operand_cannot_be_read_names_the_reason(data: Path) -> None:
    params = {"source": "SRC_b", "sheet": "Data", "new": "D2", "old": "B2"}

    found = calc_eval._outcome("q1", Number(1.0, 0), "difference", params, "difference", data, manifest(data), {},
                               "stored")

    assert found == calc_eval.Outcome("q1", Number(1.0, 0), "computed", "difference", "not_a_number")


# The tool.

def dev_row(qid: str, answer: str, evidence: list[str]) -> dict:
    return question_row(qid, ["SRC_b"], case="case-e") | {"Question": f"How much did it change ({qid})?",
                                                          "Answer": answer, "Evidence": json.dumps(evidence)}


@pytest.fixture
def folders(data: Path, tmp_path: Path) -> tuple[Path, Path, Path]:
    write_csv(data / "Train.csv", TRAIN_COLUMNS, [dev_row("t1", "It rose by 50.50, from 200.00.",
                                                          ["book.xlsx, sheet Data, cell C2"])])
    dev = tmp_path / "dev"
    dev.mkdir()
    write_csv(dev / "dev.csv", TRAIN_COLUMNS, [
        dev_row("d1", "It changed by +50.50 GWh, or 25.25%. Seven.", ["book.xlsx, sheet Data, cell C2"])])
    (dev / "questions.toml").write_text(
        '[cases."case-e"]\nvalues = "stored"\n[[question]]\nid = "d1"\nrecipe = "difference"\n'
        'params = { source = "SRC_b", sheet = "Data", new = "C2", old = "B2" }\n'
        'answer = "It changed by {difference:+,.2f} GWh, or 25.25%. Seven."\n', encoding="utf-8")
    train = tmp_path / "train_recipes.toml"
    train.write_text('[modes]\n"case-e" = "stored"\n[[example]]\nid = "t1"\n[[example.run]]\nrecipe = "difference"\n'
                     'params = { source = "SRC_b", sheet = "Data", new = "C2", old = "B2" }\n'
                     'shown = ["{difference:.2f}", "{old:.2f}"]\n[[example]]\nid = "t9"\n[[example.run]]\n'
                     'recipe = "difference"\nparams = { source = "SRC_b", sheet = "Data", new = "D2", old = "B2" }\n'
                     'shown = []\n', encoding="utf-8")
    return data, dev, train


def run_tool(folders: tuple[Path, Path, Path], *args: str, modules: tuple[str, ...] = ()) -> tuple[int, str]:
    data, dev, train = folders
    out = io.StringIO()
    code = calc_eval.main([*args, "--train-recipes", str(train)], {ENV_VAR: str(data)}, data / "absent.toml", out,
                          dev, modules)
    return code, out.getvalue()


def test_without_operations_every_computed_number_is_not_available(folders: tuple[Path, Path, Path]) -> None:
    code, output = run_tool(folders, "--show")

    assert code == 0, output
    assert "Calc on train + dev: 2 questions, 4 numbers: computed 2, read 1, no oracle 1, oracle errors 0; " \
           "operations not_available." in output
    assert "difference" in output and "0/2" in output
    assert "Overall: reproduced 0 of 2 computed numbers." in output
    assert "d1 25.25: no_oracle" in output
    assert "t1 50.5 difference: not_available:difference" in output
    assert "per_unit scale (operands read): A4 units 0, oracle 0.\n" in output


def test_with_operations_it_counts_the_reproduced_numbers(folders: tuple[Path, Path, Path],
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list = []
    modules = install(monkeypatch, executors={"difference": OPERATIONS["difference"]}, seen=seen)

    code, output = run_tool(folders, modules=modules)

    assert code == 0, output
    assert "operations difference." in output
    assert "Overall: reproduced 2 of 2 computed numbers." in output
    assert isinstance(seen[0].index, IndexStore) and isinstance(seen[0].tool_settings, ToolSettings)
    assert set(seen[0].sources) == {"SRC_b"}


def test_a_wrong_result_is_a_wrong_value(folders: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    modules = install(monkeypatch, executors={"difference": lambda step, ops, values: number(step, ops, 1.0,
                                                                                            "difference")})

    code, output = run_tool(folders, "--show", modules=modules)

    assert code == 0, output
    assert "d1 50.5 difference: wrong_value" in output


def test_an_oracle_that_fails_is_counted(folders: tuple[Path, Path, Path]) -> None:
    data, dev, train = folders
    (dev / "questions.toml").write_text((dev / "questions.toml").read_text(encoding="utf-8").replace('"C2"', '"D2"'),
                                        encoding="utf-8")

    code, output = run_tool(folders, "--show")

    assert code == 0, output
    assert "oracle errors 2" in output and "d1 50.5: oracle_error" in output


# The scale of per_unit: from the units of A4 when the catalogue shows both operands' units, else from the oracle.

UNITS_BOOK = SourceCatalogue("S1", "SRC_b", "book.xlsx", "workbook", (SheetCatalogue("Data", "", 7, (
    SheetBlock((2,), "", (ColumnLabel("B", ("2023",), "kWh per resident"), ColumnLabel("C", ("2024",))),
               (RowLabel(3, "Total"),), "GWh"),
    SheetBlock((6,), "", (ColumnLabel("B", ("2023",)),), (RowLabel(7, "Total"),)))),))


@pytest.mark.parametrize("sheet, ref, unit", [("Data", "B3", "kWh per resident"), ("Data", "C3", "GWh"),
                                              ("Data", "D3", "GWh"), ("Data", "B7", ""), ("Data", "B1", ""),
                                              ("Other", "B3", "")])
def test_the_unit_of_a_cell_is_its_column_unit_else_its_block_unit(sheet: str, ref: str, unit: str) -> None:
    assert calc_eval.cell_unit(UNITS_BOOK, sheet, ref) == unit


# 250.5 GWh over 200 kWh per resident is 1,252,500 residents: the oracle's scale is a million.
PER_UNIT = ('[cases."case-e"]\nvalues = "stored"\n[[question]]\nid = "d2"\nrecipe = "per_unit"\n'
            'params = { source = "SRC_b", sheet = "Data", total = "C2", count = "B2", scale = 1000000 }\n'
            'answer = "About {per_unit:,.0f} residents."\n')
SCALAR = "genai_skopje.tools.scalar"


@pytest.fixture
def per_unit(folders: tuple[Path, Path, Path]) -> tuple[Path, Path, Path]:
    data, dev, train = folders
    write_csv(dev / "dev.csv", TRAIN_COLUMNS, [dev_row("d2", "About 1,252,500 residents.",
                                                      ["book.xlsx, sheet Data, cell C2"])])
    (dev / "questions.toml").write_text(PER_UNIT, encoding="utf-8")
    return folders


def workbook(units: dict[str, str], seen: list):
    """A catalogue provider whose sheet Data shows these units of its columns; it keeps every source it is asked."""
    def catalogue(source, alias: str) -> SourceCatalogue:
        seen.append(source.source_id)
        columns = tuple(ColumnLabel(letters, ("2024",), unit) for letters, unit in units.items())
        return SourceCatalogue(alias, source.source_id, source.original_file, "workbook", (SheetCatalogue(
            "Data", "", 2, (SheetBlock((1,), "", columns, (RowLabel(2, "Total"),)),)),))
    return catalogue


def with_catalogue(monkeypatch: pytest.MonkeyPatch, provider, **kwargs: object) -> tuple[str, ...]:
    """The fake tools with a catalogue provider that, as the catalogue package (A1), is not available without the
    run's index store."""
    modules = install(monkeypatch, **kwargs)
    monkeypatch.setattr(sys.modules[FAKE_MODULE], "make_catalogue",
                        lambda context: provider if context.index is not None else None, raising=False)
    return modules


def test_per_unit_takes_its_scale_from_the_units_of_the_catalogue(per_unit: tuple[Path, Path, Path],
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    real = scalar_executors(load_tool_settings())["per_unit"]
    units: list = []
    seen: list = []

    def spy(step, operands, values):
        units.append(tuple(operand.values[0].unit for operand in operands))
        return real(step, operands, values)

    modules = with_catalogue(monkeypatch, workbook({"B": "kWh per resident", "C": "GWh"}, seen),
                             executors={"per_unit": spy})

    code, output = run_tool(per_unit, "--show", modules=modules)

    assert code == 0, output
    assert units == [("GWh", "kWh per resident")]
    assert seen == ["SRC_b"]
    assert "  per_unit        1/1" in output
    assert "per_unit scale (operands read): A4 units 1, oracle 0.\n" in output


def test_without_a_catalogue_per_unit_keeps_the_oracle_scale(per_unit: tuple[Path, Path, Path]) -> None:
    code, output = run_tool(per_unit, "--show", modules=(SCALAR,))

    assert code == 0, output
    assert "  per_unit        1/1" in output
    assert "per_unit scale (operands read): A4 units 0, oracle 1 (no catalogue in the toolset 1).\n" in output


def test_a_unit_missing_in_the_catalogue_keeps_the_oracle_scale(per_unit: tuple[Path, Path, Path],
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    modules = with_catalogue(monkeypatch, workbook({"B": "", "C": "GWh"}, [])) + (SCALAR,)

    code, output = run_tool(per_unit, "--show", modules=modules)

    assert code == 0, output
    assert "  per_unit        1/1" in output
    assert "per_unit scale (operands read): A4 units 0, oracle 1 (no unit in the catalogue 1).\n" in output


def test_an_unreadable_catalogue_keeps_the_oracle_scale(per_unit: tuple[Path, Path, Path],
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    def unreadable(source, alias: str) -> SourceCatalogue:
        return SourceCatalogue(alias, source.source_id, source.original_file, "unreadable", problem="damaged")

    modules = with_catalogue(monkeypatch, unreadable) + (SCALAR,)

    code, output = run_tool(per_unit, "--show", modules=modules)

    assert code == 0, output
    assert "  per_unit        1/1" in output
    assert "per_unit scale (operands read): A4 units 0, oracle 1 (no unit in the catalogue 1).\n" in output


def test_a_unit_that_a4_does_not_know_is_its_error(per_unit: tuple[Path, Path, Path],
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    modules = with_catalogue(monkeypatch, workbook({"B": "furlongs", "C": "GWh"}, [])) + (SCALAR,)

    code, output = run_tool(per_unit, "--show", modules=modules)

    assert code == 0, output
    assert "per_unit: tool_error:unknown_unit" in output
    assert "per_unit scale (operands read): A4 units 1, oracle 0.\n" in output


def test_a_missing_data_folder_exits_with_2(folders: tuple[Path, Path, Path]) -> None:
    out = io.StringIO()

    assert calc_eval.main([], {}, folders[0] / "absent.toml", out, folders[1]) == 2
    assert out.getvalue().startswith("Error: ")


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["calc_eval.py"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(calc_eval.__file__)), run_name="__main__")

    assert exit_info.value.code == 2
