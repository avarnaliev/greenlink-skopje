"""The measurement of the operations on Train and dev (B2, #679, 19.11.2026).

    python dev/tools/calc_eval.py [--holdout] [--show] [--train-recipes FILE]

For every number of a reference answer (scoring.answer_elements, fair mode), the oracle says which value it is: the
recipes of the question (tests/devtools/train_recipes.toml for Train, dev/questions.toml for dev) run over the
sources, and a number is linked to the value whose rendered text (the recipe's "shown" formats, or the answer
template of a dev question) gives it at its decimals (link). A linked value is:

- computed: chain names the operations of the contract (#678) that give it, over gold operands read here from the
  sources with the dev readers, never through the lookup tools (build_operands); run_plan runs them through the
  OperationExecutors of the tool packages (A4 to A6), and the result must give the number at its decimals, with its
  sign when the answer gives one (matches);
- read: a value of a cell, record or note, which lookup_eval measures;
- no_oracle: no recipe value gives it; oracle_error: the recipe itself failed.

A missing operation is not_available, an executor's error its kind, a crash its class, a wrong result wrong_value,
and a largest or smallest whose winner is not the winning item of the oracle wrong_winner. The operations come from
the tool packages through load_toolset (#678), made with a ToolContext of the config's settings and the IndexStore
this tool opens for the run, which the catalogue (A1) needs (review round 1, 20.11.2026); every operation gets the
case's value mode ("displayed" is the contract's "shown"). The scale of per_unit comes from the units of A4 (#686)
when the toolset's catalogue (A1) shows the unit of both cell operands (the column's, else the block's; each source's
catalogue built once per run): the gold values carry them and the executor applies A4's dictionary. Otherwise the
oracle's scale stays, for no_catalogue (the toolset has none) or no_unit (an operand without one, an unreadable
source's catalogue included). The report counts both over the per_unit numbers whose operands were read (decision of
20.11.2026); a catalogue provider that raises stops the run, as in lookup_eval.
Prints, per operation and overall, the computed numbers reproduced; --show adds every miss with its reason. The
default run reads Train.csv and dev.csv; --holdout reads holdout.csv only. No model is called.

Exit codes: 0 done, 2 a configuration or data error.
"""

import argparse
import os
import re
import string
import sys
import time
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TextIO

from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, load_reader_settings, resolve_cache_dir,
                                 resolve_data_dir)
from genai_skopje.dataset import DataError, Source, TrainExample, load_manifest
from genai_skopje.locators import Cell, Column, Key
from genai_skopje.readers.jsondoc import geojson_features
from genai_skopje.readers.tables import records
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.scoring import Element, Number, ScoringSettings, answer_elements, load_scoring_settings
from genai_skopje.sources import source_path
from genai_skopje.tools import (Cited, Geometry, LookupResult, OperationResult, OperationStep, Series,
                                SourceCatalogue, Subject, ToolError, Value)
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import CatalogueProvider
from genai_skopje.tools.registry import TOOL_MODULES, ToolContext, Toolset, load_toolset
from lookup_eval import NOT_AVAILABLE, OK, SPEC_FILE, _block_of, _split
from recipes import _LARGEST_MEASURES, _MEASURES, KEY_FIELD, SpecError, column, read_cell, run_recipe
from retrieval_eval import DEV_DIR, REPO, _examples

TRAIN_RECIPES = REPO / "tests" / "devtools" / "train_recipes.toml"
COMPUTED, READ, NO_ORACLE, ORACLE_ERROR = "computed", "read", "no_oracle", "oracle_error"
LOOKUP_ONLY, NO_OPERATION = "lookup_only", "no_operation"
_GEOJSON_CRS = "EPSG:4326"
_NUMBER = re.compile(r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_SAME = 1e-9
# The recipes' value mode of a case, as the contract names it; a case without one (tables only) is "stored".
_VALUE_MODES = {"stored": "stored", "displayed": "shown"}
_WINNERS = ("largest", "smallest")
# Where the scale of per_unit comes from: the units of A4, or the oracle for one of these reasons.
A4_UNITS, NO_CATALOGUE, NO_UNIT = "a4_units", "no_catalogue", "no_unit"
_SCALE_REASONS = {NO_CATALOGUE: "no catalogue in the toolset", NO_UNIT: "no unit in the catalogue"}


@dataclass(frozen=True)
class Op:
    id: str
    name: str
    # Operand names of the plan's lookups, or ids of earlier operations.
    args: tuple[str, ...]
    unit: str | None = None


@dataclass(frozen=True)
class Plan:
    """The gold operands, by name: ("cell", source, sheet, ref), ("field", source, key field, key, field),
    ("geometry", source, key field, key) or ("column", source, name); and the operations, the last one's result being
    the value."""
    lookups: dict
    ops: tuple[Op, ...]
    # Of per_unit, from the oracle; 1 when the operands carry the units of A4.
    scale: float = 1


# Which operations give a value of a recipe.

def _cell(params: dict, cell: str | dict) -> tuple:
    where = cell if isinstance(cell, dict) else {"cell": cell}
    return ("cell", where.get("source", params.get("source")), where.get("sheet", params.get("sheet")),
            where["cell"].upper())


def _largest(params: dict) -> Plan:
    measure = params.get("measure", "value")
    names = _LARGEST_MEASURES[measure][0]
    lookups = {f"{item}.{name}": _cell(params, cell) for item, cells in params["items"].items()
               for name, cell in zip(names, cells)}
    if measure == "value":
        return Plan(lookups, (Op("r", "largest", tuple(lookups)),))
    ops = tuple(Op(f"m{index}", measure, tuple(f"{item}.{name}" for name in names))
                for index, item in enumerate(params["items"], 1))
    return Plan(lookups, ops + (Op("r", "largest", tuple(op.id for op in ops)),))


def _set(params: dict, name: str) -> Plan | str:
    lookups = {side: ("column", params[side]["source"], params[side]["key"]) for side in ("a", "b")}
    side = name[-1]
    other = "b" if side == "a" else "a"
    ops = {f"count_{side}": (Op("r", "count", (side,)),), f"nulls_{side}": (Op("r", "blank", (side,)),),
           f"n_duplicates_{side}": (Op("o", "duplicates", (side,)), Op("r", "count", ("o",))),
           f"n_only_{side}": (Op("o", "only_in_first", (side, other)), Op("r", "count", ("o",)))}
    return Plan(lookups, ops[name]) if name in ops else NO_OPERATION


def chain(recipe: str, params: dict, name: str) -> Plan | str:
    """The plan that gives the value `name` of a recipe, or why there is none: lookup_only for a value that is read,
    no_operation for one that no operation gives."""
    if recipe in _MEASURES:
        cells, result, _ = _MEASURES[recipe]
        if name in cells:
            return LOOKUP_ONLY
        if name != result:
            return NO_OPERATION
        return Plan({cell: _cell(params, params[cell]) for cell in cells}, (Op("r", recipe, cells),),
                    params.get("scale", 1) if recipe == "per_unit" else 1)
    if recipe == "pp_difference":
        sides = {"share_a": ("a", "part_a", "whole_a"), "share_b": ("b", "part_b", "whole_b")}
        wanted = [sides[name]] if name in sides else list(sides.values()) if name == "pp" else []
        if not wanted:
            return NO_OPERATION
        ops = tuple(Op(op_id, "share", (part, whole)) for op_id, part, whole in wanted)
        return Plan({cell: _cell(params, params[cell]) for _, *cells in wanted for cell in cells},
                    ops + ((Op("r", "pp_difference", ("a", "b")),) if name == "pp" else ()))
    if recipe == "largest":
        return _largest(params) if name == "value" else NO_OPERATION
    if recipe == "date":
        if name != "days":
            return LOOKUP_ONLY
        key_field = params.get("key_field", KEY_FIELD)
        lookups = {end: ("field", params["source"], key_field, params["key"], params[end]) for end in ("start", "end")}
        return Plan(lookups, (Op("r", "days_between", ("start", "end")),))
    if recipe == "area" and name == "hectares":
        return Plan({"geometry": ("geometry", params["source"], params.get("key_field", KEY_FIELD),
                                  params["reference"])}, (Op("r", "area", ("geometry",), "ha"),))
    if recipe == "set":
        return _set(params, name)
    return LOOKUP_ONLY if recipe == "marker" else NO_OPERATION


# Which value of the oracle each number of the answer is.

def rendered(values: Mapping, formats: Sequence[str]) -> list[tuple[str, str]]:
    """(value name, its text) of every field of the formats that the recipe gave."""
    return [(name, format(values[name], spec)) for text in formats
            for _, name, spec, _ in string.Formatter().parse(text) if name in values]


def _magnitudes(text: str) -> list[float]:
    return [abs(float(m.group().lstrip("+-−").replace(",", ""))) for m in _NUMBER.finditer(text)]


def link(elements: Sequence[Element], found: Sequence[tuple[str, str]]) -> list[str | None]:
    """For each number of the answer, the name of the first rendered value that gives it at its decimals."""
    return [next((name for name, text in found
                  if any(abs(round(n, e.decimals) - abs(e.value)) < _SAME for n in _magnitudes(text))), None)
            for e in elements if isinstance(e, Number)]


def matches(value: object, element: Number) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if element.signed:
        return abs(round(value, element.decimals) - element.value) < _SAME
    return abs(round(abs(value), element.decimals) - abs(element.value)) < _SAME


# Gold operands, read from the sources here.

def _value(kind: str, stored: object, shown: str, subject: Subject, locator: object,
           geometry: Geometry | None = None) -> LookupResult:
    return LookupResult("g", (Value(kind, stored, shown, "", subject, Cited(subject.source, locator,
                                                                            shown or subject.row), geometry),))


def _tuples(items: object) -> object:
    return tuple(_tuples(item) for item in items) if isinstance(items, list) else items


def _operand(spec: tuple, data_dir: Path, manifest: Mapping[str, Source]) -> LookupResult | str:
    kind, source = spec[0], manifest[spec[1]]
    path = source_path(data_dir, source)
    if kind == "cell":
        stored, shown = read_cell(path, spec[2], spec[3])
        if stored is None:
            return "not_a_number"
        return _value("number", stored, shown or repr(stored), Subject(source.source_id, spec[2]),
                      Cell(spec[2], spec[3]))
    if kind == "field":
        prefix, rows = records(path, source.original_file)
        found = [row for row in rows if row.get(spec[2]) == spec[3]]
        if len(found) != 1:
            return ORACLE_ERROR
        text = str(found[0].get(spec[4]) or "")
        key = Key(prefix + spec[2], spec[3])
        return _value("date", text, text, Subject(source.source_id, row=f"{key.field}={key.value}"), key)
    if kind == "geometry":
        found = [f for f in geojson_features(path, source.original_file) if f["properties"].get(spec[2]) == spec[3]]
        if len(found) != 1 or not found[0]["geometry"]:
            return ORACLE_ERROR
        shape = Geometry(found[0]["geometry"]["type"], _tuples(found[0]["geometry"]["coordinates"]), _GEOJSON_CRS)
        key = Key(f"properties.{spec[2]}", spec[3])
        return _value("geometry", None, "", Subject(source.source_id, row=f"{key.field}={key.value}"), key, shape)
    name, values = column(path, source.original_file, spec[2])
    return LookupResult("g", series=Series(name, tuple(values), Cited(source.source_id, Column(name), name)))


def build_operands(plan: Plan, data_dir: Path, manifest: Mapping[str, Source]) -> dict[str, LookupResult] | str:
    operands = {}
    for name, spec in plan.lookups.items():
        try:
            operand = _operand(spec, data_dir, manifest)
        except (DataError, SpecError, KeyError):
            return ORACLE_ERROR
        if isinstance(operand, str):
            return operand
        operands[name] = operand
    return operands


# The units of per_unit, from the toolset's catalogue.

def cell_unit(catalogue: SourceCatalogue, sheet: str, ref: str) -> str:
    """The unit of a cell as the catalogue shows it: its column's, else its block's; "" when it shows none."""
    letters, row = _split(ref)
    found = next((item for item in catalogue.sheets if item.name == sheet), None)
    block = _block_of(found.blocks, row) if found is not None else None
    if block is None:
        return ""
    column = next((item for item in block.columns if item.column == letters), None)
    return (column.unit if column is not None else "") or block.unit


class Units:
    """The units of cell operands by the toolset's catalogue provider, each source's catalogue built once per run."""

    def __init__(self, provider: CatalogueProvider, manifest: Mapping[str, Source]) -> None:
        self._provider = provider
        self._manifest = manifest
        self._catalogues: dict[str, SourceCatalogue] = {}

    def of(self, spec: tuple) -> str:
        source = spec[1]
        if source not in self._catalogues:
            # The alias does not change a unit.
            self._catalogues[source] = self._provider(self._manifest[source], "S1")
        return cell_unit(self._catalogues[source], spec[2], spec[3])


def _with_unit(operand: LookupResult, unit: str) -> LookupResult:
    return replace(operand, values=tuple(replace(value, unit=unit) for value in operand.values))


def with_units(plan: Plan, operands: dict[str, LookupResult],
               units: Units | None) -> tuple[Plan, dict[str, LookupResult], str]:
    """(the plan, its operands, A4_UNITS) with the catalogue's units on the gold values and scale 1 when it shows
    every operand's unit; else the plan and operands as they are, with the reason the oracle's scale stays."""
    if units is None:
        return plan, operands, NO_CATALOGUE
    found = {name: units.of(spec) for name, spec in plan.lookups.items()}
    if not all(found.values()):
        return plan, operands, NO_UNIT
    return (replace(plan, scale=1), {name: _with_unit(operand, found[name]) for name, operand in operands.items()},
            A4_UNITS)


def run_plan(plan: Plan, operands: Mapping[str, object], operations: Mapping,
             values: str) -> tuple[str, OperationResult | None]:
    """(OK and the last result, or the reason of the first failure); every operation gets the value mode."""
    results = dict(operands)
    last = None
    for op in plan.ops:
        executor = operations.get(op.name)
        if executor is None:
            return f"{NOT_AVAILABLE}:{op.name}", None
        try:
            result = executor(OperationStep(op.id, op.name, op.args, op.unit), tuple(results[a] for a in op.args),
                              values)
        except Exception as error:  # noqa: BLE001 - a crash of a tool is a miss, counted by its class
            return f"crash:{type(error).__name__}", None
        if isinstance(result, ToolError):
            return f"tool_error:{result.kind}", None
        results[op.id] = last = result
    return OK, last


def winner_matches(winner: object, cells: set) -> bool:
    """Whether the winner of largest or smallest is the winning item: its own cell, or a result over its cells."""
    if isinstance(winner, Value):
        return winner.cited.locator in cells
    if isinstance(winner, OperationResult):
        return bool(cells) and cells <= {cited.locator for cited in winner.cites}
    return False


# The measurement.

@dataclass(frozen=True)
class Outcome:
    question_id: str
    element: Number
    # COMPUTED, READ, NO_ORACLE or ORACLE_ERROR.
    status: str
    operation: str = ""
    reason: str = ""
    # Of per_unit: A4_UNITS, NO_CATALOGUE or NO_UNIT; "" otherwise.
    scale: str = ""


@dataclass(frozen=True)
class Oracle:
    """The recipe runs of a question as (recipe, params, formats); a dev question's format is its answer template."""
    runs: tuple[tuple[str, dict, tuple[str, ...]], ...]
    template: bool = False


def read_oracles(train: Mapping, spec: Mapping) -> tuple[dict[str, Oracle], dict[str, str]]:
    """(the oracle of each question, the recipes' value mode of each case)."""
    modes = dict(train.get("modes", {})) | {case: table.get("values") for case, table in spec.get("cases", {}).items()}
    oracles = {item["id"]: Oracle(tuple((run["recipe"], run["params"], tuple(run["shown"])) for run in item["run"]))
               for item in train.get("example", [])}
    oracles |= {item["id"]: Oracle(((item["recipe"], item["params"], (item["answer"],)),), True)
                for item in spec.get("question", [])}
    return oracles, modes


def _outcome(qid: str, element: Number, recipe: str, params: dict, name: str, data_dir: Path,
             manifest: Mapping[str, Source], operations: Mapping, values: str, winner: str | None = None,
             units: Units | None = None) -> Outcome:
    """`winner` is the oracle's winning item of a largest or smallest recipe; `units` those of the toolset's
    catalogue, None without one."""
    plan = chain(recipe, params, name)
    if isinstance(plan, str):
        return Outcome(qid, element, READ)
    operation = plan.ops[-1].name
    operands = build_operands(plan, data_dir, manifest)
    if isinstance(operands, str):
        return Outcome(qid, element, COMPUTED, operation, operands)
    scale = ""
    if operation == "per_unit":
        plan, operands, scale = with_units(plan, operands, units)
    reason, result = run_plan(plan, operands, operations, values)
    if reason == OK:
        value = result.value
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        cells = {Cell(spec[2], spec[3]) for key, spec in plan.lookups.items()
                 if winner is not None and key.startswith(f"{winner}.") and spec[0] == "cell"}
        if not matches(value * plan.scale if number else value, element):
            reason = "wrong_value"
        elif operation in _WINNERS and winner is not None and not winner_matches(result.winner, cells):
            reason = "wrong_winner"
    return Outcome(qid, element, COMPUTED, operation, reason, scale)


def measure(example: TrainExample, oracle: Oracle | None, mode: str | None, data_dir: Path,
            manifest: Mapping[str, Source], operations: Mapping, settings: ScoringSettings,
            units: Units | None = None) -> list[Outcome]:
    q = example.question
    numbers = [e for e in answer_elements(example.answer, f"{q.question}\n{q.context}", fair=True,
                                          settings=settings) if isinstance(e, Number)]
    found: list[tuple[str, str]] = []
    winners: list[str | None] = []
    runs = oracle.runs if oracle else ()
    try:
        for index, (recipe, params, formats) in enumerate(runs):
            outcome = run_recipe(recipe, params, data_dir, manifest, q.source_ids, mode)
            winners.append(outcome.values.get("name") if recipe in _WINNERS else None)
            texts = (outcome.template,) if oracle.template and outcome.template else formats
            found += [(f"{index}:{name}", text) for name, text in rendered(outcome.values, texts)]
    except (DataError, SpecError):
        return [Outcome(q.id, e, ORACLE_ERROR) for e in numbers]
    outcomes = []
    for element, name in zip(numbers, link(numbers, found)):
        if name is None:
            outcomes.append(Outcome(q.id, element, NO_ORACLE))
            continue
        index, value_name = name.split(":", 1)
        recipe, params, _ = runs[int(index)]
        outcomes.append(_outcome(q.id, element, recipe, params, value_name, data_dir, manifest, operations,
                                 _VALUE_MODES.get(mode, "stored"), winners[int(index)], units))
    return outcomes


def report(label: str, questions: int, outcomes: list[Outcome], tools: Toolset, seconds: float, show: bool,
           out: TextIO) -> None:
    status = Counter(o.status for o in outcomes)
    computed = [o for o in outcomes if o.status == COMPUTED]
    print(f"Calc on {label}: {questions} questions, {len(outcomes)} numbers: computed {status[COMPUTED]}, read "
          f"{status[READ]}, no oracle {status[NO_ORACLE]}, oracle errors {status[ORACLE_ERROR]}; operations "
          f"{', '.join(sorted(tools.operations)) or NOT_AVAILABLE}.", file=out)
    scales = Counter(o.scale for o in computed if o.scale)
    why = ", ".join(f"{text} {scales[reason]}" for reason, text in _SCALE_REASONS.items() if scales[reason])
    print(f"per_unit scale (operands read): A4 units {scales[A4_UNITS]}, oracle "
          f"{scales[NO_CATALOGUE] + scales[NO_UNIT]}"
          + (f" ({why})." if why else "."), file=out)
    for operation in sorted({o.operation for o in computed}):
        own = [o for o in computed if o.operation == operation]
        print(f"  {operation:<16}{sum(o.reason == OK for o in own)}/{len(own)}", file=out)
    print(f"Overall: reproduced {sum(o.reason == OK for o in computed)} of {len(computed)} computed numbers.",
          file=out)
    print(f"Seconds: {seconds:.1f}", file=out)
    for o in outcomes if show else []:
        if o.status == COMPUTED and o.reason != OK:
            print(f"{o.question_id} {o.element.value:g} {o.operation}: {o.reason}", file=out)
        elif o.status in (NO_ORACLE, ORACLE_ERROR):
            print(f"{o.question_id} {o.element.value:g}: {o.status}", file=out)


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO, dev_dir: Path = DEV_DIR,
         modules: Sequence[str] = TOOL_MODULES) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/calc_eval.py")
    parser.add_argument("--holdout", action="store_true", help="the holdout questions only, for go/no-go")
    parser.add_argument("--show", action="store_true", help="every miss with its reason")
    parser.add_argument("--train-recipes", type=Path, default=TRAIN_RECIPES, help="the oracle of the Train answers")
    args = parser.parse_args(argv)
    try:
        data_dir = resolve_data_dir(environ, config_file)
        settings = load_scoring_settings(config_file)
        manifest = load_manifest(data_dir)
        examples = _examples(data_dir, dev_dir, manifest, args.holdout)
        oracles, modes = read_oracles(tomllib.loads(args.train_recipes.read_text(encoding="utf-8")),
                                      tomllib.loads((dev_dir / SPEC_FILE).read_text(encoding="utf-8")))
        readers, tool_settings = load_reader_settings(config_file), load_tool_settings(config_file)
        retrieval = load_retrieval_settings(config_file)
        cache_dir = resolve_cache_dir(environ, config_file, data_dir)
    except (OSError, ConfigError, DataError, tomllib.TOMLDecodeError) as error:
        print(f"Error: {error}", file=out)
        return 2
    sources = {source: manifest[source] for example in examples for source in example.question.source_ids}
    start = time.perf_counter()
    with IndexStore(data_dir, readers, retrieval, cache_dir, tool_settings) as store:
        tools = load_toolset(ToolContext(data_dir, readers, tool_settings, cache_dir, sources, store), modules)
        units = Units(tools.catalogue, manifest) if tools.catalogue is not None else None
        outcomes = [o for e in examples
                    for o in measure(e, oracles.get(e.question.id), modes.get(e.question.case_id), data_dir, manifest,
                                     tools.operations, settings, units)]
    report("holdout" if args.holdout else "train + dev", len(examples), outcomes, tools, time.perf_counter() - start,
           args.show, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
