"""Our dev question set: a TOML spec of questions and recipes, built into CSV files with the Train columns.

Each question names a recipe that computes its answer from the Train sources; the answer template is filled from
the recipe's values, and the evidence lists the locators the recipe read. Nothing here reads a Test source
(challenge rules, 15.11.2026).
"""

import argparse
import csv
import io
import json
import os
import re
import sys
import tomllib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, ReaderSettings, load_reader_settings,
                                 resolve_data_dir)
from genai_skopje.dataset import DataError, Source, TrainExample, load_dev, load_manifest, load_train
from genai_skopje.locators import (Cell, Column, Key, Locator, LocatorError, Note, SheetRow, evidence_problem,
                                   parse_locator)
from genai_skopje.scoring import evidence_support
from genai_skopje.sources import source_path
from recipes import (RECIPES, VALUE_MODES, Outcome, SpecError, column, note_text, read_cell, records, row_filled,
                     run_recipe)

# The spec and the built files live in the repo under dev/ (owner's decision, 15.11.2026).
DEV_FOLDER = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = DEV_FOLDER / "questions.toml"
DEFAULT_OUT = DEV_FOLDER
ID_PREFIX = "dev-"
# Split -> the file it is built into.
SPLIT_FILES = {"tune": "dev.csv", "holdout": "holdout.csv"}
SPLITS = tuple(SPLIT_FILES)
# The Train.csv header, so load_dev and score-dev read our files like Train.
COLUMNS = ("ID", "Case_ID", "Domain", "Question", "Context", "Source_IDs", "Answer", "Evidence")
TRAIN_SET = "train"
_SETTINGS = ("similarity_threshold", "min_kinds")
_FIELDS = ("id", "case_id", "domain", "question", "context", "source_ids", "recipe", "params", "answer", "split")


@dataclass(frozen=True)
class DevQuestion:
    id: str
    case_id: str
    domain: str
    question: str
    context: str
    source_ids: tuple[str, ...]
    recipe: str
    params: dict
    answer: str
    split: str


@dataclass(frozen=True)
class Spec:
    questions: tuple[DevQuestion, ...]
    similarity_threshold: float
    min_kinds: int
    modes: dict[str, str]




def locator_problem(item: str, files: dict[str, Path], sources: Sequence[Source] = (), data_dir: Path | None = None,
                    settings: ReaderSettings | None = None) -> str | None:
    """Why an evidence item does not point at something real in its file, or None. It reads the files again and
    does not trust the recipes (15.11.2026). The forms of package B1a (lines, sections, rows, features, pointers)
    are read by the readers through `sources`, by source ID; the place may be in any source of that file name."""
    file = next((name for name in files if item.startswith(name + ", ")), None)
    if file is None:
        return f"{item}: names no file of the question."
    path, rest = files[file], item[len(file) + 2:]
    try:
        locator = parse_locator(rest)
    except LocatorError:
        return f"{item}: unknown locator form."
    if not isinstance(locator, (Cell, SheetRow, Note, Column, Key)):
        return _reader_problem(item, file, sources, data_dir, settings)
    try:
        return _locator_problem(path, file, rest, locator)
    except DataError as error:
        return f"{item}: {error}"


def _reader_problem(item: str, file: str, sources: Sequence[Source], data_dir: Path | None,
                    settings: ReaderSettings | None) -> str | None:
    named = [s for s in sources if s.original_file == file]
    if not named or data_dir is None:
        return f"{item}: the locator needs its source to be checked."
    problems = [evidence_problem(f"{s.source_id} | {item} | -", {s.source_id: s}, data_dir,
                                 settings or load_reader_settings()) for s in named]
    return None if None in problems else problems[0]


def _locator_problem(path: Path, file: str, rest: str, locator: Locator) -> str | None:
    where = f"{file}, {rest}"
    match locator:
        case Cell(sheet, cell):
            stored, shown = read_cell(path, sheet, cell)
            return f"{where}: the cell is empty." if stored is None and not shown else None
        case SheetRow(sheet, row):
            return None if row_filled(path, sheet, row) else f"{where} is empty in column A."
        case Note(sheet, note):
            found = note_text(path, sheet, note) is not None
            return None if found else f"{where}: {file} has no note {note} in sheet {sheet}."
        case Column(name):
            prefix = "properties." if path.suffix.lower() == ".geojson" else ""
            if not name.startswith(prefix):
                return f"{where}: {file} has no column {name}."
            column(path, file, name[len(prefix):])
            return None
    prefix, rows = records(path, file)
    name = locator.field[len(prefix):] if locator.field.startswith(prefix) else None
    if not any(name is not None and row.get(name) == locator.value for row in rows):
        return f"{where}: no record has {locator.field}={locator.value}."
    return None


def similarity(first: str, second: str) -> float:
    """Jaccard similarity of the word trigrams; 0 when neither text has three words."""
    a, b = _trigrams(first), _trigrams(second)
    return len(a & b) / len(a | b) if a | b else 0.0


def _trigrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return set(zip(words, words[1:], words[2:]))


def copy_problems(dev: list[TrainExample], train: list[TrainExample], threshold: float) -> list[str]:
    """Dev questions that copy a Train question: its wording, or exactly its evidence. Only IDs and scores are
    reported, never Train text, so nothing of Train ends up in the repo (15.11.2026)."""
    problems = []
    for mine in dev:
        for theirs in train:
            # The context and the answer are Train text too (review, 15.11.2026).
            for name, ours, train_text in (("question", mine.question.question, theirs.question.question),
                                           ("context", mine.question.context, theirs.question.context),
                                           ("answer", mine.answer, theirs.answer)):
                score = similarity(ours, train_text)
                if score >= threshold:
                    problems.append(f"{mine.question.id}: the {name} is too close to Train question "
                                    f"{theirs.question.id} (word-trigram similarity {score:.2f}, "
                                    f"limit {threshold:.2f}).")
            # By content, as the challenge metric matches it: our locators are written differently from Train's
            # (review, 15.11.2026). Citing only part of a Train example's evidence is allowed.
            # A Train example without evidence has none to copy.
            if theirs.evidence and evidence_support(theirs.evidence, mine.evidence) == 1 == \
                    evidence_support(mine.evidence, theirs.evidence):
                problems.append(f"{mine.question.id} cites the same evidence as Train question {theirs.question.id}.")
    return problems


@dataclass(frozen=True)
class Built:
    question: DevQuestion
    answer: str
    outcome: Outcome


def answer_all(spec: Spec, data_dir: Path, manifest: dict[str, Source]) -> list[Built]:
    return [_answer(q, spec, data_dir, manifest) for q in spec.questions]


def _answer(question: DevQuestion, spec: Spec, data_dir: Path, manifest: dict[str, Source]) -> Built:
    qid = question.id
    unknown = [s for s in question.source_ids if s not in manifest]
    if unknown:
        raise SpecError(f"{qid} names the unknown source(s) {', '.join(unknown)}.")
    # The challenge forbids building anything from the Test sources (rules, 15.11.2026).
    test = [s for s in question.source_ids if manifest[s].source_set.strip().lower() != TRAIN_SET]
    if test:
        raise SpecError(f"{qid} names the Test source(s) {', '.join(test)}; dev questions use Train sources only.")
    try:
        outcome = run_recipe(question.recipe, question.params, data_dir, manifest, question.source_ids,
                             spec.modes.get(question.case_id))
    except (SpecError, DataError) as error:
        # The same kind of error, with the question that caused it (review, 15.11.2026).
        raise type(error)(f"{qid}: {error}") from error
    template = outcome.template or question.answer
    try:
        return Built(question, template.format(**outcome.values), outcome)
    except KeyError as error:
        raise SpecError(f"{qid}: the answer uses {{{error.args[0]}}}, which recipe {question.recipe} does not give; "
                        f"it gives {', '.join(outcome.values)}.") from error
    except (ValueError, IndexError) as error:
        raise SpecError(f"{qid}: the answer template is malformed: {error}.") from error


def csv_bytes(built: list[Built], split: str) -> bytes:
    """One split as CSV with the Train columns: UTF-8 without a BOM, LF line ends, in spec order, so two builds give
    the same bytes (15.11.2026)."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(COLUMNS)
    for item in (b for b in built if b.question.split == split):
        q = item.question
        writer.writerow([q.id, q.case_id, q.domain, q.question, q.context,
                         json.dumps(list(q.source_ids), ensure_ascii=False), item.answer,
                         json.dumps(list(item.outcome.evidence), ensure_ascii=False)])
    return text.getvalue().encode("utf-8")


def build(spec: Spec, data_dir: Path, manifest: dict[str, Source], out_dir: Path) -> list[Path]:
    built = answer_all(spec, data_dir, manifest)
    paths = []
    for split, file in SPLIT_FILES.items():
        (out_dir / file).write_bytes(csv_bytes(built, split))
        paths.append(out_dir / file)
    return paths


def check(spec: Spec, data_dir: Path, manifest: dict[str, Source], train: list[TrainExample], out_dir: Path,
          out: TextIO, show: bool = False, settings: ReaderSettings | None = None) -> list[str]:
    """Every problem with the built files: loading (load_dev), evidence on disk, copies of Train, hand edits and
    too little variety. Prints the variety report, and with show each question with its raw values."""
    problems: list[str] = []
    examples: list[TrainExample] = []
    built = answer_all(spec, data_dir, manifest)
    for split, file in SPLIT_FILES.items():
        path = out_dir / file
        try:
            examples += load_dev(path, manifest)
        except DataError as error:
            problems.append(str(error))
        if not path.is_file() or path.read_bytes() != csv_bytes(built, split):
            problems.append(f"{file} differs from what the spec builds; run build, never edit it by hand.")
    for example in examples:
        sources = [manifest[s] for s in example.question.source_ids]
        files = {s.original_file: source_path(data_dir, s) for s in sources}
        problems += [p for p in (locator_problem(item, files, sources, data_dir, settings)
                                 for item in example.evidence) if p]
    problems += copy_problems(examples, train, spec.similarity_threshold)
    kinds: dict[str, Counter] = {}
    for item in built:
        kinds.setdefault(item.question.case_id, Counter())[item.outcome.kind] += 1
    print("Variety (case, answer kind, questions):", file=out)
    for case, counter in kinds.items():
        for kind, times in sorted(counter.items()):
            print(f"{case}  {kind}  {times}", file=out)
        if len(counter) < spec.min_kinds:
            problems.append(f"case {case} has {len(counter)} answer kind(s); the spec asks for at least "
                            f"{spec.min_kinds}.")
    if show:
        _show(built, out)
    return problems


def _show(built: list[Built], out: TextIO) -> None:
    # For the owner's review: the question, our answer, its evidence and the raw cells behind it (15.11.2026).
    for item in built:
        q = item.question
        print(f"\n{q.id} [{q.split}, {item.outcome.kind}]\n  Q: {q.question}\n  A: {item.answer}", file=out)
        for line in item.outcome.evidence:
            print(f"  E: {line}", file=out)
        for line in item.outcome.raw:
            print(f"  raw: {line}", file=out)


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO) -> int:
    """`build` writes the CSV files from the spec; `check` checks them. Exit codes: 0 fine, 1 problems found,
    2 a spec, data or configuration error."""
    parser = argparse.ArgumentParser(prog="python dev/tools/devset.py")
    parser.add_argument("command", choices=("build", "check"))
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="the folder of dev.csv and holdout.csv")
    parser.add_argument("--show", action="store_true", help="check: print every question with its raw values")
    args = parser.parse_args(argv)
    try:
        data_dir = resolve_data_dir(environ, config_file)
        manifest = load_manifest(data_dir)
        train = load_train(data_dir, manifest)
        spec = load_spec(args.spec, train)
        if args.command == "build":
            build(spec, data_dir, manifest, args.out)
            counts = Counter(q.split for q in spec.questions)
            print(f"Wrote {counts['tune']} question(s) to {SPLIT_FILES['tune']} and {counts['holdout']} to "
                  f"{SPLIT_FILES['holdout']}.", file=out)
            return 0
        problems = check(spec, data_dir, manifest, train, args.out, out, args.show, load_reader_settings(config_file))
    except (ConfigError, DataError, SpecError) as error:
        print(f"Error: {error}", file=out)
        return 2
    for problem in problems:
        print(problem, file=out)
    if problems:
        return 1
    print(f"OK: {len(spec.questions)} questions, every check passed.", file=out)
    return 0


def load_spec(path: Path, train: list[TrainExample]) -> Spec:
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise SpecError(f"{path.name} is not valid TOML: {error}") from error
    missing = [key for key in _SETTINGS if key not in raw]
    if missing:
        raise SpecError(f"{path.name} has no {', '.join(missing)}.")
    modes = {case: table.get("values") for case, table in raw.get("cases", {}).items()}
    for case, mode in modes.items():
        if mode not in VALUE_MODES:
            raise SpecError(f"case {case}: values must be stored or displayed, not '{mode}'.")
    # A dev question belongs to one of the Train cases, so its sources and domain are known (15.11.2026). A case's
    # sources are those of all its Train rows (review, 15.11.2026).
    cases: dict[tuple[str, str], set[str]] = {}
    for example in train:
        cases.setdefault((example.question.case_id, example.question.domain), set()).update(
            example.question.source_ids)
    questions: list[DevQuestion] = []
    for item in raw.get("question", []):
        question = _question(item, cases)
        if any(q.id == question.id for q in questions):
            raise SpecError(f"{path.name}: duplicate ID {question.id}.")
        questions.append(question)
    return Spec(tuple(questions), raw["similarity_threshold"], raw["min_kinds"], modes)


def _question(item: dict, cases: dict[tuple[str, str], set[str]]) -> DevQuestion:
    qid = item.get("id", "?")
    missing = [key for key in _FIELDS if key not in item]
    if missing:
        raise SpecError(f"{qid} has no {', '.join(missing)}.")
    if not qid.startswith(ID_PREFIX):
        raise SpecError(f"{qid}: a dev ID starts with '{ID_PREFIX}'.")
    if item["split"] not in SPLITS:
        raise SpecError(f"{qid} has split '{item['split']}'; use tune or holdout.")
    if (item["case_id"], item["domain"]) not in cases:
        raise SpecError(f"{qid}: case {item['case_id']} with domain {item['domain']} is not a Train case.")
    outside = [s for s in item["source_ids"] if s not in cases[(item["case_id"], item["domain"])]]
    if outside:
        raise SpecError(f"{qid} names {', '.join(outside)}, which is not a source of Train case {item['case_id']}.")
    if item["recipe"] not in RECIPES:
        raise SpecError(f"{qid} uses the unknown recipe '{item['recipe']}'.")
    needed = [p for p in RECIPES[item["recipe"]][1] if p not in item["params"]]
    if needed:
        raise SpecError(f"{qid}: recipe {item['recipe']} needs the parameter(s) {', '.join(needed)}.")
    return DevQuestion(qid, item["case_id"], item["domain"], item["question"], item["context"],
                       tuple(item["source_ids"]), item["recipe"], item["params"], item["answer"], item["split"])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
