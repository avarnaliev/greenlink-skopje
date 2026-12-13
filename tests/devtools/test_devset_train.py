"""Guard with the real challenge data: the recipes reproduce the numbers of every Train answer (15.11.2026)."""

import csv
import os
import tomllib
from pathlib import Path

import pytest

from devset import COLUMNS, run_recipe
from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import TRAIN_FILE, load_manifest, load_train
from genai_skopje.scoring import evidence_support

RECIPES = tomllib.loads((Path(__file__).parent / "train_recipes.toml").read_text(encoding="utf-8"))
needs_data = pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")


def sources_of(params: dict) -> set[str]:
    found = set()
    for value in params.values():
        if isinstance(value, dict):
            found |= sources_of(value)
    return found | ({params["source"]} if "source" in params else set())


@needs_data
def test_every_train_example_has_recipes() -> None:
    data = Path(os.environ[ENV_VAR])
    train = load_train(data, load_manifest(data))

    assert {e.question.id for e in train} == {e["id"] for e in RECIPES["example"]}


@needs_data
def test_our_columns_are_the_train_header() -> None:
    with (Path(os.environ[ENV_VAR]) / TRAIN_FILE).open(encoding="utf-8-sig", newline="") as handle:
        assert tuple(next(csv.reader(handle))) == COLUMNS


@needs_data
@pytest.mark.parametrize("example", RECIPES["example"], ids=[e["id"][:8] for e in RECIPES["example"]])
def test_the_recipes_reproduce_the_train_answer(example: dict) -> None:
    data = Path(os.environ[ENV_VAR])
    manifest = load_manifest(data)
    train = next(e for e in load_train(data, manifest) if e.question.id == example["id"])
    evidence: list[str] = []
    for run in example["run"]:
        # Train sources only: never a Test source, never a glob of sources/ (CLAUDE.md).
        opened = sources_of(run["params"]) | set(train.question.source_ids)
        assert all(manifest[s].source_set == "Train" for s in opened)
        outcome = run_recipe(run["recipe"], run["params"], data, manifest, train.question.source_ids,
                             RECIPES["modes"].get(train.question.case_id))

        for shown in run["shown"]:
            assert shown.format(**outcome.values) in train.answer, (run["recipe"], shown, outcome.values)
        assert all(outcome.values[name] == 0 for name in run.get("zero", [])), outcome.values
        evidence += [item for item in outcome.evidence if item not in evidence]
    # Our evidence matches the Train evidence by the challenge metric (review, 15.11.2026).
    assert evidence_support(train.evidence, evidence) == example.get("evidence_support", 1.0)
