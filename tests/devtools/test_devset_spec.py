from pathlib import Path

import pytest

from devfixtures import dev_question, loaded, make_data, write_spec, xlsx_bytes
from devset import SpecError, load_spec


@pytest.fixture
def train(tmp_path: Path) -> list:
    return loaded(make_data(tmp_path, {"SRC_x": ("book.xlsx", xlsx_bytes(tmp_path))}))[1]


def test_a_valid_spec_loads(tmp_path: Path, train: list) -> None:
    spec = load_spec(write_spec(tmp_path / "q.toml", [dev_question(), dev_question("dev-002", split="holdout")],
                                similarity_threshold=0.4, min_kinds=3), train)

    assert [q.id for q in spec.questions] == ["dev-001", "dev-002"]
    first = spec.questions[0]
    assert (first.case_id, first.domain, first.source_ids, first.recipe, first.split) == \
           ("case-e", "buildings_energy", ("SRC_x",), "difference", "tune")
    assert first.params == {"source": "SRC_x", "sheet": "Data", "new": "C2", "old": "B2"}
    assert (spec.similarity_threshold, spec.min_kinds, spec.modes) == (0.4, 3, {"case-e": "stored"})


@pytest.mark.parametrize("questions, message", [
    ([dev_question(recipe="guess")], "dev-001 uses the unknown recipe 'guess'"),
    ([dev_question(params={"source": "SRC_x", "sheet": "Data", "new": "C2"})],
     "dev-001: recipe difference needs the parameter\\(s\\) old"),
    ([dev_question(), dev_question()], "duplicate ID dev-001"),
    ([dev_question(split="train")], "dev-001 has split 'train'; use tune or holdout"),
    ([dev_question("q-001")], "q-001: a dev ID starts with 'dev-'"),
    ([dev_question(case_id="case-9")], "dev-001: case case-9 with domain buildings_energy is not a Train case"),
    ([dev_question(domain="transport")], "dev-001: case case-e with domain transport is not a Train case"),
    ([{k: v for k, v in dev_question().items() if k != "answer"}], "dev-001 has no answer"),
    ([dev_question(source_ids=["SRC_x", "SRC_y"])], "dev-001 names SRC_y, which is not a source of Train case case-e"),
], ids=["unknown-recipe", "missing-parameter", "duplicate-id", "bad-split", "id-prefix", "unknown-case",
        "wrong-domain", "missing-field", "source-outside-the-case"])
def test_a_bad_question_is_refused(tmp_path: Path, train: list, questions: list[dict], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        load_spec(write_spec(tmp_path / "q.toml", questions), train)


def test_a_bad_value_mode_is_refused(tmp_path: Path, train: list) -> None:
    with pytest.raises(SpecError, match="case case-e: values must be stored or displayed, not 'shown'"):
        load_spec(write_spec(tmp_path / "q.toml", [dev_question()], cases={"case-e": "shown"}), train)


def test_a_missing_setting_is_refused(tmp_path: Path, train: list) -> None:
    path = tmp_path / "q.toml"
    path.write_text("min_kinds = 2\n", encoding="utf-8")

    with pytest.raises(SpecError, match="q.toml has no similarity_threshold"):
        load_spec(path, train)


def test_a_spec_that_is_not_toml_is_refused(tmp_path: Path, train: list) -> None:
    path = tmp_path / "q.toml"
    path.write_text("[[question]\n", encoding="utf-8")

    with pytest.raises(SpecError, match="q.toml is not valid TOML"):
        load_spec(path, train)
