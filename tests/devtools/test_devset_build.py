from dataclasses import replace
from pathlib import Path

import pytest

from devfixtures import dev_question, loaded, make_data, write_spec, xlsx_bytes
from devset import SpecError, build, load_spec
from genai_skopje.dataset import DataError, load_dev

REGISTER = b"reference,made_date,confirmed_date\nTPO2,2018-04-20,\n"


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return make_data(tmp_path, {"SRC_x": ("book.xlsx", xlsx_bytes(tmp_path)), "SRC_c": ("register.csv", REGISTER)},
                     test_files={"SRC_t": ("secret.xlsx", xlsx_bytes(tmp_path))})


def build_from(data: Path, tmp_path: Path, questions: list[dict]) -> list[Path]:
    manifest, train = loaded(data)
    spec = load_spec(write_spec(tmp_path / "q.toml", questions), train)
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return build(spec, data, manifest, out)


SHARE = {"recipe": "share", "answer": "Row 3 is {share:.1f}% of row 2.",
         "params": {"source": "SRC_x", "sheet": "Data", "part": "C3", "whole": "C2"}}


def test_build_writes_the_tune_and_holdout_files(data: Path, tmp_path: Path) -> None:
    paths = build_from(data, tmp_path, [dev_question(), dev_question("dev-002", split="holdout", **SHARE)])

    assert [p.name for p in paths] == ["dev.csv", "holdout.csv"]
    manifest, _ = loaded(data)
    tune, holdout = (load_dev(p, manifest) for p in paths)
    assert [(e.question.id, e.answer, e.evidence) for e in tune] == [
        ("dev-001", "It rose by 50.50 GWh.", ("book.xlsx, sheet Data, cell C2", "book.xlsx, sheet Data, cell B2"))]
    assert [(e.question.id, e.answer) for e in holdout] == [("dev-002", "Row 3 is 40.0% of row 2.")]
    assert (tune[0].question.case_id, tune[0].question.domain, tune[0].question.source_ids) == \
           ("case-e", "buildings_energy", ("SRC_x",))


def test_build_is_deterministic_utf8_without_bom_and_lf(data: Path, tmp_path: Path) -> None:
    questions = [dev_question(question="Wie viel Energie, „GWh“?"), dev_question("dev-002", split="holdout")]
    first = [p.read_bytes() for p in build_from(data, tmp_path, questions)]
    second = [p.read_bytes() for p in build_from(data, tmp_path, questions)]

    assert first == second
    assert not first[0].startswith(b"\xef\xbb\xbf")
    assert b"\r" not in first[0] and first[0].count(b"\n") == 2
    assert "„GWh“".encode() in first[0]
    assert first[0].splitlines()[0] == b"ID,Case_ID,Domain,Question,Context,Source_IDs,Answer,Evidence"


def build_with_sources(data: Path, tmp_path: Path, sources: tuple[str, ...]) -> list[Path]:
    """Build a spec whose question names `sources`, past load_spec: build checks them again on its own."""
    manifest, train = loaded(data)
    spec = load_spec(write_spec(tmp_path / "q.toml", [dev_question()]), train)
    spec = replace(spec, questions=tuple(replace(q, source_ids=sources) for q in spec.questions))
    return build(spec, data, manifest, tmp_path)


def test_a_test_source_in_the_spec_is_refused(data: Path, tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="dev-001 names SRC_t, which is not a source of Train case case-e"):
        build_from(data, tmp_path, [dev_question(source_ids=["SRC_x", "SRC_t"])])
    with pytest.raises(SpecError, match="dev-001 names the Test source\\(s\\) SRC_t; dev questions use Train sources"):
        build_with_sources(data, tmp_path, ("SRC_x", "SRC_t"))


def test_an_unknown_source_is_refused(data: Path, tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="dev-001 names the unknown source\\(s\\) SRC_zz"):
        build_with_sources(data, tmp_path, ("SRC_zz",))


def test_a_recipe_may_read_only_the_question_sources(data: Path, tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="dev-001: the recipe reads SRC_c, which is not among the question's sources"):
        build_from(data, tmp_path, [dev_question(params={"source": "SRC_c", "sheet": "Data", "new": "C2",
                                                         "old": "B2"})])


@pytest.mark.parametrize("answer, message", [("It rose by {rise}.", "the answer uses \\{rise\\}"),
                                             ("It rose by {difference:%}x{.", "the answer template is malformed")])
def test_a_bad_answer_template_is_refused(data: Path, tmp_path: Path, answer: str, message: str) -> None:
    with pytest.raises(SpecError, match=f"dev-001: {message}"):
        build_from(data, tmp_path, [dev_question(answer=answer)])


def test_the_not_recorded_answer_replaces_the_template(data: Path, tmp_path: Path) -> None:
    question = dev_question(source_ids=["SRC_c"], recipe="date", answer="{days} days.",
                            params={"source": "SRC_c", "key": "TPO2", "start": "made_date", "end": "confirmed_date",
                                    "not_recorded": "{key} has no {missing} recorded."})
    path = build_from(data, tmp_path, [question, dev_question("dev-002", split="holdout")])[0]

    manifest, _ = loaded(data)
    example = load_dev(path, manifest)[0]
    assert example.answer == "TPO2 has no confirmed_date recorded."
    assert example.evidence == ("register.csv, reference=TPO2", "register.csv, made_date column",
                                "register.csv, confirmed_date column")


def test_a_data_error_in_a_recipe_names_the_question(data: Path, tmp_path: Path) -> None:
    # Review, 15.11.2026: like a SpecError, so the author knows which question to fix.
    question = dev_question(source_ids=["SRC_c"], recipe="date", answer="{days} days.",
                            params={"source": "SRC_c", "key": "TPO9", "start": "made_date", "end": "confirmed_date"})

    with pytest.raises(DataError, match="^dev-001: register.csv has no record with reference=TPO9"):
        build_from(data, tmp_path, [question])
