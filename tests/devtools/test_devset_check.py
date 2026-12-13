import io
import runpy
import sys
from pathlib import Path

import pytest

from devfixtures import TRAIN_QUESTION, dev_question, make_data, write_spec, xlsx_bytes
from devset import main
from genai_skopje.config import ENV_VAR

SHARE = {"recipe": "share", "answer": "Row 3 is {share:.1f}% of row 2.",
         "params": {"source": "SRC_x", "sheet": "Data", "part": "C3", "whole": "C2"}}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return make_data(tmp_path, {"SRC_x": ("book.xlsx", xlsx_bytes(tmp_path))})


def run(command: list[str], data: Path, tmp_path: Path, questions: list[dict], **settings: object) -> tuple[int, str]:
    spec = write_spec(tmp_path / "q.toml", questions, **({"min_kinds": 2} | settings))
    out_dir = tmp_path / "dev"
    out_dir.mkdir(exist_ok=True)
    out = io.StringIO()
    code = main(command + ["--spec", str(spec), "--out", str(out_dir)], {ENV_VAR: str(data)}, tmp_path / "no.toml",
                out)
    return code, out.getvalue()


QUESTIONS = [dev_question(), dev_question("dev-002", split="holdout", **SHARE)]


def built(data: Path, tmp_path: Path, questions: list[dict] = QUESTIONS) -> Path:
    assert run(["build"], data, tmp_path, questions)[0] == 0
    return tmp_path / "dev"


def test_build_writes_both_files_and_says_so(data: Path, tmp_path: Path) -> None:
    code, output = run(["build"], data, tmp_path, QUESTIONS)

    assert code == 0
    assert "Wrote 1 question(s) to dev.csv and 1 to holdout.csv." in output
    assert (tmp_path / "dev" / "dev.csv").is_file() and (tmp_path / "dev" / "holdout.csv").is_file()


def test_check_passes_a_clean_build_and_reports_the_variety(data: Path, tmp_path: Path) -> None:
    built(data, tmp_path)

    code, output = run(["check"], data, tmp_path, QUESTIONS)

    assert code == 0, output
    assert "case-e  difference  1" in output and "case-e  share  1" in output
    assert "OK: 2 questions, every check passed." in output


def test_check_finds_a_hand_edited_csv(data: Path, tmp_path: Path) -> None:
    path = built(data, tmp_path) / "dev.csv"
    path.write_bytes(path.read_bytes().replace(b"50.50", b"50.60"))

    code, output = run(["check"], data, tmp_path, QUESTIONS)

    assert code == 1
    assert "dev.csv differs from what the spec builds" in output


def test_check_resolves_the_evidence_on_disk(data: Path, tmp_path: Path) -> None:
    path = built(data, tmp_path) / "dev.csv"
    path.write_bytes(path.read_bytes().replace(b"cell B2", b"cell E2"))

    code, output = run(["check"], data, tmp_path, QUESTIONS)

    assert code == 1
    assert "book.xlsx, sheet Data, cell E2: the cell is empty." in output


def test_check_reports_a_file_that_does_not_load(data: Path, tmp_path: Path) -> None:
    (built(data, tmp_path) / "holdout.csv").unlink()

    code, output = run(["check"], data, tmp_path, QUESTIONS)

    assert code == 1
    assert "holdout.csv not found" in output


def test_check_applies_the_copy_guard(data: Path, tmp_path: Path) -> None:
    questions = [dev_question(question=TRAIN_QUESTION), QUESTIONS[1]]
    built(data, tmp_path, questions)

    code, output = run(["check"], data, tmp_path, questions)

    assert code == 1
    assert "dev-001: the question is too close to Train question t1" in output
    assert TRAIN_QUESTION not in output


def test_check_fails_a_case_below_the_minimum_of_answer_kinds(data: Path, tmp_path: Path) -> None:
    built(data, tmp_path)

    code, output = run(["check"], data, tmp_path, QUESTIONS, min_kinds=3)

    assert code == 1
    assert "case case-e has 2 answer kind(s); the spec asks for at least 3." in output


def test_check_show_prints_each_question_for_review(data: Path, tmp_path: Path) -> None:
    built(data, tmp_path)

    code, output = run(["check", "--show"], data, tmp_path, QUESTIONS)

    assert code == 0
    assert "dev-001 [tune, difference]" in output
    assert "  A: It rose by 50.50 GWh." in output
    assert "  E: book.xlsx, sheet Data, cell C2" in output
    assert "  raw: book.xlsx, sheet Data, cell C2: stored 250.5, displayed None" in output


@pytest.mark.parametrize("command", ["build", "check"])
def test_a_spec_error_exits_with_2(data: Path, tmp_path: Path, command: str) -> None:
    code, output = run([command], data, tmp_path, [dev_question(recipe="guess")])

    assert code == 2
    assert "Error: dev-001 uses the unknown recipe 'guess'." in output


def test_a_missing_data_folder_exits_with_2(tmp_path: Path) -> None:
    out = io.StringIO()

    assert main(["check"], {}, tmp_path / "no.toml", out) == 2
    assert out.getvalue().startswith("Error: Set the data folder")


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["devset.py", "check"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(__file__).parents[2] / "dev" / "tools" / "devset.py"), run_name="__main__")

    assert exit_info.value.code == 2


def test_a_damaged_source_exits_with_2(tmp_path: Path) -> None:
    data = make_data(tmp_path, {"SRC_x": ("book.xlsx", xlsx_bytes(tmp_path)), "SRC_g": ("zones.geojson", b"[")})
    question = dev_question(source_ids=["SRC_x", "SRC_g"], recipe="area", answer="{hectares:.2f} ha.",
                            params={"source": "SRC_g", "reference": "1/A1"})

    code, output = run(["build"], data, tmp_path, [question])

    assert code == 2
    assert output.startswith("Error: dev-001: zones.geojson cannot be read as GeoJSON")
