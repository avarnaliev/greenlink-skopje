import io
import json
import re
import runpy
import sys
from pathlib import Path

import pytest

from conftest import dev_row, write_dev
from genai_skopje.cli import main
from genai_skopje.config import ENV_VAR
from genai_skopje.submission import Answer, write_submission


def run(args: list[str], data_dir: Path | None, tmp_path: Path) -> tuple[int, str]:
    out = io.StringIO()
    environ = {ENV_VAR: str(data_dir)} if data_dir else {}
    return main(args, environ, tmp_path / "absent.toml", out), out.getvalue()


APPROXIMATE = ["(approximate:", "see", "genai_skopje.scoring)"]


def columns(out: str) -> list[list[str]]:
    return [line.split() for line in out.splitlines()]


def write_predictions(tmp_path: Path, answers: dict[str, str]) -> Path:
    path = tmp_path / "predictions.json"
    path.write_text(json.dumps({qid: {"answer": text, "evidence": []} for qid, text in answers.items()}),
                    encoding="utf-8")
    return path


def test_a_valid_submission_passes(data_dir: Path, tmp_path: Path) -> None:
    path = write_submission(tmp_path / "Submission.md", ["q2", "q1"],
                            {"q1": Answer("One.", ()), "q2": Answer("Two.", ("SRC_a | table.csv, row 1 | two",))})

    code, out = run(["validate", str(path)], data_dir, tmp_path)

    assert code == 0
    assert "OK: 2 questions" in out


def test_an_invalid_submission_lists_its_problems_and_fails(data_dir: Path, tmp_path: Path) -> None:
    path = tmp_path / "Submission.md"
    path.write_text("# Submission\n\n## q1\n\nOne.\n\n### Evidence\n\n", encoding="utf-8")

    code, out = run(["validate", str(path)], data_dir, tmp_path)

    assert code == 1
    assert "q2 is missing." in out


def test_a_missing_submission_file_is_a_usage_error(data_dir: Path, tmp_path: Path) -> None:
    code, out = run(["validate", str(tmp_path / "nope.md")], data_dir, tmp_path)

    assert code == 2
    assert "nope.md" in out


def test_the_dev_score_is_printed_per_question_domain_and_overall(data_dir: Path, tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({"t1": {"answer": "3.48 ha", "evidence": ["SRC_b | plan.pdf, page 2 | area"]}}),
                           encoding="utf-8")

    code, out = run(["score-dev", str(predictions)], data_dir, tmp_path)

    assert code == 0
    assert ["t1", "v1", "1.000", "fair", "1.000"] in columns(out)
    assert ["transport", "v1", "1.000", "fair", "1.000"] in columns(out)
    assert ["overall", "v1", "1.000"] in [line[:3] for line in columns(out)]
    assert ["overall", "fair", "1.000"] in [line[:3] for line in columns(out)]


def test_predictions_for_unknown_questions_are_warned_about(data_dir: Path, tmp_path: Path) -> None:
    # A mistyped ID used to score 0 without a word (review, 15.11.2026).
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({"t1x": {"answer": "3.48", "evidence": []}}), encoding="utf-8")

    code, out = run(["score-dev", str(predictions)], data_dir, tmp_path)

    assert code == 0
    assert "Warning: no Train question t1x" in out


def test_without_dev_files_the_output_is_unchanged(data_dir: Path, tmp_path: Path) -> None:
    # Guard: `--dev` must not change the output of a plain score-dev (15.11.2026).
    predictions = write_predictions(tmp_path, {"t1": "3.48 ha", "zz": "1"})

    code, out = run(["score-dev", str(predictions)], data_dir, tmp_path)

    assert code == 0
    # Aligned columns (review round 1, 17.11.2026): the labels are padded to the longest one.
    assert out.splitlines() == ["Warning: no Train question zz; its prediction is ignored.",
                                "t1         v1   0.800  fair 0.800",
                                "transport  v1   0.800  fair 0.800",
                                "overall    v1   0.800  (approximate: see genai_skopje.scoring)",
                                "overall    fair 0.800  (approximate: see genai_skopje.scoring)"]


def test_each_dev_file_gets_its_own_overall_lines(data_dir: Path, tmp_path: Path) -> None:
    first = write_dev(tmp_path / "first.csv", [dev_row("d1")])
    second = write_dev(tmp_path / "second.csv", [dev_row("d2", answer="It is 7 hectares.")])
    predictions = write_predictions(tmp_path, {"t1": "3.48 ha", "d1": "2.5 ha", "d2": "8 ha"})

    code, out = run(["score-dev", str(predictions), "--dev", str(first), "--dev", str(second)], data_dir, tmp_path)

    assert code == 0
    assert columns(out) == [["t1", "v1", "0.800", "fair", "0.800"], ["d1", "v1", "0.800", "fair", "0.800"],
                            ["d2", "v1", "0.000", "fair", "0.000"], ["transport", "v1", "0.600", "fair", "0.600"],
                            ["overall", "train", "v1", "0.800"], ["overall", "train", "fair", "0.800"],
                            ["overall", "first.csv", "v1", "0.800"], ["overall", "first.csv", "fair", "0.800"],
                            ["overall", "second.csv", "v1", "0.000"], ["overall", "second.csv", "fair", "0.000"],
                            ["overall", "all", "v1", "0.600", *APPROXIMATE],
                            ["overall", "all", "fair", "0.600", *APPROXIMATE]]
    assert len({re.search(r"  (v1 |fair )", line).start() for line in out.splitlines()}) == 1


def test_the_fair_column_leaves_out_numbers_the_context_gives(data_dir: Path, tmp_path: Path) -> None:
    dev = write_dev(tmp_path / "dev.csv", [dev_row("d1", answer="It is 7 hectares in 2016.")
                                           | {"Context": "Use the plan of 2016."}])
    predictions = write_predictions(tmp_path, {"d1": "7 ha"})

    code, out = run(["score-dev", str(predictions), "--dev", str(dev)], data_dir, tmp_path)

    assert code == 0
    assert ["d1", "v1", "0.400", "fair", "0.800"] in columns(out)
    assert ["overall", "dev.csv", "fair", "0.800"] in columns(out)


def test_the_help_names_both_scores(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Review round 1 (17.11.2026).
    with pytest.raises(SystemExit):
        run(["-h"], data_dir, tmp_path)

    assert "v1 and fair" in capsys.readouterr().out


@pytest.mark.parametrize("span", ["2011-2016", "2011/2016"])
def test_the_fair_column_leaves_out_a_span_of_years_in_the_context(data_dir: Path, tmp_path: Path, span: str) -> None:
    # The owner's decision of 17.11.2026 (review round 1): a code holds a letter, so a span is two numbers.
    dev = write_dev(tmp_path / "dev.csv", [dev_row("d1", answer="It is 7 hectares in 2011 and 9 in 2016.")
                                           | {"Context": f"Use the plans of {span}."}])
    predictions = write_predictions(tmp_path, {"d1": "7 and 9 ha"})

    code, out = run(["score-dev", str(predictions), "--dev", str(dev)], data_dir, tmp_path)

    assert code == 0
    assert [line.split() for line in out.splitlines() if line.startswith("d1 ")] == [
        ["d1", "v1", "0.400", "fair", "0.800"]]


def test_a_wrong_scoring_setting_is_a_usage_error(data_dir: Path, tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text("[scoring]\nmagnitude_only_credit = 2\n", encoding="utf-8")
    out = io.StringIO()

    code = main(["score-dev", str(write_predictions(tmp_path, {"t1": "3.48"}))], {ENV_VAR: str(data_dir)}, config,
                out)

    assert code == 2
    assert "magnitude_only_credit must be from 0 to 1" in out.getvalue()


def test_a_dev_id_that_is_also_a_train_id_is_a_data_error(data_dir: Path, tmp_path: Path) -> None:
    dev = write_dev(tmp_path / "dev.csv", [dev_row("t1")])
    predictions = write_predictions(tmp_path, {"t1": "3.48"})

    code, out = run(["score-dev", str(predictions), "--dev", str(dev)], data_dir, tmp_path)

    assert code == 2
    assert "t1 is in both train and dev.csv" in out


def test_a_missing_dev_file_is_a_data_error(data_dir: Path, tmp_path: Path) -> None:
    predictions = write_predictions(tmp_path, {"t1": "3.48"})

    code, out = run(["score-dev", str(predictions), "--dev", str(tmp_path / "nope.csv")], data_dir, tmp_path)

    assert code == 2
    assert "nope.csv not found" in out


def test_with_dev_files_unknown_predictions_are_warned_about(data_dir: Path, tmp_path: Path) -> None:
    dev = write_dev(tmp_path / "dev.csv", [dev_row("d1")])
    predictions = write_predictions(tmp_path, {"d1": "2.5", "d9": "1"})

    code, out = run(["score-dev", str(predictions), "--dev", str(dev)], data_dir, tmp_path)

    assert code == 0
    assert "Warning: no Train or dev question d9; its prediction is ignored." in out
    assert "d1;" not in out


@pytest.mark.parametrize("content", ["not json", json.dumps(["t1"]), json.dumps({"t1": {"answer": 3}})])
def test_malformed_predictions_are_a_usage_error(data_dir: Path, tmp_path: Path, content: str) -> None:
    predictions = tmp_path / "predictions.json"
    predictions.write_text(content, encoding="utf-8")

    code, out = run(["score-dev", str(predictions)], data_dir, tmp_path)

    assert code == 2
    assert "predictions" in out


def test_a_submission_that_is_not_utf8_is_a_usage_error(data_dir: Path, tmp_path: Path) -> None:
    # `>` in Windows PowerShell 5.1 writes UTF-16 (review, 15.11.2026).
    path = tmp_path / "Submission.md"
    path.write_text("# Submission\n", encoding="utf-16")

    code, out = run(["validate", str(path)], data_dir, tmp_path)

    assert code == 2
    assert "not UTF-8" in out


def test_validate_reports_a_bom_in_the_submission(data_dir: Path, tmp_path: Path) -> None:
    # Guard: validate must read plain utf-8 so the BOM stays visible to the check (second review, 15.11.2026).
    path = write_submission(tmp_path / "Submission.md", ["q2", "q1"],
                            {"q1": Answer("One.", ()), "q2": Answer("Two.", ())})
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())

    code, out = run(["validate", str(path)], data_dir, tmp_path)

    assert code == 1
    assert "BOM" in out


def test_predictions_with_a_bom_are_read(data_dir: Path, tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.json"
    predictions.write_text(json.dumps({"t1": {"answer": "3.48", "evidence": []}}), encoding="utf-8-sig")

    code, _ = run(["score-dev", str(predictions)], data_dir, tmp_path)

    assert code == 0


def test_a_missing_data_folder_setting_is_reported(tmp_path: Path) -> None:
    code, out = run(["validate", "x.md"], None, tmp_path)

    assert code == 2
    assert ENV_VAR in out


def test_broken_challenge_data_is_reported(data_dir: Path, tmp_path: Path) -> None:
    (data_dir / "Test.csv").unlink()

    code, out = run(["validate", "x.md"], data_dir, tmp_path)

    assert code == 2
    assert "Test.csv" in out


def test_python_dash_m_runs_the_command_line(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_VAR, str(data_dir))
    monkeypatch.setattr(sys, "argv", ["genai_skopje", "validate", str(data_dir / "missing.md")])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("genai_skopje", run_name="__main__")

    assert exit_info.value.code == 2
