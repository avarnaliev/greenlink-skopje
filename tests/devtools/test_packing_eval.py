"""The measurement of packing on Train and the dev set (package V2 plan, step 17b, 16.11.2026): aggregates only, no
model and no cloud session."""

import io
import json
import runpy
import sys
from pathlib import Path

import pytest

import packing_eval
from conftest import TRAIN_COLUMNS, question_row, write_csv
from devfixtures import hashed_data
from genai_skopje.config import ENV_VAR
from test_sheets import build_xlsx


def cells(row_number: int, *values: object) -> str:
    out = "".join(f'<c r="{column}{row_number}"><v>{value}</v></c>' if isinstance(value, (int, float)) else
                  f'<c r="{column}{row_number}" t="inlineStr"><is><t>{value}</t></is></c>'
                  for column, value in zip("ABCD", values))
    return f'<row r="{row_number}">{out}</row>'


RESULTS = (cells(1, "Water use") + cells(2, "Area", 2010, 2031, 2032) + cells(4, "Total", 3150.5, 4273.2, 4418.93)
           + cells(6, "Northfield", 2010, 2031, 2032) + cells(7, "Parks", 611.2, 700, 710))


def row(qid: str, text: str, evidence: list[str]) -> dict:
    return question_row(qid, ["SRC_e"], case="case-e") | {"Question": text, "Answer": "An answer.",
                                                          "Evidence": json.dumps(evidence)}


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    book = build_xlsx(tmp_path / "built.xlsx", {"Results": RESULTS}).read_bytes()
    data = hashed_data(tmp_path, {"SRC_e": ("water.xlsx", book, "Train"), "SRC_x": ("secret.csv", b"a,b\n", "Test")})
    write_csv(data / "Train.csv", TRAIN_COLUMNS, [
        row("t1", "How much did the total rise from 2031 to 2032?",
            ["water.xlsx, sheet Results, cell D4", "water.xlsx, sheet Results, cell B4"]),
        row("t2", "What did the parks use?", ["water.xlsx, Results row 7"])])
    dev = tmp_path / "dev"
    dev.mkdir()
    write_csv(dev / "dev.csv", TRAIN_COLUMNS, [row("d1", "What was the total in 2032?",
                                                    ["water.xlsx, sheet Results, cell D4"])])
    return data, dev


def run(folders: tuple[Path, Path], *args: str) -> tuple[int, str]:
    data, dev = folders
    out = io.StringIO()
    code = packing_eval.main(list(args), {ENV_VAR: str(data)}, data / "absent.toml", out, dev)
    return code, out.getvalue()


def test_the_measurement_prints_aggregates_of_the_packs(folders: tuple[Path, Path]) -> None:
    code, output = run(folders)

    assert code == 0, output
    assert "Packing on train + dev: 3 questions" in output
    assert "Evidence tokens: p50 " in output and " p95 " in output and " max " in output
    assert "Guide tokens: max 0" in output
    assert "Evidence items: included " in output and " dropped " in output and " cut " in output
    # D4 is projected for both questions; B4 (2010) is not, but the hit row 4 gives all its cells (review round 4).
    assert "Gold workbook cells with a cell label: 3 of 3" in output
    assert "t1" not in output and "Total" not in output and "secret" not in output


def test_holdout_reads_only_the_holdout_file(folders: tuple[Path, Path]) -> None:
    data, dev = folders
    write_csv(dev / "holdout.csv", TRAIN_COLUMNS, [row("h1", "What was the total in 2031?",
                                                        ["water.xlsx, sheet Results, cell C4"])])
    (data / "Train.csv").unlink()

    code, output = run(folders, "--holdout")

    assert code == 0, output
    assert "Packing on holdout: 1 questions" in output and "with a cell label: 1 of 1" in output


def test_a_missing_data_folder_exits_with_2(folders: tuple[Path, Path]) -> None:
    out = io.StringIO()

    assert packing_eval.main([], {}, folders[0] / "absent.toml", out, folders[1]) == 2
    assert out.getvalue().startswith("Error: ")


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["packing_eval.py"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(packing_eval.__file__)), run_name="__main__")

    assert exit_info.value.code == 2
