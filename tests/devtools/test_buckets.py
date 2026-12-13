"""The failure buckets of a dev run: each question in one bucket, with the points it lost (#679, 19.11.2026)."""

import io
import json
import runpy
import sys
from pathlib import Path

import pytest

import buckets
from buckets import (BucketError, Facts, Row, bucket, facts, near, pack_flags, read_recipes, read_run, report, totals,
                     weights)
from conftest import TRAIN_COLUMNS, question_row, write_csv
from devfixtures import hashed_data
from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import Question, TrainExample
from genai_skopje.locators import Cell, SheetRow
from genai_skopje.packing.model import Counts, Label
from genai_skopje.scoring import Number, Verdict, load_scoring_settings
from genai_skopje.submission import Answer
from gold import Target
from test_sheets import build_xlsx

SETTINGS = load_scoring_settings()


def make(**changes: object) -> Facts:
    base = Facts(answered=True, fair=0.0, v1=0.0, correct=(0.0,), targets=1, unreadable=0, unreached=0, near=False,
                 format_failures=False, computed=True)
    return Facts(**(base.__dict__ | changes))


def example(qid: str = "q1", answer: str = "It rose by 50.50 GWh.", case: str = "c1", domain: str = "d1",
            question: str = "How much did it rise from 2023 to 2024?") -> TrainExample:
    return TrainExample(Question(qid, case, domain, question, "Report to two decimals.", ("SRC_b",)), answer,
                        ("book.xlsx, sheet Data, cell C3",))


# Reading the run.

def test_the_run_log_gives_the_commit_and_the_counters_of_each_answer() -> None:
    text = "\n".join(json.dumps(r) for r in [
        {"type": "run", "commit": "abc"}, {"type": "call_start", "id": "q1"},
        {"type": "answer", "id": "q1", "counters": {"rounds": 0}},
        {"type": "answer", "id": "q1", "counters": {"rounds": 1}}, {"type": "answer", "id": "q2", "counters": {}}])

    assert read_run(text + "\n\n") == ("abc", {"q1": {"rounds": 1}, "q2": {}}, {})


def test_a_run_log_without_a_run_record_has_no_commit() -> None:
    assert read_run("") == (None, {}, {})


def test_the_run_log_gives_the_calls_and_tokens_of_each_answer() -> None:
    # B4 (#681, 20.11.2026): a record without whole numbers for them gives none, never 0.
    text = "\n".join(json.dumps(r) for r in [
        {"type": "answer", "id": "q1", "calls": 2, "tokens": 300, "counters": {}},
        {"type": "answer", "id": "q1", "calls": 3, "tokens": 0, "counters": {}},
        {"type": "answer", "id": "q2", "counters": {}},
        {"type": "answer", "id": "q3", "calls": True, "tokens": "9", "counters": {}}])

    assert read_run(text)[2] == {"q1": (3, 0)}


@pytest.mark.parametrize("line", ["{not json", "[1, 2]", '{"type": "answer", "counters": {}}',
                                  '{"type": "answer", "id": "q1", "counters": [1]}'])
def test_a_malformed_run_log_line_is_an_error_with_its_line_number(line: str) -> None:
    with pytest.raises(BucketError, match="line 2"):
        read_run('{"type": "run", "commit": "abc"}\n' + line)


def test_the_recipe_of_each_dev_question_comes_from_the_spec() -> None:
    spec = ('min_kinds = 4\n[[question]]\nid = "dev-a"\nrecipe = "marker"\n'
            '[[question]]\nid = "dev-b"\nrecipe = "share"\n')

    assert read_recipes(spec) == {"dev-a": "marker", "dev-b": "share"}


def test_a_spec_that_is_not_toml_is_an_error() -> None:
    with pytest.raises(BucketError, match="not valid TOML"):
        read_recipes("[[question]\n")


# The pack the model saw.

COUNTS = Counts(included=15, dropped=1, cut=2, evidence_tokens=3500, guide_tokens=290)
COUNTERS = {"included": 15, "dropped": 1, "cut": 2, "evidence_tokens": 3500, "rounds": 0}


def test_a_pack_that_matches_the_run_has_no_flags() -> None:
    assert pack_flags(COUNTS, COUNTERS) == ()


@pytest.mark.parametrize("field", ["included", "dropped", "cut", "evidence_tokens"])
def test_a_pack_that_differs_from_the_run_by_one_is_a_mismatch(field: str) -> None:
    assert pack_flags(COUNTS, COUNTERS | {field: COUNTERS[field] + 1}) == ("pack_mismatch",)


def test_a_follow_up_round_and_a_missing_answer_record_are_flagged() -> None:
    assert pack_flags(COUNTS, COUNTERS | {"rounds": 1}) == ("follow_up",)
    assert pack_flags(COUNTS, COUNTERS | {"rounds": 1, "cut": 0}) == ("pack_mismatch", "follow_up")
    assert pack_flags(COUNTS, None) == ("no_answer_record",)


# The facts of one question.

def labels(*cells: str) -> list[Label]:
    return [Label(f"E{i}", "SRC_b", "book.xlsx", Cell("Data", c), "") for i, c in enumerate(cells)]


GOLD = [Target("q1", ("SRC_b",), Cell("Data", "C3")), Target("q1", ("SRC_b",), Cell("Data", "B3"))]


def test_the_facts_of_a_right_answer_with_its_gold_in_the_pack() -> None:
    found = facts(example(), Answer("It rose by 50.50 GWh.", ("SRC_b | book.xlsx, sheet Data, cell C3 | x",)), GOLD,
                  labels("C3", "B3"), set(), "difference", COUNTERS | {"format_failures": []}, SETTINGS)

    assert found == Facts(answered=True, fair=1.0, v1=1.0, correct=(1.0,), targets=2, unreadable=0, unreached=0,
                          near=False, format_failures=False, computed=True)


def test_the_facts_of_a_missing_answer_from_an_unreadable_source() -> None:
    found = facts(example(), None, GOLD, labels("C3"), {"SRC_b"}, "difference", None, SETTINGS)

    assert found == Facts(answered=False, fair=0.0, v1=0.0, correct=(0.0,), targets=2, unreadable=2, unreached=1,
                          near=False, format_failures=False, computed=True)


def test_a_target_with_another_readable_source_is_not_unreadable() -> None:
    gold = [Target("q1", ("SRC_b", "SRC_c"), SheetRow("Data", 3))]

    assert facts(example(), None, gold, [], {"SRC_b"}, "share", None, SETTINGS).unreadable == 0
    assert facts(example(), None, [Target("q1", (), None)], [], {"SRC_b"}, "share", None, SETTINGS).unreadable == 0


def test_a_marker_or_an_answer_without_numbers_needs_no_computation() -> None:
    assert not facts(example(), None, GOLD, [], set(), "marker", None, SETTINGS).computed
    assert not facts(example(answer="No, it is not recorded."), None, GOLD, [], set(), "date", None,
                     SETTINGS).computed
    assert facts(example(), None, GOLD, [], set(), None, None, SETTINGS).computed


def test_format_failures_of_the_run_are_a_fact() -> None:
    assert facts(example(), None, GOLD, [], set(), "share", COUNTERS | {"format_failures": ["json"]},
                 SETTINGS).format_failures


def test_a_wrong_number_with_the_right_value_at_other_decimals_is_near() -> None:
    found = facts(example(answer="It rose by 50.46 GWh."), Answer("It rose by 50.5 GWh.", ()), GOLD, [], set(),
                  "difference", None, SETTINGS)

    assert found.near and found.correct == (0.0,)


# The rules.

@pytest.mark.parametrize("changes, expected", [
    ({"fair": 1.0, "correct": (1.0,)}, "OK"),
    ({"fair": 1.0, "unreached": 1}, "OK"),
    ({"unreadable": 1, "unreached": 1}, "R1"),
    ({"unreached": 1, "correct": (1.0,), "fair": 0.8}, "R2"),
    ({"correct": (1.0, 1.0), "fair": 0.999999}, "E1"),
    ({"correct": (1.0, 0.5), "near": True}, "F1"),
    ({"correct": (1.0,), "fair": 0.9, "format_failures": True, "near": True}, "E1"),
    ({"format_failures": True}, "F1"),
    ({}, "C1"),
    ({"computed": False}, "M1"),
    ({"answered": False, "correct": (0.0,)}, "C1"),
])
def test_each_question_gets_the_first_bucket_whose_rule_holds(changes: dict, expected: str) -> None:
    assert bucket(make(**changes)) == expected


@pytest.mark.parametrize("prediction, expected", [
    ("50.5", True), ("50.49", False), ("-50.46", True), ("50", False), ("51", False), ("50.464", True),
    ("50.47", False), ("no number", False), ("1,050.46", False), ("5,046", True), ("0.5046", True),
    ("6 sources and 7.20 pp", False)])
def test_near_is_the_value_rounded_to_fewer_decimals_or_another_sign_or_scale(prediction: str,
                                                                            expected: bool) -> None:
    assert near([Number(50.46, 2)], (0.0,), prediction) is expected


def test_an_integer_is_near_a_whole_reference_only_when_it_is_that_number() -> None:
    assert near([Number(35.0, 0)], (0.0,), "about 35 days, or 3500 hundredths")
    assert not near([Number(35.0, 0)], (0.0,), "36 days")
    assert not near([Number(5.64, 2)], (0.0,), "6 sources")


def test_a_hundredth_of_the_reference_is_compared_at_two_more_decimals() -> None:
    assert not near([Number(147.0, 0)], (0.0,), "There is 1 zone.")
    assert not near([Number(6.0, 0)], (0.0,), "0 trees are missing.")
    assert not near([Number(12.4, 1)], (0.0,), "about 0.1 of it")
    assert near([Number(12.4, 1)], (0.0,), "a share of 0.124")


def test_near_skips_right_elements_and_verdicts() -> None:
    assert not near([Number(50.5, 2)], (1.0,), "50.5")
    assert not near([Verdict("yes"), Number(7.0, 0)], (0.0, 1.0), "yes 7")


# Points lost.

def test_each_question_weighs_its_share_of_the_overall_score() -> None:
    found = weights([example("a", case="c1", domain="d1"), example("b", case="c1", domain="d1"),
                     example("c", case="c2", domain="d1"), example("d", case="c3", domain="d2")])

    assert found == {"a": 0.125, "b": 0.125, "c": 0.25, "d": 0.5}
    assert weights([]) == {}


def test_bucket_totals_sum_the_points_lost() -> None:
    rows = [Row("a", "R2", make(fair=0.25, v1=0.5), 0.5, ()), Row("b", "R2", make(fair=0.0, v1=0.0), 0.25, ()),
            Row("c", "OK", make(fair=1.0, v1=1.0), 0.25, ())]

    found = totals(rows)

    assert found["R2"] == (2, 1.75, 1.5, 0.625, 0.5)
    assert found["OK"] == (1, 0.0, 0.0, 0.0, 0.0)
    assert found["C1"] == (0, 0.0, 0.0, 0.0, 0.0)
    assert list(found) == list(buckets.BUCKETS)


def test_the_report_says_r2_is_uncertain_when_packs_differ_from_the_run() -> None:
    rows = [Row("a", "R2", make(), 0.5, ("pack_mismatch",)), Row("b", "R2", make(), 0.25, ()),
            Row("c", "C1", make(), 0.25, ("pack_mismatch",))]
    out = io.StringIO()

    report(rows, "abc", 0, True, out)

    assert "R2 is uncertain: 2 pack(s) built again differ from the run's (1 of them in R2); the run's packs are " \
           "not known." in out.getvalue()
    assert "a R2? fair 0.000" in out.getvalue() and "b R2 fair 0.000" in out.getvalue()
    assert "c C1 fair 0.000" in out.getvalue()


def test_the_report_is_silent_on_r2_when_every_pack_matches() -> None:
    out = io.StringIO()

    report([Row("a", "R2", make(), 1.0, ())], "abc", 0, True, out)

    assert "uncertain" not in out.getvalue() and "a R2 fair" in out.getvalue()


def test_show_gives_the_calls_and_tokens_of_each_question_with_their_maximum_and_total() -> None:
    # B4 (#681, 20.11.2026): a question without an answer record shows "–", never 0.
    rows = [Row("a", "OK", make(fair=1.0), 0.5, (), 3, 900), Row("b", "C1", make(), 0.25, (), 0, 0),
            Row("c", "C1", make(), 0.25, ("no_answer_record",))]
    out = io.StringIO()

    report(rows, "abc", 0, True, out)

    lines = out.getvalue().splitlines()
    assert lines[-4].endswith("reached 1/1 - calls 3 tokens 900")
    assert lines[-3].endswith("reached 1/1 - calls 0 tokens 0")
    assert lines[-2].endswith("reached 1/1 no_answer_record calls – tokens –")
    assert lines[-1] == "Per question: calls at most 3, 3 in all; tokens at most 900, 900 in all."


def test_without_any_answer_record_the_maximum_and_total_are_unknown() -> None:
    out = io.StringIO()

    report([Row("a", "C1", make(), 1.0, ("no_answer_record",))], "abc", 0, True, out)

    assert out.getvalue().splitlines()[-1] == "Per question: calls at most –, – in all; tokens at most –, – in all."


def test_without_show_there_are_no_calls_and_tokens() -> None:
    out = io.StringIO()

    report([Row("a", "OK", make(fair=1.0), 1.0, (), 3, 900)], "abc", 0, False, out)

    assert "calls" not in out.getvalue() and "Per question" not in out.getvalue()


# The tool.

def cells(row_number: int, *values: object) -> str:
    out = "".join(f'<c r="{column}{row_number}"><v>{value}</v></c>' if isinstance(value, (int, float)) else
                  f'<c r="{column}{row_number}" t="inlineStr"><is><t>{value}</t></is></c>'
                  for column, value in zip("ABCD", values))
    return f'<row r="{row_number}">{out}</row>'


RESULTS = (cells(1, "Water use") + cells(2, "Area", 2010, 2031, 2032) + cells(4, "Total", 3150.5, 4273.2, 4418.93)
           + cells(6, "Northfield", 2010, 2031, 2032) + cells(7, "Parks", 611.2, 700, 710))
D4 = "water.xlsx, sheet Results, cell D4"


def dev_row(qid: str, text: str, answer: str, evidence: list[str]) -> dict:
    return question_row(qid, ["SRC_e"], case="case-e") | {"Question": text, "Answer": answer,
                                                          "Evidence": json.dumps(evidence)}


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path, Path]:
    book = build_xlsx(tmp_path / "built.xlsx", {"Results": RESULTS}).read_bytes()
    data = hashed_data(tmp_path, {"SRC_e": ("water.xlsx", book, "Train")})
    dev = tmp_path / "dev"
    dev.mkdir()
    write_csv(dev / "dev.csv", TRAIN_COLUMNS, [
        dev_row("d1", "What was the total in 2032?", "The total was 4,418.93.", [D4]),
        dev_row("d2", "How much did the total rise from 2031 to 2032?", "It rose by 145.73.",
                [D4, "water.xlsx, sheet Results, cell C4"])])
    (dev / "questions.toml").write_text('[[question]]\nid = "d1"\nrecipe = "largest"\n[[question]]\nid = "d2"\n'
                                        'recipe = "difference"\n', encoding="utf-8")
    run = tmp_path / "run"
    run.mkdir()
    (run / "predictions.json").write_text(json.dumps({
        "d1": {"answer": "The total was 4,418.93.", "evidence": [f"SRC_e | {D4} | total"]},
        "x9": {"answer": "1", "evidence": []}}), encoding="utf-8")
    (run / "run.jsonl").write_text("\n".join(json.dumps(r) for r in [
        {"type": "run", "commit": "c1133a9cab7b"},
        {"type": "answer", "id": "d1", "calls": 2, "tokens": 340,
         "counters": {"included": 1, "dropped": 0, "cut": 0, "evidence_tokens": 1, "rounds": 0,
                      "format_failures": []}}]), encoding="utf-8")
    return data, dev, run


def run_tool(folders: tuple[Path, Path, Path], *args: str) -> tuple[int, str]:
    data, dev, run = folders
    out = io.StringIO()
    argv = [str(run / "predictions.json"), str(run / "run.jsonl"), "--dev", str(dev / "dev.csv"), "--spec",
            str(dev / "questions.toml"), *args]
    code = buckets.main(argv, {ENV_VAR: str(data)}, data / "absent.toml", out)
    return code, out.getvalue()


def test_the_tool_prints_the_table_of_buckets(folders: tuple[Path, Path, Path]) -> None:
    code, output = run_tool(folders)

    assert code == 0, output
    assert "Buckets of 2 dev questions, run at c1133a9cab7b: pack mismatches 1, follow-up rounds 0, " \
           "no answer record 1, predictions of other questions 1." in output
    assert "OK          1" in output and "C1          1" in output and "R2          0" in output
    assert "Overall: fair 0.500, v1 0.500; lost fair 0.500, v1 0.500." in output
    assert "d1" not in output


def test_show_adds_one_line_per_question(folders: tuple[Path, Path, Path]) -> None:
    code, output = run_tool(folders, "--show")

    assert code == 0, output
    assert "d1 OK fair 1.000 v1 1.000 reached 1/1 pack_mismatch calls 2 tokens 340" in output
    assert "d2 C1 fair 0.000 v1 0.000 reached 2/2 no_answer_record calls – tokens –" in output
    assert output.splitlines()[-1] == "Per question: calls at most 2, 2 in all; tokens at most 340, 340 in all."


def test_a_broken_predictions_file_exits_with_2(folders: tuple[Path, Path, Path]) -> None:
    (folders[2] / "predictions.json").write_text("{", encoding="utf-8")

    code, output = run_tool(folders)

    assert code == 2 and output.startswith("Error: ")


def test_a_missing_run_log_exits_with_2(folders: tuple[Path, Path, Path]) -> None:
    (folders[2] / "run.jsonl").unlink()

    code, output = run_tool(folders)

    assert code == 2 and output.startswith("Error: ")


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["buckets.py", "p.json", "run.jsonl"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(buckets.__file__)), run_name="__main__")

    assert exit_info.value.code == 2
