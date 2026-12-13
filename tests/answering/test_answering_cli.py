"""The command line of answering (package D2 plan, step 3.3, 16.11.2026): `answer` over a set of questions,
`write-submission` from predictions.json in Test order, `calibration-report` of a run log; a predictions file that
names an ID twice is an error for every command that reads one."""

import io
import json
import subprocess
from pathlib import Path

import pytest

import genai_skopje.cli as cli_module
from answerfixtures import DIGEST, challenge_files, chat, folder, ready, reply, train_row
from conftest import TRAIN_COLUMNS, question_row, write_csv
from genai_skopje.cli import main
from genai_skopje.config import ENV_VAR
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture


@pytest.fixture
def cli(tmp_path: Path, fake: FakeServer):
    data, _ = folder(tmp_path)
    challenge_files(data, [train_row("t1"), train_row("t2")], [question_row("q2", ["SRC_t"]),
                                                              question_row("q1", ["SRC_t", "SRC_w"])])
    config = tmp_path / "config.local.toml"
    config.write_text(f'[model]\nendpoint = "{fake.url}"\nname = "m:3b"\ndigest = "{DIGEST}"\n'
                      f'runtime_version = "0.9.1"\nretry_wait_seconds = 0\n', encoding="utf-8")
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir()

    def run(*args: str, data_dir: Path | None = data) -> tuple[int, str]:
        out = io.StringIO()
        environ = {ENV_VAR: str(data_dir)} if data_dir else {}
        return main(list(args), environ, config, out, sleep=lambda seconds: None, dev_dir=dev_dir), out.getvalue()

    run.tmp, run.dev_dir = tmp_path, dev_dir
    ready(fake, chat(reply("It covers 12.5 hectares.")))
    return run


def dev_file(path: Path, *ids: str) -> Path:
    rows = [question_row(qid, ["SRC_t"]) | {"Answer": "It is 12.5 ha.", "Evidence": json.dumps(["notes.txt, line 1"])}
            for qid in ids]
    write_csv(path, TRAIN_COLUMNS, rows)
    return path


def predictions(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_answer_runs_the_train_questions_into_the_out_folder(cli, fake: FakeServer) -> None:
    config = cli.tmp / "config.local.toml"
    config.write_text(config.read_text(encoding="utf-8") + "[answering]\nagent = false\n", encoding="utf-8")
    out_dir = cli.tmp / "results"

    code, out = cli("answer", "--train", "--out", str(out_dir))

    assert code == 0, out
    assert list(predictions(out_dir / "predictions.json")) == ["t1", "t2"]
    run = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert run[0]["type"] == "run" and run[0]["commit"] and run[0]["platform"]
    assert len(fake.bodies("/api/chat")) == 2


def test_limit_answers_the_first_questions_only(cli) -> None:
    code, _ = cli("answer", "--train", "--out", str(cli.tmp / "r"), "--limit", "1")

    assert code == 0 and list(predictions(cli.tmp / "r" / "predictions.json")) == ["t1"]


@pytest.mark.parametrize("args, word", [
    (["--out", "r"], "--train"),
    (["--test", "--train", "--out", "r"], "--test"),
    (["--train", "--out", "r", "--limit", "0"], "--limit"),
])
def test_a_wrong_choice_of_questions_is_a_usage_error(cli, fake: FakeServer, args: list[str], word: str) -> None:
    code, out = cli("answer", *args)

    assert code == 2 and word in out and fake.bodies("/api/chat") == []


def test_answer_runs_dev_files_and_the_holdout_after_train(cli) -> None:
    dev = dev_file(cli.tmp / "mine.csv", "d1")
    dev_file(cli.dev_dir / "holdout.csv", "h1")

    code, _ = cli("answer", "--train", "--dev", str(dev), "--holdout", "--out", str(cli.tmp / "r"))

    assert code == 0 and list(predictions(cli.tmp / "r" / "predictions.json")) == ["t1", "t2", "d1", "h1"]


def test_an_id_in_two_sets_is_a_data_error(cli) -> None:
    code, out = cli("answer", "--train", "--dev", str(dev_file(cli.tmp / "mine.csv", "t2")), "--out",
                    str(cli.tmp / "r"))

    assert code == 2 and "t2" in out


def test_answer_runs_the_test_questions(cli) -> None:
    code, _ = cli("answer", "--test", "--out", str(cli.tmp / "r"))

    assert code == 0 and list(predictions(cli.tmp / "r" / "predictions.json")) == ["q2", "q1"]


def test_an_unavailable_server_is_exit_3(cli, fake: FakeServer) -> None:
    ready(fake, Reply({"error": "down"}, 503))
    config = cli.tmp / "config.local.toml"
    config.write_text(config.read_text(encoding="utf-8") + "[answering]\nmax_consecutive_failures = 2\n",
                      encoding="utf-8")

    assert cli("answer", "--train", "--out", str(cli.tmp / "r"))[0] == 3


def test_a_question_that_failed_is_exit_1(cli, fake: FakeServer) -> None:
    ready(fake, chat("not json"))

    assert cli("answer", "--train", "--out", str(cli.tmp / "r"))[0] == 1


def test_broken_settings_are_a_usage_error(cli) -> None:
    (cli.tmp / "config.local.toml").write_text("[answering]\nmax_citations = 0\n", encoding="utf-8")

    code, out = cli("answer", "--train", "--out", str(cli.tmp / "r"))

    assert code == 2 and "max_citations" in out


def test_answer_without_a_data_folder_is_a_usage_error(cli) -> None:
    code, out = cli("answer", "--train", "--out", str(cli.tmp / "r"), data_dir=None)

    assert code == 2 and "[paths] data_dir" in out


def write(path: Path, entries: dict) -> Path:
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_write_submission_writes_the_test_order_and_checks_it(cli) -> None:
    source = write(cli.tmp / "predictions.json", {
        "q1": {"answer": "One.", "evidence": ["SRC_t | notes.txt, line 1 | One."]},
        "q2": {"answer": "Two.", "evidence": []}})
    target = cli.tmp / "Submission.md"

    code, out = cli("write-submission", str(source), "--out", str(target))

    assert code == 0, out
    text = target.read_text(encoding="utf-8")
    assert text.index("## q2") < text.index("## q1") and "- SRC_t | notes.txt, line 1 | One." in text
    assert "OK: 2 questions" in out


def test_write_submission_with_a_missing_answer_fails(cli) -> None:
    code, out = cli("write-submission", str(write(cli.tmp / "p.json", {"q1": {"answer": "One.", "evidence": []}})),
                    "--out", str(cli.tmp / "Submission.md"))

    assert code == 1 and "q2" in out and not (cli.tmp / "Submission.md").exists()


def test_write_submission_checks_the_sources_of_the_evidence(cli) -> None:
    source = write(cli.tmp / "p.json", {"q1": {"answer": "One.", "evidence": ["SRC_zz | x.csv, row 1 | One."]},
                                        "q2": {"answer": "Two.", "evidence": []}})

    code, out = cli("write-submission", str(source), "--out", str(cli.tmp / "Submission.md"))

    assert code == 1 and "unknown source SRC_zz" in out
    # Review round 1, 16.11.2026: a file that fails its check is not left behind.
    assert sorted(path.name for path in cli.tmp.iterdir() if "Submission" in path.name) == []


def test_a_submission_that_fails_its_check_leaves_the_one_before(cli) -> None:
    target = cli.tmp / "Submission.md"
    target.write_bytes(b"# Submission\nbefore\n")
    source = write(cli.tmp / "p.json", {"q1": {"answer": "One.", "evidence": ["SRC_zz | x.csv, row 1 | One."]},
                                        "q2": {"answer": "Two.", "evidence": []}})

    assert cli("write-submission", str(source), "--out", str(target))[0] == 1
    assert target.read_bytes() == b"# Submission\nbefore\n"
    assert sorted(path.name for path in cli.tmp.iterdir() if "Submission" in path.name) == ["Submission.md"]


def test_a_valid_submission_replaces_the_one_before(cli) -> None:
    target = cli.tmp / "Submission.md"
    target.write_bytes(b"old")
    source = write(cli.tmp / "p.json", {"q1": {"answer": "One.", "evidence": []},
                                        "q2": {"answer": "Two.", "evidence": []}})

    assert cli("write-submission", str(source), "--out", str(target))[0] == 0
    assert target.read_text(encoding="utf-8").startswith("# Submission\n\n## q2")
    assert sorted(path.name for path in cli.tmp.iterdir() if "Submission" in path.name) == ["Submission.md"]


@pytest.mark.parametrize("command", [["write-submission", "--out", "S.md"], ["score-dev"]])
def test_a_predictions_file_that_names_an_id_twice_is_an_error(cli, command: list[str]) -> None:
    path = cli.tmp / "p.json"
    path.write_text('{"q1": {"answer": "a", "evidence": []}, "q1": {"answer": "b", "evidence": []}}',
                    encoding="utf-8")

    code, out = cli(command[0], str(path), *command[1:])

    assert code == 2 and "q1 twice" in out


def finish(qid: str, estimate: int, prompt: int | None) -> dict:
    return {"type": "call_finish", "id": qid, "status": "ok", "generated": 5, "done_reason": "stop",
            "eval_count": 5, "prompt_eval_count": prompt, "seconds": 1.0, "estimate": estimate}


def test_the_calibration_report_gives_the_ratio_and_a_suggested_scale(cli) -> None:
    log = cli.tmp / "run.jsonl"
    log.write_text("".join(json.dumps(entry) + "\n" for entry in (
        {"type": "run"}, finish("a", 1000, 900), finish("a", 1000, 5000), finish("b", 1000, 1105),
        finish("c", 0, 50), finish("d", 1000, None), finish("e", 1000, 1000), {"type": "answer", "id": "a"})),
        encoding="utf-8")

    code, out = cli("calibration-report", str(log))

    assert code == 0
    assert out.splitlines() == [
        "First calls with a prompt count: 3",
        "Prompt tokens counted by the server per estimated token: p50 1.000, p95 1.105",
        "Suggested estimate_scale: 1.11 (now 1.00). Nothing was changed; set it under [model] in config.local.toml."]


def test_the_suggested_scale_grows_with_the_present_one(cli) -> None:
    log = write(cli.tmp / "run.jsonl", {})
    log.write_text(json.dumps(finish("a", 1000, 1200)) + "\n", encoding="utf-8")
    (cli.tmp / "config.local.toml").write_text("[model]\nestimate_scale = 1.5\n", encoding="utf-8")

    code, out = cli("calibration-report", str(log))

    assert code == 0 and "p50 1.200, p95 1.200" in out and "Suggested estimate_scale: 1.80 (now 1.50)" in out


def test_a_log_without_first_calls_gives_no_suggestion(cli) -> None:
    log = cli.tmp / "run.jsonl"
    log.write_text('{"type": "run"}\nnot json\n' + json.dumps(finish("a", 1000, None)) + "\n", encoding="utf-8")

    code, out = cli("calibration-report", str(log))

    assert code == 1 and "No first call" in out


def test_a_missing_run_log_is_a_usage_error(cli) -> None:
    code, out = cli("calibration-report", str(cli.tmp / "none.jsonl"))

    assert code == 2 and "none.jsonl" in out


def test_the_holdout_of_the_repository_is_the_default() -> None:
    assert (cli_module.DEV_DIR / "holdout.csv").is_file()


@pytest.mark.parametrize("code, output, commit", [(0, "ab12-dirty\n", "ab12-dirty"), (0, " \n", "unknown"),
                                                  (128, "ab12\n", "unknown")])
def test_the_commit_is_what_git_describes_of_the_code(monkeypatch: pytest.MonkeyPatch, code: int, output: str,
                                                      commit: str) -> None:
    calls = []

    def git(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(argv)
        return subprocess.CompletedProcess(argv, code, output, "")

    monkeypatch.setattr(cli_module.subprocess, "run", git)

    assert cli_module._commit() == commit
    assert calls == [["git", "-C", str(cli_module.REPO), "describe", "--always", "--dirty", "--abbrev=40"]]


def test_the_commit_is_unknown_outside_a_git_checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli_module, "REPO", tmp_path)

    assert cli_module._commit() == "unknown"


def test_the_commit_is_unknown_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(cli_module.subprocess, "run", missing)

    assert cli_module._commit() == "unknown"


# The agent's trace (#680, 20.11.2026): for Train and dev runs only, next to the run log.

def with_trace(cli) -> None:
    config = cli.tmp / "config.local.toml"
    config.write_text(config.read_text(encoding="utf-8") + "[answering]\ntrace = true\n", encoding="utf-8")


def test_a_test_run_with_the_trace_on_is_refused(cli, fake: FakeServer) -> None:
    with_trace(cli)

    code, out = cli("answer", "--test", "--out", str(cli.tmp / "r"))

    assert code == 2 and "trace" in out and fake.bodies("/api/chat") == []


@pytest.mark.parametrize("trace, expected", [(True, "trace.jsonl"), (False, None)])
def test_a_train_run_gets_the_trace_next_to_its_run_log_when_it_is_on(cli, monkeypatch: pytest.MonkeyPatch,
                                                                      trace: bool, expected: str | None) -> None:
    seen = []
    monkeypatch.setattr(cli_module, "run_questions", lambda questions, inputs, *args, **kwargs: seen.append(inputs)
                        or 0)
    if trace:
        with_trace(cli)

    assert cli("answer", "--train", "--out", str(cli.tmp / "r"))[0] == 0
    assert seen[0].trace == (cli.tmp / "r" / expected if expected else None)
