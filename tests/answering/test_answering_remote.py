"""The runner of a cloud job (package D2 plan, step 3.4, 16.11.2026): started by remote_vm.py answer-bg with its argv,
it writes the typed run log and predictions.json into the results folder, which remote_vm.py status reads. The model
server is the fake one; nothing leaves this machine."""

import io
import json
import runpy
import sys
from pathlib import Path

import pytest

import remote_vm
from answerfixtures import DIGEST, PINS, challenge_files, chat, folder, ready, reply, train_row
from conftest import TRAIN_COLUMNS, question_row, write_csv
from genai_skopje.answering import remote
from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import load_prompts
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

RUNNER = "genai_skopje.answering.remote"


def job_root(tmp_path: Path, fake: FakeServer, **spec: object) -> Path:
    """A job folder as remote_vm.py leaves it before answer-bg: the inbox's job.json and the unpacked data."""
    root = tmp_path / "root"
    data, _ = folder(root)
    challenge_files(data, [train_row("t1"), train_row("t2")], [question_row("q1", ["SRC_t"])])
    (root / "inbox").mkdir()
    job = {"job": "j1", "commit": "c" * 40, "set": "Train", "question_count": 2, "inputs": ["Sources.zip"],
           "sources_archive": "Sources.zip", "runner": RUNNER, "model": {"endpoint": fake.url} | PINS,
           "server": {"archive_url": "https://example.org/srv.tgz", "archive_sha256": "0" * 64, "binary": "bin/srv",
                      "env": {"SERVER_HOST": "127.0.0.1:11434"}}} | spec
    (root / "inbox" / "job.json").write_text(json.dumps(job), encoding="utf-8")
    return root


def effects(spawned: list) -> remote_vm.Effects:
    def spawn(argv: list[str], log: Path, env: object) -> int:
        spawned.append(argv)
        return 4242

    return remote_vm.Effects(run=None, spawn=spawn, download=None, alive=lambda pid: False, sleep=None,
                             now=lambda: 100.0, server=None)


def start(root: Path) -> list[str]:
    """The argv that answer-bg gives the runner, after `python -m RUNNER`."""
    spawned: list = []
    remote_vm.answer_bg(remote_vm.load_job(root), effects(spawned), io.StringIO())
    assert spawned[0][1:3] == ["-m", RUNNER]
    return spawned[0][3:]


def status(root: Path) -> dict:
    out = io.StringIO()
    remote_vm.status(remote_vm.load_job(root), effects([]), out)
    return json.loads(out.getvalue())


def test_the_runner_answers_the_job_and_status_reads_its_log(tmp_path: Path, fake: FakeServer) -> None:
    ready(fake, chat(reply("It covers 12.5 hectares.")))
    root = job_root(tmp_path, fake, settings={"answering": {"agent": False}})
    out = io.StringIO()

    code = remote.main(start(root), out, sleep=lambda seconds: None)

    assert code == 0, out.getvalue()
    found = status(root)
    assert (found["answered"], found["failures"], found["total"], found["calls"], found["tokens"]) == (2, 0, 2, 2, 40)
    results = root / "results"
    assert list(json.loads((results / "predictions.json").read_text(encoding="utf-8"))) == ["t1", "t2"]
    run = json.loads((results / "run.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert (run["commit"], run["model_digest"]) == ("c" * 40, DIGEST)
    assert (root / "cache").is_dir()


def test_the_local_settings_of_the_job_are_used_on_the_machine(tmp_path: Path, fake: FakeServer) -> None:
    # The owner's decision of 16.11.2026: [answering], [packing], [retrieval] and [readers] go with the job.
    ready(fake, chat(reply()))
    root = job_root(tmp_path, fake, settings={"packing": {"evidence_max_tokens": 4000}})
    config = tmp_path / "config.local.toml"
    pins = {"endpoint": fake.url} | PINS
    config.write_text("[model]\n" + "".join(f"{key} = {json.dumps(value)}\n" for key, value in pins.items())
                      + "[packing]\nevidence_max_tokens = 4000\n", encoding="utf-8")
    here = load_run_settings(config)

    there = remote.job_settings(json.loads((root / "inbox" / "job.json").read_text(encoding="utf-8")))

    assert there.packing.evidence_max_tokens == 4000 and there == here
    assert remote.main(start(root), io.StringIO(), sleep=lambda seconds: None) == 0
    run = json.loads((root / "results" / "run.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert run["settings_hash"] == here.run_hash(load_prompts().hashes)


def test_a_job_without_local_settings_runs_on_the_defaults(tmp_path: Path, fake: FakeServer) -> None:
    root = job_root(tmp_path, fake)

    assert remote.job_settings(json.loads((root / "inbox" / "job.json").read_text(encoding="utf-8"))) == \
        load_run_settings(None, {"endpoint": fake.url} | PINS)


def test_a_failed_answer_is_a_failure_in_status(tmp_path: Path, fake: FakeServer) -> None:
    ready(fake, chat("not json"))
    root = job_root(tmp_path, fake)

    code = remote.main(start(root), io.StringIO(), sleep=lambda seconds: None)

    assert code == 1
    assert (status(root)["answered"], status(root)["failures"]) == (0, 2)


def test_the_dev_set_is_read_from_the_code_folder(tmp_path: Path, fake: FakeServer) -> None:
    ready(fake, chat(reply()))
    root = job_root(tmp_path, fake, set="dev", dev_file="dev/mine.csv", question_count=1)
    dev = root / "code" / "dev"
    dev.mkdir(parents=True)
    rows = [question_row("d1", ["SRC_t"]) | {"Answer": "x", "Evidence": json.dumps(["notes.txt, line 1"])}]
    write_csv(dev / "mine.csv", TRAIN_COLUMNS, rows)

    assert remote.main(start(root), io.StringIO(), sleep=lambda seconds: None) == 0
    assert status(root)["answered"] == 1


def test_the_test_set_is_answered(tmp_path: Path, fake: FakeServer) -> None:
    ready(fake, chat(reply()))
    root = job_root(tmp_path, fake, set="Test", question_count=1)

    assert remote.main(start(root), io.StringIO(), sleep=lambda seconds: None) == 0
    assert status(root)["answered"] == 1


@pytest.mark.parametrize("spec, word", [({"set": "Other"}, "set"), ({"model": {"name": 3}}, "name"),
                                        ({"settings": {"paths": {"data_dir": "x"}}}, "paths"),
                                        ({"settings": {"packing": {"evidence_max_tokens": 0}}}, "evidence_max_tokens")])
def test_an_unusable_job_is_exit_2(tmp_path: Path, fake: FakeServer, spec: dict, word: str) -> None:
    root = job_root(tmp_path, fake)
    path = root / "inbox" / "job.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | spec), encoding="utf-8")
    out = io.StringIO()

    assert remote.main(["--root", str(root), "--job", str(path), "--out", str(root / "r.jsonl")], out) == 2
    assert word in out.getvalue()


def test_a_missing_job_file_is_exit_2(tmp_path: Path) -> None:
    out = io.StringIO()

    assert remote.main(["--root", str(tmp_path), "--job", str(tmp_path / "none.json"), "--out",
                        str(tmp_path / "r.jsonl")], out) == 2
    assert "none.json" in out.getvalue()


def test_python_dash_m_runs_the_runner(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
                                       tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "argv", [RUNNER, "--root", str(tmp_path), "--job", str(tmp_path / "none.json"),
                                      "--out", str(tmp_path / "r.jsonl")])
    # Run as a fresh module, as `python -m` does.
    monkeypatch.delitem(sys.modules, RUNNER)

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module(RUNNER, run_name="__main__")

    assert exit_info.value.code == 2 and "none.json" in capsys.readouterr().out


# The agent's trace (#680, 20.11.2026): for Train and dev jobs only, next to the run log.

def test_a_test_job_with_the_trace_on_is_exit_2(tmp_path: Path, fake: FakeServer) -> None:
    root = job_root(tmp_path, fake, set="Test", question_count=1, settings={"answering": {"trace": True}})
    out = io.StringIO()

    assert remote.main(start(root), out, sleep=lambda seconds: None) == 2
    assert "trace" in out.getvalue() and fake.bodies("/api/chat") == []


@pytest.mark.parametrize("trace, expected", [(True, "trace.jsonl"), (False, None)])
def test_a_train_job_gets_the_trace_next_to_its_run_log_when_it_is_on(tmp_path: Path, fake: FakeServer,
                                                                      monkeypatch: pytest.MonkeyPatch, trace: bool,
                                                                      expected: str | None) -> None:
    seen = []
    monkeypatch.setattr(remote, "run_questions", lambda questions, inputs, *args, **kwargs: seen.append(inputs) or 0)
    root = job_root(tmp_path, fake, settings={"answering": {"trace": trace}})
    argv = start(root)

    assert remote.main(argv, io.StringIO(), sleep=lambda seconds: None) == 0
    out = Path(argv[argv.index("--out") + 1])
    assert seen[0].trace == (out.with_name(expected) if expected else None)
