"""The local driver of a run on the cloud machine (package D1 plan, 16.11.2026). The cloud CLI is a fake that
keeps the machine's files in memory: nothing here starts a machine, spends a unit or opens a connection. git runs
for real, in a temporary repository."""

import hashlib
import io
import json
import re
import os
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
from pathlib import Path

import pytest

import remote_job
import remote_vm
from conftest import TEST_COLUMNS, TRAIN_COLUMNS, dev_row, question_row, write_csv
from devfixtures import hashed_data
from procfixtures import FAMILY, clean_scratch, command_for, gone, kill, running  # noqa: F401 - a fixture
from genai_skopje.answering import remote
from genai_skopje.answering.config import load_run_settings
from genai_skopje.config import ENV_VAR

CLI = "cloud-cli"
KEY = "keys/id_test"
ROOT = "/work/genai"
DIGEST = "d" * 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.org",
                    "-c", "core.autocrlf=false", *args], check=True, capture_output=True)


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # One commit for the module; each test gets a copy (git is slow to start on Windows).
    path = tmp_path_factory.mktemp("template") / "repo"
    (path / "dev").mkdir(parents=True)
    write_csv(path / "dev" / "dev.csv", TRAIN_COLUMNS, [dev_row("d1", ["SRC_b"], evidence=["notes.txt, line 1"])])
    (path / "README.md").write_text("code\n", encoding="utf-8")
    git(path, "init", "-q")
    git(path, "add", ".")
    git(path, "commit", "-q", "-m", "first")
    return path


@pytest.fixture
def repo(template: Path, tmp_path: Path) -> Path:
    return Path(shutil.copytree(template, tmp_path / "repo"))


@pytest.fixture
def data(tmp_path: Path) -> Path:
    folder = hashed_data(tmp_path, {"SRC_a": ("table.csv", b"a,b\n1,2\n", "Train"),
                                    "SRC_b": ("notes.txt", b"Plain words.\n", "Train"),
                                    "SRC_t": ("t.csv", b"x,y\n", "Test")})
    train = question_row("t1", ["SRC_a"], case="c", domain="transport")
    write_csv(folder / "Train.csv", TRAIN_COLUMNS, [train | {"Answer": "Two.", "Evidence": "[]"}])
    write_csv(folder / "Test.csv", TEST_COLUMNS, [question_row("q1", ["SRC_t"]), question_row("q2", ["SRC_t"])])
    # Larger than one 1 MB chunk: the chunked upload sends it in two.
    (folder / "Sources.zip").write_bytes(b"z" * (1024 * 1024 + 5))
    return folder


SCHEDULER = "fake-scheduler"
# What the CLI's ssh says on its standard error, with exit 255, when the machine's SSH connections are all in use
# (17.11.2026): the server's limit, or a connection still active.
BUSY_LIMIT = ("[cli] SSH session limit reached (HTTP 429): 1 of 1 SSH sessions in use on this runtime. Close another "
              "ssh connection to it and retry.\n")
BUSY_ACTIVE = ("[cli] Already-active SSH session (HTTP 429): another ssh is connected to this runtime. Disconnect "
               "it and retry.\n")
REMOTE = {"cli": CLI, "scheduler": SCHEDULER,
          "ssh_key": KEY, "gpu_order": ["GPU_A", "GPU_B"], "poll_minutes": 5, "min_balance_units": 30,
          "server_archive_url": "https://example.org/srv.tgz", "server_archive_sha256": "0" * 64,
          "server_binary": "bin/srv", "server_env": {"SERVER_HOST": "127.0.0.1:11434"}, "remote_root": ROOT,
          "sources_archive": "Sources.zip", "upload_chunk_mb": 1}


def toml(value: object) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {toml(item)}" for key, item in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(toml(item) for item in value) + "]"
    return json.dumps(value)


def config(tmp_path: Path, remote: dict | None = None, model: dict | None = None, extra: str = "") -> Path:
    path = tmp_path / "config.local.toml"
    pins = {"name": "m:3b", "digest": DIGEST, "runtime_version": "0.9.1"} if model is None else model
    lines = ["[model]"] + [f"{key} = {toml(value)}" for key, value in pins.items()]
    lines += ["[remote]"] + [f"{key} = {toml(value)}" for key, value in (REMOTE if remote is None else remote).items()]
    path.write_text("\n".join(lines) + "\n" + extra, encoding="utf-8")
    return path


class Cloud:
    """The fake cloud CLI and machine. git and every other command run for real."""

    def __init__(self, balance: float = 100.0, poll_balances: tuple[float, ...] = (100.0,),
                 gpus: tuple[str, ...] = ("GPU_B",), statuses: tuple[dict, ...] = (), receive_ok: bool = True,
                 upload_ok: bool = True, vm_codes: dict[str, int] | None = None, stop_ok: bool = True,
                 corrupt_download: str = "", pack_code: int = 0, hang: str = "", hang_note: str = "",
                 advance: dict[str, float] | None = None, drop_after: tuple[str, float] | None = None,
                 guard_ready: bool = True, guard_exit: int | None = None, task_codes: tuple[int, int] = (0, 0),
                 busy: dict[str, int] | None = None, busy_answer: tuple[int, str, str] = (255, "", BUSY_ACTIVE),
                 pip_code: int = 0, pip_output: str = "", pip_errors: str = "") -> None:
        # The exit code of installing the pinned requirements on the machine (#670, 19.11.2026), and what pip says on
        # its standard output and error (review 1, 19.11.2026).
        self.pip_code, self.pip_output, self.pip_errors = pip_code, pip_output, pip_errors
        # The balance before polling (or, once the step drop_after names has run, its value), then one of
        # poll_balances per read while polling (the last repeats).
        self.balance, self.poll_balances, self.drop_after = balance, list(poll_balances), drop_after
        self.gpus, self.statuses = gpus, list(statuses)
        self.receive_ok, self.upload_ok, self.stop_ok = receive_ok, upload_ok, stop_ok
        self.vm_codes, self.corrupt_download, self.pack_code = vm_codes or {}, corrupt_download, pack_code
        # A step that hangs past its timeout, and steps that take this many seconds.
        self.hang, self.hang_note, self.advance = hang, hang_note, advance or {}
        # The guard: whether it writes its ready file, and the exit code it ends with (None: it runs).
        self.guard_ready, self.guard_exit = guard_ready, guard_exit
        self.guard_argv: list[str] = []
        self.guard_killed = False
        # The scheduler: the exit codes of /Create and /Delete, and each call with its place among the CLI calls and
        # the task XML it was given.
        self.task_codes = task_codes
        self.tasks: list[tuple[list[str], int, str]] = []
        # The ssh calls of a step or target that fail first, how many, and their exit code, standard output and
        # standard error.
        self.busy, self.busy_answer = busy or {}, busy_answer
        self.files: dict[str, bytes] = {}
        self.sessions: set[str] = set()
        self.calls: list[list[str]] = []
        self.timeouts: list[tuple[str, float | None]] = []
        self.vm: list[str] = []
        self.slept: list[float] = []
        self.clock = 10_000.0

    def effects(self) -> remote_job.Effects:
        return remote_job.Effects(self.run, self.sleep, lambda: self.clock, self.start)

    def start(self, argv: list[str], log: Path) -> "Cloud":
        """The fake guard: recorded among the calls; ready at once unless told otherwise."""
        self.calls.append(["(guard)", "guard", *argv])
        self.guard_argv = argv
        if self.guard_ready:
            # This test process stands for the guard: it runs, with its own pid and creation time.
            (Path(argv[argv.index("--job") + 1]) / "guard.ready").write_text(json.dumps(
                {"pid": os.getpid(), "start": remote_job.process_start(os.getpid()),
                 "token": argv[argv.index("--token") + 1] if "--token" in argv else ""}), encoding="utf-8")
        return self

    def poll(self) -> int | None:
        return self.guard_exit

    def kill(self) -> None:
        self.guard_killed = True

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.clock += seconds

    def run(self, argv: list[str], stdin: Path | None, timeout: float | None = None) -> tuple[int, str]:
        assert isinstance(argv, list) and all(isinstance(item, str) for item in argv)
        if argv[0] == SCHEDULER:
            xml = Path(argv[argv.index("/XML") + 1]).read_text(encoding="utf-16") if "/XML" in argv else ""
            self.tasks.append((argv, len(self.calls), xml))
            return self.task_codes[0 if argv[1] == "/Create" else 1], ""
        if argv[0] != CLI:
            return remote_job._run(argv, stdin)
        self.calls.append(argv)
        command = argv[1]
        self.timeouts.append((argv[-1] if command == "ssh" else command, timeout))
        if self.timeouts[-1][0] == self.hang:
            error = subprocess.TimeoutExpired(argv, timeout or 0)
            if self.hang_note:
                error.add_note(self.hang_note)
            raise error
        if command == "ssh" and self.busy.get(argv[-1], 0) > 0:
            self.busy[argv[-1]] -= 1
            code, output, errors = self.busy_answer
            return code, remote_job.Output(output, errors)
        if command == "usage":
            balance = self.balance
            if self.slept:
                balance = self.poll_balances.pop(0) if len(self.poll_balances) > 1 else self.poll_balances[0]
            elif self.drop_after and self.drop_after[0] in self.vm:
                balance = self.drop_after[1]
            return 0, f"Current balance: {balance:.2f} compute units\nUsage rate: 1.20/hr\nActive assignments: 0\n"
        if command == "new":
            if argv[argv.index("--gpu") + 1] not in self.gpus:
                return 1, ""
            self.sessions.add(argv[argv.index("-s") + 1])
            return 0, "Session READY.\n"
        if command == "stop":
            if self.stop_ok:
                self.sessions.discard(argv[argv.index("-s") + 1])
            return 0, ""
        if command == "sessions":
            lines = [f"[{name}] endpoint | Hardware: GPU_B | Shape: STANDARD" for name in sorted(self.sessions)]
            return 0, "\n".join(lines) or "No active sessions found on server.\n"
        if command == "upload":
            # The CLI's upload can print an error and still exit 0 (16.11.2026): the SHA256 decides.
            if self.upload_ok:
                self.files[argv[-1]] = Path(argv[-2]).read_bytes()
            return 0, ""
        if command == "download":
            if argv[-2] not in self.files:
                return 1, ""
            data = self.files[argv[-2]]
            Path(argv[-1]).write_bytes(data + b"!" if argv[-2] == self.corrupt_download else data)
            return 0, ""
        assert command == "ssh" and argv[2:7] == ["-s", argv[3], "-i", KEY, "--"]
        return self.ssh(argv[7:], stdin)

    def ssh(self, cmd: list[str], stdin: Path | None) -> tuple[int, str]:
        if cmd[:3] == ["sh", "-c", remote_job.RECEIVE]:
            data = stdin.read_bytes() if stdin else b""
            self.files[cmd[4]] = data if self.receive_ok else data[:10]
            return 0, ""
        if cmd[:3] == ["sh", "-c", remote_job.JOIN]:
            self.files[cmd[4]] = b"".join(self.files.pop(part) for part in cmd[5:] if part in self.files)
            return 0, ""
        if cmd[:3] == ["sh", "-c", remote_job.UNPACK_CODE]:
            return (0, "") if cmd[4] in self.files else (1, "")
        if cmd[0] == "sha256sum":
            return (0, f"{sha(self.files[cmd[1]])}  {cmd[1]}\n") if cmd[1] in self.files else (1, "")
        if cmd[:6] == ["python3", "-m", "pip", "install", "--require-hashes", "--no-deps"]:
            assert cmd[6:] == ["-r", f"{ROOT}/code/requirements.txt"]
            return self.pip_code, remote_job.Output(self.pip_output, self.pip_errors)
        assert cmd[:4] == ["env", f"PYTHONPATH={ROOT}/code/src", "python3", f"{ROOT}/code/dev/tools/remote_vm.py"]
        assert cmd[4:6] == ["--root", ROOT]
        step = cmd[6]
        self.vm.append(step)
        self.clock += self.advance.get(step, 0)
        if step == "status":
            status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            if "garbage" in status:
                return 0, status["garbage"]
            self.files[f"{ROOT}/results/run.snapshot.jsonl"] = status["log"].encode()
            return 0, json.dumps({"answered": status["answered"], "failures": status.get("failures", 0),
                                  "total": status.get("total", 2), "calls": 3,
                                  "tokens": 20, "eta_seconds": 60, "alive": status["alive"],
                                  "snapshot": f"{ROOT}/results/run.snapshot.jsonl",
                                  "snapshot_sha256": sha(status["log"].encode())}) + "\n"
        if step == "pack-results":
            self.files[f"{ROOT}/results/results.tar.gz"] = b"archive"
            return self.pack_code, json.dumps({"archive": f"{ROOT}/results/results.tar.gz", "sha256": sha(b"archive"),
                                               "files": 3, "truncation_lines": self.pack_code}) + "\n"
        return self.vm_codes.get(step, 0), f"{step} done\n"


def prepare(repo: Path, data: Path, cfg: Path, *args: str) -> tuple[int, str]:
    out = io.StringIO()
    code = remote_job.main(["prepare", *args], {ENV_VAR: str(data)}, cfg, out, Cloud().effects(), repo)
    return code, out.getvalue()


def prepared(tmp_path: Path, repo: Path, data: Path, *args: str) -> Path:
    code, output = prepare(repo, data, config(tmp_path), "--set", "dev", "--dev-file", "dev/dev.csv",
                           "--runner", "answer_runner", *args)
    assert code == 0, output
    return Path(output.strip().splitlines()[-1])


def test_prepare_writes_the_code_archive_the_csvs_the_sums_and_the_job(tmp_path: Path, repo: Path,
                                                                       data: Path) -> None:
    folder = prepared(tmp_path, repo, data)

    assert folder.parent == repo / "runs"
    assert folder.name == "19700101-024640"
    with tarfile.open(folder / "code.tar") as tar:
        assert sorted(tar.getnames()) == ["README.md", "dev", "dev/dev.csv"]
    assert sorted(path.name for path in folder.iterdir()) == ["SourceManifest.csv", "Train.csv", "code.tar",
                                                              "inputs.sha256", "job.json"]
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    assert job == {"job": "19700101-024640", "commit": head.strip(), "set": "dev", "dev_file": "dev/dev.csv",
                   "question_count": 1, "runner": "answer_runner",
                   "inputs": ["code.tar", "SourceManifest.csv", "Train.csv", "Sources.zip"],
                   "sources_archive": "Sources.zip",
                   "model": {"name": "m:3b", "digest": DIGEST, "runtime_version": "0.9.1"},
                   "server": {"archive_url": "https://example.org/srv.tgz", "archive_sha256": "0" * 64,
                              "binary": "bin/srv", "env": {"SERVER_HOST": "127.0.0.1:11434"}}, "settings": {}}
    sums = (folder / "inputs.sha256").read_text(encoding="utf-8").splitlines()
    assert sums == [f"{sha((folder / 'code.tar').read_bytes())}  code.tar",
                    f"{sha((data / 'SourceManifest.csv').read_bytes())}  SourceManifest.csv",
                    f"{sha((data / 'Train.csv').read_bytes())}  Train.csv",
                    f"{sha((data / 'Sources.zip').read_bytes())}  Sources.zip",
                    # The machine trusts job.json only by this sum (review, 16.11.2026).
                    f"{sha((folder / 'job.json').read_bytes())}  job.json"]
    # No secret and no local path goes to the machine: no key, no CLI, no data folder.
    text = (folder / "job.json").read_text(encoding="utf-8")
    assert KEY not in text and CLI not in text and str(data) not in text and str(tmp_path) not in text


@pytest.mark.parametrize("set_name, count, has_test", [("Train", 1, False), ("Test", 2, True)])
def test_prepare_counts_the_questions_of_the_set(tmp_path: Path, repo: Path, data: Path, set_name: str, count: int,
                                                 has_test: bool) -> None:
    code, output = prepare(repo, data, config(tmp_path), "--set", set_name)
    folder = Path(output.strip())

    assert code == 0
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    assert (job["question_count"], job["runner"], "dev_file" in job) == (count, "", False)
    assert ("Test.csv" in job["inputs"], (folder / "Test.csv").is_file()) == (has_test, has_test)


def test_the_local_settings_of_answering_go_with_the_job_and_nothing_else(tmp_path: Path, repo: Path,
                                                                          data: Path) -> None:
    # The owner's decision of 16.11.2026: [answering], [packing], [retrieval] and [readers], and [tools] since #680
    # (20.11.2026); never [paths] or [remote].
    cfg = config(tmp_path, extra=f'[paths]\ndata_dir = "{data.as_posix()}"\ncache_dir = "C:/local/cache"\n'
                                 "[packing]\nevidence_max_tokens = 4000\n[answering]\nmax_citations = 4\n"
                                 "[tools]\nerror_max_closest = 3\n")

    code, output = prepare(repo, data, cfg, "--set", "Train")

    assert code == 0, output
    job = json.loads((Path(output.strip()) / "job.json").read_text(encoding="utf-8"))
    assert job["settings"] == {"packing": {"evidence_max_tokens": 4000}, "answering": {"max_citations": 4},
                               "tools": {"error_max_closest": 3}}
    assert "paths" not in job and "remote" not in job
    text = json.dumps(job)
    assert "C:/local/cache" not in text and data.as_posix() not in text and KEY not in text and CLI not in text
    there = remote.job_settings(job)
    assert there == load_run_settings(cfg) and there.packing.evidence_max_tokens == 4000
    assert there.tools.error_max_closest == 3


@pytest.mark.parametrize("extra, word", [("[packing]\nevidence_max_tokens = 0\n", "evidence_max_tokens"),
                                         ("[answering]\nmax_calls = 3\n", "max_calls"),
                                         ("[packing]\nfollow_up_max_tokens = 9000\n", "over the 15104")])
def test_an_invalid_local_setting_fails_at_prepare(tmp_path: Path, repo: Path, data: Path, extra: str,
                                                   word: str) -> None:
    code, output = prepare(repo, data, config(tmp_path, extra=extra), "--set", "Train")

    assert code == 2 and word in output
    assert not (repo / "runs").exists()


def test_prepare_refuses_a_test_job_with_the_trace_on(tmp_path: Path, repo: Path, data: Path) -> None:
    # Review round 1 of #680 (20.11.2026): refused here, before any unit is spent, as the machine would refuse it.
    code, output = prepare(repo, data, config(tmp_path, extra="[answering]\ntrace = true\n"), "--set", "Test")

    assert code == 2 and "trace" in output
    assert not (repo / "runs").exists()


def test_prepare_refuses_uncommitted_changes(tmp_path: Path, repo: Path, data: Path) -> None:
    (repo / "README.md").write_text("changed\n", encoding="utf-8")

    code, output = prepare(repo, data, config(tmp_path), "--set", "Train")

    assert code == 2
    assert "uncommitted changes" in output
    assert not (repo / "runs").exists()


def test_untracked_files_do_not_stop_prepare(tmp_path: Path, repo: Path, data: Path) -> None:
    (repo / "notes.txt").write_text("local\n", encoding="utf-8")

    assert prepare(repo, data, config(tmp_path), "--set", "Train")[0] == 0


def test_prepare_outside_a_git_repository_fails(tmp_path: Path, data: Path) -> None:
    (tmp_path / "plain").mkdir()

    code, output = prepare(tmp_path / "plain", data, config(tmp_path), "--set", "Train")

    assert code == 2
    assert "git status failed" in output


def test_the_dev_set_needs_its_file(tmp_path: Path, repo: Path, data: Path) -> None:
    code, output = prepare(repo, data, config(tmp_path), "--set", "dev")

    assert code == 2
    assert "--dev-file" in output


@pytest.mark.parametrize("model", [{}, {"name": "m:3b", "digest": DIGEST}])
def test_prepare_refuses_a_model_that_is_not_pinned(tmp_path: Path, repo: Path, data: Path, model: dict) -> None:
    code, output = prepare(repo, data, config(tmp_path, model=model), "--set", "Train")

    assert code == 2
    assert "is not pinned" in output


def test_prepare_refuses_a_missing_sources_archive(tmp_path: Path, repo: Path, data: Path) -> None:
    (data / "Sources.zip").unlink()

    code, output = prepare(repo, data, config(tmp_path), "--set", "Train")

    assert code == 2
    assert "Sources.zip" in output


@pytest.mark.parametrize("change, message", [
    ({"extra": 1}, "unknown remote setting(s) extra"),
    ({"cli": None}, "[remote] lacks cli"),
    ({"cli": ""}, "cli must be non-empty text"),
    ({"gpu_order": []}, "gpu_order must be a non-empty list"),
    ({"poll_minutes": 0}, "poll_minutes must be above 0"),
    ({"poll_minutes": True}, "poll_minutes must be a number"),
    ({"min_balance_units": -1}, "min_balance_units must be 0 or more"),
    ({"upload_chunk_mb": 1.5}, "upload_chunk_mb must be a whole number above 0"),
    ({"upload_chunk_mb": 0}, "upload_chunk_mb must be a whole number above 0"),
    ({"server_archive_url": "http://example.org/s.tgz"}, "server_archive_url must be an https URL"),
    ({"server_archive_sha256": "abc"}, "server_archive_sha256 must be 64 hexadecimal digits"),
    ({"server_env": {"A": 1}}, "server_env must be a table of text values"),
    ({"server_env": []}, "server_env must be a table of text values"),
    ({"remote_root": "work/genai"},"remote_root must be an absolute path"),
    ({"remote_root": "/work/../x"}, "remote_root must be an absolute path"),
    ({"sources_archive": "a/b.zip"}, "sources_archive must be a file name"),
    ({"max_failed_usage_reads": 0}, "max_failed_usage_reads must be a whole number above 0"),
    ({"max_failed_usage_reads": True}, "max_failed_usage_reads must be a whole number above 0"),
    ({"guard_poll_seconds": 0}, "guard_poll_seconds must be a number above 0"),
    ({"guard_poll_seconds": -1}, "guard_poll_seconds must be a number above 0"),
    ({"guard_poll_seconds": True}, "guard_poll_seconds must be a number above 0"),
    ({"guard_poll_seconds": "15"}, "guard_poll_seconds must be a number above 0"),
    ({"cleanup_minutes": 0}, "cleanup_minutes must be a number above 0"),
    ({"cleanup_minutes": -0.5}, "cleanup_minutes must be a number above 0"),
    ({"cleanup_minutes": False}, "cleanup_minutes must be a number above 0"),
    ({"guard_stop_retry_minutes": 0}, "guard_stop_retry_minutes must be a number above 0"),
    ({"guard_stop_retry_minutes": -2}, "guard_stop_retry_minutes must be a number above 0"),
    ({"guard_stop_retry_minutes": True}, "guard_stop_retry_minutes must be a number above 0"),
    ({"guard_stop_retry_minutes": "60"}, "guard_stop_retry_minutes must be a number above 0"),
    ({"guard_stop_attempts": 3}, "unknown remote setting(s) guard_stop_attempts"),
    ({"scheduler": ""}, "scheduler must be non-empty text"),
    ({"task_prefix": "a b"}, "task_prefix must be letters, digits, - or _"),
    ({"task_restart_count": 0}, "task_restart_count must be a whole number above 0"),
    ({"task_restart_minutes": 0}, "task_restart_minutes must be a whole number above 0"),
    ({"task_restart_minutes": True}, "task_restart_minutes must be a whole number above 0"),
    ({"task_expire_hours": 0}, "task_expire_hours must be a number above 0"),
    ({"task_expire_hours": "24"}, "task_expire_hours must be a number above 0"),
    ({"ssh_busy_attempts": 0}, "ssh_busy_attempts must be a whole number above 0"),
    ({"ssh_busy_attempts": -1}, "ssh_busy_attempts must be a whole number above 0"),
    ({"ssh_busy_attempts": True}, "ssh_busy_attempts must be a whole number above 0"),
    ({"ssh_busy_attempts": 2.5}, "ssh_busy_attempts must be a whole number above 0"),
    ({"ssh_busy_wait_seconds": 0}, "ssh_busy_wait_seconds must be a whole number above 0"),
    ({"ssh_busy_wait_seconds": -5}, "ssh_busy_wait_seconds must be a whole number above 0"),
    ({"ssh_busy_wait_seconds": False}, "ssh_busy_wait_seconds must be a whole number above 0"),
    ({"ssh_busy_wait_seconds": "5"}, "ssh_busy_wait_seconds must be a whole number above 0"),
    ({"ssh_busy_retries": 3}, "unknown remote setting(s) ssh_busy_retries"),
], ids=lambda value: next(iter(value)) if isinstance(value, dict) else None)
def test_a_wrong_remote_setting_is_a_config_error(tmp_path: Path, repo: Path, data: Path, change: dict,
                                                  message: str) -> None:
    remote = {key: value for key, value in (REMOTE | change).items() if value is not None}

    code, output = prepare(repo, data, config(tmp_path, remote=remote), "--set", "Train")

    assert code == 2
    assert message in output


def test_a_missing_config_file_or_remote_table_is_a_config_error(tmp_path: Path, repo: Path, data: Path) -> None:
    assert "config.local.toml has no [remote]" in prepare(repo, data, tmp_path / "config.local.toml",
                                                         "--set", "Train")[1]
    path = tmp_path / "other.toml"
    path.write_text("remote = 3\n", encoding="utf-8")
    assert "[remote] must be a table" in prepare(repo, data, path, "--set", "Train")[1]


def run_log(*ids: str, tokens: int = 10) -> str:
    """A run log of one call per question; each answer line says `tokens`."""
    lines = [{"type": "run"}]
    for qid in ids:
        lines += [{"type": "call_start", "id": qid, "num_predict": 100, "estimate": 5},
                  {"type": "call_finish", "id": qid, "status": "ok", "generated": 10},
                  {"type": "answer", "id": qid, "status": "ok", "calls": 1, "tokens": tokens, "counters": {}}]
    return "".join(json.dumps(line) + "\n" for line in lines)


STATUS_DONE = {"answered": 2, "alive": False, "log": run_log("q1", "q2")}
STATUS_RUNNING = {"answered": 0, "alive": True, "log": ""}


def start(tmp_path: Path, repo: Path, data: Path, cloud: Cloud, *args: str, job: Path | None = None,
          cfg: Path | None = None) -> tuple[int, str]:
    folder = job or prepared(tmp_path, repo, data)
    out = io.StringIO()
    code = remote_job.main(["run", "--job", str(folder), "--max-units", "20", "--hours", "2", *args],
                           {ENV_VAR: str(data)}, cfg or tmp_path / "config.local.toml", out, cloud.effects(), repo)
    return code, out.getvalue()


def cli_commands(cloud: Cloud) -> list[str]:
    return [call[1] for call in cloud.calls]


def test_a_run_goes_through_every_step_and_stops_the_machine(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_RUNNING, STATUS_DONE))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 0, output
    session = cloud.calls[2][cloud.calls[2].index("-s") + 1]
    assert session == "genai-19700101-024640"
    # The guard first; GPU_A refused, GPU_B taken; the inputs sent through ssh stdin and checked by their SHA256.
    assert cli_commands(cloud)[:4] == ["usage", "guard", "new", "new"]
    assert [call[-1] for call in cloud.calls if call[1] == "new"] == ["GPU_A", "GPU_B"]
    assert "upload" not in cli_commands(cloud)
    assert cloud.vm == ["verify", "unpack", "install-server", "serve", "model", "index", "answer-bg", "status",
                        "status", "pack-results"]
    assert cloud.slept == [300.0, 300.0]
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]
    assert cloud.sessions == set()
    folder = repo / "runs" / "19700101-024640"
    assert (folder / "results" / "run.jsonl").read_text(encoding="utf-8") == run_log("q1", "q2")
    assert (folder / "results" / "results.tar.gz").read_bytes() == b"archive"
    assert "Done: 2 of 2 questions (2 answered, 0 failed); the run log checks clean." in output


def test_the_machine_gets_and_verifies_the_job_and_its_sums(tmp_path: Path, repo: Path, data: Path) -> None:
    # The contract of the two tools (review, 16.11.2026): remote_vm.py reads exactly what remote_job.py sent.
    cloud = Cloud(statuses=(STATUS_DONE,))
    assert start(tmp_path, repo, data, cloud)[0] == 0
    inbox = tmp_path / "machine" / "inbox"
    inbox.mkdir(parents=True)
    for path, content in cloud.files.items():
        if path.startswith(f"{ROOT}/inbox/"):
            (inbox / path.rsplit("/", 1)[1]).write_bytes(content)
    assert sorted(path.name for path in inbox.iterdir()) == ["SourceManifest.csv", "Sources.zip", "Train.csv",
                                                            "code.tar", "inputs.sha256", "job.json"]
    out = io.StringIO()

    assert remote_vm.main(["--root", str(inbox.parent), "verify"], out) == 0
    assert out.getvalue() == "Verified 5 inputs.\n"
    assert remote_vm.load_job(inbox.parent).spec["runner"] == "answer_runner"


def test_a_dead_runner_with_no_question_done_fails(tmp_path: Path, repo: Path, data: Path) -> None:
    code, output = start(tmp_path, repo, data, Cloud(statuses=({"answered": 0, "alive": False, "log": ""},)))

    assert code == 1
    assert "The runner stopped with 0 of 2 questions done." in output


def test_a_dead_runner_with_part_of_the_questions_done_fails(tmp_path: Path, repo: Path, data: Path) -> None:
    status = {"answered": 4, "failures": 1, "total": 8, "alive": False, "log": run_log("a", "b", "c", "d", "e")}

    code, output = start(tmp_path, repo, data, Cloud(statuses=(status,)))

    assert code == 1
    assert "The runner stopped with 5 of 8 questions done." in output


def test_a_complete_run_whose_log_fails_the_check_fails(tmp_path: Path, repo: Path, data: Path) -> None:
    status = {"answered": 2, "alive": False, "log": run_log("q1", "q2", tokens=9)}

    code, output = start(tmp_path, repo, data, Cloud(statuses=(status,)))

    assert code == 1
    assert "The run log has problems: q1: the answer line says 1 calls and 9 tokens" in output


def test_a_complete_run_without_its_run_log_fails(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), corrupt_download=f"{ROOT}/results/run.snapshot.jsonl")

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "The run log has problems: The run log does not exist." in output


def test_a_step_that_hangs_past_the_deadline_stops_the_session(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(hang="install-server")

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "install-server did not finish before the deadline" in output
    # Every call of the run has the time left until the deadline (2 h); stop and sessions the time left until the
    # hard deadline (2 h + 15 min of cleanup, round 3 of review).
    assert dict(cloud.timeouts)["install-server"] == 7200.0
    assert all(timeout == 7200.0 for name, timeout in cloud.timeouts[1:-2])
    assert cloud.timeouts[0] == ("usage", 300.0)
    assert cloud.timeouts[-2:] == [("stop", 8100.0), ("sessions", 8100.0)]
    assert cloud.sessions == set()


def test_the_guard_settings_have_defaults(tmp_path: Path) -> None:
    remote = remote_job.load_remote_settings(config(tmp_path))

    assert (remote.guard_poll_seconds, remote.cleanup_minutes, remote.guard_stop_retry_minutes) == (15.0, 15.0, 60.0)
    assert (remote.task_prefix, remote.task_restart_count, remote.task_restart_minutes, remote.task_expire_hours) == (
        "genai-stop-", 3, 5, 24.0)
    plain = tmp_path / "plain.toml"
    plain.write_text("[remote]\n" + "".join(f"{key} = {toml(value)}\n" for key, value in REMOTE.items()
                                            if key != "scheduler"), encoding="utf-8")
    assert remote_job.load_remote_settings(plain).scheduler == "schtasks"


def test_the_ssh_busy_settings_have_defaults_and_take_1(tmp_path: Path) -> None:
    remote = remote_job.load_remote_settings(config(tmp_path))
    assert (remote.ssh_busy_attempts, remote.ssh_busy_wait_seconds) == (6, 5)

    # 1 is the smallest: one attempt, no retry.
    remote = remote_job.load_remote_settings(config(tmp_path, remote=REMOTE | {"ssh_busy_attempts": 1,
                                                                               "ssh_busy_wait_seconds": 1}))
    assert (remote.ssh_busy_attempts, remote.ssh_busy_wait_seconds) == (1, 1)


def test_the_final_calls_are_capped_at_the_hard_deadline(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_RUNNING, STATUS_DONE))

    assert start(tmp_path, repo, data, cloud)[0] == 0

    # Hard deadline: 10,000 + 2 h + 15 min = 18,100; the polls slept 600 s of the fake clock.
    timeouts = [(name, timeout) for name, timeout in cloud.timeouts if name in ("status", "pack-results", "download",
                                                                                "stop", "sessions")]
    assert timeouts[0] == ("status", 7800.0)
    assert all(timeout == 7500.0 for _, timeout in timeouts[2:])


def test_past_the_hard_deadline_no_call_is_made_and_the_guard_is_left_to_stop(tmp_path: Path, repo: Path,
                                                                              data: Path) -> None:
    cloud = Cloud(advance={"index": 8200.0})

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "The deadline is reached." in output
    assert "Failed: The hard deadline is reached." in output
    assert "stop" not in cli_commands(cloud)


def test_a_stop_that_hangs_fails_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), hang="stop")

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    # The time left until the hard deadline after one poll of 300 s: 8100 - 300.
    assert "Failed: stop did not finish before the deadline (7800 s)." in output
    assert "A session is still running after stop" in output


def test_a_deadline_passed_during_a_step_stops_before_the_next(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(advance={"serve": 7200.0})

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "The deadline is reached." in output
    assert cloud.vm[-1] == "serve"
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_a_balance_under_the_minimum_before_index_stops_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(drop_after=("model", 29.99))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "The balance fell to 29.99 units, under 30" in output
    assert cloud.vm[-1] == "model"
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_spending_the_limit_before_the_runner_starts_stops_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(drop_after=("index", 80.0))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "20.00 units spent, the limit is 20" in output
    assert "answer-bg" not in cloud.vm


def test_the_guard_starts_before_the_session_and_gets_the_done_marker(tmp_path: Path, repo: Path,
                                                                      data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,))
    folder = prepared(tmp_path, repo, data)
    (folder / "guard.done").write_text("old", encoding="utf-8")

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 0, output
    assert cli_commands(cloud).index("guard") < cli_commands(cloud).index("new")
    argv = cloud.guard_argv
    assert argv[:2] == [sys.executable, str(remote_job.GUARD_SCRIPT)]
    options = dict(zip(argv[2::2], argv[3::2]))
    # A token of this run: the ready file of another run's guard never counts (round 5 of review).
    assert len(options.pop("--token")) == 32
    assert options == {
        "--session": "genai-19700101-024640", "--seconds-left": "8100.0", "--parent-pid": str(os.getpid()),
        "--parent-start": str(remote_job.process_start(os.getpid())), "--job": str(folder.resolve()),
        "--config": str((tmp_path / "config.local.toml").resolve())}
    assert "The guard watches session genai-19700101-024640." in output
    # Written after the session list was empty, naming this run's guard: only that guard ends on it.
    me = {"pid": os.getpid(), "start": remote_job.process_start(os.getpid())}
    assert json.loads((folder / "guard.done").read_text(encoding="utf-8")) == me


def test_a_guard_that_dies_before_a_step_makes_the_main_tool_stop_its_session(
        tmp_path: Path, repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The main tool watches the guard before every step and poll (round 4 of review).
    cloud = Cloud(statuses=(STATUS_RUNNING,))
    real = remote_job.process_alive
    monkeypatch.setattr(remote_job, "process_alive", lambda pid, started, *more: (
        False if pid == os.getpid() and "serve" in cloud.vm else real(pid, started, *more)))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "Failed: The guard is gone: the run stops and stops its session itself." in output
    assert cloud.vm[-1] == "serve"
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_a_guard_that_dies_while_polling_makes_the_main_tool_stop_its_session(
        tmp_path: Path, repo: Path, data: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = Cloud(statuses=(STATUS_RUNNING,))
    real = remote_job.process_alive
    monkeypatch.setattr(remote_job, "process_alive", lambda pid, started, *more: (
        False if pid == os.getpid() and "status" in cloud.vm else real(pid, started, *more)))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "The guard is gone" in output
    assert cloud.vm.count("status") == 1
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_a_ready_file_without_the_guards_pid_is_refused(tmp_path: Path, repo: Path, data: Path,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    cloud = Cloud()
    folder = prepared(tmp_path, repo, data)
    fake = cloud.start

    def start_without_pid(argv: list[str], log: Path) -> Cloud:
        fake(argv, log)
        (folder / "guard.ready").write_text(json.dumps({"token": argv[argv.index("--token") + 1]}),
                                            encoding="utf-8")
        return cloud

    cloud.start = start_without_pid  # type: ignore[method-assign]

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 1
    assert "The guard's ready file has no pid; see guard.log: nothing was created." in output
    assert "new" not in cli_commands(cloud)


def task_xml(cloud: Cloud) -> "ElementTree.Element":
    from xml.etree import ElementTree
    return ElementTree.fromstring(cloud.tasks[0][2])


NS = "{http://schemas.microsoft.com/windows/2004/02/mit/task}"


def test_the_backstop_task_is_registered_after_the_guard_and_before_the_session(tmp_path: Path, repo: Path,
                                                                               data: Path) -> None:
    from datetime import datetime
    cloud = Cloud(statuses=(STATUS_DONE,))
    folder = prepared(tmp_path, repo, data)

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 0, output
    create, place, _ = cloud.tasks[0]
    name = "genai-stop-19700101-024640"
    assert create == [SCHEDULER, "/Create", "/XML", str(folder / "guard.task.xml"), "/TN", name, "/F"]
    assert cli_commands(cloud)[:place] == ["usage", "guard"]
    task = task_xml(cloud)
    # At the hard deadline: 10,000 + 2 h + 15 min on the fake clock, in local time.
    # In UTC with a Z, so a change of daylight saving time cannot move it (round 5 of review).
    assert task.findtext(f"{NS}Triggers/{NS}TimeTrigger/{NS}StartBoundary") == "1970-01-01T05:01:40Z"
    assert task.findtext(f"{NS}Triggers/{NS}TimeTrigger/{NS}EndBoundary") == "1970-01-02T05:01:40Z"
    settings = f"{NS}Settings/{NS}"
    assert task.findtext(settings + "StartWhenAvailable") == "true"
    assert task.findtext(settings + "Hidden") == "true"
    assert task.findtext(settings + "DeleteExpiredTaskAfter") == "PT0S"
    # The final stop retries for guard_stop_retry_minutes (60); its last attempt may take two poll intervals
    # (2 x 5) and a margin of 1: never cut short (round 5 of review).
    assert task.findtext(settings + "ExecutionTimeLimit") == "PT71M"
    assert task.findtext(f"{settings}RestartOnFailure/{NS}Count") == "3"
    assert task.findtext(f"{settings}RestartOnFailure/{NS}Interval") == "PT5M"
    assert task.findtext(f"{NS}Principals/{NS}Principal/{NS}LogonType") == "InteractiveToken"
    command = task.findtext(f"{NS}Actions/{NS}Exec/{NS}Command")
    assert Path(command).parent == Path(sys.executable).parent
    arguments = task.findtext(f"{NS}Actions/{NS}Exec/{NS}Arguments")
    assert arguments == f'"{remote_job.GUARD_SCRIPT}" --final-stop "{folder.resolve()}"'
    assert json.loads((folder / "guard.task.json").read_text(encoding="utf-8")) == {
        "session": "genai-19700101-024640", "config": str((tmp_path / "config.local.toml").resolve())}
    # Said once, at the start.
    assert output.count("runs only while you are logged on") == 1
    # At the normal end, after the done marker, the task is deleted.
    assert cloud.tasks[1][0] == [SCHEDULER, "/Delete", "/TN", name, "/F"]
    assert (folder / "guard.done").is_file()


def test_a_task_that_cannot_be_registered_means_no_session(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(task_codes=(1, 0))
    folder = prepared(tmp_path, repo, data)

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 1
    assert "Failed: The backstop task could not be registered (exit 1): nothing was created." in output
    assert "new" not in cli_commands(cloud)
    # The guard is told to end: there is no session to watch.
    assert (folder / "guard.done").is_file()


def test_a_task_that_cannot_be_deleted_is_reported(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), task_codes=(0, 1))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 0
    assert ("Warning: the backstop task genai-stop-19700101-024640 could not be deleted (exit 1); at its time it "
            "will find no session.") in output


def test_the_task_stays_while_a_session_may_still_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), stop_ok=False)

    assert start(tmp_path, repo, data, cloud)[0] == 1
    assert [call[0][1] for call in cloud.tasks] == ["/Create"]


@pytest.mark.parametrize("failing", ["/Create", "/Delete"])
@pytest.mark.parametrize("error, name", [(subprocess.TimeoutExpired("x", 60), "TimeoutExpired"),
                                         (FileNotFoundError(2, "no scheduler"), "FileNotFoundError")])
def test_a_scheduler_that_hangs_or_is_missing_is_reported(tmp_path: Path, repo: Path, data: Path, failing: str,
                                                           error: Exception, name: str) -> None:
    # Registering: nothing is created. Deleting: only a warning.
    cloud = Cloud(statuses=(STATUS_DONE,))
    fake = cloud.run

    def run(argv: list[str], stdin: Path | None, timeout: float | None = None) -> tuple[int, str]:
        if argv[0] == SCHEDULER and argv[1] == failing:
            raise error
        return fake(argv, stdin, timeout)

    cloud.run = run  # type: ignore[method-assign]

    code, output = start(tmp_path, repo, data, cloud)

    if failing == "/Create":
        assert code == 1
        assert f"The backstop task could not be registered ({name}): nothing was created." in output
        assert "new" not in cli_commands(cloud)
    else:
        assert code == 0
        assert f"could not be deleted (exit {name})" in output


@pytest.mark.skipif(os.environ.get("GENAI_SKOPJE_REAL_SCHTASKS") != "1",
                    reason="registers a real task: opt in with GENAI_SKOPJE_REAL_SCHTASKS=1")
def test_a_real_task_runs_at_its_time_and_is_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Opt-in only (round 4 of review): a task a minute ahead that writes a file, then deleted.
    from datetime import datetime, timedelta
    remote = remote_job.load_remote_settings(config(tmp_path, remote=REMOTE | {"scheduler": "schtasks"}))
    # Not tmp_path: pytest makes it owner-only (mkdir mode 0o700, Python 3.12.4+), which the task's LeastPrivilege
    # token cannot enter when pytest runs elevated (round 7 of review). A folder of the real temp folder, made without
    # a mode, inherits its ACL; the scratch-folder fixture's temp folder is set aside for this.
    monkeypatch.setattr(tempfile, "tempdir", None)
    work = Path(tempfile.gettempdir()) / f"genai-schtasks-test-{os.getpid()}"
    work.mkdir()
    out = work / "ran.txt"
    name = f"{remote.task_prefix}test-{os.getpid()}"
    xml = work / "task.xml"
    at = datetime.now().replace(microsecond=0) + timedelta(minutes=1)
    xml.write_text(remote_job.task_xml(remote, at, sys.executable, f'-c "open(r\'{out}\', \'w\').write(\'ran\')"',
                                       work), encoding="utf-16")
    created = subprocess.run(["schtasks", "/Create", "/XML", str(xml), "/TN", name, "/F"], capture_output=True,
                             check=False)
    try:
        assert created.returncode == 0, created.stderr
        deadline = time.monotonic() + 150
        while not out.is_file() and time.monotonic() < deadline:
            time.sleep(2)
        # What the scheduler says of the task, read before it is deleted (round 6 of review); all of it, so the
        # field names of the system's language do not matter (round 7 of review).
        query = subprocess.run(["schtasks", "/Query", "/TN", name, "/V", "/FO", "LIST"], capture_output=True,
                               text=True, check=False).stdout
        assert out.is_file(), query
        assert out.read_text(encoding="utf-8") == "ran"
    finally:
        deleted = subprocess.run(["schtasks", "/Delete", "/TN", name, "/F"], capture_output=True, check=False)
        shutil.rmtree(work, ignore_errors=True)
    assert deleted.returncode == 0
    assert subprocess.run(["schtasks", "/Query", "/TN", name], capture_output=True, check=False).returncode != 0


def test_a_call_whose_child_has_already_ended_gets_no_kill_note(monkeypatch: pytest.MonkeyPatch) -> None:
    # A Ctrl+C right after the child ended: no "could not be killed (exit 128)" (round 4 of review).
    def ended_then_interrupted(process: subprocess.Popen, timeout: float | None) -> int:
        process.wait()
        raise KeyboardInterrupt

    monkeypatch.setattr(remote_job, "_wait", ended_then_interrupted)
    monkeypatch.setattr(remote_job, "_kill_tree", lambda pid, windows: pytest.fail("no kill of an ended child"))

    with pytest.raises(KeyboardInterrupt) as raised:
        remote_job._run([sys.executable, "-c", "pass"], None, 30)

    assert getattr(raised.value, "__notes__", []) == []


def test_no_done_marker_while_a_session_may_still_run(tmp_path: Path, repo: Path, data: Path) -> None:
    folder = prepared(tmp_path, repo, data)

    code, _ = start(tmp_path, repo, data, Cloud(statuses=(STATUS_DONE,), stop_ok=False), job=folder)

    assert code == 1
    assert not (folder / "guard.done").exists()


def test_a_guard_that_ends_at_start_means_no_session(tmp_path: Path, repo: Path, data: Path) -> None:
    folder = prepared(tmp_path, repo, data)
    # A ready file of an earlier run must not count.
    (folder / "guard.ready").write_text("{}", encoding="utf-8")
    cloud = Cloud(guard_ready=False, guard_exit=1)

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 1
    assert "Failed: The guard ended before it was ready; see guard.log: nothing was created." in output
    assert cli_commands(cloud) == ["usage", "guard"]
    # No guard of this run: the job folder's marker is not this run's to write (round 5 of review).
    assert not (folder / "guard.done").exists()
    assert (folder / "guard.ready").read_text(encoding="utf-8") == "{}"


def test_a_second_run_while_a_guard_holds_the_job_is_refused_and_touches_nothing(tmp_path: Path, repo: Path,
                                                                               data: Path) -> None:
    # Round 5 of review: a second run must not end the first run's guard nor stop its session.
    folder = prepared(tmp_path, repo, data)
    held = json.dumps({"pid": os.getpid(), "start": remote_job.process_start(os.getpid())})
    for name in ("guard.lock", "guard.ready"):
        (folder / name).write_text(held, encoding="utf-8")
    cloud = Cloud()

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 1
    assert ("Failed: Another run of this job is under way: its guard or its main tool still runs. Nothing was created; "
            "that run is left alone.") in output
    assert cli_commands(cloud) == ["usage"]
    assert sorted(path.name for path in folder.glob("guard*")) == ["guard.lock", "guard.ready"]
    assert (folder / "guard.ready").read_text(encoding="utf-8") == held


def test_a_second_run_while_the_first_runs_main_tool_lives_is_refused(tmp_path: Path, repo: Path,
                                                                      data: Path) -> None:
    # Round 6 of review: the first run's guard died, its main tool is still in a step. A second run would take over
    # the job's task name, and the first run could later delete the second run's task.
    folder = prepared(tmp_path, repo, data)
    pid_file = tmp_path / "main.pid"
    main = subprocess.Popen([sys.executable, "-c", f"import os, time; open({str(pid_file)!r}, 'w').write("
                                                   "str(os.getpid())); time.sleep(60)"])
    try:
        deadline = time.monotonic() + 30
        while not (pid_file.is_file() and pid_file.read_text(encoding="utf-8")) and time.monotonic() < deadline:
            time.sleep(0.1)
        real = int(pid_file.read_text(encoding="utf-8"))
        held = json.dumps({"pid": 4294967292, "start": 1, "main_pid": real,
                           "main_start": remote_job.process_start(real)})
        (folder / "guard.lock").write_text(held, encoding="utf-8")
        cloud = Cloud()

        code, output = start(tmp_path, repo, data, cloud, job=folder)

        assert code == 1
        assert ("Failed: Another run of this job is under way: its guard or its main tool still runs. Nothing was "
                "created; that run is left alone.") in output
        assert cli_commands(cloud) == ["usage"] and cloud.tasks == []
        assert (folder / "guard.lock").read_text(encoding="utf-8") == held
    finally:
        kill([main.pid])


def test_a_lock_whose_guard_and_main_tool_are_both_gone_does_not_stop_a_new_run(tmp_path: Path, repo: Path,
                                                                                 data: Path) -> None:
    folder = prepared(tmp_path, repo, data)
    (folder / "guard.lock").write_text(json.dumps({"pid": 4294967292, "start": 1, "main_pid": 4294967288,
                                                   "main_start": 1}), encoding="utf-8")
    cloud = Cloud(statuses=(STATUS_DONE,))

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 0, output
    assert "guard" in cli_commands(cloud)


def test_a_stale_ready_file_of_a_live_process_without_this_runs_token_is_not_ready(tmp_path: Path, repo: Path,
                                                                                   data: Path) -> None:
    # Round 6 of review: without the token check this stale file would pass for the new guard's ready file.
    folder = prepared(tmp_path, repo, data)
    stale = json.dumps({"pid": os.getpid(), "start": remote_job.process_start(os.getpid()), "token": "f" * 32})
    (folder / "guard.ready").write_text(stale, encoding="utf-8")
    cloud = Cloud(guard_ready=False)

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 1
    assert "Failed: The guard was not ready in 60 s; see guard.log: nothing was created." in output
    assert "new" not in cli_commands(cloud) and cloud.tasks == []
    assert (folder / "guard.ready").read_text(encoding="utf-8") == stale
    assert not (folder / "guard.done").exists()


def test_a_job_folder_with_a_percent_sign_is_refused_before_anything(tmp_path: Path, repo: Path,
                                                                     data: Path) -> None:
    # The scheduler expands %VAR% in the task's arguments (round 5 of review).
    folder = Path(shutil.copytree(prepared(tmp_path, repo, data), tmp_path / "100%job"))
    cloud = Cloud()

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 2
    assert "Error: The job folder" in output and "must not contain %" in output
    assert cloud.calls == [] and cloud.tasks == []


def test_a_guard_that_is_not_ready_in_time_is_ended_and_nothing_is_created(tmp_path: Path, repo: Path,
                                                                          data: Path) -> None:
    cloud = Cloud(guard_ready=False)

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    # Four polls of the guard: 4 x 15 s.
    assert "Failed: The guard was not ready in 60 s; see guard.log: nothing was created." in output
    assert cloud.guard_killed
    assert cli_commands(cloud) == ["usage", "guard"]


def test_a_second_guard_for_the_same_job_is_refused_and_nothing_is_created(tmp_path: Path, repo: Path,
                                                                           data: Path) -> None:
    # A real guard process: the lock is held by this test process, which runs. A job without a runner: whatever
    # happens, no poll sleeps for real.
    cloud = Cloud()
    folder = Path(prepare(repo, data, config(tmp_path), "--set", "Train")[1].strip())
    (folder / "guard.lock").write_text(json.dumps({"pid": os.getpid(), "start": remote_job.process_start(
        os.getpid())}), encoding="utf-8")
    effects = remote_job.Effects(cloud.run, time.sleep, time.time)
    out = io.StringIO()

    code = remote_job.main(["run", "--job", str(folder), "--max-units", "20", "--hours", "2"], {ENV_VAR: str(data)},
                           tmp_path / "config.local.toml", out, effects, repo)

    # Refused before a second guard starts (round 5 of review); the guard's own refusal of a held lock is tested
    # in test_remote_guard.
    assert code == 1
    assert "Another run of this job is under way: its guard or its main tool still runs." in out.getvalue()
    assert not (folder / "guard.log").exists()
    assert cli_commands(cloud) == ["usage"]


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to remove a folder with an open file")
def test_a_scratch_folder_still_held_waits_for_a_later_sweep(tmp_path: Path) -> None:
    folder = tmp_path / "held"
    folder.mkdir()
    handle = (folder / "out").open("w", encoding="utf-8")
    try:
        remote_job._remove(folder)
        remote_job.sweep_scratch()
        assert folder.exists() and folder in remote_job._LEFT_OVER
    finally:
        handle.close()
    remote_job.sweep_scratch()

    assert not folder.exists() and folder not in remote_job._LEFT_OVER
    # A folder already gone is no work.
    remote_job._remove(tmp_path / "gone")


def test_a_process_started_through_the_go_between_is_watched_and_killed_by_pid(tmp_path: Path) -> None:
    handle = remote_job._spawn_detached([sys.executable, "-c", "import time; time.sleep(30)"], tmp_path / "x.log")

    assert handle.poll() is None and running(handle.pid)
    handle.kill()
    assert gone([handle.pid])
    assert handle.poll() == 1


@pytest.mark.parametrize("script, seconds, message", [
    ("raise SystemExit(3)", 60, "could not be launched (exit 3)"),
    ("print('not a pid')", 60, "could not be launched (exit 0)"),
    ("import time; time.sleep(30)", 0.5, "could not be launched in 0.5 s"),
])
def test_a_go_between_that_fails_or_hangs_is_a_job_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         script: str, seconds: float, message: str) -> None:
    fake = tmp_path / "go_between.py"
    fake.write_text(script + "\n", encoding="utf-8")
    monkeypatch.setattr(remote_job, "DETACH_SCRIPT", fake)
    monkeypatch.setattr(remote_job, "LAUNCH_SECONDS", seconds)

    with pytest.raises(remote_job.JobError, match=re.escape(message)):
        remote_job._spawn_detached(["guard"], tmp_path / "x.log")


def test_a_balance_under_the_minimum_plus_the_limit_starts_nothing(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(balance=49.99)

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 2
    assert "49.99 units, under 30 + 20" in output
    assert cli_commands(cloud) == ["usage"]


def test_exactly_the_minimum_plus_the_limit_starts(tmp_path: Path, repo: Path, data: Path) -> None:
    assert start(tmp_path, repo, data, Cloud(balance=50.0, statuses=(STATUS_DONE,)))[0] == 0


def test_an_unreadable_balance_starts_nothing(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud()
    folder = prepared(tmp_path, repo, data)
    cloud.run = lambda argv, stdin, timeout=None: (1, "")  # type: ignore[method-assign]

    assert start(tmp_path, repo, data, cloud, job=folder) == (2, "Error: The balance cannot be read.\n")


@pytest.mark.parametrize("args, message", [(("--max-units", "0"), "above 0"), (("--hours", "-1"), "above 0")])
def test_limits_that_are_not_above_0_are_refused(tmp_path: Path, repo: Path, data: Path, args: tuple,
                                                 message: str) -> None:
    code, output = start(tmp_path, repo, data, Cloud(), *args)

    assert code == 2
    assert message in output


def test_no_gpu_of_the_order_fails_and_still_checks_the_sessions(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(gpus=())

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "No GPU of GPU_A, GPU_B" in output
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_a_broken_stdin_transfer_falls_back_to_chunks(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(receive_ok=False, statuses=(STATUS_DONE,))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 0, output
    uploads = [call for call in cloud.calls if call[1] == "upload"]
    # The archive of 1 MB + 5 bytes goes in two parts; the small files (the sums, job.json and three inputs) in one
    # each.
    assert [call[-1] for call in uploads if "Sources.zip" in call[-1]] == [
        f"{ROOT}/inbox/Sources.zip.part0000", f"{ROOT}/inbox/Sources.zip.part0001"]
    assert len(uploads) == 7
    assert not (repo / "runs" / "19700101-024640" / "chunks").exists()


def test_an_upload_that_exits_0_without_the_file_is_retried_once_then_stops(tmp_path: Path, repo: Path,
                                                                            data: Path) -> None:
    cloud = Cloud(receive_ok=False, upload_ok=False)

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    # The sums go first.
    assert "inputs.sha256 did not arrive intact" in output
    assert len([call for call in cloud.calls if call[1] == "upload"]) == 2
    assert cloud.vm == []
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_a_failing_step_on_the_machine_stops_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(vm_codes={"model": 1})

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "model failed (exit 1)" in output
    assert cloud.vm[-1] == "model"
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


BUSY_LINE = "The cloud runtime's SSH connection is still busy; trying again in {} s ({} of {})."


def ssh_calls(cloud: Cloud, name: str) -> int:
    """The ssh calls of a step or target, those that found the connections busy included."""
    return len([call for call in cloud.calls if call[1] == "ssh" and call[-1] == name])


@pytest.mark.parametrize("text", [BUSY_ACTIVE, BUSY_LIMIT], ids=["already-active", "limit-reached"])
def test_a_step_whose_ssh_connection_is_busy_twice_runs_on_the_third_attempt(tmp_path: Path, repo: Path, data: Path,
                                                                            text: str) -> None:
    # Seen on 17.11.2026: serve, right after install-server, found the connection of the step before still active.
    cloud = Cloud(statuses=(STATUS_DONE,), busy={"serve": 2}, busy_answer=(255, "", text))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 0, output
    assert ssh_calls(cloud, "serve") == 3 and cloud.vm.count("serve") == 1
    # Two waits of ssh_busy_wait_seconds, then the poll's.
    assert cloud.slept == [5.0, 5.0, 300.0]
    assert [line for line in output.splitlines() if "still busy" in line] == [BUSY_LINE.format(5, 2, 6),
                                                                              BUSY_LINE.format(5, 3, 6)]


def test_a_step_whose_ssh_connection_stays_busy_fails_as_before_after_every_attempt(tmp_path: Path, repo: Path,
                                                                                     data: Path) -> None:
    cloud = Cloud(busy={"serve": 99})

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "Failed: serve failed (exit 255)." in output
    # ssh_busy_attempts (6) in all, five waits between them.
    assert ssh_calls(cloud, "serve") == 6
    assert cloud.slept == [5.0] * 5
    assert output.count("still busy; trying again") == 5
    assert cloud.vm[-1] == "install-server"
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


@pytest.mark.parametrize("attempts, wait, calls, slept", [(1, 5, 1, []), (3, 2, 3, [2.0, 2.0])])
def test_the_attempts_and_the_wait_follow_the_settings(tmp_path: Path, repo: Path, data: Path, attempts: int,
                                                       wait: int, calls: int, slept: list[float]) -> None:
    folder = prepared(tmp_path, repo, data)
    config(tmp_path, remote=REMOTE | {"ssh_busy_attempts": attempts, "ssh_busy_wait_seconds": wait})
    cloud = Cloud(busy={"serve": 99})

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 1
    assert "Failed: serve failed (exit 255)." in output
    assert ssh_calls(cloud, "serve") == calls
    assert cloud.slept == slept


@pytest.mark.parametrize("exit_code, output, errors", [
    (255, "", "kex_exchange_identification: Connection closed by remote host\n"),
    (1, "", BUSY_ACTIVE),
    # The busy text counts only on the standard error, where the CLI says it: a command on the machine may print
    # anything.
    (255, BUSY_ACTIVE, ""),
], ids=["255-without-the-busy-text", "the-busy-text-without-255", "the-busy-text-on-stdout-not-stderr"])
def test_any_other_ssh_failure_is_not_tried_again(tmp_path: Path, repo: Path, data: Path, exit_code: int,
                                                  output: str, errors: str) -> None:
    cloud = Cloud(busy={"serve": 1}, busy_answer=(exit_code, output, errors))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert f"Failed: serve failed (exit {exit_code})." in output
    assert ssh_calls(cloud, "serve") == 1
    assert cloud.slept == [] and "still busy" not in output


def test_a_busy_ssh_connection_is_tried_again_for_a_transfer_and_a_poll(tmp_path: Path, repo: Path,
                                                                       data: Path) -> None:
    sums = f"{ROOT}/inbox/inputs.sha256"
    cloud = Cloud(statuses=(STATUS_DONE,), busy={sums: 1, "status": 1})

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 0, output
    # The file is fed again on the second attempt: it arrives whole through ssh stdin, without chunks.
    assert "Sent inputs.sha256." in output and "upload" not in cli_commands(cloud)
    # Two transfers and one check of its SHA256.
    assert ssh_calls(cloud, sums) == 3
    assert ssh_calls(cloud, "status") == 2
    assert cloud.slept == [5.0, 300.0, 5.0]
    assert "Warning: the status cannot be read." not in output


@pytest.mark.parametrize("name, before, advance, calls, slept, failure", [
    # The deadline of a step is 10,000 + 2 h = 17,200 on the fake clock: 5 s left is exactly one wait.
    ("serve", "install-server", 7195.0, 1, [], "Failed: serve failed (exit 255)."),
    ("serve", "install-server", 7194.0, 2, [5.0], "Failed: serve failed (exit 255)."),
    # A poll is a final call: the hard deadline, 17,200 + 15 min = 18,100, after the poll's 300 s.
    ("status", "answer-bg", 7795.0, 1, [300.0], "Warning: the status cannot be read."),
    ("status", "answer-bg", 7794.0, 2, [300.0, 5.0], "Warning: the status cannot be read."),
], ids=["step-exactly-one-wait-left", "step-one-second-more", "poll-exactly-one-wait-left", "poll-one-second-more"])
def test_the_waits_never_pass_the_calls_deadline(tmp_path: Path, repo: Path, data: Path, name: str, before: str,
                                                 advance: float, calls: int, slept: list[float],
                                                 failure: str) -> None:
    cloud = Cloud(statuses=(STATUS_RUNNING,), busy={name: 99}, advance={before: advance})

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert ssh_calls(cloud, name) == calls
    assert cloud.slept == slept
    assert failure in output
    assert ("The cloud runtime's SSH connection is still busy; the deadline leaves no time to try again."
            in output)
    assert "deadline is reached." not in output
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_the_clis_real_busy_answer_is_read_from_its_errors_and_tried_again(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    # The fake CLI as a real process: its exit code and standard error come through the real run.
    state = tmp_path / "cloud"
    state.mkdir()
    (state / "ssh_busy").write_text("2", encoding="utf-8")
    monkeypatch.setenv("FAKECLI_STATE", str(state))
    cli = command_for(Path(__file__).with_name("fakecli.py"), tmp_path)
    remote = remote_job.load_remote_settings(config(tmp_path, remote=REMOTE | {"cli": str(cli)}))
    slept: list[float] = []
    # Before the deadlines are set only the attempts bound the waits.
    machine = remote_job.Machine(remote, "genai-real", remote_job.Effects(remote_job._run, slept.append, time.time),
                                 io.StringIO())

    assert machine.ssh("true") == (0, "")
    calls = (state / "calls.txt").read_text(encoding="utf-8").splitlines()
    assert [line.split()[2] for line in calls] == ["ssh", "ssh", "ssh"]
    assert slept == [5, 5]


def test_a_code_archive_that_does_not_unpack_stops_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud()
    original = cloud.ssh
    cloud.ssh = lambda cmd, stdin: (  # type: ignore[method-assign]
        (2, "") if cmd[:3] == ["sh", "-c", remote_job.UNPACK_CODE] else original(cmd, stdin))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "unpacking the code failed" in output


PIP = [CLI, "ssh", "-s", "genai-19700101-024640", "-i", KEY, "--", "python3", "-m", "pip", "install",
       "--require-hashes", "--no-deps", "-r", f"{ROOT}/code/requirements.txt"]
PROJECT = Path(__file__).resolve().parents[2]


# The runtime packages (pypdf, #670, 19.11.2026; the OCR packages, round 013, approved on 23.11.2026). onnxruntime is
# not among them (2.12.2026): it bundles Eigen under MPL-2.0, so the OCR needs it installed separately.
# tzdata for zoneinfo (family F01 GTFS, approved on 30.11.2026).
RUNTIME_PINS = ["pypdf==7.1.1", "numpy==2.5.5", "pypdfium2==5.15.2", "pillow==13.0.0", "tzdata==2026.6"]
HASHED_PINS = RUNTIME_PINS
_PIN_LINE = re.compile(r"([A-Za-z0-9_.-]+==[A-Za-z0-9_.]+) \\")
_HASH_LINE = re.compile(r"--hash=sha256:([0-9a-f]{64})( \\)?")


def hashed_pins(text: str) -> dict[str, list[str]]:
    """{pin: its hashes} of a requirements file, in file order; asserts that each pin follows a comment line and is
    followed only by its own hash lines."""
    pins: dict[str, list[str]] = {}
    current, previous, continued = None, "", False
    for line in (raw.strip() for raw in text.splitlines()):
        if not line:
            assert not continued
            continue
        hashed = _HASH_LINE.fullmatch(line)
        if continued:
            assert hashed is not None, line
            pins[current].append(hashed[1])
            continued = hashed[2] is not None
        elif line.startswith("#"):
            current = None
        else:
            pinned = _PIN_LINE.fullmatch(line)
            assert pinned is not None and previous.startswith("#"), line
            current, continued = pinned[1], True
            assert current not in pins
            pins[current] = []
        previous = line
    assert not continued
    return pins


def test_the_runtime_dependencies_are_pinned_without_extras_and_hashed_for_the_machine() -> None:
    texts = {name: (PROJECT / name).read_text(encoding="utf-8")
             for name in ("pyproject.toml", "requirements.txt", "requirements-dev.txt")}

    assert tomllib.loads(texts["pyproject.toml"])["project"]["dependencies"] == RUNTIME_PINS
    dev = {line.strip() for line in texts["requirements-dev.txt"].splitlines()}
    assert all(pin in dev for pin in RUNTIME_PINS)
    for name, text in texts.items():
        assert not any(word in text for word in ("onnxruntime==", "protobuf==", "flatbuffers==")), name
    # No extras anywhere: no "[" outside the comments of the requirements files.
    for name in ("requirements.txt", "requirements-dev.txt"):
        assert all("[" not in line for line in texts[name].splitlines() if not line.lstrip().startswith("#"))
    pins = hashed_pins(texts["requirements.txt"])
    assert list(pins) == HASHED_PINS
    assert all(pins[pin] for pin in HASHED_PINS)
    assert sorted(pins["pypdf==7.1.1"]) == ["04c5680d4b4cfa04ab505b09393fc949860c34a4dad6565284d11a2f5c3ce8b1",
                                            "2eff4e2fc5fb22a6d6711e6f1166cdc9ab5765d90cd0d77dfea3f4aa91a27b1d"]


def test_the_requirements_are_installed_by_their_hashes_after_unpacking_and_before_verify(
        tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 0, output
    assert cloud.calls.count(PIP) == 1
    place = cloud.calls.index(PIP)
    unpack = next(i for i, call in enumerate(cloud.calls) if remote_job.UNPACK_CODE in call)
    verify = next(i for i, call in enumerate(cloud.calls) if call[-1] == "verify")
    assert unpack < place < verify
    # The balance and the guard are checked before the install too.
    assert cloud.calls[place - 1][1] == "usage"


def test_requirements_that_do_not_install_stop_the_run_before_any_step(tmp_path: Path, repo: Path,
                                                                       data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), pip_code=1)

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "Failed: installing the requirements failed." in output
    assert cloud.vm == []
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]
    assert cloud.sessions == set()


def test_a_failed_install_shows_the_last_ten_lines_of_pip_before_the_failure(tmp_path: Path, repo: Path,
                                                                            data: Path) -> None:
    # Review 1 (#670, 19.11.2026): why pip failed is seen without opening the machine.
    output = "".join(f"out-{number}\n" for number in range(1, 13))
    errors = "".join(f"err-{number}\n" for number in range(1, 4))
    cloud = Cloud(statuses=(STATUS_DONE,), pip_code=1, pip_output=output, pip_errors=errors)

    code, printed = start(tmp_path, repo, data, cloud)

    assert code == 1
    tail = [f"out-{number}" for number in range(6, 13)] + ["err-1", "err-2", "err-3"]
    expected = "\n".join(tail) + "\nFailed: installing the requirements failed.\n"
    assert expected in printed
    assert "out-5\n" not in printed


def test_a_failed_install_without_output_prints_no_blank_line(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), pip_code=1)

    code, printed = start(tmp_path, repo, data, cloud)

    lines = printed.splitlines()
    failed = lines.index("Failed: installing the requirements failed.")
    assert code == 1 and lines[failed - 1].strip() != ""


def test_a_successful_install_prints_nothing_of_pip(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), pip_output="Successfully installed pypdf-7.1.1\n")

    code, printed = start(tmp_path, repo, data, cloud)

    assert code == 0, printed
    assert "Successfully installed" not in printed


def test_a_session_left_after_stop_fails_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), stop_ok=False)

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "A session is still running after stop" in output


def test_an_unreadable_session_list_fails_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,))
    original = cloud.run
    cloud.run = lambda argv, stdin, timeout=None: (  # type: ignore[method-assign]
        (1, "") if argv[1:2] == ["sessions"] else original(argv, stdin, timeout))

    assert start(tmp_path, repo, data, cloud)[0] == 1


def test_the_deadline_stops_polling_and_keeps_the_results(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_RUNNING,))

    code, output = start(tmp_path, repo, data, cloud, "--hours", "0.1")

    assert code == 1
    assert "The deadline is reached" in output
    # 0.1 h = 360 s: two polls of 300 s.
    assert cloud.vm[-3:] == ["status", "status", "pack-results"]
    assert (repo / "runs" / "19700101-024640" / "results" / "results.tar.gz").is_file()


def test_a_balance_falling_under_the_minimum_stops_polling(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(poll_balances=(29.0,), statuses=(STATUS_RUNNING,))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "The balance fell to 29.00 units, under 30" in output
    assert cloud.vm[-2:] == ["status", "pack-results"]


def test_spending_the_unit_limit_stops_polling(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(poll_balances=(81.0, 80.0), statuses=(STATUS_RUNNING,))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "20.00 units spent, the limit is 20" in output
    assert cloud.vm.count("status") == 2


def test_an_unreadable_status_or_a_bad_snapshot_only_warns(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=({"garbage": "not json\n"}, {"garbage": "{cut\n"}, STATUS_RUNNING, STATUS_DONE),
                  corrupt_download=f"{ROOT}/results/run.snapshot.jsonl")
    fails = iter([True, False, True, False])
    original = cloud.run
    cloud.run = lambda argv, stdin, timeout=None: (  # type: ignore[method-assign]
        (1, "") if argv[1:2] == ["usage"] and cloud.slept and next(fails, False) else original(argv, stdin, timeout))

    code, output = start(tmp_path, repo, data, cloud)

    # The snapshot never arrives intact: the run log is missing at the end.
    assert code == 1
    assert "Warning: the status cannot be read" in output
    assert "Warning: run.jsonl" in output
    # A read that works in between: the failed reads never reach 3 in a row.
    assert "Warning: the balance cannot be read (1 of 3 in a row)." in output
    assert "could not be read" not in output
    assert not (repo / "runs" / "19700101-024640" / "results" / "run.jsonl").exists()


def test_three_failed_balance_reads_in_a_row_stop_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_RUNNING,))
    original = cloud.run
    cloud.run = lambda argv, stdin, timeout=None: (  # type: ignore[method-assign]
        (1, "") if argv[1:2] == ["usage"] and cloud.slept else original(argv, stdin, timeout))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "Warning: the balance cannot be read (3 of 3 in a row)." in output
    assert "The balance could not be read 3 times in a row: the run stops." in output
    assert cloud.vm.count("status") == 3


def test_failed_balance_reads_between_the_steps_stop_the_run(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud()
    folder = prepared(tmp_path, repo, data)
    config(tmp_path, remote=REMOTE | {"max_failed_usage_reads": 2})
    reads = iter(range(1000))
    original = cloud.run
    cloud.run = lambda argv, stdin, timeout=None: (  # type: ignore[method-assign]
        (1, "") if argv[1:2] == ["usage"] and next(reads) > 0 else original(argv, stdin, timeout))

    code, output = start(tmp_path, repo, data, cloud, job=folder)

    assert code == 1
    assert "The balance could not be read 2 times in a row" in output
    assert cloud.vm == []
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_truncation_in_the_server_log_fails_the_run_after_the_download(tmp_path: Path, repo: Path,
                                                                       data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), pack_code=1)

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert '"truncation_lines": 1' in output
    assert (repo / "runs" / "19700101-024640" / "results" / "results.tar.gz").is_file()


def test_pack_results_without_an_archive_report_fails(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,))
    original = cloud.ssh
    cloud.ssh = lambda cmd, stdin: (  # type: ignore[method-assign]
        (1, "Failed: disk full\n") if cmd[-1] == "pack-results" else original(cmd, stdin))

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "pack-results gave no archive" in output
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_a_results_archive_that_does_not_match_its_sha256_fails(tmp_path: Path, repo: Path, data: Path) -> None:
    cloud = Cloud(statuses=(STATUS_DONE,), corrupt_download=f"{ROOT}/results/results.tar.gz")

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert "results.tar.gz did not arrive intact" in output
    assert not (repo / "runs" / "19700101-024640" / "results" / "results.tar.gz").exists()


def test_a_job_without_a_runner_checks_the_machine_and_packs(tmp_path: Path, repo: Path, data: Path) -> None:
    code, output = prepare(repo, data, config(tmp_path), "--set", "Train")
    cloud = Cloud()

    code, output = start(tmp_path, repo, data, cloud, job=Path(output.strip()))

    assert code == 0, output
    assert cloud.vm == ["verify", "unpack", "install-server", "serve", "model", "index", "pack-results"]
    assert cloud.slept == []


def test_run_with_a_missing_job_is_an_error(tmp_path: Path, repo: Path, data: Path) -> None:
    config(tmp_path)

    code, output = start(tmp_path, repo, data, Cloud(), job=tmp_path / "nothing")

    assert code == 2
    assert "job.json" in output


def test_the_default_runner_feeds_a_file_and_reads_the_output(tmp_path: Path) -> None:
    source = tmp_path / "in.txt"
    source.write_bytes(b"fed")

    assert remote_job._run([sys.executable, "-c", "import sys; print(sys.stdin.read())"], source) == (0, "fed\n")
    assert remote_job._run([sys.executable, "-c", "import sys; sys.exit(sys.stdin.read() or 4)"], None) == (4, "")
    with pytest.raises(subprocess.TimeoutExpired):
        remote_job._run([sys.executable, "-c", "import time; time.sleep(10)"], None, 0.5)


def test_a_timeout_kills_the_whole_process_tree_in_time(tmp_path: Path) -> None:
    pids = tmp_path / "pids.txt"
    started = time.monotonic()

    with pytest.raises(subprocess.TimeoutExpired):
        remote_job._run([sys.executable, "-c", FAMILY, str(pids)], None, 1.5)

    assert time.monotonic() - started < 1.5 + 5
    assert gone([int(pid) for pid in pids.read_text(encoding="utf-8").split()])


def test_output_larger_than_a_pipe_buffer_is_read_whole_and_errors_reach_the_console(
        tmp_path: Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    # 1 MB: far over any pipe buffer.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    script = "import sys; sys.stdout.write('x' * 1_000_000 + '\\n'); sys.stderr.write('a warning\\n')"

    code, output = remote_job._run([sys.executable, "-c", script], None, 30)

    assert (code, len(output)) == (0, 1_000_001)
    assert "a warning" in capfd.readouterr().err
    # The scratch folder of the output files is removed.
    assert list(tmp_path.iterdir()) == []


def test_a_calls_errors_come_back_with_its_output_and_still_reach_the_console(
        capfd: pytest.CaptureFixture[str]) -> None:
    # The CLI says only on its standard error why an ssh call failed (17.11.2026).
    script = "import sys; sys.stdout.write('out\\n'); sys.stderr.write('refused\\n'); sys.exit(255)"

    code, output = remote_job._run([sys.executable, "-c", script], None, 30)

    assert (code, output, output.errors) == (255, "out\n", "refused\n")
    assert "refused" in capfd.readouterr().err
    # A call that says nothing there has no errors.
    assert remote_job._run([sys.executable, "-c", "print('quiet')"], None, 30)[1].errors == ""


def test_the_child_has_no_console_window_on_windows_and_a_session_elsewhere() -> None:
    # No window for any call (round 4 of review); taskkill /T follows the parent pids without a group of its own.
    assert remote_job._group(True) == {"creationflags": remote_job.CREATE_NO_WINDOW}
    assert remote_job._group(False) == {"start_new_session": True}


def kill_seconds() -> float:
    """How long ending a process tree takes on this machine now: the slower of two kills of a fresh process. Under
    load a kill takes seconds: taskkill reads every process of the machine (measured, 17.11.2026)."""
    seconds = []
    for _ in range(2):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        begun = time.monotonic()
        kill([process.pid])
        seconds.append(time.monotonic() - begun)
        process.wait(60)
    return max(seconds)


# The child and grandchild of the Ctrl+C test sleep this long: far longer than any bound of the test.
CTRL_C_CHILD_SECONDS = 60


def test_ctrl_c_during_a_call_ends_it_at_once_and_kills_the_tree(tmp_path: Path) -> None:
    import _thread
    import threading
    pids = tmp_path / "pids.txt"
    pressed: list[float] = []
    # The 3 s this test had, or a kill twice as slow as the one measured and a second more; never near the sleep.
    bound = max(3.0, 2 * kill_seconds() + 1)
    assert bound < CTRL_C_CHILD_SECONDS / 2

    def press() -> None:
        # Ctrl+C once the child and its grandchild run (Python takes about 1 s to start here).
        deadline = time.monotonic() + 15
        while not pids.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.2)
        pressed.append(time.monotonic())
        _thread.interrupt_main()

    threading.Thread(target=press, daemon=True).start()

    with pytest.raises(KeyboardInterrupt):
        remote_job._run([sys.executable, "-c", FAMILY.replace("12", str(CTRL_C_CHILD_SECONDS)), str(pids)], None,
                        2 * CTRL_C_CHILD_SECONDS)

    ended = time.monotonic()
    family = [int(pid) for pid in pids.read_text(encoding="utf-8").split()]
    try:
        assert ended - pressed[0] < bound
        assert gone(family)
    finally:
        kill(family)


def test_a_child_that_ends_while_a_grandchild_holds_its_output_returns_at_once(tmp_path: Path) -> None:
    # The grandchild holds the output for 30 s; reading a pipe would wait for it (the mutant of round 3).
    script = ("import subprocess, sys\n"
              "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
              "print(g.pid)\n")
    started = time.monotonic()

    code, output = remote_job._run([sys.executable, "-c", script], None, 60)

    try:
        assert code == 0
        assert time.monotonic() - started < 10
    finally:
        kill([int(output.split()[0])])
    assert gone([int(output.split()[0])])


@pytest.mark.skipif(os.name != "nt", reason="taskkill is the Windows way; the machine side uses killpg")
def test_the_tree_is_killed_with_taskkill_on_windows() -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], **remote_job._group(True))

    assert remote_job._kill_tree(process.pid, True) is None
    assert process.wait(5) != 0


def test_elsewhere_the_tree_is_killed_by_its_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killed.append((pid, sig)), raising=False)

    assert remote_job._kill_tree(77, False) is None
    assert killed == [(77, remote_job.KILL_SIGNAL)]

    def fail(pid: int, sig: int) -> None:
        raise ProcessLookupError("gone")

    monkeypatch.setattr(os, "killpg", fail, raising=False)
    assert remote_job._kill_tree(77, False) == "killpg failed (ProcessLookupError)"


@pytest.mark.parametrize("argv, seconds, problem", [
    ([sys.executable, "-c", "import time; time.sleep(30)"], 0.5, "the kill command did not finish in 0.5 s"),
    (["no-such-kill-command-for-tests"], 10, "the kill command could not start (FileNotFoundError)"),
])
def test_a_kill_command_that_hangs_or_cannot_start_is_bounded_and_reported(monkeypatch: pytest.MonkeyPatch,
                                                                           argv: list[str], seconds: float,
                                                                           problem: str) -> None:
    # Reported even for a process that is not running (77): only a kill command that ran and failed is checked.
    monkeypatch.setattr(remote_job, "_kill_argv", lambda pid: argv)
    monkeypatch.setattr(remote_job, "KILL_SECONDS", seconds)
    started = time.monotonic()

    assert remote_job._kill_tree(77, True) == problem
    assert time.monotonic() - started < seconds + 5


# A kill command that runs and fails, as taskkill /T does under load for a process of the tree that ended with its
# parent (a venv's python.exe ends with its child), though the whole tree is gone (measured, 17.11.2026).
FAILED_KILL = [sys.executable, "-c", "raise SystemExit(128)"]


class Clock:
    """remote_job's clock and sleep: the clock moves only when the code sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """A failed kill command, a fake clock, and a wait of 10 s after the kill in slices of 0.5 s: exact in binary."""
    fake = Clock()
    monkeypatch.setattr(remote_job, "_kill_argv", lambda pid: FAILED_KILL)
    monkeypatch.setattr(remote_job, "time", fake)
    monkeypatch.setattr(remote_job, "KILL_SECONDS", 10)
    monkeypatch.setattr(remote_job, "WAIT_SLICE_SECONDS", 0.5)
    return fake


@pytest.mark.parametrize("ends_at", [0, 3, 10])
def test_a_failed_kill_of_a_process_that_ends_within_the_wait_is_no_failure(clock: Clock,
                                                                             monkeypatch: pytest.MonkeyPatch,
                                                                             ends_at: float) -> None:
    # Ended already, during the wait, and exactly at its limit.
    monkeypatch.setattr(remote_job, "_windows_process", lambda pid: (clock.now < ends_at, 1))

    assert remote_job._kill_tree(77, True) is None
    assert clock.now == ends_at


def test_a_failed_kill_of_a_process_still_running_at_the_limit_is_reported(clock: Clock,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    # It would end half a slice later: the wait stops at its limit.
    monkeypatch.setattr(remote_job, "_windows_process", lambda pid: (clock.now < 10.5, 1))

    assert remote_job._kill_tree(77, True) == "the kill command ended with exit 128"
    assert clock.now == 10


def test_a_failed_kill_of_a_process_that_cannot_be_opened_is_no_failure(clock: Clock,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    # A process that cannot be opened has ended, as process_alive reads it.
    monkeypatch.setattr(remote_job, "_windows_process", lambda pid: None)

    assert remote_job._kill_tree(77, True) is None
    assert clock.now == 0


@pytest.mark.skipif(os.name != "nt", reason="taskkill is the Windows way; the machine side uses killpg")
def test_a_failed_kill_of_a_real_process_is_judged_by_whether_it_runs(clock: Clock) -> None:
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait(60)

    # The Popen holds the ended process's handle, so its pid is not reused; this process runs.
    assert remote_job._kill_tree(ended.pid, True) is None
    assert remote_job._kill_tree(os.getpid(), True) == "the kill command ended with exit 128"
    assert clock.now == 10


@pytest.mark.skipif(os.name != "nt", reason="taskkill is the Windows way; the machine side uses killpg")
def test_a_call_whose_tree_is_killed_by_a_failing_kill_command_gets_no_note(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    # The kill command kills the whole tree and still ends with 128, as taskkill /T does under load.
    monkeypatch.setattr(remote_job, "_kill_argv",
                        lambda pid: ["cmd", "/c", f"taskkill /T /F /PID {pid} >NUL & exit 128"])
    pids = tmp_path / "pids.txt"
    cut: list[float] = []

    def timed_out_once_both_run(process: subprocess.Popen, timeout: float | None) -> int:
        # The deadline passes once the child has written both pids, however slow its start (review of 17.11.2026).
        deadline = time.monotonic() + CTRL_C_CHILD_SECONDS
        while len(pids.read_text(encoding="utf-8").split() if pids.is_file() else []) < 2 \
                and time.monotonic() < deadline:
            time.sleep(0.05)
        cut.append(time.monotonic())
        raise subprocess.TimeoutExpired(process.args, timeout)

    monkeypatch.setattr(remote_job, "_wait", timed_out_once_both_run)

    # The child and grandchild sleep far longer than the wait after a failed kill (KILL_SECONDS): only a kill ends
    # them in time.
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        remote_job._run([sys.executable, "-c", FAMILY.replace("12", str(CTRL_C_CHILD_SECONDS)), str(pids)], None, 1)

    ended = time.monotonic()
    family = [int(pid) for pid in pids.read_text(encoding="utf-8").split()]
    try:
        assert len(family) == 2
        assert getattr(raised.value, "__notes__", []) == []
        # Well before the child's sleep: killed, not waited for.
        assert ended - cut[0] < CTRL_C_CHILD_SECONDS / 2
        assert gone(family)
    finally:
        kill(family)


def test_a_failed_kill_is_noted_and_the_child_still_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_job, "_kill_tree", lambda pid, windows: "taskkill ended with exit 5")
    started = time.monotonic()

    with pytest.raises(subprocess.TimeoutExpired) as raised:
        remote_job._run([sys.executable, "-c", "import time; time.sleep(30)"], None, 0.5)

    assert raised.value.__notes__ == ["the process tree could not be killed (taskkill ended with exit 5)"]
    assert time.monotonic() - started < 0.5 + 10


def test_a_real_hanging_step_is_cut_at_the_deadline_and_the_session_stopped(tmp_path: Path, repo: Path,
                                                                            data: Path) -> None:
    cloud = Cloud()
    folder = prepared(tmp_path, repo, data)
    pids = tmp_path / "pids.txt"
    fake = cloud.run
    cloud.run = lambda argv, stdin, timeout=None: (  # type: ignore[method-assign]
        remote_job._run([sys.executable, "-c", FAMILY, str(pids)], None, timeout)
        if argv[-1] == "install-server" else fake(argv, stdin, timeout))
    started = time.monotonic()

    # 0.0005 h = 1.8 s until the deadline; the fake clock stands still, so every step gets 1.8 s.
    code, output = start(tmp_path, repo, data, cloud, "--hours", "0.0005", job=folder)

    assert time.monotonic() - started < 1.8 + 10
    assert code == 1
    assert "install-server did not finish before the deadline (2 s)." in output
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]
    assert gone([int(pid) for pid in pids.read_text(encoding="utf-8").split()])


def test_a_kill_that_failed_is_reported_and_the_session_still_stopped(tmp_path: Path, repo: Path,
                                                                     data: Path) -> None:
    cloud = Cloud(hang="install-server", hang_note="the process tree could not be killed (exit 5)")

    code, output = start(tmp_path, repo, data, cloud)

    assert code == 1
    assert ("install-server did not finish before the deadline (7200 s); the process tree could not be killed "
            "(exit 5).") in output
    assert cli_commands(cloud)[-2:] == ["stop", "sessions"]


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["remote_job.py", "prepare", "--set", "Train"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(remote_job.__file__)), run_name="__main__")

    assert exit_info.value.code == 2
