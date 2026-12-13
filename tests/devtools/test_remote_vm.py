"""The steps of a run on the cloud machine (package D1 plan, 16.11.2026). Commands, detached processes, downloads
and the model server are fakes: nothing here starts a server, a model or a network connection beyond this machine."""

import hashlib
import io
import json
import os
import runpy
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import pytest

import remote_vm
from conftest import TEST_COLUMNS, TRAIN_COLUMNS, dev_row, question_row, write_csv
from devfixtures import hashed_data
from genai_skopje.model.config import ModelSettings
from genai_skopje.model.server import ServerUnavailable

DIGEST = "d" * 64
SOURCES = {"SRC_a": ("table.csv", b"stop_id,name\n1,Centar\n2,Aerodrom\n", "Train"),
           "SRC_b": ("notes.txt", b"Plain words.\n", "Train"),
           "SRC_t": ("secret-name.csv", b"a,b\n1,2\n", "Test")}
HOST_ENV = {"SERVER_HOST": "127.0.0.1:11434", "SERVER_FLAG": "1"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def server_archive(path: Path, members: dict[str, bytes]) -> bytes:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path.read_bytes()


def make_job(tmp_path: Path, *, prefix: str = "sources/", extra: dict[str, bytes] | None = None,
             drop: str | None = None, set_name: str = "Train", runner: str = "answer_runner",
             **spec: object) -> Path:
    """A job folder as remote_job.py leaves it on the machine: the inbox with its inputs, sums and job.json."""
    data = hashed_data(tmp_path, SOURCES)
    train = question_row("t1", ["SRC_a"], case="c", domain="transport")
    write_csv(data / "Train.csv", TRAIN_COLUMNS, [train | {"Answer": "Two.", "Evidence": "[]"}])
    write_csv(data / "Test.csv", TEST_COLUMNS, [question_row("q1", ["SRC_t"])])
    root = tmp_path / "root"
    inbox = root / "inbox"
    inbox.mkdir(parents=True)
    for name in ("SourceManifest.csv", "Train.csv", "Test.csv"):
        shutil.copyfile(data / name, inbox / name)
    with zipfile.ZipFile(inbox / "Sources.zip", "w") as archive:
        for path in sorted((data / "sources").iterdir()):
            if path.name != drop:
                archive.writestr(prefix + path.name, path.read_bytes())
        for name, content in (extra or {}).items():
            archive.writestr(name, content)
    (inbox / "code.tar").write_bytes(b"code")
    inputs = ["code.tar", "SourceManifest.csv", "Train.csv", "Test.csv", "Sources.zip"]
    job = {"job": "j1", "commit": "c" * 40, "set": set_name, "question_count": 4, "inputs": inputs,
           "sources_archive": "Sources.zip", "runner": runner,
           "model": {"name": "m:3b", "digest": DIGEST, "runtime_version": "0.9.1", "retry_wait_seconds": 2,
                     "request_timeout_seconds": 10},
           "server": {"archive_url": "https://example.org/srv.tgz", "archive_sha256": "0" * 64,
                      "binary": "bin/srv", "env": HOST_ENV}} | spec
    (inbox / "job.json").write_text(json.dumps(job), encoding="utf-8")
    write_sums(root)
    return root


def write_sums(root: Path) -> None:
    inbox = root / "inbox"
    # job.json is covered by the sums too: the machine trusts it only by them (review, 16.11.2026).
    names = json.loads((inbox / "job.json").read_text(encoding="utf-8"))["inputs"] + ["job.json"]
    (inbox / "inputs.sha256").write_text(
        "".join(f"{sha((inbox / name).read_bytes())}  {name}\n" for name in names), encoding="utf-8")


def edit_job(root: Path, **changes: object) -> None:
    path = root / "inbox" / "job.json"
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | changes), encoding="utf-8")


class Server:
    """A model server that answers from attributes; version fails `down` times first."""

    def __init__(self, settings: ModelSettings, down: int = 0, quantization: str = "F16") -> None:
        self.settings, self.down, self.quantization, self.loaded = settings, down, quantization, False

    def version(self) -> str:
        if self.down:
            self.down -= 1
            raise ServerUnavailable("not yet")
        return "0.9.1"

    def tags(self) -> list[dict]:
        return [{"name": "m:3b", "digest": DIGEST}]

    def show(self) -> dict:
        return {"model_info": {"general.parameter_count": 3_000_000_000},
                "details": {"quantization_level": self.quantization}, "license": "Licence\n"}

    def load(self) -> None:
        self.loaded = True

    def ps(self) -> list[dict]:
        return [{"name": "m:3b", "size": 10, "size_vram": 10}] if self.loaded else []


class Machine:
    """The fake effects: records every command, never runs one."""

    def __init__(self, run_code: int = 0, down: int = 0, quantization: str = "F16") -> None:
        self.runs: list[tuple[list[str], dict | None]] = []
        self.spawned: list[tuple[list[str], Path, dict | None]] = []
        self.living: set[int] = set()
        self.slept: list[float] = []
        self.clock = 1000.0
        self.files: dict[str, bytes] = {}
        self.run_code, self.down, self.quantization = run_code, down, quantization

    def effects(self) -> remote_vm.Effects:
        return remote_vm.Effects(self.run, self.spawn, self.download, lambda pid: pid in self.living, self.sleep,
                                 lambda: self.clock, lambda settings: Server(settings, self.down, self.quantization))

    def run(self, argv: list[str], env: dict | None) -> int:
        self.runs.append((argv, env))
        return self.run_code

    def spawn(self, argv: list[str], log: Path, env: dict | None) -> int:
        self.spawned.append((argv, log, env))
        self.living.add(4242)
        return 4242

    def download(self, url: str, path: Path, timeout: float) -> None:
        path.write_bytes(self.files[url])

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.clock += seconds


def run(root: Path, command: str, machine: Machine | None = None) -> tuple[int, str]:
    out = io.StringIO()
    code = remote_vm.main(["--root", str(root), command], out, (machine or Machine()).effects())
    return code, out.getvalue()


def test_verify_passes_when_every_input_matches(tmp_path: Path) -> None:
    # The five inputs and job.json.
    assert run(make_job(tmp_path), "verify") == (0, "Verified 6 inputs.\n")


def test_one_mismatch_exits_with_2_and_nothing_is_unpacked(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    (root / "inbox" / "Train.csv").write_bytes(b"changed")

    code, output = run(root, "unpack")

    assert code == 2
    assert "1 input(s) missing or not matching inputs.sha256: Train.csv" in output
    assert not (root / "data").exists()


def test_an_input_of_the_job_without_a_sum_or_file_is_refused(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    (root / "inbox" / "Test.csv").unlink()

    assert run(root, "verify")[0] == 2
    edit_job(root, inputs=["code.tar", "Sources.zip", "extra.bin"])

    assert "extra.bin" in run(root, "verify")[1]


def test_a_job_file_that_does_not_match_its_sum_is_refused(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    edit_job(root, runner="other_runner")

    code, output = run(root, "unpack")

    assert code == 2
    assert "1 input(s) missing or not matching inputs.sha256: job.json" in output
    assert not (root / "data").exists()


def test_sums_without_the_job_file_are_refused(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    sums = root / "inbox" / "inputs.sha256"
    sums.write_text("".join(line + "\n" for line in sums.read_text(encoding="utf-8").splitlines()
                            if not line.endswith("job.json")), encoding="utf-8")

    code, output = run(root, "verify")

    assert code == 2
    assert "job.json" in output


@pytest.mark.parametrize("change, message", [
    ({"set": "Other"}, "the set 'Other'"),
    ({"inputs": ["../x"]}, "plain file name"),
    ({"sources_archive": "Other.zip"}, "the sources archive must be one of the inputs"),
    ({"sources_archive": "../Sources.zip"}, "plain file name"),
    ({"server": {"archive_url": "x"}}, "lacks server.archive_sha256, server.binary, server.env"),
    # The local settings a job carries (the owner's decision of 16.11.2026): the four tables of answering only.
    ({"settings": {"paths": {"data_dir": "x"}}}, "settings may hold answering, packing, retrieval, readers, tools"),
    ({"settings": {"packing": 3}}, "settings may hold answering, packing, retrieval, readers, tools"),
    ({"settings": ["packing"]}, "settings may hold answering, packing, retrieval, readers, tools"),
])
def test_an_unusable_job_exits_with_2(tmp_path: Path, change: dict, message: str) -> None:
    root = make_job(tmp_path)
    edit_job(root, **change)

    code, output = run(root, "verify")

    assert code == 2
    assert message in output


@pytest.mark.parametrize("settings", [{}, {"packing": {"evidence_max_tokens": 4000}, "readers": {}}])
def test_a_job_with_local_settings_of_answering_is_accepted(tmp_path: Path, settings: dict) -> None:
    root = make_job(tmp_path)
    edit_job(root, settings=settings)

    assert remote_vm.load_job(root).spec["settings"] == settings


def test_a_missing_job_file_exits_with_2(tmp_path: Path) -> None:
    code, output = run(tmp_path, "verify")

    assert code == 2
    assert "cannot be read as JSON" in output


def test_a_sum_line_with_a_path_is_refused(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    with (root / "inbox" / "inputs.sha256").open("a", encoding="utf-8") as handle:
        handle.write(f"{'0' * 64}  sub/x\n")

    assert run(root, "verify")[0] == 2


@pytest.mark.parametrize("prefix", ["sources/", ""])
def test_unpack_writes_the_manifest_files_with_or_without_their_folder(tmp_path: Path, prefix: str) -> None:
    root = make_job(tmp_path, prefix=prefix)

    code, output = run(root, "unpack")

    assert (code, output) == (0, "Verified 6 inputs.\nUnpacked 3 sources.\n")
    for source_id, (original, content, _) in SOURCES.items():
        assert (root / "data" / "sources" / f"{source_id}__{original}").read_bytes() == content
    assert (root / "data" / "Train.csv").is_file()


def test_unpack_without_the_test_questions_copies_the_other_csvs(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    (root / "inbox" / "Test.csv").unlink()
    edit_job(root, inputs=["code.tar", "SourceManifest.csv", "Train.csv", "Sources.zip"])
    write_sums(root)
    with (root / "inbox" / "inputs.sha256").open("a", encoding="utf-8") as handle:
        handle.write("\n")

    assert run(root, "unpack")[0] == 0
    assert sorted(path.name for path in (root / "data").iterdir()) == ["SourceManifest.csv", "Train.csv", "sources"]


@pytest.mark.parametrize("extra, drop, message", [
    ({"sources/SRC_z__more.csv": b"x"}, None, "1 unknown file(s), 0 missing, 0 of another size"),
    (None, "SRC_b__notes.txt", "0 unknown file(s), 1 missing, 0 of another size"),
    ({"sources/SRC_b__notes.txt": b"other size"}, "SRC_b__notes.txt", "0 unknown file(s), 0 missing, 1 of another"),
])
def test_an_archive_that_differs_from_the_manifest_is_refused_by_counts(tmp_path: Path, extra: dict | None,
                                                                         drop: str | None, message: str) -> None:
    root = make_job(tmp_path, extra=extra, drop=drop)

    code, output = run(root, "unpack")

    assert code == 1
    assert message in output
    # Counts only: no source name in the output.
    assert "secret-name" not in output and "notes" not in output


@pytest.mark.parametrize("name", ["../evil.txt", "/abs.txt", "sources/..\\evil.txt", "C:/x.txt"])
def test_an_archive_path_out_of_its_folder_is_refused(tmp_path: Path, name: str) -> None:
    root = make_job(tmp_path, extra={name: b"x"})

    code, output = run(root, "unpack")

    assert code == 1
    assert "a path outside its folder" in output
    assert not (tmp_path / "evil.txt").exists()


def installed(tmp_path: Path, members: dict[str, bytes], pinned: str | None = None,
              url: str = "https://example.org/srv.tgz") -> tuple[Path, Machine, tuple[int, str]]:
    root = make_job(tmp_path)
    archive = server_archive(tmp_path / "built.tgz", members)
    edit_job(root, server={"archive_url": url, "archive_sha256": pinned or sha(archive), "binary": "bin/srv",
                           "env": HOST_ENV})
    machine = Machine()
    machine.files[url] = archive
    return root, machine, run(root, "install-server", machine)


def test_install_server_checks_the_pinned_sha256_and_unpacks_the_binary(tmp_path: Path) -> None:
    root, _, (code, output) = installed(tmp_path, {"bin/srv": b"#!/bin/sh\n", "lib/x.so": b"x"})

    assert code == 0
    assert output.startswith("Installed the model server, SHA256 ")
    binary = root / "server" / "files" / "bin" / "srv"
    assert binary.read_bytes() == b"#!/bin/sh\n"
    # Windows has no execute bit; the machine is Linux.
    assert binary.stat().st_mode & 0o100 or os.name == "nt"


def test_a_server_archive_with_another_sha256_is_deleted_and_fails(tmp_path: Path) -> None:
    root, _, (code, output) = installed(tmp_path, {"bin/srv": b"x"}, pinned="1" * 64)

    assert code == 1
    assert "not the pinned one; it was deleted" in output
    assert not (root / "server" / "srv.tgz").exists()
    assert not (root / "server" / "files").exists()


@pytest.mark.parametrize("url", ["http://example.org/srv.tgz", "https://example.org/"])
def test_a_server_url_that_is_not_an_https_file_is_refused(tmp_path: Path, url: str) -> None:
    assert installed(tmp_path, {"bin/srv": b"x"}, url=url)[2][0] == 2


def test_an_archive_without_the_binary_fails(tmp_path: Path) -> None:
    _, _, (code, output) = installed(tmp_path, {"bin/other": b"x"})

    assert code == 1
    assert "binary is not in the archive" in output


def test_an_archive_member_out_of_its_folder_fails(tmp_path: Path) -> None:
    _, _, (code, _) = installed(tmp_path, {"../evil": b"x", "bin/srv": b"x"})

    assert code == 1
    assert not (tmp_path / "root" / "server" / "evil").exists()


def test_serve_starts_the_server_with_its_environment_and_waits_for_it(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    machine = Machine(down=2)

    code, output = run(root, "serve", machine)

    assert (code, output) == (0, "The model server answers, version 0.9.1.\n")
    argv, log, env = machine.spawned[0]
    assert argv == [str(root / "server" / "files" / "bin" / "srv"), "serve"]
    assert log == root / "results" / "server.log"
    assert env["SERVER_HOST"] == "127.0.0.1:11434" and env["SERVER_FLAG"] == "1"
    assert machine.slept == [2.0, 2.0]
    assert (root / "results" / "server.pid").read_text(encoding="utf-8") == "4242"


def test_serve_does_not_start_a_second_server(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    machine = Machine()
    run(root, "serve", machine)

    assert run(root, "serve", machine)[0] == 0
    assert len(machine.spawned) == 1


@pytest.mark.parametrize("env", [{"SERVER_FLAG": "1"}, {"SERVER_HOST": "0.0.0.0:11434"},
                                 {"SERVER_HOST": "127.0.0.1:11434", "OTHER_HOST": "10.0.0.5:1"}])
def test_a_server_host_off_this_machine_or_missing_is_refused(tmp_path: Path, env: dict) -> None:
    root = make_job(tmp_path)
    edit_job(root, server={"archive_url": "https://e.org/s.tgz", "archive_sha256": "0" * 64, "binary": "bin/srv",
                           "env": env})
    machine = Machine()

    code, output = run(root, "serve", machine)

    assert code == 2
    assert "host to the endpoint" in output
    assert machine.spawned == []


def test_a_server_that_never_answers_fails_at_its_deadline(tmp_path: Path) -> None:
    code, output = run(make_job(tmp_path), "serve", Machine(down=100))

    assert code == 1
    assert "did not answer in 10.0 s" in output


def test_model_pulls_guards_loads_and_records_the_identity(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    machine = Machine()

    code, output = run(root, "model", machine)

    assert code == 0
    assert machine.runs[0][0] == [str(root / "server" / "files" / "bin" / "srv"), "pull", "m:3b"]
    assert machine.runs[0][1]["SERVER_HOST"] == "127.0.0.1:11434"
    assert json.loads((root / "results" / "model.json").read_text(encoding="utf-8")) == {
        "digest": DIGEST, "parameters": 3_000_000_000, "quantization": "F16", "runtime_version": "0.9.1",
        "licence_head": "Licence"}
    assert "3000000000 parameters, F16" in output


def test_a_failed_pull_fails(tmp_path: Path) -> None:
    assert run(make_job(tmp_path), "model", Machine(run_code=1)) == (1, "Failed: Pulling the model failed.\n")


def test_a_model_the_guard_refuses_fails_before_loading(tmp_path: Path) -> None:
    root = make_job(tmp_path)

    code, output = run(root, "model", Machine(quantization="Q4_K_M"))

    assert code == 1
    assert "quantization 'Q4_K_M'" in output
    assert not (root / "results" / "model.json").exists()


def indexed(root: Path) -> set[str]:
    return {path.name for path in (root / "cache" / "retrieval").iterdir()}


def test_index_builds_only_the_sources_of_the_chosen_set(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    run(root, "unpack")

    code, output = run(root, "index")

    assert (code, output) == (0, "Indexed 1 of 1 sources of the Train set; problems: none.\n")
    assert indexed(root) == {sha(SOURCES["SRC_a"][1])}


def test_index_of_the_dev_set_reads_the_dev_file_of_the_code(tmp_path: Path) -> None:
    root = make_job(tmp_path, set_name="dev", dev_file="dev/dev.csv")
    run(root, "unpack")
    (root / "code" / "dev").mkdir(parents=True)
    write_csv(root / "code" / "dev" / "dev.csv", TRAIN_COLUMNS,
              [dev_row("d1", ["SRC_b"], evidence=["notes.txt, line 1"])])

    assert run(root, "index")[0] == 0
    assert indexed(root) == {sha(SOURCES["SRC_b"][1])}


def test_index_of_the_test_set_and_a_source_that_cannot_be_read(tmp_path: Path) -> None:
    root = make_job(tmp_path, set_name="Test")
    run(root, "unpack")
    (root / "data" / "sources" / "SRC_t__secret-name.csv").write_bytes(b"changed!")

    code, output = run(root, "index")

    assert (code, output) == (0, "Indexed 0 of 1 sources of the Test set; problems: source 1.\n")


def test_index_without_the_data_fails(tmp_path: Path) -> None:
    code, output = run(make_job(tmp_path), "index")

    assert code == 1
    assert output.startswith("Failed: SourceManifest.csv not found")


def test_answer_bg_starts_the_runner_detached_with_a_pid_file(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    machine = Machine()

    assert run(root, "answer-bg", machine) == (0, "The runner started, pid 4242.\n")
    argv, log, env = machine.spawned[0]
    assert argv[1:] == ["-m", "answer_runner", "--root", str(root), "--job", str(root / "inbox" / "job.json"),
                        "--out", str(root / "results" / "run.jsonl")]
    assert log == root / "results" / "answer.log"
    assert env["PYTHONPATH"] == str(root / "code" / "src")
    assert json.loads((root / "results" / "answer.pid").read_text(encoding="utf-8")) == {"pid": 4242,
                                                                                        "started": 1000.0}


def test_answer_bg_refuses_a_second_runner_and_a_job_without_one(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    machine = Machine()
    run(root, "answer-bg", machine)

    assert run(root, "answer-bg", machine) == (1, "Failed: The runner is already running.\n")
    edit_job(root, runner="")
    assert run(root, "answer-bg", machine) == (2, "Error: This job has no runner.\n")


def test_status_counts_the_run_log_and_snapshots_its_whole_lines(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    machine = Machine()
    run(root, "answer-bg", machine)
    lines = [{"type": "run"}, {"type": "call_start", "id": "q1", "num_predict": 1024},
             {"type": "call_finish", "id": "q1", "generated": 30}, {"type": "answer", "id": "q1", "status": "ok"},
             {"type": "call_start", "id": "q2", "num_predict": 1024},
             {"type": "call_finish", "id": "q2", "generated": 1024}, {"type": "answer", "id": "q2", "status": "failed"}]
    whole = "".join(json.dumps(line) + "\n" for line in lines) + "[1]\n{bad\n"
    (root / "results" / "run.jsonl").write_bytes((whole + '{"type": "ans').encode())
    machine.clock += 600

    code, output = run(root, "status", machine)

    assert code == 0
    assert json.loads(output) == {"answered": 1, "failures": 1, "total": 4, "calls": 2, "tokens": 1054,
                                  "eta_seconds": 600, "alive": True, "snapshot": str(root / "results" /
                                                                                     "run.snapshot.jsonl"),
                                  "snapshot_sha256": sha(whole.encode())}
    assert (root / "results" / "run.snapshot.jsonl").read_bytes() == whole.encode()


def test_status_before_the_runner_started(tmp_path: Path) -> None:
    code, output = run(make_job(tmp_path), "status")

    assert code == 0
    assert json.loads(output) | {"snapshot": ""} == {
        "answered": 0, "failures": 0, "total": 4, "calls": 0, "tokens": 0, "eta_seconds": None, "alive": False,
        "snapshot": "", "snapshot_sha256": sha(b"")}


def test_pack_results_archives_the_results_with_their_sha256(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    (root / "results").mkdir()
    (root / "results" / "run.jsonl").write_text("{}\n", encoding="utf-8")
    (root / "results" / "server.log").write_text("loaded the model\n", encoding="utf-8")

    code, output = run(root, "pack-results")

    report = json.loads(output)
    archive = root / "results" / "results.tar.gz"
    assert code == 0
    assert report == {"archive": str(archive), "sha256": sha(archive.read_bytes()), "files": 2,
                      "truncation_lines": 0}
    with tarfile.open(archive) as tar:
        assert sorted(tar.getnames()) == ["run.jsonl", "server.log"]
    assert (root / "results" / "results.tar.gz.sha256").read_text(encoding="utf-8") == (
        f"{report['sha256']}  results.tar.gz\n")
    # Packed again, the archive does not pack itself.
    assert json.loads(run(root, "pack-results")[1])["files"] == 2


def test_a_server_log_that_mentions_truncation_fails_after_packing(tmp_path: Path) -> None:
    root = make_job(tmp_path)
    (root / "results").mkdir()
    (root / "results" / "server.log").write_text("ok\ninput Truncated to fit\nTRUNCATING prompt\n",
                                                 encoding="utf-8")

    code, output = run(root, "pack-results")

    assert code == 1
    assert json.loads(output.splitlines()[0])["truncation_lines"] == 2
    assert "mentions truncation on 2 line(s)" in output
    assert (root / "results" / "results.tar.gz").is_file()


def test_pack_results_without_results_packs_nothing(tmp_path: Path) -> None:
    code, output = run(make_job(tmp_path), "pack-results")

    assert code == 0
    assert json.loads(output)["files"] == 0


def test_the_default_effects_run_spawn_download_and_check_a_pid(tmp_path: Path) -> None:
    assert remote_vm._run([sys.executable, "-c", "raise SystemExit(3)"], None) == 3
    assert remote_vm._run([sys.executable, "-c", "import os; raise SystemExit(int(os.environ['X']))"],
                          dict(os.environ) | {"X": "4"}) == 4
    logs = [tmp_path / "one.log", tmp_path / "two.log"]
    remote_vm._spawn([sys.executable, "-c", "print('detached')"], logs[0], None)
    remote_vm._spawn([sys.executable, "-c", "import os; print(os.environ['Y'])"], logs[1],
                     dict(os.environ) | {"Y": "y"})
    deadline = time.monotonic() + 20
    while not all(log.read_text(encoding="utf-8").strip() for log in logs) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert [log.read_text(encoding="utf-8").strip() for log in logs] == ["detached", "y"]
    source = tmp_path / "source.bin"
    source.write_bytes(b"archive")
    remote_vm._download(source.as_uri(), tmp_path / "copy.bin", 5)
    assert (tmp_path / "copy.bin").read_bytes() == b"archive"
    assert remote_vm._alive(os.getpid()) is Path("/proc").exists()


@pytest.mark.parametrize("stat, alive", [
    ("42 (python3) R 1 42 42 0 -1", True),
    ("42 (python3) S 1 42 42 0 -1", True),
    # A zombie or a dead process: the runner has ended though its pid is still listed (review, 16.11.2026).
    ("42 (python3) Z 1 42 42 0 -1", False),
    ("42 (python3) X 1 42 42 0 -1", False),
    # The name may hold spaces and parentheses: the state follows the last ")".
    ("42 (a) Z (b) S 1 42 42 0 -1", True),
    ("42 (a) S (b) Z 1 42 42 0 -1", False),
    ("42 (no end S 1", False),
    ("", False),
])
def test_a_process_is_alive_by_its_state_in_proc(tmp_path: Path, stat: str, alive: bool) -> None:
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "stat").write_text(stat, encoding="utf-8")

    assert remote_vm._alive(42, tmp_path) is alive


def test_a_missing_or_unreadable_stat_means_dead(tmp_path: Path) -> None:
    assert remote_vm._alive(42, tmp_path) is False
    # A folder where the file should be: reading it fails.
    (tmp_path / "43" / "stat").mkdir(parents=True)
    assert remote_vm._alive(43, tmp_path) is False


def test_the_tool_runs_as_a_script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["remote_vm.py", "--root", str(tmp_path), "verify"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(remote_vm.__file__)), run_name="__main__")

    assert exit_info.value.code == 2
