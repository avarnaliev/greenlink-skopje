"""The steps of a run on the cloud machine (package D1, 16.11.2026). It runs there, from the code of the job.

Everything lives under --root: `inbox/` (what remote_job.py sent: the code archive, the challenge CSVs, the
organisers' sources archive, inputs.sha256 and job.json), `code/`, `data/`, `server/`, `cache/` and `results/`.
The commands, in the order remote_job.py runs them:

  verify          the SHA256 of every input against inputs.sha256; one mismatch: exit 2
  unpack          verify, then the CSVs and the sources archive into data/, by the organisers' rules: exactly the
                  manifest's files with its sizes, no absolute path and no `..`
  install-server  download the model server's archive from its pinned https URL and check its pinned SHA256
                  (a mismatch deletes the file), then unpack it
  serve           start the server with its environment, its host on this machine only, and wait for it to answer
  model           pull the pinned model, run the model guard, load it and check it sits fully on the GPU
  index           build the indexes of the chosen set's sources only
  answer-bg       start the job's runner detached (its own session), with a pid file
  status          one JSON line: answered, failures, calls, tokens, ETA, whether the runner lives, and a snapshot
                  of the run log with its SHA256
  pack-results    the results in a tar.gz with its SHA256; the server log must not mention truncation

The output never shows question text or source file names: only counts, versions and hashes. Running a command,
starting one detached, downloading and the model server are injected, so the tests run none of them for real.

Exit codes: 0 done, 1 a step failed, 2 an input does not match its SHA256 or the job is unusable.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import TextIO

from genai_skopje.answering.config import JOB_SECTIONS
from genai_skopje.config import ConfigError, load_reader_settings
from genai_skopje.dataset import (MANIFEST_FILE, TEST_FILE, TRAIN_FILE, DataError, load_dev, load_manifest, load_test,
                                  load_train)
from genai_skopje.model.config import ModelSettings, load_model_settings
from genai_skopje.model.guard import ModelRefused, check_loaded, check_model
from genai_skopje.model.server import ModelServer, ServerError
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.sources import SOURCES_FOLDER, file_sha256
from genai_skopje.tools.config import load_tool_settings

INBOX, CODE, DATA, SERVER, CACHE, RESULTS = "inbox", "code", "data", "server", "cache", "results"
JOB_FILE = "job.json"
SUMS_FILE = "inputs.sha256"
CODE_ARCHIVE = "code.tar"
RUN_LOG = "run.jsonl"
SNAPSHOT = "run.snapshot.jsonl"
SERVER_LOG = "server.log"
SERVER_PID = "server.pid"
ANSWER_LOG = "answer.log"
ANSWER_PID = "answer.pid"
MODEL_FILE = "model.json"
RESULTS_ARCHIVE = "results.tar.gz"
# A server log line with this means a prompt was cut to fit the context: the answers are not to be trusted.
TRUNCATION_MARK = "truncat"
SETS = ("dev", "Train", "Test")
_CSVS = (MANIFEST_FILE, TRAIN_FILE, TEST_FILE)
_JOB_KEYS = ("job", "commit", "set", "question_count", "inputs", "sources_archive", "model", "server", "runner")
_SERVER_KEYS = ("archive_url", "archive_sha256", "binary", "env")


class RemoteError(Exception):
    """A step failed: exit 1."""


class InputError(Exception):
    """An input does not match its SHA256, or the job is unusable: exit 2."""


@dataclass
class Effects:
    """What touches the machine beyond the job's folders."""
    # Runs a command to its end; its exit code.
    run: Callable[[list[str], Mapping[str, str] | None], int]
    # Starts a command in its own session, its output to a log; its pid.
    spawn: Callable[[list[str], Path, Mapping[str, str] | None], int]
    download: Callable[[str, Path, float], None]
    alive: Callable[[int], bool]
    sleep: Callable[[float], None]
    now: Callable[[], float]
    server: Callable[[ModelSettings], ModelServer]


def _run(argv: list[str], env: Mapping[str, str] | None) -> int:
    return subprocess.run(argv, env=None if env is None else dict(env), check=False).returncode


def _spawn(argv: list[str], log: Path, env: Mapping[str, str] | None) -> int:
    # Its own session (setsid): the hang-up of the ssh session that started it never reaches it.
    with log.open("ab") as handle:
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                   env=None if env is None else dict(env), start_new_session=True)
    return process.pid


def _download(url: str, path: Path, timeout: float) -> None:
    with urllib.request.urlopen(url, timeout=timeout) as response, path.open("wb") as handle:
        shutil.copyfileobj(response, handle)


def _alive(pid: int, proc: Path = Path("/proc")) -> bool:
    """True while the process runs. The machine is Linux; /proc avoids a signal (on Windows, signal 0 would be a
    Ctrl+C). A zombie (Z) or dead (X) process has ended though its pid is listed (review, 16.11.2026); the state
    follows the last ")", since the name may hold spaces and parentheses. No readable stat: dead."""
    try:
        stat = (proc / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    end = stat.rfind(")")
    state = stat[end + 1:].split()[:1] if end >= 0 else []
    return bool(state) and state[0] not in ("Z", "X")


DEFAULT_EFFECTS = Effects(_run, _spawn, _download, _alive, time.sleep, time.time, ModelServer)


@dataclass(frozen=True)
class Job:
    root: Path
    spec: dict

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    @property
    def settings(self) -> ModelSettings:
        return load_model_settings(None, self.spec["model"])

    @property
    def server_env(self) -> dict[str, str]:
        return dict(self.spec["server"]["env"])

    @property
    def binary(self) -> Path:
        return self.path(SERVER, "files", *PurePosixPath(self.spec["server"]["binary"]).parts)


def load_job(root: Path) -> Job:
    path = root / INBOX / JOB_FILE
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise InputError(f"{path} cannot be read as JSON ({type(error).__name__}).") from error
    missing = [key for key in _JOB_KEYS if key not in spec] + [
        f"server.{key}" for key in _SERVER_KEYS if key not in spec.get("server", {})]
    if missing:
        raise InputError(f"{path} lacks {', '.join(missing)}.")
    if spec["set"] not in SETS:
        raise InputError(f"{path}: the set {spec['set']!r} is not one of {', '.join(SETS)}.")
    for name in spec["inputs"]:
        _plain_name(name)
    if _plain_name(spec["sources_archive"]) not in spec["inputs"]:
        raise InputError(f"{path}: the sources archive must be one of the inputs.")
    # The local tables of answering that prepare took (the owner's decision of 16.11.2026); the runner checks their
    # values with the loaders.
    settings = spec.get("settings", {})
    if not isinstance(settings, dict) or not all(name in JOB_SECTIONS and isinstance(table, dict)
                                                 for name, table in settings.items()):
        raise InputError(f"{path}: settings may hold {', '.join(JOB_SECTIONS)} only, as tables.")
    return Job(root, spec)


def _plain_name(name: object) -> str:
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name in (".", ".."):
        raise InputError(f"An input must be a plain file name, not {name!r}.")
    return name


def verify(job: Job, out: TextIO) -> None:
    sums: dict[str, str] = {}
    for line in job.path(INBOX, SUMS_FILE).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, _, name = line.strip().partition("  ")
            sums[_plain_name(name)] = digest.lower()
    block = load_reader_settings(None).hash_block_bytes
    # job.json was read before this check: it is trusted only once its own sum matches (review, 16.11.2026).
    bad = [name for name in [*job.spec["inputs"], JOB_FILE] if name not in sums]
    for name, digest in sums.items():
        path = job.path(INBOX, name)
        if not path.is_file() or file_sha256(path, block) != digest:
            bad.append(name)
    if bad:
        raise InputError(f"{len(bad)} input(s) missing or not matching {SUMS_FILE}: {', '.join(sorted(bad))}.")
    print(f"Verified {len(sums)} inputs.", file=out)


def unpack(job: Job, out: TextIO) -> None:
    verify(job, out)
    data = job.path(DATA)
    data.mkdir(parents=True, exist_ok=True)
    for name in _CSVS:
        if job.path(INBOX, name).is_file():
            shutil.copyfile(job.path(INBOX, name), data / name)
    manifest = load_manifest(data)
    expected = {source.file: source.bytes for source in manifest.values()}
    with zipfile.ZipFile(job.path(INBOX, job.spec["sources_archive"])) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        names = [_member_name(info.filename) for info in members]
        # The archive holds the manifest's paths, or the same without their sources/ folder.
        prefix = "" if all(name.startswith(f"{SOURCES_FOLDER}/") for name in names) else f"{SOURCES_FOLDER}/"
        targets = [prefix + name for name in names]
        unknown = sum(target not in expected for target in targets)
        missing = len(set(expected) - set(targets))
        wrong = sum(target in expected and info.file_size != expected[target] for info, target in zip(members, targets))
        if unknown or missing or wrong or len(set(targets)) != len(targets):
            # Counts only: the names of the Test sources never reach the output.
            raise RemoteError(f"The sources archive does not match the manifest: {unknown} unknown file(s), "
                              f"{missing} missing, {wrong} of another size, {len(targets) - len(set(targets))} "
                              f"twice.")
        for info, target in zip(members, targets):
            path = data / target
            path.parent.mkdir(parents=True, exist_ok=True)
            # zipfile reads exactly the member's size and checks its CRC (BadZipFile otherwise).
            with archive.open(info) as source, path.open("wb") as handle:
                shutil.copyfileobj(source, handle)
    print(f"Unpacked {len(targets)} sources.", file=out)


def _member_name(name: str) -> str:
    path = PurePosixPath(name)
    if "\\" in name or path.is_absolute() or ".." in path.parts or ":" in name:
        raise RemoteError("The sources archive has a path outside its folder.")
    return path.as_posix()


def install_server(job: Job, effects: Effects, out: TextIO) -> None:
    server = job.spec["server"]
    url = urllib.parse.urlsplit(server["archive_url"])
    if url.scheme != "https" or not url.path.rsplit("/", 1)[-1]:
        raise InputError("The server archive URL must be an https URL of a file.")
    folder = job.path(SERVER)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / url.path.rsplit("/", 1)[-1]
    effects.download(server["archive_url"], archive, job.settings.request_timeout_seconds)
    digest = file_sha256(archive, load_reader_settings(None).hash_block_bytes)
    if digest != server["archive_sha256"].lower():
        archive.unlink()
        raise RemoteError(f"The server archive has the SHA256 {digest}, not the pinned one; it was deleted.")
    with tarfile.open(archive, "r:*") as tar:
        # The "data" filter refuses absolute paths, `..`, links out of the folder and device files.
        tar.extractall(folder / "files", filter="data")
    binary = job.binary
    if not binary.resolve().is_relative_to((folder / "files").resolve()) or not binary.is_file():
        raise RemoteError("The server binary is not in the archive.")
    binary.chmod(binary.stat().st_mode | 0o111)
    print(f"Installed the model server, SHA256 {digest}.", file=out)


def _server_env(job: Job) -> dict[str, str]:
    """The machine's environment with the job's server settings; its host must be the endpoint, on this machine."""
    extra = job.server_env
    hosts = {key: value for key, value in extra.items() if key.upper().endswith("HOST")}
    endpoint = urllib.parse.urlsplit(job.settings.endpoint)
    # The endpoint is on this machine: load_model_settings refuses any other host.
    if not hosts or any(value not in (endpoint.netloc, job.settings.endpoint) for value in hosts.values()):
        raise InputError("The server environment must set its host to the endpoint, on this machine.")
    return dict(os.environ) | extra


def serve(job: Job, effects: Effects, out: TextIO) -> None:
    settings = job.settings
    env = _server_env(job)
    server = effects.server(settings)
    pid_file = job.path(RESULTS, SERVER_PID)
    if not (pid_file.is_file() and effects.alive(int(pid_file.read_text(encoding="utf-8")))):
        job.path(RESULTS).mkdir(parents=True, exist_ok=True)
        pid = effects.spawn([str(job.binary), "serve"], job.path(RESULTS, SERVER_LOG), env)
        pid_file.write_text(str(pid), encoding="utf-8")
    deadline = effects.now() + settings.request_timeout_seconds
    while True:
        try:
            print(f"The model server answers, version {server.version()}.", file=out)
            return
        except ServerError as error:
            if effects.now() >= deadline:
                raise RemoteError(f"The model server did not answer in {settings.request_timeout_seconds} s: "
                                  f"{error}") from error
            effects.sleep(settings.retry_wait_seconds)


def model(job: Job, effects: Effects, out: TextIO) -> None:
    settings = job.settings
    if effects.run([str(job.binary), "pull", settings.name], _server_env(job)) != 0:
        raise RemoteError("Pulling the model failed.")
    server = effects.server(settings)
    identity = check_model(server)
    server.load()
    check_loaded(server)
    job.path(RESULTS).mkdir(parents=True, exist_ok=True)
    job.path(RESULTS, MODEL_FILE).write_text(json.dumps(asdict(identity), indent=1) + "\n", encoding="utf-8",
                                             newline="\n")
    print(f"Model ready: {identity.parameters} parameters, {identity.quantization}, server "
          f"{identity.runtime_version}, digest {identity.digest}.", file=out)


def _questions(job: Job, manifest: dict) -> list:
    data = job.path(DATA)
    if job.spec["set"] == "Test":
        return load_test(data, manifest)
    examples = (load_train(data, manifest) if job.spec["set"] == "Train"
                else load_dev(job.path(CODE, *PurePosixPath(job.spec["dev_file"]).parts), manifest))
    return [example.question for example in examples]


def index(job: Job, out: TextIO) -> None:
    data = job.path(DATA)
    manifest = load_manifest(data)
    wanted = sorted({source_id for question in _questions(job, manifest) for source_id in question.source_ids})
    problems: Counter = Counter()
    with IndexStore(data, load_reader_settings(None), load_retrieval_settings(None), job.path(CACHE),
                    load_tool_settings(None)) as store:
        for source_id in wanted:
            found = store.get(manifest[source_id])
            if isinstance(found, SourceProblem):
                problems[found.kind] += 1
    listed = ", ".join(f"{kind} {count}" for kind, count in sorted(problems.items())) or "none"
    print(f"Indexed {len(wanted) - sum(problems.values())} of {len(wanted)} sources of the {job.spec['set']} set; "
          f"problems: {listed}.", file=out)


def answer_bg(job: Job, effects: Effects, out: TextIO) -> None:
    runner = job.spec["runner"]
    if not runner:
        raise InputError("This job has no runner.")
    pid_file = job.path(RESULTS, ANSWER_PID)
    if pid_file.is_file() and effects.alive(json.loads(pid_file.read_text(encoding="utf-8"))["pid"]):
        raise RemoteError("The runner is already running.")
    job.path(RESULTS).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ) | {"PYTHONPATH": str(job.path(CODE, "src"))}
    argv = [sys.executable, "-m", runner, "--root", str(job.root), "--job", str(job.path(INBOX, JOB_FILE)),
            "--out", str(job.path(RESULTS, RUN_LOG))]
    pid = effects.spawn(argv, job.path(RESULTS, ANSWER_LOG), env)
    pid_file.write_text(json.dumps({"pid": pid, "started": effects.now()}), encoding="utf-8")
    print(f"The runner started, pid {pid}.", file=out)


def status(job: Job, effects: Effects, out: TextIO) -> None:
    log, snapshot = job.path(RESULTS, RUN_LOG), job.path(RESULTS, SNAPSHOT)
    data = log.read_bytes() if log.is_file() else b""
    # Whole lines only: the runner may be writing the last one.
    complete = data[:data.rfind(b"\n") + 1]
    job.path(RESULTS).mkdir(parents=True, exist_ok=True)
    snapshot.write_bytes(complete)
    answered = failures = calls = tokens = 0
    for line in complete.decode("utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = entry.get("type") if isinstance(entry, dict) else None
        if kind == "answer":
            answered += entry.get("status") == "ok"
            failures += entry.get("status") != "ok"
        calls += kind == "call_start"
        tokens += entry.get("generated", 0) if kind == "call_finish" else 0
    pid_file = job.path(RESULTS, ANSWER_PID)
    started = json.loads(pid_file.read_text(encoding="utf-8")) if pid_file.is_file() else None
    done, total = answered + failures, job.spec["question_count"]
    eta = None
    if started and done:
        eta = round((effects.now() - started["started"]) / done * (total - done))
    print(json.dumps({"answered": answered, "failures": failures, "total": total, "calls": calls, "tokens": tokens,
                      "eta_seconds": eta,
                      "alive": bool(started) and effects.alive(started["pid"]), "snapshot": str(snapshot),
                      "snapshot_sha256": hashlib.sha256(complete).hexdigest()}), file=out)


def pack_results(job: Job, out: TextIO) -> None:
    results = job.path(RESULTS)
    results.mkdir(parents=True, exist_ok=True)
    archive = results / RESULTS_ARCHIVE
    files = sorted(path for path in results.iterdir() if path.is_file() and not path.name.startswith(RESULTS_ARCHIVE))
    with tarfile.open(archive, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=path.name)
    digest = file_sha256(archive, load_reader_settings(None).hash_block_bytes)
    (results / f"{RESULTS_ARCHIVE}.sha256").write_text(f"{digest}  {RESULTS_ARCHIVE}\n", encoding="utf-8",
                                                        newline="\n")
    server_log = results / SERVER_LOG
    cut = 0
    if server_log.is_file():
        with server_log.open(encoding="utf-8", errors="replace") as handle:
            cut = sum(TRUNCATION_MARK in line.lower() for line in handle)
    print(json.dumps({"archive": str(archive), "sha256": digest, "files": len(files), "truncation_lines": cut}),
          file=out)
    if cut:
        raise RemoteError(f"The server log mentions truncation on {cut} line(s): a prompt did not fit the context.")


COMMANDS = ("verify", "unpack", "install-server", "serve", "model", "index", "answer-bg", "status", "pack-results")


def main(argv: list[str], out: TextIO, effects: Effects = DEFAULT_EFFECTS) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/remote_vm.py")
    parser.add_argument("--root", required=True, help="the job's folder on this machine")
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(argv)
    try:
        job = load_job(Path(args.root))
        steps: dict[str, Callable[[], None]] = {
            "verify": lambda: verify(job, out), "unpack": lambda: unpack(job, out),
            "install-server": lambda: install_server(job, effects, out), "serve": lambda: serve(job, effects, out),
            "model": lambda: model(job, effects, out), "index": lambda: index(job, out),
            "answer-bg": lambda: answer_bg(job, effects, out), "status": lambda: status(job, effects, out),
            "pack-results": lambda: pack_results(job, out)}
        steps[args.command]()
    except (InputError, ConfigError) as error:
        print(f"Error: {error}", file=out)
        return 2
    except (RemoteError, ModelRefused, ServerError, DataError, OSError, zipfile.BadZipFile,
            tarfile.TarError) as error:
        print(f"Failed: {error}", file=out)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], sys.stdout))
