"""The local driver of a run on a cloud machine (package D1, 16.11.2026).

  prepare  a job folder runs/<job>/ from the committed code: `git archive HEAD` (refused with uncommitted changes),
           the challenge CSVs of the set, job.json (paths, pins and the local tables [answering], [packing],
           [retrieval] and [readers], checked here; never a secret, [paths], [remote] or a local path) and
           inputs.sha256 over every input and job.json (the organisers' sources archive is hashed in the data folder
           and sent from there).
  run      start only when the balance covers the minimum plus the run's unit limit; create a session with the
           first GPU of the order that is available; send inputs.sha256, job.json and each input through ssh stdin
           (or, when that does not arrive intact, in chunks with upload, once more on failure) and check its SHA256
           on the machine; run remote_vm.py's steps; poll every poll_minutes (status, balance, the run log,
           verified); stop when the runner is done, at the deadline, when the balance falls under the minimum, the
           limit is spent or the balance cannot be read max_failed_usage_reads times in a row (checked before every
           step too); fetch the results, verified. A run succeeds only when every question is done and the run log
           checks clean. Always: stop the session, then the session list must be empty.

Every call of the run has a timeout: the time left until the deadline (`--hours`); the polls, packing, the downloads
of the results and the stop get the time left until the hard deadline (the deadline plus cleanup_minutes).

Before the session exists, `run` starts the guard (remote_guard.py) out of its own process tree through a go-between
(detach.py), with no window, and registers a one-time backstop task in the scheduler at the hard deadline that runs
`remote_guard.py --final-stop`. The guard stops the session when the main tool is gone, hangs past the hard deadline
or the balance falls under the minimum; the main tool stops it when the guard is gone. At the normal end the main tool
writes the done marker and deletes the task. Without a stored password the task runs only while the user is logged on
(rounds 3 and 4 of review, 16.11.2026).

Every CLI call is an argument list, never a shell line: Git Bash would rewrite the machine's absolute paths. The
settings live under [remote] in config.local.toml (outside git), with the model pins under [model]; nothing names
the cloud, the CLI or the model here.

Exit codes: 0 done; 1 a step failed, the run stopped early, or a session is still running; 2 nothing was started
(a configuration, data or limit error, or a balance that does not cover the run).
"""

import argparse
import atexit
import json
import math
import os
import posixpath
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree
from typing import TextIO

from genai_skopje.answering.config import config_text, load_run_settings, local_sections
from genai_skopje.config import (DEFAULT_CONFIG_FILE, ConfigError, _read_config, _table, load_reader_settings,
                                 resolve_data_dir)
from genai_skopje.budget import check_run_log
from genai_skopje.dataset import (MANIFEST_FILE, TEST_FILE, TRAIN_FILE, DataError, load_dev, load_manifest, load_test,
                                  load_train)
from genai_skopje.model.config import load_model_settings
from genai_skopje.sources import file_sha256

from detach import CREATE_NO_WINDOW

REPO = Path(__file__).resolve().parents[2]
RUNS = "runs"
JOB_FILE = "job.json"
SUMS_FILE = "inputs.sha256"
CODE_ARCHIVE = "code.tar"
# The runtime dependencies, pinned with their hashes, installed on the machine from the unpacked code (#670,
# 19.11.2026).
REQUIREMENTS_FILE = "requirements.txt"
# The last lines of pip's output and errors shown when the install fails.
PIP_ERROR_LINES = 10
RESULTS = "results"
REMOTE_PYTHON = "python3"
SETS = ("dev", "Train", "Test")
_REMOTE = "remote"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_BALANCE = re.compile(r"balance:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
# Shell scripts run on the machine with their arguments as positional parameters: never a path inside a script.
RECEIVE = 'mkdir -p "$(dirname "$1")" && cat > "$1"'
JOIN = 'out="$1"; shift; cat "$@" > "$out" && rm -f "$@"'
UNPACK_CODE = 'mkdir -p "$2" && tar -xf "$1" -C "$2"'
# Killing a call: the signal outside Windows, and how long the kill and the wait after it may take. A call is waited
# for in slices, so that Ctrl+C arrives between them (Windows cannot interrupt a wait, round 3 of review).
KILL_SIGNAL = getattr(signal, "SIGKILL", 9)
KILL_SECONDS = 10
WAIT_SLICE_SECONDS = 0.2
# The scratch folder of a call is removed with a few short retries: a killed grandchild may hold a file for a
# moment on Windows. A folder still held is removed by a later call or at exit.
REMOVE_ATTEMPTS = 5
REMOVE_PAUSE_SECONDS = 0.1
_LEFT_OVER: list[Path] = []
# The guard (remote_guard.py) and its files in the job folder.
GUARD_SCRIPT = Path(__file__).with_name("remote_guard.py")
GUARD_LOG, READY_FILE, DONE_FILE, LOCK_FILE = "guard.log", "guard.ready", "guard.done", "guard.lock"
# The guard must be ready within this many of its polls; the wait checks every GUARD_READY_SLICE_SECONDS.
GUARD_READY_POLLS = 4
GUARD_READY_SLICE_SECONDS = 0.1
# The go-between that starts the guard out of this process's tree, its input file, and how long it may take.
DETACH_SCRIPT = Path(__file__).with_name("detach.py")
LAUNCH_FILE = "guard.launch.json"
LAUNCH_SECONDS = 60
# The backstop task: its files in the job folder, the scheduler's XML namespace and its time format.
TASK_FILE, TASK_XML = "guard.task.json", "guard.task.xml"
TASK_NAMESPACE = "http://schemas.microsoft.com/windows/2004/02/mit/task"
TASK_TIME = "%Y-%m-%dT%H:%M:%S"
# Minutes of the backstop task's time limit beyond the final stop's own bound.
TASK_MARGIN_MINUTES = 1
# Windows: the right to read a process's exit code and times, and the exit code of a process still running.
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
STILL_ACTIVE = 259
TH32CS_SNAPPROCESS = 0x2
# The CLI's ssh fails with this exit code and one of these texts on its standard error when the machine's SSH
# connections are all in use: the connection of the call before may not be released yet (seen on 17.11.2026). Only
# then is an ssh call made again.
SSH_BUSY_EXIT = 255
SSH_BUSY_TEXTS = ("SSH session limit reached (HTTP 429)", "Already-active SSH session (HTTP 429)")


class JobError(Exception):
    """A step of the run failed: exit 1."""


@dataclass(frozen=True)
class RemoteSettings:
    """[remote] of config.local.toml; every key is required, except those of _REMOTE_DEFAULTS."""
    cli: str
    ssh_key: str
    gpu_order: tuple[str, ...]
    poll_minutes: float
    min_balance_units: float
    server_archive_url: str
    server_archive_sha256: str
    server_binary: str
    server_env: dict
    remote_root: str
    sources_archive: str
    upload_chunk_mb: int
    max_failed_usage_reads: int
    guard_poll_seconds: float
    cleanup_minutes: float
    guard_stop_retry_minutes: float
    scheduler: str
    task_prefix: str
    task_restart_count: int
    task_restart_minutes: int
    task_expire_hours: float
    ssh_busy_attempts: int
    ssh_busy_wait_seconds: int


# Optional [remote] keys: after this many balance reads in a row that fail, the run stops (review, 16.11.2026); the
# guard decides every guard_poll_seconds and the hard deadline is --hours plus cleanup_minutes (round 3 of review).
# The guard retries a stop for guard_stop_retry_minutes; the backstop task of the scheduler command is named
# task_prefix + the job, restarts task_restart_count times task_restart_minutes apart when it fails, and deletes
# itself task_expire_hours after its time (round 4 of review, 16.11.2026). An ssh call that finds the machine's SSH
# connections all in use is made ssh_busy_attempts times in all, ssh_busy_wait_seconds apart (17.11.2026).
_REMOTE_DEFAULTS = {"max_failed_usage_reads": 3, "guard_poll_seconds": 15, "cleanup_minutes": 15,
                    "guard_stop_retry_minutes": 60, "scheduler": "schtasks", "task_prefix": "genai-stop-",
                    "task_restart_count": 3, "task_restart_minutes": 5, "task_expire_hours": 24,
                    "ssh_busy_attempts": 6, "ssh_busy_wait_seconds": 5}
_TASK_PREFIX = re.compile(r"[A-Za-z0-9_-]+")


def load_remote_settings(config_file: Path) -> RemoteSettings:
    if not config_file.is_file():
        raise ConfigError(f"{config_file} has no [{_REMOTE}] table.")
    table = _table(_read_config(config_file), _REMOTE, config_file)
    names = [item.name for item in fields(RemoteSettings)]
    unknown = sorted(set(table) - set(names))
    if unknown:
        raise ConfigError(f"{config_file}: unknown remote setting(s) {', '.join(unknown)} in [{_REMOTE}].")
    missing = [name for name in names if name not in table and name not in _REMOTE_DEFAULTS]
    if missing:
        raise ConfigError(f"{config_file}: [{_REMOTE}] lacks {', '.join(missing)}.")
    values = _REMOTE_DEFAULTS | table
    return RemoteSettings(**{name: _remote_value(name, values[name]) for name in names})


def _remote_value(name: str, value: object) -> object:
    where = f"[{_REMOTE}] {name}"
    if name == "gpu_order":
        if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
            raise ConfigError(f"{where} must be a non-empty list of names, not {value!r}.")
        return tuple(value)
    if name in ("poll_minutes", "min_balance_units"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where} must be a number, not {value!r}.")
        if name == "poll_minutes" and value <= 0:
            raise ConfigError(f"{where} must be above 0, not {value}.")
        if value < 0:
            raise ConfigError(f"{where} must be 0 or more, not {value}.")
        return float(value)
    if name in ("guard_poll_seconds", "cleanup_minutes", "guard_stop_retry_minutes", "task_expire_hours"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ConfigError(f"{where} must be a number above 0, not {value!r}.")
        return float(value)
    if name in ("upload_chunk_mb", "max_failed_usage_reads", "task_restart_count", "task_restart_minutes",
                "ssh_busy_attempts", "ssh_busy_wait_seconds"):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigError(f"{where} must be a whole number above 0, not {value!r}.")
        return value
    if name == "server_env":
        if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
            raise ConfigError(f"{where} must be a table of text values, not {value!r}.")
        return dict(value)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{where} must be non-empty text, not {value!r}.")
    if name == "server_archive_url" and not value.startswith("https://"):
        raise ConfigError(f"{where} must be an https URL, not {value!r}.")
    if name == "server_archive_sha256" and not _SHA256.fullmatch(value.lower()):
        raise ConfigError(f"{where} must be 64 hexadecimal digits.")
    if name == "remote_root" and (not value.startswith("/") or ".." in value.split("/")):
        raise ConfigError(f"{where} must be an absolute path without `..`, not {value!r}.")
    if name == "sources_archive" and ("/" in value or "\\" in value):
        raise ConfigError(f"{where} must be a file name in the data folder, not {value!r}.")
    if name == "task_prefix" and not _TASK_PREFIX.fullmatch(value):
        raise ConfigError(f"{where} must be letters, digits, - or _, not {value!r}.")
    return value


@dataclass
class Effects:
    """What reaches beyond this process: commands (with an optional file on stdin and a timeout), time."""
    run: Callable[[list[str], Path | None, float | None], tuple[int, str]]
    sleep: Callable[[float], None]
    now: Callable[[], float]
    # Starts the guard detached, its output to a log; a handle with poll() and kill().
    start: Callable[[list[str], Path], subprocess.Popen] = None  # type: ignore[assignment] - set below

    def __post_init__(self) -> None:
        if self.start is None:
            self.start = _spawn_detached


def _group(windows: bool) -> dict:
    """Outside Windows a child leads its own session, so killpg reaches its whole tree. On Windows it gets no console
    window (round 4 of review); taskkill /T follows the parent pids, and Ctrl+C reaches this process, which kills the
    child's tree (round 3 of review)."""
    return {"creationflags": CREATE_NO_WINDOW} if windows else {"start_new_session": True}


class Detached:
    """A process started through the go-between: not a child of this one, so known by its pid and creation time.
    Its exit code cannot be read: poll() says 1 once it has ended."""

    def __init__(self, pid: int, windows: bool = os.name == "nt") -> None:
        self.pid, self.windows = pid, windows
        self.start = process_start(pid)

    def poll(self) -> int | None:
        return None if process_alive(self.pid, self.start) else 1

    def kill(self) -> None:
        _kill_tree(self.pid, self.windows)


def _spawn_detached(argv: list[str], log: Path) -> Detached:
    """Start `argv` out of this process's tree through the go-between (detach.py), its output to `log`, with this
    repository's code on its path (round 4 of review, 16.11.2026)."""
    spec = log.with_name(LAUNCH_FILE)
    spec.write_text(json.dumps({"argv": argv, "log": str(log), "pythonpath": str(REPO / "src")}), encoding="utf-8")
    try:
        code, output = _run([sys.executable, str(DETACH_SCRIPT), str(spec)], None, LAUNCH_SECONDS)
    except subprocess.TimeoutExpired as error:
        raise JobError(f"The guard could not be launched in {LAUNCH_SECONDS} s.") from error
    if code != 0 or not output.strip().isdigit():
        raise JobError(f"The guard could not be launched (exit {code}).")
    return Detached(int(output.strip()))


def _wait(process: subprocess.Popen, timeout: float | None) -> int:
    """Wait for `process` in slices of at most WAIT_SLICE_SECONDS, so KeyboardInterrupt arrives between them;
    subprocess.TimeoutExpired past `timeout`. A poll and a sleep, not Popen.wait: on Windows Popen.wait holds a
    Ctrl+C back until the child ends, even with a timeout of 1 s (measured, 16.11.2026)."""
    end = None if timeout is None else time.monotonic() + timeout
    while (code := process.poll()) is None:
        left = None if end is None else end - time.monotonic()
        if left is not None and left <= 0:
            raise subprocess.TimeoutExpired(process.args, timeout)
        time.sleep(WAIT_SLICE_SECONDS if left is None else min(WAIT_SLICE_SECONDS, left))
    return code


def _remove(folder: Path) -> None:
    for _ in range(REMOVE_ATTEMPTS):
        try:
            shutil.rmtree(folder)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(REMOVE_PAUSE_SECONDS)
    _LEFT_OVER.append(folder)


def sweep_scratch() -> None:
    """Remove the scratch folders that a grandchild still held when their call ended."""
    for folder in list(_LEFT_OVER):
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            _LEFT_OVER.remove(folder)


atexit.register(sweep_scratch)


def _windows_process(pid: int) -> tuple[bool, int] | None:
    """(still running, creation time) of a Windows process, or None when it cannot be opened."""
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        # A failed call leaves the zeros: not running, no creation time; both mean dead.
        code = wintypes.DWORD()
        kernel.GetExitCodeProcess(handle, ctypes.byref(code))
        times = [wintypes.FILETIME() for _ in range(4)]
        kernel.GetProcessTimes(handle, *(ctypes.byref(item) for item in times))
        return code.value == STILL_ACTIVE, (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
    finally:
        kernel.CloseHandle(handle)


def _posix_start(pid: int, proc: Path) -> int | None:
    """starttime (field 22) of /proc/<pid>/stat, read after the last ")" since the name may hold any character."""
    try:
        stat = (proc / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
        return int(stat[stat.rfind(")") + 1:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _windows_parents() -> list[tuple[int, int]]:
    """(pid, parent pid) of every process, from a Toolhelp snapshot."""
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_wchar * 260)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    entry = Entry()
    entry.dwSize = ctypes.sizeof(Entry)
    pairs: list[tuple[int, int]] = []
    try:
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            pairs.append((entry.th32ProcessID, entry.th32ParentProcessID))
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
    finally:
        kernel.CloseHandle(snapshot)
    return pairs


def _posix_parents(proc: Path) -> list[tuple[int, int]]:
    pairs = []
    for folder in proc.iterdir() if proc.is_dir() else []:
        try:
            stat = (folder / "stat").read_text(encoding="utf-8", errors="replace")
            pairs.append((int(folder.name), int(stat[stat.rfind(")") + 1:].split()[1])))
        except (OSError, ValueError, IndexError):
            continue
    return pairs


def children(pid: int, started: int | None, windows: bool = os.name == "nt", proc: Path = Path("/proc")) -> list[int]:
    """The processes `pid` started: their parent is `pid` and they were created after `started`, so a process whose
    parent pid belonged to an earlier owner of the same number is left alone (round 4 of review, 16.11.2026)."""
    pairs = _windows_parents() if windows else _posix_parents(proc)
    found = []
    for child, parent in sorted(pairs):
        if parent != pid or child == pid:
            continue
        created = process_start(child, windows, proc)
        if started is None or (created is not None and created >= started):
            found.append(child)
    return found


def process_start(pid: int, windows: bool = os.name == "nt", proc: Path = Path("/proc")) -> int | None:
    """When a process was created, in the system's own units; None when that cannot be read. Recorded at start,
    it tells a reused pid from the process it belonged to."""
    if windows:
        found = _windows_process(pid)
        return None if found is None else found[1]
    return _posix_start(pid, proc)


def process_alive(pid: int, started: int | None, windows: bool = os.name == "nt", proc: Path = Path("/proc")
                  ) -> bool:
    """Whether the process `pid` created at `started` still runs. On Windows by its exit code and creation time;
    never with os.kill(pid, 0), which would end it there. Elsewhere by signal 0 and the start time in /proc when
    there is one."""
    if windows:
        found = _windows_process(pid)
        return found is not None and found[0] and found[1] == started
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    current = _posix_start(pid, proc)
    return started is None or current is None or current == started


def _kill_argv(pid: int) -> list[str]:
    return ["taskkill", "/T", "/F", "/PID", str(pid)]


def _kill_tree(pid: int, windows: bool) -> str | None:
    """Kill a process and everything it started; why that failed, or None. The kill command is bounded too. On
    Windows a kill command that ran and failed is no failure when the process ends anyway: under load taskkill /T
    fails for a process of the tree that went with its parent (a venv's python.exe ends with its child), though the
    whole tree is gone (measured, 17.11.2026)."""
    if not windows:
        try:
            os.killpg(pid, KILL_SIGNAL)
        except OSError as error:
            return f"killpg failed ({type(error).__name__})"
        return None
    try:
        done = subprocess.run(_kill_argv(pid), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=KILL_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        return f"the kill command did not finish in {KILL_SECONDS} s"
    except OSError as error:
        return f"the kill command could not start ({type(error).__name__})"
    if done.returncode == 0 or _ends(pid):
        return None
    return f"the kill command ended with exit {done.returncode}"


def _ends(pid: int) -> bool:
    """Whether the Windows process `pid` has ended or ends within KILL_SECONDS: a killed process may take a moment to
    go. One that cannot be opened has ended, as process_alive reads it."""
    end = time.monotonic() + KILL_SECONDS
    while (found := _windows_process(pid)) is not None and found[0]:
        if time.monotonic() >= end:
            return False
        time.sleep(WAIT_SLICE_SECONDS)
    return True


class Output(str):
    """The standard output of a call, with its standard error in `errors`: the CLI says only there why an ssh call
    failed (17.11.2026)."""
    errors: str

    def __new__(cls, text: str, errors: str = "") -> "Output":
        made = super().__new__(cls, text)
        made.errors = errors
        return made


def _run(argv: list[str], stdin: Path | None, timeout: float | None = None, windows: bool = os.name == "nt"
         ) -> tuple[int, str]:
    """Run `argv` (a list: no shell), with `stdin` fed from a file; its exit code and standard output (an Output,
    with the standard error alongside). Its errors go to the console too, so the operator sees them. Past `timeout`
    seconds its whole process tree is killed and subprocess.TimeoutExpired raised (with a note when the kill
    failed); on Ctrl+C or any other exception too, the tree is killed and the exception goes on.

    Output goes to files in a scratch folder, not to pipes: a grandchild that inherited a pipe (the cloud CLI starts
    ssh so) would keep the read waiting after the child was killed, past any timeout (review, 16.11.2026)."""
    sweep_scratch()
    scratch = Path(tempfile.mkdtemp(prefix="remote-job-"))
    try:
        out_path, err_path = scratch / "stdout", scratch / "stderr"
        with (stdin.open("rb") if stdin is not None else open(os.devnull, "rb")) as feed, \
                out_path.open("wb") as out_file, err_path.open("wb") as err_file:
            process = subprocess.Popen(argv, stdin=feed, stdout=out_file, stderr=err_file, **_group(windows))
            try:
                code = _wait(process, timeout)
            except BaseException as error:
                # A child that has already ended has no tree to kill by its pid: no note of a failed kill then
                # (round 4 of review).
                problem = None if process.poll() is not None else _kill_tree(process.pid, windows)
                if problem:
                    error.add_note(f"the process tree could not be killed ({problem})")
                    process.kill()
                process.wait(KILL_SECONDS)
                raise
        errors = err_path.read_text(encoding="utf-8", errors="replace")
        if errors:
            sys.stderr.write(errors)
        return code, Output(out_path.read_text(encoding="utf-8", errors="replace"), errors)
    finally:
        _remove(scratch)


DEFAULT_EFFECTS = Effects(_run, time.sleep, time.time)


def _sha(path: Path) -> str:
    return file_sha256(path, load_reader_settings(None).hash_block_bytes)


def _git(effects: Effects, repo: Path, *args: str) -> str:
    # Local and short: git gets no deadline.
    code, output = effects.run(["git", "-C", str(repo), *args], None, None)
    if code != 0:
        raise JobError(f"git {args[0]} failed (exit {code}).")
    return output


def prepare(args: argparse.Namespace, environ: Mapping[str, str], config_file: Path, effects: Effects, repo: Path,
            out: TextIO) -> None:
    remote = load_remote_settings(config_file)
    load_model_settings(config_file)
    # The local tables of answering go with the job, checked here as the machine reads them (the owner's decision
    # of 16.11.2026); [paths], [remote] and any other table never do.
    run_settings = load_run_settings(config_file)
    # The machine refuses a Test job with the agent's trace on (#680); here it costs no unit (review round 1,
    # 20.11.2026).
    if run_settings.answering.trace and args.set == "Test":
        raise ConfigError("[answering] trace is for Train and dev jobs; a Test job with it on is refused.")
    settings = local_sections(config_file)
    config_text(settings)
    pins = _table(_read_config(config_file), "model", config_file)
    for pin in ("name", "digest", "runtime_version"):
        if not str(pins.get(pin, "")).strip():
            raise ConfigError(f"[model] {pin} is not pinned in {config_file}.")
    if args.set == "dev" and not args.dev_file:
        raise ConfigError("The dev set needs --dev-file, a CSV of the repository.")
    data_dir = resolve_data_dir(environ, config_file)
    archive = data_dir / remote.sources_archive
    if not archive.is_file():
        raise DataError(f"The sources archive {remote.sources_archive} is not in the data folder.")
    if _git(effects, repo, "status", "--porcelain", "--untracked-files=no").strip():
        raise JobError("The repository has uncommitted changes: a job runs committed code only.")
    commit = _git(effects, repo, "rev-parse", "HEAD").strip()
    manifest = load_manifest(data_dir)
    questions = (load_test(data_dir, manifest) if args.set == "Test" else
                 load_train(data_dir, manifest) if args.set == "Train" else load_dev(repo / args.dev_file, manifest))
    job_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime(effects.now()))
    folder = repo / RUNS / job_id
    folder.mkdir(parents=True)
    _git(effects, repo, "archive", "--format=tar", "-o", str(folder / CODE_ARCHIVE), "HEAD")
    csvs = [MANIFEST_FILE, TRAIN_FILE] + ([TEST_FILE] if args.set == "Test" else [])
    for name in csvs:
        shutil.copyfile(data_dir / name, folder / name)
    inputs = [CODE_ARCHIVE, *csvs, remote.sources_archive]
    job = {"job": job_id, "commit": commit, "set": args.set, "question_count": len(questions),
           "runner": args.runner, "inputs": inputs, "sources_archive": remote.sources_archive,
           "model": pins,
           "server": {"archive_url": remote.server_archive_url, "archive_sha256": remote.server_archive_sha256,
                      "binary": remote.server_binary, "env": remote.server_env},
           "settings": settings}
    if args.set == "dev":
        job["dev_file"] = Path(args.dev_file).as_posix()
    (folder / JOB_FILE).write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8", newline="\n")
    # job.json is summed too: the machine trusts it only by this file, which the run checks on arrival (review,
    # 16.11.2026).
    sums = ([f"{_sha(folder / name)}  {name}" for name in inputs[:-1]] + [f"{_sha(archive)}  {inputs[-1]}"]
            + [f"{_sha(folder / JOB_FILE)}  {JOB_FILE}"])
    (folder / SUMS_FILE).write_text("\n".join(sums) + "\n", encoding="utf-8", newline="\n")
    print(folder, file=out)


class Machine:
    """One session on the cloud, through the CLI. Before the deadlines are set every call gets one poll interval;
    after, each call gets the time left until the deadline, and the final calls (status, packing, downloads, stop)
    the time left until the hard deadline: the deadline plus cleanup_minutes, when the guard stops the session
    (round 3 of review, 16.11.2026)."""

    def __init__(self, remote: RemoteSettings, session: str, effects: Effects, out: TextIO) -> None:
        self.remote, self.session, self.effects, self.out = remote, session, effects, out
        self.root = remote.remote_root
        self.deadline: float | None = None
        self.hard_deadline: float | None = None
        self.start_balance = 0.0
        self.max_units = 0.0
        self.failed_reads = 0
        # The guard, from its ready file: watched before every step and poll (round 4 of review).
        self.guard_pid: int | None = None
        self.guard_start: int | None = None

    def check_guard(self) -> None:
        """JobError once the guard is gone: the run must not go on unguarded; its session is stopped by `run`."""
        if self.guard_pid is not None and not process_alive(self.guard_pid, self.guard_start):
            raise JobError("The guard is gone: the run stops and stops its session itself.")

    def time_left(self, final: bool) -> float | None:
        """Seconds until a call's deadline (the hard one for a final call); None before the deadlines are set."""
        if self.deadline is None or self.hard_deadline is None:
            return None
        return (self.hard_deadline if final else self.deadline) - self.effects.now()

    def cli(self, *args: str, stdin: Path | None = None, final: bool = False) -> tuple[int, str]:
        timeout = self.time_left(final)
        if timeout is None:
            timeout = self.remote.poll_minutes * 60
        elif timeout <= 0:
            raise JobError(f"The {'hard ' if final else ''}deadline is reached.")
        try:
            return self.effects.run([self.remote.cli, *args], stdin, timeout)
        except subprocess.TimeoutExpired as error:
            # The ssh call is named by its step or target, any other by its command.
            name = args[-1] if args[0] == "ssh" else args[0]
            notes = "".join(f"; {note}" for note in getattr(error, "__notes__", []))
            raise JobError(f"{name} did not finish before the deadline ({timeout:.0f} s){notes}.") from error

    def ssh(self, *cmd: str, stdin: Path | None = None, final: bool = False) -> tuple[int, str]:
        """An ssh call. While the machine's SSH connections are all in use it is made again, ssh_busy_wait_seconds
        apart (a fixed wait) and ssh_busy_attempts times in all, but never waits into the call's deadline
        (17.11.2026); any other result is returned at once."""
        attempts, wait = self.remote.ssh_busy_attempts, self.remote.ssh_busy_wait_seconds
        argv = ("ssh", "-s", self.session, "-i", self.remote.ssh_key, "--", *cmd)
        code, output = self.cli(*argv, stdin=stdin, final=final)
        for attempt in range(2, attempts + 1):
            if not ssh_busy(code, output):
                break
            left = self.time_left(final)
            if left is not None and left <= wait:
                print("The cloud runtime's SSH connection is still busy; the deadline leaves no time to try again.",
                      file=self.out)
                break
            print(f"The cloud runtime's SSH connection is still busy; trying again in {wait} s ({attempt} of "
                  f"{attempts}).", file=self.out)
            self.effects.sleep(wait)
            code, output = self.cli(*argv, stdin=stdin, final=final)
        return code, output

    def balance(self) -> float | None:
        return parse_balance(*self.cli("usage"))

    def units_problem(self) -> str | None:
        """Why the run must stop now by its units, or None: the balance under the minimum, the run's limit spent,
        or too many failed reads of the balance in a row (each failed read is a warning)."""
        balance = self.balance()
        limit = self.remote.max_failed_usage_reads
        if balance is None:
            self.failed_reads += 1
            print(f"Warning: the balance cannot be read ({self.failed_reads} of {limit} in a row).", file=self.out)
            return f"The balance could not be read {limit} times in a row" if self.failed_reads >= limit else None
        self.failed_reads = 0
        if balance < self.remote.min_balance_units:
            return f"The balance fell to {balance:.2f} units, under {self.remote.min_balance_units:g}"
        if self.start_balance - balance >= self.max_units:
            return f"{self.start_balance - balance:.2f} units spent, the limit is {self.max_units:g}"
        return None

    def check_units(self) -> None:
        self.check_guard()
        problem = self.units_problem()
        if problem:
            raise JobError(f"{problem}: the run stops.")

    def create(self) -> None:
        for gpu in self.remote.gpu_order:
            if self.cli("new", "-s", self.session, "--gpu", gpu)[0] == 0:
                print(f"Session {self.session} on {gpu}.", file=self.out)
                return
        raise JobError(f"No GPU of {', '.join(self.remote.gpu_order)} could be had.")

    def remote_sha(self, path: str) -> str | None:
        code, output = self.ssh("sha256sum", path)
        return output.split()[0] if code == 0 and output.split() else None

    def send(self, name: str, local: Path, digest: str, chunks: Path) -> None:
        """Send one file and check its SHA256 on the machine: ssh stdin, else chunks with upload (whose exit code
        can be 0 after an error), once more on failure; then stop."""
        target = posixpath.join(self.root, "inbox", name)
        if self.ssh("sh", "-c", RECEIVE, "sh", target, stdin=local)[0] == 0 and self.remote_sha(target) == digest:
            print(f"Sent {name}.", file=self.out)
            return
        for _ in range(2):
            if self._send_chunks(local, target, chunks) and self.remote_sha(target) == digest:
                print(f"Sent {name} in chunks.", file=self.out)
                return
        raise JobError(f"{name} did not arrive intact (SHA256 on the machine).")

    def _send_chunks(self, local: Path, target: str, chunks: Path) -> bool:
        size = self.remote.upload_chunk_mb * 1024 * 1024
        chunks.mkdir(parents=True, exist_ok=True)
        parts: list[str] = []
        try:
            with local.open("rb") as handle:
                while block := handle.read(size):
                    part = chunks / f"{local.name}.part{len(parts):04d}"
                    part.write_bytes(block)
                    parts.append(f"{target}.part{len(parts):04d}")
                    # The exit code is not trusted: the SHA256 on the machine decides.
                    self.cli("upload", "-s", self.session, str(part), parts[-1])
        finally:
            shutil.rmtree(chunks)
        return self.ssh("sh", "-c", JOIN, "sh", target, *parts)[0] == 0

    def step(self, command: str, final: bool = False) -> tuple[int, str]:
        code, output = self.ssh("env", f"PYTHONPATH={self.root}/code/src", REMOTE_PYTHON,
                                f"{self.root}/code/dev/tools/remote_vm.py", "--root", self.root, command, final=final)
        print(output.rstrip("\n"), file=self.out)
        return code, output

    def must(self, command: str) -> None:
        self.check_units()
        code, _ = self.step(command)
        if code != 0:
            raise JobError(f"{command} failed (exit {code}).")

    def fetch(self, remote_path: str, local: Path, digest: str) -> None:
        part = local.with_name(local.name + ".part")
        local.parent.mkdir(parents=True, exist_ok=True)
        self.cli("download", "-s", self.session, remote_path, str(part), final=True)
        if not part.is_file() or _sha(part) != digest:
            part.unlink(missing_ok=True)
            raise JobError(f"{local.name} did not arrive intact (SHA256).")
        part.replace(local)

    def stop(self) -> bool:
        """Stop the session; True when the session list is empty afterwards."""
        try:
            self.cli("stop", "-s", self.session, final=True)
            code, output = self.cli("sessions", final=True)
        except JobError as error:
            print(f"Failed: {error}", file=self.out)
            return False
        return code == 0 and not session_listed(output)


def ssh_busy(code: int, output: str) -> bool:
    """Whether an ssh call failed because the machine's SSH connections are all in use: by its exit code and its
    standard error, never by either alone."""
    errors = getattr(output, "errors", "")
    return code == SSH_BUSY_EXIT and any(text in errors for text in SSH_BUSY_TEXTS)


def parse_balance(code: int, output: str) -> float | None:
    """The balance in the output of the CLI's usage command, or None."""
    found = _BALANCE.search(output) if code == 0 else None
    return float(found.group(1)) if found else None


def session_listed(output: str, name: str | None = None) -> bool:
    """Whether the output of the CLI's sessions command lists a session (or the session `name`)."""
    return any(" | " in line and (name is None or line.startswith(f"[{name}]")) for line in output.splitlines())


def _last_json(output: str) -> dict | None:
    for line in reversed(output.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
    return None


def run(args: argparse.Namespace, environ: Mapping[str, str], config_file: Path, effects: Effects,
        out: TextIO) -> int:
    remote = load_remote_settings(config_file)
    if args.max_units <= 0 or args.hours <= 0:
        raise ConfigError("--max-units and --hours must be above 0.")
    folder = Path(args.job)
    if "%" in str(folder.resolve()):
        # The scheduler expands %NAME% in the backstop task's arguments (round 5 of review).
        raise ConfigError(f"The job folder {folder.resolve()} must not contain %: the scheduler would expand it.")
    try:
        job = json.loads((folder / JOB_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"{folder / JOB_FILE} cannot be read ({type(error).__name__}).") from error
    sums = dict(reversed(line.split("  ", 1)) for line in (folder / SUMS_FILE).read_text(encoding="utf-8")
                .splitlines() if line.strip())
    data_dir = resolve_data_dir(environ, config_file)
    machine = Machine(remote, f"genai-{job['job']}", effects, out)
    balance = machine.balance()
    if balance is None:
        raise ConfigError("The balance cannot be read.")
    if balance < remote.min_balance_units + args.max_units:
        raise ConfigError(f"The balance is {balance:.2f} units, under {remote.min_balance_units:g} + "
                          f"{args.max_units:g} (the minimum and this run's limit); nothing was started.")
    machine.deadline = effects.now() + args.hours * 3600
    machine.hard_deadline = machine.deadline + remote.cleanup_minutes * 60
    machine.start_balance, machine.max_units = balance, args.max_units
    try:
        start_guard(machine, folder, config_file)
        task = register_task(machine, folder, config_file, job["job"])
    except JobError as error:
        # Nothing was created: a guard this run started has nothing to watch. Without one, the folder's marker is
        # not this run's to write (round 5 of review).
        if machine.guard_pid is not None:
            mark_done(machine, folder)
        print(f"Failed: {error}", file=out)
        return 1
    print("The backstop task runs only while you are logged on: no password is stored, so it cannot run otherwise.",
          file=out)
    code = 1
    try:
        machine.create()
        # The sums first, then job.json: the machine trusts job.json only by its sum (review, 16.11.2026).
        files = [(SUMS_FILE, folder / SUMS_FILE, _sha(folder / SUMS_FILE)), (JOB_FILE, folder / JOB_FILE,
                                                                              sums[JOB_FILE])]
        files += [(name, data_dir / name if name == job["sources_archive"] else folder / name, sums[name])
                  for name in job["inputs"]]
        for name, local, digest in files:
            machine.check_units()
            machine.send(name, local, digest, folder / "chunks")
        machine.check_units()
        inbox, code_dir = posixpath.join(remote.remote_root, "inbox"), posixpath.join(remote.remote_root, "code")
        if machine.ssh("sh", "-c", UNPACK_CODE, "sh", posixpath.join(inbox, CODE_ARCHIVE), code_dir)[0] != 0:
            raise JobError("unpacking the code failed.")
        machine.check_units()
        pip_code, pip_output = machine.ssh(REMOTE_PYTHON, "-m", "pip", "install", "--require-hashes", "--no-deps",
                                           "-r", posixpath.join(code_dir, REQUIREMENTS_FILE))
        if pip_code != 0:
            # Why pip failed, seen without opening the machine (review 1, 19.11.2026).
            said = (pip_output + "\n" + getattr(pip_output, "errors", "")).splitlines()
            tail = [line for line in said if line.strip()][-PIP_ERROR_LINES:]
            if tail:
                print("\n".join(tail), file=out)
            raise JobError("installing the requirements failed.")
        for command in ("verify", "unpack", "install-server", "serve", "model", "index"):
            machine.must(command)
        complete = True
        if job["runner"]:
            machine.must("answer-bg")
            final = _poll(machine, folder)
            complete = final is not None and _complete(final, folder, out)
        packed, output = machine.step("pack-results", final=True)
        report = _last_json(output) or {}
        if "archive" not in report:
            raise JobError("pack-results gave no archive.")
        machine.fetch(report["archive"], folder / RESULTS / posixpath.basename(report["archive"]), report["sha256"])
        code = 0 if complete and packed == 0 else 1
    except JobError as error:
        print(f"Failed: {error}", file=out)
    finally:
        if machine.stop():
            # The session list is empty: the guard checks it once more and ends; the backstop is not needed.
            mark_done(machine, folder)
            delete_task(machine, task)
        else:
            print("A session is still running after stop: stop it by hand and check the balance.", file=out)
            code = 1
    return code


def _json_file(path: Path) -> dict:
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return content if isinstance(content, dict) else {}


def lock_holder_alive(holder: dict) -> bool:
    """Whether the run that holds a job's lock still runs: its guard, or its main tool (round 6 of review). While its
    main tool lives, a second run would take over the job's task name, and the first could delete its task."""
    return any(isinstance(holder.get(pid), int) and process_alive(holder[pid], holder.get(start))
               for pid, start in (("pid", "start"), ("main_pid", "main_start")))


def mark_done(machine: Machine, folder: Path) -> None:
    """The done marker, naming this run's guard: a guard ends only on a marker that names it (round 5 of review)."""
    (folder / DONE_FILE).write_text(json.dumps({"pid": machine.guard_pid, "start": machine.guard_start}),
                                    encoding="utf-8")


def start_guard(machine: Machine, folder: Path, config_file: Path) -> None:
    """Start the guard of this run detached, before any session exists, and wait for its ready file; JobError
    when another run's guard holds the job, or this one ends or is not ready in GUARD_READY_POLLS of its polls
    (rounds 3 and 5 of review, 16.11.2026). Another run's files are never touched."""
    effects, remote = machine.effects, machine.remote
    if lock_holder_alive(_json_file(folder / LOCK_FILE)):
        raise JobError("Another run of this job is under way: its guard or its main tool still runs. Nothing was "
                       "created; that run is left alone.")
    started = process_start(os.getpid())
    # This run's token: a ready file of another run's guard never counts.
    token = uuid.uuid4().hex
    # The time left, not a moment: the guard keeps it on its monotonic clock (round 4 of review).
    argv = [sys.executable, str(GUARD_SCRIPT), "--session", machine.session, "--seconds-left",
            repr(machine.hard_deadline - effects.now()), "--parent-pid", str(os.getpid()), "--parent-start",
            "" if started is None else str(started), "--job", str(folder.resolve()), "--config",
            str(config_file.resolve()), "--token", token]
    guard = effects.start(argv, folder / GUARD_LOG)
    limit = remote.guard_poll_seconds * GUARD_READY_POLLS
    end = effects.now() + limit
    while (ready := _json_file(folder / READY_FILE)).get("token") != token:
        if guard.poll() is not None:
            raise JobError(f"The guard ended before it was ready; see {GUARD_LOG}: nothing was created.")
        if effects.now() >= end:
            guard.kill()
            raise JobError(f"The guard was not ready in {limit:g} s; see {GUARD_LOG}: nothing was created.")
        effects.sleep(GUARD_READY_SLICE_SECONDS)
    if not isinstance(ready.get("pid"), int):
        raise JobError(f"The guard's ready file has no pid; see {GUARD_LOG}: nothing was created.")
    machine.guard_pid, machine.guard_start = ready["pid"], ready.get("start")
    print(f"The guard watches session {machine.session}.", file=machine.out)


def task_xml(remote: RemoteSettings, at: datetime, command: str, arguments: str, folder: Path) -> str:
    """The backstop task for the scheduler: once at `at`, written in UTC with a Z so that a change of daylight saving
    time cannot move it (round 5 of review), started as soon as possible after a missed time, restarted on failure,
    bounded in time, hidden, and deleted task_expire_hours after its time. Its time limit lets the final stop retry
    for guard_stop_retry_minutes and its last attempt take two poll intervals and a margin."""
    utc = at.astimezone(timezone.utc)
    limit = math.ceil(remote.guard_stop_retry_minutes + 2 * remote.poll_minutes + TASK_MARGIN_MINUTES)
    def sub(parent: ElementTree.Element, tag: str, text: str | None = None) -> ElementTree.Element:
        element = ElementTree.SubElement(parent, f"{{{TASK_NAMESPACE}}}{tag}")
        element.text = text
        return element

    ElementTree.register_namespace("", TASK_NAMESPACE)
    task = ElementTree.Element(f"{{{TASK_NAMESPACE}}}Task", {"version": "1.2"})
    sub(sub(task, "RegistrationInfo"), "Description", "Stops a cloud session that a run may have left running.")
    trigger = sub(sub(task, "Triggers"), "TimeTrigger")
    sub(trigger, "StartBoundary", utc.strftime(TASK_TIME) + "Z")
    sub(trigger, "EndBoundary", (utc + timedelta(hours=remote.task_expire_hours)).strftime(TASK_TIME) + "Z")
    sub(trigger, "Enabled", "true")
    principal = sub(sub(task, "Principals"), "Principal")
    principal.set("id", "Author")
    sub(principal, "LogonType", "InteractiveToken")
    sub(principal, "RunLevel", "LeastPrivilege")
    settings = sub(task, "Settings")
    for tag, text in (("MultipleInstancesPolicy", "IgnoreNew"), ("DisallowStartIfOnBatteries", "false"),
                      ("StopIfGoingOnBatteries", "false"), ("StartWhenAvailable", "true"),
                      ("RunOnlyIfNetworkAvailable", "false"), ("Enabled", "true"), ("Hidden", "true"),
                      ("ExecutionTimeLimit", f"PT{limit}M"),
                      ("DeleteExpiredTaskAfter", "PT0S")):
        sub(settings, tag, text)
    restart = sub(settings, "RestartOnFailure")
    sub(restart, "Interval", f"PT{remote.task_restart_minutes}M")
    sub(restart, "Count", str(remote.task_restart_count))
    actions = sub(task, "Actions")
    actions.set("Context", "Author")
    action = sub(actions, "Exec")
    sub(action, "Command", command)
    sub(action, "Arguments", arguments)
    sub(action, "WorkingDirectory", str(folder))
    return '<?xml version="1.0" encoding="UTF-16"?>\n' + ElementTree.tostring(task, encoding="unicode")


def register_task(machine: Machine, folder: Path, config_file: Path, job_id: str) -> str:
    """The backstop (round 4 of review, 16.11.2026): a one-time task of the scheduler, at the hard deadline, that
    runs `remote_guard.py --final-stop` on this job. Its name; JobError when it cannot be registered. The time is the
    wall clock: the scheduler knows no other."""
    remote = machine.remote
    name = f"{remote.task_prefix}{job_id}"
    (folder / TASK_FILE).write_text(json.dumps({"session": machine.session, "config": str(config_file.resolve())}),
                                    encoding="utf-8")
    # Without a console window: pythonw next to this Python, when there is one.
    windowless = Path(sys.executable).with_name("pythonw.exe")
    command = str(windowless) if windowless.is_file() else sys.executable
    xml = folder / TASK_XML
    xml.write_text(task_xml(remote, datetime.fromtimestamp(machine.hard_deadline, timezone.utc), command,
                            f'"{GUARD_SCRIPT}" --final-stop "{folder.resolve()}"', folder.resolve()),
                   encoding="utf-16")
    try:
        code, _ = machine.effects.run([remote.scheduler, "/Create", "/XML", str(xml), "/TN", name, "/F"], None,
                                      LAUNCH_SECONDS)
    except (subprocess.TimeoutExpired, OSError) as error:
        raise JobError(f"The backstop task could not be registered ({type(error).__name__}): nothing was "
                       f"created.") from error
    if code != 0:
        raise JobError(f"The backstop task could not be registered (exit {code}): nothing was created.")
    return name


def delete_task(machine: Machine, name: str) -> None:
    try:
        code: object = machine.effects.run([machine.remote.scheduler, "/Delete", "/TN", name, "/F"], None,
                                           LAUNCH_SECONDS)[0]
    except (subprocess.TimeoutExpired, OSError) as error:
        code = type(error).__name__
    if code != 0:
        print(f"Warning: the backstop task {name} could not be deleted (exit {code}); at its time it will find no "
              f"session.", file=machine.out)


def _complete(status: dict, folder: Path, out: TextIO) -> bool:
    """A finished runner succeeded only when every question is done and the run log checks clean (review,
    16.11.2026)."""
    done, total = status["answered"] + status["failures"], status["total"]
    if done != total:
        print(f"The runner stopped with {done} of {total} questions done.", file=out)
        return False
    problems = check_run_log(folder / RESULTS / "run.jsonl")
    if problems:
        print(f"The run log has problems: {'; '.join(problems)}", file=out)
        return False
    print(f"Done: {done} of {total} questions ({status['answered']} answered, {status['failures']} failed); the run "
          f"log checks clean.", file=out)
    return True


def _poll(machine: Machine, folder: Path) -> dict | None:
    """Poll until the runner has ended (its last status) or the run must stop early (None)."""
    remote, effects, out = machine.remote, machine.effects, machine.out
    assert machine.deadline is not None
    while True:
        effects.sleep(remote.poll_minutes * 60)
        machine.check_guard()
        status = _last_json(machine.ssh("env", f"PYTHONPATH={machine.root}/code/src", REMOTE_PYTHON,
                                        f"{machine.root}/code/dev/tools/remote_vm.py", "--root", machine.root,
                                        "status", final=True)[1])
        if status is None:
            print("Warning: the status cannot be read.", file=out)
        else:
            print(f"Progress: {status['answered']} of {status['total']} answered, {status['failures']} failed, "
                  f"{status['calls']} calls, {status['tokens']} tokens, ETA {status['eta_seconds']} s.", file=out)
            try:
                machine.fetch(status["snapshot"], folder / RESULTS / "run.jsonl", status["snapshot_sha256"])
            except JobError as error:
                print(f"Warning: {error}", file=out)
            if not status["alive"]:
                return status
        if effects.now() >= machine.deadline:
            print("The deadline is reached: the run stops.", file=out)
            return None
        problem = machine.units_problem()
        if problem:
            print(f"{problem}: the run stops.", file=out)
            return None


def main(argv: list[str], environ: Mapping[str, str], config_file: Path, out: TextIO,
         effects: Effects = DEFAULT_EFFECTS, repo: Path = REPO) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/remote_job.py")
    commands = parser.add_subparsers(dest="command", required=True)
    making = commands.add_parser("prepare", help="a job folder from the committed code")
    making.add_argument("--set", required=True, choices=SETS)
    making.add_argument("--dev-file", help="the dev set's CSV, a path in the repository")
    making.add_argument("--runner", default="", help="the module that answers on the machine; none checks the "
                                                     "machine only")
    running = commands.add_parser("run", help="run a job on a cloud machine")
    running.add_argument("--job", required=True, help="the job folder of prepare")
    running.add_argument("--max-units", type=float, required=True, help="the most units this run may spend")
    running.add_argument("--hours", type=float, required=True, help="the deadline, in hours from the start")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            prepare(args, environ, config_file, effects, repo, out)
            return 0
        return run(args, environ, config_file, effects, out)
    except (ConfigError, DataError, JobError) as error:
        print(f"Error: {error}", file=out)
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:], os.environ, DEFAULT_CONFIG_FILE, sys.stdout))
