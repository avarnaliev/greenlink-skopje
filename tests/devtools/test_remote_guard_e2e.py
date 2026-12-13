"""The guard end to end, with real processes (round 3 of review, 16.11.2026): the guard runs detached, as
remote_job.py starts it, and the cloud CLI is the fake script. Short times: seconds, not minutes. Nothing is left
running afterwards.

Every bound comes from how long the fake CLI takes to start and answer on this machine, measured in each test
(16.11.2026): on a loaded machine a process start alone takes seconds."""

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

import remote_job
from procfixtures import clean_scratch, command_for, gone, kill, pids_in, running  # noqa: F401 - a fixture
from test_remote_job import REMOTE, config, data, prepare, repo, template  # noqa: F401 - fixtures

SESSION = "genai-e2e"
FAKECLI = Path(__file__).with_name("fakecli.py")
# The slow new of the fake CLI: its session appears this many seconds after it starts.
NEW_SECONDS = 8


def wait_for(condition: Callable[[], bool], seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.1)
    return condition()


@dataclass(frozen=True)
class Timing:
    """The bounds of a test, from `measured`: the slowest of two calls of the fake CLI, start and answer, on this
    machine at the start of the test. While a call takes half a second or less they are the fixed values these tests
    had before (a poll of 1 s, 6 s per call and 6 s of retries); on a loaded machine they grow with it."""
    measured: float

    @property
    def call(self) -> float:
        """One call, with room for one twice as slow and a second more."""
        return 2 * self.measured + 1

    @property
    def poll(self) -> float:
        """guard_poll_seconds: the main tool waits four of them for its guard to be ready, and the guard starts as
        a call does."""
        return max(1.0, self.call / 2)

    @property
    def timeout(self) -> float:
        """poll_minutes, in seconds: the bound of each call, and the guard's pause between checks after a stop."""
        return max(6.0, 2 * self.call)

    @property
    def retry(self) -> float:
        """guard_stop_retry_minutes, in seconds: a first attempt (a stop and a list), its pause, and room for the
        second."""
        return max(6.0, 2 * self.call + self.poll + 1)

    def patience(self, seconds: float, calls: int) -> float:
        """A bound for waiting on something that should come: `seconds` and `calls` calls more."""
        return seconds + calls * self.call


@pytest.fixture
def timing(tmp_path: Path) -> Timing:
    """The fake CLI, started and answering twice on a state of its own."""
    folder = tmp_path / "measure"
    folder.mkdir()
    cli = command_for(FAKECLI, folder)
    env = dict(os.environ) | {"FAKECLI_STATE": str(folder)}
    seconds = []
    for _ in range(2):
        begun = time.monotonic()
        subprocess.run([str(cli), "sessions"], env=env, capture_output=True, check=True)
        seconds.append(time.monotonic() - begun)
    return Timing(max(seconds))


@pytest.fixture
def cloud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timing: Timing) -> Iterator[Path]:
    """The fake CLI's state; every pid a test starts goes to `started` and is ended afterwards."""
    state = tmp_path / "cloud"
    state.mkdir()
    (state / "sessions.txt").write_text(SESSION, encoding="utf-8")
    monkeypatch.setenv("FAKECLI_STATE", str(state))
    cli = command_for(FAKECLI, tmp_path)
    config(tmp_path, remote=REMOTE | {"cli": str(cli), "scheduler": str(cli), "guard_poll_seconds": timing.poll,
                                      "poll_minutes": timing.timeout / 60,
                                      "guard_stop_retry_minutes": timing.retry / 60})
    (tmp_path / "job").mkdir()
    yield state
    kill(pids_in(state / "started") + pids_in(state / "ssh.pids"))


def started(state: Path, pid: int) -> int:
    with (state / "started").open("a", encoding="utf-8") as handle:
        handle.write(f"{pid}\n")
    return pid


def stop_times(state: Path) -> list[float]:
    lines = (state / "calls.txt").read_text(encoding="utf-8").splitlines() if (state / "calls.txt").is_file() else []
    return [float(line.split()[0]) for line in lines if " stop -s " in line]


def listed(state: Path) -> list[str]:
    return (state / "sessions.txt").read_text(encoding="utf-8").split()


def stand_in(state: Path, script: str = "import time; time.sleep(600)") -> subprocess.Popen:
    """A process in the place of the main tool; it outlives any test, which ends it."""
    process = subprocess.Popen([sys.executable, "-c", script])
    started(state, process.pid)
    return process


def detached_guard(tmp_path: Path, state: Path, parent: subprocess.Popen, timing: Timing,
                   hard_in: float = 600) -> remote_job.Detached:
    """The guard as remote_job.py starts it: detached, its output to guard.log."""
    job = tmp_path / "job"
    start = remote_job.process_start(parent.pid)
    argv = [sys.executable, str(remote_job.GUARD_SCRIPT), "--session", SESSION, "--seconds-left",
            repr(hard_in), "--parent-pid", str(parent.pid), "--parent-start", str(start), "--job",
            str(job), "--config", str(tmp_path / "config.local.toml")]
    guard = remote_job._spawn_detached(argv, job / "guard.log")
    started(state, guard.pid)
    assert wait_for(lambda: (job / "guard.ready").is_file(), timing.patience(20, 4)), \
        (job / "guard.log").read_text(encoding="utf-8")
    return guard


def guard_log(tmp_path: Path) -> str:
    path = tmp_path / "job" / "guard.log"
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def exit_code(tmp_path: Path, seconds: float) -> int | None:
    """The guard's exit code, from its log: it runs out of this tree (round 4 of review)."""
    wait_for(lambda: " guard: exit " in guard_log(tmp_path), seconds)
    codes = [line.split()[-1] for line in guard_log(tmp_path).splitlines() if " guard: exit " in line]
    return int(codes[-1]) if codes else None


def real_main(tmp_path: Path, cloud: Path, repo: Path, data: Path, timing: Timing,
              until: Callable[[], bool]) -> tuple[subprocess.Popen, Path, int]:
    """The real main tool on a job without a runner, started until `until` holds; its job folder and the guard's
    pid."""
    folder = Path(prepare(repo, data, tmp_path / "config.local.toml", "--set", "Train")[1].strip())
    (cloud / "sessions.txt").write_text("", encoding="utf-8")
    env = dict(os.environ) | {"PYTHONPATH": str(remote_job.REPO / "src"), "GENAI_SKOPJE_DATA_DIR": str(data)}
    with (tmp_path / "main.out").open("wb") as out:
        main = subprocess.Popen([sys.executable, str(Path(remote_job.__file__)), "run", "--job", str(folder),
                                 "--max-units", "20", "--hours", "1"], cwd=tmp_path, env=env, stdout=out,
                                stderr=subprocess.STDOUT)
    started(cloud, main.pid)
    # Its balance read, then the guard.
    assert wait_for(lambda: (folder / "guard.ready").is_file(), timing.patience(60, 4)), \
        (tmp_path / "main.out").read_text()
    guard_pid = json.loads((folder / "guard.ready").read_text(encoding="utf-8"))["pid"]
    started(cloud, guard_pid)
    # The backstop task, the session, a balance read and the first call of a step.
    assert wait_for(until, timing.patience(60, 8)), (tmp_path / "main.out").read_text()
    return main, folder, guard_pid


def test_a_main_tool_killed_hard_mid_step_is_noticed_and_the_session_stopped(tmp_path: Path, cloud: Path,
                                                                            repo: Path, data: Path,
                                                                            timing: Timing) -> None:
    # (a) The real main tool, killed hard (TerminateProcess / SIGKILL) while an ssh step hangs.
    (cloud / "ssh_hangs").write_text("", encoding="utf-8")
    main, folder, guard_pid = real_main(tmp_path, cloud, repo, data, timing, lambda: (cloud / "ssh.pids").is_file())
    assert listed(cloud) == [f"genai-{folder.name}"]

    main.kill()
    killed = time.time()

    assert wait_for(lambda: listed(cloud) == [], timing.patience(timing.poll + 20, 4))
    # One poll, plus a balance read that may be under way and the start of the fake CLI: the stop is stamped once
    # the fake script runs. Never less than the 8 s these two calls had before.
    assert stop_times(cloud)[0] - killed <= timing.poll + max(8.0, 2 * timing.call)
    assert "stop: the main tool is gone" in (folder / "guard.log").read_text(encoding="utf-8")
    kill([guard_pid, *pids_in(cloud / "ssh.pids")])
    assert gone([main.pid, guard_pid, *pids_in(cloud / "ssh.pids")], timing.patience(5, 1))


@pytest.mark.skipif(os.name != "nt", reason="taskkill is the Windows way")
def test_the_guard_survives_a_kill_of_the_main_tool_tree_and_stops_the_session(tmp_path: Path, cloud: Path,
                                                                             repo: Path, data: Path,
                                                                             timing: Timing) -> None:
    # "End process tree" of the main tool (round 4 of review): the guard is not in that tree.
    (cloud / "ssh_hangs").write_text("", encoding="utf-8")
    main, folder, guard_pid = real_main(tmp_path, cloud, repo, data, timing, lambda: (cloud / "ssh.pids").is_file())

    subprocess.run(["taskkill", "/T", "/F", "/PID", str(main.pid)], capture_output=True, check=False)

    assert running(guard_pid)
    assert wait_for(lambda: listed(cloud) == [], timing.patience(timing.poll + 20, 4)), \
        (folder / "guard.log").read_text(encoding="utf-8")
    assert "stop: the main tool is gone" in (folder / "guard.log").read_text(encoding="utf-8")
    kill([guard_pid, *pids_in(cloud / "ssh.pids")])
    assert gone([main.pid, guard_pid], timing.patience(5, 1))


def test_a_session_an_orphaned_new_would_create_is_stopped_or_never_appears(tmp_path: Path, cloud: Path,
                                                                          repo: Path, data: Path,
                                                                          timing: Timing) -> None:
    # The main tool killed during a slow new (round 4 of review): its new outlives it unless the guard ends it, and
    # a session that still appears is stopped by the watch until the hard deadline.
    (cloud / "new_seconds").write_text(str(NEW_SECONDS), encoding="utf-8")
    main, folder, guard_pid = real_main(tmp_path, cloud, repo, data, timing, lambda: (cloud / "new.pids").is_file())

    main.kill()
    # Long enough for the slow new to have made its session, had it lived, and for the guard to have noticed.
    time.sleep(NEW_SECONDS + timing.poll + timing.call)

    # A session that appeared is stopped within one pause of the watch and a list, a stop and a list.
    assert wait_for(lambda: listed(cloud) == [], timing.timeout + 3 * timing.call)
    text = (folder / "guard.log").read_text(encoding="utf-8")
    assert "stop: the main tool is gone" in text
    # The guard ends the leftovers first. When it found the slow new still running, ending it means its session never
    # appears; when the new had already finished, there was nothing to end and the stop above took its session
    # (review of 17.11.2026: a count of 0, or a leftover that was not really ended, must not pass).
    ended = re.search(r"ended (\d+) leftover process\(es\) of the main tool", text)
    assert ended is not None
    if int(ended[1]) > 0:
        assert "the session is listed again" not in text
    kill([guard_pid, *pids_in(cloud / "new.pids")])
    assert gone([main.pid, guard_pid, *pids_in(cloud / "new.pids")], timing.patience(5, 1))


def test_a_second_run_of_the_job_leaves_the_first_runs_session_alone(tmp_path: Path, cloud: Path, repo: Path,
                                                                     data: Path, timing: Timing) -> None:
    # Round 5 of review: the second run's guard cannot take the lock; nothing of the first run may change.
    (cloud / "ssh_hangs").write_text("", encoding="utf-8")
    main, folder, guard_pid = real_main(tmp_path, cloud, repo, data, timing, lambda: (cloud / "ssh.pids").is_file())
    session = f"genai-{folder.name}"
    env = dict(os.environ) | {"PYTHONPATH": str(remote_job.REPO / "src"), "GENAI_SKOPJE_DATA_DIR": str(data)}

    second = subprocess.run([sys.executable, str(Path(remote_job.__file__)), "run", "--job", str(folder),
                             "--max-units", "20", "--hours", "1"], cwd=tmp_path, env=env, capture_output=True,
                            text=True, timeout=timing.patience(120, 4), check=False)
    # Two polls of the first run's guard, and a balance read it may make.
    time.sleep(2 * timing.poll + max(3.0, timing.call))

    try:
        assert second.returncode == 1
        assert "Another run of this job is under way" in second.stdout
        assert listed(cloud) == [session]
        assert running(guard_pid) and main.poll() is None
        assert not (folder / "guard.done").exists()
    finally:
        kill([main.pid, guard_pid, *pids_in(cloud / "ssh.pids")])
    assert gone([main.pid, guard_pid], timing.patience(5, 1))


@pytest.mark.skipif(os.name != "nt", reason="a console window is a Windows matter")
def test_a_detached_process_has_no_console_window(tmp_path: Path) -> None:
    # The venv's python.exe starts the real Python as its child: neither may show a window (round 4 of review).
    out = tmp_path / "probe.txt"
    probe = f"import ctypes; open({str(out)!r}, 'w').write(str(ctypes.windll.kernel32.GetConsoleWindow()))"
    remote_job._spawn_detached([sys.executable, "-c", probe], tmp_path / "probe.log")

    assert wait_for(lambda: out.is_file() and out.read_text(encoding="utf-8") != "", 30)
    assert out.read_text(encoding="utf-8") == "0"


def test_a_main_tool_that_hangs_past_the_hard_deadline_has_its_session_stopped(tmp_path: Path, cloud: Path,
                                                                                 timing: Timing) -> None:
    # (b)
    main = stand_in(cloud)
    guard = detached_guard(tmp_path, cloud, main, timing, hard_in=2)

    assert exit_code(tmp_path, timing.patience(30, 4)) == 0
    assert listed(cloud) == []
    assert "stop: the hard deadline has passed" in guard_log(tmp_path)
    assert main.poll() is None
    kill([main.pid])
    assert gone([main.pid, guard.pid], timing.patience(5, 1))


def test_a_normal_finish_ends_the_guard_without_a_stop(tmp_path: Path, cloud: Path, timing: Timing) -> None:
    # (c) The main tool stops its session itself, writes the done marker and ends.
    job, state = tmp_path / "job", cloud
    # The marker names the guard, as the main tool's does (round 5 of review).
    script = ("import json, pathlib, time\n"
              f"path = pathlib.Path({str(job / 'guard.ready')!r})\n"
              "while not path.exists():\n"
              "    time.sleep(0.1)\n"
              "time.sleep(1)\n"
              f"pathlib.Path({str(state / 'sessions.txt')!r}).write_text('')\n"
              "ready = json.loads(path.read_text())\n"
              f"pathlib.Path({str(job / 'guard.done')!r}).write_text("
              "json.dumps({'pid': ready['pid'], 'start': ready['start']}))\n")
    main = stand_in(cloud, script)
    guard = detached_guard(tmp_path, cloud, main, timing)

    assert exit_code(tmp_path, timing.patience(30, 4)) == 0
    assert stop_times(cloud) == []
    assert "the main tool is done; the session is gone" in guard_log(tmp_path)
    assert gone([main.pid, guard.pid], timing.patience(5, 1))


def test_a_stop_that_fails_every_time_is_tried_for_a_bounded_time(tmp_path: Path, cloud: Path,
                                                                  timing: Timing) -> None:
    # (d)
    (cloud / "stop_fails").write_text("", encoding="utf-8")
    main = stand_in(cloud)
    guard = detached_guard(tmp_path, cloud, main, timing)

    main.kill()

    # The retries take timing.retry; the guard notices first and the last attempt finishes after.
    assert exit_code(tmp_path, timing.patience(60 + timing.retry, 4)) == 1
    # The retry window holds a first attempt, its pause and a second.
    assert len(stop_times(cloud)) >= 2
    assert "gave up after" in guard_log(tmp_path)
    assert listed(cloud) == [SESSION]
    assert gone([main.pid, guard.pid], timing.patience(5, 1))
