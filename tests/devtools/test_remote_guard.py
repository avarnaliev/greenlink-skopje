"""The guard of a cloud run (package D1, round 3 of review, 16.11.2026): a process apart from the main tool that
stops the session when the main tool is gone, hangs past the hard deadline or the balance falls under the floor.

Its decisions run against the fake CLI in this process, on a clock that moves only when the guard sleeps or a call
takes its time: no process start and no real wait, so a loaded machine cannot move a bound (16.11.2026). Real
processes only where a test is about processes: liveness, children, the script itself."""

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import fakecli
import remote_guard
import remote_job
from procfixtures import PARENT, PARENT_SECONDS, clean_scratch, gone, kill, kill_only  # noqa: F401 - a fixture

WINDOWS = os.name == "nt"
# Fields 3.. of /proc/<pid>/stat up to starttime (field 22), with 4242 as the start time.
STAT_TAIL = "S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 4242 19 20"

HARD = 10_000.0
FLOOR = 30.0


def decide(now: float = 9_000.0, alive: bool = True, done: bool = False, balance: float | None = 100.0) -> str:
    return remote_guard.decide(now, HARD, alive, done, balance, FLOOR)[0]


def test_a_running_main_tool_before_the_deadline_is_left_alone() -> None:
    assert decide() == "wait"


def test_exactly_at_the_hard_deadline_it_waits_and_one_second_over_it_stops() -> None:
    assert decide(now=HARD) == "wait"
    assert decide(now=HARD + 1) == "stop"


def test_a_main_tool_that_is_gone_is_a_stop() -> None:
    assert decide(alive=False) == "stop"


def test_a_balance_exactly_at_the_floor_waits_and_just_under_it_stops() -> None:
    assert decide(balance=FLOOR) == "wait"
    assert decide(balance=FLOOR - 0.01) == "stop"


def test_an_unreadable_balance_is_no_reason_to_stop() -> None:
    assert decide(balance=None) == "wait"


@pytest.mark.parametrize("alive, now, balance", [(True, 9_000.0, 100.0), (False, HARD + 1, 1.0)])
def test_the_done_marker_ends_the_guard_whatever_else(alive: bool, now: float, balance: float) -> None:
    assert decide(now=now, alive=alive, done=True, balance=balance) == "exit"


@pytest.mark.skipif(not WINDOWS, reason="the Windows way; the POSIX way is tested with a fake /proc below")
def test_a_real_child_is_alive_then_dead_and_a_reused_pid_counts_as_dead() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        started = remote_job.process_start(child.pid)
        assert isinstance(started, int) and started > 0
        assert remote_job.process_alive(child.pid, started) is True
        # Another creation time: the pid now belongs to another process.
        assert remote_job.process_alive(child.pid, started + 1) is False
    finally:
        kill([child.pid])
        child.wait(10)
    assert remote_job.process_alive(child.pid, started) is False


@pytest.mark.skipif(not WINDOWS, reason="the Windows way")
def test_a_pid_that_does_not_exist_has_no_start_and_is_dead() -> None:
    assert remote_job.process_start(4_294_967_292) is None
    assert remote_job.process_alive(4_294_967_292, 1) is False


def fake_proc(folder: Path, pid: int, stat: str | None) -> Path:
    if stat is not None:
        (folder / str(pid)).mkdir(parents=True)
        (folder / str(pid) / "stat").write_text(stat, encoding="utf-8")
    return folder


@pytest.mark.parametrize("stat, start", [
    (f"7 (python3) {STAT_TAIL}", 4242),
    (f"7 (a) b) {STAT_TAIL}", 4242),
    ("7 (python3) S 1 2", None),
    ("7 (python3) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 x 19", None),
    (None, None),
])
def test_elsewhere_the_start_comes_from_proc(tmp_path: Path, stat: str | None, start: int | None) -> None:
    assert remote_job.process_start(7, windows=False, proc=fake_proc(tmp_path, 7, stat)) == start


@pytest.mark.parametrize("signal_result, stat, started, alive", [
    (None, f"7 (python3) {STAT_TAIL}", 4242, True),
    (None, f"7 (python3) {STAT_TAIL}", 4243, False),
    (None, None, 4242, True),
    (None, f"7 (python3) {STAT_TAIL}", None, True),
    (ProcessLookupError, None, 4242, False),
    (PermissionError, f"7 (python3) {STAT_TAIL}", 4242, True),
])
def test_elsewhere_signal_0_and_the_start_time_decide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      signal_result: type | None, stat: str | None,
                                                      started: int | None, alive: bool) -> None:
    # A fake os.kill: on Windows the real one would end the process (never call it with 0 there).
    sent: list[tuple[int, int]] = []

    def fake_kill(pid: int, sig: int) -> None:
        sent.append((pid, sig))
        if signal_result is not None:
            raise signal_result()

    monkeypatch.setattr(os, "kill", fake_kill)

    assert remote_job.process_alive(7, started, windows=False, proc=fake_proc(tmp_path, 7, stat)) is alive
    assert sent == [(7, 0)]


def test_on_windows_signal_0_is_never_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "kill", lambda pid, sig: pytest.fail("os.kill on Windows"))

    remote_job.process_alive(os.getpid(), 1, windows=True)


SESSION = "genai-test"
STOP = f"stop -s {SESSION}"
CLI = "cloud-cli"
REMOTE = {"cli": CLI, "ssh_key": "keys/id_test", "gpu_order": ["GPU_A"], "poll_minutes": 0.05,
          "min_balance_units": 30, "server_archive_url": "https://example.org/srv.tgz",
          "server_archive_sha256": "0" * 64, "server_binary": "bin/srv", "server_env": {"SERVER_HOST": "127.0.0.1:1"},
          "remote_root": "/work/genai", "sources_archive": "Sources.zip", "upload_chunk_mb": 1,
          "guard_poll_seconds": 0.3, "guard_stop_retry_minutes": 0.1}


class Cloud:
    """The fake CLI in this process (fakecli.call on its state folder) and the guard's clock and sleep: the clock
    moves only when the guard sleeps or a call waits. A call that would wait past its timeout is cut there, as the
    real runner cuts it."""

    def __init__(self, state: Path) -> None:
        self.state = state
        self.now = 1_000.0
        self.slept: list[float] = []
        self.timeouts: list[float | None] = []
        self.events: list[tuple[Callable[[], bool], Callable[[], None]]] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def when(self, condition: Callable[[], bool], action: Callable[[], None]) -> None:
        """`action`, once, before the first call at which `condition` holds."""
        self.events.append((condition, action))

    def run(self, argv: list[str], stdin: Path | None, timeout: float | None) -> tuple[int, str]:
        assert argv[0] == CLI and stdin is None
        self.timeouts.append(timeout)
        for event in [event for event in self.events if event[0]()]:
            self.events.remove(event)
            event[1]()

        def wait(seconds: float) -> None:
            if timeout is not None and seconds > timeout:
                self.now += timeout
                raise subprocess.TimeoutExpired(argv, timeout)
            self.now += seconds

        return fakecli.call(self.state, argv[1:], self.now, wait)

    def write(self, name: str, text: str = "") -> None:
        (self.state / name).write_text(text, encoding="utf-8")

    def lines(self) -> list[list[str]]:
        path = self.state / "calls.txt"
        return [line.split(maxsplit=2) for line in path.read_text(encoding="utf-8").splitlines()] \
            if path.is_file() else []

    def calls(self) -> list[str]:
        return [line[2] for line in self.lines()]

    def times(self, command: str) -> list[float]:
        """When `command` was called, on this clock."""
        return [float(line[0]) for line in self.lines() if line[2] == command]

    def listed(self) -> list[str]:
        return (self.state / "sessions.txt").read_text(encoding="utf-8").split()


def toml(value: object) -> str:
    import json
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {toml(item)}" for key, item in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(toml(item) for item in value) + "]"
    return json.dumps(value)


@pytest.fixture
def cloud(tmp_path: Path) -> Cloud:
    """The fake CLI with one session listed, and the config of the job folder."""
    state = tmp_path / "cloud"
    state.mkdir()
    (state / "sessions.txt").write_text(SESSION, encoding="utf-8")
    (tmp_path / "job").mkdir()
    write_config(tmp_path)
    return Cloud(state)


def write_config(tmp_path: Path, **changes: object) -> Path:
    path = tmp_path / "config.local.toml"
    old = {}
    if path.is_file():
        import tomllib
        old = tomllib.loads(path.read_text(encoding="utf-8"))["remote"]
    remote = REMOTE | old | changes
    path.write_text("[remote]\n" + "".join(f"{key} = {toml(value)}\n" for key, value in remote.items()),
                    encoding="utf-8")
    return path


def arguments(tmp_path: Path, hard_in: float = 600.0, parent_start: int | None = None,
              parent_pid: int | None = None) -> list[str]:
    """The guard's arguments, watching this process (alive unless another start time is given)."""
    pid = os.getpid() if parent_pid is None else parent_pid
    started = remote_job.process_start(pid) if parent_start is None else parent_start
    return ["--session", SESSION, "--seconds-left", str(hard_in), "--parent-pid", str(pid), "--parent-start",
            str(started), "--job", str(tmp_path / "job"), "--config", str(tmp_path / "config.local.toml")]


def guard(tmp_path: Path, cloud: Cloud, hard_in: float = 600.0, parent_start: int | None = None,
          parent_pid: int | None = None) -> int:
    """The guard, in this process, on the fake CLI and its clock."""
    return remote_guard.main(arguments(tmp_path, hard_in, parent_start, parent_pid), run=cloud.run,
                             sleep=cloud.sleep, clock=cloud.clock)


def log(tmp_path: Path) -> str:
    return (tmp_path / "job" / "guard.log").read_text(encoding="utf-8")


# A start time later than any process's (Windows counts 100 ns from 1601): the pid counts as reused, the main tool as
# gone, and no process of this test run counts as its child.
GONE = 2 ** 63 - 1
# A bound for a real process to start or end: far above any load, and only reached when a test fails.
PROCESS_SECONDS = 60


def test_the_guard_runs_on_the_real_clock_sleep_and_commands_by_default() -> None:
    # Guard test: the tests below inject all three; production keeps these (16.11.2026).
    import inspect
    import time
    parameters = inspect.signature(remote_guard.main).parameters

    assert {name: parameters[name].default for name in ("run", "sleep", "clock")} == {
        "run": remote_job._run, "sleep": time.sleep, "clock": time.monotonic}


def test_a_guard_whose_main_tool_is_gone_stops_the_session(tmp_path: Path, cloud: Cloud) -> None:
    assert guard(tmp_path, cloud, hard_in=1, parent_start=GONE) == 0

    assert cloud.listed() == []
    assert STOP in cloud.calls() and cloud.calls()[-1] == "sessions"
    text = log(tmp_path)
    assert "stop: the main tool is gone" in text
    assert "the session is gone after 1 stop(s)" in text
    # Ready once it ran; the lock is given back at the end.
    assert (tmp_path / "job" / "guard.ready").is_file()
    assert not (tmp_path / "job" / "guard.lock").exists()


def family(tmp_path: Path) -> tuple[subprocess.Popen, int, int]:
    """A stand-in for the main tool with one child: the launcher, the real parent's pid and the child's pid."""
    import time
    pids = tmp_path / "family.txt"
    launcher = subprocess.Popen([sys.executable, "-c", PARENT, str(pids)])
    deadline = time.monotonic() + PROCESS_SECONDS
    while not (pids.is_file() and len(pids.read_text(encoding="utf-8").split()) == 2) and time.monotonic() < deadline:
        time.sleep(0.1)
    parent, child = (int(pid) for pid in pids.read_text(encoding="utf-8").split())
    return launcher, parent, child


def test_the_leftover_processes_of_a_main_tool_that_is_gone_are_ended_first(tmp_path: Path, cloud: Cloud) -> None:
    # An orphaned call of the main tool could still create the session (round 4 of review). Real processes: the
    # test is about ending them.
    launcher, parent, child = family(tmp_path)
    started = remote_job.process_start(parent)
    try:
        kill_only(parent)
        assert gone([parent], PROCESS_SECONDS)

        assert guard(tmp_path, cloud, hard_in=1, parent_pid=parent, parent_start=started) == 0

        # The child would live PARENT_SECONDS: gone within this much shorter wait, the guard ended it.
        assert PROCESS_SECONDS < PARENT_SECONDS / 2
        assert gone([child], PROCESS_SECONDS)
        assert "ended 1 leftover process(es) of the main tool" in log(tmp_path)
    finally:
        kill([launcher.pid, parent, child])


def a_second_after_the_first_stop(cloud: Cloud) -> Callable[[], bool]:
    return lambda: bool(cloud.times(STOP)) and cloud.now >= cloud.times(STOP)[0] + 1.0


def test_after_a_stop_the_guard_watches_until_the_hard_deadline(tmp_path: Path, cloud: Cloud) -> None:
    # A late call can make the session appear after the first stop: it is stopped again (round 4 of review).
    cloud.when(a_second_after_the_first_stop(cloud), lambda: cloud.write("sessions.txt", SESSION))

    assert guard(tmp_path, cloud, hard_in=10, parent_start=GONE) == 0

    assert cloud.listed() == []
    assert cloud.calls().count(STOP) == 2
    assert "the session is listed again: stop" in log(tmp_path)


def test_a_session_listed_again_that_cannot_be_stopped_exits_1(tmp_path: Path, cloud: Cloud) -> None:
    write_config(tmp_path, guard_stop_retry_minutes=0.01)

    def appear_again_for_good() -> None:
        cloud.write("stop_fails")
        cloud.write("sessions.txt", SESSION)

    cloud.when(a_second_after_the_first_stop(cloud), appear_again_for_good)

    assert guard(tmp_path, cloud, hard_in=10, parent_start=GONE) == 1

    assert cloud.listed() == [SESSION]
    assert "the session is listed again: stop" in log(tmp_path)


def test_the_children_of_a_process_are_found_by_parent_and_creation_time(tmp_path: Path) -> None:
    launcher, parent, child = family(tmp_path)
    try:
        assert remote_job.children(parent, remote_job.process_start(parent)) == [child]
        # A given start after the child's creation: the child belongs to an earlier owner of the parent's pid.
        assert remote_job.children(parent, remote_job.process_start(child) + 1) == []
    finally:
        kill([launcher.pid, parent, child])


def test_elsewhere_the_children_come_from_proc(tmp_path: Path) -> None:
    def stat(pid: int, ppid: int, start: int) -> None:
        (tmp_path / str(pid)).mkdir()
        tail = f"S {ppid} 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 {start} 19"
        (tmp_path / str(pid) / "stat").write_text(f"{pid} (x) {tail}", encoding="utf-8")

    stat(10, 7, 500)
    stat(11, 7, 100)
    stat(12, 8, 600)
    stat(13, 7, 700)
    (tmp_path / "self").mkdir()
    (tmp_path / "14").mkdir()

    assert remote_job.children(7, 400, windows=False, proc=tmp_path) == [10, 13]
    assert remote_job.children(7, None, windows=False, proc=tmp_path) == [10, 11, 13]
    assert remote_job.children(7, 400, windows=False, proc=tmp_path / "missing") == []


def test_the_hard_deadline_is_kept_on_a_monotonic_clock(tmp_path: Path, cloud: Cloud,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    # The wall clock jumps a day ahead: the guard still waits its 3 s (round 4 of review). The guard's own clock and
    # sleep here, the CLI in this process.
    import time
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 86_400)
    started = time.monotonic()

    assert remote_guard.main(arguments(tmp_path, hard_in=3), run=cloud.run) == 0

    assert time.monotonic() - started >= 3
    assert "stop: the hard deadline has passed" in log(tmp_path)


def final_stop(tmp_path: Path, cloud: Cloud) -> int:
    import json
    (tmp_path / "job" / "guard.task.json").write_text(json.dumps(
        {"session": SESSION, "config": str(tmp_path / "config.local.toml")}), encoding="utf-8")
    return remote_guard.main(["--final-stop", str(tmp_path / "job")], run=cloud.run, sleep=cloud.sleep,
                             clock=cloud.clock)


def test_the_final_stop_of_the_backstop_task_stops_the_session(tmp_path: Path, cloud: Cloud) -> None:
    assert final_stop(tmp_path, cloud) == 0

    assert cloud.listed() == []
    assert cloud.calls() == ["sessions", STOP, "sessions"]
    assert "final stop: the session is listed" in log(tmp_path)


def test_the_final_stop_with_no_session_left_only_confirms(tmp_path: Path, cloud: Cloud) -> None:
    cloud.write("sessions.txt")

    assert final_stop(tmp_path, cloud) == 0

    assert cloud.calls() == ["sessions"]
    assert "final stop: the session is gone" in log(tmp_path)


def test_the_final_stop_that_cannot_stop_exits_1(tmp_path: Path, cloud: Cloud) -> None:
    cloud.write("stop_fails")
    write_config(tmp_path, guard_stop_retry_minutes=0.01)

    assert final_stop(tmp_path, cloud) == 1

    assert "gave up after" in log(tmp_path)


def test_the_final_stop_without_its_task_file_exits_1(tmp_path: Path, cloud: Cloud) -> None:
    assert remote_guard.main(["--final-stop", str(tmp_path / "job")], run=cloud.run, sleep=cloud.sleep,
                             clock=cloud.clock) == 1

    assert "final stop: guard.task.json cannot be read" in log(tmp_path)
    assert cloud.calls() == []


def test_the_guard_needs_its_arguments_unless_it_is_a_final_stop(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        remote_guard.main(["--job", str(tmp_path)])


def test_a_stale_lock_is_taken_over_by_one_guard_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Two guards find the same stale lock: only the one whose rename works may create it (round 4 of review).
    lock = tmp_path / "guard.lock"
    lock.write_text('{"pid": 4294967292, "start": 1}', encoding="utf-8")
    real = os.rename

    def renamed_by_the_other(source: str, target: str) -> None:
        real(source, str(tmp_path / "taken-by-the-other"))
        lock.write_text('{"pid": 1, "start": 1}', encoding="utf-8")
        raise FileNotFoundError(source)

    monkeypatch.setattr(os, "rename", renamed_by_the_other)

    assert remote_guard.take_lock(tmp_path) is False
    assert lock.read_text(encoding="utf-8") == '{"pid": 1, "start": 1}'


def test_a_stale_lock_is_moved_aside_and_removed(tmp_path: Path) -> None:
    import json
    lock = tmp_path / "guard.lock"
    lock.write_text('{"pid": 4294967292, "start": 1}', encoding="utf-8")

    assert remote_guard.take_lock(tmp_path, 7, 8) is True

    assert sorted(path.name for path in tmp_path.iterdir()) == ["guard.lock"]
    # The lock names the main tool too: a second run is refused while either lives (round 6 of review).
    assert json.loads(lock.read_text(encoding="utf-8")) == {
        "pid": os.getpid(), "start": remote_job.process_start(os.getpid()), "main_pid": 7, "main_start": 8}


def test_a_lock_whose_main_tool_still_runs_is_not_taken_over(tmp_path: Path) -> None:
    import json
    lock = tmp_path / "guard.lock"
    held = json.dumps({"pid": 4294967292, "start": 1, "main_pid": os.getpid(),
                       "main_start": remote_job.process_start(os.getpid())})
    lock.write_text(held, encoding="utf-8")

    assert remote_guard.take_lock(tmp_path) is False
    assert lock.read_text(encoding="utf-8") == held


def test_the_guard_puts_its_main_tool_into_the_lock(tmp_path: Path, cloud: Cloud,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    # The wiring of round 6 (round 7 of review, mutant S2): --parent-pid and --parent-start reach the lock, so a
    # second run is refused while the main tool lives even when this guard is gone.
    import json
    seen: dict = {}

    def watch(self: remote_guard.Watch) -> int:
        seen.update(json.loads((self.job / "guard.lock").read_text(encoding="utf-8")))
        return 0

    monkeypatch.setattr(remote_guard.Watch, "watch", watch)

    assert guard(tmp_path, cloud, parent_pid=4242, parent_start=77) == 0

    assert (seen["main_pid"], seen["main_start"]) == (4242, 77)
    assert (seen["pid"], seen["start"]) == (os.getpid(), remote_job.process_start(os.getpid()))


def test_a_guard_past_the_hard_deadline_stops_the_session(tmp_path: Path, cloud: Cloud) -> None:
    assert guard(tmp_path, cloud, hard_in=-1) == 0

    assert cloud.listed() == []
    assert "stop: the hard deadline has passed" in log(tmp_path)


def test_a_guard_waits_while_the_run_is_fine_and_stops_at_the_hard_deadline(tmp_path: Path, cloud: Cloud) -> None:
    begun = cloud.now

    assert guard(tmp_path, cloud, hard_in=6) == 0

    # It read the balance first (once per poll interval of the main tool: 3 s / 0.3 s), then waited.
    assert cloud.calls()[0] == "usage"
    assert "balance 100.00 units" in log(tmp_path)
    # The stop comes at the first decision past the deadline: within one guard poll of it.
    assert 6 < cloud.times(STOP)[0] - begun < 6 + 0.3 + 0.01
    assert cloud.listed() == []


@pytest.mark.parametrize("content, kept", [(None, False), ('{"pid": 1}', True), ("[1]", True), ("not json", True)])
def test_the_lock_is_given_back_only_by_its_holder(tmp_path: Path, content: str | None, kept: bool) -> None:
    if content is not None:
        (tmp_path / "guard.lock").write_text(content, encoding="utf-8")

    remote_guard.give_lock(tmp_path)

    assert (tmp_path / "guard.lock").exists() is kept


def test_a_lock_taken_by_another_guard_in_between_is_left_to_it(tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "guard.lock").write_text('{"pid": 4294967292, "start": 1}', encoding="utf-8")
    real = remote_guard._create
    tries: list[bool] = []

    def create(path: Path, content: str) -> bool:
        tries.append(True)
        # The second try finds the lock of a guard that came in between.
        return real(path, content) if len(tries) == 1 else False

    monkeypatch.setattr(remote_guard, "_create", create)

    assert remote_guard.take_lock(tmp_path) is False
    assert len(tries) == 2


def test_a_guard_stops_the_session_when_the_balance_falls_under_the_floor(tmp_path: Path, cloud: Cloud) -> None:
    cloud.write("balance.txt", "29.99")

    # After the stop it watches until the hard deadline: keep it short.
    assert guard(tmp_path, cloud, hard_in=3) == 0

    assert "stop: the balance is 29.99 units, under 30" in log(tmp_path)
    assert cloud.listed() == []


def test_an_unreadable_balance_is_logged_and_the_deadline_still_holds(tmp_path: Path, cloud: Cloud) -> None:
    cloud.write("balance.txt", "unknown")

    assert guard(tmp_path, cloud, hard_in=0.5) == 0

    assert "the balance cannot be read" in log(tmp_path)
    assert "stop: the hard deadline has passed" in log(tmp_path)


def test_the_done_marker_with_no_session_left_ends_the_guard_without_a_stop(tmp_path: Path, cloud: Cloud) -> None:
    cloud.write("sessions.txt")
    done_for_me(tmp_path)

    assert guard(tmp_path, cloud) == 0

    assert cloud.calls() == ["sessions"]
    assert "the main tool is done; the session is gone" in log(tmp_path)


def done_for_me(tmp_path: Path) -> None:
    """The done marker for the guard of these tests: this process."""
    import json
    me = {"pid": os.getpid(), "start": remote_job.process_start(os.getpid())}
    (tmp_path / "job" / "guard.done").write_text(json.dumps(me), encoding="utf-8")


def test_a_done_marker_naming_another_guard_is_not_this_guards(tmp_path: Path, cloud: Cloud) -> None:
    # A second run of the job wrote it (round 5 of review): this guard goes on and stops at its hard deadline.
    (tmp_path / "job" / "guard.done").write_text('{"pid": 1, "start": 1}', encoding="utf-8")

    assert guard(tmp_path, cloud, hard_in=2) == 0

    assert "the main tool is done" not in log(tmp_path)
    assert "stop: the hard deadline has passed" in log(tmp_path)


def test_after_a_stop_the_session_list_is_read_once_per_poll_interval_of_the_main_tool(tmp_path: Path,
                                                                                       cloud: Cloud) -> None:
    # Not every guard_poll_seconds for hours (round 5 of review): poll_minutes, 0.05 min = 3 s here.
    assert guard(tmp_path, cloud, hard_in=10, parent_start=GONE) == 0

    assert cloud.slept == [3.0, 3.0, 3.0, 3.0]


def test_the_done_marker_with_the_session_still_listed_stops_it(tmp_path: Path, cloud: Cloud) -> None:
    done_for_me(tmp_path)

    assert guard(tmp_path, cloud) == 0

    assert cloud.calls() == ["sessions", STOP, "sessions"]
    assert "the session is still listed after the done marker" in log(tmp_path)


def test_a_stop_that_fails_until_the_time_bound_gives_up(tmp_path: Path, cloud: Cloud) -> None:
    # Bounded by time, not by count (round 4 of review): 0.05 min = 3 s here, 60 min by default. Attempts at 0, 0.3,
    # 0.9 and 2.1 s; the next would come at 4.5 s, past the bound.
    cloud.write("stop_fails")
    write_config(tmp_path, guard_stop_retry_minutes=0.05)
    begun = cloud.now

    assert guard(tmp_path, cloud, hard_in=1, parent_start=GONE) == 1

    assert cloud.now - begun <= 3
    assert cloud.slept == [0.3, 0.6, 1.2]
    assert cloud.calls().count(STOP) == 4
    text = log(tmp_path)
    assert "attempt 1: the session is still listed; the next in 0.3 s" in text
    assert "gave up after 4 attempts" in text and "stop the session by hand" in text
    assert cloud.listed() == [SESSION]


def test_a_stop_that_fails_for_a_while_is_retried_until_it_works(tmp_path: Path, cloud: Cloud) -> None:
    cloud.write("stop_fails")
    write_config(tmp_path, guard_stop_retry_minutes=1)
    begun = cloud.now
    cloud.when(lambda: cloud.now >= begun + 2.5, (cloud.state / "stop_fails").unlink)

    assert guard(tmp_path, cloud, hard_in=1, parent_start=GONE) == 0

    assert cloud.listed() == []
    # Four attempts fail (at 0, 0.3, 0.9 and 2.1 s); the fifth, at 4.5 s, works. The pause doubles: 0.3 s, 0.6 s, ...
    assert cloud.calls().count(STOP) == 5
    assert cloud.slept == [0.3, 0.6, 1.2, 2.4]
    assert "the next in 0.6 s" in log(tmp_path)


def test_a_log_that_cannot_be_written_never_stops_a_stop(tmp_path: Path, cloud: Cloud) -> None:
    # Read-only here; disk full or locked are the same OSError (round 4 of review).
    import stat
    path = tmp_path / "job" / "guard.log"
    path.write_text("", encoding="utf-8")
    path.chmod(stat.S_IREAD)
    try:
        assert guard(tmp_path, cloud, hard_in=1, parent_start=GONE) == 0

        assert cloud.listed() == []
        assert path.read_text(encoding="utf-8") == ""
    finally:
        path.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_a_stop_that_hangs_is_cut_and_logged(tmp_path: Path, cloud: Cloud) -> None:
    cloud.write("stop_hangs")
    write_config(tmp_path, guard_stop_retry_minutes=0.01)
    begun = cloud.now

    assert guard(tmp_path, cloud, hard_in=1, parent_start=GONE) == 1

    # Each call is bounded by one poll interval of the main tool (0.05 min = 3 s): the stop is cut there.
    assert set(cloud.timeouts) == {3.0}
    assert cloud.now - begun == 3.0
    assert "stop did not finish in 3 s" in log(tmp_path)


def test_a_lock_held_by_a_running_guard_refuses_a_second(tmp_path: Path, cloud: Cloud) -> None:
    import json
    lock = tmp_path / "job" / "guard.lock"
    lock.write_text(json.dumps({"pid": os.getpid(), "start": remote_job.process_start(os.getpid())}),
                    encoding="utf-8")

    assert guard(tmp_path, cloud, hard_in=1, parent_start=GONE) == 1

    assert cloud.calls() == []
    assert "another guard holds" in log(tmp_path)
    assert not (tmp_path / "job" / "guard.ready").exists()
    assert lock.is_file()


@pytest.mark.parametrize("content", ['{"pid": 4294967292, "start": 1}', "not json", '{"pid": "x"}'])
def test_a_stale_or_broken_lock_is_taken_over(tmp_path: Path, cloud: Cloud, content: str) -> None:
    (tmp_path / "job" / "guard.lock").write_text(content, encoding="utf-8")

    assert guard(tmp_path, cloud, hard_in=1, parent_start=GONE) == 0

    assert cloud.listed() == []


def test_a_cli_that_cannot_start_is_logged_and_the_guard_gives_up(tmp_path: Path, cloud: Cloud) -> None:
    # The real runner: a program that does not exist never starts a process.
    write_config(tmp_path, cli=str(tmp_path / "no-such-cli.exe"), guard_stop_retry_minutes=0.01)

    assert remote_guard.main(arguments(tmp_path, hard_in=1, parent_start=GONE), sleep=cloud.sleep,
                             clock=cloud.clock) == 1

    assert "stop could not start (FileNotFoundError)" in log(tmp_path)


def test_a_broken_config_is_logged_and_exits_1(tmp_path: Path, cloud: Cloud) -> None:
    write_config(tmp_path, guard_poll_seconds=0)

    assert guard(tmp_path, cloud) == 1

    assert "guard_poll_seconds must be a number above 0" in log(tmp_path)


def test_the_guard_runs_as_a_script(tmp_path: Path, cloud: Cloud, monkeypatch: pytest.MonkeyPatch) -> None:
    # Real processes: the script with its own clock, sleep and runner, and the fake CLI as a program. Past its hard
    # deadline it stops and confirms at once, so nothing waits on a clock; a call is cut only after a minute.
    import runpy
    from procfixtures import command_for
    monkeypatch.setenv("FAKECLI_STATE", str(cloud.state))
    write_config(tmp_path, cli=str(command_for(Path(__file__).with_name("fakecli.py"), tmp_path)), poll_minutes=1)
    monkeypatch.setattr(sys, "argv", ["remote_guard.py", "--session", SESSION, "--seconds-left", "-1",
                                      "--parent-pid", str(os.getpid()), "--parent-start", "",
                                      "--job", str(tmp_path / "job"), "--config", str(tmp_path / "config.local.toml")])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(remote_guard.__file__)), run_name="__main__")

    assert exit_info.value.code == 0
    assert cloud.listed() == []


def test_each_decision_says_why() -> None:
    assert remote_guard.decide(HARD + 1, HARD, True, False, 100.0, FLOOR)[1] == "the hard deadline has passed"
    assert remote_guard.decide(1.0, HARD, False, False, 100.0, FLOOR)[1] == "the main tool is gone"
    assert remote_guard.decide(1.0, HARD, True, False, 29.5, FLOOR)[1] == "the balance is 29.50 units, under 30"
    assert remote_guard.decide(1.0, HARD, True, True, 100.0, FLOOR)[1] == "the main tool is done"
