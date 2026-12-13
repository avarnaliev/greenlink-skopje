"""The guard of a cloud run (package D1, rounds 3 and 4 of review, 16.11.2026).

remote_job.py starts it out of its own process tree, with no window, before it creates a session, and waits for its
ready file. Every guard_poll_seconds it decides (decide below): the main tool gone (its pid with another creation
time counts as gone), the hard deadline passed, or the balance under min_balance_units: it stops the session (stop,
then sessions, until the session is no longer listed; retried for guard_stop_retry_minutes, with a pause that starts
at guard_poll_seconds and doubles up to the main tool's poll interval). When the main tool is gone, its leftover
processes are ended first: an orphaned call could still create the session. After a stop it keeps watching until
the hard deadline, and stops the session again if it appears. When the main tool has stopped the session itself, it
writes the done marker; the guard checks the session list once more and ends.

The hard deadline comes as the seconds left and is kept on the monotonic clock. The balance is read once per poll
interval of the main tool (poll_minutes / guard_poll_seconds polls, derived); each CLI call is bounded by one such
interval, through remote_job's bounded run that kills the call's whole process tree.

`--final-stop <job folder>` is what the scheduler's backstop task runs at the hard deadline: stop the session named
in the job's guard.task.json, with the same stop, and confirm the list.

It writes <job>/guard.log, best effort: a log that cannot be written never stops a stop. Messages and numbers only,
never a secret and never the CLI's output. A lock file in the job folder keeps a second guard off the same job.

Exit codes: 0 the session is gone (stopped, or confirmed after the done marker); 1 it may still run, or the guard
could not start.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

# The scheduler starts this script with no PYTHONPATH: the repository's code comes from here.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import remote_job  # noqa: E402 - after the path
from remote_job import (DONE_FILE, GUARD_LOG, LOCK_FILE, READY_FILE, TASK_FILE, ConfigError,  # noqa: E402
                        RemoteSettings, children, load_remote_settings, lock_holder_alive, parse_balance, process_alive,
                        process_start, session_listed)

WAIT, STOP, EXIT = "wait", "stop", "exit"


def decide(now: float, hard_deadline: float, main_alive: bool, done: bool, balance: float | None,
           floor: float) -> tuple[str, str]:
    """What the guard does now, and why: EXIT once the main tool says it is done (its session stopped and the list
    empty), STOP when the main tool is gone, the hard deadline has passed or the balance is under the floor, else
    WAIT. An unreadable balance (None) is no reason to stop: the hard deadline still holds."""
    if done:
        return EXIT, "the main tool is done"
    if now > hard_deadline:
        return STOP, "the hard deadline has passed"
    if not main_alive:
        return STOP, "the main tool is gone"
    if balance is not None and balance < floor:
        return STOP, f"the balance is {balance:.2f} units, under {floor:g}"
    return WAIT, "the run goes on"


class Guard:
    def __init__(self, job: Path, session: str, remote: RemoteSettings, run: Callable, sleep: Callable,
                 clock: Callable) -> None:
        self.job, self.session, self.remote, self.run, self.sleep, self.clock = job, session, remote, run, sleep, clock

    def log(self, message: str) -> None:
        log(self.job, message)

    def cli(self, *args: str) -> tuple[int, str] | None:
        """One CLI call, bounded by one poll interval of the main tool; None when it did not run to its end."""
        timeout = self.remote.poll_minutes * 60
        try:
            return self.run([self.remote.cli, *args], None, timeout)
        except subprocess.TimeoutExpired as error:
            notes = "".join(f"; {note}" for note in getattr(error, "__notes__", []))
            self.log(f"{args[0]} did not finish in {timeout:.0f} s{notes}")
        except OSError as error:
            self.log(f"{args[0]} could not start ({type(error).__name__})")
        return None

    def balance(self) -> float | None:
        result = self.cli("usage")
        balance = None if result is None else parse_balance(*result)
        self.log("the balance cannot be read" if balance is None else f"balance {balance:.2f} units")
        return balance

    def gone(self) -> bool:
        result = self.cli("sessions")
        return result is not None and result[0] == 0 and not session_listed(result[1], self.session)

    def stop(self) -> int:
        """Stop the session until it is no longer listed, for at most guard_stop_retry_minutes (round 4 of review):
        a pause from guard_poll_seconds, doubling up to the main tool's poll interval."""
        bound = self.remote.guard_stop_retry_minutes * 60
        pause = self.remote.guard_poll_seconds
        longest = max(pause, self.remote.poll_minutes * 60)
        begun = self.clock()
        attempt = 0
        while True:
            attempt += 1
            self.cli("stop", "-s", self.session)
            if self.gone():
                self.log(f"the session is gone after {attempt} stop(s)")
                return 0
            waited = self.clock() - begun
            if waited + pause > bound:
                self.log(f"gave up after {attempt} attempts in {waited:.0f} s: stop the session by hand and check "
                         f"the balance")
                return 1
            self.log(f"attempt {attempt}: the session is still listed; the next in {pause:g} s")
            self.sleep(pause)
            pause = min(pause * 2, longest)


class Watch(Guard):
    """The guard of a running main tool."""

    def __init__(self, args: argparse.Namespace, remote: RemoteSettings, run: Callable, sleep: Callable,
                 clock: Callable) -> None:
        super().__init__(Path(args.job), args.session, remote, run, sleep, clock)
        self.args = args
        self.hard_deadline = clock() + args.seconds_left
        self.me = (os.getpid(), process_start(os.getpid()))

    def done(self) -> bool:
        """The done marker, only when it names this guard: a second run of the job never ends it (round 5 of
        review)."""
        marker = _holder(self.job / DONE_FILE)
        return (marker.get("pid"), marker.get("start")) == self.me

    def watch(self) -> int:
        every = max(1, round(self.remote.poll_minutes * 60 / self.remote.guard_poll_seconds))
        polls = 0
        while True:
            done = self.done()
            alive = process_alive(self.args.parent_pid, self.args.parent_start)
            action, reason = decide(self.clock(), self.hard_deadline, alive, done, None,
                                    self.remote.min_balance_units)
            # The balance only when nothing else decides, once per poll interval of the main tool.
            if action == WAIT and polls % every == 0:
                action, reason = decide(self.clock(), self.hard_deadline, alive, done, self.balance(),
                                        self.remote.min_balance_units)
            if action == EXIT:
                if self.gone():
                    self.log(f"{reason}; the session is gone")
                    return 0
                self.log("the session is still listed after the done marker")
                return self.stop()
            if action == STOP:
                if not alive:
                    self.end_leftovers()
                self.log(f"stop: {reason}")
                return self.stop() or self.keep_watching()
            self.sleep(self.remote.guard_poll_seconds)
            polls += 1

    def end_leftovers(self) -> None:
        """End what the main tool started and left running: an orphaned new could still create the session (round 4
        of review, 16.11.2026)."""
        found = children(self.args.parent_pid, self.args.parent_start)
        for pid in found:
            remote_job._kill_tree(pid, os.name == "nt")
        self.log(f"ended {len(found)} leftover process(es) of the main tool")

    def keep_watching(self) -> int:
        """After a stop, until the hard deadline or the done marker: a call that outlived the main tool may still
        create the session; it is stopped again. Never an exit just because the list was empty once."""
        while self.clock() <= self.hard_deadline and not self.done():
            # Once per poll interval of the main tool, not every guard_poll_seconds for hours (round 5 of review).
            self.sleep(self.remote.poll_minutes * 60)
            if not self.gone():
                self.log("the session is listed again: stop")
                if self.stop():
                    return 1
        return 0 if self.gone() else self.stop()


def log(job: Path, message: str) -> None:
    """Best effort: a log that cannot be written (read-only, full, locked) never stops a stop (round 4 of review)."""
    try:
        with (job / GUARD_LOG).open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} guard: {message}\n")
    except OSError:
        pass


def take_lock(job: Path, main_pid: int | None = None, main_start: int | None = None) -> bool:
    """The job's guard lock for this process and its main tool; False while the run that holds it still runs, by its
    guard or its main tool (round 6 of review). Created with O_CREAT|O_EXCL; a stale lock is first renamed aside,
    which only one guard can do, so two guards never both hold it (round 4 of review)."""
    path = job / LOCK_FILE
    mine = json.dumps({"pid": os.getpid(), "start": process_start(os.getpid()), "main_pid": main_pid,
                       "main_start": main_start})
    if _create(path, mine):
        return True
    if lock_holder_alive(_holder(path)):
        return False
    aside = job / f"{LOCK_FILE}.stale.{os.getpid()}"
    try:
        os.rename(path, aside)
    except FileNotFoundError:
        # Another guard moved it first: the lock is that one's when it creates it.
        return _create(path, mine)
    aside.unlink(missing_ok=True)
    return _create(path, mine)


def _create(path: Path, content: str) -> bool:
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(content)
    return True


def _holder(path: Path) -> dict:
    try:
        holder = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return holder if isinstance(holder, dict) else {}


def give_lock(job: Path) -> None:
    """Remove the lock only when this process holds it."""
    if _holder(job / LOCK_FILE).get("pid") == os.getpid():
        (job / LOCK_FILE).unlink(missing_ok=True)


def main(argv: list[str], run: Callable = remote_job._run, sleep: Callable = time.sleep,
         clock: Callable = time.monotonic) -> int:
    parser = argparse.ArgumentParser(prog="python dev/tools/remote_guard.py")
    parser.add_argument("--final-stop", metavar="JOB", help="the backstop task: stop the job's session and end")
    parser.add_argument("--session")
    parser.add_argument("--seconds-left", type=float, help="until the hard deadline")
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--parent-start", type=lambda value: int(value) if value else None)
    parser.add_argument("--job")
    parser.add_argument("--config")
    parser.add_argument("--token", default="", help="the starting run's token, written into the ready file")
    args = parser.parse_args(argv)
    if args.final_stop:
        job = Path(args.final_stop)
        code = _final_stop(job, run, sleep, clock)
    else:
        if None in (args.session, args.seconds_left, args.parent_pid, args.job, args.config):
            parser.error("--session, --seconds-left, --parent-pid, --parent-start, --job and --config are needed")
        job = Path(args.job)
        code = _guard(args, job, run, sleep, clock)
    # The guard runs out of the main tool's tree: its exit code is read from its log (round 4 of review).
    log(job, f"exit {code}")
    return code


def _final_stop(job: Path, run: Callable, sleep: Callable, clock: Callable) -> int:
    try:
        task = json.loads((job / TASK_FILE).read_text(encoding="utf-8"))
        remote = load_remote_settings(Path(task["config"]))
        session = task["session"]
    except (OSError, ValueError, KeyError, TypeError, ConfigError) as error:
        log(job, f"final stop: {TASK_FILE} cannot be read ({type(error).__name__})")
        return 1
    guard = Guard(job, session, remote, run, sleep, clock)
    if guard.gone():
        guard.log("final stop: the session is gone")
        return 0
    guard.log("final stop: the session is listed")
    return guard.stop()


def _guard(args: argparse.Namespace, job: Path, run: Callable, sleep: Callable, clock: Callable) -> int:
    try:
        remote = load_remote_settings(Path(args.config))
    except ConfigError as error:
        log(job, f"cannot start: {error}")
        return 1
    if not take_lock(job, args.parent_pid, args.parent_start):
        log(job, "another guard holds the lock of this job; this one ends")
        return 1
    try:
        # Written whole, then renamed: the main tool never reads half of it.
        ready = job / f"{READY_FILE}.part"
        ready.write_text(json.dumps({"pid": os.getpid(), "start": process_start(os.getpid()), "token": args.token}),
                         encoding="utf-8")
        os.replace(ready, job / READY_FILE)
        log(job, f"watching session {args.session}: hard deadline in {args.seconds_left:.0f} s, a decision every "
                 f"{remote.guard_poll_seconds:g} s")
        return Watch(args, remote, run, sleep, clock).watch()
    finally:
        give_lock(job)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
