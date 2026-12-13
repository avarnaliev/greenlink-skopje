"""A fake cloud CLI for the guard tests (round 3 of review, 16.11.2026). Its state is a folder: calls.txt (one line
per call, with the time), sessions.txt (the names listed), balance.txt, and the switches stop_fails, stop_hangs,
ssh_hangs, new_seconds and ssh_busy (the number of ssh calls still to find the SSH connections all in use, 17.11.2026).

Run as a script it is a real process: the state folder is FAKECLI_STATE, and FAKECLI_DELAY, when set, is a number of
seconds every call sleeps before it acts, a slow start as on a loaded machine (16.11.2026). `call` is the same CLI in
the tests' own process: the time of the call and the wait of a slow or hanging call come from the caller."""

import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

# A hanging call outlasts any test; the tests end it.
HANG_SECONDS = 600
# What the CLI's ssh says on its standard error, with exit 255, when the machine's SSH connections are all in use.
SSH_BUSY_EXIT = 255
SSH_BUSY = ("[cli] Already-active SSH session (HTTP 429): another ssh is connected to this runtime. Disconnect it "
            "and retry.\n")


def call(state: Path, args: list[str], stamp: float, wait: Callable[[float], None] = time.sleep) -> tuple[int, str]:
    """One call of the CLI: its exit code and output. Its errors go to the standard error."""
    with (state / "calls.txt").open("a", encoding="utf-8") as calls:
        calls.write(f"{stamp:.3f} {os.getpid()} {' '.join(args)}\n")
    sessions = state / "sessions.txt"
    names = sessions.read_text(encoding="utf-8").split() if sessions.is_file() else []
    command = args[0]
    if command.startswith("/"):
        # The scheduler: /Create and /Delete are recorded and work.
        with (state / "tasks.txt").open("a", encoding="utf-8") as tasks:
            tasks.write(" ".join(args) + "\n")
    elif command == "usage":
        balance = state / "balance.txt"
        units = balance.read_text(encoding="utf-8").strip() if balance.is_file() else "100"
        return 0, f"Current balance: {units} units\n"
    elif command == "new":
        # A slow new: the session appears only after this many seconds (round 4 of review).
        slow = state / "new_seconds"
        if slow.is_file():
            with (state / "new.pids").open("a", encoding="utf-8") as pids:
                pids.write(f"{os.getpid()}\n")
            wait(float(slow.read_text(encoding="utf-8")))
            names = sessions.read_text(encoding="utf-8").split() if sessions.is_file() else []
        sessions.write_text(" ".join(names + [args[args.index("-s") + 1]]), encoding="utf-8")
        return 0, "Session READY.\n"
    elif command == "stop":
        if (state / "stop_hangs").is_file():
            wait(HANG_SECONDS)
        if (state / "stop_fails").is_file():
            return 1, ""
        name = args[args.index("-s") + 1]
        sessions.write_text(" ".join(item for item in names if item != name), encoding="utf-8")
    elif command == "sessions":
        return 0, ("\n".join(f"[{name}] endpoint | Hardware: GPU_B | Shape: STANDARD" for name in names)
                   or "No active sessions found on server.") + "\n"
    elif command == "ssh":
        with (state / "ssh.pids").open("a", encoding="utf-8") as pids:
            pids.write(f"{os.getpid()}\n")
        busy = state / "ssh_busy"
        left = int(busy.read_text(encoding="utf-8")) if busy.is_file() else 0
        if left > 0:
            busy.write_text(str(left - 1), encoding="utf-8")
            sys.stderr.write(SSH_BUSY)
            return SSH_BUSY_EXIT, ""
        if (state / "ssh_hangs").is_file():
            wait(HANG_SECONDS)
    return 0, ""


def main() -> int:
    time.sleep(float(os.environ.get("FAKECLI_DELAY") or 0))
    code, output = call(Path(os.environ["FAKECLI_STATE"]), sys.argv[1:], time.time())
    sys.stdout.write(output)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
