"""Start a process outside the tree of the one that asks for it (package D1, round 4 of review, 16.11.2026).

remote_job.py runs this script as a short-lived go-between: it starts the guard and ends at once, so the guard's
parent no longer exists and `taskkill /T` ("End process tree") of the main tool does not reach the guard. On Windows
the guard also leaves the console's job object when the job allows it (CREATE_BREAKAWAY_FROM_JOB; without it when
not), and runs with no console window (CREATE_NO_WINDOW): the venv's python.exe starts the real Python as its child,
and the CLI calls the guard makes inherit the hidden console, so none of them shows a window. Elsewhere it leads a
session of its own.

Input: a JSON file {"argv": [...], "log": path, "pythonpath": text}; the output of the started process goes to the
log, never to a pipe. Output: the started pid on standard output. Stdlib only.
"""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
CREATE_BREAKAWAY_FROM_JOB = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)


def spawn(argv: list[str], log: Path, pythonpath: str, windows: bool = os.name == "nt",
          popen: Callable = subprocess.Popen) -> int:
    """Start `argv` with its output to `log`; its pid."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(item for item in (pythonpath, env.get("PYTHONPATH", "")) if item)
    with log.open("ab") as handle:
        common = {"stdin": subprocess.DEVNULL, "stdout": handle, "stderr": subprocess.STDOUT, "env": env,
                  "close_fds": True}
        if not windows:
            return popen(argv, start_new_session=True, **common).pid
        flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        try:
            return popen(argv, creationflags=flags | CREATE_BREAKAWAY_FROM_JOB, **common).pid
        except PermissionError:
            # The console's job does not allow leaving it: the guard stays in the job, still out of the tree.
            return popen(argv, creationflags=flags, **common).pid


def main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    print(spawn(spec["argv"], Path(spec["log"]), spec["pythonpath"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
