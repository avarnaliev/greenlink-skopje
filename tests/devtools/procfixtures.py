"""Helpers for the tests that run real processes (package D1, round 3 of review, 16.11.2026): process families,
whether a pid still runs, and a temp folder that must stay free of the tools' scratch folders."""

import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

# A child that starts a grandchild holding its output open, writes both pids, and sleeps (the cloud CLI starts ssh
# this way, review of 16.11.2026).
FAMILY = ("import os, subprocess, sys, time\n"
          "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(12)'])\n"
          "open(sys.argv[1], 'w').write(f'{os.getpid()} {g.pid}')\n"
          "time.sleep(12)\n")


def running(pid: int) -> bool:
    """Whether a pid runs, without signalling it (on Windows, os.kill(pid, 0) would end it)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def gone(pids: list[int], seconds: float = 5) -> bool:
    deadline = time.monotonic() + seconds
    while any(running(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    return not any(running(pid) for pid in pids)


def kill(pids: list[int]) -> None:
    """End what a test left running, whatever happened."""
    for pid in pids:
        if running(pid):
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, check=False)
            else:
                os.kill(pid, 9)


def kill_only(pid: int) -> None:
    """End one process hard (TerminateProcess / SIGKILL), not its children."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)
    else:
        os.kill(pid, 9)


# A parent that starts a child, writes "its own pid, the child's pid" and sleeps. Its own pid is the real Python:
# the venv's python.exe is only a launcher of it. Both live PARENT_SECONDS, far longer than any wait of a test (review
# of 17.11.2026): a child gone within such a wait was ended, not done. The tests end them.
PARENT_SECONDS = 600
PARENT = ("import os, subprocess, sys, time\n"
          f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep({PARENT_SECONDS})'])\n"
          "open(sys.argv[1], 'w').write(f'{os.getpid()} {c.pid}')\n"
          f"time.sleep({PARENT_SECONDS})\n")


def pids_in(path: Path) -> list[int]:
    return [int(pid) for pid in path.read_text(encoding="utf-8").split()] if path.is_file() else []


@pytest.fixture(autouse=True)
def clean_scratch(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """The tools' scratch folders go to a temp folder of the test, and none may be left behind."""
    folder = tmp_path_factory.mktemp("scratch")
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    yield folder
    import remote_job
    # A grandchild the test killed may hold its files for a moment on Windows.
    deadline = time.monotonic() + 5
    while True:
        remote_job.sweep_scratch()
        left = [path.name for path in folder.iterdir() if path.name.startswith("remote-job-")]
        if not left or time.monotonic() > deadline:
            break
        time.sleep(0.1)
    assert left == []


def python_script(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def command_for(script: Path, folder: Path) -> Path:
    """An executable that runs `script` with this Python: the cloud CLI setting takes one path."""
    if os.name == "nt":
        wrapper = folder / "fakecli.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = folder / "fakecli"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
    return wrapper
