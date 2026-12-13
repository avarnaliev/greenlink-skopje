"""The go-between that starts the guard outside the main tool's process tree, without a console window (round 4 of
review, 16.11.2026)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

import detach
from procfixtures import clean_scratch  # noqa: F401 - a fixture


class Popen:
    """Records each start; refuses the ones whose flags hold `refuse`."""

    def __init__(self, refuse: int = 0) -> None:
        self.calls: list[dict] = []
        self.refuse = refuse
        self.pid = 4242

    def __call__(self, argv: list[str], **options: object) -> "Popen":
        self.calls.append({"argv": argv} | options)
        if self.refuse and int(options.get("creationflags", 0)) & self.refuse:
            raise PermissionError(5, "Access is denied")
        return self


def test_on_windows_the_guard_leaves_the_job_and_has_no_window(tmp_path: Path) -> None:
    popen = Popen()

    assert detach.spawn(["guard"], tmp_path / "guard.log", "src", windows=True, popen=popen) == 4242

    flags = popen.calls[0]["creationflags"]
    assert flags == detach.CREATE_NO_WINDOW | detach.CREATE_NEW_PROCESS_GROUP | detach.CREATE_BREAKAWAY_FROM_JOB
    assert popen.calls[0]["stdin"] == subprocess.DEVNULL and popen.calls[0]["stderr"] == subprocess.STDOUT
    assert popen.calls[0]["env"]["PYTHONPATH"].split(";" if sys.platform == "win32" else ":")[0] == "src"


def test_a_job_that_refuses_the_breakaway_starts_the_guard_without_it(tmp_path: Path) -> None:
    popen = Popen(refuse=detach.CREATE_BREAKAWAY_FROM_JOB)

    assert detach.spawn(["guard"], tmp_path / "guard.log", "", windows=True, popen=popen) == 4242

    assert [call["creationflags"] for call in popen.calls] == [
        detach.CREATE_NO_WINDOW | detach.CREATE_NEW_PROCESS_GROUP | detach.CREATE_BREAKAWAY_FROM_JOB,
        detach.CREATE_NO_WINDOW | detach.CREATE_NEW_PROCESS_GROUP]


def test_elsewhere_the_guard_leads_a_session_of_its_own(tmp_path: Path) -> None:
    popen = Popen()

    detach.spawn(["guard"], tmp_path / "guard.log", "src", windows=False, popen=popen)

    assert popen.calls[0]["start_new_session"] is True
    assert "creationflags" not in popen.calls[0]


def test_the_script_reads_its_spec_and_prints_the_pid(tmp_path: Path, capsys: pytest.CaptureFixture[str],
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"argv": ["guard"], "log": str(tmp_path / "guard.log"), "pythonpath": "src"}),
                    encoding="utf-8")
    monkeypatch.setattr(detach, "spawn", lambda argv, log, pythonpath: 77)

    assert detach.main([str(spec)]) == 0
    assert capsys.readouterr().out == "77\n"


def test_the_go_between_runs_as_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                     capsys: pytest.CaptureFixture[str]) -> None:
    import runpy
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"argv": [sys.executable, "-c", "pass"], "log": str(tmp_path / "child.log"),
                                "pythonpath": ""}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["detach.py", str(spec)])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(Path(detach.__file__)), run_name="__main__")

    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip().isdigit()


def test_the_go_between_runs_as_a_script(tmp_path: Path) -> None:
    out = tmp_path / "out.txt"
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"argv": [sys.executable, "-c", f"open({str(out)!r}, 'w').write('ran')"],
                                "log": str(tmp_path / "child.log"), "pythonpath": ""}), encoding="utf-8")

    done = subprocess.run([sys.executable, str(Path(detach.__file__)), str(spec)], capture_output=True, text=True,
                          timeout=60, check=False)

    assert done.returncode == 0 and done.stdout.strip().isdigit()
    import time
    deadline = time.monotonic() + 30
    while not out.is_file() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert out.read_text(encoding="utf-8") == "ran"
