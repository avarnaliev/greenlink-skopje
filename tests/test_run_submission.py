"""Unit tests for profiles/submission.toml and scripts/run_submission.py."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.submission import check_submission

REPO = Path(__file__).resolve().parents[1]
PROFILE_PATH = REPO / "profiles" / "submission.toml"
SCRIPT_PATH = REPO / "scripts" / "run_submission.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_submission", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_submission_profile_hash_matches_pinned_hash() -> None:
    raw = PROFILE_PATH.read_bytes()
    assert b"\r" not in raw, "profiles/submission.toml must use LF line endings"
    runner = _load_runner()
    text, name, digest = runner.read_profile(PROFILE_PATH)
    assert name == "qwen35-lora015:q8_0"
    assert digest == "af8ccad2a0310ca414941b889ed26ead964521353ce367b687cac1deeff803a0"
    settings = load_run_settings(PROFILE_PATH)
    assert settings.run_hash(load_prompts().hashes) == runner.DEFAULT_PROFILE_HASH
    assert settings.readers.ocr_models_dir == ""
    assert settings.readers.ocr_models_sha256 == ""
    assert settings.answering.trace is False
    assert "[answering]" in text


def test_normalize_profile_toml_handles_both_formats() -> None:
    runner = _load_runner()
    # Explicit [answering] header
    with_header = "#model m d\n[answering]\nsql_think = true\n"
    assert "trace = false" not in runner.normalize_profile_toml(with_header, force_trace_false=False)
    forced = runner.normalize_profile_toml(with_header, force_trace_false=True)
    assert "[answering]\ntrace = false\nsql_think = true" in forced

    # Existing trace = true gets overridden cleanly without duplicate keys
    with_trace = "#model m d\n[answering]\ntrace = true\nsql_think = true\n"
    forced2 = runner.normalize_profile_toml(with_trace, force_trace_false=True)
    assert forced2.count("trace =") == 1
    assert "trace = false" in forced2

    # Legacy format without [answering]
    legacy = "#model m d\nsql_think = true\n"
    assert runner.normalize_profile_toml(legacy, force_trace_false=False).startswith("[answering]\n")
    assert runner.normalize_profile_toml(legacy, force_trace_false=True).startswith("[answering]\ntrace = false\n")


def test_config_text_produces_expected_cpu_and_gpu_settings_hash(tmp_path: Path) -> None:
    runner = _load_runner()
    prompts = load_prompts().hashes
    args = runner.parse_args(["check", "--data", str(tmp_path / "data"), "--cache", str(tmp_path / "cache"), "--allow-cpu"])
    cfg_cpu = tmp_path / "cpu.toml"
    cfg_cpu.write_text(runner.config_text(args, tmp_path / "data", "http://127.0.0.1:11434", "0.40.16"), encoding="utf-8")
    s_cpu = load_run_settings(cfg_cpu)
    assert s_cpu.model.require_full_gpu is False
    assert s_cpu.answering.trace is False
    assert s_cpu.run_hash(prompts) == "c1493d747182ce77940a12a8a145b8245eb0f9afd61a9f1a8dac4fe268611208"

    args_gpu = runner.parse_args(["check", "--data", str(tmp_path / "data"), "--cache", str(tmp_path / "cache")])
    cfg_gpu = tmp_path / "gpu.toml"
    cfg_gpu.write_text(runner.config_text(args_gpu, tmp_path / "data", "http://127.0.0.1:11434", "0.40.16"), encoding="utf-8")
    s_gpu = load_run_settings(cfg_gpu)
    assert s_gpu.model.require_full_gpu is True
    assert s_gpu.run_hash(prompts) != s_cpu.run_hash(prompts)


def test_groups_orders_shared_sources_largest_group_first() -> None:
    runner = _load_runner()
    items = [
        {"id": "q1", "need": {"S1"}},
        {"id": "q2", "need": {"S2"}},
        {"id": "q3", "need": {"S2"}},
        {"id": "q4", "need": {"S2", "S3"}},
    ]
    ordered = runner.groups(items)
    assert [it["id"] for it in ordered[:3]] == ["q2", "q3", "q4"]
    assert ordered[3]["id"] == "q1"


def test_link_and_unlink_sources_leaves_target_intact(tmp_path: Path) -> None:
    runner = _load_runner()
    target = tmp_path / "sources"
    target.mkdir()
    sample = target / "a.txt"
    sample.write_text("keep me\n", encoding="utf-8")
    link = tmp_path / "q" / "abcd1234" / "data" / "sources"
    link.parent.mkdir(parents=True)
    runner.link_sources(target, link)
    assert (link / "a.txt").read_text(encoding="utf-8") == "keep me\n"
    runner.unlink_all(tmp_path)
    assert not link.exists()
    assert sample.read_text(encoding="utf-8") == "keep me\n"


def _make_mini_data(data: Path) -> list[str]:
    (data / "sources").mkdir(parents=True)
    src_file = data / "sources" / "sample.csv"
    src_file.write_text("k,v\na,1\n", encoding="utf-8", newline="\n")
    size = src_file.stat().st_size
    digest = hashlib.sha256(src_file.read_bytes()).hexdigest()
    with open(data / "SourceManifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["Source_ID", "File", "Source_Set", "Original_File", "Publisher", "Licence", "Bytes", "SHA256"])
        w.writerow(["SRC_DEMO_1", "sources/sample.csv", "Test", "sample.csv", "Demo", "CC0-1.0", str(size), digest])
    qids = ["00000001-0000-0000-0000-000000000001", "00000002-0000-0000-0000-000000000002"]
    with open(data / "Test.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["ID", "Case_ID", "Domain", "Question", "Context", "Source_IDs"])
        for idx, qid in enumerate(qids, start=1):
            w.writerow([qid, f"C{idx}", "Demo", f"Synthetic question {idx}?", "", json.dumps(["SRC_DEMO_1"])])
    return qids


def test_merge_writes_and_validates_submission_md_full_and_subset(tmp_path: Path) -> None:
    runner = _load_runner()
    data = tmp_path / "data"
    qids = _make_mini_data(data)
    work = tmp_path / "work"
    out = tmp_path / "out"
    work.mkdir()
    settings_hash = "a" * 64
    (work / "run-meta.json").write_text(
        json.dumps({"run_settings_hash": {"http://127.0.0.1:11434": settings_hash}, "model": "demo", "slots": 1}),
        encoding="utf-8",
    )
    times_lines = []
    for idx, qid in enumerate(qids, start=1):
        qout = work / "q" / runner.question_key(qid) / "out"
        qout.mkdir(parents=True)
        (qout / "predictions.json").write_text(
            json.dumps({qid: {"answer": f"Answer {idx}.", "evidence": ["SRC_DEMO_1 | sample.csv, row 1 | v is 1"]}}),
            encoding="utf-8",
        )
        run_lines = [
            json.dumps({"type": "run", "settings_hash": settings_hash, "model_digest": "d" * 64}),
            json.dumps({"type": "answer", "id": qid, "status": "ok", "calls": 1, "tokens": 50, "counters": {}}),
        ]
        (qout / "run.jsonl").write_text("\n".join(run_lines) + "\n", encoding="utf-8")
        times_lines.append(json.dumps({"id": qid, "start": 0.0, "end": 1.0, "seconds": 1.0, "rc": 0}))
    (work / "times.jsonl").write_text("\n".join(times_lines) + "\n", encoding="utf-8")

    # Full run merge
    args = runner.parse_args(["merge", "--data", str(data), "--work", str(work), "--out", str(out)])
    rc = runner.merge(args)
    assert rc == 0
    sub_text = (out / "Submission.md").read_text(encoding="utf-8")
    assert "\r" not in sub_text
    assert check_submission(sub_text, qids, {"SRC_DEMO_1"}) == []
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["submission_ok"] is True
    assert summary["submission_scope"] == "full"
    assert summary["settings_hash_ok"] is True

    # Subset merge (--limit 1)
    out_sub = tmp_path / "out_sub"
    args_sub = runner.parse_args(
        ["merge", "--data", str(data), "--work", str(work), "--out", str(out_sub), "--limit", "1"]
    )
    rc_sub = runner.merge(args_sub)
    assert rc_sub == 0
    sub1 = (out_sub / "Submission.md").read_text(encoding="utf-8")
    assert check_submission(sub1, qids[:1], {"SRC_DEMO_1"}) == []
    summary_sub = json.loads((out_sub / "summary.json").read_text(encoding="utf-8"))
    assert summary_sub["submission_ok"] is True
    assert summary_sub["submission_scope"] == "subset"


def test_parse_args_validation() -> None:
    runner = _load_runner()
    with pytest.raises(SystemExit):
        runner.parse_args(["run", "--data", "d", "--slots", "0"])
    with pytest.raises(SystemExit):
        runner.parse_args(["run", "--data", "d", "--limit", "0"])
    with pytest.raises(SystemExit):
        runner.parse_args(["check", "--data", "d", "--head", "not-a-sha"])
    with pytest.raises(SystemExit):
        runner.parse_args(["check", "--data", "d", "--profile-hash", "short"])
    args = runner.parse_args(["run", "--data", "d"])
    assert args.profile_hash == runner.DEFAULT_PROFILE_HASH
    assert Path(args.profile).name == "submission.toml"
    assert args.slots == 1
    assert args.hours == 24.0
    assert sys.executable


@contextmanager
def _fake_ollama(
    *,
    version: str = "0.40.16",
    model_name: str = "qwen35-lora015:q8_0",
    digest: str = "af8ccad2a0310ca414941b889ed26ead964521353ce367b687cac1deeff803a0",
    size: int = 2600000000,
    size_vram: int = 2600000000,
    generate_error: bool = False,
    ps_empty: bool = False,
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: object) -> None:  # noqa: A002
            return

        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/version":
                self._send(200, {"version": version})
            elif self.path == "/api/tags":
                self._send(200, {"models": [{"name": model_name, "digest": digest, "size": size}]})
            elif self.path == "/api/ps":
                models = [] if ps_empty else [{"name": model_name, "size": size, "size_vram": size_vram, "context_length": 16384}]
                self._send(200, {"models": models})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path == "/api/generate":
                if generate_error:
                    self._send(500, {"error": "boom"})
                else:
                    self._send(200, {"response": "OK", "done": True})
            else:
                self._send(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_check_refuses_wrong_ollama_version_and_pins_runtime_version(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    assert runner.PINNED_RUNTIME_VERSION == "0.40.16"
    monkeypatch.setattr(runner, "_git_info", lambda _wt: ("a" * 40, "", True, ""))
    data = tmp_path / "data"
    _make_mini_data(data)
    with _fake_ollama(version="9.9.9") as ep:
        args = runner.parse_args(
            [
                "check",
                "--data", str(data),
                "--cache", str(tmp_path / "cache"),
                "--work", str(tmp_path / "work"),
                "--out", str(tmp_path / "out"),
                "--endpoint", ep,
            ]
        )
        ok, info = runner.check(args)
        assert ok is False
        assert info["runtime_version_must_be"] == "0.40.16"
        check_txt = (tmp_path / "work" / "check.txt").read_text(encoding="utf-8")
        assert "FAIL " in check_txt and "9.9.9" in check_txt and "0.40.16" in check_txt
        cfg = runner.config_text(args, data, ep, args.runtime_version)
        assert 'runtime_version = "0.40.16"' in cfg

    with _fake_ollama(version="0.40.16") as ep:
        args = runner.parse_args(
            [
                "check",
                "--data", str(data),
                "--cache", str(tmp_path / "cache2"),
                "--work", str(tmp_path / "work2"),
                "--out", str(tmp_path / "out2"),
                "--endpoint", ep,
            ]
        )
        ok, info = runner.check(args)
        assert ok is True
        assert info["runtime_version"] == "0.40.16"


def _make_fake_proc(rc: int):
    class FakeProc:
        def __init__(self, code: int) -> None:
            self.returncode = code

        def poll(self) -> int:
            return self.returncode

        def terminate(self) -> None:
            return

        def wait(self, timeout: float | None = None) -> int:
            return self.returncode

    return FakeProc(rc)


def test_run_retries_once_then_uses_neutral_fallback_and_exits_4(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "_git_info", lambda _wt: ("a" * 40, "", True, ""))
    assert runner.EXIT_FALLBACK == 3
    assert runner.MAX_RETRIES == 1
    data = tmp_path / "data"
    qids = _make_mini_data(data)
    calls_by_id: dict[str, int] = {}

    with _fake_ollama() as ep:
        args = runner.parse_args(
            [
                "run",
                "--data", str(data),
                "--cache", str(tmp_path / "cache"),
                "--work", str(tmp_path / "work"),
                "--out", str(tmp_path / "out"),
                "--endpoint", ep,
                "--slots", "1",
            ]
        )

        def fake_start(a, item, header, info, slot_index):
            qid = item["id"]
            calls_by_id[qid] = calls_by_id.get(qid, 0) + 1
            qdir = item["dir"]
            (qdir / "out").mkdir(parents=True, exist_ok=True)
            log_fh = open(qdir / "answer.log", "ab")
            if qid == qids[0] and calls_by_id[qid] == 1:
                # Fails first time, succeeds on retry
                log_fh.write(b"RuntimeError: transient crash\n")
                log_fh.flush()
                return _make_fake_proc(1), 1.0, log_fh
            if qid == qids[0]:
                sh = info["run_settings_hash"][ep]
                (qdir / "out" / "predictions.json").write_text(
                    json.dumps({qid: {"answer": "OK 1.", "evidence": ["SRC_DEMO_1 | sample.csv, row 1 | v is 1"]}}),
                    encoding="utf-8",
                )
                (qdir / "out" / "run.jsonl").write_text(
                    json.dumps({"type": "run", "settings_hash": sh, "model_digest": "d" * 64})
                    + "\n"
                    + json.dumps({"type": "answer", "id": qid, "status": "ok", "calls": 1, "tokens": 20, "counters": {}})
                    + "\n",
                    encoding="utf-8",
                )
                return _make_fake_proc(0), 1.0, log_fh
            # Second question crashes on both attempts
            log_fh.write(b"Traceback (most recent call last):\nValueError: unexpected crash in _answer\n")
            log_fh.flush()
            return _make_fake_proc(1), 1.0, log_fh

        monkeypatch.setattr(runner, "start_question", fake_start)
        monkeypatch.setattr(runner.time, "sleep", lambda _s: None)
        rc = runner.run(args)

    assert rc == runner.EXIT_MANY_FALLBACKS
    assert calls_by_id == {qids[0]: 2, qids[1]: 2}
    sub_path = tmp_path / "out" / "Submission.md"
    assert sub_path.is_file()
    sub_text = sub_path.read_text(encoding="utf-8")
    assert "\r" not in sub_text
    assert check_submission(sub_text, qids, {"SRC_DEMO_1"}) == []
    assert runner.FALLBACK_ANSWER in sub_text
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["submission_ok"] is True
    assert summary["fallback_count"] == 1
    assert summary["fallback_ids"] == [qids[1]]
    assert summary["answered_normal"] == 1


def test_run_catches_unexpected_start_exception_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "_git_info", lambda _wt: ("a" * 40, "", True, ""))
    data = tmp_path / "data"
    qids = _make_mini_data(data)
    with _fake_ollama() as ep:
        args = runner.parse_args(
            [
                "run",
                "--data", str(data),
                "--cache", str(tmp_path / "cache"),
                "--work", str(tmp_path / "work"),
                "--out", str(tmp_path / "out"),
                "--endpoint", ep,
                "--slots", "1",
                "--limit", "1",
            ]
        )

        def boom(a, item, header, info, slot_index):
            raise RuntimeError("unexpected launch failure")

        monkeypatch.setattr(runner, "start_question", boom)
        monkeypatch.setattr(runner.time, "sleep", lambda _s: None)
        rc = runner.run(args)

    assert rc == runner.EXIT_MANY_FALLBACKS
    sub_text = (tmp_path / "out" / "Submission.md").read_text(encoding="utf-8")
    assert check_submission(sub_text, qids[:1], {"SRC_DEMO_1"}) == []
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert summary["fallback_count"] == 1
    assert summary["fallback_ids"] == [qids[0]]
    assert summary["submission_ok"] is True


def test_question_key_prevents_prefix_and_case_collisions(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "_git_info", lambda _wt: ("a" * 40, "", True, ""))
    q1 = "deadbeef-0000-0000-0000-000000000001"
    q2 = "deadbeef-0000-0000-0000-000000000002"
    assert runner.question_key(q1) == q1
    assert runner.question_key(q2) == q2
    assert runner.question_key(q1) != runner.question_key(q2)
    assert runner.question_key("Alpha/1") != runner.question_key("alpha/1")
    assert "/" not in runner.question_key("Alpha/1")

    # End-to-end run + merge with two IDs sharing the exact same 8-char prefix
    data = tmp_path / "data"
    (data / "sources").mkdir(parents=True)
    src_file = data / "sources" / "sample.csv"
    src_file.write_text("k,v\na,1\n", encoding="utf-8", newline="\n")
    size = src_file.stat().st_size
    digest = hashlib.sha256(src_file.read_bytes()).hexdigest()
    with open(data / "SourceManifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["Source_ID", "File", "Source_Set", "Original_File", "Publisher", "Licence", "Bytes", "SHA256"])
        w.writerow(["SRC_DEMO_1", "sources/sample.csv", "Test", "sample.csv", "Demo", "CC0-1.0", str(size), digest])
    with open(data / "Test.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["ID", "Case_ID", "Domain", "Question", "Context", "Source_IDs"])
        w.writerow([q1, "C1", "Demo", "Q1?", "", json.dumps(["SRC_DEMO_1"])])
        w.writerow([q2, "C2", "Demo", "Q2?", "", json.dumps(["SRC_DEMO_1"])])

    with _fake_ollama() as ep:
        args = runner.parse_args(
            [
                "run",
                "--data", str(data),
                "--cache", str(tmp_path / "cache"),
                "--work", str(tmp_path / "work"),
                "--out", str(tmp_path / "out"),
                "--endpoint", ep,
                "--slots", "1",
            ]
        )

        def fake_start(a, item, header, info, slot_index):
            qid = item["id"]
            qdir = item["dir"]
            (qdir / "out").mkdir(parents=True, exist_ok=True)
            log_fh = open(qdir / "answer.log", "ab")
            log_fh.write(f"log for {qid}\n".encode("utf-8"))
            log_fh.flush()
            sh = info["run_settings_hash"][ep]
            (qdir / "out" / "predictions.json").write_text(
                json.dumps({qid: {"answer": f"Ans {qid[-1]}.", "evidence": ["SRC_DEMO_1 | sample.csv, row 1 | v is 1"]}}),
                encoding="utf-8",
            )
            (qdir / "out" / "run.jsonl").write_text(
                json.dumps({"type": "run", "settings_hash": sh, "model_digest": "d" * 64})
                + "\n"
                + json.dumps({"type": "answer", "id": qid, "status": "ok", "calls": 1, "tokens": 10, "counters": {}})
                + "\n",
                encoding="utf-8",
            )
            return _make_fake_proc(0), 1.0, log_fh

        monkeypatch.setattr(runner, "start_question", fake_start)
        monkeypatch.setattr(runner.time, "sleep", lambda _s: None)
        rc = runner.run(args)

    assert rc == 0
    assert (tmp_path / "work" / "q" / q1).is_dir()
    assert (tmp_path / "work" / "q" / q2).is_dir()
    assert (tmp_path / "out" / "logs" / f"{q1}.log").read_text(encoding="utf-8").strip() == f"log for {q1}"
    assert (tmp_path / "out" / "logs" / f"{q2}.log").read_text(encoding="utf-8").strip() == f"log for {q2}"
    preds = json.loads((tmp_path / "out" / "predictions.json").read_text(encoding="utf-8"))
    assert preds[q1]["answer"] == "Ans 1."
    assert preds[q2]["answer"] == "Ans 2."


def test_read_profile_errors_and_extract_error_tag(tmp_path: Path) -> None:
    runner = _load_runner()
    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(SystemExit):
        runner.read_profile(empty)
    bad = tmp_path / "bad.toml"
    bad.write_text("[answering]\nsql_think = true\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        runner.read_profile(bad)
    assert runner.extract_error_tag(tmp_path / "missing.log") == ""
    plain = tmp_path / "plain.log"
    plain.write_text("line 1\nline 2\n", encoding="utf-8")
    assert runner.extract_error_tag(plain) == ""
    err_log = tmp_path / "err.log"
    err_log.write_text("start\nDataError: missing source\n", encoding="utf-8")
    assert runner.extract_error_tag(err_log) == "DataError"


def test_child_env_options_and_link_fallbacks(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    args = runner.parse_args(["check", "--data", str(tmp_path / "d"), "--cache", "", "--ocr", str(tmp_path / "ocr")])
    env = runner.child_env(args, tmp_path / "d")
    assert "GENAI_SKOPJE_CACHE_DIR" not in env
    assert env["GENAI_SKOPJE_OCR_DIR"] == str((tmp_path / "ocr").resolve())

    # Windows _winapi failure -> mklink /J fallback
    called: list[list[str]] = []
    monkeypatch.setattr(runner.os, "name", "nt")
    import _winapi

    monkeypatch.setattr(_winapi, "CreateJunction", lambda *_a: (_ for _ in ()).throw(OSError("no junction")))
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **_kw: called.append(cmd))
    runner.link_sources(tmp_path / "src", tmp_path / "dst")
    assert called and called[0][:3] == ["cmd", "/c", "mklink"]

    # POSIX symlink + unlink_sources symlink path
    symlinks: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(runner.os, "name", "posix")
    monkeypatch.setattr(runner.os, "symlink", lambda t, l, target_is_directory=False: symlinks.append((t, l, target_is_directory)))
    runner.link_sources(tmp_path / "src", tmp_path / "dst")
    assert symlinks == [(str(tmp_path / "src"), str(tmp_path / "dst"), True)]

    unlinked: list[bool] = []

    class FakeSymlink:
        def is_junction(self) -> bool:
            return False

        def is_symlink(self) -> bool:
            return True

        def unlink(self) -> None:
            unlinked.append(True)

    runner.unlink_sources(FakeSymlink())
    assert unlinked == [True]


def _fast_run_python(code: str, cli_args: list[str], env: dict[str, str], cwd: str):
    class Res:
        def __init__(self, rc: int, stdout: str, stderr: str = "") -> None:
            self.returncode = rc
            self.stdout = stdout
            self.stderr = stderr

    if "imports ok" in code:
        return Res(0, "imports ok\n")
    if "ocr_ready" in code:
        if "GENAI_SKOPJE_OCR_DIR" in env:
            return Res(0, "ocr ready 1234567890ab ocr_dir=/ocr\n")
        return Res(0, "ocr NOT READY  ocr_dir=<empty>\n")
    return Res(0, "d07e84ba47fb30a735fa934f7fbbf098685a0b3191f5221a665ee4dd377ad9a9\n{'sql_think': True}\n")


def test_check_failure_paths_and_edge_cases(tmp_path: Path, monkeypatch, capsys) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "run_python", _fast_run_python)
    data = tmp_path / "data"
    qids = _make_mini_data(data)

    # 1) --head mismatch + non-git dir + custom profile (no --profile-hash) + unreachable server
    #    + cache/work/out inside data (must NOT be created!) -> all fail paths exercised
    non_git = tmp_path / "non_git"
    non_git.mkdir()
    custom_prof = tmp_path / "custom.toml"
    custom_prof.write_text(PROFILE_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    args = runner.parse_args(
        [
            "check",
            "--worktree", str(non_git),
            "--profile", str(custom_prof),
            "--data", str(data),
            "--cache", str(data / "cache_inside"),
            "--work", str(data / "work_inside"),
            "--out", str(data / "out_inside"),
            "--endpoint", "http://127.0.0.1:1",
            "--head", "0" * 40,
        ]
    )
    ok, info = runner.check(args)
    assert ok is False
    assert info["commit"] == "unknown"
    assert not (data / "cache_inside").exists()
    assert not (data / "work_inside").exists()
    txt = capsys.readouterr().out
    assert "cache folder is inside the data folder" in txt
    assert "work folder is inside the data folder" in txt
    assert "output folder is inside the data folder" in txt
    assert "does not answer" in txt

    # 2) Non-git without --head + explicit valid --profile-hash + --ocr + --ids + partial GPU with --allow-cpu
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text("\n".join(qids) + "\n", encoding="utf-8")
    with _fake_ollama(size=2000, size_vram=0) as ep1, _fake_ollama(size=2000, size_vram=1000) as ep2:
        args2 = runner.parse_args(
            [
                "check",
                "--worktree", str(non_git),
                "--profile", str(custom_prof),
                "--profile-hash", runner.DEFAULT_PROFILE_HASH,
                "--data", str(data),
                "--cache", str(tmp_path / "c2"),
                "--work", str(tmp_path / "w2"),
                "--out", str(tmp_path / "o2"),
                "--ids", str(ids_file),
                "--ocr", str(tmp_path / "ocr_dir"),
                "--endpoint", ep1,
                "--endpoint", ep2,
                "--allow-cpu",
            ]
        )
        ok2, info2 = runner.check(args2)
        assert ok2 is True
        assert info2["ids_sha256"]
        assert info2["gpu_share_percent"][ep1] == 0
        assert info2["gpu_share_percent"][ep2] == 50

    # 3) generate_error + ps_empty + different versions across endpoints + bad data dir
    with _fake_ollama(version="0.40.16", generate_error=True) as ep_err, _fake_ollama(version="0.40.15") as ep_diff:
        args3 = runner.parse_args(
            [
                "check",
                "--worktree", str(non_git),
                "--data", str(tmp_path / "no_such_data"),
                "--cache", str(tmp_path / "c3"),
                "--work", str(tmp_path / "w3"),
                "--out", str(tmp_path / "o3"),
                "--endpoint", ep_err,
                "--endpoint", ep_diff,
            ]
        )
        ok3, _ = runner.check(args3)
        assert ok3 is False
        txt3 = (tmp_path / "w3" / "check.txt").read_text(encoding="utf-8")
        assert "different versions" in txt3
        assert "loading qwen35-lora015:q8_0 failed" in txt3
        assert "data folder check failed" in txt3

    with _fake_ollama(ps_empty=True) as ep_empty:
        args4 = runner.parse_args(
            [
                "check",
                "--worktree", str(non_git),
                "--data", str(data),
                "--cache", str(tmp_path / "c4"),
                "--work", str(tmp_path / "w4"),
                "--out", str(tmp_path / "o4"),
                "--endpoint", ep_empty,
                "--allow-cpu",
            ]
        )
        ok4, _ = runner.check(args4)
        assert ok4 is False


def test_start_question_and_run_control_paths(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "run_python", _fast_run_python)
    monkeypatch.setattr(runner, "_git_info", lambda _wt: ("a" * 40, "", True, ""))
    data = tmp_path / "data"
    qids = _make_mini_data(data)

    # 1) run() exits 1 immediately if check fails
    args_fail = runner.parse_args(
        ["run", "--data", str(data), "--cache", str(tmp_path / "c0"), "--work", str(tmp_path / "w0"),
         "--out", str(tmp_path / "o0"), "--endpoint", "http://127.0.0.1:1"]
    )
    assert runner.run(args_fail) == runner.EXIT_CHECK_FAILED

    # 2) start_question prepares per-question files, config, link, and spawns Popen
    spawned: list[list[str]] = []

    def fake_popen(cmd, **_kw):
        spawned.append(cmd)
        return _make_fake_proc(0)

    with monkeypatch.context() as mp:
        mp.setattr(runner.subprocess, "Popen", fake_popen)
        header, rows = runner.read_test(data)
        qdir = tmp_path / "w_start" / "q" / runner.question_key(qids[0])
        args_sq = runner.parse_args(
            ["run", "--data", str(data), "--cache", str(tmp_path / "c_sq"), "--work", str(tmp_path / "w_sq"),
             "--out", str(tmp_path / "o_sq"), "--endpoint", "http://127.0.0.1:11434"]
        )
        proc, _t0, log_fh = runner.start_question(args_sq, {"id": qids[0], "row": rows[0], "dir": qdir}, header, {}, 0)
        log_fh.close()
        # Second call when qdata/sources link already exists
        proc2, _t1, log_fh2 = runner.start_question(args_sq, {"id": qids[0], "row": rows[0], "dir": qdir}, header, {}, 0)
        log_fh2.close()
    assert proc.returncode == 0 and proc2.returncode == 0
    assert spawned and "genai_skopje" in spawned[0]
    assert (qdir / "config.local.toml").is_file()
    assert (qdir / "data" / "Test.csv").is_file()
    runner.unlink_all(tmp_path / "w_sq")
    runner.unlink_sources(qdir / "data" / "sources")

    # 3) Shared-source waiting + multi-poll + time limit + low disk + KeyboardInterrupt
    with _fake_ollama() as ep:
        # 3a) Shared source waiting (slots=2, 2 questions sharing SRC_DEMO_1) + poll returning None once
        class PollOnce:
            def __init__(self) -> None:
                self.n = 0
                self.returncode = 0

            def poll(self):
                self.n += 1
                return None if self.n == 1 else 0

            def terminate(self) -> None:
                return

            def wait(self, timeout: float | None = None) -> int:
                return 0

        def start_poll_once(a, item, hdr, info, slot_idx):
            qd = item["dir"]
            (qd / "out").mkdir(parents=True, exist_ok=True)
            lf = open(qd / "answer.log", "ab")
            sh = info["run_settings_hash"][ep]
            qid = item["id"]
            (qd / "out" / "predictions.json").write_text(
                json.dumps({qid: {"answer": "OK.", "evidence": ["SRC_DEMO_1 | sample.csv, row 1 | v is 1"]}}),
                encoding="utf-8",
            )
            (qd / "out" / "run.jsonl").write_text(
                json.dumps({"type": "run", "settings_hash": sh, "model_digest": "d" * 64})
                + "\n"
                + json.dumps({"type": "answer", "id": qid, "status": "ok", "calls": 1, "tokens": 5, "counters": {}})
                + "\n",
                encoding="utf-8",
            )
            return PollOnce(), 1.0, lf

        monkeypatch.setattr(runner, "start_question", start_poll_once)
        monkeypatch.setattr(runner.time, "sleep", lambda _s: None)
        args_wait = runner.parse_args(
            ["run", "--data", str(data), "--cache", str(tmp_path / "cw"), "--work", str(tmp_path / "ww"),
             "--out", str(tmp_path / "ow"), "--endpoint", ep, "--slots", "2"]
        )
        assert runner.run(args_wait) == 0

        # 3b) Time limit kills running process -> stopped="time limit" -> EXIT_ERROR (2)
        class SlowKillable:
            def __init__(self) -> None:
                self.terminated = False
                self.returncode = -15

            def poll(self):
                return self.returncode if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

        def start_slow(a, item, hdr, info, slot_idx):
            qd = item["dir"]
            (qd / "out").mkdir(parents=True, exist_ok=True)
            return SlowKillable(), 1.0, open(qd / "answer.log", "ab")

        clock = [1000.0]

        def advancing_time() -> float:
            clock[0] += 10.0
            return clock[0]

        monkeypatch.setattr(runner, "start_question", start_slow)
        monkeypatch.setattr(runner.time, "time", advancing_time)
        args_tl = runner.parse_args(
            ["run", "--data", str(data), "--cache", str(tmp_path / "ctl"), "--work", str(tmp_path / "wtl"),
             "--out", str(tmp_path / "otl"), "--endpoint", ep, "--slots", "1", "--hours", "0.001"]
        )
        assert runner.run(args_tl) == runner.EXIT_ERROR
        meta_tl = json.loads((tmp_path / "wtl" / "run-meta.json").read_text(encoding="utf-8"))
        assert meta_tl["stopped"] == "time limit"

        # 3c) Low disk stops cleanly
        monkeypatch.setattr(runner.time, "time", lambda: 1000.0)
        monkeypatch.setattr(runner.shutil, "disk_usage", lambda _p: type("U", (), {"free": 100})())
        args_dk = runner.parse_args(
            ["run", "--data", str(data), "--cache", str(tmp_path / "cdk"), "--work", str(tmp_path / "wdk"),
             "--out", str(tmp_path / "odk"), "--endpoint", ep, "--slots", "1", "--hours", "0"]
        )
        assert runner.run(args_dk) == runner.EXIT_ERROR
        meta_dk = json.loads((tmp_path / "wdk" / "run-meta.json").read_text(encoding="utf-8"))
        assert meta_dk["stopped"] == "disk"

        # 3d) KeyboardInterrupt terminates and handles TimeoutExpired on wait
        monkeypatch.setattr(runner.shutil, "disk_usage", lambda _p: type("U", (), {"free": 100 * 10**9})())

        class HungProc:
            returncode = None

            def poll(self):
                return None

            def terminate(self) -> None:
                return

            def wait(self, timeout: float | None = None):
                raise runner.subprocess.TimeoutExpired("cmd", timeout or 1)

            def kill(self) -> None:
                return

        def start_hung(a, item, hdr, info, slot_idx):
            qd = item["dir"]
            (qd / "out").mkdir(parents=True, exist_ok=True)
            return HungProc(), 1.0, open(qd / "answer.log", "ab")

        def raise_kb(_s):
            raise KeyboardInterrupt

        monkeypatch.setattr(runner, "start_question", start_hung)
        monkeypatch.setattr(runner.time, "sleep", raise_kb)
        args_kb = runner.parse_args(
            ["run", "--data", str(data), "--cache", str(tmp_path / "ckb"), "--work", str(tmp_path / "wkb"),
             "--out", str(tmp_path / "okb"), "--endpoint", ep, "--slots", "1", "--hours", "0"]
        )
        assert runner.run(args_kb) == runner.EXIT_ERROR
        meta_kb = json.loads((tmp_path / "wkb" / "run-meta.json").read_text(encoding="utf-8"))
        assert meta_kb["stopped"] == "interrupted"


def test_merge_routes_budget_overrun_errors_and_main_dispatch(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    # path_of all branches
    assert runner.path_of({}) == ("legacy", "", "")
    assert runner.path_of({"family_route": 1, "family_name": ["gtfs"]}) == ("family", "gtfs", "")
    assert runner.path_of({"family_route": 0, "family_name": ["tables"], "family_fallback": ["empty"]}) == (
        "legacy_after_family", "tables", "empty"
    )

    data = tmp_path / "data"
    qids = _make_mini_data(data)
    work = tmp_path / "work"
    out = tmp_path / "out"
    work.mkdir()
    sh = "b" * 64
    # run_settings_hash as string + check.txt present + times.jsonl with blank line
    (work / "run-meta.json").write_text(json.dumps({"run_settings_hash": sh}), encoding="utf-8")
    (work / "check.txt").write_text("CHECK OK\n", encoding="utf-8")
    (work / "times.jsonl").write_text(
        "\n" + json.dumps({"id": qids[0], "start": 0.0, "end": 1.0, "seconds": 1.0, "rc": 0}) + "\n",
        encoding="utf-8",
    )
    # q1: budget overrun (16 calls > 15) + blank line in run.jsonl + answer.log present
    q1_dir = work / "q" / runner.question_key(qids[0])
    (q1_dir / "out").mkdir(parents=True)
    (q1_dir / "answer.log").write_text("ok\n", encoding="utf-8")
    (q1_dir / "out" / "predictions.json").write_text(
        json.dumps({qids[0]: {"answer": "Over budget.", "evidence": ["SRC_DEMO_1 | sample.csv, row 1 | v is 1"]}}),
        encoding="utf-8",
    )
    (q1_dir / "out" / "run.jsonl").write_text(
        "\n"
        + json.dumps({"type": "run", "settings_hash": sh, "model_digest": "d" * 64})
        + "\n"
        + json.dumps({"type": "answer", "id": qids[0], "status": "ok", "calls": 16, "tokens": 100, "counters": {}})
        + "\n",
        encoding="utf-8",
    )
    # q2: corrupted predictions.json -> fallback
    q2_dir = work / "q" / runner.question_key(qids[1])
    (q2_dir / "out").mkdir(parents=True)
    (q2_dir / "out" / "predictions.json").write_text("{broken json", encoding="utf-8")

    args = runner.parse_args(["merge", "--data", str(data), "--work", str(work), "--out", str(out)])
    assert runner.merge(args) == runner.EXIT_ERROR
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["over_15_calls_or_12000_tokens"] == [qids[0]]
    assert summary["fallback_ids"] == [qids[1]]
    assert (out / "check.txt").is_file()

    # predictions.json valid dict without qid + write-submission failure + empty Test.csv
    (q1_dir / "out" / "predictions.json").write_text(json.dumps({"other": {}}), encoding="utf-8")
    monkeypatch.setattr(runner, "_write_and_validate_submission", lambda *_a: (False, "full", "validation failed"))
    assert runner.merge(args) == runner.EXIT_ERROR

    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    (empty_data / "Test.csv").write_text("ID,Case_ID,Domain,Question,Context,Source_IDs\n", encoding="utf-8")
    (empty_data / "SourceManifest.csv").write_text(
        "Source_ID,File,Source_Set,Original_File,Publisher,Licence,Bytes,SHA256\n", encoding="utf-8"
    )
    w_empty = tmp_path / "w_empty"
    w_empty.mkdir()
    args_empty = runner.parse_args(["merge", "--data", str(empty_data), "--work", str(w_empty), "--out", str(tmp_path / "o_empty")])
    assert runner.merge(args_empty) == runner.EXIT_ERROR

    # parse_args extra validations
    with pytest.raises(SystemExit):
        runner.parse_args(["check", "--data", "d", "--runtime-version", "  "])
    with pytest.raises(SystemExit):
        runner.parse_args(["run", "--data", "d", "--hours", "-1"])

    # main() dispatch
    monkeypatch.setattr(runner, "check", lambda _a: (True, {}))
    assert runner.main(["check", "--data", str(data)]) == runner.EXIT_OK
    monkeypatch.setattr(runner, "check", lambda _a: (False, {}))
    assert runner.main(["check", "--data", str(data)]) == runner.EXIT_CHECK_FAILED
    monkeypatch.setattr(runner, "run", lambda _a: runner.EXIT_FALLBACK)
    assert runner.main(["run", "--data", str(data)]) == runner.EXIT_FALLBACK
    monkeypatch.setattr(runner, "merge", lambda _a: runner.EXIT_OK)
    assert runner.main(["merge", "--data", str(data)]) == runner.EXIT_OK


def test_check_refuses_dirty_git_worktree_even_without_head(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "run_python", _fast_run_python)
    data = tmp_path / "data"
    _make_mini_data(data)
    with _fake_ollama() as ep:
        args = runner.parse_args(
            [
                "check",
                "--data", str(data),
                "--cache", str(tmp_path / "c1"),
                "--work", str(tmp_path / "w1"),
                "--out", str(tmp_path / "o1"),
                "--endpoint", ep,
            ]
        )
        # Dirty git worktree WITHOUT --head MUST FAIL
        monkeypatch.setattr(runner, "_git_info", lambda _wt: ("a" * 40, " M scripts/run_submission.py", True, ""))
        ok_dirty, _ = runner.check(args)
        assert ok_dirty is False
        txt = (tmp_path / "w1" / "check.txt").read_text(encoding="utf-8")
        assert "FAIL worktree has changes" in txt

        # Clean git worktree WITHOUT --head passes
        monkeypatch.setattr(runner, "_git_info", lambda _wt: ("a" * 40, "", True, ""))
        ok_clean, _ = runner.check(args)
        assert ok_clean is True

        # Matching --head with clean git worktree passes
        args_head = runner.parse_args(
            [
                "check",
                "--data", str(data),
                "--cache", str(tmp_path / "c2"),
                "--work", str(tmp_path / "w2"),
                "--out", str(tmp_path / "o2"),
                "--endpoint", ep,
                "--head", "a" * 40,
            ]
        )
        ok_head, _ = runner.check(args_head)
        assert ok_head is True


def test_fix7_minor_guards(tmp_path: Path, monkeypatch, capsys) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "run_python", _fast_run_python)
    monkeypatch.setattr(runner, "_git_info", lambda _wt: ("a" * 40, "", True, ""))
    data = tmp_path / "data"
    qids = _make_mini_data(data)

    # 1) .gitignore ignores default output/work/cache folders
    gitignore = (REPO / ".gitignore").read_text(encoding="utf-8")
    for entry in ("submission_out/", "submission_work/", "submission_cache/"):
        assert entry in gitignore

    # 2) Cache/work inside --data are NOT created on disk
    with _fake_ollama() as ep:
        args_in = runner.parse_args(
            [
                "check",
                "--data", str(data),
                "--cache", str(data / "bad_cache"),
                "--work", str(data / "bad_work"),
                "--out", str(data / "bad_out"),
                "--endpoint", ep,
            ]
        )
        ok_in, _ = runner.check(args_in)
        assert ok_in is False
        assert not (data / "bad_cache").exists()
        assert not (data / "bad_work").exists()
        assert not (data / "bad_out").exists()

        # 3) Same byte size, wrong SHA256 fails check()
        (data / "sources" / "sample.csv").write_text("k,v\na,2\n", encoding="utf-8", newline="\n")
        args_sha = runner.parse_args(
            [
                "check",
                "--data", str(data),
                "--cache", str(tmp_path / "c_sha"),
                "--work", str(tmp_path / "w_sha"),
                "--out", str(tmp_path / "o_sha"),
                "--endpoint", ep,
            ]
        )
        ok_sha, _ = runner.check(args_sha)
        assert ok_sha is False
        assert "wrong ['SRC_DEMO_1']" in (tmp_path / "w_sha" / "check.txt").read_text(encoding="utf-8")
        # Restore valid content
        (data / "sources" / "sample.csv").write_text("k,v\na,1\n", encoding="utf-8", newline="\n")

        # 4) Unexpected exception in run() still terminates child processes in finally
        terminated: list[bool] = []
        killed_hard: list[bool] = []

        class StubbornProc:
            returncode = None

            def poll(self):
                return None

            def terminate(self) -> None:
                terminated.append(True)

            def wait(self, timeout: float | None = None):
                raise runner.subprocess.TimeoutExpired("cmd", timeout or 1)

            def kill(self) -> None:
                killed_hard.append(True)

        log_handles: list = []

        def start_stubborn(a, item, hdr, info, slot_idx):
            qd = item["dir"]
            (qd / "out").mkdir(parents=True, exist_ok=True)
            fh = open(qd / "answer.log", "ab")
            log_handles.append(fh)
            return StubbornProc(), 1.0, fh

        monkeypatch.setattr(runner, "start_question", start_stubborn)
        monkeypatch.setattr(runner.time, "sleep", lambda _s: (_ for _ in ()).throw(RuntimeError("boom")))
        args_exc = runner.parse_args(
            [
                "run",
                "--data", str(data),
                "--cache", str(tmp_path / "c_exc"),
                "--work", str(tmp_path / "w_exc"),
                "--out", str(tmp_path / "o_exc"),
                "--endpoint", ep,
                "--slots", "1",
            ]
        )
        with pytest.raises(RuntimeError, match="boom"):
            runner.run(args_exc)
        assert terminated == [True]
        assert killed_hard == [True]
        assert log_handles and log_handles[0].closed

    # 5) Empty tokens with int calls does NOT raise TypeError; budget overrun prevents Submission.md
    work = tmp_path / "w_bud"
    out = tmp_path / "o_bud"
    work.mkdir()
    sh = "c" * 64
    (work / "run-meta.json").write_text(json.dumps({"run_settings_hash": { "http://127.0.0.1:11434": sh }}), encoding="utf-8")
    for idx, qid in enumerate(qids):
        qout = work / "q" / runner.question_key(qid) / "out"
        qout.mkdir(parents=True)
        (qout / "predictions.json").write_text(
            json.dumps({qid: {"answer": f"A{idx}.", "evidence": ["SRC_DEMO_1 | sample.csv, row 1 | v is 1"]}}),
            encoding="utf-8",
        )
        # q1 has calls=2 and NO tokens (empty string in table); q2 has tokens=13000 (over budget)
        ans_ev = (
            {"type": "answer", "id": qid, "status": "ok", "calls": 2, "counters": {}}
            if idx == 0
            else {"type": "answer", "id": qid, "status": "ok", "calls": 3, "tokens": 13000, "counters": {}}
        )
        (qout / "run.jsonl").write_text(
            json.dumps({"type": "run", "settings_hash": sh, "model_digest": "d" * 64})
            + "\n"
            + json.dumps(ans_ev)
            + "\n",
            encoding="utf-8",
        )
    args_bud = runner.parse_args(["merge", "--data", str(data), "--work", str(work), "--out", str(out)])
    assert runner.merge(args_bud) == runner.EXIT_ERROR
    assert not (out / "Submission.md").exists()
    summary_bud = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary_bud["submission_ok"] is False
    assert summary_bud["over_15_calls_or_12000_tokens"] == [qids[1]]
    _ = capsys.readouterr()


def test_docs_reproduction_links_and_cleanliness() -> None:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    modeli = (REPO / "MODELI.md").read_text(encoding="utf-8")
    repro = (REPO / "REPRODUKCIJA.md").read_text(encoding="utf-8")

    for doc_name in ("README.md", "MODELI.md", "REPRODUKCIJA.md"):
        assert b"\r" not in (REPO / doc_name).read_bytes(), f"CRLF in {doc_name}"

    assert "REPRODUKCIJA.md" in readme
    assert "MODELI.md" in readme
    assert not re.search(r"\bexp/[a-z0-9_-]+", modeli)
    assert not re.search(r"\b[a-z0-9_-]+/paket\b", repro)
    assert "--no-mtp" not in modeli
    runtime_sec = repro.split("### Observed CPU Runtime per Question", 1)[1].split("\n---\n", 1)[0]
    assert "Test" not in runtime_sec
    assert "600 questions" in runtime_sec
    assert "estimate" in runtime_sec.lower()
    assert "24" in runtime_sec


def test_git_info_ignores_untracked_folders_but_catches_tracked_edits(tmp_path: Path, monkeypatch) -> None:
    runner = _load_runner()
    fake_wt = tmp_path / "wt"
    (fake_wt / ".git").mkdir(parents=True)
    seen_cmds: list[list[str]] = []

    class Res:
        def __init__(self, stdout: str) -> None:
            self.returncode = 0
            self.stdout = stdout

    def fake_run(cmd, **_kw):
        seen_cmds.append(list(cmd))
        if "rev-parse" in cmd:
            return Res("a" * 40 + "\n")
        return Res("")

    with monkeypatch.context() as mp:
        mp.setattr(runner.subprocess, "run", fake_run)
        head, status, is_git, git_err = runner._git_info(fake_wt)
    assert is_git is True and head == "a" * 40 and status == "" and git_err == ""
    status_cmd = next(c for c in seen_cmds if "status" in c)
    assert "--untracked-files=no" in status_cmd


def test_check_head_without_git_explains_archive_and_docs_cover_archive(tmp_path: Path, monkeypatch, capsys) -> None:
    runner = _load_runner()
    monkeypatch.setattr(runner, "run_python", _fast_run_python)
    data = tmp_path / "data"
    _make_mini_data(data)
    archive_dir = tmp_path / "archive_copy"
    archive_dir.mkdir()
    with _fake_ollama() as ep:
        args_with_head = runner.parse_args(
            [
                "check",
                "--worktree", str(archive_dir),
                "--data", str(data),
                "--cache", str(tmp_path / "c1"),
                "--work", str(tmp_path / "w1"),
                "--out", str(tmp_path / "o1"),
                "--endpoint", ep,
                "--head", "b" * 40,
            ]
        )
        ok, _ = runner.check(args_with_head)
        assert ok is False
        out_txt = (tmp_path / "w1" / "check.txt").read_text(encoding="utf-8")
        assert "no .git" in out_txt and "omit --head" in out_txt

        args_no_head = runner.parse_args(
            [
                "check",
                "--worktree", str(archive_dir),
                "--data", str(data),
                "--cache", str(tmp_path / "c2"),
                "--work", str(tmp_path / "w2"),
                "--out", str(tmp_path / "o2"),
                "--endpoint", ep,
            ]
        )
        ok2, _ = runner.check(args_no_head)
        assert ok2 is True

    repro = (REPO / "REPRODUKCIJA.md").read_text(encoding="utf-8")
    assert "omit `--head`" in repro or "without `--head`" in repro
    assert "git rev-parse HEAD" not in repro
    assert not re.search(r"\b[0-9a-f]{40}\b", repro)
    _ = capsys.readouterr()


def test_fix4_missing_git_binary_many_fallbacks_budget_boundaries_and_file_strip(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    runner = _load_runner()
    assert runner.EXIT_MANY_FALLBACKS == 4
    monkeypatch.setattr(runner, "run_python", _fast_run_python)

    # 1) .git exists but git binary is missing from PATH -> clear message, no traceback
    fake_wt = tmp_path / "wt_nogit"
    (fake_wt / ".git").mkdir(parents=True)
    data = tmp_path / "data"
    _make_mini_data(data)
    with monkeypatch.context() as mp:
        mp.setattr(runner.subprocess, "run", lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError("git")))
        with _fake_ollama() as ep:
            args_ng = runner.parse_args(
                [
                    "check",
                    "--worktree", str(fake_wt),
                    "--data", str(data),
                    "--cache", str(tmp_path / "c_ng"),
                    "--work", str(tmp_path / "w_ng"),
                    "--out", str(tmp_path / "o_ng"),
                    "--endpoint", ep,
                ]
            )
            ok_ng, _ = runner.check(args_ng)
    assert ok_ng is False
    txt_ng = (tmp_path / "w_ng" / "check.txt").read_text(encoding="utf-8")
    assert "git" in txt_ng.lower() and "FAIL " in txt_ng

    # 2) Leading/trailing spaces in manifest File column are stripped cleanly
    m_path = data / "SourceManifest.csv"
    m_text = m_path.read_text(encoding="utf-8").replace("sources/sample.csv", "  sources/sample.csv  ")
    m_path.write_text(m_text, encoding="utf-8", newline="\n")
    with _fake_ollama() as ep:
        args_sp = runner.parse_args(
            [
                "check",
                "--worktree", str(tmp_path / "no_git_ok"),
                "--data", str(data),
                "--cache", str(tmp_path / "c_sp"),
                "--work", str(tmp_path / "w_sp"),
                "--out", str(tmp_path / "o_sp"),
                "--endpoint", ep,
            ]
        )
        ok_sp, _ = runner.check(args_sp)
    assert ok_sp is True

    # 3) Budget exact boundaries: (15, 12000) OK; (16, 12000) and (15, 12001) FAIL with no Submission.md
    for calls, tokens, expect_ok in ((15, 12000, True), (16, 12000, False), (15, 12001, False)):
        d_b = tmp_path / f"d_{calls}_{tokens}"
        qids_b = _make_mini_data(d_b)
        w_b = tmp_path / f"w_{calls}_{tokens}"
        o_b = tmp_path / f"o_{calls}_{tokens}"
        w_b.mkdir()
        sh = "e" * 64
        (w_b / "run-meta.json").write_text(json.dumps({"run_settings_hash": {"ep": sh}}), encoding="utf-8")
        for idx, qid in enumerate(qids_b):
            qout = w_b / "q" / runner.question_key(qid) / "out"
            qout.mkdir(parents=True)
            (qout / "predictions.json").write_text(
                json.dumps({qid: {"answer": f"Ans {idx}.", "evidence": ["SRC_DEMO_1 | sample.csv, row 1 | v is 1"]}}),
                encoding="utf-8",
            )
            c_val, t_val = (calls, tokens) if idx == 0 else (1, 10)
            (qout / "run.jsonl").write_text(
                json.dumps({"type": "run", "settings_hash": sh, "model_digest": "d" * 64})
                + "\n"
                + json.dumps({"type": "answer", "id": qid, "status": "ok", "calls": c_val, "tokens": t_val, "counters": {}})
                + "\n",
                encoding="utf-8",
            )
        args_b = runner.parse_args(["merge", "--data", str(d_b), "--work", str(w_b), "--out", str(o_b)])
        rc_b = runner.merge(args_b)
        if expect_ok:
            assert rc_b == runner.EXIT_OK
            assert (o_b / "Submission.md").is_file()
        else:
            assert rc_b == runner.EXIT_ERROR
            assert not (o_b / "Submission.md").exists()

    # 4) Fallback share threshold: 1/5 (20%) -> EXIT_FALLBACK (3); 2/5 (40% > 20%) -> EXIT_MANY_FALLBACKS (4) + warning
    d5 = tmp_path / "d5"
    (d5 / "sources").mkdir(parents=True)
    sf = d5 / "sources" / "sample.csv"
    sf.write_text("k,v\na,1\n", encoding="utf-8", newline="\n")
    s_bytes = sf.stat().st_size
    s_sha = hashlib.sha256(sf.read_bytes()).hexdigest()
    with open(d5 / "SourceManifest.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["Source_ID", "File", "Source_Set", "Original_File", "Publisher", "Licence", "Bytes", "SHA256"])
        w.writerow(["SRC_DEMO_1", "sources/sample.csv", "Test", "sample.csv", "Demo", "CC0-1.0", str(s_bytes), s_sha])
    q5 = [f"0000000{i}-0000-0000-0000-00000000000{i}" for i in range(1, 6)]
    with open(d5 / "Test.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["ID", "Case_ID", "Domain", "Question", "Context", "Source_IDs"])
        for idx, qid in enumerate(q5, start=1):
            w.writerow([qid, f"C{idx}", "Demo", f"Q{idx}?", "", json.dumps(["SRC_DEMO_1"])])

    # The threshold is MAX_FALLBACK_SHARE: exactly on it -> 3, above it -> 4 (also with another value of the constant).
    cases = (
        (1, runner.EXIT_FALLBACK, 0.20),
        (2, runner.EXIT_MANY_FALLBACKS, 0.20),
        (2, runner.EXIT_FALLBACK, 0.40),
        (3, runner.EXIT_MANY_FALLBACKS, 0.40),
    )
    for case_no, (n_fallbacks, expected_rc, share) in enumerate(cases):
        monkeypatch.setattr(runner, "MAX_FALLBACK_SHARE", share)
        w5 = tmp_path / f"w5_{case_no}"
        o5 = tmp_path / f"o5_{case_no}"
        w5.mkdir()
        sh = "f" * 64
        (w5 / "run-meta.json").write_text(json.dumps({"run_settings_hash": {"ep": sh}}), encoding="utf-8")
        for qid in q5[n_fallbacks:]:
            qout = w5 / "q" / runner.question_key(qid) / "out"
            qout.mkdir(parents=True)
            (qout / "predictions.json").write_text(
                json.dumps({qid: {"answer": "OK.", "evidence": ["SRC_DEMO_1 | sample.csv, row 1 | v is 1"]}}),
                encoding="utf-8",
            )
            (qout / "run.jsonl").write_text(
                json.dumps({"type": "run", "settings_hash": sh, "model_digest": "d" * 64})
                + "\n"
                + json.dumps({"type": "answer", "id": qid, "status": "ok", "calls": 1, "tokens": 10, "counters": {}})
                + "\n",
                encoding="utf-8",
            )
        capsys.readouterr()
        args5 = runner.parse_args(["merge", "--data", str(d5), "--work", str(w5), "--out", str(o5)])
        rc5 = runner.merge(args5)
        out5 = capsys.readouterr().out
        assert rc5 == expected_rc
        assert (o5 / "Submission.md").is_file()
        assert check_submission((o5 / "Submission.md").read_text(encoding="utf-8"), q5, {"SRC_DEMO_1"}) == []
        if expected_rc == runner.EXIT_MANY_FALLBACKS:
            assert "server" in out5.lower() and f"{share:.0%}" in out5


def test_imports_check_does_not_need_onnxruntime() -> None:
    runner = _load_runner()
    # Text line: the check's import test must not name the optional runtime packages.
    for name in ("onnxruntime", "protobuf", "flatbuffers"):
        assert name not in runner.IMPORTS_CODE
    # Real line: run the code with those packages made unimportable.
    blocker = "import sys\nfor n in ('onnxruntime', 'google.protobuf', 'flatbuffers'): sys.modules[n] = None\n"
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    proc = subprocess.run(
        [sys.executable, "-c", blocker + runner.IMPORTS_CODE],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "imports ok" in proc.stdout


def test_reproduction_guide_powershell_blocks_have_no_backslash_continuation() -> None:
    text = (REPO / "REPRODUKCIJA.md").read_text(encoding="utf-8")
    bad: list[str] = []
    in_ps = False
    for no, line in enumerate(text.splitlines(), start=1):
        fence = line.strip()
        if fence.startswith("```"):
            in_ps = fence == "```powershell"
            continue
        if in_ps and line.rstrip().endswith("\\"):
            bad.append(f"line {no}: {line}")
    assert bad == []
