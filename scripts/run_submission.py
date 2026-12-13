"""End-to-end submission runner: produces a validated Submission.md from a challenge data folder.

Usage (from the repository root, using the repository's Python 3.12 virtual environment):
  python -X utf8 scripts/run_submission.py check --data DATA [--allow-cpu]
  python -X utf8 scripts/run_submission.py run   --data DATA --out OUT [--allow-cpu] [--slots 1] [--hours 24]
  python -X utf8 scripts/run_submission.py merge --data DATA --work WORK --out OUT

Each question runs in its own isolated subprocess (`python -m genai_skopje answer --test`) with a
single-row Test.csv and a read-only link to DATA/sources so the run is resumable, bounded in memory,
and safe to interrupt and restart. Questions sharing a source wait until the first builds the cache.
Once all requested questions are answered, `python -m genai_skopje write-submission` writes and
validates OUT/Submission.md.

Nothing here prints or logs question text or answer text: only IDs, counts, and status codes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

DEFAULT_PROFILE_REL = Path("profiles") / "submission.toml"
DEFAULT_PROFILE_HASH = "d07e84ba47fb30a735fa934f7fbbf098685a0b3191f5221a665ee4dd377ad9a9"
PINNED_RUNTIME_VERSION = "0.40.16"
MAX_CALLS = 15
MAX_TOKENS = 12000
MAX_RETRIES = 1
FALLBACK_ANSWER = "This system could not produce a supported answer from the supplied sources."
EXIT_OK = 0
EXIT_CHECK_FAILED = 1
EXIT_ERROR = 2
EXIT_FALLBACK = 3
EXIT_MANY_FALLBACKS = 4
MAX_FALLBACK_SHARE = 0.20
TIMEOUT_S = 1800
MIN_FREE_GB = 2.0
_ERR_TAG_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Interrupt|Exit)|Error)\b")

HASH_CODE = r"""
import sys
from pathlib import Path
from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import load_prompts
cfg = Path(sys.argv[1])
s = load_run_settings(cfg)
a = s.answering
print(s.run_hash(load_prompts().hashes))
flags = (
    "family_gtfs", "family_trees", "family_ifc", "family_records", "family_linked", "family_tables",
    "family_value_guard", "family_program_answer", "sql_think", "trace",
)
print(
    {k: getattr(a, k, "n/a") for k in flags},
    "max_calls", s.max_calls,
    "question_max_calls", s.question_max_calls,
    "model", s.model.name,
)
"""

IMPORTS_CODE = (
    "import genai_skopje.cli, numpy, pypdfium2, PIL, pypdf, zoneinfo; "
    "zoneinfo.ZoneInfo('Europe/Dublin'); print('imports ok')"
)

OCR_CODE = r"""
import sys
from pathlib import Path
from genai_skopje.config import load_reader_settings
from genai_skopje.readers.ocrengine import ocr_ready
r = load_reader_settings(Path(sys.argv[1]))
print(
    "ocr",
    "ready" if ocr_ready(r) else "NOT READY",
    r.ocr_models_sha256[:12],
    "ocr_dir=" + (r.ocr_models_dir or "<empty>"),
)
"""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def question_key(qid: str) -> str:
    """Collision-free, filesystem-safe directory/log key derived from the full question ID."""
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", qid):
        return qid
    return hashlib.sha256(qid.encode("utf-8")).hexdigest()


def read_profile(path: Path) -> tuple[str, str, str]:
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines:
        raise SystemExit(f"{path}: profile is empty")
    first = lines[0].split()
    if len(first) != 3 or first[0] != "#model":
        raise SystemExit(f"{path}: the first line must be '#model NAME DIGEST'")
    return text, first[1], first[2]


def normalize_profile_toml(profile_text: str, *, force_trace_false: bool = False) -> str:
    """Return valid TOML for a profile with or without an explicit [answering] header."""
    has_answering = bool(re.search(r"^\s*\[answering\]\s*$", profile_text, flags=re.MULTILINE))
    if not has_answering:
        prefix = "[answering]\ntrace = false\n" if force_trace_false else "[answering]\n"
        return prefix + profile_text
    if not force_trace_false:
        return profile_text
    if re.search(r"^\s*trace\s*=", profile_text, flags=re.MULTILINE):
        return re.sub(r"^\s*trace\s*=.*$", "trace = false", profile_text, count=1, flags=re.MULTILINE)
    return re.sub(r"^(\s*\[answering\]\s*)$", r"\1\ntrace = false", profile_text, count=1, flags=re.MULTILINE)


def read_ids_file(path: Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def read_test(data: Path) -> tuple[list[str], list[list[str]]]:
    with open(Path(data) / "Test.csv", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = list(reader)
    return header, rows


def resolve_ids(args: argparse.Namespace, data: Path) -> tuple[list[str], list[str], list[str], list[list[str]]]:
    """Return (selected_ids, all_test_ids, header, rows) from Test.csv and optional --ids/--limit."""
    header, rows = read_test(data)
    all_test_ids = [row[0] for row in rows if row]
    if args.ids:
        selected = read_ids_file(Path(args.ids))
    else:
        selected = list(all_test_ids)
    if args.limit is not None:
        selected = selected[:args.limit]
    return selected, all_test_ids, header, rows


def http_json(url: str, body: dict | None = None, timeout: int = 600) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def child_env(args: argparse.Namespace, data: Path | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GENAI_SKOPJE_DATA_DIR", "GENAI_SKOPJE_CACHE_DIR", "GENAI_SKOPJE_OCR_DIR", "PYTHONPATH")
    }
    env.update(
        PYTHONPATH=str(Path(args.worktree).resolve() / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
    )
    if data is not None:
        env["GENAI_SKOPJE_DATA_DIR"] = str(Path(data).resolve())
        if args.cache:
            env["GENAI_SKOPJE_CACHE_DIR"] = str(Path(args.cache).resolve())
        if args.ocr and not args.no_ocr:
            env["GENAI_SKOPJE_OCR_DIR"] = str(Path(args.ocr).resolve())
    return env


def toml_str(value: object) -> str:
    return json.dumps(str(value))


def config_text(args: argparse.Namespace, data: Path, endpoint: str, runtime_version: str) -> str:
    profile, name, digest = read_profile(Path(args.profile))
    body = normalize_profile_toml(profile, force_trace_false=True)
    return (
        f"[paths]\n"
        f"data_dir = {toml_str(Path(data).resolve())}\n"
        f"cache_dir = {toml_str(Path(args.cache).resolve())}\n\n"
        f"[model]\n"
        f"endpoint = {toml_str(endpoint)}\n"
        f"name = {toml_str(name)}\n"
        f"digest = {toml_str(digest)}\n"
        f"runtime_version = {toml_str(runtime_version)}\n"
        f"request_timeout_seconds = {TIMEOUT_S}\n"
        + ("require_full_gpu = false\n" if args.allow_cpu else "")
        + "\n"
        + body
    )


def run_python(code: str, cli_args: list[str], env: dict[str, str], cwd: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *cli_args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def link_sources(target: Path, link: Path) -> None:
    """Create a directory link (Windows junction or POSIX symlink) without copying sources."""
    if os.name == "nt":
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return
        except (ImportError, AttributeError, OSError):
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
            return
    os.symlink(str(target), str(link), target_is_directory=True)


def unlink_sources(link: Path) -> None:
    """Remove only the directory junction or symlink, never the target contents."""
    if hasattr(link, "is_junction") and link.is_junction():
        os.rmdir(link)
    elif link.is_symlink():
        link.unlink()


def unlink_all(work: Path) -> None:
    for link in Path(work).glob("q/*/data/sources"):
        unlink_sources(link)


def answered(qdir: Path, qid: str) -> bool:
    pred_path = qdir / "out" / "predictions.json"
    try:
        return qid in json.loads(pred_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


def extract_error_tag(log_path: Path) -> str:
    """Return only the sanitized exception/error class name from a question log (never question or answer text)."""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines):
        match = _ERR_TAG_RE.match(line)
        if match:
            return match.group(1)
    return ""


def groups(items: list[dict]) -> list[dict]:
    """Order questions sharing a source together (largest group first) so cache builds once per source."""
    parent = list(range(len(items)))
    first: dict[str, int] = {}

    def find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    for idx, item in enumerate(items):
        for src_id in item["need"]:
            if src_id in first:
                parent[find(idx)] = find(first[src_id])
            else:
                first[src_id] = idx
    grouped: dict[int, list[int]] = {}
    for idx in range(len(items)):
        grouped.setdefault(find(idx), []).append(idx)
    order = sorted(grouped.values(), key=len, reverse=True)
    return [items[idx] for grp in order for idx in grp]


def _git_info(worktree: Path) -> tuple[str, str, bool, str]:
    """Return (head, status_porcelain, is_git_repo, git_error)."""
    if not (worktree / ".git").exists():
        return "unknown", "", False, ""
    try:
        head_proc = subprocess.run(["git", "-C", str(worktree), "rev-parse", "HEAD"], capture_output=True, text=True)
        status_proc = subprocess.run(
            ["git", "-C", str(worktree), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        return "unknown", "", True, f"git is not available in PATH ({exc})"
    head = head_proc.stdout.strip() if head_proc.returncode == 0 else "unknown"
    status = status_proc.stdout.strip() if status_proc.returncode == 0 else ""
    return head, status, True, ""


def check(args: argparse.Namespace) -> tuple[bool, dict]:
    out_lines: list[str] = []
    failures: list[str] = []
    info: dict = {}

    def say(ok: bool, text: str) -> None:
        line = ("ok   " if ok else "FAIL ") + text
        out_lines.append(line)
        print(line, flush=True)
        if not ok:
            failures.append(text)

    wt = Path(args.worktree).resolve()
    head, status, is_git, git_error = _git_info(wt)
    info["commit"] = head
    if git_error:
        say(False, f"worktree git check failed: {git_error}")
    elif args.head:
        info["head_must_be"] = args.head
        if not is_git:
            say(False, f"cannot verify --head {args.head}: no .git directory in {wt} (omit --head for an archive)")
        else:
            say(head == args.head, f"worktree HEAD {head or '?'} (must be {args.head})")
            say(status == "", "worktree has no change" if not status else f"worktree has changes: {status.splitlines()[:5]}")
    elif is_git:
        say(True, f"worktree HEAD {head}")
        say(status == "", "worktree has no change" if not status else f"worktree has changes: {status.splitlines()[:5]}")
    else:
        say(True, f"worktree {wt} (no .git metadata)")

    say(sys.version_info[:2] == (3, 12), f"python {sys.version.split()[0]} (must be 3.12)")
    proc = run_python(IMPORTS_CODE, [], child_env(args), str(wt))
    say(proc.returncode == 0, "packages import" if proc.returncode == 0 else f"packages: {proc.stderr.strip()[-400:]}")

    profile_path = Path(args.profile).resolve()
    profile_text, model_name, model_digest = read_profile(profile_path)
    info.update(
        profile=profile_path.name,
        profile_sha256=sha256_file(profile_path),
        model=model_name,
        model_digest=model_digest,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = Path(tmpdir) / "profile.toml"
        cfg.write_text(normalize_profile_toml(profile_text, force_trace_false=False), encoding="utf-8")
        proc = run_python(HASH_CODE, [str(cfg)], child_env(args), tmpdir)
    profile_hash = proc.stdout.split()[0] if proc.returncode == 0 and proc.stdout.strip() else (
        f"error {proc.stderr.strip()[-300:]}"
    )
    info["profile_hash"] = profile_hash
    if args.profile_hash:
        info["profile_hash_must_be"] = args.profile_hash
        say(profile_hash == args.profile_hash, f"profile hash {profile_hash} (must be {args.profile_hash})")
    else:
        say(proc.returncode == 0 and len(profile_hash) == 64, f"profile hash {profile_hash}")

    versions: dict[str, str] = {}
    info["runtime_version_must_be"] = args.runtime_version
    for ep in args.endpoint:
        try:
            ver = http_json(ep + "/api/version", timeout=10)["version"]
            tags = {m["name"]: m.get("digest") for m in http_json(ep + "/api/tags", timeout=10)["models"]}
        except Exception as exc:  # noqa: BLE001
            say(False, f"{ep}: the Ollama server does not answer ({type(exc).__name__})")
            continue
        versions[ep] = ver
        say(
            ver == args.runtime_version,
            f"{ep}: server version {ver} (must be {args.runtime_version})",
        )
        say(
            tags.get(model_name) == model_digest,
            f"{ep}: {model_name} digest {tags.get(model_name)} (must be {model_digest})",
        )
        if ver != args.runtime_version or tags.get(model_name) != model_digest:
            continue
        try:
            http_json(
                ep + "/api/generate",
                {
                    "model": model_name,
                    "prompt": "Say OK.",
                    "stream": False,
                    "think": False,
                    "options": {"num_predict": 5, "num_ctx": 16384},
                },
                timeout=900,
            )
            ps = [m for m in http_json(ep + "/api/ps", timeout=10)["models"] if m.get("name") == model_name]
            full_gpu = bool(ps) and ps[0].get("size_vram") == ps[0].get("size")
            share = (100 * ps[0].get("size_vram", 0) // max(ps[0].get("size", 1), 1)) if ps else 0
            info.setdefault("gpu_share_percent", {})[ep] = share
            if ps:
                info.setdefault("ps", {})[ep] = {k: ps[0].get(k) for k in ("size", "size_vram", "context_length")}
            if args.allow_cpu:
                say(
                    bool(ps),
                    f"{ep}: {model_name} loaded with num_ctx 16384, {share}% on GPU (--allow-cpu)",
                )
            else:
                say(
                    full_gpu,
                    f"{ep}: {model_name} loaded with num_ctx 16384, {share}% on GPU "
                    f"(must be 100%; pass --allow-cpu for CPU or partial-GPU runs)",
                )
        except Exception as exc:  # noqa: BLE001
            say(False, f"{ep}: loading {model_name} failed ({type(exc).__name__})")
    if len(set(versions.values())) > 1:
        say(False, f"the servers have different versions: {versions}")
    info["runtime_version"] = next(iter(versions.values()), "")
    info["endpoints"] = list(args.endpoint)
    info["allow_cpu"] = bool(args.allow_cpu)

    data = Path(args.data).resolve()
    cache = Path(args.cache).resolve()
    work = Path(args.work).resolve()
    cache_in_data = cache.is_relative_to(data)
    work_in_data = work.is_relative_to(data)
    if cache_in_data:
        say(False, "the cache folder is inside the data folder; put it elsewhere")
    if work_in_data:
        say(False, "the work folder is inside the data folder; put it elsewhere")
    if args.out and Path(args.out).resolve().is_relative_to(data):
        say(False, "the output folder is inside the data folder; put it elsewhere")
    if not cache_in_data:
        cache.mkdir(parents=True, exist_ok=True)

    info["run_settings_hash"] = {}
    ocr_enabled = bool(args.ocr and not args.no_ocr)
    for ep in args.endpoint:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Path(tmpdir) / "config.local.toml"
            cfg.write_text(config_text(args, data, ep, args.runtime_version), encoding="utf-8")
            proc = run_python(HASH_CODE, [str(cfg)], child_env(args, data), tmpdir)
            lines = proc.stdout.splitlines() if proc.returncode == 0 else []
            say(bool(lines), f"run settings load ({ep}): {lines[1] if len(lines) > 1 else proc.stderr.strip()[-300:]}")
            info["run_settings_hash"][ep] = lines[0] if lines else ""
            if ep == args.endpoint[0]:
                ocr_proc = run_python(OCR_CODE, [str(cfg)], child_env(args, data), tmpdir)
                if ocr_enabled:
                    say(
                        "ready" in ocr_proc.stdout and "NOT" not in ocr_proc.stdout,
                        f"OCR enabled: {ocr_proc.stdout.strip() or ocr_proc.stderr.strip()[-300:]}",
                    )
                else:
                    say(
                        ocr_proc.returncode == 0 and "NOT READY" in ocr_proc.stdout and "ocr_dir=<empty>" in ocr_proc.stdout,
                        f"OCR off: {ocr_proc.stdout.strip() or ocr_proc.stderr.strip()[-300:]}",
                    )
        line = f"run settings hash of {ep} (recorded in run.jsonl): {info['run_settings_hash'][ep]}"
        out_lines.append(line)
        print(line, flush=True)

    try:
        ids, all_test_ids, header, rows = resolve_ids(args, data)
        say(bool(ids), f"questions selected: {len(ids)} (of {len(all_test_ids)} in Test.csv)")
        say(len(ids) == len(set(ids)), f"{len(ids)} IDs, {len(ids) - len(set(ids))} duplicates")
        by_id = {row[0]: row for row in rows if row}
        missing = [qid for qid in ids if qid not in by_id]
        say(
            not missing,
            f"IDs in Test.csv: {len(ids) - len(missing)} of {len(ids)}"
            + (f", missing {missing[:3]}" if missing else ""),
        )
        src_col = header.index("Source_IDs")
        needed = sorted({sid for qid in ids if qid in by_id for sid in json.loads(by_id[qid][src_col])})
        with open(data / "SourceManifest.csv", encoding="utf-8-sig", newline="") as fh:
            manifest = {row["Source_ID"]: row for row in csv.DictReader(fh)}
        wrong = [
            sid
            for sid in needed
            if sid not in manifest
            or not (data / manifest[sid]["File"].strip()).is_file()
            or (data / manifest[sid]["File"].strip()).stat().st_size != int(manifest[sid]["Bytes"].strip())
            or sha256_file(data / manifest[sid]["File"].strip()) != manifest[sid]["SHA256"].strip().lower()
        ]
        say(
            not wrong,
            f"sources present with manifest byte size and SHA256: {len(needed) - len(wrong)} of {len(needed)}"
            + (f", wrong {wrong[:5]}" if wrong else ""),
        )
        info["test_csv_sha256"] = sha256_file(data / "Test.csv")
        info["questions_selected"] = len(ids)
        info["questions_total_in_test"] = len(all_test_ids)
    except Exception as exc:  # noqa: BLE001
        say(False, f"data folder check failed: {type(exc).__name__}: {exc}")

    if args.ids:
        info["ids_sha256"] = sha256_file(Path(args.ids))
    info["checked"] = now()
    verdict = "CHECK OK" if not failures else f"CHECK FAILED ({len(failures)})"
    out_lines.append(verdict)
    print(verdict, flush=True)
    if not work_in_data:
        work.mkdir(parents=True, exist_ok=True)
        (work / "check.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
        (work / "check.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8", newline="\n")
    return not failures, info


def start_question(
    args: argparse.Namespace, item: dict, header: list[str], info: dict, slot_index: int
) -> tuple[subprocess.Popen, float, object]:
    qdir: Path = item["dir"]
    qdata = qdir / "data"
    (qdir / "out").mkdir(parents=True, exist_ok=True)
    qdata.mkdir(parents=True, exist_ok=True)
    src = Path(args.data).resolve()
    shutil.copyfile(src / "SourceManifest.csv", qdata / "SourceManifest.csv")
    if not (qdata / "sources").exists():
        link_sources(src / "sources", qdata / "sources")
    with open(qdata / "Test.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerow(item["row"])
    ep = args.endpoint[slot_index % len(args.endpoint)]
    (qdir / "config.local.toml").write_text(
        config_text(args, qdata, ep, args.runtime_version), encoding="utf-8", newline="\n"
    )
    log_fh = open(qdir / "answer.log", "ab")
    cmd = [sys.executable, "-m", "genai_skopje", "answer", "--test", "--out", str(qdir / "out")]
    proc = subprocess.Popen(
        cmd,
        cwd=str(qdir),
        env=child_env(args, qdata),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    print(f"{now()} {item['id']} started on {ep}", flush=True)
    return proc, time.time(), log_fh


def run(args: argparse.Namespace) -> int:
    ok, info = check(args)
    if not ok:
        print("The check failed: nothing was run. Inspect check.txt.")
        return 1
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    unlink_all(work)
    data = Path(args.data).resolve()
    ids, _all_test_ids, header, rows = resolve_ids(args, data)
    by_id = {row[0]: row for row in rows if row}
    src_col = header.index("Source_IDs")
    items = [{"id": qid, "row": by_id[qid], "need": set(json.loads(by_id[qid][src_col]))} for qid in ids]
    for item in items:
        item["dir"] = work / "q" / question_key(item["id"])
    todo = [item for item in groups(items) if not answered(item["dir"], item["id"])]
    limit_note = f"stop at most {args.hours} h from now" if args.hours > 0 else "no time limit"
    print(
        f"{now()} {len(items)} questions, {len(items) - len(todo)} already answered, {len(todo)} to run, "
        f"slots {args.slots}, {limit_note}",
        flush=True,
    )
    meta = {"start": now(), "slots": args.slots, "hours_limit": args.hours, **info}
    (work / "run-meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    deadline = (time.time() + args.hours * 3600) if args.hours > 0 else float("inf")
    warm: set[str] = set()
    building: dict[str, str] = {}
    attempts: dict[str, int] = {}
    running: list[tuple[dict, subprocess.Popen, float, object]] = []
    done_count = 0
    started_count = 0
    t_start = time.time()
    killed: str | None = None
    times_fh = open(work / "times.jsonl", "a", encoding="utf-8", newline="\n")
    try:
        while todo or running:
            for entry in list(running):
                item, proc, t0, log_fh = entry
                if proc.poll() is None:
                    continue
                running.remove(entry)
                log_fh.close()
                t1 = time.time()
                qid = item["id"]
                has_pred = answered(item["dir"], qid)
                for src_id in [k for k, v in building.items() if v == qid]:
                    del building[src_id]
                    if proc.returncode == 0 and has_pred:
                        warm.add(src_id)
                unlink_sources(item["dir"] / "data" / "sources")
                err_tag = "" if (proc.returncode == 0 and has_pred) else extract_error_tag(item["dir"] / "answer.log")
                rec = {
                    "id": qid,
                    "start": round(t0, 1),
                    "end": round(t1, 1),
                    "seconds": round(t1 - t0, 1),
                    "rc": proc.returncode,
                    "attempt": attempts.get(qid, 1),
                }
                if err_tag:
                    rec["error"] = err_tag
                times_fh.write(json.dumps(rec) + "\n")
                times_fh.flush()
                if not has_pred and not killed and attempts.get(qid, 1) <= MAX_RETRIES:
                    print(
                        f"{now()} {qid} failed rc {proc.returncode} (no answer); retrying "
                        f"(attempt {attempts[qid] + 1}/{MAX_RETRIES + 1})",
                        flush=True,
                    )
                    todo.append(item)
                else:
                    done_count += 1
                    note = "" if has_pred else " [fallback]"
                    print(
                        f"{now()} {qid} ended rc {proc.returncode} in {t1 - t0:.0f} s{note} "
                        f"({done_count} of {done_count + len(todo) + len(running)})",
                        flush=True,
                    )
            if not killed and time.time() >= deadline:
                killed = "time limit"
            if killed:
                for _item, proc, _t0, _log_fh in running:
                    proc.terminate()
                todo = []
                time.sleep(2)
                continue
            if shutil.disk_usage(Path(args.cache).resolve()).free / 1e9 < MIN_FREE_GB:
                print(f"{now()} cache disk has less than {MIN_FREE_GB} GB free: pausing new questions", flush=True)
                if not running:
                    killed = "disk"
                    todo = []
                time.sleep(5)
                continue
            for item in list(todo):
                if len(running) >= args.slots:
                    break
                if item["need"] & set(building):
                    continue
                qid = item["id"]
                todo.remove(item)
                attempts[qid] = attempts.get(qid, 0) + 1
                for src_id in item["need"] - warm:
                    building[src_id] = qid
                try:
                    started = start_question(args, item, header, info, started_count)
                except Exception as exc:  # noqa: BLE001
                    for src_id in [k for k, v in building.items() if v == qid]:
                        del building[src_id]
                    item["dir"].mkdir(parents=True, exist_ok=True)
                    err_name = type(exc).__name__
                    with open(item["dir"] / "answer.log", "a", encoding="utf-8", newline="\n") as err_fh:
                        err_fh.write(f"{now()} {err_name}: worker launch failed\n")
                    t_now = round(time.time(), 1)
                    times_fh.write(
                        json.dumps(
                            {
                                "id": qid,
                                "start": t_now,
                                "end": t_now,
                                "seconds": 0.0,
                                "rc": -1,
                                "attempt": attempts[qid],
                                "error": err_name,
                            }
                        )
                        + "\n"
                    )
                    times_fh.flush()
                    if attempts[qid] <= MAX_RETRIES:
                        print(
                            f"{now()} {qid} launch failed ({err_name}); retrying "
                            f"(attempt {attempts[qid] + 1}/{MAX_RETRIES + 1})",
                            flush=True,
                        )
                        todo.append(item)
                    else:
                        done_count += 1
                        print(
                            f"{now()} {qid} launch failed ({err_name}) [fallback] "
                            f"({done_count} of {done_count + len(todo) + len(running)})",
                            flush=True,
                        )
                    continue
                running.append((item, *started))
                started_count += 1
            time.sleep(2)
    except KeyboardInterrupt:
        killed = "interrupted"
    finally:
        for _item, proc, _t0, _log_fh in running:
            proc.terminate()
        for _item, proc, _t0, log_fh in running:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            finally:
                log_fh.close()
        running.clear()
        times_fh.close()
        unlink_all(work)
    meta.update(end=now(), wall_s=round(time.time() - t_start), stopped=killed)
    (work / "run-meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    return merge(args)


def path_of(counters: dict) -> tuple[str, str, str]:
    if "family_route" not in counters:
        return "legacy", "", ""
    name = (counters.get("family_name") or ["?"])[0]
    if counters.get("family_route") == 1:
        return "family", name, ""
    return "legacy_after_family", name, ",".join(counters.get("family_fallback") or [])


def _write_and_validate_submission(
    args: argparse.Namespace,
    predictions_path: Path,
    submission_path: Path,
    ids: list[str],
    all_test_ids: list[str],
    header: list[str],
    rows: list[list[str]],
) -> tuple[bool, str, str]:
    """Run `genai_skopje write-submission` to create and validate Submission.md."""
    data = Path(args.data).resolve()
    full_test = ids == all_test_ids
    scope = "full" if full_test else "subset"
    if full_test:
        proc = subprocess.run(
            [sys.executable, "-m", "genai_skopje", "write-submission", str(predictions_path), "--out", str(submission_path)],
            env=child_env(args, data),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        msg = (proc.stdout + proc.stderr).strip()
        return proc.returncode == 0, scope, msg
    by_id = {row[0]: row for row in rows if row}
    with tempfile.TemporaryDirectory(prefix="genai-skopje-sub-") as tmpdir:
        tmp = Path(tmpdir)
        shutil.copyfile(data / "SourceManifest.csv", tmp / "SourceManifest.csv")
        with open(tmp / "Test.csv", "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh, lineterminator="\n")
            writer.writerow(header)
            for qid in ids:
                writer.writerow(by_id[qid])
        proc = subprocess.run(
            [sys.executable, "-m", "genai_skopje", "write-submission", str(predictions_path), "--out", str(submission_path)],
            env=child_env(args, tmp),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        msg = (proc.stdout + proc.stderr).strip()
        return proc.returncode == 0, scope, msg


def merge(args: argparse.Namespace) -> int:
    work = Path(args.work).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    meta_path = work / "run-meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    data = Path(args.data).resolve()
    ids, all_test_ids, header, rows = resolve_ids(args, data)
    times: dict[str, dict] = {}
    times_path = work / "times.jsonl"
    if times_path.exists():
        for line in times_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                times[rec["id"]] = rec
    preds: dict[str, dict] = {}
    fallback_ids: list[str] = []
    log_lines: list[str] = []
    table: list[dict] = []
    hashes: dict[str, int] = {}
    for qid in ids:
        qkey = question_key(qid)
        qdir = work / "q" / qkey
        pred_file = qdir / "out" / "predictions.json"
        if pred_file.exists():
            try:
                got = json.loads(pred_file.read_text(encoding="utf-8"))
                if isinstance(got, dict) and qid in got:
                    preds[qid] = got[qid]
            except (OSError, ValueError):
                pass
        entry = None
        model_digest = ""
        run_log = qdir / "out" / "run.jsonl"
        if run_log.exists():
            for line in run_log.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                log_lines.append(line)
                ev = json.loads(line)
                if ev.get("type") == "run":
                    sh = ev.get("settings_hash")
                    hashes[sh] = hashes.get(sh, 0) + 1
                    model_digest = ev.get("model_digest", "")
                if ev.get("type") == "answer" and ev.get("id") == qid:
                    entry = ev
        ans_log = qdir / "answer.log"
        if ans_log.exists():
            shutil.copyfile(ans_log, out / "logs" / f"{qkey}.log")
        counters = (entry or {}).get("counters") or {}
        kind, fam, fallback = path_of(counters) if entry else ("", "", "")
        timing = times.get(qid, {})
        if qid not in preds:
            preds[qid] = {"answer": FALLBACK_ANSWER, "evidence": []}
            fallback_ids.append(qid)
            status = "fallback"
            kind = "fallback"
            err_note = timing.get("error") or (f"rc={timing['rc']}" if timing.get("rc") not in ("", None) else "missing")
            fallback = str(err_note)
        else:
            status = (entry or {}).get("status", "ok")
        table.append(
            {
                "id": qid,
                "route": kind,
                "provider": fam,
                "fallback_reason": fallback,
                "calls": (entry or {}).get("calls", ""),
                "tokens": (entry or {}).get("tokens", ""),
                "seconds": timing.get("seconds", ""),
                "status": status,
                "rc": timing.get("rc", ""),
                "guarded_parts": counters.get("family_guarded", ""),
                "model_digest": model_digest[:12],
            }
        )
    pred_out = out / "predictions.json"
    pred_out.write_text(json.dumps(preds, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    pred_sha = sha256_file(pred_out)
    (out / "predictions.json.sha256").write_text(
        f"{pred_sha} *predictions.json\n", encoding="utf-8", newline="\n"
    )
    (out / "run.jsonl").write_text("\n".join(log_lines) + ("\n" if log_lines else ""), encoding="utf-8", newline="\n")
    with open(out / "per_question.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]) if table else ["id"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)

    over = [
        row["id"]
        for row in table
        if (isinstance(row["calls"], int) and not isinstance(row["calls"], bool) and row["calls"] > MAX_CALLS)
        or (isinstance(row["tokens"], int) and not isinstance(row["tokens"], bool) and row["tokens"] > MAX_TOKENS)
    ]

    submission_path = out / "Submission.md"
    submission_ok = False
    submission_scope = "none"
    submission_msg = "not written: no questions selected"
    submission_sha = ""
    if over:
        submission_msg = f"not written: budget exceeded on {len(over)} question(s)"
        print(f"Submission.md REFUSED: {submission_msg}", flush=True)
    elif ids:
        submission_ok, submission_scope, submission_msg = _write_and_validate_submission(
            args, pred_out, submission_path, ids, all_test_ids, header, rows
        )
        if submission_ok and submission_path.is_file():
            submission_sha = sha256_file(submission_path)
            print(f"Submission.md ({submission_scope}): {submission_msg}", flush=True)
        else:
            print(f"Submission.md FAILED ({submission_scope}): {submission_msg}", flush=True)

    many_fallbacks = bool(ids) and (len(fallback_ids) / len(ids) > MAX_FALLBACK_SHARE)
    if fallback_ids:
        print(
            f"Fallback answers used for {len(fallback_ids)} of {len(ids)} question(s): {', '.join(fallback_ids)}",
            flush=True,
        )
    if many_fallbacks:
        print(
            f"WARNING: more than {MAX_FALLBACK_SHARE:.0%} of questions ({len(fallback_ids)} of {len(ids)}) used fallback answers; "
            f"the model server likely went down or became unavailable.",
            flush=True,
        )

    routes: dict[str, int] = {}
    for row in table:
        key = row["route"] + (":" + row["provider"] if row["provider"] else "") if row["route"] else "missing"
        routes[key] = routes.get(key, 0) + 1
    expected = meta.get("run_settings_hash") or {}
    if isinstance(expected, str):
        expected = {"?": expected}
    if hashes:
        settings_hash_ok = not expected or set(hashes) <= set(expected.values())
    else:
        settings_hash_ok = bool(ids) and len(fallback_ids) == len(ids)
    summary = {
        "commit": meta.get("commit"),
        "profile": meta.get("profile"),
        "profile_sha256": meta.get("profile_sha256"),
        "profile_hash": meta.get("profile_hash"),
        "profile_hash_must_be": meta.get("profile_hash_must_be"),
        "head_must_be": meta.get("head_must_be"),
        "run_settings_hash_expected": expected,
        "settings_hash_in_run_jsonl": hashes,
        "settings_hash_ok": settings_hash_ok,
        "model": meta.get("model"),
        "model_digest": meta.get("model_digest"),
        "runtime_version": meta.get("runtime_version"),
        "runtime_version_must_be": meta.get("runtime_version_must_be"),
        "endpoints": meta.get("endpoints"),
        "allow_cpu": meta.get("allow_cpu", False),
        "gpu_share_percent": meta.get("gpu_share_percent"),
        "ollama_ps": meta.get("ps"),
        "test_csv_sha256": meta.get("test_csv_sha256"),
        "ids_sha256": meta.get("ids_sha256"),
        "start": meta.get("start"),
        "end": meta.get("end"),
        "wall_s": meta.get("wall_s"),
        "slots": meta.get("slots"),
        "stopped": meta.get("stopped"),
        "questions": len(ids),
        "predictions": len(preds),
        "answered_normal": len(ids) - len(fallback_ids),
        "fallback_count": len(fallback_ids),
        "fallback_ids": fallback_ids,
        "status": {s: sum(1 for r in table if r["status"] == s) for s in sorted({r["status"] for r in table})},
        "routes": routes,
        f"over_{MAX_CALLS}_calls_or_{MAX_TOKENS}_tokens": over,
        "max_calls": max((r["calls"] for r in table if isinstance(r["calls"], int)), default=None),
        "max_tokens": max((r["tokens"] for r in table if isinstance(r["tokens"], int)), default=None),
        "predictions_sha256": pred_sha,
        "submission_ok": submission_ok,
        "submission_scope": submission_scope,
        "submission_sha256": submission_sha,
        "submission_message": submission_msg,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    if (work / "check.txt").exists():
        shutil.copyfile(work / "check.txt", out / "check.txt")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "questions",
                    "predictions",
                    "answered_normal",
                    "fallback_count",
                    "status",
                    "routes",
                    "settings_hash_ok",
                    "submission_ok",
                    "submission_scope",
                    "max_calls",
                    "max_tokens",
                    "wall_s",
                    "stopped",
                )
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if not (submission_ok and settings_hash_ok and not over and not meta.get("stopped")):
        return EXIT_ERROR
    if many_fallbacks:
        return EXIT_MANY_FALLBACKS
    return EXIT_FALLBACK if fallback_ids else EXIT_OK


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    root = repo_root()
    default_profile = root / DEFAULT_PROFILE_REL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("check", "run", "merge"))
    ap.add_argument("--data", required=True, help="Challenge data directory (Test.csv, SourceManifest.csv, sources/)")
    ap.add_argument("--out", default="submission_out", help="Output directory for Submission.md and logs")
    ap.add_argument("--work", default="submission_work", help="Working directory for resumable per-question state")
    ap.add_argument("--cache", default="submission_cache", help="Cache directory (must be outside --data)")
    ap.add_argument("--worktree", default=str(root), help="Repository root directory (default: parent of scripts/)")
    ap.add_argument("--profile", default=str(default_profile), help="Profile TOML file (default: profiles/submission.toml)")
    ap.add_argument("--ids", help="Optional file of question IDs (one per line); default: all IDs in Test.csv")
    ap.add_argument("--limit", type=int, help="Optional: run only the first N selected questions")
    ap.add_argument("--ocr", help="Optional OCR models folder; omitted means OCR is disabled")
    ap.add_argument("--no-ocr", action="store_true", help="Explicitly disable OCR (default when --ocr is omitted)")
    ap.add_argument("--endpoint", action="append", help="Ollama server URL (repeatable; default http://127.0.0.1:11434)")
    ap.add_argument("--slots", type=int, default=1, help="Concurrent question processes (default: 1)")
    ap.add_argument("--hours", type=float, default=24.0, help="Hard wall-clock limit in hours; 0 = unlimited (default: 24)")
    ap.add_argument("--head", help="Optional: require git HEAD to equal this 40-char lowercase hex commit")
    ap.add_argument(
        "--profile-hash",
        help="Expected 64-char lowercase hex profile hash (default: pinned hash when using profiles/submission.toml)",
    )
    ap.add_argument(
        "--runtime-version",
        default=PINNED_RUNTIME_VERSION,
        help=f"Pinned Ollama server version enforced by check and model guard (default: {PINNED_RUNTIME_VERSION})",
    )
    ap.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU or partial-GPU inference (sets require_full_gpu = false under [model])",
    )
    args = ap.parse_args(argv)
    args.endpoint = [e.rstrip("/") for e in (args.endpoint or ["http://127.0.0.1:11434"])]
    args.runtime_version = args.runtime_version.strip()
    if not args.runtime_version:
        ap.error("--runtime-version must not be empty")
    if args.slots < 1:
        ap.error("--slots must be at least 1")
    if args.hours < 0:
        ap.error("--hours must be 0 or more")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    if args.head and not re.fullmatch(r"[0-9a-f]{40}", args.head):
        ap.error("--head must be 40 lowercase hex digits")
    if args.profile_hash:
        if not re.fullmatch(r"[0-9a-f]{64}", args.profile_hash):
            ap.error("--profile-hash must be 64 lowercase hex digits")
    elif Path(args.profile).resolve() == default_profile.resolve():
        args.profile_hash = DEFAULT_PROFILE_HASH
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.action == "check":
        return EXIT_OK if check(args)[0] else EXIT_CHECK_FAILED
    if args.action == "run":
        return run(args)
    return merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
