"""The challenge's per-question model limits, enforced before a call runs, and a log that proves them.

The log of a run (package D1, 16.11.2026) is one JSON line per event, each flushed and synced to disk before the
code goes on: `run` (what the run used: model digest, server version, a hash of the settings, the prompt hashes,
commit, GPU and platform), `call_start` and `call_finish` around each model call, and `answer` once a question is
done (its counts and counters, never question text). A run that stopped is resumed from it: the answered questions
are skipped and an unfinished one goes on with the calls and tokens it has already used. Lines of the first format
(`record`, without `type`) are kept for the old readers.
"""

import hashlib
import json
import os
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path

# Challenge rules (Zindi Phase 1): per question, at most 15 model calls and 12,000 generated tokens,
# retries and self-checks included.
MAX_CALLS = 15
MAX_GENERATED_TOKENS = 12_000
# Counter names and problem codes of an answer line: short codes, so no question text can get in.
_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
# The hash of what the model saw (the agent's answer lines, #680, 20.11.2026): hexadecimal only.
_HASH = re.compile(r"[0-9a-f]{16,64}")
_TYPES = ("run", "call_start", "call_finish", "answer")


class BudgetExceeded(RuntimeError):
    """A question would go over the challenge's call or token limit."""


class RunLogError(Exception):
    """The run log cannot be resumed: broken in the middle, inconsistent, or from other settings or another model."""


@dataclass
class QuestionBudget:
    question_id: str
    max_calls: int = MAX_CALLS
    max_tokens: int = MAX_GENERATED_TOKENS
    calls: int = 0
    tokens: int = 0
    _open: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 < self.max_calls <= MAX_CALLS or not 0 < self.max_tokens <= MAX_GENERATED_TOKENS:
            raise ValueError(f"The limit must be 1..{MAX_CALLS} calls and 1..{MAX_GENERATED_TOKENS} tokens.")

    @classmethod
    def resumed(cls, question_id: str, calls: int, tokens: int, max_calls: int = MAX_CALLS,
                max_tokens: int = MAX_GENERATED_TOKENS) -> "QuestionBudget":
        """The budget of a question that already used `calls` and `tokens` before the run stopped."""
        return cls(question_id, max_calls, max_tokens, calls, tokens)

    @property
    def remaining_tokens(self) -> int:
        return self.max_tokens - self.tokens

    def start_call(self) -> int:
        """Count one call and return the most tokens it may generate; refuse it if no budget is left."""
        if self._open:
            # One call at a time: two open calls would each get the whole remainder (review, 15.11.2026).
            raise RuntimeError(f"{self.question_id}: the previous call is still open; finish it first.")
        if self.calls >= self.max_calls:
            raise BudgetExceeded(f"{self.question_id}: all {self.max_calls} calls are used.")
        if self.remaining_tokens <= 0:
            raise BudgetExceeded(f"{self.question_id}: all {self.max_tokens} generated tokens are used.")
        self.calls += 1
        self._open = True
        return self.remaining_tokens

    def finish_call(self, generated: int) -> None:
        if not self._open:
            raise RuntimeError(f"{self.question_id}: there is no call to finish.")
        if generated < 0:
            raise ValueError(f"{self.question_id}: a negative token count ({generated}).")
        self._open = False
        self.tokens += generated
        if self.tokens > self.max_tokens:
            raise BudgetExceeded(f"{self.question_id}: {self.tokens} generated tokens, over {self.max_tokens}.")


def settings_hash(sections: Mapping[str, object]) -> str:
    """One SHA256 over every settings section of a run (model, answering, packing, retrieval, readers): a resume
    with any other value is refused."""
    plain = {name: asdict(value) if is_dataclass(value) else value for name, value in sections.items()}
    return hashlib.sha256(json.dumps(plain, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


class RunLog:
    """One JSON line per answered question (`record`), or per event of a run (the typed lines)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def record(self, budget: QuestionBudget, model: str) -> None:
        self._write({"id": budget.question_id, "model": model, "calls": budget.calls, "tokens": budget.tokens})

    def entries(self) -> list[dict]:
        if not self.path.is_file():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def run(self, *, model_digest: str, runtime_version: str, settings_hash: str, prompt_hashes: Mapping[str, str],
            commit: str, gpu: str, platform: str, tools: tuple[str, ...] | None = None) -> None:
        """`tools`: the names the run's tool packages execute, when the agent is on (#680, 20.11.2026)."""
        if tools is not None and not all(isinstance(name, str) and _CODE.fullmatch(name) for name in tools):
            raise ValueError(f"The tools of a run are short names, not {tools!r}.")
        self._write({"type": "run", "model_digest": model_digest, "runtime_version": runtime_version,
                     "settings_hash": settings_hash, "prompt_hashes": dict(prompt_hashes), "commit": commit,
                     "gpu": gpu, "platform": platform} | ({} if tools is None else {"tools": list(tools)}))

    def call_start(self, question_id: str, num_predict: int, estimate: int, stage: str | None = None) -> None:
        self._write({"type": "call_start", "id": question_id, "num_predict": num_predict, "estimate": estimate}
                    | _stage(question_id, stage))

    def call_finish(self, question_id: str, *, status: str, generated: int, reply: object, estimate: int,
                    stage: str | None = None) -> None:
        """`reply` is the model's ChatReply, or None when there was none; `stage` the agent's stage of the call."""
        self._write({"type": "call_finish", "id": question_id, "status": status, "generated": generated,
                     **{key: getattr(reply, key, None)
                        for key in ("done_reason", "eval_count", "prompt_eval_count", "seconds")},
                     "estimate": estimate} | _stage(question_id, stage))

    def answer(self, budget: QuestionBudget, *, status: str, counters: Mapping[str, object],
               hashes: Mapping[str, str] | None = None) -> None:
        """The end of a question: its calls and tokens, and counters (whole numbers, or lists of problem codes); and
        for the agent the hashes of what the model saw, by a short name (#680, 20.11.2026)."""
        if not isinstance(status, str) or not _CODE.fullmatch(status):
            raise ValueError(f"{budget.question_id}: the answer status must be a short code, not {status!r}.")
        for name, value in counters.items():
            number = isinstance(value, int) and not isinstance(value, bool) and value >= 0
            codes = isinstance(value, list) and all(isinstance(v, str) and _CODE.fullmatch(v) for v in value)
            if not _CODE.fullmatch(name) or not (number or codes):
                raise ValueError(f"{budget.question_id}: a counter is a short name with a whole number of 0 or more "
                                 f"or a list of short codes, not {name!r}: {value!r}.")
        for name, value in (hashes or {}).items():
            if not (isinstance(name, str) and _CODE.fullmatch(name) and isinstance(value, str)
                    and _HASH.fullmatch(value)):
                raise ValueError(f"{budget.question_id}: a hash is a short name with 16 to 64 hexadecimal digits, "
                                 f"not {name!r}: {value!r}.")
        self._write({"type": "answer", "id": budget.question_id, "status": status, "calls": budget.calls,
                     "tokens": budget.tokens, "counters": dict(counters)}
                    | ({} if hashes is None else {"hashes": dict(hashes)}))

    def drop_broken_tail(self) -> bool:
        """Cut a last line that a crash left unfinished, so that the next line starts clean; True when there was
        one."""
        if not self.path.is_file():
            return False
        data = self.path.read_bytes()
        if not data or data.endswith(b"\n"):
            return False
        with self.path.open("r+b") as handle:
            handle.truncate(data.rfind(b"\n") + 1)
        return True

    def _write(self, entry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Never glued onto an unfinished line (review, 16.11.2026): RunState.load reports it, drop_broken_tail cuts it.
        if self.path.is_file() and self.path.stat().st_size:
            with self.path.open("rb") as handle:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    raise RunLogError(f"{self.path} ends with a broken line; drop it before writing.")
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            # On disk before the code goes on: a crash loses at most the line being written (16.11.2026).
            handle.flush()
            os.fsync(handle.fileno())


def _stage(question_id: str, stage: object) -> dict:
    """The stage of a call line, a short code; nothing for a call without one."""
    if stage is None:
        return {}
    if not isinstance(stage, str) or not _CODE.fullmatch(stage):
        raise ValueError(f"{question_id}: a call's stage is a short code, not {stage!r}.")
    return {"stage": stage}


@dataclass
class _Scan:
    """What the lines of a log say, question by question."""
    answers: dict[str, dict] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
    open: dict[str, int] = field(default_factory=dict)
    runs: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    broken_tail: bool = False

    def used(self, question_id: str) -> tuple[int, int]:
        return self.calls.get(question_id, 0), self.tokens.get(question_id, 0) + self.open.get(question_id, 0)


def _scan(path: Path, strict: bool) -> _Scan:
    """Read the typed lines of `path`. A last line without its newline is a crash, whatever it holds (the rule of
    drop_broken_tail and _write too, review of 16.11.2026): it is only noted. Any other fault raises RunLogError
    when `strict`, else it is listed in `errors`."""
    scan = _Scan()
    data = path.read_bytes()
    whole = data[:data.rfind(b"\n") + 1]
    scan.broken_tail = len(whole) < len(data)
    for number, raw in enumerate(whole.split(b"\n")[:-1], start=1):
        if not raw.strip():
            continue
        try:
            _line(scan, number, raw)
        except RunLogError as error:
            if strict:
                raise
            scan.errors.append(str(error))
    return scan


def _line(scan: _Scan, number: int, raw: bytes) -> None:
    try:
        entry = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        entry = None
    if not isinstance(entry, dict):
        raise RunLogError(f"line {number} is not a JSON object.")
    kind, qid = entry.get("type"), entry.get("id")
    if kind not in _TYPES:
        raise RunLogError(f"line {number} has no known type.")
    if kind == "run":
        scan.runs.append(entry)
        return
    if not scan.runs:
        raise RunLogError(f"line {number}: no run line before it.")
    if kind == "call_start":
        num_predict = _count(entry, "num_predict", number)
        # A start still open here never finished: the run stopped during it; it counts with all it was allowed.
        scan.tokens[qid] = scan.tokens.get(qid, 0) + scan.open.pop(qid, 0)
        scan.calls[qid] = scan.calls.get(qid, 0) + 1
        scan.open[qid] = num_predict
    elif kind == "call_finish":
        generated = _count(entry, "generated", number)
        if qid not in scan.open:
            raise RunLogError(f"line {number}: a call_finish of {qid} without its call_start.")
        del scan.open[qid]
        scan.tokens[qid] = scan.tokens.get(qid, 0) + generated
    else:
        if qid in scan.answers:
            raise RunLogError(f"line {number}: a second answer for {qid}.")
        scan.answers[qid] = entry


def _count(entry: dict, key: str, number: int) -> int:
    value = entry.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RunLogError(f"line {number} lacks a count ({key}).")
    return value


@dataclass
class RunState:
    """Where a run stopped: the answered questions, and the calls and tokens each unfinished one already used."""
    answered: set[str]
    used: dict[str, tuple[int, int]]
    broken_tail: bool

    @classmethod
    def load(cls, path: Path, *, settings_hash: str, model_digest: str) -> "RunState":
        """The state of the log at `path` (empty when it does not exist), for a run with these settings and this
        model; RunLogError when the log cannot be resumed by it. A broken last line is ignored and reported in
        `broken_tail`; RunLog.drop_broken_tail removes it before the run goes on."""
        if not path.is_file():
            return cls(set(), {}, False)
        scan = _scan(path, strict=True)
        for run in scan.runs:
            if run.get("settings_hash") != settings_hash:
                raise RunLogError(f"{path} was written with another settings hash; start a new run log.")
            if run.get("model_digest") != model_digest:
                raise RunLogError(f"{path} was written with another model digest; start a new run log.")
        unfinished = (set(scan.calls) | set(scan.open)) - set(scan.answers)
        return cls(set(scan.answers), {qid: scan.used(qid) for qid in sorted(unfinished)}, scan.broken_tail)

    def budget(self, question_id: str, max_calls: int, max_tokens: int) -> QuestionBudget:
        calls, tokens = self.used.get(question_id, (0, 0))
        return QuestionBudget.resumed(question_id, calls, tokens, max_calls, max_tokens)


def check_run_log(path: Path, max_calls: int = MAX_CALLS, max_tokens: int = MAX_GENERATED_TOKENS) -> list[str]:
    """The problems of a finished run log: a question over the challenge's limits, an answer line whose counts
    differ from its call lines, an unanswered question, a broken line. Empty when there are none."""
    if not path.is_file():
        return ["The run log does not exist."]
    scan = _scan(path, strict=False)
    problems = list(scan.errors)
    if scan.broken_tail:
        problems.append("The last line is broken (a crash).")
    for qid in sorted(set(scan.calls) | set(scan.answers)):
        calls, tokens = scan.used(qid)
        if calls > max_calls:
            problems.append(f"{qid}: {calls} calls, over {max_calls}.")
        if tokens > max_tokens:
            problems.append(f"{qid}: {tokens} generated tokens, over {max_tokens}.")
        answer = scan.answers.get(qid)
        if answer is None:
            problems.append(f"{qid}: calls without an answer line.")
        elif (answer.get("calls"), answer.get("tokens")) != (calls, tokens):
            problems.append(f"{qid}: the answer line says {answer.get('calls')} calls and {answer.get('tokens')} "
                            f"tokens, the call lines {calls} and {tokens}.")
    return problems
