import json
import os
from dataclasses import dataclass
from pathlib import Path

import pytest

from genai_skopje.budget import (MAX_CALLS, MAX_GENERATED_TOKENS, BudgetExceeded, QuestionBudget, RunLog,
                                 RunLogError, RunState, check_run_log, settings_hash)


def test_the_challenge_limits_are_the_defaults() -> None:
    budget = QuestionBudget("q1")

    assert (MAX_CALLS, MAX_GENERATED_TOKENS) == (15, 12_000)
    assert (budget.max_calls, budget.max_tokens, budget.remaining_tokens) == (15, 12_000, 12_000)


def test_a_call_gets_the_tokens_still_left_as_its_cap() -> None:
    budget = QuestionBudget("q1")

    assert budget.start_call() == 12_000
    budget.finish_call(500)
    assert budget.start_call() == 11_500
    assert (budget.calls, budget.tokens) == (2, 500)


def test_the_fifteenth_call_is_allowed_and_the_sixteenth_is_stopped_before_it_runs() -> None:
    budget = QuestionBudget("q1")
    for _ in range(15):
        budget.start_call()
        budget.finish_call(1)

    with pytest.raises(BudgetExceeded, match="q1.*15 calls"):
        budget.start_call()
    assert budget.calls == 15


def test_no_call_starts_once_every_token_is_used() -> None:
    budget = QuestionBudget("q1", max_tokens=100)
    budget.start_call()
    budget.finish_call(100)

    with pytest.raises(BudgetExceeded, match="q1.*100 generated tokens"):
        budget.start_call()


def test_a_model_that_overran_its_cap_is_reported() -> None:
    budget = QuestionBudget("q1", max_tokens=100)
    budget.start_call()

    with pytest.raises(BudgetExceeded, match="q1.*101"):
        budget.finish_call(101)


def test_a_second_call_cannot_start_while_one_is_open() -> None:
    # Two open calls would each get the whole remaining budget and could together exceed it (review, 15.11.2026).
    budget = QuestionBudget("q1")
    budget.start_call()

    with pytest.raises(RuntimeError, match="q1.*still open"):
        budget.start_call()
    assert budget.calls == 1


def test_finishing_a_call_that_was_not_started_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="no call"):
        QuestionBudget("q1").finish_call(1)


def test_negative_token_counts_are_refused() -> None:
    budget = QuestionBudget("q1")
    budget.start_call()

    with pytest.raises(ValueError, match="negative"):
        budget.finish_call(-1)


@pytest.mark.parametrize("calls, tokens", [(0, 10), (10, 0), (16, 10), (10, 12_001)])
def test_limits_outside_the_challenge_rules_are_refused(calls: int, tokens: int) -> None:
    with pytest.raises(ValueError, match="limit"):
        QuestionBudget("q1", max_calls=calls, max_tokens=tokens)


def test_the_run_log_keeps_one_json_line_per_question(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "logs" / "run.jsonl")
    for qid, used in (("q1", 300), ("q2", 40)):
        budget = QuestionBudget(qid)
        budget.start_call()
        budget.finish_call(used)
        log.record(budget, "test-model")

    lines = (tmp_path / "logs" / "run.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"id": "q1", "model": "test-model", "calls": 1, "tokens": 300},
        {"id": "q2", "model": "test-model", "calls": 1, "tokens": 40},
    ]
    assert log.entries() == [json.loads(line) for line in lines]


def test_an_empty_run_log_has_no_entries(tmp_path: Path) -> None:
    assert RunLog(tmp_path / "run.jsonl").entries() == []


# The typed lines of a run, resume and the check of a finished log (package D1 plan, 16.11.2026).
HASH = "h" * 64
DIGEST = "d" * 64


@dataclass(frozen=True)
class Reply:
    done_reason: str = "stop"
    eval_count: int | None = 20
    prompt_eval_count: int | None = 900
    seconds: float = 1.5


def started(path: Path, settings_hash: str = HASH, digest: str = DIGEST) -> RunLog:
    log = RunLog(path)
    log.run(model_digest=digest, runtime_version="0.9.1", settings_hash=settings_hash,
            prompt_hashes={"answer": "p1"}, commit="c" * 40, gpu="GPU 24 GB, driver 1", platform="Linux x86_64")
    return log


def one_call(log: RunLog, qid: str, generated: int = 20, num_predict: int = 1024) -> None:
    log.call_start(qid, num_predict, 700)
    log.call_finish(qid, status="ok", generated=generated, reply=Reply(eval_count=generated), estimate=700)


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_a_resumed_budget_with_every_call_used_allows_no_call() -> None:
    budget = QuestionBudget.resumed("q1", calls=6, tokens=100, max_calls=6)

    with pytest.raises(BudgetExceeded, match="all 6 calls"):
        budget.start_call()
    assert (budget.calls, budget.tokens, budget.remaining_tokens) == (6, 100, 11_900)


def test_a_resumed_budget_continues_from_its_counts() -> None:
    budget = QuestionBudget.resumed("q1", calls=5, tokens=11_000, max_calls=6)

    assert budget.start_call() == 1_000


def test_the_settings_hash_covers_every_section_and_its_values() -> None:
    @dataclass(frozen=True)
    class Limits:
        top_k: int
        words: tuple[str, ...]

    base = {"model": {"num_ctx": 16384}, "answering": {}, "packing": {"evidence": 4800},
            "retrieval": Limits(20, ("a",)), "readers": {"sniff": 1}}

    assert settings_hash(base) == settings_hash(dict(reversed(list(base.items()))))
    assert settings_hash(base) != settings_hash(base | {"retrieval": Limits(21, ("a",))})
    assert settings_hash(base) != settings_hash(base | {"packing": {"evidence": 4801}})
    assert len(settings_hash(base)) == 64


def test_each_typed_line_is_written_flushed_and_synced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd)))
    path = tmp_path / "run" / "run.jsonl"
    log = started(path)
    one_call(log, "q1")
    budget = QuestionBudget.resumed("q1", calls=1, tokens=20)
    log.answer(budget, status="ok", counters={"packed_pieces": 7, "rounds": 2, "follow_up_tokens": 300,
                                              "request_problems": ["unknown_source"]})

    assert len(synced) == 4
    assert lines(path) == [
        {"type": "run", "model_digest": DIGEST, "runtime_version": "0.9.1", "settings_hash": HASH,
         "prompt_hashes": {"answer": "p1"}, "commit": "c" * 40, "gpu": "GPU 24 GB, driver 1",
         "platform": "Linux x86_64"},
        {"type": "call_start", "id": "q1", "num_predict": 1024, "estimate": 700},
        {"type": "call_finish", "id": "q1", "status": "ok", "generated": 20, "done_reason": "stop",
         "eval_count": 20, "prompt_eval_count": 900, "seconds": 1.5, "estimate": 700},
        {"type": "answer", "id": "q1", "status": "ok", "calls": 1, "tokens": 20,
         "counters": {"packed_pieces": 7, "rounds": 2, "follow_up_tokens": 300,
                      "request_problems": ["unknown_source"]}},
    ]


def test_a_finish_without_a_reply_records_empty_server_counts(tmp_path: Path) -> None:
    log = started(tmp_path / "run.jsonl")
    log.call_start("q1", 1024, 700)
    log.call_finish("q1", status="unavailable", generated=1024, reply=None, estimate=700)

    assert lines(tmp_path / "run.jsonl")[-1] == {
        "type": "call_finish", "id": "q1", "status": "unavailable", "generated": 1024, "done_reason": None,
        "eval_count": None, "prompt_eval_count": None, "seconds": None, "estimate": 700}


@pytest.mark.parametrize("counters", [
    {"rounds": "Which park is the largest?"},
    {"request_problems": ["Which park is the largest?"]},
    {"Question text": 1},
    {"rounds": True},
    {"rounds": -1},
    {"rounds": 1.5},
    {"request_problems": [3]},
])
def test_an_answer_line_takes_counters_and_codes_never_text(tmp_path: Path, counters: dict) -> None:
    log = started(tmp_path / "run.jsonl")

    with pytest.raises(ValueError, match="counter"):
        log.answer(QuestionBudget("q1"), status="ok", counters=counters)
    assert len(lines(tmp_path / "run.jsonl")) == 1


def test_an_answer_status_must_be_a_code(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="status"):
        started(tmp_path / "run.jsonl").answer(QuestionBudget("q1"), status="It failed.", counters={})


def test_the_state_of_a_missing_log_is_empty(tmp_path: Path) -> None:
    state = RunState.load(tmp_path / "run.jsonl", settings_hash=HASH, model_digest=DIGEST)

    assert (state.answered, state.used, state.broken_tail) == (set(), {}, False)


def test_the_state_gives_the_answered_ids_and_the_budget_used_by_the_others(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    one_call(log, "q1", 30)
    log.answer(QuestionBudget.resumed("q1", calls=1, tokens=30), status="ok", counters={})
    one_call(log, "q2", 40)
    one_call(log, "q2", 50)
    # A crash during the third call of q2: its start counts with its num_predict.
    log.call_start("q2", 512, 700)

    state = RunState.load(path, settings_hash=HASH, model_digest=DIGEST)

    assert state.answered == {"q1"}
    assert state.used == {"q2": (3, 40 + 50 + 512)}
    budget = state.budget("q2", max_calls=3, max_tokens=12_000)
    assert (budget.calls, budget.tokens) == (3, 602)
    with pytest.raises(BudgetExceeded):
        budget.start_call()
    assert (state.budget("q9", 15, 12_000).calls, state.budget("q9", 15, 12_000).tokens) == (0, 0)


def test_a_start_left_open_before_a_resume_counts_its_num_predict(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    log.call_start("q1", 1024, 700)
    log = started(path)
    one_call(log, "q1", 10)

    assert RunState.load(path, settings_hash=HASH, model_digest=DIGEST).used == {"q1": (2, 1034)}


@pytest.mark.parametrize("settings_hash, digest, message", [
    ("x" * 64, DIGEST, "settings hash"),
    (HASH, "e" * 64, "model digest"),
])
def test_resume_with_other_settings_or_another_model_is_refused(tmp_path: Path, settings_hash: str, digest: str,
                                                                message: str) -> None:
    path = tmp_path / "run.jsonl"
    started(path)

    with pytest.raises(RunLogError, match=message):
        RunState.load(path, settings_hash=settings_hash, model_digest=digest)


def test_two_answers_for_one_id_are_an_error(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    for _ in range(2):
        log.answer(QuestionBudget("q1"), status="ok", counters={})

    with pytest.raises(RunLogError, match="line 3: a second answer for q1"):
        RunState.load(path, settings_hash=HASH, model_digest=DIGEST)


def test_a_broken_last_line_is_ignored_reported_and_can_be_dropped(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    one_call(log, "q1", 30)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write('{"type": "answer", "id": "q1", "ca')

    state = RunState.load(path, settings_hash=HASH, model_digest=DIGEST)

    assert state.broken_tail is True
    assert state.used == {"q1": (1, 30)}
    assert log.drop_broken_tail() is True
    assert path.read_text(encoding="utf-8").endswith("}\n")
    assert RunState.load(path, settings_hash=HASH, model_digest=DIGEST).broken_tail is False
    assert log.drop_broken_tail() is False
    assert RunLog(tmp_path / "absent.jsonl").drop_broken_tail() is False


def test_a_broken_line_in_the_middle_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    started(path)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("{broken\n")
    one_call(RunLog(path), "q1")

    with pytest.raises(RunLogError, match="line 2 is not a JSON object"):
        RunState.load(path, settings_hash=HASH, model_digest=DIGEST)


def append_bytes(path: Path, data: bytes) -> None:
    with path.open("ab") as handle:
        handle.write(data)


def test_a_whole_json_line_without_its_newline_is_a_broken_tail(tmp_path: Path) -> None:
    # One rule for reading and cutting: a last line without its newline was never finished (review, 16.11.2026).
    path = tmp_path / "run.jsonl"
    log = started(path)
    one_call(log, "q1", 30)
    # An empty line is skipped.
    append_bytes(path, b'\n{"type": "answer", "id": "q1", "status": "ok", "calls": 1, "tokens": 30, "counters": {}}')

    state = RunState.load(path, settings_hash=HASH, model_digest=DIGEST)

    assert (state.broken_tail, state.answered, state.used) == (True, set(), {"q1": (1, 30)})
    assert "The last line is broken (a crash)." in check_run_log(path)


def test_a_tail_cut_inside_a_multibyte_character_is_a_broken_tail(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    started(path)
    append_bytes(path, '{"type": "answer", "id": "q'.encode() + "é".encode()[:1])

    assert RunState.load(path, settings_hash=HASH, model_digest=DIGEST).broken_tail is True
    assert check_run_log(path) == ["The last line is broken (a crash)."]


def test_a_whole_line_that_is_not_utf8_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    started(path)
    append_bytes(path, b'{"type": "run", "x": "\xff"}\n')

    with pytest.raises(RunLogError, match="line 2 is not a JSON object"):
        RunState.load(path, settings_hash=HASH, model_digest=DIGEST)


def test_no_line_is_appended_to_a_broken_tail(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    append_bytes(path, b'{"type": "call_start", "id": "q1", "num_predict": 9, "estimate": 1}')

    with pytest.raises(RunLogError, match="ends with a broken line"):
        log.call_start("q2", 10, 1)
    with pytest.raises(RunLogError, match="ends with a broken line"):
        log.record(QuestionBudget("q2"), "m")
    assert path.read_bytes().endswith(b'"estimate": 1}')


def test_a_resume_after_a_broken_tail_is_consistent_and_checks_clean(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    one_call(log, "q1", 30)
    append_bytes(path, b'{"type": "answer", "id": "q1", "status": "ok", "calls": 1, "tokens": 30, "counters": {}}')
    state = RunState.load(path, settings_hash=HASH, model_digest=DIGEST)
    assert state.broken_tail and log.drop_broken_tail()

    log = started(path)
    budget = state.budget("q1", 15, 12_000)
    one_call(log, "q1", 20)
    budget.start_call()
    budget.finish_call(20)
    log.answer(budget, status="ok", counters={})

    resumed = RunState.load(path, settings_hash=HASH, model_digest=DIGEST)
    assert (resumed.answered, resumed.used, resumed.broken_tail) == ({"q1"}, {}, False)
    assert check_run_log(path) == []


@pytest.mark.parametrize("body, message", [
    ('{"type": "call_start", "id": "q1", "num_predict": 1, "estimate": 1}\n', "line 1: no run line before"),
    ('{"id": "q1", "model": "m", "calls": 1, "tokens": 2}\n', "line 1 has no known type"),
    ("[1]\n", "line 1 is not a JSON object"),
])
def test_a_log_that_does_not_start_with_a_run_line_is_an_error(tmp_path: Path, body: str, message: str) -> None:
    path = tmp_path / "run.jsonl"
    path.write_text(body + body, encoding="utf-8")

    with pytest.raises(RunLogError, match=message):
        RunState.load(path, settings_hash=HASH, model_digest=DIGEST)


@pytest.mark.parametrize("line", ['{"type": "call_start", "id": "q1"}', '{"type": "call_start", "id": "q1", '
                                  '"num_predict": "9"}'])
def test_a_typed_line_without_its_counts_is_an_error(tmp_path: Path, line: str) -> None:
    path = tmp_path / "run.jsonl"
    started(path)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")

    with pytest.raises(RunLogError, match="line 2 lacks a count"):
        RunState.load(path, settings_hash=HASH, model_digest=DIGEST)
    assert check_run_log(path) == ["line 2 lacks a count (num_predict)."]


def test_a_finish_without_a_start_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    started(path).call_finish("q1", status="ok", generated=1, reply=None, estimate=1)

    with pytest.raises(RunLogError, match="line 2: a call_finish of q1 without its call_start"):
        RunState.load(path, settings_hash=HASH, model_digest=DIGEST)


def test_a_clean_log_has_no_problems(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    for _ in range(15):
        one_call(log, "q1", 800)
    log.answer(QuestionBudget.resumed("q1", calls=15, tokens=12_000), status="ok", counters={})

    assert check_run_log(path) == []


def test_the_check_finds_calls_and_tokens_over_the_limits(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    for _ in range(16):
        one_call(log, "q1", 751)
    log.answer(QuestionBudget.resumed("q1", calls=15, tokens=12_000), status="ok", counters={})

    assert check_run_log(path) == [
        "q1: 16 calls, over 15.", "q1: 12016 generated tokens, over 12000.",
        "q1: the answer line says 15 calls and 12000 tokens, the call lines 16 and 12016."]


def test_the_check_finds_an_answer_that_does_not_match_its_call_lines(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    one_call(log, "q1", 10)
    log.answer(QuestionBudget.resumed("q1", calls=1, tokens=9), status="ok", counters={})

    assert check_run_log(path) == ["q1: the answer line says 1 calls and 9 tokens, the call lines 1 and 10."]


def test_the_check_reports_a_broken_log_and_an_open_or_unanswered_question(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log = started(path)
    log.answer(QuestionBudget("q1"), status="ok", counters={})
    log.answer(QuestionBudget("q1"), status="ok", counters={})
    log.call_start("q2", 1024, 1)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("{")

    assert check_run_log(path) == ["line 3: a second answer for q1.", "The last line is broken (a crash).",
                                   "q2: calls without an answer line."]
    assert check_run_log(tmp_path / "absent.jsonl") == ["The run log does not exist."]


# The agent's lines (#680 plan, step 3, 20.11.2026): a stage per call, the hashes of what the model saw per answer and
# the tools of the run; short codes and hexadecimal only, never text.

def _started(tmp_path: Path) -> RunLog:
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p")
    return log


def _last(log: RunLog) -> dict:
    return log.entries()[-1]


def test_a_call_line_may_name_its_stage(tmp_path: Path) -> None:
    log = _started(tmp_path)

    log.call_start("q1", 200, 50, stage="select")
    assert _last(log)["stage"] == "select"
    log.call_finish("q1", status="ok", generated=3, reply=None, estimate=50, stage="select")
    assert _last(log)["stage"] == "select"
    log.call_start("q1", 200, 50)
    assert "stage" not in _last(log)


@pytest.mark.parametrize("stage", ["Plan", "plan step", "", 3, "9plan"])
def test_a_stage_is_a_short_code(tmp_path: Path, stage: object) -> None:
    log = _started(tmp_path)

    with pytest.raises(ValueError, match="stage"):
        log.call_start("q1", 200, 50, stage=stage)
    with pytest.raises(ValueError, match="stage"):
        log.call_finish("q1", status="ok", generated=3, reply=None, estimate=50, stage=stage)


def test_an_answer_line_may_keep_the_hashes_of_what_the_model_saw(tmp_path: Path) -> None:
    log = _started(tmp_path)
    budget = QuestionBudget("q1")

    log.answer(budget, status="ok", counters={}, hashes={"plan": "0123456789abcdef", "pack": "f" * 64})
    assert _last(log)["hashes"] == {"plan": "0123456789abcdef", "pack": "f" * 64}
    log.answer(QuestionBudget("q2"), status="ok", counters={})
    assert "hashes" not in _last(log)


@pytest.mark.parametrize("hashes", [{"plan": "0123456789abcde"}, {"plan": "0123456789ABCDEF"}, {"plan": 7},
                                    {"Plan": "0123456789abcdef"}, {"plan": "f" * 65}, {"plan": "0123456789abcdeg"}])
def test_a_hash_is_a_short_name_and_16_to_64_hex_digits(tmp_path: Path, hashes: dict) -> None:
    with pytest.raises(ValueError, match="hash"):
        _started(tmp_path).answer(QuestionBudget("q1"), status="ok", counters={}, hashes=hashes)


def test_a_run_line_may_list_the_tools_of_the_run(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "run.jsonl")

    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p", tools=("cell", "percent_change"))
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p")

    assert [entry.get("tools") for entry in log.entries()] == [["cell", "percent_change"], None]
    with pytest.raises(ValueError, match="tools"):
        log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
                platform="p", tools=("Cell!",))


def test_a_log_with_stages_hashes_and_tools_resumes_and_checks_clean(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p", tools=("cell",))
    log.call_start("q1", 200, 50, stage="select")
    log.call_finish("q1", status="ok", generated=3, reply=None, estimate=50, stage="select")
    budget = QuestionBudget.resumed("q1", 1, 3)
    log.answer(budget, status="ok", counters={"route": ["agent"]}, hashes={"plan": "0123456789abcdef"})
    log.call_start("q2", 1024, 50, stage="plan")

    state = RunState.load(log.path, settings_hash="s", model_digest="d")

    assert (state.answered, state.used) == ({"q1"}, {"q2": (1, 1024)})
    assert check_run_log(log.path) == ["q2: calls without an answer line."]
