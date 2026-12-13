"""One model call within the question's budget (package D1 plan, 16.11.2026): each attempt is counted before it is
sent and finished in every case, and a call that cannot fit the budget or the context is not sent."""

import json
from pathlib import Path

import pytest

from fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog, RunState
from genai_skopje.model.call import ContextOverflow, budgeted_chat
from genai_skopje.model.config import load_model_settings
from genai_skopje.model.server import ModelServer, ServerProtocolError, ServerRequestError, ServerUnavailable

MESSAGES = [{"role": "user", "content": "Q?"}]
SCHEMA = {"type": "object"}


def server(fake: FakeServer, **overrides: object) -> ModelServer:
    return ModelServer(load_model_settings(None, {"endpoint": fake.url, "name": "m:3b"} | overrides))


class Recorder:
    def __init__(self) -> None:
        self.lines: list[tuple] = []

    def call_start(self, question_id: str, num_predict: int, estimate: int) -> None:
        self.lines.append(("start", question_id, num_predict, estimate))

    def call_finish(self, question_id: str, *, status: str, generated: int, reply: object, estimate: int) -> None:
        self.lines.append(("finish", question_id, status, generated, reply is not None, estimate))


def chat(fake: FakeServer, budget: QuestionBudget, estimate: int = 100, sleeps: list | None = None,
         log: Recorder | None = None, **overrides: object):
    return budgeted_chat(server(fake, **overrides), budget, MESSAGES, SCHEMA, lambda messages: estimate, log=log,
                         sleep=(sleeps.append if sleeps is not None else lambda seconds: None))


def num_predicts(fake: FakeServer) -> list[int]:
    return [body["options"]["num_predict"] for body in fake.bodies("/api/chat")]


def test_a_call_gets_the_per_call_cap_and_counts_what_the_server_generated(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body("{}", eval_count=37)))
    budget = QuestionBudget("q1")

    reply = chat(fake, budget)

    assert reply.content == "{}"
    assert num_predicts(fake) == [1024]
    assert (budget.calls, budget.tokens) == (1, 37)


def test_after_five_calls_the_sixth_goes(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=1)))
    budget = QuestionBudget("q1", max_calls=6)
    for _ in range(5):
        chat(fake, budget)

    chat(fake, budget)

    assert budget.calls == 6
    assert len(fake.bodies("/api/chat")) == 6


def test_after_six_calls_with_a_limit_of_six_the_seventh_is_not_sent(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=1)))
    budget = QuestionBudget("q1", max_calls=6)
    for _ in range(6):
        chat(fake, budget)
    sent = len(fake.requests)

    with pytest.raises(BudgetExceeded, match="all 6 calls"):
        chat(fake, budget)

    assert len(fake.requests) == sent
    assert (budget.calls, budget.tokens) == (6, 6)


def test_exactly_min_call_tokens_left_goes_with_that_many(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=128)))
    budget = QuestionBudget("q1", max_tokens=128)

    chat(fake, budget)

    assert num_predicts(fake) == [128]
    assert (budget.calls, budget.tokens) == (1, 128)


def test_one_token_under_min_call_tokens_is_not_sent_and_not_counted(fake: FakeServer) -> None:
    budget = QuestionBudget("q1", max_tokens=127)

    with pytest.raises(BudgetExceeded, match="127 generated tokens left, under min_call_tokens 128"):
        chat(fake, budget)

    assert fake.requests == []
    assert (budget.calls, budget.tokens) == (0, 0)


def test_a_missing_eval_count_counts_num_predict(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=None)))
    budget = QuestionBudget("q1", max_tokens=500)

    chat(fake, budget)

    assert num_predicts(fake) == [500]
    assert (budget.calls, budget.tokens) == (1, 500)


def test_a_timeout_then_a_success_counts_two_calls(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(), delay=1.0), Reply(chat_body(eval_count=40)))
    budget = QuestionBudget("q1")
    sleeps: list[float] = []

    reply = chat(fake, budget, sleeps=sleeps, request_timeout_seconds=0.2, retry_wait_seconds=3)

    assert reply.eval_count == 40
    assert (budget.calls, budget.tokens) == (2, 1024 + 40)
    assert sleeps == [3.0]


def test_the_retry_gets_what_is_left_after_the_failed_attempt(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply({"error": "x"}, 500), Reply(chat_body(eval_count=5)))
    budget = QuestionBudget("q1", max_tokens=1500)

    chat(fake, budget)

    assert num_predicts(fake) == [1024, 476]
    assert (budget.calls, budget.tokens) == (2, 1029)


def test_when_every_attempt_fails_all_are_counted(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply({"error": "busy"}, 500))
    budget = QuestionBudget("q1")
    log = Recorder()

    with pytest.raises(ServerUnavailable, match="500"):
        chat(fake, budget, log=log, transport_retries=2)

    assert (budget.calls, budget.tokens) == (3, 3 * 1024)
    assert [line[2] for line in log.lines if line[0] == "finish"] == ["unavailable"] * 3


def test_a_retry_the_budget_cannot_pay_ends_with_the_transport_error(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply({"error": "busy"}, 500))
    budget = QuestionBudget("q1", max_calls=1)

    with pytest.raises(ServerUnavailable) as raised:
        chat(fake, budget)

    assert isinstance(raised.value.__cause__, BudgetExceeded)
    assert budget.calls == 1
    assert len(fake.bodies("/api/chat")) == 1


@pytest.mark.parametrize("reply, error, status", [
    (Reply({"error": "bad"}, 400), ServerRequestError, "request_error"),
    (Reply(raw=b"oops"), ServerProtocolError, "protocol_error"),
])
def test_a_fatal_or_protocol_error_is_counted_and_not_retried(fake: FakeServer, reply: Reply, error: type,
                                                              status: str) -> None:
    fake.on("/api/chat", reply)
    budget = QuestionBudget("q1")
    log = Recorder()

    with pytest.raises(error):
        chat(fake, budget, log=log)

    assert (budget.calls, budget.tokens) == (1, 1024)
    assert log.lines[-1] == ("finish", "q1", status, 1024, False, 100)


def test_more_generated_than_num_predict_drops_the_output_and_counts_the_call(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=1025)))
    budget = QuestionBudget("q1")
    log = Recorder()

    with pytest.raises(ServerProtocolError, match="1025 tokens, over num_predict 1024"):
        chat(fake, budget, log=log)

    assert (budget.calls, budget.tokens) == (1, 1025)
    assert log.lines[-1] == ("finish", "q1", "overrun", 1025, True, 100)


@pytest.mark.parametrize("estimate, scale", [(15104, 1.0), (7552, 2.0)])
def test_an_estimate_exactly_at_the_context_limit_goes(fake: FakeServer, estimate: int, scale: float) -> None:
    # 16384 - 1024 - 256 = 15104 tokens for the prompt.
    fake.on("/api/chat", Reply(chat_body()))

    chat(fake, QuestionBudget("q1"), estimate=estimate, estimate_scale=scale)

    assert len(fake.bodies("/api/chat")) == 1


@pytest.mark.parametrize("estimate, scale", [(15105, 1.0), (7553, 2.0), (7552, 2.0001)])
def test_an_estimate_over_the_context_limit_is_not_sent_and_not_counted(fake: FakeServer, estimate: int,
                                                                        scale: float) -> None:
    budget = QuestionBudget("q1")

    with pytest.raises(ContextOverflow, match="over the 15104"):
        chat(fake, budget, estimate=estimate, estimate_scale=scale)

    assert fake.requests == []
    assert (budget.calls, budget.tokens) == (0, 0)


def test_the_context_limit_follows_the_smaller_num_predict(fake: FakeServer) -> None:
    # 500 tokens left: the prompt may take 16384 - 500 - 256 = 15628.
    fake.on("/api/chat", Reply(chat_body()))

    chat(fake, QuestionBudget("q1", max_tokens=500), estimate=15628)

    assert num_predicts(fake) == [500]


def test_a_prompt_the_server_counted_exactly_at_the_limit_is_kept(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(prompt_eval_count=16384 - 1024)))

    assert chat(fake, QuestionBudget("q1")).prompt_eval_count == 15360


def test_a_prompt_the_server_counted_over_the_limit_is_an_overflow_after_the_call(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=9, prompt_eval_count=16384 - 1024 + 1)))
    budget = QuestionBudget("q1")
    log = Recorder()

    with pytest.raises(ContextOverflow, match="15361 prompt tokens"):
        chat(fake, budget, log=log)

    assert (budget.calls, budget.tokens) == (1, 9)
    assert log.lines[-1] == ("finish", "q1", "context_overflow", 9, True, 100)


def test_an_exception_while_reading_the_reply_never_leaves_a_call_open(fake: FakeServer) -> None:
    class Broken(ModelServer):
        def chat(self, messages: list[dict], schema: dict | None, num_predict: int):
            raise KeyError("reply")

    budget = QuestionBudget("q1")
    log = Recorder()

    with pytest.raises(KeyError):
        budgeted_chat(Broken(load_model_settings(None, {"endpoint": fake.url})), budget, MESSAGES, SCHEMA,
                      lambda messages: 1, log=log)

    assert (budget.calls, budget.tokens) == (1, 1024)
    assert log.lines[-1] == ("finish", "q1", "error", 1024, False, 1)
    # The budget takes the next call: none is left open.
    budget.start_call()


def test_the_run_log_records_the_calls_of_a_chat(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=4, prompt_eval_count=77)))
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="h", prompt_hashes={}, commit="c", gpu="g",
            platform="p")

    chat(fake, QuestionBudget("q1"), estimate=50, log=log)

    finish = json.loads((tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert finish | {"seconds": 0} == {"type": "call_finish", "id": "q1", "status": "ok", "generated": 4,
                                       "done_reason": "stop", "eval_count": 4, "prompt_eval_count": 77,
                                       "seconds": 0, "estimate": 50}
    assert RunState.load(tmp_path / "run.jsonl", settings_hash="h", model_digest="d").used == {"q1": (1, 4)}


def test_the_recorder_sees_each_start_before_the_request_and_each_finish(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply({"error": "x"}, 503), Reply(chat_body(eval_count=3)))
    log = Recorder()

    chat(fake, QuestionBudget("q1"), estimate=10, log=log, estimate_scale=1.5)

    assert log.lines == [("start", "q1", 1024, 15), ("finish", "q1", "unavailable", 1024, False, 15),
                         ("start", "q1", 1024, 15), ("finish", "q1", "ok", 3, True, 15)]


# A cap, thinking and a stage per call: the agent's calls (#680 plan, step 3, 20.11.2026).

def capped(fake: FakeServer, budget: QuestionBudget, cap: int | None, estimate: int = 100, **extra: object):
    return budgeted_chat(server(fake), budget, MESSAGES, SCHEMA, lambda messages: estimate, cap=cap,
                         sleep=lambda seconds: None, **extra)


@pytest.mark.parametrize("cap, used, sent", [(None, 0, 1024), (200, 0, 200), (100, 0, 100), (3072, 0, 3072),
                                             (3072, 11_000, 1000), (1000, 11_000, 1000), (999, 11_000, 999)])
def test_a_call_gets_its_own_cap_within_the_tokens_left(fake: FakeServer, cap: int | None, used: int,
                                                        sent: int) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=1)))

    capped(fake, QuestionBudget.resumed("q1", 0, used), cap)

    assert num_predicts(fake) == [sent]


def test_a_cap_below_one_token_is_an_error(fake: FakeServer) -> None:
    with pytest.raises(ValueError, match="cap"):
        capped(fake, QuestionBudget("q1"), 0)
    assert fake.bodies("/api/chat") == []


def test_the_context_is_checked_with_the_call_s_own_cap(fake: FakeServer) -> None:
    # 16384 - 3072 - 256 = 13056 tokens of prompt fit next to a cap of 3072.
    fake.on("/api/chat", Reply(chat_body(eval_count=1, prompt_eval_count=100)))
    capped(fake, QuestionBudget("q1"), 3072, estimate=13_056)

    with pytest.raises(ContextOverflow, match="13057"):
        capped(fake, QuestionBudget("q2"), 3072, estimate=13_057)
    assert len(fake.bodies("/api/chat")) == 1


def test_a_call_may_think_and_the_default_is_the_setting(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=1)))
    budget = QuestionBudget("q1")

    capped(fake, budget, None)
    capped(fake, budget, None, think=True)

    assert [body["think"] for body in fake.bodies("/api/chat")] == [False, True]


def test_a_stage_goes_into_both_lines_of_the_call_and_none_without_one(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(eval_count=3)))
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p")
    budget = QuestionBudget("q1")

    capped(fake, budget, 200, log=log, stage="select")
    capped(fake, budget, None, log=log)

    lines = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()[1:]]
    assert [line.get("stage") for line in lines] == ["select", "select", None, None]
    assert ["stage" in line for line in lines] == [True, True, False, False]
    assert lines[0]["num_predict"] == 200
