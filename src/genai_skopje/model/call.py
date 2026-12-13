"""One model call within the question's budget (package D1, 16.11.2026).

Every attempt is counted before it is sent (start_call) and finished in every case (finish_call in `finally`), with
what the server generated, or with all it was allowed to generate when it did not say. A call that cannot get
min_call_tokens, or whose estimated prompt does not fit the context next to its generated tokens and the margin, is
not sent and not counted. A transport failure is sent again up to transport_retries times; each attempt counts.

A call may bring its own cap instead of per_call_max_tokens, thinking instead of the setting, and a stage that both of
its lines in the run log name (the agent's calls, #680, 20.11.2026); without them a call is as before.
"""

import math
import time
from collections.abc import Callable

from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.model.server import (ChatReply, ModelServer, ServerProtocolError, ServerRequestError,
                                       ServerUnavailable)


class ContextOverflow(Exception):
    """The prompt does not fit the context: before the call by the estimate, or after it by the server's count."""


# The status of an attempt that ended with one of these.
_STATUS = ((ServerUnavailable, "unavailable"), (ServerRequestError, "request_error"),
           (ServerProtocolError, "protocol_error"), (ContextOverflow, "context_overflow"))


def budgeted_chat(server: ModelServer, budget: QuestionBudget, messages: list[dict], schema: dict | None,
                  estimate: Callable[[list[dict]], int], *, log: RunLog | None = None,
                  sleep: Callable[[float], None] = time.sleep, cap: int | None = None, think: bool | None = None,
                  stage: str | None = None, temperature: float | None = None,
                  top_p: float | None = None, top_k: int | None = None) -> ChatReply:
    """One chat call within `budget`; `estimate` gives the prompt's tokens before the call."""
    extra = {k: v for k, v in (("think", think), ("temperature", temperature),
                               ("top_p", top_p), ("top_k", top_k)) if v is not None}

    def send(num_predict: int) -> ChatReply:
        return server.chat(messages, schema, num_predict, **extra)

    return _budgeted_call(server, budget, estimate(messages), send, log=log, sleep=sleep, cap=cap, stage=stage)


def budgeted_generate_raw(server: ModelServer, budget: QuestionBudget, prompt: str, schema: dict | None,
                          estimate: Callable[[str], int], *, stop: tuple[str, ...] = (),
                          log: RunLog | None = None, sleep: Callable[[float], None] = time.sleep,
                          cap: int | None = None, stage: str | None = None) -> ChatReply:
    """One raw generation call within `budget`; shares the same caps, retries, context checks and run-log lines."""
    def send(num_predict: int) -> ChatReply:
        return server.generate_raw(prompt, schema, num_predict, stop=stop)

    return _budgeted_call(server, budget, estimate(prompt), send, log=log, sleep=sleep, cap=cap, stage=stage)


def _budgeted_call(server: ModelServer, budget: QuestionBudget, raw_estimate: int,
                   send: Callable[[int], ChatReply], *, log: RunLog | None, sleep: Callable[[float], None],
                   cap: int | None, stage: str | None) -> ChatReply:
    settings = server.settings
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
        raise ValueError(f"{budget.question_id}: a call's cap is a whole number of 1 or more, not {cap!r}.")
    estimated = math.ceil(raw_estimate * settings.estimate_scale)
    last: ServerUnavailable | None = None
    for attempt in range(settings.transport_retries + 1):
        try:
            num_predict = _allowance(server, budget, estimated, cap)
        except BudgetExceeded as error:
            if last is None:
                raise
            # A retry the budget cannot pay: the transport failure is the reason the call failed.
            raise last from error
        try:
            return _attempt(server, budget, send, num_predict, estimated, log, stage)
        except ServerUnavailable as error:
            last = error
            if attempt < settings.transport_retries:
                sleep(settings.retry_wait_seconds)
    assert last is not None
    raise last


def _allowance(server: ModelServer, budget: QuestionBudget, estimated: int, cap: int | None) -> int:
    """The tokens the next call may generate; BudgetExceeded or ContextOverflow when it must not be sent."""
    settings = server.settings
    if budget.calls >= budget.max_calls:
        raise BudgetExceeded(f"{budget.question_id}: all {budget.max_calls} calls are used.")
    remaining = budget.remaining_tokens
    if remaining < settings.min_call_tokens:
        raise BudgetExceeded(f"{budget.question_id}: {remaining} generated tokens left, under min_call_tokens "
                             f"{settings.min_call_tokens}.")
    num_predict = min(settings.per_call_max_tokens if cap is None else cap, remaining)
    room = settings.num_ctx - num_predict - settings.context_margin_tokens
    if estimated > room:
        raise ContextOverflow(f"{budget.question_id}: the prompt is estimated at {estimated} tokens, over the {room} "
                              f"the context leaves; the call is not sent.")
    return num_predict


def _attempt(server: ModelServer, budget: QuestionBudget, send: Callable[[int], ChatReply],
             num_predict: int, estimated: int, log: RunLog | None, stage: str | None) -> ChatReply:
    settings = server.settings
    # A call without a stage writes its lines as before.
    named = {} if stage is None else {"stage": stage}
    budget.start_call()
    generated, status, reply = num_predict, "error", None
    try:
        if log is not None:
            log.call_start(budget.question_id, num_predict, estimated, **named)
        reply = send(num_predict)
        if reply.eval_count is not None:
            generated = reply.eval_count
        if generated > num_predict:
            status = "overrun"
            raise ServerProtocolError(f"{budget.question_id}: the server generated {generated} tokens, over "
                                      f"num_predict {num_predict}; the output is dropped.")
        limit = settings.num_ctx - num_predict
        if reply.prompt_eval_count is not None and reply.prompt_eval_count > limit:
            # The server cuts a prompt that does not fit, silently: the answer saw only part of it.
            raise ContextOverflow(f"{budget.question_id}: the server counted {reply.prompt_eval_count} prompt "
                                  f"tokens, over the {limit} the context leaves.")
        status = "ok"
        return reply
    except Exception as error:
        if status == "error":
            status = next((name for kind, name in _STATUS if isinstance(error, kind)), status)
        raise
    finally:
        try:
            budget.finish_call(generated)
        finally:
            if log is not None:
                log.call_finish(budget.question_id, status=status, generated=generated, reply=reply,
                                estimate=estimated, **named)
