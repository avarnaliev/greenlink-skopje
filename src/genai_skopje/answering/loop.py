"""One question with the model (package D2, 16.11.2026).

The first call gets the pack (the answer prompt). When its reply asks for more of a workbook, packing follows the
requests up and the next call gets the pack with what was added (the follow_up prompt), until a reply asks for
nothing, its requests add nothing, or follow_up_max_rounds rounds are done; the problems of the requests are logged
with their positions. A reply that cannot be used (not the JSON object, cut at its token limit, or in the wrong
shape) is asked again with the repair prompt, format_retries times. Every call goes through budgeted_chat within the
question's budget. When the budget is spent, the prompt would not fit the context, or the server refuses a request,
the question ends with the last reply that could be used, if any; an unavailable server is left to the run.

Without a readable source outside the guides (no_readable_source), one prompt (no_source) with its repairs, no
request, guide citations only and no fallback; the honest no_source_text has no evidence.
"""

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TypeVar

from genai_skopje.answering.checks import (HARD_CODES, ShareWords, answer_problems, is_soft_only, problem_reasons,
                                           worse_after_soft_repair)
from genai_skopje.answering.citations import evidence_for
from genai_skopje.answering.config import RunSettings
from genai_skopje.answering.output import ModelOutput, OutputError, output_schema, problem_codes, read_output
from genai_skopje.answering.postprocess import clean_answer
from genai_skopje.answering.prompts import ANSWER_CHECK_PROMPT, EMPTY, Prompts
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import Question
from genai_skopje.model.call import ContextOverflow, budgeted_chat, budgeted_generate_raw
from genai_skopje.model.server import ModelServer, ServerProtocolError, ServerRequestError
from genai_skopje.packing import Packed, estimate_tokens, follow_up, parse_requests
from genai_skopje.retrieval import RetrievalResult
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.sql.documents import extract_numbers_from_text
from genai_skopje.sql.multipart import extract_context_conventions, is_yes_no_only_question

OK = "ok"
UNANSWERED = "unanswered"
_ECHO_YES_NO = frozenset({
    "yes or no", "no or yes", "yes/no", "no/yes",
    "да или не", "не или да", "да/не", "не/да",
})
_BARE_YES_NO = frozenset({"yes", "no", "да", "не"})
# Why an agent's call was not sent: it would take what the fallback needs.
NO_ROOM = "no_room"
T = TypeVar("T")
# The done_reason of a reply cut at its token limit.
LENGTH = "length"
# Why a question ended before its rounds did, as the answer line logs it.
_STOPS = ((BudgetExceeded, "budget_exhausted"), (ContextOverflow, "context_overflow"),
          (ServerRequestError, "request_error"))
_NO_EVIDENCE = {"unknown_labels": 0, "citations": 0, "fallback": 0}


@dataclass(frozen=True)
class Outcome:
    answer: str
    evidence: tuple[str, ...]
    # "ok", or why no answer of the model was used: unanswered, budget_exhausted, context_overflow, request_error.
    status: str
    # Counts and short codes for the answer line of the run log, never text of the question or of a source.
    counters: dict[str, object]
    # The agent's hashes of what the model saw, by name (#680, 20.11.2026); none on the pack's own path.
    hashes: Mapping[str, str] = field(default_factory=dict)


def no_readable_source(packed: Packed, result: RetrievalResult) -> bool:
    """No source of the question can be read outside its guides."""
    guides = {guide.source_id for guide in result.guides}
    return not any(alias.problem is None and alias.source_id not in guides for alias in packed.aliases)


class Asking:
    """The calls of one question: each prompt with its repairs, and what went wrong with the replies. The agent
    (#680, 20.11.2026) asks with a system prompt of its own, its own reader, and per call a cap (a function of the
    budget left, which gives None when no call may go), thinking and a stage; without them a call is as before."""

    def __init__(self, server: ModelServer, budget: QuestionBudget, settings: RunSettings, prompts: Prompts,
                 log: RunLog | None, sleep: Callable[[float], None], system: str = "system") -> None:
        self.server, self.budget, self.settings, self.prompts = server, budget, settings, prompts
        self.log, self.sleep = log, sleep
        self.system = prompts.fill(system)
        self.failures: list[str] = []
        self.repairs = 0
        # Retries in ask() that fell back from thinking after done_reason == "length" (Round 010b, 23.11.2026).
        self.think_length_fallbacks = 0
        # Force-close raw continuations after truncated thinking (Experiment 014, 23.11.2026).
        self.think_truncated = 0
        self.think_force_closed = 0
        self.think_force_close_ok = 0
        self.think_force_close_repairs = 0
        # By stage: the asks that sent at least one call, such as the agent's revisions (#681, 20.11.2026).
        self.sent: dict[str, int] = {}

    def ask(self, prompt: str, schema: dict, *, read: Callable[[str], T] = read_output,
            cap: Callable[[], int | None] | None = None, think: bool | None = None,
            stage: str | None = None,
            fallback_cap: Callable[[], int | None] | None = None,
            force_close: bool = False,
            close_cap: Callable[[], int | None] | None = None,
            temperature: float | None = None, top_p: float | None = None,
            top_k: int | None = None) -> T | None:
        """The model's reply to `prompt`, after up to format_retries repairs; None when no reply could be used. An ask
        with a stage counts once in `sent` as soon as one of its calls was started, however it ends (#681, 20.11.2026);
        one that sent no call does not."""
        calls = self.budget.calls
        try:
            return self._ask(prompt, schema, read, cap, think, stage, fallback_cap,
                             force_close, close_cap, temperature, top_p, top_k)
        finally:
            if stage is not None and self.budget.calls > calls:
                self.sent[stage] = self.sent.get(stage, 0) + 1

    def _ask(self, prompt: str, schema: dict, read: Callable[[str], T], cap: Callable[[], int | None] | None,
             think: bool | None, stage: str | None,
             fallback_cap: Callable[[], int | None] | None = None,
             force_close: bool = False,
             close_cap: Callable[[], int | None] | None = None,
             temperature: float | None = None, top_p: float | None = None,
             top_k: int | None = None) -> T | None:
        cur_cap, cur_think, cur_stage = cap, think, stage
        pending_fallback = False
        force_closed_here = False
        attempt = 0
        while attempt <= self.settings.answering.format_retries:
            limit = None if cur_cap is None else cur_cap()
            if cur_cap is not None and limit is None:
                self.failures.append(NO_ROOM)
                return None
            user = self.prompts.fill("repair", prompt=prompt) if attempt else prompt
            messages = [{"role": "system", "content": self.system}, {"role": "user", "content": user}]
            agent: dict[str, object] = {} if cur_cap is None else {"cap": limit, "think": cur_think, "stage": cur_stage}
            if attempt == 0 and cur_think is True:
                if temperature is not None:
                    agent["temperature"] = temperature
                if top_p is not None:
                    agent["top_p"] = top_p
                if top_k is not None:
                    agent["top_k"] = top_k
            sent_before = self.budget.calls
            try:
                reply = budgeted_chat(self.server, self.budget, messages, schema, self._estimate, log=self.log,
                                      sleep=self.sleep, **agent)
            except ServerProtocolError:
                reply = None
            finally:
                if pending_fallback and self.budget.calls > sent_before:
                    self.think_length_fallbacks += 1
                    pending_fallback = False
            self.repairs += attempt > 0
            if force_closed_here and attempt == 1:
                self.think_force_close_repairs += 1
            if reply is None:
                self.failures.append("protocol_error")
                attempt += 1
                continue
            if (force_close and not force_closed_here and cur_think is True
                    and reply.done_reason == LENGTH and reply.thinking and not reply.content.strip()):
                self.think_truncated += 1
                force_closed_here = True
                cont_cap = close_cap if close_cap is not None else cur_cap
                cont_limit = None if cont_cap is None else cont_cap()
                if cont_cap is not None and cont_limit is None:
                    self.failures.append(NO_ROOM)
                    return None
                template = self.server.chat_template()
                raw_prompt = template.render_closed_thinking(messages, reply.thinking)
                raw_est = self._estimate_closed(raw_prompt, reply.prompt_eval_count, reply.eval_count,
                                                template.think_end)
                scaled_est = math.ceil(raw_est * self.settings.model.estimate_scale)
                ctx_room = self.settings.model.num_ctx - scaled_est - self.settings.model.context_margin_tokens
                if cont_limit is not None and self.settings.model.min_call_tokens <= ctx_room < cont_limit:
                    cont_limit = ctx_room
                self.think_force_closed += 1
                close_stage = f"{cur_stage}_close" if cur_stage is not None else None
                try:
                    cont_reply = budgeted_generate_raw(
                        self.server, self.budget, raw_prompt, schema, lambda _p, e=raw_est: e,
                        stop=template.stop_tokens, log=self.log, sleep=self.sleep,
                        cap=cont_limit, stage=close_stage,
                    )
                except ServerProtocolError:
                    cont_reply = None
                if cont_reply is None:
                    self.failures.append("protocol_error")
                elif cont_reply.done_reason == LENGTH:
                    self.failures.append(LENGTH)
                else:
                    try:
                        parsed = read(cont_reply.content)
                        self.think_force_close_ok += 1
                        return parsed
                    except OutputError as error:
                        self.failures.append(error.code)
                cur_think = False
                cur_cap = cont_cap
                attempt += 1
                continue
            if reply.done_reason == LENGTH:
                self.failures.append(LENGTH)
                if cur_think is True and self.settings.answering.sql_think_length_fallback and not force_close:
                    cur_think = False
                    cur_cap = fallback_cap or cur_cap
                    cur_stage = f"{cur_stage}_nothink" if cur_stage is not None else None
                    pending_fallback = True
                    # Round 010c (23.11.2026): clean no-think retry uses the original prompt and fresh format_retries.
                    attempt = 0
                    continue
                attempt += 1
                continue
            try:
                return read(reply.content)
            except OutputError as error:
                self.failures.append(error.code)
                attempt += 1
        return None

    def _estimate_closed(self, raw_prompt: str, prev_prompt: int | None, prev_eval: int | None,
                         think_end: str) -> int:
        if prev_prompt is not None and prev_eval is not None:
            return prev_prompt + prev_eval + estimate_tokens(think_end, self.settings.packing) + 16
        return estimate_tokens(raw_prompt, self.settings.packing)

    def _estimate(self, messages: list[dict]) -> int:
        return sum(estimate_tokens(message["content"], self.settings.packing) for message in messages)


def question_text(question: Question) -> str:
    """The question with its Context, which says how to give the answer."""
    return "\n".join(part for part in (question.question, question.context) if part) or EMPTY


class _PackCheck:
    """The answer check of the pack (package A, 25.11.2026): the problems of an answer, the repairs asked within the
    question's budget, and the codes of the answers it did not accept."""

    def __init__(self, question: Question, settings: RunSettings) -> None:
        self.question, self.settings = question, settings
        self.conventions = extract_context_conventions(question.context)
        self.numbers = [(value, places, pct) for _, value, places, pct
                        in extract_numbers_from_text(question_text(question), strip_part_labels=True)]
        answering = settings.answering
        # A share of exactly 100 % or 0 % is marked for one repair (package B2, 27.11.2026).
        self.share_words = (ShareWords(answering.answer_check_share_words, answering.answer_check_share_unbounded_words)
                            if answering.answer_check_share_extreme else None)
        self.rejects: list[str] = []
        self.repairs = 0
        self.reasons = ""
        # The problems of the answer last sent back.
        self.sent_back: tuple[str, ...] = ()

    def problems(self, answer: str) -> tuple[str, ...]:
        return answer_problems(self.question.question, self.question.context, answer, self.conventions,
                               self.numbers, self.settings.answering.answer_check_soft,
                               question_types=self.settings.answering.answer_check_question_types,
                               share_words=self.share_words)

    def repair(self, output: ModelOutput, budget: QuestionBudget) -> bool:
        """True when `output` is asked again: it has problems, a repair is left and the budget has a call for it."""
        found = self.problems(clean_answer(output.answer, self.settings.answering.max_answer_chars) or "")
        room = budget.calls < budget.max_calls and budget.remaining_tokens >= self.settings.model.min_call_tokens
        if not found or self.repairs >= self.settings.answering.answer_check_repairs or not room:
            return False
        self.rejects += found
        self.repairs += 1
        self.reasons = problem_reasons(found, self.conventions, self.question.question, self.question.context)
        self.sent_back = found
        return True

    def worse(self, output: ModelOutput) -> bool:
        """True when `output`, the repair of an answer sent back only for soft problems, has a hard problem or no
        number: the answer before it is kept."""
        answer = clean_answer(output.answer, self.settings.answering.max_answer_chars) or ""
        return is_soft_only(self.sent_back) and worse_after_soft_repair(self.problems(answer), answer)

    def refused(self, answer: str | None) -> bool:
        """True when the final answer keeps a hard problem; a soft one is kept."""
        found = self.problems(answer or "")
        if not any(code in HARD_CODES for code in found):
            return False
        self.rejects += found
        return True

    def counters(self) -> dict[str, object]:
        return {"pack_check_rejects": self.rejects, "pack_check_repairs": self.repairs}


def answer_question(question: Question, packed: Packed, result: RetrievalResult, *, store: IndexStore,
                    server: ModelServer, budget: QuestionBudget, settings: RunSettings, prompts: Prompts,
                    log: RunLog | None = None, sleep: Callable[[float], None] = time.sleep) -> Outcome:
    answering = settings.answering
    asking = Asking(server, budget, settings, prompts, log, sleep)
    no_source = no_readable_source(packed, result)
    check = _PackCheck(question, settings) if answering.answer_check else None
    yn_allowed = is_yes_no_only_question(question.question, question.context)

    def _checked_output(raw: str) -> ModelOutput:
        parsed = read_output(raw)
        if answering.pack_reject_bare_yes_no:
            cand = clean_answer(parsed.answer, answering.max_answer_chars)
            if cand is not None:
                norm = " ".join(cand.strip(" .!?,;:\"'()[]{}").split()).casefold()
                if norm in _ECHO_YES_NO or (norm in _BARE_YES_NO and not yn_allowed):
                    raise OutputError("bare_yes_no")
        return parsed

    texts = {"question": question_text(question), "sources": packed.sources_text or EMPTY,
             "guides": packed.guides_text or EMPTY}
    problems: list[str] = []
    stop: str | None = None
    best: tuple[ModelOutput, Packed] | None = None
    current = packed
    try:
        if no_source:
            output = asking.ask(prompts.fill("no_source", **texts, no_source_text=answering.no_source_text),
                                output_schema(answering.request_kinds, requests=False), read=_checked_output)
            best = (output, packed) if output is not None else None
        else:
            schema = output_schema(answering.request_kinds, requests=True)
            best_prompt = ""
            while True:
                fields = texts | {"evidence": packed.evidence_text or EMPTY}
                prompt = (prompts.fill("follow_up", **fields, added=current.added_text) if current.rounds
                          else prompts.fill("answer", **fields))
                output = asking.ask(prompt, schema, read=_checked_output)
                if output is None:
                    break
                best, best_prompt = (output, current), prompt
                requests, found = parse_requests(output.requests_data, settings.packing)
                problems += problem_codes(found)
                if not requests:
                    break
                after = follow_up(question, current, requests, store=store, settings=settings.packing)
                problems += problem_codes(after.problems)
                if after.added_text == current.added_text:
                    break
                current = after
            # The answer check asks again with the exact reasons, without requests (package A, 25.11.2026), with the
            # prompt, and so the evidence, of the answer it repairs.
            while check is not None and best is not None and check.repair(best[0], budget):
                output = asking.ask(f"{best_prompt}\n\n{prompts.fill(ANSWER_CHECK_PROMPT, reasons=check.reasons)}",
                                    output_schema(answering.request_kinds, requests=False), read=_checked_output)
                if output is None or check.worse(output):
                    break
                best = (output, best[1])
    except (BudgetExceeded, ContextOverflow, ServerRequestError) as error:
        stop = next(code for kind, code in _STOPS if isinstance(error, kind))
    counts = packed.counts
    counters: dict[str, object] = {
        "included": counts.included, "dropped": counts.dropped, "cut": counts.cut,
        "evidence_tokens": counts.evidence_tokens, "guide_tokens": counts.guide_tokens, "rounds": current.rounds,
        "follow_up_tokens": current.follow_up_tokens, "problems": problems, "format_failures": asking.failures,
        "repairs": asking.repairs, "stopped": [stop] if stop else [], "no_source": int(no_source)}
    output, used = best if best is not None else (None, current)
    answer = clean_answer(output.answer, answering.max_answer_chars) if output is not None else None
    if check is not None:
        counters |= check.counters()
        if output is not None and not no_source and check.refused(answer):
            answer = None
    if answer is None:
        text = answering.no_source_text if no_source else answering.unanswered_text
        return Outcome(text, (), (stop or UNANSWERED) if output is None else UNANSWERED, counters | _NO_EVIDENCE)
    if no_source and answer == answering.no_source_text:
        return Outcome(answer, (), OK, counters | _NO_EVIDENCE)
    evidence = evidence_for(answer, output.citations, used, settings, guides_only=no_source)
    return Outcome(answer, evidence.lines, OK, counters | {"unknown_labels": evidence.unknown,
                                                           "citations": len(evidence.lines),
                                                           "fallback": int(evidence.fallback)})
