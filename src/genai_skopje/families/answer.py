"""The answer of a family of facts (30.11.2026, experiment): the first provider that is on and recognises the
question gives the facts; the sheet labels them; one required call (prompts family_answer_system and family_answer)
gives the answer and the labels of the facts it used; the program writes the evidence lines from the places of those
facts. At most family_max_calls calls, each within the question's budget and outside the fallback's reserve.

When the family cannot answer (not recognised, an empty sheet, a reply that cannot be used, no budget, any unexpected
error) the attempt gives no outcome and the question goes the old way with what is left of its budget; only
ServerUnavailable goes up to the run. The trace and the counters (family_route, family_calls, family_tokens,
family_fallback, family_name, ...) say what happened.
"""

import hashlib
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from genai_skopje.answering.citations import clean_claim
from genai_skopje.answering.config import RunSettings
from genai_skopje.answering.agent import Trace
from genai_skopje.answering.loop import Asking, Outcome, question_text
from genai_skopje.answering.output import OutputError, read_json
from genai_skopje.answering.postprocess import clean_answer
from genai_skopje.answering.prompts import EMPTY, Prompts
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import Question, Source
from genai_skopje.evidence import EvidenceError, evidence_line
from genai_skopje.families.provider import FamilyAsk, FamilyProvider, Menu, NotRecognized, Recognized
from genai_skopje.families.registry import providers as default_providers
from genai_skopje.families.sheet import Sheet, build_sheet
from genai_skopje.gtfs.facts import Fact, RowRef, _text
from genai_skopje.model.call import ContextOverflow
from genai_skopje.model.server import ModelServer, ServerRequestError, ServerUnavailable
from genai_skopje.packing import Packed
from genai_skopje.retrieval import RetrievalResult

# The reasons of a fallback of the generic part, as short codes.
NOT_RECOGNIZED = "not_recognized"
EMPTY_SHEET = "empty_sheet"
NO_ANSWER = "no_answer"
CRASH = "crash"
_STOPS = ((BudgetExceeded, "budget_exhausted"), (ContextOverflow, "context_overflow"),
          (ServerRequestError, "request_error"))
ANSWER_SCHEMA = {"type": "object",
                 "properties": {"answer": {"type": "string"}, "facts": {"type": "array", "items": {"type": "string"}}},
                 "required": ["answer", "facts"], "additionalProperties": False}
_HASH_CHARS = 16


@dataclass(frozen=True)
class FamilyAttempt:
    """`outcome` is None when the question goes on the old way; `counters` go into its answer line either way."""
    outcome: Outcome | None
    counters: dict[str, object]


@dataclass
class _Path:
    """The calls and tokens of this path, the facts it listed and cited, for the trace and the counters."""
    name: str
    calls0: int
    tokens0: int
    listed: tuple[str, ...] = ()
    cited: list[str] = field(default_factory=list)
    omitted: int = 0
    # More of the trace (skeleton v2: the parts, with the sheet each saw).
    extra: dict[str, object] = field(default_factory=dict)


def _capper(budget: QuestionBudget, settings: RunSettings, limit: int, calls0: int, allowed: int
            ) -> Callable[[], int | None]:
    """The room of a call: its token limit, none when the path used its calls or the budget would take the fallback's
    reserve."""
    answering = settings.answering

    def cap() -> int | None:
        if budget.calls - calls0 >= allowed:
            return None
        calls = budget.max_calls - budget.calls - answering.fallback_reserve_calls
        tokens = min(limit, budget.remaining_tokens - answering.fallback_reserve_tokens)
        return tokens if calls >= 1 and tokens >= settings.model.min_call_tokens else None

    return cap


class _Ask:
    """The FamilyAsk of a path: the optional calls of a family, which leave room for the answer call and its repairs."""

    def __init__(self, server: ModelServer, budget: QuestionBudget, settings: RunSettings, prompts: Prompts,
                 log: RunLog | None, sleep: Callable[[float], None], calls0: int) -> None:
        self._args = (server, budget, settings, prompts, log, sleep)
        self.prompts, self._budget, self._settings, self._calls0 = prompts, budget, settings, calls0
        # The calls kept for what the family has still to ask after an optional call: the answer and its repairs; the
        # skeleton v2 sets it to the parts still to answer.
        self.reserve = 1 + settings.answering.format_retries

    def __call__(self, system: str, prompt: str, schema: dict, max_tokens: int) -> dict | None:
        answering = self._settings.answering
        allowed = answering.family_max_calls - self.reserve
        asking = Asking(*self._args, system="family_answer_system")
        asking.system = system
        try:
            return asking.ask(prompt, schema, read=read_json,
                              cap=_capper(self._budget, self._settings, max_tokens, self._calls0, allowed),
                              think=False, stage="family_ask")
        except tuple(kind for kind, _ in _STOPS):
            return None


def _guide_text(packed: Packed, limit: int) -> str:
    text = packed.guides_text.strip()
    return text[:limit].rstrip() if text else EMPTY


def _read_answer(raw: str) -> tuple[str, list[object]]:
    data = read_json(raw)
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise OutputError("no_answer")
    cited = data.get("facts")
    return answer, cited if isinstance(cited, list) else []


def _claim(fact: Fact, limit: int) -> str:
    unit = f" {fact.unit}" if fact.unit else ""
    return clean_claim(f"{fact.name}: {_text(fact.value)}{unit}", limit)


def _used_by_value(sheet: Sheet, answer: str) -> list[int]:
    """The facts whose value is written in the answer as a whole word or number."""
    found = []
    for index, fact in enumerate(sheet.facts):
        value = None if fact.value is None or isinstance(fact.value, bool) else str(fact.value)
        if value and re.search(rf"(?<![\w.]){re.escape(value)}(?![\w]|\.\d)", answer):
            found.append(index)
    return found


def _chosen(sheet: Sheet, cited: Sequence[object], answer: str) -> list[int]:
    """The facts the evidence is written for: those the model named, else those whose value is in the answer, else the
    first facts of the sheet."""
    return sheet.indexes(cited) or _used_by_value(sheet, answer) or list(range(len(sheet.facts)))


def _places(fact: Fact, refs_per_fact: int, rows_first: bool) -> Sequence[RowRef]:
    """The places of a fact to write: with `rows_first` those with a row, and the places of the file as a whole only
    when the fact has none with a row."""
    refs = ([ref for ref in fact.refs if ref.row is not None] or fact.refs) if rows_first else fact.refs
    return refs[:refs_per_fact]


def evidence_lines(sheet: Sheet, chosen: Sequence[int], recognized: Recognized, *, claim_chars: int, max_lines: int,
                   refs_per_fact: int, rows_first: bool = False) -> tuple[str, ...]:
    """One line for each place of each chosen fact, without repeats, at most `max_lines`."""
    lines: list[str] = []
    for index in chosen:
        fact = sheet.facts[index]
        claim = _claim(fact, claim_chars)
        for ref in _places(fact, refs_per_fact, rows_first):
            place = recognized.locate(ref)
            if place is None or not claim:
                continue
            try:
                line = evidence_line(place[0], place[1], claim)
            except EvidenceError:
                continue
            if line not in lines:
                lines.append(line)
            if len(lines) >= max_lines:
                return tuple(lines)
    return tuple(lines)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HASH_CHARS]


def _program_answer(recognized: Recognized, sheet: Sheet, limit: int) -> tuple[str, Sequence[int]] | None:
    """The optional `program_answer(sheet)` of a Recognized (30.11.2026): the cleaned text and the fact indexes it was
    written from, or None to go on with the model (also when it raises or the text is empty)."""
    method = getattr(recognized, "program_answer", None)
    if not callable(method):
        return None
    try:
        found = method(sheet)
        if found is None:
            return None
        text, indexes = found
        cleaned = clean_answer(text, limit) if isinstance(text, str) else None
        return (cleaned, list(indexes)) if cleaned and re.search(r"\w", cleaned) else None
    except Exception:
        return None


def _answer_from(recognized: Recognized, name: str, question: Question, packed: Packed, ask: _Ask,
                 server: ModelServer, budget: QuestionBudget, settings: RunSettings, prompts: Prompts,
                 log: RunLog | None, sleep: Callable[[float], None], path: _Path,
                 renew: Callable[[], Recognized] | None = None) -> Outcome:
    """The outcome of the family, or `_Fallback` with the reason. `renew` gives a freshly recognised object."""
    answering = settings.answering
    if isinstance(recognized, Menu):
        # Skeleton v2 (30.11.2026): a family with a menu of kinds answers part by part. Here, so that the two modules
        # import each other freely.
        from genai_skopje.families.by_part import answer_by_parts
        return answer_by_parts(recognized, question, packed, ask, server, budget, settings, prompts, log, sleep, path,
                               renew)
    facts = recognized.facts(ask)
    sheet = build_sheet(facts, answering.family_sheet_max_chars)
    path.listed, path.omitted = sheet.labels(), sheet.omitted
    if not sheet.facts:
        raise _Fallback(EMPTY_SHEET)
    program = _program_answer(recognized, sheet, answering.max_answer_chars) if answering.family_program_answer else None
    if program is not None:
        chosen = [index for index in program[1] if 0 <= index < len(sheet.facts)]
        path.cited = [sheet.labels()[index] for index in chosen]
        evidence = evidence_lines(sheet, chosen, recognized, claim_chars=answering.max_claim_chars,
                                  max_lines=answering.max_citations, refs_per_fact=answering.family_refs_per_fact)
        counters = _counters(path, budget, True) | {"family_facts": len(sheet.facts), "family_cited": len(chosen),
                                                     "family_omitted": sheet.omitted, "family_program_answer": 1}
        return Outcome(program[0], evidence, "ok", counters, {f"{name}_sheet": _hash(sheet.text)})
    prompt = prompts.fill("family_answer", question=question_text(question),
                          guide=_guide_text(packed, answering.family_guide_max_chars),
                          notes=recognized.notes.strip() or EMPTY, sheet=sheet.text)
    asking = Asking(server, budget, settings, prompts, log, sleep, system="family_answer_system")
    cap = _capper(budget, settings, answering.family_answer_max_tokens, path.calls0, answering.family_max_calls)
    reply = asking.ask(prompt, ANSWER_SCHEMA, read=_read_answer, cap=cap, think=answering.family_think,
                       stage="family_answer", fallback_cap=cap)
    if reply is None:
        raise _Fallback(NO_ANSWER)
    # The labels belong to "facts": in the text they become the name and value of their fact, or go.
    cleaned = clean_answer(sheet.unlabel(reply[0], answering.family_label_inline_chars), answering.max_answer_chars)
    if cleaned is None or not re.search(r"\w", cleaned):
        raise _Fallback(NO_ANSWER)
    chosen = _chosen(sheet, reply[1], cleaned)
    path.cited = [sheet.labels()[index] for index in chosen]
    evidence = evidence_lines(sheet, chosen, recognized, claim_chars=answering.max_claim_chars,
                              max_lines=answering.max_citations, refs_per_fact=answering.family_refs_per_fact)
    counters = _counters(path, budget, True) | {"family_facts": len(sheet.facts), "family_cited": len(chosen),
                                                 "family_omitted": sheet.omitted}
    return Outcome(cleaned, evidence, "ok", counters, {f"{name}_sheet": _hash(sheet.text)})


class _Fallback(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def _counters(path: _Path, budget: QuestionBudget, used: bool, code: str | None = None) -> dict[str, object]:
    found: dict[str, object] = {"family_route": int(used), "family_calls": budget.calls - path.calls0,
                                "family_tokens": budget.tokens - path.tokens0, "family_name": [path.name]}
    if code is not None:
        found["family_fallback"] = [code]
    return found


def _trace(trace: Trace | None, question: Question, path: _Path, budget: QuestionBudget, code: str | None,
           crash_type: str = "") -> None:
    if trace is None:
        return
    # The type of an unexpected exception (never its message) says where a crash came from.
    extra = {"error_type": crash_type} if crash_type else {}
    trace.write({**extra, "id": question.id, "family": path.name, "route": path.name if code is None else f"{path.name}_fallback",
                 "reason": code or "ok", "facts": list(path.listed), "cited": path.cited, "omitted": path.omitted,
                 "calls": budget.calls - path.calls0, "tokens": budget.tokens - path.tokens0, **path.extra})


def attempt_family(question: Question, packed: Packed, result: RetrievalResult, *, sources: Mapping[str, Source],
                   data_dir: Path, cache_dir: Path | None, settings: RunSettings, prompts: Prompts,
                   server: ModelServer, budget: QuestionBudget, log: RunLog | None, trace: Trace | None,
                   sleep: Callable[[float], None] = time.sleep,
                   registry: Sequence[FamilyProvider] | None = None) -> FamilyAttempt | None:
    """The answer of the first provider that is on and recognises the question, or the counters of why none did; None
    when no provider is on (nothing ran)."""
    on = [item for item in (default_providers() if registry is None else registry)
          if item.enabled(settings.answering)]
    if not on:
        return None
    path = _Path(on[0].name, budget.calls, budget.tokens)
    code, crash_type = NOT_RECOGNIZED, ""
    try:
        recognized, code = None, NOT_RECOGNIZED
        for provider in on:
            path.name = provider.name
            try:
                recognized = provider.recognize(question, sources, data_dir, result.guides, settings, cache_dir)
            except NotRecognized as error:
                code = error.code
            if recognized is not None:
                break
        if recognized is None:
            raise _Fallback(code)
        ask = _Ask(server, budget, settings, prompts, log, sleep, path.calls0)

        def renew() -> Recognized:
            # A new object for the model way after the program mode failed: the providers keep per part what the ask
            # gave, and the program attempt must leave no trace there.
            try:
                return provider.recognize(question, sources, data_dir, result.guides, settings, cache_dir)
            except NotRecognized as error:
                raise _Fallback(error.code) from error

        outcome = _answer_from(recognized, path.name, question, packed, ask, server, budget, settings, prompts, log,
                               sleep, path, renew)
        _trace(trace, question, path, budget, None)
        return FamilyAttempt(outcome, outcome.counters)
    except ServerUnavailable:
        raise
    except _Fallback as error:
        code = error.code
    except tuple(kind for kind, _ in _STOPS) as error:
        code = next(name for kind, name in _STOPS if isinstance(error, kind))
    except Exception as error:
        # The type only, never the message: it may hold data of a source.
        code, crash_type = CRASH, type(error).__name__
    _trace(trace, question, path, budget, code, crash_type)
    return FamilyAttempt(None, _counters(path, budget, False, code))
