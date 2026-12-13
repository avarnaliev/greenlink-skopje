"""The agent of one question (#680, 20.11.2026): the model plans and writes, code finds and computes.

A question with a readable workbook or table source (not a guide) gets the catalogues of those sources from the
catalogue package; without a catalogue provider or fitter, or without a workbook or table catalogue, it goes to the
pack as before (loop.answer_question). Otherwise:

1. Stage 1, only when the fitter would cut the catalogues: the model picks sheets and tables from a compact listing
   (select.py), and the catalogues are narrowed to its picks and fitted again; picks that cannot be used leave the
   first fit.
2. The plan call: the question with its Context and the text of the fitted catalogues (tools.text.catalogue_text),
   under the grammar of plan_schema; with plan_think it thinks, within plan_think_max_tokens instead of
   plan_max_tokens (#681, 20.11.2026), and stage 1 never thinks. parse_plan reads the reply against the catalogues
   the model was shown, uncut.
3. The executor runs the plan with the whole catalogues (execute.py), and its results give a deterministic answer
   with evidence lines (render.py).
4. A plan with errors, or one whose step gives a tool error (such as unknown_row, empty or ambiguous), goes back to
   the model with the revise prompt: the same catalogues, the previous plan and each error as error_text writes it,
   with its closest labels; the new plan is read and run as in 2 and 3, at most plan_revisions times for the question
   (#681, 20.11.2026). The errors' text reaches the model only; the log and the trace keep their codes.

Each call of the agent is sent only while it leaves fallback_reserve_calls calls and fallback_reserve_tokens tokens of
the question's budget (no_room otherwise), so the pack can still answer. A plan with errors once the revisions are
spent, one no tool can run, one whose tool crashed, one that gives no answer, a call that would overflow the context,
a refused request or a spent budget sends the question to the pack with the same budget, once; so does any other
failure of the agent's part, such as a fitter or an answer that raises (agent_crash, review round 1 of 20.11.2026), so
one broken part costs its question the agent, never the run. An unavailable server is left to the run.

The answer line keeps short codes and counts (route, the agent's calls and tokens, picks, catalogue tokens and cuts,
the plan's error codes and the executor's codes of every round in order, the revisions whose call was sent (however
it ended; Asking.sent), why the agent stopped, whether it fell back) and the hashes of what the model saw: the
listing, the catalogue text, the last plan as it parsed, the pack. The trace of a dev or Train run keeps, per question
the agent tried, the picks, the plan the model wrote in each round, one list of codes (each round's plan error codes
or executor's codes in the order they happened, then why the agent stopped) and the places its results cite.
"""

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from genai_skopje.answering.config import RunSettings
from genai_skopje.answering.execute import OK as EXECUTED
from genai_skopje.answering.execute import Execution, run_plan
from genai_skopje.answering.loop import NO_ROOM, OK, Asking, Outcome, answer_question, question_text
from genai_skopje.answering.output import read_json
from genai_skopje.answering.postprocess import clean_answer
from genai_skopje.answering.prompts import Prompts
from genai_skopje.answering.render import render
from genai_skopje.answering.select import listing, narrow, read_picks, select_schema
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import Question, Source
from genai_skopje.locators import format_locator
from genai_skopje.model.call import ContextOverflow
from genai_skopje.model.server import ModelServer, ServerRequestError, ServerUnavailable
from genai_skopje.packing import Packed
from genai_skopje.retrieval import RetrievalResult
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.tools.contract import OperationResult, Plan, SourceCatalogue, ToolError, error_text
from genai_skopje.tools.plan import parse_plan, plan_schema
from genai_skopje.tools.registry import Fitted, Toolset
from genai_skopje.tools.text import catalogue_text

# The readers of workbooks and of tables (CSV, GeoJSON, GeoPackage, SQLite): the sources the agent asks catalogues of.
STRUCTURED_READERS = ("xlsx", "ods", "table", "geojson", "gpkg", "sqlite")
STRUCTURED_KINDS = ("workbook", "table")
TRACE = "trace.jsonl"
AGENT, PACK = "agent", "pack"
# The stage of a revision call, and the name of its prompt (#681, 20.11.2026).
REVISE = "revise"
AGENT_CRASH = "agent_crash"
# The characters of a hash the answer line keeps.
_HASH_CHARS = 16
_STOPS = ((BudgetExceeded, "budget_exhausted"), (ContextOverflow, "context_overflow"),
          (ServerRequestError, "request_error"))


class Trace:
    """trace.jsonl of a dev or Train run: one JSON line per question the agent tried, synced to disk."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, record: Mapping[str, object]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HASH_CHARS]


@dataclass
class _Run:
    """What the agent did with one question, for its answer line and trace."""
    route: str = PACK
    stops: list[str] = field(default_factory=list)
    picks: tuple[str, ...] = ()
    catalogue_tokens: int = 0
    catalogue_cut: int = 0
    plan_errors: list[str] = field(default_factory=list)
    executed: list[str] = field(default_factory=list)
    # The plan error codes and the executor's codes of every round, in the order they happened, for the trace.
    rounds: list[str] = field(default_factory=list)
    # The plan the model wrote in each round, in order.
    plans: list[dict] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    hashes: dict[str, str] = field(default_factory=dict)

    def counters(self, asking: Asking | None, calls: int, tokens: int, fallback: bool) -> dict[str, object]:
        return {"route": [self.route], "agent_calls": calls, "agent_tokens": tokens, "picked": len(self.picks),
                "catalogue_tokens": self.catalogue_tokens, "catalogue_cut": self.catalogue_cut,
                "plan_errors": self.plan_errors, "exec": self.executed, "agent_stop": self.stops,
                "agent_fallback": int(fallback), "agent_failures": asking.failures if asking else [],
                "agent_repairs": asking.repairs if asking else 0,
                "think_length_fallbacks": asking.think_length_fallbacks if asking else 0,
                # The revisions whose call went out, however they ended (Asking.sent, #681, 20.11.2026).
                "agent_revisions": asking.sent.get(REVISE, 0) if asking else 0}


class _Agent:
    def __init__(self, question: Question, packed: Packed, *, toolset: Toolset, sources: Mapping[str, Source],
                 budget: QuestionBudget, settings: RunSettings, asking: Asking, run: _Run) -> None:
        self.question, self.packed, self.toolset, self.sources = question, packed, toolset, sources
        self.budget, self.settings, self.asking, self.run = budget, settings, asking, run
        self.text = question_text(question)

    def room(self, limit: int) -> Callable[[], int | None]:
        """The cap of the next call: at most `limit`, leaving the fallback its calls and tokens; None when no call may
        go."""
        answering = self.settings.answering

        def cap() -> int | None:
            calls = self.budget.max_calls - self.budget.calls - answering.fallback_reserve_calls
            tokens = min(limit, self.budget.remaining_tokens - answering.fallback_reserve_tokens)
            return tokens if calls >= 1 and tokens >= self.settings.model.min_call_tokens else None

        return cap

    def answer(self, catalogues: dict[str, SourceCatalogue]) -> Outcome | None:
        fitted = self.toolset.fit(tuple(catalogues.values()), self.settings.tools)
        shown = catalogues
        if any(item.cut for item in fitted):
            shown, fitted = self.select(catalogues, fitted)
        self.run.catalogue_tokens = sum(item.tokens for item in fitted)
        self.run.catalogue_cut = sum(item.cut for item in fitted)
        text = "\n\n".join(catalogue_text(item.catalogue) for item in fitted)
        self.run.hashes["catalogue"] = _hash(text)
        found = self.ask_plan(self.asking.prompts.fill("plan", question=self.text, catalogues=text), shown, "plan")
        attempts = 0
        while True:
            if isinstance(found, Plan):
                plan = found
                execution = run_plan(plan, self.toolset, catalogues)
                self.run.executed += execution.codes
                self.run.rounds += execution.codes
                self.run.cited = _cited(execution)
                if execution.status == EXECUTED:
                    break
                # Only a tool's error can be revised; a crash or a step no tool runs cannot.
                found = None if execution.error is None else (execution.error,)
            if found is None or attempts >= self.settings.answering.plan_revisions:
                return None
            attempts += 1
            found = self.revise(shown, text, found)
        rendered = render(plan, execution, self.sources, self.settings)
        answer = clean_answer(rendered.answer, self.settings.answering.max_answer_chars) if rendered else None
        if answer is None:
            self.run.stops.append("empty_answer")
            return None
        return Outcome(answer, rendered.evidence, OK, {})

    def select(self, catalogues: dict[str, SourceCatalogue],
               fitted: tuple[Fitted, ...]) -> tuple[dict[str, SourceCatalogue], tuple[Fitted, ...]]:
        answering = self.settings.answering
        found = listing(list(catalogues.values()), self.settings)
        self.run.hashes["listing"] = _hash(found.text)
        prompt = self.asking.prompts.fill("select", question=self.text, listing=found.text,
                                          most=str(answering.select_max_sheets))
        data = self.asking.ask(prompt, select_schema(found, answering.select_max_sheets), read=read_json,
                               cap=self.room(answering.select_max_tokens), think=False, stage="select")
        picks = read_picks(data, found, answering.select_max_sheets) if data is not None else ()
        if not picks:
            if NO_ROOM not in self.asking.failures:
                self.run.stops.append("no_pick")
            return catalogues, fitted
        self.run.picks = picks
        narrowed = narrow(catalogues, picks, found)
        return narrowed, self.toolset.fit(tuple(narrowed.values()), self.settings.tools)

    def revise(self, shown: dict[str, SourceCatalogue], text: str,
               errors: tuple[ToolError, ...]) -> Plan | tuple[ToolError, ...] | None:
        """The plan again, from the previous one and its errors with their closest labels: these go to the model
        only, never to the log."""
        lines = "\n".join(error_text(error, self.settings.tools) for error in errors)
        prompt = self.asking.prompts.fill(REVISE, question=self.text, catalogues=text, errors=lines,
                                          plan=json.dumps(self.run.plans[-1], ensure_ascii=False))
        return self.ask_plan(prompt, shown, REVISE)

    def ask_plan(self, prompt: str, shown: dict[str, SourceCatalogue],
                 stage: str) -> Plan | tuple[ToolError, ...] | None:
        """The plan the model replies, read against the catalogues it was shown, or its errors; None without a
        reply that could be used."""
        answering = self.settings.answering
        limit = answering.plan_think_max_tokens if answering.plan_think else answering.plan_max_tokens
        data = self.asking.ask(prompt, plan_schema(self.settings.tools), read=read_json,
                               cap=self.room(limit), think=answering.plan_think, stage=stage,
                               fallback_cap=self.room(answering.plan_max_tokens))
        if data is None:
            self.run.stops.append(NO_ROOM if self.asking.failures[-1:] == [NO_ROOM] else "no_plan")
            return None
        self.run.plans.append(data)
        self.run.hashes["plan"] = _hash(json.dumps(data, sort_keys=True, ensure_ascii=False))
        plan = parse_plan(data, shown, self.text, self.settings.tools)
        if isinstance(plan, tuple):
            self.run.plan_errors += [error.log_code for error in plan]
            self.run.rounds += [error.log_code for error in plan]
        return plan


def _cited(execution: Execution) -> list[str]:
    """The places the executed steps cite, once each: "SOURCE_ID | locator"."""
    places: list[str] = []
    for result in execution.results.values():
        if isinstance(result, OperationResult):
            cites = result.cites
        else:
            cites = (result.series.cited,) if result.series is not None else tuple(v.cited for v in result.values)
        for cited in cites:
            place = f"{cited.source_id} | {format_locator(cited.locator)}"
            if place not in places:
                places.append(place)
    return places


def _catalogues(packed: Packed, result: RetrievalResult, toolset: Toolset, sources: Mapping[str, Source],
                run: _Run) -> dict[str, SourceCatalogue] | None:
    """The workbook and table catalogues of the question's sources by alias; None, with the reason, when the question
    goes to the pack."""
    guides = {guide.source_id for guide in result.guides}
    aliases = [alias for alias in packed.aliases if alias.problem is None and alias.reader in STRUCTURED_READERS
               and alias.source_id not in guides]
    if aliases and (toolset.catalogue is None or toolset.fit is None):
        run.stops.append("no_catalogue")
        return None
    catalogues = {}
    for alias in aliases:
        try:
            catalogue = toolset.catalogue(sources[alias.source_id], alias.alias)
        except Exception:
            # A broken catalogue costs its question the agent, never the run; the code says so.
            run.stops.append("catalogue_crash")
            return None
        if catalogue.kind in STRUCTURED_KINDS:
            catalogues[alias.alias] = catalogue
    if not catalogues:
        run.stops.append("no_structured")
        return None
    return catalogues


def answer_with_agent(question: Question, packed: Packed, result: RetrievalResult, *, store: IndexStore,
                      toolset: Toolset, sources: Mapping[str, Source], server: ModelServer, budget: QuestionBudget,
                      settings: RunSettings, prompts: Prompts, log: RunLog | None = None, trace: Trace | None = None,
                      sleep: Callable[[float], None] = time.sleep) -> Outcome:
    run = _Run(hashes={"pack": _hash("\0".join((packed.sources_text, packed.guides_text, packed.evidence_text)))})
    calls, tokens = budget.calls, budget.tokens
    asking: Asking | None = None
    outcome = None
    catalogues = _catalogues(packed, result, toolset, sources, run)
    if catalogues is not None:
        run.route = AGENT
        asking = Asking(server, budget, settings, prompts, log, sleep, system="agent_system")
        agent = _Agent(question, packed, toolset=toolset, sources=sources, budget=budget, settings=settings,
                       asking=asking, run=run)
        try:
            outcome = agent.answer(catalogues)
        except (BudgetExceeded, ContextOverflow, ServerRequestError) as error:
            run.stops.append(next(code for kind, code in _STOPS if isinstance(error, kind)))
        except ServerUnavailable:
            raise
        except Exception:
            # The code only: the error's text may hold labels of a source.
            run.stops.append(AGENT_CRASH)
        if trace is not None:
            trace.write({"id": question.id, "route": run.route, "picks": list(run.picks), "plans": run.plans,
                         "codes": run.rounds + run.stops, "cited": run.cited})
    agent_calls, agent_tokens = budget.calls - calls, budget.tokens - tokens
    if outcome is not None:
        counts = packed.counts
        counters = {"included": counts.included, "dropped": counts.dropped, "cut": counts.cut,
                    "evidence_tokens": counts.evidence_tokens, "guide_tokens": counts.guide_tokens, "rounds": 0,
                    "follow_up_tokens": 0, "problems": [], "format_failures": [], "repairs": 0, "stopped": [],
                    "no_source": 0, "unknown_labels": 0, "citations": len(outcome.evidence), "fallback": 0}
        return Outcome(outcome.answer, outcome.evidence, OK,
                       counters | run.counters(asking, agent_calls, agent_tokens, False), run.hashes)
    fallback = answer_question(question, packed, result, store=store, server=server, budget=budget,
                               settings=settings, prompts=prompts, log=log, sleep=sleep)
    return Outcome(fallback.answer, fallback.evidence, fallback.status,
                   fallback.counters | run.counters(asking, agent_calls, agent_tokens, run.route == AGENT),
                   run.hashes)
