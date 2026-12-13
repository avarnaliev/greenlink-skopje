"""A run over many questions (package D2, 16.11.2026).

    code = run_questions(questions, inputs, server, log_path, predictions_path, out)

The guard goes first: the pinned model on the pinned server, loaded and fully on the GPU (model.guard). Then the run
log: a log of other settings, other prompt files or another model is refused (RunState.load with
RunSettings.run_hash), a broken last line is dropped, and a run line records the model, the settings hash, the prompt
hashes, the commit, the GPU and the platform. A question the log
has answered is skipped, and its prediction must be in predictions.json; an unfinished one goes on with the calls and
tokens it used. Each question is retrieved, packed and answered; its prediction is written (the whole file, through a
temporary one) before its answer line, so a crash between the two answers it again. A question on which the model
server was unavailable gets no answer line, and the run stops after max_consecutive_failures of them in a row. At the
end check_run_log checks the whole log. The output names question IDs and counts, never question text.

With the agent on (#680, 20.11.2026), the tools are made once, from the run's own index store
(tools.registry.load_toolset); tools that cannot be made refuse the run before its run line. The run line then lists
the names the tools execute, each question goes through the agent (agent.answer_with_agent), its answer line keeps
the hashes of what the model saw, and a run given a trace path writes the agent's trace there. With the agent off,
no tool is loaded and every line is as before.

With vision on (round 013, 23.11.2026), the model is asked once per run whether it can see; each question first gets
the descriptions of its images (vision.prepare), within its budget, and is retrieved, packed and answered with them
admitted. Its call limit grows only by the descriptions it used (decision Z5 of 23.11.2026), and its answer line
holds their counters when it has images.

Exit codes: 0 every question answered and the log clean, 1 a question failed or the log has a problem, 2 the model is
refused or the log cannot be resumed, 3 the model server is unavailable.
"""

import dataclasses
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from genai_skopje.answering.agent import Trace, answer_with_agent
from genai_skopje.answering.config import RunSettings, families_on
from genai_skopje.answering.loop import OK, Outcome, answer_question
from genai_skopje.answering.prompts import Prompts
from genai_skopje.budget import QuestionBudget, RunLog, RunLogError, RunState, check_run_log
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.model.guard import ModelIdentity, ModelRefused, check_loaded, check_model
from genai_skopje.model.server import ModelServer, ServerError, ServerUnavailable
from genai_skopje.packing import Packed, pack
from genai_skopje.retrieval import RetrievalResult, retrieve
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.sql.agent import answer_with_sql_agent
from genai_skopje.sql.store import SqlStore
from genai_skopje.submission import Answer, PredictionsError, parse_predictions, render_predictions
from genai_skopje.tools.contract import LOOKUP_KINDS, OPERATIONS
from genai_skopje.tools.registry import ToolContext, Toolset, load_toolset
from genai_skopje.vision.prepare import prepare_question
from genai_skopje.vision.view import admitted

EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_UNAVAILABLE = 0, 1, 2, 3
RUN_LOG = "run.jsonl"
PREDICTIONS = "predictions.json"
_TEMPORARY = ".tmp"


@dataclass(frozen=True)
class RunInputs:
    data_dir: Path
    cache_dir: Path | None
    manifest: Mapping[str, Source]
    settings: RunSettings
    prompts: Prompts
    # What the run line records.
    commit: str
    gpu: str
    platform: str
    # The agent's trace.jsonl of a Train or dev run with [answering] trace on (#680, 20.11.2026); None otherwise.
    trace: Path | None = None


def guard(server: ModelServer) -> ModelIdentity:
    """The pinned model, loaded with the run's context and fully on the GPU; ModelRefused or ServerError otherwise."""
    identity = check_model(server)
    server.load()
    check_loaded(server)
    return identity


def read_predictions(path: Path) -> dict[str, Answer]:
    if not path.is_file():
        return {}
    try:
        return parse_predictions(path.read_bytes().decode("utf-8-sig"))
    except UnicodeDecodeError as error:
        raise PredictionsError(f"{path} is not UTF-8 text ({error.reason}).") from error


def write_predictions(path: Path, predictions: Mapping[str, Answer]) -> None:
    """The whole file, on disk before the answer line: written to a temporary file that then replaces it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + _TEMPORARY)
    with temporary.open("wb") as handle:
        handle.write(render_predictions(predictions).encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _unique(questions: Sequence[Question]) -> None:
    seen: set[str] = set()
    for question in questions:
        if question.id in seen:
            raise DataError(f"The questions name {question.id} twice.")
        seen.add(question.id)


def _answer(question: Question, store: IndexStore, budget: QuestionBudget, inputs: RunInputs, server: ModelServer,
            log: RunLog, sleep: Callable[[float], None], toolset: Toolset | None, sql_store: SqlStore | None,
            trace: Trace | None, capable: bool = False) -> Outcome:
    """The question with the descriptions of its images first, and their counters in its outcome."""
    settings = inputs.settings
    report = prepare_question(question, inputs.manifest, inputs.data_dir, inputs.cache_dir, settings.readers,
                              settings.vision, server=server, budget=budget, log=log, capable=capable, sleep=sleep)
    budget.max_calls = min(budget.max_calls, settings.max_calls + report.used)
    with admitted(report.view):
        outcome = _answer_sources(question, store, budget, inputs, server, log, sleep, toolset, sql_store, trace)
    counters = report.counters()
    return dataclasses.replace(outcome, counters=outcome.counters | counters) if counters else outcome


def _capable(server: ModelServer, settings: RunSettings) -> bool:
    """Whether the run's model can see, asked once per run when vision is on; a server that cannot say cannot."""
    if not settings.vision.enabled:
        return False
    try:
        return "vision" in server.capabilities()
    except ServerError:
        return False


def _answer_sources(question: Question, store: IndexStore, budget: QuestionBudget, inputs: RunInputs,
                    server: ModelServer, log: RunLog, sleep: Callable[[float], None], toolset: Toolset | None,
                    sql_store: SqlStore | None, trace: Trace | None) -> Outcome:
    settings = inputs.settings
    result = retrieve(question, inputs.manifest, inputs.data_dir, store=store, settings=settings.retrieval)
    packed = pack(question, result, inputs.manifest, store=store, settings=settings.packing)
    if not families_on(settings.answering):
        return _route_sources(question, packed, result, store, budget, inputs, server, log, sleep, toolset, sql_store,
                              trace)
    # A family of facts (30.11.2026) answers first; when it cannot, the question goes the old way with what is left.
    from genai_skopje.families.answer import attempt_family
    attempt = attempt_family(question, packed, result, sources=inputs.manifest, data_dir=inputs.data_dir,
                             cache_dir=inputs.cache_dir, settings=settings, prompts=inputs.prompts, server=server,
                             budget=budget, log=log, trace=trace, sleep=sleep)
    if attempt is None:
        return _route_sources(question, packed, result, store, budget, inputs, server, log, sleep, toolset, sql_store,
                              trace)
    if attempt.outcome is not None:
        return attempt.outcome
    outcome = _route_sources(question, packed, result, store, budget, inputs, server, log, sleep, toolset, sql_store,
                             trace)
    return dataclasses.replace(outcome, counters=outcome.counters | attempt.counters)


def _route_sources(question: Question, packed: Packed, result: RetrievalResult, store: IndexStore,
                   budget: QuestionBudget, inputs: RunInputs, server: ModelServer, log: RunLog,
                   sleep: Callable[[float], None], toolset: Toolset | None, sql_store: SqlStore | None,
                   trace: Trace | None) -> Outcome:
    settings = inputs.settings
    if sql_store is not None:
        return answer_with_sql_agent(question, packed, result, store=store, sql_store=sql_store,
                                     sources=inputs.manifest, server=server, budget=budget, settings=settings,
                                     prompts=inputs.prompts, log=log, trace=trace, sleep=sleep)
    if toolset is None:
        return answer_question(question, packed, result, store=store, server=server, budget=budget,
                               settings=settings, prompts=inputs.prompts, log=log, sleep=sleep)
    return answer_with_agent(question, packed, result, store=store, toolset=toolset, sources=inputs.manifest,
                             server=server, budget=budget, settings=settings, prompts=inputs.prompts, log=log,
                             trace=trace, sleep=sleep)


def tool_names(toolset: Toolset) -> tuple[str, ...]:
    """What the tools of a run give: the catalogue and its fitter, then the lookups and operations they execute."""
    parts = tuple(name for name, part in (("catalogue", toolset.catalogue), ("fit", toolset.fit)) if part is not None)
    return parts + tuple(name for name in (*LOOKUP_KINDS, *OPERATIONS) if toolset.executor(name) is not None)


def _start(questions: Sequence[Question], inputs: RunInputs, server: ModelServer, log_path: Path,
           predictions_path: Path) -> tuple[ModelIdentity, RunState, dict[str, Answer]]:
    identity = guard(server)
    try:
        state = RunState.load(log_path, settings_hash=inputs.settings.run_hash(inputs.prompts.hashes),
                              model_digest=identity.digest)
    except RunLogError as error:
        raise RunLogError(f"{error} The settings hash covers every section of the settings and the prompt files "
                          f"(the owner's decision of 16.11.2026).") from error
    predictions = read_predictions(predictions_path)
    missing = [q.id for q in questions if q.id in state.answered and q.id not in predictions]
    if missing:
        raise RunLogError(f"{', '.join(missing)}: answered in {log_path.name} but missing from "
                          f"{predictions_path.name}.")
    return identity, state, predictions


def run_questions(questions: Sequence[Question], inputs: RunInputs, server: ModelServer, log_path: Path,
                  predictions_path: Path, out: TextIO, *, sleep: Callable[[float], None] = time.sleep) -> int:
    _unique(questions)
    settings = inputs.settings
    try:
        identity, state, predictions = _start(questions, inputs, server, log_path, predictions_path)
    except ServerUnavailable as error:
        print(f"The model server is unavailable: {error}", file=out)
        return EXIT_UNAVAILABLE
    except (ModelRefused, ServerError, RunLogError, PredictionsError) as error:
        print(f"Error: {error}", file=out)
        return EXIT_REFUSED
    log = RunLog(log_path)
    log.drop_broken_tail()
    capable = _capable(server, settings)
    in_a_row = 0
    with IndexStore(inputs.data_dir, settings.readers, settings.retrieval, inputs.cache_dir,
                    settings.tools) as store:
        toolset = None
        sql_store: SqlStore | None = None
        if settings.answering.agent and settings.answering.sql_agent:
            sql_store = SqlStore(
                inputs.data_dir, settings.readers, settings.tools, inputs.cache_dir,
                max_value_bytes=settings.answering.sql_max_value_bytes,
                wkt_sniff_rows=settings.answering.sql_wkt_sniff_rows,
                index_min_rows=settings.answering.sql_index_min_rows,
                index_max_cols=settings.answering.sql_index_max_cols,
                index_large_rows=settings.answering.sql_index_large_rows,
                index_large_max_cols=settings.answering.sql_index_large_max_cols,
                key_exact_names=settings.answering.sql_key_exact_names,
                key_suffixes=settings.answering.sql_key_suffixes,
                key_prefixes=settings.answering.sql_key_prefixes,
                ifc_max_entities=settings.answering.sql_ifc_max_entities,
                ifc_max_properties=settings.answering.sql_ifc_max_properties,
                ifc_max_quantities=settings.answering.sql_ifc_max_quantities,
                ifc_max_relations=settings.answering.sql_ifc_max_relations,
                html_tables=settings.answering.sql_html_tables,
                pdf_tables=settings.answering.sql_pdf_tables,
                date_iso_columns=settings.answering.sql_date_iso_columns,
                gtfs_indexes=settings.answering.sql_gtfs_indexes,
                spatial_geom=settings.answering.sql_spatial_functions,
            )
            sql_store.__enter__()
        elif settings.answering.agent:
            try:
                toolset = load_toolset(ToolContext(inputs.data_dir, settings.readers, settings.tools,
                                                   inputs.cache_dir, inputs.manifest, store))
            except Exception as error:
                # A tool package that cannot be made is never hidden: the run does not start.
                print(f"Error: the tools cannot be made: {type(error).__name__}: {error}", file=out)
                return EXIT_REFUSED
        try:
            tools_field = (
                {"tools": ("sql",)} if sql_store is not None
                else ({} if toolset is None else {"tools": tool_names(toolset)})
            )
            log.run(model_digest=identity.digest, runtime_version=identity.runtime_version,
                    settings_hash=settings.run_hash(inputs.prompts.hashes),
                    prompt_hashes=settings.prompt_hashes(inputs.prompts.hashes), commit=inputs.commit, gpu=inputs.gpu,
                    platform=inputs.platform, **tools_field)
            trace = (Trace(inputs.trace) if (toolset is not None or sql_store is not None
                                            or families_on(settings.answering)) and inputs.trace is not None else None)
            for question in (q for q in questions if q.id not in state.answered):
                budget = state.budget(question.id, settings.question_max_calls, settings.model.max_tokens)
                try:
                    outcome = _answer(question, store, budget, inputs, server, log, sleep, toolset, sql_store, trace,
                                      capable)
                except ServerUnavailable:
                    in_a_row += 1
                    print(f"{question.id}: the model server is unavailable.", file=out)
                    if in_a_row >= settings.answering.max_consecutive_failures:
                        print(f"The model server was unavailable on {in_a_row} questions in a row; the run stops.",
                              file=out)
                        return EXIT_UNAVAILABLE
                    continue
                in_a_row = 0
                predictions[question.id] = Answer(outcome.answer, outcome.evidence)
                write_predictions(predictions_path, predictions)
                log.answer(budget, status=outcome.status, counters=outcome.counters,
                           **({"hashes": outcome.hashes} if outcome.hashes else {}))
        finally:
            if sql_store is not None:
                sql_store.__exit__(None, None, None)
    return _report(questions, log, settings, out)


def _report(questions: Sequence[Question], log: RunLog, settings: RunSettings, out: TextIO) -> int:
    statuses = {entry["id"]: entry["status"] for entry in log.entries() if entry.get("type") == "answer"}
    answered = sum(statuses.get(q.id) == OK for q in questions)
    problems = check_run_log(log.path, settings.question_max_calls, settings.model.max_tokens)
    for problem in problems:
        print(problem, file=out)
    print(f"{answered} of {len(questions)} questions answered, {len(questions) - answered} failed.", file=out)
    return EXIT_OK if answered == len(questions) and not problems else EXIT_FAILED
