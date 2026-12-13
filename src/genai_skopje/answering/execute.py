"""The executor of a plan (#680, 20.11.2026): code finds and computes what the model planned.

A plan with any step whose kind no merged tool package executes runs nothing: not_available, with each such step's
position. Otherwise the steps run in the plan's order through the Toolset: a lookup gets the whole catalogue of its
source (never the catalogue cut to fit the prompt) and the plan's value mode; an operation gets the results of its
operands in the plan's order, a number of the question as it is. The first step that gives a ToolError stops the plan
(failed, with the error's kind at the step's position); a tool that raises, or gives a result of the wrong type,
stops it as crashed, so one broken tool costs its question the agent's answer, never the run. The codes are short,
for the run log; the results go to the answer. A failed plan also keeps its ToolError, placed at the step's position,
so the model can revise the plan with its closest labels (#681, 20.11.2026); never for the log.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from genai_skopje.tools.contract import (CellLookup, ColumnLookup, FieldLookup, LookupResult, NoteLookup,
                                         OperationResult, OperationStep, Plan, RecordLookup, RowLookup,
                                         SourceCatalogue, Step, ToolError)
from genai_skopje.tools.registry import Toolset

OK, NOT_AVAILABLE, FAILED, CRASHED = "ok", "not_available", "failed", "crashed"
_LOOKUP_KINDS = {CellLookup: "cell", RowLookup: "row", ColumnLookup: "column", NoteLookup: "note",
                 RecordLookup: "record", FieldLookup: "field"}


@dataclass(frozen=True)
class Execution:
    status: str
    # The result of each step that ran, by its id, in the plan's order.
    results: Mapping[str, LookupResult | OperationResult]
    codes: tuple[str, ...]
    # The error of the step that failed, at its position in the plan; None unless the status is failed.
    error: ToolError | None = None


def kind_of(step: Step) -> str:
    return step.name if isinstance(step, OperationStep) else _LOOKUP_KINDS[type(step)]


def run_plan(plan: Plan, toolset: Toolset, catalogues: Mapping[str, SourceCatalogue]) -> Execution:
    missing = [error for position, step in enumerate(plan.steps, start=1)
               if (error := toolset.unavailable(kind_of(step), position)) is not None]
    if missing:
        return Execution(NOT_AVAILABLE, {}, tuple(error.log_code for error in missing))
    results: dict[str, LookupResult | OperationResult] = {}
    for position, step in enumerate(plan.steps, start=1):
        run = toolset.executor(kind_of(step))
        operation = isinstance(step, OperationStep)
        try:
            if operation:
                given = run(step, tuple(results[arg] if isinstance(arg, str) else arg for arg in step.args),
                            plan.values)
            else:
                given = run(step, catalogues[step.source], plan.values)
        except Exception:
            # A tool's bug: the plan stops here and the code says where; the question goes back to the pack.
            return Execution(CRASHED, MappingProxyType(results), (f"tool_crash_at_{position}",))
        if isinstance(given, ToolError):
            error = replace(given, position=position)
            return Execution(FAILED, MappingProxyType(results), (error.log_code,), error)
        if not isinstance(given, OperationResult if operation else LookupResult):
            return Execution(CRASHED, MappingProxyType(results), (f"wrong_result_at_{position}",))
        results[step.id] = given
    return Execution(OK, MappingProxyType(results), ())
