"""The answer of an executed plan (#680, 20.11.2026): short and deterministic, from the results of the answer's steps;
B5 (#682) writes the full sentence later. The model types no number of it.

- A number is rounded half up (away from zero) to the plan's decimals, else answer_default_decimals, with thousands
  separators and its unit ("%" right after the number); a whole number keeps no decimals; -0.00 is 0.00. A number that
  is not finite, or has more digits than decimal's precision can round, gives no answer. A cell answers with its
  stored number, or with the text it shows when the plan's values are "shown".
- A yes or no is "Yes." or "No.", the point after it so a scorer reads it as given.
- A list gives its items, at most answer_max_list_items, and how many more; a row, column or series gives what its
  cells hold, empty ones left out. A text answer is the text a value shows.
- Two or more answer steps are given in their order, "; " between them.
- The evidence lines come from the places each answer step cites, once each and at most max_evidence_lines of them:
  the source's own ID and file, the place's locator and its text as the claim (cleaned as the model's claims are; an
  empty one is the answer, cleaned the same way). A place of a source the question set does not name is left out.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from genai_skopje.answering.citations import clean_claim
from genai_skopje.answering.config import RunSettings
from genai_skopje.answering.execute import Execution
from genai_skopje.dataset import Source
from genai_skopje.evidence import evidence_line
from genai_skopje.locators import format_locator
from genai_skopje.tools.contract import Cited, Geometry, LookupResult, OperationResult, Plan

_PERCENT = "%"
_PARTS = "; "


@dataclass(frozen=True)
class Rendered:
    answer: str
    evidence: tuple[str, ...]


def _number(value: float | int, decimals: int, unit: str) -> str | None:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, int):
        text = f"{value:,}"
    else:
        try:
            rounded = Decimal(repr(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
        except InvalidOperation:
            # More digits than the context's precision (review round 1, 20.11.2026).
            return None
        text = f"{abs(rounded) if rounded == 0 else rounded:,f}"
    return _with_unit(text, unit)


def _with_unit(text: str, unit: str) -> str:
    if not unit:
        return text
    return text + unit if unit == _PERCENT else f"{text} {unit}"


def _item(value: object) -> str:
    if value is None or isinstance(value, Geometry):
        return ""
    return value.strip() if isinstance(value, str) else str(value)


def _list(items: Iterable[str], most: int) -> str:
    items = [item for item in items if item]
    rest = len(items) - most
    return _PARTS.join(items[:most]) + (f" (+{rest} more)" if rest > 0 else "")


def _lookup(result: LookupResult, plan: Plan, decimals: int, most: int) -> str | None:
    if result.series is not None:
        return _list(map(_item, result.series.values), most)
    if plan.answer.format == "number" and len(result.values) == 1 and result.values[0].kind == "number":
        value = result.values[0]
        if plan.values == "stored":
            return _number(value.stored, decimals, value.unit)
        # The text a cell shows may already hold its unit, such as "12.5%".
        shown = value.shown.strip()
        return shown if value.unit and shown.endswith(value.unit) else _with_unit(shown, value.unit)
    return _list((value.shown.strip() for value in result.values), most)


def _operation(result: OperationResult, decimals: int, most: int) -> str | None:
    if result.kind == "bool":
        return "Yes." if result.value else "No."
    if result.kind == "list":
        return _list(result.value, most)
    return _number(result.value, decimals, result.unit)


def _cites(result: LookupResult | OperationResult) -> tuple[Cited, ...]:
    if isinstance(result, OperationResult):
        return result.cites
    if result.series is not None:
        return (result.series.cited,)
    return tuple(value.cited for value in result.values)


def _evidence(cites: Iterable[Cited], answer: str, sources: Mapping[str, Source], settings: RunSettings) -> tuple:
    lines: list[str] = []
    for cited in cites:
        source = sources.get(cited.source_id)
        if source is None:
            continue
        limit = settings.answering.max_claim_chars
        # Cleaned, neither claim holds "|" or a line break, so the line can always be written.
        claim = clean_claim(cited.text, limit) or clean_claim(answer, limit)
        line = evidence_line(source, format_locator(cited.locator), claim)
        if line not in lines:
            lines.append(line)
    return tuple(lines[:settings.packing.max_evidence_lines])


def render(plan: Plan, execution: Execution, sources: Mapping[str, Source], settings: RunSettings) -> Rendered | None:
    answering = settings.answering
    decimals = answering.answer_default_decimals if plan.answer.decimals is None else plan.answer.decimals
    parts, cites = [], []
    for step_id in plan.answer.steps:
        result = execution.results[step_id]
        part = (_operation(result, decimals, answering.answer_max_list_items) if isinstance(result, OperationResult)
                else _lookup(result, plan, decimals, answering.answer_max_list_items))
        if part is None:
            return None
        if part:
            parts.append(part)
        cites += _cites(result)
    if not parts:
        return None
    answer = _PARTS.join(parts)
    return Rendered(answer, _evidence(cites, answer, sources, settings))
