"""The understanding phase of the SQL route (package D1, 25.11.2026): before the SQL turns, the model reads the question
into a JSON of analytical roles, and the program checks it.

The JSON (understanding_schema) has the parts of the answer in order, each with its operation (an op of the lexicon),
its measure and entity, the source and table as the question writes them, and its filters: a column phrase with a
value or a period {start, end}, a polarity (include or exclude) and a comparator. A share names its part and whole, a
change its old and new, a yes/no part its comparison {lhs, op, rhs}; depends_on names the parts (from 1) a part is
computed from. At the top: the answer type and the decimals asked for. parse_understanding refuses any other reply
with a short code (OutputError), so the call can be asked again.

ask_understanding is call 1: without thinking, within the cap it is given (understand_max_tokens outside the fallback's
reserve), with the date notes and the Context's conventions before it; a reply cut at its limit, not done or not that
JSON is asked again with the attempt and the code of the problem, at most `attempts` calls. Every call counts in the
question's budget. A spent budget, a prompt over the context or a refused request ends the phase; with no reading the
route goes on as without it. An unavailable server is left to the run.
"""

import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from genai_skopje.answering.checks import EXPECTED_COUNT, EXPECTED_PERCENTAGE, date_notes
from genai_skopje.answering.lexicon import COMPARATORS, EQUALS, Lexicon
from genai_skopje.answering.loop import LENGTH, NO_ROOM, question_text
from genai_skopje.answering.output import OutputError, read_json
from genai_skopje.answering.prompts import EMPTY, Prompts
from genai_skopje.answering.question_values import (EXPECTED_DATE, EXPECTED_DECIMAL, EXPECTED_LIST, EXPECTED_TEXT,
                                                    EXPECTED_YES_NO)
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import Question
from genai_skopje.model.call import ContextOverflow, budgeted_chat
from genai_skopje.model.server import ModelServer, ServerProtocolError, ServerRequestError
from genai_skopje.packing import PackingSettings, estimate_tokens
from genai_skopje.sql.multipart import extract_context_conventions

INCLUDE, EXCLUDE = "include", "exclude"
ANSWER_TYPES = (EXPECTED_COUNT, EXPECTED_PERCENTAGE, EXPECTED_DECIMAL, EXPECTED_DATE, EXPECTED_YES_NO, EXPECTED_TEXT,
                EXPECTED_LIST)
# A JSON object in a code fence anywhere in a reply.
_FENCED_RE = re.compile(r"```[A-Za-z]*\s*(?P<body>\{.*?\})\s*```", re.DOTALL)
_TEXT_FIELDS = ("source", "table", "part", "whole", "old", "new")
# What ends the phase without a reading, as its counters log it.
_STOPS = ((BudgetExceeded, "budget_exhausted"), (ContextOverflow, "context_overflow"),
          (ServerRequestError, "request_error"))
STAGE = "understand"


@dataclass(frozen=True)
class Period:
    start: str
    end: str


@dataclass(frozen=True)
class Filter:
    column: str
    value: str = ""
    period: Period | None = None
    polarity: str = INCLUDE
    comparator: str = EQUALS


@dataclass(frozen=True)
class Compare:
    lhs: str
    op: str
    rhs: str


@dataclass(frozen=True)
class Part:
    op: str
    measure: str
    entity: str
    source: str = ""
    table: str = ""
    filters: tuple[Filter, ...] = ()
    part: str = ""
    whole: str = ""
    old: str = ""
    new: str = ""
    compare: Compare | None = None
    # The parts, from 1, this part is computed from.
    depends_on: tuple[int, ...] = ()
    # What the program tells the model about this part, never a change of it (review 1 of D1, 26.11.2026).
    notes: tuple[str, ...] = ()
    # The answer type of this part, one of ANSWER_TYPES, when the program's parts gave it (phases 2 and 3, experiment
    # of 29.11.2026); "" otherwise, and the reading's answer_type holds for the whole answer.
    answer_type: str = ""
    # The SQL columns of the measure and the entity the model chose in phase 6 among the program's (29.11.2026), in the
    # part's table; "" when none was chosen. The words above stay: D4 reads the unit from them.
    measure_column: str = ""
    entity_column: str = ""


@dataclass(frozen=True)
class Understanding:
    parts: tuple[Part, ...]
    answer_type: str
    decimals: int | None = None


# The fields of a part that phase 6 fills (29.11.2026): left out of a record while empty, so a run or an export without
# phase 6 records its reading as before (review 1 of phases 5 and 6).
_CHOSEN_COLUMNS = ("measure_column", "entity_column")


def reading_record(reading: Understanding) -> dict:
    """The reading as a JSON-ready record: its fields, without the columns of phase 6 a part has not chosen."""
    found = asdict(reading)
    for part in found["parts"]:
        for key in _CHOSEN_COLUMNS:
            if not part[key]:
                del part[key]
    return found


def understanding_schema(lexicon: Lexicon) -> dict:
    """The JSON schema of the reply, with the ops of `lexicon`."""
    text = {"type": "string"}
    value = {"type": ["string", "number"]}
    period = {"type": "object", "properties": {"start": value, "end": value}, "required": ["start", "end"]}
    condition = {"type": "object",
                 "properties": {"column": text, "value": value, "period": period,
                                "polarity": {"type": "string", "enum": [INCLUDE, EXCLUDE]},
                                "comparator": {"type": "string", "enum": list(COMPARATORS)}},
                 "required": ["column"]}
    part = {"type": "object",
            "properties": {"op": {"type": "string", "enum": list(lexicon.ops)}, "measure": text, "entity": text,
                           "source": text, "table": text, "filters": {"type": "array", "items": condition},
                           "part": value, "whole": value, "old": value, "new": value,
                           "compare": {"type": "object",
                                       "properties": {"lhs": value, "op": {"type": "string",
                                                                           "enum": list(COMPARATORS[:5])},
                                                      "rhs": value},
                                       "required": ["lhs", "op", "rhs"]},
                           "depends_on": {"type": "array", "items": {"type": "integer"}}},
            "required": ["op", "measure", "entity"]}
    return {"type": "object",
            "properties": {"parts": {"type": "array", "items": part, "minItems": 1},
                           "answer_type": {"type": "string", "enum": list(ANSWER_TYPES)},
                           "decimals": {"type": ["integer", "null"]}},
            "required": ["parts", "answer_type"]}


def _object(raw: str) -> dict:
    """The JSON object of `raw`, also from a code fence with text around it."""
    try:
        return read_json(raw)
    except OutputError:
        fence = _FENCED_RE.search(raw)
        if fence is None:
            raise
        return read_json(fence["body"])


def _text(data: dict, key: str, *, required: bool = False) -> str:
    """The text of `key`: a string or a number as written; "" when it is absent and not required."""
    if key not in data or data[key] is None:
        if required:
            raise OutputError("missing_field")
        return ""
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise OutputError("bad_field")
    return str(value).strip()


def _period(raw: object) -> Period:
    if isinstance(raw, dict):
        return Period(_text(raw, "start", required=True), _text(raw, "end", required=True))
    when = _text({"period": raw}, "period")
    return Period(when, when)


def _filter(raw: object) -> Filter:
    if not isinstance(raw, dict):
        raise OutputError("bad_field")
    column = _text(raw, "column", required=True)
    if raw.get("period") is not None:
        period: Period | None = _period(raw["period"])
        value = ""
    else:
        period, value = None, _text(raw, "value", required=True)
    polarity = raw.get("polarity") or INCLUDE
    if polarity not in (INCLUDE, EXCLUDE):
        raise OutputError("bad_polarity")
    comparator = raw.get("comparator") or EQUALS
    if comparator not in COMPARATORS:
        raise OutputError("bad_comparator")
    return Filter(column, value, period, polarity, comparator)


def _compare(raw: object) -> Compare | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise OutputError("bad_field")
    op = _text(raw, "op", required=True)
    if op not in COMPARATORS[:5]:
        raise OutputError("bad_comparator")
    return Compare(_text(raw, "lhs", required=True), op, _text(raw, "rhs", required=True))


def _part(raw: object, lexicon: Lexicon, count: int, index: int) -> Part:
    if not isinstance(raw, dict):
        raise OutputError("bad_field")
    op = _text(raw, "op", required=True)
    if op not in lexicon.ops:
        raise OutputError("bad_op")
    filters = raw.get("filters") or []
    if not isinstance(filters, list):
        raise OutputError("bad_field")
    depends = raw.get("depends_on") or []
    if not isinstance(depends, list) or not all(
            isinstance(item, int) and not isinstance(item, bool) and 1 <= item <= count and item != index
            for item in depends):
        raise OutputError("bad_depends_on")
    texts = {key: _text(raw, key) for key in _TEXT_FIELDS}
    return Part(op, _text(raw, "measure", required=True), _text(raw, "entity", required=True),
                filters=tuple(_filter(item) for item in filters), compare=_compare(raw.get("compare")),
                depends_on=tuple(dict.fromkeys(depends)), **texts)


def parse_understanding(raw: str, lexicon: Lexicon) -> Understanding:
    """The understanding in the model's reply `raw`; OutputError with a short code when it is not one."""
    data = _object(raw)
    if "parts" not in data or "answer_type" not in data:
        raise OutputError("missing_field")
    parts = data["parts"]
    if not isinstance(parts, list) or not parts:
        raise OutputError("no_parts")
    found = tuple(_part(item, lexicon, len(parts), index) for index, item in enumerate(parts, start=1))
    if data["answer_type"] not in ANSWER_TYPES:
        raise OutputError("bad_answer_type")
    decimals = data.get("decimals")
    if decimals is not None and (isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0):
        raise OutputError("bad_decimals")
    return Understanding(found, data["answer_type"], decimals)


@dataclass
class UnderstandCounters:
    """The calls and generated tokens of the phase, whether it gave a reading, the code of each failed attempt, the
    marks of the program's correction and the state of each binding."""
    calls: int = 0
    tokens: int = 0
    ok: int = 0
    failures: list[str] = field(default_factory=list)
    marks: list[str] = field(default_factory=list)
    # Per filter, how its column and its value were bound: column_bound, value_unknown, ...
    bindings: list[str] = field(default_factory=list)

    def counters(self) -> dict[str, object]:
        return {"understand_calls": self.calls, "understand_tokens": self.tokens, "understand_ok": self.ok,
                "understand_failures": self.failures, "understand_marks": self.marks,
                "understand_bindings": self.bindings}


def understanding_notes(question: str, context: str, max_lines: int) -> str:
    """The date notes of the question and its Context and the conventions of the Context; "" when there are none."""
    summary = extract_context_conventions(context).format_summary()
    return "\n".join(part for part in (date_notes(question, context, max_lines),
                                       f"Context conventions: {summary}" if summary else "") if part)


def ops_text(lexicon: Lexicon) -> str:
    """Each op of `lexicon` with its phrases, one line each."""
    return "\n".join(f"{op}: {', '.join(phrases) or '(no phrase)'}" for op, phrases in lexicon.phrases["ops"].items())


def ask_understanding(question: Question, lexicon: Lexicon, prompts: Prompts, server: ModelServer,
                      budget: QuestionBudget, *, cap: Callable[[], int | None], attempts: int, notes: str,
                      packing: PackingSettings, log: RunLog | None = None,
                      sleep: Callable[[float], None] = time.sleep) -> tuple[Understanding | None, UnderstandCounters]:
    """The reading of `question` by the model, or None, with the counters of the phase."""
    found = UnderstandCounters()
    calls, tokens = budget.calls, budget.tokens
    system = prompts.fill("understand_system")
    schema = understanding_schema(lexicon)
    fields = {"question": question_text(question), "notes": notes or EMPTY, "ops": ops_text(lexicon),
              "attempts": str(attempts)}

    def estimate(messages: list[dict]) -> int:
        return sum(estimate_tokens(message["content"], packing) for message in messages)

    reading: Understanding | None = None
    previous = EMPTY
    try:
        for attempt in range(1, attempts + 1):
            limit = cap()
            if limit is None:
                found.failures.append(NO_ROOM)
                break
            user = prompts.fill("understand", **fields, attempt=str(attempt), previous=previous)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            try:
                reply = budgeted_chat(server, budget, messages, schema, estimate, log=log, sleep=sleep, cap=limit,
                                      think=False, stage=STAGE)
                if reply.done_reason == LENGTH:
                    raise OutputError(LENGTH)
                reading = parse_understanding(reply.content, lexicon)
                break
            except ServerProtocolError:
                previous = "protocol_error"
            except OutputError as error:
                previous = error.code
            found.failures.append(previous)
    except (BudgetExceeded, ContextOverflow, ServerRequestError) as error:
        found.failures.append(next(code for kind, code in _STOPS if isinstance(error, kind)))
    found.calls, found.tokens = budget.calls - calls, budget.tokens - tokens
    found.ok = int(reading is not None)
    return reading, found
