"""Orchestration of Phase-1 subphases P3, P4, and P5 with budget shield and fallback (D1-P, 27.11.2026).

Runs deterministic P1+P2 surface extraction (0 calls), then narrow non-thinking model calls P3, P4, and P5 within
both the question's fallback reserve and the subphase ceiling (`max_calls`, `max_tokens`). Preserves P3+P4 when P5
fails (`p5_failed`), optionally falls back to one monolithic D1 call within `early_call_limit` (with default
`retries = 1` and `early_call_limit = 2`, this is possible only after P3 fails, not after P4 fails), stops cleanly
on hard budget/context/request stops, and propagates `ServerUnavailable`. Transport retries inside `budgeted_chat`
can exceed the `5 / 1,200` subphase ceiling by up to `transport_retries` calls, while `QuestionBudget` (`15 / 12,000`)
always holds.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

from genai_skopje.answering.lexicon import Lexicon
from genai_skopje.answering.loop import LENGTH, NO_ROOM, question_text
from genai_skopje.answering.output import OutputError
from genai_skopje.answering.prompts import EMPTY, Prompts
from genai_skopje.answering.subphases_assemble import assemble_p6, decimals_marks
from genai_skopje.answering.subphases_extract import (
    extract_p1,
    extract_p2,
    format_date_columns,
    format_p3_literals,
    format_p4_literals,
    format_p4_ops,
)
from genai_skopje.answering.subphases_parse import (
    format_p3_parts,
    format_p5_parts,
    p3_schema,
    p4_schema,
    p5_schema,
    parse_p3,
    parse_p4,
    parse_p5,
)
from genai_skopje.answering.understanding import (
    STAGE,
    UnderstandCounters,
    Understanding,
    _STOPS,
    ops_text,
    parse_understanding,
    understanding_schema,
)
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import Question, Source
from genai_skopje.model.call import ContextOverflow, budgeted_chat
from genai_skopje.model.server import ModelServer, ServerProtocolError, ServerRequestError
from genai_skopje.packing import PackingSettings, estimate_tokens
from genai_skopje.sql.engine import SessionTable

FALLBACK_MONOLITHIC = "monolithic_if_early"
FALLBACK_NONE = "none"
FALLBACK_MODES = (FALLBACK_MONOLITHIC, FALLBACK_NONE)
STAGE_P3 = "understand_p3"
STAGE_P4 = "understand_p4"
STAGE_P5 = "understand_p5"
P5_FAILED = "p5_failed"
_T = TypeVar("_T")


@dataclass(frozen=True)
class SubphaseLimits:
    """Per-phase call, token, retry, and fallback limits from `[answering]` in `settings.toml`."""
    max_calls: int = 5
    max_tokens: int = 1200
    retries: int = 1
    p3_max_tokens: int = 220
    p4_max_tokens: int = 380
    p5_max_tokens: int = 240
    p3_max_parts: int = 6
    quote_max_chars: int = 80
    early_call_limit: int = 2
    max_tables: int = 4
    max_cols: int = 16
    max_decimals: int = 6
    fallback: str = FALLBACK_MONOLITHIC
    monolithic_max_tokens: int = 600


@dataclass
class SubphaseCounters(UnderstandCounters):
    """Telemetry for subphased Phase-1 understanding (logged only when `understand_mode == "subphases"`)."""
    mode: str = "subphases"
    elapsed_ms: int = 0
    stages: list[str] = field(default_factory=list)

    def counters(self) -> dict[str, object]:
        return super().counters() | {
            "understand_mode": [self.mode],
            "understand_ms": self.elapsed_ms,
            "understand_stages": self.stages,
        }


def ask_understanding_subphases(
    question: Question,
    lexicon: Lexicon,
    prompts: Prompts,
    server: ModelServer,
    budget: QuestionBudget,
    *,
    room: Callable[[int], int | None],
    limits: SubphaseLimits,
    notes: str,
    packing: PackingSettings,
    sources: Sequence[Source] = (),
    tables: Sequence[SessionTable] = (),
    top_source_ids: frozenset[str] = frozenset(),
    log: RunLog | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[Understanding | None, SubphaseCounters]:
    """Run P1-P6 subphased question understanding within `budget` and `limits`."""
    started = clock()
    found = SubphaseCounters()
    start_calls, start_tokens = budget.calls, budget.tokens
    q_text = question_text(question)
    p1 = extract_p1(
        question.question, question.context, lexicon,
        sources=sources, tables=tables, top_source_ids=top_source_ids,
        quote_max_chars=limits.quote_max_chars, max_tables=limits.max_tables,
    )
    p2 = extract_p2(question.question, question.context, lexicon)
    attempts = 1 + limits.retries

    def estimate(messages: list[dict]) -> int:
        return sum(estimate_tokens(message["content"], packing) for message in messages)

    def sub_cap(stage_limit: int) -> int | None:
        calls_used = budget.calls - start_calls
        tokens_used = budget.tokens - start_tokens
        wanted = min(stage_limit, limits.max_tokens - tokens_used)
        if calls_used >= limits.max_calls or wanted < server.settings.min_call_tokens:
            return None
        return room(wanted)

    def call_stage(
        stage_name: str,
        system_name: str,
        prompt_name: str,
        fields: dict[str, str],
        schema: dict,
        stage_limit: int,
        max_tries: int,
        parse_fn: Callable[[str], _T],
    ) -> tuple[_T | None, bool]:
        system = prompts.fill(system_name)
        previous = EMPTY
        for attempt in range(1, max_tries + 1):
            limit = sub_cap(stage_limit)
            if limit is None:
                found.failures.append(NO_ROOM)
                return None, True
            user = prompts.fill(prompt_name, **fields, attempt=str(attempt), attempts=str(max_tries), previous=previous)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            found.stages.append(stage_name)
            try:
                reply = budgeted_chat(
                    server, budget, messages, schema, estimate,
                    log=log, sleep=sleep, cap=limit, think=False, stage=stage_name,
                )
                if reply.done_reason == LENGTH:
                    raise OutputError(LENGTH)
                return parse_fn(reply.content), False
            except ServerProtocolError:
                previous = "protocol_error"
            except OutputError as error:
                previous = error.code
            found.failures.append(previous)
        return None, False

    def maybe_fallback(no_room_hit: bool) -> Understanding | None:
        early = (budget.calls - start_calls) <= limits.early_call_limit
        if no_room_hit or limits.fallback != FALLBACK_MONOLITHIC or not early:
            return None
        mono, _ = call_stage(
            STAGE, "understand_system", "understand",
            {"question": q_text, "notes": notes or EMPTY, "ops": ops_text(lexicon)},
            understanding_schema(lexicon), limits.monolithic_max_tokens, 1,
            lambda raw: parse_understanding(raw, lexicon),
        )
        return mono

    reading: Understanding | None = None
    try:
        p3, p3_no_room = call_stage(
            STAGE_P3, "understand_p3_system", "understand_p3",
            {"question": q_text, "literals": format_p3_literals(p1, p2)},
            p3_schema(limits.p3_max_parts, max_decimals=limits.max_decimals), limits.p3_max_tokens, attempts,
            lambda raw: parse_p3(raw, max_parts=limits.p3_max_parts, max_decimals=limits.max_decimals),
        )
        if p3 is None:
            reading = maybe_fallback(p3_no_room)
        else:
            part_count = len(p3.parts)
            p4, p4_no_room = call_stage(
                STAGE_P4, "understand_p4_system", "understand_p4",
                {
                    "question": q_text,
                    "parts": format_p3_parts(p3),
                    "literals": format_p4_literals(
                        p1, tables, top_source_ids, max_tables=limits.max_tables, max_cols=limits.max_cols,
                    ),
                    "ops": format_p4_ops(lexicon),
                },
                p4_schema(lexicon, part_count), limits.p4_max_tokens, attempts,
                lambda raw: parse_p4(raw, lexicon, part_count),
            )
            if p4 is None:
                reading = maybe_fallback(p4_no_room)
            else:
                p5, _ = call_stage(
                    STAGE_P5, "understand_p5_system", "understand_p5",
                    {
                        "question": q_text,
                        "parts": format_p5_parts(p3, p4),
                        "notes": notes or EMPTY,
                        "date_columns": format_date_columns(
                            tables, lexicon, top_source_ids, max_tables=limits.max_tables,
                        ),
                    },
                    p5_schema(part_count), limits.p5_max_tokens, attempts,
                    lambda raw: parse_p5(raw, part_count),
                )
                if p5 is None:
                    found.failures.append(P5_FAILED)
                reading = assemble_p6(p1, p2, p3, p4, p5, lexicon)
                found.marks.extend(decimals_marks(p1, p3))
    except (BudgetExceeded, ContextOverflow, ServerRequestError) as error:
        found.failures.append(next(code for kind, code in _STOPS if isinstance(error, kind)))
        reading = None

    found.calls = budget.calls - start_calls
    found.tokens = budget.tokens - start_tokens
    found.ok = int(reading is not None)
    found.elapsed_ms = max(0, round((clock() - started) * 1000))
    return reading, found
