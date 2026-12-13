"""Multi-turn SQL v2 answering agent with Auto-Provenance and mixed-source visibility (Round 002).

Replaces the closed DSL with a general read-only SQLite SELECT loop:
1. Materializes every readable non-guide source via `SqlStore` (tabular sources -> cached SQLite DB; documents stay
   explicitly visible as document sources; failed materializations show as Unreadable, never Document).
2. Pure document questions (0 SQL tables) route directly to `pack` with 0 wasted model calls.
3. Tabular and mixed-source questions run up to `sql_max_steps` turns with a simple 2- or 3-action JSON schema
   (`sql`, `answer`, and `use_documents` when documents are present), guarding against duplicate-query loops and
   truncating history cleanly on line boundaries within `sql_history_max_tokens`.
4. Valid answers require at least one real source table read (`session.provenance()`) and ALWAYS get verified
   newest-first Auto-Provenance evidence lines from `SqlSession`.
5. `sql_think` (and `sql_think_first_turn_only`) toggle thinking on the exact same core for clean A/B measurement.
"""

import functools
import hashlib
import re
import sqlite3
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from genai_skopje.answering.agent import Trace
from genai_skopje.answering.checks import EMPTY as EMPTY_ANSWER
from genai_skopje.answering.checks import (GAVE_UP_WITH_ROWS, HARD_CODES, NUMBER_NOT_FROM_SQL, SQL_TEXT, ShareWords,
                                           answer_problems, date_notes, gave_up_with_rows, is_soft_only,
                                           number_not_from_sql, problem_reasons, worse_after_soft_repair)
from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.answering.loop import NO_ROOM, OK, Asking, Outcome, answer_question, question_text
from genai_skopje.answering.output import OutputError, read_json
from genai_skopje.answering.postprocess import clean_answer
from genai_skopje.answering.prompts import ANSWER_CHECK_PROMPT, EMPTY, PromptError, Prompts
from genai_skopje.answering.correction import correct_understanding
from genai_skopje.answering.lexicon import Lexicon, lexicon_path, load_lexicon
from genai_skopje.answering.program_parts import PartsCounters, prepare_understanding
from genai_skopje.answering.program_periods import PeriodCounters, period_counters, settle_periods, trace_periods
from genai_skopje.answering.question_values import expected_answer, is_yes_no, question_dates, question_values
from genai_skopje.answering.subphases_call import SubphaseLimits, ask_understanding_subphases
from genai_skopje.answering.understanding import (UnderstandCounters, Understanding, ask_understanding,
                                                  reading_record, understanding_notes)
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.evidence import evidence_line
from genai_skopje.locators import format_locator
from genai_skopje.model.call import ContextOverflow
from genai_skopje.model.server import ModelServer, ServerRequestError, ServerUnavailable
from genai_skopje.packing import Label, Packed, PackingSettings, estimate_tokens
from genai_skopje.readers import ReadError
from genai_skopje.retrieval import RetrievalResult
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.sql.documents import (
    DocumentCitation,
    DocumentConfig,
    DocumentPassage,
    extract_document_conventions,
    extract_numbers_from_text,
    format_document_passages,
    narrow_passage_locator,
    search_document_passages,
    verify_document_answer,
)
from genai_skopje.sql.binding import BOUND, Binding, bind_understanding, render_understanding
from genai_skopje.sql.choose_links import ChooseCounters, ChooseLimits, RankInputs, choose_links
from genai_skopje.sql.emptywhere import aggregate_without_group
from genai_skopje.sql.engine import ProvenanceItem, SqlResult, SqlSession, _strip_sql_comments
from genai_skopje.sql.feeds import feed_for_dates, feed_period
from genai_skopje.sql.geometry import inspect_context_crs
from genai_skopje.sql.linking import LinkingConfig, extract_companion_excerpts
from genai_skopje.sql.multipart import (
    ContextConventions,
    PartAnswer,
    PartBudget,
    QuestionPart,
    allocate_part_budgets,
    apply_conventions_to_sql_result,
    compose_multipart_answer,
    decompose_question,
    extract_context_conventions,
    merge_conventions,
)
from genai_skopje.sql.plan_sql import D4Outcome, PlanSqlConfig, classify_question_type, run_plan_sql
from genai_skopje.sql.schema import RenderedSchema, format_sql_result, render_schema, render_sources
from genai_skopje.sql.shape_notes import ShapeNotesConfig, build_shape_notes, resolve_d4_shape_targets
from genai_skopje.sql.sources import RankedSource, rank_sources
from genai_skopje.sql.store import ISO_DATE_UNITS, SourceSql, SqlStore
from genai_skopje.tables.sqlnotes import AuditTiming, build_audit_lines, render_audit_block

ROUTE_SQL = "sql"
ROUTE_PACK = "pack"
_HASH_CHARS = 16
_IDENT_RE = re.compile(r"[a-z_][a-z0-9_]*")
_STOPS = ((BudgetExceeded, "budget_exhausted"), (ContextOverflow, "context_overflow"),
          (ServerRequestError, "request_error"))
_MATERIALIZE_ERRORS = (sqlite3.Error, OSError, ReadError, DataError, ValueError)
_LOOP_ERRORS = (sqlite3.Error, OSError, ReadError, DataError, PromptError)
# What the answer check (package A, 25.11.2026) does with a final answer.
_ACCEPT, _REPAIR, _STOP = "accept", "repair", "stop"
ANSWER_CHECK = ANSWER_CHECK_PROMPT


@dataclass(frozen=True)
class SqlAction:
    action: str
    query: str = ""
    text: str = ""
    parts: tuple[PartAnswer, ...] = ()
    doc_citations: tuple[DocumentCitation, ...] = ()
    part_doc_citations: Mapping[int, tuple[DocumentCitation, ...]] = field(default_factory=dict)


@dataclass
class _SqlRun:
    route: str = ROUTE_PACK
    stops: list[str] = field(default_factory=list)
    sql_calls: int = 0
    sql_ok: int = 0
    sql_errors: int = 0
    sql_error_codes: list[str] = field(default_factory=list)
    sql_tables: int = 0
    sql_tables_shown: int = 0
    sql_docs: int = 0
    sql_schema_tokens: int = 0
    sql_schema_cut: int = 0
    queries: list[str] = field(default_factory=list)
    hashes: dict[str, str] = field(default_factory=dict)
    # Package A (25.11.2026): the counters of the answer check, logged only when it is on.
    answer_check: bool = False
    check_rejects: list[str] = field(default_factory=list)
    check_repairs: int = 0
    # Package D3 (27.11.2026): whether data-shape notes were enabled and their estimated token count.
    shape_notes_enabled: bool = False
    shape_notes_tokens: int = 0
    crs_marks: list[str] = field(default_factory=list)
    # The exception D3 raised while building the shape notes, for the trace; None when it did not.
    shape_notes_error: dict[str, str] | None = None
    # The audit notes of the tables (1.12.2026): whether they were on, their estimated tokens and the exception that
    # building them raised; logged only when the setting is on.
    audit_notes_enabled: bool = False
    audit_notes_tokens: int = 0
    audit_notes_error: dict[str, str] | None = None
    # True when the audit passed its time limit and kept only the lines built until then.
    audit_notes_timeout: bool = False
    # An answer sent back only for soft problems: every exit without a better answer returns it, never the pack.
    kept: Outcome | None = None
    # Its problems (package B, 25.11.2026): the repair of a give-up needs no number.
    kept_codes: tuple[str, ...] = ()
    # Package B (25.11.2026): the failing queries repaired without a model call, logged only when that is on.
    auto_repair: bool = False
    auto_repairs: int = 0
    # Package E1 (29.11.2026): the empty results fixed by the one stored value a condition means, logged when on.
    empty_diagnose: bool = False
    empty_fixes: int = 0
    # Package E3 (29.11.2026): the shares of 100 % or 0 % given the counts of the program, logged only when that is on.
    share_fix: bool = False
    share_fixes: int = 0
    # Package D1 (25.11.2026): the understanding phase, logged only when it ran.
    understand: UnderstandCounters | None = None
    understanding: Understanding | None = None
    understand_marks: tuple[str, ...] = ()
    understand_bindings: tuple[Binding, ...] = ()
    # The program's periods (exp/p4, 29.11.2026), logged only when sql_program_periods is on.
    periods: PeriodCounters | None = None
    # Package D4 (27.11.2026): deterministic SQL plan counters, logged only when sql_plan_execute is on.
    d4_enabled: bool = False
    d4_outcome: D4Outcome | None = None
    d4_seeded_outcome: D4Outcome | None = None
    d4_seeded_sql_calls: int = 0
    # What D4 chose per part when it ran (D4Outcome.chosen), for the trace only (29.11.2026).
    d4_chosen: tuple[Mapping[str, object], ...] = ()
    # Phases 2 and 3 (experiment of 29.11.2026): their counters, logged only when they ran, and their trace.
    program_parts: PartsCounters | None = None
    program_trace: dict[str, object] | None = None
    # Phases 5 and 6 (the owner's design of 29.11.2026): their counters, logged only when sql_choose_links is on,
    # and per part what they offered and chose, for the trace.
    choose: ChooseCounters | None = None
    choose_trace: list[dict[str, object]] = field(default_factory=list)

    def counters(self, asking: Asking | None, calls: int, tokens: int, fallback: bool) -> dict[str, object]:
        checks: dict[str, object] = ({"answer_check_rejects": self.check_rejects,
                                      "answer_check_repairs": self.check_repairs} if self.answer_check else {})
        if self.auto_repair:
            checks["sql_auto_repairs"] = self.auto_repairs
        if self.empty_diagnose:
            checks["sql_empty_fixes"] = self.empty_fixes
        if self.share_fix:
            checks["sql_share_fixes"] = self.share_fixes
        if self.understand is not None:
            checks |= self.understand.counters()
        if self.program_parts is not None:
            checks |= self.program_parts.counters()
        if self.choose is not None:
            checks |= self.choose.counters()
        if self.periods is not None:
            checks |= period_counters(self.periods)
        # Package D3 counters only when the shape notes are on, so a run with them off logs as build 1 does.
        shape = ({"shape_notes_enabled": 1, "shape_notes_tokens": self.shape_notes_tokens}
                 if self.shape_notes_enabled else {})
        if self.shape_notes_error is not None:
            shape["shape_notes_error"] = 1
        if self.audit_notes_enabled:
            shape["audit_notes_tokens"] = self.audit_notes_tokens
            if self.audit_notes_timeout:
                shape["audit_notes_timeout"] = 1
        if self.audit_notes_error is not None:
            shape["audit_notes_error"] = 1
        if self.d4_enabled:
            checks |= (
                self.d4_outcome.to_run_counters()
                if self.d4_outcome is not None
                else {
                    "d4_evaluated": 0,
                    "d4_executed": 0,
                    "d4_fallback": 0,
                    "d4_answer_type": [],
                    "d4_fallback_reason": [],
                }
            )
        dedup_crs = list(dict.fromkeys(self.crs_marks))
        crs_extra: dict[str, object] = {"context_crs_rejects": dedup_crs} if dedup_crs else {}
        return {
            "route": [self.route],
            "agent_calls": calls,
            "agent_tokens": tokens,
            "agent_fallback": int(fallback),
            "agent_failures": asking.failures if asking else [],
            "agent_repairs": asking.repairs if asking else 0,
            "think_length_fallbacks": asking.think_length_fallbacks if asking else 0,
            "think_truncated": asking.think_truncated if asking else 0,
            "think_force_closed": asking.think_force_closed if asking else 0,
            "think_force_close_ok": asking.think_force_close_ok if asking else 0,
            "think_force_close_repairs": asking.think_force_close_repairs if asking else 0,
            "agent_stop": self.stops,
            "sql_calls": self.sql_calls,
            "sql_ok": self.sql_ok,
            "sql_errors": self.sql_errors,
            "sql_error_codes": self.sql_error_codes,
            "sql_tables": self.sql_tables,
            "sql_tables_shown": self.sql_tables_shown,
            "sql_docs": self.sql_docs,
            "sql_schema_tokens": self.sql_schema_tokens,
            "sql_schema_cut": self.sql_schema_cut,
        } | shape | checks | crs_extra


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_HASH_CHARS]


def _norm_sql(query: str) -> str:
    """Normalizes SQL keywords/whitespace outside quoted literals while preserving exact literal text (F1)."""
    s = query.strip().rstrip(";").strip()
    out: list[str] = []
    i = 0
    n = len(s)
    prev_space = False
    while i < n:
        ch = s[i]
        if ch in ("'", '"', "`", "["):
            end_ch = "]" if ch == "[" else ch
            if prev_space and out:
                out.append(" ")
                prev_space = False
            out.append(ch)
            i += 1
            while i < n:
                c2 = s[i]
                out.append(c2)
                i += 1
                if c2 == end_ch:
                    if end_ch in ("'", '"') and i < n and s[i] == end_ch:
                        out.append(s[i])
                        i += 1
                        continue
                    break
        elif ch.isspace():
            prev_space = True
            i += 1
        else:
            if prev_space and out:
                out.append(" ")
                prev_space = False
            out.append(ch.lower())
            i += 1
    return "".join(out)


def _build_error_repair_hint(query: str, session: SqlSession, *, max_cols: int = 60) -> str:
    tokens = set(_IDENT_RE.findall(query.lower()))
    parts: list[str] = []
    for v_name, v_cols, _ in session.helper_views:
        if v_name.lower() in tokens:
            parts.append(f"{v_name}({', '.join(v_cols[:max_cols])})")
    matched = [t for t in session.tables if t.sql_name.lower() in tokens]
    targets = matched if matched else ([] if parts else list(session.tables[:4]))
    for t in targets[:4]:
        parts.append(f"{t.sql_name}({', '.join(c.name for c in t.meta.columns[:max_cols])})")
    return "; ".join(parts)


def _next_step_hint(
    status: str, *, answer_only: bool, ctx_crs_label: str = "", repair_detail: str = "",
    has_doc_passages: bool = False, can_answer_from_docs: bool = False,
) -> str:
    crs_note = (
        f" State explicitly in your answer that {ctx_crs_label} (from the question context) was used."
        if ctx_crs_label else ""
    )
    doc_note = (
        " If citing a fact or number from a Document passage [D1..Dk], include "
        "\"doc_citations\": [{\"label\": \"D1\", \"claim\": \"...\"}] and copy numbers verbatim."
        if has_doc_passages else ""
    )
    if answer_only:
        src_phrase = (
            "from the SQL results or cited document passages above"
            if has_doc_passages else "from the SQL results above"
        )
        return (
            "Write the final answer now as {\"action\": \"answer\", \"text\": \"...\"} in one clear, complete sentence "
            f"using the exact verified values {src_phrase}.{crs_note}{doc_note}"
        )
    if status == "start":
        if has_doc_passages and can_answer_from_docs:
            return (
                "Write a single read-only SQLite SELECT query against the SQL tables to compute or retrieve the "
                "answer. ONLY answer directly from a Document passage [D1..Dk] (with \"doc_citations\": [{\"label\": "
                "\"D1\", \"claim\": \"...\"}]) if the answer is stated verbatim in [D1..Dk] and NOT in the SQL tables."
            )
        return "Write a single read-only SQLite SELECT query to compute or retrieve the values needed for the question."
    if status == "unverified_doc_number":
        if not can_answer_from_docs:
            return (
                f"Your previous document-cited answer was REJECTED ({repair_detail}). "
                "Write a single read-only SQLite SELECT query against the SQL tables to compute the answer."
            )
        return (
            f"Your previous document-cited answer was REJECTED ({repair_detail}). "
            f"Copy ONLY exact numbers verbatim from the cited [D1..Dk] passage or compute via SQL.{doc_note}"
        )
    if status == "ok":
        return (
            "Review the SQL result above against the question. If any calculation (difference, percentage, share, "
            "ranking, date difference, or another table) is still missing, run a NEW SQL query; otherwise reply with "
            f"{{\"action\": \"answer\", \"text\": \"...\"}}{crs_note} using the exact SQL values."
        )
    if status == "empty":
        extra = f" ({repair_detail})" if repair_detail else ""
        return (
            f"The previous query returned 0 rows{extra}. Write a DIFFERENT SELECT query (check SELECT DISTINCT values "
            "or relax WHERE) — do NOT repeat the previous query."
        )
    if status == "dup_ok":
        return (
            "You already ran that exact query and have its result above. Either write a DIFFERENT SQL query for any "
            f"missing calculation, or reply with {{\"action\": \"answer\", \"text\": \"...\"}}{crs_note} now."
        )
    if status == "dup_empty":
        extra = (
            f" Try {repair_detail} or relax WHERE." if repair_detail
            else " Run SELECT DISTINCT on the filter column or relax WHERE."
        )
        return f"Do NOT repeat the 0-row query.{extra}"
    if status == "dup_error":
        cols_note = f" Use ONLY: {repair_detail}" if repair_detail else ""
        return f"Do NOT repeat the failing SQL query — write a DIFFERENT SELECT query.{cols_note}"
    cols_note = f" Valid columns: {repair_detail}" if repair_detail else ""
    return (
        "Your previous SQL failed with an ERROR above. Do NOT repeat the failing query: rewrite it using ONLY "
        f"the exact table and column names listed in the ERROR message.{cols_note}"
    )


def _parse_doc_citations(raw: object) -> tuple[DocumentCitation, ...]:
    if not isinstance(raw, list):
        return ()
    out: list[DocumentCitation] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        lbl = item.get("label")
        if not isinstance(lbl, str) or not lbl.strip():
            continue
        claim_raw = item.get("claim")
        if not isinstance(claim_raw, str) or not claim_raw.strip():
            claim_raw = item.get("quote")
        claim = claim_raw.strip() if isinstance(claim_raw, str) else ""
        out.append(DocumentCitation(lbl.strip(), claim))
    return tuple(out)


def _parse_part_item(item: object) -> PartAnswer | None:
    if not isinstance(item, dict):
        return None
    idx = item.get("part")
    if isinstance(idx, bool) or not isinstance(idx, int) or idx < 1:
        return None
    status_raw = item.get("status", "answered")
    status = status_raw if status_raw in ("answered", "unanswerable") else "answered"
    text_raw = item.get("text", "")
    reason_raw = item.get("reason", "")
    text = text_raw.strip() if isinstance(text_raw, str) else ""
    reason = reason_raw.strip() if isinstance(reason_raw, str) else ""
    if status == "answered" and not text:
        return None
    return PartAnswer(idx, status, text, reason)


def _format_plan_guidance(
    parts: tuple[QuestionPart, ...],
    part_budgets: tuple[PartBudget, ...],
    conventions: ContextConventions,
    recorded: Mapping[int, PartAnswer],
    *,
    allow_answer: bool = True,
    step: int = 2,
) -> str:
    _ = conventions
    if step < 2 or not allow_answer or len(parts) < 2:
        return ""
    bmap = {b.part_index: b.calls for b in part_budgets}
    has_budget_zero = any(p.index not in recorded and bmap.get(p.index, 0) == 0 for p in parts)
    items: list[str] = []
    for p in parts:
        calls_left = bmap.get(p.index, 0)
        if p.index in recorded:
            items.append(f"({p.index}) [DONE] {p.text}")
        elif calls_left == 0:
            items.append(f"({p.index}) [no budget -> mark unanswerable] {p.text}")
        else:
            items.append(f"({p.index}) {p.text}")
    if recorded or has_budget_zero:
        return (
            "Answer ALL parts in order with exact values and units (use {\"action\": \"answer\", \"text\": \"...\"}, "
            "or \"parts\" / \"part_answer\" to complete remaining parts): " + "; ".join(items)
        )
    return (
        "Make sure every part of the question is covered with exact values and units "
        "(run another SQL query if any part is still missing): " + "; ".join(items)
    )


def sql_action_schema(*, allow_documents: bool, allow_answer: bool = True, answer_only: bool = False,
                      multipart: bool = False, has_doc_passages: bool = False) -> dict:
    doc_cite_schema = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "claim": {"type": "string"},
            },
            "required": ["label"],
        },
    }
    part_props: dict[str, object] = {
        "part": {"type": "integer"},
        "status": {"type": "string", "enum": ["answered", "unanswerable"]},
        "text": {"type": "string"},
        "reason": {"type": "string"},
    }
    if has_doc_passages:
        part_props["doc_citations"] = doc_cite_schema
    part_item = {
        "type": "object",
        "properties": part_props,
        "required": ["part", "status"],
    }
    if answer_only:
        props: dict[str, object] = {
            "action": {"type": "string", "enum": ["answer"]},
            "text": {"type": "string"},
        }
        req = ["action", "text"]
        if multipart:
            props["parts"] = {"type": "array", "items": part_item}
            req = ["action"]
        if has_doc_passages:
            props["doc_citations"] = doc_cite_schema
        return {"type": "object", "properties": props, "required": req, "additionalProperties": False}
    actions = ["sql"]
    if allow_answer:
        actions.append("answer")
        if multipart:
            actions.append("part_answer")
    if allow_documents:
        actions.append("use_documents")
    props = {
        "action": {"type": "string", "enum": actions},
        "query": {"type": "string"},
        "text": {"type": "string"},
    }
    if multipart and allow_answer:
        props["part"] = {"type": "integer"}
        props["status"] = {"type": "string", "enum": ["answered", "unanswerable"]}
        props["reason"] = {"type": "string"}
        props["parts"] = {"type": "array", "items": part_item}
    if has_doc_passages and allow_answer:
        props["doc_citations"] = doc_cite_schema
    return {
        "type": "object",
        "properties": props,
        "required": ["action"],
        "additionalProperties": False,
    }


def read_sql_action(raw: str, *, allow_documents: bool, allow_answer: bool = True,
                    answer_only: bool = False, multipart: bool = False,
                    has_doc_passages: bool = False) -> SqlAction:
    data = read_json(raw)
    action = data.get("action")
    if answer_only:
        allowed: tuple[str, ...] = ("answer",)
    else:
        allowed_list = ["sql"]
        if allow_answer:
            allowed_list.append("answer")
            if multipart:
                allowed_list.append("part_answer")
        if allow_documents:
            allowed_list.append("use_documents")
        allowed = tuple(allowed_list)
    if not isinstance(action, str) or action not in allowed:
        raise OutputError("bad_action")
    if action == "sql":
        query = data.get("query")
        if not isinstance(query, str) or not query.strip():
            raise OutputError("missing_query")
        return SqlAction("sql", query=query.strip())
    top_cites = _parse_doc_citations(data.get("doc_citations")) if has_doc_passages else ()
    if action == "part_answer":
        pa = _parse_part_item(data)
        if pa is None:
            # Recover gracefully if a small model picks "part_answer" without a "part" index but writes a valid answer.
            text_raw = data.get("text")
            if "part" not in data and isinstance(text_raw, str) and text_raw.strip():
                return SqlAction("answer", text=text_raw.strip(), doc_citations=top_cites)
            raise OutputError("bad_part")
        return SqlAction("part_answer", parts=(pa,), doc_citations=top_cites)
    if action == "answer":
        raw_parts = data.get("parts")
        parsed_parts: list[PartAnswer] = []
        part_cites: dict[int, tuple[DocumentCitation, ...]] = {}
        if multipart and isinstance(raw_parts, list):
            for item in raw_parts:
                pa = _parse_part_item(item)
                if pa is not None:
                    parsed_parts.append(pa)
                    if has_doc_passages and isinstance(item, dict):
                        ic = _parse_doc_citations(item.get("doc_citations"))
                        if ic:
                            part_cites[pa.part_index] = ic
        text = data.get("text")
        text_s = text.strip() if isinstance(text, str) else ""
        if parsed_parts:
            return SqlAction(
                "answer", text=text_s, parts=tuple(parsed_parts),
                doc_citations=top_cites, part_doc_citations=part_cites,
            )
        if not text_s:
            raise OutputError("missing_text")
        return SqlAction("answer", text=text_s, doc_citations=top_cites)
    return SqlAction("use_documents")


def _cap_line_tokens(line: str, max_tokens: int, packing: PackingSettings) -> str:
    if estimate_tokens(line, packing) <= max_tokens:
        return line
    lo, hi = 0, len(line)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(line[:mid] + "…", packing) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return (line[:lo] + "…") if lo > 0 else "…"


def _trim_turn_block(turn_idx: int, query: str, result: str, max_tokens: int, packing: PackingSettings) -> str:
    """Trims a single turn block on line boundaries and caps oversized wide lines within `max_tokens` (F10)."""
    q_line = _cap_line_tokens(f"Turn {turn_idx} SQL: {query}", max(max_tokens // 3, 20), packing)
    header = f"{q_line}\nResult:"
    lines = result.splitlines()
    if len(lines) <= 2:
        rem = max(max_tokens - estimate_tokens(header, packing) - 2, 10)
        body = _cap_line_tokens(result, rem, packing)
        return f"{header}\n{body}"
    col_budget = max((max_tokens - estimate_tokens(header, packing)) // 3, 15)
    col_line = _cap_line_tokens(lines[0], col_budget, packing)
    data_lines = lines[1:]
    kept = [header, col_line]
    shown = 0
    for row_line in data_lines:
        footer = f"... (shown {shown + 1} of {len(data_lines)} rows)"
        if shown == 0:
            row_budget = max(max_tokens - estimate_tokens("\n".join([*kept, footer]), packing) - 2, 10)
            row_line = _cap_line_tokens(row_line, row_budget, packing)
        cand = "\n".join([*kept, row_line, footer])
        if shown > 0 and estimate_tokens(cand, packing) > max_tokens:
            break
        kept.append(row_line)
        shown += 1
    if shown < len(data_lines):
        kept.append(f"... (shown {shown} of {len(data_lines)} rows)")
    return "\n".join(kept)


def _compact_turn_summary(turn_idx: int, query: str, result: str) -> str:
    lines = result.splitlines()
    brief = lines[1] if len(lines) >= 2 else (lines[0] if lines else "")
    q_short = " ".join(query.split())
    if len(q_short) > 100:
        q_short = q_short[:99] + "…"
    if len(brief) > 120:
        brief = brief[:119] + "…"
    return f"Turn {turn_idx} (summary) SQL: {q_short} -> {brief}"


def _format_history(turns: list[tuple[str, str]], max_tokens: int, packing: PackingSettings) -> str:
    """Formats turn history within `max_tokens`, cutting cleanly at line boundaries and keeping older summaries."""
    if not turns:
        return EMPTY
    blocks = [f"Turn {i} SQL: {q}\nResult:\n{r}" for i, (q, r) in enumerate(turns, start=1)]
    joined = "\n\n".join(blocks)
    if estimate_tokens(joined, packing) <= max_tokens:
        return joined
    # Keep latest turn full (or line-trimmed if itself oversized), then prepend earlier turns or compact summaries.
    last_idx = len(turns)
    last_q, last_r = turns[-1]
    last_block = blocks[-1]
    if estimate_tokens(last_block, packing) > max_tokens:
        last_block = _trim_turn_block(last_idx, last_q, last_r, max_tokens, packing)
    kept = [last_block]
    used = estimate_tokens(last_block, packing)
    for i in range(len(turns) - 2, -1, -1):
        full_b = blocks[i]
        full_t = estimate_tokens(full_b, packing) + 2
        if used + full_t <= max_tokens:
            kept.append(full_b)
            used += full_t
            continue
        summ = _compact_turn_summary(i + 1, turns[i][0], turns[i][1])
        summ_t = estimate_tokens(summ, packing) + 2
        if used + summ_t <= max_tokens:
            kept.append(summ)
            used += summ_t
    kept.reverse()
    return "\n\n".join(kept)


def _room(budget: QuestionBudget, settings: RunSettings, limit: int) -> Callable[[], int | None]:
    answering = settings.answering

    def cap() -> int | None:
        calls = budget.max_calls - budget.calls - answering.fallback_reserve_calls
        tokens = min(limit, budget.remaining_tokens - answering.fallback_reserve_tokens)
        return tokens if calls >= 1 and tokens >= settings.model.min_call_tokens else None

    return cap


@functools.cache
def _lexicon(setting: str, max_decimals: int) -> Lexicon:
    """The lexicon the setting understand_lexicon names, read once per run."""
    return load_lexicon(lexicon_path(setting), max_decimals=max_decimals)


def _choose_limits(answering: AnsweringSettings) -> ChooseLimits:
    """The limits of phases 5 and 6, with those of the value search of package D1."""
    return ChooseLimits(
        top_tables=answering.choose_links_top_tables, table_cols=answering.choose_links_table_cols,
        max_columns=answering.choose_links_max_columns, max_values=answering.choose_links_max_values,
        samples=answering.choose_links_samples, p5_max_tokens=answering.choose_links_p5_max_tokens,
        p6_max_tokens=answering.choose_links_p6_max_tokens, attempts=answering.choose_links_attempts,
        jokers=answering.choose_links_jokers, view_rows=answering.choose_links_view_rows,
        scan_values=answering.sql_value_match_max_values, max_val_chars=answering.sql_value_match_max_val_chars,
        sample_rows=answering.sql_distinct_sample_rows, scan_cols=answering.sql_value_match_scan_max_cols,
        max_offered=answering.sql_value_match_max_samples, binding_samples=answering.sql_value_match_max_samples,
        key_exact_names=answering.sql_key_exact_names, key_suffixes=answering.sql_key_suffixes,
        key_prefixes=answering.sql_key_prefixes, allow_unshared=answering.choose_links_allow_unshared,
        date_words=answering.choose_links_date_words,
    )


def _understand(question: Question, session: SqlSession, top_source_ids: frozenset[str], asking: Asking,
                budget: QuestionBudget, settings: RunSettings, run: _SqlRun,
                *, sources: Sequence[Source] = (), rank: RankInputs | None = None) -> str:
    """Phase 1 (package D1 / D1-P): the model's reading of the question (single call or P1-P6 subphases), corrected by
    the program and bound to the top-ranked tables, as the Understanding block of the SQL turns; "" without one.
    With sql_choose_links, phases 5 and 6 then let the model choose the table of each part, and its columns and
    values, among those the program offers (sql/choose_links.py); `rank` is what the schema's ranking used."""
    answering = settings.answering
    lexicon = _lexicon(answering.understand_lexicon, answering.understand_max_decimals)
    notes = understanding_notes(question.question, question.context, answering.sql_date_notes_max_lines)
    if answering.understand_mode == "subphases":
        limits = SubphaseLimits(
            max_calls=answering.understand_subphase_max_calls,
            max_tokens=answering.understand_subphase_max_tokens,
            retries=answering.understand_subphase_retries,
            p3_max_tokens=answering.understand_p3_max_tokens,
            p4_max_tokens=answering.understand_p4_max_tokens,
            p5_max_tokens=answering.understand_p5_max_tokens,
            p3_max_parts=answering.understand_p3_max_parts,
            quote_max_chars=answering.understand_quote_max_chars,
            early_call_limit=answering.understand_sub_early_call_limit,
            max_tables=answering.understand_sub_max_tables,
            max_cols=answering.understand_sub_max_cols,
            max_decimals=answering.understand_max_decimals,
            fallback=answering.understand_fallback,
            monolithic_max_tokens=answering.understand_max_tokens,
        )
        reading, run.understand = ask_understanding_subphases(
            question, lexicon, asking.prompts, asking.server, budget,
            room=lambda cap: _room(budget, settings, cap)(),
            limits=limits, notes=notes, packing=settings.packing,
            sources=sources, tables=session.tables, top_source_ids=top_source_ids,
            log=asking.log, sleep=asking.sleep,
        )
    else:
        finish = None
        if answering.sql_program_parts:
            notes, finish, run.program_parts, run.program_trace = prepare_understanding(
                question, lexicon, answering, asking.prompts, asking.server, budget,
                room=lambda cap: _room(budget, settings, cap)(), notes=notes, packing=settings.packing,
                log=asking.log, sleep=asking.sleep,
            )
        reading, run.understand = ask_understanding(
            question, lexicon, asking.prompts, asking.server, budget,
            cap=_room(budget, settings, answering.understand_max_tokens), attempts=answering.understand_max_attempts,
            notes=notes, packing=settings.packing, log=asking.log, sleep=asking.sleep,
        )
        if finish is not None:
            reading = finish(reading)
    if reading is None:
        return ""
    reading, marks = correct_understanding(reading, question.question, lexicon)
    if answering.sql_program_periods:
        reading, marks = _program_periods(question, reading, marks, lexicon, session, asking, budget, settings, run)
    chosen = [table for table in session.tables if table.source_id in top_source_ids]
    bindings = bind_understanding(
        reading, session, chosen or session.tables, lexicon,
        max_values=answering.sql_value_match_max_values, max_val_chars=answering.sql_value_match_max_val_chars,
        sample_rows=answering.sql_distinct_sample_rows, max_cols=answering.sql_value_match_scan_max_cols,
        max_offered=answering.sql_value_match_max_samples, max_samples=answering.sql_value_match_max_samples,
    )
    if answering.sql_choose_links:
        linked = choose_links(
            question, session, reading, bindings, lexicon, prompts=asking.prompts, server=asking.server, budget=budget,
            room=lambda cap: _room(budget, settings, cap)(), limits=_choose_limits(answering),
            rank=rank or RankInputs(), packing=settings.packing, log=asking.log, sleep=asking.sleep,
        )
        reading, bindings = linked.reading, linked.bindings
        run.choose, run.choose_trace = linked.counters, linked.trace
    run.understanding = reading
    run.understand.marks = list(dict.fromkeys((*run.understand.marks, *marks)))
    # D4 reads every mark of the reading, those of the subphases included, and falls back on one it does not know.
    run.understand_marks = tuple(run.understand.marks)
    run.understand_bindings = tuple(bindings)
    run.understand.bindings = [code for binding in bindings for code in (
        f"column_{binding.column_status}", *((f"value_{binding.value_status}",) if binding.value_status else ()))]
    return render_understanding(reading, bindings)


def _program_periods(question: Question, reading: Understanding, marks: tuple[str, ...], lexicon: Lexicon,
                     session: SqlSession, asking: Asking, budget: QuestionBudget, settings: RunSettings,
                     run: _SqlRun) -> tuple[Understanding, tuple[str, ...]]:
    """The program's periods in the reading in place of the model's (exp/p4, the owner's design of 29.11.2026), with
    the date orders of the session's date columns, and one pick call when a part needs it."""
    answering = settings.answering
    date_orders = frozenset(col.unit.removeprefix("iso_date_") for table in session.tables
                            for col in table.meta.columns if col.unit in ISO_DATE_UNITS)
    reading, marks, run.periods = settle_periods(
        question, reading, marks, lexicon, asking.prompts, asking.server, budget,
        cap=_room(budget, settings, answering.program_periods_max_tokens),
        attempts=answering.program_periods_attempts, part_words=answering.expected_answer_part_words,
        packing=settings.packing, date_orders=date_orders, log=asking.log, sleep=asking.sleep,
        years=(answering.program_periods_min_year, answering.program_periods_max_year),
    )
    return reading, marks


def _check_verdict(problems: tuple[str, ...], run: _SqlRun, budget: QuestionBudget, settings: RunSettings) -> str:
    """What to do with a final answer with these problems (package A, 25.11.2026): accept it, ask one repair while
    repairs are left and the call fits outside the fallback's reserve, or stop for the pack when a hard problem stays.
    A soft problem left after the repairs is accepted."""
    if not problems:
        return _ACCEPT
    answering = settings.answering
    room = _room(budget, settings, answering.sql_max_tokens)() is not None
    if run.check_repairs < answering.answer_check_repairs and room:
        run.check_rejects.extend(problems)
        run.check_repairs += 1
        return _REPAIR
    if any(code in HARD_CODES for code in problems):
        run.check_rejects.extend(problems)
        return _STOP
    return _ACCEPT


_SHARE_ASKED_RE = re.compile(r"\b(?:share|percentage|percent|per\s*cent|proportion)\b|%", re.IGNORECASE)
SHARE_HUNDRED_NOTE = ("NOTE (share_hundred): the share is exactly 100 %, so its condition may be in both the numerator "
                      "and the denominator. Put the condition only in the numerator, for example "
                      "SUM(CASE WHEN … THEN 1 ELSE 0 END) * 100.0 / COUNT(*).")
# The first characters of an exception's message kept in the trace.
_ERROR_MESSAGE_CHARS = 300
_SQL_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")
# The parts of a column name: split on "_" and on everything that is no letter or digit.
_NAME_PART_RE = re.compile(r"[\W_]+")


def _share_columns(question: str, res: SqlResult, query: str, column_words: Sequence[str], *,
                   zero: bool = False) -> list[int]:
    """The columns of the one row of `res` that hold a share of exactly 100 % when `question` asks for a share or
    percentage: exactly 1 in a column whose name holds one of `column_words` as a whole part, or exactly 100 in such a
    column or from a `query` that divides outside its literals and comments (package B, 25.11.2026; a plain count of 100
    is no share, review 1; "registration_count" holds no "ratio", review 2); with `zero`, exactly 0 is read as 100 is
    (package E3, 29.11.2026)."""
    if not _SHARE_ASKED_RE.search(question) or len(res.rows) != 1:
        return []
    divides = "/" in _SQL_LITERAL_RE.sub("''", _strip_sql_comments(query))
    words = {word.lower() for word in column_words}
    found: list[int] = []
    for index, (col, val) in enumerate(zip(res.columns, res.rows[0])):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        named = not words.isdisjoint(_NAME_PART_RE.split(col.lower()))
        if ((abs(val - 100) <= 1e-9 and (divides or named)) or (abs(val - 1) <= 1e-9 and named)
                or (zero and abs(val) <= 1e-9 and (divides or named))):
            found.append(index)
    return found


def _full_share(question: str, res: SqlResult, query: str, column_words: Sequence[str]) -> bool:
    """True when some column of `res` holds a share of exactly 100 % (see `_share_columns`)."""
    return bool(_share_columns(question, res, query, column_words))


# Package E3 (29.11.2026): a quoted literal or identifier, masked to its own length so that the offsets stay; and what
# makes a query more than one SELECT over one table.
_SQL_QUOTED_RE = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|\[[^\]]*\]")
_SHARE_FIX_DENY_RE = re.compile(r"\b(?:join|group\s+by|having|union|intersect|except|with|over)\b|;", re.IGNORECASE)
_SELECT_RE = re.compile(r"\bselect\b", re.IGNORECASE)
_FROM_RE = re.compile(r"\bfrom\b", re.IGNORECASE)
_WHERE_RE = re.compile(r"\bwhere\b", re.IGNORECASE)
_WHERE_END_RE = re.compile(r"\b(?:order\s+by|limit)\b", re.IGNORECASE)
# The tokens that split a condition at AND on its top level (the change of the plan approved on 29.11.2026).
_COND_TOKEN_RE = re.compile(r"\(|\)|\b(?:and|or|between)\b", re.IGNORECASE)
# A select item: its alias, and the wrappers that leave a share a share (review of 29.11.2026).
_ALIAS_RE = re.compile(r"(?:\s+as)?\s+(?:[A-Za-z_]\w*|\"x*\"|`x*`|\[x*\])\s*$", re.IGNORECASE)
_ROUND_RE = re.compile(r"round\s*\((?P<in>.*),\s*\d+\s*\)", re.IGNORECASE | re.DOTALL)
_CAST_RE = re.compile(r"cast\s*\((?P<in>.*)\s+as\s+\w+\s*\)", re.IGNORECASE | re.DOTALL)
_NUMBER_RE = re.compile(r"\d+(?:\.\d*)?")
# The only items allowed beside the share, a closed list (review 4 of 29.11.2026): a plain column reference (with its
# table, quoted or not) or a literal, with an optional alias; masked, so a quoted name is all "x".
_IDENT = r"(?:[A-Za-z_]\w*|\"x*\"|`x*`|\[x*\])"
_PLAIN_ITEM_RE = re.compile(rf"\s*(?:{_IDENT}(?:\s*\.\s*{_IDENT})?|[-+]?\d+(?:\.\d*)?|[-+]?\.\d+|'x*')"
                            rf"(?:\s+(?:as\s+)?{_IDENT})?\s*", re.IGNORECASE)
# Real arithmetic in a select item: a number with a decimal point, or a CAST.
_REAL_RE = re.compile(r"\d*\.\d|\d+\.|\bcast\b", re.IGNORECASE)
# A count of rows, with the condition of the rows it counts: COUNT(*), COUNT(*) FILTER (WHERE c), SUM of
# CASE WHEN c THEN 1 ELSE 0 END, SUM or COUNT of CASE WHEN c THEN 1 END.
_ONE = r"then\s+1(?:\.0*)?"
_ROW_COUNTS = (
    ("count", re.compile(r"count\s*\(\s*\*\s*\)", re.IGNORECASE)),
    ("count", re.compile(r"count\s*\(\s*\*\s*\)\s*filter\s*\(\s*where\b(?P<c>.*)\)", re.IGNORECASE | re.DOTALL)),
    ("sum", re.compile(rf"sum\s*\(\s*case\s+when\b(?P<c>.*?)\b{_ONE}\s+(?:else\s+0(?:\.0*)?\s+)?end\s*\)",
                       re.IGNORECASE | re.DOTALL)),
    ("count", re.compile(rf"count\s*\(\s*case\s+when\b(?P<c>.*?)\b{_ONE}\s+(?:else\s+null\s+)?end\s*\)",
                         re.IGNORECASE | re.DOTALL)),
)


def _and_spans(masked: str, start: int, end: int) -> list[tuple[int, int]] | None:
    """The spans of the conditions joined by AND on the top level of `masked[start:end]`; the AND of a BETWEEN stays in
    its condition. None when an OR is on the top level."""
    spans: list[tuple[int, int]] = []
    depth, piece, between = 0, start, False
    for match in _COND_TOKEN_RE.finditer(masked, start, end):
        token = match.group(0).lower()
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth:
            continue
        elif token == "or":
            return None
        elif token == "between":
            between = True
        elif between:
            between = False
        else:
            spans.append((piece, match.start()))
            piece = match.end()
    spans.append((piece, end))
    return spans


def _depths(text: str, start: int, end: int) -> list[int]:
    """The depth of parentheses after each character of `text[start:end]`."""
    depths, depth = [], 0
    for pos in range(start, end):
        depth += {"(": 1, ")": -1}.get(text[pos], 0)
        depths.append(depth)
    return depths


def _top_split(masked: str, start: int, end: int, char: str) -> list[tuple[int, int]]:
    """The spans of `masked[start:end]` split at `char` outside parentheses."""
    spans: list[tuple[int, int]] = []
    piece = start
    for pos, depth in zip(range(start, end), _depths(masked, start, end)):
        if masked[pos] == char and not depth:
            spans.append((piece, pos))
            piece = pos + 1
    spans.append((piece, end))
    return spans


def _unwrap(masked: str, start: int, end: int) -> tuple[int, int]:
    """The span without blanks, the parentheses around all of it, ROUND(..., n) and CAST(... AS type)."""
    while True:
        while start < end and masked[start].isspace():
            start += 1
        while end > start and masked[end - 1].isspace():
            end -= 1
        if (masked.startswith("(", start, end) and masked[end - 1] == ")"
                and all(depth > 0 for depth in _depths(masked, start, end - 1))):
            start, end = start + 1, end - 1
            continue
        wrapper = _ROUND_RE.fullmatch(masked, start, end) or _CAST_RE.fullmatch(masked, start, end)
        if wrapper is None or len(_top_split(masked, *wrapper.span("in"), ",")) > 1:
            return start, end
        start, end = wrapper.span("in")


def _row_count(masked: str, start: int, end: int) -> tuple[str, tuple[int, int] | None, list[str]] | None:
    """The kind and the span of the condition of the one count of rows in the product `masked[start:end]`, and its
    other factors, which are numbers; None when it is no such product."""
    found: tuple[str, tuple[int, int] | None] | None = None
    numbers: list[str] = []
    for f_start, f_end in _top_split(masked, *_unwrap(masked, start, end), "*"):
        f_start, f_end = _unwrap(masked, f_start, f_end)
        if _NUMBER_RE.fullmatch(masked, f_start, f_end):
            numbers.append(masked[f_start:f_end])
            continue
        match = next(((kind, m) for kind, pattern in _ROW_COUNTS if (m := pattern.fullmatch(masked, f_start, f_end))),
                     None)
        if match is None or found is not None:
            return None
        found = (match[0], match[1].span("c") if "c" in match[1].groupdict() else None)
    return None if found is None else (*found, numbers)


def _norm_condition(text: str) -> str:
    """A condition in lower case without blanks outside its literals, and without the parentheses around all of it."""
    out, last = [], 0
    for match in _SQL_QUOTED_RE.finditer(text):
        out += ["".join(text[last:match.start()].lower().split()), match.group(0)]
        last = match.end()
    norm = "".join([*out, "".join(text[last:].lower().split())])
    while norm.startswith("(") and norm.endswith(")") and all(depth > 0 for depth in _depths(norm, 0, len(norm) - 1)):
        norm = norm[1:-1]
    return norm


def _norm_conditions(text: str, masked: str, span: tuple[int, int]) -> set[str]:
    """The condition of `span`, whole and each of its conditions joined by AND, normalized."""
    found = {_norm_condition(text[span[0]:span[1]])}
    found.update(_norm_condition(text[a:b]) for a, b in _and_spans(masked, *span) or ())
    return found


def _held(text: str, masked: str, span: tuple[int, int], in_where: set[str]) -> bool:
    """True when WHERE holds the condition of `span`: whole, or each of its conditions joined by AND."""
    pieces = _and_spans(masked, *span)
    return (_norm_condition(text[span[0]:span[1]]) in in_where
            or (pieces is not None and all(_norm_condition(text[a:b]) in in_where for a, b in pieces)))


def _share_counts(query: str, column: int, value: object) -> tuple[str, str, str] | None:
    """The table (with its alias) and the conditions of the numerator and the denominator, as written, of the share
    `value` in the select item `column` of `query` (package E3, 29.11.2026); else None. The query is one SELECT over one
    table with a WHERE: no JOIN (nor a comma), no subquery, no GROUP BY, HAVING, compound, CTE or window; the WHERE ends
    before ORDER BY or LIMIT, and its conditions are joined by AND on the top level (no OR). The share is a count of
    rows over a bare COUNT(*), and only three forms give it (the narrowing approved on 29.11.2026):
    1. a numerator without a condition of its own and one condition in WHERE: the denominator is the whole table;
    2. a numerator whose CASE or FILTER condition WHERE holds: the denominator is WHERE without those conditions;
    3. an integer division that gives 0: the numerator's condition and WHERE over WHERE, in real arithmetic.
    Every other form gives None."""
    text = _strip_sql_comments(query).strip().rstrip(";").rstrip()
    masked = _SQL_QUOTED_RE.sub(lambda m: m.group(0)[0] + "x" * (len(m.group(0)) - 2) + m.group(0)[-1], text)
    if (not masked.lower().startswith("select") or len(_SELECT_RE.findall(masked)) != 1
            or _SHARE_FIX_DENY_RE.search(masked)):
        return None
    froms = list(_FROM_RE.finditer(masked))
    if len(froms) != 1:
        return None
    wheres = list(_WHERE_RE.finditer(masked, froms[0].end()))
    if len(wheres) != 1:
        return None
    source_masked = masked[froms[0].end():wheres[0].start()]
    if not source_masked.strip() or "," in source_masked or "(" in source_masked:
        return None
    tail = _WHERE_END_RE.search(masked, wheres[0].end())
    where_end = tail.start() if tail else len(text)
    where = text[wheres[0].end():where_end].strip()
    spans = _and_spans(masked, wheres[0].end(), where_end)
    items = _top_split(masked, len("select"), froms[0].start(), ",")
    # Beside the share only plain columns or literals: any other item may hold conditions of its own (reviews 3, 4).
    if (not where or spans is None or column >= len(items)
            or not all(index == column or _PLAIN_ITEM_RE.fullmatch(masked, a, b)
                       for index, (a, b) in enumerate(items))):
        return None
    item_start, item_end = items[column]
    alias = _ALIAS_RE.search(masked, item_start, item_end)
    item_start, item_end = _unwrap(masked, item_start, alias.start() if alias else item_end)
    sides = _top_split(masked, item_start, item_end, "/")
    if len(sides) != 2:
        return None
    numerator, denominator = _row_count(masked, *sides[0]), _row_count(masked, *sides[1])
    if numerator is None or denominator is None or denominator[:2] != ("count", None):
        return None
    conditions = [text[a:b].strip() for a, b in spans]
    in_where = {_norm_condition(cond) for cond in conditions}
    source = text[froms[0].end():wheres[0].start()].strip()
    if numerator[1] is None:
        return (source, where, "") if len(conditions) == 1 else None
    if _held(text, masked, numerator[1], in_where):
        in_numerator = _norm_conditions(text, masked, numerator[1])
        frame = [cond for cond in conditions if _norm_condition(cond) not in in_numerator]
        return source, where, " AND ".join(f"({cond})" for cond in frame)
    # Form 3: a 0 of integer division, multiplied by 100 or by nothing (review 3); a number of the denominator must
    # stand outside its parentheses, as a multiplier of the share (review 4).
    den_top = [masked[a:b].strip() for a, b in _top_split(masked, *sides[1], "*")
               if _NUMBER_RE.fullmatch(masked[a:b].strip())]
    if (value == 0 and not _REAL_RE.search(masked, item_start, item_end) and den_top == denominator[2]
            and [*numerator[2], *denominator[2]] in ([], ["100"])):
        return source, f"({where}) AND ({text[numerator[1][0]:numerator[1][1]].strip()})", where
    return None


def _share_fix(session: SqlSession, query: str, res: SqlResult, columns: Sequence[int],
               decimals: int) -> tuple[str, list[tuple[float, int, bool]]] | None:
    """The note with the numerator and the denominator the program counts for a share of 100 % or 0 % in one of
    `columns` of the one row of `res` from `query`, and its numbers for the answer check, when the denominator is larger
    (package E3, 29.11.2026); else None. The model gets the numbers as a fact and gives the answer."""
    parts = next((found for column in columns
                  if (found := _share_counts(query, column, res.rows[0][column])) is not None), None)
    if parts is None:
        return None
    source, num_where, den_where = parts
    numerator, denominator = session.count_rows(source, num_where), session.count_rows(source, den_where)
    if numerator is None or denominator is None or denominator <= numerator:
        return None
    share = numerator * 100.0 / denominator
    note = f"NOTE (share_fix): numerator {numerator} of {denominator} rows; share = {share:.{decimals}f} %"
    return note, [(float(numerator), 0, False), (float(denominator), 0, False), (share, 6, False)]


def _auto_repair(query: str, res: SqlResult, session: SqlSession, answering: AnsweringSettings,
                 run: "_SqlRun") -> tuple[SqlResult, str, str]:
    """The result of `query`, or of its one unambiguous repair when it failed (package B, 25.11.2026), with the query
    that ran and the note that tells the model what changed. A repair that fails again leaves the first error; one
    with only a hint adds it to the error."""
    if res.ok or not answering.sql_auto_repair:
        return res, query, ""
    fix = session.repair(query, res, column_similarity=answering.sql_auto_repair_column_similarity,
                         wide_columns=answering.sql_auto_repair_wide_columns,
                         wide_hint_max=answering.sql_auto_repair_wide_hint_max_columns)
    if fix is None:
        return res, query, ""
    if not fix.query:
        return replace(res, error_message=f"{res.error_message} Hint: {fix.hint}"), query, ""
    fixed = session.execute(fix.query)
    if not fixed.ok:
        return res, query, ""
    run.auto_repairs += 1
    return fixed, fix.query, f"NOTE (auto_repair): {fix.note}"


def _all_zero(res: SqlResult) -> bool:
    """True when `res` is one row whose every value is 0 or NULL."""
    return len(res.rows) == 1 and all(v is None or (isinstance(v, (int, float)) and v == 0) for v in res.rows[0])


def _empty_diagnose(query: str, res: SqlResult, session: SqlSession, answering: AnsweringSettings,
                    run: "_SqlRun") -> tuple[SqlResult, str, str]:
    """The result of `query`, or of its one fix when it returned no row, or one row of only 0 or NULL from a top-level
    aggregate without GROUP BY (package E1, 29.11.2026), with the query that ran and the note that tells the model what
    changed. A fix that returns no row (or again only 0 or NULL) leaves the first result; then, and without a fix, the
    hint names the conditions that alone match no row with their closest stored values. An aggregate that is truly 0,
    with no condition empty alone, is left as it is."""
    if not answering.sql_empty_diagnose or not res.ok:
        return res, query, ""
    zero = bool(res.rows) and _all_zero(res) and aggregate_without_group(query)
    if res.rows and not zero:
        return res, query, ""
    diag = session.diagnose_empty(query, max_values=answering.sql_empty_diagnose_max_values,
                                  max_distinct=answering.sql_empty_diagnose_max_distinct)
    if diag is None:
        return res, query, ""
    if diag.query:
        fixed = session.execute(diag.query)
        if fixed.ok and fixed.rows and not (zero and _all_zero(fixed)):
            run.empty_fixes += 1
            return fixed, diag.query, f"NOTE (empty_fix): {diag.note}"
    if zero:
        # One row: the result does not show empty_hint, so the hint goes in the note, and only there.
        return res, query, f"NOTE (empty_diagnose): {diag.hint}"
    # Added to the stored-values hint, which keeps its examples (review 1, 29.11.2026).
    return replace(res, empty_hint="; ".join(part for part in (res.empty_hint, diag.hint) if part)), query, ""


def _source_signals(
    question: Question, packed: Packed, sources: Mapping[str, Source], guide_ids: set[str], failed_ids: set[str],
    boost: float, materialized: Mapping[str, SourceSql] | None = None, feed_by_date: bool = False,
) -> tuple[str | None, dict[str, float], frozenset[str]]:
    """What the question names among its readable sources (package A, 25.11.2026): the source to list first (the
    best, when it has a signal and is ahead of the next), the raise of the tables of the two best with a signal, and
    the sources with no signal while another is named exactly, to list by name only. With `feed_by_date` (package E4,
    29.11.2026), the one GTFS feed of `materialized` whose period covers the question's dates goes first instead and
    the other feeds are listed by name only."""
    candidates = [sources[a.source_id] for a in packed.aliases if a.problem is None and a.source_id not in failed_ids]
    ranked = rank_sources(question.question, question.context, candidates, guide_ids=guide_ids)
    named, raised, quiet = _ranked_signals(ranked, boost)
    days = question_dates(question.question, question.context) if feed_by_date and materialized else frozenset()
    if not days or materialized is None:
        return named, raised, quiet
    periods = {item.source_id: period for item in ranked if item.source_id in materialized
               and (period := feed_period(materialized[item.source_id])) is not None}
    feed = feed_for_dates(days, periods)
    if feed is None:
        return named, raised, quiet
    others = frozenset(periods) - {feed}
    return feed, {sid: up for sid, up in raised.items() if sid not in others} | {feed: boost}, (quiet - {feed}) | others


def _ranked_signals(ranked: Sequence[RankedSource], boost: float,
                    ) -> tuple[str | None, dict[str, float], frozenset[str]]:
    if not ranked or ranked[0].score <= 0.0:
        return None, {}, frozenset()
    named = ranked[0].source_id if len(ranked) == 1 or ranked[0].score > ranked[1].score else None
    raised = {item.source_id: boost for item in ranked[:2] if item.score > 0.0}
    quiet = (frozenset(item.source_id for item in ranked if item.score == 0.0)
             if any(item.strong for item in ranked) else frozenset())
    return named, raised, quiet


def _materialize_sources(
    question: Question, packed: Packed, result: RetrievalResult, sources: Mapping[str, Source],
    sql_store: SqlStore, run: _SqlRun,
) -> tuple[list[tuple[str, SourceSql]], dict[str, SourceSql], set[str], set[str], str]:
    guide_ids = {g.source_id for g in result.guides}
    ctx_dec = inspect_context_crs(question.context)
    run.crs_marks.extend(filter(None, (ctx_dec.rejected_mark,)))
    ctx_crs = ctx_dec.crs
    tabular: list[tuple[str, SourceSql]] = []
    materialized: dict[str, SourceSql] = {}
    failed_ids: set[str] = set()
    doc_count = 0
    used_ctx_label = ""
    for alias in packed.aliases:
        if alias.problem is not None or alias.source_id in guide_ids:
            continue
        source = sources[alias.source_id]
        try:
            mat = sql_store.materialize(source, crs_override=ctx_crs)
        except _MATERIALIZE_ERRORS:
            run.stops.append("materialize_error")
            failed_ids.add(alias.source_id)
            continue
        materialized[alias.source_id] = mat
        if mat.db_path is not None and mat.tables:
            tabular.append((alias.alias, mat))
            if ctx_crs is not None and any("CRS from context:" in t.title for t in mat.tables):
                used_ctx_label = ctx_crs[1]
            if mat.has_documents:
                doc_count += 1
        else:
            doc_count += 1
    run.sql_docs = doc_count
    return tabular, materialized, guide_ids, failed_ids, used_ctx_label


def _doc_config(answering: AnsweringSettings) -> DocumentConfig:
    return DocumentConfig(
        max_passages=answering.sql_doc_max_passages,
        max_passages_per_source=answering.sql_doc_max_passages_per_source,
        passage_max_chars=answering.sql_doc_passage_max_chars,
        max_tokens=answering.sql_doc_max_tokens,
        max_source_bytes=answering.sql_doc_max_source_bytes,
        max_text_chars=answering.sql_doc_max_text_chars,
        bm25_k1=answering.sql_rank_bm25_k1,
        bm25_b=answering.sql_rank_bm25_b,
        html_tables=answering.sql_html_tables,
    )


def _collect_sql_numbers(res: SqlResult) -> list[tuple[float, int, bool]]:
    out: list[tuple[float, int, bool]] = []
    for row in res.rows:
        for val in row:
            if isinstance(val, bool) or val is None:
                continue
            if isinstance(val, (int, float)):
                out.append((float(val), 0 if isinstance(val, int) else 6, False))
            elif isinstance(val, str):
                out.extend((v, d, pct) for _, v, d, pct in extract_numbers_from_text(val))
    return out


def _doc_verify_detail(unverified: tuple[str, ...], unknown: tuple[str, ...]) -> str:
    if unverified:
        return f"unverified_doc_number: {', '.join(unverified)} not found in cited passage"
    if unknown:
        return f"unknown doc_citations label(s): {', '.join(unknown)}"
    return "missing valid doc_citations label for document answer"


def _merge_provenance(*groups: Sequence[ProvenanceItem]) -> tuple[ProvenanceItem, ...]:
    merged: list[ProvenanceItem] = []
    seen: set[tuple[str, str]] = set()
    for grp in groups:
        for item in grp:
            key = (item.source_id, format_locator(item.locator))
            if key not in seen:
                seen.add(key)
                merged.append(item)
    return tuple(merged)


def _enrich_packed_for_pure_docs(
    packed: Packed,
    passages: Sequence[DocumentPassage],
    packing: PackingSettings,
) -> Packed:
    if packed.evidence_text.strip() or not passages:
        return packed
    blocks: list[str] = []
    labels = dict(packed.labels)
    budget_tok = max(0, packing.evidence_max_tokens - estimate_tokens(packed.sources_text, packing))
    used = 0
    for idx, p in enumerate(passages, start=1):
        lbl = f"E{idx}"
        loc_s = format_locator(p.locator)
        block = f"[{lbl}] {p.source_alias} {p.original_file}, {loc_s}\n{p.excerpt}\n"
        btok = estimate_tokens(block, packing) + 2
        if used + btok > budget_tok:
            break
        blocks.append(block)
        labels[lbl] = Label(lbl, p.source_id, p.original_file, p.locator, p.excerpt)
        used += btok
    if not blocks:
        return packed
    return replace(packed, evidence_text="\n".join(blocks), labels=labels)


def _narrow_pack_evidence(
    answer: str,
    evidence: tuple[str, ...],
    passages: Sequence[DocumentPassage],
    sources: Mapping[str, Source],
) -> tuple[str, ...]:
    if not evidence or not passages:
        return evidence
    by_key = {(p.source_id, format_locator(p.locator)): p for p in passages}
    ans_nums = [(v, d, pct) for _, v, d, pct in extract_numbers_from_text(answer, strip_part_labels=True)]
    refined: list[str] = []
    for line in evidence:
        parts = [seg.strip() for seg in line.split(" | ", 2)]
        if len(parts) != 3 or parts[0] not in sources:
            refined.append(line)
            continue
        sid, where, claim = parts
        src = sources[sid]
        pfx = f"{src.original_file}, "
        loc_s = where[len(pfx):] if where.startswith(pfx) else where
        passage = by_key.get((sid, loc_s))
        if passage is None:
            refined.append(line)
            continue
        narrowed, exact_line = narrow_passage_locator(passage, target_numbers=ans_nums, claim=claim or answer)
        new_loc_s = format_locator(narrowed)
        if new_loc_s == loc_s:
            refined.append(line)
            continue
        safe_claim = " ".join((claim or exact_line).replace("|", "/").split()).strip()
        refined.append(evidence_line(src, new_loc_s, safe_claim))
    return tuple(refined)


def _fill_sql_turn_prompt(
    asking: Asking,
    settings: RunSettings,
    *,
    q_prompt: str,
    sources_text: str,
    guides_text: str,
    schema_for_prompt: str,
    turns: list[tuple[str, str]],
    next_step: str,
    token_limit: int,
) -> str:
    answering = settings.answering
    history_text = _format_history(turns, answering.sql_history_max_tokens, settings.packing)
    prompt = asking.prompts.fill(
        "sql_turn", question=q_prompt, sources=sources_text, guides=guides_text,
        schema=schema_for_prompt, history=history_text, next_step=next_step,
    )
    est = estimate_tokens(asking.system + prompt, settings.packing)
    room_ctx = settings.model.num_ctx - token_limit - settings.model.context_margin_tokens
    if est > room_ctx and turns:
        tight_tok = max(
            answering.sql_history_max_tokens // answering.sql_history_tight_divisor,
            answering.sql_history_tight_min_tokens,
        )
        history_text = _format_history(turns[-1:], tight_tok, settings.packing)
        prompt = asking.prompts.fill(
            "sql_turn", question=q_prompt, sources=sources_text, guides=guides_text,
            schema=schema_for_prompt, history=history_text, next_step=next_step,
        )
    return prompt


def _make_shape_notes_config(
    answering: AnsweringSettings,
    *,
    max_chars: int,
    max_lines: int,
    max_tokens: int,
    max_tables: int | None = None,
) -> ShapeNotesConfig:
    return ShapeNotesConfig(
        max_chars=max_chars,
        max_lines=max_lines,
        max_tokens=max_tokens,
        sample_rows=answering.sql_shape_notes_sample_rows,
        max_tables=answering.sql_shape_notes_max_tables if max_tables is None else max_tables,
        max_code_values=answering.sql_shape_notes_max_code_values,
        total_tol=answering.sql_shape_notes_total_tol,
        vm_steps=answering.sql_shape_notes_vm_steps,
        total_vm_steps=answering.sql_shape_notes_total_vm_steps,
        max_queries=answering.sql_shape_notes_max_queries,
        probe_rows=answering.sql_shape_notes_probe_rows,
        total_max_group_rows=answering.sql_shape_notes_total_max_group_rows,
        total_col_min_share=answering.sql_shape_notes_total_col_min_share,
        text_num_min_share=answering.sql_shape_notes_text_num_min_share,
        text_clean_min_share=answering.sql_shape_notes_text_clean_min_share,
        active_null_min_share=answering.sql_shape_notes_active_null_min_share,
        m2o_max_distinct_share=answering.sql_shape_notes_m2o_max_distinct_share,
    )


def _attach_audit_notes(
    session: SqlSession,
    q_link: str,
    schema: RenderedSchema,
    schema_text: str,
    answering: AnsweringSettings,
    packing: PackingSettings,
    room_left: int,
    run: _SqlRun | None = None,
) -> tuple[str, int, int]:
    """Appends the audit notes of the tables to `schema_text` within `room_left` only when `sql_audit_notes` is on:
    lines the question names a table, column or date for, dropped from the end until the block fits the room."""
    if not answering.sql_audit_notes:
        return schema_text, room_left, 0
    timing = AuditTiming()
    lines = build_audit_lines(session, q_link, schema.active_tables, answering.sql_audit_notes_max_rows,
                              max_seconds=answering.sql_audit_notes_max_seconds, timing=timing)
    if run is not None:
        run.audit_notes_timeout = timing.timed_out
    while lines:
        block = render_audit_block(lines, answering.sql_audit_notes_max_chars)
        if not block:
            break
        merged = f"{schema_text}\n\n{block}"
        used = estimate_tokens(merged, packing) - estimate_tokens(schema_text, packing)
        if used <= max(0, room_left):
            return merged, room_left - used, used
        lines = lines[:-1]
    return schema_text, room_left, 0


def _attach_shape_notes(
    session: SqlSession,
    q_link: str,
    schema: RenderedSchema,
    answering: AnsweringSettings,
    packing: PackingSettings,
    room_left: int,
) -> tuple[str, int, int]:
    """Appends deterministic D3 data-shape notes within `room_left` only when `sql_shape_notes` is enabled."""
    if not answering.sql_shape_notes:
        return schema.text, room_left, 0
    eff_max_tok = min(answering.sql_shape_notes_max_tokens, max(0, room_left))
    res = build_shape_notes(
        session,
        q_link,
        schema.active_tables,
        active_columns=dict(schema.active_columns),
        cfg=_make_shape_notes_config(
            answering,
            max_chars=answering.sql_shape_notes_max_chars,
            max_lines=answering.sql_shape_notes_max_lines,
            max_tokens=eff_max_tok,
        ),
        packing=packing,
    )
    setattr(session, "_cached_shape_notes", res)
    if not res.text:
        return schema.text, room_left, 0
    merged = f"{schema.text}\n\n{res.text}"
    used_tok = max(res.tokens, estimate_tokens(merged, packing) - schema.tokens)
    return merged, room_left - used_tok, res.tokens


def _try_run_d4_plan(
    question: Question,
    q_link: str,
    q_prompt: str,
    sources_text: str,
    guides_text: str,
    schema: RenderedSchema,
    schema_for_prompt: str,
    session: SqlSession,
    sources: Mapping[str, Source],
    asking: Asking,
    budget: QuestionBudget,
    settings: RunSettings,
    run: _SqlRun,
    *,
    has_standalone_doc_passages: bool,
    conventions: ContextConventions,
    doc_conventions: ContextConventions,
    check_conventions: ContextConventions,
    col_units: Mapping[str, str],
    question_numbers: Sequence[tuple[float, int, bool]],
    expected_kind: str,
    ctx_crs_label: str,
    doc_conv_prov: Sequence[ProvenanceItem],
    applied_doc_convention: bool,
    share_words: ShareWords | None = None,
) -> tuple[Outcome | None, tuple[D4Outcome, str, str, list[tuple[float, int, bool]], int, bool] | None]:
    """Runs deterministic D4 plan execution + optional `answer_only` synthesis with full provenance rollback."""
    answering = settings.answering
    if run.understanding is None:
        run.d4_outcome = D4Outcome(used_d4=False, answer_type="unknown", fallback_reason="missing_understanding")
        return None, None
    if has_standalone_doc_passages:
        run.d4_outcome = D4Outcome(
            used_d4=False,
            answer_type=classify_question_type(run.understanding),
            fallback_reason="doc_passages_required",
        )
        return None, None

    # Any exception while D4 builds its shape facts or runs its plan sends the question back to the agent, never
    # fails it (29.11.2026; e.g. D3's totals on a REAL column holding '1,5').
    pre_batches = session.batch_count()
    try:
        req_names, eff_max_tables, needs_gtfs = resolve_d4_shape_targets(
            session,
            schema.active_tables,
            answering.sql_shape_notes_max_tables,
            d1=run.understanding,
            d1_bindings=run.understand_bindings,
        )
        cached_shape = getattr(session, "_cached_shape_notes", None)
        can_reuse_cached = (
            cached_shape is not None
            and bool(req_names)
            and set(req_names) <= {tf.table for tf in cached_shape.tables if tf.verified is True}
            and all(gf.verified is True for gf in cached_shape.gtfs)
            and (not needs_gtfs or bool(cached_shape.gtfs))
        )
        shape_res = (
            cached_shape
            if can_reuse_cached
            else build_shape_notes(
                session,
                q_link,
                schema.active_tables,
                active_columns=dict(schema.active_columns),
                d1=run.understanding,
                d1_bindings=run.understand_bindings,
                cfg=_make_shape_notes_config(
                    answering,
                    max_chars=max(answering.sql_shape_notes_max_chars, 1400),
                    max_lines=max(answering.sql_shape_notes_max_lines, 16),
                    max_tokens=max(answering.sql_shape_notes_max_tokens, 400),
                    max_tables=eff_max_tables,
                ),
                packing=settings.packing,
            )
        )

        saved_batches = session.batch_count()
        d4_out = run_plan_sql(
            run.understanding,
            run.understand_bindings,
            run.understand_marks,
            session=session,
            shape=shape_res,
            lexicon=_lexicon(answering.understand_lexicon, answering.understand_max_decimals),
            cfg=PlanSqlConfig(
                enabled=True,
                answer_only=answering.sql_plan_answer_only,
                max_parts=answering.sql_plan_max_parts,
                allow_unshared_choice=answering.choose_links_allow_unshared,
            ),
        )
        run.d4_chosen = d4_out.chosen
    except Exception as exc:  # noqa: BLE001 - D4 is optional: the agent answers instead
        del session._query_batches[pre_batches:]
        run.d4_outcome = D4Outcome(
            used_d4=False,
            answer_type=classify_question_type(run.understanding),
            fallback_reason="shape_facts_error",
            detail={"exception": type(exc).__name__, "message": str(exc)[:_ERROR_MESSAGE_CHARS]},
        )
        return None, None
    if not d4_out.used_d4 or d4_out.execution is None or d4_out.plan is None:
        del session._query_batches[saved_batches:]
        run.d4_outcome = d4_out
        return None, None
    if not session.provenance():
        del session._query_batches[saved_batches:]
        run.d4_outcome = D4Outcome(
            used_d4=False,
            answer_type=d4_out.answer_type,
            fallback_reason="missing_provenance",
            plan=d4_out.plan,
        )
        return None, None

    d4_exec = d4_out.execution
    disp_res, conv_note = (
        apply_conventions_to_sql_result(d4_exec.sql_result, conventions, col_units=col_units)
        if conventions.has_any() else (d4_exec.sql_result, "")
    )
    d4_rendered = f"{d4_exec.facts_text}\n({conv_note})" if conv_note else d4_exec.facts_text
    d4_nums = [*d4_exec.allowed_numbers, *_collect_sql_numbers(disp_res)]
    d4_rows = len(d4_exec.sql_result.rows)
    d4_doc_conv = bool(conv_note and doc_conventions.has_any())

    if not answering.sql_plan_answer_only:
        return None, (d4_out, d4_exec.sql, d4_rendered, d4_nums, d4_rows, d4_doc_conv)

    prompt = _fill_sql_turn_prompt(
        asking,
        settings,
        q_prompt=q_prompt,
        sources_text=sources_text,
        guides_text=guides_text,
        schema_for_prompt=schema_for_prompt,
        turns=[(d4_exec.sql, d4_rendered)],
        next_step=_next_step_hint("ok", answer_only=True, ctx_crs_label=ctx_crs_label),
        token_limit=answering.sql_max_tokens,
    )

    schema_json = sql_action_schema(
        allow_documents=False, allow_answer=True, answer_only=True, multipart=False, has_doc_passages=False,
    )
    action = asking.ask(
        prompt,
        schema_json,
        read=lambda raw: read_sql_action(
            raw, allow_documents=False, allow_answer=True, answer_only=True,
            multipart=False, has_doc_passages=False,
        ),
        cap=_room(budget, settings, answering.sql_max_tokens),
        think=False,
        stage="sql",
    )
    if action is None:
        del session._query_batches[saved_batches:]
        run.d4_outcome = D4Outcome(
            used_d4=False, answer_type=d4_out.answer_type,
            fallback_reason="answer_only_no_reply", plan=d4_out.plan,
        )
        return None, None

    cleaned = clean_answer(action.text, answering.max_answer_chars)
    if cleaned is None or not any(ch.isalnum() for ch in cleaned):
        del session._query_batches[saved_batches:]
        run.d4_outcome = D4Outcome(
            used_d4=False, answer_type=d4_out.answer_type,
            fallback_reason="answer_only_empty", plan=d4_out.plan,
        )
        return None, None

    if gave_up_with_rows(
        cleaned, answering.answer_check_give_up_phrases, question_numbers, d4_rows, yes_no=False,
    ):
        del session._query_batches[saved_batches:]
        run.d4_outcome = D4Outcome(
            used_d4=False, answer_type=d4_out.answer_type,
            fallback_reason="answer_only_abstention", plan=d4_out.plan,
        )
        return None, None

    use_soft = answering.answer_check and answering.answer_check_soft
    problems = answer_problems(
        question.question, question.context, cleaned, check_conventions,
        question_numbers, use_soft, expected_kind, answering.answer_check_question_types,
        share_words=share_words,
    )
    check_nums = use_soft and answering.answer_check_number_from_sql
    if problems or (check_nums and number_not_from_sql(
        cleaned, question_numbers, [*d4_nums, (float(d4_rows), 0, False)], d4_rows,
    )):
        del session._query_batches[saved_batches:]
        run.d4_outcome = D4Outcome(
            used_d4=False, answer_type=d4_out.answer_type,
            fallback_reason="answer_only_check_failed", plan=d4_out.plan,
        )
        return None, None

    run.sql_calls += 1
    run.sql_ok += 1
    run.queries.append(d4_exec.sql)
    run.d4_outcome = d4_out
    all_ev = _merge_provenance(
        tuple(reversed(session.provenance())),
        doc_conv_prov if (applied_doc_convention or d4_doc_conv) else (),
    )
    evidence = session.format_evidence(
        all_ev, sources,
        max_citations=answering.max_citations, max_claim_chars=answering.max_claim_chars,
    )
    return Outcome(cleaned, evidence, OK, {}), None


def _run_sql_loop(
    question: Question, packed: Packed, result: RetrievalResult, store: IndexStore, sources: Mapping[str, Source],
    tabular: list[tuple[str, SourceSql]], materialized: dict[str, SourceSql], guide_ids: set[str],
    failed_ids: set[str], asking: Asking, budget: QuestionBudget, settings: RunSettings, run: _SqlRun,
    *, ctx_crs_label: str = "",
) -> Outcome | None:
    answering = settings.answering
    allow_docs = run.sql_docs > 0
    q_text = question_text(question)
    # The dates of the question in exact form go next to its Context in the prompt only (package A, 25.11.2026).
    notes = (date_notes(question.question, question.context, answering.sql_date_notes_max_lines)
             if answering.sql_date_notes else "")
    # What the program read from the question goes below it (package B, 25.11.2026).
    date_orders = frozenset(col.unit.removeprefix("iso_date_") for _, mat in tabular for table in mat.tables
                            for col in table.columns if col.unit in ISO_DATE_UNITS)
    values = (question_values(question.question, question.context, date_orders)
              if answering.question_values else "")
    expected = (expected_answer(question.question, question.context, parts=answering.expected_answer_parts,
                                part_words=answering.expected_answer_part_words)
                if answering.expected_answer_type else None)
    q_prompt = "\n".join(part for part in (q_text, values, expected.line if expected else "", notes) if part)
    # A share of exactly 100 % or 0 % is marked for one repair (package B2, 27.11.2026).
    share_words = (ShareWords(answering.answer_check_share_words, answering.answer_check_share_unbounded_words)
                   if answering.answer_check_share_extreme else None)
    linking_cfg = LinkingConfig(
        bm25_k1=answering.sql_rank_bm25_k1,
        bm25_b=answering.sql_rank_bm25_b,
        head_weight=answering.sql_rank_head_weight,
        col_weight=answering.sql_rank_col_weight,
        val_weight=answering.sql_rank_val_weight,
        companion_weight=answering.sql_rank_companion_weight,
        hit_weight=answering.sql_rank_hit_weight,
        twin_diff_weight=answering.sql_rank_twin_diff_weight,
        twin_col_jaccard=answering.sql_twin_col_jaccard,
        twin_tie_margin=answering.sql_twin_tie_margin,
        twin_max_tied=answering.sql_twin_max_tied,
        meta_penalty=answering.sql_rank_meta_penalty,
        distinct_max_rows=answering.sql_distinct_max_rows,
        distinct_sample_rows=answering.sql_distinct_sample_rows,
        distinct_max_values=answering.sql_distinct_max_values,
        distinct_max_val_chars=answering.sql_distinct_max_val_chars,
        distinct_max_cols=answering.sql_distinct_max_cols,
        companion_max_tokens=answering.sql_companion_max_tokens,
        companion_max_excerpts=answering.sql_companion_max_excerpts,
        companion_excerpt_chars=answering.sql_companion_excerpt_chars,
        value_match_scan_max_cols=answering.sql_value_match_scan_max_cols,
        value_match_max_values=answering.sql_value_match_max_values,
        value_match_max_val_chars=answering.sql_value_match_max_val_chars,
        value_match_max_cols=answering.sql_value_match_max_cols,
        value_match_max_samples=answering.sql_value_match_max_samples,
    )
    companion_excerpts_008, companion_texts = extract_companion_excerpts(
        q_text, packed.aliases, materialized, sources, store, settings.packing,
        guide_ids=guide_ids, cfg=linking_cfg,
    )
    standalone_doc_search = (
        search_document_passages(
            q_text, packed.aliases, materialized, sources, store, settings.packing,
            guide_ids=guide_ids, allowed_workbook_ids=frozenset(), cfg=_doc_config(answering),
        )
        if answering.sql_doc_passages else None
    )
    standalone_doc_ids = (
        frozenset(p.source_id for p in standalone_doc_search.passages) if standalone_doc_search else frozenset()
    )
    turns: list[tuple[str, str]] = []
    seen_queries: dict[str, str] = {}
    sql_result_numbers: list[tuple[float, int, bool]] = []
    # The rows of the last SQL result with data (package B, 25.11.2026).
    sql_rows = 0
    # The rows each successful result returned count as numbers from SQL, for the answer check only (review 1).
    sql_row_counts: list[tuple[float, int, bool]] = []
    question_numbers = [(v, d, pct) for _, v, d, pct in extract_numbers_from_text(q_text, strip_part_labels=True)]
    dup_ok_count = 0
    dup_empty_count = 0
    dup_err_count = 0
    doc_reject_count = 0
    last_status = "start"
    force_answer_now = False
    ctx_dec = inspect_context_crs(question.context)
    run.crs_marks.extend(filter(None, (ctx_dec.rejected_mark,)))
    ctx_crs = ctx_dec.crs

    with SqlSession(
        tabular,
        max_rows=answering.sql_max_rows,
        timeout_ms=answering.sql_timeout_ms,
        max_attach_sources=answering.sql_max_attach_sources,
        progress_steps=answering.sql_progress_steps,
        max_row_cites=answering.sql_max_row_cites,
        max_statements=answering.sql_max_statements,
        max_sql_length=answering.sql_max_sql_length,
        max_value_bytes=answering.sql_max_value_bytes,
        max_result_bytes=answering.sql_max_result_bytes,
        expr_depth_limit=answering.sql_expr_depth_limit,
        empty_hint_max_tables=answering.sql_empty_hint_max_tables,
        empty_hint_max_cols=answering.sql_empty_hint_max_cols,
        empty_hint_max_vals=answering.sql_empty_hint_max_vals,
        empty_hint_max_chars=answering.sql_empty_hint_max_chars,
        link_max_cands=answering.sql_link_max_cands,
        link_max_tables=answering.sql_link_max_tables,
        link_max_cols=answering.sql_link_max_cols,
        link_max_val_chars=answering.sql_link_max_val_chars,
        link_max_vm_steps=answering.sql_link_max_vm_steps,
        execute_max_vm_steps=answering.sql_execute_max_vm_steps,
        join_min_shared=answering.sql_join_min_shared,
        join_min_overlap=answering.sql_join_min_overlap,
        value_linking=answering.sql_value_linking,
        distinct_sample_rows=answering.sql_distinct_sample_rows,
        error_max_cols=answering.sql_error_max_cols,
        gtfs_max_span_days=answering.sql_gtfs_max_span_days,
        link_probe_max_rows=answering.sql_index_large_rows,
        key_exact_names=answering.sql_key_exact_names,
        key_suffixes=answering.sql_key_suffixes,
        key_prefixes=answering.sql_key_prefixes,
        gtfs_trips_view=answering.sql_gtfs_trips,
        gtfs_indexes=answering.sql_gtfs_indexes,
        long_tables=answering.sql_long_tables,
        long_table_views=answering.sql_long_table_views,
        long_view_max_rows=answering.sql_long_view_max_rows,
        long_max_keys=answering.sql_long_max_keys,
        long_max_wide_cols=answering.sql_long_max_wide_cols,
        long_max_eav_cols=answering.sql_long_max_eav_cols,
        long_max_ent_cands=answering.sql_long_max_ent_cands,
        long_year_min_ratio=answering.sql_long_year_min_ratio,
        long_year_min_distinct=answering.sql_long_year_min_distinct,
        long_eav_min_ratio=answering.sql_long_eav_min_ratio,
        long_eav_min_distinct=answering.sql_long_eav_min_distinct,
        long_eav_min_avg_keys=answering.sql_long_eav_min_avg_keys,
        long_eav_min_grid_fill=answering.sql_long_eav_min_grid_fill,
        long_eav_min_repeat_share=answering.sql_long_eav_min_repeat_share,
        spatial_functions=answering.sql_spatial_functions,
        spatial_max_seg_ops=answering.sql_spatial_max_seg_ops,
        spatial_cache_max_vertices=answering.sql_spatial_cache_max_vertices,
        spatial_geodesic_fine_pairs=answering.sql_spatial_geodesic_fine_pairs,
        spatial_bare_proj_min_coord=answering.sql_spatial_bare_proj_min_coord,
        schema_max_tokens=answering.sql_schema_max_tokens,
        schema_full_budget_share=answering.sql_schema_full_budget_share,
        packing=settings.packing,
        default_crs=ctx_crs[0] if ctx_crs is not None else None,
        crs_marks=run.crs_marks,
    ) as session:
        run.sql_tables = len(session.tables)
        ctx_conventions = (
            extract_context_conventions(question.context) if answering.sql_multipart else ContextConventions()
        )
        early_doc_conventions = (
            extract_document_conventions(standalone_doc_search.passages)[0]
            if (standalone_doc_search is not None and standalone_doc_search.passages) else ContextConventions()
        )
        early_conventions = merge_conventions(ctx_conventions, early_doc_conventions)
        parts = (
            decompose_question(
                question.question, question.context, max_parts=answering.sql_multipart_max_parts,
            )
            if answering.sql_multipart else ()
        )
        is_multipart = len(parts) >= 2
        q_link = f"{q_text}\n{early_conventions.edition_or_sheet}" if early_conventions.edition_or_sheet else q_text
        named_id, source_boost, compact_ids = (
            _source_signals(question, packed, sources, guide_ids, failed_ids, answering.sql_source_rank_boost,
                            materialized, answering.sql_gtfs_feed_by_date)
            if answering.sql_source_ranking else (None, None, frozenset())
        )
        sources_text = render_sources(
            packed.aliases, materialized, session, guide_ids=guide_ids, failed_ids=failed_ids, named_id=named_id,
        ) or EMPTY
        schema = render_schema(
            session, q_link, settings.packing,
            max_tokens=answering.sql_schema_max_tokens,
            sample_rows=answering.sql_sample_rows,
            distinct_max_rows=answering.sql_distinct_max_rows,
            distinct_sample_rows=answering.sql_distinct_sample_rows,
            distinct_max_values=answering.sql_distinct_max_values,
            distinct_max_cols=answering.sql_distinct_max_cols,
            distinct_max_val_chars=answering.sql_distinct_max_val_chars,
            cell_max_chars=answering.sql_cell_max_chars,
            sample_max_cols=answering.sql_sample_max_cols,
            compact_max_cols=answering.sql_compact_max_cols,
            compact_title_chars=answering.sql_compact_title_chars,
            wide_table_cols=answering.sql_wide_table_cols,
            schema_max_full_tables=answering.sql_schema_max_full_tables,
            schema_max_full_cols=answering.sql_schema_max_full_cols,
            schema_max_tables_per_source=answering.sql_schema_max_tables_per_source,
            wide_keep_head_cols=answering.sql_wide_keep_head_cols,
            wide_keep_tail_cols=answering.sql_wide_keep_tail_cols,
            wide_keep_text_cols=answering.sql_wide_keep_text_cols,
            rank_idf_smooth=answering.sql_rank_idf_smooth,
            rank_head_weight=answering.sql_rank_head_weight,
            rank_extra_weight=answering.sql_rank_extra_weight,
            rank_meta_penalty=answering.sql_rank_meta_penalty,
            schema_full_budget_share=answering.sql_schema_full_budget_share,
            companion_texts=companion_texts,
            retrieval_hits=result.hits,
            linking_cfg=linking_cfg,
            source_boost=source_boost,
            compact_source_ids=compact_ids,
            gtfs_views_first=answering.sql_gtfs_trips,
        )
        run.sql_tables_shown = schema.shown
        run.sql_schema_tokens = schema.tokens
        run.sql_schema_cut = schema.cut
        run.hashes["schema"] = _hash(schema.text)
        if answering.sql_understand and answering.understand_mode != "off":
            active_sources = [
                sources[a.source_id]
                for a in packed.aliases if a.problem is None and a.source_id not in guide_ids
            ]
            block = _understand(
                question, session, schema.top_source_ids, asking, budget, settings, run, sources=active_sources,
                rank=RankInputs(linking_cfg, companion_texts, result.hits, source_boost),
            )
            # One line of the answer type (decision of 29.11.2026): the Expected answer line of package B2 always
            # stays, and the block drops its last line, the Answer type, when B2 has a line.
            head, _, last = block.rpartition("\n")
            if expected and expected.line and last.startswith("Answer type: "):
                block = head
            q_prompt = f"{q_prompt}\n{block}" if block else q_prompt

        if answering.sql_doc_passages:
            has_relevant_wb = any(
                a.source_id in schema.top_source_ids
                and (
                    (materialized.get(a.source_id) is not None and materialized[a.source_id].reader in ("xlsx", "ods"))
                    or a.reader in ("xlsx", "ods")
                )
                for a in packed.aliases
            )
            doc_search = (
                search_document_passages(
                    q_text, packed.aliases, materialized, sources, store, settings.packing,
                    guide_ids=guide_ids, allowed_workbook_ids=schema.top_source_ids, cfg=_doc_config(answering),
                )
                if has_relevant_wb else standalone_doc_search
            )
            doc_passages = doc_search.passages if doc_search is not None else ()
            has_doc_passages = bool(doc_passages)
            has_standalone_doc_passages = any(p.source_id in standalone_doc_ids for p in doc_passages)
            if has_doc_passages:
                doc_conventions, doc_conv_labels = extract_document_conventions(doc_passages)
                doc_by_label = {p.label: p for p in doc_passages}
                doc_conv_prov = tuple(
                    ProvenanceItem(
                        doc_by_label[lbl].source_id,
                        *narrow_passage_locator(doc_by_label[lbl], claim=doc_conventions.format_summary()),
                    )
                    for lbl in doc_conv_labels if lbl in doc_by_label
                )
                applied_doc_convention = bool(doc_conventions.edition_or_sheet and not ctx_conventions.edition_or_sheet)
            else:
                doc_conventions = ContextConventions()
                doc_conv_prov = ()
                applied_doc_convention = False
            guides_text = packed.guides_text or EMPTY
            # Keep 008b companion excerpts when an oversized standalone doc hit too_large and produced 0 passages.
            if (
                not has_doc_passages
                and standalone_doc_search is not None
                and any(prob.kind == "too_large" for prob in standalone_doc_search.problems)
                and companion_excerpts_008
            ):
                guide_parts = [p for p in (
                    packed.guides_text,
                    f"Companion document excerpts (non-SQL context):\n{companion_excerpts_008}",
                ) if p]
                guides_text = "\n\n".join(guide_parts)
        else:
            doc_passages = ()
            has_doc_passages = False
            has_standalone_doc_passages = False
            doc_conventions = ContextConventions()
            doc_conv_prov = ()
            applied_doc_convention = False
            guide_parts = [p for p in (
                packed.guides_text,
                f"Companion document excerpts (non-SQL context):\n{companion_excerpts_008}"
                if companion_excerpts_008 else "",
            ) if p]
            guides_text = "\n\n".join(guide_parts) if guide_parts else EMPTY

        # Place data-shape notes (when enabled) and document passages AFTER the SQL schema within remaining num_ctx.
        gen_cap = answering.sql_think_max_tokens if answering.sql_think else answering.sql_max_tokens
        base_prompt_tok = (
            estimate_tokens(asking.system, settings.packing)
            + estimate_tokens(q_text, settings.packing)
            + estimate_tokens(sources_text, settings.packing)
            + estimate_tokens(guides_text, settings.packing)
            + schema.tokens
            + answering.sql_history_max_tokens
        )
        room_for_docs = settings.model.num_ctx - gen_cap - settings.model.context_margin_tokens - base_prompt_tok
        try:
            schema_base, room_for_docs, run.shape_notes_tokens = _attach_shape_notes(
                session, q_link, schema, answering, settings.packing, room_for_docs,
            )
        except Exception as exc:  # noqa: BLE001 - the notes are optional: the agent goes on without them
            # Re-review 2 of ctdd/d4-3 (29.11.2026): D3 raising never fails the run; the schema goes on without notes.
            run.shape_notes_error = {"exception": type(exc).__name__, "message": str(exc)[:_ERROR_MESSAGE_CHARS]}
            schema_base, run.shape_notes_tokens = schema.text, 0
        if answering.sql_audit_notes:
            try:
                schema_base, room_for_docs, run.audit_notes_tokens = _attach_audit_notes(
                    session, q_link, schema, schema_base, answering, settings.packing, room_for_docs, run,
                )
            except Exception as exc:  # noqa: BLE001 - the notes are optional: the agent goes on without them
                run.audit_notes_error = {"exception": type(exc).__name__, "message": str(exc)[:_ERROR_MESSAGE_CHARS]}
                run.audit_notes_tokens = 0
        if has_doc_passages:
            doc_budget_cap = answering.sql_doc_max_tokens
            if not has_standalone_doc_passages:
                doc_budget_cap = min(doc_budget_cap, answering.sql_companion_max_tokens)
            eff_doc_tokens = min(doc_budget_cap, max(0, room_for_docs))
            doc_passages_text = format_document_passages(doc_passages, settings.packing, max_tokens=eff_doc_tokens)
            if not doc_passages_text:
                has_doc_passages = False
                has_standalone_doc_passages = False
            schema_for_prompt = (
                f"{schema_base}\n\n"
                f"Companion document excerpts / Document passages (cite via doc_citations D1..Dk):\n{doc_passages_text}"
                if doc_passages_text else schema_base
            )
        else:
            schema_for_prompt = schema_base
        conventions = merge_conventions(ctx_conventions, doc_conventions)
        run.answer_check = answering.answer_check
        run.auto_repair = answering.sql_auto_repair
        run.empty_diagnose = answering.sql_empty_diagnose
        run.share_fix = answering.sql_share_denominator_fix
        # The answer check reads the Context's conventions even when the multi-part conventions are off.
        check_conventions = (merge_conventions(extract_context_conventions(question.context), conventions)
                             if answering.answer_check else conventions)

        col_units = session.column_units()
        part_budgets: tuple[PartBudget, ...] = ()
        max_steps = answering.sql_max_steps
        if is_multipart:
            avail_calls = max(0, budget.max_calls - budget.calls - answering.fallback_reserve_calls)
            avail_tokens = max(0, budget.remaining_tokens - answering.fallback_reserve_tokens)
            part_budgets = allocate_part_budgets(
                avail_calls, avail_tokens, len(parts),
                min_calls_per_part=answering.sql_multipart_min_calls_per_part,
                max_calls_per_part=answering.sql_multipart_max_calls_per_part,
                synthesis_calls=answering.sql_multipart_synthesis_calls,
            )
            max_steps = max(max_steps, sum(b.calls for b in part_budgets))

        recorded_parts: dict[int, PartAnswer] = {}
        last_part_batch = 0

        def _finalize_multipart(
            extra_parts: tuple[PartAnswer, ...] = (), *, exhausted: bool = False,
        ) -> Outcome | None:
            merged = dict(recorded_parts)
            recent_ev = session.recent_provenance(last_part_batch)
            for pa in extra_parts:
                ev_p = pa.provenance or (recent_ev if pa.status == "answered" else ())
                merged[pa.part_index] = PartAnswer(pa.part_index, pa.status, pa.text, pa.reason, ev_p)
            bmap = {b.part_index: b.calls for b in part_budgets}
            for p in parts:
                if p.index not in merged:
                    why = (
                        "budget exhausted"
                        if (exhausted or bmap.get(p.index, 0) == 0) else "not answered in available data"
                    )
                    merged[p.index] = PartAnswer(p.index, "unanswerable", "", why)
            full_text, prov_items = compose_multipart_answer(
                parts, list(merged.values()),
                question=question.question, fallback_provenance=session.provenance(),
            )
            cleaned_mp = clean_answer(full_text, answering.max_answer_chars)
            if cleaned_mp is None:  # pragma: no cover
                run.stops.append("empty_answer")
                return None
            all_prov = _merge_provenance(prov_items, doc_conv_prov if applied_doc_convention else ())
            ev_lines = session.format_evidence(
                all_prov, sources,
                max_citations=answering.max_citations, max_claim_chars=answering.max_claim_chars,
            )
            return Outcome(cleaned_mp, ev_lines, OK, {})

        def _reject(problems: tuple[str, ...]) -> str:
            """The verdict of the answer check; on a repair the turn with its reasons is added."""
            nonlocal repair_detail, last_status, max_steps
            verdict = _check_verdict(problems, run, budget, settings)
            if verdict == _REPAIR:
                repair_detail = problem_reasons(problems, check_conventions, question.question, question.context,
                                                sql_rows=sql_rows)
                turns.append(("(rejected answer)", f"ERROR ({ANSWER_CHECK}): {repair_detail}"))
                last_status = ANSWER_CHECK
                # The repair takes a turn of its own, never one of the SQL turns or the answer-only turn.
                max_steps += 1
            elif verdict == _STOP:
                run.stops.append(ANSWER_CHECK)
            return verdict

        # Reserve one extra final answer-only step if step N succeeded with verified provenance.
        if answering.sql_plan_execute:
            d4_done, d4_seed = _try_run_d4_plan(
                question, q_link, q_prompt, sources_text, guides_text, schema, schema_for_prompt,
                session, sources, asking, budget, settings, run,
                has_standalone_doc_passages=has_standalone_doc_passages,
                conventions=conventions,
                doc_conventions=doc_conventions,
                check_conventions=check_conventions,
                col_units=col_units,
                question_numbers=question_numbers,
                expected_kind=expected.kind if expected else "",
                ctx_crs_label=ctx_crs_label,
                doc_conv_prov=doc_conv_prov,
                applied_doc_convention=applied_doc_convention,
                share_words=share_words,
            )
            if d4_done is not None:
                return d4_done
            if d4_seed is not None:
                seeded_d4_out, s_sql, s_ren, s_nums, s_rows, s_doc_conv = d4_seed
                run.sql_calls += 1
                run.sql_ok += 1
                run.queries.append(s_sql)
                turns.append((s_sql, s_ren))
                seen_queries[_norm_sql(s_sql)] = "ok"
                sql_result_numbers.extend(s_nums)
                sql_rows = s_rows
                sql_row_counts.append((float(s_rows), 0, False))
                applied_doc_convention = applied_doc_convention or s_doc_conv
                last_status = "ok"
                run.d4_seeded_outcome = seeded_d4_out
                run.d4_seeded_sql_calls = run.sql_calls

        repair_detail = ""
        step = 0
        while step <= max_steps:
            step += 1
            answer_only = (step > max_steps) or force_answer_now
            has_prov = bool(session.provenance())
            if answer_only and not has_prov:
                run.stops.append("max_steps")
                return None
            use_think = answering.sql_think and (step == 1 or not answering.sql_think_first_turn_only)
            think_sampling = use_think and step == 1
            token_limit = answering.sql_think_max_tokens if use_think else answering.sql_max_tokens
            can_answer_from_docs = has_standalone_doc_passages and doc_reject_count < 2
            allow_answer = has_prov or can_answer_from_docs
            checked = last_status == ANSWER_CHECK
            next_step = _next_step_hint(
                "ok" if checked else last_status, answer_only=answer_only, ctx_crs_label=ctx_crs_label,
                repair_detail=repair_detail, has_doc_passages=has_doc_passages,
                can_answer_from_docs=can_answer_from_docs,
            )
            if checked:
                next_step = f"{asking.prompts.fill(ANSWER_CHECK, reasons=repair_detail)} {next_step}"
            plan_note = _format_plan_guidance(
                parts, part_budgets, conventions, recorded_parts,
                allow_answer=allow_answer or answer_only, step=step,
            )
            if plan_note:
                next_step = f"{next_step} {plan_note}"
            prompt = _fill_sql_turn_prompt(
                asking,
                settings,
                q_prompt=q_prompt,
                sources_text=sources_text,
                guides_text=guides_text,
                schema_for_prompt=schema_for_prompt,
                turns=turns,
                next_step=next_step,
                token_limit=token_limit,
            )

            schema_json = sql_action_schema(
                allow_documents=allow_docs, allow_answer=allow_answer,
                answer_only=answer_only, multipart=is_multipart, has_doc_passages=has_doc_passages,
            )
            action = asking.ask(
                prompt, schema_json,
                read=lambda raw, ad=allow_docs, aa=allow_answer, ao=answer_only, mp=is_multipart, hd=has_doc_passages: (
                    read_sql_action(
                        raw, allow_documents=ad, allow_answer=aa, answer_only=ao, multipart=mp, has_doc_passages=hd,
                    )
                ),
                cap=_room(budget, settings, token_limit),
                think=use_think,
                stage="sql",
                fallback_cap=_room(budget, settings, answering.sql_max_tokens),
                force_close=use_think and answering.sql_think_force_close,
                close_cap=_room(budget, settings, answering.sql_max_tokens),
                temperature=(answering.sql_think_temperature
                             if think_sampling and answering.sql_think_temperature > 0.0 else None),
                top_p=(answering.sql_think_top_p
                       if think_sampling and answering.sql_think_top_p > 0.0 else None),
                top_k=(answering.sql_think_top_k
                       if think_sampling and answering.sql_think_top_k > 0.0 else None),
            )
            if action is None:
                if is_multipart and recorded_parts:
                    return _finalize_multipart(exhausted=True)
                run.stops.append(NO_ROOM if asking.failures[-1:] == [NO_ROOM] else "no_action")
                return None

            if action.action == "use_documents":
                run.stops.append("use_documents")
                return None

            if action.action == "part_answer":
                pa = action.parts[0]
                sql_ev_p = session.recent_provenance(last_part_batch) if pa.status == "answered" else ()
                doc_ev_p: tuple[ProvenanceItem, ...] = ()
                if pa.status == "answered" and (action.doc_citations or (not sql_ev_p and not has_prov)):
                    ver = verify_document_answer(
                        pa.text, action.doc_citations, doc_passages,
                        sql_allowed_numbers=sql_result_numbers,
                        question_allowed_numbers=question_numbers,
                    )
                    if not ver.verified:
                        if has_prov and ver.unknown_labels and not ver.unverified_numbers:
                            doc_ev_p = ()
                        else:
                            doc_reject_count += 1
                            repair_detail = _doc_verify_detail(ver.unverified_numbers, ver.unknown_labels)
                            turns.append((f"(rejected part {pa.part_index} doc claim)", f"ERROR ({repair_detail})"))
                            last_status = "unverified_doc_number"
                            continue
                    else:
                        doc_ev_p = ver.provenance
                ev_p = _merge_provenance(sql_ev_p, doc_ev_p)
                recorded_parts[pa.part_index] = PartAnswer(pa.part_index, pa.status, pa.text, pa.reason, ev_p)
                last_part_batch = session.batch_count()
                turns.append((f"(recorded part {pa.part_index}: {pa.status})", pa.text or pa.reason))
                funded_ids = {b.part_index for b in part_budgets if b.calls > 0}
                if funded_ids and funded_ids <= set(recorded_parts):
                    return _finalize_multipart()
                last_status = "ok"
                continue

            if action.action == "answer":
                if is_multipart and (action.parts or recorded_parts):
                    extra_raw = action.parts
                    if not extra_raw and action.text:
                        missing = [p for p in parts if p.index not in recorded_parts]
                        if len(missing) == 1:
                            extra_raw = (PartAnswer(missing[0].index, "answered", action.text),)
                    verified_extra: list[PartAnswer] = []
                    rejected_mp = ""
                    for pa in extra_raw:
                        cites = action.part_doc_citations.get(pa.part_index, action.doc_citations)
                        if pa.status == "answered" and cites:
                            ver = verify_document_answer(
                                pa.text, cites, doc_passages,
                                sql_allowed_numbers=sql_result_numbers,
                                question_allowed_numbers=question_numbers,
                            )
                            if not ver.verified:
                                if has_prov and ver.unknown_labels and not ver.unverified_numbers:
                                    verified_extra.append(pa)
                                    continue
                                rejected_mp = _doc_verify_detail(ver.unverified_numbers, ver.unknown_labels)
                                if answer_only:
                                    verified_extra.append(
                                        PartAnswer(pa.part_index, "unanswerable", "",
                                                   "value could not be verified in the cited document")
                                    )
                                    continue
                                break
                            verified_extra.append(
                                PartAnswer(pa.part_index, pa.status, pa.text, pa.reason, ver.provenance)
                            )
                        else:
                            verified_extra.append(pa)
                    if rejected_mp and not answer_only:
                        doc_reject_count += 1
                        repair_detail = rejected_mp
                        turns.append(("(rejected multipart doc claim)", f"ERROR ({repair_detail})"))
                        last_status = "unverified_doc_number"
                        continue
                    if answering.answer_check:
                        # A part is checked only for an empty answer and SQL text (package A, 25.11.2026).
                        part_problems = tuple(dict.fromkeys(
                            code for pa in verified_extra if pa.status == "answered"
                            for code in answer_problems(question.question, question.context, pa.text,
                                                        check_conventions, question_numbers, soft=False)
                            if code in (EMPTY_ANSWER, SQL_TEXT)))
                        verdict = _reject(part_problems)
                        if verdict == _REPAIR:
                            continue
                        if verdict == _STOP:
                            return None
                    return _finalize_multipart(tuple(verified_extra))

                doc_ev: tuple[ProvenanceItem, ...] = ()
                if action.doc_citations or (not has_prov and has_doc_passages):
                    ver = verify_document_answer(
                        action.text, action.doc_citations, doc_passages,
                        sql_allowed_numbers=sql_result_numbers,
                        question_allowed_numbers=question_numbers,
                    )
                    if not ver.verified:
                        if has_prov and ver.unknown_labels and not ver.unverified_numbers:
                            doc_ev = ()
                        else:
                            doc_reject_count += 1
                            repair_detail = _doc_verify_detail(ver.unverified_numbers, ver.unknown_labels)
                            if answer_only:
                                run.stops.append("unverified_doc_number")
                                return None
                            turns.append(("(rejected doc answer)", f"ERROR ({repair_detail})"))
                            last_status = "unverified_doc_number"
                            continue
                    else:
                        doc_ev = ver.provenance
                cleaned = clean_answer(action.text, answering.max_answer_chars)

                def _outcome(text: str) -> Outcome:
                    all_ev = _merge_provenance(
                        doc_ev,
                        tuple(reversed(session.provenance())),
                        doc_conv_prov if applied_doc_convention else (),
                    )
                    evidence = session.format_evidence(
                        all_ev, sources,
                        max_citations=answering.max_citations, max_claim_chars=answering.max_claim_chars,
                    )
                    return Outcome(text, evidence, OK, {})

                if answering.answer_check:
                    found = answer_problems(question.question, question.context, cleaned or "",
                                            check_conventions, question_numbers, answering.answer_check_soft,
                                            expected.kind if expected else "", answering.answer_check_question_types,
                                            share_words=share_words)
                    if (answering.answer_check_soft and answering.answer_check_number_from_sql and not doc_ev
                            and number_not_from_sql(cleaned or "", question_numbers,
                                                    [*sql_result_numbers, *sql_row_counts], sql_rows)):
                        found = (*found, NUMBER_NOT_FROM_SQL)
                    # An answer backed by verified document citations is neither computed text nor a give-up.
                    if (answering.answer_check_soft and answering.answer_check_gave_up_with_rows and not doc_ev
                            and gave_up_with_rows(cleaned or "", answering.answer_check_give_up_phrases,
                                                  question_numbers, sql_rows,
                                                  yes_no=is_yes_no(question.question))):
                        found = (*found, GAVE_UP_WITH_ROWS)
                    if run.kept is not None and worse_after_soft_repair(found, cleaned or "", run.kept_codes):
                        return run.kept
                    verdict = _reject(found)
                    if verdict == _REPAIR:
                        if is_soft_only(found):
                            run.kept, run.kept_codes = _outcome(cleaned or ""), found
                        continue
                    if verdict == _STOP:
                        return None
                if cleaned is None:
                    run.stops.append("empty_answer")
                    return None
                return _outcome(cleaned)

            # action == "sql": guard against 2B duplicate-query loops before executing.
            norm = _norm_sql(action.query)
            prev = seen_queries.get(norm)
            if prev == "error":
                dup_err_count += 1
                if dup_err_count >= 2:
                    run.stops.append("repeat_error")
                    return None
                repair_detail = _build_error_repair_hint(
                    action.query, session, max_cols=answering.sql_error_max_cols,
                )
                turns.append((
                    "(blocked duplicate failing query)",
                    f"ERROR (duplicate_error): Valid table(columns): {repair_detail}",
                ))
                last_status = "dup_error"
                continue
            if prev == "empty":
                dup_empty_count += 1
                if dup_empty_count >= 2:
                    run.stops.append("repeat_empty")
                    return None
                q_toks = set(_IDENT_RE.findall(action.query.lower()))
                m_tbls = [t.sql_name for t in session.tables if t.sql_name.lower() in q_toks]
                repair_detail = f"`SELECT * FROM {m_tbls[0]} LIMIT 5`" if m_tbls else ""
                turns.append((
                    "(blocked duplicate 0-row query)",
                    "ERROR (duplicate_query): Already returned 0 rows; inspect stored values without WHERE or "
                    "relax filter.",
                ))
                last_status = "dup_empty"
                continue
            if prev == "ok":
                dup_ok_count += 1
                if dup_ok_count >= 2:
                    force_answer_now = True
                else:
                    turns.append((
                        "(blocked duplicate query)",
                        "NOTE (duplicate_query): Already executed above; write a DIFFERENT query or answer now.",
                    ))
                last_status = "dup_ok"
                continue

            run.sql_calls += 1
            doc_reject_count = 0
            run.queries.append(action.query)
            res, ran_query, repair_note = _auto_repair(action.query, session.execute(action.query), session,
                                                       answering, run)
            if not repair_note:
                res, ran_query, repair_note = _empty_diagnose(ran_query, res, session, answering, run)
            disp_res, conv_note = (
                apply_conventions_to_sql_result(res, conventions, col_units=col_units)
                if (res.ok and conventions.has_any()) else (res, "")
            )
            if conv_note and doc_conventions.has_any():
                applied_doc_convention = True
            rendered_res = format_sql_result(
                disp_res,
                cell_max_chars=answering.sql_result_cell_max_chars,
                manifest_cell_max_chars=answering.sql_manifest_cell_max_chars,
            )
            if conv_note:
                rendered_res = f"{rendered_res}\n({conv_note})"
            if repair_note:
                rendered_res = f"{repair_note}\n{rendered_res}"
            if answering.share_hundred_hint and res.ok and _full_share(question.question, res, ran_query,
                                                                       answering.share_hundred_column_words):
                rendered_res = f"{rendered_res}\n{SHARE_HUNDRED_NOTE}"
            share_cols = (_share_columns(question.question, res, ran_query, answering.share_hundred_column_words,
                                         zero=True) if answering.sql_share_denominator_fix and res.ok else [])
            if share_cols:
                fact = _share_fix(session, ran_query, res, share_cols, answering.answer_default_decimals)
                if fact is not None:
                    rendered_res = f"{rendered_res}\n{fact[0]}"
                    run.share_fixes += 1
                    sql_result_numbers.extend(fact[1])
            turns.append((ran_query, rendered_res))
            if res.ok:
                run.sql_ok += 1
                sql_result_numbers.extend(_collect_sql_numbers(res))
                if disp_res is not res:
                    sql_result_numbers.extend(_collect_sql_numbers(disp_res))
                has_data = bool(res.rows) and any(v is not None for row in res.rows for v in row)
                sql_rows = len(res.rows) if has_data else sql_rows
                sql_row_counts.append((float(len(res.rows)), 0, False))
                seen_queries[norm] = seen_queries[_norm_sql(ran_query)] = "ok" if has_data else "empty"
                last_status = "ok" if has_data else "empty"
                repair_detail = res.empty_hint if not has_data else ""
                dup_ok_count = 0
                dup_empty_count = 0
                dup_err_count = 0
            else:
                run.sql_errors += 1
                run.sql_error_codes.append(res.error_code or "error")
                seen_queries[norm] = "error"
                last_status = "error"
                repair_detail = _build_error_repair_hint(
                    action.query, session, max_cols=answering.sql_error_max_cols,
                )
        return None  # pragma: no cover


def trace_bindings(reading: Understanding, bindings: Sequence[Binding],
                   chosen: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Every binding of the D1 reading, clean ones included, for the trace of a dev run (to score phases 5 and 6, the
    owner's decision of 29.11.2026). Per part, from 1, a "measure" and an "entity" item: {"role", "part", "words" (the
    reading's text), "table", "column" (what D4 resolved, None when it did not run or resolve it), "status" ("bound",
    "not_chosen" when D4 compiled the part without that column, "not_compiled" otherwise)}. Then one "filter" item per
    condition: {"role", "part", "filter", "words" (the column phrase), "value" (the reading's value), "period"
    ([start, end] or None), "comparator", "polarity", "table", "column" (the one bound column, or the column of the one
    bound value, else None), "bound_value" (the one bound value, else None), "column_status", "value_status",
    "readings" [{"table", "column", "flag", "flag_true"}], "values" and "other_polarity" [{"table", "column",
    "value"}]}."""
    by_part = {item.get("part"): item for item in chosen}
    by_filter = {(item.part, item.filter): item for item in bindings}
    found: list[dict[str, object]] = []
    for p_idx, part in enumerate(reading.parts, start=1):
        frame = by_part.get(p_idx)
        for role, words in (("measure", part.measure), ("entity", part.entity)):
            column = frame.get(f"{role}_column") if frame is not None else None
            status = "bound" if column else "not_chosen" if frame is not None else "not_compiled"
            found.append({"role": role, "part": p_idx, "words": words,
                          "table": frame.get("table") if frame is not None else None, "column": column,
                          "status": status})
        for f_idx, flt in enumerate(part.filters, start=1):
            found.append({"role": "filter", "part": p_idx, "filter": f_idx, "words": flt.column, "value": flt.value,
                          "period": [flt.period.start, flt.period.end] if flt.period is not None else None,
                          "comparator": flt.comparator, "polarity": flt.polarity,
                          **_bound(by_filter.get((p_idx, f_idx)))})
    return found


def _bound(binding: Binding | None) -> dict[str, object]:
    """The table, column and value a filter's binding settled on, its status codes and everything it was offered."""
    if binding is None:
        return {"table": None, "column": None, "bound_value": None, "column_status": "missing", "value_status": "",
                "readings": [], "values": [], "other_polarity": []}
    one_value = binding.value_status == BOUND and len(binding.values) == 1
    place = (binding.readings[0] if binding.column_status == BOUND
             else binding.values[0] if one_value else None)
    return {"table": place.table if place is not None else None, "column": place.column if place is not None else None,
            "bound_value": binding.values[0].value if one_value else None,
            "column_status": binding.column_status, "value_status": binding.value_status,
            "readings": [{"table": r.table, "column": r.column, "flag": r.flag, "flag_true": r.flag_true}
                         for r in binding.readings],
            "values": [{"table": v.table, "column": v.column, "value": v.value} for v in binding.values],
            "other_polarity": [{"table": v.table, "column": v.column, "value": v.value}
                               for v in binding.other_polarity]}


def answer_with_sql_agent(question: Question, packed: Packed, result: RetrievalResult, *, store: IndexStore,
                          sql_store: SqlStore, sources: Mapping[str, Source], server: ModelServer,
                          budget: QuestionBudget, settings: RunSettings, prompts: Prompts,
                          log: RunLog | None = None, trace: Trace | None = None,
                          sleep: Callable[[float], None] = time.sleep) -> Outcome:
    """Answers one question with the SQL v2 agent when tabular sources exist, else routes directly to pack."""
    run = _SqlRun(
        hashes={"pack": _hash("\0".join((packed.sources_text, packed.guides_text, packed.evidence_text)))},
        shape_notes_enabled=settings.answering.sql_shape_notes,
        audit_notes_enabled=settings.answering.sql_audit_notes,
        d4_enabled=settings.answering.sql_plan_execute,
    )
    calls, tokens = budget.calls, budget.tokens
    asking: Asking | None = None
    outcome: Outcome | None = None

    tabular, materialized, guide_ids, failed_ids, ctx_crs_label = _materialize_sources(
        question, packed, result, sources, sql_store, run,
    )
    pure_doc_passages: tuple[DocumentPassage, ...] = ()
    eff_packed = packed
    if not tabular:
        run.stops.append("no_tables")
        if settings.answering.sql_doc_passages:
            doc_search = search_document_passages(
                question_text(question), packed.aliases, materialized, sources, store, settings.packing,
                guide_ids=guide_ids, cfg=_doc_config(settings.answering),
            )
            pure_doc_passages = doc_search.passages
            eff_packed = _enrich_packed_for_pure_docs(packed, pure_doc_passages, settings.packing)
    else:
        run.route = ROUTE_SQL
        asking = Asking(server, budget, settings, prompts, log, sleep, system="sql_system")
        try:
            outcome = _run_sql_loop(
                question, packed, result, store, sources, tabular, materialized, guide_ids, failed_ids,
                asking, budget, settings, run, ctx_crs_label=ctx_crs_label,
            )
        except (BudgetExceeded, ContextOverflow, ServerRequestError) as error:
            run.stops.append(next(code for kind, code in _STOPS if isinstance(error, kind)))
        except ServerUnavailable:
            raise
        except _LOOP_ERRORS:
            run.stops.append("sql_crash")
        if outcome is None and run.kept is not None:
            outcome = run.kept
        if run.d4_seeded_outcome is not None:
            if outcome is not None and run.sql_calls == run.d4_seeded_sql_calls:
                run.d4_outcome = run.d4_seeded_outcome
            elif run.sql_calls > run.d4_seeded_sql_calls:
                run.d4_outcome = D4Outcome(
                    used_d4=False,
                    answer_type=run.d4_seeded_outcome.answer_type,
                    fallback_reason="seeded_loop_extra_sql",
                    plan=run.d4_seeded_outcome.plan,
                )
            else:
                run.d4_outcome = D4Outcome(
                    used_d4=False,
                    answer_type=run.d4_seeded_outcome.answer_type,
                    fallback_reason="seeded_loop_fallback",
                    plan=run.d4_seeded_outcome.plan,
                )
        if trace is not None:
            record: dict[str, object] = {
                "id": question.id, "route": run.route, "queries": run.queries,
                "sql_errors": run.sql_error_codes, "stops": run.stops,
            }
            # The reading of D1 and what D4 did with it, to find why D4 went back (the .19 smoke run, 29.11.2026).
            if run.understanding is not None:
                record["understanding"] = reading_record(run.understanding)
                # A part's type only when the program's parts gave it (review 1 of phases 2-3).
                for part in record["understanding"]["parts"]:
                    if not part.get("answer_type"):
                        part.pop("answer_type", None)
                record["understand_marks"] = list(run.understand_marks)
                record["bindings"] = trace_bindings(run.understanding, run.understand_bindings, run.d4_chosen)
                if run.periods is not None:
                    record["periods"] = trace_periods(run.periods)
            if run.program_trace is not None:
                record["program_parts"] = run.program_trace
            # Phases 5 and 6 (29.11.2026): per part what they offered and chose, only when they ran.
            if run.choose is not None:
                record["choose_links"] = run.choose_trace
            if run.shape_notes_error is not None:
                record["shape_notes_error"] = run.shape_notes_error
            if run.audit_notes_error is not None:
                record["audit_notes_error"] = run.audit_notes_error
            if run.d4_outcome is not None:
                record["d4"] = {"used_d4": run.d4_outcome.used_d4, "fallback_reason": run.d4_outcome.fallback_reason,
                                "detail": dict(run.d4_outcome.detail), "chosen": [dict(item) for item in run.d4_chosen]}
            trace.write(record)

    agent_calls, agent_tokens = budget.calls - calls, budget.tokens - tokens
    if outcome is not None:
        counts = packed.counts
        base_counters: dict[str, object] = {
            "included": counts.included, "dropped": counts.dropped, "cut": counts.cut,
            "evidence_tokens": counts.evidence_tokens, "guide_tokens": counts.guide_tokens, "rounds": 0,
            "follow_up_tokens": 0, "problems": [], "format_failures": [], "repairs": 0, "stopped": [],
            "no_source": 0, "unknown_labels": 0, "citations": len(outcome.evidence), "fallback": 0,
        }
        return Outcome(
            outcome.answer, outcome.evidence, OK,
            base_counters | run.counters(asking, agent_calls, agent_tokens, False),
            run.hashes,
        )

    fallback = answer_question(question, eff_packed, result, store=store, server=server, budget=budget,
                               settings=settings, prompts=prompts, log=log, sleep=sleep)
    narrowed_ev = (
        _narrow_pack_evidence(fallback.answer, fallback.evidence, pure_doc_passages, sources)
        if pure_doc_passages else fallback.evidence
    )
    return Outcome(
        fallback.answer, narrowed_ev, fallback.status,
        fallback.counters | run.counters(asking, agent_calls, agent_tokens, run.route == ROUTE_SQL),
        run.hashes,
    )
