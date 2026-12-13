"""Phases 5 and 6 of the SQL route (the owner's design of 29.11.2026, behind sql_choose_links): right after the D1
reading and its correction, the program offers real candidates from the data, the model only chooses among them by
letter, and the program validates every choice.

Phase 5, one call for all parts: per part, the tables of the question ranked as sql/linking.py ranks them for the
part's words with the question after them, and the helper views next to them (a {table}_wide view after its table, a
view of a GTFS feed before the first raw table of the feed it shares a column with), cut to top_tables; each shown with
its file, title and up to table_cols columns. The options are shown in an order shuffled with the question ID as seed,
so the model cannot just take the first; the program's first stays recorded. The reply names a letter or "none" per
part. A chosen table becomes the part's table, and its file the part's source, and the part's filters are bound again
by the program in that table alone (a view keeps today's bindings).

Phase 6, one call for the parts with a table: in that table, the columns for the measure (numbers first) and for the
entity (text and key columns), ranked by the reading's words; per filter, its columns (dates first for a period, by
unit, name or ISO values; the columns holding its values for a text value; numbers for a number), each with sample
values, and for a text value the values of the data, each with its column, marked exact or close. Exact: equal over
the whole column, or the same once folded in case, accents and script; when one exists only exact ones are offered.
Close (to check): the same word stems, a subset or a prefix, then the closest by edit distance, never with other
digits, never in a view, never of the other polarity. The reply names a letter, "none" or "other:<text>" per role.

The program validates (review 1, 29.11.2026: a choice exists and agrees with the reading, and never passes a check the
program applies to the words): other:<text> is kept only when the column exists in the table (for the entity, a text
column), and for a value only when it is the reading's value, found in that column as stored or once folded. A
filter's column must share a word with the filter's column words, or be a date column for a period. An exact value
binds with its column (BOUND), a close one stays CLOSEST, so D4 goes back as today; a chosen column alone binds as
bind_understanding binds in that column, kept only when what it finds is in that column; else the filter keeps the
program's binding, and a filter the program bound cleanly in another table keeps that table. The measure and entity
columns go to the part (measure_column, entity_column); D4 checks them against the words (sql/plan_sql.py).

Review 4 (decision of 30.11.2026): the exit gate checks only what the model chose; the program's own binding of a filter
in the chosen table passes as it would without phase 6, and stays when a choice does not agree. A view's column chosen
without a value is UNKNOWN ("no such value") only when the whole view was read and holds nothing like the value, else
NOT_SAMPLED.

A reply that is no JSON, is cut at its limit or misses a part is asked again for the parts left; so is a part with no
readable field. A letter that was not offered (or any letter over an empty list) makes only its own field none, counted
as p6_bad_pick and named in the trace; a filter the part does not have is ignored. The text of a bad reply (cut) goes
to the trace. The request ends with a template of the offered parts and filters. The calls: `attempts` per phase, and
`jokers` more for the whole question. Every call is without thinking,
counts in the question's budget and is sent only when `room` gives it tokens; no room skips the phase. A part left at
none, or never answered, keeps the reading and the bindings of today.
"""

import json
import random
import re
import sqlite3
import string
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher

from genai_skopje.answering.lexicon import Lexicon
from genai_skopje.answering.loop import LENGTH, question_text
from genai_skopje.answering.output import OutputError
from genai_skopje.answering.prompts import EMPTY, Prompts
from genai_skopje.answering.understanding import Filter, Part, Understanding, _object
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import Question
from genai_skopje.model.call import ContextOverflow, budgeted_chat
from genai_skopje.model.server import ModelServer, ServerProtocolError, ServerRequestError
from genai_skopje.packing import PackingSettings, estimate_tokens
from genai_skopje.retrieval.rank import Hit
from genai_skopje.sql.agreement import AgreementRules, choice_agrees, date_stems_of
from genai_skopje.sql.binding import (BOUND, CLOSEST, NOT_SAMPLED, UNKNOWN, Binding, Candidate, Reading, _bag,
                                      _stems, bind_filter, bind_understanding, is_text_value, value_matcher)
from genai_skopje.sql.engine import SessionTable, SqlSession
from genai_skopje.sql.linking import LinkingConfig, rank_and_link_tables, rank_table_columns, transliterate_and_fold
from genai_skopje.sql.store import ISO_DATE_UNITS, ColumnMeta

NONE = "none"
STAGE_TABLE, STAGE_COLUMNS = "choose_table", "choose_columns"
# What ends a phase at once, as its failures log it.
_STOPS = ((BudgetExceeded, "budget_exhausted"), (ContextOverflow, "context_overflow"),
          (ServerRequestError, "request_error"))
_ROW = "_row"
_WIDE = "_wide"
_TITLE_CHARS = 80
_TABLE_SCHEMA = {"type": "object", "properties": {"choices": {"type": "array", "items": {
    "type": "object", "properties": {"part": {"type": "integer"}, "table": {"type": "string"}},
    "required": ["part", "table"]}}}, "required": ["choices"]}


@dataclass(frozen=True)
class ChooseLimits:
    """The settings choose_links_* of the answering settings, and the limits of the value search of binding.py."""
    top_tables: int = 5
    table_cols: int = 8
    max_columns: int = 5
    max_values: int = 5
    samples: int = 3
    p5_max_tokens: int = 200
    p6_max_tokens: int = 500
    attempts: int = 2
    jokers: int = 1
    view_rows: int = 200
    scan_values: int = 64
    max_val_chars: int = 80
    sample_rows: int | None = None
    scan_cols: int = 60
    max_offered: int = 4
    binding_samples: int = 3
    # Review 2 (29.11.2026): a choice sharing no word with words that name no column (off: the owner's "stay safe"),
    # and the words that only say "a date", with the lexicon's date words.
    allow_unshared: bool = False
    date_words: tuple[str, ...] = ()
    key_exact_names: tuple[str, ...] = ()
    key_suffixes: tuple[str, ...] = ()
    key_prefixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class RankInputs:
    """What the schema's ranking of the question used (sql/agent.py), so the part's ranking weighs tables alike."""
    cfg: LinkingConfig = field(default_factory=LinkingConfig)
    companion_texts: Mapping[str, tuple[str, Sequence[str]]] | None = None
    retrieval_hits: Sequence[Hit] | None = None
    source_boost: Mapping[str, float] | None = None


@dataclass
class ChooseCounters:
    """The calls and generated tokens of each phase, its choices and nones, the other:<text> choices refused, the
    jokers used and the code of each failed attempt or skipped phase ("p5_not_json", "p6_no_room", ...)."""
    p5_calls: int = 0
    p5_tokens: int = 0
    p5_choices: int = 0
    p5_none: int = 0
    p6_calls: int = 0
    p6_tokens: int = 0
    p6_choices: int = 0
    p6_none: int = 0
    p6_other_rejected: int = 0
    p6_bad_pick: int = 0
    # The filter columns chosen that share no word with the filter (or no date column for a period), review 1.
    p6_disagrees: int = 0
    jokers: int = 0
    failures: list[str] = field(default_factory=list)

    def counters(self) -> dict[str, object]:
        return {"p5_calls": self.p5_calls, "p5_tokens": self.p5_tokens, "p5_choices": self.p5_choices,
                "p5_none": self.p5_none, "p6_calls": self.p6_calls, "p6_tokens": self.p6_tokens,
                "p6_choices": self.p6_choices, "p6_none": self.p6_none, "p6_other_rejected": self.p6_other_rejected,
                "p6_bad_pick": self.p6_bad_pick,
                "p6_disagrees": self.p6_disagrees, "choose_jokers": self.jokers, "choose_failures": self.failures}


@dataclass(frozen=True)
class Relation:
    """A table, or a helper view (`table` None), with what the model is shown of it."""
    name: str
    file: str
    title: str
    columns: tuple[ColumnMeta, ...]
    table: SessionTable | None = None
    note: str = ""


@dataclass(frozen=True)
class TableOffer:
    """The tables offered for one part (from 1): in the program's order, and by the letter shown."""
    part: int
    relations: tuple[Relation, ...]
    letters: Mapping[str, Relation]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(relation.name for relation in self.relations)


@dataclass(frozen=True)
class ChooseResult:
    reading: Understanding
    bindings: tuple[Binding, ...]
    counters: ChooseCounters
    # Per part, what was offered and chosen (the trace of a dev run).
    trace: list[dict[str, object]]


def part_words(part: Part) -> str:
    """The words of a part that name its table: measure, entity, source, table and each filter's column and value."""
    words = [part.measure, part.entity, part.source, part.table]
    for condition in part.filters:
        words += [condition.column, condition.value]
    return " ".join(word for word in words if word)


def _shuffled(items: Sequence[object], seed: str) -> list[object]:
    """`items` in an order fixed by `seed` (random.Random seeds a text by its SHA-512: the same in every run)."""
    found = list(items)
    random.Random(seed).shuffle(found)
    return found


def lettered(items: Sequence[object], seed: str) -> dict[str, object]:
    """The items by the letter they are shown with, in the order of `seed`."""
    return dict(zip(string.ascii_uppercase, _shuffled(items, seed)))


def _table_relation(table: SessionTable) -> Relation:
    title = " ".join(table.meta.title.split())[:_TITLE_CHARS]
    return Relation(table.sql_name, table.original_file, title,
                    tuple(col for col in table.meta.columns if col.name != _ROW), table)


def _view_relation(name: str, columns: Sequence[str], note: str, base: SessionTable | None) -> Relation:
    types = {col.name.lower(): col for col in base.meta.columns} if base is not None else {}
    metas = tuple(types.get(col.lower(), ColumnMeta(col, "REAL" if base is not None else "TEXT", col))
                  for col in columns if col != _ROW)
    return Relation(name, base.original_file if base is not None else "", "", metas, None, note)


def _anchor(name: str, columns: Sequence[str], ranked: Sequence[SessionTable],
            gtfs_raw: frozenset[str]) -> tuple[SessionTable | None, bool]:
    """The table a helper view goes next to, and whether before it: a {table}_wide view after its table; another view
    before the first raw GTFS table it shares a column with, else after the first table it shares one with."""
    low = name.lower()
    if low.endswith(_WIDE):
        base = next((table for table in ranked if table.sql_name.lower() == low.removesuffix(_WIDE)), None)
        if base is not None:
            return base, False
    wanted = {col.lower() for col in columns} - {_ROW}

    def shares(table: SessionTable) -> bool:
        return bool(wanted & {col.name.lower() for col in table.meta.columns})

    raw = next((table for table in ranked if table.sql_name in gtfs_raw and shares(table)), None)
    if raw is not None:
        return raw, True
    return next((table for table in ranked if shares(table)), None), False


def rank_relations(session: SqlSession, part: Part, question: Question, rank: RankInputs,
                   top: int) -> tuple[Relation, ...]:
    """The tables and views of the question for `part`, the most likely first, at most `top`."""
    tables = session.tables
    text = f"{part_words(part)}\n{' '.join(question_text(question).split())}"
    ranked = list(rank_and_link_tables(tables, text, session, companion_texts=rank.companion_texts,
                                       retrieval_hits=rank.retrieval_hits, cfg=rank.cfg,
                                       source_boost=rank.source_boost).ranked) if tables else []
    by_name = {table.sql_name.lower(): table for table in tables}
    before: dict[str, list[Relation]] = {}
    after: dict[str, list[Relation]] = {}
    alone: list[Relation] = []
    for name, columns, note in session.helper_views:
        base = by_name.get(name.lower().removesuffix(_WIDE)) if name.lower().endswith(_WIDE) else None
        view = _view_relation(name, columns, note, base)
        anchor, first = _anchor(name, columns, ranked, session.gtfs_raw_tables)
        if anchor is None:
            alone.append(view)
        else:
            (before if first else after).setdefault(anchor.sql_name, []).append(view)
    found: list[Relation] = []
    for table in ranked:
        found += before.get(table.sql_name, [])
        found.append(_table_relation(table))
        found += after.get(table.sql_name, [])
    return tuple((found + alone)[:max(0, top)])


def offer_tables(session: SqlSession, reading: Understanding, question: Question, rank: RankInputs,
                 limits: ChooseLimits) -> list[TableOffer]:
    """Per part of `reading`, the tables offered, with the letters shown in the order the question's ID fixes."""
    offers = []
    for index, part in enumerate(reading.parts, start=1):
        relations = rank_relations(session, part, question, rank, limits.top_tables)
        letters = lettered(relations, f"{question.id}|table|{index}")
        offers.append(TableOffer(index, relations, letters))  # type: ignore[arg-type]
    return offers


def _part_head(index: int, part: Part) -> str:
    line = f"Part {index}: {part.op} of {part.measure}" + (f" ({part.entity})" if part.entity else "")
    conditions = []
    for condition in part.filters:
        if condition.period is not None:
            conditions.append(f"{condition.column} from {condition.period.start} to {condition.period.end}")
        else:
            conditions.append(f"{condition.column} {condition.comparator} {condition.value}".strip())
    return line + (f"; filters: {'; '.join(conditions)}" if conditions else "")


def _shown_columns(relation: Relation, words: str, count: int) -> str:
    full, _ = rank_table_columns(relation.columns, words, max_full_cols=count)
    names = [col.name for col in full][:count]
    more = len(relation.columns) - len(names)
    return ", ".join(names) + (f" (+{more} more)" if more > 0 else "")


def _table_line(letter: str, relation: Relation, words: str, count: int) -> str:
    kind = f"view ({relation.note})" if relation.table is None else "table"
    place = "; ".join(item for item in (f"file {relation.file}" if relation.file else "",
                                        f"title {relation.title}" if relation.title else "") if item)
    columns = _shown_columns(relation, words, count)
    return f"  {letter}. {relation.name}: {kind}" + (f"; {place}" if place else "") + f"; columns: {columns}"


def _render_tables(reading: Understanding, offers: Mapping[int, TableOffer], parts: Sequence[int],
                   count: int) -> str:
    lines = []
    for index in parts:
        part = reading.parts[index - 1]
        lines.append(_part_head(index, part))
        words = part_words(part)
        lines += [_table_line(letter, relation, words, count) for letter, relation in offers[index].letters.items()]
    return "\n".join(lines)


def _letter(raw: object, letters: Mapping[str, object]) -> str:
    """The letter (or NONE) a choice names; OutputError when it is no text or names a letter not offered."""
    if not isinstance(raw, str):
        raise OutputError("bad_choice")
    text = raw.strip()
    if not text or text.casefold() == NONE:
        return NONE
    key = text.strip("()[]. ").upper()
    if key not in letters:
        raise OutputError("bad_letter")
    return key


class _Asker:
    """The calls of both phases: the attempts of a phase, the question's jokers and the counters."""

    def __init__(self, question: Question, prompts: Prompts, server: ModelServer, budget: QuestionBudget,
                 room: Callable[[int], int | None], limits: ChooseLimits, packing: PackingSettings,
                 log: RunLog | None, sleep: Callable[[float], None], counters: ChooseCounters) -> None:
        self.question, self.prompts, self.server, self.budget = question, prompts, server, budget
        self.room, self.limits, self.packing, self.log, self.sleep = room, limits, packing, log, sleep
        self.counters = counters
        self.jokers = limits.jokers
        # The text (cut) of the last reply that left a part invalid or partly invalid, by phase and part: for the trace.
        self.replies: dict[tuple[str, int], str] = {}

    def ask(self, phase: str, stage: str, parts: Sequence[int], render: Callable[[Sequence[int]], str],
            read: Callable[[dict, Sequence[int]], tuple[dict[int, object], str]], schema: dict,
            max_tokens: int) -> tuple[dict[int, object], bool]:
        """The choices of the parts, by part, and whether the phase sent a call. `read` gives the valid choices of a
        reply and the code of its first problem ("" for none); the parts without one are asked again."""
        found: dict[int, object] = {}
        left = list(parts)
        previous = EMPTY
        attempt = 0
        # The calls this phase may send, the jokers left to the question included.
        total = self.limits.attempts + self.jokers
        calls, tokens = self.budget.calls, self.budget.tokens
        system = self.prompts.fill(f"{stage}_system")
        try:
            while left:
                joker = attempt >= self.limits.attempts
                if joker and self.jokers <= 0:
                    break
                limit = self.room(max_tokens)
                if limit is None:
                    self.counters.failures.append(f"{phase}_no_room")
                    break
                attempt += 1
                user = self.prompts.fill(stage, question=question_text(self.question), parts=render(left),
                                         attempt=str(attempt), attempts=str(total), previous=previous)
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
                sent = self.budget.calls
                text = ""
                try:
                    try:
                        reply = budgeted_chat(self.server, self.budget, messages, schema, self._estimate,
                                              log=self.log, sleep=self.sleep, cap=limit, think=False, stage=stage)
                    finally:
                        if joker and self.budget.calls > sent:
                            self.jokers -= 1
                            self.counters.jokers += 1
                    text = reply.content[:_TRACE_REPLY] if isinstance(reply.content, str) else ""
                    if reply.done_reason == LENGTH:
                        raise OutputError(LENGTH)
                    chosen, problem = read(_object(reply.content), left)
                except ServerProtocolError:
                    chosen, problem = {}, "protocol_error"
                except OutputError as error:
                    chosen, problem = {}, error.code
                found |= chosen
                left = [index for index in left if index not in found]
                for index, picks in chosen.items():
                    self.replies.pop((phase, index), None)
                    if text and getattr(picks, "bad", ()):
                        self.replies[(phase, index)] = text
                if text:
                    self.replies |= {(phase, index): text for index in left}
                if left:
                    previous = problem or "missing_part"
                    self.counters.failures.append(f"{phase}_{previous}")
        except (BudgetExceeded, ContextOverflow, ServerRequestError) as error:
            self.counters.failures.append(f"{phase}_" + next(code for kind, code in _STOPS if isinstance(error, kind)))
        used = self.budget.calls - calls
        if phase == "p5":
            self.counters.p5_calls += used
            self.counters.p5_tokens += self.budget.tokens - tokens
        else:
            self.counters.p6_calls += used
            self.counters.p6_tokens += self.budget.tokens - tokens
        return found, used > 0

    def _estimate(self, messages: list[dict]) -> int:
        return sum(estimate_tokens(message["content"], self.packing) for message in messages)


def _read_tables(offers: Mapping[int, TableOffer]) -> Callable[[dict, Sequence[int]], tuple[dict[int, object], str]]:
    def read(data: dict, parts: Sequence[int]) -> tuple[dict[int, object], str]:
        items = data.get("choices")
        if not isinstance(items, list):
            raise OutputError("missing_field")
        found: dict[int, object] = {}
        problem = ""
        for item in items:
            index = item.get("part") if isinstance(item, dict) else None
            if not isinstance(index, int) or isinstance(index, bool) or index not in parts or index in found:
                problem = problem or "bad_part"
                continue
            try:
                letter = _letter(item.get("table"), offers[index].letters)
            except OutputError as error:
                problem = problem or error.code
                continue
            found[index] = None if letter == NONE else offers[index].letters[letter]
        return found, problem

    return read


# --- Phase 6 -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnOption:
    name: str
    numeric: bool
    samples: tuple[str, ...] = ()


@dataclass(frozen=True)
class Choices:
    """The options of one list: in the program's order, and by the letter shown."""
    items: tuple[object, ...]
    letters: Mapping[str, object]


@dataclass(frozen=True)
class FilterOffer:
    filter: int
    condition: Filter
    columns: Choices
    values: Choices
    # The (column, value) offers that are the reading's value exactly or once folded; the rest are only close.
    exact: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class ColumnOffer:
    part: int
    relation: Relation
    measure: Choices
    entity: Choices
    filters: tuple[FilterOffer, ...]


_PARTS_SCHEMA = {"type": "object", "properties": {"parts": {"type": "array", "items": {
    "type": "object", "properties": {
        "part": {"type": "integer"}, "measure": {"type": "string"}, "entity": {"type": "string"},
        "filters": {"type": "array", "items": {"type": "object", "properties": {
            "filter": {"type": "integer"}, "column": {"type": "string"}, "value": {"type": "string"}},
            "required": ["filter"]}}},
    "required": ["part"]}}}, "required": ["parts"]}
_NUMERIC = ("INTEGER", "REAL")
# The characters of a bad reply kept in the trace of a Train or dev run.
_TRACE_REPLY = 600
_WORDS_RE = re.compile(r"[^\W_]+")
# The least edit-distance ratio of two folded texts for a value to be offered as close (below the stems and prefixes).
_CLOSE_RATIO = 0.75
_CLOSE_WEIGHT = 0.5
_SAME = 3.0
_DIGITS_RE = re.compile(r"\d+")
# A value of ISO date form (a day or a month), for a period's columns without a date unit.
_ISO_RE = re.compile(r"\d{4}-\d{2}(?:-\d{2})?(?:[ T].*)?")
OTHER = "other:"
_OTHER = "other"
BAD = "bad"


def _flat(text: str) -> str:
    return " ".join(_WORDS_RE.findall(transliterate_and_fold(text)))


def _similarity(phrase: str, column: ColumnMeta) -> float:
    """How well a column's name or header fits a phrase of the reading: the share of word stems in common, and a
    quarter of the edit-distance ratio of the folded texts."""
    want = set(_stems(phrase))
    if not want:
        return 0.0
    best = 0.0
    for name in {column.name, column.original} - {""}:
        have = set(_stems(name))
        common = len(want & have) / len(want | have) if have else 0.0
        best = max(best, common + 0.25 * SequenceMatcher(None, _flat(phrase), _flat(name)).ratio())
    return best


class _Data:
    """The columns and values of one table or view: a table through the session's search and samples, a view through
    its first `view_rows` rows (a view has no _row to sample by), read with one more to know whether that is all."""

    def __init__(self, session: SqlSession, relation: Relation, limits: ChooseLimits) -> None:
        self.session, self.relation, self.limits = session, relation, limits
        self._rows: tuple[tuple[object, ...], ...] | None = None
        self._whole = False
        self._index: dict[str, int] = {}
        self.columns: tuple[ColumnMeta, ...] = relation.columns
        if relation.table is None:
            names = next((cols for name, cols, _ in session.helper_views if name == relation.name), ())
            self._index = {name: position for position, name in enumerate(names)}
            self.columns = tuple(self._typed(col) for col in relation.columns)

    def _view_rows(self) -> tuple[tuple[object, ...], ...]:
        if self._rows is None:
            try:
                rows = self.session.sample_rows(self.relation.name, self.limits.view_rows + 1)
            except sqlite3.Error:
                rows = ()
            else:
                self._whole = len(rows) <= self.limits.view_rows
            self._rows = rows[:max(0, self.limits.view_rows)]
        return self._rows

    def lacks(self, column: str, value: str, score: Callable[[str, str], float]) -> bool:
        """True when the whole view was read and every cell of `column` has nothing in common with `value`, not even
        closely, nor a match of the other polarity (score -1), whose note binding.py keeps (reviews 4 and 5,
        30.11.2026: only then is the value known to be missing)."""
        cells = self._cells(column)
        return self._whole and all(score(value, str(cell)) == 0.0 for cell in cells)

    def _cells(self, column: str) -> list[object]:
        position = self._index.get(column)
        if position is None:
            return []
        return [row[position] for row in self._view_rows() if position < len(row) and row[position] is not None]

    def _typed(self, column: ColumnMeta) -> ColumnMeta:
        cells = self._cells(column.name)
        if not cells:
            return column
        numeric = all(isinstance(cell, (int, float)) and not isinstance(cell, bool) for cell in cells)
        return replace(column, sql_type="REAL" if numeric else "TEXT")

    def distinct(self, column: str, count: int) -> tuple[str, ...]:
        if count <= 0:
            return ()
        if self.relation.table is not None:
            try:
                found, _ = self.session.sample_column_values(
                    self.relation.name, column, max_values=count, max_val_chars=self.limits.max_val_chars,
                    sample_rows=self.limits.sample_rows)
            except sqlite3.Error:
                return ()
            return found
        texts = (str(cell) for cell in self._cells(column))
        return tuple(dict.fromkeys(text for text in texts if len(text) <= self.limits.max_val_chars))[:count]

    def exact(self, column: str, value: str) -> tuple[str, ...]:
        """The values of the whole column equal to `value` in any ASCII case; none for a view."""
        if self.relation.table is None:
            return ()
        return self.session.find_values(self.relation.name, column, value, limit=self.limits.max_offered) or ()

    def column(self, name: str) -> ColumnMeta | None:
        """The column a name the model wrote means: its name or header in any case, or the same words in any order."""
        wanted = name.strip().casefold()
        found = next((col for col in self.columns if wanted in (col.name.casefold(), col.original.casefold())), None)
        bag = sorted(_stems(name))
        return found or next((col for col in self.columns
                              if bag and bag in (sorted(_stems(col.name)), sorted(_stems(col.original)))), None)


def _key_like(column: ColumnMeta, limits: ChooseLimits) -> bool:
    low = column.name.lower()
    return (low in limits.key_exact_names or any(low.endswith(item) for item in limits.key_suffixes)
            or any(low.startswith(item) for item in limits.key_prefixes))


def _options(data: _Data, columns: Sequence[ColumnMeta], limits: ChooseLimits) -> tuple[ColumnOption, ...]:
    return tuple(ColumnOption(col.name, col.sql_type in _NUMERIC, data.distinct(col.name, limits.samples))
                 for col in columns[:limits.max_columns])


def _values(data: _Data, condition: Filter, columns: Sequence[ColumnMeta], score: Callable[[str, str], float],
            limits: ChooseLimits) -> tuple[tuple[Candidate, ...], frozenset[tuple[str, str]]]:
    """The values of the data a text filter may mean, and which of them are exact. Exact: equal over the whole column in
    any case, or a sampled distinct value the same once folded (case, accents, script); when one exists only the exact
    ones are offered. Else close, to check: the same word stems, a subset or a prefix, then the closest by edit
    distance, never with other digits ("Karpos 1" is never "Karpos 2") and never in a view (sampled on its first rows
    only). Never a value of the other polarity. The filter's likeliest columns come first."""
    texts = [col for col in columns if col.sql_type == "TEXT"][:limits.scan_cols]
    exact: dict[tuple[str, str], tuple[int, int]] = {}
    close: dict[tuple[str, str], tuple[float, int, int]] = {}
    wanted = _flat(condition.value)
    digits = _DIGITS_RE.findall(condition.value)
    for rank, col in enumerate(texts):
        for order, hit in enumerate(data.exact(col.name, condition.value)):
            exact.setdefault((col.name, hit), (rank, order))
        for order, data_value in enumerate(data.distinct(col.name, limits.scan_values), start=limits.scan_values):
            points = score(condition.value, data_value)
            if points >= _SAME:
                exact.setdefault((col.name, data_value), (rank, order))
                continue
            if points < 0.0 or data.relation.table is None or _DIGITS_RE.findall(data_value) != digits:
                continue
            if points == 0.0:
                ratio = SequenceMatcher(None, wanted, _flat(data_value)).ratio()
                points = _CLOSE_WEIGHT * ratio if ratio >= _CLOSE_RATIO else 0.0
            key = (col.name, data_value)
            if points > 0.0 and (key not in close or points > close[key][0]):
                close[key] = (points, rank, order)
    if exact:
        ranked = sorted(exact, key=lambda key: exact[key])[:limits.max_values]
        return tuple(Candidate(data.relation.name, *key) for key in ranked), frozenset(ranked)
    ranked = sorted(close, key=lambda key: (-close[key][0], close[key][1], close[key][2]))[:limits.max_values]
    return tuple(Candidate(data.relation.name, *key) for key in ranked), frozenset()


def _dated(column: ColumnMeta, data: _Data, date_stems: set[str], samples: int) -> bool:
    """True for a date column: its unit is an ISO date, its name has a date word, or its sampled values are ISO dates
    (review 1 of phases 5 and 6, 29.11.2026)."""
    if column.unit in ISO_DATE_UNITS or date_stems & set(_stems(column.name)):
        return True
    found = data.distinct(column.name, samples)
    return bool(found) and all(_ISO_RE.fullmatch(value.strip()) for value in found)


def _filter_columns(condition: Filter, values: Sequence[Candidate], dated: Callable[[ColumnMeta], bool],
                    columns: Sequence[ColumnMeta]) -> list[ColumnMeta]:
    """The columns a filter may test, the likeliest first: date columns for a period, the columns holding its values
    for a text value, numbers for a number; then by the fit of the filter's column phrase."""
    holding = {item.column for item in values}

    def key(item: tuple[int, ColumnMeta]) -> tuple:
        index, col = item
        fit = _similarity(condition.column, col)
        if condition.period is not None:
            return (not dated(col), -fit, index)
        if is_text_value(condition.value):
            return (col.name not in holding, -fit, col.sql_type != "TEXT", index)
        return (col.sql_type not in _NUMERIC, -fit, index)

    return [col for _, col in sorted(enumerate(columns), key=key)]


def _choices(items: Sequence[object], seed: str) -> Choices:
    return Choices(tuple(items), lettered(items, seed))


def _text_filter(condition: Filter) -> bool:
    return condition.period is None and is_text_value(condition.value)


def offer_columns(session: SqlSession, reading: Understanding, relations: Mapping[int, Relation], question: Question,
                  lexicon: Lexicon, limits: ChooseLimits) -> dict[int, ColumnOffer]:
    """Per part with a table chosen in phase 5, the columns of the measure (numbers first), of the entity (text and key
    columns) and of each filter (with sample values), and the values of the data for each text filter."""
    score = value_matcher(lexicon)
    date_stems = {stem for word in lexicon.date_words for stem in _stems(word)}
    offers: dict[int, ColumnOffer] = {}
    for index, relation in relations.items():
        part = reading.parts[index - 1]
        data = _Data(session, relation, limits)
        columns = list(data.columns)
        seed = f"{question.id}|columns|{index}"

        def dated(col: ColumnMeta, data: _Data = data) -> bool:
            return _dated(col, data, date_stems, limits.samples)

        measure = [col for _, col in sorted(enumerate(columns), key=lambda item: (
            item[1].sql_type not in _NUMERIC, -_similarity(part.measure, item[1]), item[0]))]
        entity = [col for _, col in sorted(
            ((position, col) for position, col in enumerate(columns)
             if col.sql_type == "TEXT" or _key_like(col, limits)),
            key=lambda item: (-_similarity(part.entity, item[1]), not _key_like(item[1], limits), item[0]))]
        filters = []
        for number, condition in enumerate(part.filters, start=1):
            by_fit = [col for _, col in sorted(enumerate(columns), key=lambda item: (
                -_similarity(condition.column, item[1]), item[0]))]
            values, exact = (_values(data, condition, by_fit, score, limits) if _text_filter(condition)
                             else ((), frozenset()))
            ordered = _filter_columns(condition, values, dated, columns)
            filters.append(FilterOffer(number, condition,
                                       _choices(_options(data, ordered, limits), f"{seed}|filter|{number}"),
                                       _choices(values, f"{seed}|values|{number}"), exact))
        offers[index] = ColumnOffer(index, relation, _choices(_options(data, measure, limits), f"{seed}|measure"),
                                    _choices(_options(data, entity, limits), f"{seed}|entity"), tuple(filters))
    return offers


def _list_lines(choices: Choices, indent: str, exact: frozenset[tuple[str, str]] = frozenset()) -> list[str]:
    if not choices.letters:
        return [f"{indent}{EMPTY}"]
    lines = []
    for letter, item in choices.letters.items():
        if isinstance(item, ColumnOption):
            samples = f"; e.g. {', '.join(item.samples)}" if item.samples else ""
            lines.append(f"{indent}{letter}. {item.name} ({'number' if item.numeric else 'text'}{samples})")
        else:
            assert isinstance(item, Candidate)
            kind = "exact" if (item.column, item.value) in exact else "close"
            lines.append(f"{indent}{letter}. '{item.value}' in {item.column} ({kind})")
    return lines


def _condition_text(condition: Filter) -> str:
    if condition.period is not None:
        return f"{condition.column} from {condition.period.start} to {condition.period.end}"
    return f"{condition.column} {condition.comparator} {condition.value}".strip()


def _template(offers: Mapping[int, ColumnOffer], parts: Sequence[int]) -> str:
    """The empty reply for these parts: every part, every filter, a value only for a filter with values listed."""
    return json.dumps({"parts": [{"part": index, "measure": NONE, "entity": NONE, "filters": [
        {"filter": item.filter, "column": NONE} | ({"value": NONE} if _text_filter(item.condition) else {})
        for item in offers[index].filters]} for index in parts]})


def _render_columns(reading: Understanding, offers: Mapping[int, ColumnOffer], parts: Sequence[int]) -> str:
    lines = []
    for index in parts:
        part, offer = reading.parts[index - 1], offers[index]
        lines.append(f"{_part_head(index, part)}; table {offer.relation.name}")
        lines.append(f'  measure "{part.measure}":')
        lines += _list_lines(offer.measure, "    ")
        lines.append(f'  entity "{part.entity}":')
        lines += _list_lines(offer.entity, "    ")
        for item in offer.filters:
            lines.append(f"  filter {item.filter}: {_condition_text(item.condition)}")
            lines.append("    columns:")
            lines += _list_lines(item.columns, "      ")
            if _text_filter(item.condition):
                lines.append("    values:")
                lines += _list_lines(item.values, "      ", item.exact)
    lines.append('Reply template (replace every "none" with your choice):')
    lines.append(_template(offers, parts))
    return "\n".join(lines)


@dataclass(frozen=True)
class _Pick:
    """One choice of the model: a letter of its list, NONE, or OTHER with the text."""
    kind: str
    text: str = ""


def _pick(raw: object, choices: Choices) -> _Pick:
    if raw is None:
        return _Pick(NONE)
    if isinstance(raw, str) and raw.strip().casefold().startswith(OTHER):
        text = raw.strip()[len(OTHER):].strip()
        return _Pick(_OTHER, text) if text else _Pick(NONE)
    letter = _letter(raw, choices.letters)
    return _Pick(NONE) if letter == NONE else _Pick("letter", letter)


@dataclass(frozen=True)
class _PartPicks:
    measure: _Pick
    entity: _Pick
    filters: Mapping[int, tuple[_Pick, _Pick]]
    bad: tuple[str, ...] = ()


def _field(raw: object, choices: Choices, present: bool, bad: list[str], good: list[str]) -> _Pick:
    """One field of a part, read alone (measurement of 30.11.2026): a letter that is not offered, or any letter over an
    empty list, makes this field BAD, and its code goes to `bad`; the other fields of the part stay."""
    try:
        pick = _pick(raw, choices)
    except OutputError as error:
        bad.append(error.code)
        return _Pick(BAD, error.code)
    if present:
        good.append(NONE)
    return pick


def _part_picks(item: dict, offer: ColumnOffer) -> _PartPicks:
    """The picks of a part; OutputError only when its filters are no list, or when every field it wrote is bad."""
    by_number = {flt.filter: flt for flt in offer.filters}
    raw_filters = item.get("filters") or []
    if not isinstance(raw_filters, list):
        raise OutputError("bad_field")
    bad: list[str] = []
    good: list[str] = []
    picks: dict[int, tuple[_Pick, _Pick]] = {}
    # What each filter's entry added, so that an entry written again replaces its earlier one whole.
    spent: dict[int, tuple[list[str], list[str]]] = {}
    for raw in raw_filters:
        number = raw.get("filter") if isinstance(raw, dict) else None
        # A filter the part does not have is ignored, with its fields.
        if not isinstance(number, int) or isinstance(number, bool) or number not in by_number:
            continue
        spent[number] = ([], [])
        picks[number] = (_field(raw.get("column"), by_number[number].columns, "column" in raw, *spent[number]),
                         _field(raw.get("value"), by_number[number].values, "value" in raw, *spent[number]))
    for lost, won in spent.values():
        bad += lost
        good += won
    measure = _field(item.get("measure"), offer.measure, "measure" in item, bad, good)
    entity = _field(item.get("entity"), offer.entity, "entity" in item, bad, good)
    if bad and not good:
        raise OutputError(bad[0])
    return _PartPicks(measure, entity, picks, tuple(bad))


def _read_columns(offers: Mapping[int, ColumnOffer]) -> Callable[[dict, Sequence[int]], tuple[dict[int, object], str]]:
    def read(data: dict, parts: Sequence[int]) -> tuple[dict[int, object], str]:
        items = data.get("parts")
        if not isinstance(items, list):
            raise OutputError("missing_field")
        found: dict[int, object] = {}
        problem = ""
        for item in items:
            index = item.get("part") if isinstance(item, dict) else None
            if not isinstance(index, int) or isinstance(index, bool) or index not in parts or index in found:
                problem = problem or "bad_part"
                continue
            try:
                found[index] = _part_picks(item, offers[index])
            except OutputError as error:
                problem = problem or error.code
        return found, problem

    return read


class _Validator:
    """The program's check of the model's picks (review 1, 29.11.2026: a choice exists and agrees with the reading). A
    letter names its option; other:<text> is kept only when the column exists in the chosen table (for the entity, a
    column of text), and for a value only when it is the reading's value, as stored or once folded, in that column (else
    in the filter's offered columns). A filter's column must share a word with the filter's column words, or be a
    date column for a period. The rest is none. Counts the choices, nones, refused others and disagreements."""

    def __init__(self, score: Callable[[str, str], float], limits: ChooseLimits, counters: ChooseCounters,
                 date_stems: set[str]) -> None:
        self.score, self.limits, self.counters, self.date_stems = score, limits, counters, date_stems
        self.rules = AgreementRules(allow_unshared=limits.allow_unshared,
                                    date_stems=frozenset(date_stems) | date_stems_of(limits.date_words))

    def column(self, pick: _Pick, choices: Choices, data: _Data, *, text_only: bool = False) -> tuple[str | None, str]:
        if pick.kind == BAD:
            self.counters.p6_bad_pick += 1
            return None, "bad_pick"
        if pick.kind == NONE:
            self.counters.p6_none += 1
            return None, NONE
        if pick.kind == "letter":
            self.counters.p6_choices += 1
            option = choices.letters[pick.text]
            assert isinstance(option, ColumnOption)
            return option.name, "chosen"
        found = data.column(pick.text)
        if found is None or (text_only and found.sql_type in _NUMERIC):
            self.counters.p6_other_rejected += 1
            return None, "other_rejected"
        self.counters.p6_choices += 1
        return found.name, _OTHER

    def role_column(self, name: str | None, result: str, words: str, data: _Data) -> tuple[str | None, str]:
        """A measure or entity column chosen, kept for the part only when it shares a word with the role's words, by
        sql/agreement.py; D4 checks it again against the columns the words name (review 2, 29.11.2026)."""
        col = next((col for col in data.columns if col.name == name), None)
        if col is None or choice_agrees(col, words, (), self.rules):
            return name, result
        self.counters.p6_choices -= 1
        self.counters.p6_disagrees += 1
        return None, "disagrees"

    def filter_column(self, pick: _Pick, item: FilterOffer, data: _Data,
                      found: Sequence[str]) -> tuple[str | None, str]:
        """The filter's column chosen, kept only when sql/agreement.py agrees with the filter's column words and the
        columns `found` that the program's binding of those words names (review 2, 29.11.2026)."""
        name, result = self.column(pick, item.columns, data)
        col = next((col for col in data.columns if col.name == name), None)
        if col is None:
            return name, result
        period = item.condition.period is not None

        def dated(column: ColumnMeta) -> bool:
            return _dated(column, data, self.date_stems, self.limits.samples)

        if choice_agrees(col, item.condition.column, found, self.rules, period=period,
                         check=dated if period else None):
            return name, result
        self.counters.p6_choices -= 1
        self.counters.p6_disagrees += 1
        return None, "disagrees"

    def value(self, pick: _Pick, item: FilterOffer, column: str | None,
              data: _Data) -> tuple[Candidate | None, bool, str]:
        """The value chosen, whether it is exact (only an exact value binds), and the result for the trace."""
        if pick.kind == BAD:
            self.counters.p6_bad_pick += 1
            return None, False, "bad_pick"
        if pick.kind == NONE:
            self.counters.p6_none += 1
            return None, False, NONE
        if pick.kind == "letter":
            self.counters.p6_choices += 1
            value = item.values.letters[pick.text]
            assert isinstance(value, Candidate)
            exact = (value.column, value.value) in item.exact
            return value, exact, "chosen" if exact else "chosen_close"
        wanted = item.condition.value
        if self.score(wanted, pick.text) >= _SAME:
            places = [column] if column else [option.name for option in item.columns.items
                                              if isinstance(option, ColumnOption)]
            for place in places:
                hit = next(iter(data.exact(place, wanted)), None) or next(
                    (value for value in data.distinct(place, self.limits.scan_values)
                     if self.score(wanted, value) >= _SAME), None)
                if hit is not None:
                    self.counters.p6_choices += 1
                    return Candidate(data.relation.name, place, hit), True, _OTHER
        self.counters.p6_other_rejected += 1
        return None, False, "other_rejected"


def _bind_limits(limits: ChooseLimits) -> dict:
    return {"max_values": limits.scan_values, "max_val_chars": limits.max_val_chars, "sample_rows": limits.sample_rows,
            "max_cols": limits.scan_cols, "max_offered": limits.max_offered, "max_samples": limits.binding_samples}


def _rebind(session: SqlSession, table: SessionTable, lexicon: Lexicon, index: int, part: Part,
            limits: ChooseLimits) -> list[Binding]:
    """The program's own binding of a part's filters in the table chosen for it, as bind_understanding binds them."""
    found = bind_understanding(Understanding((part,), ""), session, (table,), lexicon, **_bind_limits(limits))
    return [replace(binding, part=index) for binding in found]


def _filter_binding(session: SqlSession, lexicon: Lexicon, data: _Data, index: int, item: FilterOffer,
                    column: str | None, value: Candidate | None, exact: bool, base: Binding | None,
                    limits: ChooseLimits, score: Callable[[str, str], float]) -> Binding | None:
    """The binding of a filter after the model's picks: the chosen value with its column, bound when exact and
    CLOSEST (to check) when close; the chosen column, with the program's search of the value in it, kept only when
    what it finds is in that column; a view's column without a value, UNKNOWN only when the view was read whole and
    holds nothing like the value, else NOT_SAMPLED; else the program's own."""
    relation = data.relation
    if value is not None:
        return Binding(index, item.filter, (Reading(relation.name, value.column),), (value,),
                       BOUND if exact else CLOSEST)
    if column is None:
        return base
    if relation.table is not None:
        found = bind_filter(session, relation.table, lexicon, index, item.filter, item.condition, column,
                            **_bind_limits(limits))
        return base if any(candidate.column != column for candidate in found.values) else found
    if not _text_filter(item.condition):
        return Binding(index, item.filter, (Reading(relation.name, column),))
    status = UNKNOWN if data.lacks(column, item.condition.value, score) else NOT_SAMPLED
    return Binding(index, item.filter, (Reading(relation.name, column),), (), status)


def _clean_table(binding: Binding) -> str | None:
    """The one table a binding settled on: its one column, or the column of its one bound value; else None."""
    if binding.column_status == BOUND:
        return binding.readings[0].table
    if binding.value_status == BOUND and len(binding.values) == 1:
        return binding.values[0].table
    return None


def _used(binding: Binding | None) -> dict[str, object] | None:
    """The binding a filter is left with, as the trace shows it: its table and column, its one value and status."""
    if binding is None:
        return None
    place = (binding.readings[0] if binding.column_status == BOUND
             else binding.values[0] if len(binding.values) == 1 else None)
    return {"table": place.table if place is not None else None, "column": place.column if place is not None else None,
            "value": binding.values[0].value if len(binding.values) == 1 else None,
            "value_status": binding.value_status}


def _shown(item: object) -> object:
    if isinstance(item, ColumnOption):
        return item.name
    assert isinstance(item, Candidate)
    return {"column": item.column, "value": item.value}


def _role_trace(choices: Choices) -> dict[str, object]:
    return {"offered": [_shown(item) for item in choices.items],
            "shown": {letter: _shown(item) for letter, item in choices.letters.items()},
            "program_top": _shown(choices.items[0]) if choices.items else None, "chosen": None, "result": "skipped"}


def _columns_trace(offer: ColumnOffer) -> dict[str, object]:
    return {"measure": _role_trace(offer.measure), "entity": _role_trace(offer.entity),
            "filters": [{"filter": item.filter,
                         "columns": _role_trace(item.columns) | {"samples": {
                             option.name: list(option.samples) for option in item.columns.items
                             if isinstance(option, ColumnOption)}},
                         "values": _role_trace(item.values)} for item in offer.filters]}


def _no_picks(part_trace: dict, result: str) -> None:
    for role in ("measure", "entity"):
        part_trace[role]["result"] = result
    for item in part_trace["filters"]:
        for role in ("columns", "values"):
            item[role]["result"] = result


def _reason(pick: _Pick, result: str) -> dict[str, str]:
    return {"reason": pick.text} if result == "bad_pick" else {}


def _with_reply(trace: dict, text: str | None) -> None:
    if text:
        trace["reply"] = text


def _phase_5(asker: "_Asker", session: SqlSession, reading: Understanding, question: Question, rank: RankInputs,
             limits: ChooseLimits, trace: list[dict]) -> tuple[Understanding, dict[int, Relation]]:
    """The reading with the table of each part the model chose, and those tables by part."""
    counters = asker.counters
    offers = {offer.part: offer for offer in offer_tables(session, reading, question, rank, limits)}
    trace += [{"part": index, "table": {
        "offered": list(offer.names), "shown": {letter: item.name for letter, item in offer.letters.items()},
        "program_top": offer.names[0] if offer.names else None, "chosen": None,
        "result": "skipped" if offer.relations else "no_options"}} for index, offer in offers.items()]
    asked = [index for index, offer in offers.items() if offer.relations]
    chosen, sent = asker.ask("p5", STAGE_TABLE, asked,
                             lambda parts: _render_tables(reading, offers, parts, limits.table_cols),
                             _read_tables(offers), _TABLE_SCHEMA, limits.p5_max_tokens) if asked else ({}, False)
    parts = list(reading.parts)
    tables: dict[int, Relation] = {}
    for index in asked:
        item = trace[index - 1]["table"]
        relation = chosen.get(index)
        if index not in chosen:
            item["result"] = "invalid" if sent else "skipped"
            _with_reply(item, asker.replies.get(("p5", index)))
        elif relation is None:
            counters.p5_none += 1
            item["result"] = NONE
        else:
            assert isinstance(relation, Relation)
            counters.p5_choices += 1
            item["chosen"], item["result"] = relation.name, "chosen"
            parts[index - 1] = replace(parts[index - 1], table=relation.name, source=relation.file)
            tables[index] = relation
    return replace(reading, parts=tuple(parts)), tables


class _Gate:
    """The one exit of phase 6 (review 3, 29.11.2026; review 4, 30.11.2026): a binding the model's choice made, from a
    column letter, a value letter, other: or a view's column, is kept only when each of its columns in the chosen table
    agrees with the filter's words by sql/agreement.py, against the columns those words name there (the program's
    binding of them in a table; the same matcher over a view's columns), a period's column also being a date column.
    Else the program's own binding stays, as it would without phase 6 (none when the program had none); the program's
    binding itself always passes."""

    def __init__(self, data: _Data, rules: AgreementRules, date_stems: set[str], samples: int) -> None:
        self.data, self.rules, self.date_stems, self.samples = data, rules, date_stems, samples

    def found(self, condition: Filter, named: Sequence[str] | None) -> list[str]:
        if named is not None:
            return list(named)
        words = _bag(condition.column)
        return [col.name for col in self.data.columns if words and words in (_bag(col.name), _bag(col.original))]

    def _column(self, name: str) -> ColumnMeta:
        return next((col for col in self.data.columns if col.name == name), ColumnMeta(name, "TEXT", name))

    def _agrees(self, name: str, condition: Filter, found: Sequence[str]) -> bool:
        period = condition.period is not None

        def dated(col: ColumnMeta) -> bool:
            return _dated(col, self.data, self.date_stems, self.samples)

        return choice_agrees(self._column(name), condition.column, found, self.rules, period=period,
                             check=dated if period else None)

    def _whole(self, binding: Binding, condition: Filter, found: Sequence[str]) -> bool:
        table = self.data.relation.name
        names = {item.column for item in binding.readings if item.table == table}
        names |= {item.column for item in binding.values if item.table == table}
        return all(self._agrees(name, condition, found) for name in names)

    def __call__(self, binding: Binding | None, condition: Filter, found: Sequence[str],
                 base: Binding | None) -> Binding | None:
        if binding is base or self._whole(binding, condition, found):
            return binding
        return base


def _phase_6(asker: "_Asker", session: SqlSession, reading: Understanding, tables: Mapping[int, Relation],
             bindings: Sequence[Binding], question: Question, lexicon: Lexicon, limits: ChooseLimits,
             trace: list[dict]) -> tuple[tuple[Binding, ...], Understanding]:
    """The bindings after the model's picks of columns and values in the tables of phase 5, each through the one
    exit gate, and the reading with the measure and entity columns it chose."""
    by_filter = {(binding.part, binding.filter): binding for binding in bindings}
    parts = list(reading.parts)
    date_stems = {stem for word in lexicon.date_words for stem in _stems(word)}
    validator = _Validator(value_matcher(lexicon), limits, asker.counters, date_stems)
    gates = {index: _Gate(_Data(session, relation, limits), validator.rules, date_stems, limits.samples)
             for index, relation in tables.items()}
    # The columns the program's binding of each filter's words names in the chosen table, for the agreement.
    named: dict[tuple[int, int], list[str]] = {}
    for index, relation in tables.items():
        if relation.table is None:
            continue
        part = reading.parts[index - 1]
        for binding in _rebind(session, relation.table, lexicon, index, part, limits):
            key = (binding.part, binding.filter)
            named[key] = [item.column for item in binding.readings]
            today = by_filter.get(key)
            # A filter the program bound cleanly in another table stays there: D4 then goes back, as today, and a
            # question over two tables never becomes one over the chosen table (review 1, 29.11.2026). The program's
            # binding in the chosen table passes as without phase 6; the gate checks only the model's (review 4).
            if today is None or _clean_table(today) in (None, relation.name):
                by_filter[key] = binding
    offers = offer_columns(session, reading, tables, question, lexicon, limits)
    for index, offer in offers.items():
        trace[index - 1] |= _columns_trace(offer)
    picked, sent = asker.ask("p6", STAGE_COLUMNS, list(offers), lambda left: _render_columns(reading, offers, left),
                             _read_columns(offers), _PARTS_SCHEMA, limits.p6_max_tokens)
    for index, offer in offers.items():
        part_trace = trace[index - 1]
        picks = picked.get(index)
        if not isinstance(picks, _PartPicks):
            _no_picks(part_trace, "invalid" if sent else "skipped")
            _with_reply(part_trace, asker.replies.get(("p6", index)))
            continue
        if picks.bad:
            part_trace["bad_picks"] = list(picks.bad)
            _with_reply(part_trace, asker.replies.get(("p6", index)))
        gate = gates[index]
        data = gate.data
        roles: dict[str, str] = {}
        for role, pick, choices in (("measure", picks.measure, offer.measure), ("entity", picks.entity, offer.entity)):
            name, result = validator.column(pick, choices, data, text_only=role == "entity")
            name, result = validator.role_column(name, result, getattr(parts[index - 1], role), data)
            part_trace[role] |= {"chosen": name, "result": result} | _reason(pick, result)
            roles[f"{role}_column"] = name or ""
        parts[index - 1] = replace(parts[index - 1], **roles)
        for item, item_trace in zip(offer.filters, part_trace["filters"]):
            key = (index, item.filter)
            found = gate.found(item.condition, named.get(key) if offer.relation.table is not None else None)
            column_pick, value_pick = picks.filters.get(item.filter, (_Pick(NONE), _Pick(NONE)))
            column, column_result = validator.filter_column(column_pick, item, data, found)
            if _text_filter(item.condition) or value_pick.kind == BAD:
                value, exact, value_result = validator.value(value_pick, item, column, data)
            else:
                value, exact, value_result = None, False, "not_offered"
            item_trace["columns"] |= {"chosen": column, "result": column_result} | _reason(column_pick, column_result)
            item_trace["values"] |= {"chosen": _shown(value) if value is not None else None,
                                     "result": value_result} | _reason(value_pick, value_result)
            base = by_filter.get(key)
            made = _filter_binding(session, lexicon, data, index, item, column, value, exact, base, limits,
                                   validator.score)
            binding = gate(made, item.condition, found, base)
            if binding is not None:
                by_filter[key] = binding
            item_trace["binding"] = _used(binding)
    return tuple(by_filter[key] for key in sorted(by_filter)), replace(reading, parts=tuple(parts))


def choose_links(question: Question, session: SqlSession, reading: Understanding, bindings: Sequence[Binding],
                 lexicon: Lexicon, *, prompts: Prompts, server: ModelServer, budget: QuestionBudget,
                 room: Callable[[int], int | None], limits: ChooseLimits, rank: RankInputs, packing: PackingSettings,
                 log: RunLog | None = None, sleep: Callable[[float], None] | None = None) -> ChooseResult:
    """The reading and bindings after phases 5 and 6, with their counters and trace: per part from 1, "table" and,
    once phase 6 offered the part, "measure", "entity" and "filters"."""
    counters = ChooseCounters()
    asker = _Asker(question, prompts, server, budget, room, limits, packing, log, sleep or (lambda _s: None),
                   counters)
    trace: list[dict] = []
    reading, tables = _phase_5(asker, session, reading, question, rank, limits, trace)
    if not tables:
        return ChooseResult(reading, tuple(bindings), counters, trace)
    found, reading = _phase_6(asker, session, reading, tables, bindings, question, lexicon, limits, trace)
    return ChooseResult(reading, found, counters, trace)
