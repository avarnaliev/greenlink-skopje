"""The tables family (30.11.2026, experiment): the provider of the generic fact sheet (families/) for a question over
delimited text tables with documents. It reads the tables, finds what the question mentions, asks call A for the
analyses the model needs (a closed JSON grammar, checked and run read-only by tables.requests; at most one retry for the
rejected ones), and gives the facts: the analyses first, then the audit. Each fact says where it comes from (a row or the
header of a table, as the locator of its source).

With `tables_typed` (1.12.2026, experiment) the program does the work instead: it splits the question into parts, reads
what each part names (tables/query.py), decides its type (tables/classify.py) and computes the facts of that type
(tables/typed.py), the answer fact first. The recognised question is not a Menu, so the generic part takes its one-sheet
path with one call that words the answer; a part without a type leaves the question to the SQL route."""

import inspect
import re
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.answering.loop import question_text
from genai_skopje.answering.prompts import EMPTY
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Header, LocatorError, Row, format_locator
from genai_skopje.readers.dispatch import source_input
from genai_skopje.retrieval.guides import Guide, is_guide
from genai_skopje.tables.audit import audit_facts
from genai_skopje.tables.base import TableLimits, TableMentions, column_names
from genai_skopje.tables.classify import classify
from genai_skopje.tables.documents import documents_block
from genai_skopje.tables.glossary import build_glossary
from genai_skopje.tables.kinds import KIND_IDS, KIND_MENU, facts_of_kind
from genai_skopje.tables.load import LoadedTables, TablesError, _document, find_tables
from genai_skopje.tables.mentions import find_mentions
from genai_skopje.tables.query import read_query
from genai_skopje.tables.requests import execute, parse_requests, request_prompt
from genai_skopje.tables.sentences import with_sentence
from genai_skopje.tables.typed import typed_facts
from genai_skopje.tables.typedbase import PartQuery, TypedContext, asked_items

# Whether `classify` takes the previous part (a part with no type of its own and no new entities inherits its type).
_CLASSIFY_TAKES_PREVIOUS = "previous" in inspect.signature(classify).parameters

# What the facts of this family mean; given to the model with the facts.
NOTES = ("The files are tables. An empty cell is not zero. A row number is the 1-based number of a data record. "
         "Where a fact has two denominators, the one that counts missing cells as zero and the one that counts only "
         "the rows that are present are both given. A document may disagree with the tables: the tables are what the "
         "facts count.")
SCHEMA = {"type": "object",
          "properties": {"requests": {"type": "array", "items": {"type": "object"}}},
          "required": ["requests"]}
_RETRY = ("\n\nThese requests of yours were rejected, each with its reason:\n{rejected}\nThe other requests were "
          "accepted and their numbers are known. Write only the corrected requests (you may use a rejected id again; "
          "never an accepted one), or {{\"requests\": []}}.")
_REASON_CHARS = 300
# The longest cut line `\n[cut: shown N of M characters]` with ten digits for each number.
_CUT_LINE = len(f"\n[cut: shown {'9' * 10} of {'9' * 10} characters]")


def limits_of(cfg: AnsweringSettings) -> TableLimits:
    return TableLimits(max_list=cfg.tables_max_list, max_requests=cfg.tables_max_requests,
                       max_groups=cfg.tables_max_groups, small_sample=cfg.tables_small_sample)


def _docs_limits(limits: TableLimits, chars: int, docs: Sequence[tuple[str, str]]) -> TableLimits:
    """All the documents together within `chars`, each with an equal share of it (its header, its cut line and the
    newline between the documents included), so that every document gets a place when they do not all fit."""
    share = chars // max(len(docs), 1) - 1
    header = max((len(f"== {name} ==\n") for name, _ in docs), default=0)
    return replace(limits, max_doc_chars=max(share - header - _CUT_LINE, 1), max_docs_chars=chars)


def _id_of(rejection: str) -> str:
    return rejection.split(":", 1)[0].strip()


_REQUEST_ID = re.compile(r"\[(\w+)\]")


def _request_kind_of(fact: Fact, kinds: Mapping[str, str]) -> str:
    """"expression" for the fact of an expression request, else "analysis", by the kind of the request the fact
    carries the id of (a fact that names no known request: an expression when it reads no table)."""
    m = _REQUEST_ID.match(fact.name)
    kind = kinds.get(m[1]) if m else None
    if kind is None:
        return "analysis" if fact.refs else "expression"
    return "expression" if kind == "expression" else "analysis"


def _first(*lists: Sequence, cap: int) -> tuple:
    """The items of the lists in order, each once, at most `cap`."""
    return tuple(dict.fromkeys(item for items in lists for item in items))[:cap]


def _merge_mentions(part: TableMentions, whole: TableMentions, limits: TableLimits) -> TableMentions:
    """What the part names first, then the rest of the question's mentions, within the limits of find_mentions."""
    return TableMentions(_first(part.dates, whole.dates, cap=limits.max_mentions),
                         _first(part.keys, whole.keys, cap=limits.max_list),
                         _first(part.indexed, whole.indexed, cap=limits.max_mentions),
                         _first(part.numbers, whole.numbers, cap=limits.max_list))


def _notes_of(loaded: LoadedTables, cfg: AnsweringSettings, limits: TableLimits) -> str:
    """The conventions of the family and the documents, within their share of characters."""
    limit = _docs_limits(limits, cfg.tables_docs_max_chars, loaded.documents)
    documents = documents_block(loaded.documents, limit)
    return f"{NOTES}\n{documents}" if documents else NOTES


def _locate(loaded: LoadedTables, ref: RowRef) -> tuple[Source, str] | None:
    entry = loaded.files.get(ref.file)
    if entry is None:
        return None
    source, _ = entry
    try:
        return source, format_locator(Header() if ref.row is None else Row(ref.row))
    except LocatorError:
        return None


class _Recognized:
    def __init__(self, loaded: LoadedTables, question: Question, settings: RunSettings, limits: TableLimits,
                 mentions) -> None:
        self.loaded, self.question, self.settings, self.limits, self.mentions = (loaded, question, settings, limits,
                                                                                 mentions)
        cfg = settings.answering
        limit = _docs_limits(limits, cfg.tables_docs_max_chars, loaded.documents)
        documents = documents_block(loaded.documents, limit)
        self.notes = f"{NOTES}\n{documents}" if documents else NOTES
        self._part_analysis: dict[str, tuple[list[Fact], dict[str, str]]] = {}
        self._part_mentions: dict[str, TableMentions] = {}
        # Under v2 only the first part that makes call A may retry it: the later parts leave their calls to the answers.
        self._retry_left = True

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        analysis = self.analysis_facts(ask) if self.settings.answering.tables_requests else []
        return [with_sentence(fact) for fact in (*analysis, *audit_facts(self.loaded.tables, self.mentions,
                                                                         self.limits).facts)]

    # Skeleton v2: the menu of kinds and the facts of one kind for one part of the question.

    def kinds(self) -> tuple[Kind, ...]:
        return tuple(Kind(kind.id, kind.description) for kind in KIND_MENU)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """At most `limit` facts of one kind, most important first, each with its sentence. "analysis" and
        "expression" come from call A for this part (made once per part text); an audit kind gives first the facts
        about what the part itself names (its dates, keys, indexed rows), then those of the whole question."""
        if kind not in KIND_IDS or limit <= 0:
            return []
        if kind in ("analysis", "expression"):
            if not self.settings.answering.tables_requests:
                return []
            facts, kinds = self._call_a(ask, part)
            found = [fact for fact in facts if _request_kind_of(fact, kinds) == kind]
        else:
            found = facts_of_kind(kind, self.loaded.tables, self._mentions_of(part), self.limits)
        return [with_sentence(fact) for fact in found[:limit]]

    def _mentions_of(self, part: str) -> TableMentions:
        if part not in self._part_mentions:
            self._part_mentions[part] = _merge_mentions(find_mentions(part, self.loaded.tables, self.limits),
                                                        self.mentions, self.limits)
        return self._part_mentions[part]

    def _call_a(self, ask: FamilyAsk, part: str | None) -> tuple[list[Fact], dict[str, str]]:
        """The facts of call A and the kind ("aggregate" or "expression") of each request id; made once per part."""
        if part is None:
            return self._run_call_a(ask, None)
        key = " ".join(part.split())
        if key not in self._part_analysis:
            retry, self._retry_left = self._retry_left, False
            self._part_analysis[key] = self._run_call_a(ask, part, retry)
        return self._part_analysis[key]

    def analysis_facts(self, ask: FamilyAsk, part: str | None = None) -> list[Fact]:
        return self._call_a(ask, part)[0]

    def _run_call_a(self, ask: FamilyAsk, part: str | None, retry: bool = True) -> tuple[list[Fact], dict[str, str]]:
        cfg, tables = self.settings.answering, self.loaded.tables
        limit = _docs_limits(self.limits, cfg.tables_request_docs_chars, self.loaded.documents)
        documents = documents_block(self.loaded.documents, limit)
        prompt = ask.prompts.fill("tables_request", question=question_text(self.question),
                                  tables=request_prompt(tables, self.limits, part=part), documents=documents or EMPTY)
        system = ask.prompts.fill("tables_request_system")
        data = ask(system, prompt, SCHEMA, cfg.tables_request_max_tokens)
        if data is None:
            return [], {}
        requests, errors = parse_requests(json.dumps(data), self.limits)
        kinds = {item.id: item.kind for item in requests}
        facts, rejected = execute(requests, tables, self.limits)
        rejections = [*errors, *rejected]
        if not rejections or not retry or not cfg.tables_request_retry:
            return facts, kinds
        text = "\n".join(f"- {item[:_REASON_CHARS]}" for item in rejections[:self.limits.max_list])
        again = ask(system, prompt + _RETRY.format(rejected=text), SCHEMA, cfg.tables_request_max_tokens)
        if again is None:
            return facts, kinds
        refused = {_id_of(item) for item in rejected}
        accepted = [item for item in requests if item.id not in refused]
        extra, _ = parse_requests(json.dumps(again), self.limits)
        taken = {item.id for item in accepted}
        # The accepted requests run again with the new ones, so an expression may use their numbers.
        new = [item for item in extra if item.id not in taken]
        more, _ = execute([*accepted, *new], tables, self.limits)
        return more, {item.id: item.kind for item in (*accepted, *new)}

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        return _locate(self.loaded, ref)


_PART_PREFIX = re.compile(r"^Part \d+: ")
_ISO_DATES = re.compile(r"\d{4}-\d{2}-\d{2}(?:, \d{4}-\d{2}-\d{2})*")


def _answer_dates(facts: Sequence[Fact]) -> tuple[date, ...]:
    """The dates held by the value of the first answer fact that holds any (a list of ISO dates, or one date)."""
    for fact in facts:
        value = fact.value
        if isinstance(value, date):
            return (value,)
        if isinstance(value, str) and _ISO_DATES.fullmatch(value.strip()):
            return tuple(date.fromisoformat(item.strip()) for item in value.split(","))
    return ()


@dataclass(frozen=True)
class _TypedPart:
    text: str
    query: PartQuery
    type_id: str


class _TypedRecognized:
    """The typed-parts path: no `kinds` and no `facts_for`, so it is not a Menu and the generic part asks `facts` once.
    The facts are computed by the program alone; no call is made."""

    def __init__(self, loaded: LoadedTables, settings: RunSettings, limits: TableLimits, ctx: TypedContext,
                 parts: tuple[_TypedPart, ...]) -> None:
        self.loaded, self.settings, self.limits, self.ctx, self.parts = loaded, settings, limits, ctx, parts
        self.notes = _notes_of(loaded, settings.answering, limits)
        self._counts: list[int] = []
        self._facts: list[Fact] = []
        self._refs: list[bool] = []

    def compute(self) -> None:
        """Computes the facts of each part in order, once, at most tables_part_facts each, with their sentences; with two
        parts or more a sentence starts with `Part N: `. A date that the answer facts of a part hold goes to the next
        part as its `previous_dates`. Keeps the facts, their counts per part and whether each part has a fact with rows."""
        cfg = self.settings.answering
        found: list[Fact] = []
        self._counts, self._refs = [], []
        carried: tuple[date, ...] = ()
        for number, part in enumerate(self.parts, start=1):
            query = replace(part.query, previous_dates=carried) if carried else part.query
            facts = [with_sentence(fact) for fact in typed_facts(self.ctx, query, part.type_id, cfg.tables_part_facts)]
            carried = _answer_dates(facts[:cfg.tables_answer_facts])
            self._counts.append(len(facts))
            self._refs.append(any(fact.refs for fact in facts))
            found.extend(replace(fact, sentence=f"Part {number}: {fact.sentence}") if len(self.parts) > 1 else fact
                         for fact in facts)
        self._facts = found

    def parts_without_facts(self) -> bool:
        """True when a part that is not docs_only has no fact with rows behind it."""
        return any(part.type_id != "docs_only" and not has_refs for part, has_refs in zip(self.parts, self._refs))

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        """The facts computed at recognition (a new list)."""
        return list(self._facts)

    def program_answer(self, sheet) -> tuple[str, Sequence[int]] | None:
        """The answer composed by the program: for each part in order, the sentence of its first fact, and of its next
        facts (at most tables_answer_facts) when the part asks for several values; the indexes of those facts in the
        sheet. None when the setting is off, a part is docs_only (unless tables_program_answer_docs), or nothing is
        left to say: the model answers then."""
        cfg = self.settings.answering
        if not cfg.tables_program_answer:
            return None
        if not cfg.tables_program_answer_docs and any(part.type_id == "docs_only" for part in self.parts):
            return None
        sentences: list[str] = []
        indexes: list[int] = []
        start = 0
        for part, count in zip(self.parts, self._counts):
            wanted = min(asked_items(part.text), cfg.tables_answer_facts)
            for index in range(start, min(start + count, len(sheet.facts), start + wanted)):
                sentence = _PART_PREFIX.sub("", sheet.facts[index].sentence)
                if sentence and sentence not in sentences:
                    sentences.append(sentence)
                indexes.append(index)
            start += count
        return (" ".join(sentences), indexes) if sentences else None

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        return _locate(self.loaded, ref)


def _with_guides(loaded: LoadedTables, question: Question, sources: Mapping[str, Source], data_dir: Path,
                 guides: Sequence[Guide], settings: RunSettings, cache_dir: Path | None) -> LoadedTables:
    """The loaded tables with the text of the question's guide sources added to the documents, after the others and
    within the limit of documents; a guide that is not a text document, or cannot be read, is left out. The tables are
    never taken from a guide."""
    cfg = settings.answering
    given = {guide.source_id for guide in guides}
    documents = list(loaded.documents)
    for source_id in question.source_ids:
        source = sources.get(source_id)
        if source is None or len(documents) >= cfg.tables_max_tables:
            continue
        if source_id not in given and not is_guide(source, settings.retrieval):
            continue
        try:
            text = _document(source_input(data_dir, source, settings.readers, cache_dir), settings.readers,
                             cfg.tables_docs_max_chars)
        except (DataError, OSError):
            continue
        if text is not None and (source.original_file, text) not in documents:
            documents.append((source.original_file, text))
    return replace(loaded, documents=tuple(documents))


def _typed_recognized(question: Question, loaded: LoadedTables, settings: RunSettings,
                      limits: TableLimits) -> _TypedRecognized:
    cfg = settings.answering
    if cfg.tables_min_rows > 0 and max((len(loaded.tables.rows(stem)) for stem in loaded.tables.tables),
                                       default=0) < cfg.tables_min_rows:
        raise NotRecognized("small_tables")
    columns = sorted({name for stem in loaded.tables.tables for name in column_names(loaded.tables.rows(stem))})
    ctx = TypedContext(loaded.tables, loaded.documents, limits, build_glossary(loaded.documents, columns))
    if cfg.tables_min_documented_share > 0.0 and (
            not columns or sum(1 for name in columns if name in ctx.glossary) / len(columns)
            < cfg.tables_min_documented_share):
        raise NotRecognized("undocumented_tables")
    texts = split_parts(question.question, cfg.family_parts_max, cfg.family_abbreviations)
    queries = [read_query(text, question.question, question.context, ctx) for text in texts]
    # What the whole question names, so that a part with nothing of its own (the legend of a column asked in a later
    # part) can use it; and the dates of the part before, for a part that names none.
    whole_columns = tuple(dict.fromkeys(name for query in queries for name in (*query.columns, *query.measures)))
    whole_codes = tuple(dict.fromkeys(code for query in queries for code in query.codes))
    parts: list[_TypedPart] = []
    for text, query in zip(texts, queries):
        previous = parts[-1] if parts else None
        query = replace(query, question_columns=whole_columns, question_codes=whole_codes,
                        previous_dates=(previous.query.dates or previous.query.previous_dates) if previous else ())
        if _CLASSIFY_TAKES_PREVIOUS:
            type_id = classify(query, ctx, (previous.query, previous.type_id) if previous else None)
        else:
            type_id = classify(query, ctx)
        if type_id is None:
            raise NotRecognized("untyped_part")
        parts.append(_TypedPart(text, query, type_id))
    if not parts:
        raise NotRecognized("untyped_part")
    found = _TypedRecognized(loaded, settings, limits, ctx, tuple(parts))
    found.compute()
    if cfg.tables_require_part_facts and found.parts_without_facts():
        raise NotRecognized("part_without_facts")
    return found


class TablesProvider:
    name = "tables"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_tables

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | _TypedRecognized | None:
        cfg = settings.answering
        try:
            loaded = find_tables(question, sources, data_dir, settings.readers, settings.retrieval,
                                 max_file_bytes=cfg.tables_max_file_bytes, max_rows=cfg.tables_max_rows,
                                 max_tables=cfg.tables_max_tables, doc_chars=cfg.tables_docs_max_chars,
                                 cache_dir=cache_dir, skip_ids=frozenset(guide.source_id for guide in guides),
                                 text_only=cfg.tables_text_sources_only)
        except TablesError as error:
            raise NotRecognized(error.code) from error
        limits = limits_of(cfg)
        if cfg.tables_typed:
            loaded = _with_guides(loaded, question, sources, data_dir, guides, settings, cache_dir)
            return _typed_recognized(question, loaded, settings, limits)
        mentions = find_mentions(f"{question.question}\n{question.context}", loaded.tables, limits)
        return _Recognized(loaded, question, settings, limits, mentions)
