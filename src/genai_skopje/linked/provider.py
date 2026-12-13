"""The linked-tables family (F03, 30.11.2026, experiment): the provider of the generic fact sheet (families/). It
recognises a codebook with at least one CSV table whose columns are fields of the codebook (or a table of changes), and
answers part by part: the PROGRAM builds the conditions of a part (labels, flags, ranges, dates, windows, weekdays; see
`linked.extract`) and computes the standard battery of facts for them (`linked.battery`); the model only picks among two
or three labels the program could not decide between (`linked.choose`). It says where each fact comes from (a row of a
table, or a row of the codebook as the locator of its workbook or CSV). The older one-sheet path (`facts`) and the
request call (`linked.ask`) stay for a skeleton without a menu."""

from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from datetime import date
from functools import cached_property
from importlib import import_module
from pathlib import Path, PurePath

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.answering.loop import question_text
from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.codebook import codebook_facts
from genai_skopje.linked.dates import DateConvention, convention_from_text
from genai_skopje.linked.choose import (ChooseSettings, choose_labels, first_labels, open_ranges, order_candidates,
                                        top_tables)
from genai_skopje.linked.conditions import Conditions
from genai_skopje.linked.menu import (BATTERY_KINDS, CHANGES, COUNT_SHARE, DATE_TIME, LOOKUP, MENU, TWO_WAYS,
                                      changes_part_facts, data_convention, date_time_facts, dated_facts,
                                      facts_without_model, keyed_facts, kind_ids, lookup_part_facts, part_types,
                                      whole_table_facts, with_sentence, written_dates)
from genai_skopje.linked.load import LinkedError, LinkedLimits, LoadedLinked, find_linked
from genai_skopje.linked.relations import relation_facts, relations
from genai_skopje.linked.shorten import short_fact
from genai_skopje.linked.terms import TermMatch, TermSettings, match_terms, term_facts
from genai_skopje.locators import Header, LocatorError, Row, SheetRow, format_locator
from genai_skopje.readers.dispatch import read_source
from genai_skopje.retrieval.guides import Guide

NL = chr(10)
# The text of the documents of a question, kept for the next question with the same sources: key -> (text, notes).
_documents_cache: dict[tuple, tuple[str, tuple[str, ...]]] = {}
_DOCUMENTS_CACHE_SIZE = 8
# What the facts of this family mean; given to the model with the facts.
NOTES = ("The files are tables linked by key columns, with a codebook that gives the label of each code. Counted units "
         "differ: rows of a table and distinct keys are not the same number. Two ways to link the tables can give "
         "different numbers: say which way a number is by. A code means its label in the codebook, and a code whose "
         "label means no data, unknown or out of range is not a value. A share has two denominators: all rows, and "
         "only the rows with a known value; name the one you use. A fact that cannot be determined is not a zero. The facts "
         "of a part are already filtered as the part asks only for the kinds of the battery (counts, shares, sums and "
         "thresholds): the number of such a fact that names a label, a flag or a range is for that condition only, and "
         "the label stands next to its code; never use the number of all the rows of a table instead of a filtered "
         "number. The facts of an overview are for the whole table (in all), and those of dates, changes and lookups "
         "are filtered only as their sentence says.")


# The one fact of a part the program could not compute: no number, so that the notes of the generic layer apply and the
# sheet never looks like an answer (an overview or the ways between tables are not the answer to a part).
NOT_COMPUTED = Fact("count", "computation for this part", None, "", (), "no number",
                    "The program could not compute a number for this part from the tables, so there is no number to "
                    "give for it.")


def limits_of(cfg: AnsweringSettings) -> LinkedLimits:
    """The limits of one read, from the settings."""
    return LinkedLimits(cfg.linked_max_file_bytes, cfg.linked_max_rows, cfg.linked_codebook_csv_max_bytes,
                        cfg.linked_codebook_max_bytes, cfg.linked_min_codebook_entries)


def ask_settings(cfg: AnsweringSettings, cls: type):
    """The settings of the request call: each field of `cls` (the AskSettings of linked.ask) takes the value of the
    setting `linked_ask_<field>`, else `linked_<field>`, else keeps its default."""
    values = {}
    for item in fields(cls):
        for name in (f"linked_ask_{item.name}", f"linked_{item.name}"):
            if hasattr(cfg, name):
                values[item.name] = getattr(cfg, name)
                break
    return cls(**values)


def _all_guides(guides: Sequence[Guide]) -> str:
    return NL.join(chunk.piece.text for guide in guides for chunk in guide.chunks)


def _guide_text(text: str, limit: int) -> str:
    """The guide text of the question (its guides and documents), cut at `limit` characters."""
    return text[:limit].rstrip() or "(none)"


def _document_sources(question: Question, manifest: Mapping[str, Source], skip_ids: frozenset[str]) -> list[Source]:
    """The sources of the question that are documents: not a table (.csv), not a guide and not the codebook."""
    found = []
    for source_id in question.source_ids:
        source = manifest.get(source_id)
        if (source is not None and source_id not in skip_ids
                and PurePath(source.original_file).suffix.lower() != ".csv"):
            found.append(source)
    return found


def _read_document(data_dir: Path, source: Source, readers: ReaderSettings, cache_dir: Path | None, room: int) -> str:
    """The text of one document, read with the readers of the package, at most `room` characters (a little more)."""
    parts: list[str] = []
    size = 0
    for chunk in read_source(data_dir, source, readers, cache_dir):
        text = chunk.piece.text
        parts.append(text if chunk.piece.continued or not parts else NL + text)
        size += len(parts[-1])
        if size >= room:
            break
    return "".join(parts)


def documents_text(question: Question, manifest: Mapping[str, Source], data_dir: Path, readers: ReaderSettings,
                   cache_dir: Path | None, skip_ids: frozenset[str], limit: int) -> tuple[str, tuple[str, ...]]:
    """The text of the documents of the question (every source that is no table, guide or codebook; the project's
    readers: text, markdown, HTML, PDF, DOCX...) in the order of the question, cut at `limit` characters, and a note
    for each document that could not be read (it is skipped). Kept per sources, as the tables are."""
    sources = _document_sources(question, manifest, skip_ids)
    key = (str(Path(data_dir)), limit, tuple((source.source_id, source.sha256) for source in sources))
    if key not in _documents_cache:
        if len(_documents_cache) >= _DOCUMENTS_CACHE_SIZE:
            _documents_cache.pop(next(iter(_documents_cache)))
        texts: list[str] = []
        notes: list[str] = []
        size = 0
        for source in sources:
            if size >= limit:
                break
            try:
                text = _read_document(data_dir, source, readers, cache_dir, limit - size)
            except (DataError, OSError) as error:
                notes.append(f"{source.source_id}: the document could not be read ({type(error).__name__})")
                continue
            if text.strip():
                texts.append(text)
                size += len(text) + 1
        _documents_cache[key] = (NL.join(texts)[:limit], tuple(notes))
    return _documents_cache[key]


def _call_ask(ask: FamilyAsk, loaded: LoadedLinked, question: str, guide: str, matches: Sequence[TermMatch],
              convention, cfg: AnsweringSettings, **restrict) -> list[Fact] | None:
    """The facts of the optional call (linked.ask, written beside this module); imported here so that this module
    works before and without it. `restrict` (kinds, need_both) is given by the menu path only."""
    from genai_skopje.linked.ask import AskSettings, ask_facts, view_of
    return ask_facts(ask, view_of(loaded.tables, question, guide, matches), loaded.tables, loaded.codebook,
                     convention, ask_settings(cfg, AskSettings), **restrict)


class _Recognized:
    def __init__(self, loaded: LoadedLinked, question: Question, guides: Sequence[Guide], settings: RunSettings,
                 documents: str = "", document_notes: tuple[str, ...] = ()) -> None:
        self.loaded, self.question, self.guides, self.settings = loaded, question, guides, settings
        self.notes = NOTES
        self.document_notes = document_notes
        self._documents = documents
        # The conditions of a part, kept so that the kinds of one part (and its model choices) are made once.
        self._conditions_of: dict[str, Conditions] = {}
        self._types_of: dict[str, tuple[list[str], list[str], bool]] = {}
        self._typed_of: dict[str, tuple[str, list[Fact]] | None] = {}
        self._timed: set[str] = set()  # the parts of the type "missing" that also name a date, a window or a weekday

    @cached_property
    def guide(self) -> str:
        """The guide of the question: its guides, then its documents."""
        return NL.join(text for text in (_all_guides(self.guides), self._documents) if text)

    @cached_property
    def convention(self) -> DateConvention | None:
        """The date convention the guide names, else the one the dates of the tables show."""
        return convention_from_text(self.guide) or data_convention(self.loaded.tables)

    def _matches(self, question: str | None = None) -> list[TermMatch]:
        """The labels the question (or the given part of it) and its Context mention, for columns the tables have."""
        cfg = self.settings.answering
        text = f"{self.question.question if question is None else question}{NL}{self.question.context}"
        found = match_terms(text, self.loaded.codebook, list(self.loaded.tables.tables),
                            TermSettings(max_matches=cfg.linked_match_limit))
        return [match for match in found
                if (table := self.loaded.tables.table(match.table)) is not None and table.column(match.field) is not None]

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        cfg = self.settings.answering
        tables = self.loaded.tables
        found = [Fact("count", f"number of rows of table {name}", table.n_rows, "count", (RowRef(name),))
                 for name, table in tables.tables.items()]
        found += relation_facts(tables)
        matches = self._matches()
        found += term_facts(matches)
        listed = list(dict.fromkeys((match.table, match.field) for match in matches))[:cfg.linked_codebook_fields]
        for table, column in listed:
            found += codebook_facts(self.loaded.codebook, table, column, cfg.linked_codebook_codes)
        if cfg.linked_ask:
            found += self._asked(ask, matches) or []
        return found

    def _asked(self, ask: FamilyAsk, matches: list[TermMatch]) -> list[Fact] | None:
        cfg = self.settings.answering
        return _call_ask(ask, self.loaded, question_text(self.question),
                         _guide_text(self.guide, cfg.family_guide_max_chars), matches, self.convention, cfg)

    # Skeleton v2 (Menu): the kinds of facts and the facts of one kind for one part of the question.

    def kinds(self) -> Sequence[Kind]:
        return MENU

    def _conditions(self, part: str, ask: FamilyAsk) -> Conditions:
        """The conditions the program finds in the part, its Context and the guide. The model is called only when the
        program could not decide between two or three labels of one field (`linked.choose`, one call per group, the
        first label when it gives no usable letter); with `linked_ask` off the first label is taken."""
        if part not in self._conditions_of:
            from genai_skopje.linked.extract import extract_conditions
            context = self.question.context
            found = extract_conditions(part, context, self.guide, self.loaded.codebook,
                                       self.loaded.tables, self.convention)
            if found.ambiguous or open_ranges(found):
                # The first choice (and the order offered to the model): the field the documents name, then the field of
                # the top table, then the rest.
                found = order_candidates(found, self.guide, top_tables(self.loaded.tables))
                found = (choose_labels(ask, found, f"{part.strip()}{NL}{context}".strip(), ChooseSettings())
                         if self.settings.answering.linked_ask else first_labels(found))
            self._conditions_of[part] = found
        return self._conditions_of[part]

    def _label_of(self, variable: str, code: str) -> str | None:
        """The label of a code of the field named like the variable of a table of changes: the codebook of the field in
        any table that has it, else the codebook entry of the same name for every table."""
        for name in self.loaded.tables.tables:
            found = (self.loaded.tables.code_map(name, variable) or {}).get(code)
            if found:
                return found
        return self.loaded.codebook.codes("", variable).get(code)

    def _battery(self, kind: str, part: str, ask: FamilyAsk) -> list[Fact]:
        from genai_skopje.linked.battery import battery_facts
        cond = self._conditions(part, ask)
        if len(cond.dates) > 1:
            # One count per date, never one "or" count of all the dates.
            found = self._per_date(kind, part, cond, cond.dates)
        else:
            found = battery_facts(self.loaded.tables, cond, kind, self.guide, part=part,
                                  convention=self.convention)
        if found and kind == TWO_WAYS:
            found = found + relation_facts(self.loaded.tables)
        return found

    def _per_date(self, kind: str, part: str, cond: Conditions, days: Sequence[date]) -> list[Fact]:
        """The facts of the battery for each date alone (the other conditions of the part kept), each fact naming its
        date as the part wrote it and how it was read (`menu.dated_facts`)."""
        from genai_skopje.linked.battery import battery_facts
        written = written_dates(f"{part}{NL}{self.question.context}{NL}{self.guide}", self.convention)
        plain = not (cond.labels or cond.flags or cond.ranges)
        found: list[Fact] = []
        for day in dict.fromkeys(days):
            one = cond if cond.dates == (day,) else replace(cond, dates=(day,))
            if kind == DATE_TIME and plain:
                facts = date_time_facts(self.loaded.tables, [day], (), frozenset(), self.convention)
            else:
                facts = battery_facts(self.loaded.tables, one, COUNT_SHARE if kind == DATE_TIME else kind, self.guide,
                                      part=part, convention=self.convention)
            found += dated_facts(facts, day, written.get(day, ""), self.convention)
        if kind == DATE_TIME and plain and (cond.windows or cond.weekdays):
            found += date_time_facts(self.loaded.tables, [], cond.windows, cond.weekdays, self.convention)
        return found

    def _types(self, part: str, ask: FamilyAsk) -> tuple[list[str], list[str], bool]:
        """The type of the part by the program (`menu.part_types`), once per part."""
        if part not in self._types_of:
            # The words of the PART only: a word of the Context ("calendar") must not decide the type of every part.
            self._types_of[part] = part_types(part, self._conditions(part, ask), self.loaded.tables,
                                              self.loaded.changes, codebook=self.loaded.codebook)
        return self._types_of[part]

    def _two_ways(self, part: str, ask: FamilyAsk) -> list[Fact]:
        """The facts of two ways; when they give no number (one table, no condition) the count_share facts of the part,
        else the whole table, with a first fact that says plainly why two ways cannot be compared."""
        found = self._battery(TWO_WAYS, part, ask)
        if any(fact.value is not None for fact in found):
            return found
        cond = self._conditions(part, ask)
        tables = self.loaded.tables
        reason = ("the data has one table" if len(tables.tables) < 2 else
                  "the part names no condition" if cond.empty() else "no number could be computed by the two ways")
        said = Fact("count", "comparison of two ways", None, "", (), f"not possible: {reason}",
                    f"A comparison of two ways to link the tables is not possible here ({reason}); the numbers it "
                    "can give follow.")
        rest = [fact for fact in self._battery(COUNT_SHARE, part, ask) if fact.value is not None]
        if not rest and cond.empty():
            rest = whole_table_facts(tables)
        return [said, *rest]

    def _facts_of(self, kind: str, part: str, ask: FamilyAsk, text: str) -> list[Fact] | None:
        """The facts of one kind for the part, before the sentences; None for a kind with no case."""
        tables = self.loaded.tables
        convention = self.convention
        own = facts_without_model(kind, text, tables, self.loaded.codebook, convention, part=part)
        if own is not None:
            return own
        if kind == TWO_WAYS:
            return self._two_ways(part, ask)
        if kind in BATTERY_KINDS:
            return self._battery(kind, part, ask)
        cond = self._conditions(part, ask)
        keys = getattr(cond, "keys", ())
        if kind == DATE_TIME:
            if cond.dates:
                return self._per_date(kind, part, cond, cond.dates)
            if cond.labels or cond.flags or cond.ranges:
                # The dates, windows and weekdays are row filters beside the labels, flags and ranges of the part: the
                # battery applies all of them together; the date tools alone would leave the others out.
                return self._battery("count_share", part, ask)
            return date_time_facts(tables, cond.dates, cond.windows, cond.weekdays, convention)
        if kind == CHANGES:
            changed = [key for key in keys if key[0] in self.loaded.changes]
            if changed:
                return keyed_facts(tables, self.loaded.changes, changed, convention, self._label_of)
            return changes_part_facts(tables, self.loaded.changes, text, convention, label_of=self._label_of,
                                      cond=cond)
        if kind == LOOKUP:
            plain = [key for key in keys if key[0] not in self.loaded.changes]
            if plain:
                return keyed_facts(tables, {}, plain, convention)
            return lookup_part_facts(tables, text, skip=tuple(self.loaded.changes))
        return []

    def _typed(self, part: str) -> tuple[str, list[Fact]] | None:
        """The type of the part and the facts of that type (`linked.params`, `linked.typed`), once per part; None when
        the modules are not there or the part has no recognised type (the general battery then answers alone)."""
        if part not in self._typed_of:
            self._typed_of[part] = self._typed_facts(part)
        return self._typed_of[part]

    def _typed_facts(self, part: str) -> tuple[str, list[Fact]] | None:
        try:
            from genai_skopje.linked.params import TYPES, params_of
            typed = import_module("genai_skopje.linked.typed")
        except ImportError:
            return None
        tables, codebook, convention = self.loaded.tables, self.loaded.codebook, self.convention
        context = self.question.context
        found = relations(tables)
        params = params_of(part, context, self.guide, tables, codebook, found, convention)
        if params.type not in TYPES:
            return None
        if params.type == "guide":
            return params.type, []
        if params.type == "missing":
            if params.dates or params.windows or params.weekdays:
                self._timed.add(part)
            return params.type, facts_without_model("absent", f"{part}{NL}{context}", tables, codebook, convention,
                                                    part=part) or []
        return params.type, list(typed.facts_of(tables, codebook, params, found, convention, part))

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """At most `limit` facts for the part, each with a sentence (`_menu_facts`); with `linked_short_sentences` on,
        every sentence is cut to its leading statement of at most `linked_sentence_max_chars` (`linked.shorten`)."""
        found = self._menu_facts(kind, part, ask, limit)
        cfg = self.settings.answering
        if not cfg.linked_short_sentences:
            return found
        return [short_fact(fact, cfg.linked_sentence_max_chars) for fact in found]

    def _menu_facts(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """At most `limit` facts for the part, each with a sentence. A part whose type the program recognised
        (`linked.params`) gets the facts of that type FIRST (`linked.typed`; the kind the model picked is ignored for
        them), then those of the general path below while room is left; a part of the type "guide" gets none (the guide
        answers); a part with no recognised type gets the general path alone."""
        if limit < 1 or kind not in kind_ids():
            return []
        typed = self._typed(part)
        if typed is None:
            return self._general_facts(kind, part, ask, limit)
        if typed[0] == "guide":
            return []
        if typed[0] == "missing" and part in self._timed:
            # a number can be computed for the part (a date, a window, a weekday): it comes before what is missing, and
            # the missing facts keep their room
            computed = [fact for fact in self._general_facts(DATE_TIME, part, ask, limit) if fact.name != NOT_COMPUTED.name]
            typed = (typed[0], [*computed[:max(0, limit - len(typed[1]))], *typed[1]])
        once: dict[tuple, Fact] = {}  # repeats leave before the cut and before the room is counted
        for fact in (with_sentence(self._typed_placed(fact)) for fact in typed[1]):
            once.setdefault((fact.name, fact.value, fact.sentence), fact)
        first = list(once.values())
        if len(first) < limit:  # the typed facts stay first; the general ones only fill the room left
            for fact in self._general_facts(kind, part, ask, limit):
                if not first or fact.name != NOT_COMPUTED.name:
                    once.setdefault((fact.name, fact.value, fact.sentence), fact)
        return list(once.values())[:limit]

    def _typed_placed(self, fact: Fact) -> Fact:
        """A typed fact with no number and no place gets the tables as its place."""
        if fact.value is not None or fact.refs:
            return fact
        return replace(fact, refs=tuple(RowRef(name) for name in self.loaded.tables.tables))

    def _general_facts(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        """At most `limit` facts for the part, each with a sentence. The PROGRAM decides the type of the part from its
        words and conditions (`menu.part_types`); the kind the model picked is only a hint: the facts of the clear
        types come first, then those of the model's kind, then the weak type (count_share) unless the model's kind is a battery kind, each kind once. A part
        with no type and a word of the guide gets no facts (the guide answers). The battery gives the counts, shares,
        sums and thresholds (the ways between the tables follow for two ways), `dates` the dates and windows, the
        table of changes and the row of a key found in the part, the overview, what the sources do not contain and the
        weekday check. The model is called only for the choice among labels the program could not decide between."""
        text = f"{part}{NL}{self.question.context}"
        clear, weak, guide_only = self._types(part, ask)
        if guide_only and kind in (*BATTERY_KINDS, LOOKUP, CHANGES, DATE_TIME):
            return []
        found: list[Fact] = []
        own = None
        # The battery kinds and the date kind (it runs the battery for labels, flags and ranges too) already hold the weak type.
        covered = kind in BATTERY_KINDS or DATE_TIME in (kind, *clear)
        for each in dict.fromkeys([*clear, kind, *([] if covered else weak)]):
            facts = self._facts_of(each, part, ask, text)
            if each == kind:
                own = facts_without_model(kind, text, self.loaded.tables, self.loaded.codebook, self.convention,
                                          part=part)
            found += facts or []
        if kind == COUNT_SHARE and (not clear and self._conditions(part, ask).empty()
                                    or not any(fact.value is not None for fact in found)):
            # No condition and no clear type, or conditions that no table could take (the battery gave no number): the
            # count of the whole top table, said "in all", is the first fact.
            found = list(dict.fromkeys([*self._whole(), *found]))
        if not found and own is None:
            found = [NOT_COMPUTED]
        return [with_sentence(self._placed(fact, kind, part, ask)) for fact in list(dict.fromkeys(found))[:limit]]

    def _whole(self) -> list[Fact]:
        """The facts of the whole tables, the row count of the first top table that takes part in a relation first (a
        table with no link to another one is not the table of the records)."""
        tables = self.loaded.tables
        found = whole_table_facts(tables)
        linked = {name for relation in relations(tables) for name in (relation.a, relation.b)}
        top = next((name for name in top_tables(tables) if name in linked), None)
        first = [fact for fact in found if top and fact.name == f"number of rows of table {top}"]
        return first + [fact for fact in found if fact not in first]

    def _placed(self, fact: Fact, kind: str, part: str, ask: FamilyAsk) -> Fact:
        """A fact without a number and without a place gets one: the codebook row of each label the part names, the
        column of each label and range in the tables that have it, else the tables as a whole."""
        if fact.value is not None or fact.refs:
            return fact
        tables = self.loaded.tables
        cond = (self._conditions(part, ask) if kind in BATTERY_KINDS or kind in (DATE_TIME, CHANGES)
                else Conditions())
        refs: list[RowRef] = []
        for pick in (*cond.labels, *cond.excludes):
            if pick.ref is not None:
                refs.append(pick.ref)
            refs += self._column_refs(pick.field, pick.table)
        for item in cond.ranges:
            refs += self._column_refs(item.column)
        for name in cond.flags:
            refs += self._column_refs(name)
        refs = list(dict.fromkeys(refs)) or [RowRef(name) for name in tables.tables]
        return replace(fact, refs=tuple(refs))

    def _column_refs(self, column: str, table: str = "") -> list[RowRef]:
        """The header places of the column in the table (every table that has it when `table` is "")."""
        if not column:
            return []
        return [RowRef(name, None, column) for name, found in self.loaded.tables.tables.items()
                if (not table or name == table.strip().lower()) and found.column(column) is not None]

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        """A row (or the header) of a table, or a row of the codebook ("stem:sheet", the sheet's row number)."""
        source = self.loaded.files.get(ref.file)
        if source is not None:
            return self._place(source, Header() if ref.row is None else Row(ref.row))
        stem = self.loaded.codebook.source
        if ref.file != stem and not ref.file.startswith(f"{stem}:"):
            return None
        book = self.loaded.codebook_source
        if ref.row is None:
            return self._place(book, Header())
        if ref.file == stem:  # a CSV codebook: its rows are numbered as the table reader does, the header is row 0
            return self._place(book, Header() if ref.row <= 0 else Row(ref.row))
        return self._place(book, SheetRow(ref.file[len(stem) + 1:], ref.row))

    @staticmethod
    def _place(source: Source, locator) -> tuple[Source, str] | None:
        try:
            return source, format_locator(locator)
        except LocatorError:
            return None


class LinkedProvider:
    name = "linked"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_linked

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        try:
            loaded = find_linked(question, sources, data_dir, settings.readers, settings.retrieval,
                                 limits_of(settings.answering), cache_dir,
                                 skip_ids=frozenset(guide.source_id for guide in guides))
        except LinkedError as error:
            raise NotRecognized(error.code) from error
        skip = frozenset(guide.source_id for guide in guides) | {loaded.codebook_source.source_id}
        text, notes = documents_text(question, sources, data_dir, settings.readers, cache_dir, skip,
                                     settings.answering.linked_documents_max_chars)
        return _Recognized(loaded, question, guides, settings, text, notes)
