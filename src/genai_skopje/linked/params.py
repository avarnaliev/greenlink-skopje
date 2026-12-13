"""What a part asks, resolved by the program to tables, columns and codes: the parameters of the typed functions
(F03 part 10, 1.12.2026, experiment). `params_of` decides the TYPE of a part from its words and the data, then builds
the conditions in the order top table (area), counted table, linked tables; the model never writes them. The words
are `ParamSettings`; nothing here knows a name, code or value of a particular data set. The type is "" when nothing is
recognised: the caller then falls back to the general reader.
"""
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.changes import guess_change_columns
from genai_skopje.linked.codebook import Codebook
from genai_skopje.linked.codes import canonical_code
from genai_skopje.linked.conditions import Conditions, LabelPick
from genai_skopje.linked.dates import DateConvention, Window, weekday_of_label
from genai_skopje.linked.extract import (ExtractSettings, _column_names, _guide_sentences, _is_coded, _is_flag, _is_numeric,
                                         _key_column, _negations, _singular, _spaced, _tokens, _words_of,
                                         extract_conditions)
from genai_skopje.linked.menu import TypeSettings, missing_nouns, written_dates
from genai_skopje.linked.relations import Relation
from genai_skopje.linked.relations import relations as _relations_of
from genai_skopje.linked.table import TableSet
from genai_skopje.linked.terms import norm_words


@dataclass(frozen=True)
class Cond:
    """One condition on one column of one table: `op` is "in" (codes/values), "not_in", or a numeric range with
    `low`/`high` (None open) and inclusivity; `label` is the text for sentences ("grp = Left (code 1)")."""
    table: str
    column: str
    op: str
    values: tuple[str, ...] = ()
    low: float | None = None
    high: float | None = None
    low_inclusive: bool = True
    high_inclusive: bool = False
    label: str = ""
    refs: tuple[RowRef, ...] = ()


@dataclass(frozen=True)
class PartParams:
    """What a part asks, resolved to tables and columns by the program (never by the model)."""
    type: str                                  # one of TYPES
    unit: str = ""                             # the counted table (from the part's unit noun), else the top table
    top: str = ""                              # the table whose key is the short way (the "event" table)
    area: tuple[Cond, ...] = ()                # conditions on the top table (coded fields of the top table)
    conds: tuple[Cond, ...] = ()               # conditions on the unit table or on linked tables
    groups: tuple[tuple[Cond, ...], ...] = ()  # alternatives: one battery per group (two labels of one field, or a
                                               # label found in two columns: a fact set per column, named)
    excluded: tuple[Cond, ...] = ()            # rows the guide/part excludes (from a sum, or as "non-X")
    estimated: Cond | None = None              # the label a summed column estimates (the "recorded" count)
    sum_column: tuple[str, str] | None = None  # (table, column)
    windows: tuple[Window, ...] = ()
    weekdays: frozenset[int] = frozenset()
    dates: tuple[tuple[str, date], ...] = ()   # (as written, meaning)
    keys: tuple[tuple[str, str, str], ...] = ()
    code: tuple[str, str, str] | None = None   # (table, field, code) asked about by name ("<field> N")
    notes: tuple[str, ...] = ()
    # What the one counting computation (type "count") or the one time computation (type "time") is asked besides:
    share: bool = False                        # the share of a label among the rows, with both denominators
    two_ways: bool = False                     # the rows by the short way and by the long way, and their difference
    weekday_check: bool = False                # the weekday code against the weekday of the calendar date


TYPES = ("count", "sum", "time", "lookup", "changes", "code_meaning", "whole_table", "missing", "guide")


def _extract_settings() -> ExtractSettings:
    """The reader's settings with every key wanted (the record id in each table and each sub-record number) and a
    column written "<word> reference" a key column."""
    base = ExtractSettings()
    return replace(base, max_keys=40, key_words=(*base.key_words, "reference"))


@dataclass(frozen=True)
class ParamSettings:
    """General English words (single, lower case, whole words) by which the program decides the type of a part."""
    types: TypeSettings = field(default_factory=TypeSettings)
    # Every key of a lookup is wanted: the record id in each table and each sub-record number.
    extract: ExtractSettings = field(default_factory=lambda: _extract_settings())
    # Words that ask for a number ("mean" is no such word: it asks for a meaning).
    count_words: tuple[str, ...] = ("many", "number", "count", "total", "sum", "average")
    share_words: tuple[str, ...] = ("share", "percentage", "percent", "proportion", "fraction", "ratio", "rate")
    # What stands before the counted noun, what may follow a counted noun, and what joins two counted nouns.
    count_lead: tuple[tuple[str, ...], ...] = (
        ("how", "many"), ("number", "of"), ("count", "of"), ("count",), ("share", "of"), ("percentage", "of"),
        ("percent", "of"), ("proportion", "of"), ("fraction", "of"), ("ratio", "of"), ("among",))
    count_tail: tuple[str, ...] = ("records", "rows", "entries", "were", "are", "was", "have", "has", "had")
    noun_joiners: tuple[str, ...] = ("and", "or", "versus", "vs")
    noun_stops: tuple[str, ...] = (
        "and", "or", "in", "on", "at", "for", "with", "by", "who", "which", "that", "where", "when", "from", "to",
        "during", "between", "than", "while", "if", "of", "versus", "vs", "were", "are", "was", "is", "had", "have")
    # A demonstrative word before the counted noun is no part of the phrase.
    noun_skip: tuple[str, ...] = ("that", "this", "these", "those")
    # The most words between a lead and the counted noun.
    noun_reach: int = 6
    # A note word: "plus" asks for the sum plus the excluded count.
    plus_words: tuple[str, ...] = ("plus",)
    # A linked table written with one of these ("<table> records") and holding a condition is the group counted by the
    # long way.
    record_words: tuple[str, ...] = ("records", "rows", "entries")
    # At least this many of the labels of a coded column are weekday names for the column to be a weekday column.
    weekday_labels: int = 2
    # A guide sentence with one of these words defines a scenario (a window, weekdays, a range); a part names it by at
    # least `scenario_shared` of its content words.
    scenario_words: tuple[str, ...] = ("scenario",)
    group_words: tuple[str, ...] = ("group", "groups", "population", "populations")
    scenario_shared: int = 2
    # When the guide holds exactly ONE scenario sentence, a part that names a group takes it with ONE shared word. Off
    # until decided.
    one_scenario_one_word: bool = False


def _spoken(text: str) -> str:
    return f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "


def _has(spoken: str, words: Sequence[str]) -> bool:
    return any(f" {word} " in spoken or f" {word}s " in spoken for word in words)


def _name_tokens(name: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", name.lower().replace("_", " ")))


def _table_words(ts: TableSet) -> dict[str, tuple[str, ...]]:
    """The words by which each table is told from the others: its name words without the words every name starts
    with and the words every name ends with (a name never loses all of its words)."""
    names = {name: _name_tokens(name) for name in ts.tables}
    if len(names) < 2:
        return names
    lengths = [len(words) for words in names.values()]
    first = list(names.values())[0]
    head = 0
    while (head < min(lengths) - 1 and all(words[head] == first[head] for words in names.values())):
        head += 1
    tail = 0
    while (tail < min(lengths) - head - 1
           and all(words[-1 - tail] == first[-1 - tail] for words in names.values())):
        tail += 1
    return {name: words[head:len(words) - tail] for name, words in names.items()}


def _plural_of(word: str) -> tuple[str, ...]:
    return (word, word + "s", word + "es", *((word[:-1] + "ies",) if word.endswith("y") else ()))


def _noun_table(tokens: Sequence[str], at: int, ts: TableSet) -> tuple[str, int] | None:
    """The table whose name (singular or plural) is written at `tokens[at:]`: (table, number of tokens)."""
    own = _table_words(ts)
    for name in sorted(ts.tables, key=lambda n: (-len(own[n]), n)):
        words = own[name]
        chunk = list(tokens[at:at + len(words)])
        if not words or len(chunk) != len(words):
            continue
        if chunk[:-1] == list(words[:-1]) and chunk[-1] in _plural_of(words[-1]):
            return name, len(words)
    return None


def _phrase_unit(tokens: Sequence[str], start: int, ts: TableSet, settings: ParamSettings) -> tuple[str, int] | None:
    """The head noun of the noun phrase that starts at `start`: the LAST table name inside it. (table, end)."""
    found = None
    while start < len(tokens) and tokens[start] in settings.noun_skip:
        start += 1
    end = i = start
    while i < len(tokens) and i - start < settings.noun_reach and tokens[i] not in settings.noun_stops:
        hit = _noun_table(tokens, i, ts)
        if hit:
            found, i = hit[0], i + hit[1]
            end = i
        else:
            i += 1
    return (found, end) if found else None


def counted_tables(part: str, ts: TableSet, settings: ParamSettings = ParamSettings()) -> list[str]:
    """The tables the part counts, in the order written: the noun after a counting lead ("how many <noun>"; a second
    noun after a joiner), else a noun followed by a record or verb word ("<noun> records", "<noun> were")."""
    tokens = re.findall(r"[a-z0-9]+", part.lower())
    found: list[str] = []
    for i in range(len(tokens)):
        for lead in settings.count_lead:
            if tuple(tokens[i:i + len(lead)]) != lead:
                continue
            hit = _phrase_unit(tokens, i + len(lead), ts, settings)
            if hit:
                found.append(hit[0])
                after = hit[1]
                if after < len(tokens) and tokens[after] in settings.noun_joiners:
                    second = _phrase_unit(tokens, after + 1, ts, settings)
                    if second:
                        found.append(second[0])
            break
    if not found:
        for i in range(len(tokens)):
            hit = _noun_table(tokens, i, ts)
            if hit and i + hit[1] < len(tokens) and tokens[i + hit[1]] in settings.count_tail:
                found.append(hit[0])
    return list(dict.fromkeys(found))


def _first_phrase_has_no_table(part: str, ts: TableSet, settings: ParamSettings) -> bool:
    """Whether the first counting lead of the part is followed by a noun phrase that names no table and ends with a
    record word ("how many <words> records"): the part counts records of a table it does not name."""
    tokens = re.findall(r"[a-z0-9]+", part.lower())
    for i in range(len(tokens)):
        for lead in settings.count_lead:
            if tuple(tokens[i:i + len(lead)]) != lead:
                continue
            start = i + len(lead)
            while start < len(tokens) and tokens[start] in settings.noun_skip:
                start += 1
            end = start
            while end < len(tokens) and end - start < settings.noun_reach and tokens[end] not in settings.noun_stops:
                end += 1
            phrase = tokens[start:end]
            return bool(phrase) and phrase[-1] in settings.record_words and _phrase_unit(tokens, start, ts, settings) is None
    return False


def _ways(rels: Sequence[Relation]) -> list[tuple[str, ...]]:
    return sorted({way for relation in rels for way in relation.ways}, key=lambda way: (len(way), way))


def _top_of(ts: TableSet, rels: Sequence[Relation]) -> str:
    """The table whose key is the shortest way (unique on it) and that takes part in a relation, else the first
    table by name; "" for no table."""
    ways = _ways(rels)
    linked = {name for relation in rels for name in (relation.a, relation.b)}
    if ways:
        for name in sorted(ts.tables):
            counts = ts.tables[name].key_counts(ways[0])
            if name in linked and counts and sum(counts.values()) == len(counts):
                return name
    return sorted(ts.tables)[0] if ts.tables else ""


def _mentioned(words: Sequence[str], spoken: str) -> bool:
    head = " ".join(words[:-1])
    return bool(words) and any(f" {head} {plural} ".replace("  ", " ") in spoken for plural in _plural_of(words[-1]))


def _holders(ts: TableSet, column: str) -> list[str]:
    return [name for name in sorted(ts.tables) if ts.tables[name].column(column) is not None]


def _named_in(documents: str, column: str) -> bool:
    """Whether every word of the column's name is written in the documents (the Context and the guide)."""
    words = set(_words_of(column))
    return bool(words) and words <= {t[0] for t in _tokens(documents.lower())}


def _label(column: str, label: str, codes: Sequence[str], negated: bool = False) -> str:
    plural = "codes" if len(codes) > 1 else "code"
    return f"{column} {'is not' if negated else '='} {label} ({plural} {', '.join(codes)})"


def _cond_of(pick: LabelPick, table: str, op: str = "in") -> Cond:
    return Cond(table, pick.field, op, tuple(pick.codes), label=_label(pick.field, pick.label, pick.codes, op == "not_in"),
                refs=(pick.ref,) if pick.ref is not None else ())


def _or_joined(text: str, picks: Sequence[LabelPick]) -> bool:
    """Whether the part writes the labels one right after the other with "or" (the last word) between them."""
    lower = norm_words(text)
    spots = sorted((lower.find(norm_words(p.label)), norm_words(p.label)) for p in picks)
    if any(at < 0 for at, _ in spots):
        return False
    for (at, label), (next_at, _) in zip(spots, spots[1:]):
        between = lower[at + len(label):next_at].split()
        if not between or between[-1] != "or":
            return False
    return True


def _merged(picks: Sequence[LabelPick]) -> LabelPick:
    codes = tuple(dict.fromkeys(code for p in picks for code in p.codes))
    return LabelPick(picks[0].table, picks[0].field, codes, " or ".join(p.label for p in picks), picks[0].ref)


def _weekday_coded(ts: TableSet, settings: ParamSettings) -> bool:
    return any(sum(weekday_of_label(label) is not None for label in codes.values()) >= settings.weekday_labels
               for codes in ts.codes.values())


def _amount_columns(ts: TableSet, ways: Sequence[tuple[str, ...]], settings: ParamSettings) -> list[tuple[str, str]]:
    """(table, column) of the numeric columns that are amounts: no key, no way, no flag, no coded field."""
    skip = {column for way in ways for column in way}
    found = []
    for table_name in sorted(ts.tables):
        table = ts.tables[table_name]
        for column in table.columns:
            if (column in skip or _key_column(column, settings.extract) or _is_flag(table, column)
                    or not _is_numeric(table, column, settings.extract)
                    or _is_coded(ts, table_name, column, settings.extract)):
                continue
            found.append((table_name, column))
    return found


def _hits(column: str, words: set[str], generic: set[str]) -> int:
    """The words of the column's name found in `words`; a name of only generic words ("estimated total") counts only
    when every one of them is there."""
    own = set(_words_of(column))
    if own <= generic:
        return len(own) if own <= words else 0
    return len((own - generic) & words)


def _codes_named(part: str, ts: TableSet, settings: ParamSettings) -> list[tuple[str, str, str]]:
    """(table, field, code) of a coded field written with a value: "<field words> [code|value] <value>"."""
    lower = part.lower()
    value_words = "|".join(re.escape(w) for w in settings.extract.value_words)
    found: list[tuple[str, str, str]] = []
    for table_name in sorted(ts.tables):
        for column in ts.tables[table_name].columns:
            words = _words_of(column)
            if not words or not ts.code_map(table_name, column):
                continue
            body = r"[\s_]+".join(re.escape(w) + "s?" for w in words)
            for match in re.finditer(rf"(?<![a-z0-9_]){body}\s+(?:(?:{value_words})\s+)?([a-z0-9][a-z0-9.+-]*)", lower):
                item = (table_name, column, canonical_code(match[1].rstrip(".")))
                if item not in found:
                    found.append(item)
    return found


def _estimate_label(ts: TableSet, column: str, excluded: Sequence[Cond], table_name: str = "") -> Cond | None:
    """A label of a coded field whose content words are all words of the summed column's name: the label the column
    estimates (the longest such label; none of the excluded ones). A field of the summed column's own table first."""
    if table_name:
        own = _estimate_label(replace(ts, codes={k: v for k, v in ts.codes.items() if k[0] == table_name}), column,
                              excluded)
        if own is not None:
            return own
    name_words = set(_words_of(column))
    best: tuple[int, Cond] | None = None
    for (table, field_name), codes in sorted(ts.codes.items()):
        for code, label in sorted(codes.items()):
            if code in ts.missing_codes(table, field_name):
                continue
            words = {t[0] for t in _tokens(norm_words(label))}
            if not words or not words <= name_words:
                continue
            if any(e.table == table and e.column == field_name and code in e.values for e in excluded):
                continue
            if best is None or len(words) > best[0]:
                best = (len(words), Cond(table, field_name, "in", (code,), label=_label(field_name, label, (code,))))
    return best[1] if best else None


def _label_name(item: Cond) -> str:
    """The label a condition's text names ("grp = Left (code 1)" gives "left"), "" when it names none."""
    match = re.search(r"(?:=|is not) (.+) \(codes? ", item.label)
    return match[1].lower() if match else ""


def _is_excluded(item: Cond, excluded: Sequence[Cond]) -> bool:
    """Whether the guide excludes the condition: the same code of the same column, or the same label of any column."""
    name = _label_name(item)
    return any((e.table == item.table and e.column == item.column and set(e.values) & set(item.values))
               or (name and name == _label_name(e)) for e in excluded)


def _two_ways_by_data(ts: TableSet, rels: Sequence[Relation], ways: Sequence[tuple[str, ...]], unit: str,
                      conds: Sequence[Cond], area: Sequence[Cond]) -> bool:
    """Two ways decided from the data: a condition is on a table B that is not the counted table A, A and B both have
    the longest way as columns, and the relation of A and B has two ways or more."""
    if not ways or not unit:
        return False
    long = ways[-1]
    pairs = {(r.a, r.b): r.ways for r in rels}
    for item in (*conds, *area):
        other = item.table
        if other == unit or not ts.tables[unit].has_columns(long) or not ts.tables[other].has_columns(long):
            continue
        if len(pairs.get((min(unit, other), max(unit, other)), ())) >= 2:
            return True
    return False


def _content_words(text: str, ts: TableSet, settings: ExtractSettings) -> set[str]:
    """The content words of `text` (singular): not short, no stop word, no word of a table or column name."""
    stops = {w.lower() for w in settings.terms.stop_words} | set(settings.guide_ignored_words)
    names = {w for table in ts.tables for w in _words_of(table)} | {w for n in _column_names(ts) for w in _words_of(n)}
    return {_singular(w) for w in re.findall(r"[a-z0-9]+", text.lower())
            if len(w) >= settings.guide_min_word and w not in stops and _singular(w) not in names}


def _scenario_of(part: str, guide: str, codebook: Codebook, ts: TableSet, convention: DateConvention | None,
                 settings: ParamSettings) -> Conditions | None:
    """The conditions of the guide sentence that defines a scenario the part names: the sentence holds a scenario word
    and shares at least `scenario_shared` content words with the part (a hyphened name counts by its words); when the
    guide holds only ONE scenario sentence and the part names a group ("<word> group"), one shared word is enough."""
    scenario = "|".join(re.escape(w) for w in settings.scenario_words)
    if not scenario:
        return None
    wanted = _content_words(part, ts, settings.extract)
    sentences = [x for x in re.split(r"(?<=[.!?])\s+|\n+", _spaced(guide))
                 if re.search(rf"(?<![a-z])(?:{scenario})(?![a-z])", x.lower())]
    groups = "|".join(re.escape(w) for w in settings.group_words)
    named = bool(groups) and re.search(rf"[a-z][a-z-]*\s+(?:{groups})(?![a-z])", part.lower()) is not None
    needed = 1 if settings.one_scenario_one_word and len(sentences) == 1 and named else settings.scenario_shared
    best: tuple[int, str] | None = None
    for sentence in sentences:
        shared = wanted & {_singular(w) for w in re.findall(r"[a-z0-9]+", sentence.lower())}
        if len(shared) >= needed:
            if best is None or len(shared) > best[0]:
                best = (len(shared), sentence)
    if best is None:
        return None
    return extract_conditions(best[1], "", "", codebook, ts, convention, settings.extract)


def _label_singular(text: str, ts: TableSet) -> str:
    """The text with a plural of a one-word label read as the label ("<label>s" -> "<label>"): the label matcher reads
    whole words. A word of a table's name is never changed."""
    labels = {norm_words(label) for codes in ts.codes.values() for label in codes.values()}
    own = {word for words in _table_words(ts).values() for word in words}

    def fix(match: re.Match) -> str:
        low = match[0].lower()
        if low in labels or any(_singular_of(low) == word for word in own):
            return match[0]
        single = next((c for c in _singular_forms(low) if len(c) >= 4 and c in labels), "")
        return single or match[0]

    return re.sub(r"[A-Za-z]{5,}", fix, text)


def _singular_forms(word: str) -> tuple[str, ...]:
    return (*((word[:-3] + "y",) if word.endswith("ies") else ()), *((word[:-2],) if word.endswith("es") else ()),
            *((word[:-1],) if word.endswith("s") else ()))


def _singular_of(word: str) -> str:
    return next(iter(_singular_forms(word)), word)


def params_of(part: str, context: str, guide: str, ts: TableSet, codebook: Codebook,
              relations: Sequence[Relation] | None = None, convention: DateConvention | None = None,
              settings: ParamSettings = ParamSettings()) -> PartParams:
    """Inputs: the part, its Context, the guide, the tables, the codebook, the relations of the tables (None: found
    here), the date convention and the settings. Returns what the part asks as `PartParams`: its type (one of
    TYPES, or "" when nothing is recognised) and the tables, columns and codes the program resolved. Never raises
    on empty text."""
    if not ts.tables:
        return PartParams(type="")
    rels = list(_relations_of(ts) if relations is None else relations)
    ways = _ways(rels)
    top = _top_of(ts, rels)
    spoken = _spoken(part)
    types = settings.types
    cond = extract_conditions(_label_singular(part, ts), context, guide, codebook, ts, convention, settings.extract)
    scenario = _scenario_of(part, guide, codebook, ts, convention, settings)
    if scenario is not None and (cond.windows or cond.weekdays or cond.dates):
        # A part that writes its own time of day, weekday or date asks for no scenario of the guide: its numeric range
        # (a range on some other column) does not come with it either.
        scenario = None
    if scenario is not None:
        # What the part and its Context write beats what the guide's scenario says.
        cond = replace(
            cond, windows=cond.windows or scenario.windows, weekdays=cond.weekdays or scenario.weekdays,
            **({} if cond.ranges else {"ranges": scenario.ranges, "range_tables": scenario.range_tables,
                                       "range_choices": scenario.range_choices}))
    units = counted_tables(part, ts, settings)
    unit = units[0] if units else top
    documents = f"{context}\n{guide}"
    own_words = _table_words(ts)
    named = [name for name in sorted(ts.tables) if _mentioned(own_words[name], spoken)]

    def place(column: str, given: str = "") -> str:
        """The table of a condition on `column`: the given one, else the counted table, a table the part names, the
        top table, the first that has it. "" when no table has it."""
        holders = _holders(ts, column)
        if given.strip().lower() in holders:
            return given.strip().lower()
        for choice in (unit, *named, top):
            if choice in holders:
                return choice
        return holders[0] if holders else ""

    def level(column: str, given: str = "") -> tuple[str, bool]:
        """(table, is area): a coded field of the top table that the documents name is the area; else the counted
        table; else a linked table."""
        if top in _holders(ts, column) and given.strip().lower() in ("", top) and _named_in(documents, column):
            return top, True
        return place(column, given), False

    area: list[Cond] = []
    conds: list[Cond] = []
    groups: list[tuple[Cond, ...]] = []
    excluded: list[Cond] = []

    by_field: dict[str, list[LabelPick]] = {}
    for pick in cond.labels:
        by_field.setdefault(pick.field, []).append(pick)
    undecided: list[Sequence[LabelPick]] = []
    for candidates in cond.ambiguous:
        # A label found in two coded fields: the field of the top table whose name words the documents use is the area.
        named_area = [p for p in candidates if (not p.table or p.table == top) and top in _holders(ts, p.field)
                      and _named_in(documents, p.field)]
        named_field = [p for p in candidates if _named_in(documents, p.field)]
        if len(named_area) == 1:
            by_field.setdefault(named_area[0].field, []).append(named_area[0])
        elif len(named_field) == 1:
            # No area: the one column whose name words the documents use.
            by_field.setdefault(named_field[0].field, []).append(named_field[0])
        else:
            undecided.append(candidates)
    for name, picks in by_field.items():
        if len(picks) > 1 and _or_joined(part, picks):
            picks = [_merged(picks)]
        for pick in picks:
            table, is_area = level(name, pick.table)
            if not table:
                continue
            if len(picks) > 1:
                groups.append((_cond_of(pick, table),))
            else:
                (area if is_area else conds).append(_cond_of(pick, table))
    for candidates in undecided:
        for pick in candidates:
            table, _ = level(pick.field, pick.table)
            if table:
                groups.append((_cond_of(pick, table),))
    for pick in cond.excludes:
        table = place(pick.field, pick.table)
        if table:
            excluded.append(_cond_of(pick, table, "not_in"))

    for index, flag in enumerate(cond.flags):
        table = place(flag, cond.flag_tables[index] if index < len(cond.flag_tables) else "")
        if table:
            conds.append(Cond(table, flag, "in", ("1",), label=f"{flag} is set (1)"))
    for index, item in enumerate(cond.ranges):
        choice = cond.range_choices[index] if index < len(cond.range_choices) else ()
        column = item.column or (choice[0][1] if choice else "")
        given = cond.range_tables[index] if index < len(cond.range_tables) else ""
        table = place(column, given or (choice[0][0] if choice and not item.column else "")) if column else ""
        if table:
            conds.append(Cond(table, column, "range", low=item.low, high=item.high, low_inclusive=item.low_inclusive,
                              high_inclusive=item.high_inclusive, label=f"{column} in range"))

    words = {t[0] for t in _tokens(part.lower())}
    guide_words = {t[0] for t in _tokens(guide.lower())}
    generic = {*types.sum_words, *settings.count_words, *settings.share_words}
    ranged = {(c.table, c.column) for c in conds if c.op == "range"}
    scored = [((_hits(c, words, generic), _hits(c, guide_words, generic)), t, c)
              for t, c in _amount_columns(ts, ways, settings) if (t, c) not in ranged]
    scored = [item for item in scored if item[0][0] > 0]
    best = max((key for key, _, _ in scored), default=None)
    # The summed column of a name found in two tables: the table of the counted unit (the noun the part writes), else
    # the finer records (a table other than the top).
    summed = units[0] if units else named[0] if len(named) == 1 else ""
    sum_column = next(((t, c) for key, t, c in sorted(
        scored, key=lambda i: ((i[1] != summed) if summed else (i[1] == top), i[1], i[2])) if key == best), None)

    change_tables = {name for name, table in ts.tables.items() if guess_change_columns(table.columns)}
    code_ref = next(((t, f, c) for t, f, c in (*cond.code_refs, *_codes_named(part, ts, settings))
                     if c in codebook.entries_of(t, f)), None)
    counting = _has(spoken, settings.count_words)
    rows_asked = _has(spoken, [w for w in settings.count_words if w not in types.sum_words])
    if code_ref and counting and not any(c.column == code_ref[1] for c in (*conds, *area, *(g[0] for g in groups))):
        table, name, code = code_ref
        label = codebook.codes(table, name).get(code, code)
        conds.append(Cond(table, name, "in", (code,), label=_label(name, label, (code,))))
    if counting and units and _first_phrase_has_no_table(part, ts, settings):
        # "<words> records" names no table: the records are those of the one table, other than the later noun's, that
        # holds the conditions of the part; the later noun is a second unit.
        held = {c.table for c in (*conds, *(g[0] for g in groups)) if c.table != unit}
        if len(held) == 1:
            units = [next(iter(held)), *units]
            unit = units[0]
    plain = cond.empty() and not (conds or area or groups or excluded or cond.ambiguous)
    share = two_ways = weekday_check = False
    if any(t in change_tables for t, _, _ in cond.keys):
        kind = "changes"
    elif cond.keys:
        kind = "lookup"
    elif change_tables and _has(spoken, types.change_words):
        kind = "changes"
    elif missing_nouns(part, ts, codebook):
        kind = "missing"
    elif code_ref and not counting:
        kind = "code_meaning"
    elif code_ref and rows_asked:
        kind = "count"
    elif sum_column and _has(spoken, types.sum_words):
        kind = "sum"
    elif _has(spoken, settings.share_words):
        kind, share = "count", True
    elif _has(spoken, types.two_ways_words):
        kind, two_ways = "count", True
    elif _has(spoken, types.weekday_check_words) and _weekday_coded(ts, settings):
        kind, weekday_check = "time", True
    elif cond.windows or cond.weekdays or cond.dates:
        kind = "time"
    elif _two_ways_by_data(ts, rels, ways, unit, conds, area):
        kind, two_ways = "count", True
    elif plain:
        kind = "whole_table" if counting else "guide" if _has(spoken, types.guide_words) else ""
    else:
        kind = "count"

    if kind == "count" and code_ref and rows_asked and not units:
        unit = code_ref[0]
    windowed = kind == "time" and not weekday_check and bool(cond.windows or cond.weekdays)
    if ((kind == "count" and not two_ways) or windowed) and not units and _has(spoken, settings.group_words):
        # A group and no counted noun: the one table other than the top that holds the conditions of the part.
        held = {c.table for c in (*conds, *(g[0] for g in groups)) if c.table != top}
        if len(held) == 1:
            unit = next(iter(held))
    tokens = re.findall(r"[a-z0-9]+", part.lower())
    linked_group = any(
        hit and hit[0] != unit and any(c.table == hit[0] for c in (*conds, *area))
        and i + hit[1] < len(tokens) and tokens[i + hit[1]] in settings.record_words
        for i in range(len(tokens)) for hit in (_noun_table(tokens, i, ts),))
    notes = [*(["plus"] if _has(spoken, settings.plus_words) else []),
             *(["long"] if linked_group else []),
             *(f"unit:{other}" for other in units[1:] if other != unit)]
    estimated = None
    if kind == "sum" and sum_column:
        unit = sum_column[0]
        # An excluded label is looked for in the table of the summed column first.
        excluded = [replace(e, table=unit) if ts.tables[unit].column(e.column) is not None else e for e in excluded]
        for sentence in _guide_sentences(_spaced(guide), part, ts, settings.extract):
            for pick in _negations(sentence, codebook, ts, settings.extract)[1]:
                # The table of the summed column first, then the usual place.
                table = unit if ts.tables[unit].column(pick.field) is not None else place(pick.field, pick.table)
                item = _cond_of(pick, table, "not_in")
                if table and item not in excluded:
                    excluded.append(item)
        estimated = _estimate_label(ts, sum_column[1], excluded, unit)
        # A label the guide excludes, and the label the column estimates, are no filter of the sum.
        gone = [*excluded, *([estimated] if estimated is not None else [])]
        conds = [c for c in conds if not _is_excluded(c, gone)]
        area = [c for c in area if not _is_excluded(c, gone)]
        groups = [g for g in groups if not all(_is_excluded(c, gone) for c in g)]
        if len(groups) == 1:
            conds, groups = [*conds, *groups[0]], []
    written = written_dates(f"{part}\n{context}", convention)
    return PartParams(
        type=kind, unit=unit, top=top, area=tuple(area), conds=tuple(conds), groups=tuple(groups),
        excluded=tuple(excluded), estimated=estimated, sum_column=sum_column if kind == "sum" else None,
        windows=tuple(cond.windows), weekdays=frozenset(cond.weekdays),
        dates=tuple((written.get(day, day.isoformat()), day) for day in cond.dates), keys=tuple(cond.keys),
        code=code_ref if kind == "code_meaning" or (kind == "count" and code_ref and rows_asked) else None,
        notes=tuple(notes), share=share, two_ways=two_ways, weekday_check=weekday_check)
