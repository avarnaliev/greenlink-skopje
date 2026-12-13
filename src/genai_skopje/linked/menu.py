"""The menu of the linked-tables family (F03, skeleton v2, 30.11.2026, experiment): the kinds of facts the model may pick
for a part of the question, which request kinds of the optional call each one allows (the old request path), and what
the program answers without a model: the weekday check, what the sources do not contain, the overview of the tables,
dates and times, the table of changes and the row of a key found among the words of the part. Nothing here knows a name, code or word of a
particular data set; the word lists are settings of `MenuSettings`.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, time, timedelta
from itertools import product

from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact, RowRef, _text
from genai_skopje.linked.changes import ChangeColumns, ChangeSettings, change_facts, year_column
from genai_skopje.linked.codebook import Codebook, normalize_text
from genai_skopje.linked.choose import top_tables
from genai_skopje.linked.codes import canonical_code
from genai_skopje.linked.conditions import Conditions
from genai_skopje.linked.dates import (DateConvention, Window, count_on_date, infer_convention, parse_date, read_column,
                                       weekday_mismatch_facts, weekday_of_label, window_count_facts)
from genai_skopje.linked.lookup import lookup_facts
from genai_skopje.linked.relations import relations
from genai_skopje.linked.table import Table, TableSet

COUNT_SHARE, TWO_WAYS, SUM, LOOKUP = "count_share", "two_ways", "sum", "lookup"
DATE_TIME, WEEKDAY_CHECK, CHANGES, THRESHOLD, ABSENT = "date_time", "weekday_check", "changes", "threshold", "absent"
OVERVIEW = "overview"

MENU = (
    Kind(COUNT_SHARE, "count or share of records that match a condition"),
    Kind(TWO_WAYS, "count of records linked in two ways and the difference"),
    Kind(SUM, "sum of a numeric column"),
    Kind(LOOKUP, "one record by its key, with linked records"),
    Kind(DATE_TIME, "records on a date or in a time window of the day"),
    Kind(WEEKDAY_CHECK, "rows whose coded weekday does not match the calendar"),
    Kind(CHANGES, "rows of the table of changes"),
    Kind(THRESHOLD, "records below a value, zero and no-data counts"),
    Kind(ABSENT, "what the sources do not contain"),
    Kind(OVERVIEW, "how many records, which dates and how many distinct keys"),
)
# The kinds whose facts are the standard battery of the conditions the program found in the part (linked.battery).
BATTERY_KINDS = (COUNT_SHARE, TWO_WAYS, SUM, THRESHOLD)
# The request kinds of linked.ask that each menu kind allows (the old request path); a kind without one makes none.
REQUEST_KINDS = {COUNT_SHARE: ("count", "distinct", "share", "flags"), TWO_WAYS: ("count", "distinct"), SUM: ("sum",),
                 LOOKUP: ("lookup",), DATE_TIME: ("on_date", "window"), CHANGES: ("changes",),
                 THRESHOLD: ("threshold",)}
# The kinds whose facts also name the labels the part mentions.
WITH_TERMS = (COUNT_SHARE, TWO_WAYS, SUM, THRESHOLD)


@dataclass(frozen=True)
class MenuSettings:
    date_words: tuple[str, ...] = ("date", "time", "datetime", "stamp", "when")
    zone_column_words: tuple[str, ...] = ("zone", "tz", "timezone", "offset")
    # A coded column is a weekday column when at least this many of its labels are weekday words.
    min_weekday_labels: int = 2
    max_absent: int = 4
    # The overview and the keys: a column is a key when it is part of a way to another table, or is unique and has one
    # of these words in its name.
    key_words: tuple[str, ...] = ("id", "key", "no", "number", "code")
    max_overview_keys: int = 6
    max_overview_columns: int = 12
    # The most date columns read for a table; a column with a word of `clock_words` and none of `stamp_words` is a
    # separate time of day.
    max_date_columns: int = 4
    clock_words: tuple[str, ...] = ("time", "hour", "clock")
    stamp_words: tuple[str, ...] = ("date", "datetime", "stamp", "when")
    # A table of changes takes a column with one of these words as a part of its key, besides its key columns.
    key_extra_words: tuple[str, ...] = ("year",)
    # The most keys looked up in a part.
    max_keys: int = 3
    # A noun the part asks to rank or measure by ("per <noun>", "by <noun>", "rank <noun>s") is missing from the sources
    # when no table, column or label has it; the words of `not_nouns` are never such a noun.
    rank_words: tuple[str, ...] = ("per", "by", "rank", "ranked", "ranking")
    not_nouns: tuple[str, ...] = (
        "the", "a", "an", "each", "every", "all", "both", "any", "this", "that", "these", "those", "which", "what",
        "and", "or", "one", "two", "how", "way", "ways", "year", "month", "week", "day", "hour", "date", "time", "kind",
        "type", "group", "category", "number", "count", "total", "sum", "share", "percent", "percentage", "key", "row",
        "record", "table", "code", "label", "itself", "hand", "default", "order", "name", "value", "most", "least",
        "highest", "lowest", "top", "first", "last", "many", "much", "more", "less", "than", "using", "with", "from",
        "its", "their", "own", "same", "other", "another", "case", "part", "question", "answer", "program", "guide")


@dataclass(frozen=True)
class TypeSettings:
    """The words (general English, lower case, matched as whole words or phrases) by which the program decides the type
    of a part itself; the model's kind is only a hint."""
    change_words: tuple[str, ...] = ("changed", "change", "revision", "revised", "replacement",
                                     "replaced", "previous", "previously")
    # Single words of a comparison; two ways are also decided from the data (`cross_table_ways`).
    two_ways_words: tuple[str, ...] = ("compare", "comparison", "difference", "versus", "vs")
    sum_words: tuple[str, ...] = ("adjusted", "total", "sum", "estimate", "estimated", "expected")
    weekday_check_words: tuple[str, ...] = ("calendar", "disagree", "disagrees", "mismatch")
    # A part is for the guide alone when it has no condition, no counting or measuring word and one word of interpretation.
    guide_words: tuple[str, ...] = (
        "why", "explain", "describe", "description", "interpret", "meaning", "justify", "caution", "warning",
        "limitation", "missing", "should", "appropriate", "accurate", "valid",
        "safe")
    count_words: tuple[str, ...] = (
        "many", "number", "count", "total", "sum", "share", "percentage", "proportion", "rate", "average", "mean")
    # A numeric column is "found" when one of its name words is a word of the text and this share of its cells are numbers.
    min_numeric_share: float = 0.5


def kind_ids() -> tuple[str, ...]:
    return tuple(kind.id for kind in MENU)


def request_kinds(kind: str) -> tuple[str, ...]:
    """The request kinds of the optional call for a menu kind; () when it makes none."""
    return REQUEST_KINDS.get(kind, ())


def with_sentence(fact: Fact) -> Fact:
    """The fact with a sentence: its own, else one written from its name, value, unit and note."""
    if fact.sentence:
        return fact
    unit = f" {fact.unit}" if fact.unit and fact.value is not None else ""
    value = "cannot be determined" if fact.value is None else f"{_text(fact.value)}{unit}"
    note = f" ({fact.note})" if fact.note else ""
    return replace(fact, sentence=f"{fact.name}: {value}{note}.")


def _words(name: str) -> set[str]:
    return set(re.findall(r"[a-z]+", name.lower()))


def _absent(name: str, sentence: str) -> Fact:
    return Fact("count", name, None, "", (), "not in the sources", sentence)


_ZONE = re.compile(r"\b(?:utc|gmt|time\s*zone)\b", re.IGNORECASE)
_NAME = r"[`'\"“‘]?([A-Za-z_]\w*)[`'\"”’]?"
# A column only when the text says "column X" or writes X in backticks.
_COLUMN = re.compile(rf"\bcolumns?\s+{_NAME}|`([A-Za-z_]\w*)`", re.IGNORECASE)
# A code only when a coded field is named beside it: "code N of/for <field>" or "<field> code N".
_CODE_OF = re.compile(rf"\bcode\s+['\"“]?([A-Za-z0-9_.+-]+?)['\"”]?[.,;]?\s+(?:means?\s+|stands\s+)?(?:of|for|in)\s+"
                      rf"(?:the\s+)?(?:(?:field|column)\s+)?{_NAME}", re.IGNORECASE)
_FIELD_CODE = re.compile(r"\b([A-Za-z_]\w*)\s+code\s+['\"“]?([A-Za-z0-9_.+-]+)", re.IGNORECASE)
# A label only when quoted and said to be the label of a named field.
_LABEL_OF = re.compile(rf"\blabel(?:l?ed)?\s+['\"“‘]([^'\"”’]{{1,60}})['\"”’]\s+(?:of|for|in)\s+(?:the\s+)?"
                       rf"(?:(?:field|column)\s+)?{_NAME}", re.IGNORECASE)
_FIELD_LABEL = re.compile(r"\b([A-Za-z_]\w*)\s+(?:label(?:l?ed)?|called|named)\s+['\"“‘]([^'\"”’]{1,60})['\"”’]",
                          re.IGNORECASE)


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


_CALENDAR_WORDS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
                   "november", "december", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
                   "sunday", "mon", "tue", "wed", "thu", "fri", "sat", "sun"}


def missing_nouns(text: str, ts: TableSet, codebook: Codebook | None, settings: MenuSettings = MenuSettings()
                  ) -> list[str]:
    """The nouns the text asks to rank or measure by ("per <noun>", "by <noun>", "rank <noun>s") that no table name, no
    column name and no word of a field or label of the codebook has (a plural read as the singular): the sources have
    nothing to group by. A weekday or month word and the words of `settings.not_nouns` are never such a noun."""
    have: set[str] = set()
    for name, table in ts.tables.items():
        for word in (name, *table.columns):
            have |= {_singular(each) for each in _words(word.replace("_", " "))}
    for entry in (codebook.entries if codebook is not None else ()):
        for word in (entry.field, entry.label):
            have |= {_singular(each) for each in _words(word.replace("_", " "))}
    skip = {_singular(word) for word in settings.not_nouns} | _CALENDAR_WORDS
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, settings.rank_words)) + r")\s+(?:the\s+)?([A-Za-z]+)",
                         re.IGNORECASE)
    found: list[str] = []
    for match in pattern.finditer(text):
        noun = _singular(match[1].lower())
        if len(noun) > 2 and noun not in have and noun not in skip and noun not in found:
            found.append(noun)
    return found


def absent_facts(text: str, ts: TableSet, codebook: Codebook, settings: MenuSettings = MenuSettings(),
                 part: str | None = None) -> list[Fact]:
    """What the text asks about that the sources do not contain, without a model, each rule only on a clear pattern: a
    time zone when "UTC", "GMT" or "time zone" is named and no column holds one; a column written "column X" or in
    backticks that no table has (a table name is not one); a code written "code N of <field>" or "<field> code N" for a
    field of the codebook that has no such code; a quoted label said to be the label of a field of the codebook that has
    no such label; a noun the part (`part`, else the text) asks to rank or measure by that no table, column or label
    has (`missing_nouns`). At most `settings.max_absent` facts."""
    found: list[Fact] = []
    columns = {name.strip().lower() for table in ts.tables.values() for name in table.columns}
    if _ZONE.search(text) and not any(_words(name.replace("_", " ")) & set(settings.zone_column_words)
                                      for name in columns):
        found.append(_absent("the time zone of the sources", "The sources give no time zone, so a time cannot be "
                                                              "converted to UTC: it cannot be determined."))
    fields = {entry.field.strip().lower() for entry in codebook.entries}
    for match in _COLUMN.finditer(text):
        name = (match[1] or match[2]).lower()
        if name not in columns and name not in ts.tables and name not in fields and name != "named":
            found.append(_absent(f"column {name}", f"No table has a column '{name}', so nothing can be said about "
                                                   "it: it cannot be determined."))
    codes: dict[str, set[str]] = {}
    labels: dict[str, set[str]] = {}
    for entry in codebook.entries:
        codes.setdefault(entry.field.strip().lower(), set()).add(entry.code)
        labels.setdefault(entry.field.strip().lower(), set()).add(normalize_text(entry.label))
    pairs = [(match[2].lower(), match[1]) for match in _CODE_OF.finditer(text)]
    pairs += [(match[1].lower(), match[2]) for match in _FIELD_CODE.finditer(text)]
    for field, raw in pairs:
        code = canonical_code(raw.rstrip(".,;"))
        if field in codes and code and code not in codes[field]:
            found.append(_absent(f"code {code}", f"The codebook has no entry for code {code} of {field}, so its "
                                                 "meaning cannot be determined."))
    quoted = [(match[2].lower(), match[1]) for match in _LABEL_OF.finditer(text)]
    quoted += [(match[1].lower(), match[2]) for match in _FIELD_LABEL.finditer(text)]
    for field, label in quoted:
        if field in labels and normalize_text(label) and normalize_text(label) not in labels[field]:
            found.append(_absent(f"label {label.strip()}", f"The codebook has no label '{label.strip()}' for {field}: "
                                                           "it cannot be determined."))
    for noun in missing_nouns(text if part is None else part, ts, codebook, settings):
        found.append(_absent(f"the sources have no column for {noun}",
                             f"The sources have no column for {noun}, so nothing can be ranked or measured by it: it "
                             "cannot be determined."))
    return list({fact.name: fact for fact in found}.values())[:max(settings.max_absent, 0)]


def weekday_facts(ts: TableSet, convention: DateConvention | None, settings: MenuSettings = MenuSettings()
                  ) -> list[Fact]:
    """For every table with a coded weekday column (a coded column whose labels are weekday words) and a column that
    looks like a date, the rows whose weekday differs from the calendar (the tool of `dates`)."""
    facts: list[Fact] = []
    for name, table in ts.tables.items():
        dates = [column for column in table.columns if _words(column.replace("_", " ")) & set(settings.date_words)]
        for column in table.columns:
            codes = ts.code_map(name, column)
            if not codes or sum(weekday_of_label(label) is not None for label in codes.values()
                                ) < settings.min_weekday_labels:
                continue
            for date_column in dates:
                if date_column != column:
                    facts += weekday_mismatch_facts(table.columns, name, date_column, column, codes, convention)
    return facts


def facts_without_model(kind: str, text: str, ts: TableSet, codebook: Codebook, convention: DateConvention | None,
                        settings: MenuSettings = MenuSettings(), part: str | None = None) -> list[Fact] | None:
    """The facts of a kind that needs nothing from the part but its words (absent, the weekday check, the overview), or
    None for a kind that needs the conditions of the part. `part` is the part alone, for the nouns it ranks by."""
    if kind == ABSENT:
        return absent_facts(text, ts, codebook, settings, part)
    if kind == WEEKDAY_CHECK:
        return weekday_facts(ts, convention, settings)
    if kind == OVERVIEW:
        return overview_facts(ts, convention, settings)
    return None


# The overview: records, dates and distinct keys of every table.

def _date_columns(table: Table, settings: MenuSettings) -> list[tuple[str, str]]:
    """(date column, separate time column or "") of a table: each column with a date word, with the first column that
    holds a time-of-day word only; a table with only a time column reads it alone."""
    dates, clocks = [], []
    for column in table.columns:
        words = _words(column.replace("_", " "))
        if words & set(settings.stamp_words):
            dates.append(column)
        elif words & set(settings.clock_words):
            clocks.append(column)
    if dates:
        return [(column, clocks[0] if clocks else "") for column in dates[:settings.max_date_columns]]
    return [(column, "") for column in clocks[:settings.max_date_columns]]


def _key_columns(ts: TableSet, name: str, settings: MenuSettings) -> list[str]:
    """The key columns of a table: those of a way to another table, and the unique ones named like a key."""
    table = ts.tables[name]
    found = [column for relation in relations(ts) if name in (relation.a, relation.b)
             for way in relation.ways for column in way]
    for column in table.columns:
        counts = table.key_counts((column,))
        if (counts and table.n_rows > 1 and len(counts) == sum(counts.values())
                and _words(column.replace("_", " ")) & set(settings.key_words)):
            found.append(column)
    return list(dict.fromkeys(found))


def overview_facts(ts: TableSet, convention: DateConvention | None, settings: MenuSettings = MenuSettings()
                   ) -> list[Fact]:
    """What every table holds, without a model: its records and columns, the first and the last date of each date
    column (a row whose date cannot be read, or can be read two ways without a convention, is left out and counted in
    the note), and the number of distinct values of each key column."""
    rows, dates, keys = [], [], []
    for name, table in ts.tables.items():
        shown = ", ".join(list(table.columns)[:settings.max_overview_columns])
        more = len(table.columns) - settings.max_overview_columns
        rows.append(Fact("count", f"number of rows of table {name}", table.n_rows, "count", (RowRef(name),), "",
                         f"Table '{name}' has {table.n_rows} records (rows) in all, the whole table, with the columns {shown}"
                         f"{f' and {more} more' if more > 0 else ''}."))
        for date_column, time_column in _date_columns(table, settings):
            read = read_column(table.columns, date_column, convention, time_column)
            stamps = [stamp for stamp in read.values if stamp is not None] if read else []
            if not stamps:
                continue
            left = len(read.ambiguous) + len(read.invalid)
            note = f"{left} rows with a date that cannot be read left out" if left else ""
            first, last = min(stamps).date().isoformat(), max(stamps).date().isoformat()
            dates.append(Fact("date", f"date range of column {date_column} of table {name}", f"{first} to {last}",
                              "date", (RowRef(name, None, date_column),), note,
                              f"Column {date_column} of table '{name}' runs from {first} to {last}"
                              f"{f' ({note})' if note else ''}."))
        for column in _key_columns(ts, name, settings)[:settings.max_overview_keys]:
            counts = table.key_counts((column,)) or {}
            keys.append(Fact("count", f"number of distinct values of {column} in table {name}", len(counts), "count",
                             (RowRef(name, None, column),), "",
                             f"Table '{name}' has {len(counts)} distinct values of {column} among "
                             f"{sum(counts.values())} rows that have one."))
    return rows + dates + keys


WHOLE_TABLE_NOTE = "whole table: the part names no condition"


def whole_table_facts(ts: TableSet, settings: MenuSettings = MenuSettings()) -> list[Fact]:
    """For a part that names no condition: the rows of every table and the distinct values of its key columns, each said
    "in all" and noted as the whole table (the facts of the overview, without the dates)."""
    counts = [f for f in overview_facts(ts, None, settings) if f.topic == "count"]
    top = top_tables(ts)[:1]
    # The row count of the top table (the one whose key is the shortest way) first: it is the count of the records.
    first = [f for f in counts if top and f.name == f"number of rows of table {top[0]}"]
    found = []
    for fact in first + [f for f in counts if f not in first]:
        said = fact.sentence if "in all" in fact.sentence else f"Counted in all rows, the whole table: {fact.sentence}"
        found.append(replace(fact, note=WHOLE_TABLE_NOTE, sentence=said))
    return found


def data_convention(ts: TableSet, settings: MenuSettings = MenuSettings()) -> DateConvention | None:
    """The convention the dates of the tables show (`infer_convention` of the values of every date column together)."""
    values: list[str] = []
    for table in ts.tables.values():
        for date_column, _ in _date_columns(table, settings):
            values += table.column(date_column) or ()
    return infer_convention(values)


# The type of a part, decided by the program from its words and the conditions it found.

def _spoken(text: str) -> str:
    return f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "


def _has_word(spoken: str, words: Sequence[str]) -> bool:
    """A word of `words` is in `spoken`, in the singular or with a trailing "s" (the lists hold singular words)."""
    return any(f" {word} " in spoken or f" {word}s " in spoken for word in words)


def _is_number(value: str) -> bool:
    try:
        float(value.replace(",", "."))
    except ValueError:
        return False
    return bool(value.strip())


def numeric_column_named(ts: TableSet, text: str, settings: TypeSettings = TypeSettings()) -> bool:
    """Whether some column that is not coded holds mostly numbers and has a word of its name (a plural too) in the text."""
    spoken = {word.rstrip("s") for word in re.findall(r"[a-z]+", text.lower())}
    for name, table in ts.tables.items():
        for column, values in table.columns.items():
            words = {word.rstrip("s") for word in _words(column.replace("_", " ")) if len(word) > 2}
            if not words & spoken or ts.code_map(name, column):
                continue
            filled = [value for value in values if value]
            if filled and sum(_is_number(value) for value in filled) / len(filled) >= settings.min_numeric_share:
                return True
    return False


def _condition_tables(ts: TableSet, cond: Conditions) -> list[set[str]]:
    """For each label, flag and range of the conditions: the tables it is a filter on (the table it names, else the
    tables that have its column)."""
    def having(column: str) -> set[str]:
        return {name for name, table in ts.tables.items() if table.column(column) is not None}

    found = [{pick.table.strip().lower()} if pick.table else having(pick.field)
             for pick in (*cond.labels, *cond.excludes)]
    for index, flag in enumerate(cond.flags):
        named = cond.flag_tables[index].strip().lower() if index < len(cond.flag_tables) else ""
        found.append({named} if named in ts.tables else having(flag))
    for index, rng in enumerate(cond.ranges):
        named = cond.range_tables[index].strip().lower() if index < len(cond.range_tables) else ""
        found.append({named} if named in ts.tables else having(rng.column) if rng.column else set())
    return [tables for tables in found if tables]


def _mention(name: str, spoken: str) -> int:
    """Where a table's name (a plural too) is written in the spoken text, -1 when it is not."""
    forms = (name.lower(), name.lower().replace("_", " "))
    found = [spoken.find(f" {form}{plural} ") for form in forms for plural in ("", "s", "es")]
    return min((at for at in found if at >= 0), default=-1)


def cross_table_ways(text: str, cond: Conditions, ts: TableSet) -> bool:
    """Whether two ways are decided from the data: a condition is on a table B, the counted table A (the table the part
    names, else the top table) is not B and has no such column itself, and the relation of A and B has two ways."""
    spoken = _spoken(text)
    where = {name: at for name in ts.tables if (at := _mention(name, spoken)) >= 0}
    named = sorted(where, key=lambda name: (where[name], name))      # the first one written is the counted table
    tops = top_tables(ts)
    counted = (named or tops)[:1]
    if not counted:
        return False
    counted_name = counted[0]
    pairs = {(r.a, r.b): r.ways for r in relations(ts)}
    for tables in _condition_tables(ts, cond):
        if counted_name in tables:
            continue
        if any(len(pairs.get((min(counted_name, b), max(counted_name, b)), ())) >= 2 for b in tables):
            return True
    return False


def part_types(text: str, cond: Conditions, ts: TableSet, changes: Mapping[str, ChangeColumns],
               settings: TypeSettings = TypeSettings(), codebook: Codebook | None = None
               ) -> tuple[list[str], list[str], bool]:
    """(clear types, weak types, guide only) of a part. Clear types come from the keys found, the words of change,
    two ways, sum and the weekday check, and dates, windows and weekdays; the weak one is count_share, for labels,
    flags and ranges. Guide only: none of them, no counting word and a word of interpretation ("why", "explain"). Nothing here knows a name
    of a particular data set. `text` is the words of the PART alone, never its Context (a Context word must not decide
    the type). With a `codebook`, a noun the part ranks by that the sources lack makes the type "absent" too."""
    spoken = _spoken(text)
    keys = getattr(cond, "keys", ())
    clear: list[str] = []
    if any(table in changes for table, _, _ in keys):
        clear.append(CHANGES)
    if any(table not in changes for table, _, _ in keys):
        clear.append(LOOKUP)
    if changes and CHANGES not in clear and _has_word(spoken, settings.change_words):
        clear.append(CHANGES)
    if _has_word(spoken, settings.two_ways_words) or cross_table_ways(text, cond, ts):
        clear.append(TWO_WAYS)
    if _has_word(spoken, settings.sum_words) and numeric_column_named(ts, text, settings):
        clear.append(SUM)
    if _has_word(spoken, settings.weekday_check_words):
        clear.append(WEEKDAY_CHECK)
    if cond.dates or cond.windows or cond.weekdays:
        clear.append(DATE_TIME)
    if codebook is not None and missing_nouns(text, ts, codebook):
        clear.append(ABSENT)
    weak = [COUNT_SHARE] if cond.labels or cond.flags or cond.ranges or cond.excludes else []
    guide_only = (not clear and not weak and not cond.ambiguous and _has_word(spoken, settings.guide_words)
                  and not _has_word(spoken, settings.count_words))
    return clear, weak, guide_only


def _key_groups(ts: TableSet, changes: Mapping[str, ChangeColumns], keys: Sequence[tuple[str, str, str]]
                ) -> list[tuple[str, dict[str, str]]]:
    """(table, key) to look up, most specific first: when the keys found do not contradict each other (one value per
    column), the tables that have ALL the key columns come first, each with the whole key (the most specific row);
    then every other table with the columns it was given. A table of changes is never given the keys of another."""
    per_table: dict[str, dict[str, str]] = {}
    union: dict[str, str] = {}
    clash = False
    for table, column, value in keys:
        per_table.setdefault(table, {})[column] = value
        if table not in changes:
            clash = clash or union.setdefault(column, value) != value
    groups: list[tuple[str, dict[str, str]]] = []
    if len(union) > 1 and not clash:
        groups = [(name, dict(union)) for name in sorted(ts.tables)
                  if name not in changes and ts.tables[name].has_columns(tuple(union))]
    done = {name for name, _ in groups}
    return groups + [(name, key) for name, key in per_table.items() if name not in done]


def keyed_facts(ts: TableSet, changes: Mapping[str, ChangeColumns], keys: Sequence[tuple[str, str, str]],
                convention: DateConvention | None, label_of: Callable[[str, str], str | None] | None = None,
                settings: MenuSettings = MenuSettings()) -> list[Fact]:
    """The facts of the keys the program found in the part (table, column, value): a table of changes gives its changes
    of that key (with the event year), any other table the row with its labels (the columns of an age first) and its
    linked rows (the same sub-record in the other tables, by the longest way first). The tables that have all the key
    columns come first, with the whole key (`_key_groups`)."""
    found: list[Fact] = []
    for name, key in _key_groups(ts, changes, keys)[:max(settings.max_keys, 0)]:
        table = ts.table(name)
        if table is None:
            continue
        if name in changes:
            year = year_column(table.columns, changes[name], settings.key_extra_words)
            found += change_facts(table.columns, name, changes[name], key, "", True, convention=convention,
                                  label_of=label_of, year=year)
        else:
            found += lookup_facts(ts, name, key)
    return found


# Dates and times of the part, by the tools of `dates`.

def date_time_facts(ts: TableSet, days: Sequence[date], windows: Sequence[Window], weekdays: frozenset[int],
                    convention: DateConvention | None, settings: MenuSettings = MenuSettings()) -> list[Fact]:
    """The records of every table with a date column on each given day, and inside the given windows of the day on the
    given weekdays (weekdays alone: the whole day)."""
    whole_day = (Window(time(0), time(0)),)
    found: list[Fact] = []
    for name, table in ts.tables.items():
        for date_column, time_column in _date_columns(table, settings):
            for day in days:
                found += count_on_date(table.columns, name, date_column, day, convention, time_column)
            if windows or weekdays:
                found += window_count_facts(table.columns, name, date_column, tuple(windows) or whole_day,
                                            weekdays or None, convention, time_column)
    return found


_WRITTEN_DATE = re.compile(r"\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}", re.ASCII)
_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
           "December")
_ORDERS = {DateConvention.DMY: "day-first", DateConvention.MDY: "month-first", DateConvention.YMD: "year-first"}


def written_dates(text: str, convention: DateConvention | None) -> dict[date, str]:
    """The numeric dates written in the text, as they were written: date -> the first text that reads as it."""
    found: dict[date, str] = {}
    for match in _WRITTEN_DATE.finditer(text):
        day = parse_date(match.group(), convention)
        if day is not None:
            found.setdefault(day, match.group())
    return found


def date_meaning(day: date, written: str, convention: DateConvention | None) -> str:
    """How a date was read: "05/06/2024 read day-first = 5 June 2024" (a date not written as numbers is just its
    calendar date)."""
    said = f"{day.day} {_MONTHS[day.month - 1]} {day.year}"
    if not written:
        return said
    order = _ORDERS.get(convention, "unambiguously") if convention is not None else "unambiguously"
    return f"{written} read {order} = {said}"


def dated_facts(facts: Sequence[Fact], day: date, written: str, convention: DateConvention | None) -> list[Fact]:
    """The facts of one date, each naming that date as the text wrote it and its meaning in the name and the sentence."""
    meaning = date_meaning(day, written, convention)
    return [replace(with_sentence(fact), name=f"{fact.name} [date {meaning}]",
                    sentence=f"For the date {meaning}: {with_sentence(fact).sentence}") for fact in facts]


# Keys among the words of the part: the row of a key, and the changes of a key.

_WORD = re.compile(r"\w[\w.\-/]*")


def key_words_of(text: str) -> list[str]:
    """The words of the text that can be the value of a key: they hold a digit; trailing punctuation is cut."""
    found = (word.rstrip(".-/") for word in _WORD.findall(text))
    return list(dict.fromkeys(word for word in found if any(ch.isdigit() for ch in word)))


def _present(table: Table, column: str, words: Sequence[str]) -> list[str]:
    """The words that are values of the column (compared as codes), in the order of the text."""
    index = table.index((column,)) or {}
    return [word for word in words if (canonical_code(word),) in index]


def _key_choices(table: Table, columns: Sequence[str], words: Sequence[str], limit: int) -> list[dict[str, str]]:
    """The keys {column: word} made of different words of the text, that some row of the table has (one word is
    never two parts of a key). At most `limit`."""
    per_column = [_present(table, column, words) for column in columns]
    index = table.index(tuple(columns)) or {}
    found: list[dict[str, str]] = []
    for combo in product(*per_column):
        if len(set(combo)) == len(combo) and tuple(canonical_code(word) for word in combo) in index:
            found.append(dict(zip(columns, combo)))
            if len(found) >= limit:
                break
    return found


def lookup_keys(ts: TableSet, text: str, skip: Sequence[str] = (), settings: MenuSettings = MenuSettings()
                ) -> list[tuple[str, dict[str, str]]]:
    """(table, key) for the rows the words of the text point at: in each table (not in `skip`) the longest way or key
    column whose values are all among the words and that a row has. At most `settings.max_keys` in all."""
    words = key_words_of(text)
    ways = [way for relation in relations(ts) for way in relation.ways]
    found: list[tuple[str, dict[str, str]]] = []
    for name, table in ts.tables.items():
        if name in skip or not words:
            continue
        own = [way for way in ways if table.has_columns(way)] + [(c,) for c in _key_columns(ts, name, settings)]
        for way in sorted(dict.fromkeys(own), key=lambda w: (-len(w), w)):
            keys = _key_choices(table, way, words, settings.max_keys)
            if keys:
                found += [(name, key) for key in keys]
                break
    return found[:settings.max_keys]


def lookup_part_facts(ts: TableSet, text: str, skip: Sequence[str] = (), settings: MenuSettings = MenuSettings()
                      ) -> list[Fact]:
    """The row of every key found among the words of the text, with its linked rows (the tool of `lookup`)."""
    found: list[Fact] = []
    for name, key in lookup_keys(ts, text, skip, settings):
        found += lookup_facts(ts, name, key)
    return found


def _variable_in(text: str, table: Table, column: str) -> str:
    """The one variable of the table of changes that the text names whole (underscores read as spaces); else ""."""
    spoken = f" {' '.join(re.findall(r'[a-z0-9]+', text.lower()))} "
    named = {value for value in dict.fromkeys(table.column(column) or ()) if value and
             f" {' '.join(re.findall(r'[a-z0-9]+', value.lower()))} " in spoken}
    return named.pop() if len(named) == 1 else ""


def _variable_of_labels(cond: Conditions | None, table: Table, column: str) -> str:
    """The one variable of the table of changes that the field or the text of a label of the conditions names; else ""."""
    if cond is None:
        return ""
    named = {value for value in dict.fromkeys(table.column(column) or ()) for pick in cond.labels
             if value and value.strip().lower() in (pick.field.strip().lower(), pick.label.strip().lower())}
    return named.pop() if len(named) == 1 else ""


def changes_part_facts(ts: TableSet, changes: Mapping[str, ChangeColumns], text: str,
                       convention: DateConvention | None, settings: MenuSettings = MenuSettings(),
                       label_of: Callable[[str, str], str | None] | None = None,
                       cond: Conditions | None = None) -> list[Fact]:
    """The facts of every table of changes (`cond`: the dates of the part cut the change rows, from the first day to the
    end of the last one, and a label whose field or text is a variable of the table narrows it to that variable; `label_of(variable, code)` gives the label of a code for the sentences). A key part is a key column, or a column with a word of
    `settings.key_extra_words` (a year), whose values include a word of the text; never the date of the change. With
    such a key: its change rows (those of the variable the text names, if it names one) and their number; without one:
    the number of change rows and of distinct keys, and the rows per variable."""
    words = key_words_of(text)
    found: list[Fact] = []
    for name, spec in changes.items():
        table = ts.table(name)
        if table is None:
            continue
        roles = {spec.variable, spec.old, spec.new, spec.date}
        columns = [*spec.keys, *(column for column in table.columns if column not in roles | set(spec.keys)
                                 and _words(column.replace("_", " ")) & set(settings.key_extra_words))]
        key = {column: present[0] for column in columns if (present := _present(table, column, words))}
        variable = _variable_in(text, table, spec.variable) or _variable_of_labels(cond, table, spec.variable)
        span = ({"date_from": min(cond.dates), "date_until": max(cond.dates) + timedelta(days=1)}
                if cond is not None and cond.dates else {})
        year = year_column(table.columns, spec, settings.key_extra_words)
        if key:
            found += change_facts(table.columns, name, spec, key, variable, convention=convention, label_of=label_of,
                                  year=year, **span)
        else:
            found += change_facts(table.columns, name, spec, None, variable, True, convention=convention,
                                  settings=replace(ChangeSettings(), max_rows=0), label_of=label_of, year=year, **span)
    return found
