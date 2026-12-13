"""The optional call of the linked-tables family (F03, 30.11.2026, experiment): the model writes a small closed request
of computations, the program checks every item on the data, runs the valid ones and gives each result as a fact.

The model never answers and never trusts itself: a table, column, operator, date, window, weekday or way that the
program did not offer or cannot find is rejected with a reason; a filter by label may use only a label that the term
matching offered for that column; a filter by code needs a code that the column's codebook or its data holds. The
reply may hold at most `max_requests` items and only the keys of the schema. The date convention is not asked: it is
read from the guides by the caller and passed in. A second call is made only when the first reply gave nothing valid
and was rejected, with the reasons; a reply that is `None` (no usable reply, no budget) gives no request facts.
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, time

from genai_skopje.families.provider import FamilyAsk
from genai_skopje.gtfs.facts import Fact
from genai_skopje.linked.changes import ChangeColumns, change_facts, guess_change_columns
from genai_skopje.linked.codebook import Codebook
from genai_skopje.linked.codes import canonical_code
from genai_skopje.linked.compute import (OPERATORS, Count, Filter, compare_ways, count_facts, flag_facts, share_facts,
                                         sum_facts, threshold_facts)
from genai_skopje.linked.dates import DateConvention, Window, count_on_date, weekday_of_label, window_count_facts
from genai_skopje.linked.lookup import lookup_facts
from genai_skopje.linked.relations import Way, relations, way_text
from genai_skopje.linked.table import TableSet
from genai_skopje.linked.terms import TermMatch

NL = chr(10)
KINDS = ("count", "distinct", "sum", "share", "flags", "threshold", "on_date", "window", "lookup", "changes")
WAYS = ("short", "long", "both")
BYS = ("code", "label")
_ITEM_KEYS = ("kind", "table", "unit", "filters", "way", "column", "threshold", "date", "windows", "weekdays", "key",
              "date_column", "time_column")
# The keys (besides "kind" and "table") that each kind takes: any other key with a value is rejected, not dropped.
_KIND_KEYS = {
    "count": ("filters", "unit", "way"), "distinct": ("filters", "unit", "way"), "sum": ("filters", "column", "way"),
    "share": ("filters", "column", "unit", "way"), "flags": ("column", "unit"),
    "threshold": ("filters", "column", "unit", "threshold", "way"),
    "on_date": ("date_column", "time_column", "date"),
    "window": ("date_column", "time_column", "windows", "weekdays"),
    "lookup": ("key",), "changes": ("key",),
}
_FILTER_KEYS = ("table", "column", "op", "values", "by")
_LABEL_OPS = ("=", "!=", "in", "not_in")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_CLOCK = re.compile(r"([01]\d|2[0-3]):([0-5]\d)", re.ASCII)
EMPTY = "(none)"


@dataclass(frozen=True)
class AskSettings:
    """The limits of the call (P2 maps the `linked_*` settings into it). `max_tokens`: tokens of one reply;
    `attempts`: calls at most, the next only after a rejection; `max_requests`, `max_filters`, `max_values`,
    `max_windows`, `max_key`: bounds of the closed JSON; `guide_max_chars`: the guide text is cut there;
    `max_columns`, `max_terms`: how much of the tables and the term matches the prompt shows; `max_reason`: a
    reason is cut to this length."""
    max_tokens: int = 600
    attempts: int = 2
    max_requests: int = 4
    max_filters: int = 6
    max_values: int = 20
    max_windows: int = 4
    max_key: int = 4
    guide_max_chars: int = 3000
    max_columns: int = 40
    max_terms: int = 40
    max_reason: int = 160


@dataclass(frozen=True)
class AskView:
    """What the model is shown and what the program checks against: the question with its Context, the guide text,
    `tables` (lower-case name -> (column names, number of rows)), `ways` (the pair of table names, in alphabetical
    order -> the ways that `relations` found, shortest first) and the term `matches` offered for labels."""
    question_text: str
    guide_text: str
    tables: Mapping[str, tuple[Sequence[str], int]]
    ways: Mapping[tuple[str, str], tuple[Way, ...]]
    matches: Sequence[TermMatch] = ()


def view_of(ts: TableSet, question_text: str, guide_text: str, matches: Sequence[TermMatch] = ()) -> AskView:
    """The view of a table set: its tables and columns, and the ways of `relations`."""
    tables = {name: (tuple(table.columns), table.n_rows) for name, table in ts.tables.items()}
    ways = {(item.a, item.b): item.ways for item in relations(ts)}
    return AskView(question_text, guide_text, tables, ways, tuple(matches))


@dataclass(frozen=True)
class Request:
    """One checked item, ready to run. `ways` holds the way (or the two, short then long, for "both") of the filters
    on other tables; `key` is a tuple of (column, value) pairs."""
    kind: str
    table: str
    unit: tuple[str, ...] = ()
    filters: tuple[Filter, ...] = ()
    way_choice: str = ""
    ways: tuple[Way, ...] = ()
    column: str = ""
    threshold: float | None = None
    day: date | None = None
    windows: tuple[Window, ...] = ()
    weekdays: frozenset[int] | None = None
    key: tuple[tuple[str, str], ...] = ()
    date_column: str = ""
    time_column: str = ""


def request_schema(settings: AskSettings = AskSettings(), kinds: Sequence[str] = KINDS) -> dict:
    """The closed JSON schema of the reply: bounded lists and only the keys of an item; the kinds of an item are
    `kinds`."""
    scalar = {"type": ["string", "number"]}
    text_list = {"type": "array", "items": {"type": "string"}, "maxItems": settings.max_key}
    filter_item = {
        "type": "object",
        "properties": {"table": {"type": "string"}, "column": {"type": "string"},
                       "op": {"type": "string", "enum": list(OPERATORS)},
                       "values": {"type": "array", "items": scalar, "minItems": 1, "maxItems": settings.max_values},
                       "by": {"type": "string", "enum": list(BYS)}},
        "required": ["table", "column", "op", "values"], "additionalProperties": False}
    window = {"type": "object", "properties": {"start": {"type": "string"}, "end": {"type": "string"}},
              "required": ["start", "end"], "additionalProperties": False}
    item = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(kinds)}, "table": {"type": "string"}, "unit": text_list,
            "filters": {"type": "array", "items": filter_item, "maxItems": settings.max_filters},
            "way": {"type": "string", "enum": list(WAYS)}, "column": {"type": "string"},
            "threshold": {"type": "number"}, "date": {"type": "string"},
            "windows": {"type": "array", "items": window, "minItems": 1, "maxItems": settings.max_windows},
            "weekdays": {"type": "array", "items": {"type": "string"}, "maxItems": 7},
            "key": {"type": "object", "additionalProperties": scalar},
            "date_column": {"type": "string"}, "time_column": {"type": "string"}},
        "required": ["kind", "table"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"requests": {"type": "array", "items": item, "maxItems": settings.max_requests}},
            "required": ["requests"], "additionalProperties": False}


class _Reject(Exception):
    """Internal: an item cannot be accepted; the message is the reason."""


@dataclass(frozen=True)
class _Check:
    view: AskView
    ts: TableSet
    codebook: Codebook
    settings: AskSettings
    kinds: Sequence[str] = KINDS
    need_both: bool = False


def _name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _Reject(f"{what} must be a non-empty text")
    return value.strip().lower()


def _scalar(value: object) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise _Reject(f"{what} must be a number")
    try:
        number = float(value)
    except ValueError:
        raise _Reject(f"{what} {value!r} is not a number") from None
    if not math.isfinite(number):
        raise _Reject(f"{what} {value!r} is not a finite number")
    return number


def _unknown_keys(item: Mapping, allowed: Sequence[str], what: str) -> None:
    extra = sorted(str(k) for k in item if k not in allowed)
    if extra:
        raise _Reject(f"{what} has unknown key(s) {', '.join(extra)}")


def _table(check: _Check, value: object, what: str = "table") -> str:
    name = _name(value, what)
    if name not in check.view.tables or check.ts.table(name) is None:
        raise _Reject(f"there is no table '{name}'; the tables are {', '.join(sorted(check.view.tables))}")
    return name


def _column(check: _Check, table: str, value: object, what: str = "column") -> str:
    name = _name(value, what)
    if name not in {c.strip().lower() for c in check.view.tables[table][0]}:
        raise _Reject(f"table '{table}' has no column '{name}'")
    return name


def _numeric_column(check: _Check, table: str, column: str) -> None:
    numbers = check.ts.table(table).numbers(column)  # type: ignore[union-attr]
    if not numbers or all(n is None for n in numbers):
        raise _Reject(f"column '{column}' of table '{table}' holds no numbers")


def _offered_labels(check: _Check, table: str, column: str) -> set[str]:
    return {match.label.strip().lower() for match in check.view.matches
            if match.field.strip().lower() == column and match.table.strip().lower() in ("", table)}


def _known_codes(check: _Check, table: str, column: str) -> set[str]:
    known = set(check.codebook.codes(table, column)) | set(check.ts.code_map(table, column) or {})
    return known | set(check.ts.table(table).canon(column) or ())  # type: ignore[union-attr]


def _filter(check: _Check, raw: object, table: str) -> Filter:
    if not isinstance(raw, Mapping):
        raise _Reject("a filter must be an object")
    _unknown_keys(raw, _FILTER_KEYS, "a filter")
    filter_table = _table(check, raw.get("table", table), "the table of a filter")
    column = _column(check, filter_table, raw.get("column"), "the column of a filter")
    op = raw.get("op")
    if op not in OPERATORS:
        raise _Reject(f"operator {op!r} is not one of {', '.join(OPERATORS)}")
    by = raw.get("by", "code")
    if by not in BYS:
        raise _Reject(f"'by' {by!r} is not one of {', '.join(BYS)}")
    values = raw.get("values")
    if not isinstance(values, list) or not values or len(values) > check.settings.max_values:
        raise _Reject(f"the values of a filter must be a list of 1 to {check.settings.max_values} items")
    if not all(_scalar(v) for v in values):
        raise _Reject("the values of a filter must be texts or numbers")
    if by == "label":
        if op not in _LABEL_OPS:
            raise _Reject(f"operator {op!r} needs numbers, not labels")
        offered = _offered_labels(check, filter_table, column)
        wrong = [str(v) for v in values if str(v).strip().lower() not in offered]
        if wrong:
            raise _Reject(f"label(s) {', '.join(repr(w) for w in wrong)} were not offered for "
                          f"'{filter_table}.{column}'")
    elif op in ("<", "<=", ">", ">=", "between"):
        for value in values:
            _number(value, "a bound of a filter")
        _numeric_column(check, filter_table, column)
    else:
        known = _known_codes(check, filter_table, column)
        wrong = [str(v) for v in values if canonical_code(v) not in known]
        if wrong:
            raise _Reject(f"code(s) {', '.join(repr(w) for w in wrong)} are not in the codebook or the data of "
                          f"'{filter_table}.{column}'")
    try:
        return Filter(filter_table, column, str(op), tuple(values), str(by))
    except ValueError as error:
        raise _Reject(str(error)) from None


def _ways_of(check: _Check, table: str, filters: Sequence[Filter], choice: str, kind: str) -> tuple[Way, ...]:
    """The way (two for "both") that links `table` to the other tables of the filters; () when no filter is linked."""
    others = list(dict.fromkeys(f.table for f in filters if f.table != table))
    if choice == "both" and kind not in ("count", "distinct"):
        raise _Reject("way 'both' is for count or distinct only")
    if not others:
        if choice == "both":
            raise _Reject("way 'both' needs a filter on another table")
        return ()
    chosen: Way | None = None
    longer: Way | None = None
    for other in others:
        found = check.view.ways.get((min(table, other), max(table, other)), ())
        if not found:
            raise _Reject(f"no way links table '{table}' and table '{other}'")
        shortest = min(found, key=len)
        longest = max(found, key=len)
        if choice == "both":
            if len(longest) == len(shortest):
                raise _Reject(f"tables '{table}' and '{other}' have only one way, so 'both' is not possible")
            candidates = (shortest, longest)
        elif choice == "long":
            if len(longest) == len(shortest):
                raise _Reject(f"tables '{table}' and '{other}' have no longer way")
            candidates = (longest,)
        elif choice == "short" or len(found) == 1:
            candidates = (shortest,)
        else:
            raise _Reject(f"tables '{table}' and '{other}' have more than one way: give 'way' as short, long or both")
        if chosen is None:
            chosen, longer = candidates[0], candidates[-1]
        elif candidates[0] != chosen or candidates[-1] != longer:
            raise _Reject(f"table '{other}' is not linked to '{table}' by the same way as the other tables")
    assert chosen is not None and longer is not None
    return (chosen, longer) if choice == "both" else (chosen,)


def _unit(check: _Check, table: str, raw: object, required: bool) -> tuple[str, ...]:
    if raw is None:
        raw = []
    if not isinstance(raw, list) or len(raw) > check.settings.max_key:
        raise _Reject(f"'unit' must be a list of at most {check.settings.max_key} column names")
    unit = tuple(_column(check, table, name, "a column of 'unit'") for name in raw)
    if required and not unit:
        raise _Reject("'unit' needs at least one column")
    return unit


def _clock(raw: object, what: str) -> time:
    match = _CLOCK.fullmatch(raw.strip()) if isinstance(raw, str) else None
    if match is None:
        raise _Reject(f"{what} {raw!r} is not a time HH:MM")
    return time(int(match[1]), int(match[2]))


def _windows(check: _Check, raw: object) -> tuple[Window, ...]:
    if not isinstance(raw, list) or not raw or len(raw) > check.settings.max_windows:
        raise _Reject(f"'windows' must be a list of 1 to {check.settings.max_windows} windows")
    found = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise _Reject("a window must be an object with start and end")
        _unknown_keys(item, ("start", "end"), "a window")
        found.append(Window(_clock(item.get("start"), "the start of a window"),
                            _clock(item.get("end"), "the end of a window")))
    return tuple(found)


def _weekdays(raw: object) -> frozenset[int] | None:
    if raw is None or raw == []:
        return None
    if not isinstance(raw, list) or not all(isinstance(w, str) for w in raw):
        raise _Reject("'weekdays' must be a list of day names")
    days = [weekday_of_label(w) for w in raw]
    if None in days:
        wrong = ", ".join(repr(w) for w, d in zip(raw, days) if d is None)
        raise _Reject(f"{wrong} is not an English day name")
    return frozenset(d for d in days if d is not None)


def _key(check: _Check, table: str, raw: object, required: bool) -> tuple[tuple[str, str], ...]:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping) or len(raw) > check.settings.max_key:
        raise _Reject(f"'key' must be an object of at most {check.settings.max_key} columns")
    if required and not raw:
        raise _Reject("'key' needs at least one column")
    pairs = []
    for name, value in raw.items():
        if not _scalar(value) or not str(value).strip():
            raise _Reject(f"the value of key column {name!r} must be a text or a number")
        pairs.append((_column(check, table, name, "a key column"), str(value).strip()))
    return tuple(pairs)


def _date(raw: object) -> date:
    if not isinstance(raw, str) or not _DATE.fullmatch(raw.strip()):
        raise _Reject(f"'date' {raw!r} is not a date YYYY-MM-DD")
    try:
        return date.fromisoformat(raw.strip())
    except ValueError:
        raise _Reject(f"'date' {raw!r} is not a real date") from None


def _default_unit(check: _Check, table: str) -> tuple[str, ...]:
    """The shortest way that links `table` to another table, as the parent key of a flag."""
    found = [way for (a, b), ways in check.view.ways.items() if table in (a, b) for way in ways]
    return min(found, key=len) if found else ()


def _item(check: _Check, raw: object) -> Request:
    if not isinstance(raw, Mapping):
        raise _Reject("an item must be an object")
    _unknown_keys(raw, _ITEM_KEYS, "an item")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise _Reject(f"kind {kind!r} is not one of {', '.join(KINDS)}")
    if kind not in check.kinds:
        raise _Reject(f"kind {kind!r} is not asked for here: use {', '.join(check.kinds)}")
    for name, value in raw.items():
        if name not in ("kind", "table", *_KIND_KEYS[kind]) and value not in (None, "", [], {}):
            raise _Reject(f"the key {name!r} is not used by kind '{kind}'")
    table = _table(check, raw.get("table"))
    choice = raw.get("way", "")
    if choice not in ("", *WAYS):
        raise _Reject(f"way {choice!r} is not one of {', '.join(WAYS)}")
    if check.need_both and kind in ("count", "distinct") and choice != "both":
        raise _Reject("this part compares the two ways: give way 'both'")
    request = Request(str(kind), table, way_choice=str(choice))
    if kind in ("count", "distinct", "sum", "share", "threshold"):
        filters = raw.get("filters", [])
        if not isinstance(filters, list) or len(filters) > check.settings.max_filters:
            raise _Reject(f"'filters' must be a list of at most {check.settings.max_filters} filters")
        checked_filters = tuple(_filter(check, f, table) for f in filters)
        unit = _unit(check, table, raw.get("unit"), kind == "distinct") if kind != "sum" else ()
        request = Request(request.kind, table, unit, checked_filters, request.way_choice,
                          _ways_of(check, table, checked_filters, request.way_choice, request.kind))
    if kind in ("sum", "share", "flags", "threshold"):
        column = _column(check, table, raw.get("column"))
        if kind in ("sum", "threshold"):
            _numeric_column(check, table, column)
        request = replace(request, column=column)
    if kind == "threshold":
        request = replace(request, threshold=_number(raw.get("threshold"), "'threshold'"))
    if kind == "flags":
        unit = _unit(check, table, raw.get("unit"), False) or _default_unit(check, table)
        if not unit:
            raise _Reject("'unit' needs at least one column: the table has no way to another table")
        request = replace(request, unit=unit)
    if kind in ("on_date", "window"):
        date_column = _column(check, table, raw.get("date_column"), "'date_column'")
        time_column = _column(check, table, raw["time_column"], "'time_column'") if raw.get("time_column") else ""
        request = replace(request, date_column=date_column, time_column=time_column)
        if kind == "on_date":
            request = replace(request, day=_date(raw.get("date")))
        else:
            request = replace(request, windows=_windows(check, raw.get("windows")),
                              weekdays=_weekdays(raw.get("weekdays")))
    if kind == "lookup":
        request = replace(request, key=_key(check, table, raw.get("key"), True))
    if kind == "changes":
        if guess_change_columns(check.ts.table(table).columns) is None:  # type: ignore[union-attr]
            raise _Reject(f"table '{table}' does not look like a table of changes")
        request = replace(request, key=_key(check, table, raw.get("key"), False))
    return request


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:max(limit - 3, 0)] + "..."


def checked(reply: object, view: AskView, ts: TableSet, codebook: Codebook, settings: AskSettings = AskSettings(),
            kinds: Sequence[str] = KINDS, need_both: bool = False) -> tuple[list[Request], list[str]]:
    """Checks a reply on the data: the valid requests, and a reason for every rejected item (or for the whole reply).
    Inputs: the reply (the model's JSON), the view it was shown, the table set and codebook it is checked on, the
    settings. `kinds` are the kinds this reply may hold (an item of another kind is rejected); `need_both` makes a
    count or distinct without way "both" rejected. Every reason is cut to `max_reason` characters. A reply that is not an object with a list "requests", or that has another key, is rejected whole. An
    item beyond `max_requests` is rejected; an item with an unknown key, table, column, operator, label that was not
    offered, code that is nowhere, bad number, date, time or day name, or a way that does not exist, is rejected with
    its reason; the other items stay. Never raises."""
    if not isinstance(reply, Mapping) or not isinstance(reply.get("requests"), list):
        return [], ["the reply must be an object with a list 'requests'"]
    if set(reply) != {"requests"}:
        extra = sorted(str(k) for k in reply if k != "requests")
        return [], [f"the reply has unknown key(s) {', '.join(extra)}"]
    check = _Check(view, ts, codebook, settings, tuple(kinds), need_both)
    valid: list[Request] = []
    reasons: list[str] = []
    items = reply["requests"]
    for number, raw in enumerate(items[:settings.max_requests], 1):
        try:
            valid.append(_item(check, raw))
        except _Reject as reason:
            reasons.append(f"request {number}: {reason}")
    if len(items) > settings.max_requests:
        reasons.append(f"{len(items) - settings.max_requests} items beyond the limit of {settings.max_requests} "
                       "were left out")
    return valid, [_cut(reason, settings.max_reason) for reason in reasons[:settings.max_requests]]


def run(requests: Sequence[Request], ts: TableSet, convention: DateConvention | None = None) -> list[Fact]:
    """Runs checked requests with the tools of the family; the facts of every request in order. A request that the
    data cannot answer gives the tool's own "cannot be determined" fact."""
    facts: list[Fact] = []
    for request in requests:
        table = ts.table(request.table)
        if table is None:
            continue
        count = Count(request.table, request.unit or None, request.filters, request.ways[0] if request.ways else None)
        key = dict(request.key)
        if request.kind in ("count", "distinct") and request.way_choice == "both":
            facts += compare_ways(ts, count, request.ways)
        elif request.kind in ("count", "distinct"):
            facts += count_facts(ts, count)
        elif request.kind == "sum":
            facts += sum_facts(ts, count, request.column)
        elif request.kind == "share":
            facts += share_facts(ts, count, request.column)
        elif request.kind == "flags":
            facts += flag_facts(ts, request.table, request.column, request.unit)
        elif request.kind == "threshold":
            facts += threshold_facts(ts, count, request.column, request.threshold or 0.0)
        elif request.kind == "on_date":
            facts += count_on_date(table.columns, request.table, request.date_column, request.day,  # type: ignore[arg-type]
                                   convention, request.time_column)
        elif request.kind == "window":
            facts += window_count_facts(table.columns, request.table, request.date_column, request.windows,
                                        request.weekdays, convention, request.time_column)
        elif request.kind == "lookup":
            facts += lookup_facts(ts, request.table, key)
        elif request.kind == "changes":
            spec: ChangeColumns | None = guess_change_columns(table.columns)
            if spec is not None:
                facts += change_facts(table.columns, request.table, spec, key or None, convention=convention)
    return facts


def _tables_text(view: AskView, settings: AskSettings) -> str:
    lines = []
    for name in sorted(view.tables):
        columns, rows = view.tables[name]
        shown = ", ".join(list(columns)[:settings.max_columns])
        more = f" (and {len(columns) - settings.max_columns} more)" if len(columns) > settings.max_columns else ""
        lines.append(f"{name}: {shown}{more}; {rows} rows")
    return NL.join(lines) or EMPTY


def _ways_text(view: AskView) -> str:
    lines = []
    for (a, b), ways in sorted(view.ways.items()):
        shortest, longest = min(ways, key=len), max(ways, key=len)
        text = (f"short = {way_text(shortest)}; long = {way_text(longest)}" if len(longest) > len(shortest)
                else f"short = {way_text(shortest)} (no longer way)")
        lines.append(f"{a} - {b}: {text}")
    return NL.join(lines) or EMPTY


def _terms_text(view: AskView, settings: AskSettings) -> str:
    lines = [f"{match.table + '.' if match.table else ''}{match.field}: {match.code} = {match.label}"
             for match in view.matches[:settings.max_terms]]
    return NL.join(lines) or EMPTY


def ask_facts(ask: FamilyAsk, view: AskView, ts: TableSet, codebook: Codebook, convention: DateConvention | None,
              settings: AskSettings = AskSettings(), kinds: Sequence[str] = KINDS, need_both: bool = False
              ) -> list[Fact]:
    """The facts of the optional call: asks the model for a request, checks it, runs the valid items.
    Inputs: `ask` (the family's budgeted call), the view, the table set, the codebook, the date convention the guides
    gave (or None) and the settings. Output: the facts of the valid requests in order. When the first reply gave
    nothing valid and was rejected, a second call (up to `settings.attempts`) carries the reasons. A reply that is
    None gives no facts; when nothing valid came at the end, one "cannot be determined" fact per reason of the last
    reply. An empty list of requests is a valid reply that asks for nothing."""
    schema = request_schema(settings, kinds)
    allowed = ", ".join(kinds) + (' (give way "both")' if need_both else "")
    guide = view.guide_text[:settings.guide_max_chars].strip() or EMPTY
    reasons: list[str] = []
    for _ in range(max(settings.attempts, 1)):
        prompt = ask.prompts.fill("linked_ask", question=view.question_text.strip() or EMPTY, guide=guide,
                                  tables=_tables_text(view, settings), ways=_ways_text(view),
                                  terms=_terms_text(view, settings), kinds=allowed, previous=NL.join(reasons) or EMPTY)
        reply = ask(ask.prompts.fill("linked_ask_system"), prompt, schema, settings.max_tokens)
        if reply is None:
            return []
        valid, reasons = checked(reply, view, ts, codebook, settings, kinds, need_both)
        if valid:
            return run(valid, ts, convention)
        if not reasons:
            return []
    return [Fact("count", "requested computation: cannot be determined", None, "", (), reason) for reason in reasons[:settings.max_requests]]
