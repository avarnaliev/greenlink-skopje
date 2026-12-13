"""The grid types of the typed-parts path (family F02, experiment): what a question about a pair of tables, a coarse one
(one row per date) and a fine one (one row per date and sub-key label), asks about their grid, period, counts, flags,
record numbers, identities and agreement.

Each type is a function `(ctx, q) -> list[Fact]`: the answer fact first, every fact with a plain-English sentence. All
parameters come from the `PartQuery` at answer time; nothing about a real data set is known here. Pure functions, no
I/O, no model; missing data gives no facts, or a fact that says it cannot be determined.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date, timedelta
from itertools import combinations

from genai_skopje.tables.base import (ROW_KEY, DateKey, Fact, Row, RowRef, Tables, column_kind, column_names,
                                      measure_columns, normalize_name, parse_number, row_date, row_subkey)
from genai_skopje.tables.documents import flatten_json
from genai_skopje.tables.glossary import legend
from genai_skopje.tables.grid import _compact_labels
from genai_skopje.tables.typed_docs import statement_lines
from genai_skopje.tables.typedbase import PartQuery, TypedContext, TypedFn, answer_fact, asked_order, ordered, shown

__all__ = ["GRID_TYPES", "date_grid", "grid_overall", "period", "record_count_vs_stated", "row_flags",
           "index_meaning", "identity", "agreement"]

_MAX_DATES = 3
_MAX_FACTS = 8
_MAX_CODES = 12
_MAX_STATED = 3
_MAX_DOCUMENT_HITS = 3
_MAX_NUMBERS = 2
_COUNT_TOLERANCE = 0.01
_REL_TOLERANCE = 1e-9
_FIRST_LAST_WORDS = ("first", "last", "earliest", "latest")
# A line or JSON field that speaks of missing values, a field name such as `has_missing_values` included.
_MISSING = re.compile(r"missing|null|blank", re.IGNORECASE)
_RANGE_WORDS = ("range", "period", "from", "to", "span", "spans", "between", "covers", "cover", "covered", "start",
                "end")
_COUNT_WORDS = ("rows", "row", "records", "record", "many", "absent", "missing", "lack", "lacks", "count", "number")
_COUNT_NUMBER = re.compile(r"(?<![\w.:/-])(\d+(?:,\d{3})*)(?![\w:/-]|\.\d)")


# ---------------------------------------------------------------- helpers


def _n(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def _listed(items: list[str], cap: int, sep: str = "; ") -> str:
    text = sep.join(items[:cap])
    return text if len(items) <= cap else f"{text}{sep}and {len(items) - cap} more"


def _row_number(row: Row) -> int | None:
    text = row.get(ROW_KEY, "")
    return int(text) if text.isdigit() else None


def _label_key(label: str) -> tuple[int, int, str]:
    return (0, int(label), label) if label.isascii() and label.isdigit() else (1, 0, label)


def _ordered(ctx: TypedContext) -> list[str]:
    """The coarse table, the fine table, then the others by name."""
    first = [s for s in (ctx.coarse(), ctx.fine()) if s is not None]
    return first + sorted(s for s in ctx.tables.tables if s not in first)


def _dated(ctx: TypedContext) -> list[tuple[str, DateKey]]:
    out = []
    for stem in (ctx.coarse(), ctx.fine()):
        key = ctx.key(stem) if stem is not None else None
        if key is not None:
            out.append((stem, key))
    return out


def _by_date(ctx: TypedContext, stem: str) -> dict[date, list[Row]]:
    cache = ctx._cache.setdefault("grid_by_date", {})
    if stem not in cache:
        built: dict[date, list[Row]] = {}
        key = ctx.key(stem)
        if key is not None:
            for row in ctx.tables.rows(stem):
                day = row_date(row, key)
                if day is not None:
                    built.setdefault(day, []).append(row)
        cache[stem] = built
    return cache[stem]


def _columns(ctx: TypedContext, stem: str) -> tuple[str, ...]:
    cache = ctx._cache.setdefault("grid_columns", {})
    if stem not in cache:
        cache[stem] = column_names(ctx.tables.rows(stem))
    return cache[stem]


def _resolve(ctx: TypedContext, stem: str, name: str) -> str | None:
    """The column of a table that a name from the question points to (same name, or the same up to case and spaces)."""
    columns = _columns(ctx, stem)
    if name in columns:
        return name
    wanted = normalize_name(name)
    return next((c for c in columns if normalize_name(c) == wanted), None)


def _union_labels(ctx: TypedContext, stem: str) -> set[str]:
    key = ctx.key(stem)
    return {label for rows in _by_date(ctx, stem).values() for r in rows
            if (label := row_subkey(r, key)) is not None}


def _num(value: int | float, q: PartQuery) -> str:
    return shown(value, q.decimals)


def _date_ref(ctx: TypedContext, stem: str) -> tuple[RowRef, ...]:
    key = ctx.key(stem)
    return (RowRef(stem, None, key.date_column if key else ""),)


# ---------------------------------------------------------------- date_grid


def date_grid(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    coarse, fine = ctx.coarse(), ctx.fine()
    union = _union_labels(ctx, fine) if fine is not None else set()
    facts: list[Fact] = []
    for day in q.dates[:_MAX_DATES]:
        facts.extend(_date_facts(ctx, day, coarse, fine, union, q.text))
    return facts


def _date_facts(ctx: TypedContext, day: date, coarse: str | None, fine: str | None, union: set[str],
                text: str = "") -> list[Fact]:
    when = day.isoformat()
    cap = ctx.limits.max_list
    out: list[Fact] = []
    edges: list[Fact] = []
    if fine is None:
        if coarse is None:
            return out
        count = len(ctx.rows_on(coarse, day))
        return [answer_fact("grid", f"rows of table {coarse} on {when}", count, "rows", _date_ref(ctx, coarse), "",
                            f"On {when}, table {coarse} has {_n(count, 'row')}.")]
    key = ctx.key(fine)
    rows = ctx.rows_on(fine, day)
    present = {label for r in rows if (label := row_subkey(r, key)) is not None}
    absent = union - present
    absent_text = _compact_labels(absent, cap) if absent else "none"
    refs = tuple(RowRef(fine, _row_number(r), key.subkey_column or "") for r in rows[:2]) or _date_ref(ctx, fine)
    out.append(answer_fact("grid", f"rows of table {fine} on {when}", len(rows), "rows", refs,
                           f"absent labels: {absent_text}",
                           f"On {when}, table {fine} has {_n(len(rows), 'row')} (of the usual {len(union)} labels); "
                           f"absent labels: {absent_text}."))
    if present:
        by_label = sorted(present, key=_label_key)
        edges.append(answer_fact("grid", f"first and last label present in table {fine} on {when}",
                               f"{by_label[0]} to {by_label[-1]}", "", refs, "",
                               f"On {when}, the first label present in table {fine} is {by_label[0]} and the last is "
                               f"{by_label[-1]}."))
    else:
        edges.append(answer_fact("grid", f"labels present in table {fine} on {when}", 0, "labels", refs, "",
                                 f"On {when}, no label is present in table {fine}."))
    # The part asks first for what it names first: the counts or the first and last label.
    out = ordered({"count": out, "edges": edges}, text, {"count": _COUNT_WORDS, "edges": _FIRST_LAST_WORDS})
    if coarse is not None:
        has = bool(ctx.rows_on(coarse, day))
        out.append(answer_fact("grid", f"a row of table {coarse} on {when}", "yes" if has else "no", "",
                               _date_ref(ctx, coarse), "",
                               f"On {when}, table {coarse} has " + ("a row for that date." if has else
                                                                    "no row for that date.")))
    return out


# ---------------------------------------------------------------- grid_overall


def grid_overall(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    """What the part asks for first (absent pairs, affected dates, the documents' statement on missing values, blank
    cells, duplicates), then the secondary facts (calendar dates without a row, dates in only one table)."""
    coarse, fine = ctx.coarse(), ctx.fine()
    pairs = _pair_facts(ctx, fine) if fine is not None else []
    blank = _blank_fact(ctx, _ordered(ctx))
    # One fact per item the part may ask for, the item it names first first; with no word of the part, in this order.
    items = {"pairs": pairs[:1], "statement": [f for f in (_missing_statement(ctx),) if f is not None],
             "dates": pairs[1:2], "duplicates": pairs[2:], "blank": [blank] if blank is not None else []}
    words = {"pairs": ("absent", "pair", "pairs", "expected"), "statement": ("document", "documents", "state", "says",
                                                                               "say", "stated", "states", "values"),
             "dates": ("date", "dates", "affected", "lack", "lacks"), "duplicates": ("duplicate", "duplicates",
                                                                                      "repeated"),
             "blank": ("blank", "blanks", "empty", "cell", "cells", "null")}
    asked = ordered(items, q.text, words)
    secondary = [_gap_fact(ctx, stem) for stem, _ in _dated(ctx)]
    if coarse is not None and fine is not None:
        secondary.append(_mismatch_fact(ctx, coarse, fine))
    return [f for f in (*asked, *secondary) if f is not None][:_MAX_FACTS]


def _missing_statement(ctx: TypedContext) -> Fact | None:
    """What the documents say about missing values, next to the count of absent rows: a blank cell and an absent row
    are different things, and the documents may speak of either."""
    lines = statement_lines(ctx.documents, _MISSING, _MAX_DOCUMENT_HITS)
    if not lines:
        return None
    structured = {name for name, text in ctx.documents if flatten_json(text) is not None}
    parts = [f"{name} states: {line}" if name in structured else f'{"D" if i == 0 else "d"}ocument {name} says: "{line}"'
             for i, (name, line) in enumerate(lines)]
    text = "; ".join(parts)
    return answer_fact("grid", "what the documents say about missing values", len(lines), "statements", (), "",
                       text if text.endswith(".") else f"{text}.")


def _pair_facts(ctx: TypedContext, fine: str) -> list[Fact]:
    key = ctx.key(fine)
    sub = key.subkey_column
    cap = ctx.limits.max_shown
    by_date = _by_date(ctx, fine)
    labels_on: dict[date, set[str]] = {}
    pairs: Counter = Counter()
    for day, rows in by_date.items():
        for r in rows:
            label = row_subkey(r, key)
            if label is not None:
                labels_on.setdefault(day, set()).add(label)
                pairs[(day, label)] += 1
    union = {label for found in labels_on.values() for label in found}
    expected = len(by_date) * len(union)
    absent = expected - len(pairs)
    ordered = sorted(union, key=_label_key)
    listed: list[str] = []
    for day in sorted(by_date):
        for label in ordered:
            if len(listed) < cap and label not in labels_on.get(day, ()):
                listed.append(f"{day.isoformat()}/{label}")
    ref = (RowRef(fine, None, sub or ""),)
    facts = [answer_fact("grid", f"absent (date, {sub}) pairs in table {fine}", absent, "pairs", ref,
                         _listed(listed, cap, ", ") if absent else "",
                         f"In table {fine}, {absent} of the {expected} expected ({key.date_column}, {sub}) pairs are "
                         f"absent ({_n(len(by_date), 'date')} x {_n(len(union), 'label')}).")]
    affected = [(day, len(union) - len(labels_on.get(day, ()))) for day in sorted(by_date)
                if len(labels_on.get(day, ())) < len(union)]
    if affected:
        items = [f"{day.isoformat()} ({k} absent)" for day, k in affected]
        verb = "lacks" if len(affected) == 1 else "lack"
        sentence = (f"{_n(len(affected), 'date')} of table {fine} {verb} some labels: "
                    f"{_listed(items, cap, ', ')}.")
    else:
        sentence = f"No date of table {fine} lacks a label."
    facts.append(answer_fact("grid", f"dates of table {fine} that lack some {sub} labels", len(affected), "dates",
                             ref, "", sentence))
    duplicates = sum(1 for c in pairs.values() if c > 1)
    facts.append(answer_fact("grid", f"duplicate (date, {sub}) pairs in table {fine}", duplicates, "pairs", ref, "",
                             f"Table {fine} has {_n(duplicates, 'duplicate pair')} of ({key.date_column}, {sub})."))
    return facts


def _gap_fact(ctx: TypedContext, stem: str) -> Fact | None:
    by_date = _by_date(ctx, stem)
    if not by_date:
        return None
    first, last = min(by_date), max(by_date)
    gaps = [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)
            if first + timedelta(days=i) not in by_date]
    span = f"between {first.isoformat()} and {last.isoformat()}"
    if gaps:
        sentence = (f"Table {stem} has {_n(len(gaps), 'calendar date')} without a row {span}: "
                    f"{_listed(gaps, ctx.limits.max_shown, ', ')}.")
    else:
        sentence = f"Table {stem} has no calendar date without a row {span}."
    return answer_fact("grid", f"calendar dates without a row in table {stem}", len(gaps), "dates",
                       _date_ref(ctx, stem), "", sentence)


def _mismatch_fact(ctx: TypedContext, coarse: str, fine: str) -> Fact:
    left, right = set(_by_date(ctx, coarse)), set(_by_date(ctx, fine))
    items = [f"{d.isoformat()} (only in {coarse})" for d in sorted(left - right)]
    items += [f"{d.isoformat()} (only in {fine})" for d in sorted(right - left)]
    items.sort(key=lambda text: text[:10])
    ref = _date_ref(ctx, coarse) + _date_ref(ctx, fine)
    if not items:
        return answer_fact("grid", f"dates present in only one of table {coarse} and table {fine}", 0, "dates", ref,
                           "", f"Tables {coarse} and {fine} have the same dates.")
    verb = "is" if len(items) == 1 else "are"
    return answer_fact("grid", f"dates present in only one of table {coarse} and table {fine}", len(items), "dates",
                       ref, "", f"Of the dates of tables {coarse} and {fine}, {len(items)} {verb} in only one "
                       f"table: {_listed(items, ctx.limits.max_shown, ', ')}.")


def _blank_fact(ctx: TypedContext, stems: Sequence[str]) -> Fact | None:
    """The blank cells of all the tables in one fact: `T1 0, T2 1 (column 1)`."""
    parts: list[str] = []
    total = 0
    first: RowRef | None = None
    refs: list[RowRef] = []
    for stem in stems:
        rows = ctx.tables.rows(stem)
        if not rows:
            continue
        per_column: Counter = Counter()
        for row in rows:
            for column in _columns(ctx, stem):
                if not row.get(column, "").strip():
                    per_column[column] += 1
                    first = first or RowRef(stem, _row_number(row), column)
        count = sum(per_column.values())
        total += count
        refs.append(RowRef(stem))
        items = [f"{c} {per_column[c]}" for c in _columns(ctx, stem) if per_column[c]]
        parts.append(f"{stem} {count}" + (f" ({_listed(items, ctx.limits.max_shown, ', ')})" if items else ""))
    if not parts:
        return None
    return answer_fact("grid", "blank cells", total, "cells", (first,) if first else tuple(refs), "",
                       f"Blank cells: {', '.join(parts)}.")


# ---------------------------------------------------------------- period


def period(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    ranges: list[Fact] = []
    counts: list[Fact] = []
    for stem, key in _dated(ctx):
        by_date = _by_date(ctx, stem)
        if not by_date:
            continue
        first, last = min(by_date), max(by_date)
        span = f"{first.isoformat()} to {last.isoformat()}"
        if key.subkey_column is not None:
            low = _edge_label(by_date[first], key, min)
            high = _edge_label(by_date[last], key, max)
            text = (f"Table {stem} runs from {first.isoformat()} ({key.subkey_column} {low}) to "
                    f"{last.isoformat()} ({key.subkey_column} {high}).")
        else:
            text = f"Table {stem} runs from {span}."
        ranges.append(answer_fact("grid", f"period of table {stem}", span, "", _date_ref(ctx, stem), "", text))
        rows = ctx.tables.count(stem)
        counts.append(answer_fact("grid", f"rows and distinct dates of table {stem}", rows, "rows",
                                  _date_ref(ctx, stem), f"{len(by_date)} distinct dates",
                                  f"Table {stem} has {_n(rows, 'row')} on {len(by_date)} distinct dates."))
    codes = (*q.columns, "code", "codes", "legend")
    words = {"codes": codes, "range": _RANGE_WORDS, "count": _COUNT_WORDS}
    groups = {"codes": _code_facts(ctx, q), "range": ranges, "count": counts}
    base = ordered({"codes": groups["codes"], "range": ranges + counts}, q.text, words)
    # The first fact of each item the part asks for, in the order it asks, so that they all come first.
    heads = [groups[subject][0] for subject in asked_order(q.text, words) if groups[subject]]
    return (heads + [fact for fact in base if fact not in heads])[:_MAX_FACTS]


def _edge_label(rows: list[Row], key: DateKey, pick) -> str:
    labels = [label for r in rows if (label := row_subkey(r, key)) is not None]
    return pick(labels, key=_label_key) if labels else ""


def _code_facts(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    facts: list[Fact] = []
    seen: set[str] = set()
    for name in q.columns:
        resolved = None
        for stem, key in _dated(ctx):
            column = _resolve(ctx, stem, name)
            if column is None:
                continue
            resolved = resolved or column
            fact = _code_fact(ctx, stem, key, column)
            if fact is not None:
                facts.append(fact)
        if resolved is not None and resolved not in seen:
            seen.add(resolved)
            for doc, codes in legend(ctx.documents, resolved):
                text = "; ".join(f"{k} = {v}" for k, v in codes.items())
                facts.append(answer_fact("grid", f"legend of {resolved} in document {doc}", text, "", (), "",
                                         f"Document {doc} says the codes of {resolved} are: {text}."))
    return facts


def _code_fact(ctx: TypedContext, stem: str, key: DateKey, column: str) -> Fact | None:
    rows = ctx.tables.rows(stem)
    if column in (key.date_column, key.subkey_column) or column_kind(rows, column) != "int":
        return None
    found: dict[int, set[date]] = {}
    for row in rows:
        value = parse_number(row.get(column, "").strip())
        day = row_date(row, key)
        if isinstance(value, int) and day is not None:
            found.setdefault(value, set()).add(day)
    if not found or len(found) > _MAX_CODES:
        return None
    parts = []
    single = True
    for code in sorted(found):
        years = sorted({d.year for d in found[code]})
        if len(years) == 1:
            parts.append(f"{code} -> year {years[0]}")
            continue
        single = False
        months = sorted({d.month for d in found[code]})
        extra = f" (always month {months[0]})" if len(months) == 1 else f" (months {', '.join(map(str, months))})"
        parts.append(f"{code} -> years {', '.join(map(str, years))}{extra}")
    return answer_fact("grid", f"year of each code of column {column} in table {stem}", "yes" if single else "no", "",
                       (RowRef(stem, None, column),), "",
                       f"In table {stem}, column {column}: {_listed(parts, ctx.limits.max_list)}.")


# ---------------------------------------------------------------- record_count_vs_stated


def record_count_vs_stated(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    stems = sorted(ctx.tables.tables)
    if not stems:
        return []
    counts = {s: ctx.tables.count(s) for s in stems}
    facts: list[Fact] = []
    for stated in q.stated_counts[:_MAX_STATED]:
        stem = _closest(stems, counts, stated)
        diff = stated - counts[stem]
        facts.append(answer_fact("inventory", f"stated count {stated} against the rows of table {stem}", diff, "rows",
                                 (RowRef(stem),), "",
                                 f"The stated count {stated} is closest to table {stem} ({_n(counts[stem], 'row')}); "
                                 f"stated minus actual = {diff}."))
    facts.extend(_document_counts(ctx, stems, counts))
    for stem in stems:
        facts.append(answer_fact("inventory", f"rows of table {stem}", counts[stem], "rows", (RowRef(stem),), "",
                                 f"Table {stem} has {_n(counts[stem], 'row')}."))
    return facts[:_MAX_FACTS]


def _closest(stems: list[str], counts: dict[str, int], stated: int) -> str:
    return min(stems, key=lambda s: (abs(stated - counts[s]), s))


def _document_counts(ctx: TypedContext, stems: list[str], counts: dict[str, int]) -> list[Fact]:
    facts: list[Fact] = []
    seen: set[tuple[str, int, str]] = set()
    for name, text in ctx.documents:
        lines = flatten_json(text)
        body = text if lines is None else "\n".join(lines)
        for match in _COUNT_NUMBER.finditer(body):
            stated = int(match.group(1).replace(",", ""))
            near = [s for s in stems if counts[s] > 0 and abs(stated - counts[s]) <= _COUNT_TOLERANCE * counts[s]]
            if not near or (name, stated, near[0]) in seen:
                continue
            stem = _closest(near, counts, stated)
            seen.add((name, stated, near[0]))
            diff = stated - counts[stem]
            facts.append(answer_fact("inventory", f"count of records stated in document {name}", diff, "rows",
                                     (RowRef(stem),), f"{stated} against table {stem}",
                                     f"Document {name} states {stated}, about the {_n(counts[stem], 'row')} of "
                                     f"table {stem} (stated minus actual = {diff})."))
            if len(facts) >= _MAX_DOCUMENT_HITS:
                return facts
    return facts


# ---------------------------------------------------------------- row_flags


def row_flags(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    """The flags the part (or the question) names, one fact each with its value and legend meaning, for every date,
    then the other flag columns, then the comparison of the fine table."""
    coarse, fine = ctx.coarse(), ctx.fine()
    dates = q.dates[:_MAX_DATES]
    if coarse is None or not dates:
        return []
    named, auto = _flag_columns(ctx, coarse, q)
    columns = named + auto
    share = max(_MAX_FACTS // len(dates), 2)
    keep = columns[:share - (1 if fine is not None else 0)]
    first: list[Fact] = []
    others: list[Fact] = []
    fines: list[Fact] = []
    for day in dates:
        when = day.isoformat()
        rows = ctx.rows_on(coarse, day)
        if not rows:
            first.append(answer_fact("grid", f"row of table {coarse} on {when}", "none", "", _date_ref(ctx, coarse),
                                     "", f"On {when}, table {coarse} has no row."))
            continue
        row = rows[0]
        first.extend(_flag_fact(ctx, coarse, row, column, when) for column in keep if column in named)
        others.extend(_flag_fact(ctx, coarse, row, column, when) for column in keep if column not in named)
        if fine is not None and keep:
            fines.append(_fine_fact(ctx, coarse, fine, row, keep, day))
    return first + others + fines


_WEEKDAY = re.compile(r"\b(?:weekdays?|days?\s+of\s+(?:the\s+)?week|day-of-week)\b", re.IGNORECASE)
_WEEK_COLUMN = re.compile(r"week|day", re.IGNORECASE)


def _spot(text: str, column: str) -> int:
    """Where the part names the column (its words may be joined by a space or an underscore); after the text when it
    does not."""
    words = re.escape(column).replace("_", "[ _]").replace(r"\_", "[ _]")
    found = re.search(rf"(?<![A-Za-z0-9]){words}(?![A-Za-z0-9])", text, re.IGNORECASE)
    return found.start() if found else len(text) + 1


def _flag_columns(ctx: TypedContext, coarse: str, q: PartQuery) -> tuple[list[str], list[str]]:
    """(the columns the part or the question names, the columns that look like flags) of the coarse table."""
    rows = ctx.tables.rows(coarse)
    key = ctx.key(coarse)
    skip = {key.date_column, key.subkey_column}
    named: list[str] = []
    for name in (*q.flags, *q.columns, *q.question_columns):
        column = _resolve(ctx, coarse, name)
        if column is not None and column not in skip and column not in named:
            named.append(column)
    weekday = _WEEKDAY.search(q.text)
    spots = {column: _spot(q.text, column) for column in named}
    if weekday is not None:
        for column in _columns(ctx, coarse):
            described = f"{column} {ctx.glossary.get(column, '')}"
            if (column not in skip and column not in named and column_kind(rows, column) == "int"
                    and _WEEK_COLUMN.search(described)):
                named.append(column)
                spots[column] = weekday.start()
    named.sort(key=lambda column: spots[column])
    auto = []
    for column in _columns(ctx, coarse):
        if column in skip or column in named or column_kind(rows, column) != "int":
            continue
        distinct = len({r.get(column, "").strip() for r in rows} - {""})
        if 0 < distinct <= _MAX_CODES and distinct < len(rows):
            auto.append(column)
    return named, auto


def _meaning(ctx: TypedContext, column: str, value: str) -> str | None:
    for _, codes in legend(ctx.documents, column):
        if value in codes:
            return codes[value]
    return None


def _flag_fact(ctx: TypedContext, coarse: str, row: Row, column: str, when: str) -> Fact:
    value = row.get(column, "").strip()
    ref = (RowRef(coarse, _row_number(row), column),)
    if not value:
        return answer_fact("grid", f"{column} in table {coarse} on {when}", "blank", "", ref, "",
                           f"On {when}, {column} in table {coarse} is blank.")
    meaning = _meaning(ctx, column, value)
    tail = f" ({meaning})" if meaning else ""
    return answer_fact("grid", f"{column} in table {coarse} on {when}", value, "", ref, meaning or "",
                       f"On {when}, {column} in table {coarse} is {value}{tail}.")


def _fine_fact(ctx: TypedContext, coarse: str, fine: str, row: Row, columns: list[str], day: date) -> Fact:
    when = day.isoformat()
    rows = ctx.rows_on(fine, day)
    ref = _date_ref(ctx, fine)
    if not rows:
        return answer_fact("grid", f"rows of table {fine} on {when}", 0, "rows", ref, "",
                           f"On {when}, table {fine} has no rows.")
    differ, same = [], []
    for column in columns:
        fine_column = _resolve(ctx, fine, column)
        if fine_column is None:
            continue
        values = list(dict.fromkeys(r.get(fine_column, "").strip() for r in rows))
        wanted = row.get(column, "").strip()
        if values == [wanted]:
            same.append(column)
        else:
            differ.append(f"{column} ({', '.join(values)} vs {wanted})")
    head = f"On {when}, table {fine} ({_n(len(rows), 'row')})"
    if differ:
        tail = f"; same for: {', '.join(same)}" if same else ""
        text = f"{head} differs from table {coarse} in: {', '.join(differ)}{tail}."
    else:
        text = f"{head} carries the same values as table {coarse} for: {', '.join(same)}."
    return answer_fact("grid", f"values of table {fine} against table {coarse} on {when}",
                       "differ" if differ else "same", "", ref, "", text)


# ---------------------------------------------------------------- index_meaning


def index_meaning(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    stems = [s for s in _ordered(ctx) if ctx.tables.rows(s)]
    if not stems:
        return []
    columns = _index_columns(ctx, stems, q)
    numbers = []
    for name, value in q.numbers[:_MAX_NUMBERS]:
        wanted = int(value) if float(value).is_integer() else value
        named = [name] if any(_resolve(ctx, s, name) for s in stems) else columns
        for column in named:
            numbers.extend(_number_facts(ctx, q, stems, column, wanted))
    running = [f for f in (_running_fact(ctx, stems, c) for c in columns) if f is not None]
    ident = _identification_fact(ctx)
    tail = [ident] if ident is not None else []
    return ((numbers + tail + running) if numbers else (running + tail))[:_MAX_FACTS]


def _running(rows: tuple[Row, ...], column: str) -> bool:
    return all(parse_number(row.get(column, "").strip()) == i for i, row in enumerate(rows, 1))


def _index_columns(ctx: TypedContext, stems: list[str], q: PartQuery) -> list[str]:
    if q.columns:
        return list(dict.fromkeys(q.columns))
    names: dict[str, None] = {}
    for stem in stems:
        names.update(dict.fromkeys(_columns(ctx, stem)))
    found = []
    for name in names:
        have = [(s, c) for s in stems if (c := _resolve(ctx, s, name)) is not None]
        if len(have) >= 2 and all(_running(ctx.tables.rows(s), c) for s, c in have):
            found.append(name)
    return found


def _running_fact(ctx: TypedContext, stems: list[str], name: str) -> Fact | None:
    yes, no, refs = [], [], []
    for stem in stems:
        column = _resolve(ctx, stem, name)
        if column is None:
            continue
        rows = ctx.tables.rows(stem)
        refs.append(RowRef(stem, None, column))
        if _running(rows, column):
            yes.append(f"table {stem} (1 to {len(rows)})")
        else:
            no.append(f"table {stem}")
    if not yes and not no:
        return None
    if yes:
        text = f"Column {name} is a running record number in {' and in '.join(yes)}"
        text += f" but not in {' and '.join(no)}." if no else "."
    else:
        text = f"Column {name} is not a running record number in {' and '.join(no)}."
    return answer_fact("keys", f"running record number {name}", "no" if no else "yes", "", tuple(refs), "", text)


def _describe_row(ctx: TypedContext, stem: str, row: Row) -> str:
    key = ctx.key(stem)
    day = row_date(row, key) if key is not None else None
    if day is None:
        return f"row {_row_number(row)}"
    label = row_subkey(row, key)
    return day.isoformat() + (f" ({key.subkey_column} {label})" if label is not None else "")


def _number_facts(ctx: TypedContext, q: PartQuery, stems: list[str], name: str, wanted: int | float) -> list[Fact]:
    facts: list[Fact] = []
    found: list[tuple[str, str]] = []
    text = _num(wanted, q)
    for stem in stems:
        column = _resolve(ctx, stem, name)
        if column is None:
            continue
        row = next((r for r in ctx.tables.rows(stem) if parse_number(r.get(column, "").strip()) == wanted), None)
        if row is None:
            facts.append(answer_fact("keys", f"row of table {stem} with {column} = {text}", "none", "",
                                     (RowRef(stem, None, column),), "",
                                     f"In table {stem}, no row has {column} = {text}."))
            continue
        where = _describe_row(ctx, stem, row)
        found.append((stem, where))
        verb = where if where.startswith("row ") else f"the row of {where}"
        facts.append(answer_fact("keys", f"row of table {stem} with {column} = {text}", where, "",
                                 (RowRef(stem, _row_number(row), column),), "",
                                 f"In table {stem}, {column} = {text} is {verb}."))
    if len(found) >= 2:
        names = " and ".join(s for s, _ in found)
        if len({where for _, where in found}) == 1 and not found[0][1].startswith("row "):
            sentence = f"{name} = {text} is the same record in tables {names}: {found[0][1]}."
            same = "yes"
        else:
            parts = "; ".join(f"table {s} {where}" for s, where in found)
            sentence = f"{name} = {text} is not the same record in tables {names}: {parts}."
            same = "no"
        facts.append(answer_fact("keys", f"the record with {name} = {text} in the tables", same, "", (), "", sentence))
    return facts


def _identification_fact(ctx: TypedContext) -> Fact | None:
    keyed = [(s, ctx.key(s)) for s in _ordered(ctx) if ctx.key(s) is not None][:2]
    if len(keyed) < 2:
        return None
    (a, ka), (b, kb) = keyed
    parts = " and ".join(f"a row of table {s} " + (f"together with {k.subkey_column}" if k.subkey_column else "alone")
                         for s, k in keyed)
    refs = (RowRef(a, None, ka.date_column), RowRef(b, None, kb.date_column))
    if ka.date_column == kb.date_column:
        return answer_fact("keys", f"columns that identify a record in tables {a} and {b}", ka.date_column, "", refs,
                           "", f"Tables {a} and {b} share the date column {ka.date_column}; it identifies {parts}.")
    return answer_fact("keys", f"columns that identify a record in tables {a} and {b}",
                       f"{ka.date_column}, {kb.date_column}", "", refs, "",
                       f"The date columns are {ka.date_column} in table {a} and {kb.date_column} in table {b}; "
                       f"they identify {parts}.")


# ---------------------------------------------------------------- identity


def identity(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    stems = [s for s in _ordered(ctx) if ctx.tables.rows(s)]
    named = list(dict.fromkeys((*q.columns, *q.measures)))
    named = [c for c in named if any(_resolve(ctx, s, c) for s in stems)][:ctx.limits.max_identity_columns]
    share = ctx.limits.identity_min_share
    if len(named) >= 3:
        arrangements = [(a, b, c) for c in named for a, b in combinations([x for x in named if x != c], 2)]
        stats = {arr: _arrangement_stats(ctx, stems, arr) for arr in arrangements}
        stats = {arr: s for arr, s in stats.items() if s}
        chosen = [arr for arr, s in stats.items() if any(_holds(t, n, share) for _, t, n, _ in s)]
        if not chosen and stats:
            chosen = [max(stats, key=lambda arr: max((t - n) / t for _, t, n, _ in stats[arr]))]
    else:
        chosen = _found_triples(ctx, stems, named, share)
    facts = [fact for arr in chosen for fact in _identity_facts(ctx, stems, arr)]
    if not facts:
        return [answer_fact("identity", "identities c = a + b", "none", "", (), "",
                            f"No identity of the form c = a + b holds in at least {round(share * 100)}% of the rows "
                            f"among the columns considered.")]
    return facts[:_MAX_FACTS]


def _holds(total: int, failing: int, share: float) -> bool:
    return total > 0 and (total - failing) / total >= share


def _values(ctx: TypedContext, stem: str, column: str) -> list[int | float | None]:
    cache = ctx._cache.setdefault("grid_values", {})
    if (stem, column) not in cache:
        rows = ctx.tables.rows(stem)
        cache[(stem, column)] = ([parse_number(r.get(column, "").strip()) for r in rows]
                                 if column_kind(rows, column) in ("int", "float") else None)
    return cache[(stem, column)]


def _evaluate(ctx: TypedContext, stem: str, arrangement: tuple[str, str, str], share: float | None = None
              ) -> tuple[int, int, int | None] | None:
    """(rows with all three values, rows where it fails, index of the first failing row), or None. With `share` it
    stops as soon as the share can no longer be met, even if every other row held."""
    columns = [_resolve(ctx, stem, x) for x in arrangement]
    if None in columns:
        return None
    a, b, c = (_values(ctx, stem, x) for x in columns)
    if a is None or b is None or c is None:
        return None
    total, failing, first = 0, 0, None
    for index, (va, vb, vc) in enumerate(zip(a, b, c)):
        if va is None or vb is None or vc is None:
            continue
        total += 1
        if not math.isclose(va + vb, vc, rel_tol=_REL_TOLERANCE, abs_tol=_REL_TOLERANCE):
            failing += 1
            first = index if first is None else first
            if share is not None and (len(a) - failing) / len(a) < share:
                return None
    return (total, failing, first) if total else None


def _arrangement_stats(ctx: TypedContext, stems: list[str], arrangement: tuple[str, str, str]
                       ) -> list[tuple[str, int, int, int | None]]:
    out = []
    for stem in stems:
        result = _evaluate(ctx, stem, arrangement)
        if result is not None:
            out.append((stem, *result))
    return out


def _found_triples(ctx: TypedContext, stems: list[str], named: list[str], share: float
                   ) -> list[tuple[str, str, str]]:
    found: dict[tuple[str, frozenset], tuple[str, str, str]] = {}
    wanted_names = {normalize_name(n) for n in named}
    for stem in stems:
        key = ctx.key(stem)
        skip = {key.date_column, key.subkey_column} if key is not None else set()
        rows = ctx.tables.rows(stem)
        columns = []
        for column in _columns(ctx, stem):
            if column in skip or column_kind(rows, column) != "int":
                continue
            wanted = normalize_name(column) in wanted_names
            if (wanted or len(columns) < ctx.limits.max_identity_columns) and any(_values(ctx, stem, column)):
                columns.append(column)
        for a, b in combinations(columns, 2):
            for c in columns:
                if c in (a, b) or (wanted_names and not wanted_names & {normalize_name(x) for x in (a, b, c)}):
                    continue
                result = _evaluate(ctx, stem, (a, b, c), share)
                if result is not None and _holds(result[0], result[1], share):
                    found.setdefault((c, frozenset((a, b))), (a, b, c))
    return list(found.values())


def _identity_facts(ctx: TypedContext, stems: list[str], arrangement: tuple[str, str, str]) -> list[Fact]:
    a, b, c = arrangement
    facts = []
    for stem, total, failing, first in _arrangement_stats(ctx, stems, arrangement):
        rows = ctx.tables.rows(stem)
        if not failing:
            facts.append(answer_fact("identity", f"rows of table {stem} where {c} = {a} + {b} does not hold", 0,
                                     "rows", (RowRef(stem, None, c),), "",
                                     f"In table {stem}, {c} = {a} + {b} holds in all {total} rows."))
            continue
        row = rows[first]
        ca, cb, cc = (_resolve(ctx, stem, x) for x in (a, b, c))
        detail = f"row {_row_number(row)}, {a}={row.get(ca)}, {b}={row.get(cb)}, {c}={row.get(cc)}"
        facts.append(answer_fact("identity", f"rows of table {stem} where {c} = {a} + {b} does not hold",
                                 failing, "rows", (RowRef(stem, _row_number(row), cc),), "",
                                 f"In table {stem}, {c} = {a} + {b} fails in {failing} of {total} rows "
                                 f"(first: {detail})."))
    return facts


# ---------------------------------------------------------------- agreement


def _add(values: list[int | float]) -> int | float:
    return sum(values) if all(isinstance(v, int) for v in values) else math.fsum(values)


def _differs(a: int | float, b: int | float) -> bool:
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    return abs(a - b) > _REL_TOLERANCE * max(abs(a), abs(b))


def _per_date(ctx: TypedContext, stem: str, column: str) -> tuple[dict[date, int | float], int | float]:
    key = ctx.key(stem)
    per: dict[date, list[int | float]] = {}
    every: list[int | float] = []
    for row, value in ctx.numeric(stem, column):
        every.append(value)
        day = row_date(row, key)
        if day is not None:
            per.setdefault(day, []).append(value)
    return {d: _add(v) for d, v in per.items()}, _add(every)


def _measures(ctx: TypedContext, q: PartQuery, coarse: str, fine: str) -> list[tuple[str, str, str]]:
    """(name, column of the coarse table, column of the fine table) per measure to compare."""
    ckey, fkey = ctx.key(coarse), ctx.key(fine)
    cmeasures = measure_columns(ctx.tables, coarse, ckey)
    fmeasures = measure_columns(ctx.tables, fine, fkey)
    if not q.measures:
        return [(c, c, c) for c in cmeasures if c in fmeasures]
    out = []
    for name in dict.fromkeys(q.measures):
        left, right = _resolve(ctx, coarse, name), _resolve(ctx, fine, name)
        if left in cmeasures and right in fmeasures:
            out.append((name, left, right))
    return out


def agreement(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    coarse, fine = ctx.coarse(), ctx.fine()
    if coarse is None or fine is None:
        return []
    answers: list[Fact] = []
    totals: list[Fact] = []
    cap = ctx.limits.max_shown
    for name, left, right in _measures(ctx, q, coarse, fine):
        lsums, ltotal = _per_date(ctx, coarse, left)
        rsums, rtotal = _per_date(ctx, fine, right)
        shared = sorted(set(lsums) & set(rsums))
        diffs = [d for d in shared if _differs(lsums[d], rsums[d])]
        refs = (RowRef(coarse, None, left), RowRef(fine, None, right))
        both = f"tables {coarse} and {fine}"
        fact_name = f"dates where the per-date sums of {name} differ between table {coarse} and table {fine}"
        if not shared:
            answers.append(answer_fact("agreement", fact_name, "none", "", refs, "",
                                       f"For {name}, {both} share no date."))
        elif diffs:
            items = [f"{d.isoformat()} ({_num(lsums[d], q)} vs {_num(rsums[d], q)}, "
                     f"diff {_num(lsums[d] - rsums[d], q)})" for d in diffs]
            answers.append(answer_fact("agreement", fact_name, len(diffs), "dates", refs, "",
                                       f"For {name}, the per-date sums of {both} differ on {len(diffs)} of "
                                       f"{_n(len(shared), 'shared date')}: {_listed(items, cap)}."))
        else:
            answers.append(answer_fact("agreement", fact_name, 0, "dates", refs, "",
                                       f"For {name}, the per-date sums of {both} agree on all "
                                       f"{_n(len(shared), 'shared date')}."))
        totals.append(answer_fact("agreement", f"total of {name} in table {coarse} and table {fine}", ltotal, "",
                                  refs, f"table {fine}: {rtotal}",
                                  f"Total of {name}: {_num(ltotal, q)} in table {coarse}, {_num(rtotal, q)} in "
                                  f"table {fine}."))
    return (answers + totals)[:_MAX_FACTS]


GRID_TYPES: dict[str, TypedFn] = {
    "date_grid": date_grid,
    "grid_overall": grid_overall,
    "period": period,
    "record_count_vs_stated": record_count_vs_stated,
    "row_flags": row_flags,
    "index_meaning": index_meaning,
    "identity": identity,
    "agreement": agreement,
}
