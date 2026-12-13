"""Typed parts of family F02 (experiment): statistics over a coarse table (one row per date) and a fine table (one row
per date and sub-key label). One function per type; each reads a `PartQuery`, computes exact figures from the raw cell
text and returns facts, the answer fact first, each with a plain-English sentence.

Everything is general for any tables: the columns, dates, labels and codes come from the `PartQuery` at answer time.
Pure functions, no I/O, no model, standard library only.
"""

import re
from collections.abc import Iterable
from datetime import date, timedelta
from decimal import Decimal

from genai_skopje.tables.base import (ROW_KEY, Fact, Row, RowRef, column_names, measure_columns, normalize_name,
                                      parse_number, round_half_up, row_date, row_subkey)
from genai_skopje.tables.glossary import legend
from genai_skopje.tables.typedbase import PartQuery, TypedContext, TypedFn, answer_fact, ordered, shown

__all__ = ["STATS_TYPES"]

MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December")
# Facts of one type, and the rows or dates listed inside one fact.
MAX_FACTS = 10
MAX_LISTED = 5
_ASKS_DATE = ("date", "dates", "day", "when")
_ASKS_VALUE = ("value", "amount", "how much")


# ---------------------------------------------------------------- helpers


def _col(ctx: TypedContext, stem: str, name: str) -> str | None:
    """The column of a table that a name means (case and spacing ignored)."""
    target = normalize_name(name)
    return next((c for c in column_names(ctx.tables.rows(stem)) if normalize_name(c) == target), None)


def _dec(row: Row, column: str) -> Decimal | None:
    text = row.get(column, "").strip()
    return Decimal(text) if parse_number(text) is not None else None


def _val(value: Decimal) -> int | float:
    return int(value) if value == value.to_integral_value() else float(value)


def _num(value: Decimal | int | float, decimals: int) -> str:
    return shown(_val(value) if isinstance(value, Decimal) else value, decimals)


def _ref(stem: str, row: Row, column: str) -> RowRef:
    number = row.get(ROW_KEY, "")
    return RowRef(stem, int(number) if number.isdigit() else None, column)


def _refs(stem: str, rows: Iterable[Row], column: str) -> tuple[RowRef, ...]:
    return tuple(_ref(stem, row, column) for row in list(rows)[:3]) or (RowRef(stem, None, column),)


def _dated(ctx: TypedContext, stem: str, column: str) -> list[tuple[date, Row, Decimal]]:
    """(date, row, value) of the rows with a date and a number in the column, in file order."""
    key = ctx.key(stem)
    if key is None:
        return []
    out = []
    for row in ctx.tables.rows(stem):
        when, value = row_date(row, key), _dec(row, column)
        if when is not None and value is not None:
            out.append((when, row, value))
    return out


def _identities(ctx: TypedContext, stem: str) -> list[tuple[str, str, str]]:
    """(c, a, b) of the numeric columns with c = a + b in every row that holds all three."""
    cache = ctx._cache.setdefault("stats_identities", {})
    if stem in cache:
        return cache[stem]
    rows = ctx.tables.rows(stem)
    columns = measure_columns(ctx.tables, stem, ctx.key(stem))[:ctx.limits.max_identity_columns]
    values = {c: [_dec(r, c) for r in rows] for c in columns}
    found = []
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            for c in columns:
                if c in (a, b):
                    continue
                triples = [(x, y, z) for x, y, z in zip(values[a], values[b], values[c])
                           if x is not None and y is not None and z is not None]
                if triples and all(x + y == z for x, y, z in triples):
                    found.append((c, a, b))
    cache[stem] = found
    return found


def _measure(ctx: TypedContext, q: PartQuery, stem: str) -> str | None:
    """The numeric column the part means: the named one; else the coarse column that is the sum of two others; else
    the last numeric column that is not a key."""
    if q.measures:
        named = _col(ctx, stem, q.measures[0])
        if named is not None:
            return named
    columns = measure_columns(ctx.tables, stem, ctx.key(stem))
    if not columns:
        return None
    if stem == ctx.coarse():
        identities = _identities(ctx, stem)
        if identities:
            return identities[0][0]
    return columns[-1]


def _stems(ctx: TypedContext) -> tuple[str, str] | None:
    coarse, fine = ctx.coarse(), ctx.fine()
    return (coarse, fine) if coarse is not None and fine is not None else None


def _label(row: Row, ctx: TypedContext, stem: str) -> str | None:
    key = ctx.key(stem)
    return row_subkey(row, key) if key is not None else None


def _same(cell: str, code: str) -> bool:
    cell, code = cell.strip(), code.strip()
    if cell == code:
        return True
    a, b = parse_number(cell), parse_number(code)
    return a is not None and b is not None and Decimal(cell) == Decimal(code)


def _flag_values(ctx: TypedContext, stem: str, column: str) -> list[str]:
    """The distinct values of a flag column, the largest number first."""
    seen = {r.get(column, "").strip() for r in ctx.tables.rows(stem)} - {""}
    return sorted(seen, key=lambda v: (parse_number(v) is None, -(float(parse_number(v) or 0)), v))


def _flag_of_dates(ctx: TypedContext, q: PartQuery) -> dict[date, str]:
    """The flag value of each date: from the coarse table when it holds the flag, else from the fine table."""
    if not q.flags:
        return {}
    for stem in (ctx.coarse(), ctx.fine()):
        column = _col(ctx, stem, q.flags[0]) if stem is not None else None
        if column is not None:
            key = ctx.key(stem)
            out: dict[date, str] = {}
            for row in ctx.tables.rows(stem):
                when, value = row_date(row, key), row.get(column, "").strip()
                if when is not None and value:
                    out.setdefault(when, value)
            return out
    return {}


def _flag_rows(ctx: TypedContext, q: PartQuery, stem: str) -> list[tuple[Row, str]]:
    """(row, flag value) of the rows of a table: the flag of the row when the table holds it, else of its date."""
    if not q.flags:
        return []
    column = _col(ctx, stem, q.flags[0])
    key = ctx.key(stem)
    by_date = {} if column is not None else _flag_of_dates(ctx, q)
    out = []
    for row in ctx.tables.rows(stem):
        value = row.get(column, "").strip() if column is not None else by_date.get(row_date(row, key), "")
        if value:
            out.append((row, value))
    return out


def _label_equal(a: str | None, b: str) -> bool:
    return a is not None and a.strip().casefold() == b.strip().casefold()


def _join(items: list[str], cap: int = MAX_LISTED) -> str:
    shown_items = items[:cap]
    extra = f" and {len(items) - cap} more" if len(items) > cap else ""
    return ", ".join(shown_items) + extra


def _range(start: date, end: date) -> Iterable[date]:
    return (start + timedelta(days=n) for n in range((end - start).days + 1))


# ---------------------------------------------------------------- group_total_change


def group_total_change(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    coarse, fine = ctx.coarse(), ctx.fine()
    if coarse is None:
        return []
    column = _measure(ctx, q, coarse)
    if column is None:
        return []
    totals = _year_totals(ctx, coarse, column)
    if not totals:
        return []
    years = sorted(totals)
    selected = [y for y in q.years if y in totals] or years
    baseline = q.years[0] if q.years and q.years[0] in totals else (None if q.years else years[0])
    if baseline is None:
        target = None
    elif len(q.years) >= 2:
        target = q.years[1] if q.years[1] in totals else None
    else:
        later = [y for y in years if y > baseline]
        target = later[0] if later else None
    dec = q.decimals
    facts: list[Fact] = []
    if baseline is not None and target is not None:
        a, b = totals[baseline][0], totals[target][0]
        if a != 0:
            change = (b - a) / a * 100
            facts.append(answer_fact(
                "change", f"percentage change of {column} from {baseline} to {target}", float(change), "percent",
                _refs(coarse, totals[baseline][1] + totals[target][1], column), "(b - a) / a * 100",
                f"The total {column} changed by {_num(change, dec)} percent from {baseline} "
                f"({_num(a, dec)}) to {target} ({_num(b, dec)})."))
        else:
            facts.append(answer_fact(
                "change", f"percentage change of {column} from {baseline} to {target}", "undefined", "",
                _refs(coarse, totals[baseline][1], column), "the baseline total is zero",
                f"The percentage change from {baseline} to {target} is undefined because the total {column} in "
                f"{baseline} is 0."))
    for year in selected[:4]:
        total, rows = totals[year]
        facts.append(answer_fact("total", f"total {column} in {year}", _val(total), "", _refs(coarse, rows, column),
                                 f"sum over {len(rows)} rows of {coarse}",
                                 f"The total {column} in {year} is {_num(total, dec)} over {len(rows)} rows."))
    fine_column = _measure(ctx, q, fine) if fine is not None else None
    if fine is not None and fine_column is not None:
        fine_totals = _year_totals(ctx, fine, fine_column)
        for year in (y for y in (baseline, target) if y is not None and y in fine_totals):
            total, rows = fine_totals[year]
            same = "equals" if total == totals[year][0] else "differs from"
            facts.append(answer_fact(
                "check", f"total {fine_column} in {year} from the fine table {fine}", _val(total), "",
                _refs(fine, rows, fine_column), "check against the coarse table",
                f"The fine table's total {fine_column} in {year} is {_num(total, dec)}, which {same} the coarse "
                f"table's total {_num(totals[year][0], dec)}."))
    return facts


def _year_totals(ctx: TypedContext, stem: str, column: str) -> dict[int, tuple[Decimal, list[Row]]]:
    totals: dict[int, tuple[Decimal, list[Row]]] = {}
    for when, row, value in _dated(ctx, stem, column):
        total, rows = totals.get(when.year, (Decimal(0), []))
        totals[when.year] = (total + value, rows + [row] if len(rows) < 3 else rows)
    return totals


# ---------------------------------------------------------------- conditional_stats


def conditional_stats(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    facts: list[Fact] = []
    dec = q.decimals
    for code_column, code in q.codes:
        legends = [legend(ctx.documents, code_column)]
        for stem in (s for s in (ctx.fine(), ctx.coarse()) if s is not None):
            column = _col(ctx, stem, code_column)
            if column is None:
                continue
            rows = [r for r in ctx.tables.rows(stem) if _same(r.get(column, ""), code)]
            where = f"{column} = {code}"
            facts.append(answer_fact(
                "count", f"rows of {stem} where {where}", len(rows), "count", _refs(stem, rows, column),
                f"count of rows of {stem}", f"{len(rows)} rows of {stem} have {where}."))
            measure = _measure(ctx, q, stem)
            pairs = [(r, v) for r in rows if measure is not None and (v := _dec(r, measure)) is not None]
            few = []
            if 0 < len(rows) < ctx.limits.small_sample:
                few.append(answer_fact("count", f"too few rows of {stem} where {where}", len(rows), "count", (), "",
                                       f"Only {len(rows)} rows match; too few for a general conclusion."))
            notes = [answer_fact("inventory", f"legend of {code_column} in {name}", len(codes), "", (), "",
                                 f"The legend of {code_column} in {name}: "
                                 + "; ".join(f"{k} = {' '.join(v.split())}" for k, v in codes.items()) + ".")
                     for name, codes in (legends.pop() if legends else [])]
            if not pairs:
                facts.extend(few + notes)
                continue
            values = [v for _, v in pairs]
            mean, low, high = sum(values) / len(values), min(values), max(values)
            refs = _refs(stem, [r for r, _ in pairs], measure)
            facts.append(answer_fact(
                "mean", f"mean {measure} of {stem} where {where}", float(mean), "", refs, f"{len(values)} values",
                f"The mean {measure} over the {len(values)} rows of {stem} with {where} is {_num(mean, dec)}."))
            facts.extend(few + notes)
            facts.append(answer_fact(
                "min", f"minimum {measure} of {stem} where {where}", _val(low), "", refs, "",
                f"The minimum {measure} over the rows of {stem} with {where} is {_num(low, dec)}."))
            facts.append(answer_fact(
                "max", f"maximum {measure} of {stem} where {where}", _val(high), "", refs, "",
                f"The maximum {measure} over the rows of {stem} with {where} is {_num(high, dec)}."))
            if len(pairs) <= MAX_LISTED:
                lines = []
                for row, value in pairs:
                    when = row_date(row, ctx.key(stem)) if ctx.key(stem) else None
                    label = _label(row, ctx, stem)
                    lines.append(" ".join(p for p in (str(when or ""), label or "") if p) + f": {_num(value, dec)}")
                facts.append(answer_fact(
                    "rows", f"rows of {stem} where {where}", "; ".join(lines), "", refs, "",
                    f"The rows of {stem} with {where} are: " + "; ".join(lines) + "."))
    return facts[:MAX_FACTS]


# ---------------------------------------------------------------- mean_by_flag


def mean_by_flag(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    stem = ctx.coarse()
    if stem is None or not q.flags:
        return []
    flag, measure = _col(ctx, stem, q.flags[0]), _measure(ctx, q, stem)
    if flag is None or measure is None:
        return []
    key = ctx.key(stem)
    facts: list[Fact] = []
    for value in _flag_values(ctx, stem, flag):
        pairs = [(r, v) for r in ctx.tables.rows(stem) if r.get(flag, "").strip() == value
                 and (v := _dec(r, measure)) is not None]
        if not pairs:
            continue
        dates = {row_date(r, key) for r, _ in pairs}
        mean = sum(v for _, v in pairs) / len(pairs)
        facts.append(answer_fact(
            "mean", f"mean {measure} on dates where {flag} = {value}", float(mean), "",
            _refs(stem, [r for r, _ in pairs], measure), f"{len(dates)} dates",
            f"The mean {measure} over the {len(dates)} dates with {flag} = {value} is {_num(mean, q.decimals)}."))
    return facts


# ---------------------------------------------------------------- argmax_group_mean_by_flag


def argmax_group_mean_by_flag(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    stem = ctx.fine()
    if stem is None or not q.flags:
        return []
    measure = _measure(ctx, q, stem)
    rows = _flag_rows(ctx, q, stem)
    if measure is None or not rows:
        return []
    low = q.extreme == "min"
    word = "lowest" if low else "highest"
    flag = q.flags[0]
    winners: list[Fact] = []
    runners: list[Fact] = []
    details: list[Fact] = []
    for value in sorted({v for _, v in rows}, key=lambda v: (parse_number(v) is None, -(float(parse_number(v) or 0)), v)):
        groups: dict[str, list[tuple[Row, Decimal]]] = {}
        for row, flag_value in rows:
            label, number = _label(row, ctx, stem), _dec(row, measure)
            if flag_value == value and label is not None and number is not None:
                groups.setdefault(label, []).append((row, number))
        means = {label: sum(v for _, v in items) / len(items) for label, items in groups.items()}
        ranked = sorted(means, key=lambda label: means[label] if low else -means[label])
        if not ranked:
            continue
        best = ranked[0]
        refs = _refs(stem, [r for r, _ in groups[best]], measure)
        where = f"{flag} = {value}"
        rows_word = "row" if len(groups[best]) == 1 else "rows"
        winners.append(answer_fact(
            "argmax", f"label with the {word} mean {measure} where {where}", best, "", refs, "",
            f"With {where}, the label with the {word} mean {measure} is {best} "
            f"(mean {_num(means[best], q.decimals)} over {len(groups[best])} {rows_word})."))
        details.append(answer_fact(
            "mean", f"mean {measure} of label {best} where {where}", float(means[best]), "", refs,
            f"{len(groups[best])} recorded rows",
            f"Its mean {measure} is {_num(means[best], q.decimals)}."))
        details.append(answer_fact(
            "count", f"recorded rows of label {best} where {where}", len(groups[best]), "count", refs, "",
            f"It rests on {len(groups[best])} recorded rows."))
        if len(ranked) > 1:
            second = ranked[1]
            runners.append(answer_fact(
                "runner_up", f"runner-up label where {where}", second, "",
                _refs(stem, [r for r, _ in groups[second]], measure), f"mean {float(means[second])}",
                f"The runner-up is {second} with a mean {measure} of {_num(means[second], q.decimals)}."))
    facts = winners + runners + details
    return facts[:MAX_FACTS]


# ---------------------------------------------------------------- month_max


def month_max(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    stem = ctx.coarse()
    if stem is None:
        return []
    column = _measure(ctx, q, stem)
    if column is None:
        return []
    totals: dict[tuple[int, int], tuple[Decimal, list[Row]]] = {}
    for when, row, value in _dated(ctx, stem, column):
        if q.years and when.year not in q.years:
            continue
        total, rows = totals.get((when.year, when.month), (Decimal(0), []))
        totals[(when.year, when.month)] = (total + value, rows + [row] if len(rows) < 3 else rows)
    if not totals:
        return []
    low = q.extreme == "min"
    ranked = sorted(totals, key=lambda m: (totals[m][0] if low else -totals[m][0], m))
    years = {y for y, _ in totals}
    best = ranked[0]

    def name(month: tuple[int, int]) -> str:
        return MONTH_NAMES[month[1] - 1] + (f" {month[0]}" if len(years) > 1 else "")

    total, rows = totals[best]
    word = "smallest" if low else "largest"
    facts = [
        answer_fact("month", f"month with the {word} total {column}", name(best), "", _refs(stem, rows, column),
                    f"month number {best[1]}",
                    f"The month with the {word} total {column} is {name(best)}, with a total of "
                    f"{_num(total, q.decimals)}."),
        answer_fact("total", f"total {column} in {name(best)}", _val(total), "", _refs(stem, rows, column), "",
                    f"The total {column} in {name(best)} is {_num(total, q.decimals)}."),
    ]
    if len(ranked) > 1:
        second = ranked[1]
        facts.append(answer_fact(
            "runner_up", f"next month by total {column}", name(second), "", _refs(stem, totals[second][1], column),
            f"{len(ranked)} months compared",
            f"The next month is {name(second)} with {_num(totals[second][0], q.decimals)}."))
    return facts


# ---------------------------------------------------------------- extreme_date

_SHARE_OF = re.compile(r"\b(?:share|proportion|percentage|fraction|portion)\s+of\s+(?:the\s+|all\s+)*([\w ]+)",
                       re.IGNORECASE)
_SHARE_WORDS = 3
_SHARE_WORD = re.compile(r"\b(?:share|proportion|percentage|fraction|portion)s?\b", re.IGNORECASE)


def _share_column(ctx: TypedContext, stem: str, text: str) -> str | None:
    """The column a part names right after "share of" (or proportion, percentage, fraction, portion of): the longest
    run of up to three words that is a column of the table."""
    for match in _SHARE_OF.finditer(text):
        words = match.group(1).split()[:_SHARE_WORDS]
        for size in range(len(words), 0, -1):
            column = _col(ctx, stem, " ".join(words[:size]))
            if column is not None:
                return column
    return None


def _numerator(ctx: TypedContext, q: PartQuery, stem: str, measure: str) -> str | None:
    """The numerator of a share the part asks for: the column right after "share of"; else, when the part holds a share
    word, the first column the query read that is not the measure (it may come from "classed as <word>")."""
    named = _share_column(ctx, stem, q.text)
    if named is not None or not _SHARE_WORD.search(q.text):
        return named
    found = (_col(ctx, stem, c) for c in q.columns)
    return next((c for c in found if c is not None and c != measure), None)


def extreme_date(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    stem = ctx.coarse()
    if stem is None:
        return []
    column = _measure(ctx, q, stem)
    if column is None:
        return []
    data = _dated(ctx, stem, column)
    if not data:
        return []
    low = q.extreme == "min"
    best = (min if low else max)(v for _, _, v in data)
    hits = [(d, r) for d, r, v in data if v == best]
    word = "smallest" if low else "largest"
    dates = [d.isoformat() for d, _ in hits]
    first_date, first_row = hits[0]
    dec = q.decimals
    answers = [
        answer_fact("extreme", f"date with the {word} {column}", ", ".join(dates), "date",
                    _refs(stem, [r for _, r in hits], column), f"{len(hits)} dates tie" if len(hits) > 1 else "",
                    f"The {column} is {word} on {_join(dates)}" + (" (a tie)." if len(hits) > 1 else ".")),
        answer_fact("value", f"{word} {column}", _val(best), "", _refs(stem, [first_row], column), "",
                    f"The {word} {column} is {_num(best, dec)}."),
    ]
    facts: list[Fact] = []
    named = _numerator(ctx, q, stem, column)
    named_value = _dec(first_row, named) if named is not None and named != column else None
    if named_value is not None and best != 0:
        share = named_value / best
        facts.append(answer_fact(
            "share", f"share of {named} on {first_date}", float(share), "", (_ref(stem, first_row, named),),
            f"{named} {_num(named_value, dec)} / {column} {_num(best, dec)}",
            f"On {first_date} the share of {named} in the {column} is {_num(share * 100, dec)} percent "
            f"(a fraction of {_num(share, dec)})."))
    split = next(((a, b) for c, a, b in _identities(ctx, stem) if c == column), None)
    if split is not None and best != 0:
        for part in (p for p in split if p != named or named_value is None):
            value = _dec(first_row, part)
            share = value / best
            facts.append(answer_fact(
                "component", f"{part} on {first_date}", _val(value), "", (_ref(stem, first_row, part),),
                f"share of {column}: fraction {float(share)}",
                f"On {first_date} {part} is {_num(value, dec)}, which is {_num(share * 100, dec)} percent "
                f"(a fraction of {_num(share, dec)}) of the {column}."))
    fine = ctx.fine()
    rows_fact: list[Fact] = []
    if fine is not None:
        on_date = ctx.rows_on(fine, first_date)
        labels = [lab for r in on_date if (lab := _label(r, ctx, fine)) is not None]
        rows_fact.append(answer_fact(
            "rows", f"rows of {fine} on {first_date}", len(on_date), "count", _refs(fine, on_date, column),
            f"labels {_join(labels, ctx.limits.max_list)}",
            f"The fine table has {len(on_date)} rows on {first_date}, with the labels "
            f"{_join(labels, ctx.limits.max_list) or 'none'}."))
    # The date or the value first, by what the part names first; then the rows of the fine table on that date, then
    # the shares and the components; a part that asks for a share has them before the rows.
    tail = [*facts, *rows_fact] if _SHARE_WORD.search(q.text) else [*rows_fact, *facts]
    return ordered({"date": answers[:1], "value": answers[1:], "rest": tail}, q.text,
                   {"date": _ASKS_DATE, "value": _ASKS_VALUE})


# ---------------------------------------------------------------- two_denominators


def two_denominators(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    pair = _stems(ctx)
    if pair is None or not q.labels or not q.flags:
        return []
    coarse, fine = pair
    measure = _measure(ctx, q, fine)
    if measure is None:
        return []
    flag = q.flags[0]
    wanted = next((code for column, code in q.codes if normalize_name(column) == normalize_name(flag)), "1")
    flagged = sorted(d for d, v in _flag_of_dates(ctx, q).items() if _same(v, wanted))
    if not flagged:
        return []
    label = q.labels[0]
    day_set = set(flagged)
    fkey = ctx.key(fine)
    hits = [(r, v) for r in ctx.tables.rows(fine)
            if row_date(r, fkey) in day_set and _label_equal(_label(r, ctx, fine), label)
            and (v := _dec(r, measure)) is not None]
    total = sum((v for _, v in hits), Decimal(0))
    with_label = {row_date(r, fkey) for r, _ in hits}
    missing = [d.isoformat() for d in flagged if d not in with_label]
    dec = q.decimals
    where = f"{flag} = {wanted}"
    refs = _refs(fine, [r for r, _ in hits], measure)
    facts: list[Fact] = []
    if hits:
        facts.append(answer_fact(
            "mean", f"mean {measure} of label {label} over its recorded rows on dates where {where}",
            float(total / len(hits)), "", refs, f"{len(hits)} recorded rows",
            f"Over the {len(hits)} recorded rows of {label} on dates with {where}, the mean {measure} is "
            f"{_num(total / len(hits), dec)}."))
    facts.append(answer_fact(
        "mean", f"mean {measure} of label {label} over the dates where {where}", float(total / len(flagged)), "",
        refs, f"{len(flagged)} dates, an absent label counted as zero",
        f"Over all {len(flagged)} dates with {where}, counting an absent label as zero, the mean {measure} of "
        f"{label} is {_num(total / len(flagged), dec)}."))
    facts.append(answer_fact("count", f"dates in {coarse} where {where}", len(flagged), "count",
                             (RowRef(coarse, None, flag),), "",
                             f"{len(flagged)} dates have {where}."))
    facts.append(answer_fact("count", f"recorded rows of label {label} on dates where {where}", len(hits), "count",
                             refs, "", f"{label} has {len(hits)} recorded rows on those dates."))
    facts.append(answer_fact("sum", f"sum of {measure} of label {label} on dates where {where}", _val(total), "",
                             refs, "", f"The sum of {measure} for {label} on those dates is {_num(total, dec)}."))
    if missing:
        facts.append(answer_fact(
            "missing", f"dates where {where} without label {label}", len(missing), "count",
            (RowRef(fine, None, ""),), _join(missing),
            f"{len(missing)} of those dates have no row for {label}: {_join(missing)}."))
    return facts


# ---------------------------------------------------------------- mean_vs_padded

_ASKS_MATCH = ("match", "matches", "equal", "equals", "agree", "agrees", "same", "consistent", "reconcile")
_ASKS_ABSENT = ("missing", "absent", "lack", "lacks", "lacking", "without")


def mean_vs_padded(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    pair = _stems(ctx)
    if pair is None or not q.dates:
        return []
    coarse, fine = pair
    measure = _measure(ctx, q, fine)
    if measure is None:
        return []
    day = q.dates[0]
    labels = list(dict.fromkeys(lab for r in ctx.tables.rows(fine) if (lab := _label(r, ctx, fine)) is not None))
    on_date = ctx.rows_on(fine, day)
    recorded = [(r, v) for r in on_date if (v := _dec(r, measure)) is not None]
    if not recorded or not labels:
        return []
    present = {_label(r, ctx, fine) for r in on_date}
    absent = [lab for lab in labels if lab not in present]
    total = sum((v for _, v in recorded), Decimal(0))
    recorded_mean, padded_mean = total / len(recorded), total / len(labels)
    dec = q.decimals
    refs = _refs(fine, [r for r, _ in recorded], measure)
    coarse_column = _measure(ctx, q, coarse)
    coarse_rows = ctx.rows_on(coarse, day)
    coarse_value = _dec(coarse_rows[0], coarse_column) if coarse_rows and coarse_column else None
    if coarse_value is None:
        verdict, why = "unknown", "The coarse table holds no value for that date."
    else:
        target = round_half_up(float(coarse_value), dec)
        r_ok = round_half_up(float(recorded_mean), dec) == target
        p_ok = round_half_up(float(padded_mean), dec) == target
        verdict = "both" if r_ok and p_ok else "recorded" if r_ok else "padded" if p_ok else "neither"
        why = {"both": "Both means round to it.", "recorded": "It equals the mean over the recorded rows.",
               "padded": "It equals the mean padded with zero.", "neither": "Neither mean equals it."}[verdict]
        why = f"The coarse table's value is {_num(coarse_value, dec)}. {why}"
    verdict_fact = answer_fact(
        "verdict", f"which mean equals the coarse value of {measure} on {day}", verdict, "", refs, "",
        f"On {day}, with the means rounded to {dec} decimals: {_num(recorded_mean, dec)} over the "
        f"recorded rows and {_num(padded_mean, dec)} padded with zero. {why}")
    absent_fact = answer_fact(
        "absent", f"labels absent on {day}", ", ".join(absent), "", refs, f"{len(absent)} absent",
        f"On {day} the labels without a row are: {_join(absent, ctx.limits.max_list) or 'none'}.")
    means = [
        answer_fact("mean", f"mean {measure} over the recorded rows on {day}", float(recorded_mean), "", refs,
                    f"{len(recorded)} rows",
                    f"The mean {measure} over the {len(recorded)} recorded rows is {_num(recorded_mean, dec)}."),
        answer_fact("mean", f"mean {measure} padded with zero over all labels on {day}", float(padded_mean), "",
                    refs, f"{len(labels)} labels",
                    f"Padding the absent labels with zero over all {len(labels)} labels, the mean {measure} is "
                    f"{_num(padded_mean, dec)}."),
    ]
    coarse_facts = ([answer_fact("value", f"{coarse_column} in {coarse} on {day}", _val(coarse_value), "",
                                 _refs(coarse, coarse_rows, coarse_column), "",
                                 f"The coarse table's {coarse_column} on {day} is {_num(coarse_value, dec)}.")]
                    if coarse_value is not None else [])
    # The answer first: what the part names first, the match or the absent labels; otherwise the absent labels, then
    # both means, then the match.
    return ordered({"absent": [absent_fact], "means": means, "verdict": [verdict_fact], "coarse": coarse_facts},
                   q.text, {"absent": _ASKS_ABSENT, "verdict": _ASKS_MATCH})


# ---------------------------------------------------------------- weighted_budget


def weighted_budget(ctx: TypedContext, q: PartQuery) -> list[Fact]:
    coarse = ctx.coarse()
    if coarse is None or not q.coefficients:
        return []
    days = {d for d in q.dates}
    for start, end in q.date_ranges:
        days.update(_range(start, end))
    pairs = [(Decimal(str(amount)), _col(ctx, coarse, name)) for amount, name in q.coefficients]
    if not days or any(column is None for _, column in pairs):
        return []
    key = ctx.key(coarse)
    rows = [r for r in ctx.tables.rows(coarse) if row_date(r, key) in days]
    dec = q.decimals
    terms: list[Fact] = []
    grand = Decimal(0)
    for (amount, column), (raw, _) in zip(pairs, q.coefficients):
        values = [v for r in rows if (v := _dec(r, column)) is not None]
        part = sum(values, Decimal(0))
        grand += part * amount
        terms.append(answer_fact(
            "term", f"{column} over the dates times {raw}", _val(part * amount), "", _refs(coarse, rows, column),
            f"sum {_val(part)} times {raw}",
            f"The sum of {column} over those dates is {_num(part, dec)}; times {shown(raw, dec)} it is "
            f"{_num(part * amount, dec)}."))
    measure = _budget_measure(ctx, q, coarse, [c for _, c in pairs])
    if q.flat_per_date is not None:
        positive = [r for r in rows if (v := measure(r)) is not None and v > 0]
        flat = Decimal(str(q.flat_per_date)) * len(positive)
        grand += flat
        terms.append(answer_fact(
            "term", f"flat amount for the dates with a positive measure", _val(flat), "count", _refs(coarse, positive,
                                                                                                   ""),
            f"{len(positive)} dates times {q.flat_per_date}",
            f"{len(positive)} of those dates have a positive measure; at {shown(q.flat_per_date, dec)} each that "
            f"is {_num(flat, dec)}."))
    facts = [answer_fact("total", "weighted total over the dates", _val(grand), "", _refs(coarse, rows, ""),
                         f"{len(rows)} dates found in {coarse}",
                         f"The weighted total over the {len(rows)} dates is {_num(grand, dec)}.")] + terms
    fine = ctx.fine()
    if fine is not None:
        fkey = ctx.key(fine)
        frows = [r for r in ctx.tables.rows(fine) if row_date(r, fkey) in days]
        sums = []
        for (amount, column), (raw, _) in zip(pairs, q.coefficients):
            fcol = _col(ctx, fine, column)
            if fcol is not None:
                sums.append((column, amount, sum((v for r in frows if (v := _dec(r, fcol)) is not None), Decimal(0))))
        if sums:
            check = sum((amount * s for _, amount, s in sums), Decimal(0))
            facts.append(answer_fact(
                "check", f"weighted terms from the fine table {fine}", _val(check), "", (RowRef(fine, None, ""),),
                "without the flat amount",
                "From the fine table the weighted sums are " + ", ".join(
                    f"{c}: {_num(s * a, dec)}" for c, a, s in sums) + f" ({_num(check, dec)} together)."))
    return facts[:MAX_FACTS]


def _budget_measure(ctx: TypedContext, q: PartQuery, stem: str, columns: list[str | None]):
    """A function from a coarse row to its measure: the column that is the sum of the coefficient columns, else the
    named measure, else the sum of the coefficient columns of the row."""
    names = [c for c in columns if c is not None]
    rows = ctx.tables.rows(stem)
    for candidate in measure_columns(ctx.tables, stem, ctx.key(stem)):
        if candidate in names:
            continue
        pairs = [(_dec(r, candidate), [_dec(r, n) for n in names]) for r in rows]
        pairs = [(c, parts) for c, parts in pairs if c is not None and all(p is not None for p in parts)]
        if pairs and all(c == sum(parts, Decimal(0)) for c, parts in pairs):
            return lambda r, col=candidate: _dec(r, col)
    named = _col(ctx, stem, q.measures[0]) if q.measures else None
    if named is not None:
        return lambda r: _dec(r, named)

    def summed(row: Row) -> Decimal | None:
        parts = [_dec(row, n) for n in names]
        return None if any(p is None for p in parts) else sum(parts, Decimal(0))
    return summed


# ---------------------------------------------------------------- registry


def _safe(fn: TypedFn) -> TypedFn:
    """A type function never raises: a failure gives no facts."""
    def run(ctx: TypedContext, q: PartQuery) -> list[Fact]:
        try:
            return fn(ctx, q)
        except Exception:  # noqa: BLE001 - an answer without facts is better than none
            return []
    run.__name__, run.__doc__ = fn.__name__, fn.__doc__
    return run


STATS_TYPES: dict[str, TypedFn] = {fn.__name__: _safe(fn) for fn in (
    group_total_change, conditional_stats, mean_by_flag, argmax_group_mean_by_flag, month_max, extreme_date,
    two_denominators, mean_vs_padded, weighted_budget)}
