"""Facts that compare tables with each other and inside themselves (family F02, experiment): agreement of shared
measures per date, identities c = a + b between integer columns, and the extreme rows of the coarsest table.

General for any CSV tables: no column name, date or constant of a real data set is known here. Pure functions, no
I/O, no model; a missing table, column or row only leaves a fact out.
"""

import math
from collections.abc import Collection, Mapping
from datetime import date

from genai_skopje.tables.base import (ROW_KEY, DateKey, Fact, Row, RowRef, TableLimits, Tables, cell_value,
                                      column_kind, find_date_key, fmt_number, measure_columns, row_date,
                                      table_grain)

__all__ = ["agreement_facts", "identity_facts", "extreme_facts"]

_REL_TOLERANCE = 1e-9


def _stems(tables: Tables) -> list[str]:
    return sorted(tables.tables)


def _add(values: list[int | float]) -> int | float:
    if all(isinstance(v, int) for v in values):
        return sum(values)
    return math.fsum(values)


def _row_number(row: Row) -> int | None:
    text = row.get(ROW_KEY, "")
    return int(text) if text.isdigit() else None


def _shown(items: list[str], cap: int) -> str:
    """The first `cap` items, then "and N more"."""
    text = "; ".join(items[:cap])
    return text if len(items) <= cap else f"{text}; and {len(items) - cap} more"


# ---------------------------------------------------------------- agreement


def _date_sums(rows: tuple[Row, ...], key: DateKey, column: str) -> tuple[dict[date, int | float], int | float]:
    kind = column_kind(rows, column)
    per_date: dict[date, list[int | float]] = {}
    every: list[int | float] = []
    for row in rows:
        value = cell_value(row.get(column, ""), kind)
        if not isinstance(value, (int, float)):
            continue
        every.append(value)
        day = row_date(row, key)
        if day is not None:
            per_date.setdefault(day, []).append(value)
    return {d: _add(v) for d, v in per_date.items()}, _add(every)


def _differs(a: int | float, b: int | float) -> bool:
    if isinstance(a, int) and isinstance(b, int):
        return a != b
    return abs(a - b) > _REL_TOLERANCE * max(abs(a), abs(b))


def _diff_text(a: int | float, b: int | float) -> str:
    if isinstance(a, int) and isinstance(b, int):
        return fmt_number(a - b)
    return fmt_number(round(a - b, 9))


def agreement_facts(tables: Tables, limits: TableLimits) -> list[Fact]:
    keys = {stem: find_date_key(tables, stem, limits) for stem in _stems(tables)}
    dated = [stem for stem, key in keys.items() if key is not None]
    facts: list[Fact] = []
    for i, left in enumerate(dated):
        for right in dated[i + 1:]:
            facts.extend(_pair_facts(tables, left, right, keys[left], keys[right], limits))
    return facts


def _pair_facts(tables: Tables, left: str, right: str, lkey: DateKey | None, rkey: DateKey | None,
                limits: TableLimits) -> list[Fact]:
    if lkey is None or rkey is None:
        return []
    lcols = {c.lower(): c for c in measure_columns(tables, left, lkey)}
    rcols = {c.lower(): c for c in measure_columns(tables, right, rkey)}
    facts: list[Fact] = []
    for low, lcol in lcols.items():
        rcol = rcols.get(low)
        if rcol is None:
            continue
        lsums, ltotal = _date_sums(tables.rows(left), lkey, lcol)
        rsums, rtotal = _date_sums(tables.rows(right), rkey, rcol)
        facts.append(Fact("agreement", f"total of {lcol} in table {left}", ltotal, "",
                          (RowRef(left, None, lcol),)))
        facts.append(Fact("agreement", f"total of {rcol} in table {right}", rtotal, "",
                          (RowRef(right, None, rcol),)))
        refs = (RowRef(left, None, lcol), RowRef(right, None, rcol))
        shared = sorted(set(lsums) & set(rsums))
        diffs = [(d, lsums[d], rsums[d]) for d in shared if _differs(lsums[d], rsums[d])]
        names = f"table {left} and table {right}"
        differs = f"dates where the daily sum of {lcol} differs between {names}"
        if diffs:
            lines = [f"{d.isoformat()}: {fmt_number(a)} vs {fmt_number(b)} (diff {_diff_text(a, b)})"
                     for d, a, b in diffs]
            facts.append(Fact("agreement", differs, len(diffs), "dates", refs,
                              f"{left} vs {right}: {_shown(lines, limits.max_shown)}"))
        elif shared:
            facts.append(Fact("agreement", differs, 0, "dates", refs,
                              f"the daily sums agree on all {len(shared)} shared dates"))
        only = sorted(set(lsums) ^ set(rsums))
        note = "" if not only else _shown([d.isoformat() for d in only], limits.max_shown)
        facts.append(Fact("agreement", f"dates present in only one of table {left} and table {right}, judged by "
                          f"{lcol}", len(only), "dates", refs, note))
    return facts


# ---------------------------------------------------------------- identity


def identity_facts(tables: Tables, limits: TableLimits, named: Mapping[str, Collection[str]] | None = None
                   ) -> list[Fact]:
    """The identities c = a + b. With `named` (columns per table) only the tables listed and only the triples that hold
    one of their named columns are tried, among the named columns and at most `max_identity_columns` others."""
    facts: list[Fact] = []
    for stem in _stems(tables):
        want = None if named is None else named.get(stem)
        if named is not None and not want:
            continue
        rows = tables.rows(stem)
        key = find_date_key(tables, stem, limits)
        data: dict[str, list] = {}
        others = 0
        for c in measure_columns(tables, stem, key):
            if column_kind(rows, c) != "int":
                continue
            wanted = want is not None and c in want
            if not wanted and others >= limits.max_identity_columns:
                continue
            values = [cell_value(r.get(c, ""), "int") for r in rows]
            if not any(v != 0 for v in values if v is not None):
                continue
            data[c] = values
            others += not wanted
        columns = list(data)
        for i, a in enumerate(columns):
            for b in columns[i + 1:]:
                for c in columns:
                    if c not in (a, b) and (want is None or {a, b, c} & set(want)):
                        facts.extend(_identity_fact(stem, rows, data, (a, b, c), limits))
    return facts


def _identity_fact(stem: str, rows: tuple[Row, ...], data: dict[str, list], triple: tuple[str, str, str],
                   limits: TableLimits) -> list[Fact]:
    a, b, c = triple
    total = 0
    failing: list[int] = []
    # With this many failures the share cannot be met even if every row had all three values.
    rows_count = len(data[a])
    for index, (va, vb, vc) in enumerate(zip(data[a], data[b], data[c])):
        if va is None or vb is None or vc is None:
            continue
        total += 1
        if va + vb != vc:
            failing.append(index)
            if (rows_count - len(failing)) / rows_count < limits.identity_min_share:
                return []
    if total == 0 or (total - len(failing)) / total < limits.identity_min_share:
        return []
    name = f"rows of table {stem} where {c} = {a} + {b} does not hold"
    if failing:
        lines = [f"row {_row_number(rows[i])} ({a}={data[a][i]}, {b}={data[b][i]}, {c}={data[c][i]})"
                 for i in failing]
        note = f"{len(failing)} of {total} rows with all three values: {_shown(lines, limits.max_shown)}"
    else:
        note = f"it holds in all {total} rows with all three values"
    refs = (RowRef(stem, None, c),) + tuple(RowRef(stem, _row_number(rows[i]), c)
                                            for i in failing[:limits.max_shown])
    return [Fact("identity", name, len(failing), "rows", refs, note)]


# ---------------------------------------------------------------- extremes


def extreme_facts(tables: Tables, limits: TableLimits) -> list[Fact]:
    stems = _stems(tables)
    keys = {stem: find_date_key(tables, stem, limits) for stem in stems}
    dated = [(table_grain(tables, stem), stem) for stem in stems if keys[stem] is not None]
    dated = [(grain, stem) for grain, stem in dated if grain > 0]
    if dated:
        chosen = [min(dated, key=lambda item: item[0])[1]]
    elif any(keys.values()):
        chosen = [stem for stem in stems if keys[stem] is not None]
    else:
        chosen = stems
    facts: list[Fact] = []
    for stem in chosen:
        rows = tables.rows(stem)
        key = keys[stem]
        for column in measure_columns(tables, stem, key):
            kind = column_kind(rows, column)
            pairs = [(row, v) for row in rows if isinstance(v := cell_value(row.get(column, ""), kind), (int, float))]
            if not pairs:
                continue
            for word, pick in (("smallest", min), ("largest", max)):
                best = pick(v for _, v in pairs)
                hits = [row for row, v in pairs if v == best]
                facts.extend(_extreme_facts(stem, key, column, word, best, hits, limits))
    return facts


# A whole row is a fact of its own only when it is short enough to read at a glance.
_ROW_MAX_CHARS = 120


def _where_of(row: Row, key: DateKey | None) -> str:
    day = row_date(row, key) if key is not None else None
    return f"row {_row_number(row)}" + (f", date {day.isoformat()}" if day else "")


def _extreme_facts(stem: str, key: DateKey | None, column: str, word: str, best: int | float, hits: list[Row],
                   limits: TableLimits) -> list[Fact]:
    first = hits[0]
    ref = (RowRef(stem, _row_number(first), column),)
    note = f"at {_where_of(first, key)}"
    if len(hits) > 1:
        labels = []
        for row in hits[1:]:
            day = row_date(row, key) if key is not None else None
            labels.append(day.isoformat() if day else f"row {_row_number(row)}")
        others = "other row" if len(hits) == 2 else "other rows"
        note += f"; tied with {len(hits) - 1} {others}: {_shown(labels, limits.max_shown)}"
    facts = [Fact("extreme", f"{word} {column} in table {stem}", best, "", ref, note)]
    fields = ", ".join(f"{k}={v}" for k, v in first.items() if k != ROW_KEY)
    if len(fields) <= _ROW_MAX_CHARS:
        facts.append(Fact("extreme", f"the row of table {stem} with the {word} {column} ({_where_of(first, key)})",
                          fields, "", ref))
    return facts
