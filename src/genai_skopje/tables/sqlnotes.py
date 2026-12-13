"""Audit notes for the SQL agent (family F02 as a help, 1.12.2026): the audit of the tables, in a few plain sentences
next to the data-shape notes, instead of a closed JSON grammar the model is not trained for.

An adapter reads the active tables of the read-only SQL session as exact text; the fact functions of this package
(grid, agreement, identity) and its helpers (date key, mentions) do the work; their facts become short lines. A line goes
in only when the question names its table, one of its columns, or a date of it. General for any tables: no column name,
date or phrase of a real data set is known here. No model.
"""

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date

from genai_skopje.tables.base import (ROW_KEY, DateKey, Row, TableLimits, TableMentions, Tables, column_names,
                                      fact_cache, find_date_key, normalize_name, parse_number, row_date,
                                      seed_date_key)
from genai_skopje.tables.compare import agreement_facts, identity_facts
from genai_skopje.tables.grid import grid_facts, mentioned_date_facts
from genai_skopje.tables.mentions import find_light_mentions

HEADER = "Audit notes:"

# Lines of one kind beyond these are left out: the block is short, and the first lines are the most specific.
_MAX_AGREEMENT_LINES = 2
_MAX_IDENTITY_LINES = 3
# Names shorter than this are not looked for in the question.
_MIN_NAME_CHARS = 2



@dataclass
class AuditTiming:
    """Set by the audit: True when its deadline passed and the lines are only those built before."""

    timed_out: bool = False


# Order of the lines: dates and columns of the question first, the general ones last.
_DATE, _COLUMN, _GRID, _UNIT = range(4)


# ---------------------------------------------------------------- the adapter


def read_session_tables(session: object, names: Sequence[str], max_rows: int,
                        expired: Callable[[], bool] | None = None) -> Tables:
    """The tables `names` of a SQL session as text rows (None as "", the row number as `_row`). A table that would
    take the rows read past `max_rows` (all tables together) is left out, as is a name the session does not have.
    `expired` is asked before each table: when it says yes, no more tables are read."""
    conn = getattr(session, "_conn", None)
    known = {st.sql_name: st for st in getattr(session, "tables", ())}
    tables: dict[str, tuple[Row, ...]] = {}
    left = max_rows
    for name in dict.fromkeys(names):
        table = known.get(name)
        if conn is None or table is None or table.meta.row_count > left:
            continue
        if expired is not None and expired():
            break
        quoted = '"' + name.replace('"', '""') + '"'
        # The session's own reads keep their provenance: the audit reads without touching it.
        saved = list(session._current_read)  # type: ignore[attr-defined]
        saved_cols = set(session._current_read_cols)  # type: ignore[attr-defined]
        try:
            cursor = conn.execute(f"SELECT * FROM {quoted} LIMIT ?", (left + 1,))
            fields = [item[0] for item in cursor.description]
            fetched = cursor.fetchall()
        finally:
            session._current_read = saved  # type: ignore[attr-defined]
            session._current_read_cols = saved_cols  # type: ignore[attr-defined]
        if len(fetched) > left:
            continue
        rows = []
        for number, values in enumerate(fetched, start=1):
            row = {field: "" if value is None else str(value) for field, value in zip(fields, values)}
            row.setdefault(ROW_KEY, str(number))
            rows.append(row)
        tables[name] = tuple(rows)
        left -= len(rows)
    return Tables(tables)


# ---------------------------------------------------------------- what the question names


def _names(text: str, name: str) -> bool:
    """True when `name` (lower case, `_` = space) stands in `text` as a whole word or phrase."""
    words = [w for w in normalize_name(name).split("_") if w]
    if len("".join(words)) < _MIN_NAME_CHARS:
        return False
    pattern = r"(?<!\w)" + r"[_\s]+".join(re.escape(w) for w in words) + r"(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _plural(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _running_number(rows: tuple[Row, ...], column: str) -> bool:
    """True when the column holds the integers 1..n, each once (a record number)."""
    values = [parse_number(row.get(column, "").strip()) for row in rows]
    if len(values) < 2 or not all(isinstance(v, int) for v in values):
        return False
    return sorted(values) == list(range(1, len(values) + 1))


def _join(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ---------------------------------------------------------------- the lines


def _expired(deadline: float | None, clock: Callable[[], float], timing: AuditTiming | None) -> bool:
    if deadline is None or clock() < deadline:
        return False
    if timing is not None:
        timing.timed_out = True
    return True


def audit_lines(tables: Tables, question: str, limits: TableLimits | None = None, *, deadline: float | None = None,
                clock: Callable[[], float] = time.monotonic, timing: AuditTiming | None = None) -> list[str]:
    """The audit notes for `question` (Question + Context) as short sentences, the most specific first. Past `deadline`
    (on `clock`), checked before each kind of line, the kinds not yet built are left out and `timing` is flagged."""
    with fact_cache():
        return _audit_lines(tables, question, limits or TableLimits(), deadline, clock, timing)


def _audit_lines(tables: Tables, question: str, limits: TableLimits, deadline: float | None,
                 clock: Callable[[], float], timing: AuditTiming | None) -> list[str]:
    stems = sorted(stem for stem in tables.tables if tables.rows(stem))
    if not stems:
        return []
    mentions = find_light_mentions(question, tables, limits)
    keys = {stem: find_date_key(tables, stem, limits) for stem in stems}
    columns = {stem: column_names(tables.rows(stem)) for stem in stems}
    named_columns = {stem: {c for c in columns[stem] if _names(question, c)} for stem in stems}
    dates_of = {stem: _dates_in(tables, stem, keys[stem], mentions) for stem in stems}
    relevant = [stem for stem in stems if _names(question, stem) or named_columns[stem] or dates_of[stem]]
    if not relevant:
        return []
    lines: list[tuple[int, str]] = []
    narrowed = Tables({stem: tables.rows(stem) for stem in relevant})
    builders: list[Callable[[], list[tuple[int, str]]]] = [
        lambda: _date_lines(narrowed, TableMentions(dates=mentions.dates), limits),
        lambda: _agreement_lines(_agreement_input(narrowed, keys, named_columns, limits), question, limits),
        lambda: _identity_lines(narrowed, question, named_columns, limits),
        lambda: _index_lines(tables, stems, columns, named_columns, mentions),
        lambda: _grid_lines(narrowed, limits),
        lambda: _unit_lines(relevant, keys),
    ]
    for build in builders:
        if _expired(deadline, clock, timing):
            break
        lines += build()
    ordered = sorted(enumerate(lines), key=lambda item: (item[1][0], item[0]))
    return list(dict.fromkeys(line for _, (_, line) in ordered))


def _dates_in(tables: Tables, stem: str, key: DateKey | None, mentions: TableMentions) -> set[date]:
    if key is None or not mentions.dates:
        return set()
    present = {d for d in (row_date(row, key) for row in tables.rows(stem)) if d is not None}
    return present & set(mentions.dates)


_MISSING_LABELS = re.compile(r"number of (.+) labels missing on (\d{4}-\d{2}-\d{2}) in table (.+)")


def _date_lines(tables: Tables, mentions: TableMentions, limits: TableLimits) -> list[tuple[int, str]]:
    lines = []
    for fact in mentioned_date_facts(tables, mentions, limits):
        found = _MISSING_LABELS.fullmatch(fact.name)
        if found and isinstance(fact.value, int) and fact.value > 0:
            sub, day, stem = found.groups()
            lines.append((_DATE, f"On {day}, table {stem} has no rows for {sub} labels {fact.note}."))
    return lines


_DIFFERS = re.compile(r"dates where the daily sum of (.+) differs between table (.+) and table (.+)")


def _agreement_input(tables: Tables, keys: dict[str, DateKey | None], named_columns: dict[str, set[str]],
                     limits: TableLimits) -> Tables:
    """The tables to compare: when the question names columns, only those and the date key of each table."""
    if not any(named_columns[stem] for stem in tables.tables):
        return tables
    pruned: dict[str, tuple[Row, ...]] = {}
    for stem in tables.tables:
        key = keys[stem]
        keep = set(named_columns[stem]) | ({key.date_column, key.subkey_column} - {None} if key else set())
        pruned[stem] = tuple({name: value for name, value in row.items() if name in keep or name == ROW_KEY}
                             for row in tables.rows(stem))
        seed_date_key(pruned[stem], stem, limits, key)
    return Tables(pruned)


def _agreement_lines(tables: Tables, question: str, limits: TableLimits) -> list[tuple[int, str]]:
    pairs: dict[tuple[str, str], list[tuple[str, int]]] = {}
    for fact in agreement_facts(tables, limits):
        found = _DIFFERS.fullmatch(fact.name)
        if not found or not isinstance(fact.value, int) or fact.value <= 0:
            continue
        measure, left, right = found.groups()
        # A record number is never compared by its sums: they differ for no reason of interest.
        if _running_number(tables.rows(left), measure) or any(
                _running_number(tables.rows(right), ref.field) for ref in fact.refs[1:]):
            continue
        pairs.setdefault((left, right), []).append((measure, fact.value))
    lines = []
    for (left, right), differing in pairs.items():
        named = [item for item in differing if _names(question, item[0])]
        for measure, count in named or differing:
            lines.append((_COLUMN, f"The per-date sum of {measure} differs between tables {left} and {right} on "
                                   f"{_plural(count, 'date', 'dates')}."))
    return lines[:_MAX_AGREEMENT_LINES]


_IDENTITY = re.compile(r"rows of table (\S+) where (\S+) = (\S+) \+ (\S+) does not hold")


def _identity_lines(tables: Tables, question: str, named_columns: dict[str, set[str]], limits: TableLimits
                    ) -> list[tuple[int, str]]:
    lines = []
    for fact in identity_facts(tables, limits, named_columns):
        found = _IDENTITY.fullmatch(fact.name)
        if not found or not isinstance(fact.value, int):
            continue
        stem, c, a, b = found.groups()
        if not any(_names(question, column) for column in (a, b, c)):
            continue
        tail = "in every row" if fact.value == 0 else f"except in {_plural(fact.value, 'row', 'rows')}"
        lines.append((_COLUMN, f"In table {stem}, {c} = {a} + {b} {tail}."))
    return lines[:_MAX_IDENTITY_LINES]


def _index_lines(tables: Tables, stems: list[str], columns: dict[str, tuple[str, ...]],
                 named_columns: dict[str, set[str]], mentions: TableMentions) -> list[tuple[int, str]]:
    lines = []
    wanted = dict.fromkeys(c for stem in stems for c in sorted(named_columns[stem]))
    for column in wanted:
        holders = [stem for stem in stems if column in columns[stem] and _running_number(tables.rows(stem), column)]
        if len(holders) < 2:
            continue
        number = next((n for name, n in mentions.indexed if name.lower() == column.lower()), None)
        detail = f" (value {number} is a different record in {_join(holders)})" if number is not None else ""
        lines.append((_COLUMN, f"Column {column} numbers the rows of each table separately{detail}."))
    return lines


_USUAL = re.compile(r"usual number of rows per date in table (.+)")
_FEWER = re.compile(r"dates of table (.+) with fewer rows than the usual \d+")
_MISSING_CELLS = re.compile(r"missing \(date, (.+)\) cells in table (.+)")


def _grid_lines(tables: Tables, limits: TableLimits) -> list[tuple[int, str]]:
    facts = grid_facts(tables, limits)
    usual = {m.group(1): f.value for f in facts if (m := _USUAL.fullmatch(f.name))}
    fewer = {m.group(1): f.value for f in facts if (m := _FEWER.fullmatch(f.name))}
    missing = {m.group(2): (m.group(1), f.value) for f in facts if (m := _MISSING_CELLS.fullmatch(f.name))}
    lines = []
    for stem in tables.tables:
        if stem not in usual or stem not in fewer or stem not in missing or not isinstance(fewer[stem], int):
            continue
        sub, cells = missing[stem]
        key = find_date_key(tables, stem, limits)
        if key is None or not isinstance(cells, int):
            continue
        few = fewer[stem]
        lines.append((_GRID, f"Table {stem} has one row per {key.date_column} and {sub}; "
                             f"{_plural(few, 'date has', 'dates have')} fewer rows than the usual {usual[stem]}; "
                             f"{cells} ({key.date_column}, {sub}) {'pair is' if cells == 1 else 'pairs are'} "
                             f"missing in all."))
    return lines


def _unit_lines(relevant: list[str], keys: dict[str, DateKey | None]) -> list[tuple[int, str]]:
    lines = []
    for stem in relevant:
        key = keys[stem]
        if key is None:
            continue
        what = (f"{key.date_column} (no sub-key)" if key.subkey_column is None
                else f"{key.date_column} and {key.subkey_column} pair")
        lines.append((_UNIT, f"One row of table {stem} is one {what}."))
    return lines


# ---------------------------------------------------------------- the block


def render_audit_block(lines: Sequence[str], max_chars: int) -> str:
    """`Audit notes:` and the lines, cut before the first line that would take the block past `max_chars`; "" when
    not even the first line fits."""
    kept: list[str] = []
    for line in lines:
        if len("\n".join([HEADER, *kept, line])) > max_chars:
            break
        kept.append(line)
    return "\n".join([HEADER, *kept]) if kept else ""


def build_audit_lines(session: object, question: str, names: Sequence[str], max_rows: int, *,
                      max_seconds: float | None = None, clock: Callable[[], float] = time.monotonic,
                      timing: AuditTiming | None = None) -> list[str]:
    """The lines for the active tables `names` of a SQL session (see `read_session_tables` for the row limit). The
    rows of a table are read only when the question names the table or one of its columns, or holds a date (the
    rows then tell whether the table has it). Past `max_seconds` the work stops and keeps the lines built so far;
    `timing` is flagged."""
    timing = timing if timing is not None else AuditTiming()
    deadline = None if max_seconds is None else clock() + max_seconds
    wanted = _relevant_names(session, question, names)
    if not wanted:
        return []
    tables = read_session_tables(session, wanted, max_rows, lambda: _expired(deadline, clock, timing))
    if timing.timed_out:
        return []
    return audit_lines(tables, question, deadline=deadline, clock=clock, timing=timing)


def _relevant_names(session: object, question: str, names: Sequence[str]) -> list[str]:
    """The tables of `names` the question names from the schema alone; all of them when it holds a date."""
    known = {st.sql_name: st for st in getattr(session, "tables", ())}
    dated = bool(find_light_mentions(question, Tables({}), TableLimits()).dates)
    wanted = []
    for name in dict.fromkeys(names):
        table = known.get(name)
        if table is None:
            continue
        if dated or _names(question, name) or any(_names(question, column.name) for column in table.meta.columns):
            wanted.append(name)
    return wanted


__all__ = ["HEADER", "AuditTiming", "audit_lines", "build_audit_lines", "read_session_tables", "render_audit_block"]
