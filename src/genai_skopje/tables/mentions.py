"""What a question and its context mention about the tables (family F02, experiment): dates, numbers beside a
column name, values of key-like columns, numbers; and the rows they point to. General for any CSV tables; pure."""

import re
from datetime import date
from decimal import Decimal

from genai_skopje.tables.base import (Fact, Row, RowRef, TableLimits, TableMentions, Tables, column_kind,
                                      column_names, find_date_key, measure_columns, parse_number, row_date)
from genai_skopje.tables.inventory import render_row, row_name, row_number

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
_ALIASES = {**{m[:3]: i for i, m in enumerate(_MONTHS, 1)}, "sept": 9, **{m: i for i, m in enumerate(_MONTHS, 1)}}
_MONTH = "(" + "|".join(sorted(_ALIASES, key=len, reverse=True)) + ")"
_ORD = r"(?:st|nd|rd|th)?"
_ISO = re.compile(r"(?<!\d)(\d{4})[-/](\d{2})[-/](\d{2})(?!\d)")
_DMY = re.compile(rf"(?<!\d)(\d{{1,2}}){_ORD}\s+{_MONTH}\b\.?,?\s+(\d{{4}})(?!\d)", re.IGNORECASE)
_MDY = re.compile(rf"\b{_MONTH}\b\.?\s+(\d{{1,2}}){_ORD},?\s+(\d{{4}})(?!\d)", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.-])-?\d+(?:\.\d+)?")


def _dates(text: str) -> tuple[date, ...]:
    found: list[tuple[int, date]] = []
    for pattern, order in ((_ISO, "ymd"), (_DMY, "dmy"), (_MDY, "mdy")):
        for m in pattern.finditer(text):
            parts = m.groups()
            try:
                if order == "ymd":
                    day = date(int(parts[0]), int(parts[1]), int(parts[2]))
                elif order == "dmy":
                    day = date(int(parts[2]), _ALIASES[parts[1].lower()], int(parts[0]))
                else:
                    day = date(int(parts[2]), _ALIASES[parts[0].lower()], int(parts[1]))
            except ValueError:
                continue
            found.append((m.start(), day))
    unique: dict[date, None] = {}
    for _, day in sorted(found, key=lambda p: p[0]):
        unique.setdefault(day)
    return tuple(unique)


def _indexed(text: str, tables: Tables) -> tuple[tuple[str, str], ...]:
    names: dict[str, None] = {}
    for stem in tables.tables:
        for name in column_names(tables.rows(stem)):
            names.setdefault(name)
    found: list[tuple[int, str, str]] = []
    for name in names:
        words = r"[_ ]".join(re.escape(w) for w in name.split("_"))
        pattern = re.compile(rf"(?<!\w){words}(?!\w)\s*(?:#|=|:|no\.|number)?\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
        found.extend((m.start(), name, m.group(1)) for m in pattern.finditer(text))
    unique: dict[tuple[str, str], None] = {}
    for _, name, number in sorted(found, key=lambda p: p[0]):
        unique.setdefault((name, number))
    return tuple(unique)


def _key_values(tables: Tables, limits: TableLimits) -> set[str]:
    values: set[str] = set()
    for stem in tables.tables:
        rows = tables.rows(stem)
        for column in column_names(rows):
            if column_kind(rows, column) != "text":
                continue
            cells = [row.get(column, "").strip() for row in rows]
            distinct = {c for c in cells if c}
            unique_key = len(distinct) == len(cells)
            if unique_key or len(distinct) <= limits.max_list:
                values |= {v for v in distinct if len(v) >= 2 and parse_number(v) is None}
    return values


def _keys(text: str, tables: Tables, limits: TableLimits) -> tuple[str, ...]:
    lowered = text.lower()
    found: list[tuple[int, str]] = []
    for value in _key_values(tables, limits):
        if value.lower() not in lowered:
            continue
        m = re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.IGNORECASE)
        if m:
            found.append((m.start(), value))
    ordered = [v for _, v in sorted(found)]
    return tuple(ordered[:limits.max_list])


def find_light_mentions(text: str, tables: Tables, limits: TableLimits) -> TableMentions:
    """The dates and the numbers beside a column name only: no key values, which take a pass over every text cell."""
    return TableMentions(_dates(text)[:limits.max_mentions], (), _indexed(text, tables)[:limits.max_mentions])


def find_mentions(text: str, tables: Tables, limits: TableLimits) -> TableMentions:
    numbers: dict[str, None] = {}
    for m in _NUMBER.finditer(text):
        numbers.setdefault(m.group(0))
    return TableMentions(_dates(text)[:limits.max_mentions], _keys(text, tables, limits),
                         _indexed(text, tables)[:limits.max_mentions],
                         tuple(numbers)[:limits.max_list])


def _sum(rows: list[Row], column: str, kind: str) -> int | float | None:
    raws = [r for r in (row.get(column, "").strip() for row in rows) if r]
    if not raws:
        return None
    if kind == "int":
        return sum(int(r) for r in raws)
    return float(sum(Decimal(r) for r in raws))


def _date_facts(tables: Tables, mentions: TableMentions, limits: TableLimits) -> list[Fact]:
    facts: list[Fact] = []
    # The key, the rows by date and the measures are computed once per table, not once per mentioned date.
    prepared: dict[str, tuple] = {}
    for stem in tables.tables:
        key = find_date_key(tables, stem, limits)
        if key is None:
            continue
        rows = tables.rows(stem)
        by_day: dict[date, list[Row]] = {}
        for row in rows:
            found = row_date(row, key)
            if found is not None:
                by_day.setdefault(found, []).append(row)
        measures = [(c, column_kind(rows, c)) for c in measure_columns(tables, stem, key)]
        prepared[stem] = (key, rows, by_day, measures)
    for day in mentions.dates[:limits.max_mentions]:
        for stem, (key, rows, by_day, measures) in prepared.items():
            on_day = by_day.get(day, [])
            ref = RowRef(stem, None, key.date_column)
            iso = day.isoformat()
            if not on_day or key.subkey_column is not None:
                facts.append(Fact("mention", f"number of rows of table {stem} dated {iso}", len(on_day), "rows",
                                  (ref,)))
            if not on_day:
                continue
            if key.subkey_column is None:
                columns = column_names(rows)
                note = (f"{len(on_day)} rows on this date, the first {limits.max_mentioned_rows} shown"
                        if len(on_day) > limits.max_mentioned_rows else "")
                for row in on_day[:limits.max_mentioned_rows]:
                    facts.append(Fact("mention", row_name(stem, row, iso), render_row(row, columns),
                                      "", (RowRef(stem, row_number(row)),), note))
            else:
                for column, kind in measures:
                    total = _sum(on_day, column, kind)
                    if total is not None:
                        facts.append(Fact("mention", f"sum of column {column} over the rows of table {stem} dated {iso}",
                                          total, "", (RowRef(stem, None, column),)))
    return facts


def _key_facts(tables: Tables, mentions: TableMentions, limits: TableLimits) -> list[Fact]:
    facts: list[Fact] = []
    for value in mentions.keys[:limits.max_list]:
        wanted = value.lower()
        for stem in tables.tables:
            rows = tables.rows(stem)
            columns = column_names(rows)
            hits = [r for r in rows if any(r.get(c, "").strip().lower() == wanted for c in columns)]
            note = (f"{len(hits)} rows match, the first {limits.max_mentioned_rows} shown"
                    if len(hits) > limits.max_mentioned_rows else "")
            for row in hits[:limits.max_mentioned_rows]:
                facts.append(Fact("mention", row_name(stem, row, f"matches {value}"), render_row(row, columns), "",
                                  (RowRef(stem, row_number(row)),), note))
    return facts


def mentioned_row_facts(tables: Tables, mentions: TableMentions, limits: TableLimits) -> list[Fact]:
    return _date_facts(tables, mentions, limits) + _key_facts(tables, mentions, limits)
