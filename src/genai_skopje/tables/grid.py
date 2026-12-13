"""Keys and the date grid of the tables (family F02, experiment): which columns identify a row, which dates and
sub-key labels a table lacks, what a mentioned date or index points to. General for any CSV tables; pure."""

from collections import Counter
from datetime import date, timedelta
from itertools import combinations

from genai_skopje.tables.base import (Fact, Row, RowRef, TableLimits, TableMentions, Tables, column_names,
                                      find_date_key, parse_number, row_date, row_subkey)
from genai_skopje.tables.inventory import render_row, row_name, row_number, shown


def _compact_labels(labels: set[str], cap: int) -> str:
    """Consecutive integer labels as ranges (`0-23`), others listed in order; at most `cap` items."""
    if not labels:
        return ""
    if all(label.isascii() and label.isdigit() for label in labels):
        numbers = sorted({int(label) for label in labels})
        parts: list[str] = []
        start = prev = numbers[0]
        for n in numbers[1:] + [None]:
            if n is not None and n == prev + 1:
                prev = n
                continue
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            if n is not None:
                start = prev = n
    else:
        parts = sorted(labels)
    return shown(parts, cap)


def key_facts(tables: Tables, limits: TableLimits) -> list[Fact]:
    facts: list[Fact] = []
    cap = limits.max_shown
    for stem in tables.tables:
        rows = tables.rows(stem)
        if not rows:
            continue
        columns = column_names(rows)
        cells = {c: [row.get(c, "").strip() for row in rows] for c in columns}
        singles = [c for c in columns if "" not in cells[c] and len(set(cells[c])) == len(rows)]
        if singles:
            facts.append(Fact("keys", f"columns of table {stem} whose value is unique in every row", len(singles),
                              "columns", (RowRef(stem),), shown(singles, cap)))
        else:
            found: list[str] = []
            for a, b in list(combinations(columns, 2))[:limits.max_key_pairs]:
                if "" in cells[a] or "" in cells[b]:
                    continue
                if len(set(zip(cells[a], cells[b]))) == len(rows):
                    found.append(f"{a} + {b}")
            facts.append(Fact("keys", f"pairs of columns of table {stem} that together identify every row",
                              len(found), "pairs", (RowRef(stem),),
                              (shown(found, cap) + "; " if found else "") + "no single column is unique"))
        key = find_date_key(tables, stem, limits)
        if key is not None:
            ref = (RowRef(stem, None, key.date_column),)
            facts.append(Fact("keys", f"date column of table {stem}", key.date_column, "", ref))
            facts.append(Fact("keys", f"column that tells apart the rows of one date in table {stem}",
                              key.subkey_column or "none", "", ref,
                              "" if key.subkey_column else "one row per date"))
    return facts


def _most_common(counts: Counter) -> tuple[int, int]:
    """(rows per date, number of dates with it); the larger count on a tie."""
    return max(Counter(counts.values()).items(), key=lambda item: (item[1], item[0]))


def _scan(tables: Tables, stem: str, key) -> tuple[Counter, dict[date, set[str]]]:
    counts: Counter = Counter()
    labels: dict[date, set[str]] = {}
    for row in tables.rows(stem):
        day = row_date(row, key)
        if day is None:
            continue
        counts[day] += 1
        label = row_subkey(row, key)
        if label is not None:
            labels.setdefault(day, set()).add(label)
    return counts, labels


def grid_facts(tables: Tables, limits: TableLimits) -> list[Fact]:
    facts: list[Fact] = []
    cap = limits.max_shown
    for stem in tables.tables:
        key = find_date_key(tables, stem, limits)
        if key is None:
            continue
        counts, labels = _scan(tables, stem, key)
        if not counts:
            continue
        ref = (RowRef(stem, None, key.date_column),)
        first, last = min(counts), max(counts)
        facts.append(Fact("grid", f"number of distinct dates in table {stem}", len(counts), "dates", ref))
        facts.append(Fact("grid", f"first date in table {stem}", first.isoformat(), "", ref))
        facts.append(Fact("grid", f"last date in table {stem}", last.isoformat(), "", ref))
        gaps = [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)
                if first + timedelta(days=i) not in counts]
        facts.append(Fact("grid", f"calendar dates without a row in table {stem} between its first and last date",
                          len(gaps), "dates", ref, shown(gaps, cap)))
        if key.subkey_column is None:
            continue
        sub = key.subkey_column
        union: set[str] = set().union(*labels.values()) if labels else set()
        facts.append(Fact("grid", f"number of distinct {sub} labels in table {stem}", len(union), "labels", ref,
                          _compact_labels(union, cap)))
        typical, on_dates = _most_common(counts)
        facts.append(Fact("grid", f"usual number of rows per date in table {stem}", typical, "rows", ref,
                          f"on {on_dates} dates"))
        fewer = sorted((d for d in counts if counts[d] < typical))
        facts.append(Fact("grid", f"dates of table {stem} with fewer rows than the usual {typical}", len(fewer),
                          "dates", ref, shown([f"{d.isoformat()} ({counts[d]} rows)" for d in fewer], cap)))
        present = sum(len(v) for v in labels.values())
        missing = len(counts) * len(union) - sum(len(labels.get(d, ())) for d in counts)
        affected = sum(1 for d in counts if len(labels.get(d, ())) < len(union))
        facts.append(Fact("grid", f"missing (date, {sub}) cells in table {stem}", missing, "cells", ref,
                          f"on {affected} dates; {present} cells present"))
    return facts


def mentioned_date_facts(tables: Tables, mentions: TableMentions, limits: TableLimits) -> list[Fact]:
    facts: list[Fact] = []
    cap = limits.max_shown
    scans = {}
    for stem in tables.tables:
        key = find_date_key(tables, stem, limits)
        if key is not None:
            scans[stem] = (key, *_scan(tables, stem, key))
    for day in mentions.dates[:limits.max_mentions]:
        text = day.isoformat()
        for stem, (key, counts, labels) in scans.items():
            ref = (RowRef(stem, None, key.date_column),)
            facts.append(Fact("grid", f"number of rows of table {stem} dated {text}", counts.get(day, 0), "rows", ref))
            if day not in counts or key.subkey_column is None:
                continue
            sub = key.subkey_column
            union: set[str] = set().union(*labels.values()) if labels else set()
            here = labels.get(day, set())
            facts.append(Fact("grid", f"number of {sub} labels present on {text} in table {stem}", len(here),
                              "labels", ref, _compact_labels(here, cap)))
            facts.append(Fact("grid", f"number of {sub} labels missing on {text} in table {stem}",
                              len(union - here), "labels", ref, _compact_labels(union - here, cap)))
            if here:
                ordered = sorted(here, key=lambda s: (parse_number(s) is None, parse_number(s) or 0, s))
                facts.append(Fact("grid", f"first {sub} label on {text} in table {stem}", ordered[0], "", ref))
                facts.append(Fact("grid", f"last {sub} label on {text} in table {stem}", ordered[-1], "", ref))
    return facts


def _same_number(raw: str, wanted: int | float | None) -> bool:
    return wanted is not None and parse_number(raw.strip()) == wanted


def indexed_row_facts(tables: Tables, mentions: TableMentions, limits: TableLimits) -> list[Fact]:
    facts: list[Fact] = []
    for column, number in mentions.indexed[:limits.max_mentions]:
        wanted = parse_number(number)
        for stem in tables.tables:
            rows: tuple[Row, ...] = tables.rows(stem)
            columns = column_names(rows)
            name = next((c for c in columns if c.lower() == column.lower()), None)
            if name is None:
                continue
            hits = [r for r in rows if _same_number(r.get(name, ""), wanted)]
            if not hits:
                facts.append(Fact("mention", f"number of rows of table {stem} with {name} = {number}", 0, "rows",
                                  (RowRef(stem, None, name),)))
                continue
            note = (f"{len(hits)} rows match, the first {limits.max_mentioned_rows} shown"
                    if len(hits) > limits.max_mentioned_rows else "")
            for row in hits[:limits.max_mentioned_rows]:
                facts.append(Fact("mention", row_name(stem, row, f"{name} = {number}"), render_row(row, columns), "",
                                  (RowRef(stem, row_number(row)),), note))
    return facts
