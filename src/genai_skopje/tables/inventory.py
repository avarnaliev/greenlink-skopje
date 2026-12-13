"""Inventory of the tables (family F02, experiment): rows, columns, the kind and range of every column, the first and
last row. General for any CSV tables; pure, no model; a missing table or column leaves its fact out."""

from genai_skopje.tables.base import (ROW_KEY, Fact, Row, RowRef, TableLimits, Tables, cell_value, column_kind,
                                      column_names)

_ORDERED = ("int", "float", "date", "datetime", "time")


def row_number(row: Row) -> int | None:
    text = row.get(ROW_KEY, "")
    return int(text) if text.isdigit() else None


def render_row(row: Row, columns: tuple[str, ...], cap: int = 240) -> str:
    """All fields of a row in column order: `col=value; col=value`; cut with `...` after `cap` characters."""
    text = "; ".join(f"{c}={row.get(c, '')}" for c in columns)
    return text if len(text) <= cap else text[:cap - 3].rstrip() + "..."


def shown(items: list[str], cap: int) -> str:
    """At most `cap` items, then `and N more`; the caller counts the whole list."""
    text = ", ".join(items[:cap])
    return text + (f" and {len(items) - cap} more" if len(items) > cap else "")


def row_name(stem: str, row: Row, about: str) -> str:
    """`row 5 of table t (about)`; without a row number `row of table t (about)`."""
    number = row_number(row)
    return f"row {number} of table {stem} ({about})" if number is not None else f"row of table {stem} ({about})"


def _range(rows: tuple[Row, ...], column: str, kind: str) -> tuple[str, str] | None:
    if kind not in _ORDERED:
        return None
    pairs = []
    for row in rows:
        raw = row.get(column, "").strip()
        typed = cell_value(raw, kind)
        if typed is not None:
            pairs.append((typed, raw))
    if not pairs:
        return None
    try:
        return min(pairs, key=lambda p: p[0])[1], max(pairs, key=lambda p: p[0])[1]
    except TypeError:  # naive and aware date-times in one column cannot be compared
        return None


_KIND_WORDS = {"int": "whole numbers", "float": "decimal numbers", "date": "dates", "datetime": "date-times",
               "time": "times", "text": "text", "empty": "no values"}


def column_summary(rows: tuple[Row, ...], column: str) -> str:
    """One plain sentence: `whole numbers from 300 to 516, 10 distinct values, no empty cells`."""
    kind = column_kind(rows, column)
    values = [v for v in (row.get(column, "").strip() for row in rows) if v]
    empty = len(rows) - len(values)
    text = _KIND_WORDS[kind]
    bounds = _range(rows, column, kind)
    if bounds:
        text += f" from {bounds[0]} to {bounds[1]}"
    if kind != "empty":
        text += f", {len(set(values))} distinct values"
    return text + (f", {empty} empty cell{'s' if empty != 1 else ''}" if empty else ", no empty cells")


def inventory_facts(tables: Tables, limits: TableLimits) -> list[Fact]:
    facts: list[Fact] = []
    for stem in tables.tables:
        rows = tables.rows(stem)
        facts.append(Fact("inventory", f"number of data rows in table {stem}", len(rows), "rows", (RowRef(stem),)))
        if not rows:
            continue
        columns = column_names(rows)
        facts.append(Fact("inventory", f"number of columns in table {stem}", len(columns), "columns",
                          (RowRef(stem),), shown(list(columns), limits.max_shown)))
        for column in columns:
            facts.append(Fact("inventory", f"column {column} of table {stem}", column_summary(rows, column), "",
                              (RowRef(stem, None, column),)))
        for label, row in (("first", rows[0]), ("last", rows[-1])):
            facts.append(Fact("inventory", row_name(stem, row, f"{label} row"), render_row(row, columns), "",
                              (RowRef(stem, row_number(row)),)))
    return facts
