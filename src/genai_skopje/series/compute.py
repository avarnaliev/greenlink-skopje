"""Facts of the period-series family, computed in the program from a Table (no file reading, no model).

Every function returns a list of Fact. A percent column is stored as a fraction and shown x100 as percent. Derived
figures are rounded to 2 decimals only when written, from the unrounded stored values; counts stay integers. A blank
cell is said to be blank, a cell with text that is no number to be non-numeric; neither enters a calculation.
"""

import re
from collections.abc import Sequence

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.series.table import Column, Row, Table, century_of, period_key

_PREFIX = {"m": -3, "": 0, "k": 3, "M": 6, "G": 9, "T": 12}
_SPLIT = re.compile(r"^([mkMGT]?)([A-Za-z][A-Za-z/]*)$")
_OPS = {">": ">", ">=": ">=", "<": "<", "<=": "<="}


# ---------------------------------------------------------------- units

def _split_unit(unit: str) -> tuple[int, str] | None:
    """The power of ten of the SI prefix (m, k, M, G, T) and the base symbol of a unit; the whole unit is the base
    when stripping a prefix leaves nothing (a one-letter unit)."""
    found = _SPLIT.match((unit or "").strip())
    if found is None:
        return None
    prefix, base = found.groups()
    return (_PREFIX[prefix], base) if base else (0, prefix)


def convert(value: float, unit_in: str, unit_out: str) -> float:
    """The value in another unit with the same base symbol, by the SI prefix (m, k, M, G, T) of each: kWh to MWh,
    W to kW, kg to g. Raises ValueError when a unit does not split so or the base symbols differ."""
    a, b = _split_unit(unit_in), _split_unit(unit_out)
    if a is None or b is None or a[1] != b[1]:
        raise ValueError(f"cannot convert {unit_in!r} to {unit_out!r}")
    shift = a[0] - b[0]
    return value * 10 ** shift if shift >= 0 else value / 10 ** -shift


def _convertible(unit_in: str | None, unit_out: str | None) -> bool:
    if not unit_in or not unit_out:
        return False
    a, b = _split_unit(unit_in), _split_unit(unit_out)
    return a is not None and b is not None and a[1] == b[1]


# ---------------------------------------------------------------- helpers

def _num(x: float) -> str:
    r = round(x, 2)
    return f"{(0.0 if r == 0 else r):.2f}"


def _signed(x: float) -> str:
    r = round(x, 2)
    return "0.00" if r == 0 else f"{r:+.2f}"


def _whole_number(x: float) -> bool:
    return x == int(x)


def _cell(x: float) -> str:
    """A stored value as written: a whole number without decimals, anything else to 2 decimals."""
    return str(int(x)) if _whole_number(x) else _num(x)


def _signed_cell(x: float) -> str:
    return "0" if x == 0 else f"{int(x):+d}"


def _stored(v: float) -> str:
    return format(v, ".12g")


def _shown(col: Column, stored: float) -> float:
    return stored * 100 if col.percent else stored


def _shown_text(col: Column, stored: float) -> str:
    """A value of a column as written: percent columns x100 with 2 decimals and a percent sign, others as stored."""
    shown = _shown(col, stored)
    return _with_unit(_num(shown) if col.percent else _cell(shown), col)


def _with_unit(text: str, col: Column, unit: str | None = None) -> str:
    if col.percent:
        return f"{text}%"
    unit = unit if unit is not None else col.unit
    if unit and unit not in col.title:
        return f"{text} {unit}"
    return text


def _name(table: Table) -> str:
    return " ".join(table.role_words) if table.role_words else "data"


def _role(table: Table) -> str:
    return f"In the {_name(table)} file,"


def _whole(table: Table) -> RowRef:
    return RowRef(file=table.key, row=None, field="")


def _find(table: Table, label: str) -> Row | None:
    """The row of a label as written, else the row whose label is the same period in another written form."""
    text = (label or "").strip()
    for row in table.rows:
        if row.label.strip() == text:
            return row
    century = century_of(r.label for r in table.rows)
    want = period_key(text, century)
    if want is None:
        return None
    for row in table.rows:
        if period_key(row.label, century) == want:
            return row
    return None


def _state(row: Row, col: Column) -> str:
    """Why a cell has no number: "non-numeric" when it holds text, else "blank"."""
    return "non-numeric" if any(index == col.index for index, _ in row.texts) else "blank"


def _value(row: Row, col: Column) -> float | None:
    return row.values[col.index] if col.index < len(row.values) else None


def _ref(table: Table, row: Row, col: Column) -> RowRef:
    return RowRef(file=table.key, row=row.sheet_row, field=col.letter)


def _signed_key(x: float) -> str:
    """A signed change as a key value: drops a leading '+' so both '+2.50' and '2.50' match, keeps '-' when negative."""
    return _signed(x).lstrip("+")


def _keys(sentence: str, *items: str) -> tuple[str, ...]:
    """Up to 4 distinct non-empty key values that occur literally in `sentence`."""
    return tuple(dict.fromkeys(item for item in items if item and item in sentence))[:4]


def _missing_row(table: Table, label: str, topic: str) -> Fact:
    sentence = f"{_role(table)} no row is labelled {label}."
    return Fact(topic, f"row {label}", None, refs=(_whole(table),), sentence=sentence,
                keys=_keys(sentence, "no row", label))


def _direction(first: float, second: float) -> str:
    return "rose" if second > first else "fell" if second < first else "no difference"


def _converted(col: Column, stored: float, unit_out: str | None) -> tuple[float, str | None]:
    """The shown value of a column in the output unit when the units allow it, with the unit it is in."""
    if _convertible(col.unit, unit_out):
        return convert(stored, col.unit, unit_out), unit_out
    return _shown(col, stored), col.unit


# ---------------------------------------------------------------- facts

def values_at(table: Table, columns: Sequence[Column], labels: Sequence[str]) -> list[Fact]:
    facts: list[Fact] = []
    for label in labels:
        row = _find(table, label)
        if row is None:
            facts.append(_missing_row(table, label, "values"))
            continue
        for col in columns:
            v = _value(row, col)
            ref = _ref(table, row, col)
            if v is None:
                text = next((t for index, t in row.texts if index == col.index), None)
                said = (f"is blank for {row.label}" if text is None
                        else f"is non-numeric for {row.label}: the cell holds the text {text!r}")
                sentence = f"{_role(table)} {col.title} {said}."
                facts.append(Fact("values", f"{col.title} at {row.label}", None, refs=(ref,), sentence=sentence,
                                  keys=_keys(sentence, "blank" if text is None else "non-numeric", text or "")))
                continue
            shown = _shown(col, v)
            tail = f" (stored as {_stored(v)})" if col.percent else ""
            sentence = f"{_role(table)} {col.title} for {row.label} is {_shown_text(col, v)}{tail}."
            key_num = _num(shown) if col.percent else _cell(shown)
            facts.append(Fact("values", f"{col.title} at {row.label}", round(shown, 2),
                              "%" if col.percent else col.unit or "", (ref,), sentence=sentence,
                              keys=_keys(sentence, key_num)))
    return facts


def changes(table: Table, columns: Sequence[Column], first: str, second: str) -> list[Fact]:
    row_a, row_b = _find(table, first), _find(table, second)
    facts = [_missing_row(table, label, "change") for label, row in ((first, row_a), (second, row_b))
             if row is None]
    if row_a is None or row_b is None:
        return facts
    for col in columns:
        a, b = _value(row_a, col), _value(row_b, col)
        refs = (_ref(table, row_a, col), _ref(table, row_b, col))
        if a is None or b is None:
            empty = row_a if a is None else row_b
            state = _state(empty, col)
            sentence = (f"{_role(table)} {col.title} is {state} for {empty.label}, so no change "
                        f"between {row_a.label} and {row_b.label} can be computed.")
            facts.append(Fact("change", f"{col.title} change", None, refs=refs, sentence=sentence,
                              keys=_keys(sentence, state)))
            continue
        sa, sb = _shown(col, a), _shown(col, b)
        diff = sb - sa
        direction = _direction(a, b)
        head = (f"{_role(table)} {col.title} went from {_shown_text(col, a)} ({row_a.label}) "
                f"to {_shown_text(col, b)} ({row_b.label}): {direction}")
        if a == 0:
            rel_text = "the relative change is undefined because the first value is zero"
            rel_key = ""
        else:
            rel = 100 * (b - a) / a
            rel_text = f"{_signed(rel)}% relative to {row_a.label}"
            rel_key = _signed_key(rel)
        if col.percent:
            change = f"{_signed(diff)} percentage points"
            diff_key = _signed_key(diff)
        else:
            change = _signed_cell(diff) if _whole_number(a) and _whole_number(b) else _signed(diff)
            diff_key = change.lstrip("+")
        sentence = f"{head}, {change}, {rel_text}."
        facts.append(Fact("change", f"{col.title} change from {row_a.label} to {row_b.label}",
                          round(diff, 2), "pp" if col.percent else col.unit or "", refs,
                          note=direction, sentence=sentence, keys=_keys(sentence, diff_key, rel_key)))
    return facts


def changes_summary(table: Table, columns: Sequence[Column], first: str, second: str) -> Fact | None:
    """One combined change fact when at least two columns have numeric values in both periods, carrying every
    column's direction, change and primary key value so multi-column comparisons sit in F1."""
    row_a, row_b = _find(table, first), _find(table, second)
    if row_a is None or row_b is None:
        return None
    clauses: list[str] = []
    refs: list[RowRef] = []
    key_items: list[str] = []
    for col in columns:
        a, b = _value(row_a, col), _value(row_b, col)
        if a is None or b is None:
            continue
        sa, sb = _shown(col, a), _shown(col, b)
        diff = sb - sa
        direction = _direction(a, b)
        refs.extend((_ref(table, row_a, col), _ref(table, row_b, col)))
        if col.percent:
            diff_str = f"{_signed(diff)} percentage points"
            rel_part = f", {_signed(100 * (b - a) / a)}%" if a != 0 else ""
            clauses.append(f"{col.title} {direction} ({diff_str}{rel_part})")
            key_items.append(_signed_key(diff))
        else:
            diff_str = _signed_cell(diff) if _whole_number(a) and _whole_number(b) else _signed(diff)
            if a != 0:
                rel = 100 * (b - a) / a
                clauses.append(f"{col.title} {direction} ({diff_str}, {_signed(rel)}%)")
                key_items.append(_signed_key(rel))
            else:
                clauses.append(f"{col.title} {direction} ({diff_str})")
                key_items.append(diff_str.lstrip("+"))
    if len(clauses) < 2:
        return None
    sentence = f"{_role(table)} from {row_a.label} to {row_b.label}: {'; '.join(clauses)}."
    return Fact("change", f"changes from {row_a.label} to {row_b.label}", len(clauses), "count",
                tuple(refs), sentence=sentence, keys=_keys(sentence, *key_items))


def ratio(table_a: Table, col_a: Column, table_b: Table, col_b: Column, label_a: str, label_b: str | None,
          as_percent: bool) -> list[Fact]:
    if col_a.percent != col_b.percent:
        return []
    row_a = _find(table_a, label_a)
    row_b = _find(table_b, label_b or label_a)
    if row_a is None:
        return [_missing_row(table_a, label_a, "ratio")]
    if row_b is None:
        return [_missing_row(table_b, label_b or label_a, "ratio")]
    a, b = _value(row_a, col_a), _value(row_b, col_b)
    refs = (_ref(table_a, row_a, col_a), _ref(table_b, row_b, col_b))
    where = row_a.label if row_a.label == row_b.label else f"{row_a.label} and {row_b.label}"
    name = f"{col_a.title} relative to {col_b.title}"
    if a is None or b is None:
        row, col = (row_a, col_a) if a is None else (row_b, col_b)
        state = _state(row, col)
        sentence = f"The ratio for {where} cannot be computed: {col.title} is {state}."
        return [Fact("ratio", name, None, refs=refs, sentence=sentence, keys=_keys(sentence, state))]
    if b == 0:
        sentence = f"The ratio for {where} is undefined: {col_b.title} is zero."
        return [Fact("ratio", name, None, refs=refs, sentence=sentence, keys=_keys(sentence, "undefined", "zero"))]
    q = a / b
    shown_a = f"{_num(a * 100)}%" if col_a.percent else _cell(a)
    shown_b = f"{_num(b * 100)}%" if col_b.percent else _cell(b)
    core = (f"{col_a.title} (in the {_name(table_a)} file, {row_a.label}) is {shown_a} and {col_b.title} "
            f"(in the {_name(table_b)} file, {row_b.label}) is {shown_b}")
    if as_percent:
        pct = _num(q * 100)
        sentence = f"{core}, so the first is {pct}% of the second."
        return [Fact("ratio", name, round(q * 100, 2), "%", refs, sentence=sentence, keys=_keys(sentence, pct))]
    val = _num(q)
    sentence = f"{core}, so the first divided by the second is {val}."
    return [Fact("ratio", name, round(q, 2), "", refs, sentence=sentence, keys=_keys(sentence, val))]


def _factor(col: Column, stored: float) -> str:
    return f"{col.title} (stored as {_stored(stored)})" if col.percent else f"{col.title} ({_cell(stored)})"


def product(table: Table, col_a: Column, col_b: Column, label: str, unit_out: str | None = None) -> list[Fact]:
    """a x b with a percent column used as its stored fraction. The result has the unit the part wrote (`unit_out`);
    without one it has no unit and the sentence says it is the product of the column with a unit and the fraction."""
    row = _find(table, label)
    if row is None:
        return [_missing_row(table, label, "product")]
    a, b = _value(row, col_a), _value(row, col_b)
    refs = (_ref(table, row, col_a), _ref(table, row, col_b))
    name = f"{col_a.title} times {col_b.title} at {row.label}"
    if a is None or b is None:
        col = col_a if a is None else col_b
        state = _state(row, col)
        sentence = f"{_role(table)} the product for {row.label} cannot be computed: {col.title} is {state}."
        return [Fact("product", name, None, refs=refs, sentence=sentence, keys=_keys(sentence, state))]
    p = a * b
    plain = (col_b if col_a.percent else col_a) if col_a.percent != col_b.percent else None
    unit = unit_out or None
    num = _num(p)
    if unit:
        text, tail = f"{num} {unit}", ""
    elif plain is not None:
        what = f"the column in {plain.unit}" if plain.unit else "the column"
        text, tail = num, f" (the product of {what} and the fraction; no unit is stated for the result)"
    else:
        text, tail = num, " (the product of the two columns; no unit is stated for the result)"
    sentence = f"{_role(table)} for {row.label}, {_factor(col_a, a)} multiplied by {_factor(col_b, b)} is {text}{tail}."
    return [Fact("product", name, round(p, 2), unit or "", refs, sentence=sentence, keys=_keys(sentence, num))]


def gap(table: Table, col_big: Column, col_small: Column, label: str, unit_out: str | None) -> list[Fact]:
    row = _find(table, label)
    if row is None:
        return [_missing_row(table, label, "gap")]
    a, b = _value(row, col_big), _value(row, col_small)
    refs = (_ref(table, row, col_big), _ref(table, row, col_small))
    name = f"{col_big.title} minus {col_small.title} at {row.label}"
    if a is None or b is None:
        col = col_big if a is None else col_small
        state = _state(row, col)
        sentence = f"{_role(table)} the gap for {row.label} cannot be computed: {col.title} is {state}."
        return [Fact("gap", name, None, refs=refs, sentence=sentence, keys=_keys(sentence, state))]
    big, unit = _converted(col_big, a, unit_out)
    small, _ = _converted(col_small, b, unit_out)
    diff = big - small
    suffix = f" {unit}" if unit else ""
    diff_text = _num(diff)
    if big == 0:
        share = "its share of the larger value is undefined because that value is zero"
        share_key = ""
    else:
        share_key = _num(100 * diff / big)
        share = f"{share_key}% of {col_big.title}"
    sentence = (f"{_role(table)} for {row.label}, {col_big.title} is {_num(big)}{suffix} and "
                f"{col_small.title} is {_num(small)}{suffix}: the gap is {diff_text}{suffix}, {share}.")
    return [Fact("gap", name, round(diff, 2), unit or "", refs, sentence=sentence,
                 keys=_keys(sentence, diff_text, share_key))]


def label_range(table: Table, first: str, last: str) -> list[str]:
    """The labels from `first` to `last` inclusive, in table order (empty when either is not in the table)."""
    a, b = _find(table, first), _find(table, last)
    if a is None or b is None:
        return []
    labels = [r.label for r in table.rows]
    i, j = labels.index(a.label), labels.index(b.label)
    return labels[min(i, j):max(i, j) + 1]


def pooled_share(table: Table, col_big: Column, col_small: Column, share_col: Column,
                 labels: Sequence[str]) -> list[Fact]:
    wanted = {r.label for r in (_find(table, x) for x in labels) if r is not None}
    rows = [r for r in table.rows if r.label in wanted]
    if not rows:
        sentence = f"{_role(table)} none of the listed periods is in the table."
        return [Fact("pooled", "pooled share", None, refs=(_whole(table),), sentence=sentence,
                     keys=_keys(sentence, "none"))]
    used = [(r, _value(r, col_big), _value(r, col_small)) for r in rows]
    used = [(r, a, b) for r, a, b in used if a is not None and b is not None]
    shares = [(r, _value(r, share_col)) for r in rows]
    shares = [(r, s) for r, s in shares if s is not None]
    span = f"{rows[0].label} to {rows[-1].label}" if len(rows) > 1 else rows[0].label
    refs = tuple(_ref(table, r, c) for r, _, _ in used for c in (col_big, col_small))
    name = f"pooled share over {span}"
    sum_big = sum(a for _, a, _ in used)
    sum_small = sum(b for _, _, b in used)
    if not used or sum_big == 0:
        sentence = (f"{_role(table)} the pooled share over {span} cannot be computed: "
                    f"the summed {col_big.title} is zero or missing.")
        return [Fact("pooled", name, None, refs=refs, sentence=sentence, keys=_keys(sentence, "cannot be computed"))]
    pooled = 100 * (sum_big - sum_small) / sum_big
    pooled_key = _num(pooled)
    text = (f"{_role(table)} over {len(rows)} periods ({span}), {col_big.title} sums to "
            f"{_num(sum_big)} and {col_small.title} to {_num(sum_small)}, a pooled share of "
            f"{pooled_key}% of {col_big.title}")
    if len(used) != len(rows):
        text += f" ({len(used)} of the {len(rows)} periods have both values)"
    mean_key = ""
    if shares:
        mean_val = sum(_shown(share_col, s) for _, s in shares) / len(shares)
        mean_key = _num(mean_val)
        unit_word = " percentage points" if share_col.percent else ""
        text += (f"; the simple mean of {share_col.title} over {len(shares)} periods is {mean_key}"
                 f"{'%' if share_col.percent else ''}, which differs from the pooled share by "
                 f"{_signed(pooled - mean_val)}{unit_word}.")
        refs += tuple(_ref(table, r, share_col) for r, _ in shares)
    else:
        text += f"; {share_col.title} is blank in every listed period."
    return [Fact("pooled", name, round(pooled, 2), "%", refs, sentence=text,
                 keys=_keys(text, pooled_key, mean_key))]


def mean(table: Table, column: Column, labels: Sequence[str], unit_out: str | None = None) -> list[Fact]:
    """The simple arithmetic mean of one column across the listed periods (percent columns shown x100 as %)."""
    wanted = {r.label for r in (_find(table, x) for x in labels) if r is not None}
    rows = [r for r in table.rows if r.label in wanted]
    if not rows:
        sentence = f"{_role(table)} none of the listed periods is in the table."
        return [Fact("mean", f"mean {column.title}", None, refs=(_whole(table),), sentence=sentence,
                     keys=_keys(sentence, "none"))]
    used = [(r, _value(r, column)) for r in rows]
    used = [(r, v) for r, v in used if v is not None]
    span = f"{rows[0].label} to {rows[-1].label}" if len(rows) > 1 else rows[0].label
    name = f"mean {column.title} over {span}"
    if not used:
        sentence = f"{_role(table)} {column.title} is blank in every listed period ({span})."
        return [Fact("mean", name, None, refs=(_whole(table),), sentence=sentence, keys=_keys(sentence, "blank"))]
    avg = sum(_converted(column, v, unit_out)[0] for _, v in used) / len(used)
    _, unit = _converted(column, used[0][1], unit_out)
    refs = tuple(_ref(table, r, column) for r, _ in used)
    num = _num(avg)
    shown = _with_unit(num, column, unit)
    tail = f" ({len(used)} of the {len(rows)} periods have a value)" if len(used) != len(rows) else ""
    text = f"{_role(table)} the simple mean of {column.title} over {len(used)} periods ({span}) is {shown}{tail}."
    return [Fact("mean", name, round(avg, 2), "%" if column.percent else unit or "", refs, sentence=text,
                 keys=_keys(text, num))]


def extremes(table: Table, column: Column, which: str, unit_out: str | None) -> list[Fact]:
    kind = "highest" if which == "max" else "lowest"
    filled = [(r, _value(r, column)) for r in table.rows]
    filled = [(r, v) for r, v in filled if v is not None]
    blanks = len(table.rows) - len(filled)
    if not filled:
        sentence = f"{_role(table)} {column.title} has no value in any period."
        return [Fact("extreme", f"{kind} {column.title}", None, refs=(_whole(table),), sentence=sentence,
                     keys=_keys(sentence, "no value"))]
    best = max(v for _, v in filled) if which == "max" else min(v for _, v in filled)
    tied = [r for r, v in filled if v == best]
    shown, unit = _converted(column, best, unit_out)
    labels = ", ".join(r.label for r in tied)
    written = _cell(shown) if (not column.percent and shown == best) else _num(shown)
    text = (f"{_role(table)} the {kind} {column.title} is {_with_unit(written, column, unit)}, "
            f"in {labels}")
    if len(tied) > 1:
        text += f" ({len(tied)} periods are tied)"
    text += f"; {len(filled)} periods have a value" + (f" and {blanks} are blank." if blanks else ".")
    return [Fact("extreme", f"{kind} {column.title}", round(shown, 2), "%" if column.percent else unit or "",
                 tuple(_ref(table, r, column) for r in tied), note=labels, sentence=text,
                 keys=_keys(text, written, *(r.label for r in tied[:3])))]


def _holds(v: float, op: str, threshold: float) -> bool:
    if op == ">":
        return v > threshold
    if op == ">=":
        return v >= threshold
    if op == "<":
        return v < threshold
    if op == "<=":
        return v <= threshold
    raise ValueError(f"unknown operator {op!r}")


def screen(table: Table, conditions: Sequence[tuple[Column, str, float]]) -> list[Fact]:
    tested = len(table.rows)
    blank = [r for r in table.rows if any(_value(r, c) is None for c, _, _ in conditions)]
    passing = [r for r in table.rows
               if all((v := _value(r, c)) is not None and _holds(v, op, t) for c, op, t in conditions)]
    parts = [f"{c.title} {_OPS[op]} {_shown_text(c, t)}" for c, op, t in conditions]
    labels = ", ".join(r.label for r in passing)
    verb = "has" if len(blank) == 1 else "have"
    text = (f"{_role(table)} {len(passing)} of {tested} periods qualify ({' and '.join(parts)}): "
            f"{labels if passing else 'none'}. {tested} periods were tested; {len(blank)} "
            f"{verb} a blank in a tested column and cannot qualify.")
    refs = tuple(_ref(table, r, c) for r in passing for c, _, _ in conditions) or (_whole(table),)
    key_items = tuple(r.label for r in passing[:4]) if passing else ("0", "none")
    return [Fact("screen", "periods meeting the conditions", len(passing), "count", refs, note=labels,
                 sentence=text, keys=_keys(text, *key_items))]


def row_summary(table: Table, label: str) -> list[Fact]:
    """One fact about a row asked for by its period alone: its label, sheet row, place among the labelled rows, how
    many columns hold a value and the first and last year of the label as numbers."""
    row = _find(table, label)
    if row is None:
        return [_missing_row(table, label, "values")]
    index = table.rows.index(row)
    total = len(table.rows)
    place = ("the first" if index == 0 else "the last" if index == total - 1 else f"number {index + 1}")
    filled = sum(1 for col in table.columns if _value(row, col) is not None)
    text = (f"{_role(table)} the label {row.label} is on sheet row {row.sheet_row}, {place} of {total} labelled "
            f"rows, and {filled} of {len(table.columns)} columns hold a value there")
    key = period_key(row.label, century_of(r.label for r in table.rows))
    if key is not None:
        text += (f"; its year is {key[0]}" if key[0] == key[1]
                 else f"; its start year is {key[0]} and its end year is {key[1]}")
    sentence = text + "."
    return [Fact("values", f"row {row.label}", filled, "count", (RowRef(file=table.key, row=row.sheet_row, field=""),),
                 sentence=sentence, keys=_keys(sentence, row.label, str(row.sheet_row)))]


def _dimension_end(dimension: str | None) -> int | None:
    match = re.search(r"(\d+)\s*$", dimension or "")
    return int(match.group(1)) if match else None


def coverage(table: Table) -> list[Fact]:
    rows = table.rows
    whole = (_whole(table),)
    if not rows:
        sentence = f"{_role(table)} no row has a period label."
        return [Fact("coverage", "populated rows", 0, "count", whole, sentence=sentence,
                     keys=_keys(sentence, "no row"))]
    populated = [r for r in rows if any(v is not None for v in r.values)]
    text = (f"{_role(table)} {len(populated)} of {len(rows)} labelled rows hold at least one value, "
            f"from {rows[0].label} (row {rows[0].sheet_row}) to {rows[-1].label} (row {rows[-1].sheet_row})")
    data_end = max(r.sheet_row for r in rows)
    reach = []
    declared = _dimension_end(table.dimension)
    if declared is not None and declared > data_end:
        reach.append(f"the declared dimension {table.dimension} reaches row {declared}")
    if table.last_row > data_end:
        reach.append(f"the sheet holds rows up to {table.last_row}")
    if reach:
        text += f"; the data end at row {data_end} while " + " and ".join(reach)
    sentence = text + "."
    facts = [Fact("coverage", "populated rows", len(populated), "count", whole, sentence=sentence,
                  keys=_keys(sentence, str(len(populated)), rows[0].label, rows[-1].label))]
    counts = [(c, sum(1 for r in rows if _value(r, c) is None and _state(r, c) == "blank")) for c in table.columns]
    counts = [(c, n) for c, n in counts if n]
    texts = [(c, sum(1 for r in rows if _state(r, c) == "non-numeric")) for c in table.columns]
    texts = [(c, n) for c, n in texts if n]
    if counts:
        listing = "; ".join(f"{c.title}: {n}" for c, n in counts)
        said = f"{_role(table)} blank cells among the {len(rows)} labelled rows, by column: {listing}"
    else:
        said = f"{_role(table)} no labelled row has a blank cell"
    if texts:
        said += "; non-numeric cells, by column: " + "; ".join(f"{c.title}: {n}" for c, n in texts)
    blank_sentence = said + "."
    blank_total = sum(n for _, n in counts)
    facts.append(Fact("coverage", "blank cells", blank_total, "count", whole, sentence=blank_sentence,
                      keys=_keys(blank_sentence, str(blank_total) if counts else "no labelled row has a blank cell")))
    return facts
