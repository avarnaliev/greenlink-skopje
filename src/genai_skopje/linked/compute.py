"""Computations on linked tables (F03, sections D and H): counts, distinct counts, shares, sums, flags and
thresholds, with filters on the counted table and on linked tables, by code or by label.

Every function takes a `TableSet` and small frozen descriptions of what to compute, and returns `list[Fact]`: one
fact per number, whose `name` says in plain English the table, the unit, the filters and the link way. A missing
table, column, way or label never raises: the fact says "cannot be determined" with the reason in its note. A
programmer's bad argument (an unknown operator) raises ValueError when the Filter is built.

The linked filter is a semi-join: the rows of the counted table are kept when their key (by the chosen way) appears
among the rows of the other table that pass all the filters on that table. Linking by the event key alone and by the
event key plus the unit number give different numbers; `compare_ways` returns both and the difference.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import chain

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.codebook import LABEL_SEPARATOR
from genai_skopje.linked.codes import canonical_code
from genai_skopje.linked.relations import Way, way_text
from genai_skopje.linked.table import Table, TableSet

OPERATORS = ("=", "!=", "in", "not_in", "<", "<=", ">", ">=", "between")
_ORDERING = ("<", "<=", ">", ">=", "between")
_NUMBER_WORD = {"<": "below", "<=": "at or below", ">": "above", ">=": "at or above"}


@dataclass(frozen=True)
class ComputeSettings:
    """`ref_limit`: a fact lists the rows it comes from only when there are at most this many; else the table."""
    ref_limit: int = 10


@dataclass(frozen=True)
class Filter:
    """A condition on one column of a table. `op` is one of OPERATORS; `values` holds one value (= != and the
    ordering operators), several (in, not_in) or two bounds, both included (between). `by="code"` compares the
    cell as a canonical code (ordering: as a number; cells that are not numbers never pass and are counted in the
    note); `by="label"` takes labels, found case-insensitively in the column's CodeMap, and is limited to = != in
    not_in. Several codes may share a label."""
    table: str
    column: str
    op: str
    values: tuple[object, ...] = ()
    by: str = "code"

    def __post_init__(self) -> None:
        if self.op not in OPERATORS:
            raise ValueError(f"unknown operator {self.op!r}")
        if self.by not in ("code", "label"):
            raise ValueError(f"unknown filter kind {self.by!r}")
        if self.by == "label" and self.op in _ORDERING:
            raise ValueError(f"operator {self.op!r} needs numbers, not labels")
        wanted = {"between": 2, "=": 1, "!=": 1, "<": 1, "<=": 1, ">": 1, ">=": 1}.get(self.op)
        if (wanted is not None and len(self.values) != wanted) or (wanted is None and not self.values):
            raise ValueError(f"wrong number of values for {self.op!r}: {len(self.values)}")
        if self.op in _ORDERING:
            for value in self.values:
                float(value)  # type: ignore[arg-type]  # ValueError for a bound that is not a number


@dataclass(frozen=True)
class Count:
    """What to count: rows of `table` (unit None) or the distinct values of the key columns `unit`; `filters` on
    this table or on linked tables; `way` the columns that link the tables (needed only for linked filters)."""
    table: str
    unit: tuple[str, ...] | None = None
    filters: tuple[Filter, ...] = ()
    way: Way | None = None


class _Cannot(Exception):
    """Internal: the question cannot be answered from these tables; the message says why."""


@dataclass
class _Selection:
    table: Table
    rows: list[int]
    notes: list[str]


def _describe(flt: Filter) -> str:
    values = [str(v) for v in flt.values]
    kind = "labels" if flt.by == "label" else "codes"
    if flt.op in _NUMBER_WORD:
        return f"'{flt.column}' {_NUMBER_WORD[flt.op]} {values[0]}"
    if flt.op == "between":
        return f"'{flt.column}' between {values[0]} and {values[1]}"
    word = {"=": "equal to", "!=": "not equal to", "in": "in", "not_in": "not in"}[flt.op]
    return f"'{flt.column}' {word} {kind} ({', '.join(values)})"


def _where(count: Count) -> str:
    """" where ..." with the filters (and the link way when a filter is on a linked table), or ""."""
    parts = []
    for table in dict.fromkeys(f.table for f in count.filters):
        mine = " and ".join(_describe(f) for f in count.filters if f.table == table)
        parts.append(mine if table == count.table else f"linked rows of table '{table}' with {mine}")
    if not parts:
        return ""
    text = " where " + " and ".join(parts)
    if count.way and any(f.table != count.table for f in count.filters):
        text += f", linked by {way_text(count.way)}"
    return text


def _code_text(ts: TableSet, table: str, column: str, code: str) -> str:
    """"Label (code 1)" when the codebook has a label for the code, else the code itself."""
    label = (ts.code_map(table.strip().lower(), column) or {}).get(canonical_code(code))
    return f"{label} (code {canonical_code(code)})" if label else str(code)


def _cond_text(ts: TableSet, flt: Filter) -> str:
    """One filter as words for a sentence, with the label next to each code: "grp = Left (code 1)"."""
    values = [str(v) for v in flt.values]
    if flt.op in _NUMBER_WORD:
        return f"{flt.column} {_NUMBER_WORD[flt.op]} {values[0]}"
    if flt.op == "between":
        return f"{flt.column} between {values[0]} and {values[1]}"
    shown = []
    for value in flt.values:
        if flt.by == "label":
            codemap = ts.code_map(flt.table.strip().lower(), flt.column) or {}
            codes = sorted(c for c, label in codemap.items()
                           if str(value).strip().lower() in (p.strip().lower() for p in label.split(LABEL_SEPARATOR)))
            shown.append(f"{value} (code {', '.join(codes)})" if codes else str(value))
        else:
            shown.append(_code_text(ts, flt.table, flt.column, str(value)))
    if flt.op in ("=", "!="):
        return f"{flt.column} {flt.op} {shown[0]}"
    return f"{flt.column} {'in' if flt.op == 'in' else 'not in'} ({', '.join(shown)})"


def _phrase(ts: TableSet, count: Count, with_way: bool = True) -> str:
    """"rows of table 'unit' whose linked rows of table 'member' (linked by ev_key) have grp = Left (code 1)": the
    counted rows in words, for a sentence."""
    unit = "rows" if not count.unit else f"distinct ({', '.join(count.unit)}) among the rows"
    parts = []
    for table in dict.fromkeys(f.table for f in count.filters):
        mine = " and ".join(_cond_text(ts, f) for f in count.filters if f.table == table)
        if table == count.table:
            parts.append(f"with {mine}")
        else:
            way = f" (linked by {way_text(count.way)})" if with_way and count.way else ""
            parts.append(f"whose linked rows of table '{table}'{way} have {mine}")
    return f"{unit} of table '{count.table}'" + (" " + " and ".join(parts) if parts else "")


def _subject(count: Count) -> str:
    unit = "rows" if not count.unit else f"distinct ({', '.join(count.unit)})"
    return f"{unit} of table '{count.table}'" + _where(count)


def _cannot(topic: str, name: str, reason: str) -> Fact:
    return Fact(topic, f"{name}: cannot be determined", None, "", (), reason,
                f"{name[:1].upper()}{name[1:]} cannot be determined: {reason}.")


def _intersect(first: list[int] | None, second: list[int]) -> list[int]:
    if first is None:
        return second
    keep = set(second)
    return [i for i in first if i in keep]


def _passing(ts: TableSet, table: Table, flt: Filter, notes: list[str]) -> list[int]:
    """The rows of `table` that pass one filter (ascending); raises _Cannot when the filter cannot be applied."""
    if table.column(flt.column) is None:
        raise _Cannot(f"table '{table.name}' has no column '{flt.column}'")
    if flt.op in _ORDERING:
        numbers = table.numbers(flt.column)
        assert numbers is not None
        low = float(flt.values[0])  # type: ignore[arg-type]
        high = float(flt.values[-1])  # type: ignore[arg-type]
        skipped = sum(1 for n in numbers if n is None)
        if skipped:
            notes.append(f"{skipped} cells of '{table.name}.{flt.column}' skipped: empty or not a number")
        absent = ts.missing_codes(table.name, flt.column)  # a "no data" code is never a value of a range
        codes = table.canon(flt.column) if absent else None
        test = {"<": lambda n: n < low, "<=": lambda n: n <= low, ">": lambda n: n > low,
                ">=": lambda n: n >= low, "between": lambda n: low <= n <= high}[flt.op]
        return [i for i, n in enumerate(numbers)
                if n is not None and test(n) and (codes is None or codes[i] not in absent)]
    codes = table.canon(flt.column)
    assert codes is not None
    if flt.by == "label":
        wanted = _codes_of_labels(ts, table, flt, notes)
    else:
        wanted = {canonical_code(v) for v in flt.values}
    if flt.op in ("=", "in"):
        return [i for i, c in enumerate(codes) if c in wanted]
    return [i for i, c in enumerate(codes) if c not in wanted]


def _codes_of_labels(ts: TableSet, table: Table, flt: Filter, notes: list[str]) -> set[str]:
    codemap = ts.code_map(table.name, flt.column)
    if not codemap:
        raise _Cannot(f"no codebook labels for '{table.name}.{flt.column}'")
    by_label: dict[str, set[str]] = {}
    for code, label in codemap.items():
        # a code with two labels (two codebook versions) is "a | b": it answers to each of them
        for part in label.split(LABEL_SEPARATOR):
            by_label.setdefault(part.strip().lower(), set()).add(code)
    found: set[str] = set()
    unknown = []
    for label in flt.values:
        codes = by_label.get(str(label).strip().lower())
        if codes:
            found |= codes
        else:
            unknown.append(str(label))
    if unknown and not found:
        raise _Cannot(f"label {', '.join(repr(u) for u in unknown)} is not in the codebook of "
                      f"'{table.name}.{flt.column}'")
    if unknown:
        notes.append(f"label {', '.join(repr(u) for u in unknown)} is not in the codebook and was left out")
    return found


def _select(ts: TableSet, count: Count) -> _Selection:
    table = ts.table(count.table)
    if table is None:
        raise _Cannot(f"no table '{count.table}'")
    notes: list[str] = []
    rows: list[int] | None = None
    linked: dict[str, list[Filter]] = {}
    for flt in count.filters:
        if flt.table.strip().lower() == table.name:
            rows = _intersect(rows, _passing(ts, table, flt, notes))
        else:
            linked.setdefault(flt.table.strip().lower(), []).append(flt)
    for other_name, filters in linked.items():
        other = ts.table(other_name)
        if other is None:
            raise _Cannot(f"no table '{other_name}'")
        if not count.way:
            raise _Cannot(f"the filter on table '{other_name}' needs a link way and none was given")
        own_keys, other_keys = table.keys(count.way), other.keys(count.way)
        if own_keys is None or other_keys is None:
            raise _Cannot(f"link way {way_text(count.way)} is not a column of both '{table.name}' and '{other_name}'")
        passed: list[int] | None = None
        for flt in filters:
            passed = _intersect(passed, _passing(ts, other, flt, notes))
        wanted = {other_keys[i] for i in (passed or [])} - {None}
        if rows is None:
            index = table.index(count.way)
            assert index is not None
            rows = sorted(chain.from_iterable(index[k] for k in wanted if k in index))
        else:
            rows = [i for i in rows if own_keys[i] in wanted]
    return _Selection(table, list(range(table.n_rows)) if rows is None else rows, notes)


def _measure(table: Table, rows: Sequence[int], unit: tuple[str, ...] | None, notes: list[str]) -> int:
    """Rows, or distinct keys of `unit` among the rows (rows with an empty key part are skipped and noted)."""
    if not unit:
        return len(rows)
    keys = table.keys(unit)
    if keys is None:
        raise _Cannot(f"table '{table.name}' has no column of the unit ({', '.join(unit)})")
    found = {keys[i] for i in rows}
    empty = None in found
    if empty:
        notes.append(f"{sum(1 for i in rows if keys[i] is None)} rows with an empty key skipped")
    return len(found) - (1 if empty else 0)


def _refs(table: Table, rows: Sequence[int], settings: ComputeSettings) -> tuple[RowRef, ...]:
    if len(rows) <= settings.ref_limit:
        return tuple(RowRef(table.name, i + 1) for i in rows)
    return (RowRef(table.name),)


def _join(notes: Sequence[str]) -> str:
    return "; ".join(dict.fromkeys(n for n in notes if n))


def count_facts(ts: TableSet, count: Count, settings: ComputeSettings = ComputeSettings()) -> list[Fact]:
    """The number of rows (or distinct unit keys) of `count.table` that pass all filters.

    Returns one fact (topic "count", unit "count") whose value is the number and whose name says the table, unit,
    filters and link way; refs are the rows when there are at most `settings.ref_limit`, else the table. When the
    table, a column, the way or a label is missing the fact says "cannot be determined" with the reason."""
    name = "number of " + _subject(count)
    try:
        selection = _select(ts, count)
        value = _measure(selection.table, selection.rows, count.unit, selection.notes)
    except _Cannot as reason:
        return [_cannot("count", name, str(reason))]
    extra = f" ({_join(selection.notes)})" if selection.notes else ""
    return [Fact("count", name, value, "count", _refs(selection.table, selection.rows, settings),
                 _join(selection.notes), f"{value} {_phrase(ts, count)}{extra}.")]


def compare_ways(ts: TableSet, count: Count, ways: Sequence[Way],
                 settings: ComputeSettings = ComputeSettings()) -> list[Fact]:
    """The same count by each link way and the difference between the first way and every other, as ONE fact.

    The fact (topic "count") has the text value "<n1> by <way1>; <n2> by <way2>; difference <d>" (a difference for
    each later way; "<way>: cannot be determined" for a way that fails, with no difference for it) and a sentence
    that states every number and the difference. When no way can be determined the value is None."""
    name = "number of " + _phrase(ts, count, with_way=False) + " by each link way"
    results = [count_facts(ts, replace(count, way=tuple(way)), settings)[0] for way in ways]
    values = [f.value if isinstance(f.value, int) else None for f in results]
    shown = [way_text(tuple(w)) for w in ways]
    if all(v is None for v in values):
        reason = "; ".join(dict.fromkeys(f.note for f in results if f.note)) or "no link way was given"
        return [_cannot("count", name, reason)]
    value_parts, sentence_parts = [], []
    for way_name, value, fact in zip(shown, values, results):
        if value is None:
            value_parts.append(f"{way_name}: cannot be determined")
            sentence_parts.append(f"linked by {way_name} it cannot be determined ({fact.note})")
        else:
            value_parts.append(f"{value} by {way_name}")
            sentence_parts.append(f"{value} linked by {way_name}")
    for way_name, value in zip(shown[1:], values[1:]):
        if values[0] is not None and value is not None:
            value_parts.append(f"difference {values[0] - value}")
            sentence_parts.append(f"difference {values[0] - value} ({shown[0]} minus {way_name})")
    refs = tuple(dict.fromkeys(r for f in results for r in f.refs))
    notes = _join([f.note for f in results if f.note])
    return [Fact("count", name, "; ".join(value_parts), "", refs, notes,
                 f"Number of {_phrase(ts, count, with_way=False)}, by link way: " + "; ".join(sentence_parts) + ".")]


def _pct(value: float) -> str:
    return f"{value!r}, i.e. {value * 100!r}%"


def share_facts(ts: TableSet, count: Count, column: str, base: Count | None = None,
                settings: ComputeSettings = ComputeSettings()) -> list[Fact]:
    """The share of the counted rows among a base, with two denominators, as ONE fact.

    Inputs: `count` the numerator (rows or distinct unit keys that pass its filters); `column` the coded column of
    `count.table` whose MissingCodes (from the TableSet) mark "no data"; `base` the denominator selection, by
    default every row of the same table with the same unit; it must be on the same table as `count`, else the fact
    says "cannot be determined", and the counted rows are those that also pass the base's filters. The fact (topic
    "share", unit share): the value is the share over the whole base (full precision, not rounded; None when the
    base is 0); its sentence states "x of y (share)" and, among the base rows whose `column` is not a missing code,
    "x2 of y2 (share2)"; the note gives the counts too. A zero denominator is said in the sentence."""
    base = base or Count(count.table, count.unit)
    name = _subject(count)
    try:
        numerator = _select(ts, count)
        denominator = _select(ts, base)
        table = numerator.table
        if denominator.table is not table:
            raise _Cannot(f"the base is on table '{denominator.table.name}' but the counted rows are on table "
                          f"'{table.name}': a share needs both on the same table")
        # the share is always among the base: the counted rows are those that pass the base's filters too
        numerator = replace(numerator, rows=_intersect(denominator.rows, numerator.rows))
        codes = table.canon(column)
        if codes is None:
            raise _Cannot(f"table '{table.name}' has no column '{column}'")
        missing = ts.missing_codes(table.name, column)
        notes = numerator.notes + denominator.notes
        num_all = _measure(table, numerator.rows, count.unit, notes)
        den_all = _measure(table, denominator.rows, base.unit, notes)
        num_known = _measure(table, [i for i in numerator.rows if codes[i] not in missing], count.unit, notes)
        den_known = _measure(table, [i for i in denominator.rows if codes[i] not in missing], base.unit, notes)
    except _Cannot as reason:
        return [_cannot("share", f"share of {name}", str(reason))]
    no_codes = "" if missing else f"no missing codes are known for '{table.name}.{column}'"
    code_map = ts.code_map(table.name, column) or {}
    missing_text = ", ".join(f"{code_map[c]} (code {c})" if c in code_map else c for c in sorted(missing))
    whole = (f"{num_all} of {den_all} ({_pct(num_all / den_all)})" if den_all
             else f"{num_all} of 0 (cannot be determined: the denominator is 0)")
    known = (f"{num_known} of {den_known} ({_pct(num_known / den_known)})" if den_known
             else f"{num_known} of 0 (cannot be determined: the denominator is 0)")
    scope = (f"among rows with a known '{column}' (not a missing code: {missing_text})" if missing
             else f"among rows with a known '{column}' (no missing codes are known, so every row counts)")
    note = _join([f"{num_all} of {den_all}; known: {num_known} of {den_known}", *notes, no_codes])
    sentence = (f"Share of {_phrase(ts, count)} among {_phrase(ts, base)}: {whole}; {scope}: {known}.")
    return [Fact("share", f"share of {name} among {_subject(base)}", num_all / den_all if den_all else None, "share",
                 _refs(table, numerator.rows, settings), note, sentence)]


def sum_facts(ts: TableSet, count: Count, column: str,
              settings: ComputeSettings = ComputeSettings()) -> list[Fact]:
    """The sum of a numeric column of `count.table` over the rows that pass the filters (`count.unit` is ignored).

    Returns one fact (topic "count", unit "sum", an exact float sum); cells that are empty or not a number are
    skipped and counted in the note; rows whose cell is a missing code of the column (from the TableSet) are not
    summed, their number is in the note; no rows selected give 0; rows selected but none holding a number give None (cannot be determined)."""
    name = f"sum of '{column}' over rows of table '{count.table}'" + _where(count)
    try:
        selection = _select(ts, count)
        numbers = selection.table.numbers(column)
        if numbers is None:
            raise _Cannot(f"table '{selection.table.name}' has no column '{column}'")
    except _Cannot as reason:
        return [_cannot("count", name, str(reason))]
    missing = ts.missing_codes(selection.table.name, column)
    codes = selection.table.canon(column) if missing else None
    absent = [i for i in selection.rows if codes is not None and codes[i] in missing]
    used = [n for i in selection.rows if (n := numbers[i]) is not None and (codes is None or codes[i] not in missing)]
    skipped = len(selection.rows) - len(used) - len(absent)
    notes = selection.notes + ([f"{len(absent)} rows with a missing code of '{column}' left out of the sum"]
                               if absent else [])         + ([f"{skipped} cells skipped: empty or not a number"] if skipped else [])
    refs = _refs(selection.table, selection.rows, settings)
    if selection.rows and not used:
        reason = f"none of the {len(selection.rows)} selected rows holds a number in '{column}'"
        return [Fact("count", name, None, "sum", refs, _join([reason, *notes]),
                     f"The sum of '{column}' over {_phrase(ts, count)} cannot be determined: {reason}"
                     f"{f' ({_join(notes)})' if notes else ''}.")]
    total = math.fsum(used)
    shown = str(int(total)) if all(n.is_integer() for n in used) else repr(round(total, 12))
    detail = f" ({_join(notes)})" if notes else ""
    return [Fact("count", name, total, "sum", refs, _join(notes),
                 f"Sum of '{column}' over {_phrase(ts, count)}: {shown} ({len(used)} values added){detail}.")]


def flag_facts(ts: TableSet, table: str, column: str, key: tuple[str, ...]) -> list[Fact]:
    """For a 0/1 flag column of one table: the records with 1 and the distinct parent keys with 1.

    Inputs: the table, the flag column, and the parent key columns. Facts (topic "flag", unit count): the number
    of rows whose flag is 1 (compared as a canonical code, so "1", "01" and "1.0" are all 1), then the number of
    distinct keys among them. Each table is asked separately, as the same flag name may exist in several."""
    records = f"number of records of table '{table}' with '{column}' = 1"
    keys_name = f"number of distinct ({', '.join(key)}) of table '{table}' with '{column}' = 1"
    source = ts.table(table)
    codes = source.canon(column) if source else None
    if source is None or codes is None:
        return [_cannot("flag", records, f"no column '{column}' in table '{table}'")]
    rows = [i for i, c in enumerate(codes) if c == "1"]
    refs = (RowRef(source.name, field=column),)
    one = _code_text(ts, table, column, "1")
    facts = [Fact("flag", records, len(rows), "count", refs,
                  sentence=f"{len(rows)} rows of table '{table}' have {column} = {one}.")]
    notes: list[str] = []
    try:
        distinct = _measure(source, rows, key, notes)
        facts.append(Fact("flag", keys_name, distinct, "count", refs, _join(notes),
                          f"{distinct} distinct ({', '.join(key)}) of table '{table}' have {column} = {one}."))
    except _Cannot as reason:
        facts.append(_cannot("flag", keys_name, str(reason)))
    return facts


def threshold_facts(ts: TableSet, count: Count, column: str, threshold: float,
                    settings: ComputeSettings = ComputeSettings()) -> list[Fact]:
    """An age-like numeric column against a threshold, over the rows that pass the filters (topic "age").

    Facts (unit count; rows, or distinct `count.unit` keys): the number below the threshold (strict), the number at
    or below it, the number whose code is a missing code of the column (from the TableSet), and the number with
    the value zero. Zero is a valid value, never missing: it is counted below the threshold when it is, and the
    missing codes are left out of the two threshold counts and the zero count (a missing code may be a number such
    as -1 or 999). Cells that are empty or not a number are skipped and counted in the note."""
    what = ("distinct (" + ", ".join(count.unit) + ") of " if count.unit else "") + \
        f"rows of table '{count.table}'" + _where(count)
    try:
        selection = _select(ts, count)
        numbers = selection.table.numbers(column)
        codes = selection.table.canon(column)
        if numbers is None or codes is None:
            raise _Cannot(f"table '{selection.table.name}' has no column '{column}'")
    except _Cannot as reason:
        return [_cannot("age", f"number of {what} with '{column}' against {threshold:g}", str(reason))]
    missing = ts.missing_codes(selection.table.name, column)
    valid = [i for i in selection.rows if codes[i] not in missing]
    notes = list(selection.notes)
    skipped = sum(1 for i in valid if numbers[i] is None)
    if skipped:
        notes.append(f"{skipped} cells of '{column}' skipped: empty or not a number")
    missing_text = ", ".join(_code_text(ts, selection.table.name, column, c) for c in sorted(missing))
    groups = [
        (f"with '{column}' below {threshold:g}", [i for i in valid if (n := numbers[i]) is not None and n < threshold]),
        (f"with '{column}' at or below {threshold:g}",
         [i for i in valid if (n := numbers[i]) is not None and n <= threshold]),
        (f"with '{column}' a missing code", [i for i in selection.rows if codes[i] in missing]),
        (f"with '{column}' equal to zero (a valid value)", [i for i in valid if numbers[i] == 0]),
    ]
    facts = []
    for label, rows in groups:
        local: list[str] = []
        value = _measure(selection.table, rows, count.unit, local)
        shown = label + (f" ({missing_text})" if "missing code" in label and missing_text else "")
        detail = f" ({_join(notes + local)})" if notes + local else ""
        facts.append(Fact("age", f"number of {what} {label}", value, "count",
                          _refs(selection.table, rows, settings), _join(notes + local),
                          f"{value} {_phrase(ts, count)} {shown}{detail}."))
    return facts
