"""Typed functions of the linked-tables family (F03, part 10, 1.12.2026, experiment): one function per TYPE of
computation, with explicit parameters (`PartParams`) that the program built from the part, the schema and the codebook.

Every function is pure and returns `list[Fact]`, the facts the type promises FIRST, in our own words with the label next
to each code (the sentences come from `compute.py`), refs to the rows or the table and to the codebook rows of the
conditions. A condition on another table than the counted one is linked by the SHORT way (the shortest way of the
relation); only `two_ways` uses both ways, and the part note "long" asks for the longest way instead. A table, column,
way or label that is missing never raises: the fact says "cannot be determined" with the reason. A programmer's bad
argument (a condition with an unknown operator or no values) raises ValueError.

Nothing here knows a name, code or word of a data set: tables, columns and codes come in the parameters.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import replace
from datetime import time

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.changes import guess_change_columns
from genai_skopje.linked.codebook import LABEL_SEPARATOR, Codebook
from genai_skopje.linked.codes import canonical_code
from genai_skopje.linked.compute import (Count, Filter, _cannot, _Cannot, _cond_text, _pct, _select, compare_ways,
                                         count_facts, share_facts, sum_facts)
from genai_skopje.linked.dates import (DateConvention, DateSettings, Window, count_on_date, window_count_facts)
from genai_skopje.linked.lookup import _cell_text, _ways_of, lookup_facts
from genai_skopje.linked.menu import (MenuSettings, _date_columns, absent_facts, changes_part_facts, dated_facts,
                                      weekday_facts, whole_table_facts)
from genai_skopje.linked.params import Cond, PartParams
from genai_skopje.linked.relations import Relation, RelationSettings, Way, way_text
from genai_skopje.linked.table import Table, TableSet

MAX_KEYS = 4  # the most key values of one fact (the value guard of `families.by_part`)
_PERCENT = re.compile(r"\((\d[\d.]*), i\.e\. (\d[\d.]*%)\)")
_OF = re.compile(r"^(\d+) of (\d+)")
_WAYS = re.compile(r"(\d+) by |difference (-?\d+)")
_CHANGE = re.compile(r"^.*?: (.*?) -> (.*?)(?: on (.*))?$")
_KNOWN = re.compile(r"^(\d+) of (\d+); known: (\d+) of (\d+)")
_ABSENT = re.compile(r"\b[Nn]o (?:time zone|column|entry|label)\b")
SET_OPS = ("in", "not_in")
RANGE_OPS = ("range", "between")
_FLIP = {"in": "not_in", "not_in": "in"}
_STOP = frozenset({"of", "the", "and", "or", "in", "to", "a", "an", "for", "by"})  # words that name no column
LINKED_ROWS = 3  # the most linked rows of one table in the compact lookup fact
MAX_ITEMS = 8  # the most numbers of the composite first fact
MAIN = "main numbers of the part"
FOLDED = ("count", "sum", "time", "code_meaning", "changes")  # types with a first fact


def _num(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def _filters(ts: TableSet, cond: Cond, negate: bool = False) -> tuple[Filter, ...] | None:
    """The filters of one condition (a range is up to two filters plus "no data" codes left out); None when the
    negation of a range is asked (it is not one filter set)."""
    if cond.op in SET_OPS:
        if not cond.values:
            raise ValueError(f"condition on '{cond.column}' has no values")
        return (Filter(cond.table, cond.column, _FLIP[cond.op] if negate else cond.op, tuple(cond.values)),)
    if cond.op not in RANGE_OPS:
        raise ValueError(f"unknown condition operator {cond.op!r}")
    if negate:
        return None
    found: list[Filter] = []
    if cond.low is not None:
        found.append(Filter(cond.table, cond.column, ">=" if cond.low_inclusive else ">", (_num(cond.low),)))
    if cond.high is not None:
        found.append(Filter(cond.table, cond.column, "<=" if cond.high_inclusive else "<", (_num(cond.high),)))
    missing = ts.missing_codes(cond.table, cond.column)
    if missing:  # a "no data" code is not a value of the range, whatever its number is
        found.append(Filter(cond.table, cond.column, "not_in", tuple(sorted(missing))))
    return tuple(found)


def _filters_of(ts: TableSet, conds: Sequence[Cond]) -> tuple[Filter, ...]:
    return tuple(f for cond in conds for f in _filters(ts, cond) or ())


def _ways(relations: Sequence[Relation], first: str, second: str) -> list[Way]:
    """The ways between two tables, shortest first ([] when none or the same table)."""
    low, high = sorted((first.strip().lower(), second.strip().lower()))
    for relation in relations:
        if (relation.a, relation.b) == (low, high):
            return list(relation.ways)
    return []


def _unit(p: PartParams) -> str:
    return (p.unit or p.top).strip().lower()


def _foreign(unit: str, conds: Sequence[Cond]) -> list[str]:
    return list(dict.fromkeys(c.table.strip().lower() for c in conds if c.table.strip().lower() != unit))


def _way_for(p: PartParams, relations: Sequence[Relation], unit: str, conds: Sequence[Cond]) -> Way | None:
    """The way that links the counted table to the first other table of the conditions: the shortest one, the longest
    when the part says "long"; None when no other table is used or no way exists."""
    for other in _foreign(unit, conds):
        ways = _ways(relations, unit, other)
        if ways:
            return ways[-1] if "long" in p.notes else ways[0]
        return None
    return None


def _top_key(ts: TableSet, relations: Sequence[Relation], p: PartParams, table: str) -> Way | None:
    """The key of the top table (the shortest way of a relation that has it) when `table` has its columns too."""
    top = (p.top or table).strip().lower()
    ways = sorted({w for r in relations if top in (r.a, r.b) for w in r.ways}, key=lambda w: (len(w), w))
    found = ts.table(table)
    return next((w for w in ways if found is not None and found.has_columns(w)), None)


def _count(ts: TableSet, p: PartParams, relations: Sequence[Relation], conds: Sequence[Cond],
           distinct: Way | None = None) -> Count:
    unit = _unit(p)
    return Count(unit, distinct, _filters_of(ts, conds), _way_for(p, relations, unit, conds))


def _flat(conds: Sequence[Cond | None]) -> list[Cond]:
    return [c for c in conds if c is not None]


def _ranges(conds: Sequence[Cond]) -> list[Cond]:
    return [c for c in conds if c.op in RANGE_OPS]


def _other_units(p: PartParams) -> list[str]:
    """The tables a part counts besides the first one (notes "unit:<table>"), without repeats."""
    first = _unit(p)
    found = (n[len("unit:"):].strip().lower() for n in p.notes if n.startswith("unit:"))
    return [u for u in dict.fromkeys(found) if u and u != first]


def _long_group(ts: TableSet, p: PartParams, relations: Sequence[Relation]) -> list[Fact]:
    """With the note "long": the rows of the counted table linked to the conditions on other tables, each other table
    by its longest way (the only way when it has one; a table with no longer way keeps the short one), and passing the
    conditions of the counted table that are no label; their number; then, for each label of the counted table, the
    rows that hold it and its share among those rows, with both denominators."""
    unit = _unit(p)
    every = [*p.area, *p.conds]
    foreign = [c for c in every if c.table.strip().lower() != unit]
    labels = [c for c in every if c.table.strip().lower() == unit and c.op in SET_OPS]
    own = [c for c in every if c.table.strip().lower() == unit and c not in labels]
    if "long" not in p.notes or not foreign:
        return []
    chosen: Way | None = None
    try:
        rows: set[int] | None = None
        for table in dict.fromkeys(c.table.strip().lower() for c in foreign):
            ways = _ways(relations, unit, table)
            if not ways:
                raise _Cannot(f"no link way between '{unit}' and '{table}'")
            way = ways[-1] if len(ways[-1]) > len(ways[0]) else ways[0]
            chosen = chosen if chosen is not None and len(chosen) >= len(way) else way
            mine = set(_select(ts, Count(unit, None, _filters_of(ts, [c for c in foreign
                                                                      if c.table.strip().lower() == table]), way)).rows)
            rows = mine if rows is None else rows & mine
        population = sorted((rows or set()) & _rows_of(ts, unit, own) if own else rows or set())
        per_label = [[i for i in population if i in _rows_of(ts, unit, [label])] for label in labels]
    except _Cannot as reason:
        return [_cannot("count", f"rows of table '{unit}' linked to the conditions by the longest way", str(reason))]
    texts = " and ".join(_cond_text(ts, f) for f in _filters_of(ts, [*foreign, *own]))
    where = f"linked to the rows with {texts}"
    facts = [Fact("count", f"number of rows of table '{unit}' {where}, each table by its longest way", len(population),
                  "count", (RowRef(unit),), "", f"{len(population)} rows of table '{unit}' are {where} (each other table "
                                                f"linked by its longest way, the last one by {way_text(chosen or ())}).")]
    for label, mine in zip(labels, per_label):
        text = _cond_text(ts, Filter(unit, label.column, "in", tuple(label.values)))
        facts.append(Fact("count", f"number of rows of table '{unit}' with {text} {where}", len(mine), "count",
                          (RowRef(unit),), "", f"{len(mine)} of the {len(population)} rows of table '{unit}' {where} "
                                                f"have {text}."))
        facts.append(_share_of(ts, unit, label, mine, population, where, chosen or ()))
    return facts


def _range_facts(ts: TableSet, p: PartParams, relations: Sequence[Relation], in_groups: bool = True) -> list[Fact]:
    """For each range column: the rows with a "no data" code of it and the rows with the value zero (zero is valid),
    among the rows that pass the other conditions."""
    base = [*p.area, *p.conds]
    facts: list[Fact] = []
    for rng in _ranges([*base, *(c for g in p.groups for c in g if in_groups)]):
        rest = [c for c in base if c is not rng]
        missing = ts.missing_codes(rng.table, rng.column)
        if missing:
            nodata = Cond(rng.table, rng.column, "in", tuple(sorted(missing)))
            facts += count_facts(ts, _count(ts, p, relations, [*rest, nodata]))
        else:
            facts.append(Fact("count", f"number of rows of table '{_unit(p)}' with '{rng.column}' a missing code", 0,
                              "count", (), f"no missing codes are known for '{rng.table}.{rng.column}'",
                              f"0 rows have a missing code in '{rng.column}': no missing codes are known for it."))
        facts += count_facts(ts, _count(ts, p, relations, [*rest, Cond(rng.table, rng.column, "in", ("0",))]))
    return facts


def count_facts_t(ts: TableSet, p: PartParams, relations: Sequence[Relation]) -> list[Fact]:
    """Rows of the counted table with the area and the conditions; the same for each group; the distinct top keys
    among those rows; the same rows and keys for every other counted table of the part; for each range column the rows
    with a "no data" code and the rows with the value zero (zero is valid), among the rows that pass the other
    conditions; by the longest way, the share of a label of the counted table among the group."""
    base = [*p.area, *p.conds]
    facts = count_facts(ts, _count(ts, p, relations, base))
    for group in p.groups:
        facts += count_facts(ts, _count(ts, p, relations, [*base, *group]))
    key = _top_key(ts, relations, p, _unit(p))
    if key is not None:
        facts += count_facts(ts, _count(ts, p, relations, base, key))
    for other in _other_units(p):
        mine = replace(p, unit=other)
        facts += count_facts(ts, _count(ts, mine, relations, base))
        other_key = _top_key(ts, relations, mine, other)
        if other_key is not None:
            facts += count_facts(ts, _count(ts, mine, relations, base, other_key))
    facts += _range_facts(ts, p, relations)
    return facts + _long_group(ts, p, relations)


def _share_column(p: PartParams) -> str:
    unit = _unit(p)
    every = [*p.conds, *(c for g in p.groups for c in g)]
    return next((c.column for c in every if c.table.strip().lower() == unit), every[0].column if every else "")


def share_facts_t(ts: TableSet, p: PartParams, relations: Sequence[Relation],
                  convention: DateConvention | None = None) -> list[Fact]:
    """The share of the rows that pass the conditions among the rows of the group (the area and the group's own
    conditions; the whole area when there is no group), per group: with the whole denominator and among the rows with
    a known value of the share's field; then, for each range column, the rows with a "no data" code and the rows with
    zero. With windows or weekdays the group is the rows linked to the records in them (see `window_facts_t`), one set
    of facts per group."""
    if p.windows or p.weekdays:
        return [f for group in p.groups or ((),)
                for f in window_facts_t(ts, replace(p, groups=(), conds=(*p.conds, *group)), relations, convention)]
    column = _share_column(p)
    facts: list[Fact] = []
    for group in p.groups or ((),):
        population = [*p.area, *group]
        facts += share_facts(ts, _count(ts, p, relations, [*population, *p.conds]), column,
                             _count(ts, p, relations, population))
    return facts + _range_facts(ts, p, relations, in_groups=False)


def _two_ways_parts(ts: TableSet, p: PartParams, relations: Sequence[Relation]) -> tuple[list[Fact], list[Fact]]:
    """(the facts that hold the numbers of the first fact, every fact) of `two_ways_facts_t`: with the note "long" the
    first fact holds the two counts and the label of the long group, else every fact."""
    unit = _unit(p)
    every = [*p.area, *p.conds]
    labels = [c for c in every if c.table.strip().lower() == unit]
    linked = [c for c in every if c.table.strip().lower() != unit]
    other = (_foreign(unit, linked) or [(p.top or "").strip().lower()])[0]
    ways = _ways(relations, unit, other)
    wanted = [ways[0], ways[-1]] if len(ways) > 1 else ways
    long_facts = _long_group(ts, p, relations)
    main = _short_and_long(ts, p, relations, long_facts)  # the main fact first: the two counts and their difference
    groups = p.groups or ((),)
    counts: list[Fact] = []
    for group in groups:
        counts += compare_ways(ts, Count(unit, None, _filters_of(ts, [*linked, *group])), wanted)
    rest: list[Fact] = []
    for group in groups:
        mine = [*linked, *group]
        for way in wanted:
            for label in labels:
                rest += share_facts(ts, Count(unit, None, _filters_of(ts, [*mine, label]), way), label.column,
                                    Count(unit, None, _filters_of(ts, mine), way))
    tail = _range_facts(ts, p, relations, in_groups=False)
    if main:
        return [*main, *long_facts[1:]], [*main, *long_facts, *counts, *rest, *tail]
    everything = [*counts, *rest, *long_facts, *tail]
    return everything, everything


def two_ways_facts_t(ts: TableSet, p: PartParams, relations: Sequence[Relation]) -> list[Fact]:
    """Per group (one set without groups): the rows linked to the other table by the short way, by the long way and
    the difference; then, per way, the share of each label of the counted table itself (a condition on it) among
    those rows."""
    return _two_ways_parts(ts, p, relations)[1]


def _short_and_long(ts: TableSet, p: PartParams, relations: Sequence[Relation], long_facts: Sequence[Fact]) -> list[Fact]:
    """With the note "long": ONE fact with the rows linked by the short way, those linked by the longest way and their
    difference, for the conditions of the part; [] otherwise or when either count cannot be determined."""
    if not long_facts or not isinstance(long_facts[0].value, int):
        return []
    unit = _unit(p)
    kept = [c for c in (*p.area, *p.conds) if c.table.strip().lower() != unit or c.op not in SET_OPS]  # no label
    short = count_facts(ts, _count(ts, replace(p, notes=tuple(n for n in p.notes if n != "long")), relations, kept))
    if not short or not isinstance(short[0].value, int):
        return []
    near, far = short[0].value, long_facts[0].value
    return [Fact("count", f"number of rows of table '{unit}' by the short way and by the longest way",
                 f"{near} by the short way; {far} by the longest way; difference {near - far}", "", short[0].refs,
                 "", f"Rows of table '{unit}' linked to the conditions: {near} by the short way, {far} by the longest "
                    f"way; difference {near - far} (short way minus longest way).")]


def _numbers(first: Fact, second: Fact) -> tuple[float, float] | None:
    values = (first.value, second.value)
    return (values[0], values[1]) if all(isinstance(v, (int, float)) for v in values) else None  # type: ignore[return-value]


def _labels_of(ts: TableSet, cond: Cond) -> set[str]:
    """The codebook labels of the codes of a condition, in lower case (empty when the column has no labels)."""
    codemap = ts.code_map(cond.table, cond.column) or {}
    return {part.strip().lower() for v in cond.values for part in codemap.get(canonical_code(v), "").split(LABEL_SEPARATOR)
            if part.strip()}


def _same_label(ts: TableSet, first: Cond, second: Cond) -> bool:
    """True when two conditions name one label: a code in common in one column, or a codebook label in common."""
    if (first.table.strip().lower(), first.column.strip().lower()) == (second.table.strip().lower(),
                                                                       second.column.strip().lower()):
        return bool({canonical_code(v) for v in first.values} & {canonical_code(v) for v in second.values})
    return bool(_labels_of(ts, first) & _labels_of(ts, second))


def _excluded_of(ts: TableSet, p: PartParams) -> list[Cond]:
    """The excluded conditions read as their label (the rows that HOLD it, whatever operator the condition was written
    with; a range stays as it is), without a label that the same part estimates: a label is estimated or excluded."""
    found = [replace(c, op="in") if c.op in SET_OPS else c for c in p.excluded]
    return [c for c in found if p.estimated is None or c.op not in SET_OPS or not _same_label(ts, c, p.estimated)]


def _column_words(name: str) -> list[str]:
    """The words of a column name (split at "_"), without the little words, a trailing "s" cut."""
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in name.lower().split("_") if w and w not in _STOP]


def _estimated_on(ts: TableSet, estimated: Cond, table: str, hint: str) -> Cond:
    """The estimated label as a condition on `table` (the counted one): the column of that table that holds the same
    label, the one whose name shares most words with `hint` (the summed column), the shorter name first; the condition
    itself when it is on that table already or no column of it holds the label."""
    labels, source = _labels_of(ts, estimated), ts.table(table)
    if estimated.table.strip().lower() == table or source is None or not labels:
        return estimated
    wanted, best = set(_column_words(hint)), None
    for name in source.columns:
        codes = tuple(c for c, text in (ts.code_map(table, name) or {}).items()
                      if labels & {part.strip().lower() for part in text.split(LABEL_SEPARATOR)})
        words = _column_words(name)
        score = (len(wanted & set(words)), -len(words))
        if codes and score[0] and (best is None or score > best[0]):
            best = (score, name, codes)
    return replace(estimated, table=table, column=best[1], values=best[2]) if best else estimated


def _sum_without_linked(ts: TableSet, table: str, column: str, kept: tuple[Filter, ...], way: Way | None,
                        linked: Sequence[Cond]) -> list[Fact]:
    """The sum over the rows of `table` that pass `kept` and have NO linked row that holds an excluded label: the sum of
    the kept rows minus the sum of those of them that have such a linked row."""
    whole = sum_facts(ts, Count(table, None, kept, way), column)
    if not linked:
        return whole
    held = sum_facts(ts, Count(table, None, kept + _filters_of(ts, linked), way), column)
    pair = _numbers(whole[0], held[0])
    if pair is None:
        reason = whole[0].note or held[0].note or "a sum cannot be determined"
        return [_cannot("count", f"sum of '{column}' without the rows linked to the excluded rows", reason)]
    value = math.fsum([pair[0], -pair[1]])
    return [Fact("count", f"sum of '{column}' over rows of table '{table}' without the rows linked to the excluded rows",
                 value, "sum", whole[0].refs, "",
                 f"The sum of '{column}' is {_num(pair[0])}; {_num(pair[1])} of it sits in rows linked to the excluded "
                 f"rows; without them the sum is {_num(value)}.")]


def sum_facts_t(ts: TableSet, p: PartParams, relations: Sequence[Relation]) -> list[Fact]:
    """The sum of the column over the area and the conditions without the excluded rows (the rows of the table that
    hold an excluded label, or that have a linked row that holds it); the rows of the estimated label; the signed
    difference (sum minus those rows); per excluded label the rows it holds and the sum plus those rows (those first
    when a note says "plus")."""
    if p.sum_column is None:
        return [_cannot("count", "sum of the asked column", "the part names no column to sum")]
    table, column = p.sum_column[0].strip().lower(), p.sum_column[1]
    base = [*p.area, *p.conds]
    excluded = _excluded_of(ts, p)
    way = _way_for(p, relations, table, [*base, *excluded])  # the excluded rows may sit on the only other table
    kept = _filters_of(ts, base)
    own = [c for c in excluded if c.table.strip().lower() == table]
    linked = [c for c in excluded if c not in own]
    negated = [_filters(ts, c, negate=True) for c in own]
    if any(n is None for n in negated):
        return [_cannot("count", f"sum of '{column}' without the excluded rows", "an excluded range cannot be negated")]
    total = _sum_without_linked(ts, table, column, kept + tuple(f for n in negated for f in n or ()), way, linked)
    facts = list(total[:1])  # the sum first, then the recorded count of the estimated label, then the difference
    later = list(total[1:])
    if p.estimated is not None:
        counted = _unit(p)  # the estimated label is counted on the counted table, inside the area
        estimated = _estimated_on(ts, p.estimated, counted, column)
        recorded = count_facts(ts, Count(counted, None, _filters_of(ts, [*base, estimated]),
                                         _way_for(p, relations, counted, [*base, estimated])))
        facts += recorded[:1]
        pair = _numbers(total[0], recorded[0])
        if pair is not None:
            facts.append(Fact("count", f"sum of '{column}' minus the rows of the estimated label", pair[0] - pair[1],
                              "count", (), "", f"The sum of '{column}' is {_num(pair[0])} and the rows of the estimated "
                                               f"label are {_num(pair[1])}: the sum minus those rows is "
                                               f"{_num(pair[0] - pair[1])}."))
        facts += recorded[1:]
    facts += later
    plus: list[Fact] = []
    for cond in excluded:
        held = count_facts(ts, Count(table, None, kept + _filters_of(ts, [cond]),
                                     _way_for(p, relations, table, [*base, cond])))
        facts += held
        pair = _numbers(total[0], held[0])
        if pair is not None:
            plus.append(Fact("count", f"sum of '{column}' plus the excluded rows", pair[0] + pair[1], "count", (), "",
                             f"The sum of '{column}' is {_num(pair[0])} and the excluded rows are {_num(pair[1])}: "
                             f"the sum plus those rows is {_num(pair[0] + pair[1])}."))
    return [*plus, *facts] if "plus" in p.notes else [*facts, *plus]


def _date_table(ts: TableSet, p: PartParams, relations: Sequence[Relation]):
    """(table name, the columns of the selected rows, their row numbers in the table, date column, time column) for the
    top table (else the counted one, else any) that has a date column, the rows cut by the area and the conditions;
    or a "cannot be determined" fact."""
    menu = MenuSettings()
    for name in dict.fromkeys([*(n for n in (p.top, _unit(p)) if n), *ts.tables]):
        table = ts.table(name)
        found = _date_columns(table, menu) if table is not None else []
        if not found:
            continue
        # the conditions on the counted table cut ITS rows (see `_group_facts`), not the records that hold the date
        base = [c for c in (*p.area, *p.conds) if table.name == _unit(p) or c.table.strip().lower() != _unit(p)]
        try:
            rows = _select(ts, _count(ts, replace(p, unit=table.name), relations, base)).rows
        except _Cannot as reason:
            return _cannot("date", f"records of table {table.name} with the conditions", str(reason))
        columns = {c: [values[i] for i in rows] for c, values in table.columns.items()}
        return table.name, columns, rows, found[0][0], found[0][1]
    return _cannot("date", "records with a date", "no table has a date column")


def _distinct_keys(ts: TableSet, p: PartParams, relations: Sequence[Relation], table: str, fact: Fact,
                   rows: Sequence[int], what: str) -> list[Fact]:
    """The fact whose refs are the hit rows of the cut table, with refs turned into the table and the distinct top keys
    among the hit rows as a second fact."""
    hits = [rows[r.row - 1] for r in fact.refs if r.row is not None]
    whole = replace(fact, refs=(RowRef(table),))
    key = _top_key(ts, relations, p, table)
    source = ts.table(table)
    keys = source.keys(key) if source is not None and key is not None else None
    if keys is None or key is None:
        return [whole]
    distinct = len({keys[i] for i in hits} - {None})
    return [whole, Fact("date", f"distinct ({', '.join(key)}) among the {what}", distinct, "count", (RowRef(table),),
                        fact.note, f"{distinct} distinct ({', '.join(key)}) among the {len(hits)} records of table "
                                   f"{table} counted above.")]


def _rows_of(ts: TableSet, unit: str, conds: Sequence[Cond]) -> set[int]:
    return set(_select(ts, Count(unit, None, _filters_of(ts, conds))).rows)


def _share_of(ts: TableSet, table: str, label: Cond, hits: Sequence[int], population: Sequence[int], where: str,
              way: Way) -> Fact:
    """The share of the rows that hold the label among the population (rows of the counted table), with both
    denominators: all of them, and those with a known value of the label's column."""
    source = ts.table(table)
    codes = source.canon(label.column) if source is not None else None
    if codes is None:
        return _cannot("share", f"share of rows of table '{table}' with {label.column}", "the column is missing")
    missing = ts.missing_codes(table, label.column)
    known = [i for i in population if codes[i] not in missing]
    num_known = len(set(hits) & set(known))
    text = _cond_text(ts, Filter(table, label.column, "in", tuple(label.values)))
    whole = (f"{len(hits)} of {len(population)} ({_pct(len(hits) / len(population))})" if population
             else f"{len(hits)} of 0 (cannot be determined: the denominator is 0)")
    among = (f"{num_known} of {len(known)} ({_pct(num_known / len(known))})" if known
             else f"{num_known} of 0 (cannot be determined: the denominator is 0)")
    scope = (f"among rows with a known '{label.column}' (not a missing code)" if missing
             else f"among rows with a known '{label.column}' (no missing codes are known, so every row counts)")
    return Fact("share", f"share of rows of table '{table}' with {text} among the rows {where}",
                len(hits) / len(population) if population else None, "share", (RowRef(table),),
                f"{len(hits)} of {len(population)}; known: {num_known} of {len(known)}",
                f"Share of the rows of table '{table}' with {text} among the {len(population)} rows {where} "
                f"(linked by {way_text(way)}): {whole}; {scope}: {among}.")


def _group_facts(ts: TableSet, p: PartParams, relations: Sequence[Relation], table: str, fact: Fact,
                 rows: Sequence[int], what: str) -> list[Fact]:
    """The facts of one window (or date) fact. When the counted table is the one that holds the date these are the
    records and the distinct top keys. When it is another table: the rows of the counted table linked to the hit
    records by the short way (and passing its own range conditions), the distinct keys among them; with a label of the
    counted table (a coded condition), the rows that hold it and its share among the rows linked to the window, with
    both denominators."""
    unit = _unit(p)
    found, other = ts.table(table), ts.table(unit)
    if unit == table or other is None or found is None:
        return _distinct_keys(ts, p, relations, table, fact, rows, what)
    ways = _ways(relations, unit, table)
    way = ways[0] if ways else None
    top_keys, unit_keys = (found.keys(way), other.keys(way)) if way is not None else (None, None)
    where = f"linked to the {what}"
    if top_keys is None or unit_keys is None or way is None:
        return [_cannot("date", f"rows of table '{unit}' {where}", f"no link way between '{unit}' and '{table}'")]
    hits = {rows[r.row - 1] for r in fact.refs if r.row is not None}
    wanted = {top_keys[i] for i in hits} - {None}
    own = [c for c in (*p.area, *p.conds) if c.table.strip().lower() == unit]
    labels = [c for c in own if c.op in SET_OPS]
    try:
        cut = _rows_of(ts, unit, [c for c in own if c not in labels]) if len(own) > len(labels) else None
        population = [i for i, k in enumerate(unit_keys) if k in wanted and (cut is None or i in cut)]
        per_label = [[i for i in population if i in _rows_of(ts, unit, [label])] for label in labels]
        every = _rows_of(ts, unit, labels) if labels else None
    except _Cannot as reason:
        return [_cannot("date", f"rows of table '{unit}' {where}", str(reason))]
    chosen = [i for i in population if every is None or i in every]
    keys = {unit_keys[i] for i in chosen} - {None}
    texts = " and ".join(_cond_text(ts, f) for f in _filters_of(ts, own))
    with_text = f" with {texts}" if texts else ""
    facts = [Fact("date", f"rows of table '{unit}'{with_text} {where}", len(chosen), "count", (RowRef(unit),), fact.note,
                  f"{len(chosen)} rows of table '{unit}'{with_text} are linked (by {way_text(way)}) to the {what} "
                  f"({len(hits)} records of table '{table}' counted above)."),
             Fact("date", f"distinct ({', '.join(way)}) among the rows of table '{unit}'{with_text} {where}", len(keys),
                  "count", (RowRef(unit),), fact.note,
                  f"{len(keys)} distinct ({', '.join(way)}) among the {len(chosen)} rows of table '{unit}'{with_text} "
                  f"counted above.")]
    return facts + [_share_of(ts, unit, label, mine, population, where, way) for label, mine in zip(labels, per_label)]


def window_facts_t(ts: TableSet, p: PartParams, relations: Sequence[Relation],
                   convention: DateConvention | None) -> list[Fact]:
    """The records in the windows of the day (the whole day when only weekdays are given) on the weekdays (from the
    calendar date), cut by the area and the conditions on the table that holds the date, and the distinct top keys
    among them; for a counted table other than that one, its rows linked to those records (see `_group_facts`)."""
    if not p.windows and not p.weekdays:
        return []
    found = _date_table(ts, p, relations)
    if isinstance(found, Fact):
        return [found]
    table, columns, rows, date_column, time_column = found
    windows = p.windows or (Window(time(0), time(0)),)
    facts = window_count_facts(columns, table, date_column, windows, p.weekdays or None, convention, time_column,
                               DateSettings(max_refs=len(rows) + 1))
    return [g for fact in facts for g in _group_facts(ts, p, relations, table, fact, rows, "records in the windows")]


def date_facts_t(ts: TableSet, p: PartParams, relations: Sequence[Relation],
                 convention: DateConvention | None) -> list[Fact]:
    """The records on each date of the part (any time of that day), cut by the area and the conditions, and the
    distinct top keys among them; each fact names the date as written and its meaning."""
    if not p.dates:
        return []
    found = _date_table(ts, p, relations)
    if isinstance(found, Fact):
        return [found]
    table, columns, rows, date_column, time_column = found
    facts: list[Fact] = []
    for written, day in p.dates:
        counted = count_on_date(columns, table, date_column, day, convention, time_column,
                                DateSettings(max_refs=len(rows) + 1))
        mine = [g for fact in counted for g in _group_facts(ts, p, relations, table, fact, rows,
                                                            f"records dated {day.isoformat()}")]
        facts += dated_facts(mine, day, written, convention)
    return facts


def _meaning_facts(codebook: Codebook, p: PartParams) -> list[Fact]:
    """Every codebook entry of the code of the field (each label with its sheet, row and note; a code with different
    labels is said so with the sheets)."""
    if p.code is None:
        return [_cannot("codebook", "meaning of the asked code", "the part names no field and code")]
    table, field, raw = p.code
    code = canonical_code(raw)
    where = f"code {code} of field {field.strip().lower()} of table {table.strip().lower()}"
    entries = codebook.entries_of(table, field).get(code, ())
    facts: list[Fact] = []
    for entry in entries:
        source = f"sheet {entry.sheet}" if entry.sheet else f"file {codebook.source}"
        extra = f" ({entry.note})" if entry.note else ""
        facts.append(Fact("codebook", f"label of {where} in {source}, row {entry.row}", entry.label, "",
                          (codebook.ref(entry),), entry.note,
                          f"The codebook ({source}, row {entry.row}) says {where} means '{entry.label}'{extra}."))
    labels = list(dict.fromkeys(e.label for e in entries))
    if len(labels) > 1:
        sheets = ", ".join(dict.fromkeys(e.sheet or codebook.source for e in entries))
        facts.append(Fact("codebook", f"conflicting labels of {where}", LABEL_SEPARATOR.join(labels),
                          "", tuple(codebook.ref(e) for e in entries), f"the codebook says different things in: {sheets}",
                          f"The codebook gives {where} {len(labels)} different meanings "
                          f"({' versus '.join(labels)}), in {sheets}."))
    if not entries:
        facts.append(Fact("codebook", f"label of {where}", None, "", (), "no codebook entry",
                          f"The codebook has no entry for {where}, so its meaning cannot be determined."))
    return facts


def code_meaning_facts_t(ts: TableSet, codebook: Codebook, p: PartParams) -> list[Fact]:
    """The meaning of the code (see `_meaning_facts`) and the number of rows that hold the code."""
    facts = _meaning_facts(codebook, p)
    if p.code is not None:
        table, field, raw = p.code
        facts += count_facts(ts, Count(table.strip().lower(), None, (Filter(table, field, "in", (canonical_code(raw),)),)))
    return facts


def whole_table_facts_t(ts: TableSet, p: PartParams) -> list[Fact]:
    """The rows of every table, said "in all", the top table first."""
    facts = whole_table_facts(ts)
    top = f"of table {p.top.strip().lower()}"
    return [f for f in facts if f.name.endswith(top)] + [f for f in facts if not f.name.endswith(top)] if p.top \
        else facts


def _part_words(part: str) -> set[str]:
    return set(_column_words("_".join(re.findall(r"[a-z]+", part.lower()))))


def _asked_text(ts: TableSet, table: Table, row: int, asked: Sequence[str]) -> str:
    """"column=value (label); ..." for the asked columns of one row (an empty cell is said so)."""
    items = []
    for column in asked:
        cell = table.columns[column][row]
        label = (ts.code_map(table.name, column) or {}).get(canonical_code(cell)) if cell else None
        items.append(f"{column}={cell if cell else '(empty)'}" + (f" ({label})" if label else ""))
    return "; ".join(items)


def _compact_lookup(ts: TableSet, table: str, key: dict[str, str], part: str) -> list[Fact]:
    """ONE short fact with the values of the columns whose name words all stand in the part (the key columns left out)
    in the first row of the key, and the same for the rows linked to it by each way, the longest first (each other
    table once); [] when the row is missing or the part names no column of it."""
    source, words = ts.table(table), _part_words(part)
    index = source.index(tuple(key)) if source is not None and key and source.has_columns(tuple(key)) else None
    found = (index or {}).get(tuple(canonical_code(key[c]) for c in key), [])
    if source is None or not found:
        return []

    def asked(of: Table, skip: Sequence[str]) -> list[str]:
        return [c for c in of.columns if c not in skip and (w := _column_words(c)) and all(x in words for x in w)]

    row, shown = found[0], ", ".join(f"{c}={_cell_text(ts, source, c, key[c])}" for c in key)
    own = asked(source, tuple(key))
    texts = [_asked_text(ts, source, row, own)] if own else []
    sentence = [f"Row {row + 1} of table '{source.name}' (with {shown}): {texts[0]}"] if own else []
    done: set[str] = set()
    for way in sorted(_ways_of(ts, source.name, RelationSettings()), key=lambda w: -len(w)):
        own_keys = source.keys(way)
        for name in sorted(ts.tables):
            other = ts.tables[name]
            other_index = other.index(way) if own_keys is not None and own_keys[row] is not None else None
            rows = (other_index or {}).get(own_keys[row], []) if other is not source and name not in done else []
            columns = asked(other, (*way, *key)) if rows else []
            if not columns:
                continue
            done.add(name)
            for i in rows[:LINKED_ROWS]:
                texts.append(_asked_text(ts, other, i, columns))
                sentence.append(f"Row {i + 1} of table '{name}' (linked to row {row + 1} of table '{source.name}' by "
                                f"{way_text(way)}: {', '.join(f'{c}={other.columns[c][i]}' for c in way)}): {texts[-1]}")
    if not texts:
        return []
    return [Fact("lookup", f"asked columns of the row of table '{table}' with {', '.join(f'{c}={key[c]}' for c in key)} "
                           f"and of its linked rows", "; ".join(texts), "", (RowRef(source.name, row + 1),), "",
                 "; ".join(sentence) + ".")]


def _with_whole_row(compact: Fact, whole: Sequence[Fact]) -> Fact:
    """The compact lookup fact with the sentence of the whole row (every column, the label next to each code) of the
    same table added, so one first fact holds both the asked columns and the rest of the row."""
    row = next((f for f in whole if f.topic == "lookup" and f.refs[:1] == compact.refs[:1] and f.name.startswith("row ")),
               None)
    if row is None:
        return compact
    return replace(compact, sentence=f"{compact.sentence.rstrip('.')}; the whole row: {row.sentence}")


def _lookup_facts_t(ts: TableSet, p: PartParams, part: str = "") -> list[Fact]:
    found: dict[str, dict[str, str]] = {}
    for table, column, value in p.keys:
        found.setdefault(table, {})[column] = value
    whole = {table: lookup_facts(ts, table, key) for table, key in found.items()}
    compact = [_with_whole_row(f, whole[table]) for table, key in found.items()
               for f in _compact_lookup(ts, table, key, part)]
    return compact + [f for facts in whole.values() for f in facts]


def _changes_facts_t(ts: TableSet, p: PartParams, convention: DateConvention | None) -> list[Fact]:
    specs = {name: spec for name, table in ts.tables.items()
             if (spec := guess_change_columns(table.columns)) is not None}
    if p.keys:
        specs = {name: spec for name, spec in specs.items() if name in {t.strip().lower() for t, _, _ in p.keys}} \
            or specs
    return changes_part_facts(ts, specs, " ".join(value for _, _, value in p.keys), convention)


def _written(value: float, sentence: str) -> list[str]:
    """The number as the sentence writes it (the whole number, or the rounded decimal), when it is there."""
    return [t for t in (_num(value), repr(round(float(value), 12)), str(value)) if t in sentence][:1]


def _row_keys(fact: Fact) -> list[str]:
    """The values (and their labels) of the columns of a looked-up row, without the columns the fact names."""
    found: list[str] = []
    for item in str(fact.value).split("; "):
        column, _, rest = item.partition("=")
        if not rest or item in fact.name:
            continue
        value, _, label = rest.partition(" (")
        found += [value, label.rstrip(")")]
    return found


def _key_values(fact: Fact) -> list[str]:
    """The key values of a fact, as its sentence writes them: the number (the count, the sum with its decimals, the
    row, distinct or change count), the share as written with its numerator and denominator, both numbers and the
    difference of two ways, the label of a code, the old and new value and the date of a change, the values of a looked
    up row, the words of a missing column."""
    value, sentence = fact.value, fact.sentence
    if value is None:
        found = _ABSENT.search(sentence) if fact.note == "not in the sources" else None
        return [found[0]] if found else []
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        if fact.topic != "share":
            return _written(value, sentence)
        percent, parts = _PERCENT.search(sentence), _OF.match(fact.note)
        return [*(reversed(percent.groups()) if percent else ()), *(parts.groups() if parts else ())]
    if fact.topic == "codebook":
        return value.split(LABEL_SEPARATOR)
    if fact.topic == "change":
        change = _CHANGE.match(value)
        return [g for g in (change.groups() if change else ()) if g]
    if fact.topic == "lookup":
        return _row_keys(fact)
    return [g for m in _WAYS.finditer(value) for g in m.groups() if g]


def _shown(fact: Fact) -> str | None:
    """The value of a fact as its sentence writes it (a share with both denominators); None when it has none."""
    known = _KNOWN.match(fact.note) if fact.topic == "share" else None
    if known:
        num, den, num_known, den_known = (int(g) for g in known.groups())
        whole = f"{num} of {den} ({_pct(num / den)})" if den else f"{num} of 0 (cannot be determined)"
        among = (f"{num_known} of {den_known} ({_pct(num_known / den_known)})" if den_known
                 else f"{num_known} of 0 (cannot be determined)")
        return f"{whole}; among the rows with a known value {among}"
    value = fact.value
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return (_written(value, fact.sentence) or [_num(value)])[0]
    return str(value)


def _fold(kind: str, facts: Sequence[Fact]) -> list[Fact]:
    """ONE fact first, answer-shaped, that holds the sentence of each fact of `facts` that has a value (at most
    `MAX_ITEMS`; the sentence says the labels next to the codes); [] when fewer than two facts have a value (the fact
    is then first already)."""
    items = [(fact, text) for fact in facts if (text := _shown(fact)) is not None][:MAX_ITEMS]
    if len(items) < 2:
        return []
    sentence = f"{MAIN} ({kind}): " + "; ".join((fact.sentence or f"{fact.name}: {text}").rstrip(".")
                                                 for fact, text in items) + "."
    keys = [k for fact, _ in items for k in _key_values(fact) if k and k in sentence]
    return [Fact("count", f"{MAIN} ({kind})", "; ".join(text for _, text in items), "",
                 tuple(dict.fromkeys(r for fact, _ in items for r in fact.refs)), "", sentence,
                 tuple(dict.fromkeys(keys))[:MAX_KEYS])]


def _with_keys(fact: Fact) -> Fact:
    """The fact with its key values: each one a substring of its sentence, no repeats, at most `MAX_KEYS` (a fact that
    has its keys already keeps them)."""
    if fact.keys:
        return fact
    keys = [k for k in dict.fromkeys(_key_values(fact)) if k and k in fact.sentence][:MAX_KEYS]
    return replace(fact, keys=tuple(keys)) if keys else fact


def _with_cond_refs(facts: list[Fact], p: PartParams) -> list[Fact]:
    """The codebook rows of the conditions join the refs of every fact."""
    extra = tuple(dict.fromkeys(r for c in _flat([*p.area, *p.conds, *p.excluded, p.estimated,
                                                  *(c for g in p.groups for c in g)]) for r in c.refs))
    return [replace(f, refs=tuple(dict.fromkeys((*f.refs, *extra)))) for f in facts] if extra else facts


def facts_of(ts: TableSet, codebook: Codebook, p: PartParams, relations: Sequence[Relation],
             convention: DateConvention | None, part: str = "") -> list[Fact]:
    """The facts of the part by its type; [] for the type "guide" and for a type not known. `part` is the text of
    the part (a lookup names the columns it asks in it)."""
    kind = p.type
    head: Sequence[Fact] | None = None  # the facts whose numbers the composite first fact holds (default: all)
    if kind == "count":
        # one counting computation: the parameters say whether the two ways or the shares of a label are asked too
        if p.two_ways:
            head, found = _two_ways_parts(ts, p, relations)
        elif p.share:
            found = share_facts_t(ts, p, relations, convention)
        else:
            found = count_facts_t(ts, p, relations) + (_meaning_facts(codebook, p) if p.code else [])
    elif kind == "sum":
        found = sum_facts_t(ts, p, relations)
    elif kind == "time":
        # one time computation: the check of the weekday code, else the rows in windows, weekdays or on dates (the
        # windows first when the part gives any, else the dates)
        if p.weekday_check:
            found = weekday_facts(ts, convention)
        elif p.windows or p.weekdays:
            found = window_facts_t(ts, p, relations, convention) + date_facts_t(ts, p, relations, convention)
        else:
            found = date_facts_t(ts, p, relations, convention) + window_facts_t(ts, p, relations, convention)
    elif kind == "code_meaning":
        found = code_meaning_facts_t(ts, codebook, p)
    elif kind == "whole_table":
        found = whole_table_facts_t(ts, p)
    elif kind == "lookup":
        found = _lookup_facts_t(ts, p, part)
    elif kind == "changes":
        found = _changes_facts_t(ts, p, convention)
    elif kind == "missing":
        found = absent_facts(" ".join(p.notes), ts, codebook)
    else:
        return []
    if kind in FOLDED and not p.weekday_check:  # the check of the weekday code is one fact already
        found = [*_fold(kind, found if head is None else head), *found]
    return [_with_keys(f) for f in _with_cond_refs(found, p)]
