"""The standard battery of facts for the conditions the program found (F03 part 4, 30.11.2026, experiment).

`battery_facts` turns `Conditions` (labels, flags, numeric ranges) into Filters on every table that has their column,
and gives, by the kind the part asks for, the numbers computed WITH those filters: never the whole table's count.

- `count_share`: per table the conditions reach (own columns, or linked by the shortest way, the "event" key): the
  records and the distinct events; the share of each label among its parent group with two denominators; the "no
  data" and the zero count of each range column.
- `two_ways`: per table and per condition on ANOTHER table: the count linked by the short way and by the long way,
  and the difference.
- `sum`: each numeric column named in the guide (or the part) or used by a range, summed over the filtered rows,
  with the rows that hold a missing code and again without them (in the summed column and in a condition's field).
- `threshold`: below / at or below / missing / zero counts for each bound of each range with a column.

Several labels of one field give one battery per label, never one filter with both, unless the part writes them joined ("A or B"). A label of no table is a filter on ONE table.
Windows of the day, weekdays and dates are row filters of every kind, on ONE table: the event table (a top table of the
key way, chosen by a time of day there, then by how many rows `dates.py` reads; a date column plus a time column also
works): the rows that pass get a derived 0/1 column, and the filter is "= 1" on it; the other tables get it only
through the way, never through their own date columns. A date-only column never takes a window. A row whose date or time cannot be read is
left out and counted in the note; a date that is ambiguous without a convention makes a weekday or date filter
"cannot be determined" on that table (a window of the day alone still works). A fact that cannot be determined is left out. Pure functions, no model.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import time
from itertools import islice, product

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.compute import (Count, Filter, _Cannot, _cond_text, _pct, _select, compare_ways, count_facts,
                                         share_facts, sum_facts, threshold_facts)
from genai_skopje.linked.dates import (ColumnDates, DateConvention, DateSettings, is_ambiguous, parse_datetime,
                                       parse_time, read_column)
from genai_skopje.linked.conditions import Conditions, LabelPick, NumberRange
from genai_skopje.linked.relations import Way, relations, way_text
from genai_skopje.linked.table import Table, TableSet

KINDS = ("count_share", "two_ways", "sum", "threshold")
_WORD = r"(?<![a-z0-9_]){}(?![a-z0-9_])"
# A part that asks for the sum "plus" the excluded rows, or "and recorded <label>": that sum is the first fact.
_PLUS = re.compile(r"\bplus\b|\band\s+(?:the\s+)?recorded\b", re.IGNORECASE)


@dataclass(frozen=True)
class BatterySettings:
    """`or_words`: words that let two labels of one field written side by side be ONE filter. `max_scenarios`: the most label
    combinations, one battery each. `max_facts`: the most facts returned."""
    or_words: tuple[str, ...] = ("or", "either")
    # Words that may stand between two labels written as one "or" list ("A or the B"), besides commas and or_words.
    filler_words: tuple[str, ...] = ("the", "a", "an")
    max_scenarios: int = 6
    max_facts: int = 60
    # Words in a column name that only break a tie between date-time columns that read equally well.
    date_words: tuple[str, ...] = ("date", "time", "when", "day", "stamp")
    time_words: tuple[str, ...] = ("time", "hour", "clock")
    sample: int = 20
    # Words of a column name that tell nothing about WHAT it holds (a unit, a key, a filler): they never match a sum.
    name_stop_words: tuple[str, ...] = ("id", "key", "code", "no", "num", "nr", "number", "of", "in", "the", "a", "an",
                                        "per", "by", "and", "or", "to", "unit", "units", "total", "value", "eur",
                                        "euro", "euros", "usd", "km", "kg", "pct", "percent")
    # The most columns summed when several share the best score of words.
    max_sum_columns: int = 3
    # Words that, written right before a label in the guide ("sum the non-X", "without X"), make the label an exclusion.
    exclusion_words: tuple[str, ...] = ("non", "excluding", "exclude", "excludes", "excluded", "without", "except", "not")


@dataclass(frozen=True)
class _Cond:
    """One condition as Filters on every table that has its column; `pick` is set for a label, `rng` for a range."""
    filters: tuple[Filter, ...]
    pick: LabelPick | None = None
    rng: NumberRange | None = None
    # An excluded label ("not X"): `filters` hold the != / not_in filter; the pick is kept for the sentence only.
    exclude: LabelPick | None = None
    # A window / weekday / date condition: the names of its derived columns and the rows left out as unreadable.
    time_names: tuple[str, ...] = ()
    unread: tuple[tuple[str, int], ...] = ()
    time_note: str = ""
    # The 0/1 column of a flag condition (for its share among the rows of the area).
    flag: str = ""

    @property
    def field(self) -> str:
        return self.pick.field if self.pick else self.rng.column if self.rng else ""


def _named(name: str, text: str) -> bool:
    """Whether the text names a table (its name, or the name with spaces, also in the plural)."""
    forms = dict.fromkeys((name.lower(), name.lower().replace("_", " ")))
    return any(re.search(_WORD.format(re.escape(form)) .replace("(?![a-z0-9_])", "(?:e?s)?(?![a-z0-9_])"), text.lower())
               for form in forms)


def _key_tables(ts: TableSet, short: Way | None) -> list[str]:
    """The tables whose key is the way (unique on it): the top tables, by name. Every table when there is no way."""
    if short is None:
        return sorted(ts.tables)
    found = []
    for name in sorted(ts.tables):
        counts = ts.tables[name].key_counts(short)
        if counts and sum(counts.values()) == len(counts):
            found.append(name)
    return found


def _one_table(have: Sequence[str], part: str, top: Sequence[str]) -> tuple[list[str], str]:
    """The ONE table of a condition whose column several tables have: the table the part names, else the top table
    that has it, else the first by name (and the note says so). ([], "") when no table has it."""
    if len(have) <= 1:
        return list(have), ""
    named = [t for t in have if _named(t, part)]
    if named:
        return named[:1], ""
    tops = [t for t in have if t in top]
    if tops:
        return tops[:1], ""
    return list(have[:1]), f"the column is in tables {', '.join(have)}; '{have[0]}' is used"


def _pick_tables(ts: TableSet, pick: LabelPick, part: str, top: Sequence[str]) -> list[str]:
    """The ONE table a label is a filter on: the table the pick names; else see `_one_table`."""
    if pick.table:
        return [pick.table.strip().lower()]
    return _one_table([t for t in sorted(ts.tables) if ts.tables[t].column(pick.field) is not None], part, top)[0]


def _label_cond(ts: TableSet, pick: LabelPick, part: str = "", top: Sequence[str] = ()) -> _Cond | None:
    op = "=" if len(pick.codes) == 1 else "in"
    filters = tuple(Filter(t, pick.field, op, tuple(pick.codes)) for t in _pick_tables(ts, pick, part, top)
                    if (table := ts.table(t)) is not None and table.column(pick.field) is not None)
    return _Cond(filters, pick=pick) if filters and pick.codes else None


def _exclude_cond(ts: TableSet, pick: LabelPick, part: str = "", top: Sequence[str] = ()) -> _Cond | None:
    """An excluded label as a "!=" (one code) or "not_in" filter on the ONE table of its field (as a label is)."""
    op = "!=" if len(pick.codes) == 1 else "not_in"
    filters = tuple(Filter(t, pick.field, op, tuple(pick.codes)) for t in _pick_tables(ts, pick, part, top)
                    if (table := ts.table(t)) is not None and table.column(pick.field) is not None)
    return _Cond(filters, exclude=pick) if filters and pick.codes else None


def _flag_cond(ts: TableSet, flag: str, part: str = "", top: Sequence[str] = (), named: str = "") -> _Cond | None:
    have = [t for t in sorted(ts.tables) if ts.tables[t].column(flag) is not None]
    tables, note = ([named.strip().lower()], "") if named.strip().lower() in have else _one_table(have, part, top)
    return (_Cond(tuple(Filter(t, flag, "=", ("1",)) for t in tables), time_note=note, flag=flag)
            if tables else None)


def _range_cond(ts: TableSet, rng: NumberRange, part: str = "", top: Sequence[str] = (),
                named: str = "") -> _Cond | None:
    if not rng.column:
        return None
    have = [t for t in sorted(ts.tables) if ts.tables[t].column(rng.column) is not None]
    tables, note = ([named.strip().lower()], "") if named.strip().lower() in have else _one_table(have, part, top)
    filters = []
    for t in tables:
        if rng.low is not None:
            filters.append(Filter(t, rng.column, ">=" if rng.low_inclusive else ">", (rng.low,)))
        if rng.high is not None:
            filters.append(Filter(t, rng.column, "<=" if rng.high_inclusive else "<", (rng.high,)))
    return _Cond(tuple(filters), rng=rng, time_note=note) if filters else None


def _merged(picks: Sequence[LabelPick]) -> LabelPick:
    codes = tuple(dict.fromkeys(c for p in picks for c in p.codes))
    return LabelPick(picks[0].table, picks[0].field, codes, " or ".join(p.label for p in picks), picks[0].ref)


def _joined(picks: Sequence[LabelPick], part: str, settings: BatterySettings) -> list[LabelPick]:
    """The labels of one field with those the part writes joined ("A or B", "A, B or C") merged into one pick; any
    other label stays a pick of its own (one battery each)."""
    lowered = part.lower()
    spot = {}
    for index, pick in enumerate(picks):
        found = re.search(_WORD.format(re.escape(pick.label.lower())), lowered) if pick.label else None
        if found:
            spot[index] = found
    order = sorted(spot, key=lambda i: spot[i].start())
    allowed = {w for w in (*settings.or_words, *settings.filler_words) if w != "either"}
    chains: list[list[int]] = []
    has_or: list[bool] = []
    for index in order:
        words = lowered[spot[chains[-1][-1]].end():spot[index].start()].replace(",", " ").split() if chains else []
        if chains and set(words) <= allowed:
            chains[-1].append(index)
            has_or[-1] = has_or[-1] or any(w in settings.or_words for w in words)
        else:
            chains.append([index])
            has_or.append(False)
    result: list[LabelPick] = []
    for chain, joined in zip(chains, has_or):
        if joined:
            result.append(_merged([picks[i] for i in chain]))
        else:
            result += [picks[i] for i in chain]
    result += [p for i, p in enumerate(picks) if i not in spot]
    return result


def _scenarios(ts: TableSet, cond: Conditions, part: str, settings: BatterySettings,
               extra: Sequence[_Cond] = (), top: Sequence[str] = ()) -> tuple[list[tuple[_Cond, ...]], list[str]]:
    """Every combination of one label per field (the labels of a field merged when the part writes them joined by "or"), each with
    all the flags and ranges; and the conditions that no table could take (a label, flag or range whose field or
    column no table has, a range with no column)."""
    unbuilt: list[str] = []
    groups: dict[tuple[str, str], list[LabelPick]] = {}
    for pick in cond.labels:
        field = pick.field.strip().lower()
        table = pick.table.strip().lower()
        # a pick with no table joins the group of its field that names a table: after a choice the labels of one field
        # may name the table or not, and they are still ONE field (a battery each, never "and" between them)
        if not table:
            table = next((t for t, f in groups if f == field and t), "")
        elif (("", field)) in groups:
            groups.setdefault((table, field), []).extend(groups.pop(("", field)))
        groups.setdefault((table, field), []).append(pick)
    options: list[list[_Cond]] = []
    for picks in groups.values():
        chosen = _joined(picks, part, settings) if len(picks) > 1 else picks
        built = [(p, _label_cond(ts, p, part, top)) for p in chosen]
        found = [c for _, c in built if c is not None]
        unbuilt += [f"label '{p.label}' of field '{p.field}'" for p, c in built if c is None]
        if found:
            options.append(found)
    named = list(cond.flag_tables) + [""] * len(cond.flags)
    built_flags = [(flag, _flag_cond(ts, flag, part, top, named[i])) for i, flag in enumerate(cond.flags)]
    fixed = [c for _, c in built_flags if c is not None]
    unbuilt += [f"flag '{flag}'" for flag, c in built_flags if c is None]
    range_named = list(cond.range_tables) + [""] * len(cond.ranges)
    built_ranges = [(r, _range_cond(ts, r, part, top, range_named[i])) for i, r in enumerate(cond.ranges)]
    fixed += [c for _, c in built_ranges if c is not None]
    unbuilt += [f"range {r.text or (str(r.low) + ' to ' + str(r.high))}"
                + (f" on '{r.column}'" if r.column else " with no column") for r, c in built_ranges if c is None]
    built_excludes = [(p, _exclude_cond(ts, p, part, top)) for p in getattr(cond, "excludes", ())]
    fixed += [c for _, c in built_excludes if c is not None]
    unbuilt += [f"excluded label '{p.label}' of field '{p.field}'" for p, c in built_excludes if c is None]
    fixed += list(extra)
    return [_consistent(tuple(combo) + tuple(fixed))
            for combo in islice(product(*options), settings.max_scenarios)], unbuilt


def _conflicts(first: _Cond, second: _Cond) -> bool:
    """Whether `second` excludes a code of the label `first` asks for (same field)."""
    return (first.pick is not None and second.exclude is not None
            and first.pick.field.strip().lower() == second.exclude.field.strip().lower()
            and bool(set(first.pick.codes) & set(second.exclude.codes)))


def _consistent(scenario: Sequence[_Cond]) -> tuple[_Cond, ...]:
    """The scenario without an exclusion of a label that the scenario also asks for: "= X and != X" is never built (the
    label asked for wins)."""
    return tuple(c for c in scenario if not any(_conflicts(other, c) for other in scenario))


def _has_time(cond: Conditions) -> bool:
    return bool(cond.windows or cond.weekdays or cond.dates or cond.year_spans)


def _clock_text(clock: time) -> str:
    return clock.strftime("%H:%M")


def _time_description(cond: Conditions, days: DateSettings) -> str:
    parts = []
    if cond.windows:
        parts.append("time of day " + " or ".join(f"{_clock_text(w.start)}-{_clock_text(w.end)}" for w in cond.windows)
                     + " (start included, end excluded)")
    if cond.weekdays:
        parts.append("on " + ", ".join(days.weekday_names[d][0].capitalize() for d in sorted(cond.weekdays)))
    if cond.dates:
        parts.append("on date " + " or ".join(d.isoformat() for d in sorted(cond.dates)))
    if cond.year_spans:
        parts.append("in " + " or ".join(f"{a}-{b}" if a != b else str(a) for a, b in cond.year_spans))
    return " ".join(parts)


def _word_hit(name: str, words: Sequence[str]) -> int:
    return int(any(w in name.lower() for w in words))


def _date_source(table: Table, convention: DateConvention | None,
                 settings: BatterySettings) -> tuple[ColumnDates, str, str, tuple[int, int, int]] | None:
    """The date-time column of a table (the one `dates.py` reads best; a name with a date word only breaks a tie),
    a separate time column when the date column holds no time of day, and the score (time of day there, rows read,
    a date word in the name)."""
    best: tuple[tuple[int, int], ColumnDates, str] | None = None
    for name, values in table.columns.items():
        sample = [v for v in values if v.strip()][:settings.sample]
        if not sample or not any(parse_datetime(v, convention) is not None or is_ambiguous(v.split()[0], convention)
                                 for v in sample):
            continue
        read = read_column(table.columns, name, convention)
        if read is None:
            continue
        good = sum(1 for v in read.values if v is not None) + len(read.ambiguous)
        if good and good * 2 >= sum(1 for v in values if v.strip()):
            score = (good, _word_hit(name, settings.date_words))
            if best is None or score > best[0]:
                best = (score, read, name)
    if best is None:
        return None
    (good, word), read, name = best
    if any(c is not None and c != time() for c in read.clocks):
        return read, name, "", (1, good, word)
    wanted = sum(1 for v in table.columns[name] if v.strip())
    options = []
    for other, values in table.columns.items():
        found = sum(1 for v in values if v.strip() and parse_time(v) is not None)
        if other != name and found and found * 2 >= wanted:
            options.append(((found, _word_hit(other, settings.time_words)), other))
    if options:
        other = max(options)[1]
        with_time = read_column(table.columns, name, convention, other)
        if with_time is not None:
            return with_time, name, other, (1, good, word)
    return read, name, "", (0, good, word)


def _time_cond(ts: TableSet, cond: Conditions, convention: DateConvention | None, settings: BatterySettings,
               days: DateSettings = DateSettings(), top: Sequence[str] = ()) -> tuple[TableSet, _Cond | None, list[Fact]]:
    """The window / weekday / date conditions as a derived 0/1 column on ONE table: the "event" table, one of the top
    tables (`top`, those whose key is the shortest way) with a date-time column; the one that reads best (a time of
    day there, rows read, a date word), the first by name when they tie, and the note says so. A column with a date
    and no time of day never takes a window. The other tables get the condition only through the way. Returns the
    derived TableSet, the condition (None when no table can take it) and the "cannot be determined" facts."""
    if not _has_time(cond):
        return ts, None, []
    description = _time_description(cond, days)
    needs_day = bool(cond.weekdays or cond.dates or cond.year_spans)
    options = []
    for name in top:
        found = _date_source(ts.tables[name], convention, settings)
        if found is not None and not (cond.windows and not found[3][0]):
            options.append((found[3], name, found))
    if not options:
        reason = ("no table of the event key has a readable date-time column"
                  + (" with a time of day" if cond.windows else ""))
        return ts, None, [Fact("date", f"rows within {description}: cannot be determined", None, "", (), reason,
                               f"Rows within {description} cannot be determined: {reason}.")]
    best = max(score for score, _, _ in options)
    tied = [name for score, name, _ in options if score == best]
    name = tied[0]
    read, column, time_column, _ = next(found for _, n, found in options if n == name)
    note = (f"tables {', '.join(tied)} read the date-time equally well; '{name}' is used" if len(tied) > 1 else "")
    if needs_day and read.ambiguous:
        reason = (f"the dates of '{name}.{column}' are ambiguous and no date convention is known "
                  f"({len(read.ambiguous)} rows)")
        return ts, None, [Fact("date", f"rows of table '{name}' within {description}: cannot be determined", None, "",
                               (RowRef(name, None, column),), reason,
                               f"Rows of table '{name}' within {description} cannot be determined: {reason}.")]
    mask: list[str] = []
    skipped = 0
    for stamp, clock in zip(read.values, read.clocks):
        if (cond.windows and clock is None) or (needs_day and stamp is None) or (stamp is None and clock is None):
            mask.append("")
            skipped += 1
            continue
        keep = (not cond.windows or any(w.contains(clock) for w in cond.windows))             and (not cond.weekdays or stamp.weekday() in cond.weekdays)             and (not cond.dates or stamp.date() in cond.dates)             and (not cond.year_spans or any(a <= stamp.year <= b for a, b in cond.year_spans))
        mask.append("1" if keep else "0")
    flag = f"{column + (f' + {time_column}' if time_column else '')} within {description}"
    tables = {**ts.tables, name: Table(name, {**ts.tables[name].columns, flag: mask})}
    derived = TableSet(tables, ts.codes, ts.missing)
    return derived, _Cond((Filter(name, flag, "=", ("1",)),), time_names=(flag,),
                          unread=((name, skipped),) if skipped else (), time_note=note), []


def _ways(ts: TableSet) -> tuple[Way | None, Way | None]:
    """The short and the long way over all relations: the key of the top table, and the longest key."""
    found = sorted({w for r in relations(ts) for w in r.ways}, key=lambda w: (len(w), w))
    return (found[0], found[-1]) if found else (None, None)


def _filters(scenario: Sequence[_Cond], skip: _Cond | None = None) -> tuple[Filter, ...]:
    return tuple(f for c in scenario if c is not skip for f in c.filters)


def _count_for(ts: TableSet, table: str, conds: Sequence[_Cond], way: Way | None,
               unit: tuple[str, ...] | None = None, extra: tuple[Filter, ...] = ()) -> Count | None:
    """The Count of `table` under ALL the conditions: each as the filters on this table or on tables linked to it by
    `way`. None when a condition cannot reach the table (no own column, no way to a table that has it): such a table
    gets no number, never one that ignores the condition."""
    own = ts.table(table)
    if own is None:
        return None
    keep: list[Filter] = []
    for cond in conds:
        found = []
        for f in cond.filters:
            other = ts.table(f.table)
            if f.table == table or (way and other is not None and own.has_columns(way) and other.has_columns(way)):
                found.append(f)
        if not found:
            return None
        keep += found
    keep += extra
    return Count(table, unit, tuple(keep), way if any(f.table != table for f in keep) else None)


def _filter_text(filters: Sequence[Filter], table: str, time_names: Sequence[str] = ()) -> str:
    return " and ".join(f.column if f.column in time_names else
                        f"{f.column} {f.op} {', '.join(str(v) for v in f.values)}" for f in filters if f.table == table)


def _finish(fact: Fact, filters: Sequence[Filter], scenario: Sequence[_Cond], prefix: str = "", table: str = "",
            names: Sequence[str] = (), more_refs: Sequence[RowRef] = ()) -> Fact | None:
    """Drops what cannot be determined; the evidence is the counted table first (`table`), each filtered table with
    the filter text, the rows the count comes from (the compute step lists them only when there are few), plus the
    codebook rows of the labels; the sentence names a label the codebook did not put next to its code. `names` are
    derived 0/1 columns besides those of the time conditions, `more_refs` tables the filters reach only through them."""
    if fact.name.endswith("cannot be determined"):
        return None
    names = [n for c in scenario for n in c.time_names] + list(names)
    tables = list(dict.fromkeys([*([table] if table else []), *(f.table for f in filters)]))
    refs = [RowRef(t, None, _filter_text(filters, t, names)) for t in tables]
    refs += more_refs
    refs += [r for r in fact.refs if r.row is not None]
    refs += [c.pick.ref for c in scenario if c.pick is not None and c.pick.ref is not None]
    sentence = prefix + fact.sentence
    for name in names:
        sentence = sentence.replace(f"{name} = 1", name)
    skipped = [f"{n} rows of table '{t}' left out: the date or time cannot be read" for c in scenario
               for t, n in c.unread if any(f.table == t and f.column in c.time_names for f in filters)]
    if skipped:
        sentence = f"{sentence} Note: {'; '.join(skipped)}."
    unnamed = [c.pick.label for c in scenario if c.pick is not None and c.pick.label.lower() not in sentence.lower()]
    unnamed += [f"not {c.exclude.label}" for c in scenario
                if c.exclude is not None and c.exclude.label.lower() not in sentence.lower()]
    if unnamed:
        sentence = f"For {', '.join(unnamed)}: {sentence}"
    used = [c.time_note for c in scenario if c.time_note and any(f in c.filters for f in filters)]
    note = "; ".join(dict.fromkeys(n for n in [fact.note, *skipped, *used] if n))
    return replace(fact, refs=tuple(dict.fromkeys(refs)) or fact.refs, sentence=sentence, note=note)


def _cond_tables(cond: _Cond) -> set[str]:
    """The tables a condition is a filter on (for a range: the ONE table of its column)."""
    return {f.table for f in cond.filters}


def _own_tables(ts: TableSet, filters: Sequence[Filter]) -> list[str]:
    """The tables with the most own filters first, then by name."""
    count = {t: sum(1 for f in filters if f.table == t) for t in sorted(ts.tables)}
    return sorted(count, key=lambda t: (-count[t], t))


def _counted(ts: TableSet, count: Count, scenario: Sequence[_Cond]) -> list[Fact]:
    return [f for r in count_facts(ts, count) if (f := _finish(r, count.filters, scenario, table=count.table))]


def _linked_flag_shares(ts: TableSet, table: str, scenario: Sequence[_Cond], short: Way | None) -> list[Fact]:
    """The share of the rows of `table` linked (by the short way) to a flagged row of ANOTHER table among the rows of
    `table` of the other conditions: the flag becomes a 0/1 column of `table` made through the way (named as the flag)."""
    facts: list[Fact] = []
    if not short or not ts.tables[table].has_columns(short):
        return facts
    for cond in scenario:
        others = {f.table for f in cond.filters} - {table}
        if not cond.flag or len(others) != 1 or table in _cond_tables(cond) or ts.tables[table].column(cond.flag):
            continue
        other = next(iter(others))
        if not ts.tables[other].has_columns(short):
            continue
        mask = _parent_mask(ts, table, cond.filters, short)
        if mask is None:
            continue
        columns = {**ts.tables[table].columns, cond.flag: mask}
        derived = TableSet({**ts.tables, table: Table(table, columns)}, ts.codes, ts.missing)
        mine = _Cond((Filter(table, cond.flag, "=", ("1",)),), flag=cond.flag,
                     time_note=f"{cond.flag} is that of the rows of table '{other}' linked by {way_text(short)}")
        rest = [c for c in scenario if c is not cond]
        records = _count_for(derived, table, [*rest, mine], short)
        base = _count_for(derived, table, rest, short)
        if records is not None and base is not None:
            facts += [f for r in share_facts(derived, records, cond.flag, base)
                      if (f := _finish(r, records.filters, [*rest, mine], f"({cond.flag} of the linked '{other}' rows) ",
                                       table))]
    return facts


def _count_share(ts: TableSet, scenario: Sequence[_Cond], short: Way | None) -> list[Fact]:
    all_filters = _filters(scenario)
    facts: list[Fact] = []
    for table in _own_tables(ts, all_filters) if all_filters else []:
        records = _count_for(ts, table, scenario, short)
        if records is None or not records.filters:
            continue
        facts += _counted(ts, records, scenario)
        if short and ts.tables[table].has_columns(short):
            facts += _counted(ts, replace(records, unit=short), scenario)
        for cond in scenario:
            if cond.pick is None or ts.tables[table].column(cond.pick.field) is None:
                continue
            base = _count_for(ts, table, [c for c in scenario if c is not cond], short)
            if base is not None:
                facts += [f for r in share_facts(ts, records, cond.pick.field, base)
                          if (f := _finish(r, records.filters, scenario, table=table))]
        for cond in scenario:
            if not cond.flag or table not in _cond_tables(cond) or ts.tables[table].column(cond.flag) is None:
                continue
            base = _count_for(ts, table, [c for c in scenario if c is not cond], short)
            if base is not None:
                facts += [f for r in share_facts(ts, records, cond.flag, base)
                          if (f := _finish(r, records.filters, scenario, table=table))]
        facts += _linked_flag_shares(ts, table, scenario, short)
        for cond in scenario:
            if cond.rng is None or table not in _cond_tables(cond) or ts.tables[table].column(cond.rng.column) is None:
                continue
            column = cond.rng.column
            missing = tuple(sorted(ts.missing_codes(table, column)))
            extras = ([Filter(table, column, "in", missing)] if missing else []) + [Filter(table, column, "=", ("0",))]
            for extra in extras:
                count = _count_for(ts, table, [c for c in scenario if c is not cond], short, extra=(extra,))
                if count is not None:
                    facts += _counted(ts, count, scenario)
    return facts


def _parent_mask(ts: TableSet, table: str, filters: Sequence[Filter], short: Way) -> list[str] | None:
    """A 0/1 value per row of `table`: 1 when its linked rows (by the short way) of the one table of `filters` pass all
    of them. None when the way does not reach (a column of the way is missing in one of the tables)."""
    try:
        rows = set(_select(ts, Count(table, None, tuple(filters), short)).rows)
    except _Cannot:
        return None
    return ["1" if i in rows else "0" for i in range(ts.tables[table].n_rows)]


def _linked_filters(ts: TableSet, table: str, filters: Sequence[Filter], short: Way,
                    long: Way) -> tuple[TableSet, tuple[Filter, ...], list[str], list[RowRef]] | None:
    """The filters for counting `table` by both ways: its own ones and those of a table with the long key stay as they
    are (the way being counted applies them); those of a table WITHOUT the long key are the same for both ways, so each
    such table becomes one derived 0/1 column of `table` made through the short way. None when a table cannot be
    reached by the short way. Returns the TableSet with the derived columns, the filters, their names and the refs."""
    kept = [f for f in filters if f.table == table or ts.tables[f.table].has_columns(long)]
    parents = [t for t in dict.fromkeys(f.table for f in filters) if t != table and not ts.tables[t].has_columns(long)]
    columns = dict(ts.tables[table].columns)
    derived: list[Filter] = []
    names: list[str] = []
    refs: list[RowRef] = []
    for parent in parents:
        mine = [f for f in filters if f.table == parent]
        mask = _parent_mask(ts, table, mine, short)
        if mask is None:
            return None
        text = " and ".join(_cond_text(ts, f) for f in mine)
        name = f"a linked '{parent}' row (by {way_text(short)}) where {text}"
        columns[name] = mask
        derived.append(Filter(table, name, "=", ("1",)))
        names.append(name)
        refs.append(RowRef(parent, None, _filter_text(mine, parent)))
    tables = {**ts.tables, table: Table(table, columns)} if parents else ts.tables
    return TableSet(tables, ts.codes, ts.missing), (*kept, *derived), names, refs


def _way_count(ts: TableSet, table: str, unit: tuple[str, ...] | None, filters: Sequence[Filter], short: Way,
               long: Way, way: Way) -> tuple[int | None, TableSet, tuple[Filter, ...], list[str], list[RowRef]]:
    """The number of rows (or distinct `unit` keys) of `table` whose linked rows by `way` pass the filters, with the
    TableSet the filters need, the filters, their derived column names and refs. None when it cannot be determined."""
    built = _linked_filters(ts, table, filters, short, long)
    if built is None:
        return None, ts, tuple(filters), [], []
    derived, used, names, refs = built
    value = count_facts(derived, Count(table, unit, used, way))[0].value
    return (value if isinstance(value, int) else None), derived, used, names, refs


def _way_shares(ts: TableSet, table: str, unit: tuple[str, ...] | None, scenario: Sequence[_Cond],
                filters: Sequence[Filter], short: Way, long: Way) -> list[Fact]:
    """For each label or flag of the conditions, its share among the group linked WITHOUT it, once per way: the count
    with it over the count of the group without it (all rows of the group), and again among the group whose field is
    not a missing code. Both numbers are in the sentence."""
    facts: list[Fact] = []
    group = "rows" if unit is None else f"distinct {', '.join(unit)}"
    for cond in scenario:
        field = cond.pick.field if cond.pick is not None else cond.flag
        label = cond.pick.label if cond.pick is not None else field
        if not field or not cond.filters:
            continue
        rest = [f for f in filters if f not in cond.filters]
        known = ts.missing_codes(cond.filters[0].table, field)
        extra = [Filter(cond.filters[0].table, field, "not_in", tuple(sorted(known)))] if known else []
        anyone = Filter(cond.filters[0].table, field, "!=", ("\x00",))       # passes every row: linked to ANY row of that table
        for way in (short, long):
            num, derived, used, names, refs = _way_count(ts, table, unit, filters, short, long, way)
            den = _way_count(ts, table, unit, [*rest, anyone], short, long, way)[0]
            if den is None or num is None:
                continue
            num2 = _way_count(ts, table, unit, [*filters, *extra], short, long, way)[0] if extra else num
            den2 = _way_count(ts, table, unit, [*rest, *extra], short, long, way)[0] if extra else den
            text = f"{num} of {den} ({_pct(num / den)})" if den else f"{num} of 0 (the denominator is 0)"
            text2 = (f"{num2} of {den2} ({_pct(num2 / den2)})" if num2 is not None and den2
                     else f"{num2} of {den2} (the denominator is 0)")
            scope = ("not a missing code" if known else "no missing codes are known, so every row counts")
            where = " and ".join(_cond_text(derived, f) for f in used)
            sentence = (f"Share by {way_text(way)} of the {group} of table '{table}' linked to {label} (all the "
                        f"conditions: {where}) among the {group} of table '{table}' linked without that condition: "
                        f"{text}; among those with a known '{field}' ({scope}): {text2}.")
            fact = Fact("share", f"share of the {group} of table '{table}' linked to {label} by {way_text(way)} "
                                 f"among the group linked without it", num / den if den else None, "share", (),
                        f"{num} of {den}; known: {num2} of {den2}", sentence)
            found = _finish(fact, used, scenario, table=table, names=names, more_refs=refs)
            if found is not None:
                facts.append(found)
    return facts


def _two_ways(ts: TableSet, scenario: Sequence[_Cond], short: Way | None, long: Way | None) -> list[Fact]:
    """Per table that has the long way's columns, the rows (and distinct short keys) whose linked rows pass all the
    conditions, by the short and by the long way. A condition on a table without the long key is the same for both
    ways (made through the short way), one on a table with it is applied through the way being counted."""
    if not short or not long or short == long:
        return []
    facts: list[Fact] = []
    filters = _filters(scenario)
    for table in sorted(ts.tables):
        if not ts.tables[table].has_columns(long) or not any(f.table != table for f in filters):
            continue
        if any(not (f.table == table or (ts.tables[f.table].has_columns(long)) or
                    (ts.tables[f.table].has_columns(short) and ts.tables[table].has_columns(short))) for f in filters):
            continue                                  # a condition no way reaches would be ignored
        built = _linked_filters(ts, table, filters, short, long)
        if built is None:
            continue
        derived, used, names, refs = built
        units = [None, short] if ts.tables[table].has_columns(short) else [None]
        for unit in units:                 # rows and distinct parent keys are separate facts
            for r in compare_ways(derived, Count(table, unit, used), [short, long]):
                fact = _finish(r, used, scenario, table=table, names=names, more_refs=refs)
                if fact is None:
                    continue
                if isinstance(fact.value, str) and fact.value.endswith("difference 0"):
                    fact = replace(fact, sentence=f"{fact.sentence} The same by both ways.")
                facts.append(fact)
            facts += _way_shares(ts, table, unit, scenario, filters, short, long)
    return facts


def _name_in(name: str, lowered: str) -> bool:
    """Whether the column's name is in the text as written (also with spaces)."""
    return any(re.search(_WORD.format(re.escape(form)), lowered) for form in dict.fromkeys((name, name.replace("_", " "))))


def _word_in(word: str, lowered: str) -> bool:
    """Whether a word of a name is in the text (a plural too)."""
    return re.search(_WORD.format(re.escape(word)).replace("(?![a-z0-9_])", "(?:e?s)?(?![a-z0-9_])"), lowered) is not None


def _hits(name: str, lowered: str, settings: BatterySettings) -> int:
    """How many content words of the name (not a stop or unit word) the text holds; a name with none is the
    whole name written in the text (1 or 0)."""
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if len(w) > 1 and w not in settings.name_stop_words]
    if not words:
        return int(_name_in(name.lower(), lowered))
    return sum(1 for w in words if _word_in(w, lowered))


def _sum_candidates(ts: TableSet, table: str, scenario: Sequence[_Cond], ways: Sequence[Way | None]) -> tuple[list[str], list[str]]:
    """The numeric columns of `table` that are amounts (not a way, a label's field, a flag or a coded field), and
    those a range of the conditions uses (always summed)."""
    own = ts.tables[table]
    skip = {c for w in ways if w for c in w} | {c.pick.field.lower() for c in scenario if c.pick is not None}
    ranged = {c.rng.column.lower() for c in scenario if c.rng is not None}
    amounts, used = [], []
    for name in own.columns:
        if name in skip or not any(n is not None for n in own.numbers(name) or []):
            continue
        if name in ranged:
            used.append(name)
        elif (not set(own.canon(name) or []) <= {"", "0", "1"}
              and not set(ts.code_map(table, name) or {}) - ts.missing_codes(table, name)):
            amounts.append(name)
    return amounts, used


def _sum_columns(ts: TableSet, scenario: Sequence[_Cond], ways: Sequence[Way | None], part: str, guide: str,
                 settings: BatterySettings) -> dict[str, list[str]]:
    """The columns to sum, per table: those a range uses, and the amount columns whose name has the most content words
    in the part (first) and in the guide (second); on a tie up to `max_sum_columns` of them, each its own sum."""
    part_text, guide_text = part.lower(), guide.lower()
    chosen: dict[str, list[str]] = {}
    scored: list[tuple[tuple[int, int], str, str]] = []
    for table in sorted(ts.tables):
        amounts, used = _sum_candidates(ts, table, scenario, ways)
        chosen[table] = used
        scored += [((_hits(name, part_text, settings), _hits(name, guide_text, settings)), table, name)
                   for name in amounts]
    scored = [item for item in scored if item[0] != (0, 0)]
    best = max((key for key, _, _ in scored), default=None)
    for _, table, name in sorted(item for item in scored if item[0] == best)[:settings.max_sum_columns]:
        chosen[table].append(name)
    return chosen


def _label_pattern(label: str) -> str:
    return r"\s+".join(re.escape(w) for w in label.lower().split())


def _guide_excludes(cond: Conditions, text: str, settings: BatterySettings) -> tuple[Conditions, list[str]]:
    """The labels the guide (or the part) writes right after an exclusion word ("the non-X", "without X") are no filter
    of a sum: they become exclusions of the conditions. Returns the conditions and the moved labels."""
    words = "|".join(re.escape(w) for w in settings.exclusion_words)
    moved = [p for p in cond.labels if p.label.strip() and re.search(
        rf"(?<![a-z0-9])(?:{words})(?:\s*-\s*|\s+)(?:(?:the|any|all|a|an)\s+)?{_label_pattern(p.label)}(?![a-z0-9])",
        text.lower())]
    if not moved:
        return cond, []
    keep = tuple(p for p in cond.labels if p not in moved)
    return replace(cond, labels=keep, excludes=(*getattr(cond, "excludes", ()), *moved)), [p.label for p in moved]


def _implied(ts: TableSet, table: str, column: str, scenario: Sequence[_Cond], text: str, part: str,
             top: Sequence[str]) -> list[_Cond]:
    """The label the summed column ESTIMATES that the text names but the conditions do not hold: a label of a coded
    field of the table whose every content word is in the column's name and in the text ("recorded X" for a column
    named after X). At most one, as a condition on that table."""
    taken = {(c.field.lower(), code) for c in scenario for p in (c.pick, c.exclude) if p is not None for code in p.codes}
    spaced = text.lower()
    options = []
    for field in sorted(ts.tables[table].columns):
        if field == column.lower():
            continue
        missing = ts.missing_codes(table, field)
        for code, label in sorted((ts.code_map(table, field) or {}).items()):
            words = [w for w in re.split(r"[^a-z0-9]+", label.lower()) if len(w) > 1]
            if (code in missing or not words or (field, code) in taken or not all(_word_in(w, spaced) for w in words)
                    or not _estimates(_Cond((), pick=LabelPick(table, field, (code,), label)), column)):
                continue
            options.append((-_hits(field, spaced, BatterySettings()), field, code, label))
    for _, field, code, label in sorted(options)[:1]:
        found = _label_cond(ts, LabelPick(table, field, (code,), label), part, top)
        return [found] if found else []
    return []


def _estimates(cond: _Cond, column: str) -> bool:
    """Whether the column ESTIMATES the label of the condition: every content word of the label is in its name."""
    if cond.pick is None:
        return False
    words = [w for w in re.split(r"[^a-z0-9]+", cond.pick.label.lower()) if len(w) > 1]
    spaced = column.lower().replace("_", " ")
    return bool(words) and all(_word_in(w, spaced) for w in words)


def _opposite(f: Filter) -> Filter:
    return Filter(f.table, f.column, "=" if f.op == "!=" else "in", f.values)


def _sum_one(ts: TableSet, table: str, column: str, scenario: Sequence[_Cond], short: Way | None,
             plus_first: bool = False, text: str = "", part: str = "", top: Sequence[str] = ()) -> list[Fact]:
    """The sums of one column (see `_sum`): a label the column estimates is no filter of the sum; the recorded rows with
    it, the difference, and the excluded rows with the sum plus them come after (the sum plus them first when the part
    asks for it: `plus_first`)."""
    estimated = [c for c in scenario if _estimates(c, column)]
    implied = [] if estimated else _implied(ts, table, column, scenario, text, part, top)
    estimated += implied
    eff = [c for c in scenario if c not in estimated]
    count = _count_for(ts, table, eff, short)
    if count is None:
        return []
    clean = list(count.filters)
    for cond in eff:
        for f in cond.filters:
            codes = ts.missing_codes(f.table, cond.field) if cond.field else frozenset()
            if codes and any(g is f for g in count.filters):
                clean.append(Filter(f.table, cond.field, "not_in", tuple(sorted(codes))))
    clean_count = replace(count, filters=tuple(clean))
    said = "".join(f"The condition '{c.pick.label}' is not a filter of this sum: the column '{column}' estimates it. "
                   for c in estimated if c.pick is not None)
    scopes = ((count, said + "Including the rows whose condition fields hold a missing code (the missing code of "
                             "the summed column is never added): "),
              (clean_count, said + "Without the rows whose condition fields hold a missing code (the missing code "
                                   "of the summed column is never added): "))
    facts: list[Fact] = []
    total: Fact | None = None
    for mine, prefix in scopes:
        for r in sum_facts(ts, mine, column):
            if f := _finish(r, mine.filters, eff, prefix, table):
                facts.append(f)
                total = total or (f if f.value is not None else None)
    if estimated:
        everything = [*scenario, *implied]
        recorded = _count_for(ts, table, everything, short)
        rows = [f for r in (count_facts(ts, recorded) if recorded else [])
                if (f := _finish(r, recorded.filters, everything, "Recorded rows with that label: ", table))]
        facts += rows
        if rows and total is not None and isinstance(rows[0].value, int):
            diff = total.value - rows[0].value
            facts.append(Fact("count", f"difference of the sum of '{column}' and the recorded rows of table '{table}'",
                              diff, "sum", rows[0].refs, "",
                              f"The sum of '{column}' ({total.value!r}) minus the {rows[0].value} recorded rows with "
                              f"{', '.join(c.pick.label for c in estimated if c.pick)} is {diff!r} ({diff:.2f})."))
    for cond in eff:
        if cond.exclude is None:
            continue
        others = [c for c in eff if c is not cond] + [_Cond(tuple(_opposite(f) for f in cond.filters))]
        left = _count_for(ts, table, others, short)
        found = [f for r in (count_facts(ts, left) if left else [])
                 if (f := _finish(r, left.filters, eff, f"Excluded rows (the label '{cond.exclude.label}'): ", table))]
        facts += found
        if found and total is not None and isinstance(found[0].value, int):
            both = total.value + found[0].value
            facts.append(Fact("count", f"sum of '{column}' plus the excluded rows of table '{table}'", both, "sum",
                              found[0].refs, "",
                              f"The sum of '{column}' ({total.value!r}) plus the {found[0].value} excluded "
                              f"'{cond.exclude.label}' rows is {both!r}."))
    if plus_first:
        facts.sort(key=lambda f: not f.name.startswith("sum of '") or " plus the excluded rows" not in f.name)
    return facts


def _sum(ts: TableSet, scenario: Sequence[_Cond], short: Way | None, long: Way | None, part: str, guide: str,
         settings: BatterySettings, top: Sequence[str] = (), moved: Sequence[str] = ()) -> list[Fact]:
    facts: list[Fact] = []
    text = f"{guide}\n{part}"
    plus = bool(_PLUS.search(part)) or any(
        re.search(rf"\b(?:plus|and)\s+(?:the\s+)?(?:non[\s-]+)?{_label_pattern(label)}\b", part.lower())
        for label in moved)
    chosen = _sum_columns(ts, scenario, (short, long), part, guide, settings)
    for table in sorted(ts.tables):
        for column in chosen[table]:
            facts += _sum_one(ts, table, column, scenario, short, plus, text, part, top)
    return facts


def _threshold(ts: TableSet, scenario: Sequence[_Cond], short: Way | None) -> list[Fact]:
    facts: list[Fact] = []
    for cond in scenario:
        if cond.rng is None:
            continue
        for table in sorted(_cond_tables(cond)):
            count = _count_for(ts, table, [c for c in scenario if c is not cond], short)
            if count is None or ts.tables[table].column(cond.rng.column) is None:
                continue
            for bound in (cond.rng.low, cond.rng.high):
                if bound is not None:
                    facts += [f for r in threshold_facts(ts, count, cond.rng.column, bound)
                              if (f := _finish(r, count.filters, scenario, table=table))]
    return facts


def _name_units(facts: list[Fact], short: Way | None, top: Sequence[str]) -> list[Fact]:
    """Says in each sentence what a distinct count counts: "distinct ev_key (the event records)"."""
    if not short:
        return facts
    key = ", ".join(short)
    named = f"distinct {key}" + (f" (the {top[0]} records)" if top else "")
    return [replace(f, sentence=f.sentence.replace(f"distinct ({key}) among the rows", f"{named} among the rows"))
            for f in facts]


def battery_facts(ts: TableSet, cond: Conditions, kind: str, guide: str,
                  settings: BatterySettings = BatterySettings(), *, part: str = "",
                  convention: DateConvention | None = None) -> list[Fact]:
    """The facts of one kind (`count_share`, `two_ways`, `sum`, `threshold`; any other kind gives []) for the
    conditions, each computed with the conditions as filters. `guide` (and `part`, when given) name the columns to
    sum; `part` also tells whether two labels of one field are one "or" filter. One battery per label."""
    if kind not in KINDS:
        return []
    short, long = _ways(ts)
    text = f"{guide}\n{part}"
    top = _key_tables(ts, short)
    derived, timed, cannot = _time_cond(ts, cond, convention, settings, top=top)
    if _has_time(cond) and timed is None:
        return cannot[:settings.max_facts]
    ts = derived
    moved: list[str] = []
    if kind == "sum":
        cond, moved = _guide_excludes(cond, text, settings)      # the guide excludes a label from the sum: no filter of it
    scenarios, unbuilt = _scenarios(ts, cond, part, settings, [timed] if timed else [], top)
    if unbuilt:
        if not any(scenarios):
            return []                                 # the only conditions there are cannot be tied to a table
        what = ", ".join(unbuilt)
        reason = f"{what} could not be tied to a column of any table"
        return [Fact("count", f"{what}: cannot be determined", None, "", (), reason,
                     f"The condition {what} cannot be determined: it could not be tied to a column of any table, "
                     f"so no number is given for the part.")]
    facts: list[Fact] = []
    for scenario in scenarios:
        if kind == "count_share":
            facts += _count_share(ts, scenario, short)
        elif kind == "two_ways":
            facts += _two_ways(ts, scenario, short, long)
        elif kind == "sum":
            facts += _sum(ts, scenario, short, long, part, guide, settings, top, moved)
        else:
            facts += _threshold(ts, scenario, short)
    return _name_units(list(dict.fromkeys(facts + cannot)), short, top)[:settings.max_facts]
