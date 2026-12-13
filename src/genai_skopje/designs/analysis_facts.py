"""The facts of the kinds `compare`, `extremes`, `arithmetic` and `ranking`.

Each function takes the design, the part (`entities.Part`: its mentions `part.m`, the decimals `part.decimals`) and the
words, and gives the facts the part asks for, the one that answers first (with `Fact.keys`: up to four values written
literally as in the sentence). A fact says in own words what it is with the catalogue description of a coded variable
(`render.label`) and the value, cites the rows it comes from (`load.row_ref`, `load.cell_place`, `load.header_ref`), never
raises for a missing variable or row (the fact is left out) and never computes in the model.

- compare: one variable at two values with the other conditions fixed. First fact: per named response the mean (the value
  of a one-row group, at native precision) in each group with the counts, the difference second - first and the percent
  change relative to the first; keys: the two means (values) and the percent change of the first response, then the
  percent change of the second response, else the difference. Second fact: the other features that vary and the values
  the groups have in common ("in common: none").
- extremes: the rows that meet the conditions, the settings of the varied variable (the named feature that has no
  condition, else the features that still vary); for each asked response or defined score the minimum and the maximum
  with every setting where they occur (ties), the spread, and the values by setting. With two or more responses the first
  fact gives the minimum (maximum when a word of largest is in the part) of each; keys: the values, then the settings.
- arithmetic: identities (rows over the tolerance: "k of N" and the largest deviation); values of expressions on named rows
  (100*A/B, the difference A - (B + C), the quotient A/B) and of defined scores; rows where one named variable is larger
  (smaller) than another, count and percent; the total of named variables.
- ranking: the rows that satisfy comparators with the best by the remaining response; the Pareto set of two responses (not
  over `max_pair_rows` rows); for two named rows the weight at which `a*R1 + (1 - a)*R2` ties, and the row that is lower
  below and above it.

The operation of arithmetic and the direction of extremes and ranking come from the general words of words.toml.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import zip_longest
from math import fsum

from genai_skopje.designs.entities import (Definition, Expression, Part, _expression, _tokens, cue, mean_variables,
                                           normalise, stems_of, variable_spans)
from genai_skopje.designs.load import FEATURE, TARGET, Design, Row, Table, cell_place, header_ref, row_ref
from genai_skopje.designs.render import decimals_of, difference, fact, fixed, label, native, plural
from genai_skopje.designs.rows import select, value_of
from genai_skopje.designs.words import Words
from genai_skopje.gtfs.facts import Fact, RowRef

_EPS = 1e-12
_TIE = 1e-9
_OPERATOR_WORDS = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}


# ------------------------------------------------------------------------------------------------ helpers


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def _shown(table: Table, row: Row, name: str) -> str:
    """The cell as stored (a workbook number at its shortest exact text, a CSV value as written)."""
    index = table.index(name)
    return "" if index is None else row.texts[index]


def _lookup(table: Table, row: Row) -> Callable[[str], float | None]:
    return lambda name: value_of(table, row, name)


def _interleave(groups: Sequence[Sequence[RowRef]], limit: int) -> list[RowRef]:
    out: list[RowRef] = []
    for batch in zip_longest(*groups):
        for item in batch:
            if item is not None and item not in out:
                out.append(item)
    return out[:limit]


def _rows_text(rows: Sequence[Row], w: Words) -> str:
    numbers = [str(row.number) for row in rows]
    more = f" and {len(numbers) - w.max_listed_rows} more" if len(numbers) > w.max_listed_rows else ""
    return f"{'row' if len(rows) == 1 else 'rows'} {', '.join(numbers[:w.max_listed_rows])}{more}"


def _conditions_text(conditions: Sequence) -> str:
    return " and ".join(f"{item.variable} = {item.text}" for item in conditions)


def _of_role(design: Design, part: Part, role: str, skip: Sequence[str] = ()) -> list[str]:
    """The variables the part names that are columns of the table and have the role, in order of mention."""
    table = design.primary
    return [name for name in part.m.variables if name in table.columns and name not in skip
            and design.catalogue.role_of(name) == role]


def _percent_change(first: Decimal, second: Decimal, decimals: int) -> str:
    if first == 0:
        return "not defined (the first value is 0)"
    return f"{fixed((second - first) * 100 / first, decimals)}%"


def _small(value: float, decimals: int) -> str:
    """A deviation: rounded to the decimals, or in significant digits when that would show only zeros."""
    if value == 0:
        return "0"
    text = fixed(value, decimals)
    return text if text.strip("0.") else f"{value:.3g}"


def _cited(table: Table, rows: Sequence[Row], w: Words) -> list[RowRef]:
    return [row_ref(table, row) for row in rows[:w.max_row_refs]]


# ------------------------------------------------------------------------------------------------ compare


def _group_value(table: Table, rows: Sequence[Row], name: str, decimals: int) -> tuple[str, Decimal, bool] | None:
    """(text, number, one row) of a response in a group: the native value of a one-row group, else the mean."""
    index = table.index(name)
    rows = [row for row in rows if row.values[index] is not None]
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0].texts[index], _dec(rows[0].values[index]), True
    mean = sum((_dec(row.values[index]) for row in rows), Decimal(0)) / len(rows)
    return fixed(mean, decimals), mean, False


def _values_text(values: Sequence[float]) -> str:
    return ", ".join(native(item) for item in values) if values else "none"


def _varying(design: Design, table: Table, part: Part, pair_name: str, groups: Sequence[Sequence[Row]]) -> tuple[list, list]:
    """(the features that vary within or between the groups, the features that have one value in both groups)."""
    skip = {pair_name, *(item.variable for item in part.m.conditions)}
    varying, same = [], []
    for name in design.roles(FEATURE):
        if name in skip:
            continue
        index = table.index(name)
        sets = [{row.values[index] for row in rows if row.values[index] is not None} for rows in groups]
        union = set().union(*sets)
        if len(union) > 1:
            varying.append((name, sets))
        elif union:
            same.append((name, next(iter(union))))
    return varying, same


def compare(design: Design, part: Part, w: Words) -> list[Fact]:
    """One variable at two values (`part.m.pairs`) with the other conditions fixed (`part.m.fixed()`): per group the
    rows, the count, the mean of each named target; the values of every other varying variable and those in common;
    the difference and the percent change relative to the first value."""
    table, m = design.primary, part.m
    pair = next((item for item in m.pairs if item.variable in table.columns), None)
    if pair is None:
        return []
    fixed_conditions = m.fixed()
    base = select(table, fixed_conditions)
    index = table.index(pair.variable)
    groups = [[row for row in base if row.values[index] == value] for value in (pair.first, pair.second)]
    if not any(groups):
        return []
    names = [f"{pair.variable} = {pair.first_text}", f"{pair.variable} = {pair.second_text}"]
    head = f"With {_conditions_text(fixed_conditions)} fixed, " if fixed_conditions else ""
    counts = f"{names[0]} has {plural(len(groups[0]), 'row')} and {names[1]} has {plural(len(groups[1]), 'row')}"
    refs = _interleave([_cited(table, rows, w) for rows in groups], w.max_row_refs)
    if not all(groups):
        return [fact("compare counts", f"{head}{label(design.catalogue, pair.variable)}: {counts}, so there is nothing to compare.",
                     refs, (str(len(groups[0])), str(len(groups[1]))))]
    targets = _of_role(design, part, TARGET, [pair.variable]) or [name for name in design.roles(TARGET) if name != pair.variable]
    clauses, keys, change_keys, difference_keys = [], [], [], []
    cells: list[RowRef] = []
    for name in targets[:w.max_listed_variables]:
        values = [_group_value(table, rows, name, part.decimals) for rows in groups]
        if None in values:
            continue
        (first_text, first, first_single), (second_text, second, second_single) = values
        if first_single and second_single:
            gap = difference(second_text, first_text, part.asked_decimals)
        else:
            gap = fixed(second - first, part.decimals)
        change = _percent_change(first, second, part.decimals)
        word = ("value" if first_single else "mean", "value" if second_single else "mean")
        clauses.append(f"{label(design.catalogue, name)} has {word[0]} {first_text} at {names[0]} and {word[1]} "
                       f"{second_text} at {names[1]} (second minus first: {gap}, change relative to the first: {change})")
        if not keys:
            keys.extend((first_text, second_text))
        change_keys.append(change)
        difference_keys.append(gap)
        column = table.index(name)
        for rows, single in zip(groups, (first_single, second_single)):
            if single:
                cells.extend(cell_place(table, row, column) for row in rows if row.values[column] is not None)
    if not clauses:
        return [fact("compare counts", f"{head}{counts}, and none of the named responses has a value in both.", refs,
                     (str(len(groups[0])), str(len(groups[1]))))]
    if cue(part.text, stems_of(part.text), w.group_count_words):
        counted = [plural(len(rows), "row") for rows in groups]
        keys = ([keys[0], keys[1], counted[0]] if counted[0] == counted[1]
                else [keys[0], counted[0], keys[1], counted[1]])
    else:
        keys.append(change_keys[0])
        keys.append(change_keys[1] if len(change_keys) > 1 else difference_keys[0])
    def takes(name: str, sets: Sequence[set]) -> str:
        where = " and ".join(f"{_values_text(sorted(found))} at {group}" for found, group in zip(sets, names))
        return f"{label(design.catalogue, name)} takes {where} (in common: {_values_text(sorted(sets[0] & sets[1]))})"

    skip = {pair.variable, *(item.variable for item in m.conditions)}
    for name in _of_role(design, part, FEATURE, list(skip)):
        column = table.index(name)
        clauses.append(takes(name, [{row.values[column] for row in rows if row.values[column] is not None}
                                    for rows in groups]))
    out = [fact("compare means", f"{head}{counts}: {'; '.join(clauses)}.", _interleave([cells, refs], w.max_row_refs), keys)]
    varying, same = _varying(design, table, part, pair.variable, groups)
    parts = [takes(name, sets) for name, sets in varying]
    if same:
        parts.append("the same in both groups: " + ", ".join(f"{name} = {native(value)}" for name, value in same))
    if parts:
        out.append(fact("compare other variables", f"{head}other settings in the two groups: {'; '.join(parts)}.", refs))
    return out


# ------------------------------------------------------------------------------------------------ extremes


@dataclass(frozen=True)
class _Metric:
    """A response (a column) or a score defined in the question."""
    label: str
    name: str | None = None
    definition: Definition | None = None

    def value(self, table: Table, row: Row) -> float | None:
        if self.definition is not None:
            return self.definition.expression.value(_lookup(table, row))
        return value_of(table, row, self.name)

    def text(self, table: Table, row: Row, value: float, decimals: int) -> str:
        return fixed(value, decimals) if self.definition is not None else _shown(table, row, self.name)

    def place(self, table: Table, row: Row) -> RowRef:
        return row_ref(table, row) if self.name is None else cell_place(table, row, table.index(self.name))


def _metrics(design: Design, part: Part, w: Words) -> list[_Metric]:
    m = part.m
    conditioned = {item.variable for item in (*m.conditions, *m.comparators)}
    defined = {name for item in m.definitions for name in item.expression.variables}
    out = [_Metric(label(design.catalogue, name), name)
           for name in _of_role(design, part, TARGET) if name not in conditioned | defined]
    out.extend(_Metric(f"{item.name} (defined as {item.expression.source})", definition=item) for item in m.definitions)
    return out[:w.max_listed_variables]


def _varied(design: Design, part: Part, rows: Sequence[Row]) -> list[str]:
    """The variable(s) whose settings are compared: the feature named without a condition, else the features that still
    vary in the rows."""
    table, m = design.primary, part.m
    conditioned = {item.variable for item in m.conditions}
    named = [name for name in _of_role(design, part, FEATURE) if name not in conditioned]
    if named:
        return named[:1]
    return [name for name in design.roles(FEATURE) if name not in conditioned and len(
        {row.values[table.index(name)] for row in rows if row.values[table.index(name)] is not None}) > 1]


@dataclass(frozen=True)
class _Extreme:
    value: str
    rows: tuple[Row, ...]
    settings: str  # "F1 = 0, 10" (the text the sentence uses)
    keys: str  # "0, 10"


def _setting(table: Table, row: Row, varied: Sequence[str]) -> tuple[str, ...]:
    return tuple(_shown(table, row, name) for name in varied)


def _settings_text(varied: Sequence[str], found: Sequence[tuple[str, ...]]) -> tuple[str, str]:
    """(the settings with the variable names, the values alone) for settings as tuples of the varied variables' values."""
    if not varied:
        return "", ""
    if len(varied) == 1:
        values = ", ".join(item[0] for item in found)
        return f"{varied[0]} = {values}", values
    text = " and ".join("(" + ", ".join(f"{name} = {value}" for name, value in zip(varied, item)) + ")" for item in found)
    return text, text


def _order(item: tuple[str, ...]) -> list[float]:
    return [float(value.replace(",", ".")) for value in item]


def _extreme(table: Table, metric: _Metric, scored: Sequence[tuple[Row, float]], varied: Sequence[str], smallest: bool,
             decimals: int, limit: int) -> _Extreme:
    target = (min if smallest else max)(value for _, value in scored)
    slack = 0.0 if metric.definition is None else _TIE * max(1.0, abs(target))
    rows = tuple(row for row, value in scored if abs(value - target) <= slack)
    found = sorted({_setting(table, row, varied) for row in rows}, key=_order)
    extra = f" and {len(found) - limit} more" if len(found) > limit else ""
    text, keys = _settings_text(varied, found[:limit])
    text, keys = text + (extra if text else ""), keys + (extra if keys else "")
    return _Extreme(metric.text(table, rows[0], target, decimals), rows, text, text if keys else "")


def _spread(metric: _Metric, low: _Extreme, high: _Extreme, scored: Sequence[tuple[Row, float]], part: Part) -> str:
    if metric.definition is not None:
        return fixed(_dec(max(v for _, v in scored)) - _dec(min(v for _, v in scored)), part.decimals)
    return difference(high.value, low.value, part.asked_decimals)


def _by_setting(table: Table, metric: _Metric, scored: Sequence[tuple[Row, float]], varied: Sequence[str], decimals: int,
                w: Words) -> str:
    groups: dict[tuple[str, ...], list[str]] = {}
    for row, value in scored:
        groups.setdefault(_setting(table, row, varied), []).append(metric.text(table, row, value, decimals))
    items = [f"{_settings_text(varied, [setting])[0]}: {', '.join(groups[setting])}" for setting in sorted(groups, key=_order)]
    extra = f"; and {len(items) - w.list_limit} more" if len(items) > w.list_limit else ""
    return "; ".join(items[:w.list_limit]) + extra


def extremes(design: Design, part: Part, w: Words) -> list[Fact]:
    """Within the rows that match the conditions, across the settings of the remaining variable: the minimum and the
    maximum of each asked response or defined score (`part.m.definitions`) with the setting(s), all ties, the spread."""
    table, m = design.primary, part.m
    metrics = _metrics(design, part, w)
    rows = select(table, m.fixed())
    if not metrics or not rows:
        return []
    varied = _varied(design, part, rows)
    stems = stems_of(part.text)
    wants_max = cue(part.text, stems, w.max_words)
    wants_min = cue(part.text, stems, w.min_words)
    largest_first = wants_max and not wants_min
    spread_asked = cue(part.text, stems, w.spread_words)
    head = f"Among the {len(rows)} rows" + (f" with {_conditions_text(m.fixed())}" if m.fixed() else "")
    if len(varied) > 2:
        varied = []  # many settings vary and none is named: the extremes are of the rows, with no list by setting
        over = "across all rows"
    else:
        over = (f"across the settings of {', '.join(label(design.catalogue, name) for name in varied)}" if varied
                else "in one setting")
    per_metric = []
    for metric in metrics:
        scored = [(row, value) for row in rows if (value := metric.value(table, row)) is not None]
        if not scored:
            continue
        low = _extreme(table, metric, scored, varied, True, part.decimals, w.max_listed_rows)
        high = _extreme(table, metric, scored, varied, False, part.decimals, w.max_listed_rows)
        per_metric.append((metric, scored, low, high, _spread(metric, low, high, scored, part)))
    if not per_metric:
        return []
    out: list[Fact] = []

    def at(ext: _Extreme) -> str:
        return f" at {ext.settings}" if ext.settings else ""

    if len(per_metric) > 1:
        picks = [(item[0], item[3] if largest_first else item[2]) for item in per_metric]
        word = "largest" if largest_first else "smallest"
        parts = [f"{metric.label} {ext.value}{at(ext)} ({_rows_text(ext.rows, w)})" if not ext.settings
                 else f"{metric.label} {ext.value} at {ext.settings}" for metric, ext in picks]
        keys = [ext.value for _, ext in picks] + [ext.keys for _, ext in picks if ext.keys]
        out.append(fact("extremes both", f"{head}, {over}, the {word} values are: {'; '.join(parts)}.",
                        _interleave([[metric.place(table, row) for row in ext.rows] for metric, ext in picks],
                                    w.max_row_refs), keys))
    for metric, scored, low, high, spread in per_metric:
        first, second = (high, low) if largest_first else (low, high)
        names = ("maximum", "minimum") if largest_first else ("minimum", "maximum")
        text = (f"{head}, {over}, {metric.label} has its {names[0]} {first.value}{at(first)} "
                f"({_rows_text(first.rows, w)}) and its {names[1]} {second.value}{at(second)} "
                f"({_rows_text(second.rows, w)}); the spread (maximum minus minimum) is {spread}.")
        keys = ([first.value, spread, second.value, first.keys] if spread_asked
                else [first.value, first.keys, second.value, second.keys])
        out.append(fact(f"extremes {metric.name or metric.label}", text,
                        _interleave([[metric.place(table, row) for row in first.rows],
                                     [metric.place(table, row) for row in second.rows]], w.max_row_refs),
                        [item for item in keys if item]))
    for metric, scored, *_ in per_metric if varied else ():
        listed = _by_setting(table, metric, scored, varied, part.decimals, w)
        out.append(fact(f"extremes list {metric.name or metric.label}", f"{metric.label} by setting: {listed}.",
                        _cited(table, [row for row, _ in scored], w)))
    return out


# ------------------------------------------------------------------------------------------------ arithmetic


def _operation(text: str, w: Words) -> tuple[str, int, int, int] | None:
    """The first word of an operation between two expressions in the text: (kind, start, end, where the left expression
    may start); for a ratio the words between "ratio of" and "to" are the left expression."""
    best = None
    for phrase in w.ratio_words:
        found = re.search(r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)(.*?)(?<!\w)to(?!\w)", text.lower())
        if found:
            best = ("ratio", found.end(1), found.end(), found.start(1))
    for kind, words in (("percent", w.percent_of_words), ("below", w.below_words), ("above", w.above_words)):
        for phrase in words:
            found = re.search(r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)", text.lower())
            if found and (best is None or found.start() < best[1] or (found.start() == best[1] and found.end() > best[2])):
                best = (kind, found.start(), found.end(), 0)
    return best


def _side(design: Design, segment: str, w: Words) -> Expression | None:
    """The expression of variables that starts at the first variable of a piece of the part."""
    text = normalise(segment)
    spans = variable_spans(design.catalogue, text, w)
    if not spans:
        return None
    for item in reversed(spans):
        text = text[:item.start] + item.name + text[item.end:]
    names = {item.name: item.name for item in design.catalogue.variables}
    tokens = _tokens(text[spans[0].start:], names)
    return _expression(tokens, names) if tokens else None


def _expression_text(design: Design, table: Table, row: Row, expression: Expression) -> str:
    if len(expression.variables) == 1 and expression.source == expression.variables[0]:
        return f"{label(design.catalogue, expression.variables[0])} ({_shown(table, row, expression.variables[0])})"
    values = ", ".join(f"{name} = {_shown(table, row, name)}" for name in expression.variables)
    return f"{expression.source} ({values})"


def _operation_facts(design: Design, part: Part, w: Words, rows: Sequence[Row]) -> list[Fact]:
    table = design.primary
    text = normalise(part.text)
    found = _operation(text, w)
    if found is None or not rows:
        return []
    kind, start, end, begin = found
    left, right = _side(design, text[begin:start], w), _side(design, text[end:], w)
    if left is None or right is None:
        return []
    out, results = [], []
    for row in rows:
        x, y = left.value(_lookup(table, row)), right.value(_lookup(table, row))
        if x is None or y is None or (kind in ("percent", "ratio") and y == 0):
            continue
        if kind == "ratio":
            result = fixed(x / y, part.decimals)
            sentence = (f"On row {row.number}, {_expression_text(design, table, row, left)} divided by "
                        f"{_expression_text(design, table, row, right)} is {result}.")
        elif kind == "percent":
            result = f"{fixed(100 * x / y, part.decimals)}%"
            sentence = (f"On row {row.number}, {_expression_text(design, table, row, left)} is {result} of "
                        f"{_expression_text(design, table, row, right)}.")
        else:
            result = fixed((y - x) if kind == "below" else (x - y), part.decimals)
            sentence = (f"On row {row.number}, {_expression_text(design, table, row, left)} lies {result} "
                        f"{'below' if kind == 'below' else 'above'} {_expression_text(design, table, row, right)}, "
                        f"the difference taken as {'second minus first' if kind == 'below' else 'first minus second'}.")
        results.append(result)
        out.append(fact(f"arithmetic row {row.number}", sentence, [row_ref(table, row)], (result, f"row {row.number}")))
    if len(out) > 1:
        out[0] = fact(out[0].name, out[0].sentence, out[0].refs, results[:4])
    return out


def _definition_facts(design: Design, part: Part, w: Words, rows: Sequence[Row]) -> list[Fact]:
    table = design.primary
    out = []
    for item in part.m.definitions:
        results = []
        for row in rows:
            value = item.expression.value(_lookup(table, row))
            if value is not None:
                results.append((row, fixed(value, part.decimals)))
        if not results:
            continue
        text = "; ".join(f"on row {row.number} it is {result}" for row, result in results[:w.max_listed_rows])
        out.append(fact(f"arithmetic definition {item.name}",
                        f"The score {item.name}, defined as {item.expression.source}: {text}.",
                        [row_ref(table, row) for row, _ in results], [result for _, result in results][:4]))
    return out


def _identity_facts(design: Design, part: Part, w: Words) -> list[Fact]:
    table, m = design.primary, part.m
    rows = select(table, m.fixed())
    tolerance = m.tolerance if m.tolerance is not None else 10.0 ** -w.default_tolerance_digits
    shown = m.tolerance_text if m.tolerance is not None else f"{tolerance:g}"
    out = []
    for item in m.identities:
        deviations = []
        for row in rows:
            left, right = value_of(table, row, item.variable), item.expression.value(_lookup(table, row))
            if left is not None and right is not None:
                deviations.append((row, abs(left - right), left))
        if not deviations:
            continue
        violating = [row for row, deviation, left in deviations if deviation > tolerance + _EPS * max(1.0, abs(left))]
        worst = max(deviations, key=lambda entry: entry[1])
        count = f"{len(violating)} of {len(deviations)}"
        sentence = (f"The identity {item.variable} = {item.expression.source} ({label(design.catalogue, item.variable)} against "
                    f"the expression) is violated by more than {shown} in {count} rows; the largest deviation is "
                    f"{_small(worst[1], part.decimals)}, on row {worst[0].number}.")
        out.append(fact(f"arithmetic identity {item.variable}", sentence, _cited(table, violating or [worst[0]], w),
                        (count, _small(worst[1], part.decimals))))
    return out


def _count_fact(design: Design, part: Part, w: Words) -> Fact | None:
    table, m = design.primary, part.m
    stems = stems_of(part.text)
    conditioned = {item.variable for item in m.conditions}
    names = [name for name in m.variables if name in table.columns and name not in conditioned][:2]
    smaller, larger = cue(part.text, stems, w.below_words), cue(part.text, stems, w.above_words)
    if len(names) < 2 or not (smaller or larger):
        return None
    first, second = names
    both = [row for row in select(table, m.fixed())
            if value_of(table, row, first) is not None and value_of(table, row, second) is not None]
    if not both:
        return None
    below = smaller and not larger
    hits = [row for row in both if (value_of(table, row, first) < value_of(table, row, second)) == below
            and value_of(table, row, first) != value_of(table, row, second)]
    equal = sum(value_of(table, row, first) == value_of(table, row, second) for row in both)
    pct = f"{fixed(Decimal(len(hits)) * 100 / len(both), part.decimals)}%"
    count = f"{len(hits)} of {len(both)}"
    scope = f" (rows with {_conditions_text(m.fixed())})" if m.fixed() else ""
    sentence = (f"{label(design.catalogue, first)} is {'smaller' if below else 'larger'} than "
                f"{label(design.catalogue, second)} in {count} rows{scope}, which is {pct} of the rows; they are equal in {equal}.")
    return fact("arithmetic count", sentence, _cited(table, hits, w) or [header_ref(table)], (count, pct))


def _total_fact(design: Design, part: Part, w: Words) -> Fact | None:
    table, m = design.primary, part.m
    rows = select(table, m.fixed())
    parts, keys, cited = [], [], []
    conditioned = {item.variable for item in m.conditions}
    for name in [name for name in m.variables if name in table.columns and name not in conditioned][:w.max_listed_variables]:
        index = table.index(name)
        have = [row for row in rows if row.values[index] is not None]
        if not have:
            continue
        exact_sum = sum((_dec(row.values[index]) for row in have), Decimal(0))
        total = fixed(exact_sum, part.decimals)
        exact = fixed(exact_sum, max(decimals_of(row.texts[index]) for row in have))
        shown = total if exact == total else f"{total} (exact {exact})"
        parts.append(f"{label(design.catalogue, name)} is {shown} over {plural(len(have), 'row')}")
        keys.append(total)
        cited.extend(cell_place(table, row, index) for row in have[:2])
    for item in m.definitions:
        values = [value for row in rows if (value := item.expression.value(_lookup(table, row))) is not None]
        if values:
            total = fixed(_dec(fsum(values)), part.decimals)
            parts.append(f"{item.name} (defined as {item.expression.source}) is {total} over {plural(len(values), 'row')}")
            keys.append(total)
    if not parts:
        return None
    scope = f" among the rows with {_conditions_text(m.fixed())}" if m.fixed() else ""
    return fact("arithmetic total", f"The total{scope}: {'; '.join(parts)}.", cited[:w.max_row_refs] or [header_ref(table)], keys)


def mean_names(design: Design, part: Part, w: Words) -> list[str]:
    """The variables whose mean the part asks: a word of a mean directly in front of a response, or of a setting that
    the part conditions other settings of; never the verb "means"."""
    m, table = part.m, design.primary
    conditioned = {item.variable for item in (*m.conditions, *m.comparators)}
    return [name for name in mean_variables(design, part.text, w) if name in table.columns and name not in conditioned
            and (design.catalogue.role_of(name) == TARGET or bool(m.conditions))]


def _mean_fact(design: Design, part: Part, w: Words) -> Fact | None:
    """The mean of each named variable over the rows that meet the conditions, rounded to the decimals."""
    table, m = design.primary, part.m
    rows = select(table, m.fixed())
    parts, keys, cited = [], [], []
    for name in mean_names(design, part, w)[:w.max_listed_variables]:
        index = table.index(name)
        have = [row for row in rows if row.values[index] is not None]
        if not have:
            continue
        mean = sum((_dec(row.values[index]) for row in have), Decimal(0)) / len(have)
        shown = fixed(mean, part.decimals)
        parts.append(f"the mean of {label(design.catalogue, name)} over the {plural(len(have), 'row')}"
                     f"{' with ' + _conditions_text(m.fixed()) if m.fixed() else ''} is {shown}")
        keys.append(shown)
        cited.extend(cell_place(table, row, index) for row in have[:2])
    if not parts:
        return None
    return fact("arithmetic mean", f"{'; '.join(parts)[:1].upper()}{'; '.join(parts)[1:]}.", cited[:w.max_row_refs] or [header_ref(table)], keys)


def _count_rows_fact(design: Design, part: Part, w: Words) -> Fact | None:
    table, m = design.primary, part.m
    named = {item.variable for item in m.conditions}
    if not m.conditions or m.pairs or not all(name in named for name in m.variables):
        return None
    ok = select(table, m.fixed())
    count = f"{len(ok)} of {len(table.rows)}"
    return fact("arithmetic count rows", f"{count} rows have {_conditions_text(m.fixed())}.",
                _cited(table, ok, w) or [header_ref(table)], (count,))


def _row_values_facts(design: Design, part: Part, w: Words, rows: Sequence[Row]) -> list[Fact]:
    table = design.primary
    names = [name for name in part.m.variables if name in table.columns][:w.max_listed_variables]
    out = []
    for row in rows if names else ():
        values = ", ".join(f"{name} = {_shown(table, row, name)}" for name in names)
        extra = ""
        if len(names) == 2 and all(value_of(table, row, name) is not None for name in names):
            extra = (f"; {names[0]} minus {names[1]} is "
                     f"{difference(_shown(table, row, names[0]), _shown(table, row, names[1]), part.asked_decimals)}")
        out.append(fact(f"arithmetic values row {row.number}", f"On row {row.number}: {values}{extra}.",
                        [row_ref(table, row)], [_shown(table, row, name) for name in names][:4]))
    return out


def arithmetic(design: Design, part: Part, w: Words) -> list[Fact]:
    """On a named row (`part.m.rows`): expressions of its variables; across all rows: rows where one response is larger
    than another, identity checks (`part.m.identities`, `part.m.tolerance`), the total of a column."""
    table, m = design.primary, part.m
    stems = stems_of(part.text)
    out = _identity_facts(design, part, w)
    named = [row for number in m.rows for row in table.rows if row.number == number]
    if named:
        operations = _operation_facts(design, part, w, named)
        definitions = _definition_facts(design, part, w, named)
        values = [] if operations or definitions else _row_values_facts(design, part, w, named)
        out.extend(operations + definitions + values)
    elif not out:
        mean = _mean_fact(design, part, w) if not m.pairs else None
        out.extend(item for item in (mean, _count_rows_fact(design, part, w)) if item)
        total = _total_fact(design, part, w) if cue(part.text, stems, w.sum_words) else None
        counted = _count_fact(design, part, w)
        counts_first = cue(part.text, stems, (*w.below_words, *w.above_words))
        out.extend(item for item in ((counted, total) if counts_first else (total, counted)) if item)
    return out


# ------------------------------------------------------------------------------------------------ ranking


def _constraint_text(design: Design, item) -> str:
    return f"{label(design.catalogue, item.variable)} {_OPERATOR_WORDS[item.op]} {item.text}"


def _constraint_fact(design: Design, part: Part, w: Words) -> Fact | None:
    table, m = design.primary, part.m
    if not m.comparators:
        return None
    base = select(table, m.fixed())
    ok = select(table, [*m.fixed(), *m.comparators])
    constrained = {item.variable for item in m.comparators}
    stems = stems_of(part.text)
    largest = cue(part.text, stems, w.max_words) and not cue(part.text, stems, w.min_words)
    named = _of_role(design, part, TARGET)
    free = [name for name in named if name not in constrained]
    candidates = free or ([name for name in design.roles(TARGET) if name not in constrained] or named[-1:]
                          if cue(part.text, stems, w.extreme_words) else [])
    best = candidates[0] if candidates else None
    rule = " and ".join(_constraint_text(design, item) for item in m.comparators)
    head = f"{len(ok)} of {len(base)} rows satisfy {rule}"
    if not ok or best is None:
        return fact("ranking constraints", f"{head}.", _cited(table, ok, w) or [header_ref(table)], (str(len(ok)),))
    index = table.index(best)
    have = [row for row in ok if row.values[index] is not None]
    if not have:
        return fact("ranking constraints", f"{head}; none has a value of {label(design.catalogue, best)}.",
                    _cited(table, ok, w), (str(len(ok)),))
    target = (max if largest else min)(row.values[index] for row in have)
    winners = [row for row in have if row.values[index] == target]
    other = [item.variable for item in m.comparators if item.variable != best and item.variable in table.columns][:1]

    def pair_text(row: Row) -> str:
        return ", ".join(f"{name} = {_shown(table, row, name)}" for name in (best, *other))

    listed = " and ".join(f"row {row.number} ({pair_text(row)})" for row in winners[:w.max_listed_rows])
    tie = f" (a tie of {len(winners)} rows)" if len(winners) > 1 else ""
    sentence = (f"{head}; among them the {'largest' if largest else 'smallest'} {label(design.catalogue, best)} is "
                f"{_shown(table, winners[0], best)}, reached by {listed}{tie}.")
    keys = [str(len(ok)), f"row {winners[0].number}", _shown(table, winners[0], best)]
    keys.extend(_shown(table, winners[0], name) for name in other)
    refs = _interleave([[row_ref(table, row) for row in winners], _cited(table, ok, w)], w.max_row_refs)
    return fact("ranking constraints", sentence, refs, keys)


def _pareto_rows(points: Sequence[tuple[Row, float, float]]) -> list[tuple[Row, float, float]]:
    """The points that no other point beats in both values and strictly in one (both values to be small)."""
    ordered = sorted(points, key=lambda item: (item[1], item[2]))
    kept, best_before, index = [], float("inf"), 0
    while index < len(ordered):
        end = index
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        lowest = ordered[index][2]
        kept.extend(point for point in ordered[index:end] if point[2] == lowest and lowest < best_before)
        best_before = min(best_before, lowest)
        index = end
    return sorted(kept, key=lambda item: item[0].number)


def _pareto_fact(design: Design, part: Part, w: Words) -> Fact | None:
    table, m = design.primary, part.m
    names = _of_role(design, part, TARGET)[:2]
    stems = stems_of(part.text)
    if len(names) < 2 or not cue(part.text, stems, w.pareto_words) or len(table.rows) > w.max_pair_rows:
        return None
    maximise = cue(part.text, stems, w.max_words) and not cue(part.text, stems, w.min_words)
    sign = -1.0 if maximise else 1.0
    first, second = table.index(names[0]), table.index(names[1])
    points = [(row, sign * row.values[first], sign * row.values[second]) for row in select(table, [*m.fixed(), *m.comparators])
              if row.values[first] is not None and row.values[second] is not None]
    if not points:
        return None
    kept = _pareto_rows(points)
    listed = "; ".join(f"row {row.number} ({_shown(table, row, names[0])}, {_shown(table, row, names[1])})"
                       for row, _, _ in kept[:w.max_listed_rows])
    extra = f"; and {len(kept) - w.max_listed_rows} more" if len(kept) > w.max_listed_rows else ""
    sentence = (f"{len(kept)} of {plural(len(points), 'row')} are not dominated when {'maximising' if maximise else 'minimising'} "
                f"both {label(design.catalogue, names[0])} and {label(design.catalogue, names[1])}: {listed}{extra}.")
    keys = [str(len(kept)), *(f"row {row.number}" for row, _, _ in kept[:3])]
    return fact("ranking pareto", sentence, [row_ref(table, row) for row, _, _ in kept[:w.max_row_refs]], keys)


def _fraction(value: float) -> Fraction:
    return Fraction(_dec(value))


def _weighted_fact(design: Design, part: Part, w: Words) -> Fact | None:
    table, m = design.primary, part.m
    if not m.weighted:
        return None
    score = m.weighted[0]
    rows = [row for number in m.rows for row in table.rows if row.number == number][:2]
    if len(rows) < 2 or table.index(score.first) is None or table.index(score.second) is None:
        return None
    a, b = rows
    values = [(value_of(table, row, score.first), value_of(table, row, score.second)) for row in rows]
    if None in (*values[0], *values[1]):
        return None
    (first_a, second_a), (first_b, second_b) = values
    delta_first, delta_second = _fraction(first_a) - _fraction(first_b), _fraction(second_a) - _fraction(second_b)
    names = (label(design.catalogue, score.first), label(design.catalogue, score.second))
    cells = (f"row {a.number} has {score.first} = {_shown(table, a, score.first)} and {score.second} = "
             f"{_shown(table, a, score.second)}; row {b.number} has {score.first} = {_shown(table, b, score.first)} and "
             f"{score.second} = {_shown(table, b, score.second)}")
    form = f"{score.symbol}*{score.first} + (1 - {score.symbol})*{score.second}"
    pair = f"rows {a.number} and {b.number}"
    refs = [row_ref(table, a), row_ref(table, b)]
    if delta_first == delta_second:
        if delta_first == 0:
            return fact("ranking weighted", f"The score {form} of {pair} is identical at every weight from 0 to 1, since "
                                           f"both rows have the same {names[0]} and {names[1]} ({cells}).", refs,
                        (f"row {a.number}", f"row {b.number}"))
        gap = difference(_shown(table, a, score.second), _shown(table, b, score.second), part.asked_decimals)
        lower = a if delta_second < 0 else b
        return fact("ranking weighted", f"The score {form} of {pair} never ties for a weight from 0 to 1: row {a.number} "
                                       f"minus row {b.number} is {gap} at every weight, so row {lower.number} is lower "
                                       f"throughout ({cells}).", refs, (gap, f"row {lower.number}"))
    tie = delta_second / (delta_second - delta_first)
    if not 0 <= tie <= 1:
        at_zero = difference(_shown(table, a, score.second), _shown(table, b, score.second), part.asked_decimals)
        at_one = difference(_shown(table, a, score.first), _shown(table, b, score.first), part.asked_decimals)
        lower = a if delta_second < 0 else b
        return fact("ranking weighted", f"The score {form} of {pair} never ties for a weight from 0 to 1: row {a.number} "
                                       f"minus row {b.number} is {at_zero} at weight 0 and {at_one} at weight 1, so row "
                                       f"{lower.number} is lower throughout ({cells}).", refs,
                    (at_zero, at_one, f"row {lower.number}"))
    shown_tie = fixed(Decimal(tie.numerator) / Decimal(tie.denominator), part.decimals)

    def lower_at(weight: Fraction) -> Row:
        return a if delta_second + weight * (delta_first - delta_second) < 0 else b

    below = lower_at(tie / 2) if tie > 0 else None
    above = lower_at((tie + 1) / 2) if tie < 1 else None

    def side(row: Row | None, word: str) -> str:
        return f"{word} it row {row.number} is lower" if row else f"{word} it no weight is left between 0 and 1"

    sentence = (f"The score {form} of {pair} ties at weight {shown_tie} ({names[0]} carries the weight; {cells}); "
                f"{side(below, 'below')}, {side(above, 'above')}.")
    return fact("ranking weighted", sentence, refs, [shown_tie, *(f"row {row.number}" for row in (below, above) if row)])


def ranking(design: Design, part: Part, w: Words) -> list[Fact]:
    """Constraints on responses (`part.m.comparators`): the rows that satisfy and the best by the other response; the
    Pareto set of two responses (at most `w.max_pair_rows` rows); the weight where two rows tie (`part.m.weighted`)."""
    ordered = [_weighted_fact(design, part, w), _pareto_fact(design, part, w), _constraint_fact(design, part, w)]
    return [item for item in ordered if item]
