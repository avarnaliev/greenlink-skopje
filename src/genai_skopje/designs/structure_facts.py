"""The `structure` kind: the structure of the design. The distinct values of a named variable (with their row counts); the
distinct combinations of a set of variables and how many of the possible product occur; the values of one variable that
occur only with one value of another, the distinct values of one variable per value of another and the reverse; and the
grouping by a set of variables (named, a span "F1 to F4", or every feature except some) with the number of groups, their
sizes and the coverage of the varied variable. Conditions of the part (`NAME = value`) select the rows first."""

from collections import Counter
from collections.abc import Sequence
from itertools import permutations, product
from math import prod

from genai_skopje.designs.entities import Part, cue, stems_of
from genai_skopje.designs.load import FEATURE, Design, Row, Table, row_ref
from genai_skopje.designs.render import fact, label, listing, native, plural
from genai_skopje.designs.rows import distinct, group_by, select
from genai_skopje.designs.words import Words
from genai_skopje.gtfs.facts import Fact

_CITED = 4


def _first_text(table: Table, rows: Sequence[Row], name: str) -> dict[float, tuple[str, Row]]:
    """For each value of a variable the text of its first appearance and that row."""
    index = table.index(name)
    found: dict[float, tuple[str, Row]] = {}
    for row in rows:
        value = row.values[index]
        if value is not None and value not in found:
            found[value] = (row.texts[index], row)
    return found


def conditions_of(part: Part) -> tuple:
    """The conditions that select rows: those of the part when at least one named variable has none of its own (the
    variable analysed is another one); else they are claims about the values (`A = 0 occurs only with B = 0`) and select
    nothing."""
    fixed = part.m.fixed()
    conditioned = {item.variable for item in fixed}
    return fixed if any(name not in conditioned for name in part.m.variables) else ()


def _filter(part: Part, rows: Sequence[Row]) -> str:
    fixed = conditions_of(part)
    if not fixed:
        return ""
    return f" among the {len(rows)} rows with {', '.join(f'{item.variable} = {item.text}' for item in fixed)}"


def distinct_values(design: Design, table: Table, rows: Sequence[Row], name: str, part: Part, w: Words) -> Fact | None:
    """The distinct values first, then their row counts: `1, 4, 6 (40 rows each)`, or `1 (40 rows), 4 (35 rows)`."""
    texts = _first_text(table, rows, name)
    if not texts:
        return None
    index = table.index(name)
    counts = Counter(row.values[index] for row in rows if row.values[index] is not None)
    ordered = sorted(texts)
    if len({counts[value] for value in ordered}) == 1:
        values = listing([texts[value][0] for value in ordered], w.list_limit)
        shown = f"{values} ({plural(counts[ordered[0]], 'row')} each)"
        key = ", ".join(texts[value][0] for value in ordered)
    else:
        shown = listing([f"{texts[value][0]} ({plural(counts[value], 'row')})" for value in ordered], w.list_limit)
        key = ", ".join(f"{texts[value][0]} ({plural(counts[value], 'row')})" for value in ordered)
    sentence = f"{label(design.catalogue, name)} takes {plural(len(texts), 'distinct value')}{_filter(part, rows)}: {shown}."
    refs = [row_ref(table, texts[value][1]) for value in ordered[:_CITED]]
    keys = (str(len(texts)), key) if len(ordered) <= w.list_limit else (str(len(texts)),)
    return fact(f"structure distinct {name}", sentence, refs, keys)


def _combination_text(names: Sequence[str], values: Sequence[float]) -> str:
    return ", ".join(f"{name} = {native(value)}" for name, value in zip(names, values))


def _only_with(table: Table, rows: Sequence[Row], first: str, second: str) -> list[str]:
    forward = _per(table, rows, first, second)
    shown_first, shown_second = _first_text(table, rows, first), _first_text(table, rows, second)
    return [f"{first} = {shown_first[value][0]} occurs only with {second} = {shown_second[next(iter(forward[value]))][0]}"
            for value in sorted(forward) if len(forward[value]) == 1]


def combinations(design: Design, table: Table, rows: Sequence[Row], names: Sequence[str], part: Part, w: Words
                 ) -> Fact | None:
    """The distinct combinations that occur out of the possible product; for two variables ("pairs") the values of each
    that occur with only one value of the other follow in the same sentence."""
    if len(names) < 2:
        return None
    levels = [distinct(table, rows, name) for name in names]
    possible = prod(len(item) for item in levels)
    groups = group_by(table, [row for row in rows if all(row.values[table.index(n)] is not None for n in names)], names)
    present = len(groups)
    if len(names) == 2:
        first, second = names
        product_text = f"{plural(len(levels[0]), first + ' value')} \u00d7 {plural(len(levels[1]), second + ' value')}"
        sentence = (f"{first} and {second} occur in {plural(present, 'distinct pair')} of the {possible} possible ({product_text})"
                    f"{_filter(part, rows)}")
        only = [*_only_with(table, rows, first, second), *_only_with(table, rows, second, first)]
        sentence += f"; {listing(only, w.list_limit)}" if only else "; no value of either occurs with only one value of the other"
    else:
        product_text = " x ".join(str(len(item)) for item in levels)
        sentence = (f"The variables {listing(list(names), w.list_limit)} occur in {present} of {possible} possible "
                    f"combinations{_filter(part, rows)} ({product_text} distinct values), so {possible - present} are absent")
        if 0 < possible - present <= w.list_limit and possible <= w.max_groups:
            absent = [combo for combo in product(*levels) if combo not in groups]
            shown = [f"({_combination_text(names, combo)})" for combo in absent]
            sentence += f": {listing(shown, w.list_limit)}"
    refs = [row_ref(table, rows_[0]) for rows_ in list(groups.values())[:_CITED]]
    return fact("structure combinations", sentence + ".", refs, (str(present), str(possible)))


def _per(table: Table, rows: Sequence[Row], first: str, second: str) -> dict[float, set[float]]:
    i, j = table.index(first), table.index(second)
    found: dict[float, set[float]] = {}
    for row in rows:
        if row.values[i] is not None and row.values[j] is not None:
            found.setdefault(row.values[i], set()).add(row.values[j])
    return found


def pair_fact(design: Design, table: Table, rows: Sequence[Row], first: str, second: str, w: Words,
              reverse_first: bool = False) -> Fact | None:
    """The distinct `second` values per `first` value and the `second` values that occur with more than one `first`
    value (that clause first with `reverse_first`), and the values of `first` that occur with one value of `second`."""
    forward = _per(table, rows, first, second)
    backward = _per(table, rows, second, first)
    if not forward:
        return None
    sizes = Counter(len(item) for item in forward.values())
    if len(sizes) == 1:
        (size, _), = sizes.items()
        summary = f"{size} for each of the {plural(len(forward), first + ' value')}"
    else:
        summary = f"from {min(sizes)} to {max(sizes)} over the {plural(len(forward), first + ' value')}"
    more = sum(len(item) > 1 for item in backward.values())
    reverse = f"{more} of {len(backward)}"
    only = _only_with(table, rows, first, second)
    closing = listing(only, w.list_limit) if only else f"no {first} value occurs with a single {second} value"
    one = f"distinct {label(design.catalogue, second)} per {first} value: {summary}"
    two = f"{second} values that occur with more than one {first} value: {reverse}"
    sentence = f"{two}; {one}; {closing}." if reverse_first else f"{one}; {two}; {closing}."
    sentence = sentence[0].upper() + sentence[1:]
    shown_first = _first_text(table, rows, first)
    refs = [row_ref(table, shown_first[value][1]) for value in sorted(forward)[:_CITED]]
    return fact(f"structure pair {first} {second}", sentence, refs, (reverse, summary) if reverse_first else (summary, reverse))


def grouping(design: Design, table: Table, part: Part, w: Words) -> tuple[list[str], str | None]:
    """(the variables to group by, the varied variable or None) of a part: every feature except the named ones (the
    varied variable is the single exception), a span "F1 to F4" (the varied one is a named variable outside it), or the
    named variables with a grouping word (the last named one is varied)."""
    m = part.m
    inside = [name for name in table.columns]
    if m.all_features:
        groups = [name for name in design.roles(FEATURE) if name not in m.excluded]
        return groups, (m.excluded[0] if len(m.excluded) == 1 and m.excluded[0] in inside else None)
    spans = [name for name in m.spans if name in inside]
    if spans:
        outside = [name for name in m.variables if name in inside and name not in spans
                   and design.catalogue.role_of(name) == FEATURE]
        return spans, (outside[0] if outside else None)
    named = [name for name in m.variables if name in inside and design.catalogue.role_of(name) == FEATURE]
    if len(named) >= 2 and cue(part.text, stems_of(part.text), w.struct_group_words):
        return named[:-1], named[-1]
    return [], None


def group_facts(design: Design, table: Table, rows: Sequence[Row], groups: Sequence[str], varied: str | None, part: Part,
                w: Words) -> list[Fact]:
    """One fact: the number of groups and their sizes, and, with a varied variable, the groups that hold all its values."""
    if not groups or not rows:
        return []
    found = group_by(table, rows, groups)
    if len(found) > w.max_groups:
        return []
    sizes = Counter(len(item) for item in found.values())
    if len(sizes) == 1:
        (size, _), = sizes.items()
        size_text, size_key = f"{plural(len(found), 'group')} of {plural(size, 'row')}", str(size)
    else:
        size_key = listing([f"{plural(size, 'row')} in {plural(count, 'group')}" for size, count in sorted(sizes.items())],
                           w.list_limit)
        size_text = f"{plural(len(found), 'group')} ({size_key})"
    if part.m.all_features and varied:
        head = f"Rows grouped on all inputs but {varied} make {size_text}"
    else:
        head = f"Grouping by {listing(list(groups), w.list_limit)}{_filter(part, rows)} gives {size_text}"
    refs = [row_ref(table, item[0]) for item in list(found.values())[:_CITED]]
    keys = [str(len(found)), size_key]
    if varied is not None:
        values = distinct(table, rows, varied)
        index = table.index(varied)
        complete = sum(len({row.values[index] for row in item if row.values[index] is not None}) == len(values)
                       for item in found.values())
        head += (f"; groups that cover all {len(values)} values of {label(design.catalogue, varied)} "
                 f"({', '.join(native(value) for value in values[:w.list_limit])}): {complete} of {len(found)}")
        keys.append(f"{complete} of {len(found)}")
    return [fact("structure groups", head + ".", refs, keys)]


def structure(design: Design, part: Part, w: Words) -> list[Fact]:
    """The facts of the structure kind, the one the part asks for first (grouping when the part groups, else
    combinations, per-value distinct counts or the distinct values by the words of the part)."""
    table = design.primary
    rows = select(table, conditions_of(part))
    selecting = {item.variable for item in conditions_of(part)}
    names = [name for name in part.m.variables if name in table.columns and name not in selecting
             and design.catalogue.role_of(name) == FEATURE]
    stems = stems_of(part.text)
    if len(names) < 2 and cue(part.text, stems, [*w.struct_combo_words, *w.struct_pair_words]):
        # A follow-up about pairs with fewer than two settings of its own takes those of the Question's earlier parts.
        earlier = [name for name in part.whole.variables if name in table.columns and name not in selecting
                   and design.catalogue.role_of(name) == FEATURE and name not in names]
        names = [*names, *earlier][:w.max_listed_variables]
    groups, varied = grouping(design, table, part, w)
    if not rows or not (names or groups):
        return []
    found: dict[str, list[Fact]] = {"group": group_facts(design, table, rows, groups, varied, part, w)}
    found["distinct"] = [item for name in names[:w.max_listed_variables]
                         if (item := distinct_values(design, table, rows, name, part, w))]
    found["combos"] = [item] if (item := combinations(design, table, rows, names[:w.max_listed_variables], part, w)) else []
    order = ["group", "combos", "distinct", "pairs"] if len(names) >= 2 else ["group", "distinct", "combos", "pairs"]
    reverse = False
    strong = cue(part.text, stems, w.struct_combo_words)
    if len(names) >= 2 and not strong and cue(part.text, stems, w.struct_pair_words):
        order = ["group", "pairs", "combos", "distinct"]
    if len(names) >= 2 and not strong and cue(part.text, stems, w.struct_fixed_words):
        order = ["group", "pairs", "combos", "distinct"]
        reverse = True
    pairs = list(permutations(names, 2))[:w.max_pairs]
    found["pairs"] = [item for first, second in pairs if (item := pair_fact(design, table, rows, first, second, w, reverse))]
    return [item for key in order for item in found[key]]
