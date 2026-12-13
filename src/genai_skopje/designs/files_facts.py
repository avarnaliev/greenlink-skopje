"""The `files` kind: the primary table against each copy of it (the same table as a workbook sheet and as a delimited
file). Rows are joined by the tuple of all Feature variables the two tables share; of several rows with the same tuple the
first is compared. Per Target the cells whose gap is above the tolerance (any gap by default) are listed with
their rows; a named cell (a cell reference, or a row number with a variable) gets its stored value, the value of the
copy's row with the same tuple, and their difference."""

from dataclasses import dataclass
from math import isclose

from genai_skopje.designs.entities import Part
from genai_skopje.designs.load import (FEATURE, TARGET, WORKBOOK, Design, Row, Table, cell_place, column_letters,
                                       row_ref, split_ref)
from genai_skopje.designs.render import difference, fact, label, listing, plural
from genai_skopje.designs.words import Words
from genai_skopje.gtfs.facts import Fact


# A difference that equals the tolerance up to the noise of floats (9.5 - 9.505) is not more than it.
_TIE, _TIE_ABSOLUTE = 1e-9, 1e-12


@dataclass(frozen=True)
class Difference:
    target: str
    first: Row
    second: Row
    first_text: str
    second_text: str


@dataclass(frozen=True)
class Join:
    features: tuple[str, ...]
    targets: tuple[str, ...]
    first_rows: int
    second_rows: int
    first_tuples: int
    second_tuples: int
    matched: int
    pairs: tuple[tuple[Row, Row], ...]  # the first row of each matched tuple in each table, in the first's order
    differences: tuple[Difference, ...]


def _by_tuple(table: Table, features: tuple[str, ...]) -> dict[tuple, list[Row]]:
    indexes = [table.columns.index(name) for name in features]
    found: dict[tuple, list[Row]] = {}
    for row in table.rows:
        found.setdefault(tuple(row.values[i] for i in indexes), []).append(row)
    return found


def differs(a: float | None, b: float | None, tolerance: float) -> bool:
    if a is None or b is None:
        return a is not b
    if tolerance <= 0:
        return a != b
    gap = abs(a - b)
    return gap > tolerance and not isclose(gap, tolerance, rel_tol=_TIE, abs_tol=_TIE_ABSOLUTE)


def join(design: Design, first: Table, second: Table, tolerance: float) -> Join | None:
    """The join of two tables by their shared Feature variables, None without any."""
    role = design.catalogue.role_of
    features = tuple(name for name in first.columns if role(name) == FEATURE and name in second.columns)
    if not features:
        return None
    targets = tuple(name for name in first.columns if role(name) == TARGET and name in second.columns)
    left, right = _by_tuple(first, features), _by_tuple(second, features)
    pairs = tuple((rows[0], right[key][0]) for key, rows in left.items() if key in right)
    found = []
    for name in targets:
        i, j = first.columns.index(name), second.columns.index(name)
        for a, b in pairs:
            if differs(a.values[i], b.values[j], tolerance):
                found.append(Difference(name, a, b, a.texts[i] or "blank", b.texts[j] or "blank"))
    return Join(features, targets, len(first.rows), len(second.rows), len(left), len(right), len(pairs), pairs,
                tuple(found))


def _where(table: Table, row: Row) -> str:
    """A row where a reader finds it: a worksheet row, or a CSV data record with its line in the file (the header is
    line 1)."""
    if table.kind == WORKBOOK:
        return f"row {row.number}"
    return f"CSV data record {row.number} (file line {row.number + 1})"


def _tolerance_text(part: Part) -> str:
    return f"a gap above {part.m.tolerance_text}" if part.m.tolerance else "any gap"


def overview(design: Design, first: Table, second: Table, found: Join, part: Part, w: Words) -> Fact:
    duplicates = (found.first_rows - found.first_tuples, found.second_rows - found.second_tuples)
    counts = [f"{name}: {sum(item.target == name for item in found.differences)}" for name in found.targets]
    sentence = (f"Comparing {first.label} ({plural(found.first_rows, 'row')}) with {second.label} "
                f"({plural(found.second_rows, 'row')}), joined by the {len(found.features)} feature variables "
                f"{listing(list(found.features), w.list_limit)}: {plural(found.first_tuples, 'distinct setting')} in the first "
                f"and {found.second_tuples} in the second, {plural(duplicates[0], 'duplicate row')} in the first and "
                f"{duplicates[1]} in the second, {found.matched} settings in both; cells with "
                f"{_tolerance_text(part)}, per target: {listing(counts, w.list_limit)}.")
    refs = [row_ref(first, a) for a, _ in found.pairs[:1]] + [row_ref(second, b) for _, b in found.pairs[:1]]
    for item in found.differences[:2]:
        refs += [cell_place(first, item.first, first.columns.index(item.target)),
                 cell_place(second, item.second, second.columns.index(item.target))]
    keys = (str(found.matched), *counts[:3])
    return fact("files overview", sentence, refs[:w.refs_per_fact], keys)


def per_target(design: Design, first: Table, second: Table, found: Join, part: Part, w: Words) -> list[Fact]:
    out = []
    for name in found.targets:
        items = [item for item in found.differences if item.target == name]
        if not items:
            continue
        shown = [f"{_where(first, item.first)} {item.first_text} against {_where(second, item.second)} "
                 f"{item.second_text}" for item in items]
        head = items[0]
        gap = difference(head.first_text, head.second_text, part.asked_decimals)
        sentence = (f"Target {label(design.catalogue, name)}: cells with {_tolerance_text(part)} between "
                    f"{first.label} and {second.label}: {len(items)} of {found.matched} settings ("
                    f"{listing(shown, w.list_limit)})"
                    + (f"; the first differs by {gap}." if gap else "."))
        refs = []
        for item in items[:3]:
            refs += [cell_place(first, item.first, first.columns.index(name)),
                     cell_place(second, item.second, second.columns.index(name))]
        out.append(fact(f"files differing {name}", sentence, refs[:w.refs_per_fact],
                        (str(len(items)), str(head.first.number), head.first_text, head.second_text)))
    return out


def _named_cells(first: Table, part: Part, w: Words) -> list[tuple[Row, int, str]]:
    """(row, column index, cell text) of the cells the part names in the first table: references, and each named row
    with each named variable of the table."""
    found: list[tuple[Row, int, str]] = []
    by_number = {row.number: row for row in first.rows}
    if first.kind == WORKBOOK:
        for ref in part.m.cells:
            place = split_ref(ref)
            letters = column_letters(place[1]) if place else ""
            if place and place[0] in by_number and letters in first.letters:
                found.append((by_number[place[0]], first.letters.index(letters), ref))
    for number in part.m.rows:
        for name in part.m.variables:
            column = first.index(name)
            if number in by_number and column is not None:
                ref = f"{first.letters[column]}{number}" if first.kind == WORKBOOK else f"{name} of row {number}"
                if all(item[:2] != (by_number[number], column) for item in found):
                    found.append((by_number[number], column, ref))
    return found[:w.max_listed_variables]


def named_cell(design: Design, first: Table, second: Table, found: Join, row: Row, column: int, ref: str,
               part: Part) -> Fact:
    name = first.columns[column]
    text = row.texts[column] or "blank"
    mate = next((b for a, b in found.pairs if a is row), None)
    head = (f"In {first.label} the cell {ref} (row {row.number}, {label(design.catalogue, name)}) holds {text}")
    refs = [cell_place(first, row, column)]
    if mate is None:
        sentence = f"{head}; no row of {second.label} has the same setting of the {len(found.features)} feature variables."
        return fact("files named cell", sentence, refs, (ref, text))
    other = mate.texts[second.columns.index(name)] or "blank"
    gap = difference(text, other, part.asked_decimals).lstrip("-")
    refs.append(cell_place(second, mate, second.columns.index(name)))
    mine, theirs = row.values[column], mate.values[second.columns.index(name)]
    owner = "the workbook value" if first.kind == WORKBOOK else "the first file's value"
    ending = "."
    if gap and None not in (mine, theirs):
        side = "they are equal" if mine == theirs else f"{owner} is {'lower' if mine < theirs else 'higher'}"
        ending = f"; they are {gap} apart ({side})."
    sentence = (f"{head}; the row of {second.label} with the same setting of the feature variables is "
                f"{_where(second, mate)} and holds {other}{ending}")
    keys = (ref, text, other, gap) if gap else (ref, text, other)
    return fact("files named cell", sentence, refs, keys)


def files(design: Design, part: Part, w: Words) -> list[Fact]:
    """The facts of the files kind: the named cells first when the part names cells (or a row and a variable), else the
    overview of each copy first; the differing cells of each target after it."""
    first = design.primary
    tolerance = part.m.tolerance or 0.0
    out: list[Fact] = []
    for second in design.copies:
        found = join(design, first, second, tolerance)
        if found is None:
            continue
        named = [named_cell(design, first, second, found, row, column, ref, part)
                 for row, column, ref in _named_cells(first, part, w)]
        rest = [overview(design, first, second, found, part, w), *per_target(design, first, second, found, part, w)]
        out += [*named, *rest] if named else rest
    return out
