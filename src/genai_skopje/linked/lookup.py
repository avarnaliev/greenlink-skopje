"""Row lookup by a composite key (F03, section F): the row with all its fields and their labels, and the rows linked
to it in the other tables by each way. No function raises for a missing table, column or row: the fact says so.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.codes import canonical_code
from genai_skopje.linked.relations import RelationSettings, Way, relations, way_text
from genai_skopje.linked.table import Table, TableSet


@dataclass(frozen=True)
class LookupSettings:
    """`row_limit`: the most matching rows shown in full. `linked_limit`: the most linked rows shown per table and
    way (the count of all of them is always given)."""
    row_limit: int = 5
    linked_limit: int = 5
    # A linked row names the columns with one of these words first (a column is its name split at "_").
    first_words: tuple[str, ...] = ("age", "years")


def _row_text(ts: TableSet, table: Table, index: int, first: Sequence[str] = ()) -> str:
    """"column=value (label); ..." for every column of the row (the columns with a word of `first` in their name
    first); the label from the table set's CodeMap."""
    parts = []
    names = list(table.columns)
    names.sort(key=lambda name: not set(name.lower().split("_")) & set(first))
    for column in names:
        values = table.columns[column]
        cell = values[index]
        label = (ts.code_map(table.name, column) or {}).get(canonical_code(cell)) if cell else None
        parts.append(f"{column}={cell if cell else '(empty)'}" + (f" ({label})" if label else ""))
    return "; ".join(parts)


def _cell_text(ts: TableSet, table: Table, column: str, value: str) -> str:
    """A key value with its label when the table set has one: "1 (Left)"."""
    label = (ts.code_map(table.name, column) or {}).get(canonical_code(value))
    return f"{value} ({label})" if label else str(value)


def lookup_facts(ts: TableSet, table: str, key: Mapping[str, str], ways: Sequence[Way] | None = None,
                 settings: LookupSettings = LookupSettings(),
                 relation_settings: RelationSettings = RelationSettings()) -> list[Fact]:
    """The row of `table` whose columns equal `key` (column -> value, compared as canonical codes), with its
    linked rows.

    Inputs: the table set, the table name, the composite key, and the ways to look for linked rows (columns present
    in both tables; None: every way that `relations` finds for this table
    with `relation_settings`). Facts (topic "lookup"): the number of matching rows (unit count; refs to them); for each of the first `row_limit` matching rows one fact whose value
    is the whole row as "column=value (label); ..." (refs: that row); and for each other table and way the number
    of linked rows (unit count) plus one fact per linked row up to `linked_limit`. A missing table, column or key
    gives one fact that says "cannot be determined" with the reason; no matching row gives a count of 0."""
    described = ", ".join(f"{c}={v}" for c, v in key.items())
    name = f"rows of table '{table}' with {described}"
    source = ts.table(table)
    columns = tuple(key)
    if source is None or not key or not source.has_columns(columns):
        reason = f"no table '{table}'" if source is None else f"table '{table}' lacks a column of the key"
        return [Fact("lookup", f"{name}: cannot be determined", None, "", (), reason,
                     f"Rows of table '{table}' with {described} cannot be determined: {reason}.")]
    index = source.index(columns)
    assert index is not None
    found = index.get(tuple(canonical_code(key[c]) for c in columns), [])
    shown = ", ".join(f"{c}={_cell_text(ts, source, c, key[c])}" for c in columns)
    plural = "row" if len(found) == 1 else "rows"
    facts = [Fact("lookup", f"number of {name}", len(found), "count", tuple(RowRef(source.name, i + 1) for i in found),
                  sentence=f"Table '{source.name}' has {len(found)} {plural} with {shown}.")]
    for row in found[:settings.row_limit]:
        text = _row_text(ts, source, row)
        facts.append(Fact("lookup", f"row {row + 1} of table '{table}' with {described}", text,
                          "", (RowRef(source.name, row + 1),),
                          sentence=f"Row {row + 1} of table '{source.name}' (with {shown}): {text}."))
    # The linked rows of the same sub-record come by the longest way first.
    chosen = sorted(ways if ways is not None else _ways_of(ts, source.name, relation_settings),
                    key=lambda way: -len(way))
    for row in found[:settings.row_limit]:
        facts.extend(_linked(ts, source, row, chosen, settings))
    return facts


def _ways_of(ts: TableSet, name: str, settings: RelationSettings) -> list[Way]:
    found: dict[Way, None] = {}
    for relation in relations(ts, settings):
        if name in (relation.a, relation.b):
            found.update(dict.fromkeys(relation.ways))
    return list(found)


def _linked(ts: TableSet, source: Table, row: int, ways: Sequence[Way], settings: LookupSettings) -> list[Fact]:
    facts: list[Fact] = []
    for way in ways:
        own_keys = source.keys(way)
        if own_keys is None or own_keys[row] is None:
            continue
        for other_name in sorted(ts.tables):
            other = ts.tables[other_name]
            if other is source:
                continue
            other_index = other.index(way)
            if other_index is None:
                continue
            rows = other_index.get(own_keys[row], [])
            what = f"table '{other_name}' linked to row {row + 1} of table '{source.name}' by {way_text(way)}"
            plural = "row is" if len(rows) == 1 else "rows are"
            facts.append(Fact("lookup", f"number of rows of {what}", len(rows), "count",
                              tuple(RowRef(other_name, i + 1) for i in rows[:settings.linked_limit]) or
                              (RowRef(other_name),),
                              sentence=f"{len(rows)} {plural} in table '{other_name}' linked to row {row + 1} of "
                                       f"table '{source.name}' by {way_text(way)}."))
            for i in rows[:settings.linked_limit]:
                text = _row_text(ts, other, i, settings.first_words)
                facts.append(Fact("lookup", f"row {i + 1} of {what}", text, "", (RowRef(other_name, i + 1),),
                                  sentence=f"Row {i + 1} of table '{other_name}' (linked to row {row + 1} of table "
                                           f"'{source.name}' by {way_text(way)}): {text}."))
    return facts
