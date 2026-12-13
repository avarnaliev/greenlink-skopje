"""Relations between linked tables (F03, section C): which tables share key columns, and the ways to link them.

A way is a tuple of column names present in both tables (same normalised name): by the parent key alone, or by the
parent key plus the sub-record number. A way is offered only when it is a KEY of some table of the set: its values are
unique per row there (rows with an empty part are ignored; `max_duplicate_share` allows a small share of duplicates)
and no smaller part of it is already a key there. So a shared 0/1 flag, a sub-record number alone or a key plus a flag
are never offered. Which way holds is said by the reading guide and the question at answer time; this module only
lists what the data allows and how much each way matches.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.table import TableSet

Way = tuple[str, ...]


@dataclass(frozen=True)
class RelationSettings:
    """`max_way_size`: the most columns in one way. `ignore_columns`: shared names never offered as keys.
    `max_duplicate_share`: the share of rows with a key that another row already has, up to which a way still
    counts as a key of a table (0: strictly unique)."""
    max_way_size: int = 3
    max_duplicate_share: float = 0.0
    ignore_columns: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Relation:
    """Two tables (by name, `a` before `b` alphabetically) and every way (columns present in both that are a key
    of some table of the set and whose key values overlap), shortest first."""
    a: str
    b: str
    ways: tuple[Way, ...]


def way_text(way: Way) -> str:
    """A way as plain text: "ev_key" or "ev_key + sub_no"."""
    return " + ".join(way)


def relations(tables: TableSet, settings: RelationSettings = RelationSettings()) -> list[Relation]:
    """The relations between every pair of tables of the set that have at least one way.

    Inputs: the table set. Output: a Relation per pair with at least one way, in alphabetical order of the names.
    A shared column is a candidate when some value is non-empty in both tables (compared as canonical codes); the
    ways are the combinations of candidates up to `max_way_size` that are a key of some table of the set (see the
    module text) and whose combined key also overlaps."""
    keys = _KeyTest(tables, settings)
    found: list[Relation] = []
    for a_name, b_name in combinations(sorted(tables.tables), 2):
        a, b = tables.tables[a_name], tables.tables[b_name]
        shared = sorted((set(a.columns) & set(b.columns)) - settings.ignore_columns)
        singles = [c for c in shared if _overlap(a.key_counts((c,)), b.key_counts((c,)))]
        ways: list[Way] = []
        for size in range(1, settings.max_way_size + 1):
            for way in combinations(singles, size):
                if keys.is_key_somewhere(way) and (size == 1 or _overlap(a.key_counts(way), b.key_counts(way))):
                    ways.append(way)
        if ways:
            found.append(Relation(a_name, b_name, tuple(ways)))
    return found


class _KeyTest:
    """Whether a way is a minimal key of a table, remembered for one `relations` call."""

    def __init__(self, tables: TableSet, settings: RelationSettings) -> None:
        self._tables = tables
        self._share = settings.max_duplicate_share
        self._unique: dict[tuple[str, Way], bool] = {}

    def _is_unique(self, name: str, way: Way) -> bool:
        if (name, way) not in self._unique:
            found = self._tables.tables[name].key_counts(way)
            rows, distinct = (sum(found.values()), len(found)) if found else (0, 0)
            self._unique[(name, way)] = rows > 0 and (rows - distinct) <= self._share * rows
        return self._unique[(name, way)]

    def is_key_somewhere(self, way: Way) -> bool:
        for name, table in self._tables.tables.items():
            if not table.has_columns(way) or not self._is_unique(name, way):
                continue
            if not any(self._is_unique(name, part) for size in range(1, len(way))
                       for part in combinations(way, size)):
                return True
        return False


def _overlap(first: Mapping | None, second: Mapping | None) -> bool:
    if not first or not second:
        return False
    return not first.keys().isdisjoint(second.keys())


def relation_facts(tables: TableSet, settings: RelationSettings = RelationSettings()) -> list[Fact]:
    """One fact per way of every relation (topic "link").

    Inputs: the table set. Facts: the number of distinct keys the two tables share by that way (unit count); the
    note gives the distinct keys of each table and how many rows of each have a partner by that way, so the caller
    sees how complete the link is."""
    facts: list[Fact] = []
    for relation in relations(tables, settings):
        a, b = tables.tables[relation.a], tables.tables[relation.b]
        for way in relation.ways:
            index_a, index_b = a.key_counts(way), b.key_counts(way)
            if index_a is None or index_b is None:
                continue
            shared = index_a.keys() & index_b.keys()
            rows_a = sum(index_a[k] for k in shared)
            rows_b = sum(index_b[k] for k in shared)
            note = (f"{relation.a} has {len(index_a)} distinct keys and {relation.b} {len(index_b)}; "
                    f"{rows_a} of {a.n_rows} rows of {relation.a} and {rows_b} of {b.n_rows} rows of {relation.b} "
                    f"have a partner")
            facts.append(Fact("link", f"distinct keys shared by table '{relation.a}' and table '{relation.b}' "
                                      f"when linked by {way_text(way)}", len(shared), "count",
                              (RowRef(relation.a), RowRef(relation.b)), note,
                              f"Tables '{relation.a}' and '{relation.b}' share {len(shared)} distinct keys when linked "
                              f"by {way_text(way)} ({note})."))
    return facts
