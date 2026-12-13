"""The kinds of facts of the tables family (F02, experiment): a MENU of eight kinds, each with one plain line, and the
small sheet of the chosen kinds. The model picks a few kinds for one part of a question; the program builds at most a
few facts of those kinds. The mapping of the audit functions to kinds is the one source of truth: the full audit
(tables.audit) is built from it too. General for any CSV tables; pure, no model."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from genai_skopje.tables.base import Fact, TableLimits, TableMentions, Tables
from genai_skopje.tables.compare import agreement_facts, extreme_facts, identity_facts
from genai_skopje.tables.grid import grid_facts, indexed_row_facts, key_facts, mentioned_date_facts
from genai_skopje.tables.inventory import inventory_facts
from genai_skopje.tables.mentions import mentioned_row_facts


@dataclass(frozen=True)
class FactKind:
    id: str
    description: str


@dataclass(frozen=True)
class KindLimits:
    max_facts_per_part: int = 12
    max_kinds_per_part: int = 3


KIND_MENU: tuple[FactKind, ...] = (
    FactKind("inventory", "rows and columns of each table, the type and range of each column, the first and last "
                          "row, the key columns"),
    FactKind("grid", "whether every date has all its time slots or sub-keys; which dates and slots are missing or "
                     "incomplete"),
    FactKind("mentioned", "the full rows for a date, key or numbered index the question names, and the totals of a "
                          "finer table for that date"),
    FactKind("agreement", "whether two tables with the same dates and measures agree; on which dates their sums "
                          "differ"),
    FactKind("identity", "whether one column is always the sum of two others, and where not"),
    FactKind("extremes", "the rows with the smallest and largest value of each measure"),
    FactKind("analysis", "numbers the program computes on request: sums, counts, means with both denominators, "
                         "minima, maxima, top groups, with filters"),
    FactKind("expression", "numbers derived from earlier results: differences, ratios, percentage changes, values "
                           "scaled by a constant of the documentation"),
)
KIND_IDS = tuple(kind.id for kind in KIND_MENU)

# kind -> (function name, takes the mentions), in the order of the facts of the kind. Looked up by name at call time.
KIND_FUNCTIONS: Mapping[str, tuple[tuple[str, bool], ...]] = {
    "inventory": (("key_facts", False), ("inventory_facts", False)),
    "grid": (("grid_facts", False),),
    "mentioned": (("mentioned_date_facts", True), ("indexed_row_facts", True), ("mentioned_row_facts", True)),
    "agreement": (("agreement_facts", False),),
    "identity": (("identity_facts", False),),
    "extremes": (("extreme_facts", False),),
}
# The order of the full audit: the most question-specific kinds first and the general last.
AUDIT_KINDS = ("mentioned", "agreement", "identity", "grid", "extremes", "inventory")


def menu_text(menu: Sequence[FactKind] = KIND_MENU) -> str:
    return "\n".join(f"{kind.id}: {kind.description}" for kind in menu)


def run_functions(spec: Sequence[tuple[str, bool]], namespace: Mapping[str, Callable], tables: Tables,
                  mentions: TableMentions, limits: TableLimits) -> tuple[list[Fact], list[str]]:
    """Runs the named functions in order; a failing one is skipped and named in the second result."""
    facts: list[Fact] = []
    skipped: list[str] = []
    for name, wants_mentions in spec:
        function = namespace[name]
        try:
            facts += function(tables, mentions, limits) if wants_mentions else function(tables, limits)
        except Exception:
            skipped.append(name)
    return facts, skipped


def _positive(fact: Fact) -> bool:
    return isinstance(fact.value, (int, float)) and not isinstance(fact.value, bool) and fact.value > 0


def _agreement_rank(fact: Fact) -> int:
    """Dates that differ, then dates present in one table only, then the same with nothing to report, totals last."""
    if fact.name.startswith("total of"):
        return 4
    return (0 if _positive(fact) else 2) if " differs between " in fact.name else (1 if _positive(fact) else 3)


def _grid_rank(fact: Fact) -> int:
    """Incomplete dates and missing cells first; what is whole, and the general numbers, after."""
    problem = (fact.name.startswith(("dates of table", "missing (date,", "calendar dates without"))
               or " labels missing on " in fact.name)
    return 0 if problem and _positive(fact) else 1 if problem else 2


def _inventory_rank(fact: Fact) -> int:
    """Row counts, then the other counts and the key columns, then the profile of each column, the rows last."""
    if fact.name.startswith("number of data rows"):
        return 0
    if fact.name.startswith("number of columns"):
        return 1
    if fact.topic == "keys":
        return 2
    return 3 if fact.name.startswith("column ") else 4


# kind -> the rank of a fact for "most important first" (a stable sort: the order of the functions stays inside a rank).
_RANKS: Mapping[str, Callable[[Fact], int]] = {
    "agreement": _agreement_rank,
    "identity": lambda fact: 0 if _positive(fact) else 1,
    "mentioned": lambda fact: 0 if fact.topic == "mention" else 1,  # the rows and sums of the date, then its grid
    "grid": _grid_rank,
    "inventory": _inventory_rank,
}


def facts_of_kind(kind_id: str, tables: Tables, mentions: TableMentions, limits: TableLimits) -> list[Fact]:
    """The facts of one audit kind, most important first, the same fact once (compute nothing new: only the order)."""
    found = run_functions(KIND_FUNCTIONS.get(kind_id, ()), globals(), tables, mentions, limits)[0]
    seen: set[tuple] = set()
    facts = []
    for fact in found:
        key = (fact.topic, fact.name, repr(fact.value))
        if key not in seen:
            seen.add(key)
            facts.append(fact)
    rank = _RANKS.get(kind_id)
    return sorted(facts, key=rank) if rank else facts


def _is_expression(fact: Fact) -> bool:
    return fact.topic == "analysis" and not fact.refs  # an expression reads no table; every aggregate names one


def kind_facts(kind_ids: Sequence[str], tables: Tables, mentions: TableMentions, limits: TableLimits = TableLimits(),
               kind_limits: KindLimits = KindLimits(), analysis: Sequence[Fact] = ()) -> list[Fact]:
    """The facts of the chosen kinds (unknown ids ignored, at most `max_kinds_per_part` of the first valid ones), the
    kinds in menu order, at most `max_facts_per_part` in all, the slots shared round-robin by kind so that one kind
    cannot take them all. `analysis` holds the facts of the requests: the expressions among them belong to
    "expression", the others to "analysis"."""
    chosen: list[str] = []
    for kind_id in kind_ids:
        if kind_id in KIND_IDS and kind_id not in chosen:
            chosen.append(kind_id)
    chosen = chosen[:kind_limits.max_kinds_per_part]
    lists: list[list[Fact]] = []
    for kind_id in KIND_IDS:
        if kind_id not in chosen:
            continue
        if kind_id == "analysis":
            lists.append([fact for fact in analysis if not _is_expression(fact)])
        elif kind_id == "expression":
            lists.append([fact for fact in analysis if _is_expression(fact)])
        else:
            lists.append(facts_of_kind(kind_id, tables, mentions, limits))
    facts: list[Fact] = []
    for position in range(max((len(items) for items in lists), default=0)):
        for items in lists:
            if position < len(items) and len(facts) < kind_limits.max_facts_per_part:
                facts.append(items[position])
    return facts
