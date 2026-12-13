"""The audit of the tables (family F02, experiment): every fact function in one order, the most question-specific
first and the general last, because the sheet of the families cuts at a character limit and the order decides what
survives. One failing function never loses the rest. General for any CSV tables; pure, no model.
"""

from dataclasses import dataclass

from genai_skopje.tables.base import Fact, TableLimits, TableMentions, Tables
from genai_skopje.tables.compare import agreement_facts, extreme_facts, identity_facts  # noqa: F401
from genai_skopje.tables.grid import grid_facts, indexed_row_facts, key_facts, mentioned_date_facts  # noqa: F401
from genai_skopje.tables.inventory import inventory_facts  # noqa: F401
from genai_skopje.tables.kinds import AUDIT_KINDS, KIND_FUNCTIONS, run_functions
from genai_skopje.tables.mentions import mentioned_row_facts  # noqa: F401

# (name, takes the mentions), from the mapping of the kinds. Looked up by name at call time (this module's names).
AUDIT_ORDER = tuple(item for kind in AUDIT_KINDS for item in KIND_FUNCTIONS[kind])


@dataclass(frozen=True)
class AuditResult:
    facts: tuple[Fact, ...]
    skipped: tuple[str, ...]


def audit_facts(tables: Tables, mentions: TableMentions, limits: TableLimits) -> AuditResult:
    facts: list[Fact] = []
    skipped: list[str] = []
    seen: set[tuple] = set()
    for item in AUDIT_ORDER:
        found, failed = run_functions((item,), globals(), tables, mentions, limits)
        skipped += failed
        for fact in found:
            key = (fact.topic, fact.name, repr(fact.value))
            if key not in seen:
                seen.add(key)
                facts.append(fact)
    return AuditResult(tuple(facts), tuple(skipped))
