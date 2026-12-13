"""The eight kinds of facts of the tree-register family (K02, 1.12.2026). A kind is one calculation with parameters:
the entities of the question (ids, genus, box, radius, years, times, quoted values, fields, formats) choose which of
its calculations (facts.SUBS) run and what they are given, and then general words for the quantity asked (lexicon
[quantities] and [modes]); never a phrase and never the wording of one question."""

from collections.abc import Callable

from genai_skopje.gtfs.facts import Fact
from genai_skopje.trees.facts import SUBS, Ctx
from genai_skopje.trees.menu import KINDS, rank_of_part

_MAX_SUBS = 3


def _calculations(c: Ctx, part: str, kind: str, crown_ids: int) -> list[str]:
    """The calculations of a kind the part calls for, best first; those of the whole question when the part's words
    call for none; a calculation with no more than half the best score is left out."""
    ranked = [(score, sub) for score, sub in rank_of_part(part, c.question, c.m, c.reg, c.lex, crown_ids)
              if c.lex.kind_of[sub] == kind]
    return [sub for score, sub in ranked if score * 2 > ranked[0][0]][:_MAX_SUBS]


def run(c: Ctx, part: str, kind: str) -> list[Fact]:
    """The facts of a kind by turns: the first fact of each calculation the part calls for, then the second of each.
    When none is called for, or none has a fact, the first calculation of the kind that has facts."""
    crown_ids = len(c.ids_with("crown_diameter")) if c.field("crown_diameter") else 0
    found = [facts for facts in (SUBS[sub](c, part) for sub in _calculations(c, part, kind, crown_ids)) if facts]
    if not found:
        found = [facts for sub, owner in c.lex.kind_of.items() if owner == kind and (facts := SUBS[sub](c, part))][:1]
    return [facts[turn] for turn in range(max(map(len, found), default=0)) for facts in found if turn < len(facts)]


def _of(kind: str) -> Callable[[Ctx, str], list[Fact]]:
    return lambda c, part: run(c, part, kind)


FUNCTIONS: dict[str, Callable[[Ctx, str], list[Fact]]] = {kind.id: _of(kind.id) for kind in KINDS}
