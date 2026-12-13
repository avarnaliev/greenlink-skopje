"""The registry of the typed-parts path (family F02, experiment): the function of each of the nine types and
`typed_facts`, which never raises. The functions of the members (`MEMBER_FUNCTIONS`, merged from the modules of the three
groups) are internal: a merged type picks its member by the scores of `classify` and gives that member's facts."""

import importlib

from genai_skopje.tables.base import Fact
from genai_skopje.tables.classify import MERGED, best_member
from genai_skopje.tables.typedbase import PartQuery, TypedContext, TypedFn

__all__ = ["TYPE_FUNCTIONS", "typed_facts"]

_GROUPS = (("typed_grid", "GRID_TYPES"), ("typed_stats", "STATS_TYPES"), ("typed_docs", "DOC_TYPES"))


def _merge() -> dict[str, TypedFn]:
    """The types of every group whose module and name exist; a group that is missing is skipped."""
    merged: dict[str, TypedFn] = {}
    for module, name in _GROUPS:
        try:
            group = getattr(importlib.import_module(f"genai_skopje.tables.{module}"), name, None)
        except ImportError:
            continue
        if isinstance(group, dict):
            merged.update(group)
    return merged


MEMBER_FUNCTIONS: dict[str, TypedFn] = _merge()


def _merged_function(type_id: str) -> TypedFn:
    members = [m for m, merged in MERGED.items() if merged == type_id]

    def function(ctx: TypedContext, q: PartQuery) -> list[Fact]:
        available = [m for m in members if m in MEMBER_FUNCTIONS]
        return MEMBER_FUNCTIONS[best_member(q, ctx, available)](ctx, q) if available else []

    function.__name__ = type_id
    return function


TYPE_FUNCTIONS: dict[str, TypedFn] = {type_id: _merged_function(type_id) for type_id in dict.fromkeys(MERGED.values())}


def typed_facts(ctx: TypedContext, q: PartQuery, type_id: str, limit: int) -> list[Fact]:
    """At most `limit` facts of a type for one part, the answer fact first; [] for an unknown type, a limit under 1 or
    any error of the function."""
    function = TYPE_FUNCTIONS.get(type_id)
    if function is None or limit < 1:
        return []
    try:
        return list(function(ctx, q))[:limit]
    except Exception:  # a type function must never fail the question: it goes the SQL route without facts
        return []
