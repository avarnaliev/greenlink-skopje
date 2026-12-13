"""The registry of the typed types and `typed_facts`."""

import importlib

from tables.queryfixtures import context

from genai_skopje.tables import typed
from genai_skopje.tables.base import Fact
from genai_skopje.tables.typedbase import PartQuery, answer_fact


def fact(name: str) -> Fact:
    return answer_fact("t", name, 1, "", (), "", f"{name}.")


def test_the_registry_holds_every_type_of_each_group_that_exists():
    for module, name in typed._GROUPS:
        try:
            group = getattr(importlib.import_module(f"genai_skopje.tables.{module}"), name)
        except (ImportError, AttributeError):
            continue
        assert set(group) <= set(typed.MEMBER_FUNCTIONS)


def test_a_missing_module_or_name_is_skipped(monkeypatch):
    real = importlib.import_module

    def fake(name):
        if name.endswith("typed_grid"):
            raise ModuleNotFoundError(name)
        if name.endswith("typed_stats"):
            return type("M", (), {})()
        if name.endswith("typed_docs"):
            return type("M", (), {"DOC_TYPES": {"docs_only": lambda c, q: []}})()
        return real(name)

    monkeypatch.setattr(typed.importlib, "import_module", fake)
    assert list(typed._merge()) == ["docs_only"]
    monkeypatch.setattr(typed.importlib, "import_module", lambda name: type("M", (), {"GRID_TYPES": 5})())
    assert typed._merge() == {}


def test_typed_facts_cuts_at_the_limit_and_keeps_the_order(monkeypatch):
    monkeypatch.setitem(typed.TYPE_FUNCTIONS, "demo", lambda ctx, q: [fact("a"), fact("b"), fact("c")])
    got = typed.typed_facts(context(), PartQuery("x"), "demo", 2)
    assert [f.name for f in got] == ["a", "b"]
    assert typed.typed_facts(context(), PartQuery("x"), "demo", 0) == []


def test_typed_facts_never_raises(monkeypatch):
    def broken(ctx, q):
        raise ValueError("boom")

    monkeypatch.setitem(typed.TYPE_FUNCTIONS, "broken", broken)
    assert typed.typed_facts(context(), PartQuery("x"), "broken", 5) == []
    assert typed.typed_facts(context(), PartQuery("x"), "unknown", 5) == []
