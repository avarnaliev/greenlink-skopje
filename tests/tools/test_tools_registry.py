"""The tools a run has (review rounds 2 and 3 of 19.11.2026, approved by the owner): each tool package exports
factories that make its executors, and A1 its catalogue provider and fitter, from one ToolContext, so no tool reads
global state; a package not merged yet leaves its names not available. Fake modules only."""

import inspect
import sys
import types
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.tools import registry
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import LOOKUP_KINDS, OPERATIONS, SourceCatalogue, ToolError
from genai_skopje.tools.registry import TOOL_MODULES, Fitted, ToolContext, Toolset, load_toolset

SOURCE = Source("SRC_1", "sources/SRC_1__water.xlsx", "Train", "water.xlsx", "City", "CC BY 4.0", 4, "ab" * 32)


def executor(*args: object) -> None:
    return None


@pytest.fixture
def context(tmp_path: Path) -> ToolContext:
    return ToolContext(tmp_path, load_reader_settings(), load_tool_settings(), None, {"SRC_1": SOURCE}, None)


def module(monkeypatch: pytest.MonkeyPatch, name: str, **exports: object) -> str:
    fake = types.ModuleType(name)
    for key, value in exports.items():
        setattr(fake, key, value)
    monkeypatch.setitem(sys.modules, name, fake)
    return name


def making(made: object, seen: list | None = None):
    """A factory that records the context it was given and makes `made`."""
    def make(context: ToolContext) -> object:
        if seen is not None:
            seen.append(context)
        return made
    return make


def test_the_factories_of_the_modules_present_make_the_toolset(monkeypatch: pytest.MonkeyPatch,
                                                                context: ToolContext) -> None:
    seen: list[ToolContext] = []
    first = module(monkeypatch, "fake_tools_a1", make_executors=making({"cell": executor}, seen),
                   make_catalogue=making(executor, seen), make_fit=making(executor, seen))
    second = module(monkeypatch, "fake_tools_a4", make_executors=making({"difference": executor, "largest": executor}))

    toolset = load_toolset(context, (first, "fake_tools_not_merged_yet", second))

    assert seen == [context, context, context]
    assert dict(toolset.lookups) == {"cell": executor}
    assert dict(toolset.operations) == {"difference": executor, "largest": executor}
    assert (toolset.catalogue, toolset.fit) == (executor, executor)
    assert toolset.executor("cell") is executor and toolset.executor("difference") is executor


def test_a_name_without_an_executor_is_not_available(monkeypatch: pytest.MonkeyPatch, context: ToolContext) -> None:
    name = module(monkeypatch, "fake_tools_a4", make_executors=making({"difference": executor}))
    toolset = load_toolset(context, (name,))

    assert toolset.executor("area") is None
    assert toolset.unavailable("area", 3) == ToolError("not_available", 3, "do", "area")
    assert toolset.unavailable("difference", 3) is None
    assert toolset.missing == tuple(name for name in LOOKUP_KINDS + tuple(OPERATIONS) if name != "difference")


def test_no_module_present_is_an_empty_toolset(context: ToolContext) -> None:
    toolset = load_toolset(context, ("fake_tools_absent_one", "fake_tools_absent_two"))

    assert (toolset.catalogue, toolset.fit, dict(toolset.lookups), dict(toolset.operations)) == (None, None, {}, {})
    assert len(toolset.missing) == len(LOOKUP_KINDS) + len(OPERATIONS)


def test_the_tool_modules_are_the_tool_packages(context: ToolContext) -> None:
    assert TOOL_MODULES == tuple(f"genai_skopje.tools.{name}" for name in ("catalogue", "lookup", "columnar",
                                                                            "scalar", "table", "geometry"))
    assert isinstance(load_toolset(context), Toolset)


def test_an_unknown_name_is_refused(monkeypatch: pytest.MonkeyPatch, context: ToolContext) -> None:
    with pytest.raises(ValueError, match="join_by_key"):
        load_toolset(context, (module(monkeypatch, "fake_tools_a5",
                                      make_executors=making({"join_by_key": executor})),))


def test_a_name_registered_twice_is_refused(monkeypatch: pytest.MonkeyPatch, context: ToolContext) -> None:
    first = module(monkeypatch, "fake_tools_a2", make_executors=making({"cell": executor}))
    second = module(monkeypatch, "fake_tools_a3", make_executors=making({"cell": executor}))

    with pytest.raises(ValueError, match="cell"):
        load_toolset(context, (first, second))


@pytest.mark.parametrize("factory", ["make_catalogue", "make_fit"])
def test_a_catalogue_provider_or_fitter_comes_from_one_module(monkeypatch: pytest.MonkeyPatch, context: ToolContext,
                                                              factory: str) -> None:
    first = module(monkeypatch, "fake_tools_one", **{factory: making(executor)})
    second = module(monkeypatch, "fake_tools_two", **{factory: making(executor)})

    with pytest.raises(ValueError, match="twice"):
        load_toolset(context, (first, second))


@pytest.mark.parametrize("exports", [
    {"make_executors": making([("cell", executor)])}, {"make_executors": making({"cell": "not callable"})},
    {"make_executors": {"cell": executor}}, {"make_catalogue": making("not callable")}, {"make_fit": making(3)},
    {"make_fit": 3},
])
def test_what_a_factory_makes_must_be_callable(monkeypatch: pytest.MonkeyPatch, context: ToolContext,
                                               exports: dict) -> None:
    with pytest.raises(ValueError):
        load_toolset(context, (module(monkeypatch, "fake_tools_bad", **exports),))


@pytest.mark.parametrize("export", ["EXECUTORS", "CATALOGUE", "FIT"])
def test_a_module_without_factories_is_refused(monkeypatch: pytest.MonkeyPatch, context: ToolContext,
                                               export: str) -> None:
    # Review round 3 of 19.11.2026: a constant made at import time could only read global state.
    with pytest.raises(ValueError, match="factor"):
        load_toolset(context, (module(monkeypatch, "fake_tools_old", **{export: {}}),))


def test_a_factory_that_fails_is_not_hidden(monkeypatch: pytest.MonkeyPatch, context: ToolContext) -> None:
    def broken(context: ToolContext) -> dict:
        raise RuntimeError("cannot open the cache")

    with pytest.raises(RuntimeError, match="cache"):
        load_toolset(context, (module(monkeypatch, "fake_tools_broken", make_executors=broken),))


def test_a_module_that_fails_to_import_is_not_hidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     context: ToolContext) -> None:
    (tmp_path / "fake_tools_broken_import.py").write_text("import fake_tools_dependency_that_is_absent\n",
                                                          encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(ModuleNotFoundError, match="fake_tools_dependency_that_is_absent"):
        load_toolset(context, ("fake_tools_broken_import",))


@pytest.mark.parametrize(("lookups", "operations"), [({"difference": executor}, {}), ({}, {"cell": executor}),
                                                      ({"cell": "x"}, {})])
def test_a_toolset_keeps_lookups_and_operations_apart(lookups: dict, operations: dict) -> None:
    with pytest.raises(ValueError):
        Toolset(None, None, lookups, operations)


def test_a_fitted_catalogue_counts_its_tokens_and_cuts() -> None:
    catalogue = SourceCatalogue("S4", "SRC_4", "plan.md", "text")

    assert Fitted(catalogue, 12, 0).tokens == 12
    for bad in [(catalogue, -1, 0), (catalogue, 1, -1), ("S4", 1, 0), (catalogue, True, 0)]:
        with pytest.raises(ValueError):
            Fitted(*bad)


def test_the_fitter_protocol_takes_catalogues_and_settings() -> None:
    assert list(inspect.signature(registry.CatalogueFitter.__call__).parameters) == ["self", "catalogues",
                                                                                      "settings"]


def store(tmp_path: Path) -> IndexStore:
    """The run's index store, as answering opens it; made without reading a source."""
    return IndexStore(tmp_path, load_reader_settings(), load_retrieval_settings(), None, load_tool_settings())


def test_a_context_holds_what_the_readers_need(tmp_path: Path) -> None:
    readers, tools, index = load_reader_settings(), load_tool_settings(), store(tmp_path)
    context = ToolContext(tmp_path, readers, tools, tmp_path / "cache", {"SRC_1": SOURCE}, index)

    assert (context.data_dir, context.reader_settings, context.tool_settings, context.cache_dir) == (
        tmp_path, readers, tools, tmp_path / "cache")
    assert context.sources["SRC_1"] == SOURCE
    # Review round 4 of 20.11.2026: the run's one open index store, the same object.
    assert context.index is index


def test_a_context_without_an_index_store(tmp_path: Path) -> None:
    assert ToolContext(tmp_path, load_reader_settings(), load_tool_settings(), None, {}, None).index is None


def test_a_context_names_its_index_store() -> None:
    with pytest.raises(TypeError):
        ToolContext(Path("data"), load_reader_settings(), load_tool_settings(), None, {})


@pytest.mark.parametrize("change", [
    {"data_dir": "data"}, {"reader_settings": None}, {"tool_settings": None}, {"cache_dir": "cache"},
    {"sources": [SOURCE]}, {"sources": {"SRC_2": SOURCE}}, {"sources": {"SRC_1": "water.xlsx"}},
    {"index": "store"}, {"index": {"SRC_1": "index"}},
])
def test_a_context_keeps_its_types(tmp_path: Path, change: dict) -> None:
    values = {"data_dir": tmp_path, "reader_settings": load_reader_settings(), "tool_settings": load_tool_settings(),
              "cache_dir": None, "sources": {"SRC_1": SOURCE}, "index": None} | change

    with pytest.raises(ValueError):
        ToolContext(**values)
