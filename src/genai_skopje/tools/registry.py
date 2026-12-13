"""The tools a run has (#678 review rounds 2 and 3, 19.11.2026): the executors of the tool packages, registered by
name, for the agent (B3) and the measurement (B2).

Each tool package is one module of TOOL_MODULES. No tool reads global state: a module exports factories, each called
once with the run's ToolContext. make_executors(context) gives a mapping of lookup kinds and operation names to the
module's executors; the catalogue package (A1) also exports make_catalogue(context), a CatalogueProvider, and
make_fit(context), a CatalogueFitter that fits the catalogues of a question's sources into their budget. A module that
exports EXECUTORS, CATALOGUE or FIT, made at import time, is refused (review round 3, 19.11.2026).

load_toolset imports the modules that are there: a package not merged yet leaves its names not available
(Toolset.unavailable gives the error), while a module that is there but fails to import, or a factory that fails, is
never hidden. A name outside the contract, one registered twice, a second catalogue provider or fitter, and anything
made that cannot be called are refused.
"""

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Source
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.tools.config import ToolSettings
from genai_skopje.tools.contract import (LOOKUP_KINDS, OPERATIONS, CatalogueProvider, LookupExecutor,
                                         OperationExecutor, SourceCatalogue, ToolError, check_executors)

# The modules of the tool packages: workbook catalogue (A1), workbook lookup (A2), catalogue and lookup of CSV,
# GeoJSON, GeoPackage and SQLite (A3), scalar operations (A4), table operations (A5), dates and geometry (A6).
TOOL_MODULES = tuple(f"genai_skopje.tools.{name}" for name in ("catalogue", "lookup", "columnar", "scalar", "table",
                                                                "geometry"))
# What a module exports to make its tools, and what it made at import time before review round 3.
_FACTORIES = ("make_catalogue", "make_fit")
_CONSTANTS = ("EXECUTORS", "CATALOGUE", "FIT")


@dataclass(frozen=True)
class ToolContext:
    """What a tool may read, given once to its factory: the data folder and the readers' settings with which the
    readers open a source (readers.dispatch.read_source, resolve_source, source_input), the readers' cache folder or
    None, the tools' settings, the question set's sources by Source_ID, and the run's open index store.

    The index store is the one retrieval.store.IndexStore the run opens (answering), one per run and living as long
    as the run; no tool opens or closes its own. The catalogue (A1) reads and writes its catalogues through it, and
    includes in its index fingerprint every tool setting that shapes a catalogue, such as catalogue_note_chars, so a
    changed setting builds the catalogue again. None means the run has no index store: a tool that needs one is
    not_available (review round 4, 20.11.2026)."""
    data_dir: Path
    reader_settings: ReaderSettings
    tool_settings: ToolSettings
    cache_dir: Path | None
    sources: Mapping[str, Source]
    index: IndexStore | None

    def __post_init__(self) -> None:
        checks = (isinstance(self.data_dir, Path), isinstance(self.reader_settings, ReaderSettings),
                  isinstance(self.tool_settings, ToolSettings),
                  self.cache_dir is None or isinstance(self.cache_dir, Path), isinstance(self.sources, Mapping),
                  self.index is None or isinstance(self.index, IndexStore))
        if not all(checks):
            raise ValueError("A tool context holds a data folder, reader and tool settings, a cache folder or None, "
                             "the sources by ID, and the run's index store or None.")
        if not all(isinstance(source, Source) and source.source_id == key for key, source in self.sources.items()):
            raise ValueError("The sources of a tool context are keyed by their own Source_ID.")


@dataclass(frozen=True)
class Fitted:
    """A catalogue as it fits its budget: its estimated tokens, and the sheets, rows, fields or notes cut from it."""
    catalogue: SourceCatalogue
    tokens: int
    cut: int

    def __post_init__(self) -> None:
        if not isinstance(self.catalogue, SourceCatalogue):
            raise ValueError("A fitted catalogue holds a SourceCatalogue.")
        if any(isinstance(count, bool) or not isinstance(count, int) or count < 0
               for count in (self.tokens, self.cut)):
            raise ValueError("The tokens and cuts of a fitted catalogue are whole numbers, 0 or more.")


class CatalogueFitter(Protocol):
    """The catalogues of a question's sources, in their order, each cut to fit the budget the settings give."""

    def __call__(self, catalogues: Sequence[SourceCatalogue], settings: ToolSettings) -> tuple[Fitted, ...]: ...


@dataclass(frozen=True)
class Toolset:
    catalogue: CatalogueProvider | None
    fit: CatalogueFitter | None
    lookups: Mapping[str, LookupExecutor]
    operations: Mapping[str, OperationExecutor]

    def __post_init__(self) -> None:
        check_executors({**self.lookups, **self.operations})
        if not set(self.lookups) <= set(LOOKUP_KINDS) or not set(self.operations) <= set(OPERATIONS):
            raise ValueError("Lookups are registered under lookup kinds, operations under operation names.")
        parts = [*self.lookups.values(), *self.operations.values(),
                 *(part for part in (self.catalogue, self.fit) if part is not None)]
        if not all(callable(part) for part in parts):
            raise ValueError("Every executor, catalogue provider and fitter is callable.")

    def executor(self, name: str) -> LookupExecutor | OperationExecutor | None:
        return self.lookups.get(name) or self.operations.get(name)

    def unavailable(self, name: str, position: int) -> ToolError | None:
        """The error of a step whose kind no merged package executes yet; None when one does."""
        return None if self.executor(name) else ToolError("not_available", position, "do", name)

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(name for name in LOOKUP_KINDS + tuple(OPERATIONS) if self.executor(name) is None)


def _import(name: str) -> object | None:
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        # Only the tool module itself may be missing; a module of it that is missing is a failure.
        if error.name != name:
            raise
        return None


def _made(module: object, name: str, factory: str, context: ToolContext) -> object:
    make = getattr(module, factory)
    if not callable(make):
        raise ValueError(f"{name}.{factory} is not a factory of the tool context.")
    return make(context)


def load_toolset(context: ToolContext, modules: Sequence[str] = TOOL_MODULES) -> Toolset:
    executors: dict[str, object] = {}
    found: dict[str, object] = {}
    for name in modules:
        module = _import(name)
        if module is None:
            continue
        constants = [constant for constant in _CONSTANTS if hasattr(module, constant)]
        if constants:
            raise ValueError(f"{name} exports {', '.join(constants)}: a tool module exports factories of the context.")
        made = _made(module, name, "make_executors", context) if hasattr(module, "make_executors") else {}
        if not isinstance(made, Mapping):
            raise ValueError(f"{name}.make_executors makes no mapping of names to executors.")
        twice = sorted(set(made) & set(executors))
        if twice:
            raise ValueError(f"{name} registers {', '.join(twice)} twice.")
        executors |= made
        for factory in _FACTORIES:
            if hasattr(module, factory):
                if factory in found:
                    raise ValueError(f"{name} exports a second {factory}: one module gives it, not twice.")
                found[factory] = _made(module, name, factory, context)
    lookups = {name: run for name, run in executors.items() if name in LOOKUP_KINDS}
    operations = {name: run for name, run in executors.items() if name not in LOOKUP_KINDS}
    return Toolset(found.get("make_catalogue"), found.get("make_fit"), MappingProxyType(lookups),
                   MappingProxyType(operations))
