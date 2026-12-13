"""A fake tool module for the B2 measurements (#679, 20.11.2026): registered in sys.modules under a name of its own,
so load_toolset imports it as it imports the tool packages, and every context it is given is kept."""

import sys
import types
from collections.abc import Callable, Mapping

import pytest

FAKE_MODULE = "b2_fake_tools"


def install(monkeypatch: pytest.MonkeyPatch, *, catalogue: Callable | None = None, fit: Callable | None = None,
            executors: Mapping[str, Callable] | None = None, seen: list | None = None) -> tuple[str, ...]:
    module = types.ModuleType(FAKE_MODULE)

    def make_executors(context: object) -> dict:
        if seen is not None:
            seen.append(context)
        return dict(executors or {})

    module.make_executors = make_executors
    if catalogue is not None:
        module.make_catalogue = lambda context: catalogue
    if fit is not None:
        module.make_fit = lambda context: fit
    monkeypatch.setitem(sys.modules, FAKE_MODULE, module)
    return (FAKE_MODULE,)
