"""Table operation executors (#687, 20.11.2026): count, blank, distinct, duplicates, only_in_first and in_both over
table series, workbook cell groups and key lists, streamed within ToolSettings limits.

Keys are compared in canonical text form across sources (CSV text "1" matches GeoPackage integer 1 and float 1.0 as
"1"; non-integer floats keep their shortest exact text; strings are stripped at the ends while preserving case), while
booleans and dates remain separate types (True != 1).
"""

import math
from collections.abc import Iterable, Mapping
from types import MappingProxyType

from genai_skopje.locators import Key
from genai_skopje.tools.config import ToolSettings
from genai_skopje.tools.contract import (VALUE_MODES, Cited, Geometry, LookupResult, Operand, Operands,
                                         OperationExecutor, OperationResult, OperationStep, ToolError, Value,
                                         shared_subject)
from genai_skopje.tools.registry import ToolContext

_Key = tuple[str, object]
_KeyEntry = tuple[_Key, str]


def _check_values_mode(values: str) -> None:
    if values not in VALUE_MODES:
        raise ValueError(f"Unknown values mode {values!r}; expected one of {', '.join(VALUE_MODES)}.")


def _merge_cites(*groups: tuple[Cited, ...]) -> tuple[Cited, ...]:
    return tuple(dict.fromkeys(cited for group in groups for cited in group))


def _canonical_number(raw: int | float) -> str:
    if isinstance(raw, int):
        return str(raw)
    return str(int(raw)) if raw.is_integer() else repr(raw)


def _series_key(raw: object) -> _KeyEntry | None | ToolError:
    """Classify one Series element: None for blank, ((tag, val), text) for a key, or ToolError."""
    if raw is None:
        return None
    if isinstance(raw, Geometry):
        return ToolError("wrong_operands", 0, "args")
    if isinstance(raw, bool):
        return ("bool", raw), str(raw)
    if isinstance(raw, (int, float)):
        if isinstance(raw, float) and not math.isfinite(raw):
            return ToolError("wrong_operands", 0, "args")
        text = _canonical_number(raw)
        return ("key", text), text
    text = str(raw).strip()
    return (("key", text), text) if text else None


def _value_key(item: Value, values: str) -> _KeyEntry | None | ToolError:
    """Classify one Value from a MANY lookup in `values` mode: None for blank, ((tag, val), text), or ToolError."""
    if item.kind == "geometry":
        return ToolError("wrong_operands", 0, "args")
    if item.kind == "empty":
        return None
    if values == "shown" and not isinstance(item.cited.locator, Key):
        text = item.shown.strip()
        return (("key", text), text) if text else None
    if item.kind == "bool":
        return ("bool", item.stored), str(item.stored)
    if item.kind == "date":
        text = "" if item.stored is None else str(item.stored).strip()
        return (("date", text), text) if text else None
    if item.kind == "number":
        if not math.isfinite(item.stored):
            return ToolError("not_a_number", 0, "args", item.shown)
        text = _canonical_number(item.stored)
        return ("key", text), text
    text = "" if item.stored is None else str(item.stored).strip()
    return (("key", text), text) if text else None


def _iter_entries(operand: Operand, values: str, max_values: int) -> tuple[Iterable[_KeyEntry | None | ToolError],
                                                                           tuple[Cited, ...], int] | ToolError:
    """Validate a MANY or SERIES operand against `max_values` and return (entry iterator, cites, total count)."""
    if not isinstance(operand, LookupResult):
        return ToolError("wrong_operands", 0, "args")
    if operand.series is not None:
        total = len(operand.series.values)
        if total > max_values:
            return ToolError("over_limit", 0, "args", str(total))
        return ((_series_key(raw) for raw in operand.series.values), (operand.series.cited,), total)
    total = len(operand.values)
    if total > max_values:
        return ToolError("over_limit", 0, "args", str(total))
    cites = _merge_cites(tuple(item.cited for item in operand.values))
    return ((_value_key(item, values) for item in operand.values), cites, total)


def _count(settings: ToolSettings) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        _check_values_mode(values)
        if len(operands) != 1:
            return ToolError("wrong_operands", 0, "args")
        only = operands[0]
        if isinstance(only, OperationResult):
            if only.kind != "list":
                return ToolError("wrong_operands", 0, "args")
            total = len(only.value)
            if total > settings.table_max_values:
                return ToolError("over_limit", 0, "args", str(total))
            return OperationResult(step.id, "count", total, "number", "", only.cites, shared_subject(operands))
        opened = _iter_entries(only, values, settings.table_max_values)
        if isinstance(opened, ToolError):
            return opened
        entries, cites, total = opened
        for entry in entries:
            if isinstance(entry, ToolError):
                return entry
        return OperationResult(step.id, "count", total, "number", "", cites, shared_subject(operands))

    return execute


def _blank(settings: ToolSettings) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        _check_values_mode(values)
        if len(operands) != 1:
            return ToolError("wrong_operands", 0, "args")
        opened = _iter_entries(operands[0], values, settings.table_max_values)
        if isinstance(opened, ToolError):
            return opened
        entries, cites, _ = opened
        blanks = 0
        for entry in entries:
            if isinstance(entry, ToolError):
                return entry
            if entry is None:
                blanks += 1
        return OperationResult(step.id, "blank", blanks, "number", "", cites, shared_subject(operands))

    return execute


def _distinct(settings: ToolSettings) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        _check_values_mode(values)
        if len(operands) != 1:
            return ToolError("wrong_operands", 0, "args")
        opened = _iter_entries(operands[0], values, settings.table_max_values)
        if isinstance(opened, ToolError):
            return opened
        entries, cites, _ = opened
        seen: set[_Key] = set()
        for entry in entries:
            if isinstance(entry, ToolError):
                return entry
            if entry is not None:
                seen.add(entry[0])
                if len(seen) > settings.table_max_keys:
                    return ToolError("over_limit", 0, "args", str(len(seen)))
        return OperationResult(step.id, "distinct", len(seen), "number", "", cites, shared_subject(operands))

    return execute


def _read_series_keys(operand: Operand, settings: ToolSettings) -> tuple[dict[_Key, str], set[_Key], Cited] | ToolError:
    if not isinstance(operand, LookupResult) or operand.series is None:
        return ToolError("wrong_operands", 0, "args")
    series = operand.series
    total = len(series.values)
    if total > settings.table_max_values:
        return ToolError("over_limit", 0, "args", str(total))
    seen: dict[_Key, str] = {}
    dups: set[_Key] = set()
    for raw in series.values:
        entry = _series_key(raw)
        if isinstance(entry, ToolError):
            return entry
        if entry is None:
            continue
        key, text = entry
        if key in seen:
            dups.add(key)
        else:
            seen[key] = text
            if len(seen) > settings.table_max_keys:
                return ToolError("over_limit", 0, "args", str(len(seen)))
    if not seen:
        return ToolError("empty", 0, "args")
    return seen, dups, series.cited


def _duplicates(settings: ToolSettings) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        _check_values_mode(values)
        if len(operands) != 1:
            return ToolError("wrong_operands", 0, "args")
        read = _read_series_keys(operands[0], settings)
        if isinstance(read, ToolError):
            return read
        seen, dups, cited = read
        return OperationResult(step.id, "duplicates", tuple(sorted(seen[k] for k in dups)), "list", "",
                               (cited,), None)

    return execute


def _set_op(name: str, settings: ToolSettings, intersection: bool) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        _check_values_mode(values)
        if len(operands) != 2:
            return ToolError("wrong_operands", 0, "args")
        first = _read_series_keys(operands[0], settings)
        if isinstance(first, ToolError):
            return first
        second = _read_series_keys(operands[1], settings)
        if isinstance(second, ToolError):
            return second
        seen_a, _, cited_a = first
        seen_b, _, cited_b = second
        keys = (seen_a.keys() & seen_b.keys()) if intersection else (seen_a.keys() - seen_b.keys())
        return OperationResult(step.id, name, tuple(sorted(seen_a[k] for k in keys)), "list", "",
                               _merge_cites((cited_a,), (cited_b,)), None)

    return execute


def table_executors(settings: ToolSettings) -> dict[str, OperationExecutor]:
    """Build the 6 table operation executors configured by `settings`."""
    return {
        "count": _count(settings),
        "blank": _blank(settings),
        "distinct": _distinct(settings),
        "duplicates": _duplicates(settings),
        "only_in_first": _set_op("only_in_first", settings, False),
        "in_both": _set_op("in_both", settings, True),
    }


def make_executors(context: ToolContext) -> Mapping[str, OperationExecutor]:
    """Factory for genai_skopje.tools.registry.load_toolset: builds the table executors from `context`."""
    return MappingProxyType(table_executors(context.tool_settings))
