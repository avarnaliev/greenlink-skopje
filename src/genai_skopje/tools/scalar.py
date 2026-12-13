"""Scalar operation executors (#686, 19.11.2026): arithmetic, aggregations and extrema over lookup results, earlier
scalar operations and question numbers at full precision, in stored or shown value mode, plus the closed general unit
dictionary for per_unit.
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from genai_skopje.locators import Key
from genai_skopje.tools.config import ToolSettings
from genai_skopje.tools.contract import (VALUE_MODES, Cited, Geometry, LookupResult, Operand, Operands,
                                         OperationExecutor, OperationResult, OperationStep, QuestionNumber, Series,
                                         ToolError, Value, shared_subject)
from genai_skopje.tools.plan import closest_labels
from genai_skopje.tools.registry import ToolContext

_NUMBER_BODY = (
    r"(?P<sign>[+\-\u2212])?(?P<number>(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?:[\u00a0\u202f]\d{3})+|\d+)(?:\.\d+)?)"
)
_SERIES_NUMBER = re.compile(_NUMBER_BODY)
_SHOWN_NUMBER = re.compile(rf"{_NUMBER_BODY}(?:\s*(?P<percent>%))?")
_SEPARATORS = str.maketrans("", "", ",\u00a0\u202f")
_RATE_SUFFIX = re.compile(r"^(?P<head>.+?)(?:\s+per\s+|\s*/\s*)(?P<tail>[^/]+)$", re.IGNORECASE)


@dataclass(frozen=True)
class UnitSpec:
    """Normalized physical/currency family, factor within that family, numeric multiplier and canonical symbol."""
    family: str
    base_factor: float
    number_scale: float = 1.0
    symbol: str = ""


_PURE_SCALES: dict[str, float] = {
    "hundred": 1e2, "hundreds": 1e2,
    "thousand": 1e3, "thousands": 1e3, "'000": 1e3, "'000s": 1e3, "000": 1e3, "000s": 1e3,
    "1,000s": 1e3, "1 000s": 1e3,
    "million": 1e6, "millions": 1e6, "mn": 1e6, "mio": 1e6,
    "billion": 1e9, "billions": 1e9, "bn": 1e9,
    "trillion": 1e12, "trillions": 1e12, "tn": 1e12,
}
_COMPACT_CURRENCY_SCALES: dict[str, float] = {
    "'000": 1e3, "'000s": 1e3, "000": 1e3, "000s": 1e3, "1,000s": 1e3,
    "k": 1e3, "m": 1e6, "mn": 1e6, "mio": 1e6, "bn": 1e9, "tn": 1e12,
}
_RATE_DENOMS: dict[str, float] = {
    "100": 1e-2,
    "1,000": 1e-3, "1 000": 1e-3, "1000": 1e-3, "thousand": 1e-3,
    "10,000": 1e-4, "10 000": 1e-4, "10000": 1e-4,
    "100,000": 1e-5, "100 000": 1e-5, "100000": 1e-5,
    "million": 1e-6, "1,000,000": 1e-6, "1 000 000": 1e-6, "1000000": 1e-6,
}
_PER_DENOM_ONES = frozenset({
    "capita", "head", "person", "resident", "inhabitant", "household", "unit",
    "passenger", "journey", "trip", "vehicle", "item",
})
_COUNT_NOUNS = _PER_DENOM_ONES | frozenset({"count", "population", "people", "residents", "inhabitants", "households",
                                             "units", "passengers", "journeys", "trips", "vehicles", "items"})


def _build_exact_units() -> dict[str, UnitSpec]:
    families: dict[str, Mapping[str, tuple[float, str]]] = {
        "energy": {
            "Wh": (3600.0, "Wh"), "kWh": (3.6e6, "kWh"), "MWh": (3.6e9, "MWh"),
            "GWh": (3.6e12, "GWh"), "TWh": (3.6e15, "TWh"),
            "кВтч": (3.6e6, "кВтч"), "МВтч": (3.6e9, "МВтч"), "ГВтч": (3.6e12, "ГВтч"),
            "J": (1.0, "J"), "kJ": (1e3, "kJ"), "MJ": (1e6, "MJ"), "GJ": (1e9, "GJ"), "TJ": (1e12, "TJ"),
        },
        "power": {"W": (1.0, "W"), "kW": (1e3, "kW"), "MW": (1e6, "MW"), "GW": (1e9, "GW")},
        "mass": {
            "mg": (1e-3, "mg"), "g": (1.0, "g"), "kg": (1e3, "kg"), "t": (1e6, "t"),
            "kt": (1e9, "kt"), "Mt": (1e12, "Mt"), "г": (1.0, "г"), "кг": (1e3, "кг"), "т": (1e6, "т"),
        },
        "CO2": {
            "gCO2": (1.0, "gCO2"), "kgCO2": (1e3, "kgCO2"), "tCO2": (1e6, "tCO2"),
            "ktCO2": (1e9, "ktCO2"), "MtCO2": (1e12, "MtCO2"),
            "g CO2": (1.0, "gCO2"), "kg CO2": (1e3, "kgCO2"), "t CO2": (1e6, "tCO2"),
            "kt CO2": (1e9, "ktCO2"), "Mt CO2": (1e12, "MtCO2"),
        },
        "CO2e": {
            "gCO2e": (1.0, "gCO2e"), "kgCO2e": (1e3, "kgCO2e"), "tCO2e": (1e6, "tCO2e"),
            "ktCO2e": (1e9, "ktCO2e"), "MtCO2e": (1e12, "MtCO2e"),
            "g CO2e": (1.0, "gCO2e"), "kg CO2e": (1e3, "kgCO2e"), "t CO2e": (1e6, "tCO2e"),
            "kt CO2e": (1e9, "ktCO2e"), "Mt CO2e": (1e12, "MtCO2e"),
        },
        "volume": {
            "mL": (1e-3, "mL"), "ml": (1e-3, "mL"), "L": (1.0, "L"), "l": (1.0, "L"), "ML": (1e6, "ML"),
            "m3": (1e3, "m3"), "m³": (1e3, "m3"), "м3": (1e3, "m3"), "м³": (1e3, "m3"),
        },
        "length": {
            "mm": (1e-3, "mm"), "cm": (1e-2, "cm"), "m": (1.0, "m"), "km": (1e3, "km"), "mi": (1609.344, "mi"),
            "мм": (1e-3, "мм"), "см": (1e-2, "см"), "м": (1.0, "м"), "км": (1e3, "км"),
        },
        "area": {
            "m2": (1.0, "m2"), "m²": (1.0, "m2"), "ha": (1e4, "ha"), "km2": (1e6, "km2"), "km²": (1e6, "km2"),
            "м2": (1.0, "м2"), "м²": (1.0, "м2"), "ха": (1e4, "ха"), "км2": (1e6, "км2"), "км²": (1e6, "км2"),
        },
        "time": {"s": (1.0, "s"), "min": (60.0, "min"), "h": (3600.0, "h"), "hr": (3600.0, "hr"),
                 "hrs": (3600.0, "hrs")},
        "GBP": {"£": (1.0, "£"), "GBP": (1.0, "£")},
        "EUR": {"€": (1.0, "€"), "EUR": (1.0, "€")},
        "USD": {"$": (1.0, "$"), "USD": (1.0, "$")},
        "MKD": {"MKD": (1.0, "MKD"), "ден.": (1.0, "MKD"), "ден": (1.0, "MKD")},
    }
    return {name: UnitSpec(family, factor, 1.0, symbol)
            for family, entries in families.items() for name, (factor, symbol) in entries.items()}


def _build_lower_units() -> dict[str, UnitSpec]:
    units: dict[str, UnitSpec] = {name: UnitSpec("", 1.0, scale, "") for name, scale in _PURE_SCALES.items()}
    for noun in _COUNT_NOUNS:
        units[noun] = UnitSpec("", 1.0, 1.0, "")
    for denom in _PER_DENOM_ONES:
        units[f"per {denom}"] = UnitSpec("", 1.0, 1.0, "")
        units[f"/{denom}"] = UnitSpec("", 1.0, 1.0, "")
    for rate, factor in (("%", 1e-2), ("percent", 1e-2), ("percentage", 1e-2), ("percentages", 1e-2),
                         ("\u2030", 1e-3), ("per mille", 1e-3), ("ppm", 1e-6)):
        units[rate] = UnitSpec("", 1.0, factor, "")
    for denom, factor in _RATE_DENOMS.items():
        units[f"per {denom}"] = UnitSpec("", 1.0, factor, "")
        units[f"/{denom}"] = UnitSpec("", 1.0, factor, "")
    for rate_form, factor in (("per 1,000 population", 1e-3), ("per 100,000 population", 1e-5),
                              ("rate per 1,000", 1e-3), ("rate per 100,000", 1e-5)):
        units[rate_form] = UnitSpec("", 1.0, factor, "")
    word_groups: tuple[tuple[str, float, str, tuple[str, ...]], ...] = (
        ("energy", 3600.0, "Wh", ("watt-hour", "watt-hours", "watt hour", "watt hours")),
        ("energy", 3.6e6, "kWh", ("kilowatt-hour", "kilowatt-hours", "kilowatt hour", "kilowatt hours")),
        ("energy", 3.6e9, "MWh", ("megawatt-hour", "megawatt-hours", "megawatt hour", "megawatt hours")),
        ("energy", 3.6e12, "GWh", ("gigawatt-hour", "gigawatt-hours", "gigawatt hour", "gigawatt hours")),
        ("energy", 3.6e15, "TWh", ("terawatt-hour", "terawatt-hours", "terawatt hour", "terawatt hours")),
        ("energy", 1.0, "J", ("joule", "joules")),
        ("energy", 1e3, "kJ", ("kilojoule", "kilojoules")),
        ("energy", 1e6, "MJ", ("megajoule", "megajoules")),
        ("energy", 1e9, "GJ", ("gigajoule", "gigajoules")),
        ("energy", 1e12, "TJ", ("terajoule", "terajoules")),
        ("power", 1.0, "W", ("watt", "watts")),
        ("power", 1e3, "kW", ("kilowatt", "kilowatts")),
        ("power", 1e6, "MW", ("megawatt", "megawatts")),
        ("power", 1e9, "GW", ("gigawatt", "gigawatts")),
        ("mass", 1e-3, "mg", ("milligram", "milligrams")),
        ("mass", 1.0, "g", ("gram", "grams")),
        ("mass", 1e3, "kg", ("kilogram", "kilograms")),
        ("mass", 1e6, "t", ("tonne", "tonnes", "metric ton", "metric tons")),
        ("mass", 1e9, "kt", ("kilotonne", "kilotonnes")),
        ("mass", 1e12, "Mt", ("megatonne", "megatonnes")),
        ("CO2", 1e3, "kgCO2", ("kg co2", "kilogram co2", "kilograms co2")),
        ("CO2", 1e6, "tCO2", ("tco2", "t co2", "tonne co2", "tonnes co2", "tonnes of co2")),
        ("CO2", 1e9, "ktCO2", ("ktco2", "kt co2", "kilotonne co2", "kilotonnes co2")),
        ("CO2", 1e12, "MtCO2", ("megatonne co2", "megatonnes co2")),
        ("CO2e", 1e3, "kgCO2e", ("kg co2e", "kilogram co2e", "kilograms co2e")),
        ("CO2e", 1e6, "tCO2e", ("tco2e", "t co2e", "tco2eq", "t co2eq", "t co2 eq", "t co2-eq",
                                 "tonne co2e", "tonnes co2e", "tonnes of co2e")),
        ("CO2e", 1e9, "ktCO2e", ("ktco2e", "kt co2e", "kilotonne co2e", "kilotonnes co2e")),
        ("CO2e", 1e12, "MtCO2e", ("megatonne co2e", "megatonnes co2e")),
        ("volume", 1e-3, "mL", ("millilitre", "millilitres", "milliliter", "milliliters")),
        ("volume", 1.0, "L", ("litre", "litres", "liter", "liters")),
        ("volume", 1e6, "ML", ("megalitre", "megalitres", "megaliter", "megaliters")),
        ("volume", 1e3, "m3", ("cubic metre", "cubic metres", "cubic meter", "cubic meters")),
        ("length", 1e-3, "mm", ("millimetre", "millimetres", "millimeter", "millimeters")),
        ("length", 1e-2, "cm", ("centimetre", "centimetres", "centimeter", "centimeters")),
        ("length", 1.0, "m", ("metre", "metres", "meter", "meters")),
        ("length", 1e3, "km", ("kilometre", "kilometres", "kilometer", "kilometers")),
        ("length", 1609.344, "mi", ("mi", "mile", "miles")),
        ("area", 1.0, "m2", ("m2", "square metre", "square metres", "square meter", "square meters")),
        ("area", 1e4, "ha", ("ha", "hectare", "hectares")),
        ("area", 1e6, "km2", ("km2", "square kilometre", "square kilometres", "square kilometer", "square kilometers")),
        ("time", 1.0, "s", ("second", "seconds")),
        ("time", 60.0, "min", ("minute", "minutes")),
        ("time", 3600.0, "h", ("hour", "hours")),
        ("time", 86400.0, "days", ("day", "days")),
        ("time", 604800.0, "weeks", ("week", "weeks")),
        ("GBP", 1.0, "£", ("gbp", "pound", "pounds", "pound sterling", "pounds sterling")),
        ("GBP", 0.01, "pence", ("pence", "penny")),
        ("EUR", 1.0, "€", ("eur", "euro", "euros")),
        ("EUR", 0.01, "euro cents", ("euro cent", "euro cents", "eur cent", "eur cents")),
        ("USD", 1.0, "$", ("usd", "dollar", "dollars", "us dollar", "us dollars")),
        ("USD", 0.01, "us cents", ("us cent", "us cents", "usd cent", "usd cents")),
        ("MKD", 1.0, "MKD", ("mkd", "ден.", "ден", "denar", "denars", "denari")),
        ("index", 1.0, "index", ("index",)),
        ("percentage_points", 1.0, "percentage points", ("pp", "percentage point", "percentage points",
                                                        "pct pt", "pct pts")),
    )
    for family, factor, symbol, names in word_groups:
        spec = UnitSpec(family, factor, 1.0, symbol)
        for name in names:
            units[name] = spec
    return units


EXACT_UNITS: Mapping[str, UnitSpec] = _build_exact_units()
LOWER_UNITS: Mapping[str, UnitSpec] = _build_lower_units()
KNOWN_UNITS: tuple[str, ...] = tuple(dict.fromkeys((*EXACT_UNITS, *LOWER_UNITS)))
_CURRENCY_PREFIXES = {symbol: EXACT_UNITS[symbol] for symbol in ("£", "€", "$")}


def _lookup_atom(text: str) -> UnitSpec | None:
    return EXACT_UNITS.get(text) or LOWER_UNITS.get(text.casefold())


def _lookup_base(text: str) -> UnitSpec | None:
    spec = _lookup_atom(text)
    if spec is None or (not spec.family and spec.number_scale != 1.0):
        return None
    return spec


def _resolve_head(head: str) -> UnitSpec | None:
    direct = _lookup_atom(head)
    if direct is not None:
        return direct
    if len(head) >= 2 and head[0] in _CURRENCY_PREFIXES:
        scale = _COMPACT_CURRENCY_SCALES.get(head[1:].strip().casefold())
        if scale is not None:
            curr = _CURRENCY_PREFIXES[head[0]]
            return UnitSpec(curr.family, curr.base_factor, scale, curr.symbol)
    if " " in head:
        first, _, rest = head.partition(" ")
        if first.casefold() in _PURE_SCALES and (base := _lookup_base(rest)) is not None:
            return UnitSpec(base.family, base.base_factor, _PURE_SCALES[first.casefold()], base.symbol)
        prefix, _, last = head.rpartition(" ")
        if last.casefold() in _PURE_SCALES and (base := _lookup_base(prefix)) is not None:
            return UnitSpec(base.family, base.base_factor, _PURE_SCALES[last.casefold()], base.symbol)
    return None


def _rate_tail_factor(tail: str) -> float | None:
    if tail in _PER_DENOM_ONES:
        return 1.0
    if tail in _RATE_DENOMS:
        return _RATE_DENOMS[tail]
    prefix, sep, noun = tail.rpartition(" ")
    if sep and noun in _COUNT_NOUNS and prefix in _RATE_DENOMS:
        return _RATE_DENOMS[prefix]
    return None


def resolve_unit(raw: str) -> UnitSpec | None:
    """Resolve a unit string from a catalogue or cell into its closed UnitSpec, or None if unknown."""
    cleaned = (raw.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2018", "'")
               .replace("\u2019", "'").replace("\u2082", "2"))
    text = " ".join(cleaned.split())
    if text.startswith("(") and text.endswith(")") and "(" not in text[1:-1] and ")" not in text[1:-1]:
        text = text[1:-1].strip()
    if not text:
        return UnitSpec("", 1.0, 1.0, "")
    direct = _resolve_head(text)
    if direct is not None:
        return direct
    low = text.casefold()
    for prefix in ("per ", "rate per ", "/"):
        if low.startswith(prefix):
            factor = _rate_tail_factor(low[len(prefix):].strip())
            return UnitSpec("", 1.0, factor, "") if factor is not None else None
    match = _RATE_SUFFIX.fullmatch(text)
    if match is None:
        return None
    head = _resolve_head(match["head"].strip())
    if head is None:
        return None
    tail_raw = match["tail"].strip()
    factor = _rate_tail_factor(tail_raw.casefold())
    if factor is not None:
        return UnitSpec(head.family, head.base_factor, head.number_scale * factor, head.symbol)
    denom = _resolve_head(tail_raw)
    if denom is None or not head.family or not denom.family:
        return None
    return UnitSpec(f"{head.family}/{denom.family}", head.base_factor / denom.base_factor,
                    head.number_scale / denom.number_scale, f"{head.symbol}/{denom.symbol}")


_NumberRead = tuple[float, str, tuple[Cited, ...]]
_Candidate = tuple[float, str, tuple[Cited, ...], Operand | Value]


def _check_values_mode(values: str) -> None:
    if values not in VALUE_MODES:
        raise ValueError(f"Unknown values mode {values!r}; expected one of {', '.join(VALUE_MODES)}.")


def _parse_matched_number(match: re.Match[str], raw: str) -> float | ToolError:
    sign = "-" if match["sign"] in ("-", "\u2212") else ""
    parsed = float(sign + match["number"].translate(_SEPARATORS))
    if not math.isfinite(parsed):
        return ToolError("not_a_number", 0, "args", raw)
    return parsed


def _read_value(item: Value, values: str) -> _NumberRead | ToolError:
    if values == "stored" or isinstance(item.cited.locator, Key):
        if item.kind != "number" or not math.isfinite(item.stored):
            return ToolError("not_a_number", 0, "args", item.shown)
        return item.stored, item.unit, (item.cited,)
    if item.kind not in ("number", "text"):
        return ToolError("not_a_number", 0, "args", item.shown)
    match = _SHOWN_NUMBER.fullmatch(item.shown.strip())
    if match is None:
        return ToolError("not_a_number", 0, "args", item.shown)
    parsed = _parse_matched_number(match, item.shown)
    if isinstance(parsed, ToolError):
        return parsed
    unit = (item.unit or "%") if match["percent"] else item.unit
    return parsed, unit, (item.cited,)


def _read_one(operand: Operand, values: str) -> _NumberRead | ToolError:
    if isinstance(operand, QuestionNumber):
        return operand.number, "", ()
    if isinstance(operand, OperationResult):
        if operand.kind != "number" or not math.isfinite(operand.value):
            return ToolError("not_a_number", 0, "args", str(operand.value))
        return float(operand.value), operand.unit, operand.cites
    if operand.series is not None or len(operand.values) != 1:
        return ToolError("wrong_operands", 0, "args")
    return _read_value(operand.values[0], values)


def _read_pair(operands: Operands, values: str) -> tuple[_NumberRead, _NumberRead] | ToolError:
    _check_values_mode(values)
    if len(operands) != 2:
        return ToolError("wrong_operands", 0, "args")
    first = _read_one(operands[0], values)
    if isinstance(first, ToolError):
        return first
    second = _read_one(operands[1], values)
    if isinstance(second, ToolError):
        return second
    return first, second


def _read_series(series: Series, limit: int) -> tuple[list[float], str, tuple[Cited, ...]] | ToolError:
    if len(series.values) > limit:
        return ToolError("over_limit", 0, "args", str(len(series.values)))
    nums: list[float] = []
    for raw in series.values:
        if raw is None:
            continue
        if isinstance(raw, str):
            stripped = raw.strip()
            if not stripped:
                continue
            match = _SERIES_NUMBER.fullmatch(stripped)
            if match is None:
                return ToolError("not_a_number", 0, "args", raw)
            parsed = _parse_matched_number(match, raw)
            if isinstance(parsed, ToolError):
                return parsed
            nums.append(parsed)
        elif isinstance(raw, (bool, Geometry)) or not math.isfinite(raw):
            return ToolError("not_a_number", 0, "args", str(raw))
        else:
            nums.append(float(raw))
    if not nums:
        return ToolError("empty", 0, "args")
    return nums, "", (series.cited,)


def _read_many_values(items: tuple[Value, ...], values: str, limit: int) -> list[_Candidate] | ToolError:
    if len(items) > limit:
        return ToolError("over_limit", 0, "args", str(len(items)))
    found: list[_Candidate] = []
    for item in items:
        if item.kind == "empty":
            continue
        read = _read_value(item, values)
        if isinstance(read, ToolError):
            return read
        found.append((*read, item))
    if not found:
        return ToolError("empty", 0, "args")
    return found


def _is_empty_cell(operand: Operand) -> bool:
    return (isinstance(operand, LookupResult) and operand.series is None
            and len(operand.values) == 1 and operand.values[0].kind == "empty")


def _collect_candidates(operands: Operands, values: str, limit: int,
                        *, allow_series: bool, allow_question: bool) -> tuple[list[_Candidate], bool] | ToolError:
    _check_values_mode(values)
    if not operands:
        return ToolError("wrong_operands", 0, "args")
    if len(operands) == 1:
        only = operands[0]
        if not isinstance(only, LookupResult):
            return ToolError("wrong_operands", 0, "args")
        if only.series is not None:
            if not allow_series:
                return ToolError("wrong_operands", 0, "args")
            series_res = _read_series(only.series, limit)
            if isinstance(series_res, ToolError):
                return series_res
            nums, unit, cites = series_res
            return [(num, unit, cites, only.series) for num in nums], True
        many_res = _read_many_values(only.values, values, limit)
        if isinstance(many_res, ToolError):
            return many_res
        return many_res, False
    if len(operands) > limit:
        return ToolError("over_limit", 0, "args", str(len(operands)))
    candidates: list[_Candidate] = []
    for operand in operands:
        if not allow_question and isinstance(operand, QuestionNumber):
            return ToolError("wrong_operands", 0, "args")
        if _is_empty_cell(operand):
            continue
        read = _read_one(operand, values)
        if isinstance(read, ToolError):
            return read
        item: Operand | Value = operand.values[0] if isinstance(operand, LookupResult) else operand
        candidates.append((*read, item))
    if not candidates:
        return ToolError("empty", 0, "args")
    return candidates, False


def _merge_cites(*groups: tuple[Cited, ...]) -> tuple[Cited, ...]:
    return tuple(dict.fromkeys(cited for group in groups for cited in group))


def _shared_unit(units: Sequence[str]) -> str:
    non_empty = {unit for unit in units if unit}
    return non_empty.pop() if len(non_empty) == 1 else ""


def _binary_executor(name: str, compute: Callable[[float, float], float | bool], kind: str,
                     unit_fn: Callable[[str, str], str], nonzero_second: bool = False) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        pair = _read_pair(operands, values)
        if isinstance(pair, ToolError):
            return pair
        (a, unit_a, cites_a), (b, unit_b, cites_b) = pair
        if nonzero_second and b == 0.0:
            return ToolError("divide_by_zero", 0, "args")
        return OperationResult(step.id, name, compute(a, b), kind, unit_fn(unit_a, unit_b),
                               _merge_cites(cites_a, cites_b), shared_subject(operands))

    return execute


def _resolve_or_error(unit: str, max_closest: int) -> UnitSpec | ToolError:
    spec = resolve_unit(unit)
    if spec is None:
        return ToolError("unknown_unit", 0, "unit", unit, closest_labels(unit, KNOWN_UNITS, max_closest))
    return spec


def _per_unit(settings: ToolSettings) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        pair = _read_pair(operands, values)
        if isinstance(pair, ToolError):
            return pair
        (total_num, unit_total, cites_total), (count_num, unit_count, cites_count) = pair
        spec_total = _resolve_or_error(unit_total, settings.error_max_closest)
        if isinstance(spec_total, ToolError):
            return spec_total
        spec_count = _resolve_or_error(unit_count, settings.error_max_closest)
        if isinstance(spec_count, ToolError):
            return spec_count
        if count_num == 0.0:
            return ToolError("divide_by_zero", 0, "args")
        scale = spec_total.number_scale / spec_count.number_scale
        if spec_total.family and spec_total.family == spec_count.family:
            scale *= spec_total.base_factor / spec_count.base_factor
            result_unit = ""
        elif spec_total.symbol and spec_count.symbol:
            result_unit = f"{spec_total.symbol}/{spec_count.symbol}"
        elif spec_count.symbol:
            result_unit = f"per {spec_count.symbol}"
        else:
            result_unit = spec_total.symbol
        value = (total_num * scale) / count_num
        return OperationResult(step.id, "per_unit", value, "number", result_unit,
                               _merge_cites(cites_total, cites_count), shared_subject(operands))

    return execute


def _aggregate_executor(name: str, settings: ToolSettings, is_mean: bool) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        collected = _collect_candidates(operands, values, settings.scalar_max_values,
                                        allow_series=True, allow_question=True)
        if isinstance(collected, ToolError):
            return collected
        candidates, from_series = collected
        total = math.fsum(candidate[0] for candidate in candidates)
        value = total / len(candidates) if is_mean else total
        unit = "" if from_series else _shared_unit([candidate[1] for candidate in candidates])
        cites = candidates[0][2] if from_series else _merge_cites(*(candidate[2] for candidate in candidates))
        return OperationResult(step.id, name, value, "number", unit, cites, shared_subject(operands))

    return execute


def _extremum_executor(name: str, settings: ToolSettings, pick_max: bool) -> OperationExecutor:
    def execute(step: OperationStep, operands: Operands, values: str) -> OperationResult | ToolError:
        collected = _collect_candidates(operands, values, settings.scalar_max_values,
                                        allow_series=False, allow_question=False)
        if isinstance(collected, ToolError):
            return collected
        candidates, _ = collected
        best = max(candidate[0] for candidate in candidates) if pick_max else min(
            candidate[0] for candidate in candidates)
        at_best = [candidate for candidate in candidates if candidate[0] == best]
        if len(at_best) > 1:
            return ToolError("tie", 0, "args")
        win_num, win_unit, _, win_item = at_best[0]
        cites = _merge_cites(*(candidate[2] for candidate in candidates))
        return OperationResult(step.id, name, win_num, "number", win_unit, cites,
                               shared_subject(operands), win_item)

    return execute


_BINARY_SPECS: dict[str, tuple[Callable[[float, float], float | bool], str, Callable[[str, str], str], bool]] = {
    "difference": (lambda a, b: a - b, "number", lambda a, b: _shared_unit((a, b)), False),
    "percent_change": (lambda a, b: 100.0 * (a - b) / b, "number", lambda _a, _b: "%", True),
    "share": (lambda a, b: 100.0 * a / b, "number", lambda _a, _b: "%", True),
    "ratio": (lambda a, b: a / b, "number", lambda _a, _b: "", True),
    "ratio_to_base": (lambda a, b: 100.0 * a / b, "number", lambda _a, _b: "%", True),
    "pp_difference": (lambda a, b: a - b, "number", lambda _a, _b: "percentage points", False),
    "greater": (lambda a, b: a > b, "bool", lambda _a, _b: "", False),
}


def scalar_executors(settings: ToolSettings) -> dict[str, OperationExecutor]:
    """Build the 12 scalar operation executors configured by `settings`."""
    return ({name: _binary_executor(name, *spec) for name, spec in _BINARY_SPECS.items()}
            | {"per_unit": _per_unit(settings),
               "sum": _aggregate_executor("sum", settings, False),
               "mean": _aggregate_executor("mean", settings, True),
               "largest": _extremum_executor("largest", settings, True),
               "smallest": _extremum_executor("smallest", settings, False)})


def make_executors(context: ToolContext) -> Mapping[str, OperationExecutor]:
    """Factory for genai_skopje.tools.registry.load_toolset: builds the 12 scalar executors from `context`."""
    return MappingProxyType(scalar_executors(context.tool_settings))
