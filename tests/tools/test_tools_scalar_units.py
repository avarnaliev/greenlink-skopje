"""Unit dictionary and per_unit scaling (A4 #686): closed unit table, case-sensitive SI symbols and unit errors.
Invented values only."""

import pytest

from genai_skopje.locators import Cell
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import Cited, LookupResult, OperationResult, OperationStep, Subject, ToolError, Value
from genai_skopje.tools.scalar import KNOWN_UNITS, UnitSpec, resolve_unit, scalar_executors

SETTINGS = load_tool_settings()
PER_UNIT = scalar_executors(SETTINGS)["per_unit"]


def cell(step: str, stored: float | str | None, shown: str | None = None, *, unit: str = "",
         ref: str = "B2", kind: str = "number") -> LookupResult:
    text = repr(stored) if shown is None else shown
    cited = Cited("SRC_U", Cell("Stats", ref), text)
    return LookupResult(step, (Value(kind, stored, text, unit, Subject("SRC_U", "Stats", "Zone", "Row"), cited),))


def per_unit(total_val: float, total_unit: str, count_val: float, count_unit: str,
             values: str = "stored") -> OperationResult | ToolError:
    a = cell("a", total_val, unit=total_unit, ref="C2")
    b = cell("b", count_val, unit=count_unit, ref="B2")
    return PER_UNIT(OperationStep("p", "per_unit", ("a", "b")), (a, b), values)


@pytest.mark.parametrize(("raw", "expected"), [
    ("", UnitSpec("", 1.0, 1.0, "")),
    ("   ", UnitSpec("", 1.0, 1.0, "")),
    ("hundreds", UnitSpec("", 1.0, 100.0, "")),
    ("thousands", UnitSpec("", 1.0, 1000.0, "")),
    ("1,000s", UnitSpec("", 1.0, 1000.0, "")),
    ("'000", UnitSpec("", 1.0, 1000.0, "")),
    ("'000s", UnitSpec("", 1.0, 1000.0, "")),
    ("\u2019000", UnitSpec("", 1.0, 1000.0, "")),
    ("000s", UnitSpec("", 1.0, 1000.0, "")),
    ("(thousands)", UnitSpec("", 1.0, 1000.0, "")),
    ("millions", UnitSpec("", 1.0, 1e6, "")),
    ("mn", UnitSpec("", 1.0, 1e6, "")),
    ("mio", UnitSpec("", 1.0, 1e6, "")),
    ("billions", UnitSpec("", 1.0, 1e9, "")),
    ("bn", UnitSpec("", 1.0, 1e9, "")),
    ("trillions", UnitSpec("", 1.0, 1e12, "")),
    ("population", UnitSpec("", 1.0, 1.0, "")),
    ("per 1,000", UnitSpec("", 1.0, 1e-3, "")),
    ("per 1,000 population", UnitSpec("", 1.0, 1e-3, "")),
    ("per 10,000 residents", UnitSpec("", 1.0, 1e-4, "")),
    ("/1,000 population", UnitSpec("", 1.0, 1e-3, "")),
    ("rate per 100,000", UnitSpec("", 1.0, 1e-5, "")),
    ("rate per 10,000", UnitSpec("", 1.0, 1e-4, "")),
    ("rate per 1,000 inhabitants", UnitSpec("", 1.0, 1e-3, "")),
    ("per 1\u00a0000", UnitSpec("", 1.0, 1e-3, "")),
    ("per 1000", UnitSpec("", 1.0, 1e-3, "")),
    ("per thousand", UnitSpec("", 1.0, 1e-3, "")),
    ("/1,000", UnitSpec("", 1.0, 1e-3, "")),
    ("\u2030", UnitSpec("", 1.0, 1e-3, "")),
    ("per 10,000", UnitSpec("", 1.0, 1e-4, "")),
    ("per 100,000", UnitSpec("", 1.0, 1e-5, "")),
    ("per million", UnitSpec("", 1.0, 1e-6, "")),
    ("ppm", UnitSpec("", 1.0, 1e-6, "")),
    ("%", UnitSpec("", 1.0, 1e-2, "")),
    ("percent", UnitSpec("", 1.0, 1e-2, "")),
    ("pp", UnitSpec("percentage_points", 1.0, 1.0, "percentage points")),
    ("per 100", UnitSpec("", 1.0, 1e-2, "")),
    ("per capita", UnitSpec("", 1.0, 1.0, "")),
])
def test_resolve_pure_scales_and_rates(raw: str, expected: UnitSpec) -> None:
    assert resolve_unit(raw) == expected


@pytest.mark.parametrize(("raw", "family", "number_scale", "symbol"), [
    ("£'000", "GBP", 1000.0, "£"),
    ("£m", "GBP", 1e6, "£"),
    ("£mn", "GBP", 1e6, "£"),
    ("£bn", "GBP", 1e9, "£"),
    ("£ millions", "GBP", 1e6, "£"),
    ("GBP millions", "GBP", 1e6, "£"),
    ("€ millions", "EUR", 1e6, "€"),
    ("EUR billions", "EUR", 1e9, "€"),
    ("$ billions", "USD", 1e9, "$"),
    ("USD millions", "USD", 1e6, "$"),
    ("MKD thousands", "MKD", 1000.0, "MKD"),
    ("thousand tonnes", "mass", 1000.0, "t"),
    ("million miles", "length", 1e6, "mi"),
    ("billion km", "length", 1e9, "km"),
    ("kWh per capita", "energy", 1.0, "kWh"),
    ("kWh / person", "energy", 1.0, "kWh"),
    ("£ per 1,000", "GBP", 1e-3, "£"),
    ("million cubic metres per resident", "volume", 1e6, "m3"),
    ("tCO2", "CO2", 1.0, "tCO2"),
    ("tCO\u2082", "CO2", 1.0, "tCO2"),
    ("t CO2e", "CO2e", 1.0, "tCO2e"),
    ("ktCO2e", "CO2e", 1.0, "ktCO2e"),
    ("MtCO2", "CO2", 1.0, "MtCO2"),
    ("Mt CO2", "CO2", 1.0, "MtCO2"),
    ("MtCO2e", "CO2e", 1.0, "MtCO2e"),
    ("Mt CO2e", "CO2e", 1.0, "MtCO2e"),
    ("megatonnes CO2e", "CO2e", 1.0, "MtCO2e"),
    ("thousand tCO2", "CO2", 1000.0, "tCO2"),
    ("t CO2e per 1,000 population", "CO2e", 1e-3, "tCO2e"),
    ("€/kWh", "EUR/energy", 1.0, "€/kWh"),
    ("€/MWh", "EUR/energy", 1.0, "€/MWh"),
    ("€/thousand kWh", "EUR/energy", 0.001, "€/kWh"),
    ("thousand €/kWh", "EUR/energy", 1000.0, "€/kWh"),
    ("£m/km", "GBP/length", 1e6, "£/km"),
    ("tCO2/MWh", "CO2/energy", 1.0, "tCO2/MWh"),
])
def test_resolve_combined_units_and_suffixes(raw: str, family: str, number_scale: float, symbol: str) -> None:
    spec = resolve_unit(raw)

    assert spec is not None
    assert (spec.family, spec.number_scale, spec.symbol) == (family, number_scale, symbol)


@pytest.mark.parametrize(("total_val", "total_unit", "count_val", "count_unit", "expected", "unit"), [
    # Dimensionless scales and rates.
    (120.0, "", 40.0, "", 3.0, ""),
    (4.5, "billions", 3.0, "millions", 1500.0, ""),
    (500.0, "", 2.5, "per 1,000", 200000.0, ""),
    (12.0, "thousands", 4.0, "", 3000.0, ""),
    (12.0, "'000", 4.0, "", 3000.0, ""),
    (12.0, "hundreds", 6.0, "", 200.0, ""),
    # Same-family energy, power, mass, volume, length, area and currency cancellation.
    (3.0, "GWh", 1500.0, "kWh", 2000.0, ""),
    (2.0, "TWh", 4.0, "MWh", 500000.0, ""),
    (6.0, "GWh", 2000.0, "kWh per capita", 3000.0, ""),
    (6.0, "GWh", 2000.0, "kWh / person", 3000.0, ""),
    (5.0, "GJ", 2.0, "MJ", 2500.0, ""),
    (3.0, "ГВтч", 1500.0, "кВтч", 2000.0, ""),
    (4.0, "MW", 500.0, "kW", 8.0, ""),
    (3.0, "t", 500.0, "kg", 6.0, ""),
    (2.0, "Mt", 4.0, "kt", 500.0, ""),
    (3.0, "tonnes", 1500.0, "grams", 2000.0, ""),
    (3.0, "т", 500.0, "кг", 6.0, ""),
    (2.0, "ML", 4000.0, "L", 500.0, ""),
    (2500.0, "mL", 5.0, "L", 0.5, ""),
    (1.0, "ML", 2.0, "mL", 500000000.0, ""),
    (3.0, "m³", 1500.0, "L", 2.0, ""),
    (4.0, "km", 500.0, "m", 8.0, ""),
    (3.0, "m", 600.0, "mm", 5.0, ""),
    (2.0, "ha", 5000.0, "m2", 4.0, ""),
    (3.0, "km²", 150.0, "ha", 2.0, ""),
    (2.0, "ха", 5000.0, "м2", 4.0, ""),
    (2.5, "£ millions", 5000.0, "pence", 50000.0, ""),
    (3.0, "£", 150.0, "pence", 2.0, ""),
    (1.5, "€ millions", 3000.0, "euro cents", 50000.0, ""),
    (1.0, "$ billions", 5000.0, "us cents", 20000000.0, ""),
    (9.0, "billion km", 3.0, "million km", 3000.0, ""),
    # Physical or currency over pure number scale keeps symbol and does not distort base units.
    (150.0, "£ millions", 50.0, "millions", 3.0, "£"),
    (12.0, "£'000", 4.0, "", 3000.0, "£"),
    (60.0, "GWh", 30.0, "thousands", 0.002, "GWh"),
    (120.0, "million miles", 30.0, "millions", 4.0, "mi"),
    # Cross-family physical units.
    (100.0, "GWh", 25.0, "km2", 4.0, "GWh/km2"),
    (10.0, "million tonnes", 2.0, "thousand ha", 5000.0, "t/ha"),
    (20.0, "thousands", 4.0, "km2", 5000.0, "per km2"),
    (12.0, "1,000s", 4.0, "population", 3000.0, ""),
    (500.0, "", 2.5, "per 1,000 population", 200000.0, ""),
    (50.0, "", 25.0, "rate per 100,000", 200000.0, ""),
    (6.0, "pp", 2.0, "percentage points", 3.0, ""),
    (3.0, "ktCO2", 1500.0, "tCO2", 2.0, ""),
    (3.0, "kt CO2e", 1500.0, "t CO2e", 2.0, ""),
    (60.0, "tCO2", 30.0, "1,000s", 0.002, "tCO2"),
    (250.0, "€/MWh", 0.25, "€/kWh", 1.0, ""),
    (500.0, "€/thousand kWh", 0.5, "€/kWh", 1.0, ""),
    (2.0, "thousand €/kWh", 500.0, "€/kWh", 4.0, ""),
    (3.0, "£m/km", 2.0, "", 1.5e6, "£/km"),
    (0.30, "€/kWh", 2.0, "", 0.15, "€/kWh"),
])
def test_per_unit_scales_and_units(total_val: float, total_unit: str, count_val: float, count_unit: str,
                                   expected: float, unit: str) -> None:
    res = per_unit(total_val, total_unit, count_val, count_unit)

    assert isinstance(res, OperationResult)
    assert (res.name, res.kind, res.unit) == ("per_unit", "number", unit)
    assert res.value == pytest.approx(expected)


def test_ml_versus_ML_is_case_sensitive() -> None:
    mega = resolve_unit("ML")
    milli = resolve_unit("mL")
    mt_co2 = resolve_unit("MtCO2")
    mt_co2e = resolve_unit("MtCO2e")

    assert mega is not None and milli is not None and mt_co2 is not None and mt_co2e is not None
    assert mega.base_factor == pytest.approx(1e6)
    assert milli.base_factor == pytest.approx(1e-3)
    assert mt_co2.base_factor == pytest.approx(1e12)
    assert mt_co2e.base_factor == pytest.approx(1e12)
    assert resolve_unit("Ml") is None


@pytest.mark.parametrize("bad_unit", [
    "widgets", "furlongs", "kWh per widget", "widgets per capita", "cents", "unknown unit", "£foo",
    "thousands millions", "million unknown", "(a)(b)", "per widget", "per 1,000 widgets", "rate per widget",
    "thousands / millions", "thousands / €", "€ / thousands", "MTCO2e", "MT CO2e", "mtCO2e", "MTCO2",
    "mtco2", "mt co2",
])
def test_unknown_unit_returns_tool_error_with_closest_matches(bad_unit: str) -> None:
    err = per_unit(10.0, bad_unit, 2.0, "")
    err_second = per_unit(10.0, "", 2.0, bad_unit)

    assert err == err_second
    assert isinstance(err, ToolError)
    assert (err.kind, err.field, err.wanted) == ("unknown_unit", "unit", bad_unit)
    assert len(err.closest) == SETTINGS.error_max_closest
    assert set(err.closest) <= set(KNOWN_UNITS)


def test_unknown_unit_offers_sensible_closest_candidate() -> None:
    err = per_unit(10.0, "kilowat", 2.0, "")

    assert isinstance(err, ToolError)
    assert err.closest[0] == "kilowatt"


def test_per_unit_error_paths() -> None:
    bad_cell = cell("b", "[z]", "[z]", kind="text")
    good = cell("a", 10.0, "10", unit="ML")

    assert per_unit(10.0, "GWh", 0.0, "kWh") == ToolError("divide_by_zero", 0, "args")
    assert PER_UNIT(OperationStep("p", "per_unit", ("a", "b")), (bad_cell, good), "stored") == ToolError(
        "not_a_number", 0, "args", "[z]")
    assert PER_UNIT(OperationStep("p", "per_unit", ("a", "b")), (good, bad_cell), "stored") == ToolError(
        "not_a_number", 0, "args", "[z]")
    assert PER_UNIT(OperationStep("p", "per_unit", ("a",)), (good,), "stored") == ToolError(
        "wrong_operands", 0, "args")
