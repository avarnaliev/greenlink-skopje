"""Boundary tests and mutant table for dates and geometry operations (A6 #688): date ordering, leap-year
anniversaries, day-first vs unambiguous month-first dates, xlsx date fallback, CRS refusal, Web Mercator trap,
Great Britain vs Ireland/France boundary, exact BNG vs UTM selection, UTM equator/span boundaries, hole orientation,
unit divisors, compensated summation, and item/vertex limits. Invented values only.

Mutant table:
| ID  | Boundary / Target              | Mutant survived without guard                | Test |
|-----|--------------------------------|----------------------------------------------|------|
| M01 | `end < start` vs `<=`          | refusing same-day `0` or returning negative  | `test_m01_end_before_start` |
| M02 | Exclusive start day count      | adding `+1` inclusive in `days_between`      | `test_m02_days_exclusive` |
| M03 | Pre-anniversary year decrement | omitting `years -= 1` when anniversary > end | `test_m03_pre_anniversary` |
| M04 | Leap-day anniversary order     | non-monotonic Feb 29 across non-leap year    | `test_m04_leap_anniversary` |
| M05 | Day-first vs unambiguous MDY   | parsing `04/05/2024` as MDY or refusing MDY  | `test_m05_dmy_and_mdy` |
| M06 | xlsx numeric stored fallback   | refusing float/None `stored` + ISO `shown`   | `test_m06_xlsx_date_fallback` |
| M07 | Mode-independent date reading  | switching date source on `values="shown"`    | `test_m07_date_mode_invariant` |
| M08 | Web Mercator & foot refusal    | accepting `EPSG:3857`/`EPSG:2263` as metres  | `test_m08_refuse_non_metric` |
| M09 | GB polygon vs Ireland/France   | wide GB box catching Dublin/Amiens or UTM    | `test_m09_gb_vs_utm_boundary` |
| M10 | UTM equator-crossing continuity| switching false northing per vertex at lat=0 | `test_m10_utm_equator_cross` |
| M11 | UTM half-span guard (`<= 6.0`°)| using `< 6.0` or omitting span guard         | `test_m11_utm_span_guard` |
| M12 | Hole orientation and oversize  | signing holes wrong or negative area         | `test_m12_holes_and_oversize` |
| M13 | Unit divisors & full precision | wrong `ha`/`km2`/`km` factor or rounding     | `test_m13_units_precision` |
| M14 | Compensated summation (`fsum`) | plain `sum()` losing tiny areas next to 1e16 | `test_m14_fsum_geometry` |
| M15 | `geometry_max_items` boundary  | `>=` instead of `>` on exact item limit      | `test_m15_items_limit` |
| M16 | `geometry_max_vertices` limit  | `>=` instead of `>` or missing polygon cap   | `test_m16_vertices_limit` |
"""

from dataclasses import replace

import pytest

from genai_skopje.geo import polygon_area, utm_zone, wgs84_to_bng, wgs84_to_utm
from genai_skopje.locators import Cell, Column, Key
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (Cited, Geometry, LookupResult, OperationResult, OperationStep, Series,
                                         Subject, ToolError, Value)
from genai_skopje.tools.geometry import geometry_executors

SETTINGS = load_tool_settings()
EXECUTORS = geometry_executors(SETTINGS)


def rec_date(step: str, raw: str, shown: str | None = None) -> LookupResult:
    display = raw if shown is None else shown
    cited = Cited("SRC_M", Key("id", "R1"), display)
    return LookupResult(step, (Value("date", raw, display, "", Subject("SRC_M", row="id=R1"), cited),))


def cell_date(step: str, stored: str | float | None, shown: str, ref: str = "B2") -> LookupResult:
    cited = Cited("SRC_M", Cell("Sheet", ref), shown)
    return LookupResult(step, (Value("date", stored, shown, "", Subject("SRC_M", "Sheet", "", "Row"), cited),))


def geom(step: str, kind: str, coords: tuple, crs: str = "EPSG:27700") -> LookupResult:
    cited = Cited("SRC_M", Key("id", step), kind)
    return LookupResult(step, (Value("geometry", None, kind, "", Subject("SRC_M", row=f"id={step}"), cited,
                                     Geometry(kind, coords, crs)),))


def run_date(name: str, a: LookupResult, b: LookupResult, values: str = "stored") -> OperationResult | ToolError:
    return EXECUTORS[name](OperationStep("m", name, (a.step, b.step)), (a, b), values)


def run_geo(name: str, operand: LookupResult, unit: str | None = None,
            executors: dict | None = None) -> OperationResult | ToolError:
    table = EXECUTORS if executors is None else executors
    chosen = ("m2" if name == "area" else "m") if unit is None else unit
    return table[name](OperationStep("m", name, (operand.step,), chosen), (operand,), "stored")


def test_m01_end_before_start() -> None:
    same = run_date("days_between", rec_date("s", "2024-06-10"), rec_date("e", "2024-06-10"))
    before = run_date("days_between", rec_date("s", "2024-06-10"), rec_date("e", "2024-06-09"))

    assert isinstance(same, OperationResult) and same.value == 0
    assert isinstance(before, ToolError) and before.kind == "bad_date"


def test_m02_days_exclusive() -> None:
    res = run_date("days_between", rec_date("s", "2024-04-20"), rec_date("e", "2024-05-25"))

    assert res.value == 35


def test_m03_pre_anniversary() -> None:
    res = run_date("years_between", rec_date("s", "2022-09-15"), rec_date("e", "2024-03-10"))

    # 2022-09-15 -> 2023-09-15 (1 year), then 2023-09-15 -> 2024-03-10 is 177 days out of 366 (2024 is leap).
    assert res.value == pytest.approx(1.0 + 177.0 / 366.0, rel=1e-12)


def test_m04_leap_anniversary() -> None:
    d0 = run_date("years_between", rec_date("s", "2024-02-29"), rec_date("e", "2025-02-27")).value
    d1 = run_date("years_between", rec_date("s", "2024-02-29"), rec_date("e", "2025-02-28")).value
    d2 = run_date("years_between", rec_date("s", "2024-02-29"), rec_date("e", "2025-03-01")).value

    assert d0 < d1 < d2
    assert d1 == pytest.approx(1.0)


def test_m05_dmy_and_mdy() -> None:
    # 04/05/2024 is 4 May 2024 (day-first), so to 25/05/2024 is 21 days (not 50).
    assert run_date("days_between", rec_date("s", "04/05/2024"), rec_date("e", "25/05/2024")).value == 21
    # 04/20/2024 is unambiguous month-first (20 April 2024), so to 25/05/2024 is 35 days.
    assert run_date("days_between", rec_date("s", "04/20/2024"), rec_date("e", "25/05/2024")).value == 35


def test_m06_xlsx_date_fallback() -> None:
    none_stored = cell_date("s", None, "2024-04-20")
    float_stored = cell_date("s", 45402.0, "2024-04-20")
    ok = cell_date("e", 45437.0, "2024-05-25", "C2")
    bad = cell_date("b", 45402.0, "not a date", "D2")

    assert run_date("days_between", none_stored, ok, values="stored").value == 35
    assert run_date("days_between", float_stored, ok, values="stored").value == 35
    assert run_date("days_between", float_stored, ok, values="shown").value == 35
    assert run_date("days_between", bad, ok, values="stored").kind == "bad_date"


def test_m07_date_mode_invariant() -> None:
    a = cell_date("s", "2024-01-01", "2024-01-05", "B2")
    b = cell_date("e", "2024-01-11", "2024-01-10", "C2")

    assert run_date("days_between", a, b, values="stored").value == 10
    assert run_date("days_between", a, b, values="shown").value == 10


@pytest.mark.parametrize("crs", ["EPSG:3857", "EPSG:2263"])
def test_m08_refuse_non_metric(crs: str) -> None:
    poly = geom("p", "Polygon", (((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)),), crs)

    assert run_geo("area", poly) == ToolError("unsupported_crs", 0, "args", crs)


def test_m09_gb_vs_utm_boundary() -> None:
    # Cornwall (-5.50, 50.15) is in GB -> exact BNG (differs from UTM); Dublin (-6.26, 53.35) & Amiens (2.30, 49.89)
    # are outside GB -> exact UTM (differs from BNG).
    cornwall = (((-5.50, 50.15), (-5.49, 50.15), (-5.49, 50.16), (-5.50, 50.16), (-5.50, 50.15)),)
    dublin = (((-6.26, 53.35), (-6.25, 53.35), (-6.25, 53.36), (-6.26, 53.36), (-6.26, 53.35)),)
    amiens = (((2.30, 49.89), (2.31, 49.89), (2.31, 49.90), (2.30, 49.90), (2.30, 49.89)),)

    cw_bng = polygon_area([[wgs84_to_bng(x, y) for x, y in ring] for ring in cornwall]) / 10_000.0
    cw_utm = polygon_area([[wgs84_to_utm(x, y, utm_zone(-5.495)) for x, y in ring] for ring in cornwall]) / 10_000.0
    assert abs(cw_bng - cw_utm) > 0.01
    assert run_geo("area", geom("cw", "Polygon", cornwall, "EPSG:4326"), unit="ha").value == pytest.approx(
        cw_bng, rel=1e-12)

    dub_utm = polygon_area([[wgs84_to_utm(x, y, utm_zone(-6.255)) for x, y in ring] for ring in dublin]) / 10_000.0
    ami_utm = polygon_area([[wgs84_to_utm(x, y, utm_zone(2.305)) for x, y in ring] for ring in amiens]) / 10_000.0
    assert run_geo("area", geom("dub", "Polygon", dublin, "EPSG:4326"), unit="ha").value == pytest.approx(
        dub_utm, rel=1e-12)
    assert run_geo("area", geom("ami", "Polygon", amiens, "EPSG:4326"), unit="ha").value == pytest.approx(
        ami_utm, rel=1e-12)

    south_ok = geom("s", "LineString", ((21.0, -79.9), (21.0, -80.0)), "EPSG:4326")
    south_polar = geom("sp", "LineString", ((21.0, -80.1), (21.0, -80.2)), "EPSG:4326")
    north_ok = geom("n", "LineString", ((21.0, 83.9), (21.0, 84.0)), "EPSG:4326")
    north_polar = geom("np", "LineString", ((21.0, 84.0), (21.0, 84.1)), "EPSG:4326")

    assert isinstance(run_geo("length", south_ok), OperationResult)
    assert run_geo("length", south_polar) == ToolError("unsupported_crs", 0, "args", "EPSG:4326")
    assert isinstance(run_geo("length", north_ok), OperationResult)
    assert run_geo("length", north_polar) == ToolError("unsupported_crs", 0, "args", "EPSG:4326")


def test_m10_utm_equator_cross() -> None:
    # Polygon straddling the equator on 21°E: 0.02° tall (~2.21 km) x 0.01° wide (~1.11 km) ≈ 246 ha.
    box = (((21.0, -0.01), (21.01, -0.01), (21.01, 0.01), (21.0, 0.01), (21.0, -0.01)),)
    res = run_geo("area", geom("eq", "Polygon", box, "EPSG:4326"), unit="ha")

    assert isinstance(res, OperationResult)
    assert res.value == pytest.approx(246.0, rel=0.02)


def test_m11_utm_span_guard() -> None:
    # Zone 34 central meridian is 21°E: 15°E..27°E is exact 6.0° half-span (ok), 14.9°E..27.1°E exceeds 6.0°.
    at_limit = geom("ok", "LineString", ((15.0, 0.0), (27.0, 0.0)), "EPSG:4326")
    over_limit = geom("bad", "LineString", ((14.9, 0.0), (27.1, 0.0)), "EPSG:4326")

    assert isinstance(run_geo("length", at_limit), OperationResult)
    assert run_geo("length", over_limit) == ToolError("unsupported_crs", 0, "args", "EPSG:4326")


def test_m12_holes_and_oversize() -> None:
    outer = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0))
    hole_ccw = ((2.0, 2.0), (5.0, 2.0), (5.0, 5.0), (2.0, 5.0), (2.0, 2.0))
    hole_cw = hole_ccw[::-1]
    oversize = ((0.0, 0.0), (11.0, 0.0), (11.0, 11.0), (0.0, 11.0), (0.0, 0.0))

    assert run_geo("area", geom("a", "Polygon", (outer, hole_ccw))).value == pytest.approx(91.0)
    assert run_geo("area", geom("b", "Polygon", (outer, hole_cw))).value == pytest.approx(91.0)
    assert run_geo("area", geom("c", "Polygon", (outer, oversize))) == ToolError("malformed", 0, "args")


def test_m13_units_precision() -> None:
    # 1 m x 3 m rectangle: 3 m2 = 0.0003 ha = 3e-6 km2; 1/3 m line in km.
    rect = geom("r", "Polygon", (((0.0, 0.0), (1.0, 0.0), (1.0, 3.0), (0.0, 3.0), (0.0, 0.0)),))
    seg = geom("l", "LineString", ((0.0, 0.0), (1.0 / 3.0, 0.0)))

    assert run_geo("area", rect, unit="m2").value == pytest.approx(3.0, rel=1e-12)
    assert run_geo("area", rect, unit="ha").value == pytest.approx(3.0 / 10_000.0, rel=1e-12)
    assert run_geo("area", rect, unit="km2").value == pytest.approx(3.0 / 1_000_000.0, rel=1e-12)
    assert run_geo("length", seg, unit="km").value == pytest.approx(1.0 / 3000.0, rel=1e-12)


def test_m14_fsum_geometry() -> None:
    big = Geometry("LineString", ((0.0, 0.0), (1e16, 0.0)), "EPSG:27700")
    tiny = Geometry("LineString", ((0.0, 0.0), (0.5, 0.0)), "EPSG:27700")
    series = LookupResult("s", series=Series("geometry", (big, tiny, tiny, tiny, tiny),
                                             Cited("SRC_M", Column("geometry"), "geometry")))

    assert run_geo("length", series, unit="m").value == 1e16 + 2.0


def test_m15_items_limit() -> None:
    limited = geometry_executors(replace(SETTINGS, geometry_max_items=2))
    seg = Geometry("LineString", ((0.0, 0.0), (10.0, 0.0)), "EPSG:27700")
    cited = Cited("SRC_M", Column("geometry"), "geometry")
    two = LookupResult("s2", series=Series("geometry", (seg, seg), cited))
    three = LookupResult("s3", series=Series("geometry", (seg, seg, seg), cited))

    assert run_geo("length", two, executors=limited).value == pytest.approx(20.0)
    assert run_geo("length", three, executors=limited) == ToolError("over_limit", 0, "args", "3")


def test_m16_vertices_limit() -> None:
    limited = geometry_executors(replace(SETTINGS, geometry_max_vertices=5))
    poly_5 = geom("p5", "Polygon", (((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)),))
    poly_6 = geom("p6", "Polygon", (((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (5.0, 12.0), (0.0, 10.0), (0.0, 0.0)),))
    line_5 = geom("l5", "LineString", tuple((float(i), 0.0) for i in range(5)))
    line_6 = geom("l6", "LineString", tuple((float(i), 0.0) for i in range(6)))

    assert run_geo("area", poly_5, executors=limited).value == pytest.approx(100.0)
    assert run_geo("area", poly_6, executors=limited) == ToolError("over_limit", 0, "args", "6")
    assert run_geo("length", line_5, executors=limited).value == pytest.approx(4.0)
    assert run_geo("length", line_6, executors=limited) == ToolError("over_limit", 0, "args", "6")
