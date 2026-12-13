"""Specification tests for geometry area, length, CRS handling and registry integration (A6 #688).
Invented geometries and sources only."""

import math
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.geo import osgb36_to_bng, polygon_area, utm_zone, wgs84_to_bng, wgs84_to_utm
from genai_skopje.locators import Column, Key
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import (Cited, Geometry, LookupResult, OperationResult, OperationStep, QuestionNumber,
                                         Series, Subject, ToolError, Value)
from genai_skopje.tools.geometry import geometry_executors, make_executors, normalize_crs
from genai_skopje.tools.registry import ToolContext, load_toolset

SETTINGS = load_tool_settings()
EXECUTORS = geometry_executors(SETTINGS)

SQUARE_100M = (((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0), (0.0, 0.0)),)
HOLE_20M = ((20.0, 20.0), (20.0, 40.0), (40.0, 40.0), (40.0, 20.0), (20.0, 20.0))
SQUARE_WITH_HOLE = (SQUARE_100M[0], HOLE_20M)
LINE_1500M = ((0.0, 0.0), (300.0, 400.0), (300.0, 1400.0))


def geom_lookup(step: str, kind: str, coords: tuple, crs: str = "EPSG:27700", *, key_val: str = "Z-1") -> LookupResult:
    cited = Cited("SRC_G", Key("reference", key_val), kind)
    val = Value("geometry", None, kind, "", Subject("SRC_G", row=f"reference={key_val}"), cited,
                Geometry(kind, coords, crs))
    return LookupResult(step, (val,))


def geom_series(step: str, items: tuple[Geometry | None | str, ...]) -> LookupResult:
    cited = Cited("SRC_G", Column("geometry"), "geometry")
    return LookupResult(step, series=Series("geometry", items, cited))


def run(name: str, *operands: object, unit: str | None = None, values: str = "stored",
        executors: dict | None = None) -> OperationResult | ToolError:
    table = EXECUTORS if executors is None else executors
    default_unit = "m2" if name == "area" else "m"
    args = tuple(getattr(op, "step", "q:1") for op in operands)
    return table[name](OperationStep("g", name, args, default_unit if unit is None else unit), operands, values)


@pytest.mark.parametrize(("raw", "expected"), [
    ("EPSG:27700", "EPSG:27700"),
    ("  epsg:4326  ", "EPSG:4326"),
    ("urn:ogc:def:crs:EPSG::27700", "EPSG:27700"),
    ("urn:ogc:def:crs:EPSG:9.9:32634", "EPSG:32634"),
    ("http://www.opengis.net/def/crs/EPSG/0/3035", "EPSG:3035"),
    ("https://www.opengis.net/def/crs/EPSG/0/4326", "EPSG:4326"),
    ("OGC:CRS84", "OGC:CRS84"),
    ("CRS84", "OGC:CRS84"),
    ("urn:ogc:def:crs:OGC:1.3:CRS84", "OGC:CRS84"),
    ("http://www.opengis.net/def/crs/OGC/1.3/CRS84", "OGC:CRS84"),
    ("custom:local", "custom:local"),
])
def test_normalize_crs_canonicalizes_common_forms(raw: str, expected: str) -> None:
    assert normalize_crs(raw) == expected


@pytest.mark.parametrize("crs", [
    "EPSG:27700", "EPSG:32634", "EPSG:32734", "EPSG:25832", "EPSG:3035", "EPSG:3067", "EPSG:3909", "EPSG:31277",
    "EPSG:6316", "urn:ogc:def:crs:EPSG::27700", "http://www.opengis.net/def/crs/EPSG/0/2154",
])
def test_area_in_metric_projected_crs(crs: str) -> None:
    poly = geom_lookup("p", "Polygon", SQUARE_100M, crs)

    res_m2 = run("area", poly, unit="m2")
    res_ha = run("area", poly, unit="ha")
    res_km2 = run("area", poly, unit="km2")

    assert isinstance(res_m2, OperationResult)
    assert (res_m2.value, res_m2.unit) == (pytest.approx(10_000.0), "m2")
    assert (res_ha.value, res_ha.unit) == (pytest.approx(1.0), "ha")
    assert (res_km2.value, res_km2.unit) == (pytest.approx(0.01), "km2")
    assert res_m2.cites == (poly.values[0].cited,)
    assert res_m2.subject == Subject("SRC_G", row="reference=Z-1")


def test_area_handles_holes_3d_coords_multipolygon_and_series() -> None:
    holed = geom_lookup("h", "Polygon", SQUARE_WITH_HOLE, "EPSG:27700")
    poly_3d = geom_lookup("p3", "Polygon",
                          (((0.0, 0.0, 12.0), (10.0, 0.0, 14.0), (10.0, 20.0, 16.0), (0.0, 20.0, 18.0),
                            (0.0, 0.0, 12.0)),), "EPSG:27700")
    multi = geom_lookup("mp", "MultiPolygon", (SQUARE_100M, SQUARE_WITH_HOLE), "EPSG:27700")
    series = geom_series("col", (
        Geometry("Polygon", SQUARE_100M, "EPSG:27700"),
        None,
        Geometry("Polygon", SQUARE_WITH_HOLE, "EPSG:27700"),
    ))

    assert run("area", holed, unit="m2").value == pytest.approx(9_600.0)
    assert run("area", poly_3d, unit="m2").value == pytest.approx(200.0)
    assert run("area", multi, unit="m2").value == pytest.approx(19_600.0)
    res_col = run("area", series, unit="ha")
    assert isinstance(res_col, OperationResult)
    assert (res_col.value, res_col.unit) == (pytest.approx(1.96), "ha")
    assert res_col.cites == (series.series.cited,)
    assert res_col.subject is None


def test_length_in_metric_crs_linestring_multiline_3d_and_series() -> None:
    line = geom_lookup("l", "LineString", LINE_1500M, "EPSG:27700")
    line_3d = geom_lookup("l3", "LineString", ((0.0, 0.0, 5.0), (30.0, 40.0, 99.0)), "EPSG:6316")
    multi = geom_lookup("ml", "MultiLineString", (LINE_1500M, ((0.0, 0.0), (500.0, 0.0))), "EPSG:27700")
    series = geom_series("col", (
        Geometry("LineString", LINE_1500M, "EPSG:27700"),
        None,
        Geometry("LineString", ((0.0, 0.0), (500.0, 0.0)), "EPSG:27700"),
    ))

    res_m = run("length", line, unit="m")
    res_km = run("length", line, unit="km")
    assert (res_m.value, res_m.unit) == (pytest.approx(1500.0), "m")
    assert (res_km.value, res_km.unit) == (pytest.approx(1.5), "km")
    assert run("length", line_3d, unit="m").value == pytest.approx(50.0)
    assert run("length", multi, unit="km").value == pytest.approx(2.0)
    res_col = run("length", series, unit="km")
    assert (res_col.value, res_col.unit) == (pytest.approx(2.0), "km")
    assert res_col.cites == (series.series.cited,)
    assert res_col.subject is None


def test_wgs84_and_osgb36_reproject_in_great_britain_and_utm_elsewhere() -> None:
    # Invented boxes in Great Britain (Midlands, Cornwall, Shetland) -> exact BNG projection (not UTM).
    for label, lon0, lat0 in (("gb", -1.50, 52.50), ("cornwall", -5.50, 50.15), ("shetland", -1.15, 60.15)):
        box = (((lon0, lat0), (lon0 + 0.01, lat0), (lon0 + 0.01, lat0 + 0.01),
                (lon0, lat0 + 0.01), (lon0, lat0)),)
        expected_bng = polygon_area([[wgs84_to_bng(x, y) for x, y in ring] for ring in box]) / 10_000.0
        expected_osgb = polygon_area([[osgb36_to_bng(x, y) for x, y in ring] for ring in box]) / 10_000.0
        assert run("area", geom_lookup(label, "Polygon", box, "EPSG:4326"), unit="ha").value == pytest.approx(
            expected_bng, rel=1e-12)
        assert run("area", geom_lookup(label + "_84", "Polygon", box, "OGC:CRS84"), unit="ha").value == pytest.approx(
            expected_bng, rel=1e-12)
        assert run("area", geom_lookup(label + "_36", "Polygon", box, "EPSG:4277"), unit="ha").value == pytest.approx(
            expected_osgb, rel=1e-12)

    # Invented boxes outside Great Britain (Ireland, Northern Ireland, northern France, Skopje) -> exact WGS84/UTM.
    for label, lon0, lat0 in (("dublin", -6.26, 53.35), ("belfast", -5.93, 54.60),
                              ("amiens", 2.30, 49.89), ("calais", 1.85, 50.95), ("skopje", 21.40, 42.00)):
        box = (((lon0, lat0), (lon0 + 0.01, lat0), (lon0 + 0.01, lat0 + 0.01),
                (lon0, lat0 + 0.01), (lon0, lat0)),)
        zone = utm_zone(lon0 + 0.005)
        expected_utm = polygon_area([[wgs84_to_utm(x, y, zone, northern=True) for x, y in ring]
                                     for ring in box]) / 10_000.0
        assert run("area", geom_lookup(label, "Polygon", box, "EPSG:4326"), unit="ha").value == pytest.approx(
            expected_utm, rel=1e-12)

    # Invented 0.01° north-south line at the equator on central meridian 21°E ≈ 1.105 km.
    eq_line = geom_lookup("eq", "LineString", ((21.0, 0.0), (21.0, 0.01)), "EPSG:4326")
    assert run("length", eq_line, unit="km").value == pytest.approx(1.1053, rel=0.01)


_BNG_REFERENCE_POINTS: tuple[tuple[str, float, float], ...] = (
    ("lands_end", -5.713, 50.066), ("scilly", -6.310, 49.914), ("lizard", -5.207, 49.960),
    ("wight", -1.300, 50.600), ("dover", 1.313, 51.128), ("south_foreland", 1.372, 51.140),
    ("lowestoft", 1.758, 52.478), ("cromer", 1.300, 52.931), ("berwick", -2.005, 55.769),
    ("peterhead", -1.785, 57.509), ("muckle_flugga", -0.885, 60.856), ("foula", -2.071, 60.138),
    ("fair_isle", -1.630, 59.534), ("orkney", -2.960, 58.981), ("lewis", -6.385, 58.209),
    ("barra", -7.488, 56.954), ("st_kilda", -8.584, 57.816), ("tiree", -6.900, 56.500),
    ("islay_bowmore", -6.290, 55.760), ("islay_sw", -6.320, 55.590), ("mull_of_kintyre", -5.790, 55.300),
    ("portpatrick", -5.115, 54.843), ("anglesey", -4.633, 53.309), ("bardsey", -4.787, 52.761),
    ("st_davids", -5.266, 51.882), ("grassholm", -5.480, 51.730), ("lundy", -4.667, 51.178),
    ("isle_of_man", -4.481, 54.150), ("liverpool", -2.991, 53.408), ("london", -0.128, 51.507),
    ("edinburgh", -3.188, 55.953),
)
_UTM_REFERENCE_POINTS: tuple[tuple[str, float, float], ...] = (
    ("dublin", -6.260, 53.350), ("belfast", -5.930, 54.600), ("rathlin", -6.200, 55.290),
    ("malin_head", -7.370, 55.380), ("ards", -5.442, 54.458), ("wexford", -6.463, 52.337),
    ("amiens", 2.300, 49.890), ("calais", 1.859, 50.951), ("dunkirk", 2.377, 51.034),
    ("boulogne", 1.613, 50.726), ("le_havre", 0.108, 49.494), ("cherbourg", -1.622, 49.634),
    ("jersey", -2.131, 49.214), ("guernsey", -2.589, 49.456), ("alderney", -2.205, 49.717),
    ("skopje", 21.430, 41.990),
)


def _square_005(lon: float, lat: float) -> tuple:
    h = 0.0025
    return (((lon - h, lat - h), (lon + h, lat - h), (lon + h, lat + h), (lon - h, lat + h), (lon - h, lat - h)),)


@pytest.mark.parametrize(("name", "lon", "lat"), _BNG_REFERENCE_POINTS, ids=lambda x: str(x))
def test_gb_reference_points_project_via_bng(name: str, lon: float, lat: float) -> None:
    box = _square_005(lon, lat)
    expected = polygon_area([[wgs84_to_bng(x, y) for x, y in ring] for ring in box]) / 10_000.0
    assert run("area", geom_lookup(name, "Polygon", box, "EPSG:4326"), unit="ha").value == pytest.approx(
        expected, rel=1e-12)


@pytest.mark.parametrize(("name", "lon", "lat"), _UTM_REFERENCE_POINTS, ids=lambda x: str(x))
def test_non_gb_reference_points_project_via_utm(name: str, lon: float, lat: float) -> None:
    box = _square_005(lon, lat)
    zone = utm_zone(lon)
    expected = polygon_area([[wgs84_to_utm(x, y, zone, northern=True) for x, y in ring] for ring in box]) / 10_000.0
    assert run("area", geom_lookup(name, "Polygon", box, "EPSG:4326"), unit="ha").value == pytest.approx(
        expected, rel=1e-12)


def test_polygon_spanning_dublin_and_liverpool_projects_via_utm() -> None:
    box = (((-6.260, 53.350), (-2.991, 53.350), (-2.991, 53.408), (-6.260, 53.408), (-6.260, 53.350)),)
    zone = utm_zone((-6.260 - 2.991) / 2.0)
    expected = polygon_area([[wgs84_to_utm(x, y, zone, northern=True) for x, y in ring] for ring in box]) / 10_000.0
    assert run("area", geom_lookup("cross", "Polygon", box, "EPSG:4326"), unit="ha").value == pytest.approx(
        expected, rel=1e-12)


@pytest.mark.parametrize("crs", ["EPSG:3857", "EPSG:2263", "EPSG:28992", "EPSG:3879", "EPSG:99999", "LOCAL_GRID"])
def test_unsupported_crs_is_refused_never_guessed(crs: str) -> None:
    import genai_skopje.tools.geometry as tg_mod

    assert not hasattr(tg_mod, "_METRIC_EPSG")
    assert not hasattr(tg_mod, "_WGS84_CRS")
    poly = geom_lookup("p", "Polygon", SQUARE_100M, crs)
    line = geom_lookup("l", "LineString", LINE_1500M, crs)

    assert run("area", poly) == ToolError("unsupported_crs", 0, "args", crs)
    assert run("length", line) == ToolError("unsupported_crs", 0, "args", crs)


@pytest.mark.parametrize(("crs", "lon0", "lat0"), [
    ("EPSG:4269", -75.16, 39.95),
    ("EPSG:4258", 13.40, 52.52),
    ("EPSG:3906", 21.43, 41.99),
    ("EPSG:4979", 21.43, 41.99),
    ("EPSG:4999", -149.57, -17.53),
])
def test_verified_geographic_codes_from_epsg_toml_project_via_utm(crs: str, lon0: float, lat0: float) -> None:
    box = _square_005(lon0, lat0)
    zone = utm_zone(lon0)
    northern = lat0 >= 0.0
    expected = polygon_area([[wgs84_to_utm(x, y, zone, northern=northern) for x, y in ring] for ring in box]) / 10_000.0
    assert run("area", geom_lookup(crs, "Polygon", box, crs), unit="ha").value == pytest.approx(expected, rel=1e-12)


def test_geographic_crs_outside_valid_domain_is_refused() -> None:
    polar = geom_lookup("p", "Polygon", (((0.0, 85.0), (1.0, 85.0), (1.0, 86.0), (0.0, 86.0), (0.0, 85.0)),),
                        "EPSG:4326")
    wide = geom_lookup("w", "LineString", ((0.0, 10.0), (20.0, 10.0)), "EPSG:4326")
    osgb_outside = geom_lookup("o", "Polygon",
                               (((21.40, 42.00), (21.41, 42.00), (21.41, 42.01), (21.40, 42.01), (21.40, 42.00)),),
                               "EPSG:4277")

    assert run("area", polar) == ToolError("unsupported_crs", 0, "args", "EPSG:4326")
    assert run("length", wide) == ToolError("unsupported_crs", 0, "args", "EPSG:4326")
    assert run("area", osgb_outside) == ToolError("unsupported_crs", 0, "args", "EPSG:4277")


def test_wrong_geometry_kind_and_operand_errors() -> None:
    pt = geom_lookup("pt", "Point", (10.0, 20.0), "EPSG:27700")
    line = geom_lookup("l", "LineString", LINE_1500M, "EPSG:27700")
    poly = geom_lookup("p", "Polygon", SQUARE_100M, "EPSG:27700")
    text_val = LookupResult("t", (Value("text", "abc", "abc", "", Subject("SRC_G", row="id=1"),
                                        Cited("SRC_G", Key("id", "1"), "abc")),))
    empty_series = geom_series("es", (None, None))
    bad_series = geom_series("bs", ("not a geometry",))

    assert run("area", pt) == ToolError("wrong_operands", 0, "args", "Point")
    assert run("area", line) == ToolError("wrong_operands", 0, "args", "LineString")
    assert run("length", pt) == ToolError("wrong_operands", 0, "args", "Point")
    assert run("length", poly) == ToolError("wrong_operands", 0, "args", "Polygon")
    assert run("area", text_val) == ToolError("wrong_operands", 0, "args")
    assert run("area", QuestionNumber(1.0, "1")) == ToolError("wrong_operands", 0, "args")
    assert run("area", poly, poly) == ToolError("wrong_operands", 0, "args")
    assert run("area", empty_series) == ToolError("empty", 0, "args")
    assert run("area", bad_series) == ToolError("wrong_operands", 0, "args")
    with pytest.raises(ValueError, match="Unknown values mode"):
        run("area", poly, values="displayed")


def test_malformed_geometries_are_refused() -> None:
    short_ring = geom_lookup("sr", "Polygon", (((0.0, 0.0), (1.0, 0.0), (0.0, 0.0)),), "EPSG:27700")
    huge_hole = geom_lookup("hh", "Polygon", (
        ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0), (0.0, 0.0)),
        ((0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0), (0.0, 0.0)),
    ), "EPSG:27700")
    short_line = geom_lookup("sl", "LineString", ((0.0, 0.0),), "EPSG:27700")
    one_d = geom_lookup("d1", "LineString", ((0.0,), (1.0,)), "EPSG:27700")
    nan_line = geom_lookup("nl", "LineString", ((0.0, math.nan), (1.0, 1.0)), "EPSG:27700")
    bad_lon = geom_lookup("bl", "LineString", ((181.0, 0.0), (182.0, 0.0)), "EPSG:4326")
    bad_lat = geom_lookup("bt", "LineString", ((0.0, 91.0), (0.1, 91.0)), "EPSG:4326")

    for op_name, item in (("area", short_ring), ("area", huge_hole), ("length", short_line), ("length", one_d),
                          ("length", nan_line), ("length", bad_lon), ("length", bad_lat)):
        assert run(op_name, item) == ToolError("malformed", 0, "args")


def test_geometry_limits_return_over_limit() -> None:
    limited = geometry_executors(replace(SETTINGS, geometry_max_items=2, geometry_max_vertices=6))
    g1 = Geometry("LineString", ((0.0, 0.0), (1.0, 0.0)), "EPSG:27700")
    g3 = geom_series("s3", (g1, g1, g1))
    too_many_verts = geom_lookup("v", "LineString", tuple((float(i), 0.0) for i in range(7)), "EPSG:27700")

    assert run("length", g3, executors=limited) == ToolError("over_limit", 0, "args", "3")
    assert run("length", too_many_verts, executors=limited) == ToolError("over_limit", 0, "args", "7")


def test_make_executors_registers_with_load_toolset(tmp_path: Path) -> None:
    source = Source("SRC_1", "sources/SRC_1__zones.geojson", "Train", "zones.geojson", "City", "CC BY 4.0", 4,
                    "ab" * 32)
    context = ToolContext(tmp_path, load_reader_settings(), SETTINGS, None, {"SRC_1": source}, None)

    made = make_executors(context)
    assert set(made) == {"days_between", "years_between", "area", "length"}

    toolset = load_toolset(context)
    for name in ("days_between", "years_between", "area", "length"):
        assert toolset.executor(name) is not None
        assert toolset.unavailable(name, 1) is None


def test_osgb36_decided_by_canon_from_table_not_geodesic_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    import genai_skopje.tools.geometry as tg_mod
    from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE, VerifiedCrs

    gb_box = _square_005(-0.128, 51.507)
    patched = dict(VERIFIED_CRS_TABLE)
    patched["EPSG:4230"] = VerifiedCrs("EPSG:4230", "geographic", "degree", "EPSG:4230", 1.0, False, "ED50")
    patched["CUSTOM:OSGB36"] = VerifiedCrs("CUSTOM:OSGB36", "geographic", "degree", "EPSG:4277", 1.0, True, "OSGB36")
    monkeypatch.setattr(tg_mod, "VERIFIED_CRS_TABLE", patched)

    # Non-OSGB36 geographic CRS with geodesic_ok=False inside GB MUST NOT project via osgb36_to_bng:
    assert run("area", geom_lookup("ed50", "Polygon", gb_box, "EPSG:4230"), unit="ha") == ToolError(
        "unsupported_crs", 0, "args", "EPSG:4230"
    )
    # Alias with canon == "EPSG:4277" MUST project via osgb36_to_bng even if geodesic_ok=True:
    expected_osgb = polygon_area([[osgb36_to_bng(x, y) for x, y in ring] for ring in gb_box]) / 10_000.0
    res_alias = run("area", geom_lookup("osgb_alias", "Polygon", gb_box, "CUSTOM:OSGB36"), unit="ha")
    assert isinstance(res_alias, OperationResult) and res_alias.value == pytest.approx(expected_osgb, rel=1e-12)
