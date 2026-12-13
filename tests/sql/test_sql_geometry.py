import math
import struct

import pytest

from genai_skopje.sql.geometry import (GeomMetrics, extract_context_crs, geojson_metrics, gpkg_wkb_metrics,
                                       is_wkt_sample, wkt_metrics)

_PROJ_METRE_WKT = (
    'PROJCS["Projected / National Grid",GEOGCS["Datum",DATUM["D",SPHEROID["S",6378137,298.257223563]],'
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],UNIT["metre",1]]'
)
_PROJ_FOOT_WKT = (
    'PROJCRS["State Plane Feet",BASEGEOGCRS["NAD83",DATUM["NAD83",ELLIPSOID["GRS 1980",6378137,298.257222101,'
    'LENGTHUNIT["metre",1]]]],CONVERSION["SPCS"],CS[Cartesian,2],LENGTHUNIT["US survey foot",0.3048006096012192]]'
)
_GEOG_WKT2_WITH_ELLIPSOID_METRE = (
    'GEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,'
    'LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],ANGLEUNIT["degree",0.0174532925199433]]'
)


def _wkb_point(x: float, y: float, *, endian: str = "<", has_z: bool = False) -> bytes:
    code = 1001 if has_z else 1
    byte_order = 1 if endian == "<" else 0
    if has_z:
        return struct.pack(f"{endian}BIddd", byte_order, code, x, y, 5.0)
    return struct.pack(f"{endian}BIdd", byte_order, code, x, y)


def _wkb_linestring(pts: list[tuple[float, float]], *, endian: str = "<") -> bytes:
    byte_order = 1 if endian == "<" else 0
    buf = bytearray(struct.pack(f"{endian}BII", byte_order, 2, len(pts)))
    for x, y in pts:
        buf.extend(struct.pack(f"{endian}dd", x, y))
    return bytes(buf)


def _wkb_polygon(rings: list[list[tuple[float, float]]], *, endian: str = "<") -> bytes:
    byte_order = 1 if endian == "<" else 0
    buf = bytearray(struct.pack(f"{endian}BII", byte_order, 3, len(rings)))
    for ring in rings:
        buf.extend(struct.pack(f"{endian}I", len(ring)))
        for x, y in ring:
            buf.extend(struct.pack(f"{endian}dd", x, y))
    return bytes(buf)


def _wrap_gpkg(wkb: bytes, *, srs_id: int = 27700, empty: bool = False, envelope_code: int = 1) -> bytes:
    flags = (envelope_code << 1) | (0x10 if empty else 0) | 0x01
    env_doubles = {0: 0, 1: 4, 2: 6, 3: 6, 4: 8}[envelope_code]
    header = bytearray(struct.pack("<2sBBi", b"GP", 0, flags, srs_id))
    for _ in range(env_doubles):
        header.extend(struct.pack("<d", 0.0))
    return bytes(header) + wkb


def test_f2_unknown_crs_never_guesses_and_3857_and_wkt2_geogcrs_are_exact() -> None:
    # 1. Unknown CRS: NEVER guess lon/lat or planar metres! Area & length must be None, even in [-180..180].
    local_10x10 = {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]}
    m_unk = geojson_metrics(local_10x10, crs_hint=None)
    assert m_unk is not None and m_unk.geom_type == "Polygon" and m_unk.area_m2 is None
    assert geojson_metrics(local_10x10, crs_hint="CUSTOM:9999").area_m2 is None
    assert geojson_metrics(local_10x10, crs_hint="undefined").area_m2 is None
    assert wkt_metrics("POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))", crs_hint=None).area_m2 is None
    # Unlisted bare EPSG without WKT definition -> None; verified projected codes in epsg_crs.toml -> metres (27.11).
    assert geojson_metrics(local_10x10, crs_hint="EPSG:2263").area_m2 is None
    assert geojson_metrics(local_10x10, crs_hint="EPSG:28992").area_m2 is None
    assert geojson_metrics(local_10x10, crs_hint="EPSG:27700").area_m2 == pytest.approx(100.0)

    # 2. EPSG:3857 Web Mercator inverse projection: true ~100x100 m square at latitude 42.0 deg (~10,000 m^2, NOT 18,120).
    r = 6378137.0
    lat0 = math.radians(42.0)
    lon0 = math.radians(21.43)
    x0 = r * lon0
    y0 = r * math.log(math.tan(math.pi * 0.25 + lat0 * 0.5))
    # Web Mercator scale factor k = sec(lat0); 100 m ground side corresponds to 100 / cos(lat0) in EPSG:3857!
    step_3857 = 100.0 / math.cos(lat0)
    sq_3857 = {
        "type": "Polygon",
        "coordinates": [[[x0, y0], [x0 + step_3857, y0], [x0 + step_3857, y0 + step_3857], [x0, y0 + step_3857], [x0, y0]]],
    }
    m_3857 = geojson_metrics(sq_3857, crs_hint="EPSG:3857")
    assert m_3857 is not None and m_3857.area_m2 == pytest.approx(10000.0, rel=0.01)
    ln_3857 = {"type": "LineString", "coordinates": [[x0, y0], [x0 + step_3857, y0]]}
    assert geojson_metrics(ln_3857, crs_hint="EPSG:3857").length_m == pytest.approx(100.0, rel=0.01)

    # 3. WKT2 GEOGCRS containing ELLIPSOID[..., LENGTHUNIT["metre", 1]] must be treated as geographic degrees!
    deg_sq = {"type": "Polygon", "coordinates": [[[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01], [0.0, 0.0]]]}
    m_wkt2 = geojson_metrics(deg_sq, crs_hint=_GEOG_WKT2_WITH_ELLIPSOID_METRE)
    assert m_wkt2 is not None and m_wkt2.area_m2 == pytest.approx(1_230_877.0, rel=0.005)

    # 4. Projected WKT with non-metre linear unit (US survey foot) converts to exact m^2 and m!
    ft_sq = {"type": "Polygon", "coordinates": [[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]]}
    m_ft = geojson_metrics(ft_sq, crs_hint=_PROJ_FOOT_WKT)
    assert m_ft is not None and m_ft.area_m2 == pytest.approx(10000.0 * (0.3048006096012192 ** 2), rel=1e-6)


def test_geojson_planar_polygon_with_hole_and_linestring() -> None:
    poly = {
        "type": "Polygon",
        "coordinates": [
            [[300000, 400000], [300100, 400000], [300100, 400200], [300000, 400200], [300000, 400000]],
            [[300010, 400010], [300030, 400010], [300030, 400060], [300010, 400060], [300010, 400010]],
        ],
    }
    m = geojson_metrics(poly, crs_hint=_PROJ_METRE_WKT)
    assert isinstance(m, GeomMetrics)
    assert m.geom_type == "Polygon"
    assert m.area_m2 == pytest.approx(19000.0, rel=1e-9)
    assert m.length_m is None
    assert m.bbox == (300000.0, 400000.0, 300100.0, 400200.0)
    # RFC7946:CRS84 rejects out-of-bounds coordinates (> 180) as unknown -> None
    assert geojson_metrics(poly, crs_hint="RFC7946:CRS84").area_m2 is None

    line = {"type": "LineString", "coordinates": [[300000, 400000], [300300, 400400]]}
    lm = geojson_metrics(line, crs_hint=_PROJ_METRE_WKT)
    assert lm is not None and lm.length_m == pytest.approx(500.0, rel=1e-9)


def test_geojson_wgs84_polygon_and_linestring_accuracy() -> None:
    poly = {
        "type": "Polygon",
        "coordinates": [[[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01], [0.0, 0.0]]],
    }
    m = geojson_metrics(poly, crs_hint="RFC7946:CRS84")
    assert m is not None and m.area_m2 == pytest.approx(1_230_877.0, rel=0.005)

    line = {"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 0.0]]}
    lm = geojson_metrics(line, crs_hint="EPSG:4326")
    assert lm is not None and lm.length_m == pytest.approx(111_195.0, rel=0.005)


def test_geojson_multipolygon_multilinestring_point_collection_and_invalid() -> None:
    mp = {
        "type": "MultiPolygon",
        "coordinates": [
            [[[1000, 1000], [1010, 1000], [1010, 1010], [1000, 1010], [1000, 1000]]],
            [[[2000, 2000], [2020, 2000], [2020, 2010], [2000, 2010], [2000, 2000]]],
        ],
    }
    assert geojson_metrics(mp, crs_hint=_PROJ_METRE_WKT).area_m2 == pytest.approx(300.0)

    ml = {"type": "MultiLineString", "coordinates": [[[1000, 1000], [1010, 1000]], [[2000, 2000], [2000, 2025]]]}
    assert geojson_metrics(ml, crs_hint="+units=m").length_m == pytest.approx(35.0)

    pt = {"type": "Point", "coordinates": [21.43, 41.99]}
    assert geojson_metrics(pt) == GeomMetrics("Point", None, None, (21.43, 41.99, 21.43, 41.99))

    gc = {"type": "GeometryCollection", "geometries": [mp, ml, "bad"]}
    gcm = geojson_metrics(gc, crs_hint=_PROJ_METRE_WKT)
    assert gcm is not None and gcm.area_m2 == pytest.approx(300.0) and gcm.length_m == pytest.approx(35.0)

    assert geojson_metrics(None) is None
    assert geojson_metrics({"type": ""}) is None
    assert geojson_metrics({"type": "Polygon", "coordinates": []}, crs_hint="EPSG:4326") == GeomMetrics("Polygon", None, None, None)


def test_gpkg_wkb_metrics_and_wkt_metrics_with_wkt_crs() -> None:
    ring = [(300000.0, 400000.0), (300050.0, 400000.0), (300050.0, 400040.0), (300000.0, 400040.0), (300000.0, 400000.0)]
    hole = [(300010.0, 400010.0), (300020.0, 400010.0), (300020.0, 400020.0), (300010.0, 400020.0), (300010.0, 400010.0)]
    gpkg_poly = _wrap_gpkg(_wkb_polygon([ring, hole]), srs_id=27700, envelope_code=1)
    pm = gpkg_wkb_metrics(gpkg_poly, crs_hint=f"EPSG:27700 {_PROJ_METRE_WKT}")
    assert pm is not None and pm.geom_type == "Polygon" and pm.area_m2 == pytest.approx(1900.0, rel=1e-9)

    be_line = _wkb_linestring([(1000.0, 1000.0), (1003.0, 1004.0)], endian=">")
    lm = gpkg_wkb_metrics(be_line, crs_hint=_PROJ_METRE_WKT)
    assert lm is not None and lm.length_m == pytest.approx(5.0)

    ewkb_4326 = struct.pack("<BII", 1, 3 | 0x20000000, 4326) + _wkb_polygon([[(0.0, 0.0), (0.01, 0.0), (0.01, 0.01), (0.0, 0.01), (0.0, 0.0)]])[5:]
    assert gpkg_wkb_metrics(ewkb_4326).area_m2 == pytest.approx(1_230_877.0, rel=0.005)

    mp_wkt = "SRID=4326;MultiPolygon (((0 0, 0.01 0, 0.01 0.01, 0 0.01, 0 0)))"
    assert wkt_metrics(mp_wkt).area_m2 == pytest.approx(1_230_877.0, rel=0.005)
    assert wkt_metrics("LINESTRING Z (1000 1000 0, 1006 1008 5)", crs_hint=_PROJ_METRE_WKT).length_m == pytest.approx(10.0)
    assert is_wkt_sample([None, "524 393\"", "POINT (10 20)"])
    assert not is_wkt_sample(["hello", "123"])


def test_r004_non_auxiliary_mercator_is_unknown_and_false_northing_3857_stays_projected() -> None:
    sq = {"type": "Polygon", "coordinates": [[[2380000, 5130000], [2380100, 5130000], [2380100, 5130100], [2380000, 5130100], [2380000, 5130000]]]}
    wkt_3395 = (
        'PROJCS["WGS 84 / World Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Mercator_1SP"],UNIT["metre",1],'
        'AUTHORITY["EPSG","3395"]]'
    )
    wkt2_3395 = (
        'PROJCRS["WGS 84 / World Mercator",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",'
        'ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]]],'
        'CONVERSION["World Mercator",METHOD["Mercator (variant A)"]],CS[Cartesian,2],LENGTHUNIT["metre",1]]'
    )
    assert geojson_metrics(sq, crs_hint=wkt_3395).area_m2 is None
    assert geojson_metrics(sq, crs_hint=wkt2_3395).area_m2 is None
    assert geojson_metrics(sq, crs_hint="+proj=merc +lon_0=0 +k=1 +datum=WGS84 +units=m +no_defs").area_m2 is None

    # PARAMETER["false_northing",3857] on a Transverse_Mercator grid must NOT trigger spherical 3857 unprojection!
    wkt_tm_fn3857 = (
        'PROJCS["Local TM",GEOGCS["Datum",DATUM["D",SPHEROID["S",6378137,298.257223563]],PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],PARAMETER["false_northing",3857],'
        'UNIT["metre",1]]'
    )
    assert geojson_metrics(sq, crs_hint=wkt_tm_fn3857).area_m2 == pytest.approx(10000.0, rel=1e-9)

    # Explicit AUTHORITY["EPSG","3857"] or Mercator_Auxiliary_Sphere still unprojects Web Mercator properly.
    wkt_aux = (
        'PROJCS["WGS_1984_Web_Mercator_Auxiliary_Sphere",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
        'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
        'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["Meter",1.0],AUTHORITY["EPSG","3857"]]'
    )
    assert geojson_metrics(sq, crs_hint=wkt_aux).area_m2 is not None
    assert geojson_metrics(sq, crs_hint=wkt_aux).area_m2 < 6500.0

    # R005 Finding #5: spherical proj4 Web Mercator (+a=+b=6378137 or +nadgrids=@null) unprojects cleanly!
    p4_sph = "+proj=merc +a=6378137 +b=6378137 +lat_ts=0.0 +lon_0=0.0 +x_0=0.0 +y_0=0 +k=1.0 +units=m +nadgrids=@null"
    assert geojson_metrics(sq, crs_hint=p4_sph).area_m2 == pytest.approx(geojson_metrics(sq, crs_hint=wkt_aux).area_m2)

    # Owner's refined CRS-from-Context decision (Round 005 report: З1, З2, С1, С3):
    assert extract_context_crs("Round to 2 decimals.") is None
    assert extract_context_crs("Coordinates use EPSG:3395 metres.") is None
    # З2: bare EPSG without unit, geographic ED50, US state plane without unit, free-text 'on foot', & multiple EPSGs -> None!
    assert extract_context_crs("Planar geometry uses EPSG:2154.") is None
    assert extract_context_crs("Coordinates are ED50, EPSG:4230.") is None
    assert extract_context_crs("State plane EPSG:2263.") is None
    assert extract_context_crs("Planar EPSG:2154. Distances walked on foot.") is None
    assert extract_context_crs("Source in EPSG:4326, planar measures use EPSG:3035 metres.") is None
    # Valid single EPSG with unit right next to the code:
    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    assert ctx_2154 == ("CONTEXT_PROJ:EPSG:2154:1.0", "EPSG:2154")
    assert wkt_metrics("POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))", crs_hint=ctx_2154[0]).area_m2 == pytest.approx(10000.0)
    assert wkt_metrics("POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))", crs_hint=None).area_m2 is None
    # С1: WKT's own SRID (e.g. SRID=3395) NEVER falls back to Context crs_hint!
    assert wkt_metrics("SRID=3395;POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))", crs_hint=ctx_2154[0]).area_m2 is None


def test_r006_geometry_context_crs_wkb_geojson_and_wkt_edge_branches() -> None:
    # 1. extract_context_crs & _classify_crs branches
    assert extract_context_crs("   ") is None
    assert extract_context_crs(_PROJ_METRE_WKT) == (_PROJ_METRE_WKT, "WKT CRS from context")
    assert extract_context_crs('PROJCS["Broken",UNIT["degree",0.017]]') is None
    assert extract_context_crs("Uses EPSG:4326 degrees.") == ("EPSG:4326", "EPSG:4326")
    assert extract_context_crs("Uses EPSG:4326 metres.") is None
    assert extract_context_crs("Uses EPSG:3857 metres.") == ("EPSG:3857", "EPSG:3857")
    assert extract_context_crs("Uses EPSG:3857 degrees.") is None
    assert extract_context_crs("Metres (EPSG:2154)") == ("CONTEXT_PROJ:EPSG:2154:1.0", "EPSG:2154")
    assert extract_context_crs("CRS: +proj=utm +zone=34 +units=m") == ("CRS: +proj=utm +zone=34 +units=m", "PROJ CRS from context")
    assert extract_context_crs("CRS: +proj=merc +lon_0=0") is None

    bad_proj = 'PROJCS["Bad",UNIT["metre",0],UNIT["degree",0.017],GEOGCS["Inner",[1]]'
    assert wkt_metrics("POLYGON ((10 10, 0 10, 0 0, 10 0, 10 10))", crs_hint=bad_proj).area_m2 is None
    unclosed_proj = 'PROJCS["Bad",GEOGCS["Inner"'
    assert wkt_metrics("POLYGON ((0 0, 1 0, 1 1, 0 0))", crs_hint=unclosed_proj).area_m2 is None

    # 2. Degenerate rings/lines + bbox decreasing x/y + GeoJSON edge shapes & depth > 16
    assert geojson_metrics({"type": "Polygon", "coordinates": [[[10, 10], [0, 0]]]}, crs_hint="EPSG:4326").area_m2 == 0.0
    assert geojson_metrics({"type": "LineString", "coordinates": [[5, 5]]}, crs_hint="EPSG:4326").length_m == 0.0
    assert geojson_metrics({"type": "Point", "coordinates": [True, 1]}) == GeomMetrics("Point", None, None, None)
    assert geojson_metrics({"type": "MultiPoint", "coordinates": "bad"}).bbox is None
    assert geojson_metrics({"type": "MultiPoint", "coordinates": [[2, 3], "bad", [1, 1]]}).bbox == (1.0, 1.0, 2.0, 3.0)
    assert geojson_metrics({"type": "LineString", "coordinates": []}).bbox is None
    assert geojson_metrics({"type": "MultiLineString", "coordinates": [[], [[0, 0], [3, 4]]]}, crs_hint="+units=m").length_m == 5.0
    assert geojson_metrics({"type": "Polygon", "coordinates": "bad"}).bbox is None
    assert geojson_metrics({"type": "Polygon", "coordinates": [[]]}).bbox is None
    assert geojson_metrics({"type": "MultiPolygon", "coordinates": "bad"}).bbox is None
    assert geojson_metrics({"type": "MultiPolygon", "coordinates": ["bad", [[]]]}).bbox is None
    deep_gc: dict = {"type": "Point", "coordinates": [1, 2]}
    for _ in range(18):
        deep_gc = {"type": "GeometryCollection", "geometries": [deep_gc]}
    assert geojson_metrics(deep_gc).bbox is None

    # 3. GeoPackage / WKB malformed, empty, NaN, MultiPoint, and deep recursion guards
    assert gpkg_wkb_metrics(b"") is None
    assert gpkg_wkb_metrics(b"GPshort") is None
    assert gpkg_wkb_metrics(_wrap_gpkg(b"", empty=True)) is None
    assert gpkg_wkb_metrics(struct.pack("<2sBBi", b"GP", 0, (7 << 1) | 1, 4326)) is None
    assert gpkg_wkb_metrics(struct.pack("<2sBBi", b"GP", 0, 1, 4326)) is None
    assert gpkg_wkb_metrics(b"\x01\x01") is None
    assert gpkg_wkb_metrics(b"\x02\x01\x00\x00\x00") is None
    assert gpkg_wkb_metrics(struct.pack("<BI", 1, 99)) is None
    assert gpkg_wkb_metrics(struct.pack("<BII", 1, 2, 5)) is None
    assert gpkg_wkb_metrics(struct.pack("<BIdd", 1, 1, float("nan"), 0.0)).bbox is None
    assert gpkg_wkb_metrics(struct.pack("<BII", 1, 2, 0)).bbox is None
    assert gpkg_wkb_metrics(struct.pack("<BIII", 1, 3, 1, 0)).bbox is None
    wkb_mp = struct.pack("<BII", 1, 4, 1) + _wkb_point(3.0, 4.0, has_z=True)
    assert gpkg_wkb_metrics(wkb_mp).bbox == (3.0, 4.0, 3.0, 4.0)
    deep_wkb = _wkb_point(1.0, 2.0)
    for _ in range(18):
        deep_wkb = struct.pack("<BII", 1, 7, 1) + deep_wkb
    assert gpkg_wkb_metrics(deep_wkb) is None

    # 4. OGC WKT edge inputs & SRID fallback to crs_hint when SRID is unknown
    assert wkt_metrics("") is None
    assert wkt_metrics("NOT_WKT") is None
    assert wkt_metrics("POINT EMPTY") is None
    assert wkt_metrics("POINT 10 20") is None
    assert wkt_metrics("POLYGON ((0 0)))") is None
    assert wkt_metrics("POLYGON ((0 0)") is None
    assert wkt_metrics("POLYGON ()", crs_hint="EPSG:4326").area_m2 == 0.0
    assert wkt_metrics("MULTIPOINT ((0 0), (3 4))").bbox == (0.0, 0.0, 3.0, 4.0)
    assert wkt_metrics("POINT (10)") is None
    assert wkt_metrics("POINT (nan 1)") is None
    assert wkt_metrics("MULTILINESTRING ((0 0, 3 4), (0 0, 0 5))", crs_hint="+units=m").length_m == 10.0
    assert wkt_metrics("SRID=4326;POLYGON ((0 0, 0.01 0, 0.01 0.01, 0 0.01, 0 0))", crs_hint="+units=m").area_m2 > 1_000_000.0


def test_r007b_crs_rule1_geojson_and_gpkg_srs0_lonlat_vs_planar() -> None:
    from genai_skopje.sql.geometry import extract_context_crs, resolve_layer_crs

    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    d_gj_ll = resolve_layer_crs("geojson", source_crs_hint=None, layer_bbox=(3.10, 50.62, 3.11, 50.63), context_crs=ctx_2154)
    assert d_gj_ll.crs_hint == "RFC7946:CRS84" and not d_gj_ll.used_context
    d_gj_pl = resolve_layer_crs("geojson", source_crs_hint=None, layer_bbox=(650000.0, 6860000.0, 650050.0, 6860040.0), context_crs=ctx_2154)
    assert d_gj_pl.used_context and d_gj_pl.context_label == "EPSG:2154"
    d_gp0_ll = resolve_layer_crs("gpkg", source_crs_hint=None, layer_bbox=(3.10, 50.62, 3.11, 50.63), context_crs=ctx_2154, gpkg_srs_id=0)
    assert d_gp0_ll.crs_hint == "RFC7946:CRS84" and not d_gp0_ll.used_context


def test_r007b_crs_rule2_context_unit_adjacency_and_single_code() -> None:
    assert extract_context_crs("Planar geometry uses EPSG:2154 metres.") == ("CONTEXT_PROJ:EPSG:2154:1.0", "EPSG:2154")
    assert extract_context_crs("Coordinates use EPSG:2154.") is None
    assert extract_context_crs("EPSG:4326 and EPSG:2154 metres.") is None
    assert extract_context_crs("EPSG:2154 measured on foot.") is None


def test_r007b_crs_rule4_unknown_crs_yields_null_metrics() -> None:
    from genai_skopje.sql.geometry import merge_bboxes, resolve_layer_crs

    assert merge_bboxes((0.0, 0.0, 1.0, 1.0), None) == (0.0, 0.0, 1.0, 1.0)
    d_unk = resolve_layer_crs("wkt", source_crs_hint=None, layer_bbox=(650000.0, 6860000.0, 650050.0, 6860040.0), context_crs=None)
    assert d_unk.crs_hint is None and not d_unk.used_context
    d_geog_on_planar = resolve_layer_crs(
        "wkt", source_crs_hint=None, layer_bbox=(650000.0, 6860000.0, 650050.0, 6860040.0),
        context_crs=("EPSG:4326", "EPSG:4326"),
    )
    assert d_geog_on_planar.crs_hint is None and not d_geog_on_planar.used_context
    m = wkt_metrics("POLYGON ((650000 6860000, 650050 6860000, 650050 6860040, 650000 6860040, 650000 6860000))", crs_hint=d_unk.crs_hint)
    assert m is not None and m.area_m2 is None and m.length_m is None


def test_r007b_crs_rule5_wkt_no_srid_lonlat_ignores_projected_context() -> None:
    from genai_skopje.sql.geometry import extract_context_crs, resolve_layer_crs

    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    d_wkt_ll = resolve_layer_crs("wkt", source_crs_hint=None, layer_bbox=(21.40, 41.99, 21.41, 42.00), context_crs=ctx_2154)
    assert d_wkt_ll.crs_hint is None and not d_wkt_ll.used_context
    m = wkt_metrics("POLYGON ((21.40 41.99, 21.41 41.99, 21.41 42.00, 21.40 42.00, 21.40 41.99))", crs_hint=d_wkt_ll.crs_hint)
    assert m is not None and m.area_m2 is None and m.length_m is None


def test_r008_crs_rule6_resolve_layer_crs_mixed_rows() -> None:
    from genai_skopje.sql.geometry import extract_context_crs, resolve_layer_crs

    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    planar_box = (650000.0, 6860000.0, 650050.0, 6860040.0)
    ll_box = (3.10, 50.62, 3.102, 50.621)
    # 6a: row with explicit srs_id=0 in a mixed GPKG layer uses CRS84 on lon/lat (ignores sibling SRID & Context)
    d_6a = resolve_layer_crs(
        "gpkg", source_crs_hint=None, layer_bbox=(3.10, 50.62, 650050.0, 6860040.0),
        context_crs=ctx_2154, gpkg_srs_id=0, layer_has_explicit_srid=True, row_bbox=ll_box,
    )
    assert d_6a.crs_hint == "RFC7946:CRS84" and not d_6a.used_context
    # 6b: row without its own CRS in ±180/±90 inside a mixed planar+lonlat layer NEVER gets projected Context -> NULL
    d_6b = resolve_layer_crs(
        "geojson", source_crs_hint=None, layer_bbox=(3.10, 50.62, 650050.0, 6860040.0),
        context_crs=ctx_2154, row_bbox=ll_box,
    )
    assert d_6b.crs_hint is None and not d_6b.used_context
    # 6c: row without SRID in a layer where other rows declare SRID -> NULL (even if planar + Context given)
    d_6c = resolve_layer_crs(
        "wkt", source_crs_hint=None, layer_bbox=planar_box,
        context_crs=ctx_2154, layer_has_explicit_srid=True, row_bbox=planar_box,
    )
    assert d_6c.crs_hint is None and not d_6c.used_context


def test_r008b_fix4_normalize_crs_link_and_classify_url() -> None:
    from genai_skopje.sql.geometry import normalize_crs_link

    assert normalize_crs_link("   ") is None
    assert normalize_crs_link("https://example.org/custom.prj") is None
    assert normalize_crs_link("http://www.opengis.net/def/crs/EPSG/0/4326") == "EPSG:4326"
    assert normalize_crs_link("http://www.opengis.net/def/crs/OGC/1.3/CRS84") == "RFC7946:CRS84"
    assert normalize_crs_link("spatialreference.org/ref/epsg/3857/") == "EPSG:3857"
    poly = {"type": "Polygon", "coordinates": [[[3.100, 50.620], [3.102, 50.620], [3.102, 50.621], [3.100, 50.621], [3.100, 50.620]]]}
    m = geojson_metrics(poly, crs_hint="http://www.opengis.net/def/crs/EPSG/0/4326")
    assert m is not None and m.area_m2 is not None and 10000.0 < m.area_m2 < 25000.0


def test_c123_store_geom_area_m2_and_length_m_follow_epsg_crs_table(tmp_path) -> None:
    import hashlib
    import json
    import sqlite3
    from contextlib import closing
    from pathlib import Path
    from genai_skopje.config import load_reader_settings
    from genai_skopje.dataset import Source
    from genai_skopje.sql.store import SqlStore
    from genai_skopje.tools.config import load_tool_settings

    sq = {
        "type": "Polygon",
        "coordinates": [[
            [535000, 4648000], [535100, 4648000], [535100, 4648050], [535000, 4648050], [535000, 4648000],
        ]],
    }
    ln = {"type": "LineString", "coordinates": [[535000, 4648000], [535300, 4648400]]}
    for proj_code in (27700, 6316, 32634):
        gm = geojson_metrics(sq, crs_hint=f"EPSG:{proj_code}")
        lm = geojson_metrics(ln, crs_hint=f"EPSG:{proj_code}")
        wm = wkt_metrics(
            f"SRID={proj_code};POLYGON ((535000 4648000, 535100 4648000, "
            "535100 4648050, 535000 4648050, 535000 4648000))"
        )
        gpb = _wrap_gpkg(
            _wkb_polygon(
                [[(535000.0, 4648000.0), (535100.0, 4648000.0), (535100.0, 4648050.0),
                  (535000.0, 4648050.0), (535000.0, 4648000.0)]]
            ),
            srs_id=proj_code,
        )
        bm = gpkg_wkb_metrics(gpb)
        assert gm is not None and gm.area_m2 == pytest.approx(5000.0)
        assert lm is not None and lm.length_m == pytest.approx(500.0)
        assert wm is not None and wm.area_m2 == pytest.approx(5000.0)
        assert bm is not None and bm.area_m2 == pytest.approx(5000.0)

    assert geojson_metrics(sq, crs_hint="EPSG:6316 +units=ft").area_m2 == pytest.approx(5000.0 * 0.3048 * 0.3048)
    assert geojson_metrics(sq, crs_hint="EPSG:6316 +to_meter=0").area_m2 is None
    assert geojson_metrics(sq, crs_hint="EPSG:28992").area_m2 is None

    def _src(name: str, raw: bytes, sid: str) -> Source:
        p = tmp_path / "data" / "sources" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
        return Source(sid, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())

    gj_27700 = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:27700"}},
        "features": [
            {"type": "Feature", "properties": {"id": 1}, "geometry": sq},
            {"type": "Feature", "properties": {"id": 2}, "geometry": ln},
        ],
    }
    s_gj = _src("bng.geojson", json.dumps(gj_27700).encode("utf-8"), "S_BNG")
    s_csv = _src(
        "mk.csv",
        b"id,wkt\n"
        b'1,"SRID=6316;POLYGON ((7535000 4650000, 7535100 4650000, '
        b'7535100 4650050, 7535000 4650050, 7535000 4650000))"\n'
        b'2,"SRID=6316;LINESTRING (7535000 4650000, 7535300 4650400)"\n',
        "S_MK",
    )
    gconn = sqlite3.connect(":memory:")
    gconn.execute(
        "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER, organization TEXT, "
        "organization_coordsys_id INTEGER, definition TEXT)"
    )
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('UTM 34N', 32634, 'EPSG', 32634, '')")
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT, srs_id INTEGER)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('zones', 'features', 32634)")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, srs_id INTEGER)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('zones', 'geom', 32634)")
    gconn.execute("CREATE TABLE zones (fid INTEGER PRIMARY KEY, geom BLOB)")
    gconn.execute(
        "INSERT INTO zones VALUES (1, ?)",
        (
            _wrap_gpkg(
                _wkb_polygon(
                    [[(535000.0, 4648000.0), (535100.0, 4648000.0), (535100.0, 4648050.0),
                      (535000.0, 4648050.0), (535000.0, 4648000.0)]]
                ),
                srs_id=32634,
            ),
        ),
    )
    s_gpkg = _src("utm34.gpkg", gconn.serialize(), "S_UTM34")
    gconn.close()

    s_unl = _src(
        "unlisted.csv",
        b"id,wkt\n"
        b'1,"SRID=28992;POLYGON ((100000 400000, 100100 400000, '
        b'100100 400050, 100000 400050, 100000 400000))"\n',
        "S_UNL",
    )

    with SqlStore(tmp_path / "data", load_reader_settings(), load_tool_settings(), None) as store:
        m_gj = store.materialize(s_gj)
        with closing(sqlite3.connect(f"{m_gj.db_path.as_uri()}?mode=ro", uri=True)) as c:
            q_gj = f"SELECT geom_area_m2, geom_length_m FROM {m_gj.tables[0].name} ORDER BY _row"
            assert c.execute(q_gj).fetchall() == [
                (5000.0, None),
                (None, 500.0),
            ]
        m_csv = store.materialize(s_csv)
        with closing(sqlite3.connect(f"{m_csv.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute(
                f"SELECT geom_area_m2, geom_length_m FROM {m_csv.tables[0].name} ORDER BY _row"
            ).fetchall() == [(5000.0, None), (None, 500.0)]
        m_gp = store.materialize(s_gpkg)
        with closing(sqlite3.connect(f"{m_gp.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute(f"SELECT geom_area_m2 FROM {m_gp.tables[0].name}").fetchone() == (5000.0,)
        m_unl = store.materialize(s_unl)
        assert "geom_area_m2" not in {col.name for col in m_unl.tables[0].columns}

    readme_text = " ".join((Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8").split())
    assert "epsg_crs.toml" in readme_text and "EPSG:27700" in readme_text
