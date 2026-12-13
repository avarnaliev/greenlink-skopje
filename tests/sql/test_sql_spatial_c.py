"""Tests for Package C spatial WKT materialization and deterministic SQLite ST_* functions (C2)."""

import hashlib
import json
import math
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.geo import osgb36_to_bng, utm_zone, wgs84_to_bng, wgs84_to_utm
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.store import SqlStore
from genai_skopje.tools.config import load_tool_settings


def _make_source(data_dir: Path, rel: str, raw: bytes, source_id: str) -> Source:
    rel_path = f"sources/{rel.lstrip('/')}"
    full = data_dir / rel_path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(
        source_id=source_id,
        file=rel_path,
        source_set="test",
        original_file=full.name,
        publisher="pub",
        licence="CC0",
        bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def _gpb_point(x: float, y: float, srs_id: int = 4326) -> bytes:
    return b"GP\x00\x01" + struct.pack("<i", srs_id) + struct.pack("<BIdd", 1, 1, x, y)


def _gpb_polygon(ring: list[tuple[float, float]], srs_id: int = 27700) -> bytes:
    wkb = bytearray(struct.pack("<BIII", 1, 3, 1, len(ring)))
    for x, y in ring:
        wkb.extend(struct.pack("<dd", x, y))
    return b"GP\x00\x01" + struct.pack("<i", srs_id) + bytes(wkb)


def test_wkt_serialization_geojson_gpkg_crs_and_max_bytes() -> None:
    from genai_skopje.sql.spatial import geojson_to_wkt, gpkg_wkb_to_wkt

    assert geojson_to_wkt({"type": "Point", "coordinates": [21.43, 41.99]}, "RFC7946:CRS84") == (
        "SRID=4326;POINT (21.43 41.99)"
    )
    assert geojson_to_wkt({"type": "MultiPoint", "coordinates": [[1, 2], [3, 4]]}, "OGC:CRS84") == (
        "SRID=4326;MULTIPOINT ((1 2), (3 4))"
    )
    assert geojson_to_wkt({"type": "LineString", "coordinates": [[0, 0], [10, 0]]}, "EPSG:27700") == (
        "SRID=27700;LINESTRING (0 0, 10 0)"
    )
    assert geojson_to_wkt(
        {"type": "MultiLineString", "coordinates": [[[0, 0], [1, 1]], [[2, 2], [3, 3]]]},
        "CONTEXT_PROJ:EPSG:2154:1.0",
    ) == "SRID=2154;MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))"
    assert geojson_to_wkt(
        {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]},
        None,
    ) == "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))"
    assert geojson_to_wkt(
        {
            "type": "MultiPolygon",
            "coordinates": [[[[0, 0], [5, 0], [5, 5], [0, 0]]], [[[10, 10], [15, 10], [15, 15], [10, 10]]]],
        },
        "EPSG:3067",
    ) == "SRID=3067;MULTIPOLYGON (((0 0, 5 0, 5 5, 0 0)), ((10 10, 15 10, 15 15, 10 10)))"

    # Homogeneous GeometryCollection converts cleanly; heterogeneous returns None.
    gc_pts = {
        "type": "GeometryCollection",
        "geometries": [{"type": "Point", "coordinates": [1, 2]}, {"type": "Point", "coordinates": [3, 4]}],
    }
    assert geojson_to_wkt(gc_pts, "EPSG:4326") == "SRID=4326;MULTIPOINT ((1 2), (3 4))"
    gc_mixed = {
        "type": "GeometryCollection",
        "geometries": [
            {"type": "Point", "coordinates": [1, 2]},
            {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
        ],
    }
    assert geojson_to_wkt(gc_mixed, "EPSG:4326") is None

    # max_bytes guard never emits truncated invalid WKT.
    assert geojson_to_wkt({"type": "Point", "coordinates": [21.43, 41.99]}, "EPSG:4326", max_bytes=10) is None
    assert geojson_to_wkt({"type": "Point", "coordinates": []}, "EPSG:4326") is None

    # GeoPackage WKB -> EWKT / bare WKT.
    ring = [(530000.0, 180000.0), (530100.0, 180000.0), (530100.0, 180100.0), (530000.0, 180000.0)]
    gpb = _gpb_polygon(ring, 27700)
    assert gpkg_wkb_to_wkt(gpb, "EPSG:27700") == (
        "SRID=27700;POLYGON ((530000 180000, 530100 180000, 530100 180100, 530000 180000))"
    )
    assert gpkg_wkb_to_wkt(gpb, None) == (
        "SRID=27700;POLYGON ((530000 180000, 530100 180000, 530100 180100, 530000 180000))"
    )
    assert gpkg_wkb_to_wkt(_gpb_polygon(ring, 0), None) == (
        "POLYGON ((530000 180000, 530100 180000, 530100 180100, 530000 180000))"
    )
    assert gpkg_wkb_to_wkt(gpb, "EPSG:27700", max_bytes=20) is None
    assert gpkg_wkb_to_wkt(b"GP\x00\x11\x00\x00\x00\x00", "EPSG:4326") is None
    assert gpkg_wkb_to_wkt(b"\x01\x03\x00", "EPSG:4326") is None


def test_spatial_functions_projections_distances_areas_and_predicates() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)

        # 1. Planar metric distance (EPSG:27700): exact 3-4-5 triangle (500 m) and point-to-polygon.
        d_bng = conn.execute(
            "SELECT ST_Distance('SRID=27700;POINT (530000 180000)', 'SRID=27700;POINT (530300 180400)')"
        ).fetchone()[0]
        assert d_bng == pytest.approx(500.0)

        # 2. WGS84 in Great Britain projects via BNG (matches wgs84_to_bng Euclidean distance).
        lon1, lat1 = -0.1276, 51.5072
        lon2, lat2 = -0.1180, 51.5110
        e1, n1 = wgs84_to_bng(lon1, lat1)
        e2, n2 = wgs84_to_bng(lon2, lat2)
        expected_gb = math.hypot(e2 - e1, n2 - n1)
        d_gb_wkt = conn.execute(
            "SELECT ST_Distance(ST_Point(?, ?, 'EPSG:4326'), ST_Point(?, ?, 'EPSG:4326'))",
            (lon1, lat1, lon2, lat2),
        ).fetchone()[0]
        d_gb_4arg = conn.execute("SELECT ST_Distance(?, ?, ?, ?)", (lon1, lat1, lon2, lat2)).fetchone()[0]
        assert d_gb_wkt == pytest.approx(expected_gb, rel=1e-9)
        assert d_gb_4arg == pytest.approx(expected_gb, rel=1e-9)

        # OSGB36 geographic (EPSG:4277) uses osgb36_to_bng directly.
        oe1, on1 = osgb36_to_bng(lon1, lat1)
        oe2, on2 = osgb36_to_bng(lon2, lat2)
        d_osgb = conn.execute(
            "SELECT ST_Distance(?, ?, ?, ?, 'EPSG:4277')", (lon1, lat1, lon2, lat2)
        ).fetchone()[0]
        assert d_osgb == pytest.approx(math.hypot(oe2 - oe1, on2 - on1), rel=1e-9)

        # 3. WGS84 in Skopje & Helsinki projects via UTM (matches wgs84_to_utm).
        sk1, sk2 = (21.4254, 41.9981), (21.4412, 42.0045)
        z_sk = utm_zone((sk1[0] + sk2[0]) / 2.0)
        u1 = wgs84_to_utm(*sk1, z_sk, northern=True)
        u2 = wgs84_to_utm(*sk2, z_sk, northern=True)
        d_sk = conn.execute("SELECT ST_Distance(?, ?, ?, ?)", (*sk1, *sk2)).fetchone()[0]
        assert d_sk == pytest.approx(math.hypot(u2[0] - u1[0], u2[1] - u1[1]), rel=1e-9)

        # Wide-span WGS84 (> 6 deg UTM half-span) falls back to geodesic Haversine (~9,560 km).
        d_long = conn.execute("SELECT ST_Distance(-0.1276, 51.5072, 139.6917, 35.6895)").fetchone()[0]
        assert 9_500_000.0 < d_long < 9_620_000.0

        # 4. Web Mercator (EPSG:3857) at 60 deg N unprojects to WGS84 (1000 Web Mercator units ~ 500 m, NOT 1000 m!).
        y_60n = 6378137.0 * math.log(math.tan(math.pi / 4.0 + math.radians(60.0) / 2.0))
        d_3857 = conn.execute(
            "SELECT ST_Distance(ST_MakePoint(0.0, ?, 3857), ST_MakePoint(1000.0, ?, 3857))",
            (y_60n, y_60n),
        ).fetchone()[0]
        assert 495.0 < d_3857 < 505.0

        # 5. Cross-CRS support: WGS84 point inside/outside EPSG:27700 polygon and EPSG:32634 UTM polygon!
        bng_poly = (
            f"SRID=27700;POLYGON (({e1 - 100:.3f} {n1 - 100:.3f}, {e1 + 100:.3f} {n1 - 100:.3f}, "
            f"{e1 + 100:.3f} {n1 + 100:.3f}, {e1 - 100:.3f} {n1 + 100:.3f}, {e1 - 100:.3f} {n1 - 100:.3f}))"
        )
        assert conn.execute(
            "SELECT ST_Contains(?, ST_Point(?, ?, 4326))", (bng_poly, lon1, lat1)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Within(ST_Point(?, ?), ?)", (lon1, lat1, bng_poly)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_PointInPolygon(?, ?, ?, 4326)", (lon1, lat1, bng_poly)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_PointInPolygon(?, ?, ?)", (lon1, lat1, bng_poly)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_PointInPolygon(?, ?, ?, 'EPSG:4326')", (lon2, lat2, bng_poly)
        ).fetchone()[0] == 0
        d_cross = conn.execute(
            "SELECT ST_Distance(?, ST_Point(?, ?, 4326))", (bng_poly, lon1, lat1)
        ).fetchone()[0]
        assert d_cross == pytest.approx(0.0, abs=1e-6)
        assert conn.execute(
            "SELECT ST_DWithin(?, ST_Point(?, ?, 4326), 1500.0)", (bng_poly, lon2, lat2)
        ).fetchone()[0] == 1

        utm34_poly = (
            f"SRID=32634;POLYGON (({u1[0] - 50:.3f} {u1[1] - 50:.3f}, {u1[0] + 50:.3f} {u1[1] - 50:.3f}, "
            f"{u1[0] + 50:.3f} {u1[1] + 50:.3f}, {u1[0] - 50:.3f} {u1[1] + 50:.3f}, {u1[0] - 50:.3f} {u1[1] - 50:.3f}))"
        )
        assert conn.execute(
            "SELECT ST_Contains(?, ST_Point(?, ?, 4326))", (utm34_poly, *sk1)
        ).fetchone()[0] == 1

        # 6. Polygon with hole + inclusive boundary checks + ST_Area / ST_Perimeter / ST_Length / ST_Centroid.
        donut = (
            "SRID=27700;POLYGON ("
            "(500000 200000, 500100 200000, 500100 200100, 500000 200100, 500000 200000), "
            "(500020 200020, 500080 200020, 500080 200080, 500020 200080, 500020 200020))"
        )
        assert conn.execute("SELECT ST_PointInPolygon(500010, 200010, ?, 27700)", (donut,)).fetchone()[0] == 1  # in ring
        assert conn.execute("SELECT ST_PointInPolygon(500050, 200050, ?, 27700)", (donut,)).fetchone()[0] == 0  # inside hole!
        assert conn.execute("SELECT ST_PointInPolygon(500000, 200050, ?, 27700)", (donut,)).fetchone()[0] == 1  # outer boundary!
        assert conn.execute("SELECT ST_PointInPolygon(500020, 200050, ?, 27700)", (donut,)).fetchone()[0] == 1  # hole boundary!
        assert conn.execute("SELECT ST_PointInPolygon(500150, 200050, ?, 27700)", (donut,)).fetchone()[0] == 0  # outside!
        assert conn.execute("SELECT ST_PointInPolygon(500010, 200010, ?)", (donut,)).fetchone()[0] is None  # bare pt vs SRID poly!
        with closing(sqlite3.connect(":memory:")) as conn_bng_ctx:
            register_spatial_functions(conn_bng_ctx, default_crs="EPSG:27700")
            assert conn_bng_ctx.execute("SELECT ST_PointInPolygon(500010, 200010, ?)", (donut,)).fetchone()[0] == 1
            assert conn_bng_ctx.execute("SELECT ST_PointInPolygon(500050, 200050, ?)", (donut,)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Area(?)", (donut,)).fetchone()[0] == pytest.approx(6400.0)
        assert conn.execute("SELECT ST_Perimeter(?)", (donut,)).fetchone()[0] == pytest.approx(640.0)
        assert conn.execute(
            "SELECT ST_Length('LINESTRING (0 0, 30 40)', 'EPSG:27700')"
        ).fetchone()[0] == pytest.approx(50.0)

        c_wkt = conn.execute("SELECT ST_Centroid(?)", (donut,)).fetchone()[0]
        assert conn.execute("SELECT ST_GeometryType(?)", (c_wkt,)).fetchone()[0] == "Point"
        assert conn.execute("SELECT ST_X(?), ST_Y(?)", (c_wkt, c_wkt)).fetchone() == pytest.approx((500050.0, 200050.0))

        # ST_Intersects & ST_GeomFromGeoJSON & ST_SetSRID & ST_GeomFromText.
        assert conn.execute(
            "SELECT ST_Intersects('SRID=27700;LINESTRING (500000 200050, 500015 200050)', ?)", (donut,)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Intersects('SRID=27700;LINESTRING (500030 200050, 500070 200050)', ?)", (donut,)
        ).fetchone()[0] == 0
        gj_txt = json.dumps({"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 20], [0, 20], [0, 0]]]})
        assert conn.execute(
            "SELECT ST_Area(ST_SetSRID(ST_GeomFromGeoJSON(?), 27700))", (gj_txt,)
        ).fetchone()[0] == pytest.approx(200.0)
        assert conn.execute(
            "SELECT ST_Area(ST_GeomFromText('POLYGON ((0 0, 10 0, 10 20, 0 20, 0 0))', 'EPSG:27700'))"
        ).fetchone()[0] == pytest.approx(200.0)


def test_spatial_unknown_crs_null_and_malformed_inputs_never_abort_select() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs=None)
        conn.execute("CREATE TABLE shapes (id INTEGER, wkt TEXT)")
        conn.executemany(
            "INSERT INTO shapes VALUES (?, ?)",
            [
                (1, None),
                (2, ""),
                (3, "NOT_A_GEOMETRY"),
                (4, "POLYGON EMPTY"),
                (5, "POLYGON ((0 0, 10 0))"),
                (6, "POLYGON ((0 0, 10 0, 10 10… [truncated 90000 bytes]"),
                (7, "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))"),  # bare WKT, unknown CRS -> NULL area/distance!
                (8, "SRID=27700;POLYGON ((530000 180000, 530020 180000, 530020 180010, 530000 180010, 530000 180000))"),
            ],
        )
        rows = conn.execute(
            "SELECT id, ST_GeometryType(wkt), ST_Area(wkt), "
            "ST_Distance(wkt, 'SRID=27700;POINT (530000 180000)') "
            "FROM shapes ORDER BY id"
        ).fetchall()
        for r_id, gtype, area, dist in rows[:6]:
            assert (gtype, area, dist) == (None, None, None), f"row {r_id} should be all NULL"
        # Row 7 has valid geometry type 'Polygon', but unknown CRS -> NULL metric area and distance!
        assert rows[6] == (7, "Polygon", None, None)
        # Row 8 has valid SRID=27700 -> exact 200.0 m2 and 0.0 m!
        assert rows[7][0] == 8 and rows[7][1] == "Polygon"
        assert rows[7][2] == pytest.approx(200.0) and rows[7][3] == pytest.approx(0.0)

    # With default_crs = CONTEXT_PROJ:EPSG:27700:1.0, planar un-SRID'd WKT (outside +-180/+-90) uses default_crs,
    # while small coordinates in +-180/+-90 still refuse projected default_crs (Rule 5: never guess!).
    with closing(sqlite3.connect(":memory:")) as conn_ctx:
        register_spatial_functions(conn_ctx, default_crs="CONTEXT_PROJ:EPSG:27700:1.0")
        a_planar = conn_ctx.execute(
            "SELECT ST_Area('POLYGON ((530000 180000, 530020 180000, 530020 180010, 530000 180010, 530000 180000))')"
        ).fetchone()[0]
        a_small = conn_ctx.execute(
            "SELECT ST_Area('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))')"
        ).fetchone()[0]
        assert a_planar == pytest.approx(200.0)
        assert a_small is None


def test_store_spatial_geom_roundtrip_geojson_gpkg_gml_and_false_guard(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1. GeoJSON (including a second GeoJSON whose properties already have "geom" -> adds "geom_wkt").
    gj_doc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:27700"}},
        "features": [
            {
                "type": "Feature",
                "properties": {"zone_name": "Zone North"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[530000, 180000], [530100, 180000], [530100, 180100], [530000, 180100], [530000, 180000]]],
                },
            }
        ],
    }
    gj_clash = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"geom": "custom_prop"},
                "geometry": {"type": "Point", "coordinates": [21.43, 41.99]},
            }
        ],
    }
    s_gj = _make_source(data_dir, "zones.geojson", json.dumps(gj_doc).encode("utf-8"), "S_GJ")
    s_gjc = _make_source(data_dir, "clash.geojson", json.dumps(gj_clash).encode("utf-8"), "S_GJC")

    # 2. GeoPackage: preserves original `raw` summary column AND appends WKT column!
    gconn = sqlite3.connect(":memory:")
    gconn.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER, organization TEXT, organization_coordsys_id INTEGER)")
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('OSGB36 / BNG', 27700, 'EPSG', 27700)")
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('plots', 'features')")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('plots', 'raw')")
    gconn.execute("CREATE TABLE plots (id INTEGER PRIMARY KEY, label TEXT, raw BLOB)")
    ring = [(530000.0, 180000.0), (530050.0, 180000.0), (530050.0, 180040.0), (530000.0, 180040.0), (530000.0, 180000.0)]
    gconn.execute("INSERT INTO plots VALUES (1, 'Plot A', ?)", (_gpb_polygon(ring, 27700),))
    gconn.execute("PRAGMA application_id = 0x47504B47")
    s_gpkg = _make_source(data_dir, "plots.gpkg", gconn.serialize(), "S_GPKG")
    gconn.close()

    # 3. GML FeatureCollection in EPSG:27700.
    gml_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:app="http://example.org/app">\n'
        '  <gml:featureMember>\n'
        '    <app:Parcel gml:id="P1">\n'
        '      <app:code>A-01</app:code>\n'
        '      <app:shape>\n'
        '        <gml:Polygon srsName="EPSG:27700">\n'
        '          <gml:exterior><gml:LinearRing>\n'
        '            <gml:posList>530010 180010 530030 180010 530030 180030 530010 180030 530010 180010</gml:posList>\n'
        '          </gml:LinearRing></gml:exterior>\n'
        '        </gml:Polygon>\n'
        '      </app:shape>\n'
        '    </app:Parcel>\n'
        '  </gml:featureMember>\n'
        '</gml:FeatureCollection>\n'
    )
    s_gml = _make_source(data_dir, "parcels.gml", gml_xml.encode("utf-8"), "S_GML")

    with (
        SqlStore(data_dir, readers, tools, None, spatial_geom=True) as store_on,
        SqlStore(data_dir, readers, tools, None, spatial_geom=False) as store_off,
    ):
        assert store_on._cache_key(s_gj, "geojson") != store_off._cache_key(s_gj, "geojson")
        m_gj = store_on.materialize(s_gj)
        m_gjc = store_on.materialize(s_gjc)
        m_gpkg = store_on.materialize(s_gpkg)
        m_gml = store_on.materialize(s_gml)

        assert "geom" in {c.name for c in m_gj.tables[0].columns}
        assert {"geom", "geom_wkt"} <= {c.name for c in m_gjc.tables[0].columns}
        assert {"raw", "geom"} <= {c.name for c in m_gpkg.tables[0].columns}
        assert "geom" in {c.name for c in m_gml.tables[0].columns}

        with SqlSession(
            [("S1", m_gj), ("S2", m_gjc), ("S3", m_gpkg), ("S4", m_gml)], spatial_functions=True
        ) as sess:
            res = sess.execute(
                "SELECT z.zone_name, p.label, g.code, ST_Area(g.geom), ST_Contains(z.geom, g.geom) "
                "FROM zones z, plots p, parcel g "
                "WHERE ST_Contains(z.geom, ST_Centroid(p.geom))"
            )
            assert res.ok, res.error_message
            assert res.rows == (("Zone North", "Plot A", "A-01", 400.0, 1),)
            raw_summary = sess.execute("SELECT raw FROM plots").rows[0][0]
            assert "Polygon" in str(raw_summary) and "EPSG:27700" in str(raw_summary)

        # guard/off check: spatial_geom=False and spatial_functions=False match 4904b72!
        m_gj_off = store_off.materialize(s_gj)
        m_gpkg_off = store_off.materialize(s_gpkg)
        m_gml_off = store_off.materialize(s_gml)
        assert "geom" not in {c.name for c in m_gj_off.tables[0].columns}
        assert "geom" not in {c.name for c in m_gpkg_off.tables[0].columns}
        assert "geom" not in {c.name for c in m_gml_off.tables[0].columns}

        with SqlSession([("S1", m_gj_off)], spatial_functions=False) as sess_off:
            bad = sess_off.execute("SELECT ST_Distance(0, 0, 1, 1)")
            assert not bad.ok
            assert "no such function" in bad.error_message.lower()


def test_spatial_geometry_variants_crs_branches_and_edge_paths() -> None:
    from genai_skopje.sql.spatial import geojson_to_wkt, gpkg_wkb_to_wkt, register_spatial_functions

    # GeoJSON Feature wrapper, embedded CRS, homogeneous collections, and invalid inputs.
    assert geojson_to_wkt("not_a_dict", "EPSG:4326") is None
    assert geojson_to_wkt({"type": 123}, "EPSG:4326") is None
    feat_doc = {
        "type": "Feature",
        "crs": {"type": "name", "properties": {"name": "http://www.opengis.net/def/crs/EPSG/0/27700"}},
        "geometry": {"type": "Point", "coordinates": [530000, 180000]},
    }
    assert geojson_to_wkt(feat_doc) == "SRID=27700;POINT (530000 180000)"
    feat_geom_crs = {
        "type": "Feature",
        "geometry": {
            "type": "Point",
            "crs": {"type": "name", "properties": {"name": "27700"}},
            "coordinates": [530000, 180000],
        },
    }
    assert geojson_to_wkt(feat_geom_crs) == "SRID=27700;POINT (530000 180000)"
    assert geojson_to_wkt({"type": "GeometryCollection", "geometries": [{"type": "Point", "coordinates": [1, 2]}]}) == "POINT (1 2)"
    assert geojson_to_wkt({
        "type": "GeometryCollection",
        "geometries": [{"type": "LineString", "coordinates": [[0, 0], [1, 1]]}],
    }) == "LINESTRING (0 0, 1 1)"
    assert geojson_to_wkt({
        "type": "GeometryCollection",
        "geometries": [
            {"type": "LineString", "coordinates": [[0, 0], [1, 1]]},
            {"type": "LineString", "coordinates": [[2, 2], [3, 3]]},
        ],
    }) == "MULTILINESTRING ((0 0, 1 1), (2 2, 3 3))"
    assert geojson_to_wkt({
        "type": "GeometryCollection",
        "geometries": [{"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}],
    }) == "POLYGON ((0 0, 1 0, 1 1, 0 0))"
    assert geojson_to_wkt({
        "type": "GeometryCollection",
        "geometries": [
            {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]},
            {"type": "Polygon", "coordinates": [[[2, 2], [3, 2], [3, 3], [2, 2]]]},
        ],
    }) == "MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)), ((2 2, 3 2, 3 3, 2 2)))"
    assert geojson_to_wkt({"type": "Polygon", "coordinates": []}) is None
    assert geojson_to_wkt({"type": "MultiPolygon", "coordinates": []}) is None
    assert geojson_to_wkt({"type": "MultiPolygon", "coordinates": [[[[0, 0], [1, 0]]]]}) is None
    assert geojson_to_wkt({"type": "UnknownGeom", "coordinates": [0, 0]}) is None

    # EWKB SRID, GPB envelope bounds, and invalid blobs.
    ewkb_pt = struct.pack("<BIIdd", 1, 0x20000001, 27700, 530000.0, 180000.0)
    assert gpkg_wkb_to_wkt(ewkb_pt, None) == "SRID=27700;POINT (530000 180000)"
    assert gpkg_wkb_to_wkt(b"", None) is None
    assert gpkg_wkb_to_wkt(b"GP\x00\x0f\x00\x00\x00\x00\x01", None) is None  # invalid env code 7
    assert gpkg_wkb_to_wkt(b"GP\x00\x03" + b"\x00" * 36, None) is None  # offset >= len
    wkb_bad_poly = struct.pack("<BIII", 1, 3, 1, 2) + struct.pack("<dddd", 0.0, 0.0, 1.0, 1.0)
    assert gpkg_wkb_to_wkt(wkb_bad_poly, None) is None

    # WKT CRS AUTHORITY, PROJ strings, feet unit scale, Southern UTM, Multi-geometries, GPKG 1-point summary, blobs.
    wkt_crs_27700 = 'PROJCS["OSGB36 / BNG",GEOGCS["OSGB36"],PROJECTION["Transverse_Mercator"],UNIT["Foot",0.3048],AUTHORITY["EPSG","27700"]]'
    wkt_crs_geog = 'GEOGCS["WGS 84",DATUM["WGS_1984"],UNIT["degree",0.0174532925199433]]'
    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)

        assert conn.execute("SELECT ST_Area('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))', ?)", (wkt_crs_27700,)).fetchone()[0] == pytest.approx(100.0 * 0.3048 * 0.3048)
        assert conn.execute("SELECT ST_Distance('POINT (0 0)', 'POINT (0 10)', ?)", (wkt_crs_27700,)).fetchone()[0] == pytest.approx(3.048)
        assert conn.execute("SELECT ST_Distance('POINT (21.43 41.99)', 'POINT (21.44 41.99)', ?)", (wkt_crs_geog,)).fetchone()[0] > 700.0
        assert conn.execute("SELECT ST_Length('LINESTRING (0 0, 0 10)', '+proj=tmerc +units=m')").fetchone()[0] == pytest.approx(10.0)
        assert conn.execute("SELECT ST_Length('SRID=3857;LINESTRING (0 0, 1000 0)')").fetchone()[0] > 990.0
        assert conn.execute("SELECT ST_Area('SRID=3857;POLYGON ((0 0, 1000 0, 1000 1000, 0 1000, 0 0))')").fetchone()[0] > 980_000.0

        # Wide geographic polygon/line (>12 deg span -> authalic / geodesic measurement without UTM).
        wide_poly = "SRID=4326;POLYGON ((-5 0, 15 0, 15 1, -5 1, -5 0))"
        assert conn.execute("SELECT ST_Area(?)", (wide_poly,)).fetchone()[0] > 2.0e11
        assert conn.execute("SELECT ST_Perimeter(?)", (wide_poly,)).fetchone()[0] > 4.0e6
        assert conn.execute("SELECT ST_Length('SRID=4326;LINESTRING (-5 0, 15 0)')").fetchone()[0] > 2.0e6
        assert conn.execute("SELECT ST_Distance(?, 'SRID=4326;POINT (0 0.5)')", (wide_poly,)).fetchone()[0] == 0.0
        assert conn.execute("SELECT ST_Area('SRID=4277;POLYGON ((-5 0, 15 0, 15 1, -5 1, -5 0))')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance('SRID=4277;POINT (-5 0)', 'SRID=4277;POINT (15 0)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance('SRID=4277;POINT (-0.12 51.5)', 'SRID=4326;POINT (-0.12 51.5)')").fetchone()[0] is None

        # Southern hemisphere UTM & ETRS89 UTM & cross-CRS projected -> geographic.
        syd1, syd2 = (151.2093, -33.8688), (151.2153, -33.8650)
        assert conn.execute("SELECT ST_Distance(?, ?, ?, ?)", (*syd1, *syd2)).fetchone()[0] > 600.0
        u_syd = wgs84_to_utm(*syd1, 56, northern=False)
        syd_poly = (
            f"SRID=32756;POLYGON (({u_syd[0]-50:.2f} {u_syd[1]-50:.2f}, {u_syd[0]+50:.2f} {u_syd[1]-50:.2f}, "
            f"{u_syd[0]+50:.2f} {u_syd[1]+50:.2f}, {u_syd[0]-50:.2f} {u_syd[1]+50:.2f}, {u_syd[0]-50:.2f} {u_syd[1]-50:.2f}))"
        )
        assert conn.execute("SELECT ST_Contains(?, ST_Point(?, ?, 4326))", (syd_poly, *syd1)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Distance(ST_Point(?, ?, 4326), ?)", (*syd1, syd_poly)).fetchone()[0] == 0.0

        u_etrs = wgs84_to_utm(24.9384, 60.1699, 35, northern=True)
        etrs_pt = f"SRID=25835;POINT ({u_etrs[0]:.3f} {u_etrs[1]:.3f})"
        assert conn.execute("SELECT ST_Distance(?, ST_Point(24.9384, 60.1699, 4326))", (etrs_pt,)).fetchone()[0] < 0.01

        # Incompatible CRSs / out-of-range polar lat / non-GB BNG return NULL.
        assert conn.execute("SELECT ST_Distance('SRID=27700;POINT (100 100)', 'SRID=2154;POINT (100 100)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance(0, 86, 1, 86)").fetchone()[0] > 0.0  # >84N falls back to Haversine
        assert conn.execute("SELECT ST_Distance('SRID=32631;POINT (500000 9500000)', ST_Point(0, 86, 4326))").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance('SRID=27700;POINT (530000 180000)', ST_Point(21.43, 41.99, 4326))").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance('SRID=4277;POINT (-0.12 51.5)', 'SRID=32630;POINT (699000 5710000)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance('SRID=2154;POINT (650000 6860000)', ST_Point(2.35, 48.85, 4326))").fetchone()[0] is None

        # Multi-geometries, centroids, non-intersecting planar distances, line/point containment, GPKG summary & blobs.
        mp = "SRID=27700;MULTIPOINT ((0 0), (10 0))"
        mls = "SRID=27700;MULTILINESTRING ((0 10, 10 10), (20 10, 30 10))"
        mpoly = "SRID=27700;MULTIPOLYGON (((0 20, 10 20, 10 30, 0 30, 0 20)), ((20 20, 30 20, 30 30, 20 30, 20 20)))"
        degen_poly = "SRID=27700;POLYGON ((0 0, 5 0, 10 0, 0 0))"
        assert conn.execute("SELECT ST_Centroid(?)", (mp,)).fetchone()[0] == "SRID=27700;POINT (5 0)"
        assert conn.execute("SELECT ST_Centroid(?)", (mls,)).fetchone()[0] == "SRID=27700;POINT (15 10)"
        assert conn.execute("SELECT ST_Centroid(?)", (mpoly,)).fetchone()[0] == "SRID=27700;POINT (15 25)"
        assert conn.execute("SELECT ST_GeometryType(ST_Centroid(?))", (degen_poly,)).fetchone()[0] == "Point"
        assert conn.execute("SELECT ST_Distance(?, ?)", (mp, mls)).fetchone()[0] == pytest.approx(10.0)
        assert conn.execute("SELECT ST_Distance(?, ?)", (mls, mp)).fetchone()[0] == pytest.approx(10.0)
        assert conn.execute("SELECT ST_Distance(?, ?)", (mls, mpoly)).fetchone()[0] == pytest.approx(10.0)
        assert conn.execute("SELECT ST_Area(?), ST_Length(?), ST_Perimeter(?)", (mp, mp, mp)).fetchone() == (0.0, 0.0, 0.0)
        assert conn.execute("SELECT ST_Contains('LINESTRING (0 0, 10 0)', 'POINT (5 0)')").fetchone()[0] == 1
        assert conn.execute("SELECT ST_Contains('POINT (5 0)', 'POINT (5 0)')").fetchone()[0] == 1
        assert conn.execute("SELECT ST_Contains('POINT (5 0)', 'LINESTRING (0 0, 10 0)')").fetchone()[0] == 0
        assert conn.execute("SELECT ST_Intersects('POINT (5 0)', 'POINT (5 0)')").fetchone()[0] == 1
        assert conn.execute("SELECT ST_Intersects('LINESTRING (0 0, 10 10)', 'LINESTRING (0 10, 10 0)')").fetchone()[0] == 1

        # Concave U-polygon where segment endpoints & midpoint are inside/mixed, testing segment subdivision.
        u_poly = "POLYGON ((0 0, 30 0, 30 30, 20 30, 20 10, 10 10, 10 30, 0 30, 0 0))"
        assert conn.execute("SELECT ST_Contains(?, 'LINESTRING (5 25, 25 25)')", (u_poly,)).fetchone()[0] == 0
        u_narrow = "POLYGON ((0 0, 40 0, 40 40, 22 40, 22 5, 21 5, 21 40, 0 40, 0 0))"
        assert conn.execute("SELECT ST_Contains(?, 'LINESTRING (2 30, 38 30)')", (u_narrow,)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Contains(?, 'LINESTRING (2 2, 2 2)')", (u_narrow,)).fetchone()[0] == 1

        # GPKG 1-point summary text, WKB blob argument, 1-arg ST_GeomFromText, 4-arg ST_DWithin, 2-arg ST_Perimeter, NULL guards.
        gpkg_sum = "geometry: Point with 1 point (EPSG:27700); bbox: 530000, 180000, 530000, 180000"
        assert conn.execute("SELECT ST_X(?), ST_Y(?)", (gpkg_sum, gpkg_sum)).fetchone() == (530000.0, 180000.0)
        assert conn.execute("SELECT ST_GeometryType(?)", (ewkb_pt,)).fetchone()[0] == "Point"
        assert conn.execute("SELECT ST_GeometryType(?)", (b"bad_wkb",)).fetchone()[0] is None
        assert conn.execute("SELECT ST_GeomFromText('SRID=27700;POINT (1 2)')").fetchone()[0] == "SRID=27700;POINT (1 2)"
        assert conn.execute("SELECT ST_DWithin('POINT (0 0)', 'POINT (3 4)', 5.0, 27700)").fetchone()[0] == 1
        assert conn.execute("SELECT ST_DWithin('POINT (0 0)', 'POINT (3 4)', -1.0, 27700)").fetchone()[0] is None
        assert conn.execute("SELECT ST_DWithin('POINT (0 0)', 'POINT (3 4)', -1.0)").fetchone()[0] is None
        assert conn.execute("SELECT ST_Perimeter('POLYGON ((0 0, 3 0, 3 4, 0 0))', 27700)").fetchone()[0] == pytest.approx(12.0)
        assert conn.execute("SELECT ST_Point('bad', 1)").fetchone()[0] is None
        assert conn.execute("SELECT ST_Point(1, 2, 'undefined')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Point(530000, 180000)").fetchone()[0] == "POINT (530000 180000)"
        assert conn.execute("SELECT ST_GeomFromGeoJSON('not_json')").fetchone()[0] is None
        assert conn.execute("SELECT ST_GeomFromGeoJSON('{bad')").fetchone()[0] is None
        assert conn.execute("SELECT ST_GeomFromGeoJSON('{\"type\": \"Unknown\"}')").fetchone()[0] is None
        assert conn.execute("SELECT ST_GeomFromGeoJSON('{\"type\": \"Point\", \"coordinates\": [10, 20]}')").fetchone()[0] == (
            "SRID=4326;POINT (10 20)"
        )
        assert conn.execute("SELECT ST_GeomFromText('POINT (1 2)', 'undefined')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance('bad', 'POINT (0 0)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance('bad', 0, 1, 1)").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance(530000, 180000, 530300, 180400)").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance(530000, 180000, 530300, 180400, 0)").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance(0, 0, 1, 1, 0)").fetchone()[0] == pytest.approx(
            conn.execute("SELECT ST_Distance(0, 0, 1, 1)").fetchone()[0]
        )
        assert conn.execute("SELECT ST_Distance(0, 0, 1, 1, -1)").fetchone()[0] is None
        assert conn.execute("SELECT ST_Contains('bad', 'POINT (0 0)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Contains('SRID=27700;POINT (0 0)', 'SRID=2154;POINT (0 0)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Intersects('bad', 'POINT (0 0)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_Intersects('SRID=27700;POINT (0 0)', 'SRID=2154;POINT (0 0)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_PointInPolygon('bad', 0, ?)", (u_poly,)).fetchone()[0] is None
        assert conn.execute("SELECT ST_PointInPolygon(10, 10, 'SRID=27700;POLYGON ((530000 180000, 530100 180000, 530100 180100, 530000 180000))', 'EPSG:4326')").fetchone()[0] is None
        assert conn.execute("SELECT ST_PointInPolygon(10, 10, ?, 0)", (u_poly,)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_PointInPolygon(10, 10, ?, -1)", (u_poly,)).fetchone()[0] is None

    with closing(sqlite3.connect(":memory:")) as conn_geog_def:
        register_spatial_functions(conn_geog_def, default_crs="EPSG:4258")
        assert conn_geog_def.execute("SELECT ST_Point(21.43, 41.99)").fetchone()[0] == "SRID=4258;POINT (21.43 41.99)"
        assert conn_geog_def.execute("SELECT ST_Distance(21.43, 41.99, 21.44, 41.99)").fetchone()[0] > 700.0
        assert conn_geog_def.execute("SELECT ST_Point('21.43', '41.99')").fetchone()[0] == "SRID=4258;POINT (21.43 41.99)"
        assert conn_geog_def.execute("SELECT ST_Point(NULL, 1)").fetchone()[0] is None
        assert conn_geog_def.execute("SELECT ST_GeometryType('POINT (bad)')").fetchone()[0] is None
        assert conn_geog_def.execute(
            "SELECT ST_SetSRID('{\"type\": \"Point\", \"crs\": {\"properties\": {}}, \"coordinates\": [530000, 180000]}', 27700)"
        ).fetchone()[0] == "SRID=27700;POINT (530000 180000)"
        assert conn_geog_def.execute(
            "SELECT ST_GeomFromGeoJSON('{\"type\": \"Point\", \"coordinates\": [530000, 180000]}')"
        ).fetchone()[0] == "POINT (530000 180000)"
        assert conn_geog_def.execute(
            "SELECT ST_Area('POLYGON ((0 0, 1000 0, 1000 1000, 0 1000))', '+proj=merc +a=6378137 +b=6378137')"
        ).fetchone()[0] > 980_000.0
        assert conn_geog_def.execute("SELECT ST_Area('POLYGON ((0 0, 10 0, 10 10))', 'unknown_crs')").fetchone()[0] is None
        assert conn_geog_def.execute(
            "SELECT ST_Distance(ST_Point(-0.1276, 51.5072, 4326), ST_Point(0, 0, 'CONTEXT_PROJ:EPSG:27700:0.3048'))"
        ).fetchone()[0] > 100_000.0
        assert conn_geog_def.execute(
            "SELECT ST_Distance(ST_Point(0, 0, 'CONTEXT_PROJ:EPSG:27700:0.3048'), ST_Point(-0.1276, 51.5072, 4326))"
        ).fetchone()[0] > 100_000.0
        assert conn_geog_def.execute(
            "SELECT ST_Intersects('POINT (5 0)', 'LINESTRING (0 0, 0 0, 10 0)')"
        ).fetchone()[0] == 1
        assert conn_geog_def.execute(
            "SELECT ST_Intersects('LINESTRING (0 0, 10 0)', 'POINT (5 0)')"
        ).fetchone()[0] == 1
        assert conn_geog_def.execute(
            "SELECT ST_Distance('SRID=27700;POINT (5 5)', 'SRID=27700;LINESTRING (0 0, 0 0)')"
        ).fetchone()[0] == pytest.approx(math.hypot(5.0, 5.0))
        assert conn_geog_def.execute(
            "SELECT ST_Centroid('SRID=27700;LINESTRING (5 5, 5 5)')"
        ).fetchone()[0] == "SRID=27700;POINT (5 5)"


def test_fix1_gpkg_with_definition_column_preserves_srid_4326_and_27700(tmp_path: Path) -> None:
    from genai_skopje.sql.spatial import _resolve_srid_code, gpkg_wkb_to_wkt

    wkt_4326 = 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]'
    wkt_27700_no_outer_auth = 'PROJCS["OSGB36 / BNG",GEOGCS["OSGB36",DATUM["OSGB_1936"],AUTHORITY["EPSG","4277"]],PROJECTION["Transverse_Mercator"],UNIT["metre",1]]'
    # Combined strings produced by store._load_gpkg_crs_defs when gpkg_spatial_ref_sys has `definition`:
    assert _resolve_srid_code(f"EPSG:4326 {wkt_4326}") == 4326
    assert _resolve_srid_code(wkt_4326) == 4326
    assert _resolve_srid_code(f"EPSG:27700 {wkt_27700_no_outer_auth}") == 27700
    # PROJCS without outer authority and without leading EPSG prefix must NOT leak nested GEOGCS EPSG:4277!
    assert _resolve_srid_code(wkt_27700_no_outer_auth) is None
    # EWKB SRID fallback when crs_hint is a known projected WKT without an EPSG code:
    ewkb_27700 = struct.pack("<BIIdd", 1, 0x20000001, 27700, 530000.0, 180000.0)
    assert gpkg_wkb_to_wkt(ewkb_27700, wkt_27700_no_outer_auth) == "SRID=27700;POINT (530000 180000)"

    # Full GPKG materialization with mandatory `definition` column on both EPSG:4326 and EPSG:27700 layers:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gconn = sqlite3.connect(":memory:")
    gconn.execute(
        "CREATE TABLE gpkg_spatial_ref_sys ("
        "srs_name TEXT, srs_id INTEGER, organization TEXT, organization_coordsys_id INTEGER, definition TEXT)"
    )
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS 84', 4326, 'EPSG', 4326, ?)", (wkt_4326,))
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('OSGB36 / BNG', 27700, 'EPSG', 27700, ?)", (wkt_27700_no_outer_auth,))
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('pts_wgs', 'features'), ('parcels_bng', 'features')")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('pts_wgs', 'geom_blob'), ('parcels_bng', 'geom_blob')")
    gconn.execute("CREATE TABLE pts_wgs (id INTEGER PRIMARY KEY, geom_blob BLOB)")
    gconn.execute("INSERT INTO pts_wgs VALUES (1, ?)", (_gpb_point(21.43, 41.99, 4326),))
    gconn.execute("CREATE TABLE parcels_bng (id INTEGER PRIMARY KEY, geom_blob BLOB)")
    ring = [(530000.0, 180000.0), (530040.0, 180000.0), (530040.0, 180025.0), (530000.0, 180025.0), (530000.0, 180000.0)]
    gconn.execute("INSERT INTO parcels_bng VALUES (1, ?)", (_gpb_polygon(ring, 27700),))
    gconn.execute("PRAGMA application_id = 0x47504B47")
    s_gpkg = _make_source(data_dir, "full_def.gpkg", gconn.serialize(), "S_GPKG_DEF")
    gconn.close()

    with SqlStore(data_dir, readers, tools, None, spatial_geom=True) as store:
        mat = store.materialize(s_gpkg)
        with SqlSession([("S1", mat)], spatial_functions=True) as sess:
            wkt_pt = sess.execute("SELECT geom FROM pts_wgs").rows[0][0]
            wkt_pl = sess.execute("SELECT geom FROM parcels_bng").rows[0][0]
            area_pl = sess.execute("SELECT ST_Area(geom) FROM parcels_bng").rows[0][0]
            assert str(wkt_pt).startswith("SRID=4326;POINT")
            assert str(wkt_pl).startswith("SRID=27700;POLYGON")
            assert area_pl == pytest.approx(1000.0)


def test_fix2_st_pip_3_never_treats_lonlat_degrees_as_projected_metres() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        # EPSG:6316 (MGI 1901 / Balkans zone 7) cannot reproject WGS84 (21.43, 41.99) without datum shift;
        # ST_PointInPolygon(21.43, 41.99, geom) MUST return NULL, never 0!
        mgi_poly = (
            "SRID=6316;POLYGON ((7535000 4650000, 7536000 4650000, "
            "7536000 4651000, 7535000 4651000, 7535000 4650000))"
        )
        assert conn.execute("SELECT ST_PointInPolygon(21.43, 41.99, ?)", (mgi_poly,)).fetchone()[0] is None
        # Likewise a WGS84 point outside Great Britain against EPSG:27700 returns NULL, never 0!
        bng_poly = "SRID=27700;POLYGON ((530000 180000, 530100 180000, 530100 180100, 530000 180100, 530000 180000))"
        assert conn.execute("SELECT ST_PointInPolygon(21.43, 41.99, ?)", (bng_poly,)).fetchone()[0] is None


def test_fix4_planar_contains_rejects_inner_polygon_covering_outer_hole() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    donut = "SRID=27700;POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0), (40 40, 60 40, 60 60, 40 60, 40 40))"
    solid_over_hole = "SRID=27700;POLYGON ((30 30, 70 30, 70 70, 30 70, 30 30))"
    exact_hole_fill = "SRID=27700;POLYGON ((40 40, 60 40, 60 60, 40 60, 40 40))"
    annulus_around_hole = (
        "SRID=27700;POLYGON ((30 30, 70 30, 70 70, 30 70, 30 30), (35 35, 65 35, 65 65, 35 65, 35 35))"
    )
    touching_hole_edge = "SRID=27700;POLYGON ((10 10, 40 10, 40 60, 10 60, 10 10))"
    concave_hole_donut = (
        "SRID=27700;POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0), "
        "(30 30, 70 30, 70 70, 60 70, 60 40, 40 40, 40 70, 30 70, 30 30))"
    )
    concave_hole_fill = "SRID=27700;POLYGON ((30 30, 70 30, 70 70, 60 70, 60 40, 40 40, 40 70, 30 70, 30 30))"

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        assert conn.execute("SELECT ST_Contains(?, ?)", (donut, solid_over_hole)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Within(?, ?)", (solid_over_hole, donut)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Contains(?, ?)", (donut, exact_hole_fill)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Contains(?, ?)", (donut, annulus_around_hole)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Contains(?, ?)", (donut, touching_hole_edge)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Contains(?, ?)", (concave_hole_donut, concave_hole_fill)).fetchone()[0] == 0


def test_fix7_utm_meridian_span_epsg3067_bbox_lru_and_geodesic_segment_distance() -> None:
    from genai_skopje.sql.spatial import SpatialCache, _parse_geom_text, register_spatial_functions

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        # 7a: EPSG:3067 (TM35FIN = UTM 35N) reprojects Helsinki WGS84 cleanly, while far-longitude (-122.4, 37.7)
        #     against EPSG:32634 / EPSG:3067 is outside +-6 deg central meridian and returns NULL!
        u_hel = wgs84_to_utm(24.9384, 60.1699, 35, northern=True)
        hel_poly = (
            f"SRID=3067;POLYGON (({u_hel[0]-50:.2f} {u_hel[1]-50:.2f}, {u_hel[0]+50:.2f} {u_hel[1]-50:.2f}, "
            f"{u_hel[0]+50:.2f} {u_hel[1]+50:.2f}, {u_hel[0]-50:.2f} {u_hel[1]+50:.2f}, {u_hel[0]-50:.2f} {u_hel[1]-50:.2f}))"
        )
        assert conn.execute("SELECT ST_Contains(?, ST_Point(24.9384, 60.1699, 4326))", (hel_poly,)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Distance('SRID=32634;POINT (500000 4650000)', ST_Point(-122.4, 37.7, 4326))").fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance(?, ST_Point(-122.4, 37.7, 4326))", (hel_poly,)).fetchone()[0] is None

        # 7b: _parse_geom_text uses session-scoped SpatialCache (hits >= 1 on repeated geometry strings, zero module cache).
        assert not hasattr(_parse_geom_text, "cache_info")
        sc = SpatialCache(max_vertices=10_000)
        _parse_geom_text(hel_poly, crs_override=None, default_crs=None, cache=sc)
        _parse_geom_text(hel_poly, crs_override=None, default_crs=None, cache=sc)
        assert sc.hits >= 1 and sc.misses == 1

        # 7c: Wide-span geodesic distance from POINT(0, 1) to equatorial LINESTRING(-20 0, 20 0) is ~111.2 km (1 deg lat),
        #     NOT ~2,226 km vertex distance to (-20, 0)!
        d_eq = conn.execute(
            "SELECT ST_Distance('SRID=4326;POINT (0 1)', 'SRID=4326;LINESTRING (-20 0, 20 0)')"
        ).fetchone()[0]
        assert 110_500.0 < d_eq < 112_000.0
        # And segment-to-segment across wide span: LINESTRING(0 1, 0 5) to LINESTRING(-20 0, 20 0) is also ~111.2 km!
        d_seg = conn.execute(
            "SELECT ST_Distance('SRID=4326;LINESTRING (0 1, 0 5)', 'SRID=4326;LINESTRING (-20 0, 20 0)')"
        ).fetchone()[0]
        assert 110_500.0 < d_seg < 112_000.0
        # Past arc endpoint clamps to endpoint distance; degenerate 0-length arc uses point distance.
        assert conn.execute(
            "SELECT ST_Distance('SRID=4326;POINT (30 1)', 'SRID=4326;LINESTRING (-20 0, 20 0)')"
        ).fetchone()[0] > 1_000_000.0
        assert conn.execute(
            "SELECT ST_Distance('SRID=4326;POINT (30 1)', 'SRID=4326;LINESTRING (20 0, 20 0)')"
        ).fetchone()[0] > 1_000_000.0
        # North Pole (0, 90) is orthogonal to the equatorial plane (q_norm == 0 -> falls back to endpoint Haversine ~10,007.5 km).
        d_pole = conn.execute(
            "SELECT ST_Distance('SRID=4326;POINT (0 90)', 'SRID=4326;LINESTRING (-20 0, 20 0)')"
        ).fetchone()[0]
        assert 10_000_000.0 < d_pole < 10_020_000.0
        # Line/MultiLine containing a Polygon is False (even when outer bbox encloses inner polygon bbox);
        # collinear point outside segment within outer MultiLine bbox is also False; degenerate 0-area hole is handled safely.
        outer_mls = "SRID=27700;MULTILINESTRING ((0 0, 10 0), (100 100, 110 110))"
        inner_box = "SRID=27700;POLYGON ((20 20, 30 20, 30 30, 20 30, 20 20))"
        assert conn.execute("SELECT ST_Contains(?, ?)", (outer_mls, inner_box)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Contains(?, 'SRID=27700;POINT (20 0)')", (outer_mls,)).fetchone()[0] == 0
        degen_hole_poly = "SRID=27700;POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0), (40 40, 50 40, 60 40, 40 40))"
        assert conn.execute("SELECT ST_Contains(?, ?)", (degen_hole_poly, inner_box)).fetchone()[0] == 1
        # GEOGCS ending with a nested block (`AXIS[...]`) exercises _strip_blocks reaching pos == len(wkt),
        # and ST_GeomFromText round-trips the full WKT CRS losslessly via `CRS=...;`.
        from genai_skopje.sql.spatial import geojson_to_wkt
        wkt_end_blk = 'GEOGCS["WGS 84",AUTHORITY["EPSG","4326"],AXIS["Lat",NORTH]]'
        assert geojson_to_wkt({"type": "Point", "coordinates": [21.43, 41.99]}, wkt_end_blk) == (
            "SRID=4326;POINT (21.43 41.99)"
        )
        rt_wkt_crs = conn.execute("SELECT ST_GeomFromText('POINT (21.43 41.99)', ?)", (wkt_end_blk,)).fetchone()[0]
        assert rt_wkt_crs is not None and conn.execute("SELECT ST_X(?)", (rt_wkt_crs,)).fetchone()[0] == pytest.approx(21.43)
        assert conn.execute(
            "SELECT ST_Contains('SRID=4326;POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))', ?)",
            (rt_wkt_crs,),
        ).fetchone()[0] == 1


def test_c22_degenerate_2vertex_ring_pip_null_crs_schema_lonlat_and_scanline_guard() -> None:
    from genai_skopje.sql.spatial import (
        SPATIAL_SCHEMA_NOTE,
        ParsedGeom,
        _interior_point_of_ring,
        _measure_single,
        _point_in_ring,
        register_spatial_functions,
    )

    # Note G: SPATIAL_SCHEMA_NOTE explicitly states x = lon/easting and y = lat/northing.
    assert "lon" in SPATIAL_SCHEMA_NOTE and "lat" in SPATIAL_SCHEMA_NOTE

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        # Fix #3: closed 3-tuple ring ((A, B, A)) has only 2 distinct vertices -> returns NULL, never OperationalError!
        degen_2pt = "SRID=32634;POLYGON((500000 4600000, 500100 4600000, 500000 4600000))"
        assert conn.execute("SELECT ST_Area(?)", (degen_2pt,)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Perimeter(?)", (degen_2pt,)).fetchone()[0] is None

        # MultiPolygon with one valid part and one 2-vertex degenerate part in SUM(ST_Area(geom)) never aborts SELECT!
        valid_sq = "SRID=32634;POLYGON((500000 4600000, 500100 4600000, 500100 4600100, 500000 4600100, 500000 4600000))"
        mp_mixed = (
            "SRID=32634;MULTIPOLYGON("
            "((500000 4600000, 500100 4600000, 500100 4600100, 500000 4600100, 500000 4600000)), "
            "((500000 4600000, 500100 4600000, 500000 4600000)))"
        )
        conn.execute("CREATE TABLE zones_deg (g TEXT)")
        conn.executemany("INSERT INTO zones_deg VALUES (?)", [(valid_sq,), (degen_2pt,), (mp_mixed,)])
        assert conn.execute("SELECT SUM(ST_Area(g)) FROM zones_deg").fetchone()[0] == pytest.approx(10_000.0)
        # Direct _measure_single guard if a constructed/projected ParsedGeom ever holds a 2-vertex closed ring:
        raw_deg = ParsedGeom(
            "Polygon",
            polys=((((0.0, 0.0), (10.0, 0.0), (0.0, 0.0)),),),
            crs="EPSG:32634",
            bbox_val=(0.0, 0.0, 10.0, 0.0),
        )
        assert _measure_single(raw_deg, "area") is None

        # Fix #4: ST_PointInPolygon(lon, lat, bare_projected_wkt_without_srid) MUST return NULL, never 0!
        bare_proj = "POLYGON((7530000 4640000, 7531000 4640000, 7531000 4641000, 7530000 4641000, 7530000 4640000))"
        assert conn.execute("SELECT ST_PointInPolygon(21.4, 42.0, ?)", (bare_proj,)).fetchone()[0] is None
        bare_geog = "POLYGON((21.4 42.0, 21.5 42.0, 21.5 42.1, 21.4 42.1, 21.4 42.0))"
        assert conn.execute("SELECT ST_PointInPolygon(7530500, 4640500, ?)", (bare_geog,)).fetchone()[0] is None
        # Matching bare coordinate regimes without SRID still evaluate cleanly when default_crs is None:
        assert conn.execute("SELECT ST_PointInPolygon(7530500, 4640500, ?)", (bare_proj,)).fetchone()[0] == 1

    # Fix #7a: _interior_point_of_ring must verify _point_in_ring(xm, ym, ring) == 1 in scanline intervals
    # (skipping both <= _EPS whiskers and 1.5e-9 whiskers where midpoint lies within _EPS of boundary -> code 2).
    whisker_concave = (
        (0.0, -10.0), (0.5e-9, -10.0), (0.5e-9, 0.0),
        (1.5e-9, 0.0), (1.5e-9, 10.0),
        (70.0, 10.0), (70.0, 90.0), (60.0, 90.0), (60.0, 20.0),
        (10.0, 20.0), (10.0, 90.0), (0.0, 90.0), (0.0, -10.0),
    )
    ip = _interior_point_of_ring(whisker_concave)
    assert ip is not None
    assert _point_in_ring(ip[0], ip[1], whisker_concave) == 1


def _circle_wkt(cx: float, cy: float, radius: float, n_verts: int, srid: int | None = None) -> str:
    pts = [
        f"{cx + radius * math.cos(2.0 * math.pi * i / n_verts):.6f} "
        f"{cy + radius * math.sin(2.0 * math.pi * i / n_verts):.6f}"
        for i in range(n_verts)
    ]
    pts.append(pts[0])
    pfx = f"SRID={srid};" if srid is not None else ""
    return f"{pfx}POLYGON (({', '.join(pts)}))"


def _span_line_wkt(lat: float, n_verts: int, lon_start: float = 0.0, lon_end: float = 30.0, srid: int = 4326) -> str:
    pts = [
        f"{lon_start + (lon_end - lon_start) * i / (n_verts - 1):.6f} {lat:.6f}"
        for i in range(n_verts)
    ]
    return f"SRID={srid};LINESTRING ({', '.join(pts)})"


def test_c23_spatial_batch_projection_cache_xsweep_and_max_seg_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    import time
    import genai_skopje.sql.spatial as sp_mod
    from genai_skopje.sql.spatial import SpatialCache, register_spatial_functions

    # 1) Fix #2a: max_seg_ops cap returns NULL immediately on oversized segment pairs!
    line_250_a = _span_line_wkt(0.0, 250)
    line_250_b = _span_line_wkt(1.0, 250)
    line_500_a = _span_line_wkt(0.0, 500)
    line_500_b = _span_line_wkt(1.0, 500)
    line_1000_a = _span_line_wkt(0.0, 1000)
    line_1000_b = _span_line_wkt(1.0, 1000)
    circ_outer_2000 = _circle_wkt(500000.0, 4650000.0, 1000.0, 2000, srid=32634)
    circ_inner_2000 = _circle_wkt(500000.0, 4650000.0, 500.0, 2000, srid=32634)
    circ_shift_2000 = _circle_wkt(500800.0, 4650000.0, 500.0, 2000, srid=32634)
    circ_far_2000 = _circle_wkt(505000.0, 4650000.0, 500.0, 2000, srid=32634)

    batch_cache = SpatialCache(max_vertices=50_000)
    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, cache=batch_cache)  # default max_seg_ops = 100,000
        t0 = time.perf_counter()
        assert conn.execute("SELECT ST_Distance(?, ?)", (line_500_a, line_500_b)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance(?, ?)", (line_1000_a, line_1000_b)).fetchone()[0] is None
        assert conn.execute("SELECT ST_DWithin(?, ?, 200000.0)", (line_500_a, line_500_b)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Contains(?, ?)", (circ_outer_2000, circ_inner_2000)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Intersects(?, ?)", (circ_outer_2000, circ_shift_2000)).fetchone()[0] is None
        assert time.perf_counter() - t0 < 2.0

        # 250 x 250 wide-span geodesic lines (62,001 <= 100,000) return exact ~111.2 km!
        t_g = time.perf_counter()
        d_250 = conn.execute("SELECT ST_Distance(?, ?)", (line_250_a, line_250_b)).fetchone()[0]
        el_g = time.perf_counter() - t_g
        assert d_250 is not None and 110_500.0 < d_250 < 112_000.0
        assert el_g < 5.0, f"250x250 geodesic ST_Distance took {el_g:.3f}s"
        assert conn.execute("SELECT ST_DWithin(?, ?, 120000.0)", (line_250_a, line_250_b)).fetchone()[0] == 1

        # 2) Fix #1 + Remark 4: 2000 GTFS stops x 500-vertex zone in SRID=4326 projects `zone_500` ONCE (call-count proof)!
        zone_500 = _circle_wkt(21.43, 41.99, 0.01, 500, srid=4326)
        conn.execute("CREATE TABLE stops_perf (id INTEGER, stop_lon REAL, stop_lat REAL)")
        stops_data = [
            (i, 21.35 + (i % 50) * 0.004, 41.91 + (i // 50) * 0.004)
            for i in range(2000)
        ]
        conn.executemany("INSERT INTO stops_perf VALUES (?, ?, ?)", stops_data)

        utm_calls = 0
        orig_utm = sp_mod.wgs84_to_utm

        def _counting_utm(lon: float, lat: float, zone: int, northern: bool = True) -> tuple[float, float]:
            nonlocal utm_calls
            utm_calls += 1
            return orig_utm(lon, lat, zone, northern=northern)

        monkeypatch.setattr(sp_mod, "wgs84_to_utm", _counting_utm)
        hits_before = batch_cache.hits

        t_pip = time.perf_counter()
        cnt_pip = conn.execute(
            "SELECT SUM(ST_PointInPolygon(stop_lon, stop_lat, ?)) FROM stops_perf", (zone_500,)
        ).fetchone()[0]
        el_pip = time.perf_counter() - t_pip

        t_con = time.perf_counter()
        cnt_con = conn.execute(
            "SELECT SUM(ST_Contains(?, ST_Point(stop_lon, stop_lat))) FROM stops_perf", (zone_500,)
        ).fetchone()[0]
        el_con = time.perf_counter() - t_con
        utm_after_topo = utm_calls

        t_dw = time.perf_counter()
        cnt_dw = conn.execute(
            "SELECT SUM(ST_DWithin(?, ST_Point(stop_lon, stop_lat), 250.0)) FROM stops_perf", (zone_500,)
        ).fetchone()[0]
        el_dw = time.perf_counter() - t_dw

        assert cnt_pip == cnt_con and cnt_pip > 0
        assert cnt_dw >= cnt_pip
        # Geographic-on-geographic topology needs ZERO UTM projections!
        assert utm_after_topo == 0
        # Metric ST_DWithin projects `zone_500` (501 vertices) ONCE + 2000 stop points = 2501 calls (vs >1,000,000 uncached)!
        assert utm_calls <= 2600
        assert batch_cache.hits - hits_before >= 5990
        assert el_pip < 5.0 and el_con < 5.0 and el_dw < 5.0

        # Also cover OSGB36 in-GB & out-of-GB-polygon-inside-GB-bbox (Dublin) and Web Mercator in topology!
        assert conn.execute(
            "SELECT ST_Distance('SRID=4277;POINT (-0.1276 51.5072)', 'SRID=4277;POINT (-0.1276 51.5162)')"
        ).fetchone()[0] > 900.0
        assert conn.execute(
            "SELECT ST_Contains('SRID=4277;POLYGON ((-0.14 51.50, -0.11 51.50, -0.11 51.52, -0.14 51.52, -0.14 51.50))', "
            "'SRID=4277;POINT (-0.1276 51.5072)')"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Contains('SRID=4277;POLYGON ((-6.30 53.30, -6.20 53.30, -6.20 53.40, -6.30 53.40, -6.30 53.30))', "
            "'SRID=4277;POINT (-6.26 53.35)')"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Area('SRID=4277;POLYGON ((-6.30 53.30, -6.20 53.30, -6.20 53.40, -6.30 53.40, -6.30 53.30))')"
        ).fetchone()[0] is None
        assert conn.execute(
            "SELECT ST_Intersects('SRID=4326;POINT (0 0)', 'SRID=4326;LINESTRING (-95 0, 95 0)')"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Contains('SRID=3857;POLYGON ((-1000 -1000, 1000 -1000, 1000 1000, -1000 1000, -1000 -1000))', "
            "'SRID=4326;POINT (0 0)')"
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Contains('SRID=4326;POLYGON ((-1 -1, 1 -1, 1 1, -1 1, -1 -1))', 'SRID=3857;POINT (0 0)')"
        ).fetchone()[0] == 1

    # 3) Fix #2b: with max_seg_ops=5,000,000, 2000 x 2000 circle ST_Contains / ST_Distance runs in < 0.5 s via X-sweep!
    with closing(sqlite3.connect(":memory:")) as conn_hi:
        register_spatial_functions(conn_hi, max_seg_ops=5_000_000)
        t_hi = time.perf_counter()
        assert conn_hi.execute("SELECT ST_Contains(?, ?)", (circ_outer_2000, circ_inner_2000)).fetchone()[0] == 1
        assert conn_hi.execute("SELECT ST_Contains(?, ?)", (circ_outer_2000, circ_shift_2000)).fetchone()[0] == 0
        d_far = conn_hi.execute("SELECT ST_Distance(?, ?)", (circ_outer_2000, circ_far_2000)).fetchone()[0]
        el_hi = time.perf_counter() - t_hi
        assert d_far == pytest.approx(3500.0, rel=1e-3)
        assert el_hi < 5.0, f"2000x2000 high-cap spatial ops took {el_hi:.3f}s"
        # Single-segment max_seg_ops=2 check on ST_PointInPolygon:
        with closing(sqlite3.connect(":memory:")) as conn_tiny:
            register_spatial_functions(conn_tiny, max_seg_ops=2)
            assert conn_tiny.execute("SELECT ST_PointInPolygon(500000, 4650000, ?)", (circ_outer_2000,)).fetchone()[0] is None
            assert conn_tiny.execute("SELECT ST_PointInPolygon(21.43, 41.99, ?, 4326)", (circ_outer_2000,)).fetchone()[0] is None


def test_c33_single_crs_rule_unified_matrix_across_all_spatial_functions() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    bng_e, bng_n = wgs84_to_bng(-0.1276, 51.5072)
    bng_poly_srid = (
        f"SRID=27700;POLYGON (({bng_e - 100:.3f} {bng_n - 100:.3f}, {bng_e + 100:.3f} {bng_n - 100:.3f}, "
        f"{bng_e + 100:.3f} {bng_n + 100:.3f}, {bng_e - 100:.3f} {bng_n + 100:.3f}, {bng_e - 100:.3f} {bng_n - 100:.3f}))"
    )
    bng_poly_bare = bng_poly_srid.split(";", 1)[1]
    local_poly_bare = "POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))"
    proj_poly_bare = "POLYGON ((7530000 4640000, 7531000 4640000, 7531000 4641000, 7530000 4641000, 7530000 4640000))"
    geog_poly_bare = "POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))"
    geog_poly_srid = f"SRID=4326;{geog_poly_bare}"
    mgi_poly_srid = f"SRID=6316;{proj_poly_bare}"
    epsg3909_poly_bare = "POLYGON ((536000 4648000, 538000 4648000, 538000 4650000, 536000 4650000, 536000 4648000))"
    epsg3909_poly_srid = f"SRID=3909;{epsg3909_poly_bare}"
    epsg3909_poly_gj = json.dumps({
        "type": "Polygon",
        "crs": {"type": "name", "properties": {"name": "EPSG:3909"}},
        "coordinates": [[
            [536000, 4648000], [538000, 4648000], [538000, 4650000],
            [536000, 4650000], [536000, 4648000],
        ]],
    })

    # Unified case table:
    # (case_id, default_crs, poly_wkt, px, py, pt_crs_opt, expected_topo, expected_metric_known)
    # Every row is executed through ALL 6 functions:
    #   ST_PointInPolygon, ST_Contains, ST_Within, ST_Intersects, ST_DWithin(..., 1.0), ST_Distance
    cases: list[tuple[str, str | None, str, float, float, str | None, int | None, bool]] = [
        # 1) Both bare, comparable local range [0..100] x [0..100] (review §2 case 2!)
        ("bare_local_in", None, local_poly_bare, 50.0, 50.0, None, 1, False),
        ("bare_local_out", None, local_poly_bare, 150.0, 150.0, None, 0, False),
        # 2) Both bare, comparable projected metres range
        ("bare_proj_in", None, proj_poly_bare, 7530500.0, 4640500.0, None, 1, False),
        ("bare_proj_out", None, proj_poly_bare, 7535000.0, 4645000.0, None, 0, False),
        # 3) Both bare, comparable lon/lat range
        ("bare_geog_in", None, geog_poly_bare, 21.43, 42.00, None, 1, False),
        ("bare_geog_out", None, geog_poly_bare, 21.60, 42.20, None, 0, False),
        # 4) Both bare, mismatched lon/lat vs projected metres (review §2 case 1!) -> ALL 6 NULL!
        ("bare_mismatch_proj_poly_ll_pt", None, proj_poly_bare, 21.4, 42.0, None, None, False),
        ("bare_mismatch_ll_poly_proj_pt", None, geog_poly_bare, 7530500.0, 4640500.0, None, None, False),
        # 5) One side with CRS, the other bare:
        #    - bare non-lon/lat point vs SRID poly without default_crs -> NULL
        #    - bare polygon vs SRID point without default_crs -> NULL
        #    - bare lon/lat point vs SRID=4326 (even with projected default_crs!) or vs SRID=27700 when default_crs=None -> WGS84!
        ("one_crs_srid_poly_bare_proj_pt", None, bng_poly_srid, bng_e, bng_n, None, None, False),
        ("one_crs_srid_poly_bare_ll_pt_in", None, bng_poly_srid, -0.1276, 51.5072, None, 1, True),
        ("one_crs_srid_poly_bare_ll_pt_out", None, bng_poly_srid, -0.0900, 51.5200, None, 0, True),
        ("one_crs_geog_poly_bare_ll_pt_in", None, geog_poly_srid, 21.43, 42.00, None, 1, True),
        ("one_crs_geog_poly_bare_ll_pt_out", None, geog_poly_srid, 21.60, 42.20, None, 0, True),
        ("ctx_27700_geog_poly_bare_ll_pt_in", "EPSG:27700", geog_poly_srid, 21.43, 42.00, None, 1, True),
        ("ctx_27700_geog_poly_bare_ll_pt_out", "EPSG:27700", geog_poly_srid, 21.60, 42.20, None, 0, True),
        ("one_crs_bare_poly_srid_pt", None, bng_poly_bare, bng_e, bng_n, "EPSG:27700", None, False),
        ("one_crs_bare_geog_poly_srid_pt", None, geog_poly_bare, 21.43, 42.00, "EPSG:4326", None, False),
        # 6) One side with CRS, the other bare, with Context default_crs defining the bare side -> ALL 6 agree!
        ("ctx_27700_srid_poly_bare_pt_in", "EPSG:27700", bng_poly_srid, bng_e, bng_n, None, 1, True),
        ("ctx_27700_srid_poly_bare_pt_out", "EPSG:27700", bng_poly_srid, bng_e + 500.0, bng_n, None, 0, True),
        ("ctx_27700_bare_poly_srid_pt_in", "EPSG:27700", bng_poly_bare, -0.1276, 51.5072, "EPSG:4326", 1, True),
        ("ctx_4326_srid_poly_bare_pt_in", "EPSG:4326", geog_poly_srid, 21.43, 42.00, None, 1, True),
        ("ctx_4326_srid_poly_bare_pt_out", "EPSG:4326", geog_poly_srid, 21.60, 42.20, None, 0, True),
        # 6b) EPSG code outside `_METRIC_EPSG` (`CONTEXT_PROJ:EPSG:3909:1.0`):
        #     bare, explicit SRID=3909, and GeoJSON crs=EPSG:3909 all agree!
        (
            "ctx_3909_bare_poly_bare_pt_in", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_bare, 537000.0, 4649000.0, None, 1, True,
        ),
        (
            "ctx_3909_bare_poly_bare_pt_out", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_bare, 545000.0, 4649000.0, None, 0, True,
        ),
        (
            "ctx_3909_bare_poly_srid_pt_in", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_bare, 537000.0, 4649000.0, "EPSG:3909", 1, True,
        ),
        (
            "ctx_3909_bare_poly_srid_pt_out", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_bare, 545000.0, 4649000.0, "EPSG:3909", 0, True,
        ),
        (
            "ctx_3909_srid_poly_bare_pt_in", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_srid, 537000.0, 4649000.0, None, 1, True,
        ),
        (
            "ctx_3909_srid_poly_bare_pt_out", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_srid, 545000.0, 4649000.0, None, 0, True,
        ),
        (
            "ctx_3909_srid_poly_srid_pt_in", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_srid, 537000.0, 4649000.0, "EPSG:3909", 1, True,
        ),
        (
            "ctx_3909_srid_poly_srid_pt_out", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_srid, 545000.0, 4649000.0, "EPSG:3909", 0, True,
        ),
        (
            "ctx_3909_gj_poly_bare_pt_in", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_gj, 537000.0, 4649000.0, None, 1, True,
        ),
        (
            "ctx_3909_gj_poly_bare_pt_out", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_gj, 545000.0, 4649000.0, None, 0, True,
        ),
        (
            "ctx_3909_gj_poly_srid_pt_in", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_gj, 537000.0, 4649000.0, "EPSG:3909", 1, True,
        ),
        (
            "ctx_3909_gj_poly_srid_pt_out", "CONTEXT_PROJ:EPSG:3909:1.0",
            epsg3909_poly_gj, 545000.0, 4649000.0, "EPSG:3909", 0, True,
        ),
        # 6c) Known EPSG:3909 uses EPSG metres; unrecognized SRID=999901 is planar-only (NULL metric):
        ("same_3909_no_ctx_in", None, epsg3909_poly_srid, 537000.0, 4649000.0, "EPSG:3909", 1, True),
        ("same_3909_no_ctx_out", None, epsg3909_poly_srid, 545000.0, 4649000.0, "EPSG:3909", 0, True),
        (
            "same_unk_999901_in", None,
            f"SRID=999901;{epsg3909_poly_bare}", 537000.0, 4649000.0, "EPSG:999901", 1, False,
        ),
        (
            "same_unk_999901_out", None,
            f"SRID=999901;{epsg3909_poly_bare}", 545000.0, 4649000.0, "EPSG:999901", 0, False,
        ),
        # 7) Projected default_crs does not apply to bare lon/lat points (they are EPSG:4326):
        #    London lon/lat reprojects 4326 -> 27700; Skopje vs 27700 or vs 6316 has no valid projection -> NULL!
        ("ctx_27700_bare_ll_london_in", "EPSG:27700", bng_poly_srid, -0.1276, 51.5072, None, 1, True),
        ("ctx_27700_bare_ll_skopje_null", "EPSG:27700", bng_poly_srid, 21.43, 41.99, None, None, False),
        ("ctx_6316_bare_ll_skopje_null", "CONTEXT_PROJ:EPSG:6316:1.0", mgi_poly_srid, 21.43, 42.00, None, None, False),
        # 8) Both sides with explicit CRS (same CRS & cross-CRS) -> ALL 6 agree!
        ("both_27700_in", None, bng_poly_srid, bng_e, bng_n, "EPSG:27700", 1, True),
        ("both_27700_out", None, bng_poly_srid, bng_e + 500.0, bng_n, "EPSG:27700", 0, True),
        ("cross_27700_4326_in", None, bng_poly_srid, -0.1276, 51.5072, "EPSG:4326", 1, True),
        ("cross_27700_4326_out", None, bng_poly_srid, -0.0900, 51.5200, "EPSG:4326", 0, True),
        ("both_4326_in", None, geog_poly_srid, 21.43, 42.00, "EPSG:4326", 1, True),
        ("both_4326_out", None, geog_poly_srid, 21.60, 42.20, "EPSG:4326", 0, True),
        # 9) Incompatible CRSs (EPSG:6316 vs EPSG:4326, EPSG:27700 vs Skopje EPSG:4326) -> ALL 6 NULL!
        ("incompat_6316_4326", None, mgi_poly_srid, 21.43, 42.00, "EPSG:4326", None, False),
        ("incompat_27700_skopje_4326", None, bng_poly_srid, 21.43, 41.99, "EPSG:4326", None, False),
    ]

    for case_id, def_crs, poly_wkt, px, py, pt_crs, exp_topo, exp_metric in cases:
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn, default_crs=def_crs)
            if pt_crs is None:
                pt_wkt = f"POINT ({px} {py})"
                pt_fn = conn.execute("SELECT ST_Point(?, ?)", (px, py)).fetchone()[0]
                v_pip = conn.execute("SELECT ST_PointInPolygon(?, ?, ?)", (px, py, poly_wkt)).fetchone()[0]
            else:
                srid_num = pt_crs.split(":")[1]
                pt_wkt = f"SRID={srid_num};POINT ({px} {py})"
                pt_fn = conn.execute("SELECT ST_Point(?, ?, ?)", (px, py, pt_crs)).fetchone()[0]
                v_pip = conn.execute("SELECT ST_PointInPolygon(?, ?, ?, ?)", (px, py, poly_wkt, pt_crs)).fetchone()[0]

            for form_lbl, pt_expr in (("wkt", pt_wkt), ("ST_Point", pt_fn)):
                v_con = conn.execute("SELECT ST_Contains(?, ?)", (poly_wkt, pt_expr)).fetchone()[0]
                v_wit = conn.execute("SELECT ST_Within(?, ?)", (pt_expr, poly_wkt)).fetchone()[0]
                v_int = conn.execute("SELECT ST_Intersects(?, ?)", (poly_wkt, pt_expr)).fetchone()[0]
                v_dw = conn.execute("SELECT ST_DWithin(?, ?, 1.0)", (poly_wkt, pt_expr)).fetchone()[0]
                v_dist = conn.execute("SELECT ST_Distance(?, ?)", (poly_wkt, pt_expr)).fetchone()[0]

                assert (v_pip, v_con, v_wit, v_int) == (exp_topo, exp_topo, exp_topo, exp_topo), (
                    f"{case_id}[{form_lbl}]: topological mismatch {(v_pip, v_con, v_wit, v_int)} != {exp_topo}"
                )
                if not exp_metric:
                    assert v_dw is None and v_dist is None, (
                        f"{case_id}[{form_lbl}]: expected NULL metric, got {(v_dw, v_dist)}"
                    )
                elif exp_topo == 1:
                    assert v_dw == 1 and v_dist == pytest.approx(0.0, abs=1e-6), f"{case_id}[{form_lbl}]: {(v_dw, v_dist)}"
                else:
                    assert v_dw == 0 and v_dist is not None and v_dist > 1.0, f"{case_id}[{form_lbl}]: {(v_dw, v_dist)}"

    with closing(sqlite3.connect(":memory:")) as conn_3909:
        register_spatial_functions(conn_3909, default_crs="CONTEXT_PROJ:EPSG:3909:1.0")
        d4 = conn_3909.execute("SELECT ST_Distance(537000, 4649000, 537100, 4649000)").fetchone()[0]
        d5_i = conn_3909.execute("SELECT ST_Distance(537000, 4649000, 537100, 4649000, 3909)").fetchone()[0]
        d5_s = conn_3909.execute("SELECT ST_Distance(537000, 4649000, 537100, 4649000, 'EPSG:3909')").fetchone()[0]
        assert d4 == pytest.approx(100.0)
        assert d5_i == pytest.approx(100.0)
        assert d5_s == pytest.approx(100.0)
        assert conn_3909.execute(
            "SELECT ST_Distance(ST_Point(537000, 4649000), ST_Point(538000, 4649000))"
        ).fetchone()[0] == pytest.approx(1000.0)
        assert conn_3909.execute(
            "SELECT ST_Contains(?, ST_GeomFromText('POINT (537000 4649000)', 3909))", (epsg3909_poly_bare,)
        ).fetchone()[0] == 1
        assert conn_3909.execute(
            "SELECT ST_PointInPolygon(537000, 4649000, ?, 3909)", (epsg3909_poly_gj,)
        ).fetchone()[0] == 1

    # Custom `bare_proj_min_coord` setting adjusts the bare mismatch cutoff cleanly:
    with closing(sqlite3.connect(":memory:")) as conn_c:
        register_spatial_functions(conn_c, bare_proj_min_coord=500.0)
        far_local = "POLYGON ((600 600, 700 600, 700 700, 600 700, 600 600))"
        assert conn_c.execute("SELECT ST_Contains(?, 'POINT (10 10)')", (far_local,)).fetchone()[0] is None
        assert conn_c.execute("SELECT ST_Contains(?, ST_Point(10, 10))", (far_local,)).fetchone()[0] is None
        assert conn_c.execute("SELECT ST_PointInPolygon(10, 10, ?)", (far_local,)).fetchone()[0] is None


def test_c41_geojson_zones_and_csv_stops_pip_equals_contains_st_point(tmp_path: Path) -> None:
    from genai_skopje.sql.spatial import SPATIAL_SCHEMA_NOTE

    assert "EPSG:4326" in SPATIAL_SCHEMA_NOTE
    assert "projected" in SPATIAL_SCHEMA_NOTE and "non-WGS84" in SPATIAL_SCHEMA_NOTE and "pt_crs" in SPATIAL_SCHEMA_NOTE

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gj_doc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"zone_id": "Z1"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[21.40, 41.98], [21.46, 41.98], [21.46, 42.02], [21.40, 42.02], [21.40, 41.98]]],
                },
            }
        ],
    }
    stops_csv = b"stop_id,stop_lon,stop_lat\n1,21.43,41.99\n2,21.55,42.05\n"
    s_zones = _make_source(data_dir, "zones.geojson", json.dumps(gj_doc).encode("utf-8"), "S_ZONES_C41")
    s_stops = _make_source(data_dir, "stops.csv", stops_csv, "S_STOPS_C41")

    with SqlStore(data_dir, readers, tools, None, spatial_geom=True) as store:
        m_zones = store.materialize(s_zones)
        m_stops = store.materialize(s_stops)
        with SqlSession([("S1", m_zones), ("S2", m_stops)], spatial_functions=True) as sess:
            res_pip = sess.execute(
                "SELECT s.stop_id, ST_PointInPolygon(s.stop_lon, s.stop_lat, z.geom) "
                "FROM stops s, zones z ORDER BY s.stop_id"
            )
            res_con = sess.execute(
                "SELECT s.stop_id, ST_Contains(z.geom, ST_Point(s.stop_lon, s.stop_lat)) "
                "FROM stops s, zones z ORDER BY s.stop_id"
            )
            assert res_pip.ok and res_con.ok
            assert res_pip.rows == ((1, 1), (2, 0))
            assert res_con.rows == ((1, 1), (2, 0))


def test_c34_session_scoped_spatial_cache_vertex_cap_and_memory_release(tmp_path: Path) -> None:
    import gc
    import tracemalloc
    import genai_skopje.sql.spatial as sp_mod
    from genai_skopje.sql.spatial import SpatialCache

    # 1) Zero module-level geometry LRU caches exist in `sql/spatial.py`!
    for fn_name in ("_parse_geom_text", "_project_geom", "_geom_index", "_geom_op_count", "_geom_in_gb"):
        fn = getattr(sp_mod, fn_name)
        assert not hasattr(fn, "cache_info"), f"{fn_name} must not retain a module-level lru_cache"

    # Unit checks on SpatialCache: overwrite existing key, oversized single entry (> max_vertices), and max_vertices=0.
    unit_sc = SpatialCache(max_vertices=10)
    unit_sc.put(("k1",), "v1", 6)
    unit_sc.put(("k1",), "v1_updated", 4)
    assert unit_sc.total_vertices == 4
    assert unit_sc.get(("k1",)) == (True, "v1_updated")
    unit_sc.put(("too_big",), "v_big", 25)
    assert unit_sc.get(("too_big",)) == (False, None)
    assert unit_sc.total_vertices == 4

    # 2) Build a source with 300 distinct 1000-vertex polygons in SRID=4326 (~300,300 vertices total).
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    poly_lines = ["poly_id,wkt"]
    for idx in range(300):
        cx = 21.30 + (idx % 20) * 0.01
        cy = 41.90 + (idx // 20) * 0.01
        wkt = _circle_wkt(cx, cy, 0.002 + (idx % 5) * 0.0001, 1000, srid=4326)
        poly_lines.append(f'{idx},"{wkt}"')
    s_big = _make_source(data_dir, "big_polys.csv", ("\n".join(poly_lines) + "\n").encode("utf-8"), "S_BIGP")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_big = store.materialize(s_big)

        # Warm up imports/allocator before tracemalloc baseline.
        with SqlSession([("S1", m_big)], spatial_cache_max_vertices=5_000) as warm_sess:
            warm_sess.execute("SELECT ST_Area(wkt) FROM big_polys LIMIT 1")
        gc.collect()

        tracemalloc.start()
        try:
            snap_before, _ = tracemalloc.get_traced_memory()
            with SqlSession([("S1", m_big)], spatial_cache_max_vertices=40_000) as sess:
                res = sess.execute(
                    "SELECT COUNT(*), SUM(ST_Area(wkt)), "
                    "SUM(ST_Contains(wkt, ST_Point(21.35, 41.95, 4326))) FROM big_polys"
                )
                assert res.ok and res.rows[0][0] == 300 and res.rows[0][1] > 0.0
                assert sess._spatial_cache is not None
                assert 0 < sess._spatial_cache.total_vertices <= 40_000

            # Even with `sess` still in local scope, exiting `with SqlSession(...)` frees `_spatial_cache`!
            assert sess._spatial_cache is None
            gc.collect()
            snap_after, _ = tracemalloc.get_traced_memory()
            assert snap_after - snap_before < 256 * 1024, (
                f"Expected session spatial cache memory to be released, retained {snap_after - snap_before} B"
            )
        finally:
            tracemalloc.stop()

        # With `spatial_cache_max_vertices = 0`, zero vertices are retained while queries still return exact results!
        with SqlSession([("S1", m_big)], spatial_cache_max_vertices=0) as sess_zero:
            res_z = sess_zero.execute("SELECT COUNT(*), SUM(ST_Area(wkt)) FROM big_polys WHERE poly_id < 5")
            assert res_z.ok and res_z.rows[0][0] == 5 and res_z.rows[0][1] > 0.0
            assert sess_zero._spatial_cache is not None
            assert sess_zero._spatial_cache.total_vertices == 0


def test_c42_truncated_geometries_not_cached_and_session_exit_clears_cache(tmp_path: Path) -> None:
    import gc
    import tracemalloc
    from genai_skopje.sql.spatial import SpatialCache

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1) 3,000 distinct ~68 KB geometries truncated by SqlStore above `max_value_bytes = 65536` (`… [truncated ...]`):
    body_pad = "10 20, " * 9800  # ~68,600 B > 65,536 B
    tconn = sqlite3.connect(":memory:")
    tconn.execute("CREATE TABLE trunc_polys (poly_id INTEGER, wkt TEXT)")
    tconn.executemany(
        "INSERT INTO trunc_polys VALUES (?, ?)",
        [(i, f"SRID=4326;POLYGON (({i} bad, {body_pad}{i} 0))") for i in range(3000)],
    )
    tconn.commit()
    s_trunc = _make_source(data_dir, "trunc_polys.sqlite", tconn.serialize(), "S_TRUNC")
    tconn.close()

    valid_lines = [
        "poly_id,wkt",
        *(f'{i},"{_circle_wkt(21.40 + i * 0.01, 41.99, 0.002, 40, srid=4326)}"' for i in range(5)),
    ]
    s_valid = _make_source(data_dir, "valid_polys.csv", ("\n".join(valid_lines) + "\n").encode("utf-8"), "S_VALID")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_trunc = store.materialize(s_trunc)
        m_valid = store.materialize(s_valid)

        # Warm up session machinery before measuring open-session memory retention.
        with SqlSession([("S1", m_valid)]) as warm:
            warm.execute("SELECT ST_Area(wkt) FROM valid_polys LIMIT 1")
        gc.collect()

        tracemalloc.start()
        try:
            snap_before, _ = tracemalloc.get_traced_memory()
            with SqlSession([("S1", m_trunc)]) as sess:
                sample_tail = sess.execute("SELECT substr(wkt, -32) FROM trunc_polys LIMIT 1").rows[0][0]
                assert "truncated" in str(sample_tail)
                res = sess.execute("SELECT COUNT(*), COUNT(ST_Area(wkt)) FROM trunc_polys")
                assert res.ok and res.rows == ((3000, 0),)
                assert isinstance(sess._spatial_cache, SpatialCache)
                gc.collect()
                snap_open, _ = tracemalloc.get_traced_memory()
                retained_open = snap_open - snap_before
                assert sess._spatial_cache.total_vertices == 0 and len(sess._spatial_cache._entries) == 0, (
                    f"Failed parses (None) must never be cached: vertices={sess._spatial_cache.total_vertices}, "
                    f"entries={len(sess._spatial_cache._entries)}, retained={retained_open / (1024 * 1024):.1f} MiB"
                )
                assert retained_open < 2 * 1024 * 1024, (
                    f"Open session retained {retained_open / (1024 * 1024):.1f} MiB over 3000 truncated geometries"
                )
        finally:
            tracemalloc.stop()

        # 2) Direct proof of `sp_cache.clear()` in `SqlSession.__exit__` even when an external reference holds `SpatialCache`:
        with SqlSession([("S1", m_valid)]) as sess_v:
            res_v = sess_v.execute("SELECT SUM(ST_Area(wkt)) FROM valid_polys")
            assert res_v.ok and res_v.rows[0][0] > 0.0
            held_cache = sess_v._spatial_cache
            assert isinstance(held_cache, SpatialCache)
            assert held_cache.total_vertices > 0 and len(held_cache._entries) > 0
        assert sess_v._spatial_cache is None
        assert held_cache.total_vertices == 0 and len(held_cache._entries) == 0

        with SqlSession([("S1", m_valid)], spatial_functions=False) as sess_off:
            assert sess_off._spatial_cache is None
        assert sess_off._spatial_cache is None


def test_c45_unknown_explicit_crs_preserved_in_constructors_null_only_on_impossible_ops() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    geog_poly_srid = "SRID=4326;POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))"
    local_poly_bare = "POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))"
    donut = (
        "SRID=27700;POLYGON ("
        "(500000 200000, 500100 200000, 500100 200100, 500000 200100, 500000 200000), "
        "(500020 200020, 500080 200020, 500080 200080, 500020 200080, 500020 200020))"
    )
    wkt_foot_27700 = (
        'PROJCS["OSGB36 / BNG",GEOGCS["OSGB36"],PROJECTION["Transverse_Mercator"],'
        'UNIT["Foot",0.3048],AUTHORITY["EPSG","27700"]]'
    )
    poly_m = "SRID=27700;POLYGON ((304700 152300, 304900 152300, 304900 152500, 304700 152500, 304700 152300))"

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        # 1) Unlisted/unknown CRS codes are preserved losslessly in constructors and accessors (pregled-C4 Finding 3!):
        assert conn.execute("SELECT ST_GeomFromText('SRID=3909;POINT(537000 4649000)')").fetchone()[0] == (
            "SRID=3909;POINT (537000 4649000)"
        )
        assert conn.execute(
            'SELECT ST_GeomFromGeoJSON(\'{"type":"Point","crs":{"type":"name","properties":{"name":"EPSG:3909"}},'
            '"coordinates":[537000,4649000]}\')'
        ).fetchone()[0] == "SRID=3909;POINT (537000 4649000)"
        assert conn.execute("SELECT ST_SetSRID('POINT (537000 4649000)', 3909)").fetchone()[0] == (
            "SRID=3909;POINT (537000 4649000)"
        )
        assert conn.execute("SELECT ST_X(ST_GeomFromText('POINT(1000 2000)', 2263))").fetchone()[0] == pytest.approx(1000.0)
        assert conn.execute("SELECT ST_Y(ST_GeomFromText('POINT(1000 2000)', 2263))").fetchone()[0] == pytest.approx(2000.0)
        assert conn.execute("SELECT ST_Point(537000, 4649000, 3909)").fetchone()[0] == (
            "SRID=3909;POINT (537000 4649000)"
        )
        assert conn.execute("SELECT ST_Point(500010, 200010, 'EPSG:4326')").fetchone()[0] == (
            "SRID=4326;POINT (500010 200010)"
        )
        assert conn.execute("SELECT ST_PointInPolygon(500010, 200010, ?, 'EPSG:4326')", (donut,)).fetchone()[0] is None

        # Unknown string CRS (even with `;` or `%` characters!) round-trips through constructors/accessors,
        # while metric/topological operations requiring an impossible projection return NULL!
        for unk_crs in ("unknown_crs", "EPSG:999999", "custom;crs%1"):
            pt_u = conn.execute("SELECT ST_Point(21.43, 41.99, ?)", (unk_crs,)).fetchone()[0]
            assert pt_u is not None
            assert conn.execute("SELECT ST_X(?), ST_Y(?)", (pt_u, pt_u)).fetchone() == pytest.approx((21.43, 41.99))
            assert conn.execute("SELECT ST_SetSRID('POINT (21.43 41.99)', ?)", (unk_crs,)).fetchone()[0] == pt_u
            assert conn.execute("SELECT ST_GeomFromText('POINT (21.43 41.99)', ?)", (unk_crs,)).fetchone()[0] == pt_u
            assert conn.execute("SELECT ST_PointInPolygon(21.43, 41.99, ?, ?)", (geog_poly_srid, unk_crs)).fetchone()[0] is None
            assert conn.execute("SELECT ST_Contains(?, ?)", (geog_poly_srid, pt_u)).fetchone()[0] is None
            assert conn.execute("SELECT ST_PointInPolygon(50, 50, ?, ?)", (local_poly_bare, unk_crs)).fetchone()[0] is None
            assert conn.execute(
                "SELECT ST_Distance(ST_Point(21.43, 41.99, ?), ST_Point(21.44, 41.99, ?))", (unk_crs, unk_crs)
            ).fetchone()[0] is None

        # Malformed `CRS=...;` prefixes (empty/undefined CRS or double `CRS=...;SRID=...;`) return NULL cleanly:
        assert conn.execute("SELECT ST_GeometryType('CRS=undefined;POINT (1 2)')").fetchone()[0] is None
        assert conn.execute("SELECT ST_GeometryType('CRS=undefined;POLYGON ((0 0, 1 0, 1 1, 0 0))')").fetchone()[0] is None
        assert conn.execute("SELECT ST_GeometryType('CRS=EPSG:27700;SRID=4326;POLYGON ((0 0, 1 0, 1 1, 0 0))')").fetchone()[0] is None

        # 2) Explicit foot WKT (`EPSG:27700` with `UNIT["Foot",0.3048]`) has a distinct canonical identity from
        #    metric `EPSG:27700`, scaling to metres consistently across BOTH topology and metric operations:
        assert conn.execute(
            "SELECT ST_Contains(?, ST_Point(304800, 152400, ?))", (poly_m, wkt_foot_27700)
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT ST_Contains(?, ST_Point(1000000, 500000, ?))", (poly_m, wkt_foot_27700)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Distance(?, ST_Point(1000000, 500000, ?))", (poly_m, wkt_foot_27700)
        ).fetchone()[0] == pytest.approx(0.0, abs=1e-6)
        assert conn.execute(
            "SELECT ST_Distance(?, ST_Point(304800, 152400, ?))", (poly_m, wkt_foot_27700)
        ).fetchone()[0] > 200_000.0
        lon_bng, lat_bng = -0.1276, 51.5072
        e_bng, n_bng = wgs84_to_bng(lon_bng, lat_bng)
        geog_gb_poly = (
            f"SRID=4326;POLYGON (({lon_bng - 0.01:.5f} {lat_bng - 0.01:.5f}, "
            f"{lon_bng + 0.01:.5f} {lat_bng - 0.01:.5f}, {lon_bng + 0.01:.5f} {lat_bng + 0.01:.5f}, "
            f"{lon_bng - 0.01:.5f} {lat_bng + 0.01:.5f}, {lon_bng - 0.01:.5f} {lat_bng - 0.01:.5f}))"
        )
        assert conn.execute(
            "SELECT ST_PointInPolygon(?, ?, ?, ?)", (e_bng / 0.3048, n_bng / 0.3048, geog_gb_poly, wkt_foot_27700)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_PointInPolygon(?, ?, ?, 'CONTEXT_PROJ:EPSG:27700:0.3048')",
            (e_bng / 0.3048, n_bng / 0.3048, geog_gb_poly),
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Distance(10000, 10000, 10000, 10010, ?)", (wkt_foot_27700,)
        ).fetchone()[0] == pytest.approx(3.048)

    with closing(sqlite3.connect(":memory:")) as conn_bng:
        register_spatial_functions(conn_bng, default_crs="EPSG:27700")
        assert conn_bng.execute(
            "SELECT ST_Contains(?, ST_Point(1000000, 500000, ?))", (poly_m, wkt_foot_27700)
        ).fetchone()[0] == 1
        assert conn_bng.execute(
            "SELECT ST_Contains(?, ST_Point(304800, 152400, ?))", (poly_m, wkt_foot_27700)
        ).fetchone()[0] == 0
        assert conn_bng.execute(
            "SELECT ST_PointInPolygon(500010, 200010, ?, 'unknown_crs')", (donut,)
        ).fetchone()[0] is None
        assert conn_bng.execute("SELECT ST_Point(500010, 200010, NULL)").fetchone()[0] is None
        assert conn_bng.execute("SELECT ST_SetSRID('POINT (500010 200010)', NULL)").fetchone()[0] is None
        assert conn_bng.execute("SELECT ST_Area(?, NULL)", (donut,)).fetchone()[0] is None

    # 3) Context default_crs in feet (`wkt_foot_27700`): both `SRID=27700` and bare geometries share the foot profile!
    poly_ft_27700 = (
        "SRID=27700;POLYGON ((999000 499000, 1001000 499000, "
        "1001000 501000, 999000 501000, 999000 499000))"
    )
    with closing(sqlite3.connect(":memory:")) as conn_ft:
        register_spatial_functions(conn_ft, default_crs=wkt_foot_27700)
        assert conn_ft.execute("SELECT ST_Contains(?, 'POINT (1000000 500000)')", (poly_ft_27700,)).fetchone()[0] == 1
        assert conn_ft.execute("SELECT ST_Contains(?, ST_Point(1000000, 500000))", (poly_ft_27700,)).fetchone()[0] == 1
        assert conn_ft.execute("SELECT ST_Within(ST_Point(1000000, 500000), ?)", (poly_ft_27700,)).fetchone()[0] == 1
        assert conn_ft.execute(
            "SELECT ST_Intersects(?, ST_Point(1000000, 500000))", (poly_ft_27700,)
        ).fetchone()[0] == 1
        assert conn_ft.execute("SELECT ST_PointInPolygon(1000000, 500000, ?)", (poly_ft_27700,)).fetchone()[0] == 1
        assert conn_ft.execute("SELECT ST_Area(?)", (poly_ft_27700,)).fetchone()[0] == pytest.approx(
            4_000_000.0 * 0.3048 * 0.3048
        )

        assert conn_ft.execute("SELECT ST_Distance('POINT (10000 10000)', 'POINT (10000 10010)')").fetchone()[0] == pytest.approx(3.048)
        assert conn_ft.execute("SELECT ST_Distance(ST_Point(10000, 10000), ST_Point(10000, 10010))").fetchone()[0] == pytest.approx(3.048)
        assert conn_ft.execute("SELECT ST_Distance(10000, 10000, 10000, 10010)").fetchone()[0] == pytest.approx(3.048)


def test_c46_single_rule_for_srid_less_crs_across_all_functions() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    poly_bare = "POLYGON ((500000 200000, 500100 200000, 500100 200100, 500000 200100, 500000 200000))"
    proj_m = "+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 +x_0=400000 +y_0=-100000 +units=m"
    wkt_no_auth_m = (
        'PROJCS["Local TM",GEOGCS["WGS 84",DATUM["WGS_1984"]],PROJECTION["Transverse_Mercator"],UNIT["metre",1]]'
    )
    wkt_no_auth_ft = (
        'PROJCS["Local TM Feet",GEOGCS["WGS 84",DATUM["WGS_1984"]],PROJECTION["Transverse_Mercator"],UNIT["Foot",0.3048]]'
    )

    # 1) Valid SRID-less metric `default_crs`: ST_Point, ST_GeomFromText, ST_GeomFromGeoJSON preserve `CRS=...;` and round-trip!
    for def_crs in (proj_m, wkt_no_auth_m):
        with closing(sqlite3.connect(":memory:")) as conn_m:
            register_spatial_functions(conn_m, default_crs=def_crs)
            assert conn_m.execute("SELECT ST_Contains(?, 'POINT (500010 200010)')", (poly_bare,)).fetchone()[0] == 1
            assert conn_m.execute("SELECT ST_Contains(?, ST_Point(500010, 200010))", (poly_bare,)).fetchone()[0] == 1
            assert conn_m.execute("SELECT ST_PointInPolygon(500010, 200010, ?)", (poly_bare,)).fetchone()[0] == 1
            assert conn_m.execute(
                "SELECT ST_Distance('POINT (500000 200000)', 'POINT (500000 200010)')"
            ).fetchone()[0] == pytest.approx(10.0)
            assert conn_m.execute(
                "SELECT ST_Distance(ST_Point(500000, 200000), ST_Point(500000, 200010))"
            ).fetchone()[0] == pytest.approx(10.0)
            assert conn_m.execute(
                "SELECT ST_Distance(500000, 200000, 500000, 200010)"
            ).fetchone()[0] == pytest.approx(10.0)
            g_txt = conn_m.execute("SELECT ST_GeomFromText('POINT (500010 200010)')").fetchone()[0]
            g_gj = conn_m.execute(
                "SELECT ST_GeomFromGeoJSON('{\"type\":\"Point\",\"coordinates\":[500010,200010]}')"
            ).fetchone()[0]
            assert g_txt is not None and g_txt == g_gj
            assert conn_m.execute("SELECT ST_Contains(?, ?)", (poly_bare, g_txt)).fetchone()[0] == 1

    # 2) Valid SRID-less scaled `default_crs` in feet (`PROJCS[..., UNIT["Foot",0.3048]]` without EPSG authority):
    with closing(sqlite3.connect(":memory:")) as conn_ft:
        register_spatial_functions(conn_ft, default_crs=wkt_no_auth_ft)
        assert conn_ft.execute("SELECT ST_Contains(?, 'POINT (500010 200010)')", (poly_bare,)).fetchone()[0] == 1
        assert conn_ft.execute("SELECT ST_Contains(?, ST_Point(500010, 200010))", (poly_bare,)).fetchone()[0] == 1
        assert conn_ft.execute("SELECT ST_PointInPolygon(500010, 200010, ?)", (poly_bare,)).fetchone()[0] == 1
        assert conn_ft.execute(
            "SELECT ST_Distance('POINT (500000 200000)', 'POINT (500000 200010)')"
        ).fetchone()[0] == pytest.approx(3.048)
        assert conn_ft.execute(
            "SELECT ST_Distance(ST_Point(500000, 200000), ST_Point(500000, 200010))"
        ).fetchone()[0] == pytest.approx(3.048)
        assert conn_ft.execute(
            "SELECT ST_Distance(500000, 200000, 500000, 200010)"
        ).fetchone()[0] == pytest.approx(3.048)

    # 3) Single consistent rule across ALL functions when SRID-less CRS is passed explicitly (`pregled-C4` Finding 4):
    with closing(sqlite3.connect(":memory:")) as conn_all:
        register_spatial_functions(conn_all)
        for crs_s, exp_d in (("+proj=tmerc +units=m", 10.0), (wkt_no_auth_m, 10.0), (wkt_no_auth_ft, 3.048)):
            p0 = conn_all.execute("SELECT ST_Point(0, 0, ?)", (crs_s,)).fetchone()[0]
            p10 = conn_all.execute("SELECT ST_Point(0, 10, ?)", (crs_s,)).fetchone()[0]
            assert p0 is not None and p10 is not None
            assert conn_all.execute("SELECT ST_Distance(?, ?)", (p0, p10)).fetchone()[0] == pytest.approx(exp_d)
            assert conn_all.execute("SELECT ST_Distance(0, 0, 0, 10, ?)", (crs_s,)).fetchone()[0] == pytest.approx(exp_d)
            box_tagged = conn_all.execute(
                "SELECT ST_SetSRID('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))', ?)", (crs_s,)
            ).fetchone()[0]
            assert box_tagged is not None
            assert conn_all.execute("SELECT ST_PointInPolygon(5, 5, ?, ?)", (box_tagged, crs_s)).fetchone()[0] == 1
            assert conn_all.execute("SELECT ST_Contains(?, ST_Point(5, 5, ?))", (box_tagged, crs_s)).fetchone()[0] == 1

        # Syntactically invalid/empty/undefined CRS is rejected (`None`) identically by ALL functions:
        from genai_skopje.sql.spatial import _build_point
        assert _build_point(0, 10, crs_override=True) is None
        assert _build_point(0, 10, crs_override=False) is None
        for inv_crs in (None, "", "   ", "undefined", -1, 1.5, float("nan")):
            assert conn_all.execute("SELECT ST_Point(0, 10, ?)", (inv_crs,)).fetchone()[0] is None
            assert conn_all.execute(
                "SELECT ST_PointInPolygon(5, 5, 'POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))', ?)", (inv_crs,)
            ).fetchone()[0] is None
            assert conn_all.execute("SELECT ST_SetSRID('POINT (0 10)', ?)", (inv_crs,)).fetchone()[0] is None
            assert conn_all.execute("SELECT ST_GeomFromText('POINT (0 10)', ?)", (inv_crs,)).fetchone()[0] is None
            assert conn_all.execute("SELECT ST_Distance(0, 0, 0, 10, ?)", (inv_crs,)).fetchone()[0] is None


def test_c52_bare_lonlat_points_with_projected_context_crs_default_to_wgs84(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import extract_context_crs
    from genai_skopje.sql.spatial import register_spatial_functions

    ctx = extract_context_crs("The layer uses EPSG:6316 (metres).")
    assert ctx == ("CONTEXT_PROJ:EPSG:6316:1.0", "EPSG:6316")
    mgi_poly = "SRID=6316;POLYGON ((7535000 4650000, 7536000 4650000, 7536000 4651000, 7535000 4651000, 7535000 4650000))"

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs=ctx[0])
        d_4arg = conn.execute("SELECT ST_Distance(21.43, 42.0, 21.50, 42.0)").fetchone()[0]
        d_stpt = conn.execute("SELECT ST_Distance(ST_Point(21.43, 42.0), ST_Point(21.50, 42.0))").fetchone()[0]
        assert d_4arg == pytest.approx(5797.3, rel=1e-2)
        assert d_stpt == pytest.approx(d_4arg, rel=1e-9)
        assert conn.execute("SELECT ST_DWithin(ST_Point(21.43, 42.0), ST_Point(21.50, 42.0), 20000)").fetchone()[0] == 1
        assert conn.execute("SELECT ST_DWithin(ST_Point(21.43, 42.0), ST_Point(21.50, 42.0), 1000)").fetchone()[0] == 0
        assert conn.execute("SELECT ST_PointInPolygon(21.43, 42.0, ?)", (mgi_poly,)).fetchone()[0] is None

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s_stops = _make_source(
        data_dir, "stops.csv", b"stop_id,stop_lon,stop_lat\n1,21.43,42.0\n2,21.50,42.0\n", "S_STOPS_C52",
    )
    with SqlStore(data_dir, readers, tools, None) as store:
        m_stops = store.materialize(s_stops)
        with SqlSession([("S1", m_stops)], spatial_functions=True, default_crs=ctx[0]) as sess:
            res = sess.execute(
                "SELECT ST_Distance(a.stop_lon, a.stop_lat, b.stop_lon, b.stop_lat), "
                "ST_DWithin(ST_Point(a.stop_lon, a.stop_lat), ST_Point(b.stop_lon, b.stop_lat), 20000) "
                "FROM stops a, stops b WHERE a.stop_id = 1 AND b.stop_id = 2"
            )
            assert res.ok and len(res.rows) == 1
            assert res.rows[0][0] == pytest.approx(5797.3, rel=1e-2)
            assert res.rows[0][1] == 1


def test_c61_single_crs_resolver_e2e_3909_same_unknown_crs_and_srid0(tmp_path: Path) -> None:
    import genai_skopje.sql.spatial as sp_mod
    from genai_skopje.sql.spatial import ResolvedCrs, _resolve_crs, register_spatial_functions

    assert not hasattr(sp_mod, "_crs_profile")
    assert _resolve_crs(None, None) == ResolvedCrs("none", "", 1.0, False)
    assert _resolve_crs("   ", None) == ResolvedCrs("none", "", 1.0, False)
    assert _resolve_crs("undefined", None) == ResolvedCrs("invalid", "", 1.0, False)
    assert _resolve_crs("EPSG:3909", (537000.0, 4649000.0, 537000.0, 4649000.0)) == ResolvedCrs(
        "projected", "EPSG:3909", 1.0, False,
    )
    assert _resolve_crs("EPSG:999901", (537000.0, 4649000.0, 537000.0, 4649000.0)) == ResolvedCrs(
        "unknown", "EPSG:999901|unknown", 1.0, False,
    )
    assert _resolve_crs(
        "EPSG:3909", (537000.0, 4649000.0, 537000.0, 4649000.0), default_crs="CONTEXT_PROJ:EPSG:3909:1.0",
    ) == ResolvedCrs("projected", "EPSG:3909", 1.0, True)
    custom_geog_ctx = 'EPSG:4999 GEOGCS["Custom",DATUM["D"],PRIMEM["G",0],UNIT["degree",0.0174532925199433]]'
    assert _resolve_crs("EPSG:4999", (21.43, 42.0, 21.43, 42.0)) == ResolvedCrs(
        "geographic", "EPSG:4999|deg", 1.0, False, True,
    )
    assert _resolve_crs("EPSG:4999", (21.43, 42.0, 21.43, 42.0), default_crs=custom_geog_ctx) == ResolvedCrs(
        "geographic", "EPSG:4999|deg", 1.0, True, True,
    )
    assert _resolve_crs(
        "EPSG:4999", (500010.0, 200010.0, 500010.0, 200010.0), default_crs=custom_geog_ctx,
    ) == ResolvedCrs("invalid", "", 1.0, False)

    # 1) End-to-end SqlStore + SqlSession: GeoJSON zones with `crs: EPSG:3909` + CSV stops in metres + context 3909!
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gj_3909 = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:3909"}},
        "features": [
            {
                "type": "Feature",
                "properties": {"zone_id": "Z3909"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [536000, 4648000], [538000, 4648000], [538000, 4650000],
                        [536000, 4650000], [536000, 4648000],
                    ]],
                },
            }
        ],
    }
    stops_3909 = b"stop_id,east_m,north_m\n1,537000,4649000\n2,539000,4649000\n"
    s_zones = _make_source(data_dir, "zones.geojson", json.dumps(gj_3909).encode("utf-8"), "S_Z3909")
    s_stops = _make_source(data_dir, "stops.csv", stops_3909, "S_S3909")

    with SqlStore(data_dir, readers, tools, None, spatial_geom=True) as store:
        m_zones = store.materialize(s_zones)
        m_stops = store.materialize(s_stops)
        with SqlSession(
            [("S1", m_zones), ("S2", m_stops)],
            spatial_functions=True,
            default_crs="CONTEXT_PROJ:EPSG:3909:1.0",
        ) as sess:
            res = sess.execute(
                "SELECT s.stop_id, "
                "ST_PointInPolygon(s.east_m, s.north_m, z.geom), "
                "ST_PointInPolygon(s.east_m, s.north_m, z.geom, 3909), "
                "ST_Contains(z.geom, ST_Point(s.east_m, s.north_m)), "
                "ST_Contains(z.geom, ST_Point(s.east_m, s.north_m, 3909)), "
                "ST_Distance(z.geom, ST_Point(s.east_m, s.north_m)), "
                "ST_Distance(z.geom, ST_Point(s.east_m, s.north_m), 3909), "
                "ST_DWithin(z.geom, ST_Point(s.east_m, s.north_m), 1500.0), "
                "ST_DWithin(z.geom, ST_Point(s.east_m, s.north_m), 500.0, 3909), "
                "ST_Area(z.geom) "
                "FROM stops s, zones z ORDER BY s.stop_id"
            )
            assert res.ok, res.error_message
            assert res.rows == (
                (1, 1, 1, 1, 1, 0.0, 0.0, 1, 1, 4_000_000.0),
                (2, 0, 0, 0, 0, 1000.0, 1000.0, 1, 0, 4_000_000.0),
            )
            res_lit = sess.execute(
                "SELECT ST_Contains(z.geom, 'SRID=3909;POINT (537000 4649000)'), "
                "ST_Distance(a.east_m, a.north_m, b.east_m, b.north_m), "
                "ST_Distance(a.east_m, a.north_m, b.east_m, b.north_m, 3909) "
                "FROM zones z, stops a, stops b WHERE a.stop_id = 1 AND b.stop_id = 2"
            )
            assert res_lit.ok and res_lit.rows == ((1, 2000.0, 2000.0),)

    # 2) EPSG:3909 resolves to metres without context; same unrecognized CRS (`SRID=999901`, `unknown_crs`)
    #    returns planar 1/0 in topology and NULL in metric!
    poly_3909 = (
        "SRID=3909;POLYGON ((536000 4648000, 538000 4648000, "
        "538000 4650000, 536000 4650000, 536000 4648000))"
    )
    pt_3909_in = "SRID=3909;POINT (537000 4649000)"
    pt_3909_out = "SRID=3909;POINT (545000 4649000)"
    poly_999901 = poly_3909.replace("SRID=3909;", "SRID=999901;")
    pt_999901_in = "SRID=999901;POINT (537000 4649000)"
    pt_999901_out = "SRID=999901;POINT (545000 4649000)"
    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs=None)
        assert conn.execute("SELECT ST_Contains(?, ?)", (poly_3909, pt_3909_in)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Contains(?, ?)", (poly_3909, pt_3909_out)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Within(?, ?)", (pt_3909_in, poly_3909)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Intersects(?, ?)", (poly_3909, pt_3909_in)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_PointInPolygon(537000, 4649000, ?, 3909)", (poly_3909,)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_PointInPolygon(545000, 4649000, ?, 3909)", (poly_3909,)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Distance(?, ?)", (poly_3909, pt_3909_out)).fetchone()[0] == pytest.approx(7000.0)
        assert conn.execute("SELECT ST_DWithin(?, ?, 10.0)", (poly_3909, pt_3909_in)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Area(?)", (poly_3909,)).fetchone()[0] == pytest.approx(4_000_000.0)

        assert conn.execute("SELECT ST_Contains(?, ?)", (poly_999901, pt_999901_in)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Contains(?, ?)", (poly_999901, pt_999901_out)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Distance(?, ?)", (poly_999901, pt_999901_out)).fetchone()[0] is None
        assert conn.execute("SELECT ST_DWithin(?, ?, 10.0)", (poly_999901, pt_999901_in)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Area(?)", (poly_999901,)).fetchone()[0] is None

        for unk in ("unknown_crs", "custom;crs%1"):
            box_u = conn.execute(
                "SELECT ST_SetSRID('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))', ?)", (unk,)
            ).fetchone()[0]
            assert conn.execute("SELECT ST_Contains(?, ST_Point(5, 5, ?))", (box_u, unk)).fetchone()[0] == 1
            assert conn.execute("SELECT ST_Contains(?, ST_Point(25, 5, ?))", (box_u, unk)).fetchone()[0] == 0
            assert conn.execute("SELECT ST_PointInPolygon(5, 5, ?, ?)", (box_u, unk)).fetchone()[0] == 1
            assert conn.execute("SELECT ST_Distance(?, ST_Point(25, 5, ?))", (box_u, unk)).fetchone()[0] is None

        assert conn.execute(
            "SELECT ST_Contains(?, 'SRID=2263;POINT (537000 4649000)')", (poly_3909,)
        ).fetchone()[0] is None
        assert conn.execute("SELECT ST_PointInPolygon(537000, 4649000, ?, 2263)", (poly_3909,)).fetchone()[0] is None

        big_box_wkt = "POLYGON ((500000 200000, 500100 200000, 500100 200100, 500000 200100, 500000 200000))"
        bad_4326_poly = f"SRID=4326;{big_box_wkt}"
        bad_4326_pt = "SRID=4326;POINT (500010 200010)"
        assert conn.execute("SELECT ST_Contains(?, ?)", (bad_4326_poly, bad_4326_pt)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Intersects(?, ?)", (bad_4326_poly, bad_4326_pt)).fetchone()[0] is None
        assert conn.execute("SELECT ST_PointInPolygon(500010, 200010, ?, 4326)", (bad_4326_poly,)).fetchone()[0] is None
        wkt_geog = 'GEOGCS["WGS 84",DATUM["WGS_1984"],UNIT["degree",0.0174532925199433]]'
        bad_g_poly = conn.execute("SELECT ST_SetSRID(?, ?)", (big_box_wkt, wkt_geog)).fetchone()[0]
        assert conn.execute(
            "SELECT ST_PointInPolygon(500010, 200010, ?, ?)", (bad_g_poly, wkt_geog)
        ).fetchone()[0] is None

        # 3) `SRID=0;...` in WKT means "no SRID" (bare geometry, PostGIS convention):
        geog_poly_4326 = "SRID=4326;POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))"
        srid0_poly_ll = "SRID=0;POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))"
        assert conn.execute("SELECT ST_GeomFromText('SRID=0;POINT (537000 4649000)')").fetchone()[0] == (
            "POINT (537000 4649000)"
        )
        assert conn.execute("SELECT ST_Contains(?, 'SRID=0;POINT (21.43 42.00)')", (geog_poly_4326,)).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Distance(?, 'SRID=0;POINT (21.43 42.00)')", (geog_poly_4326,)
        ).fetchone()[0] == 0.0
        assert conn.execute("SELECT ST_Contains(?, 'SRID=0;POINT (21.43 42.00)')", (srid0_poly_ll,)).fetchone()[0] == 1

    with closing(sqlite3.connect(":memory:")) as conn_ctx0:
        register_spatial_functions(conn_ctx0, default_crs="CONTEXT_PROJ:EPSG:3909:1.0")
        srid0_poly_3909 = (
            "SRID=0;POLYGON ((536000 4648000, 538000 4648000, "
            "538000 4650000, 536000 4650000, 536000 4648000))"
        )
        assert conn_ctx0.execute(
            "SELECT ST_Contains(?, 'SRID=0;POINT (537000 4649000)')", (poly_3909,)
        ).fetchone()[0] == 1
        assert conn_ctx0.execute(
            "SELECT ST_Contains(?, ?)", (srid0_poly_3909, pt_3909_in)
        ).fetchone()[0] == 1
        assert conn_ctx0.execute("SELECT ST_Area(?)", (srid0_poly_3909,)).fetchone()[0] == pytest.approx(4_000_000.0)


def test_c62_full_float_precision_wkt_serialization_without_13g_rounding() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    poly = (
        "POLYGON ((7535000.0000012 4650000, 7535100 4650000, "
        "7535100 4650100, 7535000.0000012 4650100, 7535000.0000012 4650000))"
    )
    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs="CONTEXT_PROJ:EPSG:6316:1.0")
        assert conn.execute("SELECT ST_PointInPolygon(7535000.0000013, 4650050, ?)", (poly,)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Contains(?, ST_Point(7535000.0000013, 4650050))", (poly,)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_PointInPolygon(7535000.0000011, 4650050, ?)", (poly,)).fetchone()[0] == 0
        assert conn.execute(
            "SELECT ST_Contains(ST_GeomFromText(?), ST_Point(7535000.0000011, 4650050))", (poly,)
        ).fetchone()[0] == 0

        pt_hi = conn.execute("SELECT ST_Point(7535000.0000013, 4650050.0000017)").fetchone()[0]
        assert conn.execute("SELECT ST_X(?), ST_Y(?)", (pt_hi, pt_hi)).fetchone() == (
            7535000.0000013,
            4650050.0000017,
        )
        vx, vy = 1.2345678901234567e-120, -9.876543210987654e-105
        pt_exp = conn.execute("SELECT ST_Point(?, ?, 4326)", (vx, vy)).fetchone()[0]
        assert conn.execute("SELECT ST_X(?), ST_Y(?)", (pt_exp, pt_exp)).fetchone() == (vx, vy)


def test_c63_spatial_schema_note_and_readme_document_crs_prefix_srid0_and_preserved_srid() -> None:
    from genai_skopje.sql.spatial import SPATIAL_SCHEMA_NOTE

    note_norm = " ".join(SPATIAL_SCHEMA_NOTE.split())
    readme_norm = " ".join((Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8").split())

    note_clauses = (
        "EWKT serializes geometries as SRID=<code>;WKT or CRS=<encoded>;WKT;",
        "SRID=0 and CRS argument 0 mean no SRID (bare geometry);",
        "unknown SRID/CRS values are preserved and compared planarly "
        "when both sides share the same canonical CRS (code and unit),",
    )
    for clause in note_clauses:
        assert clause in note_norm, f"SPATIAL_SCHEMA_NOTE missing full clause: {clause!r}"

    readme_sentences = (
        "Geometries serialize at full float precision as `SRID=<code>;WKT` or `CRS=<encoded>;WKT` "
        "for non-EPSG/context CRSs.",
        "Both the `SRID=0;` prefix and CRS argument `0` mean no SRID (bare geometry).",
        "Unknown SRID/CRS values are preserved by constructors/accessors and compared planarly "
        "when both sides share the same canonical CRS (code and unit),",
    )
    for sentence in readme_sentences:
        assert sentence in readme_norm, f"README.md missing full sentence/clause: {sentence!r}"


def test_c64_epsg0_rejected_epsg_double_colon_metric_and_same_3857_planar() -> None:
    from genai_skopje.sql.spatial import ResolvedCrs, _resolve_crs, register_spatial_functions

    geog_poly = "SRID=4326;POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))"
    poly_27700 = (
        "SRID=27700;POLYGON ((530000 180000, 530100 180000, "
        "530100 180100, 530000 180100, 530000 180000))"
    )
    wkt_27700_no_unit = 'PROJCS["OSGB36 / BNG",AUTHORITY["EPSG","27700"]]'
    wkt_foot_27700 = (
        'PROJCS["OSGB36 / BNG",GEOGCS["OSGB36"],PROJECTION["Transverse_Mercator"],'
        'UNIT["Foot",0.3048],AUTHORITY["EPSG","27700"]]'
    )

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs=None)

        # 1) Non-positive EPSG codes (`EPSG:0`, `urn:ogc:def:crs:EPSG::0`, `CRS=EPSG:0;...`) are rejected everywhere:
        bad_zero_forms = (
            "EPSG:0", "EPSG:00", "EPSG::0", "EPSG:-1", "-5",
            "urn:ogc:def:crs:EPSG::0", "http://www.opengis.net/def/crs/EPSG/0/0",
        )
        for bad_c in bad_zero_forms:
            assert conn.execute("SELECT ST_Point(21.43, 42.0, ?)", (bad_c,)).fetchone()[0] is None
            assert conn.execute("SELECT ST_PointInPolygon(21.43, 42.0, ?, ?)", (geog_poly, bad_c)).fetchone()[0] is None
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(21.43, 42.0, ?))", (geog_poly, bad_c)
            ).fetchone()[0] is None
            assert conn.execute("SELECT ST_SetSRID('POINT (21.43 42.0)', ?)", (bad_c,)).fetchone()[0] is None
            assert conn.execute("SELECT ST_Distance(21.43, 42.0, 21.44, 42.0, ?)", (bad_c,)).fetchone()[0] is None
        assert conn.execute("SELECT ST_GeometryType('CRS=EPSG:0;POINT (21.43 42.0)')").fetchone()[0] is None
        assert conn.execute(
            "SELECT ST_GeometryType('CRS=EPSG:0;POLYGON ((0 0, 1 0, 1 1, 0 0))')"
        ).fetchone()[0] is None
        assert conn.execute(
            "SELECT ST_Contains(?, 'CRS=EPSG:0;POINT (21.43 42.0)')", (geog_poly,)
        ).fetchone()[0] is None

        # 2) Alternate syntaxes with valid `_METRIC_EPSG` SRID (`EPSG::27700`, WKT without `UNIT`) resolve as projected:
        for alt_bng in ("EPSG::27700", wkt_27700_no_unit):
            assert _resolve_crs(alt_bng, None) == ResolvedCrs("projected", "EPSG:27700", 1.0, False)
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(530050, 180050, ?))", (poly_27700, alt_bng)
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_PointInPolygon(530050, 180050, ?, ?)", (poly_27700, alt_bng)
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_Distance(530000, 180000, 530300, 180400, ?)", (alt_bng,)
            ).fetchone()[0] == pytest.approx(500.0)
        assert conn.execute(
            "SELECT ST_Distance(0, 0, 0, 10, ?)", (wkt_foot_27700,)
        ).fetchone()[0] == pytest.approx(3.048)

        # 3) Two Web Mercator (`EPSG:3857` / `EPSG:900913`) geometries compare planarly without inverse-Mercator bend:
        tri_3857 = "SRID=3857;POLYGON ((0 0, 10000000 0, 10000000 10000000, 0 0))"
        assert conn.execute(
            "SELECT ST_Contains(?, 'SRID=3857;POINT (5000000 4500000)')", (tri_3857,)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Contains(?, 'SRID=3857;POINT (5000000 5500000)')", (tri_3857,)
        ).fetchone()[0] == 0
        assert conn.execute(
            "SELECT ST_Contains(?, 'SRID=900913;POINT (5000000 4500000)')", (tri_3857,)
        ).fetchone()[0] == 1
        assert conn.execute("SELECT ST_PointInPolygon(5000000, 4500000, ?, 3857)", (tri_3857,)).fetchone()[0] == 1


def test_c65_web_mercator_linear_unit_scale_in_topology_and_metric() -> None:
    from genai_skopje.sql.spatial import _resolve_crs, register_spatial_functions

    poly_3857_m = (
        "SRID=3857;POLYGON ((304700 152300, 304900 152300, "
        "304900 152500, 304700 152500, 304700 152300))"
    )
    poly_ft_bare = (
        "POLYGON ((999000 499000, 1001000 499000, "
        "1001000 501000, 999000 501000, 999000 499000))"
    )
    wkt_3857_ft_auth = (
        'PROJCS["WGS 84 / Pseudo-Mercator (Feet)",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["Foot",0.3048],AUTHORITY["EPSG","3857"]]'
    )
    wkt_3857_ft_no_auth = (
        'PROJCS["WGS 84 / Pseudo-Mercator (Feet)",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["Foot",0.3048]]'
    )
    ctx_3857_ft = "CONTEXT_PROJ:EPSG:3857:0.3048"
    proj_3857_ft = "+proj=merc +a=6378137 +b=6378137 +units=ft"
    proj_3857_tm = "+proj=merc +a=6378137 +b=6378137 +to_meter=0.3048"

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs=None)
        for crs_ft in (wkt_3857_ft_auth, wkt_3857_ft_no_auth, ctx_3857_ft, proj_3857_ft, proj_3857_tm):
            r_ft = _resolve_crs(crs_ft, None)
            assert (r_ft.kind, r_ft.canon, r_ft.code, r_ft.same_as_context) == (
                "web_mercator",
                "EPSG:3857|m=0.3048",
                "EPSG:3857",
                False,
            )
            assert r_ft.scale == pytest.approx(0.3048)

            poly_ft = conn.execute("SELECT ST_SetSRID(?, ?)", (poly_ft_bare, crs_ft)).fetchone()[0]
            assert conn.execute(
                "SELECT ST_PointInPolygon(1000000, 500000, ?, ?)", (poly_ft, crs_ft)
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_PointInPolygon(2000000, 500000, ?, ?)", (poly_ft, crs_ft)
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(1000000, 500000, ?))", (poly_ft, crs_ft)
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_Contains(?, 'SRID=3857;POINT (1000000 500000)')", (poly_ft,)
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT ST_Contains(?, 'SRID=3857;POINT (304800 152400)')", (poly_ft,)
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(1000000, 500000, ?))", (poly_3857_m, crs_ft)
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(304800, 152400, ?))", (poly_3857_m, crs_ft)
            ).fetchone()[0] == 0
            assert conn.execute(
                "SELECT ST_Contains(?, 'SRID=3857;POINT (304800 152400)')", (poly_3857_m,)
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_Contains(?, 'SRID=4326;POINT (2.738065 1.368905)')", (poly_ft,)
            ).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_Distance(0, 0, 1000, 0, ?)", (crs_ft,)
            ).fetchone()[0] == pytest.approx(304.8, rel=1e-2)


def test_c66_reject_invalid_angular_or_nonpositive_linear_scales() -> None:
    from genai_skopje.sql.spatial import ResolvedCrs, _resolve_crs, register_spatial_functions

    poly_3857 = "SRID=3857;POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))"
    poly_27700 = "SRID=27700;POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))"
    wkt_3857_no_unit = 'PROJCS["WGS 84 / Pseudo-Mercator",AUTHORITY["EPSG","3857"]]'
    assert _resolve_crs(wkt_3857_no_unit, None) == ResolvedCrs("web_mercator", "EPSG:3857", 1.0, False)

    bad_scale_crs_list = (
        (
            'PROJCS["WGS 84 / Pseudo-Mercator",PROJECTION["Mercator_Auxiliary_Sphere"],'
            'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","3857"]]'
        ),
        (
            'PROJCS["WGS 84 / Pseudo-Mercator",PROJECTION["Mercator_Auxiliary_Sphere"],'
            'UNIT["Foot",0],AUTHORITY["EPSG","3857"]]'
        ),
        "+proj=merc +a=6378137 +b=6378137 +units=deg",
        "+proj=merc +a=6378137 +b=6378137 +units=furlong",
        "+proj=merc +a=6378137 +b=6378137 +to_meter=0",
        "+proj=merc +a=6378137 +b=6378137 +to_meter=-0.5",
        "CONTEXT_PROJ:EPSG:3857:0",
        "CONTEXT_PROJ:EPSG:27700:-1",
        "CONTEXT_PROJ:EPSG:0:1.0",
    )

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs=None)
        for bad_crs in bad_scale_crs_list:
            assert _resolve_crs(bad_crs, None).kind == "invalid", f"expected invalid for {bad_crs}"
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(50, 50, ?))", (poly_3857, bad_crs)
            ).fetchone()[0] is None
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(50, 50, ?))", (poly_27700, bad_crs)
            ).fetchone()[0] is None
            box_bad = conn.execute(
                "SELECT ST_SetSRID('POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))', ?)", (bad_crs,)
            ).fetchone()[0]
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(50, 50, ?))", (box_bad, bad_crs)
            ).fetchone()[0] is None
            assert conn.execute(
                "SELECT ST_Distance(0, 0, 10, 0, ?)", (bad_crs,)
            ).fetchone()[0] is None


def test_c71_same_crs_by_canonical_code_wkt1_wkt2_and_context_profile_override() -> None:
    import inspect
    import genai_skopje.sql.spatial as sp_mod
    from genai_skopje.sql.spatial import (
        ResolvedCrs,
        _resolve_crs,
        _resolve_srid_code,
        _same_crs,
        register_spatial_functions,
    )

    # 1) `_align_for_topology` and `_align_for_metric` hold zero CRS-code checks;
    #    Web Mercator scales in one place (`_prepare_crs`).
    topo_src = inspect.getsource(sp_mod._align_for_topology)
    metric_src = inspect.getsource(sp_mod._align_for_metric)
    for forbidden_tok in ("_OSGB36_GEO_CRS", "_WEBMERC_CODES", "_GEOG_CODES", "_METRIC_EPSG", "EPSG:"):
        assert forbidden_tok not in topo_src, f"_align_for_topology must not inspect {forbidden_tok}"
        assert forbidden_tok not in metric_src, f"_align_for_metric must not inspect {forbidden_tok}"
    assert "_project_geom" not in topo_src

    # 2) Outer EPSG extraction in WKT1 and WKT2 ignores nested CONVERSION / METHOD / PARAMETER / AXIS / DATUM IDs:
    wkt1_3909 = (
        'PROJCS["MGI 1901 / Zone [7]",GEOGCS["MGI 1901",DATUM["MGI_1901",'
        'SPHEROID["Bessel 1841",6377397.155,299.1528128,AUTHORITY["EPSG","7004"]],AUTHORITY["EPSG","6312"]],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","3906"]],'
        'PROJECTION["Transverse_Mercator"],UNIT["metre",1],AUTHORITY["EPSG","3909"]]'
    )
    wkt2_3909 = (
        'PROJCRS["MGI 1901 / Balkans zone 7",'
        'BASEGEOGCRS["MGI 1901",DATUM["MGI 1901",ELLIPSOID["Bessel 1841",6377397.155,299.1528128,'
        'LENGTHUNIT["metre",1,ID["EPSG",9001]]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],'
        'ID["EPSG",3906]],'
        'CONVERSION["Balkans zone 7",METHOD["Transverse Mercator",ID["EPSG",9807]],'
        'PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8801]],'
        'PARAMETER["Scale factor",0.9999,SCALEUNIT["unity",1,ID["EPSG",9201]],ID["EPSG",8805]]],'
        'CS[Cartesian,2],'
        'AXIS["northing (X)",north,ORDER[1],LENGTHUNIT["metre",1,ID["EPSG",9001]]],'
        'AXIS["easting (Y)",east,ORDER[2],LENGTHUNIT["metre",1,ID["EPSG",9001]]],'
        'ID["EPSG",3909]]'
    )
    wkt1_4999 = (
        'GEOGCS["Custom Geog",DATUM["Custom_Datum",SPHEROID["WGS 84",6378137,298.257223563,'
        'AUTHORITY["EPSG","7030"]]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],'
        'AUTHORITY["EPSG","4999"]]'
    )
    wkt2_4999 = (
        'GEOGCRS["Custom Geog",DATUM["Custom Datum",ELLIPSOID["WGS 84",6378137,298.257223563,'
        'LENGTHUNIT["metre",1,ID["EPSG",9001]]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],'
        'CS[ellipsoidal,2],'
        'AXIS["lat",north,ORDER[1],ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]],'
        'AXIS["lon",east,ORDER[2],ANGLEUNIT["degree",0.0174532925199433,ID["EPSG",9122]]],'
        'ID["EPSG",4999]]'
    )
    assert _resolve_srid_code(wkt1_3909) == 3909
    assert _resolve_srid_code(wkt2_3909) == 3909
    assert _resolve_srid_code(wkt1_4999) == 4999
    assert _resolve_srid_code(wkt2_4999) == 4999
    assert _resolve_srid_code('PROJCS["NoAuth",AUTHORITY["CUSTOM","1"]]') is None
    assert _resolve_srid_code('PROJCS["Unclosed"') is None
    assert _resolve_srid_code('PROJCS["UnclosedSub",DATUM["D"') is None
    assert _resolve_crs("EPSG:3909", None, default_crs="EPSG:3909") == ResolvedCrs(
        "projected", "EPSG:3909", 1.0, True,
    )
    assert _resolve_crs("EPSG:999901", None, default_crs="EPSG:999901") == ResolvedCrs(
        "unknown", "EPSG:999901|unknown", 1.0, True,
    )
    bad_deg_3857 = (
        'PROJCS["Bad",PROJECTION["Mercator_Auxiliary_Sphere"],'
        'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","3857"]]'
    )
    assert _resolve_crs(bad_deg_3857, None, default_crs="EPSG:3857").kind == "invalid"
    assert _same_crs(_resolve_crs(wkt1_3909, None), _resolve_crs("EPSG:3909", None))
    assert _same_crs(_resolve_crs(wkt2_3909, None), _resolve_crs("EPSG:3909", None))
    assert _same_crs(_resolve_crs(wkt1_4999, None), _resolve_crs("EPSG:4999", None))
    assert _same_crs(_resolve_crs(wkt2_4999, None), _resolve_crs("EPSG:4999", None))
    assert _same_crs(
        _resolve_crs(wkt2_3909, None, default_crs=wkt2_3909),
        _resolve_crs("EPSG:3909", None, default_crs=wkt2_3909),
    )

    # 3) Full matrix of (SRID=, WKT1, WKT2) x (SRID=, WKT1, WKT2) for 3909 and 4999, with and without context:
    poly3909_bare = "POLYGON ((536000 4648000, 538000 4648000, 538000 4650000, 536000 4650000, 536000 4648000))"
    poly4999_bare = "POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))"
    for crs_forms, p_bare, pt_in, pt_out, ctx_crs in (
        (("EPSG:3909", wkt1_3909, wkt2_3909), poly3909_bare, (537000.0, 4649000.0), (545000.0, 4649000.0), wkt2_3909),
        (("EPSG:4999", wkt1_4999, wkt2_4999), poly4999_bare, (21.43, 42.00), (21.60, 42.20), wkt2_4999),
    ):
        for def_crs in (None, ctx_crs):
            with closing(sqlite3.connect(":memory:")) as conn:
                register_spatial_functions(conn, default_crs=def_crs)
                for p_crs in crs_forms:
                    poly_g = conn.execute("SELECT ST_SetSRID(?, ?)", (p_bare, p_crs)).fetchone()[0]
                    assert conn.execute("SELECT ST_Area(?)", (poly_g,)).fetchone()[0] > 0.0
                    for q_crs in crs_forms:
                        pt_in_g = conn.execute("SELECT ST_Point(?, ?, ?)", (*pt_in, q_crs)).fetchone()[0]
                        pt_out_g = conn.execute("SELECT ST_Point(?, ?, ?)", (*pt_out, q_crs)).fetchone()[0]
                        assert conn.execute("SELECT ST_Contains(?, ?)", (poly_g, pt_in_g)).fetchone()[0] == 1
                        assert conn.execute("SELECT ST_Contains(?, ?)", (poly_g, pt_out_g)).fetchone()[0] == 0
                        assert conn.execute("SELECT ST_Within(?, ?)", (pt_in_g, poly_g)).fetchone()[0] == 1
                        assert conn.execute("SELECT ST_Intersects(?, ?)", (poly_g, pt_in_g)).fetchone()[0] == 1
                        assert conn.execute(
                            "SELECT ST_PointInPolygon(?, ?, ?, ?)", (*pt_in, poly_g, q_crs)
                        ).fetchone()[0] == 1
                        assert conn.execute(
                            "SELECT ST_PointInPolygon(?, ?, ?, ?)", (*pt_out, poly_g, q_crs)
                        ).fetchone()[0] == 0
                        d_out = conn.execute("SELECT ST_Distance(?, ?)", (poly_g, pt_out_g)).fetchone()[0]
                        dw_in = conn.execute("SELECT ST_DWithin(?, ?, 1.0)", (poly_g, pt_in_g)).fetchone()[0]
                        assert d_out is not None and d_out > 100.0
                        assert dw_in == 1

    # 4) Context profile applies to EVERY geometry sharing the context canonical code (`pregled-C6` §2):
    poly_6316_bare = (
        "POLYGON ((7535000 4650000, 7536000 4650000, "
        "7536000 4651000, 7535000 4651000, 7535000 4650000))"
    )
    poly_6316_srid = f"SRID=6316;{poly_6316_bare}"
    with closing(sqlite3.connect(":memory:")) as conn_6316_ft:
        register_spatial_functions(conn_6316_ft, default_crs="CONTEXT_PROJ:EPSG:6316:0.3048")
        assert conn_6316_ft.execute(
            "SELECT ST_PointInPolygon(7535500, 4650500, ?)", (poly_6316_srid,)
        ).fetchone()[0] == 1
        assert conn_6316_ft.execute(
            "SELECT ST_Contains(?, 'SRID=6316;POINT (7535500 4650500)')", (poly_6316_srid,)
        ).fetchone()[0] == 1
        assert conn_6316_ft.execute("SELECT ST_Area(?)", (poly_6316_srid,)).fetchone()[0] == pytest.approx(92903.04)
        assert conn_6316_ft.execute("SELECT ST_Area(?)", (poly_6316_bare,)).fetchone()[0] == pytest.approx(92903.04)


def test_c72_resolve_crs_memoized_call_count_over_2000_pip_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    import genai_skopje.sql.spatial as sp_mod
    from genai_skopje.sql.spatial import register_spatial_functions

    poly_6316 = (
        "SRID=6316;POLYGON ((7535000 4650000, 7536000 4650000, "
        "7536000 4651000, 7535000 4651000, 7535000 4650000))"
    )
    target_name = "_resolve_crs_uncached" if hasattr(sp_mod, "_resolve_crs_uncached") else "_resolve_crs"
    orig_fn = getattr(sp_mod, target_name)
    calls = 0

    def _counting_resolve(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return orig_fn(*args, **kwargs)

    monkeypatch.setattr(sp_mod, target_name, _counting_resolve)
    if hasattr(sp_mod, "_resolve_crs_cached"):
        sp_mod._resolve_crs_cached.cache_clear()

    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE pts_6316 (id INTEGER, east_m REAL, north_m REAL)")
        conn.executemany(
            "INSERT INTO pts_6316 VALUES (?, ?, ?)",
            [(i, 7534800.0 + (i % 40) * 40.0, 4649800.0 + (i // 40) * 30.0) for i in range(2000)],
        )
        calls = 0
        register_spatial_functions(conn, default_crs="CONTEXT_PROJ:EPSG:6316:1.0")
        cnt_in = conn.execute(
            "SELECT SUM(ST_PointInPolygon(east_m, north_m, ?)) FROM pts_6316", (poly_6316,)
        ).fetchone()[0]
        assert cnt_in > 0
        assert calls <= 6, f"expected <= 6 uncached CRS resolutions across 2000 PIP rows, got {calls}"
        assert hasattr(sp_mod, "_resolve_crs_uncached") and hasattr(sp_mod, "_resolve_crs_cached")


def test_c73_srid_zero_argument_means_no_srid_everywhere() -> None:
    from genai_skopje.sql.spatial import SpatialCache, _build_point, _parse_geom_text, register_spatial_functions

    bare_poly = "POLYGON ((0 0, 20 0, 20 20, 0 20, 0 0))"
    geog_poly_4326 = "SRID=4326;POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))"
    poly_3909 = (
        "SRID=3909;POLYGON ((536000 4648000, 538000 4648000, "
        "538000 4650000, 536000 4650000, 536000 4648000))"
    )
    poly_2263_at_3909 = (
        "SRID=2263;POLYGON ((536000 4648000, 536100 4648000, "
        "536100 4648100, 536000 4648100, 536000 4648000))"
    )
    line_2263_at_3909 = "SRID=2263;LINESTRING (536000 4648000, 536100 4648000)"
    gpkg_sum = "geometry: Point with 1 point (EPSG:4326); bbox: 21.43, 42, 21.43, 42"
    zero_args = (0, 0.0, "0", "+0", "00")

    # 1) Without context (`default_crs=None`): `crs=0` strips any embedded SRID and yields bare geometry.
    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs=None)
        for z in zero_args:
            assert conn.execute(
                "SELECT ST_SetSRID('SRID=4326;POINT (21.43 42)', ?)", (z,)
            ).fetchone()[0] == "POINT (21.43 42)"
            assert conn.execute(
                'SELECT ST_SetSRID(\'{"type":"Point","coordinates":[21.43,42]}\', ?)', (z,)
            ).fetchone()[0] == "POINT (21.43 42)"
            assert conn.execute(
                'SELECT ST_SetSRID(\'{"type":"Polygon","coordinates":[[[0,0],[10,0],[10,10],[0,0]]]}\', ?)', (z,)
            ).fetchone()[0] == "POLYGON ((0 0, 10 0, 10 10, 0 0))"
            assert conn.execute("SELECT ST_SetSRID(?, ?)", (gpkg_sum, z)).fetchone()[0] == "POINT (21.43 42)"
            assert conn.execute("SELECT ST_Point(537000, 4649000, ?)", (z,)).fetchone()[0] == "POINT (537000 4649000)"
            assert conn.execute(
                "SELECT ST_MakePoint(537000, 4649000, ?)", (z,)
            ).fetchone()[0] == "POINT (537000 4649000)"
            assert conn.execute(
                "SELECT ST_GeomFromText('SRID=3909;POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))', ?)", (z,)
            ).fetchone()[0] == "POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))"
            assert conn.execute("SELECT ST_PointInPolygon(10, 10, ?, ?)", (bare_poly, z)).fetchone()[0] == 1
            assert conn.execute("SELECT ST_PointInPolygon(21.43, 42.0, ?, ?)", (geog_poly_4326, z)).fetchone()[0] == 1
            assert conn.execute(
                "SELECT ST_Contains(?, ST_Point(21.43, 42.0, ?))", (geog_poly_4326, z)
            ).fetchone()[0] == 1
            assert conn.execute("SELECT ST_Area(?, ?)", (poly_3909, z)).fetchone()[0] is None

        # Invalid/non-zero/boolean/EPSG:0 forms stay rejected (`None`):
        sc = SpatialCache(max_vertices=1024)
        assert _parse_geom_text("POINT (0 10)", crs_override=0, cache=sc) is not None
        assert _parse_geom_text("POINT (0 10)", crs_override=False, cache=sc) is None
        assert _parse_geom_text("POINT (0 10)", crs_override=True, cache=sc) is None
        assert _build_point(0, 10, crs_override=False) is None
        assert _build_point(0, 10, crs_override=True) is None
        assert conn.execute("SELECT ST_GeomFromText('CRS=0;POINT (1 2)')").fetchone()[0] is None
        for bad_z in ("-0", "-1", "EPSG:0", "urn:ogc:def:crs:EPSG::0", "0.5", "", "undefined", None):
            assert conn.execute("SELECT ST_SetSRID('SRID=4326;POINT (21.43 42)', ?)", (bad_z,)).fetchone()[0] is None
            assert conn.execute("SELECT ST_Point(21.43, 42, ?)", (bad_z,)).fetchone()[0] is None

    # 2) With projected context (`CONTEXT_PROJ:EPSG:3909:1.0`): `0` behaves identically to `SRID=0;...` everywhere.
    with closing(sqlite3.connect(":memory:")) as conn_3909:
        register_spatial_functions(conn_3909, default_crs="CONTEXT_PROJ:EPSG:3909:1.0")
        srid0_pt = conn_3909.execute("SELECT ST_GeomFromText('SRID=0;POINT (537000 4649000)')").fetchone()[0]
        for z in zero_args:
            assert conn_3909.execute("SELECT ST_Point(537000, 4649000, ?)", (z,)).fetchone()[0] == srid0_pt
            assert conn_3909.execute(
                "SELECT ST_SetSRID('SRID=2263;POINT (537000 4649000)', ?)", (z,)
            ).fetchone()[0] == srid0_pt
            pip_v = conn_3909.execute(
                "SELECT ST_PointInPolygon(537000, 4649000, ?, ?)", (poly_3909, z)
            ).fetchone()[0]
            cnt_v = conn_3909.execute(
                "SELECT ST_Contains(?, ST_Point(537000, 4649000, ?))", (poly_3909, z)
            ).fetchone()[0]
            assert pip_v == cnt_v == 1
            assert conn_3909.execute(
                "SELECT ST_Distance(537000, 4649000, 537100, 4649000, ?)", (z,)
            ).fetchone()[0] == pytest.approx(100.0)
            assert conn_3909.execute(
                "SELECT ST_Distance('SRID=2263;POINT (537000 4649000)', 'SRID=2263;POINT (537100 4649000)', ?)", (z,)
            ).fetchone()[0] == pytest.approx(100.0)
            assert conn_3909.execute(
                "SELECT ST_DWithin('SRID=2263;POINT (537000 4649000)', 'SRID=2263;POINT (537100 4649000)', 150.0, ?)",
                (z,),
            ).fetchone()[0] == 1
            assert conn_3909.execute("SELECT ST_Area(?, ?)", (poly_2263_at_3909, z)).fetchone()[0] == pytest.approx(
                10_000.0
            )
            assert conn_3909.execute("SELECT ST_Length(?, ?)", (line_2263_at_3909, z)).fetchone()[0] == pytest.approx(
                100.0
            )
            assert conn_3909.execute(
                "SELECT ST_Perimeter(?, ?)", (poly_2263_at_3909, z)
            ).fetchone()[0] == pytest.approx(400.0)

    # 3) With geographic context (`EPSG:4258`): `0` strips foreign SRID and adopts `EPSG:4258` like `SRID=0;...`.
    with closing(sqlite3.connect(":memory:")) as conn_4258:
        register_spatial_functions(conn_4258, default_crs="EPSG:4258")
        srid0_4258 = conn_4258.execute("SELECT ST_GeomFromText('SRID=0;POINT (21.43 42)')").fetchone()[0]
        assert srid0_4258 == "SRID=4258;POINT (21.43 42)"
        for z in zero_args:
            assert conn_4258.execute("SELECT ST_Point(21.43, 42, ?)", (z,)).fetchone()[0] == srid0_4258
            assert conn_4258.execute(
                "SELECT ST_SetSRID('SRID=4326;POINT (21.43 42)', ?)", (z,)
            ).fetchone()[0] == srid0_4258
            assert conn_4258.execute(
                "SELECT ST_PointInPolygon(21.43, 42, ?, ?)", (geog_poly_4326, z)
            ).fetchone()[0] == conn_4258.execute(
                "SELECT ST_Contains(?, ST_Point(21.43, 42, ?))", (geog_poly_4326, z)
            ).fetchone()[0] == 1


def test_c81_canonical_code_and_unit_consistency_across_topology_and_metric() -> None:
    import math
    from genai_skopje.sql.spatial import _resolve_crs, _same_crs, register_spatial_functions

    wkt_3857_m = (
        'PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["metre",1],AUTHORITY["EPSG","3857"]]'
    )
    wkt_3857_ft_auth = (
        'PROJCS["WGS 84 / Pseudo-Mercator (Feet)",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["Foot",0.3048],AUTHORITY["EPSG","3857"]]'
    )
    wkt_3857_ft_no_auth = (
        'PROJCS["WGS 84 / Pseudo-Mercator (Feet)",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["Foot",0.3048]]'
    )
    ctx_3857_ft = "CONTEXT_PROJ:EPSG:3857:0.3048"
    proj_3857_ft = "+proj=merc +a=6378137 +b=6378137 +units=ft"
    proj_3857_tm = "+proj=merc +a=6378137 +b=6378137 +to_meter=0.3048"

    wkt_metre_27700 = (
        'PROJCS["OSGB36 / BNG",GEOGCS["OSGB36"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","27700"]]'
    )
    wkt_foot_27700 = (
        'PROJCS["OSGB36 / BNG",GEOGCS["OSGB36"],PROJECTION["Transverse_Mercator"],'
        'UNIT["Foot",0.3048],AUTHORITY["EPSG","27700"]]'
    )
    ctx_27700_ft = "CONTEXT_PROJ:EPSG:27700:0.3048"

    wkt_3909_m = (
        'PROJCS["MGI 1901 / Zone 7",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3909"]]'
    )
    wkt_3909_ft = (
        'PROJCS["MGI 1901 / Zone 7 (Feet)",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["Foot",0.3048],AUTHORITY["EPSG","3909"]]'
    )

    # 1) Exact two defect scenarios from review:
    poly_ft_bare = "POLYGON ((999000 499000, 1001000 499000, 1001000 501000, 999000 501000, 999000 499000))"
    poly_27700_m = "SRID=27700;POLYGON ((304700 152300, 304900 152300, 304900 152500, 304700 152500, 304700 152300))"

    def _query_all(
        conn: sqlite3.Connection, poly_wkt: str, px: float, py: float, pt_crs: str | None
    ) -> tuple[object, object, object, object, object]:
        pt_wkt = (
            conn.execute("SELECT ST_Point(?, ?)", (px, py)).fetchone()[0]
            if pt_crs is None
            else conn.execute("SELECT ST_Point(?, ?, ?)", (px, py, pt_crs)).fetchone()[0]
        )
        c_val = conn.execute("SELECT ST_Contains(?, ?)", (poly_wkt, pt_wkt)).fetchone()[0]
        i_val = conn.execute("SELECT ST_Intersects(?, ?)", (poly_wkt, pt_wkt)).fetchone()[0]
        p_val = (
            conn.execute("SELECT ST_PointInPolygon(?, ?, ?)", (px, py, poly_wkt)).fetchone()[0]
            if pt_crs is None
            else conn.execute("SELECT ST_PointInPolygon(?, ?, ?, ?)", (px, py, poly_wkt, pt_crs)).fetchone()[0]
        )
        d_val = conn.execute("SELECT ST_Distance(?, ?)", (poly_wkt, pt_wkt)).fetchone()[0]
        dw_val = conn.execute("SELECT ST_DWithin(?, ?, 10.0)", (poly_wkt, pt_wkt)).fetchone()[0]
        return c_val, i_val, p_val, d_val, dw_val

    for def_wm in (None, "EPSG:3857"):
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn, default_crs=def_wm)
            for crs_ft in (wkt_3857_ft_auth, wkt_3857_ft_no_auth, ctx_3857_ft, proj_3857_ft, proj_3857_tm):
                poly_ft = conn.execute("SELECT ST_SetSRID(?, ?)", (poly_ft_bare, crs_ft)).fetchone()[0]
                c0, i0, p0, d0, dw0 = _query_all(conn, poly_ft, 1_000_000.0, 500_000.0, "EPSG:3857")
                assert (c0, i0, p0, dw0) == (0, 0, 0, 0)
                assert d0 == pytest.approx(775_755.0, rel=1e-2)

                c1, i1, p1, d1, dw1 = _query_all(conn, poly_ft, 304_800.0, 152_400.0, "EPSG:3857")
                assert (c1, i1, p1, dw1) == (1, 1, 1, 1)
                assert d1 == pytest.approx(0.0, abs=1e-6)

                # Two different Web Mercator foot forms share `EPSG:3857|m=0.3048` and agree across all ops:
                cf, if_, pf, df, dwf = _query_all(conn, poly_ft, 1_000_000.0, 500_000.0, proj_3857_ft)
                assert (cf, if_, pf, dwf) == (1, 1, 1, 1)
                assert df == pytest.approx(0.0, abs=1e-6)

    for def_bng in (None, "EPSG:27700"):
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn, default_crs=def_bng)
            for ft_bng in (wkt_foot_27700, ctx_27700_ft):
                c0, i0, p0, d0, dw0 = _query_all(conn, poly_27700_m, 304_800.0, 152_400.0, ft_bng)
                assert (c0, i0, p0, dw0) == (0, 0, 0, 0)
                assert d0 == pytest.approx(236_774.0, rel=1e-3)

                c1, i1, p1, d1, dw1 = _query_all(conn, poly_27700_m, 1_000_000.0, 500_000.0, ft_bng)
                assert (c1, i1, p1, dw1) == (1, 1, 1, 1)
                assert d1 == pytest.approx(0.0, abs=1e-6)

    # Explicit metre WKT keeps metre scale even when session `default_crs` is in feet:
    with closing(sqlite3.connect(":memory:")) as conn_ft_ctx:
        register_spatial_functions(conn_ft_ctx, default_crs=wkt_foot_27700)
        poly_srid_ft = f"SRID=27700;{poly_ft_bare}"
        c1, i1, p1, d1, dw1 = _query_all(conn_ft_ctx, poly_srid_ft, 304_800.0, 152_400.0, wkt_metre_27700)
        assert (c1, i1, p1, dw1) == (1, 1, 1, 1)
        assert d1 == pytest.approx(0.0, abs=1e-6)
        c0, i0, p0, d0, dw0 = _query_all(conn_ft_ctx, poly_srid_ft, 1_000_000.0, 500_000.0, wkt_metre_27700)
        assert (c0, i0, p0, dw0) == (0, 0, 0, 0)
        assert d0 > 500_000.0

    # 2) Canonical identity (`canon`) distinguishes unit scales, angular degrees, and unknown units,
    #    while `.code` exposes the base CRS identifier cleanly (even when custom CRS contains `|`):
    r_pipe = _resolve_crs("custom|crs", None)
    assert (r_pipe.kind, r_pipe.canon, r_pipe.code) == ("unknown", "custom|crs|unknown", "custom|crs")
    assert _resolve_crs(
        'PROJCS["BadGeog",PROJECTION["Transverse_Mercator"],'
        'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]',
        None,
    ).kind == "invalid"
    assert _resolve_crs(
        'PROJCS["BadZero",PROJECTION["Transverse_Mercator"],UNIT["Foot",0],AUTHORITY["EPSG","27700"]]', None
    ).kind == "invalid"
    assert _resolve_crs(
        'PROJCS["BadZero3909",PROJECTION["Transverse_Mercator"],UNIT["Foot",0],AUTHORITY["EPSG","3909"]]', None
    ).kind == "invalid"

    proj_4999_m = 'PROJCS["Local 4999",GEOGCS["D"],PROJECTION["Transverse_Mercator"],UNIT["metre",1],ID["EPSG",4999]]'
    geog_4999_d = (
        'GEOGCS["Geog 4999",DATUM["D"],PRIMEM["G",0],'
        'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4999"]]'
    )
    assert not _same_crs(_resolve_crs(proj_4999_m, None), _resolve_crs(geog_4999_d, None))

    # 3) Full case table across foot/metre/geographic/unknown/bare variants and multiple contexts:
    lon0, lat0 = -0.1276, 51.5072
    lon_far, lat_far = -0.0500, 51.5500
    e0, n0 = wgs84_to_bng(lon0, lat0)
    e_far, n_far = wgs84_to_bng(lon_far, lat_far)

    def _ll_to_wm(lon: float, lat: float) -> tuple[float, float]:
        r_a = 6378137.0
        return (
            math.radians(lon) * r_a,
            r_a * math.log(math.tan(math.pi * 0.25 + math.radians(lat) * 0.5)),
        )

    wm_x0, wm_y0 = _ll_to_wm(lon0, lat0)
    wm_xf, wm_yf = _ll_to_wm(lon_far, lat_far)
    e0_ft, n0_ft = e0 / 0.3048, n0 / 0.3048
    ef_ft, nf_ft = e_far / 0.3048, n_far / 0.3048
    wx0_ft, wy0_ft = wm_x0 / 0.3048, wm_y0 / 0.3048
    wxf_ft, wyf_ft = wm_xf / 0.3048, wm_yf / 0.3048
    m39_x0, m39_y0 = 537000.0 / 0.3048, 4649000.0 / 0.3048
    m39_xf, m39_yf = 542000.0 / 0.3048, 4649000.0 / 0.3048

    def _box_wkt(cx: float, cy: float, half: float) -> str:
        return (
            f"POLYGON (({cx - half} {cy - half}, {cx + half} {cy - half}, "
            f"{cx + half} {cy + half}, {cx - half} {cy + half}, {cx - half} {cy - half}))"
        )

    variants: tuple[tuple[str | None, str, tuple[float, float], tuple[float, float]], ...] = (
        ("EPSG:4326", _box_wkt(lon0, lat0, 0.002), (lon0, lat0), (lon_far, lat_far)),
        ("EPSG:27700", _box_wkt(e0, n0, 150.0), (e0, n0), (e_far, n_far)),
        (wkt_metre_27700, _box_wkt(e0, n0, 150.0), (e0, n0), (e_far, n_far)),
        (wkt_foot_27700, _box_wkt(e0_ft, n0_ft, 500.0), (e0_ft, n0_ft), (ef_ft, nf_ft)),
        ("EPSG:3857", _box_wkt(wm_x0, wm_y0, 200.0), (wm_x0, wm_y0), (wm_xf, wm_yf)),
        (wkt_3857_m, _box_wkt(wm_x0, wm_y0, 200.0), (wm_x0, wm_y0), (wm_xf, wm_yf)),
        (wkt_3857_ft_auth, _box_wkt(wx0_ft, wy0_ft, 650.0), (wx0_ft, wy0_ft), (wxf_ft, wyf_ft)),
        (proj_3857_ft, _box_wkt(wx0_ft, wy0_ft, 650.0), (wx0_ft, wy0_ft), (wxf_ft, wyf_ft)),
        ("EPSG:3909", _box_wkt(537000.0, 4649000.0, 200.0), (537000.0, 4649000.0), (542000.0, 4649000.0)),
        (wkt_3909_m, _box_wkt(537000.0, 4649000.0, 200.0), (537000.0, 4649000.0), (542000.0, 4649000.0)),
        (wkt_3909_ft, _box_wkt(m39_x0, m39_y0, 650.0), (m39_x0, m39_y0), (m39_xf, m39_yf)),
        ("unknown_crs", _box_wkt(50.0, 50.0, 10.0), (50.0, 50.0), (500.0, 500.0)),
        (None, _box_wkt(lon0, lat0, 0.002), (lon0, lat0), (lon_far, lat_far)),
    )

    for ctx_def in (None, "EPSG:3857", wkt_3857_ft_auth, "EPSG:27700", wkt_foot_27700, wkt_3909_m):
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn, default_crs=ctx_def)
            for p_crs, p_box_bare, _, _ in variants:
                poly_tagged = (
                    p_box_bare
                    if p_crs is None
                    else conn.execute("SELECT ST_SetSRID(?, ?)", (p_box_bare, p_crs)).fetchone()[0]
                )
                for q_crs, _, q_in, q_far in variants:
                    for q_pt, is_far_pt in ((q_in, False), (q_far, True)):
                        c_v, i_v, p_v, d_v, dw_v = _query_all(conn, poly_tagged, q_pt[0], q_pt[1], q_crs)
                        label = f"ctx={ctx_def!r} poly={p_crs!r} pt={q_crs!r} far={is_far_pt}"
                        assert c_v == p_v, f"Contains vs PIP mismatch: {c_v} != {p_v} ({label})"
                        if c_v is None:
                            assert (i_v, d_v, dw_v) == (None, None, None), f"NULL mismatch ({label})"
                        elif c_v == 1:
                            assert i_v == 1, f"Contains=1 but Intersects={i_v} ({label})"
                            if d_v is not None:
                                assert d_v == pytest.approx(0.0, abs=1e-6), f"Contains=1 but Dist={d_v} ({label})"
                                assert dw_v == 1, f"Contains=1 but DWithin={dw_v} ({label})"
                        else:
                            assert c_v == 0
                            if is_far_pt and d_v is not None and i_v == 0:
                                assert d_v > 50.0 or dw_v in (0, 1), f"Unexpected metric ({label})"
                            if i_v == 1 and d_v is not None:
                                assert d_v == pytest.approx(0.0, abs=1e-6), f"Intersects=1 but Dist={d_v} ({label})"
                                assert dw_v == 1
                            elif i_v == 0 and d_v is not None and d_v > 20.0:
                                assert dw_v == 0, f"Dist={d_v} > 20m but DWithin(10)={dw_v} ({label})"

            # Also verify 3909 explicit foot vs metre scales cleanly in BOTH topology and metric:
            poly_3909_m_wkt = conn.execute(
                "SELECT ST_SetSRID(?, ?)", (_box_wkt(537000.0, 4649000.0, 200.0), wkt_3909_m)
            ).fetchone()[0]
            c39, i39, p39, d39, dw39 = _query_all(
                conn, poly_3909_m_wkt, 537000.0 / 0.3048, 4649000.0 / 0.3048, wkt_3909_ft
            )
            assert (c39, i39, p39, dw39) == (1, 1, 1, 1)
            assert d39 == pytest.approx(0.0, abs=1e-6)


def test_c82_materialized_ewkt_units_proj_mercator1sp_geog_units_and_readme(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import geojson_metrics
    from genai_skopje.sql.spatial import (
        _resolve_crs,
        _same_crs,
        geojson_to_wkt,
        gpkg_wkb_to_wkt,
        register_spatial_functions,
    )

    wkt_3909_m = (
        'PROJCS["MGI 1901 / Balkans zone 7",GEOGCS["MGI 1901",DATUM["MGI_1901",'
        'SPHEROID["Bessel 1841",6377397.155,299.1528128]],PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3909"]]'
    )
    wkt_foot_27700 = (
        'PROJCS["OSGB36 / BNG (Feet)",GEOGCS["OSGB36"],PROJECTION["Transverse_Mercator"],'
        'UNIT["Foot",0.3048],AUTHORITY["EPSG","27700"]]'
    )
    wkt_3857_ft_auth = (
        'PROJCS["WGS 84 / Pseudo-Mercator (Feet)",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["Foot",0.3048],AUTHORITY["EPSG","3857"]]'
    )
    wkt_3857_ft_no_auth = (
        'PROJCS["WGS 84 / Pseudo-Mercator (Feet)",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_Auxiliary_Sphere"],UNIT["Foot",0.3048]]'
    )
    proj_3857_ft = "+proj=merc +a=6378137 +b=6378137 +units=ft"

    # 1) End-to-end SqlStore + SqlSession (`default_crs=None`) preserves WKT/PROJ units on GPKG and GeoJSON:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    gconn = sqlite3.connect(":memory:")
    gconn.execute(
        "CREATE TABLE gpkg_spatial_ref_sys ("
        "srs_name TEXT, srs_id INTEGER, organization TEXT, organization_coordsys_id INTEGER, definition TEXT)"
    )
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('MGI Z7', 3909, 'EPSG', 3909, ?)", (wkt_3909_m,))
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('BNG Feet', 27700, 'EPSG', 27700, ?)", (wkt_foot_27700,))
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('zones_3909', 'features'), ('parcels_ft', 'features')")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('zones_3909', 'geom'), ('parcels_ft', 'geom')")
    gconn.execute("CREATE TABLE zones_3909 (id INTEGER PRIMARY KEY, geom BLOB)")
    ring_3909 = [
        (537000.0, 4648000.0), (538000.0, 4648000.0), (538000.0, 4649000.0),
        (537000.0, 4649000.0), (537000.0, 4648000.0),
    ]
    gconn.execute("INSERT INTO zones_3909 VALUES (1, ?)", (_gpb_polygon(ring_3909, 3909),))
    gconn.execute("CREATE TABLE parcels_ft (id INTEGER PRIMARY KEY, geom BLOB)")
    ring_ft = [
        (999000.0, 499000.0), (1001000.0, 499000.0), (1001000.0, 501000.0),
        (999000.0, 501000.0), (999000.0, 499000.0),
    ]
    gconn.execute("INSERT INTO parcels_ft VALUES (1, ?)", (_gpb_polygon(ring_ft, 27700),))
    gconn.execute("PRAGMA application_id = 0x47504B47")
    s_gpkg = _make_source(data_dir, "units_e2e.gpkg", gconn.serialize(), "S_GPKG_C82")
    gconn.close()

    gj_wm_ft = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": wkt_3857_ft_auth}},
        "features": [
            {
                "type": "Feature",
                "properties": {"fid": 1},
                "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in ring_ft]]},
            }
        ],
    }
    gj_wm_proj_ft = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": proj_3857_ft}},
        "features": [
            {
                "type": "Feature",
                "properties": {"fid": 1},
                "geometry": {"type": "LineString", "coordinates": [[0, 0], [1000, 0]]},
            }
        ],
    }
    s_gj_wm = _make_source(data_dir, "wm_ft.geojson", json.dumps(gj_wm_ft).encode("utf-8"), "S_GJ_WMFT")
    s_gj_ln = _make_source(data_dir, "wm_ln.geojson", json.dumps(gj_wm_proj_ft).encode("utf-8"), "S_GJ_WMLN")

    with SqlStore(data_dir, readers, tools, None, spatial_geom=True) as store:
        m_gpkg = store.materialize(s_gpkg)
        m_wm = store.materialize(s_gj_wm)
        m_ln = store.materialize(s_gj_ln)
        wkt_3909_sql = wkt_3909_m.replace("'", "''")
        with SqlSession([("S1", m_gpkg), ("S2", m_wm), ("S3", m_ln)], spatial_functions=True) as sess:
            r_3909 = sess.execute(
                "SELECT geom_area_m2, ST_Area(geom_wkt), "
                f"ST_Contains(geom_wkt, ST_Point(537500, 4648500, '{wkt_3909_sql}')), "
                "ST_Contains(geom_wkt, 'SRID=3909;POINT (537500 4648500)'), "
                "ST_Distance(geom_wkt, 'SRID=3909;POINT (537500 4648500)'), "
                "ST_DWithin(geom_wkt, 'SRID=3909;POINT (537500 4648500)', 10.0) FROM zones_3909"
            )
            assert r_3909.ok, r_3909.error_message
            assert r_3909.rows[0][0] == pytest.approx(1_000_000.0)
            assert r_3909.rows[0][1] == pytest.approx(1_000_000.0)
            assert r_3909.rows[0][2] == 1
            assert r_3909.rows[0][3] == 1
            assert r_3909.rows[0][4] == pytest.approx(0.0, abs=1e-6)
            assert r_3909.rows[0][5] == 1

            r_bng_ft = sess.execute(
                "SELECT geom_area_m2, ST_Area(geom_wkt), "
                "ST_Contains(geom_wkt, 'SRID=27700;POINT (304800 152400)'), "
                "ST_Contains(geom_wkt, 'SRID=27700;POINT (1000000 500000)') FROM parcels_ft"
            )
            assert r_bng_ft.ok, r_bng_ft.error_message
            exp_ft_area = 4_000_000.0 * 0.3048 * 0.3048
            assert r_bng_ft.rows[0][0] == pytest.approx(exp_ft_area, rel=1e-5)
            assert r_bng_ft.rows[0][1] == pytest.approx(exp_ft_area, rel=1e-5)
            assert r_bng_ft.rows[0][2] == 1
            assert r_bng_ft.rows[0][3] == 0

            r_wm_ft = sess.execute(
                "SELECT geom_area_m2, ST_Area(geom), "
                "ST_Contains(geom, 'SRID=3857;POINT (304800 152400)'), "
                "ST_Contains(geom, 'SRID=3857;POINT (1000000 500000)') FROM wm_ft"
            )
            assert r_wm_ft.ok, r_wm_ft.error_message
            assert r_wm_ft.rows[0][0] == pytest.approx(r_wm_ft.rows[0][1], rel=1e-3)
            assert 360_000.0 < r_wm_ft.rows[0][0] < 380_000.0
            assert r_wm_ft.rows[0][2] == 1
            assert r_wm_ft.rows[0][3] == 0

            r_wm_ln = sess.execute("SELECT geom_length_m, ST_Length(geom) FROM wm_ln")
            assert r_wm_ln.ok, r_wm_ln.error_message
            assert r_wm_ln.rows[0][0] == pytest.approx(304.8, rel=1e-2)
            assert r_wm_ln.rows[0][1] == pytest.approx(304.8, rel=1e-2)

    # Direct unit checks on `geojson_to_wkt`, `gpkg_wkb_to_wkt` (LE & BE `GP` header `srs_id`, `max_bytes`, invalid):
    pt_gj = {"type": "Point", "coordinates": [1000, 2000]}
    wkt_no_auth_ser = geojson_to_wkt(pt_gj, wkt_3857_ft_no_auth)
    assert wkt_no_auth_ser is not None and wkt_no_auth_ser.startswith("CRS=")
    assert geojson_to_wkt(pt_gj, wkt_3857_ft_no_auth, max_bytes=20) is None
    assert geojson_to_wkt(pt_gj, "CONTEXT_PROJ:EPSG:3857:0") == "POINT (1000 2000)"
    sq_10 = {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 0]]]}
    sq_1000 = {"type": "Polygon", "coordinates": [[[0, 0], [1000, 0], [1000, 1000], [0, 1000], [0, 0]]]}
    assert geojson_metrics(sq_10, crs_hint="CONTEXT_PROJ:EPSG:3857:0").area_m2 is None
    assert geojson_metrics(sq_1000, crs_hint="CONTEXT_PROJ:EPSG:3857:0.3048").area_m2 == pytest.approx(
        304.8 * 304.8, rel=1e-2
    )
    be_gp_27700 = b"GP\x00\x00" + struct.pack(">i", 27700) + struct.pack(">BIdd", 0, 1, 530000.0, 180000.0)
    assert gpkg_wkb_to_wkt(be_gp_27700, None) == "SRID=27700;POINT (530000 180000)"
    assert gpkg_wkb_to_wkt(_gpb_point(10.0, 20.0, -1), None) == "POINT (10 20)"

    # 2) PROJ linear definitions (`+proj=tmerc`/`+proj=utm` in ft/km) and `Mercator_1SP` (`|u=<scale>`):
    p_3909_ft = "EPSG:3909 +proj=tmerc +units=ft"
    p_3909_km = "EPSG:3909 +proj=tmerc +units=km"
    p_3909_def = "EPSG:3909 +proj=tmerc"
    assert _resolve_crs(p_3909_ft, None).canon == "EPSG:3909|m=0.3048"
    assert _resolve_crs(p_3909_km, None).canon == "EPSG:3909|m=1000"
    assert _resolve_crs(p_3909_def, None).canon == "EPSG:3909"
    assert not _same_crs(_resolve_crs(p_3909_ft, None), _resolve_crs(p_3909_km, None))
    assert not _same_crs(_resolve_crs(p_3909_ft, None), _resolve_crs("EPSG:3909", None))

    utm_ft = "+proj=utm +zone=34 +datum=WGS84 +units=ft"
    sq_100 = {"type": "Polygon", "coordinates": [[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]]}
    assert geojson_metrics(sq_100, crs_hint=utm_ft).area_m2 == pytest.approx(10_000.0 * 0.3048 * 0.3048)
    assert geojson_metrics(sq_100, crs_hint="+proj=geocent +units=m").area_m2 is None
    assert geojson_metrics(sq_100, crs_hint="EPSG:3395 +units=m").area_m2 is None
    assert _resolve_crs("+proj=longlat +units=ft", None).kind == "invalid"
    assert _resolve_crs("EPSG:4326 +units=ft", None).kind == "invalid"

    wkt_3395_m = (
        'PROJCS["WGS 84 / World Mercator",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_1SP"],UNIT["metre",1],AUTHORITY["EPSG","3395"]]'
    )
    wkt_3395_ft = (
        'PROJCS["WGS 84 / World Mercator (Feet)",GEOGCS["WGS 84"],'
        'PROJECTION["Mercator_1SP"],UNIT["Foot",0.3048],AUTHORITY["EPSG","3395"]]'
    )
    r3395_m = _resolve_crs(wkt_3395_m, None)
    r3395_ft = _resolve_crs(wkt_3395_ft, None)
    r3395_bare = _resolve_crs("EPSG:3395", None)
    assert (r3395_m.kind, r3395_m.canon, r3395_m.code) == ("unknown", "EPSG:3395|u=1", "EPSG:3395")
    assert (r3395_ft.kind, r3395_ft.canon, r3395_ft.code) == ("unknown", "EPSG:3395|u=0.3048", "EPSG:3395")
    assert (r3395_bare.kind, r3395_bare.canon, r3395_bare.code) == ("unknown", "EPSG:3395|unknown", "EPSG:3395")
    assert not _same_crs(r3395_m, r3395_ft)
    assert not _same_crs(r3395_ft, r3395_bare)
    assert _same_crs(_resolve_crs("EPSG:3395 +proj=merc", None, default_crs=wkt_3395_ft), r3395_ft)
    assert not _same_crs(_resolve_crs(wkt_3395_m, None, default_crs=wkt_3395_ft), r3395_ft)

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        poly_km = conn.execute(
            "SELECT ST_SetSRID('POLYGON ((0.9 1.9, 1.1 1.9, 1.1 2.1, 0.9 2.1, 0.9 1.9))', ?)", (p_3909_km,)
        ).fetchone()[0]
        pt_ft_match = conn.execute(
            "SELECT ST_Point(?, ?, ?)", (1000.0 / 0.3048, 2000.0 / 0.3048, p_3909_ft)
        ).fetchone()[0]
        assert conn.execute("SELECT ST_Contains(?, ?)", (poly_km, pt_ft_match)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Distance(?, ?)", (poly_km, pt_ft_match)).fetchone()[0] == pytest.approx(
            0.0, abs=1e-6
        )
        assert conn.execute("SELECT ST_Contains(?, 'SRID=3909;POINT (1 2)')", (poly_km,)).fetchone()[0] == 0
        assert conn.execute("SELECT ST_Contains(?, 'SRID=3909;POINT (1000 2000)')", (poly_km,)).fetchone()[0] == 1
        assert conn.execute("SELECT ST_Contains(?, 'SRID=999901;POINT (1 2)')", (poly_km,)).fetchone()[0] is None
        assert conn.execute(
            "SELECT ST_Area('POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))', ?)", (utm_ft,)
        ).fetchone()[0] == pytest.approx(10_000.0 * 0.3048 * 0.3048)
        assert conn.execute("SELECT ST_Area(?)", (_gpb_polygon(ring_ft, 27700),)).fetchone()[0] == pytest.approx(
            4_000_000.0
        )

        poly_3395_m = conn.execute(
            "SELECT ST_SetSRID('POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))', ?)", (wkt_3395_m,)
        ).fetchone()[0]
        assert conn.execute(
            "SELECT ST_Contains(?, ST_Point(50, 50, ?))", (poly_3395_m, wkt_3395_ft)
        ).fetchone()[0] is None
        assert conn.execute("SELECT ST_Contains(?, ST_Point(50, 50, ?))", (poly_3395_m, wkt_3395_m)).fetchone()[0] == 1

    # 3) Non-degree angular units (`radian`, `grad`) and non-Greenwich / custom-datum SRID-less `GEOGCS`:
    geog_rad = 'GEOGCS["WGS 84 (rad)",DATUM["WGS_1984"],PRIMEM["Greenwich",0],UNIT["radian",1.0]]'
    geog_rad_4326 = (
        'GEOGCS["WGS 84 (rad)",DATUM["WGS_1984"],PRIMEM["Greenwich",0],'
        'UNIT["radian",1.0],AUTHORITY["EPSG","4326"]]'
    )
    geog_paris_grad = (
        'GEOGCS["NTF (Paris)",DATUM["Nouvelle_Triangulation_Francaise_Paris"],'
        'PRIMEM["Paris",2.5969213],UNIT["grad",0.01570796326794897],AUTHORITY["EPSG","4807"]]'
    )
    geog_paris_deg = (
        'GEOGCS["NTF (Paris)",DATUM["Nouvelle_Triangulation_Francaise_Paris"],'
        'PRIMEM["Paris",2.33722917],UNIT["degree",0.0174532925199433]]'
    )
    geog_custom_deg = (
        'GEOGCS["Local Astro",DATUM["Local_Astro_Datum"],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]'
    )
    geog_arc_deg = 'GEOGCS["WGS 84",DATUM["WGS_1984"],UNIT["arc_degree",0.0174532925199433]]'

    for g_non_deg in (geog_rad, geog_rad_4326, geog_paris_grad, geog_paris_deg):
        rg = _resolve_crs(g_non_deg, (0.5, 0.5, 0.5, 0.5))
        assert rg.kind == "unknown" and not rg.geodesic_ok
        assert rg.code != "" and not _same_crs(rg, _resolve_crs("EPSG:4326", (0.5, 0.5, 0.5, 0.5)))

    rcust = _resolve_crs(geog_custom_deg, (21.43, 42.0, 21.43, 42.0))
    assert rcust.kind == "geographic" and rcust.code == geog_custom_deg
    assert _resolve_crs(geog_arc_deg, (21.43, 42.0, 21.43, 42.0)).canon == "EPSG:4326|deg"
    assert _resolve_crs('GEOGCS["BadLin",DATUM["D"],UNIT["metre",1]]', None).kind == "invalid"
    assert _resolve_crs('GEOGCS["BadDeg",DATUM["D"],UNIT["degree",1.0]]', None).kind == "invalid"

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        poly_rad = conn.execute(
            "SELECT ST_SetSRID('POLYGON ((0.3 0.7, 0.4 0.7, 0.4 0.8, 0.3 0.8, 0.3 0.7))', ?)", (geog_rad,)
        ).fetchone()[0]
        assert conn.execute("SELECT ST_Contains(?, 'SRID=4326;POINT (0.35 0.75)')", (poly_rad,)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Distance(?, 'SRID=4326;POINT (0.35 0.75)')", (poly_rad,)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Contains(?, ST_Point(0.35, 0.75, ?))", (poly_rad, geog_rad)).fetchone()[0] == 1

    # 4) README.md documents canonical CRS (code and unit) and unit precedence:
    readme_norm = " ".join((Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8").split())
    assert "canonical CRS (code and unit)" in readme_norm
    assert "overrides EPSG's default" in readme_norm


def test_c91_epsg_code_carries_epsg_unit_and_context_precedence() -> None:
    from genai_skopje.sql.spatial import _resolve_crs, _same_crs, register_spatial_functions

    wkt1_3909 = (
        'PROJCS["MGI 1901 / Zone 7",GEOGCS["MGI 1901",DATUM["MGI_1901",'
        'SPHEROID["Bessel 1841",6377397.155,299.1528128]],PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3909"]]'
    )
    wkt2_3909 = (
        'PROJCRS["MGI 1901 / Balkans zone 7",'
        'BASEGEOGCRS["MGI 1901",DATUM["MGI 1901",ELLIPSOID["Bessel 1841",6377397.155,299.1528128,'
        'LENGTHUNIT["metre",1,ID["EPSG",9001]]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],'
        'ID["EPSG",3906]],'
        'CONVERSION["Balkans zone 7",METHOD["Transverse Mercator",ID["EPSG",9807]]],'
        'CS[Cartesian,2],'
        'AXIS["northing (X)",north,ORDER[1],LENGTHUNIT["metre",1,ID["EPSG",9001]]],'
        'AXIS["easting (Y)",east,ORDER[2],LENGTHUNIT["metre",1,ID["EPSG",9001]]],'
        'ID["EPSG",3909]]'
    )
    wkt_3909_no_unit = 'PROJCS["MGI 1901 / Balkans zone 7",AUTHORITY["EPSG","3909"]]'
    wkt_3909_ft = (
        'PROJCS["MGI 1901 / Zone 7 (Feet)",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["Foot",0.3048],AUTHORITY["EPSG","3909"]]'
    )
    poly_bare = "POLYGON ((536000 4648000, 538000 4648000, 538000 4650000, 536000 4650000, 536000 4648000))"

    # 1) Verified bare EPSG codes carry EPSG's unit definition (3909 -> m, 3906 -> deg; 2263/4807/4978 -> unknown):
    for m_form in ("EPSG:3909", 3909, "urn:ogc:def:crs:EPSG::3909", wkt_3909_no_unit, wkt1_3909, wkt2_3909):
        rm = _resolve_crs(m_form, None)
        assert (rm.kind, rm.canon, rm.scale) == ("projected", "EPSG:3909", 1.0)
        assert _same_crs(rm, _resolve_crs("EPSG:3909", None))

    assert _resolve_crs("EPSG:3906", (21.43, 42.0, 21.43, 42.0)).canon == "EPSG:3906|deg"
    assert _resolve_crs("EPSG:2263", None).kind == "unknown"
    assert _resolve_crs("EPSG:4807", (2.5, 54.0, 2.5, 54.0)).kind == "unknown"
    assert _resolve_crs("EPSG:4978", (10.0, 10.0, 10.0, 10.0)).kind == "unknown"
    assert _resolve_crs("+proj=merc +units=ft", None).kind == "unknown"

    # 2) WKT 3909 in metres vs `SRID=3909` agrees across ST_Contains, ST_Intersects, ST_Distance, ST_DWithin
    #    both WITHOUT context (`default_crs=None`) and WITH metric context:
    for def_crs in (None, "EPSG:3909", "CONTEXT_PROJ:EPSG:3909:1.0", wkt2_3909):
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn, default_crs=def_crs)
            assert conn.execute(
                "SELECT ST_Area('POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))', '+proj=merc +units=ft')"
            ).fetchone()[0] is None
            assert conn.execute(
                "SELECT ST_Area('SRID=2263;POLYGON ((0 0, 3937 0, 3937 3937, 0 3937, 0 0))')"
            ).fetchone()[0] is None
            for wkt_m in (wkt1_3909, wkt2_3909):
                poly_wkt = conn.execute("SELECT ST_SetSRID(?, ?)", (poly_bare, wkt_m)).fetchone()[0]
                for pt_in_expr in (
                    "'SRID=3909;POINT (537000 4649000)'",
                    "ST_Point(537000, 4649000, 'EPSG:3909')",
                    "ST_Point(537000, 4649000, 3909)",
                ):
                    row_in = conn.execute(
                        f"SELECT ST_Contains(?, {pt_in_expr}), ST_Intersects(?, {pt_in_expr}), "
                        f"ST_Distance(?, {pt_in_expr}), ST_DWithin(?, {pt_in_expr}, 10.0)",
                        (poly_wkt, poly_wkt, poly_wkt, poly_wkt),
                    ).fetchone()
                    assert row_in == (1, 1, pytest.approx(0.0, abs=1e-6), 1)
                for pt_out_expr in (
                    "'SRID=3909;POINT (539000 4649000)'",
                    "ST_Point(539000, 4649000, 'EPSG:3909')",
                ):
                    row_out = conn.execute(
                        f"SELECT ST_Contains(?, {pt_out_expr}), ST_Intersects(?, {pt_out_expr}), "
                        f"ST_Distance(?, {pt_out_expr}), ST_DWithin(?, {pt_out_expr}, 10.0)",
                        (poly_wkt, poly_wkt, poly_wkt, poly_wkt),
                    ).fetchone()
                    assert row_out == (0, 0, pytest.approx(1000.0, abs=1e-6), 0)

    # 3) Precedence: explicit context unit (`CONTEXT_PROJ:EPSG:3909:0.3048`) overrides EPSG's default on unitless
    #    `SRID=3909`, while explicit `wkt1_3909` (`UNIT["metre",1]`) keeps metres and scales consistently:
    with closing(sqlite3.connect(":memory:")) as conn_ft:
        register_spatial_functions(conn_ft, default_crs="CONTEXT_PROJ:EPSG:3909:0.3048")
        poly_m = conn_ft.execute(
            "SELECT ST_SetSRID('POLYGON ((304700 152300, 304900 152300, 304900 152500, "
            "304700 152500, 304700 152300))', ?)",
            (wkt1_3909,),
        ).fetchone()[0]
        assert conn_ft.execute("SELECT ST_Area(?)", (poly_m,)).fetchone()[0] == pytest.approx(40_000.0)
        assert conn_ft.execute(
            "SELECT ST_Area('SRID=3909;POLYGON ((0 0, 1000 0, 1000 1000, 0 1000, 0 0))')"
        ).fetchone()[0] == pytest.approx(1_000_000.0 * 0.3048 * 0.3048)
        row_scaled = conn_ft.execute(
            "SELECT ST_Contains(?, 'SRID=3909;POINT (1000000 500000)'), "
            "ST_Intersects(?, 'SRID=3909;POINT (1000000 500000)'), "
            "ST_Distance(?, 'SRID=3909;POINT (1000000 500000)'), "
            "ST_DWithin(?, 'SRID=3909;POINT (1000000 500000)', 10.0)",
            (poly_m, poly_m, poly_m, poly_m),
        ).fetchone()
        assert row_scaled == (1, 1, pytest.approx(0.0, abs=1e-6), 1)
        row_raw_mismatch = conn_ft.execute(
            "SELECT ST_Contains(?, 'SRID=3909;POINT (304800 152400)'), "
            "ST_Intersects(?, 'SRID=3909;POINT (304800 152400)'), "
            "ST_Distance(?, 'SRID=3909;POINT (304800 152400)'), "
            "ST_DWithin(?, 'SRID=3909;POINT (304800 152400)', 10.0)",
            (poly_m, poly_m, poly_m, poly_m),
        ).fetchone()
        assert (row_raw_mismatch[0], row_raw_mismatch[1], row_raw_mismatch[3]) == (0, 0, 0)
        assert row_raw_mismatch[2] > 200_000.0
        assert not _same_crs(_resolve_crs(wkt_3909_ft, None), _resolve_crs("EPSG:3909", None))


def test_c92_unlisted_bare_codes_stay_unknown_while_explicit_projcs_wkt_wins() -> None:
    import genai_skopje.sql.spatial as sp_mod
    from genai_skopje.sql.spatial import ResolvedCrs, _resolve_crs, register_spatial_functions

    assert not hasattr(sp_mod, "_EPSG_GEOG_DEG_CODES")
    assert not hasattr(sp_mod, "_EPSG_PROJ_SCALES")

    wkt_4839 = (
        'PROJCS["ETRS89 / LCC Germany (N-E)",GEOGCS["ETRS89",DATUM["European_Terrestrial_Reference_System_1989"],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
        'PROJECTION["Lambert_Conformal_Conic_2SP"],UNIT["metre",1],AUTHORITY["EPSG","4839"]]'
    )
    wkt_4547 = (
        'PROJCS["CGCS2000 / 3-degree Gauss-Kruger CM 114E",GEOGCS["China Geodetic Coordinate System 2000"],'
        'PROJECTION["Transverse_Mercator"],UNIT["metre",1],AUTHORITY["EPSG","4547"]]'
    )

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        for code, wkt_p in ((4839, wkt_4839), (4547, wkt_4547)):
            assert _resolve_crs(f"EPSG:{code}", (500000.0, 5600000.0, 500000.0, 5600000.0)) == ResolvedCrs(
                "unknown", f"EPSG:{code}|unknown", 1.0, False
            )
            assert _resolve_crs(wkt_p, (500000.0, 5600000.0, 500000.0, 5600000.0)) == ResolvedCrs(
                "projected", f"EPSG:{code}", 1.0, False
            )
            box_500 = "POLYGON ((500000 5600000, 500010 5600000, 500010 5600010, 500000 5600010, 500000 5600000))"
            p_srid = f"SRID={code};{box_500}"
            p_wkt = conn.execute("SELECT ST_SetSRID(?, ?)", (box_500, wkt_p)).fetchone()[0]
            assert conn.execute("SELECT ST_Area(?)", (p_srid,)).fetchone()[0] is None
            assert conn.execute("SELECT ST_Area(?)", (p_wkt,)).fetchone()[0] == pytest.approx(100.0)

    for unlisted in ("EPSG:4938", "EPSG:4479", "EPSG:4891", "EPSG:4328", "EPSG:4490"):
        r_unk = _resolve_crs(unlisted, (10.0, 10.0, 10.0, 10.0))
        assert (r_unk.kind, r_unk.canon) == ("unknown", f"{unlisted}|unknown")

    # Unrecognized SRID inheriting a geographic `default_crs` outside lon/lat bounds resolves to `invalid`:
    unk_geog_ctx = 'EPSG:999902 GEOGCS["Custom",DATUM["D"],PRIMEM["G",0],UNIT["degree",0.0174532925199433]]'
    assert _resolve_crs(
        "EPSG:999902", (500010.0, 200010.0, 500010.0, 200010.0), default_crs=unk_geog_ctx
    ) == ResolvedCrs("invalid", "", 1.0, False)


def test_c101_verified_epsg_toml_list_wkt_precedence_and_unlisted_null() -> None:
    import tomllib
    from genai_skopje.sql.spatial import ResolvedCrs, _resolve_crs, _same_crs, register_spatial_functions

    # 1) Verified list lives in `src/genai_skopje/sql/epsg_crs.toml` with explicit entries (zero ranges in code):
    toml_path = Path(__file__).resolve().parents[2] / "src" / "genai_skopje" / "sql" / "epsg_crs.toml"
    assert toml_path.is_file(), "Missing src/genai_skopje/sql/epsg_crs.toml"
    toml_doc = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    crs_tbl = toml_doc["crs"]
    required_codes = {
        "OGC:CRS84", "EPSG:3906", "EPSG:3907", "EPSG:3908", "EPSG:3909", "EPSG:3910",
        "EPSG:6316", "EPSG:6204", "EPSG:4326", "EPSG:4258", "EPSG:4999", "EPSG:4979",
        "EPSG:3857", "EPSG:27700",
        *(f"EPSG:{c}" for c in range(32601, 32661)),
        *(f"EPSG:{c}" for c in range(32701, 32761)),
        *(f"EPSG:{c}" for c in range(25828, 25839)),
    }
    assert required_codes.issubset(crs_tbl.keys())
    for k_code, meta in crs_tbl.items():
        assert meta["unit"] in ("metre", "degree"), f"Unexpected unit on {k_code}: {meta}"
        assert isinstance(meta.get("name"), str) and meta["name"].strip(), f"Missing EPSG name on {k_code}"

    # 2) WKT vs bare code (`SRID=`, `EPSG:`, integer) across Contains, Intersects, Distance, DWithin, Area
    #    for verified codes beyond 3909 and 4999 (`32634`, `6316`, `6204`, `4258`, `4979`):
    wkt_32634 = (
        'PROJCS["WGS 84 / UTM zone 34N",GEOGCS["WGS 84"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","32634"]]'
    )
    wkt_6316 = (
        'PROJCS["MGI 1901 / Balkans zone 7",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","6316"]]'
    )
    wkt_6204 = (
        'PROJCS["Macedonia State Coordinate System",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","6204"]]'
    )
    wkt_4258 = (
        'GEOGCS["ETRS89",DATUM["European_Terrestrial_Reference_System_1989"],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4258"]]'
    )
    wkt_4979 = (
        'GEOGCRS["WGS 84",DATUM["World Geodetic System 1984"],CS[ellipsoidal,3],'
        'AXIS["lat",north,ANGLEUNIT["degree",0.0174532925199433]],ID["EPSG",4979]]'
    )

    proj_checks = (
        (
            32634,
            wkt_32634,
            "POLYGON ((535000 4648000, 536000 4648000, 536000 4649000, 535000 4649000, 535000 4648000))",
            (535500.0, 4648500.0),
            (537000.0, 4648500.0),
        ),
        (
            6316,
            wkt_6316,
            "POLYGON ((7535000 4650000, 7536000 4650000, 7536000 4651000, 7535000 4651000, 7535000 4650000))",
            (7535500.0, 4650500.0),
            (7537000.0, 4650500.0),
        ),
        (
            6204,
            wkt_6204,
            "POLYGON ((535000 4648000, 536000 4648000, 536000 4649000, 535000 4649000, 535000 4648000))",
            (535500.0, 4648500.0),
            (537000.0, 4648500.0),
        ),
    )
    geog_checks = (
        (4258, wkt_4258),
        (4979, wkt_4979),
    )

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        for code, wkt_def, box_b, p_in, p_out in proj_checks:
            assert _same_crs(_resolve_crs(wkt_def, None), _resolve_crs(f"EPSG:{code}", None))
            poly_w = conn.execute("SELECT ST_SetSRID(?, ?)", (box_b, wkt_def)).fetchone()[0]
            assert conn.execute(f"SELECT ST_Area('SRID={code};{box_b}')").fetchone()[0] == pytest.approx(1_000_000.0)
            pt_made = conn.execute("SELECT ST_Point(?, ?, ?)", (*p_in, code)).fetchone()[0]
            for pt_in_c in (f"SRID={code};POINT ({p_in[0]} {p_in[1]})", pt_made):
                assert conn.execute("SELECT ST_Contains(?, ?)", (poly_w, pt_in_c)).fetchone()[0] == 1
                assert conn.execute("SELECT ST_Intersects(?, ?)", (poly_w, pt_in_c)).fetchone()[0] == 1
                dist_in = conn.execute("SELECT ST_Distance(?, ?)", (poly_w, pt_in_c)).fetchone()[0]
                assert dist_in == pytest.approx(0.0, abs=1e-6)
                assert conn.execute("SELECT ST_DWithin(?, ?, 10.0)", (poly_w, pt_in_c)).fetchone()[0] == 1
            assert conn.execute("SELECT ST_PointInPolygon(?, ?, ?, ?)", (*p_in, poly_w, code)).fetchone()[0] == 1
            pt_out_s = f"SRID={code};POINT ({p_out[0]} {p_out[1]})"
            assert conn.execute("SELECT ST_Contains(?, ?)", (poly_w, pt_out_s)).fetchone()[0] == 0
            assert conn.execute("SELECT ST_Distance(?, ?)", (poly_w, pt_out_s)).fetchone()[0] == pytest.approx(1000.0)
            assert conn.execute("SELECT ST_DWithin(?, ?, 10.0)", (poly_w, pt_out_s)).fetchone()[0] == 0

        geog_box = "POLYGON ((21.40 41.98, 21.46 41.98, 21.46 42.02, 21.40 42.02, 21.40 41.98))"
        ll_bbox = (21.43, 42.0, 21.43, 42.0)
        for g_code, g_wkt in geog_checks:
            assert _same_crs(_resolve_crs(g_wkt, ll_bbox), _resolve_crs(f"EPSG:{g_code}", ll_bbox))
            poly_gw = conn.execute("SELECT ST_SetSRID(?, ?)", (geog_box, g_wkt)).fetchone()[0]
            pt_gs = f"SRID={g_code};POINT (21.43 42.00)"
            pt_go = f"SRID={g_code};POINT (21.60 42.20)"
            assert conn.execute("SELECT ST_Contains(?, ?)", (poly_gw, pt_gs)).fetchone()[0] == 1
            assert conn.execute("SELECT ST_Intersects(?, ?)", (poly_gw, pt_gs)).fetchone()[0] == 1
            dist_g = conn.execute("SELECT ST_Distance(?, ?)", (poly_gw, pt_gs)).fetchone()[0]
            assert dist_g == pytest.approx(0.0, abs=1e-6)
            assert conn.execute("SELECT ST_DWithin(?, ?, 10.0)", (poly_gw, pt_gs)).fetchone()[0] == 1
            assert conn.execute("SELECT ST_Contains(?, ?)", (poly_gw, pt_go)).fetchone()[0] == 0
            assert conn.execute("SELECT ST_Distance(?, ?)", (poly_gw, pt_go)).fetchone()[0] > 15_000.0

        # 3) Degree codes (`4326`, `4999`) NEVER return raw degrees as metres (`1.0`):
        for deg_code in (4326, 4999):
            deg_sq = f"SRID={deg_code};POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))"
            area_deg = conn.execute("SELECT ST_Area(?)", (deg_sq,)).fetchone()[0]
            dist_deg = conn.execute(
                f"SELECT ST_Distance('SRID={deg_code};POINT (21 42)', 'SRID={deg_code};POINT (22 42)')"
            ).fetchone()[0]
            assert area_deg is not None and area_deg > 8.0e9
            assert dist_deg is not None and 80_000.0 < dist_deg < 90_000.0
            oob_poly = f"SRID={deg_code};POLYGON ((500 200, 501 200, 501 201, 500 200))"
            assert conn.execute("SELECT ST_Area(?)", (oob_poly,)).fetchone()[0] is None

        # 4) Bare code outside the verified list (`4483`, `4555`, `4911`) returns NULL for metric, planar on same canon:
        assert conn.execute(
            "SELECT ST_Distance('SRID=4483;POINT (-100 20)', 'SRID=4483;POINT (-99 20)')"
        ).fetchone()[0] is None
        assert conn.execute(
            "SELECT ST_DWithin('SRID=4483;POINT (-100 20)', 'SRID=4483;POINT (-99 20)', 500000.0)"
        ).fetchone()[0] is None
        assert conn.execute(
            "SELECT ST_Area('SRID=4483;POLYGON ((-100 20, -99 20, -99 21, -100 21, -100 20))')"
        ).fetchone()[0] is None
        assert conn.execute(
            "SELECT ST_Contains('SRID=4483;POLYGON ((-101 19, -98 19, -98 22, -101 22, -101 19))', "
            "'SRID=4483;POINT (-100 20)')"
        ).fetchone()[0] == 1
        for unl in ("EPSG:4048", "EPSG:4483", "EPSG:4555", "EPSG:4911"):
            assert _resolve_crs(unl, (10.0, 10.0, 10.0, 10.0)) == ResolvedCrs("unknown", f"{unl}|unknown", 1.0, False)

        # 5) Full `PROJCS`/`GEOGCS` WKT for codes outside list (`4048`, `4483`) AND overriding verified list (`4999`):
        wkt_4048 = (
            'PROJCS["RGRDC 2005 / Congo TM zone 12",GEOGCS["RGRDC 2005",DATUM["Reseau_Geodesique_RDC_2005"],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
            'PROJECTION["Transverse_Mercator"],UNIT["metre",1],AUTHORITY["EPSG","4048"]]'
        )
        assert _resolve_crs(wkt_4048, None) == ResolvedCrs("projected", "EPSG:4048", 1.0, False)
        poly_4048 = conn.execute(
            "SELECT ST_SetSRID('POLYGON ((500000 9500000, 500010 9500000, "
            "500010 9500010, 500000 9500010, 500000 9500000))', ?)",
            (wkt_4048,),
        ).fetchone()[0]
        assert conn.execute("SELECT ST_Area(?)", (poly_4048,)).fetchone()[0] == pytest.approx(100.0)
        assert conn.execute(
            "SELECT ST_Contains(?, ST_Point(500005, 9500005, ?))", (poly_4048, wkt_4048)
        ).fetchone()[0] == 1
        assert conn.execute(
            "SELECT ST_Distance(?, ST_Point(500020, 9500005, ?))", (poly_4048, wkt_4048)
        ).fetchone()[0] == pytest.approx(10.0)
        assert conn.execute(
            "SELECT ST_DWithin(?, ST_Point(500020, 9500005, ?), 15.0)", (poly_4048, wkt_4048)
        ).fetchone()[0] == 1

        wkt_4483_geog = (
            'GEOGCS["Mexico ITRF92",DATUM["Mexico_ITRF92"],'
            'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4483"]]'
        )
        dist_4483_wkt = conn.execute(
            "SELECT ST_Distance(ST_Point(-100, 20, ?), ST_Point(-99, 20, ?))",
            (wkt_4483_geog, wkt_4483_geog),
        ).fetchone()[0]
        assert dist_4483_wkt is not None and 100_000.0 < dist_4483_wkt < 110_000.0

        wkt_4999_proj_ft = (
            'PROJCS["Custom 4999 Feet",GEOGCS["D"],PROJECTION["Transverse_Mercator"],'
            'UNIT["Foot",0.3048],AUTHORITY["EPSG","4999"]]'
        )
        assert _resolve_crs(wkt_4999_proj_ft, None) == ResolvedCrs(
            "projected", "EPSG:4999|m=0.3048", 0.3048, False
        )
        assert _resolve_crs("EPSG:4326 +units=ft", (10.0, 10.0, 10.0, 10.0)).kind == "invalid"
        assert _resolve_crs('PROJCS["BadGeogNoUnit",AUTHORITY["EPSG","4326"]]', None).kind == "unknown"

    # 6) README.md explicitly documents `unit \`unknown\` for codes not in the verified list`:
    readme_norm = " ".join((Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8").split())
    assert "unit `unknown` for codes not in the verified list" in readme_norm


def test_c111_epsg_toml_comments_and_de_facto_900913_note() -> None:
    from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE

    toml_path = Path(__file__).resolve().parents[2] / "src" / "genai_skopje" / "sql" / "epsg_crs.toml"
    toml_lines = toml_path.read_text(encoding="utf-8").splitlines()
    accepted_extra = ("31277", "4269", "4277", "900913", "3785", "2154", "3035", "3067")
    for extra_code in accepted_extra:
        assert f"EPSG:{extra_code}" in VERIFIED_CRS_TABLE
        comment_hits = [ln for ln in toml_lines if ln.startswith("#") and f"EPSG:{extra_code}" in ln]
        assert comment_hits, f"Missing comment line for EPSG:{extra_code}"
        assert any(u in comment_hits[0].lower() for u in ("metre", "degree"))
    c900913 = [ln for ln in toml_lines if ln.startswith("#") and "EPSG:900913" in ln][0].lower()
    assert "de facto" in c900913 and "not an official epsg" in c900913


def test_c111_gml_tools_and_sql_share_verified_crs_table() -> None:
    import genai_skopje.sql.geometry as sg_mod
    import genai_skopje.tools.geometry as tg_mod
    from genai_skopje.locators import Key
    from genai_skopje.readers.gml import normalize_srs
    from genai_skopje.sql.spatial import register_spatial_functions
    from genai_skopje.tools.contract import (
        Cited,
        Geometry,
        LookupResult,
        OperationResult,
        OperationStep,
        Subject,
        ToolError,
        Value,
    )
    from genai_skopje.tools.geometry import geometry_executors

    for hidden_attr in ("_GEOG_EPSG_CODES", "_WEBMERC_EPSG_CODES", "_WORLD_MERC_EPSG_CODES"):
        assert not hasattr(sg_mod, hidden_attr), f"Hidden list {hidden_attr} must be removed from sql.geometry"
    for hidden_tg in ("_METRIC_EPSG", "_WGS84_CRS"):
        assert not hasattr(tg_mod, hidden_tg), f"Hidden list {hidden_tg} must be removed from tools.geometry"

    assert normalize_srs("urn:ogc:def:crs:EPSG::3906") == ("EPSG:3906", True)
    assert normalize_srs("urn:ogc:def:crs:EPSG::6316") == ("EPSG:6316", False)
    assert normalize_srs("urn:ogc:def:crs:EPSG::28992") == ("EPSG:28992", False)

    executors = geometry_executors(load_tool_settings())
    sq_coords = (((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0), (0.0, 0.0)),)
    sq_wkt = "POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))"

    def _tool_area(coords: tuple, crs_str: str) -> OperationResult | ToolError:
        cited = Cited("S1", Key("id", "1"), "Polygon")
        geom_obj = Geometry("Polygon", coords, crs_str)
        val = Value("geometry", None, "Polygon", "", Subject("S1", row="id=1"), cited, geom_obj)
        return executors["area"](OperationStep("g", "area", ("q:1",), "m2"), (LookupResult("q:1", (val,)),), "stored")

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn)
        for unl_code in (28992, 3879, 4483, 2263):
            crs_u = f"EPSG:{unl_code}"
            assert _tool_area(sq_coords, crs_u) == ToolError("unsupported_crs", 0, "args", crs_u)
            assert conn.execute(f"SELECT ST_Area('SRID={unl_code};{sq_wkt}')").fetchone()[0] is None
        for proj_code in (3909, 31277, 6316, 6204, 32634, 2154, 3035, 3067, 27700):
            t_res = _tool_area(sq_coords, f"EPSG:{proj_code}")
            s_val = conn.execute(f"SELECT ST_Area('SRID={proj_code};{sq_wkt}')").fetchone()[0]
            assert isinstance(t_res, OperationResult)
            assert t_res.value == pytest.approx(10_000.0) and s_val == pytest.approx(10_000.0)


def test_c111_prose_context_unit_conflict_is_rejected_with_mark(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import extract_context_crs, inspect_context_crs
    from genai_skopje.sql.spatial import SpatialCache, register_spatial_functions

    for g_code in (3906, 4979, 4258, 4326):
        ctx_text = f"Coordinates are in EPSG:{g_code} metres"
        dec = inspect_context_crs(ctx_text)
        assert dec.crs is None and dec.rejected_mark == f"epsg_{g_code}_unit_conflict"
        marks: list[str] = []
        assert extract_context_crs(ctx_text, marks_out=marks) is None
        assert marks == [f"epsg_{g_code}_unit_conflict"]

        for sess_ctx in (ctx_text, f"CONTEXT_PROJ:EPSG:{g_code}:1.0"):
            sp_cache = SpatialCache()
            with closing(sqlite3.connect(":memory:")) as conn_g:
                register_spatial_functions(conn_g, default_crs=sess_ctx, cache=sp_cache)
                assert f"epsg_{g_code}_unit_conflict" in sp_cache.marks
                poly_1deg = f"SRID={g_code};POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))"
                area_g = conn_g.execute("SELECT ST_Area(?)", (poly_1deg,)).fetchone()[0]
                dist_g = conn_g.execute(
                    f"SELECT ST_Distance('SRID={g_code};POINT (21 42)', 'SRID={g_code};POINT (22 42)')"
                ).fetchone()[0]
                assert area_g is not None and area_g > 8.0e9
                assert dist_g is not None and 80_000.0 < dist_g < 90_000.0

    for p_code, bad_txt in (
        (32634, "EPSG:32634 in degrees"),
        (3857, "Uses EPSG:3857 degrees."),
        (32634, "EPSG:32634 rad"),
    ):
        dec_p = inspect_context_crs(bad_txt)
        assert dec_p.crs is None and dec_p.rejected_mark == f"epsg_{p_code}_unit_conflict"

    data_dir = tmp_path / "data_ctx"
    s_csv = _make_source(data_dir, "pts.csv", b'id,wkt\n1,"SRID=3906;POINT (21 42)"\n', "S_CTX_3906")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        m_csv = store.materialize(s_csv)
        with SqlSession(
            [("S1", m_csv)], spatial_functions=True, default_crs="Coordinates are in EPSG:3906 metres"
        ) as sess:
            assert sess.crs_marks == ("epsg_3906_unit_conflict",)
            r_area = sess.execute("SELECT ST_Area('SRID=3906;POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))')")
            assert r_area.ok and r_area.rows[0][0] > 8.0e9
        with SqlSession([("S1", m_csv)], spatial_functions=True, default_crs="EPSG:32634 in degrees") as sess2:
            assert sess2.crs_marks == ("epsg_32634_unit_conflict",)
            r_u = sess2.execute(
                "SELECT ST_Area('SRID=32634;POLYGON ((535000 4648000, 536000 4648000, "
                "536000 4649000, 535000 4649000, 535000 4648000))')"
            )
            assert r_u.ok and r_u.rows[0][0] == pytest.approx(1_000_000.0)

    assert extract_context_crs("Uses EPSG:3906 degrees.") == ("EPSG:3906", "EPSG:3906")
    assert extract_context_crs("EPSG:27700 in feet") == ("CONTEXT_PROJ:EPSG:27700:0.3048", "EPSG:27700")
    assert extract_context_crs("EPSG:3857 in feet") == ("CONTEXT_PROJ:EPSG:3857:0.3048", "EPSG:3857")
    assert extract_context_crs("EPSG:3909 in km") == ("CONTEXT_PROJ:EPSG:3909:1000.0", "EPSG:3909")


def test_c111_epsg_crs_loader_validates_entries_and_fails_loudly(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import VerifiedCrs, load_epsg_crs_table

    with pytest.raises(FileNotFoundError, match="missing_crs.toml"):
        load_epsg_crs_table(tmp_path / "missing_crs.toml")

    corrupt_toml = tmp_path / "corrupt.toml"
    corrupt_toml.write_text("[crs\nbroken = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed verified CRS table"):
        load_epsg_crs_table(corrupt_toml)

    wm_base = '"EPSG:3857" = { kind = "web_mercator", unit = "metre", name = "WGS 84 / Pseudo-Mercator" }\n'
    bad_cases = (
        ('[crs]\n"EPSG:3906" = { kind = "geographic", unit = "metre", name = "MGI 1901" }\n', "EPSG:3906"),
        ('[crs]\n"EPSG:32634" = { kind = "projected", unit = "degree", name = "WGS 84 / UTM 34N" }\n', "EPSG:32634"),
        ('[crs]\n"EPSG:3857" = { kind = "web_mercator", unit = "degree", name = "Pseudo-Mercator" }\n', "EPSG:3857"),
        ('[crs]\n"EPSG:4978" = { kind = "geocentric", unit = "metre", name = "WGS 84 ECEF" }\n', "EPSG:4978"),
        ('[crs]\n"EPSG:4326" = "not_a_table"\n', "EPSG:4326"),
        ('[crs]\n"EPSG:4326" = { kind = "geographic", unit = "degree", name = "   " }\n', "EPSG:4326"),
        (
            '[crs]\n"EPSG:27700" = { kind = "projected", unit = "metre", geodesic_ok = true, name = "BNG" }\n',
            "EPSG:27700",
        ),
        ("[other]\nx = 1\n", "crs"),
        (
            f'[crs]\n{wm_base}"OGC:CRS84" = {{ kind = "geographic", unit = "degree", '
            'canon = "EPSG:999999", name = "CRS84" }\n',
            "EPSG:999999",
        ),
        (
            f'[crs]\n{wm_base}"OGC:CRS84" = {{ kind = "geographic", unit = "degree", '
            'canon = "EPSG:3857", name = "CRS84" }\n',
            "EPSG:3857",
        ),
        (
            f'[crs]\n{wm_base}"OGC:CRS84" = {{ kind = "geographic", unit = "degree", canon = "  ", name = "CRS84" }}\n',
            "OGC:CRS84",
        ),
        (
            '[crs]\n"CUSTOM:900913" = { kind = "web_mercator", unit = "metre", name = "Bad WM" }\n',
            "CUSTOM:900913",
        ),
        (
            f'[crs]\n{wm_base}"EPSG:3067" = {{ kind = "projected", unit = "metre", '
            'utm_zone = 99, name = "TM35FIN" }\n',
            "EPSG:3067",
        ),
        (
            '[crs]\n"EPSG:4326" = { kind = "geographic", unit = "degree", name = "WGS 84" }\n',
            "web_mercator",
        ),
    )
    for idx_b, (bad_body, expected_substr) in enumerate(bad_cases):
        p_bad = tmp_path / f"bad_{idx_b}.toml"
        p_bad.write_text(bad_body, encoding="utf-8")
        with pytest.raises(ValueError, match=expected_substr):
            load_epsg_crs_table(p_bad)

    # `_WM_CODES_PAT` / `_build_web_mercator_re` escapes regex metacharacters (`re.escape`):
    from genai_skopje.sql.geometry import _build_web_mercator_re

    wm_dot = _build_web_mercator_re(
        {"EPSG:3857.1": VerifiedCrs("EPSG:3857.1", "web_mercator", "metre", "EPSG:3857.1", 1.0, False, "Dot WM")}
    )
    assert wm_dot.search("EPSG:3857.1") is not None
    assert wm_dot.search("EPSG:3857X1") is None


def test_c111_conflicting_projcs_4326_vs_srid_4326_returns_null() -> None:
    from genai_skopje.sql.spatial import register_spatial_functions

    wkt_4326_ft = 'PROJCS["BadGeog",PROJECTION["Transverse_Mercator"],UNIT["Foot",0.3048],AUTHORITY["EPSG","4326"]]'
    with closing(sqlite3.connect(":memory:")) as conn_c81:
        register_spatial_functions(conn_c81)
        poly_4326_ft = conn_c81.execute(
            "SELECT ST_SetSRID('POLYGON ((20 40, 22 40, 22 43, 20 43, 20 40))', ?)", (wkt_4326_ft,)
        ).fetchone()[0]
        row_c81 = conn_c81.execute(
            "SELECT ST_Contains(?, 'SRID=4326;POINT (21 42)'), "
            "ST_Intersects(?, 'SRID=4326;POINT (21 42)'), "
            "ST_PointInPolygon(21.0, 42.0, ?, 4326), "
            "ST_Distance(?, 'SRID=4326;POINT (21 42)'), "
            "ST_DWithin(?, 'SRID=4326;POINT (21 42)', 100000.0)",
            (poly_4326_ft, poly_4326_ft, poly_4326_ft, poly_4326_ft, poly_4326_ft),
        ).fetchone()
        assert row_c81 == (None, None, None, None, None)


def test_c111_store_code_fingerprint_tracks_epsg_crs_toml(tmp_path: Path) -> None:
    from genai_skopje.sql.store import _compute_code_fingerprint

    fake_pkg = tmp_path / "fake_pkg"
    (fake_pkg / "sql").mkdir(parents=True)
    (fake_pkg / "answering").mkdir(parents=True)
    (fake_pkg / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (fake_pkg / "sql" / "epsg_crs.toml").write_text('[crs]\n"EPSG:4326" = { kind = "geographic" }\n', encoding="utf-8")
    (fake_pkg / "answering" / "settings.toml").write_text("max_calls = 5\n", encoding="utf-8")
    fp0 = _compute_code_fingerprint(pkg_root=fake_pkg)
    (fake_pkg / "answering" / "settings.toml").write_text("max_calls = 10\n", encoding="utf-8")
    assert _compute_code_fingerprint(pkg_root=fake_pkg) == fp0
    (fake_pkg / "sql" / "epsg_crs.toml").write_text('[crs]\n"EPSG:3906" = { kind = "geographic" }\n', encoding="utf-8")
    assert _compute_code_fingerprint(pkg_root=fake_pkg) != fp0


def test_c121_wkt_context_kind_conflict_guard_and_mark(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import extract_context_crs, inspect_context_crs
    from genai_skopje.sql.spatial import (
        SpatialCache,
        _align_for_metric,
        _geodesic_distance,
        _measure_single,
        _parse_geom_text,
        _planar_distance,
        _resolve_crs,
        register_spatial_functions,
    )

    ll_bbox = (21.0, 41.0, 22.0, 42.0)
    for g_code in (3906, 4979, 4258):
        wkt_proj_conflict = (
            f'PROJCS["Bogus Projected {g_code}",GEOGCS["Base",DATUM["D",SPHEROID["S",6378137,298.257223563]],'
            f'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
            f'PROJECTION["Transverse_Mercator"],UNIT["metre",1],AUTHORITY["EPSG","{g_code}"]]'
        )
        # 1) Direct `_resolve_crs` / `_measure_single` / `_align_for_metric` exercises `kind_conflict`
        #    at `spatial.py:954-963` even when `default_crs` is passed directly without `_normalize_default_crs`:
        res_direct = _resolve_crs(f"EPSG:{g_code}", ll_bbox, default_crs=wkt_proj_conflict)
        assert res_direct.kind == "geographic" and res_direct.canon == f"EPSG:{g_code}|deg"
        poly_parsed = _parse_geom_text(f"SRID={g_code};POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))")
        pt1_parsed = _parse_geom_text(f"SRID={g_code};POINT (21 42)")
        pt2_parsed = _parse_geom_text(f"SRID={g_code};POINT (22 42)")
        assert poly_parsed is not None and pt1_parsed is not None and pt2_parsed is not None
        direct_area = _measure_single(poly_parsed, "area", default_crs=wkt_proj_conflict)
        aligned = _align_for_metric(pt1_parsed, pt2_parsed, default_crs=wkt_proj_conflict)
        assert aligned is not None
        direct_dist = (
            _planar_distance(aligned[0], aligned[1])
            if aligned[2] == "planar"
            else _geodesic_distance(aligned[0], aligned[1])
        )
        assert direct_area is not None and direct_area != pytest.approx(1.0) and direct_area > 8.0e9
        assert direct_dist != pytest.approx(1.0) and 80_000.0 < direct_dist < 90_000.0

        # 2) WKT-specific rejection mark recorded by `inspect_context_crs`, `extract_context_crs`,
        #    `register_spatial_functions`, and `SqlSession`; neither `ST_Area` nor `ST_Distance` is `1.0`:
        expected_mark = f"epsg_{g_code}_wkt_kind_conflict"
        dec = inspect_context_crs(wkt_proj_conflict)
        assert dec.crs is None and dec.rejected_mark == expected_mark
        marks: list[str] = []
        assert extract_context_crs(wkt_proj_conflict, marks_out=marks) is None
        assert marks == [expected_mark]

        sp_cache = SpatialCache()
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn, default_crs=wkt_proj_conflict, cache=sp_cache)
            assert expected_mark in sp_cache.marks
            sql_area = conn.execute(
                f"SELECT ST_Area('SRID={g_code};POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))')"
            ).fetchone()[0]
            sql_dist = conn.execute(
                f"SELECT ST_Distance('SRID={g_code};POINT (21 42)', 'SRID={g_code};POINT (22 42)')"
            ).fetchone()[0]
            assert sql_area is not None and sql_area != pytest.approx(1.0) and sql_area > 8.0e9
            assert sql_dist is not None and sql_dist != pytest.approx(1.0) and 80_000.0 < sql_dist < 90_000.0

    # Reverse WKT conflict: projected/Web Mercator code in outer `GEOGCS` is rejected with WKT mark too:
    wkt_geog_32634 = (
        'GEOGCS["Bogus Geog 32634",DATUM["WGS_1984"],PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","32634"]]'
    )
    assert inspect_context_crs(wkt_geog_32634).rejected_mark == "epsg_32634_wkt_kind_conflict"

    # Valid `PROJCS` whose nested `GEOGCS` carries `AUTHORITY["EPSG","3906"]` and outer carries `3909` is NOT rejected:
    valid_3909_wkt = (
        'PROJCS["MGI 1901 / Balkans zone 7",GEOGCS["MGI 1901",DATUM["MGI_1901"],'
        'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","3906"]],'
        'PROJECTION["Transverse_Mercator"],UNIT["metre",1],AUTHORITY["EPSG","3909"]]'
    )
    dec_ok = inspect_context_crs(valid_3909_wkt)
    assert dec_ok.rejected_mark is None and dec_ok.crs == (valid_3909_wkt, "WKT CRS from context")

    data_dir = tmp_path / "data_wkt_ctx"
    s_csv = _make_source(data_dir, "pts.csv", b'id,wkt\n1,"SRID=3906;POINT (21 42)"\n', "S_WKT_3906")
    bad_3906 = (
        'PROJCS["Bogus",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3906"]]'
    )
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        m_csv = store.materialize(s_csv)
        with SqlSession([("S1", m_csv)], spatial_functions=True, default_crs=bad_3906) as sess:
            assert sess.crs_marks == ("epsg_3906_wkt_kind_conflict",)
            r_row = sess.execute(
                "SELECT ST_Area('SRID=3906;POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))'), "
                "ST_Distance('SRID=3906;POINT (21 42)', 'SRID=3906;POINT (22 42)')"
            )
            assert r_row.ok
            a_val, d_val = r_row.rows[0]
            assert a_val != pytest.approx(1.0) and a_val > 8.0e9
            assert d_val != pytest.approx(1.0) and 80_000.0 < d_val < 90_000.0


def test_c121_context_crs_rejects_counter_increments_in_sql_agent(tmp_path: Path) -> None:
    import io
    from answering.answerfixtures import chat, ready, run_settings
    from genai_skopje.answering.prompts import load_prompts
    from genai_skopje.answering.run import RunInputs, run_questions
    from genai_skopje.budget import check_run_log
    from genai_skopje.dataset import Question
    from genai_skopje.model.server import ModelServer
    from model.fakeserver import FakeServer

    data_dir = tmp_path / "data_cnt"
    csv_bytes = (
        b"id,wkt\n"
        b'1,"SRID=3906;POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))"\n'
        b'2,"SRID=4979;POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))"\n'
        b'3,"SRID=4258;POLYGON ((21 41, 22 41, 22 42, 21 42, 21 41))"\n'
    )
    source = _make_source(data_dir, "parcels.csv", csv_bytes, "S_CNT")

    wkt_3906 = (
        'PROJCS["Bogus 3906",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3906"]]'
    )
    wkt_4979 = (
        'PROJCS["Bogus 4979",GEOGCS["WGS 84"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","4979"]]'
    )
    wkt_4258 = (
        'PROJCS["Bogus 4258",GEOGCS["ETRS89"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","4258"]]'
    )
    questions = [
        Question("q_ok", "c1", "geo", "What is the area of row 1?", "", ("S_CNT",)),
        Question("q_wkt_3906", "c1", "geo", "What is the area of row 1?", wkt_3906, ("S_CNT",)),
        Question("q_wkt_4979", "c1", "geo", "What is the area of row 2?", wkt_4979, ("S_CNT",)),
        Question("q_wkt_4258", "c1", "geo", "What is the area of row 3?", wkt_4258, ("S_CNT",)),
        Question(
            "q_prose_3906", "c1", "geo", "What is the area of row 1?", "Coordinates are in EPSG:3906 metres", ("S_CNT",)
        ),
    ]

    chat_replies = []
    for row_id in (1, 1, 2, 3, 1):
        chat_replies.append(
            chat(json.dumps({"action": "sql", "query": f"SELECT _row, ST_Area(wkt) FROM parcels WHERE id = {row_id}"}))
        )
        chat_replies.append(chat(json.dumps({"action": "answer", "text": "The area is 9200000000 m2."})))

    with closing(FakeServer()) as server:
        ready(server, *chat_replies)
        out_dir = tmp_path / "out_cnt"
        settings = run_settings(server.url, agent=True, sql_agent=True, sql_think=False, answer_check=False)
        inputs = RunInputs(
            data_dir, tmp_path / "cache_cnt", {"S_CNT": source}, settings, load_prompts(), "a" * 40, "gpu", "p"
        )
        code = run_questions(
            questions, inputs, ModelServer(settings.model), out_dir / "run.jsonl",
            out_dir / "predictions.json", io.StringIO(), sleep=lambda _s: None,
        )
        assert code == 0
        assert check_run_log(out_dir / "run.jsonl") == []
        entries = [
            json.loads(line)
            for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        by_qid = {e["id"]: e["counters"] for e in entries if e["type"] == "answer"}
        assert "context_crs_rejects" not in by_qid["q_ok"]
        assert by_qid["q_wkt_3906"]["context_crs_rejects"] == ["epsg_3906_wkt_kind_conflict"]
        assert by_qid["q_wkt_4979"]["context_crs_rejects"] == ["epsg_4979_wkt_kind_conflict"]
        assert by_qid["q_wkt_4258"]["context_crs_rejects"] == ["epsg_4258_wkt_kind_conflict"]
        assert by_qid["q_prose_3906"]["context_crs_rejects"] == ["epsg_3906_unit_conflict"]
        total_rejects = sum(len(c.get("context_crs_rejects", ())) for c in by_qid.values())
        assert total_rejects == 4


def test_c122_normalize_default_crs_returns_canonical_decision_crs() -> None:
    from genai_skopje.sql.spatial import _normalize_default_crs, register_spatial_functions

    assert _normalize_default_crs(None) == (None, None)
    assert _normalize_default_crs("   ") == (None, None)
    assert _normalize_default_crs("Coordinates are in EPSG:3909 feet") == ("CONTEXT_PROJ:EPSG:3909:0.3048", None)
    assert _normalize_default_crs("Uses EPSG:900913 metres.") == ("EPSG:3857", None)
    assert _normalize_default_crs("Uses EPSG:4258 degrees.") == ("EPSG:4258", None)
    assert _normalize_default_crs("epsg:900913") == ("EPSG:3857", None)
    assert _normalize_default_crs("OGC:CRS84") == ("EPSG:4326", None)
    assert _normalize_default_crs("undefined") == (None, None)
    assert _normalize_default_crs("EPSG:999901") == ("EPSG:999901", None)

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs="Coordinates are in EPSG:3909 feet")
        area_ft = conn.execute(
            "SELECT ST_Area('SRID=3909;POLYGON ((0 0, 1000 0, 1000 1000, 0 1000, 0 0))')"
        ).fetchone()[0]
        assert area_ft == pytest.approx(1_000_000.0 * 0.3048 * 0.3048)


def test_c124_src_contains_no_epsg_numbers_outside_table() -> None:
    import ast
    import re
    from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE

    src_root = Path(__file__).resolve().parents[2] / "src" / "genai_skopje"
    allowed_canonical_targets = {4326, 3857, 27700, 4277}
    allowed_utm_bases = {32600, 32700, 25800}
    for t_code in allowed_canonical_targets:
        key = f"EPSG:{t_code}"
        assert key in VERIFIED_CRS_TABLE and VERIFIED_CRS_TABLE[key].canon == key

    table_epsg_ints = {
        int(code.split(":", 1)[1]) for code in VERIFIED_CRS_TABLE if code.startswith("EPSG:") and code[5:].isdigit()
    }
    str_epsg_re = re.compile(
        r"(?:"
        r"\bepsg\s*:{1,2}\s*(\d+)\b"
        r"|\bsrid\s*=\s*(\d+)\b"
        r"|urn:(?:x-)?ogc:def:crs:epsg:[^:]*:(\d+)\b"
        r"|opengis\.net/(?:def/crs/epsg/[^/\s]+/|gml/srs/epsg\.xml#)(\d+)\b"
        r"|spatialreference\.org/ref/epsg/(\d+)\b"
        r"|\b(?:authority|id)\s*\[\s*\"epsg\"\s*,\s*\"?(\d+)\"?"
        r")",
        re.IGNORECASE,
    )
    str_num46_re = re.compile(r"(?<!\d)(\d{4,6})(?!\d)")
    non_crs_ints_in_crs_modules: dict[str, set[int]] = {
        "geo.py": {3600},
        "readers/geotiff.py": {32773, 32946, 33550, 33922, 34264, 42113},
        "readers/gml.py": set(),
        "readers/las.py": {2112, 22204},
        "readers/tiff.py": {
            1024, 1025, 1026, 1200, 2048, 3072, 3073, 3075, 3076, 3937,
            9001, 9002, 9003, 9036, 32767, 34735, 34736, 34737, 65535,
        },
        "sql/geometry.py": {1000},
        "sql/gml.py": {65536},
        "sql/raster.py": {2000},
        "sql/spatial.py": {1000, 2500, 65536, 100000, 200000},
        "sql/store.py": {1000, 2000, 3600, 65536, 200000, 250000, 500000},
        "tools/geometry.py": set(),
    }
    non_crs_str_nums_in_crs_modules: dict[str, set[int]] = {
        "sql/geometry.py": {1984, 7946},
        "sql/spatial.py": {7946},
        "sql/store.py": {7946, 65536},
    }

    def _scan_source(rel: str, source_text: str) -> list[str]:
        found: list[str] = []
        tree = ast.parse(source_text, filename=rel)
        doc_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if (
                    isinstance(first, ast.Expr)
                    and isinstance(first.value, ast.Constant)
                    and isinstance(first.value.value, str)
                ):
                    doc_ids.add(id(first.value))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Constant) or id(node) in doc_ids:
                continue
            val = node.value
            if isinstance(val, str):
                for match in str_epsg_re.finditer(val):
                    num = int(next(g for g in match.groups() if g is not None))
                    if num != 0 and num not in allowed_canonical_targets:
                        found.append(f"{rel}:{node.lineno}: string EPSG literal {match.group(0)!r}")
                if rel in non_crs_ints_in_crs_modules:
                    allowed_str = allowed_canonical_targets | non_crs_str_nums_in_crs_modules.get(rel, set())
                    for m_num in str_num46_re.finditer(val):
                        s_num = int(m_num.group(1))
                        if s_num not in allowed_str:
                            found.append(f"{rel}:{node.lineno}: string 4-6 digit number {s_num} in CRS module")
            elif isinstance(val, int) and not isinstance(val, bool) and 1000 <= val <= 999999:
                if val in table_epsg_ints and val not in allowed_canonical_targets:
                    found.append(f"{rel}:{node.lineno}: table EPSG int literal {val}")
                elif rel in non_crs_ints_in_crs_modules:
                    allowed_here = (
                        allowed_canonical_targets | allowed_utm_bases | non_crs_ints_in_crs_modules[rel]
                    )
                    if val not in allowed_here:
                        found.append(f"{rel}:{node.lineno}: unlisted int literal {val} in CRS module")
        return found

    violations: list[str] = []
    for py_path in sorted(src_root.rglob("*.py")):
        rel = py_path.relative_to(src_root).as_posix()
        violations.extend(_scan_source(rel, py_path.read_text(encoding="utf-8")))
    assert violations == []

    # Negative self-tests: unlisted/table ints and regex/bare strings in CRS modules are caught:
    assert _scan_source("readers/gml.py", "EXTRA = {3395, 28992}\n") != []
    assert _scan_source("geo.py", "UTM34 = 32634\n") != []
    assert _scan_source("sql/store.py", "WORLD_MERC = 3395\n") != []
    assert _scan_source("sql/geometry.py", 'WM_RE = r"\\bepsg\\s*:{1,2}\\s*(?:3857|900913|3785|3395)\\b"\n') != []
    assert _scan_source("readers/tiff.py", 'MERC = {"3395", "900913"}\n') != []


def test_c125_non_epsg_verified_projected_crs_across_sql_store_and_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import genai_skopje.sql.geometry as sg_mod
    import genai_skopje.sql.spatial as sp_mod
    import genai_skopje.tools.geometry as tg_mod
    from genai_skopje.locators import Key
    from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE, VerifiedCrs, geojson_metrics
    from genai_skopje.sql.spatial import _resolve_crs_cached, register_spatial_functions
    from genai_skopje.tools.contract import (
        Cited,
        Geometry,
        LookupResult,
        OperationResult,
        OperationStep,
        Subject,
        Value,
    )
    from genai_skopje.tools.geometry import geometry_executors

    patched = dict(VERIFIED_CRS_TABLE)
    patched["IGNF:LAMB93"] = VerifiedCrs(
        "IGNF:LAMB93", "projected", "metre", "IGNF:LAMB93", 1.0, False, "Lambert 93"
    )
    patched["IGNF:RGF93G"] = VerifiedCrs(
        "IGNF:RGF93G", "geographic", "degree", "IGNF:RGF93G", 1.0, True, "RGF93 geographic"
    )
    monkeypatch.setattr(sg_mod, "VERIFIED_CRS_TABLE", patched)
    monkeypatch.setattr(sp_mod, "VERIFIED_CRS_TABLE", patched)
    monkeypatch.setattr(tg_mod, "VERIFIED_CRS_TABLE", patched)
    _resolve_crs_cached.cache_clear()
    try:
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn)
            # Cross-CRS WGS84 vs non-EPSG projected CRS must return NULL cleanly (never raise ValueError):
            assert (
                conn.execute(
                    "SELECT ST_Distance('SRID=4326;POINT (2 48)', 'CRS=IGNF:LAMB93;POINT (600000 6800000)')"
                ).fetchone()[0]
                is None
            )
            assert conn.execute(
                "SELECT ST_Area('CRS=IGNF:LAMB93;POLYGON ((0 0, 100 0, 100 100, 0 100, 0 0))')"
            ).fetchone()[0] == pytest.approx(10_000.0)
            assert conn.execute(
                "SELECT ST_Distance('CRS=IGNF:LAMB93;POINT (0 0)', 'CRS=IGNF:LAMB93;POINT (30 40)')"
            ).fetchone()[0] == pytest.approx(50.0)

        sq_gj = {"type": "Polygon", "coordinates": [[[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]]]}
        ln_gj = {"type": "LineString", "coordinates": [[0, 0], [30, 40]]}
        assert geojson_metrics(sq_gj, crs_hint="IGNF:LAMB93").area_m2 == pytest.approx(10_000.0)
        assert geojson_metrics(ln_gj, crs_hint="IGNF:LAMB93").length_m == pytest.approx(50.0)
        assert geojson_metrics(sq_gj, crs_hint="IGNF:LAMB93 +units=ft").area_m2 == pytest.approx(
            10_000.0 * 0.3048 * 0.3048
        )
        ll_sq = {
            "type": "Polygon",
            "coordinates": [[[2.0, 48.0], [2.01, 48.0], [2.01, 48.01], [2.0, 48.01], [2.0, 48.0]]],
        }
        assert geojson_metrics(ll_sq, crs_hint="IGNF:RGF93G").area_m2 > 500_000.0

        gj_doc = {
            "type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": "IGNF:LAMB93"}},
            "features": [
                {"type": "Feature", "properties": {"id": 1}, "geometry": sq_gj},
                {"type": "Feature", "properties": {"id": 2}, "geometry": ln_gj},
            ],
        }
        data_dir = tmp_path / "data_ignf"
        s_gj = _make_source(data_dir, "lamb93.geojson", json.dumps(gj_doc).encode("utf-8"), "S_IGNF")
        with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
            m_gj = store.materialize(s_gj)
            with closing(sqlite3.connect(f"{m_gj.db_path.as_uri()}?mode=ro", uri=True)) as c:
                q_ignf = f"SELECT geom_area_m2, geom_length_m FROM {m_gj.tables[0].name} ORDER BY _row"
                assert c.execute(q_ignf).fetchall() == [(10_000.0, None), (None, 50.0)]

        executors = geometry_executors(load_tool_settings())
        cited = Cited("S1", Key("id", "1"), "Polygon")
        ring_100 = (((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0), (0.0, 0.0)),)
        geom_obj = Geometry("Polygon", ring_100, "IGNF:LAMB93")
        val = Value("geometry", None, "Polygon", "", Subject("S1", row="id=1"), cited, geom_obj)
        t_res = executors["area"](OperationStep("g", "area", ("q:1",), "m2"), (LookupResult("q:1", (val,)),), "stored")
        assert isinstance(t_res, OperationResult) and t_res.value == pytest.approx(10_000.0)
    finally:
        _resolve_crs_cached.cache_clear()


def test_c126_loader_rejects_chained_or_cyclic_canon_and_geodesic_ok_mismatch(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import load_epsg_crs_table

    wm = '"EPSG:3857" = { kind = "web_mercator", unit = "metre", name = "WGS 84 / Pseudo-Mercator" }\n'
    wgs = '"EPSG:4326" = { kind = "geographic", unit = "degree", name = "WGS 84" }\n'
    osgb = '"EPSG:4277" = { kind = "geographic", unit = "degree", geodesic_ok = false, name = "OSGB36" }\n'

    invalid_cases = (
        # Chained canon: CUSTOM:CRS84 -> OGC:CRS84 -> EPSG:4326
        (
            f"[crs]\n{wm}{wgs}"
            '"OGC:CRS84" = { kind = "geographic", unit = "degree", canon = "EPSG:4326", name = "CRS84" }\n'
            '"CUSTOM:CRS84" = { kind = "geographic", unit = "degree", canon = "OGC:CRS84", name = "Chain" }\n',
            "CUSTOM:CRS84",
        ),
        # 2-cycle canon: EPSG:10001 -> EPSG:10002 -> EPSG:10001
        (
            f"[crs]\n{wm}"
            '"EPSG:10001" = { kind = "projected", unit = "metre", canon = "EPSG:10002", name = "A" }\n'
            '"EPSG:10002" = { kind = "projected", unit = "metre", canon = "EPSG:10001", name = "B" }\n',
            "EPSG:10001",
        ),
        # Non-boolean geodesic_ok
        (
            f'[crs]\n{wm}"EPSG:4326" = {{ kind = "geographic", unit = "degree", '
            'geodesic_ok = "no", name = "WGS 84" }\n',
            "EPSG:4326",
        ),
        # Explicit geodesic_ok=true on alias pointing to geodesic_ok=false target
        (
            f"[crs]\n{wm}{osgb}"
            '"CUSTOM:OSGB36" = { kind = "geographic", unit = "degree", canon = "EPSG:4277", '
            'geodesic_ok = true, name = "Bad OSGB36 Alias" }\n',
            "CUSTOM:OSGB36",
        ),
        # Explicit geodesic_ok=false on alias pointing to geodesic_ok=true target
        (
            f"[crs]\n{wm}{wgs}"
            '"OGC:CRS84" = { kind = "geographic", unit = "degree", canon = "EPSG:4326", '
            'geodesic_ok = false, name = "Bad CRS84" }\n',
            "OGC:CRS84",
        ),
    )
    for idx, (body, expected) in enumerate(invalid_cases):
        p = tmp_path / f"c126_bad_{idx}.toml"
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=expected):
            load_epsg_crs_table(p)

    # Alias omitting geodesic_ok inherits target's geodesic_ok=False cleanly:
    p_ok = tmp_path / "c126_ok_alias.toml"
    p_ok.write_text(
        f"[crs]\n{wm}{osgb}"
        '"CUSTOM:OSGB36" = { kind = "geographic", unit = "degree", canon = "EPSG:4277", name = "OSGB36 Alias" }\n',
        encoding="utf-8",
    )
    loaded = load_epsg_crs_table(p_ok)
    assert loaded["CUSTOM:OSGB36"].canon == "EPSG:4277"
    assert loaded["CUSTOM:OSGB36"].geodesic_ok is False


def test_c127_multi_wkt_prose_is_ambiguous_without_false_kind_conflict_mark() -> None:
    from genai_skopje.sql.geometry import (
        VERIFIED_CRS_TABLE,
        _WM_CODES_PAT,
        extract_context_crs,
        inspect_context_crs,
    )

    wkt_4326 = (
        'GEOGCS["WGS 84",DATUM["WGS_1984"],PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]'
    )
    wkt_32634 = (
        'PROJCS["WGS 84 / UTM zone 34N",GEOGCS["WGS 84"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","32634"]]'
    )
    wkt_3909 = (
        'PROJCS["MGI 1901 / Balkans zone 7",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3909"]]'
    )

    # 1) Prose mentioning both GEOGCS[4326] and PROJCS[32634] is ambiguous (None) with NO false kind_conflict mark:
    mixed_prose = f"Source A uses {wkt_4326} and Source B uses {wkt_32634}."
    dec_mixed = inspect_context_crs(mixed_prose)
    assert dec_mixed.crs is None and dec_mixed.rejected_mark is None
    marks: list[str] = []
    assert extract_context_crs(mixed_prose, marks_out=marks) is None and marks == []

    # 2) Prose mentioning two PROJCS blocks is ambiguous (None), never returning multi-WKT prose as one CRS:
    two_proj_prose = f"Layer 1 uses {wkt_32634}; Layer 2 uses {wkt_3909}."
    dec_two = inspect_context_crs(two_proj_prose)
    assert dec_two.crs is None and dec_two.rejected_mark is None

    # 3) Prose wrapping a single valid WKT block extracts that exact WKT block:
    single_prose = f"Coordinates are provided in {wkt_3909} for all features."
    dec_single = inspect_context_crs(single_prose)
    assert dec_single.rejected_mark is None and dec_single.crs == (wkt_3909, "WKT CRS from context")

    # 4) `_WM_CODES_PAT` is derived from `_wm_codes_pat(VERIFIED_CRS_TABLE)` (single source of truth):
    from genai_skopje.sql.geometry import _wm_codes_pat

    assert _WM_CODES_PAT == _wm_codes_pat(VERIFIED_CRS_TABLE)


def test_c128_normalize_default_crs_rejects_raw_prose_and_mixed_wkt_epsg_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import genai_skopje.sql.geometry as sg_mod
    import genai_skopje.sql.spatial as sp_mod
    from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE, VerifiedCrs, inspect_context_crs
    from genai_skopje.sql.spatial import _normalize_default_crs, _resolve_crs, _resolve_crs_cached
    from genai_skopje.sql.spatial import register_spatial_functions

    wkt_4326 = (
        'GEOGCS["WGS 84",DATUM["WGS_1984"],PRIMEM["Greenwich",0],'
        'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]'
    )
    wkt_32634 = (
        'PROJCS["WGS 84 / UTM zone 34N",GEOGCS["WGS 84"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","32634"]]'
    )
    wkt_3909 = (
        'PROJCS["MGI 1901 / Balkans zone 7",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3909"]]'
    )
    mixed_wkt_prose = f"Source A uses {wkt_4326} and Source B uses {wkt_32634}."
    two_proj_prose = f"Layer 1 uses {wkt_32634}; Layer 2 uses {wkt_3909}."
    bad_deg_projcs = (
        'PROJCS["BadDeg",PROJECTION["Transverse_Mercator"],'
        'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","32634"]]'
    )

    # 1) `_normalize_default_crs` must NEVER return raw prose or invalid/ambiguous context text:
    for rejected_prose in (
        "All areas rounded to two decimal places.",
        "Coordinates are in EPSG:32634",
        "Source A uses EPSG:4326 degrees and Source B uses EPSG:32634 metres",
        mixed_wkt_prose,
        two_proj_prose,
        bad_deg_projcs,
    ):
        assert _normalize_default_crs(rejected_prose) == (None, None)

    assert _normalize_default_crs(f"Coordinates are provided in {wkt_3909} for all features.") == (wkt_3909, None)

    with closing(sqlite3.connect(":memory:")) as conn:
        register_spatial_functions(conn, default_crs=mixed_wkt_prose)
        bare_proj_sq = "POLYGON ((500000 4600000, 500010 4600000, 500010 4600010, 500000 4600010, 500000 4600000))"
        assert conn.execute("SELECT ST_Area(?)", (bare_proj_sq,)).fetchone()[0] is None
        assert conn.execute("SELECT ST_Point(500000, 4600000)").fetchone()[0] == "POINT (500000 4600000)"

    # 2) Prose mixing a WKT block with a different EPSG code is ambiguous; authority-less WKT + geog EPSG conflicts:
    mixed_epsg_and_wkt = f"Source A is in EPSG:4326 and Source B uses {wkt_32634}."
    dec_ambig = inspect_context_crs(mixed_epsg_and_wkt)
    assert dec_ambig.crs is None and dec_ambig.rejected_mark is None
    assert _normalize_default_crs(mixed_epsg_and_wkt) == (None, None)

    same_epsg_and_wkt = f"All coordinates use EPSG:3909: {wkt_3909}"
    dec_same = inspect_context_crs(same_epsg_and_wkt)
    assert dec_same.rejected_mark is None and dec_same.crs == (wkt_3909, "WKT CRS from context")

    no_auth_conflict = 'EPSG:3906 PROJCS["Bogus",PROJECTION["Transverse_Mercator"],UNIT["metre",1]]'
    dec_no_auth = inspect_context_crs(no_auth_conflict)
    assert dec_no_auth.crs is None and dec_no_auth.rejected_mark == "epsg_3906_wkt_kind_conflict"
    assert _normalize_default_crs(no_auth_conflict) == (None, "epsg_3906_wkt_kind_conflict")

    multi_epsg_no_auth = 'EPSG:4326 or EPSG:3909 PROJCS["Local",PROJECTION["Transverse_Mercator"],UNIT["metre",1]]'
    assert inspect_context_crs(multi_epsg_no_auth) == sg_mod.ContextCrsDecision(None, None)

    # 3) Non-EPSG geographic table entry rejected in CONTEXT_PROJ:, accepted directly, and WKT geodesic_ok honored:
    patched = dict(VERIFIED_CRS_TABLE)
    patched["IGNF:LAMB93"] = VerifiedCrs("IGNF:LAMB93", "projected", "metre", "IGNF:LAMB93", 1.0, False, "Lambert 93")
    patched["IGNF:RGF93G"] = VerifiedCrs("IGNF:RGF93G", "geographic", "degree", "IGNF:RGF93G", 1.0, True, "RGF93 geog")
    patched["EPSG:4230"] = VerifiedCrs("EPSG:4230", "geographic", "degree", "EPSG:4230", 1.0, False, "ED50")
    monkeypatch.setattr(sg_mod, "VERIFIED_CRS_TABLE", patched)
    monkeypatch.setattr(sp_mod, "VERIFIED_CRS_TABLE", patched)
    _resolve_crs_cached.cache_clear()
    try:
        assert _normalize_default_crs("IGNF:LAMB93") == ("IGNF:LAMB93", None)
        assert _normalize_default_crs("CONTEXT_PROJ:IGNF:RGF93G:1.0") == (None, "ignf_rgf93g_unit_conflict")
        wkt_ed50 = (
            'GEOGCS["ED50",DATUM["European_Datum_1950"],PRIMEM["Greenwich",0],'
            'UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4230"]]'
        )
        assert _resolve_crs(wkt_ed50, (2.0, 41.0, 2.1, 41.1)).geodesic_ok is False
    finally:
        _resolve_crs_cached.cache_clear()


def test_c131_world_mercator_epsg_3395_in_table_loader_classify_and_sql(tmp_path: Path) -> None:
    from genai_skopje.readers.las import crs_from_wkt
    from genai_skopje.sql.geometry import (
        VERIFIED_CRS_TABLE,
        _classify_crs,
        inspect_context_crs,
        load_epsg_crs_table,
        wkt_metrics,
    )
    from genai_skopje.sql.spatial import register_spatial_functions
    from genai_skopje.tools.geometry import Geometry, ToolError, _measure_area

    # 1) EPSG:3395 is present as world_mercator (metres); unverified 3394 is omitted:
    assert "EPSG:3395" in VERIFIED_CRS_TABLE
    assert "EPSG:3394" not in VERIFIED_CRS_TABLE
    ent = VERIFIED_CRS_TABLE["EPSG:3395"]
    assert ent.kind == "world_mercator" and ent.unit == "metre" and ent.canon == "EPSG:3395"
    assert ent.geodesic_ok is False

    # 2) Loader validates world_mercator entries (valid passes; bad unit / non-EPSG / geodesic_ok / utm_zone fail):
    wm_base = '"EPSG:3857" = { kind = "web_mercator", unit = "metre", name = "Pseudo-Mercator" }\n'
    p_ok = tmp_path / "wm_ok.toml"
    p_ok.write_text(
        f"[crs]\n{wm_base}"
        '"EPSG:3395" = { kind = "world_mercator", unit = "metre", name = "WGS 84 / World Mercator" }\n',
        encoding="utf-8",
    )
    loaded = load_epsg_crs_table(p_ok)
    assert loaded["EPSG:3395"].kind == "world_mercator"

    bad_cases = (
        (
            f"[crs]\n{wm_base}"
            '"EPSG:3395" = { kind = "world_mercator", unit = "degree", name = "Bad Unit" }\n',
            "unit/kind mismatch",
        ),
        (
            f"[crs]\n{wm_base}"
            '"CUSTOM:WM" = { kind = "world_mercator", unit = "metre", name = "Non EPSG" }\n',
            "EPSG:<digits>",
        ),
        (
            f"[crs]\n{wm_base}"
            '"EPSG:3395" = { kind = "world_mercator", unit = "metre", geodesic_ok = true, name = "Bad Geod" }\n',
            "geodesic_ok",
        ),
        (
            f"[crs]\n{wm_base}"
            '"EPSG:3395" = { kind = "world_mercator", unit = "metre", utm_zone = 34, name = "Bad UTM" }\n',
            "utm_zone",
        ),
    )
    for idx, (body, pattern) in enumerate(bad_cases):
        p_bad = tmp_path / f"wm_bad_{idx}.toml"
        p_bad.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_epsg_crs_table(p_bad)

    # 3) _classify_crs, wkt_metrics, inspect_context_crs, tools/geometry, LAS WKT, and SQL ST_*:
    assert _classify_crs(None, "EPSG:3395") == ("world_mercator", 1.0)
    assert _classify_crs(None, "CONTEXT_PROJ:EPSG:3395:0.3048") == ("world_mercator", 0.3048)

    poly_3395 = (
        "SRID=3395;POLYGON ((2300000 5100000, 2301000 5100000, "
        "2301000 5101000, 2300000 5101000, 2300000 5100000))"
    )
    line_3395 = "SRID=3395;LINESTRING (2300000 5100000, 2301000 5100000)"
    m_poly = wkt_metrics(poly_3395)
    m_line = wkt_metrics(line_3395)
    assert m_poly is not None and m_poly.area_m2 is None
    assert m_line is not None and m_line.length_m is None

    # World Mercator EPSG:3395 is never accepted as a Context CRS (Round 005 decision):
    for ctx_text in (
        "Coordinates in EPSG:3395 metres.",
        "Coordinates in EPSG:3395 feet.",
        "Coordinates in EPSG:3395 degrees.",
    ):
        dec = inspect_context_crs(ctx_text)
        assert dec.crs is None and dec.rejected_mark is None

    ring = (((2300000.0, 5100000.0), (2301000.0, 5100000.0), (2301000.0, 5101000.0), (2300000.0, 5100000.0)),)
    tool_res = _measure_area(Geometry("Polygon", ring, "EPSG:3395"), limit=1000, count=0)
    assert isinstance(tool_res, ToolError) and tool_res.kind == "unsupported_crs"

    wkt_3395 = (
        'PROJCS["WGS 84 / World Mercator",GEOGCS["WGS 84"],PROJECTION["Mercator_1SP"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3395"]]'
    )
    assert crs_from_wkt(wkt_3395).area_ok is False

    bare_poly = "POLYGON ((2300000 5100000, 2301000 5100000, 2301000 5101000, 2300000 5101000, 2300000 5100000))"
    for def_crs in (None, "EPSG:3395", "CONTEXT_PROJ:EPSG:3395:1.0", "CONTEXT_PROJ:EPSG:3395:0.3048"):
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn, default_crs=def_crs)
            assert conn.execute("SELECT ST_Area(?)", (poly_3395,)).fetchone()[0] is None
            assert conn.execute("SELECT ST_Length(?)", (line_3395,)).fetchone()[0] is None
            assert conn.execute("SELECT ST_Intersects(?, ?)", (poly_3395, line_3395)).fetchone()[0] == 1
            if def_crs is not None:
                assert conn.execute("SELECT ST_Area(?)", (bare_poly,)).fetchone()[0] is None


def test_c132_geom_metrics_null_when_context_proj_overrides_bare_crs_unit(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import inspect_context_crs

    ctx_ft = inspect_context_crs("All coordinates are in EPSG:3909 feet.").crs
    ctx_m = inspect_context_crs("All coordinates are in EPSG:3909 metres.").crs
    assert ctx_ft == ("CONTEXT_PROJ:EPSG:3909:0.3048", "EPSG:3909")
    assert ctx_m == ("CONTEXT_PROJ:EPSG:3909:1.0", "EPSG:3909")
    expected_ft_area = 1_000_000.0 * (0.3048 ** 2)
    expected_ft_len = 1000.0 * 0.3048

    data_dir = tmp_path / "data"
    sq_3909 = "POLYGON ((7500000 4650000, 7501000 4650000, 7501000 4651000, 7500000 4651000, 7500000 4650000))"
    sq_32634 = "POLYGON ((500000 4650000, 501000 4650000, 501000 4651000, 500000 4651000, 500000 4650000))"
    csv_bytes = (
        "id,geom\n"
        f'1,"SRID=3909;{sq_3909}"\n'
        f'2,"SRID=32634;{sq_32634}"\n'
        '3,"SRID=3909;LINESTRING (7500000 4650000, 7501000 4650000)"\n'
        '4,"SRID=32634;LINESTRING (500000 4650000, 501000 4650000)"\n'
    ).encode("utf-8")
    src_csv = _make_source(data_dir, "parcels.csv", csv_bytes, "S_CSV")

    gj_bytes = json.dumps({
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:3909"}},
        "features": [{
            "type": "Feature",
            "properties": {"pid": 1},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[
                    [7500000, 4650000], [7501000, 4650000],
                    [7501000, 4651000], [7500000, 4651000], [7500000, 4650000],
                ]],
            },
        }],
    }).encode("utf-8")
    src_gj = _make_source(data_dir, "parcels.geojson", gj_bytes, "S_GJ")

    gpkg_tmp = tmp_path / "parcels.gpkg"
    pts = [(7500000.0, 4650000.0), (7501000.0, 4650000.0), (7501000.0, 4651000.0),
           (7500000.0, 4651000.0), (7500000.0, 4650000.0)]
    wkb = struct.pack("<BIII", 1, 3, 1, len(pts)) + b"".join(struct.pack("<dd", x, y) for x, y in pts)
    gpkg_blob = b"GP\x00\x01" + struct.pack("<i", 3909) + wkb
    with closing(sqlite3.connect(str(gpkg_tmp))) as gc:
        gc.execute(
            "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER PRIMARY KEY, "
            "organization TEXT, organization_coordsys_id INTEGER, definition TEXT)"
        )
        gc.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('MGI', 3909, 'EPSG', 3909, 'undefined')")
        gc.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, srs_id INTEGER)")
        gc.execute("INSERT INTO gpkg_geometry_columns VALUES ('plots', 'geom_bin', 3909)")
        gc.execute("CREATE TABLE plots (id INTEGER, geom_bin BLOB)")
        gc.execute("INSERT INTO plots VALUES (1, ?)", (gpkg_blob,))
        gc.commit()
    src_gpkg = _make_source(data_dir, "parcels.gpkg", gpkg_tmp.read_bytes(), "S_GPKG")

    gml_bytes = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:app="http://example.com/app">\n'
        '  <gml:featureMember>\n'
        '    <app:Plot gml:id="p1">\n'
        '      <app:geom><gml:Polygon srsName="EPSG:3909"><gml:exterior><gml:LinearRing>'
        '<gml:posList>7500000 4650000 7501000 4650000 7501000 4651000 7500000 4651000 7500000 4650000</gml:posList>'
        '</gml:LinearRing></gml:exterior></gml:Polygon></app:geom>\n'
        '    </app:Plot>\n'
        '  </gml:featureMember>\n'
        '</gml:FeatureCollection>\n'
    ).encode("utf-8")
    src_gml = _make_source(data_dir, "parcels.gml", gml_bytes, "S_GML")

    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None, spatial_geom=True) as store:
        # 1) Mixed-SRID WKT CSV: bare EPSG:3909 rows get NULL geom_* under feet context; EPSG:32634 keeps metres:
        mat_csv_ft = store.materialize(src_csv, crs_override=ctx_ft)
        with SqlSession([("s1", mat_csv_ft)], default_crs=ctx_ft[0]) as sess:
            rows = sess._conn.execute(
                "SELECT id, geom_area_m2, ST_Area(geom), geom_length_m, ST_Length(geom) FROM parcels ORDER BY id"
            ).fetchall()
        by_id = {r[0]: r[1:] for r in rows}
        assert by_id[1][0] is None and by_id[1][1] == pytest.approx(expected_ft_area, rel=1e-4)
        assert by_id[2][0] == pytest.approx(1_000_000.0, rel=1e-4)
        assert by_id[2][1] == pytest.approx(1_000_000.0, rel=1e-4)
        assert by_id[3][2] is None and by_id[3][3] == pytest.approx(expected_ft_len, rel=1e-4)
        assert by_id[4][2] == pytest.approx(1000.0, rel=1e-4) and by_id[4][3] == pytest.approx(1000.0, rel=1e-4)
        for _, (ga, sa, gl, sl) in by_id.items():
            if ga is not None:
                assert ga == pytest.approx(sa, rel=1e-4)
            if gl is not None:
                assert gl == pytest.approx(sl, rel=1e-4)

        # Same unit (metres) in context keeps geom_area_m2 == ST_Area:
        mat_csv_m = store.materialize(src_csv, crs_override=ctx_m)
        with SqlSession([("s1", mat_csv_m)], default_crs=ctx_m[0]) as sess:
            r1 = sess._conn.execute("SELECT geom_area_m2, ST_Area(geom) FROM parcels WHERE id = 1").fetchone()
        assert r1[0] == pytest.approx(1_000_000.0, rel=1e-4) and r1[1] == pytest.approx(1_000_000.0, rel=1e-4)

        # 2) GeoJSON with bare EPSG:3909 under feet context -> no geom_area_m2 mismatch, ST_Area gives feet^2:
        mat_gj_ft = store.materialize(src_gj, crs_override=ctx_ft)
        assert all(c.name != "geom_area_m2" for t in mat_gj_ft.tables for c in t.columns)
        with SqlSession([("s2", mat_gj_ft)], default_crs=ctx_ft[0]) as sess:
            st_a = sess._conn.execute(f"SELECT ST_Area(geom) FROM {mat_gj_ft.tables[0].name}").fetchone()[0]
        assert st_a == pytest.approx(expected_ft_area, rel=1e-4)

        # 3) GeoPackage with bare srs_id=3909 (definition='undefined') under feet context -> no geom_area_m2:
        mat_gpkg_ft = store.materialize(src_gpkg, crs_override=ctx_ft)
        assert all(c.name != "geom_area_m2" for t in mat_gpkg_ft.tables for c in t.columns)
        with SqlSession([("s3", mat_gpkg_ft)], default_crs=ctx_ft[0]) as sess:
            st_a_g = sess._conn.execute("SELECT ST_Area(geom) FROM plots").fetchone()[0]
        assert st_a_g == pytest.approx(expected_ft_area, rel=1e-4)

        # 4) GML with bare srsName="EPSG:3909" under feet context -> no geom_area_m2, ST_Area gives feet^2:
        mat_gml_ft = store.materialize(src_gml, crs_override=ctx_ft)
        assert all(c.name != "geom_area_m2" for t in mat_gml_ft.tables for c in t.columns)
        with SqlSession([("s4", mat_gml_ft)], default_crs=ctx_ft[0]) as sess:
            st_a_gml = sess._conn.execute(f"SELECT ST_Area(geom) FROM {mat_gml_ft.tables[0].name}").fetchone()[0]
        assert st_a_gml == pytest.approx(expected_ft_area, rel=1e-4)


def test_c133_normalize_default_crs_accepts_srid_eq_and_double_colon_epsg() -> None:
    from genai_skopje.sql.spatial import _normalize_default_crs, register_spatial_functions

    assert _normalize_default_crs("SRID=3909") == ("EPSG:3909", None)
    assert _normalize_default_crs("srid=900913") == ("EPSG:3857", None)
    assert _normalize_default_crs("EPSG::3909") == ("EPSG:3909", None)
    assert _normalize_default_crs("epsg::900913") == ("EPSG:3857", None)
    assert _normalize_default_crs("SRID=999901") == ("EPSG:999901", None)
    assert _normalize_default_crs("EPSG::999901") == ("EPSG:999901", None)

    for bad in (
        "SRID=0",
        "SRID=-1",
        "SRID=3909 without unit",
        "EPSG::3909 without unit",
        "SRID=3909;POLYGON((0 0,1 0,1 1,0 0))",
    ):
        assert _normalize_default_crs(bad) == (None, None)

    bare_sq = "POLYGON ((7500000 4650000, 7500010 4650000, 7500010 4650010, 7500000 4650010, 7500000 4650000))"
    for raw_crs in ("SRID=3909", "EPSG::3909"):
        with closing(sqlite3.connect(":memory:")) as conn:
            register_spatial_functions(conn, default_crs=raw_crs)
            assert conn.execute("SELECT ST_Area(?)", (bare_sq,)).fetchone()[0] == pytest.approx(100.0, rel=1e-6)


def test_c134_adversarial_zero_srid_and_context_unit_edge_cases() -> None:
    from genai_skopje.sql.geometry import inspect_context_crs, resolve_layer_crs
    from genai_skopje.sql.spatial import _normalize_default_crs, _resolve_srid_code

    # 1) Four-digit zero SRID / EPSG::0000 must be rejected, never normalized to EPSG:0:
    for zero_raw in ("SRID=0000", "EPSG::0000", "EPSG:0000"):
        assert _resolve_srid_code(zero_raw) is None
        assert _normalize_default_crs(zero_raw) == (None, None)

    # 2) _context_overrides_bare_crs_unit edge cases:
    ctx_ft = inspect_context_crs("All coordinates are in EPSG:3909 feet.").crs
    ctx_geog = inspect_context_crs("All coordinates are in EPSG:4326 degrees.").crs
    ctx_wm_ft = inspect_context_crs("All coordinates are in EPSG:3857 feet.").crs
    wkt_3909_m = (
        'PROJCS["MGI 1901 / Balkans zone 7",GEOGCS["MGI 1901"],PROJECTION["Transverse_Mercator"],'
        'UNIT["metre",1],AUTHORITY["EPSG","3909"]]'
    )
    # Non-CONTEXT_PROJ context never suppresses bare CRS metrics:
    assert not resolve_layer_crs(
        "wkt", source_crs_hint="EPSG:3909", layer_bbox=None, context_crs=ctx_geog,
    ).suppress_metrics
    # Explicit WKT UNIT on source CRS is never suppressed by context feet:
    assert not resolve_layer_crs(
        "wkt", source_crs_hint=wkt_3909_m, layer_bbox=None, context_crs=ctx_ft,
    ).suppress_metrics
    # Alias bare code (EPSG:900913 -> canon EPSG:3857) IS suppressed when context overrides EPSG:3857 to feet:
    assert resolve_layer_crs(
        "wkt", source_crs_hint="EPSG:900913", layer_bbox=None, context_crs=ctx_wm_ft,
    ).suppress_metrics
