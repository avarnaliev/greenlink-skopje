import gc
import io
import math
import sqlite3
import struct
from pathlib import Path

import pytest

from genai_skopje.config import ConfigError, load_reader_settings
from genai_skopje.locators import Column, Entity, Key, Line, LocatorError, TableHeader, TableRow, format_locator
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.sqlite import GPKG, SQLITE, _is_sqlite_limit_error, _open_db, is_geopackage
from readerfixtures import DEFAULTS, given, settings


def _sqlite_bytes(setup_fn) -> bytes:
    conn = sqlite3.connect(":memory:")
    setup_fn(conn)
    data = conn.serialize()
    conn.close()
    return data


def _with_app_id(data: bytes, app_id: bytes) -> bytes:
    assert len(app_id) == 4
    buf = bytearray(data)
    buf[68:72] = app_id
    return bytes(buf)


def _wkb_point(x: float, y: float, endian: str = "<", dim_code: int = 1, extra: tuple[float, ...] = (),
               srid: int | None = None) -> bytes:
    code = dim_code | (0x20000000 if srid is not None else 0)
    hdr = struct.pack(f"{endian}BI", 1 if endian == "<" else 0, code)
    if srid is not None:
        hdr += struct.pack(f"{endian}I", srid)
    return hdr + struct.pack(f"{endian}{2 + len(extra)}d", x, y, *extra)


def _wkb_seq(geom_type: int, pts: list[tuple[float, ...]], endian: str = "<") -> bytes:
    order = 1 if endian == "<" else 0
    dim = len(pts[0]) if pts else 2
    code = geom_type + ({2: 0, 3: 1000, 4: 3000}[dim])
    body = b"".join(struct.pack(f"{endian}{dim}d", *pt) for pt in pts)
    return struct.pack(f"{endian}BII", order, code, len(pts)) + body


def _wkb_poly(geom_type: int, rings: list[list[tuple[float, float]]], endian: str = "<") -> bytes:
    order = 1 if endian == "<" else 0
    parts = [struct.pack(f"{endian}BII", order, geom_type, len(rings))]
    for ring in rings:
        parts.append(struct.pack(f"{endian}I", len(ring)))
        for x, y in ring:
            parts.append(struct.pack(f"{endian}2d", x, y))
    return b"".join(parts)


def _wkb_coll(geom_type: int, members: list[bytes], endian: str = "<") -> bytes:
    order = 1 if endian == "<" else 0
    return struct.pack(f"{endian}BII", order, geom_type, len(members)) + b"".join(members)


def _gpb(wkb: bytes, srs_id: int = 27700, endian: str = "<", env_ind: int = 0,
         env: tuple[float, ...] = (), empty: bool = False) -> bytes:
    flags = (1 if endian == "<" else 0) | ((env_ind & 0x07) << 1) | ((1 if empty else 0) << 4)
    hdr = struct.pack(f"{endian}2sBBi", b"GP", 0, flags, srs_id)
    env_bytes = struct.pack(f"{endian}{len(env)}d", *env) if env else b""
    return hdr + env_bytes + wkb


def test_sqlite_and_geopackage_metadata_and_is_geopackage(tmp_path: Path) -> None:
    assert (SQLITE.name, SQLITE.version, SQLITE.encoding) == ("sqlite", 1, None)
    assert (GPKG.name, GPKG.version, GPKG.encoding) == ("gpkg", 1, None)

    plain = _sqlite_bytes(lambda c: c.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, val TEXT)"))
    with_contents = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)"),
        c.execute("CREATE TABLE t(id INTEGER PRIMARY KEY, val TEXT)"),
    ))
    assert is_geopackage(given(plain, "plain.sqlite"), DEFAULTS) is False
    assert is_geopackage(given(plain, "plain.gpkg"), DEFAULTS) is False
    assert is_geopackage(given(_with_app_id(plain, b"GPKG"), "data.bin"), DEFAULTS) is True
    assert is_geopackage(given(_with_app_id(plain, b"GP10"), "old.sqlite"), DEFAULTS) is True
    assert is_geopackage(given(_with_app_id(plain, b"OTHR"), "other.gpkg"), DEFAULTS) is False
    assert is_geopackage(given(with_contents, "layers.sqlite"), DEFAULTS) is True
    assert is_geopackage(given(with_contents, "noext"), DEFAULTS) is True
    assert is_geopackage(given(with_contents, "layers.sqlite"), settings(max_sqlite_bytes=100)) is False
    layers_path = tmp_path / "layers.sqlite"
    layers_path.write_bytes(with_contents)
    assert is_geopackage(Input.from_path(layers_path), DEFAULTS) is True
    plain_path = tmp_path / "plain.gpkg"
    plain_path.write_bytes(plain)
    assert is_geopackage(Input.from_path(plain_path), DEFAULTS) is False
    assert is_geopackage(given(b"SQLite format 3\x00" + b"\xff" * 84, "corrupt.sqlite"), DEFAULTS) is False
    assert is_geopackage(given(b"SQLite format 3\x00short", "short.gpkg"), DEFAULTS) is False
    assert is_geopackage(given(b"not sqlite at all", "bad.gpkg"), DEFAULTS) is False


def test_sqlite_reads_multiple_tables_types_special_names_and_skips_internal(tmp_path: Path) -> None:
    def build(c: sqlite3.Connection) -> None:
        c.execute("CREATE TABLE stops(id INTEGER PRIMARY KEY AUTOINCREMENT, code TEXT, elev REAL, raw BLOB)")
        c.execute("INSERT INTO stops(code, elev, raw) VALUES ('S1', 12.0, ?)", (b"\x01\x02\x03",))
        c.execute("INSERT INTO stops(code, elev, raw) VALUES ('S2', 12.5, ?)", (b"GP\xff\xff",))
        c.execute("INSERT INTO stops(code, elev, raw) VALUES ('   ', NULL, NULL)")
        c.execute("INSERT INTO stops(code, elev, raw) VALUES ('S4', ?, ?)", (float("inf"), b""))
        c.execute('CREATE TABLE "select"(k TEXT PRIMARY KEY, note TEXT) WITHOUT ROWID')
        c.execute('INSERT INTO "select"(k, note) VALUES (?, ?)', ("K1", "Line A\nLine B"))
        c.execute('CREATE TABLE "weird""name"(a TEXT)')
        c.execute('INSERT INTO "weird""name" VALUES (CAST(? AS TEXT))', ("Caf\xe9".encode("cp1252"),))
        c.execute('CREATE TABLE "a,b=c|d"(x INTEGER)')
        c.execute('INSERT INTO "a,b=c|d" VALUES (7)')
        c.execute('INSERT INTO "a,b=c|d" VALUES (NULL)')
        c.execute('CREATE TABLE ","("" TEXT, " " INTEGER)')
        c.execute('INSERT INTO "," VALUES (\'ok\', 9)')
        c.execute("CREATE TABLE empty_tbl(col1 TEXT, col2 INTEGER)")
        c.execute("CREATE VIRTUAL TABLE rtree_idx USING rtree(id, x0, x1, y0, y1)")
        c.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(body)")
        c.execute("INSERT INTO docs_fts VALUES ('ignored fts text')")

    raw = _sqlite_bytes(build)
    db_file = tmp_path / "transit.sqlite"
    db_file.write_bytes(raw)

    for inp in (given(raw, "transit.sqlite"), Input.from_path(db_file)):
        got = list(SQLITE.read(inp, DEFAULTS))
        assert all(format_locator(p.locator) for p in got)
        headers = [p for p in got if isinstance(p.locator, TableHeader)]
        assert [h.locator.table for h in headers] == [
            "stops", "select", 'weird"name', "a b c d", "table_5", "empty_tbl"
        ]
        assert any(h.text == "stops header: id; code; elev; raw" for h in headers)
        assert any(h.locator == TableHeader("empty_tbl") and h.text == "empty_tbl header: col1; col2" for h in headers)

        stops_rows = [p for p in got if isinstance(p.locator, TableRow) and p.locator.table == "stops"]
        assert [p.locator.row for p in stops_rows] == [1, 2, 3, 4]
        assert stops_rows[0].text == "id: 1\ncode: S1\nelev: 12\nraw: <3 bytes>"
        assert stops_rows[0].fields == (("stops.id", 1), ("stops.code", "S1"), ("stops.elev", 12.0))
        assert "elev: 12.5\nraw: <4 bytes>" in stops_rows[1].text
        assert stops_rows[2].text == "id: 3" and stops_rows[2].fields == (("stops.id", 3),)
        assert "elev: inf" in stops_rows[3].text
        assert all(not (isinstance(v, float) and not math.isfinite(v)) for _, v in stops_rows[3].fields)
        ab_rows = [p for p in got if isinstance(p.locator, TableRow) and p.locator.table == "a b c d"]
        assert [p.locator.row for p in ab_rows] == [1]

        sel_rows = [p for p in got if p.locator == TableRow("select", 1)]
        assert sel_rows[0].text == "k: K1\nnote: Line A Line B"
        weird_rows = [p for p in got if p.locator == TableRow('weird"name', 1)]
        assert weird_rows[0].text == "a: Café"
        punct_rows = [p for p in got if p.locator == TableRow("table_5", 1)]
        assert "column 1: ok" in punct_rows[0].text

    assert SQLITE.resolve(Input.from_path(db_file), TableRow("stops", 1), DEFAULTS) is not None
    inp = given(raw, "transit.sqlite")
    assert SQLITE.resolve(inp, TableHeader("stops"), DEFAULTS) == "stops header: id; code; elev; raw"
    assert SQLITE.resolve(inp, TableHeader("missing"), DEFAULTS) is None
    assert SQLITE.resolve(inp, TableHeader("rtree_idx"), DEFAULTS) is None
    assert SQLITE.resolve(inp, TableRow("stops", 1), DEFAULTS) == "id: 1\ncode: S1\nelev: 12\nraw: <3 bytes>"
    assert SQLITE.resolve(inp, TableRow("a b c d", 2), DEFAULTS) is None
    assert SQLITE.resolve(inp, TableRow("stops", 4), DEFAULTS) is not None
    assert SQLITE.resolve(inp, TableRow("stops", 5), DEFAULTS) is None
    assert SQLITE.resolve(inp, Column("stops.code"), DEFAULTS) == "stops.code"
    assert SQLITE.resolve(inp, Column("empty_tbl.col2"), DEFAULTS) == "empty_tbl.col2"
    assert SQLITE.resolve(inp, Column("stops.missing"), DEFAULTS) is None
    assert SQLITE.resolve(inp, Column("code"), DEFAULTS) is None
    assert SQLITE.resolve(inp, Key("stops.code", "S2"), DEFAULTS) == (
        "id: 2\ncode: S2\nelev: 12.5\nraw: <4 bytes>"
    )
    assert SQLITE.resolve(inp, Key("stops.elev", "12.0"), DEFAULTS) == (
        "id: 1\ncode: S1\nelev: 12\nraw: <3 bytes>"
    )
    assert SQLITE.resolve(inp, Key("stops.code", "NONE"), DEFAULTS) is None
    with pytest.raises(LocatorError, match="ambiguous"):
        SQLITE.resolve(inp, Key("code", "S2"), DEFAULTS)
    assert SQLITE.resolve(inp, Line(1), DEFAULTS) is None
    assert SQLITE.resolve(inp, Entity(1), DEFAULTS) is None


def test_sqlite_single_table_resolves_unqualified_column_and_key() -> None:
    raw = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE parks(id INTEGER PRIMARY KEY, name TEXT)"),
        c.execute("INSERT INTO parks(name) VALUES ('Central'), ('Riverside')"),
    ))
    inp = given(raw, "parks.sqlite")
    assert SQLITE.resolve(inp, Column("name"), DEFAULTS) == "name"
    assert SQLITE.resolve(inp, Column("unknown"), DEFAULTS) is None
    assert SQLITE.resolve(inp, Key("name", "Riverside"), DEFAULTS) == "id: 2\nname: Riverside"


def test_geopackage_reads_wkb_geometries_envelopes_crs_and_wildcard_table() -> None:
    def build(c: sqlite3.Connection) -> None:
        c.execute(
            "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER PRIMARY KEY, "
            "organization TEXT, organization_coordsys_id INTEGER, definition TEXT)"
        )
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('BNG', 27700, 'EPSG', 27700, 'PROJCS[]')")
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Custom Grid', 9001, '', NULL, 'LOCAL')")
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('', 9002, '', NULL, 'LOCAL')")
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Custom Local', 9003, 'NONE', 9003, 'LOCAL')")
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Undefined', 0, 'NONE', 0, 'undefined')")
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Undefined Cart', -1, 'NONE', -1, 'undefined')")
        c.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT, srs_id INTEGER)")
        c.execute("INSERT INTO gpkg_contents VALUES ('TREES', 'features', 27700)")
        c.execute("INSERT INTO gpkg_contents VALUES ('ghost_layer', 'features', 27700)")
        c.execute("INSERT INTO gpkg_contents VALUES (NULL, 'features', 0)")
        c.execute("INSERT INTO gpkg_contents VALUES ('notes', 'attributes', NULL)")
        c.execute("INSERT INTO gpkg_contents VALUES ('tiles_pyr', 'tiles', 27700)")
        c.execute(
            "CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, "
            "geometry_type_name TEXT, srs_id INTEGER, z TINYINT, m TINYINT)"
        )
        c.execute("INSERT INTO gpkg_geometry_columns VALUES ('TREES', 'GEOM', 'GEOMETRY', 27700, 0, 0)")
        c.execute("INSERT INTO gpkg_geometry_columns VALUES ('trees', NULL, 'GEOMETRY', 0, 0, 0)")
        c.execute("CREATE TABLE tiles_pyr (id INTEGER PRIMARY KEY, tile_data BLOB)")
        c.execute("INSERT INTO tiles_pyr VALUES (1, ?)", (b"\x89PNG",))
        c.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
        c.execute("INSERT INTO notes VALUES (1, 'District survey')")
        c.execute("CREATE TABLE trees (fid INTEGER PRIMARY KEY, reference TEXT, geom BLOB, extra_geom BLOB)")

        pt_bng = _gpb(_wkb_point(334100.0, 390200.0), srs_id=27700, env_ind=1,
                      env=(334100.0, 334100.0, 390200.0, 390200.0))
        pt_empty = _gpb(_wkb_point(float("nan"), float("nan"), endian=">"), srs_id=0, endian=">", empty=True)
        line_z = _gpb(_wkb_seq(2, [(1.0, 2.0, 9.0), (5.0, 6.0, 9.0)]), srs_id=9001, env_ind=2, env=(1, 5, 2, 6, 9, 9))
        circ_m = _gpb(_wkb_seq(8, [(10.0, 20.0, 1.0), (30.0, 40.0, 2.0)], endian=">"), srs_id=0, env_ind=3,
                      env=(10, 30, 20, 40, 1, 2))
        # Polygon with hole and ISO ZM point inside MultiPoint
        poly = _gpb(_wkb_poly(3, [[(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)],
                                  [(2, 2), (4, 2), (4, 4), (2, 4), (2, 2)]]), srs_id=-1)
        tri = _gpb(_wkb_poly(17, [[(0, 0), (3, 0), (0, 4), (0, 0)]]), srs_id=27700, env_ind=4,
                   env=(0, 3, 0, 4, 0, 0, 0, 0))
        mp = _gpb(_wkb_coll(4, [_wkb_point(1, 2, dim_code=3001, extra=(3, 4)), _wkb_point(5, 6, srid=27700)]),
                  srs_id=27700)
        mls = _gpb(_wkb_coll(5, [_wkb_seq(2, [(0, 1), (2, 3)])]), srs_id=27700)
        mpoly = _gpb(_wkb_coll(6, [_wkb_poly(3, [[(0, 0), (2, 0), (2, 2), (0, 0)]])]), srs_id=27700)
        gcoll = _gpb(_wkb_coll(7, [_wkb_point(7, 8), _wkb_seq(2, [(9, 10), (11, 12)])]), srs_id=27700)
        ccurve = _gpb(_wkb_coll(9, [_wkb_seq(8, [(0, 0), (1, 1)])]), srs_id=9003)
        cpoly = _gpb(_wkb_coll(10, [_wkb_seq(2, [(0, 0), (2, 0), (2, 2), (0, 0)])]), srs_id=27700)
        mcurve = _gpb(_wkb_coll(11, [_wkb_seq(2, [(1, 1), (3, 3)])]), srs_id=27700)
        msurf = _gpb(_wkb_coll(12, [_wkb_poly(3, [[(0, 0), (4, 0), (4, 4), (0, 0)]])]), srs_id=27700)
        psurf = _gpb(_wkb_coll(15, [_wkb_poly(3, [[(0, 0), (5, 0), (5, 5), (0, 0)]])]), srs_id=27700)
        tin = _gpb(_wkb_coll(16, [_wkb_poly(17, [[(0, 0), (6, 0), (0, 6), (0, 0)]])]), srs_id=27700)
        empty_no_wkb = _gpb(b"", srs_id=27700, empty=True)
        undeclared_gp = _gpb(_wkb_point(99.0, 101.0), srs_id=27700)

        rows = [
            ("TPO1", pt_bng, undeclared_gp),
            ("TPO2", pt_empty, None),
            ("TPO3", line_z, None),
            ("TPO4", circ_m, None),
            ("TPO5", poly, None),
            ("TPO6", tri, None),
            ("TPO7", mp, None),
            ("TPO8", mls, None),
            ("TPO9", mpoly, None),
            ("TPO10", gcoll, None),
            ("TPO11", ccurve, None),
            ("TPO12", cpoly, None),
            ("TPO13", mcurve, None),
            ("TPO14", msurf, None),
            ("TPO15", psurf, None),
            ("TPO16", tin, None),
            ("TPO17", empty_no_wkb, None),
            ("TPO18", None, None),
        ]
        for ref, g1, g2 in rows:
            c.execute("INSERT INTO trees(reference, geom, extra_geom) VALUES (?, ?, ?)", (ref, g1, g2))

    raw = _with_app_id(_sqlite_bytes(build), b"GPKG")
    inp = given(raw, "trees.gpkg")
    got = list(GPKG.read(inp, DEFAULTS))
    assert not any(isinstance(p.locator, TableHeader) and p.locator.table.startswith(("gpkg_", "tiles_pyr"))
                   for p in got)
    tree_pieces = [p for p in got if isinstance(p.locator, TableRow) and p.locator.table == "trees"]
    assert len(tree_pieces) == 18

    assert "geometry: Point with 1 point (EPSG:27700)\nbbox: 334100, 390200, 334100, 390200" in tree_pieces[0].text
    assert "geometry: Point with 1 point (EPSG:27700)\nbbox: 99, 101, 99, 101" in tree_pieces[0].text
    assert tree_pieces[0].fields == (("trees.fid", 1), ("trees.reference", "TPO1"))
    assert "geometry: Point with 0 points\n" not in tree_pieces[1].text
    assert tree_pieces[1].text.endswith("geometry: Point with 0 points")
    assert "geometry: LineString with 2 points (Custom Grid)\nbbox: 1, 2, 5, 6" in tree_pieces[2].text
    assert "geometry: CircularString with 2 points\nbbox: 10, 20, 30, 40" in tree_pieces[3].text
    assert "geometry: Polygon with 10 points\nbbox: 0, 0, 10, 10" in tree_pieces[4].text
    assert "geometry: Triangle with 4 points (EPSG:27700)\nbbox: 0, 0, 3, 4" in tree_pieces[5].text
    assert "geometry: MultiPoint with 2 points (EPSG:27700)\nbbox: 1, 2, 5, 6" in tree_pieces[6].text
    assert "geometry: MultiLineString with 2 points (EPSG:27700)" in tree_pieces[7].text
    assert "geometry: MultiPolygon with 4 points (EPSG:27700)" in tree_pieces[8].text
    assert "geometry: GeometryCollection with 3 points (EPSG:27700)\nbbox: 7, 8, 11, 12" in tree_pieces[9].text
    assert "geometry: CompoundCurve with 2 points (Custom Local)" in tree_pieces[10].text
    assert "geometry: CurvePolygon with 4 points (EPSG:27700)" in tree_pieces[11].text
    assert "geometry: MultiCurve with 2 points (EPSG:27700)" in tree_pieces[12].text
    assert "geometry: MultiSurface with 4 points (EPSG:27700)" in tree_pieces[13].text
    assert "geometry: PolyhedralSurface with 4 points (EPSG:27700)" in tree_pieces[14].text
    assert "geometry: TIN with 4 points (EPSG:27700)" in tree_pieces[15].text
    assert "geometry: empty with 0 points (EPSG:27700)" in tree_pieces[16].text
    assert "geometry: none" in tree_pieces[17].text

    assert GPKG.resolve(inp, Column("*.reference"), DEFAULTS) == "*.reference"
    assert "reference: TPO1" in (GPKG.resolve(inp, Key("*.reference", "TPO1"), DEFAULTS) or "")
    assert GPKG.resolve(inp, Column("*.missing"), DEFAULTS) is None

    two_feat = _with_app_id(_sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT)"),
        c.execute("INSERT INTO gpkg_contents VALUES ('a', 'features'), ('b', 'features')"),
        c.execute("CREATE TABLE a (reference TEXT)"),
        c.execute("INSERT INTO a VALUES ('X')"),
        c.execute("CREATE TABLE b (reference TEXT)"),
        c.execute("INSERT INTO b VALUES ('Y')"),
    )), b"GPKG")
    assert GPKG.resolve(given(two_feat, "two.gpkg"), Column("*.reference"), DEFAULTS) is None
    assert GPKG.resolve(given(two_feat, "two.gpkg"), Key("*.reference", "X"), DEFAULTS) is None
    assert GPKG.resolve(given(two_feat, "two.gpkg"), Key("a.missing", "X"), DEFAULTS) is None


def test_sqlite_damaged_encoding_and_corrupt_geopackage_errors(tmp_path: Path) -> None:
    for bad in (b"", b"not sqlite", b"SQLite format 3\x00bad payload", b"SQLite format 3\x00" + b"\xff" * 200):
        with pytest.raises(ReadError) as err:
            list(SQLITE.read(given(bad, "bad.sqlite"), DEFAULTS))
        assert err.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            SQLITE.resolve(given(bad, "bad.sqlite"), TableHeader("t"), DEFAULTS)
        assert err_res.value.kind == "damaged"

    missing = Input("missing.sqlite", 100, lambda: io.BytesIO(b"SQLite format 3\x00" + b"\x00" * 84),
                    path=tmp_path / "missing.sqlite")
    with pytest.raises(ReadError) as err_missing:
        list(SQLITE.read(missing, DEFAULTS))
    assert err_missing.value.kind == "damaged"

    empty_db = _sqlite_bytes(lambda c: None)
    tiles_only = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_id INTEGER PRIMARY KEY)"),
        c.execute("CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT)"),
        c.execute("INSERT INTO gpkg_contents VALUES ('t', 'tiles')"),
        c.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)"),
    ))
    for db in (empty_db, tiles_only):
        with pytest.raises(ReadError) as err_empty:
            list(GPKG.read(given(db, "empty.gpkg"), DEFAULTS))
        assert err_empty.value.kind == "damaged"
        with pytest.raises(ReadError) as err_empty_res:
            GPKG.resolve(given(db, "empty.gpkg"), TableHeader("t"), DEFAULTS)
        assert err_empty_res.value.kind == "damaged"

    bad_utf8 = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t (v TEXT)"),
        c.execute("INSERT INTO t VALUES (CAST(? AS TEXT))", (b"\xff\xfe",)),
    ))
    with pytest.raises(ReadError) as err_enc:
        list(SQLITE.read(given(bad_utf8, "badenc.sqlite"), settings(text_encodings=("utf-8",))))
    assert err_enc.value.kind == "encoding"

    def wrap_geom(blob: bytes) -> bytes:
        def build(c: sqlite3.Connection) -> None:
            c.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, srs_id INTEGER)")
            c.execute("INSERT INTO gpkg_geometry_columns VALUES ('feat', 'geom', 0)")
            c.execute("CREATE TABLE feat (id INTEGER PRIMARY KEY, geom BLOB)")
            c.execute("INSERT INTO feat VALUES (1, ?)", (blob,))
        return _sqlite_bytes(build)

    corrupt_blobs = [
        b"XX\x00\x01\x00\x00\x00\x00",
        struct.pack("<2sBBi", b"GP", 0, (7 << 1) | 1, 0),
        struct.pack("<2sBBi", b"GP", 0, (1 << 1) | 1, 0) + b"\x00" * 8,
        struct.pack("<2sBBi4d", b"GP", 0, (1 << 1) | 1, 0, float("inf"), 0, 0, 0) + _wkb_point(1, 2),
        struct.pack("<2sBBi", b"GP", 0, 1, 0),
        _gpb(b"\x02\x01\x00\x00\x00"),
        _gpb(b"\x01\x01\x00\x00\x00\x00"),
        _gpb(_wkb_point(float("inf"), 1.0)),
        _gpb(_wkb_point(float("nan"), 1.0)),
        _gpb(_wkb_seq(2, [(float("nan"), 1.0), (2.0, 3.0)])),
        _gpb(struct.pack("<BI", 1, 99)),
        _gpb(struct.pack("<BII", 1, 2, 1000)),
        _gpb(struct.pack("<BII", 1, 3, 1000)),
        _gpb(struct.pack("<BII", 1, 7, 1000)),
        _gpb(_wkb_coll(7, [_wkb_coll(7, [_wkb_coll(7, [_wkb_point(1, 2)])])])),
    ]
    cfg = settings(max_markup_depth=2)
    for blob in corrupt_blobs:
        with pytest.raises(ReadError) as err_geom:
            list(GPKG.read(given(wrap_geom(blob), "badgeom.gpkg"), cfg))
        assert err_geom.value.kind == "damaged"


def test_sqlite_exact_limits_and_chunk_boundary_mutants() -> None:
    small = _sqlite_bytes(lambda c: c.execute("CREATE TABLE a(x INTEGER)"))
    size = len(small)
    assert len(list(SQLITE.read(given(small, "ok.sqlite"), settings(max_sqlite_bytes=size)))) == 1
    with pytest.raises(ReadError) as err_bytes:
        list(SQLITE.read(given(small, "big.sqlite"), settings(max_sqlite_bytes=size - 1)))
    assert err_bytes.value.kind == "too_large"

    three_tables = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t1(x INTEGER)"),
        c.execute("CREATE TABLE t2(x INTEGER)"),
        c.execute("CREATE TABLE t3(x INTEGER)"),
    ))
    assert len(list(SQLITE.read(given(three_tables, "t.sqlite"), settings(max_sqlite_tables=3)))) == 3
    with pytest.raises(ReadError) as err_tables:
        list(SQLITE.read(given(three_tables, "t.sqlite"), settings(max_sqlite_tables=2)))
    assert err_tables.value.kind == "too_large"
    with pytest.raises(ReadError) as err_tables_res:
        SQLITE.resolve(given(three_tables, "t.sqlite"), TableHeader("t1"), settings(max_sqlite_tables=2))
    assert err_tables_res.value.kind == "too_large"

    five_rows = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE r1(v TEXT)"),
        c.executemany("INSERT INTO r1 VALUES (?)", [("a",), ("b",), ("c",)]),
        c.execute("CREATE TABLE r2(v TEXT)"),
        c.executemany("INSERT INTO r2 VALUES (?)", [("d",), ("e",)]),
    ))
    inp_rows = given(five_rows, "rows.sqlite")
    assert len(list(SQLITE.read(inp_rows, settings(max_sqlite_rows=5)))) == 7
    assert SQLITE.resolve(inp_rows, TableRow("r2", 2), settings(max_sqlite_rows=5)) == "v: e"
    with pytest.raises(ReadError) as err_rows:
        list(SQLITE.read(inp_rows, settings(max_sqlite_rows=4)))
    assert err_rows.value.kind == "too_large"
    with pytest.raises(ReadError) as err_rows_res:
        SQLITE.resolve(inp_rows, TableRow("r2", 2), settings(max_sqlite_rows=4))
    assert err_rows_res.value.kind == "too_large"

    chunk_db = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE c(v TEXT)"),
        c.execute("INSERT INTO c VALUES (?)", ("1234567",)),
    ))
    # Row text is "v: 1234567" (length 10).
    exact_chunks = list(SQLITE.read(given(chunk_db, "c.sqlite"), settings(max_chunk_chars=10)))
    row_exact = [p for p in exact_chunks if isinstance(p.locator, TableRow)]
    assert len(row_exact) == 1 and row_exact[0].continued is False and row_exact[0].fields == (("c.v", "1234567"),)

    split_chunks = list(SQLITE.read(given(chunk_db, "c.sqlite"), settings(max_chunk_chars=9)))
    row_split = [p for p in split_chunks if isinstance(p.locator, TableRow)]
    assert len(row_split) == 2
    assert row_split[0].text == "v: 123456" and row_split[0].fields == (("c.v", "1234567"),)
    assert row_split[0].continued is False
    assert row_split[1].text == "7" and row_split[1].fields == () and row_split[1].continued is True


def _make_wal_db(db_path: Path) -> bytes:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t(x INTEGER)")
    conn.execute("INSERT INTO t VALUES (42)")
    conn.commit()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()
    for suffix in ("-wal", "-shm"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)
    return db_path.read_bytes()


def test_sqlite_wal_database_by_path_creates_no_sidecar_files(tmp_path: Path) -> None:
    db_path = tmp_path / "w.sqlite"
    raw = _make_wal_db(db_path)
    assert raw[18] == 2 and raw[19] == 2
    inp = Input.from_path(db_path)
    with _open_db(inp, DEFAULTS):
        assert [p.name for p in tmp_path.iterdir()] == ["w.sqlite"]
    got = list(SQLITE.read(inp, DEFAULTS))
    assert [p.text for p in got] == ["t header: x", "x: 42"]
    assert SQLITE.resolve(inp, TableRow("t", 1), DEFAULTS) == "x: 42"
    assert [p.name for p in tmp_path.iterdir()] == ["w.sqlite"]


def test_sqlite_wal_database_from_bytes_reads_cleanly(tmp_path: Path) -> None:
    raw = _make_wal_db(tmp_path / "w.sqlite")
    inp = given(raw, "w.sqlite")
    got = list(SQLITE.read(inp, DEFAULTS))
    assert [p.text for p in got] == ["t header: x", "x: 42"]
    assert SQLITE.resolve(inp, TableRow("t", 1), DEFAULTS) == "x: 42"


def test_sqlite_mode_ro_never_creates_missing_file_on_disk(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.sqlite"
    inp = Input("missing.sqlite", 100, lambda: io.BytesIO(b"SQLite format 3\x00" + b"\x00" * 84), path=missing_path)
    with pytest.raises(ReadError) as err:
        list(SQLITE.read(inp, DEFAULTS))
    assert err.value.kind == "damaged"
    assert not missing_path.exists()


def test_sqlite_mode_ro_blocks_writes_even_if_query_only_disabled(tmp_path: Path) -> None:
    db_path = tmp_path / "ro.sqlite"
    db_path.write_bytes(_sqlite_bytes(lambda c: c.execute("CREATE TABLE t(x INTEGER)")))
    with _open_db(Input.from_path(db_path), DEFAULTS) as conn:
        conn.execute("PRAGMA query_only = OFF")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO t VALUES (2)")


def test_sqlite_query_only_blocks_writes_on_deserialized_db() -> None:
    raw = _sqlite_bytes(lambda c: c.execute("CREATE TABLE t(x INTEGER)"))
    with _open_db(given(raw, "mem.sqlite"), DEFAULTS) as conn:
        assert conn.execute("PRAGMA query_only").fetchone() == (1,)
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("INSERT INTO t VALUES (2)")


def test_sqlite_trusted_schema_off_blocks_unsafe_schema_functions() -> None:
    cm = sqlite3.connect(":memory:")
    cm.create_function("myfn", 0, lambda: 99, deterministic=True)
    cm.execute("CREATE TABLE t(id INT, g INT GENERATED ALWAYS AS (myfn()) VIRTUAL)")
    cm.execute("INSERT INTO t(id) VALUES (1)")
    raw = cm.serialize()
    cm.close()
    with _open_db(given(raw, "fn.sqlite"), DEFAULTS) as conn:
        conn.create_function("myfn", 0, lambda: 99, deterministic=True)
        assert conn.execute("PRAGMA trusted_schema").fetchone() == (0,)
        with pytest.raises(sqlite3.DatabaseError, match="unsafe"):
            conn.execute("SELECT id, g FROM t").fetchall()


def test_sqlite_defensive_setlimit_and_mmap_zero(tmp_path: Path) -> None:
    db_path = tmp_path / "hard.sqlite"
    db_path.write_bytes(_sqlite_bytes(lambda c: c.execute("CREATE TABLE t(x INTEGER)")))
    with _open_db(Input.from_path(db_path), DEFAULTS) as conn:
        assert conn.getconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE) is True
        conn.execute("PRAGMA query_only = OFF")
        conn.execute("PRAGMA writable_schema = ON")
        with pytest.raises(sqlite3.DatabaseError, match="sqlite_master may not be modified"):
            conn.execute("DELETE FROM sqlite_master WHERE name = 't'")
        assert conn.execute("PRAGMA mmap_size").fetchone() == (0,)
        assert conn.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) == DEFAULTS.max_sqlite_value_bytes
        assert conn.getlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH) == DEFAULTS.max_sqlite_sql_bytes
        assert conn.getlimit(sqlite3.SQLITE_LIMIT_COLUMN) == DEFAULTS.max_sqlite_columns
        assert conn.getlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH) == DEFAULTS.max_sqlite_expr_depth

    cfg = settings(
        max_sqlite_value_bytes=DEFAULTS.max_sqlite_value_bytes // 2,
        max_sqlite_sql_bytes=DEFAULTS.max_sqlite_sql_bytes // 2,
        max_sqlite_columns=DEFAULTS.max_sqlite_columns - 100,
        max_sqlite_expr_depth=DEFAULTS.max_sqlite_expr_depth // 2,
    )
    with _open_db(Input.from_path(db_path), cfg) as conn:
        assert conn.getlimit(sqlite3.SQLITE_LIMIT_LENGTH) == cfg.max_sqlite_value_bytes
        assert conn.getlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH) == cfg.max_sqlite_sql_bytes
        assert conn.getlimit(sqlite3.SQLITE_LIMIT_COLUMN) == cfg.max_sqlite_columns
        assert conn.getlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH) == cfg.max_sqlite_expr_depth


def test_gpkg_srs_id_as_text_or_float_is_skipped_without_crash() -> None:
    def build(c: sqlite3.Connection) -> None:
        c.execute(
            "CREATE TABLE gpkg_spatial_ref_sys "
            "(srs_name TEXT, srs_id, organization TEXT, organization_coordsys_id)"
        )
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Bad Text SRS', 'EPSG:4326', 'EPSG', 4326)")
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Bad Real SRS', 4326.5, 'EPSG', 4326)")
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('BNG', 27700, 'EPSG', 27700)")
        c.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, srs_id INTEGER)")
        c.execute("INSERT INTO gpkg_geometry_columns VALUES ('pts', 'geom', 27700)")
        c.execute("CREATE TABLE pts (id INTEGER PRIMARY KEY, geom BLOB)")
        c.execute("INSERT INTO pts VALUES (1, ?)", (_gpb(_wkb_point(10, 20), srs_id=27700),))

    raw = _with_app_id(_sqlite_bytes(build), b"GPKG")
    got = list(GPKG.read(given(raw, "srs_text.gpkg"), DEFAULTS))
    rows = [p for p in got if isinstance(p.locator, TableRow)]
    assert len(rows) == 1 and "(EPSG:27700)" in rows[0].text


def test_gpkg_org_coordsys_id_as_text_falls_back_to_srs_name() -> None:
    def build(c: sqlite3.Connection) -> None:
        c.execute(
            "CREATE TABLE gpkg_spatial_ref_sys "
            "(srs_name TEXT, srs_id INTEGER, organization TEXT, organization_coordsys_id)"
        )
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Fallback Grid', 9101, 'EPSG', '27700')")
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('', 9102, 'EPSG', 'bad')")
        c.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, srs_id INTEGER)")
        c.execute("INSERT INTO gpkg_geometry_columns VALUES ('pts', 'geom', 9101)")
        c.execute("CREATE TABLE pts (id INTEGER PRIMARY KEY, geom BLOB)")
        c.execute("INSERT INTO pts VALUES (1, ?)", (_gpb(_wkb_point(1, 2), srs_id=9101),))
        c.execute("INSERT INTO pts VALUES (2, ?)", (_gpb(_wkb_point(3, 4), srs_id=9102),))

    raw = _with_app_id(_sqlite_bytes(build), b"GPKG")
    got = list(GPKG.read(given(raw, "org_text.gpkg"), DEFAULTS))
    rows = [p for p in got if isinstance(p.locator, TableRow)]
    assert "(Fallback Grid)" in rows[0].text
    assert "(" not in rows[1].text


def test_gpkg_meta_tables_skip_non_text_and_undecodable_blobs() -> None:
    def build(c: sqlite3.Connection) -> None:
        c.execute(
            "CREATE TABLE gpkg_spatial_ref_sys "
            "(srs_name, srs_id, organization, organization_coordsys_id)"
        )
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES (?, 9201, ?, 9201)", (b"\x81\x8d", b"\x81\x8d"))
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES (123, 9202, 456, 9202)")
        c.execute("CREATE TABLE gpkg_contents (table_name, data_type)")
        c.execute("INSERT INTO gpkg_contents VALUES (123, 'tiles'), (?, 'features')", (b"\x81\x8d",))
        c.execute("CREATE TABLE gpkg_geometry_columns (table_name, column_name)")
        c.execute("INSERT INTO gpkg_geometry_columns VALUES (123, 'geom'), ('pts', ?)", (b"\x81\x8d",))
        c.execute("CREATE TABLE pts (id INTEGER PRIMARY KEY, name TEXT)")
        c.execute("INSERT INTO pts VALUES (1, 'Oak')")

    raw = _with_app_id(_sqlite_bytes(build), b"GPKG")
    got = list(GPKG.read(given(raw, "meta_odd.gpkg"), settings(text_encodings=("utf-8",))))
    assert [p.text for p in got] == ["pts header: id; name", "id: 1\nname: Oak"]


def test_sqlite_table_locator_disambiguates_cleaned_name_collision() -> None:
    raw = _sqlite_bytes(lambda c: (
        c.execute('CREATE TABLE "a|b"(x INTEGER)'),
        c.execute('INSERT INTO "a|b" VALUES (1)'),
        c.execute('CREATE TABLE "a b"(x INTEGER)'),
        c.execute('INSERT INTO "a b" VALUES (2)'),
    ))
    inp = given(raw, "collide.sqlite")
    got = list(SQLITE.read(inp, DEFAULTS))
    headers = [p.locator.table for p in got if isinstance(p.locator, TableHeader)]
    assert headers == ["a b (2)", "a b"]
    for piece in got:
        assert SQLITE.resolve(inp, piece.locator, DEFAULTS) == piece.text


def test_sqlite_table_locator_disambiguates_fallback_table_n_collision() -> None:
    raw = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE table_1(x INTEGER)"),
        c.execute("INSERT INTO table_1 VALUES (10)"),
        c.execute('CREATE TABLE "|"(x INTEGER)'),
        c.execute('INSERT INTO "|" VALUES (20)'),
        c.execute("CREATE TABLE table_2(x INTEGER)"),
        c.execute("INSERT INTO table_2 VALUES (30)"),
    ))
    inp = given(raw, "fallback_collide.sqlite")
    got = list(SQLITE.read(inp, DEFAULTS))
    headers = [p.locator.table for p in got if isinstance(p.locator, TableHeader)]
    assert headers == ["table_1", "table_3", "table_2"]
    for piece in got:
        assert SQLITE.resolve(inp, piece.locator, DEFAULTS) == piece.text


def test_sqlite_ambiguous_table_dot_column_across_tables_raises_damaged() -> None:
    raw = _sqlite_bytes(lambda c: (
        c.execute('CREATE TABLE "a"("b.c" TEXT)'),
        c.execute('INSERT INTO "a" VALUES (\'one\')'),
        c.execute('CREATE TABLE "a.b"(c TEXT)'),
        c.execute('INSERT INTO "a.b" VALUES (\'two\')'),
    ))
    inp = given(raw, "ambig_multi.sqlite")
    with pytest.raises(ReadError) as err_read:
        list(SQLITE.read(inp, DEFAULTS))
    assert err_read.value.kind == "damaged"
    with pytest.raises(ReadError) as err_res:
        SQLITE.resolve(inp, Key("a.b.c", "one"), DEFAULTS)
    assert err_res.value.kind == "damaged"


def test_sqlite_ambiguous_single_table_self_prefixed_column_raises_damaged() -> None:
    raw = _sqlite_bytes(lambda c: (
        c.execute('CREATE TABLE "a"(b TEXT, "a.b" TEXT)'),
        c.execute('INSERT INTO "a" VALUES (\'x\', \'y\')'),
    ))
    inp = given(raw, "ambig_single.sqlite")
    with pytest.raises(ReadError) as err_read:
        list(SQLITE.read(inp, DEFAULTS))
    assert err_read.value.kind == "damaged"
    with pytest.raises(ReadError) as err_res:
        SQLITE.resolve(inp, Key("a.b", "x"), DEFAULTS)
    assert err_res.value.kind == "damaged"


def test_sqlite_dotted_table_without_collision_resolves_later_table() -> None:
    raw = _sqlite_bytes(lambda c: (
        c.execute('CREATE TABLE "a.b"(z TEXT)'),
        c.execute('INSERT INTO "a.b" VALUES (\'skip\')'),
        c.execute('CREATE TABLE "a"("b.c" TEXT)'),
        c.execute('INSERT INTO "a" VALUES (\'ok\')'),
    ))
    inp = given(raw, "dots.sqlite")
    assert SQLITE.resolve(inp, Column("a.b.c"), DEFAULTS) == "a.b.c"
    assert SQLITE.resolve(inp, Key("a.b.c", "ok"), DEFAULTS) == "b.c: ok"


def test_sqlite_key_matches_integer_valued_real_column() -> None:
    raw = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(x REAL)"),
        c.execute("INSERT INTO t VALUES (3.0)"),
    ))
    inp = given(raw, "real_key.sqlite")
    rows = [p for p in SQLITE.read(inp, DEFAULTS) if isinstance(p.locator, TableRow)]
    assert rows[0].text == "x: 3"
    assert SQLITE.resolve(inp, Key("t.x", "3"), DEFAULTS) == "x: 3"


def test_gpkg_point_count_singular_and_plural_grammar() -> None:
    def build(c: sqlite3.Connection) -> None:
        c.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
        c.execute("INSERT INTO gpkg_geometry_columns VALUES ('g', 'geom')")
        c.execute("CREATE TABLE g (id INTEGER PRIMARY KEY, geom BLOB)")
        c.execute("INSERT INTO g VALUES (1, ?)", (_gpb(_wkb_point(1, 2), srs_id=0),))
        c.execute("INSERT INTO g VALUES (2, ?)", (_gpb(_wkb_point(float("nan"), float("nan")), srs_id=0),))
        c.execute("INSERT INTO g VALUES (3, ?)", (_gpb(_wkb_seq(2, [(0, 0), (1, 1)]), srs_id=0),))

    raw = _with_app_id(_sqlite_bytes(build), b"GPKG")
    rows = [p for p in GPKG.read(given(raw, "grammar.gpkg"), DEFAULTS) if isinstance(p.locator, TableRow)]
    assert "geometry: Point with 1 point\n" in rows[0].text
    assert rows[1].text.endswith("geometry: Point with 0 points")
    assert "geometry: LineString with 2 points\n" in rows[2].text


def test_sqlite_reads_table_with_1200_columns() -> None:
    cols = ", ".join(f"c{i}" for i in range(1200))
    raw = _sqlite_bytes(lambda c: (
        c.execute(f"CREATE TABLE wide({cols})"),
        c.execute("INSERT INTO wide(c0, c599, c1199) VALUES (10, 'mid', ?)", (b"\x01\x02",)),
    ))
    inp = given(raw, "wide.sqlite")
    got = list(SQLITE.read(inp, DEFAULTS))
    text = "".join(p.text for p in got if isinstance(p.locator, TableRow))
    assert "c0: 10\nc599: mid\nc1199: <2 bytes>" in text
    resolved = SQLITE.resolve(inp, Key("wide.c599", "mid"), DEFAULTS) or ""
    assert "c0: 10" in resolved and "c599: mid" in resolved


def test_sqlite_oversized_70mb_value_and_exact_value_limit_raise_too_large(tmp_path: Path) -> None:
    db_path = tmp_path / "bigval.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE t(id INT, big BLOB)")
    conn.execute("INSERT INTO t VALUES (1, zeroblob(70000000))")
    conn.commit()
    conn.close()
    assert db_path.stat().st_size < DEFAULTS.max_sqlite_bytes
    inp_big = Input.from_path(db_path)
    with pytest.raises(ReadError) as err_read:
        list(SQLITE.read(inp_big, DEFAULTS))
    assert err_read.value.kind == "too_large"
    with pytest.raises(ReadError) as err_res:
        SQLITE.resolve(inp_big, TableRow("t", 1), DEFAULTS)
    assert err_res.value.kind == "too_large"

    exact_raw = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(v BLOB)"),
        c.execute("INSERT INTO t VALUES (zeroblob(1000))"),
    ))
    inp_exact = given(exact_raw, "exactval.sqlite")
    assert len(list(SQLITE.read(inp_exact, settings(max_sqlite_value_bytes=1000)))) == 2
    with pytest.raises(ReadError) as err_val:
        list(SQLITE.read(inp_exact, settings(max_sqlite_value_bytes=999)))
    assert err_val.value.kind == "too_large"


def test_sqlite_column_limit_exact_boundary_raises_too_large() -> None:
    cols = ", ".join(f"c{i} INT" for i in range(10))
    raw = _sqlite_bytes(lambda c: (
        c.execute(f"CREATE TABLE t({cols})"),
        c.execute("INSERT INTO t(c0) VALUES (1)"),
    ))
    inp = given(raw, "cols.sqlite")
    assert len(list(SQLITE.read(inp, settings(max_sqlite_columns=10)))) == 2
    with pytest.raises(ReadError) as err:
        list(SQLITE.read(inp, settings(max_sqlite_columns=9)))
    assert err.value.kind == "too_large"


def test_sqlite_sql_length_limit_raises_too_large() -> None:
    cols = ", ".join(f"column_name_{i} INT" for i in range(20))
    raw = _sqlite_bytes(lambda c: (
        c.execute(f"CREATE TABLE t({cols})"),
        c.execute("INSERT INTO t(column_name_0) VALUES (1)"),
    ))
    with pytest.raises(ReadError) as err:
        list(SQLITE.read(given(raw, "sql_len.sqlite"), settings(max_sqlite_sql_bytes=120)))
    assert err.value.kind == "too_large"


def test_sqlite_expr_depth_limit_raises_too_large() -> None:
    expr = " + ".join(["x"] * 25)
    raw = _sqlite_bytes(lambda c: (
        c.execute(f"CREATE TABLE t(x INT, g INT GENERATED ALWAYS AS ({expr}) VIRTUAL)"),
        c.execute("INSERT INTO t(x) VALUES (1)"),
    ))
    inp = given(raw, "expr.sqlite")
    assert len(list(SQLITE.read(inp, DEFAULTS))) == 2
    with pytest.raises(ReadError) as err:
        list(SQLITE.read(inp, settings(max_sqlite_expr_depth=10)))
    assert err.value.kind == "too_large"


def test_sqlite_corrupt_schema_on_table_named_too_large_raises_damaged() -> None:
    bad_names = (
        "too large",
        "too many columns",
        "too many columns on x",
        "Expression tree is too large (maximum depth 5)",
        "a) - string or blob too big",
        "foo) - too many columns on bar",
    )
    for bad_name in bad_names:
        def corrupt(conn: sqlite3.Connection, tbl: str = bad_name) -> None:
            q = '"' + tbl.replace('"', '""') + '"'
            conn.execute(f"CREATE TABLE {q}(x INT)")
            conn.execute("PRAGMA writable_schema = ON")
            conn.execute(
                "UPDATE sqlite_master SET sql = ? WHERE name = ?",
                (f"CREATE TABLE {q}(BROKEN ???", tbl),
            )
            conn.execute("PRAGMA writable_schema = OFF")

        inp = given(_sqlite_bytes(corrupt), "corrupt_named.sqlite")
        with pytest.raises(ReadError) as err_read:
            list(SQLITE.read(inp, DEFAULTS))
        assert err_read.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            SQLITE.resolve(inp, TableRow(bad_name, 1), DEFAULTS)
        assert err_res.value.kind == "damaged"

    idx_raw = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(a,b,c,d,e)"),
        c.execute("CREATE INDEX idx ON t(a,b,c,d,e,a+b,c+d)"),
    ))
    with pytest.raises(ReadError) as err_idx:
        list(SQLITE.read(given(idx_raw, "idx.sqlite"), settings(max_sqlite_columns=6)))
    assert err_idx.value.kind == "too_large"


def test_sqlite_oserror_and_error_codes_in_limit_classification() -> None:
    opens = 0

    def fail_on_read():
        nonlocal opens
        opens += 1
        if opens == 1:
            return io.BytesIO(b"SQLite format 3\x00" + b"\x00" * 84)
        raise OSError("string or blob too big")

    inp = Input("io_fail.sqlite", 100, fail_on_read)
    with pytest.raises(ReadError) as err_io:
        list(SQLITE.read(inp, DEFAULTS))
    assert err_io.value.kind == "damaged"

    class _TaggedOSError(OSError):
        pass

    os_err = _TaggedOSError("too large")
    os_err.sqlite_errorcode = sqlite3.SQLITE_TOOBIG
    assert _is_sqlite_limit_error(os_err) is False

    toobig = sqlite3.OperationalError("custom")
    toobig.sqlite_errorcode = sqlite3.SQLITE_TOOBIG
    assert _is_sqlite_limit_error(toobig) is True

    for msg in (
        "too many columns on t",
        "too many columns in result set",
        "Expression tree is too large (maximum depth 10)",
    ):
        err = sqlite3.OperationalError(msg)
        err.sqlite_errorcode = sqlite3.SQLITE_ERROR
        assert _is_sqlite_limit_error(err) is True

    for msg in (
        "no such table: too many columns on t",
        'near "Expression tree is too large (maximum depth 5)": syntax error',
    ):
        err = sqlite3.OperationalError(msg)
        err.sqlite_errorcode = sqlite3.SQLITE_ERROR
        assert _is_sqlite_limit_error(err) is False


def test_sqlite_query_sql_length_limit_raises_too_large() -> None:
    cols = ",".join(f"c{i}" for i in range(16))
    raw = _sqlite_bytes(lambda c: (
        c.execute(f"CREATE TABLE t({cols})"),
        c.execute("INSERT INTO t(c0) VALUES (1)"),
    ))
    with pytest.raises(ReadError) as err:
        list(SQLITE.read(given(raw, "qlen.sqlite"), settings(max_sqlite_sql_bytes=85)))
    assert err.value.kind == "too_large"


def test_sqlite_limit_settings_enforce_maxima_boundaries(tmp_path: Path) -> None:
    int32_max = 2_147_483_647
    bounds = (
        ("max_sqlite_value_bytes", int32_max),
        ("max_sqlite_sql_bytes", int32_max),
        ("max_sqlite_columns", 2000),
        ("max_sqlite_expr_depth", 1000),
    )
    raw = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(x INT)"),
        c.execute("INSERT INTO t VALUES (1)"),
    ))
    for name, limit_max in bounds:
        cfg_ok = tmp_path / f"{name}_ok.toml"
        cfg_ok.write_text(f"[readers]\n{name} = {limit_max}\n", encoding="utf-8")
        loaded = load_reader_settings(cfg_ok)
        assert getattr(loaded, name) == limit_max
        assert len(list(SQLITE.read(given(raw, "ok.sqlite"), loaded))) == 2

        cfg_over = tmp_path / f"{name}_over.toml"
        cfg_over.write_text(f"[readers]\n{name} = {limit_max + 1}\n", encoding="utf-8")
        with pytest.raises(ConfigError, match=rf"{name} must be at most {limit_max}"):
            load_reader_settings(cfg_over)

    cfg_bytes = tmp_path / "bytes_over_2g.toml"
    cfg_bytes.write_text(f"[readers]\nmax_sqlite_bytes = {int32_max + 1}\n", encoding="utf-8")
    assert load_reader_settings(cfg_bytes).max_sqlite_bytes == int32_max + 1


def test_sqlite_corrupt_schema_spoofing_limit_messages_raises_damaged() -> None:
    col = '"a) - Expression tree is too large (maximum depth 5)"'
    cases = (
        ("x) - Expression tree is too large (maximum depth 5", "BOGUS"),
        ("a)) - too many columns on a", "BOGUS"),
        ("t", f"CREATE TABLE t({col} INT, {col} INT)"),
    )
    for tbl_name, bad_sql in cases:
        def build(conn: sqlite3.Connection, nm: str = tbl_name, sql: str = bad_sql) -> None:
            conn.execute("CREATE TABLE t(x INT)")
            conn.execute("PRAGMA writable_schema = ON")
            conn.execute("UPDATE sqlite_master SET name = ?, tbl_name = ?, sql = ?", (nm, nm, sql))
            conn.execute("PRAGMA writable_schema = OFF")

        inp = given(_sqlite_bytes(build), "spoof.sqlite")
        with pytest.raises(ReadError) as err_read:
            list(SQLITE.read(inp, DEFAULTS))
        assert err_read.value.kind == "damaged"
        with pytest.raises(ReadError) as err_res:
            SQLITE.resolve(inp, TableRow("t", 1), DEFAULTS)
        assert err_res.value.kind == "damaged"


def test_sqlite_corrupt_schema_with_bogus_sql_and_megabyte_name_raises_damaged() -> None:
    bogus_raw = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(x INT)"),
        c.execute("PRAGMA writable_schema = ON"),
        c.execute("UPDATE sqlite_master SET sql = 'BOGUS' WHERE name = 't'"),
    ))
    for op in (
        lambda: list(SQLITE.read(given(bogus_raw, "bogus.sqlite"), DEFAULTS)),
        lambda: SQLITE.resolve(given(bogus_raw, "bogus.sqlite"), TableRow("t", 1), DEFAULTS),
    ):
        with pytest.raises(ReadError) as err:
            op()
        assert err.value.kind == "damaged"

    long_name = "a" * 1_000_000
    long_raw = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(x INT)"),
        c.execute("PRAGMA writable_schema = ON"),
        c.execute("UPDATE sqlite_master SET name = ?, tbl_name = ?, sql = 'BOGUS'", (long_name, long_name)),
    ))
    with pytest.raises(ReadError) as err_long:
        list(SQLITE.read(given(long_raw, "longname.sqlite"), DEFAULTS))
    assert err_long.value.kind == "damaged"


def test_sqlite_schema_over_limit_by_path_and_bytes_raises_too_large(tmp_path: Path) -> None:
    db_path = tmp_path / "eleven.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode = WAL")
    cols = ", ".join(f"c{i} INT" for i in range(11))
    conn.execute(f"CREATE TABLE t({cols})")
    conn.execute("INSERT INTO t(c0) VALUES (7)")
    conn.commit()
    conn.close()

    assert len(list(SQLITE.read(Input.from_path(db_path), settings(max_sqlite_columns=11)))) == 2
    lim_cfg = settings(max_sqlite_columns=10)
    with pytest.raises(ReadError) as err_read:
        list(SQLITE.read(Input.from_path(db_path), lim_cfg))
    assert err_read.value.kind == "too_large"
    with pytest.raises(ReadError) as err_res:
        SQLITE.resolve(Input.from_path(db_path), TableRow("t", 1), lim_cfg)
    assert err_res.value.kind == "too_large"
    assert [p.name for p in tmp_path.iterdir()] == ["eleven.sqlite"]

    with pytest.raises(ReadError) as err_bytes:
        list(SQLITE.read(given(db_path.read_bytes(), "eleven.sqlite"), lim_cfg))
    assert err_bytes.value.kind == "too_large"


def test_sqlite_corrupt_table_data_page_and_notadb_code_raise_damaged() -> None:
    def build(conn: sqlite3.Connection) -> None:
        conn.execute("PRAGMA page_size = 4096")
        conn.execute("CREATE TABLE t(x TEXT)")
        for i in range(200):
            conn.execute("INSERT INTO t VALUES (?)", (f"row_{i}_" + "x" * 100,))

    buf = bytearray(_sqlite_bytes(build))
    assert len(buf) >= 8192
    buf[4096:4200] = b"\xff" * 104
    inp = given(bytes(buf), "bad_page.sqlite")
    with pytest.raises(ReadError) as err_read:
        list(SQLITE.read(inp, DEFAULTS))
    assert err_read.value.kind == "damaged"
    with pytest.raises(ReadError) as err_res:
        SQLITE.resolve(inp, TableRow("t", 1), DEFAULTS)
    assert err_res.value.kind == "damaged"

    eleven_raw = _sqlite_bytes(
        lambda c: c.execute("CREATE TABLE t(" + ", ".join(f"c{i} INT" for i in range(11)) + ")")
    )
    notadb = sqlite3.DatabaseError("file is not a database")
    notadb.sqlite_errorcode = sqlite3.SQLITE_NOTADB
    assert _is_sqlite_limit_error(notadb, data=eleven_raw, settings=settings(max_sqlite_columns=10)) is False

    corrupt_no_cfg = sqlite3.DatabaseError("corrupt")
    corrupt_no_cfg.sqlite_errorcode = sqlite3.SQLITE_CORRUPT
    assert _is_sqlite_limit_error(corrupt_no_cfg) is False


def test_sqlite_schema_over_builtin_maxima_raises_damaged() -> None:
    cols_2001 = ", ".join(f"c{i} INT" for i in range(2001))
    raw_cols = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(x INT)"),
        c.execute("PRAGMA writable_schema = ON"),
        c.execute("UPDATE sqlite_master SET sql = ? WHERE name = 't'", (f"CREATE TABLE t({cols_2001})",)),
        c.execute("PRAGMA writable_schema = OFF"),
    ))
    inp_cols = given(raw_cols, "cols2001.sqlite")
    with pytest.raises(ReadError) as err_read:
        list(SQLITE.read(inp_cols, DEFAULTS))
    assert err_read.value.kind == "damaged"
    with pytest.raises(ReadError) as err_res:
        SQLITE.resolve(inp_cols, TableRow("t", 1), DEFAULTS)
    assert err_res.value.kind == "damaged"

    deep_expr = " + ".join(["x"] * 1005)
    raw_expr = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(x INT)"),
        c.execute("PRAGMA writable_schema = ON"),
        c.execute(
            "UPDATE sqlite_master SET sql = ? WHERE name = 't'",
            (f"CREATE TABLE t(x INT, g INT GENERATED ALWAYS AS ({deep_expr}) VIRTUAL)",),
        ),
        c.execute("PRAGMA writable_schema = OFF"),
    ))
    with pytest.raises(ReadError) as err_expr:
        list(SQLITE.read(given(raw_expr, "expr1005.sqlite"), DEFAULTS))
    assert err_expr.value.kind == "damaged"


def test_sqlite_corrupt_reads_with_gc_disabled_retain_no_inputs_or_context() -> None:
    bad_magic_body = b"SQLite format 3\x00" + b"x" * 200_000
    bad_schema = _sqlite_bytes(lambda c: (
        c.execute("CREATE TABLE t(x INT)"),
        c.execute("PRAGMA writable_schema = ON"),
        c.execute("UPDATE sqlite_master SET sql = 'CREATE TABLE bad(' WHERE name = 't'"),
        c.execute("PRAGMA writable_schema = OFF"),
    ))
    over_cols = _sqlite_bytes(lambda c: c.execute("CREATE TABLE t(" + ", ".join(f"c{i} INT" for i in range(15)) + ")"))

    gc.collect()
    before_ids = {id(obj) for obj in gc.get_objects() if isinstance(obj, Input)}

    def exercise() -> None:
        for _ in range(12):
            for blob in (bad_magic_body, bad_schema):
                inp_r = Input.from_bytes(blob, "bad.sqlite")
                try:
                    list(SQLITE.read(inp_r, DEFAULTS))
                except ReadError as err_r:
                    assert err_r.kind == "damaged"
                    assert err_r.__context__ is None and err_r.__cause__ is None
                else:
                    raise AssertionError("expected ReadError")

                inp_res = Input.from_bytes(blob, "bad.sqlite")
                try:
                    SQLITE.resolve(inp_res, TableRow("t", 1), DEFAULTS)
                except ReadError as err_res:
                    assert err_res.kind == "damaged"
                    assert err_res.__context__ is None and err_res.__cause__ is None
                else:
                    raise AssertionError("expected ReadError")

        inp_tl = Input.from_bytes(over_cols, "tl.sqlite")
        try:
            list(SQLITE.read(inp_tl, settings(max_sqlite_columns=10)))
        except ReadError as err_tl:
            assert err_tl.kind == "too_large"
            assert err_tl.__context__ is None and err_tl.__cause__ is None
        else:
            raise AssertionError("expected ReadError")

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        exercise()
        leaked = [obj for obj in gc.get_objects() if isinstance(obj, Input) and id(obj) not in before_ids]
        assert leaked == []
    finally:
        if was_enabled:
            gc.enable()
        gc.collect()
