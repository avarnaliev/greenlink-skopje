"""Tests for cached per-source SQLite materialization (Round 001, CTDD).

Covers all seven Round 1 tabular formats (CSV/TSV/GTFS .txt, GTFS/tabular .zip, SQLite, GeoPackage, GeoJSON
attributes, XLSX/ODS workbooks, JSON arrays) plus non-tabular document sources, atomic disk caching, and
cacheless temporary operation.
"""

import io
import json
import sqlite3
import struct
import zipfile
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import (Cell, Feature, Header, Member, Note, Pointer, Row, SheetRow, TableHeader, TableRow,
                                   evidence_problem, format_locator)
from genai_skopje.sql.store import SqlStore, sanitize_ident
from genai_skopje.tools.config import load_tool_settings


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_source(data_dir: Path, rel: str, raw: bytes, source_id: str = "SRC001",
                 original_file: str | None = None) -> Source:
    rel_path = f"sources/{rel.lstrip('/')}"
    full = data_dir / rel_path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(source_id=source_id, file=rel_path, source_set="test",
                  original_file=original_file or full.name, publisher="pub", licence="CC0",
                  bytes=len(raw), sha256=_sha256(full))


def _make_minimal_xlsx(sheets: list[tuple[str, list[list[object]]]], merges: dict[str, list[str]] | None = None) -> bytes:
    """Builds a minimal valid .xlsx workbook in memory (no external packages)."""
    merges = merges or {}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        wb_sheets = []
        rels = []
        for idx, (name, rows) in enumerate(sheets, start=1):
            wb_sheets.append(f'<sheet name="{name}" sheetId="{idx}" r:id="rId{idx}"/>')
            rels.append(f'<Relationship Id="rId{idx}" '
                        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                        f'Target="worksheets/sheet{idx}.xml"/>')
            row_xml = []
            for r_idx, cells in enumerate(rows, start=1):
                c_xml = []
                for c_idx, val in enumerate(cells, start=1):
                    if val is None:
                        continue
                    col = chr(ord("A") + c_idx - 1)
                    ref = f"{col}{r_idx}"
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        c_xml.append(f'<c r="{ref}"><v>{val}</v></c>')
                    else:
                        escaped = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        c_xml.append(f'<c r="{ref}" t="inlineStr"><is><t>{escaped}</t></is></c>')
                if c_xml:
                    row_xml.append(f'<row r="{r_idx}">{"".join(c_xml)}</row>')
            merge_xml = ""
            if name in merges:
                items = "".join(f'<mergeCell ref="{ref}"/>' for ref in merges[name])
                merge_xml = f'<mergeCells count="{len(merges[name])}">{items}</mergeCells>'
            sheet_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{"".join(row_xml)}</sheetData>{merge_xml}</worksheet>'
            )
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml)
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(wb_sheets)}</sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels)}</Relationships>',
        )
    return buf.getvalue()


def _make_minimal_ods(sheets: list[tuple[str, list[list[object]]]]) -> bytes:
    """Builds a minimal valid .ods workbook in memory."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/vnd.oasis.opendocument.spreadsheet", compress_type=zipfile.ZIP_STORED)
        tables = []
        for name, rows in sheets:
            rows_xml = []
            for row in rows:
                cells_xml = []
                for val in row:
                    if val is None:
                        cells_xml.append("<table:table-cell/>")
                    elif isinstance(val, (int, float)) and not isinstance(val, bool):
                        cells_xml.append(
                            f'<table:table-cell office:value-type="float" office:value="{val}">'
                            f"<text:p>{val}</text:p></table:table-cell>"
                        )
                    else:
                        escaped = str(val).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        cells_xml.append(
                            f'<table:table-cell office:value-type="string"><text:p>{escaped}</text:p></table:table-cell>'
                        )
                rows_xml.append(f'<table:table-row>{"".join(cells_xml)}</table:table-row>')
            tables.append(f'<table:table table:name="{name}">{"".join(rows_xml)}</table:table>')
        content = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
            'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
            'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
            f'<office:body><office:spreadsheet>{"".join(tables)}</office:spreadsheet></office:body>'
            "</office:document-content>"
        )
        zf.writestr("content.xml", content)
    return buf.getvalue()


def _make_sqlite_bytes(geopackage: bool = False) -> bytes:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE stations (id INTEGER PRIMARY KEY, name TEXT, score REAL, raw BLOB)")
    if geopackage:
        # GPB header (little-endian, no envelope, SRID=4326) + WKB Point(10.0, 20.0)
        gpb = b"GP\x00\x01" + struct.pack("<i", 4326) + struct.pack("<BIdd", 1, 1, 10.0, 20.0)
        conn.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER, organization TEXT, "
                     "organization_coordsys_id INTEGER)")
        conn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS 84', 4326, 'EPSG', 4326)")
        conn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
        conn.execute("INSERT INTO gpkg_contents VALUES ('stations', 'features')")
        conn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
        conn.execute("INSERT INTO gpkg_geometry_columns VALUES ('stations', 'raw')")
        conn.execute("INSERT INTO stations VALUES (1, 'Alpha', 9.5, ?)", (gpb,))
        conn.execute("INSERT INTO stations VALUES (2, 'Beta', NULL, NULL)")
        conn.execute("PRAGMA application_id = 0x47504B47")
    else:
        conn.execute("INSERT INTO stations VALUES (1, 'Alpha', 9.5, ?)", (b"\x01\x02\x03",))
        conn.execute("INSERT INTO stations VALUES (2, 'Beta', 4.0, NULL)")
    data = conn.serialize()
    conn.close()
    return data


def test_sanitize_ident_handles_keywords_digits_symbols_and_empty() -> None:
    assert sanitize_ident("2024 Total (%)") == "c_2024_total_pct"
    assert sanitize_ident("select") == "select_col"
    assert sanitize_ident("   ") == "col"
    assert sanitize_ident("route_id") == "route_id"


def test_csv_and_gtfs_txt_materialize_with_types_leading_zeros_and_cache(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    csv_bytes = (
        "code,name,count,ratio,empty_col\n"
        "001,Alpha,10,1.5,\n"
        "002,Beta,20,2.25,\n"
        "000,Gamma,0,-0.5,\n"
    ).encode("utf-8")
    src = _make_source(data_dir, "stops.txt", csv_bytes, source_id="S_GTFS")
    readers = load_reader_settings()
    tools = load_tool_settings()

    with SqlStore(data_dir, readers, tools, cache_dir) as store:
        first = store.materialize(src)
        second = store.materialize(src)  # cache hit

    assert first.db_path is not None and first.db_path.is_file()
    assert second.db_path == first.db_path
    assert len(first.tables) == 1
    tbl = first.tables[0]
    assert tbl.name == "stops"
    assert tbl.row_count == 3
    assert tbl.locator_kind == "row"
    types = {c.name: c.sql_type for c in tbl.columns}
    assert types["code"] == "TEXT"  # leading zeros preserved as TEXT!
    assert types["count"] == "INTEGER"
    assert types["ratio"] == "REAL"

    conn = sqlite3.connect(f"{first.db_path.as_uri()}?mode=ro", uri=True)
    rows = conn.execute('SELECT _row, code, name, "count", ratio, empty_col FROM stops ORDER BY _row').fetchall()
    conn.close()
    assert rows == [
        (1, "001", "Alpha", 10, 1.5, None),
        (2, "002", "Beta", 20, 2.25, None),
        (3, "000", "Gamma", 0, -0.5, None),
    ]
    assert evidence_problem(f"S_GTFS | stops.txt, {format_locator(Row(2))} | Beta", {"S_GTFS": src}, data_dir,
                            readers) is None
    assert evidence_problem(f"S_GTFS | stops.txt, {format_locator(Header())} | header", {"S_GTFS": src}, data_dir,
                            readers) is None


def test_gtfs_zip_materializes_tabular_members_and_skips_docs(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("gtfs/stops.txt", "stop_id,stop_name\nS1,Central\nS2,Harbour\n")
        zf.writestr("gtfs/routes.txt", "route_id,short_name\nR1,10A\n")
        zf.writestr("README.txt", "This is a plain narrative readme without columns.\nSecond line.\n")
    src = _make_source(data_dir, "feed.zip", buf.getvalue(), source_id="S_ZIP")
    readers = load_reader_settings()

    with SqlStore(data_dir, readers, load_tool_settings(), tmp_path / "cache") as store:
        res = store.materialize(src)

    names = [t.name for t in res.tables]
    assert set(names) == {"stops", "routes"}
    by_name = {t.name: t for t in res.tables}
    assert by_name["stops"].locator_kind == "member_row"
    assert by_name["stops"].member_path == "gtfs/stops.txt"
    assert by_name["stops"].row_count == 2
    assert evidence_problem(
        f"S_ZIP | feed.zip, {format_locator(Member('gtfs/stops.txt', Row(1)))} | Central",
        {"S_ZIP": src}, data_dir, readers,
    ) is None


def test_sqlite_and_geopackage_materialize_user_tables_only(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers = load_reader_settings()
    s_sql = _make_source(data_dir, "city.sqlite", _make_sqlite_bytes(geopackage=False), source_id="S_SQL")
    s_gpkg = _make_source(data_dir, "parks.gpkg", _make_sqlite_bytes(geopackage=True), source_id="S_GPKG")

    with SqlStore(data_dir, readers, load_tool_settings(), None) as store:
        r_sql = store.materialize(s_sql)
        r_gpkg = store.materialize(s_gpkg)
        assert [t.name for t in r_sql.tables] == ["stations"]
        assert [t.name for t in r_gpkg.tables] == ["stations"]
        assert r_gpkg.tables[0].locator_kind == "table_row"
        conn = sqlite3.connect(f"{r_gpkg.db_path.as_uri()}?mode=ro", uri=True)
        row = conn.execute("SELECT _row, name, score, raw FROM stations WHERE _row = 1").fetchone()
        conn.close()
        assert row[0] == 1 and row[1] == "Alpha" and row[2] == 9.5
        assert "Point" in row[3] and "EPSG:4326" in row[3]
        assert evidence_problem(
            f"S_GPKG | parks.gpkg, {format_locator(TableRow('stations', 1))} | Alpha",
            {"S_GPKG": s_gpkg}, data_dir, readers,
        ) is None
        assert evidence_problem(
            f"S_SQL | city.sqlite, {format_locator(TableHeader('stations'))} | header",
            {"S_SQL": s_sql}, data_dir, readers,
        ) is None


def test_geojson_materializes_properties_geometry_type_bbox_and_dynamic_columns(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    doc = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "id": "f1", "properties": {"name": "Park A", "trees": 12},
             "geometry": {"type": "Point", "coordinates": [21.4, 41.9]}},
            {"type": "Feature", "id": "f2", "properties": {"name": "Park B", "trees": 30, "extra": "new_col"},
             "geometry": {"type": "Polygon", "coordinates": [[[0.0, 0.0], [2.0, 0.0], [2.0, 3.0], [0.0, 0.0]]]}},
        ],
    }
    src = _make_source(data_dir, "parks.geojson", json.dumps(doc).encode("utf-8"), source_id="S_GEO")
    readers = load_reader_settings()

    with SqlStore(data_dir, readers, load_tool_settings(), tmp_path / "cache") as store:
        res = store.materialize(src)

    assert len(res.tables) == 1
    tbl = res.tables[0]
    assert tbl.locator_kind == "feature"
    assert tbl.row_count == 2
    conn = sqlite3.connect(f"{res.db_path.as_uri()}?mode=ro", uri=True)
    rows = conn.execute("SELECT _row, feature_id, geometry_type, name, trees, extra, bbox_max_x FROM parks "
                        "ORDER BY _row").fetchall()
    conn.close()
    assert rows == [
        (1, "f1", "Point", "Park A", 12, None, 21.4),
        (2, "f2", "Polygon", "Park B", 30, "new_col", 2.0),
    ]
    assert evidence_problem(
        f"S_GEO | parks.geojson, {format_locator(Feature(2))} | Park B",
        {"S_GEO": src}, data_dir, readers,
    ) is None


def test_json_arrays_materialize_and_non_array_json_stays_document(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers = load_reader_settings()
    top_array = _make_source(data_dir, "items.json",
                             json.dumps([{"id": "A", "val": 5}, {"id": "B", "val": 10}]).encode("utf-8"),
                             source_id="S_ARR")
    nested = _make_source(data_dir, "bundle.json",
                          json.dumps({"meta": {"v": 1}, "sensors": [{"s": "x", "temp": 22.5}]}).encode("utf-8"),
                          source_id="S_NEST")
    plain_obj = _make_source(data_dir, "config.json",
                             json.dumps({"title": "City Policy", "year": 2026}).encode("utf-8"),
                             source_id="S_DOC")

    with SqlStore(data_dir, readers, load_tool_settings(), tmp_path / "cache") as store:
        r_arr = store.materialize(top_array)
        r_nest = store.materialize(nested)
        r_doc = store.materialize(plain_obj)
        r_doc_cached = store.materialize(plain_obj)

    assert len(r_arr.tables) == 1 and r_arr.tables[0].row_count == 2 and r_arr.tables[0].pointer_prefix == ()
    assert len(r_nest.tables) == 1 and r_nest.tables[0].name == "sensors"
    assert r_nest.tables[0].pointer_prefix == ("sensors",)
    assert r_doc.db_path is None and r_doc.tables == ()
    assert r_doc_cached.db_path is None and r_doc_cached.tables == ()
    assert evidence_problem(
        f"S_NEST | bundle.json, {format_locator(Pointer(('sensors', '0')))} | temp 22.5",
        {"S_NEST": nested}, data_dir, readers,
    ) is None


def test_xlsx_and_ods_materialize_blocks_notes_and_markers(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers = load_reader_settings()
    xlsx_bytes = _make_minimal_xlsx([
        ("Summary", [
            ["Local Energy Demand (GWh)"],
            ["Region", "2023", "2024"],
            ["North", 100.5, 110.25],
            ["South", "[z]", 90.0],
        ]),
        ("Notes", [
            ["Note number", "Note text"],
            ["[note 1]", "Figures exclude offshore grids."],
        ]),
    ])
    ods_bytes = _make_minimal_ods([
        ("Data", [
            ["District", "Trees"],
            ["West", 45],
            ["East", 80],
        ]),
    ])
    s_xlsx = _make_source(data_dir, "energy.xlsx", xlsx_bytes, source_id="S_XLSX")
    s_ods = _make_source(data_dir, "trees.ods", ods_bytes, source_id="S_ODS")

    with SqlStore(data_dir, readers, load_tool_settings(), tmp_path / "cache") as store:
        r_xlsx = store.materialize(s_xlsx)
        r_ods = store.materialize(s_ods)

    tbl_names = {t.name for t in r_xlsx.tables}
    assert {"summary", "notes", "markers"} <= tbl_names
    summary_meta = next(t for t in r_xlsx.tables if t.name == "summary")
    assert summary_meta.sheet_name == "Summary"
    assert "GWh" in summary_meta.unit
    conn = sqlite3.connect(f"{r_xlsx.db_path.as_uri()}?mode=ro", uri=True)
    # Numeric column keeps NULL for [z] so SUM/MAX/AVG work cleanly, while markers captures [z]!
    avg_2023 = conn.execute("SELECT AVG(c_2023), MAX(c_2023) FROM summary").fetchone()
    markers = conn.execute("SELECT sheet, _row, marker FROM markers").fetchall()
    notes = conn.execute("SELECT note_number, note_text FROM notes").fetchall()
    conn.close()
    assert avg_2023 == (100.5, 100.5)
    assert markers == [("Summary", 4, "[z]")]
    assert notes == [(1, "Figures exclude offshore grids.")]

    assert [t.name for t in r_ods.tables] == ["data"]
    assert evidence_problem(
        f"S_XLSX | energy.xlsx, {format_locator(SheetRow('Summary', 3))} | North",
        {"S_XLSX": s_xlsx}, data_dir, readers,
    ) is None
    assert evidence_problem(
        f"S_XLSX | energy.xlsx, {format_locator(SheetRow('Notes', 2))} | offshore",
        {"S_XLSX": s_xlsx}, data_dir, readers,
    ) is None
    assert evidence_problem(
        f"S_ODS | trees.ods, {format_locator(SheetRow('Data', 2))} | West",
        {"S_ODS": s_ods}, data_dir, readers,
    ) is None


def test_markdown_and_text_sources_return_no_tables(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    src = _make_source(data_dir, "report.md", b"# Urban Plan\n\nTrees provide shade.\n", source_id="S_MD")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        res = store.materialize(src)
    assert res.db_path is None
    assert res.tables == ()
    assert res.reader == "markdown"


def test_store_edge_cases_streaming_batches_cache_recovery_and_multiblock_workbooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import genai_skopje.sql.store as store_mod
    from dataclasses import replace

    # 1. Type inference & coercion edge cases (bool, huge int, NaN/inf, float->text, int->real/text, collisions).
    used: set[str] = set()
    assert store_mod._unique_name("val", used) == "val"
    assert store_mod._unique_name("val", used) == "val_2"
    assert store_mod._infer_sql_type([True, False]) == "TEXT"
    assert store_mod._infer_sql_type([1 << 70]) == "REAL"
    assert store_mod._infer_sql_type([float("inf")]) == "TEXT"
    assert store_mod._infer_sql_type([str(1 << 70)]) == "REAL"
    assert store_mod._infer_sql_type(["1e500"]) == "TEXT"
    assert store_mod._coerce_value(True, "TEXT") == "TRUE"
    assert store_mod._coerce_value(5, "REAL") == 5.0
    assert store_mod._coerce_value(5, "TEXT") == "5"
    assert store_mod._coerce_value(float("nan"), "REAL") == "nan"
    assert store_mod._coerce_value(1.5, "TEXT") == "1.5"
    assert store_mod._coerce_value(str(1 << 70), "INTEGER") == str(1 << 70)
    assert store_mod._coerce_value("1e500", "REAL") == "1e500"

    # 2. Small _BATCH_SIZE forces multi-batch streaming across full two-pass schema discovery!
    monkeypatch.setattr(store_mod, "_BATCH_SIZE", 2)

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers = load_reader_settings()
    tools = load_tool_settings()

    # CSV with late extra column on row 4 + empty CSV (0 rows)
    csv_wide = _make_source(data_dir, "wide.csv", b"a,b\n1,x\n2,y\n3,z\n4,w,extra1\n5,q,extra2\n", "S_WIDE")
    csv_empty = _make_source(data_dir, "empty.csv", b"\n\n", "S_EMPTY")
    # JSON array with nested dict/list + late key past _SAMPLE_BUFFER
    j_arr = _make_source(data_dir, "arr.json", json.dumps([
        {"id": 1, "meta": {"k": "v", "sub": [1, 2]}, "tags": ["a"]},
        {"id": 2, "meta": {"k": "v2"}},
        {"id": 3, "meta": {"k": "v3"}},
        {"id": 4, "late_col": "added_later"},
        {"id": 5, "late_col": "batch_tail"},
    ]).encode("utf-8"), "S_JARR")

    with SqlStore(data_dir, readers, tools, cache_dir) as store:
        r_wide = store.materialize(csv_wide)
        r_empty = store.materialize(csv_empty)
        r_jarr = store.materialize(j_arr)
        assert r_wide.tables[0].row_count == 5
        assert len(r_wide.tables[0].columns) == 4  # _row, a, b, column_3
        assert r_empty.db_path is None
        assert r_jarr.tables[0].row_count == 5
        assert any(c.name == "late_col" for c in r_jarr.tables[0].columns)

    # Fresh SqlStore hits ON-DISK cache (_read_meta and notable_path), and recovers cleanly from corrupt cache!
    with SqlStore(data_dir, readers, tools, cache_dir) as store2:
        hit_wide = store2.materialize(csv_wide)
        hit_empty = store2.materialize(csv_empty)
        assert hit_wide.tables == r_wide.tables
        assert hit_empty.db_path is None
        # Corrupt the cached .sqlite file and verify fresh SqlStore rebuilds it cleanly.
        assert hit_wide.db_path is not None
        hit_wide.db_path.write_bytes(b"corrupt")
    with SqlStore(data_dir, readers, tools, cache_dir) as store3:
        rebuilt = store3.materialize(csv_wide)
        assert rebuilt.tables[0].row_count == 5

    # 3. Large streamed GeoJSON and JSON array (> max_json_bytes) + large non-array JSON + empty properties/geometry
    small_readers = replace(readers, max_json_bytes=30)
    big_geo = _make_source(data_dir, "big.geojson", json.dumps({
        "type": "FeatureCollection", "name": "test",
        "features": [
            {"type": "Feature", "properties": {"a": 1}, "geometry": None},
            {"type": "Feature", "properties": None, "geometry": {"type": "Point", "coordinates": []}},
        ],
    }).encode("utf-8"), "S_BGEO")
    big_arr = _make_source(data_dir, "big_arr.json", json.dumps([
        {"item_name": "alpha", "x": 1}, {"item_name": "beta", "x": 2}, {"item_name": "gamma", "x": 3},
    ]).encode("utf-8"), "S_BARR")
    big_obj = _make_source(data_dir, "big_obj.json", json.dumps({"title": "A long non-array object text"}).encode(),
                           "S_BOBJ")
    big_geo_as_json = _make_source(data_dir, "big_fc.json", json.dumps({
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {"k": "v"}, "geometry": {"type": "Point", "coordinates": [1, 2]}}],
    }).encode("utf-8"), "S_BFC")
    with SqlStore(data_dir, small_readers, tools, None) as store:
        assert store.materialize(big_geo).tables[0].row_count == 2
        assert store.materialize(big_arr).tables[0].row_count == 3
        assert store.materialize(big_obj).db_path is None
        assert store.materialize(big_geo_as_json).tables[0].row_count == 1

    # 4. Multi-block workbook + duplicate column headers + empty sheet + headerless sheet + bad GPKG blob + zip nested
    wb_bytes = _make_minimal_xlsx([
        ("Stacked", [
            ["North", "Score", "Score"],
            ["A", 1, 2],
            ["B", 3, None],
            [],
            ["South", "Score", "Score"],
            ["C", 4, 5],
            ["D", 6, 7],
        ]),
        ("EmptySheet", []),
        ("RawSheet", [
            [10, 20],
            [30, 40],
        ]),
    ])
    s_wb = _make_source(data_dir, "multi.xlsx", wb_bytes, "S_MULTI")
    # SQLite with invalid GP-prefixed blob + error cleanup
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE badblob (id INT, b BLOB)")
    conn.execute("INSERT INTO badblob VALUES (1, ?)", (b"GPbad",))
    s_badblob = _make_source(data_dir, "badblob.sqlite", conn.serialize(), "S_BADB")
    conn.close()
    # ZIP with nested zip skipped cleanly
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as iz:
        iz.writestr("a.txt", "x,y\n1,2\n")
    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w") as oz:
        oz.writestr("nested.zip", inner_buf.getvalue())
        oz.writestr("top.csv", "k,v\n1,2\n")
    s_nestzip = _make_source(data_dir, "nest.zip", outer_buf.getvalue(), "S_NZIP")

    with SqlStore(data_dir, readers, tools, None) as store:
        r_wb = store.materialize(s_wb)
        stacked = next(t for t in r_wb.tables if t.name == "stacked")
        assert any(c.name == "_block" for c in stacked.columns)
        assert stacked.row_count == 4
        assert any(t.name == "rawsheet" for t in r_wb.tables)
        r_bb = store.materialize(s_badblob)
        assert r_bb.tables[0].row_count == 1
        r_nz = store.materialize(s_nestzip)
        assert [t.name for t in r_nz.tables] == ["a", "top"]

    # Oversized workbook sheet (complete=False, blocks=()) hits raw column-letter fallback cleanly!
    tiny_tools = replace(tools, sheet_max_cells=1)
    with SqlStore(data_dir, readers, tiny_tools, None) as store:
        r_over = store.materialize(s_wb)
        assert any(t.name == "rawsheet" and t.row_count == 2 for t in r_over.tables)

    # Direct helper guards: width == 0 and empty dict records + materialize cleanup on exception
    with sqlite3.connect(":memory:") as c:
        c.execute(store_mod._META_DDL)
        assert store_mod._create_and_stream_rows(c, "t", [], iter([]), original_name="t", locator_kind="row") is None
        assert store_mod._materialize_dict_records(c, "t", iter([]), original_name="t", locator_kind="pointer") is None

    def _boom(*_args, **_kwargs):
        raise RuntimeError("disk boom")

    monkeypatch.setattr(store_mod, "_materialize_input", _boom)
    with SqlStore(data_dir, readers, tools, cache_dir) as store_err:
        s_err = _make_source(data_dir, "err.csv", b"a,b\n1,2\n", "S_ERR")
        with pytest.raises(RuntimeError, match="disk boom"):
            store_err.materialize(s_err)


def test_multiblock_workbook_with_inherited_superheader_preserves_all_blocks_and_clean_columns(tmp_path: Path) -> None:
    """Regression test: stacked blocks with a spanning super-header keep ALL blocks (not just the last)
    and unify varying corner labels into `row_label` + `_block`, stripping repeated super-header prefixes."""
    data_dir = tmp_path / "data"
    wb_bytes = _make_minimal_xlsx([
        ("Energy", [
            ["Regional Energy Consumption (GWh)"],
            ["Total (GWh)", "Total (GWh)", "Total (GWh)"],
            ["City A", "2023", "2024"],
            ["Heating", 100.0, 110.0],
            ["Transport", 50.0, 55.0],
            [],
            ["City B", "2023", "2024"],
            ["Heating", 200.0, 220.0],
            ["Transport", 80.0, 90.0],
        ]),
    ], merges={"Energy": ["A2:C2"]})
    src = _make_source(data_dir, "stacked_super.xlsx", wb_bytes, "S_STACK")

    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        res = store.materialize(src)

    tbl = next(t for t in res.tables if t.name == "energy")
    # ALL 4 data rows across BOTH blocks must be present!
    assert tbl.row_count == 4
    col_names = [c.name for c in tbl.columns]
    assert "_block" in col_names and "row_label" in col_names
    assert "c_2023" in col_names and "c_2024" in col_names
    conn = sqlite3.connect(f"{res.db_path.as_uri()}?mode=ro", uri=True)
    rows = conn.execute("SELECT _block, row_label, c_2023, c_2024 FROM energy ORDER BY _row").fetchall()
    conn.close()
    assert rows == [
        ("City A", "Heating", 100, 110),
        ("City A", "Transport", 50, 55),
        ("City B", "Heating", 200, 220),
        ("City B", "Transport", 80, 90),
    ]


def test_r002_csv_sentinels_thousands_wkt_geojson_gpkg_deep_json_and_mixed_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import closing
    import struct
    import genai_skopje.sql.store as store_mod

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1. CSV numeric missing sentinels (before AND after row 500) + English thousands + NBSP/space + European decimal comma!
    csv_raw = (
        "city,pop,ratio,eu_dec\n"
        "A,\"1,234,567\",12.5,\"2,5\"\n"
        "B,NA,-,\"1 234,5\"\n"
        "C,\"2,000,000\",N/A,\"3\u00a0750,25\"\n"
        "D,N/A,15.5,\"4.000,0\"\n"
        "E,\"500,000\",..,\"5\u202f125,75\"\n"
    ).encode("utf-8")
    s_num = _make_source(data_dir, "nums.csv", csv_raw, "S_NUMS")

    # 2. CSV with OGC EWKT (SRID=4326) Polygon column adds geom_type & geom_area_m2 (REAL, m2) automatically!
    wkt_csv = (
        'id,wkt\n'
        '1,"SRID=4326;POLYGON ((0 0, 0.01 0, 0.01 0.01, 0 0.01, 0 0))"\n'
        '2,"bad wkt"\n'
    ).encode("utf-8")
    s_wkt = _make_source(data_dir, "zones_wkt.csv", wkt_csv, "S_WKT")

    # 3. RFC 7946 GeoJSON Polygon + LineString adds geom_area_m2 & geom_length_m with units!
    gj = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "id": "p1", "properties": {"name": "Park"},
             "geometry": {"type": "Polygon", "coordinates": [
                 [[0.0, 0.0], [0.01, 0.0], [0.01, 0.01], [0.0, 0.01], [0.0, 0.0]]
             ]}},
            {"type": "Feature", "id": "l1", "properties": {"name": "Path"},
             "geometry": {"type": "LineString", "coordinates": [[0.0, 0.0], [0.01, 0.0]]}},
        ],
    }
    s_gj = _make_source(data_dir, "shapes.geojson", json.dumps(gj).encode("utf-8"), "S_SHAPES")

    # 4. GeoPackage Polygon adds geom_type & geom_area_m2 (REAL, m2) using gpkg_spatial_ref_sys WKT definition!
    proj_wkt = 'PROJCS["Grid",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298.257]]],UNIT["metre",1]]'
    wkb_ring = [(300000.0, 400000.0), (300050.0, 400000.0), (300050.0, 400040.0), (300000.0, 400040.0), (300000.0, 400000.0)]
    wkb_poly = bytearray(struct.pack("<BIII", 1, 3, 1, len(wkb_ring)))
    for x, y in wkb_ring:
        wkb_poly.extend(struct.pack("<dd", x, y))
    gp_poly = struct.pack("<2sBBi", b"GP", 0, 1, 27700) + bytes(wkb_poly)
    gconn = sqlite3.connect(":memory:")
    gconn.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER, organization TEXT, organization_coordsys_id INTEGER, definition TEXT)")
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Grid', 27700, 'EPSG', 27700, ?)", (proj_wkt,))
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('parcels', 'features')")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('parcels', 'geom')")
    gconn.execute("CREATE TABLE parcels (fid INTEGER PRIMARY KEY, code TEXT, geom BLOB)")
    gconn.execute("INSERT INTO parcels VALUES (1, 'P1', ?)", (gp_poly,))
    s_gpkg = _make_source(data_dir, "parcels.gpkg", gconn.serialize(), "S_GP2")
    gconn.close()

    # 5. Deep depth-4 JSON array + uniform keyed dict-of-dicts (CityJSON-style)
    deep_json = {
        "api": {"v1": {"result": {"records": [{"id": 1, "val": 10}, {"id": 2, "val": 20}]}}},
        "CityObjects": {
            "bldg_1": {"type": "Building", "attributes": {"height": 15}},
            "bldg_2": {"type": "Building", "attributes": {"height": 25}},
        },
    }
    s_deep = _make_source(data_dir, "city.json", json.dumps(deep_json).encode("utf-8"), "S_DEEP")

    # 6. Mixed ZIP: valid CSV + non-tabular markdown doc + damaged CSV with NUL byte -> resilient & has_documents=True!
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("good.csv", "k,v\na,1\nb,2\n")
        zf.writestr("notes.md", "# Methodology\nImportant note.\n")
        zf.writestr("bad.csv", b"a,b\n1,\x00bad\n")
    s_mzip = _make_source(data_dir, "mixed.zip", zbuf.getvalue(), "S_MZIP")

    # 7. Workbook with % leaf label under GWh super-header AND repeated secondary corner labels across blocks!
    wb_pct = _make_minimal_xlsx([
        ("Metrics", [
            ["Total (GWh)", "Total (GWh)", "Total (GWh)", "Per Capita (kWh)", "Per Capita (kWh)"],
            ["RegionA", "2024", "Change (%)", "RegionA", "2024"],
            ["Heat", 100.0, 5.5, "Heat", 12.0],
            [],
            ["RegionB", "2024", "Change (%)", "RegionB", "2024"],
            ["Heat", 200.0, -2.5, "Heat", 24.0],
        ]),
    ], merges={"Metrics": ["A1:C1", "D1:E1"]})
    s_wbp = _make_source(data_dir, "pct_wb.xlsx", wb_pct, "S_WBP")

    with SqlStore(data_dir, readers, tools, cache_dir) as store:
        r_num = store.materialize(s_num)
        r_wkt = store.materialize(s_wkt)
        r_gj = store.materialize(s_gj)
        r_gpkg = store.materialize(s_gpkg)
        r_deep = store.materialize(s_deep)
        r_mzip = store.materialize(s_mzip)
        r_wbp = store.materialize(s_wbp)

    # Check 1: numeric types & NULL coercion + consistent European decimal comma -> REAL!
    cols_num = {c.name: c.sql_type for c in r_num.tables[0].columns}
    assert cols_num["pop"] == "INTEGER"
    assert cols_num["ratio"] == "REAL"
    assert cols_num["eu_dec"] == "REAL"
    with closing(sqlite3.connect(f"{r_num.db_path.as_uri()}?mode=ro", uri=True)) as c:
        assert c.execute("SELECT SUM(pop), MAX(pop), AVG(ratio), ROUND(SUM(eu_dec), 2) FROM nums").fetchone() == (
            3734567, 2000000, 14.0, 14113.0,
        )

    # Check 2: WKT CSV geometry area
    cols_wkt = {c.name: c for c in r_wkt.tables[0].columns}
    assert cols_wkt["geom_area_m2"].sql_type == "REAL" and cols_wkt["geom_area_m2"].unit == "m2"
    with closing(sqlite3.connect(f"{r_wkt.db_path.as_uri()}?mode=ro", uri=True)) as c:
        rows_w = c.execute("SELECT geom_type, geom_area_m2 FROM zones_wkt ORDER BY _row").fetchall()
        assert rows_w[0][0] == "Polygon" and rows_w[0][1] == pytest.approx(1_230_877.0, rel=0.005)
        assert rows_w[1] == (None, None)

    # Check 3: GeoJSON area + length + units
    cols_gj = {c.name: c for c in r_gj.tables[0].columns}
    assert cols_gj["geom_area_m2"].unit == "m2" and cols_gj["geom_length_m"].unit == "m"
    with closing(sqlite3.connect(f"{r_gj.db_path.as_uri()}?mode=ro", uri=True)) as c:
        rows_g = c.execute("SELECT name, geom_area_m2, geom_length_m FROM shapes ORDER BY _row").fetchall()
        assert rows_g[0][0] == "Park" and rows_g[0][1] == pytest.approx(1_230_877.0, rel=0.005) and rows_g[0][2] is None
        assert rows_g[1][0] == "Path" and rows_g[1][1] is None and rows_g[1][2] == pytest.approx(1111.95, rel=0.01)

    # Check 4: GeoPackage Polygon area
    cols_gp = {c.name: c for c in r_gpkg.tables[0].columns}
    assert cols_gp["geom_area_m2"].sql_type == "REAL" and cols_gp["geom_area_m2"].unit == "m2"
    with closing(sqlite3.connect(f"{r_gpkg.db_path.as_uri()}?mode=ro", uri=True)) as c:
        assert c.execute("SELECT code, geom_type, geom_area_m2 FROM parcels").fetchall() == [("P1", "Polygon", 2000.0)]

    # Check 5: Deep JSON array + CityObjects dict-of-dicts
    deep_names = {t.name for t in r_deep.tables}
    assert "api_v1_result_records" in deep_names and "cityobjects" in deep_names
    with closing(sqlite3.connect(f"{r_deep.db_path.as_uri()}?mode=ro", uri=True)) as c:
        assert c.execute("SELECT item_key, attributes_height FROM cityobjects ORDER BY item_key").fetchall() == [
            ("bldg_1", 15), ("bldg_2", 25),
        ]

    # Check 6: Mixed ZIP resilience + has_documents persisted across cache reload
    assert [t.name for t in r_mzip.tables] == ["good"]
    assert r_mzip.has_documents is True
    with SqlStore(data_dir, readers, tools, cache_dir) as store_cached:
        r_mzip_hit = store_cached.materialize(s_mzip)
        assert r_mzip_hit.has_documents is True and [t.name for t in r_mzip_hit.tables] == ["good"]

    # Check 7: Workbook % leaf-unit override & secondary corner unification
    wb_cols = {c.name: c for c in r_wbp.tables[0].columns}
    pct_col = next(c for c in wb_cols.values() if "pct" in c.name)
    assert pct_col.unit == "%"
    assert not any("regiona" in name or "regionb" in name for name in wb_cols)


def test_r002_store_coverage_edges_wkt_gpkg_streaming_crs_json_and_zip_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import closing
    from dataclasses import replace
    import genai_skopje.sql.store as store_mod
    from genai_skopje.readers import ReadError

    # 1. Locale analyzer & helper edge checks (English thousands-float, European decimal, mixed conflict -> TEXT)
    an1 = store_mod._ColAnalyzer()
    an1.feed("1,234.56")
    assert an1.finish() == ("REAL", "en")
    an2 = store_mod._ColAnalyzer()
    for v in ("1.25", "2,5"):
        an2.feed(v)
    assert an2.finish() == ("TEXT", "")
    an3 = store_mod._ColAnalyzer()
    an3.feed("1 234")
    assert an3.finish() == ("INTEGER", "en")
    assert not store_mod._is_keyed_records({"a": {"x": 1}, "b": "not_dict"})
    assert not store_mod._is_keyed_records({"a": {"x": 1}, "b": {"y": 2}})
    assert store_mod._gpkg_crs_hint(b"raw", {}) == (None, None)

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 2. Streamed EWKT CSV with both Polygon & LineString metrics
    proj_wkt = 'PROJCS["Grid",GEOGCS["G",DATUM["D",SPHEROID["S",6378137,298.257]]],UNIT["metre",1]]'
    wkt_csv = (
        'id,wkt\n'
        '1,"SRID=4326;LINESTRING (0 0, 0.01 0)"\n'
        '2,"SRID=4326;POLYGON ((0 0, 0.01 0, 0.01 0.01, 0 0.01, 0 0))"\n'
        '3,"bad"\n'
    ).encode("utf-8")
    s_wkt_s = _make_source(data_dir, "wkt_stream.csv", wkt_csv, "S_WKTS")

    # 3. GeoJSON with explicit CRS (both in-memory AND streamed > max_json_bytes)
    gj_crs = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": proj_wkt}},
        "features": [
            {"type": "Feature", "id": "p1", "properties": {"n": "A"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 20], [0, 20], [0, 0]]]}},
        ],
    }
    s_gj_crs = _make_source(data_dir, "crs.geojson", json.dumps(gj_crs).encode("utf-8"), "S_GJCRS")
    small_readers = replace(readers, max_json_bytes=30)

    # 4. Streamed GeoPackage with LineString + Polygon metrics using WKT definition
    wkb_line = struct.pack("<BIIdddd", 1, 2, 2, 1000.0, 1000.0, 1003.0, 1004.0)
    gp_line = struct.pack("<2sBBi", b"GP", 0, 1, 27700) + wkb_line
    gconn = sqlite3.connect(":memory:")
    gconn.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER, organization TEXT, organization_coordsys_id INTEGER, definition TEXT)")
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Grid', 27700, 'EPSG', 27700, ?)", (proj_wkt,))
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('roads', 'features')")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('roads', 'geom')")
    gconn.execute("CREATE TABLE roads (fid INTEGER PRIMARY KEY, name TEXT, geom BLOB)")
    wkb_sq = struct.pack("<BIII", 1, 3, 1, 4) + struct.pack("<dddddddd", 0.0, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 0.0)
    gp_sq = struct.pack("<2sBBi", b"GP", 0, 1, 27700) + wkb_sq
    for i in range(1, 4):
        gconn.execute("INSERT INTO roads VALUES (?, ?, ?)", (i, f"R{i}", gp_line))
    gconn.execute("INSERT INTO roads VALUES (?, ?, ?)", (4, "P4", gp_sq))
    s_gp_l = _make_source(data_dir, "roads.gpkg", gconn.serialize(), "S_GPL")
    gconn.close()
    s_hdr_only = _make_source(data_dir, "hdr_only.csv", b"h1,h2\n", "S_HO")

    # 5. Workbook with non-citable sheet name ("A,B") hitting markers sheet_cell fallback
    wb_comma = _make_minimal_xlsx([
        ("A,B", [["Item", "Val"], ["X", 10], ["Y", "[z]"], ["Z", 20]]),
    ])
    s_wbc = _make_source(data_dir, "comma_wb.xlsx", wb_comma, "S_WBC")

    with SqlStore(data_dir, readers, tools, None) as store:
        r_ws = store.materialize(s_wkt_s)
        assert r_ws.tables[0].row_count == 3
        with closing(sqlite3.connect(f"{r_ws.db_path.as_uri()}?mode=ro", uri=True)) as c:
            ws_rows = c.execute("SELECT geom_area_m2, geom_length_m FROM wkt_stream ORDER BY _row").fetchall()
            assert ws_rows[0][0] is None and ws_rows[0][1] == pytest.approx(1111.95, rel=0.01)
            assert ws_rows[1][0] == pytest.approx(1_230_877.0, rel=0.005) and ws_rows[1][1] is None
            assert ws_rows[2] == (None, None)
        r_gc = store.materialize(s_gj_crs)
        with closing(sqlite3.connect(f"{r_gc.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute("SELECT geom_area_m2 FROM crs").fetchone() == (200.0,)
        r_gl = store.materialize(s_gp_l)
        with closing(sqlite3.connect(f"{r_gl.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute("SELECT COUNT(*), SUM(geom_length_m), SUM(geom_area_m2) FROM roads").fetchone() == (
                4, 15.0, 50.0,
            )
        r_ho = store.materialize(s_hdr_only)
        assert r_ho.tables[0].row_count == 0
        r_wbc = store.materialize(s_wbc)
        mark = next(t for t in r_wbc.tables if t.name == "markers")
        assert mark.locator_kind == "sheet_cell"

    with SqlStore(data_dir, small_readers, tools, None) as store_s:
        r_gc_s = store_s.materialize(s_gj_crs)
        with closing(sqlite3.connect(f"{r_gc_s.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute("SELECT geom_area_m2 FROM crs").fetchone() == (200.0,)

    # 6. ZIP resilience when a member raises ReadError inside _materialize_input
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("ok.csv", "a,b\n1,2\n")
        zf.writestr("boom.csv", "a,b\n3,4\n")
    s_zerr = _make_source(data_dir, "zerr.zip", zbuf.getvalue(), "S_ZERR")
    orig_mat = store_mod._materialize_input

    def _flaky(conn, inp, reader_name, r_set, t_set, used, *, member_path="", **kw):
        if member_path == "boom.csv":
            raise ReadError("damaged", "simulated member read error")
        return orig_mat(conn, inp, reader_name, r_set, t_set, used, member_path=member_path, **kw)

    monkeypatch.setattr(store_mod, "_materialize_input", _flaky)
    with SqlStore(data_dir, readers, tools, None) as store_z:
        r_z = store_z.materialize(s_zerr)
        assert [t.name for t in r_z.tables] == ["ok"]


def test_finding2_unicode_diacritics_folding_and_cyrillic_originals(tmp_path: Path) -> None:
    assert sanitize_ident("Année") == "annee"
    assert sanitize_ident("Yhteensä") == "yhteensa"
    assert sanitize_ident("Öljylämmitys") == "oljylammitys"
    data_dir = tmp_path / "data"
    raw = "Општина,Население,Année\nЦентар,45000,2024\n".encode("utf-8")
    src = _make_source(data_dir, "mk.csv", raw, "S_MK")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        res = store.materialize(src)
    cols = {c.name: c for c in res.tables[0].columns}
    assert cols["col_1"].original == "Општина"
    assert cols["col_2"].original == "Население" and cols["col_2"].sql_type == "INTEGER"
    assert "annee" in cols and cols["annee"].original == "Année"


def test_finding3_xlsx_dates_become_iso_text_and_percentages_keep_display_scale(tmp_path: Path) -> None:
    # Build an XLSX with explicit styles.xml: xf 0=General, xf 1=numFmtId 14 (date), xf 2=numFmtId 10 (0.00%).
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<cellXfs count="3">'
        '<xf numFmtId="0"/><xf numFmtId="14"/><xf numFmtId="10"/>'
        '</cellXfs></styleSheet>'
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
        '<row r="1">'
        '<c r="A1" t="inlineStr"><is><t>Date</t></is></c>'
        '<c r="B1" t="inlineStr"><is><t>Share</t></is></c>'
        '</row>'
        '<row r="2">'
        '<c r="A2" s="1"><v>45292</v></c>'
        '<c r="B2" s="2"><v>0.25</v></c>'
        '</row>'
        '<row r="3">'
        '<c r="A3" s="1"><v>45323</v></c>'
        '<c r="B3" s="2"><v>0.5</v></c>'
        '</row>'
        '</sheetData></worksheet>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/workbook.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    '<sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>')
        zf.writestr("xl/_rels/workbook.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
                    '</Relationships>')
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    data_dir = tmp_path / "data"
    src = _make_source(data_dir, "dates_pct.xlsx", buf.getvalue(), "S_DP")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        res = store.materialize(src)
        cols = {c.name: c for c in res.tables[0].columns}
        assert cols["date"].sql_type == "TEXT"
        assert cols["share"].sql_type in ("INTEGER", "REAL") and cols["share"].unit == "%"
        from contextlib import closing
        with closing(sqlite3.connect(f"{res.db_path.as_uri()}?mode=ro", uri=True)) as c:
            rows = c.execute("SELECT date, share FROM data ORDER BY _row").fetchall()
        assert rows == [("2024-01-01", 25), ("2024-02-01", 50)]


def test_finding5_and_6_full_pass_typing_beyond_row_500_and_thousands_comma(tmp_path: Path) -> None:
    from contextlib import closing

    data_dir = tmp_path / "data"
    lines = ["code,val,grouped"]
    for i in range(1, 551):
        code = "0042" if i == 540 else str(i)
        val = "n/a" if i == 545 else f"{i}.5"
        grouped = "1,000,000" if i == 500 else ("1,000" if i % 2 == 0 else "2,500")
        lines.append(f'{code},{val},"{grouped}"')
    src = _make_source(data_dir, "long.csv", ("\n".join(lines) + "\n").encode("utf-8"), "S_LONG")

    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), None) as store:
        res = store.materialize(src)
        cols = {c.name: c.sql_type for c in res.tables[0].columns}
        assert cols["code"] == "TEXT"
        assert cols["val"] == "REAL"
        assert cols["grouped"] == "INTEGER"
        with closing(sqlite3.connect(f"{res.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute("SELECT code FROM long WHERE _row = 540").fetchone() == ("0042",)
            cnt, null_v = c.execute("SELECT COUNT(val), MIN(CASE WHEN _row=545 THEN val END) FROM long").fetchone()
            assert cnt == 549 and null_v is None
            assert c.execute("SELECT SUM(grouped) FROM long WHERE _row <= 2").fetchone() == (3500,)


def test_finding8_cache_key_includes_all_tool_settings_filename_and_reader(tmp_path: Path) -> None:
    from dataclasses import replace
    import genai_skopje.sql.store as store_mod

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s1 = _make_source(data_dir, "a.csv", b"x,y\n1,2\n", "S1")
    s2 = replace(s1, original_file="renamed.csv")
    st1 = SqlStore(data_dir, readers, tools, tmp_path / "c")
    st2 = SqlStore(data_dir, readers, replace(tools, catalogue_note_chars=tools.catalogue_note_chars + 1), tmp_path / "c")
    assert st1._cache_key(s1, "table") != st2._cache_key(s1, "table")
    assert st1._cache_key(s1, "table") != st1._cache_key(s2, "table")
    assert st1._cache_key(s1, "table") != st1._cache_key(s1, "json")
    # F6: modifying a dependency file changes _compute_code_fingerprint!
    dep = tmp_path / "dep.py"
    dep.write_text("X = 1\n", encoding="utf-8")
    fp1 = store_mod._compute_code_fingerprint((dep,))
    dep.write_text("X = 2\n", encoding="utf-8")
    fp2 = store_mod._compute_code_fingerprint((dep,))
    assert fp1 != fp2


def test_r003_f4_f5_f8_f9_f13_and_repeating_blocks_and_sparse_markers(tmp_path: Path) -> None:
    from contextlib import closing
    from genai_skopje.readers import ReadError
    from genai_skopje.sql.engine import SqlSession

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # F5: "0,125","0,250" -> REAL (SUM = 0.375); ambiguous "41,996","42,001" alone -> TEXT (never x1000!)
    s_f5 = _make_source(data_dir, "dec.csv", b'eu0,ambig\n"0,125","41,996"\n"0,250","42,001"\n', "S_F5")
    # F4: 100,000-char cell truncated <= max_value_bytes so SqlSession SELECT * & sample_rows never fail!
    huge = "x" * 100_000
    s_f4 = _make_source(data_dir, "huge.json", json.dumps([{"id": 1, "blob": huge}]).encode("utf-8"), "S_F4")
    # F13: ZIP where ALL members are damaged raises ReadError (Unreadable, never Document!)
    zbad = io.BytesIO()
    with zipfile.ZipFile(zbad, "w") as zf:
        zf.writestr("bad.csv", b"a,b\n1,\x00x\n")
    s_f13 = _make_source(data_dir, "all_bad.zip", zbad.getvalue(), "S_F13")

    # Repeating block labels (2 breakdowns per city) split cleanly into <sheet>_1 & <sheet>_2 + sparse [z] numeric col!
    wb_rep = _make_minimal_xlsx([
        ("Stats", [
            ["Energy (GWh)", "Energy (GWh)", "Energy (GWh)"],
            ["North", "2023", "2024"],
            ["Heat", "[z]", 60.0],
            ["Total", "[z]", 60.0],
            [],
            ["North", "2023", "2024"],
            ["Homes", 40.0, 45.0],
            ["Total", 40.0, 45.0],
            [],
            ["South", "2023", "2024"],
            ["Heat", "[x]", 30.0],
            ["Total", "[x]", 30.0],
            [],
            ["South", "2023", "2024"],
            ["Homes", 20.0, 30.0],
            ["Total", 20.0, 30.0],
        ]),
        ("Notes", [["Note", "Text"], ["1²", "Superscript digit note"]]),
    ], merges={"Stats": ["A1:C1"]})
    s_rep = _make_source(data_dir, "rep.xlsx", wb_rep, "S_REP")

    with SqlStore(data_dir, readers, tools, None, max_value_bytes=4096) as store:
        m_f5 = store.materialize(s_f5)
        cols5 = {c.name: c.sql_type for c in m_f5.tables[0].columns}
        assert cols5 == {"_row": "INTEGER", "eu0": "REAL", "ambig": "TEXT"}
        with closing(sqlite3.connect(f"{m_f5.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute("SELECT ROUND(SUM(eu0), 4), MIN(ambig) FROM dec").fetchone() == (0.375, "41,996")

        m_f4 = store.materialize(s_f4)
        with SqlSession([("S1", m_f4)], max_value_bytes=4096) as sess:
            assert len(sess.sample_rows("huge", 1)) == 1
            res4 = sess.execute("SELECT id, length(blob) FROM huge")
            assert res4.ok and res4.rows[0][0] == 1 and res4.rows[0][1] <= 4096

        with pytest.raises(ReadError):
            store.materialize(s_f13)

        m_rep = store.materialize(s_rep)
        tnames = [t.name for t in m_rep.tables]
        assert "stats" in tnames
        # Repeating block labels disambiguate `_block` while preserving original `row_label` text untouched!
        with SqlSession([("S1", m_rep)]) as sess:
            assert sess.execute("SELECT SUM(c_2024) FROM stats WHERE _block='North' AND row_label='Total'").rows == ((60,),)
            assert sess.execute("SELECT SUM(c_2024) FROM stats WHERE _block='North (2)' AND row_label='Total'").rows == ((45,),)
            assert sess.execute("SELECT SUM(c_2023) FROM stats WHERE _block='North (2)'").rows == ((80,),)


def test_r004_mixed_thousands_section_blocks_surrogates_and_nested_zip(tmp_path: Path) -> None:
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1. Proven EN thousands (`980,"1,250","1,234,567"`) -> INTEGER (`SUM = 1236797`),
    #    while sibling decimal-dot column (`41.9965`) MUST NOT force ambiguous `1,250` to INTEGER (П2)!
    s_mix = _make_source(
        data_dir, "mix.csv",
        b'mixed,lat,sib_ambig\n980,41.9965,"1,250"\n"1,250",42.0012,"2,500"\n"1,234,567",42.0100,"12,750"\n', "S_MIX",
    )
    s_ambig_only = _make_source(
        data_dir, "ambig_only.csv", b'only_ambig\n"1,250"\n"2,300"\n"3,400"\n', "S_AMBIG",
    )
    # 2. Pre-header section titles ("Schools" vs "Homes") above repeating "North" blocks disambiguate `_block`!
    wb_sec = _make_minimal_xlsx([
        ("Report", [
            ["Schools"],
            ["North", "2023", "2024"],
            ["Primary", 30.0, 35.0],
            ["Total", 60.0, 70.0],
            [],
            ["Homes"],
            ["North", "2023", "2024"],
            ["Apartments", 20.0, 25.0],
            ["Total", 45.0, 50.0],
        ]),
    ])
    s_sec = _make_source(data_dir, "sec.xlsx", wb_sec, "S_SEC")
    # 3. Lone UTF-16 surrogate in JSON (`"\ud800"`) is sanitized with UTF-8 replacement char, NEVER failing!
    s_surr = _make_source(data_dir, "surr.json", b'[{"id": 1, "name": "park \\ud800 ok"}]', "S_SURR")
    # 4. ZIP containing ONLY a nested ZIP (`only_nested.zip`) materializes inner CSV cleanly!
    in_buf = io.BytesIO()
    with zipfile.ZipFile(in_buf, "w") as iz:
        iz.writestr("trees.csv", "id,count\n1,15\n2,25\n")
    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w") as oz:
        oz.writestr("inner.zip", in_buf.getvalue())
    s_only_nest = _make_source(data_dir, "only_nested.zip", out_buf.getvalue(), "S_ONZ")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_mix = store.materialize(s_mix)
        c_mix = {c.name: c.sql_type for c in m_mix.tables[0].columns}
        assert c_mix == {"_row": "INTEGER", "mixed": "INTEGER", "lat": "REAL", "sib_ambig": "TEXT"}
        with closing(sqlite3.connect(f"{m_mix.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute("SELECT SUM(mixed), MIN(sib_ambig) FROM mix").fetchone() == (1236797, "1,250")
        m_amb = store.materialize(s_ambig_only)
        col_amb = next(c for c in m_amb.tables[0].columns if c.name == "only_ambig")
        assert col_amb.sql_type == "TEXT" and col_amb.unit == "comma_digits"

        m_sec = store.materialize(s_sec)
        with SqlSession([("S1", m_sec)]) as sess:
            assert sess.execute(
                "SELECT c_2023 FROM report WHERE _block='Schools - North' AND row_label='Total'"
            ).rows == ((60,),)
            assert sess.execute(
                "SELECT c_2023 FROM report WHERE _block='Homes - North' AND row_label='Total'"
            ).rows == ((45,),)

        m_surr = store.materialize(s_surr)
        with SqlSession([("S1", m_surr)]) as sess:
            r_surr = sess.execute("SELECT id, name FROM surr")
            assert r_surr.ok and r_surr.rows == ((1, "park ? ok"),)

        m_onz = store.materialize(s_only_nest)
        assert len(m_onz.tables) == 1 and m_onz.tables[0].member_path == "inner.zip/trees.csv"
        with SqlSession([("S1", m_onz)]) as sess:
            assert sess.execute("SELECT SUM(count) FROM trees").rows == ((40,),)


def test_r005_context_crs_hms_seconds_gpkg_bbox_and_auto_indexes(tmp_path: Path) -> None:
    import struct
    from contextlib import closing
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers, tools = load_reader_settings(), load_tool_settings()
    ctx_crs = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    assert ctx_crs is not None and ctx_crs[1] == "EPSG:2154"

    # 1. WKT without SRID: NULL without context CRS, exact planar m2 + bbox + title note WITH context CRS!
    s_wkt = _make_source(
        data_dir, "planar_wkt.csv",
        b'id,geom\n1,"POLYGON ((650000 6860000, 650050 6860000, 650050 6860040, 650000 6860040, 650000 6860000))"\n',
        "S_PWKT",
    )
    # 2. GeoJSON without "crs" and planar coordinates
    gj_planar = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature", "properties": {"id": 1},
            "geometry": {"type": "Polygon", "coordinates": [[
                [650000, 6860000], [650050, 6860000], [650050, 6860040], [650000, 6860040], [650000, 6860000],
            ]]},
        }],
    }
    s_gj = _make_source(data_dir, "planar.geojson", json.dumps(gj_planar).encode("utf-8"), "S_PGJ")
    # 3. GPKG with srs_id = -1 (undefined cartesian)
    ring = [(650000.0, 6860000.0), (650050.0, 6860000.0), (650050.0, 6860040.0),
            (650000.0, 6860040.0), (650000.0, 6860000.0)]
    wkb = bytearray(struct.pack("<BIII", 1, 3, 1, len(ring)))
    for x, y in ring:
        wkb.extend(struct.pack("<dd", x, y))
    gp_undef = struct.pack("<2sBBi", b"GP", 0, 1, -1) + bytes(wkb)
    gconn = sqlite3.connect(":memory:")
    gconn.execute(
        "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER, organization TEXT, "
        "organization_coordsys_id INTEGER, definition TEXT)"
    )
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Undefined', -1, 'NONE', -1, 'undefined')")
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('zones', 'features')")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('zones', 'geom')")
    gconn.execute("CREATE TABLE zones (fid INTEGER PRIMARY KEY, geom BLOB)")
    gconn.execute("INSERT INTO zones VALUES (1, ?)", (gp_undef,))
    s_gp = _make_source(data_dir, "undef.gpkg", gconn.serialize(), "S_PGP")
    gconn.close()

    # 4. GTFS stop_times with >24h times + auto-indexing threshold
    gtfs_rows = ["trip_id,arrival_time,departure_time,stop_id"]
    for i in range(6):
        arr = "25:30:00" if i == 5 else f"08:1{i}:30"
        gtfs_rows.append(f"T{i % 2},{arr},{arr},STOP_{i}")
    s_gtfs = _make_source(data_dir, "stop_times.txt", ("\n".join(gtfs_rows) + "\n").encode("utf-8"), "S_GTFS")

    with SqlStore(data_dir, readers, tools, cache_dir, index_min_rows=5, index_max_cols=4) as store:
        # Without context CRS -> NO geom_area_m2 assumed!
        assert "geom_area_m2" not in {c.name for c in store.materialize(s_wkt).tables[0].columns}
        assert "geom_area_m2" not in {c.name for c in store.materialize(s_gj).tables[0].columns}
        assert "geom_area_m2" not in {c.name for c in store.materialize(s_gp).tables[0].columns}

        # With context CRS -> exact 2000.0 m2 + bbox + CRS note in title!
        for src in (s_wkt, s_gj, s_gp):
            res = store.materialize(src, crs_override=ctx_crs)
            tbl = res.tables[0]
            assert "CRS from context: EPSG:2154" in tbl.title
            cnames = {c.name for c in tbl.columns}
            assert "geom_area_m2" in cnames and "bbox_min_x" in cnames
            with closing(sqlite3.connect(f"{res.db_path.as_uri()}?mode=ro", uri=True)) as c:
                area, min_x, max_y = c.execute(
                    f"SELECT geom_area_m2, bbox_min_x, bbox_max_y FROM {tbl.name}"
                ).fetchone()
                assert area == 2000.0 and min_x == 650000.0 and max_y == 6860040.0

        r_gtfs = store.materialize(s_gtfs)
        with closing(sqlite3.connect(f"{r_gtfs.db_path.as_uri()}?mode=ro", uri=True)) as c:
            secs = [r[0] for r in c.execute("SELECT arrival_time_sec FROM stop_times ORDER BY _row").fetchall()]
            assert secs[0] == 29430 and secs[-1] == 91800
            idxs = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()]
            assert any(ix.startswith("idx_stop_times_") for ix in idxs)


def test_r006_store_analyzer_hms_geojson_gpkg_workbook_and_zip_branches(tmp_path: Path) -> None:
    from dataclasses import replace
    from types import SimpleNamespace
    import genai_skopje.sql.store as store_mod
    from genai_skopje.sql.geometry import extract_context_crs

    # 1. _ColAnalyzer('1e5'), parse_hms_seconds edges, _create_auto_indexes (>80 len & prio=2), ragged non-WKT row
    an_exp = store_mod._ColAnalyzer()
    an_exp.feed("1e5")
    assert an_exp.finish() == ("REAL", "")
    assert store_mod.parse_hms_seconds(None) is None
    assert store_mod.parse_hms_seconds(True) is None
    assert store_mod.parse_hms_seconds("8:00") is None
    assert store_mod.parse_hms_seconds("12:3:00") is None
    assert store_mod.parse_hms_seconds("12:60:00") is None

    with sqlite3.connect(":memory:") as c:
        c.execute(store_mod._META_DDL)
        m_rag = store_mod._create_and_stream_rows(
            c, "rag", ["city"], iter([(1, ["Skopje", "x" * 90]), (2, ["Bitola", "y"])]),
            original_name="rag", locator_kind="row", wkt_detect=False, index_min_rows=2, index_max_cols=4,
        )
        assert m_rag is not None and len(m_rag.columns) == 3

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    ctx_crs = extract_context_crs("Planar geometry uses EPSG:2154 metres.")

    # 2. WKT Point with crs_override (m_ctx has no area/length -> used_ctx_crs stays False)
    s_pt = _make_source(data_dir, "pts.csv", b'id,wkt\n1,"POINT (10 20)"\n', "S_PT")
    # 3. GeoJSON with null crs, streamed GeoJSON with non-dict item & null geometry + streamed JSON array with non-dict
    gj_null_crs = {"type": "FeatureCollection", "crs": None, "features": [{"type": "Feature", "properties": {"id": 1}, "geometry": None}]}
    s_gj_nc = _make_source(data_dir, "nc.geojson", json.dumps(gj_null_crs).encode("utf-8"), "S_GJNC")
    gj_stream = {"type": "FeatureCollection", "features": ["bad", {"type": "Feature", "properties": {"id": 2}, "geometry": None}]}
    s_gj_st = _make_source(data_dir, "st.geojson", json.dumps(gj_stream).encode("utf-8"), "S_GJST")
    s_j_arr = _make_source(data_dir, "arr.json", json.dumps([123, {"id": 1, "v": "a"}, {"id": 2, "v": "b"}]).encode("utf-8"), "S_JARR")

    # 4. GPKG with srs_id > 0 'undefined' WKT + geometry table where all rows have NULL geom
    gconn = sqlite3.connect(":memory:")
    gconn.execute("CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER, organization TEXT, organization_coordsys_id INTEGER, definition TEXT)")
    gconn.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('UndefPos', 999, 'NONE', 999, 'undefined')")
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('empty_geom', 'features')")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('empty_geom', 'geom')")
    gconn.execute("CREATE TABLE empty_geom (fid INTEGER PRIMARY KEY, geom BLOB)")
    gconn.execute("INSERT INTO empty_geom VALUES (1, NULL)")
    s_gp_null = _make_source(data_dir, "null_geom.gpkg", gconn.serialize(), "S_GPN")
    gconn.close()

    # 5. Workbook notes duplicate number + nested ZIP max_zip_depth=0 & corrupt nested ZIP ReadError
    wb_notes = _make_minimal_xlsx([
        ("Data", [["Item", "Val"], ["A [note 1]", 10]]),
        ("Notes", [["Note", "Text"], ["1", "First"], ["1", "Duplicate"], ["99", "Other"]]),
    ])
    s_wbn = _make_source(data_dir, "notes_dup.xlsx", wb_notes, "S_WBN")
    z_corrupt = io.BytesIO()
    with zipfile.ZipFile(z_corrupt, "w") as zf:
        zf.writestr("bad_inner.zip", b"PK\x03\x04corrupt_zip_bytes")
        zf.writestr("ok.csv", "a,b\n1,2\n")
    s_zcor = _make_source(data_dir, "zcor.zip", z_corrupt.getvalue(), "S_ZCOR")

    small_readers = replace(readers, max_json_bytes=20, max_zip_depth=0)
    with SqlStore(data_dir, readers, tools, None) as store:
        assert "CRS from context" not in store.materialize(s_pt, crs_override=ctx_crs).tables[0].title
        assert store.materialize(s_gj_nc, crs_override=ctx_crs).tables[0].row_count == 1
        assert "geom_type" not in {c.name for c in store.materialize(s_gp_null).tables[0].columns}
        assert any(t.name == "notes" for t in store.materialize(s_wbn).tables)
        assert [t.name for t in store.materialize(s_zcor).tables] == ["ok"]

    with SqlStore(data_dir, small_readers, tools, None) as store_sm:
        m_st = store_sm.materialize(s_gj_st, crs_override=ctx_crs)
        assert m_st.tables[0].row_count == 1 and "CRS from context" not in m_st.tables[0].title
        assert store_sm.materialize(s_j_arr).tables[0].row_count == 2
        # With max_zip_depth=0, nested zip is skipped cleanly and ok.csv still materializes!
        in_z = io.BytesIO()
        with zipfile.ZipFile(in_z, "w") as iz:
            iz.writestr("sub.csv", "x,y\n1,2\n")
        out_z = io.BytesIO()
        with zipfile.ZipFile(out_z, "w") as oz:
            oz.writestr("nested.zip", in_z.getvalue())
            oz.writestr("top.csv", "x,y\n3,4\n")
        s_zd0 = _make_source(data_dir, "zd0.zip", out_z.getvalue(), "S_ZD0")
        assert [t.name for t in store_sm.materialize(s_zd0).tables] == ["top"]

    # 6. Workbook block edge helpers: blank title row, 1-col block, layered dup labels, empty header_rows & 2 trailing titles
    rmap = {
        1: ({"A": "   "}, {}),
        2: ({"A": "Row1", "B": "10"}, {"B": 10}),
        3: ({"A": "Sub1"}, {}),
        4: ({"A": "Sub2"}, {}),
        5: ({"A": "Sub3"}, {}),
        6: ({"A": "Hdr2", "B": "Val"}, {}),
    }
    assert store_mod._row_title_text(rmap, [1]) == ""
    blk_1col = SimpleNamespace(columns=[SimpleNamespace(column="A", labels=("Only",), unit="")], label="T", header_rows=(), unit="")
    assert not store_mod._is_pre_header_title_row(blk_1col, {"A": "Title"}, {})
    b_l1 = SimpleNamespace(columns=[SimpleNamespace(column="A", labels=("SecA", "Row"), unit=""), SimpleNamespace(column="B", labels=("Val",), unit="")], label="Dup", header_rows=(), unit="")
    b_l2 = SimpleNamespace(columns=[SimpleNamespace(column="A", labels=("SecB", "Row"), unit=""), SimpleNamespace(column="B", labels=("Val",), unit="")], label="Dup", header_rows=(6,), unit="")
    assert store_mod._resolve_block_labels([(0, b_l1, [2], ""), (1, b_l2, [2], "")]) == ["SecA - Row", "SecB - Row"]
    with sqlite3.connect(":memory:") as c:
        c.execute(store_mod._META_DDL)
        sh_empty = SimpleNamespace(name="S", title="", blocks=(SimpleNamespace(columns=[], label="", header_rows=(6,), unit=""),))
        assert store_mod._materialize_workbook_sheet(c, sh_empty, {6: ({"A": "H"}, {})}, [6], set(), "sheet_row", "", []) == []
        sh_trail = SimpleNamespace(name="S2", title="", blocks=(b_l1, b_l2))
        res_tr = store_mod._materialize_workbook_sheet(c, sh_trail, rmap, [1, 2, 3, 4, 5, 6], set(), "sheet_row", "", [])
        assert len(res_tr) == 1


def test_r007_pass1_z1_s1_s5_lonlat_geojson_and_gpkg_srs0_ignore_context_crs_and_cache_reuse(tmp_path: Path) -> None:
    import struct
    from contextlib import closing
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers, tools = load_reader_settings(), load_tool_settings()
    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    assert ctx_2154 is not None

    # З1a: GeoJSON without `crs` in lon/lat (~3.10, 50.62) MUST stay CRS84 (~17,027 m2, NEVER 0.0, NO context title)!
    gj_lonlat = {
        "type": "FeatureCollection",
        "features": [{
            "type": "Feature", "properties": {"id": 1},
            "geometry": {"type": "Polygon", "coordinates": [[
                [3.100, 50.620], [3.102, 50.620], [3.102, 50.621], [3.100, 50.621], [3.100, 50.620],
            ]]},
        }],
    }
    s_gj_ll = _make_source(data_dir, "lille.geojson", json.dumps(gj_lonlat).encode("utf-8"), "S_GJLL")

    # З1b: GPKG with srs_id = 0 (undefined geographic) in lon/lat (~3.10, 50.62) MUST stay CRS84, while planar uses ctx!
    ll_ring = [(3.100, 50.620), (3.102, 50.620), (3.102, 50.621), (3.100, 50.621), (3.100, 50.620)]
    wkb_ll = bytearray(struct.pack("<BIII", 1, 3, 1, len(ll_ring)))
    for x, y in ll_ring:
        wkb_ll.extend(struct.pack("<dd", x, y))
    gp_srs0_ll = struct.pack("<2sBBi", b"GP", 0, 1, 0) + bytes(wkb_ll)
    gconn = sqlite3.connect(":memory:")
    gconn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    gconn.execute("INSERT INTO gpkg_contents VALUES ('parks_ll', 'features')")
    gconn.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('parks_ll', 'geom')")
    gconn.execute("CREATE TABLE parks_ll (fid INTEGER PRIMARY KEY, geom BLOB)")
    gconn.execute("INSERT INTO parks_ll VALUES (1, ?)", (gp_srs0_ll,))
    pl_ring = [(650000.0, 6860000.0), (650050.0, 6860000.0), (650050.0, 6860040.0), (650000.0, 6860040.0), (650000.0, 6860000.0)]
    wkb_pl = bytearray(struct.pack("<BIII", 1, 3, 1, len(pl_ring)))
    for x, y in pl_ring:
        wkb_pl.extend(struct.pack("<dd", x, y))
    gp_srs0_pl = struct.pack("<2sBBi", b"GP", 0, 1, 0) + bytes(wkb_pl)
    gconn.execute("INSERT INTO gpkg_contents VALUES ('parks_pl', 'features')")
    gconn.execute("INSERT INTO gpkg_geometry_columns VALUES ('parks_pl', 'geom')")
    gconn.execute("CREATE TABLE parks_pl (fid INTEGER PRIMARY KEY, geom BLOB)")
    gconn.execute("INSERT INTO parks_pl VALUES (1, ?)", (gp_srs0_pl,))
    s_gp0 = _make_source(data_dir, "srs0.gpkg", gconn.serialize(), "S_GP0")
    gconn.close()

    # С5: Non-geometry CSV reuses exact same db_path regardless of crs_override!
    s_plain = _make_source(data_dir, "plain.csv", b"a,b\n1,2\n", "S_PLN")

    with SqlStore(data_dir, readers, tools, cache_dir) as store:
        m_no_ctx = store.materialize(s_gj_ll)
        m_with_ctx = store.materialize(s_gj_ll, crs_override=ctx_2154)
        assert "CRS from context" not in m_with_ctx.tables[0].title
        with closing(sqlite3.connect(f"{m_no_ctx.db_path.as_uri()}?mode=ro", uri=True)) as c1, closing(
            sqlite3.connect(f"{m_with_ctx.db_path.as_uri()}?mode=ro", uri=True)
        ) as c2:
            a1 = c1.execute("SELECT geom_area_m2 FROM lille").fetchone()[0]
            a2 = c2.execute("SELECT geom_area_m2 FROM lille").fetchone()[0]
            assert a1 > 15000.0 and a2 == pytest.approx(a1)

        mg0 = store.materialize(s_gp0, crs_override=ctx_2154)
        assert "CRS from context" not in mg0.tables[0].title
        assert "CRS from context: EPSG:2154" in mg0.tables[1].title
        with closing(sqlite3.connect(f"{mg0.db_path.as_uri()}?mode=ro", uri=True)) as cg:
            ag = cg.execute("SELECT geom_area_m2 FROM parks_ll").fetchone()[0]
            ap = cg.execute("SELECT geom_area_m2 FROM parks_pl").fetchone()[0]
            assert ag == pytest.approx(a1) and ap == 2000.0

        mp1 = store.materialize(s_plain)
        mp2 = store.materialize(s_plain, crs_override=ctx_2154)
        assert mp1.db_path == mp2.db_path


def test_r007b_z3_indexed_key_column_preserves_file_order_on_limit_1(tmp_path: Path) -> None:
    from contextlib import closing
    from genai_skopje.sql.engine import SqlSession

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = ["stop_code,stop_name", "Z999,Zebra", *(f"A{i:03d},Alpha_{i}" for i in range(2, 61))]
    s_stops = _make_source(data_dir, "stops.csv", ("\n".join(rows) + "\n").encode("utf-8"), "S_STOPS_Z3")

    with SqlStore(data_dir, readers, tools, None, index_min_rows=10, index_max_cols=4) as store:
        ms = store.materialize(s_stops)
        with closing(sqlite3.connect(f"{ms.db_path.as_uri()}?mode=ro", uri=True)) as c:
            idxs = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()]
            assert any("stop_code" in ix for ix in idxs)
            eqp = " ".join(str(r[-1]) for r in c.execute(
                "EXPLAIN QUERY PLAN SELECT stop_name FROM stops WHERE stop_code = 'Z999'"
            ).fetchall())
            assert "USING INDEX" in eqp
        with SqlSession([("S1", ms)]) as sess:
            assert sess.execute("SELECT stop_code FROM stops LIMIT 1").rows == (("Z999",),)


def test_r007b_s2_custom_sql_key_settings_control_auto_indexes(tmp_path: Path) -> None:
    from contextlib import closing

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = ["item_id,item_tag,val", *(f"ID_{i},TAG_{i},{i}" for i in range(1, 61))]
    s_items = _make_source(data_dir, "items.csv", ("\n".join(rows) + "\n").encode("utf-8"), "S_ITEMS_S2")

    with SqlStore(
        data_dir, readers, tools, None, index_min_rows=10, index_max_cols=4,
        key_exact_names=(), key_suffixes=("_tag",), key_prefixes=(),
    ) as store_custom, SqlStore(data_dir, readers, tools, None, index_min_rows=10, index_max_cols=4) as store_def:
        assert store_custom._cache_key(s_items, "table") != store_def._cache_key(s_items, "table")
        mi = store_custom.materialize(s_items)
        with closing(sqlite3.connect(f"{mi.db_path.as_uri()}?mode=ro", uri=True)) as c:
            idxs = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()]
            assert any("item_tag" in ix for ix in idxs)
            assert not any("item_id" in ix for ix in idxs)


def test_r007b_p2_ambig_comma3_with_plain_int_stays_text_unless_en_thous_proven(tmp_path: Path) -> None:
    from contextlib import closing

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    csv_bytes = (
        b'ambig_with_int,proven_en_int,proven_en_float\n'
        b'3,"1,250","1,250"\n'
        b'"1,250","1,234,567","1,234.5"\n'
        b'"2,300",3,"2,500"\n'
    )
    s_csv = _make_source(data_dir, "nums.csv", csv_bytes, "S_P2_INT")
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_csv)
        cols = {c.name: c for c in m.tables[0].columns}
        assert cols["ambig_with_int"].sql_type == "TEXT" and cols["ambig_with_int"].unit == "comma_digits"
        assert cols["proven_en_int"].sql_type == "INTEGER"
        assert cols["proven_en_float"].sql_type == "REAL"
        with closing(sqlite3.connect(f"{m.db_path.as_uri()}?mode=ro", uri=True)) as c:
            assert c.execute("SELECT SUM(proven_en_int), SUM(proven_en_float) FROM nums").fetchone() == (1235820, 4984.5)


def test_r007b_crs_rule3_streamed_geojson_crs_after_features_beats_context(tmp_path: Path) -> None:
    from contextlib import closing
    from dataclasses import replace
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    readers = replace(load_reader_settings(), max_json_bytes=32)
    tools = load_tool_settings()
    # Streamed GeoJSON where `crs` (projected metres) appears AFTER `features`, with EPSG:3857 in Context:
    # own CRS MUST win -> exact 10,000.0 m2 (NOT ~5,519.77 m2 from Web Mercator Context)!
    gj_raw = (
        '{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"id":1},'
        '"geometry":{"type":"Polygon","coordinates":[[[2382000,5160000],[2382100,5160000],'
        '[2382100,5160100],[2382000,5160100],[2382000,5160000]]]}}],'
        '"crs":{"type":"name","properties":{"name":"+proj=utm +zone=34 +units=m"}}}'
    ).encode("utf-8")
    s_gj = _make_source(data_dir, "late_crs.geojson", gj_raw, "S_LATE_CRS")
    ctx_3857 = extract_context_crs("Planar geometry uses EPSG:3857 metres.")
    assert ctx_3857 is not None

    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_gj, crs_override=ctx_3857)
        assert "CRS from context" not in m.tables[0].title
        with closing(sqlite3.connect(f"{m.db_path.as_uri()}?mode=ro", uri=True)) as c:
            area = c.execute("SELECT geom_area_m2 FROM late_crs").fetchone()[0]
            assert area == pytest.approx(10000.0)


def test_r007b_crs_rule5_wkt_csv_no_srid_lonlat_ignores_projected_context(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s_wkt_ll = _make_source(
        data_dir, "ll_wkt.csv",
        b'id,geom\n1,"POLYGON ((21.40 41.99, 21.41 41.99, 21.41 42.00, 21.40 42.00, 21.40 41.99))"\n',
        "S_WKT_LL",
    )
    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    assert ctx_2154 is not None

    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_wkt_ll, crs_override=ctx_2154)
        cnames = {c.name for c in m.tables[0].columns}
        assert "geom_area_m2" not in cnames and "geom_length_m" not in cnames
        assert "CRS from context" not in m.tables[0].title


def test_r007b_crs_layer_consistency_mixed_file_uses_single_crs(tmp_path: Path) -> None:
    from contextlib import closing
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    # Mixed GeoJSON (no `crs`): feature 1 inside ±180/±90, feature 2 planar (650000, 6860000).
    # Whole layer MUST use ONE single CRS (projected EPSG:2154 with Context, or NULL without Context — NEVER 2 CRS!).
    gj_mixed = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature", "properties": {"id": 1},
                "geometry": {"type": "Polygon", "coordinates": [[
                    [3.100, 50.620], [3.102, 50.620], [3.102, 50.621], [3.100, 50.621], [3.100, 50.620],
                ]]},
            },
            {
                "type": "Feature", "properties": {"id": 2},
                "geometry": {"type": "Polygon", "coordinates": [[
                    [650000, 6860000], [650050, 6860000], [650050, 6860040], [650000, 6860040], [650000, 6860000],
                ]]},
            },
        ],
    }
    s_mix = _make_source(data_dir, "mixed.geojson", json.dumps(gj_mixed).encode("utf-8"), "S_MIX_CRS")
    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_no_ctx = store.materialize(s_mix)
        assert "geom_area_m2" not in {c.name for c in m_no_ctx.tables[0].columns}
        m_ctx = store.materialize(s_mix, crs_override=ctx_2154)
        with closing(sqlite3.connect(f"{m_ctx.db_path.as_uri()}?mode=ro", uri=True)) as c:
            areas = [r[0] for r in c.execute("SELECT geom_area_m2 FROM mixed ORDER BY id").fetchall()]
            # Rule 6b: lon/lat row without its own CRS NEVER gets projected Context -> NULL; planar row gets 2000.0 m2!
            assert areas[0] is None and areas[1] == 2000.0


def test_r008_crs_rule6a_gpkg_mixed_srs_uses_each_rows_own_crs_including_srs0(tmp_path: Path) -> None:
    import struct
    from contextlib import closing
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gpkg_path = data_dir / "sources" / "mixed_srs.gpkg"
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    def _wkb_poly(ring: list[tuple[float, float]]) -> bytes:
        pts = b"".join(struct.pack("<dd", x, y) for x, y in ring)
        return struct.pack("<BII", 1, 3, 1) + struct.pack("<I", len(ring)) + pts

    def _gpkg_blob(srs_id: int, wkb: bytes) -> bytes:
        return b"GP" + bytes([0, 1]) + struct.pack("<i", srs_id) + wkb

    wkb_2154 = _wkb_poly([(650000, 6860000), (650050, 6860000), (650050, 6860040), (650000, 6860040), (650000, 6860000)])
    wkb_ll = _wkb_poly([(3.100, 50.620), (3.102, 50.620), (3.102, 50.621), (3.100, 50.621), (3.100, 50.620)])
    with closing(sqlite3.connect(gpkg_path)) as c:
        c.execute(
            "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT, srs_id INTEGER PRIMARY KEY, organization TEXT, "
            "organization_coordsys_id INTEGER, definition TEXT)"
        )
        c.execute("INSERT INTO gpkg_spatial_ref_sys VALUES ('Undefined', 0, 'NONE', 0, 'undefined')")
        c.execute(
            "INSERT INTO gpkg_spatial_ref_sys VALUES ('RGF93', 2154, 'EPSG', 2154, "
            "'PROJCS[\"RGF93\",UNIT[\"metre\",1]]')"
        )
        c.execute("CREATE TABLE gpkg_contents (table_name TEXT PRIMARY KEY, data_type TEXT, identifier TEXT)")
        c.execute("INSERT INTO gpkg_contents VALUES ('parcels', 'features', 'parcels')")
        c.execute(
            "CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT, geometry_type_name TEXT, "
            "srs_id INTEGER, z TINYINT, m TINYINT)"
        )
        c.execute("INSERT INTO gpkg_geometry_columns VALUES ('parcels', 'geom', 'POLYGON', 2154, 0, 0)")
        c.execute("CREATE TABLE parcels (id INTEGER PRIMARY KEY, geom BLOB)")
        c.execute("INSERT INTO parcels VALUES (1, ?)", (_gpkg_blob(2154, wkb_2154),))
        c.execute("INSERT INTO parcels VALUES (2, ?)", (_gpkg_blob(0, wkb_ll),))
        c.commit()

    src = Source("S_GPKG_MIX", "sources/mixed_srs.gpkg", "test", "mixed_srs.gpkg", "pub", "CC0",
                 gpkg_path.stat().st_size, _sha256(gpkg_path))
    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(src, crs_override=ctx_2154)
        with closing(sqlite3.connect(f"{m.db_path.as_uri()}?mode=ro", uri=True)) as c:
            areas = [r[0] for r in c.execute("SELECT geom_area_m2 FROM parcels ORDER BY id").fetchall()]
            assert areas[0] == 2000.0
            # Row 2 declares explicit srs_id=0 with lon/lat coordinates -> geographic CRS84 (~15,700 m²), NOT ~0.0!
            assert areas[1] is not None and 10000.0 < areas[1] < 25000.0


def test_r008_crs_rule6b_mixed_geojson_lonlat_row_gets_null_not_near_zero_under_projected_context(tmp_path: Path) -> None:
    from contextlib import closing
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gj_mixed = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature", "properties": {"id": 1},
                "geometry": {"type": "Polygon", "coordinates": [[
                    [3.100, 50.620], [3.102, 50.620], [3.102, 50.621], [3.100, 50.621], [3.100, 50.620],
                ]]},
            },
            {
                "type": "Feature", "properties": {"id": 2},
                "geometry": {"type": "Polygon", "coordinates": [[
                    [650000, 6860000], [650050, 6860000], [650050, 6860040], [650000, 6860040], [650000, 6860000],
                ]]},
            },
        ],
    }
    s_mix = _make_source(data_dir, "mixed6b.geojson", json.dumps(gj_mixed).encode("utf-8"), "S_MIX_6B")
    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_mix, crs_override=ctx_2154)
        with closing(sqlite3.connect(f"{m.db_path.as_uri()}?mode=ro", uri=True)) as c:
            areas = [r[0] for r in c.execute("SELECT geom_area_m2 FROM mixed6b ORDER BY id").fetchall()]
            assert areas[0] is None and areas[1] == 2000.0


def test_r008_crs_rule6c_wkt_row_without_srid_in_mixed_srid_layer_gets_null(tmp_path: Path) -> None:
    from contextlib import closing
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    poly_ll = "POLYGON ((3.100 50.620, 3.102 50.620, 3.102 50.621, 3.100 50.621, 3.100 50.620))"
    poly_pl = "POLYGON ((650000 6860000, 650050 6860000, 650050 6860040, 650000 6860040, 650000 6860000))"
    csv_raw = f'id,geom\n1,"SRID=4326;{poly_ll}"\n2,"{poly_pl}"\n'.encode("utf-8")
    s_wkt = _make_source(data_dir, "mixed_srid.csv", csv_raw, "S_WKT_6C")
    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_wkt, crs_override=ctx_2154)
        with closing(sqlite3.connect(f"{m.db_path.as_uri()}?mode=ro", uri=True)) as c:
            areas = [r[0] for r in c.execute("SELECT geom_area_m2 FROM mixed_srid ORDER BY id").fetchall()]
            assert areas[0] is not None and 10000.0 < areas[0] < 25000.0 and areas[1] is None


def test_r008_fix5_geojson_link_crs_without_name_follows_rule3_or_rule4_never_context_or_crs84(tmp_path: Path) -> None:
    from genai_skopje.sql.geometry import extract_context_crs

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gj_link = {
        "type": "FeatureCollection",
        "crs": {"type": "link", "properties": {"href": "https://example.org/custom.prj", "type": "ogcwkt"}},
        "features": [{
            "type": "Feature", "properties": {"id": 1},
            "geometry": {"type": "Polygon", "coordinates": [[
                [3.100, 50.620], [3.102, 50.620], [3.102, 50.621], [3.100, 50.621], [3.100, 50.620],
            ]]},
        }],
    }
    s_link = _make_source(data_dir, "link_crs.geojson", json.dumps(gj_link).encode("utf-8"), "S_GJ_LINK")
    ctx_2154 = extract_context_crs("Planar geometry uses EPSG:2154 metres.")
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_link, crs_override=ctx_2154)
        cnames = {c.name for c in m.tables[0].columns}
        assert "geom_area_m2" not in cnames and "geom_length_m" not in cnames
        assert "CRS from context" not in m.tables[0].title


def test_r008_fix5_dot_thousands_1_250_with_int_stays_text_and_notes_ambiguity_in_schema(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s_dot = _make_source(
        data_dir, "dot_amb.csv",
        b"ambig,real_col,eu_thous\n1.250,1.250,1.250\n3,1.5,1.234.567\n",
        "S_DOT_AMB",
    )
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_dot)
        cmap = {c.name: c for c in m.tables[0].columns}
        assert cmap["ambig"].sql_type == "TEXT" and cmap["ambig"].unit == "dot_digits"
        assert cmap["real_col"].sql_type == "REAL"
        assert cmap["eu_thous"].sql_type == "INTEGER"
        with SqlSession([("S1", m)]) as sess:
            rs = render_schema(sess, "ambig", packing, max_tokens=2000, sample_rows=1)
            assert "REPLACE(ambig, '.', '')" in rs.text and "CAST(ambig AS REAL)" in rs.text


def test_r008b_fix4_geojson_link_ogc_url_resolves_epsg(tmp_path: Path) -> None:
    """Point 4: GeoJSON crs type 'link' with OGC URL http://www.opengis.net/def/crs/EPSG/0/<code> resolves EPSG."""
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.store import _geojson_crs_hint

    assert _geojson_crs_hint({"crs": {"type": "link", "properties": {"href": "http://www.opengis.net/def/crs/EPSG/0/4326"}}}) == ("EPSG:4326", True)
    assert _geojson_crs_hint({"crs": {"type": "link", "properties": {"href": "http://www.opengis.net/def/crs/EPSG/0/2154"}}}) == ("EPSG:2154", True)
    assert _geojson_crs_hint({"crs": {"type": "link", "properties": {"href": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"}}}) == ("RFC7946:CRS84", True)

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gj_4326 = {
        "type": "FeatureCollection",
        "crs": {"type": "link", "properties": {"href": "http://www.opengis.net/def/crs/EPSG/0/4326"}},
        "features": [{
            "type": "Feature", "properties": {"id": 1},
            "geometry": {"type": "Polygon", "coordinates": [[
                [3.100, 50.620], [3.102, 50.620], [3.102, 50.621], [3.100, 50.621], [3.100, 50.620],
            ]]},
        }],
    }
    s_ogc = _make_source(data_dir, "ogc_link.geojson", json.dumps(gj_4326).encode("utf-8"), "S_OGC_LNK")
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_ogc)
        assert m.db_path is not None
        with closing(sqlite3.connect(m.db_path)) as c:
            area = c.execute(f"SELECT geom_area_m2 FROM {m.tables[0].name}").fetchone()[0]
            assert area is not None and 10000.0 < area < 25000.0


def test_r008b_fix4_geojson_link_spatialreference_url_resolves_epsg(tmp_path: Path) -> None:
    """Point 4: GeoJSON crs type 'link' with spatialreference.org/ref/epsg/<code>/ resolves EPSG."""
    import sqlite3
    from contextlib import closing
    from genai_skopje.sql.store import _geojson_crs_hint

    assert _geojson_crs_hint({"crs": {"type": "link", "properties": {"href": "https://spatialreference.org/ref/epsg/4326/"}}}) == ("EPSG:4326", True)
    assert _geojson_crs_hint({"crs": {"type": "link", "properties": {"href": "http://spatialreference.org/ref/epsg/3857/ogcwkt/"}}}) == ("EPSG:3857", True)
    assert _geojson_crs_hint({"crs": {"type": "link", "properties": {"href": "spatialreference.org/ref/epsg/2154/"}}}) == ("EPSG:2154", True)

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gj_3857 = {
        "type": "FeatureCollection",
        "crs": {"type": "link", "properties": {"href": "https://spatialreference.org/ref/epsg/3857/"}},
        "features": [{
            "type": "Feature", "properties": {"id": 1},
            "geometry": {"type": "Polygon", "coordinates": [[
                [0.0, 0.0], [1000.0, 0.0], [1000.0, 1000.0], [0.0, 1000.0], [0.0, 0.0],
            ]]},
        }],
    }
    s_sr = _make_source(data_dir, "sr_link.geojson", json.dumps(gj_3857).encode("utf-8"), "S_SR_LNK")
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_sr)
        assert m.db_path is not None
        with closing(sqlite3.connect(m.db_path)) as c:
            area = c.execute(f"SELECT geom_area_m2 FROM {m.tables[0].name}").fetchone()[0]
            assert area is not None and 990000.0 < area < 1010000.0
