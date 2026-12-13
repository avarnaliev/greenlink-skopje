"""LAS point clouds as SQL tables: las_header, las_returns, las_classes, las_grid and las_points (round 012,
23.11.2026). Every cloud is built here with struct."""

import hashlib
import io
import sqlite3
import zipfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import Member, TableHeader, TableRow, evidence_problem, parse_locator
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.las import LAS, TABLE_COLUMNS
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql import raster as raster_module
from genai_skopje.sql.raster import materialize_las
from genai_skopje.sql.store import _META_DDL, ColumnMeta, SqlStore, TableMeta
from genai_skopje.tools.config import load_tool_settings
from readers.lasfixtures import Point, las, projected_vlrs

NAME = "cloud.las"
DEFAULTS = load_reader_settings()
GRID2 = replace(DEFAULTS, las_grid_cells=2)
EXACT = dict(scale=(0.5, 0.5, 0.25), offset=(1000.0, 2000.0, 10.0))
CLOUD = [Point(0, 0, 4, 100, 1, 2, 2), Point(20, 8, 8, 200, 2, 2, 2), Point(10, 2, 0, 300, 1, 1, 2),
         Point(4, 20, 40, 50, 1, 3, 6), Point(16, 16, 20, 70, 3, 3, 6)]
DATA = las(CLOUD, vlrs=projected_vlrs(6316), **EXACT)
LAZ = las(CLOUD, version=(1, 4), point_format=6, format_byte=128 | 6, vlrs=projected_vlrs(6316), **EXACT)
CANONICAL = ["las_header", "las_returns", "las_classes", "las_grid", "las_points"]


def materialized(data: bytes, limits=DEFAULTS, used: set[str] | None = None,
                 member_path: str = "") -> tuple[sqlite3.Connection, list[TableMeta]]:
    conn = sqlite3.connect(":memory:")
    conn.execute(_META_DDL)
    used = {"_sql_meta", "_sql_source"} if used is None else used
    return conn, materialize_las(conn, Input.from_bytes(data, NAME), limits, used, member_path=member_path)


def test_tables_and_columns_follow_the_schema() -> None:
    conn, metas = materialized(DATA, GRID2)

    assert [meta.name for meta in metas] == CANONICAL
    assert [meta.sheet_name for meta in metas] == CANONICAL
    assert [meta.row_count for meta in metas] == [1, 3, 2, 4, 5]
    for meta in metas:
        names = ["_row", *(name for name, _ in TABLE_COLUMNS[meta.sheet_name])]
        types = ["INTEGER", *(sql_type for _, sql_type in TABLE_COLUMNS[meta.sheet_name])]
        assert meta.locator_kind == "table_row" and meta.member_path == "" and meta.title
        assert [column.name for column in meta.columns] == names
        assert [column.sql_type for column in meta.columns] == types
        assert [(row[1], row[2]) for row in conn.execute(f'PRAGMA table_info("{meta.name}")')] == list(
            zip(names, types))
    assert [row[0] for row in conn.execute("SELECT table_name FROM _sql_meta ORDER BY rowid")] == CANONICAL


def test_rows_are_the_rows_the_reader_resolves() -> None:
    conn, metas = materialized(DATA, GRID2)
    inp = Input.from_bytes(DATA, NAME)

    for meta in metas:
        for row in conn.execute(f'SELECT _row FROM "{meta.name}"'):
            assert LAS.resolve(inp, TableRow(meta.sheet_name, row[0]), GRID2) is not None


def test_point_rows_hold_the_scaled_points() -> None:
    conn, _ = materialized(DATA)

    assert conn.execute("SELECT * FROM las_points WHERE _row = 4").fetchone() == (
        4, 1002.0, 2010.0, 20.0, 50, 1, 3, 6)


def test_a_count_by_class_in_sql_is_the_count_of_las_classes() -> None:
    conn, _ = materialized(DATA)

    by_points = conn.execute("SELECT classification, COUNT(*) FROM las_points GROUP BY classification").fetchall()

    assert by_points == [(2, 3), (6, 2)] == conn.execute("SELECT classification, count FROM las_classes").fetchall()


def test_the_header_row_in_sql() -> None:
    conn, _ = materialized(DATA)

    assert conn.execute("SELECT version, points_header, points_read, epsg, crs_kind, unit, compressed, "
                        "points_readable, warning FROM las_header").fetchone() == (
        "1.2", 5, 5, 6316, "projected", "metre", 0, 1, None)


def test_points_are_indexed_by_class_and_by_coordinates() -> None:
    conn, _ = materialized(DATA)

    indexes = conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'las_points' "
                           "ORDER BY name").fetchall()
    assert sorted([row[2] for row in conn.execute(f'PRAGMA index_info("{name}")')] for (name,) in indexes) == [
        ["classification"], ["x", "y"]]


def test_names_are_unique_but_the_cited_table_stays_canonical() -> None:
    _, metas = materialized(DATA, used={"_sql_meta", "_sql_source", "las_points"})

    assert [(meta.name, meta.sheet_name) for meta in metas][-1] == ("las_points_2", "las_points")


def test_a_cloud_in_an_archive_cites_its_member() -> None:
    _, metas = materialized(DATA, member_path="lidar/cloud.las")

    assert {(meta.locator_kind, meta.member_path) for meta in metas} == {("member_table_row", "lidar/cloud.las")}


def test_the_point_table_over_its_limit_is_left_out() -> None:
    conn, metas = materialized(DATA, replace(DEFAULTS, max_las_point_rows=4))

    assert [meta.name for meta in metas] == CANONICAL[:4]
    assert "las_points is left out" in conn.execute("SELECT note FROM las_header").fetchone()[0]


def test_many_points_are_written_in_batches() -> None:
    cloud = [Point(x, x % 97, x % 13, x % 7, 1, 1, x % 3) for x in range(5000)]

    conn, metas = materialized(las(cloud), replace(DEFAULTS, las_batch_points=999))

    assert metas[-1].row_count == 5000
    assert conn.execute("SELECT COUNT(*), MIN(_row), MAX(_row), SUM(intensity) FROM las_points").fetchone() == (
        5000, 1, 5000, sum(x % 7 for x in range(5000)))


def test_laz_has_only_its_header_and_returns() -> None:
    conn, metas = materialized(LAZ)

    assert [(meta.name, meta.row_count) for meta in metas] == [("las_header", 1), ("las_returns", 3)]
    assert conn.execute("SELECT points_read, compressed, points_readable FROM las_header").fetchone() == (None, 1, 0)
    assert conn.execute("SELECT return_number, count_header, count_read FROM las_returns").fetchall() == [
        (1, 3, None), (2, 1, None), (3, 1, None)]


def test_titles_and_units() -> None:
    _, metas = materialized(DATA)

    assert all(len(meta.title) <= 180 and NAME in meta.title for meta in metas)
    assert ColumnMeta("x", "REAL", "x", "metre") in metas[4].columns
    assert ColumnMeta("z", "REAL", "z", "") in metas[4].columns
    assert ColumnMeta("x_min", "REAL", "x_min", "metre") in metas[3].columns


# Through the store, a session and the evidence check, as the SQL agent uses them.
def source(data_dir: Path, name: str, raw: bytes, source_id: str = "SRC_l") -> Source:
    path = data_dir / "sources" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return Source(source_id, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def test_the_store_materializes_a_las_source(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cloud = source(data_dir, NAME, DATA)

    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        found = store.materialize(cloud)

    assert found.reader == "las" and found.db_path is not None
    assert [(table.name, table.sheet_name, table.row_count) for table in found.tables] == [
        ("las_header", "las_header", 1), ("las_returns", "las_returns", 3), ("las_classes", "las_classes", 2),
        ("las_grid", "las_grid", 5), ("las_points", "las_points", 5)]


def test_the_store_materializes_only_the_header_and_returns_of_laz(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cloud = source(data_dir, "cloud.laz", LAZ)

    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        found = store.materialize(cloud)

    assert found.reader == "las"
    assert [table.sheet_name for table in found.tables] == ["las_header", "las_returns"]


def evidence(tmp_path: Path, cloud: Source, data_dir: Path, *queries: str) -> list[str]:
    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        with SqlSession([("L", store.materialize(cloud))], max_rows=50, timeout_ms=2000) as session:
            for query in queries:
                assert session.execute(query).ok
            lines = session.evidence_lines({cloud.source_id: cloud}, max_citations=6, max_claim_chars=200)
    assert lines
    for line in lines:
        assert evidence_problem(line, {cloud.source_id: cloud}, data_dir, DEFAULTS) is None, line
    return lines


def locators(lines: list[str], name: str) -> list:
    return [parse_locator(line.split(" | ")[1].removeprefix(f"{name}, ")) for line in lines]


def test_a_query_cites_rows_and_tables_that_resolve(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cloud = source(data_dir, NAME, DATA)

    rows = evidence(tmp_path, cloud, data_dir, "SELECT _row, z FROM las_points WHERE classification = 6")
    totals = evidence(tmp_path, cloud, data_dir, "SELECT SUM(count) FROM las_classes WHERE classification = 2")
    laz = evidence(tmp_path, source(data_dir, "cloud.laz", LAZ, "SRC_z"), data_dir,
                   "SELECT _row, points_header FROM las_header")

    assert set(locators(rows, NAME)) == {TableRow("las_points", 4), TableRow("las_points", 5)}
    assert set(locators(totals, NAME)) <= {TableHeader("las_classes"), TableRow("las_classes", 1)}
    assert locators(laz, "cloud.laz") == [TableRow("las_header", 1)]


def test_a_las_in_a_zip_cites_its_member(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("lidar/cloud.las", DATA)
    data_dir = tmp_path / "data"
    cloud = source(data_dir, "lidar.zip", buffer.getvalue())

    lines = evidence(tmp_path, cloud, data_dir, "SELECT _row, z FROM las_points WHERE z = 20")

    assert locators(lines, "lidar.zip") == [Member("lidar/cloud.las", TableRow("las_points", 4))]


# Review 1 of round 012: a cloud whose pass fails after its first points were written leaves no table, no row and
# no name behind.
def failing_pass(monkeypatch: pytest.MonkeyPatch, broken: str) -> None:
    """The pass over the points of the file named `broken` fails after its first batch was written."""
    passed = raster_module.summarize_las

    def summarize(src, header, settings, name, point_sink=None):
        def sink(first: int, batch: list) -> None:
            point_sink(first, batch)
            if broken in name:
                raise ReadError("damaged", f"{name} is damaged: its points cannot be read.")

        return passed(src, header, settings, name, sink if point_sink is not None else None)

    monkeypatch.setattr(raster_module, "summarize_las", summarize)


def test_a_cloud_damaged_mid_pass_leaves_nothing_and_gives_its_names_back(monkeypatch: pytest.MonkeyPatch) -> None:
    failing_pass(monkeypatch, NAME)
    conn = sqlite3.connect(":memory:")
    conn.execute(_META_DDL)
    conn.execute("CREATE TABLE earlier (value INTEGER)")
    conn.execute("INSERT INTO earlier VALUES (1)")
    used = {"_sql_meta", "_sql_source", "earlier"}

    with pytest.raises(ReadError) as caught:
        materialize_las(conn, Input.from_bytes(DATA, NAME), DEFAULTS, used)

    assert caught.value.kind == "damaged"
    assert used == {"_sql_meta", "_sql_source", "earlier"}
    assert sorted(row[0] for row in conn.execute("SELECT name FROM sqlite_master")) == [
        "_sql_meta", "earlier", "sqlite_autoindex__sql_meta_1"]
    assert conn.execute("SELECT value FROM earlier").fetchall() == [(1,)]


def test_a_cloud_damaged_mid_pass_in_a_zip_leaves_the_next_member_its_names(monkeypatch: pytest.MonkeyPatch,
                                                                           tmp_path: Path) -> None:
    failing_pass(monkeypatch, "broken.las")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("lidar/broken.las", DATA)
        archive.writestr("lidar/cloud.las", DATA)
    data_dir = tmp_path / "data"
    cloud = source(data_dir, "lidar.zip", buffer.getvalue())

    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        found = store.materialize(cloud)
    with closing(sqlite3.connect(found.db_path)) as conn:
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        metas = [row[0] for row in conn.execute("SELECT table_name FROM _sql_meta")]

    assert [(table.name, table.member_path) for table in found.tables] == [
        (name, "lidar/cloud.las") for name in CANONICAL]
    assert sorted(tables) == sorted(["_sql_meta", "_sql_source", *CANONICAL])
    assert sorted(metas) == sorted(CANONICAL)
