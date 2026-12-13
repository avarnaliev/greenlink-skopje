"""GeoTIFF rasters as SQL tables: raster_info, raster_bands, raster_blocks and raster_pixels (round 012,
23.11.2026). Every raster is built here with struct."""

import hashlib
import io
import sqlite3
import zipfile
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import Member, TableHeader, evidence_problem, parse_locator
from genai_skopje.locators import TableRow
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.geotiff import GEOTIFF, TABLE_COLUMNS
from genai_skopje.sql.raster import _all_or_nothing, materialize_geotiff
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.schema import _fmt_cell
from genai_skopje.sql.store import _META_DDL, ColumnMeta, SqlStore, TableMeta
from genai_skopje.tools.config import load_tool_settings
from readers.tifffixtures import LONG, Entry, geokeys, geotiff, nodata, projected, scale_tiepoint

NAME = "dem.tif"
DEFAULTS = load_reader_settings()
SMALL_BLOCKS = replace(DEFAULTS, raster_block_pixels=2)
GEO = projected(6316) + scale_tiepoint(10.0, 10.0, 500000.0, 4640000.0)
SIXTEEN = [[[row * 4 + col + 1 for col in range(4)] for row in range(4)]]
CANONICAL = ["raster_info", "raster_bands", "raster_blocks", "raster_pixels"]


def materialized(data: bytes, limits=DEFAULTS, used: set[str] | None = None,
                 member_path: str = "") -> tuple[sqlite3.Connection, list[TableMeta]]:
    conn = sqlite3.connect(":memory:")
    conn.execute(_META_DDL)
    used = {"_sql_meta", "_sql_source"} if used is None else used
    return conn, materialize_geotiff(conn, Input.from_bytes(data, NAME), limits, used, member_path=member_path)


def test_tables_and_columns_follow_the_schema() -> None:
    conn, metas = materialized(geotiff([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]], extra=GEO),
                               SMALL_BLOCKS)

    assert [meta.name for meta in metas] == CANONICAL
    assert [meta.sheet_name for meta in metas] == CANONICAL
    assert [meta.row_count for meta in metas] == [1, 2, 4, 12]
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
    data = geotiff([[[1, 0, 3], [4, 5, 6]]], extra=GEO + (nodata("0"),))
    conn, metas = materialized(data, SMALL_BLOCKS)
    inp = Input.from_bytes(data, NAME)

    for meta in metas:
        for row in conn.execute(f'SELECT _row FROM "{meta.name}"'):
            assert GEOTIFF.resolve(inp, TableRow(meta.sheet_name, row[0]), SMALL_BLOCKS) is not None
    assert [row[0] for row in conn.execute('SELECT _row FROM raster_pixels ORDER BY _row')] == [1, 3, 4, 5, 6]


def test_pixel_rows_hold_centres_bounds_and_values() -> None:
    conn, _ = materialized(geotiff(SIXTEEN, extra=GEO))

    assert conn.execute("SELECT * FROM raster_pixels WHERE _row = 6").fetchone() == (
        6, 1, 2, 2, 500015.0, 4639985.0, 500010.0, 4639980.0, 500020.0, 4639990.0, 6.0)


def test_mean_over_a_rectangle_in_crs_coordinates() -> None:
    conn, _ = materialized(geotiff(SIXTEEN, extra=GEO))

    mean = conn.execute("SELECT AVG(value) FROM raster_pixels WHERE band = 1 AND x BETWEEN 500010 AND 500030 "
                        "AND y BETWEEN 4639970 AND 4639990").fetchone()[0]

    assert mean == 8.5


def test_area_above_a_threshold_is_the_count_times_the_pixel_area() -> None:
    conn, _ = materialized(geotiff(SIXTEEN, extra=GEO))

    area = conn.execute("SELECT COUNT(*) * (SELECT pixel_area_m2 FROM raster_info) FROM raster_pixels "
                        "WHERE value > 10").fetchone()[0]

    assert area == 600.0


def test_a_geographic_raster_has_no_area() -> None:
    keys = geokeys((1024, 0, 1, 2), (2048, 0, 1, 4326))
    conn, _ = materialized(geotiff(SIXTEEN, extra=keys + scale_tiepoint(0.001, 0.001, 21.4, 42.0)))

    assert conn.execute("SELECT COUNT(*) * (SELECT pixel_area_m2 FROM raster_info) FROM raster_pixels "
                        "WHERE value > 10").fetchone()[0] is None
    assert conn.execute("SELECT crs_kind, epsg, unit FROM raster_info").fetchone() == ("geographic", 4326, None)


def test_names_are_unique_but_the_cited_table_stays_canonical() -> None:
    _, metas = materialized(geotiff(SIXTEEN), used={"_sql_meta", "_sql_source", "raster_info"})

    assert [(meta.name, meta.sheet_name) for meta in metas][0] == ("raster_info_2", "raster_info")


def test_a_raster_in_an_archive_cites_its_member() -> None:
    _, metas = materialized(geotiff(SIXTEEN), member_path="maps/dem.tif")

    assert {(meta.locator_kind, meta.member_path) for meta in metas} == {("member_table_row", "maps/dem.tif")}


def test_tables_over_their_limits_are_left_out() -> None:
    limits = replace(DEFAULTS, max_raster_pixel_rows=15, max_raster_block_rows=3, raster_block_pixels=2)

    conn, metas = materialized(geotiff(SIXTEEN), limits)

    assert [meta.name for meta in metas] == ["raster_info", "raster_bands"]
    assert conn.execute("SELECT pixels_in_table FROM raster_info").fetchone() == (0,)


def test_pixels_are_indexed_by_band_and_coordinates() -> None:
    conn, _ = materialized(geotiff(SIXTEEN, extra=GEO))

    (index,) = conn.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'raster_pixels'")
    assert [row[2] for row in conn.execute(f'PRAGMA index_info("{index[0]}")')] == ["band", "y", "x"]


def test_many_pixels_are_written_in_batches() -> None:
    values = [[[(row * 60 + col) % 100 for col in range(60)] for row in range(50)]]

    conn, metas = materialized(geotiff(values, tile=(16, 16), compression=8))

    assert metas[-1].row_count == 3000
    assert conn.execute("SELECT COUNT(*), SUM(value) FROM raster_pixels").fetchone() == (3000, 148500.0)


def test_titles_and_units() -> None:
    _, metas = materialized(geotiff(SIXTEEN, extra=GEO))
    info = metas[0]

    assert all("NoData" in meta.title and "pixel_area_m2" in meta.title for meta in metas)
    assert all(len(meta.title) <= 180 for meta in metas)
    assert ColumnMeta("pixel_area_m2", "REAL", "pixel_area_m2", "m2") in info.columns
    assert ColumnMeta("x", "REAL", "x", "metre") in metas[3].columns


def test_a_raster_of_only_nodata_has_an_empty_pixel_table() -> None:
    # Guard test added with step 27: the last batch of pixels is empty.
    conn, metas = materialized(geotiff([[[0, 0], [0, 0]]], extra=(nodata("0"),)))

    assert metas[-1].sheet_name == "raster_pixels" and metas[-1].row_count == 0
    assert conn.execute("SELECT count, min FROM raster_bands").fetchone() == (0, None)


# Step 28: through the store, a session and the evidence check, as the SQL agent uses them.
def source(data_dir: Path, name: str, raw: bytes, source_id: str = "SRC_r") -> Source:
    path = data_dir / "sources" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return Source(source_id, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def test_the_store_materializes_a_geotiff_source(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    raster = source(data_dir, NAME, geotiff(SIXTEEN, extra=GEO))

    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        found = store.materialize(raster)

    assert found.reader == "geotiff" and found.db_path is not None
    assert [(table.name, table.sheet_name, table.row_count) for table in found.tables] == [
        ("raster_info", "raster_info", 1), ("raster_bands", "raster_bands", 1), ("raster_blocks", "raster_blocks", 1),
        ("raster_pixels", "raster_pixels", 16)]


def evidence(tmp_path: Path, raster: Source, data_dir: Path, *queries: str) -> list[str]:
    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        with SqlSession([("R", store.materialize(raster))], max_rows=50, timeout_ms=2000) as session:
            for query in queries:
                assert session.execute(query).ok
            lines = session.evidence_lines({raster.source_id: raster}, max_citations=6, max_claim_chars=200)
    assert lines
    for line in lines:
        assert evidence_problem(line, {raster.source_id: raster}, data_dir, DEFAULTS) is None, line
    return lines


def locators(lines: list[str], name: str) -> list:
    return [parse_locator(line.split(" | ")[1].removeprefix(f"{name}, ")) for line in lines]


def test_a_query_cites_rows_and_tables_that_resolve(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    raster = source(data_dir, NAME, geotiff(SIXTEEN, extra=GEO))

    rows = evidence(tmp_path, raster, data_dir, "SELECT _row, value FROM raster_pixels WHERE value > 14")
    totals = evidence(tmp_path, raster, data_dir,
                      "SELECT COUNT(*) * (SELECT pixel_area_m2 FROM raster_info) FROM raster_pixels WHERE value > 10")

    assert set(locators(rows, NAME)) == {TableRow("raster_pixels", 15), TableRow("raster_pixels", 16)}
    assert set(locators(totals, NAME)) <= {TableHeader("raster_pixels"), TableHeader("raster_info")}


def test_a_geotiff_in_a_zip_cites_its_member(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("maps/dem.tif", geotiff(SIXTEEN, extra=GEO))
    data_dir = tmp_path / "data"
    raster = source(data_dir, "maps.zip", buffer.getvalue())

    lines = evidence(tmp_path, raster, data_dir, "SELECT _row, value FROM raster_pixels WHERE value = 16")

    assert locators(lines, "maps.zip") == [Member("maps/dem.tif", TableRow("raster_pixels", 16))]


# Review 1 of round 012: a raster damaged in the middle of its pass leaves no table, no row and no name behind.
BROKEN = geotiff(SIXTEEN, extra=GEO, rows_per_strip=2, replace={279: Entry(279, LONG, (8, 7))})


def schema(conn: sqlite3.Connection) -> list[str]:
    return sorted(row[0] for row in conn.execute("SELECT name FROM sqlite_master"))


def test_a_raster_damaged_mid_pass_leaves_nothing_and_gives_its_names_back() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute(_META_DDL)
    conn.execute("CREATE TABLE earlier (value INTEGER)")
    conn.execute("INSERT INTO earlier VALUES (1)")
    used = {"_sql_meta", "_sql_source", "earlier"}

    with pytest.raises(ReadError) as caught:
        materialize_geotiff(conn, Input.from_bytes(BROKEN, NAME), DEFAULTS, used)

    assert caught.value.kind == "damaged"
    assert used == {"_sql_meta", "_sql_source", "earlier"}
    assert schema(conn) == ["_sql_meta", "earlier", "sqlite_autoindex__sql_meta_1"]
    assert conn.execute("SELECT value FROM earlier").fetchall() == [(1,)]


def test_a_raster_damaged_mid_pass_in_a_zip_leaves_the_next_member_its_names(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("maps/broken.tif", BROKEN)
        archive.writestr("maps/dem.tif", geotiff(SIXTEEN, extra=GEO))
    data_dir = tmp_path / "data"
    raster = source(data_dir, "maps.zip", buffer.getvalue())

    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        found = store.materialize(raster)
    with closing(sqlite3.connect(found.db_path)) as conn:
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        metas = [row[0] for row in conn.execute("SELECT table_name FROM _sql_meta")]

    assert [(table.name, table.member_path) for table in found.tables] == [
        (name, "maps/dem.tif") for name in CANONICAL]
    assert sorted(tables) == sorted(["_sql_meta", "_sql_source", *CANONICAL])
    assert sorted(metas) == sorted(CANONICAL)


# Review 2 of round 012 (decision of 23.11.2026): when rolling back to the savepoint fails too, as when SQLite rolled
# the whole transaction back by itself on a full disk, the error of the file stays the one raised, its names are
# given back, and the failure of the rollback is noted on it. Review 3 (decision of 23.11.2026): ROLLBACK TO and
# RELEASE are tried each on its own, and each failure is a note of its own.
FILE_ERROR = "dem.tif is damaged: strip 1 is outside its 100 bytes."


def test_the_error_of_the_file_stays_when_sqlite_already_rolled_the_transaction_back() -> None:
    conn = sqlite3.connect(":memory:")
    used = {"earlier"}

    with pytest.raises(ReadError) as caught:
        with _all_or_nothing(conn, used):
            used.add("raster_info")
            conn.execute("ROLLBACK")
            raise ReadError("damaged", FILE_ERROR)

    assert str(caught.value) == FILE_ERROR and used == {"earlier"}
    assert caught.value.__notes__ == ["ROLLBACK TO raster_file failed too: no such savepoint: raster_file",
                                      "RELEASE raster_file failed too: no such savepoint: raster_file"]


class Failing:
    """A connection whose statements that start with `failing` fail, as a disk that fails during a rollback; it
    records every statement it is given."""

    def __init__(self, conn: sqlite3.Connection, failing: str) -> None:
        self.conn, self.failing, self.statements = conn, failing, []

    def execute(self, sql: str, *parameters):
        self.statements.append(sql)
        if sql.startswith(self.failing):
            raise sqlite3.OperationalError("disk I/O error")
        return self.conn.execute(sql, *parameters)


def failed(conn: Failing, used: set[str]) -> ReadError:
    with pytest.raises(ReadError) as caught:
        with _all_or_nothing(conn, used):
            used.add("raster_info")
            conn.execute("CREATE TABLE raster_info (value INTEGER)")
            raise ReadError("damaged", FILE_ERROR)
    return caught.value


def test_the_error_of_the_file_stays_when_releasing_the_savepoint_fails_after_rolling_back_to_it() -> None:
    conn, used = Failing(sqlite3.connect(":memory:"), "RELEASE"), {"earlier"}

    error = failed(conn, used)

    assert str(error) == FILE_ERROR and used == {"earlier"}
    assert error.__notes__ == ["RELEASE raster_file failed too: disk I/O error"]
    assert conn.conn.execute("SELECT name FROM sqlite_master").fetchall() == []


def test_the_savepoint_is_still_released_when_rolling_back_to_it_fails() -> None:
    conn, used = Failing(sqlite3.connect(":memory:"), "ROLLBACK TO"), {"earlier"}

    error = failed(conn, used)

    assert conn.statements[-2:] == ["ROLLBACK TO raster_file", "RELEASE raster_file"]
    assert not conn.conn.in_transaction
    assert str(error) == FILE_ERROR and used == {"earlier"}
    assert error.__notes__ == ["ROLLBACK TO raster_file failed too: disk I/O error"]


# Review 2 of round 012 (decision of 23.11.2026): the title of raster_info says that pixel_area_m2 is NULL for a
# Mercator too, not only for a CRS that is not projected or has no known unit.
def test_the_title_of_raster_info_says_a_mercator_has_no_pixel_area() -> None:
    conn, metas = materialized(geotiff(SIXTEEN, extra=projected(3857) + scale_tiepoint(10.0, 10.0, 0.0, 0.0)))
    info = metas[0]

    assert conn.execute(f'SELECT pixel_area_m2 FROM "{info.name}"').fetchone() == (None,)
    assert "Mercator" in info.title and "pixel_area_m2 is NULL" in info.title and len(info.title) <= 180


# Review 3 of round 012 (decision of 23.11.2026): the compact schema shows only the start of a title, so the start
# of the title of raster_info already says that pixel_area_m2 is NULL for a Mercator.
def test_the_compact_title_of_raster_info_says_a_mercator_has_no_pixel_area() -> None:
    _, metas = materialized(geotiff(SIXTEEN, extra=GEO))

    shown = _fmt_cell(metas[0].title, load_answering_settings().sql_compact_title_chars)

    assert "pixel_area_m2 is NULL" in shown and "Mercator" in shown
