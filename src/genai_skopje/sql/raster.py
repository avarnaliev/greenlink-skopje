"""GeoTIFF rasters, LAS point clouds and JPEG metadata as SQL tables (round 012, 23.11.2026): raster_info,
raster_bands, raster_blocks and raster_pixels, written in one pass over the strips or tiles; las_header, las_returns,
las_classes, las_grid and las_points, the points written in the pass that counts them; image_metadata, one row per
JPEG. Each table cites itself by its canonical name, the one its reader resolves, whatever its unique SQL name."""

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input
from genai_skopje.readers import jpeg, las
from genai_skopje.readers.geotiff import (TABLE_COLUMNS, band_rows, block_rows, info_row, open_raster, pixel_rows,
                                          raster_tables, summarize)
from genai_skopje.readers.las import LasPoint, las_tables, open_las, summarize_las, table_rows, unit_name
from genai_skopje.readers.tiff import LINEAR_UNITS, byte_source
from genai_skopje.sql.store import ColumnMeta, TableMeta, _quote, _unique_name, _write_meta

_BATCH_ROWS = 2000
_SAVEPOINT = "raster_file"
_TITLES = {
    "raster_info": "pixel_area_m2 is NULL for a Mercator or a CRS not projected with a known linear unit; size, "
                   "CRS, pixel size and extent of {file}; NoData is excluded everywhere.",
    "raster_bands": "Count, min, max, mean and sum per band of {file}, NoData excluded; areas use "
                    "raster_info.pixel_area_m2, NULL unless the CRS is projected with a known linear unit.",
    "raster_blocks": "Statistics per block of {size} x {size} pixels of {file} with its CRS bounds, NoData "
                     "excluded; pixel_area_m2 in raster_info is NULL unless the CRS is projected.",
    "raster_pixels": "One row per pixel of {file}, NoData excluded: centre x, y, bounds and value; area = COUNT(*) "
                     "x raster_info.pixel_area_m2, NULL unless the CRS is projected with a known unit.",
}
# Columns in CRS units, and the column in square metres.
_CRS_COLUMNS = frozenset({"res_x", "res_y", "min_x", "min_y", "max_x", "max_y", "x", "y", "x_min", "y_min",
                          "x_max", "y_max"})
_AREA_COLUMN = "pixel_area_m2"


@contextmanager
def _all_or_nothing(conn: sqlite3.Connection, used: set[str]) -> Iterator[None]:
    """Keeps the tables, rows and names of one file only when all of it is written: an error in the middle of its
    pass rolls them back to a savepoint and gives back the names it took, so a damaged ZIP member leaves nothing.
    ROLLBACK TO and RELEASE are tried each on its own; when one fails too, as when SQLite rolled the whole
    transaction back by itself, the error of the file is still the one raised, with each failure noted on it
    (decision of 23.11.2026)."""
    before = set(used)
    conn.execute(f"SAVEPOINT {_SAVEPOINT}")
    try:
        yield
    except BaseException as error:
        for statement in (f"ROLLBACK TO {_SAVEPOINT}", f"RELEASE {_SAVEPOINT}"):
            try:
                conn.execute(statement)
            except sqlite3.Error as failure:
                error.add_note(f"{statement} failed too: {failure}")
        used.intersection_update(before)
        raise
    conn.execute(f"RELEASE {_SAVEPOINT}")


def materialize_geotiff(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str], *,
                        member_path: str = "") -> list[TableMeta]:
    """Creates the tables of the first image of a GeoTIFF in `conn` and registers them in _sql_meta: raster_blocks
    and raster_pixels only within their limits. The pixels are written as the strips or tiles are decoded; all or
    nothing of the file is kept."""
    with _all_or_nothing(conn, used):
        return _geotiff_tables(conn, inp, settings, used, member_path)


def _geotiff_tables(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str],
                    member_path: str) -> list[TableMeta]:
    with byte_source(inp, settings, settings.max_raster_memory_bytes) as src:
        image = open_raster(src, settings, inp.name)
        tables = raster_tables(image, settings)
        names = {table: _unique_name(table, used) for table in tables}
        for table, name in names.items():
            columns = ", ".join(f"{_quote(column)} {kind}" for column, kind in TABLE_COLUMNS[table])
            conn.execute(f"CREATE TABLE {_quote(name)} (_row INTEGER, {columns})")
        written = {table: 0 for table in tables}
        batch: list[tuple] = []

        def flush() -> None:
            _insert(conn, names["raster_pixels"], batch)
            written["raster_pixels"] += len(batch)
            batch.clear()

        def sink(band: int, row0: int, col0: int, rows: int, cols: int, values: Sequence[int | float]) -> None:
            for number, row in pixel_rows(image, band, row0, col0, rows, cols, values):
                batch.append((number, *row))
                if len(batch) >= _BATCH_ROWS:
                    flush()

        summary = summarize(src, image, settings, sink if "raster_pixels" in names else None)
        if "raster_pixels" in names:
            flush()
            index = _unique_name(f"{names['raster_pixels']}_band_y_x", used)
            conn.execute(f"CREATE INDEX {_quote(index)} ON {_quote(names['raster_pixels'])} (band, y, x)")
    rows = {"raster_info": [(1, info_row(image, settings))], "raster_bands": band_rows(summary),
            "raster_blocks": block_rows(summary)}
    for table, table_rows in rows.items():
        if table in names:
            _insert(conn, names[table], [(number, *row) for number, row in table_rows])
            written[table] = len(table_rows)
    unit = LINEAR_UNITS[image.crs.unit_code][0] if image.crs.unit_code in LINEAR_UNITS else ""
    metas = []
    for table, name in names.items():
        columns = (ColumnMeta("_row", "INTEGER", "_row"),) + tuple(
            ColumnMeta(column, kind, column, "m2" if column == _AREA_COLUMN else unit if column in _CRS_COLUMNS
                       else "")
            for column, kind in TABLE_COLUMNS[table])
        meta = TableMeta(
            name=name, original_name=table, locator_kind="member_table_row" if member_path else "table_row",
            row_count=written[table], columns=columns, member_path=member_path, sheet_name=table,
            title=_TITLES[table].format(file=inp.name, size=settings.raster_block_pixels))
        _write_meta(conn, meta)
        metas.append(meta)
    return metas


def _insert(conn: sqlite3.Connection, name: str, rows: list[tuple]) -> None:
    if rows:
        conn.executemany(f"INSERT INTO {_quote(name)} VALUES ({', '.join('?' * len(rows[0]))})", rows)


_LAS_TITLES = {
    "las_header": "Version, point format, counts, CRS and header extent of {file}; points_read is what the file "
                  "holds, NULL for LAZ; warning when the header count differs.",
    "las_returns": "Points per return number of {file}: count_header from the header, count_read from the points "
                   "read (NULL for LAZ).",
    "las_classes": "Count, z range, mean z, mean intensity and x/y bounds per classification of {file}, from the "
                   "points read.",
    "las_grid": "Count and z per classification in {cells} x {cells} cells over the bounds of the points of {file}; "
                "cell_row 1 has the smallest y, cell_col 1 the smallest x.",
    "las_points": "One row per point of {file}: x, y, z in CRS units, intensity, return_number of "
                  "number_of_returns, classification; _row is the point's place in the file.",
}
# Columns in the linear unit of the CRS; z has no unit, since the vertical unit is not read.
_LAS_CRS_COLUMNS = frozenset({"scale_x", "scale_y", "offset_x", "offset_y", "min_x", "min_y", "max_x", "max_y",
                              "x_min", "y_min", "x_max", "y_max", "x", "y"})


def materialize_las(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str], *,
                    member_path: str = "") -> list[TableMeta]:
    """Creates the tables of a LAS cloud in `conn` and registers them in _sql_meta: las_points only within
    max_las_point_rows, of LAZ only las_header and las_returns. The points are written in the pass that counts
    them; all or nothing of the file is kept."""
    with _all_or_nothing(conn, used):
        return _las_tables(conn, inp, settings, used, member_path)


def _las_tables(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str],
                member_path: str) -> list[TableMeta]:
    with byte_source(inp, settings, settings.max_raster_memory_bytes) as src:
        cloud = open_las(src, settings, inp.name)
        tables = las_tables(cloud, settings)
        names = {table: _unique_name(table, used) for table in tables}
        for table, name in names.items():
            columns = ", ".join(f"{_quote(column)} {kind}" for column, kind in las.TABLE_COLUMNS[table])
            conn.execute(f"CREATE TABLE {_quote(name)} (_row INTEGER, {columns})")
        written = {table: 0 for table in tables}

        def sink(first: int, batch: list[LasPoint]) -> None:
            _insert(conn, names["las_points"], [(first + offset + 1, *point) for offset, point in enumerate(batch)])
            written["las_points"] += len(batch)

        summary = (summarize_las(src, cloud.header, settings, inp.name, sink if "las_points" in names else None)
                   if cloud.count is not None else None)
        if "las_points" in names:
            for columns in (("classification",), ("x", "y")):
                index = _unique_name(f"{names['las_points']}_{'_'.join(columns)}", used)
                conn.execute(f"CREATE INDEX {_quote(index)} ON {_quote(names['las_points'])} ({', '.join(columns)})")
    for table, rows in table_rows(cloud, summary, settings).items():
        _insert(conn, names[table], [(number, *row) for number, row in rows])
        written[table] = len(rows)
    unit = unit_name(cloud.crs) or ""
    metas = []
    for table, name in names.items():
        columns = (ColumnMeta("_row", "INTEGER", "_row"),) + tuple(
            ColumnMeta(column, kind, column, unit if column in _LAS_CRS_COLUMNS else "")
            for column, kind in las.TABLE_COLUMNS[table])
        meta = TableMeta(
            name=name, original_name=table, locator_kind="member_table_row" if member_path else "table_row",
            row_count=written[table], columns=columns, member_path=member_path, sheet_name=table,
            title=_LAS_TITLES[table].format(file=inp.name, cells=settings.las_grid_cells))
        _write_meta(conn, meta)
        metas.append(meta)
    return metas


_JPEG_TITLE = ("JPEG image metadata of {file} from SOF and EXIF; one row per file; GPS in decimal degrees, NULL when "
               "unknown.")
_JPEG_UNITS = {"gps_lat": "degree", "gps_lon": "degree", "gps_alt_m": "metre"}


def materialize_jpeg(conn: sqlite3.Connection, inp: Input, settings: ReaderSettings, used: set[str], *,
                     member_path: str = "") -> list[TableMeta]:
    """Creates image_metadata, the one row of the frame header and the EXIF of a JPEG, in `conn` and registers it in
    _sql_meta. The image is read first, so a damaged JPEG takes no table name."""
    row = jpeg.image_row(jpeg.open_jpeg(inp, settings), inp.name)
    name = _unique_name(jpeg.TABLE, used)
    columns = ", ".join(f"{_quote(column)} {kind}" for column, kind in jpeg.TABLE_COLUMNS)
    conn.execute(f"CREATE TABLE {_quote(name)} (_row INTEGER, {columns})")
    _insert(conn, name, [(1, *row)])
    meta = TableMeta(
        name=name, original_name=jpeg.TABLE, locator_kind="member_table_row" if member_path else "table_row",
        row_count=1, columns=(ColumnMeta("_row", "INTEGER", "_row"),) + tuple(
            ColumnMeta(column, kind, column, _JPEG_UNITS.get(column, "")) for column, kind in jpeg.TABLE_COLUMNS),
        member_path=member_path, sheet_name=jpeg.TABLE, title=_JPEG_TITLE.format(file=inp.name))
    _write_meta(conn, meta)
    return [meta]
