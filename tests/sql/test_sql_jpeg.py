"""JPEG metadata as one SQL table, image_metadata, with a row per file (round 012, 23.11.2026). Every image is built
here with struct; no image is decoded."""

import hashlib
import io
import sqlite3
import zipfile
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import Member, TableHeader, TableRow, evidence_problem, parse_locator
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.jpeg import JPEG, TABLE_COLUMNS
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.raster import materialize_jpeg
from genai_skopje.sql.store import _META_DDL, ColumnMeta, SqlStore, TableMeta
from genai_skopje.tools.config import load_tool_settings
from readers.jpegfixtures import MAKE, app1_exif, camera, jfif, jpeg, sof
from readers.tifffixtures import SHORT, Entry

NAME = "photo.jpg"
DEFAULTS = load_reader_settings()
PHOTO = jpeg(jfif(), app1_exif(camera()), frame=sof(width=4000, height=3000))
LAT_DEG, LON_DEG = 41 + 59 / 60 + 46.8 / 3600, 21 + 25 / 60 + 51.6 / 3600


def materialized(data: bytes, used: set[str] | None = None,
                 member_path: str = "") -> tuple[sqlite3.Connection, list[TableMeta]]:
    conn = sqlite3.connect(":memory:")
    conn.execute(_META_DDL)
    used = {"_sql_meta", "_sql_source"} if used is None else used
    return conn, materialize_jpeg(conn, Input.from_bytes(data, NAME), DEFAULTS, used, member_path=member_path)


def test_one_table_with_one_row_follows_the_schema() -> None:
    conn, metas = materialized(PHOTO)

    (meta,) = metas
    names = ["_row", *(name for name, _ in TABLE_COLUMNS)]
    types = ["INTEGER", *(sql_type for _, sql_type in TABLE_COLUMNS)]
    assert (meta.name, meta.sheet_name, meta.original_name, meta.row_count) == (
        "image_metadata", "image_metadata", "image_metadata", 1)
    assert (meta.locator_kind, meta.member_path) == ("table_row", "")
    assert [column.name for column in meta.columns] == names == [
        "_row", "file", "width", "height", "components", "bits", "process", "has_exif", "datetime_original",
        "datetime", "make", "model", "orientation", "gps_lat", "gps_lon", "gps_alt_m", "exif_note"]
    assert [column.sql_type for column in meta.columns] == types
    assert [(row[1], row[2]) for row in conn.execute('PRAGMA table_info("image_metadata")')] == list(
        zip(names, types))
    assert conn.execute("SELECT table_name FROM _sql_meta").fetchall() == [("image_metadata",)]


def test_the_row_holds_the_frame_and_the_exif() -> None:
    conn, _ = materialized(PHOTO)

    row = conn.execute("SELECT * FROM image_metadata").fetchone()

    assert row[:13] == (1, NAME, 4000, 3000, 3, 8, "baseline", 1, "2026-05-01 18:30:12", "2026-05-02 09:15:00",
                        "Camera Maker", "Model 7", 6)
    assert row[13:] == (pytest.approx(LAT_DEG), pytest.approx(LON_DEG), 240.5, None)


def test_a_query_of_the_position_in_sql() -> None:
    conn, _ = materialized(PHOTO)

    found = conn.execute("SELECT gps_lat, gps_lon FROM image_metadata WHERE gps_lat BETWEEN 41 AND 42 "
                         "AND gps_lon > 21").fetchall()

    assert found == [(pytest.approx(LAT_DEG), pytest.approx(LON_DEG))]


@pytest.mark.parametrize("data, expected", [
    (jpeg(jfif(), frame=sof(width=320, height=0)), (320, None, 0, None, None, None)),
    (jpeg(app1_exif(b"XX*\x00\x08\x00\x00\x00")),
     (640, 480, 0, None, None, "EXIF unreadable: no TIFF byte order mark."))],
    ids=["no-exif", "damaged-exif"])
def test_an_image_without_readable_exif_has_its_size_and_nulls(data: bytes, expected: tuple) -> None:
    conn, _ = materialized(data)

    assert conn.execute("SELECT width, height, has_exif, make, gps_lat, exif_note FROM image_metadata").fetchone() == (
        expected)


# Review 3 of round 012 (decision of 23.11.2026): a value of another type or count is NULL with a note, and the
# other values of the EXIF stay.
def test_a_bad_exif_value_is_null_and_the_others_stay() -> None:
    conn, _ = materialized(jpeg(app1_exif(camera(replace={MAKE: Entry(MAKE, SHORT, (7,))}))))

    assert conn.execute("SELECT has_exif, make, model, exif_note FROM image_metadata").fetchone() == (
        1, None, "Model 7", "EXIF values unreadable: Make: TIFF tag 271 has type SHORT and 1 values, not ASCII and "
                            "1 or more.")


def test_the_row_is_the_row_the_reader_resolves() -> None:
    conn, _ = materialized(PHOTO)

    (number,) = conn.execute("SELECT _row FROM image_metadata").fetchone()

    assert JPEG.resolve(Input.from_bytes(PHOTO, NAME), TableRow("image_metadata", number), DEFAULTS) is not None


def test_names_are_unique_but_the_cited_table_stays_canonical() -> None:
    conn, metas = materialized(PHOTO, used={"_sql_meta", "_sql_source", "image_metadata"})

    assert [(meta.name, meta.sheet_name) for meta in metas] == [("image_metadata_2", "image_metadata")]
    assert conn.execute("SELECT COUNT(*) FROM image_metadata_2").fetchone() == (1,)


def test_an_image_in_an_archive_cites_its_member() -> None:
    _, metas = materialized(PHOTO, member_path="photos/photo.jpg")

    assert [(meta.locator_kind, meta.member_path) for meta in metas] == [("member_table_row", "photos/photo.jpg")]


def test_title_and_units() -> None:
    _, (meta,) = materialized(PHOTO)

    assert len(meta.title) <= 180 and NAME in meta.title and "decimal degrees" in meta.title
    assert ColumnMeta("gps_lat", "REAL", "gps_lat", "degree") in meta.columns
    assert ColumnMeta("gps_alt_m", "REAL", "gps_alt_m", "metre") in meta.columns
    assert ColumnMeta("width", "INTEGER", "width", "") in meta.columns


def test_a_damaged_jpeg_is_damaged() -> None:
    with pytest.raises(ReadError) as caught:
        materialized(PHOTO[:40])

    assert caught.value.kind == "damaged"


# Through the store, a session and the evidence check, as the SQL agent uses them.
def source(data_dir: Path, name: str, raw: bytes, source_id: str = "SRC_j") -> Source:
    path = data_dir / "sources" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return Source(source_id, f"sources/{name}", "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def test_the_store_materializes_a_jpeg_source(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    image = source(data_dir, NAME, PHOTO)

    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        found = store.materialize(image)

    assert found.reader == "jpeg" and found.db_path is not None
    assert [(table.name, table.sheet_name, table.row_count) for table in found.tables] == [
        ("image_metadata", "image_metadata", 1)]


def evidence(tmp_path: Path, image: Source, data_dir: Path, query: str) -> list[str]:
    with SqlStore(data_dir, DEFAULTS, load_tool_settings(), tmp_path / "cache") as store:
        with SqlSession([("J", store.materialize(image))], max_rows=50, timeout_ms=2000) as session:
            assert session.execute(query).ok
            lines = session.evidence_lines({image.source_id: image}, max_citations=6, max_claim_chars=200)
    assert lines
    for line in lines:
        assert evidence_problem(line, {image.source_id: image}, data_dir, DEFAULTS) is None, line
    return lines


def locators(lines: list[str], name: str) -> list:
    return [parse_locator(line.split(" | ")[1].removeprefix(f"{name}, ")) for line in lines]


def test_a_query_cites_the_row_and_the_evidence_resolves(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    image = source(data_dir, NAME, PHOTO)

    rows = evidence(tmp_path, image, data_dir, "SELECT _row, gps_lat, gps_lon FROM image_metadata")
    count = evidence(tmp_path, image, data_dir, "SELECT COUNT(*) FROM image_metadata WHERE has_exif = 1")

    assert locators(rows, NAME) == [TableRow("image_metadata", 1)]
    assert set(locators(count, NAME)) <= {TableHeader("image_metadata"), TableRow("image_metadata", 1)}


def test_a_jpeg_in_a_zip_cites_its_member(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("photos/photo.jpg", PHOTO)
    data_dir = tmp_path / "data"
    image = source(data_dir, "photos.zip", buffer.getvalue())

    lines = evidence(tmp_path, image, data_dir, "SELECT _row, make FROM image_metadata")

    assert locators(lines, "photos.zip") == [Member("photos/photo.jpg", TableRow("image_metadata", 1))]
