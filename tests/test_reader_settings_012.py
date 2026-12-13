"""The limits of the raster, point cloud, GML and image readers (round 012, 23.11.2026)."""

from pathlib import Path

import pytest

from genai_skopje.config import ConfigError, load_reader_settings

ROUND_012_LIMITS = {
    "max_tiff_ifd_entries": 4096,
    "max_tiff_tag_bytes": 67_108_864,
    "max_raster_bytes": 1_073_741_824,
    "max_raster_memory_bytes": 268_435_456,
    "max_raster_pixels": 250_000_000,
    "max_raster_chunk_bytes": 268_435_456,
    "max_raster_pixel_rows": 1_000_000,
    "raster_block_pixels": 256,
    "max_raster_block_rows": 100_000,
    "max_las_bytes": 4_294_967_296,
    "max_las_points": 100_000_000,
    "max_las_point_rows": 1_000_000,
    "las_batch_points": 65_536,
    "las_grid_cells": 32,
    "max_las_vlrs": 1000,
    "max_gml_coordinates": 5_000_000,
    "max_image_header_bytes": 4_194_304,
    "max_tiff_ifds": 4096,
}


def test_reader_settings_have_round_012_limits(tmp_path: Path) -> None:
    loaded = load_reader_settings(tmp_path / "absent.toml")

    assert {name: getattr(loaded, name) for name in ROUND_012_LIMITS} == ROUND_012_LIMITS


def test_zero_raster_limit_is_refused(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text("[readers]\nmax_raster_pixels = 0\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="max_raster_pixels must be above 0"):
        load_reader_settings(config)


@pytest.mark.parametrize(("setting", "value", "message"), [
    ("pdf_table_min_rows", "1", "pdf_table_min_rows must be at least 2"),
    ("pdf_table_max_columns", "1", "pdf_table_max_columns must be at least 2"),
    ("pdf_table_max_cell_chars", "0", "pdf_table_max_cell_chars must be above 0"),
    ("pdf_table_max_value_words", "0", "pdf_table_max_value_words must be above 0"),
    ("pdf_table_max_title_chars", "0", "pdf_table_max_title_chars must be above 0"),
    ("pdf_table_min_filled_share", "1.5", "pdf_table_min_filled_share must be above 0 and at most 1"),
    ("pdf_table_min_full_rows_share", "0", "pdf_table_min_full_rows_share must be above 0 and at most 1"),
    ("pdf_table_bullets", "[]", "pdf_table_bullets must be a non-empty list"),
])
def test_pdf_table_settings_are_validated(tmp_path: Path, setting: str, value: str, message: str) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text(f"[readers]\n{setting} = {value}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_reader_settings(config)


def test_pdf_table_settings_are_read_from_the_config(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text('[readers]\npdf_table_min_rows = 4\npdf_table_min_filled_share = 0.5\npdf_table_bullets = ["*"]\n',
                      encoding="utf-8")

    loaded = load_reader_settings(config)

    assert (loaded.pdf_table_min_rows, loaded.pdf_table_min_filled_share, loaded.pdf_table_bullets) == (4, 0.5, ("*",))
