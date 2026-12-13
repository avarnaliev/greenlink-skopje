"""records and geojson_features moved from dev/tools/recipes.py into the package (package B1a, 15.11.2026)."""

import json
from pathlib import Path

import pytest

from genai_skopje.dataset import DataError
from genai_skopje.readers.jsondoc import geojson_features
from genai_skopje.readers.tables import records


def write(tmp_path: Path, name: str, content: bytes) -> Path:
    path = tmp_path / f"SRC_x__{name}"
    path.write_bytes(content)
    return path


@pytest.mark.parametrize("content", [b"reference,made\nTPO1,2018\n", b"reference;made\nTPO1;2018\n",
                                     b"\xef\xbb\xbfreference,made\r\nTPO1,2018\r\n"], ids=["comma", "semicolon", "bom"])
def test_the_records_of_a_csv_file_by_its_delimiter(tmp_path: Path, content: bytes) -> None:
    assert records(write(tmp_path, "register.csv", content), "register.csv") == \
           ("", [{"reference": "TPO1", "made": "2018"}])


def test_the_records_of_a_geojson_file_are_its_properties(tmp_path: Path) -> None:
    document = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"reference": "1/A1"}, "geometry": None},
        {"type": "Feature", "properties": None, "geometry": None}]}

    assert records(write(tmp_path, "zones.geojson", json.dumps(document).encode()), "zones.geojson") == \
           ("properties.", [{"reference": "1/A1"}, {}])


def test_a_csv_file_that_is_not_utf8_is_a_data_error(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="latin.csv is not UTF-8 text"):
        records(write(tmp_path, "latin.csv", "reference\nCaf\xe9\n".encode("latin-1")), "latin.csv")


def test_geojson_features_keep_their_geometry_and_never_have_null_properties(tmp_path: Path) -> None:
    document = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": None,
                                                           "geometry": {"type": "Point", "coordinates": [1, 2]}}]}

    assert geojson_features(write(tmp_path, "z.geojson", json.dumps(document).encode()), "z.geojson") == [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [1, 2]}}]


@pytest.mark.parametrize("content", [b"[", b"{}", b"\xff", b"[1]"], ids=["invalid", "no-features", "not-utf8", "list"])
def test_a_damaged_geojson_file_is_a_data_error(tmp_path: Path, content: bytes) -> None:
    with pytest.raises(DataError, match="z.geojson cannot be read as GeoJSON"):
        geojson_features(write(tmp_path, "z.geojson", content), "z.geojson")
