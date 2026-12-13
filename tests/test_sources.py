import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from conftest import MANIFEST_COLUMNS, manifest_row, write_csv
from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import DataError, load_manifest
from genai_skopje.sources import file_sha256, source_path, verify_sha256


def test_a_source_resolves_to_its_file(data_dir: Path) -> None:
    source = load_manifest(data_dir)["SRC_a"]

    assert source_path(data_dir, source) == (data_dir / "sources" / "SRC_a__table.csv").resolve()


@pytest.mark.parametrize("file", ["sources/../Test.csv", "../outside.csv", "Test.csv"])
def test_a_path_outside_the_sources_folder_is_refused(data_dir: Path, file: str) -> None:
    source = replace(load_manifest(data_dir)["SRC_a"], file=file)

    # The full phrase, not just "outside": "../outside.csv not found" also contains that word (review, 15.11.2026).
    with pytest.raises(DataError, match="points outside the sources folder"):
        source_path(data_dir, source)


def test_an_absolute_path_is_refused(data_dir: Path, tmp_path: Path) -> None:
    source = replace(load_manifest(data_dir)["SRC_a"], file=str((data_dir / "sources" / "SRC_a__table.csv").resolve()))

    with pytest.raises(DataError, match="relative"):
        source_path(data_dir, source)


def test_a_missing_file_is_an_error(data_dir: Path) -> None:
    (data_dir / "sources" / "SRC_a__table.csv").unlink()

    with pytest.raises(DataError, match="SRC_a.*not found"):
        source_path(data_dir, load_manifest(data_dir)["SRC_a"])


def test_a_size_other_than_the_manifest_is_an_error(data_dir: Path) -> None:
    (data_dir / "sources" / "SRC_a__table.csv").write_bytes(b"changed!")

    with pytest.raises(DataError, match="SRC_a.*8 bytes.*4"):
        source_path(data_dir, load_manifest(data_dir)["SRC_a"])


def test_a_file_with_the_manifest_hash_passes(data_dir: Path) -> None:
    write_csv(data_dir / "SourceManifest.csv", MANIFEST_COLUMNS,
              [manifest_row("SRC_a", sha256=hashlib.sha256(b"a,b\n").hexdigest())])
    source = load_manifest(data_dir)["SRC_a"]

    verify_sha256(source_path(data_dir, source), source, block_bytes=3)


def test_a_file_with_another_hash_is_an_error_that_shows_no_content(data_dir: Path) -> None:
    (data_dir / "sources" / "SRC_a__table.csv").write_bytes(b"SECRET-CONTENT")
    source = load_manifest(data_dir)["SRC_a"]

    with pytest.raises(DataError, match="SRC_a: sources/SRC_a__table.csv does not match its manifest SHA256") as error:
        verify_sha256(data_dir / source.file, source, block_bytes=3)

    assert "SECRET" not in str(error.value)


@pytest.mark.parametrize("size", [0, 4, 5], ids=["empty", "one-block", "block-plus-one"])
def test_the_hash_read_in_blocks_equals_the_one_shot_hash(tmp_path: Path, size: int) -> None:
    path = tmp_path / "file.bin"
    path.write_bytes(bytes(range(size)))

    assert file_sha256(path, block_bytes=4) == hashlib.sha256(bytes(range(size))).hexdigest()


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_every_real_source_resolves_with_its_manifest_size() -> None:
    data = Path(os.environ[ENV_VAR])
    manifest = load_manifest(data)

    assert all(source_path(data, source).is_file() for source in manifest.values())
