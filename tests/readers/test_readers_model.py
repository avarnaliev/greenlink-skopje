from pathlib import Path

import pytest

from genai_skopje.dataset import DataError, Source
from genai_skopje.evidence import evidence_line
from genai_skopje.locators import Row, Section
from genai_skopje.readers import Chunk, Input, Piece, ReadError

CONTENT = b"name,height\nOak,12\n"


def test_an_input_from_a_path_and_from_bytes_look_the_same(tmp_path: Path) -> None:
    path = tmp_path / "SRC_a__Trees.CSV"
    path.write_bytes(CONTENT)
    from_path, from_bytes = Input.from_path(path, "Trees.CSV"), Input.from_bytes(CONTENT, "Trees.CSV")

    for item in (from_path, from_bytes):
        assert (item.name, item.suffix, item.size) == ("Trees.CSV", ".csv", len(CONTENT))
        assert item.head(4) == b"name"
        assert item.head(1000) == CONTENT
        with item.open() as handle:
            assert handle.read() == CONTENT


def test_an_input_from_a_path_is_named_after_the_file_by_default(tmp_path: Path) -> None:
    path = tmp_path / "notes"
    path.write_bytes(b"")

    assert (Input.from_path(path).name, Input.from_path(path).suffix, Input.from_path(path).head(10)) == \
           ("notes", "", b"")
    assert Input.from_path(path).path == path
    assert Input.from_bytes(b"", "notes").path is None


def test_the_head_is_read_once(tmp_path: Path) -> None:
    opened = []
    item = Input("t.csv", len(CONTENT), lambda: opened.append(1) or __import__("io").BytesIO(CONTENT))

    assert item.head(8) == item.head(8) == item.head(4) + b",hei"
    assert len(opened) == 1


def test_a_read_error_is_a_data_error_with_its_kind() -> None:
    error = ReadError("damaged", "t.csv: a field has a NUL character.")

    assert isinstance(error, DataError)
    assert (error.kind, str(error)) == ("damaged", "t.csv: a field has a NUL character.")


def test_a_read_error_of_an_unknown_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="broken"):
        ReadError("broken", "t.csv")


def test_a_chunk_citation_fits_an_evidence_line() -> None:
    source = Source("SRC_a", "sources/SRC_a__t.csv", "Train", "t.csv", "City", "CC BY 4.0", 4, "ab" * 32)
    chunk = Chunk("SRC_a", "t.csv", Piece(Row(3), "name: Oak", (("name", "Oak"),)))
    section = Chunk("SRC_a", "t.csv", Piece(Section("Trees", 1, 4), "# Trees"))

    assert chunk.citation == "t.csv, row 3"
    assert evidence_line(source, chunk.citation, "Oak is listed.") == "SRC_a | t.csv, row 3 | Oak is listed."
    assert section.citation == 't.csv, section "Trees" (lines 1-4)'
    assert Piece(Row(1), "x").fields == ()
