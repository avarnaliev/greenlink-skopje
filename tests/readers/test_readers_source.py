from pathlib import Path

import pytest

from genai_skopje.dataset import DataError, load_manifest
from genai_skopje.locators import Header, Row
from genai_skopje.readers import ReadError
from genai_skopje.readers.dispatch import read_source
from readerfixtures import DEFAULTS, source_dir

GUIDE_A = b"name,height\nOak,12\n"
GUIDE_B = b"name,height\nElm,9\nAsh,7\n"


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return source_dir(tmp_path, {"SRC_a": ("trees.csv", GUIDE_A), "SRC_b": ("trees.csv", GUIDE_B),
                                 "SRC_c": ("copy.csv", GUIDE_A), "SRC_p": ("scan.tif", b"II*\x00" + bytes(8)),
                                 "SRC_j": ("data.json", b'{"a": }'), "SRC_d": ("plan.pdf", b"%PDF-1.7\n"),
                                 "SRC_u": ("blob.bin", b"\x7fBLOB\x00\x01\x02")})


def chunks(data: Path, source_id: str) -> list:
    return list(read_source(data, load_manifest(data)[source_id], DEFAULTS))


def test_a_source_gives_chunks_with_its_id_and_original_file(data: Path) -> None:
    found = chunks(data, "SRC_a")

    assert [(c.source_id, c.file, c.piece.locator) for c in found] == [("SRC_a", "trees.csv", Header()),
                                                                       ("SRC_a", "trees.csv", Row(1))]
    assert found[1].citation == "trees.csv, row 1"


def test_two_sources_with_one_file_name_keep_their_own_ids_and_content(data: Path) -> None:
    first, second = chunks(data, "SRC_a"), chunks(data, "SRC_b")

    assert {c.source_id for c in first} == {"SRC_a"} and {c.source_id for c in second} == {"SRC_b"}
    assert [c.piece.text for c in first[1:]] == ["name: Oak\nheight: 12"]
    assert [c.piece.text for c in second[1:]] == ["name: Elm\nheight: 9", "name: Ash\nheight: 7"]


def test_the_same_content_under_two_ids_gives_the_same_pieces(data: Path) -> None:
    assert [c.piece for c in chunks(data, "SRC_a")] == [c.piece for c in chunks(data, "SRC_c")]


def test_the_hash_is_checked_before_anything_is_read(data: Path) -> None:
    (data / "sources" / "SRC_p__scan.tif").write_bytes(b"MM\x00*" + bytes(8))

    with pytest.raises(DataError, match="SRC_p: sources/SRC_p__scan.tif does not match its manifest SHA256") as error:
        read_source(data, load_manifest(data)["SRC_p"], DEFAULTS)

    assert not isinstance(error.value, ReadError)


@pytest.mark.parametrize("source_id, kind, message", [
    ("SRC_p", "damaged", "SRC_p: scan.tif is damaged"),
    ("SRC_j", "damaged", "SRC_j: data.json is not valid JSON"),
    ("SRC_d", "damaged", "SRC_d: plan.pdf cannot be read as a PDF document."),
    ("SRC_u", "unsupported", "SRC_u: blob.bin is a binary file of a kind no reader knows."),
], ids=["tiff-when-reading", "when-reading", "pdf-when-reading", "unknown-binary-when-choosing"])
def test_a_read_error_names_the_source_id(data: Path, source_id: str, kind: str, message: str) -> None:
    with pytest.raises(ReadError, match=message) as error:
        chunks(data, source_id)

    assert error.value.kind == kind
