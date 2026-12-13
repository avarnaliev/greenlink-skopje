"""The descriptions in the dispatcher: after the reader's pieces, in place of a read the readers do not support, and
resolved from the view; without a view everything is as before (round 013, 23.11.2026)."""

import inspect
from pathlib import Path

import pytest

from genai_skopje.dataset import DataError, Source, load_manifest
from genai_skopje.locators import Description, Line, Page
from genai_skopje.readers import Chunk, Piece, ReadError
from genai_skopje.readers.dispatch import read_source, resolve_source
from genai_skopje.vision.view import HEADER, View, admitted
from packing.packingfixtures import data_folder
from pdffixtures import text_pdf
from readers.readerfixtures import DEFAULTS
from visionfixtures import png

NOTES = b"The park covers 12.5 hectares.\n"
IMAGE = png()
DESCRIPTION = "A map with two green areas."


@pytest.fixture
def sources(tmp_path: Path) -> tuple[Path, dict[str, Source]]:
    data, _ = data_folder(tmp_path, {"SRC_t": ("notes.txt", NOTES), "SRC_i": ("plan.png", IMAGE),
                                     "SRC_s": ("scan.pdf", text_pdf([[]])), "SRC_d": ("bad.pdf", b"%PDF"),
                                     "SRC_b": ("broken.pdf", b"%PDF-1.7\nnot a document")})
    return data, load_manifest(data)


def view_of(source: Source, *pages: int | None) -> View:
    return View({source.sha256: tuple((Description(page), f"{DESCRIPTION} {page}") for page in pages)}, 2000)


def described(source: Source, page: int | None) -> Chunk:
    return Chunk(source.source_id, source.original_file, Piece(Description(page), f"{HEADER}\n{DESCRIPTION} {page}"))


def read(data: Path, source: Source, cache: Path | None = None) -> list[Chunk]:
    return list(read_source(data, source, DEFAULTS, cache))


# Guard tests: without a view the dispatcher reads, refuses and resolves exactly as before round 013.
def test_without_a_view_a_source_reads_as_before(sources) -> None:
    data, manifest = sources

    assert read(data, manifest["SRC_t"]) == [Chunk("SRC_t", "notes.txt", Piece(Line(1), NOTES.decode().strip()))]
    assert resolve_source(data, manifest["SRC_t"], Line(1), DEFAULTS) == NOTES.decode().strip()


@pytest.mark.parametrize("source_id, kind, eager", [("SRC_i", "unsupported", True), ("SRC_s", "unsupported", False),
                                                    ("SRC_d", "damaged", True)],
                         ids=["image", "scanned-pdf", "damaged"])
def test_without_a_view_a_source_the_readers_refuse_is_refused_as_before(sources, source_id: str, kind: str,
                                                                         eager: bool) -> None:
    data, manifest = sources
    with pytest.raises(ReadError) as error:
        chunks = read_source(data, manifest[source_id], DEFAULTS)
        assert not eager
        list(chunks)

    assert error.value.kind == kind and str(error.value).startswith(f"{source_id}: ")


def test_the_signature_still_takes_the_cache_folder() -> None:
    # Retrieval passes the cache folder only when read_source names it.
    assert "cache_dir" in inspect.signature(read_source).parameters
    assert list(inspect.signature(resolve_source).parameters) == ["data_dir", "source", "locator", "settings",
                                                                  "cache_dir"]


def test_the_descriptions_follow_the_reader_s_pieces(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_t"]

    with admitted(view_of(source, None)):
        chunks = read(data, source)

    assert chunks == [Chunk("SRC_t", "notes.txt", Piece(Line(1), NOTES.decode().strip())), described(source, None)]
    assert chunks[1].citation == "notes.txt, description"


def test_an_image_no_reader_reads_gives_only_its_description(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_i"]

    with admitted(view_of(source, None)):
        assert read(data, source) == [described(source, None)]


def test_a_scanned_pdf_refused_while_read_gives_only_its_descriptions(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_s"]

    with admitted(view_of(source, 1)):
        chunks = read(data, source)

    assert chunks == [described(source, 1)] and chunks[0].citation == "scan.pdf, page 1, description"


def test_a_damaged_source_stays_damaged_with_descriptions(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_d"]

    with admitted(view_of(source, None)), pytest.raises(ReadError) as error:
        read(data, source)

    assert error.value.kind == "damaged"


def test_a_source_damaged_while_read_stays_damaged_with_descriptions(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_b"]

    with admitted(view_of(source, None)), pytest.raises(ReadError) as error:
        read(data, source)

    assert error.value.kind == "damaged"


def test_a_source_whose_bytes_differ_from_the_manifest_is_refused_with_descriptions(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_t"]
    (data / source.file).write_bytes(NOTES.replace(b"12.5", b"13.5"))

    with admitted(view_of(source, None)), pytest.raises(DataError, match="SHA256"):
        read(data, source)


def test_descriptions_of_another_source_change_nothing(sources) -> None:
    data, manifest = sources

    with admitted(view_of(manifest["SRC_t"], None)):
        with pytest.raises(ReadError):
            read(data, manifest["SRC_i"])
        assert len(read(data, manifest["SRC_t"])) == 2


def test_the_cache_of_pieces_never_keeps_a_description(sources, tmp_path: Path) -> None:
    data, manifest = sources
    source, cache = manifest["SRC_t"], tmp_path / "cache"

    with admitted(view_of(source, None)):
        assert len(read(data, source, cache)) == 2

    assert read(data, source, cache) == [Chunk("SRC_t", "notes.txt", Piece(Line(1), NOTES.decode().strip()))]


def test_a_description_is_resolved_from_the_view(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_s"]

    with admitted(view_of(source, 1)):
        assert resolve_source(data, source, Description(1), DEFAULTS) == f"{HEADER}\n{DESCRIPTION} 1"
        assert resolve_source(data, source, Description(2), DEFAULTS) is None
        assert resolve_source(data, source, Description(None), DEFAULTS) is None


def test_a_description_not_admitted_is_no_place_and_the_reader_is_not_asked(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_i"]
    (data / source.file).unlink()

    assert resolve_source(data, source, Description(None), DEFAULTS) is None
    with admitted(view_of(manifest["SRC_t"], None)):
        assert resolve_source(data, source, Description(None), DEFAULTS) is None


def test_other_places_are_resolved_by_the_reader_inside_a_view(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_t"]

    with admitted(view_of(source, None)):
        assert resolve_source(data, source, Line(1), DEFAULTS) == NOTES.decode().strip()
        assert resolve_source(data, source, Page(1), DEFAULTS) is None
