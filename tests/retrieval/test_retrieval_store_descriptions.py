"""The indexes of sources with admitted descriptions (round 013, 23.11.2026): kept apart by the view's mark, built in
the temporary folder only, and never seen by a question that did not admit them (decision O1 of 23.11.2026)."""

import io
from pathlib import Path

import pytest
from PIL import Image

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source, load_manifest
from genai_skopje.locators import Description
from genai_skopje.retrieval.index import Index
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.tools.config import load_tool_settings
from genai_skopje.vision.view import HEADER, View, admitted
from pdffixtures import text_pdf
from retrievalfixtures import DEFAULTS, data_folder

READERS = load_reader_settings()
NOTES = b"The park covers 12.5 hectares.\n"
DESCRIPTION = "A map with two green areas."


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 120, 0)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.fixture
def sources(tmp_path: Path) -> tuple[Path, dict[str, Source]]:
    data = data_folder(tmp_path, {"SRC_t": ("notes.txt", NOTES), "SRC_i": ("plan.png", png()),
                                  "SRC_s": ("scan.pdf", text_pdf([[]])), "SRC_d": ("bad.pdf", b"%PDF")})
    return data, load_manifest(data)


def opened(data: Path, cache: Path | None) -> IndexStore:
    return IndexStore(data, READERS, DEFAULTS, cache, load_tool_settings())


def view_of(source: Source, description: str = DESCRIPTION, page: int | None = None) -> View:
    return View({source.sha256: ((Description(page), description),)}, READERS.max_chunk_chars)


def texts(index: Index) -> list[str]:
    return [text for _, text in index.texts()]


def test_a_source_with_a_description_has_an_index_of_its_own_in_the_temporary_folder(sources, tmp_path: Path) -> None:
    data, manifest = sources
    cache = tmp_path / "cache"
    with opened(data, cache) as store:
        with admitted(view_of(manifest["SRC_t"])):
            described = store.get(manifest["SRC_t"])

        assert isinstance(described, Index) and described.reader == "text"
        assert texts(described) == [NOTES.decode().strip(), f"{HEADER}\n{DESCRIPTION}"]
        assert not described.path.is_relative_to(cache)
        assert not (cache / "retrieval").exists()


def test_a_question_that_did_not_admit_a_description_never_sees_it(sources, tmp_path: Path) -> None:
    data, manifest = sources
    with opened(data, tmp_path / "cache") as store:
        with admitted(view_of(manifest["SRC_t"])):
            described = store.get(manifest["SRC_t"])
        plain = store.get(manifest["SRC_t"])
        with admitted(View({}, READERS.max_chunk_chars)):
            empty = store.get(manifest["SRC_t"])

        assert plain is not described and empty is plain
        assert texts(plain) == [NOTES.decode().strip()]
        assert plain.path.is_relative_to(tmp_path / "cache")


def test_a_plain_index_built_first_stays_plain_and_the_described_one_is_new(sources) -> None:
    data, manifest = sources
    with opened(data, None) as store:
        plain = store.get(manifest["SRC_t"])
        with admitted(view_of(manifest["SRC_t"])):
            described = store.get(manifest["SRC_t"])
            again = store.get(manifest["SRC_t"])

        assert described is not plain and again is described and store.builds == 2
        assert texts(store.get(manifest["SRC_t"])) == [NOTES.decode().strip()]


def test_other_descriptions_of_the_same_source_have_another_index(sources) -> None:
    data, manifest = sources
    with opened(data, None) as store:
        with admitted(view_of(manifest["SRC_t"])):
            first = store.get(manifest["SRC_t"])
        with admitted(view_of(manifest["SRC_t"], "A chart.")):
            second = store.get(manifest["SRC_t"])

        assert first is not second and texts(second)[-1] == f"{HEADER}\nA chart."


def test_an_image_no_reader_reads_is_a_described_index_only_with_its_description(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_i"]
    with opened(data, None) as store:
        before = store.get(source)
        with admitted(view_of(source)):
            described = store.get(source)
        after = store.get(source)

        assert before == after == SourceProblem("SRC_i", "unsupported")
        assert isinstance(described, Index) and described.reader == "described"
        assert texts(described) == [f"{HEADER}\n{DESCRIPTION}"]
        assert store.catalogue(source, "S1").kind == "unreadable"
        with admitted(view_of(source)):
            assert store.catalogue(source, "S1").kind == "text"


def test_a_scanned_pdf_skipped_in_one_question_is_read_with_its_description_in_a_later_one(sources) -> None:
    data, manifest = sources
    source = manifest["SRC_s"]
    with opened(data, None) as store:
        assert store.get(source) == SourceProblem("SRC_s", "unsupported")
        with admitted(view_of(source, page=1)):
            described = store.get(source)

        assert isinstance(described, Index) and described.reader == "pdf"
        assert texts(described) == [f"{HEADER}\n{DESCRIPTION}"]


def test_a_damaged_source_stays_a_problem_with_a_description(sources) -> None:
    data, manifest = sources
    with opened(data, None) as store, admitted(view_of(manifest["SRC_d"])):
        assert store.get(manifest["SRC_d"]) == SourceProblem("SRC_d", "damaged")


def test_a_source_that_cannot_be_opened_stays_a_problem_with_a_description(sources) -> None:
    data, manifest = sources
    (data / manifest["SRC_i"].file).unlink()
    with opened(data, None) as store, admitted(view_of(manifest["SRC_i"])):
        assert store.get(manifest["SRC_i"]) == SourceProblem("SRC_i", "source")


def test_the_temporary_folder_is_removed_on_close(sources) -> None:
    data, manifest = sources
    store = opened(data, None)
    with admitted(view_of(manifest["SRC_t"])):
        path = store.get(manifest["SRC_t"]).path

    store.close()

    assert not path.exists() and not path.parent.exists()
