"""The dev set checks the locators of package B1a through the readers, by source ID (15.11.2026)."""

import hashlib
from pathlib import Path

import pytest

from conftest import MANIFEST_COLUMNS, manifest_row, write_csv
from devset import locator_problem
from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source, load_manifest
from genai_skopje.sources import source_path

GUIDE = b"Source guide\n\nThe register lists trees.\n"
TREES = b"# Trees\nOaks and elms.\n# Parks\nLawns.\n"
PARKS = b"# Parks\nLawns.\n# Trees\nOaks and elms.\n"


@pytest.fixture
def data(tmp_path: Path) -> Path:
    rows = []
    (tmp_path / "sources").mkdir()
    for source_id, original, content in (("SRC_g", "SourceGuide.txt", GUIDE), ("SRC_t", "SourceGuide.md", TREES),
                                         ("SRC_p", "SourceGuide.md", PARKS)):
        (tmp_path / "sources" / f"{source_id}__{original}").write_bytes(content)
        rows.append(manifest_row(source_id, original, len(content), "Train", hashlib.sha256(content).hexdigest()))
    write_csv(tmp_path / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    return tmp_path


def problem(data: Path, item: str, ids: tuple[str, ...]) -> str | None:
    manifest = load_manifest(data)
    sources: list[Source] = [manifest[s] for s in ids]
    files = {s.original_file: source_path(data, s) for s in sources}
    return locator_problem(item, files, sources, data, load_reader_settings())


def test_a_line_of_a_train_text_source_resolves(data: Path) -> None:
    assert problem(data, "SourceGuide.txt, line 3", ("SRC_g",)) is None


def test_a_line_past_the_end_is_a_problem(data: Path) -> None:
    assert "SourceGuide.txt has no such place" in problem(data, "SourceGuide.txt, line 99", ("SRC_g",))


@pytest.mark.parametrize("item", ['SourceGuide.md, section "Trees" (lines 1-2)',
                                  'SourceGuide.md, section "Trees" (lines 3-4)'], ids=["first-source", "second-source"])
def test_one_of_two_sources_with_the_file_name_may_hold_the_place(data: Path, item: str) -> None:
    assert problem(data, item, ("SRC_t", "SRC_p")) is None


def test_a_place_in_neither_source_is_a_problem(data: Path) -> None:
    found = problem(data, 'SourceGuide.md, section "Lawns" (lines 1-2)', ("SRC_t", "SRC_p"))

    assert "SRC_t | SourceGuide.md, section \"Lawns\" (lines 1-2): SourceGuide.md has no such place" in found


def test_a_new_form_without_the_sources_cannot_be_checked(data: Path) -> None:
    files = {"SourceGuide.txt": data / "sources" / "SRC_g__SourceGuide.txt"}

    assert "needs its source to be checked" in locator_problem("SourceGuide.txt, line 3", files)
