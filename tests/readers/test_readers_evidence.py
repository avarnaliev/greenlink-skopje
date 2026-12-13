import json
import os
from pathlib import Path

import pytest

from genai_skopje.config import ENV_VAR
from genai_skopje.dataset import load_manifest
from genai_skopje.locators import evidence_problem
from pdffixtures import text_pdf
from readerfixtures import DEFAULTS, source_dir

GUIDE = b"Source guide\n\nThe register lists trees.\nEach row is one order.\n"
TREES = b"# Trees\nOaks and elms.\n# Parks\nLawns.\n"
PARKS = b"# Parks\nLawns.\n# Trees\nOaks and elms.\n"
# A PDF document of two pages (#670, 19.11.2026).
PLAN = text_pdf([["Green plan", "Lawns cover 12 ha."], ["Trees: 4000"]])


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return source_dir(tmp_path, {"SRC_g": ("SourceGuide.txt", GUIDE), "SRC_t": ("SourceGuide.md", TREES),
                                 "SRC_p": ("SourceGuide.md", PARKS), "SRC_f": ("scan.tif", b"II*\x00" + bytes(8)),
                                 "SRC_j": ("d.json", json.dumps({"a": [{"id": 1}], "b": [{"id": 1}]}).encode()),
                                 "SRC_d": ("plan.pdf", PLAN)})


def problem(data: Path, line: str) -> str | None:
    return evidence_problem(line, load_manifest(data), data, DEFAULTS)


@pytest.mark.parametrize("line", ["SRC_g | SourceGuide.txt, line 3 | The register lists trees.",
                                  "SRC_g | SourceGuide.txt, lines 3-4 | Each row is one order.",
                                  "SRC_j | d.json, /a/0/id | One.",
                                  "SRC_d | plan.pdf, page 1 | A green plan.",
                                  "SRC_d | plan.pdf, page 1, line 2 | Lawns cover 12 ha.",
                                  "SRC_d | plan.pdf, page 1, lines 1-2 | Lawns.",
                                  "SRC_d | plan.pdf, page 2 | 4000 trees."],
                         ids=["line", "lines", "pointer", "pdf-page", "pdf-page-line", "pdf-page-lines", "pdf-page-2"])
def test_evidence_that_points_at_a_real_place_has_no_problem(data: Path, line: str) -> None:
    assert problem(data, line) is None


@pytest.mark.parametrize("line, found", [
    ("SRC_d | plan.pdf, page 3 | x", "SRC_d | plan.pdf, page 3: plan.pdf has no such place"),
    ("SRC_d | plan.pdf, page 1, line 3 | x", "SRC_d | plan.pdf, page 1, line 3: plan.pdf has no such place"),
    ("SRC_d | plan.pdf, line 1 | x", "SRC_d | plan.pdf, line 1: plan.pdf has no such place"),
], ids=["pdf-page-out-of-range", "pdf-line-out-of-range", "pdf-not-a-page"])
def test_pdf_evidence_outside_its_pages_has_no_such_place(data: Path, line: str, found: str) -> None:
    assert problem(data, line) == found + "."


@pytest.mark.parametrize("line, found", [
    ("SRC_g | SourceGuide.txt, line 99 | x", "SRC_g | SourceGuide.txt, line 99: SourceGuide.txt has no such place"),
    ("SRC_g | SourceGuide.txt, line 2 | x", "SRC_g | SourceGuide.txt, line 2: the place is empty"),
    ("SRC_zz | SourceGuide.txt, line 3 | x", "unknown source SRC_zz"),
    ("SRC_g | Guide.txt, line 3 | x", "SRC_g: 'Guide.txt, line 3' does not start with 'SourceGuide.txt, '"),
    ("SRC_g | SourceGuide.txt, chapter 3 | x", "SRC_g: The text is an unknown locator form"),
    ("SRC_g | SourceGuide.txt, line 3", "not 'SOURCE_ID | file, locator | claim'"),
    ("SRC_g | SourceGuide.txt, line 3 | a | b", "not 'SOURCE_ID | file, locator | claim'"),
    ("SRC_f | scan.tif, line 1 | x", "SRC_f: scan.tif is damaged"),
    ("SRC_j | d.json, id=1 | x", "SRC_j: d.json: the key is ambiguous"),
], ids=["out-of-range", "blank-line", "unknown-source", "other-file", "unknown-form", "two-parts", "four-parts",
        "damaged-tiff", "ambiguous"])
def test_evidence_that_does_not_resolve_is_a_problem(data: Path, line: str, found: str) -> None:
    assert found in problem(data, line)


def test_the_source_id_decides_between_two_files_of_one_name(data: Path) -> None:
    cited = 'SourceGuide.md, section "Trees" (lines 1-2) | Oaks and elms grow.'

    assert problem(data, f"SRC_t | {cited}") is None
    assert "has no such place" in problem(data, f"SRC_p | {cited}")


@pytest.mark.skipif(not os.environ.get(ENV_VAR), reason=f"real challenge data needs {ENV_VAR}")
def test_the_lines_of_the_real_train_text_sources_resolve() -> None:
    data = Path(os.environ[ENV_VAR])
    manifest = load_manifest(data)
    # Train sources only, chosen through the manifest; never a Test source (CLAUDE.md).
    guides = [s for s in manifest.values() if s.source_set == "Train" and s.original_file.endswith(".txt")]

    assert guides
    for source in guides:
        assert problem(data, f"{source.source_id} | {source.original_file}, line 1 | x") is None
        assert "has no such place" in problem(data, f"{source.source_id} | {source.original_file}, line 99999 | x")
