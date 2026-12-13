from pathlib import Path

import pytest

from genai_skopje.dataset import load_manifest
from genai_skopje.evidence import EvidenceError, evidence_line


def test_the_line_names_source_id_original_file_locator_and_claim(data_dir: Path) -> None:
    source = load_manifest(data_dir)["SRC_b"]

    assert evidence_line(source, "page 2", "the zone is 3.48 ha") == "SRC_b | plan.pdf, page 2 | the zone is 3.48 ha"


def test_a_locator_that_already_names_the_file_is_not_doubled(data_dir: Path) -> None:
    source = load_manifest(data_dir)["SRC_b"]

    assert evidence_line(source, "plan.pdf, page 2", "x") == "SRC_b | plan.pdf, page 2 | x"


def test_surrounding_spaces_are_trimmed(data_dir: Path) -> None:
    source = load_manifest(data_dir)["SRC_b"]

    assert evidence_line(source, "  page 2 ", " x  ") == "SRC_b | plan.pdf, page 2 | x"


@pytest.mark.parametrize("locator, claim", [("", "x"), ("page 2", "   ")])
def test_locator_and_claim_must_not_be_empty(data_dir: Path, locator: str, claim: str) -> None:
    with pytest.raises(EvidenceError, match="empty"):
        evidence_line(load_manifest(data_dir)["SRC_b"], locator, claim)


@pytest.mark.parametrize("locator, claim", [("page 2 | 3", "x"), ("page 2", "a\nb"), ("page\r2", "x")])
def test_separators_and_line_breaks_are_refused(data_dir: Path, locator: str, claim: str) -> None:
    with pytest.raises(EvidenceError, match="'\\|' or a line break"):
        evidence_line(load_manifest(data_dir)["SRC_b"], locator, claim)
