"""The guides among a question's sources: a short one goes whole, a long one by its best sections in document order;
they are never hits (package V1 plan, 15.11.2026)."""

from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question, load_manifest
from genai_skopje.locators import Line
from genai_skopje.retrieval.guides import Guide, is_guide
from genai_skopje.retrieval.rank import retrieve
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.tools.config import load_tool_settings
from retrievalfixtures import DEFAULTS, data_folder, settings, source

READERS = load_reader_settings()
TOOLS = load_tool_settings()
# Three paragraphs of four characters: 12 characters of text.
SHORT = b"aaaa\n\nbbbb\n\ncccc\n"
TREES = b"reference,remark\nTPO453,oak near the school\n"


def ask(data: Path, text: str, source_ids: list[str], **changes: object):
    question = Question("q1", "case", "domain", text, "", tuple(source_ids))
    with IndexStore(data, READERS, settings(**changes), None, TOOLS) as store:
        return retrieve(question, load_manifest(data), data, store=store, settings=settings(**changes))


@pytest.mark.parametrize("name, guide", [
    ("SourceGuide.txt", True), ("source_guide.TXT", True), ("Reading-Guide.md", True), ("data_analysis.txt", False),
    ("analysis.csv", False), ("SourceGuide.pdf", False), ("plan.txt", False), ("guide.md", True), ("README.txt", True),
    ("ReadMe.md", True), ("readme.csv", False),
])
def test_a_guide_is_known_by_its_name_and_suffix(name: str, guide: bool) -> None:
    assert is_guide(source("SRC_g", name), DEFAULTS) is guide


@pytest.mark.parametrize("limit, whole", [(12, True), (11, False)])
def test_a_guide_goes_whole_up_to_guide_whole_max_chars(tmp_path: Path, limit: int, whole: bool) -> None:
    data = data_folder(tmp_path, {"SRC_g": ("SourceGuide.txt", SHORT)})

    result = ask(data, "What does bbbb say?", ["SRC_g"], guide_whole_max_chars=limit)

    [guide] = result.guides
    assert (guide.source_id, guide.file, guide.whole) == ("SRC_g", "SourceGuide.txt", whole)
    assert [c.piece.text for c in guide.chunks] == (["aaaa", "bbbb", "cccc"] if whole else ["bbbb"])
    assert result.hits == ()


def test_a_long_guide_gives_its_best_sections_in_document_order(tmp_path: Path) -> None:
    paragraphs = [f"Paragraph {n} about {'trees' if n in (2, 5, 7, 9) else 'roads'} here." for n in range(1, 11)]
    # Paragraph 9 says "trees" twice, so BM25 puts it first; the guide still gives it last.
    paragraphs[8] = "Paragraph 9 about trees and trees here."
    data = data_folder(tmp_path, {"SRC_g": ("ReadingGuide.txt", "\n\n".join(paragraphs).encode())})

    [guide] = ask(data, "What about trees?", ["SRC_g"], guide_whole_max_chars=10, guide_max_sections=3).guides

    assert not guide.whole
    lines = [c.piece.locator.line for c in guide.chunks]
    assert len(lines) == 3 and lines == sorted(lines) and lines[-1] == 17
    assert all("trees" in c.piece.text for c in guide.chunks)


def test_each_guide_keeps_its_own_source_id(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_1": ("SourceGuide.txt", b"First guide.\n"),
                                  "SRC_2": ("SourceGuide.txt", b"Second guide.\n"),
                                  "SRC_3": ("SourceGuide.txt", b"Third guide.\n")})

    guides = ask(data, "Which guide?", ["SRC_1", "SRC_2", "SRC_3"]).guides

    assert [(g.source_id, g.chunks[0].source_id, g.chunks[0].piece.text) for g in guides] == [
        ("SRC_1", "SRC_1", "First guide."), ("SRC_2", "SRC_2", "Second guide."), ("SRC_3", "SRC_3", "Third guide.")]
    assert guides[0].chunks[0].citation == "SourceGuide.txt, line 1"
    assert isinstance(guides[0], Guide) and guides[0].chunks[0].piece.locator == Line(1)


def test_a_guide_is_in_the_maps_but_never_a_hit(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES), "SRC_g": ("SourceGuide.txt", b"TPO453 is an oak.\n")})

    result = ask(data, "When was TPO453 planted?", ["SRC_g", "SRC_t"])

    assert {hit.source_id for hit in result.hits} == {"SRC_t"}
    assert [m.source_id for m in result.maps] == ["SRC_g", "SRC_t"]
    assert [g.source_id for g in result.guides] == ["SRC_g"]


def test_without_a_guide_there_are_no_guides(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES)})

    assert ask(data, "When was TPO453 planted?", ["SRC_t"]).guides == ()
