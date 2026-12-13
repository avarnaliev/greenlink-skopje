import pytest

from genai_skopje.locators import Line, Lines, Section
from genai_skopje.readers.text import MARKDOWN, has_headings
from readerfixtures import DEFAULTS, given, settings


def pieces(data: str, **changes: object) -> list[tuple[object, str]]:
    return [(p.locator, p.text) for p in MARKDOWN.read(given(data, "guide.md"), settings(**changes))]


DOC = "# Trees\nOaks grow.\n\nMore.\n\n## Parks ##\nGreen.\nLawns\n=====\nCut weekly.\n"


def test_atx_and_setext_headings_start_sections() -> None:
    assert pieces(DOC) == [(Section("Trees", 1, 4), "# Trees\nOaks grow.\n\nMore."),
                           (Section("Parks", 6, 7), "## Parks ##\nGreen."),
                           (Section("Lawns", 8, 10), "Lawns\n=====\nCut weekly.")]


def test_a_hash_in_fenced_code_is_not_a_heading() -> None:
    text = "# Code\n```\n# not a heading\n```\n~~~~\n## nor this\n~~~~\nafter"

    assert pieces(text) == [(Section("Code", 1, 8), text)]


@pytest.mark.parametrize("text", ["#hashtag here\nand more", "####### seven\nand more", "a\n\n---\nb"],
                         ids=["hashtag", "seven-hashes", "thematic-break"])
def test_lines_that_only_look_like_headings_are_text(text: str) -> None:
    assert all(not isinstance(locator, Section) for locator, _ in pieces(text))
    assert not has_headings(text)


def test_text_before_the_first_heading_is_cited_by_lines() -> None:
    assert pieces("Intro.\n\nMore intro\nhere.\n# H\nbody") == [
        (Line(1), "Intro."), (Lines(3, 4), "More intro\nhere."), (Section("H", 5, 6), "# H\nbody")]


def test_the_same_heading_twice_gives_two_ranges() -> None:
    assert [locator for locator, _ in pieces("# Notes\na\n# Notes\nb")] == [Section("Notes", 1, 2),
                                                                            Section("Notes", 3, 4)]


def test_a_heading_with_a_quote_is_cited_by_lines() -> None:
    assert pieces('# Say "yes"\nbody') == [(Lines(1, 2), '# Say "yes"\nbody')]


def test_a_long_section_is_split_and_keeps_its_title() -> None:
    assert pieces("# T\naaaa\nbbbb", max_chunk_chars=8) == [(Section("T", 1, 2), "# T\naaaa"),
                                                           (Section("T", 3, 3), "bbbb")]
    # Blank lines where a section is split start no piece.
    assert pieces("# T\naaaa\n\n\nbbbb", max_chunk_chars=8) == [(Section("T", 1, 2), "# T\naaaa"),
                                                               (Section("T", 5, 5), "bbbb")]


@pytest.mark.parametrize("text", ["Title\n=====\nbody", "x\n## Sub\n", "# Top"], ids=["setext", "atx", "only"])
def test_text_with_a_heading_is_markdown(text: str) -> None:
    # The dispatcher reads a .txt file with headings as markdown (package B1a plan, 15.11.2026).
    assert has_headings(text)


def test_a_heading_inside_a_fence_only_is_not_markdown() -> None:
    assert not has_headings("```\n# x\n```\n")


@pytest.mark.parametrize("locator, text", [
    (Section("Parks", 6, 7), "## Parks ##\nGreen."), (Section("Parks", 7, 7), "Green."),
    (Section("Trees", 6, 7), None), (Section("Parks", 6, 9), None), (Section("Lawns", 8, 99), None),
    (Line(2), "Oaks grow."), (Lines(2, 3), "Oaks grow.\n")],
    ids=["section", "part-of-a-section", "other-title", "into-the-next-section", "past-the-end", "line", "lines"])
def test_resolve_checks_the_title_and_the_range(locator: object, text: str | None) -> None:
    assert MARKDOWN.resolve(given(DOC, "guide.md"), locator, DEFAULTS) == text
