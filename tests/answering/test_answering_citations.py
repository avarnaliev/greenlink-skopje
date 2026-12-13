"""The citations of an answer (package D2 plan, step 1.4, 16.11.2026): claims cleaned and cut, empty and repeated ones
dropped, at most max_citations; then packing's evidence_lines, and fallback_citations when no line is left."""

from pathlib import Path

import pytest

from answerfixtures import folder, label_of, packed_for, question, run_settings
from genai_skopje.answering.citations import AnswerEvidence, chosen_citations, clean_claim, evidence_for
from packing.packingfixtures import store


@pytest.fixture
def packed(tmp_path: Path):
    data, sources = folder(tmp_path)
    settings = run_settings()
    with store(data) as opened:
        found, _ = packed_for(question(), data, sources, opened, settings)
    return found


def text_label(packed) -> str:
    """The label of the notes line about the park."""
    return label_of(packed, "SRC_t", "12.5")


def test_a_claim_loses_bars_and_line_breaks() -> None:
    assert clean_claim(" Parks | roads\r\nboth\tgrew. ", 200) == "Parks / roads both grew."


@pytest.mark.parametrize("text, limit, cut", [
    ("abcde fghi", 10, "abcde fghi"),
    ("abcde fghij", 10, "abcde"),
    ("abcdefghij k", 10, "abcdefghij"),
    ("abcdefghijkl", 10, "abcdefghij"),
    ("ab cd ef", 5, "ab cd"),
    ("abcde fghi jk", 10, "abcde fghi"),
    ("abcde fghij k", 10, "abcde"),
    ("a bcdefgh", 5, "a"),
])
def test_a_long_claim_is_cut_at_a_word_boundary(text: str, limit: int, cut: str) -> None:
    assert clean_claim(text, limit) == cut


def test_empty_and_repeated_citations_are_dropped_and_at_most_max_citations_kept() -> None:
    settings = run_settings(max_citations=3).answering
    citations = (("E1", "one"), ("E2", "  "), ("[e1]", "again"), ("E3", "three"), ("E4", "\n"), ("E5", "five"),
                 ("E6", "six"))

    assert chosen_citations(citations, settings, guides_only=False) == ([("E1", "one"), ("E3", "three"),
                                                                         ("E5", "five")], 0)


def test_with_guides_only_other_labels_are_dropped_and_counted() -> None:
    settings = run_settings().answering
    citations = (("E1", "one"), ("G2", "two"), ("[g3]", "three"), ("S1", "four"))

    assert chosen_citations(citations, settings, guides_only=True) == ([("G2", "two"), ("[g3]", "three")], 2)


def test_cited_labels_become_evidence_lines_and_the_unknown_are_counted(packed) -> None:
    settings = run_settings()
    label = text_label(packed)

    found = evidence_for("It is 12.5 hectares.", ((label, "The park | covers 12.5 ha."), ("E77", "x")), packed,
                         settings, guides_only=False)

    assert found == AnswerEvidence(("SRC_t | notes.txt, line 1 | The park / covers 12.5 ha.",), 1, False)


def test_without_lines_the_numbers_of_the_answer_find_them_the_same_way_each_time(packed) -> None:
    settings = run_settings()

    first = evidence_for("It covers 12.5 hectares.", (("E77", "x"),), packed, settings, guides_only=False)
    second = evidence_for("It covers 12.5 hectares.", (("E77", "x"),), packed, settings, guides_only=False)

    assert first == second
    assert first.fallback and first.unknown == 1
    assert first.lines and first.lines[0].startswith("SRC_t | notes.txt, line 1 | ")


def test_lines_from_citations_need_no_fallback(packed) -> None:
    found = evidence_for("It covers 12.5 hectares and 3,400 cubic metres.", ((text_label(packed), "Park area."),),
                         packed, run_settings(), guides_only=False)

    assert found.lines == ("SRC_t | notes.txt, line 1 | Park area.",) and not found.fallback


def test_with_guides_only_there_is_no_fallback(packed) -> None:
    found = evidence_for("It covers 12.5 hectares.", (("E1", "x"),), packed, run_settings(), guides_only=True)

    assert found == AnswerEvidence((), 1, False)


def test_a_guide_label_gives_its_line(packed) -> None:
    found = evidence_for("Hectares.", (("G1", "Areas are in hectares."),), packed, run_settings(), guides_only=True)

    assert found == AnswerEvidence(("SRC_g | ReadingGuide.txt, line 1 | Areas are in hectares.",), 0, False)


def test_the_claims_are_cut_to_max_claim_chars_before_packing_sees_them(packed) -> None:
    settings = run_settings(max_claim_chars=8)

    found = evidence_for("x", ((text_label(packed), "Park area is large."),), packed, settings, guides_only=False)

    assert found.lines == ("SRC_t | notes.txt, line 1 | Park",)
