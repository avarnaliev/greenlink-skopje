"""The guides of a question in the pack (package V2 plan, step 7, 16.11.2026): G labels, in a budget of their own."""

from pathlib import Path

from genai_skopje.locators import Line, Lines
from genai_skopje.packing import pack
from genai_skopje.packing.model import Label
from genai_skopje.packing.tokens import estimate_tokens
from genai_skopje.readers import Chunk, Piece
from genai_skopje.retrieval.guides import Guide
from packingfixtures import COUNTING, hit, question, result, settings, src, store

GUIDE, NOTES = src("SRC_g", "ReadingGuide.txt"), src("SRC_n", "notes.txt")
SOURCES = {"SRC_g": GUIDE, "SRC_n": NOTES}


def guide(*pieces: Piece) -> Guide:
    return Guide("SRC_g", "ReadingGuide.txt", True, tuple(Chunk("SRC_g", "ReadingGuide.txt", p) for p in pieces))


def test_guides_get_g_labels_apart_from_the_evidence(tmp_path: Path) -> None:
    q = question(("SRC_n", "SRC_g"))
    r = result(q, SOURCES, [hit(NOTES, Piece(Line(1), "a note"))],
               guides=(guide(Piece(Lines(1, 2), "Read the notes."), Piece(Line(5), "Values are in litres.")),))

    with store(tmp_path) as opened:
        packed = pack(q, r, SOURCES, store=opened, settings=COUNTING)

    assert packed.guides_text == ("[G1] S2 ReadingGuide.txt, lines 1-2\nRead the notes.\n"
                                  "[G2] S2 ReadingGuide.txt, line 5\nValues are in litres.\n")
    assert packed.labels["G2"] == Label("G2", "SRC_g", "ReadingGuide.txt", Line(5), "Values are in litres.")
    assert packed.evidence_text == "[E1] S1 notes.txt, line 1\na note\n"
    assert packed.counts.guide_tokens == estimate_tokens(packed.guides_text, COUNTING)
    assert packed.counts.cut == 0


def test_guides_are_cut_at_their_limit_and_counted_as_cut(tmp_path: Path) -> None:
    q = question(("SRC_g",))
    first = "[G1] S1 ReadingGuide.txt, line 1\n0123456789\n"
    r = result(q, SOURCES, [], guides=(guide(Piece(Line(1), "0123456789"), Piece(Line(2), "abcdefghijklmnop"),
                                             Piece(Line(3), "never shown")),))
    second = "[G2] S1 ReadingGuide.txt, line 2\nabcd…\n"

    with store(tmp_path) as opened:
        packed = pack(q, r, SOURCES, store=opened, settings=settings(guide_max_tokens=len(first + second)))

    assert packed.guides_text == first + second
    assert packed.labels["G2"].text == "abcd…" and "G3" not in packed.labels
    assert (packed.counts.cut, packed.counts.guide_tokens) == (2, len(first + second))


def test_a_guide_without_room_for_its_header_is_left_out(tmp_path: Path) -> None:
    q = question(("SRC_g",))
    r = result(q, SOURCES, [], guides=(guide(Piece(Line(1), "0123456789")),))

    with store(tmp_path) as opened:
        packed = pack(q, r, SOURCES, store=opened, settings=settings(guide_max_tokens=10))

    assert (packed.guides_text, packed.labels, packed.counts.cut) == ("", {}, 1)
