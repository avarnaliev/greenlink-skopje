"""pack() for text, Markdown and JSON (package V2 plan, step 6, 16.11.2026): the source list with S aliases in the
order of Source_IDs, and a block per hit with its E label."""

import sys
from pathlib import Path

import pytest

from genai_skopje.locators import Line, Lines, Pointer, Section
from genai_skopje.packing import pack
from genai_skopje.packing.model import Label, SourceAlias
from genai_skopje.packing.shapes import Place
from genai_skopje.packing.tokens import estimate_tokens
from genai_skopje.readers import Piece
from packingfixtures import COUNTING, hit, question, result, src, store

PLAN, NOTES, DATA, BROKEN = (src("SRC_p", "plan.md"), src("SRC_n", "notes.txt"), src("SRC_j", "data.json"),
                             src("SRC_x", "broken.csv"))
SOURCES = {s.source_id: s for s in (PLAN, NOTES, DATA, BROKEN)}
READERS = {"SRC_p": "markdown", "SRC_n": "text", "SRC_j": "json"}


@pytest.fixture
def packing(tmp_path: Path):
    with store(tmp_path) as opened:
        yield lambda q, r: pack(q, r, SOURCES, store=opened, settings=COUNTING)


def test_sources_get_aliases_in_the_order_of_the_question_and_hits_get_labels(packing) -> None:
    q = question(("SRC_j", "SRC_p", "SRC_n"))
    hits = [hit(PLAN, Piece(Section("Paths", 3, 5), "## Paths\nGravel 12")),
            hit(DATA, Piece(Pointer(("poles", "0")), "reference: PL-7/B2\nheight: 6.25"))]

    packed = packing(q, result(q, SOURCES, hits, READERS))

    assert packed.sources_text == "S1 = data.json (json)\nS2 = plan.md (markdown)\nS3 = notes.txt (text)\n"
    assert packed.evidence_text == ('[E1] S2 plan.md, section "Paths" (lines 3-5)\n## Paths\nGravel 12\n'
                                    "[E2] S1 data.json, /poles/0\nreference: PL-7/B2\nheight: 6.25\n")
    assert packed.labels == {
        "E1": Label("E1", "SRC_p", "plan.md", Section("Paths", 3, 5), "## Paths\nGravel 12"),
        "E2": Label("E2", "SRC_j", "data.json", Pointer(("poles", "0")), "reference: PL-7/B2\nheight: 6.25")}
    assert packed.aliases[0] == SourceAlias("S1", "SRC_j", "data.json", "json", None, ())
    assert (packed.question_id, packed.rounds, packed.added_text, packed.problems) == ("q1", 0, "", ())
    assert packed.counts.included == 2 and packed.counts.evidence_tokens == estimate_tokens(
        packed.sources_text + packed.evidence_text, COUNTING)


def test_an_empty_result_gives_empty_texts_and_zero_counts(packing) -> None:
    q = question(("SRC_n",))

    packed = packing(q, result(q, SOURCES, []))

    assert (packed.evidence_text, packed.guides_text, packed.added_text, packed.labels) == ("", "", "", {})
    counts = packed.counts
    assert (counts.included, counts.dropped, counts.cut, counts.guide_tokens) == (0, 0, 0, 0)
    assert counts.evidence_tokens == estimate_tokens(packed.sources_text, COUNTING)


def test_an_unreadable_source_and_one_without_pieces_are_listed_without_labels(packing) -> None:
    q = question(("SRC_x", "SRC_n"))

    packed = packing(q, result(q, SOURCES, [], problems={"SRC_x": "damaged"}, empty=("SRC_n",)))

    assert packed.sources_text == "S1 = broken.csv: not readable (damaged)\nS2 = notes.txt (text): empty\n"
    assert packed.aliases[0] == SourceAlias("S1", "SRC_x", "broken.csv", None, "damaged", ())
    assert packed.labels == {}


def test_parts_of_the_same_place_are_one_label(packing) -> None:
    q = question(("SRC_n",))
    hits = [hit(NOTES, Piece(Lines(4, 4), "rest of it", continued=True)), hit(NOTES, Piece(Lines(1, 2), "other")),
            hit(NOTES, Piece(Lines(4, 4), "the start, "))]

    packed = packing(q, result(q, SOURCES, hits))

    assert packed.evidence_text == ("[E1] S1 notes.txt, lines 4-4\nthe start, …rest of it\n"
                                    "[E2] S1 notes.txt, lines 1-2\nother\n")
    assert packed.labels["E1"].text == "the start, …rest of it"


def test_a_lone_continuation_is_marked_as_cut(packing) -> None:
    q = question(("SRC_n",))

    packed = packing(q, result(q, SOURCES, [hit(NOTES, Piece(Lines(9, 9), "end of the line", continued=True))]))

    assert packed.labels["E1"].text == "…end of the line"


def test_a_place_of_one_whole_part_is_not_read_again(packing, monkeypatch: pytest.MonkeyPatch) -> None:
    # Review round 6, 16.11.2026: only a place of two or more parts, or one that goes on from another, is read again.
    module, calls = sys.modules["genai_skopje.packing.pack"], []
    monkeypatch.setattr(module, "resolve_source", lambda *args: calls.append(args))
    q = question(("SRC_n",))

    packed = packing(q, result(q, SOURCES, [hit(NOTES, Piece(Lines(9, 9), "the whole line"))]))

    assert packed.labels["E1"].text == "the whole line" and calls == []


def test_two_sources_with_the_same_file_name_keep_their_own_alias_and_id(tmp_path: Path) -> None:
    other = src("SRC_o", "notes.txt")
    sources = SOURCES | {"SRC_o": other}
    q = question(("SRC_n", "SRC_o"))
    hits = [hit(other, Piece(Line(1), "second")), hit(NOTES, Piece(Line(1), "first"))]

    with store(tmp_path) as opened:
        packed = pack(q, result(q, sources, hits), sources, store=opened, settings=COUNTING)

    assert packed.evidence_text == "[E1] S2 notes.txt, line 1\nsecond\n[E2] S1 notes.txt, line 1\nfirst\n"
    assert (packed.labels["E1"].source_id, packed.labels["E2"].source_id) == ("SRC_o", "SRC_n")


def test_non_ascii_text_is_kept(packing) -> None:
    q = question(("SRC_n",))

    packed = packing(q, result(q, SOURCES, [hit(NOTES, Piece(Lines(1, 1), "Grünanlage – Ыйх"))]))

    assert "Grünanlage – Ыйх" in packed.evidence_text


def test_the_context_of_a_question_never_changes_the_pack(packing) -> None:
    q = question(("SRC_n",), text="What does the note say?")
    with_context = question(("SRC_n",), text="What does the note say?", context="Use the Data sheet, line 1.")
    hits = [hit(NOTES, Piece(Lines(1, 1), "Data sheet note"))]

    assert packing(q, result(q, SOURCES, hits)) == packing(with_context, result(q, SOURCES, hits))


# Parts of one place in the order of its text (review round 1, 16.11.2026). The reader cuts the line every 10
# characters: "alpha beta", " gamma del", "ta epsilon".
LINE = "alpha beta gamma delta epsilon"
P1, P2, P3 = Piece(Line(1), LINE[:10]), Piece(Line(1), LINE[10:20], continued=True), Piece(Line(1), LINE[20:],
                                                                                          continued=True)


@pytest.fixture
def cut_line(tmp_path: Path):
    from dataclasses import replace

    from genai_skopje.retrieval.store import IndexStore
    from genai_skopje.tools.config import load_tool_settings
    from packingfixtures import READERS as READER_SETTINGS, RETRIEVAL, data_folder

    data, sources = data_folder(tmp_path, {"SRC_n": ("notes.txt", (LINE + "\nsecond line\n").encode())})
    q = question(("SRC_n",))
    tools = load_tool_settings()

    def packed(*pieces: Piece) -> str:
        with IndexStore(data, replace(READER_SETTINGS, max_chunk_chars=10), RETRIEVAL,
                        tmp_path / "cache", tools) as opened:
            hits = [hit(sources["SRC_n"], piece) for piece in pieces]
            return pack(q, result(q, sources, hits), sources, store=opened, settings=COUNTING).labels["E1"].text

    return packed


def test_parts_of_one_place_follow_the_text_and_adjacent_ones_join_without_a_mark(cut_line) -> None:
    assert cut_line(P1, P3, P2) == LINE


def test_a_gap_between_parts_is_marked_at_a_word_boundary(cut_line) -> None:
    assert cut_line(P3, P1) == "alpha beta…epsilon"


def test_a_lone_part_is_cut_back_to_whole_words(cut_line) -> None:
    assert cut_line(P2) == "…gamma…"


# Place.joined at its boundaries (review round 6, 16.11.2026: mutants of every comparison and whole number).

def joined(whole: str, *texts: str) -> str:
    pieces = [Piece(Line(1), text, continued=index > 0) for index, text in enumerate(texts)]
    return Place(hit(NOTES, pieces[0]), pieces).joined(whole)


@pytest.mark.parametrize("whole, texts, expected", [
    # A part that joins the last span, after another span.
    (LINE, ("alpha beta", "delta", " epsilon"), "alpha beta…delta epsilon"),
    # A part inside the last span, after another span.
    (LINE, ("alpha beta", "delta epsilon", "ta ep"), "alpha beta…delta epsilon"),
    # A part that starts at 1, inside a word, and one that starts at a word.
    (LINE, ("lpha beta",), "…beta…"),
    (LINE, ("eta gamma",), "…gamma…"),
    (LINE, ("beta gamma",), "…beta gamma…"),
    # A part inside one word, at the end of the text and at its start, is only the mark.
    (LINE, ("silon",), "…"),
    (LINE, ("alp",), "…"),
    # A word boundary that is not a space stays in the text.
    ("alpha,beta,gamma", ("a,beta,g",), "…,beta,…"),
    ("alpha,beta,gamma", ("alpha,",), "alpha,…"),
])
def test_parts_are_cut_back_to_whole_words_at_every_boundary(whole: str, texts: tuple, expected: str) -> None:
    assert joined(whole, *texts) == expected
