"""Evidence lines from the labels an answer cites (package V2 plan, step 13, 16.11.2026)."""

from genai_skopje.locators import Cell, Line, SheetRow
from genai_skopje.packing.citations import evidence_lines
from genai_skopje.packing.model import Counts, Label, Packed
from genai_skopje.retrieval.query import Query
from packingfixtures import COUNTING, settings, src

BOOK, NOTES, TWIN = src("SRC_w", "water.xlsx"), src("SRC_n", "notes.txt"), src("SRC_t", "notes.txt")
LABELS = [Label("E7", "SRC_w", "water.xlsx", SheetRow("Results", 9), "A=Overall | AB=4,419 (stored 4418.93)"),
          Label("E7:AB", "SRC_w", "water.xlsx", Cell("Results", "AB7"), "4,419 (stored 4418.93)"),
          Label("E8", "SRC_n", "notes.txt", Line(3), "first note"),
          Label("E9", "SRC_t", "notes.txt", Line(3), "second note"),
          Label("G1", "SRC_n", "notes.txt", Line(1), "Values are in litres.")]


def packed(labels: list[Label] = LABELS) -> Packed:
    return Packed("q1", Query("q", (), (), ()), "", "", "", "", {label.label: label for label in labels}, (),
                  Counts(0, 0, 0, 0, 0), 0, 0, (), _sources={s.source_id: s for s in (BOOK, NOTES, TWIN)})


def test_a_cell_label_gives_the_evidence_line_of_its_cell() -> None:
    cited = evidence_lines([("E7:AB", "Total use in 2032 was 4,418.93 ML.")], packed(), COUNTING)

    assert cited.lines == ("SRC_w | water.xlsx, sheet Results, cell AB7 | Total use in 2032 was 4,418.93 ML.",)
    assert cited.unknown == ()


def test_a_label_is_read_in_brackets_lower_case_and_with_its_row() -> None:
    cited = evidence_lines([("[e7:ab]", "a"), (" E7:AB7 ", "b"), ("e7", "c"), ("G1", "d")], packed(), COUNTING)

    assert cited.lines == ("SRC_w | water.xlsx, sheet Results, cell AB7 | a",
                           "SRC_w | water.xlsx, sheet Results, cell AB7 | b",
                           "SRC_w | water.xlsx, Results row 9 | c", "SRC_n | notes.txt, line 1 | d")


def test_another_row_an_unknown_label_and_a_cell_outside_the_projection_are_unknown() -> None:
    long = "E" + "1" * 300

    cited = evidence_lines([("E7:AB10", "x"), ("E99", "x"), ("E7:B", "x"), (long, "x"), ("S1", "x")], packed(),
                           settings(claim_max_chars=20))

    assert cited.lines == ()
    assert cited.unknown == ("E7:AB10", "E99", "E7:B", long[:19] + "…", "S1")


def test_a_claim_is_cleaned_cut_or_taken_from_the_label() -> None:
    cited = evidence_lines([("E8", "a | b\nc\r\n  d"), ("E9", "  "), ("E7:AB", "x" * 30)], packed(),
                           settings(claim_max_chars=20))

    assert cited.lines == ("SRC_n | notes.txt, line 3 | a b c d", "SRC_t | notes.txt, line 3 | second note",
                           "SRC_w | water.xlsx, sheet Results, cell AB7 | " + "x" * 19 + "…")


def test_a_repeated_line_is_given_once_and_the_lines_stop_at_their_limit() -> None:
    cited = evidence_lines([("E8", "a"), ("E8", "a"), ("E9", "b"), ("E7", "c")], packed(),
                           settings(max_evidence_lines=2))

    assert cited.lines == ("SRC_n | notes.txt, line 3 | a", "SRC_t | notes.txt, line 3 | b")


def test_two_sources_with_the_same_file_keep_their_own_id() -> None:
    cited = evidence_lines([("E9", "x"), ("E8", "x")], packed(), COUNTING)

    assert [line.split(" | ")[0] for line in cited.lines] == ["SRC_t", "SRC_n"]
