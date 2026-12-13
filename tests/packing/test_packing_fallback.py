"""Evidence found from the numbers of an answer that cites no label (package V2 plan, step 14, 16.11.2026)."""

import pytest

from genai_skopje.locators import Cell, Line, SheetRow
from genai_skopje.packing.citations import fallback_citations
from genai_skopje.packing.model import Label
from packingfixtures import COUNTING, settings
from test_packing_citations import packed

LABELS = [Label("E1", "SRC_n", "notes.txt", Line(3), "The total was 4763 visits and 31.5 km."),
          Label("E2", "SRC_w", "water.xlsx", SheetRow("Data", 9), "A=Total | H=4,763 (stored 4762.815394)"),
          Label("E2:H", "SRC_w", "water.xlsx", Cell("Data", "H9"), "4,763 (stored 4762.815394)"),
          Label("E3:B", "SRC_w", "water.xlsx", Cell("Data", "B10"), "-23 (stored -22.861305)"),
          Label("E4:C", "SRC_w", "water.xlsx", Cell("Data", "C10"), "[z]"),
          Label("E5:D", "SRC_w", "water.xlsx", Cell("Data", "D10"), "1,234")]


@pytest.mark.parametrize("answer, labels", [
    ("Upper Town had 4,763 visits.", ["E2:H", "E1", "E2"]),
    ("The stored total is 4762.82.", ["E2:H", "E2"]),
    ("It fell by -22.86.", ["E3:B"]),
    ("About 1,234 or 1234.0 of them.", ["E5:D"]),
    ("Only 18 and 31.5 here.", ["E1"]),
    ("Nothing like 999 here.", []),
    ("No numbers at all.", []),
])
def test_numbers_of_the_answer_find_the_labels_that_show_them(answer: str, labels: list[str]) -> None:
    found = fallback_citations(answer, packed(LABELS), COUNTING)

    assert found == tuple((label, "") for label in labels)


@pytest.mark.parametrize("answer, shown, match", [
    # A percent in the answer: a cell shown as a percent, a plain cell of that number, text with that percent.
    ("It was 6.43%.", "6.43% (stored 0.0643)", True),
    ("It was 6.43 %.", "6.43% (stored 0.0643)", True),
    ("It was 6.43 percent.", "6.43% (stored 0.0643)", True),
    ("It was 6.4321%.", "6.43% (stored 0.064321)", True),
    ("It was 6.43%.", "6.43", True),
    ("It was 6.43%.", "text: the rate is 6.43 % this year", True),
    ("It was -22.86%.", "-22.86", True),
    # A plain number in the answer: a plain value, or what a cell shows, a percent too.
    ("It was 6.43.", "6.43", True),
    ("It was 6.43.", "6.43% (stored 0.0643)", True),
    ("It was 12.5.", "12.5% (stored 0.125)", True),
    ("It was 0.0643.", "6.43% (stored 0.0643)", True),
    ("It was 0.0643.", "0.0643", True),
    # Never a stored value times 100 when the cell is not shown as a percent; a percent never a plain stored value.
    ("It was 6.43.", "0.0643", False),
    ("It was 12.5%.", "0.125", False),
    ("It was 12.5%.", "0.1 (stored 0.125)", False),
    # Unchanged: thousands, negatives (also with the minus sign U+2212) and rounding to the places of the answer.
    ("It was 4,762.82.", "4,763 (stored 4762.815394)", True),
    ("It was 4,763.", "4,763 (stored 4762.815394)", True),
    ("It was −22.86.", "-23 (stored -22.861305)", True),
    ("It was 22.86.", "-23 (stored -22.861305)", False),
    # Review round 6, 16.11.2026: a number matches when it is closer than 1e-9, not at 1e-9.
    ("It was 0.0000000009.", "0", True),
    ("It was 0.000000001.", "0", False),
])
def test_numbers_and_percents_of_an_answer_match_by_the_rules_of_review_round_3(answer: str, shown: str,
                                                                                 match: bool) -> None:
    # The owner's decision of 16.11.2026; a shown text that starts with "text:" is a label of a text piece.
    label = (Label("E1", "SRC_n", "notes.txt", Line(4), shown) if shown.startswith("text:") else
             Label("E1:B", "SRC_w", "water.xlsx", Cell("Data", "B9"), shown))

    found = fallback_citations(answer, packed([label]), COUNTING)

    assert found == (((label.label, ""),) if match else ())


def test_the_lines_stop_at_their_limit_and_short_numbers_are_ignored() -> None:
    answer = "Values 4,763, 1,234 and -22.86."

    assert [label for label, _ in fallback_citations(answer, packed(LABELS), settings(fallback_max_lines=2))] == [
        "E2:H", "E3:B"]
    assert fallback_citations("31.5", packed(LABELS), settings(fallback_min_digits=4)) == ()
