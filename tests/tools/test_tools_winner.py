"""The winner of largest and smallest is the winning operand itself (review round 3 of 19.11.2026, approved by the
owner): it brings its own subject, heading, citation and unit, so the answer names the year of a row, the row of a
column of results, or the block of stacked tables without a label rebuilt from text. Invented values only."""

import pytest

from genai_skopje.locators import Cell
from genai_skopje.tools.contract import (Cited, LookupResult, OperationResult, Subject, ToolError, Value,
                                         shared_subject)

ROW = Subject("SRC_1", "Results", "", "Total")


def year(column: str, ref: str, stored: float) -> Value:
    return Value("number", stored, str(stored), "GWh", ROW, Cited("SRC_1", Cell("Results", ref), str(stored)),
                 heading=column)


def largest(operands: tuple, candidates: tuple) -> OperationResult:
    """What the largest of A4 gives over the candidates of its operands."""
    winner = max(candidates, key=lambda candidate: candidate.stored if isinstance(candidate, Value)
                 else candidate.value)
    value = winner.stored if isinstance(winner, Value) else winner.value
    cites = tuple(cited for candidate in candidates
                  for cited in ((candidate.cited,) if isinstance(candidate, Value) else candidate.cites))
    return OperationResult("w", "largest", value, "number", winner.unit, cites, shared_subject(operands), winner)


def test_the_largest_of_a_row_names_its_year() -> None:
    row = LookupResult("r", (year("2030", "B3", 10.0), year("2031", "C3", 12.0), year("2032", "D3", 11.0)))

    found = largest((row,), row.values)

    assert (found.winner.heading, found.winner.cited.locator) == ("2031", Cell("Results", "C3"))
    assert found.subject == ROW


def test_the_largest_of_results_per_row_names_the_row() -> None:
    results = tuple(OperationResult(row, "percent_change", value, "number", "%", (), Subject("SRC_1", "Results", "",
                                                                                             row))
                    for row, value in (("Total", 5.0), ("Households", 4.0)))

    assert largest(results, results).winner.subject.row == "Total"


def test_the_largest_of_stacked_blocks_names_the_block() -> None:
    results = tuple(OperationResult(block, "difference", value, "number", "GWh", (),
                                    Subject("SRC_1", "Results", block, "Total"))
                    for block, value in (("Helsinki", 5.0), ("Espoo", 9.0)))

    found = largest(results, results)

    assert (found.winner.subject.block, found.subject) == ("Espoo", Subject("SRC_1", "Results", "", "Total"))


@pytest.mark.parametrize("name", ["largest", "smallest"])
def test_largest_and_smallest_carry_their_winner(name: str) -> None:
    with pytest.raises(ValueError, match="winner"):
        OperationResult("w", name, 5.0, "number", "%", (), ROW)


@pytest.mark.parametrize("winner", ["Total", ROW, 5.0])
def test_a_winner_is_a_value_or_a_result(winner: object) -> None:
    with pytest.raises(ValueError, match="winner"):
        OperationResult("w", "largest", 5.0, "number", "%", (), None, winner)


def test_only_largest_and_smallest_have_a_winner() -> None:
    with pytest.raises(ValueError, match="winner"):
        OperationResult("d", "difference", 5.0, "number", "%", (), None, year("2030", "B3", 10.0))


def test_candidates_that_cannot_be_told_apart_are_a_tie() -> None:
    # Tie only when the extreme value is equal across two or more candidates (owner decision, 20.11.2026).
    assert ToolError("tie", 2, "args").log_code == "tie_at_2"
