"""What a value is about, as a Subject of source, sheet, block and row (review round 2 of 19.11.2026, approved by
the owner): a result carries what its operands share, so "which area grew most" names the area, also when stacked
blocks each have a row "Total"; largest and smallest always name their winner's whole subject. Invented values
only."""

import pytest

from genai_skopje.locators import Cell, Column
from genai_skopje.tools.contract import (Cited, LookupResult, OperationResult, QuestionNumber, Series, Subject, Value,
                                         shared_subject)


def cell(block: str, row: str, column: str, ref: str, stored: float, sheet: str = "Results") -> LookupResult:
    cited = Cited("SRC_1", Cell(sheet, ref), str(stored))
    return LookupResult(ref, (Value("number", stored, str(stored), "GWh", Subject("SRC_1", sheet, block, row), cited,
                                    heading=column),))


HELSINKI_NEW, HELSINKI_OLD = cell("Helsinki", "Total", "2024", "C3", 105.0), cell("Helsinki", "Total", "2023", "B3",
                                                                                      100.0)
ESPOO_NEW, ESPOO_OLD = cell("Espoo", "Total", "2024", "C9", 60.0), cell("Espoo", "Total", "2023", "B9", 50.0)
HOMES_NEW, HOMES_OLD = cell("Helsinki", "Households", "2024", "C4", 52.0), cell("Helsinki", "Households", "2023",
                                                                                "B4", 50.0)
SERIES = LookupResult("f", series=Series("reference", ("T1",), Cited("SRC_2", Column("reference"), "reference")))


def change(step: str, new: LookupResult, old: LookupResult) -> OperationResult:
    value = 100 * (new.values[0].stored - old.values[0].stored) / old.values[0].stored
    return OperationResult(step, "percent_change", value, "number", "%",
                           (new.values[0].cited, old.values[0].cited), shared_subject((new, old)))


def largest(*results: OperationResult) -> OperationResult:
    """What the largest of A4 gives: the winner's value, the subject all share, and the winning operand itself
    (review round 3, 19.11.2026)."""
    winner = max(results, key=lambda result: result.value)
    return OperationResult("w", "largest", winner.value, "number", winner.unit,
                           tuple(cited for result in results for cited in result.cites), shared_subject(results),
                           winner)


def test_a_value_keeps_its_subject_and_its_heading_apart() -> None:
    value = HELSINKI_NEW.values[0]

    assert (value.subject, value.heading) == (Subject("SRC_1", "Results", "Helsinki", "Total"), "2024")


def test_stacked_blocks_with_a_total_each_name_the_block_of_the_largest() -> None:
    helsinki, espoo = change("h", HELSINKI_NEW, HELSINKI_OLD), change("e", ESPOO_NEW, ESPOO_OLD)

    assert (helsinki.subject.block, espoo.subject.block) == ("Helsinki", "Espoo")
    found = largest(helsinki, espoo)

    assert found.winner.subject == Subject("SRC_1", "Results", "Espoo", "Total")
    assert found.subject == Subject("SRC_1", "Results", "", "Total")


def test_a_percent_change_per_row_and_the_largest_name_source_sheet_block_and_row() -> None:
    total, homes = change("t", HELSINKI_NEW, HELSINKI_OLD), change("h", HOMES_NEW, HOMES_OLD)

    assert largest(total, homes).winner.subject == Subject("SRC_1", "Results", "Helsinki", "Total")


@pytest.mark.parametrize(("operands", "subject"), [
    ((HELSINKI_NEW, HELSINKI_OLD), Subject("SRC_1", "Results", "Helsinki", "Total")),
    # The fields that differ are left empty; those shared stay.
    ((HELSINKI_NEW, ESPOO_NEW), Subject("SRC_1", "Results", "", "Total")),
    ((HELSINKI_NEW, HOMES_NEW), Subject("SRC_1", "Results", "Helsinki", "")),
    ((HELSINKI_NEW, cell("Espoo", "Homes", "2024", "C1", 1.0, "Other")), Subject("SRC_1", "", "", "")),
    ((HELSINKI_NEW, QuestionNumber(100.0, "100")), Subject("SRC_1", "Results", "Helsinki", "Total")),
    ((LookupResult("r", HELSINKI_NEW.values + HELSINKI_OLD.values),), Subject("SRC_1", "Results", "Helsinki",
                                                                              "Total")),
    ((QuestionNumber(100.0, "100"),), None),
    ((), None),
    ((SERIES,), None),
    ((HELSINKI_NEW, SERIES), None),
])
def test_the_subject_operands_share(operands: tuple, subject: Subject | None) -> None:
    assert shared_subject(operands) == subject


def test_nothing_shared_is_no_subject() -> None:
    other = LookupResult("o", (Value("number", 1.0, "1", "", Subject("SRC_9", "Data", "Area", "Homes"),
                                     Cited("SRC_9", Cell("Data", "B2"), "1")),))

    assert shared_subject((HELSINKI_NEW, other)) is None


def test_a_result_without_a_subject_shares_none() -> None:
    unknown = OperationResult("d", "difference", 5.0, "number", "GWh", ())
    known = OperationResult("d", "difference", 5.0, "number", "GWh", (), Subject("SRC_1", "Results", "Helsinki",
                                                                                 "Total"))

    assert shared_subject((unknown, HELSINKI_NEW)) is None
    assert shared_subject((known, HELSINKI_OLD)) == Subject("SRC_1", "Results", "Helsinki", "Total")


def test_a_record_is_its_source_and_key() -> None:
    assert Subject("SRC_2", row="reference=T1") == Subject("SRC_2", "", "", "reference=T1")


@pytest.mark.parametrize("name", ["largest", "smallest"])
def test_largest_and_smallest_name_their_winner(name: str) -> None:
    with pytest.raises(ValueError, match="winner"):
        OperationResult("w", name, 5.0, "number", "%", ())
