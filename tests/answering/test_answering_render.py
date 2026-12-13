"""The answer of an executed plan (#680 plan, step 7, 20.11.2026): a short deterministic answer from the results of the
answer's steps, rounded half up, and evidence lines from the places they cite; B5 writes the full sentence later.
Invented values only."""

from dataclasses import replace
from types import MappingProxyType

import pytest

from answerfixtures import run_settings
from genai_skopje.answering.execute import Execution
from genai_skopje.answering.render import render
from genai_skopje.dataset import Source
from genai_skopje.locators import Cell, Column, Note
from genai_skopje.tools.contract import (Cited, LookupResult, OperationResult, Series, Subject, Value)
from tools.toolsfixtures import cell, op, parse, plan

SETTINGS = run_settings()
SOURCES = {"SRC_1": Source("SRC_1", "sources/w.xlsx", "Train", "water.xlsx", "P", "OGL", 10, "a" * 64),
           "SRC_2": Source("SRC_2", "sources/t.csv", "Train", "trees.csv", "P", "OGL", 10, "b" * 64)}
NEW = Cited("SRC_1", Cell("Results", "C3"), "Total 2032: 2,633")
OLD = Cited("SRC_1", Cell("Results", "B3"), "Total 2031: 2,765")
QUESTION = "How much did the total change from 2031 to 2032, and is it over 4,000?"


def number(step_id: str, stored: float, shown: str, cited: Cited = NEW) -> LookupResult:
    return LookupResult(step_id, (Value("number", stored, shown, "GWh", Subject("SRC_1", "Results", "", "Total"),
                                        cited, heading="2032"),))


def change(value: float | int, unit: str = "GWh", cites: tuple = (NEW, OLD)) -> OperationResult:
    return OperationResult("c", "difference", value, "number", unit, cites)


def planned(answer: dict | None = None, values: str = "stored"):
    found = parse(plan(cell("a"), cell("b", column="2031"), op("c", "difference", "a", "b"), answer=answer,
                       values=values), QUESTION)
    assert not isinstance(found, tuple), found
    return found


def executed(**results: object) -> Execution:
    return Execution("ok", MappingProxyType(results), ())


def number_answer(decimals: int | None) -> dict:
    return {"format": "number", "steps": ["c"]} | ({} if decimals is None else {"decimals": decimals})


@pytest.mark.parametrize("value, decimals, text", [
    (-131.3652, 2, "-131.37 GWh"), (2.675, 2, "2.68 GWh"), (0.125, 2, "0.13 GWh"), (-0.125, 2, "-0.13 GWh"),
    (4762.815394, 0, "4,763 GWh"), (1234567.891, 2, "1,234,567.89 GWh"), (-0.001, 2, "0.00 GWh"),
    (2.5, None, "2.50 GWh"), (1234, 2, "1,234 GWh"), (0.5, 6, "0.500000 GWh")])
def test_a_number_is_rounded_half_up_with_thousands_and_its_unit(value: float, decimals: int | None,
                                                                 text: str) -> None:
    found = render(planned(number_answer(decimals)), executed(c=change(value)), SOURCES, SETTINGS)

    assert found is not None and found.answer == text


def test_a_percent_follows_its_number_and_no_unit_leaves_the_number_alone() -> None:
    assert render(planned(number_answer(1)), executed(c=change(12.25, "%")), SOURCES, SETTINGS).answer == "12.3%"
    assert render(planned(number_answer(1)), executed(c=change(12.25, "")), SOURCES, SETTINGS).answer == "12.3"


def test_the_decimals_the_plan_names_none_of_are_the_setting() -> None:
    settings = replace(SETTINGS, answering=replace(SETTINGS.answering, answer_default_decimals=0))

    assert render(planned(number_answer(None)), executed(c=change(2.5)), SOURCES, settings).answer == "3 GWh"


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_a_number_that_is_not_finite_gives_no_answer(value: float) -> None:
    assert render(planned(number_answer(2)), executed(c=change(value)), SOURCES, SETTINGS) is None


def test_the_evidence_comes_from_the_places_the_result_cites_once_each() -> None:
    found = render(planned(number_answer(2)), executed(c=change(-131.3652, cites=(NEW, OLD, NEW))), SOURCES,
                   SETTINGS)

    assert found.evidence == ("SRC_1 | water.xlsx, sheet Results, cell C3 | Total 2032: 2,633",
                              "SRC_1 | water.xlsx, sheet Results, cell B3 | Total 2031: 2,765")


def test_a_claim_is_cleaned_an_empty_one_is_the_answer_and_lines_stop_at_their_most() -> None:
    cites = (Cited("SRC_1", Cell("Results", "C3"), "a | b\nc"), Cited("SRC_1", Cell("Results", "B3"), " "),
             Cited("SRC_9", Cell("Results", "D3"), "unknown source"),
             *(Cited("SRC_2", Column(f"f{n}"), f"field {n}") for n in range(20)))

    found = render(planned(number_answer(2)), executed(c=change(1.0, cites=cites)), SOURCES, SETTINGS)

    assert found.evidence[:3] == ("SRC_1 | water.xlsx, sheet Results, cell C3 | a / b c",
                                  "SRC_1 | water.xlsx, sheet Results, cell B3 | 1.00 GWh",
                                  "SRC_2 | trees.csv, f0 column | field 0")
    assert len(found.evidence) == SETTINGS.packing.max_evidence_lines == 12


def test_a_cell_answer_is_its_stored_number_or_the_text_it_shows() -> None:
    stored = render(planned({"format": "number", "steps": ["a"], "decimals": 1}),
                    executed(a=number("a", 2633.3591, "2,633")), SOURCES, SETTINGS)
    shown = render(planned({"format": "number", "steps": ["a"]}, values="shown"),
                   executed(a=number("a", 2633.3591, "2,633")), SOURCES, SETTINGS)

    assert (stored.answer, shown.answer) == ("2,633.4 GWh", "2,633 GWh")
    assert stored.evidence == ("SRC_1 | water.xlsx, sheet Results, cell C3 | Total 2032: 2,633",)


def test_yes_or_no_comes_from_a_comparison_with_punctuation() -> None:
    def answered(verdict: bool) -> str:
        found = parse(plan(cell("a"), op("c", "greater", "a", "q:4,000"),
                           answer={"format": "yes_no", "steps": ["c"]}), QUESTION)
        result = OperationResult("c", "greater", verdict, "bool", "", (NEW,))
        return render(found, executed(a=number("a", 1.0, "1"), c=result), SOURCES, SETTINGS).answer

    assert (answered(True), answered(False)) == ("Yes.", "No.")


def test_a_list_gives_its_items_up_to_the_most_and_how_many_more() -> None:
    found = parse({"values": "stored", "steps": [{"id": "a", "do": "field", "source": "S2", "column": "reference"},
                                                 {"id": "b", "do": "field", "source": "S2", "column": "status"},
                                                 {"id": "c", "do": "only_in_first", "args": ["a", "b"]}],
                   "answer": {"format": "list", "steps": ["c"]}}, QUESTION)
    keys = tuple(f"T{n}" for n in range(12))
    result = OperationResult("c", "only_in_first", keys, "list", "", (Cited("SRC_2", Column("reference"), "refs"),))

    assert render(found, executed(c=result), SOURCES, SETTINGS).answer == (
        "T0; T1; T2; T3; T4; T5; T6; T7; T8; T9 (+2 more)")
    settings = replace(SETTINGS, answering=replace(SETTINGS.answering, answer_max_list_items=12))
    assert render(found, executed(c=result), SOURCES, settings).answer == "; ".join(keys)


def test_a_series_or_the_cells_of_a_row_are_a_list_of_what_they_hold() -> None:
    found = parse({"values": "stored", "steps": [{"id": "a", "do": "field", "source": "S2", "column": "status"},
                                                 {"id": "b", "do": "row", "source": "S1", "sheet": "Results",
                                                  "row": "Total"}],
                   "answer": {"format": "list", "steps": ["a", "b"]}}, QUESTION)
    series = LookupResult("a", series=Series("status", ("standing", None, 3.5), Cited("SRC_2", Column("status"),
                                                                                      "status column")))
    row = LookupResult("b", (number("a", 1.0, "1", NEW).values[0], number("b", 2.0, "2", OLD).values[0]))

    rendered = render(found, executed(a=series, b=row), SOURCES, SETTINGS)

    assert rendered.answer == "standing; 3.5; 1; 2"
    assert rendered.evidence[0] == "SRC_2 | trees.csv, status column | status column"


def test_a_text_answer_is_the_text_a_note_shows() -> None:
    found = parse({"values": "stored", "steps": [{"id": "a", "do": "note", "source": "S1", "sheet": "Notes",
                                                  "note": 4}],
                   "answer": {"format": "text", "steps": ["a"]}}, QUESTION)
    note = LookupResult("a", (Value("text", "Estimated from a survey.", "Estimated from a survey.", "",
                                    Subject("SRC_1", "Notes"), Cited("SRC_1", Note("Notes", 4), "Note 4")),))

    rendered = render(found, executed(a=note), SOURCES, SETTINGS)

    assert rendered.answer == "Estimated from a survey."
    assert rendered.evidence == ("SRC_1 | water.xlsx, Notes, note 4 | Note 4",)


def test_two_answer_steps_are_given_in_order_and_an_empty_answer_is_none() -> None:
    both = render(planned({"format": "number", "steps": ["a", "c"], "decimals": 0}),
                  executed(a=number("a", 2633.0, "2,633"), c=change(-131.0)), SOURCES, SETTINGS)
    empty = parse({"values": "stored", "steps": [{"id": "a", "do": "field", "source": "S2", "column": "status"}],
                   "answer": {"format": "list", "steps": ["a"]}}, QUESTION)
    nothing = LookupResult("a", series=Series("status", (None, ""), Cited("SRC_2", Column("status"), "status")))

    assert both.answer == "2,633 GWh; -131 GWh"
    assert render(empty, executed(a=nothing), SOURCES, SETTINGS) is None


@pytest.mark.parametrize("shown, unit, text", [("12.5%", "%", "12.5%"), ("12.5", "%", "12.5%"), (" 7 ", "", "7"),
                                               ("2,633", "GWh", "2,633 GWh")])
def test_a_shown_number_gets_its_unit_unless_it_shows_it(shown: str, unit: str, text: str) -> None:
    value = Value("number", 1.0, shown, unit, Subject("SRC_1"), NEW)

    found = render(planned({"format": "number", "steps": ["a"]}, values="shown"),
                   executed(a=LookupResult("a", (value,))), SOURCES, SETTINGS)

    assert found.answer == text


def test_a_claim_taken_from_the_answer_is_cleaned_too() -> None:
    found = parse({"values": "stored", "steps": [{"id": "a", "do": "field", "source": "S2", "column": "reference"},
                                                 {"id": "c", "do": "duplicates", "args": ["a"]}],
                   "answer": {"format": "list", "steps": ["c"]}}, QUESTION)
    result = OperationResult("c", "duplicates", ("A|B",), "list", "", (Cited("SRC_2", Column("reference"), ""),))

    rendered = render(found, executed(c=result), SOURCES, SETTINGS)

    assert rendered.answer == "A|B"
    assert rendered.evidence == ("SRC_2 | trees.csv, reference column | A/B",)


@pytest.mark.parametrize("value, decimals", [(1e26, 2), (1e30, 0)])
def test_a_number_too_large_for_its_decimals_gives_no_answer(value: float, decimals: int) -> None:
    # Review round 1 (20.11.2026): decimal's quantize refuses more digits than its precision.
    assert render(planned(number_answer(decimals)), executed(c=change(value)), SOURCES, SETTINGS) is None
    assert render(planned(number_answer(decimals)), executed(c=change(1e20)), SOURCES, SETTINGS) is not None
