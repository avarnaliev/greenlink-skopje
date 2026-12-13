"""parse_plan against the catalogues of the question's sources (#678 plan, 19.11.2026): a lookup names a source by
its alias or file, of the kind its lookup reads, and a sheet the workbook has. Invented catalogues only."""

import pytest

from genai_skopje.tools.contract import CellLookup, NoteLookup, SheetCatalogue, SourceCatalogue
from toolsfixtures import CATALOGUES, cell, errors, field, parse, plan


@pytest.mark.parametrize("source", ["S1", "s1", " S1 ", "water.xlsx", "WATER.XLSX"])
def test_a_source_by_its_alias_or_file(source: str) -> None:
    assert parse(plan(cell("a", source=source))).steps[0].source == "S1"


def test_an_unknown_source_gets_the_closest_aliases_and_files() -> None:
    found = parse(plan(cell("a", source="S9")))

    assert [(error.kind, error.position, error.field) for error in found] == [("unknown_source", 1, "source")]
    assert found[0].wanted == "S9"
    assert set(found[0].closest) <= {"S1", "S2", "S3", "S4", "S5", "water.xlsx", "trees.csv", "zones.geojson",
                                     "plan.md", "scan.pdf"}
    assert "S1" in found[0].closest


def test_a_file_two_sources_share_is_ambiguous() -> None:
    catalogues = CATALOGUES | {"S6": SourceCatalogue("S6", "SRC_6", "Water.xlsx", "workbook",
                                                     sheets=CATALOGUES["S1"].sheets)}

    found = parse(plan(cell("a", source="water.xlsx")), catalogues=catalogues)

    assert [(error.kind, error.closest) for error in found] == [("ambiguous", ("S1", "S6"))]
    assert parse(plan(cell("a", source="S6")), catalogues=catalogues).steps[0].source == "S6"


@pytest.mark.parametrize(("step", "closest"), [
    (cell("a", source="S2"), ("S1",)),
    (cell("a", source="S4"), ("S1",)),
    (cell("a", source="S5"), ("S1",)),
    (field("f", source="S1"), ("S2", "S3")),
    (field("f", source="S4"), ("S2", "S3")),
])
def test_a_lookup_reads_a_source_of_its_kind(step: dict, closest: tuple) -> None:
    found = parse(plan(step, answer={"format": "list", "steps": [step["id"]]}))

    assert [(error.kind, error.position, error.field) for error in found] == [("wrong_source_kind", 1, "source")]
    assert set(found[0].closest) == set(closest)


@pytest.mark.parametrize(("sheet", "name"), [("Results", "Results"), ("results", "Results"),
                                             ("  RESULTS ", "Results"), ("Data|2024", "Data 2024"),
                                             ("data   2024", "Data 2024")])
def test_a_sheet_by_its_name_as_compared(sheet: str, name: str) -> None:
    assert parse(plan(cell("a", sheet=sheet))).steps[0] == CellLookup("a", "S1", name, "Total", "2032")


def test_a_note_names_a_sheet_of_its_workbook() -> None:
    note = {"id": "n", "do": "note", "source": "S1", "sheet": "notes", "note": 2}

    assert parse(plan(note, answer={"format": "text", "steps": ["n"]})).steps == (NoteLookup("n", "S1", "Notes", 2),)


def test_an_unknown_sheet_gets_the_closest_sheets() -> None:
    found = parse(plan(cell("a", sheet="Resluts")))

    assert [(error.kind, error.position, error.field) for error in found] == [("unknown_sheet", 1, "sheet")]
    assert found[0].closest == ("Results", "Notes", "Data 2024")


def test_two_sheets_of_the_same_name_as_compared_are_ambiguous() -> None:
    workbook = CATALOGUES["S1"]
    twice = SourceCatalogue("S1", "SRC_1", "water.xlsx", "workbook",
                            sheets=workbook.sheets + (SheetCatalogue("RESULTS", "", 1, ()),))

    found = parse(plan(cell("a")), catalogues=CATALOGUES | {"S1": twice})

    assert [(error.kind, error.field, error.closest) for error in found] == [
        ("ambiguous", "sheet", ("Results", "RESULTS"))]


def test_a_bad_source_leaves_the_sheet_unchecked() -> None:
    assert errors(plan(cell("a", source="S9", sheet="Nowhere"))) == [("unknown_source", 1, "source")]


def test_every_lookup_of_a_plan_is_checked() -> None:
    data = plan(cell("a", source="S9"), cell("b", sheet="Nowhere"), field("f", source="S1"),
                answer={"format": "number", "steps": ["a"]})

    assert errors(data) == [("unknown_source", 1, "source"), ("unknown_sheet", 2, "sheet"),
                            ("wrong_source_kind", 3, "source")]
