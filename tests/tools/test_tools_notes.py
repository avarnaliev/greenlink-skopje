"""The notes and markers of a workbook's catalogue (review round 1 of 19.11.2026, approved by the owner): the model
finds a note's number by the start of its text, and sees the markers its sheets use. Invented values only."""

from dataclasses import replace

import pytest

from genai_skopje.tools.config import load_tool_settings
from genai_skopje.tools.contract import NoteEntry, SheetCatalogue, SourceCatalogue, note_entry

SETTINGS = load_tool_settings()
RESULTS = SheetCatalogue("Results", "", 3, (), markers=("[z]", "[x]"))
NOTES = SheetCatalogue("Notes", "", 4, ())


def workbook(**changes: object) -> SourceCatalogue:
    return SourceCatalogue("S1", "SRC_1", "bus.ods", "workbook", sheets=(RESULTS, NOTES), **changes)


def test_a_workbook_lists_its_notes_and_markers() -> None:
    catalogue = workbook(notes_sheet="Notes", notes=(NoteEntry(1, "[z] not applicable"), NoteEntry(4, "Estimates")))

    assert [note.number for note in catalogue.notes] == [1, 4]
    assert catalogue.sheets[0].markers == ("[z]", "[x]")


@pytest.mark.parametrize("number", [0, -1, True, "4", 1.0])
def test_a_note_number_is_a_whole_number_from_1(number: object) -> None:
    with pytest.raises(ValueError, match="note number"):
        NoteEntry(number, "text")


def test_a_note_text_is_text() -> None:
    with pytest.raises(ValueError, match="note text"):
        NoteEntry(1, None)


@pytest.mark.parametrize("changes", [
    {"notes": (NoteEntry(1, "x"),)},
    {"notes_sheet": "Nowhere", "notes": (NoteEntry(1, "x"),)},
    {"notes_sheet": "Notes", "notes": (NoteEntry(1, "x"), NoteEntry(1, "y"))},
])
def test_notes_name_a_sheet_of_the_workbook_once_each(changes: dict) -> None:
    with pytest.raises(ValueError, match="note"):
        workbook(**changes)


def test_a_notes_sheet_without_notes_is_allowed() -> None:
    assert workbook(notes_sheet="Notes").notes == ()


def test_only_a_workbook_has_notes() -> None:
    with pytest.raises(ValueError, match="note"):
        SourceCatalogue("S2", "SRC_2", "plan.md", "text", notes_sheet="Notes")


@pytest.mark.parametrize("markers", [["[z]"], ("[z]", 3)])
def test_markers_are_a_tuple_of_texts(markers: object) -> None:
    with pytest.raises(ValueError, match="markers"):
        SheetCatalogue("Results", "", 3, (), markers=markers)


def test_a_note_entry_keeps_the_start_of_its_text() -> None:
    short = replace(SETTINGS, catalogue_note_chars=10)

    assert note_entry(4, "  Estimated\n from   a  survey ", short) == NoteEntry(4, "Estimated…")
    assert note_entry(4, "x" * 10, short) == NoteEntry(4, "x" * 10)
    assert note_entry(4, "x" * 11, short) == NoteEntry(4, "x" * 9 + "…")
    assert note_entry(1, "[z] = not applicable", SETTINGS).text == "[z] = not applicable"
