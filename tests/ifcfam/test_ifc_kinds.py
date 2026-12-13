"""The choice of the kind of facts of the IFC family by entities and general words, and the order of the facts in a
kind (K11, 1.12.2026), on the invented model of ifcfixtures."""

from pathlib import Path

import pytest
from ifcfixtures import recognize, setup

from genai_skopje.ifcfam.menu import has_word, part_words

_NEUTRAL = "Tell me about this model."


def _kinds(tmp_path: Path, part: str, question: str = _NEUTRAL, with_book: bool = True) -> list[str]:
    _, sources, settings = setup(tmp_path)
    return recognize(tmp_path, sources, settings, question, with_book).sure_kinds(part)


def _names(tmp_path: Path, kind: str, part: str, question: str = _NEUTRAL) -> list[str]:
    _, sources, settings = setup(tmp_path)
    rec = recognize(tmp_path, sources, settings, question)
    return [fact.name for fact in rec.facts_for(kind, part, lambda *a, **k: None, 8)]


# ---------------------------------------------------------------- the whole-word match

def test_has_word_matches_whole_words_and_runs() -> None:
    assert has_word(["number", "of", "room"], ["number of"])
    assert not has_word(["of", "number"], ["number of"])
    assert not has_word(["counter"], ["count"])
    assert not has_word(["perimeter"], ["meter"])
    assert not has_word([], ["count"])
    assert not has_word(["count"], [""])


def test_part_words_split_on_marks_and_cut_plurals(tmp_path: Path) -> None:
    _, _, settings = setup(tmp_path)
    cfg = settings.answering
    assert part_words("Sums of the Flat-label, units; A_1 gaps. glass", cfg) == [
        "sum", "of", "the", "flat", "label", "unit", "a", "1", "gap", "glass"]


# ---------------------------------------------------------------- one test per rule

def test_workbook_word_with_a_book_gives_requirements(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Name the sheet that holds the fields.") == ["requirements"]
    assert _kinds(tmp_path, "Name the sheet that holds the fields.", with_book=False) == []


def test_energy_word_gives_model_info(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Yearly consumption: given or absent?") == ["model_info"]


def test_two_spaces_give_plan_geometry(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Room A-1 and room A-2 sit side by side.") == ["plan_geometry"]


def test_two_storeys_give_vertical(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Basement and RoofDeck, please.") == ["vertical"]


def test_a_flat_gives_flat_spaces(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "List members of flat label S7.") == ["flat_spaces"]


def test_storey_and_sum_word_give_storey_areas(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Sum for Basement.") == ["storey_areas"]
    assert _kinds(tmp_path, "Totals for Basement, listed.") == ["storey_areas"]


def test_storey_and_space_or_height_word_give_vertical(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Room A-1 on GroundFloor, yes or no.") == ["vertical"]
    assert _kinds(tmp_path, "Level of GroundFloor.") == ["vertical"]


def test_space_and_rate_give_plan_geometry(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Charge €20 per m² on room A-1.") == ["plan_geometry"]


def test_space_and_height_word_give_vertical(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Height of room A-1 above ground.") == ["vertical"]


def test_space_and_geometry_word_give_plan_geometry(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Area of room A-1.") == ["plan_geometry"]


def test_space_and_property_or_quoted_value_give_flags(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Room A-1: Room_Use content.") == ["flags"]
    assert _kinds(tmp_path, 'Room A-1 and the value "Undefined".') == ["flags"]


def test_storey_and_count_word_give_inventory(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Number of items on GroundFloor.") == ["inventory"]


def test_a_part_without_entities_takes_flags_and_inventory_by_words(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Flagged ones, listed.") == ["flags"]
    assert _kinds(tmp_path, "Give a count of everything.") == ["inventory"]
    assert _kinds(tmp_path, "Count the flagged ones.") == ["flags", "inventory"]


def test_a_part_without_entities_and_a_file_word_gives_model_info(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Contents declared by the export.") == ["model_info"]


def test_at_most_two_kinds_in_the_order_of_the_rules(tmp_path: Path) -> None:
    part = "Sheet and energy figure for room A-1 and room A-2."
    assert _kinds(tmp_path, part) == ["requirements", "model_info"]


def test_one_merged_kind_answers_parts_of_two_shapes(tmp_path: Path) -> None:
    """A merged kind serves both of its old purposes: no kind is only for one shape of part."""
    assert _kinds(tmp_path, "Footprint of room A-1.") == ["plan_geometry"]
    assert _kinds(tmp_path, "How far apart are room A-1 and room A-2?") == ["plan_geometry"]
    assert _kinds(tmp_path, "Energy use recorded anywhere?") == ["model_info"]
    assert _kinds(tmp_path, "What the export declares about itself.") == ["model_info"]


# ---------------------------------------------------------------- the part leans on the question

def test_a_part_without_a_kind_takes_the_words_of_the_question(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "And the rest?", "Count the rooms flagged in the model.") == ["flags", "inventory"]


def test_a_part_and_question_without_words_give_nothing(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Why?") == []


def test_a_part_with_entities_only_gives_nothing(tmp_path: Path) -> None:
    assert _kinds(tmp_path, "Tell me about room A-1.") == []


# ---------------------------------------------------------------- a word inside a longer word does not count

@pytest.mark.parametrize("part", [
    "The counter is a hard thing.",
    "A sumptuous hall.",
    "Is room A-1 underground?",
    "Perimeter of room A-1.",
    "Footprinting is not a word here.",
])
def test_a_longer_word_that_holds_a_general_word_gives_nothing(tmp_path: Path, part: str) -> None:
    assert _kinds(tmp_path, part) == []


# ---------------------------------------------------------------- the order of the facts in a kind

def test_facts_come_first_that_share_more_words_with_the_part(tmp_path: Path) -> None:
    label_first = _names(tmp_path, "plan_geometry", "Area label of room A-1, compared.")
    assert label_first[0] == "footprint area and area label of A-1"
    rectangle_first = _names(tmp_path, "plan_geometry", "Rectangle of room A-1, bigger or not.")
    assert rectangle_first[0] == "bounding rectangle area of A-1"


def test_a_tie_keeps_the_natural_order(tmp_path: Path) -> None:
    assert _names(tmp_path, "plan_geometry", "Tell me about room A-1.") == ["bounding rectangle area of A-1"]
    assert _names(tmp_path, "model_info", "Tell me about this model.")[0] == "project label"


def test_with_a_rate_the_charge_comes_first(tmp_path: Path) -> None:
    names = _names(tmp_path, "plan_geometry", "Charge €20 per m² on room A-1, with the area label alongside.")
    assert names[0] == "charge at rate for A-1"


def test_with_two_spaces_the_gap_comes_first(tmp_path: Path) -> None:
    names = _names(tmp_path, "plan_geometry", "Area label of room A-1 and room A-2, in plan.")
    assert names[0] == "separation of A-1 and A-2"
    assert "footprint area and area label of A-1" in names


def test_with_one_space_there_is_no_gap(tmp_path: Path) -> None:
    names = _names(tmp_path, "plan_geometry", "Area label of room A-1, in plan.")
    assert not [name for name in names if name.startswith("separation")]


def test_with_an_energy_word_the_energy_terms_come_first(tmp_path: Path) -> None:
    names = _names(tmp_path, "model_info", "Units and yearly consumption, if given.")
    assert names[0] == "energy data in property names"


def test_without_an_energy_word_the_shared_words_decide(tmp_path: Path) -> None:
    names = _names(tmp_path, "model_info", "The units this file declares.")
    assert names[0] == "file version and units of length and area"
    assert "energy data in property names" not in names


def test_with_a_category_the_filtered_sum_comes_first(tmp_path: Path) -> None:
    names = _names(tmp_path, "flat_spaces", 'Flat label S7 sums for "Office".')
    assert names[0] == "filtered area sum of flat label S7"
    assert "members of flat label S7" in names


def test_with_two_storeys_the_difference_comes_first_then_the_order_of_the_part(tmp_path: Path) -> None:
    names = _names(tmp_path, "vertical", "Room A-1 set against Basement and RoofDeck.")
    assert names[0].startswith("elevation difference")
    assert names[1:] == ["z range of A-1", "storey elevation and world placement of Basement",
                         "storey elevation and world placement of RoofDeck"]


def test_a_number_that_is_a_workbook_value_puts_the_example_first(tmp_path: Path) -> None:
    names = _names(tmp_path, "requirements", "Workbook entry 15 against the recorded value of lobby 901.")
    assert names[0] == "workbook example value and recorded value of 901"
    other = _names(tmp_path, "requirements", "Workbook entry for lobby 901.")
    assert other[0] != "workbook example value and recorded value of 901"
