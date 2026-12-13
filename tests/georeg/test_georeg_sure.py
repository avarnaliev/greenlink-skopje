"""The kinds the program is sure of for a part: entities and general words of the quantity asked decide, never a word
that belongs to one phrasing. The reading-guide kind is last whenever the extract has a guide."""

from pathlib import Path

import pytest

from genai_skopje.georeg.provider import GeoregProvider
from georeg.georegfixtures import IDS, extract_sources, question, settings

A = IDS[0]


def make(tmp_path: Path, text: str = f"Questions about {A}.", **parts):
    sources = extract_sources(tmp_path, **parts)
    return GeoregProvider().recognize(question(sources, text), sources, tmp_path, [], settings(family_georeg=True))


@pytest.fixture
def rec(tmp_path: Path):
    """An extract without a guide, so the kinds are the data kinds alone."""
    return make(tmp_path, guide=False)


@pytest.mark.parametrize("part, expected", [
    (f"Report the longitude and latitude stored for {A}.", ["building"]),
    ("How many records does the file hold, and are any ids present twice?", ["extract"]),
    (f"List the address links of {A}.", ["addresses"]),
    ("Which building carries 12 Rue des Ormes?", ["addresses"]),
    ("How many postal codes appear across the extract?", ["extract"]),
    (f"Which external reference ids does {A} have?", ["building"]),
    ("How many buildings have an entry from TopoAlpha?", ["extract"]),
    (f"Which parcels cover {A}?", ["parcels"]),
    ("What is the budget at €50 per building?", ["rates"]),
    ("Estimate the output in kWh.", ["rates"]),
    ("Which pair stays at most 200 square metres?", ["selection", "footprint"]),
    ("What is the gap between the two geometries?", ["distances"]),
    ("Which marker is the closest to the first one?", ["distances"]),
    (f"What is the area of the polygon of {A}?", ["footprint"]),
    ("What is the mean area of all polygons?", ["footprint"]),
    ("Hello there.", []),
])
def test_the_kind_of_a_representative_part(rec, part: str, expected: list[str]) -> None:
    assert rec.sure_kinds(part) == expected


@pytest.mark.parametrize("part", [
    "Flatten and explode it.", "What is the cost of postage?", "Is the download complete?",
    "Shortlist the buildings that satisfy the criteria.", "Does the status field tell us who the owner is?",
    "Which sample was taken, and what is the scope?", "Give me the price list.", "What does the solar panel cost?",
])
def test_words_of_one_phrasing_choose_no_kind(rec, part: str) -> None:
    assert rec.sure_kinds(part) == []


def test_a_value_or_a_file_word_of_the_collection_record_chooses_the_extract_kind(rec) -> None:
    assert rec.sure_kinds("Is the set complete for Testville?") == ["extract"]
    assert rec.sure_kinds("What does the collection say?") == ["extract"]


def test_a_marker_alone_is_no_distance_cue_and_coordinates_make_a_building(rec) -> None:
    assert rec.sure_kinds(f"What are the coordinates of the marker of {A}?") == ["building"]
    assert rec.sure_kinds(f"Where is the marker of {A}?") == []
    assert rec.sure_kinds(f"What are the longitude and the distance to the closest marker of {A}?") == [
        "building", "distances"]
    assert rec.sure_kinds(f"How many metres lie between {A} and the next one?") == ["distances"]


def test_two_list_field_names_make_a_building_or_the_extract(rec) -> None:
    assert rec.sure_kinds(f"The addresses and ext_ids of {A}.") == ["building", "addresses"]
    assert rec.sure_kinds("The addresses and ext_ids over the whole extract.") == ["extract"]


def test_a_money_amount_makes_rates_and_two_comparators_a_selection(rec) -> None:
    assert rec.sure_kinds("Five euros for each building?") == ["rates"]
    assert rec.sure_kinds("Pay €5 for each building.") == ["rates"]
    assert rec.sure_kinds("Buildings with more than 3 links and under 90 m².")[0] == "selection"
    assert rec.sure_kinds("Buildings with more than 3 links.") == ["extract"]


def test_a_follow_up_part_takes_the_data_kinds_of_the_nearest_earlier_part_that_has_some(tmp_path: Path) -> None:
    text = f"Which marker is the closest to {A}? What are the address links of {A}? How many do those give?"
    found = make(tmp_path, text, guide=False)
    assert found.sure_kinds("How many do those give?") == ["addresses"]
    assert found.sure_kinds(f"Which marker is the closest to {A}?") == ["distances"]
    assert make(tmp_path, "How many do those give?", guide=False).sure_kinds("How many do those give?") == []


def test_the_building_of_the_question_serves_a_part_that_refers_back_to_it(rec) -> None:
    assert rec.sure_kinds("What are its parcels?") == ["parcels"]
    assert rec.sure_kinds("What are the external references of its neighbours?") == ["building"]
    assert rec.sure_kinds("How many buildings have an external reference?") == ["extract"]


def test_the_guide_kind_is_last_for_every_part_and_alone_for_a_part_without_a_data_kind(tmp_path: Path) -> None:
    found = make(tmp_path)
    assert found.sure_kinds(f"Which parcels cover {A}?") == ["parcels", "guide_notes"]
    assert found.sure_kinds(f"Which parcels and address links does {A} have, and can they be merged?") == [
        "parcels", "building", "addresses", "guide_notes"]
    assert found.sure_kinds("Does the status field tell us who the owner is?") == ["guide_notes"]
    assert found.sure_kinds("Hello there.") == ["guide_notes"]


def test_guide_leads_parcels_on_yes_no_interpretation_questions_without_parcel_data_cues(tmp_path: Path) -> None:
    found = make(tmp_path)
    assert found.sure_kinds(f"Can tenure of {A} be inferred via cadastral links?") == ["guide_notes", "parcels"]
    assert found.sure_kinds("Could this count reflect zoning status on a cadastral plot?") == [
        "guide_notes", "parcels"]
    assert found.sure_kinds("Does that number confirm tax liability for a plot?") == [
        "guide_notes", "parcels"]
    assert found.sure_kinds(f"Is the plot count for {A} higher than that of another record?") == [
        "parcels", "guide_notes"]
    assert found.sure_kinds(f"How many plots belong to {A}?") == ["parcels", "guide_notes"]
    assert found.sure_kinds(f"Does parcel PLOT-A cover {A}?") == ["parcels", "guide_notes"]
