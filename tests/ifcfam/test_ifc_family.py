"""Synthetic tests for the IFC family (K11, 1.12.2026) using invented building data and workbook."""

from dataclasses import replace
from pathlib import Path

from ifcfixtures import ask as _ask, setup as _setup

from genai_skopje.answering.config import families_on, load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.ifcfam.provider import IfcProvider


def test_footprint_bbox_budget_and_label(tmp_path: Path) -> None:
    data_dir, sources, settings = _setup(tmp_path)
    # Budget charge: 10.00 m2 * €15/m2 = €150.00 <= €200
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Charge the footprint of room A-1 at €15 per m² against a €200 budget.")
    assert "plan_geometry" in kinds
    assert "10.00" in facts[0].sentence and "150.00" in facts[0].sentence and "surplus €50.00" in facts[0].sentence

    # Bounding rectangle: 12.00 m2 vs 10.00 m2 -> +20.00%
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Set the bounding rectangle of room A-1 beside its footprint.")
    assert "plan_geometry" in kinds
    assert "12.00" in facts[0].sentence and "20.00%" in facts[0].sentence

    # Invalid label on A-2 ('6-0') vs footprint 6.00 m2
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Room A-2 carries an area label '6-0'; show its footprint next to it.")
    assert "plan_geometry" in kinds
    assert "6.00" in facts[0].sentence and "6-0" in facts[0].sentence and "not a valid" in facts[0].sentence


def test_separation_and_vertical(tmp_path: Path) -> None:
    data_dir, sources, settings = _setup(tmp_path)
    res = _ask(data_dir, sources, settings,
               "Room A-1 beside room A-2: do the two touch? Give the gap. Would that gap tell anything about a corridor?")
    assert "plan_geometry" in res[0][0]
    # Only the computed distance is stated, with no reading of it.
    assert res[0][1][0].sentence == "Separation of spaces A-1 and A-2 (footprints in plan): 0.25 m; footprints do not touch."

    # Vertical span of A-1: site offset +5.00 m -> Z 5.00..7.80 m, span 2.80 m
    [(kinds, facts)] = _ask(data_dir, sources, settings, "Room A-1: lowest and highest Z, plus its height.")
    assert "vertical" in kinds
    assert "5.00" in facts[0].sentence and "7.80" in facts[0].sentence and "2.80" in facts[0].sentence

    # Elevation difference: RoofDeck (4.00 m) and GroundFloor (0.00 m) = 4.00 m
    [(kinds, facts)] = _ask(data_dir, sources, settings, "RoofDeck relative to GroundFloor: elevation gap in metres.")
    assert "vertical" in kinds
    assert "4.00" in facts[0].sentence

    # Declared elevation 0 against world Z = 5.00 m: only the numbers are given
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "GroundFloor is declared at elevation 0, yet room A-1 begins at Z=5.00 m: a unit mix-up?")
    assert "vertical" in kinds
    assert "+5.00 m" in facts[0].sentence and facts[0].sentence.endswith("world Z equals parent Z plus declared elevation")


def test_storey_areas_and_flat_spaces(tmp_path: Path) -> None:
    data_dir, sources, settings = _setup(tmp_path)
    # GroundFloor valid labels: 9,9 + 12,0 = 21.90 m2; invalid: A-2 ('6-0')
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Total of the labelled areas under GroundFloor; name every entry that is not valid.")
    assert "storey_areas" in kinds
    assert "21.90" in facts[0].sentence and "A-2" in facts[0].sentence and "6-0" in facts[0].sentence

    # Flat label S7 filtered by Office: A-1 (9,9), A-2 (invalid) -> 9.90 m2; unfiltered includes 901 (12,0) -> 21.90 m2
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            'Flat label S7, category "Office": the labelled-area total, and the total without that filter.')
    assert "flat_spaces" in kinds
    assert "9.90" in facts[0].sentence and "901" in facts[0].sentence and "21.90" in facts[0].sentence


def test_inventory_flags_requirements_schema_and_limits(tmp_path: Path) -> None:
    data_dir, sources, settings = _setup(tmp_path)
    # Inventory: 3 spaces, 1 distinct flat label (S7)
    [(kinds, facts)] = _ask(data_dir, sources, settings, "Count the IfcSpace items and the distinct flat labels.")
    assert "inventory" in kinds
    assert "IfcSpace entities: 3" in facts[0].sentence and "Room_Suite: 1;" in facts[0].sentence

    # Storeys with spaces (1 of 3) + RoofDeck contains 2 IfcRoof
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Number of storeys that hold spaces; list what RoofDeck contains.")
    assert "inventory" in kinds
    joined = " ".join(f.sentence for f in facts)
    assert "with IfcSpace by IfcRelAggregates: 1" in joined and "IfcRoof: 2" in joined

    # Flags: heated boolean over the spaces
    [(kinds, facts)] = _ask(data_dir, sources, settings, "Heated flag: tally the true, false and unset spaces.")
    assert "flags" in kinds and "true 3, false 0, not set 0" in facts[0].sentence

    [(kinds, facts)] = _ask(data_dir, sources, settings, 'The zone of room A-1 reads "Undefined"; show how that value is used.')
    assert "flags" in kinds and "Undefined" in facts[0].sentence and "unset field" in facts[0].sentence

    [(kinds, facts), (kinds2, facts2)] = _ask(
        data_dir, sources, settings,
        "Does the Room_Use of space A-1 match the standard category? Could the importer fold one into the other?")
    assert "flags" in kinds and "Office" in facts[0].sentence and "Consulting" in facts[0].sentence
    assert "flags" in kinds2 and "different text" in facts2[0].sentence

    # Requirements: name mismatch (Room-Heated vs Room_Heated), NetFloorArea, example 15.0 vs lobby 901
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Would an exact-name join tie the heated row of the workbook to the model?")
    assert "requirements" in kinds and "Room-Heated" in facts[0].sentence and "Room_Heated" in facts[0].sentence

    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Workbook: required type and location of the area quantity, against what the model stores.")
    assert "requirements" in kinds and "NetFloorArea" in facts[0].sentence and "IfcLabel" in facts[0].sentence

    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "The workbook shows 15 for lobby 901. Is that the recorded figure?")
    assert "requirements" in kinds and "15.0" in facts[0].sentence and "12,0" in facts[0].sentence

    # Schema & units + phase
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Which schema does the export use, and in which units of length and area?")
    assert "model_info" in kinds and "IFC2X3" in facts[0].sentence and "millimetre" in facts[0].sentence and "square metre" in facts[0].sentence

    [(kinds, facts), (kinds2, facts2)] = _ask(
        data_dir, sources, settings,
        "Does the export stand for the built state? Which project phase is named?")
    assert "model_info" in kinds
    assert "model_info" in kinds2 and "ConceptDesign" in facts2[0].sentence

    # Source limits: kWh and a rating
    [(kinds, facts)] = _ask(data_dir, sources, settings,
                            "Is annual kWh use or an efficiency class recorded in the model?")
    assert "model_info" in kinds and "energy terms: 0" in facts[0].sentence


def test_off_preserves_run_hash_and_disables_provider() -> None:
    base = load_run_settings()
    assert base.answering.family_ifc is False
    assert IfcProvider().enabled(base.answering) is False
    assert families_on(base.answering) is False

    prompts = load_prompts()
    h_default = base.run_hash(prompts.hashes)
    tweaked = replace(base, answering=replace(base.answering, ifc_max_list_items=99))
    assert tweaked.run_hash(prompts.hashes) == h_default
