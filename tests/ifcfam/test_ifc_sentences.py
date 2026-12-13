"""The sentences of the facts of the IFC family (K11, 1.12.2026): each states what was computed, with its own short
words, and a conclusion stands only when the code computed it from the numbers of the same fact. Invented model."""

from dataclasses import replace
from pathlib import Path

import pytest
from ifcfixtures import recognize, setup

from genai_skopje.ifcfam.entities import _number, extract_mentions
from genai_skopje.ifcfam.facts import _name_difference
from genai_skopje.ifcfam.model import Unit

_NEUTRAL = "Tell me about this model."


def _rec(tmp_path: Path):
    _, sources, settings = setup(tmp_path)
    return recognize(tmp_path, sources, settings, _NEUTRAL)


def _facts(rec, kind: str, part: str):
    return rec.facts_for(kind, part, lambda *a, **k: None, 30)


def _sentence(rec, kind: str, part: str, name_start: str) -> str:
    [fact] = [f for f in _facts(rec, kind, part) if f.name.startswith(name_start)]
    return fact.sentence


def _space(rec, name: str):
    return next(sp for sp in rec.model.spaces.values() if sp.name == name)


def _set_cfg(rec, **changes) -> None:
    rec.settings = replace(rec.settings, answering=replace(rec.settings.answering, **changes))


# ---------------------------------------------------------------- 1. footprint

def test_charge_says_surplus_or_shortfall_from_the_computation(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    over = _sentence(rec, "plan_geometry","Charge €15 per m² on room A-1 against a €200 budget.", "charge at rate")
    assert over == ("Charge at €15 per m² for space A-1 (CLINIC ROOM): footprint 10.00 m² × €15 = €150.00; "
                    "budget €200: surplus €50.00")
    short = _sentence(rec, "plan_geometry","Charge €15 per m² on room A-1 against a €100 budget.", "charge at rate")
    assert short.endswith("budget €100: shortfall €50.00")
    exact = _sentence(rec, "plan_geometry","Charge €15 per m² on room A-1 against a €150 budget.", "charge at rate")
    assert exact.endswith("budget €150: surplus €0.00")
    none = _sentence(rec, "plan_geometry","Charge €15 per m² on room A-1.", "charge at rate")
    assert none == "Charge at €15 per m² for space A-1 (CLINIC ROOM): footprint 10.00 m² × €15 = €150.00"


def test_bounding_rectangle_sentence_gives_the_difference_and_percent(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    text = _sentence(rec, "plan_geometry","Rectangle for room A-1.", "bounding rectangle")
    assert text == ("Bounding rectangle (world X/Y) of space A-1 (CLINIC ROOM): 12.00 m²; footprint 10.00 m²; "
                    "rectangle minus footprint 2.00 m² = 20.00% of the footprint")


def test_footprint_and_label_valid_invalid_and_missing(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    valid = _sentence(rec, "plan_geometry","Area label for room A-1.", "footprint area and area label")
    assert valid == ('Footprint of space A-1 (CLINIC ROOM): 10.00 m²; area label Bldg_Room.Room_Area = "9,9": '
                     '9.90 m², footprint minus label +0.10 m²')
    invalid = _sentence(rec, "plan_geometry","Area label for room A-2.", "footprint area and area label")
    assert invalid == ('Footprint of space A-2 (EXAM ROOM): 6.00 m²; area label Bldg_Room.Room_Area = "6-0": '
                       'not a valid decimal-comma number')
    _space(rec, "A-1").psets["Bldg_Room"]["Room_Area"] = "12,5"
    assert "footprint minus label -2.50 m²" in _sentence(rec, "plan_geometry","Area label for room A-1.",
                                                         "footprint area and area label")
    del _space(rec, "A-1").psets["Bldg_Room"]["Room_Area"]
    assert _sentence(rec, "plan_geometry","Area label for room A-1.", "footprint area and area label") == (
        "Footprint of space A-1 (CLINIC ROOM): 10.00 m².")


# ---------------------------------------------------------------- 2. plan geometry: the gap

def test_separation_says_touch_only_when_the_distance_is_within_the_limit(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    apart = _facts(rec, "plan_geometry","Room A-1 and room A-2.")[0].sentence
    assert apart == "Separation of spaces A-1 and A-2 (footprints in plan): 0.25 m; footprints do not touch."
    other = _space(rec, "A-2")
    other.faces = _space(rec, "A-1").faces
    other.__dict__.pop("footprint", None)
    other.__dict__.pop("points", None)
    touching = _facts(rec, "plan_geometry","Room A-1 and room A-2.")[0].sentence
    assert touching == "Separation of spaces A-1 and A-2 (footprints in plan): 0.00 m; footprints touch or overlap."


# ---------------------------------------------------------------- 3. vertical

def test_elevation_difference_has_the_sign_of_the_subtraction(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    down = _sentence(rec, "vertical", "Elevation of RoofDeck against GroundFloor.", "elevation difference")
    assert down == ("Declared elevation of RoofDeck: 4000 millimetre = 4.00 m; of GroundFloor: 0 millimetre = "
                    "0.00 m; GroundFloor minus RoofDeck: -4.00 m.")
    up = _sentence(rec, "vertical", "GroundFloor against RoofDeck.", "elevation difference")
    assert up.endswith("RoofDeck minus GroundFloor: +4.00 m.")


def test_storey_placement_equality_only_when_it_holds(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    storey = rec.model.storey_by_name("GroundFloor")
    assert storey.parent_z == 5000.0
    part = "Placement of GroundFloor."
    text = _sentence(rec, "vertical", part, "storey elevation and world placement")
    assert text == ("Storey GroundFloor: declared elevation 0.00 m; world Z of its placement 5.00 m; world Z of the "
                    "parent placement 5.00 m; world Z minus declared elevation +5.00 m; world Z equals parent Z "
                    "plus declared elevation")
    storey.elevation = 1000.0
    off = _sentence(rec, "vertical", part, "storey elevation and world placement")
    assert off.endswith("world Z minus declared elevation +4.00 m")
    assert "equals" not in off
    storey.elevation = 9000.0
    below = _sentence(rec, "vertical", part, "storey elevation and world placement")
    assert below.endswith("world Z minus declared elevation -4.00 m")
    assert "equals" not in below
    storey.elevation = 0.0
    storey.world_z = 5004.0
    within = _sentence(rec, "vertical", part, "storey elevation and world placement")
    assert within.endswith("world Z equals parent Z plus declared elevation")
    storey.world_z = 5006.0
    outside = _sentence(rec, "vertical", part, "storey elevation and world placement")
    assert "equals" not in outside


def test_storey_without_a_parent_placement_has_no_parent_clause(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    rec.model.storey_by_name("GroundFloor").parent_z = None
    text = _sentence(rec, "vertical", "Placement of GroundFloor.", "storey elevation and world placement")
    assert text == ("Storey GroundFloor: declared elevation 0.00 m; world Z of its placement 5.00 m; world Z minus "
                    "declared elevation +5.00 m")


def test_space_z_range_and_its_storey_world_z(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    part = "Z range for room A-1."
    text = _sentence(rec, "vertical", part, "z range")
    assert text == ("Z range of space A-1 (CLINIC ROOM) body (world): min 5.00 m, max 7.80 m, height 2.80 m; min "
                    "minus its storey's world Z +0.00 m")
    rec.model.storey_by_name("GroundFloor").world_z = 6000.0
    assert _sentence(rec, "vertical", part, "z range").endswith("minus its storey's world Z -1.00 m")
    _space(rec, "A-1").storey = None
    assert _sentence(rec, "vertical", part, "z range").endswith("height 2.80 m")


# ---------------------------------------------------------------- 4. storey_areas

def test_storey_areas_lists_invalid_values_and_counts_zero(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    text = _sentence(rec, "storey_areas", "Total, GroundFloor.", "labelled area sum")
    assert text == ("Area labels Bldg_Room.Room_Area of the 3 spaces under storey GroundFloor: 2 valid "
                    '(decimal-comma), sum 21.90 m²; 1 invalid: space A-2 ("6-0")')
    _space(rec, "A-2").psets["Bldg_Room"]["Room_Area"] = "6,0"
    clean = _sentence(rec, "storey_areas", "Total, GroundFloor.", "labelled area sum")
    assert clean == ("Area labels Bldg_Room.Room_Area of the 3 spaces under storey GroundFloor: 3 valid "
                     "(decimal-comma), sum 27.90 m²; 0 invalid")


# ---------------------------------------------------------------- 5. flat_spaces

def test_flat_members_and_names_without_the_prefix(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    text = _sentence(rec, "flat_spaces", "List members of flat label S7.", "members of flat label")
    assert text == ('Spaces with Bldg_Room.Room_Suite = "S7" (3): 901, A-1, A-2')
    for index, space in enumerate(rec.model.spaces.values()):
        space.name = f"S7-{index}"
    all_named = _sentence(rec, "flat_spaces", "List members of flat label S7.", "members of flat label")
    assert all_named.endswith('names without the prefix "S7-": none')


def test_flat_sums_filtered_and_unfiltered(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    filtered = _sentence(rec, "flat_spaces", 'Flat label S7 sums for "Office".', "filtered area sum")
    assert filtered == ('Area-label sum for Bldg_Room.Room_Suite = "S7" and Pset_SpaceCommon.Category = "Office": '
                        '9.90 m² over 2 spaces (space A-1 (9.90 m²), space A-2 (no valid label)); spaces with that '
                        'flat label and another category: space 901 (LOBBY, "Circulation", 12.00 m²); sum over all '
                        '3 spaces with that flat label: 21.90 m²')
    plain = _sentence(rec, "flat_spaces", "Sum for flat label S7.", "area sum of flat label")
    assert plain == ('Area-label sum for Bldg_Room.Room_Suite = "S7": 21.90 m² over 3 spaces (901 ("12,0"), '
                     'A-1 ("9,9"), A-2 ("6-0"))')


# ---------------------------------------------------------------- 6. inventory

def test_inventory_counts_without_a_conclusion(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    facts = {f.name: f.sentence for f in _facts(rec, "inventory", "Spaces by category; distinct flat labels, counted.")}
    assert facts["space count and distinct flat label count"] == (
        'IfcSpace entities: 3; distinct non-empty values of Bldg_Room.Room_Suite: 1; spaces with no value: 0')
    assert facts["space count by category"] == ("IfcSpace entities by Pset_SpaceCommon.Category (3 total): "
                                                "Office: 2; Circulation: 1")


def test_inventory_storeys_and_contained_elements_by_type(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    text = _sentence(rec, "inventory", "Storeys with spaces, and the content of RoofDeck.", "storeys with spaces")
    assert text == ("IfcBuildingStorey entities: 3; with IfcSpace by IfcRelAggregates: 1 (GroundFloor (3)); without: "
                    "2 (Basement, RoofDeck). Storey RoofDeck: 0 spaces aggregated; 2 elements contained by "
                    "IfcRelContainedInSpatialStructure (IfcRoof: 2)")
    unnamed = _sentence(rec, "inventory", "Storeys that hold spaces, by number.", "storeys with spaces")
    assert "Storey Basement: 0 spaces aggregated; 0 elements contained by IfcRelContainedInSpatialStructure" in unnamed
    assert "Storey RoofDeck: 0 spaces aggregated; 2 elements" in unnamed


# ---------------------------------------------------------------- 7. flags

def test_category_and_property_say_same_or_different_text(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    part = "Room_Use of space A-1 beside its category."
    text = _sentence(rec, "flags", part, "category and custom property")
    assert text == ('Space A-1 (CLINIC ROOM): Pset_SpaceCommon.Category = "Office"; Bldg_Room.Room_Use = '
                    '"Consulting"; different text')
    _space(rec, "A-1").psets["Bldg_Room"]["Room_Use"] = "OFFICE"
    assert _sentence(rec, "flags", part, "category and custom property").endswith("; same text ignoring case")
    _space(rec, "A-1").psets["Bldg_Room"]["Room_Use"] = "Office"
    assert _sentence(rec, "flags", part, "category and custom property").endswith('"Office"; same text')


def test_a_named_value_counts_spaces_and_checks_the_configured_unset_list(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    part = 'Zone of room A-1: "Undefined".'
    text = _sentence(rec, "flags", part, "value of")
    assert text == ('Space A-1 (CLINIC ROOM): Bldg_Room.Room_Zone = "Undefined"; spaces with this value in '
                    'Bldg_Room.Room_Zone: 1 of 3; the value is in the configured list of values for an unset field')
    _set_cfg(rec, ifc_unset_values=("other",))
    plain = _sentence(rec, "flags", part, "value of")
    assert plain == ('Space A-1 (CLINIC ROOM): Bldg_Room.Room_Zone = "Undefined"; spaces with this value in '
                     'Bldg_Room.Room_Zone: 1 of 3')


def test_boolean_counts_true_false_and_not_set(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _sentence(rec, "flags", "Flagged ones, listed.", "boolean property counts") == (
        "Boolean Bldg_Room.Room_Heated over 3 spaces: true 3, false 0, not set 0")
    _space(rec, "A-2").psets["Bldg_Room"]["Room_Heated"] = "F"
    del _space(rec, "901").psets["Bldg_Room"]["Room_Heated"]
    assert _sentence(rec, "flags", "Flagged ones, listed.", "boolean property counts") == (
        "Boolean Bldg_Room.Room_Heated over 3 spaces: true 1, false 1, not set 1")


# ---------------------------------------------------------------- 8. requirements

def test_name_difference_lists_the_differing_characters_or_the_lengths() -> None:
    assert _name_difference("Room-Heated", "Room_Heated") == (
        'they differ at 1 place: "-" in the workbook where the model has "_"')
    assert _name_difference("A-B-C", "A_B_C") == (
        'they differ at 2 places: "-" in the workbook where the model has "_"')
    assert _name_difference("Room Heated", "RoomHeated") == "different lengths"


def test_property_name_sentence_has_the_computed_comparison(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    text = _sentence(rec, "requirements", "Exact-name join of the heated row, per workbook.",
                     "property name in workbook and in model")
    assert text == ('Property name in workbook Bldg_Room row 3: "Room-Heated"; in model set Bldg_Room: '
                    '"Room_Heated"; they differ at 1 place: "-" in the workbook where the model has "_"; equal after '
                    'removing "-", "_", spaces and dots: yes')


def test_location_and_type_sentence_and_the_file_header(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    part = "Workbook: required type and location of the area quantity."
    text = _sentence(rec, "requirements", part, "required location")
    assert text == ('Requirement for Room_Area (workbook Bldg_Room row 2): property set "Quantity set A", IFC '
                    'reference "NetFloorArea", data type "IfcAreaMeasure". In the model: 0 of 3 spaces have an '
                    'IfcElementQuantity; Room_Area is in property set "Bldg_Room" as IfcLabel; file header: '
                    'Option [Quantities export: no]')
    rec.model.description = ()
    assert not _sentence(rec, "requirements", part, "required location").endswith("no]")
    assert "file header" not in _sentence(rec, "requirements", part, "required location")


def test_example_sentence_names_the_column_and_the_model_value(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    part = "The workbook shows 15 for lobby 901."
    text = _sentence(rec, "requirements", part, "workbook example value")
    assert text == ('Workbook Bldg_Room row 2, column "Sample value": 15.0. Model: space 901 (LOBBY) has '
                    'Bldg_Room.Room_Area = "12,0", footprint 12.00 m².')


# ---------------------------------------------------------------- 9. model_info: schema and units

def test_units_sentence_gives_the_factors_of_the_model(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    part = "The units declared by the export."
    text = _sentence(rec, "model_info",part, "file version")
    assert text == ("IFC schema: IFC2X3. Length unit: millimetre (0.001 m). Area unit: square metre (1 m²). Area "
                    "values need a factor of 1; lengths need a factor of 0.001 to give metres.")
    rec.model.units["LENGTHUNIT"] = Unit("LENGTHUNIT", "metre", 1.0)
    metres = _sentence(rec, "model_info",part, "file version")
    assert "millimetre" not in metres and "0.001" not in metres
    assert "Length unit: metre (1 m)" in metres and "lengths need a factor of 1 to give metres" in metres


def test_project_label_sentence_has_no_judgement(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _sentence(rec, "model_info","Project label, please.", "project label") == (
        'IfcProject North Wing Annex: Phase = "ConceptDesign"')
    rec.model.project_phase = ""
    assert _sentence(rec, "model_info","Project label, please.", "project label") == (
        "IfcProject North Wing Annex: Phase is not set")


# ---------------------------------------------------------------- 10. model_info: energy terms

def test_energy_terms_match_whole_words_not_parts_of_words(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    plain = _facts(rec, "model_info","Energy figures, present or not.")[0].sentence
    assert plain == ("Property names in the model: 6 distinct; names that hold one of the configured energy terms: 0; "
                     "property sets of spaces: Bldg_Room, Pset_SpaceCommon")
    _set_cfg(rec, ifc_energy_terms=("energy", "kwh", "meter"))
    rec.model.property_names = (("Bldg_Room", "Energy_Rating"), ("Bldg_Room", "Perimeter"),
                                ("Bldg_Room", "AnnualKwh"), ("Bldg_Room", "Meter-Id"))
    text = _facts(rec, "model_info","Energy figures, present or not.")[0].sentence
    assert text == ("Property names in the model: 4 distinct; names that hold one of the configured energy terms: 3: "
                    "Bldg_Room.Energy_Rating, Bldg_Room.AnnualKwh, Bldg_Room.Meter-Id; property sets of spaces: "
                    "Bldg_Room, Pset_SpaceCommon")


# ---------------------------------------------------------------- the words of a quantity and of a rate

def _mentions(rec, text: str):
    return extract_mentions(text, rec.model, (), rec.rules, rec.settings.answering, None)


@pytest.mark.parametrize("text", ["Charge €5 per m2.", "Charge €5/m².", "Charge €5 per sq m.",
                                  "Charge €5 per square metre."])
def test_an_amount_before_per_and_an_area_unit_is_a_rate(tmp_path: Path, text: str) -> None:
    assert _mentions(_rec(tmp_path), text).rate == 5.0


def test_a_square_metre_written_in_either_spelling_is_a_rate_but_a_square_foot_is_not(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _mentions(rec, "Charge €5 per square meter.").rate == 5.0
    assert _mentions(rec, "Charge €5 per square foot.").rate is None
    assert _mentions(rec, "Charge €5 per square.").rate is None


@pytest.mark.parametrize(("text", "expected"), [("1,200", 1200.0), ("12,500", 12500.0), ("1,200.50", 1200.5),
                                                ("1.200,50", 1200.5), ("12,5", 12.5), ("7.25", 7.25), ("7", 7.0),
                                                ("1,200,000", 1200000.0), ("0.500", 0.5), ("1.2.5", 12.5)])
def test_an_amount_reads_a_group_of_three_digits_as_thousands_and_any_other_mark_as_decimal(
        text: str, expected: float) -> None:
    assert _number(text) == expected


def test_a_rate_with_a_decimal_comma_and_a_budget_with_a_thousands_comma(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _mentions(rec, "Charge €2,5 per m² on room A-1.").rate == 2.5
    mentions = _mentions(rec, "Charge €15 per m² on room A-1 against a €1,200 budget.")
    assert (mentions.rate, mentions.budget) == (15.0, 1200.0)
    under = _sentence(rec, "plan_geometry", "Charge €15 per m² on room A-1 against a €1,200 budget.", "charge at rate")
    assert under.endswith("surplus €1050.00")
    over = _sentence(rec, "plan_geometry", "Charge €200 per m² on room A-1 against a €1,200 budget.", "charge at rate")
    assert over.endswith("shortfall €800.00")


def test_a_budget_word_is_a_whole_word(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _mentions(rec, "Charge €15 per m² on room A-1 with a €200 cap.").budget == 200.0
    assert _mentions(rec, "Charge €15 per m² on room A-1 with two €200 limits.").budget == 200.0
    assert _mentions(rec, "Charge €15 per m² on room A-1 with a €200 capacity.").budget is None
    assert _mentions(rec, "Charge €15 per m² on room A-1 within the coverage of €200.").budget is None


def test_the_headers_and_the_option_words_are_settings(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    part = "Workbook: required type and location of the area quantity."
    _set_cfg(rec, ifc_quantity_option_words=("no such words",), ifc_pset_headers=("no such header",),
             ifc_ref_headers=("no such header",), ifc_type_headers=("no such header",))
    text = _sentence(rec, "requirements", part, "required location")
    assert text.startswith('Requirement for Room_Area (workbook Bldg_Room row 2): property set "", IFC reference "", '
                           'data type "".')
    assert "file header" not in text
    named = "The workbook gives an example for lobby 901."
    assert [f for f in _facts(rec, "requirements", named) if f.name.startswith("workbook example")]
    _set_cfg(rec, ifc_example_headers=("no such header",))
    assert [f for f in _facts(rec, "requirements", named) if f.name.startswith("workbook example")] == []


@pytest.mark.parametrize("text", ["Charge €5 percent.", "Charge €5 per day.", "Charge €5 per.",
                                  "Charge €5 a month."])
def test_an_amount_not_followed_by_a_rate_and_an_area_unit_is_not_a_rate(tmp_path: Path, text: str) -> None:
    assert _mentions(_rec(tmp_path), text).rate is None


def test_room_and_space_in_the_plural_come_before_a_bare_number_but_hall_does_not(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    eid = next(e for e, s in rec.model.spaces.items() if s.name == "901")
    assert _mentions(rec, "Check rooms 901.").spaces == (eid,)
    assert _mentions(rec, "Check spaces 901.").spaces == (eid,)
    assert _mentions(rec, "Check room 901.").spaces == (eid,)
    assert _mentions(rec, "Check hall 901.").spaces == ()
