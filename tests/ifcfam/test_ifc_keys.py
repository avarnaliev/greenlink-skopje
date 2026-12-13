"""The key values of the facts of the IFC family (K11, 1.12.2026): the values an answer to a part needs, written as in the
sentence. Invented model."""

from pathlib import Path

import pytest
from ifcfixtures import recognize, setup

from genai_skopje.ifcfam.facts import _fact, _key

_NEUTRAL = "Tell me about this model."

_CHARGE = "Charge €15 per m² on room A-1 against a €200 budget."
_PARTS = (
    ("plan_geometry", _CHARGE),
    ("plan_geometry", "Charge €15 per m² on room A-1."),
    ("plan_geometry", "Rectangle for room A-1."),
    ("plan_geometry", "Area label for room A-1."),
    ("plan_geometry", "Area label for room A-2."),
    ("plan_geometry", "Room A-1 and room A-2."),
    ("vertical", "Elevation of RoofDeck against GroundFloor."),
    ("vertical", "Placement of GroundFloor."),
    ("vertical", "Z range for room A-1."),
    ("storey_areas", "Total, GroundFloor."),
    ("flat_spaces", "List members of flat label S7."),
    ("flat_spaces", 'Flat label S7 sums for "Office".'),
    ("flat_spaces", "Sum for flat label S7."),
    ("inventory", "Spaces by category; distinct flat labels, counted."),
    ("inventory", "Storeys with spaces, and the content of RoofDeck."),
    ("flags", "Room_Use of space A-1 beside its category."),
    ("flags", 'Zone of room A-1: "Undefined".'),
    ("flags", "Flagged ones, listed."),
    ("requirements", "Exact-name join of the heated row, per workbook."),
    ("requirements", "Workbook: required type and location of the area quantity."),
    ("requirements", "The workbook shows 15 for lobby 901."),
    ("model_info", "The units declared by the export."),
    ("model_info", "Project label, please."),
    ("model_info", "Energy figures, present or not."),
)


def _rec(tmp_path: Path):
    _, sources, settings = setup(tmp_path)
    return recognize(tmp_path, sources, settings, _NEUTRAL)


def _facts(rec, kind: str, part: str):
    return rec.facts_for(kind, part, lambda *a, **k: None, 30)


def _keys(rec, kind: str, part: str, name_start: str) -> tuple[str, ...]:
    [fact] = [f for f in _facts(rec, kind, part) if f.name.startswith(name_start)]
    assert all(key in fact.sentence for key in fact.keys)
    return fact.keys


def _space(rec, name: str):
    return next(sp for sp in rec.model.spaces.values() if sp.name == name)


# ---------------------------------------------------------------- the helpers

def test_keys_drop_empty_and_repeated_values_and_stop_at_four() -> None:
    fact = _fact("t", "n", "s", keys=("a", "", "b", "a", "c", "d", "e"))
    assert fact.keys == ("a", "b", "c", "d")
    assert _fact("t", "n", "s").keys == ()


def test_a_missing_value_is_no_key() -> None:
    assert (_key(None), _key("9,9"), _key(5)) == ("", "9,9", "5")


# ---------------------------------------------------------------- 1. plan geometry

def test_charge_keys_are_the_amount_the_footprint_and_the_remainder(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _keys(rec, "plan_geometry", _CHARGE, "charge at rate") == ("€150.00", "10.00", "€50.00")
    assert _keys(rec, "plan_geometry", "Charge €15 per m² on room A-1 against a €100 budget.",
                 "charge at rate") == ("€150.00", "10.00", "€50.00")
    assert _keys(rec, "plan_geometry", "Charge €15 per m² on room A-1.", "charge at rate") == ("€150.00", "10.00")


def test_rectangle_keys_are_the_percent_the_rectangle_and_the_footprint(tmp_path: Path) -> None:
    assert _keys(_rec(tmp_path), "plan_geometry", "Rectangle for room A-1.", "bounding rectangle") == (
        "20.00%", "12.00", "10.00")


def test_label_keys_are_the_footprint_and_the_raw_label_or_the_footprint_alone(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    name = "footprint area and area label"
    assert _keys(rec, "plan_geometry", "Area label for room A-1.", name) == ("10.00", "9,9")
    assert _keys(rec, "plan_geometry", "Area label for room A-2.", name) == ("6.00", "6-0")
    del _space(rec, "A-1").psets["Bldg_Room"]["Room_Area"]
    assert _keys(rec, "plan_geometry", "Area label for room A-1.", name) == ("10.00",)


def test_separation_key_is_the_distance(tmp_path: Path) -> None:
    assert _keys(_rec(tmp_path), "plan_geometry", "Room A-1 and room A-2.", "separation") == ("0.25",)


def test_a_body_that_is_not_computed_has_no_keys(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    space = _space(rec, "A-1")
    space.faces = []
    space.unsupported = ("IfcExtrudedAreaSolid",)
    space.__dict__.pop("footprint", None)
    space.__dict__.pop("points", None)
    [fact] = _facts(rec, "plan_geometry", _CHARGE)
    assert fact.name.startswith("body of") and fact.keys == ()


# ---------------------------------------------------------------- 3. vertical

def test_vertical_keys(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _keys(rec, "vertical", "Elevation of RoofDeck against GroundFloor.", "elevation difference") == (
        "4.00", "-4.00")
    assert _keys(rec, "vertical", "GroundFloor against RoofDeck.", "elevation difference") == ("4.00", "+4.00")
    assert _keys(rec, "vertical", "Placement of GroundFloor.", "storey elevation") == ("5.00", "0.00", "+5.00")
    assert _keys(rec, "vertical", "Z range for room A-1.", "z range") == ("5.00", "7.80", "2.80")


def test_vertical_shift_keys_hold_the_value_without_its_sign(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    storey = rec.model.storey_by_name("GroundFloor")
    storey.world_z = storey.elevation - 3.5 / rec.model.length_factor()
    keys = _keys(rec, "vertical", "Placement of GroundFloor.", "storey elevation")
    assert "3.50" in keys and "-3.50" in keys


# ---------------------------------------------------------------- 4. storey_areas

def test_storey_area_keys_are_the_sum_the_invalid_count_and_their_names(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _keys(rec, "storey_areas", "Total, GroundFloor.", "labelled area sum") == ("21.90", "1", "A-2")
    _space(rec, "A-2").psets["Bldg_Room"]["Room_Area"] = "6,0"
    assert _keys(rec, "storey_areas", "Total, GroundFloor.", "labelled area sum") == ("27.90", "0")
    for space in rec.model.spaces.values():
        space.psets["Bldg_Room"]["Room_Area"] = "x"
    assert _keys(rec, "storey_areas", "Total, GroundFloor.", "labelled area sum") == ("0.00", "3", "A-1", "A-2")


# ---------------------------------------------------------------- 5. flat_spaces

def test_flat_keys(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _keys(rec, "flat_spaces", "List members of flat label S7.", "members of flat label") == (
        "901", "A-1", "A-2")
    assert _keys(rec, "flat_spaces", 'Flat label S7 sums for "Office".', "filtered area sum") == ("9.90", "21.90")
    assert _keys(rec, "flat_spaces", "Sum for flat label S7.", "area sum of flat label") == ("21.90",)


# ---------------------------------------------------------------- 6. inventory

def test_inventory_keys(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    part = "Spaces by category; distinct flat labels, counted."
    assert _keys(rec, "inventory", part, "space count and distinct") == ("3", "1")
    assert _keys(rec, "inventory", part, "space count by category") == ("3", "2", "1")
    storeys = "Storeys with spaces, and the content of RoofDeck."
    contained = rec.model.storey_by_name("RoofDeck").contained
    total = sum(contained.values())
    assert _keys(rec, "inventory", storeys, "storeys with spaces") == ("1", str(total))
    contained["IFCWALL"] = 3
    assert _keys(rec, "inventory", storeys, "storeys with spaces") == ("1", str(total + 3))


def test_inventory_key_is_the_count_of_the_type_the_part_names(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    contained = rec.model.storey_by_name("RoofDeck").contained
    contained.clear()
    contained.update({"IFCSLAB": 3, "IFCWINDOW": 2})
    name = "storeys with spaces"
    assert _keys(rec, "inventory", "Storeys with spaces, and the slabs of RoofDeck.", name) == ("1", "3")
    assert _keys(rec, "inventory", "Storeys with spaces, and the IfcWindow of RoofDeck.", name) == ("1", "2")
    assert _keys(rec, "inventory", "Storeys with spaces, and the content of RoofDeck.", name) == ("1", "5")


def test_inventory_key_adds_a_named_type_that_the_sentence_leaves_out(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    contained = rec.model.storey_by_name("RoofDeck").contained
    contained.clear()
    contained.update({"IFCSLAB": 9, "IFCWALL": 8, "IFCDOOR": 7, "IFCBEAM": 6, "IFCCOLUMN": 5, "IFCWINDOW": 2})
    part = "Storeys with spaces, and the window of RoofDeck."
    assert _keys(rec, "inventory", part, "storeys with spaces") == ("1", "2")
    [fact] = [f for f in _facts(rec, "inventory", part) if f.name.startswith("storeys with spaces")]
    assert "IfcWindow: 2" in fact.sentence


def test_inventory_keys_read_the_first_storey_only(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    keys = _keys(rec, "inventory", "Storeys with spaces: Basement and RoofDeck.", "storeys with spaces")
    assert len(keys) == 2 and keys[0] == "1"


# ---------------------------------------------------------------- 7. flags

def test_flag_keys(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _keys(rec, "flags", "Room_Use of space A-1 beside its category.", "category and custom") == (
        "Office", "Consulting")
    assert _keys(rec, "flags", 'Zone of room A-1: "Undefined".', "value of") == ("Undefined",)
    assert _keys(rec, "flags", "Flagged ones, listed.", "boolean property counts") == ("3", "0")


# ---------------------------------------------------------------- 8. requirements

def test_requirement_keys(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _keys(rec, "requirements", "Exact-name join of the heated row, per workbook.", "property name") == (
        "Room-Heated", "Room_Heated")
    assert _keys(rec, "requirements", "Workbook: required type and location of the area quantity.",
                 "required location") == ("IfcAreaMeasure", "IfcLabel")
    part = "The workbook shows 15 for lobby 901."
    assert _keys(rec, "requirements", part, "workbook example value") == ("15.0", "12,0")
    del _space(rec, "901").psets["Bldg_Room"]["Room_Area"]
    assert _keys(rec, "requirements", part, "workbook example value") == ("15.0",)


# ---------------------------------------------------------------- 9, 10. model_info

def test_model_info_keys(tmp_path: Path) -> None:
    rec = _rec(tmp_path)
    assert _keys(rec, "model_info", "The units declared by the export.", "file version") == (
        "IFC2X3", "millimetre", "square metre")
    assert _keys(rec, "model_info", "Project label, please.", "project label") == ("ConceptDesign",)
    assert _keys(rec, "model_info", "Energy figures, present or not.", "energy data") == ("0",)
    rec.model.units.clear()
    rec.model.project_phase = ""
    assert _keys(rec, "model_info", "The units declared by the export.", "file version") == ("IFC2X3",)
    assert _keys(rec, "model_info", "Project label, please.", "project label") == ()


# ---------------------------------------------------------------- every fact

@pytest.mark.parametrize(("kind", "part"), _PARTS)
def test_every_fact_has_at_most_four_keys_and_each_is_in_its_sentence(tmp_path: Path, kind: str, part: str) -> None:
    facts = _facts(_rec(tmp_path), kind, part)
    assert facts
    for fact in facts:
        assert len(fact.keys) <= 4
        assert all(key and key in fact.sentence for key in fact.keys)
    assert any(fact.keys for fact in facts)
