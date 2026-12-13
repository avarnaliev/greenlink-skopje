"""Unusual input of the fact builders of the IFC family (K11, 1.12.2026): spaces without a Body, mentions of things
the model does not hold, a model without units, a workbook with unusual rows. Invented data, a few lines each."""

from ifcmini import METRES, model_of, pset, space_line, storey_line

from genai_skopje.answering.config import load_run_settings
from genai_skopje.ifcfam.book import Book, BookRow
from genai_skopje.ifcfam.entities import Mentions, Rules, extract_mentions
from genai_skopje.ifcfam.facts import (
    flag_facts,
    flat_space_facts,
    footprint_facts,
    inventory_facts,
    requirement_facts,
    schema_unit_facts,
    separation_facts,
    storey_area_facts,
    vertical_facts,
)

_CFG = load_run_settings().answering
_MISSING = 999


# ---------------------------------------------------------------- spaces without a Body

def test_a_space_without_a_body_and_without_a_reason_gives_no_geometry_fact() -> None:
    model = model_of(*METRES, space_line(50, "N-1"), space_line(51, "N-2"))
    assert footprint_facts(model, Mentions(spaces=(50,)), Rules()) == []
    assert separation_facts(model, Mentions(spaces=(50, 51)), Rules()) == []
    assert vertical_facts(model, Mentions(spaces=(50,)), Rules()) == []


def test_a_mentioned_space_that_is_not_in_the_model_gives_nothing() -> None:
    model = model_of(*METRES, space_line(50, "N-1"))
    assert footprint_facts(model, Mentions(spaces=(_MISSING,)), Rules()) == []
    assert separation_facts(model, Mentions(spaces=(_MISSING, _MISSING + 1)), Rules()) == []
    assert vertical_facts(model, Mentions(spaces=(_MISSING,)), Rules()) == []
    assert flag_facts(model, Mentions(spaces=(_MISSING,)), Rules(), _CFG) == []


# ---------------------------------------------------------------- storeys

_HIGH = ["#20=IFCCARTESIANPOINT((0.,0.,2000.));", "#21=IFCAXIS2PLACEMENT3D(#20,$,$);",
         "#22=IFCLOCALPLACEMENT($,#21);"]


def test_a_storey_without_an_elevation_gives_no_difference_and_no_placement_fact() -> None:
    model = model_of(*METRES, *_HIGH, storey_line(30, "Hi", 2.0, "#22"), storey_line(31, "NoElev", None, "#22"))
    facts = vertical_facts(model, Mentions(storeys=(30, 31)), Rules())
    assert [fact.name for fact in facts] == ["storey elevation and world placement of Hi"]
    # with no IfcSite in the model, only the elevation is a reference
    assert len(facts[0].refs) == 1
    assert "world Z of its placement 2000.00 m" in facts[0].sentence


def test_a_storey_that_is_not_in_the_model_gives_no_area_fact() -> None:
    model = model_of(*METRES, storey_line(30, "Lv", 0.0))
    assert storey_area_facts(model, Mentions(storeys=(_MISSING,)), Rules(area=("P", "A"))) == []
    assert storey_area_facts(model, Mentions(storeys=(30,)), Rules()) == []


# ---------------------------------------------------------------- flat labels, counts and flags

_TWO_FLATS = [space_line(50, "K-1"), space_line(51, "K-2"),
              *pset(60, "P", {"Flat": "IFCLABEL('K1')", "Flag": "IFCLABEL('T')", "Text": "IFCLABEL('hi')"}, [50]),
              *pset(70, "P", {"Text": "IFCLABEL('bye')"}, [51])]


def test_a_flat_that_no_space_holds_is_said_so_and_without_an_area_rule_there_is_no_sum() -> None:
    model = model_of(*METRES, *_TWO_FLATS)
    assert flat_space_facts(model, Mentions(flats=("K1",)), Rules(), _CFG) == []
    assert flat_space_facts(model, Mentions(), Rules(flat=("P", "Flat")), _CFG) == []
    facts = flat_space_facts(model, Mentions(flats=("K1", "ZZ")), Rules(flat=("P", "Flat")), _CFG)
    assert [fact.sentence for fact in facts] == ['Spaces with P.Flat = "K1" (1): K-1',
                                                 'No spaces have P.Flat = "ZZ".']
    assert facts[1].value == 0


def test_the_inventory_without_a_flat_rule_or_without_spaces() -> None:
    model = model_of(*METRES, *_TWO_FLATS)
    names = [fact.name for fact in inventory_facts(model, Mentions(), Rules(), _CFG)]
    assert names == ["space count by category", "storeys with spaces and contained elements"]
    bare = model_of(*METRES, storey_line(30, "Lv", 0.0))
    assert [fact.name for fact in inventory_facts(bare, Mentions(), Rules(), _CFG)] == [
        "storeys with spaces and contained elements"]


def test_a_property_the_space_does_not_hold_gives_no_category_fact() -> None:
    model = model_of(*METRES, *_TWO_FLATS)
    assert [f for f in flag_facts(model, Mentions(spaces=(50,), props=("Absent_Prop",)), Rules(), _CFG)
            if f.name.startswith("category")] == []


def test_a_flag_is_a_boolean_when_the_spaces_that_hold_it_say_true_or_false() -> None:
    # "Flag" is absent from one space and holds "T" in the other; "Text" holds words
    model = model_of(*METRES, *_TWO_FLATS)
    names = [fact.name for fact in flag_facts(model, Mentions(), Rules(), _CFG)]
    assert names == ["boolean property counts Flag"]


# ---------------------------------------------------------------- the workbook

_BOOK = Book((
    BookRow("S", 1, (("A", "Property"), ("B", "Note"), ("C", "Other"), ("D", "Limit"))),
    BookRow("S", 2, (("A", "Room_Area"), ("B", "text"), ("C", "7"), ("D", "15"))),
    BookRow("S", 3, (("A", "Room-Heated"), ("B", "x"))),
    BookRow("S", 4, (("A", "Room Heated"), ("B", "y"))),
))
_BOOK_MODEL = [space_line(50, "R-1"),
               *pset(60, "P", {"Room_Area": "IFCLABEL('5,0')", "Room_Heated": "IFCBOOLEAN(.T.)"}, [50])]


def test_a_number_of_the_part_that_is_a_field_of_the_row_is_the_example() -> None:
    model = model_of(*METRES, *_BOOK_MODEL)
    rules = Rules(area=("P", "Room_Area"))
    facts = requirement_facts(model, _BOOK, Mentions(numbers=(15.0,), spaces=(50,)), rules, _CFG)
    by_name = {fact.name: fact.sentence for fact in facts}
    # the second row for the same name (spelled with a space) adds no second fact
    assert [name for name in by_name if name.startswith("property name")] == [
        "property name in workbook and in model Room_Heated"]
    assert by_name["workbook example value and recorded value of R-1"] == (
        'Workbook S row 2, column "Limit": 15. Model: space R-1 has P.Room_Area = "5,0".')
    assert "Room_Area is in property set \"P\" as IfcLabel" in by_name["required location and data type of Room_Area"]


def test_a_plain_number_with_a_dot_matches_the_same_cell_of_the_workbook_and_an_amount_keeps_thousands() -> None:
    book = Book((BookRow("S", 1, (("A", "Property"), ("B", "Limit"))),
                 BookRow("S", 2, (("A", "Room_Area"), ("B", "12.500")))))
    model = model_of(*METRES, *_BOOK_MODEL)
    rules = Rules(area=("P", "Room_Area"))
    mentions = extract_mentions("Room R-1 has the limit 12.500 here.", model, (), rules, _CFG, None)
    assert mentions.numbers == (12.5,)
    facts = requirement_facts(model, book, mentions, rules, _CFG)
    assert [fact.name for fact in facts if fact.name.startswith("workbook example")] == [
        "workbook example value and recorded value of R-1"]
    amount = extract_mentions("Charge €15 per m² on room R-1 against a €1,200 budget.", model, (), rules, _CFG, None)
    assert amount.budget == 1200.0 and amount.numbers == ()


def test_without_a_number_or_a_known_space_there_is_no_example_fact() -> None:
    model = model_of(*METRES, *_BOOK_MODEL)
    rules = Rules(area=("P", "Room_Area"))
    for mentions in (Mentions(), Mentions(numbers=(15.0,)), Mentions(numbers=(15.0,), spaces=(_MISSING,)),
                     Mentions(numbers=(99.0,), spaces=(50,))):
        names = [fact.name for fact in requirement_facts(model, _BOOK, mentions, rules, _CFG)]
        assert not [name for name in names if name.startswith("workbook example")]
        assert "required location and data type of Room_Area" in names


def test_the_properties_of_the_part_are_asked_after_the_area_label_and_once() -> None:
    model = model_of(*METRES, *_BOOK_MODEL)
    heated = requirement_facts(model, _BOOK, Mentions(props=("Room_Heated",)), Rules(), _CFG)
    assert [f.name for f in heated if f.name.startswith("required")] == [
        "required location and data type of Room_Heated"]
    both = requirement_facts(model, _BOOK, Mentions(props=("Room_Area", "Room_Heated")), Rules(area=("P", "Room_Area")),
                             _CFG)
    assert [f.name for f in both if f.name.startswith("required")] == [
        "required location and data type of Room_Area", "required location and data type of Room_Heated"]


def test_an_area_label_the_workbook_does_not_name_gives_no_location_fact() -> None:
    model = model_of(*METRES, *_BOOK_MODEL, *pset(80, "P", {"Room_Use": "IFCLABEL('x')"}, [50]))
    facts = requirement_facts(model, _BOOK, Mentions(), Rules(area=("P", "Room_Use")), _CFG)
    assert [fact.name for fact in facts] == ["property name in workbook and in model Room_Heated"]


def test_no_workbook_gives_no_requirement_fact() -> None:
    model = model_of(*METRES, *_BOOK_MODEL)
    assert requirement_facts(model, None, Mentions(props=("Room_Area",)), Rules(), _CFG) == []


# ---------------------------------------------------------------- schema and units

def test_a_model_without_units_or_a_project_says_the_units_are_not_declared() -> None:
    model = model_of(space_line(50, "U-1"))
    [units, label] = schema_unit_facts(model, Mentions(), Rules())
    assert units.sentence == "IFC schema: IFC4. Length unit: not declared. Area unit: not declared."
    assert label.sentence == "IfcProject: Phase is not set"
    assert units.refs[-1].file == "ifc" and units.refs[-1].row is None


def test_a_model_with_only_a_length_unit_gives_no_factors() -> None:
    model = model_of(*METRES)
    [units, _] = schema_unit_facts(model, Mentions(), Rules())
    assert units.sentence == "IFC schema: IFC4. Length unit: metre (1 m). Area unit: not declared."
