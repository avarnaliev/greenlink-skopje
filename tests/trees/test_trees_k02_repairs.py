"""Repairs of the tree-register family (K02, 1.12.2026): the radius only right after its word, a field named by its
source name before a kind backed only by a word, and the union quantifier of the crown circles. Invented registers."""

import pytest
from test_trees_facts_c3 import A, B, make_ctx
from test_trees_family import recognized, world  # noqa: F401 - the fixture of the invented register

from genai_skopje.trees.entities import Mentions
from genai_skopje.trees.facts import SUBS
from genai_skopje.trees.load import FieldDoc, load_lexicon
from genai_skopje.trees.menu import asks_for_one_of

BOX = "499990 <= easting <= 500250 and 5699990 <= northing <= 5700260"


@pytest.mark.parametrize("text,radius", [
    ("Count the trees that sit within 25 m of P-01.", 25.0),
    ("Records closer than a radius of 25 m round P-01: count them.", 25.0),
    ("Count the points around P-01 in a range of 12.5 metres.", 12.5),
    (f"How many trees within the box {BOX} are 7 m tall?", None),
    ("Which trees lie within P-01's park, about 7 m tall, near the wall?", None),
])
def test_a_figure_in_metres_is_a_radius_only_right_after_the_word_that_opens_it(world, text, radius) -> None:
    assert recognized(world, text).mentions.radius == radius


def test_a_later_radius_word_is_tried_when_the_first_one_has_no_figure_right_after_it(world) -> None:
    assert recognized(world, "Trees around P-01 that are 7 m tall, within 30 m of S-01?").mentions.radius == 30.0


FIELD_CASES = [
    "Between P-01 and P-02, what does the field crown mean and in which unit is it given, in the circle area?",
    "Which unit and meaning has the crown field, for the crown circles of P-01 and P-02 (area)?",
]


@pytest.mark.parametrize("text", FIELD_CASES)
def test_a_field_named_by_its_source_name_with_a_meaning_word_puts_the_record_kind_first(world, text) -> None:
    assert recognized(world, text).sure_kinds(text)[0] == "record"


def test_a_circle_question_that_names_no_field_with_a_meaning_word_keeps_the_circle_kind_first(world) -> None:
    text = "For the crown circles of P-01 and P-02, what is the area shared by both?"
    assert recognized(world, text).sure_kinds(text)[0] == "circle"


def _first_circle_fact(part: str) -> str:
    ctx = make_ctx([A, B], Mentions(ids=("A1", "B1")))
    ctx.reg.docs["crown"] = FieldDoc("crown", "Crown diameter in m", "xsd:double", False, "SRC_x", 4)
    return SUBS["circles"](ctx, part)[0].sentence


@pytest.mark.parametrize("part", ["Is at least one of the two crown circles overlapping? What area do they cover?",
                                  "Is either crown circle overlapping the other, what area do they cover?",
                                  "At least one of the two crowns reaches the other: area covered?"])
def test_the_union_comes_first_when_the_part_asks_for_at_least_one_or_either(part) -> None:
    assert _first_circle_fact(part).startswith("Union area")


def test_the_intersection_stays_first_for_a_part_that_asks_for_the_shared_area() -> None:
    assert _first_circle_fact("What is the intersection of the two crown circles?").startswith("Intersection area")
    assert _first_circle_fact("What area do both crown circles share, at least in part?").startswith("Intersection area")


@pytest.mark.parametrize("part", ["Either crown touching its neighbour? State the gap.",
                                  "Crowns overlap by at least 1.5 m; report the gap.",
                                  "Are the crowns at least one metre apart? Give the gap."])
def test_either_and_at_least_one_with_a_figure_never_put_the_union_before_a_gap_word(part) -> None:
    assert _first_circle_fact(part).startswith(("No overlap", "Overlap"))


@pytest.mark.parametrize("text,asks", [
    ("Do the crowns overlap by at least 1.5 m?", False),
    ("Are they at least one metre apart?", False),
    ("Are they at least 1 m apart?", False),
    ("Area where at least one of the two circles lies?", True),
    ("Area where at least one crown circle lies?", True),
    ("Does either crown reach the other?", True),
])
def test_at_least_one_asks_for_a_union_only_before_a_noun_that_is_no_figure_or_unit(text, asks) -> None:
    assert asks_for_one_of(text, load_lexicon()) is asks


def test_the_union_comes_first_for_the_area_covered_by_at_least_one_of_the_circles() -> None:
    assert _first_circle_fact("Total area where at least one of the two circles lies").startswith("Union area")


def test_a_unit_of_length_is_no_meaning_word_for_a_field_named_by_its_source_name(world) -> None:
    text = "P-01 versus P-02: edge-to-edge spacing of the crown circles, in metres, per the crown field."
    kinds = recognized(world, text).sure_kinds(text)
    assert kinds[0] == "circle" and "record" not in kinds


def test_a_meaning_word_with_a_named_field_still_puts_the_record_kind_first(world) -> None:
    text = "What does the field crown mean?"
    assert recognized(world, text).sure_kinds(text)[0] == "record"
