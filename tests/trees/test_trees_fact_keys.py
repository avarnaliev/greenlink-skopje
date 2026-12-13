"""The key values of the facts of the tree register (K02, value guard, 1.12.2026): the main fact of every sub-calculation
carries the values that answer a part, written as in its sentence, at most four. Invented registers only."""

import datetime as dt

import pytest
from test_trees_facts_c3 import A, B, C, make_ctx, make_layer

from genai_skopje.gtfs.facts import Fact
from genai_skopje.trees.entities import Box, Mentions
from genai_skopje.trees.facts import MAX_KEYS, SUBS, _fact
from genai_skopje.trees.load import FieldDoc

UTC = dt.timezone.utc
MENTIONS = Mentions(
    ids=("A1", "B1"), genera=("Oak",), fields=("gen", "street"), roles=("genus_latin",), box=Box(-1, 20, -1, 5),
    radius=5.0, years=(2000, 2010), quoted=("Oak",),
    times=(dt.datetime(2030, 1, 1, 10, 0, 0, tzinfo=UTC), dt.datetime(2030, 1, 1, 10, 0, 7, tzinfo=UTC)),
    time_texts=("first", "second"))


def produced(layers=(A, B, C), part: str = "q") -> dict[str, list[Fact]]:
    ctx = make_ctx(list(layers), MENTIONS)
    return {name: facts for name, sub in SUBS.items() if (facts := sub(ctx, part))}


def test_the_main_fact_of_every_sub_calculation_has_keys_inside_its_sentence() -> None:
    found = produced()
    assert len(found) >= 15  # the invented register reaches most of the sub-calculations
    for name, facts in found.items():
        for fact in facts:
            assert len(fact.keys) <= MAX_KEYS, name
            assert all(key and key in fact.sentence for key in fact.keys), (name, fact.keys)
        assert facts[0].keys, name


def test_the_keys_of_geometry_coverage_and_field_meaning_are_the_exact_values_the_sentence_writes() -> None:
    found = produced()
    assert found["geometry_kind"][0].keys == ("point", "6")  # the kind of geometry as the sentence spells it
    assert found["coverage"][0].keys == ("6", "0.10", "0.00")  # the records and the window in km, width by height
    ctx = make_ctx([A, B], Mentions(ids=("A1",), fields=("crown",)))
    ctx.reg.docs["crown"] = FieldDoc("crown", "Crown diameter in m", "xsd:double", False, "SRC_x", 4)
    (merged,) = SUBS["field_meaning"](ctx, "q")  # one named record: one fact holds the meaning and the value
    assert merged.keys == ("400.00", "4", "Crown diameter in m", "in m")  # converted, stored, meaning, unit
    assert all(key in merged.sentence for key in merged.keys)
    bare = make_ctx([A, B], Mentions(ids=(), fields=("crown",)))
    bare.reg.docs["crown"] = ctx.reg.docs["crown"]
    (documented,) = SUBS["field_meaning"](bare, "q")  # no named record: the documentation alone
    assert documented.keys == ("Crown diameter in m", "in m")


def test_keys_of_a_few_sub_calculations_are_the_values_the_sentence_writes() -> None:
    found = produced()
    assert found["radius_count"][0].keys == ("2",)
    assert found["nearest_pair"][0].keys == ("1.00", "A2", "C1")
    top = found["genus_top"][0]
    assert top.keys[0] == "Oak" and top.keys[1] == "3" and top.keys[2].endswith("%")
    assert found["timestamps"][0].keys == ("7.000", "10:00:00.000", "10:00:07.000")


def test_the_keys_of_the_circles_are_the_areas_and_distances_as_written() -> None:
    ctx = make_ctx([A, B], Mentions(ids=("A1", "B1")))
    ctx.reg.docs["crown"] = FieldDoc("crown", "Crown diameter in m", "xsd:double", False, "SRC_x", 4)
    facts = SUBS["circles"](ctx, "Intersection area of the two crowns?")
    both = facts[0]
    assert both.sentence.startswith("Intersection area") and both.keys == (both.sentence.split(": ")[1][:-4],)
    assert all(fact.keys and all(key in fact.sentence for key in fact.keys) for fact in facts)


def test_fact_drops_keys_that_are_not_in_the_sentence_repeats_and_the_fifth() -> None:
    fact = _fact("t", 1, "alpha 1 and 2 and 3 and 4 and 5.", keys=("alpha", "alpha", "9", "", "1", "2", "3", "4", "5"))
    assert fact.keys == ("alpha", "1", "2", "3")
    assert _fact("t", 1, "nothing here.").keys == ()


@pytest.mark.parametrize("layers", [(A,), (B, C)])
def test_the_keys_hold_for_other_shapes_of_the_register(layers) -> None:
    for name, facts in produced(layers).items():
        for fact in facts:
            assert all(key in fact.sentence for key in fact.keys), name


def test_the_keys_of_the_box_are_the_counts_per_layer_the_outside_and_the_total_inside() -> None:
    ctx = make_ctx([A, B], Mentions(box=Box(-1, 60, -1, 5)))
    main = SUBS["box"](ctx, "How many trees are inside the box?")[0]
    assert main.keys == ("2", "1", "4")  # layer A, layer B (no repeat of 2), outside, total inside
    assert all(key in main.sentence for key in main.keys)


def test_the_keys_of_the_box_stay_within_the_limit_with_many_layers() -> None:
    ctx = make_ctx([A, B, C, A, B], Mentions(box=Box(-1, 60, -1, 5)))
    main = SUBS["box"](ctx, "How many trees are inside the box?")[0]
    assert 1 <= len(main.keys) <= MAX_KEYS


def test_the_keys_of_a_record_are_the_values_of_the_fields_the_part_mentions_not_the_id() -> None:
    ctx = make_ctx([A, B], Mentions(ids=("A2",)))
    fact = SUBS["tree_record"](ctx, "Which genus does tree A2 have?")[0]
    assert fact.keys == ("Elm",)
    assert "A2" not in fact.keys


def test_the_keys_of_a_record_fall_back_to_the_genus_fields_when_the_part_names_no_field() -> None:
    ctx = make_ctx([A, B], Mentions(ids=("A2",)))
    assert SUBS["tree_record"](ctx, "What does the register say about A2?")[0].keys == ("Elm",)


def test_the_key_of_a_record_whose_asked_field_is_null_is_the_word_null_not_the_genus() -> None:
    nobody = make_layer("nnn", [("N1", None, "Mill", 0, 0, 4)])
    ctx = make_ctx([A, nobody], Mentions(ids=("N1",)))
    fact = SUBS["tree_record"](ctx, "Which genus does tree N1 have?")[0]
    assert "is null" in fact.sentence and fact.keys == ("null",)
    # a part that names no field still falls back to the genus fields
    assert SUBS["tree_record"](make_ctx([A, nobody], Mentions(ids=("A1",))), "What does the register say about A1?")[0].keys == ("Oak",)


def test_the_key_of_a_record_whose_asked_field_is_null_is_not_the_genus_that_has_a_value() -> None:
    roadless = make_layer("rrr", [("R1", "Pine", None, 0, 0, 4)])
    ctx = make_ctx([A, roadless], Mentions(ids=("R1",)))
    fact = SUBS["tree_record"](ctx, "Which street does tree R1 stand on?")[0]
    assert "is null" in fact.sentence and fact.keys == ("null",)
