"""Fixes after the review of the tree-register family (K02, 1.12.2026): the calculation of a part follows the fields it
names and the entities of the question, limits are strict or not as worded, a clock gap is not judged before it is
computed, units come from the documentation, and the planar facts follow the CRS of the file whose coordinates are
used. Every name, id and number here is invented."""

from fractions import Fraction

import pytest
from test_trees_facts_c3 import A, make_ctx, make_layer, sentences
from test_trees_family import recognized, world  # noqa: F401 - the fixture of the invented register

from genai_skopje.trees.entities import Mentions, find_times
from genai_skopje.trees.facts import Ctx
from genai_skopje.trees.load import FieldDoc, Layer, LayerFile, Record, Register, load_lexicon

LEX = load_lexicon()
CRS = "urn:ogc:def:crs:EPSG::25832"


def docs_of(pairs: dict[str, str]) -> dict[str, FieldDoc]:
    return {name: FieldDoc(name, text, "xsd:string", False, "SRC_x", 1) for name, text in pairs.items()}


def register_of(rows: list[dict], roles: dict[str, str], docs: dict[str, str], crs: str | None = CRS) -> Register:
    records = [Record("t", number, values, float(values.get("x", 0)), float(values.get("y", 0)))
               for number, values in enumerate(rows, 1)]
    info = LayerFile("SRC_t", "geojson", "t", "t.geojson", [str(v["id"]) for v in rows], {}, "2030-01-01T00:00:00Z", None,
                     crs)
    return Register([Layer("t", "", records, [info], info)], docs_of(docs), {"key": "id", **roles}, [], {})


# Limits: strict or not as worded, exact on the limit (point 6).

def limits(world, text: str) -> Mentions:
    return recognized(world, text).mentions


@pytest.mark.parametrize("text,value,strict,field", [
    ("Keep streets whose share reads below 40%.", 40.0, True, "max_share"),
    ("Keep streets whose share reads under 40%.", 40.0, True, "max_share"),
    ("Keep streets whose share reads less than 40%.", 40.0, True, "max_share"),
    ("Keep streets whose share reads fewer than 40%.", 40.0, True, "max_share"),
    ("Keep streets whose share reads at most 40%.", 40.0, False, "max_share"),
    ("Keep streets whose share reads no more than 40%.", 40.0, False, "max_share"),
    ("Keep streets whose share reads no higher than 40%.", 40.0, False, "max_share"),
    ("Keep streets whose share reads up to 40%.", 40.0, False, "max_share"),
    ("Keep streets whose share reads 40% or less.", 40.0, False, "max_share"),
    ("Keep streets whose share reads <= 40%.", 40.0, False, "max_share"),
    ("Keep streets whose share reads < 40%.", 40.0, True, "max_share"),
    ("Keep streets whose share reads above 40%.", 40.0, True, "min_share"),
    ("Keep streets whose share reads over 40%.", 40.0, True, "min_share"),
    ("Keep streets whose share reads more than 40%.", 40.0, True, "min_share"),
    ("Keep streets whose share reads at least 40%.", 40.0, False, "min_share"),
    ("Keep streets whose share reads no fewer than 40%.", 40.0, False, "min_share"),
    ("Keep streets whose share reads 40% or more.", 40.0, False, "min_share"),
    ("Keep streets whose share reads >= 40%.", 40.0, False, "min_share"),
    ("Keep streets whose share reads > 40.5%.", 40.5, True, "min_share"),
])
def test_a_share_limit_is_strict_or_not_as_it_is_worded(world, text, value, strict, field) -> None:
    m = limits(world, text)
    assert getattr(m, field) == value and getattr(m, f"{field}_strict") is strict
    other = "min_share" if field == "max_share" else "max_share"
    assert getattr(m, other) is None


@pytest.mark.parametrize("text,value,strict,field", [
    ("Streets holding at least three trees.", 3, False, "min_count"),
    ("Streets with no fewer than 3 returned entries.", 3, False, "min_count"),
    ("Streets with more than 3 trees.", 3, True, "min_count"),
    ("Streets with 3 trees or more.", 3, False, "min_count"),
    ("Streets with fewer than four trees.", 4, True, "max_count"),
    ("Streets with at most 4 records.", 4, False, "max_count"),
    ("Streets with 4 records or fewer.", 4, False, "max_count"),
])
def test_a_count_limit_is_strict_or_not_as_it_is_worded(world, text, value, strict, field) -> None:
    m = limits(world, text)
    assert getattr(m, field) == value and getattr(m, f"{field}_strict") is strict


def test_a_longer_phrase_wins_over_the_phrase_inside_it(world) -> None:
    m = limits(world, "Share no less than 20% and less than 70%.")
    assert (m.min_share, m.min_share_strict, m.max_share, m.max_share_strict) == (20.0, False, 70.0, True)


def test_a_word_that_is_not_a_number_gives_no_count_limit(world) -> None:
    assert limits(world, "Streets with more than half of the trees.").min_count is None


STREETS = [make_layer("aaa", [("A1", "Oak", "Aa", 0, 0, 1), ("A2", "Elm", "Aa", 1, 0, 1),
                              ("A3", "Oak", "Bb", 2, 0, 1), ("A4", "Elm", "Bb", 3, 0, 1), ("A5", "Elm", "Bb", 4, 0, 1),
                              ("A6", "Elm", "Bb", 5, 0, 1), ("A7", "Oak", "Cc", 6, 0, 1), ("A8", "Oak", "Cc", 7, 0, 1),
                              ("A9", "Oak", "Cc", 8, 0, 1)])]


def streets_meeting(**limits_given) -> list[str]:
    """Aa: 1 Oak of 2 records (50%), Bb: 1 of 4 (25%), Cc: 3 of 3 (100%)."""
    ctx = make_ctx(STREETS, Mentions(genera=("Oak",), **limits_given))
    lines = sentences("street_genus", ctx, "Which street has the biggest Oak fraction?")
    return [line for line in lines if line.startswith("Streets that meet")]


@pytest.mark.parametrize("given,count", [
    ({"max_share": 50.0}, 2), ({"max_share": 50.0, "max_share_strict": True}, 1),
    ({"min_share": 50.0}, 2), ({"min_share": 50.0, "min_share_strict": True}, 1),
    ({"max_share": 49.99}, 1), ({"min_share": 25.0}, 3), ({"min_share": 25.0, "min_share_strict": True}, 2),
    ({"min_count": 2}, 3), ({"min_count": 2, "min_count_strict": True}, 2),
    ({"max_count": 2}, 1), ({"max_count": 3}, 2), ({"max_count": 3, "max_count_strict": True}, 1),
    ({"min_count": 3, "max_count": 3}, 1)])
def test_street_rules_hold_exactly_on_the_limit(given, count) -> None:
    [line] = streets_meeting(**given)
    assert f": {count} of 3 named streets." in line


def test_the_rules_are_worded_with_their_strictness() -> None:
    [line] = streets_meeting(min_count=2, min_count_strict=True, max_share=50.0, max_share_strict=True)
    assert "above 2 street-named records" in line and "Oak share below 50%" in line


def test_a_limit_is_met_exactly_not_by_float_rounding() -> None:
    from genai_skopje.trees.facts import _meets  # noqa: PLC0415

    assert _meets(Fraction(100, 3), 33.3, True, False) and not _meets(Fraction(100, 3), 33.3, True, True)
    assert _meets(Fraction(50), 50, False, True) and not _meets(Fraction(50), 50, True, True)


# The crown unit comes from the documentation (point 7).

def crowns(unit_doc: str, trunk_doc: str = "Trunk circumference") -> Ctx:
    rows = [{"id": "T1", "crown": 400, "trunk": 314.16, "x": 0, "y": 0}, {"id": "T2", "crown": 200, "trunk": 100, "x": 10, "y": 0}]
    register = register_of(rows, {"crown_diameter": "crown", "trunk_circumference": "trunk", "genus_latin": "g"},
                           {"id": "Key", "crown": unit_doc, "trunk": trunk_doc})
    return Ctx(register, Mentions(ids=("T1", "T2")), LEX, "q")


def test_a_crown_in_centimetres_is_converted_to_metres() -> None:
    ctx = crowns("Crown diameter in cm")
    disc = sentences("disc", ctx)[0]
    assert "400 cm = 4 m" in disc and "area pi x 2² = 12.57 m²" in disc
    circles = " ".join(sentences("circles", ctx, "gap"))
    assert "7.00 m apart" in circles and "radius 2 m" in circles and "radius 1 m" in circles


def test_a_crown_in_metres_stays_as_it_is() -> None:
    disc = sentences("disc", crowns("Crown diameter in m"))[0]
    assert "area pi x 200² = " in disc and "m²" in disc


def test_a_crown_without_a_documented_unit_is_not_assumed_to_be_metres() -> None:
    ctx = crowns("Crown diameter")
    disc = sentences("disc", ctx)[0]
    assert "no length unit documented" in disc and "m²" not in disc and " m," not in disc
    assert sentences("circles", ctx, "gap") == []


def test_the_trunk_has_no_assumed_unit() -> None:
    plain = sentences("trunk", crowns("Crown diameter in m"))[0]
    assert "314.16 / pi = 100.00." in plain and "cm" not in plain
    with_unit = sentences("trunk", crowns("Crown diameter in m", "Trunk circumference in mm"))[0]
    assert "314.16 mm" in with_unit and "= 100.00 mm." in with_unit


# A clock gap is computed, not judged beforehand (point 4).

def times_ctx(text: str) -> Ctx:
    found, texts = find_times(text)
    return make_ctx([A], Mentions(times=tuple(found), time_texts=tuple(texts)), text)


def test_clock_times_in_one_zone_give_the_gap_without_a_remark_on_offsets() -> None:
    text = "Gap between 10:00:00.000+02:00 and 10:00:05.000+02:00?"
    [line, *_] = sentences("timestamps", times_ctx(text), text)
    assert "5.000 seconds apart" in line and "UTC offsets" not in line and "not an hour" not in line
    assert "clock readings" not in line


def test_clock_times_in_two_zones_name_the_offsets_with_their_size() -> None:
    text = "Gap between 10:00:00.100+02:00 and 08:00:00.400Z?"
    [line, *_] = sentences("timestamps", times_ctx(text), text)
    assert "0.300 seconds apart" in line and "differ by 7199.700 seconds" in line
    assert "the two UTC offsets differ by 7200.000 seconds" in line and "of which" not in line
    assert "not an hour" not in line


def test_a_unit_in_the_question_gives_both_figures_even_in_one_zone() -> None:
    text = "Is it an hour between 10:00:00.000+02:00 and 10:00:05.000+02:00?"
    [line, *_] = sentences("timestamps", times_ctx(text), text)
    assert "5.000 seconds apart" in line and "zones ignored, differ by 5.000 seconds" in line
    assert "UTC offsets" not in line


# Nulls: the combination does not erase the counts asked (point 5).

def nulls_ctx() -> Ctx:
    rows = [{"id": "N1", "year": None, "age": 5}, {"id": "N2", "year": "2000", "age": None},
            {"id": "N3", "year": None, "age": None}, {"id": "N4", "year": "1999", "age": 30}]
    register = register_of(rows, {"plant_year": "year", "age": "age"}, {"id": "Key", "year": "Planting year", "age": "Age"})
    return Ctx(register, Mentions(), LEX, "q")


def test_a_contrast_word_keeps_both_counts_and_puts_the_combination_first() -> None:
    lines = sentences("nulls", nulls_ctx(), "Rows with no planting year yet an age?")
    assert lines[0].startswith("Records with a null year while age holds a value: 1 (N1)")
    assert any("null year" in line and ": 2 of 4" in line for line in lines[1:])
    assert any("null age" in line and ": 2 of 4" in line for line in lines[1:])


def test_without_a_contrast_word_the_counts_come_first_and_the_combination_after() -> None:
    lines = sentences("nulls", nulls_ctx(), "Count rows lacking a planting year, and separately rows lacking an age.")
    assert "null year" in lines[0] and "null age" in lines[1] and lines[2].startswith("Records with a null year while")


def test_a_contrast_word_with_one_field_gives_no_combination() -> None:
    lines = sentences("nulls", nulls_ctx(), "Rows with no age yet present elsewhere?")
    assert len(lines) == 1 and "null age" in lines[0]


# Zero measures (point 11).

def zero_ctx() -> Ctx:
    rows = [{"id": "Z1", "crown": 0, "height": 0, "trunk": 0}, {"id": "Z2", "crown": 0, "height": 5, "trunk": 0}]
    register = register_of(rows, {"crown_diameter": "crown", "height": "height", "trunk_circumference": "trunk"},
                           {"id": "Key", "crown": "Crown diameter in m", "height": "Height in m",
                            "trunk": "Trunk circumference in cm"})
    return Ctx(register, Mentions(), LEX, "q")


def test_zero_without_a_named_measure_checks_every_measure_field() -> None:
    [first, *_] = sentences("zero_measure", zero_ctx(), "Which rows read zero?")
    assert " all stored as 0: 1" in first and "tree Z1" in first and "tree Z2" not in first


def test_zero_in_two_named_measures_says_both() -> None:
    [first, *_] = sentences("zero_measure", zero_ctx(), "Rows where the crown diameter and the height are zero?")
    assert " both stored as 0: 1" in first


def test_zero_in_one_named_measure_says_neither_both_nor_all() -> None:
    [first, *_] = sentences("zero_measure", zero_ctx(), "Rows where the crown diameter is zero?")
    assert "both" not in first and " all " not in first and "stored as 0: 2" in first


# Radius (point 11).

def test_the_radius_is_the_metre_figure_after_the_word_that_opens_it(world) -> None:
    m = recognized(world, "Among trees of 4 m height, how many lie within 40 m of P-01?").mentions
    assert m.radius == 40.0
    assert recognized(world, "Trees 7 m tall around P-01.").mentions.radius is None
    assert recognized(world, "Trees 7 m tall, within 25 m of P-01.").mentions.radius == 25.0
    assert recognized(world, "How many trees are 40 m high?").mentions.radius is None


# Fields named in plain words, by the roles of the lexicon (the approach).

@pytest.mark.parametrize("text,roles", [
    ("the most common genus", ["genus_latin"]),
    ("the German genus and the Latin genus", ["genus_local", "genus_latin"]),
    ("how the street is named", ["street_name"]),
    ("ages of the planted trees", ["plant_year", "age"]),
    ("the owner or owners", ["owner"]),
    ("the girth of a trunk", ["trunk_circumference"]),
    ("the crowns", ["crown_diameter"]),
    ("a tree number", ["tree_number"]),
    ("how many tree records", []),
    ("a record key", ["key"]),
    ("the species label", ["species_latin"]),
])
def test_roles_a_question_names_come_from_the_words_of_the_roles(text, roles) -> None:
    from genai_skopje.trees.load import roles_in_text  # noqa: PLC0415

    assert roles_in_text(text, LEX) == roles


def test_the_lexicon_has_no_table_of_phrases_for_fields_and_none_of_the_narrow_words() -> None:
    narrow = {"named", "whole", "inventory", "registered", "export", "exports", "times", "technical", "web", "returned"}
    for table in (LEX.quantities, LEX.modes, LEX.formats):
        for name, words in table.items():
            assert not narrow & set(words), name
    assert not hasattr(LEX, "fields")


def test_a_calculation_follows_the_field_a_part_names_without_its_word(world) -> None:
    found = recognized(world, "x")
    ask = lambda *a: None  # noqa: E731
    lines = [fact.sentence for fact in found.facts_for("counts", "List the streets, busiest first.", ask, 8)]
    assert lines and "Main Road" in lines[0]


def test_the_key_column_of_a_geopackage_is_named_by_the_question(world) -> None:
    assert recognized(world, "Do the two layers share fid values?").mentions.fid is True
    assert recognized(world, "Do the two layers share values?").mentions.fid is False


def test_two_formats_named_call_for_the_identity_of_records_without_a_word(world) -> None:
    text = "Do the GeoJSON and GeoPackage copies hold the same trees?"
    assert recognized(world, text).sure_kinds(text) == ["identity"]
    one = "Do the GeoJSON copies hold the same trees?"
    assert recognized(world, one).sure_kinds(one) == []


# The planar facts follow the CRS of the file whose coordinates are used (point 8).

def test_a_geojson_without_a_crs_is_geographic_and_gives_no_planar_fact() -> None:
    rows = [{"id": "G1", "crown": 2, "x": 0, "y": 0}, {"id": "G2", "crown": 2, "x": 1, "y": 0}]
    register = register_of(rows, {"crown_diameter": "crown"}, {"id": "Key", "crown": "Crown diameter in m"}, crs=None)
    ctx = Ctx(register, Mentions(ids=("G1", "G2")), LEX, "q")
    assert sentences("circles", ctx, "gap") == [] and sentences("box", ctx, "box") == []
    assert sentences("coverage", ctx, "coverage") == []


# Roles in a question are whole words; "contains" is for the documentation only (second review).

@pytest.mark.parametrize("text,roles", [
    ("the percentages of trees", []),
    ("a general rule, generated lists", []),
    ("the alternative route", []),
    ("the ages of the trees", ["age"]),
    ("the genera of the trees", ["genus_latin"]),
    ("the planted crowns", ["plant_year", "crown_diameter"]),
])
def test_a_role_in_a_question_is_a_whole_word(text, roles) -> None:
    from genai_skopje.trees.load import roles_in_text  # noqa: PLC0415

    assert roles_in_text(text, LEX) == roles


def test_a_compound_still_names_a_role_in_the_documentation() -> None:
    from genai_skopje.trees.load import field_roles  # noqa: PLC0415

    docs = docs_of({"a": "Baumalter in Jahren", "k": "Key"})
    assert field_roles(docs, ["k", "a"], LEX).get("age") == "a"


# A limit negated by "no" or "not" turns over by rule (second review).

@pytest.mark.parametrize("text,field,strict", [
    ("Keep streets whose share reads not above 40%.", "max_share", False),
    ("Keep streets whose share reads not over 40%.", "max_share", False),
    ("Keep streets whose share reads no greater than 40%.", "max_share", False),
    ("Keep streets whose share reads no more than 40%.", "max_share", False),
    ("Keep streets whose share reads not more than 40%.", "max_share", False),
    ("Keep streets whose share reads not exceeding 40%.", "max_share", False),
    ("Keep streets whose share reads not below 40%.", "min_share", False),
    ("Keep streets whose share reads not under 40%.", "min_share", False),
    ("Keep streets whose share reads not fewer than 40%.", "min_share", False),
    ("Keep streets whose share reads no fewer than 40%.", "min_share", False),
    ("Keep streets whose share reads no less than 40%.", "min_share", False),
    ("Keep streets whose share reads not less than 40%.", "min_share", False),
])
def test_a_negated_limit_turns_over_on_the_limit(world, text, field, strict) -> None:
    m = limits(world, text)
    assert getattr(m, field) == 40.0 and getattr(m, f"{field}_strict") is strict
    other = "min_share" if field == "max_share" else "max_share"
    assert getattr(m, other) is None


@pytest.mark.parametrize("text,value,field", [
    ("Streets with not fewer than 3 trees.", 3, "min_count"),
    ("Streets with no greater than 4 records.", 4, "max_count"),
    ("Streets with not above four trees.", 4, "max_count"),
])
def test_a_negated_count_limit_turns_over_on_the_limit(world, text, value, field) -> None:
    m = limits(world, text)
    assert getattr(m, field) == value and getattr(m, f"{field}_strict") is False
