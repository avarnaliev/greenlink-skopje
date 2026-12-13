"""The facts of the tree register on invented registers built in memory (K02, C3): any number and kind of layers, and
sentences that say only what the figures say. Every name, id and number here is invented."""

import math

import pytest

from genai_skopje.trees.entities import Mentions
from genai_skopje.trees.facts import SUBS, Ctx
from genai_skopje.trees.load import FieldDoc, Layer, LayerFile, Record, Register, load_lexicon

CRS = "urn:ogc:def:crs:EPSG::25832"
LEX = load_lexicon()
ROLES = {"key": "id", "genus_latin": "gen", "street_name": "street", "crown_diameter": "crown"}


def make_layer(name: str, rows: list[tuple], kind: str = "", street: bool = True, fids: dict | None = None,
               matched: str | None = None) -> Layer:
    """rows: (id, genus, street, x, y, crown)."""
    records = []
    for number, (key, genus, road, x, y, crown) in enumerate(rows, 1):
        values = {"id": key, "gen": genus, "crown": crown}
        if street:
            values["street"] = road
        records.append(Record(name, number, values, x, y))
    info = LayerFile(f"SRC_{name}", "geojson", name, f"{name}.geojson", [str(r.values["id"]) for r in records],
                     fids or {}, "2030-01-01T00:00:00Z", matched, CRS)
    return Layer(name, kind, records, [info], info)


def make_ctx(layers: list[Layer], mentions: Mentions | None = None, question: str = "q") -> Ctx:
    docs = {"id": FieldDoc("id", "Technical key", "xsd:string", True, "SRC_x", 3)}
    register = Register(layers, docs, dict(ROLES), [], {})
    return Ctx(register, mentions or Mentions(), LEX, question)


A = make_layer("aaa", [("A1", "Oak", "Mill", 0, 0, 4), ("A2", "Elm", "Mill", 10, 0, 4)])
B = make_layer("bbb", [("B1", "Oak", "Row", 3, 4, 2), ("B2", "Oak", "Row", 100, 0, 2), ("B3", "Fir", "Row", 50, 0, 2)])
C = make_layer("ccc", [("C1", "Elm", "Pit", 11, 0, 6)], street=False)


def sentences(sub: str, ctx: Ctx, part: str = "q") -> list[str]:
    return [fact.sentence for fact in SUBS[sub](ctx, part)]


# Point 7: any number and kind of layers.

def test_nearest_pair_of_three_unnamed_layers_gives_every_pair_in_order() -> None:
    lines = sentences("nearest_pair", make_ctx([A, B, C]), "Which pair is closest?")
    assert len(lines) == 3
    assert "tree A2 and tree C1, 1.00 m apart" in lines[0] and "tree A1 and tree B1, 5.00 m apart" in lines[1]
    assert "tree B1 and tree C1" in lines[2] and f"{math.hypot(8, 4):.2f} m apart" in lines[2]


def test_nearest_pair_uses_the_two_layers_the_question_names() -> None:
    lines = sentences("nearest_pair", make_ctx([A, B, C]), "Distance between layers aaa and bbb at the closest?")
    assert len(lines) == 1 and "tree A1 and tree B1, 5.00 m apart" in lines[0]


def test_nearest_pair_of_exactly_two_layers_without_kind_words() -> None:
    lines = sentences("nearest_pair", make_ctx([B, C]), "Closest pair?")
    assert len(lines) == 1 and "tree B1 and tree C1" in lines[0]


def test_nearest_pair_of_one_layer_is_no_fact() -> None:
    assert sentences("nearest_pair", make_ctx([A]), "Closest pair?") == []


def test_genus_share_compares_three_layers() -> None:
    ctx = make_ctx([A, B, C], Mentions(genera=("Oak",)))
    lines = sentences("genus_share", ctx, "What share is Oak?")
    text = " ".join(lines)
    assert "1 of its 2 records (50.00%)" in text and "2 of its 3 records (66.67%)" in text
    assert "0 of its 1 records (0.00%)" in text
    assert any("lowest 0.00%" in line and "highest 66.67%" in line and "3 layers" in line for line in lines)


def test_genus_share_names_layers_without_kind_words_by_their_names() -> None:
    lines = sentences("genus_share", make_ctx([A, B], Mentions(genera=("Oak",))), "share of Oak?")
    assert any("aaa" in line and "bbb" in line for line in lines)


def test_street_facts_use_the_layers_that_hold_the_street_field_not_a_kind() -> None:
    ctx = make_ctx([A, B, C], Mentions(genera=("Oak",), min_count=2))
    top = sentences("street_top", ctx, "Rank the streets by tree count.")
    assert "Row, 3 of the 5 street-named records" in top[0]
    genus = sentences("street_genus", ctx, "Which street gives Oak its biggest share?")
    assert genus[0].startswith("Eligible street, highest Oak share: Row, 2 of 3")


def test_key_doc_counts_layers_without_saying_both() -> None:
    text = sentences("key_doc", make_ctx([A, B, C]), "Is it the key?")[0]
    assert "over 3 layers" in text and "both" not in text


def test_value_count_takes_the_named_layer_or_all_layers() -> None:
    ctx = make_ctx([A, B, C], Mentions(quoted=("Oak",), fields=("gen",)))
    every = sentences("value_count", ctx, 'Rows with gen exactly "Oak"?')
    assert [line.split(" with ")[0] for line in every] == ["Records of the layer aaa", "Records of the layer bbb",
                                                           "Records of the layer ccc"]
    named = sentences("value_count", ctx, 'Rows of layer bbb with gen exactly "Oak"?')
    assert len(named) == 1 and named[0].endswith(": 2.") and "layer bbb" in named[0]


# Point 6: a conclusion only when the figures in the same fact make it.

def test_genus_share_says_the_average_differs_only_when_it_does() -> None:
    differs = sentences("genus_share", make_ctx([A, B], Mentions(genera=("Oak",))), "overall share of Oak?")
    assert differs[0].startswith("The unweighted mean over layers (58.33%) differs from the overall share")
    even = make_layer("ddd", [("D1", "Oak", "X", 0, 0, 1), ("D2", "Elm", "X", 1, 0, 1)])
    even2 = make_layer("eee", [("E1", "Oak", "X", 0, 0, 1), ("E2", "Oak", "X", 1, 0, 1)])
    same = sentences("genus_share", make_ctx([even, even2], Mentions(genera=("Oak",))), "overall share of Oak?")
    assert not same[0].startswith("No") and "equals the pooled share" in same[0]
    assert "75.00%" in same[0] and "differs" not in same[0]


@pytest.mark.parametrize("second,verdict", [({"g1": 1, "g2": 2}, "same record in all 2"),
                                            ({"g1": 2, "g2": 1}, "different records in 2 of 2")])
def test_fid_join_concludes_only_from_the_shared_fid_counts(second, verdict) -> None:
    rows = [("A1", "Oak", "", 0, 0, 1), ("A2", "Elm", "", 1, 0, 1)]
    first = make_layer("aaa", rows, fids={"g1": 1, "g2": 2})
    other = make_layer("bbb", rows, fids=second)
    lines = sentences("fid_join", make_ctx([first, other]), "join on fid?")
    assert verdict in lines[1] and "row number" not in lines[1]


def test_zero_measure_reports_the_fields_it_checked_not_a_verdict() -> None:
    lines = sentences("zero_measure", make_ctx([A, B]), "zero crown?")
    assert "not a removal event" not in lines[-1]
    assert lines[-1].startswith("No field whose name or documentation mentions removal or status")
    assert "documented fields checked: id" in lines[-1]


def test_no_date_reports_the_fields_it_checked_not_a_verdict() -> None:
    line = sentences("no_date", make_ctx([A, B]), "when measured?")[0]
    assert "does not give a measurement date" not in line
    assert line.startswith("No field whose name or documentation mentions a date or a survey; documented fields "
                           "checked: id")


def test_geometry_kind_states_counts_and_documented_fields_only() -> None:
    lines = sentences("geometry_kind", make_ctx([A, B]), "shaded canopy polygons?")
    assert lines[0].startswith("5 of 5 records have a point location") and "no crown, canopy or shade" not in lines[0]
    assert all("is a model" not in line for line in lines)
    assert lines[-1].startswith("Fields whose name or documentation mentions an outline, polygon, shade or "
                                "shadow: none")


def test_label_counts_compare_the_label_total_with_the_genus_species_names() -> None:
    layer = make_layer("aaa", [("A1", "Oak", "", 0, 0, 1)])
    layer.records[0].values["sp"] = "Oak major"
    layer.records.append(Record("aaa", 2, {"id": "A2", "gen": "Oak", "sp": "Oak major 'Gold'", "crown": 1}, 1, 0))
    ctx = make_ctx([layer])
    ctx.reg.roles["species_latin"] = "sp"
    line = sentences("label_counts", ctx, "How many species?")[-1]
    assert "2 distinct sp labels: 1 contain a quote character" in line and "reduce to 1 distinct" in line
    assert "biological species" not in line


def test_nulls_state_counts_without_a_claim_about_the_native_field() -> None:
    layer = make_layer("aaa", [("A1", "Oak", "", 0, 0, 1)])
    layer.records[0].values["year"] = None
    layer.records[0].values["age"] = 5
    ctx = make_ctx([layer])
    ctx.reg.roles.update({"plant_year": "year", "age": "age"})
    joined = " ".join(sentences("nulls", ctx, "null year yet age present?"))
    assert "does not make" not in joined and "null year while age holds a value: 1 (A1)" in joined


def test_coverage_reports_matched_against_returned() -> None:
    part = make_layer("aaa", [("A1", "Oak", "", 0, 0, 1), ("A2", "Elm", "", 1, 0, 1)], matched="40")
    full = make_layer("bbb", [("B1", "Oak", "", 0, 0, 1)], matched="1")
    lines = sentences("coverage", make_ctx([part, full]), "city-wide coverage?")
    assert "not city-wide" not in lines[0] and "all inside a window" in lines[0]
    assert any("matched 40 features and returned 2 (a part of the matched features)" in line for line in lines)
    assert any("matched 1 features and returned 1 (all of them)" in line for line in lines)


def test_distinct_trees_say_same_or_different_sets_from_the_ids() -> None:
    layer = make_layer("aaa", [("A1", "Oak", "", 0, 0, 1)])
    other = LayerFile("SRC_o", "gpkg", "aaa", "aaa.gpkg", ["A1", "A9"], {}, None, None, CRS)
    layer.files.append(other)
    line = sentences("distinct_trees", make_ctx([layer]), "distinct?")[-1]
    assert "different id sets" in line and "not extra trees" not in line
    other.ids = ["A1"]
    line = sentences("distinct_trees", make_ctx([layer]), "distinct?")[-1]
    assert "the same id sets" in line and "not extra trees" not in line


# Point 5: the sentences describe the calculation in their own words.

def test_the_sentences_describe_the_calculation_not_the_wording_of_a_question() -> None:
    ctx = make_ctx([A, B], Mentions(ids=("A1",), radius=5.0, genera=("Oak",)))
    near = sentences("radius_count", ctx, "Number of points within 5 m of A1, A1 itself counted?")[0]
    assert near == ("Points at planar distance ≤ 5 m from tree A1 (boundary included, tree A1 itself at 0 m): 2 "
                    "(aaa 1, bbb 1).")
    single = sentences("genus_share", make_ctx([A], Mentions(genera=("Oak",))), "pooled Oak share?")[0]
    assert single.startswith("Oak over all layers together: 1 of 2 records") and "returned trees" not in single
    top = sentences("street_top", make_ctx([A, B, C]), "which street?")
    assert "whole-street inventory" not in " ".join(top) and "returned by the query" in top[1]
