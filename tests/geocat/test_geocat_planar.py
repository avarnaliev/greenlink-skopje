"""The kinds `distance` (records within a radius of an anchor, a share among them, the nearest record) and `polygons`
(areas and validity). Planar facts need a verified projected CRS in metres in the Context and layers in lon/lat."""

import pytest

from genai_skopje.geocat import geometry
from genai_skopje.geocat.menu import sure_kinds_of
from genai_skopje.geocat.kinds import metric_ok
from geocatfixtures import (GEOGRAPHIC, LAT, LON0, PROJECTED, LEDGER_ROWS, STEP, drawing, facts, first, projected,
                          recognized, sentences)

ANCHOR = 10


def metres(i: int) -> float:
    """The planar distance of record i of the ledger to record QX-110, computed from the points directly."""
    return geometry.distance(projected(ANCHOR), projected(i))


def on(tmp_path, part: str, kind: str, **kw):
    return facts(recognized(tmp_path, part, **kw), kind, part)


@pytest.fixture
def rec(tmp_path):
    return recognized(tmp_path)


# --- distance: a radius ------------------------------------------------------------------------------------------

def test_records_within_a_radius_include_the_anchor_itself(tmp_path) -> None:
    found = on(tmp_path, "Which ledger records lie within 0 m of QX-110?", "distance")
    assert found[0].value == 1 and found[0].name == "records at 0 m or less from QX-110"


def test_a_record_exactly_at_the_radius_is_in_and_one_a_hair_beyond_is_out(tmp_path) -> None:
    radius = metres(15)
    at_radius = [i for i in range(1, LEDGER_ROWS + 1) if metres(i) == radius]
    assert 15 in at_radius
    inside = [i for i in range(1, LEDGER_ROWS + 1) if metres(i) <= radius]
    just_inside = radius - 1e-6
    asked = lambda r: first(recognized(tmp_path, f"Count the ledger records within {r!r} m of QX-110."), "distance",
                            f"Count the ledger records within {r!r} m of QX-110.")
    assert asked(radius).value == len(inside)
    assert asked(just_inside).value == len(inside) - len(at_radius)


def test_the_radius_count_in_another_shape_of_question(tmp_path) -> None:
    found = first(recognized(tmp_path, "Imagine auditing each ledger entry no farther than 20 m from QX-110."), "distance",
                  "Imagine auditing each ledger entry no farther than 20 m from QX-110.")
    assert found.value == sum(metres(i) <= 20 for i in range(1, LEDGER_ROWS + 1)) == 5
    assert found.sentence == ("5 records of the ledger file are at a planar distance of at most 20 m from QX-110 in "
                              f"{PROJECTED} (QX-110 itself counts, and so does a record at exactly 20 m).")


def test_the_anchor_is_found_in_the_file_that_holds_it_as_written(tmp_path) -> None:
    part = "Which census records are within 30 m of REG_QX-111?"
    found = on(tmp_path, part, "distance")
    assert found[0].sentence.startswith("4 records of the census file")


def test_a_year_threshold_is_counted_among_the_selected_records_first(tmp_path) -> None:
    part = "Within 20 m of QX-110, what share of the selected ledger entries has a year since 2000?"
    found = on(tmp_path, part, "distance")
    assert found[0].sentence == "Among those 5 records, 4 (80.00%) carry a year value at or after 2000 in field plant_year."
    assert found[0].value == 4 and found[1].value == 5


def test_a_year_exactly_at_the_threshold_counts_among_the_selected_records(tmp_path) -> None:
    # records 8 to 12 are selected; record 9 has exactly 2004
    at = on(tmp_path, "Within 20 m of QX-110, how many ledger entries are from 2004 or later?", "distance")[0]
    after = on(tmp_path, "Within 20 m of QX-110, how many ledger entries are newer than 2004?", "distance")[0]
    assert (at.value, after.value) == (3, 2)


def test_out_of_range_year_inside_distance_radius_is_noted_explicitly(tmp_path) -> None:
    def mutate(docs):
        # record 8 (index 7) is inside 20 m of QX-110
        docs["Ledger_Points.geojson"]["features"][7]["properties"]["plant_year"] = 1650
    part = "Within 20 m of QX-110, what share of the selected ledger entries has a year since 2000?"
    found = on(tmp_path, part, "distance", mutate=mutate)[0]
    assert "(1 has a value outside 1700-2100)" in found.sentence


# --- distance: the nearest record ----------------------------------------------------------------------------------

def test_the_nearest_other_record_and_its_distance(tmp_path) -> None:
    part = "Which other ledger record is nearest to QX-110?"
    found = on(tmp_path, part, "distance")
    best = min((metres(i), i) for i in range(1, LEDGER_ROWS + 1) if i != ANCHOR)
    assert found[0].value == f"{best[0]:.2f}" and found[0].unit == "m"
    assert found[0].sentence.startswith(f"Of the other records of the ledger file, QX-1{ANCHOR + 1}")
    assert len(found) == 1


def test_the_nearest_record_in_another_shape_of_question(tmp_path) -> None:
    found = on(tmp_path, "How far is the closest ledger neighbour of QX-130?", "distance")
    assert found[0].sentence.startswith("Of the other records of the ledger file, QX-129")
    assert found[0].refs[0].row == 29


def test_a_radius_and_the_nearest_record_come_together_in_the_order_of_the_part(tmp_path) -> None:
    found = on(tmp_path, "Within 20 m of QX-110, which ledger record is nearest?", "distance")
    assert [f.name for f in found] == ["closest record to QX-110", "records at 20 m or less from QX-110"]


def test_the_decimals_of_the_context_are_used(tmp_path) -> None:
    found = on(tmp_path, "Which other ledger record is nearest to QX-110?", "distance",
               context=f"Planar measures in {PROJECTED}; round to 3 decimals.")
    assert len(found[0].value.split(".")[1]) == 3


# --- planar measures only for a verified metre CRS -----------------------------------------------------------------

def test_no_distance_without_a_projected_crs_in_the_context(tmp_path) -> None:
    part = "Which ledger records are within 20 m of QX-110?"
    bare = recognized(tmp_path, part, context="Round to two decimals.")
    assert facts(bare, "distance", part) == [] and "distance" not in sure_kinds_of(bare.world, part, part)


def test_no_distance_when_a_layer_declares_another_crs(tmp_path) -> None:
    def mutate(docs):
        docs["Ledger_Points.geojson"]["crs"] = {"type": "name", "properties": {"name": PROJECTED}}
    part = "Which ledger records are within 20 m of QX-110?"
    declared = recognized(tmp_path, part, mutate=mutate)
    assert facts(declared, "distance", part) == [] and "distance" not in sure_kinds_of(declared.world, part, part)


def test_distance_when_a_layer_declares_the_geographic_crs(tmp_path) -> None:
    def mutate(docs):
        docs["Ledger_Points.geojson"]["crs"] = {"type": "name", "properties": {"name": GEOGRAPHIC}}
    part = "Which ledger records are within 20 m of QX-110?"
    declared = recognized(tmp_path, part, mutate=mutate)
    assert facts(declared, "distance", part)[0].value == 5


def test_a_radius_without_an_anchor_gives_no_distance_fact(tmp_path) -> None:
    part = "Which ledger records are within 20 m of each other?"
    assert on(tmp_path, part, "distance") == []


# --- polygons: areas -----------------------------------------------------------------------------------------------

def area(ident: str) -> float:
    feature = next(f for f in drawing()["features"] if f["properties"]["tree_no"] == ident)
    return geometry.planar_area(feature["geometry"], geometry.projector(f"Planar measures in {PROJECTED}."))


def test_the_area_of_a_named_polygon(tmp_path) -> None:
    found = on(tmp_path, "What area does the outline drawing give for QX-101?", "shapes")
    assert found[0].value == f"{area('QX-101'):.2f}" and found[0].unit == "m²"
    assert found[0].sentence == (f"In the outline drawing file, the polygon of QX-101 covers {area('QX-101'):.2f} m² "
                                 f"(planar, {PROJECTED}).")


def test_the_largest_of_three_named_polygons_comes_first(tmp_path) -> None:
    found = on(tmp_path, "Of QX-101, QX-102 and QX-103 in the outline drawing, name the largest area.", "shapes")
    assert found[0].name == "largest polygon" and found[0].value == "QX-103"
    assert found[0].sentence == f"Of the named polygon features, QX-103 has the largest area, {area('QX-103'):.2f} m²."
    assert [f.value for f in found[1:]] == [f"{area(i):.2f}" for i in ("QX-101", "QX-102", "QX-103")]


def test_the_smallest_in_another_shape_of_question(tmp_path) -> None:
    found = first(recognized(tmp_path, "Name the smallest area among QX-101, QX-102, QX-103 of the outline drawing."),
                  "shapes", "Name the smallest area among QX-101, QX-102, QX-103 of the outline drawing.")
    assert found.value == "QX-102"


def test_the_difference_is_computed_from_unrounded_areas(tmp_path) -> None:
    found = on(tmp_path, "By how much is QX-103 larger in area than QX-101 in the outline drawing?", "shapes")
    diff = area("QX-103") - area("QX-101")
    assert found[0].value == f"{diff:.2f}" and found[0].name == "area of QX-103 minus area of QX-101"


def test_a_polygon_id_that_is_not_in_the_drawing_gives_no_area(tmp_path) -> None:
    part = "What is the area of QX-120?"
    rec_ = recognized(tmp_path, part)
    assert facts(rec_, "shapes", part) == [] and "shapes" not in sure_kinds_of(rec_.world, part, part)


def test_no_area_without_a_projected_crs(tmp_path) -> None:
    part = "What area does the outline drawing give for QX-101?"
    bare = recognized(tmp_path, part, context="No system is named.")
    assert facts(bare, "shapes", part) == []


# --- polygons: validity --------------------------------------------------------------------------------------------

def test_the_polygon_that_fails_is_listed_with_its_reason(tmp_path) -> None:
    found = on(tmp_path, "Does any polygon of the outline drawing fail a validity check?", "shapes")
    assert found[0].value == 1 and found[0].name == "failing polygon features of the outline drawing file"
    assert found[0].sentence.startswith("The validity test fails for 1 of the 4 polygon features of the outline drawing file: QX-104 (")
    assert found[1].name == "problems of QX-104" and "self-intersection" in found[1].value


def test_validity_in_another_shape_of_question(tmp_path) -> None:
    found = first(recognized(tmp_path, "Validate the outline drawing in the projected system."), "shapes",
                  "Validate the outline drawing in the projected system.")
    assert found.value == 1


def test_a_drawing_without_a_defect_passes(tmp_path) -> None:
    def mutate(docs):
        docs["Outline_Drawing.geojson"]["features"].pop()
    part = "Is every outline drawing polygon valid?"
    found = facts(recognized(tmp_path, part, mutate=mutate), "shapes", part)
    assert found[0].sentence == "All 3 polygon features of the outline drawing file pass the validity test."


def test_a_view_with_z_is_checked_when_it_is_named_by_role_and_not_otherwise(tmp_path) -> None:
    for n, part in enumerate(("Are the polygons of the solid view valid?", "Are the polygons of the parts view valid?")):
        found = facts(recognized(tmp_path / f"p{n}", part), "shapes", part)
        assert found[0].name == "passing polygon features of the solid view file"
        assert found[0].sentence == "All 3 polygon features of the solid view file pass the validity test."
    flat = "Is QX-101 valid?"
    named = facts(recognized(tmp_path / "ids", flat), "shapes", flat)
    assert [f.name for f in named][0] == "failing polygon features of the outline drawing file"
    assert all("view file" not in f.sentence for f in named)


def test_a_polygon_id_is_enough_to_name_the_collection_for_validity(tmp_path) -> None:
    part = "Is QX-104 valid?"
    found = facts(recognized(tmp_path, part), "shapes", part)
    assert found[0].name == "failing polygon features of the outline drawing file" and found[0].value == 1
    assert sure_kinds_of(recognized(tmp_path / "b", part).world, part, part)[0] == "shapes"


def test_a_validity_word_without_a_polygon_entity_decides_nothing(tmp_path) -> None:
    part = "Is the ledger file valid?"
    rec_ = recognized(tmp_path, part)
    assert facts(rec_, "shapes", part) == [] and "shapes" not in sure_kinds_of(rec_.world, part, part)
    part = "Is QX-110 valid?"
    rec_ = recognized(tmp_path / "b", part)
    assert facts(rec_, "shapes", part) == [] and "shapes" not in sure_kinds_of(rec_.world, part, part)


def facets(*rings):
    """Features of the parts view whose rings (lists of (lon, lat, z)) are given."""
    return [{"type": "Feature", "properties": {"tree_no": f"QX-{200 + n}", "part_name": "Stem", "height_total": 1.0},
             "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in r]]}} for n, r in enumerate(rings)]


TWO_POINTS = [(LON0, LAT, 0.0), (LON0 + STEP, LAT, 1.0), (LON0, LAT, 0.0)]
THREE_POINTS = [(LON0, LAT, 0.0), (LON0 + STEP, LAT, 1.0), (LON0, LAT + STEP, 2.0), (LON0, LAT, 0.0)]
BOWTIE = [(LON0, LAT, 0.0), (LON0 + STEP, LAT + STEP, 1.0), (LON0 + STEP, LAT, 2.0), (LON0, LAT + STEP, 3.0),
          (LON0, LAT, 0.0)]
VIEW_PART = "Are the polygons of the solid view valid?"


def with_facets(*rings):
    def mutate(docs):
        docs["Parts_Solid_View.geojson"]["features"] += facets(*rings)
    return mutate


def test_a_facet_with_exactly_three_distinct_points_is_tested(tmp_path) -> None:
    found = facts(recognized(tmp_path, VIEW_PART, mutate=with_facets(THREE_POINTS)), "shapes", VIEW_PART)
    assert found[0].sentence == "All 4 polygon features of the solid view file pass the validity test."


def test_a_facet_with_two_distinct_points_is_left_out_and_the_fact_says_so(tmp_path) -> None:
    found = facts(recognized(tmp_path, VIEW_PART, mutate=with_facets(TWO_POINTS)), "shapes", VIEW_PART)
    assert found[0].sentence == ("All 3 tested polygon features of the solid view file pass the validity test. 1 facet with fewer "
                                 "than 3 distinct points was not tested.")
    assert found[0].value == 3


def test_several_degenerate_facets_are_counted_and_a_failing_polygon_is_still_listed(tmp_path) -> None:
    found = facts(recognized(tmp_path, VIEW_PART, mutate=with_facets(
        TWO_POINTS, TWO_POINTS, [(LON0, LAT, 0.0)] * 4, BOWTIE)), "shapes", VIEW_PART)
    assert found[0].value == 1 and found[0].name == "failing polygon features of the solid view file"
    assert found[0].sentence.startswith("The validity test fails for 1 of the 4 tested polygon features of the solid view file: row 7 (")
    assert found[0].sentence.endswith(" 3 facets with fewer than 3 distinct points were not tested.")


def test_a_view_of_only_degenerate_facets_says_nothing_was_tested(tmp_path) -> None:
    def mutate(docs):
        docs["Parts_Solid_View.geojson"]["features"] = facets(TWO_POINTS, TWO_POINTS)
    found = facts(recognized(tmp_path, VIEW_PART, mutate=mutate), "shapes", VIEW_PART)
    assert found[0].value == 0
    assert found[0].sentence == ("No polygon of the solid view file was tested: 2 facets with fewer than 3 distinct points "
                                 "were not tested.")


# --- no planar fact for numbers that cannot be lon/lat -----------------------------------------------------------

def planar_numbers(docs) -> None:
    for i, feature in enumerate(docs["Ledger_Points.geojson"]["features"]):
        feature["geometry"] = {"type": "Point", "coordinates": [2600000.0 + i, 1200000.0]}


def test_a_layer_without_a_declared_crs_but_with_planar_numbers_gives_no_planar_fact(tmp_path) -> None:
    part = "Which ledger records are within 20 m of QX-110?"
    rec_ = recognized(tmp_path, part, mutate=planar_numbers)
    assert facts(rec_, "distance", part) == [] and "distance" not in sure_kinds_of(rec_.world, part, part)
    assert sentences(rec_, "overview", "How many records does the ledger file hold?") == [
        "The ledger file holds 30 records (point geometries)."]


def test_the_last_valid_degrees_are_planar_and_one_hair_beyond_are_not(tmp_path) -> None:
    part = "Which ledger records are within 20 m of QX-110?"

    def at_edge(lon, lat):
        def mutate(docs):
            for feature in docs["Ledger_Points.geojson"]["features"]:
                feature["geometry"] = {"type": "Point", "coordinates": [lon, lat]}
        return mutate
    inside = recognized(tmp_path / "in", part, mutate=at_edge(180.0, 90.0))
    assert metric_ok(inside.world, [inside.world.by_label["S_reg"]])
    beyond_lon = recognized(tmp_path / "lon", part, mutate=at_edge(180.0000001, 0.0))
    beyond_lat = recognized(tmp_path / "lat", part, mutate=at_edge(0.0, 90.0000001))
    assert not metric_ok(beyond_lon.world, [beyond_lon.world.by_label["S_reg"]])
    assert not metric_ok(beyond_lat.world, [beyond_lat.world.by_label["S_reg"]])


def test_a_part_that_looks_up_a_field_number_is_not_a_validity_check(tmp_path) -> None:
    part = "Compare row_no 1 across the files: could these be the same polygon in the outline drawing?"
    assert "shapes" not in sure_kinds_of(recognized(tmp_path, part).world, part, part)
