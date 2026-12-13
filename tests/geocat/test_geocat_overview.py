"""The kind `overview`: record counts of named files, the number of a hits file, extents, date fields and the coordinate
fields; and how a file is named by a word of its file name."""

import pytest

from genai_skopje.geocat.geometry import CRS_TABLE
from geocatfixtures import GEOGRAPHIC, HITS_COUNT, PROJECTED, facts, first, recognized, sentences


@pytest.fixture
def rec(tmp_path):
    return recognized(tmp_path, "How many records does the ledger file hold?")


def test_counts_of_two_named_files_come_in_the_order_of_the_question(rec) -> None:
    found = facts(rec, "overview", "Give the number of records of the census file and of the ledger file.")
    assert [(f.value, f.unit) for f in found[:2]] == [(35, "count"), (30, "count")]
    assert found[0].sentence.startswith("The census file holds 35 records")
    assert all(f.topic == "overview" for f in found)


def test_counts_of_one_file_named_by_a_word_unique_to_its_name(rec) -> None:
    assert first(rec, "overview", "What is the total for the ledger file?").value == 30
    assert first(rec, "overview", "Count the entries of the outline drawing.").value == 4


def test_a_word_shared_by_several_file_names_names_none_of_them(rec) -> None:
    w = rec.world
    assert w.domain == {"points", "parts"}
    assert w.extract("the points files").point_files and w.extract("the points files").roles == ("S_reg", "S_inv")
    assert w.extract("the parts of a tree").roles == ()


def test_a_word_of_a_catalogue_title_is_a_domain_word_too(tmp_path) -> None:
    def mutate(docs):
        docs["Listing_Catalogue.json"]["result"]["title"] = "Ledger of trees"
    plain = recognized(tmp_path / "a", "How many records does the ledger file hold?")
    titled = recognized(tmp_path / "b", "What is known about QX-110?", mutate=mutate)
    assert "ledger" not in plain.world.domain
    assert "ledger" in titled.world.domain
    assert titled.world.extract("How many records has the ledger file?").roles == ()
    assert plain.world.extract("How many records has the ledger file?").roles == ("S_reg",)


def test_the_unique_word_of_a_name_works_whatever_the_name_is(tmp_path) -> None:
    renamed = recognized(tmp_path, "What is known about QX-110?", rename={"Ledger_Points.geojson": "Alpha_Layer.geojson"})
    assert renamed.world.extract("How many records has the alpha file?").roles == ("S_reg",)
    assert renamed.world.extract("How many records has the ledger file?").roles == ()


def test_a_number_equal_to_the_count_of_a_hits_file_names_it(rec) -> None:
    text = f"A listing shows {HITS_COUNT} features, but the ledger file holds fewer. What is the entry count of it?"
    found = facts(rec, "overview", text)
    assert found[0].value == HITS_COUNT and "numberOfFeatures" in found[0].sentence
    assert [f.value for f in found if f.name.startswith("hits number over")] == ["3.00"]


def test_a_number_that_is_no_hits_count_names_no_hits_file(rec) -> None:
    assert rec.world.extract("The report shows 91 features.").hits == ()
    assert rec.world.extract(f"The report shows {HITS_COUNT},0 features.").hits == ()


def test_the_hits_of_a_view_follow_the_view_by_the_words_of_their_names(rec) -> None:
    found = facts(rec, "overview", "How many features has the solid view?")
    assert found[0].value == 3
    assert found[1].value == HITS_COUNT


def test_the_ratio_of_hits_to_records_is_rounded_at_the_end(rec) -> None:
    found = facts(rec, "overview", f"The report lists {HITS_COUNT} features. How many records does the census file "
                                   f"hold in total?")
    ratio = next(f for f in found if f.name == "hits number over records of the census file")
    assert ratio.value == f"{HITS_COUNT / 35:.2f}" == "2.57"


def test_the_extent_of_a_file_is_given_in_degrees(rec) -> None:
    found = sentences(rec, "overview", "How many records does the ledger file hold?")
    assert any("longitude 7.440100 to 7.443000" in s and "(degrees)" in s for s in found)


def test_a_layer_that_declares_a_projected_crs_has_no_extent_fact(tmp_path) -> None:
    def mutate(docs):
        docs["Ledger_Points.geojson"]["crs"] = {"type": "name", "properties": {"name": PROJECTED}}
    declared = recognized(tmp_path, "How many records does the ledger file hold?", mutate=mutate)
    found = sentences(declared, "overview", "How many records does the ledger file hold?")
    assert found == ["The ledger file holds 30 records (point geometries)."]


def test_a_layer_that_declares_a_geographic_crs_keeps_its_extent(tmp_path) -> None:
    def mutate(docs):
        docs["Ledger_Points.geojson"]["crs"] = {"type": "name", "properties": {"name": GEOGRAPHIC}}
    declared = recognized(tmp_path, "How many records does the ledger file hold?", mutate=mutate)
    assert len(facts(declared, "overview", "How many records does the ledger file hold?")) == 2


def test_the_timestamp_field_is_read_as_a_date(rec) -> None:
    found = first(rec, "overview", "When was the ledger file stamped?")
    assert found.value == "2019-03-04 10:15" and found.unit == "date"
    assert "all 30 records" in found.sentence


def test_dates_of_a_field_with_few_values_are_listed(tmp_path) -> None:
    def mutate(docs):
        for i, feature in enumerate(docs["Ledger_Points.geojson"]["features"]):
            feature["properties"]["stamp"] = 20190304 if i < 20 else 20200101
    changed = recognized(tmp_path, "How many records does the ledger file hold?", mutate=mutate)
    found = first(changed, "overview", "On what date was the ledger file stamped?")
    assert found.value == 2 and "2019-03-04 for 20 records, 2020-01-01 for 10 records" in found.sentence


def test_the_projected_fields_are_found_by_their_values_and_checked_in_metres(rec) -> None:
    found = first(rec, "overview", "Census columns x and y against the point coordinates: what is the relation?")
    assert found.value == "x, y" and PROJECTED in found.sentence
    assert "within 0.01 m on 35 checked records" in found.sentence
    assert "in degrees" in found.sentence


def test_no_projected_fields_fact_without_a_projected_crs_in_the_context(tmp_path) -> None:
    bare = recognized(tmp_path, "How many records does the ledger file hold?", context="Round to two decimals.")
    assert bare.world.project is None
    found = facts(bare, "overview", "What links the x and y columns of the census file to its coordinates?")
    assert [f.name for f in found if f.name.startswith("projected")] == []
    assert found[0].value == 35


def test_no_projected_fields_fact_for_a_crs_the_table_does_not_know(tmp_path) -> None:
    unknown = next(f"EPSG:{n}" for n in range(1, 100000) if f"EPSG:{n}" not in CRS_TABLE)
    assert unknown not in CRS_TABLE
    odd = recognized(tmp_path, "How many records does the ledger file hold?", context=f"Planar measures in {unknown}.")
    found = facts(odd, "overview", "What links x and y of the census file to its coordinates?")
    assert [f.name for f in found if f.name.startswith("projected")] == []
    assert found[0].value == 35


def test_a_context_with_two_projected_systems_gives_no_planar_facts(tmp_path) -> None:
    other = next(code for code, entry in CRS_TABLE.items()
                 if entry.kind == "projected" and entry.unit == "metre" and code != PROJECTED
                 and entry.name != CRS_TABLE[PROJECTED].name)
    both = recognized(tmp_path, "How many records does the ledger file hold?", context=f"Use {PROJECTED} or {other}.")
    assert both.world.project is None


# --- the coordinate fit comes from entities, not from a word -----------------------------------------------------

def test_naming_one_of_the_fitting_fields_gives_the_coordinate_fact_and_the_overview_kind(rec) -> None:
    from genai_skopje.geocat.menu import sure_kinds_of
    part = "Do the values of y in the census file agree with the points?"
    assert "overview" in sure_kinds_of(rec.world, part, part)
    assert first(rec, "overview", part).value == "x, y"


def test_naming_the_projected_crs_without_an_anchor_gives_the_coordinate_fact(rec) -> None:
    from genai_skopje.geocat.menu import sure_kinds_of
    part = f"Which fields hold the {PROJECTED} values of the census points?"
    assert "overview" in sure_kinds_of(rec.world, part, part)
    assert first(rec, "overview", part).value == "x, y"


def test_the_word_coordinates_alone_decides_nothing(rec) -> None:
    from genai_skopje.geocat.menu import sure_kinds_of
    part = "What are the coordinates of the census file?"
    assert sure_kinds_of(rec.world, part, part) == []
    assert [f.name for f in facts(rec, "overview", part) if f.name.startswith("projected")] == []


def test_a_crs_named_together_with_an_anchor_is_no_coordinate_question(rec) -> None:
    part = f"Which census records are within 30 m of REG_QX-111 in {PROJECTED}?"
    assert [f.name for f in facts(rec, "overview", part) if f.name.startswith("projected")] == []
