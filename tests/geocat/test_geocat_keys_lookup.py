"""The kinds `id_keys` (id prefix groups, key comparison after stripping a prefix) and `record_lookup` (the record a part
points to by id or by a field with a number, with its numeric attributes and the Z span of a part)."""

import pytest

from genai_skopje.families.provider import NotRecognized
from genai_skopje.geocat.menu import sure_kinds_of
from geocatfixtures import facts, first, recognized, sentences

STRIPPED = ("Comparing as exact strings the REG_ ids of the census file with the prefix removed (field inv_id) and "
            "the values of field tree_no of the ledger file")


@pytest.fixture
def rec(tmp_path):
    return recognized(tmp_path)


# --- id_keys: groups ---------------------------------------------------------------------------------------------

def test_ids_split_by_prefix_with_the_groups_in_the_order_of_the_part(rec) -> None:
    found = first(rec, "id_keys", "How many census ids start with each prefix, REG_ and LID_?")
    assert found.sentence == "In the census file, the ids (field inv_id) split by prefix: 20 start with REG_; 15 start with LID_ (of 35 records)."
    swapped = first(rec, "id_keys", "How many census ids start with each prefix, LID_ and REG_?")
    assert swapped.value == "15 start with LID_; 20 start with REG_"


def test_ids_split_by_prefix_in_another_shape_of_question(rec) -> None:
    found = first(rec, "id_keys", "Count the LID_ ids of the census file.")
    assert found.value == "15 start with LID_"


def test_fields_that_tell_the_groups_apart(rec) -> None:
    found = sentences(rec, "id_keys", "How many census ids start with each prefix, REG_ and LID_?")
    assert found[1] == "In the census file, field lot_uuid has no value in any of the 20 REG_ rows and a value in all 15 LID_ rows."
    assert found[2] == "In the census file, field plant_year has a value in all 20 REG_ rows and none in any of the 15 LID_ rows."
    assert found[3] == "In the census file, field origin differs between the two groups: REG_ rows have 'survey' (20); LID_ rows have 'laser' (15)."


def test_a_single_prefix_is_set_against_the_rows_with_another_prefix(rec) -> None:
    found = sentences(rec, "id_keys", "How many census ids start with REG_?")
    assert found[1] == ("In the census file, field lot_uuid has no value in any of the 20 REG_ rows and a value in all "
                        "15 rows with another prefix.")


def test_a_value_that_is_no_prefix_of_any_file_gives_no_group(rec) -> None:
    part = "How many ids start with ZZ_?"
    assert rec.world.extract(part).prefixes == ()
    assert "id_keys" not in sure_kinds_of(rec.world, part, part)


# --- id_keys: key comparison -------------------------------------------------------------------------------------

def test_keys_after_stripping_a_prefix_against_a_field_of_another_file(rec) -> None:
    part = "Drop REG_ from the census ids, then match them against tree_no of the ledger. What is the overlap?"
    found = facts(rec, "id_keys", part)
    assert found[0].sentence == f"{STRIPPED}: 15 are found in both; 15 solely in the ledger file; 5 solely among the REG_ ids of the census file."
    assert [f.value for f in found[1:4]] == [15, 15, 5]
    assert found[1].sentence.endswith("15 are found in both.")
    assert found[2].sentence.endswith("15 appear solely in the ledger file.")
    assert found[3].sentence.endswith("5 appear solely among the REG_ ids of the census file.")


def test_key_comparison_in_another_shape_of_question(rec) -> None:
    found = first(rec, "id_keys", "Which of the keys of REG_ in the census do not exist as tree_no in the ledger file?")
    assert found.value == 15 and found.name == "key comparison"


def test_a_repeated_key_is_reported_as_a_duplicate(tmp_path) -> None:
    def mutate(docs):
        docs["Ledger_Points.geojson"]["features"][0]["properties"]["tree_no"] = "QX-111"
    changed = recognized(tmp_path, mutate=mutate)
    found = facts(changed, "id_keys", "Compare the REG_ census ids with tree_no in the ledger.")
    assert next(f for f in found if f.name == "duplicate keys").sentence == ("Duplicates: 0 extra rows of the census file share a REG_ key with another row; 1 "
                                  "extra rows of the ledger file share a value of tree_no with another row.")


def test_the_prefix_group_is_found_in_every_file_that_has_it(rec) -> None:
    e = rec.world.extract("the REG_ ids and tree_no")
    assert e.prefixes == ("REG_",) and [m.low for m in e.fields] == ["tree_no"]


def test_the_prefix_is_removed_exactly_once(tmp_path) -> None:
    def mutate(docs):
        features = docs["Census_Points.geojson"]["features"]
        features[0]["properties"]["inv_id"] = "REG_REG_QX-111"
    changed = recognized(tmp_path, mutate=mutate)
    found = first(changed, "id_keys", "Strip REG_ from the census ids and compare with tree_no of the ledger.")
    assert found.value == 14


# --- record_lookup: by id ------------------------------------------------------------------------------------------

def test_z_span_of_the_part_a_value_selects(rec) -> None:
    found = facts(rec, "record_lookup", "For QX-101, how tall is the Stem part?")
    assert found[0].sentence == ("In the solid view file, the geometry of the Stem part of QX-101 reaches from its lowest to its "
                                 "highest Z by 3.00 m.")
    assert (found[0].value, found[0].unit) == ("3.00", "m")


def test_z_span_of_another_part_in_another_shape_of_question(rec) -> None:
    found = first(rec, "record_lookup", "What is the vertical reach of the Canopy of QX-101?")
    assert found.value == "6.50"


def test_z_span_of_a_record_with_one_feature_names_its_row(rec) -> None:
    found = first(rec, "record_lookup", "Give the Z span of QX-102.")
    assert found.value == "5.25" and "the feature QX-102 (row 3)" in found.sentence


def test_numeric_attributes_of_the_record_in_each_file_that_holds_it(rec) -> None:
    found = sentences(rec, "record_lookup", "Show what is recorded for QX-101.")
    assert "In the ledger file, the record QX-101 has the numeric attributes row_no 1, plant_year 1996, height_m 5.5, stamp 201903041015." in found
    assert "In the solid view file, the record QX-101 has the numeric attributes height_total 3.0." in found


def test_the_attributes_come_before_the_span_when_the_part_names_no_id_and_no_value(tmp_path) -> None:
    whole = "For QX-101, how tall is the Stem part? Compare it with the other numbers on record."
    found = recognized(tmp_path, whole)
    second = facts(found, "record_lookup", "Compare it with the other numbers on record.")
    assert second[0].name == "numeric attributes of QX-101"
    assert any(f.name == "Z span of QX-101" for f in second)


def test_an_id_is_taken_first_from_the_file_that_holds_it_as_written(tmp_path) -> None:
    found = on(tmp_path, "Show the attributes of REG_QX-111.")[0]
    assert found.sentence.startswith("In the census file, the record REG_QX-111")


def test_an_id_that_is_in_no_file_names_nothing_of_the_data(tmp_path) -> None:
    with pytest.raises(NotRecognized) as error:
        recognized(tmp_path, "Show the attributes of QX-999.")
    assert error.value.code == "no_entities"


def on(tmp_path, part: str, kind: str = "record_lookup"):
    """The facts of a kind for a part that is the whole question too (nothing is inherited from another sentence)."""
    return facts(recognized(tmp_path, part), kind, part)


def test_a_number_alone_is_no_id(rec) -> None:
    assert rec.world.extract("Show record 101.").ids == ()


# --- record_lookup: by a field and a number ---------------------------------------------------------------------

def test_the_row_with_a_number_in_a_field_of_each_file(tmp_path) -> None:
    found = on(tmp_path, "Look at row_no 3 in each file.")
    assert found[0].sentence == "The two rows carry ids that differ: QX-103 in the ledger file and REG_QX-113 in the census file."
    assert found[0].value is False
    assert found[1].sentence == "In the ledger file, the row with row_no 3 has tree_no QX-103 (street Example Lane 7)."
    assert found[2].sentence == "In the census file, the row with row_no 3 has inv_id REG_QX-113 (origin survey)."


def test_the_rows_agree_when_their_ids_are_the_same_after_removing_a_prefix(tmp_path) -> None:
    def mutate(docs):
        docs["Census_Points.geojson"]["features"][2]["properties"]["inv_id"] = "REG_QX-103"
    part = "Look at row_no 3 in each file."
    found = facts(recognized(tmp_path, part, mutate=mutate), "record_lookup", part)[0]
    assert found.sentence == "The two rows have the same id QX-103." and found.value is True


def test_the_field_shared_by_the_files_is_reported_as_a_candidate_key(tmp_path) -> None:
    found = on(tmp_path, "Look at row_no 3 in each file.")
    shared = [f for f in found if f.name.startswith("values of")]
    assert shared[0].name == "values of row_no shared" and shared[0].value == 30


def test_a_lookup_in_another_shape_of_question(tmp_path) -> None:
    found = on(tmp_path, "Is the row where row_no equals 5 the same record in both files?")[0]
    assert "QX-105" in found.sentence and "REG_QX-115" in found.sentence


def test_a_field_with_one_repeated_value_is_no_key_for_a_lookup(rec) -> None:
    part = "Look at stamp 201903041015 in each file."
    assert "record_lookup" not in sure_kinds_of(rec.world, part, part)


def test_a_number_that_no_row_holds_gives_nothing(tmp_path) -> None:
    assert on(tmp_path, "Look at row_no 999 in each file.") == []
