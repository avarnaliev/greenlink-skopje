"""The kind `record_counts`: counting the records of one file with a value filter, an empty field or a year threshold;
the share, what remains, the most frequent value and a value counted in two fields. Columns are found by their values
(a year column, a genus column), never by their names."""

import pytest

from geocatfixtures import facts, first, recognized


@pytest.fixture
def rec(tmp_path):
    return recognized(tmp_path)


def names(found) -> list[str]:
    return [f.name for f in found]


# --- a value filter ----------------------------------------------------------------------------------------------

def test_count_of_the_records_with_a_value_in_a_field(rec) -> None:
    found = first(rec, "record_counts", "How many ledger entries are on Example Lane 7?")
    assert (found.value, found.unit) == (12, "count")
    assert found.sentence == ("In the ledger file, 12 of 30 records hold the value 'Example Lane 7' in field street; "
                              "18 do not.")


def test_count_with_a_value_named_in_another_shape_of_question(rec) -> None:
    found = first(rec, "record_counts", "Tell me the number of rows of the ledger that carry Sample Road 3.")
    assert found.value == 18


def test_a_value_count_always_carries_the_complement(rec) -> None:
    for part in ("If we leave out the rows marked Sample Road 3 from the ledger, how many are left?",
                 "How many ledger rows carry Sample Road 3?"):
        found = first(rec, "record_counts", part)
        assert found.value == 18
        assert found.sentence == ("In the ledger file, 18 of 30 records hold the value 'Sample Road 3' in field "
                                  "street; 12 do not.")


def test_the_complement_is_zero_when_every_record_holds_the_value(tmp_path) -> None:
    def mutate(docs):
        for feature in docs["Ledger_Points.geojson"]["features"]:
            feature["properties"]["street"] = "Example Lane 7"
    found = first(recognized(tmp_path, mutate=mutate), "record_counts", "How many ledger rows are on Example Lane 7?")
    assert found.value == 30 and found.sentence.endswith("in field street; 0 do not.")


def test_a_value_is_matched_exactly_and_names_its_field(rec) -> None:
    e = rec.world.extract("Records on Example Lane 7 in the ledger.")
    assert [(m.text, m.matches) for m in e.values] == [("Example Lane 7", (("S_reg", "street", "Example Lane 7"),))]


def test_no_count_for_a_value_in_the_ids_of_the_part(rec) -> None:
    assert rec.world.extract("What is known about QX-110?").values == ()


# --- years -------------------------------------------------------------------------------------------------------

def test_a_year_column_is_found_by_its_values(rec) -> None:
    w = rec.world
    ledger, census = w.by_label["S_reg"], w.by_label["S_inv"]
    assert w.year_field(ledger) == "plant_year" and w.year_field(census) == "plant_year"
    assert w.year_field(w.by_label["S_parts"]) is None
    assert ledger.year_columns() == ["plant_year"]


def test_a_column_of_other_numbers_is_no_year_column(tmp_path) -> None:
    def mutate(docs):
        for i, feature in enumerate(docs["Ledger_Points.geojson"]["features"]):
            feature["properties"]["plant_year"] = i * 1000
            feature["properties"]["built"] = 1900 + i if i % 2 else None
    changed = recognized(tmp_path, mutate=mutate, only=("S_reg", "S_cat"))
    assert changed.world.by_label["S_reg"].year_columns() == ["built"]


def test_share_of_a_year_threshold_among_a_filtered_group(rec) -> None:
    found = first(rec, "record_counts",
                  "Among ledger entries on Example Lane 7 with a known year, what share has a year since 2000?")
    assert found.value == 7
    assert found.sentence == ("Of the 12 records of the ledger file holding 'Example Lane 7' in field street, 11 have a "
                              "year in field plant_year; 7 of them have a year value at or after 2000 (7/11 = 63.64%).")


def test_share_with_another_shape_of_question(rec) -> None:
    found = first(rec, "record_counts", "What percentage of the Sample Road 3 trees were planted after 2010?")
    assert found.value == 13 and "(13/16 = 81.25%)" in found.sentence


def test_a_year_exactly_at_the_threshold_counts_for_or_later_and_not_for_after(rec) -> None:
    # record i has the year 1995 + i, so record 5 has exactly 2000
    at_or_after = first(rec, "record_counts", "Count the ledger entries whose year is at least 2000.")
    after = first(rec, "record_counts", "How many ledger records are newer than 2000, as a share?")
    before = first(rec, "record_counts", "How many ledger records have a year before 2000, as a share?")
    at_or_before = first(rec, "record_counts", "How many ledger records have a year that is 2000 or earlier, as a share?")
    assert [f.value for f in (at_or_after, after, before, at_or_before)] == [23, 22, 4, 5]
    assert "(23/27 = 85.19%)" in at_or_after.sentence


def test_thresholds_follow_each_other_in_the_order_of_the_part(rec) -> None:
    found = facts(rec, "record_counts", "Of the ledger file, count the entries since 2000, then those before 1998.")
    assert [f.value for f in found if f.name.startswith("records with a year value")] == [23, 2]


def test_records_without_a_year_value_in_a_group(rec) -> None:
    found = facts(rec, "record_counts", "On Example Lane 7, count the ledger rows, then count those with no year.")
    assert found[0].name == "records without plant_year" and found[0].value == 1
    assert found[0].keys == ("1", "12")
    assert "Of the 12 records" in found[0].sentence
    assert found[1].value == 12


def test_out_of_range_years_below_and_above_bounds_are_not_counted_as_missing(tmp_path) -> None:
    # In ledger(), Example Lane 7 has rows 1..12 (row 10 has None -> 1 empty, 11 years in 1996..2007).
    # Replace row 1 with 1665 (below YEAR_MIN=1700) and row 2 with 2200 (above YEAR_MAX=2100).
    def mutate(docs):
        feats = docs["Ledger_Points.geojson"]["features"]
        feats[0]["properties"]["plant_year"] = 1665
        feats[1]["properties"]["plant_year"] = 2200
    changed = recognized(tmp_path, mutate=mutate, only=("S_reg", "S_cat"))
    found = facts(changed, "record_counts",
                  "Among ledger entries on Example Lane 7 with a known year, what share has a year since 2000?")
    share_fact = found[0]
    missing_fact = next(f for f in found if f.name == "records without plant_year")
    # True missing count is still 1 (NOT 3!).
    assert missing_fact.value == 1
    assert "1 have no value in the year field plant_year (2 have a value outside 1700-2100)." in missing_fact.sentence
    assert missing_fact.keys == ("1", "12", "2")
    # Share fact reports 9 in 1700-2100 and explicitly notes 2 outside that range.
    assert share_fact.value == 7
    assert "9 have a year in 1700-2100 in field plant_year (2 have a value outside that range)" in share_fact.sentence
    assert "(7/9 = 77.78%)" in share_fact.sentence
    for item in (share_fact, missing_fact):
        assert all(k in item.sentence for k in item.keys)


def test_single_out_of_range_year_below_bound_uses_singular_and_keeps_missing_exact(tmp_path) -> None:
    def mutate(docs):
        docs["Ledger_Points.geojson"]["features"][0]["properties"]["plant_year"] = 1650
    changed = recognized(tmp_path, mutate=mutate, only=("S_reg", "S_cat"))
    found = facts(changed, "record_counts", "Of the ledger file, count the entries since 2000.")
    missing_fact = next(f for f in found if f.name == "records without plant_year")
    assert missing_fact.value == 3  # rows 10, 20, 30 only (row 1 is 1650, NOT missing)
    assert "3 have no value in the year field plant_year (1 has a value outside 1700-2100)." in missing_fact.sentence
    assert "26 have a year in 1700-2100 in field plant_year (1 has a value outside that range)" in found[0].sentence


def test_empty_year_column_of_a_whole_file_without_naming_the_field(rec) -> None:
    found = facts(rec, "record_counts", "Count the census rows with no year value.")
    assert found[0].value == 15
    assert found[0].sentence == ("In the census file, 15 of 35 records (42.86%) lack a value in field plant_year "
                                 "(null, empty text or absent).")


def test_empty_year_column_in_another_shape_of_question(rec) -> None:
    found = first(rec, "record_counts", "Which ledger records are missing a year?")
    assert found.value == 3 and "3 of 30 records (10.00%)" in found.sentence


def test_empties_split_by_id_prefix_when_one_prefix_holds_them_all(rec) -> None:
    found = facts(rec, "record_counts", "Count the census rows with no year value.")
    assert found[1].sentence == ("All 15 rows with no value are among the ids with prefix LID_; none of the rows with "
                                 "prefix REG_ lacks it.")
    assert found[1].value == "LID_"


def test_empties_split_by_id_prefix_when_two_prefixes_hold_them(tmp_path) -> None:
    def mutate(docs):
        docs["Census_Points.geojson"]["features"][0]["properties"]["plant_year"] = None
    changed = recognized(tmp_path, "Count the census rows with no year value.", mutate=mutate, only=("S_inv", "S_cat"))
    second = facts(changed, "record_counts", "Count the census rows with no year value.")[1]
    assert second.sentence == "The 16 rows with no value split by id prefix: REG_ 1 of 20, LID_ 15 of 15."


# --- an empty field named in the part ------------------------------------------------------------------------------

def test_empty_named_field_counts_all_records_and_the_geometry_they_still_hold(rec) -> None:
    found = facts(rec, "record_counts", "geom_extra seems to be empty throughout the ledger.")
    assert found[0].value == 30
    assert found[0].sentence == ("In the ledger file, 30 of 30 records (100.00%) lack a value in field geom_extra "
                                 "(null, empty text or absent).")
    assert found[1].sentence == ("Field geom_extra has no value in any record of the ledger file; 30 of 30 records "
                                 "carry a geometry (30 of type Point).")


def test_empty_named_field_in_another_shape_of_question(rec) -> None:
    found = first(rec, "record_counts", "Is note_x null for many census rows?")
    assert found.value == 8


def test_a_filled_field_is_not_an_empty_field(rec) -> None:
    found = first(rec, "record_counts", "Is quality missing for any ledger rows?")
    assert found.value == 0 and "0 of 30 records (0.00%)" in found.sentence


# --- the most frequent value ---------------------------------------------------------------------------------------

def test_most_frequent_value_of_the_genus_column_found_by_value_shape(rec) -> None:
    w = rec.world
    assert w.taxonomy(w.by_label["S_reg"]) == [("genus_lat", "name_lat")]
    found = first(rec, "record_counts", "Among ledger entries on Example Lane 7, which type of tree is most common?")
    assert found.value == "Fictusia"
    assert found.sentence == ("Among the 12 records of the ledger file holding 'Example Lane 7' in field street, the "
                              "most frequent value of field genus_lat is 'Fictusia' with 5 records, then 'Nemora' with 4, "
                              "then 'Zorbia' with 3.")


def test_most_frequent_value_in_another_shape_of_question(rec) -> None:
    found = facts(rec, "record_counts", "In the ledger, which kind of tree is most frequent among the North rows?")
    assert [f.value for f in found[:2]] == ["Fictusia", "Fictusia brevis"]


def test_most_frequent_value_of_a_named_field(rec) -> None:
    found = first(rec, "record_counts", "Which quality is most common among the ledger rows on Sample Road 3?")
    assert found.name == "most frequent quality" and found.value == "good"


def test_a_column_with_names_that_are_not_two_words_is_no_genus_column(tmp_path) -> None:
    def mutate(docs):
        for feature in docs["Ledger_Points.geojson"]["features"]:
            feature["properties"]["name_lat"] = feature["properties"]["genus_lat"]
    changed = recognized(tmp_path, mutate=mutate, only=("S_reg", "S_cat"))
    assert changed.world.taxonomy(changed.world.by_label["S_reg"]) == []


# --- a value counted in two fields ---------------------------------------------------------------------------------

def test_a_value_counted_in_two_named_fields_and_the_rows_where_they_differ(rec) -> None:
    found = facts(rec, "record_counts", "The counts of V differ between kind_a and status_b in the ledger.")
    assert found[0].sentence == ("In the ledger file, the value 'W' is held by 15 records in field kind_a and by 15 "
                                 "records in field status_b.")
    assert [f.value for f in found if f.name.startswith("rows with")] == [3]
    assert found[1].value == "15; 12"


def test_two_fields_that_agree_everywhere_report_no_differing_row(tmp_path) -> None:
    def mutate(docs):
        for feature in docs["Ledger_Points.geojson"]["features"]:
            feature["properties"]["status_b"] = feature["properties"]["kind_a"]
    changed = recognized(tmp_path, mutate=mutate, only=("S_reg", "S_cat"))
    found = facts(changed, "record_counts", "Compare kind_a with status_b in the ledger.")
    assert found[-1].value == 0 and found[-1].name == "differing rows"


def test_two_fields_without_a_shared_value_give_no_fact(rec) -> None:
    assert facts(rec, "record_counts", "Compare district with quality in the ledger.") == []


# --- what the kind does not do -------------------------------------------------------------------------------------

def test_no_facts_without_a_value_a_field_or_a_threshold(rec) -> None:
    assert facts(rec, "record_counts", "Count the ledger file.") == []


def test_every_ref_of_a_count_can_be_located(rec) -> None:
    for fact in facts(rec, "record_counts", "How many ledger entries on Example Lane 7 have no year, as a share of 2000?"):
        assert all(rec.locate(ref) is not None for ref in fact.refs)
