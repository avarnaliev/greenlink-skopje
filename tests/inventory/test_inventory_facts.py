"""The facts of the inventory family, each kind with the numbers worked out by hand from the invented lamp posts of
invfixtures (24 records). Counts of the records: Kind Lantern 10, Bollard 7, Pillar 7; Ward Riverside 8, Hilltop 8,
Marketplace 8. Hgt_m has 2 nulls and 3 zeros; its 22 values add up to 60.5."""

import tempfile
from decimal import Decimal
from pathlib import Path

import pytest

from genai_skopje.inventory import docs
from genai_skopje.inventory.facts import mean_of, percent, shown_text, stored, two_places
from invfixtures import NBSP, folder, inventory, question, records, settings
from genai_skopje.inventory.provider import InventoryProvider
from packing.packingfixtures import src


@pytest.fixture(scope="module")
def rec(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("lamps")
    data_dir, sources = folder(root)
    return InventoryProvider().recognize(question("Hgt_m of Lantern"), sources, data_dir, (), settings())


def sentences(rec, kind: str, part: str, limit: int = 8) -> list[str]:
    return [fact.sentence for fact in rec.facts_for(kind, part, None, limit)]


# Numbers.

def test_means_are_rounded_half_up_from_the_exact_decimals() -> None:
    assert two_places(mean_of([2.0, 2.01])) == "2.01"
    assert two_places(mean_of([1, 2])) == "1.50"
    assert two_places(mean_of([0.1, 0.2, 0.3])) == "0.20"
    assert two_places(Decimal("-0.004")) == "0.00"
    assert percent(1, 8) == "12.50" and percent(2, 3) == "66.67" and percent(0, 5) == "0.00"


def test_stored_values_and_texts_are_shown_as_the_file_holds_them() -> None:
    assert [stored(value) for value in (6.0, 0, 12, None, "x")] == ["6.0", "0", "12", "null", "x"]
    assert shown_text("Oak") == '"Oak"' and shown_text(None) == "null"
    assert shown_text("  ") == 'blank ("  ")' and shown_text("") == 'blank ("")'
    assert shown_text(NBSP) == f'"{NBSP}"'


# stats.

def test_stats_over_all_records_gives_the_count_the_raw_mean_the_mean_above_zero_and_the_range(rec) -> None:
    assert sentences(rec, "stats", "What is the mean Hgt_m?") == [
        "Mean of Hgt_m over all records (24 records): 2.75 (mean of all 22 values, zeros included; records without a value: 2).",
        "Mean of Hgt_m over all records keeping only values above 0: 3.18 across 19 values; keeping only values "
        "above 0 removes 5 of 24 records.",
        "Hgt_m over all records: minimum 0, maximum 6.0, range 6.00 (maximum minus minimum), across 22 values."]


def test_the_values_of_a_text_column_are_one_subset_each_and_a_comparison_comes_first(rec) -> None:
    found = sentences(rec, "stats", "mean Hgt_m of Lantern and Bollard")
    assert found == [
        "Comparison of Kind = Lantern and Kind = Bollard: the greater record count: Kind = Lantern "
        "(10 against 7); the greater average of all values of Hgt_m: Kind = Lantern (4.20 against 0.92).",
        "Number of records with Kind = Lantern: 10.",
        "Number of records with Kind = Bollard: 7.",
        "Mean of Hgt_m over records with Kind = Lantern: 4.20 (mean of all 10 values, zeros included).",
        "Mean of Hgt_m over records with Kind = Bollard: 0.92 (mean of all 6 values, zeros included; records "
        "without a value: 1).",
        "Mean of Hgt_m over records with Kind = Lantern keeping only values above 0: 4.67 across 9 values; keeping "
        "only values above 0 removes 1 of 10 records.",
        "Mean of Hgt_m over records with Kind = Bollard keeping only values above 0: 1.10 across 5 values; keeping "
        "only values above 0 removes 2 of 7 records.",
        "Hgt_m over records with Kind = Lantern: minimum 0, maximum 6.0, range 6.00 (maximum minus minimum), across "
        "10 values."]


def test_the_range_of_the_second_subset_follows_when_the_limit_allows(rec) -> None:
    found = sentences(rec, "stats", "mean Hgt_m of Pillar and Bollard", 9)
    assert found[-2:] == [
        "Hgt_m over records with Kind = Pillar: minimum 0, maximum 3.0, range 3.00 (maximum minus minimum), across "
        "6 values.",
        "Hgt_m over records with Kind = Bollard: minimum 0, maximum 1.5, range 1.50 (maximum minus minimum), across "
        "6 values."]
    assert found[0].endswith("the greater average of all values of Hgt_m: Kind = Pillar (2.17 against 0.92).")


def test_equal_record_counts_are_said_as_a_tie_and_the_higher_mean_still_named(rec) -> None:
    first = sentences(rec, "stats", "mean Hgt_m of Riverside and Hilltop")[0]
    assert first == ("Comparison of Ward = Riverside and Ward = Hilltop: both record counts are equal (8); "
                     "the greater average of all values of Hgt_m: Ward = Riverside (2.88 against 2.67).")


def test_equal_means_are_said_as_a_tie() -> None:
    rows = [{"Id": n, "Ward": "Alpha" if n % 2 else "Bravo", "Hgt_m": 2.0} for n in range(20)]
    inv = inventory(rows)
    rec = _recognized_over(rows, "Hgt_m Ward")
    found = rec.facts_for("stats", "mean Hgt_m of Alpha and Bravo", None, 1)[0].sentence
    assert found == ("Comparison of Ward = Alpha and Ward = Bravo: both record counts are equal (10); the mean of all values "
                     "of Hgt_m is equal (2.00).")
    assert inv.role("Hgt_m") == "number"


def _recognized_over(rows: list[dict], text: str = "Hgt_m"):
    data_dir, sources = folder(Path(tempfile.mkdtemp()), data=rows, meta=None, doc=None)
    return InventoryProvider().recognize(question(text, ("DATA",)), sources, data_dir, (), settings())


def test_values_of_two_columns_make_one_subset_and_a_comparison_filter_applies_to_every_subset(rec) -> None:
    assert sentences(rec, "stats", "mean Hgt_m of Lantern in Hilltop")[:1] == [
        "Mean of Hgt_m over records with Kind = Lantern, Ward = Hilltop (3 records): 3.17 (mean of all 3 values, zeros "
        "included)."]
    assert sentences(rec, "stats", "mean Hgt_m of Lantern with Hgt_m>0")[:1] == [
        "Mean of Hgt_m over records with Kind = Lantern, Hgt_m > 0 (9 records): 4.67 (mean of all 9 values, zeros included)."]


def test_stats_of_a_subset_with_no_value_and_of_an_excluded_value(rec) -> None:
    found = sentences(rec, "stats", "mean Hgt_m excluding Lantern and Bollard")
    assert found[0].startswith("Mean of Hgt_m over records with Kind not Lantern, Kind not Bollard (7 records): 2.17 ")
    none = sentences(rec, "stats", "mean Hgt_m of Lantern with Hgt_m<0")
    assert none == ["Number of records with Kind = Lantern, Hgt_m < 0: 0."]


def test_when_no_value_is_above_zero_the_fact_says_so(rec) -> None:
    rows = records() + [{"Asset_no": 100 + n, "Ref_code": f"X{n}", "Kind": "Plinth", "Ward": "Docks", "Hgt_m": 0,
                         "Wid_m": 0, "Band": 0, "Cond": "Sound", "Memo": "Checked", "_row": 100 + n}
                        for n in range(3)]
    found = _recognized_over(rows).facts_for("stats", "mean Hgt_m of Plinth", None, 8)
    assert [fact.sentence for fact in found][1] == (
        "No value of Hgt_m over records with Kind = Plinth is above 0; keeping only values above 0 removes all 3 "
        "records.")


# record.

def test_a_record_lists_the_fields_the_part_names_numbers_first_then_text_fields(rec) -> None:
    assert sentences(rec, "records", "Asset_no 14: Kind, Hgt_m and Band") == [
        'Record with Asset_no=14: Hgt_m 6.0, Band 1; text fields: Kind "Lantern".']


def test_a_record_lists_all_fields_when_none_is_named(rec) -> None:
    assert sentences(rec, "records", "Asset_no 14") == [
        'Record with Asset_no=14: Hgt_m 6.0, Wid_m 0.25, Band 1, _row 10; text fields: Ref_code "LP-010", '
        'Kind "Lantern", Ward "Marketplace", Cond "Worn", Memo "Checked".']


def test_blank_text_null_and_a_no_break_space_are_written_apart(rec) -> None:
    assert sentences(rec, "records", "Asset_no 9: Cond and Memo") == ['Record with Asset_no=9: text fields: '
                                                                     'Cond blank ("   "), Memo blank ("").']
    assert sentences(rec, "records", "Asset_no 10: Hgt_m and Cond") == [
        'Record with Asset_no=10: Hgt_m null; text fields: Cond null.']
    assert sentences(rec, "records", f"Asset_no 23: Cond") == [f'Record with Asset_no=23: text fields: Cond "{NBSP}".']


def test_every_candidate_of_a_record_number_is_a_fact_in_rank_order(rec) -> None:
    found = sentences(rec, "records", "record 7 Pillar: Kind")
    assert found == ['Record with _row=7: text fields: Kind "Pillar".', 'Record with Asset_no=7: text fields: Kind '
                                                                       '"Lantern".']
    assert len(sentences(rec, "records", "record 7 Pillar: Kind", 1)) == 1


def test_a_record_fact_has_the_main_value_and_the_record_for_its_evidence(rec) -> None:
    fact = rec.facts_for("records", "Asset_no 14: Hgt_m", None, 1)[0]
    assert fact.value == 6.0
    assert [rec.locate(ref) for ref in fact.refs] == [(rec.data, "Asset_no=14")]


# extreme.

def test_the_maximum_has_the_stored_value_the_count_the_keys_and_the_text_fields_of_each_record(rec) -> None:
    assert sentences(rec, "records", "What is the highest Hgt_m?") == [
        "Maximum Hgt_m over all records: 6.0 (value as stored); records holding it: 1; their keys: Asset_no 14; "
        "Ref_code LP-010.",
        'Record with Asset_no=14 holds the maximum Hgt_m 6.0; text fields: Ref_code "LP-010", Kind "Lantern", '
        'Ward "Marketplace", Cond "Worn", Memo "Checked".']


def test_the_minimum_is_attained_by_every_record_with_a_zero_and_a_null_is_no_value(rec) -> None:
    found = sentences(rec, "records", "the lowest Hgt_m")
    assert found[0] == ("Minimum Hgt_m over all records: 0 (value as stored); records holding it: 3; their "
                        "keys: Asset_no 7, 13, 18; Ref_code LP-003, LP-009, LP-014.")
    assert len(found) == 4
    assert found[1] == ('Record with Asset_no=7 holds the minimum Hgt_m 0; text fields: Ref_code "LP-003", '
                        'Kind "Lantern", Ward "Hilltop", Cond blank (""), Memo "Repaint".')
    assert found[3].endswith('Cond null, Memo null.')


def test_a_filter_and_both_words_give_both_directions_in_the_order_of_the_words(rec) -> None:
    found = sentences(rec, "records", "the highest and the lowest Hgt_m of Bollard")
    assert found[0] == ("Maximum Hgt_m over records with Kind = Bollard: 1.5 (value as stored); records holding it: 2; their keys: Asset_no 23, 24; Ref_code LP-019, LP-020.")
    assert found[1] == ("Minimum Hgt_m over records with Kind = Bollard: 0 (value as stored); records holding it: 1; their keys: Asset_no 18; Ref_code LP-014.")
    assert found[2] == ('Record with Asset_no=23 holds the maximum Hgt_m 1.5; text fields: Ref_code "LP-019", '
                        f'Kind "Bollard", Ward "Marketplace", Cond "{NBSP}", Memo "Checked".')


def test_a_long_list_of_keys_is_cut_at_the_setting(tmp_path: Path) -> None:
    rows = [{"Id": n, "Label": "Same" if n else "Other", "Size": 7} for n in range(30)]
    data_dir, sources = folder(tmp_path, data=rows, meta=None, doc=None)
    rec = InventoryProvider().recognize(question("Size", ("DATA",)), sources, data_dir, (),
                                        settings(inventory_list_max=3))
    first = rec.facts_for("records", "the highest Size", None, 20)
    assert first[0].sentence == ("Maximum Size over all records: 7 (value as stored); records holding it: 30; "
                                 "their keys: Id 0, 1, 2 (and 27 more).")
    assert len(first) == 4


# blank.

def test_blank_counts_nulls_blanks_the_non_blank_and_its_share(rec) -> None:
    assert sentences(rec, "blank", "How many Cond values are blank?") == [
        "Cond over all records (24 records): 2 null values and 4 blank values (empty once its end characters "
        "are stripped: 2 exactly empty, 2 only strip characters).",
        "Cond is non-blank (not null and not blank) in 18 of 24 records, 75.00 "
        "percent; the other 6 (25.00 percent) are null or blank."]


def test_two_text_fields_say_how_the_blanks_of_the_first_fall_in_the_second(rec) -> None:
    found = sentences(rec, "blank", "Where Cond is blank, what is Memo?")
    assert found[0] == ("Among the records with a blank Cond in all records (4): non-blank Memo: 1; blank Memo too: "
                        "2; null Memo: 1.")
    assert found[3].startswith("Memo over all records (24 records): 3 null values and 2 blank values")
    assert found[4].endswith("in 19 of 24 records, 79.17 percent; the other 5 (20.83 percent) are null or blank.")


def test_blank_over_a_subset_counts_that_subset(rec) -> None:
    assert sentences(rec, "blank", "Is Cond blank for Bollard?")[0] == (
        "Cond over records with Kind = Bollard (7 records): 2 null values and 1 blank values (empty once its end "
        "characters are stripped: 0 exactly empty, 1 only strip characters).")


def test_blank_needs_a_text_field(rec) -> None:
    assert rec.facts_for("blank", "How many are blank?", None, 8) == []
    assert rec.facts_for("blank", "How many Hgt_m are blank?", None, 8) == []


# categories.

def test_categories_count_each_value_and_the_records_left_after_removing_them(rec) -> None:
    assert sentences(rec, "counts", "the records excluding Lantern and Pillar") == [
        "Records with Kind = Lantern: 10, Pillar: 7; removing these 17 records, 7 of 24 records remain.",
        "Records with Kind = Lantern: 10 of 24 records (a value the question leaves out).",
        "Records with Kind = Pillar: 7 of 24 records (a value the question leaves out)."]
    assert sentences(rec, "counts", "Bollard and Lantern") == [
        "Records with Kind = Bollard: 7, Lantern: 10; removing these 17 records, 7 of 24 records remain.",
        "Records with Kind = Bollard: 7 of 24 records.", "Records with Kind = Lantern: 10 of 24 records."]
    assert sentences(rec, "counts", "records that remain after dropping Lantern")[0] == (
        "Records with Kind = Lantern: 10; removing these 10 records, 14 of 24 records remain.")


def test_categories_of_two_columns_are_told_per_column(rec) -> None:
    found = sentences(rec, "counts", "Bollard, Pillar and Hilltop")
    assert found == ["Records with Kind = Bollard: 7, Pillar: 7; removing these 14 records, 10 of 24 records remain.",
                     "Records with Ward = Hilltop: 8; removing these 8 records, 16 of 24 records remain.",
                     "Records with Kind = Bollard: 7 of 24 records.", "Records with Kind = Pillar: 7 of 24 records.",
                     "Records with Ward = Hilltop: 8 of 24 records."]


# threshold.

def test_threshold_counts_the_records_that_meet_each_comparison_and_the_difference(rec) -> None:
    assert sentences(rec, "counts", "records with Hgt_m>0 and with Wid_m>0") == [
        "Records with Hgt_m > 0: 19; records with Wid_m > 0: 16; the difference is 3 (Hgt_m > 0 exceeds Wid_m > 0 by 3 records).",
        "Records with Hgt_m > 0: 19 of 24 records.", "Records with Wid_m > 0: 16 of 24 records."]


def test_a_zero_is_equal_to_zero_and_not_above_it_and_a_null_meets_neither(rec) -> None:
    assert sentences(rec, "counts", "Hgt_m=0") == ["Records with Hgt_m = 0: 3 of 24 records."]
    assert sentences(rec, "counts", "Hgt_m>0") == ["Records with Hgt_m > 0: 19 of 24 records."]
    assert sentences(rec, "counts", "records with zero Hgt_m") == ["Records with Hgt_m = 0: 3 of 24 records."]
    assert sentences(rec, "counts", "Hgt_m<=0") == ["Records with Hgt_m <= 0: 3 of 24 records."]


def test_a_value_at_the_boundary_of_a_comparison_is_counted_by_its_operator(rec) -> None:
    assert sentences(rec, "counts", "Hgt_m>=1") == ["Records with Hgt_m >= 1: 18 of 24 records."]
    assert sentences(rec, "counts", "Hgt_m>1") == ["Records with Hgt_m > 1: 16 of 24 records."]
    assert sentences(rec, "counts", "Hgt_m>=1.5") == ["Records with Hgt_m >= 1.5: 16 of 24 records."]


def test_a_negated_value_is_taken_out_of_the_count_and_a_named_value_is_kept(rec) -> None:
    assert sentences(rec, "counts", "Hgt_m>0 for records that are not Lantern")[0] == (
        "Records with Hgt_m > 0 and Kind not Lantern: 10 of 24 records (out of 19 with Hgt_m > 0).")
    assert sentences(rec, "counts", "Hgt_m>0 for Lantern")[0] == (
        "Records with Hgt_m > 0 and Kind = Lantern: 9 of 24 records (out of 19 with Hgt_m > 0).")


def test_the_difference_of_equal_counts_is_zero(rec) -> None:
    rows = [{"Id": n, "A": int(n < 10), "B": int(n < 10)} for n in range(20)]
    found = _recognized_over(rows, "A>0 and B>0").facts_for("counts", "A>0 and B>0", None, 8)
    assert found[0].sentence == ("Records with A > 0: 10; records with B > 0: 10; the difference is 0 (both "
                                 "counts are equal).")


# codes.

def test_codes_list_the_distinct_values_with_counts_and_the_code_list_of_the_documents(rec) -> None:
    assert sentences(rec, "codes", "What do the codes of Band mean?") == [
        "The supplied documents list the codes of Band: Band codes: 0 = new, 1 = sound, 2 = worn, 3 = failed, "
        "4 = removed.",
        "Band holds 5 distinct codes: 0 (3 records), 1 (8 records), 2 (6 records), 3 (6 records), 4 (1 record)."]


def test_a_code_with_an_equality_filter_gives_the_range_of_each_other_numeric_field_named(rec) -> None:
    found = sentences(rec, "codes", "Band code 3: the range of Hgt_m and Wid_m")
    assert found[:2] == ["Over the 6 records with Band = 3, Hgt_m ranges from 2.0 to 3.0 (5 values).",
                         "Over the 6 records with Band = 3, Wid_m ranges from 0.5 to 0.75 (6 values)."]


def test_without_a_code_list_in_the_documents_no_negative_code_list_fact_is_emitted(tmp_path: Path) -> None:
    for doc in (None, "Band is 0 = new only, nothing else.\n", "Codes: 0 = new, 1 = sound.\n"):
        data_dir, sources = folder(tmp_path / str(hash(doc)), doc=doc)
        rec = InventoryProvider().recognize(question("Band"), sources, data_dir, (), settings())
        found = sentences(rec, "codes", "Band")
        assert len(found) == 1 and found[0].startswith("Band holds 5 distinct codes:")


def test_the_code_list_has_its_line_for_the_evidence(rec) -> None:
    fact = rec.facts_for("codes", "Band", None, 8)[0]
    assert [rec.locate(ref) for ref in fact.refs] == [(rec.docs[0].source, "line 3")]


def test_the_code_list_lines_need_the_field_name_and_two_pairs() -> None:
    inv = inventory()
    doc = docs.Doc(src("DOC", "c.md"), ("Band: 1 = a", "Band 1: a, 2: b", "1 = a, 2 = b"))
    found = docs.code_lists([doc], inv, ["Band"])
    assert found["Band"][1:] == (2, "Band 1: a, 2: b")


# fields.

def test_the_fields_fact_lists_the_columns_with_their_roles_and_verifies_coordinate_check(rec) -> None:
    assert sentences(rec, "dataset", "do the columns hold coordinates?")[:2] == [
        "Checked all 10 columns (names, WKT, GeoJSON text, numeric coordinate pairs, and latitude/longitude numeric "
        "ranges across all roles): no coordinate or geometry column matched.",
        "The export has 24 records and 10 columns: Asset_no (key), Ref_code (key), Kind (text, 3 distinct values), "
        "Ward (text, 3 distinct values), Hgt_m (number), Wid_m (number), Band (code), Cond (text, 6 distinct "
        "values), Memo (text, 4 distinct values), _row (key)."]


def test_coordinate_and_geometry_columns_are_found_by_the_words_of_the_settings(tmp_path: Path) -> None:
    rows = [{"Id": n, "Easting": n * 1.5, "Northing": n * 2.5, "Max_x": n % 3 + 0.5, "geom_wkt": f"P{n}", "Y": n + 0.25}
            for n in range(25)]
    data_dir, sources = folder(tmp_path, data=rows, meta=None, doc=None)
    rec = InventoryProvider().recognize(question("Easting", ("DATA",)), sources, data_dir, (), settings())
    assert sentences(rec, "dataset", "x")[1] == ("The export has these columns that look like coordinate or geometry "
                                                "fields: Easting, Northing, geom_wkt, Y.")


# about and rules.

def test_about_gives_the_description_and_the_records_the_catalogue_lists_against_the_export(rec) -> None:
    found = sentences(rec, "dataset", "what is it?")
    assert len(found) == 4 and found[2].startswith("The export has 24 records")
    assert found[:2] == [
        "The catalogue describes the dataset: Lamp post inventory. A list of lamp posts kept by the street office. "
        "Heights are in metres.",
        "The catalogue lists 26 records for the resource posts; the export holds 24 records, so the catalogue lists "
        "2 more records than the export holds."]


@pytest.mark.parametrize("listed, said", [
    (24, "The catalogue lists 24 records for the resource posts; the export holds 24 records, the same number as "
         "the catalogue lists."),
    ("22", "The catalogue lists 22 records for the resource posts; the export holds 24 records, so the catalogue "
           "lists 2 fewer records than the export holds."),
])
def test_about_says_the_same_number_or_fewer(tmp_path: Path, listed, said: str) -> None:
    meta = {"result": {"title": "T", "resources": [{"name": "posts", "total_record_count": listed}]}}
    data_dir, sources = folder(tmp_path, meta=meta)
    rec = InventoryProvider().recognize(question("Hgt_m"), sources, data_dir, (), settings())
    assert sentences(rec, "dataset", "records")[1] == said


def test_about_with_two_resources_lists_each_and_the_description_is_cut_at_the_setting(tmp_path: Path) -> None:
    meta = {"result": {"title": "Lamp post inventory", "notes": "A list of lamp posts kept by the street office.",
                       "resources": [{"name": "a", "total_record_count": 5}, {"name": "b", "total_record_count": 9}]}}
    data_dir, sources = folder(tmp_path, meta=meta)
    rec = InventoryProvider().recognize(question("Hgt_m"), sources, data_dir, (), settings(inventory_about_chars=30))
    found = sentences(rec, "dataset", "records")
    assert found[0] == "The catalogue describes the dataset: Lamp post inventory. A list of"
    assert found[1] == ("The catalogue lists 5 records for the resource a; the catalogue lists 9 records for the "
                        "resource b; the export holds 24 records.")


def test_about_has_the_pointers_for_its_evidence(rec) -> None:
    facts = rec.facts_for("dataset", "what", None, 8)
    assert [rec.locate(ref)[1] for ref in facts[0].refs] == ["/result/notes"]
    assert [rec.locate(ref)[1] for ref in facts[1].refs] == ["/result/resources/0/total_record_count"]


def test_rules_give_the_sentences_of_the_documents_that_share_most_words_with_the_part_with_their_line(rec) -> None:
    found = rec.facts_for("rules", "Does a Cond of only spaces count as blank?", None, 8)
    assert [fact.sentence for fact in found] == ["The documents say: The Cond field is typed by hand and may hold "
                                                 "only spaces."]
    assert [rec.locate(ref) for ref in found[0].refs] == [(rec.docs[0].source, "line 4")]


def test_rules_are_at_most_the_setting_and_a_field_of_the_question_is_a_bonus(rec) -> None:
    found = rec.facts_for("rules", "Band codes: what does the export say?", None, 8)
    assert found[0].sentence.startswith("The documents say: Band codes: 0 = new")
    assert len(found) <= 3
    assert docs.rules_facts([], inventory(), rec._entities("x"), "Band", settings().answering, 3) == []

