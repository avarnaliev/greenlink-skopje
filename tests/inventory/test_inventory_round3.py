"""Round 3 of the inventory family: the merged kinds keep both forms of their questions, most important fact first."""

import pytest

from invfixtures import recognized


def sentences(rec, kind: str, part: str, limit: int = 8) -> list[str]:
    return [fact.sentence for fact in rec.facts_for(kind, part, None, limit)]


@pytest.fixture(scope="module")
def rec(tmp_path_factory: pytest.TempPathFactory):
    return recognized(tmp_path_factory.mktemp("round3"), "Hgt_m Kind Ward Asset_no")


def test_the_combined_fact_of_the_values_comes_first_and_stays_inside_the_limit(rec) -> None:
    found = sentences(rec, "counts", "Lantern, Pillar and Bollard of Kind", 8)
    assert found[0] == ("Records with Kind = Lantern: 10, Pillar: 7, Bollard: 7; removing these 24 records, 0 "
                        "of 24 records remain.")
    assert len(found) == 4
    assert sentences(rec, "counts", "Lantern, Pillar and Bollard of Kind", 1) == found[:1]


# counts: the form with values and the form with comparisons, and both together.

def test_counts_with_values_only_give_the_values(rec) -> None:
    assert sentences(rec, "counts", "Lantern and Bollard") == [
        "Records with Kind = Lantern: 10, Bollard: 7; removing these 17 records, 7 of 24 records remain.",
        "Records with Kind = Lantern: 10 of 24 records.", "Records with Kind = Bollard: 7 of 24 records."]
    assert rec.sure_kinds("Lantern and Bollard") == ["counts"]


def test_counts_with_comparisons_give_the_comparisons_the_difference_and_the_kept_value(rec) -> None:
    part = "Records with Hgt_m>0 and Wid_m>0, for Lantern"
    assert rec.sure_kinds(part) == ["counts"]
    assert sentences(rec, "counts", part)[:3] == [
        "Records with Hgt_m > 0 and Kind = Lantern: 9 of 24 records (out of 19 with Hgt_m > 0).",
        "Records with Wid_m > 0 and Kind = Lantern: 9 of 24 records (out of 16 with Wid_m > 0).",
        "Records with Hgt_m > 0: 19; records with Wid_m > 0: 16; the difference is 3 (Hgt_m > 0 exceeds Wid_m > 0 by 3 records)."]


def test_counts_with_values_to_list_and_comparisons_put_the_combined_fact_first(rec) -> None:
    found = sentences(rec, "counts", "Hgt_m>0 for Lantern and Pillar")
    assert found[0] == "Records with Kind = Lantern: 10, Pillar: 7; removing these 17 records, 7 of 24 records remain."
    assert found[1] == "Records with Hgt_m > 0 and Kind = Lantern: 9 of 24 records (out of 19 with Hgt_m > 0)."
    assert found[-2:] == ["Records with Kind = Lantern: 10 of 24 records.", "Records with Kind = Pillar: 7 of 24 records."]


# records: by a key, by an extreme, and by both.

def test_records_by_a_key_give_the_record(rec) -> None:
    assert rec.sure_kinds("Asset_no 14: Hgt_m") == ["records"]
    assert sentences(rec, "records", "Asset_no 14: Hgt_m") == ["Record with Asset_no=14: Hgt_m 6.0."]


def test_records_by_an_extreme_give_the_summary_first_then_the_records(rec) -> None:
    assert rec.sure_kinds("the highest Hgt_m") == ["records"]
    found = sentences(rec, "records", "the highest Hgt_m")
    assert found[0].startswith("Maximum Hgt_m over all records: 6.0")
    assert found[1].startswith("Record with Asset_no=14 holds the maximum Hgt_m 6.0")


def test_records_by_a_key_and_an_extreme_give_the_key_first(rec) -> None:
    part = "Asset_no 14 and the lowest Hgt_m"
    assert rec.sure_kinds(part) == ["records"]
    found = sentences(rec, "records", part)
    assert found[0].startswith("Record with Asset_no=14:")
    assert found[1].startswith("Minimum Hgt_m over all records: 0")


# dataset: the columns and the catalogue, in the order the part asks.

def test_dataset_gives_the_catalogue_first_and_the_columns_first_for_coordinates(rec) -> None:
    plain = sentences(rec, "dataset", "what is this dataset?")
    assert plain[0].startswith("The catalogue describes") and plain[2].startswith("The export has 24 records")
    geometry = sentences(rec, "dataset", "do the columns hold geometry?")
    assert geometry[0].startswith("Checked all 10 columns (names, WKT, GeoJSON text, numeric coordinate pairs,")
    assert geometry[1].startswith("The export has 24 records")
    assert geometry[2].startswith("The catalogue describes")


def test_an_interpretation_gets_rules_and_dataset(rec) -> None:
    assert rec.sure_kinds("Does the inventory show that the office keeps the list?") == ["rules", "dataset"]
