"""Round 2 of the inventory family: stats scope, the sure kinds, the fallback of fields, blank and yes/no words, codes
from the question, rules in a paragraph, and locators that the JSON reader resolves."""

import json
from pathlib import Path

import pytest

from genai_skopje.inventory.entities import Comparison, Value
from genai_skopje.locators import parse_locator
from genai_skopje.readers.jsondoc import resolve_in
from invfixtures import entities, folder, inventory, question, recognized, settings
from genai_skopje.inventory.provider import InventoryProvider
from packing.packingfixtures import READERS


def sentences(rec, kind: str, part: str, limit: int = 8) -> list[str]:
    return [fact.sentence for fact in rec.facts_for(kind, part, None, limit)]


@pytest.fixture(scope="module")
def rec(tmp_path_factory: pytest.TempPathFactory):
    return recognized(tmp_path_factory.mktemp("round2"), "Hgt_m of Lantern")


# 1. The words positive and zero are no scope of a mean.

def test_a_positive_word_with_a_mean_is_no_scope_filter_and_both_means_are_over_the_same_scope(rec) -> None:
    part = "Work out the mean Hgt_m, then restrict to positive Hgt_m and report how many items drop out."
    assert rec.sure_kinds(part) == ["stats"]
    assert sentences(rec, "stats", part)[0] == (
        "Mean of Hgt_m over all records (24 records): 2.75 (all 22 values, including zero; records without a value: 2); "
        "keeping only values above 0 gives mean 3.18 across 19 values and removes 5 of 24 records "
        "(3 with value 0; 2 missing; top Kind among removed: Bollard 2, Pillar 2, Lantern 1).")


def test_the_positive_word_still_makes_a_threshold_when_there_is_no_mean_word(rec) -> None:
    assert rec.sure_kinds("Count the items showing a positive Hgt_m.") == ["counts"]
    assert sentences(rec, "counts", "Count the items showing a positive Hgt_m.") == [
        "Records with Hgt_m > 0: 19 of 24 records."]


def test_an_explicit_comparison_next_to_a_mean_still_filters_the_scope(rec) -> None:
    assert sentences(rec, "stats", "mean Hgt_m of the records with Hgt_m>0")[0].startswith(
        "Mean of Hgt_m over records with Hgt_m > 0 (19 records): 3.18 ")


# 2. Stats is sure only for a number field the part names.

def test_stats_is_first_with_a_mean_word_and_a_number_field(rec) -> None:
    assert rec.sure_kinds("What is the mean Hgt_m and its maximum?") == ["stats", "records"]
    assert rec.sure_kinds("Show Hgt_m for Lantern") == ["stats"]


def test_stats_is_not_sure_for_a_value_alone_and_has_no_comparison_fact_without_a_number_field(tmp_path) -> None:
    rec = recognized(tmp_path, "Kind: Lantern and Pillar")
    assert rec.sure_kinds("Lantern and Pillar") == ["counts"]
    found = sentences(rec, "stats", "Lantern and Pillar")
    assert found == ["Number of records with Kind = Lantern: 10.", "Number of records with Kind = Pillar: 7."]


def test_stats_of_a_code_field_is_sure_only_with_a_mean_word(rec) -> None:
    assert rec.sure_kinds("Which Band values occur?") == ["codes"]
    assert rec.sure_kinds("What is the mean Band?") == ["stats", "codes"]


# 3. Categories.

def test_categories_need_two_values_of_a_column_or_one_value_and_removal_words_without_a_number_field(rec) -> None:
    assert rec.sure_kinds("Lantern and Pillar posts") == ["counts"]
    assert rec.sure_kinds("How many records remain once Lantern is dropped?") == ["counts"]
    assert rec.sure_kinds("What is the mean Hgt_m after removing Lantern?") == ["stats"]


def test_one_negated_value_is_an_exclusion_for_threshold_not_a_category_list(rec) -> None:
    assert rec.sure_kinds("How many records have Hgt_m>0 and are not Lantern?") == ["counts"]
    assert rec.sure_kinds("Mean Hgt_m of the posts that are not Lantern") == ["stats"]


# 4. Fields and their comparisons come from the whole question per entity type.

def test_a_part_with_a_value_but_no_field_takes_the_field_and_zero_word_of_the_question(tmp_path: Path) -> None:
    text = "Look at Hgt_m. Count the items whose reading is zero, and those that are not Pillar."
    found = recognized(tmp_path, text)
    part = "Count the items whose reading is zero, and those that are not Pillar."
    assert found.sure_kinds(part) == ["counts"]
    assert sentences(found, "counts", part) == [
        "Records with Hgt_m = 0 and Kind not Pillar: 2 of 24 records (out of 3 with Hgt_m = 0).",
        "Records with Hgt_m = 0: 3 of 24 records."]


def test_the_entities_of_a_part_with_a_value_but_no_field_have_the_fields_of_the_question() -> None:
    inv = inventory()
    found = entities(inv, "How many hold neither Pillar nor zero?", "Look at Hgt_m and Wid_m.")
    assert found.fields == ("Hgt_m", "Wid_m") and found.own_fields == ()
    assert found.values == (Value("Kind", "Pillar", True),)
    assert found.comparisons == (Comparison("Hgt_m", "=", 0),)


# 5. Blank words.

@pytest.mark.parametrize("part", [
    "After stripping spaces, how many items hold a non-empty Cond, and what fraction?",
    "Tell me the Memo entries that are not missing.",
    "Is Cond empty for any post?",
])
def test_blank_words_with_a_text_field_make_blank_the_first_kind(rec, part: str) -> None:
    assert rec.sure_kinds(part)[0] == "blank"


# 6. Yes/no sentences.

def test_a_sentence_that_starts_with_an_auxiliary_adds_rules_without_unrequested_dataset_noise(rec) -> None:
    assert rec.sure_kinds("Does Hgt_m>0 hold for every post?") == ["counts", "rules"]
    assert rec.sure_kinds("How many records have Hgt_m>0? Is that most of them?") == ["counts", "rules"]
    assert rec.sure_kinds("How many records have Hgt_m>0? That is most of them.") == ["counts"]
    assert rec.sure_kinds("Is it so? Does the mean Hgt_m exceed 3?") == ["stats", "rules"]


# 7. Codes first, with the equality filter of the question.

def test_codes_take_the_equality_filter_and_the_other_numeric_fields_of_the_question(tmp_path: Path) -> None:
    text = "Take Band code 3. What is the range of Hgt_m and Wid_m for Band?"
    found = recognized(tmp_path, text)
    part = "What is the range of Hgt_m and Wid_m for Band?"
    assert found.sure_kinds(part)[0] == "codes"
    assert sentences(found, "codes", part)[:2] == [
        "Over the 6 records with Band = 3, Hgt_m ranges from 2.0 to 3.0 (5 values).",
        "Over the 6 records with Band = 3, Wid_m ranges from 0.5 to 0.75 (6 values)."]


# 8. Rules bring the next sentence of the paragraph.

DOC = ("Posts are listed by ward.\n\nThe Cond field is typed by hand.\nA value of only spaces is blank.\n"
       "Blank values are not counted.\n\nThe Memo field ends its paragraph here.\n\nA separate paragraph follows.\n")


def test_a_sentence_chosen_by_a_field_of_the_question_brings_the_next_one_of_its_paragraph(tmp_path: Path) -> None:
    found = recognized(tmp_path, "How many Cond entries are blank?", doc=DOC)
    assert sentences(found, "rules", "What does Cond mean?") == [
        "The documents say: The Cond field is typed by hand.", "The documents say: A value of only spaces is blank."]
    assert [found.locate(fact.refs[0])[1] for fact in found.facts_for("rules", "What does Cond mean?", None, 8)] == [
        "line 3", "line 4"]


def test_the_next_sentence_is_not_taken_from_another_paragraph_or_over_the_limit(tmp_path: Path) -> None:
    found = recognized(tmp_path, "How many Memo entries are blank?", doc=DOC)
    assert sentences(found, "rules", "What does Memo mean?") == [
        "The documents say: The Memo field ends its paragraph here."]
    capped = recognized(tmp_path / "b", "How many Cond entries are blank?", doc=DOC)
    assert len(capped.facts_for("rules", "What does Cond mean?", None, 1)) == 1


# 9. Two data files.

def test_two_files_of_records_in_the_question_are_refused(tmp_path: Path) -> None:
    data_dir, sources = folder(tmp_path, extra={"SECOND": ("second.json", json.dumps(
        [{"Item": f"A{n}", "Size": n * 1.5} for n in range(30)]).encode())})
    with pytest.raises(Exception) as error:
        InventoryProvider().recognize(question("Hgt_m", ("DATA", "SECOND")), sources, data_dir, (), settings())
    assert error.value.code == "several_record_files"


# 10. Every locator emitted is accepted by the JSON reader.

def test_every_locator_of_a_fact_resolves_in_the_json_reader(tmp_path: Path) -> None:
    text = ("Hgt_m of Lantern and Pillar, Band code 3, Cond and Memo, Asset_no 14. Records with Hgt_m>0 "
            "and Wid_m=0 not Bollard.")
    data_dir, sources = folder(tmp_path)
    found = InventoryProvider().recognize(question(text), sources, data_dir, (), settings())
    parts = ["What is the mean Hgt_m of Lantern and Pillar?", "What is the highest Hgt_m?",
             "What is the lowest Hgt_m of Bollard?", "Where Cond is blank, what is Memo?",
             "Hgt_m>0 and Wid_m=0 and not Bollard?", "Band code 3: range of Hgt_m", "Asset_no 14",
             "Lantern and Pillar", "What are the columns?", "What does the catalogue say?"]
    checked = 0
    for part in parts:
        for kind in [kind.id for kind in found.kinds()]:
            for fact in found.facts_for(kind, part, None, 8):
                for ref in fact.refs:
                    located = found.locate(ref)
                    assert located is not None, (kind, ref)
                    source, locator = located
                    assert parse_locator(locator) is not None
                    if source.file.endswith(".json"):
                        document = json.loads((data_dir / source.file).read_text(encoding="utf-8"))
                        place = resolve_in(document, parse_locator(locator), READERS, source.file)
                        assert place is not None and place.strip(), (kind, ref, locator)
                        checked += 1
    assert checked > 60


def test_an_aggregate_over_a_value_cites_the_value_and_one_over_all_records_the_first_value_of_the_field(rec) -> None:
    by_value = rec.facts_for("stats", "mean Hgt_m of Lantern", None, 8)
    assert {rec.locate(ref)[1] for fact in by_value for ref in fact.refs} == {"Kind=Lantern"}
    over_all = rec.facts_for("stats", "mean Hgt_m", None, 8)
    assert {rec.locate(ref)[1] for fact in over_all for ref in fact.refs} == {"/0/Hgt_m"}
    first_nonblank = rec.facts_for("blank", "How many Cond values are blank?", None, 8)
    assert {rec.locate(ref)[1] for fact in first_nonblank for ref in fact.refs} == {"/0/Cond"}
