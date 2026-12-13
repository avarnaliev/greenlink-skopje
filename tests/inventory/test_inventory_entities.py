"""What a question names of an inventory: fields, comparisons, text values, records; part against whole question."""

from genai_skopje.inventory.entities import (Comparison, RecordRef, Value, has_word, mentions, names_something,
                                             read_entities)
from invfixtures import entities, inventory, records, settings

CFG = settings().answering


def test_a_field_is_a_whole_token_in_any_case_and_keeps_the_spelling_of_the_file() -> None:
    inv = inventory()
    assert entities(inv, "the mean of hgt_M and WID_M").fields == ("Hgt_m", "Wid_m")
    assert entities(inv, "Hgt_mean is not a column").fields == ()
    assert entities(inv, "xHgt_m").fields == ()


def test_an_underscore_of_a_field_may_be_written_as_a_space() -> None:
    assert entities(inventory(), "the Asset no 14 post").fields == ("Asset_no",)


def test_a_field_inside_a_longer_named_field_is_dropped() -> None:
    rows = [row | {"Hgt": 1} for row in records()]
    inv = inventory(rows)
    assert [name for name, _, _ in mentions(inv, "Hgt_m and Hgt")] == ["Hgt_m", "Hgt"]


def test_comparisons_next_to_a_field_with_an_operator_a_space_or_a_code() -> None:
    inv = inventory()
    found = entities(inv, "Hgt_m>0, Wid_m = 0.5, Hgt_m >= 2 and Band code 3 but not Hgt_m<=1").comparisons
    assert found == (Comparison("Hgt_m", ">", 0), Comparison("Wid_m", "=", 0.5), Comparison("Hgt_m", ">=", 2),
                     Comparison("Band", "=", 3), Comparison("Hgt_m", "<=", 1))


def test_a_comparison_holds_at_its_boundary_and_never_for_null_or_text() -> None:
    above, equal, at_least = Comparison("F", ">", 0), Comparison("F", "=", 0), Comparison("F", ">=", 1.5)
    assert [above.holds(value) for value in (0, 0.0, 0.1, -1, None, "1")] == [False, False, True, False, False, False]
    assert [equal.holds(value) for value in (0, 0.0, 0.1, None)] == [True, True, False, False]
    assert [at_least.holds(value) for value in (1.49, 1.5, 2)] == [False, True, True]


def test_the_words_positive_and_zero_apply_to_the_nearest_numeric_field() -> None:
    found = entities(inventory(), "records with a positive Wid_m and records with zero Hgt_m").comparisons
    assert found == (Comparison("Wid_m", ">", 0), Comparison("Hgt_m", "=", 0))


def test_a_comparison_is_not_repeated_by_a_word_that_says_the_same() -> None:
    assert entities(inventory(), "positive Hgt_m>0").comparisons == (Comparison("Hgt_m", ">", 0),)


def test_a_text_value_is_found_in_any_case_with_the_spelling_of_the_file() -> None:
    assert entities(inventory(), "how many lantern and PILLAR posts").values == (
        Value("Kind", "Lantern"), Value("Kind", "Pillar"))


def test_a_value_inside_a_longer_word_a_short_value_and_an_all_digit_value_are_not_found() -> None:
    rows = records({1: {"Kind": "Elm", "Ward": "2024"}, 2: {"Kind": "Lanterns"}})
    inv = inventory(rows)
    assert entities(inv, "Elm and 2024 and Lanternish").values == ()
    assert entities(inv, "Lanterns and Lantern").values == (Value("Kind", "Lanterns"), Value("Kind", "Lantern"))


def test_the_minimum_of_letters_is_a_boundary() -> None:
    inv = inventory(records({1: {"Kind": "Oaks"}, 2: {"Kind": "Elm"}}))
    assert entities(inv, "Oaks Elm").values == (Value("Kind", "Oaks"),)
    assert entities(inv, "Elm", inventory_min_value_letters=3).values == (Value("Kind", "Elm"),)


def test_the_longest_match_wins_over_a_value_inside_it() -> None:
    inv = inventory(records({1: {"Kind": "Lantern post"}}))
    assert entities(inv, "the Lantern post items").values == (Value("Kind", "Lantern post"),)
    assert entities(inv, "the Lantern items").values == (Value("Kind", "Lantern"),)


def _two_columns() -> list[dict]:
    wards = ["Midtown", "Harbour", "Uplands"]
    return [{"Id": n, "Ward": wards[n % 3], "Zone": "Midtown" if n % 2 else "Outer"} for n in range(30)]


def test_a_value_in_two_columns_goes_to_the_column_the_question_names_else_to_the_one_with_fewer_values() -> None:
    inv = inventory(_two_columns())
    assert entities(inv, "posts in Midtown").values == (Value("Zone", "Midtown"),)
    assert entities(inv, "the Ward of posts in Midtown").values == (Value("Ward", "Midtown"),)
    assert entities(inv, "posts in Midtown by Zone").values == (Value("Zone", "Midtown"),)


def test_a_negation_word_within_three_words_before_a_value_makes_it_an_exclusion() -> None:
    inv = inventory()
    assert entities(inv, "Lantern posts but not Pillar").values == (Value("Kind", "Lantern"),
                                                                    Value("Kind", "Pillar", True))
    assert entities(inv, "Lantern excluding the Pillar").values[1].excluded is True
    assert entities(inv, "without any of Pillar").values[0].excluded is True
    assert entities(inv, "without any of the Pillar").values[0].excluded is False


def test_a_record_is_given_by_a_key_column_and_a_value() -> None:
    inv = inventory()
    assert entities(inv, "Asset_no 14").records == (RecordRef(9, "Asset_no"),)
    assert entities(inv, "Ref_code=LP-003 and Asset_no: 5").records == (RecordRef(2, "Ref_code"),
                                                                       RecordRef(0, "Asset_no"))
    assert entities(inv, "Asset_no 99").records == ()


def test_a_record_number_gives_a_candidate_in_every_key_column_that_holds_it_the_key_named_one_first() -> None:
    assert entities(inventory(), "record 7").records == (RecordRef(2, "Asset_no"), RecordRef(6, "_row"))


def test_the_candidates_of_a_record_number_are_ranked_by_the_words_of_the_part_in_their_text_fields() -> None:
    inv = inventory()
    assert entities(inv, "record 7 of the Pillar kind").records == (RecordRef(6, "_row"), RecordRef(2, "Asset_no"))
    assert entities(inv, "record 7 of the Lantern kind").records == (RecordRef(2, "Asset_no"), RecordRef(6, "_row"))


def test_a_record_number_that_only_one_column_holds_gives_one_candidate() -> None:
    assert entities(inventory(), "record 26").records == (RecordRef(21, "Asset_no"),)
    assert entities(inventory(), "record 40").records == ()


def test_a_part_that_names_a_field_or_a_value_uses_only_its_own_entities() -> None:
    inv = inventory()
    whole = "Compare Lantern and Bollard on Hgt_m where Wid_m>0."
    found = entities(inv, "What is the mean Wid_m?", whole)
    assert (found.fields, found.comparisons, found.values) == (("Wid_m",), (), ())
    by_value = entities(inv, "How many Pillar posts?", whole)
    # No field of its own: the fields of the question and their comparisons come, the value is the part's.
    assert (by_value.fields, by_value.values) == (("Hgt_m", "Wid_m"), (Value("Kind", "Pillar"),))
    assert (by_value.own_fields, by_value.comparisons) == ((), (Comparison("Wid_m", ">", 0),))


def test_a_part_that_names_neither_uses_those_of_the_whole_question() -> None:
    inv = inventory()
    whole = "Compare Lantern and Bollard on Hgt_m where Wid_m>0."
    found = entities(inv, "How do they differ?", whole)
    assert found.fields == ("Hgt_m", "Wid_m") and found.own_fields == ()
    assert found.values == (Value("Kind", "Lantern"), Value("Kind", "Bollard"))
    assert found.comparisons == (Comparison("Wid_m", ">", 0),)


def test_the_word_positive_in_a_part_without_a_field_applies_to_the_first_numeric_field_of_the_question() -> None:
    found = entities(inventory(), "How many are positive?", "Look at Kind, Hgt_m and Wid_m.")
    assert found.comparisons == (Comparison("Hgt_m", ">", 0),)


def test_a_part_without_a_record_takes_the_records_of_the_question() -> None:
    found = entities(inventory(), "What is its Kind?", "Look at Asset_no 14 and its Kind.")
    assert found.fields == ("Kind",) and found.records == (RecordRef(9, "Asset_no"),)


def test_the_question_names_something_by_a_field_or_a_record_number_but_not_by_an_internal_field() -> None:
    inv = inventory()
    assert names_something(inv, "What is the Hgt_m?") is True
    assert names_something(inv, "What is in record 7?") is True
    assert names_something(inv, "What is in record 70?") is False
    assert names_something(inv, "What is the _row of the tallest post?") is False
    assert names_something(inv, "How tall are lanterns in general?") is False


def test_words_and_phrases_are_found_whole_in_any_case() -> None:
    assert has_word("How many posts?", ["how many"]) is True
    assert has_word("The maximum", ["max", "maximum"]) is True
    assert has_word("maximal", ["max", "maximum"]) is False
    assert has_word("anything", []) is False


def test_read_entities_of_an_empty_text_is_empty() -> None:
    found = read_entities(inventory(), "", CFG)
    assert (found.fields, found.comparisons, found.values, found.records) == ((), (), (), ())
