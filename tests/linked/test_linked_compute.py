"""Expected values are computed by hand from the tables in tablefixtures.py (see the comments)."""

from dataclasses import replace

import pytest

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.compute import (ComputeSettings, Count, Filter, compare_ways, count_facts, flag_facts,
                                         share_facts, sum_facts, threshold_facts)
from genai_skopje.linked.table import Table, TableSet
from tablefixtures import small_set

TS = small_set()
YOUNG = Filter("member", "age", "<", (5,))  # member rows 2, 7, 9, 12, 15, 21, 23 (ages 0, 4, 3, 4, 2, 1, 0)


def value(facts):
    assert len(facts) == 1
    return facts[0].value


def test_row_count_with_a_code_filter_written_in_other_forms():
    # kind 2 on events 2, 3, 7 and 8 (event 8 writes "02")
    for raw in ("2", 2, "02", "2.0"):
        assert value(count_facts(TS, Count("event", filters=(Filter("event", "kind", "=", (raw,)),)))) == 4


def test_count_fact_shape_and_refs():
    fact = count_facts(TS, Count("event", filters=(Filter("event", "kind", "=", (1,)),)))[0]
    assert fact.topic == "count" and fact.unit == "count" and fact.value == 2  # events 1 and 6
    assert fact.name == "number of rows of table 'event' where 'kind' equal to codes (1)"
    assert fact.refs == (RowRef("event", 1), RowRef("event", 6))


def test_many_rows_give_the_table_as_reference():
    fact = count_facts(TS, Count("member"), ComputeSettings(ref_limit=3))[0]
    assert fact.value == 25 and fact.refs == (RowRef("member"),)


@pytest.mark.parametrize("op, values, expected", [
    ("!=", (2,), 6), ("in", (1, 3), 4), ("not_in", (1, 3), 6),  # kinds 1,2,3,9 -> 2,4,2,2
])
def test_code_operators(op, values, expected):
    assert value(count_facts(TS, Count("event", filters=(Filter("event", "kind", op, values),)))) == expected


@pytest.mark.parametrize("op, values, expected", [
    ("<", (5,), 7), ("<=", (5,), 9), (">", (60,), 1), (">=", (60,), 2), ("between", (4, 5), 4),
])
def test_numeric_operators_skip_non_numbers(op, values, expected):
    # ages: 30 0 45 7 12 999 4 60 3 25 18 4 33 5 2 70 "" 5 41 9 1 29 0 11 999; 999 is a missing code, never a value
    # < 5: 0 4 3 4 2 1 0 = 7; <= 5 adds the two 5s = 9; > 60: 70 = 1; >= 60 adds 60 = 2; 4..5: 4 4 5 5
    facts = count_facts(TS, Count("member", filters=(Filter("member", "age", op, values),)))
    assert facts[0].value == expected
    assert "1 cells of 'member.age' skipped: empty or not a number" in facts[0].note


def test_filter_by_label_uses_the_code_map_case_insensitively():
    # grp 2 on 10 members, grp 1 on 12, grp 9 on 3
    assert value(count_facts(TS, Count("member", filters=(Filter("member", "grp", "=", ("rIGHt",), by="label"),)))) == 10
    assert value(count_facts(TS, Count("member", filters=(Filter("member", "grp", "in", ("Left", "Unknown"),
                                                                     by="label"),)))) == 15
    assert value(count_facts(TS, Count("member", filters=(Filter("member", "grp", "!=", ("Unknown",),
                                                                     by="label"),)))) == 22


def test_several_codes_may_share_a_label():
    # kind codes 2 and 5 are both "Beta"; only 2 occurs
    assert value(count_facts(TS, Count("event", filters=(Filter("event", "kind", "=", ("beta",), by="label"),)))) == 4


def test_unknown_label_gives_a_fact_that_says_so():
    fact = count_facts(TS, Count("event", filters=(Filter("event", "kind", "=", ("Delta",), by="label"),)))[0]
    assert fact.value is None and fact.name.endswith(": cannot be determined")
    assert "'Delta' is not in the codebook" in fact.note


def test_partly_unknown_labels_are_noted_and_left_out():
    fact = count_facts(TS, Count("event", filters=(Filter("event", "kind", "in", ("Alpha", "Delta"), by="label"),)))[0]
    assert fact.value == 2 and "'Delta' is not in the codebook and was left out" in fact.note


def test_label_without_a_codebook_cannot_be_determined():
    fact = count_facts(TS, Count("unit", filters=(Filter("unit", "flag_a", "=", ("yes",), by="label"),)))[0]
    assert fact.value is None and "no codebook labels" in fact.note


@pytest.mark.parametrize("count", [
    Count("nope"), Count("event", filters=(Filter("event", "nope", "=", (1,)),)),
    Count("event", unit=("nope",)), Count("event", filters=(Filter("nope", "age", "<", (5,)),), way=("ev_key",)),
    Count("event", filters=(YOUNG,)),  # no way
    Count("event", filters=(YOUNG,), way=("sub_no",)),  # event has no sub_no
])
def test_missing_table_column_unit_or_way_never_raises(count):
    fact = count_facts(TS, count)[0]
    assert fact.value is None and fact.name.endswith(": cannot be determined") and fact.note


@pytest.mark.parametrize("args", [("~", (1,)), ("=", ()), ("=", (1, 2)), ("between", (1,)), ("in", ()), ("<", ("x",))])
def test_a_bad_filter_is_a_programmer_error(args):
    with pytest.raises(ValueError):
        Filter("t", "c", *args)


def test_label_with_an_ordering_operator_or_a_bad_kind_is_an_error():
    with pytest.raises(ValueError):
        Filter("t", "c", "<", (1,), by="label")
    with pytest.raises(ValueError):
        Filter("t", "c", "=", (1,), by="word")


def test_semi_join_by_event_key_alone():
    # members with age < 5 sit in events 1, 2, 3, 5, 6, 8: six events; their units: 2+1+3+1+2+2 = 11
    way = ("ev_key",)
    assert value(count_facts(TS, Count("event", filters=(YOUNG,), way=way))) == 6
    assert value(count_facts(TS, Count("unit", filters=(YOUNG,), way=way))) == 11


def test_semi_join_by_event_key_and_unit_number():
    # the same members sit in units (1,1) (3,3) (5,1) (6,2) (8,1) (2,1) (6,1): seven units
    assert value(count_facts(TS, Count("unit", filters=(YOUNG,), way=("ev_key", "sub_no")))) == 7


def test_event_with_two_units_and_a_member_in_only_one_of_them():
    # event 1 has units 1 and 2; its young member (age 0) is in unit 1 only
    ways_both = Count("unit", filters=(Filter("member", "age", "=", (0,)),))
    by_event = count_facts(TS, replace(ways_both, way=("ev_key",)))
    by_unit = count_facts(TS, replace(ways_both, way=("ev_key", "sub_no")))
    # age 0: members 2 (event 1, unit 1) and 23 (event 6, unit 1): units of events 1, 6 = 2 + 2 = 4; units (1,1),(6,1) = 2
    assert value(by_event) == 4 and value(by_unit) == 2


def test_compare_ways_gives_both_numbers_and_the_difference():
    facts = compare_ways(TS, Count("unit", filters=(YOUNG,)), [("ev_key",), ("ev_key", "sub_no")])
    assert len(facts) == 1
    assert facts[0].value == "11 by ev_key; 7 by ev_key + sub_no; difference 4"
    assert facts[0].sentence == ("Number of rows of table 'unit' whose linked rows of table 'member' have age below 5, "
                                 "by link way: 11 linked by ev_key; 7 linked by ev_key + sub_no; "
                                 "difference 4 (ev_key minus ev_key + sub_no).")


def test_compare_ways_leaves_the_difference_out_when_a_way_fails():
    facts = compare_ways(TS, Count("unit", filters=(YOUNG,)), [("ev_key",), ("nope",)])
    assert len(facts) == 1 and facts[0].value == "11 by ev_key; nope: cannot be determined"
    assert "11 linked by ev_key; linked by nope it cannot be determined" in facts[0].sentence
    assert "difference" not in facts[0].sentence


def test_compare_ways_with_no_way_that_works_cannot_be_determined():
    facts = compare_ways(TS, Count("unit", filters=(YOUNG,)), [("nope",), ("nada",)])
    assert len(facts) == 1 and facts[0].value is None
    assert facts[0].sentence.startswith("Number of rows of table 'unit' whose linked rows of table 'member' have "
                                        "age below 5 by each link way cannot be determined: link way nope is not a "
                                        "column of both 'unit' and 'member'")
    assert compare_ways(TS, Count("unit"), [])[0].value is None


def test_filters_on_the_same_linked_table_must_hold_for_the_same_row():
    # members with age <= 5 and grp 1: only member 14 (event 7, unit 1); 5 distinct keys would give more if the
    # two conditions were met by different members
    filters = (Filter("member", "age", "<=", (5,)), Filter("member", "grp", "=", (1,)))
    assert value(count_facts(TS, Count("unit", filters=filters, way=("ev_key", "sub_no")))) == 1


def test_own_and_linked_filters_together():
    # members of events with kind 2 (events 2, 3, 7, 8) and age < 5: members 7 (event 3), 15 (event 8), 21 (event 2)
    filters = (Filter("event", "kind", "=", (2,)), YOUNG)
    assert value(count_facts(TS, Count("member", filters=(filters[0], filters[1]), way=("ev_key",)))) == 3
    # the same through the label Beta, units of those events: 1 + 3 + 1 + 2
    beta = Filter("event", "kind", "=", ("Beta",), by="label")
    assert value(count_facts(TS, Count("unit", filters=(beta,), way=("ev_key",)))) == 7


def test_filter_on_a_linked_table_that_matches_nothing_counts_zero():
    old = Filter("member", "age", ">", (1000,))
    assert value(count_facts(TS, Count("unit", filters=(old,), way=("ev_key",)))) == 0


def test_distinct_unit_count():
    # distinct ev_key of the units of young members, by event key and unit number: 1, 2, 3, 5, 6, 8
    count = Count("unit", unit=("ev_key",), filters=(YOUNG,), way=("ev_key", "sub_no"))
    fact = count_facts(TS, count)[0]
    assert fact.value == 6 and fact.name.startswith("number of distinct (ev_key) of table 'unit'")
    # distinct (ev_key, sub_no) of all members: 14
    assert value(count_facts(TS, Count("member", unit=("ev_key", "sub_no")))) == 14


def test_distinct_count_skips_empty_keys_and_says_so():
    ts = TableSet({"t": Table("t", {"k": ["a", "", "a", "b"]})})
    fact = count_facts(ts, Count("t", unit=("k",)))[0]
    assert fact.value == 2 and "1 rows with an empty key skipped" in fact.note


def test_share_with_both_denominators():
    # events with kind 2: 4 of 10 = 0.4; kinds 5 and 9 are... kind has codes 9 on events 5 and 9 -> 8 events with data
    count = Count("event", filters=(Filter("event", "kind", "=", (2,)),))
    facts = share_facts(TS, count, "kind")
    assert len(facts) == 1 and facts[0].value == 0.4 and facts[0].unit == "share" and facts[0].topic == "share"
    assert facts[0].note.startswith("4 of 10; known: 4 of 8")
    assert facts[0].sentence == (
        "Share of rows of table 'event' with kind = Beta (code 2) among rows of table 'event': 4 of 10 (0.4, i.e. 40.0%); "
        "among rows with a known 'kind' (not a missing code: Unknown (code 9)): 4 of 8 (0.5, i.e. 50.0%).")


def test_share_keeps_full_precision():
    # female members 10 of 25 all, 10 of 22 with a known grp
    count = Count("member", filters=(Filter("member", "grp", "=", ("Right",), by="label"),))
    facts = share_facts(TS, count, "grp")
    assert facts[0].value == 10 / 25
    assert "10 of 25 (0.4, i.e. 40.0%)" in facts[0].sentence and f"10 of 22 ({10 / 22!r}, i.e. {10 / 22 * 100!r}%)" in facts[0].sentence


def test_share_numerator_in_a_missing_code_is_left_out_of_the_known_share():
    # unknown members (grp 9): 3 of 25, but 0 of 22 with a known grp
    count = Count("member", filters=(Filter("member", "grp", "=", (9,)),))
    facts = share_facts(TS, count, "grp")
    assert facts[0].value == 3 / 25
    assert "3 of 25 (0.12, i.e. 12.0%)" in facts[0].sentence and "0 of 22 (0.0, i.e. 0.0%)" in facts[0].sentence


def test_share_without_known_missing_codes_notes_it():
    facts = share_facts(TS, Count("unit", filters=(Filter("unit", "flag_a", "=", (1,)),)), "flag_a")
    assert facts[0].value == 5 / 15
    assert "no missing codes are known" in facts[0].note
    assert "(no missing codes are known, so every row counts): 5 of 15" in facts[0].sentence


def test_share_of_distinct_units_among_a_given_base():
    # events with a young member (6 by event key) among events of kind 2 only? base: events with kind 2 -> 4;
    # numerator is the same kind of count restricted to the same base, so use the base as numerator's filter
    base = Count("unit", unit=("ev_key",), filters=(Filter("unit", "flag_a", "=", (1,)),))  # events 2, 3, 6, 8 -> 4
    numerator = Count("unit", unit=("ev_key",), filters=(Filter("unit", "flag_a", "=", (1,)), YOUNG),
                      way=("ev_key", "sub_no"))  # flag_a units that hold a young member: (2,1), (6,1), (8,1) -> 3 events
    facts = share_facts(TS, numerator, "flag_a", base=base)
    assert facts[0].value == 0.75 and "3 of 4 (0.75, i.e. 75.0%)" in facts[0].sentence


def test_share_with_zero_denominator_cannot_be_determined():
    nothing = Count("unit", filters=(Filter("unit", "flag_a", "=", (7,)),))
    facts = share_facts(TS, Count("unit"), "flag_a", base=nothing)
    assert facts[0].value is None and "0 of 0 (cannot be determined: the denominator is 0)" in facts[0].sentence
    assert "the denominator is 0" in facts[0].sentence.split("; among")[1]


def test_share_for_a_missing_column_or_table_cannot_be_determined():
    assert share_facts(TS, Count("unit"), "nope")[0].value is None
    assert share_facts(TS, Count("nope"), "x")[0].value is None


def test_sum_of_a_numeric_column_skips_non_numbers():
    # 0.5 + 0.25 + 0.125 + 0.0625 + 1.0 + 0.5 + 0.25 + 0.0 = 2.6875; "n/a" and the empty cell are skipped
    fact = sum_facts(TS, Count("event"), "prob")[0]
    assert fact.value == 2.6875 and fact.unit == "sum" and "2 cells skipped" in fact.note
    assert fact.name == "sum of 'prob' over rows of table 'event'"


def test_sum_over_linked_rows():
    # events 1, 2, 3, 5, 6, 8 have a young member: 0.5 + 0.25 + 0.125 + 0.0625 + (empty) + 0.5 = 1.4375
    fact = sum_facts(TS, Count("event", filters=(YOUNG,), way=("ev_key",)), "prob")[0]
    assert fact.value == 1.4375 and "1 cells skipped" in fact.note and "linked by ev_key" in fact.name


def test_sum_is_exact_for_many_small_floats():
    ts = TableSet({"t": Table("t", {"x": ["0.1"] * 10})})
    assert value(sum_facts(ts, Count("t"), "x")) == 1.0


def test_sum_leaves_out_the_rows_with_a_missing_code_and_says_how_many():
    table = Table("t", {"x": ["5", "999", "2", "", "999.0", "n/a"]})
    ts = TableSet({"t": table}, missing={("t", "x"): frozenset({"999"})})
    fact = sum_facts(ts, Count("t"), "x")[0]
    assert fact.value == 7.0
    assert "2 rows with a missing code of 'x' left out of the sum" in fact.note
    assert "2 cells skipped: empty or not a number" in fact.note
    assert sum_facts(TableSet({"t": table}), Count("t"), "x")[0].value == 2005.0  # no missing code known: all summed


def test_sum_of_nothing_is_zero_and_missing_column_cannot_be_determined():
    assert value(sum_facts(TS, Count("event", filters=(Filter("event", "kind", "=", (7,)),)), "prob")) == 0.0
    assert sum_facts(TS, Count("event"), "nope")[0].value is None
    assert sum_facts(TS, Count("nope"), "prob")[0].value is None


def test_share_is_never_pre_rounded():
    ts = TableSet({"t": Table("t", {"x": ["1"] + ["2"] * 21})})
    sentence = share_facts(ts, Count("t", filters=(Filter("t", "x", "=", (1,)),)), "x")[0].sentence
    assert "1 of 22 (0.045454545454545456, i.e. 4.545454545454546%)" in sentence
    assert "4.55" not in sentence


def test_sum_of_rows_without_a_number_cannot_be_determined_not_zero():
    table = Table("t", {"x": ["999", "", "n/a"]})
    ts = TableSet({"t": table}, missing={("t", "x"): frozenset({"999"})})
    fact = sum_facts(ts, Count("t"), "x")[0]
    assert fact.value is None and "cannot be determined" in fact.sentence and "none of the 3 selected rows" in fact.note
    assert sum_facts(ts, Count("t", filters=(Filter("t", "x", "=", (7,)),)), "x")[0].value == 0.0  # no rows at all


def test_sum_sentence_has_no_float_noise_and_no_point_zero_for_whole_numbers():
    ts = TableSet({"t": Table("t", {"x": ["0.1", "0.2", "0.0"], "n": ["2", "3", "4"]})})
    fact = sum_facts(ts, Count("t"), "x")[0]
    assert fact.value == 0.30000000000000004 and "0.3 (3 values" in fact.sentence
    assert "Sum of 'n' over rows of table 't': 9 (3 values" in sum_facts(ts, Count("t"), "n")[0].sentence


def test_flags_per_table_count_records_and_distinct_parent_keys():
    # event.flag_a: events 2, 3, 5 ("01"), 8; unit.flag_a: rows 3, 5, 9, 12, 13 -> events 2, 3, 6, 8, 8
    assert [f.value for f in flag_facts(TS, "event", "flag_a", ("ev_key",))] == [4, 4]
    facts = flag_facts(TS, "unit", "flag_a", ("ev_key",))
    assert [f.value for f in facts] == [5, 4] and facts[0].topic == "flag"
    assert facts[0].name == "number of records of table 'unit' with 'flag_a' = 1"
    assert facts[1].name == "number of distinct (ev_key) of table 'unit' with 'flag_a' = 1"


def test_flags_that_cannot_be_read():
    assert flag_facts(TS, "nope", "flag_a", ("ev_key",))[0].value is None
    assert flag_facts(TS, "unit", "nope", ("ev_key",))[0].value is None
    facts = flag_facts(TS, "unit", "flag_a", ("nope",))
    assert facts[0].value == 5 and facts[1].value is None


def test_age_below_a_threshold_zero_is_valid_and_999_is_missing():
    # valid ages (999 left out, 23 rows): below 5: 0 4 3 4 2 1 0 = 7; at or below 5 adds two 5s = 9;
    # missing code: 2; zero: 2; one cell is empty
    facts = threshold_facts(TS, Count("member"), "age", 5)
    assert [f.value for f in facts] == [7, 9, 2, 2]
    assert all(f.topic == "age" and f.unit == "count" for f in facts)
    assert "1 cells of 'age' skipped" in facts[0].note
    assert facts[3].name == "number of rows of table 'member' with 'age' equal to zero (a valid value)"


def test_threshold_without_missing_codes_counts_the_code_as_a_number():
    ts = TableSet({"t": Table("t", {"age": ["-1", "0", "3"]})})
    assert [f.value for f in threshold_facts(ts, Count("t"), "age", 3)] == [2, 3, 0, 1]


def test_threshold_on_distinct_units_with_a_linked_filter():
    # members aged below 5 of events of kind 2 (members 7, 15, 21): distinct events 3, 8, 2 = 3
    count = Count("member", unit=("ev_key",), filters=(Filter("event", "kind", "=", (2,)),), way=("ev_key",))
    facts = threshold_facts(TS, count, "age", 5)
    assert facts[0].value == 3 and facts[0].name.startswith("number of distinct (ev_key) of rows of table 'member'")


def test_threshold_missing_column_or_table():
    assert threshold_facts(TS, Count("member"), "nope", 5)[0].value is None
    assert threshold_facts(TS, Count("nope"), "age", 5)[0].value is None


def test_a_code_with_two_labels_answers_to_each_of_them():
    # kind code 1 has two labels from two codebook versions: "Alpha | Alpha prime"; two events have kind 1
    ts = TableSet({"event": TS.tables["event"]}, codes={("event", "kind"): {"1": "Alpha | Alpha prime", "2": "Beta"}})
    for label in ("Alpha", "alpha prime"):
        assert value(count_facts(ts, Count("event", filters=(Filter("event", "kind", "=", (label,), by="label"),)))) == 2


def test_share_with_a_base_on_another_table_cannot_be_determined():
    base = Count("event", filters=(Filter("event", "kind", "=", (2,)),))
    facts = share_facts(TS, Count("member"), "grp", base=base)
    assert len(facts) == 1 and facts[0].value is None and facts[0].name.endswith("cannot be determined")
    assert "same table" in facts[0].note


def test_share_counts_only_rows_that_also_pass_the_base_filters():
    # numerator: events of kind 2 (4 events: 2, 3, 7, 8); base: events with flag_a = 1 (2, 3, 5, 8 -> 4 events);
    # the counted events are those in both: 2, 3, 8 -> 3 of 4, never more than the base
    count = Count("event", filters=(Filter("event", "kind", "=", (2,)),))
    base = Count("event", filters=(Filter("event", "flag_a", "=", (1,)),))
    facts = share_facts(TS, count, "kind", base=base)
    assert facts[0].value == 0.75 and "3 of 4 (0.75, i.e. 75.0%)" in facts[0].sentence


def test_sentences_name_the_unit_the_filters_and_the_label_next_to_each_code():
    left = Filter("member", "grp", "=", ("Left",), by="label")  # label -> code 1, shown with both
    distinct = count_facts(TS, Count("unit", unit=("ev_key",), filters=(left,), way=("ev_key", "sub_no")))[0]
    assert distinct.sentence == ("10 distinct (ev_key) among the rows of table 'unit' whose linked rows of table "
                                 "'member' (linked by ev_key + sub_no) have grp = Left (code 1).")
    two = Count("member", filters=(Filter("member", "grp", "in", (1, "09")), Filter("member", "age", "<", (5,))))
    assert count_facts(TS, two)[0].sentence.startswith(
        "0 rows of table 'member' with grp in (Left (code 1), Unknown (code 9)) and age below 5 (1 cells")
    plain = count_facts(TS, Count("event", filters=(Filter("event", "flag_a", "=", (1,)),)))[0]
    assert plain.sentence == "4 rows of table 'event' with flag_a = 1."  # no label known: the code alone


def test_a_count_that_cannot_be_determined_says_why_in_its_sentence():
    fact = count_facts(TS, Count("nope"))[0]
    assert fact.value is None and fact.sentence == "Number of rows of table 'nope' cannot be determined: no table 'nope'."


def test_sum_flag_and_threshold_sentences():
    summed = sum_facts(TS, Count("event", filters=(Filter("event", "kind", "=", (2,)),)), "prob")[0]
    assert summed.sentence == "Sum of 'prob' over rows of table 'event' with kind = Beta (code 2): 1.875 (4 values added)."
    flags = flag_facts(TS, "event", "flag_a", ("ev_key",))
    assert [f.sentence for f in flags] == ["4 rows of table 'event' have flag_a = 1.",
                                           "4 distinct (ev_key) of table 'event' have flag_a = 1."]
    ages = threshold_facts(TS, Count("member"), "age", 5)
    assert ages[0].sentence.startswith("7 rows of table 'member' with 'age' below 5")
    assert ages[2].sentence.startswith("2 rows of table 'member' with 'age' a missing code (Not known (code 999))")
    assert ages[3].sentence.startswith("2 rows of table 'member' with 'age' equal to zero (a valid value)")


def test_a_missing_code_is_not_a_value_of_a_numeric_range_whatever_its_number():
    # 9999 is a missing code of the column: the weight below 3 holds 0 and 2 only; 500 is no code here, so it is a value
    ts = TableSet({"t": Table("t", {"weight": ["9999", "0", "2", "3", "500", "9999"]})},
                  missing={("t", "weight"): frozenset({"9999"})})
    assert value(count_facts(ts, Count("t", filters=(Filter("t", "weight", "<", (3,)),)))) == 2
    assert value(count_facts(ts, Count("t", filters=(Filter("t", "weight", "<=", (3,)),)))) == 3
    assert value(count_facts(ts, Count("t", filters=(Filter("t", "weight", "between", (-5, 3)),)))) == 3
    assert value(count_facts(ts, Count("t", filters=(Filter("t", "weight", ">", (-5,)),)))) == 4  # 0 2 3 500


def test_a_missing_code_is_not_a_value_of_a_range_on_a_linked_table():
    ts = TableSet({"a": Table("a", {"k": ["1", "2", "3"]}), "b": Table("b", {"k": ["1", "2", "3"], "v": ["-1", "1", "5"]})},
                  missing={("b", "v"): frozenset({"-1"})})
    count = Count("a", filters=(Filter("b", "v", "<", (3,)),), way=("k",))
    assert value(count_facts(ts, count)) == 1  # only k=2: the -1 of k=1 is "no data"
