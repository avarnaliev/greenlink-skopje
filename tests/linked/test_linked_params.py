"""The type and the parameters of a part (F03 part 10, T-B, 1.12.2026): synthetic tables with invented names and
hand-written parts; nothing here is taken from a real question or a real data set."""

from datetime import date, time

import pytest

from genai_skopje.linked.codebook import codebook_from_rows
from genai_skopje.linked.dates import DateConvention, Window
from genai_skopje.linked.params import TYPES, Cond, ParamSettings, PartParams, counted_tables, params_of
from genai_skopje.linked.table import Table, TableSet
from tablefixtures import small_set

ROWS = {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["event", "kind", "1", "Alpha"]),
    (3, ["event", "kind", "2", "Beta"]),
    (4, ["event", "kind", "3", "Gamma"]),
    (5, ["event", "kind", "9", "Unknown"]),
    (6, ["member", "grp", "1", "Left"]),
    (7, ["member", "grp", "2", "Right"]),
    (8, ["member", "grp", "9", "Unknown"]),
    (9, ["member", "age", "999", "Not known"]),
]}
BOOK = codebook_from_rows("codes", ROWS)

SITE = Table.from_csv_text("site", "site_id,zone,side,day\n1,1,1,1\n2,2,2,2\n3,1,2,6\n")
REPORT = Table.from_csv_text(
    "report", "site_id,seq,state,estimated_total,volume\n1,1,1,10,5\n1,2,2,20,6\n2,1,1,5,7\n3,1,3,8,9\n3,2,1,1,2\n")
REVISION = Table.from_csv_text(
    "revision", "site_id,variable,old_value,new_value,changed_date\n1,zone,1,2,2020-01-05\n2,side,2,1,2021-03-01\n")
SITE_CODES = {
    ("report", "state"): {"1": "Estimated", "2": "Recorded", "3": "Withdrawn"},
    ("site", "zone"): {"1": "North", "2": "South"},
    ("site", "side"): {"1": "North", "2": "East"},
    ("site", "day"): {"1": "Monday", "2": "Tuesday", "6": "Saturday"},
}
SITE_BOOK = codebook_from_rows("c", {"c": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["report", "state", "1", "Estimated"]), (3, ["report", "state", "2", "Recorded"]),
    (4, ["report", "state", "3", "Withdrawn"]),
    (5, ["site", "zone", "1", "North"]), (6, ["site", "zone", "2", "South"]),
    (7, ["site", "side", "1", "North"]), (8, ["site", "side", "2", "East"]),
    (9, ["site", "day", "1", "Monday"]), (10, ["site", "day", "2", "Tuesday"]), (11, ["site", "day", "6", "Saturday"]),
]})


def sites() -> TableSet:
    return TableSet({"site": SITE, "report": REPORT}, codes=SITE_CODES)


def run(part, context="", guide="", ts=None, book=BOOK, convention=None, settings=ParamSettings()):
    return params_of(part, context, guide, ts or small_set(), book, None, convention, settings)


def labels(items):
    return [c.label for c in items]


# ---- the contract

def test_the_types_of_the_contract_are_the_nine_left_after_the_merge():
    assert TYPES == ("count", "sum", "time", "lookup", "changes", "code_meaning", "whole_table", "missing", "guide")


def test_a_params_object_has_empty_defaults():
    assert PartParams("count") == PartParams("count", "", "", (), (), (), (), None, None, (), frozenset(), (), (),
                                             None, (), False, False, False)
    assert Cond("t", "c", "in").high_inclusive is False and Cond("t", "c", "in").low_inclusive is True


# ---- the counted table and the top table

def test_the_noun_after_a_counting_lead_is_the_unit_and_the_key_table_is_the_top():
    found = run("How many members are there in all?")
    assert (found.unit, found.top) == ("member", "event")


def test_no_noun_makes_the_top_table_the_unit():
    assert run("How many are Left?").unit == "event"


@pytest.mark.parametrize("part, expected", [
    ("How many unit members are there?", ["member"]),          # the head noun is the last one
    ("How many members and units are there?", ["member", "unit"]),
    ("How many units or events were there?", ["unit", "event"]),
    ("The member records of kind Alpha", ["member"]),
    ("Events were recorded", ["event"]),
    ("Tell me about the weather", []),
    ("How many memberships are there?", []),                   # a longer word is no plural of the table name
])
def test_counted_tables(part, expected):
    assert counted_tables(part, small_set()) == expected


def test_a_table_with_a_name_of_two_words_is_found_by_both_words():
    ts = TableSet({"road_user": Table.from_csv_text("road_user", "id,x\n1,2\n")})
    assert counted_tables("How many road users were there?", ts) == ["road_user"]
    assert counted_tables("How many users were there?", ts) == []


# ---- the type

def test_a_count_with_a_label_is_count_and_the_label_is_a_condition_with_its_code():
    found = run("How many events of kind Alpha are there?")
    assert found.type == "count"
    assert found.conds == (Cond("event", "kind", "in", ("1",), label="kind = Alpha (code 1)", refs=found.conds[0].refs),)
    assert found.conds[0].refs[0].row == 2


def test_a_count_with_no_condition_is_the_whole_table():
    assert (run("How many members are there?").type, run("How many members are there?").unit) == ("whole_table",
                                                                                                  "member")


def test_a_part_with_a_word_of_interpretation_and_no_counting_is_for_the_guide():
    assert run("Why is the data limited?").type == "guide"


def test_a_part_with_nothing_to_recognise_has_no_type():
    assert run("Tell me").type == ""


def test_an_interpretation_word_with_a_counting_word_is_no_guide_part():
    assert run("Explain how many members there are").type == "whole_table"


def test_a_share_word_gives_the_share_type_with_the_label_as_a_condition():
    found = run("What share of members are Left?")
    assert (found.type, found.share, found.unit, labels(found.conds)) == ("count", True, "member",
                                                                          ["grp = Left (code 1)"])


def test_two_counted_tables_keep_the_type_and_the_second_is_a_note():
    found = run("How many members and units are there?")
    assert (found.type, found.unit, found.notes) == ("whole_table", "member", ("unit:unit",))


def test_a_condition_on_another_table_with_two_ways_gives_two_ways_from_the_data():
    found = run("How many units are linked to Left members?")
    assert (found.type, found.two_ways, found.unit) == ("count", True, "unit")
    assert [(c.table, c.column) for c in found.conds] == [("member", "grp")]


def test_a_condition_on_a_table_with_one_way_is_no_two_ways():
    found = run("How many members of events of kind Beta are there?")
    assert (found.type, found.two_ways, found.share) == ("count", False, False)
    assert found.unit == "member"


def test_a_comparison_word_gives_two_ways():
    found = run("Compare members of kind Alpha")
    assert (found.type, found.two_ways) == ("count", True)


def test_a_range_is_a_condition_on_the_unit_table_and_a_bound_on_the_limit_is_included():
    found = run("How many members aged at least 18 are there?")
    assert found.type == "count"
    assert found.conds == (Cond("member", "age", "range", low=18.0, high=None, low_inclusive=True,
                                high_inclusive=False, label="age in range"),)


def test_a_range_under_a_number_excludes_that_number():
    found = run("How many members aged under 18 are there?")
    assert (found.conds[0].low, found.conds[0].high, found.conds[0].high_inclusive) == (None, 18.0, False)


def test_a_range_between_two_numbers_includes_both_ends():
    cond = run("How many members aged between 5 and 10?").conds[0]
    assert (cond.low, cond.high, cond.low_inclusive, cond.high_inclusive) == (5.0, 10.0, True, True)


def test_a_flag_of_the_counted_table_is_a_condition_on_that_table():
    found = run("How many units have flag a?")
    assert (found.unit, [(c.table, c.column, c.values) for c in found.conds]) == ("unit", [("unit", "flag_a", ("1",))])


def test_a_flag_the_part_gives_to_another_table_stays_with_that_table():
    found = run("How many members of events with flag a are there?")
    assert [(c.table, c.column) for c in found.conds] == [("event", "flag_a")]


# ---- labels: area, groups, or, excluded

def test_a_field_of_the_top_table_that_the_documents_name_is_the_area():
    found = run("How many members of events of kind Beta are there?", context="The kind of an event is its area.")
    assert [(c.table, c.column) for c in found.area] == [("event", "kind")]
    assert found.conds == ()


def test_the_same_field_not_named_in_the_documents_is_an_ordinary_condition():
    found = run("How many members of events of kind Beta are there?", context="Nothing is said here.")
    assert found.area == ()
    assert [(c.table, c.column) for c in found.conds] == [("event", "kind")]


def test_two_labels_of_one_field_make_one_group_each():
    found = run("How many members are Left and how many are Right?")
    assert found.conds == ()
    assert [labels(g) for g in found.groups] == [["grp = Left (code 1)"], ["grp = Right (code 2)"]]


def test_two_labels_joined_by_or_are_one_condition_with_both_codes():
    found = run("How many members are Left or Right?")
    assert found.groups == ()
    assert [(c.column, c.values) for c in found.conds] == [("grp", ("1", "2"))]


def test_a_label_found_in_two_columns_gives_one_group_per_column_naming_it():
    found = params_of("How many sites are North?", "", "", sites(), SITE_BOOK)
    assert found.type == "count"
    assert found.conds == ()
    assert [[(c.table, c.column) for c in g] for g in found.groups] == [[("site", "side")], [("site", "zone")]]
    assert [labels(g) for g in found.groups] == [["side = North (code 1)"], ["zone = North (code 1)"]]


def test_a_negated_label_is_excluded_and_no_filter():
    found = run("How many members are other than Left?")
    assert found.conds == ()
    assert [(c.column, c.op, c.values, c.label) for c in found.excluded] == [
        ("grp", "not_in", ("1",), "grp is not Left (code 1)")]


# ---- sum

def test_a_summed_column_named_by_its_words_gives_the_sum_type_and_its_table_is_the_unit():
    found = params_of("What is the estimated total of the reports?", "", "", sites(), SITE_BOOK)
    assert (found.type, found.unit, found.sum_column) == ("sum", "report", ("report", "estimated_total"))


def test_the_label_a_summed_column_estimates_is_the_estimated_label_and_no_filter():
    found = params_of("What is the estimated total of the reports?", "", "", sites(), SITE_BOOK)
    assert found.estimated == Cond("report", "state", "in", ("1",), label="state = Estimated (code 1)")
    assert found.conds == ()
    assert found.groups == ()


def test_a_label_the_guide_excludes_is_excluded_from_the_sum_and_plus_is_noted():
    found = params_of("What is the estimated total of the reports plus the Withdrawn ones?", "",
                      "A sum is defined as the estimated total of the reports, excluding Withdrawn reports.",
                      sites(), SITE_BOOK)
    assert found.type == "sum"
    assert [(c.column, c.op, c.values) for c in found.excluded] == [("state", "not_in", ("3",))]
    assert (found.conds, found.groups) == ((), ())
    assert found.notes == ("plus",)


def test_a_sum_word_with_no_summed_column_is_no_sum():
    assert run("What is the total of the members of kind Alpha?").type == "count"


def test_a_key_column_is_never_a_summed_column():
    assert params_of("What is the total of the sites?", "", "", sites(), SITE_BOOK).sum_column is None


# ---- windows, weekdays, dates, the weekday check

def test_a_window_and_weekdays_give_the_window_type_and_the_end_is_the_part_of_the_window():
    found = run("How many events happened from 7:00 to 9:00 on weekdays?")
    assert found.type == "time"
    assert found.windows == (Window(time(7, 0), time(9, 0)),)
    assert found.weekdays == frozenset({0, 1, 2, 3, 4})


def test_a_written_date_gives_the_date_type_with_the_text_and_the_meaning():
    found = run("How many events were there on 07/09/2029?", convention=DateConvention.DMY)
    assert found.type == "time"
    assert found.dates == (("07/09/2029", date(2029, 9, 7)),)


def test_the_same_text_under_another_convention_means_another_day():
    found = run("How many events were there on 07/09/2029?", convention=DateConvention.MDY)
    assert found.dates == (("07/09/2029", date(2029, 7, 9)),)


def test_a_check_word_with_a_weekday_coded_column_is_the_weekday_check():
    found = params_of("Does the day column disagree with the calendar?", "", "", sites(), SITE_BOOK)
    assert (found.type, found.weekday_check) == ("time", True)


def test_a_check_word_without_a_weekday_coded_column_is_no_weekday_check():
    assert run("Do the members mismatch?").weekday_check is False


# ---- keys, changes, a code by name, a missing noun

def test_a_sub_record_number_written_with_its_word_gives_lookup_with_the_keys():
    found = run("Show the row of unit sub 2")
    assert found.type == "lookup"
    assert ("unit", "sub_no", "2") in found.keys


def test_a_key_in_a_table_of_changes_gives_changes():
    ts = TableSet({"site": SITE, "revision": REVISION})
    found = params_of("What changed for site 2?", "", "", ts, SITE_BOOK)
    assert found.type == "changes"


def test_a_change_word_with_a_table_of_changes_gives_changes():
    ts = TableSet({"site": SITE, "revision": REVISION})
    assert params_of("Which values were changed?", "", "", ts, SITE_BOOK).type == "changes"


def test_a_change_word_without_a_table_of_changes_is_no_changes():
    assert run("Which values were changed?").type != "changes"


def test_a_field_written_with_its_code_and_no_counting_is_a_code_meaning():
    found = run("What does kind 2 mean?")
    assert (found.type, found.code) == ("code_meaning", ("event", "kind", "2"))


def test_the_same_words_with_a_counting_word_are_a_count_of_that_label():
    found = run("How many events have kind 2?")
    assert found.type == "count"
    assert found.code == ("event", "kind", "2")
    assert [(c.table, c.column, c.values, c.label) for c in found.conds] == [
        ("event", "kind", ("2",), "kind = Beta (code 2)")]


def test_a_code_meaning_is_asked_in_two_different_shapes_and_gives_the_same_type():
    # a type used by no more than one question of the check stays only with two shapes of its own
    for part in ("What does kind 2 mean?", "Explain the label of kind 3", "Which label is kind 1?"):
        found = run(part)
        assert (found.type, found.share, found.two_ways) == ("code_meaning", False, False), part
        assert found.code is not None and found.code[:2] == ("event", "kind")


def test_a_lookup_is_asked_in_two_different_shapes_and_gives_the_same_type():
    tables = {name: Table.from_csv_text(name, "rec_id,left_ref,x\nQW7316,2,5\nQW7316,3,6\n") for name in ("ta", "tb")}
    for part in ("Show the rows of QW7316, left 2", "Give the values of QW7316 with left 3"):
        found = params_of(part, "", "", TableSet(tables), BOOK)
        assert found.type == "lookup", part
        assert {c for _, c, _ in found.keys} >= {"rec_id", "left_ref"}


def test_a_code_the_codebook_does_not_know_is_no_code_meaning():
    assert run("What does kind 7 mean?").type != "code_meaning"


def test_a_ranking_noun_no_table_has_is_missing():
    assert run("Rank the events by budget").type == "missing"


# ---- never raises

def test_an_empty_table_set_gives_no_type():
    assert params_of("How many are there?", "", "", TableSet({}), BOOK) == PartParams(type="")


def test_an_empty_part_gives_no_type_and_the_top_table():
    found = run("")
    assert (found.type, found.top) == ("", "event")


def test_every_type_is_one_of_the_types_or_empty():
    for part in ("How many members are there?", "Why?", "Compare members", "What share of members are Left?", ""):
        assert run(part).type in (*TYPES, "")


def test_a_single_table_with_no_relation_is_the_top_and_the_unit():
    ts = TableSet({"solo": Table.from_csv_text("solo", "a,b\n1,2\n3,4\n")})
    found = params_of("How many rows are there?", "", "", ts, BOOK)
    assert (found.type, found.top, found.unit) == ("whole_table", "solo", "solo")


def test_a_label_the_part_and_the_guide_both_exclude_is_excluded_once():
    found = params_of("What is the estimated total of the reports excluding Withdrawn reports?", "",
                      "A sum is defined as the estimated total of the reports, excluding Withdrawn reports.",
                      sites(), SITE_BOOK)
    assert [(c.column, c.values) for c in found.excluded] == [("state", ("3",))]


# ---- tables whose names share a start and an end, an area named by the documents, a second counted unit

SITE_T = Table.from_csv_text("zz_site_v1", "site_id,zone,side\n1,1,1\n2,2,2\n3,1,2\n")
PERSON_T = Table.from_csv_text(
    "zz_person_v1", "site_id,person_no,age,cls\n1,1,30,1\n1,2,5,2\n2,1,18,1\n3,1,-1,1\n3,2,40,2\n")
THING_T = Table.from_csv_text("zz_thing_v1", "site_id,person_no,thing_no,tag\n1,1,1,1\n1,1,2,2\n2,1,1,1\n3,2,1,2\n")
FAMILY_T = Table.from_csv_text("zz_family_v1", "fam_id,size\n1,3\n2,4\n")
PREFIXED_CODES = {
    ("zz_site_v1", "zone"): {"1": "North", "2": "South"}, ("zz_site_v1", "side"): {"1": "North", "2": "East"},
    ("zz_person_v1", "cls"): {"1": "Adult", "2": "Child"}, ("zz_thing_v1", "tag"): {"1": "Red", "2": "Blue"},
    ("zz_person_v1", "age"): {"-1": "Unknown"},
}
PREFIXED_BOOK = codebook_from_rows("c", {"c": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["zz_site_v1", "zone", "1", "North"]), (3, ["zz_site_v1", "zone", "2", "South"]),
    (4, ["zz_site_v1", "side", "1", "North"]), (5, ["zz_site_v1", "side", "2", "East"]),
    (6, ["zz_person_v1", "cls", "1", "Adult"]), (7, ["zz_person_v1", "cls", "2", "Child"]),
    (8, ["zz_thing_v1", "tag", "1", "Red"]), (9, ["zz_thing_v1", "tag", "2", "Blue"]),
]})


def prefixed(part, context="", guide="", settings=ParamSettings()):
    ts = TableSet({"zz_site_v1": SITE_T, "zz_person_v1": PERSON_T, "zz_thing_v1": THING_T}, codes=PREFIXED_CODES)
    return params_of(part, context, guide, ts, PREFIXED_BOOK, None, None, settings)


def test_a_table_is_found_by_the_words_that_tell_it_from_the_others():
    ts = TableSet({"zz_site_v1": SITE_T, "zz_person_v1": PERSON_T, "zz_thing_v1": THING_T})
    assert counted_tables("How many persons are there?", ts) == ["zz_person_v1"]
    assert counted_tables("How many v1 are there?", ts) == []


def test_a_plural_ending_in_ies_is_the_table_of_a_name_ending_in_y():
    ts = TableSet({"zz_family_v1": FAMILY_T, "zz_site_v1": SITE_T})
    assert counted_tables("How many families are there?", ts) == ["zz_family_v1"]


@pytest.mark.parametrize("part", ["What share of persons are Adult?", "What percentage of the persons are Adult?",
                                  "Among persons, what proportion are Adult?"])
def test_the_noun_after_a_share_or_among_lead_is_the_unit(part):
    found = prefixed(part)
    assert (found.unit, found.top) == ("zz_person_v1", "zz_site_v1")


def test_a_noun_further_than_the_reach_is_not_the_unit():
    assert prefixed("How many one two three four five six seven persons").unit == "zz_site_v1"
    assert prefixed("How many one two three four five persons").unit == "zz_person_v1"


def test_a_second_counted_unit_is_a_note_and_the_type_stays():
    found = prefixed("How many persons are there, and how many sites are there?")
    assert (found.type, found.unit, found.notes) == ("whole_table", "zz_person_v1", ("unit:zz_site_v1",))


def test_the_same_unit_twice_gives_no_note():
    assert prefixed("How many persons are there, and how many persons are Adult?").notes == ()


def test_a_label_in_two_fields_of_the_top_table_is_the_area_when_the_documents_name_one_field():
    found = prefixed("How many persons of sites in North are Adult?", context="The zone of a site is its area.")
    assert [(c.table, c.column, c.values) for c in found.area] == [("zz_site_v1", "zone", ("1",))]
    assert found.groups == ()


def test_a_label_in_two_fields_stays_a_group_per_field_when_the_documents_name_neither():
    found = prefixed("How many persons of sites in North are Adult?", context="Nothing is said.")
    assert found.area == ()
    assert [[c.column for c in g] for g in found.groups] == [["side"], ["zone"]]


def test_a_second_area_label_of_the_same_field_makes_a_group_each():
    found = prefixed("How many persons of sites in North and South are there?", context="The zone is the area.")
    assert sorted(c.values for g in found.groups for c in g) == [("1",), ("2",)]


def test_a_code_named_with_a_count_word_is_a_count_that_keeps_the_code():
    found = prefixed("How many things have tag 2?")
    assert (found.type, found.unit, found.code) == ("count", "zz_thing_v1", ("zz_thing_v1", "tag", "2"))
    assert [(c.column, c.values) for c in found.conds] == [("tag", ("2",))]


def test_a_code_named_with_a_sum_word_only_is_still_not_a_code_count():
    assert prefixed("What is the total of tag 2?").code is None


def test_a_linked_table_written_as_records_with_a_condition_is_the_group_by_the_long_way():
    assert "long" in prefixed("How many persons are linked to thing records with tag Red?").notes
    assert "long" not in prefixed("How many persons are linked to things with tag Red?").notes


def test_a_window_with_a_condition_on_a_linked_table_is_a_window_and_no_two_ways():
    found = prefixed("How many persons linked to things with tag Red came from 7:00 to 9:00 on weekdays?")
    assert (found.type, found.unit) == ("time", "zz_person_v1")


def test_a_comparison_word_with_a_window_is_still_two_ways():
    found = prefixed("Compare persons linked to things with tag Red from 7:00 to 9:00 on weekdays")
    assert (found.type, found.two_ways) == ("count", True)


def test_a_code_count_with_no_counted_noun_is_counted_on_the_table_of_the_field():
    found = prefixed("How many rows have tag 2?")
    assert (found.type, found.unit) == ("count", "zz_thing_v1")


# ---- a named scenario of the guide (window, weekdays, range), taken when the part shares two of its words

SCENARIO = ("The peak shopping scenario: age 30 - 45 inclusive; Saturday - Sunday; 17:30 inclusive to 19:00 exclusive, "
            "by the till clock.\nOther lines say nothing.")


def test_a_part_that_names_the_scenario_by_two_words_takes_its_window_weekdays_and_range():
    found = prefixed("During peak shopping hours, count the persons who are Adult.", guide=SCENARIO)
    assert found.windows == (Window(time(17, 30), time(19, 0)),)
    assert found.weekdays == frozenset({5, 6})
    assert [(c.column, c.low, c.high, c.high_inclusive) for c in found.conds if c.op == "range"] == [
        ("age", 30.0, 45.0, True)]
    assert found.type == "time"


def test_one_shared_word_is_not_enough_even_in_a_hyphened_name():
    assert prefixed("Of the peak-time list, how many persons are Adult?", guide=SCENARIO).windows == ()
    assert prefixed("How many persons are Adult at the peak?", guide=SCENARIO).windows == ()


def test_two_hyphened_words_that_the_guide_shares_take_its_window():
    found = prefixed("Of the peak-shopping list, how many persons are Adult?", guide=SCENARIO)
    assert found.windows == (Window(time(17, 30), time(19, 0)),)


ONE_WORD = ParamSettings(one_scenario_one_word=True)


def test_by_default_a_group_part_still_needs_two_shared_words():
    assert prefixed("Count the Adult persons inside the peak group.", guide=SCENARIO).windows == ()


def test_one_scenario_sentence_and_a_part_that_names_a_group_with_one_shared_word_take_it():
    for part in ("Count the Adult persons inside the peak-time group.", "Count the Adult persons inside the peak group."):
        found = prefixed(part, guide=SCENARIO, settings=ONE_WORD)
        assert found.windows == (Window(time(17, 30), time(19, 0)),)
        assert found.weekdays == frozenset({5, 6})


def test_a_group_word_with_no_shared_word_or_with_two_scenario_sentences_takes_no_scenario():
    other = "The quiet morning scenario: age 1 - 3 inclusive; Monday - Friday; 06:00 to 07:00, by the till clock."
    assert prefixed("Count the Adult persons inside the night-time group.", guide=SCENARIO, settings=ONE_WORD).windows == ()
    assert prefixed("Count the Adult persons inside the peak-time group.", guide=SCENARIO + "\n" + other,
                    settings=ONE_WORD).windows == ()
    assert prefixed("Count the Adult persons inside the peak group.", guide=SCENARIO + "\n" + other,
                    settings=ONE_WORD).windows == ()


def test_a_sentence_that_is_no_scenario_is_not_read():
    guide = SCENARIO.replace("scenario", "remark")
    assert prefixed("During peak shopping hours, count the persons who are Adult.", guide=guide).windows == ()


def test_the_window_the_part_writes_beats_the_guides_scenario():
    found = prefixed("During peak shopping hours, count the persons who came from 10:00 to 11:00.", guide=SCENARIO)
    assert found.windows == (Window(time(10, 0), time(11, 0)),)


def test_the_range_the_part_writes_beats_the_guides_scenario_range():
    found = prefixed("During peak shopping hours over 40, count the persons who are Adult.", guide=SCENARIO)
    assert [(c.low, c.high) for c in found.conds if c.op == "range"] == [(40.0, None)]


MEMBER_T = Table.from_csv_text("zz_member_v1", "site_id,member_no,cls,kind\n1,1,1,1\n1,2,2,2\n2,1,1,2\n3,1,2,1\n")
MEMBER_CODES = {("zz_member_v1", "cls"): {"1": "Adult", "2": "Child"},
                ("zz_member_v1", "kind"): {"1": "Adult", "2": "Minor"}}
MEMBER_BOOK = codebook_from_rows("c", {"c": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["zz_member_v1", "cls", "1", "Adult"]), (3, ["zz_member_v1", "cls", "2", "Child"]),
    (4, ["zz_member_v1", "kind", "1", "Adult"]), (5, ["zz_member_v1", "kind", "2", "Minor"]),
]})


def members(part, context="", guide=""):
    ts = TableSet({"zz_site_v1": SITE_T, "zz_member_v1": MEMBER_T}, codes=MEMBER_CODES)
    return params_of(part, context, guide, ts, MEMBER_BOOK)


def test_a_label_in_two_columns_of_the_unit_table_goes_to_the_column_the_documents_name():
    found = members("How many members are Adult?", context="The kind of a member is written in the register.")
    assert [(c.table, c.column, c.values) for c in found.conds] == [("zz_member_v1", "kind", ("1",))]
    assert found.groups == ()


def test_a_label_in_two_columns_of_the_unit_table_is_a_group_per_column_when_the_documents_name_neither():
    found = members("How many members are Adult?", context="Nothing is said.")
    assert found.conds == ()
    assert [[(c.table, c.column) for c in g] for g in found.groups] == [
        [("zz_member_v1", "cls")], [("zz_member_v1", "kind")]]


def test_a_label_in_two_columns_the_documents_both_name_is_a_group_per_column():
    found = members("How many members are Adult?", context="The kind and the cls of a member are written.")
    assert [g[0].column for g in found.groups] == ["cls", "kind"]


def test_a_plural_of_a_one_word_label_is_read_as_that_label():
    found = members("How many members are Minors?")
    assert [(c.column, c.values) for c in found.conds] == [("kind", ("2",))]


def test_a_plural_of_a_word_that_is_no_label_is_left_alone():
    assert members("How many members are Adultss?").conds == ()


def test_a_group_with_no_counted_noun_is_counted_on_the_one_linked_table_of_its_conditions():
    found = prefixed("Of that group in North, how many were Adult?")
    assert (found.type, found.unit) == ("count", "zz_person_v1")
    assert prefixed("Of that group in North, how many were there?").unit == "zz_site_v1"
    assert prefixed("In North, how many were Adult?").unit == "zz_site_v1"


def test_a_leading_demonstrative_before_the_counted_noun_is_skipped():
    ts = TableSet({"zz_site_v1": SITE_T, "zz_person_v1": PERSON_T, "zz_thing_v1": THING_T})
    assert counted_tables("What proportion of those person entries is that?", ts) == ["zz_person_v1"]


# ---- a summed column named in two tables: the counted unit's table, else the finer records

LOT_T = Table.from_csv_text(
    "lot", "lot_id,zone,net_weight,basis,status\n" + "".join(
        f"{i},{1 + i % 2},{100 + i * 7},{1 + i % 2},{1 + i % 3}\n" for i in range(1, 41)))
PIECE_T = Table.from_csv_text(
    "piece", "lot_id,piece_no,weight_net,basis,status\n" + "".join(
        f"{i},{n},{20 + i * 3 + n * 11},{1 + n % 2},{1 + (i + n) % 3}\n" for i in range(1, 41) for n in (1, 2, 3)))
TWIN_CODES = {("lot", "zone"): {"1": "North", "2": "South"}, ("lot", "basis"): {"1": "Net", "2": "Gross"},
              ("lot", "status"): {"1": "Valid", "2": "Draft", "3": "Void"}, ("piece", "basis"): {"1": "Net", "2": "Gross"},
              ("piece", "status"): {"1": "Valid", "2": "Draft", "3": "Void"}}
TWIN_BOOK = codebook_from_rows("c", {"c": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["lot", "zone", "1", "North"]), (3, ["lot", "zone", "2", "South"]), (4, ["lot", "basis", "1", "Net"]),
    (5, ["lot", "status", "1", "Valid"]), (6, ["lot", "status", "3", "Void"]), (7, ["piece", "basis", "1", "Net"]),
    (8, ["piece", "status", "1", "Valid"]), (9, ["piece", "status", "3", "Void"]),
]})
TWIN_GUIDE = "A sum is defined as the net weight, excluding Void records."


def twin(part, guide=TWIN_GUIDE):
    return params_of(part, "", guide, TableSet({"lot": LOT_T, "piece": PIECE_T}, codes=TWIN_CODES), TWIN_BOOK)


def test_a_summed_column_in_two_tables_is_the_one_of_the_counted_unit():
    found = twin("What is the total net weight of the pieces excluding Void records?")
    assert (found.type, found.top, found.unit, found.sum_column) == ("sum", "lot", "piece", ("piece", "weight_net"))
    assert found.estimated == Cond("piece", "basis", "in", ("1",), label="basis = Net (code 1)")
    assert [(c.table, c.column) for c in found.excluded] == [("piece", "status")]


def test_a_summed_column_in_two_tables_with_the_top_table_counted_stays_on_the_top_table():
    found = twin("What is the total net weight of the lots excluding Void records?")
    assert (found.unit, found.sum_column) == ("lot", ("lot", "net_weight"))
    assert (found.estimated.table, [c.table for c in found.excluded]) == ("lot", ["lot"])


def test_a_summed_column_in_two_tables_with_no_unit_named_is_the_one_of_the_finer_records():
    found = twin("What is the total net weight excluding Void records?")
    assert (found.type, found.unit, found.sum_column) == ("sum", "piece", ("piece", "weight_net"))
    assert found.estimated.table == "piece"
    assert [c.table for c in found.excluded] == ["piece"]


def test_the_area_stays_a_condition_on_the_top_table_when_the_unit_is_the_finer_table():
    found = twin("What is the total net weight of the pieces in zone North?", TWIN_GUIDE + " The zone is where a lot lies.")
    assert found.sum_column == ("piece", "weight_net")
    assert [(c.table, c.column) for c in found.area] == [("lot", "zone")]


# ---- a lookup keeps every key

def test_every_key_of_a_lookup_is_kept_past_the_old_limit_of_five():
    tables = {name: Table.from_csv_text(name, "rec_id,left_ref,right_ref,x\nZX90417,2,1,5\nZX90417,3,1,6\n")
              for name in ("ta", "tb", "tc", "td")}
    found = params_of("Show the rows of ZX90417, left 2 and right 1", "", "", TableSet(tables), BOOK)
    assert found.type == "lookup"
    assert len(found.keys) == 12
    assert {t for t, c, v in found.keys if c == "right_ref"} == {"ta", "tb", "tc", "td"}


def test_a_column_written_with_the_word_reference_is_a_key_column_of_a_sub_record_number():
    tables = {name: Table.from_csv_text(name, "rec_id,left_reference,x\nZX90417,2,5\nZX90417,3,6\n")
              for name in ("ta", "tb")}
    found = params_of("Show the rows of ZX90417, left 2", "", "", TableSet(tables), BOOK)
    assert {(t, c, v) for t, c, v in found.keys if c == "left_reference"} == {("ta", "left_reference", "2"),
                                                                              ("tb", "left_reference", "2")}


# ---- a part that writes its own time condition is not the guide's scenario: no range of the scenario comes with it

VISIT_T = Table.from_csv_text(
    "zz_visit_v1", "site_id,visit_no,entry_year,entry_time,tag\n1,1,12,09:10,1\n1,2,35,10:20,2\n2,1,48,17:45,1\n")
VISIT_CODES = {("zz_visit_v1", "tag"): {"1": "Red", "2": "Blue"}}
VISIT_BOOK = codebook_from_rows("c", {"c": [
    (1, ["Table", "Field", "Code", "Label"]), (2, ["zz_visit_v1", "tag", "1", "Red"]), (3, ["zz_visit_v1", "tag", "2", "Blue"]),
]})
RUSH = "The evening rush scenario: 30 - 45 inclusive; Saturday - Sunday; 17:30 inclusive to 19:00 exclusive."


def visits(part, guide=RUSH):
    return params_of(part, "", guide, TableSet({"zz_visit_v1": VISIT_T}, codes=VISIT_CODES), VISIT_BOOK)


def test_a_span_of_times_the_part_writes_is_a_window_and_no_range_on_a_numeric_column():
    found = visits("During the evening rush, how many Red visits came from 10:00 to 11:00?")
    assert found.windows == (Window(time(10, 0), time(11, 0)),)
    assert [c for c in found.conds if c.op == "range"] == []


def test_a_weekday_the_part_writes_takes_no_range_of_the_scenario_either():
    found = visits("During the evening rush on Monday, how many Red visits were there?")
    assert found.weekdays == frozenset({0})
    assert [c for c in found.conds if c.op == "range"] == []


def test_the_scenario_alone_still_brings_its_range_to_a_part_that_writes_no_time():
    found = visits("During the evening rush, how many Red visits were there?")
    assert found.windows == (Window(time(17, 30), time(19, 0)),)
    assert [(c.low, c.high) for c in found.conds if c.op == "range"] == [(30.0, 45.0)]


# ---- a counted phrase with no table noun ("<words> records") counts the table that holds its condition

def test_records_with_no_table_noun_count_the_table_that_holds_the_condition_and_the_later_noun_is_a_note():
    found = prefixed("How many Adult records are there, and on how many sites do they sit?")
    assert (found.unit, found.top) == ("zz_person_v1", "zz_site_v1")
    assert found.notes == ("unit:zz_site_v1",)
    assert [c.column for c in found.conds] == ["cls"]


def test_records_with_no_table_noun_count_that_table_also_for_another_second_noun():
    found = prefixed("How many Child records are there, and on how many things do they sit?")
    assert (found.unit, found.notes) == ("zz_person_v1", ("unit:zz_thing_v1",))


def test_records_with_a_condition_on_the_table_of_the_later_noun_keep_that_noun_as_the_unit():
    found = prefixed("How many Red records are there, and on how many things do they sit?")
    assert (found.unit, found.notes) == ("zz_thing_v1", ())


def test_a_table_noun_in_the_first_counted_phrase_stays_the_unit():
    found = prefixed("How many Adult persons are there, and on how many sites do they sit?")
    assert (found.unit, found.notes) == ("zz_person_v1", ("unit:zz_site_v1",))


def test_records_with_conditions_on_two_tables_keep_the_noun_that_is_written():
    found = prefixed("How many Adult Red records are there, and on how many sites do they sit?")
    assert found.unit == "zz_site_v1"
