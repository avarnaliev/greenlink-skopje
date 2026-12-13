"""The menu of the linked-tables family (F03, skeleton v2, 30.11.2026): its kinds, the request kinds each allows, the
sentence every fact gets, and the facts the program gives without a model (what the sources do not contain, the weekday
check). Synthetic tables with invented generic names."""

import re

from genai_skopje.gtfs.facts import Fact
from genai_skopje.linked.conditions import Conditions
from genai_skopje.linked.ask import KINDS as REQUEST_KINDS
from genai_skopje.linked.codebook import Codebook, CodeEntry
from datetime import date, time

from genai_skopje.linked.changes import guess_change_columns
from genai_skopje.linked.dates import Window
from genai_skopje.linked.menu import (ABSENT, BATTERY_KINDS, MENU, OVERVIEW, MenuSettings, absent_facts,
                                      changes_part_facts, date_time_facts, facts_without_model, key_words_of,
                                      kind_ids, lookup_keys, lookup_part_facts, overview_facts, request_kinds,
                                      weekday_facts, whole_table_facts, with_sentence)
from genai_skopje.linked.table import Table, TableSet
from tablefixtures import small_set

BOOK = Codebook("book", tuple(CodeEntry("event", "kind", code, label, "", "", row)
                              for row, (code, label) in enumerate((("1", "Alpha"), ("2", "Beta"), ("9", "Unknown")), 2)))
TS = small_set()


def test_the_menu_has_the_planned_kinds_with_short_ids_and_plain_descriptions():
    assert kind_ids() == ("count_share", "two_ways", "sum", "lookup", "date_time", "weekday_check", "changes",
                          "threshold", "absent", "overview")
    assert len(set(kind_ids())) == len(MENU)
    for kind in MENU:
        assert re.fullmatch(r"[a-z][a-z0-9_]{0,31}", kind.id)
        assert 10 < len(kind.description) <= 80 and not re.search(r"\d", kind.description)


def test_each_kind_allows_the_request_kinds_of_its_own_and_the_two_ways_only_count_and_distinct():
    assert request_kinds("two_ways") == ("count", "distinct")
    assert request_kinds("date_time") == ("on_date", "window") and request_kinds("sum") == ("sum",)
    assert request_kinds("count_share") == ("count", "distinct", "share", "flags")
    assert request_kinds("weekday_check") == () and request_kinds("absent") == () and request_kinds("nothing") == ()
    allowed = {item for kind in kind_ids() for item in request_kinds(kind)}
    assert allowed == set(REQUEST_KINDS)  # every request kind of the call belongs to a menu kind


def test_a_fact_gets_a_sentence_from_its_name_value_unit_and_note_unless_it_has_one():
    assert with_sentence(Fact("count", "rows of table x", 12, "count")).sentence == "rows of table x: 12 count."
    assert with_sentence(Fact("count", "rows of table x", 12, "", (), "two skipped")).sentence == \
        "rows of table x: 12 (two skipped)."
    assert "cannot be determined" in with_sentence(Fact("count", "rows of table x", None, "count")).sentence
    kept = Fact("count", "n", 1, sentence="Own sentence.")
    assert with_sentence(kept) is kept


# What the sources do not contain.

def test_a_time_zone_is_absent_when_utc_is_named_and_no_column_holds_one():
    facts = absent_facts("Convert the time of the first event to UTC.", TS, BOOK)

    assert [fact.name for fact in facts] == ["the time zone of the sources"]
    assert facts[0].value is None and "no time zone" in facts[0].sentence


def test_a_time_zone_is_not_absent_when_a_column_holds_one_or_nothing_names_a_zone():
    zoned = TableSet({"log": Table.from_csv_text("log", "id,tz_offset\n1,+02:00\n")})

    assert absent_facts("Convert the time to UTC.", zoned, BOOK) == []
    assert absent_facts("How many events are there?", TS, BOOK) == []
    assert absent_facts("How many events are in zone 3?", TS, BOOK) == []  # a zone is not a time zone


def test_a_column_is_absent_only_when_written_as_a_column_or_in_backticks_and_it_is_not_a_table_or_a_file():
    facts = absent_facts("What is the sum of `net_income` and of the column bonus_rate, and of sub_no, and of the "
                         "event table, as in survey_codes?", TS, BOOK)

    assert [fact.name for fact in facts] == ["column net_income", "column bonus_rate"]
    assert "No table has a column 'net_income'" in facts[0].sentence
    assert absent_facts("Give the column event and the column ev_key.", TS, BOOK) == []
    assert absent_facts("Give the result in snake_case, e.g. total_count.", TS, BOOK) == []


def test_a_code_is_absent_only_when_a_coded_field_is_named_beside_it():
    facts = absent_facts("What does code 7 of kind mean? And code 2 for kind? And kind code 8? And the postal code "
                         "1000, and code 5?", TS, BOOK)

    assert [fact.name for fact in facts] == ["code 7", "code 8"] and "no entry for code 7 of kind" in facts[0].sentence
    assert absent_facts("What does code 02 mean for kind?", TS, BOOK) == []  # 02 is the code 2


def test_a_label_is_absent_only_when_quoted_and_said_to_be_the_label_of_a_field_of_the_codebook():
    facts = absent_facts("The records labelled 'Delta' for kind and kind called \"beta\".", TS, BOOK)

    assert [fact.name for fact in facts] == ["label Delta"]
    assert absent_facts("How many rows does the table named 'member' have?", TS, BOOK) == []
    assert absent_facts("The ones called 'Delta'.", TS, BOOK) == []


def test_the_absent_facts_are_limited_by_the_setting_and_never_repeat():
    text = "code 7 of kind and code 7 of kind and code 8 of kind and code 9x of kind and code 10 of kind"

    assert [f.name for f in absent_facts(text, TS, BOOK, MenuSettings(max_absent=2))] == ["code 7", "code 8"]
    assert absent_facts(text, TS, BOOK, MenuSettings(max_absent=0)) == []


# The weekday check.

def weekday_set(codes: dict[str, str] | None) -> TableSet:
    table = Table.from_csv_text("visit", "id,visit_date,wd\n1,2021-03-01,1\n2,2021-03-02,1\n3,2021-03-03,3\n")
    return TableSet({"visit": table}, codes={("visit", "wd"): codes} if codes else {})


def test_a_coded_weekday_that_differs_from_the_calendar_is_counted():
    facts = weekday_facts(weekday_set({"1": "Monday", "2": "Tuesday", "3": "Wednesday"}), None)

    assert [fact.value for fact in facts] == [1]  # 2021-03-02 is a Tuesday, coded Monday
    assert "does not match" in facts[0].name


def test_without_a_coded_weekday_column_or_a_date_column_there_is_nothing_to_check():
    assert weekday_facts(weekday_set(None), None) == []
    assert weekday_facts(weekday_set({"1": "Alpha", "2": "Beta"}), None) == []
    assert weekday_facts(TS, None) == []


def test_the_kinds_without_a_model_are_answered_here_and_the_others_give_none():
    assert facts_without_model(ABSENT, "Is code 7 of kind here?", TS, BOOK, None)[0].name == "code 7"
    assert facts_without_model("weekday_check", "", TS, BOOK, None) == []
    assert facts_without_model("count_share", "", TS, BOOK, None) is None


# The overview.

LOG = Table.from_csv_text("log", "id,stamp\n1,2021-03-01 07:30:00\n2,2021-03-05 09:00:00\n3,\n4,not a date\n")


def test_the_overview_gives_the_records_of_every_table_and_the_distinct_values_of_its_keys():
    facts = overview_facts(TS, None)
    by_name = {fact.name: fact.value for fact in facts}

    assert [by_name[f"number of rows of table {name}"] for name in ("event", "unit", "member")] == [10, 15, 25]
    assert by_name["number of distinct values of ev_key in table unit"] == 10
    assert by_name["number of distinct values of sub_no in table unit"] == 3
    assert by_name["number of distinct values of ev_key in table event"] == 10
    assert all(fact.sentence for fact in facts) and "ev_key" in facts[0].sentence


def test_the_overview_gives_the_date_range_of_a_date_column_and_counts_the_rows_it_could_not_read():
    facts = overview_facts(TableSet({"log": LOG}), None)
    found = {fact.name: fact for fact in facts}

    span = found["date range of column stamp of table log"]
    assert span.value == "2021-03-01 to 2021-03-05" and span.note == "1 rows with a date that cannot be read left out"
    assert found["number of distinct values of id in table log"].value == 4  # a unique column named like a key
    assert "runs from 2021-03-01 to 2021-03-05" in span.sentence


def test_the_overview_is_also_a_kind_without_a_model_and_a_table_without_dates_has_no_range():
    assert facts_without_model(OVERVIEW, "", TS, BOOK, None)[0].value == 10
    assert not [fact for fact in overview_facts(TS, None) if fact.topic == "date"]
    assert overview_facts(TableSet({}), None) == []


# Dates and times.

VISITS = Table.from_csv_text("visit", "id,stamp\n1,2021-03-01 07:30:00\n2,2021-03-01 08:15:00\n"
                                      "3,2021-03-02 07:45:00\n4,2021-03-06 07:50:00\n5,2021-03-01 10:00:00\n")
VISITS_SET = TableSet({"visit": VISITS})


def test_a_day_a_window_and_weekdays_are_counted_through_the_date_tools():
    day = date_time_facts(VISITS_SET, [date(2021, 3, 1)], [], frozenset(), None)
    morning = Window(time(7), time(9))
    on_weekdays = date_time_facts(VISITS_SET, [], [morning], frozenset(range(5)), None)
    any_day = date_time_facts(VISITS_SET, [], [morning], frozenset(), None)
    saturday = date_time_facts(VISITS_SET, [], [], frozenset({5}), None)

    assert [fact.value for fact in day] == [3]
    assert [fact.value for fact in on_weekdays] == [3] and [fact.value for fact in any_day] == [4]
    assert [fact.value for fact in saturday] == [1]  # weekdays alone: the whole day
    assert date_time_facts(VISITS_SET, [], [], frozenset(), None) == []
    assert date_time_facts(TS, [date(2021, 3, 1)], [morning], frozenset(), None) == []  # no date column


def test_a_separate_time_column_is_read_with_its_date_column():
    text = "id,visit_date,visit_time\n1,2021-03-01,07:30\n2,2021-03-01,09:30\n"
    split = TableSet({"v": Table.from_csv_text("v", text)})

    facts = date_time_facts(split, [], [Window(time(7), time(9))], frozenset(), None)

    assert [fact.value for fact in facts] == [1]


# The keys among the words of the part.

def test_the_words_that_can_be_keys_hold_a_digit_and_lose_their_trailing_punctuation():
    assert key_words_of("Show event 3, unit 2.5 and item A-7/9. Then abc, 3.") == ["3", "2.5", "A-7/9"]
    assert key_words_of("no number here") == []


def test_the_rows_the_words_point_at_are_found_in_the_longest_way_that_a_row_has():
    keys = lookup_keys(TS, "Show event 3 and unit 2.", settings=MenuSettings(max_keys=9))

    assert ("event", {"ev_key": "3"}) in keys and ("event", {"ev_key": "2"}) in keys
    assert ("unit", {"ev_key": "3", "sub_no": "2"}) in keys and ("member", {"ev_key": "3", "sub_no": "2"}) in keys
    assert len(lookup_keys(TS, "Show event 3 and unit 2.")) == 3  # the default limit


def test_one_word_is_never_two_parts_of_a_key_and_a_word_no_row_has_points_at_nothing():
    keys = lookup_keys(TS, "Show event 3", settings=MenuSettings(max_keys=9))

    assert ("unit", {"ev_key": "3"}) in keys and ("unit", {"ev_key": "3", "sub_no": "3"}) not in keys
    assert lookup_keys(TS, "Show event 99") == [] and lookup_keys(TS, "Show the events") == []


def test_a_key_is_compared_as_a_code_and_a_skipped_table_is_not_looked_in():
    assert ("event", {"ev_key": "03"}) in lookup_keys(TS, "Show event 03")
    assert [name for name, _ in lookup_keys(TS, "Show event 3", skip=("event", "unit"))] == ["member"]


def test_the_facts_of_a_key_are_those_of_the_lookup_of_its_row():
    facts = lookup_part_facts(TS, "Show event 3", skip=("unit", "member"))

    assert facts[0].topic == "lookup" and facts[0].value == 1 and "ev_key=3" in facts[0].sentence
    assert lookup_part_facts(TS, "no key here") == []


# The table of changes.

CHANGES = Table.from_csv_text("chg", "rec_id,year,field_name,old_value,new_value,changed_on\n"
                                     "101,2020,status,open,closed,2021-01-05\n"
                                     "101,2021,owner,ann,bob,2021-02-10\n"
                                     "102,2020,status,closed,open,2021-03-01\n"
                                     "102,2021,status,open,closed,2021-04-01\n")
CHANGE_SET = TableSet({"chg": CHANGES})
SPEC = guess_change_columns(CHANGES.columns)


def counted(facts, start="number of change rows"):
    return next(fact.value for fact in facts if fact.name.startswith(start))


def test_the_changes_of_a_key_found_among_the_words_are_its_rows_and_their_number():
    facts = changes_part_facts(CHANGE_SET, {"chg": SPEC}, "What changed for record 101?", None)

    assert SPEC.keys == ("rec_id",) and counted(facts) == 2
    assert [fact.value for fact in facts if fact.name.startswith("change in")] == [
        "status: open -> closed on 2021-01-05", "owner: ann -> bob on 2021-02-10"]


def test_a_year_column_is_a_key_part_apart_from_the_date_of_the_change_and_a_variable_the_text_names_narrows_it():
    both = changes_part_facts(CHANGE_SET, {"chg": SPEC}, "Record 101 in 2021?", None)
    variable = changes_part_facts(CHANGE_SET, {"chg": SPEC}, "How many status changes for 102?", None)

    assert counted(both) == 1 and "owner" in both[0].value
    assert counted(variable) == 2
    assert "of variable status" in next(fact.name for fact in variable if fact.name.startswith("number of change"))
    assert counted(changes_part_facts(CHANGE_SET, {"chg": SPEC}, "In 2021-01-05?", None)) == 4  # a date is no key


def test_without_a_key_the_changes_are_counted_in_all_and_per_variable():
    facts = changes_part_facts(CHANGE_SET, {"chg": SPEC}, "How many changes are there?", None)

    assert [fact.value for fact in facts] == [4, 2, 1, 3]  # rows, distinct keys, owner, status
    assert changes_part_facts(CHANGE_SET, {"nothing": SPEC}, "x", None) == []


def test_the_changes_are_cut_by_the_dates_and_the_variable_of_the_conditions():
    from genai_skopje.linked.conditions import Conditions, LabelPick
    text = "What changed for record 101?"

    def rows(cond):
        return counted(changes_part_facts(CHANGE_SET, {"chg": SPEC}, text, None, cond=cond))

    assert rows(Conditions(dates=(date(2021, 1, 5),))) == 1  # one day: from it, until the next day
    assert rows(Conditions(dates=(date(2021, 1, 5), date(2021, 2, 10)))) == 2  # the end day is inside
    assert rows(Conditions(dates=(date(2021, 2, 11),))) == 0
    assert rows(Conditions(labels=(LabelPick("", "owner", (), "Bob"),))) == 1
    assert rows(Conditions(labels=(LabelPick("", "color", (), "Red"),))) == 2  # a label that names no variable
    assert rows(Conditions()) == 2


def test_an_overview_count_says_that_it_is_for_the_whole_table():
    facts = overview_facts(TS, None)

    assert all("in all" in fact.sentence and "whole table" in fact.sentence for fact in facts if fact.name.startswith("number of rows"))


def test_the_battery_kinds_are_the_four_that_need_conditions():
    assert BATTERY_KINDS == ("count_share", "two_ways", "sum", "threshold")


def test_the_whole_table_facts_give_the_rows_and_the_distinct_keys_of_every_table_said_in_all():
    facts = whole_table_facts(TS)
    by_name = {fact.name: fact for fact in facts}
    assert by_name["number of rows of table event"].value == 10
    assert by_name["number of rows of table unit"].value == 15
    assert by_name["number of rows of table member"].value == 25
    assert by_name["number of distinct values of ev_key in table event"].value == 10
    assert all(fact.note == "whole table: the part names no condition" and "in all" in fact.sentence for fact in facts)
    assert all(fact.topic == "count" and fact.refs for fact in facts)
    assert [fact.name for fact in facts][:3] == ["number of rows of table event", "number of rows of table unit",
                                                 "number of rows of table member"]


def test_a_table_of_changes_with_one_value_column_gives_all_its_data_rows():
    columns = {"rec_id": ["1", "1", "2", "3"], "variable": ["a", "b", "a", "c"], "value": ["x", "y", "z", "w"],
               "when": ["2031-01-01"] * 4}
    ts = TableSet({"chg": Table("chg", columns)}, {}, {})
    spec = guess_change_columns(columns)
    facts = changes_part_facts(ts, {"chg": spec}, "How many changes are there?", None)
    assert next(f.value for f in facts if f.name.startswith("number of change rows in table")) == 4
    assert next(f.value for f in facts if f.name.startswith("number of distinct keys")) == 3


# The type of a part, decided by the program (J2, 1.12.2026): invented words, tables and columns.

def _typed(text, cond=None, changes=None):
    from genai_skopje.linked.menu import part_types
    return part_types(text, cond or Conditions(), TS, changes or {})


def test_keys_dates_and_words_give_the_clear_types_and_labels_flags_and_ranges_the_weak_one():
    from genai_skopje.linked.conditions import LabelPick, NumberRange
    pick = LabelPick("event", "kind", ("2",), "Beta")
    assert _typed("plain", Conditions(labels=(pick,))) == ([], ["count_share"], False)
    assert _typed("plain", Conditions(flags=("flag_a",)))[1] == ["count_share"]
    assert _typed("plain", Conditions(ranges=(NumberRange("age", None, 5.0),)))[1] == ["count_share"]
    assert _typed("plain", Conditions(dates=(date(2021, 3, 1),)))[0] == ["date_time"]
    assert _typed("plain", Conditions(keys=(("event", "ev_key", "3"),)))[0] == ["lookup"]
    assert _typed("plain", Conditions(keys=(("chg", "rec_id", "3"),)), {"chg": SPEC})[0] == ["changes"]
    both = Conditions(keys=(("chg", "rec_id", "3"), ("event", "ev_key", "3")))
    assert _typed("plain", both, {"chg": SPEC})[0] == ["changes", "lookup"]


def test_the_words_of_change_two_ways_sum_and_the_weekday_check_are_whole_words_and_settings():
    from genai_skopje.linked.menu import TypeSettings, part_types
    assert _typed("Which values were revised?", changes={"chg": SPEC})[0] == ["changes"]
    assert _typed("Which values were revised?")[0] == []  # no table of changes
    assert _typed("Which revisionist plan?", changes={"chg": SPEC})[0] == []  # a whole word, not a part of one
    assert _typed("Compare the two groups")[0] == ["two_ways"] and _typed("The difference of both")[0] == ["two_ways"]
    assert _typed("Linked to both units")[0] == []  # "both" alone is no comparison
    assert _typed("Does it disagree with the calendar?")[0] == ["weekday_check"]
    assert _typed("The total prob")[0] == ["sum"] and _typed("The total apples")[0] == []
    assert part_types("a zebra part", Conditions(), TS, {}, TypeSettings(two_ways_words=("zebra",)))[0] == ["two_ways"]


def test_a_part_with_no_type_and_a_word_of_interpretation_is_for_the_guide_alone():
    assert _typed("What is missing here?") == ([], [], True)
    assert _typed("Why should this be avoided?") == ([], [], True)
    assert _typed("Explain the limitations of the figures.") == ([], [], True)
    assert _typed("Something else") == ([], [], False)
    assert _typed("What is missing here?", Conditions(flags=("flag_a",)))[2] is False
    assert _typed("Why is the share of events missing?")[2] is False  # a counting word
    assert _typed("Why was event 3 flagged?", Conditions(keys=(("event", "ev_key", "3"),)))[2] is False  # a key


def test_two_ways_come_from_the_data_a_condition_on_another_table_with_two_ways_to_the_counted_table():
    from genai_skopje.linked.conditions import LabelPick
    from genai_skopje.linked.menu import part_types
    grp = Conditions(labels=(LabelPick("member", "grp", ("2",), "Right"),))
    # counted table named: unit; the label is on member; unit and member link by ev_key and by ev_key + sub_no
    assert part_types("Units with a Right member", grp, TS, {})[0] == ["two_ways"]
    # the top table (event) has one way to member: no two ways
    assert part_types("Events with a Right member", grp, TS, {})[0] == []
    # a condition on the counted table itself, even with the word "both": no two ways
    own = Conditions(labels=(LabelPick("unit", "flag_a", ("1",), "Set"),))
    assert part_types("Both units with a flag", own, TS, {})[0] == []
    flag = Conditions(flags=("age",), flag_tables=("member",))
    assert part_types("Units with age", flag, TS, {})[0] == ["two_ways"]


def test_a_numeric_column_is_found_by_a_word_of_its_name_when_it_is_not_coded_and_mostly_numbers():
    from genai_skopje.linked.menu import numeric_column_named
    assert numeric_column_named(TS, "the probs") and numeric_column_named(TS, "the prob")
    assert not numeric_column_named(TS, "the kind") and not numeric_column_named(TS, "")


def test_the_keys_found_give_the_row_of_a_table_and_the_changes_of_a_table_of_changes():
    from genai_skopje.linked.menu import keyed_facts
    both = TableSet({**TS.tables, "chg": CHANGES})
    facts = keyed_facts(both, {"chg": SPEC}, (("event", "ev_key", "3"), ("chg", "rec_id", "101"),
                                              ("nope", "x", "1")), None)
    assert facts[0].topic == "lookup" and facts[0].value == 1
    assert {fact.topic for fact in facts} == {"lookup", "change"}
    assert counted([fact for fact in facts if fact.topic == "change"], "number of change rows in table") == 2
    assert keyed_facts(both, {}, (), None) == []


# K2 (1.12.2026): the part alone decides the type; a noun the sources lack; keys; dates; the year of changes.

def test_a_noun_to_rank_or_measure_by_that_no_table_column_or_label_has_is_missing():
    from genai_skopje.linked.menu import missing_nouns
    assert missing_nouns("How many per zebra?", TS, BOOK) == ["zebra"]
    assert missing_nouns("Rank the zebras by weight.", TS, BOOK) == ["zebra", "weight"]
    assert missing_nouns("Count per event, by age, per member, by prob and per Alpha.", TS, BOOK) == []
    assert missing_nouns("per kinds and by the way, per Monday, by 2020, by it, per ID", TS, BOOK) == []
    assert missing_nouns("How many per zebra?", TS, None) == ["zebra"]
    assert missing_nouns("per zebra", TS, BOOK, MenuSettings(not_nouns=("zebra",))) == []
    assert missing_nouns("per zebra", TS, BOOK, MenuSettings(rank_words=("by",))) == []
    assert missing_nouns("", TS, BOOK) == []


def test_the_absent_facts_say_there_is_no_column_for_the_noun_the_part_ranks_by_without_a_number():
    facts = absent_facts("Context: per ghost.", TS, BOOK, part="Rank the zebras.")
    assert [(fact.name, fact.value) for fact in facts] == [("the sources have no column for zebra", None)]
    assert "no column for zebra" in facts[0].sentence and "cannot be determined" in facts[0].sentence
    assert [fact.name for fact in absent_facts("Rank the zebras.", TS, BOOK)] == ["the sources have no column for zebra"]
    assert facts_without_model(ABSENT, "x", TS, BOOK, None, part="per ghost") [0].name.endswith("ghost")


def test_the_type_of_a_part_is_read_from_the_words_it_is_given_and_a_missing_noun_makes_it_absent():
    from genai_skopje.linked.menu import part_types
    assert part_types("How many per zebra?", Conditions(), TS, {}, codebook=BOOK) == (["absent"], [], False)
    assert part_types("How many per zebra?", Conditions(), TS, {}) == ([], [], False)  # no codebook: no rule
    assert part_types("How many per event?", Conditions(), TS, {}, codebook=BOOK)[0] == []
    assert _typed("How many Beta events?")[0] == []  # a word of a Context is never given to it


def test_the_keys_found_in_several_tables_look_up_first_the_tables_that_have_all_of_them():
    from genai_skopje.linked.menu import keyed_facts
    facts = keyed_facts(TS, {}, (("event", "ev_key", "3"), ("unit", "sub_no", "3")), None)
    rows = [fact.name for fact in facts if fact.name.startswith("number of rows of table") and " with " in fact.name]
    assert rows[:2] == ["number of rows of table 'member' with ev_key=3, sub_no=3",
                        "number of rows of table 'unit' with ev_key=3, sub_no=3"]
    assert facts[0].value == 2 and next(f for f in facts if "'unit' with" in f.name).value == 1
    assert "number of rows of table 'event' with ev_key=3" in rows
    # two different values of one column: no whole key, each table keeps its own
    clash = keyed_facts(TS, {}, (("event", "ev_key", "3"), ("unit", "ev_key", "4"), ("unit", "sub_no", "1")), None)
    assert [f.name for f in clash if f.name.startswith("number of rows of table") and " with " in f.name][:2] == [
        "number of rows of table 'event' with ev_key=3", "number of rows of table 'unit' with ev_key=4, sub_no=1"]


def test_the_change_facts_of_a_key_and_of_a_part_say_the_event_year():
    from genai_skopje.linked.menu import keyed_facts
    both = TableSet({**TS.tables, "chg": CHANGES})
    keyed = keyed_facts(both, {"chg": SPEC}, (("chg", "rec_id", "101"),), None)
    assert [f.value for f in keyed if f.name.startswith("event year")] == ["2020, 2021"]
    part = changes_part_facts(CHANGE_SET, {"chg": SPEC}, "What changed for 102?", None)
    assert [f.value for f in part if f.name.startswith("event year")] == ["2020, 2021"]


def test_the_whole_table_facts_give_the_row_count_of_the_top_table_first():
    ordered = TableSet({name: TS.tables[name] for name in ("member", "unit", "event")})
    assert [f.name for f in whole_table_facts(ordered)][:3] == [
        "number of rows of table event", "number of rows of table member", "number of rows of table unit"]


def test_a_date_is_named_as_the_text_wrote_it_with_the_way_it_was_read():
    from genai_skopje.linked.dates import DateConvention
    from genai_skopje.linked.menu import date_meaning, dated_facts, written_dates
    text = "Between 05/06/2024 and 2031-04-05, not 31/02/2031, and 05/06/2024 again."
    assert written_dates(text, DateConvention.DMY) == {date(2024, 6, 5): "05/06/2024", date(2031, 4, 5): "2031-04-05"}
    assert written_dates(text, DateConvention.MDY)[date(2024, 5, 6)] == "05/06/2024"
    assert written_dates("05/06/2024", None) == {} and written_dates("", None) == {}
    assert date_meaning(date(2024, 6, 5), "05/06/2024", DateConvention.DMY) == "05/06/2024 read day-first = 5 June 2024"
    assert date_meaning(date(2024, 5, 6), "05/06/2024", DateConvention.MDY) == "05/06/2024 read month-first = 6 May 2024"
    assert date_meaning(date(2031, 4, 13), "13/04/2031", None) == "13/04/2031 read unambiguously = 13 April 2031"
    assert date_meaning(date(2024, 6, 5), "", None) == "5 June 2024"
    [fact] = dated_facts([Fact("count", "n", 4, "count")], date(2024, 6, 5), "05/06/2024", DateConvention.DMY)
    assert fact.name == "n [date 05/06/2024 read day-first = 5 June 2024]" and fact.value == 4
    assert fact.sentence == "For the date 05/06/2024 read day-first = 5 June 2024: n: 4 count."
