"""The typed functions of the linked-tables family (F03, part 10): one function per type of computation, with explicit
parameters. Synthetic tables with invented generic names (tablefixtures); every expected number is counted by hand from
the CSV text of the fixtures, with a point exactly on each boundary."""

from dataclasses import replace
from datetime import date, time

import pytest

from genai_skopje.linked.codebook import Codebook, CodeEntry
from genai_skopje.linked.dates import DateConvention, Window
from genai_skopje.linked.menu import absent_facts, weekday_facts
from genai_skopje.linked.params import Cond, PartParams
from genai_skopje.linked.relations import relations
from genai_skopje.linked.table import Table, TableSet
from genai_skopje.linked.typed import (code_meaning_facts_t, count_facts_t, date_facts_t, facts_of, share_facts_t,
                                       sum_facts_t, two_ways_facts_t, whole_table_facts_t, window_facts_t)
from genai_skopje.gtfs.facts import RowRef
from tablefixtures import GRP_CODES, small_set

TS = small_set()
RELATIONS = relations(TS)
BOOK = Codebook("book", ())


def grp(*codes: str, table: str = "member") -> Cond:
    return Cond(table, "grp", "in", codes)


def age(low: float | None, high: float | None, low_inclusive: bool = True, high_inclusive: bool = False) -> Cond:
    return Cond("member", "age", "range", low=low, high=high, low_inclusive=low_inclusive,
                high_inclusive=high_inclusive)


def values(facts):
    return [f.value for f in facts]


def _detail_facts(*args):
    """The facts of `facts_of` without the composite first fact (its tests are at the end of this file)."""
    return [f for f in facts_of(*args) if not f.name.startswith(MAIN)]


# count

def test_count_gives_the_rows_then_the_distinct_top_keys_with_the_area_linked_by_the_short_way():
    p = PartParams("count", unit="member", top="event", area=(Cond("event", "kind", "in", ("2",)),),
                   conds=(grp("2"),))

    facts = count_facts_t(TS, p, RELATIONS)

    # events 2, 3, 7 and 8 (the code "02" counts as 2); their members of grp 2: rows 21, 4, 7 and 15
    assert values(facts) == [4, 3]
    assert "linked by ev_key" in facts[0].sentence
    assert "kind in (Beta (code 2))" in facts[0].sentence
    assert "distinct (ev_key)" in facts[1].sentence


def test_count_runs_one_battery_per_group_after_the_whole_count():
    p = PartParams("count", unit="member", top="event", area=(Cond("event", "kind", "in", ("2",)),),
                   groups=((grp("9"),), (grp("1"),)))

    facts = count_facts_t(TS, p, RELATIONS)

    # members of events 2, 3, 7, 8: 11; grp 9: rows 6, 13, 25; grp 1: rows 3, 5, 14, 16; all 4 events have members
    assert values(facts) == [11, 3, 4, 4]


def test_count_with_a_range_is_exact_on_the_low_bound_and_one_above_the_high_bound():
    base = dict(unit="member", top="event")
    # ages 5, 5, 7, 9, 11 are in [5, 12); the 12 of row 5 is the excluded end
    assert values(count_facts_t(TS, PartParams("count", conds=(age(5, 12),), **base), RELATIONS))[0] == 5
    assert values(count_facts_t(TS, PartParams("count", conds=(age(5, 12, high_inclusive=True),), **base),
                                RELATIONS))[0] == 6
    assert values(count_facts_t(TS, PartParams("count", conds=(age(5, 12, low_inclusive=False),), **base),
                                RELATIONS))[0] == 3


def test_a_range_gives_the_no_data_count_and_the_zero_count_and_the_no_data_code_is_no_value():
    p = PartParams("count", unit="member", top="event", conds=(age(40, None),))

    facts = count_facts_t(TS, p, RELATIONS)

    # ages 45, 60, 70, 41 (the two 999 rows are "no data", not large numbers); then the 999 rows; then the zeros
    assert values(facts) == [4, 4, 2, 2]
    assert "999" in facts[2].name
    assert "'age' in codes (0)" in facts[3].name


def test_a_range_column_without_known_no_data_codes_says_zero_with_the_reason():
    ts = TableSet({"t": Table.from_csv_text("t", "k,v\n1,5\n2,0\n")})
    p = PartParams("count", unit="t", top="t", conds=(Cond("t", "v", "range", low=0, high=None),))

    facts = count_facts_t(ts, p, [])

    assert values(facts) == [2, 0, 1]
    assert "no missing codes are known" in facts[1].note


def test_count_of_a_missing_table_says_it_cannot_be_determined_and_does_not_raise():
    facts = count_facts_t(TS, PartParams("count", unit="nowhere"), RELATIONS)

    assert values(facts) == [None]
    assert "no table 'nowhere'" in facts[0].note


def test_a_condition_with_an_unknown_operator_or_no_values_is_a_bad_argument():
    with pytest.raises(ValueError):
        count_facts_t(TS, PartParams("count", unit="member", conds=(Cond("member", "grp", "near", ("1",)),)), RELATIONS)
    with pytest.raises(ValueError):
        count_facts_t(TS, PartParams("count", unit="member", conds=(Cond("member", "grp", "in"),)), RELATIONS)


# share

def test_share_is_the_rows_that_pass_among_the_rows_of_the_group_with_both_denominators():
    p = PartParams("count", share=True, unit="member", top="event", conds=(grp("1"),))

    facts = share_facts_t(TS, p, RELATIONS)

    # grp 1 rows: 1, 3, 5, 8, 10, 11, 14, 16, 17, 19, 22, 24 = 12 of 25; of the 22 with a known grp: 12 of 22
    assert values(facts) == [12 / 25]
    assert "12 of 25" in facts[0].sentence
    assert "12 of 22" in facts[0].sentence


def test_share_per_group_uses_the_rows_of_the_group_as_the_denominator():
    p = PartParams("count", share=True, unit="member", top="event", conds=(grp("1"),), groups=((age(5, None),),))

    facts = share_facts_t(TS, p, RELATIONS)

    # the 15 members aged 5 or more (999 is no age): 11 are grp 1; 14 of them have a known grp
    assert values(facts) == [11 / 15]
    assert "11 of 15" in facts[0].sentence
    assert "11 of 14" in facts[0].sentence


def test_share_of_a_zero_denominator_is_said_and_has_no_value():
    p = PartParams("count", share=True, unit="member", top="event", conds=(grp("1"),), groups=((age(100, None),),))

    facts = share_facts_t(TS, p, RELATIONS)

    assert values(facts) == [None]
    assert "the denominator is 0" in facts[0].sentence


# two ways

def test_two_ways_gives_both_counts_the_difference_and_the_share_of_each_label_per_way():
    p = PartParams("count", two_ways=True, unit="member", top="event",
                   conds=(Cond("unit", "flag_a", "in", ("1",)), grp("1")))

    facts = two_ways_facts_t(TS, p, RELATIONS)

    # members of the units with flag 1: by ev_key 2 + 4 + 3 + 2 = 11, by ev_key + sub_no 2 + 1 + 2 + 1 + 1 = 7;
    # of them grp 1: 4 by either way
    assert facts[0].value == "11 by ev_key; 7 by ev_key + sub_no; difference 4"
    assert values(facts[1:]) == [4 / 11, 4 / 7]
    assert "linked by ev_key + sub_no" in facts[2].sentence


def test_two_ways_with_a_single_way_between_the_tables_has_no_difference():
    p = PartParams("count", two_ways=True, unit="member", top="event", conds=(Cond("event", "flag_a", "in", ("1",)),))

    facts = two_ways_facts_t(TS, p, RELATIONS)

    # events 2, 3, 5, 8 have flag 1: their members are rows 3, 21, 4-7, 9, 10, 15, 16
    assert [f.value for f in facts] == ["10 by ev_key"]


# sum

def test_sum_leaves_out_the_excluded_rows_and_adds_the_difference_and_the_plus_figure_first_when_asked():
    p = PartParams("sum", unit="member", top="event", sum_column=("member", "age"), excluded=(grp("9"),),
                   estimated=grp("2"), notes=("plus",))

    facts = sum_facts_t(TS, p, RELATIONS)

    # the ages of the rows with a grp other than 9: 414 - 33 = 381 (the 999 rows are grp 9 and "no data");
    # grp 2 rows: 10; 381 - 10 = 371; grp 9 rows: 3; 381 + 3 = 384
    assert values(facts) == [384, 381, 10, 371, 3]
    assert "plus the excluded rows" in facts[0].name


def test_sum_without_the_plus_note_puts_the_plus_figure_last():
    p = PartParams("sum", unit="member", top="event", sum_column=("member", "age"), conds=(grp("1"),),
                   excluded=(grp("9"),))

    facts = sum_facts_t(TS, p, RELATIONS)

    # grp 1 ages 30 + 45 + 12 + 60 + 25 + 18 + 5 + 70 + 41 + 29 + 11 = 346 (row 17 is empty); no grp 1 row is grp 9
    assert values(facts) == [346, 0, 346]


def test_sum_without_a_column_or_with_an_excluded_range_cannot_be_determined():
    assert values(sum_facts_t(TS, PartParams("sum", unit="member"), RELATIONS)) == [None]
    p = PartParams("sum", unit="member", sum_column=("member", "age"), excluded=(age(5, 10),))
    assert values(sum_facts_t(TS, p, RELATIONS)) == [None]


# window and date

LOG = TableSet({
    "event": Table.from_csv_text("event", "ev_key,kind\n1,1\n2,2\n3,1\n"),
    "log": Table.from_csv_text(
        "log", "ev_key,stamp\n1,2031-03-03 09:00\n1,2031-03-03 10:00\n2,2031-03-03 16:59\n2,2031-03-03 17:00\n"
               "3,2031-03-08 12:00\n3,2031-03-04 08:00\n")})
LOG_RELATIONS = relations(LOG)
NINE_TO_FIVE = (Window(time(9), time(17)),)


def test_window_counts_the_start_included_and_the_end_excluded_with_the_distinct_top_keys():
    p = PartParams("time", unit="log", top="event", windows=NINE_TO_FIVE)

    facts = window_facts_t(LOG, p, LOG_RELATIONS, None)

    # 09:00, 10:00, 16:59 and the Saturday 12:00 are inside; 17:00 and 08:00 are not; keys 1, 2, 3
    assert values(facts) == [4, 3]
    assert "start included, end excluded" in facts[0].sentence
    assert facts[0].refs == (RowRef("log"),)


def test_window_with_weekdays_takes_the_weekday_from_the_calendar_date():
    p = PartParams("time", unit="log", top="event", windows=NINE_TO_FIVE, weekdays=frozenset({0}))

    facts = window_facts_t(LOG, p, LOG_RELATIONS, None)

    # Monday 2031-03-03: 09:00, 10:00, 16:59; the Saturday row is out; keys 1 and 2
    assert values(facts) == [3, 2]


def test_weekdays_without_windows_count_the_whole_day():
    p = PartParams("time", unit="log", top="event", weekdays=frozenset({0}))

    facts = window_facts_t(LOG, p, LOG_RELATIONS, None)

    assert values(facts) == [4, 2]


def test_window_with_an_area_cuts_the_rows_by_the_linked_table():
    p = PartParams("time", unit="log", top="event", windows=NINE_TO_FIVE,
                   area=(Cond("event", "kind", "in", ("1",)),))

    facts = window_facts_t(LOG, p, LOG_RELATIONS, None)

    # events 1 and 3 have the log rows 1, 2, 5, 6; inside the window: 09:00, 10:00, 12:00 (08:00 is not)
    assert values(facts) == [3, 2]


def test_window_without_windows_or_weekdays_gives_nothing():
    assert window_facts_t(LOG, PartParams("time", unit="log", top="event"), LOG_RELATIONS, None) == []


def test_a_date_counts_any_time_of_that_day_and_names_the_date_as_written_and_its_meaning():
    p = PartParams("time", unit="log", top="event", dates=(("03/03/2031", date(2031, 3, 3)),))

    facts = date_facts_t(LOG, p, LOG_RELATIONS, DateConvention.DMY)

    assert values(facts) == [4, 2]
    assert "03/03/2031 read day-first = 3 March 2031" in facts[0].sentence


def test_a_date_with_no_date_column_in_any_table_cannot_be_determined():
    ts = TableSet({"t": Table.from_csv_text("t", "k,v\n1,2\n")})
    p = PartParams("time", unit="t", top="t", dates=(("03/03/2031", date(2031, 3, 3)),))

    facts = date_facts_t(ts, p, [], None)

    assert values(facts) == [None]
    assert "no table has a date column" in facts[0].note


def test_a_date_that_can_be_read_two_ways_without_a_convention_is_not_guessed():
    ts = TableSet({"t": Table.from_csv_text("t", "k,stamp\n1,05/06/2024\n2,07/08/2024\n")})
    p = PartParams("time", unit="t", top="t", dates=(("05/06/2024", date(2024, 6, 5)),))

    facts = date_facts_t(ts, p, [], None)

    assert values(facts) == [None]


# code meaning and whole table

def _entry(code: str, label: str, sheet: str, row: int, note: str = "") -> CodeEntry:
    return CodeEntry("event", "kind", code, label, note, sheet, row)


def test_code_meaning_lists_every_entry_with_its_sheet_the_conflict_and_the_rows_with_the_code():
    book = Codebook("book", (_entry("2", "Beta", "Codes 2021", 5), _entry("2", "Essay", "Codes 2018", 2, "version 2018"),
                             _entry("3", "Gamma", "Codes 2021", 6)))
    p = PartParams("code_meaning", code=("event", "kind", "02"))

    facts = code_meaning_facts_t(TS, book, p)

    # the code is written "02" in the question and "2" in the data; events 2, 3, 7 and "02" of event 8 hold it
    assert values(facts) == ["Beta", "Essay", "Beta | Essay", 4]
    assert "sheet Codes 2018, row 2" in facts[1].name
    assert "version 2018" in facts[1].sentence
    assert facts[0].refs == (RowRef("book:Codes 2021", 5, ""),)
    assert "different meanings" in facts[2].sentence


def test_code_meaning_of_a_code_the_codebook_does_not_have_is_not_invented():
    p = PartParams("code_meaning", code=("event", "kind", "4"))

    facts = code_meaning_facts_t(TS, Codebook("book", (_entry("2", "Beta", "s", 2),)), p)

    assert values(facts) == [None, 0]
    assert "no entry" in facts[0].sentence


def test_code_meaning_without_a_code_cannot_be_determined():
    assert values(code_meaning_facts_t(TS, BOOK, PartParams("code_meaning"))) == [None]


def test_whole_table_gives_the_rows_of_each_table_with_the_top_table_first():
    facts = whole_table_facts_t(TS, PartParams("whole_table", top="unit"))

    assert facts[0].name == "number of rows of table unit"
    assert facts[0].value == 15
    assert sorted(f.value for f in facts if f.name.startswith("number of rows of table")) == [10, 15, 25]


# dispatch

def test_facts_of_dispatches_by_type_and_adds_the_codebook_rows_of_the_conditions_to_the_refs():
    row = RowRef("book:Codes 2021", 7, "")
    cond = Cond("member", "grp", "in", ("2",), refs=(row,))
    p = PartParams("count", unit="member", top="event", conds=(cond,))

    facts = _detail_facts(TS, BOOK, p, RELATIONS, None)

    assert values(facts)[0] == 10
    assert all(row in f.refs for f in facts)
    assert facts[0].refs[0].file == "member"


def test_facts_of_the_guide_type_and_an_unknown_type_give_nothing():
    assert facts_of(TS, BOOK, PartParams("guide"), RELATIONS, None) == []
    assert facts_of(TS, BOOK, PartParams("nonsense"), RELATIONS, None) == []


def test_facts_of_reuses_the_menu_for_the_weekday_check_and_the_missing_noun():
    assert facts_of(TS, BOOK, PartParams("time", weekday_check=True), RELATIONS, None) == weekday_facts(TS, None)
    p = PartParams("missing", notes=("Rank the entries by tide height.",))
    given = facts_of(TS, BOOK, p, RELATIONS, None)
    assert [replace(f, keys=()) for f in given] == absent_facts("Rank the entries by tide height.", TS, BOOK)


def test_facts_of_looks_up_the_row_of_a_key():
    p = PartParams("lookup", keys=(("event", "ev_key", "3"),))

    facts = facts_of(TS, BOOK, p, RELATIONS, None)

    assert facts[0].topic == "lookup"
    assert facts[0].value == 1


def test_facts_of_gives_the_changes_of_a_key_from_the_table_of_changes():
    ts = TableSet({"chg": Table.from_csv_text(
        "chg", "ev_key,variable,old,new,date\n1,kind,1,2,2031-03-03\n1,kind,2,3,2031-03-04\n2,kind,1,2,2031-03-05\n")})
    p = PartParams("changes", keys=(("chg", "ev_key", "1"),))

    facts = _detail_facts(ts, BOOK, p, [], None)

    assert facts[0].topic == "change"
    assert 2 in values(facts)


def test_facts_of_runs_the_function_of_each_type_and_the_window_and_date_types_give_both_kinds():
    two = PartParams("count", two_ways=True, unit="member", top="event", conds=(Cond("unit", "flag_a", "in", ("1",)),))
    assert values(_detail_facts(TS, BOOK, two, RELATIONS, None))[0].startswith("11 by ev_key")
    share = PartParams("count", share=True, unit="member", top="event", conds=(grp("1"),))
    assert values(_detail_facts(TS, BOOK, share, RELATIONS, None)) == [12 / 25]
    total = PartParams("sum", unit="member", top="event", sum_column=("member", "age"), conds=(grp("1"),))
    assert values(_detail_facts(TS, BOOK, total, RELATIONS, None)) == [346]
    meaning = PartParams("code_meaning", code=("event", "kind", "9"))
    assert values(_detail_facts(TS, BOOK, meaning, RELATIONS, None)) == [None, 2]
    assert values(_detail_facts(TS, BOOK, PartParams("whole_table", top="event"), RELATIONS, None))[0] == 10
    both = dict(unit="log", top="event", windows=NINE_TO_FIVE, dates=(("03/03/2031", date(2031, 3, 3)),))
    assert values(_detail_facts(LOG, BOOK, PartParams("time", **both), LOG_RELATIONS, None)) == [4, 3, 4, 2]
    only_dates = {k: v for k, v in both.items() if k != "windows"}
    assert values(_detail_facts(LOG, BOOK, PartParams("time", **only_dates), LOG_RELATIONS, None)) == [4, 2]


def test_the_note_long_links_by_the_longest_way_and_a_missing_way_is_said():
    p = PartParams("count", unit="member", top="event", conds=(Cond("unit", "flag_a", "in", ("1",)),), notes=("long",))
    assert values(count_facts_t(TS, p, RELATIONS))[0] == 7
    short = PartParams("count", unit="member", top="event", conds=(Cond("unit", "flag_a", "in", ("1",)),))
    assert values(count_facts_t(TS, short, RELATIONS))[0] == 11
    unlinked = TableSet({"a": Table.from_csv_text("a", "x\n1\n"), "b": Table.from_csv_text("b", "y,z\n1,2\n")})
    cannot = count_facts_t(unlinked, PartParams("count", unit="a", conds=(Cond("b", "z", "in", ("2",)),)), [])
    assert values(cannot) == [None]
    assert "needs a link way" in cannot[0].note


def test_a_window_whose_conditions_cannot_be_applied_is_said_not_raised():
    p = PartParams("time", unit="log", top="event", windows=NINE_TO_FIVE, area=(Cond("event", "nope", "in", ("1",)),))

    facts = window_facts_t(LOG, p, LOG_RELATIONS, None)

    assert values(facts) == [None]
    assert "no column 'nope'" in facts[0].note


def test_a_range_with_only_a_high_bound_and_the_changes_of_every_table_without_a_key():
    assert values(count_facts_t(TS, PartParams("count", unit="member", conds=(age(None, 3),)), RELATIONS))[0] == 4
    ts = TableSet({"chg": Table.from_csv_text(
        "chg", "ev_key,variable,old,new,date\n1,kind,1,2,2031-03-03\n2,kind,1,2,2031-03-05\n")})
    assert 2 in values(facts_of(ts, BOOK, PartParams("changes"), [], None))


def test_a_sum_that_cannot_be_determined_makes_no_difference_and_no_plus_figure():
    ts = TableSet({"t": Table.from_csv_text("t", "k,v,c\n1,,a\n2,,b\n")})
    p = PartParams("sum", unit="t", top="t", sum_column=("t", "v"), estimated=Cond("t", "c", "in", ("a",)),
                   excluded=(Cond("t", "c", "in", ("zz",)),))

    facts = sum_facts_t(ts, p, [])

    assert values(facts) == [None, 1, 0]


def test_a_date_type_with_no_dates_gives_no_date_facts():
    assert date_facts_t(LOG, PartParams("time", unit="log", top="event"), LOG_RELATIONS, None) == []


# part 11 (M2): the remaining misses

def test_a_part_that_counts_two_units_gives_the_count_of_each_with_the_same_conditions():
    p = PartParams("count", unit="member", top="event", conds=(Cond("event", "kind", "in", ("2",)),),
                   notes=("unit:unit",))

    facts = count_facts_t(TS, p, RELATIONS)

    # events 2, 3, 7, 8: members 2 + 4 + 3 + 2 = 11 over 4 events; units 1 + 3 + 1 + 2 = 7 over 4 events
    assert values(facts) == [11, 4, 7, 4]
    assert "table 'unit'" in facts[2].name


def test_a_second_unit_that_is_not_a_table_is_said_not_raised_and_the_first_unit_stays_first():
    p = PartParams("count", unit="member", top="event", conds=(Cond("event", "kind", "in", ("2",)),),
                   notes=("unit:nope", "unit:member"))

    facts = count_facts_t(TS, p, RELATIONS)

    assert values(facts) == [11, 4, None]


def test_a_count_with_a_code_asked_by_name_gives_the_meaning_of_the_code_after_the_count():
    book = Codebook("book", (_entry("2", "Beta", "Codes 2021", 5), _entry("2", "Essay", "Codes 2018", 2)))
    p = PartParams("count", unit="event", top="event", conds=(Cond("event", "kind", "in", ("2",)),),
                   code=("event", "kind", "2"))

    facts = _detail_facts(TS, book, p, RELATIONS, None)

    # events 2, 3, 7 and "02" of event 8 hold the code; the two labels and their conflict follow the count
    assert values(facts)[:1] == [4]
    assert [f.value for f in facts if f.topic == "codebook"] == ["Beta", "Essay", "Beta | Essay"]
    assert [f.topic for f in facts].index("codebook") > 0


def test_a_count_by_the_long_way_with_a_label_of_the_counted_table_gives_the_share_of_the_label_in_the_group():
    p = PartParams("count", unit="member", top="event", notes=("long",),
                   conds=(Cond("unit", "flag_a", "in", ("1",)), grp("1")))

    facts = count_facts_t(TS, p, RELATIONS)

    # the members of the units with flag 1 by ev_key + sub_no: 7 (see the two-ways test); of them grp 1: 4
    shares = [f for f in facts if f.topic == "share"]
    assert values(facts)[0] == 4
    assert values(shares) == [4 / 7]
    assert "linked by ev_key + sub_no" in shares[0].sentence


def test_a_count_by_the_long_way_without_a_label_of_the_counted_table_has_no_share():
    p = PartParams("count", unit="member", top="event", notes=("long",), conds=(Cond("unit", "flag_a", "in", ("1",)),))

    assert [f for f in count_facts_t(TS, p, RELATIONS) if f.topic == "share"] == []


def test_the_recorded_count_of_a_sum_is_counted_on_the_counted_table_inside_the_area():
    p = PartParams("sum", unit="member", top="event", sum_column=("event", "prob"),
                   area=(Cond("event", "kind", "in", ("2",)),), estimated=grp("2"))

    facts = sum_facts_t(TS, p, RELATIONS)

    # prob of events 2, 3, 7, 8: 0.25 + 0.125 + 1.0 + 0.5 = 1.875; members of grp 2 in those events (not the events
    # that have such a member): row 21, rows 4 and 7, row 15 = 4; 1.875 - 4 = -2.125
    assert values(facts) == [1.875, 4, -2.125]
    assert "table 'member'" in facts[1].name


def test_a_sum_whose_only_other_table_is_in_the_excluded_rows_still_finds_the_way():
    p = PartParams("sum", unit="event", top="event", sum_column=("event", "prob"),
                   area=(Cond("event", "kind", "in", ("2",)),), excluded=(grp("2"),))

    facts = sum_facts_t(TS, p, RELATIONS)

    # events 2, 3, 7, 8 (prob 0.25 + 0.125 + 1.0 + 0.5 = 1.875); the excluded rows are the events that have a grp 2
    # member (2, 3, 8): 3; the sum runs without them: only event 7, 1.0; the sum plus the excluded rows: 4.0
    assert values(facts) == [1.0, 3, 4.0]
    assert "without" in facts[0].name


def test_an_excluded_condition_is_read_as_its_label_whatever_its_operator():
    p = PartParams("sum", unit="member", top="event", sum_column=("member", "age"),
                   excluded=(Cond("member", "grp", "not_in", ("9",)),), estimated=grp("2"), notes=("plus",))

    assert values(sum_facts_t(TS, p, RELATIONS)) == [384, 381, 10, 371, 3]


def test_the_label_a_sum_estimates_is_never_also_excluded_from_it():
    p = PartParams("sum", unit="member", top="event", sum_column=("member", "age"), excluded=(grp("2"),),
                   estimated=grp("2"))

    # no row is left out: the ages add up to 414; the grp 2 rows are 10; 414 - 10 = 404; no excluded count
    assert values(sum_facts_t(TS, p, RELATIONS)) == [414, 10, 404]


def test_an_excluded_label_that_is_also_the_estimated_label_of_another_column_is_not_excluded():
    ts = TableSet({"t": Table.from_csv_text("t", "k,v,c1,c2\n1,10,3,1\n2,20,1,2\n3,30,3,1\n4,40,1,1\n")},
                  codes={("t", "c1"): {"1": "Low", "3": "High"}, ("t", "c2"): {"1": "Low", "2": "High"}})
    p = PartParams("sum", unit="t", top="t", sum_column=("t", "v"), excluded=(Cond("t", "c2", "in", ("2",)),),
                   estimated=Cond("t", "c1", "in", ("3",)))

    # "High" is the estimated label (c1 = 3: rows 1 and 3), so row 2 (c2 = 2, also "High") stays in the sum
    assert values(sum_facts_t(ts, p, [])) == [100, 2, 98]


def test_guard_two_excluded_labels_of_one_column_leave_out_the_rows_of_either_once():
    ts = TableSet({"t": Table.from_csv_text("t", "k,v,c\n1,10,a\n2,20,b\n3,30,a\n4,40,c\n")})
    p = PartParams("sum", unit="t", top="t", sum_column=("t", "v"),
                   excluded=(Cond("t", "c", "in", ("a",)), Cond("t", "c", "in", ("b",))))

    # rows with a or b hold 10 + 20 + 30 = 60 of the 100; 40 is left; each excluded label's rows: 2 and 1; the sum plus
    # each: 42 and 41
    assert values(sum_facts_t(ts, p, [])) == [40, 2, 1, 42, 41]


# a range on a share: the no-data and zero counts follow it

def test_a_share_with_a_range_also_gives_the_no_data_count_and_the_zero_count():
    p = PartParams("count", share=True, unit="member", top="event", conds=(age(40, None),))

    facts = share_facts_t(TS, p, RELATIONS)

    # ages 45, 60, 70, 41 of 25 rows; then the two 999 rows; then the two zeros
    assert values(facts) == [4 / 25, 2, 2]
    assert "999" in facts[1].name


# window with a counted table other than the one that holds the date

PEOPLE = TableSet(
    {"event": Table.from_csv_text(
        "event", "ev_key,kind,stamp\n1,1,2031-03-03 09:00\n2,2,2031-03-03 17:00\n3,1,2031-03-04 08:30\n"
                 "4,1,2031-03-08 12:00\n"),
     "person": Table.from_csv_text("person", "ev_key,grp\n1,1\n1,2\n2,1\n3,1\n3,1\n4,1\n4,2\n4,9\n")},
    codes={("person", "grp"): GRP_CODES}, missing={("person", "grp"): frozenset({"9"})})
PEOPLE_RELATIONS = relations(PEOPLE)


def test_a_window_counts_the_rows_of_the_counted_table_linked_to_the_records_in_the_window_and_the_top_keys():
    p = PartParams("time", unit="person", top="event", windows=NINE_TO_FIVE)

    facts = window_facts_t(PEOPLE, p, PEOPLE_RELATIONS, None)

    # events 1 (09:00 is in) and 4 (12:00) are in; 17:00 and 08:30 are not: persons 2 + 3 = 5 over 2 events
    assert values(facts) == [5, 2]
    assert "table 'person'" in facts[0].sentence


def test_a_weekday_window_reaches_the_counted_table_through_the_calendar_date_of_the_top_table():
    p = PartParams("time", unit="person", top="event", windows=NINE_TO_FIVE, weekdays=frozenset({0}))

    assert values(window_facts_t(PEOPLE, p, PEOPLE_RELATIONS, None)) == [2, 1]


def test_a_window_of_the_counted_table_is_cut_by_the_area_of_the_top_table():
    p = PartParams("time", unit="person", top="event", weekdays=frozenset({5}),
                   area=(Cond("event", "kind", "in", ("1",)),))

    assert values(window_facts_t(PEOPLE, p, PEOPLE_RELATIONS, None)) == [3, 1]


def test_a_label_of_the_counted_table_in_a_window_gives_its_share_of_the_window_group_with_both_denominators():
    p = PartParams("time", unit="person", top="event", windows=NINE_TO_FIVE,
                   conds=(Cond("person", "grp", "in", ("1",)),))

    facts = window_facts_t(PEOPLE, p, PEOPLE_RELATIONS, None)

    # in the window 5 persons; grp 1: 2 (events 1 and 4); known grp (not 9): 4
    assert values(facts) == [2, 2, 2 / 5]
    assert "2 of 5" in facts[2].sentence
    assert "2 of 4" in facts[2].sentence


# a label within the group linked by the long way, with an area linked by the short way

def test_the_long_group_links_each_table_by_its_own_longest_way_and_gives_the_share_of_a_label_in_it():
    p = PartParams("count", unit="member", top="event", notes=("long",), area=(Cond("event", "kind", "in", ("2",)),),
                   conds=(Cond("unit", "flag_a", "in", ("1",)), grp("1")))

    facts = count_facts_t(TS, p, RELATIONS)

    # the members of the units with flag 1 by ev_key + sub_no are rows 3, 5, 11, 15, 16, 21, 23; the events of kind 2
    # (2, 3, 7, 8) link by ev_key alone and keep rows 3, 5, 15, 16, 21: 5 rows; of them grp 1 (rows 3, 5, 16): 3;
    # every one of the 5 has a known grp
    group = [f for f in facts if f.name.startswith("number of rows of table 'member' linked to")]
    assert values(group) == [5]
    shares = [f for f in facts if f.topic == "share"]
    assert values(shares) == [3 / 5]
    assert "3 of 5" in shares[0].sentence
    assert "linked by ev_key + sub_no" in shares[0].sentence


def test_a_long_group_without_a_way_to_a_condition_table_is_said_not_raised():
    ts = TableSet({"a": Table.from_csv_text("a", "k,x\n1,1\n"), "b": Table.from_csv_text("b", "j,y\n1,1\n")})
    p = PartParams("count", unit="a", top="a", notes=("long",), conds=(Cond("b", "y", "in", ("1",)),))

    facts = count_facts_t(ts, p, [])

    assert values(facts)[-1] is None
    assert "no link way between 'a' and 'b'" in facts[-1].note


def test_two_ways_with_a_range_also_gives_the_no_data_count_and_the_zero_count_after_the_ways():
    p = PartParams("count", two_ways=True, unit="member", top="event", conds=(age(40, None),))

    facts = two_ways_facts_t(TS, p, RELATIONS)

    # the two 999 rows are "no data" and the two zeros are valid, whatever the way
    assert values(facts)[-2:] == [2, 2]
    assert "999" in facts[-2].name


# key values of a fact (the value guard)

WEEKDAYS = TableSet({"visit": Table.from_csv_text(
    "visit", "id,visit_date,wd\n1,2021-03-01,1\n2,2021-03-02,1\n3,2021-03-03,3\n")},
    codes={("visit", "wd"): {"1": "Monday", "2": "Tuesday", "3": "Wednesday"}})


def _main(p, book=BOOK, ts=TS, rels=RELATIONS):
    return facts_of(ts, book, p, rels, None)[0]


def _inside(fact):
    assert fact.keys
    assert all(key in fact.sentence for key in fact.keys)
    assert len(fact.keys) <= 4


def test_the_main_count_fact_has_the_row_count_and_the_distinct_count_has_its_own():
    facts = _detail_facts(TS, BOOK, PartParams("count", unit="member", top="event", conds=(grp("2"),)), RELATIONS, None)

    assert facts[0].keys == ("10",)
    assert facts[1].keys == ("7",)
    _inside(facts[0])
    _inside(facts[1])


def test_the_main_share_fact_has_the_share_as_written_then_the_numerator_and_the_denominator():
    fact = _main(PartParams("count", share=True, unit="member", top="event", conds=(grp("1"),)))

    assert fact.keys == ("48.0%", "0.48", "12", "25")
    _inside(fact)


def test_the_main_two_ways_fact_has_both_numbers_and_the_difference():
    p = PartParams("count", two_ways=True, unit="member", top="event", conds=(Cond("unit", "flag_a", "in", ("1",)), grp("1")))

    fact = _detail_facts(TS, BOOK, p, RELATIONS, None)[0]

    assert fact.keys == ("11", "7", "4")
    _inside(fact)


def test_the_main_sum_fact_has_the_sum_and_the_recorded_count_and_the_difference_have_theirs():
    p = PartParams("sum", unit="member", top="event", sum_column=("member", "age"), excluded=(grp("9"),),
                   estimated=grp("2"))

    facts = _detail_facts(TS, BOOK, p, RELATIONS, None)

    assert [f.keys for f in facts[:3]] == [("381",), ("10",), ("371",)]
    assert all(f.keys and all(k in f.sentence for k in f.keys) for f in facts)


def test_a_sum_with_decimals_keeps_them_as_the_sentence_writes_them():
    ts = TableSet({"t": Table.from_csv_text("t", "k,v\n1,1.25\n2,2.5\n")})

    fact = _main(PartParams("sum", unit="t", sum_column=("t", "v")), ts=ts, rels=[])

    assert fact.keys == ("3.75",)
    _inside(fact)


def test_window_and_date_facts_have_the_counts():
    both = dict(unit="log", top="event", windows=NINE_TO_FIVE, dates=(("03/03/2031", date(2031, 3, 3)),))

    for given in (both, {k: v for k, v in both.items() if k != "windows"}):
        facts = _detail_facts(LOG, BOOK, PartParams("time", **given), LOG_RELATIONS, None)
        assert [f.keys for f in facts] == [(str(f.value),) for f in facts]
        assert all(k in f.sentence for f in facts for k in f.keys)


def test_the_code_meaning_fact_has_the_labels_and_the_count_of_the_code_has_its_number():
    book = Codebook("book", (_entry("2", "Beta", "Codes 2021", 5), _entry("2", "Essay", "Codes 2018", 2)))

    facts = facts_of(TS, book, PartParams("code_meaning", code=("event", "kind", "2")), RELATIONS, None)

    assert [f.keys for f in facts if f.topic == "codebook"] == [("Beta",), ("Essay",), ("Beta", "Essay")]
    assert all(k in f.sentence for f in facts for k in f.keys)


def test_the_whole_table_fact_has_the_row_count():
    fact = _main(PartParams("whole_table", top="event"))

    assert fact.keys == ("10",)
    _inside(fact)


def test_a_lookup_row_has_its_values_without_the_asked_key_and_a_changes_fact_the_old_new_and_the_date():
    row = _detail_facts(TS, BOOK, PartParams("lookup", keys=(("event", "ev_key", "3"),)), RELATIONS, None)[1]
    assert row.keys == ("2", "Beta", "1", "0.125")
    _inside(row)
    ts = TableSet({"chg": Table.from_csv_text(
        "chg", "ev_key,variable,old,new,date\n1,kind,1,2,2031-03-03\n1,kind,2,3,2031-03-04\n")})

    change = _detail_facts(ts, BOOK, PartParams("changes", keys=(("chg", "ev_key", "1"),)), [], None)[0]

    assert change.keys == ("1", "2", "2031-03-03")
    _inside(change)


def test_the_weekday_mismatch_fact_has_its_count_and_a_missing_column_has_its_words():
    mismatch = facts_of(WEEKDAYS, BOOK, PartParams("time", weekday_check=True), [], None)[0]
    assert mismatch.keys == (str(mismatch.value),)
    _inside(mismatch)
    absent = _main(PartParams("missing", notes=("Rank the entries by tide height.",)))
    assert absent.keys == ("no column",)
    _inside(absent)


def test_a_fact_with_no_value_and_no_reason_words_has_no_keys():
    fact = _main(PartParams("code_meaning"))

    assert fact.keys == ()


# the first facts of a part (the run keeps only the first few of them)

def test_two_ways_with_the_note_long_starts_with_one_fact_of_the_two_counts_and_their_difference():
    p = PartParams("count", two_ways=True, unit="member", top="event", notes=("long",),
                   conds=(Cond("unit", "flag_a", "in", ("1",)), grp("1")))

    facts = two_ways_facts_t(TS, p, RELATIONS)

    # members of the units with flag 1: 11 by ev_key, 7 by ev_key + sub_no; of those 7, grp 1 are 4
    assert facts[0].value == "11 by the short way; 7 by the longest way; difference 4"
    assert values(facts[1:3]) == [7, 4]
    assert _detail_facts(TS, BOOK, p, RELATIONS, None)[0].keys == ("11", "7", "4")


def test_two_ways_with_the_note_long_and_a_single_way_has_a_difference_of_zero():
    p = PartParams("count", two_ways=True, unit="member", top="event", notes=("long",),
                   conds=(Cond("event", "flag_a", "in", ("1",)),))

    assert two_ways_facts_t(TS, p, RELATIONS)[0].value == "10 by the short way; 10 by the longest way; difference 0"


HEADS = Table.from_csv_text("head", "hid,head_sev\n1,5\n2,4\n3,5\n4,7\n")


def _sev_set(rec_rows: str) -> TableSet:
    return TableSet({"head": HEADS, "rec": Table.from_csv_text("rec", "hid,rec_sev,adj_sev_hi\n" + rec_rows)},
                    codes={("head", "head_sev"): {"4": "Slight", "5": "Serious", "7": "Rare"},
                           ("rec", "rec_sev"): {"1": "Slight", "2": "Serious", "3": "Fatal"}})


def test_the_estimated_label_is_counted_in_the_column_of_the_counted_table_that_holds_the_same_label():
    ts = _sev_set("1,2,0.5\n1,1,0.25\n2,2,1.0\n2,3,0.0\n3,2,0.75\n3,1,0.0\n")
    p = PartParams("sum", unit="rec", top="head", sum_column=("rec", "adj_sev_hi"),
                   estimated=Cond("head", "head_sev", "in", ("5",)))

    facts = sum_facts_t(ts, p, relations(ts))

    # the sum is 2.5; the rows of rec_sev "Serious" (rows 1, 3, 5) are 3, not the 4 rows of the heads that are serious
    assert values(facts) == [2.5, 3, -0.5]
    assert "rec_sev" in facts[1].sentence


def test_an_estimated_label_that_no_column_of_the_counted_table_holds_stays_on_its_own_table():
    ts = _sev_set("1,2,0.5\n1,1,0.25\n2,2,1.0\n4,3,0.5\n4,1,0.5\n")
    p = PartParams("sum", unit="rec", top="head", sum_column=("rec", "adj_sev_hi"),
                   estimated=Cond("head", "head_sev", "in", ("7",)))

    # only head 4 is "Rare": its two rec rows; the sum is 2.75
    assert values(sum_facts_t(ts, p, relations(ts))) == [2.75, 2, 0.75]


# lookup by keys: the compact fact

MEMBER_KEY = (("member", "ev_key", "8"), ("member", "sub_no", "2"))


def test_a_lookup_starts_with_the_asked_columns_of_the_row_and_of_its_linked_row_with_their_labels():
    part = "Give the age and the grp of the member with ev_key 8 and sub_no 2, and the kind of its event."

    facts = facts_of(TS, BOOK, PartParams("lookup", keys=MEMBER_KEY), RELATIONS, None, part)

    # row 16 of member (age 70, grp 1); event 8 writes its kind as "02" (Beta); the full row and the count follow
    assert facts[0].value == "age=70; grp=1 (Left); kind=02 (Beta)"
    assert "table 'event' (linked to row 16 of table 'member' by ev_key: ev_key=8): kind=02 (Beta)" in facts[0].sentence
    assert facts[0].keys == ("70", "1", "Left", "02") and facts[0].keys[0] in facts[0].sentence
    assert [f.value for f in facts[1:2]] == [1]
    assert facts[2].value.startswith("ev_key=8; sub_no=2; age=70")


def test_a_lookup_names_only_columns_whose_every_word_is_in_the_part_and_none_when_the_part_names_none():
    one = facts_of(TS, BOOK, PartParams("lookup", keys=MEMBER_KEY), RELATIONS, None, "Give the age of the member.")
    none = facts_of(TS, BOOK, PartParams("lookup", keys=MEMBER_KEY), RELATIONS, None, "Who is the member?")

    assert one[0].value == "age=70"
    assert none[0].topic == "lookup" and none[0].value == 1  # the count of rows comes first


def test_a_lookup_of_a_row_that_does_not_exist_has_no_compact_fact():
    keys = (("member", "ev_key", "99"), ("member", "sub_no", "2"))

    facts = facts_of(TS, BOOK, PartParams("lookup", keys=keys), RELATIONS, None, "Give the age of the member.")

    assert values(facts) == [0]


# the main fact first: one composite fact that holds every number the type promises

MAIN = "main numbers of the part"


def _main_of(facts):
    assert facts[0].name.startswith(MAIN)
    return facts[0], facts[1:]


def _holds(main, details):
    """Every detail fact with a value is written in the composite sentence, as its own sentence."""
    for fact in details:
        if fact.value is not None:
            assert fact.sentence.rstrip(".") in main.sentence
    assert all(key in main.sentence for key in main.keys)
    assert len(main.keys) <= 4


def test_the_first_count_fact_holds_the_rows_and_the_distinct_top_keys_and_the_detail_facts_follow():
    p = PartParams("count", unit="member", top="event", area=(Cond("event", "kind", "in", ("2",)),),
                   conds=(grp("2"),))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    assert values(details) == [4, 3]
    assert main.keys == ("4", "3")
    assert "distinct (ev_key)" in main.sentence
    _holds(main, details)


def test_the_first_count_fact_holds_the_rows_of_every_group_and_a_repeated_number_is_one_key():
    p = PartParams("count", unit="member", top="event", area=(Cond("event", "kind", "in", ("2",)),),
                   groups=((grp("9"),), (grp("1"),)))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    assert values(details) == [11, 3, 4, 4]
    assert main.keys == ("11", "3", "4")
    _holds(main, details)


def test_the_first_count_fact_holds_the_no_data_count_and_the_zero_count_of_a_range():
    p = PartParams("count", unit="member", top="event", conds=(age(40, None),))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    assert values(details) == [4, 4, 2, 2]
    assert main.keys == ("4", "2")
    assert "2 rows of table 'member' with age in (Not known (code 999))" in main.sentence
    _holds(main, details)


def test_the_first_count_fact_takes_at_most_eight_numbers_and_exactly_eight_are_all_in():
    def many(groups: int):
        p = PartParams("count", unit="member", top="event", groups=tuple((Cond("member", "ev_key", "in", (str(k),)),)
                                                                        for k in range(1, groups + 1)))
        return _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    main, details = many(6)  # the rows, six groups and the distinct keys: exactly eight
    assert len(details) == 8
    assert details[7].sentence.rstrip(".") in main.sentence
    main, details = many(7)  # one above: the ninth number (the distinct keys) is left out of the first fact
    assert len(details) == 9
    assert details[7].sentence.rstrip(".") in main.sentence
    assert details[8].sentence.rstrip(".") not in main.sentence


def test_a_count_with_one_number_has_no_composite_fact():
    p = PartParams("count", unit="member", conds=(grp("2"),))

    facts = facts_of(TS, BOOK, p, [], None)  # no way between the tables: no distinct top keys

    assert values(facts) == [10]
    assert not facts[0].name.startswith(MAIN)


def test_the_first_share_fact_holds_the_share_of_every_group_with_both_denominators():
    p = PartParams("count", share=True, unit="member", top="event", conds=(grp("2"),), groups=((age(5, None),), (age(0, 5),)))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    # ages 5 or more (999 is no age): 3 of the 15 are grp 2, 3 of the 14 with a known grp; ages 0-4: 7 of 7
    assert values(details) == [3 / 15, 7 / 7]
    assert "3 of 15 (0.2, i.e. 20.0%)" in main.sentence
    assert "3 of 14" in main.sentence
    assert "7 of 7 (1.0, i.e. 100.0%)" in main.sentence
    assert main.keys == ("20.0%", "0.2", "3", "15")
    _holds(main, details)


def test_a_share_of_one_group_has_no_composite_because_its_fact_holds_both_denominators():
    facts = facts_of(TS, BOOK, PartParams("count", share=True, unit="member", top="event", conds=(grp("1"),)), RELATIONS, None)

    assert values(facts) == [12 / 25]
    assert not facts[0].name.startswith(MAIN)


def test_the_first_two_ways_fact_holds_both_ways_and_the_difference_of_every_group():
    p = PartParams("count", two_ways=True, unit="member", top="event", conds=(Cond("unit", "flag_a", "in", ("1",)),),
                   groups=((grp("1"),), (grp("2"),)))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    # members of the units with flag 1 that are grp 1: 4 by either way; grp 2: 6 by ev_key, 3 by ev_key + sub_no
    assert details[0].value == "4 by ev_key; 4 by ev_key + sub_no; difference 0"
    assert details[1].value == "6 by ev_key; 3 by ev_key + sub_no; difference 3"
    assert main.keys == ("4", "0", "6", "3")
    _holds(main, details)


def test_the_first_two_ways_fact_with_the_note_long_adds_the_count_and_the_share_of_the_label():
    p = PartParams("count", two_ways=True, unit="member", top="event", notes=("long",),
                   conds=(Cond("unit", "flag_a", "in", ("1",)), grp("1")))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    assert details[0].value == "11 by the short way; 7 by the longest way; difference 4"
    assert "11 by the short way, 7 by the longest way; difference 4" in main.sentence
    assert "4 of 7 (0.5714285714285714, i.e. 57.14285714285714%)" in main.sentence
    assert main.keys[:3] == ("11", "7", "4")
    assert all(key in main.sentence for key in main.keys)


def test_the_first_sum_fact_holds_the_sum_the_recorded_count_the_difference_and_the_excluded_figures():
    p = PartParams("sum", unit="member", top="event", sum_column=("member", "age"), excluded=(grp("9"),),
                   estimated=grp("2"), notes=("plus",))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    assert values(details) == [384, 381, 10, 371, 3]
    assert main.keys == ("384", "381", "10", "371")
    _holds(main, details)


def test_the_first_window_fact_holds_the_count_and_the_distinct_top_keys():
    p = PartParams("time", unit="log", top="event", windows=NINE_TO_FIVE)

    main, details = _main_of(facts_of(LOG, BOOK, p, LOG_RELATIONS, None))

    assert values(details) == [4, 3]
    assert main.keys == ("4", "3")
    _holds(main, details)


def test_the_first_date_fact_holds_every_date_in_one_sentence():
    p = PartParams("time", unit="log", top="event",
                   dates=(("03/03/2031", date(2031, 3, 3)), ("08/03/2031", date(2031, 3, 8))))

    main, details = _main_of(facts_of(LOG, BOOK, p, LOG_RELATIONS, DateConvention.DMY))

    # 2031-03-03: 4 records of 2 events; 2031-03-08: 1 record of 1 event
    assert values(details) == [4, 2, 1, 1]
    assert "03/03/2031 read day-first = 3 March 2031: 4 records" in main.sentence
    assert "08/03/2031 read day-first = 8 March 2031: 1 records" in main.sentence
    assert main.keys == ("4", "2", "1")


def test_the_first_code_meaning_fact_holds_the_labels_and_the_row_count():
    book = Codebook("book", (_entry("2", "Beta", "Codes 2021", 5), _entry("2", "Essay", "Codes 2018", 2)))

    main, details = _main_of(facts_of(TS, book, PartParams("code_meaning", code=("event", "kind", "2")), RELATIONS,
                                      None))

    assert values(details) == ["Beta", "Essay", "Beta | Essay", 4]
    assert main.keys == ("Beta", "Essay", "4")
    assert "Beta versus Essay" in main.sentence
    assert "4 rows of table 'event' with kind in (Beta (code 2))" in main.sentence


CHANGES_CSV = ("ev_key,variable,old,new,date\n1,kind,1,2,2031-03-03\n1,kind,2,3,2031-03-04\n"
               "2,kind,1,2,2031-03-05\n")


def test_the_first_changes_fact_holds_the_change_rows_and_the_distinct_keys():
    ts = TableSet({"chg": Table.from_csv_text("chg", CHANGES_CSV)})

    main, details = _main_of(facts_of(ts, BOOK, PartParams("changes"), [], None))

    assert values(details) == [3, 2, 3]
    assert main.keys == ("3", "2")
    assert main.sentence.startswith(f"{MAIN} (changes): ")
    _holds(main, details)


def test_the_first_changes_fact_of_a_key_holds_its_changes_and_their_number():
    ts = TableSet({"chg": Table.from_csv_text("chg", CHANGES_CSV)})
    p = PartParams("changes", keys=(("chg", "ev_key", "1"),))

    main, details = _main_of(facts_of(ts, BOOK, p, [], None))

    assert values(details) == ["kind: 1 -> 2 on 2031-03-03", "kind: 2 -> 3 on 2031-03-04", 2, 1]
    assert main.keys == ("1", "2", "2031-03-03", "3")
    _holds(main, details)


def test_the_first_share_fact_says_a_group_with_a_zero_denominator_cannot_be_determined():
    p = PartParams("count", share=True, unit="member", top="event", conds=(grp("1"),),
                   groups=((age(100, None),), (age(5, None),)))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    # nobody is 100 or older: 0 of 0 and 0 of 0 known; of the 15 aged 5 or more, 11 are grp 1 and 11 of 14 are known
    assert values(details) == [None, 11 / 15]
    assert main.sentence.count("0 of 0 (cannot be determined: the denominator is 0)") == 2
    assert "11 of 15 (0.7333333333333333, i.e. 73.33333333333333%)" in main.sentence
    assert "11 of 14 (0.7857142857142857, i.e. 78.57142857142857%)" in main.sentence


def test_a_share_with_windows_gives_the_window_facts_of_each_group_and_the_first_fact_holds_them_all():
    def kind(code: str) -> tuple[Cond, ...]:
        return (Cond("event", "kind", "in", (code,)),)

    p = PartParams("count", share=True, unit="log", top="event", windows=NINE_TO_FIVE, groups=(kind("1"), kind("2")))

    main, details = _main_of(facts_of(LOG, BOOK, p, LOG_RELATIONS, None))

    # events 1 and 3 (kind 1): 09:00, 10:00 and 12:00 are inside, 08:00 is not: 3 records of 2 events;
    # event 2 (kind 2): 16:59 is inside, 17:00 is not: 1 record of 1 event
    assert values(details) == [3, 2, 1, 1]
    assert main.keys == ("3", "2", "1")
    _holds(main, details)


def test_the_first_share_fact_also_holds_the_no_data_count_and_the_zero_count_of_a_range():
    p = PartParams("count", share=True, unit="member", top="event", conds=(age(40, None),))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    # ages 45, 60, 70, 41 of 25 rows; then the two 999 rows; then the two zeros
    assert values(details) == [4 / 25, 2, 2]
    assert "4 of 25 (0.16, i.e. 16.0%)" in main.sentence
    assert "2 rows of table 'member' with age in (Not known (code 999))" in main.sentence
    assert "2 rows of table 'member' with age in (0)" in main.sentence
    _holds(main, details)


def test_the_first_two_ways_fact_also_holds_the_share_of_a_label_and_the_range_counts():
    p = PartParams("count", two_ways=True, unit="member", top="event", conds=(age(40, None),))

    main, details = _main_of(facts_of(TS, BOOK, p, RELATIONS, None))

    # one way only: 25 rows; ages 45, 60, 70, 41 are 4 of them; the two 999 rows are "no data"; the two zeros are valid
    assert values(details) == ["25 by ev_key", 4 / 25, 2, 2]
    assert main.keys == ("25", "16.0%", "0.16", "4")
    assert "4 of 25 (0.16, i.e. 16.0%)" in main.sentence
    assert "2 rows of table 'member' with age in (0)" in main.sentence
    _holds(main, details)


def test_the_first_lookup_fact_also_holds_the_whole_row_with_the_labels_of_its_codes():
    part = "Give the age of the member with ev_key 8 and sub_no 2."

    facts = facts_of(TS, BOOK, PartParams("lookup", keys=MEMBER_KEY), RELATIONS, None, part)

    # the asked column first, then the whole row (every column, the grp with its label); the full row fact follows
    assert facts[0].value == "age=70"
    assert "Row 16 of table 'member' (with ev_key=8, sub_no=2): age=70" in facts[0].sentence
    assert "the whole row: Row 16 of table 'member' (with ev_key=8, sub_no=2): ev_key=8; sub_no=2; age=70; grp=1 (Left)" \
        in facts[0].sentence
    assert facts[0].keys == ("70",)
    assert facts[2].value == "ev_key=8; sub_no=2; age=70; grp=1 (Left)"


def test_the_count_type_is_told_its_computation_by_its_parameters_and_never_by_a_name():
    base = dict(unit="member", top="event", conds=(grp("1"),))
    plain = facts_of(TS, BOOK, PartParams("count", **base), RELATIONS, None)
    share = facts_of(TS, BOOK, PartParams("count", share=True, **base), RELATIONS, None)
    two = facts_of(TS, BOOK, PartParams("count", two_ways=True, **base), RELATIONS, None)
    assert [f.topic for f in plain if f.topic == "share"] == []
    assert [f.topic for f in share if f.topic == "share"] != []
    assert len({plain[0].sentence, share[0].sentence, two[0].sentence}) == 3
    assert "by ev_key" in two[0].value and "by ev_key" not in plain[0].value


def test_the_time_type_without_windows_weekdays_dates_or_check_gives_no_fact():
    assert facts_of(LOG, BOOK, PartParams("time", unit="log", top="event"), LOG_RELATIONS, None) == []


def test_the_time_type_gives_the_windows_first_and_the_dates_first_only_without_windows():
    day = (("03/03/2031", date(2031, 3, 3)),)
    with_windows = PartParams("time", unit="log", top="event", windows=NINE_TO_FIVE, dates=day)
    without = PartParams("time", unit="log", top="event", dates=day)
    assert values(_detail_facts(LOG, BOOK, with_windows, LOG_RELATIONS, None))[:2] == [4, 3]
    assert values(_detail_facts(LOG, BOOK, without, LOG_RELATIONS, None))[:2] == [4, 2]


def test_the_weekday_check_parameter_beats_a_window_of_the_same_part():
    p = PartParams("time", weekday_check=True, unit="log", top="event", windows=NINE_TO_FIVE)
    found = facts_of(WEEKDAYS, BOOK, p, [], None)
    assert [(f.name, f.value) for f in found] == [(f.name, f.value) for f in weekday_facts(WEEKDAYS, None)]
