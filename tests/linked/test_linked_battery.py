"""The battery of facts for the conditions the program found (F03 part 4). Expected values are counted by hand from
the rows of tablefixtures.py: member has 25 rows, grp 1 = Left (12 rows, 10 events), grp 2 = Right (10 rows, 7 events),
grp 9 = Unknown (3 rows); event has 10 rows and unit 15."""

from datetime import date, time

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.battery import BatterySettings, battery_facts
from genai_skopje.linked.conditions import Conditions, LabelPick, NumberRange
from genai_skopje.linked.dates import DateConvention, Window
from genai_skopje.linked.table import Table, TableSet
from tablefixtures import small_set

LEFT = LabelPick("member", "grp", ("1",), "Left", RowRef("codebook", 4))
RIGHT = LabelPick("member", "grp", ("2",), "Right", RowRef("codebook", 5))
UNKNOWN = LabelPick("member", "grp", ("9",), "Unknown")


def _find(facts: list[Fact], *needles: str) -> list[Fact]:
    return [f for f in facts if all(n in f.sentence for n in needles)]


def _one(facts: list[Fact], *needles: str) -> Fact:
    found = _find(facts, *needles)
    assert len(found) == 1, (needles, [f.sentence for f in facts])
    return found[0]


def test_a_label_with_count_share_gives_a_filtered_number_not_the_table_count():
    facts = battery_facts(small_set(), Conditions(labels=(LEFT,)), "count_share", "")
    records = _one(facts, "12 rows of table 'member' with grp = Left (code 1)")
    assert records.value == 12 and records.value != small_set().tables["member"].n_rows
    assert _one(facts, "10 distinct ev_key (the event records) among the rows of table 'member'").value == 10
    # units whose members are Left: every event has one, so all 15 units
    assert _one(facts, "15 rows of table 'unit' whose linked rows of table 'member'").value == 15
    assert not _find(facts, "25 rows")


def test_two_labels_of_one_field_give_a_battery_each():
    facts = battery_facts(small_set(), Conditions(labels=(LEFT, RIGHT)), "count_share", "")
    assert _one(facts, "12 rows of table 'member' with grp = Left (code 1)")
    assert _one(facts, "10 rows of table 'member' with grp = Right (code 2)")
    assert _one(facts, "7 rows of table 'event' whose linked rows of table 'member' (linked by ev_key) "
                       "have grp = Right").value == 7
    # never one filter with both codes
    assert not _find(facts, "22 rows")


def test_the_part_saying_or_makes_one_filter_with_both_labels():
    facts = battery_facts(small_set(), Conditions(labels=(LEFT, RIGHT)), "count_share", "",
                          part="members on the left or the right")
    assert _one(facts, "22 rows of table 'member' with grp in (Left (code 1), Right (code 2))").value == 22
    assert not _find(facts, "12 rows of table 'member'")


def test_shares_have_both_denominators():
    facts = battery_facts(small_set(), Conditions(labels=(RIGHT,)), "count_share", "")
    share = _one(facts, "Share of rows of table 'member' with grp = Right (code 2)")
    assert share.value == 10 / 25
    assert "10 of 25" in share.sentence and "10 of 22" in share.sentence
    assert "Unknown (code 9)" in share.sentence


def test_the_evidence_is_the_table_with_the_filter_and_the_codebook_row():
    fact = _one(battery_facts(small_set(), Conditions(labels=(LEFT,)), "count_share", ""),
                "12 rows of table 'member'")
    assert RowRef("member", None, "grp = 1") in fact.refs
    assert RowRef("codebook", 4) in fact.refs


def test_a_label_the_codebook_does_not_show_is_named_in_the_sentence():
    pick = LabelPick("member", "age", ("0",), "Newborn")
    fact = _one(battery_facts(small_set(), Conditions(labels=(pick,)), "count_share", ""),
                "2 rows of table 'member' with age = 0")
    assert fact.value == 2 and fact.sentence.startswith("For Newborn: ")


def test_a_flag_in_several_tables_is_a_filter_on_the_top_table_and_reaches_the_others_by_the_way():
    facts = battery_facts(small_set(), Conditions(flags=("flag_a",)), "count_share", "")
    # flag_a = 1 on event: events 2, 3, 5 (written "01"), 8
    assert _one(facts, "4 rows of table 'event' with flag_a = 1").value == 4
    assert _one(facts, "7 rows of table 'unit' whose linked rows of table 'event'").value == 7    # 1 + 3 + 1 + 2
    assert _one(facts, "10 rows of table 'member' whose linked rows of table 'event'").value == 10  # 2 + 4 + 2 + 2
    assert not _find(facts, "rows of table 'unit' with flag_a")


def test_a_flag_in_several_tables_is_a_filter_on_the_table_the_part_names():
    facts = battery_facts(small_set(), Conditions(flags=("flag_a",)), "count_share", "", part="units with flag_a")
    assert _one(facts, "5 rows of table 'unit' with flag_a = 1").value == 5     # (2,1) (3,2) (6,1) (8,1) (8,2)
    assert _one(facts, "4 rows of table 'event' whose linked rows of table 'unit'").value == 4    # events 2 3 6 8
    assert _one(facts, "11 rows of table 'member' whose linked rows of table 'unit'").value == 11  # 2 + 4 + 3 + 2
    assert not _find(facts, "rows of table 'event' with flag_a")


def test_a_range_in_several_tables_is_a_filter_on_one_table_and_the_note_says_which():
    person = Table.from_csv_text("person", "ev_key,sub_no,n\n1,1,1\n1,2,9\n2,1,5\n3,1,3\n")
    vehicle = Table.from_csv_text("vehicle", "ev_key,sub_no,n\n1,1,6\n2,1,2\n3,1,8\n3,2,7\n")
    ts = TableSet({"event": Table.from_csv_text("event", "ev_key\n1\n2\n3\n"), "person": person, "vehicle": vehicle})
    cond = Conditions(ranges=(NumberRange("n", low=5),))
    named = battery_facts(ts, cond, "count_share", "", part="vehicles with n of 5 or more")
    assert _one(named, "3 rows of table 'vehicle' with n at or above 5").value == 3          # 6 8 7
    assert _one(named, "3 rows of table 'person' whose linked rows of table 'vehicle'").value == 3  # events 1 and 3
    assert not _find(named, "rows of table 'person' with n at or above")
    plain = battery_facts(ts, cond, "count_share", "", part="n of 5 or more")
    fact = _one(plain, "2 rows of table 'person' with n at or above 5")                       # 9 5
    assert fact.value == 2 and "'person' is used" in fact.note


def test_a_range_gives_the_filtered_count_and_the_no_data_and_zero_counts():
    cond = Conditions(ranges=(NumberRange("age", low=30),))
    facts = battery_facts(small_set(), cond, "count_share", "")
    assert _one(facts, "6 rows of table 'member' with age at or above 30").value == 6   # 30 45 60 70 41 33; 999 is no value
    assert _one(facts, "6 distinct ev_key (the event records) among the rows of table 'member'").value == 6
    assert _one(facts, "2 rows of table 'member' with age in (Not known (code 999))").value == 2
    assert _one(facts, "2 rows of table 'member' with age = 0").value == 2


def test_a_range_without_a_column_is_no_filter():
    assert battery_facts(small_set(), Conditions(ranges=(NumberRange("", low=30),)), "count_share", "") == []


def test_two_ways_gives_both_ways_and_the_difference_for_a_condition_on_another_table():
    facts = battery_facts(small_set(), Conditions(labels=(RIGHT,)), "two_ways", "")
    counts = [f for f in facts if f.topic == "count"]
    assert len(counts) == 2                     # unit is the only table with both ways besides member itself: rows, distinct
    fact = _one(facts, "Number of rows of table 'unit'")
    assert fact.value == "12 by ev_key; 9 by ev_key + sub_no; difference 3"
    assert "rows of table 'unit'" in fact.sentence and "grp = Right (code 2)" in fact.sentence


def test_sum_with_and_without_the_rows_of_a_missing_code():
    cond = Conditions(ranges=(NumberRange("age", low=30),))
    facts = battery_facts(small_set(), cond, "sum", "")
    with_missing = _one(facts, "Including the rows whose condition fields hold a missing code")
    without = _one(facts, "Without the rows whose condition fields hold a missing code")
    assert with_missing.value == 279.0          # the two 999 of the summed column are never added
    assert without.value == 279.0               # the two 999 left out
    assert with_missing.unit == "sum"


def test_sum_without_the_rows_whose_condition_field_is_a_missing_code():
    facts = battery_facts(small_set(), Conditions(labels=(UNKNOWN,)), "sum", "Sum the age of the members.")
    assert _one(facts, "Including the rows whose condition fields hold a missing code").value == 33.0   # 999 never added
    assert _one(facts, "Without the rows whose condition fields hold a missing code").value == 0.0        # grp 9 is itself a missing code


def test_sum_takes_only_the_columns_the_text_names():
    cond = Conditions(labels=(LEFT,))
    assert battery_facts(small_set(), cond, "sum", "") == []
    named = battery_facts(small_set(), cond, "sum", "The age of each member is in years.")
    assert _one(named, "Including the rows whose condition fields hold a missing code").value == 346.0     # Left ages, the empty cell skipped
    # a coded field and the field of the label are not amounts
    assert battery_facts(small_set(), cond, "sum", "", part="the grp of the kind") == []


def test_threshold_counts_for_each_bound_of_a_range():
    facts = battery_facts(small_set(), Conditions(ranges=(NumberRange("age", low=30),)), "threshold", "")
    assert _one(facts, "with 'age' below 30").value == 16
    assert _one(facts, "with 'age' at or below 30").value == 17
    assert _one(facts, "a missing code").value == 2
    assert _one(facts, "equal to zero").value == 2


def test_a_range_with_two_bounds_gives_the_thresholds_of_both():
    cond = Conditions(ranges=(NumberRange("age", low=10, high=20),))
    facts = battery_facts(small_set(), cond, "threshold", "")
    assert len(_find(facts, "below")) == 4      # "below" and "at or below" for each bound
    assert _one(facts, "with 'age' below 10").value == 11
    assert _one(facts, "with 'age' below 20").value == 14


def test_other_kinds_and_empty_conditions_give_nothing():
    assert battery_facts(small_set(), Conditions(labels=(LEFT,)), "lookup", "") == []
    assert battery_facts(small_set(), Conditions(), "count_share", "") == []
    assert battery_facts(small_set(), Conditions(), "two_ways", "") == []


def test_a_label_of_a_table_or_field_that_is_missing_is_left_out():
    cond = Conditions(labels=(LabelPick("nowhere", "grp", ("1",), "Left"), LabelPick("", "nofield", ("1",), "X")))
    assert battery_facts(small_set(), cond, "count_share", "") == []


def test_a_single_table_has_no_ways_and_counts_its_own_rows():
    member = Table.from_csv_text("member", "age,grp\n1,1\n2,2\n3,1\n")
    ts = TableSet({"member": member}, codes={("member", "grp"): {"1": "Left", "2": "Right"}})
    cond = Conditions(labels=(LabelPick("", "grp", ("1",), "Left"),))
    facts = battery_facts(ts, cond, "count_share", "")
    assert _one(facts, "2 rows of table 'member' with grp = Left").value == 2
    assert battery_facts(ts, cond, "two_ways", "") == []


def test_the_facts_are_cut_to_the_limit():
    facts = battery_facts(small_set(), Conditions(labels=(LEFT, RIGHT)), "count_share", "",
                          BatterySettings(max_facts=3))
    assert len(facts) == 3


# ---- windows of the day, weekdays and dates --------------------------------------------------------------------

WHEN = ["2026-03-02 07:30", "2026-03-02 08:59", "2026-03-02 09:00", "2026-03-07 07:00", "2026-03-03 06:59",
        "2026-03-07 08:00", "", "2026-03-04 07:15", "2026-03-04 12:00", "2026-03-08 07:45"]
# 2026-03-02 is a Monday. The window 07:00-09:00 (end excluded) passes events 1 2 4 6 8 10; on Mon-Fri: 1 2 8.
ALPHA = LabelPick("event", "kind", ("1",), "Alpha")          # events 1 and 6
MON_TO_FRI = frozenset(range(5))


def _timed_set(column: list[str] | None = None) -> TableSet:
    base = small_set()
    event = Table("event", {**base.tables["event"].columns, "when": column or WHEN})
    return TableSet({**base.tables, "event": event}, base.codes, base.missing)


def _with_event_columns(**extra: list[str]) -> TableSet:
    base = small_set()
    event = Table("event", {**base.tables["event"].columns, **extra})
    return TableSet({**base.tables, "event": event}, base.codes, base.missing)


def _window() -> Window:
    return Window(time(7, 0), time(9, 0))


def test_a_label_with_a_window_counts_only_the_rows_in_the_window():
    cond = Conditions(labels=(ALPHA,), windows=(_window(),))
    facts = battery_facts(_timed_set(), cond, "count_share", "")
    fact = _one(facts, "2 rows of table 'event' with kind = Alpha (code 1) and when within time of day 07:00-09:00")
    assert fact.value == 2                                  # events 1 (07:30) and 6 (08:00)
    assert "= 1" not in fact.sentence                       # the sentence names the window, not the derived column
    assert "1 rows of table 'event' left out" in fact.sentence    # event 7 has no date: counted in the note
    assert "left out" in fact.note
    assert any(r.file == "event" and "07:00-09:00" in r.field for r in fact.refs)


def test_the_end_of_a_window_is_excluded_and_the_start_included():
    facts = battery_facts(_timed_set(), Conditions(windows=(_window(),)), "count_share", "")
    # events 1 2 4 6 8 10: event 3 (09:00 sharp) is out, event 4 (07:00 sharp) is in
    assert _one(facts, "6 rows of table 'event' with when within time of day 07:00-09:00").value == 6


def test_windows_are_joined_by_or():
    cond = Conditions(windows=(_window(), Window(time(12, 0), time(13, 0))))
    facts = battery_facts(_timed_set(), cond, "count_share", "")
    assert _one(facts, "7 rows of table 'event'").value == 7      # the six above and event 9 at 12:00


def test_weekdays_come_from_the_calendar_date():
    cond = Conditions(windows=(_window(),), weekdays=MON_TO_FRI)
    facts = battery_facts(_timed_set(), cond, "count_share", "")
    events = _one(facts, "3 rows of table 'event'")
    assert events.value == 3                                      # events 1 2 8; 4 and 6 are Saturdays, 10 a Sunday
    assert "on Monday, Tuesday, Wednesday, Thursday, Friday" in events.sentence
    # linked by ev_key: units of events 1 2 8 = 2 + 1 + 2, members = 3 + 2 + 2
    assert _one(facts, "5 rows of table 'unit' whose linked rows of table 'event'").value == 5
    assert _one(facts, "7 rows of table 'member' whose linked rows of table 'event'").value == 7


def test_a_label_a_window_and_weekdays_together():
    cond = Conditions(labels=(ALPHA,), windows=(_window(),), weekdays=MON_TO_FRI)
    facts = battery_facts(_timed_set(), cond, "count_share", "")
    assert _one(facts, "1 rows of table 'event' with kind = Alpha").value == 1     # event 1 only


def test_a_date_is_a_filter_without_a_window():
    facts = battery_facts(_timed_set(), Conditions(dates=(date(2026, 3, 2),)), "count_share", "")
    fact = _one(facts, "3 rows of table 'event'")
    assert fact.value == 3 and "on date 2026-03-02" in fact.sentence         # events 1 2 3


def test_a_window_with_no_readable_date_time_column_cannot_be_determined():
    facts = battery_facts(small_set(), Conditions(windows=(_window(),)), "count_share", "")
    assert len(facts) == 1 and facts[0].value is None and "cannot be determined" in facts[0].sentence


def test_an_ambiguous_date_without_a_convention_blocks_weekdays_but_not_a_window():
    column = ["07/09/2026 07:30", "07/09/2026 10:00"] + ["07/09/2026 08:00"] * 8
    ts = _timed_set(column)
    window_only = battery_facts(ts, Conditions(windows=(_window(),)), "count_share", "")
    assert _one(window_only, "9 rows of table 'event'").value == 9           # 07:30 and eight at 08:00; 10:00 is out
    weekdays = battery_facts(ts, Conditions(weekdays=MON_TO_FRI), "count_share", "")
    assert len(weekdays) == 1 and weekdays[0].value is None and "ambiguous" in weekdays[0].sentence
    # with the convention day/month/year, 07/09/2026 is Monday 7 September
    known = battery_facts(ts, Conditions(weekdays=frozenset({0})), "count_share", "", convention=DateConvention.DMY)
    assert _one(known, "10 rows of table 'event'").value == 10


def test_a_date_column_and_a_separate_time_column_are_read_together():
    ts = _with_event_columns(day_of=["2026-03-02"] * 10,
                             clock=["07:30", "08:59", "09:00", "07:00", "06:59", "08:00", "", "07:15", "12:00", "07:45"])
    facts = battery_facts(ts, Conditions(windows=(_window(),)), "count_share", "")
    assert _one(facts, "6 rows of table 'event'").value == 6                 # events 1 2 4 6 8 10


def test_the_column_is_chosen_by_how_many_rows_read_and_the_name_only_breaks_a_tie():
    ts = _with_event_columns(date_a=["2026-03-02 07:30"] * 5 + [""] * 5, seen=WHEN)
    fact = _one(battery_facts(ts, Conditions(windows=(_window(),)), "count_share", ""), "6 rows of table 'event'")
    assert "seen within" in fact.sentence


def test_two_ways_also_applies_the_conditions_of_the_counted_table():
    cond = Conditions(labels=(RIGHT,), flags=("flag_a",))
    facts = battery_facts(small_set(), cond, "two_ways", "", part="units with flag_a")
    unit = _one(facts, "Number of rows of table 'unit' whose linked rows of table 'member' have grp = Right (code 2) and with flag_a = 1")
    # units with the flag: (2,1) (3,2) (6,1) (8,1) (8,2). By ev_key all five have a Right member in their event;
    # by ev_key + sub_no only (2,1) (6,1) (8,1) do
    assert unit.value == "5 by ev_key; 3 by ev_key + sub_no; difference 2"
    member = _one(facts, "Number of rows of table 'member' with grp = Right (code 2) and whose linked rows of table 'unit'")
    assert member.value == "6 by ev_key; 3 by ev_key + sub_no; difference 3"   # Right members of events 2 3 6 8, or of those units


def test_a_window_is_a_filter_in_the_sum_and_the_threshold_kinds():
    cond = Conditions(windows=(_window(),), ranges=(NumberRange("age", low=30),))
    facts = battery_facts(_timed_set(), cond, "sum", "")
    # events 1 2 4 6 8 10 are in the window; their members aged 30 or more: 30 + 45 + 60 + 70 + 41
    assert _one(facts, "Including the rows whose condition fields hold a missing code").value == 246.0
    below = battery_facts(_timed_set(), cond, "threshold", "")
    # members of those events younger than 30: 2 + 1 + 1 + 3 + 1 + 1
    assert _one(below, "with 'age' below 30").value == 9


# ---- a table a condition cannot reach gets no number ----------------------------------------------------------

def _three_tables() -> TableSet:
    """top (4 rows, the only table with a date-time column), part (7 rows linked to top by top_key), island (5 rows,
    no column in common with the others)."""
    top = Table.from_csv_text("top", "top_key,kind,when\n1,1,2026-03-02 07:30\n2,2,2026-03-02 08:00\n"
                                     "3,1,2026-03-02 10:00\n4,2,2026-03-02 07:10\n")
    part = Table.from_csv_text("part", "top_key,size\n1,5\n1,6\n2,7\n3,8\n4,1\n4,2\n4,3\n")
    island = Table.from_csv_text("island", "iso_key,mark,tag\n1,0,a\n2,1,b\n3,1,a\n4,0,b\n5,1,a\n")
    return TableSet({"top": top, "part": part, "island": island},
                    codes={("top", "kind"): {"1": "Odd", "2": "Even"}})


def test_a_table_the_date_time_filter_cannot_reach_gets_no_count_fact():
    facts = battery_facts(_three_tables(), Conditions(windows=(_window(),)), "count_share", "")
    # events 1 2 4 are in the window 07:00-09:00; their parts: 2 + 1 + 3
    assert _one(facts, "3 rows of table 'top'").value == 3
    assert _one(facts, "6 rows of table 'part' whose linked rows of table 'top'").value == 6
    assert not [f for f in facts if "island" in f.sentence or "island" in f.name]


def test_a_table_with_no_way_to_the_table_of_a_label_gets_no_count_fact():
    cond = Conditions(labels=(LabelPick("", "kind", ("1",), "Odd"),))
    facts = battery_facts(_three_tables(), cond, "count_share", "")
    assert _one(facts, "2 rows of table 'top' with kind = Odd").value == 2
    assert not [f for f in facts if "island" in f.sentence]


def test_nothing_is_counted_when_no_table_reaches_every_condition():
    # the label is on top, the flag only on island, and the two tables have no way between them
    cond = Conditions(labels=(LabelPick("", "kind", ("1",), "Odd"),), flags=("mark",))
    assert battery_facts(_three_tables(), cond, "count_share", "") == []
    assert battery_facts(_three_tables(), cond, "sum", "the size") == []
    assert battery_facts(_three_tables(), cond, "two_ways", "") == []


def test_a_range_with_no_column_beside_another_condition_gives_one_fact_and_no_number():
    cond = Conditions(labels=(LabelPick("", "kind", ("1",), "Odd"),), ranges=(NumberRange("", low=3, text="under 3"),))
    facts = battery_facts(_three_tables(), cond, "count_share", "")
    assert len(facts) == 1 and facts[0].value is None
    assert "range under 3 with no column" in facts[0].sentence and "cannot be determined" in facts[0].sentence
    # alone, a range with no column gives nothing
    assert battery_facts(_three_tables(), Conditions(ranges=(NumberRange("", low=3),)), "count_share", "") == []


def test_a_condition_on_a_third_table_is_never_ignored_by_two_ways():
    cond = Conditions(labels=(RIGHT,), flags=("flag_a",), ranges=(NumberRange("prob", high=0.3),))
    facts = battery_facts(small_set(), cond, "two_ways", "")
    # prob is on event only: it is no longer left out, it is applied through the short way in both counts
    assert facts and all("prob below 0.3" in f.sentence for f in facts)


# ---- review 5: one table for the time, one table for a label, "or" only when written joined ---------------------------

EVENT_CSV = """ev_key,kind,happened
1,1,2024-03-04 08:15
2,1,2024-03-05 08:30
3,2,2024-03-09 08:10
4,1,2024-03-10 17:00
5,9,2024-03-06 07:59
6,1,2024-03-07 09:00
"""
PERSON_CSV = """ev_key,sub_no,sex,birth_date
1,1,2,1990-01-01
1,2,1,2016-05-05
2,1,2,1984-02-02
3,1,1,1999-03-03
4,1,2,1954-04-04
5,1,9,2012-06-06
6,1,1,1974-07-07
"""


def _event_person() -> TableSet:
    return TableSet({"event": Table.from_csv_text("event", EVENT_CSV), "person": Table.from_csv_text("person", PERSON_CSV)})


def test_a_window_is_a_filter_on_the_event_table_only_never_on_a_birth_date():
    facts = battery_facts(_event_person(), Conditions(windows=(Window(time(8), time(9)),)), "count_share", "")
    # events 1 (08:15) 2 (08:30) 3 (08:10) are in; 09:00 sharp is out; their persons: 2 + 1 + 1
    assert _one(facts, "3 rows of table 'event' with happened within").value == 3
    assert _one(facts, "4 rows of table 'person' whose linked rows of table 'event'").value == 4
    assert not [f for f in facts if "birth_date" in f.sentence or any("birth_date" in r.field for r in f.refs)]


def test_weekdays_are_a_filter_on_the_event_table_only():
    facts = battery_facts(_event_person(), Conditions(weekdays=frozenset(range(5))), "count_share", "")
    assert _one(facts, "4 rows of table 'event'").value == 4                  # events 1 2 5 6; 3 is a Saturday, 4 a Sunday
    assert _one(facts, "5 rows of table 'person' whose linked rows of table 'event'").value == 5
    assert not [f for f in facts if "birth_date" in f.sentence]


def test_a_date_only_column_never_takes_a_time_window():
    event = Table.from_csv_text("event", "ev_key,day\n1,2024-03-04\n2,2024-03-05\n")
    ts = TableSet({"event": event, "person": Table.from_csv_text("person", "ev_key,sub_no\n1,1\n2,1\n")})
    facts = battery_facts(ts, Conditions(windows=(Window(time(8), time(9)),)), "count_share", "")
    assert len(facts) == 1 and facts[0].value is None and "with a time of day" in facts[0].sentence
    # a weekday does not need a time of day
    assert _one(battery_facts(ts, Conditions(weekdays=frozenset({0})), "count_share", ""), "1 rows of table 'event'")


def test_two_top_tables_that_read_equally_well_give_the_first_by_name_and_say_so():
    a = Table.from_csv_text("a_event", "ev_key,seen_a\n1,2024-03-04 08:15\n2,2024-03-05 10:00\n")
    b = Table.from_csv_text("b_event", "ev_key,seen_b\n1,2024-03-04 08:15\n2,2024-03-05 08:20\n")
    facts = battery_facts(TableSet({"a_event": a, "b_event": b}), Conditions(windows=(Window(time(8), time(9)),)),
                          "count_share", "")
    fact = _one(facts, "1 rows of table 'a_event' with seen_a within")
    assert fact.value == 1 and "a_event, b_event read the date-time equally well; 'a_event' is used" in fact.note
    assert not [f for f in facts if "rows of table 'b_event' with seen_b" in f.sentence]


def test_the_top_table_with_a_time_of_day_is_chosen_before_the_first_by_name():
    a = Table.from_csv_text("a_event", "ev_key,seen_a\n1,2024-03-04\n2,2024-03-05\n")
    b = Table.from_csv_text("b_event", "ev_key,seen_b\n1,2024-03-04 08:15\n2,2024-03-05 10:00\n")
    facts = battery_facts(TableSet({"a_event": a, "b_event": b}), Conditions(windows=(Window(time(8), time(9)),)),
                          "count_share", "")
    assert _one(facts, "1 rows of table 'b_event' with seen_b within").value == 1
    assert not [f for f in facts if "equally" in f.note]


PERSON_GRP = "ev_key,sub_no,grp\n1,1,2\n1,2,1\n2,1,2\n3,1,1\n"
VEHICLE_GRP = "ev_key,sub_no,grp\n1,1,1\n2,1,2\n3,1,2\n3,2,2\n"
FEMALE = LabelPick("", "grp", ("2",), "Female")


def _grp_set() -> TableSet:
    return TableSet({"event": Table.from_csv_text("event", "ev_key\n1\n2\n3\n"),
                     "person": Table.from_csv_text("person", PERSON_GRP),
                     "vehicle": Table.from_csv_text("vehicle", VEHICLE_GRP)})


def test_a_label_of_no_table_is_a_filter_on_the_table_the_part_names():
    facts = battery_facts(_grp_set(), Conditions(labels=(FEMALE,)), "count_share", "", part="females in vehicle records")
    assert _one(facts, "3 rows of table 'vehicle' with grp = 2").value == 3
    # the person rows of events 2 and 3: one filter, never both tables joined by AND
    assert _one(facts, "2 rows of table 'person' whose linked rows of table 'vehicle'").value == 2
    assert not [f for f in facts if "rows of table 'person' with grp" in f.sentence]
    assert not [f for f in facts if "and grp" in f.sentence]


def test_a_label_of_no_table_and_a_part_that_names_none_is_a_filter_on_one_table():
    facts = battery_facts(_grp_set(), Conditions(labels=(FEMALE,)), "count_share", "", part="females")
    assert _one(facts, "2 rows of table 'person' with grp = 2").value == 2
    assert _one(facts, "2 rows of table 'vehicle' whose linked rows of table 'person'").value == 2
    assert not [f for f in facts if "rows of table 'vehicle' with grp" in f.sentence]


def test_a_label_with_its_table_is_a_filter_on_that_table_only():
    pick = LabelPick("vehicle", "grp", ("2",), "Female")
    facts = battery_facts(_grp_set(), Conditions(labels=(pick,)), "count_share", "", part="females in person records")
    assert _one(facts, "3 rows of table 'vehicle' with grp = 2").value == 3
    assert not [f for f in facts if "rows of table 'person' with grp" in f.sentence]


def test_labels_written_joined_by_or_in_a_list_are_one_filter():
    cond = Conditions(labels=(LEFT, RIGHT, UNKNOWN))
    facts = battery_facts(small_set(), cond, "count_share", "", part="How many left, right or unknown members?")
    assert _one(facts, "25 rows of table 'member' with grp in").value == 25
    either = battery_facts(small_set(), Conditions(labels=(LEFT, RIGHT)), "count_share", "",
                           part="members that are either left or right")
    assert _one(either, "22 rows of table 'member' with grp in").value == 22


def test_an_or_that_does_not_join_the_labels_leaves_them_as_separate_batteries():
    part = "Are there more left members than right members, or is it the other way around?"
    facts = battery_facts(small_set(), Conditions(labels=(LEFT, RIGHT)), "count_share", "", part=part)
    assert _one(facts, "12 rows of table 'member' with grp = Left (code 1)").value == 12
    assert _one(facts, "10 rows of table 'member' with grp = Right (code 2)").value == 10
    assert not _find(facts, "22 rows")
    # a list with no "or" at all is not one filter either
    plain = battery_facts(small_set(), Conditions(labels=(LEFT, RIGHT)), "count_share", "", part="left, right members")
    assert not _find(plain, "22 rows")


def test_a_label_the_part_does_not_write_is_never_merged_and_stays_its_own_battery():
    cond = Conditions(labels=(LEFT, RIGHT, LabelPick("member", "grp", ("9",), "Unknowns")))
    facts = battery_facts(small_set(), cond, "count_share", "", part="left or right members")
    assert _one(facts, "22 rows of table 'member' with grp in").value == 22
    assert _one(facts, "3 rows of table 'member' with grp = Unknown (code 9)").value == 3


def _years_set() -> TableSet:
    event = Table.from_csv_text("event", "ev_key,happened\n1,2019-12-31 23:00\n2,2020-06-01 10:00\n"
                                         "3,2021-12-31 23:59\n4,2022-01-01 00:00\n")
    person = Table.from_csv_text("person", "ev_key,sub_no\n1,1\n2,1\n2,2\n3,1\n4,1\n4,2\n4,3\n")
    return TableSet({"event": event, "person": person})


def test_a_span_of_years_is_a_date_filter_on_the_event_table_first_and_last_year_inclusive():
    facts = battery_facts(_years_set(), Conditions(year_spans=((2020, 2021),)), "count_share", "")
    events = _one(facts, "2 rows of table 'event' with happened within in 2020-2021")      # events 2 and 3
    assert events.value == 2
    assert _one(facts, "3 rows of table 'person' whose linked rows of table 'event'").value == 3   # 2 + 1


def test_a_span_of_years_with_no_date_column_cannot_be_determined():
    ts = TableSet({"a": Table.from_csv_text("a", "ev_key,x\n1,5\n2,6\n")})
    facts = battery_facts(ts, Conditions(year_spans=((2020, 2021),)), "count_share", "")
    assert len(facts) == 1 and facts[0].value is None and "in 2020-2021" in facts[0].sentence


def test_a_flag_table_named_by_the_extraction_is_the_one_table_of_the_flag():
    cond = Conditions(flags=("flag_a",), flag_tables=("unit",))
    facts = battery_facts(small_set(), cond, "count_share", "")
    assert _one(facts, "5 rows of table 'unit' with flag_a = 1").value == 5
    assert not _find(facts, "rows of table 'event' with flag_a")


# ---- H-B: rows and distinct keys apart, exclusions, sums by words, one table for thresholds ----------------------

from dataclasses import dataclass  # noqa: E402


@dataclass(frozen=True)
class _Excluding(Conditions):
    """Conditions with `excludes`, whether or not `Conditions` has the field yet."""
    excludes: tuple[LabelPick, ...] = ()


def test_two_ways_gives_the_rows_and_the_distinct_events_as_separate_facts_naming_the_unit():
    facts = battery_facts(small_set(), Conditions(labels=(RIGHT,)), "two_ways", "")
    rows = _one(facts, "Number of rows of table 'unit'")
    assert rows.value == "12 by ev_key; 9 by ev_key + sub_no; difference 3"
    distinct = _one(facts, "Number of distinct ev_key (the event records) among the rows of table 'unit'")
    assert distinct.value == "7 by ev_key; 7 by ev_key + sub_no; difference 0"      # events 1 2 3 5 6 8 10 both ways


def test_count_share_gives_rows_and_distinct_events_apart_each_naming_its_unit():
    facts = battery_facts(small_set(), Conditions(labels=(RIGHT,)), "count_share", "")
    assert _one(facts, "10 rows of table 'member' with grp = Right (code 2)").value == 10
    assert _one(facts, "7 distinct ev_key (the event records) among the rows of table 'member' with grp").value == 7
    assert not _find(facts, "distinct (ev_key)")


def test_a_part_with_only_an_explicit_field_value_gives_the_direct_row_count_first():
    """Guard test: an explicit "field value" pick works like any label."""
    pick = LabelPick("member", "age", ("12",), "12")
    facts = battery_facts(small_set(), Conditions(labels=(pick,)), "count_share", "")
    assert facts[0].value == 1 and facts[0].sentence.startswith("1 rows of table 'member' with age = 12")


def test_an_excluded_label_is_a_not_equal_filter_on_the_one_field():
    cond = _Excluding(excludes=(LEFT,))
    facts = battery_facts(small_set(), cond, "count_share", "")
    assert _one(facts, "13 rows of table 'member' with grp != Left (code 1)").value == 13
    assert _one(facts, "8 distinct ev_key (the event records) among the rows of table 'member'").value == 8


def test_an_exclusion_goes_with_a_range_in_every_kind():
    cond = _Excluding(ranges=(NumberRange("age", low=30),), excludes=(UNKNOWN,))
    facts = battery_facts(small_set(), cond, "count_share", "")
    assert _one(facts, "5 rows of table 'member' with age at or above 30 and grp != Unknown (code 9)").value == 5
    summed = battery_facts(small_set(), _Excluding(excludes=(UNKNOWN,)), "sum", "Sum the age of the members.")
    assert _one(summed, "Including the rows whose condition fields hold a missing code").value == 381.0
    ways = battery_facts(small_set(), _Excluding(labels=(RIGHT,), excludes=(UNKNOWN,)), "two_ways", "")
    assert ways and all("grp != Unknown" in f.sentence for f in ways)


def test_an_exclusion_no_table_can_take_is_not_a_number():
    cond = _Excluding(labels=(LEFT,), excludes=(LabelPick("", "nofield", ("1",), "X"),))
    facts = battery_facts(small_set(), cond, "count_share", "")
    assert len(facts) == 1 and facts[0].value is None and "cannot be determined" in facts[0].sentence


def _jobs() -> TableSet:
    job = Table.from_csv_text("job", "ev_key,grp,repair_cost\n1,1,10\n2,1,20.5\n3,2,5\n")
    return TableSet({"job": job}, codes={("job", "grp"): {"1": "Left", "2": "Right"}})


def test_a_sum_column_is_found_by_the_words_of_its_name_in_any_order_and_plural():
    cond = Conditions(labels=(LabelPick("job", "grp", ("1",), "Left"),))
    facts = battery_facts(_jobs(), cond, "sum", "The cost of each repair is given in euros.")
    assert _one(facts, "Including the rows whose condition fields hold a missing code").value == 30.5
    plural = battery_facts(_jobs(), cond, "sum", "", part="the total costs of the repairs")
    assert _one(plural, "Including the rows whose condition fields hold a missing code").value == 30.5
    one_word = battery_facts(_jobs(), cond, "sum", "The cost is in euros.")           # one content word is enough now
    assert _one(one_word, "Including the rows whose condition fields hold a missing code").value == 30.5


def _two_n() -> TableSet:
    person = Table.from_csv_text("person", "ev_key,sub_no,n\n1,1,1\n1,2,9\n2,1,5\n3,1,3\n")
    vehicle = Table.from_csv_text("vehicle", "ev_key,sub_no,n\n1,1,6\n2,1,2\n3,1,8\n3,2,7\n")
    event = Table.from_csv_text("event", "ev_key\n1\n2\n3\n")
    return TableSet({"event": event, "person": person, "vehicle": vehicle})


def test_a_threshold_and_the_zero_count_use_the_one_table_of_the_range_column():
    cond = Conditions(ranges=(NumberRange("n", low=5),))
    facts = battery_facts(_two_n(), cond, "threshold", "", part="vehicles with n of 5 or more")
    assert facts and not _find(facts, "table 'person'")
    assert _one(facts, "with 'n' below 5").value == 1                      # vehicle: 2
    counted = battery_facts(_two_n(), cond, "count_share", "", part="vehicles with n of 5 or more")
    assert not _find(counted, "rows of table 'person' with n = 0")


# ---- H-D: two ways with a condition on the parent, sums by the words of the name, the range's table, evidence ---------

BETA = LabelPick("event", "kind", ("2",), "Beta")          # events 2 3 7 8 (8 writes the code as "02")
UNIT_FLAG = Conditions(labels=(BETA,), flags=("flag_a",), flag_tables=("unit",))


def test_two_ways_with_a_parent_condition_and_a_child_condition_counts_the_grandchild_by_both_ways():
    """event (parent, no long key) = Beta, unit (child) with flag_a: the parent condition goes through the short way
    in both counts, the child one through the way being counted."""
    facts = battery_facts(small_set(), UNIT_FLAG, "two_ways", "")
    rows = _one(facts, "Number of rows of table 'member'")
    # Beta events 2 3 7 8; flagged units (2,1) (3,2) (6,1) (8,1) (8,2). Members by ev_key: events 2 3 8 = 2 + 4 + 2 = 8;
    # by ev_key + sub_no: (2,1) 2, (3,2) 1, (8,1) 1, (8,2) 1 = 5
    assert rows.value == "8 by ev_key; 5 by ev_key + sub_no; difference 3"
    assert "the same by both ways" not in rows.sentence.lower()
    distinct = _one(facts, "Number of distinct ev_key (the event records) among the rows of table 'member'")
    assert distinct.value == "3 by ev_key; 3 by ev_key + sub_no; difference 0"          # events 2 3 8 both ways
    assert "the same by both ways" in distinct.sentence.lower()


def test_two_ways_with_only_a_parent_condition_is_not_left_without_a_number():
    facts = battery_facts(small_set(), Conditions(labels=(BETA,)), "two_ways", "")
    member = _one(facts, "Number of rows of table 'member'")
    # members of events 2 3 7 8: 2 + 4 + 3 + 2 = 11, the same by both ways
    assert member.value == "11 by ev_key; 11 by ev_key + sub_no; difference 0"
    assert "the same by both ways" in member.sentence.lower()
    unit = _one(facts, "Number of rows of table 'unit'")
    assert unit.value == "7 by ev_key; 7 by ev_key + sub_no; difference 0"              # 1 + 3 + 1 + 2
    assert not _find(facts, "cannot be determined")


def test_two_ways_with_conditions_on_a_third_table_and_the_parent_gives_numbers_for_every_counted_table():
    cond = Conditions(labels=(RIGHT,), flags=("flag_a",), ranges=(NumberRange("prob", high=0.3),))
    facts = battery_facts(small_set(), cond, "two_ways", "")
    # event: flag_a = 1 and prob < 0.3 -> events 2 3 5. Right members sit in (3,1) (3,3) (5,1) (2,1) of them
    unit = _one(facts, "Number of rows of table 'unit'")
    assert unit.value == "5 by ev_key; 4 by ev_key + sub_no; difference 1"      # units of 2 3 5: (3,2) has no Right member
    member = _one(facts, "Number of rows of table 'member'")
    assert member.value == "4 by ev_key; 4 by ev_key + sub_no; difference 0"


def test_two_ways_still_gives_nothing_for_a_condition_no_way_reaches():
    ts = _three_tables()
    assert battery_facts(ts, Conditions(flags=("mark",)), "two_ways", "") == []


def _jobs_more() -> TableSet:
    job = Table.from_csv_text("job", "ev_key,grp,repair_cost,repair_hours\n1,1,10,2\n2,1,20.5,3\n3,2,5,1\n")
    return TableSet({"job": job}, codes={("job", "grp"): {"1": "Left", "2": "Right"}})


_LEFT_JOB = Conditions(labels=(LabelPick("job", "grp", ("1",), "Left"),))
_INCLUDING = "Including the rows whose condition fields hold a missing code"


def _sums(facts: list[Fact]) -> dict[str, float]:
    return {f.sentence.split("Sum of '")[1].split("'")[0]: f.value for f in facts
            if "Sum of '" in f.sentence and _INCLUDING in f.sentence}


def test_the_sum_column_with_most_words_in_the_part_wins_over_one_that_shares_a_single_word():
    facts = battery_facts(_jobs_more(), _LEFT_JOB, "sum", "", part="the total repair cost")
    assert _sums(facts) == {"repair_cost": 30.5}


def test_the_sum_column_of_the_guide_is_used_when_the_part_names_none():
    facts = battery_facts(_jobs_more(), _LEFT_JOB, "sum", "Each repair cost is in euros.", part="how much in total")
    assert _sums(facts) == {"repair_cost": 30.5}


def test_the_part_comes_before_the_guide_in_choosing_the_sum_column():
    facts = battery_facts(_jobs_more(), _LEFT_JOB, "sum", "The repair cost of every repair cost.", part="the hours")
    assert _sums(facts) == {"repair_hours": 5.0}


def test_a_tie_gives_each_tied_column_as_its_own_sum_and_at_most_three():
    assert _sums(battery_facts(_jobs_more(), _LEFT_JOB, "sum", "", part="the repair")) == {"repair_cost": 30.5,
                                                                                         "repair_hours": 5.0}
    four = Table.from_csv_text("job", "ev_key,grp,a_repair,b_repair,c_repair,d_repair\n1,1,1,2,3,4\n2,1,10,20,30,40\n")
    ts = TableSet({"job": four}, codes={("job", "grp"): {"1": "Left"}})
    sums = _sums(battery_facts(ts, _LEFT_JOB, "sum", "", part="the repair"))
    assert sums == {"a_repair": 11.0, "b_repair": 22.0, "c_repair": 33.0}


def test_a_stop_or_unit_word_of_a_name_is_no_match():
    job = Table.from_csv_text("job", "ev_key,grp,total_eur\n1,1,10\n2,1,20\n")
    ts = TableSet({"job": job}, codes={("job", "grp"): {"1": "Left"}})
    assert battery_facts(ts, _LEFT_JOB, "sum", "", part="the total in eur") == []
    assert battery_facts(_jobs_more(), _LEFT_JOB, "sum", "", part="in euros per key") == []


def test_a_range_table_named_by_the_extraction_is_the_one_table_of_the_range():
    cond = Conditions(ranges=(NumberRange("n", low=5),), range_tables=("vehicle",))
    facts = battery_facts(_two_n(), cond, "count_share", "")
    assert _one(facts, "3 rows of table 'vehicle' with n at or above 5").value == 3       # 6 8 7
    assert not _find(facts, "rows of table 'person' with n")
    other = Conditions(ranges=(NumberRange("n", low=5),), range_tables=("person",))
    assert _one(battery_facts(_two_n(), other, "count_share", ""), "2 rows of table 'person' with n at or above 5")
    unset = Conditions(ranges=(NumberRange("n", low=5),), range_tables=("",))
    assert _one(battery_facts(_two_n(), unset, "count_share", ""), "2 rows of table 'person' with n at or above 5")


def test_a_small_count_lists_its_rows_beside_the_table_and_the_codebook_row():
    fact = _one(battery_facts(small_set(), Conditions(labels=(RIGHT,)), "count_share", ""),
                "10 rows of table 'member' with grp = Right (code 2)")
    assert fact.refs[0] == RowRef("member", None, "grp = 2")
    assert RowRef("member", 2) in fact.refs and RowRef("member", 23) in fact.refs
    assert fact.refs[-1] == RowRef("codebook", 5)


def test_a_count_over_many_rows_keeps_the_table_ref_first_and_lists_no_rows():
    fact = _one(battery_facts(small_set(), Conditions(labels=(LEFT,)), "count_share", ""), "12 rows of table 'member'")
    assert fact.refs[0] == RowRef("member", None, "grp = 1")
    assert not [r for r in fact.refs if r.file == "member" and r.row is not None]
    assert fact.refs[-1] == RowRef("codebook", 4)


def test_the_two_ways_evidence_names_the_counted_table_first_and_the_parent_table_too():
    fact = _one(battery_facts(small_set(), UNIT_FLAG, "two_ways", ""), "Number of rows of table 'member'")
    assert fact.refs[0].file == "member" and fact.refs[0].row is None
    assert any(r.file == "event" and r.row is None and "kind" in r.field for r in fact.refs)
    assert any(r.file == "unit" and r.row is None and "flag_a" in r.field for r in fact.refs)


EST_CSV = ("ev_key,kind,grade,adjusted_alpha,web_based\n1,1,1,0.5,1\n2,1,2,0.25,0\n3,2,1,0.125,1\n4,1,1,1.0,0\n"
           "5,2,2,0.0625,0\n")
ALPHA = LabelPick("event", "kind", ("1",), "Alpha", RowRef("codebook", 2))
SPECIAL = LabelPick("event", "grade", ("2",), "Special")


def _est_set() -> TableSet:
    return TableSet({"event": Table.from_csv_text("event", EST_CSV)})


def test_a_label_the_summed_column_estimates_is_no_filter_of_the_sum():
    facts = battery_facts(_est_set(), Conditions(labels=(ALPHA,)), "sum", "", part="sum the adjusted alpha of alpha records")
    total = _one(facts, "Including the rows", "not a filter of this sum")
    assert total.value == 1.9375                                  # all five rows: 0.5+0.25+0.125+1+0.0625
    assert _one(facts, "Recorded rows with that label").value == 3        # kind 1: rows 1, 2, 4
    diff = _one(facts, "minus the 3 recorded rows")
    assert diff.value == -1.0625 and "(-1.06)" in diff.sentence
    assert not _find(facts, "Excluded rows")


def test_an_exclusion_is_a_filter_and_gives_the_excluded_rows_and_the_sum_plus_them():
    cond = Conditions(labels=(ALPHA,), excludes=(SPECIAL,))
    facts = battery_facts(_est_set(), cond, "sum", "", part="sum the adjusted alpha of alpha records")
    assert _one(facts, "Including the rows", "not a filter of this sum").value == 1.625    # rows 1, 3, 4 (grade != 2)
    assert _one(facts, "Recorded rows with that label").value == 2                          # kind 1 and grade != 2
    assert _one(facts, "minus the 2 recorded rows").value == -0.375
    assert _one(facts, "Excluded rows (the label 'Special')").value == 2                    # rows 2, 5
    assert _one(facts, "plus the 2 excluded").value == 3.625


def test_a_label_that_the_column_does_not_estimate_stays_a_filter_of_the_sum():
    facts = battery_facts(_est_set(), Conditions(labels=(SPECIAL,)), "sum", "", part="sum the adjusted alpha")
    assert _one(facts, "Including the rows").value == 0.3125                 # rows 2, 5
    assert not _find(facts, "Recorded rows") and not _find(facts, "not a filter")


def test_a_flag_gives_its_share_among_all_the_rows_of_the_table():
    facts = battery_facts(_est_set(), Conditions(flags=("web_based",)), "count_share", "")
    share = _one(facts, "Share of")
    assert share.value == 0.4 and "2 of 5" in share.sentence                # rows 1 and 3 of five


# ---- K3 (1.12.2026): one field one battery, shares per way, the order of the sum, a label and its negation ----


def test_labels_of_one_field_stay_a_battery_each_when_only_one_names_its_table():
    one = LabelPick("", "grp", ("1",), "Left")                 # after a choice the table of a pick may be unnamed
    facts = battery_facts(small_set(), Conditions(labels=(one, RIGHT)), "count_share", "")
    assert _one(facts, "12 rows of table 'member' with grp = Left (code 1)").value == 12
    assert _one(facts, "10 rows of table 'member' with grp = Right (code 2)").value == 10
    assert not _find(facts, "rows of table 'member' with grp = Left (code 1) and") and not _find(facts, " 0 rows")


def test_two_ways_gives_the_share_of_a_label_per_way_with_both_denominators():
    facts = battery_facts(small_set(), Conditions(labels=(RIGHT,)), "two_ways", "")
    short = _one(facts, "Share by ev_key of the rows of table 'unit'")
    # units linked to any member by ev_key: 15; with a Right member: 12; known (grp not 9): still 15 and 12
    assert short.value == 12 / 15 and "12 of 15" in short.sentence and "among those with a known 'grp'" in short.sentence
    long = _one(facts, "Share by ev_key + sub_no of the rows of table 'unit'")
    # by the long key only the 14 units that have a member count; 9 of them have a Right member
    assert long.value == 9 / 14 and "9 of 14" in long.sentence
    assert long.unit == "share" and long.topic == "share"
    distinct = _one(facts, "Share by ev_key of the distinct ev_key of table 'unit'")
    assert distinct.value == 7 / 10


def test_a_share_per_way_uses_the_other_conditions_as_the_group():
    cond = Conditions(labels=(RIGHT,), flags=("flag_a",), flag_tables=("event",))
    facts = battery_facts(small_set(), cond, "two_ways", "")
    # events flagged: 2 3 5 8; units of them by ev_key: 1 + 3 + 1 + 2 = 7; with a Right member (events 2, 3, 5, 8: all
    # have one): all 7
    share = _one(facts, "Share by ev_key of the rows of table 'unit' linked to Right")
    assert share.value == 7 / 7


SUM_CSV = "ev_key,kind,grade,adjusted_alpha\n1,1,1,0.5\n2,1,2,0.25\n3,2,1,0.125\n4,1,1,1\n5,2,2,0.0625\n"


def _sum_set() -> TableSet:
    return TableSet({"event": Table.from_csv_text("event", SUM_CSV)})


def test_the_sum_plus_the_excluded_rows_comes_first_when_the_part_says_plus():
    cond = Conditions(labels=(ALPHA,), excludes=(SPECIAL,))
    plain = battery_facts(_sum_set(), cond, "sum", "", part="sum the adjusted alpha of alpha records")
    asked = battery_facts(_sum_set(), cond, "sum", "", part="sum the adjusted alpha plus the excluded rows")
    assert "plus the excluded rows" not in plain[0].name
    assert "plus the excluded rows" in asked[0].name and asked[0].value == 1.625 + 2 - 0   # rows 1 3 4 = 1.625, 2 excluded
    assert sorted(f.sentence for f in asked) == sorted(f.sentence for f in plain)


def test_a_label_and_its_negation_on_one_field_never_both_apply():
    cond = Conditions(labels=(ALPHA,), excludes=(ALPHA,))
    facts = battery_facts(_sum_set(), cond, "count_share", "")
    assert _one(facts, "3 rows of table 'event' with kind = 1").value == 3          # rows 1 2 4
    assert not _find(facts, "!=") and not _find(facts, "not Alpha") and not _find(facts, "0 rows")


def test_a_label_and_the_exclusion_of_another_label_of_the_field_both_apply():
    other = LabelPick("event", "kind", ("2",), "Beta")
    facts = battery_facts(_sum_set(), Conditions(labels=(ALPHA,), excludes=(other,)), "count_share", "")
    assert _one(facts, "3 rows of table 'event'").value == 3


# ---- L-B (1.12.2026): a label the guide excludes from the sum, the recorded count of an estimated label, a flag of a child per label ----


def test_a_label_the_guide_excludes_is_no_filter_of_the_sum_and_its_rows_are_counted_apart():
    cond = Conditions(labels=(SPECIAL,))
    facts = battery_facts(_est_set(), cond, "sum", "Sum the adjusted values of the non-special rows.",
                          part="sum the adjusted alpha")
    assert _one(facts, "Including the rows", "grade != 2").value == 1.625          # rows 1 3 4
    assert not [f for f in facts if f.name.startswith("sum of") and f.value == 0.3125]       # never the sum filtered to Special
    assert _one(facts, "Excluded rows (the label 'Special')").value == 2                      # rows 2 and 5
    assert _one(facts, "plus the 2 excluded").value == 3.625


def test_a_guide_that_excludes_the_label_with_a_word_before_it_is_read_in_the_part_too_and_plus_comes_first():
    cond = Conditions(labels=(SPECIAL,))
    facts = battery_facts(_est_set(), cond, "sum", "", part="sum the adjusted alpha without special plus the special rows")
    assert "plus the excluded rows" in facts[0].name and facts[0].value == 3.625


def test_a_label_the_guide_does_not_exclude_stays_a_filter_of_the_sum():
    facts = battery_facts(_est_set(), Conditions(labels=(SPECIAL,)), "sum", "Sum the special rows, not the others.",
                          part="sum the adjusted alpha")
    assert _one(facts, "Including the rows").value == 0.3125
    assert not _find(facts, "Excluded rows")


def test_a_label_only_the_summed_column_and_the_text_name_gives_the_recorded_rows_and_the_difference():
    ts = TableSet({"event": Table.from_csv_text("event", EST_CSV)}, codes={("event", "kind"): {"1": "Alpha", "2": "Beta"}})
    facts = battery_facts(ts, Conditions(), "sum", "", part="the adjusted alpha and the recorded alpha rows")
    assert _one(facts, "Recorded rows with that label").value == 3                        # kind 1: rows 1 2 4
    assert _one(facts, "minus the 3 recorded rows").value == -1.0625                      # 1.9375 - 3
    assert [f.name.split(' ')[0] for f in facts[:4]] == ["sum", "sum", "number", "difference"]   # both sums, then the count, then the difference
    unnamed = battery_facts(ts, Conditions(), "sum", "", part="the adjusted values")
    assert not _find(unnamed, "Recorded rows")


_AREA_CSV = "ev_key,area\n1,1\n2,1\n3,2\n4,2\n5,2\n"
_RISK_CSV = "ev_key,risk\n1,1\n1,0\n2,0\n3,1\n3,1\n4,0\n5,0\n"


def test_two_labels_of_one_field_each_give_the_share_of_the_flag_of_a_child_table_among_their_rows():
    ts = TableSet({"area_t": Table.from_csv_text("area_t", _AREA_CSV), "risk_t": Table.from_csv_text("risk_t", _RISK_CSV)},
                  codes={("area_t", "area"): {"1": "North", "2": "South"}})
    cond = Conditions(labels=(LabelPick("area_t", "area", ("1",), "North"), LabelPick("area_t", "area", ("2",), "South")),
                      flags=("risk",), flag_tables=("risk_t",))
    facts = battery_facts(ts, cond, "count_share", "")
    north = _one(facts, "(risk of the linked 'risk_t' rows)", "area = North")
    south = _one(facts, "(risk of the linked 'risk_t' rows)", "area = South")
    assert north.value == 1 / 2 and "1 of 2" in north.sentence              # events 1 and 2, only 1 has a flagged row
    assert south.value == 1 / 3 and "1 of 3" in south.sentence              # events 3, 4 and 5, only 3
    assert "among rows with a known 'risk'" in north.sentence
