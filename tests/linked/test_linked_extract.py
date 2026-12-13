"""Conditions found in a part of a question (F03 battery, B1, 30.11.2026): synthetic tables and hand-written texts,
generic invented names; nothing here is taken from a real question."""

from datetime import date, time

import pytest

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.codebook import codebook_from_rows
from genai_skopje.linked.conditions import Conditions, LabelPick
from genai_skopje.linked.dates import DateConvention, Window
from genai_skopje.linked.extract import ExtractSettings, extract_conditions
from genai_skopje.linked.table import Table, TableSet
from tablefixtures import small_set

ROWS = {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["event", "kind", "1", "Alpha"]),
    (3, ["event", "kind", "2", "Beta"]),
    (4, ["event", "kind", "3", "Gamma"]),
    (5, ["event", "kind", "5", "Gamma ray"]),
    (6, ["event", "kind", "9", "Unknown"]),
    (7, ["member", "grp", "1", "Left"]),
    (8, ["member", "grp", "2", "Right"]),
    (9, ["ghost", "tier", "1", "Platinum"]),
    (10, ["site", "zone", "1", "North side"]),
    (11, ["site", "zone", "2", "North area"]),
    (12, ["", "shape", "1", "Round"]),
]}
BOOK = codebook_from_rows("codes", ROWS)
SITE = Table.from_csv_text("site", "id,zone,weekday,size\n1,1,mon,3\n2,2,tue,4\n")
SHAPES = Table.from_csv_text("shape_a", "id,shape\n1,1\n")
SHAPES_B = Table.from_csv_text("shape_b", "id,shape\n1,2\n")


def coded_set() -> TableSet:
    """small_set with every age a code of its own (a coded column, no measurement): no range names it."""
    base = small_set()
    codes = dict(base.codes)
    codes[("member", "age")] = {c: f"band {c}" for c in set(base.tables["member"].canon("age") or ()) - {""}}
    return TableSet(base.tables, codes, base.missing)


def ts_all() -> TableSet:
    base = coded_set()
    tables = dict(base.tables)
    tables["site"] = SITE
    return TableSet(tables, base.codes, base.missing)


def run(part, context="", guide="", ts=None, convention=None, settings=ExtractSettings()):
    return extract_conditions(part, context, guide, BOOK, ts or coded_set(), convention, settings)


# ---- labels

def test_one_label_whole_in_the_part_is_a_pick_with_codes_table_and_codebook_row():
    cond = run("How many events of kind Alpha are there?")
    assert cond.labels == (LabelPick("event", "kind", ("1",), "Alpha", RowRef("codes:codes", 2, "")),)
    assert cond.ambiguous == () and cond.sources == ("part",)


def test_two_labels_of_one_field_named_whole_are_two_picks():
    cond = run("Compare events of kind Alpha with events of kind Beta")
    assert [(p.label, p.codes) for p in cond.labels] == [("Alpha", ("1",)), ("Beta", ("2",))]
    assert cond.ambiguous == ()


def test_a_label_inside_a_longer_picked_label_is_dropped():
    cond = run("events of kind gamma ray")
    assert [(p.label, p.codes) for p in cond.labels] == [("Gamma ray", ("5",))]
    assert [p.label for p in run("events of kind gamma").labels] == ["Gamma"]


def test_a_field_no_table_has_gives_nothing():
    assert run("a Platinum event").empty()


def test_a_label_of_every_table_gets_an_empty_table_when_two_tables_have_the_field():
    cond = run("round things", ts=TableSet({"shape_a": SHAPES, "shape_b": SHAPES_B}))
    assert cond.labels == (LabelPick("", "shape", ("1",), "Round", RowRef("codes:codes", 12, "")),)
    one = run("round things", ts=TableSet({"shape_a": SHAPES}))
    assert one.labels[0].table == "shape_a"


def test_equally_good_scattered_candidates_of_one_field_are_ambiguous_not_picked():
    cond = run("the side and the area of the north", ts=ts_all())
    assert cond.labels == ()
    assert len(cond.ambiguous) == 1
    assert sorted(p.label for p in cond.ambiguous[0]) == ["North area", "North side"]
    assert cond.empty()


def test_one_better_scattered_candidate_is_picked():
    cond = run("the side of the north", ts=ts_all())
    assert [p.label for p in cond.labels] == ["North side"] and cond.ambiguous == ()


def test_context_gives_a_label_for_a_field_the_part_does_not_name_and_never_overrides():
    cond = run("how many members", context="the Right group, kind Alpha")
    assert sorted(p.label for p in cond.labels) == ["Alpha", "Right"]
    assert cond.sources == ("context", "context")
    both = run("kind Beta", context="kind Alpha")
    assert [p.label for p in both.labels] == ["Beta"] and both.sources == ("part",)


# ---- flags

def test_a_zero_one_column_named_in_the_part_is_a_flag_once_for_every_table():
    cond = run("events where flag_a is set")
    assert cond.flags == ("flag_a",) and cond.sources == ("part",)
    assert run("events where flag a is set").flags == ("flag_a",)


def test_a_column_that_is_not_zero_one_or_not_named_whole_is_no_flag():
    assert run("the kind of the events").flags == ()
    assert run("events with a flag").flags == ()
    assert run("the probability prob").flags == ()


# ---- ranges

R = {
    "members under 5": (None, 5, None, False),
    "members below 5": (None, 5, None, False),
    "fewer than 5 members": (None, 5, None, False),
    "members over 5": (5, None, False, None),
    "more than 5 members": (5, None, False, None),
    "5 or more members": (5, None, True, None),
    "at least 5 members": (5, None, True, None),
    "at most 5 members": (None, 5, None, True),
    "5 or less members": (None, 5, None, True),
    "up to and including 7 members": (None, 7, None, True),
    "between 5 and 10 members": (5, 10, True, True),
    "between 5 and 10 members, exclusive": (5, 10, False, False),
    "from 5 to 10 members": (5, 10, True, True),
    "5-10 members": (5, 10, True, True),
    "5 to 10 members": (5, 10, True, True),
    "members under 5 inclusive": (None, 5, None, True),
    "members over 5 included": (5, None, True, None),
    "members above 0.5": (0.5, None, False, None),
}


@pytest.mark.parametrize("text", list(R))
def test_range_patterns(text):
    cond = run(text)
    assert len(cond.ranges) == 1
    r = cond.ranges[0]
    low, high, low_in, high_in = R[text]
    assert (r.low, r.high) == (low, high)
    if low is not None:
        assert r.low_inclusive is low_in
    if high is not None:
        assert r.high_inclusive is high_in
    # "above 0.5": the one numeric column no key, flag or code (prob, 0..1) reaches the bound; the others reach none.
    assert r.column == ("prob" if text == "members above 0.5" else "") and cond.sources == ("part",)


def test_the_column_is_the_numeric_column_named_near_the_number():
    r = run("members whose age is under 5").ranges[0]
    assert (r.column, r.high) == ("age", 5)
    assert run("prob below 0.5").ranges[0].column == "prob"
    assert run("older than 12 in age").ranges[0].column == "age"
    assert run("under 5 and a very long wait before the word age comes much later").ranges[0].column == ""


def test_a_flag_is_never_the_column_of_a_range():
    assert run("flag_a under 5").ranges[0].column == ""


def test_a_range_with_low_above_high_is_dropped_and_dates_and_times_are_no_ranges():
    assert run("between 10 and 5").ranges == ()
    assert run("on 2031-03-04").ranges == ()
    assert run("between 07:00 and 09:00").ranges == ()
    assert run("between 7am and 9am").ranges == ()


def test_a_range_with_low_above_high_is_dropped_and_dates_and_times_are_no_ranges():
    assert run("between 10 and 5").ranges == ()
    assert run("on 2031-03-04").ranges == ()
    assert run("between 07:00 and 09:00").ranges == ()
    assert run("between 7am and 9am").ranges == ()
    cond = run("at 07:30 over 5")
    assert [(r.low, r.high) for r in cond.ranges] == [(5, None)] and cond.windows == ()


def test_a_column_named_like_a_word_of_the_range_is_not_its_column():
    ts = TableSet({"t": Table.from_csv_text("t", "over,odd_size,_\n1,2,3\n")})
    assert run("odd size over 5", ts=ts).ranges[0].column == "odd_size"
    assert run("members over 5", ts=ts).ranges[0].column == ""


def test_two_ranges_in_one_part():
    cond = run("members under 5 and over 60")
    assert [(r.low, r.high) for r in cond.ranges] == [(None, 5), (60, None)]


def test_range_text_keeps_the_words_found():
    assert "under 5" in run("members under 5").ranges[0].text


# ---- dates, windows, weekdays

def test_iso_date_and_convention_dates():
    assert run("events on 2031-03-04").dates == (date(2031, 3, 4),)
    assert run("events on 07/09/2029", convention=DateConvention.DMY).dates == (date(2029, 9, 7),)
    assert run("events on 07/09/2029", convention=DateConvention.MDY).dates == (date(2029, 7, 9),)
    assert run("events on 07/09/2029").dates == ()
    assert run("events on 25/03/2031").dates == (date(2031, 3, 25),)


def test_an_invalid_date_is_left_out():
    assert run("on 2031-13-45").dates == ()


@pytest.mark.parametrize("text,start,end", [
    ("between 07:00 and 09:00", time(7), time(9)),
    ("from 7:30 to 9:15", time(7, 30), time(9, 15)),
    ("07:00-09:00", time(7), time(9)),
    ("7am-9am", time(7), time(9)),
    ("from 7 to 9 am", time(7), time(9)),
    ("from 4 to 6 pm", time(16), time(18)),
    ("between 11 and 1 pm", time(11), time(13)),
    ("10pm to 2am", time(22), time(2)),
    ("from 12 am to 1 am", time(0), time(1)),
])
def test_windows_of_the_day(text, start, end):
    cond = run("events " + text)
    assert cond.windows == (Window(start, end),)
    assert cond.ranges == ()


def test_a_missing_meridiem_follows_the_other_end_and_minutes_are_checked():
    assert run("between 11am and 1").windows == (Window(time(11), time(13)),)
    assert run("from 7:75 to 9:00").windows == ()


def test_a_label_of_a_field_no_table_has_gives_nothing_even_for_an_entry_of_every_table():
    assert run("round things").empty()


def test_an_hour_that_does_not_exist_is_no_window():
    assert run("from 25:00 to 26:00").windows == ()
    assert run("from 7 to 13 am").windows == ()


def test_weekdays_by_name_and_by_group_word():
    assert run("on Monday and friday").weekdays == frozenset({0, 4})
    assert run("on weekdays").weekdays == frozenset({0, 1, 2, 3, 4})
    assert run("at the weekend").weekdays == frozenset({5, 6})
    assert run("on Saturday and on weekdays").weekdays == frozenset({0, 1, 2, 3, 4, 5})


def test_the_word_weekday_is_no_condition_when_a_column_is_named_so():
    assert run("rows whose weekday differs", ts=ts_all()).weekdays == frozenset()
    assert run("on Monday", ts=ts_all()).weekdays == frozenset({0})


def test_sources_follow_the_order_labels_flags_ranges_dates_windows_weekdays():
    cond = run("kind Alpha, flag_a, under 5 on 2031-03-04 from 7 to 9 am on weekdays")
    assert (len(cond.labels), len(cond.flags), len(cond.ranges), len(cond.dates), len(cond.windows)) == (1, 1, 1, 1, 1)
    assert cond.weekdays and cond.sources == ("part",) * 6


def test_context_fills_a_kind_of_condition_the_part_lacks():
    cond = run("how many events", context="on weekdays from 7 to 9 am, flag_a")
    assert cond.weekdays == frozenset({0, 1, 2, 3, 4}) and cond.windows == (Window(time(7), time(9)),)
    assert cond.flags == ("flag_a",) and cond.sources == ("context",) * 3
    own = run("how many on Monday", context="on weekdays")
    assert own.weekdays == frozenset({0}) and own.sources == ("part",)


# ---- the guide

GUIDE = ("The peak period is defined as 07:00-09:00 on weekdays. The quiet stretch runs 10:00-11:00. "
         "Minors means age under 18. Kind codes are listed below.")


def test_the_guide_defines_windows_weekdays_and_ranges_for_words_of_the_part():
    cond = run("events in the peak period", guide=GUIDE)
    assert cond.windows == (Window(time(7), time(9)),)
    assert cond.weekdays == frozenset({0, 1, 2, 3, 4})
    assert cond.sources == ("guide", "guide")


def test_only_sentences_with_a_content_word_of_the_part_count():
    cond = run("how many minors", guide=GUIDE)
    assert [(r.column, r.high) for r in cond.ranges] == [("age", 18)]
    assert cond.windows == () and cond.sources == ("guide",)


def test_a_definition_without_a_word_of_the_part_is_not_used():
    assert run("how many members", guide=GUIDE).empty()


def test_what_the_part_gives_is_not_replaced_by_the_guide():
    cond = run("events in the peak period from 6 to 7 am", guide=GUIDE)
    assert cond.windows == (Window(time(6), time(7)),)
    assert cond.weekdays == frozenset({0, 1, 2, 3, 4}) and cond.sources == ("part", "guide")


def test_the_guide_gives_neither_dates_nor_labels_nor_flags():
    cond = run("peak period kind alpha", guide="The peak period is defined as 2031-03-04 and flag_a and Beta.")
    assert cond.dates == () and cond.flags == () and [p.label for p in cond.labels] == ["Alpha"]


def test_empty_inputs_give_empty_conditions():
    assert run("") == Conditions()
    assert extract_conditions("   ", "", "", BOOK, TableSet({}), None) == Conditions()
    assert run("no condition here at all", guide="", context="").empty()


def test_the_settings_hold_the_words():
    custom = ExtractSettings(below_words=("beneath",))
    assert run("members beneath 5", settings=custom).ranges[0].high == 5
    assert run("members under 5", settings=custom).ranges == ()


def test_an_empty_word_list_switches_its_pattern_off():
    off = ExtractSettings(below_words=(), above_words=(), at_least_words=(), at_most_words=(), at_least_after=(),
                          at_most_after=(), between_words=(), from_words=())
    assert run("under 5, over 5, at least 5, at most 5, 5 or more, 5 or less, between 5 and 10", settings=off)         .ranges == ()
    assert [(r.low, r.high) for r in run("5-10", settings=off).ranges] == [(5, 10)]


# ---- review 5: one column per condition (E2, E3, E6, E8)

ROWS5 = {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["event", "kind", "1", "Alpha"]),
    (3, ["event", "kind", "9", "Unknown"]),
    (4, ["event", "kind", "3", "Other"]),
    (5, ["person", "sex", "1", "Male"]),
    (6, ["person", "sex", "2", "Female"]),
    (7, ["person", "sex", "9", "Unknown"]),
    (8, ["vehicle", "driver_sex", "1", "Male"]),
    (9, ["vehicle", "driver_sex", "2", "Female"]),
    (10, ["vehicle", "driver_sex", "9", "Unknown"]),
    (11, ["person", "helmet", "1", "Yes"]),
    (12, ["person", "helmet", "2", "No"]),
]}
BOOK5 = codebook_from_rows("codes", ROWS5)
EVENT5 = Table.from_csv_text("event", "ev_key,kind,flag_x\n1,1,0\n2,9,1\n3,3,1\n")
PERSON5 = Table.from_csv_text(
    "person", "ev_key,sub_no,sex,age,helmet,flag_x\n1,1,2,30,1,0\n1,2,1,8,2,1\n")
VEHICLE5 = Table.from_csv_text("vehicle", "ev_key,sub_no,driver_sex\n1,1,1\n2,1,2\n")
CODES5 = {("event", "kind"): {"1": "Alpha", "9": "Unknown", "3": "Other"},
          ("person", "sex"): {"1": "Male", "2": "Female", "9": "Unknown"},
          ("vehicle", "driver_sex"): {"1": "Male", "2": "Female", "9": "Unknown"},
          ("person", "helmet"): {"1": "Yes", "2": "No"}}
MISSING5 = {("event", "kind"): frozenset({"9"}), ("person", "sex"): frozenset({"9"}),
            ("vehicle", "driver_sex"): frozenset({"9"})}


def ts5() -> TableSet:
    return TableSet({"event": EVENT5, "person": PERSON5, "vehicle": VEHICLE5}, CODES5, MISSING5)


def run5(part, context="", guide="", ts=None, settings=ExtractSettings()):
    return extract_conditions(part, context, guide, BOOK5, ts or ts5(), None, settings)


def where(cond):
    return [(p.table, p.field, p.codes) for p in cond.labels]


def test_a_label_of_several_fields_is_one_pick_of_the_table_the_part_names():
    cond = run5("How many female persons were in events?")
    assert where(cond) == [("person", "sex", ("2",))] and cond.ambiguous == ()


def test_a_label_of_several_fields_goes_to_the_field_whose_name_is_near_it():
    cond = run5("How many female drivers were involved?")
    assert where(cond) == [("vehicle", "driver_sex", ("2",))]
    near = run5("How many persons in events with a female driver?")
    assert where(near) == [("vehicle", "driver_sex", ("2",))]


def test_a_label_of_several_fields_with_nothing_to_tell_them_apart_is_an_ambiguous_group_never_joined():
    cond = run5("How many female?")
    assert cond.labels == () and len(cond.ambiguous) == 1
    group = cond.ambiguous[0]
    assert sorted((p.table, p.field, p.label) for p in group) == [
        ("person", "sex", "Female"), ("vehicle", "driver_sex", "Female")]
    assert cond.empty()


def test_the_group_holds_at_most_the_settings_number_of_candidates():
    assert len(run5("How many female?", settings=ExtractSettings(max_ambiguous=1)).ambiguous[0]) == 1


def test_a_no_data_label_is_picked_only_next_to_the_name_of_its_field():
    assert where(run5("How many persons with unknown sex?")) == [("person", "sex", ("9",))]
    assert run5("How many persons with unknown age?").labels == ()
    assert run5("How many persons were unknown to the police?").labels == ()


def test_common_words_that_are_labels_are_picked_only_next_to_the_name_of_their_field():
    assert where(run5("How many female persons have no age recorded?")) == [("person", "sex", ("2",))]
    assert run5("Are there other events?").labels == ()
    assert where(run5("How many Alpha events, yes or no?")) == [("event", "kind", ("1",))]
    assert where(run5("How many events of other kind?")) == [("event", "kind", ("3",))]
    assert where(run5("persons by helmet: yes")) == [("person", "helmet", ("1",))]


def test_a_label_the_codebook_marks_missing_is_a_no_data_label_even_when_the_word_list_is_empty():
    custom = ExtractSettings(common_labels=())
    assert where(run5("How many events of unknown kind?", settings=custom)) == [("event", "kind", ("9",))]
    assert run5("How many unknown things?", settings=custom).labels == ()


def test_the_context_label_follows_the_same_rules_and_a_resolved_label_is_not_added_again():
    cond = run5("How many persons?", context="The campaign targets female drivers.")
    assert where(cond) == [("vehicle", "driver_sex", ("2",))] and cond.sources == ("context",)
    both = run5("How many female persons?", context="female drivers")
    assert where(both) == [("person", "sex", ("2",))]


def test_a_flag_in_two_tables_keeps_the_table_the_part_names():
    cond = run5("events where flag_x is set")
    assert cond.flags == ("flag_x",) and cond.flag_tables == ("event",)
    assert run5("persons where flag_x is set").flag_tables == ("person",)
    assert run5("where flag_x is set").flag_tables == ("",)
    assert run5("events and persons where flag_x is set").flag_tables == ("",)


def test_a_label_of_one_field_in_two_tables_keeps_the_table_the_part_names():
    shapes = TableSet({"shape_a": SHAPES, "shape_b": SHAPES_B})
    assert run("round things in shape_b", ts=shapes).labels[0].table == "shape_b"
    assert run("round things", ts=shapes).labels[0].table == ""


# ---- the guide: definitions only; ranges that cannot be tied are dropped

def test_a_guide_sentence_without_a_definition_word_is_not_used():
    guide = "Each minors record has a window 07:00-09:00. Minors means age under 18."
    cond = run("how many minors", guide=guide)
    assert cond.windows == () and [(r.column, r.high) for r in cond.ranges] == [("age", 18)]


def test_a_guide_sentence_needs_a_content_word_of_the_part_that_is_no_table_or_column_name():
    guide = "A member is the period 07:00-09:00. The peak is the period 10:00-11:00."
    assert run("how many members", guide=guide).windows == ()
    assert run("events at the peak", guide=guide).windows == (Window(time(10), time(11)),)
    assert run("events at the age", guide="The age means the period 10:00-11:00.").windows == ()


def test_a_range_of_the_guide_or_the_context_that_cannot_be_tied_to_a_column_is_dropped():
    assert run("how many minors", guide="Minors means from 0 to 17.").ranges == ()
    assert run("how many events", context="Events are recorded from 1 to 6 for each region.").ranges == ()
    assert run("how many events", context="Persons under 18 by age.").ranges[0].column == "age"


def test_a_range_written_in_the_part_stays_even_when_it_is_tied_to_no_column():
    cond = run("how many events from 1 to 6")
    assert [(r.column, r.low, r.high) for r in cond.ranges] == [("", 1, 6)]


def test_a_range_of_two_years_is_a_date_span_not_a_numeric_range():
    cond = run("how many events between 2023 and 2024")
    assert cond.ranges == () and cond.year_spans == ((2023, 2024),) and cond.sources == ()
    assert run("how many events from 2019 to 2023").year_spans == ((2019, 2023),)
    assert run("how many events from 1899 to 2023").ranges[0].column == ""
    assert run("how many events from 1899 to 2023").year_spans == ()
    assert run("events from 1000 to 1005").year_spans == ()


def test_a_range_of_years_with_a_numeric_column_named_next_to_it_stays_a_range():
    ts = TableSet({"t": Table.from_csv_text("t", "built,x\n2001,1\n2010,2\n")})
    cond = run("built between 2000 and 2005", ts=ts)
    assert [(r.column, r.low, r.high) for r in cond.ranges] == [("built", 2000, 2005)] and cond.year_spans == ()


def test_a_year_span_of_the_context_or_the_guide_is_dropped():
    cond = run("how many events", context="The data covers 2015 to 2020.", guide="Years means from 2015 to 2020.")
    assert cond.ranges == () and cond.year_spans == ()


# ---- weekday phrases

@pytest.mark.parametrize("text,days", [
    ("events on weekdays", {0, 1, 2, 3, 4}),
    ("events on a weekday", {0, 1, 2, 3, 4}),
    ("events during weekdays", {0, 1, 2, 3, 4}),
    ("events, weekdays only", {0, 1, 2, 3, 4}),
    ("events on weekends", {5, 6}),
    ("events at weekends", {5, 6}),
    ("events on the weekend", {5, 6}),
    ("events on weekdays between 7 and 9 am", {0, 1, 2, 3, 4}),
    ("events on weekday from 7 to 9 am", {0, 1, 2, 3, 4}),
])
def test_a_clear_weekday_phrase_gives_a_weekday_set(text, days):
    assert run(text).weekdays == frozenset(days)


@pytest.mark.parametrize("text", [
    "On which weekday did most Alpha events happen?",
    "How many events happened? Explain why weekday traffic matters.",
    "the day of the week with most events",
    "the number of weekends in the year",
])
def test_a_word_that_only_mentions_weekdays_is_no_weekday_filter(text):
    assert run(text).weekdays == frozenset()


# ---- numeric columns by hint words

def test_a_hint_word_ties_a_range_to_the_age_column():
    assert run5("How many persons aged under 18?").ranges[0].column == "age"
    assert run5("persons under 18 years old").ranges[0].column == "age"
    assert run5("persons older than 65").ranges[0].column == "age"


def test_a_hint_that_fits_several_columns_or_none_ties_nothing():
    two = TableSet({"t": Table.from_csv_text("t", "page_age,driver_age\n5,7\n")})
    assert run("persons aged under 18", ts=two).ranges[0].column == ""
    none = TableSet({"t": Table.from_csv_text("t", "x\n5\n")})
    assert run("persons aged under 18", ts=none).ranges[0].column == ""
    far = run5("under 100 and then a long text with many many words before we say years old")
    assert far.ranges[0].column == ""


def test_a_range_without_hint_words_stays_untied_and_from_7_to_9_without_meridiem_stays_a_range():
    assert run5("events under 100").ranges[0].column == ""
    assert run5("events from 7 to 9").ranges[0].column == ""


def test_fields_that_are_both_named_near_the_label_stay_an_ambiguous_group_unless_a_table_is_named():
    both = run5("female sex driver")
    assert both.labels == () and sorted(p.field for p in both.ambiguous[0]) == ["driver_sex", "sex"]
    assert where(run5("female persons sex driver")) == [("person", "sex", ("2",))]


def test_the_name_of_the_field_may_come_before_or_after_the_label():
    assert where(run5("the driver is female")) == [("vehicle", "driver_sex", ("2",))]
    assert where(run5("female driver")) == [("vehicle", "driver_sex", ("2",))]
    assert run5("the driver of a very long chain of words that ends with a female persons").ambiguous == ()


def test_a_label_matched_by_some_of_its_words_in_two_fields_goes_by_the_field_name():
    book = codebook_from_rows("codes", {"codes": [
        (1, ["Table", "Field", "Code", "Label"]),
        (2, ["person", "sex", "2", "Female adult"]), (3, ["vehicle", "driver_sex", "2", "Female adult"])]})
    cond = extract_conditions("an adult driver, a female", "", "", book, ts5(), None)
    assert where(cond) == [("vehicle", "driver_sex", ("2",))]


# ---- H-A: what the planner read in the answers (1.12.2026)

def _book(*rows):
    return codebook_from_rows("c", {"c": [(1, ["Table", "Field", "Code", "Label"])]
                                         + [(i + 2, list(row)) for i, row in enumerate(rows)]})


def _picks(cond):
    return [(p.field, p.codes, p.label) for p in cond.labels]


def test_the_label_that_holds_the_same_words_wins_over_an_other_label():
    book = _book(("t", "kind", "1", "Other"), ("t", "kind", "2", "Vehicle, other"), ("t", "kind", "3", "Bus"))
    ts = TableSet({"t": Table.from_csv_text("t", "kind\n1\n2\n3\n")})
    cond = extract_conditions("rows of kind other vehicle", "", "", book, ts, None)
    assert _picks(cond) == [("kind", ("2",), "Vehicle, other")] and cond.ambiguous == ()
    # "Other" alone is still picked when nothing holds more of its words (the field named next to it).
    assert _picks(extract_conditions("rows of kind other", "", "", book, ts, None)) == [("kind", ("1",), "Other")]


def test_guard_the_label_that_covers_most_words_of_the_phrase_wins_over_a_shorter_one():
    book = _book(("t", "kind", "1", "Alpha Beta Gamma"), ("t", "kind", "2", "Other Alpha"))
    ts = TableSet({"t": Table.from_csv_text("t", "kind\n1\n2\n")})
    assert _picks(extract_conditions("kind alpha beta gamma rows", "", "", book, ts, None)) == [
        ("kind", ("1",), "Alpha Beta Gamma")]
    both = _book(("t", "kind", "1", "Alpha Beta"), ("t", "kind", "2", "Alpha Beta or Gamma"))
    assert _picks(extract_conditions("kind alpha beta rows", "", "", both, ts, None)) == [("kind", ("1",), "Alpha Beta")]
    assert _picks(extract_conditions("kind alpha beta gamma rows", "", "", both, ts, None)) == [
        ("kind", ("2",), "Alpha Beta or Gamma")]


# an age threshold tied to the age column of the table the part names

AGE_SET = TableSet({"person": Table.from_csv_text("person", "id,driver_age\n1,30\n2,0\n"),
                    "vehicle": Table.from_csv_text("vehicle", "id,vehicle_age\n1,4\n2,19\n")})


def test_an_age_threshold_goes_to_the_age_column_of_the_table_the_part_names():
    cond = run("persons aged under 18", ts=AGE_SET)
    assert [(r.column, r.high) for r in cond.ranges] == [("driver_age", 18)] and cond.range_tables == ("person",)
    cond = run("vehicles aged under 18", ts=AGE_SET)
    assert [r.column for r in cond.ranges] == ["vehicle_age"] and cond.range_tables == ("vehicle",)
    # No table named: two age columns reach 18, nothing to choose with: tied to no column, both offered.
    cond = run("aged under 18", ts=AGE_SET)
    assert cond.ranges[0].column == "" and cond.range_choices == ((("person", "driver_age"), ("vehicle", "vehicle_age")),)


def test_an_age_word_of_the_settings_ties_a_column_named_by_it():
    ts = TableSet({"p": Table.from_csv_text("p", "id,yrs\n1,5\n")})
    assert run("persons aged under 18", ts=ts).ranges[0].column == "yrs"
    plain = ExtractSettings(hint_aliases=())
    assert run("persons aged under 18", ts=ts, settings=plain).ranges[0].column == ""


# a flag named in the text

FLAG_SET = TableSet({"event": Table.from_csv_text(
    "event", "ev_key,kind,is_urban,hit_run,road_hit,wet\n1,1,1,0,1,0\n2,2,0,1,0,1\n"),
    "unit": Table.from_csv_text("unit", "ev_key,wet\n1,0\n1,1\n")})


@pytest.mark.parametrize("text, flag", [
    ("events marked as urban", "is_urban"),
    ("events flagged as an urban one", "is_urban"),
    ("events with the urban flag", "is_urban"),
    ("the urban flag set", "is_urban"),
    ("events where urban is true", "is_urban"),
    ("events flagged as run", "hit_run"),
])
def test_a_flag_named_in_the_text_is_the_zero_one_column_with_a_word_of_its_phrase(text, flag):
    cond = run(text, ts=FLAG_SET)
    assert cond.flags == (flag,)


def test_a_flag_phrase_without_one_clear_column_gives_no_flag():
    assert run("events marked as pending", ts=FLAG_SET).flags == ()
    assert run("events marked as hit", ts=FLAG_SET).flags == ()  # hit_run and road_hit tie
    assert run("events marked as kind", ts=FLAG_SET).flags == ()  # kind is not a 0/1 column
    assert run("events with a flag", ts=FLAG_SET).flags == ()


def test_a_named_flag_keeps_the_table_the_part_names():
    cond = run("units marked as wet", ts=FLAG_SET)
    assert cond.flags == ("wet",) and cond.flag_tables == ("unit",)
    assert run("events marked as wet", ts=FLAG_SET).flag_tables == ("event",)
    assert run("marked as wet", ts=FLAG_SET).flag_tables == ("",)


# an explicit "<field> <value>"

@pytest.mark.parametrize("text", ["how many rows have kind = 3", "rows where kind is 3", "rows of kind of 3",
                                  "rows with kind value 3", "rows with the kind code 3", "kind: 03"])
def test_an_explicit_field_value_is_a_pick_of_that_code_with_the_codebook_label(text):
    cond = run(text, ts=ts_all())
    assert cond.labels == (LabelPick("event", "kind", ("3",), "Gamma", None),)
    assert cond.sources == ("part",)


def test_an_explicit_value_that_is_not_in_the_column_or_is_a_range_or_a_flag_is_no_pick():
    assert run("rows with kind = 4", ts=ts_all()).labels == ()
    assert run("rows with kind of 1 to 3", ts=ts_all()).labels == ()
    assert run("rows with flag_a = 1", ts=ts_all()).labels == ()
    assert run("rows of kind 3", ts=ts_all()).labels == ()  # no connector word


def test_an_explicit_value_without_a_codebook_label_keeps_the_raw_value_and_a_label_wins_for_its_field():
    ts = TableSet({"t": Table.from_csv_text("t", "zone,x\nN7,1\nS2,2\n")})
    cond = run("rows with zone = N7", ts=ts)
    assert cond.labels == (LabelPick("t", "zone", ("N7",), "N7", None),)
    named = run("rows of kind Alpha with kind = 3", ts=ts_all())
    assert [(p.codes, p.label) for p in named.labels] == [(("1",), "Alpha")]


# negated labels

@pytest.mark.parametrize("text", [
    "events of kind other than Alpha", "events of kind excluding Alpha", "events of kind except Alpha",
    "events of kind not Alpha", "events of kind only non-Alpha", "events of kind non Alpha"])
def test_a_negated_label_is_an_exclude_never_a_pick(text):
    cond = run(text)
    assert [(p.field, p.codes, p.label) for p in cond.excludes] == [("kind", ("1",), "Alpha")]
    assert cond.labels == () and not cond.empty()


def test_a_label_next_to_a_negated_one_stays_a_pick_and_the_phrase_ends_at_a_stop_word():
    cond = run("events of kind Beta excluding Gamma on weekdays")
    assert _picks(cond) == [("kind", ("2",), "Beta")]
    assert [p.label for p in cond.excludes] == ["Gamma"] and cond.weekdays == frozenset({0, 1, 2, 3, 4})


def test_a_marker_that_is_a_word_of_a_whole_label_is_no_negation():
    book = _book(("event", "kind", "1", "Alpha"), ("event", "kind", "7", "Not alpha"))
    cond = extract_conditions("rows of kind not alpha", "", "", book, small_set(), None)
    assert _picks(cond) == [("kind", ("7",), "Not alpha")] and cond.excludes == ()
    assert run("events that were not recorded").excludes == ()


def test_a_guide_definition_can_exclude_a_label_and_the_part_wins_over_it():
    guide = "Minors means only non-Alpha injuries. Nothing else is said about the labels."
    cond = run("how many minors", guide=guide)
    assert [p.label for p in cond.excludes] == ["Alpha"] and cond.labels == ()
    own = run("how many minors, not Beta", guide=guide)
    assert [p.label for p in own.excludes] == ["Beta"]
    assert run("how many members", guide=guide).excludes == ()


def test_extraction_over_a_long_guide_is_fast():
    import time as clock
    filler = "The item {} means a thing that is counted when the record says so and nothing else. "
    guide = "".join(filler.format(i) for i in range(600))
    assert len(guide) > 50_000
    started = clock.perf_counter()
    cond = run("how many items, not Alpha", guide=guide, ts=ts_all())
    assert clock.perf_counter() - started < 0.3
    assert [p.label for p in cond.excludes] == ["Alpha"]


# ---- text written without spaces, dashes, weekday ranges, ranges with no named column, record ids

SIZE = TableSet({"shop": Table.from_csv_text("shop", "shop_id,size,opened\n1,3,x\n2,9,y\n")})


def test_a_guide_written_without_spaces_is_read_with_the_numbers_apart():
    assert [(r.column, r.low, r.high) for r in run("size3-7", ts=SIZE).ranges] == [("size", 3, 7)]
    assert [(r.column, r.low, r.high) for r in run("size 3–7", ts=SIZE).ranges] == [("size", 3, 7)]
    assert run("opened from07:30 to 09:00").windows == (Window(time(7, 30), time(9, 0)),)
    assert run("rows from9am—1pm").windows == (Window(time(9), time(13)),)


def test_a_code_with_a_letter_and_a_digit_is_not_split_in_an_explicit_value():
    ts = TableSet({"t": Table.from_csv_text("t", "zone,x\nN7,1\nS2,2\n")})
    assert run("rows with zone = N7", ts=ts).labels[0].codes == ("N7",)


@pytest.mark.parametrize("text", ["on Monday–Friday", "Monday to Friday", "Mon-Fri", "Monday through Friday"])
def test_weekday_ranges_are_the_whole_set(text):
    assert run(text).weekdays == frozenset({0, 1, 2, 3, 4})


def test_a_weekday_range_may_wrap_and_a_single_day_or_a_list_is_unchanged():
    assert run("Friday to Monday").weekdays == frozenset({4, 5, 6, 0})
    assert run("on Monday and Friday").weekdays == frozenset({0, 4})
    assert run("on Saturday").weekdays == frozenset({5})


def test_under_with_a_hyphen_is_a_range():
    cond = run("members under-5")
    assert [(r.low, r.high, r.high_inclusive) for r in cond.ranges] == [(None, 5, False)]
    assert run("over-60").ranges[0].low == 60


RANGE_SET = TableSet({
    "shop": Table.from_csv_text("shop", "shop_id,staff,floor_no,size\n1,4,1,30\n2,8,2,60\n"),
    "stall": Table.from_csv_text("stall", "stall_id,width,flag_a\n1,2,1\n2,6,0\n")})


def test_a_range_with_no_named_column_takes_the_one_numeric_non_key_column_that_reaches_it():
    cond = run("how many with 50 or more", ts=RANGE_SET)
    assert [(r.column, r.low) for r in cond.ranges] == [("size", 50)]
    assert cond.range_tables == ("shop",) and cond.range_choices == ((),)


def test_the_table_the_part_names_decides_between_columns():
    cond = run("shops under 5", ts=RANGE_SET)
    assert [r.column for r in cond.ranges] == ["staff"] and cond.range_tables == ("shop",)
    cond = run("stalls under 5", ts=RANGE_SET)
    assert [r.column for r in cond.ranges] == ["width"] and cond.range_tables == ("stall",)


def test_several_candidates_in_the_named_table_stay_a_closed_choice():
    two = TableSet({"shop": Table.from_csv_text("shop", "shop_id,staff,size\n1,4,2\n2,8,60\n")})
    cond = run("shops between 5 and 8", ts=two)
    assert cond.ranges[0].column == "" and cond.range_tables == ("",)
    assert cond.range_choices == ((("shop", "staff"), ("shop", "size")),)


def test_no_candidate_leaves_the_range_untied_and_a_named_column_is_never_replaced():
    cond = run("shops under 1000", ts=RANGE_SET)
    assert cond.ranges[0].column == "" and cond.range_choices == ((),)
    cond = run("shops with size under 5", ts=RANGE_SET)
    assert [r.column for r in cond.ranges] == ["size"] and cond.range_choices == ((),)


def test_the_choice_holds_at_most_the_setting_number_and_offers_the_named_table_first():
    ts = TableSet({"a": Table.from_csv_text("a", "w,x,y,v\n1,1,1,1\n9,9,9,9\n"),
                   "bin": Table.from_csv_text("bin", "z\n1\n9\n")})
    cond = run("rows under 5", ts=ts)
    assert cond.range_choices == ((("a", "w"), ("a", "x"), ("a", "y")),)
    cond = run("rows under 5", ts=ts, settings=ExtractSettings(range_choice_max=2))
    assert len(cond.range_choices[0]) == 2
    cond = run("bins under 5", ts=ts)
    assert [r.column for r in cond.ranges] == ["z"] and cond.range_tables == ("bin",)


def test_a_guide_sentence_that_instructs_a_computation_gives_the_exclusion():
    cond = run5("How many riders were there?", guide="Use only non-Alpha riders for the counts.")
    assert [p.label for p in cond.excludes] == ["Alpha"]
    assert run5("How many riders were there?", guide="Riders are many.").excludes == ()
    off = ExtractSettings(instruction_words=())
    assert run5("How many riders were there?", guide="Use only non-Alpha riders.", settings=off).excludes == ()


KEYS = TableSet({"claim": Table.from_csv_text("claim", "claim_id,amount\nAB12CD34,5\nZZ99YY88,7\n"),
                 "line": Table.from_csv_text("line", "claim_id,line_no,amount\nAB12CD34,1,2\nAB12CD34,2,3\n")})


def test_a_record_id_written_in_the_text_is_a_key_value_in_every_key_column_that_has_it():
    cond = run("Show record AB12CD34 please", ts=KEYS)
    assert cond.keys == (("claim", "claim_id", "AB12CD34"), ("line", "claim_id", "AB12CD34"))
    assert not cond.empty()
    assert run("Show record ab12cd34", ts=KEYS).keys[0][2] == "AB12CD34"
    assert run("Show record QQ11QQ11", ts=KEYS).keys == ()
    assert run("Show record AB12CD34 and ZZ99YY88", ts=KEYS, settings=ExtractSettings(max_keys=2)).keys == (
        ("claim", "claim_id", "AB12CD34"), ("line", "claim_id", "AB12CD34"))


def test_a_sub_record_number_written_with_a_word_of_a_key_column_name():
    cond = run("line 2 of the claim", ts=KEYS)
    assert cond.keys == (("line", "line_no", "2"),)
    assert run("line 7", ts=KEYS).keys == ()
    assert run("amount 5", ts=KEYS).keys == ()
    assert run("id 5 and no 2", ts=KEYS).keys == ()


# ---- K1: ranges, hyphenated flags, explicit field values

K_BOOK = codebook_from_rows("codes", {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["crew", "band", "1", "3 - 7"]),
    (3, ["crew", "band", "2", "8 - 12"]),
    (4, ["crew", "role", "1", "Pilot"]),
    (5, ["crew", "role", "2", "Other duty"]),
    (6, ["crew", "role", "3", "Cook (v1)"]),
    (7, ["crew", "role", "3", "Cook (v2)"]),
]})
K_SET = TableSet(
    {"crew": Table.from_csv_text("crew", "trip_ref,sub_no,band,role,years,xy_flag\n"
                                         "5,1,1,1,30,1\n6,1,2,2,5,0\n7,2,1,3,60,0\n8,1,2,1,45,0\n"),
     "trip": Table.from_csv_text("trip", "trip_ref,span\n5,4\n6,9\n7,2\n8,60\n")},
    {("crew", "band"): {"1": "3 - 7", "2": "8 - 12"}, ("crew", "role"): {"1": "Pilot", "2": "Other duty", "3": "Cook"}})


def run_k(part, ts=K_SET, context="", guide=""):
    return extract_conditions(part, context, guide, K_BOOK, ts, None)


def test_a_range_with_no_column_skips_keys_and_coded_columns_and_a_number_matches_no_band_label():
    cond = run_k("crew aged 3 to 7")
    assert cond.labels == ()
    assert [(r.low, r.high) for r in cond.ranges] == [(3, 7)]
    # trip_ref (a key, a way of the relation) and band (coded) are no candidates; years holds 3..7? years spans 5..60.
    assert cond.ranges[0].column == "years" and cond.range_tables == ("crew",)
    assert all(c[1] not in ("trip_ref", "band", "sub_no") for choice in cond.range_choices for c in choice)


def test_an_age_like_column_comes_first_even_when_the_text_has_no_hint_word():
    ts = TableSet({"crew": Table.from_csv_text("crew", "rid,weight,years\n1,10,3\n2,90,70\n")})
    cond = run_k("crew under 50", ts=ts)
    assert [r.column for r in cond.ranges] == ["years"] and cond.range_tables == ("crew",)
    both = TableSet({"crew": Table.from_csv_text("crew", "rid,weight,years,age\n1,10,3,3\n2,90,70,70\n")})
    assert run_k("crew under 50", ts=both).range_choices == ((("crew", "years"), ("crew", "age"), ("crew", "weight")),)


def test_a_column_written_with_hyphens_and_a_plural_is_a_flag():
    for text in ("crew x-y-flagged", "crew flagged as x-ys", "how many x-y records"):
        assert run_k(text).flags == ("xy_flag",), text
    assert run_k("crew with z-w records").flags == ()


def test_an_explicit_column_name_and_a_number_is_a_condition_and_gives_the_codes_to_show():
    cond = run_k("crew with role is 3 in the table")
    assert [(p.field, p.codes) for p in cond.labels] == [("role", ("3",))]
    assert cond.code_refs == (("crew", "role", "3"),)
    spelled = TableSet({"crew": Table.from_csv_text("crew", "trip_ref,role_code\n5,01\n6,2\n")})
    cond = run_k("rows with role_code 1", ts=spelled)
    assert [(p.field, p.codes) for p in cond.labels] == [("role_code", ("1",))]
    assert cond.code_refs == (("crew", "role_code", "1"),)
    assert run_k("rows with role_code 7", ts=spelled).code_refs == ()


# ---- L-A: column words, coded columns, hyphens, named tables, month dates, inclusive windows

L_BOOK = codebook_from_rows("codes", {"codes": [
    (1, ["Table", "Field", "Code", "Label"]),
    (2, ["trip", "mode", "1", "Fuel"]),
    (3, ["trip", "body", "7", "Sidecar"]),
]})
TRIP = Table.from_csv_text("trip", "id,mode,body,fuel,night_run,nightowl,trip_late\n1,1,7,3,1,0,1\n2,1,2,4,0,1,0\n")


def run_l(part, ts, context="", guide=""):
    return extract_conditions(part, context, guide, L_BOOK, ts, None)


def test_a_label_word_that_is_also_a_column_name_still_matches():
    cond = run_l("trips by fuel", TableSet({"trip": TRIP}))
    assert [(p.field, p.codes) for p in cond.labels] == [("mode", ("1",))]


def test_a_numeric_column_with_a_few_codes_for_special_values_names_a_range():
    # age: 999 is the only code, of 20+ distinct values: a measurement. all ages coded: not a measurement.
    assert run("members under 5", ts=small_set()).ranges[0].column == "age"
    assert run("members under 5", ts=coded_set()).ranges[0].column == ""
    half = dict(small_set().codes)
    values = sorted(set(small_set().tables["member"].canon("age")) - {""})
    half[("member", "age")] = {v: f"band {v}" for v in values[:len(values) // 2]}
    assert run("members under 5", ts=TableSet(small_set().tables, half, small_set().missing)).ranges[0].column == "age"
    half[("member", "age")] = {v: f"band {v}" for v in values[:len(values) // 2 + 1]}
    assert run("members under 5", ts=TableSet(small_set().tables, half, small_set().missing)).ranges[0].column == ""


def test_hyphenated_words_count_as_their_parts_and_joined_for_flags_and_labels():
    ts = TableSet({"trip": TRIP})
    assert run_l("how many night-run trips", ts).flags == ("night_run",)
    assert run_l("how many night-owl trips", ts).flags == ("nightowl",)
    assert run_l("how many trips with a side-car", ts).labels[0].codes == ("7",)
    assert run_l("how many night trips", ts).flags == ()


def test_a_flag_matches_when_all_its_content_words_that_are_no_table_words_are_in_the_text():
    ts = TableSet({"trip": TRIP})
    # trip_late: "trip" is a table word, so "late" alone names it
    assert run_l("how many trips ran late", ts).flags == ("trip_late",)
    assert run_l("how many trips", ts).flags == ()


def test_a_flag_goes_to_the_table_the_part_names_by_a_word_of_its_name():
    flag_cols = "k,flag_z\n1,0\n2,1\n"
    ts = TableSet({n: Table.from_csv_text(n, flag_cols) for n in
                   ("mall_event_31", "mall_unit_31", "mall_entry_31")})
    assert run_l("unit records where flag_z is set", ts).flag_tables == ("mall_unit_31",)
    assert run_l("how many events where flag_z is set", ts).flag_tables == ("mall_event_31",)
    assert run_l("how many entries where flag_z is set", ts).flag_tables == ("mall_entry_31",)
    assert run_l("events and units where flag_z is set", ts).flag_tables == ("",)
    assert run_l("where flag_z is set", ts).flag_tables == ("",)


def test_a_label_goes_to_the_table_the_part_names_by_a_word_of_its_name():
    book = codebook_from_rows("codes", {"codes": [
        (1, ["Table", "Field", "Code", "Label"]),
        (2, ["mall_event_31", "mode", "1", "Fuel"]),
        (3, ["mall_unit_31", "mode", "1", "Fuel"])]})
    ts = TableSet({n: Table.from_csv_text(n, "k,mode\n1,1\n") for n in ("mall_event_31", "mall_unit_31")})
    cond = extract_conditions("how many unit records of fuel", "", "", book, ts, None)
    assert [(p.table, p.codes) for p in cond.labels] == [("mall_unit_31", ("1",))]


@pytest.mark.parametrize("text", ["on 17 June 2031", "on 17June 2031", "on June 17, 2031", "on 17 Jun 2031"])
def test_a_date_with_a_month_name_is_a_date_and_no_range(text):
    cond = run(f"how many events {text}")
    assert cond.dates == (date(2031, 6, 17),) and cond.ranges == () and cond.sources == ("part",)


def test_dates_numeric_and_with_month_names_come_in_the_order_written():
    cond = run("events from 5 January 2024 to 2024-02-03")
    assert cond.dates == (date(2024, 1, 5), date(2024, 2, 3))


@pytest.mark.parametrize("text, start, end", [
    ("between 06:30 inclusive and 08:45 exclusive", time(6, 30), time(8, 45)),
    ("from 06:30 (inclusive) to 08:45 (exclusive)", time(6, 30), time(8, 45)),
    ("between 06:30 and 08:45 inclusive", time(6, 30), time(8, 46)),
    ("from 06:30 (exclusive) to 08:45 (inclusive)", time(6, 31), time(8, 46)),
    ("between 23:59 and 23:59 inclusive", None, None),
    ("between 22:00 and 23:59 inclusive", time(22), time(0)),
])
def test_inclusive_and_exclusive_words_next_to_a_time_set_that_bound(text, start, end):
    cond = run(f"events {text}")
    assert cond.windows == ((Window(start, end),) if start else ())
    assert cond.ranges == ()
