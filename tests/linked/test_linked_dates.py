from datetime import date, datetime, time, timedelta, timezone

import pytest

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.dates import (
    DateConvention, DateSettings, Window, convention_from_text, count_on_date, is_ambiguous, parse_date,
    parse_datetime, parse_time, read_column, to_utc, utc_facts, weekday_mismatch_facts, weekday_of_label,
    weekdays_from_text, window_count_facts, infer_convention, month_dates)
from tests.linked.datefixtures import EVENT, LOG, SPLIT, WEEKDAY_CODES

DMY, MDY = DateConvention.DMY, DateConvention.MDY


@pytest.mark.parametrize("text, expected", [
    ("dates are written dd/mm/yyyy", DMY), ("Format: DD-MM-YYYY", DMY), ("day/month/year", DMY),
    ("dates as mm/dd/yyyy", MDY), ("month/day/year", MDY),
    ("ISO dates", DateConvention.YMD), ("yyyy-mm-dd", DateConvention.YMD),
    ("no pattern here", None), ("", None), ("dd/mm/yyyy or mm/dd/yyyy", None),
])
def test_convention_from_text(text, expected):
    assert convention_from_text(text) == expected


def test_ambiguous_date_is_read_both_ways_and_refused_without_convention():
    assert parse_date("05/06/2024", DMY) == date(2024, 6, 5)
    assert parse_date("05/06/2024", MDY) == date(2024, 5, 6)
    assert parse_date("05/06/2024") is None
    assert is_ambiguous("05/06/2024")
    assert not is_ambiguous("05/06/2024", DMY)


def test_unambiguous_date_is_read_without_convention():
    assert parse_date("13/04/2031") == date(2031, 4, 13)
    assert parse_date("04/25/2031") == date(2031, 4, 25)
    assert parse_date("03/03/2031") == date(2031, 3, 3)
    assert parse_date("2031-03-04") == date(2031, 3, 4)
    assert parse_date("07.09.2029.", DMY) == date(2029, 9, 7)
    assert not is_ambiguous("13/04/2031")


@pytest.mark.parametrize("raw", ["", "  ", "abc", "31/02/2031", "2031-13-01", "7/9/31", "1/2"])
def test_unreadable_dates_are_none(raw):
    assert parse_date(raw, DMY) is None
    assert not is_ambiguous(raw, DMY)


def test_convention_wins_even_when_it_makes_the_date_invalid():
    assert parse_date("13/04/2031", MDY) is None
    assert parse_date("04/25/2031", DMY) is None


def test_ymd_convention_refuses_a_year_last_date():
    assert parse_date("05/06/2024", DateConvention.YMD) is None


def test_parse_time():
    assert parse_time("9:05") == time(9, 5)
    assert parse_time("17:00:30") == time(17, 0, 30)
    assert parse_time("24:00") is None
    assert parse_time("") is None
    assert parse_time("9") is None


def test_parse_datetime_forms():
    assert parse_datetime("2031-03-03 09:30") == datetime(2031, 3, 3, 9, 30)
    assert parse_datetime("2031-03-03T09:30:15") == datetime(2031, 3, 3, 9, 30, 15)
    assert parse_datetime("05/06/2024 23:59", DMY) == datetime(2024, 6, 5, 23, 59)
    assert parse_datetime("2031-03-03") == datetime(2031, 3, 3)
    assert parse_datetime("2031-03-03", time_raw="08:15") == datetime(2031, 3, 3, 8, 15)
    assert parse_datetime("2031-03-03 99:99") is None
    assert parse_datetime("05/06/2024 10:00") is None


def test_read_column_sorts_the_unread_rows_by_reason():
    read = read_column(LOG, "when")
    assert read.ambiguous == (0,)
    assert read.invalid == ()
    assert read.values[1] == datetime(2031, 4, 13)
    read = read_column(LOG, "when", DMY)
    assert read.ambiguous == ()
    assert read.invalid == (2,)  # 04/25/2031 has no month 25
    assert read.values[0] == datetime(2024, 6, 5)


def test_read_column_empty_cell_is_neither_and_missing_column_is_none():
    read = read_column(SPLIT, "date", time_column="clock")
    assert read.values[3] is None and read.invalid == () and read.ambiguous == ()
    assert read_column(SPLIT, "nope") is None
    assert read_column(SPLIT, "date", time_column="nope") is None


def test_count_on_date_counts_any_time_of_the_day():
    [fact] = count_on_date(EVENT, "event", "when", date(2031, 3, 3))
    assert fact.value == 2 and fact.unit == "count" and fact.topic == "date"
    assert fact.refs == (RowRef("event", 1, "when"), RowRef("event", 2, "when"))
    [none] = count_on_date(EVENT, "event", "when", date(2031, 3, 10))
    assert none.value == 0 and none.refs == ()


def test_count_on_date_ambiguous_without_convention_cannot_be_determined():
    [fact] = count_on_date(LOG, "log", "when", date(2024, 6, 5))
    assert fact.value is None
    assert "cannot be determined" in fact.name
    assert "no date convention" in fact.note
    assert fact.refs == (RowRef("log", 1, "when"),)


def test_count_on_date_by_each_convention():
    [dmy] = count_on_date(LOG, "log", "when", date(2024, 6, 5), DMY)
    assert dmy.value == 1 and "1 rows with an unreadable date" in dmy.note
    [mdy] = count_on_date(LOG, "log", "when", date(2024, 5, 6), MDY)
    assert mdy.value == 1
    [mdy_other] = count_on_date(LOG, "log", "when", date(2024, 6, 5), MDY)
    assert mdy_other.value == 0


def test_count_on_date_with_a_time_column_and_missing_column():
    [fact] = count_on_date(SPLIT, "split", "date", date(2031, 3, 3), time_column="clock")
    assert fact.value == 2
    assert count_on_date(SPLIT, "split", "nope", date(2031, 3, 3)) == []


@pytest.mark.parametrize("label, expected", [
    ("Monday", 0), ("mon", 0), ("TUE", 1), (" Wednesday ", 2), ("sun.", 6), ("Sunday", 6),
    ("1", None), ("", None), ("Montag", None), ("mo", None),
])
def test_weekday_of_label_english_names_only(label, expected):
    assert weekday_of_label(label) == expected


def test_weekday_words_are_a_setting():
    custom = DateSettings(weekday_names=(("lun", "l"),) + DateSettings().weekday_names[1:])
    assert weekday_of_label("lun", custom) == 0
    assert weekday_of_label("monday", custom) is None


def test_weekdays_from_text():
    assert weekdays_from_text("on Monday or Tue, and Sunday") == frozenset({0, 1, 6})
    assert weekdays_from_text("every day") == frozenset()
    assert weekdays_from_text("Monitoring is on") == frozenset()


def test_weekday_mismatch_counts_rows_and_lists_the_first():
    [fact] = weekday_mismatch_facts(EVENT, "event", "when", "dow", WEEKDAY_CODES)
    # rows 1-5 and 7 agree with the calendar; row 6 (Sunday coded 1) differs; row 8 has code 9: not compared
    assert fact.value == 1
    assert fact.refs == (RowRef("event", 6, "dow"),)
    assert fact.note == "1 rows not compared"


def test_weekday_mismatch_lists_at_most_max_refs():
    columns = {"when": ["2031-03-03"] * 4, "dow": ["tue"] * 4}
    [fact] = weekday_mismatch_facts(columns, "t", "when", "dow", {}, settings=DateSettings(max_refs=2))
    assert fact.value == 4
    assert [r.row for r in fact.refs] == [1, 2]


def test_weekday_mismatch_numeric_label_is_not_guessed():
    columns = {"when": ["2031-03-03"], "dow": ["1"]}
    [fact] = weekday_mismatch_facts(columns, "t", "when", "dow", {})
    assert fact.value == 0 and fact.note == "1 rows not compared"


def test_weekday_mismatch_ambiguous_and_missing():
    [fact] = weekday_mismatch_facts({"when": ["05/06/2024"], "dow": ["Mon"]}, "t", "when", "dow", {})
    assert fact.value is None and "cannot be determined" in fact.name
    [dmy] = weekday_mismatch_facts({"when": ["05/06/2024"], "dow": ["Wed"]}, "t", "when", "dow", {}, DMY)
    assert dmy.value == 0  # 5 June 2024 is a Wednesday
    [mdy] = weekday_mismatch_facts({"when": ["05/06/2024"], "dow": ["Thu"]}, "t", "when", "dow", {}, MDY)
    assert mdy.value == 1  # 6 May 2024 is a Monday
    assert weekday_mismatch_facts(EVENT, "event", "when", "nope", {}) == []
    assert weekday_mismatch_facts(EVENT, "event", "nope", "dow", {}) == []


WORKDAY_WINDOWS = [Window(time(9, 0), time(17, 0)), Window(time(20, 0), time(22, 0))]


def test_window_start_counted_end_not_with_weekdays_and_two_windows():
    [fact] = window_count_facts(EVENT, "event", "when", WORKDAY_WINDOWS, frozenset({0, 1, 2, 3, 4}))
    # row 1 Mon 09:00 in; row 2 Mon 17:00 end, out; row 3 Tue 09:00 in; row 4 Wed 08:59 out; rows 5, 6 weekend;
    # row 7 Thu 20:30 in (second window); row 8 Thu 22:00 end of the second window, out
    assert fact.value == 3
    assert [r.row for r in fact.refs] == [1, 3, 7]


def test_window_without_weekdays_counts_every_day():
    [fact] = window_count_facts(EVENT, "event", "when", WORKDAY_WINDOWS)
    assert fact.value == 5  # rows 1, 3, 5 (Sat 12:00), 6 (Sun 09:00), 7


def test_window_one_second_around_the_edges():
    columns = {"when": ["2031-03-03 08:59:59", "2031-03-03 09:00:00", "2031-03-03 16:59:59", "2031-03-03 17:00:00"]}
    [fact] = window_count_facts(columns, "t", "when", [Window(time(9, 0), time(17, 0))])
    assert fact.value == 2


def test_window_over_midnight():
    columns = {"when": ["2031-03-03 23:30", "2031-03-04 00:30", "2031-03-04 01:00", "2031-03-04 12:00"]}
    [fact] = window_count_facts(columns, "t", "when", [Window(time(23, 0), time(1, 0))])
    assert fact.value == 2


def test_window_with_separate_time_column():
    [fact] = window_count_facts(SPLIT, "split", "date", [Window(time(9, 0), time(17, 0))], time_column="clock")
    # 08:59 out, 09:00 in, 17:00 out; the empty date is not counted
    assert fact.value == 1 and fact.note == ""


def test_window_ambiguous_dates_matter_only_with_weekdays():
    columns = {"when": ["05/06/2024 10:00", "2031-03-03 10:00"]}
    window = [Window(time(9, 0), time(17, 0))]
    [with_days] = window_count_facts(columns, "t", "when", window, frozenset({0}))
    assert with_days.value is None and "cannot be determined" in with_days.name
    [any_day] = window_count_facts(columns, "t", "when", window)
    # the first row's date is ambiguous but only its time (10:00) is needed
    assert any_day.value == 2 and any_day.note == ""
    [dmy] = window_count_facts(columns, "t", "when", window, frozenset({2}), DMY)  # 5 June 2024 is a Wednesday
    assert dmy.value == 1


def test_window_ambiguous_date_with_an_unreadable_time_is_still_unread():
    columns = {"when": ["05/06/2024 99:00", "2031-03-03 10:00"]}
    [fact] = window_count_facts(columns, "t", "when", [Window(time(9, 0), time(17, 0))])
    assert fact.value == 1 and fact.note == "1 rows with an unreadable date skipped"


def test_window_ambiguous_date_uses_the_time_column():
    columns = {"when": ["05/06/2024", "2031-03-03"], "clock": ["10:00", "18:00"]}
    [fact] = window_count_facts(columns, "t", "when", [Window(time(9, 0), time(17, 0))], time_column="clock")
    assert fact.value == 1 and fact.note == ""


def test_window_missing_column():
    assert window_count_facts(EVENT, "event", "nope", WORKDAY_WINDOWS) == []


@pytest.mark.parametrize("zone", ["+24:00", "+99:00", "-24", "+02:60", "UTC+25"])
def test_to_utc_offset_out_of_range_is_none_not_an_error(zone):
    assert to_utc(datetime(2031, 3, 3, 9, 0), zone) is None


def test_utc_facts_with_an_out_of_range_offset_cannot_be_determined():
    [fact] = utc_facts(EVENT, "event", "when", "+24:00")
    assert fact.value is None and "fixed offset" in fact.note


def test_to_utc_fixed_offsets():
    stamp = datetime(2031, 3, 3, 9, 0)
    assert to_utc(stamp, "UTC") == datetime(2031, 3, 3, 9, 0).replace(tzinfo=to_utc(stamp, "z").tzinfo)
    assert to_utc(stamp, "+02:00").strftime("%H:%M") == "07:00"
    assert to_utc(stamp, "UTC-0530").strftime("%d %H:%M") == "03 14:30"
    assert to_utc(stamp, "Europe/Place") is None
    assert to_utc(stamp, None) is None
    assert to_utc(stamp, "  ") is None


def test_utc_without_a_time_zone_cannot_be_determined():
    [fact] = utc_facts(EVENT, "event", "when", None)
    assert fact.value is None
    assert "cannot be determined" in fact.name
    assert "no time zone" in fact.note
    [named] = utc_facts(EVENT, "event", "when", "Europe/Place")
    assert named.value is None and "fixed offset" in named.note


def test_utc_with_an_offset_converts_the_first_rows():
    facts = utc_facts(EVENT, "event", "when", "+02:00", settings=DateSettings(max_refs=2))
    assert [f.value for f in facts] == ["2031-03-03 07:00:00", "2031-03-03 15:00:00"]
    assert facts[0].unit == "datetime" and facts[0].refs == (RowRef("event", 1, "when"),)
    assert utc_facts(EVENT, "event", "nope", "UTC") == []


def test_two_digit_years_are_never_guessed():
    for raw in ("7/9/31", "13/04/31", "31-03-03"):
        assert parse_date(raw) is None and parse_date(raw, DMY) is None and parse_date(raw, MDY) is None
        assert not is_ambiguous(raw)


def test_count_on_date_with_no_readable_row_cannot_be_determined_not_zero():
    columns = {"when": ["7/9/31", "13/04/31", "abc"]}
    [fact] = count_on_date(columns, "t", "when", date(2031, 4, 13), DMY)
    assert fact.value is None and "cannot be determined" in fact.name
    assert "3 rows unreadable" in fact.note


def test_count_on_date_says_how_many_rows_it_could_not_read():
    columns = {"when": ["2031-04-13", "13/04/31", "abc"]}
    [fact] = count_on_date(columns, "t", "when", date(2031, 4, 13))
    assert fact.value == 1 and fact.note == "2 rows with an unreadable date skipped"


def test_count_on_date_all_cells_empty_is_zero():
    [fact] = count_on_date({"when": ["", ""]}, "t", "when", date(2031, 4, 13))
    assert fact.value == 0


def test_window_and_weekday_check_with_no_readable_row_cannot_be_determined():
    columns = {"when": ["7/9/31", "abc"], "dow": ["Mon", "Tue"]}
    [window] = window_count_facts(columns, "t", "when", [Window(time(9, 0), time(17, 0))])
    assert window.value is None and "cannot be determined" in window.name
    [check] = weekday_mismatch_facts(columns, "t", "when", "dow", {})
    assert check.value is None and "cannot be determined" in check.name


def test_fractional_seconds_are_read():
    assert parse_time("09:00:00.000") == time(9, 0)
    assert parse_time("09:00:01.5") == time(9, 0, 1, 500000)
    assert parse_datetime("2031-03-03 17:00:00.000") == datetime(2031, 3, 3, 17, 0)
    columns = {"when": ["2031-03-03 16:59:59.999", "2031-03-03 17:00:00.000", "2031-03-03 09:00:00.000"]}
    [fact] = window_count_facts(columns, "t", "when", [Window(time(9, 0), time(17, 0))])
    assert fact.value == 2


def test_a_trailing_zone_is_read_and_kept_on_the_date_time():
    zulu = parse_datetime("2031-03-03T09:00:00Z")
    assert zulu == datetime(2031, 3, 3, 9, 0, tzinfo=timezone.utc)
    shifted = parse_datetime("2031-03-03 09:00+02:00")
    assert shifted.utcoffset() == timedelta(hours=2)
    assert parse_datetime("2031-03-03 09:00 -0530").utcoffset() == -timedelta(hours=5, minutes=30)
    assert parse_datetime("2031-03-03 09:00").tzinfo is None
    assert parse_datetime("2031-03-03 09:00+24:00") is None  # an offset of a day or more is not a zone


@pytest.mark.parametrize("raw", ["09:00-17:00", "2031-03-03 09:00-17", "2031-03-03 09:00-17:00", "2031-03-03 09:00+15:00",
                                 "2031-03-03 09:00+05:10", "2031-03-03 09:00+02"])
def test_an_offset_outside_real_zones_or_a_range_is_not_a_zone(raw):
    assert parse_datetime(raw) is None


def test_the_real_zone_limits_are_read():
    assert parse_datetime("2031-03-03 09:00+14:00").utcoffset() == timedelta(hours=14)
    assert parse_datetime("2031-03-03 09:00+0545").utcoffset() == timedelta(hours=5, minutes=45)
    assert parse_datetime("2031-03-03 09:00:30-00:00") is not None


def test_a_value_with_its_own_zone_is_converted_by_it_and_without_a_source_zone():
    columns = {"when": ["2031-03-03 09:00+02:00", "2031-03-03T23:30Z"]}
    facts = utc_facts(columns, "t", "when", None)
    assert [f.value for f in facts] == ["2031-03-03 07:00:00", "2031-03-03 23:30:00"]
    assert facts[0].note == "its own zone"
    assert to_utc(parse_datetime("2031-03-03 09:00+02:00"), "-05:00").strftime("%H:%M") == "07:00"
    # a naive value in the same column still needs a source zone: only the zoned ones are converted
    mixed = utc_facts({"when": ["2031-03-03 09:00", "2031-03-03 09:00Z"]}, "t", "when", None)
    assert [f.value for f in mixed] == ["2031-03-03 09:00:00"] and mixed[0].refs == (RowRef("t", 2, "when"),)


def test_utc_facts_of_a_mixed_column_count_the_values_left_out_without_a_zone():
    columns = {"when": ["2031-03-03 09:00", "2031-03-03 10:00", "2031-03-03 09:00Z"]}
    [fact] = utc_facts(columns, "t", "when", None)
    assert fact.note == "its own zone; 2 values without a zone left out"
    # with a usable source zone nothing is left out
    assert all("left out" not in f.note for f in utc_facts(columns, "t", "when", "+01:00"))


def test_window_uses_the_wall_time_of_a_zoned_value():
    columns = {"when": ["2031-03-03 09:00+02:00", "2031-03-03 08:00Z"]}
    [fact] = window_count_facts(columns, "t", "when", [Window(time(9, 0), time(17, 0))])
    assert fact.value == 1


def test_date_facts_carry_an_answer_sentence_with_the_meaning():
    [on_day] = count_on_date(EVENT, "event", "when", date(2031, 3, 3))
    assert on_day.sentence == "2 records of table event are dated 2031-03-03 (by column when)."
    [weekday] = weekday_mismatch_facts(EVENT, "event", "when", "dow", WEEKDAY_CODES)
    assert weekday.sentence == ("1 rows of table event have a weekday in dow that does not match the calendar "
                                "weekday of when (1 rows not compared).")
    [window] = window_count_facts(EVENT, "event", "when", WORKDAY_WINDOWS, frozenset({0, 1}))
    assert window.sentence == ("2 records of table event have a time of day in 09:00:00-17:00:00, 20:00:00-22:00:00 "
                               "by when on Monday, Tuesday (start included, end excluded).")
    [every_day] = window_count_facts(EVENT, "event", "when", WORKDAY_WINDOWS)
    assert " on " not in every_day.sentence.split(" by when")[1].split("(")[0]


def test_utc_sentences_say_the_zone_or_why_there_is_no_number():
    [none] = utc_facts(EVENT, "event", "when", None)
    assert none.sentence == ("When of table event in UTC cannot be determined: the source has no time zone, so a "
                             "time cannot be converted to UTC.")
    first = utc_facts(EVENT, "event", "when", "+02:00", settings=DateSettings(max_refs=1))[0]
    assert first.sentence == ("Row 1 of table event: when is 2031-03-03 07:00:00 UTC "
                              "(converted by source zone +02:00).")


def test_an_ambiguous_date_says_in_its_sentence_that_it_cannot_be_determined():
    [fact] = count_on_date({"d": ["05/06/2024"]}, "t", "d", date(2024, 6, 5))
    assert fact.sentence.startswith("Records of table t dated 2024-06-05 by column d cannot be determined: 1 dates "
                                    "can be read two ways")


@pytest.mark.parametrize("values, expected", [
    (["13/03/2021", "02/03/2021"], DMY),          # a first number above 12, no second number above 12
    (["03/13/2021", "02/03/2021"], MDY),          # a second number above 12, no first number above 12
    (["05/06/2024", "05/06/2031"], None),         # everything fits both ways
    (["13/03/2021", "03/13/2021"], None),         # both kinds of evidence: no convention
    (["2021-03-13", "2021-13-01", "", "x"], None),  # year first, empty and unreadable values say nothing
    (["12/12/2021", "31.12.2021", "01-02-2021"], DMY),  # other separators; 12 is not above 12
    ([], None),
])
def test_infer_convention_reads_the_order_from_the_values_that_show_it(values, expected):
    assert infer_convention(values) == expected


@pytest.mark.parametrize("text, expected", [
    ("on 17 June 2031", [(date(2031, 6, 17), 3, 15)]),
    ("on 17June 2031", [(date(2031, 6, 17), 3, 14)]),
    ("on June 17, 2031", [(date(2031, 6, 17), 3, 16)]),
    ("on 17 Jun 2031", [(date(2031, 6, 17), 3, 14)]),
    ("on the 3rd of May 2024", [(date(2024, 5, 3), 7, 22)]),
    ("Sept. 5 2023", [(date(2023, 9, 5), 0, 12)]),
    ("from 1 Jan 2024 to 31 DECEMBER 2024", [(date(2024, 1, 1), 5, 15), (date(2024, 12, 31), 19, 35)]),
    ("30 February 2027", []),          # no such day
    ("June 2031", []),               # no day
    ("17 Juneing 2031", []),         # not a month word
    ("2031-03-30", []),               # numeric dates are another reader's
])
def test_month_dates_reads_dates_written_with_a_month_name(text, expected):
    assert month_dates(text) == expected
