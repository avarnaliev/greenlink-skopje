"""The number formats of a workbook cell (package B1b, 15.11.2026): what the spreadsheet program shows, for the
formats our sources use; any other format is not shown."""

import pytest

from genai_skopje.readers.numfmt import BUILT_IN, NotShown, display

STORED = 2197.786121


@pytest.mark.parametrize("format_id, value, shown", [
    (0, STORED, "2197.786121"), (1, STORED, "2198"), (2, STORED, "2197.79"), (3, STORED, "2,198"),
    (4, STORED, "2,197.79"), (9, 0.25, "25%"), (10, 0.12345, "12.35%"),
], ids=["general", "integer", "two-decimals", "thousands", "thousands-two-decimals", "percent", "percent-two"])
def test_the_built_in_number_formats(format_id: int, value: float, shown: str) -> None:
    assert display(value, BUILT_IN[format_id]) == shown


@pytest.mark.parametrize("code, value, shown", [
    ("0.0", STORED, "2197.8"), ("#,##0.0", STORED, "2,197.8"), ("#,##0", 1234567.5, "1,234,568"),
    ("0.000%", 0.123456, "12.346%"), ("0", 0.4, "0"), ("#,##0.00", 999.995, "1,000.00"),
], ids=["one-decimal", "thousands-one-decimal", "millions", "percent-three", "zero", "rounds-up-a-thousand"])
def test_custom_formats_of_the_number_grammar(code: str, value: float, shown: str) -> None:
    assert display(value, code) == shown


@pytest.mark.parametrize("value, code, shown", [
    (2.5, "0", "3"), (0.125, "0.00", "0.13"), (2.675, "0.00", "2.68"), (-2.5, "0", "-3"),
    (-STORED, "#,##0", "-2,198"), (-0.25, "0%", "-25%"),
], ids=["half-up", "half-up-exact", "half-up-as-shown-in-15-digits", "negative-half", "negative-thousands",
        "negative-percent"])
def test_rounding_is_half_up_and_negatives_keep_their_sign(value: float, code: str, shown: str) -> None:
    assert display(value, code) == shown


@pytest.mark.parametrize("value, shown", [
    (12345678901.0, "12345678901"), (123456789012.0, "1.2345678901E+11"), (0.1 + 0.2, "0.3"),
    (1 / 3, "0.33333333333"), (200.0, "200"), (-1.5, "-1.5"), (0.0000123456, "1.23456E-05"), (0.0, "0"),
    (0.123456789125, "0.12345678913"), (-0.123456789125, "-0.12345678913"), (99999999999.5, "1E+11"),
    (999999999995.0, "1E+12"), (0.0001, "0.0001"), (0.00001, "1E-05"),
], ids=["eleven-digits", "twelve-digits", "binary-noise", "a-third", "whole", "negative", "small", "zero",
        "half-up-at-the-eleventh-digit", "half-up-negative", "rounds-to-twelve-digits", "rounds-up-in-exponent",
        "smallest-fixed", "largest-scientific-small"])
def test_general_shows_up_to_eleven_significant_digits(value: float, shown: str) -> None:
    assert display(value, "General") == shown


SERIAL = 46196  # 23 June 2026
AFTERNOON = 14.5 / 24


@pytest.mark.parametrize("format_id, value, shown", [
    (14, SERIAL, "2026-06-23"), (15, SERIAL, "2026-06-23"), (16, SERIAL, "2026-06-23"), (17, SERIAL, "2026-06-23"),
    (18, AFTERNOON, "14:30:00"), (19, AFTERNOON, "14:30:00"), (20, SERIAL + AFTERNOON, "14:30:00"),
    (21, AFTERNOON, "14:30:00"), (22, SERIAL + AFTERNOON, "2026-06-23 14:30:00"), (45, 90 / 86400, "00:01:30"),
    (46, 1.5, "36:00:00"), (47, 90 / 86400, "00:01:30"),
], ids=["14", "15", "16", "17", "18", "19", "20", "21", "22", "45", "46-elapsed-hours", "47"])
def test_the_built_in_date_and_time_formats_show_iso_text(format_id: int, value: float, shown: str) -> None:
    assert display(value, BUILT_IN[format_id]) == shown


@pytest.mark.parametrize("code, value, shown", [
    ("dd/mm/yyyy", SERIAL, "2026-06-23"), ("d mmm yy", SERIAL, "2026-06-23"), ("mmm-yy", SERIAL, "2026-06-23"),
    ("hh:mm", AFTERNOON, "14:30:00"), ("yyyy-mm-dd hh:mm:ss", SERIAL + AFTERNOON, "2026-06-23 14:30:00"),
    ('[$-409]d"."m"."yyyy', SERIAL, "2026-06-23"), ("h:mm:ss AM/PM", AFTERNOON, "14:30:00"),
    ("[h]:mm", 1.25, "30:00:00"), ("[hh]:mm:ss", 1.5, "36:00:00"), ("[hh]:mm", 1.25, "30:00:00"),
    ("[mm]:ss", 1.5, "36:00:00"), ("[ss]", 1.5, "36:00:00"),
], ids=["day-month-year", "month-name", "month-year", "time", "date-and-time", "locale-and-quotes", "am-pm",
        "elapsed", "elapsed-doubled-hours", "elapsed-doubled-hours-minutes", "elapsed-minutes", "elapsed-seconds"])
def test_custom_date_and_time_formats_show_iso_text(code: str, value: float, shown: str) -> None:
    assert display(value, code) == shown


@pytest.mark.parametrize("value, shown", [
    (1, "1900-01-01"), (59, "1900-02-28"), (60, "1900-02-29"), (61, "1900-03-01"), (2958465, "9999-12-31"),
    (59.5, "1900-02-28"), (SERIAL + 0.999999, "2026-06-24"),
], ids=["first-day", "day-before-the-bug", "the-day-that-never-was", "day-after", "last-day", "half-day",
        "rounds-to-the-next-day"])
def test_the_1900_date_system_keeps_the_leap_day_the_program_shows(value: float, shown: str) -> None:
    assert display(value, BUILT_IN[14]) == shown


@pytest.mark.parametrize("value, shown", [(0, "1904-01-01"), (1, "1904-01-02"), (SERIAL - 1462, "2026-06-23")],
                         ids=["first-day", "second-day", "same-date"])
def test_the_1904_date_system(value: float, shown: str) -> None:
    assert display(value, BUILT_IN[14], date1904=True) == shown


@pytest.mark.parametrize("value, date1904", [(-1, False), (0.5, False), (2958466, False), (-0.5, True),
                                             (2957004, True)],
                         ids=["negative", "before-the-first-day", "after-the-last-day", "negative-1904",
                              "after-the-last-day-1904"])
def test_a_date_out_of_range_is_not_shown(value: float, date1904: bool) -> None:
    with pytest.raises(NotShown) as error:
        display(value, BUILT_IN[14], date1904=date1904)
    assert error.value.marker == "date out of range"


def test_a_negative_time_is_not_shown() -> None:
    with pytest.raises(NotShown) as error:
        display(-0.25, BUILT_IN[20])
    assert error.value.marker == "date out of range"


@pytest.mark.parametrize("code", ["0.0;[Red]-0.0", "[Red]0", "# ?/?", "0.00E+00", '"kg" 0', "@", "#,##"])
def test_another_format_is_not_shown(code: str) -> None:
    with pytest.raises(NotShown) as error:
        display(STORED, code)
    assert error.value.marker == "format not shown"
