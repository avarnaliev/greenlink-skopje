from datetime import date, datetime, time, timedelta, timezone

import pytest

from genai_skopje.tables.base import (
    ROW_KEY, TABLE_TOPICS, DateKey, TableLimits, TableMentions, Tables, cell_value, column_kind, column_names,
    compact_date, fact_cache, find_date_key, fmt_number, measure_columns, parse_date, parse_datetime, parse_number, parse_time,
    round_half_up, row_date, row_subkey, table_grain)
from tables.fixtures import METADATA_JSON, README_TEXT, build_fixture


def inline(text: str, stem: str = "t") -> Tables:
    return Tables.from_csv_texts({stem: text})


def rows_of(text: str):
    return inline(text).rows("t")


def test_limits_and_mentions_defaults():
    limits = TableLimits()
    assert (limits.max_list, limits.max_key_pairs, limits.max_identity_columns, limits.max_requests) == (20, 200, 12, 8)
    assert (limits.max_groups, limits.max_top, limits.default_decimals) == (30, 20, 2)
    assert (limits.max_doc_chars, limits.max_docs_chars, limits.max_mentioned_rows) == (6000, 16000, 10)
    with pytest.raises(Exception):
        limits.max_list = 1  # frozen
    assert TableMentions() == TableMentions((), (), (), ())
    assert "analysis" in TABLE_TOPICS and len(TABLE_TOPICS) == 8


@pytest.mark.parametrize("text,expected", [
    ("12", 12), ("-3", -3), ("+4", 4), ("007", 7), ("1.5", 1.5), ("-0.25", -0.25), ("1e3", 1000.0), ("2.5E-1", 0.25)])
def test_parse_number_accepts(text, expected):
    result = parse_number(text)
    assert result == expected and type(result) is type(expected)


@pytest.mark.parametrize("text", ["", "1,5", "1,000", "1 000", "nan", "inf", "true", "12kg", ".5", "5.", "1e999", "--1"])
def test_parse_number_rejects(text):
    assert parse_number(text) is None


def test_parse_date_formats():
    assert parse_date("2025-03-01") == date(2025, 3, 1)
    assert parse_date("2025/03/01") == date(2025, 3, 1)
    assert parse_date("2025-03-01T10:20") == date(2025, 3, 1)
    assert parse_date("2025-03-01 10:20:30.5Z") == date(2025, 3, 1)
    assert parse_date("2025-02-30") is None
    assert parse_date("2025-03-01T25:00") is None
    assert parse_date("01.03.2025") is None


def test_parse_datetime_formats():
    assert parse_datetime("2025-03-01T10:20") == datetime(2025, 3, 1, 10, 20)
    assert parse_datetime("2025-03-01 10:20:30") == datetime(2025, 3, 1, 10, 20, 30)
    assert parse_datetime("2025-03-01T10:20:30.5") == datetime(2025, 3, 1, 10, 20, 30, 500000)
    assert parse_datetime("2025-03-01T10:20:30Z").tzinfo == timezone.utc
    assert parse_datetime("2025-03-01T10:20+02:00").utcoffset() == timedelta(hours=2)
    assert parse_datetime("2025-03-01T10:20-05:30").utcoffset() == -timedelta(hours=5, minutes=30)
    assert parse_datetime("2025-03-01") is None
    assert parse_datetime("2025-02-30T10:00") is None


def test_parse_time():
    assert parse_time("07:05") == time(7, 5)
    assert parse_time("23:59:58") == time(23, 59, 58)
    assert parse_time("24:00") is None
    assert parse_time("12:60") is None
    assert parse_time("7:05") is None


def test_compact_date():
    assert compact_date("20250301") == date(2025, 3, 1)
    assert compact_date("20250230") is None
    assert compact_date("18991231") is None
    assert compact_date("21010101") is None
    assert compact_date("2025030") is None
    assert compact_date("2025030a") is None


def test_column_kinds():
    def kind(*values):
        return column_kind(rows_of("c\n" + "\n".join(values) + "\n"), "c")
    assert kind("", "") == "empty"
    assert column_kind(rows_of("c,d\n1,2\n"), "missing") == "empty"
    assert kind("1", "-2", "") == "int"
    assert kind("1", "2.5") == "float"
    assert kind("2025-03-01", "2025/03/02") == "date"
    assert kind("2025-03-01T10:00", "2025-03-02 11:00:05") == "datetime"
    assert kind("2025-03-01T10:00", "2025-03-02") == "date"
    assert kind("08:00", "13:45:10") == "time"
    assert kind("20250301", "20250302") == "date"
    assert kind("20250301", "7") == "int"
    assert kind("1", "a") == "text"
    assert kind("\"1,5\"", "\"2,5\"") == "text"
    assert kind("12345678", "20250230") == "int"


def test_cell_value():
    assert cell_value("", "int") is None
    assert cell_value("7", "int") == 7
    assert cell_value("7.5", "int") is None
    assert cell_value("7", "float") == 7.0 and isinstance(cell_value("7", "float"), float)
    assert cell_value("2025-03-01", "date") == date(2025, 3, 1)
    assert cell_value("20250301", "date") == date(2025, 3, 1)
    assert cell_value("2025-03-01T10:00", "datetime") == datetime(2025, 3, 1, 10)
    assert cell_value("10:00", "time") == time(10)
    assert cell_value(" x ", "text") == "x"
    assert cell_value("x", "empty") is None
    assert cell_value("x", "float") is None


def test_column_names_union_first_seen_without_row_key():
    fixture = Tables({"t": ({"a": "1", ROW_KEY: "1"}, {"b": "2", "a": "3", ROW_KEY: "2"})})
    assert column_names(fixture.rows("t")) == ("a", "b")
    assert column_names(()) == ()


def test_fixture_matches_its_docstring():
    tables = build_fixture()
    hourly, daily = tables.rows("hourly"), tables.rows("daily")
    assert len(hourly) == 237 and len(daily) == 10
    assert column_names(hourly) == ("stamp_day", "slot", "alpha", "beta", "gamma", "idx", "scaled")
    assert column_names(daily) == ("stamp_day", "alpha", "beta", "gamma", "idx")

    def total(rows, column):
        return sum(int(r[column]) for r in rows)
    assert [total(hourly, c) for c in ("alpha", "beta", "gamma")] == [4034, 5460, 9495]
    assert [total(daily, c) for c in ("alpha", "beta", "gamma", "idx")] == [4044, 5460, 9504, 55]
    assert [int(r["alpha"]) for r in daily] == [300, 324, 348, 357, 396, 420, 454, 437, 492, 516]
    assert [int(r["gamma"]) for r in daily] == [852, 876, 900, 895, 948, 972, 1006, 943, 1044, 1068]
    assert sum(1 for r in hourly if int(r["gamma"]) != int(r["alpha"]) + int(r["beta"])) == 1
    assert sum(1 for r in daily if int(r["gamma"]) != int(r["alpha"]) + int(r["beta"])) == 0
    assert next(r for r in daily if r["idx"] == "5")["stamp_day"] == "2025-03-05"
    fifth = next(r for r in hourly if r["idx"] == "5")
    assert (fifth["stamp_day"], fifth["slot"]) == ("2025-03-01", "4")
    assert hourly[0]["scaled"] == "0.25"
    assert "constant 4" in README_TEXT and '"record_count": 240' in METADATA_JSON


def test_find_date_key_fixture():
    tables = build_fixture()
    assert find_date_key(tables, "hourly") == DateKey("hourly", "stamp_day", "slot", False)
    assert find_date_key(tables, "daily") == DateKey("daily", "stamp_day", None, False)
    assert find_date_key(tables, "absent") is None
    key = find_date_key(tables, "hourly")
    row = tables.rows("hourly")[4]
    assert row_date(row, key) == date(2025, 3, 1) and row_subkey(row, key) == "4"
    assert row_subkey(tables.rows("daily")[0], find_date_key(tables, "daily")) is None
    assert row_date({"stamp_day": ""}, key) is None


def test_find_date_key_datetime_column():
    tables = inline("moment,v\n2025-03-01T10:00,1\n2025-03-01T11:30:15,2\n2025-03-02T10:00,3\n")
    key = find_date_key(tables, "t")
    assert key == DateKey("t", "moment", "moment", True)
    assert [row_subkey(r, key) for r in tables.rows("t")] == ["10:00", "11:30:15", "10:00"]
    assert row_date(tables.rows("t")[2], key) == date(2025, 3, 2)
    assert row_subkey({"moment": "garbage"}, key) is None


def test_find_date_key_datetime_one_per_date_has_no_subkey():
    tables = inline("moment,v\n2025-03-01T10:00,1\n2025-03-02T10:00,3\n")
    assert find_date_key(tables, "t") == DateKey("t", "moment", None, True)


def test_find_date_key_without_dates():
    assert find_date_key(inline("a,b\n1,x\n2,y\n"), "t") is None
    assert find_date_key(inline("a\n"), "t") is None


def test_find_date_key_text_subkey_and_none_unique():
    labelled = inline("d,label,v\n2025-03-01,a,5001\n2025-03-01,b,5002\n2025-03-02,a,5003\n")
    assert find_date_key(labelled, "t") == DateKey("t", "d", "label")
    time_sub = inline("d,clock,v\n2025-03-01,08:00,1\n2025-03-01,09:00,2\n")
    assert find_date_key(time_sub, "t").subkey_column == "clock"
    clash = inline("d,label,v\n2025-03-01,a,1\n2025-03-01,a,1\n")
    assert find_date_key(clash, "t") == DateKey("t", "d", None)
    out_of_range = inline("d,n\n2025-03-01,1\n2025-03-01,5000\n")
    assert find_date_key(out_of_range, "t") == DateKey("t", "d", None)


def test_compact_date_column_is_a_key():
    tables = inline("d,v\n20250301,1\n20250302,2\n")
    key = find_date_key(tables, "t")
    assert key == DateKey("t", "d", None)
    assert row_date(tables.rows("t")[0], key) == date(2025, 3, 1)


def test_measure_columns_and_grain():
    tables = build_fixture()
    assert measure_columns(tables, "hourly", find_date_key(tables, "hourly")) == (
        "alpha", "beta", "gamma", "idx", "scaled")
    assert measure_columns(tables, "daily", find_date_key(tables, "daily")) == ("alpha", "beta", "gamma", "idx")
    assert measure_columns(tables, "daily", None) == ("alpha", "beta", "gamma", "idx")
    assert table_grain(tables, "hourly") == 24
    assert table_grain(tables, "daily") == 1
    assert table_grain(inline("a\n1\n"), "t") == 0
    assert table_grain(tables, "absent") == 0


def test_grain_tie_takes_larger():
    tables = inline("d,l\n2025-03-01,a\n2025-03-02,a\n2025-03-02,b\n")
    assert table_grain(tables, "t") == 2


def test_round_half_up_and_fmt_number():
    assert round_half_up(2.675, 2) == 2.68
    assert round_half_up(-2.5, 0) == -3.0
    assert round_half_up(1.0, 2) == 1.0
    assert fmt_number(5) == "5"
    assert fmt_number(2.5) == "2.5"
    assert fmt_number(1e-5) == "0.00001"
    assert fmt_number(1000.0) == "1000.0"


def test_round_half_up_never_raises_on_huge_values():
    assert round_half_up(1e20, 10) == 1e20
    assert round_half_up(1.5e30, 2) == 1.5e30
    assert round_half_up(-1e300, 10) == -1e300
    assert round_half_up(2.675, 2) == 2.68


def test_a_number_of_thousands_of_digits_is_not_a_number():
    assert parse_number("1" * 5000) is None
    assert column_kind(rows_of("v\n" + "1" * 5000 + "\n"), "v") == "text"


def test_subkey_is_the_candidate_that_repeats_across_dates_even_after_a_measure():
    lines = ["d,alpha,slot"]
    for day, offset in (("2025-01-01", 0), ("2025-01-02", 4)):
        lines += [f"{day},{100 + offset + s},{s}" for s in range(4)]
    key = find_date_key(inline("\n".join(lines) + "\n"), "t")
    assert key == DateKey("t", "d", "slot")


def test_subkey_range_and_compact_year_limits_are_settings():
    lines = ["d,slot"]
    for day in ("2025-01-01", "2025-01-02"):
        lines += [f"{day},{s}" for s in (1, 2000)]
    text = "\n".join(lines) + "\n"
    assert find_date_key(inline(text), "t").subkey_column is None
    assert find_date_key(inline(text), "t", TableLimits(max_subkey_int=5000)).subkey_column == "slot"
    assert column_kind(rows_of("v\n20250101\n"), "v") == "date"
    assert column_kind(rows_of("v\n20250101\n"), "v", TableLimits(compact_year_max=2020)) == "int"
    assert compact_date("18500101") is None and compact_date("18500101", TableLimits(compact_year_min=1800))


def test_the_kind_and_the_date_key_are_found_once_inside_a_cache(monkeypatch):
    import genai_skopje.tables.base as base

    tables = inline("d,k,v\n2025-01-01,1,5\n2025-01-01,2,6\n")
    rows = tables.rows("t")
    kinds, keys = [], []
    real_kind, real_key = base._column_kind, base._find_date_key
    monkeypatch.setattr(base, "_column_kind", lambda *args: kinds.append(args[1]) or real_kind(*args))
    monkeypatch.setattr(base, "_find_date_key", lambda *args: keys.append(args[1]) or real_key(*args))
    with fact_cache():
        assert [column_kind(rows, "v"), column_kind(rows, "v"), column_kind(rows, "d")] == ["int", "int", "date"]
        kinds.clear()
        assert find_date_key(tables, "t") == find_date_key(tables, "t") == DateKey("t", "d", "k")
        assert keys == ["t"]
        kinds.clear()
        assert column_kind(rows, "v") == "int"
        assert kinds == []
    # outside the block every call is made
    kinds.clear()
    column_kind(rows, "v")
    column_kind(rows, "v")
    assert kinds == ["v", "v"]
