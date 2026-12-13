from genai_skopje.tables.base import RowRef, TableLimits, Tables
from genai_skopje.tables.inventory import inventory_facts
from tables.fixtures import build_fixture

LIMITS = TableLimits()


def by_name(facts):
    return {f.name: f for f in facts}


def test_rows_and_columns_of_the_fixture():
    facts = inventory_facts(build_fixture(), LIMITS)
    named = by_name(facts)
    assert [f.name for f in facts if f.name.startswith("number of data rows")] == [
        "number of data rows in table hourly", "number of data rows in table daily"]
    rows = named["number of data rows in table hourly"]
    assert rows.value == 237 and rows.unit == "rows"
    assert named["number of data rows in table daily"].value == 10
    assert named["number of columns in table daily"].value == 5
    assert named["number of columns in table daily"].unit == "columns"
    assert named["number of columns in table daily"].note == "stamp_day, alpha, beta, gamma, idx"
    assert named["number of columns in table hourly"].value == 7
    # seven columns, five shown (max_shown), the count stays complete
    assert named["number of columns in table hourly"].note == "stamp_day, slot, alpha, beta, gamma and 2 more"
    assert all(f.topic == "inventory" for f in facts)


def test_column_fact_of_alpha_in_daily():
    fact = by_name(inventory_facts(build_fixture(), LIMITS))["column alpha of table daily"]
    # daily alpha: 300 .. 516, ten different values, none empty
    assert fact.value == "whole numbers from 300 to 516, 10 distinct values, no empty cells"
    assert fact.refs == (RowRef("daily", None, "alpha"),)


def test_date_and_float_columns_are_typed():
    named = by_name(inventory_facts(build_fixture(), LIMITS))
    assert named["column stamp_day of table daily"].value == (
        "dates from 2025-03-01 to 2025-03-10, 10 distinct values, no empty cells")
    # slot 0..23 -> 24 distinct; scaled = alpha / 4, alpha 1 (day 1 slot 0) .. 33 (day 10 slot 23)
    assert named["column slot of table hourly"].value == "whole numbers from 0 to 23, 24 distinct values, no empty cells"
    assert named["column scaled of table hourly"].value == (
        "decimal numbers from 0.25 to 8.25, 33 distinct values, no empty cells")


def test_first_and_last_row():
    named = by_name(inventory_facts(build_fixture(), LIMITS))
    assert named["row 1 of table daily (first row)"].value == "stamp_day=2025-03-01; alpha=300; beta=552; gamma=852; idx=1"
    assert named["row 1 of table daily (first row)"].refs == (RowRef("daily", 1),)
    assert named["row 10 of table daily (last row)"].value == "stamp_day=2025-03-10; alpha=516; beta=552; gamma=1068; idx=10"
    assert named["row 10 of table daily (last row)"].refs == (RowRef("daily", 10),)
    # hourly row 1: day 1 slot 0: alpha 1, beta 0; row 237: day 10 slot 23: alpha 33, beta 46, gamma 79
    assert named["row 1 of table hourly (first row)"].value == (
        "stamp_day=2025-03-01; slot=0; alpha=1; beta=0; gamma=1; idx=1; scaled=0.25")
    assert named["row 237 of table hourly (last row)"].value == (
        "stamp_day=2025-03-10; slot=23; alpha=33; beta=46; gamma=79; idx=237; scaled=8.25")
    assert named["row 237 of table hourly (last row)"].refs == (RowRef("hourly", 237),)


def test_empty_table_has_only_the_rows_fact():
    facts = inventory_facts(Tables.from_csv_texts({"e": "a,b\n"}), LIMITS)
    assert [(f.name, f.value) for f in facts] == [("number of data rows in table e", 0)]


def test_column_with_empties_and_text_column():
    named = by_name(inventory_facts(Tables.from_csv_texts({"t": "a,b\n1,\n,x\n3,y\n"}), LIMITS))
    assert named["column a of table t"].value == "whole numbers from 1 to 3, 2 distinct values, 1 empty cell"
    assert named["column b of table t"].value == "text, 2 distinct values, 1 empty cell"
    assert named["row 1 of table t (first row)"].value == "a=1; b="


def test_all_empty_column_has_no_range():
    named = by_name(inventory_facts(Tables.from_csv_texts({"t": "a,b\n1,\n2,\n"}), LIMITS))
    assert named["column b of table t"].value == "no values, 2 empty cells"


def test_mixed_naive_and_aware_datetimes_give_no_range():
    text = "ts\n2025-01-01T10:00:00\n2025-01-01T11:00:00Z\n"
    named = by_name(inventory_facts(Tables.from_csv_texts({"t": text}), LIMITS))
    assert named["column ts of table t"].value == "date-times, 2 distinct values, no empty cells"


def test_no_tables_no_facts():
    assert inventory_facts(Tables({}), LIMITS) == []


def test_long_row_is_cut_and_every_fact_reads_as_a_sentence():
    from genai_skopje.tables.inventory import render_row, shown
    assert render_row({"a": "x" * 300}, ("a",)).endswith("...") and len(render_row({"a": "x" * 300}, ("a",))) == 240
    assert render_row({"a": "1"}, ("a",)) == "a=1"
    assert shown(["a", "b", "c"], 3) == "a, b, c" and shown(["a", "b", "c"], 2) == "a, b and 1 more"
    line = by_name(inventory_facts(build_fixture(), LIMITS))["row 1 of table daily (first row)"].render("F1")
    assert line == "F1 [inventory] row 1 of table daily (first row): stamp_day=2025-03-01; alpha=300; beta=552; gamma=852; idx=1"
