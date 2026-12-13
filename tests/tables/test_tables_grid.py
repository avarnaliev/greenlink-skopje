from datetime import date

from genai_skopje.tables.base import RowRef, TableLimits, TableMentions, Tables
from genai_skopje.tables.grid import grid_facts, indexed_row_facts, key_facts, mentioned_date_facts
from tables.fixtures import build_fixture

LIMITS = TableLimits()


def by_name(facts):
    return {f.name: f for f in facts}


def inline(text: str, stem: str = "t") -> Tables:
    return Tables.from_csv_texts({stem: text})


# --- keys ---

def test_keys_of_the_fixture():
    named = by_name(key_facts(build_fixture(), LIMITS))
    # daily alpha (300..516) and gamma (852..1068) are all different by the hand list; beta repeats 552
    assert named["columns of table daily whose value is unique in every row"].value == 4
    assert named["columns of table daily whose value is unique in every row"].note == "stamp_day, alpha, gamma, idx"
    # hourly: only the running number idx is unique (gamma = n + 3 * slot repeats, e.g. 4 + 3*2 = 1 + 3*3)
    assert named["columns of table hourly whose value is unique in every row"].value == 1
    assert named["columns of table hourly whose value is unique in every row"].note == "idx"
    assert named["date column of table daily"].value == "stamp_day"
    assert named["column that tells apart the rows of one date in table daily"].value == "none"
    assert named["column that tells apart the rows of one date in table daily"].note == "one row per date"
    assert named["date column of table hourly"].value == "stamp_day"
    assert named["column that tells apart the rows of one date in table hourly"].value == "slot"
    assert all(f.topic == "keys" for f in named.values())


def test_pair_key_only():
    named = by_name(key_facts(inline("a,b\n1,x\n1,y\n2,x\n"), LIMITS))
    assert "columns of table t whose value is unique in every row" not in named
    pairs = named["pairs of columns of table t that together identify every row"]
    assert pairs.value == 1 and pairs.unit == "pairs"
    assert pairs.note == "a + b; no single column is unique"


def test_no_key_at_all():
    named = by_name(key_facts(inline("a,b\n1,x\n1,x\n"), LIMITS))
    pairs = named["pairs of columns of table t that together identify every row"]
    assert pairs.value == 0 and pairs.note == "no single column is unique"


def test_pair_list_is_capped_and_counted():
    text = "a,b,c\n1,1,1\n1,2,2\n2,1,2\n2,2,1\n"  # a+b, a+c and b+c are each four different pairs
    name = "pairs of columns of table t that together identify every row"
    full = by_name(key_facts(inline(text), LIMITS))[name]
    assert full.value == 3 and full.note == "a + b, a + c, b + c; no single column is unique"
    capped = by_name(key_facts(inline(text), TableLimits(max_shown=2)))[name]
    assert capped.value == 3 and capped.note == "a + b, a + c and 1 more; no single column is unique"
    tried = by_name(key_facts(inline(text), TableLimits(max_key_pairs=1)))[name]
    assert tried.value == 1 and tried.note.startswith("a + b;")


def test_empty_cell_disqualifies_a_key():
    named = by_name(key_facts(inline("a,b\n1,x\n,y\n"), LIMITS))
    assert named["columns of table t whose value is unique in every row"].note == "b"


def test_empty_table_has_no_key_facts():
    assert key_facts(inline("a,b\n"), LIMITS) == []


# --- grid ---

def test_hourly_grid():
    named = by_name(grid_facts(build_fixture(), LIMITS))
    assert named["number of distinct dates in table hourly"].value == 10
    assert named["number of distinct dates in table hourly"].unit == "dates"
    assert named["first date in table hourly"].value == "2025-03-01"
    assert named["last date in table hourly"].value == "2025-03-10"
    gaps = named["calendar dates without a row in table hourly between its first and last date"]
    assert gaps.value == 0 and gaps.note == ""
    labels = named["number of distinct slot labels in table hourly"]
    assert labels.value == 24 and labels.unit == "labels" and labels.note == "0-23"
    common = named["usual number of rows per date in table hourly"]
    assert common.value == 24 and common.unit == "rows" and common.note == "on 8 dates"  # two of 10 dates short
    fewer = named["dates of table hourly with fewer rows than the usual 24"]
    assert fewer.value == 2 and fewer.note == "2025-03-04 (22 rows), 2025-03-08 (23 rows)"
    missing = named["missing (date, slot) cells in table hourly"]
    assert missing.value == 3 and missing.unit == "cells"
    assert missing.note == "on 2 dates; 237 cells present"  # 10 * 24 - 237 = 3


def test_daily_grid_has_no_sub_key_facts():
    named = by_name(grid_facts(build_fixture(), LIMITS))
    assert named["number of distinct dates in table daily"].value == 10
    assert not [n for n in named if n.endswith("table daily") and ("labels" in n or "cells" in n or "fewer" in n)]


def test_calendar_gap():
    text = "d,v\n2025-01-01,1\n2025-01-02,2\n2025-01-05,3\n2025-01-07,4\n"
    gaps = by_name(grid_facts(inline(text), LIMITS))["calendar dates without a row in table t between its first and last date"]
    assert gaps.value == 3  # 03, 04 and 06 January
    assert gaps.note == "2025-01-03, 2025-01-04, 2025-01-06"
    capped = by_name(grid_facts(inline(text), TableLimits(max_shown=2)))[
        "calendar dates without a row in table t between its first and last date"]
    assert capped.value == 3 and capped.note == "2025-01-03, 2025-01-04 and 1 more"


def test_text_labels():
    text = "d,t,v\n2025-01-01,am,x\n2025-01-01,pm,y\n2025-01-02,am,z\n"
    named = by_name(grid_facts(inline(text), LIMITS))
    assert named["number of distinct t labels in table t"].value == 2
    assert named["number of distinct t labels in table t"].note == "am, pm"
    assert named["usual number of rows per date in table t"].value == 2  # tie 1 date each: the larger
    assert named["dates of table t with fewer rows than the usual 2"].note == "2025-01-02 (1 rows)"
    assert named["missing (date, t) cells in table t"].value == 1  # 2 dates * 2 labels - 3 cells
    assert named["missing (date, t) cells in table t"].note == "on 1 dates; 3 cells present"


def test_table_without_date_or_without_rows_has_no_grid_facts():
    assert grid_facts(inline("a,b\n1,2\n"), LIMITS) == []
    assert grid_facts(inline("d,v\n"), LIMITS) == []


# --- mentioned dates ---

def test_mentioned_date_with_missing_slots():
    facts = mentioned_date_facts(build_fixture(), TableMentions(dates=(date(2025, 3, 4),)), LIMITS)
    named = by_name(facts)
    assert named["number of rows of table hourly dated 2025-03-04"].value == 22
    present = named["number of slot labels present on 2025-03-04 in table hourly"]
    assert present.value == 22 and present.note == "0-2, 5-23"
    missing = named["number of slot labels missing on 2025-03-04 in table hourly"]
    assert missing.value == 2 and missing.note == "3-4"
    assert named["first slot label on 2025-03-04 in table hourly"].value == "0"
    assert named["last slot label on 2025-03-04 in table hourly"].value == "23"
    assert named["number of rows of table daily dated 2025-03-04"].value == 1
    assert "number of slot labels missing on 2025-03-04 in table daily" not in named
    assert all(f.topic == "grid" for f in facts)


def test_complete_date_has_no_missing_labels():
    named = by_name(mentioned_date_facts(build_fixture(), TableMentions(dates=(date(2025, 3, 1),)), LIMITS))
    missing = named["number of slot labels missing on 2025-03-01 in table hourly"]
    assert missing.value == 0 and missing.note == ""
    assert named["number of rows of table hourly dated 2025-03-01"].value == 24


def test_date_outside_the_table():
    named = by_name(mentioned_date_facts(build_fixture(), TableMentions(dates=(date(2025, 4, 1),)), LIMITS))
    assert named["number of rows of table hourly dated 2025-04-01"].value == 0
    assert named["number of rows of table daily dated 2025-04-01"].value == 0
    assert len(named) == 2


def test_label_list_is_capped_and_gapped():
    text = "d,s,v\n2025-01-01,0,1\n2025-01-01,1,1\n2025-01-01,2,1\n2025-01-01,5,1\n2025-01-02,0,1\n"
    named = by_name(mentioned_date_facts(inline(text), TableMentions(dates=(date(2025, 1, 2),)), LIMITS))
    assert named["number of s labels present on 2025-01-02 in table t"].note == "0"
    missing = named["number of s labels missing on 2025-01-02 in table t"]
    assert missing.value == 3 and missing.note == "1-2, 5"
    named = by_name(grid_facts(inline(text), TableLimits(max_shown=1)))
    labels = named["number of distinct s labels in table t"]
    assert labels.value == 4 and labels.note == "0-2 and 1 more"


def test_mentioned_date_in_table_without_date_key():
    assert mentioned_date_facts(inline("a,b\n1,2\n"), TableMentions(dates=(date(2025, 1, 1),)), LIMITS) == []


# --- indexed rows ---

def test_same_index_means_different_records():
    facts = indexed_row_facts(build_fixture(), TableMentions(indexed=(("idx", "5"),)), LIMITS)
    assert [f.name for f in facts] == ["row 5 of table hourly (idx = 5)", "row 5 of table daily (idx = 5)"]
    # hourly: day 1 holds idx 1..24, so idx 5 is slot 4 (alpha 1 + 4, beta 8, gamma 13, scaled 5 / 4)
    assert facts[0].value == "stamp_day=2025-03-01; slot=4; alpha=5; beta=8; gamma=13; idx=5; scaled=1.25"
    assert facts[0].refs == (RowRef("hourly", 5),)
    assert facts[1].value == "stamp_day=2025-03-05; alpha=396; beta=552; gamma=948; idx=5"
    assert facts[1].refs == (RowRef("daily", 5),)
    assert all(f.topic == "mention" for f in facts)


def test_indexed_column_case_and_number_form():
    facts = indexed_row_facts(build_fixture(), TableMentions(indexed=(("IDX", "5.0"),)), LIMITS)
    assert len(facts) == 2


def test_no_row_with_the_index():
    facts = indexed_row_facts(build_fixture(), TableMentions(indexed=(("idx", "999"),)), LIMITS)
    assert [(f.name, f.value) for f in facts] == [("number of rows of table hourly with idx = 999", 0),
                                                  ("number of rows of table daily with idx = 999", 0)]


def test_unknown_column_gives_nothing():
    assert indexed_row_facts(build_fixture(), TableMentions(indexed=(("nothing", "1"),)), LIMITS) == []


def test_many_rows_with_the_index_are_capped():
    facts = indexed_row_facts(inline("k,v\n1,a\n1,b\n1,c\n"), TableMentions(indexed=(("k", "1"),)),
                              TableLimits(max_mentioned_rows=2))
    assert [f.value for f in facts] == ["k=1; v=a", "k=1; v=b"]
    assert facts[0].note == "3 rows match, the first 2 shown"


def test_compact_labels_ignore_non_ascii_digits():
    from genai_skopje.tables.grid import _compact_labels
    assert _compact_labels({"①", "1"}, 5) == "1, ①"
    assert _compact_labels({"1", "2", "3"}, 5) == "1-3"


def test_indexed_rows_find_columns_whatever_their_case():
    tables = Tables({"a": ({"Day": "2025-01-01", "IDX": "1", "_row": "1"}, {"Day": "2025-01-02", "IDX": "2", "_row": "2"}),
                     "b": ({"idx": "2", "x": "7", "_row": "1"}, {"idx": "3", "x": "8", "_row": "2"})})
    facts = indexed_row_facts(tables, TableMentions(indexed=(("IDX", "2"),)), TableLimits())
    assert [f.name for f in facts] == ["row 2 of table a (IDX = 2)", "row 1 of table b (idx = 2)"]
