from datetime import date

import pytest

from genai_skopje.tables.base import RowRef, TableLimits, TableMentions, Tables
from genai_skopje.tables.mentions import find_mentions, mentioned_row_facts
from tables.fixtures import build_fixture

LIMITS = TableLimits()
PLACES = "code,name,n\nAB12,Alpha Park,1\nCD34,Beta Lake,2\nEF56,Gamma Hill,3\n"


def inline(text: str, stem: str = "t") -> Tables:
    return Tables.from_csv_texts({stem: text})


def by_name(facts):
    return {f.name: f for f in facts}


def test_date_formats_in_order_of_appearance():
    text = ("On 2025-03-01, 2025/03/02, 5 March 2025, 7th Mar 2025, March 9, 2025, Sept 3rd 2025 and Mar 11 2025 "
            "and MARCH 13, 2025.")
    found = find_mentions(text, build_fixture(), LIMITS).dates
    assert found == (date(2025, 3, 1), date(2025, 3, 2), date(2025, 3, 5), date(2025, 3, 7), date(2025, 3, 9),
                     date(2025, 9, 3), date(2025, 3, 11), date(2025, 3, 13))


def test_invalid_and_duplicate_dates():
    tables = build_fixture()
    assert find_mentions("2025-02-30 and 31 April 2025", tables, LIMITS).dates == ()
    assert find_mentions("2025-03-01 and 1 March 2025", tables, LIMITS).dates == (date(2025, 3, 1),)


@pytest.mark.parametrize("text", ["idx 5", "idx #5", "Idx: 5", "idx=5", "the idx no. 5 row", "idx number 5"])
def test_indexed_forms(text):
    assert find_mentions(text, build_fixture(), LIMITS).indexed == (("idx", "5"),)


def test_indexed_unique_and_underscore_matches_space():
    found = find_mentions("idx 5 and idx #5, stamp day 3 and slot 4", build_fixture(), LIMITS).indexed
    assert found == (("idx", "5"), ("stamp_day", "3"), ("slot", "4"))


def test_indexed_needs_a_whole_column_word():
    assert find_mentions("the midx 5", build_fixture(), LIMITS).indexed == ()
    assert find_mentions("idx is high", build_fixture(), LIMITS).indexed == ()


def test_numbers():
    text = "between 3 and 4.5 or -2, also 2025-03-04 and 3"
    assert find_mentions(text, build_fixture(), LIMITS).numbers == ("3", "4.5", "-2", "2025")
    assert find_mentions(text, build_fixture(), TableLimits(max_list=2)).numbers == ("3", "4.5")


def test_keys_of_a_text_key_column():
    found = find_mentions("Compare alpha park with cd34 and ab123 plus zz", inline(PLACES), LIMITS).keys
    assert found == ("Alpha Park", "CD34")  # raw values as in the table, order of appearance; AB12 is not AB123


def test_low_cardinality_text_column_counts_as_key_like():
    table = inline("city,v\nRed,1\nRed,2\nBlue,3\n")
    assert find_mentions("is red bigger", table, LIMITS).keys == ("Red",)
    assert find_mentions("is red bigger", table, TableLimits(max_list=1)).keys == ()


def test_short_and_numeric_values_are_ignored():
    table = inline("name,tag\nAlpha,x\nBeta,7\nGamma,y\n")
    assert find_mentions("x 7 alpha", table, LIMITS).keys == ("Alpha",)


def test_keys_are_capped():
    found = find_mentions("alpha park beta lake gamma hill", inline(PLACES), TableLimits(max_list=2)).keys
    assert found == ("Alpha Park", "Beta Lake")


def test_no_mentions():
    assert find_mentions("nothing here", build_fixture(), LIMITS) == TableMentions()


# --- mentioned rows ---

def test_mentioned_date_rows():
    facts = mentioned_row_facts(build_fixture(), TableMentions(dates=(date(2025, 3, 4),)), LIMITS)
    named = by_name(facts)
    assert named["number of rows of table hourly dated 2025-03-04"].value == 22
    assert named["sum of column alpha over the rows of table hourly dated 2025-03-04"].value == 357
    assert named["sum of column beta over the rows of table hourly dated 2025-03-04"].value == 538
    assert named["sum of column gamma over the rows of table hourly dated 2025-03-04"].value == 895  # 357 + 538
    # idx of day 4 runs 73..94 (72 rows before it): (73 + 94) * 22 / 2 = 1837
    assert named["sum of column idx over the rows of table hourly dated 2025-03-04"].value == 1837
    assert named["sum of column scaled over the rows of table hourly dated 2025-03-04"].value == 89.25  # 357 / 4
    assert "sum of column slot over the rows of table hourly dated 2025-03-04" not in named
    assert named["row 4 of table daily (2025-03-04)"].value == "stamp_day=2025-03-04; alpha=357; beta=538; gamma=895; idx=4"
    assert named["row 4 of table daily (2025-03-04)"].refs == (RowRef("daily", 4),)
    assert all(f.topic == "mention" for f in facts)


def test_mentioned_date_outside_the_tables():
    named = by_name(mentioned_row_facts(build_fixture(), TableMentions(dates=(date(2025, 4, 1),)), LIMITS))
    assert named["number of rows of table hourly dated 2025-04-01"].value == 0
    assert named["number of rows of table daily dated 2025-04-01"].value == 0
    assert len(named) == 2


def test_sum_is_exact_for_decimals():
    text = "d,s,v\n2025-01-01,0,0.1\n2025-01-01,1,0.2\n"
    named = by_name(mentioned_row_facts(inline(text), TableMentions(dates=(date(2025, 1, 1),)), LIMITS))
    assert named["sum of column v over the rows of table t dated 2025-01-01"].value == 0.3  # 0.1 + 0.2 as decimals, not 0.30000000000000004


def test_one_row_per_date_rows_are_capped():
    text = "d,v\n2025-01-01,1\n"
    named = by_name(mentioned_row_facts(inline(text), TableMentions(dates=(date(2025, 1, 1),)), LIMITS))
    assert named["row 1 of table t (2025-01-01)"].value == "d=2025-01-01; v=1"


def test_mentioned_key_rows():
    facts = mentioned_row_facts(inline(PLACES), TableMentions(keys=("CD34",)), LIMITS)
    assert [(f.name, f.value, f.refs) for f in facts] == [
        ("row 2 of table t (matches CD34)", "code=CD34; name=Beta Lake; n=2", (RowRef("t", 2),))]


def test_mentioned_key_matches_any_column_case_insensitively_in_every_table():
    tables = Tables.from_csv_texts({"a": PLACES, "b": "label,v\nbeta lake,9\n"})
    facts = mentioned_row_facts(tables, TableMentions(keys=("Beta Lake",)), LIMITS)
    assert [f.value for f in facts] == ["code=CD34; name=Beta Lake; n=2", "label=beta lake; v=9"]


def test_mentioned_key_rows_are_capped_with_count():
    table = inline("k,v\nred,1\nred,2\nred,3\n")
    facts = mentioned_row_facts(table, TableMentions(keys=("red",)), TableLimits(max_mentioned_rows=2))
    assert len(facts) == 2 and facts[0].note == "3 rows match, the first 2 shown"


def test_unmatched_key_and_no_mentions_give_nothing():
    assert mentioned_row_facts(inline(PLACES), TableMentions(keys=("zzz",)), LIMITS) == []
    assert mentioned_row_facts(inline(PLACES), TableMentions(), LIMITS) == []


def test_forty_mentioned_dates_and_indexes_give_at_most_max_mentions_of_each():
    from genai_skopje.tables.grid import indexed_row_facts, mentioned_date_facts
    fix = build_fixture()
    limits = TableLimits()
    assert limits.max_mentions == 8
    days = [date(2025, 1, 1).toordinal() + i for i in range(40)]
    text = " ".join(date.fromordinal(d).isoformat() for d in days) + " " + " ".join(f"idx {n}" for n in range(1, 21))
    mentions = find_mentions(text, fix, limits)
    assert len(mentions.dates) == 8 and mentions.dates[0] == date(2025, 1, 1)
    assert len(mentions.indexed) == 8
    wide = TableMentions(dates=tuple(date.fromordinal(d) for d in days),
                         indexed=tuple(("idx", str(n)) for n in range(1, 21)))
    for facts in (mentioned_row_facts(fix, wide, limits), mentioned_date_facts(fix, wide, limits)):
        assert len({n for f in facts for n in [x for x in f.name.split() if x.startswith("2025-")]}) == 8
    assert len({f.name for f in indexed_row_facts(fix, wide, limits)}) <= 2 * 8

