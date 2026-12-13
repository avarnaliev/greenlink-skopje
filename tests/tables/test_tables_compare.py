from dataclasses import replace

from genai_skopje.tables.base import Feed, RowRef, TableLimits, Tables
from genai_skopje.tables.compare import agreement_facts, extreme_facts, identity_facts
from tables.fixtures import build_fixture

LIMITS = TableLimits()


def by_name(facts, name):
    found = [f for f in facts if f.name == name]
    assert len(found) == 1, (name, [f.name for f in facts])
    return found[0]


def pair(a: str, b: str) -> Tables:
    return Tables.from_csv_texts({"a": a, "b": b})


# ---------------------------------------------------------------- agreement


def test_agreement_totals_of_the_fixture():
    facts = agreement_facts(build_fixture(), LIMITS)
    assert all(f.topic == "agreement" for f in facts)
    assert by_name(facts, "total of alpha in table daily").value == 4044
    assert by_name(facts, "total of alpha in table hourly").value == 4034
    assert by_name(facts, "total of beta in table daily").value == 5460
    assert by_name(facts, "total of beta in table hourly").value == 5460
    assert by_name(facts, "total of gamma in table daily").value == 9504
    assert by_name(facts, "total of gamma in table hourly").value == 9495
    assert by_name(facts, "total of idx in table daily").value == 55
    assert by_name(facts, "total of idx in table hourly").value == 237 * 238 // 2
    assert by_name(facts, "total of alpha in table daily").refs == (RowRef("daily", None, "alpha"),)


def test_agreement_alpha_differs_on_one_date():
    facts = agreement_facts(build_fixture(), LIMITS)
    fact = by_name(facts, "dates where the daily sum of alpha differs between table daily and table hourly")
    assert (fact.value, fact.unit) == (1, "dates")
    assert fact.note == "daily vs hourly: 2025-03-07: 454 vs 444 (diff 10)"


def test_agreement_gamma_differs_on_two_dates():
    facts = agreement_facts(build_fixture(), LIMITS)
    fact = by_name(facts, "dates where the daily sum of gamma differs between table daily and table hourly")
    assert fact.value == 2
    assert fact.note == "daily vs hourly: 2025-03-06: 972 vs 973 (diff -1); 2025-03-07: 1006 vs 996 (diff 10)"


def test_agreement_beta_agrees_on_all_dates():
    facts = agreement_facts(build_fixture(), LIMITS)
    fact = by_name(facts, "dates where the daily sum of beta differs between table daily and table hourly")
    assert (fact.value, fact.unit) == (0, "dates")
    assert fact.note == "the daily sums agree on all 10 shared dates"


def test_agreement_idx_differs_on_every_date():
    facts = agreement_facts(build_fixture(), LIMITS)
    assert by_name(facts, "dates where the daily sum of idx differs between table daily and table hourly").value == 10


def test_agreement_fixture_has_no_dates_in_only_one_table():
    facts = agreement_facts(build_fixture(), LIMITS)
    fact = by_name(facts, "dates present in only one of table daily and table hourly, judged by alpha")
    assert fact.value == 0 and fact.note == "" and fact.unit == "dates"


def test_agreement_dates_in_only_one_table():
    tables = pair("d,v\n2025-01-01,1\n2025-01-02,5\n2025-01-03,7\n", "d,v\n2025-01-02,5\n2025-01-03,7\n2025-01-04,9\n")
    facts = agreement_facts(tables, LIMITS)
    assert by_name(facts, "dates where the daily sum of v differs between table a and table b").value == 0
    only = by_name(facts, "dates present in only one of table a and table b, judged by v")
    assert only.value == 2
    assert only.note == "2025-01-01; 2025-01-04"
    assert by_name(facts, "total of v in table a").value == 13
    assert by_name(facts, "total of v in table b").value == 21


def test_agreement_no_shared_measure_gives_nothing():
    tables = pair("d,p\n2025-01-01,1\n", "d,q\n2025-01-01,1\n")
    assert agreement_facts(tables, LIMITS) == []


def test_agreement_needs_a_date_key_in_both_tables():
    tables = pair("x,v\nu,1\nw,2\n", "d,v\n2025-01-01,1\n")
    assert agreement_facts(tables, LIMITS) == []


def test_agreement_float_rounding_noise_is_no_difference():
    tables = pair("d,v\n2025-01-01,0.1\n2025-01-02,0.2\n", "d,v\n2025-01-01,0.100000000001\n2025-01-02,0.2\n")
    facts = agreement_facts(tables, LIMITS)
    assert by_name(facts, "dates where the daily sum of v differs between table a and table b").value == 0
    assert abs(by_name(facts, "total of v in table a").value - 0.3) < 1e-12


def test_agreement_float_real_difference_is_reported():
    tables = pair("d,v\n2025-01-01,0.5\n2025-01-02,1.5\n", "d,v\n2025-01-01,0.7\n2025-01-02,1.5\n")
    facts = agreement_facts(tables, LIMITS)
    fact = by_name(facts, "dates where the daily sum of v differs between table a and table b")
    assert fact.value == 1
    assert fact.note == "a vs b: 2025-01-01: 0.5 vs 0.7 (diff -0.2)"


def test_agreement_list_is_capped_but_count_is_complete():
    days = [f"2025-01-0{n}" for n in range(1, 6)]
    left = "d,v\n" + "".join(f"{d},1\n" for d in days)
    right = "d,v\n" + "".join(f"{d},2\n" for d in days)
    facts = agreement_facts(pair(left, right), replace(LIMITS, max_shown=2))
    fact = by_name(facts, "dates where the daily sum of v differs between table a and table b")
    assert fact.value == 5
    assert fact.note == "a vs b: 2025-01-01: 1 vs 2 (diff -1); 2025-01-02: 1 vs 2 (diff -1); and 3 more"


def test_agreement_names_are_compared_case_insensitively():
    rows_a = tuple({"d": f"2025-01-0{n}", "V": str(n), "_row": str(n)} for n in (1, 2))
    rows_b = tuple({"d": f"2025-01-0{n}", "v": str(n), "_row": str(n)} for n in (1, 2))
    facts = agreement_facts(Feed({"a": rows_a, "b": rows_b}), LIMITS)
    assert by_name(facts, "total of V in table a").value == 3
    assert by_name(facts, "total of v in table b").value == 3
    assert by_name(facts, "dates where the daily sum of V differs between table a and table b").value == 0


def test_agreement_empty_input():
    assert agreement_facts(Tables({}), LIMITS) == []


# ---------------------------------------------------------------- identity


def identities(facts):
    return {f.name for f in facts}


def test_identity_exact_set_on_the_fixture():
    facts = identity_facts(build_fixture(), LIMITS)
    assert all(f.topic == "identity" for f in facts)
    assert identities(facts) == {"rows of table hourly where gamma = alpha + beta does not hold",
                                 "rows of table daily where gamma = alpha + beta does not hold"}


def test_identity_hourly_fails_in_one_row():
    fact = by_name(identity_facts(build_fixture(), LIMITS),
                   "rows of table hourly where gamma = alpha + beta does not hold")
    # row 131 = 94 rows of days 1-4 and 5.. : 72 + 22 + 24 + 13 (day 6, slot 12); alpha 18, beta 24, gamma 43
    assert (fact.value, fact.unit) == (1, "rows")
    assert fact.note == "1 of 237 rows with all three values: row 131 (alpha=18, beta=24, gamma=43)"
    assert fact.refs == (RowRef("hourly", None, "gamma"), RowRef("hourly", 131, "gamma"))


def test_identity_daily_holds_in_all_rows():
    fact = by_name(identity_facts(build_fixture(), LIMITS),
                   "rows of table daily where gamma = alpha + beta does not hold")
    assert fact.value == 0
    assert fact.note == "it holds in all 10 rows with all three values"


def test_identity_all_zero_column_is_excluded():
    # without the exclusion, y = x + z would hold (z is all 0)
    tables = Tables.from_csv_texts({"t": "x,z,y\n1,0,1\n2,0,2\n3,0,3\n"})
    assert identity_facts(tables, LIMITS) == []


def test_identity_below_the_share_is_not_reported():
    rows = "".join(f"{i},100,{100 + i if i <= 8 else 0}\n" for i in range(1, 11))
    assert identity_facts(Tables.from_csv_texts({"t": "a,b,c\n" + rows}), LIMITS) == []


def test_identity_exactly_on_the_share_is_reported():
    rows = "".join(f"{i},100,{100 + i if i <= 9 else 0}\n" for i in range(1, 11))
    facts = identity_facts(Tables.from_csv_texts({"t": "a,b,c\n" + rows}), LIMITS)
    assert [f.name for f in facts] == ["rows of table t where c = a + b does not hold"]
    assert facts[0].value == 1
    assert facts[0].note == "1 of 10 rows with all three values: row 10 (a=10, b=100, c=0)"


def test_identity_failing_rows_are_capped():
    rows = "".join(f"{i},100,{100 + i if i <= 7 else 0}\n" for i in range(1, 11))
    limits = replace(LIMITS, max_shown=2, identity_min_share=0.5)
    fact = identity_facts(Tables.from_csv_texts({"t": "a,b,c\n" + rows}), limits)[0]
    assert fact.value == 3
    assert fact.note == ("3 of 10 rows with all three values: row 8 (a=8, b=100, c=0); row 9 (a=9, b=100, c=0); "
                         "and 1 more")
    assert fact.refs == (RowRef("t", None, "c"), RowRef("t", 8, "c"), RowRef("t", 9, "c"))


def test_identity_rows_with_a_missing_value_are_not_counted():
    tables = Tables.from_csv_texts({"t": "a,b,c\n1,2,3\n4,,9\n5,6,11\n"})
    fact = identity_facts(tables, LIMITS)[0]
    assert fact.value == 0 and fact.note == "it holds in all 2 rows with all three values"


def test_identity_column_cap():
    tables = Tables.from_csv_texts({"t": "a,b,c\n1,2,3\n2,3,5\n"})
    assert identity_facts(tables, replace(LIMITS, max_identity_columns=2)) == []
    assert len(identity_facts(tables, replace(LIMITS, max_identity_columns=3))) == 1


def test_identity_float_columns_are_ignored():
    tables = Tables.from_csv_texts({"t": "a,b,c\n1.5,2,3.5\n2.5,3,5.5\n"})
    assert identity_facts(tables, LIMITS) == []


def test_identity_empty_input():
    assert identity_facts(Tables({}), LIMITS) == []
    assert identity_facts(Tables.from_csv_texts({"t": "a,b,c\n"}), LIMITS) == []


# ---------------------------------------------------------------- extremes


def test_extremes_only_of_the_coarsest_table():
    facts = extreme_facts(build_fixture(), LIMITS)
    assert all(f.topic == "extreme" for f in facts)
    assert len(facts) == 16  # per measure: the extreme and, as a fact of its own, the short row it sits in
    assert all("table daily" in f.name for f in facts)


def test_extremes_alpha_gamma_idx_of_daily():
    facts = extreme_facts(build_fixture(), LIMITS)
    low = by_name(facts, "smallest alpha in table daily")
    assert low.value == 300 and low.refs == (RowRef("daily", 1, "alpha"),)
    assert low.note == "at row 1, date 2025-03-01"
    high = by_name(facts, "largest alpha in table daily")
    assert high.value == 516 and high.refs == (RowRef("daily", 10, "alpha"),)
    assert high.note == "at row 10, date 2025-03-10"
    row = by_name(facts, "the row of table daily with the largest alpha (row 10, date 2025-03-10)")
    assert row.value == "stamp_day=2025-03-10, alpha=516, beta=552, gamma=1068, idx=10"
    assert by_name(facts, "smallest gamma in table daily").value == 852
    assert by_name(facts, "largest gamma in table daily").value == 1068
    assert by_name(facts, "smallest idx in table daily").value == 1
    assert by_name(facts, "largest idx in table daily").value == 10


def test_extremes_beta_minimum_is_unique_maximum_is_tied():
    facts = extreme_facts(build_fixture(), LIMITS)
    low = by_name(facts, "smallest beta in table daily")
    assert low.value == 506 and low.refs == (RowRef("daily", 8, "beta"),)
    assert "tied" not in low.note
    high = by_name(facts, "largest beta in table daily")
    assert high.value == 552 and high.refs == (RowRef("daily", 1, "beta"),)
    assert high.note == ("at row 1, date 2025-03-01; tied with 7 other rows: 2025-03-02; 2025-03-03; 2025-03-05; "
                         "2025-03-06; 2025-03-07; and 2 more")


def test_extremes_tie_list_is_capped():
    facts = extreme_facts(build_fixture(), replace(LIMITS, max_shown=3))
    high = by_name(facts, "largest beta in table daily")
    assert high.note.endswith("tied with 7 other rows: 2025-03-02; 2025-03-03; 2025-03-05; and 4 more")


def test_extreme_row_is_left_out_when_it_is_long():
    tables = Tables.from_csv_texts({"t": "v,text\n1," + "x" * 200 + "\n2,y\n"})
    names = sorted(f.name for f in extreme_facts(tables, LIMITS))
    assert names == ["largest v in table t", "smallest v in table t",
                     "the row of table t with the largest v (row 2)"]


def test_extreme_tie_of_two_rows_reads_as_one_other_row():
    tables = Tables.from_csv_texts({"t": "x\n5\n5\n"})
    assert by_name(extreme_facts(tables, LIMITS), "largest x in table t").note == "at row 1; tied with 1 other row: row 2"


def test_extremes_without_a_date_key_cover_every_table():
    tables = pair("x,y\n3,1\n9,2\n5,2\n", "z\n4\n-2\n")
    facts = extreme_facts(tables, LIMITS)
    assert by_name(facts, "smallest x in table a").value == 3
    assert by_name(facts, "largest x in table a").value == 9
    assert by_name(facts, "smallest y in table a").value == 1
    high_y = by_name(facts, "largest y in table a")
    assert high_y.value == 2 and high_y.refs == (RowRef("a", 2, "y"),)
    assert high_y.note == "at row 2; tied with 1 other row: row 3"
    assert by_name(facts, "smallest z in table b").value == -2
    assert by_name(facts, "largest z in table b").refs == (RowRef("b", 1, "z"),)
    assert len(facts) == 12


def test_extremes_float_and_empty_cells():
    tables = Tables.from_csv_texts({"t": "v\n2.5\n\n-1.25\n"})
    facts = extreme_facts(tables, LIMITS)
    assert by_name(facts, "smallest v in table t").value == -1.25
    assert by_name(facts, "largest v in table t").value == 2.5


def test_extremes_table_without_measures_or_rows():
    assert extreme_facts(Tables({}), LIMITS) == []
    assert extreme_facts(Tables.from_csv_texts({"t": "name\nx\ny\n"}), LIMITS) == []


def test_identity_counting_stops_once_the_share_cannot_be_met():
    from genai_skopje.tables.compare import _identity_fact

    class Counting(list):
        seen = 0

        def __iter__(self):
            for item in super().__iter__():
                Counting.seen += 1
                yield item

    n = 1000
    data = {"a": Counting([1] * n), "b": Counting([1] * n), "c": Counting([5] * n)}  # fails in every row
    assert _identity_fact("t", (), data, ("a", "b", "c"), TableLimits()) == []
    assert Counting.seen < 3 * 200  # at most 10% of 1000 rows may fail: stopped just after 100 failures
