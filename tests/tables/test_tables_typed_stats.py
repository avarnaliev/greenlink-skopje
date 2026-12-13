from datetime import date

from tables.fixtures import build_fixture

from genai_skopje.tables import typed_stats
from genai_skopje.tables.base import TableLimits, Tables
from genai_skopje.tables.typed_stats import STATS_TYPES
from genai_skopje.tables.typedbase import PartQuery, TypedContext

# Coarse table: one row per date; total = a + b in every row.
DAYS = """day,flag,kind,a,b,total
2024-01-10,1,x,10,5,15
2024-02-15,0,y,20,10,30
2024-12-31,1,x,5,5,10
2025-01-05,0,x,30,10,40
2025-02-20,1,y,15,15,30
2025-03-01,1,x,60,20,80
"""

# Fine table: one row per date and hour; the flag belongs to the date; some hours are missing.
HOURS = """day,hour,flag,total
2024-01-10,08:00,1,4
2024-01-10,09:00,1,6
2024-01-10,10:00,1,5
2024-02-15,08:00,0,12
2024-02-15,09:00,0,18
2024-12-31,08:00,1,3
2024-12-31,10:00,1,7
2025-01-05,08:00,0,15
2025-01-05,09:00,0,15
2025-01-05,10:00,0,10
2025-02-20,08:00,1,10
2025-02-20,09:00,1,10
2025-02-20,10:00,1,10
2025-03-01,08:00,1,30
2025-03-01,09:00,1,50
"""


def ctx() -> TypedContext:
    return TypedContext(Tables.from_csv_texts({"days": DAYS, "hours": HOURS}))


def q(**kwargs) -> PartQuery:
    return PartQuery("part", **kwargs)


def run(name: str, context: TypedContext, **kwargs):
    return STATS_TYPES[name](context, q(**kwargs))


def test_the_tables_have_the_expected_shape():
    c = ctx()
    assert c.coarse() == "days" and c.fine() == "hours" and c.key("hours").subkey_column == "hour"


def test_registry_has_every_type():
    assert set(STATS_TYPES) == {"group_total_change", "conditional_stats", "mean_by_flag",
                                "argmax_group_mean_by_flag", "month_max", "extreme_date", "two_denominators",
                                "mean_vs_padded", "weighted_budget"}


def test_every_type_gives_nothing_without_date_tables_and_never_raises():
    plain = TypedContext(Tables.from_csv_texts({"plain": "a,b\n1,2\n"}))
    for name, fn in STATS_TYPES.items():
        assert fn(plain, q()) == [], name
    for name, fn in STATS_TYPES.items():
        assert isinstance(fn(ctx(), q()), list), name


def test_a_failing_function_gives_no_facts():
    def broken(context, query):
        raise ValueError("boom")
    assert typed_stats._safe(broken)(ctx(), q()) == []


# ---------------------------------------------------------------- group_total_change


def test_group_total_change_from_the_first_named_year():
    facts = run("group_total_change", ctx(), measures=("total",), years=(2024, 2025))
    assert facts[0].value == (150 - 55) / 55 * 100
    assert "172.73 percent" in facts[0].sentence and "from 2024 (55) to 2025 (150)" in facts[0].sentence
    assert [f.value for f in facts[1:3]] == [55, 150]
    checks = [f for f in facts if f.topic == "check"]
    assert [f.value for f in checks] == [55, 150] and "equals" in checks[0].sentence


def test_group_total_change_baseline_is_the_first_named():
    facts = run("group_total_change", ctx(), measures=("total",), years=(2025, 2024), decimals=1)
    assert abs(facts[0].value - (55 - 150) / 150 * 100) < 1e-9
    assert "-63.3 percent" in facts[0].sentence


def test_group_total_change_without_years_uses_the_earliest_and_the_next():
    facts = run("group_total_change", ctx())
    assert "from 2024" in facts[0].sentence and facts[0].value == (150 - 55) / 55 * 100


def test_group_total_change_baseline_zero_is_undefined():
    tables = Tables.from_csv_texts({"d": "day,v\n2024-01-01,0\n2025-01-01,5\n"})
    facts = STATS_TYPES["group_total_change"](TypedContext(tables), q(years=(2024, 2025)))
    assert facts[0].value == "undefined" and "undefined" in facts[0].sentence


def test_group_total_change_unknown_or_single_year_has_no_change():
    only = run("group_total_change", ctx(), years=(2030,))
    assert only[0].topic == "total"
    last = run("group_total_change", ctx(), years=(2025,))
    assert last[0].topic == "total"
    assert run("group_total_change", ctx(), years=(2024, 2030))[0].topic == "total"


def test_group_total_change_check_differs_when_the_fine_total_differs():
    tables = Tables.from_csv_texts({
        "days": "day,v\n2024-01-01,10\n2025-01-01,20\n",
        "hours": "day,hour,v\n2024-01-01,08:00,4\n2024-01-01,09:00,5\n2025-01-01,08:00,20\n2025-01-01,09:00,0\n"})
    facts = STATS_TYPES["group_total_change"](TypedContext(tables), q(measures=("v",)))
    checks = [f for f in facts if f.topic == "check"]
    assert "differs from" in checks[0].sentence and checks[0].value == 9


# ---------------------------------------------------------------- conditional_stats


def test_conditional_stats_in_the_coarse_table():
    facts = run("conditional_stats", ctx(), measures=("total",), codes=(("kind", "x"),))
    assert facts[0].value == 4 and facts[0].topic == "count"
    mean, low, high, rows = facts[1:5]
    assert mean.value == 36.25 and "36.25" in mean.sentence
    assert (low.value, high.value) == (10, 80)
    assert "2024-01-10: 15" in rows.sentence and "2025-03-01: 80" in rows.sentence


def test_conditional_stats_in_the_fine_table_lists_no_rows_above_five():
    fixture = TypedContext(build_fixture())
    facts = STATS_TYPES["conditional_stats"](fixture, q(measures=("alpha",), codes=(("slot", "12"),)))
    assert facts[0].value == 10
    assert [f.value for f in facts[1:4]] == [17.5, 13, 22]
    assert len(facts) == 4


def test_conditional_stats_no_match_or_unknown_column():
    none = run("conditional_stats", ctx(), measures=("total",), codes=(("kind", "zzz"),))
    assert [f.value for f in none] == [0] and none[0].topic == "count"
    assert run("conditional_stats", ctx(), codes=(("missing", "1"),)) == []


def test_conditional_stats_numeric_code_matches_numerically_and_lists_fine_rows():
    facts = run("conditional_stats", ctx(), measures=("total",), codes=(("flag", "0.0"),))
    fine, coarse = facts[0], [f for f in facts if "days" in f.name][0]
    assert fine.value == 5 and coarse.value == 2
    listing = [f for f in facts if f.topic == "rows" and "hours" in f.name][0]
    assert "2024-02-15 08:00: 12" in listing.sentence


# ---------------------------------------------------------------- mean_by_flag


def test_mean_by_flag_both_values_one_first():
    facts = run("mean_by_flag", ctx(), measures=("total",), flags=("flag",))
    assert [f.value for f in facts] == [33.75, 35]
    assert "4 dates with flag = 1" in facts[0].sentence and "33.75" in facts[0].sentence


def test_mean_by_flag_needs_a_flag_in_the_coarse_table():
    assert run("mean_by_flag", ctx(), measures=("total",)) == []
    assert run("mean_by_flag", ctx(), measures=("total",), flags=("nope",)) == []
    assert run("mean_by_flag", ctx(), measures=("nope",), flags=("flag",))[0].topic == "mean"


# ---------------------------------------------------------------- argmax_group_mean_by_flag


def test_argmax_group_mean_by_flag():
    facts = run("argmax_group_mean_by_flag", ctx(), measures=("total",), flags=("flag",))
    assert facts[0].value == "09:00" and "highest" in facts[0].sentence and "flag = 1" in facts[0].name
    assert "(mean 22 over 3 rows)" in facts[0].sentence
    runner = [f for f in facts if f.topic == "runner_up" and "flag = 1" in f.name][0]
    assert runner.value == "08:00" and "11.75" in runner.sentence
    details = [f for f in facts if f.topic in ("mean", "count") and "flag = 1" in f.name]
    assert [f.value for f in details] == [22, 3]
    other = [f for f in facts if "flag = 0" in f.name and f.topic == "argmax"][0]
    assert other.value == "09:00"
    assert [f for f in facts if "flag = 0" in f.name and f.topic == "mean"][0].value == 16.5


def test_argmax_group_mean_by_flag_lowest():
    facts = run("argmax_group_mean_by_flag", ctx(), measures=("total",), flags=("flag",), extreme="min")
    assert facts[0].value == "10:00" and "lowest" in facts[0].sentence
    assert "7.33" in facts[0].sentence
    mean = [f for f in facts if f.topic == "mean" and "flag = 1" in f.name][0]
    assert abs(mean.value - 22 / 3) < 1e-12
    assert [f for f in facts if f.topic == "runner_up" and "flag = 1" in f.name][0].value == "08:00"


def test_argmax_group_mean_by_flag_reads_the_flag_of_the_date_from_the_coarse_table():
    tables = Tables.from_csv_texts({
        "days": "day,flag,total\n2024-01-01,1,9\n2024-01-02,0,9\n",
        "hours": "day,hour,v\n2024-01-01,08:00,2\n2024-01-01,09:00,8\n2024-01-02,08:00,5\n2024-01-02,09:00,1\n"})
    facts = STATS_TYPES["argmax_group_mean_by_flag"](TypedContext(tables), q(measures=("v",), flags=("flag",)))
    assert facts[0].value == "09:00" and facts[0].name.endswith("flag = 1")
    assert [f for f in facts if f.topic == "runner_up" and f.name.endswith("flag = 1")][0].value == "08:00"
    zero = [f for f in facts if f.topic == "argmax" and f.name.endswith("flag = 0")][0]
    assert zero.value == "08:00"


def test_argmax_group_mean_by_flag_without_a_flag_gives_nothing():
    assert run("argmax_group_mean_by_flag", ctx(), measures=("total",)) == []
    assert run("argmax_group_mean_by_flag", ctx(), measures=("total",), flags=("nope",)) == []


# ---------------------------------------------------------------- month_max


def test_month_max_of_a_year():
    facts = run("month_max", ctx(), measures=("total",), years=(2024,))
    assert facts[0].value == "February" and facts[1].value == 30
    assert "30" in facts[0].sentence and facts[2].value == "January"


def test_month_max_other_year_and_smallest():
    assert run("month_max", ctx(), measures=("total",), years=(2025,))[0].value == "March"
    low = run("month_max", ctx(), measures=("total",), years=(2024,), extreme="min")
    assert low[0].value == "December" and low[1].value == 10 and "smallest" in low[0].sentence


def test_month_max_over_all_years_names_the_year():
    facts = run("month_max", ctx(), measures=("total",))
    assert facts[0].value == "March 2025" and facts[1].value == 80


def test_month_max_single_month_has_no_runner_up_and_no_data_gives_nothing():
    tables = Tables.from_csv_texts({"d": "day,v\n2024-05-01,3\n2024-05-02,4\n"})
    facts = STATS_TYPES["month_max"](TypedContext(tables), q(measures=("v",)))
    assert [f.value for f in facts] == ["May", 7]
    assert run("month_max", ctx(), measures=("total",), years=(1999,)) == []


# ---------------------------------------------------------------- extreme_date


def test_extreme_date_max_with_components_and_fine_rows():
    facts = run("extreme_date", ctx(), measures=("total",))
    assert facts[0].value == "2025-03-01" and facts[1].value == 80
    rows, a, b = facts[2], facts[3], facts[4]
    assert (a.value, b.value) == (60, 20)
    assert "75 percent" in a.sentence and "fraction of 0.75" in a.sentence and "25 percent" in b.sentence
    assert rows.value == 2 and "08:00, 09:00" in rows.sentence


def test_extreme_date_min_and_default_measure():
    facts = run("extreme_date", ctx(), extreme="min")
    assert facts[0].value == "2024-12-31" and facts[1].value == 10 and "smallest" in facts[0].sentence
    assert facts[2].name == "rows of hours on 2024-12-31" and "50 percent" in facts[3].sentence


def test_extreme_date_lists_ties_and_skips_components_without_identity():
    tables = Tables.from_csv_texts({"d": "day,v\n2024-05-01,3\n2024-05-02,9\n2024-05-03,9\n"})
    facts = STATS_TYPES["extreme_date"](TypedContext(tables), q(measures=("v",)))
    assert facts[0].value == "2024-05-02, 2024-05-03" and "tie" in facts[0].sentence
    assert len(facts) == 2


def test_extreme_date_zero_value_has_no_shares_and_missing_measure_gives_nothing():
    tables = Tables.from_csv_texts({"d": "day,a,b,c\n2024-05-01,0,0,0\n"})
    assert len(STATS_TYPES["extreme_date"](TypedContext(tables), q())) == 2
    no_numbers = Tables.from_csv_texts({"d": "day,t\n2024-05-01,x\n"})
    assert STATS_TYPES["extreme_date"](TypedContext(no_numbers), q()) == []


# ---------------------------------------------------------------- two_denominators


def test_two_denominators_for_flag_one():
    facts = run("two_denominators", ctx(), measures=("total",), labels=("09:00",), flags=("flag",))
    assert facts[0].value == 22 and "3 recorded rows" in facts[0].sentence
    assert facts[1].value == 16.5 and "4 dates" in facts[1].sentence
    assert [f.value for f in facts[2:5]] == [4, 3, 66]
    assert facts[5].value == 1 and "2024-12-31" in facts[5].sentence


def test_two_denominators_code_picks_the_flag_value():
    facts = run("two_denominators", ctx(), measures=("total",), labels=("10:00",), flags=("flag",),
                codes=(("flag", "0"),))
    assert facts[0].value == 10 and facts[1].value == 5
    assert facts[-1].value == 1 and "2024-02-15" in facts[-1].sentence


def test_two_denominators_label_never_recorded_and_missing_inputs():
    facts = run("two_denominators", ctx(), measures=("total",), labels=("zz",), flags=("flag",))
    assert facts[0].value == 0 and "over the dates" in facts[0].name and facts[-1].value == 4
    assert run("two_denominators", ctx(), measures=("total",), labels=("09:00",)) == []
    assert run("two_denominators", ctx(), measures=("total",), flags=("flag",)) == []
    assert run("two_denominators", ctx(), measures=("total",), labels=("09:00",), flags=("flag",),
               codes=(("flag", "7"),)) == []


# ---------------------------------------------------------------- mean_vs_padded

PAD_FINE = ("day,hour,v\n2025-05-01,08:00,4\n2025-05-01,09:00,8\n"
            "2025-05-02,08:00,1\n2025-05-02,09:00,2\n2025-05-02,10:00,3\n")


def match_q(**kwargs) -> PartQuery:
    return PartQuery("Which mean equals the coarse value?", **kwargs)


def padded(avg: str) -> TypedContext:
    return TypedContext(Tables.from_csv_texts({"days": f"day,avg\n2025-05-01,{avg}\n2025-05-02,2\n",
                                               "hours": PAD_FINE}))


def test_mean_vs_padded_matches_the_padded_mean():
    facts = STATS_TYPES["mean_vs_padded"](padded("4.00"), match_q(dates=(date(2025, 5, 1),), measures=("v",)))
    assert facts[0].value == "padded"
    assert facts[1].value == "10:00"
    assert facts[2].value == 6 and facts[3].value == 4 and facts[4].value == 4
    assert "padded with zero" in facts[0].sentence


def test_mean_vs_padded_matches_the_recorded_mean():
    facts = STATS_TYPES["mean_vs_padded"](padded("6"), match_q(dates=(date(2025, 5, 1),), measures=("v",)))
    assert facts[0].value == "recorded" and "recorded rows" in facts[0].sentence


def test_mean_vs_padded_neither_and_both():
    neither = STATS_TYPES["mean_vs_padded"](padded("5"), match_q(dates=(date(2025, 5, 1),), measures=("v",)))
    assert neither[0].value == "neither"
    both = STATS_TYPES["mean_vs_padded"](padded("2"), match_q(dates=(date(2025, 5, 2),), measures=("v",)))
    assert both[0].value == "both" and both[1].value == ""


def test_mean_vs_padded_on_the_fixture():
    facts = STATS_TYPES["mean_vs_padded"](TypedContext(build_fixture()),
                                          match_q(dates=(date(2025, 3, 4),), measures=("alpha",)))
    assert facts[0].value == "neither"
    assert facts[1].value == "3, 4"
    assert abs(facts[2].value - 357 / 22) < 1e-12 and "16.23" in facts[2].sentence
    assert facts[3].value == 14.875 and "14.88" in facts[3].sentence
    assert facts[4].value == 357


def test_mean_vs_padded_unknown_when_the_coarse_table_lacks_the_date():
    tables = Tables.from_csv_texts({"days": "day,avg\n2025-05-02,2\n", "hours": PAD_FINE})
    facts = STATS_TYPES["mean_vs_padded"](TypedContext(tables), match_q(dates=(date(2025, 5, 1),), measures=("v",)))
    assert facts[0].value == "unknown" and len(facts) == 4


def test_mean_vs_padded_needs_a_date_with_rows():
    assert STATS_TYPES["mean_vs_padded"](padded("4"), q(measures=("v",))) == []
    assert STATS_TYPES["mean_vs_padded"](padded("4"), q(dates=(date(2030, 1, 1),), measures=("v",))) == []


def test_mean_vs_padded_answers_in_the_order_of_the_part_absent_labels_first_by_default():
    day = (date(2025, 5, 1),)
    default = STATS_TYPES["mean_vs_padded"](padded("4.00"), q(dates=day, measures=("v",)))
    assert [f.name.split(" on ")[0] for f in default[:3]] == [
        "labels absent", "mean v over the recorded rows", "mean v padded with zero over all labels"]
    assert default[3].value == "padded" and default[4].name == "avg in days on 2025-05-01"
    asked = PartQuery("Which labels are missing, what are the two means, and does the coarse value match?",
                      dates=day, measures=("v",))
    assert [f.value for f in STATS_TYPES["mean_vs_padded"](padded("4.00"), asked)][:1] == ["10:00"]
    matching = STATS_TYPES["mean_vs_padded"](padded("4.00"), match_q(dates=day, measures=("v",)))
    assert matching[0].value == "padded" and matching[1].value == "10:00"


# ---------------------------------------------------------------- weighted_budget


def test_weighted_budget_ranges_dates_coefficients_and_flat_amount():
    facts = run("weighted_budget", ctx(), date_ranges=((date(2024, 1, 10), date(2024, 2, 15)),),
                dates=(date(2025, 3, 1),), coefficients=((2.5, "a"), (4, "b")), flat_per_date=7)
    assert facts[0].topic == "total" and facts[0].value == 386
    assert [f.value for f in facts[1:4]] == [225, 140, 21]
    assert "3 of those dates" in facts[3].sentence


def test_weighted_budget_fine_check_and_the_sum_column_as_measure():
    fixture = TypedContext(build_fixture())
    facts = STATS_TYPES["weighted_budget"](fixture, q(dates=(date(2025, 3, 4),),
                                                      coefficients=((2, "alpha"), (3, "beta")), flat_per_date=10))
    assert facts[0].value == 2338
    assert [f.value for f in facts[1:3]] == [714, 1614]
    assert facts[-1].topic == "check" and facts[-1].value == 2328


def test_weighted_budget_flat_counts_only_positive_dates_and_sums_the_columns_without_a_sum_column():
    tables = Tables.from_csv_texts({"d": "day,a,b\n2024-05-01,0,0\n2024-05-02,0,3\n2024-05-03,2,0\n"})
    facts = STATS_TYPES["weighted_budget"](TypedContext(tables), q(
        date_ranges=((date(2024, 5, 1), date(2024, 5, 3)),), coefficients=((1, "a"), (1, "b")), flat_per_date=5))
    assert facts[0].value == 15 and facts[-1].value == 10


def test_weighted_budget_named_measure_and_no_flat_amount():
    tables = Tables.from_csv_texts({"d": "day,a,m\n2024-05-01,2,0\n2024-05-02,3,1\n"})
    context = TypedContext(tables)
    facts = STATS_TYPES["weighted_budget"](context, q(
        dates=(date(2024, 5, 1), date(2024, 5, 2)), coefficients=((10, "a"),), flat_per_date=1.5, measures=("m",)))
    assert facts[0].value == 51.5
    plain = STATS_TYPES["weighted_budget"](context, q(dates=(date(2024, 5, 2),), coefficients=((10, "a"),)))
    assert [f.value for f in plain] == [30, 30]


def test_weighted_budget_needs_dates_known_columns_and_coefficients():
    assert run("weighted_budget", ctx(), dates=(date(2024, 1, 10),)) == []
    assert run("weighted_budget", ctx(), coefficients=((1, "a"),)) == []
    assert run("weighted_budget", ctx(), dates=(date(2024, 1, 10),), coefficients=((1, "nope"),)) == []
    assert run("weighted_budget", ctx(), date_ranges=((date(2024, 2, 1), date(2024, 1, 1)),),
               coefficients=((1, "a"),)) == []


# ---------------------------------------------------------------- the share of a named column (extreme_date)

SHARES = "day,total,red\n2024-05-01,40,10\n2024-05-02,50,20\n2024-05-03,25,5\n"


def share_run(text: str, tables=None, **kwargs):
    context = TypedContext(Tables.from_csv_texts(tables or {"d": SHARES}))
    return STATS_TYPES["extreme_date"](context, PartQuery(text, **kwargs))


def test_extreme_date_gives_the_share_of_the_column_the_part_names_right_after_the_value():
    facts = share_run("On which date is the total largest, and what share of red is it?", measures=("total",))
    assert [f.name for f in facts[:3]] == ["date with the largest total", "largest total", "share of red on 2024-05-02"]
    assert facts[2].value == 0.4 and "40 percent" in facts[2].sentence and "fraction of 0.4" in facts[2].sentence
    assert facts[2].note == "red 20 / total 50"


def test_the_share_uses_the_decimals_of_the_part_and_other_words_for_a_share():
    facts = share_run("What proportion of red falls on the largest total?", measures=("total",))
    assert "40 percent" in facts[2].sentence
    facts = share_run("What percentage of the red is it?", measures=("total",), extreme="min")
    assert facts[2].name == "share of red on 2024-05-03" and "20 percent" in facts[2].sentence


def test_the_share_fact_replaces_the_component_fact_of_the_same_column():
    facts = share_run("What share of a is the total on the largest day?", tables={"days": DAYS, "hours": HOURS},
                      measures=("total",))
    assert facts[2].name == "share of a on 2025-03-01" and "75 percent" in facts[2].sentence
    assert [f.name for f in facts].count("a on 2025-03-01") == 0 and "b on 2025-03-01" in [f.name for f in facts]


def test_no_share_fact_for_a_word_that_is_no_column_or_a_zero_value_or_no_number():
    assert len(share_run("What share of blue is it?", measures=("total",))) == 2
    zero = {"d": "day,total,red\n2024-05-01,0,0\n"}
    assert len(share_run("What share of red is it?", tables=zero, measures=("total",))) == 2
    blank = {"d": "day,total,red\n2024-05-01,9,\n"}
    assert len(share_run("What share of red is it?", tables=blank, measures=("total",))) == 2
    assert len(share_run("What is the share", measures=("total",))) == 2


def test_the_numerator_read_from_the_columns_gives_the_share_fact_without_the_words_share_of():
    text = "Which date has the largest total, and what share of the days is classed as red?"
    facts = share_run(text, measures=("total",), columns=("total", "red"))
    assert [f.name for f in facts[:3]] == ["date with the largest total", "largest total", "share of red on 2024-05-02"]
    assert facts[2].value == 0.4 and "40 percent" in facts[2].sentence
    assert len(share_run(text.replace("share", "number"), measures=("total",), columns=("total", "red"))) == 2
    assert len(share_run(text, measures=("total",), columns=("total",))) == 2


# ---------------------------------------------------------------- round 2: the answer first, by the position in the part


def test_extreme_date_puts_the_value_first_when_the_part_asks_for_it_before_the_date():
    value_first = STATS_TYPES["extreme_date"](ctx(), PartQuery("What is the value of the largest total and on which "
                                                               "date is it?", measures=("total",)))
    assert value_first[0].name == "largest total" and value_first[1].name.startswith("date with the largest")
    date_first = STATS_TYPES["extreme_date"](ctx(), PartQuery("On which date is the total largest, and what is its "
                                                              "value?", measures=("total",)))
    assert date_first[0].name.startswith("date with the largest") and date_first[1].name == "largest total"
    neither = STATS_TYPES["extreme_date"](ctx(), PartQuery("Which total is largest?", measures=("total",)))
    assert neither[0].name.startswith("date with the largest")


def test_mean_vs_padded_orders_the_match_and_the_absent_labels_by_the_part():
    query = dict(dates=(date(2025, 5, 1),), measures=("v",))
    match_first = STATS_TYPES["mean_vs_padded"](padded("4.00"), PartQuery(
        "Does the mean equal the coarse value, and which labels are absent?", **query))
    assert match_first[0].name.startswith("which mean equals")
    absent_first = STATS_TYPES["mean_vs_padded"](padded("4.00"), PartQuery(
        "Which labels are absent, and does the mean equal the coarse value?", **query))
    assert absent_first[0].name.startswith("labels absent on")


def _balanced(text):
    depth = 0
    for char in text:
        depth += (char == "(") - (char == ")")
        if depth < 0:
            return False
    return depth == 0


def test_no_sentence_of_a_stats_type_has_unbalanced_parentheses():
    query = PartQuery("What is the share, the first period and which mean equals it?", dates=(date(2025, 5, 1),),
                      measures=("v",), labels=("08:00",), flags=("flag",), extreme="max", years=(2025,))
    for name, function in STATS_TYPES.items():
        for context in (ctx(), padded("4.00")):
            for fact in function(context, query):
                assert _balanced(fact.sentence), (name, fact.sentence)


# ---------------------------------------------------------------- one answer fact per asked item first (3.12.2026)

def test_argmax_group_mean_by_flag_gives_the_winner_of_every_flag_value_first_then_the_runner_ups():
    tables = Tables.from_csv_texts({
        "days": "day,mode,v\n2025-05-01,1,0\n2025-05-02,0,0\n2025-05-03,1,0\n",
        "slots": ("day,slot,v\n2025-05-01,08:00,9\n2025-05-01,09:00,3\n2025-05-02,08:00,2\n2025-05-02,09:00,8\n"
                  "2025-05-03,08:00,7\n2025-05-03,09:00,1\n")})
    facts = STATS_TYPES["argmax_group_mean_by_flag"](TypedContext(tables), q(measures=("v",), flags=("mode",)))
    assert [f.sentence for f in facts[:2]] == [
        "With mode = 1, the label with the highest mean v is 08:00 (mean 8 over 2 rows).",
        "With mode = 0, the label with the highest mean v is 09:00 (mean 8 over 1 row)."]
    assert [f.topic for f in facts[:4]] == ["argmax", "argmax", "runner_up", "runner_up"]
    assert facts[0].value == "08:00" and facts[1].value == "09:00"


# ---------------------------------------------------------------- conditional_stats: the legend and the small sample

def test_conditional_stats_gives_the_legend_of_the_code_from_each_document_and_says_when_few_rows_match():
    docs = (("a.txt", "kind: x = north, y = south\n"), ("b.json", '{"name": "kind", "description": "x: east, y: west"}'))
    context = TypedContext(Tables.from_csv_texts({"days": DAYS}), documents=docs,
                           limits=TableLimits(small_sample=5))
    facts = STATS_TYPES["conditional_stats"](context, q(measures=("total",), codes=(("kind", "x"),)))
    sentences = [f.sentence for f in facts]
    assert sentences[0] == "4 rows of days have kind = x."
    assert "Only 4 rows match; too few for a general conclusion." in sentences
    assert "The legend of kind in a.txt: x = north; y = south." in sentences
    assert "The legend of kind in b.json: x = east; y = west." in sentences
    big = TypedContext(Tables.from_csv_texts({"days": DAYS}), limits=TableLimits(small_sample=4))
    assert not any("too few" in f.sentence for f in STATS_TYPES["conditional_stats"](
        big, q(measures=("total",), codes=(("kind", "x"),))))
