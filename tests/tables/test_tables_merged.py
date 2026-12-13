"""The merged types of the typed path: each merged function picks its member by the scores of the member types and gives
the member's facts, on invented tables (tests/tables/queryfixtures.py) and two question shapes per merged type."""

import pytest
from tables.queryfixtures import shop_context

from genai_skopje.tables.classify import MERGED, classify
from genai_skopje.tables.query import read_query
from genai_skopje.tables.typed import MEMBER_FUNCTIONS, TYPE_FUNCTIONS

SHAPES = [
    ("date_grid", "date_grid", "On 3 March 2026, which hours have no row in the grid table, and how many rows exist "
                               "for that day?"),
    ("date_grid", "mean_vs_padded", "For 2 March 2026 with online as the measure, what is the mean of online over "
                                    "recorded hours, and how does it differ when padded with zero for all hours, "
                                    "compared with the coarse value?"),
    ("coverage", "grid_overall", "Across the whole period, how many date and hour pairs are missing in the grid, and "
                                 "on how many dates is the grid incomplete?"),
    ("coverage", "period", "State the period the records cover, the record count, and the calendar span the skyclass "
                           "code stands for."),
    ("coverage", "record_count_vs_stated", "The notes say the grid table holds 99 rows. Does the actual row count "
                                           "match that figure?"),
    ("record_lookup", "row_flags", "Which flags are set on the row of 4 March 2026 in the traffic table?"),
    ("record_lookup", "index_meaning", "What does the hour number refer to in each table?"),
    ("consistency", "identity", "Does total = walkins + online hold in every row of each table?"),
    ("consistency", "agreement", "Do the traffic and grid tables agree on the totals of walkins, and on which dates "
                                 "do they disagree?"),
    ("totals", "group_total_change", "What is the percentage change in total walkins between 2025 and 2026?"),
    ("totals", "month_max", "Which month of 2026 had the largest total of walkins?"),
    ("totals", "weighted_budget", "Pay 3 dollars per walkin and 2 per online, plus 5 for each qualifying day from 2 "
                                  "to 4 March 2026. What is the total cost?"),
    ("group_stats", "conditional_stats", "Count the rows with skyclass 2; also give the mean of walkins in them."),
    ("group_stats", "mean_by_flag", "What is the mean of online for each value of the workflag flag?"),
    ("group_stats", "argmax_group_mean_by_flag", "For each value of the workflag flag, which hour has the highest "
                                                 "mean of walkins?"),
    ("group_stats", "two_denominators", "Compute the mean of walkins in both ways for hour 1 on the work flag days: treat the "
                                        "missing days as zero, and give both averages with every date in the "
                                        "denominator."),
]


@pytest.mark.parametrize(("merged", "member", "text"), SHAPES)
def test_a_merged_type_gives_the_facts_of_the_member_its_question_shape_names(merged, member, text):
    ctx = shop_context()
    q = read_query(text, text, "", ctx)
    assert classify(q, ctx) == merged
    got = TYPE_FUNCTIONS[merged](ctx, q)
    assert got and got[0].sentence
    assert got == MEMBER_FUNCTIONS[member](ctx, q)


def test_the_two_shapes_of_date_grid_give_their_own_first_fact():
    ctx = shop_context()
    rows = read_query(SHAPES[0][2], SHAPES[0][2], "", ctx)
    padded = read_query(SHAPES[1][2], SHAPES[1][2], "", ctx)
    first = TYPE_FUNCTIONS["date_grid"](ctx, rows)[0]
    second = TYPE_FUNCTIONS["date_grid"](ctx, padded)[0]
    assert first.sentence.startswith("On 2026-03-03, table grid has 3 rows")
    assert second.topic != first.topic or second.sentence != first.sentence


def test_the_registry_holds_the_nine_types_only():
    assert set(TYPE_FUNCTIONS) == set(MERGED.values()) and len(TYPE_FUNCTIONS) == 9
    assert set(MEMBER_FUNCTIONS) == set(MERGED)
