"""The sentences of the facts of the tables family (30.11.2026): expected texts written by hand from the numbers of
tests/tables/fixtures.py, singular and plural, the generic fallback and the limit of the length."""

import json

import pytest

from genai_skopje.tables.audit import audit_facts
from genai_skopje.tables.base import Fact, TableLimits
from genai_skopje.tables.mentions import find_mentions
from genai_skopje.tables.requests import execute, parse_requests
from genai_skopje.tables.sentences import MAX_SENTENCE_CHARS, sentence_of, with_sentence
from tables.fixtures import build_fixture

LIMITS = TableLimits()


def audit_sentences(text="What happened on 2025-03-04 for idx 5?"):
    tables = build_fixture()
    return [sentence_of(f) for f in audit_facts(tables, find_mentions(text, tables, LIMITS), LIMITS).facts]


def analysis_sentences(requests):
    tables = build_fixture()
    parsed, errors = parse_requests(json.dumps({"requests": requests}), LIMITS)
    assert errors == []
    facts, rejected = execute(parsed, tables, LIMITS)
    assert rejected == []
    return [sentence_of(f) for f in facts]


@pytest.mark.parametrize("sentence", [
    "Table hourly has 237 data rows.",
    "On 2025-03-04, table hourly has 22 rows.",
    "On 2025-03-04, table hourly has 2 slot labels missing (3-4).",
    "On 2025-03-04, table daily has 1 row.",
    "The total of alpha in table daily is 4044.",
    "The daily sum of alpha differs between table daily and table hourly on 1 date: 2025-03-07 "
    "(454 vs 444, a difference of 10).",
    "The daily sum of gamma differs between table daily and table hourly on 2 dates: 2025-03-06 "
    "(972 vs 973, a difference of -1), 2025-03-07 (1006 vs 996, a difference of 10).",
    "No date is present in only one of table daily and table hourly, judged by alpha.",
    "In table hourly, gamma = alpha + beta does not hold in 1 row (1 of 237 rows with all three values: "
    "row 131 (alpha=18, beta=24, gamma=43)).",
    "In table daily, gamma = alpha + beta holds in every row (it holds in all 10 rows with all three values).",
    "2 dates of table hourly have fewer rows than the usual 24: 2025-03-04 (22 rows), 2025-03-08 (23 rows).",
    "Table hourly is missing 3 (date, slot) cells (on 2 dates; 237 cells present).",
    "The smallest alpha in table daily is 300 (at row 1, date 2025-03-01).",
    "The first row of table daily is row 1: stamp_day=2025-03-01; alpha=300; beta=552; gamma=852; idx=1.",
    "Row 4 of table daily (2025-03-04): stamp_day=2025-03-04; alpha=357; beta=538; gamma=895; idx=4.",
    "On 2025-03-04, the sum of alpha over the rows of table hourly is 357.",
    "In table hourly, 1 column has a unique value in every row: idx.",
    "In table daily, 4 columns have a unique value in every row: stamp_day, alpha, gamma, idx.",
    "Table hourly has 7 columns (stamp_day, slot, alpha, beta, gamma and 2 more).",
])
def test_audit_sentence(sentence):
    assert sentence in audit_sentences()


def test_analysis_sentences():
    got = analysis_sentences([
        {"id": "r1", "kind": "aggregate", "table": "daily", "measure": {"fn": "sum", "column": "alpha"}},
        {"id": "r2", "kind": "aggregate", "table": "hourly", "measure": {"fn": "count"}},
        {"id": "r3", "kind": "expression", "expr": "round(r1 / r2, 1)", "decimals": 1},
        {"id": "r4", "kind": "aggregate", "table": "hourly", "measure": {"fn": "mean", "column": "alpha"},
         "filters": [{"column": "stamp_day", "op": "=", "value": "2025-03-04"}], "missing_as_zero": True},
        {"id": "r5", "kind": "aggregate", "table": "hourly",
         "filters": [{"column": "slot", "op": "=", "value": 99}], "measure": {"fn": "sum", "column": "alpha"}},
    ])
    assert got == [
        "[r1] The sum of alpha over the 10 matching rows of table daily is 4044.",
        "[r1] 10 rows of table daily match: no filter.",
        "[r2] The count of rows in table hourly is 237.",
        "[r3] The expression round(r1 / r2, 1), with r1 = 4044 and r2 = 237, is 17.1.",
        # 357 / 22 = 16.2272...: the day has 22 of 24 cells; 357 / 24 = 14.875
        "[r4] The mean of alpha in table hourly on 2025-03-04, over the 22 rows present, is 16.227272727272727 "
        "(16.23 rounded).",
        "[r4] The mean of alpha in table hourly on 2025-03-04, counting the 2 missing cells as zero, is 14.875 "
        "(14.88 rounded).",
        "[r5] The sum of alpha in table hourly where slot is 99 has no value: no rows match.",
        "[r5] 0 rows of table hourly match: slot is 99.",
    ]


def test_grouped_and_left_out_groups():
    got = analysis_sentences([
        {"id": "r1", "kind": "aggregate", "table": "daily", "group_by": ["stamp_day"],
         "measure": {"fn": "sum", "column": "alpha"}, "top": {"n": 2, "order": "desc"}}])
    assert got == ["[r1] The sum of alpha in table daily for stamp_day=2025-03-10 is 516 (1 row).",
                   "[r1] The sum of alpha in table daily for stamp_day=2025-03-09 is 492 (1 row)."]


def test_sum_sentence_carries_the_matching_rows_and_the_extra_count_fact_has_its_own_sentence():
    got = analysis_sentences([{"id": "r1", "kind": "aggregate", "table": "hourly",
                               "filters": [{"column": "stamp_day", "op": "=", "value": "2025-03-04"}],
                               "measure": {"fn": "sum", "column": "alpha"}}])
    assert got == ["[r1] The sum of alpha over the 22 matching rows of table hourly on 2025-03-04 is 357.",
                   "[r1] 22 rows of table hourly match: stamp_day is 2025-03-04."]


def test_grouped_sentences_carry_the_rows_per_group():
    got = analysis_sentences([{"id": "r1", "kind": "aggregate", "table": "hourly", "group_by": ["stamp_day"],
                               "measure": {"fn": "sum", "column": "alpha"}, "top": {"n": 1, "order": "asc"}}])
    assert got[0] == "[r1] The sum of alpha in table hourly for stamp_day=2025-03-01 is 300 (24 rows)."


def test_the_same_number_shown_with_more_zeros_is_not_marked_rounded():
    got = analysis_sentences([{"id": "r1", "kind": "aggregate", "table": "hourly",
                               "measure": {"fn": "mean", "column": "alpha"}, "per": "date"}])
    # 4034 / 10 = 403.4, shown as 403.40: the same number, so not "rounded"
    assert got[0] == "[r1] The mean of the per-date totals of alpha in table hourly is 403.4."


@pytest.mark.parametrize("value, unit, expected", [
    (1, "dates", "The thing is 1 date."), (2, "dates", "The thing is 2 dates."),
    (0, "rows", "The thing is 0 rows."), ("x", "", "The thing is x."), (True, "", "The thing is yes."),
])
def test_generic_sentence_has_the_unit_in_the_right_number(value, unit, expected):
    assert sentence_of(Fact("misc", "thing", value, unit)) == expected


def test_generic_sentence_with_note_and_without_value():
    assert sentence_of(Fact("misc", "the thing", 3, "", note="a note")) == "The thing is 3 (a note)."
    assert sentence_of(Fact("misc", "thing", None, "", note="no data")) == "The thing has no value (no data)."


def test_singular_and_plural_of_dates_and_rows():
    one = sentence_of(Fact("grid", "dates of table t with fewer rows than the usual 24", 1, "dates", note="2025-03-04"))
    many = sentence_of(Fact("grid", "dates of table t with fewer rows than the usual 24", 3, "dates", note="x"))
    assert one == "1 date of table t has fewer rows than the usual 24: 2025-03-04."
    assert many == "3 dates of table t have fewer rows than the usual 24: x."


def test_a_pattern_that_fails_falls_back_to_the_generic_sentence():
    fact = Fact("analysis", "[r1] weird", 5, "", (), "shown abc")  # no refs: an expression with a bad note
    assert sentence_of(fact) == "The [r1] weird is 5 (shown abc)."


def test_long_sentence_is_cut_at_a_separator_and_keeps_the_number():
    note = "; ".join(f"2025-03-{n:02d}" for n in range(1, 31)) + "; " + "x" * 300
    text = sentence_of(Fact("misc", "thing", 123456, "", note=note))
    assert len(text) <= MAX_SENTENCE_CHARS
    assert text.startswith("The thing is 123456 (2025-03-01")
    assert text.endswith(" ...")


def test_every_audit_sentence_is_short_and_not_empty():
    for text in audit_sentences():
        assert text and len(text) <= MAX_SENTENCE_CHARS and text.endswith((".", "..."))


def test_with_sentence_keeps_an_existing_sentence():
    assert with_sentence(Fact("misc", "x", 1, sentence="Mine.")).sentence == "Mine."
    assert with_sentence(Fact("misc", "x", 1)).sentence == "The x is 1."
