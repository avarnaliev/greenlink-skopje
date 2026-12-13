import json

import pytest

from genai_skopje.tables.base import TableLimits, Tables
from genai_skopje.tables.requests import (
    Filter, Measure, Request, RequestLimits, Top, execute, parse_requests, request_prompt, validate)
from tables.fixtures import build_fixture

FIX = build_fixture()
# Three rows with a gap in the dates: 2025-01-01 has labels a and b, 2025-01-03 only a. v is a float on purpose:
# an integer column in 0..1439 would be taken for the sub-key.
GAP = Tables.from_csv_texts({"gap": "d,s,v\n2025-01-01,a,1.0\n2025-01-01,b,3.0\n2025-01-03,a,5.0\n"})
CITIES = Tables.from_csv_texts({"cities": "city,pop\nSkopje,500\nBitola,70\nOhrid,40\n"})
STAMPS = Tables.from_csv_texts({"ts": "ts,v\n2025-01-01T10:00:00,1\n2025-01-01T11:00:00,2\n2025-01-02T10:00:00,4\n"})


def agg(rid="r1", table="hourly", fn="sum", column="alpha", filters=(), group_by=(), **extra):
    item = {"id": rid, "kind": "aggregate", "table": table, "measure": {"fn": fn}}
    if column is not None:
        item["measure"]["column"] = column
    if filters:
        item["filters"] = [{"column": c, "op": o, "value": v} for c, o, v in filters]
    if group_by:
        item["group_by"] = list(group_by)
    item.update(extra)
    return item


def expr(rid, text, **extra):
    return {"id": rid, "kind": "expression", "expr": text, **extra}


WIDE = RequestLimits(max_group_facts=100)


def without_row_counts(facts):
    return [f for f in facts if not f.name.split("] ", 1)[1].startswith("rows of table ")]


def run(items, tables=FIX, limits=TableLimits(max_requests=20), rl=RequestLimits(), row_counts=False):
    """The facts of the requests; the extra row-count facts of a sum or mean are left out unless asked for."""
    requests, errors = parse_requests(json.dumps({"requests": items}), limits)
    assert errors == []
    facts, rejected = execute(requests, tables, limits, request_limits=rl)
    return (facts if row_counts else without_row_counts(facts)), rejected


def values(facts):
    return [f.value for f in facts]


ON_04 = [("stamp_day", "=", "2025-03-04")]


# -------------------------------------------------------------------------------------------------------- parsing

def test_parse_bare_fenced_and_surrounded_json_give_the_same_requests():
    body = json.dumps({"requests": [agg(), expr("r2", "r1 * 4", decimals=1)]})
    bare, errors = parse_requests(body)
    assert errors == [] and [r.id for r in bare] == ["r1", "r2"]
    assert parse_requests(f"```json\n{body}\n```") == (bare, [])
    assert parse_requests(f"Here is what I need: {body} Thanks.") == (bare, [])
    assert parse_requests('{oops ' + body) == (bare, [])  # the first object that parses
    first = bare[0]
    assert first == Request("r1", "aggregate", "hourly", (), (), Measure("sum", "alpha"), "row", None, False, None)
    assert bare[1] == Request("r2", "expression", expr="r1 * 4", decimals=1)


def test_parse_typed_pieces():
    text = json.dumps({"requests": [agg(filters=[("slot", "between", [1, 2]), ("alpha", ">", 3.5)], group_by=["slot"],
                                        per="date", top={"n": 2}, missing_as_zero=True, decimals=3)]})
    (request,), errors = parse_requests(text)
    assert errors == []
    assert request.filters == (Filter("slot", "between", (1, 2)), Filter("alpha", ">", 3.5))
    assert request.group_by == ("slot",) and request.per == "date" and request.top == Top(2, "desc")
    assert request.missing_as_zero is True and request.decimals == 3


@pytest.mark.parametrize("text", ["", "no json here", "{}", '{"requests": 5}', '{"requests": [', "[1, 2]",
                                  '{"requests": [NaN]}'])
def test_parse_without_a_usable_object(text):
    requests, errors = parse_requests(text)
    assert requests == [] and len(errors) == 1


def test_parse_non_text_and_too_long_reply():
    assert parse_requests(None) == ([], ["the reply is not text"])  # type: ignore[arg-type]
    requests, errors = parse_requests(" " * 21 + '{"requests": []}', rl=RequestLimits(max_chars=20))
    assert requests == [] and "longer than 20" in errors[0]
    assert parse_requests('{"requests": []}') == ([], [])


def test_parse_rejects_each_bad_request_and_keeps_the_good_ones():
    items = [
        agg("ok"),
        {**agg("a1"), "sql": "select 1"},
        {**agg("a2"), "kind": "script"},
        agg("1abc"),
        agg("x" * 17),
        {**agg("a3"), "decimals": True},
        {**agg("a4"), "per": "month"},
        {**agg("a5"), "missing_as_zero": "yes"},
        {**agg("a6"), "top": {"n": "3"}},
        {**agg("a7"), "top": {"n": 3, "order": "up"}},
        {**agg("a8"), "top": {"n": 3, "x": 1}},
        {**agg("a9"), "measure": {"fn": "sum", "column": "alpha", "x": 1}},
        {**agg("b1"), "filters": [{"column": "slot", "op": "="}]},
        {**agg("b2"), "filters": [{"column": "slot", "op": "=", "value": True}]},
        {**agg("b3"), "filters": [{"column": "slot", "op": "=", "value": {"a": 1}}]},
        {**agg("b4"), "filters": [{"column": "slot", "op": "=", "value": 1, "extra": 1}]},
        {**agg("b5"), "filters": "slot"},
        {**agg("b6"), "table": ""},
        {**agg("b7"), "table": "t" * 201},
        {**agg("b8"), "group_by": "slot"},
        {**agg("b9"), "measure": "sum"},
        {"id": "e1", "kind": "expression", "expr": "r1", "table": "hourly"},
        {"id": "e2", "kind": "expression"},
        "text",
    ]
    requests, errors = parse_requests(json.dumps({"requests": items}), TableLimits(max_requests=50))
    assert [r.id for r in requests] == ["ok"]
    assert len(errors) == len(items) - 1
    assert errors[0] == "a1: unknown key in an aggregate: sql"
    assert errors[-1] == "#24: a request must be an object"
    assert any(e.startswith("1abc:") and "the id must be" in e for e in errors)


def test_parse_duplicate_ids_and_filter_count_and_list_size_bounds():
    requests, errors = parse_requests(json.dumps({"requests": [agg("r1"), agg("r1", fn="mean")]}))
    assert [r.measure.fn for r in requests] == ["sum"] and errors == ["r1: the id is used twice"]
    seven = [("slot", ">", i) for i in range(7)]
    six = seven[:6]
    ok, errors = parse_requests(json.dumps({"requests": [agg(filters=six)]}))
    assert len(ok) == 1 and errors == []
    bad, errors = parse_requests(json.dumps({"requests": [agg(filters=seven)]}))
    assert bad == [] and "more than 6 filters" in errors[0]
    bad, errors = parse_requests(json.dumps({"requests": [agg(filters=[("slot", "in", list(range(201)))])]}))
    assert bad == [] and "more than 200 values" in errors[0]


def test_parse_at_most_max_requests_and_the_rest_rejected_with_a_reason():
    limits = TableLimits(max_requests=2)
    requests, errors = parse_requests(json.dumps({"requests": [agg("r1"), agg("r2"), agg("r3"), "x"]}), limits)
    assert [r.id for r in requests] == ["r1", "r2"]
    assert errors == ["r3: more than 2 requests, left out", "#4: more than 2 requests, left out"]
    exact, errors = parse_requests(json.dumps({"requests": [agg("r1"), agg("r2")]}), limits)
    assert len(exact) == 2 and errors == []


def test_parse_unknown_key_in_the_reply_is_reported_but_requests_are_kept():
    requests, errors = parse_requests(json.dumps({"requests": [agg()], "note": "hi"}))
    assert len(requests) == 1 and errors == ["unknown key in the reply: note"]


# ----------------------------------------------------------------------------------------------------- validation

def check(request, tables=FIX, earlier=(), limits=TableLimits(), **extra):
    return validate(request, tables, earlier, limits, **extra)


def one(**kw):
    base = dict(id="r1", kind="aggregate", table="hourly", measure=Measure("sum", "alpha"))
    base.update(kw)
    return Request(**base)


def test_valid_requests_have_no_reasons():
    assert check(one()) == []
    assert check(one(measure=Measure("count"))) == []
    assert check(Request("r2", "expression", expr="r1 * 4"), earlier=["r1"]) == []


def test_table_and_column_names_are_checked_with_close_names_and_matched_loosely():
    reasons = check(one(table="houry"))
    assert reasons == ["unknown table 'houry'; tables: hourly"]
    assert "unknown column 'alfa' in hourly; columns: alpha" in check(one(measure=Measure("sum", "alfa")))[0]
    assert check(one(table="HOURLY", measure=Measure("sum", "Alpha"), group_by=("Stamp Day",))) == []
    assert "unknown column 'nope'" in check(one(filters=(Filter("nope", "=", 1),)))[0]
    assert "unknown column 'nope'" in check(one(group_by=("nope",)))[0]
    # an injected name is only a name that does not exist
    assert "unknown column" in check(one(measure=Measure("sum", "alpha); drop table hourly;--")))[0]


def test_operators_and_value_shapes():
    assert "operator 'like'" in check(one(filters=(Filter("slot", "like", 1),)))[0]
    assert check(one(filters=(Filter("slot", "in", ()),))) == ["'in' needs 1 to 20 values"]
    assert check(one(filters=(Filter("slot", "in", (1, 2, 3)),)), limits=TableLimits(max_list=2)) == [
        "'in' needs 1 to 2 values"]
    assert check(one(filters=(Filter("slot", "in", (1, 2)),)), limits=TableLimits(max_list=2)) == []
    assert check(one(filters=(Filter("slot", "in", 1),))) == ["the operator in needs a list"]
    assert check(one(filters=(Filter("slot", "=", (1, 2)),))) == ["the operator = needs a single value"]
    assert check(one(filters=(Filter("slot", "between", (1,)),))) == ["'between' needs exactly two values"]
    assert check(one(filters=(Filter("slot", "between", (5, 1)),))) == ["'between' needs the lower value first"]
    assert check(one(filters=(Filter("slot", "between", (5, 5)),))) == []


def test_values_are_typed_by_the_kind_of_the_column():
    assert check(one(filters=(Filter("slot", ">", "5"),))) == []  # a number as text is read
    assert "'abc' is not a number" in check(one(filters=(Filter("slot", ">", "abc"),)))[0]
    assert "not a date" in check(one(filters=(Filter("stamp_day", "=", "March 4"),)))[0]
    assert check(one(filters=(Filter("stamp_day", "=", "2025-03-04"),))) == []
    assert "not a date" in check(one(filters=(Filter("stamp_day", "=", "2025-02-30"),)))[0]
    assert "not a time" in check(Request("r1", "aggregate", "t", (Filter("c", "=", "25:00"),), (), Measure("count")),
                                 Tables.from_csv_texts({"t": "c\n10:00\n11:30\n"}))[0]
    assert check(Request("r1", "aggregate", "t", (Filter("c", ">=", "10:30"),), (), Measure("count")),
                 Tables.from_csv_texts({"t": "c\n10:00\n11:30\n"})) == []
    assert "not a date or a date-time" in check(one(table="ts", measure=Measure("sum", "v"),
                                                    filters=(Filter("ts", "=", "x"),)), STAMPS)[0]


def test_text_values_must_exist_in_the_column_and_close_values_are_listed():
    base = dict(id="r1", kind="aggregate", table="cities", measure=Measure("sum", "pop"))
    assert validate(Request(**base, filters=(Filter("city", "=", "skopje"),)), CITIES, ()) == []  # case-insensitive
    reasons = validate(Request(**base, filters=(Filter("city", "=", "Skopjee"),)), CITIES, ())
    assert reasons == ["'Skopjee' does not exist in city; close values: Skopje"]
    reasons = validate(Request(**base, filters=(Filter("city", "in", ("Ohrid", "Prilep")),)), CITIES, ())
    assert reasons[0].startswith("'Prilep' does not exist in city")
    assert "supports only =, != and in" in validate(Request(**base, filters=(Filter("city", ">", "A"),)),
                                                    CITIES, ())[0]
    far = validate(Request(**base, filters=(Filter("city", "=", "zzzzzz"),)), CITIES, ())
    assert far == ["'zzzzzz' does not exist in city; close values: Skopje, Bitola, Ohrid"]


def test_measure_rules():
    assert "sum needs a numeric column; stamp_day is date" in check(one(measure=Measure("sum", "stamp_day")))[0]
    assert "mean needs a numeric column" in validate(one(table="cities", measure=Measure("mean", "city")), CITIES,
                                                     ())[0]
    assert "min needs a number, date or time column" in validate(one(table="cities", measure=Measure("min", "city")),
                                                                 CITIES, ())[0]
    assert check(one(measure=Measure("min", "stamp_day"))) == []
    assert check(one(measure=Measure("sum"))) == ["sum needs a column"]
    assert check(one(measure=Measure("count_distinct"))) == ["count_distinct needs a column"]
    assert check(one(measure=Measure("median", "alpha"))) == [
        "the function 'median' is not allowed; use count, count_distinct, sum, mean, min, max"]
    assert check(one(measure=None)) == ["an aggregate needs a measure"]
    assert check(one(decimals=11)) == ["decimals must be from 0 to 10"]
    assert check(one(decimals=10)) == [] and check(one(decimals=0)) == []


def test_group_by_and_top_rules():
    assert check(one(group_by=("slot", "stamp_day"))) == []
    assert check(one(group_by=("slot", "stamp_day", "alpha"))) == ["group_by takes at most 2 columns"]
    assert check(one(group_by=("slot", "slot"))) == ["group_by names slot twice"]
    assert check(one(top=Top(3))) == ["top needs group_by"]
    assert check(one(group_by=("slot",), top=Top(20))) == []
    assert check(one(group_by=("slot",), top=Top(21))) == ["top n must be from 1 to 20"]
    assert check(one(group_by=("slot",), top=Top(0))) == ["top n must be from 1 to 20"]


def test_per_date_and_missing_as_zero_rules():
    assert check(one(measure=Measure("mean", "alpha"), per="date")) == []
    assert "needs a table with a date column" in validate(
        one(table="cities", measure=Measure("sum", "pop"), per="date"), CITIES, ())[0]
    assert "works with sum, mean, min or max" in check(one(measure=Measure("count"), per="date"))[0]
    assert "cannot be combined with group_by or top" in check(one(per="date", group_by=("slot",)))[0]
    mean = Measure("mean", "alpha")
    assert check(one(measure=mean, missing_as_zero=True)) == []
    assert check(one(measure=mean, missing_as_zero=True, group_by=("stamp_day",))) == []
    assert check(one(measure=mean, missing_as_zero=True, group_by=("slot",))) == []
    assert check(one(measure=mean, missing_as_zero=True, per="date")) == []
    assert check(one(missing_as_zero=True)) == ["missing_as_zero works only with mean"]
    assert "has no sub-key" in check(one(table="daily", measure=mean, missing_as_zero=True))[0]
    assert check(one(table="daily", measure=mean, missing_as_zero=True, per="date")) == []
    assert "only be the date column or the sub-key column" in check(
        one(measure=mean, missing_as_zero=True, group_by=("alpha",)))[0]
    assert "only be the date column or the sub-key column" in check(
        one(measure=mean, missing_as_zero=True, group_by=("slot", "stamp_day")))[0]
    assert "cannot be combined with top" in check(
        one(measure=mean, missing_as_zero=True, group_by=("slot",), top=Top(2)))[0]
    assert "needs a table with a date column" in validate(
        one(table="cities", measure=Measure("mean", "pop"), missing_as_zero=True), CITIES, ())[0]


def test_expression_rules():
    assert check(Request("r2", "expression", expr="r1 + r3"), earlier=["r1"]) == [
        "the expression uses r3, which is not an earlier request with one number"]
    assert "not valid: '**' is not allowed" in check(Request("r2", "expression", expr="r1 ** 2"), earlier=["r1"])[0]
    assert "not valid" in check(Request("r2", "expression", expr="__import__('os')"))[0]
    assert "not valid: unknown function 'open'" in check(Request("r2", "expression", expr="open(r1)"),
                                                         earlier=["r1"])[0]
    assert check(Request("r2", "expression", expr="1 + 1", decimals=11)) == ["decimals must be from 0 to 10"]
    assert "kind must be" in check(Request("r2", "script"))[0]


# ---------------------------------------------------------------------------------------------------- execution

def test_count_and_sum_on_a_date_with_missing_rows():
    facts, rejected = run([agg("r1", fn="count", column=None, filters=ON_04),
                           agg("r2", filters=ON_04), agg("r3", table="daily")])
    assert rejected == []
    assert values(facts) == [22, 357, 4044]
    assert facts[0].topic == "analysis" and facts[0].refs[0].file == "hourly"
    assert facts[0].name == "[r1] count of rows in table hourly where stamp_day is 2025-03-04 (22 rows)"
    assert facts[0].unit == "rows" and facts[1].unit == ""
    assert facts[1].name == "[r2] sum of alpha in table hourly where stamp_day is 2025-03-04 (22 rows)"
    assert facts[1].note == "shown 357"
    assert facts[2].name == "[r3] sum of alpha in table daily (10 rows)"


def test_mean_with_two_denominators_on_the_fixture():
    facts, rejected = run([agg("r1", fn="mean", filters=ON_04, missing_as_zero=True, decimals=3)])
    assert rejected == []
    assert len(facts) == 2
    assert facts[0].value == pytest.approx(357 / 22)
    assert facts[1].value == 14.875
    assert facts[0].name == ("[r1] mean of alpha in table hourly where stamp_day is 2025-03-04 over the rows "
                             "present (22 rows)")
    assert facts[1].name == ("[r1] mean of alpha in table hourly where stamp_day is 2025-03-04 counting missing "
                             "cells as zero (24 cells)")
    assert facts[0].note == "shown 16.227; mean over the 22 rows present"
    assert facts[1].note == "shown 14.875; mean counting the 2 missing cells as zero, over 24 cells"


def test_mean_without_the_missing_flag_is_one_fact():
    facts, _ = run([agg("r1", fn="mean", filters=ON_04)])
    assert len(facts) == 1 and facts[0].value == pytest.approx(357 / 22)
    assert facts[0].note == "shown 16.23"  # the default two decimals, half up


def test_group_by_with_top_desc_and_asc_and_two_columns():
    facts, _ = run([agg("r1", group_by=["stamp_day"], top={"n": 2, "order": "desc"}),
                    agg("r2", group_by=["stamp_day"], top={"n": 2, "order": "asc"})])
    assert values(facts) == [516, 492, 300, 324]
    assert facts[0].name == "[r1] sum of alpha in table hourly for stamp_day=2025-03-10 (24 rows)"
    assert facts[1].name.endswith("for stamp_day=2025-03-09 (24 rows)")
    two, _ = run([agg("r1", group_by=["stamp_day", "slot"],
                      filters=[("slot", "<=", 1), ("stamp_day", "<=", "2025-03-02")])])
    assert values(two) == [1, 2, 2, 3]
    assert two[1].name == ("[r1] sum of alpha in table hourly where slot is at most 1 and stamp_day is at most "
                           "2025-03-02 for stamp_day=2025-03-01, slot=1 (1 rows)")


def test_group_order_is_by_value_and_not_by_text():
    facts, _ = run([agg("r1", fn="count", column=None, group_by=["slot"], filters=[("slot", "in", [2, 10, 9])])])
    assert [f.name.split("for ")[1].split(" ")[0] for f in facts] == ["slot=2", "slot=9", "slot=10"]
    assert values(facts) == [10, 10, 10]


def test_groups_are_capped_with_a_fact_for_those_left_out():
    limits = TableLimits(max_groups=5)
    facts, _ = run([agg("r1", fn="count", column=None, group_by=["slot"])], limits=limits)
    assert len(facts) == 6
    assert values(facts[:5]) == [10, 10, 10, 9, 9]  # slots 3 and 4 miss one date (03-04)
    assert facts[5].value == 19
    assert facts[5].name == "[r1] groups not shown" and facts[5].unit == "groups"
    assert facts[5].note == "count of rows in table hourly grouped by slot; only the first 5 groups are shown"
    exact, _ = run([agg("r1", fn="count", column=None, group_by=["stamp_day"])], limits=TableLimits(max_groups=10),
                   rl=WIDE)
    assert len(exact) == 10 and all(f.value != 0 for f in exact)
    assert values(exact) == [24, 24, 24, 22, 24, 24, 24, 23, 24, 24]
    over, _ = run([agg("r1", fn="count", column=None, group_by=["stamp_day"])], limits=TableLimits(max_groups=9),
                  rl=WIDE)
    assert len(over) == 10 and over[9].value == 1


def test_one_grouped_request_gives_at_most_max_group_facts_facts():
    request = agg("r1", fn="count", column=None, group_by=["stamp_day"])
    facts, _ = run([request])  # 10 groups, the default cap is 6
    assert len(facts) == 7 and values(facts[:6]) == [24, 24, 24, 22, 24, 24]
    assert (facts[6].name, facts[6].value) == ("[r1] groups not shown", 4)
    exact, _ = run([request], rl=RequestLimits(max_group_facts=10))
    assert len(exact) == 10 and all(f.name != "[r1] groups not shown" for f in exact)
    top, _ = run([agg("r1", fn="count", column=None, group_by=["slot"], top={"n": 20})], rl=RequestLimits(max_group_facts=2))
    assert top[2].value == 18 and top[2].name == "[r1] groups not shown"  # the tie fact follows
    # the cap counts facts, not groups: a group of the two-denominator mean gives two facts
    means, _ = run([agg("r1", fn="mean", missing_as_zero=True, group_by=["slot"])], rl=RequestLimits(max_group_facts=4))
    assert len(means) == 5 and means[4].value == 22


def test_filters_between_in_not_equal_and_comparisons():
    facts, rejected = run([
        agg("r1", fn="count", column=None, filters=[("slot", "between", [3, 5])]),
        agg("r2", fn="count", column=None, filters=[("slot", "in", [0, 23])]),
        agg("r3", fn="count", column=None, filters=[("slot", "!=", 0)]),
        agg("r4", fn="count", column=None, filters=[("slot", ">=", 22)]),
        agg("r5", fn="count", column=None, filters=[("slot", ">", 22.5)]),
        agg("r6", fn="count", column=None, filters=[("stamp_day", "between", ["2025-03-09", "2025-03-10"])]),
        agg("r7", fn="count", column=None, filters=[("slot", "<", 1), ("stamp_day", ">=", "2025-03-06")]),
        agg("r8", fn="count", column=None, filters=[("stamp_day", "in", ["2025-03-01", "2025-03-04"])]),
        agg("r9", fn="count", column=None, filters=[("slot", "=", "7")]),
    ])
    assert rejected == []
    # between 3..5: 30 rows minus slots 3 and 4 of 03-04; 0 and 23: 10 + 9; != 0: 237 - 10; >= 22: 10 + 9
    assert values(facts) == [28, 19, 227, 19, 9, 48, 5, 46, 10]


def test_date_filters_on_a_date_time_column_compare_the_date_part_for_a_plain_date():
    facts, rejected = run([
        agg("r1", table="ts", fn="count", column=None, filters=[("ts", "=", "2025-01-01")]),
        agg("r2", table="ts", fn="count", column=None, filters=[("ts", ">=", "2025-01-02")]),
        agg("r3", table="ts", fn="count", column=None, filters=[("ts", "=", "2025-01-01T10:00:00")]),
        agg("r4", table="ts", column="v", filters=[("ts", "between", ["2025-01-01T10:30:00", "2025-01-02"])]),
        agg("r5", table="ts", column="v", filters=[("ts", "!=", "2025-01-01")]),
        agg("r6", table="ts", column="v", filters=[("ts", "in", ["2025-01-02", "2025-01-01T11:00:00"])]),
        agg("r7", table="ts", column="v", filters=[("ts", "=", "2025-01-01T12:00:00+02:00")]),
    ], tables=STAMPS)
    assert rejected == []
    assert values(facts) == [2, 1, 1, 6, 4, 6, 1]  # 12:00+02:00 is 10:00 UTC, the first row


def test_text_filter_uses_the_canonical_value():
    facts, rejected = run([agg("r1", table="cities", column="pop", filters=[("city", "in", ["skopje", "OHRID"])]),
                           agg("r2", table="cities", fn="count", column=None, filters=[("city", "!=", "skopje")])],
                          tables=CITIES)
    assert rejected == []
    assert values(facts) == [540, 2]
    assert facts[0].name == "[r1] sum of pop in table cities where city is one of [Skopje, Ohrid] (2 rows)"


def test_float_column_sums_exactly_and_other_functions():
    facts, _ = run([agg("r1", column="scaled"),
                    agg("r2", table="daily", fn="min"), agg("r3", table="daily", fn="max"),
                    agg("r4", fn="count_distinct", column="stamp_day"), agg("r5", fn="count_distinct", column="slot"),
                    agg("r6", fn="count", column="alpha"), agg("r7", table="daily", fn="mean"),
                    agg("r8", table="daily", fn="max", column="stamp_day"),
                    agg("r9", table="daily", fn="min", column="idx")])
    assert values(facts) == [1008.5, 300, 516, 10, 24, 237, 404.4, "2025-03-10", 1]
    assert facts[6].note == "shown 404.40"
    assert facts[7].note == ""


def test_decimals_round_half_up_and_default():
    facts, _ = run([agg("r1", table="gap", column="v", fn="mean", per="date", decimals=0),
                    agg("r2", table="gap", column="v", fn="mean", per="date", decimals=1),
                    agg("r3", table="gap", column="v", fn="mean", per="date"),
                    agg("r4", table="daily", fn="mean", decimals=0),
                    agg("r5", table="gap", column="v", fn="mean", decimals=10)], tables=Tables(
        {**GAP.tables, **FIX.tables}))
    assert values(facts) == [4.5, 4.5, 4.5, 404.4, 3]
    assert [f.note for f in facts] == ["shown 5", "shown 4.5", "shown 4.50", "shown 404", "shown 3"]


def test_empty_selection_and_values_missing_from_a_column():
    nothing = [("alpha", ">", 100000)]
    facts, _ = run([agg("r1", fn="count", column=None, filters=nothing), agg("r2", filters=nothing),
                    agg("r3", fn="max", filters=nothing), agg("r4", fn="count_distinct", filters=nothing),
                    agg("r5", group_by=["slot"], filters=nothing), agg("r6", fn="mean", per="date", filters=nothing)])
    assert values(facts) == [0, None, None, 0, None, None]
    assert facts[0].note == "shown 0"
    assert [f.note for f in facts[1:3]] == ["no rows match"] * 2
    assert facts[4].name == "[r5] sum of alpha in table hourly where alpha is above 100000 grouped by slot (0 rows)"
    blanks = Tables.from_csv_texts({"b": "k,v\nx,\ny,2\n"})
    facts, _ = run([agg("r1", table="b", column="v"), agg("r2", table="b", column="v", fn="mean", filters=[("k", "=", "x")]),
                    agg("r3", table="b", column="v", fn="count")], tables=blanks)
    assert values(facts) == [2, None, 1]
    assert facts[1].note == "no values in the column"


def test_per_date_uses_the_per_date_totals():
    facts, _ = run([agg("r1", fn="mean", per="date"), agg("r2", per="date"), agg("r3", fn="max", per="date"),
                    agg("r4", fn="min", per="date", filters=[("slot", "<=", 1)])])
    # per-date alpha: 300 324 348 357 396 420 444 437 492 516; slots 0 and 1 per date: (n) + (n + 1) = 2n + 1
    assert values(facts) == [pytest.approx(403.4), 4034, 516, 3]
    assert facts[0].name == "[r1] mean of the per-date totals of alpha in table hourly (10 dates)"


def test_per_date_with_two_denominators_dates_present_and_calendar_days():
    facts, _ = run([agg("r1", table="gap", column="v", fn="mean", per="date", missing_as_zero=True)], tables=GAP)
    assert values(facts) == [4.5, 3]  # totals 4 and 5; 9 / 2 dates present, 9 / 3 calendar days
    assert facts[0].name == "[r1] mean of the per-date totals of v in table gap over the dates present (2 dates)"
    assert facts[1].name == ("[r1] mean of the per-date totals of v in table gap over calendar days from "
                             "2025-01-01 to 2025-01-03 (3 days)")
    assert facts[0].note == "shown 4.50; mean over the 2 dates present"
    assert facts[1].note == "shown 3; mean counting the 1 missing days as zero, over 3 days"
    full, _ = run([agg("r1", fn="mean", per="date", missing_as_zero=True)])
    assert values(full) == [pytest.approx(403.4)] * 2
    none, _ = run([agg("r1", table="gap", column="v", fn="mean", per="date", missing_as_zero=True,
                       filters=[("d", ">", "2030-01-01")])], tables=GAP)
    assert values(none) == [None] and none[0].note == "no rows match"
    ranged, _ = run([agg("r1", table="gap", column="v", fn="mean", per="date", missing_as_zero=True,
                         filters=[("d", ">=", "2025-01-03")])], tables=GAP)
    assert values(ranged) == [5, 5]


def test_missing_as_zero_on_a_grid_without_grouping():
    facts, _ = run([agg("r1", table="gap", column="v", fn="mean", missing_as_zero=True)], tables=GAP)
    # 9 over 3 rows present; 2 dates x 2 labels = 4 cells
    assert values(facts) == [3, 2.25]
    assert facts[1].name == "[r1] mean of v in table gap counting missing cells as zero (4 cells)"
    assert facts[1].note == "shown 2.25; mean counting the 1 missing cells as zero, over 4 cells"
    filtered, _ = run([agg("r1", table="gap", column="v", fn="mean", missing_as_zero=True,
                           filters=[("s", "=", "b")])], tables=GAP)
    assert values(filtered) == [3, 1.5]  # labels in scope: b only; dates in scope: both; 3 over 2 cells...


def test_missing_as_zero_grouped_by_date_and_by_label():
    by_date, _ = run([agg("r1", table="gap", column="v", fn="mean", missing_as_zero=True, group_by=["d"])],
                     tables=GAP)
    assert values(by_date) == [2, 2, 5, 2.5]  # 2025-01-01: 4/2 and 4/2 labels; 2025-01-03: 5/1 and 5/2 labels
    assert by_date[3].name == "[r1] mean of v in table gap for d=2025-01-03 counting missing cells as zero (2 cells)"
    assert by_date[3].note == "shown 2.50; mean counting the 1 missing cells as zero, over 2 cells"
    by_label, _ = run([agg("r1", table="gap", column="v", fn="mean", missing_as_zero=True, group_by=["s"])],
                      tables=GAP)
    assert values(by_label) == [3, 3, 3, 1.5]  # a: 6/2 present and 6/2 dates; b: 3/1 present and 3/2 dates
    assert by_label[2].name.endswith("for s=b over the rows present (1 rows)")


def test_missing_as_zero_on_the_fixture_by_date_and_by_slot():
    facts, _ = run([agg("r1", fn="mean", missing_as_zero=True, group_by=["stamp_day"],
                        filters=[("stamp_day", "in", ["2025-03-04", "2025-03-08"])])])
    assert values(facts) == [pytest.approx(357 / 22), 357 / 24, pytest.approx(437 / 23), 437 / 24]
    assert facts[0].name.endswith("for stamp_day=2025-03-04 over the rows present (22 rows)")
    by_slot, _ = run([agg("r1", fn="mean", missing_as_zero=True, group_by=["slot"],
                          filters=[("stamp_day", "between", ["2025-03-03", "2025-03-05"]), ("slot", "<=", 4)])],
                  rl=WIDE)
    # slot 0: 12 over 3 dates both ways; slot 3: 6 + 8 = 14 over 2 present and 3 dates
    assert values(by_slot)[:2] == [4, 4]
    assert values(by_slot)[6:8] == [7, pytest.approx(14 / 3)]
    assert len(by_slot) == 10


def test_missing_as_zero_groups_are_capped():
    facts, _ = run([agg("r1", fn="mean", missing_as_zero=True, group_by=["slot"])], limits=TableLimits(max_groups=2))
    assert len(facts) == 5 and facts[4].value == 22


def test_missing_as_zero_on_a_date_time_column():
    facts, _ = run([agg("r1", table="ts", column="v", fn="mean", missing_as_zero=True)], tables=STAMPS)
    assert values(facts) == [pytest.approx(7 / 3), 1.75]
    assert facts[1].name.endswith("(4 cells)")


def test_expressions_over_earlier_results():
    facts, rejected = run([
        agg("r1", table="daily", filters=[("stamp_day", "=", "2025-03-07")]),
        agg("r2", filters=[("stamp_day", "=", "2025-03-07")]),
        expr("r3", "(r1 - r2) / r2 * 100", decimals=1),
        expr("r4", "r2 * 4"),
        agg("r5", filters=ON_04, fn="count", column=None),
        expr("r6", "r2 * 0.5 + r5 * 3"),
        expr("r7", "round(r1 / r5, 2)"),
    ])
    assert rejected == []
    assert values(facts)[:2] == [454, 444]
    assert facts[2].value == pytest.approx(10 / 444 * 100)
    assert facts[2].name == "[r3] (r1 - r2) / r2 * 100 with r1 = 454 and r2 = 444"
    assert facts[2].note == "shown 2.3"
    assert facts[3].value == 1776 and facts[3].note == "shown 1776"
    assert values(facts)[4:] == [22, 444 * 0.5 + 66, 20.64]  # 454 / 22 = 20.636...
    assert facts[2].refs == ()


def test_expression_problems_are_rejected_and_later_requests_still_run():
    facts, rejected = run([
        agg("r1", group_by=["slot"]),
        agg("r2", fn="count", column=None, filters=[("alpha", ">", 100000)]),
        agg("r3", table="daily"),
        expr("e1", "r3 + r1"),
        expr("e2", "r3 / r2"),
        expr("e3", "r3 * 2"),
        agg("r4", table="nope"),
        expr("e4", "r4 + 1"),
    ])
    assert rejected[0].startswith("e1: the expression uses r1, which is not an earlier request with one number")
    assert rejected[1] == "e2: division by zero"
    assert rejected[2].startswith("r4: unknown table 'nope'")
    assert rejected[3].startswith("e4: the expression uses r4")
    assert len(rejected) == 4
    assert [f.name for f in facts][-1] == "[e3] r3 * 2 with r3 = 4044" and facts[-1].value == 8088


def test_expression_cannot_use_a_later_or_two_denominator_result():
    _, rejected = run([expr("e1", "r1 + 1"),
                       agg("r1", fn="mean", filters=ON_04, missing_as_zero=True), expr("e2", "r1 + 1")])
    assert len(rejected) == 2 and all("not an earlier request with one number" in r for r in rejected)


def test_execute_rejections_are_prefixed_by_the_id_and_the_rest_runs():
    facts, rejected = run([agg("r1", table="houry"), agg("r2", column="alfa"), agg("r3", fn="sum", column="stamp_day"),
                           agg("r4", filters=[("slot", "=", "x")]), agg("r5", top={"n": 2}), agg("r6")])
    assert len(rejected) == 5 and rejected[0].startswith("r1: unknown table 'houry'")
    assert rejected[1].startswith("r2: unknown column 'alfa'")
    assert rejected[2].startswith("r3: sum needs a numeric column")
    assert rejected[3].startswith("r4: 'x' is not a number")
    assert rejected[4] == "r5: top needs group_by"
    assert values(facts) == [4034]


def test_execute_limits_the_number_of_requests_and_repeated_ids():
    limits = TableLimits(max_requests=2)
    requests = [Request("r1", "aggregate", "daily", measure=Measure("sum", "alpha")),
                Request("r1", "aggregate", "daily", measure=Measure("sum", "beta")),
                Request("r3", "aggregate", "daily", measure=Measure("sum", "alpha"))]
    facts, rejected = execute(requests, FIX, limits)
    assert values(facts) == [4044, 10]
    assert rejected == ["r1: the id is used twice", "r3: more than 2 requests, left out"]


def test_execute_does_not_change_the_tables():
    before = {k: tuple(dict(r) for r in v) for k, v in FIX.tables.items()}
    run([agg("r1", group_by=["slot"]), agg("r2", fn="mean", missing_as_zero=True)])
    assert {k: tuple(dict(r) for r in v) for k, v in FIX.tables.items()} == before


def test_a_damaged_table_gives_rejections_not_errors():
    empty = Tables.from_csv_texts({"e": "a,b\n"})
    facts, rejected = run([agg("r1", table="e", column="a"), agg("r2", table="e", fn="count", column=None)],
                          tables=empty)
    assert values(facts) == [0] and rejected == ["r1: unknown column 'a' in e"]
    ragged = Tables.from_csv_texts({"r": "a,b\n1\n2,3,4\n5,6\n"})
    facts, rejected = run([agg("r1", table="r", column="a"), agg("r2", table="r", column="b")], tables=ragged)
    assert values(facts) == [8, 9] and rejected == []


# ------------------------------------------------------------------------------------------------------ the prompt

def test_prompt_names_every_table_and_column_and_stays_short():
    text = request_prompt(FIX, TableLimits())
    for stem, columns in {"hourly": ["stamp_day", "slot", "alpha", "beta", "gamma", "idx", "scaled"],
                          "daily": ["stamp_day", "alpha", "beta", "gamma", "idx"]}.items():
        assert stem in text
        for column in columns:
            assert column in text
    assert "hourly (237 rows)" in text and "daily (10 rows)" in text
    assert "date key stamp_day + sub-key slot" in text
    assert "scaled float" in text and "slot int" in text and "stamp_day date" in text
    assert len(text) < 2500
    assert '{"requests": []}' in text and "at most 8 requests" in text
    assert "<table>" in text and "<column>" in text


def test_prompt_follows_the_limits_and_tables_without_a_date_key():
    text = request_prompt(CITIES, TableLimits(max_requests=3, max_top=5))
    assert "at most 3 requests" in text and "n up to 5" in text
    assert "- cities (3 rows): city (text; 3 values: Skopje 1, Bitola 1, Ohrid 1), pop int 40..500\n" in text and "date key" not in text.split("Ask for")[0]
    stamps = request_prompt(STAMPS)
    assert "date key ts + sub-key ts" not in stamps and "(time of day is the sub-key)" in stamps


def test_huge_float_sum_is_shown_not_raised():
    huge = Tables.from_csv_texts({"h": "v\n1e30\n2e30\n"})
    facts, rejected = run([agg("r1", table="h", column="v")], tables=huge)
    assert rejected == [] and len(facts) == 1 and facts[0].value == 3e30
    assert facts[0].note.startswith("shown ")


def test_per_date_needs_a_numeric_column():
    items = [agg("r1", fn="max", column="stamp_day", per="date"), agg("r2", column="alpha")]
    facts, rejected = run(items)
    assert values(facts) == [4034]
    assert len(rejected) == 1 and rejected[0].startswith("r1: per \"date\" needs a numeric column")


def test_a_request_that_raises_is_rejected_and_the_others_run(monkeypatch):
    from genai_skopje.tables import requests as module
    real = module._run_plain

    def boom(rid, plan, rows, limits):
        if rid == "r1":
            raise RuntimeError("odd data")
        return real(rid, plan, rows, limits)

    monkeypatch.setattr(module, "_run_plain", boom)
    facts, rejected = run([agg("r1"), agg("r2", column="beta")])
    assert values(facts) == [5460]
    assert rejected == ["r1: could not be computed"]


def test_the_example_of_the_prompt_is_valid_by_its_own_grammar():
    text = request_prompt(FIX).replace("<table>", "hourly").replace("<column>", "alpha")
    line = next(l for l in text.splitlines() if l.startswith('{"requests": [{"id"'))
    requests, errors = parse_requests(line)
    assert errors == [] and len(requests) >= 3
    facts, rejected = execute(requests, FIX)
    assert rejected == []
    assert any(r.kind == "expression" for r in requests)


def test_top_n_names_the_groups_tied_with_the_last_one_kept():
    tied = Tables.from_csv_texts({"g": "k,v\na,5\nb,3\nc,3\nd,3\ne,1\n"})
    facts, rejected = run([agg("r1", table="g", column="v", group_by=["k"], top={"n": 2})], tables=tied)
    assert rejected == []
    assert [f.value for f in facts[:2]] == [5, 3] and "k=b" in facts[1].name
    assert len(facts) == 3 and facts[2].value == 2
    assert "tied with 2 more groups" in facts[2].note and "k=c" in facts[2].note and "k=d" in facts[2].note
    assert facts[2].unit == "groups"
    many = Tables.from_csv_texts({"g": "k,v\na,5\n" + "".join(f"t{i},3\n" for i in range(4))})
    facts, _ = run([agg("r1", table="g", column="v", group_by=["k"], top={"n": 2})], tables=many,
                   limits=TableLimits(max_requests=20, max_shown=2))
    assert facts[-1].note == "tied with 3 more groups: k=t1; k=t2; and 1 more"
    free = Tables.from_csv_texts({"g": "k,v\na,5\nb,3\nc,2\n"})
    facts, _ = run([agg("r1", table="g", column="v", group_by=["k"], top={"n": 2})], tables=free)
    assert len(facts) == 2


def test_missing_as_zero_allows_filters_only_on_the_date_and_the_sub_key():
    mean = Measure("mean", "alpha")
    ok = (Filter("stamp_day", ">=", "2025-03-02"), Filter("slot", "<", 12))
    assert check(one(measure=mean, missing_as_zero=True, filters=ok)) == []
    bad = (Filter("beta", ">", 20),)
    assert "only on the date column or the sub-key" in check(one(measure=mean, missing_as_zero=True, filters=bad))[0]
    assert "only on the date column or the sub-key" in check(
        one(measure=mean, missing_as_zero=True, per="date", filters=bad))[0]
    assert check(one(measure=mean, filters=bad)) == []


def test_limits_come_from_outside_instead_of_being_buried_in_code():
    from genai_skopje.tables.expr import ExprLimits
    one_column = TableLimits(max_group_by=1)
    assert check(one(group_by=("slot", "alpha")), limits=one_column) == ["group_by takes at most 1 columns"]
    assert check(one(group_by=("slot", "alpha"))) == []
    assert check(one(decimals=4), limits=TableLimits(max_decimals=3)) == ["decimals must be from 0 to 3"]
    assert check(one(decimals=10)) == []
    tight = request_prompt(FIX, TableLimits(max_prompt_columns=2))
    assert "hourly (237 rows): stamp_day date 2025-03-01..2025-03-10, slot int 0..23; date key" in tight and "alpha float" not in tight
    wrong = one(filters=(Filter("alp", ">", 1),))
    assert "alpha" in check(wrong)[0]
    assert "alpha" not in check(wrong, limits=TableLimits(close_cutoff=0.99, max_suggestions=0))[0]
    long = Request("r2", "expression", expr="r1 + r1 + r1 + r1")
    assert check(long, earlier=("r1",)) == []
    assert "longer than 5 characters" in check(long, earlier=("r1",), expr_limits=ExprLimits(max_length=5))[0]
    requests, _ = parse_requests(json.dumps({"requests": [agg("r1"), expr("r2", "r1 + r1 + r1")]}))
    _, rejected = execute(requests, FIX, TableLimits(), ExprLimits(max_length=5))
    assert len(rejected) == 1 and rejected[0].startswith("r2:")
    rounded = expr("r3", "round(r1, 3)")
    requests, _ = parse_requests(json.dumps({"requests": [agg("r1"), rounded]}))
    facts, rejected = execute(requests, FIX, TableLimits(), ExprLimits(max_decimals=2))
    assert len(rejected) == 1 and "from 0 to 2" in rejected[0]


def test_expression_with_three_names_reads_with_commas_and_and():
    facts, _ = run([agg("r1", table="daily"), agg("r2", table="daily", column="beta"),
                    agg("r3", table="daily", column="gamma"), expr("r4", "r1 + r2 - r3")])
    assert facts[3].name == "[r4] r1 + r2 - r3 with r1 = 4044, r2 = 5460 and r3 = 9504"
    assert facts[3].value == 0


def test_units_of_counts_and_distinct_values():
    facts, _ = run([agg("r1", fn="count", column="alpha"), agg("r2", fn="count_distinct", column="slot"),
                    agg("r3", fn="min", table="daily"), agg("r4", fn="max", table="daily", column="stamp_day")])
    assert [f.unit for f in facts] == ["values", "values", "", ""]
    assert facts[0].name == "[r1] count of filled cells of alpha in table hourly (237 rows)"
    assert facts[1].name == "[r2] number of distinct values of slot in table hourly (237 rows)"
    assert facts[2].name == "[r3] smallest value of alpha in table daily (10 rows)"
    assert facts[3].name == "[r4] largest value of stamp_day in table daily (10 rows)"


# ------------------------------------------------------------------------------------------ the part of the question

def test_a_request_may_carry_the_part_of_the_question_it_answers():
    requests, errors = parse_requests(json.dumps({"requests": [agg("r1", part="total of alpha"),
                                                              expr("r2", "r1 * 2", part="twice that"), agg("r3")]}))
    assert errors == []
    assert [r.part for r in requests] == ["total of alpha", "twice that", None]


def test_the_part_is_a_short_text_or_the_request_is_rejected():
    requests, errors = parse_requests(json.dumps({"requests": [
        agg("r1", part="x" * 200), agg("r2", part="x" * 201), agg("r3", part=5), agg("r4", part=" "),
        expr("r5", "1 + 1", part=["a"])]}))
    assert [r.id for r in requests] == ["r1"]
    assert len(errors) == 4 and all("part" in e for e in errors)


def test_prompt_says_the_requests_are_for_one_part_only_when_a_part_is_given():
    plain = request_prompt(FIX)
    assert "this part of the question" not in plain
    text = request_prompt(FIX, TableLimits(), part="the total of alpha on the\nbusiest day")
    assert "These requests are for this part of the question only: the total of alpha on the busiest day." in text
    assert text.startswith("These requests") and text.index("These requests") < text.index("Tables:")
    assert len(text) < 2700


# ------------------------------------------------------------------------- R6: listed values, rules, row counts

STATUS = Tables.from_csv_texts({"cases": "kind,amount,when\n" + "open,5,2025-01-01\n" * 3 + "closed,7,2025-01-02\n" * 2
                                + "unknown,1,2025-01-03\n"})


def test_prompt_lists_the_values_of_a_small_categorical_column_with_counts():
    text = request_prompt(STATUS)
    assert "kind (text; 3 values: open 3, closed 2, unknown 1)" in text
    assert "amount int 1..7" in text and "when date 2025-01-01..2025-01-03" in text


def test_prompt_gives_only_the_number_of_distinct_values_of_a_large_text_column():
    rows = "".join(f"label{i:03d},{i}\n" for i in range(30))
    big = Tables.from_csv_texts({"t": "name,n\n" + rows})
    text = request_prompt(big)
    assert "name (text; 30 distinct values)" in text and "label000" not in text
    limits = TableLimits(max_listed_values=30)
    assert "label000 1" in request_prompt(big, limits)
    assert "name (text; 0 values" not in text


def test_listed_values_are_cut_to_forty_characters_and_empty_cells_are_not_values():
    long = "x" * 60
    tables = Tables.from_csv_texts({"t": f"c,n\n{long},1\n,2\na,3\na,4\n"})
    text = request_prompt(tables)
    assert "c (text; 2 values: a 2, " + "x" * 40 + " 1)" in text and "x" * 41 not in text


def test_prompt_has_the_rules_for_counting_sums_and_filter_values_and_stays_short():
    text = request_prompt(FIX)
    assert "How many" in text and '{"fn": "count"}' in text and "count_distinct" in text
    assert "only with a value listed" in text and "total of a quantity" in text
    assert len(text) < 3000


def test_prompt_still_respects_the_column_limit_with_listed_values():
    text = request_prompt(STATUS, TableLimits(max_prompt_columns=1))
    assert "kind (text; 3 values" in text and "amount" not in text.split("Ask for")[0]


def test_a_sum_without_grouping_adds_a_fact_with_the_matching_rows():
    facts, _ = run([agg("r1", filters=ON_04)], row_counts=True)
    assert [f.name for f in facts] == [
        "[r1] sum of alpha in table hourly where stamp_day is 2025-03-04 (22 rows)",
        "[r1] rows of table hourly where stamp_day is 2025-03-04"]
    assert facts[1].value == 22 and facts[1].unit == "rows"


def test_a_mean_without_filters_adds_the_row_count_too():
    facts, _ = run([agg("r1", fn="mean", table="daily")], row_counts=True)
    assert facts[-1].name == "[r1] rows of table daily" and facts[-1].value == 10


def test_no_extra_count_when_a_count_with_the_same_filters_exists_or_when_grouped_or_other_fn():
    both, _ = run([agg("r1", filters=ON_04), agg("r2", fn="count", column=None, filters=ON_04)], row_counts=True)
    assert [f.name.split(" ")[0] for f in both] == ["[r1]", "[r2]"]
    later, _ = run([agg("r2", fn="count", column=None, filters=ON_04), agg("r1", filters=ON_04)], row_counts=True)
    assert len(later) == 2
    other, _ = run([agg("r1", filters=ON_04), agg("r2", fn="count", column=None)], row_counts=True)
    assert len(other) == 3
    for item in (agg("r1", group_by=["slot"]), agg("r1", fn="max"), agg("r1", fn="count_distinct", column="slot"),
                 agg("r1", per="date")):
        facts, _ = run([item], limits=TableLimits(max_requests=20, max_groups=2), row_counts=True)
        assert not any(f.name.startswith("[r1] rows of table") for f in facts)
