"""The optional call of the linked-tables family (F03, 30.11.2026): a closed request checked on the data and run.
Synthetic tables of `tablefixtures` (event, unit, member), two small tables of dates and changes built here, and a fake
call. Expected values are counted by hand from the CSV text of the fixtures."""

import pytest

from genai_skopje.answering.prompts import load_prompts
from genai_skopje.linked.ask import AskSettings, AskView, ask_facts, checked, request_schema, run, view_of
from genai_skopje.linked.codebook import Codebook, CodeEntry
from genai_skopje.linked.dates import DateConvention
from genai_skopje.linked.table import Table, TableSet
from genai_skopje.linked.terms import TermMatch
from tablefixtures import small_set

LOG_CSV = """id,stamp
1,2021-03-01 08:30
2,2021-03-01 17:45
3,2021-03-02 08:00
4,2021-03-02 23:10
5,2021-03-06 09:15
"""
CHANGES_CSV = """rec_id,variable,old_value,new_value,changed_date
1,age,5,6,2021-01-01
1,grp,1,2,2021-02-01
2,age,7,8,2021-01-05
"""
LABELS = (("1", "Alpha"), ("2", "Beta"), ("3", "Gamma"), ("5", "Beta"), ("9", "Unknown"))
BOOK = Codebook("book", tuple(CodeEntry("event", "kind", code, label, "", "", row)
                              for row, (code, label) in enumerate(LABELS, 2)))
MATCHES = (TermMatch("event", "kind", "2", "Beta", "exact", 3.0), TermMatch("member", "grp", "1", "Left", "phrase", 2.0))


def table_set() -> TableSet:
    base = small_set()
    tables = dict(base.tables) | {"log": Table.from_csv_text("log", LOG_CSV),
                                  "chg": Table.from_csv_text("chg", CHANGES_CSV)}
    return TableSet(tables, base.codes, base.missing)


TS = table_set()
VIEW = view_of(TS, "Question and Context", "guide text", MATCHES)


def value_of(facts, start):
    found = [f for f in facts if f.name.startswith(start)]
    assert len(found) == 1, [f.name for f in facts]
    return found[0].value


def one(item):
    return checked({"requests": [item]}, VIEW, TS, BOOK)


def facts_of(item, convention=None):
    requests, reasons = one(item)
    assert reasons == [] and len(requests) == 1
    return run(requests, TS, convention)


def test_the_view_lists_the_tables_and_the_ways_of_the_data():
    assert VIEW.tables["member"] == (("ev_key", "sub_no", "age", "grp"), 25)
    assert VIEW.ways[("member", "unit")] == (("ev_key",), ("ev_key", "sub_no"))
    assert VIEW.ways[("event", "member")] == (("ev_key",),)


def test_count_with_a_label_filter_offered_by_the_term_matching():
    # kind "Beta" is code 2 (events 2, 3, 7, 8 -> 4 rows)
    facts = facts_of({"kind": "count", "table": "event",
                      "filters": [{"table": "event", "column": "kind", "op": "=", "values": ["Beta"], "by": "label"}]})

    assert [f.value for f in facts] == [4]


def test_count_of_rows_linked_to_a_filtered_table_by_the_only_way():
    # members of the events with kind Beta: event 2 has 2 members, 3 has 4, 7 has 3, 8 has 2
    item = {"kind": "count", "table": "member",
            "filters": [{"table": "event", "column": "kind", "op": "in", "values": [2], "by": "code"}]}

    assert [f.value for f in facts_of(item)] == [11]
    assert [f.value for f in facts_of(item | {"kind": "distinct", "unit": ["ev_key"]})] == [4]


def test_both_ways_give_both_numbers_and_their_difference():
    # units with flag_a = 1: (2,1) (3,2) (6,1) (8,1) (8,2); members by ev_key: 2+4+3+2 = 11, by ev_key + sub_no: 2+1+2+1+1 = 7
    facts = facts_of({"kind": "count", "table": "member", "way": "both",
                      "filters": [{"table": "unit", "column": "flag_a", "op": "=", "values": [1]}]})

    text = " ".join(f"{f.value} {f.sentence}" for f in facts)
    assert "11" in text and "7" in text and "difference 4" in text
    assert "ev_key + sub_no" in text


def test_the_long_way_alone():
    facts = facts_of({"kind": "count", "table": "member", "way": "long",
                      "filters": [{"table": "unit", "column": "flag_a", "op": "=", "values": ["1"]}]})

    assert [f.value for f in facts] == [7]


def test_sum_of_a_numeric_column():
    # 0.5 + 0.25 + 0.125 + 0.0625 + 1.0 + 0.5 + 0.25 + 0.0; two cells are not numbers
    fact = facts_of({"kind": "sum", "table": "event", "column": "prob"})[0]

    assert fact.value == 2.6875 and "2 cells skipped" in fact.note


def test_share_with_two_denominators():
    # grp 1 (Left): 12 of 25 rows; 3 rows hold the no-data code 9, so 12 of 22
    facts = facts_of({"kind": "share", "table": "member", "column": "grp",
                      "filters": [{"table": "member", "column": "grp", "op": "=", "values": ["Left"], "by": "label"}]})

    text = " ".join(f.sentence for f in facts)
    assert "12 of 25" in text and "12 of 22" in text


def test_flags_count_records_and_distinct_parent_keys():
    # unit rows with flag_a = 1: 5 rows, of 4 distinct events (8 twice)
    facts = facts_of({"kind": "flags", "table": "unit", "column": "flag_a", "unit": ["ev_key"]})

    assert [f.value for f in facts] == [5, 4]


def test_flags_without_a_unit_use_the_shortest_way_of_the_table():
    assert [f.value for f in facts_of({"kind": "flags", "table": "unit", "column": "flag_a"})] == [5, 4]


def test_threshold_counts_below_at_or_below_missing_and_zero():
    # ages 0 7 4 3 4 5 2 5 9 1 0 are below 10 (11 rows), none equal 10, two rows hold 999, two are zero
    facts = facts_of({"kind": "threshold", "table": "member", "column": "age", "threshold": 10})

    assert [f.value for f in facts] == [11, 11, 2, 2]


def test_on_date_and_window_on_date_times():
    assert [f.value for f in facts_of({"kind": "on_date", "table": "log", "date_column": "stamp",
                                       "date": "2021-03-01"})] == [2]
    # 08:00 to 09:00, the end excluded: ids 1 (08:30) and 3 (08:00); on Mondays only id 1
    window = {"kind": "window", "table": "log", "date_column": "stamp", "windows": [{"start": "08:00", "end": "09:00"}]}
    assert [f.value for f in facts_of(window)] == [2]
    assert [f.value for f in facts_of(window | {"weekdays": ["Monday"]})] == [1]


def test_lookup_and_changes():
    facts = facts_of({"kind": "lookup", "table": "event", "key": {"ev_key": 3}})
    assert facts[0].value == 1
    facts = facts_of({"kind": "changes", "table": "chg", "key": {"rec_id": "1"}})
    assert value_of(facts, "number of change rows") == 2
    assert value_of(facts, "number of distinct keys") == 1
    assert len(facts_of({"kind": "changes", "table": "chg"})) == 3 + 2


def test_a_date_written_as_numbers_is_read_by_the_convention_the_caller_gives():
    columns = {"id": ["1", "2"], "stamp": ["07/09/2021", "13/04/2021"]}
    ts = TableSet({"day": Table("day", columns)})
    view = AskView("q", "g", {"day": (("id", "stamp"), 2)}, {})
    requests, reasons = checked({"requests": [{"kind": "on_date", "table": "day", "date_column": "stamp",
                                               "date": "2021-09-07"}]}, view, ts, BOOK)

    assert reasons == []
    assert run(requests, ts, None)[0].value is None  # ambiguous without a convention
    assert run(requests, ts, DateConvention.DMY)[0].value == 1


def _filter(op="=", values=(1,), table="event", column="kind", **more):
    return {"table": table, "column": column, "op": op, "values": list(values)} | more


WINDOW = {"kind": "window", "table": "log", "date_column": "stamp", "windows": [{"start": "08:00", "end": "09:00"}]}
REJECTED = [
    ({"kind": "count", "table": "nothing"}, "no table 'nothing'"),
    ({"kind": "count", "table": "event", "filters": [_filter(table="nothing")]}, "no table 'nothing'"),
    ({"kind": "count", "table": "event", "filters": [_filter(column="nope")]}, "has no column 'nope'"),
    ({"kind": "count", "table": "event", "filters": [_filter(op="like")]}, "operator 'like'"),
    ({"kind": "count", "table": "event", "filters": [_filter(values=["Gamma"], by="label")]}, "'Gamma' were not offered"),
    ({"kind": "count", "table": "event", "filters": [_filter(column="flag_a", values=["Beta"], by="label")]},
     "not offered for 'event.flag_a'"),
    ({"kind": "count", "table": "event", "filters": [_filter(op="<", values=["Beta"], by="label")]}, "needs numbers"),
    ({"kind": "count", "table": "event", "filters": [_filter(values=[7])]}, "'7' are not in the codebook or the data"),
    ({"kind": "count", "table": "event", "filters": [_filter(op="<", values=["x"])]}, "is not a number"),
    ({"kind": "count", "table": "event", "filters": [_filter(op="between", values=[1])]}, "wrong number of values"),
    ({"kind": "count", "table": "event", "filters": [_filter(values=[])]}, "list of 1 to"),
    ({"kind": "count", "table": "event", "filters": [_filter(extra=1)]}, "unknown key(s) extra"),
    ({"kind": "count", "table": "event", "color": "red"}, "unknown key(s) color"),
    ({"kind": "frobnicate", "table": "event"}, "kind 'frobnicate'"),
    ({"kind": "count", "table": "member", "filters": [_filter(table="unit", column="flag_a")]}, "more than one way"),
    ({"kind": "count", "table": "member", "way": "both", "filters": [_filter()]}, "only one way"),
    ({"kind": "count", "table": "member", "way": "long", "filters": [_filter()]}, "no longer way"),
    ({"kind": "count", "table": "log", "filters": [_filter()]}, "no way links"),
    ({"kind": "count", "table": "event", "way": "both"}, "needs a filter on another table"),
    ({"kind": "sum", "table": "event", "way": "both"}, "count or distinct only"),
    ({"kind": "count", "table": "event", "way": "middle"}, "way 'middle'"),
    ({"kind": "distinct", "table": "member"}, "'unit' needs at least one column"),
    ({"kind": "distinct", "table": "member", "unit": ["nope"]}, "no column 'nope'"),
    ({"kind": "sum", "table": "event", "column": "nope"}, "no column 'nope'"),
    ({"kind": "sum", "table": "log", "column": "stamp"}, "holds no numbers"),
    ({"kind": "threshold", "table": "member", "column": "age"}, "'threshold' must be a number"),
    ({"kind": "threshold", "table": "member", "column": "age", "threshold": "abc"}, "is not a number"),
    ({"kind": "flags", "table": "log", "column": "stamp"}, "no way to another table"),
    ({"kind": "on_date", "table": "log", "date_column": "stamp", "date": "2021-02-30"}, "not a real date"),
    ({"kind": "on_date", "table": "log", "date_column": "stamp", "date": "1 March"}, "not a date YYYY-MM-DD"),
    ({"kind": "on_date", "table": "log", "date": "2021-03-01"}, "'date_column' must be"),
    (WINDOW | {"windows": [{"start": "8:00", "end": "09:00"}]}, "not a time HH:MM"),
    (WINDOW | {"windows": [{"start": "08:00", "end": "25:00"}]}, "not a time HH:MM"),
    (WINDOW | {"windows": []}, "1 to 4 windows"),
    (WINDOW | {"windows": [{"start": "08:00", "end": "09:00", "x": 1}]}, "unknown key(s) x"),
    (WINDOW | {"weekdays": ["Funday"]}, "not an English day name"),
    ({"kind": "lookup", "table": "event"}, "'key' needs at least one column"),
    ({"kind": "lookup", "table": "event", "key": {"nope": 1}}, "no column 'nope'"),
    ({"kind": "lookup", "table": "event", "key": {"ev_key": [1]}}, "must be a text or a number"),
    ({"kind": "changes", "table": "event"}, "does not look like a table of changes"),
    ("not an object", "an item must be an object"),
]


@pytest.mark.parametrize("item, reason", REJECTED)
def test_an_item_the_program_cannot_check_is_rejected_with_its_reason(item, reason):
    requests, reasons = one(item)

    assert requests == []
    assert len(reasons) == 1 and reasons[0].startswith("request 1: ") and reason in reasons[0]


def test_a_code_of_the_codebook_that_the_data_does_not_hold_is_accepted():
    requests, reasons = one({"kind": "count", "table": "event", "filters": [_filter(values=["05"])]})

    assert reasons == [] and len(requests) == 1


def test_too_many_requests_keep_the_first_ones_and_reject_the_rest():
    item = {"kind": "count", "table": "event"}
    requests, reasons = checked({"requests": [item] * 5}, VIEW, TS, BOOK, AskSettings(max_requests=4))

    assert len(requests) == 4
    assert reasons == ["1 items beyond the limit of 4 were left out"]


def test_all_items_beyond_the_limit_give_one_reason_and_are_not_checked():
    items = [{"kind": "count", "table": "event"}] * 2 + [{"kind": "count", "table": "nothing"}] * 5
    requests, reasons = checked({"requests": items}, VIEW, TS, BOOK, AskSettings(max_requests=2))

    assert len(requests) == 2 and reasons == ["5 items beyond the limit of 2 were left out"]


def test_a_reason_is_cut_to_the_setting_length():
    item = {"kind": "count", "table": "x" * 500}
    _, reasons = checked({"requests": [item]}, VIEW, TS, BOOK)
    _, short = checked({"requests": [item]}, VIEW, TS, BOOK, AskSettings(max_reason=40))

    assert len(reasons[0]) == 160 and reasons[0].endswith("...")
    assert len(short[0]) == 40 and short[0].startswith("request 1: there is no table")


def test_at_most_max_requests_cannot_be_determined_facts():
    ask = FakeAsk(*[{"requests": [{"kind": "count", "table": f"n{i}"} for i in range(6)]}] * 2)

    facts = ask_facts(ask, VIEW, TS, BOOK, None, AskSettings(max_requests=3))

    assert len(facts) == 3 and all(f.value is None for f in facts)


@pytest.mark.parametrize("item, key", [
    ({"kind": "flags", "table": "unit", "column": "flag_a", "filters": [_filter()]}, "filters"),
    ({"kind": "lookup", "table": "event", "key": {"ev_key": 1}, "filters": [_filter(values=["Gamma"], by="label")]},
     "filters"),
    ({"kind": "sum", "table": "event", "column": "prob", "unit": ["ev_key"]}, "unit"),
    ({"kind": "sum", "table": "event", "column": "prob", "threshold": 3}, "threshold"),
    ({"kind": "count", "table": "event", "column": "kind"}, "column"),
    ({"kind": "on_date", "table": "log", "date_column": "stamp", "date": "2021-03-01", "key": {"id": 1}}, "key"),
])
def test_a_key_the_kind_does_not_use_rejects_the_item_naming_the_key(item, key):
    requests, reasons = one(item)

    assert requests == [] and len(reasons) == 1 and f"the key '{key}' is not used by kind" in reasons[0]


def test_an_empty_value_of_an_unused_key_is_harmless():
    item = {"kind": "sum", "table": "event", "column": "prob", "unit": [], "filters": [], "threshold": None, "way": ""}

    assert one(item)[1] == []


def test_a_valid_item_stays_when_another_is_rejected():
    reply = {"requests": [{"kind": "count", "table": "nothing"}, {"kind": "count", "table": "event"}]}
    requests, reasons = checked(reply, VIEW, TS, BOOK)

    assert [r.table for r in requests] == ["event"] and len(reasons) == 1 and reasons[0].startswith("request 1:")


@pytest.mark.parametrize("reply", [None, [], "x", {}, {"requests": "x"}, {"requests": None}])
def test_a_reply_that_is_not_the_closed_object_is_rejected_whole(reply):
    requests, reasons = checked(reply, VIEW, TS, BOOK)

    assert requests == [] and reasons == ["the reply must be an object with a list 'requests'"]


def test_an_extra_key_of_the_reply_rejects_it_whole():
    requests, reasons = checked({"requests": [{"kind": "count", "table": "event"}], "note": "x"}, VIEW, TS, BOOK)

    assert requests == [] and reasons == ["the reply has unknown key(s) note"]


def test_the_schema_is_closed_and_bounded():
    schema = request_schema(AskSettings(max_requests=3, max_windows=2))
    item = schema["properties"]["requests"]["items"]

    assert schema["additionalProperties"] is False and item["additionalProperties"] is False
    assert schema["properties"]["requests"]["maxItems"] == 3 and item["properties"]["windows"]["maxItems"] == 2
    assert item["properties"]["kind"]["enum"] == ["count", "distinct", "sum", "share", "flags", "threshold", "on_date",
                                                  "window", "lookup", "changes"]
    assert set(item["properties"]) >= {"kind", "table", "unit", "filters", "way", "column", "threshold", "date",
                                       "windows", "weekdays", "key", "date_column", "time_column"}


class FakeAsk:
    """The family's call: gives the replies in order and records what it was asked."""

    def __init__(self, *replies):
        self.prompts = load_prompts()
        self.replies = list(replies)
        self.calls = []

    def __call__(self, system, prompt, schema, max_tokens):
        self.calls.append((system, prompt, schema, max_tokens))
        return self.replies.pop(0) if self.replies else None


GOOD = {"requests": [{"kind": "count", "table": "event"}]}
BAD = {"requests": [{"kind": "count", "table": "nothing"}]}


def test_a_valid_reply_is_run_in_one_call_with_the_prompt_the_data_fills():
    ask = FakeAsk(GOOD)
    settings = AskSettings(max_tokens=321)

    facts = ask_facts(ask, VIEW, TS, BOOK, None, settings)

    assert [f.value for f in facts] == [10]
    assert len(ask.calls) == 1
    system, prompt, schema, max_tokens = ask.calls[0]
    assert system == load_prompts().fill("linked_ask_system") and max_tokens == 321
    assert schema == request_schema(settings)
    assert "Question and Context" in prompt and "guide text" in prompt
    assert "member: ev_key, sub_no, age, grp; 25 rows" in prompt
    assert "member - unit: short = ev_key; long = ev_key + sub_no" in prompt
    assert "event.kind: 2 = Beta" in prompt and prompt.endswith("Give back the JSON object of the instructions.")
    assert "Why the last request was rejected:\n(none)" in prompt


def test_a_second_call_is_made_only_after_a_rejection_and_carries_the_reasons():
    ask = FakeAsk(BAD, GOOD)

    facts = ask_facts(ask, VIEW, TS, BOOK, None)

    assert [f.value for f in facts] == [10] and len(ask.calls) == 2
    assert "request 1: there is no table 'nothing'" in ask.calls[1][1]


def test_the_attempts_are_limited_and_the_last_reasons_become_facts():
    ask = FakeAsk(BAD, BAD, GOOD)

    facts = ask_facts(ask, VIEW, TS, BOOK, None)

    assert len(ask.calls) == 2 and len(facts) == 1
    assert facts[0].topic == "count" and facts[0].value is None and facts[0].name.endswith("cannot be determined")
    assert "there is no table 'nothing'" in facts[0].note
    assert len(ask_facts(FakeAsk(BAD, GOOD), VIEW, TS, BOOK, None, AskSettings(attempts=1))) == 1


def test_a_none_reply_gives_no_request_facts_and_no_second_call():
    ask = FakeAsk(None, GOOD)

    assert ask_facts(ask, VIEW, TS, BOOK, None) == [] and len(ask.calls) == 1


def test_an_empty_request_asks_for_nothing_and_is_not_asked_again():
    ask = FakeAsk({"requests": []}, GOOD)

    assert ask_facts(ask, VIEW, TS, BOOK, None) == [] and len(ask.calls) == 1


def test_a_partly_valid_reply_runs_its_valid_items_without_a_second_call():
    ask = FakeAsk({"requests": [BAD["requests"][0], GOOD["requests"][0]]}, GOOD)

    facts = ask_facts(ask, VIEW, TS, BOOK, None)

    assert [f.value for f in facts] == [10] and len(ask.calls) == 1


def test_the_guide_is_cut_and_empty_parts_say_none():
    view = AskView("", "g" * 50, {"event": (("ev_key",), 10)}, {}, ())
    ask = FakeAsk(GOOD)

    ask_facts(ask, view, TS, BOOK, None, AskSettings(guide_max_chars=10))

    prompt = ask.calls[0][1]
    assert "g" * 10 + "\n" in prompt and "g" * 11 not in prompt
    assert "Ways to link two tables:\n(none)" in prompt and "mentions (table.column: code = label):\n(none)" in prompt
    assert "Question and Context:\n(none)" in prompt


def test_the_prompt_files_carry_the_fields_the_code_fills():
    prompts = load_prompts()

    assert prompts.fields("linked_ask_system") == set()
    assert prompts.fields("linked_ask") == {"question", "guide", "tables", "ways", "terms", "kinds", "previous"}


# The kinds of one part (skeleton v2): the schema, the check and the prompt know only the kinds the part may ask for.

PART_KINDS = ("on_date", "window")


def test_the_schema_offers_only_the_kinds_of_the_part():
    item = request_schema(AskSettings(), PART_KINDS)["properties"]["requests"]["items"]

    assert item["properties"]["kind"]["enum"] == ["on_date", "window"]


def test_an_item_of_a_kind_the_part_does_not_ask_for_is_rejected_with_the_reason():
    requests, reasons = checked(GOOD, VIEW, TS, BOOK, AskSettings(), PART_KINDS)

    assert requests == [] and len(reasons) == 1
    assert "kind 'count' is not asked for here" in reasons[0] and "on_date, window" in reasons[0]


def test_an_item_of_a_kind_of_the_part_is_accepted():
    item = {"kind": "on_date", "table": "log", "date_column": "stamp", "date": "2021-03-01"}

    requests, reasons = checked({"requests": [item]}, VIEW, TS, BOOK, AskSettings(), PART_KINDS)

    assert reasons == [] and [r.kind for r in requests] == ["on_date"]


def test_the_two_ways_need_the_way_both_and_any_other_way_is_rejected():
    flt = [{"table": "unit", "column": "flag_a", "op": "=", "values": [1]}]
    for way in ({}, {"way": "short"}, {"way": "long"}):
        requests, reasons = checked({"requests": [{"kind": "count", "table": "member", "filters": flt} | way]},
                                    VIEW, TS, BOOK, AskSettings(), ("count", "distinct"), True)
        assert requests == [] and "way 'both'" in reasons[0]
    both = {"kind": "count", "table": "member", "filters": flt, "way": "both"}
    requests, reasons = checked({"requests": [both]}, VIEW, TS, BOOK, AskSettings(), ("count", "distinct"), True)
    assert reasons == [] and len(requests) == 1


def test_the_prompt_names_the_kinds_of_the_part_and_the_schema_holds_only_them():
    ask = FakeAsk({"requests": []})

    ask_facts(ask, VIEW, TS, BOOK, None, AskSettings(), PART_KINDS)

    _, prompt, schema, _ = ask.calls[0]
    assert "on_date, window" in prompt
    assert schema["properties"]["requests"]["items"]["properties"]["kind"]["enum"] == ["on_date", "window"]


def test_the_prompt_says_how_to_give_the_two_ways():
    ask = FakeAsk({"requests": []})

    ask_facts(ask, VIEW, TS, BOOK, None, AskSettings(), ("count", "distinct"), True)

    assert 'way "both"' in ask.calls[0][1]


def test_a_rejection_for_the_kind_gives_a_second_call_and_then_the_facts_of_the_valid_item():
    ask = FakeAsk(GOOD, {"requests": [{"kind": "on_date", "table": "log", "date_column": "stamp",
                                       "date": "2021-03-01"}]})

    facts = ask_facts(ask, VIEW, TS, BOOK, None, AskSettings(), PART_KINDS)

    assert [f.value for f in facts] == [2] and len(ask.calls) == 2
    assert "kind 'count' is not asked for here" in ask.calls[1][1]
