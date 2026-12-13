from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.lookup import LookupSettings, lookup_facts
from genai_skopje.linked.relations import RelationSettings
from genai_skopje.linked.table import Table, TableSet
from tablefixtures import small_set

TS = small_set()


def by_name(facts):
    return {f.name: f for f in facts}


def test_row_with_all_fields_and_labels():
    facts = lookup_facts(TS, "member", {"ev_key": "3", "sub_no": "3", "age": "4"}, ways=[])
    assert [f.value for f in facts] == [1, "ev_key=3; sub_no=3; age=4; grp=2 (Right)"]
    assert facts[0].topic == "lookup" and facts[0].unit == "count"
    assert facts[0].refs == (RowRef("member", 7),)
    assert facts[1].name == "row 7 of table 'member' with ev_key=3, sub_no=3, age=4" and facts[1].refs == (RowRef("member", 7),)


def test_key_values_are_compared_as_codes():
    assert lookup_facts(TS, "event", {"kind": "02", "ev_key": "8.0"}, ways=[])[0].value == 1


def test_missing_label_and_empty_cells_are_shown_plainly():
    text = lookup_facts(TS, "member", {"ev_key": "9", "sub_no": "1", "grp": "1"}, ways=[])[1].value
    assert text.startswith("ev_key=9; sub_no=1; age=(empty); grp=1 (Left)")


def test_two_rows_share_a_key_and_the_row_limit_applies():
    facts = lookup_facts(TS, "member", {"age": "0"}, ways=[], settings=LookupSettings(row_limit=1))
    assert facts[0].value == 2 and facts[0].refs == (RowRef("member", 2), RowRef("member", 23))
    assert len(facts) == 2 and facts[1].refs == (RowRef("member", 2),)


def test_linked_rows_by_each_way():
    # event 1 has units 1 and 2 and three members, all in unit 1; unit (1, 2) has none by the unit number
    ways = [("ev_key",), ("ev_key", "sub_no")]
    facts = by_name(lookup_facts(TS, "unit", {"ev_key": "1", "sub_no": "2"}, ways=ways))
    assert facts["number of rows of table 'member' linked to row 2 of table 'unit' by ev_key"].value == 3
    assert facts["number of rows of table 'member' linked to row 2 of table 'unit' by ev_key + sub_no"].value == 0
    assert facts["row 1 of table 'member' linked to row 2 of table 'unit' by ev_key"].value.startswith("age=30; ev_key=1;")
    assert facts["number of rows of table 'event' linked to row 2 of table 'unit' by ev_key"].value == 1


def test_linked_rows_listing_is_limited_but_the_count_is_whole():
    facts = lookup_facts(TS, "event", {"ev_key": "1"}, ways=[("ev_key",)], settings=LookupSettings(linked_limit=2))
    member = by_name(facts)["number of rows of table 'member' linked to row 1 of table 'event' by ev_key"]
    assert member.value == 3 and member.refs == (RowRef("member", 1), RowRef("member", 2))
    assert len([f for f in facts if f.name.startswith("row ") and "'member'" in f.name]) == 2


def test_ways_default_to_the_relations_of_the_table():
    facts = by_name(lookup_facts(TS, "event", {"ev_key": "3"}))
    assert facts["number of rows of table 'unit' linked to row 3 of table 'event' by ev_key"].value == 3
    assert facts["number of rows of table 'member' linked to row 3 of table 'event' by ev_key"].value == 4


def test_no_matching_row_counts_zero_and_has_no_links():
    facts = lookup_facts(TS, "event", {"ev_key": "99"})
    assert len(facts) == 1 and facts[0].value == 0 and facts[0].refs == ()


def test_missing_table_column_or_empty_key_cannot_be_determined():
    for table, key in (("nope", {"a": "1"}), ("event", {"nope": "1"}), ("event", {})):
        facts = lookup_facts(TS, table, key)
        assert len(facts) == 1 and facts[0].value is None and facts[0].name.endswith("cannot be determined")


def test_a_way_the_table_does_not_have_is_skipped():
    facts = lookup_facts(TS, "event", {"ev_key": "1"}, ways=[("sub_no",)])
    assert len(facts) == 2


def test_an_empty_key_value_in_the_row_gives_no_links():
    ts = TableSet({"a": Table("a", {"k": ["", "1"], "v": ["x", "y"]}), "b": Table("b", {"k": ["1"]})})
    assert len(lookup_facts(ts, "a", {"v": "x"}, ways=[("k",)])) == 2


def test_default_ways_are_keys_only_and_the_relation_settings_apply():
    names = [f.name for f in lookup_facts(TS, "unit", {"ev_key": "1", "sub_no": "2"})]
    assert not any("flag_a" in n or "by sub_no" in n for n in names)
    assert any("by ev_key + sub_no" in n for n in names)
    only_single = lookup_facts(TS, "unit", {"ev_key": "1", "sub_no": "2"}, relation_settings=RelationSettings(max_way_size=1))
    assert not any("by ev_key + sub_no" in f.name for f in only_single)


def test_lookup_sentences_state_the_row_the_linked_counts_and_the_failure():
    facts = lookup_facts(TS, "member", {"ev_key": "3", "sub_no": "3", "age": "4"}, ways=[("ev_key",)],
                         settings=LookupSettings(linked_limit=1))
    assert facts[0].sentence == "Table 'member' has 1 row with ev_key=3, sub_no=3, age=4."
    assert facts[1].sentence == ("Row 7 of table 'member' (with ev_key=3, sub_no=3, age=4): "
                                 "ev_key=3; sub_no=3; age=4; grp=2 (Right).")
    assert facts[2].sentence == "1 row is in table 'event' linked to row 7 of table 'member' by ev_key."
    assert facts[3].sentence == ("Row 3 of table 'event' (linked to row 7 of table 'member' by ev_key): "
                                 "ev_key=3; kind=2 (Beta); flag_a=1; prob=0.125.")
    assert facts[4].sentence == "3 rows are in table 'unit' linked to row 7 of table 'member' by ev_key."
    [missing] = lookup_facts(TS, "nope", {"a": "1"})
    assert missing.sentence == "Rows of table 'nope' with a=1 cannot be determined: no table 'nope'."


def test_a_key_value_with_a_label_is_shown_with_it_in_the_sentence():
    fact = lookup_facts(TS, "member", {"grp": "9", "age": "11"}, ways=[])[0]
    assert fact.sentence.startswith("Table 'member' has ") and "grp=9 (Unknown)" in fact.sentence


def test_a_linked_row_names_its_age_like_columns_first_and_the_row_itself_keeps_the_order_of_the_table():
    facts = by_name(lookup_facts(TS, "event", {"ev_key": "1"}, ways=[("ev_key",)]))
    linked = facts["row 1 of table 'member' linked to row 1 of table 'event' by ev_key"].value
    assert linked.startswith("age=30; ev_key=1; sub_no=1; grp=1 (Left)")
    assert facts["row 1 of table 'event' with ev_key=1"].value.startswith("ev_key=1; kind=1")
    other = lookup_facts(TS, "event", {"ev_key": "1"}, ways=[("ev_key",)], settings=LookupSettings(first_words=()))
    assert by_name(other)["row 1 of table 'member' linked to row 1 of table 'event' by ev_key"].value.startswith(
        "ev_key=1; sub_no=1; age=30")


def test_the_linked_rows_come_by_the_longest_way_first():
    facts = lookup_facts(TS, "member", {"ev_key": "3", "sub_no": "3", "age": "4"})
    counts = [(f.name, f.value) for f in facts if f.name.startswith("number of rows of table 'unit' linked")]
    assert counts == [
        ("number of rows of table 'unit' linked to row 7 of table 'member' by ev_key + sub_no", 1),
        ("number of rows of table 'unit' linked to row 7 of table 'member' by ev_key", 3)]
    ways = [("ev_key",), ("ev_key", "sub_no")]
    given = [f.name for f in lookup_facts(TS, "member", {"ev_key": "3", "sub_no": "3", "age": "4"}, ways=ways)
             if f.name.startswith("number of rows of table 'unit' linked")]
    assert given == [name for name, _ in counts]
