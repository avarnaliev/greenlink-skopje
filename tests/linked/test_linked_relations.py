from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.relations import Relation, RelationSettings, relation_facts, relations, way_text
from genai_skopje.linked.table import Table, TableSet
from tablefixtures import small_set

NO_FLAG = RelationSettings(ignore_columns=frozenset({"flag_a"}))


def test_ways_between_the_three_tables():
    found = {(r.a, r.b): r.ways for r in relations(small_set())}
    assert found == {
        ("event", "member"): (("ev_key",),),
        ("event", "unit"): (("ev_key",),),
        # the key of event, and the key of unit (event key + sub-record number)
        ("member", "unit"): (("ev_key",), ("ev_key", "sub_no")),
    }


def test_only_keys_are_ways_never_a_flag_a_sub_number_alone_or_a_key_with_a_flag():
    # flag_a is shared by event and unit, sub_no by unit and member: none is a key, and (ev_key, flag_a) holds a
    # smaller key (ev_key) in event
    ways = {w for r in relations(small_set()) for w in r.ways}
    assert ways == {("ev_key",), ("ev_key", "sub_no")}
    assert relations(small_set()) == relations(small_set(), NO_FLAG)


def test_a_small_share_of_duplicates_can_be_allowed_for_a_key():
    ts = TableSet({"a": Table("a", {"k": ["1", "2", "3", "3"]}), "b": Table("b", {"k": ["1", "1", "2", "3"]})})
    assert relations(ts) == []
    assert relations(ts, RelationSettings(max_duplicate_share=0.25)) == [Relation("a", "b", (("k",),))]


def test_a_key_of_either_table_is_enough_and_empty_parts_are_ignored():
    ts = TableSet({"a": Table("a", {"k": ["1", "2", "", ""]}), "b": Table("b", {"k": ["1", "1", "2", "2"]})})
    assert relations(ts) == [Relation("a", "b", (("k",),))]  # unique in a once the two empty cells are left out


def test_max_way_size_limits_combinations():
    found = relations(small_set(), RelationSettings(max_way_size=1))
    assert all(len(w) == 1 for r in found for w in r.ways)


def test_columns_without_overlapping_values_are_not_ways():
    ts = TableSet({"a": Table("a", {"k": ["1", "2"]}), "b": Table("b", {"k": ["3", ""]}),
                   "c": Table("c", {"x": ["1"]})})
    assert relations(ts) == []


def test_way_text():
    assert way_text(("ev_key", "sub_no")) == "ev_key + sub_no"
    assert relations(small_set())[0] == Relation("event", "member", (("ev_key",),))


def test_relation_facts_tell_how_complete_each_way_is():
    facts = {f.name: f for f in relation_facts(small_set(), NO_FLAG)}
    by_pair = facts["distinct keys shared by table 'member' and table 'unit' when linked by ev_key + sub_no"]
    # member has 14 distinct (ev_key, sub_no); unit has 15; unit (1, 2) has no member
    assert by_pair.value == 14 and by_pair.unit == "count" and by_pair.topic == "link"
    assert "14 of 15 rows of unit" in by_pair.note and "25 of 25 rows of member" in by_pair.note
    assert by_pair.refs == (RowRef("member"), RowRef("unit"))
    alone = facts["distinct keys shared by table 'member' and table 'unit' when linked by ev_key"]
    assert alone.value == 10
    assert facts["distinct keys shared by table 'event' and table 'member' when linked by ev_key"].value == 10


def test_relation_fact_sentence_says_how_complete_the_link_is():
    sentence = relation_facts(small_set(), NO_FLAG)[0].sentence
    assert sentence == ("Tables 'event' and 'member' share 10 distinct keys when linked by ev_key (event has 10 "
                        "distinct keys and member 10; 10 of 10 rows of event and 25 of 25 rows of member have a "
                        "partner).")
