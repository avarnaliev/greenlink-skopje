from datetime import date

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.linked.changes import (
    ChangeColumns, ChangeSettings, change_facts, guess_change_columns, select_changes)
from genai_skopje.linked.dates import DateConvention
from tests.linked.datefixtures import CHANGES

SPEC = ChangeColumns(("ev_key", "sub_no"), "variable", "old_value", "new_value", "change_date")


def by_name(facts, start):
    return [f for f in facts if f.name.startswith(start)]


def test_guess_change_columns_by_header_words():
    assert guess_change_columns(CHANGES) == SPEC


def test_guess_change_columns_none_without_key_or_variable():
    assert guess_change_columns({"variable": [], "old_value": []}) is None
    assert guess_change_columns({"ev_key": [], "old_value": []}) is None
    assert guess_change_columns({}) is None


def test_guess_change_columns_words_are_settings():
    columns = {"rec": [], "what": [], "was": [], "now": [], "stamp": []}
    settings = ChangeSettings(key_words=("rec",), variable_words=("what",), old_words=("was",),
                              new_words=("now",), date_words=("stamp",))
    assert guess_change_columns(columns, settings) == ChangeColumns(("rec",), "what", "was", "now", "stamp")


def test_select_changes_by_key_and_variable():
    assert select_changes(CHANGES, SPEC) == [0, 1, 2, 3, 4]
    assert select_changes(CHANGES, SPEC, {"ev_key": "A"}) == [0, 1, 2]
    assert select_changes(CHANGES, SPEC, {"ev_key": "A", "sub_no": "1"}) == [0, 1]
    assert select_changes(CHANGES, SPEC, variable="KIND") == [0, 2, 3]
    assert select_changes(CHANGES, SPEC, {"ev_key": "B"}, "age") == [4]
    assert select_changes(CHANGES, SPEC, {"ev_key": "Z"}) == []


def test_select_changes_missing_column_is_none():
    assert select_changes(CHANGES, SPEC, {"nope": "A"}) is None
    assert select_changes(CHANGES, ChangeColumns(("ev_key",), "nope"), variable="kind") is None


def test_rows_of_one_key_each_with_its_fields():
    facts = change_facts(CHANGES, "chg", SPEC, key={"ev_key": "A"})
    rows = by_name(facts, "change in table")
    assert [f.value for f in rows] == [
        "kind: 1 -> 2 on 2031-01-10", "age: 30 -> 31 on 2031-02-10", "kind: 3 -> 4 on 2031-02-15"]
    assert rows[2].name == "change in table chg (ev_key=A, sub_no=2)"
    assert rows[2].refs == (RowRef("chg", 3, ""),)
    assert all(f.topic == "change" for f in facts)


def test_row_count_and_distinct_keys():
    facts = change_facts(CHANGES, "chg", SPEC, key={"ev_key": "A"})
    [count] = by_name(facts, "number of change rows")
    [distinct] = by_name(facts, "number of distinct keys")
    assert count.value == 3 and count.unit == "count"
    assert distinct.value == 2  # (A, 1) and (A, 2)
    everything = change_facts(CHANGES, "chg", SPEC)
    assert by_name(everything, "number of change rows")[0].value == 5
    assert by_name(everything, "number of distinct keys")[0].value == 3  # (A,1) (A,2) (B,1)


def test_variable_filter_and_per_variable_counts():
    facts = change_facts(CHANGES, "chg", SPEC, variable="kind")
    assert by_name(facts, "number of change rows")[0].value == 3
    assert by_name(facts, "number of distinct keys")[0].value == 3
    per = change_facts(CHANGES, "chg", SPEC, per_variable=True)
    counts = {f.name: f.value for f in by_name(per, "number of change rows of variable")}
    assert counts == {"number of change rows of variable age in table chg": 2,
                      "number of change rows of variable kind in table chg": 3}


def test_date_range_start_included_end_excluded():
    facts = change_facts(CHANGES, "chg", SPEC, key={"ev_key": "A"}, date_from=date(2031, 2, 10),
                         date_until=date(2031, 2, 15))
    assert [f.value for f in by_name(facts, "change in table")] == ["age: 30 -> 31 on 2031-02-10"]
    assert by_name(facts, "number of change rows")[0].value == 1


def test_date_range_leaves_out_an_ambiguous_date_without_a_convention():
    window = {"date_from": date(2024, 1, 1), "date_until": date(2031, 12, 31)}
    facts = change_facts(CHANGES, "chg", SPEC, **window)
    [count] = by_name(facts, "number of change rows")
    assert count.value == 4 and count.note == "1 rows with an unreadable date left out"
    read = change_facts(CHANGES, "chg", SPEC, convention=DateConvention.DMY, **window)
    assert by_name(read, "number of change rows")[0].value == 5  # 05/06/2024 is 5 June


def test_row_facts_are_cut_to_max_rows_but_counts_are_not():
    facts = change_facts(CHANGES, "chg", SPEC, settings=ChangeSettings(max_rows=2))
    assert len(by_name(facts, "change in table")) == 2
    assert by_name(facts, "number of change rows")[0].value == 5


def test_table_without_old_new_or_date_columns():
    columns = {"ev_key": ["A", "B"], "variable": ["kind", "age"]}
    facts = change_facts(columns, "chg", ChangeColumns(("ev_key",), "variable"))
    assert [f.value for f in by_name(facts, "change in table")] == ["kind", "age"]


def test_missing_column_gives_no_facts():
    assert change_facts(CHANGES, "chg", SPEC, key={"nope": "A"}) == []
    assert change_facts(CHANGES, "chg", ChangeColumns(("nope",), "variable")) == []
    assert change_facts(CHANGES, "chg", ChangeColumns(("ev_key",), "nope")) == []


def test_empty_table():
    columns = {"ev_key": [], "variable": []}
    facts = change_facts(columns, "chg", ChangeColumns(("ev_key",), "variable"))
    assert [f.value for f in facts] == [0, 0]


def test_date_range_without_a_date_column_cannot_be_determined():
    no_column = ChangeColumns(("ev_key",), "variable", "old_value", "new_value", "")
    [fact] = change_facts(CHANGES, "chg", no_column, date_from=date(2031, 1, 1))
    assert fact.value is None and "cannot be determined" in fact.name and "no date column" in fact.note
    not_a_column = ChangeColumns(("ev_key",), "variable", date="nope")
    [other] = change_facts(CHANGES, "chg", not_a_column, date_until=date(2031, 1, 1))
    assert other.value is None and "'nope' is not a column" in other.note
    # no range asked: the counts come as before
    assert [f.value for f in change_facts(CHANGES, "chg", no_column) if f.unit == "count"] == [5, 2]


def test_key_is_compared_as_a_code():
    columns = {"ev_key": ["1", "01", "1.0", "2", "A"], "variable": ["k"] * 5}
    spec = ChangeColumns(("ev_key",), "variable")
    assert select_changes(columns, spec, {"ev_key": "1"}) == [0, 1, 2]
    assert select_changes(columns, spec, {"ev_key": "01"}) == [0, 1, 2]
    assert select_changes(columns, spec, {"ev_key": "a"}) == []  # text keys keep their case
    [count] = by_name(change_facts(columns, "chg", spec, key={"ev_key": "001"}), "number of change rows")
    assert count.value == 3


def test_date_range_with_no_readable_date_cannot_be_determined():
    columns = {"ev_key": ["A", "A"], "variable": ["kind", "age"], "change_date": ["05/06/2024", "abc"]}
    spec = ChangeColumns(("ev_key",), "variable", date="change_date")
    [fact] = change_facts(columns, "chg", spec, date_from=date(2031, 1, 1))
    assert fact.value is None and "cannot be determined" in fact.name and fact.refs == ()
    assert "no row of change_date can be read as a date (2 rows unreadable)" in fact.note
    # one readable row keeps the counts, with the number left out in the note
    columns["change_date"][1] = "2031-02-01"
    kept = change_facts(columns, "chg", spec, date_from=date(2031, 1, 1))
    assert by_name(kept, "number of change rows")[0].value == 1
    assert by_name(kept, "number of change rows")[0].note == "1 rows with an unreadable date left out"
    # rows with no date written at all are not "a date that cannot be read": the counts stay
    blank = {"ev_key": ["A"], "variable": ["kind"], "change_date": [""]}
    assert by_name(change_facts(blank, "chg", spec, date_from=date(2031, 1, 1)), "number of change rows")[0].value == 0


def test_change_facts_carry_answer_sentences():
    facts = change_facts(CHANGES, "chg", SPEC, key={"ev_key": "A"}, per_variable=True)
    assert [f.sentence for f in facts] == [
        "In table chg, for ev_key=A, sub_no=1: variable kind changed from 1 to 2 on 2031-01-10.",
        "In table chg, for ev_key=A, sub_no=1: variable age changed from 30 to 31 on 2031-02-10.",
        "In table chg, for ev_key=A, sub_no=2: variable kind changed from 3 to 4 on 2031-02-15.",
        "Table chg has 3 change rows for ev_key=A.",
        "The change rows of table chg for ev_key=A concern 2 distinct (ev_key, sub_no).",
        "The change rows of table chg for ev_key=A concern 2 distinct sub_no.",
        "Variable age has 1 change rows in table chg for ev_key=A.",
        "Variable kind has 2 change rows in table chg for ev_key=A."]


def test_change_sentence_without_old_and_new_columns_and_a_refused_date_range():
    bare = ChangeColumns(("ev_key",), "variable")
    first = change_facts(CHANGES, "chg", bare, key={"ev_key": "A"})[0]
    assert first.sentence == "In table chg, for ev_key=A: variable kind changed."
    [refused] = change_facts(CHANGES, "chg", bare, date_from=date(2031, 1, 1))
    assert refused.value is None
    assert refused.sentence.startswith("The number of change rows in table chg cannot be determined: a date range is "
                                       "asked for")


def test_change_sentence_says_the_meaning_of_the_codes_when_a_label_is_given():
    labels = {("kind", "1"): "Alpha", ("kind", "2"): "Beta"}
    facts = change_facts(CHANGES, "chg", SPEC, key={"ev_key": "A"}, label_of=lambda v, c: labels.get((v, c)))
    assert facts[0].sentence == ("In table chg, for ev_key=A, sub_no=1: variable kind changed from 1 (Alpha) to 2 (Beta) "
                                 "on 2031-01-10.")
    assert "from 30 to 31" in facts[1].sentence  # no label: the value alone
    assert "from 3 to 4" in facts[2].sentence


def test_a_long_form_table_with_one_value_column_is_a_table_of_changes_with_that_value_as_the_new_one():
    columns = {"key": [], "variable": [], "value": [], "date": []}
    assert guess_change_columns(columns) == ChangeColumns(("key",), "variable", "", "value", "date")


def test_the_value_column_is_the_new_value_beside_an_old_one_and_never_when_a_new_one_is_found():
    assert guess_change_columns({"key": [], "variable": [], "old_value": [], "value": []}) == ChangeColumns(
        ("key",), "variable", "old_value", "value", "")
    assert guess_change_columns({"key": [], "variable": [], "old_value": []}).new == ""
    assert guess_change_columns({"key": [], "variable": [], "new_value": [], "value": []}).new == "new_value"
    assert guess_change_columns({"key": [], "variable": [], "note": []}).new == ""


def test_the_value_words_are_a_setting():
    columns = {"key": [], "variable": [], "content": []}
    assert guess_change_columns(columns, ChangeSettings(value_words=("content",))).new == "content"


def test_a_table_with_one_value_column_counts_all_its_data_rows_as_changes():
    columns = {"key": ["1", "1", "2"], "variable": ["a", "b", "a"], "value": ["x", "y", "z"],
               "date": ["2031-01-01", "2031-01-02", "2031-01-03"]}
    spec = guess_change_columns(columns)
    facts = change_facts(columns, "chg", spec, per_variable=True, settings=ChangeSettings(max_rows=0))
    assert [f.value for f in by_name(facts, "number of change rows in table")] == [3]
    assert "variable a changed to x on 2031-01-01" in change_facts(columns, "chg", spec)[0].sentence


def test_previous_replacement_and_effective_name_the_roles_of_a_table_of_changes():
    columns = {"rec_index": ["1", "2"], "item": ["alpha", "beta"], "previous_val": ["a", "b"],
               "replacement_val": ["c", "d"], "effective_day": ["2024-01-01", "2024-02-01"]}
    assert guess_change_columns(columns) == ChangeColumns(("rec_index",), "item", "previous_val",
                                                          "replacement_val", "effective_day")


def test_every_count_of_the_changes_carries_a_ref_to_the_header_with_the_filter_text():
    facts = change_facts(CHANGES, "chg", SPEC, key={"ev_key": "A"}, variable="kind", per_variable=True)
    counts = [f for f in facts if f.unit == "count"]
    assert counts and all(f.refs == (RowRef("chg", None, "ev_key=A of variable kind"),) for f in counts)
    plain = change_facts(CHANGES, "chg", SPEC)
    assert all(f.refs == (RowRef("chg", None, "variable"),) for f in plain if f.unit == "count")


def test_distinct_key_counts_the_key_column_with_most_distinct_values_and_a_row_names_its_event_year():
    columns = {"rec": ["r1", "r2", "r3", "r4"], "part": ["1", "1", "2", "1"], "variable": ["x", "x", "y", "y"],
               "old_value": ["1", "2", "3", "4"], "new_value": ["5", "6", "7", "8"], "yr": ["2020", "2021", "2020", "2022"]}
    spec = ChangeColumns(("part", "rec"), "variable", "old_value", "new_value")
    facts = change_facts(columns, "chg", spec, per_variable=False, year="yr")
    [distinct] = by_name(facts, "number of distinct rec")
    assert distinct.value == 4 and distinct.sentence.endswith("concern 4 distinct rec.")
    assert by_name(facts, "change in table")[1].sentence.endswith("from 2 to 6 (event year 2021).")


# The event year of the changes of a key (K2, 1.12.2026): invented names.

def test_the_year_column_is_the_column_with_a_year_word_that_plays_no_other_role():
    from genai_skopje.linked.changes import year_column
    columns = {**CHANGES, "event_year": ["2020"] * 5, "yearly_note": ["x"] * 5}
    assert year_column(columns, SPEC) == "event_year"
    assert year_column(columns, SPEC, ("note",)) == "yearly_note"
    assert year_column(CHANGES, SPEC) == "" and year_column(columns, SPEC, ("zebra",)) == ""
    assert year_column({**CHANGES, "year": ["1"] * 5}, ChangeColumns(("year",), "variable")) == ""


def test_the_event_year_of_each_key_is_a_fact_of_its_own_with_the_years_in_the_order_they_occur():
    columns = {"rec": ["a", "a", "a", "b", "c"], "variable": ["x", "y", "x", "x", "x"], "old": ["1"] * 5,
               "new": ["2"] * 5, "event_year": ["2019", "2019", "2020", "", "2021"]}
    spec = ChangeColumns(("rec",), "variable", "old", "new", "")

    facts = change_facts(columns, "chg", spec, None, "", year="event_year")
    years = {fact.name: fact for fact in facts if fact.name.startswith("event year")}

    assert years["event year (event_year) of the changes in table chg (rec=a)"].value == "2019, 2020"
    assert years["event year (event_year) of the changes in table chg (rec=c)"].value == "2021"
    assert len(years) == 2  # key b has no year: no fact
    assert years["event year (event_year) of the changes in table chg (rec=c)"].refs == (RowRef("chg", None, "event_year"),)
    assert "is 2019, 2020." in years["event year (event_year) of the changes in table chg (rec=a)"].sentence
    assert not [f for f in change_facts(columns, "chg", spec, None, "") if f.name.startswith("event year")]
