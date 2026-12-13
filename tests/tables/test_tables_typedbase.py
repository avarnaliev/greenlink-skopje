from datetime import date

from tables.fixtures import build_fixture

from genai_skopje.tables.base import Tables
from genai_skopje.tables.typedbase import PartQuery, TypedContext, answer_fact, shown


def test_part_query_defaults():
    q = PartQuery("some part")
    assert q.text == "some part" and q.context == "" and q.decimals == 2
    assert q.dates == () and q.columns == () and q.extreme is None and q.row_position is None
    assert q.flat_per_date is None and q.words == frozenset()


def test_context_tables_and_key():
    ctx = TypedContext(build_fixture())
    assert ctx.coarse() == "daily"
    assert ctx.fine() == "hourly"
    assert ctx.key("daily").date_column == "stamp_day"
    assert ctx.key("hourly").subkey_column == "slot"
    assert ctx.key("daily") is ctx.key("daily")


def test_context_without_date_tables():
    ctx = TypedContext(Tables.from_csv_texts({"plain": "a,b\n1,2\n"}))
    assert ctx.coarse() is None and ctx.fine() is None and ctx.key("plain") is None
    assert ctx.rows_on("plain", date(2025, 3, 1)) == ()
    assert ctx.rows_on("missing", date(2025, 3, 1)) == ()


def test_rows_on():
    ctx = TypedContext(build_fixture())
    assert len(ctx.rows_on("hourly", date(2025, 3, 1))) == 24
    assert len(ctx.rows_on("hourly", date(2025, 3, 4))) == 22
    assert len(ctx.rows_on("daily", date(2025, 3, 7))) == 1
    assert ctx.rows_on("daily", date(2030, 1, 1)) == ()


def test_numeric_skips_empty_and_text():
    tables = Tables.from_csv_texts({"t": "stamp_day,alpha\n2025-03-01,5\n2025-03-02,\n2025-03-03,2.5\n2025-03-04,x\n"})
    ctx = TypedContext(tables)
    values = ctx.numeric("t", "alpha")
    assert [v for _, v in values] == [5, 2.5]
    assert ctx.numeric("t", "nope") == []


def test_shown():
    assert shown(3, 2) == "3"
    assert shown(2.5, 2) == "2.50"
    assert shown(2.345, 2) == "2.35"
    assert shown(4.0, 2) == "4"
    assert shown(12345.678, 1) == "12345.7"
    assert shown(0.125, 2) == "0.13"


def test_answer_fact_sets_sentence():
    fact = answer_fact("grid", "n", 4, "count", (), "", "There are 4.")
    assert fact.sentence == "There are 4." and fact.value == 4


def test_shown_writes_every_asked_decimal_and_keeps_whole_numbers_whole():
    from genai_skopje.tables.typedbase import shown
    assert shown(12.5, 2) == "12.50" and shown(0.123456789, 6) == "0.123457" and shown(0.5, 3) == "0.500"
    assert shown(2.675, 2) == "2.68" and shown(-1.5, 2) == "-1.50" and shown(1234567.1, 3) == "1234567.100"
    assert shown(7, 2) == "7" and shown(5.0, 2) == "5" and shown(2.999, 2) == "3" and shown(-0.001, 2) == "0"
    assert shown(12.34, 0) == "12" and shown(0.05, 1) == "0.1" and shown(1e-7, 9) == "0.000000100"
    assert shown(float("inf"), 2) == "inf" and shown(float("nan"), 2) == "nan"
    assert shown(0.5, 6, pad=False) == "0.5" and shown(0.123456789, 6, pad=False) == "0.123457"


def test_a_sentence_of_a_type_writes_the_asked_decimals():
    from genai_skopje.tables.base import Tables
    from genai_skopje.tables.typed_stats import STATS_TYPES
    from genai_skopje.tables.typedbase import PartQuery, TypedContext
    tables = Tables.from_csv_texts({"d": "day,total\n2024-05-01,12.5\n2024-05-02,10\n"})
    facts = STATS_TYPES["extreme_date"](TypedContext(tables), PartQuery("x", measures=("total",), decimals=2))
    assert facts[1].sentence == "The largest total is 12.50."


# ---------------------------------------------------------------- round 2: balanced, ordered, the rest of the question


def test_balanced_drops_a_stray_closer_and_closes_an_open_parenthesis():
    from genai_skopje.tables.typedbase import balanced
    assert balanced("The code is 7 (a year of 2031).") == "The code is 7 (a year of 2031)."
    assert balanced("The note says: x = 2031).") == "The note says: x = 2031."
    assert balanced("A (b (c).") == "A (b (c))."
    assert balanced("A (b (c)") == "A (b (c))"
    assert balanced(")(") == "()"
    assert balanced("") == ""


def test_an_answer_fact_never_has_unbalanced_parentheses():
    from genai_skopje.tables.typedbase import answer_fact
    fact = answer_fact("t", "n", 1, "", (), "", "The legend says: 4 = spring 2031) and 5 = (summer.")
    assert fact.sentence == "The legend says: 4 = spring 2031 and 5 = (summer)."


def test_ordered_puts_the_subject_named_first_in_the_part_first():
    from genai_skopje.tables.base import Fact
    from genai_skopje.tables.typedbase import ordered

    def fact(name):
        return Fact("t", name, 1, "", (), "", name)

    groups = {"a": [fact("a1"), fact("a2")], "b": [fact("b1")], "c": [fact("c1")]}
    words = {"a": ["apple"], "b": ["banana", "berry"]}

    def names(text):
        return [f.name for f in ordered(groups, text, words)]

    assert names("Does the Berry come before the apple?") == ["b1", "a1", "a2", "c1"]
    assert names("The apple, then the banana.") == ["a1", "a2", "b1", "c1"]
    assert names("Only a banana here") == ["b1", "a1", "a2", "c1"]
    assert names("Nothing at all") == ["a1", "a2", "b1", "c1"]
    assert names("applesauce") == ["a1", "a2", "b1", "c1"]


def test_part_query_carries_what_the_rest_of_the_question_names():
    query = PartQuery("x", question_columns=("mode",), question_codes=(("mode", "1"),))
    assert query.question_columns == ("mode",) and query.question_codes == (("mode", "1"),)
    assert PartQuery("x").previous_dates == ()


# The number of items a part asks for (3.12.2026): one, plus one for each separator that divides request words.

def test_asked_items_counts_the_requests_a_part_divides_into():
    from genai_skopje.tables.typedbase import asked_items
    assert asked_items("What is the mean of volume on the busy days?") == 1
    assert asked_items("What is the mean of volume and which pump has the highest one?") == 2
    assert asked_items("Give the first year; state how many rows match, and tell whether they agree.") == 3
    assert asked_items("What is the mean volume and the largest volume?") == 2
    assert asked_items("On the busy days, which pump has the highest volume?") == 1
    assert asked_items("Which pump and which tank, and what flow, and how many valves?") == 4
    assert asked_items("Compare both tables.") == 2
    assert asked_items("For each mode, which slot has the highest mean?") == 2
    assert asked_items("") == 1


def test_asked_items_counts_the_coordinated_pieces_even_without_a_request_word():
    from genai_skopje.tables.typedbase import asked_items
    assert asked_items("Show the mean per group and the count of rows that overlap") == 2
    assert asked_items("Give its value and its row count") == 2
    assert asked_items("Name the absent label, and the earliest and the latest label") == 3
    assert asked_items("Report the level plus the spread") == 2
    assert asked_items("Report the level as well as the spread") == 2
    assert asked_items("Compare the north versus the south") == 2
    assert asked_items("Compare the north vs. the south") == 2
    assert asked_items("Name the earliest and the latest label.") == 2
    assert asked_items("Compare both A and B") == 2
    assert asked_items("What is the total for each flag value?") == 2


def test_asked_items_does_not_split_dates_ranges_and_thousands():
    from genai_skopje.tables.typedbase import asked_items
    assert asked_items("What is the total between 3 and 9 June?") == 1
    assert asked_items("What is the total between 3 June and 9 June?") == 1
    assert asked_items("What is the total on 1 and 2 May?") == 1
    assert asked_items("How many rows exceed 12,500?") == 1
    assert asked_items("How many rows exceed 12,500 and what is their mean?") == 2
    assert asked_items("What is the mean volume?") == 1
