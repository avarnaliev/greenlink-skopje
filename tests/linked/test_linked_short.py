"""Short fact sentences of the linked family (2.12.2026): `linked.shorten.short_fact` and the setting
`linked_short_sentences` of the provider."""
from __future__ import annotations

import re
from pathlib import Path

from genai_skopje.gtfs.facts import Fact
from genai_skopje.linked.shorten import short_fact
from test_linked_provider import _Ask, the_menu

CAP = 220
SHARE = ("Share by ev_key of the rows of table 'member' linked to Beta (all the conditions: a linked 'event' row "
         "(by ev_key) where kind = Beta (code 2)) among the rows of table 'member' linked without that condition: "
         "11 of 25 (0.44, i.e. 44.0%); among those with a known 'kind' (not a missing code): 11 of 21 "
         "(0.5238095238095238, i.e. 52.38095238095239%).")
WAYS = ("Number of rows of table 'member' with a linked 'event' row (by ev_key) where kind = Beta (code 2), by link "
        "way: 11 linked by ev_key; 11 linked by ev_key + sub_no; difference 0 (ev_key minus ev_key + sub_no). The "
        "same by both ways.")


def fact(sentence: str, value: object = 4, keys: tuple[str, ...] = ()) -> Fact:
    return Fact("count", "n", value, "count", (), "", sentence, keys)


def shortened(sentence: str, value: object = 4, keys: tuple[str, ...] = (), cap: int = CAP) -> str:
    return short_fact(fact(sentence, value, keys), cap).sentence


# The cut rule.

def test_a_long_computation_sentence_shrinks_to_the_statement_that_holds_the_value() -> None:
    said = shortened(SHARE, 0.44)

    # The conditions of the share stay, so the statement is a little over the cap and keeps the first way of the number.
    assert len(said) < len(SHARE) / 1.5 and said.startswith("Share by ev_key of the rows of table 'member'")
    assert "(all the conditions: a linked 'event' row (by ev_key) where kind = Beta (code 2))" in said
    assert said.endswith("11 of 25 (0.44).")
    assert "known 'kind'" not in said and "0.5238" not in said


def test_the_explanations_after_the_leading_sentence_are_dropped_even_below_the_cap() -> None:
    said = shortened("4 rows of table 'event' with kind = Beta (code 2). The rows are counted once. Each row has a "
                     "code.")

    assert said == "4 rows of table 'event' with kind = Beta (code 2)."


def test_a_value_that_is_a_text_of_several_numbers_keeps_its_whole_sentence_and_drops_the_one_after() -> None:
    value = "11 by ev_key; 11 by ev_key + sub_no; difference 0"
    said = shortened(WAYS, value)

    assert "11 linked by ev_key; 11 linked by ev_key + sub_no; difference 0" in said
    assert "The same by both ways" not in said and said.endswith(".")


def test_a_sentence_already_short_is_not_changed() -> None:
    assert shortened("4 rows of table 'event' with kind = Beta (code 2).") == (
        "4 rows of table 'event' with kind = Beta (code 2).")


def test_the_clause_with_the_value_is_kept_and_the_clause_before_it_is_not() -> None:
    said = shortened("In table 'event', the weight is not recorded; 4 rows have kind = Beta; the rest are Alpha.")

    assert said == "4 rows have kind = Beta."


def test_every_key_stays_literally_by_keeping_the_clause_that_holds_it() -> None:
    said = shortened("4 rows of table 'event' with kind = Beta. The first of them is event E-17. Nothing else.", 4,
                     ("E-17",))

    assert "E-17" in said and said.startswith("4 rows of table 'event'") and "Nothing else" not in said


def test_a_key_in_the_leading_statement_adds_nothing() -> None:
    assert shortened("Row 3 of table 'event' holds E-17. Something else.", None, ("E-17",)) == (
        "Row 3 of table 'event' holds E-17.")


def test_a_cut_never_falls_inside_a_number_or_a_quoted_label() -> None:
    said = shortened("Table 'a; b. c' has 3.5 rows; 7.25 other rows follow. And 1.5 more.", 3.5)

    assert said == "Table 'a; b. c' has 3.5 rows."
    said = shortened("The count of 'x; y. z' is 12; the explanation follows.", 12)
    assert said == "The count of 'x; y. z' is 12."


def test_the_value_is_found_as_a_whole_number_not_inside_another_one() -> None:
    said = shortened("There are 14 rows in 2024; 4 rows are Beta; the rest are Alpha.", 4)

    assert said == "4 rows are Beta."


def test_the_value_is_looked_for_outside_the_brackets_before_inside_them() -> None:
    said = shortened("Rows of table member (2 tables checked); 2 rows have it; the rest follow.", 2)

    assert said == "2 rows have it."


def test_parentheses_that_hold_no_value_and_no_key_go_first_when_the_cap_is_over() -> None:
    sentence = ("Share of the rows of table 'member' (the first explanation of the way the rows are linked) among "
                "the rows of table 'event' (the second explanation of the way the rows are linked): 4 of 10 "
                "(0.4, i.e. 40.0%).")
    said = shortened(sentence, 0.4, cap=140)

    assert len(said) <= 140 and said.endswith("4 of 10 (0.4, i.e. 40.0%).")
    assert "explanation" not in said and said.startswith("Share of the rows of table 'member' among")
    assert shortened(sentence, 0.4, cap=400) == sentence


def test_a_value_that_does_not_fit_the_cap_is_never_cut() -> None:
    said = shortened("The codes that mean no data are: 1, 2, 3, 4, 5, 6, 7, 8, 9.", "1, 2, 3, 4, 5, 6, 7, 8, 9", cap=20)

    assert said == "The codes that mean no data are: 1, 2, 3, 4, 5, 6, 7, 8, 9."


def test_a_fact_without_a_sentence_or_a_number_and_the_value_and_keys_are_not_changed() -> None:
    bare = fact("", 4)
    assert short_fact(bare, CAP) == bare
    none = fact("The data do not say. More text follows.", None, ("data",))
    said = short_fact(none, CAP)
    assert said.sentence == "The data do not say." and said.value is None and said.keys == ("data",)
    long = fact(SHARE, 0.44, ("11 of 25",))
    assert short_fact(long, CAP).value == 0.44 and short_fact(long, CAP).keys == ("11 of 25",)


def test_the_result_is_always_a_whole_statement_ending_in_a_full_stop() -> None:
    for sentence in (SHARE, WAYS, "4 rows have kind = Beta; and more rows follow", "Table 'event' has 10 rows"):
        said = shortened(sentence, 4)
        assert said.endswith(".") and not said.endswith(("..", ";.", ",."))


# The provider and its setting.

PARTS = ["How many events of type Beta are there?", "What share of Left members?", "The sum of what?",
         "Show event 3", "Describe the data.", "What happened to record 101?", "How many members of each way?",
         "How many Left members have Beta events?"]
KINDS = ["count_share", "two_ways", "sum", "lookup", "date_time", "weekday_check", "changes", "threshold", "absent",
         "overview"]


def collect(tmp_path: Path, **changes: object) -> list[Fact]:
    found = the_menu(tmp_path, linked_ask=False, **changes)
    return [item for part in PARTS for kind in KINDS for item in found.facts_for(kind, part, _Ask(), 50)]


def test_with_the_setting_off_every_sentence_is_as_before(tmp_path: Path) -> None:
    # A guard test: the default is off, and off changes nothing.
    assert collect(tmp_path) == collect(tmp_path, linked_short_sentences=False, linked_sentence_max_chars=40)


def test_with_the_setting_on_the_sentences_are_short_and_keep_their_values_and_keys(tmp_path: Path) -> None:
    before = collect(tmp_path)
    after = collect(tmp_path, linked_short_sentences=True)

    assert len(after) == len(before) and any(item.sentence != old.sentence for item, old in zip(after, before))
    for item, old in zip(after, before):
        assert (item.value, item.keys, item.name, item.refs) == (old.value, old.keys, old.name, old.refs)
        # A value of several items, or the conditions of a share, are never cut to fit.
        assert (len(item.sentence) <= CAP or ("; " in str(item.value) and len(item.sentence) <= CAP + 20)
                or " in (" in item.sentence or "(all the conditions" in item.sentence) and item.sentence.endswith(".")
        assert all(key in item.sentence for key in item.keys)
        whole = rf"(?<![\w.]){re.escape(str(item.value))}(?!\w)"
        if item.value is not None and re.search(whole, old.sentence):
            assert re.search(whole, item.sentence)


def test_with_the_setting_on_the_long_computation_sentences_shrink(tmp_path: Path) -> None:
    before = collect(tmp_path)
    after = collect(tmp_path, linked_short_sentences=True)
    long = [(item, old) for item, old in zip(after, before) if len(old.sentence) > 300]

    # The conditions of a sentence stay (their brackets are no explanation): it shrinks less than the others.
    assert long and all(len(item.sentence) < len(old.sentence) / (1.15 if " in (" in item.sentence else 1.3)
                        for item, old in long)
    assert sum(len(item.sentence) for item, _ in long) < 0.75 * sum(len(old.sentence) for _, old in long)


def test_the_cap_is_a_setting(tmp_path: Path) -> None:
    after = collect(tmp_path, linked_short_sentences=True, linked_sentence_max_chars=130)
    wide = collect(tmp_path, linked_short_sentences=True, linked_sentence_max_chars=400)

    assert max(len(item.sentence) for item in after) < max(len(item.sentence) for item in wide)


def test_the_second_way_a_number_is_written_goes_last_and_only_when_the_cap_is_over() -> None:
    sentence = "Share of the rows of table 'member' among the rows of table 'event': 4 of 11 (0.36363636363636365, i.e. 36.36363636363637%)."

    assert shortened(sentence, 0.36363636363636365, cap=len(sentence)) == sentence
    assert shortened(sentence, 0.36363636363636365, cap=len(sentence) - 1) == sentence.replace(
        ", i.e. 36.36363636363637%", "")


# The review of 2.12.2026: what is never dropped or cut.

def test_a_group_that_is_the_operand_of_a_condition_is_never_dropped() -> None:
    sentence = ("Rows of table 'member' (the rows are counted once) with grp in (Left (code 1)) and whose linked rows "
                "of table 'event' have kind in (Beta (code 2)): 4 rows.")
    said = shortened(sentence, 4, cap=60)

    assert "grp in (Left (code 1))" in said and "kind in (Beta (code 2))" in said
    assert "counted once" not in said


def test_a_group_that_carries_the_conditions_is_never_dropped() -> None:
    sentence = ("Share of the rows of table 'member' linked to Beta (all the conditions: grp = Left (code 1) and "
                "kind = Beta (code 2)) among all rows of table 'member' (the second explanation of it): 4 of 10 "
                "(0.4, i.e. 40.0%).")
    said = shortened(sentence, 0.4, cap=100)

    assert "(all the conditions: grp = Left (code 1) and kind = Beta (code 2))" in said
    assert "second explanation" not in said


def test_the_value_is_not_looked_for_in_a_code_of_a_group() -> None:
    said = shortened("Rows of table event where kind = Beta (code 2); 2 rows have it; the rest follow.", 2)

    assert said == "2 rows have it."


def test_a_value_with_a_full_stop_inside_is_kept_whole() -> None:
    said = shortened("The name is Alpha. Beta. Nothing else follows.", "Alpha. Beta")

    assert "Alpha. Beta" in said


# The edges of the reader.

def test_an_apostrophe_that_is_no_quote_and_an_unclosed_quote_do_not_hide_the_cuts() -> None:
    assert shortened("The member's 4 rows are Beta. Nothing else.") == "The member's 4 rows are Beta."
    assert shortened("Table 'x has 4 rows. Nothing else.") == "Table 'x has 4 rows."


def test_an_empty_clause_and_a_sentence_of_no_clause_are_read_without_failing() -> None:
    assert shortened("; 4 rows have it.") == "4 rows have it."
    assert shortened(";  ", None) == ";  "


def test_a_key_that_is_in_no_clause_gives_the_sentence_as_it_is() -> None:
    sentence = "4 rows have kind = Beta. Nothing else."

    assert shortened(sentence, 4, ("Gamma",)) == sentence
