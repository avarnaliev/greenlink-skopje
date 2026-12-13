"""Skeleton v2, the guard of values (1.12.2026): when the answer of a part lacks a key value of the first fact of a sure
kind, the answer is the sentence of that fact. Off by default; no new call."""

import pytest

from answering.answerfixtures import chat
from genai_skopje.families.by_part import value_in_answer
from genai_skopje.gtfs.facts import Fact, RowRef
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import MenuProvider, MenuRecognized, kinds_reply, part_reply, setup  # noqa: F401
from test_family_sure import SureProvider

PART1 = "How many trips run on the date?"
POND = "How much water does the pond hold? What are the departure times of the trip?"
POND_SENTENCE = "The pond holds 3,400 cubic metres of water."
SENTENCE = "There are 12 trips on 2026-04-05."


def keyed(name, value, sentence, *keys, row=1):
    return Fact("trip", name, value, "", (RowRef("notes", row),), sentence=sentence, keys=keys)


def facts(**over):
    base = {"count": [keyed("trips", 12, SENTENCE, "12", "2026-04-05"), keyed("second", 7, "Seven second.", "7")],
            "times": [keyed("first", "06:10:00", "The first departure is at 06:10:00.", "06:10:00", row=3)],
            "route": [keyed("route", "R7", "The route is R7.", "R7")]}
    return base | over


def provider(sure=None, **over):
    return SureProvider({PART1: ["count"]} if sure is None else sure, facts(**over))


def run(setup, prov, first, second="At 06:10.", text=None, **answering):
    kwargs = {"text": text} if text else {}
    return setup(prov, chat(kinds_reply((1, ["count"]), (2, ["times"]))), chat(part_reply(first, "F1")),
                 chat(part_reply(second, "F3")), **kwargs, **answering)


def test_the_guard_is_off_by_default_and_the_answer_of_the_model_stays(setup) -> None:
    answer, line, _ = run(setup, provider(), "There are 12 trips.")
    assert answer.text.startswith("There are 12 trips.") and "family_guarded" not in line["counters"]


def test_a_missing_key_value_replaces_the_answer_of_the_part_by_the_sentence_of_the_fact(setup) -> None:
    answer, line, trace = run(setup, provider(), "There are 12 trips.", family_value_guard=True,
                              family_value_guard_top=False)
    assert answer.text == f"{SENTENCE} At 06:10."
    assert line["counters"]["family_guarded"] == 1 and line["counters"]["family_calls"] == 3
    assert trace[0]["cited"][0] == "F1"
    assert [item.split(" | ")[2] for item in answer.evidence][:1] == ["trips: 12"]


def test_with_every_value_written_in_some_form_the_answer_of_the_model_stays(setup) -> None:
    answer, line, _ = run(setup, provider(), "There are 12 trips on April 5.", family_value_guard=True)
    assert answer.text == "There are 12 trips on April 5. At 06:10." and line["counters"]["family_guarded"] == 0


def test_a_fact_without_key_values_is_not_guarded(setup) -> None:
    plain = {"count": [Fact("trip", "trips", 12, "", (RowRef("notes", 1),), sentence="There are 12 trips.")]}
    answer, line, _ = run(setup, provider(**plain), "Many trips.", family_value_guard=True)
    assert answer.text == "Many trips. At 06:10." and line["counters"]["family_guarded"] == 0


def test_only_the_first_fact_of_each_sure_kind_is_guarded_and_the_kinds_the_program_is_not_sure_of_are_not(setup) -> None:
    # The second fact of "count" has the key 7, the "route" kind is the model's choice: neither is checked.
    answer, line, _ = setup(provider(), chat(kinds_reply((1, ["count", "route"]), (2, ["times"]))),
                            chat(part_reply("There are 12 trips on 5 April.", "F1")),
                            chat(part_reply("At 06:10.", "F4")), family_value_guard=True)
    assert answer.text.startswith("There are 12 trips on 5 April.") and line["counters"]["family_guarded"] == 0


def test_the_named_sentence_of_a_document_is_added_at_the_end(setup) -> None:
    prov = SureProvider({"How much water does the pond hold?": ["count"]}, facts())
    answer, line, _ = setup(prov, chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                            chat(part_reply("About many.", "E1")), chat(part_reply("At 06:10.", "F2")), text=POND,
                            family_value_guard=True)
    assert answer.text == f"{SENTENCE} {POND_SENTENCE} At 06:10." and line["counters"]["family_guarded"] == 1
    assert any("notes.txt" in item and POND_SENTENCE in item for item in answer.evidence)


@pytest.mark.parametrize("answer, key, found", [
    ("It is 1200 here.", "1,200", True), ("It is 1,200 here.", "1200", True), ("It is 12000.", "12", False),
    ("It is 12.5.", "12", False), ("Twelve", "12", False), ("On 2026-04-05.", "2026-04-05", True),
    ("On 20260405.", "2026-04-05", True), ("On 5 April.", "2026-04-05", True), ("On April 5.", "2026-04-05", True),
    ("On 5 Apr.", "2026-04-05", True), ("On 6 April.", "2026-04-05", False), ("At 08:30.", "08:30:00", True),
    ("At 08:30:00.", "08:30:00", True), ("At 08:31.", "08:30:00", False), ("There is NO ROUTE.", "no path", True),
    ("It is not possible.", "no path", True), ("One cannot go.", "no path", True), ("A path.", "no path", False),
    ("Stop S1.", "s1", True), ("Stop S10.", "S1", False)])
def test_a_value_is_looked_for_in_its_forms(answer, key, found) -> None:
    assert value_in_answer(answer, key) is found


def two_sure():
    return SureProvider({PART1: ["count", "times"]}, facts())


@pytest.mark.parametrize("reply, replaced", [
    ("There are 12 trips.", False),                      # one of the two values of F1
    ("There are 12 trips on April 5.", False),          # all the values
    ("There are 7 trips.", True),                       # another number, none of the values of F1
    ("There are many trips.", True),                    # no digit at all
])
def test_with_top_the_answer_is_replaced_only_when_it_has_no_value_of_the_first_fact_or_no_digit(
        setup, reply, replaced) -> None:
    answer, line, trace = run(setup, provider(), reply, family_value_guard=True, family_value_guard_top=True)
    assert line["counters"]["family_guarded"] == int(replaced)
    assert answer.text == (f"{SENTENCE} At 06:10." if replaced else f"{reply} At 06:10.")
    assert (trace[0]["cited"][0] == "F1") is replaced or not replaced


def test_with_top_a_value_missing_of_another_sure_kind_does_not_replace_the_answer(setup) -> None:
    # F1 is the fact of "count" and its values are written; the first fact of "times" lacks 06:10:00.
    answer, line, _ = run(setup, two_sure(), "There are 12 trips on April 5.", family_value_guard=True,
                          family_value_guard_top=True)
    assert answer.text == "There are 12 trips on April 5. At 06:10." and line["counters"]["family_guarded"] == 0


def test_without_top_the_first_fact_of_every_sure_kind_is_guarded_as_before(setup) -> None:
    answer, line, _ = run(setup, two_sure(), "There are 12 trips on April 5.", family_value_guard=True,
                          family_value_guard_top=False)
    assert answer.text == "The first departure is at 06:10:00. At 06:10." and line["counters"]["family_guarded"] == 1


def test_the_first_fact_without_key_values_is_not_guarded_with_top(setup) -> None:
    plain = {"count": [Fact("trip", "trips", 12, "", (RowRef("notes", 1),), sentence="There are 12 trips."),
                       keyed("second", 7, "Seven second.", "7")]}
    answer, line, _ = run(setup, provider(**plain), "Many trips.", family_value_guard=True,
                          family_value_guard_top=True)
    assert answer.text == "Many trips. At 06:10." and line["counters"]["family_guarded"] == 0


@pytest.mark.parametrize("reply, replaced", [("There is no route.", False), ("It is far away.", True)])
def test_with_top_an_answer_without_a_digit_is_kept_when_the_keys_of_the_first_fact_have_none(setup, reply,
                                                                                            replaced) -> None:
    nopath = {"count": [keyed("path", "no path", "There is no path.", "no path")]}
    answer, line, _ = run(setup, provider(**nopath), reply, family_value_guard=True, family_value_guard_top=True)
    assert line["counters"]["family_guarded"] == int(replaced)
    assert answer.text == ("There is no path. At 06:10." if replaced else f"{reply} At 06:10.")


def test_in_append_mode_the_answer_of_the_model_stays_and_the_sentence_of_the_first_fact_follows(setup) -> None:
    answer, line, trace = run(setup, provider(), "There are 7 trips.", family_value_guard=True,
                              family_value_guard_mode="append")
    assert answer.text == f"There are 7 trips. {SENTENCE} At 06:10." and line["counters"]["family_guarded"] == 1
    assert trace[0]["cited"][0] == "F1"
    assert [item.split(" | ")[2] for item in answer.evidence][:1] == ["trips: 12"]


def test_in_append_mode_the_evidence_holds_the_facts_the_model_named_and_the_first_without_repeats(setup) -> None:
    answer, _, trace = setup(provider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                             chat(part_reply("There are 7 trips.", "F2", "F1", "F2")), chat(part_reply("At 06:10.", "F3")),
                             family_value_guard=True, family_value_guard_mode="append")
    assert trace[0]["cited"][:2] == ["F2", "F1"]
    assert answer.text.count(SENTENCE) == 1


def test_in_append_mode_a_named_sentence_of_a_document_stays_in_the_answer_and_is_not_added_again(setup) -> None:
    prov = SureProvider({"How much water does the pond hold?": ["count"]}, facts())
    answer, _, _ = setup(prov, chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                         chat(part_reply("It holds many cubic metres.", "E1")), chat(part_reply("At 06:10.", "F2")),
                         text=POND, family_value_guard=True, family_value_guard_mode="append")
    assert answer.text == f"It holds many cubic metres. {SENTENCE} At 06:10."
    assert any("notes.txt" in item and POND_SENTENCE in item for item in answer.evidence)


def test_in_append_mode_a_good_answer_is_not_touched_and_the_mode_does_nothing_with_the_guard_off(setup) -> None:
    answer, line, _ = run(setup, provider(), "There are 12 trips.", family_value_guard=True,
                          family_value_guard_mode="append")
    assert answer.text == "There are 12 trips. At 06:10." and line["counters"]["family_guarded"] == 0


@pytest.mark.parametrize("reply, need, appended", [
    ("There are 12 trips on April 5.", "all", False),    # every key present
    ("There are 12 trips.", "all", True),                # one key missing
    ("There are 7 trips.", "all", True),                 # all keys missing
    ("There are 12 trips.", "any", False),               # "any" is as before: one key is enough
])
def test_with_top_and_the_need_the_sentence_follows_when_a_key_is_missing(setup, reply, need, appended) -> None:
    answer, line, _ = run(setup, provider(), reply, family_value_guard=True, family_value_guard_top=True,
                          family_value_guard_mode="append", family_value_guard_need=need)
    assert line["counters"]["family_guarded"] == int(appended)
    assert answer.text == (f"{reply} {SENTENCE} At 06:10." if appended else f"{reply} At 06:10.")


def test_with_top_and_the_need_all_a_first_fact_without_keys_never_appends(setup) -> None:
    plain = {"count": [Fact("trip", "trips", 12, "", (RowRef("notes", 1),), sentence="There are 12 trips.")]}
    answer, line, _ = run(setup, provider(**plain), "Many trips.", family_value_guard=True, family_value_guard_top=True,
                          family_value_guard_mode="append", family_value_guard_need="all")
    assert answer.text == "Many trips. At 06:10." and line["counters"]["family_guarded"] == 0
