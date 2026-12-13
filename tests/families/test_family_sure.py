"""Skeleton v2, second round (30.11.2026): kinds the program is sure of, a part with an empty sheet, the evidence of a
part, end to end with the fake provider of test_family_parts and a fake server."""

import json

import pytest

from answering.answerfixtures import chat, question as make_question, run_settings
from genai_skopje.families.by_part import rebuild_part_sheets
from genai_skopje.families.provider import GUIDE_ONLY
from genai_skopje.gtfs.facts import Fact
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import (CONTEXT, FACTS, MENU, TWO_PARTS, MenuProvider, MenuRecognized, fact, good,  # noqa: F401
                               kinds_reply, part_reply, prompts_sent, setup)


class SureRecognized(MenuRecognized):
    sure: dict[str, list[str]] = {}

    def sure_kinds(self, part):
        return list(self.sure.get(part, []))


class SureProvider(MenuProvider):
    def __init__(self, sure, facts=None, asked=None) -> None:
        super().__init__(facts, asked)
        self.sure = sure

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        found = SureRecognized(sources, self.facts, self.asked)
        found.sure = self.sure
        self.recognized.append(found)
        return found


PART1, PART2 = "How many trips run on the date?", "What are the departure times of the trip?"


def test_the_sure_kinds_come_before_the_choice_of_the_model_without_repeats(setup) -> None:
    provider = SureProvider({PART1: ["route"]})
    _, line, trace = setup(provider, chat(kinds_reply((1, ["count", "route"]), (2, ["times"]))),
                           chat(part_reply("R7 12.", "F1")), chat(part_reply("At 06:10.", "F3")))
    assert line["counters"]["family_kinds"] == ["p1_route", "p1_count", "p2_times"]
    assert trace[0]["parts"][0]["sheet"].splitlines() == ["F1 trips on the date is 12.", "F2 route of the trip is R7."]


def test_an_unknown_sure_kind_is_dropped_and_the_total_is_cut_at_per_part_plus_extra(setup) -> None:
    provider = SureProvider({PART1: ["bogus", "times", "count", "route"]})
    _, line, _ = setup(provider, chat(kinds_reply((1, ["route"]), (2, ["times"]))),
                       chat(part_reply("ok", "F1")), chat(part_reply("ok", "F5")),
                       family_kinds_per_part=1, family_sure_extra=1)
    assert line["counters"]["family_kinds"] == ["p1_times", "p1_count", "p2_times"]


def test_a_guide_choice_of_the_model_gives_way_to_the_sure_kinds(setup) -> None:
    provider = SureProvider({PART1: ["count"]})
    _, line, _ = setup(provider, chat(kinds_reply((1, [GUIDE_ONLY]), (2, ["times"]))),
                       chat(part_reply("12.", "F1")), chat(part_reply("At 06:10.", "F2")))
    assert line["counters"]["family_kinds"] == ["p1_count", "p2_times"]


def test_the_choice_call_is_made_when_the_sure_kinds_cover_every_part(setup) -> None:
    provider = SureProvider({PART1: ["count"], PART2: ["times"]})
    _, line, _ = setup(provider, chat(kinds_reply((1, ["route"]), (2, ["route"]))),
                       chat(part_reply("12.", "F1")), chat(part_reply("At 06:10.", "F3")))
    assert line["counters"]["family_calls"] == 3
    assert line["counters"]["family_kinds"] == ["p1_count", "p1_route", "p2_times", "p2_route"]


def test_the_choice_call_is_skipped_when_asked_and_the_sure_kinds_cover_every_part(setup) -> None:
    provider = SureProvider({PART1: ["count"], PART2: ["times"]})
    _, line, _ = setup(provider, chat(part_reply("12.", "F1")), chat(part_reply("At 06:10.", "F2")),
                       family_kinds_call_when_sure=False)
    assert line["counters"]["family_calls"] == 2 and line["counters"]["family_kinds_fallback"] == 0
    assert line["counters"]["family_kinds"] == ["p1_count", "p2_times"]


def test_the_choice_call_is_still_made_when_the_sure_kinds_cover_only_some_parts(setup) -> None:
    provider = SureProvider({PART1: ["count"]})
    _, line, _ = setup(provider, chat(kinds_reply((2, ["times"]))), chat(part_reply("12.", "F1")),
                       chat(part_reply("At 06:10.", "F2")), family_kinds_call_when_sure=False)
    assert line["counters"]["family_calls"] == 3 and line["counters"]["family_kinds"] == ["p1_count", "p2_times"]


def test_a_failed_choice_keeps_the_sure_kinds_and_ranks_only_the_parts_without_them(setup) -> None:
    provider = SureProvider({PART1: ["route"]})
    _, line, _ = setup(provider, chat("nope"), chat("nope"), chat(part_reply("R7.", "F1")),
                       chat(part_reply("At 06:10.", "F2")), family_kinds_per_part=1, family_sure_extra=0)
    assert line["counters"]["family_kinds"] == ["p1_route", "p2_times"]
    assert line["counters"]["family_kinds_fallback"] == 1


def test_the_sheets_are_rebuilt_the_same_with_sure_kinds(setup) -> None:
    provider = SureProvider({PART1: ["route"]})
    _, line, trace = setup(provider, chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                           chat(part_reply("R7.", "F1")), chat(part_reply("At 06:10.", "F3")))
    from genai_skopje.families.by_part import kinds_by_part
    rebuilt = rebuild_part_sheets(provider.recognized[0], make_question(text=TWO_PARTS, context=CONTEXT),
                                  kinds_by_part(line["counters"]["family_kinds"]), setup.settings(),
                                  lambda *args: None)
    assert rebuilt == [part["sheet"] for part in trace[0]["parts"]]


def test_the_calls_never_pass_family_max_calls_with_sure_kinds(setup) -> None:
    provider = SureProvider({PART1: ["count"], PART2: ["times"]})
    _, line, _ = setup(provider, *[chat("nope")] * 3, chat(part_reply("x")), family_max_calls=3)
    assert line["counters"]["family_calls"] <= 3


def test_the_facts_of_the_sure_kinds_come_first_and_by_turns_only_among_themselves_and_the_rest_fill_the_room() -> None:
    def many(prefix):
        return [fact(f"{prefix}{number}", number) for number in range(1, 6)]

    facts = {"count": many("c"), "times": many("t"), "route": many("r"), "extra": many("e")}
    recognized = SureRecognized({}, facts, None)
    recognized.sure = {"A?": ["count", "times"]}
    kinds = [["count", "times", "route", "extra"]]
    sheets = rebuild_part_sheets(recognized, make_question(text="A?"), kinds, run_settings(family_part_facts=8),
                                 lambda *args: None)
    assert [line.split(" ")[1] for line in sheets[0].splitlines()] == ["c1", "t1", "c2", "t2", "c3", "t3", "c4", "t4"]
    # With room left the others follow, by turns.
    facts = {"count": many("c")[:1], "times": many("t")[:1], "route": many("r"), "extra": many("e")}
    recognized = SureRecognized({}, facts, None)
    recognized.sure = {"A?": ["count", "times"]}
    sheets = rebuild_part_sheets(recognized, make_question(text="A?"), kinds, run_settings(family_part_facts=6),
                                 lambda *args: None)
    assert [line.split(" ")[1] for line in sheets[0].splitlines()] == ["c1", "t1", "r1", "e1", "r2", "e2"]
    # Without sure kinds it is as before: all by turns.
    recognized.sure = {}
    sheets = rebuild_part_sheets(recognized, make_question(text="A?"), kinds, run_settings(family_part_facts=4),
                                 lambda *args: None)
    assert [line.split(" ")[1] for line in sheets[0].splitlines()] == ["c1", "t1", "r1", "e1"]


# The order by the words a fact shares with its part.

def _pond_facts():
    def make(prefix, last):
        return [fact(f"{prefix}{number}", number) for number in range(1, 5)] + [
            fact(f"{prefix}5", 5, sentence=last)]

    return {"count": make("c", "The pond depth is three."), "times": make("t", "A pond is near.")}


def test_the_facts_are_put_in_the_order_of_the_words_they_share_with_the_part_before_the_cut() -> None:
    recognized = MenuRecognized({}, _pond_facts(), None)
    sheets = rebuild_part_sheets(recognized, make_question(text="How deep are the ponds?"), [["count", "times"]],
                                 run_settings(family_part_facts=5), lambda *args: None)
    # Both last facts (found at the fifth turn) share "pond": they come first, in the order they came in.
    assert [line.split(" ", 1)[1] for line in sheets[0].splitlines()] == [
        "The pond depth is three.", "A pond is near.", "c1 is 1.", "t1 is 1.", "c2 is 2."]


def test_the_pool_of_facts_is_cut_before_the_order_and_the_limit_after_it() -> None:
    recognized = MenuRecognized({}, _pond_facts(), None)
    question = make_question(text="The pond?")
    sheets = rebuild_part_sheets(recognized, question, [["count", "times"]],
                                 run_settings(family_part_facts=2, family_part_pool=8), lambda *args: None)
    # The facts that share "pond" are the ninth and the tenth: out of a pool of eight.
    assert [line.split(" ", 1)[1] for line in sheets[0].splitlines()] == ["c1 is 1.", "t1 is 1."]
    assert [call[2] for call in recognized.calls] == [8, 8]
    sheets = rebuild_part_sheets(recognized, question, [["count", "times"]],
                                 run_settings(family_part_facts=2, family_part_pool=10), lambda *args: None)
    assert [line.split(" ", 1)[1] for line in sheets[0].splitlines()] == [
        "The pond depth is three.", "A pond is near."]


def test_a_tie_keeps_the_order_it_came_in_and_a_fact_without_a_sentence_is_read_by_its_name_and_value() -> None:
    recognized = MenuRecognized({}, {"count": [fact("other", 1), Fact("trip", "depth of pond", 3)]}, None)
    sheets = rebuild_part_sheets(recognized, make_question(text="Pond depth?"), [["count"]], run_settings(),
                                 lambda *args: None)
    assert sheets[0].splitlines()[0].startswith("F1 [trip] depth of pond")


def test_without_rerank_by_words_the_order_of_the_provider_stays_and_only_the_cut_applies() -> None:
    class Plain(MenuRecognized):
        rerank_by_words = False

    recognized = Plain({}, _pond_facts(), None)
    sheets = rebuild_part_sheets(recognized, make_question(text="How deep are the ponds?"), [["count", "times"]],
                                 run_settings(family_part_facts=5), lambda *args: None)
    assert [line.split(" ", 1)[1] for line in sheets[0].splitlines()] == [
        "c1 is 1.", "t1 is 1.", "c2 is 2.", "t2 is 2.", "c3 is 3."]
    # A provider without the property is the same as False.
    class Bare:
        menu, facts_for, kinds = MenuRecognized.menu, MenuRecognized.facts_for, MenuRecognized.kinds
        notes = ""

        def __init__(self) -> None:
            self.by_kind, self.asked, self.calls = _pond_facts(), None, []

    sheets = rebuild_part_sheets(Bare(), make_question(text="How deep are the ponds?"), [["count", "times"]],
                                 run_settings(family_part_facts=2), lambda *args: None)
    assert [line.split(" ", 1)[1] for line in sheets[0].splitlines()] == ["c1 is 1.", "t1 is 1."]


def test_the_system_prompt_of_a_part_says_the_facts_are_listed_most_relevant_first() -> None:
    from genai_skopje.answering.prompts import load_prompts
    assert "The facts are listed with the most relevant to the current part first." in load_prompts().texts[
        "family_part_system"]
