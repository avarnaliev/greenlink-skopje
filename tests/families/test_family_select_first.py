"""The select mode with the model first (2.12.2026, experiment): with family_select_model_first true the kinds the model
chose come before the sure kinds of the provider (which stay as a reserve); false is as before. The counter
family_select_differs tells in how many parts the model's first kind is not the first sure kind."""

from dataclasses import replace

import pytest

from answering.answerfixtures import chat, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.gtfs.facts import RowRef
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import MenuProvider, fact, kinds_reply, part_reply, setup  # noqa: F401
from test_family_program import PROGRAM
from test_family_sure import PART1, SureProvider

SELECT = {"family_answer_mode": "select", "family_kinds_per_part": 1, "family_empty_retry_kinds": 0,
          "family_sure_extra": 1}
FIRST = SELECT | {"family_select_model_first": True}
MODEL_CHOOSES_ROUTE = kinds_reply((1, ["route"]), (2, ["times"]))


def test_with_model_first_the_answer_follows_the_kind_of_the_model_not_the_sure_kind(setup) -> None:
    answer, line, _ = setup(SureProvider({PART1: ["count"]}), chat(MODEL_CHOOSES_ROUTE), **FIRST)
    assert answer.text == "route of the trip is R7. first departure is 06:10."
    assert line["counters"]["family_kinds"] == ["p1_route", "p1_count", "p2_times"]
    assert line["counters"]["family_answer_mode"] == ["select"] and line["counters"]["family_calls"] == 1
    assert len(setup.fake.bodies("/api/chat")) == 1


def test_without_model_first_the_sure_kind_leads_as_before(setup) -> None:
    answer, line, _ = setup(SureProvider({PART1: ["count"]}), chat(MODEL_CHOOSES_ROUTE), **SELECT)
    assert answer.text == "trips on the date is 12. first departure is 06:10."
    assert line["counters"]["family_kinds"] == ["p1_count", "p1_route", "p2_times"]
    assert len(setup.fake.bodies("/api/chat")) == 1


def test_the_sure_kind_is_the_reserve_when_the_kind_of_the_model_gives_no_fact(setup) -> None:
    only_count = {"count": [fact("trips on the date", 12, RowRef("notes", 1))],
                  "times": [fact("first departure", "06:10", RowRef("notes", 3))]}
    answer, line, _ = setup(SureProvider({PART1: ["count"]}, only_count), chat(MODEL_CHOOSES_ROUTE), **FIRST)
    assert answer.text == "trips on the date is 12. first departure is 06:10."
    assert line["counters"]["family_kinds"] == ["p1_route", "p1_count", "p2_times"]
    assert line["counters"]["family_answer_mode"] == ["select"]


def test_the_choice_is_cut_as_the_path_cuts(setup) -> None:
    _, line, _ = setup(SureProvider({PART1: ["count", "times"]}), chat(MODEL_CHOOSES_ROUTE),
                       **FIRST | {"family_sure_extra": 0})
    assert line["counters"]["family_kinds"] == ["p1_route", "p2_times"]


# A guard test: it passes from the start.
def test_a_guide_choice_of_the_model_still_gives_way_to_the_sure_kinds(setup) -> None:
    _, line, _ = setup(SureProvider({PART1: ["count"]}), chat(kinds_reply((1, ["guide"]), (2, ["times"]))), **FIRST)
    assert line["counters"]["family_kinds"][0] == "p1_count"


# Guard tests (they pass from the start): the edges of model_first.
def test_a_part_the_reply_of_the_model_lacks_keeps_its_sure_kind_with_model_first(setup) -> None:
    answer, line, _ = setup(SureProvider({PART1: ["count"]}), chat(kinds_reply((2, ["times"]))), **FIRST)
    assert answer.text == "trips on the date is 12. first departure is 06:10."
    assert line["counters"]["family_kinds"] == ["p1_count", "p2_times"]
    assert line["counters"]["family_select_differs"] == 0


def test_a_part_without_sure_kinds_takes_the_kinds_of_the_model_in_its_order_with_more_kinds_per_part(setup) -> None:
    answer, line, _ = setup(SureProvider({PART1: ["count"]}), chat(kinds_reply((1, ["route"]), (2, ["route", "times"]))),
                            **FIRST | {"family_kinds_per_part": 2})
    assert line["counters"]["family_kinds"][-2:] == ["p2_route", "p2_times"]
    assert answer.text.startswith("route of the trip is R7.")
    assert line["counters"]["family_select_differs"] == 1


@pytest.mark.parametrize("extra", [{}, {"family_select_model_first": True}])
def test_the_counter_counts_the_parts_where_the_first_kind_of_the_model_differs_from_the_first_sure_kind(
        setup, extra) -> None:
    _, line, _ = setup(SureProvider({PART1: ["count"]}), chat(MODEL_CHOOSES_ROUTE), **SELECT | extra)
    assert line["counters"]["family_select_differs"] == 1


def test_the_counter_is_zero_when_the_model_agrees_and_counts_no_part_without_sure_kinds(setup) -> None:
    _, line, _ = setup(SureProvider({PART1: ["count"]}), chat(kinds_reply((1, ["count"]), (2, ["route"]))), **SELECT)
    assert line["counters"]["family_select_differs"] == 0


def test_the_counter_is_not_in_program_mode(setup) -> None:
    _, line, _ = setup(SureProvider({PART1: ["count"]}), **PROGRAM)
    assert "family_select_differs" not in line["counters"]


def test_the_counter_is_not_in_model_mode(setup) -> None:
    _, line, _ = setup(SureProvider({PART1: ["count"]}), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                       chat(part_reply("12.", "F1")), chat(part_reply("At 06:10.", "F3")),
                       family_kinds_per_part=1)
    assert "family_select_differs" not in line["counters"]


def test_program_and_model_ignore_the_setting(setup) -> None:
    answer, _, _ = setup(SureProvider({PART1: ["count"]}), **PROGRAM, family_select_model_first=True)
    assert answer.text == "trips on the date is 12. first departure is 06:10."


def test_the_setting_is_false_by_default() -> None:
    assert run_settings(family_gtfs=True).answering.family_select_model_first is False


def test_the_hash_leaves_the_setting_out_while_false_and_changes_with_true() -> None:
    prompts = load_prompts()
    base = run_settings(family_gtfs=True, family_answer_mode="select")

    def hashed(**changes):
        return replace(base, answering=replace(base.answering, **changes)).run_hash(prompts.hashes)

    assert hashed(family_select_model_first=False) == base.run_hash(prompts.hashes)
    assert hashed(family_select_model_first=True) != base.run_hash(prompts.hashes)
