"""The program writes only from sure kinds (2.12.2026, experiment): with family_program_sure_only true, in "program" and
"select" mode a part without a sure kind gives no program answer (the question goes the model way as when the program
finds no fact), a part whose sure kinds give no fact is not retried into other kinds, and the word ranking is never the
source of a program fact. The counter family_program_refused says "no_sure_kind", only when it fires. False is as
before."""

from dataclasses import asdict, replace

import pytest

from answering.answerfixtures import chat, run_settings
from genai_skopje.answering.config import PROVIDER_PREFIXES
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import settings_hash
from genai_skopje.gtfs.facts import RowRef
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import MenuProvider, fact, kinds_reply, part_reply, setup  # noqa: F401
from test_family_program import PROGRAM, SELECT
from test_family_program_refuse import MODEL_TEXT, MODEL_WAY, TEXT
from test_family_sure import PART1, PART2, SureProvider

BOTH = {PART1: ["count"], PART2: ["times"]}
CHOICE = chat(kinds_reply((1, ["count"]), (2, ["times"])))
# The sure kind "times" of the second part has no fact; "route" has one.
NO_TIMES = {"count": [fact("trips on the date", 12, RowRef("notes", 1))],
            "route": [fact("route of the trip", "R7", RowRef("notes", 1))]}
RETRY = {"family_empty_retry_kinds": 2}


@pytest.mark.parametrize("mode", [PROGRAM, SELECT])
def test_a_part_without_a_sure_kind_goes_the_model_way_and_is_counted(setup, mode) -> None:
    answer, line, trace = setup(SureProvider({PART1: ["count"]}), *MODEL_WAY, **mode, family_program_sure_only=True)
    assert answer.text == MODEL_TEXT
    counters = line["counters"]
    assert counters["family_answer_mode"] == ["model_fallback"]
    assert counters["family_program_refused"] == ["no_sure_kind"]
    assert trace[0]["answer_mode"] == "model_fallback"
    # The select mode asks no kinds call for the program: only the model way's calls are made.
    assert counters["family_calls"] == 3


def test_a_provider_without_sure_kinds_goes_the_model_way(setup) -> None:
    answer, line, _ = setup(MenuProvider(), *MODEL_WAY, **PROGRAM, family_program_sure_only=True)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_program_refused"] == ["no_sure_kind"]


@pytest.mark.parametrize("mode, chats", [(PROGRAM, ()), (SELECT, (CHOICE,))])
def test_when_every_part_has_a_sure_kind_the_program_writes_as_today(setup, mode, chats) -> None:
    answer, line, _ = setup(SureProvider(BOTH), *chats, **mode, family_program_sure_only=True)
    assert answer.text == TEXT
    assert line["counters"]["family_answer_mode"] == [mode["family_answer_mode"]]
    assert "family_program_refused" not in line["counters"]
    assert len(setup.fake.bodies("/api/chat")) == len(chats)


def test_select_with_a_choice_of_the_model_reorders_the_sure_kinds_only(setup) -> None:
    sure = {PART1: ["count"], PART2: ["times", "route"]}
    answer, line, _ = setup(SureProvider(sure), chat(kinds_reply((1, ["count"]), (2, ["route", "times"]))), **SELECT,
                            family_select_model_first=True, family_sure_extra=1, family_program_sure_only=True)
    assert answer.text == "trips on the date is 12. route of the trip is R7."
    assert "family_program_refused" not in line["counters"]


def test_select_never_writes_from_a_kind_the_model_chose_that_is_not_sure(setup) -> None:
    # "times" is sure and has no fact; "route" (not sure) has one and the model chose it: the model way.
    answer, line, _ = setup(SureProvider(BOTH, NO_TIMES), chat(kinds_reply((1, ["count"]), (2, ["route"]))), *MODEL_WAY,
                            **SELECT | RETRY, family_sure_extra=1, family_program_sure_only=True)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_answer_mode"] == ["model_fallback"]


def test_select_with_model_first_does_not_lead_with_a_kind_that_is_not_sure(setup) -> None:
    answer, _, _ = setup(SureProvider(BOTH), chat(kinds_reply((1, ["count"]), (2, ["route"]))), **SELECT,
                         family_select_model_first=True, family_sure_extra=1, family_program_sure_only=True)
    assert answer.text == TEXT


def test_select_with_model_first_leads_with_the_first_sure_kind_of_the_choice(setup) -> None:
    # The model chose "count" (not sure for the part) and then "route" (sure): "route" leads, though the word ranking
    # would bring the fact of "times" first.
    facts = {"count": [fact("trips on the date", 12, RowRef("notes", 1))],
             "times": [fact("departure times of the trip", "06:10", RowRef("notes", 3))],
             "route": [fact("line", "R7", RowRef("notes", 1))]}
    sure = {PART1: ["count"], PART2: ["times", "route"]}
    answer, _, _ = setup(SureProvider(sure, facts), chat(kinds_reply((1, ["count"]), (2, ["count", "route"]))),
                         **SELECT | {"family_kinds_per_part": 2}, family_select_model_first=True,
                         family_sure_extra=1, family_program_sure_only=True)
    assert answer.text == "trips on the date is 12. line is R7."


def test_the_word_ranking_does_not_bring_a_fact_of_a_kind_that_is_not_sure_first(setup) -> None:
    facts = {"count": [fact("trips on the date", 12, RowRef("notes", 1))],
             "times": [fact("first stuff", "x", RowRef("notes", 3))],
             "route": [fact("departure times of the trip", "R7", RowRef("notes", 1))]}
    answer, _, _ = setup(SureProvider(BOTH, facts), chat(kinds_reply((1, ["count"]), (2, ["route", "times"]))),
                         **SELECT, family_sure_extra=1, family_program_sure_only=True)
    assert answer.text == "trips on the date is 12. first stuff is x."


ON, OFF = ["p1_count", "p2_times"], ["p1_count", "p2_times", "p2_route"]


@pytest.mark.parametrize("only, kinds", [(True, ON), (False, OFF)])
def test_the_kinds_counter_holds_the_kinds_the_program_writes_from(setup, only, kinds) -> None:
    # The model chose "route", which is not sure: with the setting on the program does not write from it (the counter
    # says so); off the counter is as before, the whole choice.
    facts = {"count": [fact("trips on the date", 12, RowRef("notes", 1))],
             "times": [fact("first stuff", "x", RowRef("notes", 3))],
             "route": [fact("route of the trip", "R7", RowRef("notes", 1))]}
    _, line, _ = setup(SureProvider(BOTH, facts), chat(kinds_reply((1, ["count"]), (2, ["route", "times"]))), **SELECT,
                       family_sure_extra=1, family_program_sure_only=only)
    assert line["counters"]["family_kinds"] == kinds


def test_select_falls_back_to_the_program_kinds_without_a_retry_into_ranked_kinds(setup) -> None:
    # The model chose "route" for part 2 (not sure, no fact); the program kinds ("times") have none either. A retry by
    # words would find "route" there: no retry, so the model way.
    facts = {"count": [fact("trips on the date", 12, RowRef("notes", 1))],
             "route": [fact("route of the trip", "R7", RowRef("notes", 1))]}
    answer, line, _ = setup(SureProvider(BOTH, facts), chat(kinds_reply((1, ["count"]), (2, ["route"]))), *MODEL_WAY,
                            **SELECT | {"family_empty_retry_kinds": 3}, family_select_model_first=True,
                            family_sure_extra=0, family_program_sure_only=True)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_answer_mode"] == ["model_fallback"]


def test_a_part_whose_sure_kinds_give_no_fact_is_not_retried_into_other_kinds(setup) -> None:
    answer, line, _ = setup(SureProvider(BOTH, NO_TIMES), *MODEL_WAY, **PROGRAM | RETRY, family_program_sure_only=True)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_answer_mode"] == ["model_fallback"]
    # No part lacks a sure kind: nothing is counted as refused, as when the program finds no fact.
    assert "family_program_refused" not in line["counters"]


def test_select_does_not_retry_into_other_kinds_either(setup) -> None:
    answer, line, _ = setup(SureProvider(BOTH, NO_TIMES), CHOICE, *MODEL_WAY, **SELECT | RETRY,
                            family_program_sure_only=True)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_answer_mode"] == ["model_fallback"]


# Guard tests (they pass from the start): with the setting off nothing changes.
@pytest.mark.parametrize("off", [{}, {"family_program_sure_only": False}])
def test_guard_off_a_part_without_a_sure_kind_is_answered_by_the_program(setup, off) -> None:
    answer, line, _ = setup(SureProvider({PART1: ["count"]}), **PROGRAM, **off)
    assert answer.text == TEXT
    assert line["counters"]["family_answer_mode"] == ["program"] and "family_program_refused" not in line["counters"]


def test_guard_off_a_part_whose_sure_kinds_give_no_fact_is_retried_into_other_kinds(setup) -> None:
    answer, line, _ = setup(SureProvider(BOTH, NO_TIMES), **PROGRAM | RETRY)
    assert line["counters"]["family_answer_mode"] == ["program"]
    assert answer.text.startswith("trips on the date is 12.")
    assert setup.fake.bodies("/api/chat") == []


def test_guard_the_setting_is_not_used_in_model_mode(setup) -> None:
    _, line, _ = setup(SureProvider({PART1: ["count"]}), *MODEL_WAY, family_program_sure_only=True)
    assert "family_program_refused" not in line["counters"] and "family_answer_mode" not in line["counters"]


def test_the_setting_is_false_by_default() -> None:
    assert run_settings(family_gtfs=True).answering.family_program_sure_only is False


def test_the_hash_leaves_the_setting_out_while_false_and_changes_with_true() -> None:
    prompts = load_prompts()
    base = run_settings(family_gtfs=True, family_answer_mode="program")

    def hashed(**changes):
        return replace(base, answering=replace(base.answering, **changes)).run_hash(prompts.hashes)

    assert hashed(family_program_sure_only=False) == base.run_hash(prompts.hashes)
    assert hashed(family_program_sure_only=True) != base.run_hash(prompts.hashes)
    # At the default the hash is the one computed with the field absent from the section.
    gtfs = run_settings(family_gtfs=True)
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    answering = {name: value for name, value in asdict(gtfs.answering).items()
                 if name != "family_program_sure_only"
                 and name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers",
                                  "family_select_model_first", "family_program_max_chars", "family_program_cut_words",
                                  "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer",
                                  "family_short_note", "family_short_max_chars", "family_yes_no_first",
                                  "family_yes_no_words", "family_yes_no_note", *others)
                 and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    assert gtfs.run_hash(prompts.hashes) == settings_hash(
        {"model": gtfs.model, "answering": answering, "packing": gtfs.packing, "retrieval": gtfs.retrieval,
         "readers": gtfs.readers, "tools": gtfs.tools, "prompts": gtfs.prompt_hashes(prompts.hashes),
         "vision": gtfs.vision})
