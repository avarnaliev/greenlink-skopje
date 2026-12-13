"""Package A on the pack route (25.11.2026): an answer that is surely wrong goes back to the model once with the
exact reason while the question's budget allows a call; still wrong after the repairs, a hard problem gives
unanswered_text and a soft one is kept. Invented sources and questions; the model is the fake server."""

from pathlib import Path

import pytest

from answerfixtures import chat, folder, label_of, packed_for, question, ready, reply, run_settings
from genai_skopje.answering.loop import Outcome, answer_question
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import QuestionBudget
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture
from packing.packingfixtures import store

UNANSWERED = "This system could not produce a supported answer from the supplied sources."
WHICH = "Which park covers 12.5 hectares?"
# A hard problem that stays hard: SQL text instead of the answer.
SQL = "SELECT name FROM parks WHERE area = 12.5"


@pytest.fixture
def ask(tmp_path: Path, fake: FakeServer):
    data, sources = folder(tmp_path)

    def run(*replies: object, text: str = WHICH, context: str = "", max_calls: int | None = None,
            source_ids: tuple[str, ...] = ("SRC_t",),
            **answering: object) -> tuple[Outcome, list[str], str]:
        """The outcome, the user prompt of each chat call and the label of the park's line."""
        ready(fake, *replies)
        start = len(fake.bodies("/api/chat"))
        settings = run_settings(fake.url, **answering)
        q = question(source_ids, text=text, context=context)
        budget = QuestionBudget(q.id, max_calls or settings.max_calls, settings.model.max_tokens)
        with store(data) as opened:
            packed, found = packed_for(q, data, sources, opened, settings)
            outcome = answer_question(q, packed, found, store=opened, server=ModelServer(settings.model),
                                      budget=budget, settings=settings, prompts=load_prompts(),
                                      sleep=lambda seconds: None)
        prompts = [body["messages"][1]["content"] for body in fake.bodies("/api/chat")[start:]]
        return outcome, prompts, label_of(packed, "SRC_t", "12.5")

    return run


def good(label: str = "E1") -> object:
    return chat(reply("The meadow park covers 12.5 hectares.", [{"label": label, "claim": "12.5 hectares"}]))


def test_sql_text_to_which_is_repaired_once_with_its_reason(ask) -> None:
    outcome, prompts, _ = ask(chat(reply(SQL)), good())

    assert outcome.answer == "The meadow park covers 12.5 hectares." and outcome.status == "ok"
    assert len(prompts) == 2 and prompts[1].startswith(prompts[0])
    assert "Your previous answer was not accepted: the answer is SQL code" in prompts[1]
    assert outcome.counters["pack_check_rejects"] == ["sql_text"] and outcome.counters["pack_check_repairs"] == 1
    assert outcome.evidence and outcome.evidence[0].startswith("SRC_t | notes.txt")


def test_a_bare_yes_to_which_is_the_answer_without_a_repair(ask) -> None:
    # The bare Yes/No check is dropped (decision of 25.11.2026).
    outcome, prompts, _ = ask(chat(reply("Yes.")), good())

    assert (outcome.answer, outcome.status, len(prompts)) == ("Yes.", "ok", 1)
    assert outcome.counters["pack_check_rejects"] == [] and outcome.counters["pack_check_repairs"] == 0


def test_an_empty_answer_is_repaired(ask) -> None:
    outcome, prompts, _ = ask(chat(reply("###")), good())

    assert outcome.answer == "The meadow park covers 12.5 hectares." and "the answer is empty" in prompts[1]
    assert outcome.counters["pack_check_rejects"] == ["empty"]


def test_a_hard_problem_left_after_the_repair_gives_unanswered_text(ask) -> None:
    outcome, prompts, _ = ask(chat(reply(SQL)), chat(reply(SQL)))

    assert (outcome.answer, outcome.status, outcome.evidence) == (UNANSWERED, "unanswered", ())
    assert len(prompts) == 2 and outcome.counters["pack_check_rejects"] == ["sql_text", "sql_text"]
    assert outcome.counters["pack_check_repairs"] == 1


def test_a_soft_problem_left_after_the_repair_is_kept(ask) -> None:
    wide = chat(reply("The meadow park covers 12.53 hectares."))
    outcome, prompts, _ = ask(wide, wide, text="How large is the meadow park?", context="Round to 1 decimal.")

    assert outcome.answer == "The meadow park covers 12.53 hectares." and outcome.status == "ok"
    assert len(prompts) == 2 and "more decimals than the 1 the Context asks for" in prompts[1]
    assert outcome.counters["pack_check_rejects"] == ["decimals_exceeded"]


def test_with_no_call_left_there_is_no_repair_and_a_hard_problem_is_unanswered(ask) -> None:
    outcome, prompts, _ = ask(chat(reply(SQL)), good(), max_calls=1)

    assert (outcome.answer, outcome.status, len(prompts)) == (UNANSWERED, "unanswered", 1)
    assert outcome.counters["pack_check_repairs"] == 0 and outcome.counters["stopped"] == []


def test_with_no_call_left_a_soft_problem_is_kept(ask) -> None:
    outcome, prompts, _ = ask(chat(reply("The meadow park covers 12.53 hectares.")), max_calls=1,
                              text="How large is the meadow park?", context="Round to 1 decimal.")

    assert outcome.answer == "The meadow park covers 12.53 hectares." and len(prompts) == 1
    assert outcome.counters["pack_check_rejects"] == []


def test_a_good_answer_takes_no_repair(ask) -> None:
    outcome, prompts, _ = ask(good())

    assert outcome.answer == "The meadow park covers 12.5 hectares." and len(prompts) == 1
    assert outcome.counters["pack_check_rejects"] == [] and outcome.counters["pack_check_repairs"] == 0


def test_guard_with_the_check_off_the_answer_and_counters_are_as_before(ask) -> None:
    # Guard test: with answer_check = false the pack keeps SQL text as in ef14f02, with the counters of then.
    outcome, prompts, _ = ask(chat(reply(SQL)), good(), answer_check=False)

    assert (outcome.answer, outcome.status, len(prompts)) == (SQL, "ok", 1)
    assert not any(name.startswith("pack_check") for name in outcome.counters)


def test_a_repair_reply_that_cannot_be_used_leaves_the_hard_problem_unanswered(ask) -> None:
    outcome, prompts, _ = ask(chat(reply(SQL)), chat("not json"), format_retries=0)

    assert (outcome.answer, outcome.status, len(prompts)) == (UNANSWERED, "unanswered", 2)
    assert outcome.counters["format_failures"] and outcome.counters["pack_check_repairs"] == 1


def test_a_budget_spent_during_the_repair_stops_with_the_hard_problem_unanswered(ask) -> None:
    outcome, prompts, _ = ask(chat(reply(SQL)), chat(reply(SQL), eval_count=10_000))

    assert (outcome.answer, outcome.status) == (UNANSWERED, "unanswered")
    assert outcome.counters["stopped"] == ["budget_exhausted"]


@pytest.mark.parametrize("second", [chat(reply(SQL)), chat(reply("The meadow park is large."))])
def test_a_soft_repair_that_comes_back_worse_keeps_the_first_answer(ask, second: object) -> None:
    first = chat(reply("The meadow park covers 12.53 hectares."))
    outcome, prompts, _ = ask(first, second, text="How large is the meadow park?", context="Round to 1 decimal.")

    assert (outcome.answer, outcome.status, len(prompts)) == ("The meadow park covers 12.53 hectares.", "ok", 2)


def test_the_repair_goes_with_the_prompt_of_the_answer_it_repairs(ask) -> None:
    cells = [{"kind": "cells", "source": "S2", "sheet": "Spend", "cells": ["C3"]}]
    outcome, prompts, _ = ask(chat(reply(SQL, requests=cells)), chat("not json"), good(),
                              source_ids=("SRC_t", "SRC_w"), format_retries=0)

    assert len(prompts) == 3 and prompts[1] != prompts[0]
    assert prompts[2].startswith(prompts[0]) and not prompts[2].startswith(prompts[1])
    assert outcome.answer == "The meadow park covers 12.5 hectares."


def test_with_bare_yes_no_refused_a_bare_yes_from_the_repair_is_refused_like_a_first_answer(ask) -> None:
    # pack_reject_bare_yes_no = true (the round 019 check): the repair ask reads its reply as the main ask does.
    outcome, prompts, _ = ask(chat(reply(SQL)), chat(reply("Yes.")), good(), pack_reject_bare_yes_no=True)

    assert outcome.answer == "The meadow park covers 12.5 hectares." and outcome.status == "ok"
    assert outcome.counters["format_failures"] == ["bare_yes_no"] and len(prompts) == 3

    stuck, _, _ = ask(chat(reply(SQL)), chat(reply("Yes.")), pack_reject_bare_yes_no=True)

    assert (stuck.answer, stuck.status) == (UNANSWERED, "unanswered")
    assert "bare_yes_no" in stuck.counters["format_failures"]


def test_guard_with_bare_yes_no_allowed_a_bare_yes_from_the_repair_is_kept(ask) -> None:
    # Guard test: with the default pack_reject_bare_yes_no = false the repair's bare Yes stays the answer.
    outcome, prompts, _ = ask(chat(reply(SQL)), chat(reply("Yes.")), good())

    assert (outcome.answer, outcome.status, len(prompts)) == ("Yes.", "ok", 2)
    assert outcome.counters["format_failures"] == []


def test_without_question_types_the_pack_keeps_a_fraction_for_how_many(ask) -> None:
    # Package B (owner, 25.11.2026): answer_check_question_types = false makes the guess from "how many" a hint only.
    fraction = chat(reply("There are 2.5 parks."))
    kept, kept_prompts, _ = ask(fraction, text="How many parks cover 12.5 hectares?", answer_check_question_types=False)
    sent, sent_prompts, _ = ask(fraction, fraction, text="How many parks cover 12.5 hectares?")

    assert kept.answer == "There are 2.5 parks." and len(kept_prompts) == 1
    assert kept.counters["pack_check_rejects"] == []
    assert len(sent_prompts) == 2 and sent.counters["pack_check_rejects"] == ["count_not_integer"]


# Package B2 (27.11.2026), step 8: in the pack too, a share of exactly 100 % or 0 % goes back once with its reason.

SHARE_OF_PARKS = "What share of the parks cover 12.5 hectares?"


def test_a_share_of_100_is_repaired_in_the_pack(ask) -> None:
    whole = chat(reply("100 % of the parks cover 12.5 hectares."))
    outcome, prompts, _ = ask(whole, good(), text=SHARE_OF_PARKS)

    assert outcome.answer == "The meadow park covers 12.5 hectares." and len(prompts) == 2
    assert "the share came out as exactly 100 % or 0 %" in prompts[1]
    assert outcome.counters["pack_check_rejects"] == ["share_whole_or_none"]


def test_guard_without_the_switch_the_pack_keeps_a_share_of_100(ask) -> None:
    # Guard test: with answer_check_share_extreme = false the pack answers as in package B.
    whole = chat(reply("100 % of the parks cover 12.5 hectares."))
    outcome, prompts, _ = ask(whole, good(), text=SHARE_OF_PARKS, answer_check_share_extreme=False)

    assert outcome.answer == "100 % of the parks cover 12.5 hectares." and len(prompts) == 1
    assert outcome.counters["pack_check_rejects"] == []
