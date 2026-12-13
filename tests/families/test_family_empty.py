"""Skeleton v2, second round (30.11.2026): a part with no fact tries the next kinds by words, and when it still has none
the model is not asked (no invented answer); a question whose parts have none goes the old way (no_facts)."""

import pytest

from answering.answerfixtures import chat, question as make_question, reply
from genai_skopje.families.by_part import kinds_by_part, rebuild_part_sheets
from genai_skopje.families.provider import GUIDE_ONLY
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import (CONTEXT, FACTS, TWO_PARTS, MenuProvider, MenuRecognized, kinds_reply,  # noqa: F401
                               part_reply, prompts_sent, setup)

NONE_SAID = "The data files do not state this."
ONLY_TIMES = {"times": FACTS["times"]}


def test_a_part_with_an_empty_sheet_tries_the_kinds_by_words_until_a_fact_comes(setup) -> None:
    provider = MenuProvider(ONLY_TIMES)
    _, line, trace = setup(provider, chat(kinds_reply((1, ["route"]), (2, ["times"]))),
                           chat(part_reply("At 06:10.", "F1")), chat(part_reply("At 06:10.", "F3")))
    # Part 1 chose "route" (empty); by words "count" comes next (empty), then "times".
    assert [call[0] for call in provider.recognized[0].calls][:3] == ["route", "count", "times"]
    assert trace[0]["parts"][0]["sheet"].splitlines() == ["F1 first departure is 06:10.", "F2 last departure is 22:40."]
    assert line["counters"]["family_kinds"] == ["p1_route", "p2_times"]


def test_the_retry_stops_at_the_limit_of_tried_kinds(setup) -> None:
    provider = MenuProvider(ONLY_TIMES)
    setup(provider, chat(kinds_reply((1, ["route"]), (2, ["times"]))), chat(part_reply("At 06:10.", "F1")),
          family_empty_retry_kinds=1)
    # Only "count" is tried after "route": "times" is the next and is not.
    assert [call[0] for call in provider.recognized[0].calls if call[1].startswith("How")] == ["route", "count"]


def test_a_part_with_no_fact_after_the_retry_is_not_sent_to_the_model_and_gets_the_sentence(setup) -> None:
    answer, line, trace = setup(MenuProvider({"route": FACTS["route"]}),
                                chat(kinds_reply((1, ["count"]), (2, ["route"]))), chat(part_reply("R7.", "F1")),
                                family_empty_retry_kinds=1)
    assert answer.text == f"{NONE_SAID} R7." and setup.fake.paths().count("/api/chat") == 2
    assert line["counters"]["family_calls"] == 2 and line["counters"]["family_parts_omitted"] == 0
    assert [item.split(" | ")[2] for item in answer.evidence] == ["route of the trip: R7"]
    assert [part["sheet"] for part in trace[0]["parts"]] == ["(none)", "F1 route of the trip is R7."]


def test_the_answer_of_a_part_with_no_fact_is_a_setting(setup) -> None:
    answer, _, _ = setup(MenuProvider({"route": FACTS["route"]}), chat(kinds_reply((1, ["count"]), (2, ["route"]))),
                         chat(part_reply("R7.", "F1")), family_empty_retry_kinds=1,
                         family_no_facts_answer="Not in the files.")
    assert answer.text == "Not in the files. R7."


def test_a_question_whose_parts_have_no_fact_goes_the_old_way_with_the_code_no_facts(setup) -> None:
    answer, line, trace = setup(MenuProvider({}), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                                chat(reply("The park covers 12.5 hectares.")))
    assert line["counters"]["family_fallback"] == ["no_facts"] and line["counters"]["family_calls"] == 1
    assert answer.text == "The park covers 12.5 hectares." and trace[0]["reason"] == "no_facts"


def test_a_menu_without_a_kind_has_no_fact_and_makes_no_call_of_the_family(setup, monkeypatch) -> None:
    monkeypatch.setattr(MenuRecognized, "menu", (), raising=False)
    _, line, _ = setup(MenuProvider(), chat(reply("The park covers 12.5 hectares.")))
    assert line["counters"]["family_fallback"] == ["no_facts"] and line["counters"]["family_calls"] == 0


def test_a_part_that_needs_only_the_guide_is_still_asked_and_the_question_is_not_a_no_facts_one(setup) -> None:
    answer, line, _ = setup(MenuProvider({}), chat(kinds_reply((1, [GUIDE_ONLY]), (2, ["times"]))),
                            chat(part_reply("Coded 2 means no.")))
    assert answer.text == f"Coded 2 means no. {NONE_SAID}" and line["counters"]["family_calls"] == 2


def test_the_sheets_are_rebuilt_with_the_same_retry(setup) -> None:
    provider = MenuProvider(ONLY_TIMES)
    _, line, trace = setup(provider, chat(kinds_reply((1, ["route"]), (2, ["times"]))),
                           chat(part_reply("At 06:10.", "F1")), chat(part_reply("At 06:10.", "F3")))
    rebuilt = rebuild_part_sheets(provider.recognized[0], make_question(text=TWO_PARTS, context=CONTEXT),
                                  kinds_by_part(line["counters"]["family_kinds"]), setup.settings(),
                                  lambda *args: None)
    assert rebuilt == [part["sheet"] for part in trace[0]["parts"]]
    assert all(sheet in sent for sheet, sent in zip(rebuilt, prompts_sent(setup)[1:]))


@pytest.mark.parametrize("limit", [2, 3, 5, 7])
def test_the_calls_with_the_retries_never_pass_family_max_calls(setup, limit) -> None:
    _, line, _ = setup(MenuProvider(ONLY_TIMES), *[chat("nope")] * limit,
                       chat(reply("The park covers 12.5 hectares.")), family_max_calls=limit, text="A? B? C? D?")
    assert line["counters"]["family_calls"] <= limit
