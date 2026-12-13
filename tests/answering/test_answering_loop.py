"""One question with the model (package D2 plan, step 2 and the path of step 1.6, 16.11.2026): every call through
budgeted_chat within the question's budget; follow-up rounds, repairs, limits and server failures. The model server
is the fake one of tests/model; the sources are invented."""

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest

from answerfixtures import FILES, chat, folder, label_of, packed_for, question, ready, reply, run_settings
from genai_skopje.answering.loop import Asking, Outcome, answer_question
from genai_skopje.answering.output import read_json
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.locators import Cell
from genai_skopje.model.call import ContextOverflow
from genai_skopje.model.server import ModelServer, ServerRequestError, ServerUnavailable
from genai_skopje.packing import CellsRequest, Packed, follow_up
from model.fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture
from packing.packingfixtures import store

FILES_WITH_PDF = FILES | {"SRC_p": ("plan.pdf", b"%PDF-1.4 invented\n")}
ALL = ("SRC_t", "SRC_g", "SRC_w")
NO_SOURCE = ("SRC_p", "SRC_g")
CELLS = [{"kind": "cells", "source": "S3", "sheet": "Spend", "cells": ["C3"]}]
MORE_CELLS = [{"kind": "cells", "source": "S3", "sheet": "Spend", "cells": ["B3"]}]
UNANSWERED = "This system could not produce a supported answer from the supplied sources."
NO_SOURCE_TEXT = "The supplied sources could not be read by this system, so the answer is not supported here."


@dataclass
class Asked:
    outcome: Outcome
    budget: QuestionBudget
    packed: Packed
    fake: FakeServer
    # The chat calls the server got before this question.
    start: int

    @property
    def bodies(self) -> list[dict]:
        return self.fake.bodies("/api/chat")[self.start:]

    @property
    def calls(self) -> list[list[dict]]:
        """The messages of each chat call of this question."""
        return [body["messages"] for body in self.bodies]

    def user(self, call: int) -> str:
        return self.calls[call][1]["content"]


@pytest.fixture
def ask(tmp_path: Path, fake: FakeServer):
    data, sources = folder(tmp_path, FILES_WITH_PDF)

    def run(*replies: Reply, source_ids: tuple[str, ...] = ALL, budget: QuestionBudget | None = None,
            log: RunLog | None = None, model: dict | None = None, qtext: str | None = None,
            qcontext: str = "", **answering: object) -> Asked:
        ready(fake, *replies)
        start = len(fake.bodies("/api/chat"))
        settings = run_settings(fake.url, model, **answering)
        q = question(source_ids) if qtext is None and not qcontext else (
            question(source_ids, text=qtext, context=qcontext) if qtext is not None
            else question(source_ids, context=qcontext)
        )
        budget = budget or QuestionBudget(q.id, settings.max_calls, settings.model.max_tokens)
        with store(data) as opened:
            packed, found = packed_for(q, data, sources, opened, settings)
            outcome = answer_question(q, packed, found, store=opened, server=ModelServer(settings.model),
                                      budget=budget, settings=settings, prompts=load_prompts(), log=log,
                                      sleep=lambda seconds: None)
        return Asked(outcome, budget, packed, fake, start)

    return run


def test_one_call_gives_the_answer_with_its_evidence(ask) -> None:
    first = ask(chat(reply()))
    label = label_of(first.packed, "SRC_t", "12.5")
    asked = ask(chat(reply("## The park\nIt covers **12.5** hectares.", [{"label": label, "claim": "12.5 ha"}])))

    assert asked.outcome.answer == "The park It covers 12.5 hectares."
    assert asked.outcome.evidence == ("SRC_t | notes.txt, line 1 | 12.5 ha",)
    assert asked.outcome.status == "ok"
    assert len(asked.calls) == 1 and asked.budget.calls == 1
    system, user = asked.calls[0]
    assert (system["role"], system["content"]) == ("system", load_prompts().texts["system"])
    assert user["role"] == "user" and "How large is the meadow park in hectares?" in user["content"]
    assert asked.packed.evidence_text in user["content"] and asked.packed.sources_text.strip() in user["content"]
    assert asked.outcome.counters["citations"] == 1 and asked.outcome.counters["fallback"] == 0


def test_the_schema_with_requests_goes_with_each_call(ask) -> None:
    asked = ask(chat(reply()))

    schema = asked.bodies[0]["format"]
    assert schema["properties"]["requests"]["items"]["properties"]["kind"]["enum"] == ["sheet", "cells"]


def test_the_context_of_a_question_goes_with_it(tmp_path: Path, fake: FakeServer) -> None:
    data, sources = folder(tmp_path / "other", FILES)
    ready(fake, chat(reply()))
    settings = run_settings(fake.url)
    q = question(context="Give one decimal.")
    with store(data) as opened:
        packed, found = packed_for(q, data, sources, opened, settings)
        answer_question(q, packed, found, store=opened, server=ModelServer(settings.model),
                        budget=QuestionBudget("q1"), settings=settings, prompts=load_prompts())

    assert "Give one decimal." in fake.bodies("/api/chat")[0]["messages"][1]["content"]


def test_a_cells_request_is_followed_up_and_answered_in_the_next_rounds(ask) -> None:
    asked = ask(chat(reply("First.", requests=CELLS)), chat(reply("Second.", requests=MORE_CELLS)),
                chat(reply("Roads got 950 in 2032.")))

    assert len(asked.calls) == 3
    assert "C=950" in asked.user(1) and "B=900" not in asked.user(1)
    assert "C=950" in asked.user(2) and "B=900" in asked.user(2)
    assert asked.outcome.answer == "Roads got 950 in 2032."
    assert asked.outcome.counters["rounds"] == 2 and asked.outcome.counters["follow_up_tokens"] > 0
    assert asked.outcome.counters["problems"] == []


def test_a_model_that_asks_every_round_stops_at_the_last_round(ask) -> None:
    asked = ask(chat(reply("Asking.", requests=CELLS)))

    assert len(asked.calls) == 3
    assert asked.outcome.answer == "Asking." and asked.outcome.status == "ok"
    assert asked.outcome.counters["rounds"] == 2
    assert asked.outcome.counters["problems"] == ["over_rounds_at_1"]


def test_requests_that_are_all_invalid_give_no_round_and_their_problems_with_positions(ask) -> None:
    asked = ask(chat(reply("Here.", requests=[{"kind": "row", "source": "S3", "sheet": "Spend", "row": 2},
                                              {"kind": "chart"}])))

    assert len(asked.calls) == 1 and asked.outcome.counters["rounds"] == 0
    assert asked.outcome.counters["problems"] == ["not_yet_at_1", "unknown_kind_at_2"]


def test_requests_that_add_nothing_give_no_more_calls(ask) -> None:
    asked = ask(chat(reply("Here.", requests=[{"kind": "sheet", "source": "S9", "sheet": "Spend"}])))

    assert len(asked.calls) == 1
    assert asked.outcome.counters["problems"] == ["unknown_source_at_1"]


def test_bad_json_then_good_takes_two_calls_with_the_repair_prompt(ask) -> None:
    asked = ask(chat("The park is 12.5 ha."), chat(reply("It covers 12.5 hectares.")))

    assert len(asked.calls) == 2
    assert asked.user(1) == load_prompts().fill("repair", prompt=asked.user(0))
    assert asked.outcome.answer == "It covers 12.5 hectares." and asked.outcome.status == "ok"
    assert asked.outcome.counters["format_failures"] == ["not_json"] and asked.outcome.counters["repairs"] == 1


def test_bad_json_twice_gives_the_unanswered_text(ask) -> None:
    asked = ask(chat("not json"))

    assert len(asked.calls) == 2
    assert asked.outcome == Outcome(UNANSWERED, (), "unanswered", asked.outcome.counters)
    assert asked.outcome.counters["format_failures"] == ["not_json", "not_json"]
    assert [asked.outcome.counters[name] for name in ("unknown_labels", "citations", "fallback", "repairs")] == [
        0, 0, 0, 1]


def test_without_format_retries_one_bad_reply_is_the_end(ask) -> None:
    asked = ask(chat('{"answer": ""}'), format_retries=0)

    assert len(asked.calls) == 1 and asked.outcome.status == "unanswered"
    assert asked.outcome.counters["format_failures"] == ["no_answer"]


def test_a_reply_cut_at_its_length_is_repaired(ask) -> None:
    asked = ask(chat(reply("Cut."), done_reason="length"), chat(reply("Whole.")))

    assert len(asked.calls) == 2 and asked.outcome.answer == "Whole."
    assert asked.outcome.counters["format_failures"] == ["length"]


def test_a_reply_in_the_wrong_shape_is_repaired(ask) -> None:
    asked = ask(Reply(chat_body(reply(), done=False)), chat(reply("Whole.")))

    assert len(asked.calls) == 2 and asked.outcome.answer == "Whole."
    assert asked.outcome.counters["format_failures"] == ["protocol_error"]


def test_a_limit_of_two_calls_gives_exactly_two_and_keeps_the_best_answer(ask) -> None:
    asked = ask(chat(reply("Asking.", requests=CELLS)), chat(reply("Still asking.", requests=MORE_CELLS)),
                max_calls_per_question=2)

    assert len(asked.calls) == 2 and asked.budget.calls == 2
    assert asked.outcome.answer == "Still asking." and asked.outcome.status == "ok"
    assert asked.outcome.counters["stopped"] == ["budget_exhausted"]


def test_when_the_budget_runs_out_in_a_repair_the_answer_so_far_stays(ask) -> None:
    asked = ask(chat(reply("First answer.", requests=CELLS)), chat("broken"), max_calls_per_question=2)

    assert len(asked.calls) == 2
    assert asked.outcome.answer == "First answer." and asked.outcome.status == "ok"


def test_when_the_budget_runs_out_with_no_answer_the_status_says_so(ask) -> None:
    asked = ask(chat("broken"), max_calls_per_question=2, format_retries=5)

    assert len(asked.calls) == 2
    assert (asked.outcome.answer, asked.outcome.status) == (UNANSWERED, "budget_exhausted")


def test_a_resumed_budget_counts_the_calls_already_made(ask) -> None:
    asked = ask(chat(reply()), budget=QuestionBudget.resumed("q1", 6, 100, 6))

    assert asked.calls == [] and asked.outcome.status == "budget_exhausted"


def test_a_prompt_over_the_context_is_not_sent_and_the_status_says_so(ask) -> None:
    asked = ask(chat(reply()), model={"num_ctx": 1500})

    assert asked.calls == [] and asked.budget.calls == 0
    assert (asked.outcome.answer, asked.outcome.status) == (UNANSWERED, "context_overflow")


def test_a_prompt_the_server_counts_over_the_context_is_not_used(ask) -> None:
    asked = ask(chat(reply("Used?"), prompt_eval_count=15361))

    assert len(asked.calls) == 1 and asked.budget.calls == 1
    assert (asked.outcome.answer, asked.outcome.status) == (UNANSWERED, "context_overflow")
    assert asked.outcome.counters["stopped"] == ["context_overflow"]


def test_a_prompt_the_server_counts_at_the_context_limit_is_used(ask) -> None:
    asked = ask(chat(reply("Used."), prompt_eval_count=15360))

    assert asked.outcome.answer == "Used."


def test_an_unavailable_server_propagates(ask) -> None:
    with pytest.raises(ServerUnavailable):
        ask(Reply({"error": "down"}, 503))


def test_a_refused_request_ends_the_question(ask) -> None:
    asked = ask(Reply({"error": "bad"}, 400))

    assert len(asked.calls) == 1
    assert (asked.outcome.answer, asked.outcome.status) == (UNANSWERED, "request_error")


def test_the_answer_line_holds_counts_and_codes_only(ask, tmp_path: Path) -> None:
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="h", prompt_hashes={}, commit="c", gpu="g",
            platform="p")
    asked = ask(chat(reply("Asking.", requests=[{"kind": "row"}])), log=log)

    log.answer(asked.budget, status=asked.outcome.status, counters=asked.outcome.counters)

    lines = [json.loads(line) for line in (tmp_path / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [line["type"] for line in lines] == ["run", "call_start", "call_finish", "answer"]
    answer = lines[-1]
    assert (answer["calls"], answer["counters"]["problems"]) == (1, ["not_yet_at_1"])
    assert set(answer["counters"]) == {"included", "dropped", "cut", "evidence_tokens", "guide_tokens", "rounds",
                                       "follow_up_tokens", "problems", "format_failures", "repairs", "stopped",
                                       "unknown_labels", "citations", "fallback", "no_source",
                                       "pack_check_rejects", "pack_check_repairs"}
    assert "meadow" not in (tmp_path / "run.jsonl").read_text(encoding="utf-8")


def test_an_answer_that_cites_nothing_finds_its_evidence_by_its_numbers(ask) -> None:
    asked = ask(chat(reply("It covers 12.5 hectares.")))

    assert asked.outcome.evidence[0].startswith("SRC_t | notes.txt, line 1 | ")
    assert asked.outcome.counters["fallback"] == 1


def test_an_answer_of_marks_only_is_unanswered(ask) -> None:
    asked = ask(chat(reply("**")))

    assert (asked.outcome.answer, asked.outcome.status, asked.outcome.evidence) == (UNANSWERED, "unanswered", ())


# The path without a readable source (step 1.6).

def test_without_a_readable_source_one_call_answers_from_the_guides_only(ask) -> None:
    asked = ask(chat(reply("Areas are in hectares; 12.5 is not in the guides.",
                           [{"label": "G1", "claim": "Areas are given in hectares."}, {"label": "E1", "claim": "x"}],
                           requests=CELLS)), source_ids=NO_SOURCE)

    assert len(asked.calls) == 1
    assert asked.outcome.evidence == ("SRC_g | ReadingGuide.txt, line 1 | Areas are given in hectares.",)
    assert asked.outcome.counters["no_source"] == 1 and asked.outcome.counters["unknown_labels"] == 1
    assert asked.outcome.counters["rounds"] == 0
    assert NO_SOURCE_TEXT in asked.user(0) and "S1 = plan.pdf: not readable" in asked.user(0)
    assert asked.bodies[0]["format"]["properties"]["requests"] == {"type": "array", "maxItems": 0}


def test_without_a_readable_source_there_is_no_fallback(ask) -> None:
    asked = ask(chat(reply("It covers 12.5 hectares.")), source_ids=NO_SOURCE)

    assert asked.outcome.evidence == () and asked.outcome.counters["fallback"] == 0


def test_the_honest_answer_without_a_source_has_no_evidence(ask) -> None:
    asked = ask(chat(reply(NO_SOURCE_TEXT, [{"label": "G1", "claim": "Areas are given in hectares."}])),
                source_ids=NO_SOURCE)

    assert asked.outcome == Outcome(NO_SOURCE_TEXT, (), "ok", asked.outcome.counters)
    assert [asked.outcome.counters[name] for name in ("unknown_labels", "citations", "fallback")] == [0, 0, 0]


def test_without_a_readable_source_a_bad_reply_gets_one_repair_then_the_honest_text(ask) -> None:
    asked = ask(chat("not json"), source_ids=NO_SOURCE)

    assert len(asked.calls) == 2
    assert asked.outcome == Outcome(NO_SOURCE_TEXT, (), "unanswered", asked.outcome.counters)


def test_a_label_added_by_a_follow_up_round_gives_its_evidence_line(ask, tmp_path: Path) -> None:
    # Review round 1, 16.11.2026 (mutant M6): the citations are read against the pack the model was given.
    first = ask(chat(reply()))
    with store(tmp_path / "data") as opened:
        after = follow_up(question(ALL), first.packed, [CellsRequest("S3", "Spend", ("C3",), 1)], store=opened,
                          settings=run_settings().packing)
    added = next(name for name, label in after.labels.items() if label.locator == Cell("Spend", "C3"))
    assert added not in first.packed.labels

    asked = ask(chat(reply("First.", requests=CELLS)),
                chat(reply("Roads got 950 in 2032.", [{"label": added, "claim": "Roads got 950 in 2032."}])))

    assert len(asked.calls) == 2
    assert len(asked.outcome.evidence) == 1
    line = asked.outcome.evidence[0]
    assert line.startswith("SRC_w | budget.xlsx, ") and "C3" in line and line.endswith(" | Roads got 950 in 2032.")
    assert (asked.outcome.counters["unknown_labels"], asked.outcome.counters["fallback"]) == (0, 0)


# The asks of each stage that sent a call (#681, review round 2, 20.11.2026): an ask counts once for its stage as
# soon as one of its calls was started, however it ends; one that sent nothing does not.

PLAIN = '{"steps": []}'


@pytest.fixture
def asking(fake: FakeServer):
    def make(*replies: Reply, max_calls: int = 15, **answering: object) -> Asking:
        ready(fake, *replies)
        settings = run_settings(fake.url, **answering)
        budget = QuestionBudget("q1", max_calls, settings.model.max_tokens)
        return Asking(ModelServer(settings.model), budget, settings, load_prompts(), None, lambda seconds: None)

    return make


def test_each_ask_of_a_stage_that_sent_a_call_counts_once_for_its_stage(asking) -> None:
    asked = asking(chat(PLAIN))

    for stage in ("plan", "revise", "revise"):
        assert asked.ask("P", {}, read=read_json, cap=lambda: 100, stage=stage) == {"steps": []}

    assert asked.sent == {"plan": 1, "revise": 2}


def test_an_unusable_reply_and_its_repair_are_one_ask(asking) -> None:
    asked = asking(chat("not json"), chat("still not"))

    assert asked.ask("P", {}, read=read_json, cap=lambda: 100, stage="revise") is None
    assert (asked.budget.calls, asked.sent) == (2, {"revise": 1})


def test_a_transport_retry_inside_one_ask_counts_once(asking) -> None:
    asked = asking(Reply(drop=True), chat(PLAIN))

    assert asked.ask("P", {}, read=read_json, cap=lambda: 100, stage="revise") == {"steps": []}
    assert (asked.budget.calls, asked.sent) == (2, {"revise": 1})


@pytest.mark.parametrize("replies, error", [
    ((Reply({"error": "bad"}, 400),), ServerRequestError),
    ((chat(PLAIN, prompt_eval_count=16_300),), ContextOverflow),
])
def test_a_call_refused_or_over_the_context_after_it_was_sent_counts(asking, replies: tuple, error: type) -> None:
    asked = asking(*replies)

    with pytest.raises(error):
        asked.ask("P", {}, read=read_json, cap=lambda: 100, stage="revise")
    assert (asked.budget.calls, asked.sent) == (1, {"revise": 1})


def test_a_budget_spent_after_a_call_still_counts_its_ask(asking) -> None:
    asked = asking(chat("not json"), max_calls=1)

    with pytest.raises(BudgetExceeded):
        asked.ask("P", {}, read=read_json, cap=lambda: 100, stage="revise")
    assert (asked.budget.calls, asked.sent) == (1, {"revise": 1})


def test_an_ask_that_sent_no_call_does_not_count(asking) -> None:
    no_room = asking(chat(PLAIN))
    assert no_room.ask("P", {}, read=read_json, cap=lambda: None, stage="revise") is None
    assert no_room.sent == {}

    over = asking(chat(PLAIN), max_calls=15)
    with pytest.raises(ContextOverflow):
        over.ask("P" * 100_000, {}, read=read_json, cap=lambda: 100, stage="revise")
    assert (over.budget.calls, over.sent) == (0, {})


def test_an_ask_without_a_stage_is_not_recorded(asking) -> None:
    asked = asking(chat(reply()))

    assert asked.ask("P", {}) is not None and asked.sent == {}


def test_bare_yes_no_on_non_boolean_question_triggers_repair_and_never_leaks(ask) -> None:
    from genai_skopje.sql.multipart import is_yes_no_only_question
    ask = partial(ask, pack_reject_bare_yes_no=True)  # the round 019 check, off by default since round 019b

    repaired = ask(chat(reply("Yes.")), chat(reply("It covers 12.5 hectares.")))
    assert len(repaired.calls) == 2
    assert repaired.outcome.answer == "It covers 12.5 hectares." and repaired.outcome.status == "ok"
    assert repaired.outcome.counters["format_failures"] == ["bare_yes_no"]
    assert repaired.outcome.counters["repairs"] == 1

    exhausted = ask(chat(reply("No")), chat(reply("Не!")))
    assert len(exhausted.calls) == 2
    assert (exhausted.outcome.answer, exhausted.outcome.status) == (UNANSWERED, "unanswered")
    assert exhausted.outcome.counters["format_failures"] == ["bare_yes_no", "bare_yes_no"]

    choice_q = ask(chat(reply("Yes")), chat(reply("Parks got more.")), qtext="Did Parks or Roads get more in 2032?")
    assert choice_q.outcome.counters["format_failures"] == ["bare_yes_no"]
    assert choice_q.outcome.answer == "Parks got more."

    for non_bool in (
        "   ",
        "How large is the meadow park in hectares?",
        "What determines whether a zone qualifies?",
        "Do not round intermediate values.",
        "Does the park exceed 10 ha, and why?",
        "Is the share higher for group A than group B? Give both shares.",
        "Is Park A or Park B larger?",
        "Дали зоната А или зоната Б има повеќе дрвја?",
    ):
        assert is_yes_no_only_question(non_bool) is False
    assert is_yes_no_only_question("Is the park larger than 10 ha?", "Explain the reason.") is False


def test_yes_no_question_accepts_yes_or_no_but_rejects_literal_yes_or_no_echo(ask) -> None:
    from genai_skopje.sql.multipart import is_yes_no_only_question
    ask = partial(ask, pack_reject_bare_yes_no=True)  # the round 019 check, off by default since round 019b

    for bool_q in (
        "Is the meadow park larger than 10 hectares?",
        "Does the meadow park exceed 10 hectares or not?",
        "Determine whether the meadow park exceeds 10 hectares.",
        "Tuesday is a public holiday. Had the park opened, yes or no?",
        "Дали ливадата надминува 10 хектари или не?",
    ):
        assert is_yes_no_only_question(bool_q) is True

    ok_yes = ask(chat(reply("Yes.")), qtext="Is the meadow park larger than 10 hectares?")
    assert len(ok_yes.calls) == 1
    assert ok_yes.outcome.answer == "Yes." and ok_yes.outcome.status == "ok"
    assert ok_yes.outcome.counters["format_failures"] == []

    ok_no = ask(chat(reply("No")), qtext="Determine whether the meadow park exceeds 20 hectares.")
    assert len(ok_no.calls) == 1 and ok_no.outcome.answer == "No"

    for echo in ("Yes or No.", "No or Yes", "Yes/No", "Да или не", "Да/не"):
        echo_rep = ask(
            chat(reply(echo)), chat(reply("Yes.")),
            qtext="Is the meadow park larger than 10 hectares?",
        )
        assert echo_rep.outcome.counters["format_failures"] == ["bare_yes_no"]
        assert echo_rep.outcome.answer == "Yes."

    echo_fail = ask(chat(reply("Yes/No")), chat(reply("No/Yes")), qtext="Is the meadow park larger than 10 hectares?")
    assert (echo_fail.outcome.answer, echo_fail.outcome.status) == (UNANSWERED, "unanswered")


def test_guard_pack_reject_bare_yes_no_off_keeps_previous_loop_behavior(ask) -> None:
    bare = ask(chat(reply("Yes.")), pack_reject_bare_yes_no=False)
    assert len(bare.calls) == 1
    assert bare.outcome.answer == "Yes." and bare.outcome.status == "ok"
    assert bare.outcome.counters["format_failures"] == []

    echo = ask(chat(reply("Yes or No")), pack_reject_bare_yes_no=False)
    assert len(echo.calls) == 1
    assert echo.outcome.answer == "Yes or No" and echo.outcome.status == "ok"


def test_subordinate_whether_in_non_boolean_imperatives_rejects_bare_yes_no(ask) -> None:
    from genai_skopje.sql.multipart import is_yes_no_only_question
    ask = partial(ask, pack_reject_bare_yes_no=True)  # the round 019 check, off by default since round 019b

    for non_bool_imp in (
        "Calculate the total area regardless of whether the parcel is fenced.",
        "Count the stops grouped by whether they have shelter.",
        "Пресметај ја вкупната површина без оглед дали парцелата е јавна.",
    ):
        assert is_yes_no_only_question(non_bool_imp) is False

    for bool_imp in (
        "Please confirm whether the meadow park exceeds 10 hectares.",
        "Утврди дали ливадата надминува 10 хектари.",
        "Whether the meadow park exceeds 10 hectares?",
    ):
        assert is_yes_no_only_question(bool_imp) is True

    repaired = ask(
        chat(reply("Yes.")), chat(reply("12.5 hectares.")),
        qtext="Calculate the total area regardless of whether the parcel is fenced.",
    )
    assert repaired.outcome.counters["format_failures"] == ["bare_yes_no"]
    assert repaired.outcome.answer == "12.5 hectares."


def test_by_default_a_bare_yes_to_a_question_that_is_not_yes_or_no_passes_as_before_round_019(ask) -> None:
    bare = ask(chat(reply("Yes.")))

    assert len(bare.calls) == 1
    assert bare.outcome.answer == "Yes." and bare.outcome.status == "ok"
    assert bare.outcome.counters["format_failures"] == [] and bare.outcome.counters["repairs"] == 0
