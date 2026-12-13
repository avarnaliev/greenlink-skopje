"""The agent of one question (#680 plan, step 8, 20.11.2026): stage 1 only when the catalogues would be cut, the plan
call, the executor, the deterministic answer, and the pack as before whenever the plan cannot give one, all within
the question's budget with room kept for the pack. The model server is the fake one of tests/model; the tools are
fakes; the sources are invented."""

import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType

import pytest

from answerfixtures import chat, folder, packed_for, question, ready, reply, run_settings
from genai_skopje.answering.agent import Trace, answer_with_agent
from genai_skopje.answering.loop import Outcome
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import QuestionBudget, RunLog, check_run_log
from genai_skopje.locators import Cell
from genai_skopje.model.server import ModelServer, ServerUnavailable
from genai_skopje.tools.contract import (Cited, ColumnLabel, LookupResult, OperationResult, RowLabel, SheetBlock,
                                         SheetCatalogue, SourceCatalogue, Subject, ToolError, Value)
from genai_skopje.tools.plan import plan_schema
from genai_skopje.tools.registry import Fitted, Toolset
from genai_skopje.tools.text import catalogue_text
from model.fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture
from packing.packingfixtures import store

ALL = ("SRC_t", "SRC_g", "SRC_w")
_BLOCK = SheetBlock((1,), "", (ColumnLabel("A", ("Item",)), ColumnLabel("B", ("2031",)), ColumnLabel("C", ("2032",))),
                    (RowLabel(2, "Parks"), RowLabel(3, "Roads")))
SPEND = SheetCatalogue("Spend", "Spending by item", 3, (_BLOCK,))
OTHER = SheetCatalogue("Other", "Other spending", 3, (_BLOCK,))
NOTES = SheetCatalogue("Notes", "", 2, ())
CELLS = {("Parks", "2031"): (1250.0, "B2"), ("Parks", "2032"): (1300.0, "C2"), ("Roads", "2031"): (900.0, "B3")}
PLAN = {"values": "stored", "steps": [
    {"id": "a", "do": "cell", "source": "S3", "sheet": "Spend", "row": "Parks", "column": "2032"},
    {"id": "b", "do": "cell", "source": "S3", "sheet": "Spend", "row": "Parks", "column": "2031"},
    {"id": "c", "do": "difference", "args": ["a", "b"]}], "answer": {"format": "number", "steps": ["c"], "decimals": 0}}
PACK_ANSWER = "The park covers 12.5 hectares."
_HASH = re.compile(r"[0-9a-f]{16}")


class Tools:
    """A fake toolset: the workbook's catalogue with `sheets`, a fitter that cuts a workbook of more than two sheets,
    a cell lookup over CELLS and a difference; every call recorded."""

    def __init__(self, sheets: tuple = (SPEND, OTHER, NOTES), kind: str = "workbook") -> None:
        self.sheets, self.kind = sheets, kind
        self.provided: list[str] = []
        self.fitted: list[tuple[str, ...]] = []
        self.difference_value: float | None = None
        # The kind of error of a cell not in CELLS, with the rows of the sheet as its closest labels (#681).
        self.missing = "unknown_row"
        self.closest = ("Parks", "Roads")

    def catalogue(self, source, alias: str) -> SourceCatalogue:
        self.provided.append(source.source_id)
        if self.kind != "workbook":
            return SourceCatalogue(alias, source.source_id, source.original_file, self.kind)
        return SourceCatalogue(alias, source.source_id, source.original_file, "workbook", sheets=self.sheets,
                               notes_sheet="Notes" if NOTES in self.sheets else None)

    def fit(self, catalogues, settings) -> tuple:
        self.fitted.append(tuple(sheet.name for catalogue in catalogues for sheet in catalogue.sheets))
        return tuple(Fitted(catalogue, 100, int(len(catalogue.sheets) > 2)) for catalogue in catalogues)

    def cell(self, step, catalogue, values):
        found = CELLS.get((step.row, step.column))
        if found is None:
            return ToolError(self.missing, 1, "row", step.row, self.closest)
        number, place = found
        cited = Cited("SRC_w", Cell("Spend", place), f"{step.row} {step.column}: {number:g}")
        return LookupResult(step.id, (Value("number", number, f"{number:g}", "", Subject("SRC_w", "Spend", "",
                                                                                          step.row), cited),))

    def difference(self, step, operands, values):
        new, old = (operand.values[0] for operand in operands)
        value = new.stored - old.stored if self.difference_value is None else self.difference_value
        return OperationResult(step.id, "difference", value, "number", "", (new.cited, old.cited))

    def toolset(self, *, lookups: tuple = ("cell",), operations: tuple = ("difference",), catalogue: bool = True):
        return Toolset(self.catalogue if catalogue else None, self.fit if catalogue else None,
                       MappingProxyType({name: getattr(self, name) for name in lookups}),
                       MappingProxyType({name: getattr(self, name) for name in operations}))


@dataclass
class Asked:
    outcome: Outcome
    budget: QuestionBudget
    fake: FakeServer
    start: int

    @property
    def bodies(self) -> list[dict]:
        return self.fake.bodies("/api/chat")[self.start:]

    def system(self, call: int) -> str:
        return self.bodies[call]["messages"][0]["content"]

    def user(self, call: int) -> str:
        return self.bodies[call]["messages"][1]["content"]

    @property
    def counters(self) -> dict:
        return self.outcome.counters


@pytest.fixture
def ask(tmp_path: Path, fake: FakeServer):
    data, sources = folder(tmp_path)

    def run(*replies: Reply, tools: Tools | None = None, toolset: Toolset | None = None,
            source_ids: tuple[str, ...] = ALL, budget: QuestionBudget | None = None, log: RunLog | None = None,
            trace: Trace | None = None, model: dict | None = None, **answering: object) -> Asked:
        ready(fake, *replies)
        start = len(fake.bodies("/api/chat"))
        settings = run_settings(fake.url, model, **({"agent": True} | answering))
        q = question(source_ids)
        budget = budget or QuestionBudget(q.id, settings.max_calls, settings.model.max_tokens)
        toolset = toolset if toolset is not None else (tools or Tools()).toolset()
        with store(data) as opened:
            packed, found = packed_for(q, data, sources, opened, settings)
            outcome = answer_with_agent(q, packed, found, store=opened, toolset=toolset, sources=sources,
                                        server=ModelServer(settings.model), budget=budget, settings=settings,
                                        prompts=load_prompts(), log=log, trace=trace, sleep=lambda seconds: None)
        return Asked(outcome, budget, fake, start)

    run.settings = lambda **answering: run_settings(fake.url, **({"agent": True} | answering))
    return run


def plan_reply(data: dict = PLAN, **extra: object) -> Reply:
    return chat(json.dumps(data), **extra)


def pick_reply(*picks: str) -> Reply:
    return chat(json.dumps({"pick": list(picks)}))


# The pack as before.

def test_a_question_without_a_workbook_or_table_goes_to_the_pack_as_before(ask) -> None:
    tools = Tools()

    asked = ask(chat(reply(PACK_ANSWER)), tools=tools, source_ids=("SRC_t", "SRC_g"))

    assert (asked.outcome.answer, asked.outcome.status, len(asked.bodies)) == (PACK_ANSWER, "ok", 1)
    assert asked.system(0) == load_prompts().fill("system") and tools.provided == []
    assert (asked.counters["route"], asked.counters["agent_stop"]) == (["pack"], ["no_structured"])
    assert set(asked.outcome.hashes) == {"pack"} and _HASH.fullmatch(asked.outcome.hashes["pack"])


@pytest.mark.parametrize("make, stop", [
    (lambda tools: tools.toolset(catalogue=False), "no_catalogue"),
    (lambda tools: replace(tools.toolset(), fit=None), "no_catalogue"),
])
def test_without_a_catalogue_or_a_fitter_the_question_goes_to_the_pack(ask, make, stop: str) -> None:
    tools = Tools()

    asked = ask(chat(reply(PACK_ANSWER)), toolset=make(tools))

    assert (asked.outcome.answer, len(asked.bodies), asked.counters["route"]) == (PACK_ANSWER, 1, ["pack"])
    assert asked.counters["agent_stop"] == [stop] and tools.provided == []


def test_a_workbook_whose_catalogue_is_no_workbook_goes_to_the_pack(ask) -> None:
    tools = Tools(kind="text")

    asked = ask(chat(reply(PACK_ANSWER)), tools=tools)

    assert tools.provided == ["SRC_w"] and asked.counters["agent_stop"] == ["no_structured"]
    assert asked.outcome.answer == PACK_ANSWER


def test_a_catalogue_that_fails_sends_the_question_to_the_pack(ask) -> None:
    def broken(source, alias):
        raise OSError("a broken catalogue")

    asked = ask(chat(reply(PACK_ANSWER)), toolset=replace(Tools().toolset(), catalogue=broken))

    assert (asked.counters["route"], asked.counters["agent_stop"]) == (["pack"], ["catalogue_crash"])
    assert asked.outcome.answer == PACK_ANSWER


# The plan call, the executor and the answer.

def test_a_plan_on_catalogues_that_fit_is_one_call_and_its_answer_comes_from_the_tools(ask, tmp_path: Path) -> None:
    tools = Tools(sheets=(SPEND, NOTES))
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p")

    asked = ask(plan_reply(eval_count=60), tools=tools, log=log)

    outcome, settings = asked.outcome, ask.settings()
    assert (outcome.answer, outcome.status) == ("50", "ok")
    assert outcome.evidence == ("SRC_w | budget.xlsx, sheet Spend, cell C2 | Parks 2032: 1300",
                                "SRC_w | budget.xlsx, sheet Spend, cell B2 | Parks 2031: 1250")
    body = asked.bodies[0]
    assert len(asked.bodies) == 1 and asked.system(0) == load_prompts().fill("agent_system")
    assert body["format"] == plan_schema(settings.tools)
    assert (body["options"]["num_predict"], body["think"]) == (1024, False)
    catalogue = SourceCatalogue("S3", "SRC_w", "budget.xlsx", "workbook", sheets=(SPEND, NOTES), notes_sheet="Notes")
    assert catalogue_text(catalogue) in asked.user(0) and "12.5 hectares" not in asked.user(0)
    assert tools.fitted == [("Spend", "Notes")]
    assert [line.get("stage") for line in log.entries()[1:]] == ["plan", "plan"]
    counters = asked.counters
    assert (counters["route"], counters["agent_calls"], counters["agent_tokens"], counters["picked"]) == (
        ["agent"], 1, 60, 0)
    assert (counters["catalogue_tokens"], counters["catalogue_cut"], counters["agent_fallback"]) == (100, 0, 0)
    assert (counters["plan_errors"], counters["exec"], counters["agent_stop"], counters["citations"]) == (
        [], [], [], 2)
    assert set(outcome.hashes) == {"pack", "catalogue", "plan"}
    assert all(_HASH.fullmatch(value) for value in outcome.hashes.values())


def test_catalogues_that_would_be_cut_are_picked_from_first_and_the_plan_sees_the_picked_sheets(ask) -> None:
    tools = Tools()

    asked = ask(pick_reply("S3 · Spend"), plan_reply(), tools=tools)

    assert asked.outcome.answer == "50" and len(asked.bodies) == 2
    select, plan = asked.bodies
    assert select["format"]["properties"]["pick"]["items"]["enum"] == ["S3 · Spend", "S3 · Other"]
    assert select["format"]["properties"]["pick"]["maxItems"] == 3
    assert (select["options"]["num_predict"], select["think"]) == (200, False)
    assert "- S3 · Spend: Spending by item (3 rows)" in asked.user(0) and "at most 3" in asked.user(0)
    assert tools.fitted == [("Spend", "Other", "Notes"), ("Spend", "Notes")]
    assert "sheet Spend" in asked.user(1) and "sheet Other" not in asked.user(1)
    assert (asked.counters["picked"], asked.counters["agent_calls"]) == (1, 2)
    assert set(asked.outcome.hashes) == {"pack", "listing", "catalogue", "plan"}


def test_picks_that_cannot_be_used_leave_the_first_fit_for_the_plan(ask) -> None:
    tools = Tools()

    asked = ask(chat("no picks"), chat("still none"), plan_reply(), tools=tools)

    assert asked.outcome.answer == "50" and len(asked.bodies) == 3
    assert tools.fitted == [("Spend", "Other", "Notes")] and "sheet Other" in asked.user(2)
    assert (asked.counters["agent_stop"], asked.counters["agent_failures"], asked.counters["agent_repairs"]) == (
        ["no_pick"], ["not_json", "not_json"], 1)


def test_a_reply_with_no_listed_pick_is_no_pick(ask) -> None:
    asked = ask(pick_reply("S9"), plan_reply())

    assert asked.counters["agent_stop"] == ["no_pick"] and asked.outcome.answer == "50"


def test_the_plan_call_thinks_when_the_setting_says_so(ask) -> None:
    asked = ask(pick_reply("S3 · Spend"), plan_reply(), plan_think=True)

    assert [body["think"] for body in asked.bodies] == [False, True]


# B4 (#681, 20.11.2026): thinking on the plan call, within its own cap; stage 1 never thinks.

def test_a_thinking_plan_call_has_its_own_cap_and_the_pick_never_thinks(ask) -> None:
    asked = ask(pick_reply("S3 · Spend"), plan_reply(eval_count=2500), plan_think=True, plan_think_max_tokens=2600,
                model={"think": True})

    assert [(body["think"], body["options"]["num_predict"]) for body in asked.bodies] == [(False, 200), (True, 2600)]
    # The thinking tokens are generated tokens of the question.
    assert asked.outcome.answer == "50" and asked.counters["agent_tokens"] == 20 + 2500


def test_without_thinking_the_plan_call_keeps_plan_max_tokens(ask) -> None:
    asked = ask(plan_reply(), tools=Tools(sheets=(SPEND, NOTES)), plan_think=False, plan_think_max_tokens=2600)

    assert (asked.bodies[0]["think"], asked.bodies[0]["options"]["num_predict"]) == (False, 1024)


def test_thinking_that_spends_the_budget_ends_in_the_pack_within_the_limits(ask, tmp_path: Path) -> None:
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p")
    cut = chat("never JSON", eval_count=4000, done_reason="length")

    # With sql_think_length_fallback=False both cut thinking calls keep plan_think_max_tokens (4000) and still leave room for pack.
    asked = ask(cut, cut, chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)), log=log, plan_think=True,
                plan_think_max_tokens=4000, sql_think_length_fallback=False)
    log.answer(asked.budget, status=asked.outcome.status, counters={})

    assert [body["options"]["num_predict"] for body in asked.bodies[:2]] == [4000, 4000]
    assert asked.outcome.answer == PACK_ANSWER and asked.counters["agent_tokens"] == 8000
    assert asked.budget.tokens <= 12_000 and check_run_log(log.path) == []


# B4 (#681, 20.11.2026): a plan with errors goes back to the model with the errors and their closest labels.

def wrong(**step: object) -> dict:
    """PLAN with its first step changed."""
    data = json.loads(json.dumps(PLAN))
    data["steps"][0].update(step)
    return data


def test_a_plan_with_an_unknown_sheet_is_revised_with_its_closest_labels(ask) -> None:
    misspelt = wrong(sheet="Spnd")

    asked = ask(pick_reply("S3 · Spend"), plan_reply(misspelt), plan_reply())

    assert (asked.outcome.answer, len(asked.bodies), asked.counters["agent_calls"]) == ("50", 3, 3)
    revision = asked.user(2)
    # The catalogues the plan call showed, the plan as the model wrote it, and the error with its closest labels.
    shown = asked.user(1).split("Catalogues of the sources:\n")[1].split("\n\nWrite a plan")[0]
    assert "sheet Spend" in shown and shown in revision
    assert json.dumps(misspelt, ensure_ascii=False) in revision
    assert "step 1, sheet: unknown_sheet 'Spnd'; closest: 'Spend'" in revision
    assert (asked.bodies[2]["format"], asked.system(2)) == (plan_schema(ask.settings().tools),
                                                            load_prompts().fill("agent_system"))
    assert (asked.counters["plan_errors"], asked.counters["agent_fallback"]) == (["unknown_sheet_at_1"], 0)


def test_a_revision_thinks_as_the_plan_call_does(ask) -> None:
    asked = ask(plan_reply(wrong(sheet="Spnd")), plan_reply(), tools=Tools(sheets=(SPEND, NOTES)), plan_think=True,
                plan_think_max_tokens=2600)

    assert [(body["think"], body["options"]["num_predict"]) for body in asked.bodies] == [(True, 2600), (True, 2600)]
    assert asked.outcome.answer == "50"


def test_when_the_revisions_run_out_the_pack_answers_with_the_codes_of_every_round(ask) -> None:
    asked = ask(plan_reply(wrong(sheet="Spnd")), plan_reply(wrong(sheet="Spen")), plan_reply(wrong(sheet="Sp")),
                chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)))

    assert (asked.outcome.answer, len(asked.bodies), asked.counters["agent_calls"]) == (PACK_ANSWER, 4, 3)
    assert asked.counters["plan_errors"] == ["unknown_sheet_at_1"] * 3
    assert "unknown_sheet 'Spen'" in asked.user(2) and asked.system(3) == load_prompts().fill("system")


def test_without_room_for_a_revision_the_pack_still_answers_within_the_limits(ask) -> None:
    # 4 calls, 3 kept for the pack: the plan may go, its revision may not.
    asked = ask(plan_reply(wrong(sheet="Spnd")), chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)),
                max_calls_per_question=4)

    assert (asked.outcome.answer, len(asked.bodies), asked.budget.calls) == (PACK_ANSWER, 2, 2)
    assert (asked.counters["agent_stop"], asked.counters["agent_calls"]) == (["no_room"], 1)
    # Review round 1 (#681, 20.11.2026): a revision that never reached the model is not counted.
    assert asked.counters["agent_revisions"] == 0


def test_a_revision_prompt_over_the_context_is_not_counted_and_the_pack_answers(ask) -> None:
    # Review round 1 (#681, 20.11.2026): the previous plan alone is too long for the revision prompt.
    long = wrong(sheet="Spnd" + "x" * 60_000)

    asked = ask(plan_reply(long), chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)))

    assert (asked.outcome.answer, len(asked.bodies)) == (PACK_ANSWER, 2)
    assert (asked.counters["agent_stop"], asked.counters["agent_revisions"]) == (["context_overflow"], 0)


def test_a_revision_sent_but_unusable_is_counted(ask) -> None:
    asked = ask(plan_reply(wrong(sheet="Spnd")), chat("not a plan"), chat("still not"), chat(reply(PACK_ANSWER)),
                tools=Tools(sheets=(SPEND, NOTES)))

    assert (asked.outcome.answer, asked.counters["agent_revisions"]) == (PACK_ANSWER, 1)
    # Two calls, the revision and its repair, are one revision.
    assert asked.counters["agent_calls"] == 3


@pytest.mark.parametrize("refused, stop", [
    (Reply({"error": "bad format"}, 400), "request_error"),
    (chat(json.dumps(PLAN), prompt_eval_count=16_000), "context_overflow"),
])
def test_a_revision_the_server_refuses_after_it_was_sent_is_counted(ask, refused: Reply, stop: str) -> None:
    # Review round 2 (#681, 20.11.2026): the call went out, so the revision counts, however it ended.
    asked = ask(plan_reply(wrong(sheet="Spnd")), refused, chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)))

    assert (asked.outcome.answer, asked.counters["agent_stop"]) == (PACK_ANSWER, [stop])
    assert (asked.counters["agent_calls"], asked.counters["agent_revisions"]) == (2, 1)


def test_a_revision_that_is_no_json_is_repaired_once_then_the_pack_answers(ask) -> None:
    asked = ask(plan_reply(wrong(sheet="Spnd")), chat("not a plan"), chat("still not"), chat(reply(PACK_ANSWER)),
                tools=Tools(sheets=(SPEND, NOTES)))

    assert (asked.outcome.answer, len(asked.bodies)) == (PACK_ANSWER, 4)
    assert "unknown_sheet 'Spnd'" in asked.user(2) and asked.user(2).startswith(asked.user(1))
    assert (asked.counters["agent_failures"], asked.counters["agent_repairs"], asked.counters["agent_stop"]) == (
        ["not_json", "not_json"], 1, ["no_plan"])


# B4 (#681, 20.11.2026): a step whose tool gives an error goes back to the model the same way.

@pytest.mark.parametrize("kind", ["unknown_row", "empty", "ambiguous"])
def test_a_tool_error_of_a_step_is_revised_with_its_closest_labels(ask, kind: str) -> None:
    tools = Tools(sheets=(SPEND, NOTES))
    tools.missing = kind
    misspelt = wrong(row="Prks")

    asked = ask(plan_reply(misspelt), plan_reply(), tools=tools)

    assert (asked.outcome.answer, len(asked.bodies), asked.counters["agent_fallback"]) == ("50", 2, 0)
    assert f"step 1, row: {kind} 'Prks'; closest: 'Parks', 'Roads'" in asked.user(1)
    assert json.dumps(misspelt, ensure_ascii=False) in asked.user(1)
    assert (asked.counters["plan_errors"], asked.counters["exec"]) == ([], [f"{kind}_at_1"])
    assert asked.outcome.evidence[0].startswith("SRC_w | budget.xlsx, sheet Spend, cell C2")


def _crash(step, catalogue, values):
    raise KeyError("a bug in a tool")


@pytest.mark.parametrize("toolset, code", [
    (lambda tools: tools.toolset(operations=()), "not_available_at_3"),
    (lambda tools: replace(tools.toolset(), lookups=MappingProxyType({"cell": _crash})), "tool_crash_at_1"),
])
def test_a_crashed_or_unavailable_tool_goes_to_the_pack_without_a_revision(ask, toolset, code: str) -> None:
    asked = ask(plan_reply(), chat(reply(PACK_ANSWER)), toolset=toolset(Tools(sheets=(SPEND, NOTES))))

    assert (asked.outcome.answer, len(asked.bodies), asked.counters["exec"]) == (PACK_ANSWER, 2, [code])


def test_a_plan_error_and_then_a_tool_error_share_the_revisions(ask) -> None:
    asked = ask(plan_reply(wrong(sheet="Spnd")), plan_reply(wrong(row="Prks")), plan_reply(wrong(row="Pks")),
                chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)))

    assert (asked.outcome.answer, len(asked.bodies), asked.counters["agent_calls"]) == (PACK_ANSWER, 4, 3)
    assert (asked.counters["plan_errors"], asked.counters["exec"]) == (["unknown_sheet_at_1"],
                                                                       ["unknown_row_at_1", "unknown_row_at_1"])
    assert "unknown_row 'Prks'" in asked.user(2)


# Back to the pack.

def test_a_plan_with_errors_goes_back_to_the_pack_and_logs_their_codes(ask) -> None:
    wrong = json.loads(json.dumps(PLAN))
    wrong["steps"][0]["sheet"] = "Spent"

    # Without revisions, as B3 did (#681, 20.11.2026).
    asked = ask(plan_reply(wrong), chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)), plan_revisions=0)

    assert (asked.outcome.answer, len(asked.bodies)) == (PACK_ANSWER, 2)
    assert asked.system(1) == load_prompts().fill("system")
    counters = asked.counters
    assert (counters["route"], counters["plan_errors"], counters["agent_fallback"]) == (
        ["agent"], ["unknown_sheet_at_1"], 1)
    assert counters["agent_calls"] == 1
    assert {"pack", "catalogue", "plan"} <= set(asked.outcome.hashes)


def test_a_plan_reply_that_cannot_be_used_goes_back_to_the_pack(ask) -> None:
    asked = ask(chat("not a plan"), chat("[1]"), chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)))

    assert (asked.outcome.answer, len(asked.bodies)) == (PACK_ANSWER, 3)
    assert (asked.counters["agent_failures"], asked.counters["agent_stop"]) == (["not_json", "not_object"],
                                                                                ["no_plan"])
    assert "plan" not in asked.outcome.hashes


@pytest.mark.parametrize("toolset, code", [
    (lambda tools: tools.toolset(operations=()), "not_available_at_3"),
    (lambda tools: tools.toolset(lookups=()), "not_available_at_1"),
])
def test_a_plan_no_tool_can_run_goes_back_to_the_pack(ask, toolset, code: str) -> None:
    tools = Tools(sheets=(SPEND, NOTES))

    asked = ask(plan_reply(), chat(reply(PACK_ANSWER)), toolset=toolset(tools))

    assert asked.outcome.answer == PACK_ANSWER and code in asked.counters["exec"]
    assert asked.counters["agent_fallback"] == 1


def test_a_failed_lookup_goes_back_to_the_pack(ask) -> None:
    wrong = json.loads(json.dumps(PLAN))
    wrong["steps"][0]["row"] = "Lakes"

    # Without revisions, as B3 did (#681, 20.11.2026).
    asked = ask(plan_reply(wrong), chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)), plan_revisions=0)

    assert (asked.outcome.answer, asked.counters["exec"]) == (PACK_ANSWER, ["unknown_row_at_1"])


def test_a_result_that_gives_no_answer_goes_back_to_the_pack(ask) -> None:
    tools = Tools(sheets=(SPEND, NOTES))
    tools.difference_value = float("inf")

    asked = ask(plan_reply(), chat(reply(PACK_ANSWER)), tools=tools)

    assert (asked.outcome.answer, asked.counters["agent_stop"]) == (PACK_ANSWER, ["empty_answer"])


# The budget.

def test_the_agent_leaves_the_calls_the_pack_needs(ask) -> None:
    # 4 calls, 3 kept for the pack: the pick may go, the plan may not.
    asked = ask(pick_reply("S3 · Spend"), chat(reply(PACK_ANSWER)), max_calls_per_question=4)

    assert (asked.outcome.answer, len(asked.bodies)) == (PACK_ANSWER, 2)
    assert asked.counters["agent_stop"] == ["no_room"] and asked.counters["agent_calls"] == 1


@pytest.mark.parametrize("reserve, sent", [(11_000, [1000]), (11_872, [128]), (11_873, [])])
def test_the_plan_call_leaves_the_tokens_the_pack_needs(ask, reserve: int, sent: list[int]) -> None:
    asked = ask(plan_reply(), chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)),
                fallback_reserve_tokens=reserve)

    planned = [body["options"]["num_predict"] for body in asked.bodies if "steps" in json.dumps(body["format"])]
    assert planned == sent
    assert asked.counters["agent_stop"] == ([] if sent else ["no_room"])


def test_a_plan_prompt_over_the_context_goes_back_to_the_pack(ask) -> None:
    rows = tuple(RowLabel(number, f"Row label number {number} of a very long sheet") for number in range(4000))
    big = SheetCatalogue("Spend", "", 4000, (replace(_BLOCK, rows=rows),))

    asked = ask(chat(reply(PACK_ANSWER)), tools=Tools(sheets=(big, NOTES)))

    assert (asked.outcome.answer, len(asked.bodies)) == (PACK_ANSWER, 1)
    assert asked.counters["agent_stop"] == ["context_overflow"]


def test_a_refused_plan_request_goes_back_to_the_pack(ask) -> None:
    asked = ask(Reply({"error": "bad format"}, 400), chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)))

    assert asked.outcome.answer == PACK_ANSWER and asked.counters["agent_stop"] == ["request_error"]


def test_an_unavailable_server_is_left_to_the_run(ask) -> None:
    with pytest.raises(ServerUnavailable):
        ask(Reply({"error": "down"}, 503), tools=Tools(sheets=(SPEND, NOTES)))


def test_whatever_the_model_replies_a_question_stays_within_its_calls_and_tokens(ask, tmp_path: Path) -> None:
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p")
    endless = Reply(chat_body("never JSON", eval_count=None, done_reason="length"))

    asked = ask(endless, log=log, max_calls_per_question=15, fallback_reserve_calls=0, fallback_reserve_tokens=0,
                plan_max_tokens=12_000, format_retries=5)
    log.answer(asked.budget, status=asked.outcome.status, counters={})

    assert asked.budget.calls <= 15 and asked.budget.tokens <= 12_000
    assert check_run_log(log.path) == []


# The trace of dev and Train runs.

def test_the_trace_keeps_the_picks_the_plan_and_the_cited_places(ask, tmp_path: Path) -> None:
    trace = Trace(tmp_path / "trace.jsonl")

    ask(pick_reply("S3 · Spend"), plan_reply(), trace=trace)
    ask(chat(reply(PACK_ANSWER)), trace=trace, source_ids=("SRC_t",))

    records = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert records == [{"id": "q1", "route": "agent", "picks": ["S3 · Spend"], "plans": [PLAN], "codes": [],
                        "cited": ["SRC_w | sheet Spend, cell C2", "SRC_w | sheet Spend, cell B2"]}]


def test_two_revisions_are_counted_and_traced_with_codes_only(ask, tmp_path: Path) -> None:
    # B4 (#681, 20.11.2026): the errors' text and closest labels reach the model only, never the log or the trace.
    log, trace = RunLog(tmp_path / "run.jsonl"), Trace(tmp_path / "trace.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p")
    tools = Tools(sheets=(SPEND, NOTES))
    tools.closest = ("Secret Park",)
    first, second = wrong(sheet="Spnd"), wrong(row="Prks")

    asked = ask(plan_reply(first), plan_reply(second), plan_reply(), tools=tools, log=log, trace=trace)
    log.answer(asked.budget, status=asked.outcome.status, counters=asked.counters, hashes=asked.outcome.hashes)

    assert asked.outcome.answer == "50" and "closest: 'Secret Park'" in asked.user(2)
    counters = asked.counters
    assert (counters["agent_revisions"], counters["agent_calls"], counters["agent_fallback"]) == (2, 3, 0)
    assert (counters["plan_errors"], counters["exec"]) == (["unknown_sheet_at_1"], ["unknown_row_at_1"])
    assert check_run_log(log.path) == []
    record = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8"))
    assert record["plans"] == [first, second, PLAN]
    assert record["codes"] == ["unknown_sheet_at_1", "unknown_row_at_1"]
    for text in (log.path.read_text(encoding="utf-8"), json.dumps(record, ensure_ascii=False)):
        assert "Secret Park" not in text and "closest" not in text and "Spending by item" not in text
    assert "Prks" not in log.path.read_text(encoding="utf-8")


def test_without_a_revision_the_count_is_0(ask) -> None:
    asked = ask(plan_reply(), tools=Tools(sheets=(SPEND, NOTES)))

    assert asked.counters["agent_revisions"] == 0


def test_the_trace_keeps_the_codes_of_every_round_in_the_order_they_happened(ask, tmp_path: Path) -> None:
    # Review round 1 (#681, 20.11.2026): a tool error in round 1, a plan error in round 2, then an answer.
    trace = Trace(tmp_path / "trace.jsonl")

    asked = ask(plan_reply(wrong(row="Prks")), plan_reply(wrong(sheet="Spnd")), plan_reply(),
                tools=Tools(sheets=(SPEND, NOTES)), trace=trace)

    assert asked.outcome.answer == "50"
    assert (asked.counters["plan_errors"], asked.counters["exec"]) == (["unknown_sheet_at_1"], ["unknown_row_at_1"])
    record = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8"))
    assert record["codes"] == ["unknown_row_at_1", "unknown_sheet_at_1"]


def test_when_not_even_the_pick_may_go_only_no_room_is_logged(ask) -> None:
    # 3 calls, all 3 kept for the pack.
    asked = ask(chat(reply(PACK_ANSWER)), max_calls_per_question=3)

    assert (asked.outcome.answer, len(asked.bodies)) == (PACK_ANSWER, 1)
    assert (asked.counters["agent_stop"], asked.counters["agent_calls"]) == (["no_room"], 0)


# Review round 1 (20.11.2026): any failure of the agent's part costs its question the agent, never the run.

def test_a_fitter_that_raises_sends_the_question_to_the_pack_as_an_agent_crash(ask, tmp_path: Path) -> None:
    def broken(catalogues, settings):
        raise ValueError("a broken fitter with a label of a source")
    trace = Trace(tmp_path / "trace.jsonl")

    asked = ask(chat(reply(PACK_ANSWER)), toolset=replace(Tools().toolset(), fit=broken), trace=trace)

    assert (asked.outcome.answer, len(asked.bodies)) == (PACK_ANSWER, 1)
    assert (asked.counters["route"], asked.counters["agent_stop"], asked.counters["agent_fallback"]) == (
        ["agent"], ["agent_crash"], 1)
    record = json.loads((tmp_path / "trace.jsonl").read_text(encoding="utf-8"))
    assert record["codes"] == ["agent_crash"] and "label of a source" not in json.dumps(record)


def test_a_render_that_raises_sends_the_question_to_the_pack_with_the_same_budget(ask, monkeypatch) -> None:
    import genai_skopje.answering.agent as agent_module

    def broken(*args, **kwargs):
        raise ArithmeticError("a broken answer")

    monkeypatch.setattr(agent_module, "render", broken)

    asked = ask(plan_reply(eval_count=60), chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)))

    assert (asked.outcome.answer, len(asked.bodies), asked.counters["agent_stop"]) == (PACK_ANSWER, 2,
                                                                                     ["agent_crash"])
    assert (asked.counters["agent_calls"], asked.budget.calls) == (1, 2)


def test_an_unavailable_server_on_the_plan_call_is_no_agent_crash(ask) -> None:
    # The server down for the plan call and its retry, up again for the pack: the run decides, never the pack.
    down = Reply({"error": "down"}, 503)

    with pytest.raises(ServerUnavailable):
        ask(down, down, chat(reply(PACK_ANSWER)), tools=Tools(sheets=(SPEND, NOTES)))


def test_r010b_plan_think_length_retries_without_thinking_and_plan_cap(ask, tmp_path: Path) -> None:
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d", runtime_version="v", settings_hash="s", prompt_hashes={}, commit="c", gpu="g",
            platform="p")
    cut = chat("cut thinking", eval_count=3072, done_reason="length")

    asked = ask(cut, plan_reply(eval_count=60), tools=Tools(sheets=(SPEND, NOTES)), log=log, plan_think=True,
                plan_think_max_tokens=3072)
    log.answer(asked.budget, status=asked.outcome.status, counters=asked.counters, hashes=asked.outcome.hashes)

    assert [(b["think"], b["options"]["num_predict"]) for b in asked.bodies] == [(True, 3072), (False, 1024)]
    assert [line.get("stage") for line in log.entries()[1:-1]] == ["plan", "plan", "plan_nothink", "plan_nothink"]
    assert asked.outcome.answer == "50"
    assert asked.counters["think_length_fallbacks"] == 1
    assert check_run_log(log.path) == []
