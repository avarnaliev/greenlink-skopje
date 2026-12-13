"""The generic part of the families of facts (30.11.2026): the sheet, the answer call, the evidence lines, the fallback,
the trace and the counters, end to end through run_questions with a fake provider that returns two facts. The model is
the fake server; the sources are the invented ones of the answering tests."""

import io
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from answering.answerfixtures import chat, folder, question as make_question, ready, reply, run_settings
from genai_skopje.answering.config import PROVIDER_PREFIXES, families_on
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, read_predictions, run_questions
from genai_skopje.budget import QuestionBudget, settings_hash
from genai_skopje.dataset import Source
from genai_skopje.families import answer as answer_module
from genai_skopje.families.answer import attempt_family, evidence_lines
from genai_skopje.families.provider import NotRecognized
from genai_skopje.families.sheet import build_sheet
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.model.server import ModelServer, ServerUnavailable
from genai_skopje.packing import pack
from genai_skopje.retrieval import retrieve
from genai_skopje.retrieval.store import IndexStore
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

FACTS = [Fact("date", "trips on the day", 12, "count", (RowRef("notes", 1), RowRef("notes", 3))),
         Fact("trip", "first time of the trip", "25:10:00", "time", (RowRef("notes"),))]
SOURCE = Source("S1", "sources/f.txt", "t", "f.txt", "p", "l", 1, "0" * 64)


class FakeRecognized:
    notes = "Times past 24:00:00 are on the next day."

    def __init__(self, sources, facts, asked=None) -> None:
        self.sources, self._facts, self.asked = sources, facts, asked

    def facts(self, ask):
        if self.asked is not None:
            self.asked.append(ask("You pick.", "Pick a value.", {"type": "object"}, 200))
        return list(self._facts)

    def locate(self, ref):
        return self.sources["SRC_t"], f"line {ref.row}" if ref.row is not None else "line 1"


class FakeProvider:
    name = "fake"

    def __init__(self, facts=FACTS, asked=None, error: Exception | None = None, recognized: bool = True) -> None:
        self.facts, self.asked, self.error, self.recognized, self.seen = facts, asked, error, recognized, []

    def enabled(self, settings) -> bool:
        return settings.family_gtfs

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        self.seen.append(question.id)
        if self.error is not None:
            raise self.error
        return FakeRecognized(sources, self.facts, self.asked) if self.recognized else None


@pytest.fixture
def setup(tmp_path: Path, fake: FakeServer, monkeypatch: pytest.MonkeyPatch):
    data, sources = folder(tmp_path)
    out_dir = tmp_path / "out"

    def run(provider, *replies, **answering: object):
        ready(fake, *replies)
        monkeypatch.setattr(answer_module, "default_providers", lambda: (provider,))
        settings = run_settings(fake.url, **({"family_gtfs": True} | answering))
        inputs = RunInputs(data, None, sources, settings, load_prompts(), "c" * 40, "gpu", "p",
                           out_dir / "trace.jsonl")
        out = io.StringIO()
        code = run_questions([make_question()], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
                             out_dir / "predictions.json", out, sleep=lambda seconds: None)
        assert code == 0, out.getvalue()
        log = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
        trace_file = out_dir / "trace.jsonl"
        trace = ([json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
                 if trace_file.exists() else [])
        return read_predictions(out_dir / "predictions.json")["q1"], next(e for e in log if e["type"] == "answer"), trace

    run.fake = fake
    return run


def family_reply(answer: str = "There are 12 trips, the first at 25:10:00.", facts=("F1", "F2")) -> str:
    return json.dumps({"answer": answer, "facts": list(facts)})


# The sheet.

def test_the_sheet_labels_facts_in_order_and_cuts_at_its_limit() -> None:
    sheet = build_sheet(FACTS, 10_000)
    assert sheet.labels() == ("F1", "F2") and sheet.omitted == 0
    assert sheet.lines[0] == "F1 [date] trips on the day: 12 count"
    cut = build_sheet(FACTS, len(sheet.lines[0]) + 5)
    assert cut.labels() == ("F1",) and cut.omitted == 1


def test_the_first_fact_stays_even_when_it_alone_is_over_the_limit() -> None:
    sheet = build_sheet(FACTS, 3)
    assert sheet.labels() == ("F1",) and sheet.omitted == 1 and build_sheet([], 3).facts == ()


def test_labels_cited_by_the_model_are_read_loosely_and_only_when_in_the_sheet() -> None:
    sheet = build_sheet(FACTS, 10_000)
    assert sheet.indexes(["f2", "[F1]", "F9", "x", 3, "F2"]) == [1, 0]


# The answer, the evidence, the counters and the trace.

def test_the_answer_comes_from_one_call_and_the_evidence_from_the_cited_facts(setup) -> None:
    answer, line, trace = setup(FakeProvider(), chat(family_reply(facts=("F1",))))

    assert answer.text == "There are 12 trips, the first at 25:10:00."
    assert list(answer.evidence) == ["SRC_t | notes.txt, line 1 | trips on the day: 12 count",
                                     "SRC_t | notes.txt, line 3 | trips on the day: 12 count"]
    assert line["calls"] == 1 and line["status"] == "ok"
    counters = line["counters"]
    assert (counters["family_route"], counters["family_calls"], counters["family_tokens"]) == (1, 1, 20)
    assert counters["family_name"] == ["fake"] and counters["family_facts"] == 2 and counters["family_cited"] == 1
    assert "family_fallback" not in counters and set(line["hashes"]) == {"fake_sheet"}
    assert trace == [{"id": "q1", "family": "fake", "route": "fake", "reason": "ok", "facts": ["F1", "F2"],
                      "cited": ["F1"], "omitted": 0, "calls": 1, "tokens": 20}]


def test_the_prompt_holds_the_question_the_guide_the_notes_and_the_labelled_facts(setup) -> None:
    setup(FakeProvider(), chat(family_reply()))
    body = setup.fake.bodies("/api/chat")[0]
    system, user = body["messages"][0]["content"], body["messages"][1]["content"]
    assert system == load_prompts().fill("family_answer_system") and "GTFS" not in system
    assert "How large is the meadow park in hectares?" in user
    assert "Areas are given in hectares." in user and "Times past 24:00:00 are on the next day." in user
    assert "F1 [date] trips on the day: 12 count\nF2 [trip] first time of the trip: 25:10:00 time" in user
    assert body["format"]["required"] == ["answer", "facts"]


def test_without_a_valid_label_the_evidence_is_of_the_facts_whose_value_is_in_the_answer(setup) -> None:
    answer, _, _ = setup(FakeProvider(), chat(family_reply(facts=("F7", "nonsense"))))
    # "12" and "25:10:00" are both in the answer.
    assert len(answer.evidence) == 3 and answer.evidence[2].endswith("first time of the trip: 25:10:00 time")


def test_without_a_label_or_a_value_in_the_answer_the_evidence_is_of_the_first_facts(setup) -> None:
    answer, _, _ = setup(FakeProvider(), chat(family_reply("About a dozen trips.", facts=())))
    assert [line.split(" | ")[2] for line in answer.evidence] == [
        "trips on the day: 12 count", "trips on the day: 12 count", "first time of the trip: 25:10:00 time"]


class Places:
    def locate(self, ref):
        return None if ref.row == 3 else (SOURCE, f"row {ref.row}")


def test_evidence_has_no_repeats_at_most_max_citations_and_refs_per_fact_lines() -> None:
    refs = (RowRef("f", 1), RowRef("f", 1), RowRef("f", 2), RowRef("f", 3))
    sheet = build_sheet([Fact("a", "same", 1, "", refs)], 1000)

    lines = evidence_lines(sheet, [0], Places(), claim_chars=50, max_lines=6, refs_per_fact=4)
    assert [line.split(" | ")[1] for line in lines] == ["f.txt, row 1", "f.txt, row 2"]
    assert len(evidence_lines(sheet, [0], Places(), claim_chars=50, max_lines=1, refs_per_fact=4)) == 1
    assert evidence_lines(sheet, [0], Places(), claim_chars=50, max_lines=6, refs_per_fact=0) == ()


def test_a_claim_is_cleaned_of_the_bar_and_cut(setup) -> None:
    facts = [Fact("a", "name | with bar", "x" * 300, "", (RowRef("notes", 2),))]
    answer, _, _ = setup(FakeProvider(facts), chat(family_reply("x" * 300, facts=("F1",))), max_claim_chars=40)
    claim = answer.evidence[0].split(" | ", 2)[2]
    assert "|" not in claim and len(claim) <= 40


def test_labels_of_the_sheet_never_stay_in_the_text_of_the_answer(setup) -> None:
    # F1 is short: its name and value. F2 is longer than the limit: it goes, and a bracket of labels goes whole. F9 is
    # not in the sheet: it stays.
    answer, _, _ = setup(FakeProvider(), chat(family_reply("Total F1, time F2 [F1, F2] (F2) F9.", facts=("F1",))),
                         family_label_inline_chars=30)
    assert answer.text == "Total trips on the day: 12 count, time F9."


def test_a_label_in_its_own_bracket_is_written_as_its_fact_when_short_else_goes_with_the_bracket(setup) -> None:
    answer, _, _ = setup(FakeProvider(), chat(family_reply("Trips (F1) and times (F2).", facts=("F1", "F2"))),
                         family_label_inline_chars=30)
    assert answer.text == "Trips trips on the day: 12 count and times."


def test_an_answer_of_labels_only_is_no_answer_and_the_question_goes_on(setup) -> None:
    _, line, trace = setup(FakeProvider(), chat(family_reply("(F1) [F2]", facts=("F1",))),
                           family_label_inline_chars=5)
    assert trace[0]["reason"] == "no_answer" and line["counters"]["family_fallback"] == ["no_answer"]


# The optional call of a family.

def test_a_family_can_make_an_optional_call_within_the_budget(setup) -> None:
    asked: list = []
    _, line, _ = setup(FakeProvider(asked=asked), chat(json.dumps({"x": 1})), chat(family_reply()))
    assert asked == [{"x": 1}] and line["calls"] == 2 and line["counters"]["family_calls"] == 2
    first, second = setup.fake.bodies("/api/chat")[:2]
    assert first["messages"][0]["content"] == "You pick." and first["messages"][1]["content"] == "Pick a value."
    assert first["think"] is False and first["options"]["num_predict"] <= 200
    assert second["messages"][0]["content"] == load_prompts().fill("family_answer_system")


def test_the_optional_call_leaves_room_for_the_answer_and_its_repair(setup) -> None:
    # family_max_calls 2 and format_retries 1: the answer and its repair take both calls, so no optional call is made.
    asked: list = []
    _, line, _ = setup(FakeProvider(asked=asked), chat(family_reply()), family_max_calls=2)
    assert asked == [None] and line["calls"] == 1


def test_an_unusable_optional_reply_gives_none_after_its_repair_and_the_answer_still_goes(setup) -> None:
    asked: list = []
    _, line, _ = setup(FakeProvider(asked=asked), chat("nope"), chat("nope"), chat(family_reply()))
    assert asked == [None] and line["calls"] == 3 and line["counters"]["family_route"] == 1


# The fallback.

def test_an_unusable_answer_goes_the_old_way_with_the_budget_left(setup) -> None:
    answer, line, trace = setup(FakeProvider(), chat("nope"), chat("{}"), chat(reply("The park covers 12.5 hectares.")))

    assert answer.text == "The park covers 12.5 hectares." and line["calls"] > 2
    counters = line["counters"]
    assert (counters["family_route"], counters["family_calls"], counters["family_fallback"]) == (0, 2, ["no_answer"])
    assert trace[0]["route"] == "fake_fallback" and trace[0]["reason"] == "no_answer" and trace[0]["calls"] == 2


@pytest.mark.parametrize("provider, code", [
    (FakeProvider(recognized=False), "not_recognized"),
    (FakeProvider(error=NotRecognized("no_feed")), "no_feed"),
    (FakeProvider(facts=[]), "empty_sheet"),
    (FakeProvider(error=ValueError("boom")), "crash"),
])
def test_a_family_that_cannot_answer_costs_no_call_and_names_its_reason(setup, provider, code) -> None:
    answer, line, trace = setup(provider, chat(reply("The park covers 12.5 hectares.")))

    assert answer.text == "The park covers 12.5 hectares."
    assert line["counters"]["family_fallback"] == [code] and line["counters"]["family_calls"] == 0
    assert trace[0]["reason"] == code and trace[0]["route"] == "fake_fallback"
    # A crash names the type of the exception in the trace, never its message.
    assert trace[0].get("error_type") == ("ValueError" if code == "crash" else None)
    assert "boom" not in str(trace[0])


def test_a_budget_that_cannot_pay_the_answer_goes_the_old_way(setup) -> None:
    # The fallback's reserve takes the tokens the family would need.
    _, line, _ = setup(FakeProvider(), chat(reply("The park covers 12.5 hectares.")), fallback_reserve_tokens=11_900)
    assert line["counters"]["family_route"] == 0 and line["counters"]["family_fallback"] == ["no_answer"]
    assert line["counters"]["family_calls"] == 0


def test_a_server_that_is_unavailable_is_not_a_fallback(tmp_path: Path, fake: FakeServer) -> None:
    data, sources = folder(tmp_path)
    ready(fake, chat(family_reply()))
    settings = run_settings(fake.url, family_gtfs=True)
    question = make_question()
    with IndexStore(data, settings.readers, settings.retrieval, None, settings.tools) as store:
        found = retrieve(question, sources, data, store=store, settings=settings.retrieval)
        packed = pack(question, found, sources, store=store, settings=settings.packing)
        with pytest.raises(ServerUnavailable):
            attempt_family(question, packed, found, sources=sources, data_dir=data, cache_dir=None,
                           settings=settings, prompts=load_prompts(), server=ModelServer(settings.model),
                           budget=QuestionBudget("q1"), log=None, trace=None,
                           registry=[FakeProvider(error=ServerUnavailable("down"))])


# With every family off.

def test_with_every_family_off_nothing_new_runs(setup) -> None:
    provider = FakeProvider()
    answer, line, _ = setup(provider, chat(reply("The park covers 12.5 hectares.")), family_gtfs=False)
    assert provider.seen == [] and line["counters"].keys().isdisjoint({"family_route", "family_calls"})
    assert answer.text == "The park covers 12.5 hectares."


def test_the_run_hash_and_the_prompt_hashes_do_not_hold_the_families_when_off() -> None:
    settings = run_settings()
    prompts = load_prompts()
    off = replace(settings, answering=replace(settings.answering, family_max_calls=3, gtfs_max_rows=5))
    assert not families_on(settings.answering)
    assert off.run_hash(prompts.hashes) == settings.run_hash(prompts.hashes)
    assert not [name for name in settings.prompt_hashes(prompts.hashes) if name.startswith(("family_", "gtfs_"))]
    on = replace(settings, answering=replace(settings.answering, family_gtfs=True))
    assert {"family_answer_system", "family_answer", "gtfs_pick_system", "gtfs_pick"} <= set(
        on.prompt_hashes(prompts.hashes))
    assert on.run_hash(prompts.hashes) != settings.run_hash(prompts.hashes)
    changed = replace(on, answering=replace(on.answering, gtfs_max_rows=5))
    assert changed.run_hash(prompts.hashes) != on.run_hash(prompts.hashes)


def test_the_prompts_of_the_family_have_their_fields_and_the_generic_ones_name_no_family() -> None:
    prompts = load_prompts()
    assert prompts.fields("family_answer") == {"question", "guide", "notes", "sheet"}
    assert prompts.fields("family_answer_system") == set() and prompts.fields("gtfs_pick_system") == set()
    assert prompts.fields("gtfs_pick") == {"question", "guide", "period", "modes"}
    assert "gtfs" not in (prompts.texts["family_answer"] + prompts.texts["family_answer_system"]).lower()


# The optional program_answer of a Recognized (30.11.2026): the program writes the answer, no model call.

class ProgramRecognized(FakeRecognized):
    def __init__(self, sources, facts, asked, outcome) -> None:
        super().__init__(sources, facts, asked)
        self.outcome = outcome

    def program_answer(self, sheet):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class ProgramProvider(FakeProvider):
    def __init__(self, outcome) -> None:
        super().__init__()
        self.outcome = outcome

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        return ProgramRecognized(sources, self.facts, self.asked, self.outcome)


def test_a_program_answer_is_the_answer_without_a_model_call(setup) -> None:
    answer, line, trace = setup(ProgramProvider(("There are **12** trips.", [0])), family_program_answer=True)

    assert setup.fake.bodies("/api/chat") == []
    assert answer.text == "There are 12 trips."
    assert list(answer.evidence) == ["SRC_t | notes.txt, line 1 | trips on the day: 12 count",
                                     "SRC_t | notes.txt, line 3 | trips on the day: 12 count"]
    counters = line["counters"]
    assert line["calls"] == 0 and counters["family_calls"] == 0 and counters["family_program_answer"] == 1
    assert counters["family_route"] == 1 and counters["family_cited"] == 1 and set(line["hashes"]) == {"fake_sheet"}
    assert trace[0]["cited"] == ["F1"] and trace[0]["calls"] == 0


@pytest.mark.parametrize("outcome", [None, RuntimeError("boom"), ("  ", [0]), ("---", [0])])
def test_a_program_answer_that_gives_nothing_or_fails_goes_to_the_model(setup, outcome) -> None:
    answer, line, _ = setup(ProgramProvider(outcome), chat(family_reply(facts=("F1",))),
                             family_program_answer=True)

    assert len(setup.fake.bodies("/api/chat")) == 1
    assert answer.text == "There are 12 trips, the first at 25:10:00." and line["calls"] == 1
    assert "family_program_answer" not in line["counters"]


def test_with_the_setting_off_the_hook_is_never_called(setup) -> None:
    provider = ProgramProvider(("There are 12 trips.", [0]))
    answer, line, _ = setup(provider, chat(family_reply(facts=("F1",))))

    assert len(setup.fake.bodies("/api/chat")) == 1 and line["calls"] == 1
    assert answer.text == "There are 12 trips, the first at 25:10:00."
    assert "family_program_answer" not in line["counters"]


def test_the_run_hash_does_not_hold_the_program_answer_setting_when_off() -> None:
    prompts = load_prompts()
    off = run_settings()
    assert not off.answering.family_program_answer
    gtfs = replace(off, answering=replace(off.answering, family_gtfs=True))
    on = replace(off, answering=replace(off.answering, family_gtfs=True, family_program_answer=True))
    assert on.run_hash(prompts.hashes) != gtfs.run_hash(prompts.hashes)
    assert on.prompt_hashes(prompts.hashes) == gtfs.prompt_hashes(prompts.hashes)
    # Off, the hash is the one of before the setting: the same as with the setting left out of the section.
    # (the flag and the settings of every other provider, which is off, are left out too)
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    answering = {name: value for name, value in asdict(gtfs.answering).items()
                 if name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note", *others)
                 and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    assert gtfs.run_hash(prompts.hashes) == settings_hash(
        {"model": gtfs.model, "answering": answering, "packing": gtfs.packing, "retrieval": gtfs.retrieval,
         "readers": gtfs.readers, "tools": gtfs.tools, "prompts": gtfs.prompt_hashes(prompts.hashes),
         "vision": gtfs.vision})


def _other_value(value: object) -> object:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return 0.5 if value != 0.5 else 0.25
    if isinstance(value, tuple):
        return (*value, "extra")
    return f"{value} changed"


@pytest.mark.parametrize("flag", [flag for flag in PROVIDER_PREFIXES if flag != "family_gtfs"])
def test_with_gtfs_on_and_any_other_provider_off_the_run_hash_is_the_gtfs_only_hash(flag: str) -> None:
    prompts = load_prompts()
    base = run_settings()
    gtfs = replace(base, answering=replace(base.answering, family_gtfs=True))
    others = {name: prefix for name, prefix in PROVIDER_PREFIXES.items() if name != "family_gtfs"}
    answering = {name: value for name, value in asdict(gtfs.answering).items()
                 if name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note", *others)
                 and not name.startswith((*others.values(), *(f"{other}_" for other in others), "sql_audit_notes"))}
    assert gtfs.run_hash(prompts.hashes) == settings_hash(
        {"model": gtfs.model, "answering": answering, "packing": gtfs.packing, "retrieval": gtfs.retrieval,
         "readers": gtfs.readers, "tools": gtfs.tools, "prompts": gtfs.prompt_hashes(prompts.hashes),
         "vision": gtfs.vision})

    # A setting of the provider that is off does not move the hash.
    prefixes = (PROVIDER_PREFIXES[flag], f"{flag}_")
    own = next((name for name in asdict(gtfs.answering) if name.startswith(prefixes) and name != flag), None)
    if own is not None:
        changed = replace(gtfs, answering=replace(
            gtfs.answering, **{own: _other_value(getattr(gtfs.answering, own))}))
        assert changed.run_hash(prompts.hashes) == gtfs.run_hash(prompts.hashes)

    # Switched on, the provider is part of the hash.
    both = replace(gtfs, answering=replace(gtfs.answering, **{flag: True}))
    assert both.run_hash(prompts.hashes) != gtfs.run_hash(prompts.hashes)
