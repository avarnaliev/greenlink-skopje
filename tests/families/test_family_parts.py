"""Skeleton v2 of the families of facts (30.11.2026): the parts of a question, the choice of the kinds, the small sheet
and the short answer of each part, the join, the evidence and the budget, end to end through run_questions with a fake
provider that has a menu of three kinds. The model is the fake server; the sources are the invented ones of the
answering tests."""

import io
import json
from pathlib import Path

import pytest

from answering.answerfixtures import chat, folder, question as make_question, ready, reply, run_settings
from genai_skopje.answering.config import families_on
from genai_skopje.answering.output import OutputError
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, read_predictions, run_questions
from genai_skopje.families import answer as answer_module
from genai_skopje.families.by_part import kinds_by_part, rank_kinds, read_choice, rebuild_part_sheets
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import GUIDE_ONLY, Kind, Menu
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.model.server import ModelServer
from model.fakeserver import FakeServer, Reply, fake  # noqa: F401 - fake is a fixture

STOPS = ("the", "of", "a", "is", "what", "how")
MENU = (Kind("count", "how many trips run on a date"), Kind("times", "the first and last departure times of a trip"),
        Kind("route", "which route a trip belongs to"))
TWO_PARTS = "How many trips run on the date? What are the departure times of the trip?"
CONTEXT = "Give times as HH:MM. Is this a context question?"


def fact(name: str, value, *refs: RowRef, sentence: str = "") -> Fact:
    return Fact("trip", name, value, "", refs, sentence=sentence or f"{name} is {value}.")


FACTS = {"count": [fact("trips on the date", 12, RowRef("notes", 1), RowRef("notes", 3), RowRef("notes"))],
         "times": [fact("first departure", "06:10", RowRef("notes", 3)),
                   fact("last departure", "22:40", RowRef("notes", 3))],
         "route": [fact("route of the trip", "R7", RowRef("notes", 1))]}


class MenuRecognized:
    notes = "Times past 24:00:00 are on the next day."
    rerank_by_words = True

    def __init__(self, sources, facts, asked) -> None:
        self.sources, self.by_kind, self.asked, self.calls = sources, facts, asked, []

    menu = MENU

    def kinds(self):
        return self.menu

    def facts_for(self, kind, part, ask, limit):
        self.calls.append((kind, part, limit))
        if self.asked is not None:
            self.asked.append(ask("You pick.", "Pick a value.", {"type": "object"}, 200))
        return list(self.by_kind.get(kind, []))[:limit]

    def locate(self, ref):
        return self.sources["SRC_t"], f"line {ref.row}" if ref.row is not None else "line 1"


class MenuProvider:
    name = "menu"

    def __init__(self, facts=None, asked=None) -> None:
        self.facts, self.asked, self.recognized = FACTS if facts is None else facts, asked, []

    def enabled(self, settings) -> bool:
        return settings.family_gtfs

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        found = MenuRecognized(sources, self.facts, self.asked)
        self.recognized.append(found)
        return found


@pytest.fixture
def setup(tmp_path: Path, fake: FakeServer, monkeypatch: pytest.MonkeyPatch):
    data, sources = folder(tmp_path)
    out_dir = tmp_path / "out"

    def run(provider, *replies, text: str = TWO_PARTS, context: str = CONTEXT, **answering: object):
        ready(fake, *replies)
        monkeypatch.setattr(answer_module, "default_providers", lambda: (provider,))
        settings = run_settings(fake.url, **({"family_gtfs": True} | answering))
        inputs = RunInputs(data, None, sources, settings, load_prompts(), "c" * 40, "gpu", "p",
                           out_dir / "trace.jsonl")
        out = io.StringIO()
        code = run_questions([make_question(text=text, context=context)], inputs, ModelServer(settings.model),
                             out_dir / "run.jsonl", out_dir / "predictions.json", out, sleep=lambda seconds: None)
        assert code == 0, out.getvalue()
        log = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
        trace_file = out_dir / "trace.jsonl"
        trace = ([json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
                 if trace_file.exists() else [])
        return read_predictions(out_dir / "predictions.json")["q1"], next(e for e in log if e["type"] == "answer"), trace

    run.fake = fake
    run.settings = lambda **answering: run_settings(fake.url, **({"family_gtfs": True} | answering))
    return run


def kinds_reply(*choices: tuple[int, list[str]]) -> str:
    return json.dumps({"parts": [{"part": number, "kinds": kinds} for number, kinds in choices]})


def part_reply(answer: str, *labels: str) -> str:
    return json.dumps({"answer": answer, "facts": list(labels)})


def good():
    """The three calls of two parts: the choice, and the answer of each part."""
    return (chat(kinds_reply((1, ["count"]), (2, ["times"]))), chat(part_reply("There are 12 trips.", "F1")),
            chat(part_reply("The first departure is at 06:10.", "F2")))


def prompts_sent(setup) -> list[str]:
    return [body["messages"][1]["content"] for body in setup.fake.bodies("/api/chat")]


# The parts of a question.

@pytest.mark.parametrize("text, parts", [
    ("How many? And the times?", ["How many?", "And the times?"]),
    ("How many trips run", ["How many trips run"]),
    ("How many trips run. Give the date.", ["How many trips run. Give the date."]),
    ("How many? Give the count for each. And the times?", ["How many? Give the count for each.", "And the times?"]),
    ("Use the feed. How many? And the times?", ["Use the feed. How many?", "And the times?"]),
    ("Is stop No. 5 at 3.5 km from the U.S. border? And the times?",
     ["Is stop No. 5 at 3.5 km from the U.S. border?", "And the times?"]),
    ("What is it, e.g. a stop? Mr. Smith asks. And x?", ["What is it, e.g. a stop? Mr. Smith asks.", "And x?"]),
    ('He asked "why?" Then left. What next?', ['He asked "why?" Then left.', "What next?"]),
    ("A? B? C? D? E? F?", ["A?", "B?", "C?", "D? E? F?"]),
    ("", []), ("   ", []),
])
def test_a_question_is_split_at_its_question_marks_and_the_other_sentences_are_glued(text, parts) -> None:
    assert split_parts(text, 4, ("no", "mr")) == parts


def test_the_limit_of_parts_is_at_least_one_and_the_rest_goes_to_the_last() -> None:
    assert split_parts("A? B? C?", 2) == ["A?", "B? C?"]
    assert split_parts("A? B? C?", 0) == ["A? B? C?"]


# The choice of the kinds.

def test_the_kinds_of_a_part_are_ranked_by_the_words_it_shares_with_their_descriptions() -> None:
    assert rank_kinds("What are the departure times?", MENU, 1, STOPS) == ["times"]
    assert rank_kinds("Which routes serve it?", MENU, 1, STOPS) == ["route"]
    # No shared word: the menu's order.
    assert rank_kinds("zzz", MENU, 2, STOPS) == ["count", "times"]
    assert rank_kinds("zzz", (), 2, STOPS) == []


def test_a_choice_keeps_known_ids_and_a_part_without_one_is_left_out() -> None:
    raw = json.dumps({"parts": [{"part": 1, "kinds": ["count", "bogus", "count", "times", "route", "x"]},
                                {"part": 2, "kinds": ["bogus"]}, {"part": 9, "kinds": ["count"]},
                                {"part": True, "kinds": ["count"]}, {"part": 3, "kinds": ["guide", "route"]},
                                {"part": 4, "kinds": ["guide"]}, "x", {"part": 1, "kinds": ["route"]}]})
    ids = [kind.id for kind in MENU]
    assert read_choice(raw, ids, 4, 2) == {1: ["count", "times"], 3: ["route"], 4: [GUIDE_ONLY]}


@pytest.mark.parametrize("raw", ["nope", "[]", "{}", '{"parts": 3}', '{"parts": [{"part": 1, "kinds": ["bogus"]}]}'])
def test_a_choice_without_a_valid_part_is_an_error_to_repair(raw) -> None:
    with pytest.raises(OutputError):
        read_choice(raw, ["count"], 2, 3)


def test_the_choice_call_holds_the_numbered_parts_the_context_and_the_menu_with_a_closed_schema(setup) -> None:
    setup(MenuProvider(), *good())
    body = setup.fake.bodies("/api/chat")[0]
    user = body["messages"][1]["content"]
    assert body["messages"][0]["content"] == load_prompts().fill("family_kinds_system")
    assert "1. How many trips run on the date?\n2. What are the departure times of the trip?" in user
    assert CONTEXT in user and "count: how many trips run on a date\n" in user
    assert user.count("\nguide: the part needs only an interpretation from the reading guide\n") == 1
    assert "at most 3 ids" in user
    schema = body["format"]
    item = schema["properties"]["parts"]["items"]
    assert schema["additionalProperties"] is False and item["additionalProperties"] is False
    assert item["properties"]["kinds"]["maxItems"] == 3
    assert item["properties"]["kinds"]["items"]["enum"] == ["count", "times", "route", "guide"]
    assert body["think"] is False and body["options"]["num_predict"] <= 150


def test_a_failed_choice_goes_by_the_words_of_the_parts_with_no_model(setup) -> None:
    _, line, trace = setup(MenuProvider(), chat("nope"), chat("nope"), chat(part_reply("12 trips.", "F1")),
                           chat(part_reply("At 06:10.", "F2")), family_kinds_per_part=1)
    counters = line["counters"]
    assert counters["family_kinds_fallback"] == 1 and counters["family_kinds"] == ["p1_count", "p2_times"]
    assert counters["family_calls"] == 4 and trace[0]["parts"][1]["kinds"] == ["times"]


def test_a_choice_with_no_budget_goes_by_the_words_too(setup) -> None:
    # Two calls and two parts: none is left for the choice.
    _, line, _ = setup(MenuProvider(), chat(part_reply("12 trips.", "F1")), chat(part_reply("At 06:10.", "F2")),
                       family_max_calls=2, family_kinds_per_part=1)
    assert line["counters"]["family_kinds_fallback"] == 1 and line["counters"]["family_calls"] == 2
    assert line["counters"]["family_kinds"] == ["p1_count", "p2_times"]


def test_a_part_with_no_choice_takes_the_words_and_the_rest_keep_the_kinds_of_the_model(setup) -> None:
    _, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["route"]), (2, ["bogus"]))),
                       chat(part_reply("R7.", "F1")), chat(part_reply("At 06:10.", "F2")), family_kinds_per_part=1)
    assert line["counters"]["family_kinds"] == ["p1_route", "p2_times"]
    assert line["counters"]["family_kinds_fallback"] == 1


# The small sheet of each part and its answer.

def test_each_part_gets_its_own_sheet_with_labels_that_are_unique_across_the_parts(setup) -> None:
    provider = MenuProvider()
    _, line, trace = setup(provider, *good())
    assert line["calls"] == 3
    first, second = prompts_sent(setup)[1:]
    assert "F1 trips on the date is 12." in first and "F2" not in first
    assert "F2 first departure is 06:10.\nF3 last departure is 22:40." in second and "F1 " not in second
    assert "The whole question, for context only:\nHow many trips run on the date? What are the departure times" in first
    assert "The current part, the only one to answer:\nHow many trips run on the date?\n" in first
    assert "The current part, the only one to answer:\nWhat are the departure times of the trip?\n" in second
    assert CONTEXT in first and "Areas are given in hectares." in first
    assert "Times past 24:00:00 are on the next day." in first and "found no fact" not in first
    assert provider.recognized[0].calls == [("count", "How many trips run on the date?", 16),
                                            ("times", "What are the departure times of the trip?", 16)]
    assert [part["sheet"] for part in trace[0]["parts"]] == [
        "F1 trips on the date is 12.", "F2 first departure is 06:10.\nF3 last departure is 22:40."]


def test_the_call_of_a_part_asks_for_a_short_answer_with_a_cap(setup) -> None:
    setup(MenuProvider(), *good(), family_part_max_tokens=200)
    body = setup.fake.bodies("/api/chat")[1]
    assert body["messages"][0]["content"] == load_prompts().fill("family_part_system")
    assert body["format"]["required"] == ["answer", "facts"]
    assert body["think"] is False and body["options"]["num_predict"] <= 200


def test_the_facts_of_the_kinds_are_joined_in_order_without_repeats_and_cut_at_the_limit(setup) -> None:
    same = fact("first departure", "06:10")
    facts = {"count": [fact("a", 1), fact("b", 2), same], "times": [fact("b", 2), same, fact("c", 3, sentence="x")],
             "route": [fact("d", 4), fact("e", 5)]}
    # The same sentence is one fact, and "b is 2." comes from two kinds.
    _, _, trace = setup(MenuProvider(facts), chat(kinds_reply((1, ["count", "times", "route"]), (2, ["route"]))),
                        chat(part_reply("ok", "F1")), chat(part_reply("ok", "F5")), family_part_facts=5)
    # By turns: the first fact of each kind, then the second of each, and so on.
    assert trace[0]["parts"][0]["sheet"].splitlines() == [
        "F1 a is 1.", "F2 b is 2.", "F3 d is 4.", "F4 first departure is 06:10.", "F5 e is 5."]
    assert trace[0]["parts"][1]["sheet"].splitlines() == ["F6 d is 4.", "F7 e is 5."]


def test_the_same_name_and_value_without_a_sentence_is_one_fact() -> None:
    plain = Fact("trip", "n", 1)
    recognized = MenuRecognized({}, {"count": [plain, Fact("trip", "n", 1), Fact("trip", "n", 2)]}, None)
    sheets = rebuild_part_sheets(recognized, make_question(text="A?"), [["count"]], run_settings(), lambda *a: None)
    assert sheets == ["F1 [trip] n: 1\nF2 [trip] n: 2"]


def test_a_part_that_needs_only_the_guide_gets_no_facts_and_no_note(setup) -> None:
    provider = MenuProvider()
    _, _, trace = setup(provider, chat(kinds_reply((1, [GUIDE_ONLY]), (2, ["times"]))),
                        chat(part_reply("Coded 2 means no.")), chat(part_reply("At 06:10.", "F1")))
    assert [call[0] for call in provider.recognized[0].calls] == ["times"]
    first = prompts_sent(setup)[1]
    assert "Facts computed by the program from the files:\n(none)" in first and "found no fact" not in first
    assert trace[0]["parts"][0]["kinds"] == [GUIDE_ONLY]


# The join and the evidence.

def test_the_answers_of_the_parts_are_joined_in_order_and_the_labels_never_stay_in_the_text(setup) -> None:
    answer, line, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                                chat(part_reply("There are 12 trips in all F1.", "F1")),
                                chat(part_reply("At F2 and F9.", "F2")), family_label_inline_chars=60)
    assert answer.text == "There are 12 trips in all trips on the date: 12. At first departure: 06:10 and F9."
    assert line["counters"]["family_parts_omitted"] == 0
    assert trace[0]["parts"][0]["answer"] == "There are 12 trips in all F1."


def test_a_part_without_an_answer_is_left_out(setup) -> None:
    answer, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                            chat("nope"), chat("nope"), chat(part_reply("At 06:10.", "F2")))
    assert answer.text == "At 06:10." and line["counters"]["family_parts_omitted"] == 1


def test_without_any_answer_of_a_part_the_question_goes_the_old_way(setup) -> None:
    answer, line, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                                chat("nope"), chat("nope"), chat("nope"), chat("nope"),
                                chat(reply("The park covers 12.5 hectares.")))
    assert answer.text == "The park covers 12.5 hectares." and line["counters"]["family_fallback"] == ["no_answer"]
    assert trace[0]["route"] == "menu_fallback"


def test_the_evidence_is_of_the_named_facts_of_every_part_rows_first_without_repeats(setup) -> None:
    answer, _, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                             chat(part_reply("There are 12 trips.", "F1", "F1")),
                             chat(part_reply("Departures at 06:10 and 22:40.", "F2", "F3", "F1")))
    # F1 has rows 1 and 3 and a place of the whole file, which is left out; F1 named in part 2 is not its fact.
    assert [line.split(" | ", 2)[1:] for line in answer.evidence] == [
        ["notes.txt, line 1", "trips on the date: 12"], ["notes.txt, line 3", "trips on the date: 12"],
        ["notes.txt, line 3", "first departure: 06:10"], ["notes.txt, line 3", "last departure: 22:40"]]
    assert trace[0]["cited"] == ["F1", "F2", "F3"]


def test_a_fact_with_no_row_gets_the_place_of_its_file(setup) -> None:
    facts = {"count": [fact("whole", 7, RowRef("notes"))]}
    answer, _, _ = setup(MenuProvider(facts), chat(kinds_reply((1, ["count"]))), chat(part_reply("7.", "F1")),
                         text="How many?")
    assert [line.split(" | ")[1] for line in answer.evidence] == ["notes.txt, line 1"]


def test_without_a_named_fact_the_part_gives_the_facts_whose_value_is_in_its_answer(setup) -> None:
    answer, _, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                             chat(part_reply("There are 12 trips.", "F9", "x")),
                             chat(part_reply("The first is at 06:10.")))
    assert [line.split(" | ")[2] for line in answer.evidence] == [
        "trips on the date: 12", "trips on the date: 12", "first departure: 06:10"]
    assert trace[0]["cited"] == ["F1", "F2"]


def test_without_a_named_fact_or_a_value_in_the_answer_the_part_gives_its_first_facts(setup) -> None:
    answer, _, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                             chat(part_reply("There are 12 trips.", "F1")), chat(part_reply("Departures are early.")),
                             family_evidence_fallback_facts=1)
    assert [line.split(" | ")[2] for line in answer.evidence][-1:] == ["first departure: 06:10"]
    assert trace[0]["cited"] == ["F1", "F2"]


def test_the_fallback_of_the_evidence_is_two_facts_by_default(setup) -> None:
    _, _, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                        chat(part_reply("There are 12 trips.", "F1")), chat(part_reply("Departures are early.")))
    assert trace[0]["cited"] == ["F1", "F2", "F3"]


def test_the_evidence_is_cut_at_max_citations(setup) -> None:
    answer, _, _ = setup(MenuProvider(), *good(), max_citations=1)
    assert len(answer.evidence) == 1


# The budget.

@pytest.mark.parametrize("limit", [2, 3, 5, 7])
def test_the_calls_of_a_question_never_pass_family_max_calls_and_the_fallback_gets_the_rest(setup, limit) -> None:
    # Every call of the family gets an unusable reply, and it uses all the calls it may: the next one is the old way's.
    _, line, _ = setup(MenuProvider(), *[chat("nope")] * limit, chat(reply("The park covers 12.5 hectares.")),
                       family_max_calls=limit, text="A? B? C? D?")
    assert line["counters"]["family_calls"] == limit and line["counters"]["family_fallback"] == ["no_answer"]
    assert line["calls"] > line["counters"]["family_calls"]


def test_a_part_with_no_budget_left_is_left_out_and_its_facts_are_not_computed(setup) -> None:
    provider = MenuProvider()
    setup(provider, chat(part_reply("There are 12 trips.", "F1")), chat(part_reply("At 06:10.", "F2")),
          family_max_calls=2, text="A? B? C?")
    # Two calls and three parts: no call for the choice, none for the third part.
    assert setup.fake.paths().count("/api/chat") == 2
    assert {call[1] for call in provider.recognized[0].calls} == {"A?", "B?"}


def test_the_optional_call_of_a_family_leaves_a_call_for_every_part(setup) -> None:
    asked: list = []
    setup(MenuProvider(asked=asked), chat(kinds_reply((1, ["count"]), (2, ["times"]))), chat(json.dumps({"x": 1})),
          chat(part_reply("There are 12 trips.", "F1")), chat(part_reply("At 06:10.", "F2")), family_max_calls=4)
    # The choice, the family's call and the two parts take the four calls: the call of the second part finds its room.
    assert asked == [{"x": 1}, None] and setup.fake.paths().count("/api/chat") == 4


def test_the_repair_of_a_part_leaves_a_call_for_the_next_part(setup) -> None:
    _, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))), chat("nope"),
                       chat(part_reply("At 06:10.", "F2")), family_max_calls=3)
    # The choice and the call of part 1 leave no repair of it: the call of part 2 is kept.
    assert line["counters"]["family_calls"] == 3 and line["counters"]["family_parts_omitted"] == 1


# What the counters and the trace say, and the sheets again.

def test_the_counters_name_the_parts_and_the_kinds_as_short_codes(setup) -> None:
    _, line, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count", "route"]), (2, [GUIDE_ONLY]))),
                           chat(part_reply("12.", "F1")), chat(part_reply("Fine.")))
    counters = line["counters"]
    assert counters["family_parts"] == 2 and counters["family_kinds"] == ["p1_count", "p1_route", "p2_guide"]
    assert counters["family_kinds_fallback"] == 0 and counters["family_route"] == 1 and counters["family_facts"] == 2
    assert set(line["hashes"]) == {"menu_sheet"}
    record = trace[0]
    assert record["route"] == "menu" and [part["part"] for part in record["parts"]] == [
        "How many trips run on the date?", "What are the departure times of the trip?"]
    assert record["parts"][0]["kinds"] == ["count", "route"] and record["parts"][0]["named"] == ["F1"]


def test_the_sheets_are_rebuilt_with_no_model_from_the_kinds_of_the_counters(setup) -> None:
    provider = MenuProvider()
    _, line, trace = setup(provider, chat(kinds_reply((1, ["count", "route"]), (2, ["times"]))),
                           chat(part_reply("12.", "F1")), chat(part_reply("At 06:10.", "F3")))
    kinds = kinds_by_part(line["counters"]["family_kinds"])
    assert kinds == [["count", "route"], ["times"]]
    calls = setup.fake.paths().count("/api/chat")
    rebuilt = rebuild_part_sheets(provider.recognized[0], make_question(text=TWO_PARTS, context=CONTEXT), kinds,
                                  setup.settings(), lambda *args: None)
    assert rebuilt == [part["sheet"] for part in trace[0]["parts"]]
    assert setup.fake.paths().count("/api/chat") == calls
    # Each is what the model read in its prompt.
    assert all(sheet in sent for sheet, sent in zip(rebuilt, prompts_sent(setup)[1:]))


def test_a_part_with_no_fact_is_none_in_the_rebuilt_sheets_and_the_counter_codes_are_read_in_order() -> None:
    recognized = MenuRecognized({}, {}, None)
    rebuilt = rebuild_part_sheets(recognized, make_question(text="A? B?"), [["count"], [GUIDE_ONLY]],
                                  run_settings(), lambda *args: None)
    assert rebuilt == ["(none)", "(none)"] and [call[0] for call in recognized.calls] == ["count", "times", "route"]
    assert kinds_by_part(["p2_times", "p1_a_b", "x", "p1_c", "p10_z"]) == [["a_b", "c"], ["times"], ["z"]]


# The other paths.

def test_a_recognized_without_a_menu_goes_the_one_sheet_way() -> None:
    class Plain:
        notes = ""

        def facts(self, ask):
            return []

        def locate(self, ref):
            return None

    assert not isinstance(Plain(), Menu) and isinstance(MenuRecognized({}, {}, None), Menu)


def test_the_prompts_of_the_skeleton_have_their_fields_and_name_no_family() -> None:
    prompts = load_prompts()
    assert prompts.fields("family_kinds") == {"parts", "context", "menu", "most"}
    assert prompts.fields("family_part") == {"question", "part", "context", "guide", "notes", "sheet"}
    assert prompts.fields("family_kinds_system") == set() == prompts.fields("family_part_system")
    text = "".join(prompts.texts[name] for name in ("family_kinds", "family_kinds_system", "family_part",
                                                    "family_part_system")).lower()
    assert "gtfs" not in text and "trip" not in text


def test_the_new_prompts_are_in_the_hash_only_with_a_family_on() -> None:
    settings = run_settings()
    prompts = load_prompts()
    names = {"family_kinds_system", "family_kinds", "family_part_system", "family_part"}
    assert not families_on(settings.answering) and not names & set(settings.prompt_hashes(prompts.hashes))
    on = run_settings(family_gtfs=True)
    assert names <= set(on.prompt_hashes(prompts.hashes))


# A request the server refuses, an empty menu, a text of labels only, a question of no text.

def test_a_refused_choice_goes_by_the_words_and_a_refused_part_is_left_out(setup) -> None:
    refused = Reply({"error": "bad format"}, 400)
    answer, line, _ = setup(MenuProvider(), refused, chat(part_reply("12 trips.", "F1")), refused)
    counters = line["counters"]
    assert counters["family_kinds_fallback"] == 1 and counters["family_parts_omitted"] == 1
    assert answer.text == "12 trips."


def test_an_answer_of_labels_only_is_no_answer_for_its_part(setup) -> None:
    answer, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                            chat(part_reply("(F1)", "F1")), chat(part_reply("At 06:10.", "F2")),
                            family_label_inline_chars=5)
    assert answer.text == "At 06:10." and line["counters"]["family_parts_omitted"] == 1


def test_a_question_of_no_text_goes_the_old_way(setup) -> None:
    _, line, _ = setup(MenuProvider(), chat(reply("The park covers 12.5 hectares.")), text="  ")
    assert line["counters"]["family_fallback"] == ["no_answer"] and line["counters"]["family_calls"] == 0
