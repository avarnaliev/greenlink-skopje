"""The program answer mode (1.12.2026, experiment): with family_answer_mode "program" a family with a menu answers
from the first fact of each part, with no model call; a part without a first fact sends the question the model way.
"model" (the default) changes nothing."""

from dataclasses import asdict, replace

from answering.answerfixtures import chat, run_settings
from genai_skopje.answering.config import PROVIDER_PREFIXES
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import settings_hash
from genai_skopje.gtfs.facts import RowRef
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import MenuProvider, MenuRecognized, fact, kinds_reply, part_reply, prompts_sent, setup  # noqa: F401

PROGRAM = {"family_answer_mode": "program", "family_kinds_per_part": 1, "family_empty_retry_kinds": 0}


def test_program_mode_writes_the_first_facts_in_the_order_of_the_parts_with_no_model_call(setup) -> None:
    answer, line, trace = setup(MenuProvider(), **PROGRAM)
    assert answer.text == "trips on the date is 12. first departure is 06:10."
    assert setup.fake.bodies("/api/chat") == []
    counters = line["counters"]
    assert counters["family_answer_mode"] == ["program"] and counters["family_calls"] == 0
    assert counters["family_tokens"] == 0 and counters["family_route"] == 1
    assert trace[0]["answer_mode"] == "program" and trace[0]["calls"] == 0


def test_the_evidence_is_of_the_first_facts_only(setup) -> None:
    answer, _, trace = setup(MenuProvider(), **PROGRAM)
    assert [line.split(" | ", 2)[1:] for line in answer.evidence] == [
        ["notes.txt, line 1", "trips on the date: 12"], ["notes.txt, line 3", "trips on the date: 12"],
        ["notes.txt, line 3", "first departure: 06:10"]]
    assert trace[0]["cited"] == ["F1", "F2"]


def test_a_part_without_a_fact_sends_the_question_the_model_way_and_it_is_counted(setup) -> None:
    only_count = {"count": [fact("trips on the date", 12, RowRef("notes", 1))]}
    answer, line, trace = setup(MenuProvider(only_count), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                                chat(part_reply("There are 12 trips.", "F1")), **PROGRAM)
    assert answer.text.startswith("There are 12 trips.")
    assert line["counters"]["family_answer_mode"] == ["model_fallback"] and line["counters"]["family_calls"] == 2
    assert trace[0]["answer_mode"] == "model_fallback"


def test_model_mode_is_as_before_and_has_no_mark(setup) -> None:
    answer, line, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                                chat(part_reply("There are 12 trips.", "F1")),
                                chat(part_reply("The first departure is at 06:10.", "F2")))
    assert answer.text == "There are 12 trips. The first departure is at 06:10."
    assert "family_answer_mode" not in line["counters"] and line["counters"]["family_calls"] == 3
    assert "answer_mode" not in trace[0]
    assert len(prompts_sent(setup)) == 3


def test_the_default_mode_is_model() -> None:
    assert run_settings(family_gtfs=True).answering.family_answer_mode == "model"


def test_the_hash_leaves_the_mode_out_while_it_is_model_and_changes_with_program() -> None:
    prompts = load_prompts()
    off = run_settings(family_gtfs=True)
    on = replace(off, answering=replace(off.answering, family_answer_mode="program"))
    assert on.run_hash(prompts.hashes) != off.run_hash(prompts.hashes)
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    kept = {name: value for name, value in asdict(off.answering).items()
            if name not in ("family_program_answer", "family_value_guard_need", "family_value_guard_skip_numbered",
                            "family_short_answer", "family_short_note", "family_short_max_chars",
                            "family_yes_no_first", "family_yes_no_words", "family_yes_no_note", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only",
                            *others)
            and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    assert off.run_hash(prompts.hashes) == settings_hash(
        {"model": off.model, "answering": kept, "packing": off.packing, "retrieval": off.retrieval,
         "readers": off.readers, "tools": off.tools, "prompts": off.prompt_hashes(prompts.hashes),
         "vision": off.vision})


def test_a_provider_in_the_list_is_answered_by_the_program(setup) -> None:
    _, line, _ = setup(MenuProvider(), **PROGRAM, family_answer_program_providers=("menu",))
    assert line["counters"]["family_answer_mode"] == ["program"] and setup.fake.bodies("/api/chat") == []


def test_a_provider_not_in_the_list_goes_the_model_way_and_is_counted(setup) -> None:
    answer, line, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                                chat(part_reply("There are 12 trips.", "F1")),
                                chat(part_reply("The first departure is at 06:10.", "F2")),
                                **PROGRAM, family_answer_program_providers=("other",))
    assert answer.text == "There are 12 trips. The first departure is at 06:10."
    assert line["counters"]["family_answer_mode"] == ["model_listed_out"] and line["counters"]["family_calls"] == 3
    assert trace[0]["answer_mode"] == "model_listed_out"


def test_the_hash_holds_the_list_only_in_program_mode_and_while_it_is_not_empty() -> None:
    prompts = load_prompts()
    base = run_settings(family_gtfs=True)

    def hashed(**changes):
        return replace(base, answering=replace(base.answering, **changes)).run_hash(prompts.hashes)

    assert hashed(family_answer_program_providers=("menu",)) == base.run_hash(prompts.hashes)
    assert hashed(family_answer_mode="program", family_answer_program_providers=("menu",)) \
        != hashed(family_answer_mode="program")
    assert hashed(family_answer_mode="program", family_answer_program_providers=()) == hashed(family_answer_mode="program")


class CachingRecognized(MenuRecognized):
    """Like the real providers: reads `ask.prompts` before it asks, and keeps per part what the ask gave."""

    def __init__(self, sources, facts) -> None:
        super().__init__(sources, facts, None)
        self.cache, self.served = {}, []

    def facts_for(self, kind, part, ask, limit):
        assert ask.prompts is not None
        self.served.append(part)
        if part not in self.cache:
            self.cache[part] = ask("You pick.", "Pick a value.", {"type": "object"}, 200)
        return list(self.by_kind.get(kind, []))[:limit]


class CachingProvider(MenuProvider):
    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        found = CachingRecognized(sources, self.facts)
        self.recognized.append(found)
        return found


def test_program_mode_does_not_crash_on_a_provider_that_reads_the_prompts_of_the_ask(setup) -> None:
    provider = CachingProvider()
    answer, line, _ = setup(provider, **PROGRAM)
    assert answer.text == "trips on the date is 12. first departure is 06:10."
    assert line["counters"]["family_answer_mode"] == ["program"] and "family_fallback" not in line["counters"]
    assert len(provider.recognized) == 1


def test_the_model_way_after_a_program_fallback_gets_a_fresh_recognized_without_the_program_cache(setup) -> None:
    provider = CachingProvider({"count": [fact("trips on the date", 12, RowRef("notes", 1))]})
    answer, line, _ = setup(provider, chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                            chat(part_reply("There are 12 trips.", "F1")), **PROGRAM)
    assert line["counters"]["family_answer_mode"] == ["model_fallback"] and "family_fallback" not in line["counters"]
    first, second = provider.recognized
    assert first.cache and all(value is None for value in first.cache.values())
    # The model path ran on the fresh object, whose cache holds only what the model path's own ask gave.
    assert second is not first and second.served and set(second.cache) == set(second.served)
    assert answer.text.startswith("There are 12 trips.")


def test_each_first_sentence_is_cleaned_alone_so_no_later_part_drops(setup) -> None:
    long = {"count": [fact("trips", 12, RowRef("notes", 1), sentence="Many trips run. " * 30 + "End.")],
            "times": [fact("first departure", "06:10", RowRef("notes", 3))]}
    answer, _, _ = setup(MenuProvider(long), **PROGRAM, max_answer_chars=100)
    assert answer.text.endswith("first departure is 06:10.")


# The select mode (2.12.2026, experiment): the model chooses the kinds, the program writes from their first facts.

SELECT = {"family_answer_mode": "select", "family_kinds_per_part": 1, "family_empty_retry_kinds": 0}
SELECT_PROGRAM_ONLY = {"count": [fact("trips on the date", 12, RowRef("notes", 1))],
                       "times": [fact("first departure", "06:10", RowRef("notes", 3))]}


def test_select_makes_only_the_kinds_call_and_writes_from_the_first_facts_of_the_chosen_kinds(setup) -> None:
    answer, line, trace = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))), **SELECT)
    assert answer.text == "trips on the date is 12. first departure is 06:10."
    assert len(setup.fake.bodies("/api/chat")) == 1
    counters = line["counters"]
    assert counters["family_answer_mode"] == ["select"] and counters["family_calls"] == 1
    assert counters["family_tokens"] > 0 and counters["family_kinds"] == ["p1_count", "p2_times"]
    assert trace[0]["answer_mode"] == "select" and trace[0]["cited"] == ["F1", "F2"]


def test_select_follows_the_kinds_of_the_model_not_the_ranking_of_the_program(setup) -> None:
    # By words the first part is "count"; the model chooses "route".
    answer, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["route"]), (2, ["times"]))), **SELECT)
    assert answer.text == "route of the trip is R7. first departure is 06:10."
    assert line["counters"]["family_kinds"] == ["p1_route", "p2_times"]
    assert line["counters"]["family_answer_mode"] == ["select"]
    assert [item.split(" | ", 2)[2] for item in answer.evidence][0] == "route of the trip: R7"


def test_a_part_whose_chosen_kind_has_no_fact_takes_the_kinds_of_the_program(setup) -> None:
    answer, line, _ = setup(MenuProvider(SELECT_PROGRAM_ONLY), chat(kinds_reply((1, ["route"]), (2, ["times"]))),
                            **SELECT)
    assert answer.text == "trips on the date is 12. first departure is 06:10."
    assert line["counters"]["family_answer_mode"] == ["select_program_kinds"] and line["counters"]["family_calls"] == 1
    assert line["counters"]["family_kinds"] == ["p1_count", "p2_times"]
    assert len(setup.fake.bodies("/api/chat")) == 1


def test_select_with_no_fact_at_all_goes_the_model_way_and_is_counted(setup) -> None:
    only_count = {"count": [fact("trips on the date", 12, RowRef("notes", 1))]}
    answer, line, trace = setup(MenuProvider(only_count), chat(kinds_reply((1, ["route"]), (2, ["route"]))),
                                chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                                chat(part_reply("There are 12 trips.", "F1")), **SELECT)
    assert answer.text.startswith("There are 12 trips.")
    assert line["counters"]["family_answer_mode"] == ["model_fallback"] and line["counters"]["family_calls"] == 3
    assert trace[0]["answer_mode"] == "model_fallback"


def test_select_with_a_failing_kinds_call_takes_the_words_and_still_writes_no_text_by_the_model(setup) -> None:
    answer, line, _ = setup(MenuProvider(), chat("nope"), chat("nope"), **SELECT)
    assert answer.text == "trips on the date is 12. first departure is 06:10."
    counters = line["counters"]
    assert counters["family_kinds_fallback"] == 1 and counters["family_kinds"] == ["p1_count", "p2_times"]
    assert counters["family_answer_mode"] == ["select"] and counters["family_calls"] == 2
    assert len(setup.fake.bodies("/api/chat")) == 2


def test_select_applies_the_list_of_providers_as_program_does(setup) -> None:
    answer, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                            chat(part_reply("There are 12 trips.", "F1")),
                            chat(part_reply("The first departure is at 06:10.", "F2")),
                            **SELECT, family_answer_program_providers=("other",))
    assert answer.text == "There are 12 trips. The first departure is at 06:10."
    assert line["counters"]["family_answer_mode"] == ["model_listed_out"]


def test_the_hash_of_select_differs_from_model_and_program() -> None:
    prompts = load_prompts()
    base = run_settings(family_gtfs=True)

    def hashed(mode):
        return replace(base, answering=replace(base.answering, family_answer_mode=mode)).run_hash(prompts.hashes)

    assert len({hashed("model"), hashed("program"), hashed("select")}) == 3
    assert hashed("model") == base.run_hash(prompts.hashes)


# A recognized object may name itself for the list of providers (2.12.2026): "program_name", besides the provider's name.

class NamedRecognized(MenuRecognized):
    program_name = "menu_multi"


class NamedProvider(MenuProvider):
    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        found = NamedRecognized(sources, self.facts, self.asked)
        self.recognized.append(found)
        return found


def test_the_program_name_of_the_recognized_object_in_the_list_selects_the_program(setup) -> None:
    _, line, _ = setup(NamedProvider(), **PROGRAM, family_answer_program_providers=("menu_multi",))
    assert line["counters"]["family_answer_mode"] == ["program"] and setup.fake.bodies("/api/chat") == []


def test_the_provider_name_still_selects_a_recognized_object_with_a_program_name(setup) -> None:
    _, line, _ = setup(NamedProvider(), **PROGRAM, family_answer_program_providers=("menu",))
    assert line["counters"]["family_answer_mode"] == ["program"] and setup.fake.bodies("/api/chat") == []


def test_the_program_name_in_select_mode_selects_the_program(setup) -> None:
    _, line, _ = setup(NamedProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))), **SELECT,
                       family_answer_program_providers=("menu_multi",))
    assert line["counters"]["family_answer_mode"] == ["select"] and line["counters"]["family_calls"] == 1


def test_a_recognized_object_with_a_program_name_not_in_the_list_goes_the_model_way(setup) -> None:
    _, line, _ = setup(NamedProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                       chat(part_reply("There are 12 trips.", "F1")),
                       chat(part_reply("The first departure is at 06:10.", "F2")),
                       **PROGRAM, family_answer_program_providers=("other",))
    assert line["counters"]["family_answer_mode"] == ["model_listed_out"]


def test_the_program_name_in_the_list_does_not_select_a_plain_recognized_object(setup) -> None:
    # A plain object (no program_name), the provider "menu": the name of the multi-feed way does not select it.
    _, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                       chat(part_reply("There are 12 trips.", "F1")),
                       chat(part_reply("The first departure is at 06:10.", "F2")),
                       **PROGRAM, family_answer_program_providers=("menu_multi",))
    assert line["counters"]["family_answer_mode"] == ["model_listed_out"]
