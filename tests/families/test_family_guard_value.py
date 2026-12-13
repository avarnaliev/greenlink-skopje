"""The value guard, short form (1.12.2026, experiment): the mode "value" appends only the lacking key values in
parentheses, and family_value_guard_skip_numbered leaves a part alone when the model already gave a number of its own."""

from dataclasses import asdict, replace

import pytest

from answering.answerfixtures import chat, run_settings
from genai_skopje.answering.config import PROVIDER_PREFIXES
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import settings_hash
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_guard import SENTENCE, facts, keyed, provider, run
from test_family_parts import kinds_reply, part_reply, setup  # noqa: F401
from test_family_sure import SureProvider

PART2 = "What are the departure times of the trip?"
NUMBERED = "How many of the 5 trips run on the date?"
ON = {"family_value_guard": True, "family_value_guard_top": True}


def numbered():
    """A provider whose first fact has only a number key, for a part that has the number 5 in its text."""
    return SureProvider({NUMBERED: ["count"]}, facts(count=[keyed("trips", 12, SENTENCE, "12")]))


def run_numbered(setup, first, **answering):
    return setup(numbered(), chat(kinds_reply((1, ["count"]), (2, ["times"]))), chat(part_reply(first, "F1")),
                 chat(part_reply("At 06:10.", "F2")), text=f"{NUMBERED} {PART2}", **ON, **answering)


def test_the_value_mode_appends_the_lacking_keys_in_parentheses_and_keeps_the_labels(setup) -> None:
    answer, line, trace = run(setup, provider(), "There are 7 trips.", **ON, family_value_guard_mode="value")
    assert answer.text == "There are 7 trips. (12; 2026-04-05) At 06:10."
    assert line["counters"]["family_guarded"] == 1 and line["counters"]["family_calls"] == 3
    assert trace[0]["cited"][0] == "F1"
    assert [item.split(" | ")[2] for item in answer.evidence][:1] == ["trips: 12"]


def test_the_value_mode_adds_only_the_keys_the_answer_lacks(setup) -> None:
    answer, line, _ = run(setup, provider(), "There are 12 trips.", **ON, family_value_guard_mode="value",
                          family_value_guard_need="all")
    assert answer.text == "There are 12 trips. (2026-04-05) At 06:10." and line["counters"]["family_guarded"] == 1


def test_the_value_mode_does_nothing_when_no_key_lacks(setup) -> None:
    answer, line, _ = run(setup, provider(), "There are 12 trips on April 5.", **ON, family_value_guard_mode="value")
    assert answer.text == "There are 12 trips on April 5. At 06:10." and line["counters"]["family_guarded"] == 0


@pytest.mark.parametrize("mode, expected", [("append", f"There are 7 trips. {SENTENCE} At 06:10."),
                                            ("replace", f"{SENTENCE} At 06:10.")])
def test_the_other_modes_are_as_before(setup, mode, expected) -> None:
    # Guard tests: they keep the existing behavior and pass from the start.
    answer, _, _ = run(setup, provider(), "There are 7 trips.", **ON, family_value_guard_mode=mode)
    assert answer.text == expected


def test_another_number_in_the_answer_stops_the_guard_and_is_counted(setup) -> None:
    answer, line, trace = run_numbered(setup, "There are 7 trips.", family_value_guard_skip_numbered=True)
    assert answer.text == "There are 7 trips. At 06:10."
    assert line["counters"]["family_guarded"] == 0 and line["counters"]["family_guard_skipped"] == 1
    assert any(part.get("guard_skipped") for item in trace for part in item.get("parts", []))


def test_a_number_that_is_only_in_the_text_of_the_part_does_not_stop_the_guard(setup) -> None:
    answer, line, _ = run_numbered(setup, "There are 5 trips.", family_value_guard_skip_numbered=True,
                                   family_value_guard_mode="append")
    assert answer.text == f"There are 5 trips. {SENTENCE} At 06:10."
    assert line["counters"]["family_guarded"] == 1 and line["counters"]["family_guard_skipped"] == 0


def test_an_answer_without_a_number_is_guarded_even_with_the_rule_on(setup) -> None:
    answer, line, _ = run_numbered(setup, "There are many trips.", family_value_guard_skip_numbered=True,
                                   family_value_guard_mode="value")
    assert answer.text == "There are many trips. (12) At 06:10." and line["counters"]["family_guard_skipped"] == 0


def test_keys_that_are_not_numbers_are_not_covered_by_the_rule(setup) -> None:
    answer, line, _ = run(setup, provider(), "There are 7 trips.", **ON, family_value_guard_skip_numbered=True)
    assert answer.text == f"{SENTENCE} At 06:10." and line["counters"]["family_guarded"] == 1
    assert line["counters"]["family_guard_skipped"] == 0


def test_with_the_rule_off_the_guard_adds_as_before(setup) -> None:
    answer, line, _ = run_numbered(setup, "There are 7 trips.", family_value_guard_mode="append")
    assert answer.text == f"There are 7 trips. {SENTENCE} At 06:10."
    assert line["counters"]["family_guarded"] == 1 and "family_guard_skipped" not in line["counters"]


@pytest.mark.parametrize("answer, expected", [
    ("It is 2026-04-05 or 06:10.", set()), ("About 12.", {"12"}), ("It is 3,400 or 2.5 so.", {"3400", "2.5"})])
def test_the_number_reading_takes_whole_integers_and_decimals_only(answer, expected) -> None:
    from genai_skopje.families.by_part import _numbers
    assert _numbers(answer) == expected


def test_the_hash_leaves_the_skip_setting_out_while_it_is_false_and_holds_it_when_true() -> None:
    prompts = load_prompts()
    off = run_settings(family_gtfs=True)
    assert off.answering.family_value_guard_skip_numbered is False
    on = replace(off, answering=replace(off.answering, family_value_guard_skip_numbered=True))
    assert on.run_hash(prompts.hashes) != off.run_hash(prompts.hashes)
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    kept = {name: value for name, value in asdict(off.answering).items()
            if name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered",
                            "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note", *others)
            and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    assert off.run_hash(prompts.hashes) == settings_hash(
        {"model": off.model, "answering": kept, "packing": off.packing, "retrieval": off.retrieval,
         "readers": off.readers, "tools": off.tools, "prompts": off.prompt_hashes(prompts.hashes),
         "vision": off.vision})
