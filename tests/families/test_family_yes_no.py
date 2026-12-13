"""A yes/no part (1.12.2026, experiment): with family_yes_no_first on, a part whose first word is an auxiliary verb gets
a note to start with Yes or No. The program never writes Yes or No itself. Off by default; nothing changes."""

from dataclasses import asdict, replace

import pytest

from answering.answerfixtures import chat, run_settings
from genai_skopje.answering.config import PROVIDER_PREFIXES, families_on
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import settings_hash
from genai_skopje.families import by_part
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import MenuProvider, kinds_reply, part_reply, prompts_sent, setup  # noqa: F401

NOTE = "This part asks yes or no: start the answer with Yes or No, then the value that shows it."
SHORT = "Answer with the value asked for and at most one short sentence; do not list other facts."
NAMES = ("family_yes_no_first", "family_yes_no_words", "family_yes_no_note")
WORDS = ("is", "does", "can")


@pytest.mark.parametrize("text, expected", [
    ("Is the trip on the date?", True),
    ("Does the trip stop here?", True),
    ("  \"Is the trip long?\"", True),
    ("(Can it run late?)", True),
    ("DOES it run?", True),
    ("How many trips run on the date?", False),
    ("Which route does the trip belong to?", False),
    ("Island trips?", False),
    ("", False),
    ("???", False),
])
def test_a_part_is_yes_no_when_its_first_word_is_a_listed_verb(text, expected) -> None:
    assert by_part.is_yes_no(text, WORDS) is expected


def run(setup, **answering):
    return setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                 chat(part_reply("Yes, there are 12 trips.", "F1")),
                 chat(part_reply("The first departure is at 06:10.", "F2")),
                 text="Is the trip on the date? What are the departure times of the trip?", **answering)


def test_with_the_rule_on_only_the_yes_no_part_gets_the_note_and_it_is_counted(setup) -> None:
    _, line, _ = run(setup, family_yes_no_first=True)
    first, second = prompts_sent(setup)[1:]
    assert NOTE in first and NOTE not in second and "Times past 24:00:00 are on the next day." in first
    assert line["counters"]["family_yes_no_parts"] == 1


def test_the_note_comes_after_the_short_note_when_both_are_on(setup) -> None:
    run(setup, family_yes_no_first=True, family_short_answer=True)
    first, second = prompts_sent(setup)[1:]
    assert first.index(SHORT) < first.index(NOTE) and SHORT in second and NOTE not in second


def test_a_part_that_asks_how_many_gets_no_note_and_the_count_is_zero(setup) -> None:
    _, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                       chat(part_reply("There are 12 trips.", "F1")), chat(part_reply("Route R7.", "F1")),
                       text="How many trips run on the date? Which route has the trip?", family_yes_no_first=True)
    assert all(NOTE not in sent for sent in prompts_sent(setup)[1:])
    assert line["counters"]["family_yes_no_parts"] == 0


def test_with_the_rule_off_the_prompt_and_the_counters_are_as_before(setup) -> None:
    _, line, _ = run(setup)
    assert all("yes or no" not in sent for sent in prompts_sent(setup)[1:])
    assert "family_yes_no_parts" not in line["counters"]


def test_the_hash_leaves_the_yes_no_settings_out_while_the_rule_is_off_and_holds_them_when_it_is_on() -> None:
    prompts = load_prompts()
    off = run_settings(family_gtfs=True)
    assert not off.answering.family_yes_no_first and families_on(off.answering)
    twin = replace(off, answering=replace(off.answering, family_yes_no_note="another", family_yes_no_words=("is",)))
    assert twin.run_hash(prompts.hashes) == off.run_hash(prompts.hashes)
    on = replace(off, answering=replace(off.answering, family_yes_no_first=True))
    assert on.run_hash(prompts.hashes) != off.run_hash(prompts.hashes)
    assert replace(on, answering=replace(on.answering, family_yes_no_note="another")).run_hash(prompts.hashes) \
        != on.run_hash(prompts.hashes)
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    kept = {name: value for name, value in asdict(off.answering).items()
            if name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered",
                            "family_short_answer", "family_short_note", "family_short_max_chars", *NAMES, *others)
            and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    assert off.run_hash(prompts.hashes) == settings_hash(
        {"model": off.model, "answering": kept, "packing": off.packing, "retrieval": off.retrieval,
         "readers": off.readers, "tools": off.tools, "prompts": off.prompt_hashes(prompts.hashes),
         "vision": off.vision})
