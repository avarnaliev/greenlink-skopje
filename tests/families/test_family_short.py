"""The short form of the part answers (1.12.2026, experiment): with family_short_answer on, the note reaches the part
prompt and the answer of a part is cut to whole sentences, before the value guard. Off by default; nothing changes."""

from dataclasses import asdict, replace

import pytest

from answering.answerfixtures import chat, run_settings
from genai_skopje.answering.config import PROVIDER_PREFIXES, families_on
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import settings_hash
from genai_skopje.families import by_part
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_guard import SENTENCE, provider
from test_family_parts import MenuProvider, good, kinds_reply, part_reply, prompts_sent, setup  # noqa: F401

NOTE = "Answer with the value asked for and at most one short sentence; do not list other facts."
NAMES = ("family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note")


@pytest.mark.parametrize("text, limit, expected", [
    ("There are 12 trips on the day. The first is at 06:10. The last is at 22:40.", 60,
     "There are 12 trips on the day. The first is at 06:10."),
    ("There are 12 trips on the day. The first is at 06:10.", 10, "There are 12 trips on the day."),
    ("A. B. C.", 8, "A. B. C."),
    ("It is 3.5 km long. It has e.g. two stops. Third one here.", 45, "It is 3.5 km long. It has e.g. two stops."),
    ("Is it 3.5 km? Yes it is.", 14, "Is it 3.5 km?"),
    ("One sentence only", 3, "One sentence only"),
    ("", 10, ""),
])
def test_the_cut_keeps_the_first_sentence_and_adds_whole_sentences_within_the_limit(text, limit, expected) -> None:
    assert by_part.shorten_answer(text, limit, ("etc",)) == expected


def test_the_cut_does_not_split_a_number_or_an_abbreviation() -> None:
    text = "The area is 3.5 ha, e.g. the pond. Next is 4.2."
    assert by_part.shorten_answer(text, 20, ()) == "The area is 3.5 ha, e.g. the pond."


def run(setup, **answering):
    return setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                 chat(part_reply("There are 12 trips. They run all day. Many are late.", "F1")),
                 chat(part_reply("The first departure is at 06:10.", "F2")), **answering)


def test_with_the_rule_on_the_note_reaches_the_part_prompt_and_the_answer_is_cut(setup) -> None:
    answer, _, _ = run(setup, family_short_answer=True, family_short_max_chars=40)
    first, second = prompts_sent(setup)[1:]
    assert NOTE in first and NOTE in second and "Times past 24:00:00 are on the next day." in first
    assert answer.text == "There are 12 trips. They run all day. The first departure is at 06:10." \
        or answer.text == "There are 12 trips. The first departure is at 06:10."
    assert "Many are late" not in answer.text


def test_with_the_rule_off_the_prompt_and_the_answer_are_exactly_as_before(setup) -> None:
    answer, _, _ = run(setup, family_short_max_chars=10)
    assert all("at most one short sentence" not in sent for sent in prompts_sent(setup)[1:])
    assert answer.text == "There are 12 trips. They run all day. Many are late. The first departure is at 06:10."


def test_the_cut_comes_before_the_value_guard_so_an_appended_sentence_stays(setup) -> None:
    prov = provider()
    answer, _, _ = setup(prov, chat(kinds_reply((1, ["count"]), (2, ["times"]))),
                         chat(part_reply("There are 12 trips. Extra words here.", "F1")),
                         chat(part_reply("At 06:10.", "F3")), family_short_answer=True, family_short_max_chars=10,
                         family_value_guard=True, family_value_guard_top=True, family_value_guard_mode="append",
                         family_value_guard_need="all")
    assert answer.text == f"There are 12 trips. {SENTENCE} At 06:10."


def test_the_hash_leaves_the_short_settings_out_while_the_rule_is_off_and_holds_them_when_it_is_on() -> None:
    prompts = load_prompts()
    off = run_settings(family_gtfs=True)
    assert not off.answering.family_short_answer and families_on(off.answering)
    twin = replace(off, answering=replace(off.answering, family_short_note="another", family_short_max_chars=99))
    assert twin.run_hash(prompts.hashes) == off.run_hash(prompts.hashes)
    on = replace(off, answering=replace(off.answering, family_short_answer=True))
    assert on.run_hash(prompts.hashes) != off.run_hash(prompts.hashes)
    assert replace(on, answering=replace(on.answering, family_short_max_chars=99)).run_hash(prompts.hashes) \
        != on.run_hash(prompts.hashes)
    # Off, the hash is the one with the three settings left out of the section.
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    kept = {name: value for name, value in asdict(off.answering).items()
            if name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", *NAMES, *others)
            and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    assert off.run_hash(prompts.hashes) == settings_hash(
        {"model": off.model, "answering": kept, "packing": off.packing, "retrieval": off.retrieval,
         "readers": off.readers, "tools": off.tools, "prompts": off.prompt_hashes(prompts.hashes),
         "vision": off.vision})
