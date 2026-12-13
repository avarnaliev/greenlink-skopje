"""The program answer refused (2.12.2026, experiment): with family_program_max_chars above 0 a program-written answer
longer than that is not used, and with family_program_cut_words a program-written answer whose last word is one of them
(a cut answer) is not used either; the question then goes the model way as when the program finds no fact. The counter
family_program_refused says why ("too_long" or "cut"), only when a rule fires. 0 and an empty list are the old
behaviour."""

from dataclasses import asdict, replace

import pytest

from answering.answerfixtures import chat, run_settings
from genai_skopje.answering.config import PROVIDER_PREFIXES
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.budget import settings_hash
from genai_skopje.gtfs.facts import RowRef
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import MenuProvider, fact, kinds_reply, part_reply, setup  # noqa: F401
from test_family_program import CachingProvider, PROGRAM, SELECT

TEXT = "trips on the date is 12. first departure is 06:10."
WORDS = ("and", "or", "of", "the", "to")
# The list suggested in settings.toml (a test constant mirroring the comment there).
SUGGESTED = ("and", "or", "of", "to", "the", "an", "in", "on", "for", "with", "by", "from", "at", "as")
MODEL_WAY = (chat(kinds_reply((1, ["count"]), (2, ["times"]))), chat(part_reply("There are 12 trips.", "F1")),
             chat(part_reply("The first departure is at 06:10.", "F2")))
MODEL_TEXT = "There are 12 trips. The first departure is at 06:10."


def ending(sentence: str) -> dict:
    return {"count": [fact("trips on the date", 12, RowRef("notes", 1))],
            "times": [fact("first departure", "06:10", RowRef("notes", 3), sentence=sentence)]}


def test_an_answer_exactly_at_the_limit_is_kept(setup) -> None:
    answer, line, _ = setup(MenuProvider(), **PROGRAM, family_program_max_chars=len(TEXT))
    assert answer.text == TEXT and setup.fake.bodies("/api/chat") == []
    assert line["counters"]["family_answer_mode"] == ["program"]
    assert "family_program_refused" not in line["counters"]


def test_an_answer_one_above_the_limit_goes_the_model_way_and_is_counted(setup) -> None:
    answer, line, trace = setup(MenuProvider(), *MODEL_WAY, **PROGRAM, family_program_max_chars=len(TEXT) - 1)
    assert answer.text == MODEL_TEXT
    counters = line["counters"]
    assert counters["family_answer_mode"] == ["model_fallback"] and counters["family_calls"] == 3
    assert counters["family_program_refused"] == ["too_long"]
    assert trace[0]["answer_mode"] == "model_fallback"


def test_select_mode_refuses_a_long_answer_too(setup) -> None:
    answer, line, _ = setup(MenuProvider(), chat(kinds_reply((1, ["count"]), (2, ["times"]))), *MODEL_WAY,
                            **SELECT, family_program_max_chars=10)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_answer_mode"] == ["model_fallback"] and line["counters"]["family_calls"] == 4
    assert line["counters"]["family_program_refused"] == ["too_long"]


@pytest.mark.parametrize("last", ["First departure is the", "First departure is of.", "First departure is THE."])
def test_an_answer_whose_last_word_is_in_the_list_is_cut_and_goes_the_model_way(setup, last) -> None:
    answer, line, _ = setup(MenuProvider(ending(last)), *MODEL_WAY, **PROGRAM, family_program_cut_words=WORDS)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_answer_mode"] == ["model_fallback"]
    assert line["counters"]["family_program_refused"] == ["cut"]


@pytest.mark.parametrize("last", ["First departure is 06:10", "First departure is 06:10.", "First departure is at noon",
                                  "The other first departure is"])
def test_an_answer_with_another_last_word_is_kept_with_or_without_a_full_stop(setup, last) -> None:
    answer, line, _ = setup(MenuProvider(ending(last)), **PROGRAM, family_program_cut_words=WORDS)
    assert answer.text.endswith(last if last.endswith(".") else last + ".") or answer.text.endswith(last)
    assert line["counters"]["family_answer_mode"] == ["program"] and setup.fake.bodies("/api/chat") == []
    assert "family_program_refused" not in line["counters"]


@pytest.mark.parametrize("last", ["The parcel lies in zone A.", "The parcel lies in zone A"])
def test_guard_the_suggested_list_keeps_an_answer_ending_in_a_one_letter_label(setup, last) -> None:
    # Guard test: passes from the start; "a" is not in the suggested list, so a label like "zone A" is not a cut.
    assert "a" not in SUGGESTED
    answer, line, _ = setup(MenuProvider(ending(last)), **PROGRAM, family_program_cut_words=SUGGESTED)
    assert answer.text.endswith(last) or answer.text.endswith(last + ".")
    assert line["counters"]["family_answer_mode"] == ["program"] and setup.fake.bodies("/api/chat") == []
    assert "family_program_refused" not in line["counters"]


def test_select_mode_refuses_a_cut_answer_too(setup) -> None:
    answer, line, _ = setup(MenuProvider(ending("First departure is to")),
                            chat(kinds_reply((1, ["count"]), (2, ["times"]))), *MODEL_WAY,
                            **SELECT, family_program_cut_words=WORDS)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_program_refused"] == ["cut"] and line["counters"]["family_calls"] == 4


def test_the_limit_is_checked_first_when_both_rules_fire(setup) -> None:
    _, line, _ = setup(MenuProvider(ending("First departure is the")), *MODEL_WAY, **PROGRAM,
                       family_program_max_chars=5, family_program_cut_words=WORDS)
    assert line["counters"]["family_program_refused"] == ["too_long"]


def test_zero_and_an_empty_list_keep_the_old_behaviour(setup) -> None:
    answer, line, _ = setup(MenuProvider(ending("First departure is the")), **PROGRAM, family_program_max_chars=0,
                            family_program_cut_words=())
    assert answer.text.endswith("First departure is the.") or answer.text.endswith("First departure is the")
    assert line["counters"]["family_answer_mode"] == ["program"] and setup.fake.bodies("/api/chat") == []
    assert "family_program_refused" not in line["counters"]


def test_model_mode_ignores_both_settings(setup) -> None:
    _, line, _ = setup(MenuProvider(), *MODEL_WAY, family_program_max_chars=5, family_program_cut_words=WORDS)
    assert "family_program_refused" not in line["counters"] and "family_answer_mode" not in line["counters"]


def test_the_model_way_after_a_refusal_gets_a_fresh_recognized_without_the_program_cache(setup) -> None:
    provider = CachingProvider()
    answer, line, _ = setup(provider, *MODEL_WAY, chat(part_reply("x.", "F1")), chat(part_reply("y.", "F2")),
                            **PROGRAM, family_program_max_chars=5)
    assert line["counters"]["family_program_refused"] == ["too_long"] and "family_fallback" not in line["counters"]
    first, second = provider.recognized
    assert first.cache and all(value is None for value in first.cache.values())
    assert second is not first and second.served and set(second.cache) == set(second.served)
    assert answer.text  # the model way answered, on its own object


def test_the_settings_are_off_by_default() -> None:
    answering = run_settings(family_gtfs=True).answering
    assert answering.family_program_max_chars == 0 and answering.family_program_cut_words == ()


def test_the_hash_leaves_both_settings_out_at_the_default_and_changes_when_set() -> None:
    prompts = load_prompts()
    base = run_settings(family_gtfs=True, family_answer_mode="program")

    def hashed(**changes):
        return replace(base, answering=replace(base.answering, **changes)).run_hash(prompts.hashes)

    # At the defaults the hash is the one computed with both fields absent from the section (mode "model", so the
    # other settings that hash leaves out are the same ones as in test_family_flow).
    gtfs = run_settings(family_gtfs=True)
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    left_out = ("family_program_answer", "family_answer_mode", "family_answer_program_providers",
                "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only",
                "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer",
                "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words",
                "family_yes_no_note", *others)
    answering = {name: value for name, value in asdict(gtfs.answering).items()
                 if name not in left_out
                 and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    assert gtfs.run_hash(prompts.hashes) == settings_hash(
        {"model": gtfs.model, "answering": answering, "packing": gtfs.packing, "retrieval": gtfs.retrieval,
         "readers": gtfs.readers, "tools": gtfs.tools, "prompts": gtfs.prompt_hashes(prompts.hashes),
         "vision": gtfs.vision})
    assert hashed(family_program_max_chars=200) != base.run_hash(prompts.hashes)
    assert hashed(family_program_cut_words=("and",)) != base.run_hash(prompts.hashes)
    assert hashed(family_program_max_chars=200) != hashed(family_program_cut_words=("and",))
