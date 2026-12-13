"""The sets of pathway modes a Context or a guide defines, read by the program without a model (01.12.2026)."""

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.gtfs.facts import ModeSet
from genai_skopje.gtfs.modes import ALL_MODES, default_set, mode_of_word, part_sets, read_models

CFG = load_answering_settings()
TEXT = ("The ramp-only scheme allows modes 1 and 3; the open scheme allows every mode. "
        "Dropping escalators removes mode 4. Take the ramp-only scheme unless specified.")


def names(models) -> dict[str, frozenset[int]]:
    return {item.name: item.modes for item in models.sets}


def test_a_named_set_a_set_of_all_modes_and_the_derived_sets() -> None:
    models = read_models(TEXT, CFG)
    found = names(models)
    assert found["ramp-only"] == frozenset({1, 3}) and found["open"] == ALL_MODES
    # The set that has mode 4 loses it; the one that never had it gives no derived set.
    assert found["open without escalators"] == ALL_MODES - {4} and "ramp-only without escalators" not in found
    assert models.default == "ramp-only" and default_set(models) == ModeSet("ramp-only", frozenset({1, 3}))


def test_the_name_may_follow_the_word_for_a_model_and_a_list_has_no_words() -> None:
    models = read_models("Profile quiet route permits 1,6,7.", CFG)
    assert names(models) == {"quiet route": frozenset({1, 6, 7})}
    assert models.default == "" and default_set(models) is None


def test_modes_outside_the_reference_are_dropped_and_a_set_with_none_is_not_one() -> None:
    models = read_models("The wide scheme allows modes 2, 9 and 0. The empty scheme allows modes 8.", CFG)
    assert names(models) == {"wide": frozenset({2})}


def test_a_sentence_without_a_verb_a_word_for_a_model_or_a_list_defines_nothing() -> None:
    for text in ("The wide scheme is nice.", "The wide thing allows modes 1.", "The wide scheme allows nothing.", "",
                 "Allows modes 1 and 2."):
        assert read_models(text, CFG) == read_models("", CFG)
    assert read_models("Dropping lifts removes nothing.", CFG).sets == ()


def test_a_removal_with_no_number_uses_the_mode_of_the_word() -> None:
    models = read_models("The wide scheme allows modes 1, 4 and 5. Excluding escalators removes them.", CFG)
    assert names(models)["wide without escalators"] == frozenset({1, 5})
    assert mode_of_word("Escalators", CFG) == 4 and mode_of_word("gizmo", CFG) is None


def test_the_clause_with_the_word_for_a_model_is_read_and_the_apostrophes_are_plain() -> None:
    models = read_models("Note, the walker’s scheme permits modes 1 and 2.", CFG)
    assert names(models) == {"walker's": frozenset({1, 2})}


def test_a_part_asks_for_the_set_it_names_the_derived_set_and_those_that_lack_the_mode() -> None:
    models = read_models(TEXT + " The flat scheme allows modes 1, 5.", CFG)
    assert [item.name for item in part_sets("by the flat scheme only", models, CFG)] == ["flat"]
    chosen = part_sets("walk without escalators", models, CFG)
    assert [item.name for item in chosen][:1] == ["open without escalators"]
    assert {item.name for item in chosen} == {"open without escalators", "ramp-only", "flat"}
    assert [item.name for item in part_sets("walk without lifts", models, CFG)] == ["ramp-only"]
    assert part_sets("without any limit", models, CFG) == [None]
    assert part_sets("with all modes open", models, CFG) == [None]
    assert part_sets("plain walk", models, CFG) == []


def test_a_model_without_a_name_an_exclusion_without_a_word_and_a_default_of_no_known_set_give_nothing() -> None:
    models = read_models("Scheme permits modes 1. The wide scheme allows modes 1 and 2. Excluding removes mode 2. "
                         "Everything is the default.", CFG)
    assert names(models) == {"wide": frozenset({1, 2})} and models.default == ""
