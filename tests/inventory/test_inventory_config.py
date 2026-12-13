"""The settings of the inventory family: the defaults, the checks, and that with its flag off nothing of it changes the
run (the run hash is the one without the family's settings)."""

from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import (FAMILY_FLAGS, PROVIDER_PREFIXES, families_on, load_answering_settings,
                                           load_run_settings)
from genai_skopje.budget import settings_hash
from genai_skopje.config import ConfigError

_INVENTORY = "inventory_"
_OTHER_FAMILY = ("family_", "gtfs_")


def local(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(text, encoding="utf-8")
    return path


def changed(value: object) -> object:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, tuple):
        return (*value, "extra")
    return f"{value} changed"


def test_the_flag_is_in_the_family_flags_and_off_by_default() -> None:
    settings = load_answering_settings(None)
    assert "family_inventory" in FAMILY_FLAGS and settings.family_inventory is False
    assert families_on(settings) is False
    assert families_on(replace(settings, family_inventory=True)) is True


def test_the_defaults_of_the_inventory_settings() -> None:
    settings = load_answering_settings(None)
    assert (settings.inventory_min_records, settings.inventory_code_max_values) == (20, 12)
    assert (settings.inventory_min_value_letters, settings.inventory_negation_window) == (4, 3)
    assert settings.inventory_key_words == ("code", "id", "key", "ref", "number", "no")
    assert settings.inventory_positive_words == ("positive",) and settings.inventory_zero_words == ("zero", "zeros")
    assert "maximum" in settings.inventory_max_words and "minimum" in settings.inventory_min_words
    assert "blank" in settings.inventory_blank_words and "mean" in settings.inventory_mean_words


def test_a_word_list_is_lower_cased_without_repeats_and_an_empty_word_is_an_error(tmp_path: Path) -> None:
    found = load_answering_settings(local(tmp_path, '[answering]\ninventory_max_words = ["Top", "top", "Peak"]\n'))
    assert found.inventory_max_words == ("top", "peak")
    with pytest.raises(ConfigError):
        load_answering_settings(local(tmp_path, '[answering]\ninventory_zero_words = [""]\n'))


@pytest.mark.parametrize("line", ["inventory_min_records = 0", "inventory_code_max_values = true",
                                  "inventory_min_value_letters = 2.5", 'inventory_notes = ""',
                                  'family_inventory = "yes"'])
def test_a_wrong_value_is_an_error(tmp_path: Path, line: str) -> None:
    with pytest.raises(ConfigError):
        load_answering_settings(local(tmp_path, f"[answering]\n{line}\n"))


def test_the_run_hash_with_every_family_off_holds_no_setting_of_a_family() -> None:
    settings = load_run_settings(None)
    plain = {name: value for name, value in asdict(settings.answering).items()
             if not name.startswith(("family_", "sql_audit_notes", *PROVIDER_PREFIXES.values()))}
    expected = settings_hash({"model": settings.model, "answering": plain, "packing": settings.packing,
                              "retrieval": settings.retrieval, "readers": settings.readers, "tools": settings.tools,
                              "prompts": settings.prompt_hashes({}), "vision": settings.vision})
    assert settings.run_hash({}) == expected


def test_with_every_family_off_no_inventory_setting_changes_the_run_hash() -> None:
    settings = load_run_settings(None)
    names = [item.name for item in fields(settings.answering) if item.name.startswith(_INVENTORY)]
    assert len(names) == 25
    for name in names:
        other = replace(settings, answering=replace(settings.answering,
                                                    **{name: changed(getattr(settings.answering, name))}))
        assert other.run_hash({}) == settings.run_hash({}), name


def test_with_only_gtfs_on_the_run_hash_is_the_one_without_the_inventory_family() -> None:
    settings = load_run_settings(None)
    gtfs = replace(settings, answering=replace(settings.answering, family_gtfs=True))
    names = [item.name for item in fields(settings.answering) if item.name.startswith(_INVENTORY)]
    for name in names:
        other = replace(gtfs, answering=replace(gtfs.answering, **{name: changed(getattr(gtfs.answering, name))}))
        assert other.run_hash({}) == gtfs.run_hash({}), name
    others = {flag: prefix for flag, prefix in PROVIDER_PREFIXES.items() if flag != "family_gtfs"}
    kept = {name: value for name, value in asdict(gtfs.answering).items()
            if name not in ("family_program_answer", "family_answer_mode", "family_answer_program_providers", "family_select_model_first", "family_program_max_chars", "family_program_cut_words", "family_program_sure_only", "family_value_guard_need", "family_value_guard_skip_numbered", "family_short_answer", "family_short_note", "family_short_max_chars", "family_yes_no_first", "family_yes_no_words", "family_yes_no_note", *others)
            and not name.startswith((*others.values(), *(f"{flag}_" for flag in others), "sql_audit_notes"))}
    expected = settings_hash({"model": gtfs.model, "answering": kept, "packing": gtfs.packing,
                              "retrieval": gtfs.retrieval, "readers": gtfs.readers, "tools": gtfs.tools,
                              "prompts": gtfs.prompt_hashes({}), "vision": gtfs.vision})
    assert gtfs.run_hash({}) == expected


def test_with_the_inventory_family_on_its_settings_and_its_flag_are_part_of_the_hash() -> None:
    settings = load_run_settings(None)
    on = replace(settings, answering=replace(settings.answering, family_inventory=True))
    assert on.run_hash({}) != settings.run_hash({})
    other = replace(on, answering=replace(on.answering, inventory_min_records=21))
    assert other.run_hash({}) != on.run_hash({})


def test_with_the_inventory_family_on_and_gtfs_off_the_gtfs_settings_are_not_part_of_the_hash() -> None:
    settings = load_run_settings(None)
    on = replace(settings, answering=replace(settings.answering, family_inventory=True))
    other = replace(on, answering=replace(on.answering, gtfs_pick_max_tokens=on.answering.gtfs_pick_max_tokens + 1))
    assert other.run_hash({}) == on.run_hash({})
