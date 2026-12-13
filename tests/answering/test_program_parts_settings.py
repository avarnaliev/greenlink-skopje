"""The settings of the program's parts and ops (phases 2 and 3, experiment of 29.11.2026): the switch
sql_program_parts, off by default, its limits, and its prompts, counted in the run's hashes only when it can run."""

from pathlib import Path

import pytest

import genai_skopje.answering.prompts as prompt_files
from genai_skopje.answering.config import load_answering_settings, load_run_settings
from genai_skopje.answering.prompts import PROMPT_NAMES, load_prompts
from genai_skopje.config import ConfigError


def _local(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(f"[answering]\n{text}\n", encoding="utf-8")
    return path


def test_the_switch_is_off_by_default_with_one_call_and_one_retry_and_three_candidates() -> None:
    settings = load_answering_settings()

    assert settings.sql_program_parts is False
    assert settings.program_parts_attempts == 2
    assert settings.program_parts_max_candidates == 3
    assert 0 < settings.program_parts_max_tokens <= 300
    assert "its" in settings.program_parts_references and "their" in settings.program_parts_references
    assert "give" in settings.program_parts_requests
    assert "percentage" in settings.program_parts_percent_words


@pytest.mark.parametrize(("name", "value"), [("program_parts_attempts", 3), ("program_parts_attempts", 0),
                                             ("program_parts_max_candidates", 4),
                                             ("program_parts_max_candidates", 0),
                                             ("program_parts_max_tokens", 12001)])
def test_a_limit_outside_its_range_is_refused(tmp_path: Path, name: str, value: int) -> None:
    with pytest.raises(ConfigError, match=rf"{name} must be (at most|above)"):
        load_answering_settings(_local(tmp_path, f"{name} = {value}"))


@pytest.mark.parametrize(("name", "value"), [("program_parts_attempts", 1), ("program_parts_max_candidates", 1)])
def test_the_lowest_limit_is_taken(tmp_path: Path, name: str, value: int) -> None:
    assert getattr(load_answering_settings(_local(tmp_path, f"{name} = {value}")), name) == value


def test_the_prompts_of_the_phases_are_read() -> None:
    prompts = load_prompts()

    assert set(prompt_files.PROGRAM_PARTS_PROMPTS) <= set(PROMPT_NAMES)
    assert prompts.fields("understand_parts_system") == set()
    assert prompts.fields("understand_parts_split") == {"question", "options", "attempt", "attempts", "previous"}
    assert prompts.fields("understand_parts_ops") == {"question", "parts", "options", "ops", "attempt", "attempts",
                                                      "previous"}
    assert prompts.fields("understand_parts_block") == {"count", "parts"}


def test_the_prompts_count_in_the_hashes_only_when_the_switch_is_on(tmp_path: Path) -> None:
    hashes = dict(load_prompts().hashes)
    names = prompt_files.PROGRAM_PARTS_PROMPTS
    base = "agent = true\nsql_agent = true\nsql_understand = true"
    on = load_run_settings(_local(tmp_path, f"{base}\nsql_program_parts = true")).prompt_hashes(hashes)
    off = load_run_settings(_local(tmp_path, base)).prompt_hashes(hashes)
    no_phase = load_run_settings(_local(tmp_path, "agent = true\nsql_agent = true\nsql_understand = false\n"
                                                  "sql_program_parts = true")).prompt_hashes(hashes)

    assert all(name in on for name in names)
    assert not any(name in off for name in names)
    assert not any(name in no_phase for name in names)
    assert {name: value for name, value in on.items() if name not in names} == off
