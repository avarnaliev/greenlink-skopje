"""The limits of the plan contract: settings.toml of the tools package, with [tools] of config.local.toml over them
(#678 plan, 19.11.2026)."""

from dataclasses import fields
from pathlib import Path

import pytest

from genai_skopje.config import ConfigError
from genai_skopje.tools.config import ToolSettings, load_tool_settings


def write(path: Path, body: str) -> Path:
    path.write_text("[tools]\n" + body + "\n", encoding="utf-8")
    return path


def test_the_defaults_are_the_plan_values() -> None:
    settings = load_tool_settings()

    assert (settings.plan_max_steps, settings.plan_max_id_chars, settings.plan_max_text_chars,
            settings.plan_max_decimals, settings.plan_max_answer_steps, settings.error_max_closest,
            settings.catalogue_note_chars, settings.scalar_max_values, settings.table_max_values,
            settings.table_max_keys, settings.error_wanted_chars, settings.geometry_max_items,
            settings.geometry_max_vertices, settings.catalogue_min_note_words) == (
                12, 8, 120, 6, 4, 5, 80, 100000, 100000, 100000, 60, 100000, 500000, 4)
    assert (settings.chars_per_token, settings.token_margin) == (3.5, 0.15)
    assert (settings.catalogue_max_tokens, settings.catalogue_max_sheets, settings.catalogue_max_block_rows,
            settings.catalogue_title_rows, settings.catalogue_title_max_chars, settings.catalogue_label_max_chars,
            settings.catalogue_max_markers) == (6000, 40, 500, 10, 600, 120, 16)
    assert (settings.header_max_rows, settings.header_group_max_chars, settings.row_label_max_columns,
            settings.header_repeat_max_kinds, settings.header_scan_max_rows, settings.sheet_max_cells) == (
        3, 60, 5, 50, 50, 200000)
    assert (settings.header_min_fill_share, settings.header_min_text_share,
            settings.header_repeat_min_share) == (0.5, 0.6, 0.5)
    assert (settings.header_min_columns, settings.sheet_max_merges) == (2, 5000)


def test_every_setting_has_a_default() -> None:
    assert {item.name for item in fields(ToolSettings)} == set(vars(load_tool_settings()))


def test_a_missing_config_file_gives_the_defaults(tmp_path: Path) -> None:
    assert load_tool_settings(tmp_path / "absent.toml") == load_tool_settings()


def test_the_local_config_overrides_one_limit(tmp_path: Path) -> None:
    settings = load_tool_settings(write(tmp_path / "config.local.toml",
                                        "plan_max_steps = 6\nchars_per_token = 4\nheader_min_fill_share = 1"))

    assert (settings.plan_max_steps, settings.chars_per_token, settings.header_min_fill_share) == (6, 4.0, 1.0)
    assert isinstance(settings.chars_per_token, float) and settings.plan_max_id_chars == 8


def test_an_unknown_setting_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unknown tools setting"):
        load_tool_settings(write(tmp_path / "config.local.toml", "plan_max_stepz = 6"))


@pytest.mark.parametrize("name", [item.name for item in fields(ToolSettings) if item.type is int])
@pytest.mark.parametrize("value", ["true", "1.5", '"3"'])
def test_a_limit_is_a_whole_number(tmp_path: Path, name: str, value: str) -> None:
    with pytest.raises(ConfigError, match="whole number"):
        load_tool_settings(write(tmp_path / "config.local.toml", f"{name} = {value}"))


@pytest.mark.parametrize("name", [item.name for item in fields(ToolSettings)
                                  if item.type is int and item.name != "plan_max_decimals"])
def test_a_limit_is_above_zero(tmp_path: Path, name: str) -> None:
    assert getattr(load_tool_settings(write(tmp_path / "config.local.toml", f"{name} = 1")), name) == 1
    with pytest.raises(ConfigError, match="above 0"):
        load_tool_settings(write(tmp_path / "config.local.toml", f"{name} = 0"))


def test_decimals_may_be_zero_but_not_below(tmp_path: Path) -> None:
    assert load_tool_settings(write(tmp_path / "config.local.toml", "plan_max_decimals = 0")).plan_max_decimals == 0
    with pytest.raises(ConfigError, match="0 or more"):
        load_tool_settings(write(tmp_path / "config.local.toml", "plan_max_decimals = -1"))


def test_a_token_margin_of_zero_is_allowed(tmp_path: Path) -> None:
    assert load_tool_settings(write(tmp_path / "config.local.toml", "token_margin = 0")).token_margin == 0.0


@pytest.mark.parametrize("body, words", [
    ("chars_per_token = 0", "above 0"),
    ("chars_per_token = false", "a number"),
    ("token_margin = -0.01", "0 or more"),
    ('token_margin = "x"', "a number"),
    ("header_min_fill_share = 0", "above 0 and at most 1"),
    ("header_min_text_share = 1.01", "above 0 and at most 1"),
    ("header_min_text_share = true", "a number"),
    ("header_repeat_min_share = 0", "above 0 and at most 1"),
])
def test_a_bad_float_setting_is_a_config_error(tmp_path: Path, body: str, words: str) -> None:
    with pytest.raises(ConfigError, match=words):
        load_tool_settings(write(tmp_path / "config.local.toml", body))


def test_a_tools_entry_that_is_no_table_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "config.local.toml"
    path.write_text("tools = 3\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="must be a table"):
        load_tool_settings(path)
