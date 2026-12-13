"""The limits of packing: settings.toml of the packing package, with [packing] of config.local.toml over them
(package V2 plan, 16.11.2026)."""

from dataclasses import fields
from pathlib import Path

import pytest

from genai_skopje.config import ConfigError
from genai_skopje.packing.config import PackingSettings, load_packing_settings


def write(path: Path, body: str) -> Path:
    path.write_text("[packing]\n" + body + "\n", encoding="utf-8")
    return path


def test_the_defaults_are_the_plan_values() -> None:
    settings = load_packing_settings()

    assert (settings.chars_per_token, settings.token_margin) == (3.5, 0.15)
    assert (settings.evidence_max_tokens, settings.guide_max_tokens, settings.piece_max_tokens,
            settings.cut_window_chars, settings.catalogue_max_tokens) == (4800, 1000, 500, 240, 600)
    assert (settings.overview_max_sheets, settings.overview_max_tokens, settings.overview_title_rows,
            settings.overview_title_max_chars, settings.overview_label_max_chars) == (2, 1500, 3, 200, 40)
    assert (settings.header_min_fill_share, settings.header_min_text_share, settings.sheet_max_cells) == (
        0.5, 0.6, 200000)
    # Its own share for a repeated header (the owner's decision of 16.11.2026).
    assert settings.header_repeat_min_share == 0.5
    # Review round 4, 16.11.2026: the bound of the scan below a header candidate, and the cells of a hit row.
    assert (settings.header_scan_max_rows, settings.hit_row_max_cells) == (50, 40)
    # Review round 6, 16.11.2026: the kinds of header that share one (column, heading).
    assert settings.header_repeat_max_kinds == 50
    assert (settings.projection_max_columns, settings.projection_max_rows, settings.claim_max_chars,
            settings.max_evidence_lines, settings.fallback_max_lines, settings.fallback_min_digits) == (
        6, 60, 200, 12, 3, 3)
    assert (settings.follow_up_max_rounds, settings.follow_up_max_requests, settings.follow_up_max_cells,
            settings.follow_up_max_tokens) == (2, 3, 12, 2000)


def test_a_missing_file_or_none_gives_the_defaults(tmp_path: Path) -> None:
    assert load_packing_settings(tmp_path / "absent.toml") == load_packing_settings(None)


def test_a_local_value_overrides_its_default(tmp_path: Path) -> None:
    settings = load_packing_settings(write(tmp_path / "c.toml", "evidence_max_tokens = 900\nchars_per_token = 4\n"
                                                                "header_min_fill_share = 1"))

    assert (settings.evidence_max_tokens, settings.chars_per_token, settings.header_min_fill_share) == (900, 4.0, 1.0)
    assert isinstance(settings.chars_per_token, float) and settings.guide_max_tokens == 1000


def test_a_whole_number_of_1_is_the_smallest_limit(tmp_path: Path) -> None:
    assert load_packing_settings(write(tmp_path / "c.toml", "follow_up_max_rounds = 1")).follow_up_max_rounds == 1


def test_a_token_margin_of_0_is_no_margin(tmp_path: Path) -> None:
    assert load_packing_settings(write(tmp_path / "c.toml", "token_margin = 0")).token_margin == 0.0


def test_other_tables_of_the_local_file_are_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('[paths]\ndata_dir = "x"\n[retrieval]\ntop_k = 3\n', encoding="utf-8")

    assert load_packing_settings(path) == load_packing_settings()


@pytest.mark.parametrize("body, words", [
    ("unknown_limit = 3", r"unknown packing setting\(s\) unknown_limit"),
    ("evidence_max_tokens = 0", "above 0"),
    ("evidence_max_tokens = -5", "above 0"),
    ("evidence_max_tokens = 2.5", "whole number"),
    ("evidence_max_tokens = true", "whole number"),
    ('evidence_max_tokens = "9"', "whole number"),
    ("chars_per_token = 0", "above 0"),
    ("chars_per_token = false", "a number"),
    ("token_margin = -0.01", "0 or more"),
    ('token_margin = "x"', "a number"),
    ("header_min_fill_share = 0", "above 0 and at most 1"),
    ("header_min_text_share = 1.01", "above 0 and at most 1"),
    ("header_min_text_share = true", "a number"),
    ("header_repeat_min_share = 0", "above 0 and at most 1"),
    ("header_repeat_max_kinds = 0", "above 0"),
])
def test_a_bad_local_value_is_a_config_error(tmp_path: Path, body: str, words: str) -> None:
    with pytest.raises(ConfigError, match=words):
        load_packing_settings(write(tmp_path / "c.toml", body))


def test_packing_must_be_a_table(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("packing = 3\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="must be a table"):
        load_packing_settings(path)


def test_every_setting_has_a_default() -> None:
    assert {item.name for item in fields(PackingSettings)} == set(vars(load_packing_settings()))
