"""The settings of the fair scorer: [scoring] of settings.toml, with [scoring] of config.local.toml over them
(package P1 plan, 17.11.2026)."""

from dataclasses import fields
from pathlib import Path

import pytest

from genai_skopje.config import ConfigError
from genai_skopje.scoring import ScoringSettings, load_scoring_settings


def write(path: Path, body: str) -> Path:
    path.write_text("[scoring]\n" + body + "\n", encoding="utf-8")
    return path


def test_the_defaults_are_the_plan_values() -> None:
    settings = load_scoring_settings()

    assert settings.decrease_words == ("decreased", "decrease", "fell", "fall", "dropped", "declined", "down", "lower",
                                       "reduced")
    assert settings.increase_words == ("increased", "increase", "rose", "rise", "grew", "up", "higher", "gained")
    assert settings.magnitude_only_credit == 0.5
    # Review round 1 (the owner's decision of 17.11.2026).
    assert settings.comparative_words == ("lower", "higher")
    assert settings.comparative_link_words == ("by",)
    assert settings.sign_stop_words == ("to", "than", "from", "of")
    # Review round 2 (the owner's decision of 17.11.2026).
    assert settings.number_token_separators == ("/", "-", "\N{EN DASH}", ".")


@pytest.mark.parametrize("body, message", [
    ("number_token_separators = []", "must be a non-empty list of single characters"),
    ("number_token_separators = ['//']", "must be a non-empty list of single characters"),
    ("number_token_separators = ['/', 'x']", "must be a non-empty list of single characters"),
    ("number_token_separators = ['5']", "must be a non-empty list of single characters"),
    ("number_token_separators = [' ']", "must be a non-empty list of single characters"),
    ("number_token_separators = '/'", "must be a non-empty list of single characters"),
], ids=["empty", "two-characters", "letter", "digit", "space", "not-a-list"])
def test_a_separator_must_be_one_character_that_is_no_letter_digit_or_space(tmp_path: Path, body: str,
                                                                              message: str) -> None:
    with pytest.raises(ConfigError, match=f"number_token_separators {message}"):
        load_scoring_settings(write(tmp_path / "c.toml", body))


def test_a_missing_file_or_none_gives_the_defaults(tmp_path: Path) -> None:
    assert load_scoring_settings(tmp_path / "absent.toml") == load_scoring_settings(None)


def test_a_local_value_overrides_its_default(tmp_path: Path) -> None:
    settings = load_scoring_settings(write(tmp_path / "c.toml", "magnitude_only_credit = 0.25\n"
                                                                "decrease_words = ['Shrank', 'lower']"))

    assert (settings.magnitude_only_credit, settings.decrease_words) == (0.25, ("shrank", "lower"))
    assert settings.increase_words == load_scoring_settings().increase_words


@pytest.mark.parametrize("body", [
    "decrease_words = ['fell', 'went down', 'lower']", "sign_stop_words = ['up to']", "increase_words = ['up\\tby']",
], ids=["space", "stop-phrase", "tab"])
def test_a_value_of_several_words_is_refused(tmp_path: Path, body: str) -> None:
    # Review round 1: a value with a space never matches, since the text is read one word at a time.
    with pytest.raises(ConfigError, match="is not one word"):
        load_scoring_settings(write(tmp_path / "c.toml", body))


@pytest.mark.parametrize("body", [
    "comparative_words = ['smaller']", "decrease_words = ['fell']", "increase_words = ['rose']",
], ids=["unknown-comparative", "lower-left-out", "higher-left-out"])
def test_a_comparative_must_be_a_decrease_or_an_increase_word(tmp_path: Path, body: str) -> None:
    # Review round 1: "7.5 lower" takes its sign from the word lists, so a comparative outside them never signs.
    with pytest.raises(ConfigError, match="comparative_words: .* is in neither decrease_words nor increase_words"):
        load_scoring_settings(write(tmp_path / "c.toml", body))


def test_other_tables_of_the_local_file_are_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('[paths]\ndata_dir = "x"\n[readers]\nsniff_bytes = 10\n', encoding="utf-8")

    assert load_scoring_settings(path) == load_scoring_settings()


@pytest.mark.parametrize("body, message", [
    ("magnitude_only = 0.5", r"unknown scoring setting\(s\) magnitude_only"),
    ("decrease_words = []", "decrease_words must be a non-empty list of words"),
    ("increase_words = []", "increase_words must be a non-empty list of words"),
    ("increase_words = ['up', '']", "increase_words must be a non-empty list of words"),
    ("increase_words = [1]", "increase_words must be a non-empty list of words"),
    ("increase_words = 'up'", "increase_words must be a non-empty list of words"),
    ("magnitude_only_credit = -0.01", "magnitude_only_credit must be from 0 to 1"),
    ("magnitude_only_credit = 1.01", "magnitude_only_credit must be from 0 to 1"),
    ("magnitude_only_credit = true", "magnitude_only_credit must be a number"),
    ("magnitude_only_credit = '0.5'", "magnitude_only_credit must be a number"),
    ("comparative_words = []", "comparative_words must be a non-empty list of words"),
    ("comparative_link_words = []", "comparative_link_words must be a non-empty list of words"),
    ("sign_stop_words = []", "sign_stop_words must be a non-empty list of words"),
], ids=lambda value: value.split(" ")[0] if " = " in value else None)
def test_a_wrong_value_is_a_config_error(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_scoring_settings(write(tmp_path / "c.toml", body))


@pytest.mark.parametrize("body, value", [("magnitude_only_credit = 0", 0.0), ("magnitude_only_credit = 1", 1.0)])
def test_the_credit_may_be_exactly_zero_or_one(tmp_path: Path, body: str, value: float) -> None:
    credit = load_scoring_settings(write(tmp_path / "c.toml", body)).magnitude_only_credit

    assert credit == value and type(credit) is float


def test_a_scoring_table_that_is_not_a_table_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("scoring = 3\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"\[scoring\] must be a table"):
        load_scoring_settings(path)


def test_every_setting_has_a_default() -> None:
    assert {item.name for item in fields(ScoringSettings)} == set(vars(load_scoring_settings()))
