"""The settings and the words of the program's periods (exp/p4, the owner's design of 29.11.2026): sql_program_periods
is off by default, the pick call has its own cap and at most two attempts, and the lexicon's [question_periods] holds
the words the program reads a period of the question with. Invented files."""

from importlib import resources
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_answering_settings, load_run_settings
from genai_skopje.answering.lexicon import load_lexicon, parse_lexicon
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.config import ConfigError

PACKAGE = resources.files("genai_skopje.answering").joinpath("lexicon.toml").read_text(encoding="utf-8")


def _local(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _without_table() -> str:
    """The package lexicon without [question_periods] and its sub-tables."""
    kept, skipping = [], False
    for line in PACKAGE.splitlines(keepends=True):
        if line.startswith("["):
            skipping = line.startswith("[question_periods")
        if not skipping:
            kept.append(line)
    return "".join(kept)


def test_the_program_periods_are_off_by_default_with_a_cap_and_two_attempts() -> None:
    settings = load_answering_settings()

    assert settings.sql_program_periods is False
    assert settings.program_periods_max_tokens == 128
    assert settings.program_periods_attempts == 2


def test_more_than_two_attempts_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="program_periods_attempts must be at most 2"):
        load_answering_settings(_local(tmp_path, "[answering]\nprogram_periods_attempts = 3\n"))


def test_the_package_lexicon_has_the_words_of_a_period_of_the_question() -> None:
    words = load_lexicon().question_periods

    assert words is not None
    assert "since" in words.lists["start_inclusive"] and "after" in words.lists["start_exclusive"]
    assert "before" in words.lists["end_exclusive"]
    assert {"until", "by"} <= set(words.lists["end_unclear"])
    assert words.halves == {"first half": 1, "h1": 1, "second half": 2, "h2": 2}
    # Seasons are no period unless a lexicon defines them.
    assert words.seasons == {}
    assert words.numbers["three"] == 3
    assert (words.year_column, words.date_column) == ("year", "date")


def test_a_lexicon_without_the_table_has_no_words_of_the_question() -> None:
    assert parse_lexicon(_without_table(), "x.toml").question_periods is None


@pytest.mark.parametrize(("old", "new", "message"), [
    ("end_unclear = [", "strange = []\nend_unclear = [", "unknown key"),
    ('end_unclear = ["until", "till", "by", "up to"]', "end_unclear = []", "end_unclear"),
    ("[question_periods.seasons]\n", "[question_periods.seasons]\nwinter = [12, 13]\n", "winter"),
    ("[question_periods.seasons]\n", "[question_periods.seasons]\nwinter = [12]\n", "winter"),
    ('"first half" = 1', '"first half" = 3', "first half"),
    ("three = 3", "three = 0", "three"),
    ('year_column = "year"', 'year_column = ""', "year_column"),
])
def test_a_table_the_program_cannot_read_is_refused(old: str, new: str, message: str) -> None:
    assert old in PACKAGE

    with pytest.raises(ConfigError, match=message):
        parse_lexicon(PACKAGE.replace(old, new, 1), "x.toml")


def test_a_season_of_the_lexicon_is_read_with_its_months() -> None:
    text = PACKAGE.replace("[question_periods.seasons]\n", "[question_periods.seasons]\nwinter = [12, 2]\n", 1)

    assert parse_lexicon(text, "x.toml").question_periods.seasons == {"winter": (12, 2)}


def test_the_program_periods_need_the_words_of_the_lexicon(tmp_path: Path) -> None:
    lexicon = tmp_path / "lexicon.toml"
    lexicon.write_text(_without_table(), encoding="utf-8")
    text = (f"[answering]\nsql_understand = true\nsql_program_periods = true\n"
            f"understand_lexicon = '{lexicon.as_posix()}'\n")

    with pytest.raises(ConfigError, match="question_periods"):
        load_answering_settings(_local(tmp_path, text))
    # Off, the same lexicon is accepted.
    assert load_answering_settings(_local(tmp_path, text.replace("sql_program_periods = true",
                                                                 "sql_program_periods = false"))).sql_understand


def test_the_pick_s_prompts_count_in_the_run_s_hashes_only_when_it_can_run(tmp_path: Path) -> None:
    hashes = load_prompts().hashes
    understand = "[answering]\nsql_understand = true\n"

    on = load_run_settings(_local(tmp_path, understand + "sql_program_periods = true\n")).prompt_hashes(hashes)
    off = load_run_settings(_local(tmp_path, understand)).prompt_hashes(hashes)
    alone = load_run_settings(_local(tmp_path, "[answering]\nsql_program_periods = true\n")).prompt_hashes(hashes)

    assert on["period_pick"] == hashes["period_pick"] and on["period_pick_system"] == hashes["period_pick_system"]
    assert "period_pick" not in off and "period_pick_system" not in off
    assert "period_pick" not in alone


def test_the_plausible_years_are_settings_and_the_first_is_not_after_the_last(tmp_path: Path) -> None:
    settings = load_answering_settings()

    assert (settings.program_periods_min_year, settings.program_periods_max_year) == (1900, 2100)
    with pytest.raises(ConfigError, match="program_periods_min_year"):
        load_answering_settings(_local(tmp_path, "[answering]\nprogram_periods_min_year = 2101\n"))
