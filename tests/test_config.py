from pathlib import Path

import pytest

from genai_skopje.config import ENV_VAR, ConfigError, resolve_data_dir


def test_environment_variable_points_to_the_data_dir(tmp_path: Path) -> None:
    assert resolve_data_dir({ENV_VAR: str(tmp_path)}, tmp_path / "absent.toml") == tmp_path.resolve()


def test_environment_variable_wins_over_the_config_file(tmp_path: Path) -> None:
    from_env = tmp_path / "env"
    from_file = tmp_path / "file"
    from_env.mkdir()
    from_file.mkdir()
    config = tmp_path / "config.local.toml"
    config.write_text(f'[paths]\ndata_dir = "{from_file.as_posix()}"\n', encoding="utf-8")

    assert resolve_data_dir({ENV_VAR: str(from_env)}, config) == from_env.resolve()


def test_config_file_is_used_when_the_variable_is_not_set(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text(f'[paths]\ndata_dir = "{tmp_path.as_posix()}"\n', encoding="utf-8")

    assert resolve_data_dir({}, config) == tmp_path.resolve()


def test_blank_variable_counts_as_not_set(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text(f'[paths]\ndata_dir = "{tmp_path.as_posix()}"\n', encoding="utf-8")

    assert resolve_data_dir({ENV_VAR: "   "}, config) == tmp_path.resolve()


def test_nothing_set_names_both_ways_to_set_it(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as error:
        resolve_data_dir({}, tmp_path / "absent.toml")

    assert ENV_VAR in str(error.value)
    assert "absent.toml" in str(error.value)


def test_config_file_without_the_key_is_an_error(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text("[paths]\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="data_dir"):
        resolve_data_dir({}, config)


def test_config_file_that_is_not_toml_is_an_error(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text("this is = = not toml", encoding="utf-8")

    with pytest.raises(ConfigError, match="config.local.toml"):
        resolve_data_dir({}, config)


def test_a_config_file_with_a_bom_is_read(tmp_path: Path) -> None:
    # Windows PowerShell 5.1 writes a BOM with Set-Content -Encoding utf8 (review, 15.11.2026).
    config = tmp_path / "config.local.toml"
    config.write_text(f'[paths]\ndata_dir = "{tmp_path.as_posix()}"\n', encoding="utf-8-sig")

    assert resolve_data_dir({}, config) == tmp_path.resolve()


def test_a_config_file_that_is_not_utf8_is_an_error(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text(f'[paths]\ndata_dir = "{tmp_path.as_posix()}"\n', encoding="utf-16")

    with pytest.raises(ConfigError, match="config.local.toml is not UTF-8"):
        resolve_data_dir({}, config)


def test_paths_must_be_a_table(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text('paths = "C:/data"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match=r"\[paths\] must be a table"):
        resolve_data_dir({}, config)


def test_a_path_that_does_not_exist_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="does not exist"):
        resolve_data_dir({ENV_VAR: str(tmp_path / "missing")}, tmp_path / "absent.toml")


def test_a_file_instead_of_a_folder_is_an_error(tmp_path: Path) -> None:
    file = tmp_path / "Test.csv"
    file.write_text("x", encoding="utf-8")

    with pytest.raises(ConfigError, match="not a folder"):
        resolve_data_dir({ENV_VAR: str(file)}, tmp_path / "absent.toml")
