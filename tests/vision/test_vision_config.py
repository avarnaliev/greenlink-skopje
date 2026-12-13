"""The settings of the image descriptions: settings.toml of the vision package, with [vision] of config.local.toml
over them, and the description prompt with its SHA256 (round 013, 23.11.2026)."""

import hashlib
from dataclasses import fields
from pathlib import Path

import pytest

from genai_skopje.config import ConfigError
from genai_skopje.vision import config as vision_config
from genai_skopje.vision.config import VisionSettings, load_vision_settings

PACKAGE = Path(vision_config.__file__).parent
PROMPT = ("Describe what this image shows that is not text: the kind of image (map, chart, plan, form, photograph), "
          "the main objects, symbols, colours and their layout. Do not transcribe text, do not guess values or places "
          "that are not visible. Two to five sentences.")


def write(path: Path, body: str) -> Path:
    path.write_text("[vision]\n" + body + "\n", encoding="utf-8")
    return path


def test_the_defaults_are_the_plan_values() -> None:
    settings = load_vision_settings()

    assert (settings.enabled, settings.max_calls_per_question, settings.max_tokens_per_call) == (True, 1, 512)
    assert (settings.min_ocr_chars, settings.max_image_bytes, settings.max_image_pixels) == (40, 20971520, 4000000)
    assert (settings.image_token_pixels, settings.render_dpi, settings.reserve_tokens) == (32, 150, 8000)
    assert settings.describe_words == ("describe", "depict", "shown", "show", "picture", "photo", "image", "map",
                                       "diagram", "chart", "опиши", "прикажан", "прикажува", "слика", "фотографија",
                                       "мапа", "карта")


def test_the_prompt_is_the_package_file_and_its_sha256_is_a_setting() -> None:
    settings = load_vision_settings()
    data = (PACKAGE / "prompt.txt").read_bytes()

    assert settings.prompt == PROMPT
    assert settings.prompt_sha256 == hashlib.sha256(data).hexdigest()
    assert b"\r" not in data


def test_a_missing_file_or_none_gives_the_defaults(tmp_path: Path) -> None:
    assert load_vision_settings(tmp_path / "absent.toml") == load_vision_settings(None)


def test_a_local_value_overrides_its_default(tmp_path: Path) -> None:
    settings = load_vision_settings(write(tmp_path / "c.toml", 'enabled = false\nmin_ocr_chars = 0\n'
                                                               'describe_words = [" plan ", "Map"]'))

    assert (settings.enabled, settings.min_ocr_chars, settings.describe_words) == (False, 0, ("plan", "Map"))
    assert settings.max_tokens_per_call == 512


def test_an_empty_word_list_is_allowed(tmp_path: Path) -> None:
    assert load_vision_settings(write(tmp_path / "c.toml", "describe_words = []")).describe_words == ()


@pytest.mark.parametrize("body, message", [
    ("max_calls_per_question = 15", None),
    ("max_calls_per_question = 16", "max_calls_per_question must be at most 15"),
    ("max_calls_per_question = 0", None),
    ("max_calls_per_question = -1", "max_calls_per_question must be 0 or more"),
    ("max_tokens_per_call = 1\nreserve_tokens = 0", None),
    ("max_tokens_per_call = 0", "max_tokens_per_call must be above 0"),
    ("max_tokens_per_call = 12000\nreserve_tokens = 0", None),
    ("max_tokens_per_call = 12001\nreserve_tokens = 0", "max_tokens_per_call must be at most 12000"),
    ("min_ocr_chars = -1", "min_ocr_chars must be 0 or more"),
    ("reserve_tokens = -1", "reserve_tokens must be 0 or more"),
    ("max_image_bytes = 0", "max_image_bytes must be above 0"),
    ("max_image_pixels = 0", "max_image_pixels must be above 0"),
    ("image_token_pixels = 0", "image_token_pixels must be above 0"),
    ("render_dpi = 0", "render_dpi must be above 0"),
    ("reserve_tokens = 11488", None),
    ("reserve_tokens = 11489", "reserve_tokens and max_tokens_per_call add up to 12001"),
], ids=["calls-15", "calls-16", "calls-0", "calls-negative", "tokens-1", "tokens-0", "tokens-12000", "tokens-12001",
        "ocr-negative", "reserve-negative", "bytes-0", "pixels-0", "token-pixels-0", "dpi-0", "sum-12000",
        "sum-12001"])
def test_a_limit_exactly_on_its_bound_is_kept_and_one_past_it_refused(tmp_path: Path, body: str,
                                                                        message: str | None) -> None:
    path = write(tmp_path / "c.toml", body)
    if message is None:
        load_vision_settings(path)
        return
    with pytest.raises(ConfigError, match=message):
        load_vision_settings(path)


@pytest.mark.parametrize("body, message", [
    ('enabled = "yes"', "enabled must be true or false"),
    ("enabled = 1", "enabled must be true or false"),
    ("max_calls_per_question = true", "max_calls_per_question must be a whole number"),
    ("max_tokens_per_call = 1.5", "max_tokens_per_call must be a whole number"),
    ('min_ocr_chars = "40"', "min_ocr_chars must be a whole number"),
    ('describe_words = "map"', "describe_words must be a list of non-empty words"),
    ('describe_words = ["map", ""]', "describe_words must be a list of non-empty words"),
    ('describe_words = ["map", 3]', "describe_words must be a list of non-empty words"),
], ids=["enabled-text", "enabled-number", "calls-bool", "tokens-float", "ocr-text", "words-text", "words-empty",
        "words-number"])
def test_a_wrong_type_is_a_config_error(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        load_vision_settings(write(tmp_path / "c.toml", body))


@pytest.mark.parametrize("key", ["max_call", "prompt", "prompt_sha256"])
def test_an_unknown_key_or_the_prompt_itself_is_a_config_error(tmp_path: Path, key: str) -> None:
    with pytest.raises(ConfigError, match=f"unknown vision setting.*{key}"):
        load_vision_settings(write(tmp_path / "c.toml", f'{key} = "x"'))


def test_vision_that_is_not_a_table_is_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('vision = "on"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match=r"\[vision\] must be a table"):
        load_vision_settings(path)


def test_another_prompt_file_changes_the_prompt_and_its_hash(tmp_path: Path) -> None:
    other = tmp_path / "prompt.txt"
    other.write_bytes("  Describe the image.\n".encode("utf-8"))

    settings = load_vision_settings(None, other)

    assert settings.prompt == "Describe the image."
    assert settings.prompt_sha256 == hashlib.sha256(other.read_bytes()).hexdigest()
    assert settings.prompt_sha256 != load_vision_settings().prompt_sha256


@pytest.mark.parametrize("data, message", [(b"", "is empty"), (b" \n\t\n", "is empty"),
                                           (b"\xff\xfe Describe", "is not UTF-8 text")],
                         ids=["empty", "blank", "not-utf-8"])
def test_an_empty_or_undecodable_prompt_is_a_config_error(tmp_path: Path, data: bytes, message: str) -> None:
    other = tmp_path / "prompt.txt"
    other.write_bytes(data)

    with pytest.raises(ConfigError, match=f"prompt.txt {message}"):
        load_vision_settings(None, other)


def test_a_missing_prompt_file_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="prompt.txt is missing"):
        load_vision_settings(None, tmp_path / "prompt.txt")


def test_every_setting_has_a_default_in_the_package_file() -> None:
    text = (PACKAGE / "settings.toml").read_text(encoding="utf-8")

    assert all(f"\n{item.name} = " in text for item in fields(VisionSettings) if not item.name.startswith("prompt"))
    assert b"\r" not in (PACKAGE / "settings.toml").read_bytes()


def test_r019_vision_downscale_settings_defaults_and_bounds(tmp_path: Path) -> None:
    cfg = load_vision_settings()
    assert cfg.downscale_to_quota is True
    assert cfg.min_image_side == 16
    assert cfg.max_decode_pixels == 250000000

    ov = load_vision_settings(write(
        tmp_path / "c.toml",
        "downscale_to_quota = false\nmin_image_side = 1\nmax_decode_pixels = 1",
    ))
    assert (ov.downscale_to_quota, ov.min_image_side, ov.max_decode_pixels) == (False, 1, 1)

    for body, msg in [
        ('downscale_to_quota = "true"', "downscale_to_quota must be true or false"),
        ("downscale_to_quota = 1", "downscale_to_quota must be true or false"),
        ("min_image_side = 0", "min_image_side must be above 0"),
        ("min_image_side = -1", "min_image_side must be above 0"),
        ("min_image_side = true", "min_image_side must be a whole number"),
        ("max_decode_pixels = 0", "max_decode_pixels must be above 0"),
        ("max_decode_pixels = -5", "max_decode_pixels must be above 0"),
        ("max_decode_pixels = false", "max_decode_pixels must be a whole number"),
    ]:
        with pytest.raises(ConfigError, match=msg):
            load_vision_settings(write(tmp_path / "bad.toml", body))
