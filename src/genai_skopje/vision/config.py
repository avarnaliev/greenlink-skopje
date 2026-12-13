"""The settings of the image descriptions (round 013, 23.11.2026): settings.toml of this package, with `[vision]` of
the local config file over them, and the description prompt (prompt.txt of this package), whose text and SHA256 are
settings too, so they go into the run hash and into the key of the description cache. Read like the model settings,
and with their ConfigError."""

import hashlib
import tomllib
from dataclasses import dataclass, fields
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path

from genai_skopje.budget import MAX_CALLS, MAX_GENERATED_TOKENS
from genai_skopje.config import SETTINGS_FILE, ConfigError, _read_config, _table

_VISION = "vision"
PROMPT_FILE = "prompt.txt"


@dataclass(frozen=True)
class VisionSettings:
    """See settings.toml of this package for each one; `prompt` and `prompt_sha256` come from the prompt file."""
    enabled: bool
    max_calls_per_question: int
    max_tokens_per_call: int
    min_ocr_chars: int
    describe_words: tuple[str, ...]
    max_image_bytes: int
    max_image_pixels: int
    downscale_to_quota: bool
    min_image_side: int
    max_decode_pixels: int
    max_full_decode_pixels: int
    max_source_bytes: int
    image_token_pixels: int
    render_dpi: int
    reserve_tokens: int
    prompt: str
    prompt_sha256: str


# The kind of a setting that is not a whole number above 0.
_KINDS = {"enabled": "bool", "downscale_to_quota": "bool", "max_calls_per_question": "count",
          "min_ocr_chars": "count", "reserve_tokens": "count", "describe_words": "words"}
# Caps that no local value may raise: the challenge rules per question.
_CAPS = {"max_calls_per_question": MAX_CALLS, "max_tokens_per_call": MAX_GENERATED_TOKENS}
# Not settings of the file: they come from the prompt.
_FROM_PROMPT = ("prompt", "prompt_sha256")


def load_vision_settings(config_file: Path | None = None,
                         prompt_file: Traversable | Path | None = None) -> VisionSettings:
    """The defaults of settings.toml, with `[vision]` of `config_file` over them when that file exists, and the
    prompt of `prompt_file`, by default the one of this package."""
    defaults = _table(tomllib.loads(resources.files(__package__).joinpath(SETTINGS_FILE).read_text(encoding="utf-8")),
                      _VISION, Path(SETTINGS_FILE))
    local = (_table(_read_config(config_file), _VISION, config_file)
             if config_file is not None and config_file.is_file() else {})
    settable = [item.name for item in fields(VisionSettings) if item.name not in _FROM_PROMPT]
    unknown = sorted(set(local) - set(settable))
    if unknown:
        raise ConfigError(f"{config_file}: unknown vision setting(s) {', '.join(unknown)} in [{_VISION}].")
    values = defaults | local
    prompt, prompt_sha256 = _prompt(resources.files(__package__).joinpath(PROMPT_FILE) if prompt_file is None
                                    else prompt_file)
    settings = VisionSettings(**{name: _checked(name, values[name]) for name in settable}, prompt=prompt,
                              prompt_sha256=prompt_sha256)
    total = settings.reserve_tokens + settings.max_tokens_per_call
    if total > MAX_GENERATED_TOKENS:
        raise ConfigError(f"[{_VISION}] reserve_tokens and max_tokens_per_call add up to {total}, over the "
                          f"{MAX_GENERATED_TOKENS} generated tokens of a question (a challenge rule).")
    return settings


def _prompt(path: Traversable | Path) -> tuple[str, str]:
    if not path.is_file():
        raise ConfigError(f"The vision prompt {PROMPT_FILE} is missing.")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8").strip()
    except UnicodeDecodeError as error:
        raise ConfigError(f"The vision prompt {PROMPT_FILE} is not UTF-8 text ({error.reason}).") from error
    if not text:
        raise ConfigError(f"The vision prompt {PROMPT_FILE} is empty.")
    return text, hashlib.sha256(data).hexdigest()


def _checked(name: str, value: object) -> object:
    kind = _KINDS.get(name, "int")
    where = f"[{_VISION}] {name}"
    if kind == "bool":
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be true or false, not {value!r}.")
        return value
    if kind == "words":
        if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
            raise ConfigError(f"{where} must be a list of non-empty words, not {value!r}.")
        return tuple(v.strip() for v in value)
    # bool is an int in Python; "true" is never a limit (as in genai_skopje.config, 15.11.2026).
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be a whole number, not {value!r}.")
    if kind == "count" and value < 0:
        raise ConfigError(f"{where} must be 0 or more, not {value}.")
    if kind == "int" and value <= 0:
        raise ConfigError(f"{where} must be above 0, not {value}.")
    if name in _CAPS and value > _CAPS[name]:
        raise ConfigError(f"{where} must be at most {_CAPS[name]} (a challenge rule), not {value}.")
    return value
