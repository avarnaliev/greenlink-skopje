"""The model settings (package D1, 16.11.2026): settings.toml of this package, with `[model]` of the local config
file over them, and the overrides of a job over both. Read like the reader limits of genai_skopje.config, and with
its ConfigError."""

import ipaddress
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path
from urllib.parse import urlsplit

from genai_skopje.budget import MAX_CALLS, MAX_GENERATED_TOKENS
from genai_skopje.config import SETTINGS_FILE, ConfigError, _read_config, _table

_MODEL = "model"
# Challenge rule: one generative model of at most 3 billion parameters.
MAX_PARAMETERS = 3_000_000_000
_LOCALHOST = "localhost"


@dataclass(frozen=True)
class ModelSettings:
    """See settings.toml of this package for each one."""
    endpoint: str
    name: str
    digest: str
    runtime_version: str
    max_parameters: int
    allowed_quantizations: tuple[str, ...]
    num_ctx: int
    per_call_max_tokens: int
    min_call_tokens: int
    temperature: float
    seed: int
    think: bool
    keep_alive: str
    request_timeout_seconds: float
    transport_retries: int
    retry_wait_seconds: float
    context_margin_tokens: int
    require_full_gpu: bool
    max_calls: int
    max_tokens: int
    estimate_scale: float
    instructions_max_tokens: int
    question_max_tokens: int
    chat_role_template: str
    chat_assistant_prefix: str
    think_start_tag: str
    think_end_tag: str
    chat_stop_tokens: tuple[str, ...]


# The kind of a setting that is not a whole number above 0.
_KINDS = {"endpoint": "endpoint", "name": "pin", "digest": "pin", "runtime_version": "pin", "keep_alive": "text",
          "allowed_quantizations": "names", "think": "bool", "require_full_gpu": "bool", "temperature": "zero_up",
          "retry_wait_seconds": "zero_up", "request_timeout_seconds": "above_zero", "estimate_scale": "above_zero",
          "seed": "count", "transport_retries": "count", "chat_role_template": "role_template",
          "chat_assistant_prefix": "template", "think_start_tag": "template", "think_end_tag": "template",
          "chat_stop_tokens": "stop_tokens"}
# Caps that no local value may raise: the challenge rules.
_CAPS = {"max_calls": MAX_CALLS, "max_tokens": MAX_GENERATED_TOKENS, "max_parameters": MAX_PARAMETERS}


def load_model_settings(config_file: Path | None = None, overrides: Mapping[str, object] | None = None
                        ) -> ModelSettings:
    """The defaults of settings.toml, `[model]` of `config_file` over them when that file exists, and `overrides`
    (the pins of a job) over both; everything checked the same way."""
    defaults = _table(tomllib.loads(resources.files(__package__).joinpath(SETTINGS_FILE).read_text(encoding="utf-8")),
                      _MODEL, Path(SETTINGS_FILE))
    local = (_table(_read_config(config_file), _MODEL, config_file)
             if config_file is not None and config_file.is_file() else {})
    extra = dict(overrides or {})
    unknown = sorted((set(local) | set(extra)) - {item.name for item in fields(ModelSettings)})
    if unknown:
        raise ConfigError(f"{config_file}: unknown model setting(s) {', '.join(unknown)} in [{_MODEL}].")
    values = defaults | local | extra
    settings = ModelSettings(**{item.name: _checked(item.name, values[item.name]) for item in fields(ModelSettings)})
    where = f"[{_MODEL}]"
    if settings.num_ctx <= settings.per_call_max_tokens + settings.context_margin_tokens:
        raise ConfigError(f"{where} num_ctx must be above per_call_max_tokens + context_margin_tokens "
                          f"({settings.per_call_max_tokens + settings.context_margin_tokens}), not {settings.num_ctx}.")
    if settings.min_call_tokens > settings.per_call_max_tokens:
        raise ConfigError(f"{where} min_call_tokens must be at most per_call_max_tokens "
                          f"({settings.per_call_max_tokens}), not {settings.min_call_tokens}.")
    return settings


def check_context_reserve(settings: ModelSettings, *, evidence_max_tokens: int, guide_max_tokens: int,
                          follow_up_max_tokens: int) -> None:
    """Refuse settings whose largest prompt cannot fit the context next to the generated tokens and the margin: the
    instructions, the question and the packing budgets (passed in; the packing package has its own settings)."""
    packing = {"evidence_max_tokens": evidence_max_tokens, "guide_max_tokens": guide_max_tokens,
               "follow_up_max_tokens": follow_up_max_tokens}
    for name, value in packing.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigError(f"{name} must be a whole number above 0, not {value!r}.")
    reserve = settings.instructions_max_tokens + settings.question_max_tokens + sum(packing.values())
    room = settings.num_ctx - settings.per_call_max_tokens - settings.context_margin_tokens
    if reserve > room:
        raise ConfigError(f"The largest prompt is {reserve} tokens (instructions, question, evidence, guides, "
                          f"follow-up), over the {room} that num_ctx leaves after per_call_max_tokens and "
                          f"context_margin_tokens.")


def _checked(name: str, value: object) -> object:
    kind = _KINDS.get(name, "int")
    where = f"[{_MODEL}] {name}"
    if kind == "endpoint":
        return _endpoint(where, value)
    if kind == "bool":
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be true or false, not {value!r}.")
        return value
    if kind in ("pin", "text"):
        if not isinstance(value, str):
            raise ConfigError(f"{where} must be text, not {value!r}.")
        if kind == "text" and not value.strip():
            raise ConfigError(f"{where} must be non-empty text, not {value!r}.")
        return value.strip()
    if kind in ("template", "role_template"):
        if not isinstance(value, str) or not value:
            raise ConfigError(f"{where} must be non-empty text, not {value!r}.")
        if kind == "role_template" and ("{role}" not in value or "{content}" not in value):
            raise ConfigError(f"{where} must contain {{role}} and {{content}}, not {value!r}.")
        return value
    if kind == "stop_tokens":
        if not isinstance(value, list) or not all(isinstance(v, str) and bool(v) for v in value):
            raise ConfigError(f"{where} must be a list of non-empty strings, not {value!r}.")
        return tuple(dict.fromkeys(value))
    if kind == "names":
        if not isinstance(value, list) or not value or not all(isinstance(v, str) and v.strip() for v in value):
            raise ConfigError(f"{where} must be a non-empty list of names, not {value!r}.")
        return tuple(v.strip() for v in value)
    if kind in ("zero_up", "above_zero"):
        # bool is an int in Python; "true" is never a number (as in genai_skopje.config, 15.11.2026).
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{where} must be a number, not {value!r}.")
        if kind == "zero_up" and value < 0:
            raise ConfigError(f"{where} must be 0 or more, not {value}.")
        if kind == "above_zero" and value <= 0:
            raise ConfigError(f"{where} must be above 0, not {value}.")
        return float(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where} must be a whole number, not {value!r}.")
    if kind == "count" and value < 0:
        raise ConfigError(f"{where} must be 0 or more, not {value}.")
    if kind == "int" and value <= 0:
        raise ConfigError(f"{where} must be above 0, not {value}.")
    if name in _CAPS and value > _CAPS[name]:
        raise ConfigError(f"{where} must be at most {_CAPS[name]} (a challenge rule), not {value}.")
    return value


def _endpoint(where: str, value: object) -> str:
    """http://<loopback host>[:port], without a path: the model server never listens beyond this machine."""
    shape = f"{where} must be http://<host>:<port> on this machine, not {value!r}."
    if not isinstance(value, str):
        raise ConfigError(shape)
    try:
        parts = urlsplit(value.strip())
        parts.port
    except ValueError:
        raise ConfigError(shape) from None
    if parts.scheme != "http" or not parts.hostname or parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ConfigError(shape)
    if "@" in parts.netloc:
        # A password in a setting would end up in logs (review, 16.11.2026).
        raise ConfigError(f"{where} must not carry a user or password.")
    if not is_loopback(parts.hostname):
        raise ConfigError(f"{where} must be on this machine (127.0.0.1, localhost or [::1]), not {parts.hostname}.")
    return f"http://{parts.netloc}"


def is_loopback(host: str) -> bool:
    if host.lower() == _LOCALHOST:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
