"""The model settings: settings.toml of the model package, with [model] of config.local.toml over them (package D1
plan, 16.11.2026)."""

import ast
import sys
from dataclasses import fields
from pathlib import Path

import pytest

from genai_skopje.config import ConfigError
from genai_skopje.model import config as model_config
from genai_skopje.model.config import (MAX_PARAMETERS, ModelSettings, check_context_reserve, load_model_settings)

PACKAGE = Path(model_config.__file__).parent
# The packing budgets of the plan (evidence, guides, follow-up), passed in: the packing package is built apart.
PACKING = {"evidence_max_tokens": 4800, "guide_max_tokens": 1000, "follow_up_max_tokens": 2000}


def write(path: Path, body: str, encoding: str = "utf-8") -> Path:
    path.write_text("[model]\n" + body + "\n", encoding=encoding)
    return path


def test_the_defaults_are_the_plan_values() -> None:
    settings = load_model_settings()

    assert settings.endpoint == "http://127.0.0.1:11434"
    # Empty pins: the model guard refuses to run until config.local.toml names the model.
    assert (settings.name, settings.digest, settings.runtime_version) == ("", "", "")
    assert (settings.max_parameters, settings.allowed_quantizations) == (3_000_000_000, ("F16", "Q8_0"))
    assert (settings.num_ctx, settings.per_call_max_tokens, settings.min_call_tokens) == (16384, 1024, 128)
    assert (settings.temperature, settings.seed, settings.think, settings.keep_alive) == (0.0, 42, False, "6h")
    assert (settings.request_timeout_seconds, settings.transport_retries, settings.retry_wait_seconds) == (300.0, 1,
                                                                                                          10.0)
    assert (settings.context_margin_tokens, settings.require_full_gpu) == (256, True)
    assert (settings.max_calls, settings.max_tokens, settings.estimate_scale) == (15, 12000, 1.0)
    assert (settings.instructions_max_tokens, settings.question_max_tokens) == (1200, 1000)


def test_a_missing_file_or_none_gives_the_defaults(tmp_path: Path) -> None:
    assert load_model_settings(tmp_path / "absent.toml") == load_model_settings(None)


def test_a_local_value_overrides_its_default(tmp_path: Path) -> None:
    settings = load_model_settings(write(tmp_path / "c.toml", 'name = "m:1b"\ndigest = "abc"\nseed = 7\n'
                                                              "temperature = 0"))

    assert (settings.name, settings.digest, settings.seed, settings.temperature) == ("m:1b", "abc", 7, 0.0)
    assert type(settings.temperature) is float
    assert settings.num_ctx == 16384


def test_overrides_go_over_the_local_file_and_are_checked_the_same_way(tmp_path: Path) -> None:
    path = write(tmp_path / "c.toml", 'name = "a"')

    assert load_model_settings(path, {"name": "b", "digest": "d"}).name == "b"
    with pytest.raises(ConfigError, match="unknown model setting"):
        load_model_settings(path, {"nmae": "b"})
    with pytest.raises(ConfigError, match="seed must be a whole number"):
        load_model_settings(None, {"seed": True})


def test_other_tables_of_the_local_file_are_left_alone(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text('[paths]\ndata_dir = "x"\n[remote]\ncli = "x"\n', encoding="utf-8")

    assert load_model_settings(path) == load_model_settings()


def test_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    assert load_model_settings(write(tmp_path / "c.toml", "seed = 3", "utf-8-sig")).seed == 3


@pytest.mark.parametrize("body, name, value", [
    ("max_calls = 15", "max_calls", 15),
    ("max_tokens = 12000", "max_tokens", 12000),
    ("max_parameters = 3000000000", "max_parameters", 3_000_000_000),
    ('endpoint = "http://localhost:11434"', "endpoint", "http://localhost:11434"),
    ('endpoint = "http://[::1]:11434"', "endpoint", "http://[::1]:11434"),
    ('endpoint = "http://127.0.0.1:8080/"', "endpoint", "http://127.0.0.1:8080"),
    ("transport_retries = 0", "transport_retries", 0),
    ("retry_wait_seconds = 0", "retry_wait_seconds", 0.0),
    ("seed = 0", "seed", 0),
    ("min_call_tokens = 1024", "min_call_tokens", 1024),
    # One above per_call_max_tokens + context_margin_tokens (1024 + 256).
    ("num_ctx = 1281", "num_ctx", 1281),
])
def test_a_border_value_is_accepted(tmp_path: Path, body: str, name: str, value: object) -> None:
    settings = load_model_settings(write(tmp_path / "c.toml", body))

    assert getattr(settings, name) == value
    assert type(getattr(settings, name)) is type(value)


@pytest.mark.parametrize("body, message", [
    ("nmae = 3", "unknown model setting(s) nmae"),
    ("max_calls = 16", "max_calls must be at most 15"),
    ("max_tokens = 12001", "max_tokens must be at most 12000"),
    ("max_parameters = 3000000001", "max_parameters must be at most 3000000000"),
    ('endpoint = "http://10.0.0.5:11434"', "endpoint must be on this machine"),
    ('endpoint = "http://example.org:11434"', "endpoint must be on this machine"),
    ('endpoint = "https://127.0.0.1:11434"', "endpoint must be http://"),
    ('endpoint = "http://127.0.0.1:11434/api"', "endpoint must be http://"),
    ('endpoint = "127.0.0.1:11434"', "endpoint must be http://"),
    ('endpoint = "http://127.0.0.1:x"', "endpoint must be http://"),
    ('endpoint = "http://user:pw@127.0.0.1:11434"', "endpoint must not carry a user or password"),
    ('endpoint = "http://user@localhost:11434"', "endpoint must not carry a user or password"),
    ("endpoint = 3", "endpoint must be http://"),
    ("num_ctx = 1280", "num_ctx must be above per_call_max_tokens"),
    ("min_call_tokens = 1025", "min_call_tokens must be at most per_call_max_tokens"),
    ("num_ctx = true", "num_ctx must be a whole number"),
    ("num_ctx = 2.5", "num_ctx must be a whole number"),
    ("seed = true", "seed must be a whole number"),
    ("per_call_max_tokens = 0", "per_call_max_tokens must be above 0"),
    ("transport_retries = -1", "transport_retries must be 0 or more"),
    ("temperature = true", "temperature must be a number"),
    ("temperature = -0.1", "temperature must be 0 or more"),
    ("request_timeout_seconds = 0", "request_timeout_seconds must be above 0"),
    ("estimate_scale = 0", "estimate_scale must be above 0"),
    ("think = 0", "think must be true or false"),
    ("require_full_gpu = 'yes'", "require_full_gpu must be true or false"),
    ("name = 3", "name must be text"),
    ('keep_alive = ""', "keep_alive must be non-empty text"),
    ("allowed_quantizations = []", "allowed_quantizations must be a non-empty list"),
    ("allowed_quantizations = ['']", "allowed_quantizations must be a non-empty list"),
], ids=lambda value: value.split(" ")[0] if " = " in value else None)
def test_a_wrong_value_is_a_config_error(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ConfigError, match=message.replace("(", r"\(").replace(")", r"\)")):
        load_model_settings(write(tmp_path / "c.toml", body))


def test_the_parameter_cap_is_the_challenge_rule() -> None:
    assert MAX_PARAMETERS == 3_000_000_000


def test_a_model_table_that_is_not_a_table_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text("model = 3\n", encoding="utf-8")

    with pytest.raises(ConfigError, match=r"\[model\] must be a table"):
        load_model_settings(path)


def test_every_setting_has_a_default() -> None:
    assert {item.name for item in fields(ModelSettings)} == set(vars(load_model_settings()))


def test_the_default_reserve_fits_the_context() -> None:
    # 1200 + 1000 + 4800 + 1000 + 2000 = 10,000 <= 16384 - 1024 - 256 = 15,104.
    check_context_reserve(load_model_settings(), **PACKING)


def test_the_reserve_exactly_at_the_limit_fits_and_one_over_is_refused() -> None:
    settings = load_model_settings()
    check_context_reserve(settings, **(PACKING | {"evidence_max_tokens": 4800 + 5104}))

    with pytest.raises(ConfigError, match="15105 tokens .* over the 15104"):
        check_context_reserve(settings, **(PACKING | {"evidence_max_tokens": 4800 + 5105}))


@pytest.mark.parametrize("value", [0, -1, True, 2.5])
def test_a_packing_budget_that_is_not_a_whole_number_above_0_is_refused(value: object) -> None:
    with pytest.raises(ConfigError, match="guide_max_tokens must be a whole number above 0"):
        check_context_reserve(load_model_settings(), **(PACKING | {"guide_max_tokens": value}))


def test_the_model_code_imports_only_the_standard_library_and_this_package() -> None:
    # Stdlib only (package D1 plan, 16.11.2026): the client is urllib, nothing to install or to licence.
    outside = []
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
            outside += [f"{path.name}: {name}" for name in names
                        if name.split(".")[0] not in sys.stdlib_module_names and name.split(".")[0] != "genai_skopje"]

    assert outside == []
