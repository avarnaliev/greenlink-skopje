"""The limits of the plan contract (#678, 19.11.2026): settings.toml of this package, with `[tools]` of the local
config file over them. Read like the limits of packing, and with the same ConfigError. The tool packages add their own
limits to this section."""

import tomllib
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path

from genai_skopje.config import SETTINGS_FILE, ConfigError, _read_config, _table

_TOOLS = "tools"
# The settings that may be 0, and the kind of each float setting.
_MAY_BE_ZERO = ("plan_max_decimals",)
_KINDS = {"chars_per_token": "number", "token_margin": "margin", "header_min_fill_share": "share",
          "header_min_text_share": "share", "header_repeat_min_share": "share"}


@dataclass(frozen=True)
class ToolSettings:
    """See settings.toml of this package for each one."""
    plan_max_steps: int
    plan_max_id_chars: int
    plan_max_text_chars: int
    plan_max_decimals: int
    plan_max_answer_steps: int
    error_max_closest: int
    catalogue_note_chars: int
    scalar_max_values: int
    table_max_values: int
    table_max_keys: int
    error_wanted_chars: int
    geometry_max_items: int
    geometry_max_vertices: int
    catalogue_min_note_words: int
    chars_per_token: float
    token_margin: float
    catalogue_max_tokens: int
    catalogue_max_sheets: int
    catalogue_max_block_rows: int
    catalogue_title_rows: int
    catalogue_title_max_chars: int
    catalogue_label_max_chars: int
    catalogue_max_markers: int
    header_max_rows: int
    header_group_max_chars: int
    row_label_max_columns: int
    header_min_fill_share: float
    header_min_text_share: float
    header_repeat_min_share: float
    header_repeat_max_kinds: int
    header_scan_max_rows: int
    header_min_columns: int
    sheet_max_cells: int
    sheet_max_merges: int


def load_tool_settings(config_file: Path | None = None) -> ToolSettings:
    """The defaults of settings.toml, with `[tools]` of `config_file` over them when that file exists."""
    defaults = _table(tomllib.loads(resources.files(__package__).joinpath(SETTINGS_FILE).read_text(encoding="utf-8")),
                      _TOOLS, Path(SETTINGS_FILE))
    overrides = (_table(_read_config(config_file), _TOOLS, config_file)
                 if config_file is not None and config_file.is_file() else {})
    unknown = sorted(set(overrides) - {item.name for item in fields(ToolSettings)})
    if unknown:
        raise ConfigError(f"{config_file}: unknown tools setting(s) {', '.join(unknown)} in [{_TOOLS}].")
    values = defaults | overrides
    return ToolSettings(**{item.name: _checked(item.name, values[item.name]) for item in fields(ToolSettings)})


def _checked(name: str, value: object) -> int | float:
    kind = _KINDS.get(name, "int")
    where = f"[{_TOOLS}] {name}"
    # bool is an int in Python; "true" is never a limit (as in genai_skopje.config, 15.11.2026).
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be a whole number, not {value!r}.")
        if name in _MAY_BE_ZERO:
            if value < 0:
                raise ConfigError(f"{where} must be 0 or more, not {value}.")
        elif value <= 0:
            raise ConfigError(f"{where} must be above 0, not {value}.")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, not {value!r}.")
    if kind == "share" and not 0 < value <= 1:
        raise ConfigError(f"{where} must be above 0 and at most 1, not {value}.")
    if kind == "margin" and value < 0:
        raise ConfigError(f"{where} must be 0 or more, not {value}.")
    if kind != "margin" and value <= 0:
        raise ConfigError(f"{where} must be above 0, not {value}.")
    return float(value)
