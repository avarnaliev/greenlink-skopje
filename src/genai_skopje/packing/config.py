"""The limits of packing (package V2, 16.11.2026): settings.toml of this package, with `[packing]` of the local config
file over them. Read like the limits of retrieval, and with the same ConfigError."""

import tomllib
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path

from genai_skopje.config import SETTINGS_FILE, ConfigError, _read_config, _table

_PACKING = "packing"


@dataclass(frozen=True)
class PackingSettings:
    """See settings.toml of this package for each one."""
    chars_per_token: float
    token_margin: float
    evidence_max_tokens: int
    guide_max_tokens: int
    piece_max_tokens: int
    cut_window_chars: int
    catalogue_max_tokens: int
    overview_max_sheets: int
    overview_max_tokens: int
    overview_title_rows: int
    overview_title_max_chars: int
    overview_label_max_chars: int
    header_min_fill_share: float
    header_min_text_share: float
    header_repeat_min_share: float
    header_repeat_max_kinds: int
    header_scan_max_rows: int
    sheet_max_cells: int
    projection_max_columns: int
    projection_max_rows: int
    hit_row_max_cells: int
    claim_max_chars: int
    max_evidence_lines: int
    fallback_max_lines: int
    fallback_min_digits: int
    follow_up_max_rounds: int
    follow_up_max_requests: int
    follow_up_max_cells: int
    follow_up_max_tokens: int


# The kind of a setting that is not a whole number above 0.
_KINDS = {"chars_per_token": "number", "token_margin": "margin", "header_min_fill_share": "share",
          "header_min_text_share": "share", "header_repeat_min_share": "share"}


def load_packing_settings(config_file: Path | None = None) -> PackingSettings:
    """The defaults of settings.toml, with `[packing]` of `config_file` over them when that file exists."""
    defaults = _table(tomllib.loads(resources.files(__package__).joinpath(SETTINGS_FILE).read_text(encoding="utf-8")),
                      _PACKING, Path(SETTINGS_FILE))
    overrides = (_table(_read_config(config_file), _PACKING, config_file)
                 if config_file is not None and config_file.is_file() else {})
    unknown = sorted(set(overrides) - {item.name for item in fields(PackingSettings)})
    if unknown:
        raise ConfigError(f"{config_file}: unknown packing setting(s) {', '.join(unknown)} in [{_PACKING}].")
    values = defaults | overrides
    return PackingSettings(**{item.name: _checked(item.name, values[item.name]) for item in fields(PackingSettings)})


def _checked(name: str, value: object) -> object:
    kind = _KINDS.get(name, "int")
    where = f"[{_PACKING}] {name}"
    # bool is an int in Python; "true" is never a limit (as in genai_skopje.config, 15.11.2026).
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be a whole number, not {value!r}.")
        if value <= 0:
            raise ConfigError(f"{where} must be above 0, not {value}.")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, not {value!r}.")
    if kind == "share" and not 0 < value <= 1:
        raise ConfigError(f"{where} must be above 0 and at most 1, not {value}.")
    # A margin of 0 is no margin (review round 1, 16.11.2026).
    if kind == "margin" and value < 0:
        raise ConfigError(f"{where} must be 0 or more, not {value}.")
    if kind != "margin" and value <= 0:
        raise ConfigError(f"{where} must be above 0, not {value}.")
    return float(value)
