"""The limits of retrieval (package V1, 15.11.2026): settings.toml of this package, with `[retrieval]` of the local
config file over them. Read like the reader limits of genai_skopje.config, and with its ConfigError."""

import tomllib
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path

from genai_skopje.config import SETTINGS_FILE, ConfigError, _read_config, _table

_RETRIEVAL = "retrieval"


@dataclass(frozen=True)
class RetrievalSettings:
    """See settings.toml of this package for each one."""
    full_index_max_pieces: int
    top_k: int
    bm25_candidates: int
    exact_max_candidates: int
    value_max_chars: int
    value_ngram_max: int
    max_query_terms: int
    min_word_chars: int
    stop_words: tuple[str, ...]
    file_stem_min_chars: int
    rrf_k: int
    weight_exact: float
    weight_id: float
    weight_bm25: float
    weight_file: float
    key_min_distinct_share: float
    key_max_decimal_share: float
    categorical_max_distinct: int
    guide_name_patterns: tuple[str, ...]
    guide_suffixes: tuple[str, ...]
    guide_whole_max_chars: int
    guide_max_sections: int
    scan_on_miss: bool
    scan_max_seconds: float
    scan_max_hits: int


# The kind of a setting that is not a whole number above 0.
_KINDS = {"weight_exact": "weight", "weight_id": "weight", "weight_bm25": "weight", "weight_file": "weight",
          "key_min_distinct_share": "share", "key_max_decimal_share": "share", "scan_max_seconds": "seconds",
          "scan_on_miss": "bool", "stop_words": "words", "guide_name_patterns": "names", "guide_suffixes": "names"}


def load_retrieval_settings(config_file: Path | None = None) -> RetrievalSettings:
    """The defaults of settings.toml, with `[retrieval]` of `config_file` over them when that file exists."""
    defaults = _table(tomllib.loads(resources.files(__package__).joinpath(SETTINGS_FILE).read_text(encoding="utf-8")),
                      _RETRIEVAL, Path(SETTINGS_FILE))
    overrides = (_table(_read_config(config_file), _RETRIEVAL, config_file)
                 if config_file is not None and config_file.is_file() else {})
    unknown = sorted(set(overrides) - {item.name for item in fields(RetrievalSettings)})
    if unknown:
        raise ConfigError(f"{config_file}: unknown retrieval setting(s) {', '.join(unknown)} in [{_RETRIEVAL}].")
    values = defaults | overrides
    return RetrievalSettings(**{item.name: _checked(item.name, values[item.name])
                                for item in fields(RetrievalSettings)})


def _checked(name: str, value: object) -> object:
    kind = _KINDS.get(name, "int")
    where = f"[{_RETRIEVAL}] {name}"
    if kind == "bool":
        if not isinstance(value, bool):
            raise ConfigError(f"{where} must be true or false, not {value!r}.")
        return value
    if kind in ("words", "names"):
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise ConfigError(f"{where} must be a {'list of words' if kind == 'words' else 'non-empty list of names'}"
                              f", not {value!r}.")
        if kind == "names" and not value:
            raise ConfigError(f"{where} must be a non-empty list of names, not {value!r}.")
        return tuple(v.casefold() for v in value)
    # bool is an int in Python; "true" is never a limit (as in genai_skopje.config, 15.11.2026).
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where} must be a whole number, not {value!r}.")
        if value <= 0:
            raise ConfigError(f"{where} must be above 0, not {value}.")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where} must be a number, not {value!r}.")
    if kind == "weight" and value < 0:
        raise ConfigError(f"{where} must be 0 or more, not {value}.")
    if kind == "share" and not 0 < value <= 1:
        raise ConfigError(f"{where} must be above 0 and at most 1, not {value}.")
    if kind == "seconds" and value <= 0:
        raise ConfigError(f"{where} must be above 0, not {value}.")
    return float(value)
