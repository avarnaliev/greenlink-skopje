"""The cue words and small parameters of the georeg family, read from words.toml (a file of the package, not a setting of
the run: the words of the family belong to the family). Every key must be known, every value a list of lower-case
strings or a whole number, or the loader refuses the file."""

import tomllib
from dataclasses import dataclass, fields
from functools import cache
from importlib import resources


@dataclass(frozen=True)
class Words:
    """The words of the family by name, as in words.toml."""
    default_decimals: int
    default_hectare_decimals: int
    default_link_threshold: int
    list_limit: int
    guide_sentences: int
    guide_prefix_letters: int
    max_address_rows: int
    max_buildings: int
    max_file_bytes: int
    max_selection_rows: int
    max_pair_vertices: int
    max_combinations: int
    number_words: tuple[str, ...]
    count_words: tuple[str, ...]
    op_gt: tuple[str, ...]
    op_ge: tuple[str, ...]
    op_lt: tuple[str, ...]
    op_le: tuple[str, ...]
    op_eq: tuple[str, ...]
    currency_signs: tuple[str, ...]
    currency_codes: tuple[str, ...]
    currency_words: tuple[str, ...]
    per_words: tuple[str, ...]
    noun_stops: tuple[str, ...]
    noun_building: tuple[str, ...]
    noun_link: tuple[str, ...]
    distinct_words: tuple[str, ...]
    row_words: tuple[str, ...]
    rep_words: tuple[str, ...]
    clause_stops: tuple[str, ...]
    number_separators: tuple[str, ...]
    pv_words: tuple[str, ...]
    plot_words: tuple[str, ...]
    gap_words: tuple[str, ...]
    distance_words: tuple[str, ...]
    ext_words: tuple[str, ...]
    address_words: tuple[str, ...]
    record_words: tuple[str, ...]
    field_words: tuple[str, ...]
    outline_words: tuple[str, ...]
    footprint_words: tuple[str, ...]
    list_addresses: tuple[str, ...]
    list_ext_ids: tuple[str, ...]
    list_plots: tuple[str, ...]
    extract_wide_words: tuple[str, ...]
    anaphora_words: tuple[str, ...]
    negation_words: tuple[str, ...]
    same_words: tuple[str, ...]
    guide_stop_words: tuple[str, ...]
    decimal_words: tuple[str, ...]
    hectare_words: tuple[str, ...]
    hole_words: tuple[str, ...]
    mean_agg_words: tuple[str, ...]
    mean_guarded_words: tuple[str, ...]
    mean_follow_words: tuple[str, ...]
    coverage_agg_words: tuple[str, ...]
    total_agg_words: tuple[str, ...]
    largest_agg_words: tuple[str, ...]
    smallest_agg_words: tuple[str, ...]
    within_words: tuple[str, ...]
    nearest_words: tuple[str, ...]
    overlap_words: tuple[str, ...]
    gap_cue_words: tuple[str, ...]
    pair_words: tuple[str, ...]
    pair_noun_words: tuple[str, ...]
    pv_capacity_units: tuple[str, ...]
    pv_energy_units: tuple[str, ...]
    pv_area_units: tuple[str, ...]
    pv_per_words: tuple[str, ...]
    pv_usable_words: tuple[str, ...]
    outside_words: tuple[str, ...]
    distance_unit_words: tuple[str, ...]
    between_words: tuple[str, ...]


class WordsError(ValueError):
    """words.toml has an unknown key, a missing key or a value of the wrong shape."""


def _check(name: str, value: object, kind: type) -> None:
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise WordsError(f"{name}: a whole number is needed")
        return
    ok = isinstance(value, list) and all(isinstance(item, str) and item and item == item.lower() for item in value)
    if not ok:
        raise WordsError(f"{name}: a list of lower-case strings is needed")


def parse_words(text: str) -> Words:
    """The words of a TOML text, checked: no unknown key, no missing key, every value of its kind."""
    raw = tomllib.loads(text)
    kinds = {item.name: (int if item.type is int else list) for item in fields(Words)}
    unknown = sorted(set(raw) - set(kinds))
    if unknown:
        raise WordsError(f"unknown keys: {', '.join(unknown)}")
    missing = sorted(set(kinds) - set(raw))
    if missing:
        raise WordsError(f"missing keys: {', '.join(missing)}")
    for name, kind in kinds.items():
        _check(name, raw[name], kind)
    return Words(**{name: (value if kinds[name] is int else tuple(value)) for name, value in raw.items()})


@cache
def words() -> Words:
    """The words of the family, read once."""
    return parse_words(resources.files("genai_skopje.georeg").joinpath("words.toml").read_text(encoding="utf-8"))
