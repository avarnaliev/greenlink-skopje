"""The cue words and limits of the designs family, read from words.toml (a file of the package, not a setting of the
run: the words of the family belong to the family). Every key must be known, every value a list of lower-case strings or
a whole number, or the loader refuses the file."""

import tomllib
from dataclasses import dataclass, fields
from functools import cache
from importlib import resources


@dataclass(frozen=True)
class Words:
    """The words and limits of the family by name, as in words.toml."""
    max_file_bytes: int
    max_rows: int
    max_columns: int
    max_cells: int
    max_variables: int
    catalogue_depth: int
    list_limit: int
    max_groups: int
    max_pair_rows: int
    max_row_refs: int
    max_listed_variables: int
    max_pairs: int
    refs_per_fact: int
    description_max_words: int
    guide_text_min_chars: int
    guide_sentences: int
    guide_own_words: int
    guide_listing_percent: int
    guide_sentence_chars: int
    default_decimals: int
    max_decimals: int
    max_listed_rows: int
    default_tolerance_digits: int
    number_words: tuple[str, ...]
    decimal_words: tuple[str, ...]
    tolerance_words: tuple[str, ...]
    op_gt: tuple[str, ...]
    op_ge: tuple[str, ...]
    op_lt: tuple[str, ...]
    op_le: tuple[str, ...]
    op_eq: tuple[str, ...]
    pair_lead_words: tuple[str, ...]
    pair_join_words: tuple[str, ...]
    row_words: tuple[str, ...]
    sheet_words: tuple[str, ...]
    span_words: tuple[str, ...]
    except_words: tuple[str, ...]
    all_words: tuple[str, ...]
    role_feature_words: tuple[str, ...]
    role_target_words: tuple[str, ...]
    count_words: tuple[str, ...]
    layout_words: tuple[str, ...]
    data_words: tuple[str, ...]
    range_extent_words: tuple[str, ...]
    blank_words: tuple[str, ...]
    extent_words: tuple[str, ...]
    file_words: tuple[str, ...]
    diff_words: tuple[str, ...]
    catalogue_words: tuple[str, ...]
    dataset_words: tuple[str, ...]
    dataset_field_stops: tuple[str, ...]
    field_units_words: tuple[str, ...]
    field_role_words: tuple[str, ...]
    field_type_words: tuple[str, ...]
    field_missing_words: tuple[str, ...]
    field_description_words: tuple[str, ...]
    structure_words: tuple[str, ...]
    compare_words: tuple[str, ...]
    extreme_words: tuple[str, ...]
    arithmetic_words: tuple[str, ...]
    ranking_words: tuple[str, ...]
    guide_stop_words: tuple[str, ...]
    struct_combo_words: tuple[str, ...]
    struct_pair_words: tuple[str, ...]
    struct_fixed_words: tuple[str, ...]
    struct_group_words: tuple[str, ...]
    struct_cover_words: tuple[str, ...]
    percent_of_words: tuple[str, ...]
    below_words: tuple[str, ...]
    above_words: tuple[str, ...]
    sum_words: tuple[str, ...]
    min_words: tuple[str, ...]
    max_words: tuple[str, ...]
    spread_words: tuple[str, ...]
    pareto_words: tuple[str, ...]
    meaning_verb_words: tuple[str, ...]
    ratio_words: tuple[str, ...]
    mean_words: tuple[str, ...]
    group_count_words: tuple[str, ...]


class WordsError(ValueError):
    """words.toml has an unknown key, a missing key or a value of the wrong shape."""


def _check(name: str, value: object, kind: type) -> None:
    if kind is int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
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
    return parse_words(resources.files("genai_skopje.designs").joinpath("words.toml").read_text(encoding="utf-8"))
