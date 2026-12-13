"""The records of an inventory export and their schema (family K19, 1.12.2026, experiment).

The data file is a JSON array of flat records (a datastore-style export: every element an object of string, whole
number, decimal or null values with the same keys). The role of each column is read from its values at answer time;
no column name is known here.
"""

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

Record = Mapping[str, object]

KEY, NUMBER, CODE, TEXT, OTHER = "key", "number", "code", "text", "other"
NUMERIC = (NUMBER, CODE)
_SPLIT = re.compile(r"[\W_]+|(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def name_tokens(name: str) -> list[str]:
    """The lower case tokens of a column name, split at "_", spaces, punctuation and a change from lower to upper
    case (including acronyms such as XCoord or GPSLat)."""
    return [token.lower() for token in _SPLIT.split(name) if token]


def is_number(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    return isinstance(value, float) and math.isfinite(value)


def is_blank(value: object, strip: str) -> bool:
    """A text that is empty once `strip` characters are removed at both ends (a null is not blank)."""
    return isinstance(value, str) and not value.strip(strip)


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    role: str
    internal: bool
    distinct: int


@dataclass(frozen=True)
class Inventory:
    """The records in file order and the role of each column; `key_words` rank the key columns."""
    columns: tuple[ColumnInfo, ...]
    records: tuple[Record, ...]
    key_words: tuple[str, ...] = ()
    strip: str = " "  # the characters removed at both ends before a value counts as blank
    cache: dict = field(default_factory=dict, compare=False, repr=False)

    def info(self, name: str) -> ColumnInfo | None:
        return next((column for column in self.columns if column.name == name), None)

    def role(self, name: str) -> str:
        column = self.info(name)
        return column.role if column else OTHER

    def names(self, *roles: str) -> list[str]:
        return [column.name for column in self.columns if column.role in roles]

    def values(self, name: str) -> list[object]:
        return [record[name] for record in self.records]

    def keys(self) -> list[str]:
        """The key columns, the best first: a name with a key word, internal ones ("_...") last."""
        found = [(column.internal, not self.is_key_named(column.name), place, column.name)
                 for place, column in enumerate(self.columns) if column.role == KEY]
        return [item[3] for item in sorted(found)]

    def is_key_named(self, name: str) -> bool:
        return any(token in self.key_words for token in name_tokens(name))

    def blank(self, value: object) -> bool:
        return is_blank(value, self.strip)

    def key_index(self, name: str) -> Mapping[str, int]:
        """The text of each value of a key column -> the 0-based record that holds it."""
        memo = self.cache.setdefault(("index", name), {})
        if not memo:
            for number, record in enumerate(self.records):
                memo.setdefault(str(record[name]), number)
        return memo

    def distinct_text(self, name: str) -> Mapping[str, int]:
        """The distinct values of a text column, stripped at both ends, with their record counts (blank ones left
        out)."""
        memo = self.cache.setdefault(("text", name), {})
        if not memo:
            for value in self.values(name):
                if isinstance(value, str) and value.strip(self.strip):
                    memo[value.strip(self.strip)] = memo.get(value.strip(self.strip), 0) + 1
        return memo


def read_records(path: Path, max_bytes: int, min_records: int) -> list[dict] | None:
    """The records of a JSON file that is an array of at least `min_records` flat objects with one set of keys and only
    string, whole number, decimal or null values; None for anything else (a dict, GeoJSON, nested values, too big)."""
    try:
        if path.stat().st_size > max_bytes:
            return None
        document = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(document, list) or len(document) < min_records or not isinstance(document[0], dict):
        return None
    keys = set(document[0])
    if not keys or not all(isinstance(key, str) and key for key in keys):
        return None
    for item in document:
        if not isinstance(item, dict) or set(item) != keys:
            return None
        if not all(value is None or isinstance(value, str) or is_number(value) for value in item.values()):
            return None
    return document


def _role(values: Sequence[object], code_max: int) -> tuple[str, int]:
    present = [value for value in values if value is not None]
    if not present:
        return OTHER, 0
    distinct = len(set(present))
    strings = all(isinstance(value, str) for value in present)
    numbers = all(is_number(value) for value in present)
    whole = numbers and all(isinstance(value, int) for value in present)
    if len(present) == len(values) and distinct == len(values) and (strings or whole):
        return KEY, distinct
    if numbers:
        return (CODE if whole and distinct <= code_max else NUMBER), distinct
    return (TEXT if strings else OTHER), distinct


def build_inventory(records: Sequence[Record], code_max: int, key_words: Sequence[str], strip: str = " "
                    ) -> Inventory:
    columns = []
    for name in records[0]:
        role, distinct = _role([record[name] for record in records], code_max)
        columns.append(ColumnInfo(name, role, name.startswith("_"), distinct))
    return Inventory(tuple(columns), tuple(records), tuple(key_words), strip)
