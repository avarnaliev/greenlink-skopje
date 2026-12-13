"""What a question mentions of an inventory export, each thing checked against the records (family K19, 1.12.2026).

Field names are the columns of the file as whole tokens; comparisons are a field next to an operator and a number (or
"code <n>"); text values are whole distinct values of the text columns; a record is given by a key column and a value,
or by "record <n>". Nothing here knows a column name or a value of a particular file.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.inventory.schema import CODE, NUMERIC, TEXT, Inventory, is_number

_WORD = re.compile(r"[^\W_]+")
_OPERATOR = re.compile(r"\s*(>=|<=|==|≥|≤|>|<|=)\s*(-?\d+(?:\.\d+)?)")
_KEY_VALUE = re.compile(r"\s*[=:#]?\s*[\"']?([^\s,;?()\"']+)")
_RECORD_NUMBER = re.compile(r"(?<!\w)record\s*(?:no\.?|number|#)?\s*(\d+)(?!\w)", re.IGNORECASE)
_OPERATORS = {"==": "=", "≥": ">=", "≤": "<="}


@dataclass(frozen=True)
class Comparison:
    field: str
    op: str
    number: int | float
    # True when the comparison comes from the word "positive" or "zero", not from an operator and a number.
    word: bool = field(default=False, compare=False)

    def text(self) -> str:
        return f"{self.field} {self.op} {self.number}"

    def holds(self, value: object) -> bool:
        if not is_number(value):
            return False
        return {">": value > self.number, ">=": value >= self.number, "<": value < self.number,
                "<=": value <= self.number, "=": value == self.number}[self.op]


@dataclass(frozen=True)
class Value:
    """A distinct value of a text column the text names; `excluded` when a negation word comes just before it."""
    column: str
    value: str
    excluded: bool = False


@dataclass(frozen=True)
class RecordRef:
    row: int  # 0-based
    column: str  # the key column that holds the number or value


@dataclass(frozen=True)
class Entities:
    fields: tuple[str, ...] = ()
    own_fields: tuple[str, ...] = ()
    comparisons: tuple[Comparison, ...] = ()
    values: tuple[Value, ...] = ()
    records: tuple[RecordRef, ...] = ()
    # What the text itself names, as against what a part takes from the whole question: "fields", "comparisons",
    # "values" and "records".
    here: frozenset[str] = frozenset()


@lru_cache(maxsize=64)
def _words_pattern(words: tuple[str, ...]) -> re.Pattern | None:
    if not words:
        return None
    ordered = sorted(words, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(word) for word in ordered) + r")(?!\w)", re.IGNORECASE)


def has_word(text: str, words: Sequence[str]) -> bool:
    """True when one of the words or phrases is in the text as a whole word (case-insensitive)."""
    pattern = _words_pattern(tuple(words))
    return pattern is not None and pattern.search(text) is not None


def field_pattern(inventory: Inventory, name: str) -> re.Pattern:
    memo = inventory.cache.get(("pattern", name))
    if memo is None:
        memo = re.compile(r"(?<!\w)" + re.escape(name).replace("_", "[_ ]") + r"(?!\w)", re.IGNORECASE)
        inventory.cache[("pattern", name)] = memo
    return memo


def mentions(inventory: Inventory, text: str) -> list[tuple[str, int, int]]:
    """The columns named in the text as whole tokens: (name, start, end) by position; a name inside a longer one that
    is named at the same place is dropped."""
    found = [(column.name, match.start(), match.end()) for column in inventory.columns
             for match in field_pattern(inventory, column.name).finditer(text)]
    kept = [item for item in found if not any(
        other[1] <= item[1] and item[2] <= other[2] and other[2] - other[1] > item[2] - item[1] for other in found)]
    return sorted(kept, key=lambda item: (item[1], item[0]))


def _number(text: str) -> int | float:
    return float(text) if "." in text else int(text)


@lru_cache(maxsize=8)
def _code_of(words: tuple[str, ...]) -> re.Pattern | None:
    """"<field> <word> <n>": a field, one of the code words and a whole number."""
    if not words:
        return None
    return re.compile(r"\s+(?:" + "|".join(re.escape(word) for word in words) + r")\s+(-?\d+)(?!\d)",
                      re.IGNORECASE)


def long_coordinate_words(cfg: AnsweringSettings) -> list[str]:
    """The coordinate words long enough to count as a word of a part (one letter alone is a column, not a word)."""
    return [word for word in cfg.inventory_coordinate_words if len(word) >= cfg.inventory_coordinate_min_letters]


def _comparisons(inventory: Inventory, text: str, found: Sequence[tuple[str, int, int]], cfg: AnsweringSettings
                 ) -> list[Comparison]:
    result: list[Comparison] = []
    code_of = _code_of(cfg.inventory_code_words)
    for name, _, end in found:
        match = _OPERATOR.match(text, end)
        if match:
            item = Comparison(name, _OPERATORS.get(match[1], match[1]), _number(match[2]))
        elif code_of is not None and (match := code_of.match(text, end)):
            item = Comparison(name, "=", int(match[1]))
        else:
            continue
        if item not in result:
            result.append(item)
    return result


def _word_comparisons(inventory: Inventory, text: str, anchors: Sequence[tuple[str, int]],
                      cfg: AnsweringSettings) -> list[Comparison]:
    """"positive" is "> 0" and "zero" is "= 0" on the numeric field nearest to the word."""
    numeric = [(name, place) for name, place in anchors if inventory.role(name) in NUMERIC]
    result: list[Comparison] = []
    if not numeric:
        return result
    for word in _WORD.finditer(text):
        low = word.group().lower()
        if low in cfg.inventory_positive_words:
            op = ">"
        elif low in cfg.inventory_zero_words:
            op = "="
        else:
            continue
        name = min(numeric, key=lambda item: abs(item[1] - word.start()))[0]
        item = Comparison(name, op, 0, True)
        if item not in result:
            result.append(item)
    return result


def _values(inventory: Inventory, text: str, found: Sequence[tuple[str, int, int]], cfg: AnsweringSettings
            ) -> list[Value]:
    lowered = text.lower()
    candidates: list[tuple[str, str, int, int]] = []
    for column in inventory.columns:
        if column.role != TEXT:
            continue
        for value in inventory.distinct_text(column.name):
            if (sum(char.isalpha() for char in value) < cfg.inventory_min_value_letters
                    or value.replace(" ", "").isdigit() or value.lower() not in lowered):
                continue
            match = re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", text, re.IGNORECASE)
            if match:
                candidates.append((column.name, value, match.start(), match.end()))
    # The longest match wins: a value inside a longer matched one is dropped.
    candidates = [item for item in candidates if not any(
        other[2] <= item[2] and item[3] <= other[3] and other[3] - other[2] > item[3] - item[2]
        for other in candidates)]
    order = {column.name: place for place, column in enumerate(inventory.columns)}
    named = {name: [start for field_name, start, _ in found if field_name == name] for name, _, _ in found}
    spans: dict[tuple[int, int], list[tuple[str, str, int, int]]] = {}
    for item in candidates:
        spans.setdefault((item[2], item[3]), []).append(item)

    def rank(item: tuple[str, str, int, int]) -> tuple:
        starts = named.get(item[0])
        distance = min(abs(start - item[2]) for start in starts) if starts else 0
        return (0 if starts else 1, distance, inventory.info(item[0]).distinct, 0 if text[item[2]:item[3]] == item[1]
                else 1, order[item[0]])

    chosen = sorted((min(group, key=rank) for group in spans.values()), key=lambda item: item[2])
    window = cfg.inventory_negation_window
    return [Value(column, value, any(token.lower() in cfg.inventory_negation_words
                                     for token in _WORD.findall(text[:start])[-window:]))
            for column, value, start, _ in chosen]


def _record_words(inventory: Inventory, row: int, stops: Sequence[str]) -> set[str]:
    record = inventory.records[row]
    return {word.lower() for value in record.values() if isinstance(value, str) for word in _WORD.findall(value)
            if word.lower() not in stops}


def _records(inventory: Inventory, text: str, found: Sequence[tuple[str, int, int]], cfg: AnsweringSettings
             ) -> list[RecordRef]:
    refs: list[RecordRef] = []
    keys = inventory.keys()
    for name, _, end in found:
        if name in keys and (match := _KEY_VALUE.match(text, end)):
            row = inventory.key_index(name).get(match[1].rstrip(".:"))
            if row is not None and RecordRef(row, name) not in refs:
                refs.append(RecordRef(row, name))
    words = {word.lower() for word in _WORD.findall(text)} - set(cfg.family_stop_words)
    for match in _RECORD_NUMBER.finditer(text):
        candidates = [RecordRef(row, name) for name in keys
                      if (row := inventory.key_index(name).get(match[1])) is not None]
        candidates.sort(key=lambda ref: (-len(words & _record_words(inventory, ref.row, cfg.family_stop_words)),
                                         inventory.info(ref.column).internal,
                                         not inventory.is_key_named(ref.column), keys.index(ref.column)))
        refs.extend(ref for ref in candidates if ref not in refs)
    return refs


def read_entities(inventory: Inventory, text: str, cfg: AnsweringSettings) -> Entities:
    found = mentions(inventory, text)
    fields = tuple(dict.fromkeys(name for name, _, _ in found))
    comparisons = _comparisons(inventory, text, found, cfg)
    for item in _word_comparisons(inventory, text, [(name, start) for name, start, _ in found], cfg):
        if item not in comparisons:
            comparisons.append(item)
    refs = tuple(_records(inventory, text, found, cfg))
    values = tuple(_values(inventory, text, found, cfg))
    here = {name for name, items in (("fields", fields), ("comparisons", comparisons), ("values", values),
                                     ("records", refs)) if items}
    return Entities(fields, fields, tuple(comparisons), values, refs, frozenset(here))


def part_entities(inventory: Inventory, part: str, whole: Entities, cfg: AnsweringSettings) -> Entities:
    """The entities of a part of the question; when the part names no field and no value, those of the whole question
    (the words "positive" and "zero" of the part then apply to its first numeric field). A part that names no record
    takes the records of the whole question."""
    own = read_entities(inventory, part, cfg)
    records = own.records or whole.records
    if own.fields:
        return own if own.records else replace(own, records=records)
    # No field of its own: the fields of the question and their comparisons, and the words "positive" and "zero" of
    # the part on the first numeric one. The values of the question only when the part names no value either.
    comparisons = list(whole.comparisons)
    here = set(own.here) - {"fields", "comparisons"}
    numeric = next((name for name in whole.fields if inventory.role(name) in NUMERIC), None)
    for item in _word_comparisons(inventory, part, [(numeric, 0)] if numeric else [], cfg):
        if item not in comparisons:
            comparisons.append(item)
        here.add("comparisons")
    values = own.values or whole.values
    return Entities(whole.fields, (), tuple(comparisons), values, records, frozenset(here))


def names_something(inventory: Inventory, text: str) -> bool:
    """True when the text names a column that is not internal, or a record by the number of a key column."""
    if any(not inventory.info(name).internal for name, _, _ in mentions(inventory, text)):
        return True
    return any(inventory.key_index(name).get(match[1]) is not None
               for match in _RECORD_NUMBER.finditer(text) for name in inventory.keys())


def code_fields(inventory: Inventory, ents: Entities) -> list[str]:
    return [name for name in ents.fields if inventory.role(name) == CODE]
