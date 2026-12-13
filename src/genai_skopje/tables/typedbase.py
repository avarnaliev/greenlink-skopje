"""The shared types of the typed-parts path (family F02, experiment): what one part of a question names (`PartQuery`),
the tables and documents a type function reads (`TypedContext`), and small helpers for the answer fact.

Everything is general for any tables. Pure functions, no I/O, no model.
"""

import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from genai_skopje.tables.base import (DateKey, Fact, Row, RowRef, TableLimits, Tables, find_date_key, fmt_number,
                                      parse_number, round_half_up, row_date)

__all__ = ["PartQuery", "TypedContext", "TypedFn", "answer_fact", "asked_items", "asked_order", "balanced", "ordered", "shown"]


@dataclass(frozen=True)
class PartQuery:
    """What one part of a question names, as the program reads it (the extraction fills it)."""
    text: str
    context: str = ""
    dates: tuple[date, ...] = ()
    date_ranges: tuple[tuple[date, date], ...] = ()
    years: tuple[int, ...] = ()
    numbers: tuple[tuple[str, float], ...] = ()
    columns: tuple[str, ...] = ()
    measures: tuple[str, ...] = ()
    codes: tuple[tuple[str, str], ...] = ()
    labels: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    row_position: str | None = None
    row_table: str | None = None
    extreme: str | None = None
    coefficients: tuple[tuple[float, str], ...] = ()
    flat_per_date: float | None = None
    stated_counts: tuple[int, ...] = ()
    decimals: int = 2
    words: frozenset[str] = frozenset()
    # What the rest of the question names, filled by the provider (not by the extraction): the columns and the
    # (column, code) pairs named in any part of the question, and the dates of the previous part. A type that finds
    # nothing of its own in the part may use them.
    question_columns: tuple[str, ...] = ()
    question_codes: tuple[tuple[str, str], ...] = ()
    previous_dates: tuple[date, ...] = ()


@dataclass(frozen=True)
class TypedContext:
    tables: Tables
    documents: tuple[tuple[str, str], ...] = ()
    limits: TableLimits = TableLimits()
    glossary: Mapping[str, str] = field(default_factory=dict)
    # Private caches; filled on first use, never part of equality.
    _cache: dict = field(default_factory=dict, repr=False, compare=False, hash=False)

    def key(self, stem: str) -> DateKey | None:
        cache = self._cache.setdefault("key", {})
        if stem not in cache:
            cache[stem] = find_date_key(self.tables, stem, self.limits)
        return cache[stem]

    def _first(self, with_subkey: bool) -> str | None:
        for stem in self.tables.tables:
            key = self.key(stem)
            if key is not None and (key.subkey_column is not None) == with_subkey:
                return stem
        return None

    def coarse(self) -> str | None:
        """The table with a date key and no sub-key (one row per date); on a tie the first."""
        return self._first(False)

    def fine(self) -> str | None:
        """The table with a date key and a sub-key; on a tie the first."""
        return self._first(True)

    def rows_on(self, stem: str, day: date) -> tuple[Row, ...]:
        """The rows of a table on a date, in file order; empty without a date key."""
        index = self._cache.setdefault("rows_on", {})
        if stem not in index:
            built: dict[date, list[Row]] = {}
            key = self.key(stem)
            if key is not None:
                for row in self.tables.rows(stem):
                    when = row_date(row, key)
                    if when is not None:
                        built.setdefault(when, []).append(row)
            index[stem] = {when: tuple(rows) for when, rows in built.items()}
        return index[stem].get(day, ())

    def numeric(self, stem: str, column: str) -> list[tuple[Row, float]]:
        """The parsed values of a column with their rows, in file order; empty and unreadable cells are skipped."""
        cache = self._cache.setdefault("numeric", {})
        if (stem, column) not in cache:
            out: list[tuple[Row, float]] = []
            for row in self.tables.rows(stem):
                value = parse_number(row.get(column, "").strip())
                if value is not None:
                    out.append((row, value))
            cache[(stem, column)] = out
        return list(cache[(stem, column)])


TypedFn = Callable[[TypedContext, PartQuery], list[Fact]]


def shown(value: int | float, decimals: int, pad: bool = True) -> str:
    """A number as written in an answer: rounded half up to `decimals`, a whole number as an integer, no thousands
    separators. A number that is not whole keeps all the asked decimals (`12.50` for 2), unless `pad` is off."""
    if isinstance(value, int):
        return str(value)
    places = max(decimals, 0)
    rounded = round_half_up(value, places)
    if not math.isfinite(rounded):
        return fmt_number(rounded)
    if rounded == int(rounded) and abs(rounded) < 1e15:
        return str(int(rounded))
    return format(Decimal(repr(rounded)), f".{places}f") if pad else fmt_number(rounded)


def balanced(text: str) -> str:
    """The text with its parentheses balanced: a closing parenthesis without an opening one is dropped (a line quoted
    from a document may start in the middle of a parenthesis), an opening one left open is closed before the final
    full stop."""
    out: list[str] = []
    depth = 0
    for char in text:
        if char == ")":
            if depth == 0:
                continue
            depth -= 1
        elif char == "(":
            depth += 1
        out.append(char)
    result = "".join(out)
    if depth == 0:
        return result
    closers = ")" * depth
    return f"{result[:-1]}{closers}." if result.endswith(".") else f"{result}{closers}"


def ordered(facts_by_subject: Mapping[str, Sequence[Fact]], part_text: str,
            subject_words: Mapping[str, Iterable[str]]) -> list[Fact]:
    """The facts of every subject, the subject whose words come first in the text of the part first: a part asks first
    for what it names first. A subject whose words the part does not hold keeps its place after those it does; with
    none found the order is that of `facts_by_subject`."""
    def position(subject: str) -> int:
        found = [m.start() for word in subject_words.get(subject, ())
                 if (m := re.search(rf"(?<!\w){re.escape(word)}(?!\w)", part_text, re.IGNORECASE))]
        return min(found) if found else len(part_text) + 1

    order = sorted(facts_by_subject, key=position)
    return [fact for subject in order for fact in facts_by_subject[subject]]


def answer_fact(topic: str, name: str, value: int | float | str, unit: str, refs: tuple[RowRef, ...], note: str,
                sentence: str) -> Fact:
    """A fact that always carries its sentence (the answer fact of a type is the first of its list)."""
    return Fact(topic, name, value, unit, refs, note, balanced(sentence))


_DIVIDER = re.compile(r"\s+(?:and|plus|versus|vs\.?)\s+|\s+as\s+well\s+as\s+|;|,", re.IGNORECASE)
_REQUEST = re.compile(r"\b(?:what|which|who|whom|whose|when|where|why|how|give|list|state|tell|name|show|find|report|"
                      r"compare|say|is|are|was|were|does|do|did|can|could|whether)\b", re.IGNORECASE)
# Separators that do not divide the request: the `and` of "between A and B", the `and` between two numbers or a number
# and a month ("1 and 2 May"), and the comma inside a number with thousands separators ("12,500"). They are replaced
# by a plain space before the split.
_PROTECTED = (re.compile(r"(\bbetween\b[^;,]*?)\s+and\s+", re.IGNORECASE),
              re.compile(r"(\d(?:st|nd|rd|th)?)\s+and\s+(?=\d)", re.IGNORECASE))
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def asked_items(text: str) -> int:
    """How many values a part asks for: the number of coordinated pieces of the part, divided by `and`, `plus`,
    `as well as`, `versus`, `;` or `,` (at least one). A leading piece without a request word that is followed by
    one that has it ("On the busy days, which pump...") is context, not an item. `and` inside "between A and B",
    between two numbers or dates, and the comma of a number like 12,500 do not divide. `both`, `each` and `every`
    mean at least two. The caller caps the result."""
    held = _PROTECTED[0].sub(r"\1 ", text)
    held = _PROTECTED[1].sub(r"\1 ", held)
    held = _THOUSANDS.sub("", held)
    segments = [seg for seg in _DIVIDER.split(held) if re.search(r"\w", seg)]
    if len(segments) > 1 and not _REQUEST.search(segments[0]) and any(_REQUEST.search(seg) for seg in segments[1:]):
        segments = segments[1:]
    count = max(1, len(segments))
    return max(count, 2) if re.search(r"\b(?:both|each|every)\b", text, re.IGNORECASE) else count


def asked_order(part_text: str, subject_words: Mapping[str, Iterable[str]]) -> list[str]:
    """The subjects whose words the part holds, the one whose word comes first in the text first."""
    found: dict[str, int] = {}
    for subject, words in subject_words.items():
        positions = [m.start() for word in words
                     if (m := re.search(rf"(?<!\w){re.escape(word)}(?!\w)", part_text, re.IGNORECASE))]
        if positions:
            found[subject] = min(positions)
    return sorted(found, key=found.__getitem__)
