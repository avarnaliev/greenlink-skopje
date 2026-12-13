"""What the snapshots family knows of a question (1.12.2026, experiment): the snapshots (one table per year), their
layout, the wide tables, the GeoJSON files and the conventions of the documents (Snap), and what a part of the question
mentions (Signals): entities, years, columns, numbers, percentages, a range of row labels and the general words."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from genai_skopje.snapshots.read import (Conventions, GeoInfo, Layout, Table, Wide, parse_num, significant_words)
from genai_skopje.snapshots.words import AREA_WORDS, RANGE_JOINERS, categories, fold, tokens

_YEAR = re.compile(r"(?<![\d.])((?:19|20)\d{2})(?!\d|\.\d|-\d{2}-\d{2}|%)")
_UNIT_FOLLOW = re.compile(
    r"^\s*(?:kg|kwh|mwh|gwh|twh|kj|mj|gj|ha|km|km²|km2|m²|m2|tonnes?|tons?|litres?|liters?|"
    r"grams?|kilograms?|joules?|metres?|meters?|watts?)(?![\w])",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w]|\.\d)")
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b)", re.IGNORECASE)
_FORMATS = ("geojson", "csv")


def mentioned_years(text: str) -> tuple[int, ...]:
    """Four-digit years (1900-2099) mentioned in `text`, skipping ISO dates, decimals, percentages, and quantities
    followed by a physical unit."""
    found: list[int] = []
    for match in _YEAR.finditer(text):
        if _UNIT_FOLLOW.match(text, match.end()):
            continue
        year = int(match[1])
        if year not in found:
            found.append(year)
    return tuple(found)


@dataclass(frozen=True)
class Signals:
    entities: tuple[str, ...] = ()
    years: tuple[int, ...] = ()
    columns: tuple[str, ...] = ()
    words: frozenset[str] = frozenset()
    own_words: frozenset[str] = frozenset()
    numbers: tuple[Decimal, ...] = ()
    fractions: tuple[Decimal, ...] = ()
    label_range: tuple[str, int, int] | None = None
    area_words: bool = False
    missing_years: tuple[int, ...] = ()

    @property
    def empty(self) -> bool:
        return not (self.entities or self.words or self.label_range)


@dataclass
class Snap:
    """The snapshots of one question: `tables` by year (one per year, the format the question names or the CSV)."""
    tables: dict[int, Table]
    layout: Layout | None
    wides: list[Wide]
    geos: list[GeoInfo]
    conv: Conventions
    doc_ids: frozenset[str]
    formats: dict[str, str]
    names: dict[str, str] = field(default_factory=dict)
    _index: dict[int, dict[str, int]] = field(default_factory=dict)
    _pattern: re.Pattern | None = None

    def __post_init__(self) -> None:
        if self.layout is None:
            return
        for year, table in self.tables.items():
            column = table.column(self.layout.name)
            self._index[year] = {name.casefold(): place for place, name in enumerate(column)}
            for name in column:
                self.names.setdefault(name.casefold(), name)
        if self.names:
            ordered = sorted(self.names, key=len, reverse=True)
            self._pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(name) for name in ordered) + r")(?!\w)",
                                       re.IGNORECASE)

    @property
    def years(self) -> list[int]:
        return sorted(self.tables)

    def row_of(self, year: int, name: str) -> int | None:
        return self._index.get(year, {}).get(name.casefold())

    def num(self, year: int, row: int, column: str) -> Decimal | None:
        return parse_num(self.tables[year].cell(row, column))

    def common_names(self, over: Sequence[int] | None = None) -> list[str]:
        """The names (first spelling, file order of the earliest snapshot) present in every snapshot of `over` (default:
        every snapshot)."""
        years = sorted(over) if over else self.years
        if not years or self.layout is None:
            return []
        return [self.names[key] for key in self._index[years[0]] if all(key in self._index[y] for y in years)]

    # What a text mentions.

    def entities_in(self, text: str) -> tuple[str, ...]:
        if self._pattern is None:
            return ()
        found: list[str] = []
        for match in self._pattern.finditer(text):
            name = self.names[match.group().casefold()]
            if name not in found:
                found.append(name)
        return tuple(found)

    def known_years(self) -> set[int]:
        return set(self.tables) | {year for wide in self.wides for year in wide.years}

    def missing_years_in(self, text: str) -> tuple[int, ...]:
        known = self.known_years()
        return tuple(year for year in mentioned_years(text) if year not in known)

    def years_in(self, text: str) -> tuple[int, ...]:
        """Known years mentioned in `text`, ordered with the requested column first: years explicitly paired with
        'column' come first, then years inside an interrogative sentence, then remaining mentions in order."""
        known = self.known_years()
        first_pos: dict[int, int] = {}
        for match in _YEAR.finditer(text):
            if _UNIT_FOLLOW.match(text, match.end()):
                continue
            year = int(match[1])
            if year in known and year not in first_pos:
                first_pos[year] = match.start()
        if len(first_pos) <= 1:
            return tuple(first_pos)
        col_pos: dict[int, int] = {}
        for year in first_pos:
            match = re.search(rf"\b(?:column\s+{year}|{year}\s+column)\b", text, re.IGNORECASE)
            if match is not None:
                col_pos[year] = match.start()
        q_pos: dict[int, int] = {}
        for sentence in re.finditer(r"[^.!?]+\?", text):
            for match in _YEAR.finditer(sentence.group()):
                year = int(match[1])
                if year in first_pos and year not in q_pos:
                    q_pos[year] = sentence.start() + match.start()

        def priority(year: int) -> tuple[int, int]:
            if year in col_pos:
                return (0, col_pos[year])
            if year in q_pos:
                return (1, q_pos[year])
            return (2, first_pos[year])

        return tuple(sorted(first_pos, key=priority))

    def columns_in(self, text: str) -> tuple[str, ...]:
        if self.layout is None:
            return ()
        words = tokens(text)
        wanted = set(words)
        found = []
        for column in self.layout.header:
            if column in (self.layout.name, self.layout.id_col):
                continue
            sig = significant_words(column)
            if sig and sig <= wanted:
                found.append((min(words.index(word) for word in sig), column))
        return tuple(column for _, column in sorted(found))

    def label_range_in(self, text: str) -> tuple[str, int, int] | None:
        """Two row labels of a wide table joined by a word like "through" or "to": the table and their rows in
        file order."""
        for wide in self.wides:
            spots = []
            for index in range(len(wide.rows)):
                for match in re.finditer(rf"(?<!\w){re.escape(wide.label(index))}(?!\w)", text, re.IGNORECASE):
                    spots.append((match.start(), match.end(), index))
            spots.sort()
            for (_, end, first), (start, _, second) in zip(spots, spots[1:]):
                if text[end:start].strip().casefold() in RANGE_JOINERS and first != second:
                    return wide.source_id, min(first, second), max(first, second)
        return None

    def scan(self, text: str) -> Signals:
        numbers = []
        years = self.years_in(text)
        for match in _NUMBER.finditer(text):
            value = parse_num(match.group())
            if value is not None and not (len(match.group()) == 4 and int(value) in years):
                numbers.append(value)
        fractions = tuple(Decimal(match[1]) / 100 for match in _PERCENT.finditer(text))
        words = categories(text)
        return Signals(self.entities_in(text), years, self.columns_in(text), words, words, tuple(numbers), fractions,
                       self.label_range_in(text), bool({fold(word) for word in AREA_WORDS} & set(tokens(text))),
                       self.missing_years_in(text))


def merge(own: Signals, whole: Signals) -> Signals:
    """Combine a part's signals with those of the whole question for any field the part omits (e.g. a short follow-up
    part with no entities or quantity words of its own)."""
    return Signals(own.entities or whole.entities, own.years or whole.years, own.columns or whole.columns,
                   own.words or whole.words, own.own_words, own.numbers or whole.numbers,
                   own.fractions or whole.fractions, own.label_range or whole.label_range,
                   own.area_words or whole.area_words, own.missing_years or whole.missing_years)


def choose_tables(tables: Sequence[Table], text: str) -> dict[int, Table]:
    """One table per year: of a year with a CSV and a GeoJSON file, the format the text names, else the CSV."""
    lowered = text.lower()
    named = [fmt for fmt in _FORMATS if fmt in lowered]
    prefer = named[0] if len(named) == 1 else "csv"
    chosen: dict[int, Table] = {}
    for table in tables:
        if table.year is None:
            continue
        if table.year not in chosen or (table.fmt == prefer and chosen[table.year].fmt != prefer):
            chosen[table.year] = table
    return chosen
