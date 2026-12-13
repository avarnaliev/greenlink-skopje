"""The shared base of the table facts (family F02, experiment): limits, mentions, parsing of raw cell text, the kind
of a column and the date key of a table.

Everything is general for any CSV tables: no column name, date or constant of a real data set is known here. Pure
functions, no I/O, no model.
"""

import math
import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Context, Decimal

from genai_skopje.gtfs.facts import ROW_KEY, Fact, Feed, Row, RowRef, Value

Tables = Feed

__all__ = ["Feed", "Row", "ROW_KEY", "Fact", "RowRef", "Value", "Tables", "TABLE_TOPICS", "TableLimits",
           "TableMentions", "KINDS", "DateKey", "parse_number", "parse_date", "parse_datetime", "parse_time",
           "compact_date", "column_names", "column_kind", "cell_value", "find_date_key", "row_date", "row_subkey",
           "measure_columns", "fact_cache", "seed_date_key", "table_grain", "round_half_up", "fmt_number", "normalize_name"]


def normalize_name(name: str) -> str:
    """The form in which table and column names are matched: lower case, runs of spaces and underscores as one `_`."""
    return re.sub(r"[\s_]+", "_", name.strip().lower())


TABLE_TOPICS = ("inventory", "keys", "grid", "mention", "agreement", "identity", "extreme", "analysis")
KINDS = ("empty", "int", "float", "date", "datetime", "time", "text")


@dataclass(frozen=True)
class TableLimits:
    # Items in any listed set (missing labels, differing dates, ...).
    max_list: int = 20
    # Items shown in a list inside one fact (then "and N more").
    max_shown: int = 5
    # Column pairs tried as key candidates.
    max_key_pairs: int = 200
    # Integer measures considered for the identity c = a + b.
    max_identity_columns: int = 12
    # Analysis requests the model may write.
    max_requests: int = 8
    # Rows of a grouped result returned as facts.
    max_groups: int = 30
    # Rows of a top-n result.
    max_top: int = 20
    # Decimals of a computed number when the Context does not say.
    default_decimals: int = 2
    # Characters of one flattened document.
    max_doc_chars: int = 6000
    # Characters of all flattened documents together.
    max_docs_chars: int = 16000
    # Fewer matching rows than this are called too few for a general conclusion (0: never said).
    small_sample: int = 0
    # Whole rows shown per mentioned date or key.
    max_mentioned_rows: int = 10
    # Mentioned dates, and numbers beside a column name, that get facts.
    max_mentions: int = 8
    # Largest integer taken for a sub-key (minutes of a day: 0..1439).
    max_subkey_int: int = 1439
    # Years between which an eight-digit number is read as a compact date (YYYYMMDD).
    compact_year_min: int = 1900
    compact_year_max: int = 2100
    # Columns of one table listed in the prompt of call A.
    max_prompt_columns: int = 40
    # A text column with at most this many distinct values has them listed (with counts) in the prompt of call A.
    max_listed_values: int = 12
    # Characters of one listed value.
    max_listed_chars: int = 40
    # Columns allowed in group_by.
    max_group_by: int = 2
    # Decimals a request may ask for (0 to this).
    max_decimals: int = 10
    # Close matches suggested for a wrong value or name, the lowest similarity and the candidates searched.
    close_matches: int = 5
    close_cutoff: float = 0.5
    max_close_candidates: int = 5000
    # Column names suggested when a column is unknown.
    max_suggestions: int = 20
    # Share of rows (with all three values) in which c = a + b must hold for the identity to be reported.
    identity_min_share: float = 0.9


@dataclass(frozen=True)
class TableMentions:
    dates: tuple[date, ...] = ()
    # Raw values found in key-like columns.
    keys: tuple[str, ...] = ()
    # (column name as in the table, raw number text) for a number beside a column name.
    indexed: tuple[tuple[str, str], ...] = ()
    numbers: tuple[str, ...] = ()


_NUMBER = re.compile(r"[+-]?\d+(\.\d+)?([eE][+-]?\d+)?")
_DATE = re.compile(r"(\d{4})[-/](\d{2})[-/](\d{2})")
_DATETIME = re.compile(r"(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?(Z|[+-]\d{2}:\d{2})?")
_TIME = re.compile(r"(\d{2}):(\d{2})(?::(\d{2}))?")


def parse_number(text: str) -> int | float | None:
    m = _NUMBER.fullmatch(text)
    if not m:
        return None
    if m.group(1) is None and m.group(2) is None:
        try:
            return int(text)
        except ValueError:  # more digits than Python converts
            return None
    value = float(text)
    return value if abs(value) != float("inf") else None


def parse_datetime(text: str) -> datetime | None:
    m = _DATETIME.fullmatch(text)
    if not m:
        return None
    year, month, day, hour, minute = (int(m.group(i)) for i in range(1, 6))
    second = int(m.group(6) or 0)
    micro = int((m.group(7) or "0").ljust(6, "0"))
    tz = None
    if m.group(8):
        if m.group(8) == "Z":
            tz = timezone.utc
        else:
            sign = -1 if m.group(8)[0] == "-" else 1
            tz = timezone(sign * timedelta(hours=int(m.group(8)[1:3]), minutes=int(m.group(8)[4:6])))
    try:
        return datetime(year, month, day, hour, minute, second, micro, tzinfo=tz)
    except ValueError:
        return None


def parse_date(text: str) -> date | None:
    m = _DATE.fullmatch(text)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    moment = parse_datetime(text)
    return moment.date() if moment else None


def parse_time(text: str) -> time | None:
    m = _TIME.fullmatch(text)
    if not m:
        return None
    try:
        return time(int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
    except ValueError:
        return None


def compact_date(text: str, limits: "TableLimits | None" = None) -> date | None:
    if len(text) != 8 or not text.isascii() or not text.isdigit():
        return None
    try:
        parsed = date(int(text[:4]), int(text[4:6]), int(text[6:]))
    except ValueError:
        return None
    lim = limits or TableLimits()
    return parsed if lim.compact_year_min <= parsed.year <= lim.compact_year_max else None


def column_names(rows: tuple[Row, ...]) -> tuple[str, ...]:
    names: dict[str, None] = {}
    for row in rows:
        for name in row:
            if name != ROW_KEY:
                names.setdefault(name)
    return tuple(names)


def _values(rows: tuple[Row, ...], column: str) -> list[str]:
    return [v for v in (row.get(column, "").strip() for row in rows) if v]


# The kinds and date keys found inside `fact_cache()`: the rows are kept in the entry, so an id is never reused.
_CACHE: ContextVar[dict | None] = ContextVar("table_fact_cache", default=None)


@contextmanager
def fact_cache() -> Iterator[None]:
    """Within this block the kind of a column and the date key of a table are found once per (rows, name)."""
    token = _CACHE.set({})
    try:
        yield
    finally:
        _CACHE.reset(token)


def seed_date_key(rows: tuple[Row, ...], stem: str, limits: "TableLimits | None", key: "DateKey | None") -> None:
    """Inside `fact_cache()`: the date key already found for `rows` (a copy of them with fewer columns) is theirs too."""
    cache = _CACHE.get()
    if cache is not None:
        cache[("key", id(rows), stem, limits or TableLimits())] = (rows, key)


def column_kind(rows: tuple[Row, ...], column: str, limits: "TableLimits | None" = None) -> str:
    cache = _CACHE.get()
    if cache is None:
        return _column_kind(rows, column, limits)
    entry = cache.get(("kind", id(rows), column, limits))
    if entry is None:
        entry = cache[("kind", id(rows), column, limits)] = (rows, _column_kind(rows, column, limits))
    return entry[1]


def _column_kind(rows: tuple[Row, ...], column: str, limits: "TableLimits | None") -> str:
    values = _values(rows, column)
    if not values:
        return "empty"
    if all(parse_datetime(v) for v in values):
        return "datetime"
    if all(parse_date(v) for v in values):
        return "date"
    if all(parse_time(v) for v in values):
        return "time"
    if all(compact_date(v, limits) for v in values):
        return "date"
    numbers = [parse_number(v) for v in values]
    if all(n is not None for n in numbers):
        return "int" if all(isinstance(n, int) for n in numbers) else "float"
    return "text"


def cell_value(raw: str, kind: str) -> int | float | date | datetime | time | str | None:
    text = raw.strip()
    if not text or kind == "empty":
        return None
    if kind == "int":
        number = parse_number(text)
        return number if isinstance(number, int) else None
    if kind == "float":
        number = parse_number(text)
        return None if number is None else float(number)
    if kind == "date":
        return parse_date(text) or compact_date(text)
    if kind == "datetime":
        return parse_datetime(text)
    if kind == "time":
        return parse_time(text)
    return text


@dataclass(frozen=True)
class DateKey:
    table: str
    date_column: str
    subkey_column: str | None
    # True: one date-time column gives the date and, as sub-key, its time.
    from_datetime: bool = False


def row_date(row: Row, key: DateKey) -> date | None:
    text = row.get(key.date_column, "").strip()
    return parse_date(text) or (None if key.from_datetime else compact_date(text))


def row_subkey(row: Row, key: DateKey) -> str | None:
    if key.subkey_column is None:
        return None
    raw = row.get(key.subkey_column, "").strip()
    if not key.from_datetime:
        return raw or None
    moment = parse_datetime(raw)
    if moment is None:
        return None
    return moment.strftime("%H:%M" if moment.second == 0 and moment.microsecond == 0 else "%H:%M:%S")


def find_date_key(tables: Tables, stem: str, limits: "TableLimits | None" = None) -> DateKey | None:
    limits = limits or TableLimits()
    rows = tables.rows(stem)
    cache = _CACHE.get()
    if cache is None:
        return _find_date_key(rows, stem, limits)
    entry = cache.get(("key", id(rows), stem, limits))
    if entry is None:
        entry = cache[("key", id(rows), stem, limits)] = (rows, _find_date_key(rows, stem, limits))
    return entry[1]


def _find_date_key(rows: tuple[Row, ...], stem: str, limits: TableLimits) -> DateKey | None:
    names = column_names(rows)
    kinds = {name: column_kind(rows, name, limits) for name in names}
    date_column = next((n for n in names if kinds[n] in ("date", "datetime")), None)
    if date_column is None:
        return None
    if kinds[date_column] == "datetime":
        key = DateKey(stem, date_column, date_column, True)
        times: dict[date, set[str | None]] = {}
        for row in rows:
            day = row_date(row, key)
            if day is not None:
                times.setdefault(day, set()).add(row_subkey(row, key))
        if any(len(v) > 1 for v in times.values()):
            return key
        return DateKey(stem, date_column, None, True)
    plain = DateKey(stem, date_column, None)
    days = [d for d in (row_date(r, plain) for r in rows) if d is not None]
    if len(set(days)) == len(days):
        return plain
    for wanted in ("number", "text"):
        best: tuple[int, str] | None = None
        for name in names:
            if name == date_column or not _fits(rows, name, kinds[name], wanted, limits):
                continue
            seen = {(day, row.get(name, "").strip()) for row in rows if (day := row_date(row, plain)) is not None}
            if len(seen) != len(days):
                continue
            # The real sub-key repeats across dates; a measure that happens to be unique per date does not.
            distinct = len({value for _, value in seen})
            if best is None or distinct < best[0]:
                best = (distinct, name)
        if best is not None:
            return DateKey(stem, date_column, best[1])
    return plain


def _fits(rows: tuple[Row, ...], name: str, kind: str, wanted: str, limits: TableLimits) -> bool:
    if wanted == "text":
        return kind == "text"
    if kind == "time":
        return True
    return kind == "int" and all(0 <= int(v) <= limits.max_subkey_int for v in _values(rows, name))


def measure_columns(tables: Tables, stem: str, key: DateKey | None) -> tuple[str, ...]:
    rows = tables.rows(stem)
    skip = {key.date_column, key.subkey_column} if key else set()
    return tuple(n for n in column_names(rows) if n not in skip and column_kind(rows, n) in ("int", "float"))


def table_grain(tables: Tables, stem: str) -> int:
    """Rows per distinct date: the most common count (the larger on a tie); 0 without a date key."""
    key = find_date_key(tables, stem)
    if key is None:
        return 0
    counts = Counter(d for d in (row_date(r, key) for r in tables.rows(stem)) if d is not None)
    if not counts:
        return 0
    return max(Counter(counts.values()).items(), key=lambda item: (item[1], item[0]))[0]


# Enough digits for any float (up to 309 integer digits) with the decimals asked for.
_ROUNDING = Context(prec=400, rounding=ROUND_HALF_UP)


def round_half_up(value: float, decimals: int) -> float:
    if not math.isfinite(value):
        return value
    return float(Decimal(repr(value)).quantize(Decimal(1).scaleb(-decimals), context=_ROUNDING))


def fmt_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    text = repr(value)
    return format(Decimal(text), "f") if "e" in text and abs(value) < 1e16 else text
