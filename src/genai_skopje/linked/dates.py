"""Dates and times of linked tables (F03, section E, 30.11.2026, experiment): reading a date by the convention the
guide gives, weekday checks, windows of the day, counts on a date and the refusal to convert without a time zone.

Everything is pure. A date that could be read two ways ("05/06/2024": both parts 12 or less) is never guessed: without a
convention it is "cannot be determined" (a `Fact` with value None and the reason in `note`). A fact function never
raises for a missing column; that fact is left out. The weekday numbers are those of `datetime.weekday()`: Monday 0.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from enum import Enum

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.codes import CodeMap, Columns, canonical_code, column_of


class DateConvention(Enum):
    """The order of the parts of a numeric date, as the reading guide gives it."""
    DMY = "dmy"
    MDY = "mdy"
    YMD = "ymd"


@dataclass(frozen=True)
class DateSettings:
    """Words and limits of the date tools. Weekday words are English only, full and short names, Monday first; a
    numeric weekday label is never guessed."""
    weekday_names: tuple[tuple[str, str], ...] = (
        ("monday", "mon"), ("tuesday", "tue"), ("wednesday", "wed"), ("thursday", "thu"),
        ("friday", "fri"), ("saturday", "sat"), ("sunday", "sun"))
    max_refs: int = 5
    # English month names, full and abbreviated, January first: a date "17 June 2031", "June 17, 2031", "17 Jun 2031".
    month_names: tuple[tuple[str, ...], ...] = (
        ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
        ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"),
        ("november", "nov"), ("december", "dec"))


_NUMERIC = re.compile(r"(?P<a>\d{1,4})[/.\-](?P<b>\d{1,2})[/.\-](?P<c>\d{1,4})\.?", re.ASCII)
_TIME = re.compile(r"(?P<h>\d{1,2}):(?P<m>\d{2})(?::(?P<s>\d{2})(?:[.,](?P<f>\d{1,9}))?)?\s?"
                   r"(?P<z>Z|[+-](?:0\d|1[0-4]):?(?:00|15|30|45))?", re.ASCII | re.IGNORECASE)
_SEP = r"\s*[/.\-]\s*"
_PATTERNS = (
    (re.compile(rf"\b(?:yyyy|yy){_SEP}mm{_SEP}dd\b|\byear{_SEP}month{_SEP}day\b|\biso\b"), DateConvention.YMD),
    (re.compile(rf"\bdd{_SEP}mm{_SEP}(?:yyyy|yy)\b|\bday{_SEP}month{_SEP}year\b"), DateConvention.DMY),
    (re.compile(rf"\bmm{_SEP}dd{_SEP}(?:yyyy|yy)\b|\bmonth{_SEP}day{_SEP}year\b"), DateConvention.MDY),
)


def _month_patterns(settings: DateSettings) -> tuple[dict[str, int], re.Pattern, re.Pattern]:
    names = {name: number for number, group in enumerate(settings.month_names, 1) for name in group}
    month = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    day = r"(?P<d>\d{1,2})(?:st|nd|rd|th)?"
    year = r"(?P<y>\d{4})(?!\d)"
    first = re.compile(rf"(?<![\d.:/-]){day}\s*(?:of\s+)?(?P<m>{month})(?![a-z])\.?,?\s*{year}", re.IGNORECASE)
    second = re.compile(rf"(?<![a-z])(?P<m>{month})(?![a-z])\.?\s*{day}(?![\d:])\s*,?\s*{year}", re.IGNORECASE)
    return names, first, second


def month_dates(text: str, settings: DateSettings = DateSettings()) -> list[tuple[date, int, int]]:
    """The dates written with a month name in `text`, as (date, start, end) in the order written: "17 June 2031",
    "17June 2031", "June 17, 2031", "17 Jun 2031" (a day suffix "th" and a dot after an abbreviation are read).
    A date that does not exist (30 February) is left out; no convention is needed, the month is a word."""
    names, first, second = _month_patterns(settings)
    found: list[tuple[date, int, int]] = []
    work = text
    for pattern in (first, second):
        for match in list(pattern.finditer(work)):
            parsed = _make(int(match["y"]), names[match["m"].lower()], int(match["d"]))
            work = work[:match.start()] + " " * (match.end() - match.start()) + work[match.end():]
            if parsed is not None:
                found.append((parsed, match.start(), match.end()))
    return sorted(found, key=lambda item: item[1])


def convention_from_text(text: str) -> DateConvention | None:
    """The convention a guide names ("dd/mm/yyyy", "DD-MM-YYYY", "day/month/year" -> DMY; "mm/dd/yyyy" -> MDY;
    "yyyy-mm-dd", "year/month/day", "ISO" -> YMD), or None when no pattern is there or two different ones are."""
    lowered = text.lower()
    found = {convention for pattern, convention in _PATTERNS if pattern.search(lowered)}
    return found.pop() if len(found) == 1 else None


def infer_convention(values: Iterable[str]) -> DateConvention | None:
    """The convention the VALUES show when the guide gives none: day-first when some value's first number is above 12
    and no value's second number is, month-first in the reverse case; None when neither or both show it. Year-first,
    empty and unreadable values say nothing."""
    first_big = second_big = False
    for raw in dict.fromkeys(values):
        found = _NUMERIC.fullmatch(" ".join(raw.strip().replace("T", " ").split()).partition(" ")[0])
        if found is None or len(found["a"]) == 4 or len(found["c"]) != 4:
            continue
        first_big |= int(found["a"]) > 12
        second_big |= int(found["b"]) > 12
    if first_big == second_big:
        return None
    return DateConvention.DMY if first_big else DateConvention.MDY


def _make(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(raw: str, convention: DateConvention | None = None) -> date | None:
    """The calendar date written in `raw` (an optional time after it is ignored), or None when it is empty, invalid or
    ambiguous. A year-first date (4-digit first part) is always read as year-month-day. Otherwise the convention is
    used; without one only an unambiguous date is read (a part above 12 shows which part is the day)."""
    return _parse(raw, convention)[0]


def is_ambiguous(raw: str, convention: DateConvention | None = None) -> bool:
    """True when `raw` is a numeric date that is valid in more than one way and the convention does not decide."""
    return _parse(raw, convention)[1]


def _parse(raw: str, convention: DateConvention | None) -> tuple[date | None, bool]:
    text = " ".join(raw.strip().replace("T", " ").split())
    return _parse_head(text.partition(" ")[0], convention)


def _parse_head(head: str, convention: DateConvention | None) -> tuple[date | None, bool]:
    found = _NUMERIC.fullmatch(head)
    if found is None:
        return None, False
    a, b, c = found["a"], int(found["b"]), found["c"]
    if len(a) == 4:
        return _make(int(a), b, int(c)), False
    if len(c) != 4:
        return None, False
    first, third = int(a), int(c)
    if convention is DateConvention.DMY:
        return _make(third, b, first), False
    if convention is DateConvention.MDY:
        return _make(third, first, b), False
    if convention is DateConvention.YMD:
        return None, False
    as_dmy, as_mdy = _make(third, b, first), _make(third, first, b)
    if as_dmy is not None and as_mdy is not None and first != b:
        return None, True
    return as_dmy or as_mdy, False


def _clock(raw: str) -> tuple[time, tzinfo | None] | None:
    """The time of day in `raw` and the zone it carries (a trailing "Z", "+hh:mm" or "+hhmm": hours 0-14, minutes 00,
    15, 30 or 45), or None when not readable. A range such as "09:00-17:00" is not a zone."""
    if len(raw) == 8 and raw[2] == ":" and raw[5] == ":" and raw[:2].isdigit() and raw[3:5].isdigit()             and raw[6:].isdigit() and raw.isascii():
        try:
            return time(int(raw[:2]), int(raw[3:5]), int(raw[6:])), None
        except ValueError:
            return None
    found = _TIME.fullmatch(raw.strip())
    if found is None:
        return None
    micro = int(found["f"][:6].ljust(6, "0")) if found["f"] else 0
    try:
        clock = time(int(found["h"]), int(found["m"]), int(found["s"] or 0), micro)
    except ValueError:
        return None
    zone = found["z"]
    if zone is None:
        return clock, None
    if zone.upper() == "Z":
        return clock, timezone.utc
    digits = zone[1:].replace(":", "")
    offset = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
    return clock, timezone(offset if zone[0] == "+" else -offset)


def parse_time(raw: str) -> time | None:
    """The time of day in "H:MM", "HH:MM:SS" or with fractional seconds ("09:00:00.000"), or None when empty or
    invalid. A trailing zone ("Z", "+02:00") is accepted and ignored here (see `parse_datetime`)."""
    found = _clock(raw)
    return None if found is None else found[0]


def _iso_stamp(raw: str) -> datetime | None:
    """The common case read fast: "YYYY-MM-DD HH:MM" or "YYYY-MM-DD HH:MM:SS" (a space or "T" between), no zone."""
    if (len(raw) in (16, 19) and raw[4] == "-" and raw[7] == "-" and raw[10] in " T" and raw[13] == ":"
            and (len(raw) == 16 or raw[16] == ":")):
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            return None
    return None


def _cell(raw: str, convention: DateConvention | None, time_raw: str, days: dict | None = None,
          clocks: dict | None = None, iso_tried: bool = False) -> tuple[datetime | None, bool, time | None]:
    """(date-time, date is ambiguous, time of day) of one cell. The time of day is given also when the date is
    ambiguous; None when the time is written and invalid. A zone written after the time makes the date-time aware.
    `days` and `clocks` cache the reading of a distinct date part and of a distinct time part; `iso_tried` says the
    caller already tried the fast ISO reading."""
    if not time_raw and not iso_tried:
        stamp = _iso_stamp(raw)
        if stamp is not None:
            return stamp, False, stamp.time()
    days = {} if days is None else days
    clocks = {} if clocks is None else clocks
    if "T" in raw or "  " in raw or raw != raw.strip():
        raw = " ".join(raw.strip().replace("T", " ").split())
    head, _, rest = raw.partition(" ")
    if head not in days:
        days[head] = _parse_head(head, convention)
    day, ambiguous = days[head]
    if day is None and not ambiguous:
        return None, False, None
    clock_text = time_raw.strip() or rest
    if clock_text not in clocks:
        clocks[clock_text] = (time(), None) if not clock_text else _clock(clock_text)
    found = clocks[clock_text]
    if found is None:
        return None, ambiguous, None
    if day is None:
        return None, True, found[0]
    return datetime.combine(day, found[0], tzinfo=found[1]), False, found[0]


def parse_datetime(raw: str, convention: DateConvention | None = None, time_raw: str = "") -> datetime | None:
    """A date-time from "date HH:MM[:SS[.fff]]" (a space or "T" between) or from `raw` as the date and `time_raw` as
    a separate time column. A date without a time is midnight. A trailing "Z" or "+hh:mm" makes the result carry that
    zone (an aware datetime); without one it is naive. None when the date is not readable (see `parse_date`) or a
    time is written and invalid."""
    return _cell(raw, convention, time_raw)[0]


@dataclass(frozen=True)
class ColumnDates:
    """The date-times of one column: `values[i]` is None when row i+1 is not readable; `ambiguous` and `invalid` hold
    the 0-based indexes of the rows left unread for that reason (empty cells are in neither). `clocks[i]` is the time
    of day of row i+1 when its time is readable, also when the date is ambiguous."""
    values: tuple[datetime | None, ...]
    ambiguous: tuple[int, ...]
    invalid: tuple[int, ...]
    clocks: tuple[time | None, ...] = ()


def read_column(columns: Columns, date_column: str, convention: DateConvention | None = None,
                time_column: str = "") -> ColumnDates | None:
    """Read a date column (and an optional separate time column) row by row. None when a named column is missing."""
    dates = column_of(columns, date_column)
    times = column_of(columns, time_column) if time_column else None
    if dates is None or (time_column and times is None):
        return None
    values: list[datetime | None] = []
    clocks: list[time | None] = []
    ambiguous: list[int] = []
    invalid: list[int] = []
    days: dict = {}
    clock_cache: dict = {}
    for index, raw in enumerate(dates):
        if times is None and (stamp := _iso_stamp(raw)) is not None:
            values.append(stamp)
            clocks.append(stamp.time())
            continue
        if not raw.strip():
            values.append(None)
            clocks.append(None)
            continue
        parsed, is_ambiguous_date, clock = _cell(raw, convention, times[index] if times is not None else "",
                                                 days, clock_cache, times is None)
        values.append(parsed)
        clocks.append(clock)
        if parsed is None:
            (ambiguous if is_ambiguous_date else invalid).append(index)
    return ColumnDates(tuple(values), tuple(ambiguous), tuple(invalid), tuple(clocks))


def _ref(table: str, index: int, field: str) -> RowRef:
    return RowRef(file=table, row=index + 1, field=field)


def _undetermined(name: str, reason: str, refs: tuple[RowRef, ...] = ()) -> Fact:
    return Fact("date", f"{name}: cannot be determined", None, "", refs, reason,
                f"{name[:1].upper()}{name[1:]} cannot be determined: {reason}.")


def _ambiguity_fact(name: str, table: str, date_column: str, read: ColumnDates, limit: int) -> Fact:
    refs = tuple(_ref(table, i, date_column) for i in read.ambiguous[:limit])
    return _undetermined(
        name, f"{len(read.ambiguous)} dates can be read two ways (day and month both 12 or less) and no date "
              "convention is given", refs)


def _unreadable_fact(name: str, date_column: str, read: ColumnDates) -> Fact:
    return _undetermined(name, f"no row of {date_column} can be read as a date ({len(read.invalid)} rows unreadable)")


def count_on_date(columns: Columns, table: str, date_column: str, day: date,
                  convention: DateConvention | None = None, time_column: str = "",
                  settings: DateSettings = DateSettings()) -> list[Fact]:
    """Facts: the number of records of `table` whose `date_column` (with an optional `time_column`) falls on `day`
    (any time of that day). Without a convention, a column with ambiguous dates gives one fact whose value is None
    ("cannot be determined") with the reason and refs of the first ambiguous rows. A missing column gives no fact.
    Unreadable rows are not counted and their number is in the note."""
    read = read_column(columns, date_column, convention, time_column)
    if read is None:
        return []
    name = f"records of table {table} dated {day.isoformat()} by column {date_column}"
    if read.ambiguous:
        return [_ambiguity_fact(name, table, date_column, read, settings.max_refs)]
    if read.invalid and all(v is None for v in read.values):
        return [_unreadable_fact(name, date_column, read)]
    hits = [i for i, v in enumerate(read.values) if v is not None and v.date() == day]
    note = f"{len(read.invalid)} rows with an unreadable date skipped" if read.invalid else ""
    refs = tuple(_ref(table, i, date_column) for i in hits[:settings.max_refs])
    detail = f" ({note})" if note else ""
    return [Fact("date", name, len(hits), "count", refs, note,
                 f"{len(hits)} records of table {table} are dated {day.isoformat()} (by column {date_column}){detail}.")]


def weekday_of_label(label: str, settings: DateSettings = DateSettings()) -> int | None:
    """The weekday number (Monday 0) of an English weekday word, full or short, any case; None for anything else,
    a numeric label included."""
    word = label.strip().lower().rstrip(".")
    for number, names in enumerate(settings.weekday_names):
        if word in names:
            return number
    return None


def weekdays_from_text(text: str, settings: DateSettings = DateSettings()) -> frozenset[int]:
    """The set of weekday numbers whose English words (full or short) appear as whole words in `text`."""
    words = set(re.findall(r"[a-z]+", text.lower()))
    return frozenset(n for n, names in enumerate(settings.weekday_names) if words & set(names))


def weekday_mismatch_facts(columns: Columns, table: str, date_column: str, weekday_column: str, codes: CodeMap,
                           convention: DateConvention | None = None,
                           settings: DateSettings = DateSettings()) -> list[Fact]:
    """Facts: how many rows of `table` have a coded weekday (`weekday_column`, translated by `codes`; a value with
    no code is taken as the word itself) that differs from the weekday of the calendar date in `date_column`. The
    fact's refs are the first `settings.max_refs` mismatching rows; the note counts the rows not compared (empty or
    unreadable date, or a label that is not an English weekday word). Ambiguous dates without a convention give a
    "cannot be determined" fact. A missing column gives no fact."""
    read = read_column(columns, date_column, convention)
    labels = column_of(columns, weekday_column)
    if read is None or labels is None:
        return []
    name = f"rows of table {table} whose {weekday_column} does not match the weekday of {date_column}"
    if read.ambiguous:
        return [_ambiguity_fact(name, table, date_column, read, settings.max_refs)]
    if read.invalid and all(v is None for v in read.values):
        return [_unreadable_fact(name, date_column, read)]
    mismatches: list[int] = []
    skipped = 0
    coded_of: dict[str, int | None] = {}
    for index, stamp in enumerate(read.values):
        raw_label = labels[index]
        if raw_label not in coded_of:
            coded_of[raw_label] = weekday_of_label(codes.get(canonical_code(raw_label), raw_label), settings)
        coded = coded_of[raw_label]
        if stamp is None or coded is None:
            skipped += 1
        elif stamp.weekday() != coded:
            mismatches.append(index)
    refs = tuple(_ref(table, i, weekday_column) for i in mismatches[:settings.max_refs])
    note = f"{skipped} rows not compared" if skipped else ""
    detail = f" ({note})" if note else ""
    return [Fact("date", name, len(mismatches), "count", refs, note,
                 f"{len(mismatches)} rows of table {table} have a weekday in {weekday_column} that does not match the "
                 f"calendar weekday of {date_column}{detail}.")]


@dataclass(frozen=True)
class Window:
    """A window of the day: `start` included, `end` excluded. When `end` is not after `start` it runs over midnight."""
    start: time
    end: time

    def contains(self, clock: time) -> bool:
        if self.start < self.end:
            return self.start <= clock < self.end
        return clock >= self.start or clock < self.end


def window_count_facts(columns: Columns, table: str, date_column: str, windows: Sequence[Window],
                       weekdays: frozenset[int] | None = None, convention: DateConvention | None = None,
                       time_column: str = "", settings: DateSettings = DateSettings()) -> list[Fact]:
    """Facts: the number of records of `table` whose time of day is in any of `windows` (joined by "or"; start
    counted, end not) and whose calendar weekday is in `weekdays` (None: every day). The time comes from the
    date-time text of `date_column` or from `time_column`; a date written without a time is midnight. Unreadable
    rows are not counted (their number is in the note). Ambiguous dates without a convention give a "cannot be
    determined" fact when `weekdays` is given; without `weekdays` only the time is needed, so an ambiguous date is
    counted by its time. A column with no readable row at all is "cannot be determined". A missing column gives no
    fact."""
    read = read_column(columns, date_column, convention, time_column)
    if read is None:
        return []
    shown = ", ".join(f"{w.start.strftime('%H:%M:%S')}-{w.end.strftime('%H:%M:%S')}" for w in windows)
    days = "" if weekdays is None else " on weekdays " + ",".join(str(d) for d in sorted(weekdays))
    name = f"records of table {table} in windows {shown} of {date_column}{days}"
    if weekdays is not None and read.ambiguous:
        return [_ambiguity_fact(name, table, date_column, read, settings.max_refs)]
    unread = len(read.invalid) + sum(1 for i in read.ambiguous if weekdays is not None or read.clocks[i] is None)
    if read.invalid and all(c is None for c in read.clocks):
        return [_unreadable_fact(name, date_column, read)]
    hits = []
    for i, clock in enumerate(read.clocks):
        stamp = read.values[i]
        if clock is None or (weekdays is not None and (stamp is None or stamp.weekday() not in weekdays)):
            continue
        if any(w.contains(clock) for w in windows):
            hits.append(i)
    note = f"{unread} rows with an unreadable date skipped" if unread else ""
    refs = tuple(_ref(table, i, date_column) for i in hits[:settings.max_refs])
    names = ", ".join(settings.weekday_names[d][0].capitalize() for d in sorted(weekdays or ()))
    on_days = f" on {names}" if weekdays is not None else ""
    detail = f" ({note})" if note else ""
    return [Fact("date", name, len(hits), "count", refs, note,
                 f"{len(hits)} records of table {table} have a time of day in {shown} by {date_column}{on_days} "
                 f"(start included, end excluded){detail}.")]


def to_utc(stamp: datetime, source_zone: str | None) -> datetime | None:
    """`stamp` in UTC. A stamp that carries its own zone (aware, see `parse_datetime`) is converted by it and
    `source_zone` is not used. Otherwise `source_zone` must be "UTC", "Z" or a fixed offset ("+02:00", "-0530"); None
    when the zone is not given, not a fixed offset (a named zone is not converted here) or out of range (24 hours or
    more, 60 minutes or more)."""
    if stamp.tzinfo is not None:
        return stamp.astimezone(timezone.utc)
    if source_zone is None or not source_zone.strip():
        return None
    text = source_zone.strip().upper()
    if text in ("UTC", "Z", "GMT"):
        return stamp.replace(tzinfo=timezone.utc)
    found = re.fullmatch(r"(?:UTC)?([+-])(\d{1,2}):?(\d{2})?", text, re.ASCII)
    if found is None:
        return None
    hours, minutes = int(found[2]), int(found[3] or 0)
    if hours >= 24 or minutes >= 60:
        return None
    offset = timedelta(hours=hours, minutes=minutes)
    zone = timezone(offset if found[1] == "+" else -offset)
    return stamp.replace(tzinfo=zone).astimezone(timezone.utc)


def utc_facts(columns: Columns, table: str, date_column: str, source_zone: str | None,
              convention: DateConvention | None = None, time_column: str = "",
              settings: DateSettings = DateSettings()) -> list[Fact]:
    """Facts: the first `settings.max_refs` readable date-times of `table` converted to UTC (value: text, unit
    "datetime", ref: the row). A value that carries its own zone ("2031-03-03 09:00Z", "...+02:00") is converted by
    it. For the others, when `source_zone` is None, empty, not a fixed offset or out of range, no number is made: one
    fact with value None, "cannot be determined", and the reason (the source gives no time zone) when no value
    carries a zone either. A missing column gives no fact."""
    read = read_column(columns, date_column, convention, time_column)
    if read is None:
        return []
    name = f"{date_column} of table {table} in UTC"
    carries_zone = any(v is not None and v.tzinfo is not None for v in read.values)
    if not carries_zone:
        if source_zone is None or not source_zone.strip():
            return [_undetermined(name, "the source has no time zone, so a time cannot be converted to UTC")]
        if to_utc(datetime(2000, 1, 1), source_zone) is None:
            return [_undetermined(name, f"the time zone {source_zone.strip()!r} is not a fixed offset or UTC")]
    usable_zone = source_zone is not None and to_utc(datetime(2000, 1, 1), source_zone) is not None
    left_out = 0 if usable_zone else sum(1 for v in read.values if v is not None and v.tzinfo is None)
    tail = f"; {left_out} values without a zone left out" if left_out else ""
    facts = []
    for index, stamp in enumerate(read.values):
        if stamp is None:
            continue
        converted = to_utc(stamp, source_zone)
        if converted is not None:
            origin = "its own zone" if stamp.tzinfo is not None else f"source zone {(source_zone or '').strip()}"
            text = converted.strftime("%Y-%m-%d %H:%M:%S")
            facts.append(Fact("date", f"{name} (row {index + 1})", text, "datetime",
                              (_ref(table, index, date_column),), origin + tail,
                              f"Row {index + 1} of table {table}: {date_column} is {text} UTC "
                              f"(converted by {origin}{tail})."))
        if len(facts) >= settings.max_refs:
            break
    return facts
