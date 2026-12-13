"""The period of each GTFS feed among the sources of a question, and the one feed that holds every date the question
may mean (package E4, 29.11.2026), without any model.

A feed is a source with a GTFS calendar.txt or calendar_dates.txt and at least one other GTFS table; a calendar file
given as a source of its own is no feed (review 1). Its period runs from the first start_date to the last end_date of
its calendar, plus the dates its calendar_dates add (exception_type 1; a removed day, 2, covers nothing). A feed whose
calendar tables cannot be read or hold a date that is no date is not counted, so no feed is chosen by a guess.
"""

import re
import sqlite3
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import PurePosixPath

from genai_skopje.sql.store import SourceSql, TableMeta

_CALENDAR, _CALENDAR_DATES = "calendar", "calendar_dates"
# The files of a GTFS feed (the GTFS Schedule reference).
_GTFS_TABLES = frozenset({"agency", "stops", "routes", "trips", "stop_times", _CALENDAR, _CALENDAR_DATES,
                          "fare_attributes", "fare_rules", "shapes", "frequencies", "transfers", "pathways", "levels",
                          "feed_info", "translations", "attributions"})
_ADDED = "1"
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class FeedPeriod:
    """The calendar range of a feed (both None without a calendar) and the dates its calendar_dates add."""
    start: date | None
    end: date | None
    days: frozenset[date]

    def covers(self, day: date) -> bool:
        in_range = self.start is not None and self.end is not None and self.start <= day <= self.end
        return in_range or day in self.days


def _stem(table: TableMeta) -> str:
    return (PurePosixPath(table.member_path).stem if table.member_path else table.name).lower()


def _gtfs_date(value: object) -> date:
    """A GTFS date as YYYYMMDD or YYYY-MM-DD; ValueError for anything else."""
    text = str(value).strip() if isinstance(value, (int, str)) and not isinstance(value, bool) else ""
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:]))
    if _ISO_RE.fullmatch(text[:10]):
        return date.fromisoformat(text[:10])
    raise ValueError(f"not a GTFS date: {value!r}")


def _column(table: TableMeta, name: str) -> str:
    found = next((col.name for col in table.columns if col.name.lower() == name), None)
    if found is None:
        raise ValueError(f"{table.name} has no column {name}")
    return found


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _values(conn: sqlite3.Connection, table: TableMeta, *names: str) -> list[date]:
    cols = ", ".join(_quote(_column(table, name)) for name in names)
    rows = conn.execute(f"SELECT DISTINCT {cols} FROM {_quote(table.name)}").fetchall()
    return [_gtfs_date(value) for row in rows for value in row]


def _added_days(conn: sqlite3.Connection, table: TableMeta) -> list[date]:
    """The dates of `table` with a service added (exception_type 1); every date is checked."""
    cols = ", ".join(_quote(_column(table, name)) for name in ("date", "exception_type"))
    rows = conn.execute(f"SELECT DISTINCT {cols} FROM {_quote(table.name)}").fetchall()
    return [day for value, kind in rows if (day := _gtfs_date(value)) and str(kind).strip() == _ADDED]


def feed_period(mat: SourceSql) -> FeedPeriod | None:
    """The period of the feed `mat`; None when it is no GTFS feed, has no date at all, or its calendar is damaged."""
    calendars = [t for t in mat.tables if _stem(t) == _CALENDAR]
    exceptions = [t for t in mat.tables if _stem(t) == _CALENDAR_DATES]
    gtfs = {_stem(t) for t in mat.tables} & _GTFS_TABLES
    if mat.db_path is None or not (calendars or exceptions) or len(gtfs) < 2:
        return None
    try:
        conn = sqlite3.connect(f"{mat.db_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            conn.execute("PRAGMA query_only = ON")
            starts = [day for t in calendars for day in _values(conn, t, "start_date")]
            ends = [day for t in calendars for day in _values(conn, t, "end_date")]
            days = frozenset(day for t in exceptions for day in _added_days(conn, t))
        finally:
            conn.close()
    except (sqlite3.Error, ValueError, OSError):
        return None
    start, end = (min(starts), max(ends)) if starts and ends else (None, None)
    if start is None and not days:
        return None
    return FeedPeriod(start, end, days)


def feed_for_dates(days: Collection[date], periods: Mapping[str, FeedPeriod]) -> str | None:
    """The one feed of `periods` that covers every date of `days`, when there are at least two feeds; None when there
    is no date, fewer than two feeds, or not exactly one feed covers them all."""
    if not days or len(periods) < 2:
        return None
    covering = [sid for sid, period in periods.items() if all(period.covers(day) for day in days)]
    return covering[0] if len(covering) == 1 else None
