"""The big files of a GTFS feed read as streams (family F01, 30.11.2026, experiment).

`stop_times` and `shapes` of a real feed have millions of rows, so they are never held whole. Each is read row by row:
the exact number of rows is always kept, `shapes` also gives its points and its distinct shape_id values (and no rows),
and `stop_times` keeps only the rows a question needs: the rows of the trips it mentions and of the trips its
transfers name, or, with no trip at all, the rows of the stops it mentions and their children and parents. What is kept
has a limit; over it the rows are left out (the facts about rows are then not given), never the whole question.
Nothing here knows any id or name of a particular feed.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from genai_skopje.config import ReaderSettings
from genai_skopje.gtfs.core import _ancestors, _children_map, _descendants, _first_by
from genai_skopje.gtfs.facts import ROW_KEY, Feed, Mentions, Row
from genai_skopje.readers import Input
from genai_skopje.readers.tables import _rows

STREAMED = ("stop_times", "shapes")
STOP_TIMES = "stop_times"


@dataclass(frozen=True)
class StopTimeFilter:
    """The rows of stop_times a question needs. `trips` are the mentioned trips, `extra_trips` those only the transfers
    name (dropped first when there are too many rows), `stops` the stops whose rows are kept when no trip is needed."""
    trips: frozenset[str] = frozenset()
    extra_trips: frozenset[str] = frozenset()
    stops: frozenset[str] = frozenset()
    limit: int = 0

    def is_empty(self) -> bool:
        return not (self.trips or self.extra_trips or self.stops)


def make_row(names: Sequence[str], fields: Sequence[tuple[str, str]], number: int) -> Row:
    row = {name.strip().lower(): value.strip() for name, value in fields}
    for name in names:
        row.setdefault(name.strip().lower(), "")
    row[ROW_KEY] = str(number)
    return row


def stop_time_filter(feed: Feed, found: Mentions, fact_limit: int, keep_limit: int) -> StopTimeFilter:
    """What a question needs of stop_times, by the same rules as core.transfer_facts: the transfers that involve a
    mentioned stop (or its children and parents) or trip, `fact_limit` of them, add their trips."""
    stops_by_id = _first_by(feed.rows("stops"), "stop_id")
    children = _children_map(feed)
    related: set[str] = set()
    for stop in found.stops:
        related.update(_descendants(children, stop))
        related.update(_ancestors(stops_by_id, stop))
    wanted = set(found.trips)
    extra: set[str] = set()
    if found.stops or found.trips:
        shown = 0
        for row in feed.rows("transfers"):
            involved = (any(row.get(c, "") in related for c in ("from_stop_id", "to_stop_id"))
                        or any(row.get(c, "") in wanted for c in ("from_trip_id", "to_trip_id")))
            if not involved:
                continue
            if shown >= max(fact_limit, 0):
                break
            shown += 1
            extra.update(trip for trip in (row.get("from_trip_id", ""), row.get("to_trip_id", "")) if trip)
    extra -= wanted
    # The rows of the mentioned stops are kept too: a stop and a date ask for the trips that stop there.
    stops = frozenset(related)
    return StopTimeFilter(frozenset(wanted), frozenset(extra), stops, keep_limit)


def _column(names: Sequence[str], wanted: str) -> int | None:
    lowered = [name.strip().lower() for name in names]
    return lowered.index(wanted) if wanted in lowered else None


def _cell(fields: Sequence[tuple[str, str]], index: int | None) -> str:
    return fields[index][1].strip() if index is not None and index < len(fields) else ""


def count_rows(inp: Input, readers: ReaderSettings) -> int:
    """The exact number of data rows of a file, read as a stream."""
    count = 0
    for number, _, _ in _rows(inp, readers):
        count = number
    return count


def shape_stats(inp: Input, readers: ReaderSettings) -> tuple[int, int | None]:
    """The points of shapes and its distinct shape_id values (None when the file has no shape_id column)."""
    points, column, distinct = 0, None, set()
    for number, names, fields in _rows(inp, readers):
        if number == 0:
            column = _column(names, "shape_id")
            continue
        points = number
        if column is not None:
            distinct.add(_cell(fields, column))
    return points, (len(distinct - {""}) if column is not None else None)


def _sequence(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def trip_ends(inp: Input, readers: ReaderSettings, trips: frozenset[str]) -> dict[str, tuple[str, str]]:
    """For each of `trips`, the stop_id of its first and of its last row by stop_sequence (a row with a damaged
    sequence is skipped), read as a stream that holds only these trips: the memory is the number of trips."""
    low: dict[str, tuple[int, str]] = {}
    high: dict[str, tuple[int, str]] = {}
    trip_col = stop_col = seq_col = None
    for number, names, fields in _rows(inp, readers):
        if number == 0:
            trip_col, stop_col, seq_col = (_column(names, name) for name in ("trip_id", "stop_id", "stop_sequence"))
            continue
        trip = _cell(fields, trip_col)
        sequence = _sequence(_cell(fields, seq_col))
        if trip not in trips or sequence is None:
            continue
        stop = _cell(fields, stop_col)
        if trip not in low or sequence < low[trip][0]:
            low[trip] = (sequence, stop)
        if trip not in high or sequence > high[trip][0]:
            high[trip] = (sequence, stop)
    return {trip: (low[trip][1], high[trip][1]) for trip in low}


def filtered_stop_times(inp: Input, readers: ReaderSettings, flt: StopTimeFilter) -> tuple[tuple[Row, ...], bool]:
    """The rows of stop_times the filter keeps, in file order, and whether the rows of the stops were left out for
    being over the limit. The rows of the trips are none when they are over the limit."""
    primary: list[Row] = []
    secondary: list[Row] = []
    by_stop: list[Row] = []
    over_primary = over_secondary = over_stops = False
    trip_col = stop_col = None
    for number, names, fields in _rows(inp, readers):
        if number == 0:
            trip_col, stop_col = _column(names, "trip_id"), _column(names, "stop_id")
            continue
        trip = _cell(fields, trip_col)
        mine = False
        if trip in flt.trips:
            mine = True
            if not over_primary:
                primary.append(make_row(names, fields, number))
                if len(primary) > flt.limit:
                    over_primary = True
                    primary.clear()
        elif trip in flt.extra_trips:
            mine = True
            if not over_secondary:
                secondary.append(make_row(names, fields, number))
                if len(primary) + len(secondary) > flt.limit:
                    over_secondary = True
                    secondary.clear()
        if not mine and flt.stops and not over_stops and _cell(fields, stop_col) in flt.stops:
            by_stop.append(make_row(names, fields, number))
            if len(by_stop) > flt.limit:
                over_stops = True
                by_stop.clear()
    if over_primary:
        primary = []
    if over_secondary or len(primary) + len(secondary) > flt.limit:
        secondary = []
    rows = [*primary, *secondary, *by_stop]
    return tuple(sorted(rows, key=lambda row: int(row[ROW_KEY]))), over_stops
