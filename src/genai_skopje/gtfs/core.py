"""The core fact functions of the GTFS fact sheet (family F01, 30.11.2026, experiment): the feed overview, the calendar
and its exceptions, the active trips of a date, the times of a trip (past 24:00, local and UTC), transfers and the
inheritance of locations.

Every function takes a Feed and returns a list of Fact. None of them raises for a missing file, column or row, or for a
damaged value: that fact is left out. The order is deterministic (file order, or sorted keys). Nothing here knows an id,
a name, a date or a time zone of a particular feed. The rules are those of the GTFS Schedule reference
(https://gtfs.org/schedule/reference/).
"""

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from genai_skopje.gtfs.facts import (
    BIKES_ALLOWED, DIRECTION_ID, EXCEPTION_TYPE, LOCATION_TYPE, PATHWAY_MODE, ROUTE_TYPE, ROW_KEY,
    TRANSFER_TYPE, WHEELCHAIR_ACCESSIBLE, WHEELCHAIR_BOARDING, Fact, Feed, Row, RowRef, meaning,
)

# The standard files of the GTFS Schedule reference, by stem.
STANDARD_FILES = (
    "agency", "stops", "routes", "trips", "stop_times", "calendar", "calendar_dates", "fare_attributes",
    "fare_rules", "timeframes", "fare_media", "fare_products", "fare_leg_rules", "fare_leg_join_rules",
    "fare_transfer_rules", "areas", "stop_areas", "networks", "route_networks", "shapes", "frequencies",
    "transfers", "pathways", "levels", "location_groups", "location_group_stops", "booking_rules",
    "translations", "feed_info", "attributions",
)
FARE_FILES = ("fare_attributes", "fare_rules", "fare_media", "fare_products", "fare_leg_rules",
              "fare_leg_join_rules", "fare_transfer_rules")
WEEKDAY_FIELDS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
WEEKDAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
EMPTY = "empty"
NOT_GIVEN = "not given (empty), not zero"

_TIME = re.compile(r"(\d{1,3}):([0-5]\d):([0-5]\d)")


@dataclass(frozen=True)
class ServiceDay:
    """The services of one date: by the calendar flags, added and removed by calendar_dates, and the result."""
    by_flags: frozenset[str]
    added: frozenset[str]
    removed: frozenset[str]
    active: frozenset[str]


# ---------------------------------------------------------------- small helpers

def _get(row: Row, name: str) -> str:
    return row.get(name, "").strip()


def _number(row: Row) -> int | None:
    try:
        return int(row[ROW_KEY])
    except (KeyError, ValueError):
        return None


def _ref(stem: str, row: Row | None = None, field: str = "") -> RowRef:
    return RowRef(stem, _number(row) if row is not None else None, field)


def _int(text: str) -> int | None:
    try:
        return int(text.strip())
    except ValueError:
        return None


def _parse_date(text: str) -> date | None:
    """A GTFS date YYYYMMDD; YYYY-MM-DD is tolerated. None when damaged."""
    text = text.strip()
    for pattern in ("%Y%m%d", "%Y-%m-%d"):
        if len(text) == len(date(2000, 1, 1).strftime(pattern)):
            try:
                return datetime.strptime(text, pattern).date()
            except ValueError:
                return None
    return None


def _parse_time(text: str) -> int | None:
    """Seconds of a GTFS time H:MM:SS / HH:MM:SS (hours may be 24 or more); None when empty or damaged."""
    match = _TIME.fullmatch(text.strip())
    if not match:
        return None
    hours, minutes, seconds = (int(part) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def _sort_key(key: str) -> tuple[int, int, str]:
    number = _int(key)
    return (0, number, "") if number is not None else (1, 0, key)


def _cut(items: Sequence[str], limit: int) -> str:
    limit = max(limit, 0)
    text = ", ".join(items[:limit])
    return f"{text} (+{len(items) - limit} more)" if len(items) > limit else text


def _zone(name: str) -> ZoneInfo | None:
    """The zone by its IANA name; None when it is damaged or the system has no time zone database for it."""
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError, TypeError):
        return None


def _first_by(rows: Iterable[Row], name: str) -> dict[str, Row]:
    """The first row for each non-empty value of `name`."""
    index: dict[str, Row] = {}
    for row in rows:
        key = _get(row, name)
        if key and key not in index:
            index[key] = row
    return index


def _has_column(rows: Sequence[Row], column: str) -> bool:
    return any(column in row for row in rows)


def _count_by(feed: Feed, stem: str, column: str, table: dict[int, str] | None, *, topic: str = "overview",
              empty_as: str | None = None, empty_note: str = "", subject: str = "",
              rows: Sequence[Row] | None = None) -> list[Fact]:
    """How many rows have each value of `column`: one count fact per value, sorted. An empty value is counted as
    `empty_as` (e.g. "0") or, when that is None, as its own value "empty"."""
    rows = feed.rows(stem) if rows is None else rows
    if not rows or not _has_column(rows, column):
        return []
    groups: dict[str, list[Row]] = {}
    for row in rows:
        key = _get(row, column)
        if not key:
            key = empty_as if empty_as is not None else ""
        groups.setdefault(key, []).append(row)
    facts = []
    for key in sorted(groups, key=_sort_key):
        shown = key or EMPTY
        if not key:
            note = empty_note or "empty"
        elif table is not None:
            note = meaning(table, key)
        else:
            note = ""
        facts.append(Fact(topic, f"{subject or stem} with {column} {shown}", len(groups[key]), "count",
                          (_ref(stem, None, column),), note))
    return facts


# ---------------------------------------------------------------- hierarchy of locations

def _children_map(feed: Feed) -> dict[str, list[str]]:
    children: dict[str, list[str]] = {}
    for row in feed.rows("stops"):
        stop_id, parent = _get(row, "stop_id"), _get(row, "parent_station")
        if stop_id and parent:
            children.setdefault(parent, []).append(stop_id)
    return children


def _descendants(children: dict[str, list[str]], stop_id: str) -> list[str]:
    """`stop_id` and everything below it, in breadth-first order, each once (a loop in the data cannot hang it)."""
    seen = [stop_id]
    for current in seen:
        for child in children.get(current, ()):
            if child not in seen:
                seen.append(child)
    return seen


def _ancestors(stops: dict[str, Row], stop_id: str) -> list[str]:
    chain: list[str] = []
    current = stop_id
    while current in stops and current not in chain:
        chain.append(current)
        current = _get(stops[current], "parent_station")
    return chain[1:]


def _related(feed: Feed, stop_id: str) -> list[str]:
    """The stop, everything below it and its parents."""
    stops = _first_by(feed.rows("stops"), "stop_id")
    found = _descendants(_children_map(feed), stop_id)
    return found + [a for a in _ancestors(stops, stop_id) if a not in found]


# ---------------------------------------------------------------- A. overview

def overview_facts(feed: Feed, limit: int) -> list[Fact]:
    """What the feed holds: files, agencies, calendar, routes, stops, shapes, trips, pathways and transfers."""
    facts: list[Fact] = []
    extra = sorted(stem for stem in feed.tables if stem not in STANDARD_FILES)
    for stem in [s for s in STANDARD_FILES if feed.has(s)] + extra:
        facts.append(Fact("overview", f"rows in {stem}", feed.count(stem), "count", (_ref(stem),)))
    missing = [stem for stem in STANDARD_FILES if not feed.has(stem)]
    if missing:
        facts.append(Fact("overview", "standard GTFS files missing from the feed", ", ".join(missing),
                          note=f"{len(missing)} files"))
    if not any(feed.has(stem) for stem in FARE_FILES):
        facts.append(Fact("overview", "the feed has fare tables", False,
                          note="none of the fare_* files is present: no fare data"))
    facts += _agency_facts(feed, limit)
    facts += _calendar_overview(feed, limit)
    facts += _route_overview(feed, limit)
    facts += _count_by(feed, "stops", "location_type", LOCATION_TYPE, empty_as="0",
                       empty_note="empty = 0", subject="stops")
    facts += _shape_overview(feed)
    facts += _trip_overview(feed)
    facts += _pathway_overview(feed)
    facts += _transfer_overview(feed)
    return facts


def _agency_facts(feed: Feed, limit: int) -> list[Fact]:
    facts = []
    for index, row in enumerate(feed.rows("agency")[:max(limit, 0)], start=1):
        who = _get(row, "agency_id") or f"#{index}"
        for column in sorted(row):
            if column == ROW_KEY or not (column in ("agency_name", "agency_timezone") or column.endswith("_url")):
                continue
            value = _get(row, column)
            if value:
                facts.append(Fact("overview", f"agency {who} {column}", value, refs=(_ref("agency", row, column),)))
    return facts


def _active_weekdays(row: Row) -> list[str]:
    return [WEEKDAY_NAMES[i] for i, name in enumerate(WEEKDAY_FIELDS) if _get(row, name) == "1"]


def _calendar_overview(feed: Feed, limit: int) -> list[Fact]:
    facts: list[Fact] = []
    rows = [(row, _parse_date(_get(row, "start_date")), _parse_date(_get(row, "end_date")))
            for row in feed.rows("calendar")]
    starts = [(s, row) for row, s, _ in rows if s]
    ends = [(e, row) for row, _, e in rows if e]
    if starts:
        first = min(starts, key=lambda pair: pair[0])
        facts.append(Fact("overview", "earliest calendar start_date", first[0].isoformat(), "date",
                          (_ref("calendar", first[1], "start_date"),)))
    if ends:
        last = max(ends, key=lambda pair: pair[0])
        facts.append(Fact("overview", "latest calendar end_date", last[0].isoformat(), "date",
                          (_ref("calendar", last[1], "end_date"),)))
    for row, start, end in rows[:max(limit, 0)]:
        service = _get(row, "service_id")
        if not service:
            continue
        days = _active_weekdays(row)
        facts.append(Fact("overview", f"service {service} runs on weekdays", ", ".join(days) or "none",
                          refs=(_ref("calendar", row),), note="by the calendar flags, before calendar_dates"))
        if start and end:
            facts.append(Fact("overview", f"service {service} date range",
                              f"{start.isoformat()} to {end.isoformat()}", "date", (_ref("calendar", row),)))
    return facts


def _route_overview(feed: Feed, limit: int) -> list[Fact]:
    rows = feed.rows("routes")
    facts = _count_by(feed, "routes", "route_type", ROUTE_TYPE, subject="routes")
    if rows and len(rows) <= max(limit, 0):
        for row in rows:
            route = _get(row, "route_id")
            if not route:
                continue
            kind = _get(row, "route_type")
            facts.append(Fact(
                "overview", f"route {route}",
                f"short={_get(row, 'route_short_name')}; long={_get(row, 'route_long_name')}; route_type={kind}",
                refs=(_ref("routes", row),), note=meaning(ROUTE_TYPE, kind)))
    return facts


def _shape_overview(feed: Feed) -> list[Fact]:
    rows = feed.rows("shapes")
    if not feed.has("shapes"):
        return []
    counted = feed.stats.get("shapes", {})
    facts = [Fact("overview", "points in shapes", counted.get("points", feed.count("shapes")), "count",
                  (_ref("shapes"),))]
    if "distinct_shape_id" in counted:
        facts.append(Fact("overview", "distinct shape_id in shapes", counted["distinct_shape_id"], "count",
                          (_ref("shapes", None, "shape_id"),)))
    elif _has_column(rows, "shape_id"):
        distinct = {_get(row, "shape_id") for row in rows} - {""}
        facts.append(Fact("overview", "distinct shape_id in shapes", len(distinct), "count",
                          (_ref("shapes", None, "shape_id"),)))
    return facts


def _trip_overview(feed: Feed) -> list[Fact]:
    rows = feed.rows("trips")
    if not rows:
        return []
    facts = []
    if _has_column(rows, "trip_id"):
        distinct = {_get(row, "trip_id") for row in rows} - {""}
        facts.append(Fact("overview", "distinct trip_id in trips", len(distinct), "count",
                          (_ref("trips", None, "trip_id"),)))
    empty = "empty = no information (0)"
    facts += _count_by(feed, "trips", "bikes_allowed", BIKES_ALLOWED, empty_note=empty, subject="trips")
    facts += _count_by(feed, "trips", "wheelchair_accessible", WHEELCHAIR_ACCESSIBLE, empty_note=empty,
                       subject="trips")
    return facts


def _pathway_overview(feed: Feed) -> list[Fact]:
    rows = feed.rows("pathways")
    if not rows:
        return []
    facts = _count_by(feed, "pathways", "pathway_mode", PATHWAY_MODE, subject="pathways")
    if _has_column(rows, "is_bidirectional"):
        both = sum(1 for row in rows if _get(row, "is_bidirectional") == "1")
        facts.append(Fact("overview", "pathways with is_bidirectional 1", both, "count",
                          (_ref("pathways", None, "is_bidirectional"),), "bidirectional"))
    if _has_column(rows, "traversal_time"):
        zero = sum(1 for row in rows if _int(_get(row, "traversal_time")) == 0 and _get(row, "traversal_time"))
        empty = sum(1 for row in rows if not _get(row, "traversal_time"))
        ref = (_ref("pathways", None, "traversal_time"),)
        facts.append(Fact("overview", "pathways with traversal_time 0", zero, "count", ref))
        facts.append(Fact("overview", "pathways with traversal_time empty", empty, "count", ref,
                          "not given, not zero"))
    return facts


def _transfer_overview(feed: Feed) -> list[Fact]:
    rows = feed.rows("transfers")
    if not rows:
        return []
    facts = _count_by(feed, "transfers", "transfer_type", TRANSFER_TYPE, empty_as="0",
                      empty_note="empty = 0", subject="transfers")
    if _has_column(rows, "min_transfer_time"):
        empty = sum(1 for row in rows if not _get(row, "min_transfer_time"))
        facts.append(Fact("overview", "transfers with min_transfer_time empty", empty, "count",
                          (_ref("transfers", None, "min_transfer_time"),), "not given, not zero"))
    return facts


# ---------------------------------------------------------------- B. dates

def _dates_of(row: Row, column: str) -> date | None:
    return _parse_date(_get(row, column))


def services_on(feed: Feed, day: date) -> ServiceDay:
    """The services running on `day`: by the calendar flags, then (flags + added) - removed by calendar_dates."""
    flag = WEEKDAY_FIELDS[day.weekday()]
    by_flags = set()
    for row in feed.rows("calendar"):
        service = _get(row, "service_id")
        start, end = _dates_of(row, "start_date"), _dates_of(row, "end_date")
        if service and start and end and start <= day <= end and _get(row, flag) == "1":
            by_flags.add(service)
    added, removed = set(), set()
    for row in feed.rows("calendar_dates"):
        service = _get(row, "service_id")
        if not service or _dates_of(row, "date") != day:
            continue
        kind = _get(row, "exception_type")
        if kind == "1":
            added.add(service)
        elif kind == "2":
            removed.add(service)
    return ServiceDay(frozenset(by_flags), frozenset(added), frozenset(removed),
                      frozenset((by_flags | added) - removed))


def exception_dates(feed: Feed) -> list[date]:
    """Every different date of calendar_dates, sorted."""
    found = {d for row in feed.rows("calendar_dates") if (d := _dates_of(row, "date"))}
    return sorted(found)


def _exception_refs(feed: Feed, day: date, kind: str, limit: int) -> tuple[RowRef, ...]:
    refs = [_ref("calendar_dates", row, "exception_type") for row in feed.rows("calendar_dates")
            if _dates_of(row, "date") == day and _get(row, "exception_type") == kind]
    return tuple(refs[:max(limit, 0)])


def _flag_refs(feed: Feed, services: frozenset[str], limit: int) -> tuple[RowRef, ...]:
    refs = [_ref("calendar", row) for row in feed.rows("calendar") if _get(row, "service_id") in services]
    return tuple(refs[:max(limit, 0)])


def date_facts(feed: Feed, day: date, limit: int, list_limit: int | None = None) -> list[Fact]:
    """What runs on `day`: its weekday, the services and trips by the calendar flags and after calendar_dates. The
    lists of service ids are cut at `list_limit` (`limit` when None): they are the facts that fill a sheet."""
    lists = limit if list_limit is None else list_limit
    iso = day.isoformat()
    served = services_on(feed, day)
    facts = [Fact("date", f"weekday of {iso}", WEEKDAY_NAMES[day.weekday()], "date")]
    if feed.has("calendar"):
        facts += _service_list(f"services active on {iso} by the calendar flags only", served.by_flags,
                               _flag_refs(feed, served.by_flags, lists), lists)
    if feed.has("calendar_dates"):
        facts += _service_list(f"services added on {iso} by calendar_dates (exception_type 1)", served.added,
                               _exception_refs(feed, day, "1", lists), lists, EXCEPTION_TYPE[1])
        facts += _service_list(f"services removed on {iso} by calendar_dates (exception_type 2)", served.removed,
                               _exception_refs(feed, day, "2", lists), lists, EXCEPTION_TYPE[2])
    if feed.has("calendar") or feed.has("calendar_dates"):
        facts += _service_list(f"services active on {iso} after calendar_dates", served.active, (), lists,
                               "(flags + added) - removed")
    trips = feed.rows("trips")
    if not trips or not _has_column(trips, "service_id"):
        return facts
    per_service = Counter(_get(row, "service_id") for row in trips)
    ref = (_ref("trips", None, "service_id"),)
    by_flags = sum(per_service[s] for s in served.by_flags)
    after = sum(per_service[s] for s in served.active)
    facts.append(Fact("date", f"trips active on {iso} by the calendar flags only", by_flags, "count", ref))
    facts.append(Fact("date", f"trips active on {iso} after calendar_dates", after, "count", ref))
    for service in sorted(served.active)[:max(lists, 0)]:
        facts.append(Fact("date", f"trips of service {service} active on {iso} after calendar_dates",
                          per_service[service], "count", ref))
    active_trips = [row for row in trips if _get(row, "service_id") in served.active]
    empty = "empty = no information (0)"
    facts += _count_by(feed, "trips", "bikes_allowed", BIKES_ALLOWED, topic="date", empty_note=empty,
                       subject=f"trips active on {iso} after calendar_dates", rows=active_trips)
    facts += _count_by(feed, "trips", "wheelchair_accessible", WHEELCHAIR_ACCESSIBLE, topic="date",
                       empty_note=empty, subject=f"trips active on {iso} after calendar_dates", rows=active_trips)
    return facts


def _service_list(name: str, services: frozenset[str], refs: tuple[RowRef, ...], limit: int,
                  note: str = "") -> list[Fact]:
    ordered = sorted(services)
    return [Fact("date", f"number of {name}", len(ordered), "count", refs, note),
            Fact("date", name, _cut(ordered, limit) or "none", refs=refs, note=note)]


# ---------------------------------------------------------------- B2. routes and stops on a date

def _direction_facts(label: str, iso: str, trips: Sequence[Row], ref: tuple[RowRef, ...]) -> list[Fact]:
    """The trips of a group active on a day: all, and by direction_id when the column is there."""
    facts = [Fact("date", f"trips of {label} active on {iso} after calendar_dates", len(trips), "count", ref,
                  "(flags + added) - removed")]
    if any("direction_id" in trip for trip in trips):
        for direction, number in sorted(Counter(_get(trip, "direction_id") for trip in trips).items()):
            facts.append(Fact("date", f"trips of {label} active on {iso} after calendar_dates, direction_id "
                              f"{direction or 'empty'}", number, "count", ref,
                              meaning(DIRECTION_ID, direction, empty="empty: not given")))
    return facts


def _is_named(name: str, text: str | None) -> bool:
    """Whether `name` is written whole in `text` (any case); always true when there is no text to check."""
    return text is None or re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", text.lower()) is not None


def route_date_facts(feed: Feed, route_id: str, day: date, text: str | None = None) -> list[Fact]:
    """The trips of a route active on a day after calendar_dates, all and by direction_id; and, when several route_id
    share its route_short_name (or its route_long_name) and the name is written in `text` (None: not checked), the
    same for them together, naming the route_id gathered. A group with the very trips of the route is not repeated."""
    route = _first_by(feed.rows("routes"), "route_id").get(route_id)
    if route is None or not feed.has("trips"):
        return []
    iso, active = day.isoformat(), services_on(feed, day).active
    ref = (_ref("trips", None, "route_id"),)
    trips = [t for t in feed.rows("trips") if _get(t, "service_id") in active]
    own = [t for t in trips if _get(t, "route_id") == route_id]
    facts = _direction_facts(f"route {route_id}", iso, own, ref)
    for column in ("route_short_name", "route_long_name"):
        name = _get(route, column)
        ids = sorted({_get(r, "route_id") for r in feed.rows("routes") if name and _get(r, column) == name} - {""})
        group = [t for t in trips if _get(t, "route_id") in ids]
        if len(ids) > 1 and _is_named(name, text) and len(group) != len(own):
            label = f"all routes with {column} {name} (route_id {', '.join(ids)})"
            facts += _direction_facts(label, iso, group, ref)
    return facts


def stop_date_facts(feed: Feed, stop_id: str, day: date, limit: int) -> list[Fact]:
    """The trips active on a day that stop at a location (or its children): their number, the first and last time
    there as in the feed (24:00 and later allowed), and the same by route_short_name, up to `limit` names. Nothing
    when the rows of stop_times of the stops were not all kept."""
    if not feed.has("stop_times") or not feed.has("trips") or \
            feed.stats.get("stop_times", {}).get("stop_rows_complete", 1) != 1:
        return []
    if stop_id not in _first_by(feed.rows("stops"), "stop_id"):
        return []
    ids = set(_descendants(_children_map(feed), stop_id))
    active = services_on(feed, day).active
    trips, routes = _first_by(feed.rows("trips"), "trip_id"), _first_by(feed.rows("routes"), "route_id")
    visits: list[tuple[str, str, int | None, Row, str]] = []
    for row in feed.rows("stop_times"):
        trip = trips.get(_get(row, "trip_id"))
        if _get(row, "stop_id") not in ids or trip is None or _get(trip, "service_id") not in active:
            continue
        column = "departure_time" if _get(row, "departure_time") else "arrival_time"
        route = routes.get(_get(trip, "route_id"))
        short = (_get(route, "route_short_name") if route is not None else "") or f"route_id {_get(trip, 'route_id')}"
        visits.append((_get(row, "trip_id"), short, _parse_time(_get(row, column)), row, column))
    where = f"stop {stop_id}" + (" or its children" if len(ids) > 1 else "")
    iso = day.isoformat()
    facts = _stop_group_facts(f"trips active on {iso} after calendar_dates that stop at {where}", visits)
    by_name: dict[str, list] = {}
    for visit in visits:
        by_name.setdefault(visit[1], []).append(visit)
    for name in sorted(by_name)[:max(limit, 0)]:
        if len({v[0] for v in by_name[name]}) == len({v[0] for v in visits}):
            continue  # the group is all the trips: its facts would repeat the first ones
        facts += _stop_group_facts(f"trips of route_short_name {name} active on {iso} after calendar_dates that stop "
                                   f"at {where}", by_name[name])
    return facts


def stop_end_facts(feed: Feed, stop_id: str, day: date, limit: int) -> list[Fact]:
    """The trips active on a day that END at a location (or its children), the last row of the trip by stop_sequence
    being there, and those that START there (the first row); each with its split by route_short_name, up to `limit`
    names. stop_date_facts counts the trips that merely stop. Nothing when the first and last stops were not all read
    (stats of stop_times: ends_complete)."""
    if not feed.has("trips") or feed.stats.get("stop_times", {}).get("ends_complete", 0) != 1:
        return []
    if stop_id not in _first_by(feed.rows("stops"), "stop_id"):
        return []
    ids = set(_descendants(_children_map(feed), stop_id))
    active = services_on(feed, day).active
    routes = _first_by(feed.rows("routes"), "route_id")
    where = f"stop {stop_id}" + (" or its children" if len(ids) > 1 else "")
    iso, refs, facts = day.isoformat(), (_ref("stop_times"),), []
    for word, place, meaning_ in (("end", 1, "the last row by stop_sequence"), ("start", 0, "the first row by stop_sequence")):
        names: Counter[str] = Counter()
        for trip in feed.rows("trips"):
            ends = feed.ends.get(_get(trip, "trip_id"))
            if ends is None or ends[place] not in ids or _get(trip, "service_id") not in active:
                continue
            route = routes.get(_get(trip, "route_id"))
            names[(_get(route, "route_short_name") if route is not None else "")
                  or f"route_id {_get(trip, 'route_id')}"] += 1
        label = f"trips active on {iso} after calendar_dates that {word} at {where}"
        facts.append(Fact("date", f"number of {label}", sum(names.values()), "count", refs, meaning_))
        for name in sorted(names, key=_sort_key)[:max(limit, 0)]:
            if names[name] != sum(names.values()):
                facts.append(Fact("date", f"number of trips of route_short_name {name} active on {iso} after "
                                  f"calendar_dates that {word} at {where}", names[name], "count", refs, meaning_))
    return facts


def route_rank_facts(feed: Feed, day: date, max_routes: int) -> list[Fact]:
    """The routes of a feed against each other on a day, for "which line runs the most / the fewest trips": the active
    trips after calendar_dates for each route_short_name (several route_id with one name count together), all of them
    in one fact, most first and with the same number in the order of the names; the name with the most and the
    name(s) with the fewest trips among those with at least one (all of a tie); the names with none, apart. Nothing
    when the feed has more than `max_routes` different names (the list would fill the sheet) or no trip runs."""
    if not feed.has("trips") or not feed.has("routes"):
        return []
    names = {_get(row, "route_id"): _get(row, "route_short_name") for row in feed.rows("routes")
             if _get(row, "route_id") and _get(row, "route_short_name")}
    every = set(names.values())
    if not every or len(every) > max(max_routes, 0):
        return []
    active = services_on(feed, day).active
    counts = Counter({name: 0 for name in every})
    for trip in feed.rows("trips"):
        name = names.get(_get(trip, "route_id"))
        if name is not None and _get(trip, "service_id") in active:
            counts[name] += 1
    running = sorted(((name, number) for name, number in counts.items() if number), key=lambda item: (-item[1],
                     _sort_key(item[0])))
    if not running:
        return []
    iso, ref = day.isoformat(), (_ref("trips", None, "route_id"),)
    lowest = min(number for _, number in running)
    highest = running[0][1]
    facts = [Fact("date", f"active trips per route_short_name on {iso} after calendar_dates, most first",
                  ", ".join(f"{name} {number}" for name, number in running), "", ref,
                  "routes with the same number are in the order of their names"),
             Fact("date", f"most trips on {iso} by route_short_name after calendar_dates",
                  ", ".join(f"{name} ({number})" for name, number in running if number == highest), "", ref),
             Fact("date", f"fewest trips on {iso} by route_short_name after calendar_dates (among routes with at least "
                  "one trip)", ", ".join(f"{name} ({number})" for name, number in running if number == lowest), "",
                  ref)]
    idle = sorted((name for name, number in counts.items() if not number), key=_sort_key)
    if idle:
        facts.append(Fact("date", f"route_short_name with no active trips on {iso} after calendar_dates",
                          ", ".join(idle), "", ref, "not counted as the fewest"))
    return facts


def _stop_group_facts(label: str, visits: list) -> list[Fact]:
    refs = (_ref("stop_times"),)
    facts = [Fact("date", f"number of {label}", len({visit[0] for visit in visits}), "count", refs)]
    timed = [visit for visit in visits if visit[2] is not None]
    for word, pick in (("first", min), ("last", max)):
        if not timed:
            break
        _, _, seconds, row, column = pick(timed, key=lambda visit: visit[2])
        over = (seconds or 0) // 86400
        facts.append(Fact("date", f"{word} time ({column}, as in the feed) of the {label}", _get(row, column), "time",
                          (_ref("stop_times", row, column),), f"{over} day(s) after the service day" if over else ""))
    return facts


# ---------------------------------------------------------------- C. one trip

def _trip_stop_times(feed: Feed, trip_id: str) -> list[tuple[int, Row]]:
    """The stop_times of a trip with a numeric stop_sequence, in numeric order (a damaged sequence is skipped)."""
    found = [(seq, row) for row in feed.rows("stop_times")
             if _get(row, "trip_id") == trip_id and (seq := _int(_get(row, "stop_sequence"))) is not None]
    return sorted(found, key=lambda pair: (pair[0], _number(pair[1]) or 0))


def _agency_zone_name(feed: Feed, route_id: str) -> str:
    agencies = feed.rows("agency")
    route = _first_by(feed.rows("routes"), "route_id").get(route_id)
    agency_id = _get(route, "agency_id") if route is not None else ""
    if agency_id:
        names = {_get(a, "agency_timezone") for a in agencies if _get(a, "agency_id") == agency_id}
    else:
        names = {_get(a, "agency_timezone") for a in agencies}
    names.discard("")
    return next(iter(names)) if len(names) == 1 else ""


def _local_and_utc(day: date, seconds: int, zone: ZoneInfo) -> tuple[str, str] | None:
    """Local datetime and UTC of `seconds` after the start of the service day `day`, by the reference: the start is
    noon of the day in the agency zone minus 12 hours (so a day of a clock change has 23 or 25 hours)."""
    try:
        noon = datetime(day.year, day.month, day.day, 12, tzinfo=zone)
        start = noon.astimezone(timezone.utc) - timedelta(hours=12)
        moment = start + timedelta(seconds=seconds)
        local = moment.astimezone(zone)
    except (OverflowError, ValueError):
        return None
    return local.strftime("%Y-%m-%d %H:%M:%S"), moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def trip_facts(feed: Feed, trip_id: str, days: Sequence[date], stops: Sequence[str], limit: int) -> list[Fact]:
    """One trip: its fields, whether it runs on the given dates, its first and last time (raw, local, UTC), its
    duration, and its visits at the given stops (or at their children)."""
    trip = _first_by(feed.rows("trips"), "trip_id").get(trip_id)
    if trip is None:
        return []
    facts: list[Fact] = []
    for column in ("route_id", "service_id", "trip_headsign", "shape_id", "block_id"):
        if _get(trip, column):
            facts.append(Fact("trip", f"trip {trip_id} {column}", _get(trip, column),
                              refs=(_ref("trips", trip, column),)))
    direction = _get(trip, "direction_id")
    if direction:
        facts.append(Fact("trip", f"trip {trip_id} direction_id", _int(direction) if _int(direction) is not None
                          else direction, refs=(_ref("trips", trip, "direction_id"),),
                          note=meaning(DIRECTION_ID, direction)))
    for column, table in (("bikes_allowed", BIKES_ALLOWED), ("wheelchair_accessible", WHEELCHAIR_ACCESSIBLE)):
        if column in trip:
            raw = _get(trip, column)
            facts.append(Fact("trip", f"trip {trip_id} {column}", raw or EMPTY,
                              refs=(_ref("trips", trip, column),),
                              note=meaning(table, raw, empty="empty = no information (0)")))
    service = _get(trip, "service_id")
    for day in list(days)[:max(limit, 0)]:
        served = services_on(feed, day)
        if not service or not (feed.has("calendar") or feed.has("calendar_dates")):
            continue
        reasons = ("by the calendar flags: " + ("yes" if service in served.by_flags else "no")
                   + "; added by calendar_dates: " + ("yes" if service in served.added else "no")
                   + "; removed by calendar_dates: " + ("yes" if service in served.removed else "no"))
        facts.append(Fact("trip", f"trip {trip_id} active on {day.isoformat()} after calendar_dates",
                          service in served.active, refs=(_ref("trips", trip, "service_id"),), note=reasons))
    times = _trip_stop_times(feed, trip_id)
    if times:
        facts += _time_facts(feed, trip, trip_id, times, days, limit)
        facts += _stop_visit_facts(feed, trip_id, times, stops, limit)
    return facts


def _time_facts(feed: Feed, trip: Row, trip_id: str, times: list[tuple[int, Row]], days: Sequence[date],
                limit: int) -> list[Fact]:
    first_row, last_row = times[0][1], times[-1][1]
    first_col = "departure_time" if _get(first_row, "departure_time") else "arrival_time"
    last_col = "arrival_time" if _get(last_row, "arrival_time") else "departure_time"
    points = []
    for label, row, column in (("first departure", first_row, first_col), ("last arrival", last_row, last_col)):
        raw = _get(row, column)
        seconds = _parse_time(raw)
        if seconds is not None:
            points.append((label, row, column, raw, seconds))
    facts = []
    for label, row, column, raw, seconds in points:
        over = seconds // 86400
        note = f"{over} day(s) after the service day" if over else ""
        facts.append(Fact("trip", f"trip {trip_id} {label} time ({column}, as in the feed)", raw, "time",
                          (_ref("stop_times", row, column),), note))
    if len(points) == 2:
        facts.append(Fact("trip", f"trip {trip_id} duration from first departure to last arrival",
                          points[1][4] - points[0][4], "s",
                          (_ref("stop_times", first_row, first_col), _ref("stop_times", last_row, last_col))))
    zone_name = _agency_zone_name(feed, _get(trip, "route_id"))
    zone = _zone(zone_name) if zone_name else None
    if zone is None:
        return facts
    for day in list(days)[:max(limit, 0)]:
        for label, row, column, raw, seconds in points:
            converted = _local_and_utc(day, seconds, zone)
            if converted is None:
                continue
            ref = (_ref("stop_times", row, column),)
            what = f"trip {trip_id} {label} for service day {day.isoformat()}"
            facts.append(Fact("trip", f"{what}, local time in {zone_name}", converted[0], "datetime", ref,
                              "from noon minus 12 hours of the service day, as the GTFS reference says"))
            facts.append(Fact("trip", f"{what}, UTC", converted[1], "datetime", ref))
    return facts


def _stop_visit_facts(feed: Feed, trip_id: str, times: list[tuple[int, Row]], stops: Sequence[str],
                      limit: int) -> list[Fact]:
    facts: list[Fact] = []
    children = _children_map(feed)
    for stop in stops:
        matched = set(_descendants(children, stop))
        visits = [(position, seq, row) for position, (seq, row) in enumerate(times, start=1)
                  if _get(row, "stop_id") in matched]
        for position, seq, row in visits[:max(limit, 0)]:
            actual = _get(row, "stop_id")
            where = f"trip {trip_id} at stop {stop}" + (f" (stop_times stop {actual})" if actual != stop else "")
            if len(visits) > 1:
                where += f", stop_sequence {seq}"
            facts.append(Fact("trip", f"{where}: stop_sequence", seq, refs=(_ref("stop_times", row, "stop_sequence"),)))
            facts.append(Fact("trip", f"{where}: position in the trip", position, refs=(_ref("stop_times", row),),
                              note="1 = first stop"))
            for column in ("arrival_time", "departure_time"):
                raw = _get(row, column)
                if raw:
                    over = (_parse_time(raw) or 0) // 86400
                    facts.append(Fact("trip", f"{where}: {column}", raw, "time", (_ref("stop_times", row, column),),
                                      f"{over} day(s) after the service day" if over else ""))
    return facts


# ---------------------------------------------------------------- D. transfers

def _gap_seconds(feed: Feed, from_trip: str, from_stop: str, to_trip: str, to_stop: str,
                 children: dict[str, list[str]]) -> tuple[int, RowRef, RowRef] | None:
    """Departure of to_trip at to_stop minus arrival of from_trip at from_stop. A stop that is a parent matches its
    children in stop_times; when a trip visits it more than once the first visit counts."""
    arrive_ids, depart_ids = set(_descendants(children, from_stop)), set(_descendants(children, to_stop))
    arrive = depart = None
    for _, row in _trip_stop_times(feed, from_trip):
        if _get(row, "stop_id") in arrive_ids:
            arrive = (row, "arrival_time" if _get(row, "arrival_time") else "departure_time")
            break
    for _, row in _trip_stop_times(feed, to_trip):
        if _get(row, "stop_id") in depart_ids:
            depart = (row, "departure_time" if _get(row, "departure_time") else "arrival_time")
            break
    if arrive is None or depart is None:
        return None
    a, d = _parse_time(_get(arrive[0], arrive[1])), _parse_time(_get(depart[0], depart[1]))
    if a is None or d is None:
        return None
    return d - a, _ref("stop_times", arrive[0], arrive[1]), _ref("stop_times", depart[0], depart[1])


def transfer_facts(feed: Feed, stops: Sequence[str], trips: Sequence[str], limit: int) -> list[Fact]:
    """The transfers that involve the given stops (or their children and parents) or trips, and the scheduled gaps."""
    wanted_stops = {related for stop in stops for related in _related(feed, stop)}
    wanted_trips = set(trips)
    children = _children_map(feed)
    facts: list[Fact] = []
    shown = 0
    for row in feed.rows("transfers"):
        involved = (any(_get(row, c) in wanted_stops for c in ("from_stop_id", "to_stop_id"))
                    or any(_get(row, c) in wanted_trips for c in ("from_trip_id", "to_trip_id")))
        if not involved:
            continue
        if shown >= max(limit, 0):
            break
        shown += 1
        facts += _transfer_row_facts(feed, row, children)
    facts += _pair_gap_facts(feed, list(trips), children, limit)
    return facts


def _transfer_row_facts(feed: Feed, row: Row, children: dict[str, list[str]]) -> list[Fact]:
    fields = "; ".join(f"{name}={row[name].strip()}" for name in
                       ("from_stop_id", "to_stop_id", "from_route_id", "to_route_id", "from_trip_id", "to_trip_id")
                       if _get(row, name))
    who = f"transfer (row {_number(row)}: {fields})"
    facts = [Fact("transfer", f"{who} fields", fields or "none", refs=(_ref("transfers", row),))]
    raw_type = _get(row, "transfer_type")
    facts.append(Fact("transfer", f"{who} transfer_type", _int(raw_type) if _int(raw_type) is not None else
                      (raw_type or None), refs=(_ref("transfers", row, "transfer_type"),),
                      note=meaning(TRANSFER_TYPE, raw_type or "0") + (" (empty = 0)" if not raw_type else "")))
    if "min_transfer_time" in row:
        raw = _get(row, "min_transfer_time")
        number = _int(raw)
        facts.append(Fact("transfer", f"{who} min_transfer_time", number if number is not None else (raw or None),
                          "s" if number is not None else "", (_ref("transfers", row, "min_transfer_time"),),
                          "" if raw else NOT_GIVEN))
    from_trip, to_trip = _get(row, "from_trip_id"), _get(row, "to_trip_id")
    from_stop, to_stop = _get(row, "from_stop_id"), _get(row, "to_stop_id")
    if from_trip and to_trip and from_stop and to_stop:
        gap = _gap_seconds(feed, from_trip, from_stop, to_trip, to_stop, children)
        if gap is not None:
            facts.append(Fact("transfer", f"{who} scheduled gap (departure of {to_trip} at {to_stop} minus "
                              f"arrival of {from_trip} at {from_stop})", gap[0], "s", (gap[1], gap[2]),
                              "negative: the second trip leaves before the first arrives" if gap[0] < 0 else ""))
    return facts


def _pair_gap_facts(feed: Feed, trips: list[str], children: dict[str, list[str]], limit: int) -> list[Fact]:
    facts: list[Fact] = []
    unique = list(dict.fromkeys(trips))
    count = 0
    for first in unique:
        first_stops = {_get(row, "stop_id") for _, row in _trip_stop_times(feed, first)}
        for second in unique:
            if first == second:
                continue
            second_visits = _trip_stop_times(feed, second)
            common = sorted(first_stops & {_get(row, "stop_id") for _, row in second_visits} - {""})
            for stop in common:
                if count >= max(limit, 0):
                    return facts
                gap = _gap_seconds(feed, first, stop, second, stop, children)
                if gap is None:
                    continue
                count += 1
                facts.append(Fact("transfer", f"scheduled gap at stop {stop} (departure of {second} minus arrival "
                                  f"of {first})", gap[0], "s", (gap[1], gap[2]),
                                  "negative: the second trip leaves before the first arrives" if gap[0] < 0 else ""))
    return facts


# ---------------------------------------------------------------- E. locations

def effective_wheelchair(row: Row, parent: Row | None) -> tuple[int, str] | None:
    """The wheelchair_boarding that holds for a location by the reference, and where it came from ("own" or
    "parent"): a child with an empty or 0 value takes its parent's 1 or 2; otherwise empty or 0 is no information.
    None when the own value is damaged."""
    raw = _get(row, "wheelchair_boarding")
    own = 0 if not raw else _int(raw)
    if own is None:
        return None
    if own == 0 and parent is not None:
        inherited = _int(_get(parent, "wheelchair_boarding") or "0")
        if inherited in (1, 2):
            return inherited, "parent"
    return own, "own"


def _level_text(levels: dict[str, Row], level_id: str) -> str:
    level = levels.get(level_id)
    if level is None:
        return level_id
    parts = [f"level_id {level_id}"]
    for column in ("level_index", "level_name"):
        if _get(level, column):
            parts.append(f"{column} {_get(level, column)}")
    return ", ".join(parts)


def location_facts(feed: Feed, stop_id: str, child_limit: int) -> list[Fact]:
    """One stop, station, entrance, node or boarding area: its type, parent, level, wheelchair boarding as given and
    as it holds by inheritance, and the children of its station."""
    stops = _first_by(feed.rows("stops"), "stop_id")
    row = stops.get(stop_id)
    if row is None:
        return []
    levels = _first_by(feed.rows("levels"), "level_id")
    parent_id = _get(row, "parent_station")
    parent = stops.get(parent_id) if parent_id else None
    facts: list[Fact] = []
    for column in ("stop_name", "parent_station", "platform_code"):
        if _get(row, column):
            facts.append(Fact("location", f"stop {stop_id} {column}", _get(row, column),
                              refs=(_ref("stops", row, column),)))
    if "location_type" in row:
        raw = _get(row, "location_type")
        facts.append(Fact("location", f"stop {stop_id} location_type", _int(raw) if _int(raw) is not None else
                          (raw or None), refs=(_ref("stops", row, "location_type"),),
                          note=meaning(LOCATION_TYPE, raw or "0") + (" (empty = 0)" if not raw else "")))
    level_id = _get(row, "level_id")
    if level_id:
        facts.append(Fact("location", f"stop {stop_id} level", _level_text(levels, level_id),
                          refs=(_ref("stops", row, "level_id"),) +
                          ((_ref("levels", levels[level_id]),) if level_id in levels else ())))
    if "wheelchair_boarding" in row:
        raw = _get(row, "wheelchair_boarding")
        ref = (_ref("stops", row, "wheelchair_boarding"),)
        facts.append(Fact("location", f"stop {stop_id} wheelchair_boarding as given", raw or None, refs=ref,
                          note=meaning(WHEELCHAIR_BOARDING, raw, empty="empty = no information (0)")))
        effective = effective_wheelchair(row, parent)
        if effective is not None:
            parent_ref = (_ref("stops", parent, "wheelchair_boarding"),) if effective[1] == "parent" and parent else ()
            facts.append(Fact("location", f"stop {stop_id} wheelchair_boarding effective", effective[0],
                              refs=ref + parent_ref,
                              note=f"{meaning(WHEELCHAIR_BOARDING, str(effective[0]))}; from {effective[1]}"))
    facts += _child_facts(feed, stops, levels, parent_id if parent is not None else stop_id, child_limit)
    return facts


def _child_facts(feed: Feed, stops: dict[str, Row], levels: dict[str, Row], root: str,
                 child_limit: int) -> list[Fact]:
    children = [stops[c] for c in _children_map(feed).get(root, ()) if c in stops]
    if not children:
        return []
    root_row = stops[root]
    facts = []
    by_type = Counter(_get(c, "location_type") or "0" for c in children)
    for key in sorted(by_type, key=_sort_key):
        facts.append(Fact("location", f"children of {root} with location_type {key}", by_type[key], "count",
                          (_ref("stops", None, "parent_station"),), meaning(LOCATION_TYPE, key)))
    for child in children[:max(child_limit, 0)]:
        child_id = _get(child, "stop_id")
        effective = effective_wheelchair(child, root_row)
        raw = _get(child, "wheelchair_boarding")
        parts = [f"stop_name={_get(child, 'stop_name')}",
                 f"location_type={_get(child, 'location_type') or '0'}",
                 f"wheelchair_boarding raw={raw or EMPTY}"]
        if effective is not None:
            parts.append(f"effective={effective[0]} from {effective[1]}")
        if _get(child, "level_id"):
            parts.append(_level_text(levels, _get(child, "level_id")))
        facts.append(Fact("location", f"child {child_id} of {root}", "; ".join(parts),
                          refs=(_ref("stops", child),)))
    return facts
