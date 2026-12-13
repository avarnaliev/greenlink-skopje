"""The facts of a GTFS question (30.11.2026, experiment): the facts of the fact functions about what the question
mentions, each part only when the question asks for it. The order: the facts that cross a route or a stop with a date, dates, trips, routes, services, pathways and levels,
transfers, distances, walking routes, departure, then the locations and a short overview of the feed. The generic sheet of the
families labels them and cuts them to its size limit. Nothing here knows an id, name or date of a particular feed.
"""

from collections.abc import Callable, Sequence
from datetime import date

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.gtfs.core import (date_facts, exception_dates, location_facts, overview_facts, route_date_facts,
                                    route_rank_facts, stop_date_facts, stop_end_facts,
                                    transfer_facts, trip_facts)
from genai_skopje.gtfs.entities import has_entities
from genai_skopje.gtfs.facts import (PATHWAY_MODE, ROUTE_TYPE, ROW_KEY, Fact, Feed, Mentions, ModeSet, RowRef,
                                     meaning)
from genai_skopje.gtfs.wholefeed import whole_feed_facts
from genai_skopje.gtfs.pathways import _root, departure_facts, route_facts
from genai_skopje.gtfs.space import distance_facts, nearest_facts, radius_facts, stops_by_id

_TOP_LIMIT = 3


def _row_number(row) -> int | None:
    try:
        return int(row.get(ROW_KEY, ""))
    except ValueError:
        return None


def _ref(stem: str, row) -> RowRef:
    return RowRef(stem, _row_number(row))


def _by(feed: Feed, stem: str, column: str, value: str) -> list:
    return [row for row in feed.rows(stem) if row.get(column, "") == value]


def route_entity_facts(feed: Feed, route_id: str) -> list[Fact]:
    """One route: its names, type and trips, from routes.txt and trips.txt."""
    found = _by(feed, "routes", "route_id", route_id)
    if not found:
        return []
    row, ref = found[0], (_ref("routes", found[0]),)
    facts = []
    for column in ("route_short_name", "route_long_name"):
        facts.append(Fact("route", f"{column} of route {route_id}", row.get(column, "") or None, "", ref,
                          "" if row.get(column, "") else "empty"))
    facts.append(Fact("route", f"route_type of route {route_id}", row.get("route_type", "") or None, "", ref,
                      meaning(ROUTE_TYPE, row.get("route_type", ""))))
    trips = _by(feed, "trips", "route_id", route_id)
    if feed.has("trips"):
        facts.append(Fact("route", f"trips of route {route_id}", len(trips), "count", (RowRef("trips"),)))
        services = sorted({trip.get("service_id", "") for trip in trips if trip.get("service_id", "")})
        facts.append(Fact("route", f"distinct service_id values of the trips of route {route_id}", len(services),
                          "count", (RowRef("trips"),), ", ".join(services[:10])))
    return facts


def service_entity_facts(feed: Feed, service_id: str) -> list[Fact]:
    """One service: its calendar row, its calendar_dates rows and its trips."""
    facts = []
    for row in _by(feed, "calendar", "service_id", service_id)[:1]:
        days = [name for name in ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
                if row.get(name) == "1"]
        facts.append(Fact("date", f"weekdays of service {service_id} in calendar.txt", ", ".join(days) or "none", "",
                          (_ref("calendar", row),)))
        facts.append(Fact("date", f"calendar range of service {service_id}",
                          f"{row.get('start_date', '')} to {row.get('end_date', '')}", "", (_ref("calendar", row),)))
    added = [r for r in _by(feed, "calendar_dates", "service_id", service_id) if r.get("exception_type") == "1"]
    removed = [r for r in _by(feed, "calendar_dates", "service_id", service_id) if r.get("exception_type") == "2"]
    if feed.has("calendar_dates"):
        facts.append(Fact("date", f"dates added for service {service_id} by calendar_dates",
                          ", ".join(r.get("date", "") for r in added[:10]) or "none", "",
                          tuple(_ref("calendar_dates", r) for r in added[:3])))
        facts.append(Fact("date", f"dates removed for service {service_id} by calendar_dates",
                          ", ".join(r.get("date", "") for r in removed[:10]) or "none", "",
                          tuple(_ref("calendar_dates", r) for r in removed[:3])))
    if feed.has("trips"):
        facts.append(Fact("date", f"trips of service {service_id}", len(_by(feed, "trips", "service_id", service_id)),
                          "count", (RowRef("trips"),)))
    return facts


def pathway_entity_facts(feed: Feed, pathway_id: str) -> list[Fact]:
    """One pathway: its ends, mode, direction and time as given."""
    found = _by(feed, "pathways", "pathway_id", pathway_id)
    if not found:
        return []
    row, ref = found[0], (_ref("pathways", found[0]),)
    facts = [Fact("route", f"ends of pathway {pathway_id}", f"{row.get('from_stop_id', '')} to {row.get('to_stop_id', '')}",
                  "", ref),
             Fact("route", f"pathway_mode of pathway {pathway_id}", row.get("pathway_mode", "") or None, "", ref,
                  meaning(PATHWAY_MODE, row.get("pathway_mode", ""))),
             Fact("route", f"is_bidirectional of pathway {pathway_id}", row.get("is_bidirectional", "") or None, "",
                  ref, {"1": "usable both ways", "0": "one way, from_stop_id to to_stop_id"}.get(
                      row.get("is_bidirectional", ""), "not in the GTFS reference")),
             Fact("route", f"traversal_time of pathway {pathway_id}", row.get("traversal_time", "") or None,
                  "s" if row.get("traversal_time", "") else "", ref,
                  "" if row.get("traversal_time", "") else "empty: not given, not zero")]
    return facts


def level_entity_facts(feed: Feed, level_id: str) -> list[Fact]:
    """One level: its index and name, and the locations on it."""
    found = _by(feed, "levels", "level_id", level_id)
    if not found:
        return []
    row, ref = found[0], (_ref("levels", found[0]),)
    on_level = _by(feed, "stops", "level_id", level_id)
    return [Fact("location", f"level_index of level {level_id}", row.get("level_index", "") or None, "", ref),
            Fact("location", f"level_name of level {level_id}", row.get("level_name", "") or None, "", ref),
            Fact("location", f"locations of stops.txt on level {level_id}", len(on_level), "count",
                 (RowRef("stops"),))]


def _has_pathways(feed: Feed, stops: Sequence[str]) -> bool:
    """Whether a mentioned location belongs to a station that has pathways."""
    index = stops_by_id(feed)
    ends = {row.get(column, "") for row in feed.rows("pathways") for column in ("from_stop_id", "to_stop_id")}
    roots = {_root(index, end) for end in ends if end in index}
    return any(_root(index, stop) in roots for stop in stops if stop in index)


def _rank(found: Mentions, entity: str, day: date) -> int:
    """0 when the Question names both the entity and the date, 1 when it names one of them, 2 when only the Context
    does. Without anything from the Question every rank is 0, so the order stays."""
    if not found.from_question and not found.question_dates:
        return 0
    return (entity not in found.from_question) + (day not in found.question_dates)


def _sections(feed: Feed, found: Mentions, cfg: AnsweringSettings,
              text: str | None = None) -> list[Callable[[], list[Fact]]]:
    limit, children = cfg.gtfs_fact_limit, cfg.gtfs_child_limit
    # The dates of the Question first (a stable sort keeps the order inside each part).
    days = sorted(found.dates, key=lambda day: day not in found.question_dates)
    exceptions = exception_dates(feed)
    # With few dates in calendar_dates, they are part of what a question about the calendar may ask.
    extra_days = [d for d in exceptions if d not in days] if 0 < len(exceptions) <= cfg.gtfs_exception_dates_max else []
    sections: list[Callable[[], list[Fact]]] = []
    # The routes ranked against each other on a date answer "which line runs the most trips": for the dates of the
    # Question they come first, for those of the Context alone after the crossed facts.
    ranks = [(d in found.question_dates or not found.question_dates,
              lambda d=d: route_rank_facts(feed, d, cfg.gtfs_rank_max_routes)) for d in days]
    sections += [make for first, make in ranks if first]
    # The crossed facts answer a question about a line or a stop on a day most directly and the sheet is cut at its
    # end: they come first, and the general lists of services of a date are shorter.
    # Those of the Context alone (rank 2) go to the end of the sections, where the cut of the sheet takes them first.
    crossed = sorted([(_rank(found, r, d), 0, lambda r=r, d=d: route_date_facts(feed, r, d, text))
                      for d in days for r in found.routes]
                     + [(_rank(found, s, d), 1, lambda s=s, d=d: stop_date_facts(feed, s, d, cfg.gtfs_max_entities)
                                                      + stop_end_facts(feed, s, d, cfg.gtfs_max_entities))
                        for d in days for s in found.stops], key=lambda item: item[0])
    sections += [make for rank, _, make in crossed if rank < 2 or not found.question_dates]
    sections += [make for first, make in ranks if not first]
    late = [make for rank, _, make in crossed if rank >= 2 and found.question_dates]
    sections += [lambda d=d: date_facts(feed, d, limit, cfg.gtfs_date_list_limit) for d in (*days, *extra_days)]
    sections += [lambda t=t: trip_facts(feed, t, days, list(found.stops), limit) for t in found.trips]
    sections += [lambda r=r: route_entity_facts(feed, r) for r in found.routes]
    sections += [lambda s=s: service_entity_facts(feed, s) for s in found.services]
    sections += [lambda p=p: pathway_entity_facts(feed, p) for p in found.pathways]
    sections += [lambda v=v: level_entity_facts(feed, v) for v in found.levels]
    if found.stops or found.trips:
        sections.append(lambda: transfer_facts(feed, list(found.stops), list(found.trips), limit))
    if len(found.stops) >= 2:
        sections.append(lambda: distance_facts(feed, list(found.stops), found.decimals, limit))
    sections += [lambda s=s, k=k: nearest_facts(feed, s, k, limit) for s in found.stops for k in found.wanted_types]
    sections += [lambda s=s, r=r: radius_facts(feed, s, r, limit) for s in found.stops for r in found.radii_m]
    if found.stops and feed.has("pathways") and _has_pathways(feed, found.stops):
        sections.append(lambda: route_facts(feed, list(found.stops), list(found.mode_sets), limit))
        sections += _departures(feed, found)
    # The locations come last of the entities: their lists of children are long and the sheet is cut at its end.
    sections += [lambda s=s: location_facts(feed, s, children) for s in found.stops]
    return sections + late


def _departures(feed: Feed, found: Mentions) -> list[Callable[[], list[Fact]]]:
    """The departure facts: only with a time and a buffer, from the first mentioned location to the second (or from
    the best entrance to the only one), for each mode set (all modes when none)."""
    if found.depart_at is None or found.buffer_s is None or not found.stops:
        return []
    origin, target = (found.stops[0], found.stops[1]) if len(found.stops) > 1 else (None, found.stops[0])
    sets: Sequence[ModeSet | None] = list(found.mode_sets[:_TOP_LIMIT]) or [None]
    return [lambda m=m: departure_facts(feed, origin, target, m, found.depart_at or "", found.buffer_s or 0)
            for m in sets]


def gather_facts(feed: Feed, found: Mentions, cfg: AnsweringSettings, text: str | None = None) -> list[Fact]:
    """The facts about what `found` mentions, in the order of the sheet, then a short overview of the feed; no fact at
    all (not even the overview) when nothing mentioned has a fact: the overview alone answers no question."""
    facts: list[Fact] = []
    for make in _sections(feed, found, cfg, text):
        facts += make()
    # With nothing mentioned (or nothing mentioned that has a fact), the question is about the feed as a whole.
    if not facts or not has_entities(found):
        facts += whole_feed_facts(feed, text or "", cfg)
    # A fact the sections give twice (the children of a station named by two of its locations) stays once.
    return list(dict.fromkeys(facts + overview_facts(feed, cfg.gtfs_overview_limit)))
