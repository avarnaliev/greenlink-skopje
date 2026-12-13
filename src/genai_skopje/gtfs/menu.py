"""The menu of the GTFS family (30.11.2026, skeleton v2): the kinds of facts the model may choose for a part of the
question, and the facts of each kind about the entities of that part, each as one sentence in the shape of an answer.

A kind gives at most `limit` facts about the entities of the part, the most important first: what the part names comes
before what only the rest of the question names, and the dates of the part before the other dates. Every fact has a
`sentence` that says the meaning of a coded value and writes the unit in words (seconds, metres), and a time past 24:00
with the calendar date it falls on; `name`, `value`, `unit` and `refs` stay for the evidence. The calculations are those
of core, space and pathways; this module only chooses, orders and words them, and does the arithmetic of the kinds
`departure` and `level` (sums and differences). Locations are paired only when the part names them together (or the
whole question names exactly two); there is never a matrix. Nothing here knows an id, name or date of a particular feed.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from itertools import combinations, zip_longest

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.answering.question_values import question_dates
from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.core import (WEEKDAY_NAMES, _int, _sort_key, _parse_date, _agency_zone_name, _children_map, _descendants, _first_by, _get,
                                    _local_and_utc, _ref, _trip_stop_times, _zone, date_facts, effective_wheelchair,
                                    overview_facts, route_date_facts, route_rank_facts, services_on, stop_date_facts,
                                    stop_end_facts, transfer_facts)
from genai_skopje.gtfs.entities import (_DATE_FORMS, Picked, anchored_station, has_entities, has_words, normalize,
                                        part_mentions)
from genai_skopje.gtfs.holidays import holiday_dates
from genai_skopje.gtfs.tripcontext import select_pairs, select_trips
from genai_skopje.gtfs.facts import (BIKES_ALLOWED, DEFAULT_DISTANCE_DECIMALS, LOCATION_TYPE, WHEELCHAIR_ACCESSIBLE, PATHWAY_MODE, WHEELCHAIR_BOARDING, Fact,
                                     TRANSFER_TYPE, Feed, Mentions, ModeSet, PairBinding, Row, RowRef, meaning)
from genai_skopje.gtfs.modes import ALL_MODES, Models, default_set, part_sets
from genai_skopje.gtfs.pathways import (_ALL_MODES, Graph, Path, _best_entrance, _entrances, _label, _root, build_graph,
                                        departure_facts, format_time, parse_time, shortest)
from genai_skopje.gtfs.space import circle_facts, distance_facts, nearest_facts, stops_by_id
from genai_skopje.gtfs.wholefeed import _absence_facts, _row_facts, whole_feed_facts

KINDS = (
    Kind("path_time", "How long it takes to walk through the pathways between two places, for a set of allowed ways of "
                      "walking, with the legs of the walk, and which entrance is best, and the time needed and the "
                      "latest start for a departure."),
    Kind("straight_distance", "The distance in a straight line between two places, the nearest place of a given kind, "
                              "or how many places lie within a given distance."),
    Kind("trip_times", "The times of one trip at its stops, as written in the feed and as the calendar date and the "
                       "local and universal time they fall on, with the first, the last and the duration."),
    Kind("date_service", "Which services and how many trips run on a date, with the added and removed days, and the "
                         "ranking of the lines by number of trips, for a line how many trips it runs in each "
                         "direction, for a place how many trips stop there, the first and the last time."),
    Kind("flags", "The flags of a trip or a place: bicycles, wheelchairs (with what a place takes from its parent), "
                  "kind of place, parent and level."),
    Kind("transfer", "The record of a transfer between trips or places, the meaning of its type, its minimum "
                     "transfer time, and the scheduled gap."),
    Kind("level", "The level of a place, its index, and the difference between the levels of two places."),
    Kind("file_counts", "How many rows or different values a file has, how its rows divide by a coded field, how many "
                        "are zero or empty, and how many rows have a field equal to a value."),
    Kind("feed_info", "Who publishes the data, the time zone, the dates the calendar covers, and what the feed does "
                      "not have (files, fares, live data)."),
)

_DESCRIPTIONS = {kind.id: kind.description for kind in KINDS}
# Kinds that may use the optional call (a named day, a set of modes, a buffer, a time to be there by).
USES_PICK = frozenset({"path_time", "trip_times", "date_service"})
# Ids of kinds that were merged into another: not in the menu, but still understood.
_ALIASES = {"departure": "path_time", "route_on_date": "date_service", "stop_on_date": "date_service"}
_PAIR_LIMIT = 3
_UNIT_WORDS = {"s": "seconds", "m": "metres"}
_BIKES = {0: "no information", 1: "allowed (at least one bicycle)", 2: "not allowed"}
_WHEELCHAIR_TRIP = {0: "no information", 1: "possible (at least one wheelchair)", 2: "not possible"}
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Scope:
    """The entities a part works with: the ones the part names first, then the rest of the question's."""
    stops: tuple[str, ...]
    part_stops: tuple[str, ...]
    trips: tuple[str, ...]
    routes: tuple[str, ...]
    levels: tuple[str, ...]
    dates: tuple[date, ...]
    times: tuple[str, ...]
    radii_m: tuple[float, ...]
    wanted_types: tuple[int, ...]
    mode_sets: tuple[ModeSet, ...]
    buffer_s: int | None
    depart_at: str | None
    decimals: int | None
    part_times: tuple[str, ...]
    part_routes: tuple[str, ...] = ()
    part_dates: tuple[date, ...] = ()  # the dates of the part, in the order of its text
    compare: bool = False  # the text says "X compared to Y": X minus Y
    places: tuple[str, ...] = ()  # the places of the question and its Context that are no station
    default_set: str = ""  # the name of the set of modes the Context says to use unless stated otherwise
    picked_sets: bool = False  # the sets of modes are those the optional call gave for the part
    centre: str = ""  # the centre of a circle that the Context gives
    reverse: bool = False  # the part asks for the walk back (the pair taken the other way)
    part_places: tuple[str, ...] = ()  # the places (no station) the part names, in the order of its text
    part_types: tuple[int, ...] = ()  # the kinds of location the part itself looks for
    which: bool = False  # the part asks which one
    bound: tuple[str, ...] = ()  # the places of the Context, in its order
    via: tuple[str, ...] = ()  # the places the part names as points of the walk (via, through), in its order
    part_local: tuple[str, ...] = ()  # the places the part names by a role and a number inside an anchored station
    trip_days: tuple[tuple[str, date], ...] = ()  # the service day the Context gives a trip
    trip_pairs: tuple[PairBinding, ...] = ()  # the pairs of trips of the Context the part is about
    trips_chosen: bool = False  # the part names its trips, or its words are those of a label of the Context
    anchor: str = ""  # the one station the part is anchored to by a word of its name, an id or its name

    def trip_day(self, trip_id: str) -> date | None:
        return dict(self.trip_days).get(trip_id)

    def pairs(self) -> list[tuple[str, str]]:
        """The pairs of locations to compare: those the part names together (at most three, in the order of the text),
        else the two of the whole question when it names exactly two, else the first two places of the Context; never
        a matrix over the rest. Stations the part names never make a pair with a place it names."""
        if len(self.part_places) >= 2:
            return list(combinations(self.part_places, 2))[:_PAIR_LIMIT]
        if len(self.part_stops) >= 2:
            return list(combinations(self.part_stops, 2))[:_PAIR_LIMIT]
        if len(self.stops) == 2:
            return [(self.stops[0], self.stops[1])]
        if len(self.places) >= 2:
            return [(self.places[0], self.places[1])]
        return []


def _merge(*groups: Sequence) -> tuple:
    return tuple(dict.fromkeys(item for group in groups for item in group))


def _places(feed: Feed, own: Sequence[str], whole: Sequence[str]) -> tuple[str, ...]:
    """The places of the question and its Context that are no station, when the part itself names no place but only
    stations (or nothing): the pair is then made of those the text gives, never of the other places of a station."""
    index = stops_by_id(feed)
    is_place = lambda stop: _get(index.get(stop, {}), "location_type") != "1"  # noqa: E731
    return () if any(is_place(stop) for stop in own) else tuple(stop for stop in _merge(own, whole) if is_place(stop))


def _years(feed: Feed, found: Mentions) -> tuple[int, ...]:
    """The one year a holiday of a part is in: the year the Context gives, else that of the dates of the question and its
    Context when they share one, else the one year the calendar covers; none when it is not clear."""
    given = found.extra.get("context_year", "")
    if given.isdigit():
        return (int(given),)
    asked = {day.year for day in found.dates}
    if asked:
        return tuple(asked) if len(asked) == 1 else ()
    covered: set[int] = set()
    for row in feed.rows("calendar"):
        start, end = _parse_date(_get(row, "start_date")), _parse_date(_get(row, "end_date"))
        if start and end:
            covered.update(range(start.year, end.year + 1))
    return tuple(covered) if len(covered) == 1 else ()


def part_holidays(feed: Feed, found: Mentions, part: str, cfg: AnsweringSettings) -> tuple[date, ...]:
    """The dates of the holidays of the lexicon the part names, in the year of the Context or of the calendar."""
    return holiday_dates(part, _years(feed, found), cfg.gtfs_holidays)


def _anchor(feed: Feed, found: Mentions, cfg: AnsweringSettings, text: str) -> str:
    """The one station `text` is anchored to (alone, else with the stations of the whole question), or ""."""
    return (anchored_station(feed, part_mentions(feed, text, cfg))
            or anchored_station(feed, part_mentions(feed, text, cfg, found.anchors, found.aliases)) or "")


def _names_something(feed: Feed, found: Mentions, cfg: AnsweringSettings, text: str) -> bool:
    """Whether `text` names an entity of the feed itself: an id, a name, a date, or the label of a trip of the Context."""
    return (has_entities(part_mentions(feed, text, cfg, found.anchors, found.aliases))
            or bool(select_trips(found.trip_bindings, text, cfg)))


def entity_text(feed: Feed, found: Mentions, cfg: AnsweringSettings, part: str, earlier: Sequence[str]) -> str:
    """The text the entities of a part are read from: the part itself, or, when it names nothing of its own and has a
    pronoun ("its", "it", "this"), the part before it (and the one before that while each of them names nothing and has
    a pronoun too). `earlier` holds the parts before `part`, the nearest first."""
    text, current = part, part
    for before in earlier:
        if _names_something(feed, found, cfg, current) or not has_words(current, cfg.gtfs_pronoun_words):
            break
        text, current = f"{before} {text}", before
    return text


def _text_order(feed: Feed, part: str, stops: Sequence[str], aliases: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """`stops` in the order their id, a phrase bound to them or their name first stands in `part` (the order the
    mentions come in puts the ids before the names)."""
    index, lowered = stops_by_id(feed), normalize(part).lower()

    def place(stop: str) -> int:
        phrases = [stop.lower(), normalize(_get(index.get(stop, {}), "stop_name")).lower(),
                   *(phrase for phrase, bound in aliases if bound == stop)]
        spots = [match.start() for phrase in phrases if phrase
                 if (match := re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lowered))]
        return min(spots, default=len(lowered))

    return tuple(sorted(stops, key=place))


def _via_stops(feed: Feed, part: str, cfg: AnsweringSettings, found: Mentions) -> tuple[str, ...]:
    """The places a part names after a word for a point of the walk (via, through): points on the way, not the ends of
    the pair. They run to the end of the clause or to a word of `gtfs_via_end_words` or of the return."""
    lowered = part.lower()
    starts = [match.end() for word in cfg.gtfs_via_words
              if (match := re.search(rf"(?<!\w){re.escape(word)}(?!\w)", lowered))]
    if not starts:
        return ()
    tail = part[min(starts):]
    stop = "|".join(re.escape(word) for word in (*cfg.gtfs_via_end_words, *cfg.gtfs_return_words))
    cut = re.search(rf"[.;?!,]|(?<!\w)(?:{stop})(?!\w)", tail.lower())
    return part_mentions(feed, tail[:cut.start()] if cut else tail, cfg, found.anchors, found.aliases).stops


def make_scope(feed: Feed, found: Mentions, part: str, cfg: AnsweringSettings, picked: Picked) -> Scope:
    own = part_mentions(feed, part, cfg, found.anchors, found.aliases)
    via = _via_stops(feed, part, cfg, found)
    ends = _text_order(feed, part, [stop for stop in own.stops if stop not in via], found.aliases)
    index = stops_by_id(feed)
    is_place = lambda stop: _get(index.get(stop, {}), "location_type") != "1"  # noqa: E731
    holidays = part_holidays(feed, found, part, cfg)
    chosen = tuple(item.trip for item in select_trips(found.trip_bindings, part, cfg))
    days: dict[str, date] = {}
    for item in found.trip_bindings:
        if item.day is not None:
            days.setdefault(item.trip, item.day)
    return Scope(
        stops=_merge(own.stops, found.stops), part_stops=ends,
        trips=_merge(own.trips, chosen) if chosen else _merge(own.trips, found.trips),
        trip_days=tuple(days.items()), trip_pairs=select_pairs(found.trip_pairs, part, cfg),
        trips_chosen=bool(own.trips or chosen), anchor=_anchor(feed, found, cfg, part),
        routes=_merge(own.routes, found.routes), levels=_merge(own.levels, found.levels),
        dates=_merge(own.dates, holidays, picked.dates, found.dates), times=_merge(own.times, found.times),
        radii_m=own.radii_m or found.radii_m, wanted_types=own.wanted_types or found.wanted_types,
        mode_sets=found.mode_sets or picked.mode_sets,
        buffer_s=own.buffer_s if own.buffer_s is not None else
        found.buffer_s if found.buffer_s is not None else picked.buffer_s,
        depart_at=own.depart_at or found.depart_at or picked.depart_at,
        decimals=found.decimals, part_times=own.times, part_routes=own.routes,
        part_dates=_merge(_in_text_order(part, own.dates), holidays), compare=has_words(part, cfg.gtfs_compare_words),
        places=_places(feed, ends, found.stops), default_set=found.default_set,
        picked_sets=bool(picked.mode_sets and not found.mode_sets), centre=found.centre,
        reverse=has_words(part, cfg.gtfs_return_words), part_places=tuple(stop for stop in ends if is_place(stop)),
        part_types=own.wanted_types, which=has_words(part, cfg.gtfs_which_words),
        bound=tuple(stop for stop in found.stops if is_place(stop)), via=via,
        part_local=tuple(stop for stop in own.local if stop not in via))


def _in_text_order(part: str, dates: Sequence[date]) -> tuple[date, ...]:
    """`dates` in the order their words stand in `part`; one that no form finds (written without a year) comes last."""
    place: dict[date, int] = {}
    for form in _DATE_FORMS:
        for match in form.finditer(part):
            for day in question_dates(match.group(), ""):
                place[day] = min(place.get(day, match.start()), match.start())
    return tuple(sorted(dates, key=lambda day: (place.get(day, len(part)), day)))


# ---------------------------------------------------------------- words

def _plural(number: int, word: str) -> str:
    return f"{number} {word}" if number == 1 else f"{number} {word}s"


def seconds_text(total: int) -> str:
    """A number of seconds in words: "95 seconds (1 minute 35 seconds)", "3 hours 2 minutes 5 seconds in all"."""
    sign, rest = ("-", -total) if total < 0 else ("", total)
    base = f"{total} {'second' if abs(total) == 1 else 'seconds'}"
    hours, remainder = divmod(rest, 3600)
    minutes, seconds = divmod(remainder, 60)
    parts = [_plural(n, word) for n, word in ((hours, "hour"), (minutes, "minute"), (seconds, "second")) if n]
    if rest < 60 or not parts:
        return base
    return f"{base} ({sign}{' '.join(parts)})"


def _hm(text: str) -> str:
    """"2026-03-31 03:49:00" as "2026-03-31 03:49"; seconds stay when they are not zero."""
    return text[:-3] if text.endswith(":00") else text


_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")


def _long_date(day: date) -> str:
    """"Sunday 8 November 2026"."""
    return f"{WEEKDAY_NAMES[day.weekday()]} {day.day} {_MONTHS[day.month - 1]} {day.year}"


def clock_keys(raw: str, day: date | None, zone_name: str, utc_first: bool = False) -> tuple[str, ...]:
    """The date and the time of a time of the feed that its words in `clock_words` write: the UTC ones when `utc_first`,
    else the local ones (the calendar date as "8 November 2026" and the 24-hour clock); the time as in the feed when
    there is no service day."""
    seconds = parse_time(raw)
    if seconds is None:
        return ()
    if day is None:
        return (raw,)
    zone = _zone(zone_name) if zone_name else None
    converted = _local_and_utc(day, seconds, zone) if zone is not None else None
    if converted is not None and utc_first:
        stamp = _hm(converted[1].replace("T", " ").rstrip("Z"))
        return stamp[:10], stamp[11:]
    if converted is not None:
        shown = date.fromisoformat(converted[0][:10])
        return f"{shown.day} {_MONTHS[shown.month - 1]} {shown.year}", _hm(converted[0][11:])
    moment = datetime.combine(day, time()) + timedelta(seconds=seconds)
    return f"{moment.day} {_MONTHS[moment.month - 1]} {moment.year}", f"{moment:%H:%M}"


def clock_words(raw: str, day: date | None, zone_name: str, utc_first: bool = False) -> str:
    """A time of the feed with its meaning: with a service day, the weekday and calendar date it falls on, the local
    time in the agency's zone and the UTC time (the UTC time first and the local one marked "local" when `utc_first`);
    without a day, only that it falls on a later day when it is past 24:00."""
    seconds = parse_time(raw)
    if seconds is None:
        return raw
    if day is None:
        later = seconds // 86400
        text = f"{raw} in the feed"
        if later:
            clock = format_time(seconds % 86400)[:5]
            text += f" = {clock} on {'the day' if later == 1 else _plural(later, 'day')} after the service day"
            text += " (the service day is not given)"
        return text
    zone = _zone(zone_name) if zone_name else None
    converted = _local_and_utc(day, seconds, zone) if zone is not None else None
    if converted is not None:
        local, utc = converted
        shown = date.fromisoformat(local[:10])
        if utc_first:
            return (f"{_hm(utc.replace('T', ' ').rstrip('Z'))} UTC (local: {_long_date(shown)}, {_hm(local[11:])} "
                    f"(24-hour), {zone_name}; {raw} in the feed)")
        return (f"{raw} in the feed = {_long_date(shown)}, {_hm(local[11:])} (24-hour) local ({zone_name}) = "
                f"{_hm(utc.replace('T', ' ').rstrip('Z'))} UTC")
    moment = datetime.combine(day, time()) + timedelta(seconds=seconds)
    return (f"{raw} in the feed = {_long_date(moment.date())}, {moment:%H:%M} (24-hour) "
            f"(service day {day.isoformat()}; the feed gives no usable time zone)")


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def say(feed: Feed, fact: Fact, where: str = "") -> Fact:
    """`fact` with its sentence, built from its name, value, unit and note when it has none: the unit in words, a clock
    time with its calendar date, a missing value as "not given". `where` names the file the fact is about."""
    if fact.sentence:
        return fact
    name = fact.name
    if where and f"{where}.txt" not in name:
        name += f" (file {where}.txt)"
    if name.endswith(" min_transfer_time"):
        subject = name[:-len(" min_transfer_time")]
        body = (f"{fact.value} seconds" if isinstance(fact.value, int) else
                "not given (the field is empty, which is not the same as 0 seconds)")
        return replace(fact, sentence=f"Minimum transfer time of {subject}: {body}.")
    value = fact.value
    if value is None and name.lower().startswith("no "):
        return replace(fact, sentence=f"{_upper(name)}.")
    if value is None:
        body = "not given"
    elif isinstance(value, bool):
        body = "yes" if value else "no"
    elif fact.unit == "time" and isinstance(value, str):
        iso = _DATE.search(name)
        body = clock_words(value, date.fromisoformat(iso.group()) if iso else None, _agency_zone_name(feed, ""))
    else:
        body = str(value)
        if fact.unit in _UNIT_WORDS and isinstance(value, int | float):
            body += f" {_UNIT_WORDS[fact.unit]}" if value != 1 else f" {_UNIT_WORDS[fact.unit][:-1]}"
    note = f" ({fact.note})" if fact.note and fact.unit != "time" else ""
    return replace(fact, sentence=f"{_upper(name)}: {body}{note}.")


def _who(index: dict[str, Row], stop_id: str) -> str:
    name = index.get(stop_id, {}).get("stop_name", "")
    return f"{name} ({stop_id})" if name else stop_id


def _sentence(topic: str, name: str, sentence: str, value=None, unit: str = "", refs: tuple[RowRef, ...] = (),
              note: str = "", keys: tuple[str, ...] = ()) -> Fact:
    return Fact(topic, name, value, unit, refs, note, sentence, keys)


# ---------------------------------------------------------------- path_time and departure

def _wanted_sets(scope: Scope, part: str, cfg: AnsweringSettings, asked_first: bool = False) -> list[ModeSet | None]:
    """The sets of modes a walk is given for (None: every mode), without repeats: the default of the Context, then those
    the part asks for (or these first with `asked_first`), then every mode; at most four."""
    models = Models(scope.mode_sets, scope.default_set)
    mentioned: list[ModeSet | None]
    if scope.picked_sets:
        mentioned = list(scope.mode_sets[:2])
    else:
        mentioned = part_sets(part, models, cfg)
    default = default_set(models)
    named = any(item is not None and default is not None and item.modes == default.modes for item in mentioned)
    first = [default] if default is not None and not named else []
    ordered = [*mentioned, *first] if asked_first else [*first, *mentioned]
    found: list[ModeSet | None] = []
    seen: list[frozenset[int] | None] = []
    for item in [*ordered, None]:
        modes = None if item is None or item.modes == ALL_MODES else item.modes
        if modes not in seen:
            seen.append(modes)
            found.append(item)
    return found[:4]


def _set_label(item: ModeSet | None) -> str:
    return _ALL_MODES if item is None else _label(item)


def _set_modes(item: ModeSet | None) -> frozenset[int] | None:
    return None if item is None else item.modes


def _one_way(path: Path | None) -> str:
    return "there is no walk that follows the directions of the pathways" if path is None else seconds_text(path.seconds)


def _both_ways(graph: Graph, index: Mapping[str, Row], first: str, second: str, label: str, modes,
               want: tuple[str, str] | None = None) -> list[Fact]:
    """The walk each way, and the walk of the direction asked (`want`, by default first to second) that follows the
    directions against the one with every pathway both ways; one fact that says there is no walk when there is none."""
    want = want or (first, second)
    a, b = _who(index, first), _who(index, second)
    there, back = shortest(graph, first, second, modes), shortest(graph, second, first, modes)
    loose = shortest(graph, first, second, modes, directed=False)
    if there is None and back is None and loose is None:
        return [_sentence("route", f"no path between {first} and {second} using {label}",
                          f"There is no path between {a} and {b} using {label} in either direction, even with every "
                          "pathway walkable both ways.", None, "s", keys=("no path",))]
    facts = [_sentence("route", f"walking time between {first} and {second} using {label} in both directions",
                       f"Walking time between {a} and {b} using {label}: from {first} to {second} {_one_way(there)}; "
                       f"from {second} to {first} {_one_way(back)}.", None if there is None else there.seconds, "s",
                       keys=tuple(str(path.seconds) if path else "no walk" for path in (there, back)))]
    if loose is not None:
        ahead = there if want == (first, second) else back
        origin, target = (a, b) if want == (first, second) else (b, a)
        if ahead is None:
            body = (f"no walk follows the directions of the pathways; with every pathway walkable both ways it takes "
                    f"{seconds_text(loose.seconds)}.")
        else:
            body = (f"{seconds_text(ahead.seconds)} following the directions of the pathways, "
                    f"{seconds_text(loose.seconds)} with every pathway walkable both ways; the difference is "
                    f"{seconds_text(ahead.seconds - loose.seconds)}.")
        facts.append(_sentence("route", f"walking time from {want[0]} to {want[1]} using {label}, directions followed "
                                        "or ignored", f"From {origin} to {target} using {label}: {body}", loose.seconds, "s"))
    return facts


def _pairs_for_walk(index: Mapping[str, Row], pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The pairs of the part, without those of two entrances when there is another pair (an entrance and a platform)."""
    kinds = lambda pair: [_get(index.get(stop, {}), "location_type") for stop in pair]  # noqa: E731
    other = [pair for pair in pairs if kinds(pair) != ["2", "2"]]
    return other or pairs


def _via_path(graph: Graph, first: str, second: str, vias: Sequence[str], modes) -> Path | None:
    """The quickest walk from `first` to `second` that goes through the points `vias` in order, or None."""
    legs: list = []
    total = 0
    stops = [first, *vias, second]
    for origin, target in zip(stops, stops[1:]):
        path = shortest(graph, origin, target, modes)
        if path is None:
            return None
        total += path.seconds
        legs += path.legs
    return Path(total, tuple(legs))


def _walk(graph, index, first: str, second: str, label: str, modes, vias: Sequence[str] = ()) -> list[Fact]:
    """The legs of the quickest walk from `first` to `second` (through the points `vias`; its time is in the fact of both
    ways), and for each point the legs that touch it and are no walkway (a lift, stairs), or that there is none."""
    a, b = _who(index, first), _who(index, second)
    path = _via_path(graph, first, second, vias, modes)
    through = f" via {', '.join(_who(index, stop) for stop in vias)}" if vias else ""
    name = f"walking time from {first} to {second}{through} using {label}"
    if path is not None:
        refs = tuple(RowRef("pathways", leg.row, "traversal_time") for leg in path.legs if leg.row is not None)
        legs = "; ".join(f"pathway {leg.pathway_id} ({meaning(PATHWAY_MODE, str(leg.mode))}) from {leg.src} to "
                         f"{leg.dst}, {seconds_text(leg.seconds)}" + (" (walked against its direction)"
                                                                      if leg.reverse else "")
                         for leg in path.legs[:8])
        total = f"; in all {seconds_text(path.seconds)}" if vias else ""
        facts = [_sentence("route", f"legs of {name}", f"Legs of the walk from {a} to {b}{through} using {label}: "
                                                      f"{legs}{total}.", len(path.legs), "count", refs)]
        for stop in vias:
            touching = [leg for leg in path.legs if leg.mode != 1 and stop in (leg.src, leg.dst)]
            if touching:
                text = "; ".join(f"pathway {leg.pathway_id} ({meaning(PATHWAY_MODE, str(leg.mode))}) from {leg.src} to "
                                 f"{leg.dst}, {seconds_text(leg.seconds)}" for leg in touching)
                facts.append(_sentence("route", f"legs touching {stop} of {name}",
                                       f"Leg that touches {_who(index, stop)} in the walk from {a} to {b} using {label}: "
                                       f"{text}.", len(touching), "count",
                                       tuple(RowRef("pathways", leg.row, "traversal_time") for leg in touching
                                             if leg.row is not None)))
        return facts
    if not vias and shortest(graph, first, second, modes, directed=False) is None:
        return []
    return [_sentence("route", name, f"There is no walk from {a} to {b}{through} using {label} that follows the "
                                     "directions of the pathways.", None, "s")]


def _best_target(index: Mapping[str, Row], scope: Scope) -> str:
    """The place a part that asks which entrance is about, or "". A part that names an entrance itself asks about that
    entrance and the place, a pair, not for a choice."""
    if not (scope.which and 2 in scope.part_types):
        return ""
    if any(_get(index.get(stop, {}), "location_type") == "2" for stop in scope.part_places):
        return ""
    return next((stop for stop in scope.part_places if _get(index.get(stop, {}), "location_type") != "2"), "")


def _best_entrances(graph: Graph, index: Mapping[str, Row], target: str, sets: list[ModeSet | None]) -> list[Fact]:
    """For every set of modes the entrance of the station of `target` with the shortest walk to it, and the second."""
    entrances = _entrances(index, target)
    facts: list[Fact] = []
    for item in sets if entrances else []:
        label, modes = _set_label(item), _set_modes(item)
        ranked = sorted(((path.seconds, entrance, path) for entrance in entrances
                         if (path := shortest(graph, entrance, target, modes)) is not None), key=lambda r: r[:2])
        name = f"best entrance to {target} using {label}"
        if not ranked:
            facts.append(_sentence("route", name, f"No entrance of the station of {_who(index, target)} can walk to it "
                                                  f"using {label}.", None))
            continue
        seconds, entrance, path = ranked[0]
        refs = tuple(RowRef("pathways", leg.row, "traversal_time") for leg in path.legs if leg.row is not None)
        text = f"Best entrance to {_who(index, target)} using {label}: {_who(index, entrance)}, a walk of {seconds_text(seconds)}"
        if len(ranked) > 1:
            text += f"; second best: {_who(index, ranked[1][1])}, {seconds_text(ranked[1][0])}"
            text += " (the same time as the best)" if ranked[1][0] == seconds else ""
        facts.append(_sentence("route", name, text + ".", entrance, "", refs))
    return facts


def _path_time(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    """The facts of a departure (the time needed and the latest start) first, then those of the walk."""
    return _departure(feed, scope, part, cfg) + _walk_facts(feed, scope, part, cfg)


def _walk_facts(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    graph = build_graph(feed)
    if not graph.directed and not graph.undirected:
        return []
    index, facts = stops_by_id(feed), []
    sets = _wanted_sets(scope, part, cfg)
    target = _best_target(index, scope)
    pairs = [] if target else _pairs_for_walk(index, scope.pairs())
    wants = lambda pair: pair[::-1] if scope.reverse else pair  # noqa: E731
    both = [_both_ways(graph, index, first, second, _set_label(item), _set_modes(item), wants((first, second)))
            for first, second in pairs for item in sets]
    for step in (0, 1):
        facts += [item[step] for item in both if len(item) > step]
    for first, second in pairs:
        for item in sets:
            facts += _walk(graph, index, *wants((first, second)), _set_label(item), _set_modes(item),
                           scope.via[::-1] if scope.reverse else scope.via)
    if not pairs:
        target = target or (scope.part_stops[0] if scope.part_stops else (scope.stops[0] if len(scope.stops) == 1 else ""))
        facts += _best_entrances(graph, index, target, sets) if target else []
    if graph.unusable and facts:
        facts.append(_sentence("route", "pathways not counted as connections",
                               f"{_plural(graph.unusable, 'pathway')} of the feed are not counted as connections "
                               "because their traversal_time is empty or damaged (empty is not 0 seconds).",
                               graph.unusable, "count", (RowRef("pathways"),)))
    return facts


def _departure_ends(index: Mapping[str, Row], scope: Scope) -> tuple[str | None, str] | None:
    """From where to where a departure goes: the pair of the part or of the Context, the entrance first; for a part that
    names only the place to be at, the entrance the Context gives in its station (None: the best entrance)."""
    kind = lambda stop: _get(index.get(stop, {}), "location_type")  # noqa: E731
    pairs = scope.pairs()
    if pairs:
        first, second = pairs[0]
        return (second, first) if kind(first) != "2" and kind(second) == "2" else (first, second)
    named = (scope.part_stops or scope.stops)[:1]
    if not named:
        return None
    same = lambda stop: _root(index, stop) == _root(index, named[0])  # noqa: E731
    if kind(named[0]) == "2":  # an entrance: the platform of its station that the Context gives
        platform = next((stop for stop in scope.bound if kind(stop) in ("", "0", "4") and same(stop)), None)
        return None if platform is None else (named[0], platform)
    return next((stop for stop in scope.bound if kind(stop) == "2" and same(stop)), None), named[0]


def _departure(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    facts: list[Fact] = []
    if len(scope.part_times) >= 2:
        # The times of the part are read by clock_times, so they always parse.
        first, second = (parse_time(text) or 0 for text in scope.part_times[:2])
        facts.append(_sentence("departure", f"difference between {scope.part_times[0]} and {scope.part_times[1]}",
                               f"Difference between {scope.part_times[0]} and {scope.part_times[1]}: "
                               f"{seconds_text(second - first)}.", second - first, "s"))
    if scope.depart_at is None or scope.buffer_s is None:
        return facts
    index = stops_by_id(feed)
    ends = _departure_ends(index, scope)
    if ends is None:
        return facts
    origin, target = ends
    asked = _wanted_sets(scope, part, cfg, asked_first=True)
    for item in dict.fromkeys([asked[0], None]):
        got = departure_facts(feed, origin, target, item, scope.depart_at, scope.buffer_s)
        if len(got) < 3 or got[0].value is None:
            facts += [say(feed, fact) for fact in got if fact.value is None]
            continue
        walk, needed, latest = got[0], got[1], got[2]
        start = origin or walk.name.split(" from ")[1].split(" to ")[0]
        label = _set_label(item)
        a, b = _who(index, start), _who(index, target)
        facts.append(replace(walk, sentence=f"Walking time from {a} to {b} using {label}: "
                                            f"{seconds_text(int(walk.value))}."))
        facts.append(replace(needed, sentence=f"Time needed from {a} to {b} using {label}: {seconds_text(int(needed.value))} "
                                              f"(walking {seconds_text(int(walk.value))} plus a buffer of "
                                              f"{seconds_text(scope.buffer_s)})."))
        before = " The start falls on the day before the service day." if "day before" in latest.note else ""
        facts.append(replace(latest, sentence=f"Latest start from {a} to be at {b} by {scope.depart_at}: "
                                              f"{latest.value} (the time to be there minus the time needed)." + before))
    return facts


# ---------------------------------------------------------------- straight_distance

def _straight_distance(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    index, facts = stops_by_id(feed), []
    places = DEFAULT_DISTANCE_DECIMALS if scope.decimals is None else scope.decimals
    circle = bool(scope.radii_m) and has_words(part, cfg.gtfs_within_words)
    nearest = bool(scope.part_types) and has_words(part, cfg.gtfs_distance_words)
    # The centre: the one the Context gives, else a place the part names by a role and a number in its station, else a
    # place it names, else the first of the question. The facts of the circle come first.
    centre = scope.centre or next(iter(scope.part_local[:1] or scope.part_stops[:1] or scope.stops[:1]), "")
    for radius in scope.radii_m[:1] if centre else ():
        facts += circle_facts(feed, centre, radius, cfg.gtfs_child_limit, _who(index, centre))
    for first, second in [] if circle or nearest else scope.pairs():
        for fact in distance_facts(feed, [first, second], scope.decimals, 1):
            facts.append(replace(fact, sentence=f"Distance in a straight line from {_who(index, first)} to "
                                                f"{_who(index, second)}: {fact.value:.{places}f} metres "
                                                "(geodesic on the WGS84 ellipsoid).",
                                 keys=(f"{fact.value:.{places}f}",)))
    for stop in (scope.part_stops or scope.stops[:1])[:1]:
        for kind in scope.wanted_types[:2]:
            facts += _nearest(feed, index, stop, kind, places, cfg.family_value_guard_need == "all")
    return facts


def _nearest(feed: Feed, index: dict[str, Row], stop: str, kind: int, places: int, rich: bool = False) -> list[Fact]:
    got = nearest_facts(feed, stop, kind, 3, places)
    word = meaning(LOCATION_TYPE, str(kind))
    if not got:
        return []
    if got[0].value is None:
        return [replace(got[0], sentence=f"No location of type {word} with coordinates lies in the station of "
                                         f"{_who(index, stop)}.")]
    facts = []
    for rank, fact in zip(("Nearest", "Second nearest"), got[1:3]):
        other = fact.name.split(" to ")[1].split(" (")[0]
        facts.append(replace(fact, sentence=f"{rank} location of type {word} to {_who(index, stop)} in its station: "
                                            f"{_who(index, other)}, {fact.value:.{places}f} metres in a straight line.",
                                 keys=(other, f"{fact.value:.{places}f}") if rich else fact.keys))
    return facts


# ---------------------------------------------------------------- trips and dates

def _arrival_date(day: date, seconds: int, zone_name: str) -> date:
    """The calendar date a time of the feed falls on for the service day `day`, in the agency's zone when it is known."""
    zone = _zone(zone_name) if zone_name else None
    converted = _local_and_utc(day, seconds, zone) if zone is not None else None
    return date.fromisoformat(converted[0][:10]) if converted else day + timedelta(days=seconds // 86400)


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def _active_sentence(feed: Feed, trip: Row, trip_id: str, day: date) -> list[Fact]:
    """Whether the trip runs on a service day: its service, the weekday, and why (flags, added, removed)."""
    service = _get(trip, "service_id")
    if not service or not (feed.has("calendar") or feed.has("calendar_dates")):
        return []
    served = services_on(feed, day)
    return [_sentence("trip", f"trip {trip_id} active on {day.isoformat()}",
                      f"Trip {trip_id} (service {service}) is active on {day.isoformat()} "
                      f"({WEEKDAY_NAMES[day.weekday()]}): {_yes_no(service in served.active)} (by the calendar flags: "
                      f"{_yes_no(service in served.by_flags)}; added by calendar_dates: "
                      f"{_yes_no(service in served.added)}; removed by calendar_dates: "
                      f"{_yes_no(service in served.removed)}).", service in served.active, "", (_ref("trips", trip, "service_id"),),
                      keys=(_yes_no(service in served.active),))]


def _trip_times(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    index, children = stops_by_id(feed), _children_map(feed)
    trips = _first_by(feed.rows("trips"), "trip_id")
    facts: list[Fact] = []
    for trip_id in scope.trips[:2]:
        times = _trip_stop_times(feed, trip_id)
        if trip_id not in trips or not times:
            continue
        bound = scope.trip_day(trip_id)
        days: list[date | None] = (list(scope.part_dates[:2]) or [bound] if bound else list(scope.dates[:2])) or [None]
        zone_name = _agency_zone_name(feed, _get(trips[trip_id], "route_id"))
        refs = lambda row, column: (_ref("stop_times", row, column),)  # noqa: E731
        first_row, last_row = times[0][1], times[-1][1]
        first_col = "departure_time" if _get(first_row, "departure_time") else "arrival_time"
        last_col = "arrival_time" if _get(last_row, "arrival_time") else "departure_time"
        first_raw, last_raw = _get(first_row, first_col), _get(last_row, last_col)
        if not first_raw and not last_raw:
            continue
        utc_first = has_words(part, cfg.gtfs_utc_words) and not has_words(part, cfg.gtfs_local_words)
        visited: list[Fact] = []
        ends: list[Fact] = []
        after: list[Fact] = []
        active: list[Fact] = []
        for day in days:
            for stop in scope.stops[:3]:
                matched = set(_descendants(children, stop))
                visits = [(seq, row) for seq, row in times if _get(row, "stop_id") in matched][:2]
                for seq, row in visits:
                    at = _who(index, _get(row, "stop_id"))
                    extra = f" (stop_sequence {seq})" if len(visits) > 1 else ""
                    for word, column in (("Arrival", "arrival_time"), ("Departure", "departure_time")):
                        raw = _get(row, column)
                        if raw:
                            visited.append(_sentence(
                                "trip", f"{column} of trip {trip_id} at {at}",
                                f"{word} of trip {trip_id} at {at}{extra}: {clock_words(raw, day, zone_name, utc_first)}.",
                                raw, "time", refs(row, column), keys=clock_keys(raw, day, zone_name, utc_first)))
            if first_raw:
                ends.append(_sentence("trip", f"first departure of trip {trip_id}",
                                      f"First departure of trip {trip_id} from {_who(index, _get(first_row, 'stop_id'))}: "
                                      f"{clock_words(first_raw, day, zone_name, utc_first)}.", first_raw, "time",
                                      refs(first_row, first_col),
                                      keys=clock_keys(first_raw, day, zone_name, utc_first)))
            if last_raw:
                ends.append(_sentence("trip", f"last arrival of trip {trip_id}",
                                      f"Last arrival of trip {trip_id} at {_who(index, _get(last_row, 'stop_id'))}: "
                                      f"{clock_words(last_raw, day, zone_name, utc_first)}.", last_raw, "time",
                                      refs(last_row, last_col), keys=clock_keys(last_raw, day, zone_name, utc_first)))
        first_s, last_s = parse_time(first_raw), parse_time(last_raw)
        duration: list[Fact] = []
        if first_s is not None and last_s is not None:
            duration.append(_sentence("trip", f"duration of trip {trip_id}",
                                      f"Duration of trip {trip_id} from its first departure to its last arrival: "
                                      f"{seconds_text(last_s - first_s)}.", last_s - first_s, "s",
                                      (_ref("stop_times", first_row), _ref("stop_times", last_row)),
                                      keys=(str(last_s - first_s),)))
        for day in days:
            if day is None:
                continue
            if last_s is not None:
                arrival = _arrival_date(day, last_s, zone_name)
                after.append(_sentence(
                    "trip", f"last arrival of trip {trip_id} on the day after the service day {day.isoformat()}",
                    f"Last arrival of trip {trip_id} falls on {_long_date(arrival)}; the day after the service day "
                    f"{day.isoformat()}: {_yes_no(arrival > day)}.", arrival > day, "", refs(last_row, last_col),
                    keys=(_yes_no(arrival > day),)))
            active += _active_sentence(feed, trips[trip_id], trip_id, day)
        rest = (visited + ends + duration + after if scope.part_stops else ends + duration + after + visited)
        facts += active + rest if has_words(part, cfg.gtfs_active_words) else rest + active
    return facts


def _date_rank(fact: Fact) -> int:
    """The trips that run after the exceptions first, then the number of services, their list, the added and removed
    days, the counts by the calendar flags alone, then the trips of each service, then the rest."""
    name = fact.name.lower()
    if name.startswith("trips of service"):
        return 6
    if "after calendar_dates" in name and "trips active" in name:
        return 0
    if "after calendar_dates" in name and "services active" in name:
        return 1 if name.startswith("number") else 2
    if "services added" in name or "services removed" in name:
        return 3
    return 4 if "flags only" in name else 5


def _turns(groups: Sequence[Sequence[Fact]]) -> list[Fact]:
    """The facts of the groups in turn: the first of each, then the second of each, so that a limit keeps the main
    facts of every group."""
    return [fact for row in zip_longest(*groups) for fact in row if fact is not None]


@dataclass(frozen=True)
class _Subject:
    one: str  # "Trips of line X1": what is counted, of what
    more: str  # "of line Z9": the same after the first
    name: str  # "line Z9"


def _difference(scope: Scope, topic: str, first: tuple[str, str, Fact], second: tuple[str, str, Fact]) -> Fact:
    """The difference and the percent of two counts given in the order of the text, each as (words, name, fact): the
    later minus the earlier, or the earlier minus the later when the text says "compared to"."""
    left, right = (first, second) if scope.compare else (second, first)
    base = right[2].value
    diff = left[2].value - base
    places = DEFAULT_DISTANCE_DECIMALS if scope.decimals is None else scope.decimals
    percent = f"{diff / base * 100:.{places}f} % of {base}" if base else "no percentage: the base is 0"
    sentence = (f"{first[0]}: {first[2].value}; {second[0]}: {second[2].value}; difference ({left[1]} minus {right[1]}): "
                f"{diff} {'trip' if abs(diff) == 1 else 'trips'} ({percent}).")
    return _sentence(topic, f"difference of trips between {first[1]} and {second[1]}", sentence, diff, "count",
                     first[2].refs + second[2].refs)


def _differences(scope: Scope, topic: str, mains: Mapping[tuple[str, date], Fact], subjects: Mapping[str, _Subject],
                 part_entities: Sequence[str]) -> list[Fact]:
    """The differences of the counts of a part: the two dates of an entity, and two entities of the part on a date."""
    entities = list(dict.fromkeys(entity for entity, _ in mains))
    found: list[Fact] = []
    if len(scope.part_dates) == 2:
        one, two = scope.part_dates
        for entity in entities:
            if (entity, one) in mains and (entity, two) in mains:
                found.append(_difference(scope, topic, (f"{subjects[entity].one} on {one}", one.isoformat(),
                                                        mains[entity, one]),
                                         (f"on {two}", two.isoformat(), mains[entity, two])))
    chosen = [entity for entity in part_entities if entity in entities][:2]
    if len(chosen) == 2:
        for day in scope.part_dates or scope.dates[:1]:
            if (chosen[0], day) in mains and (chosen[1], day) in mains:
                a, b = subjects[chosen[0]], subjects[chosen[1]]
                found.append(_difference(scope, topic, (f"{a.one} on {day}", a.name, mains[chosen[0], day]),
                                         (b.more, b.name, mains[chosen[1], day])))
    return list({fact.sentence: fact for fact in found}.values())


def _date_service(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    """The facts of the lines and the places of the scope on its dates first, then those of the dates themselves."""
    return ((_route_on_date(feed, scope, part, cfg) if scope.dates and scope.routes else [])
            + (_stop_on_date(feed, scope, part, cfg) if scope.dates and scope.stops else [])
            + _day_facts(feed, scope, part, cfg))


def _day_facts(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    groups: list[list[Fact]] = []
    mains: dict[tuple[str, date], Fact] = {}
    own = bool(scope.dates)
    for day in (scope.dates[:2] if own else exception_days(feed, cfg)):
        core = [f for f in date_facts(feed, day, cfg.gtfs_fact_limit, cfg.gtfs_date_list_limit)
                if "bikes_allowed" not in f.name and "wheelchair_accessible" not in f.name]
        core.sort(key=_date_rank)
        rank = route_rank_facts(feed, day, cfg.gtfs_rank_max_routes)
        sentence = _date_sentence(feed, day, core, "" if own else " (the date is taken from calendar_dates)")
        groups.append(_flag_facts(feed, day, part, cfg) + sentence + rank[:1] + core[:1] + core[1:2] + rank[1:]
                      + core[2:])
        total = [f for f in core if f.name == f"trips active on {day.isoformat()} after calendar_dates"]
        if total:
            mains["", day] = total[0]
    subjects = {"": _Subject("Trips", "Trips", "all trips")}
    return _turns(groups + [_differences(scope, "date", mains, subjects, ())])


def exception_days(feed: Feed, cfg: AnsweringSettings) -> list[date]:
    """The different dates of calendar_dates, in order, when there are at least one and at most the setting."""
    days = sorted({day for row in feed.rows("calendar_dates") if (day := _parse_date(_get(row, "date"))) is not None})
    return days if 0 < len(days) <= cfg.gtfs_exception_dates_max else []


def _date_sentence(feed: Feed, day: date, core: Sequence[Fact], source: str = "") -> list[Fact]:
    """One sentence with both counts of a date (after the exceptions, by the weekday flags alone), the services of each
    and the services the exceptions remove and add."""
    iso = day.isoformat()
    after = next((f for f in core if f.name == f"trips active on {iso} after calendar_dates"), None)
    flags = next((f for f in core if f.name == f"trips active on {iso} by the calendar flags only"), None)
    if after is None or flags is None:
        return []
    served = services_on(feed, day)
    names = lambda group: ", ".join(sorted(group)) or "none"  # noqa: E731
    whole = (f"; trips.txt has {feed.count('trips')} trip_id in all (all rows in the file, not only active ones)"
             if feed.has("trips") else "")
    return [_sentence("date", f"trips on {iso} after the exceptions and by the flags alone",
                      f"On {iso} ({WEEKDAY_NAMES[day.weekday()]}): after the exceptions {_plural(after.value, 'trip')} "
                      f"(services {names(served.active)}); by the weekday flags alone {_plural(flags.value, 'trip')} "
                      f"(services {names(served.by_flags)}); removed by calendar_dates: {names(served.removed)}; "
                      f"added: {names(served.added)}{whole}.{source}",
                      after.value, "count", after.refs + flags.refs, keys=(str(after.value), str(flags.value)))]


_NO_INFORMATION = "empty = no information (0)"


def _flag_facts(feed: Feed, day: date, part: str, cfg: AnsweringSettings) -> list[Fact]:
    """For a part with a word for a flag (bicycles, wheelchairs): one fact with the intersection of the date and the
    flag, the active trips with each value of the flag and its meaning, and the trips of the whole file."""
    trips, iso, facts = feed.rows("trips"), day.isoformat(), []
    active = services_on(feed, day).active
    rows = [trip for trip in trips if _get(trip, "service_id") in active]
    for column, words, table in (("bikes_allowed", cfg.gtfs_bike_words, BIKES_ALLOWED),
                                 ("wheelchair_accessible", cfg.gtfs_wheelchair_words, WHEELCHAIR_ACCESSIBLE)):
        if not has_words(part, words) or not any(column in trip for trip in trips):
            continue
        counts: dict[str, int] = {}
        for trip in rows:
            counts[_get(trip, column)] = counts.get(_get(trip, column), 0) + 1
        parts = [f"{key} ({meaning(table, key)}): {_plural(counts[key], 'trip')}" for key in sorted(counts) if key]
        if "" in counts:
            parts.append(f"empty ({_NO_INFORMATION}): {_plural(counts[''], 'trip')}")
        whole: dict[str, int] = {}
        for trip in trips:
            whole[_get(trip, column) or "empty"] = whole.get(_get(trip, column) or "empty", 0) + 1
        in_file = ", ".join(f"{_plural(whole[key], 'trip')} with {column} {key}" for key in sorted(whole, key=_sort_key))
        keys: tuple[str, ...] = ()
        if cfg.family_value_guard_need == "all":
            # Both totals, then the active (only when the sentence writes one) and the whole-file count of each value.
            keys = (str(len(rows)), str(feed.count("trips")),
                    *(str(count) for key in sorted(whole, key=_sort_key)
                      for count in (counts.get("" if key == "empty" else key), whole[key]) if count is not None))
        facts.append(_sentence(
            "date", f"active trips on {iso} by {column}",
            f"Active trips on {iso} after calendar_dates by {column}: {'; '.join(parts) or 'none'}; in all "
            f"{_plural(len(rows), 'active trip')}; whole trips.txt: {in_file}; {_plural(feed.count('trips'), 'trip')} in "
            "all (all rows in the file, not only active ones).", len(rows), "count", (_ref("trips", None, column),),
            keys=keys))
    return facts


def _line(feed: Feed, route_id: str) -> str:
    route = _first_by(feed.rows("routes"), "route_id").get(route_id)
    short = _get(route, "route_short_name") if route is not None else ""
    return f"line {short}" if short else f"route {route_id}"


def _route_rank(fact: Fact) -> int:
    """The facts by route_short_name first, then by route_long_name, then those of one route_id."""
    return 0 if "route_short_name" in fact.name else 1 if "route_long_name" in fact.name else 2


def _route_facts(feed: Feed, route: str, day: date, part: str) -> list[Fact]:
    """The facts of a route on a day; those of a route_id with no trips are left out when the routes of its name have
    some."""
    facts = route_date_facts(feed, route, day, part)
    if any(f.name.startswith("trips of all routes") and f.value for f in facts):
        facts = [f for f in facts if not (f.name.startswith(f"trips of route {route} ") and f.value == 0)]
    return facts


def _route_on_date(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    """The lines (the route_id of one name together) of the scope, each on each of its dates."""
    lines: dict[str, list[str]] = {}
    for route in scope.routes:
        lines.setdefault(_line(feed, route), []).append(route)
    names = list(lines)[:3]
    groups: list[list[Fact]] = []
    mains: dict[tuple[str, date], Fact] = {}
    for name in names:
        for day in scope.dates[:2]:
            facts = {fact.name: fact for route in lines[name] for fact in _route_facts(feed, route, day, part)}
            ordered = sorted(facts.values(), key=_route_rank)
            groups.append(ordered)
            total = [f for f in ordered if f.name.startswith("trips of ") and f.name.endswith("after calendar_dates")]
            if total:
                mains[name, day] = total[0]
    subjects = {name: _Subject(f"Trips of {name}", f"of {name}", name) for name in names}
    wanted = list(dict.fromkeys(_line(feed, route) for route in scope.part_routes))
    return _turns(groups + [_differences(scope, "date", mains, subjects, wanted)])


def _stop_on_date(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    groups: list[list[Fact]] = []
    mains: dict[tuple[str, date], Fact] = {}
    for stop in scope.stops[:2]:
        for day in scope.dates[:2]:
            got = stop_date_facts(feed, stop, day, cfg.gtfs_max_entities) \
                + stop_end_facts(feed, stop, day, cfg.gtfs_max_entities)
            got.sort(key=_stop_order)
            groups.append(got)
            if got and _stop_order(got[0]) == 0:
                mains[stop, day] = got[0]
    subjects = {stop: _Subject(f"Trips at stop {stop}", f"at stop {stop}", f"stop {stop}") for stop in scope.stops[:2]}
    return _turns(groups + [_differences(scope, "date", mains, subjects, scope.part_stops)])


def _stop_order(fact: Fact) -> int:
    """The count of the trips that stop at the place, then those that start and end there, then the first and last
    time, then the same by line."""
    name = fact.name
    if "route_short_name" in name:
        return 4
    if name.startswith("number of trips active") and "that stop at" in name:
        return 0
    if name.startswith("number of trips active"):
        return 1 if " that start at " in name else 2
    return 3


# ---------------------------------------------------------------- flags, transfer, level

_INHERIT_RULE = "a location with an empty or 0 value takes the 1 or 2 of its parent station"


def _wheelchair_fact(stops: dict[str, Row], stop_id: str, row: Row, parent: Row | None) -> list[Fact]:
    """The wheelchair boarding that holds for a location, with where it comes from, and, when it has a parent, the value
    of the parent and the rule of inheritance."""
    if "wheelchair_boarding" not in row:
        return []
    effective = effective_wheelchair(row, parent)
    if effective is None:
        return []
    given, who = _get(row, "wheelchair_boarding"), _who(stops, stop_id)
    source = "taken from its parent station" if effective[1] == "parent" else "its own value"
    text = (f"Wheelchair boarding at {who}: {meaning(WHEELCHAIR_BOARDING, str(effective[0]))} "
            f"(wheelchair_boarding = {effective[0]}, {source}; its own field is "
            f"{given if given else 'empty, which means 0'}).")
    if parent is not None:
        pid = _get(parent, "stop_id")
        text += (f" The parent station {_who(stops, pid)} has wheelchair_boarding "
                 f"{_get(parent, 'wheelchair_boarding') or 'empty'}; the rule: {_INHERIT_RULE}.")
    return [_sentence("location", f"wheelchair_boarding of {stop_id}", text, effective[0], "",
                      (_ref("stops", row, "wheelchair_boarding"),))]


def _children_wheelchair(feed: Feed, stops: dict[str, Row], station: str, limit: int) -> list[Fact]:
    """One fact for each platform or stop (location_type 0 or empty) below a station, by platform_code (those with none
    last): the raw and the effective value."""
    found: list[tuple[str, Fact]] = []
    for child_id in _descendants(_children_map(feed), station)[1:]:
        row = stops[child_id]
        holder = stops.get(_get(row, "parent_station"), stops[station])
        effective = effective_wheelchair(row, holder) if "wheelchair_boarding" in row else None
        if _get(row, "location_type") not in ("", "0") or effective is None:
            continue
        raw, code = _get(row, "wheelchair_boarding"), _get(row, "platform_code")
        pid, pvalue = _get(holder, "stop_id"), _get(holder, "wheelchair_boarding") or "empty"
        if effective[1] == "parent":
            source = (f"inherited from the parent station {_who(stops, pid)}, which has {pvalue} ({_INHERIT_RULE})")
        else:
            source = f"its own value (the parent station {_who(stops, pid)} has {pvalue})"
        found.append((code, _sentence(
            "location", f"wheelchair_boarding of {child_id}",
            f"Wheelchair boarding at {_who(stops, child_id)}{f', platform_code {code}' if code else ''}: raw "
            f"{raw if raw else 'empty (empty means 0)'}, effective {effective[0]} "
            f"({meaning(WHEELCHAIR_BOARDING, str(effective[0]))}); {source}.", effective[0], "",
            (_ref("stops", row, "wheelchair_boarding"),))))
    found.sort(key=lambda item: (not item[0], _sort_key(item[0])))
    return [fact for _, fact in found][:max(limit, 0)]


def _flags(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    facts: list[Fact] = []
    trips, stops = _first_by(feed.rows("trips"), "trip_id"), stops_by_id(feed)
    columns = [("Bicycles", "bikes_allowed", _BIKES), ("Wheelchair access", "wheelchair_accessible", _WHEELCHAIR_TRIP)]
    if has_words(part, cfg.gtfs_wheelchair_words) and not has_words(part, cfg.gtfs_bike_words):
        columns.reverse()
    wheelchair_first = has_words(part, (*cfg.gtfs_wheelchair_words, *cfg.gtfs_flag_words))
    station = scope.anchor if scope.anchor and wheelchair_first and has_words(part, cfg.gtfs_all_children_words) else ""
    for trip_id in scope.trips[:3] if scope.trips_chosen or not (scope.part_stops or station) else ():
        row = trips[trip_id]
        for label, column, table in columns:
            if column not in row:
                continue
            raw = _get(row, column)
            words = (meaning(table, raw, empty="no information") if raw else "no information")
            shown = f"{column} = {raw}" if raw else f"{column} is empty, which means 0"
            facts.append(_sentence("trip", f"{column} of trip {trip_id}", f"{label} on trip {trip_id}: {words} ({shown}).",
                                   raw or None, "", (_ref("trips", row, column),),
                                   keys=(raw or "no information",)))
    if station:
        facts += _wheelchair_fact(stops, station, stops[station], stops.get(_get(stops[station], "parent_station")))
        facts += _children_wheelchair(feed, stops, station, cfg.gtfs_child_limit)
    for stop_id in scope.stops[:3]:
        row = stops[stop_id]
        who, parent = _who(stops, stop_id), stops.get(_get(row, "parent_station"))
        raw = _get(row, "location_type")
        main = _wheelchair_fact(stops, stop_id, row, parent) if wheelchair_first and stop_id != station else []
        if raw == "1" and wheelchair_first and stop_id != station:
            main += _children_wheelchair(feed, stops, stop_id, cfg.gtfs_child_limit)
        facts += main
        facts.append(_sentence("location", f"location_type of {stop_id}",
                               f"Kind of location of {who}: {meaning(LOCATION_TYPE, raw or '0')} "
                               f"(location_type = {raw or '0'}{'' if raw else ', empty means 0'}).",
                               raw or "0", "", (_ref("stops", row, "location_type"),)))
        pid = _get(row, "parent_station")
        facts.append(_sentence("location", f"parent of {stop_id}",
                               f"Parent station of {who}: {_who(stops, pid)}." if pid else
                               f"{_upper(who)} has no parent station.", pid or None, "",
                               (_ref("stops", row, "parent_station"),)))
        if not wheelchair_first:
            facts += _wheelchair_fact(stops, stop_id, row, parent)
        facts += _level_of(stops, feed, stop_id, row)
    return facts


def _level_of(index: dict[str, Row], feed: Feed, stop_id: str, row: Row) -> list[Fact]:
    level_id = _get(row, "level_id")
    if not level_id:
        return []
    level = _first_by(feed.rows("levels"), "level_id").get(level_id)
    detail = ""
    if level is not None:
        detail = "".join(f", {column} {_get(level, column)}" for column in ("level_index", "level_name")
                         if _get(level, column))
    return [_sentence("location", f"level of {stop_id}", f"Level of {_who(index, stop_id)}: level_id {level_id}{detail}.",
                      level_id, "", (_ref("stops", row, "level_id"),) + ((_ref("levels", level),) if level else ()))]


def _visit(feed: Feed, trip_id: str, stops: set[str], columns: tuple[str, str]) -> tuple[Row, str] | None:
    """The first visit of a trip at one of `stops` and its time in the first of `columns`, else in the second."""
    for _, row in _trip_stop_times(feed, trip_id):
        if _get(row, "stop_id") in stops:
            raw = _get(row, columns[0]) or _get(row, columns[1])
            return (row, raw) if parse_time(raw) is not None else None
    return None


def _pair_stops(feed: Feed, pair: PairBinding, record: Row | None) -> tuple[str, str] | None:
    """The stop of the incoming trip and the stop of the onward trip: those of the record, else the place the Context
    names (a station stands for its children), else a stop both trips visit."""
    if record is not None and _get(record, "from_stop_id") and _get(record, "to_stop_id"):
        return _get(record, "from_stop_id"), _get(record, "to_stop_id")
    if pair.station:
        return pair.station, pair.station
    common = sorted({_get(row, "stop_id") for _, row in _trip_stop_times(feed, pair.first)}
                    & {_get(row, "stop_id") for _, row in _trip_stop_times(feed, pair.second)} - {""})
    return (common[0], common[0]) if common else None


def _pair_facts(feed: Feed, pair: PairBinding) -> list[Fact]:
    """The record of `transfers.txt` for a pair of trips and the scheduled gap between the incoming arrival and the
    onward departure."""
    first, second = pair.first, pair.second
    who = f"trip {first} to trip {second}"
    children, index = _children_map(feed), stops_by_id(feed)
    rows = [row for row in feed.rows("transfers")
            if _get(row, "from_trip_id") == first and _get(row, "to_trip_id") == second]
    near = set(_descendants(children, pair.station)) if pair.station else set()
    record = next((row for row in rows if near & {_get(row, "from_stop_id"), _get(row, "to_stop_id")}),
                  rows[0] if rows else None)
    if record is None:
        text = (f"transfers.txt has no record for {who}." if feed.has("transfers") else
                f"The feed has no transfers.txt, so it has no record for {who}.")
        facts = [_sentence("transfer", f"transfer record of {who}", text, None, "", (_ref("transfers"),))]
    else:
        raw = _get(record, "transfer_type")
        code = raw or "0"
        given = _get(record, "min_transfer_time")
        min_key = ""
        if "min_transfer_time" not in record:
            minimum = "is not a column of the file"
        elif not given:
            minimum, min_key = "not given (the field is empty, which is not the same as 0 seconds)", "not given"
        elif (seconds := _int(given)) is None:
            minimum = f"is damaged ({given})"
        else:
            minimum, min_key = f"{seconds} {'second' if seconds == 1 else 'seconds'} (the field is given)", str(seconds)
        facts = [_sentence("transfer", f"transfer record of {who}",
                           f"transfers.txt record for {who} (row {record.get('_row', '?')}): transfer_type {code} = "
                           f"{meaning(TRANSFER_TYPE, code)}{'' if raw else ' (empty means 0)'}; min_transfer_time "
                           f"{minimum}.", int(code) if code.isdigit() else code, "",
                           (_ref("transfers", record, "transfer_type"), _ref("transfers", record, "min_transfer_time")),
                           keys=(code, min_key))]
    stops = _pair_stops(feed, pair, record)
    if stops is None:
        return facts
    arrive = _visit(feed, first, set(_descendants(children, stops[0])), ("arrival_time", "departure_time"))
    depart = _visit(feed, second, set(_descendants(children, stops[1])), ("departure_time", "arrival_time"))
    if arrive is None or depart is None:
        return facts
    gap = (parse_time(depart[1]) or 0) - (parse_time(arrive[1]) or 0)
    where_in, where_out = _who(index, _get(arrive[0], "stop_id")), _who(index, _get(depart[0], "stop_id"))
    place = f"at {where_in}" if where_in == where_out else f"between {where_in} and {where_out}"
    facts.append(_sentence("transfer", f"scheduled gap of {who}",
                           f"Scheduled gap {place}: trip {first} arrives at {arrive[1]} and trip {second} departs at "
                           f"{depart[1]}: {seconds_text(gap)}.", gap, "s",
                           (_ref("stop_times", arrive[0]), _ref("stop_times", depart[0])), keys=(str(gap),)))
    return facts


def _transfer(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    """The pairs of trips the Context names that the part is about first (their record and gap), then the transfers of
    the trips and the places of the part."""
    facts = [fact for pair in scope.trip_pairs[:2] for fact in _pair_facts(feed, pair)]
    rows = transfer_facts(feed, list(scope.stops[:3]), list(scope.trips[:3]), cfg.gtfs_fact_limit)
    # The type and the minimum time of a record are what a part asks for; the ids of the record come last.
    return facts + sorted(rows, key=lambda fact: fact.name.endswith(" fields"))


def _index_of(level: Row) -> float | None:
    try:
        return float(_get(level, "level_index"))
    except ValueError:
        return None


def _level(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    levels, stops = _first_by(feed.rows("levels"), "level_id"), stops_by_id(feed)
    subjects: list[tuple[str, str]] = [(f"level {level_id}", level_id) for level_id in scope.levels[:3]]
    for stop_id in scope.stops[:3]:
        level_id = _get(stops.get(stop_id, {}), "level_id")
        if level_id:
            subjects.append((_who(stops, stop_id), level_id))
    facts: list[Fact] = []
    for text, level_id in subjects:
        level = levels.get(level_id)
        if level is None:
            continue
        refs = (_ref("levels", level),)
        facts.append(_sentence("location", f"level {level_id}",
                               f"Level of {text}: level_id {level_id}, level_index {_get(level, 'level_index') or 'not given'}"
                               + (f", level_name {_get(level, 'level_name')}" if _get(level, "level_name") else "")
                               + ".", level_id, "", refs))
    seen: list[tuple[str, str]] = list(dict.fromkeys(subjects))
    for (first_text, first_id), (second_text, second_id) in list(combinations(seen, 2))[:_PAIR_LIMIT]:
        if first_id == second_id or first_id not in levels or second_id not in levels:
            continue
        first, second = _index_of(levels[first_id]), _index_of(levels[second_id])
        if first is None or second is None:
            continue
        diff = second - first
        way = "higher up" if diff > 0 else "lower down"
        facts.append(_sentence("location", f"level index difference between {first_id} and {second_id}",
                               f"Level index of {first_text} is {first:g} and of {second_text} is {second:g}: the "
                               f"difference (second minus first) is {diff:g}, so the second is "
                               f"{_plural(1, 'index step') if abs(diff) == 1 else f'{abs(diff):g} index steps'} "
                               f"{way} than the first (a higher level_index is higher up).", diff, "",
                               (_ref("levels", levels[first_id]), _ref("levels", levels[second_id]))))
    return facts


# ---------------------------------------------------------------- file_counts and feed_info

def _tokens(text: str, noise: frozenset[str]) -> set[str]:
    return {token for token in re.findall(r"\w+", text.lower()) if token not in noise and len(token) > 1}


def calendar_range_facts(feed: Feed) -> list[Fact]:
    """The latest end_date and the earliest start_date of calendar.txt as written and as a date, and how many of its
    services end on the latest one; a damaged or empty date is left out, and so is a feed with no readable one."""
    rows = [(row, _get(row, "service_id"), _get(row, "start_date"), _get(row, "end_date"))
            for row in feed.rows("calendar")]
    ends = [(_parse_date(end), end, row) for row, _, _, end in rows if _parse_date(end) is not None]
    starts = [(_parse_date(start), start, row) for row, _, start, _ in rows if _parse_date(start) is not None]
    facts: list[Fact] = []
    count: list[Fact] = []
    if ends:
        last, latest_raw, row = max(ends, key=lambda item: item[0])
        services = {service for _, service, _, end in rows if service and _parse_date(end) == last}
        total = {service for _, service, _, _ in rows if service}
        facts.append(_sentence("overview", "greatest end_date of calendar.txt",
                               f"calendar.txt ends no later than {latest_raw} ({last.isoformat()}): that is the greatest end_date among its services.",
                               last.isoformat(), "date", (_ref("calendar", row, "end_date"),),
                               keys=(latest_raw, last.isoformat())))
        count.append(_sentence("overview", "services of calendar.txt that end on the latest end_date",
                               f"{len(services)} of the {len(total)} services in calendar.txt end on {latest_raw}, "
                               "the latest end_date.", len(services), "count", (_ref("calendar", None, "end_date"),)))
    if starts:
        first, raw, row = min(starts, key=lambda item: item[0])
        facts.append(_sentence("overview", "earliest start_date in calendar.txt",
                               f"The earliest start_date in calendar.txt is {raw} ({first.isoformat()}).",
                               first.isoformat(), "date", (_ref("calendar", row, "start_date"),),
                               keys=(raw, first.isoformat())))
    return facts + count


def _calendar_first(feed: Feed, part: str, cfg: AnsweringSettings) -> list[Fact]:
    """The dates the calendar covers, when the part has a word for them."""
    return calendar_range_facts(feed) if has_words(part, cfg.gtfs_calendar_words) else []


def _file_counts(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    pool = list(dict.fromkeys(whole_feed_facts(feed, part, cfg) + overview_facts(feed, cfg.gtfs_overview_limit)))
    noise = frozenset(cfg.gtfs_menu_noise_words)
    wanted = _tokens(part, noise)
    scored: list[tuple[int, int, Fact]] = []
    for number, fact in enumerate(pool):
        if not fact.refs or fact.name.startswith(("agency ", "route ", "service ")):
            continue
        stem = fact.refs[0].file
        score = len(_tokens(fact.name, noise) & wanted) + (2 if stem in wanted else 0) \
            + (1 if _tokens(str(fact.value), noise) & wanted and fact.value is not None else 0)
        scored.append((-score, number, fact))
    scored.sort(key=lambda item: item[:2])
    return _calendar_first(feed, part, cfg) + _divided(
        feed, [say(feed, fact, fact.refs[0].file) for _, _, fact in scored], part, cfg)


_DIVISION = re.compile(r"^(?P<stem>[a-z_]+) with (?P<column>[a-z_]+) (?P<value>\S+)$")
_ALL_ROWS = "all rows in the file, not only active ones"


def _rows(number: int) -> str:
    return _plural(number, "row")


def _divided(feed: Feed, facts: list[Fact], part: str, cfg: AnsweringSettings) -> list[Fact]:
    """The counts of one coded field joined in one fact (value, meaning, number of rows; the total last) when they
    divide all the rows of the file; the counts of a whole file say that they count all its rows. Under
    family_value_guard_need "all" its keys are the counts of the categories in the order of the sentence, then the total
    (at most four, so the total drops from four categories on)."""
    groups: dict[tuple[str, str], list[Fact]] = {}
    for fact in facts:
        match = _DIVISION.match(fact.name)
        if match and fact.unit == "count" and isinstance(fact.value, int) and fact.refs:
            groups.setdefault((match["stem"], match["column"]), []).append(fact)
    joined: dict[tuple[str, str], Fact] = {}
    for (stem, column), members in groups.items():
        total = feed.count(stem)
        if sum(fact.value for fact in members) != total:
            continue
        parts = []
        for fact in members:
            value = _DIVISION.match(fact.name)["value"]
            meaning_ = fact.note.strip()
            parts.append(f"{value} ({meaning_}): {_rows(fact.value)}" if meaning_ else f"{value}: {_rows(fact.value)}")
        joined[stem, column] = _sentence("overview", f"rows of {stem}.txt by {column}",
                                         f"Rows of {stem}.txt by {column}: {'; '.join(parts)}; in all {_rows(total)}.",
                                         total, "count", tuple(ref for fact in members for ref in fact.refs[:1]),
                                         keys=(*(str(fact.value) for fact in members), str(total))
                                         if cfg.family_value_guard_need == "all" else ())
    result: list[Fact] = []
    for fact in facts:
        match = _DIVISION.match(fact.name)
        key = (match["stem"], match["column"]) if match else None
        if key in joined:
            if joined[key] is not None:
                result.append(joined[key])
                joined[key] = None
            continue
        if fact.name.startswith(("rows in ", "distinct ")) and fact.sentence.endswith("."):
            fact = replace(fact, sentence=f"{fact.sentence[:-1]} ({_ALL_ROWS}).")
        result.append(fact)
    return result


def _feed_info(feed: Feed, scope: Scope, part: str, cfg: AnsweringSettings) -> list[Fact]:
    pool = [fact for fact in overview_facts(feed, cfg.gtfs_overview_limit)
            if fact.name.startswith(("agency ", "earliest calendar", "latest calendar"))]
    info = [fact for fact in _row_facts(feed, 1000) if fact.name.endswith("of feed_info")]
    calendar = calendar_range_facts(feed)
    return calendar + pool + info + _absence_facts(feed) if has_words(part, cfg.gtfs_calendar_words) else         pool + calendar + info + _absence_facts(feed)


# ---------------------------------------------------------------- the kinds the program is sure of

_SURE_MAX = 3
_NAME_WORD = re.compile(r"[a-z][a-z_]*")


def _feed_names(feed: Feed, text: str) -> set[str]:
    """The files and the fields of the feed that `text` names: a file written as "name.txt", or a name with an underscore
    (a plain word such as "trips" or "monday" is not a name)."""
    fields = {column for rows in feed.tables.values() for column in (rows[0] if rows else ()) if "_" in column}
    known = (fields | {stem for stem in feed.tables if "_" in stem})
    written = {stem for stem in re.findall(r"([a-z][a-z_]*)\.txt", text.lower()) if stem in feed.tables}
    return (set(_NAME_WORD.findall(text.lower())) & known) | written


def _same_station(index: Mapping[str, Row], first: str, second: str) -> bool:
    def root(stop: str) -> str:
        return _get(index.get(stop, {}), "parent_station") or stop
    return root(first) == root(second)


def sure_kinds_of(feed: Feed, found: Mentions, cfg: AnsweringSettings, part: str,
                  earlier: Sequence[str] = ()) -> list[str]:
    """The kinds of facts the entities a part names make sure it needs, best first, at most three: a trip (its times,
    the transfer of a pair, its flags), a date (the line or the station of it, then the date), two locations of one
    station, one location alone, a file or a field of the feed, a transfer or a time with a buffer; nothing at all, the
    feed's own facts. A part that names no place, trip or line takes those of the whole question and its Context; the
    dates of the Context it always takes when it names none."""
    part = normalize(part)
    focus = entity_text(feed, found, cfg, part, earlier)
    own = part_mentions(feed, focus, cfg, found.anchors, found.aliases)
    chosen = tuple(item.trip for item in select_trips(found.trip_bindings, focus, cfg))
    names = _feed_names(feed, part)
    subjects = bool(own.stops or own.trips or own.routes or chosen)
    stops, trips, routes = ((own.stops, own.trips or chosen, own.routes) if subjects
                            else (found.stops, found.trips, found.routes))
    dates = own.dates or part_holidays(feed, found, part, cfg) or found.dates
    kinds: list[str] = ["file_counts"] if names and not has_entities(own) else []
    if trips:
        kinds += ["trip_times", *(["transfer"] if len(trips) >= 2 else []), "flags"]
    named = has_words(part, cfg.gtfs_named_day_words)
    kinds += ["date_service"] * bool(dates or (named and exception_days(feed, cfg)))
    index = stops_by_id(feed)
    if len(stops) >= 2:
        if _same_station(index, stops[0], stops[1]) or has_words(part, cfg.gtfs_path_words):
            kinds.append("path_time")
        if _same_station(index, stops[0], stops[1]) or has_words(part, cfg.gtfs_distance_words):
            kinds.append("straight_distance")
    elif len(stops) == 1 and not dates and not trips and has_words(
            part, (*cfg.gtfs_bike_words, *cfg.gtfs_wheelchair_words, *cfg.gtfs_flag_words)):
        kinds += ["flags", "level"]
    flag_part = bool((own.stops or _anchor(feed, found, cfg, focus)) and not own.dates and not own.trips and has_words(
        part, (*cfg.gtfs_bike_words, *cfg.gtfs_wheelchair_words, *cfg.gtfs_flag_words)))
    kinds += ["flags"] * flag_part
    circle = bool(own.radii_m) and has_words(part, cfg.gtfs_within_words) and bool(stops or found.centre)
    if circle:
        kinds.append("straight_distance")
    if stops and own.wanted_types and has_words(part, cfg.gtfs_which_words):
        kinds += ["path_time"] * has_words(part, cfg.gtfs_path_words) + ["straight_distance"] * has_words(
            part, cfg.gtfs_distance_words)
    if has_words(part, cfg.gtfs_transfer_words):
        kinds.append("transfer")
    if own.times and (own.buffer_s is not None or has_words(part, cfg.gtfs_duration_words)):
        kinds.append("path_time")
    if not kinds and not names and not has_entities(own) and not has_entities(found):
        kinds.append("feed_info")
    kinds = list(dict.fromkeys(kinds))
    front = ["flags"] * flag_part
    front += ["transfer"] * bool(found.trip_pairs and has_words(part, cfg.gtfs_transfer_words))
    front += ["trip_times"] * bool(trips and (own.times or dates or has_words(part, cfg.gtfs_clock_words)))
    front += ["straight_distance"] if circle or has_words(part, cfg.gtfs_distance_words) else ["path_time"] if has_words(part, cfg.gtfs_path_words) else []
    front = [kind for kind in front if kind in kinds]
    words = _kind_words(part, cfg)
    rest = sorted((kind for kind in kinds if kind not in front),
                  key=lambda kind: -len(words & _kind_words(_DESCRIPTIONS[kind], cfg)))
    chosen = (front + rest)[:_SURE_MAX]
    if "date_service" in chosen and "file_counts" not in chosen and has_words(part, cfg.gtfs_file_words):
        chosen.insert(chosen.index("date_service") + 1, "file_counts")
    return chosen[:_SURE_MAX]


def _kind_words(text: str, cfg: AnsweringSettings) -> set[str]:
    """The words of a text that tell what it is about: no noise words, a plural as its singular."""
    noise = set(cfg.gtfs_menu_noise_words)
    return {word[:-1] if len(word) > 3 and word.endswith("s") else word
            for word in re.findall(r"\w+", text.lower()) if word not in noise and len(word) > 1}


# ---------------------------------------------------------------- the entry

Maker = Callable[[Feed, Scope, str, AnsweringSettings], list[Fact]]
_MAKERS: dict[str, Maker] = {
    "path_time": _path_time, "straight_distance": _straight_distance, "trip_times": _trip_times,
    "date_service": _date_service, "flags": _flags, "transfer": _transfer, "level": _level,
    "file_counts": _file_counts, "feed_info": _feed_info,
}


_MAX_KEYS = 4


def _with_keys(fact: Fact) -> Fact:
    """`fact` with at most four key values, each written as it is in its sentence: those the maker gave, else its own
    value when the sentence writes it (a count, a code, an id, a date)."""
    keys = [key for key in dict.fromkeys(fact.keys) if key and key in fact.sentence]
    value = fact.value
    if not keys and value is not None and not isinstance(value, bool):
        forms = [str(value), f"{value:g}" if isinstance(value, float) else ""]
        keys = [next((form for form in forms if form and form in fact.sentence), "")]
    return replace(fact, keys=tuple(key for key in keys if key)[:_MAX_KEYS])


def facts_of_kind(feed: Feed, found: Mentions, cfg: AnsweringSettings, kind: str, part: str, limit: int,
                  picker: Callable[[Mentions], Picked], earlier: Sequence[str] = ()) -> list[Fact]:
    """At most `limit` facts of `kind` for `part`, most important first, each with its sentence; [] for an unknown
    kind, a missing file, or nothing to say. `picker` gives the optional call's reply for the part (asked only by the
    kinds that need it)."""
    kind = _ALIASES.get(kind, kind)
    maker = _MAKERS.get(kind)
    if maker is None or limit <= 0:
        return []
    part = normalize(part)
    picked = picker(part_mentions(feed, part, cfg, found.anchors, found.aliases)) if kind in USES_PICK else Picked()
    scope = make_scope(feed, found, entity_text(feed, found, cfg, part, earlier), cfg, picked)
    return [_with_keys(say(feed, fact)) for fact in maker(feed, scope, part, cfg)][:limit]
