"""Pathway facts of the GTFS fact sheet (family F01, experiment): the graph of pathways.txt, the shortest walking
time between locations (Dijkstra) for every set of pathway modes, the best entrance of a station, and the latest
start for a departure. Fields and enumerations are those of pathways.txt and stops.txt in the GTFS Schedule
reference (https://gtfs.org/schedule/reference/).

A pathway whose traversal_time is empty or damaged is not counted as a connection (the number of them is a fact).
A missing file or column and a damaged value leave that fact out; no function raises for the feed. Nothing here
knows an id, a name or a set of modes of a particular feed.
"""

import heapq
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import islice

from genai_skopje.gtfs.facts import PATHWAY_MODE, Fact, Feed, ModeSet, RowRef, meaning
from genai_skopje.gtfs.space import location_type_of, row_number, stops_by_id

_UNDIRECTED = " (undirected graph: every pathway usable both ways)"
_ALL_MODES = "all modes"


@dataclass(frozen=True)
class Leg:
    """One walk along a pathway, from `src` to `dst` (`reverse`: against the direction given in the file)."""
    pathway_id: str
    mode: int
    seconds: int
    src: str
    dst: str
    row: int | None
    reverse: bool = False


@dataclass(frozen=True)
class Path:
    seconds: int
    legs: tuple[Leg, ...]


@dataclass(frozen=True)
class Graph:
    """Usable connections by origin, for the directed use and for the undirected one; `unusable` counts the rows of
    pathways.txt that are not connections (no ids, no valid mode, empty or damaged traversal_time)."""
    directed: dict[str, tuple[Leg, ...]] = field(default_factory=dict)
    undirected: dict[str, tuple[Leg, ...]] = field(default_factory=dict)
    unusable: int = 0


def _whole(text: str) -> int | None:
    text = text.strip()
    return int(text) if text.isdigit() and text.isascii() else None


def build_graph(feed: Feed) -> Graph:
    """The graph of pathways.txt: from_stop_id to to_stop_id, and back only when is_bidirectional is 1; the weight
    is traversal_time in seconds (0 counts)."""
    directed: dict[str, list[Leg]] = {}
    undirected: dict[str, list[Leg]] = {}
    unusable = 0
    for row in feed.rows("pathways"):
        pathway_id, src, dst = row.get("pathway_id", ""), row.get("from_stop_id", ""), row.get("to_stop_id", "")
        mode, seconds = _whole(row.get("pathway_mode", "")), _whole(row.get("traversal_time", ""))
        if not (pathway_id and src and dst) or mode is None or seconds is None:
            unusable += 1
            continue
        number = row_number(row)
        forward = Leg(pathway_id, mode, seconds, src, dst, number)
        backward = Leg(pathway_id, mode, seconds, dst, src, number, reverse=True)
        directed.setdefault(src, []).append(forward)
        undirected.setdefault(src, []).append(forward)
        undirected.setdefault(dst, []).append(backward)
        if row.get("is_bidirectional", "").strip() == "1":
            directed.setdefault(dst, []).append(backward)

    def ordered(table: dict[str, list[Leg]]) -> dict[str, tuple[Leg, ...]]:
        return {key: tuple(sorted(legs, key=lambda leg: (leg.dst, leg.pathway_id, leg.reverse)))
                for key, legs in table.items()}

    return Graph(ordered(directed), ordered(undirected), unusable)


def shortest(graph: Graph, origin: str, target: str, modes: frozenset[int] | None, *,
             directed: bool = True) -> Path | None:
    """The quickest path from `origin` to `target` using only pathways of `modes` (None: every mode), or None when
    there is none. `directed=False` lets every pathway be walked both ways. Equal times resolve by id."""
    if origin == target:
        return Path(0, ())
    adjacency = graph.directed if directed else graph.undirected
    best: dict[str, int] = {origin: 0}
    came: dict[str, Leg] = {}
    queue: list[tuple[int, str]] = [(0, origin)]
    done: set[str] = set()
    while queue:
        seconds, node = heapq.heappop(queue)
        if node in done:
            continue
        done.add(node)
        if node == target:
            break
        for leg in adjacency.get(node, ()):
            if modes is not None and leg.mode not in modes:
                continue
            total = seconds + leg.seconds
            if leg.dst not in done and total < best.get(leg.dst, total + 1):
                best[leg.dst] = total
                came[leg.dst] = leg
                heapq.heappush(queue, (total, leg.dst))
    if target not in done:
        return None
    legs: list[Leg] = []
    node = target
    while node != origin:
        leg = came[node]
        legs.append(leg)
        node = leg.src
    return Path(best[target], tuple(reversed(legs)))


# A set of modes as the facts name it: (label, modes or None for every mode).
_Set = tuple[str, frozenset[int] | None]


def _label(mode_set: ModeSet) -> str:
    parts = ", ".join(f"{mode} {meaning(PATHWAY_MODE, str(mode))}" for mode in sorted(mode_set.modes))
    return f"{mode_set.name} [{parts}]"


def _sets(mode_sets: Sequence[ModeSet]) -> list[_Set]:
    return [(_ALL_MODES, None)] + [(_label(item), item.modes) for item in mode_sets]


def _path_refs(path: Path) -> tuple[RowRef, ...]:
    return tuple(RowRef("pathways", leg.row, "traversal_time") for leg in path.legs if leg.row is not None)


def _time_fact(origin: str, target: str, label: str, path: Path | None, suffix: str) -> Fact:
    if path is None:
        return Fact("route", f"no path from {origin} to {target} with modes {label}{suffix}", None, "s")
    return Fact("route", f"shortest time from {origin} to {target} with modes {label}{suffix}", path.seconds, "s",
                _path_refs(path), f"{len(path.legs)} pathways")


def _leg_facts(origin: str, target: str, label: str, path: Path, suffix: str, topic: str = "route") -> list[Fact]:
    facts = []
    for number, leg in enumerate(path.legs, start=1):
        kind = meaning(PATHWAY_MODE, str(leg.mode))
        refs = (RowRef("pathways", leg.row, "traversal_time"),) if leg.row is not None else ()
        facts.append(Fact(topic, f"leg {number} of the shortest path from {origin} to {target} with modes "
                                 f"{label}: pathway {leg.pathway_id} from {leg.src} to {leg.dst}, mode {leg.mode} "
                                 f"({kind}){suffix}", leg.seconds, "s", refs,
                          "walked against its direction" if leg.reverse else ""))
    return facts


def _root(index: dict[str, dict[str, str]], stop_id: str) -> str:
    """The topmost parent_station of a location (itself when it has none), safe against cycles."""
    seen = {stop_id}
    current = stop_id
    while True:
        parent = index.get(current, {}).get("parent_station", "")
        if not parent or parent in seen or parent not in index:
            return current
        seen.add(parent)
        current = parent


def _entrances(index: dict[str, dict[str, str]], stop_id: str) -> list[str]:
    """Entrances (location_type 2) of the station of a platform, stop or boarding area; [] for other locations."""
    row = index.get(stop_id)
    if row is None or location_type_of(row) not in (0, 4):
        return []
    root = _root(index, stop_id)
    return sorted(other for other, item in index.items()
                  if location_type_of(item) == 2 and _root(index, other) == root and other != root)


def _best_entrance(graph: Graph, entrances: Sequence[str], target: str, modes: frozenset[int] | None,
                   directed: bool) -> tuple[str, Path] | None:
    best: tuple[str, Path] | None = None
    for entrance in entrances:
        path = shortest(graph, entrance, target, modes, directed=directed)
        if path is not None and (best is None or path.seconds < best[1].seconds):
            best = (entrance, path)
    return best


def _route_iter(feed: Feed, graph: Graph, stops: Sequence[str], sets: list[_Set], directed: bool) -> Iterator[Fact]:
    suffix = "" if directed else _UNDIRECTED
    index = stops_by_id(feed)
    given = sorted(set(stops))
    for first, second in ((a, b) for i, a in enumerate(given) for b in given[i + 1:]):
        for origin, target in ((first, second), (second, first)):
            for label, modes in sets:
                path = shortest(graph, origin, target, modes, directed=directed)
                yield _time_fact(origin, target, label, path, suffix)
                if path is not None:
                    yield from _leg_facts(origin, target, label, path, suffix)
    for target in given:
        entrances = _entrances(index, target)
        if not entrances:
            continue
        for label, modes in sets:
            paths = [(e, shortest(graph, e, target, modes, directed=directed)) for e in entrances]
            reached = [(e, p) for e, p in paths if p is not None]
            if not reached:
                yield Fact("route", f"no path from any entrance of the station to {target} with modes "
                                    f"{label}{suffix}", None, "s")
                continue
            for entrance, path in reached:
                yield _time_fact(entrance, target, label, path, suffix)
            best = min(p.seconds for _, p in reached)
            tied = [e for e, p in reached if p.seconds == best]
            winner = tied[0]
            yield Fact("route", f"best entrance to {target} with modes {label}{suffix}", ", ".join(tied), "",
                       _path_refs(dict(reached)[winner]),
                       f"{best} s" + (f"; {len(tied)} tied" if len(tied) > 1 else ""))
            yield from _leg_facts(winner, target, label, dict(reached)[winner], suffix)


def route_facts(feed: Feed, stops: Sequence[str], mode_sets: Sequence[ModeSet], limit: int) -> list[Fact]:
    """The shortest walking time between every pair of the given locations (both ways), from every entrance to a
    given platform, stop or boarding area, and the best entrance, each for every mode set (all modes first) and
    along the directions of the pathways, then again on the undirected graph for comparison."""
    if limit <= 0:
        return []
    graph = build_graph(feed)
    sets = _sets(mode_sets)

    def generate() -> Iterator[Fact]:
        if graph.unusable:
            yield Fact("route", "pathways not counted as connections (empty or invalid traversal_time, or other "
                                "damaged fields)", graph.unusable, "count", (RowRef("pathways"),))
        yield from _route_iter(feed, graph, stops, sets, True)
        yield from _route_iter(feed, graph, stops, sets, False)

    return list(islice(generate(), limit))


def parse_time(text: str) -> int | None:
    """Seconds of a GTFS time "H:MM:SS" or "HH:MM:SS" (hours may be 24 or more), or None when it is damaged."""
    match = re.fullmatch(r"(\d{1,3}):([0-5]\d):([0-5]\d)", text.strip())
    if match is None:
        return None
    hours, minutes, seconds = (int(part) for part in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def format_time(total: int) -> str:
    """"HH:MM:SS" of a number of seconds; a negative number is shown with a leading minus."""
    sign = "-" if total < 0 else ""
    hours, rest = divmod(abs(total), 3600)
    return f"{sign}{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"


def departure_facts(feed: Feed, origin: str | None, target: str, mode_set: ModeSet | None, depart_at: str,
                    buffer_s: int) -> list[Fact]:
    """The time needed to walk from `origin` to `target` plus a buffer, and the latest start for being there at
    `depart_at`. With no origin the best entrance of the station of `target` is the start."""
    departure = parse_time(depart_at)
    if departure is None or buffer_s < 0:
        return []
    graph = build_graph(feed)
    label, modes = (_ALL_MODES, None) if mode_set is None else (_label(mode_set), mode_set.modes)
    if origin is None:
        entrances = _entrances(stops_by_id(feed), target)
        if not entrances:
            return [Fact("departure", f"no entrance (location_type 2) found for the station of {target}", None)]
        best = _best_entrance(graph, entrances, target, modes, True)
        if best is None:
            return [Fact("departure", f"no path from any entrance of the station to {target} with modes {label}",
                         None, "s")]
        origin, path = best
    else:
        found = shortest(graph, origin, target, modes)
        if found is None:
            return [Fact("departure", f"no path from {origin} to {target} with modes {label}", None, "s")]
        path = found
    needed = path.seconds + buffer_s
    latest = departure - needed
    note = f"walking {path.seconds} s plus a buffer of {buffer_s} s"
    refs = _path_refs(path)
    facts = [Fact("departure", f"walking time from {origin} to {target} with modes {label}", path.seconds, "s", refs),
             Fact("departure", f"time needed from {origin} to {target} with a buffer of {buffer_s} s", needed, "s",
                  refs, note),
             Fact("departure", f"latest start from {origin} to be at {target} by {format_time(departure)}",
                  format_time(latest), "time", refs,
                  note + ("; before 00:00:00: the start falls on the day before the service day"
                          if latest < 0 else ""))]
    return facts + _leg_facts(origin, target, label, path, "", "departure")
