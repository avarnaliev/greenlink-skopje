"""Space facts of the GTFS fact sheet (family F01, experiment): the geodesic distance on the WGS84 ellipsoid, the
distance between given locations, the nearest location of a type in the same station, and the locations within a
radius. Fields are those of stops.txt in the GTFS Schedule reference (https://gtfs.org/schedule/reference/).

Nothing here knows an id, a name or a coordinate of a particular feed. A missing file or column, a location without
coordinates and a damaged coordinate leave that fact out; no function raises for the feed.
"""

import math
from collections.abc import Sequence
from itertools import combinations

from genai_skopje.gtfs.facts import (DEFAULT_DISTANCE_DECIMALS, LOCATION_TYPE, ROW_KEY, Fact, Feed, Row, RowRef,
                                     meaning)

WGS84_A = 6378137.0
WGS84_F = 1 / 298.257223563
_TOLERANCE = 1e-12
_MAX_ITERATIONS = 200


def geodesic_m(lat1: float, lon1: float, lat2: float, lon2: float, *, a: float = WGS84_A,
               f: float = WGS84_F) -> float:
    """The length in metres of the geodesic between two points (degrees) on the ellipsoid of semi-major axis `a`
    and flattening `f`: Vincenty's inverse formula (Vincenty 1975, Survey Review 23(176)), accurate to well under
    a millimetre. Raises ValueError for a value that is not finite or when the iteration does not converge (nearly
    antipodal points); the caller then leaves the fact out."""
    if not all(math.isfinite(v) for v in (lat1, lon1, lat2, lon2)):
        raise ValueError("coordinates must be finite")
    if abs(lat1) > 90 or abs(lat2) > 90:
        raise ValueError("latitude out of range")
    b = (1 - f) * a
    big_l = math.radians(lon2 - lon1)
    u1 = math.atan((1 - f) * math.tan(math.radians(lat1)))
    u2 = math.atan((1 - f) * math.tan(math.radians(lat2)))
    sin_u1, cos_u1 = math.sin(u1), math.cos(u1)
    sin_u2, cos_u2 = math.sin(u2), math.cos(u2)
    lam = big_l
    for _ in range(_MAX_ITERATIONS):
        sin_lam, cos_lam = math.sin(lam), math.cos(lam)
        sin_sigma = math.hypot(cos_u2 * sin_lam, cos_u1 * sin_u2 - sin_u1 * cos_u2 * cos_lam)
        if sin_sigma == 0.0:
            return 0.0
        cos_sigma = sin_u1 * sin_u2 + cos_u1 * cos_u2 * cos_lam
        sigma = math.atan2(sin_sigma, cos_sigma)
        sin_alpha = cos_u1 * cos_u2 * sin_lam / sin_sigma
        cos_sq_alpha = 1 - sin_alpha ** 2
        cos_2sm = cos_sigma - 2 * sin_u1 * sin_u2 / cos_sq_alpha if cos_sq_alpha != 0 else 0.0
        c = f / 16 * cos_sq_alpha * (4 + f * (4 - 3 * cos_sq_alpha))
        lam_next = big_l + (1 - c) * f * sin_alpha * (
            sigma + c * sin_sigma * (cos_2sm + c * cos_sigma * (-1 + 2 * cos_2sm ** 2)))
        if abs(lam_next) > math.pi:
            raise ValueError("no convergence: nearly antipodal points")
        done = abs(lam_next - lam) < _TOLERANCE
        lam = lam_next
        if done:
            break
    else:
        raise ValueError("no convergence: nearly antipodal points")
    u_sq = cos_sq_alpha * (a * a - b * b) / (b * b)
    big_a = 1 + u_sq / 16384 * (4096 + u_sq * (-768 + u_sq * (320 - 175 * u_sq)))
    big_b = u_sq / 1024 * (256 + u_sq * (-128 + u_sq * (74 - 47 * u_sq)))
    delta = big_b * sin_sigma * (cos_2sm + big_b / 4 * (
        cos_sigma * (-1 + 2 * cos_2sm ** 2)
        - big_b / 6 * cos_2sm * (-3 + 4 * sin_sigma ** 2) * (-3 + 4 * cos_2sm ** 2)))
    return b * big_a * (sigma - delta)


def stops_by_id(feed: Feed) -> dict[str, Row]:
    """stops.txt rows by stop_id; the first row wins for a repeated id; a row without an id is left out."""
    index: dict[str, Row] = {}
    for row in feed.rows("stops"):
        stop_id = row.get("stop_id", "")
        if stop_id and stop_id not in index:
            index[stop_id] = row
    return index


def location_type_of(row: Row) -> int | None:
    """location_type of a stops row: empty means 0; a damaged value is None."""
    text = row.get("location_type", "").strip()
    if not text:
        return 0
    try:
        return int(text)
    except ValueError:
        return None


def coordinates(row: Row) -> tuple[float, float] | None:
    """(lat, lon) of a stops row, or None when one is missing, not a number or out of range."""
    try:
        lat = float(row.get("stop_lat", ""))
        lon = float(row.get("stop_lon", ""))
    except ValueError:
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)) or abs(lat) > 90 or abs(lon) > 180:
        return None
    return lat, lon


def row_number(row: Row) -> int | None:
    try:
        return int(row.get(ROW_KEY, ""))
    except ValueError:
        return None


def station_key(row: Row) -> str:
    """The station of a location for grouping: its parent_station, or its own id when it has none."""
    return row.get("parent_station", "") or row.get("stop_id", "")


def _distance(origin: Row, other: Row) -> float | None:
    first, second = coordinates(origin), coordinates(other)
    if first is None or second is None:
        return None
    try:
        return geodesic_m(*first, *second)
    except ValueError:
        return None


def _coordinate_refs(*rows: Row) -> tuple[RowRef, ...]:
    refs = []
    for row in rows:
        number = row_number(row)
        if number is not None:
            refs.append(RowRef("stops", number, "stop_lat"))
            refs.append(RowRef("stops", number, "stop_lon"))
    return tuple(refs)


def distance_facts(feed: Feed, stops: Sequence[str], decimals: int | None, limit: int) -> list[Fact]:
    """The distance in metres between every pair of the given locations that both have coordinates, rounded to
    `decimals` (None: DEFAULT_DISTANCE_DECIMALS), the value to the millimetre in the note."""
    places = DEFAULT_DISTANCE_DECIMALS if decimals is None else decimals
    index = stops_by_id(feed)
    facts: list[Fact] = []
    for first, second in combinations(sorted(set(stops)), 2):
        if len(facts) >= limit:
            break
        if first not in index or second not in index:
            continue
        meters = _distance(index[first], index[second])
        if meters is None:
            continue
        facts.append(Fact("distance", f"distance between {first} and {second} on the WGS84 ellipsoid",
                          round(meters, places), "m", _coordinate_refs(index[first], index[second]),
                          f"unrounded {meters:.3f} m"))
    return facts


def nearest_facts(feed: Feed, stop_id: str, location_type: int, limit: int, decimals: int | None = None) -> list[Fact]:
    """The distance from a location to every other location of `location_type` in the same station, ascending,
    after one fact for the nearest (or the tied nearest) one; distances rounded to `decimals` (None: the default)."""
    places = DEFAULT_DISTANCE_DECIMALS if decimals is None else decimals
    index = stops_by_id(feed)
    origin = index.get(stop_id)
    if origin is None or coordinates(origin) is None or limit <= 0:
        return []
    key = station_key(origin)
    kind = f"{location_type} ({meaning(LOCATION_TYPE, str(location_type))})"
    found: list[tuple[float, str, Row]] = []
    for other_id, other in index.items():
        if other_id == stop_id or location_type_of(other) != location_type or station_key(other) != key:
            continue
        meters = _distance(origin, other)
        if meters is not None:
            found.append((meters, other_id, other))
    if not found:
        return [Fact("distance", f"no location of location_type {kind} with coordinates in the station {key} "
                                 f"of {stop_id}", None, "", (RowRef("stops"),))]
    found.sort(key=lambda item: (item[0], item[1]))
    best = round(found[0][0], 3)
    tied = [item for item in found if round(item[0], 3) == best]
    facts = [Fact("distance", f"nearest location of location_type {kind} to {stop_id} in the station {key}",
                  ", ".join(item[1] for item in tied), "",
                  _coordinate_refs(origin, *(item[2] for item in tied)),
                  f"at {found[0][0]:.3f} m" + (f"; {len(tied)} tied" if len(tied) > 1 else ""))]
    for meters, other_id, other in found:
        facts.append(Fact("distance", f"distance from {stop_id} to {other_id} (location_type {kind})",
                          round(meters, places), "m", _coordinate_refs(origin, other),
                          f"unrounded {meters:.3f} m"))
    return facts[:limit]


def _type_order(text: str) -> tuple[bool, int, str]:
    numeric = text.lstrip("-").isdigit()
    return (not numeric, int(text) if numeric else 0, text)


def radius_facts(feed: Feed, stop_id: str, radius_m: float, limit: int) -> list[Fact]:
    """How many locations lie within `radius_m` metres of a location (a distance equal to the radius counts): in
    all, per location_type, and how many different stations they belong to."""
    origin = stops_by_id(feed).get(stop_id)
    if origin is None or coordinates(origin) is None or not math.isfinite(radius_m) or radius_m < 0:
        return []
    inside: list[Row] = []
    for row in feed.rows("stops"):
        meters = _distance(origin, row)
        if meters is not None and meters <= radius_m:
            inside.append(row)
    where = f"within {radius_m:g} m of {stop_id}"
    refs = _coordinate_refs(origin) + (RowRef("stops"),)
    others = [row for row in inside if row.get("stop_id", "") != stop_id]
    facts = [Fact("distance", f"locations {where}, including {stop_id}", len(inside), "count", refs),
             Fact("distance", f"locations {where}, without {stop_id}", len(others), "count", refs)]
    per_type: dict[str, int] = {}
    for row in inside:
        kind = row.get("location_type", "").strip() or "0"
        per_type[kind] = per_type.get(kind, 0) + 1
    for kind in sorted(per_type, key=_type_order):
        facts.append(Fact("distance",
                          f"locations of location_type {kind} ({meaning(LOCATION_TYPE, kind)}) {where}, "
                          f"including {stop_id}", per_type[kind], "count", refs))
    keys = {station_key(row) for row in inside}
    facts.append(Fact("distance", f"different stations of the locations {where}, including {stop_id}", len(keys),
                      "count", refs))
    return facts[:max(limit, 0)]


def circle_facts(feed: Feed, stop_id: str, radius_m: float, id_limit: int, centre: str) -> list[Fact]:
    """The records of stops.txt within `radius_m` metres of a location, the centre included and a distance equal to
    the radius counted, as sentences: how many with the centre and without it, how many are a stop or a platform
    (location_type 0 or empty), how many different station keys (parent_station, or the own stop_id when there is no
    parent) those have, and the ids in file order, at most `id_limit`. `centre` is how the sentences call the centre.
    [] for an unknown centre, one without coordinates, or a radius that is negative or not finite."""
    origin = stops_by_id(feed).get(stop_id)
    if origin is None or coordinates(origin) is None or not math.isfinite(radius_m) or radius_m < 0:
        return []
    inside = [row for row in feed.rows("stops")
              if (meters := _distance(origin, row)) is not None and meters <= radius_m]
    where = f"within {radius_m:g} m of {stop_id}"
    said = f"within {radius_m:g} metres of {centre}"
    refs = _coordinate_refs(origin) + (RowRef("stops"),)
    others = [row for row in inside if row.get("stop_id", "") != stop_id]
    places = [row for row in inside if location_type_of(row) == 0]
    keys = {station_key(row) for row in places}
    ids = [row.get("stop_id", "") for row in inside]
    shown = ", ".join(ids[:max(id_limit, 0)])
    cut = f" (the first {min(len(ids), max(id_limit, 0))} of {len(ids)})" if len(ids) > max(id_limit, 0) else ""
    return [
        Fact("distance", f"locations {where}, including {stop_id}", len(inside), "count", refs, "",
             f"Number of locations of stops.txt {said}, including itself: {len(inside)}."),
        Fact("distance", f"locations {where}, without {stop_id}", len(others), "count", refs, "",
             f"Number of locations of stops.txt {said}, without itself: {len(others)} "
             f"(a distance of exactly {radius_m:g} metres counts as inside)."),
        Fact("distance", f"stops or platforms {where}, including {stop_id}", len(places), "count", refs, "",
             f"Number of those records that are stops or platforms (location_type 0 or empty): {len(places)}."),
        Fact("distance", f"different station keys of the stops or platforms {where}", len(keys), "count", refs, "",
             f"Number of different station keys (parent_station, or the own stop_id when it has none) among those "
             f"stops or platforms: {len(keys)}."),
        Fact("distance", f"ids of the locations {where}", shown, "", refs, f"{len(ids)} in all",
             f"Ids of the records {said}: {shown or 'none'}{cut}."),
    ]
