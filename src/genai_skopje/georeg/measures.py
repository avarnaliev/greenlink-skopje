"""The geometric kinds of the georeg family: footprints, distances between markers, the gap and overlap of two
footprints, a selection by conditions, the best pair under a cap and the solar screen chain. Every function has the
signature `(extract, q, p, text, words) -> list[Fact]` and is registered in kinds.DISPATCH.

The program computes every area, sum, mean, distance, product and selection in the planar projection of the CRS the
Context names. The code must be in the verified CRS table of the project as a projected CRS in metres, the data of the
extract must be lon/lat of one geographic CRS, and the conic parameters of the code must be in projections.toml; if
anything of this fails there is no geometric fact (nothing is guessed). A
sentence holds finished values, rounded only when written to the decimals of the Context (hectares to their own),
always with exactly that many digits. The shape and the marker of every building are projected once per extract and
code. No value of a particular extract is known here.
"""

import math
import re
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from collections.abc import Mapping, Sequence

from genai_skopje.georeg.entities import COUNT, M2, Mentions, cue, ordered_stems, stem, stems_of
from genai_skopje.georeg.geometry import (XY, Shape, distance, hole_count, holes_area, overlap_area, point_shape_gap,
                                       project_geometry, projection, shape_area, shape_gap)
from genai_skopje.georeg.load import Building, Extract
from genai_skopje.georeg.render import Fact, at, by_round, fact, fixed, has, listing, percent, plural, whole
from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE
from genai_skopje.georeg.words import Words

_OP_TEXT = {">": "more than", ">=": "at least", "<": "fewer than", "<=": "at most", "==": "exactly"}
_HECTARE = 10000.0
_CACHE_SIZE = 4
_SIZES = (2, 3)


@dataclass(frozen=True)
class Projected:
    """What a building gives to the geometric kinds: its shape in metres, the point of a point shape and the marker."""
    kind: str
    shape: Shape
    shape_point: XY | None
    marker: XY | None


@dataclass(frozen=True)
class _Ctx:
    epsg: int  # the code the Context names, as written
    shapes: Mapping[str, Projected]
    decimals: int
    hectare_decimals: int


# Projected buildings by (id of the extract, EPSG code); the entry holds the extract so an id cannot be reused.
_projected: dict[tuple[int, str], tuple[Extract, Mapping[str, Projected]]] = {}


def _project_all(extract: Extract, canon: str) -> Mapping[str, Projected] | None:
    """Every building projected with the conic of a canonical CRS code, None when the data file has none."""
    project = projection(canon)
    if project is None:
        return None
    key = (id(extract), canon)
    entry = _projected.get(key)
    if entry is not None and entry[0] is extract:
        return entry[1]
    out: dict[str, Projected] = {}
    for item in extract.buildings:
        geometry = item.shape or item.feature_geometry or {}
        kind, shape, point = project_geometry(geometry, project)
        marker = project(*item.point) if item.point else None
        out[item.rnb_id] = Projected(kind, shape, point, marker)
    if len(_projected) >= _CACHE_SIZE:
        _projected.pop(next(iter(_projected)))
    _projected[key] = (extract, out)
    return out


def _context(extract: Extract, q: Mentions, p: Mentions, w: Words) -> _Ctx | None:
    code = p.epsg or q.epsg
    entry = VERIFIED_CRS_TABLE.get(f"EPSG:{code}") if code else None
    if entry is None or entry.kind != "projected" or entry.unit != "metre" or not extract.geographic:
        return None
    shapes = _project_all(extract, entry.canon)
    return None if shapes is None else _Ctx(code, shapes, q.decimals, q.hectare_decimals)


def footprint_of(extract: Extract, q: Mentions, p: Mentions, rnb_id: str, w: Words) -> tuple[float, int] | None:
    """The footprint of a building in m² and the code it is measured in (the Context's), None without a polygon or
    without a usable CRS."""
    ctx = _context(extract, q, p, w)
    found = ctx.shapes.get(rnb_id) if ctx else None
    return (shape_area(found.shape), ctx.epsg) if found and found.shape else None


def _anchors(extract: Extract, q: Mentions, p: Mentions, with_addresses: bool) -> list[Building]:
    """The buildings a part is about: its own ids, else the question's; with addresses, the buildings of the address
    mentions follow the ids."""
    def pick(found: Mentions) -> tuple[str, ...]:
        ids = list(found.buildings)
        if with_addresses:
            ids += [item for mention in found.addresses for item in mention.buildings]
        return tuple(dict.fromkeys(item for item in ids if item in extract.by_id))
    return [extract.by_id[item] for item in pick(p) or pick(q)]


def _written(value: float) -> str:
    """A number as a person writes it: no forced decimals."""
    return f"{value:.10g}"


def _m2(value: float, ctx: _Ctx) -> str:
    return f"{fixed(value, ctx.decimals)} m²"


def _metres(value: float, ctx: _Ctx) -> str:
    return f"{fixed(value, ctx.decimals)} m"


def _and(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


# ---------------------------------------------------------------- footprint, footprints


def footprint(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """One building's footprint, its holes and the footprint in hectares."""
    ctx = _context(extract, q, p, w)
    if ctx is None:
        return []
    hole_cue = cue(stems_of(text), w.hole_words)
    groups = []
    for item in _anchors(extract, q, p, False)[:w.max_buildings]:
        found = ctx.shapes[item.rnb_id]
        rows = at(extract, item, "shape")
        if not found.shape:
            what = "a Point shape" if found.kind == "Point" else "no polygon shape"
            groups.append([fact(f"footprint of {item.rnb_id}", "none",
                                f"Building {item.rnb_id} has {what}; no footprint area is computed.", rows,
                                keys=("no footprint area",))])
            continue
        area, holes, count = shape_area(found.shape), holes_area(found.shape), hole_count(found.shape)
        main = fact(f"footprint of {item.rnb_id}", fixed(area, ctx.decimals),
                    f"The footprint of building {item.rnb_id} is {_m2(area, ctx)} in EPSG:{ctx.epsg} (shape "
                    f"{found.kind}, holes excluded).", rows, keys=(fixed(area, ctx.decimals),))
        if count:
            hole = fact(f"holes of {item.rnb_id}", fixed(holes, ctx.decimals),
                        f"The outline of building {item.rnb_id} has {plural(count, 'hole')} with "
                        f"{_m2(holes, ctx)} in all; the outer ring alone gives {_m2(area + holes, ctx)}, "
                        f"{_m2(holes, ctx)} more than the footprint.", rows,
                        keys=(fixed(holes, ctx.decimals), fixed(area + holes, ctx.decimals)))
        else:
            hole = fact(f"holes of {item.rnb_id}", 0,
                        f"The outline of building {item.rnb_id} has no hole; its outer ring has the same area "
                        f"{_m2(area, ctx)}.", rows, keys=("no hole", fixed(area, ctx.decimals)))
        hectares = fact(f"footprint of {item.rnb_id} in hectares", fixed(area / _HECTARE, ctx.hectare_decimals),
                        f"The footprint of building {item.rnb_id} is {fixed(area / _HECTARE, ctx.hectare_decimals)} "
                        f"ha in EPSG:{ctx.epsg}.", rows, keys=(fixed(area / _HECTARE, ctx.hectare_decimals),))
        groups.append([hole, main, hectares] if hole_cue else [main, hole, hectares])
    return by_round(groups)


def footprints(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The footprints of all buildings: coverage, mean, total, largest and smallest of those with a polygon."""
    ctx = _context(extract, q, p, w)
    if ctx is None or not extract.buildings:
        return []
    areas = [(item, shape_area(ctx.shapes[item.rnb_id].shape)) for item in extract.buildings
             if ctx.shapes[item.rnb_id].shape]
    left = [item for item in extract.buildings if not ctx.shapes[item.rnb_id].shape]
    total_buildings, n, k = len(extract.buildings), len(areas), len(left)
    d = ctx.decimals
    what = ("only a point shape" if all(ctx.shapes[item.rnb_id].kind == "Point" for item in left)
            else "no polygon shape")
    leave = (f"; {k} {has(k)} {what}: {listing([item.rnb_id for item in left], w.list_limit)}" if k
             else "; none has only a point shape")
    coverage = fact("coverage of footprints", n,
                    f"{n} of the {total_buildings} buildings have a polygon shape "
                    f"({percent(n / total_buildings, d)}){leave}.", whole(extract),
                    keys=(fixed(n / total_buildings * 100, d), str(k), *(item.rnb_id for item in left[:2])))
    if not n:
        return [coverage]
    total = math.fsum(area for _, area in areas)
    mean = fact("mean footprint", fixed(total / n, d),
                f"Average polygon area over {n} measured buildings: {_m2(total / n, ctx)} (divisor "
                f"{n}; {k} without polygon geometry excluded).", whole(extract),
                keys=(fixed(total / n, d), str(n)))
    summed = fact("total footprint", fixed(total, d),
                  f"Combined polygon area across {n} measured buildings: {_m2(total, ctx)} = "
                  f"{fixed(total / _HECTARE, ctx.hectare_decimals)} ha (interior rings subtracted).", whole(extract),
                  keys=(fixed(total / _HECTARE, ctx.hectare_decimals), fixed(total, d)))
    big = max(areas, key=lambda row: row[1])
    small = min(areas, key=lambda row: row[1])
    largest = fact("largest footprint", fixed(big[1], d),
                   f"The largest footprint is building {big[0].rnb_id} with {_m2(big[1], ctx)}.",
                   at(extract, big[0], "shape"), keys=(big[0].rnb_id, fixed(big[1], d)))
    smallest = fact("smallest footprint", fixed(small[1], d),
                    f"The smallest footprint is building {small[0].rnb_id} with {_m2(small[1], ctx)}.",
                    at(extract, small[0], "shape"), keys=(small[0].rnb_id, fixed(small[1], d)))
    found = stems_of(text)
    sequence = ordered_stems(text)
    guarded = {stem(item) for item in w.mean_guarded_words}
    follow = {stem(item) for item in w.mean_follow_words}
    determiners = {"the", "a", "its", "their"}
    near_mean = sum(
        item in guarded and (bool(follow & set(sequence[number + 1:number + 4]))
                             or (number > 0 and sequence[number - 1] in determiners))
        for number, item in enumerate(sequence))

    def score(words: Sequence[str]) -> int:
        return len({stem(item) for item in words} & found)
    scores = [(coverage, score(w.coverage_agg_words)), (mean, score(w.mean_agg_words) + bool(near_mean)),
              (summed, score(w.total_agg_words)), (largest, score(w.largest_agg_words)),
              (smallest, score(w.smallest_agg_words))]
    # Most cue words first; when a specific aggregate ties with coverage on a non-zero score, the specific aggregate
    # leads; when no cue matches, coverage stays first.
    return [item for item, _ in sorted(scores, key=lambda row: (-row[1], row[1] > 0 and row[0] is coverage))]


# ---------------------------------------------------------------- distances, geometry_pair


def _markers(ctx: _Ctx, extract: Extract) -> list[tuple[Building, XY]]:
    return [(item, ctx.shapes[item.rnb_id].marker) for item in extract.buildings
            if ctx.shapes[item.rnb_id].marker is not None]


def _no_marker(item: Building, extract: Extract) -> Fact:
    return fact(f"marker of {item.rnb_id}", "none", f"Building {item.rnb_id} has no point field; no marker distance is computed.", at(extract, item), keys=("no point",))


def marker_groups(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words
                  ) -> tuple[list[Fact], list[Fact], list[Fact]]:
    """The facts about markers in three groups: the markers within the radius a length quantity of the part gives
    (inclusive), the distance between the markers of every two anchors, and the closest markers."""
    ctx = _context(extract, q, p, w)
    anchors = _anchors(extract, q, p, True)[:w.max_buildings]
    if ctx is None or not anchors:
        return [], [], []
    found = stems_of(text)
    line = f"straight line in EPSG:{ctx.epsg}"
    markers = _markers(ctx, extract)
    pairs: list[Fact] = []
    for one, two in combinations(anchors, 2):
        a, b = ctx.shapes[one.rnb_id].marker, ctx.shapes[two.rnb_id].marker
        if a is None or b is None:
            pairs.extend(_no_marker(item, extract) for item, spot in ((one, a), (two, b)) if spot is None)
            continue
        dist_val = fixed(distance(a, b), ctx.decimals)
        pairs.append(fact(f"distance {one.rnb_id} {two.rnb_id}", dist_val,
                          f"The markers of {one.rnb_id} and {two.rnb_id} are {_metres(distance(a, b), ctx)} apart "
                          f"({line}).", (*at(extract, one, "point"), *at(extract, two, "point")),
                          keys=(dist_val,)))
    radius: list[Fact] = []
    near: list[Fact] = []
    radius_cue = bool(p.distances)
    for item in anchors:
        origin = ctx.shapes[item.rnb_id].marker
        if origin is None:
            if len(anchors) == 1:
                radius.append(_no_marker(item, extract))
            continue
        others = sorted(((distance(origin, spot), other) for other, spot in markers if other is not item),
                        key=lambda row: (row[0], row[1].position))
        if radius_cue:
            limit = p.distances[0].value
            inside = [row for row in others if row[0] <= limit]
            after = next((row for row in others if row[0] > limit), None)
            listed = listing([f"{other.rnb_id} ({_metres(dist, ctx)})" for dist, other in inside], w.list_limit)
            count = len(inside)
            head = (f"{count} other {'marker lies' if count == 1 else 'markers lie'} within {_written(limit)} m of "
                    f"the marker of {item.rnb_id} (inclusive)")
            tail = (f"; the next one, {after[1].rnb_id} ({_metres(after[0], ctx)}), is outside"
                    if after else "; no other marker is outside")
            radius.append(fact(f"markers within {_written(limit)} m of {item.rnb_id}", count,
                                f"{head}{': ' + listed if inside else ''}{tail}.",
                                tuple(r for _, other in inside for r in at(extract, other, "point"))
                                or at(extract, item, "point"),
                                keys=(str(count), *(other.rnb_id for _, other in inside[:3]))))
        if cue(found, w.nearest_words) or (len(anchors) == 1 and not radius_cue):
            for number, (dist, other) in enumerate(others[:3]):
                name = "The closest other marker" if number == 0 else "The next closest marker"
                near.append(fact(f"closest marker to {item.rnb_id}" if number == 0 else
                                 f"next closest marker to {item.rnb_id}", other.rnb_id,
                                 f"{name} to {item.rnb_id} is {other.rnb_id} at {_metres(dist, ctx)} ({line}).",
                                 (*at(extract, item, "point"), *at(extract, other, "point")),
                                 keys=(other.rnb_id, fixed(dist, ctx.decimals))))
    return radius, pairs, near


def distances(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The markers within a radius, the distance between two markers, the closest markers."""
    radius, pairs, near = marker_groups(extract, q, p, text, w)
    if radius:
        return [*radius, *pairs, *near]
    if cue(stems_of(text), w.nearest_words):
        return [*near, *pairs]
    return [*pairs, *near]


def _gap(one: Projected, two: Projected) -> float | None:
    """The shortest distance between two geometries (0 when they touch); None without a geometry or when none."""
    if one.shape and two.shape:
        gap = shape_gap(one.shape, two.shape)
    elif one.shape and two.shape_point:
        gap = point_shape_gap(two.shape_point, one.shape)
    elif two.shape and one.shape_point:
        gap = point_shape_gap(one.shape_point, two.shape)
    elif one.shape_point and two.shape_point:
        gap = distance(one.shape_point, two.shape_point)
    else:
        return None
    return None if math.isinf(gap) else gap


def _vertices(found: Projected) -> int:
    return sum(len(ring) for polygon in found.shape for ring in polygon)


def geometry_pair(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The shortest gap and the overlap between the supplied geometries of two buildings."""
    ctx = _context(extract, q, p, w)
    anchors = _anchors(extract, q, p, True)[:w.max_buildings]
    if ctx is None or len(anchors) < 2:
        return []
    found = stems_of(text)
    overlap_first = cue(found, w.overlap_words) and not cue(found, w.gap_cue_words)
    groups = []
    for one, two in combinations(anchors, 2):
        a, b = ctx.shapes[one.rnb_id], ctx.shapes[two.rnb_id]
        rows = (*at(extract, one, "shape"), *at(extract, two, "shape"))
        if max(_vertices(a), _vertices(b)) > w.max_pair_vertices // 2:
            continue
        gap = _gap(a, b)
        if gap is None:
            groups.append([fact(f"gap {one.rnb_id} {two.rnb_id}", "none",
                                f"Building {one.rnb_id} or {two.rnb_id} has no shape; no gap is computed.",
                                rows, keys=("no shape",))])
            continue
        over = overlap_area(a.shape, b.shape) if a.shape and b.shape else 0.0
        apart = "; they do not touch" if gap > 0 else ""
        gap_fact = fact(f"gap {one.rnb_id} {two.rnb_id}", fixed(gap, ctx.decimals),
                        f"Minimum edge-to-edge distance between {one.rnb_id} and {two.rnb_id}: "
                        f"{_metres(gap, ctx)} (EPSG:{ctx.epsg}).", rows, keys=(fixed(gap, ctx.decimals),))
        over_fact = fact(f"overlap {one.rnb_id} {two.rnb_id}", fixed(over, ctx.decimals),
                         f"The footprints of {one.rnb_id} and {two.rnb_id} overlap by {_m2(over, ctx)}{apart}.",
                         rows, keys=(fixed(over, ctx.decimals),))
        groups.append([over_fact, gap_fact] if overlap_first else [gap_fact, over_fact])
    return [item for row in groups for item in row]


# ---------------------------------------------------------------- selection


@dataclass(frozen=True)
class _Condition:
    measure: str  # "area", "addresses", "ext_ids", "plots"
    op: str
    value: float


def _measure_of(measure: str, item: Building, ctx: _Ctx) -> float | None:
    if measure == "area":
        shape = ctx.shapes[item.rnb_id].shape
        return shape_area(shape) if shape else None
    if measure == "addresses":
        return float(len(item.addresses))
    if measure == "ext_ids":
        return float(len(item.ext_ids))
    return None if item.plots is None else float(len(item.plots))


def _meets(op: str, value: float | None, bound: float) -> bool:
    if value is None:
        return False
    return {">": value > bound, ">=": value >= bound, "<": value < bound, "<=": value <= bound,
            "==": math.isclose(value, bound, abs_tol=1e-9)}[op]


_CLAUSE = re.compile(r"[,;.:?!]")


def _count_measure(before: str, after: str, w: Words) -> str | None:
    """What a bare number counts: the list field named in the words after it, else just before it."""
    names = (("addresses", w.list_addresses), ("ext_ids", w.list_ext_ids), ("plots", w.list_plots))

    def find(words: Sequence[str]) -> str | None:
        for word in words:
            for name, cues in names:
                if word in {stem(item) for item in cues}:
                    return name
        return None
    follow = ordered_stems(_CLAUSE.split(after, 1)[0])[:4]
    precede = ordered_stems(_CLAUSE.split(before)[-1])[-3:][::-1]
    return find(follow) or find(precede)


def _conditions(p: Mentions, text: str, w: Words) -> list[_Condition]:
    found: list[_Condition] = []
    cursor = 0
    for quantity in p.quantities:
        start = text.find(quantity.text, cursor)
        if start < 0:
            continue
        cursor = start + len(quantity.text)
        if quantity.op is None:
            continue
        if quantity.unit == M2:
            found.append(_Condition("area", quantity.op, quantity.value))
        elif quantity.unit == COUNT:
            measure = _count_measure(text[:start], text[cursor:], w)
            if measure:
                found.append(_Condition(measure, quantity.op, quantity.value))
    return found


_NAMES = {"area": ("m² of footprint", "m² of footprint"), "addresses": ("address link", "address links"),
          "ext_ids": ("external reference", "external references"), "plots": ("parcel link", "parcel links")}


def _label(condition: _Condition) -> str:
    one, many = _NAMES[condition.measure]
    return f"{_OP_TEXT[condition.op]} {_written(condition.value)} {one if condition.value == 1 else many}"


def _has(condition: _Condition, value: float | None, ctx: _Ctx) -> str:
    if value is None:
        return "no polygon" if condition.measure == "area" else "no data"
    if condition.measure == "area":
        return f"a footprint of {_m2(value, ctx)}"
    return plural(int(value), *_NAMES[condition.measure])


def selection(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The buildings that meet every condition of the part, each with its values, and the near misses."""
    ctx = _context(extract, q, p, w)
    conditions = _conditions(p, text, w)
    if ctx is None or not conditions or not extract.buildings:
        return []
    values = {item.rnb_id: [_measure_of(c.measure, item, ctx) for c in conditions] for item in extract.buildings}
    ok = {item.rnb_id: [_meets(c.op, v, c.value) for c, v in zip(conditions, values[item.rnb_id])]
          for item in extract.buildings}
    chosen = sorted((item for item in extract.buildings if all(ok[item.rnb_id])), key=lambda item: item.rnb_id)
    miss = sorted((item for item in extract.buildings if sum(not x for x in ok[item.rnb_id]) == 1),
                  key=lambda item: item.rnb_id)
    wording = _and([_label(c) for c in conditions])
    ids = [item.rnb_id for item in chosen]
    count = len(chosen)
    if count:
        first = (f"{plural(count, 'building')} {'meets' if count == 1 else 'meet'} {wording}: "
                 f"{listing(ids, w.list_limit)}.")
    else:
        first = f"No building meets {wording}."
    refs = tuple(r for item in chosen[:w.list_limit] for r in at(extract, item)) or whole(extract)
    sel_keys = (str(count), *ids[:3]) if count else ("No building",)
    out = [fact("selected buildings", count, first, refs, keys=sel_keys)]
    for item in chosen[:w.max_selection_rows]:
        shown = _and([_has(c, v, ctx) for c, v in zip(conditions, values[item.rnb_id])])
        out.append(fact(f"values of {item.rnb_id}", item.rnb_id, f"Building {item.rnb_id} has {shown}.",
                        at(extract, item), keys=(item.rnb_id,)))
    if len(conditions) > 1:
        notes = []
        for item in miss:
            number = ok[item.rnb_id].index(False)
            c = conditions[number]
            notes.append(f"{item.rnb_id} (misses {_label(c)} with {_has(c, values[item.rnb_id][number], ctx)})")
        out.append(fact("near misses", len(miss),
                        (f"{plural(len(miss), 'building')} {'meets' if len(miss) == 1 else 'meet'} all but one "
                         f"condition: {listing(notes, w.list_limit)}.") if miss
                        else "No building meets all but one of the conditions.",
                        tuple(r for item in miss[:w.list_limit] for r in at(extract, item)) or whole(extract),
                        keys=(str(len(miss)), *(item.rnb_id for item in miss[:3])) if miss else ("No building",)))
    return out


# ---------------------------------------------------------------- pair_cap


def group_size(p: Mentions, text: str, w: Words) -> int | None:
    """The size of the group of buildings the part asks for ("exactly two", "three buildings", "pair"), else None."""
    for quantity in p.counts:
        if quantity.op == "==":
            return int(quantity.value)
    numbers = "|".join(w.number_words)
    nouns = "|".join(re.escape(item) for item in w.pair_noun_words)
    found = re.search(rf"\b(\d+|{numbers})\s+(?:(?:distinct|different)\s+)?(?:{nouns})s?\b", text, re.IGNORECASE)
    if found:
        raw = found[1].lower()
        return w.number_words.index(raw) + 1 if raw in w.number_words else int(raw)
    return 2 if cue(stems_of(text), w.pair_words) else None


def cap_of(p: Mentions) -> tuple[float, str] | None:
    """The cap: the first area written with an "at most" / "under" comparator."""
    for item in p.areas:
        if item.op in ("<=", "<"):
            return item.value, item.op
    return None


def pair_cap(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The group of two (or three) buildings with the greatest combined footprint within a cap."""
    ctx = _context(extract, q, p, w)
    size, cap = group_size(p, text, w) or 2, cap_of(p)
    if ctx is None or cap is None or size not in _SIZES:
        return []
    limit, op = cap
    pool = [(item, shape_area(ctx.shapes[item.rnb_id].shape)) for item in extract.buildings
            if ctx.shapes[item.rnb_id].shape]
    if len(pool) < size or math.comb(len(pool), size) > w.max_combinations:
        return []

    def inside(total: float) -> bool:
        return total < limit if op == "<" else total <= limit
    within: list[tuple[float, int, tuple]] = []
    over: tuple[float, tuple] | None = None
    for number, group in enumerate(combinations(pool, size)):
        total = math.fsum(area for _, area in group)
        if inside(total):
            within.append((total, number, group))
            within = sorted(within, key=lambda row: (-row[0], row[1]))[:2]
        elif over is None or total > over[0]:
            over = (total, group)
    name = "pair" if size == 2 else "group of three"

    def spell(group: tuple) -> str:
        return _and([f"{item.rnb_id} ({_m2(area, ctx)})" for item, area in group])

    def rows(group: tuple):
        return tuple(r for item, _ in group for r in at(extract, item, "shape"))
    cap_text = f"{_written(limit)} m²"
    out: list[Fact] = []
    if within:
        total, _, group = within[0]
        out.append(fact(f"best {name} within cap", fixed(total, ctx.decimals),
                        f"Highest-area {name} not exceeding {cap_text}: {spell(group)}, total {_m2(total, ctx)}.",
                        rows(group), keys=(*(item.rnb_id for item, _ in group[:3]), fixed(total, ctx.decimals))))
        if len(within) > 1:
            total, _, group = within[1]
            out.append(fact(f"runner-up {name}", fixed(total, ctx.decimals),
                            f"Next-highest {name} not exceeding {cap_text}: {spell(group)}, total {_m2(total, ctx)}.",
                            rows(group), keys=(*(item.rnb_id for item, _ in group[:3]), fixed(total, ctx.decimals))))
    else:
        out.append(fact(f"{name} within cap", "none", f"No {name} stays within the cap of {cap_text}.",
                        whole(extract), keys=(f"No {name}",)))
    if over is not None:
        out.append(fact(f"largest {name} over cap", fixed(over[0], ctx.decimals),
                        f"The largest {name} over the cap is {spell(over[1])}, together {_m2(over[0], ctx)}, "
                        f"which exceeds the cap by {_m2(over[0] - limit, ctx)}.", rows(over[1]),
                        keys=(*(item.rnb_id for item, _ in over[1][:3]), fixed(over[0], ctx.decimals))))
    return out


# ---------------------------------------------------------------- pv


def _alternatives(items: Sequence[str]) -> str:
    return "|".join(re.escape(item) for item in sorted(items, key=len, reverse=True))


@cache
def _pv_patterns(w: Words) -> tuple[re.Pattern, re.Pattern]:
    number = r"(?<![\w.])(?P<n>\d+(?:\.\d+)?)"
    capacity, energy, area = (_alternatives(item) for item in (w.pv_capacity_units, w.pv_energy_units,
                                                               w.pv_area_units))
    per, usable = _alternatives(w.pv_per_words), _alternatives(w.pv_usable_words)
    rate = re.compile(rf"{number}\s*(?:{capacity})\s*(?:{per})\s*(?:(?:{usable})\s+)?(?:{area})(?!\w)",
                      re.IGNORECASE)
    yearly = re.compile(rf"{number}\s*(?:{energy})\s*(?:{per})\s*(?:{capacity})(?!\w)", re.IGNORECASE)
    return rate, yearly


def pv(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The solar screen of a building: footprint, the usable share, the capacity and the yearly energy."""
    ctx = _context(extract, q, p, w)
    if ctx is None:
        return []
    rate_re, yield_re = _pv_patterns(w)
    rate, yearly = rate_re.search(text), yield_re.search(text)
    share = p.percents[0].value if p.percents else None
    out = []
    for item in _anchors(extract, q, p, False)[:w.max_buildings]:
        found = ctx.shapes[item.rnb_id]
        rows = at(extract, item, "shape")
        if not found.shape:
            what = "a Point shape" if found.kind == "Point" else "no polygon shape"
            out.append(fact(f"solar screen of {item.rnb_id}", "none",
                            f"Building {item.rnb_id} has {what}; no footprint area is computed.", rows,
                            keys=("no footprint area",)))
            continue
        area = shape_area(found.shape)
        chain = f"footprint {_m2(area, ctx)}"
        base, base_text = area, None
        value = fixed(area, ctx.decimals)
        pv_keys: list[str] = []
        if share is not None:
            base = area * share / 100
            base_text = _m2(base, ctx)
            chain += f" × {_written(share)}% usable = {base_text}"
            value = fixed(base, ctx.decimals)
        if rate:
            x = float(rate["n"])
            capacity = base * x
            cap_text = fixed(capacity, ctx.decimals)
            chain += (f"; {base_text} × " if base_text else " × ") + f"{_written(x)} kWp/m² = " \
                f"{cap_text} kWp"
            value = cap_text
            pv_keys.append(cap_text)
            if yearly:
                y = float(yearly["n"])
                energy = capacity * y
                energy_text = fixed(energy, ctx.decimals)
                chain += (f"; {cap_text} kWp × {_written(y)} kWh/kWp = "
                          f"{energy_text} kWh per year")
                value = energy_text
                pv_keys.append(energy_text)
        if not pv_keys:
            pv_keys.append(value)
        out.append(fact(f"solar screen of {item.rnb_id}", value, f"Solar screen of building {item.rnb_id}: {chain}.",
                        rows, keys=tuple(pv_keys)))
    return out
