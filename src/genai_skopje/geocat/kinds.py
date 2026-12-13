"""The kinds of facts of the GeoJSON-catalogue family (line K03): each is a function of the world (the files), the entities
of the part and the text of the part; it returns plain English sentences as Facts, the key fact FIRST. A kind whose
entities are missing gives []. Counts are written plainly (no thousands separators); shares, distances and areas are
computed from unrounded values and rounded to 2 decimals (or the decimals the Context asks) at the end.

Which kind and which operation is decided by the entities of the part (ids, values, fields, files, numbers) and by
general words for the quantity asked (count, share, most, nearest, area, empty, year, date, valid). Column roles are
read from the values (a year column, a genus column), never from field names.
"""

import math
import re
from collections import Counter
from itertools import combinations

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.geocat import docs, geometry
from genai_skopje.geocat.entities import Entities, World, year_of
from genai_skopje.geocat.load import PREFIX, YEAR_MAX, YEAR_MIN, Collection, is_empty, strip_prefix

MAX_GROUP_VALUES = 25
LISTED = 3
MAX_ATTRIBUTES = 8
MIN_FACET_POINTS = 3


def cue(pattern: str, text: str) -> bool:
    return re.search(pattern, text.lower()) is not None


# General words for the quantity a part asks.
CUE_COUNT = r"\b(?:how many|count|counts|number|numbers|total|totals)\b"
CUE_SHARE = r"\b(?:share|percentage|percent|proportion)\b|%"
CUE_COMMON = r"\b(?:most|least)\b"
CUE_NEAR = r"\b(?:nearest|closest|distance)\b"
CUE_AREA = r"\b(?:area|areas|difference|larger|smaller)\b"
CUE_LARGEST = r"\blargest\b"
CUE_SMALLEST = r"\bsmallest\b"
CUE_EMPTY = r"\b(?:empty|missing|null|without|no)\b"
CUE_YEAR = r"\byears?\b"
CUE_DATE = r"\b(?:date|dates|when)\b"
# Validity needs polygon entities as well (a polygon collection named by role, or ids found in one).
WORD_VALID = r"\b(?:in)?valid\w*"
CUE_TOTAL = r"\btotals?\b"

_OP_TEXT = {">=": "at or after {y}", ">": "after {y}", "<": "before {y}", "<=": "at or before {y}"}
_OPS = {">=": lambda a, b: a >= b, ">": lambda a, b: a > b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}


def fact(topic: str, sentence: str, name: str, value, unit: str = "", refs=(),
         keys: tuple[str, ...] = ()) -> Fact:
    return Fact(topic=topic, name=name, value=value, unit=unit, refs=tuple(refs), sentence=sentence,
                keys=tuple(dict.fromkeys(k for k in keys if k))[:4])


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def quote(text: str) -> str:
    return f"'{text}'"


def pct(part: int, whole: int, decimals: int = 2) -> str:
    return f"{part * 100.0 / whole:.{decimals}f}"


def _capitalised_words(text: str) -> list[str]:
    """Capitalised words of at least 5 letters that do not start a sentence."""
    found = []
    for m in re.finditer(r"\b[A-Z][A-Za-z]{4,}\b", text):
        before = text[:m.start()].rstrip()
        if before and before[-1] not in ".!?:" and "\n" not in text[len(before):m.start()]:
            found.append(m.group(0))
    return list(dict.fromkeys(found))


def choose_collection(w: World, e: Entities, candidates: list[Collection]) -> list[Collection]:
    """With no collection named anywhere: one point collection (a complete file) rather than a polygon or 3D view;
    among several, the one a capitalised word of the question occurs in as a whole word inside a text value; else the
    first in source order. The word only chooses the collection, it filters nothing."""
    if e.roles or len(candidates) <= 1:
        return candidates
    points = [c for c in candidates if c.geom_kind == "point"] or candidates
    words = _capitalised_words(w.question)
    if len(points) > 1 and words:
        pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b")
        for col in points:
            for name in col.fields:
                distinct = col.distinct(name)
                if distinct and any(pattern.search(v) for v in distinct):
                    return [col]
    return points[:1]


def named_collections(w: World, e: Entities) -> list[Collection]:
    return [w.by_label[label] for label in e.roles if label in w.by_label]


def holders(w: World, e: Entities, mention) -> list[tuple[Collection, str]]:
    """The collections that have the mentioned field (those the question names first)."""
    found = [(w.by_label[lab], name) for lab, name in mention.names if lab in w.by_label]
    named = [pair for pair in found if pair[0].label in e.roles]
    return named or found


def counted(values) -> Counter:
    return Counter(str(v) for v in values if not is_empty(v))


def metric_ok(w: World, cols: list[Collection]) -> bool:
    """Planar measures only when the Context names a verified projected CRS in metres and every layer used is
    lon/lat degrees (no CRS declared, or a verified geographic one)."""
    return w.project is not None and geometry.layers_crs_ok([c.crs_name for c in cols], [c.extent() for c in cols])


def crs_label(w: World) -> str:
    return w.crs or "the projected CRS of the Context"


# --- 1. overview -------------------------------------------------------------------------------------------------

def _related_hits(w: World, cols: list[Collection]) -> list:
    """The hits documents whose file name shares a word with the name of one of the collections."""
    words = {x for c in cols for x in c.stem_words}
    return [h for h in w.hits if words & set(h.stem_words)]


def _hit_fact(w: World, h) -> Fact:
    label = " ".join(h.stem_words)
    typed = f" (type name {h.type_name})" if h.type_name else ""
    return fact("overview", f"The hits document {label}{typed} gives numberOfFeatures = {h.count}.",
                f"numberOfFeatures of the hits document {label}", h.count, "count",
                [RowRef(h.label, None, "numberOfFeatures")], keys=(str(h.count),))


def _bbox_fact(w: World, c: Collection) -> Fact | None:
    box = c.bbox()
    if not box or not geometry.layers_crs_ok([c.crs_name], [c.extent()]):
        return None
    return fact("overview", f"The extent of {w.role(c.label)} is longitude {box[0]:.6f} to {box[2]:.6f} and latitude "
                            f"{box[1]:.6f} to {box[3]:.6f} (degrees).", f"extent of {w.role(c.label)}",
                f"{box[0]:.6f},{box[1]:.6f},{box[2]:.6f},{box[3]:.6f}", "", [RowRef(c.label, None, "")],
                keys=(f"{box[0]:.6f}", f"{box[2]:.6f}", f"{box[1]:.6f}", f"{box[3]:.6f}"))


def overview(w: World, e: Entities, part: str, limit: int) -> list[Fact]:
    cols = named_collections(w, e)
    hits = [h for h in w.hits if h.label in e.hits]
    if not cols and not hits and cue(CUE_COUNT, part):
        cols = w.points()
    stated = [_hit_fact(w, h) for h in hits]
    related = [_hit_fact(w, h) for h in _related_hits(w, cols) if h not in hits]
    counts = [fact("overview", f"{cap(w.role(c.label))} holds {c.n} records ({c.geom_kind} geometries).",
                   f"records in {w.role(c.label)}", c.n, "count", [RowRef(c.label, None, "")],
                   keys=(str(c.n),)) for c in cols]
    ratios = []
    for h in hits:
        for c in [c for c in (cols or w.points()) if c.geom_kind == "point" and c.n]:
            r = h.count / c.n
            ratios.append(fact("overview", f"The hits number {h.count} divided by the {c.n} records of {w.role(c.label)} "
                                           f"is {r:.2f}.", f"hits number over records of {w.role(c.label)}", f"{r:.2f}",
                               "", [RowRef(h.label, None, "numberOfFeatures"), RowRef(c.label, None, "")],
                               keys=(f"{r:.2f}", str(h.count), str(c.n))))
    boxes = [f for c in cols if (f := _bbox_fact(w, c))]
    dates = _date_facts(w, e, cols) if cue(CUE_DATE, part) else []
    fits = _coordinate_facts(w, coordinate_columns(w, part))
    return (fits + dates + stated + ratios + counts + related + boxes)[:limit]


# --- date fields and coordinate fields (parts of the overview) ---------------------------------------------------

_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?")
_DIGITS_ONLY = re.compile(r"^(\d{4})(\d{2})(\d{2})(?:(\d{2})(\d{2})(\d{2})?)?$")


def date_text(value: object) -> str | None:
    """The value written as a date ("2019-03-04 10:15") when it is a timestamp of the shapes YYYYMMDD[hhmm[ss]] or
    ISO 8601; None for anything else."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float):
        if not (math.isfinite(value) and value.is_integer()):
            return None
        text = str(int(value))
    elif isinstance(value, int):
        if not (19000101 <= value <= 21001231235959):
            return None
        text = str(value)
    else:
        text = str(value).strip()
    m = _ISO.match(text) or (_DIGITS_ONLY.match(text) if text.isdecimal() and len(text) in (8, 12, 14) else None)
    if not m:
        return None
    y, mo, d, hh, mi, ss = (int(g) if g is not None else None for g in m.groups())
    if not (1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31):
        return None
    out = f"{y:04d}-{mo:02d}-{d:02d}"
    if hh is not None:
        if hh > 23 or mi > 59 or (ss is not None and ss > 59):
            return None
        out += f" {hh:02d}:{mi:02d}" + (f":{ss:02d}" if ss else "")
    return out


def date_fields(col: Collection, only: list[str] | None = None) -> list[tuple[str, Counter]]:
    def make():
        found = []
        for name in col.fields:
            if name == col.id_field:
                continue
            values = [v for v in col.column(name) if not is_empty(v)]
            if not values:
                continue
            dates = Counter()
            for v in values:
                t = date_text(v)
                if t is None:
                    break
                dates[t] += 1
                if len(dates) > MAX_GROUP_VALUES * 400:
                    break
            else:
                found.append((name, dates))
        return found
    found = col._memo("dates", make)
    return [(n, c) for n, c in found if only is None or n in only]


def _date_facts(w: World, e: Entities, cols: list[Collection]) -> list[Fact]:
    out = []
    for col in cols or w.collections:
        only = [n for m in e.fields if (n := m.name_in(col.label))] or None
        for name, dates in date_fields(col, only):
            role, total = w.role(col.label), sum(dates.values())
            ref = [RowRef(col.label, None, name)]
            if len(dates) == 1:
                (d, _), = dates.items()
                out.append(fact("overview", f"In {role}, all {total} records carry the timestamp {d} in field {name}.",
                                f"date in {name}", d, "date", ref, keys=(d, str(total))))
            elif len(dates) <= 5:
                parts = ", ".join(f"{d} for {n} records" for d, n in sorted(dates.items()))
                out.append(fact("overview", f"In {role}, field {name} holds {len(dates)} distinct timestamps: {parts}.",
                                f"dates in {name}", len(dates), "count", ref,
                                keys=(str(len(dates)), *sorted(dates)[:3])))
            else:
                lo, hi = min(dates), max(dates)
                out.append(fact("overview", f"In {role}, field {name} holds {len(dates)} distinct timestamps between "
                                            f"{lo} and {hi} ({total} records).", f"dates in {name}", f"{lo} to {hi}",
                                "date", ref, keys=(str(len(dates)), lo, hi)))
    return out


COORD_SAMPLE = 200
COORD_TOLERANCE_M = 1.0


def _lonlat(col: Collection) -> list:
    """(lon, lat) of every feature of a point collection, None where it has no point."""
    return col._memo("lonlat", lambda: [geometry.point_lonlat(col.geometry(i)) for i in range(col.n)])


def coordinate_fit(w: World, col: Collection):
    """(x field, y field, records checked, max deviation in metres, (lon, lat) of the first record) for the two
    numeric fields whose values equal the projected point geometry within COORD_TOLERANCE_M on a sample of records;
    None when there are none or when planar measures are not allowed for the layer."""
    if col.geom_kind != "point" or not metric_ok(w, [col]):
        return None

    def make():
        ll = _lonlat(col)
        rows = [i for i, p in enumerate(ll) if p is not None]
        if not rows:
            return None
        sample = rows[::max(1, len(rows) // COORD_SAMPLE)][:COORD_SAMPLE]
        proj = [w.project(*ll[i]) for i in sample]
        xs, ys = [], []
        for name in col.fields:
            values = [col.props(i).get(name) for i in sample]
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and geometry.in_float_range(v)
                       for v in values):
                continue
            if all(abs(v - p[0]) <= COORD_TOLERANCE_M for v, p in zip(values, proj)):
                xs.append((name, values))
            elif all(abs(v - p[1]) <= COORD_TOLERANCE_M for v, p in zip(values, proj)):
                ys.append((name, values))
        if not xs or not ys:
            return None
        deviation = max(math.hypot(a - p[0], b - p[1]) for a, b, p in zip(xs[0][1], ys[0][1], proj))
        return xs[0][0], ys[0][0], len(sample), deviation, ll[sample[0]]
    return col._memo(("coordinates", id(w.project)), make)


def coordinate_columns(w: World, part: str) -> list[Collection]:
    """The point collections whose two projected coordinate fields (numeric fields equal to the projected point
    geometry, `coordinate_fit`) the part is about: it names one of the two fields (as a word of its own, however short), or it names a verified projected
    CRS itself and no anchor (id, radius, value, year)."""
    own = w.extract(part)
    words = set(re.findall(r"[a-z0-9_]+", part.lower()))
    names_crs = geometry.projector(part) is not None and not (
        own.ids or own.values or own.thresholds or own.radius is not None)
    found = []
    for col in w.points():
        fit = coordinate_fit(w, col)
        if fit is None:
            continue
        if names_crs or {fit[0].lower(), fit[1].lower()} & words:
            found.append(col)
    return sorted(found, key=lambda c: c.label not in own.roles)


def _coordinate_facts(w: World, cols: list[Collection]) -> list[Fact]:
    out = []
    for col in cols:
        fit = coordinate_fit(w, col)
        if fit is None:
            continue
        x, y, n, deviation, (lon, lat) = fit
        coord_keys = (w.crs, x, y, "degrees") if w.crs else (x, y, "degrees")
        out.append(fact("overview",
                        f"In {w.role(col.label)}, fields {x} and {y} equal the {crs_label(w)} projection of the point "
                        f"geometry within {deviation:.2f} m on {n} checked records; the geometry itself is in degrees "
                        f"(first checked record: longitude {lon:.4f}, latitude {lat:.4f}).",
                        f"projected coordinate fields of {w.role(col.label)}", f"{x}, {y}", "",
                        [RowRef(col.label, None, x), RowRef(col.label, None, y)], keys=coord_keys))
    return out


# --- 2. record_counts --------------------------------------------------------------------------------------------

def _value_matches(w: World, e: Entities, mention) -> list[tuple[Collection, str, str]]:
    named_fields = {m.low for m in e.fields}
    found = [(w.by_label[lab], f, actual) for lab, f, actual in mention.matches if lab in w.by_label]
    on_field = [t for t in found if t[1].lower() in named_fields]
    found = on_field or found
    in_roles = [t for t in found if t[0].label in e.roles]
    if in_roles:
        return in_roles
    keep = {c.label for c in choose_collection(w, e, list(dict.fromkeys(t[0] for t in found)))}
    return [t for t in found if t[0].label in keep]


def _empty_targets(w: World, e: Entities, part: str) -> list[tuple[Collection, str]]:
    """The (collection, field) pairs whose empty values are asked: the fields the part names, else the year column of
    the collection when the part asks about years."""
    targets = []
    for m in e.fields:
        pairs = holders(w, e, m)
        keep = {c.label for c in choose_collection(w, e, [c for c, _ in pairs])}
        targets += [pair for pair in pairs if pair[0].label in keep]
    if not targets and cue(CUE_YEAR, part):
        cols = named_collections(w, e) or choose_collection(w, e, w.points())
        targets += [(c, n) for c in cols if (n := w.year_field(c))]
    return targets


def _compare_facts(w: World, e: Entities, limit: int) -> list[Fact]:
    """Two named fields of one file that share values: the records with each shared value in each field, and the rows
    where the two fields differ."""
    firsts, rest = [], []
    for col in named_collections(w, e) + [c for c in w.collections if c.label not in e.roles]:
        names = []
        for m in e.fields:
            n = m.name_in(col.label)
            if n and n != col.id_field:
                names.append(n)
        for fa, fb in combinations(dict.fromkeys(names), 2):
            da, db = col.distinct(fa), col.distinct(fb)
            if not da or not db or not set(da) & set(db):
                continue
            shared = sorted(set(da) & set(db), key=lambda v: (-(da[v] + db[v]), v))
            role = w.role(col.label)
            refs = [RowRef(col.label, None, fa), RowRef(col.label, None, fb)]
            cross: Counter = Counter()
            for x, y in zip(col.column(fa), col.column(fb)):
                if is_empty(x) or is_empty(y) or x == y:
                    continue
                if x in shared or y in shared:
                    cross[(x, y)] += 1
            top_cross = sorted(cross.items(), key=lambda kv: (-kv[1], str(kv[0])))
            for v in shared[:LISTED]:
                diff_note = ""
                val_keys: tuple[str, ...] = (str(da[v]), str(db[v]), v)
                if da[v] != db[v]:
                    hit = next((((x, y), k) for (x, y), k in top_cross if x == v or y == v), None)
                    if hit is not None:
                        (hx, hy), hk = hit
                        other_v = str(hy if hx == v else hx)
                        diff_note = f" ({hk} rows hold {quote(str(hx))} in field {fa} and {quote(str(hy))} in field {fb})"
                        val_keys = (str(da[v]), str(db[v]), other_v, str(hk))
                firsts.append(fact("record_counts", f"In {role}, the value {quote(v)} is held by {da[v]} records in "
                                                    f"field {fa} and by {db[v]} records in field {fb}{diff_note}.",
                                   f"records with {quote(v)} in {fa} and {fb}", f"{da[v]}; {db[v]}", "count", refs,
                                   keys=val_keys))
            for (x, y), k in top_cross[:4]:
                rest.append(fact("record_counts", f"In {role}, {k} rows hold {quote(x)} in field {fa} and {quote(y)} in "
                                                  f"field {fb}.", f"rows with {fa} = {x} and {fb} = {y}", k, "count",
                                 refs, keys=(str(k), str(x), str(y))))
            if not cross:
                rest.append(fact("record_counts", f"In {role}, no row holds a shared value in one of the fields {fa} and "
                                                  f"{fb} and another value in the other.", "differing rows", 0, "count",
                                 refs, keys=("no row",)))
    return (firsts + rest)[:limit]


def _group_rows(col: Collection, prefix: str | None) -> list[int]:
    ids = col.column(col.id_field)
    if prefix is None:
        return [i for i, v in enumerate(ids) if not (isinstance(v, str) and PREFIX.match(v))]
    return [i for i, v in enumerate(ids) if isinstance(v, str) and v.startswith(prefix)]


def _empty_facts(w: World, col: Collection, name: str) -> list[Fact]:
    values = col.column(name)
    empty = [i for i, v in enumerate(values) if is_empty(v)]
    role = w.role(col.label)
    ref = [RowRef(col.label, empty[0] + 1 if empty else None, name)]
    empty_pct = f"{pct(len(empty), col.n)}%"
    out = [fact("record_counts", f"In {role}, {len(empty)} of {col.n} records ({empty_pct}) lack a value in "
                                 f"field {name} (null, empty text or absent).", f"empty {name} in {role}", len(empty),
                "count", ref, keys=(str(len(empty)), empty_pct, str(col.n)))]
    counts = col.prefix_counts()
    if counts and empty:
        groups = [(p, set(_group_rows(col, p))) for p in counts]
        rest = set(range(col.n)) - set().union(*(r for _, r in groups))
        if rest:
            groups.append(("unprefixed", rest))
        hit = [(p, len(set(empty) & rows), len(rows)) for p, rows in groups]
        holding = [p for p, k, _ in hit if k]
        if len(holding) == 1:
            others = [p for p, k, _ in hit if not k]
            out.append(fact("record_counts", f"All {len(empty)} rows with no value are among the ids with prefix "
                                             f"{holding[0]}" + (f"; none of the rows with prefix {', '.join(others)} "
                                                                f"lacks it." if others else "."),
                            f"empty {name} by id prefix", holding[0], "", ref, keys=(holding[0], str(len(empty)))))
        else:
            out.append(fact("record_counts", f"The {len(empty)} rows with no value split by id prefix: "
                                             + ", ".join(f"{p} {k} of {m}" for p, k, m in hit) + ".",
                            f"empty {name} by id prefix", len(empty), "count", ref, keys=(str(len(empty)),)))
    if col.n and len(empty) == col.n:
        kinds = Counter(g.get("type") for i in range(col.n) if (g := col.geometry(i)) is not None)
        with_geom = sum(kinds.values())
        shape = " and ".join(f"{n} of type {t}" for t, n in kinds.most_common()) or "none"
        out.append(fact("record_counts", f"Field {name} has no value in any record of {role}; {with_geom} of {col.n} "
                                         f"records carry a geometry ({shape}).", f"geometries in {role}", with_geom,
                        "count", ref, keys=(str(with_geom), str(col.n))))
    return out


def _subset_facts(w: World, e: Entities, part: str, col: Collection, rows: list[int], subject: str,
                  skip: tuple[str, ...]) -> dict[str, list[Fact]]:
    """Facts about the records `rows` of a collection, by kind of quantity: share (year thresholds), year, empty, common.
    `subject` says which records they are."""
    k, role = len(rows), w.role(col.label)
    out: dict[str, list[Fact]] = {"year": [], "share": [], "empty": [], "common": []}
    yf = w.year_field(col, tuple(n for m in e.fields if (n := m.name_in(col.label)))) \
        if (cue(CUE_YEAR, part) or e.thresholds) else None
    if yf and k:
        col_vals = col.column(yf)
        known = [y for i in rows if (y := year_of(col_vals[i])) is not None]
        empty = sum(is_empty(col_vals[i]) for i in rows)
        out_of_range = k - len(known) - empty
        oor_note = (
            f" ({out_of_range} {'has' if out_of_range == 1 else 'have'} a value outside {YEAR_MIN}-{YEAR_MAX})"
            if out_of_range else ""
        )
        year_keys = (str(empty), str(k), str(out_of_range)) if out_of_range else (str(empty), str(k))
        out["year"].append(fact(
            "record_counts",
            f"Of the {k} {subject}, {empty} have no value in the year field {yf}{oor_note}.",
            f"records without {yf}", empty, "count",
            [RowRef(col.label, None, yf)], keys=year_keys,
        ))
        for op, year in e.thresholds:
            meet = sum(_OPS[op](y, year) for y in known)
            phrase = _OP_TEXT[op].format(y=year)
            share_pct = f"{pct(meet, len(known), w.decimals)}%" if known else ""
            share = f"{meet}/{len(known)} = {share_pct}" if known else "no known year"
            share_keys = (str(meet), share_pct, str(len(known))) if known else (str(meet), "no known year")
            range_note = f" in {YEAR_MIN}-{YEAR_MAX}" if out_of_range else ""
            oor_share_note = (
                f" ({out_of_range} {'has' if out_of_range == 1 else 'have'} a value outside that range)"
                if out_of_range else ""
            )
            out["share"].append(fact(
                "record_counts",
                f"Of the {k} {subject}, {len(known)} have a year{range_note} in field {yf}{oor_share_note}; "
                f"{meet} of them have a year value {phrase} ({share}).",
                f"records with a year value {phrase}", meet, "count",
                [RowRef(col.label, None, yf)], keys=share_keys,
            ))
    if cue(CUE_EMPTY, part) and rows:
        for m in e.fields:
            n = m.name_in(col.label)
            if n and n not in skip and n != yf:
                empty = sum(is_empty(col.column(n)[i]) for i in rows)
                out["empty"].append(fact("record_counts", f"Of the {k} {subject}, {empty} have no value in field {n}.",
                                         f"records without {n}", empty, "count", [RowRef(col.label, None, n)],
                                         keys=(str(empty), str(k))))
    if cue(CUE_COMMON, part) and rows:
        named = [n for m in e.fields if (n := m.name_in(col.label)) and n not in skip]
        pairs = w.taxonomy(col)
        fields = named or list(dict.fromkeys(f for pair in pairs for f in pair))
        for f2 in fields:
            top = sorted(counted(col.column(f2)[i] for i in rows).most_common(), key=lambda kv: (-kv[1], kv[0]))[:3]
            if top:
                tail = "".join(f", then {quote(v)} with {n}" for v, n in top[1:])
                out["common"].append(fact(
                    "record_counts", f"Among the {k} {subject}, the most frequent value of field {f2} is "
                                     f"{quote(top[0][0])} with {top[0][1]} records{tail}.",
                    f"most frequent {f2}", top[0][0], "", [RowRef(col.label, None, f2)],
                    keys=(top[0][0], str(top[0][1]))))
    return out


def record_counts(w: World, e: Entities, part: str, limit: int) -> list[Fact]:
    asks = [name for name, pattern in (("common", CUE_COMMON), ("share", CUE_SHARE), ("empty", CUE_EMPTY))
            if cue(pattern, part)]
    firsts, more = [], []
    done = 0
    for col, field, actual in (_value_matches(w, e, e.values[0]) if e.values else []):
        if done >= 2:
            break
        done += 1
        rows = [i for i, v in enumerate(col.column(field)) if v == actual]
        role, k = w.role(col.label), len(rows)
        ref = [RowRef(col.label, rows[0] + 1 if rows else None, field)]
        subject = f"records of {role} holding {quote(actual)} in field {field}"
        rel_hits = [h for h in _related_hits(w, [col]) if h.count != col.n]
        hits_label = (" ".join(rel_hits[0].stem_words) or rel_hits[0].label) if rel_hits else ""
        hits_note = (f" (hits document {hits_label} gives numberOfFeatures = {rel_hits[0].count})"
                     if rel_hits else "")
        count_refs = [*ref, RowRef(rel_hits[0].label, None, "numberOfFeatures")] if rel_hits else ref
        count_keys = (str(k), str(rel_hits[0].count), actual) if rel_hits else (str(k), str(col.n - k), actual)
        named = {"count": [fact("record_counts", f"In {role}, {k} of {col.n} records hold the value {quote(actual)} in "
                                                 f"field {field}; {col.n - k} do not{hits_note}.",
                                f"records with {field} = {actual}", k, "count", count_refs, keys=count_keys)]}
        named.update(_subset_facts(w, e, part, col, rows, subject, (field,)))
        first = ("common" if "common" in asks and named["common"] else
                 "share" if "share" in asks and named["share"] else
                 "empty" if "empty" in asks and named["empty"] else
                 "year" if "empty" in asks and named["year"] else "count")
        base = ["count", "year", "share", "empty", "common"]
        order = [first] + [x for x in base if x != first]
        flat = [f for name in order for f in named.get(name, [])]
        firsts.append(flat[0])
        more += flat[1:]
    if not firsts:
        targets = _empty_targets(w, e, part) if cue(CUE_EMPTY, part) else []
        if targets:
            for col, name in targets[:4]:
                facts = _empty_facts(w, col, name)
                firsts += facts[:1]
                more += facts[1:]
        elif len(e.fields) >= 2:
            more += _compare_facts(w, e, limit)
        if e.thresholds and not targets and not more:
            for col in (named_collections(w, e) or choose_collection(w, e, w.points()))[:1]:
                named = _subset_facts(w, e, part, col, list(range(col.n)), f"records of {w.role(col.label)}", ())
                flat = named["share"] + named["year"]
                firsts += flat[:1]
                more += flat[1:]
    return (firsts + more)[:limit]


# --- 3. id_keys --------------------------------------------------------------------------------------------------

def _group_name_rows(name: str) -> str:
    return f"{name} rows" if name != "other" else "rows with another prefix"


def _group_pair_facts(w: World, col: Collection, first: tuple[str, list[int]], second: tuple[str, list[int]]):
    """The fields that tell two groups of rows (ids with a prefix) apart: no value in one group and a value in all of
    the other, or disjoint sets of values."""
    (na, ra), (nb, rb) = first, second
    na_rows, nb_rows = _group_name_rows(na), _group_name_rows(nb)
    nulls, disjoint = [], []
    for name in col.fields:
        if name == col.id_field:
            continue
        values = col.column(name)
        fa = sum(not is_empty(values[i]) for i in ra)
        fb = sum(not is_empty(values[i]) for i in rb)
        ref = [RowRef(col.label, None, name)]
        if fa == 0 and fb == len(rb):
            nulls.append(fact("id_keys", f"In {w.role(col.label)}, field {name} has no value in any of the {len(ra)} "
                                         f"{na_rows} and a value in all {len(rb)} {nb_rows}.",
                              f"field {name} tells {na} from {nb}", name, "", ref, keys=(name,)))
        elif fb == 0 and fa == len(ra):
            nulls.append(fact("id_keys", f"In {w.role(col.label)}, field {name} has a value in all {len(ra)} "
                                         f"{na_rows} and none in any of the {len(rb)} {nb_rows}.",
                              f"field {name} tells {na} from {nb}", name, "", ref, keys=(name,)))
        elif fa and fb and col.distinct(name):
            ca, cb = counted(values[i] for i in ra), counted(values[i] for i in rb)
            if len(ca) <= MAX_GROUP_VALUES and len(cb) <= MAX_GROUP_VALUES and not set(ca) & set(cb):
                def top(c: Counter) -> str:
                    return ", ".join(f"{quote(v)} ({n})" for v, n in
                                     sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:LISTED])
                disjoint.append(fact(
                    "id_keys", f"In {w.role(col.label)}, field {name} differs between the two groups: "
                               f"{na_rows} have {top(ca)}; {nb_rows} have {top(cb)}.",
                    f"field {name} tells {na} from {nb}", name, "", ref, keys=(name,)))
    return nulls, disjoint


def _prefix_group_facts(w: World, e: Entities, part: str) -> list[Fact]:
    """For every file with prefixed ids: the split of the ids by prefix (every prefix, the named ones when the part
    names any) and, for every pair of the groups (a lone prefix against the other ids), the fields that tell them
    apart."""
    cols = [c for c in named_collections(w, e) if c.prefix_counts()] or sorted(
        (c for c in w.collections if c.prefix_counts()), key=lambda c: -c.n)
    out: list[Fact] = []
    for col in cols:
        counts = col.prefix_counts()
        prefixes = [p for p in e.prefixes if p in counts] if e.prefixes else [p for p, _ in counts.most_common()]
        if not prefixes:
            continue
        prefix_counts = [(p, len(_group_rows(col, p))) for p in prefixes]
        pieces = [f"{n} start with {p}" for p, n in prefix_counts]
        prefix_keys = tuple(str(n) for _, n in prefix_counts[:3])
        if len(prefix_keys) < 4:
            prefix_keys += (str(col.n),)
        out.append(fact("id_keys", f"In {w.role(col.label)}, the ids (field {col.id_field}) split by prefix: "
                                   + "; ".join(pieces) + f" (of {col.n} records).", f"ids by prefix in {w.role(col.label)}",
                        "; ".join(pieces), "count", [RowRef(col.label, None, col.id_field)], keys=prefix_keys))
        groups = [(p, _group_rows(col, p)) for p in prefixes]
        if len(groups) == 1:
            taken = set(groups[0][1])
            groups.append(("other", [i for i in range(col.n) if i not in taken]))
        nulls, disjoint = [], []
        for first, second in combinations(groups, 2):
            if first[1] and second[1]:
                found_nulls, found_disjoint = _group_pair_facts(w, col, first, second)
                nulls += found_nulls
                disjoint += found_disjoint
        out += nulls + disjoint
    return out


def _key_facts(w: World, e: Entities) -> list[Fact]:
    """The ids of the first named prefix group with the prefix removed, compared as exact strings with a named field
    of another file: how many are in both and how many in only one."""
    if not e.prefixes:
        return []
    prefix = e.prefixes[0]
    named = set(e.roles)
    carriers = sorted((c for c in w.collections if prefix in c.prefix_counts()),
                      key=lambda c: (c.label not in named, -c.n))
    if not carriers:
        return []
    p_col = carriers[0]
    other = None
    for mention in e.fields:
        for col, name in holders(w, e, mention):
            if col is not p_col:
                other = (col, name)
                break
        if other:
            break
    if other is None:
        return []
    o_col, o_name = other
    a_rows: dict[str, int] = {}
    for value in p_col.column(p_col.id_field):
        if isinstance(value, str) and value.startswith(prefix):
            key = value[len(prefix):]
            a_rows[key] = a_rows.get(key, 0) + 1
    b_rows: dict[str, int] = {}
    for value in o_col.column(o_name):
        if not is_empty(value):
            b_rows[str(value)] = b_rows.get(str(value), 0) + 1
    both, only_o, only_p = set(a_rows) & set(b_rows), set(b_rows) - set(a_rows), set(a_rows) - set(b_rows)
    po, pp = w.role(o_col.label), w.role(p_col.label)
    refs = [RowRef(p_col.label, None, p_col.id_field), RowRef(o_col.label, None, o_name)]
    head = (f"Comparing as exact strings the {prefix} ids of {pp} with the prefix removed (field {p_col.id_field}) and "
            f"the values of field {o_name} of {po}")
    summary = fact("id_keys", f"{head}: {len(both)} are found in both; {len(only_o)} solely in {po}; {len(only_p)} solely "
                              f"among the {prefix} ids of {pp}.", "key comparison", len(both), "count", refs,
                   keys=(str(len(both)), str(len(only_o)), str(len(only_p))))
    out = [summary,
           fact("id_keys", f"{head}: {len(both)} are found in both.", "keys in both", len(both), "count", refs,
                keys=(str(len(both)),)),
           fact("id_keys", f"{head}: {len(only_o)} appear solely in {po}.", f"keys solely in {po}", len(only_o), "count",
                refs, keys=(str(len(only_o)),)),
           fact("id_keys", f"{head}: {len(only_p)} appear solely among the {prefix} ids of {pp}.",
                f"keys solely in the {prefix} ids of {pp}", len(only_p), "count", refs, keys=(str(len(only_p)),))]
    dup_a, dup_b = sum(n - 1 for n in a_rows.values()), sum(n - 1 for n in b_rows.values())
    if dup_a or dup_b:
        out.append(fact("id_keys", f"Duplicates: {dup_a} extra rows of {pp} share a {prefix} key with another row; "
                                   f"{dup_b} extra rows of {po} share a value of {o_name} with another row.",
                        "duplicate keys", f"{dup_a}; {dup_b}", "count", refs, keys=(str(dup_a), str(dup_b))))
    return out


def id_keys(w: World, e: Entities, part: str, limit: int) -> list[Fact]:
    keys = _key_facts(w, e)
    groups = _prefix_group_facts(w, e, part)
    return (keys + groups if keys else groups)[:limit]


# --- 4. distance -------------------------------------------------------------------------------------------------

def _anchor(w: World, e: Entities):
    """The first named id that is a record of a point collection: (mention, collection, row). The collection the text
    names comes first, then one that holds the id as written, then the largest."""
    for mention in e.ids:
        found = [(w.by_label[lab], rows) for lab, rows in mention.hits if w.by_label[lab].geom_kind == "point"]
        if found:
            found.sort(key=lambda t: (t[0].label not in e.roles, mention.token not in t[0].id_index(), -t[0].n))
            return mention, found[0][0], found[0][1][0]
    return None


def distance(w: World, e: Entities, part: str, limit: int) -> list[Fact]:
    asks_nearest = cue(CUE_NEAR, part)
    if (e.radius is None and not asks_nearest) or not e.ids:
        return []
    found = _anchor(w, e)
    if found is None:
        return []
    mention, col, index = found
    if not metric_ok(w, [col]):
        return []
    ll = _lonlat(col)
    a = ll[index]
    if a is None:
        return []
    project, r = w.project, e.radius
    ax, ay = project(a[0], a[1])
    role, crs = w.role(col.label), crs_label(w)
    count, extra = None, []
    if r is not None:
        dlat = 1.5 * r / 111_000 + 1e-6
        dlon = dlat / max(math.cos(math.radians(a[1])), 0.05)
        pts = []
        for i, p in enumerate(ll):
            if p is not None and abs(p[1] - a[1]) <= dlat and abs(p[0] - a[0]) <= dlon:
                x, y = project(p[0], p[1])
                pts.append((i, x, y))
        got = geometry.within((ax, ay), pts, r)
        metres = f"{r:g}"
        ref = [RowRef(col.label, index + 1, col.id_field or "")]
        count = fact("distance", f"{len(got)} records of {role} are at a planar distance of at most {metres} m from "
                                 f"{mention.token} in {crs} ({mention.token} itself counts, and so does a record at "
                                 f"exactly {metres} m).", f"records at {metres} m or less from {mention.token}", len(got),
                     "count", ref, keys=(str(len(got)), mention.token))
        yf = w.year_field(col) if e.thresholds else None
        if yf and got:
            col_vals = col.column(yf)
            out_of_range = sum(
                1 for i, _ in got if not is_empty(col_vals[i]) and year_of(col_vals[i]) is None
            )
            oor_note = (
                f" ({out_of_range} {'has' if out_of_range == 1 else 'have'} a value outside {YEAR_MIN}-{YEAR_MAX})"
                if out_of_range else ""
            )
            for op, year in e.thresholds:
                meet = sum(1 for i, _ in got if (y := year_of(col_vals[i])) is not None and _OPS[op](y, year))
                phrase = _OP_TEXT[op].format(y=year)
                meet_pct = f"{pct(meet, len(got), w.decimals)}%"
                extra.append(fact("distance", f"Among those {len(got)} records, {meet} ({meet_pct}) "
                                              f"carry a year value {phrase} in field {yf}{oor_note}.",
                                  f"selected records with a year value {phrase}", meet, "count",
                                  [RowRef(col.label, None, yf)], keys=(str(meet), meet_pct, str(len(got)))))
    scale = math.cos(math.radians(a[1])) ** 2
    ranked = sorted(((p[0] - a[0]) ** 2 * scale + (p[1] - a[1]) ** 2, i) for i, p in enumerate(ll)
                    if p is not None and i != index)[:20]
    cand = [(i, *project(ll[i][0], ll[i][1])) for _, i in ranked]
    near = geometry.nearest(index, (ax, ay), cand, k=1)
    near_fact = None
    if near:
        other, d = near[0]
        dist_text = f"{d:.{w.decimals}f}"
        near_fact = fact("distance", f"Of the other records of {role}, {col.id_of(other)} lies closest to "
                                     f"{mention.token}, at {dist_text} m (planar, {crs}).",
                         f"closest record to {mention.token}", dist_text, "m",
                         [RowRef(col.label, other + 1, col.id_field or "")], keys=(col.id_of(other), dist_text))
    if extra:
        ordered = [*extra, count, near_fact]
    elif asks_nearest:
        ordered = [near_fact, count]
    else:
        ordered = [count, near_fact]
    return [f for f in ordered if f][:limit]


# --- 5. shapes -------------------------------------------------------------------------------------------------

def polygon_columns(w: World, e: Entities) -> list[Collection]:
    return [c for c in named_collections(w, e) if c.geom_kind == "polygon"]


def _area_facts(w: World, e: Entities, part: str) -> list[Fact]:
    polys = polygon_columns(w, e) or [c for c in w.collections if c.geom_kind == "polygon"]
    if not metric_ok(w, polys):
        return []
    entries = []
    for mention in e.ids:
        for col in polys:
            rows = mention.rows(col.label)
            if rows:
                area = sum(geometry.planar_area(col.geometry(i), w.project) for i in rows)
                entries.append((mention.token, col, rows, area))
                break
    if not entries:
        return []
    crs, d = crs_label(w), w.decimals
    singles = [fact("shapes", f"In {w.role(col.label)}, the polygon of {tok} covers {area:.{d}f} m² "
                                f"(planar, {crs})" + (f", added up over its {len(rows)} features" if len(rows) > 1 else "")
                + ".", f"area of {tok}", f"{area:.{d}f}", "m²", [RowRef(col.label, rows[0] + 1, col.id_field or "")],
                    keys=(f"{area:.{d}f}", tok))
               for tok, col, rows, area in entries]
    lead = []
    if len(entries) >= 2 and cue(r"\b(?:larger|smaller|difference|differ)\b", part):
        (ta, ca, _, aa), (tb, cb, _, ab) = entries[0], entries[1]
        diff = aa - ab
        lead.append(fact("shapes", f"The area of {ta} minus the area of {tb} is {diff:.{d}f} m² ({ta} {aa:.{d}f} m², "
                                     f"{tb} {ab:.{d}f} m²).", f"area of {ta} minus area of {tb}", f"{diff:.{d}f}", "m²",
                         [RowRef(ca.label, entries[0][2][0] + 1, ca.id_field or ""),
                          RowRef(cb.label, entries[1][2][0] + 1, cb.id_field or "")],
                         keys=(f"{diff:.{d}f}", f"{aa:.{d}f}", f"{ab:.{d}f}")))
    for pattern, pick, label in ((CUE_LARGEST, max, "largest"), (CUE_SMALLEST, min, "smallest")):
        if len(entries) >= 2 and cue(pattern, part):
            i = pick(range(len(entries)), key=lambda k: entries[k][3])
            lead.append(fact("shapes", f"Of the named polygon features, {entries[i][0]} has the {label} area, "
                                         f"{entries[i][3]:.{d}f} m².", f"{label} polygon", entries[i][0], "",
                             singles[i].refs, keys=(entries[i][0], f"{entries[i][3]:.{d}f}")))
    return lead + singles


def _degenerate_facet(col: Collection, index: int) -> bool:
    """A facet of a 3D view with fewer than 3 distinct points after rounding is no polygon the asker means."""
    if not col.has_z:
        return False
    points = set()

    def walk(node):
        if isinstance(node, list) and node and isinstance(node[0], (int, float)):
            points.add((round(node[0], 6), round(node[1], 6)))
        elif isinstance(node, list):
            for child in node:
                walk(child)
    geometry_ = col.geometry(index)
    walk(geometry_.get("coordinates") if geometry_ else None)
    return len(points) < MIN_FACET_POINTS


def validity_columns(w: World, e: Entities) -> list[Collection]:
    """The polygon collections a validity question is about: those named by role (a collection with Z too when it is
    named), else the flat polygon collections that hold an id of the part."""
    named = polygon_columns(w, e)
    if named:
        return named
    return [c for c in w.collections if c.geom_kind == "polygon" and not c.has_z and any(m.rows(c.label) for m in e.ids)]


def _skipped_note(skipped: int) -> str:
    return (f"{skipped} facet{'s' if skipped != 1 else ''} with fewer than {MIN_FACET_POINTS} distinct points "
            f"{'were' if skipped != 1 else 'was'} not tested")


def _validity_facts(w: World, e: Entities, part: str) -> list[Fact]:
    cols = validity_columns(w, e)
    if not cols or not metric_ok(w, cols):
        return []
    out, rest = [], []
    for col in cols:
        def make(col=col):
            return [(i, None if _degenerate_facet(col, i) else geometry.polygon_problems(col.geometry(i), w.project))
                    for i in range(col.n)]
        checked = col._memo(("validity", id(w.project)), make)
        bad = [(i, p) for i, p in checked if p]
        skipped = sum(p is None for _, p in checked)
        tested = col.n - skipped
        role = w.role(col.label)
        what = f"{tested} {'tested ' if skipped else ''}polygon features of {role}"
        note = f" {_skipped_note(skipped)}." if skipped else ""
        refs = [RowRef(col.label, None, "")]
        if not tested:
            out.append(fact("shapes", f"No polygon of {role} was tested: {_skipped_note(skipped)}.",
                            f"tested polygon features of {role}", 0, "count", refs, keys=("No polygon",)))
        elif bad:
            shown = "; ".join(f"{col.id_of(i)} ({', '.join(p[:2])})" for i, p in bad[:LISTED])
            out.append(fact("shapes", f"The validity test fails for {len(bad)} of the {what}: "
                                      f"{shown}.{note}", f"failing polygon features of {role}", len(bad), "count",
                            [RowRef(col.label, bad[0][0] + 1, col.id_field or "")],
                            keys=(str(len(bad)), *(col.id_of(i) for i, _ in bad[:3]))))
            for i, p in bad[:4]:
                rest.append(fact("shapes", f"The polygon {col.id_of(i)} of {role} fails: {', '.join(p)}.",
                                 f"problems of {col.id_of(i)}", "; ".join(p), "",
                                 [RowRef(col.label, i + 1, col.id_field or "")], keys=(col.id_of(i),)))
        else:
            out.append(fact("shapes", f"All {what} pass the validity test.{note}",
                            f"passing polygon features of {role}", tested, "count", refs, keys=(str(tested),)))
    return out + rest


def shapes(w: World, e: Entities, part: str, limit: int) -> list[Fact]:
    areas = _area_facts(w, e, part) if cue(CUE_AREA, part) or cue(CUE_LARGEST, part) or cue(CUE_SMALLEST, part) else []
    validity = _validity_facts(w, e, part) if cue(WORD_VALID, part) else []
    return (validity + areas if validity and not areas else areas + validity)[:limit]


# --- 6. record_lookup --------------------------------------------------------------------------------------------

_MAX_NUM_CHARS = 32


def _num_eq(value: object, number: float) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value == number
    if isinstance(value, float):
        return math.isfinite(value) and value == number
    if isinstance(value, str):
        s = value.strip()
        if not s or len(s) > _MAX_NUM_CHARS:
            return False
        head, sep, tail = s.partition(".")
        if not sep:
            if not head.isdecimal():
                return False
        elif (head and not head.isdecimal()) or (tail and not tail.isdecimal()) or (not head and not tail):
            return False
        try:
            return float(s) == number
        except ValueError:
            return False
    return False


def _describe(col: Collection, index: int) -> str:
    names = [n for n in col.fields if n != col.id_field and col.distinct(n)]
    if names:
        best = max(names, key=lambda n: (col.fill(n), -len(n)))
        if not is_empty(col.props(index).get(best)):
            return f" ({best} {col.props(index).get(best)})"
    return ""


def _numeric_attributes(col: Collection, index: int) -> list[tuple[str, object]]:
    return [(n, v) for n, v in col.props(index).items()
            if n != col.id_field and isinstance(v, (int, float)) and not isinstance(v, bool)][:MAX_ATTRIBUTES]


def _selector(e: Entities, col: Collection) -> tuple[str, str] | None:
    """(field, value) of a value of the part that sits in this collection: it selects one part of a record."""
    for v in e.values:
        for lab, f, actual in v.matches:
            if lab == col.label:
                return f, actual
    return None


def _id_facts(w: World, e: Entities, part: str, own: Entities) -> list[Fact]:
    spans, attributes = [], []
    mentions = [m for m in e.ids if not m.token.isdigit()]
    for mention in mentions[:2]:
        cols = [c for c in w.collections if mention.rows(c.label)]
        cols.sort(key=lambda c: (c.label not in e.roles, mention.token not in c.id_index(), not c.has_z, -c.n))
        for col in cols[:4]:
            rows = list(mention.rows(col.label))
            selector = _selector(e, col)
            if selector:
                rows = [i for i in rows if col.props(i).get(selector[0]) == selector[1]] or rows
            if col.has_z:
                for i in rows[:LISTED]:
                    span = geometry.z_span(col.geometry(i))
                    if span is None:
                        continue
                    what = f"the {selector[1]} part of {mention.token}" if selector else \
                        f"the feature {mention.token} (row {i + 1})"
                    spans.append(fact("record_lookup", f"In {w.role(col.label)}, the geometry of {what} reaches from its "
                                                       f"lowest to its highest Z by {span:.{w.decimals}f} m.",
                                      f"Z span of {mention.token}", f"{span:.{w.decimals}f}", "m",
                                      [RowRef(col.label, i + 1, selector[0] if selector else "")],
                                      keys=(f"{span:.{w.decimals}f}", mention.token)))
            attrs = _numeric_attributes(col, rows[0])
            if attrs:
                text = ", ".join(f"{n} {v}" for n, v in attrs)
                named_f = {m.low for m in e.fields}
                prioritized = [str(v) for n, v in attrs if n.lower() in named_f] + [
                    str(v) for n, v in attrs if n.lower() not in named_f]
                attr_keys = tuple(dict.fromkeys(prioritized))[:4]
                attributes.append(fact("record_lookup", f"In {w.role(col.label)}, the record {mention.token} has the "
                                                        f"numeric attributes {text}.",
                                       f"numeric attributes of {mention.token}", text, "",
                                       [RowRef(col.label, rows[0] + 1, attrs[0][0])], keys=attr_keys))
    lead_spans = bool(own.values or own.ids)
    return (spans + attributes) if lead_spans or not attributes else (attributes + spans)


def _number_facts(w: World, e: Entities) -> list[Fact]:
    """For every field the part names with a number: the row with that number in each file that has the field, and
    for every pair of those rows whether the ids agree and which fields the two files share."""
    return [f for mention, number in e.field_numbers for f in _number_facts_of(w, e, mention, number)]


def _number_facts_of(w: World, e: Entities, mention, number: float) -> list[Fact]:
    out, rows = [], []
    for col, name in holders(w, e, mention):
        hit = next((i for i, v in enumerate(col.column(name)) if _num_eq(v, number)), None)
        if hit is None:
            continue
        rows.append((col, hit))
        out.append(fact("record_lookup", f"In {w.role(col.label)}, the row with {name} {number:g} has {col.id_field} "
                                         f"{col.id_of(hit)}{_describe(col, hit)}.", f"row with {name} {number:g}",
                        col.id_of(hit), "", [RowRef(col.label, hit + 1, name)], keys=(col.id_of(hit),)))
    same_ids, shared_fields = [], []
    for (ca, ia), (cb, ib) in combinations(rows, 2):
        ida, idb = ca.id_of(ia), cb.id_of(ib)
        same = strip_prefix(ida) == strip_prefix(idb)
        same_keys = (strip_prefix(ida),) if same else (ida, idb)
        same_ids.append(fact("record_lookup", (f"The two rows have the same id {strip_prefix(ida)}." if same else
                                               f"The two rows carry ids that differ: {ida} in {w.role(ca.label)} and "
                                               f"{idb} in {w.role(cb.label)}."), "same id", same, "",
                             [RowRef(ca.label, ia + 1, ca.id_field or ""), RowRef(cb.label, ib + 1, cb.id_field or "")],
                             keys=same_keys))
        small, big = sorted((ca, cb), key=lambda c: c.n)
        shared = []
        for name in small.fields:
            other = big.field_named(name)
            if not other:
                continue
            mine = {str(v) for v in small.column(name) if not is_empty(v)}
            if len(mine) < 2:
                continue
            theirs = {str(v) for v in big.column(other) if not is_empty(v)}
            shared.append((len(mine & theirs), name, len(mine)))
        for k, name, m in sorted(shared, key=lambda t: (-t[0], t[1]))[:2]:
            shared_fields.append(fact("record_lookup", f"Field {name} is in both files: {k} of the {m} distinct values "
                                                       f"of {w.role(small.label)} are also values of {w.role(big.label)}.",
                                      f"values of {name} shared", k, "count",
                                      [RowRef(small.label, None, name), RowRef(big.label, None, name)],
                                      keys=(name, str(k))))
    return same_ids[:1] + out + same_ids[1:] + shared_fields


def record_lookup(w: World, e: Entities, part: str, limit: int, own: Entities | None = None) -> list[Fact]:
    own = own if own is not None else e
    out = _number_facts(w, e) if e.field_numbers else []
    if not out:
        out = _id_facts(w, e, part, own)
    return out[:limit]


# --- 7, 8. the documents -----------------------------------------------------------------------------------------

def _role_words(w: World, e: Entities) -> tuple[str, ...]:
    return tuple(sorted({stem for col in named_collections(w, e) for stem in w.disc.get(col.label, ())}))


def catalogue(w: World, e: Entities, part: str, limit: int) -> list[Fact]:
    return docs.catalogue_facts(w.catalogues, part, limit, role_words=_role_words(w, e))


def doc(w: World, e: Entities, part: str, limit: int, question: str = "") -> list[Fact]:
    words: set[str] = set()
    for col in named_collections(w, e):
        for name in col.fields:
            distinct = col.distinct(name)
            if distinct and len(distinct) <= 30 and name != col.id_field:
                words.update(distinct)
    for mention in e.values:
        words.add(mention.text)
        for _, field_name, actual in mention.matches:
            words.add(actual)
            words.add(field_name)
            for piece in field_name.split("_"):
                if len(piece) >= 4:
                    words.add(piece)
    for prefix in e.prefixes:
        bare = prefix.rstrip("_")
        if len(bare) >= 4:
            words.add(bare)
    return docs.doc_sentence_facts(part, question or part, w.catalogues, w.guide_texts, limit,
                                   value_words=tuple(sorted(words)))
