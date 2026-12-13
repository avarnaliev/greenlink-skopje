"""The facts of the non-geometric kinds of the georeg family. Every function has the signature
`(extract, q, p, text, words) -> list[Fact]`: `q` are the mentions of the whole Question with its Context, `p` those
of the part, `text` the part. The program computes every count, sum, share and total; a sentence holds the finished
values. Each function gives its facts most relevant first and [] when it has nothing to say. No value of a
particular extract is known here: every id, name and number is read from the extract or the question.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

from genai_skopje.georeg.entities import Mentions, cue, ordered_stems, stem, stems_of
from genai_skopje.georeg import measures
from genai_skopje.georeg.load import COLLECTION, FEATURES, GUIDE, RECORDS, Building, Extract, fold
from genai_skopje.georeg.render import (Fact, RowRef, at, by_round, chosen_buildings, fact, fixed, has, listing, percent,
                                     plot_places, plural, truth, whole)
from genai_skopje.georeg.words import Words

_OP_TEXT = {">": "more than", ">=": "at least", "<": "fewer than", "<=": "at most", "==": "exactly"}
_SENTENCES = re.compile(r"(?<=[.!?])\s+")


def ranked(items: Sequence[tuple[Sequence[str], Fact]], text: str, by_mention: bool = False) -> list[Fact]:
    """The facts by how many of their keywords (base words) the text has, the given order settling a tie; with
    `by_mention`, on a tie the fact whose keyword the text names first comes first."""
    found = stems_of(text)
    order = ordered_stems(text)
    scored = []
    for number, (words, item) in enumerate(items):
        keys = {stem(word) for word in words} & found
        place = min((order.index(key) for key in keys), default=len(order)) if by_mention else 0
        scored.append((-len(keys), place, number, item))
    return [row[3] for row in sorted(scored, key=lambda row: row[:3])]


def _name(extract: Extract, role: str) -> str:
    info = extract.file(role)
    return info.source.original_file if info else role


def _key(extract: Extract, role: str) -> str:
    info = extract.file(role)
    return info.key if info else role


# ---------------------------------------------------------------- record, overview


def record(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """One building's record: the marker, the field of the outline and its geometry type, the status."""
    groups = []
    found = stems_of(text)
    asks_marker = cue(found, w.record_words)
    asks_outline = cue(found, w.outline_words)
    records, features = _name(extract, RECORDS), extract.file(FEATURES)
    for item in chosen_buildings(extract, q, p, w.max_buildings):
        rows, items = at(extract, item), []
        kind = item.shape.get("type") if item.shape else None
        where = (f"; in {features.source.original_file} it is the geometry of the feature"
                 if kind and features and features.key in item.places else "")
        combined: list[Fact] = []
        if item.point_text:
            lon, lat = item.point_text
            if kind and asks_marker and asks_outline:
                both_places = (*at(extract, item, "point"), *at(extract, item, "shape"))
                if features and features.key in item.places:
                    both_places = (*both_places, RowRef(features.key, item.places[features.key]))
                combined.append(fact(
                    f"marker and outline of {item.rnb_id}", f"{lon}, {lat}",
                    f"The marker of building {item.rnb_id} (field point, WGS84) is at longitude {lon} and latitude "
                    f"{lat}; the outline field is shape of {records}, with geometry type {kind}{where}.",
                    both_places, keys=(lon, lat, "shape", kind)))
            items.append((("longitude", "latitude", "coordinates", "marker", "wgs84", "point", "map"), fact(
                f"marker of {item.rnb_id}", f"{lon}, {lat}",
                f"The marker of building {item.rnb_id} (field point, WGS84) is at longitude {lon} and latitude "
                f"{lat}.", at(extract, item, "point"), keys=(lon, lat))))
        else:
            items.append((("longitude", "latitude", "marker"), fact(
                f"marker of {item.rnb_id}", "none", f"Building {item.rnb_id} has no point field.", rows,
                keys=("no point",))))
        if kind:
            places = at(extract, item, "shape")
            if features and features.key in item.places:
                places = (*places, RowRef(features.key, item.places[features.key]))
            items.append((("outline", "shape", "geometry", "field", "type", "polygon"), fact(
                f"outline of {item.rnb_id}", kind,
                f"The outline of building {item.rnb_id} is the field shape of {records}, with geometry type "
                f"{kind}{where}.", places, keys=("shape", kind))))
        status = "not given" if item.status is None else item.status
        active = "not given" if item.is_active is None else truth(item.is_active)
        items.append((("status", "active"), fact(f"status of {item.rnb_id}", status,
                                                 f"Building {item.rnb_id} has status {status} and is_active "
                                                 f"{active}.", at(extract, item, "status"), keys=(status, active))))
        groups.append([*combined, *ranked(items, text)])
    return by_round(groups)


def _repeats(ids: Sequence[str]) -> list[str]:
    return [name for name, count in Counter(ids).items() if count > 1]


def overview(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The extract as a whole: records, distinct ids, repeats, geometry types."""
    out = []
    for info in extract.files:
        if not info.ids and info.role != RECORDS:
            continue
        again = _repeats(info.ids)
        kind = "records file" if info.role == RECORDS else "file"
        what = "building records" if info.role == RECORDS else "objects"
        repeat = ("no rnb_id repeats" if not again else
                  f"{plural(len(again), 'rnb_id repeats', 'rnb_ids repeat')}: {listing(again, w.list_limit)}")
        ov_keys = (str(info.count), "no rnb_id repeats") if not again else (str(info.count), str(len(again)), *again[:2])
        out.append(fact(f"records of {info.source.original_file}", info.count,
                        f"The {kind} {info.source.original_file} has {info.count} {what} and {len(set(info.ids))} "
                        f"distinct rnb_id values; {repeat}.", [RowRef(info.key)], keys=ov_keys))
    shapes = Counter((item.shape.get("type") if item.shape else None) or "none" for item in extract.buildings)
    order = sorted(shapes.items(), key=lambda row: (-row[1], row[0]))
    out.append(fact("geometry types of shape", ", ".join(f"{k} {v}" for k, v in order),
                    f"Geometry types of the shape field in {_name(extract, RECORDS)}: "
                    f"{', '.join(f'{k} {v}' for k, v in order)}.", [RowRef(_key(extract, RECORDS))],
                    keys=tuple(f"{k} {v}" for k, v in order[:4])))
    return ranked([(("record", "repeat", "duplicate", "unique", "distinct", "import") if number == 0 else
                    ("geometry", "type", "shape", "polygon", "point", "multipolygon"), item)
                   for number, item in enumerate(out)], text) if len(out) > 1 else out


# ---------------------------------------------------------------- addresses


def _street(address) -> str:
    return " ".join(part for part in (address.street_number, address.street_rep, address.street) if part)


def addresses(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """One building's address links: totals, then one fact per address."""
    groups = []
    for item in chosen_buildings(extract, q, p, w.max_buildings):
        links = item.addresses
        per_source = ", ".join(f"{name} {sum(a.source == name for a in links)}" for name in extract.address_sources)
        no_ban = sum(not (a.ban_id or "").strip() for a in links)
        src_counts = [str(sum(a.source == name for a in links)) for name in extract.address_sources[:2]]
        items = [(("count", "total", "many", "source", "link", "ban_id", "without"), fact(
            f"address links of {item.rnb_id}", len(links),
            f"Building {item.rnb_id} has {len(links)} address links" + (f"; by source: {per_source}" if per_source
                                                                         else "") + f"; {no_ban} without ban_id.",
            at(extract, item, "addresses"), keys=(str(len(links)), *src_counts, str(no_ban))))]
        if links:
            items.append((("id", "ids", "list"), fact(
                f"address ids of {item.rnb_id}", ", ".join(a.id for a in links),
                f"The address ids of building {item.rnb_id} are: {', '.join(a.id for a in links)}.",
                at(extract, item, "addresses"), keys=tuple(a.id for a in links[:4]))))
        for a in links:
            zipcode = (a.city_zipcode or "").strip() or "blank"
            items.append((("postal", "zip", "postcode", "street", "number", "rep", "ban_id", "city",
                           stem(a.street)), fact(
                f"address {a.index + 1} of {item.rnb_id}", a.id,
                f"Address link {a.index + 1} of building {item.rnb_id}: {_street(a) or 'no street'}, postal code "
                f"{zipcode}, address id {a.id}, ban_id {a.ban_id or 'none'}, source {a.source}.",
                at(extract, item, f"addresses/{a.index}"), keys=(a.id, a.ban_id or "none", zipcode))))
        groups.append(ranked(items, text))
    return by_round(groups)


def _hits_text(extract: Extract, hits) -> tuple[str, str, list[RowRef]]:
    """The buildings of address hits as text, their ids, and the places of the links."""
    by_building: dict[str, list[str]] = {}
    refs: list[RowRef] = []
    for rnb_id, a in hits:
        by_building.setdefault(rnb_id, []).append(a.id)
        refs.extend(at(extract, extract.by_id[rnb_id], f"addresses/{a.index}"))
    parts = [f"{rnb_id} ({'address id' if len(ids) == 1 else 'address ids'} {', '.join(ids)})"
             for rnb_id, ids in by_building.items()]
    return ", ".join(parts), ", ".join(by_building), refs


def address_lookup(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """For the house numbers a part names: their buildings and address ids, a shared building, several buildings."""
    found = p.addresses or q.addresses
    singles, distinct, shared = [], [], []
    for item in found:
        if not item.hits:
            singles.append((("linked",), fact(f"buildings of {item.text}", "none",
                                              f"No address link of the extract matches {item.text}.", whole(extract),
                                              keys=("No address link",))))
            continue
        described, ids, refs = _hits_text(extract, item.hits)
        many = len(item.buildings)
        singles.append((("linked", "which"), fact(
            f"buildings of {item.text}", ids,
            f"{item.text} is linked to {'buildings' if many > 1 else 'building'} {described}.", refs,
            keys=(*item.buildings[:2], *(a.id for _, a in item.hits[:2])))))
        if many > 1:
            distinct.append((("different", "distinct", "separate", "merge"), fact(
                f"different buildings of {item.text}", many,
                f"{item.text} is linked to {many} different buildings ({ids}).", refs,
                keys=(str(many), *item.buildings[:3]))))
    for first in range(len(found)):
        for second in range(first + 1, len(found)):
            for rnb_id in dict.fromkeys(found[first].buildings):
                if rnb_id not in found[second].buildings:
                    continue
                one = [a for i, a in found[first].hits if i == rnb_id]
                two = [a for i, a in found[second].hits if i == rnb_id]
                shared.append((tuple(w.same_words), fact(
                    f"shared building of {found[first].text} and {found[second].text}", rnb_id,
                    f"Both {found[first].text} and {found[second].text} belong to building {rnb_id} "
                    f"(address ids {', '.join(a.id for a in one)} and {', '.join(a.id for a in two)}).",
                    [*_hits_text(extract, [(rnb_id, a) for a in one])[2],
                     *_hits_text(extract, [(rnb_id, a) for a in two])[2]],
                    keys=(rnb_id, *(a.id for a in one[:1]), *(a.id for a in two[:2])))))
    return ranked([*shared, *singles, *distinct], text)


def _condition(p: Mentions, w: Words) -> tuple[str, int]:
    """The comparator and number of links the part asks for, by default more than the threshold of the words."""
    for item in p.counts:
        if item.op:
            return item.op, int(item.value)
    return ">", w.default_link_threshold


def _meets(op: str, count: int, bound: int) -> bool:
    return {">": count > bound, ">=": count >= bound, "<": count < bound, "<=": count <= bound,
            "==": count == bound}[op]


def address_stats(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """Address counts over the whole extract."""
    whole = RowRef(_key(extract, RECORDS))
    every = extract.buildings
    rows = [a for item in every for a in item.addresses]
    none = sum(not item.addresses for item in every)
    no_ban = sum(bool(item.addresses) and any(not (a.ban_id or "").strip() for a in item.addresses) for item in every)
    ids = Counter(a.id for a in rows)
    repeated = sum(count > 1 for count in ids.values())
    zips = sorted({(a.city_zipcode or "").strip() for a in rows} - {""})
    blank = sum(not (a.city_zipcode or "").strip() for a in rows)
    insee = sorted({(a.city_insee_code or "").strip() for a in rows} - {""})
    op, bound = _condition(p, w)
    chosen = [item for item in every if _meets(op, len(item.addresses), bound)]
    links = sum(len(item.addresses) for item in chosen)
    per_source = ", ".join(f"{name} {sum(a.source == name for a in rows)}" for name in extract.address_sources)
    items = [
        (("without", "no", "none", "lack", "address"), fact(
            "buildings without address links", none,
            f"{plural(none, 'building')} {has(none)} no address link.", [whole], keys=(str(none),))),
        (("ban_id", "ban", "least", "missing"), fact(
            "buildings with a missing ban_id", no_ban,
            f"{plural(no_ban, 'building')} {has(no_ban)} at least one address link and at least "
            f"one of {'its' if no_ban == 1 else 'their'} address links has no ban_id.", [whole], keys=(str(no_ban),))),
        (("row", "distinct", "id", "unique", "repeat", "link"), fact(
            "address link rows", len(rows),
            f"There are {plural(len(rows), 'address link row')} with {plural(len(ids), 'distinct address id')}; "
            f"{plural(repeated, 'address id')} {'appears' if repeated == 1 else 'appear'} in more than one row.",
            [whole], keys=(str(len(rows)), str(len(ids)), str(repeated)))),
        (("postal", "zip", "postcode", "code", "blank"), fact(
            "postal codes", len(zips),
            f"The distinct nonblank postal codes are: {listing(zips, w.list_limit) or 'none'} "
            f"({plural(len(zips), 'code')}); "
            f"{plural(blank, 'address link')} {has(blank)} a blank postal code.", [whole],
            keys=tuple(zips[:4]) or (str(len(zips)),))),
        (("insee", "commune", "city", "code"), fact(
            "commune INSEE codes", len(insee),
            f"The distinct commune INSEE codes are: {listing(insee, w.list_limit) or 'none'} "
            f"({plural(len(insee), 'code')}).", [whole], keys=tuple(insee[:4]) or (str(len(insee)),))),
        (("more", "least", "than", "exactly", "fewer", "most", "multiple", "several", "many"), fact(
            "buildings by address links", len(chosen),
            f"{plural(len(chosen), 'building')} {has(len(chosen))} {_OP_TEXT[op]} "
            f"{plural(bound, 'address link')}, with {plural(links, 'address link')} among "
            f"{'it' if len(chosen) == 1 else 'them'}.", [whole], keys=(str(len(chosen)), str(links)))),
        (("source", *(stem(name) for name in extract.address_sources)), fact(
            "address links by source", per_source,
            f"Address links by source: {per_source}.", [whole],
            keys=tuple(str(sum(a.source == name for a in rows)) for name in extract.address_sources[:4]))),
    ]
    return ranked(items, text, by_mention=True)


# ---------------------------------------------------------------- external references


def ext_ids(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """One building's external references, the sources the part names first."""
    named = [name for name in p.sources if name in extract.ext_sources]
    groups = []
    for item in chosen_buildings(extract, q, p, w.max_buildings):
        order = sorted(item.ext_ids, key=lambda e: named.index(e.source) if e.source in named else len(named))
        sources = ", ".join(dict.fromkeys(e.source for e in item.ext_ids))
        src_list = list(dict.fromkeys(e.source for e in item.ext_ids))
        summary = fact(f"external references of {item.rnb_id}", len(item.ext_ids),
                       f"Building {item.rnb_id} has {len(item.ext_ids)} external references"
                       + (f", from the sources {sources}." if sources else "."), at(extract, item, "ext_ids"),
                       keys=(str(len(item.ext_ids)), *src_list[:3]))
        each = [fact(f"{e.source} reference of {item.rnb_id}", e.id,
                     f"Building {item.rnb_id} has an external reference from {e.source}: id {e.id}, source_version "
                     f"{e.source_version}, created_at {e.created_at}.",
                     at(extract, item, f"ext_ids/{e.index}"), keys=(e.id, e.source_version, e.created_at))
                for e in order]
        missing = [fact(f"no {name} reference of {item.rnb_id}", 0,
                        f"Building {item.rnb_id} has no external reference from {name}.",
                        at(extract, item, "ext_ids"), keys=("no external reference",)) for name in named
                   if not any(e.source == name for e in item.ext_ids)]
        groups.append([*each, *missing, summary] if named else [summary, *each])
    return by_round(groups)


def ext_stats(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """References over the extract: with and without a source, or the counts per source."""
    whole = RowRef(_key(extract, RECORDS))
    sets = {item.rnb_id: {e.source for e in item.ext_ids} for item in extract.buildings}
    named = [name for name in p.sources if name in extract.ext_sources]
    out = []
    if len(named) >= 2 and cue(stems_of(text), w.negation_words):
        first, second = named[0], named[1]
        found = sorted(rnb_id for rnb_id, names in sets.items() if first in names and second not in names)
        out.append(fact(f"{first} but not {second}", len(found),
                        f"{plural(len(found), 'building')} {has(len(found))} an external reference from "
                        f"{first} but none from {second}"
                        + (f": {listing(found, w.list_limit)}." if found else "."), [whole],
                        keys=(str(len(found)), *found[:3])))
    per = ", ".join(f"{name} {sum(name in names for names in sets.values())}" for name in extract.ext_sources)
    nothing = sum(not names for names in sets.values())
    out.append(fact("buildings by reference source", per,
                    f"Buildings with an external reference, by source: {per}; {plural(nothing, 'building')} "
                    f"{has(nothing)} no external reference.", [whole],
                    keys=(*(str(sum(name in names for names in sets.values())) for name in extract.ext_sources[:3]),
                          str(nothing))))
    for name in named[:2] if len(named) < 2 or len(out) == 1 else ():
        have = sum(name in names for names in sets.values())
        out.append(fact(f"{name} references", have,
                        f"{plural(have, 'building')} {has(have)} an external reference from {name} "
                        f"and {plural(len(sets) - have, 'building')} {'has' if len(sets) - have == 1 else 'have'} "
                        f"none from {name}.", [whole], keys=(str(have), str(len(sets) - have))))
    return out


# ---------------------------------------------------------------- plots


def plots(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """One building's parcel links with their bdg_cover_ratio values, their sum, and the footprint left over after
    the ratios are taken off (needs the details file)."""
    if not extract.has_plots:
        return []
    decimals = q.decimals
    named = p.parcels or q.parcels
    groups = []
    for item in chosen_buildings(extract, q, p, w.max_buildings):
        if item.plots is None:
            continue
        links = item.plots
        items = [(("count", "many", "number", "parcel"), fact(
            f"parcel links of {item.rnb_id}", len(links), f"Building {item.rnb_id} has {len(links)} parcel links.",
            plot_places(extract, item, "plots"), keys=(str(len(links)),)))]
        scored = [x for x in links if x.bdg_cover_ratio is not None]
        if scored:
            top = max(scored, key=lambda x: x.bdg_cover_ratio)
            items.append((("largest", "most", "greatest", "highest", "biggest", "maximum", "cover", "parcel"), fact(
                f"largest parcel of {item.rnb_id}", percent(top.bdg_cover_ratio, decimals),
                f"The parcel with the largest bdg_cover_ratio for building {item.rnb_id} is {top.id}: "
                f"bdg_cover_ratio {top.bdg_cover_ratio!r} = {percent(top.bdg_cover_ratio, decimals)}.",
                plot_places(extract, item, f"plots/{top.index}"),
                keys=(top.id, fixed(top.bdg_cover_ratio * 100, decimals)))))
        own: list[Fact] = []
        for pid in named:
            match = next((x for x in links if x.id == pid), None)
            if match is None:
                own.append(fact(f"parcel {pid} of {item.rnb_id}", "none",
                                f"Parcel {pid} is not among the parcel links of building {item.rnb_id}.",
                                plot_places(extract, item, "plots"), keys=("not among", pid)))
            elif match.bdg_cover_ratio is not None:
                own.append(fact(
                    f"parcel {pid} of {item.rnb_id}", percent(match.bdg_cover_ratio, decimals),
                    f"Parcel {pid} of building {item.rnb_id}: bdg_cover_ratio {match.bdg_cover_ratio!r} = "
                    f"{percent(match.bdg_cover_ratio, decimals)}.",
                    plot_places(extract, item, f"plots/{match.index}"),
                    keys=(pid, fixed(match.bdg_cover_ratio * 100, decimals))))
        if scored:
            total = math.fsum(x.bdg_cover_ratio for x in scored)
            items.append((("sum", "total", "together", "combined", "add", "all", "outside"), fact(
                f"cover ratios of {item.rnb_id} added", percent(total, decimals),
                f"The bdg_cover_ratio values of the {len(scored)} parcels of building {item.rnb_id} add up to "
                f"{percent(total, decimals)}.", plot_places(extract, item, "plots"),
                keys=(fixed(total * 100, decimals),))))
            each = ", ".join(f"{x.id} {percent(x.bdg_cover_ratio, decimals)}" for x in scored)
            items.append((("list", "each", "parcel"), fact(
                f"parcel shares of {item.rnb_id}", each,
                f"The bdg_cover_ratio of each parcel of building {item.rnb_id}: {each}.",
                plot_places(extract, item, "plots"), keys=tuple(x.id for x in scored[:4]))))
        # The parcels the part names come first, the rest by the words of the part.
        rest = ranked(items, text)
        listed = [*own, *rest] if p.parcels else ranked([*items, *(((), x) for x in own)], text)
        measured = measures.footprint_of(extract, q, p, item.rnb_id, w)
        if scored and measured is not None:
            area, code = measured
            left = area * (1 - total)
            remainder = fact(
                f"footprint of {item.rnb_id} left after its parcels", fixed(left, decimals),
                f"The cover ratios of building {item.rnb_id} sum to {percent(total, decimals)} (s = {total:.12g}); "
                f"{fixed(area, decimals)} m² × (1 − s) = {fixed(left, decimals)} m² in EPSG:{code}.",
                plot_places(extract, item, "plots"),
                keys=(fixed(total * 100, decimals), fixed(left, decimals)))
            listed = [remainder, *listed] if cue(stems_of(text), w.outside_words) else [*listed, remainder]
        groups.append(listed)
    return by_round(groups)


# ---------------------------------------------------------------- join rows


def _length(item: Building, name: str) -> int | None:
    if name == "plots":
        return None if item.plots is None else len(item.plots)
    return len(item.addresses if name == "addresses" else item.ext_ids)


def join_rows(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The rows of the join on rnb_id of two or more list fields of a building: the product of the list lengths, and
    how many distinct rnb_id values those rows hold."""
    names = [n for n in (p.list_fields or q.list_fields) if n != "plots" or extract.has_plots]
    if len(names) < 2:
        return []
    named = chosen_buildings(extract, q, p, w.max_buildings)

    def rows_of(item: Building) -> tuple[int, str]:
        sizes = [_length(item, n) or 0 for n in names]
        return math.prod(sizes), " × ".join(str(s) for s in sizes)

    def distinct(counts: Sequence[int]) -> str:
        return plural(sum(count > 0 for count in counts), "distinct rnb_id")

    order = ordered_stems(text)
    b_pos = min((order.index(stem(x)) for x in w.noun_building if stem(x) in order), default=len(order))
    r_pos = min((order.index(stem(x)) for x in w.row_words if stem(x) in order), default=len(order))
    asks_buildings = b_pos < len(order) and not p.list_fields and b_pos < r_pos

    out = []
    for item in named:
        count, product = rows_of(item)
        listed = ", ".join(f"{n} {_length(item, n) or 0}" for n in names)
        if asks_buildings:
            n_distinct = int(count > 0)
            out.append(fact(f"buildings represented by joined rows of {item.rnb_id}", n_distinct,
                            f"The {plural(count, 'joined row')} of building {item.rnb_id} represent "
                            f"{plural(n_distinct, 'building')} ({distinct([count])}: {item.rnb_id}).",
                            at(extract, item),
                            keys=(str(n_distinct), plural(n_distinct, "building"), item.rnb_id)))
        out.append(fact(f"joined rows of {item.rnb_id}", count,
                        f"Building {item.rnb_id}, list lengths: {listed}; joined on rnb_id: {product} = "
                        f"{plural(count, 'row')}, with {distinct([count])}.", at(extract, item),
                        keys=(str(count), str(int(count > 0)))))
    if len(named) > 1:
        counts = [rows_of(item)[0] for item in named]
        out.append(fact("joined rows of the named buildings", sum(counts),
                        f"For the {len(named)} buildings named, the joins of {' and '.join(names)} on rnb_id give "
                        f"{plural(sum(counts), 'row')} in all, with {distinct(counts)}.",
                        [r for item in named for r in at(extract, item)],
                        keys=(str(sum(counts)), str(sum(c > 0 for c in counts)))))
    if not named:
        counts = [rows_of(item)[0] for item in extract.buildings]
        out.append(fact("joined rows of the extract", sum(counts),
                        f"Over the {len(extract.buildings)} buildings the joins of {' and '.join(names)} on rnb_id "
                        f"give {plural(sum(counts), 'row')} in all, with {distinct(counts)}.", whole(extract),
                        keys=(str(sum(counts)), str(sum(c > 0 for c in counts)))))
    return out


# ---------------------------------------------------------------- collection


def _words_of(name: str) -> set[str]:
    return {stem(item) for item in re.split(r"[._\s]+", name) if item}


def collection(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The fields of the collection record: the booleans first, then those that share words with the part."""
    if not extract.collection:
        return []
    key = _key(extract, COLLECTION)
    found = stems_of(text)
    flags = [(n, v) for n, v in extract.collection if isinstance(v, bool)]
    out = []
    folded = fold(text)
    # A string value of the record that the part writes (a place name, say) comes first, with its field.
    named = [(n, v) for n, v in extract.collection if isinstance(v, str) and v.strip()
             and re.search(r"(?<!\w)" + re.escape(fold(v.strip())) + r"(?!\w)", folded)]
    tail = f"; its boolean fields: {', '.join(f'{n} {truth(v)}' for n, v in flags)}" if flags else ""
    for name, value in named:
        out.append(fact(f"collection field {name}", value, f"Collection record: {name} is {value}{tail}.",
                        [RowRef(key, None, name), *(RowRef(key, None, n) for n, _ in flags)],
                        keys=(*(n for n, _ in flags[:3]), str(value))))
    if flags and not named:
        text_flags = ", ".join(f"{n} is {truth(v)}" for n, v in flags)
        out.append(fact("boolean fields of the collection", len(flags),
                        f"Boolean fields of the collection record: {text_flags}.", [RowRef(key)],
                        keys=tuple(n for n, _ in flags[:4])))
    rest = [(n, v) for n, v in extract.collection if not isinstance(v, bool) and (n, v) not in named]
    shared = sorted(rest, key=lambda row: -len((_words_of(row[0]) | {stem(x) for x in re.findall(r"\w+", str(row[1]))})
                                               & found))
    for name, value in [*shared, *flags]:
        shown = truth(value) if isinstance(value, bool) else value
        val_key = (str(shown),) if isinstance(shown, (int, float)) or (isinstance(shown, str) and len(shown) <= 40) else ()
        out.append(fact(f"collection field {name}", shown,
                        f"Collection field {name}: {shown}.",
                        [RowRef(key, None, name)], keys=(name, *val_key)))
    return out


# ---------------------------------------------------------------- guide


_GUIDE_NEGATION = re.compile(r"(?<!\w)not\s+[A-Za-z0-9_-]+(?:\s+[A-Za-z0-9_-]+){0,4}")


def _guide_keys(sentence: str) -> tuple[str, ...]:
    """Literal negation-caveat clauses of a guide sentence (up to two), for the value guard."""
    return tuple(match.group(0) for match in _GUIDE_NEGATION.finditer(sentence))[:2]


def _prefix_match(word: str, other: str, size: int) -> bool:
    if word == other:
        return True
    if min(len(word), len(other)) < size:
        return False
    return word.startswith(other) or other.startswith(word)


def guide(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """Sentences of the guide that explain the fields a part names or share its words, and the distribution of the
    values of each top-level scalar field the part names. A sentence scores the words of the part it has, each word
    once and weighted by its rarity among the sentences of the guide; a field named literally dominates."""
    named = list(dict.fromkeys([*p.fields, *p.plain_fields])) or list(q.question_fields)
    stops = {stem(item) for item in w.guide_stop_words}
    wanted = list(dict.fromkeys(item for item in ordered_stems(text) if item not in stops and len(item) > 2))
    rows: list[tuple[str, int, int, set[str], str]] = []
    for index, line in enumerate(extract.guide):
        if not re.search(r"[.!?]", line.text):
            continue  # a title line has no sentence end
        for number, sentence in enumerate(_SENTENCES.split(line.text)):
            sentence = sentence.strip()
            if sentence:
                rows.append((sentence, index, number, {item for item in ordered_stems(sentence) if item not in stops},
                             fold(sentence)))
    matches = [[word for word in wanted if any(_prefix_match(word, g, w.guide_prefix_letters) for g in have)]
               for _, _, _, have, _ in rows]
    weight = {word: (math.log((1 + len(rows)) / (1 + sum(word in found for found in matches))) + 1)
              for word in wanted}
    named_bonus = 10 * (math.log(1 + len(rows)) + 1)
    scored: list[tuple[float, int, int, int, str, int]] = []
    for (sentence, index, number, _, low), found in zip(rows, matches):
        score = named_bonus * sum(re.search(rf"(?<![\w]){re.escape(name.lower())}(?![\w])", low) is not None
                                  for name in named)
        score += sum(weight[word] for word in found)
        if score:
            first_hit = min((wanted.index(word) for word in found), default=len(wanted))
            scored.append((-score, first_hit, index, number, sentence, extract.guide[index].line))
    scored.sort(key=lambda row: row[:4])
    scored = [row for row in scored if -row[0] * 2 >= -scored[0][0]]
    guide_facts = [fact("guide sentence", f"line {line}", f"Guide, line {line}: {sentence}",
                        [RowRef(_guide_key(extract), line)], keys=_guide_keys(sentence))
                   for _, _, _, _, sentence, line in scored[:w.guide_sentences]]
    scalar = {name for item in extract.buildings for name in item.values}
    spread = []
    for name in named:
        if name not in scalar:
            continue
        counts = Counter("null" if item.values.get(name) is None else truth(item.values[name])
                         for item in extract.buildings)
        order = sorted(counts.items(), key=lambda row: (-row[1], row[0]))
        text_counts = listing([f"{value} {count}" for value, count in order], w.list_limit)
        spread.append(fact(f"values of {name}", text_counts,
                           f"Values of {name} over the {len(extract.buildings)} buildings: {text_counts}.",
                           [RowRef(_key(extract, RECORDS), None, name)],
                           keys=tuple(value for value, _ in order[:4])))
    if guide_facts and spread:
        lead = guide_facts[0]
        joined = spread[:2]
        combined = fact(
            lead.name, lead.value,
            " ".join([lead.sentence, *(item.sentence for item in joined)]),
            [*lead.refs, *(ref for item in joined for ref in item.refs)],
            keys=(*(key for item in joined for key in item.keys), *lead.keys))
        return [combined, *spread[2:], *guide_facts[1:]]
    return [*guide_facts[:1], *spread, *guide_facts[1:]]


def _guide_key(extract: Extract) -> str:
    return _key(extract, GUIDE)


# ---------------------------------------------------------------- costs


def _symbol(amount: float, sign: str, decimals: int, signs: Sequence[str]) -> str:
    return f"{sign}{fixed(amount, decimals)}" if sign in signs else f"{fixed(amount, decimals)} {sign}"


def _rate_units(folded: str, w: Words) -> tuple[dict[str, str], bool]:
    """Read general rate-unit clauses (`[item] <per_word> [distinct] <target>`) from `folded`:
    returns a mapping from defined unit nouns to their countable kind ("building", "link", "distinct")
    and whether the text mentions a per-row alternative unit."""
    per_re = "|".join(rf"\b{re.escape(item)}\b" for item in sorted(w.per_words, key=len, reverse=True))
    pattern = re.compile(rf"(?:(?P<item>[a-z]+)\s+)?(?:{per_re})\b")
    building_nouns = {stem(x) for x in w.noun_building}
    link_nouns = {stem(x) for x in w.noun_link}
    row_nouns = {stem(x) for x in w.row_words}
    distinct_nouns = {stem(x) for x in w.distinct_words}
    stops = {x for x in w.noun_stops if x != "of"} | {stem(x) for x in w.per_words}
    aliases: dict[str, str] = {}
    rows_alt = False
    for match in pattern.finditer(folded):
        after = re.split(r"[,.;:?!]", folded[match.end():], maxsplit=1)[0]
        tail_words: list[str] = []
        for token in re.findall(r"[a-z]+", after)[:5]:
            if token in stops:
                break
            tail_words.append(stem(token))
        if not tail_words:
            continue
        tail_set = set(tail_words)
        is_distinct = bool(tail_set & distinct_nouns)
        if tail_set & row_nouns:
            target = "row"
            rows_alt = True
        elif tail_set & link_nouns:
            target = "distinct" if is_distinct else "link"
        elif tail_set & building_nouns:
            target = "building"
        else:
            continue
        item = match["item"]
        if item and item not in stops and stem(item) not in (building_nouns | link_nouns | row_nouns):
            aliases.setdefault(stem(item), "link" if target == "row" else target)
    return aliases, rows_alt


def costs(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """Money rates of the part applied to counts of the extract, every factor and the total written out."""
    rates = p.money or q.money
    if not rates:
        return []
    decimals = q.decimals
    op, bound = _condition(p, w) if any(item.op for item in p.counts) else (None, 0)
    chosen = [item for item in extract.buildings if op is None or _meets(op, len(item.addresses), bound)]
    links = [a for item in chosen for a in item.addresses]
    folded = fold(text)
    aliases, rows_alt = _rate_units(folded, w)
    building_nouns, link_nouns = {stem(x) for x in w.noun_building}, {stem(x) for x in w.noun_link}

    def kind_of(noun: str) -> str:
        """The count a noun stands for: a rate unit bound by a per-clause or a known building/link noun."""
        here = [stem(x) for x in noun.split()]
        for word in here:
            if word in aliases:
                return aliases[word]
        here_set = set(here)
        return "link" if here_set & link_nouns else "building" if here_set & building_nouns else ""

    counts = {"building": len(chosen), "link": len(links), "distinct": len({a.id for a in links})}
    names = {"building": "building", "link": "address link", "distinct": "distinct address"}
    selection = "" if op is None else f" (among buildings with {_OP_TEXT[op]} {plural(bound, 'address link')})"

    def total(per_row: bool) -> tuple[float, str] | None:
        terms, amount = [], 0.0
        for rate in rates:
            kind = kind_of(rate.noun) if rate.noun else "flat"
            if kind == "":
                continue
            money = _symbol(rate.amount, rate.sign, decimals, w.currency_signs)
            if kind == "flat":
                terms.append(money)
                amount += rate.amount
                continue
            effective = "link" if per_row and kind in ("building", "distinct") else kind
            used = counts[effective]
            terms.append(f"{plural(used, names[effective])} × {money}")
            amount += used * rate.amount
        return (amount, " + ".join(terms)) if terms else None

    first = total(False)
    if first is None:
        return []
    sign = rates[0].sign
    base_text = f"{first[1]} = {_symbol(first[0], sign, decimals, w.currency_signs)}{selection}"
    other = total(True) if rows_alt else None
    if other is not None:
        gap = other[0] - first[0]
        if math.isclose(gap, 0.0, abs_tol=1e-9):
            diff = f"no difference ({_symbol(0.0, sign, decimals, w.currency_signs)}) from the first total"
        else:
            side = "more" if gap > 0 else "less"
            diff = f"{_symbol(abs(gap), sign, decimals, w.currency_signs)} {side} than the first total"
        out = [fact("total cost", fixed(first[0], decimals),
                    f"{base_text}; per address link row: {other[1]} = "
                    f"{_symbol(other[0], sign, decimals, w.currency_signs)}, {diff}.",
                    [RowRef(_key(extract, RECORDS))],
                    keys=(fixed(first[0], decimals), fixed(other[0], decimals), fixed(abs(gap), decimals)))]
    else:
        cost_keys = (fixed(first[0], decimals), str(len(chosen))) if op is not None else (fixed(first[0], decimals),)
        out = [fact("total cost", fixed(first[0], decimals), f"{base_text}.",
                    [RowRef(_key(extract, RECORDS))], keys=cost_keys)]
    out.append(fact("counts for the cost", len(chosen),
                    f"The set has {plural(len(chosen), 'building')} and {plural(len(links), 'address link')} "
                    f"({counts['distinct']} distinct address ids){selection}.",
                    [RowRef(_key(extract, RECORDS))],
                    keys=(str(len(chosen)), str(len(links)), str(counts["distinct"]))))
    return out
