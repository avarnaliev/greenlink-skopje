"""The menu of the georeg family, the kinds the program is sure of for a part, and the dispatch from a kind to the function
that computes its facts.

A kind is a computation with parameters, not a question: each of the nine kinds below takes its parameters from the
entities the part mentions (building ids, parcel ids, address mentions, list-field names written as in the data, sources,
money amounts, comparator quantities, a value or a file name of the collection record) and from general words of the
quantity asked (distance, area, share, count, units). Inside a kind the facts the part asks for come first.

EXTENSION POINT: `DISPATCH` maps a kind id to `function(extract, q, p, text, words) -> list[Fact]` (q: the mentions of
the whole Question with its Context, p: those of the part, text: the part).
"""

import re
from collections.abc import Callable, Sequence

from genai_skopje.families.provider import Kind
from genai_skopje.georeg import facts, measures
from genai_skopje.georeg.entities import Mentions, cue, ordered_stems, stem, stems_of
from genai_skopje.georeg.load import COLLECTION, Extract, fold
from genai_skopje.georeg.render import Fact, by_round, fact
from genai_skopje.georeg.words import Words

# The id of the reading-guide kind ("guide" itself is the id of the choice of the guide alone in families/).
GUIDE_KIND = "guide_notes"

KINDS: tuple[Kind, ...] = (
    Kind("building", "one building's record: point coordinates (lon/lat), the field holding the outline and "
                     "its geometry type, status and is_active, its external references by source, and the product of "
                     "the lengths of the list fields written in the part"),
    Kind("addresses", "address links of one building or of the house numbers written in the part: how many, per "
                      "source, without a BAN id, ids, number, street, postal code, and which buildings they are "
                      "linked to"),
    Kind("extract", "counts over the whole extract: records, distinct ids and repeats, geometry types, address and "
                    "external reference counts and filters, buildings with more or at least some number of links, "
                    "postal and commune codes, and the fields of the collection record"),
    Kind("footprint", "footprint area of one building with its holes in square metres and hectares, or over all "
                      "buildings: how many have a polygon, the total, the mean, the largest and the smallest"),
    Kind("parcels", "one building's cadastral parcel links: how many, the bdg_cover_ratio of each and the largest, "
                    "their sum, and the footprint left after the ratios"),
    Kind("distances", "distances between markers (two buildings, the nearest ones, those within a radius) and the "
                      "gap and overlap between the footprints of two buildings"),
    Kind("selection", "the buildings that meet the comparator conditions of the part (area, address links, parcel "
                      "links, external references), or the best group of two or three under an area cap"),
    Kind("rates", "rates written in the part applied to counts or to a footprint: money per building or per address "
                  "link with every factor and the total, or kWp per square metre and kWh per kWp"),
    Kind(GUIDE_KIND, "what the reading guide says about the words of the part, and how the values of a named field "
                     "are spread over the buildings"),
)

Function = Callable[[Extract, Mentions, Mentions, str, Words], list[Fact]]


def _in_turns(groups: Sequence[list[Fact]]) -> list[Fact]:
    """The first fact of each group, then the second of each, and so on; the groups are in order of relevance."""
    return by_round([item for item in groups if item])


def _anaphoric(text: str, w: Words) -> bool:
    return bool(set(re.findall(r"\w+", text.lower())) & set(w.anaphora_words))


def anchored(q: Mentions, p: Mentions, text: str, w: Words) -> bool:
    """Whether the part is about a named building: its own ids, else the question's when the part refers back to them
    ("its", "that") and does not speak of the whole extract."""
    return bool(p.buildings or (q.buildings and _anaphoric(text, w) and not cue(stems_of(text), w.extract_wide_words)))


def _ext_cue(extract: Extract, p: Mentions, found: frozenset[str], w: Words) -> bool:
    only_ext = [name for name in p.sources if name in extract.ext_sources and name not in extract.address_sources]
    return cue(found, w.ext_words) or bool(only_ext)


def collection_named(extract: Extract, text: str) -> bool:
    """Whether the part writes a value of the collection record (a place name, say) or a word of the name of the
    collection file."""
    if not extract.collection:
        return False
    folded = fold(text)
    for _, value in extract.collection:
        if isinstance(value, str) and len(value.strip()) >= 3 and re.search(
                r"(?<!\w)" + re.escape(fold(value.strip())) + r"(?!\w)", folded):
            return True
    info = extract.file(COLLECTION)
    stem_words = {item.lower() for item in re.findall(r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])|\d+", info.source.original_file.rsplit(".", 1)[0])
                  if len(item) >= 4} if info else set()
    return bool(stem_words & set(re.findall(r"\w+", folded)))


# ---------------------------------------------------------------- the nine kinds


def _building(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    found = stems_of(text)
    groups = {"join": facts.join_rows(extract, q, p, text, w), "ext": facts.ext_ids(extract, q, p, text, w),
              "record": facts.record(extract, q, p, text, w)}
    lists = len(p.list_fields or q.list_fields) >= 2  # a part that refers back uses the list fields of the question
    lead = [name for name, flag in (("join", lists), ("ext", _ext_cue(extract, p, found, w))) if flag]
    return _in_turns([groups[name] for name in [*lead, *(n for n in ("record", "ext", "join") if n not in lead)]])


def _addresses(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    lookup = facts.address_lookup(extract, q, p, text, w) if p.addresses or q.addresses else []
    links = facts.addresses(extract, q, p, text, w)
    return _in_turns([lookup, links] if p.addresses else [links, lookup])


def _extract(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    found = stems_of(text)
    named = collection_named(extract, text)
    ext = _ext_cue(extract, p, found, w) or any(name in extract.ext_sources for name in p.sources)
    address = cue(found, w.address_words) or any(name in extract.address_sources for name in p.sources)
    groups = [("collection", facts.collection(extract, q, p, text, w) if named else [], named),
              ("join", facts.join_rows(extract, q, p, text, w), len(p.list_fields) >= 2),
              ("ext", facts.ext_stats(extract, q, p, text, w), ext),
              ("address", facts.address_stats(extract, q, p, text, w), address),
              ("overview", facts.overview(extract, q, p, text, w), False)]
    lead = [rows for _, rows, flag in groups if flag]
    rest = [rows for name, rows, flag in groups if not flag and name != "overview"]
    overview = groups[-1][1]
    if lead:
        return [*_in_turns(lead), *overview, *_in_turns(rest)]
    return _in_turns([overview, *rest])


def _footprint(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    if anchored(q, p, text, w):
        return measures.footprint(extract, q, p, text, w)
    return measures.footprints(extract, q, p, text, w)


def _distances(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    """The markers within a radius first when the part has a length quantity; then the marker distance, the gap and the
    overlap of two anchors, ordered by the quantity words of the part (a tie: the order they are written in)."""
    radius, pairs, near = measures.marker_groups(extract, q, p, text, w)
    geometry = measures.geometry_pair(extract, q, p, text, w)
    groups = {"pair": pairs, "gap": [item for item in geometry if item.name.startswith("gap")],
              "overlap": [item for item in geometry if item.name.startswith("overlap")]}
    found, order = stems_of(text), ordered_stems(text)
    cues = {"pair": [*w.distance_words, *w.nearest_words], "gap": w.gap_cue_words, "overlap": w.overlap_words}
    if cue(found, w.between_words) and cue(found, w.distance_unit_words):
        cues["pair"] = [*cues["pair"], *w.between_words]

    def rank(name: str) -> tuple[int, int]:
        hits = {stem(word) for word in cues[name]} & found
        return -len(hits), min((order.index(word) for word in hits), default=len(order))

    combined: list[Fact] = []
    used: set[str] = set()
    has_dist = cue(found, w.distance_words) or cue(found, w.between_words)
    has_gap, has_over = cue(found, w.gap_cue_words), cue(found, w.overlap_words)
    if pairs and has_dist and (has_gap ^ has_over):
        geom_key = "gap" if has_gap else "overlap"
        by_pair = {item.name.split(" ", 1)[1]: item for item in groups[geom_key] if " " in item.name}
        for pair_item in pairs:
            suffix = pair_item.name.split(" ", 1)[1] if " " in pair_item.name else ""
            geom_item = by_pair.get(suffix)
            if geom_item is None:
                continue
            combined.append(fact(
                f"pair {geom_key} {suffix}", pair_item.value,
                f"{pair_item.sentence} {geom_item.sentence}",
                (*pair_item.refs, *geom_item.refs),
                keys=(*pair_item.keys, *geom_item.keys)))
            used.update((pair_item.name, geom_item.name))
    rest = [item for name in sorted(groups, key=rank) for item in groups[name] if item.name not in used]
    return [*radius, *combined, *rest, *near]


def _selection(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    if measures.cap_of(p) and measures.group_size(p, text, w):
        return measures.pair_cap(extract, q, p, text, w)
    return measures.selection(extract, q, p, text, w)


def _rates(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[Fact]:
    money = facts.costs(extract, q, p, text, w) if p.money else []
    chain = measures.pv(extract, q, p, text, w) if cue(stems_of(text), w.pv_words) else []
    return _in_turns([money, chain] if p.money else [chain, money])


DISPATCH: dict[str, Function] = {
    "building": _building, "addresses": _addresses, "extract": _extract, "footprint": _footprint,
    "parcels": facts.plots, "distances": _distances, "selection": _selection, "rates": _rates,
    GUIDE_KIND: facts.guide,
}


def facts_of(kind: str, extract: Extract, q: Mentions, p: Mentions, text: str, w: Words, limit: int) -> list[Fact]:
    """At most `limit` facts of a kind about a part; [] for an unknown kind."""
    function = DISPATCH.get(kind)
    return function(extract, q, p, text, w)[:limit] if function else []


_YES_NO_LEAD = ("can ", "could ", "does ", "do ", "is ", "are ", "would ")
_DEMONSTRATIVES = frozenset(("this", "that", "these", "those", "same", "such"))


def _non_anaphoric_count(text: str, w: Words) -> bool:
    """Whether `text` contains a count cue word not directly preceded by a demonstrative determiner
    (so "that number" / "this count" referring back to an earlier quantity does not count, while
    "count ... than that of" still does)."""
    tokens = re.findall(r"[a-z]+", text.lower())
    count_stems = {stem(word) for word in w.count_words}
    return any(
        stem(token) in count_stems and (index == 0 or tokens[index - 1] not in _DEMONSTRATIVES)
        for index, token in enumerate(tokens)
    )


def sure_kinds(extract: Extract, q: Mentions, p: Mentions, text: str, w: Words) -> list[str]:
    """The kinds the program is sure a part needs, most important first; the guide kind is last when the
    extract has a guide (the only one for a part without a data kind), except on a yes/no conceptual question
    about parcels with no parcel id, comparator, count or aggregation cue, where the guide leads. Only entities
    and general words decide: money amounts, comparator quantities, building / parcel / address mentions,
    list-field names, sources, values of the collection record, and words for a distance, an area, a share,
    a count or a unit.

    Order of the data kinds: rates, selection, parcels, distances, building (first when the part has an external
    reference cue or two list-field names, else after addresses), addresses, footprint, extract.
    """
    found = stems_of(text)
    named = anchored(q, p, text, w)
    wide = cue(found, w.extract_wide_words)
    comparators = sum(item.op is not None for item in p.quantities)
    kinds: list[str] = []
    if p.money or cue(found, w.pv_words):
        kinds.append("rates")
    group = bool(measures.cap_of(p) and measures.group_size(p, text, w))
    if group or (comparators >= 2 and "rates" not in kinds):
        kinds.append("selection")
    parcel_guide_first = False
    if cue(found, w.plot_words) or p.parcels:
        kinds.append("parcels")
        parcel_data_cue = (
            bool(p.parcels)
            or bool(comparators)
            or _non_anaphoric_count(text, w)
            or cue(found, w.largest_agg_words)
            or cue(found, w.smallest_agg_words)
            or cue(found, w.outside_words)
            or cue(found, ("which", "list", "each"))
        )
        parcel_guide_first = not parcel_data_cue and text.lstrip().lower().startswith(_YES_NO_LEAD)
    if (cue(found, w.distance_words) or cue(found, w.gap_words) or (p.distances and (named or p.addresses))
            or (cue(found, w.between_words) and cue(found, w.distance_unit_words))):
        kinds.append("distances")
    ext = _ext_cue(extract, p, found, w)
    record = cue(found, w.record_words) or (cue(found, w.field_words) and cue(found, w.outline_words))
    early = named and (ext or len(p.list_fields) >= 2)
    if early:
        kinds.append("building")
    address = cue(found, w.address_words)
    if p.addresses or (address and named):
        kinds.append("addresses")
    if record and not early:
        kinds.append("building")
        if cue(found, w.record_words) and "distances" in kinds:
            kinds.remove("building")
            kinds.insert(kinds.index("distances"), "building")
    if cue(found, w.footprint_words):
        kinds.append("footprint")
    counted = cue(found, w.count_words) and (not _anaphoric(text, w) or wide)
    whole = not named and not p.addresses and (
        counted or wide or any(item.unit == "count" and item.op for item in p.quantities)
        or bool(p.sources) or ext or address or len(p.list_fields) >= 2 or collection_named(extract, text))
    if whole:
        kinds.append("extract")
    kinds = list(dict.fromkeys(kinds))
    if extract.guide:
        if parcel_guide_first and kinds == ["parcels"]:
            kinds.insert(0, GUIDE_KIND)
        else:
            kinds.append(GUIDE_KIND)
    return kinds
