"""The menu of the GeoJSON-catalogue family (line K03): the kinds the model may choose for a part of the question, the
kinds the program is sure of from the entities the part names and the general words of the quantity it asks, and the
dispatch to the facts of a kind."""

import re

from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact
from genai_skopje.geocat import kinds as k
from genai_skopje.geocat.entities import Entities, World, merge

KINDS = (
    Kind("overview", "Record counts of the named files, the number a hits file gives and its ratio to a record count, "
                     "the extent of a file, its date fields and the coordinate fields it holds."),
    Kind("record_counts", "Counting the records of one file, optionally with a given value in a field, a field left "
                          "empty or a year threshold: the count, the share, what remains after leaving some out, the "
                          "most common value of a field, and a value counted in two fields."),
    Kind("id_keys", "How the ids of a file divide by prefix, which fields tell the groups apart, and how many ids of a "
                    "group match the values of a field of another file once the prefix is removed."),
    Kind("distance", "The records within a given distance of a named record, a share among them, and the nearest other "
                     "record."),
    Kind("shapes", "The area of the polygon features of named records, the largest, the smallest, the difference between two "
                   "areas, and which polygon features fail a validity test."),
    Kind("record_lookup", "The record or records a part points to by id or by a field with a number, in each named "
                          "file: its id, its numeric attributes, whether the files agree, and the Z span of a "
                          "geometry or of one of its parts."),
    Kind("catalogue", "The catalogue records: title, last change, update interval, time range and the data-as-of "
                      "statements."),
    Kind("doc", "Sentences of the catalogue texts and the reading guide about the data."),
)
COMPUTED = ("distance", "shapes", "record_lookup", "id_keys", "record_counts", "overview")
MAX_SURE = 5
INHERITED_MAX = 2

_FUNCTIONS = {
    "overview": k.overview, "record_counts": k.record_counts, "id_keys": k.id_keys, "distance": k.distance,
    "shapes": k.shapes, "catalogue": k.catalogue,
}
_AUX = r"(?:is|are|was|were|do|does|did|have|has|can|could|should|would|will|may|might|must)"
# A sentence of the part, or a clause after a comma, semicolon or colon (and "and"), that starts with an auxiliary
# verb and a subject asks for a judgement; so does why / explain.
_INTERPRET = rf"(?:^|[.!?]\s+)\W*{_AUX}\s+\w+|[,;:]\s*(?:and\s+)?{_AUX}\s+\w+|\b(?:why|explain)\b"
_QUANTITY = "|".join((k.CUE_COUNT, k.CUE_SHARE, k.CUE_COMMON, k.CUE_NEAR, k.CUE_AREA, k.CUE_LARGEST, k.CUE_SMALLEST,
                      k.CUE_EMPTY, k.CUE_YEAR, k.CUE_DATE, k.WORD_VALID))


def _entities(w: World, part: str, whole: str) -> tuple[Entities, Entities]:
    own = w.extract(part)
    return own, merge(own, w.extract(whole))


def _lookup_key_like(w: World, e: Entities) -> bool:
    for mention, _ in e.field_numbers:
        for col, name in k.holders(w, e, mention):
            values = [v for v in col.column(name) if v is not None]
            if values and len(set(map(str, values))) >= 0.99 * len(values) and not isinstance(values[0], str):
                return True
    return False


def _has_quantity(part: str) -> bool:
    return k.cue(_QUANTITY, part) or bool(re.search(r"\d", part))


def _named_ids(e: Entities) -> list:
    return [m for m in e.ids if not m.token.isdigit()]


def _applies(kind: str, w: World, own: Entities, e: Entities, part: str) -> bool:
    def own_has(*names: str) -> bool:
        """The part names what the kind needs itself, or names no anchor (ids, values, prefixes), so it inherits
        them from the whole question."""
        return any(getattr(own, n) for n in names) or not (own.ids or own.values or own.prefixes)
    if kind == "distance":
        anchor = k._anchor(w, e)
        return ((e.radius is not None or k.cue(k.CUE_NEAR, part)) and anchor is not None
                and k.metric_ok(w, [anchor[1]])
                and (own.radius is not None or bool(own.ids or own.thresholds) or own_has()))
    if kind == "shapes":
        every = [c for c in w.collections if c.geom_kind == "polygon"]
        asks_area = (k.cue(k.CUE_AREA, part) or k.cue(k.CUE_LARGEST, part) or k.cue(k.CUE_SMALLEST, part)) \
            and any(m.rows(c.label) for m in e.ids for c in every) and own_has("ids")
        asks_valid = k.cue(k.WORD_VALID, part) and bool(k.validity_columns(w, e)) and not e.field_numbers
        return (asks_area or asks_valid) and k.metric_ok(w, every)
    if kind == "record_lookup":
        if e.field_numbers and _lookup_key_like(w, e) and own_has("field_numbers"):
            return True
        by_geometry = (e.radius is not None or k.cue(k.CUE_NEAR, part) or k.cue(k.CUE_AREA, part)
                       or k.cue(k.CUE_LARGEST, part) or k.cue(k.CUE_SMALLEST, part))
        return bool(_named_ids(e)) and not by_geometry and own_has("ids", "values")
    if kind == "id_keys":
        if not e.prefixes or not own_has("prefixes", "fields"):
            return False
        keys = bool(k._key_facts(w, e))
        return keys or (not k.cue(k.CUE_EMPTY, part) and (bool(own.prefixes) or k.cue(k.CUE_COUNT, part)))
    if kind == "record_counts":
        selects = bool(e.values) and not e.ids and own_has("values", "thresholds")
        compares = len(e.fields) >= 2 and bool(k._compare_facts(w, e, 1)) and own_has("fields")
        empties = k.cue(k.CUE_EMPTY, part) and bool(k._empty_targets(w, e, part)) and own_has("fields")
        year_ref = k.cue(k.CUE_YEAR, part) or any(
            m.name_in(c.label) in c.year_columns() for c in w.collections for m in own.fields
        )
        shares = bool(own.thresholds) and not (e.ids or e.radius is not None) and (
            year_ref or k.cue(k.CUE_COUNT, part) or k.cue(k.CUE_SHARE, part)
        )
        return selects or compares or empties or shares
    if kind == "overview":
        named = bool(e.hits or e.roles or e.point_files)
        if named and (bool(e.hits) or k.cue(k.CUE_COUNT, part)):
            return True
        if k.coordinate_columns(w, part):
            return True
        return k.cue(k.CUE_DATE, part) and any(k.date_fields(c) for c in (k.named_collections(w, e) or w.collections))
    return False


def sure_kinds_of(w: World, part: str, whole: str) -> list[str]:
    """The computed kinds the entities of the part call for (most specific first), then the documents for a part that
    asks an interpretation; at most MAX_SURE."""
    own, e = _entities(w, part, whole)
    interpretive = _interpretive(part)
    chosen = [kind for kind in COMPUTED if _applies(kind, w, own, e, part)]
    if interpretive and _inherited(own) and not _has_quantity(part):
        chosen = []
    if len(chosen) > 1 and "overview" in chosen and not (k.cue(k.CUE_TOTAL, part) or e.hits
                                                          or k.coordinate_columns(w, part)):
        chosen.remove("overview")
    extras = []
    if interpretive:
        extras.append("doc")
    if w.catalogues and (interpretive or (not chosen and k.cue(k.CUE_YEAR + "|" + k.CUE_DATE, part))):
        extras.append("catalogue")
    if interpretive and _inherited(own):
        chosen = chosen[:INHERITED_MAX]
    return chosen[:MAX_SURE - len(extras)] + extras


def _interpretive(part: str) -> bool:
    return re.search(_INTERPRET, part.lower()) is not None


def _inherited(own: Entities) -> bool:
    """The part names nothing of its own that a computed kind could use."""
    return not (own.roles or own.fields or own.values or own.ids or own.prefixes or own.radius is not None
                or own.thresholds or own.field_numbers)


def facts_of_kind(w: World, whole: str, kind: str, part: str, limit: int) -> list[Fact]:
    """At most `limit` facts of a kind about the entities of the part (those of the whole question for what the part
    does not name); [] for an unknown kind or when its entities are missing."""
    own, e = _entities(w, part, whole)
    if kind not in ("doc", "catalogue") and _interpretive(part) and _inherited(own):
        limit = min(limit, INHERITED_MAX)
    if kind == "doc":
        return k.doc(w, e, part, limit, whole)
    if kind == "record_lookup":
        return k.record_lookup(w, e, part, limit, own)
    function = _FUNCTIONS.get(kind)
    return function(w, e, part, limit) if function is not None else []
