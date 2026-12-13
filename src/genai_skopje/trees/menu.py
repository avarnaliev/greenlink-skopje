"""The menu of the tree-register family (K02, 1.12.2026): eight kinds of facts, each one calculation with parameters,
and which of them a part needs. The program decides from what the whole question mentions (ids, genus, box, radius,
years, times, quoted values, fields, formats) and from general single words for the quantity asked (lexicon
[quantities]); never from phrases and never from the wording of one question. The model only writes."""

import re
from collections.abc import Sequence

from genai_skopje.families.provider import Kind
from genai_skopje.trees.entities import Mentions, field_mentions
from genai_skopje.trees.load import Lexicon, Register, roles_in_text

KINDS = (
    Kind("counts", "the distribution of the values of one field: most common values with count and share, number of "
                   "distinct values, records holding an exact quoted value, owner labels, named streets"),
    Kind("share", "the share of records that meet a condition: a genus per layer and pooled, streets by count and "
                  "share rules, planting years in a span"),
    Kind("quality", "null, empty or zero values of fields, combinations of them, agreement of age with a reference "
                    "year, whether a date field exists"),
    Kind("circle", "measures of crown circles from diameters or circumferences: disc area, intersection, union and gap "
                   "of two circles, trunk diameter"),
    Kind("distance", "planar distances between points: records within a radius, the closest pair of two layers, a "
                     "coordinate box with records inside and outside"),
    Kind("record", "the fields of a named record with their documented meaning and unit, unit conversion, the "
                   "coordinate reference system, longitude and latitude"),
    Kind("identity", "which records are the same: distinct keys over formats and layers, shared fid row numbers, the "
                     "documented key, whether a field identifies a record"),
    Kind("source", "what the files say about themselves: licence, coverage and window, kind of geometry, response "
                   "timestamps and the gap between clock times"),
)
_MAX_KINDS = 2
_DECISIVE = 3
_FIELD_NAMED = 5  # a calculation backed by an entity (a field named by its source name) before one backed by a word


def tokens_of(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.lower()))


def has_word(text: str, words: Sequence[str]) -> bool:
    """True when the text holds one of the general single words of a lexicon table."""
    return bool(tokens_of(text) & set(words))


def _hits(tokens: set[str], words: Sequence[str]) -> int:
    return sum(1 for word in words if word in tokens)


def mode_hits(text: str, words: Sequence[str]) -> int:
    """The number of general words of a lexicon table that the text holds."""
    return _hits(tokens_of(text), words)


def asks_for_one_of(text: str, lexicon: Lexicon) -> bool:
    """True when a text asks for "either" or "at least one" of several: a quantifier word of the lexicon [modes], or
    a phrase of "at least" (lexicon [comparison]) and the number one (lexicon [numbers]) that is not followed by a
    figure, a decimal or a unit of length ("at least 1.5 m", "at least one metre")."""
    return has_word(text, lexicon.modes["quantifier"]) or asks_for_at_least_one(text, lexicon)


def asks_for_at_least_one(text: str, lexicon: Lexicon) -> bool:
    """True when a text holds "at least one" that no figure, decimal or unit of length follows."""
    least = "|".join(re.escape(phrase) for phrase in lexicon.comparison["ge"] if not phrase.startswith("or "))
    one = "|".join(["1", *map(re.escape, (word for word, value in lexicon.numbers.items() if value == 1))])
    figures = {*lexicon.numbers, *lexicon.modes["length_units"]}
    for found in re.finditer(rf"\b(?:{least})\s+(?:{one})\b(?![.,]\d)(?:\s+([^\W_]+))?", text, re.I):
        following = (found.group(1) or "").lower()
        if not (following.isdigit() or following in figures):
            return True
    return False


def _has_limit(m: Mentions) -> bool:
    return any(limit is not None for limit in (m.min_count, m.max_count, m.max_share, m.min_share))


def _allowed(kind: str, m: Mentions, register: Register, crown_ids: int) -> bool:
    roles = register.roles
    needs = {
        "circles": crown_ids >= 2, "disc": crown_ids >= 1, "trunk": bool(m.ids) and "trunk_circumference" in roles,
        "radius_count": bool(m.ids) and m.radius is not None, "lonlat": bool(m.ids), "tree_record": bool(m.ids),
        "box": m.box is not None, "year_share": m.years is not None and "plant_year" in roles,
        "street_genus": bool(m.genera) and "street_name" in roles
                        and _has_limit(m),
        "genus_share": bool(m.genera), "value_count": bool(m.quoted) and bool(m.fields),
        "age_check": "plant_year" in roles and "age" in roles, "owner": "owner" in roles,
        "street_top": "street_name" in roles, "nulls": bool(m.fields or m.roles),
        "zero_measure": True, "fid_join": True,
    }
    return needs.get(kind, True)


def _bonus(kind: str, m: Mentions, crown_ids: int) -> int:
    return {"box": 3 if m.box else 0, "radius_count": 3 if m.radius is not None and m.ids else 0,
            "year_share": 3 if m.years else 0, "timestamps": 3 if len(m.times) >= 2 else 0,
            "circles": 3 if crown_ids >= 2 else 0, "value_count": 3 if m.quoted and m.fields else 0,
            "street_genus": 3 if _has_limit(m) else 0, "fid_join": 3 if m.fid else 0,
            "distinct_trees": 3 if len(m.formats) >= 2 else 0,
            "nearest_pair": 2 if len(m.layers) >= 2 else 0, "genus_share": 1 if m.genera else 0,
            "trunk": 2 if "trunk_circumference" in m.roles else 0,
            "owner": 2 if "owner" in m.roles else 0, "disc": 1 if "crown_diameter" in m.roles else 0,
            "age_check": 2 if m.reference_year else 0}.get(kind, 0)


def rank_subs(text: str, m: Mentions, register: Register, lexicon: Lexicon, crown_ids: int,
              entities_alone: bool = False) -> list[tuple[int, str]]:
    """The calculations a text calls for, best first: the words of the text and, above them, what the question
    mentions. A calculation with no word of the text counts only when `entities_alone` and an entity of the question
    decides it."""
    tokens = tokens_of(text)
    named = set(roles_in_text(text, lexicon))
    named_fields = bool(field_mentions(text, register, lexicon)[0])
    scored = []
    for place, (sub, words) in enumerate(lexicon.quantities.items()):
        if not _allowed(sub, m, register, crown_ids):
            continue
        hits = _hits(tokens, words) + (1 if named & set(lexicon.quantity_roles.get(sub, ())) else 0)
        asks_meaning = bool(tokens & set(lexicon.modes["meaning"]))
        bonus = _bonus(sub, m, crown_ids) + (
            _FIELD_NAMED if hits and named_fields and asks_meaning and sub == "field_meaning" else 0)
        if hits or (entities_alone and bonus >= _DECISIVE):
            scored.append((hits + bonus, place, sub))
    if any(sub == "street_genus" for _, _, sub in scored):
        scored = [(s - 2 if sub == "genus_share" else s, p, sub) for s, p, sub in scored]
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [(score, sub) for score, _, sub in scored if score > 0]


def rank_of_part(part: str, question: str, m: Mentions, register: Register, lexicon: Lexicon, crown_ids: int
                 ) -> list[tuple[int, str]]:
    """The calculations of a part by its words; when they call for none, those of the whole question, where the
    entities alone may decide."""
    return (rank_subs(part, m, register, lexicon, crown_ids)
            or rank_subs(question, m, register, lexicon, crown_ids, entities_alone=True))


def sure_kinds(part: str, question: str, m: Mentions, register: Register, lexicon: Lexicon, crown_ids: int
               ) -> list[str]:
    best_of: dict[str, int] = {}
    for score, sub in rank_of_part(part, question, m, register, lexicon, crown_ids):
        best_of.setdefault(lexicon.kind_of[sub], score)
    if not best_of:
        return []
    best = max(best_of.values())
    ordered = sorted(best_of, key=lambda kind: -best_of[kind])
    return [kind for kind in ordered if best_of[kind] * 2 >= best][:_MAX_KINDS]
