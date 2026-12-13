"""What a question of the GeoJSON-catalogue family mentions (line K03), read at answer time from the Question and the
files: the collections it names (roles), the fields, the literal values, the ids (with or without a prefix), the
prefixes and the numbers (radius, year thresholds, a number right after a field). Column roles (a year column, a
taxonomy pair) are found from the values, never from field names. Nothing here knows a name or a value of a particular
dataset.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from genai_skopje.geocat import geometry
from genai_skopje.geocat.geometry import CRS_TABLE
from genai_skopje.geocat.load import (PREFIX, YEAR_MAX, YEAR_MIN, Collection, Found, parse_int, year_of)

__all__ = ["Entities", "World", "merge", "year_of"]

FILE_WORDS = frozenset({"geojson", "json", "xml", "gml", "txt"})
MIN_VALUE_CHARS = 4
MAX_PAIR_VALUES = 2000
_TAXON_SHARE = 0.9
_TOKEN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_\-]*[A-Za-z0-9])?")
_PREFIX_TOKEN = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z0-9]+_)(?![A-Za-z0-9_])")
_FIELD_TOKEN = re.compile(r"[A-Za-z0-9_]+")
_QUOTED = re.compile(r"[\"'‘“]([^\"'’”\n]{1,60})[\"'’”]")
_RADIUS = re.compile(r"(?<![\w.,])(\d+(?:\.\d+)?)\s*-?\s*(?:m|metres?|meters?)\b", re.I)
_THOUSANDS = re.compile(r"(?<![\d,.])(?:\d{1,3}(?:,\d{3})+|\d{2,})(?![\d,])")
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:\.\d+)?(?![\w])")
_AFTER_FIELD = re.compile(r"\s*(?:=|:|#|no\.?|number|of|is|equal to|equals)?\s*(\d+)\b", re.I)
# (pattern, operator) in order of priority; the first group is the year.
_THRESHOLDS = (
    (r"\b(\d{4})\s+or\s+(?:later|newer|after|above)\b", ">="),
    (r"\b(\d{4})\s+or\s+(?:earlier|before|older|below)\b", "<="),
    (r"\b(?:since|starting(?: in)?|in or after|on or after|no earlier than|at least)\s+(\d{4})\b", ">="),
    (r"\bfrom\s+(\d{4})\s+(?:onwards?|on)\b", ">="),
    (r"\b(?:after|later than|newer than|following)\s+(\d{4})\b", ">"),
    (r"\b(?:before|earlier than|older than|prior to)\s+(\d{4})\b", "<"),
)

@dataclass(frozen=True)
class FieldMention:
    low: str
    start: int
    end: int
    names: tuple[tuple[str, str], ...]  # (collection label, property name)

    def name_in(self, label: str) -> str | None:
        return next((n for lab, n in self.names if lab == label), None)


@dataclass(frozen=True)
class ValueMention:
    text: str
    start: int
    matches: tuple[tuple[str, str, str], ...]  # (collection label, field, actual value)


@dataclass(frozen=True)
class IdMention:
    token: str
    start: int
    bare: str
    prefix: str
    hits: tuple[tuple[str, tuple[int, ...]], ...]  # (collection label, 0-based feature indexes)

    def rows(self, label: str) -> tuple[int, ...]:
        return next((rows for lab, rows in self.hits if lab == label), ())


@dataclass(frozen=True)
class Entities:
    text: str = ""
    roles: tuple[str, ...] = ()
    matched: tuple[tuple[str, tuple[str, ...]], ...] = ()
    hits: tuple[str, ...] = ()
    point_files: bool = False
    fields: tuple[FieldMention, ...] = ()
    values: tuple[ValueMention, ...] = ()
    ids: tuple[IdMention, ...] = ()
    prefixes: tuple[str, ...] = ()
    radius: float | None = None
    thresholds: tuple[tuple[str, int], ...] = ()
    field_numbers: tuple[tuple[FieldMention, float], ...] = ()
    numbers: tuple[float, ...] = ()
    words: frozenset = frozenset()
    project: Callable | None = field(default=None, compare=False)

    def named(self) -> bool:
        """Whether the text names anything of the data (the roles, fields, values, ids, prefixes)."""
        return bool(self.roles or self.hits or self.fields or self.values or self.ids or self.prefixes)


def merge(own: Entities, whole: Entities) -> Entities:
    """The entities of a part: each category from the part when it has any, else from the whole question."""
    def pick(name: str):
        mine = getattr(own, name)
        return mine if mine else getattr(whole, name)
    return replace(
        own, roles=pick("roles"), matched=pick("matched"), hits=pick("hits"),
        point_files=own.point_files or (whole.point_files and not own.roles), fields=pick("fields"),
        values=pick("values"), ids=pick("ids"), prefixes=pick("prefixes"),
        radius=own.radius if own.radius is not None else whole.radius, thresholds=pick("thresholds"),
        field_numbers=pick("field_numbers"), numbers=own.numbers,
        project=own.project or whole.project)


def _insensitive_ok(value: str) -> bool:
    """A value is matched ignoring case only when it has two words or at least 8 letters (a short common word such
    as a place noun would match ordinary text)."""
    return len(value.split()) >= 2 or sum(ch.isalpha() for ch in value) >= 8


def _forms(word: str) -> set[str]:
    forms = {word, word + "s"}
    if word.endswith("s"):
        forms.add(word[:-1])
    if word.endswith("es"):
        forms.add(word[:-2])
    return forms


class World:
    """The files of a question and what is computed over all of them."""

    def __init__(self, found: Found, question: str, context: str) -> None:
        self.found = found
        self.question = question
        self.collections = found.collections
        self.hits = found.hits
        self.catalogues = found.catalogues
        self.guide_texts = found.guide_texts
        self.files = found.files
        self.by_label = {c.label: c for c in self.collections}
        blob = "\n".join((context, question, *(t for _, t in self.guide_texts)))
        self.project = geometry.projector(blob)
        upper = blob.upper()
        self.crs = next((code for code, entry in CRS_TABLE.items()
                         if entry.kind == "projected" and entry.unit == "metre" and code.upper() in upper
                         and geometry.projector(code) is not None), "") if self.project else ""
        decimals = re.search(r"\b(\d)\s+decimal", context, re.I)
        self.decimals = int(decimals.group(1)) if decimals else 2
        self.domain = self._domain_words()
        self.disc = {c.label: tuple(dict.fromkeys(w for w in c.stem_words if w not in self.domain
                                                  and w not in FILE_WORDS and len(w) >= 3))
                     for c in self.collections}
        self.field_index: dict[str, list[tuple[str, str]]] = {}
        for col in self.collections:
            for name in col.fields:
                self.field_index.setdefault(name.lower(), []).append((col.label, name))
        self.prefixes: dict[str, int] = {}
        for col in self.collections:
            for prefix, count in col.prefix_counts().items():
                self.prefixes[prefix] = self.prefixes.get(prefix, 0) + count
        self._values: tuple | None = None
        self._cache: dict[str, Entities] = {}

    # --- naming ----------------------------------------------------------------------------------------------

    def role(self, label: str) -> str:
        """"the register file": the collection by its stem words."""
        words = self.disc.get(label) or (self.by_label[label].stem_words if label in self.by_label else ())
        return f"the {' '.join(words[:2])} file" if words else f"the file {label}"

    def kind_of(self, label: str) -> str:
        if label in self.by_label:
            return "collection"
        if any(h.label == label for h in self.hits):
            return "hits"
        if any(c.label == label for c in self.catalogues):
            return "catalogue"
        return "guide" if any(l == label for l, _ in self.guide_texts) else ""

    def points(self) -> list[Collection]:
        return [c for c in self.collections if c.geom_kind == "point"]

    def _domain_words(self) -> set[str]:
        """The file-name words that name the whole data, not one file: words in the names of more than one data file
        (collections and hits documents), and words that also occur in the title of a catalogue record."""
        names = [set(c.stem_words) for c in self.collections] + [set(h.stem_words) for h in self.hits]
        shared = {w for ws in names for w in ws if sum(w in other for other in names) >= 2}
        titles = {w.lower() for cat in self.catalogues for w in re.findall(r"[^\W\d_]+", cat.title)}
        return shared | (titles & set().union(*names) if names else set())

    def year_field(self, col: Collection, prefer: tuple[str, ...] = ()) -> str | None:
        """The field of a collection whose values look like years (a field named in `prefer` first), else None."""
        columns = col.year_columns()
        return next((n for n in prefer if n in columns), columns[0] if columns else None)

    def taxonomy(self, col: Collection) -> list[tuple[str, str]]:
        """(genus field, species field) pairs: the species field has two-word names whose first word is a value of the
        genus field, which holds single words."""
        def make():
            names = [n for n in col.fields if n != col.id_field and col.distinct(n, MAX_PAIR_VALUES)]
            found = []
            for g in names:
                gd = col.distinct(g, MAX_PAIR_VALUES)
                gv = set(gd)
                if len(gv) < 2 or sum(c for v, c in gd.items() if len(v.split()) == 1) < _TAXON_SHARE * sum(gd.values()):
                    continue
                for s in names:
                    sd = col.distinct(s, MAX_PAIR_VALUES)
                    total = sum(sd.values())
                    if s == g or sum(c for v, c in sd.items() if len(v.split()) >= 2) < _TAXON_SHARE * total:
                        continue
                    if sum(c for v, c in sd.items() if v.split()[0] in gv) >= _TAXON_SHARE * total:
                        found.append((g, s))
            return found
        return col._memo("taxonomy", make)

    # --- values ----------------------------------------------------------------------------------------------

    def value_tables(self):
        """(exact, lower, long keys): for every string field with at most MAX_DISTINCT distinct values (the id field
        and the digits-only values left out) the value -> [(label, field)]."""
        if self._values is None:
            exact: dict[str, list[tuple[str, str]]] = {}
            lower: dict[str, list[tuple[str, str, str]]] = {}
            skip = {w for col in self.collections for w in col.stem_words} | set(self.field_index)
            for col in self.collections:
                for name in col.fields:
                    if name == col.id_field:
                        continue
                    distinct = col.distinct(name)
                    if not distinct:
                        continue
                    for value in distinct:
                        if value.replace(".", "").replace(",", "").isdecimal() or value.lower() in skip:
                            continue
                        exact.setdefault(value, []).append((col.label, name))
                        lower.setdefault(value.lower(), []).append((value, col.label, name))
            keys = sorted((k for k in exact if len(k) >= MIN_VALUE_CHARS), key=len, reverse=True)
            self._values = (exact, lower, keys)
        return self._values

    # --- extraction ------------------------------------------------------------------------------------------

    def extract(self, text: str) -> Entities:
        if text not in self._cache:
            self._cache[text] = self._extract(text)
        return self._cache[text]

    def _extract(self, text: str) -> Entities:
        low = text.lower()
        numbers = tuple(n for m in _THOUSANDS.finditer(text)
                        if (n := parse_int(m.group(0).replace(",", ""))) is not None)
        words = re.findall(r"[a-zäöüéèàç]+|\d+d\b", low)
        roles, matched, hits, point_files = self._roles(low, words, numbers)
        fields = self._fields(text)
        ids = self._ids(text)
        prefixes = self._prefixes(text)
        values = self._values_in(text, {(i.start, i.start + len(i.token)) for i in ids})
        thresholds = []
        taken: list[tuple[int, int]] = []
        for pattern, op in _THRESHOLDS:
            for m in re.finditer(pattern, low):
                if not any(a < m.end() and m.start() < b for a, b in taken) and YEAR_MIN <= int(m.group(1)) <= YEAR_MAX:
                    taken.append((m.start(), m.end()))
                    thresholds.append((m.start(), op, int(m.group(1))))
        thresholds = tuple((op, year) for _, op, year in sorted(thresholds))
        radius = next((float(m.group(1)) for m in _RADIUS.finditer(text)), None)
        field_numbers = []
        by_low = {f.low: f for f in fields}
        for m in _FIELD_TOKEN.finditer(text):
            mention = by_low.get(m.group(0).lower())
            after = _AFTER_FIELD.match(text, m.end()) if mention else None
            if after and (mention, float(after.group(1))) not in field_numbers:
                field_numbers.append((mention, float(after.group(1))))
        return Entities(text, tuple(roles), tuple(matched.items()), tuple(hits), point_files, tuple(fields),
                        tuple(values), tuple(ids), tuple(prefixes), radius, thresholds, tuple(field_numbers),
                        numbers, frozenset(words), self.project)

    def _roles(self, low: str, words: list[str], numbers: tuple[int, ...]):
        order: dict[str, int] = {}
        matched: dict[str, set[str]] = {}
        point_files = bool(re.search(r"\bpoints?\s+(?:files?|collections?|layers?)\b", low))
        three_d = bool(re.search(r"(?<![\w])3[- ]?d\b", low))
        forms = [(i, _forms(w)) for i, w in enumerate(words)]
        for col in self.collections:
            for stem in self.disc[col.label]:
                for i, wf in forms:
                    if stem in wf or words[i] in _forms(stem):
                        matched.setdefault(col.label, set()).add(stem)
                        order.setdefault(col.label, i)
            if three_d and col.has_z:
                matched.setdefault(col.label, set()).add("3d")
                order.setdefault(col.label, low.find("3"))
            if point_files and col.geom_kind == "point":
                matched.setdefault(col.label, set()).add("point")
                order.setdefault(col.label, low.find("point"))
        kept = [lab for lab, ws in matched.items()
                if not any(ws < other for l2, other in matched.items() if l2 != lab)]
        kept.sort(key=lambda lab: order[lab])
        named_hits = [h.label for h in self.hits if h.count in numbers]
        return kept, {lab: tuple(sorted(matched[lab])) for lab in kept}, named_hits, point_files

    def _fields(self, text: str) -> list[FieldMention]:
        found: dict[str, FieldMention] = {}
        for m in _FIELD_TOKEN.finditer(text):
            low = m.group(0).lower()
            if len(low) >= 3 and low in self.field_index and low not in found:
                found[low] = FieldMention(low, m.start(), m.end(), tuple(self.field_index[low]))
        return list(found.values())

    def _ids(self, text: str) -> list[IdMention]:
        found: dict[str, IdMention] = {}
        for m in _TOKEN.finditer(text):
            token = m.group(0)
            if token in found or (token.isdigit() and len(token) < 3):
                continue
            prefix_match = PREFIX.match(token)
            prefix = prefix_match.group(1) if prefix_match and prefix_match.group(1) in self.prefixes else ""
            bare = token[len(prefix):] if prefix else token
            hits = []
            for col in self.collections:
                rows: list[int] = []
                for name in col.key_fields():
                    rows += col.index_of(name).get(token, ())
                    if not prefix:
                        rows += col.bare_index_of(name).get(token, ())
                    elif prefix not in col.prefix_counts():
                        rows += col.index_of(name).get(bare, ())
                rows = list(dict.fromkeys(rows))
                if rows:
                    hits.append((col.label, tuple(rows)))
            if hits:
                found[token] = IdMention(token, m.start(), bare, prefix, tuple(hits))
        return list(found.values())

    def _prefixes(self, text: str) -> list[str]:
        found = [m.group(1) for m in _PREFIX_TOKEN.finditer(text) if m.group(1) in self.prefixes]
        for m in re.finditer(r"\b([A-Z0-9]{2,})\b(?!_)", text):
            if m.group(1) + "_" in self.prefixes and m.group(1) + "_" not in found and "_" not in text[m.start():m.end() + 1]:
                found.append(m.group(1) + "_")
        return list(dict.fromkeys(found))

    def _values_in(self, text: str, id_spans: set[tuple[int, int]]) -> list[ValueMention]:
        exact, lower, keys = self.value_tables()
        accepted: list[tuple[int, int, ValueMention]] = list(
            (a, b, None) for a, b in id_spans)  # type: ignore[arg-type]

        def free(a: int, b: int) -> bool:
            return not any(x < b and a < y for x, y, _ in accepted)

        def boundary(a: int, b: int) -> bool:
            before, after = text[a - 1] if a else "", text[b] if b < len(text) else ""
            if (before.isalnum() or before == "_") or (after.isalnum() or after == "_"):
                return False
            # never inside a hyphenated or possessive word
            if (before == "-" and a >= 2 and text[a - 2].isalnum()) or                     (after == "-" and b + 1 < len(text) and text[b + 1].isalnum()) or                     (after in ("'", "’") and text[b + 1:b + 2].lower() == "s"):
                return False
            return True

        for m in _QUOTED.finditer(text):
            value = m.group(1)
            if value in exact and free(m.start(1), m.end(1)):
                accepted.append((m.start(1), m.end(1), ValueMention(
                    value, m.start(1), tuple((lab, f, value) for lab, f in exact[value]))))
        for key in keys:
            start = text.find(key)
            while start >= 0:
                end = start + len(key)
                if boundary(start, end) and free(start, end):
                    accepted.append((start, end, ValueMention(
                        key, start, tuple((lab, f, key) for lab, f in exact[key]))))
                    break
                start = text.find(key, start + 1)
        low = text.lower()
        for key in sorted((k for k in lower if len(k) >= MIN_VALUE_CHARS and _insensitive_ok(k)), key=len, reverse=True):
            start = low.find(key)
            while start >= 0:
                end = start + len(key)
                if boundary(start, end) and free(start, end):
                    accepted.append((start, end, ValueMention(
                        text[start:end], start, tuple((lab, f, actual) for actual, lab, f in lower[key]))))
                    break
                start = low.find(key, start + 1)
        mentions = [v for _, _, v in accepted if v is not None]
        mentions.sort(key=lambda v: v.start)
        return mentions
