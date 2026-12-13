"""The facts of the tree-register family (K02, 1.12.2026): one function per kind of question, each with parameters
that come from the question (ids, genus, box, radius, years, thresholds, quoted values, times) and the roles of the
fields (load.field_roles). Every fact is one plain sentence with its unit, and the places it comes from. All
arithmetic is here, never in the model; figures are rounded at the end, to the decimals the part asks (default 2).
Nothing here knows a value, id, name or field of a particular register."""

import itertools
import json
import math
import re
from collections import Counter
from fractions import Fraction
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from genai_skopje.geo import wgs84_to_utm
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE
from genai_skopje.trees.entities import Mentions, decimals, formats_of, layers_of
from genai_skopje.trees.load import (FieldDoc, Layer, Lexicon, Record, Register, name_words, unit_of, word_hit,
                                     words)
from genai_skopje.trees.menu import asks_for_at_least_one, has_word, mode_hits, tokens_of

KEY, LINE, TOP = "key", "line", "top"
# What a length written in the unit of a field is in metres.
_METRES = {"m": 1.0, "cm": 0.01, "mm": 0.001, "km": 1000.0}
# The roles of the fields that hold a measure of a tree.
_MEASURE_ROLES = ("crown_diameter", "trunk_circumference", "height")
# How a limit is worded in a rule: (upper limit, strict).
_LIMIT_WORDS = {(True, True): "below", (True, False): "at most", (False, True): "above", (False, False): "at least"}
_URL = re.compile(r"https?://[^\s\"'<>]+")
_TAG = re.compile(r"<[^>]+>")
_ABSTRACT = re.compile(r"<(?:\w+:)?(?:Abstract|abstract)\b[^>]*>(.*?)</", re.S)
_ITERATIONS = 8
MAX_KEYS = 4


def fmt(value: float, places: int = 2) -> str:
    return f"{value:.{places}f}"


def pct(part: int, whole: int, places: int = 2) -> str:
    return fmt(100 * part / whole, places) if whole else "n/a"


def is_null(value: object) -> bool:
    return value is None


def number(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def show(value: float) -> str:
    """A measured value as written: whole numbers without decimals."""
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


class Ctx:
    """The register, the mentions and the lexicon of one question, with helpers for places and names."""

    def __init__(self, register: Register, mentions: Mentions, lexicon: Lexicon, question: str) -> None:
        self.reg, self.m, self.lex, self.question = register, mentions, lexicon, question
        self.by_id = {str(r.values.get(register.key)): r for r in register.records()}
        self.layer_of = {layer.name: layer for layer in register.layers}

    def field(self, role: str) -> str | None:
        return self.reg.roles.get(role)

    def doc(self, name: str | None) -> FieldDoc | None:
        return self.reg.docs.get(name) if name else None

    def label(self, name: str) -> str:
        """A field with its documentation, e.g. `crown ("Crown diameter in m")`."""
        doc = self.doc(name)
        return f'{name} ("{doc.documentation}")' if doc and doc.documentation else name

    def short(self, layer: Layer) -> str:
        """The kind of a layer when it is the only one of that kind, else its name."""
        alone = layer.kind and sum(1 for other in self.reg.layers if other.kind == layer.kind) == 1
        return layer.kind if alone else layer.name

    def street_layers(self) -> list[Layer]:
        """The layers that hold the street-name field (whatever their kind or name)."""
        name = self.field("street_name")
        return [layer for layer in self.reg.layers if name and any(name in r.values for r in layer.records)]

    def named_layers(self, part: str) -> list[Layer]:
        """The layers a part names: by the kind words of the lexicon or by the name of the layer; else those the
        whole question names by kind."""
        tokens, kinds = tokens_of(part), set(layers_of(part, self.lex))

        def named(kind_set: set[str], use_names: bool) -> list[Layer]:
            return [layer for layer in self.reg.layers
                    if (layer.kind and layer.kind in kind_set)
                    or (use_names and tokens_of(layer.name) and tokens_of(layer.name) <= tokens)]

        return named(kinds, True) or named(set(self.m.layers), False)

    def layer_name(self, layer: Layer) -> str:
        return f"{layer.kind} layer ({layer.name})" if layer.kind else f"layer {layer.name}"

    def tree(self, record: Record) -> str:
        layer = self.layer_of[record.layer]
        kind = f"{layer.kind} tree" if layer.kind else "tree"
        return f"{kind} {record.values.get(self.reg.key)}"

    def rec_ref(self, record: Record) -> RowRef:
        layer = self.layer_of[record.layer]
        return RowRef(layer.primary.source_id, record.number, KEY)

    def file_ref(self, layer: Layer) -> RowRef:
        return RowRef(layer.primary.source_id, None, TOP)

    def doc_ref(self, name: str | None) -> tuple[RowRef, ...]:
        doc = self.doc(name)
        return (RowRef(doc.source_id, doc.line, LINE),) if doc and doc.line else ()

    def records(self) -> list[Record]:
        return self.reg.records()

    def layer_refs(self) -> tuple[RowRef, ...]:
        return tuple(self.file_ref(layer) for layer in self.reg.layers)

    def ids_with(self, role: str) -> list[Record]:
        name = self.field(role)
        return [self.by_id[i] for i in self.m.ids if i in self.by_id
                and (name is None or number(self.by_id[i].values.get(name)) is not None)]

    def places(self, part: str, default: int = 2) -> int:
        return decimals(part, self.lex, decimals(self.question, self.lex, default))

    def per_layer(self, test: Callable[[Record], bool]) -> str:
        return ", ".join(f"{self.short(layer)} {sum(1 for r in layer.records if test(r))}"
                         for layer in self.reg.layers)


def _fact(topic: str, value: object, sentence: str, refs: Sequence[RowRef] = (), unit: str = "",
          keys: Sequence[str] = ()) -> Fact:
    """A fact; `keys` are the values that answer a part, as the sentence writes them (value guard): only those that
    are in the sentence stay, without repeats, at most four."""
    kept = tuple(k for k in dict.fromkeys(str(k) for k in keys) if k and k in sentence)[:MAX_KEYS]
    return Fact(topic, sentence.rstrip("."), value if isinstance(value, (str, int, float, bool)) else str(value), unit,
                tuple(refs), "", sentence, kept)


# Species and genus counts.

def genus_top(c: Ctx, part: str) -> list[Fact]:
    name = c.field("genus_latin")
    if not name:
        return []
    records = c.records()
    counts = Counter(r.values.get(name) for r in records if not is_null(r.values.get(name)))
    if not counts:
        return []
    ranked = counts.most_common()
    best = ranked[0][1]
    tied = [genus for genus, count in ranked if count == best]
    total = len(records)
    places = c.places(part)
    refs = c.layer_refs()
    layers = " and ".join(c.layer_name(layer) for layer in c.reg.layers)
    head = (f"Most common Latin genus ({c.label(name)}) over all {total} returned records of {layers}: "
            f"{' and '.join(tied)}, {best} of {total} records ({pct(best, total, places)}%).")
    facts = [_fact("genus", tied[0], head, refs, keys=(tied[0], str(best), f"{pct(best, total, places)}%"))]
    for genus, count in ranked[len(tied):len(tied) + 2]:
        facts.append(_fact("genus", genus, f"Next Latin genus: {genus}, {count} of {total} records "
                                            f"({pct(count, total, places)}%).", refs,
                           keys=(genus, str(count))))
    for layer in c.reg.layers:
        inner = Counter(r.values.get(name) for r in layer.records if not is_null(r.values.get(name)))
        if inner:
            genus, count = inner.most_common(1)[0]
            facts.append(_fact("genus", genus, f"Most common Latin genus in the {c.layer_name(layer)}: {genus}, "
                                                f"{count} of {len(layer.records)} records "
                                                f"({pct(count, len(layer.records), places)}%).", [c.file_ref(layer)],
                               keys=(genus, str(count))))
    return facts


def _genus_of(c: Ctx, genus: str) -> Callable[[Record], bool]:
    fields = [c.field("genus_latin"), c.field("genus_local")]
    return lambda r: any(f and r.values.get(f) == genus for f in fields)


def genus_share(c: Ctx, part: str) -> list[Fact]:
    genera = list(c.m.genera)
    if not genera:
        return []
    places = c.places(part)
    pooled_first = has_word(part, c.lex.modes["pooled"])
    facts: list[Fact] = []
    for genus in genera:
        test = _genus_of(c, genus)
        layer_facts, shares = [], []
        for layer in c.reg.layers:
            n = len(layer.records)
            k = sum(1 for r in layer.records if test(r))
            shares.append((layer, k, n))
            layer_facts.append(_fact("share", f"{pct(k, n, places)}%",
                                     f"{genus} in the {c.layer_name(layer)}: {k} of its {n} records "
                                     f"({pct(k, n, places)}%).", [c.file_ref(layer)],
                                     keys=(f"{pct(k, n, places)}%", str(k))))
        total_k = sum(k for _, k, _ in shares)
        total_n = sum(n for _, _, n in shares)
        valid = [(layer, k, n) for layer, k, n in shares if n]
        if len(valid) >= 2:
            rates = [(100 * k / n, layer) for layer, k, n in valid]
            mean = sum(rate for rate, _ in rates) / len(rates)
            sizes = ", ".join(f"{c.short(layer)} {n}" for layer, _, n in valid)
            low, high = min(rates, key=lambda item: item[0]), max(rates, key=lambda item: item[0])
            same = round(low[0], places) == round(high[0], places)
            overall = pct(total_k, total_n, places)
            weighted = (f"weighted by record count, the pooled {genus} share is {total_k} of {total_n} records "
                        f"({overall}%).")
            if round(mean, places) != round(100 * total_k / total_n, places):
                lead = (f"The unweighted mean over layers ({fmt(mean, places)}%) differs from the overall share "
                        f"({overall}%), since the layers differ in size ({sizes}); {weighted}")
            else:
                lead = (f"The unweighted mean over layers ({fmt(mean, places)}%) equals the pooled share "
                        f"({overall}%) at {places} decimals (records per layer: {sizes}); {weighted}")
            pooled = _fact("share", f"{overall}%", lead, c.layer_refs(),
                           keys=(f"{overall}%", str(total_k), str(total_n)))
            each = "; ".join(f"{c.layer_name(layer)} {k} of {n} records ({pct(k, n, places)}%)"
                             for layer, k, n in valid)
            compare = _fact("share", f"{fmt(low[0], places)}%",
                            f"{'Yes' if same else 'No'}, {genus} is {'equally' if same else 'not equally'} common "
                            f"across {len(valid)} layers: {each}; lowest {fmt(low[0], places)}% "
                            f"({c.short(low[1])}), highest {fmt(high[0], places)}% ({c.short(high[1])}), a "
                            f"difference of {fmt(high[0] - low[0], places)} percentage points.", c.layer_refs(),
                            keys=("Yes" if same else "No", f"{fmt(low[0], places)}%", f"{fmt(high[0], places)}%",
                                  fmt(high[0] - low[0], places)))
            facts.extend([pooled, *layer_facts, compare] if pooled_first else [compare, *layer_facts, pooled])
        else:
            pooled = _fact("share", f"{pct(total_k, total_n, places)}%",
                           f"{genus} over all layers together: {total_k} of {total_n} records "
                           f"({pct(total_k, total_n, places)}%).", c.layer_refs(),
                           keys=(f"{pct(total_k, total_n, places)}%", str(total_k), str(total_n)))
            facts.extend([pooled, *layer_facts])
    return facts


def street_genus(c: Ctx, part: str) -> list[Fact]:
    street, layers = c.field("street_name"), c.street_layers()
    if not street or not layers or not c.m.genera:
        return []
    genus = c.m.genera[0]
    test = _genus_of(c, genus)
    groups: dict[str, list[Record]] = {}
    for record in (r for layer in layers for r in layer.records):
        value = record.values.get(street)
        if not is_null(value) and str(value).strip():
            groups.setdefault(str(value), []).append(record)
    places = c.places(part)
    rows = [(name, sum(1 for r in items if test(r)), len(items)) for name, items in groups.items()]
    m = c.m
    rules, count_rules, share_rules = [], [], []
    for limit, strict, upper in ((m.min_count, m.min_count_strict, False), (m.max_count, m.max_count_strict, True)):
        if limit is not None:
            count_rules.append(lambda row, v=limit, s=strict, u=upper: _meets(Fraction(row[2]), v, s, u))
            rules.append(f"{_LIMIT_WORDS[(upper, strict)]} {limit} street-named records")
    for limit, strict, upper in ((m.max_share, m.max_share_strict, True), (m.min_share, m.min_share_strict, False)):
        if limit is not None:
            share_rules.append(lambda row, v=limit, s=strict, u=upper: _meets(Fraction(100 * row[1], row[2]), v, s, u))
            rules.append(f"{genus} share {_LIMIT_WORDS[(upper, strict)]} {show(limit)}%")
    counted = [row for row in rows if all(rule(row) for rule in count_rules)]
    eligible = [row for row in counted if all(rule(row) for rule in share_rules)]
    if not eligible:
        return [_fact("street", 0, f"No street meets the rules ({', '.join(rules) or 'none'}).",
                      [c.file_ref(layer) for layer in layers], keys=("No street",))]
    lowest = has_word(part, c.lex.modes["lowest"])
    eligible.sort(key=lambda row: (row[1] / row[2], -row[2], row[0]), reverse=not lowest)
    winners = [row for row in eligible if row[1] * eligible[0][2] == eligible[0][1] * row[2]]
    word = "lowest" if lowest else "highest"
    text = "; ".join(f"{name}, {k} of {n} street-named records ({pct(k, n, places)}%)" for name, k, n in winners)
    tie = "no other eligible street ties it" if len(winners) == 1 else f"{len(winners)} streets tie"
    refs = [c.rec_ref(r) for r in groups[winners[0][0]][:3]]
    facts = [_fact("street", winners[0][0], f"Eligible street, {word} {genus} share: {text}; {tie}.", refs,
                   keys=(winners[0][0], f"{pct(winners[0][1], winners[0][2], places)}%")),
             _fact("street", len(eligible), f"Streets that meet the rules ({', '.join(rules) or 'none'}): "
                                            f"{len(eligible)} of {len(rows)} named streets.",
                                            [c.file_ref(layer) for layer in layers],
                                            keys=(str(len(eligible)), str(len(rows))))]
    for name, k, n in eligible[len(winners):len(winners) + 3]:
        facts.append(_fact("street", name, f"Next eligible street: {name}, {k} of {n} street-named records "
                                           f"({pct(k, n, places)}%).", [c.rec_ref(groups[name][0])],
                           keys=(name, f"{pct(k, n, places)}%")))
    excluded = [row for row in counted if row not in eligible]
    excluded.sort(key=lambda row: row[1] / row[2], reverse=True)
    for name, k, n in excluded[:2]:
        facts.append(_fact("street", name, f"Excluded by the share rule: {name}, {k} of {n} "
                                           f"({pct(k, n, places)}%).", [c.rec_ref(groups[name][0])],
                           keys=(name, f"{pct(k, n, places)}%")))
    return facts


def _meets(value: Fraction, limit: float, strict: bool, upper: bool) -> bool:
    """Whether a value is within a limit, exactly: below or at most for an upper limit, above or at least for a
    lower one, the limit itself counting unless the limit is strict."""
    bound = Fraction(str(limit))
    if upper:
        return value < bound if strict else value <= bound
    return value > bound if strict else value >= bound


def street_top(c: Ctx, part: str) -> list[Fact]:
    street, layers = c.field("street_name"), c.street_layers()
    if not street or not layers:
        return []
    pool = [r for layer in layers for r in layer.records]
    counts = Counter(str(r.values.get(street)) for r in pool
                     if not is_null(r.values.get(street)) and str(r.values.get(street)).strip())
    if not counts:
        return []
    ranked = counts.most_common()
    best = ranked[0][1]
    tied = [name for name, count in ranked if count == best]
    first = next(r for r in pool if str(r.values.get(street)) == tied[0])
    matched = [layer.primary.number_matched for layer in layers]
    total = f" (features matched by the query: {sum(int(m) for m in matched)})" if all(m and m.isdigit()
                                                                                       for m in matched) else ""
    refs = [c.file_ref(layer) for layer in layers]
    facts = [_fact("street", tied[0], f"Top street by number of records ({c.label(street)}): "
                                      f"{' and '.join(tied)}, {best} of the {len(pool)} street-named "
                                      f"records.", [c.rec_ref(first)], keys=(tied[0], str(best))),
             _fact("street", best, f"The street counts are over the {len(pool)} records returned by the query for "
                                   f"{' and '.join(c.layer_name(layer) for layer in layers)}{total}.", refs,
                   keys=(str(len(pool)),))]
    for name, count in ranked[len(tied):len(tied) + 2]:
        facts.append(_fact("street", name, f"Next street: {name}, {count} street-named records.", refs,
                           keys=(name, str(count))))
    return facts


def _label_fields(c: Ctx) -> list[str]:
    named = [name for name in c.m.fields if name != c.reg.key]
    if named:
        return named
    return [name for name in (c.field("species_latin"), c.field("genus_latin")) if name]


def label_counts(c: Ctx, part: str) -> list[Fact]:
    facts = []
    records = c.records()
    layers = " and ".join(c.layer_name(layer) for layer in c.reg.layers)
    counts: list[tuple[str, int]] = []
    for name in _label_fields(c):
        values = {str(r.values.get(name)) for r in records if not is_null(r.values.get(name))}
        if values:
            counts.append((name, len(values)))
    if len(counts) >= 2:
        summary = ", ".join(f"{c.label(name)}: {count}" for name, count in counts)
        doc_refs = [ref for name, _ in counts for ref in c.doc_ref(name)]
        facts.append(_fact("labels", counts[0][1], f"Number of different values, nulls left out, over all {len(records)} records of "
                                                   f"{layers}: {summary}.", [*c.layer_refs(), *doc_refs],
                           keys=tuple(str(count) for _, count in counts)))
    for name, count in counts:
        facts.append(_fact("labels", count, f"Number of different {c.label(name)} values, nulls left out, over all {len(records)} "
                                            f"records of {layers}: {count}.", [*c.layer_refs(), *c.doc_ref(name)],
                           keys=(str(count),)))
    species = c.field("species_latin")
    if species and (species in c.m.fields or has_word(part, c.lex.modes["species"]) or not c.m.fields):
        labels = {str(r.values.get(species)) for r in records if not is_null(r.values.get(species))}
        cultivar = {v for v in labels if re.search(r"['‘’\"]", v)}
        genus_only = {v for v in labels if len(v.split()) == 1 or re.search(r"\bspec\.?$|\bsp\.?$|\bspp\.?$", v)}
        hybrid = {v for v in labels if re.search(r"\s[x×]\s", v)}
        binomials = {" ".join(v.replace(" x ", " ").replace(" × ", " ").split()[:2]) for v in labels
                     if v not in genus_only}
        facts.append(_fact("labels", len(binomials),
                           f"The {len(labels)} distinct {species} labels: {len(cultivar)} contain a quote character "
                           f"(cultivar-style name), {len(genus_only)} are a single word or end in sp., spec. or spp., "
                           f"{len(hybrid)} carry a hybrid sign; without the quoted part, the genus-only labels and the "
                           f"hybrid sign they reduce to {len(binomials)} distinct genus-species names "
                           f"({'fewer than' if len(binomials) < len(labels) else 'as many as'} the labels).",
                           [*c.layer_refs(), *c.doc_ref(species)], keys=(str(len(binomials)), str(len(labels)))))
    return facts


# Nulls, zeros, years and ages.

def _role_fields(c: Ctx, part: str) -> list[str]:
    from genai_skopje.trees.entities import field_mentions
    names, roles = field_mentions(part, c.reg, c.lex)
    if not names and not roles:
        names, roles = list(c.m.fields), list(c.m.roles)
    found = [c.field(role) for role in roles if c.field(role)]
    return list(dict.fromkeys([*found, *names]))


def nulls(c: Ctx, part: str) -> list[Fact]:
    records = c.records()
    total = len(records)
    facts = []
    fields = _role_fields(c, part)
    for name in fields:
        count = sum(1 for r in records if is_null(r.values.get(name)))
        facts.append(_fact("nulls", count, f"Records with a null {c.label(name)}: {count} of {total} "
                                           f"({c.per_layer(lambda r, n=name: is_null(r.values.get(n)))}).",
                           [*c.layer_refs(), *c.doc_ref(name)], keys=(str(count), str(total))))
    year, age = c.field("plant_year"), c.field("age")
    if year in fields and age in fields:
        rows = [r for r in records if is_null(r.values.get(year)) and not is_null(r.values.get(age))]
        ids = ", ".join(str(r.values.get(c.reg.key)) for r in rows[:6])
        combo = _fact("nulls", len(rows),
                      f"Records with a null {year} while {age} holds a value: {len(rows)}"
                      + (f" ({ids})." if rows else "."),
                      [c.rec_ref(r) for r in rows[:3]] or c.layer_refs(), keys=(str(len(rows)),))
        asked = len(fields) == 2 and has_word(part, c.lex.modes["contrast"])
        facts = [combo, *facts] if asked else [*facts, combo]
    local, latin = c.field("genus_local"), c.field("genus_latin")
    if local in fields and latin:
        rows = [r for r in records if is_null(r.values.get(local))]
        known = sum(1 for r in rows if not is_null(r.values.get(latin)))
        if rows:
            facts.append(_fact("nulls", known, f"Of the {len(rows)} records with a null {local}, {known} have a "
                                               f"{latin} value (Latin genus label) and {len(rows) - known} have none.",
                               [c.rec_ref(r) for r in rows[:3]], keys=(str(known), str(len(rows) - known))))
    return facts


def zero_measure(c: Ctx, part: str) -> list[Fact]:
    def numeric(name: str) -> bool:
        return any(number(r.values.get(name)) is not None for r in c.records()[:50])

    fields = [name for name in _role_fields(c, part) if numeric(name)]
    if not fields:
        fields = [name for name in (c.field(role) for role in _MEASURE_ROLES) if name and numeric(name)]
    if not fields:
        return []
    rows = [r for r in c.records() if all(number(r.values.get(name)) == 0 for name in fields)]
    names = " and ".join(c.label(name) for name in fields)
    names += " " + ("both" if len(fields) == 2 else "all" if len(fields) > 2 else "")
    listed = ", ".join(c.tree(r) for r in rows[:5])
    facts = [_fact("zeros", str(rows[0].values.get(c.reg.key)) if len(rows) == 1 else len(rows),
                   f"Records with {names.strip()} stored as 0: {len(rows)}" + (f": {listed}." if rows else "."),
                   [c.rec_ref(r) for r in rows[:3]] or c.layer_refs(),
                   keys=(str(rows[0].values.get(c.reg.key)) if len(rows) == 1 else "", str(len(rows))))]
    if rows:
        other = {k: v for k, v in rows[0].values.items() if k not in fields and k != c.reg.key}
        shown = ", ".join(f"{k} {'null' if v is None else v}" for k, v in list(other.items())[:12])
        facts.append(_fact("zeros", len(other), f"The other fields of {c.tree(rows[0])}: {shown}.",
                           [c.rec_ref(rows[0])]))
    status = [name for name, doc in c.reg.docs.items()
              if word_hit([*name_words(name), doc.documentation], c.lex.status_words, c.lex)]
    facts.append(_fact("zeros", len(status), "No field whose name or documentation mentions removal or status; "
                                             f"documented fields checked: {', '.join(c.reg.docs) or 'none'}."
                       if not status else f"Fields whose name or documentation mentions removal or status: "
                                          f"{', '.join(status)}.", c.layer_refs(), keys=tuple(status[:MAX_KEYS]) or ("No field",)))
    return facts


def _year(value: object) -> int | None:
    text = str(value).strip() if value is not None else ""
    return int(text[:4]) if re.fullmatch(r"\d{4}(\.0+)?", text) else None


def age_check(c: Ctx, part: str) -> list[Fact]:
    year, age = c.field("plant_year"), c.field("age")
    if not year or not age:
        return []
    reference = c.m.reference_year
    if reference is None:
        stamps = [f.timestamp for layer in c.reg.layers for f in layer.files if f.timestamp]
        reference = int(stamps[0][:4]) if stamps else None
    if reference is None:
        return []
    both = [r for r in c.records() if _year(r.values.get(year)) is not None and number(r.values.get(age)) is not None]
    wrong = [r for r in both if number(r.values.get(age)) != reference - _year(r.values.get(year))]
    examples = ", ".join(f"{r.values.get(c.reg.key)} ({year} {r.values.get(year)}, {age} {show(number(r.values.get(age)))})"
                         for r in wrong[:4])
    return [_fact("ages", len(wrong), f"Records with both {year} and {age}: {len(both)}; {age} differs from "
                                      f"{reference} minus {year} in {len(wrong)} of them and agrees in "
                                      f"{len(both) - len(wrong)}" + (f"; e.g. {examples}." if wrong else "."),
                  [c.rec_ref(r) for r in wrong[:3]] or c.layer_refs(),
                  keys=(str(len(wrong)), str(len(both)), str(len(both) - len(wrong))))] + no_date(c, part)


def no_date(c: Ctx, part: str) -> list[Fact]:
    dated = [name for name, doc in c.reg.docs.items()
             if word_hit([*name_words(name), doc.documentation], c.lex.date_words, c.lex)]
    stamps = sorted({f.timestamp for layer in c.reg.layers for f in layer.files if f.timestamp})
    if dated:
        return [_fact("dates", len(dated), f"Fields that hold a date: {', '.join(dated)}.",
                      [ref for name in dated for ref in c.doc_ref(name)],
                      keys=tuple(dated[:MAX_KEYS]))]
    year, age = c.field("plant_year"), c.field("age")
    held = " and ".join(name for name in (year, age) if name)
    return [_fact("dates", 0, f"No field whose name or documentation mentions a date or a survey; documented fields "
                              f"checked: {', '.join(c.reg.docs) or 'none'}. Year fields held: "
                              f"{held or 'none'}; response timestamps of the files: "
                              f"{', '.join(stamps[:2]) or 'none'}.", c.layer_refs(),
                  keys=("No field",))]


def year_share(c: Ctx, part: str) -> list[Fact]:
    year = c.field("plant_year")
    if not year or not c.m.years:
        return []
    a, b = c.m.years
    known = [r for r in c.records() if _year(r.values.get(year)) is not None]
    inside = [r for r in known if a <= _year(r.values.get(year)) <= b]
    places = c.places(part)
    return [_fact("years", f"{pct(len(inside), len(known), places)}%",
                  f"{len(known)} records hold a {year} value; {len(inside)} of them fall in {a} through {b} inclusive; "
                  f"share {len(inside)} / {len(known)} = {pct(len(inside), len(known), places)}%.",
                  c.layer_refs(), keys=(f"{pct(len(inside), len(known), places)}%", str(len(inside)), str(len(known)))),
            _fact("years", len(c.records()) - len(known), f"Records with no {year}: {len(c.records()) - len(known)} "
                                                          f"(left out of the denominator).", c.layer_refs(),
                  keys=(str(len(c.records()) - len(known)),))]


def owner(c: Ctx, part: str) -> list[Fact]:
    name = c.field("owner")
    if not name:
        return []
    records = c.records()
    counts = Counter("null" if is_null(r.values.get(name)) else str(r.values.get(name)) for r in records)
    facts = []
    for value, count in counts.most_common(4):
        facts.append(_fact("owner", value, f"{c.label(name)} holds \"{value}\" in {count} of {len(records)} "
                                           f"records ({c.per_layer(lambda r, v=value: str(r.values.get(name)) == v)}).",
                           [*c.layer_refs(), *c.doc_ref(name)], keys=(value, str(count))))
    return facts


# Files, formats and identity.

def _utc(moment: datetime, places: int) -> str:
    text = moment.astimezone(timezone.utc).strftime("%H:%M:%S.%f")
    return text[:9 + places] if places else text[:8]


def timestamps(c: Ctx, part: str) -> list[Fact]:
    facts = []
    places = c.places(part, 3)
    if len(c.m.times) >= 2:
        a, b = c.m.times[0], c.m.times[1]
        gap = abs((a - b).total_seconds())
        nominal = abs((a.replace(tzinfo=None) - b.replace(tzinfo=None)).total_seconds())
        shift = abs((a.utcoffset() - b.utcoffset()).total_seconds())
        sentence = (f"{c.m.time_texts[0]} is {_utc(a, places)} UTC and {c.m.time_texts[1]} is {_utc(b, places)} UTC; "
                    f"taken on one date they are {fmt(gap, places)} seconds apart")
        if has_word(part, c.lex.time_units) or round(nominal, places) != round(gap, places):
            sentence += f"; the two clock readings, zones ignored, differ by {fmt(nominal, places)} seconds"
        if shift:
            sentence += f"; the two UTC offsets differ by {fmt(shift, places)} seconds"
        facts.append(_fact("time", fmt(gap, places), sentence + ".", c.layer_refs(), "s",
                           keys=(fmt(gap, places), _utc(a, places), _utc(b, places))))
    for layer in c.reg.layers:
        for info in layer.files:
            if info.timestamp:
                facts.append(_fact("time", info.timestamp, f"Response timestamp of {info.file_name} "
                                                           f"({c.layer_name(layer)}): {info.timestamp}.",
                                   [RowRef(info.source_id, None, TOP)], keys=(info.timestamp,)))
    return facts


def fid_join(c: Ctx, part: str) -> list[Fact]:
    gpkgs = [(layer, info) for layer in c.reg.layers for info in layer.files if info.fids]
    if len(gpkgs) < 2:
        return []
    (la, a), (lb, b) = gpkgs[0], gpkgs[1]
    by_fid_a = {fid: gid for gid, fid in a.fids.items()}
    by_fid_b = {fid: gid for gid, fid in b.fids.items()}
    common = sorted(set(by_fid_a) & set(by_fid_b))
    same = sum(1 for fid in common if by_fid_a[fid] == by_fid_b[fid])
    span = lambda fids: f"{min(fids)}-{max(fids)}" if fids else "none"  # noqa: E731
    refs = [RowRef(a.source_id, None, TOP), RowRef(b.source_id, None, TOP)]
    if not common:
        verdict = "no records (no shared fid values)"
    elif same == len(common):
        verdict = f"the same record in all {len(common)} cases"
    else:
        verdict = f"different records in {len(common) - same} of {len(common)} cases"
    return [_fact("fid", len(common), f"fid values held by both GeoPackage files: {len(common)} ({a.file_name} fid "
                                      f"{span(list(by_fid_a))}, {b.file_name} fid {span(list(by_fid_b))}).", refs,
                  keys=(str(len(common)),)),
            _fact("fid", same, f"Among the {len(common)} shared fid values, {same} map to an identical "
                               f"{c.reg.key} in each file; matching rows by fid only would link {verdict}.", refs,
                  keys=(str(same), str(len(common))))
            ] + key_doc(c, part)[:1]


def key_doc(c: Ctx, part: str) -> list[Fact]:
    key = c.reg.key
    ids = [str(r.values.get(key)) for r in c.records()]
    doc = c.doc(key)
    facts = [_fact("key", key, f"Record key field: {key}, documented as \"{doc.documentation if doc else 'key'}\"; its "
                               f"{len(ids)} values are {'unique' if len(set(ids)) == len(ids) else 'not unique'} over "
                               f"{len(c.reg.layers)} layer{'' if len(c.reg.layers) == 1 else 's'}.",
                   [*c.doc_ref(key), *c.layer_refs()],
                   keys=(key, "not unique" if len(set(ids)) != len(ids) else "unique"))]
    for name in c.m.fields:
        if name == key:
            continue
        for layer in c.reg.layers:
            values = [r.values.get(name) for r in layer.records if not is_null(r.values.get(name))]
            if values:
                distinct = len(set(map(str, values)))
                facts.append(_fact("key", distinct,
                                   f"{c.label(name)} in the {c.layer_name(layer)}: {distinct} distinct values over "
                                   f"{len(layer.records)} records ("
                                   + ("all different)." if distinct == len(layer.records) == len(values) else
                                      f"{len(layer.records) - distinct} records repeat a value or hold none)."),
                                   [c.file_ref(layer), *c.doc_ref(name)], keys=(str(distinct),)))
    return facts


def value_count(c: Ctx, part: str) -> list[Fact]:
    facts = []
    targets = [name for name in c.m.fields if name != c.reg.key]
    layers = c.named_layers(part) or c.reg.layers
    key_doc_entry = c.doc(c.reg.key)
    key_tail = (f"; the documented key field is {c.reg.key} (\"{key_doc_entry.documentation}\")"
                if (has_word(part, c.lex.modes["key"]) and key_doc_entry) else "")
    for value in c.m.quoted:
        for name in targets:
            for layer in layers:
                if name not in (layer.records[0].values if layer.records else {}):
                    continue
                rows = [r for r in layer.records if r.values.get(name) is not None and str(r.values.get(name)) == value]
                refs = ([c.rec_ref(r) for r in rows[:2]] or [c.file_ref(layer)]) + list(c.doc_ref(c.reg.key))
                facts.append(_fact("value", len(rows), f"Records of the {c.layer_name(layer)} with {name} exactly "
                                                       f"\"{value}\": {len(rows)}{key_tail}.", refs,
                                  keys=(str(len(rows)),)))
    return facts


def distinct_trees(c: Ctx, part: str) -> list[Fact]:
    facts = []
    seen: dict[str, set[str]] = {}
    for layer in c.reg.layers:
        ids = set()
        for info in layer.files:
            ids |= set(info.ids)
        seen[layer.name] = ids
    total = set().union(*seen.values()) if seen else set()
    overlap = len(set.intersection(*seen.values())) if len(seen) >= 2 else 0
    split = ", ".join(f"{c.layer_name(layer)} {len(seen[layer.name])}" for layer in c.reg.layers)
    facts.append(_fact("distinct", len(total), f"Distinct {c.reg.key} values over all formats: "
                                               f"{len(total)} ({split}); {overlap} {c.reg.key} values are in more than "
                                               f"one layer.", c.layer_refs(), keys=(str(len(total)),)))
    for layer in c.reg.layers:
        counts = ", ".join(f"{info.fmt} {len(info.ids)}" for info in layer.files)
        same = all(set(info.ids) == set(layer.files[0].ids) for info in layer.files)
        facts.append(_fact("distinct", len(seen[layer.name]),
                           f"The {c.layer_name(layer)} files ({counts} records) hold "
                           f"{'the same' if same else 'different'} {c.reg.key} sets "
                           f"({', '.join(str(len(set(info.ids))) for info in layer.files)} distinct values).",
                           [RowRef(info.source_id, None, TOP) for info in layer.files],
                           keys=(str(len(seen[layer.name])),)))
    return facts


def licence(c: Ctx, part: str) -> list[Fact]:
    found: list[tuple[int, Fact]] = []
    seen = set()
    for text in c.reg.texts:
        if not text.file_name.lower().endswith(".xml"):
            continue
        for number_, line in enumerate(text.lines, 1):
            plain = _TAG.sub(" ", line)
            lowered = plain.lower()
            if not any(w in lowered for w in c.lex.licence_stems):
                continue
            name = url = None
            rank = 1
            for blob in re.findall(r"\{[^{}]*\}", plain):
                try:
                    data = json.loads(blob)
                except ValueError:
                    continue
                if isinstance(data, dict) and data.get("name") and data.get("url"):
                    name, url, rank = str(data["name"]), str(data["url"]), 0
            if name is None:
                urls = _URL.findall(plain)
                if not urls:
                    continue
                url = urls[0].rstrip(".,;")
                sentences = re.split(r"(?<=[.!?])\s+", " ".join(plain.split()))
                name = next((s for s in sentences if any(w in s.lower() for w in c.lex.licence_stems)), sentences[0])
                name = name[:200]
            if (name, url) in seen:
                continue
            seen.add((name, url))
            found.append((rank, _fact("licence", name, f"Licence found in {text.file_name}: name {name}; link {url}.",
                                      [RowRef(text.source_id, number_, LINE)], keys=(name, url))))
    found.sort(key=lambda item: item[0])
    return [fact for _, fact in found[:3]]


def abstracts(c: Ctx) -> list[Fact]:
    facts = []
    for text in c.reg.texts:
        joined = "\n".join(text.lines)
        for match in _ABSTRACT.findall(joined)[:2]:
            plain = " ".join(_TAG.sub(" ", match).split())
            if plain:
                line = joined[:joined.find(match)].count("\n") + 1
                facts.append(_fact("scope", plain[:200], f"Service description in {text.file_name}: \"{plain[:300]}\".",
                                   [RowRef(text.source_id, line, LINE)]))
    return facts


def coverage(c: Ctx, part: str) -> list[Fact]:
    if not planar_ok(c):
        return []
    records = [r for r in c.records() if r.x is not None]
    if not records:
        return []
    xs, ys = [r.x for r in records], [r.y for r in records]
    crs = next((layer.primary.crs for layer in c.reg.layers if layer.primary.crs), "")
    split = ", ".join(f"{c.layer_name(layer)} {len(layer.records)}" for layer in c.reg.layers)
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    facts = [_fact("scope", len(c.records()),
                   f"The extract holds {len(c.records())} tree records ({split}), all inside a window of about "
                   f"{fmt(width / 1000, 2)} km by {fmt(height / 1000, 2)} km (easting {fmt(min(xs))}-{fmt(max(xs))}, "
                   f"northing {fmt(min(ys))}-{fmt(max(ys))}, {crs}).",
                   c.layer_refs(), keys=(str(len(c.records())), fmt(width / 1000, 2), fmt(height / 1000, 2)))]
    facts.extend(abstracts(c)[:2])
    for layer in c.reg.layers:
        matched = layer.primary.number_matched
        if matched:
            returned = len(layer.records)
            share = (" (a part of the matched features)" if matched.isdigit() and returned < int(matched)
                     else " (all of them)" if matched.isdigit() and returned == int(matched) else "")
            facts.append(_fact("scope", matched, f"The query of the {c.layer_name(layer)} matched {matched} features "
                                                 f"and returned {returned}{share}.", [c.file_ref(layer)],
                               keys=(matched, str(returned))))
    return facts


def geometry_kind(c: Ctx, part: str) -> list[Fact]:
    types = Counter("Point" if r.x is not None else "none" for r in c.records())
    geo_docs = sorted({doc.type_name for doc in c.reg.docs.values() if doc.type_name.startswith("gml:")})
    crown = c.field("crown_diameter")
    facts = [_fact("geometry", "Point", f"{types.get('Point', 0)} of {len(c.records())} records have a point location "
                                        f"(geometry XSD types: {', '.join(geo_docs) or 'none'}).", [*c.layer_refs()],
                   keys=("point", str(types.get('Point', 0)), str(len(c.records()))))]
    if crown:
        facts.append(_fact("geometry", crown, f"Crown size is stored as the attribute {c.label(crown)}.",
                           [*c.doc_ref(crown)], keys=(crown,)))
    shaped = [name for name, doc in c.reg.docs.items()
              if any(w in words(name.replace("_", " ") + " " + doc.documentation) for w in c.lex.shape_words)]
    facts.append(_fact("geometry", len(shaped), "Fields whose name or documentation mentions an outline, polygon, "
                       f"shade or shadow: {', '.join(shaped) or 'none'} (documented fields checked: "
                       f"{', '.join(c.reg.docs) or 'none'}).", [ref for name in shaped for ref in c.doc_ref(name)]
                       or c.layer_refs(), keys=tuple(shaped[:MAX_KEYS]) or ("none",)))
    return facts


def field_meaning(c: Ctx, part: str) -> list[Fact]:
    facts = []
    by_name = {name: role for role, name in c.reg.roles.items()}
    for name in _role_fields(c, part) or list(c.m.fields):
        doc = c.doc(name)
        if not doc:
            continue
        unit = unit_of(doc)
        gloss = c.lex.gloss.get(by_name.get(name, ""), "")
        meaning = (f"Documentation of field {name}: \"{doc.documentation}\""
                   + (f", i.e. the {gloss}" if gloss else "") + (f" in {unit}" if unit else "") + ".")
        doc_keys = (doc.documentation, f"in {unit}" if unit else "")
        named = []
        for record in [c.by_id[i] for i in c.m.ids if i in c.by_id]:
            value = number(record.values.get(name))
            if value is None:
                continue
            converted, other = "", ""
            if unit == "cm":
                other = fmt(value / 100)
                converted = f" = {other} m"
            elif unit == "m":
                other = fmt(value * 100)
                converted = f" = {other} cm"
            named.append((record, value, other, f"{c.tree(record)}: {name} = {show(value)} {unit}{converted}"
                                                + (f" ({gloss})" if gloss else "") + "."))
        if not named:
            facts.append(_fact("field", name, meaning, c.doc_ref(name), keys=doc_keys))
            continue
        record, value, other, text = named[0]
        facts.append(_fact("field", name, f"{meaning} Named record {text}", [*c.doc_ref(name), c.rec_ref(record)],
                           keys=tuple(key for key in (other, show(value), *doc_keys) if key)[:MAX_KEYS]))
        for record, value, other, text in named[1:]:
            facts.append(_fact("field", show(value), text, [c.rec_ref(record)], keys=(other, show(value))))
    return facts


# Geometry of trees.

def _crown(c: Ctx, record: Record) -> float | None:
    name = c.field("crown_diameter")
    return number(record.values.get(name)) if name else None


def _crown_unit(c: Ctx) -> str:
    """The unit the documentation gives the crown diameter ("" when it gives none)."""
    return unit_of(c.doc(c.field("crown_diameter")))


def _in_metres(value: float, unit: str) -> float | None:
    """A length written in the unit of its field, in metres; None when the unit is no known length."""
    factor = _METRES.get(unit)
    return value * factor if factor is not None else None


def _length(value: float, unit: str) -> str:
    """A length with its documented unit and, when that is not metres, the same length in metres."""
    metres = _in_metres(value, unit)
    return f"{show(value)} {unit}" + ("" if unit == "m" or metres is None else f" = {show(metres)} m")


def _lens(r1: float, r2: float, d: float) -> float:
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a1 = r1 * r1 * math.acos((d * d + r1 * r1 - r2 * r2) / (2 * d * r1))
    a2 = r2 * r2 * math.acos((d * d + r2 * r2 - r1 * r1) / (2 * d * r2))
    a3 = 0.5 * math.sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2))
    return a1 + a2 - a3


def circles(c: Ctx, part: str) -> list[Fact]:
    if not planar_ok(c):
        return []
    trees = [r for r in c.ids_with("crown_diameter") if r.x is not None]
    if len(trees) < 2:
        return []
    a, b = trees[0], trees[1]
    unit = _crown_unit(c)
    da, db = _in_metres(_crown(c, a), unit), _in_metres(_crown(c, b), unit)
    if da is None or db is None:
        return []  # the coordinates are in metres: the crown needs a documented length unit to be set beside them
    ra, rb = da / 2, db / 2
    d = math.dist((a.x, a.y), (b.x, b.y))
    places = c.places(part)
    inter = _lens(ra, rb, d)
    area_a, area_b = math.pi * ra * ra, math.pi * rb * rb
    union = area_a + area_b - inter
    gap = d - ra - rb
    refs = [c.rec_ref(a), c.rec_ref(b)]
    crown = c.field("crown_diameter")
    base = _fact("circle", fmt(d, places), f"Crown circles from {crown}: {c.tree(a)} diameter "
                                           f"{_length(_crown(c, a), unit)} (radius {show(ra)} m), {c.tree(b)} diameter "
                                           f"{_length(_crown(c, b), unit)} (radius {show(rb)} m); the two centres lie "
                                           f"{fmt(d, places)} m apart.", refs, "m", keys=(fmt(d, places),))
    both = _fact("circle", fmt(inter, places), f"Intersection area of the two crown circles: "
                                               f"{fmt(inter, places)} m².", refs, "m²", keys=(fmt(inter, places),))
    one = _fact("circle", fmt(union, places), f"Union area of the two crown circles (the overlap counted "
                                              f"once): {fmt(union, places)} m² ({fmt(area_a, places)} + "
                                              f"{fmt(area_b, places)} - {fmt(inter, places)} m²).", refs, "m²",
                keys=(fmt(union, places),))
    edge = _fact("circle", fmt(abs(gap), places),
                 f"No overlap: the closest points of the two circles are {fmt(gap, places)} m apart (centre distance "
                 f"{fmt(d, places)} m less the radii {show(ra)} m and {show(rb)} m)." if gap > 0 else
                 f"Overlap: the centres lie {fmt(d, places)} m apart, {fmt(-gap, places)} m closer than the radii "
                 f"added up ({show(ra + rb)} m).", refs, "m",
                 keys=("No overlap" if gap > 0 else "Overlap", fmt(abs(gap), places)))
    modes = c.lex.modes
    # "at least one of" outweighs a word that ties with the union; "either" only breaks a tie, never over a gap word
    either = 2 * asks_for_at_least_one(part, c.lex) + 0.5 * has_word(part, modes["quantifier"])
    wanted = max(("both", "union", "gap"), key=lambda mode: mode_hits(part, modes[
        {"both": "intersection", "union": "union", "gap": "gap"}[mode]]) + (either if mode == "union" else 0))
    return {"union": [one, both, base, edge], "gap": [edge, base, both, one],
            "both": [both, base, one, edge]}[wanted]


def disc(c: Ctx, part: str) -> list[Fact]:
    facts = []
    places = c.places(part)
    unit = _crown_unit(c)
    for record in c.ids_with("crown_diameter"):
        diameter = _crown(c, record)
        metres = _in_metres(diameter, unit)
        if metres is None:  # no documented length unit: the figure is kept in the unit of the field, as written
            r = diameter / 2
            facts.append(_fact("disc", fmt(math.pi * r * r, places),
                               f"Crown disc of {c.tree(record)}: {c.field('crown_diameter')} {show(diameter)} (no length "
                               f"unit documented), radius {show(r)}, area pi x {show(r)}² = {fmt(math.pi * r * r, places)} "
                               f"in the squared unit of the field.", [c.rec_ref(record)],
                               keys=(fmt(math.pi * r * r, places),)))
            continue
        r = metres / 2
        facts.append(_fact("disc", fmt(math.pi * r * r, places),
                           f"Crown disc of {c.tree(record)}: {c.field('crown_diameter')} {_length(diameter, unit)}, radius "
                           f"{show(r)} m, area pi x {show(r)}² = {fmt(math.pi * r * r, places)} m².",
                           [c.rec_ref(record)], "m²", keys=(fmt(math.pi * r * r, places),)))
    return facts


def trunk(c: Ctx, part: str) -> list[Fact]:
    name = c.field("trunk_circumference")
    if not name:
        return []
    unit = unit_of(c.doc(name))  # no unit is assumed: without one the figures are given as they are
    tail = f" {unit}" if unit else ""
    places = c.places(part)
    facts = []
    for record in c.ids_with("trunk_circumference"):
        value = number(record.values.get(name))
        facts.append(_fact("trunk", fmt(value / math.pi, places),
                           f"{c.tree(record)}: {name} (trunk circumference) {show(value)}{tail}; diameter of a circle "
                           f"with that circumference: {show(value)} / pi = {fmt(value / math.pi, places)}{tail}.",
                           [c.rec_ref(record), *c.doc_ref(name)], unit,
                           keys=(fmt(value / math.pi, places),)))
    return facts


def radius_count(c: Ctx, part: str) -> list[Fact]:
    if not planar_ok(c):
        return []
    centres = [c.by_id[i] for i in c.m.ids if i in c.by_id and c.by_id[i].x is not None]
    if not centres or c.m.radius is None:
        return []
    centre, radius = centres[0], c.m.radius
    rows = [(math.dist((centre.x, centre.y), (r.x, r.y)), r) for r in c.records() if r.x is not None]
    inside = [r for d, r in rows if d <= radius + 1e-9]
    outside = sorted(d for d, _ in rows if d > radius + 1e-9)
    places = c.places(part)
    facts = [_fact("radius", len(inside), f"Points at planar distance ≤ {show(radius)} m from {c.tree(centre)} "
                                          f"(boundary included, {c.tree(centre)} itself at 0 m): "
                                          f"{len(inside)} ({c.per_layer(lambda r: r in inside)}).",
                   [c.rec_ref(r) for r in inside[:3]], "count", keys=(str(len(inside)),))]
    if outside:
        facts.append(_fact("radius", fmt(outside[0], places), f"The nearest point outside the circle is "
                                                              f"{fmt(outside[0], places)} m away.", [c.rec_ref(centre)],
                           keys=(fmt(outside[0], places),)))
    return facts


def _measure_fields(c: Ctx, part: str) -> list[str]:
    """The numeric fields a part names; the crown diameter when it names none."""
    named = [name for name in _role_fields(c, part) if any(number(r.values.get(name)) is not None
                                                           for r in c.records()[:50])]
    return named or [name for name in (c.field("crown_diameter"),) if name]


def nearest_pair(c: Ctx, part: str) -> list[Fact]:
    if not planar_ok(c):
        return []
    named = c.named_layers(part)
    layers = named if len(named) >= 2 else c.reg.layers
    if len(layers) < 2:
        return []
    positive = has_word(part, c.lex.modes["positive"])
    fields = _measure_fields(c, part) if positive else []
    keep = (lambda r: all((number(r.values.get(name)) or 0) > 0 for name in fields)) if fields else (lambda r: True)
    rule = f" among records with {' and '.join(c.label(name) for name in fields)} above 0" if fields else ""
    found = []
    for first, second in itertools.combinations(layers, 2):
        best = None
        for p in first.records:
            if p.x is None or not keep(p):
                continue
            for s in second.records:
                if s.x is None or not keep(s):
                    continue
                d = math.dist((p.x, p.y), (s.x, s.y))
                if best is None or d < best[0]:
                    best = (d, p, s)
        if best is not None:
            found.append((best, first, second))
    found.sort(key=lambda item: item[0][0])
    places = c.places(part)
    return [_fact("pair", fmt(d, places), f"Closest pair between the {c.layer_name(first)} and the "
                                          f"{c.layer_name(second)}{rule}: {c.tree(p)} and {c.tree(s)}, "
                                          f"{fmt(d, places)} m apart (planar, between the points).",
                  [c.rec_ref(p), c.rec_ref(s)], "m",
                  keys=(fmt(d, places), str(p.values.get(c.reg.key)), str(s.values.get(c.reg.key)))) for (d, p, s), first, second in found]


_UTM_ZONE_RE = re.compile(r"UTM zone (\d+)N")


def epsg_code(crs: str | None) -> int | None:
    match = re.search(r"(\d{4,5})\s*$", crs or "")
    return int(match[1]) if match else None


def primary_code(layer: Layer) -> int | None:
    """The EPSG number of the file whose coordinates are used (the primary one); None when that file names no CRS (a
    GeoJSON without one is CRS84, geographic, by RFC 7946)."""
    return epsg_code(layer.primary.crs)


def planar_ok(c: Ctx) -> bool:
    """True when coordinates may be measured in metres: the file of every layer whose coordinates are used has a
    verified projected CRS in metres, and all layers share the same one (by its canonical code)."""
    systems = set()
    for layer in c.reg.layers:
        code = primary_code(layer)
        entry = VERIFIED_CRS_TABLE.get(f"EPSG:{code}") if code is not None else None
        if entry is None or entry.kind != "projected" or entry.unit != "metre":
            return False
        systems.add(entry.canon or f"EPSG:{code}")
    return len(systems) == 1


def crs_name(code: int | None) -> str:
    if code is None:
        return "unknown"
    entry = VERIFIED_CRS_TABLE.get(f"EPSG:{code}")
    if entry is None:
        return f"EPSG:{code}"
    if entry.kind == "projected":
        return f"{entry.name}, projected, {entry.unit}s (easting, northing)"
    return f"{entry.name} {entry.kind}, {entry.unit}s"


def utm_zone(code: int | None) -> int | None:
    """Northern UTM zone of a verified projected metre CRS, else None."""
    entry = VERIFIED_CRS_TABLE.get(f"EPSG:{code}") if code is not None else None
    if entry is None or entry.kind != "projected" or entry.unit != "metre":
        return None
    if entry.utm_zone:
        return entry.utm_zone
    match = _UTM_ZONE_RE.search(entry.name)
    return int(match[1]) if match else None


def to_lonlat(x: float, y: float, zone: int) -> tuple[float, float]:
    """Longitude and latitude of a UTM point (northern zone) by Newton steps on the forward projection."""
    lon, lat = (zone - 1) * 6 - 180 + 3, 45.0
    for _ in range(_ITERATIONS):
        e0, n0 = wgs84_to_utm(lon, lat, zone)
        e1, _ = wgs84_to_utm(lon + 1e-6, lat, zone)
        _, n2 = wgs84_to_utm(lon, lat + 1e-6, zone)
        e2, _ = wgs84_to_utm(lon, lat + 1e-6, zone)
        _, n1 = wgs84_to_utm(lon + 1e-6, lat, zone)
        a, b, cc, d = (e1 - e0) / 1e-6, (e2 - e0) / 1e-6, (n1 - n0) / 1e-6, (n2 - n0) / 1e-6
        det = a * d - b * cc
        dx, dy = x - e0, y - n0
        lon += (d * dx - b * dy) / det
        lat += (-cc * dx + a * dy) / det
    return lon, lat


def crs(c: Ctx, part: str) -> list[Fact]:
    wanted = formats_of(part, c.lex)
    found = [(info.fmt in wanted, _fact("crs", info.crs, f"CRS of {info.file_name}: {info.crs} = "
                                                         f"{crs_name(epsg_code(info.crs))}.",
                                        [RowRef(info.source_id, None, TOP)], keys=(info.crs,)))
             for layer in c.reg.layers for info in layer.files if info.crs]
    found.sort(key=lambda item: not item[0])
    return [fact for _, fact in found][:3]


def lonlat(c: Ctx, part: str) -> list[Fact]:
    places = c.places(part, 6)
    facts = []
    for record in [c.by_id[i] for i in c.m.ids if i in c.by_id and c.by_id[i].x is not None]:
        layer = c.layer_of[record.layer]
        code = primary_code(layer)
        zone = utm_zone(code)
        if zone is None:
            continue
        lon, lat = to_lonlat(record.x, record.y, zone)
        facts.append(_fact("lonlat", f"{lon:.{places}f}",
                           f"{c.tree(record)}: native easting {fmt(record.x)} m, northing {fmt(record.y)} m "
                           f"(EPSG:{code}) -> longitude {lon:.{places}f}, latitude {lat:.{places}f} (WGS 84/ETRS89, "
                           f"longitude first).", [c.rec_ref(record)],
                           keys=(f"{lon:.{places}f}", f"{lat:.{places}f}")))
    return facts + crs(c, part)[:1]


def box(c: Ctx, part: str) -> list[Fact]:
    if not planar_ok(c):
        return []
    b = c.m.box
    if b is None:
        return []
    places = c.places(part)
    records = [r for r in c.records() if r.x is not None]
    inside = [r for r in records if b.x0 <= r.x <= b.x1 and b.y0 <= r.y <= b.y1]
    outside = [r for r in records if r not in inside]
    per_layer = [sum(1 for r in inside if r.layer == layer.name) for layer in c.reg.layers]
    split = ", ".join(f"{c.short(layer)} {n}" for layer, n in zip(c.reg.layers, per_layer))
    # what a part asks: what stays inside per layer, what is removed, and, if there is room, the total inside
    box_keys = [*map(str, per_layer), str(len(outside))]
    if len(set(box_keys)) < MAX_KEYS:
        box_keys.append(str(len(inside)))
    facts = [_fact("box", len(inside), f"Inside the box, edges counted in (easting {show(b.x0)}-{show(b.x1)}, northing "
                                       f"{show(b.y0)}-{show(b.y1)}): {len(inside)} of {len(records)} records "
                                       f"({split}); {len(outside)} outside.",
                   c.layer_refs(), "count", keys=box_keys)]
    beyond = []
    for r in outside[:4]:
        edges = []
        if r.x < b.x0:
            edges.append(f"the western edge (easting {show(b.x0)}) by {fmt(b.x0 - r.x, places)} m")
        if r.x > b.x1:
            edges.append(f"the eastern edge (easting {show(b.x1)}) by {fmt(r.x - b.x1, places)} m")
        if r.y < b.y0:
            edges.append(f"the southern edge (northing {show(b.y0)}) by {fmt(b.y0 - r.y, places)} m")
        if r.y > b.y1:
            edges.append(f"the northern edge (northing {show(b.y1)}) by {fmt(r.y - b.y1, places)} m")
        beyond.append(_fact("box", str(r.values.get(c.reg.key)), f"Outside the box: {c.tree(r)} at easting "
                                                                 f"{fmt(r.x)}, northing {fmt(r.y)}, beyond "
                                                                 f"{' and '.join(edges)}.", [c.rec_ref(r)],
                            keys=(str(r.values.get(c.reg.key)),)))
    return [*beyond[:1], *facts, *beyond[1:]] if has_word(part, c.lex.modes["outside"]) else [*facts, *beyond]


def tree_record(c: Ctx, part: str) -> list[Fact]:
    facts = []
    by_name = {name: role for role, name in c.reg.roles.items()}
    asked = _role_fields(c, part)
    for record in [c.by_id[i] for i in c.m.ids if i in c.by_id]:
        names = list(dict.fromkeys([*asked, *(c.field(r) for r in ("genus_local", "genus_latin", "species_latin",
                                                                       "species_local") if c.field(r))]))
        shown = []
        for name in names:
            if name not in record.values:
                continue
            value = record.values.get(name)
            gloss = c.lex.gloss.get(by_name.get(name, ""), "")
            shown.append(f"{name}{f' ({gloss})' if gloss else ''} is {'null' if value is None else value}")
        if shown:
            # the values of the fields the part names (the word "null" for a null one), else, when it names none, of
            # the genus and species fields; the id only if none holds a value
            if asked:
                values = ["null" if record.values.get(n) is None else str(record.values[n]) for n in asked
                          if n in record.values]
            else:
                values = [str(record.values[n]) for n in names if record.values.get(n) is not None]
            facts.append(_fact("record", str(record.values.get(c.reg.key)),
                               f"{c.tree(record)}: {'; '.join(shown)}.", [c.rec_ref(record)],
                               keys=values or (str(record.values.get(c.reg.key)),)))
    return facts


SUBS: dict[str, Callable[[Ctx, str], list[Fact]]] = {
    "genus_top": genus_top, "genus_share": genus_share, "street_genus": street_genus, "street_top": street_top,
    "label_counts": label_counts, "nulls": nulls, "zero_measure": zero_measure, "age_check": age_check,
    "no_date": no_date, "year_share": year_share, "owner": owner, "timestamps": timestamps, "fid_join": fid_join,
    "key_doc": key_doc, "value_count": value_count, "distinct_trees": distinct_trees, "licence": licence,
    "coverage": coverage, "geometry_kind": geometry_kind, "field_meaning": field_meaning, "circles": circles,
    "disc": disc, "trunk": trunk, "radius_count": radius_count, "nearest_pair": nearest_pair, "crs": crs,
    "lonlat": lonlat, "box": box, "tree_record": tree_record}
