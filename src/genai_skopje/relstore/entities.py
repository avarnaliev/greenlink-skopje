"""Entity anchoring, label/relation matching, and parameter extraction for relstore.

Strictly separates `Question` signals (used to decide operation kinds) from `Context` parameters (entity anchors,
units, rounding precision, and class filters). Zero hardcoded schema names or single-question regexes.
"""

import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources

from genai_skopje.relstore.catalog import EntityRecord, LoadedStore
from genai_skopje.relstore.geometry import safe_int

_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_TOKEN_RE = re.compile(r"[^\s,;?!()\[\]\"'“”‘’]+")
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|\d+")
_TYPE_NUM_RE = re.compile(r"\b([A-Za-z]{3,20})\s+(\d{2,12})(?:\s+and\s+(\d{2,12}))?\b")
_EXACT_LABEL_RE = re.compile(r"\bexact\s+([A-Za-z][A-Za-z0-9_-]{1,40})(?:-labelled|-labeled|\s+label|\s+node|\b)", re.I)
_KV_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]{1,40})\s*=\s*([A-Za-z0-9_.:-]{1,40})\b")
_DECIMALS_WORD_RE = re.compile(r"\bto\s+(one|two|three|four|[0-4])\s+decimal", re.I)
_DECIMALS_STEP_RE = re.compile(r"\bto\s+0\.(\d{1,4})\s*(?:m²|m2|m|ha|%)\b", re.I)
_WORD_DEC_MAP = {"one": 1, "two": 2, "three": 3, "four": 4}
PHRASE_STOPS = frozenset({
    "the", "a", "an", "of", "in", "on", "to", "for", "with", "from", "by", "at", "is", "are", "was", "were",
    "this", "that", "these", "those", "our", "your", "their", "and", "or", "if", "can", "could", "should",
    "what", "how", "which", "does", "do", "did", "has", "have", "be", "not", "no", "it", "its", "we", "i",
})
_PHRASE_STOPS = PHRASE_STOPS
_REL_SKIP_TOKENS = frozenset({"has", "the", "for", "and", "of", "by", "in", "to"})
_MAX_SCAN_CHARS = 50000


@dataclass(frozen=True)
class WordBank:
    categories: Mapping[str, frozenset[str]]

    def words(self, category: str) -> frozenset[str]:
        return self.categories.get(category, frozenset())


@cache
def load_default_words() -> tuple[str, ...]:
    """Loads default operational cue words from `words.toml`."""
    raw = tomllib.loads(resources.files(__package__).joinpath("words.toml").read_text(encoding="utf-8"))
    items = raw.get("words")
    if not isinstance(items, list):
        return ()
    return tuple(str(x).strip().lower() for x in items if isinstance(x, str) and x.strip())


def parse_word_bank(overrides: Sequence[str] = ()) -> WordBank:
    entries = [*load_default_words(), *overrides]
    cats: dict[str, set[str]] = {}
    for entry in entries:
        if ":" not in entry:
            continue
        cat, rest = entry.split(":", 1)
        cat, rest = cat.strip().lower(), rest.strip().lower()
        if cat and rest:
            cats.setdefault(cat, set()).add(rest)
    return WordBank({k: frozenset(v) for k, v in cats.items()})


def simple_tokens(text: str) -> list[str]:
    clipped = text[:_MAX_SCAN_CHARS]
    return [m.group(0).lower() for m in _WORD_RE.finditer(clipped)]


def singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


_singular = singular


def stem_set(text: str) -> frozenset[str]:
    toks = simple_tokens(text)
    out = set(toks)
    for t in toks:
        out.add(_singular(t))
        if "_" in t:
            for sub in t.split("_"):
                if sub:
                    out.add(sub)
                    out.add(_singular(sub))
    if "%" in text:
        out.add("%")
    return frozenset(out)


def split_ident(name: str) -> list[str]:
    parts: list[str] = []
    for chunk in name.replace("-", "_").split("_"):
        if not chunk:
            continue
        parts.extend(m.group(0).lower() for m in _CAMEL_SPLIT_RE.finditer(chunk))
    return parts


@dataclass(frozen=True)
class Mentions:
    entities_q: tuple[EntityRecord, ...]
    entities_all: tuple[EntityRecord, ...]
    labels_q: tuple[str, ...]
    labels_all: tuple[str, ...]
    target_label: str | None
    target_rel: str | None
    decimals: int | None
    area_decimals: int | None
    dist_decimals: int | None
    area_unit: str
    kv_pairs: tuple[tuple[str, str], ...]
    filter_values: tuple[str, ...]
    group_prop: str | None
    group_values: tuple[str, ...]
    class_filter: str | None


def _anchor_entities(text: str, store: LoadedStore, limit: int = 8) -> list[EntityRecord]:
    clipped = text[:_MAX_SCAN_CHARS]
    found_pks: list[str] = []
    seen_pks: set[str] = set()

    def _add(pks: Sequence[str]) -> None:
        if len(pks) == 1 and pks[0] not in seen_pks and len(found_pks) < limit:
            seen_pks.add(pks[0])
            found_pks.append(pks[0])

    # 1. Exact PKs, external IDs, or composite tokens (containing digit, '_', ':', '-', or '/')
    for match in _TOKEN_RE.finditer(clipped):
        tok = match.group(0).strip(".,;:?!()[]{}'\"")
        if len(tok) < 2:
            continue
        if any(ch.isdigit() or ch in ("_", ":", "/", "-") for ch in tok):
            _add(store.lookup_by_ext_id(tok))

    # 2. Type + numeric ID pairs (e.g. "item 101", "zones 510 and 520")
    for match in _TYPE_NUM_RE.finditer(clipped):
        tw = _singular(match.group(1).lower())
        for num in (match.group(2), match.group(3)):
            if num:
                _add(store.lookup_by_type_num(tw, num))

    # 3. Short multi-word text values (unique names/addresses)
    raw_words = [m.group(0).strip(".,;:?!()[]{}'\"") for m in _TOKEN_RE.finditer(clipped)]
    raw_words = [w for w in raw_words if w]
    n_words = len(raw_words)
    for size in (3, 2):
        for i in range(0, max(0, n_words - size + 1)):
            if raw_words[i].lower() in _PHRASE_STOPS:
                continue
            phrase = " ".join(raw_words[i:i + size])
            if len(phrase) < 5 or len(phrase) > 70:
                continue
            if not any(ch.isalpha() for ch in phrase):
                continue
            hits = store.lookup_by_text(phrase)
            if len(hits) == 1:
                _add(hits)

    records: list[EntityRecord] = []
    for pk in found_pks:
        rec = store.fetch_entity(pk)
        if rec is not None:
            records.append(rec)
    return records


def _match_labels(text: str, store: LoadedStore) -> list[str]:
    clipped = text[:_MAX_SCAN_CHARS]
    db_labels = list(store.catalog.labels.keys())
    if not db_labels:
        return []
    label_by_lower = {lb.lower(): lb for lb in db_labels}
    found: list[str] = []

    def _add(lb: str) -> None:
        if lb not in found:
            found.append(lb)

    for m in _EXACT_LABEL_RE.finditer(clipped):
        cand = m.group(1).strip().lower()
        if cand in label_by_lower:
            _add(label_by_lower[cand])

    raw_words = _WORD_RE.findall(clipped)
    raw_set = set(raw_words)
    for lb in db_labels:
        if lb in raw_set:
            _add(lb)

    toks_low = {w.lower() for w in raw_words}
    toks_sing = {_singular(w) for w in toks_low}
    for lb in db_labels:
        if lb.lower() in toks_low or lb.lower() in toks_sing:
            _add(lb)

    suffix_map: dict[str, list[str]] = {}
    for lb in db_labels:
        parts = split_ident(lb)
        if len(parts) >= 2:
            tail = parts[-1]
            if tail not in label_by_lower:
                suffix_map.setdefault(tail, []).append(lb)
    for tok in toks_sing | toks_low:
        cands = suffix_map.get(tok)
        if cands and len(cands) == 1:
            _add(cands[0])

    return found


def _match_rel_type(
    q_text: str, ctx_text: str, store: LoadedStore, entities: Sequence[EntityRecord]
) -> str | None:
    """Matches a relationship type strictly from schema relation identifiers or unique outgoing link on an entity."""
    rels = store.catalog.rels
    if not rels:
        return None
    full_stems = stem_set(q_text) | stem_set(ctx_text)
    full_low = f"{q_text}\n{ctx_text}".lower()
    # 1. Exact relation identifier match (highest priority)
    exact_hits = [rt for rt in rels if rt.lower() in full_low]
    if len(exact_hits) == 1:
        return exact_hits[0]

    # 2. Identifier-token overlap with Question/Context
    scored: list[tuple[int, str]] = []
    for rt in rels:
        parts = [p for p in split_ident(rt) if len(p) >= 3 and p not in _REL_SKIP_TOKENS]
        hits = 0
        for p in parts:
            if p in full_stems:
                hits += 1
            elif len(p) >= 5 and any(s.startswith(p[:5]) for s in full_stems if len(s) >= 5):
                hits += 1
        if hits > 0:
            scored.append((hits, rt))
    if scored:
        scored.sort(key=lambda x: (-x[0], x[1]))
        if len(scored) == 1 or scored[0][0] > scored[1][0]:
            return scored[0][1]

    # 3. Unique non-singleton outgoing relation on the first anchored entity
    if entities:
        out_edges = store.outgoing_links(entities[0].pk)
        non_singleton: set[str] = set()
        for _, rt, _, _ in out_edges:
            rc = rels.get(rt)
            if rc is None:
                continue
            end_counts = [store.catalog.labels[lb].count for lb in rc.end_labels if lb in store.catalog.labels]
            if end_counts and max(end_counts) > 1:
                non_singleton.add(rt)
        if len(non_singleton) == 1:
            return next(iter(non_singleton))
    return None


def _parse_decimals(text: str) -> tuple[int | None, int | None, int | None]:
    gen = area = dist = None
    for m in _DECIMALS_WORD_RE.finditer(text):
        tok = m.group(1).lower()
        val = _WORD_DEC_MAP.get(tok) if tok in _WORD_DEC_MAP else safe_int(tok)
        if val is not None:
            gen = val
    for m in _DECIMALS_STEP_RE.finditer(text):
        places = len(m.group(1))
        tail = m.group(0).lower()
        if "m²" in tail or "m2" in tail or "ha" in tail:
            area = places
        elif "m" in tail:
            dist = places
    return gen, area, dist


def _extract_filter_and_group(
    q_text: str, store: LoadedStore, target_label: str | None, bank: WordBank
) -> tuple[list[str], str | None, list[str]]:
    """Finds categorical filter values and group-by properties mentioned in `q_text` for `target_label`."""
    if not target_label or target_label not in store.catalog.labels:
        return [], None, []
    lc = store.catalog.labels[target_label]
    q_low = q_text.lower()
    q_toks = set(simple_tokens(q_text))
    q_sings = {_singular(t) for t in q_toks}
    q_all = q_toks | q_sings
    known_props_low = {k.lower() for k in lc.prop_counts}
    label_toks = set(split_ident(target_label))
    ignore_vals = PHRASE_STOPS | bank.words("count") | label_toks

    # 1. Detect a categorical property with 1+ mentioned values (group-by when >=2 values, or subtype filter when 1)
    best_group: tuple[int, str, list[str]] | None = None
    for prop_key, val_map in lc.categorical.items():
        if len(val_map) < 2 or len(val_map) > 12:
            continue
        matched_vals: list[str] = []
        for val in val_map:
            vlow = val.lower()
            if len(vlow) < 3 or vlow in ignore_vals:
                continue
            if vlow in q_all or ("_" in vlow and vlow in q_low):
                matched_vals.append(val)
        if matched_vals:
            prop_hit = 1 if (prop_key.lower() in q_low or set(split_ident(prop_key)) & q_all) else 0
            score = len(matched_vals) * 10 + prop_hit
            if best_group is None or score > best_group[0]:
                best_group = (score, prop_key, matched_vals)

    # Also detect explicit mention of a categorical property key with a group cue
    group_prop: str | None = None
    group_vals: list[str] = []
    if best_group is not None and len(best_group[2]) >= 2:
        group_prop, group_vals = best_group[1], best_group[2]
    elif q_all & bank.words("group"):
        prop_hits = [
            k for k, vm in lc.categorical.items()
            if 2 <= len(vm) <= 12 and (k.lower() in q_low or (set(split_ident(k)) - {"id", "code"}) & q_all)
        ]
        if len(prop_hits) == 1:
            group_prop = prop_hits[0]
            group_vals = list(lc.categorical[group_prop].keys())
        elif best_group is not None:
            group_prop, group_vals = best_group[1], best_group[2]
    elif best_group is not None and len(best_group[2]) == 1:
        # Single categorical subtype mentioned alongside a filter value
        group_prop, group_vals = best_group[1], best_group[2]

    # 2. Specific filter values: underscore-joined known categorical values OR explicit filter-cued values
    filters: list[str] = []
    for prop_key, val_map in lc.categorical.items():
        if prop_key == group_prop and len(group_vals) >= 2:
            continue
        for val in val_map:
            vlow = val.lower()
            if "_" in vlow and len(vlow) >= 4 and vlow in q_low and val not in filters:
                filters.append(val)
    if q_all & bank.words("filter"):
        for tok in simple_tokens(q_text):
            if "_" in tok and len(tok) >= 4 and tok not in [f.lower() for f in filters]:
                if tok not in known_props_low and not store.lookup_by_ext_id(tok):
                    filters.append(tok)
    return filters, group_prop, group_vals


def _extract_class_filter(q_text: str, ctx_text: str, store: LoadedStore, entities: Sequence[EntityRecord]) -> str | None:
    """Discovers a categorical sub-class token (e.g. a semantic surface class) purely from the DB's catalog."""
    if not entities or store.schema.link is None:
        return None
    # Collect categorical values present on labels reachable via outgoing links from the anchored entity's labels
    ent_labels = set(entities[0].labels)
    child_labels: set[str] = set()
    for rc in store.catalog.rels.values():
        if any(lb in ent_labels for lb in rc.start_labels):
            for elb, ecnt in rc.end_labels.items():
                if ecnt > 1 and elb in store.catalog.labels:
                    child_labels.add(elb)
    cand_vals: list[str] = []
    for clb in sorted(child_labels):
        lc = store.catalog.labels[clb]
        for vmap in lc.categorical.values():
            if 2 <= len(vmap) <= 12:
                for v in vmap:
                    if len(v) >= 4 and v not in cand_vals:
                        cand_vals.append(v)
    if not cand_vals:
        return None
    combined = f"{q_text}\n{ctx_text}"
    comb_low = combined.lower()
    comb_toks = stem_set(combined)
    for cv in cand_vals:
        if cv.lower() in comb_low:
            return cv
    # Match distinctive split token (excluding tokens shared by all sibling values)
    common_toks: set[str] = set()
    if len(cand_vals) >= 2:
        token_sets = [set(split_ident(v)) for v in cand_vals]
        for t in token_sets[0]:
            if sum(1 for ts in token_sets if t in ts) >= 2:
                common_toks.add(t)
    matches = [
        cv for cv in cand_vals
        if any(p in comb_toks for p in split_ident(cv) if len(p) >= 3 and p not in common_toks)
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def extract_mentions(question_text: str, context_text: str, store: LoadedStore, bank: WordBank) -> Mentions:
    """Extracts anchored entities, target labels, relationship types, and parameters from Question and Context."""
    q_clip = question_text[:_MAX_SCAN_CHARS]
    c_clip = context_text[:_MAX_SCAN_CHARS]

    ent_q = _anchor_entities(q_clip, store)
    ent_c = _anchor_entities(c_clip, store)
    ent_all: list[EntityRecord] = list(ent_q)
    seen_pk = {e.pk for e in ent_all}
    for e in ent_c:
        if e.pk not in seen_pk:
            seen_pk.add(e.pk)
            ent_all.append(e)

    lbl_q = _match_labels(q_clip, store)
    lbl_c = _match_labels(c_clip, store)
    lbl_all: list[str] = list(lbl_q)
    for lb in lbl_c:
        if lb not in lbl_all:
            lbl_all.append(lb)

    target_label: str | None = None
    for lb in lbl_all:
        lc = store.catalog.labels.get(lb)
        if lc is not None and lc.count > 1:
            target_label = lb
            break
    if target_label is None and lbl_all:
        target_label = lbl_all[0]

    target_rel = _match_rel_type(q_clip, c_clip, store, ent_all)
    gen_dec, area_dec, dist_dec = _parse_decimals(f"{c_clip}\n{q_clip}")
    ha_words = bank.words("area_unit_ha")
    area_unit = "ha" if (stem_set(q_clip) | stem_set(c_clip)) & ha_words else "m2"

    kv_pairs = tuple((m.group(1), m.group(2)) for m in _KV_RE.finditer(q_clip))
    filter_vals, group_prop, group_vals = _extract_filter_and_group(q_clip, store, target_label, bank)
    class_filter = _extract_class_filter(q_clip, c_clip, store, ent_all)

    return Mentions(
        entities_q=tuple(ent_q),
        entities_all=tuple(ent_all),
        labels_q=tuple(lbl_q),
        labels_all=tuple(lbl_all),
        target_label=target_label,
        target_rel=target_rel,
        decimals=gen_dec,
        area_decimals=area_dec,
        dist_decimals=dist_dec,
        area_unit=area_unit,
        kv_pairs=kv_pairs,
        filter_values=tuple(filter_vals),
        group_prop=group_prop,
        group_values=tuple(group_vals),
        class_filter=class_filter,
    )
