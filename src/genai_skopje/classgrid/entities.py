"""Dynamic entity, class, boundary, year, and parameter extraction for `classgrid`.

Strict separation: `Question` determines target classes, operations, and question-level overrides; `Context` provides
parameters (default boundary, edition years, rounding precision, denominator rule). No dataset-specific names, codes,
or phrases are hardcoded here.
"""

import calendar
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.classgrid.load import (
    BoundaryFeature,
    ClassGridDataset,
    RasterLayer,
    looks_like_place_name,
    safe_int,
)

# Strictly linear-time regexes (no nested quantifiers; safe on 200 KB whitespace-free strings).
_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_DEC_PLACES_RE = re.compile(r"\b(one|two|three|four|five|[0-6])\s+decimal\s+places?\b", re.I)
_ROUND_AREA_RE = re.compile(
    r"(?:round\s+areas?\s+to|areas?\s+(?:with\s+)?precision|area\s+precision)\s+(0(?:\.0*[1-9])?|1)\b", re.I
)
_ROUND_SHARE_RE = re.compile(
    r"(?:shares?\s+to|shares?\s+(?:with\s+)?precision|share\s+precision)\s+(0(?:\.0*[1-9])?|1)\b", re.I
)
_NOMINAL_M2_RE = re.compile(r"(?<!\d)(\d{1,7}(?:\.\d{1,4})?)\s*(?:m²|m2|sq\.?\s*m|square\s+met(?:re|er)s?)\b", re.I)
_CODE_CUE_RE = re.compile(r"\b(?:value|code|class|pixel|cell)\s*(?:=|of|is)?\s*(-?\d{1,9})\b", re.I)
_WATER_CODE_RE = re.compile(r"\bwater\s+(?:class|code|value)?\s*(\d{1,9})\b", re.I)
_GRID_IN_Q_RE = re.compile(r"(?<!\d)(\d{1,2})\s*(?:x|×|-by-|\s+by\s+)\s*(\d{1,2})\s*-?\s*deg(?:ree)?", re.I)
_PLACE_PREP_RE = re.compile(
    r"\b(?:in|within|inside|across|for)\s+(?:the\s+)?([A-Z][A-Za-z\-]+(?:\s+(?:of\s+)?[A-Z][A-Za-z\-]+){0,3})"
)
_COMPARE_BEFORE_RE = re.compile(r"\b(?:compare|comparing|compared|versus|vs|between|ratio\s+of)\s*$", re.I)
_FROM_BEFORE_RE = re.compile(r"\bfrom\s+$", re.I)
_LOSS_BEFORE_RE = re.compile(r"\bloss\s+of\s+$", re.I)
_ARROW_RE = re.compile(r"(?:->|→)")
_INTO_RE = re.compile(r"\binto\b", re.I)
_BECAME_RE = re.compile(r"\b(?:became|become|becomes)\b", re.I)
_REPLACED_BY_RE = re.compile(r"\b(?:replaced|displaced|overtaken|supplanted)\s+by\b", re.I)
_TO_RE = re.compile(r"\bto\b", re.I)
_VERB_BEFORE_TO_RE = re.compile(r"\b([a-z]{4,24}(?:ed|ing))\s+to\b", re.I)
_NON_TRANS_VERBS = frozenset({
    "compared", "comparing", "related", "relating", "linked", "linking", "connected", "connecting",
    "limited", "limiting", "restricted", "restricting", "assigned", "assigning", "allocated",
    "allocating", "attached", "attaching", "adding", "according", "belonging", "referring",
})
_NON_PLACE_WORDS = frozenset(
    w.lower() for w in (*calendar.month_name, *calendar.day_name) if w
)

_WORD_TO_INT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_GENERIC_LEGEND_WORDS = frozenset({
    "cover", "covered", "area", "areas", "class", "type", "bodies", "body",
    "permanent", "natural", "other", "and", "or", "of", "the", "in", "sparse",
    "vegetation",
})


@dataclass(frozen=True)
class ParsedMentions:
    """Entities and parameters extracted from `part`/`question` and `context`."""
    boundaries: tuple[BoundaryFeature, ...]
    boundaries_from_question: tuple[BoundaryFeature, ...]
    ambiguous_boundary: bool
    unresolved_boundary: bool
    class_codes: tuple[int, ...]
    explicit_codes: tuple[int, ...]
    transition_pair: tuple[int, int] | None
    broad_veg_query: bool
    veg_non_crop_codes: tuple[int, ...]
    veg_crop_codes: tuple[int, ...]
    water_code: int | None
    water_mode: str  # 'include', 'exclude', 'both'
    years_question: tuple[int, ...]
    years_context: tuple[int, ...]
    area_decimals: int
    share_decimals: int
    nominal_cell_m2: float | None
    grid_step_override: int | None
    tokens: frozenset[str]
    stemmed_tokens: frozenset[str]


def tokenize(text: str) -> frozenset[str]:
    return frozenset(w.lower() for w in _WORD_RE.findall(text))


def stem_tokens(toks: frozenset[str]) -> frozenset[str]:
    """Adds simple singular forms (`-s` stripped for words > 3 chars) to `toks`."""
    extra = {t[:-1] for t in toks if len(t) > 3 and t.endswith("s") and not t.endswith("ss")}
    return toks | extra


def _norm_phrase(text: str) -> str:
    return " ".join(w.lower() for w in _WORD_RE.findall(text))


def fmt_decimal(value: float | None, decimals: int) -> str | None:
    """Formats a finite number with `ROUND_HALF_UP`, returning None on overflow or non-finite input."""
    if value is None or not math.isfinite(value) or decimals < 0 or decimals > 8:
        return None
    if abs(value) > 1e15:
        return None
    try:
        d = Decimal(str(value))
        quant = Decimal("1") if decimals == 0 else Decimal(10) ** (-decimals)
        return str(d.quantize(quant, rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError):
        return None


def fmt_int(value: int) -> str:
    return f"{value:,}"


def _decimals_from_step(step_text: str) -> int | None:
    s = step_text.strip()
    if s == "1":
        return 0
    if "." in s:
        return len(s.split(".", 1)[1])
    return None


def _parse_decimals(question: str, context: str) -> tuple[int, int]:
    area_dec, share_dec = 1, 2
    m_a = _ROUND_AREA_RE.search(context)
    if m_a is not None:
        d = _decimals_from_step(m_a.group(1))
        if d is not None:
            area_dec = d
    m_s = _ROUND_SHARE_RE.search(context)
    if m_s is not None:
        d = _decimals_from_step(m_s.group(1))
        if d is not None:
            share_dec = d
    # Question-level override (e.g. "to three decimal places")
    m_q = _DEC_PLACES_RE.search(question)
    if m_q is not None:
        raw = m_q.group(1).lower()
        ov = _WORD_TO_INT.get(raw)
        if ov is None:
            ov = safe_int(raw, 2)
        if ov is not None and 0 <= ov <= 6:
            area_dec = ov
    return area_dec, share_dec


def _strip_admin_prefix(norm_name: str, admin_prefixes: Sequence[str]) -> str:
    parts = norm_name.split()
    changed = True
    pref_set = set(admin_prefixes)
    while changed and len(parts) >= 2:
        changed = False
        if parts[0] in pref_set:
            if len(parts) >= 3 and parts[1] == "of":
                parts = parts[2:]
                changed = True
            elif len(parts) >= 2:
                parts = parts[1:]
                changed = True
    return " ".join(parts)


def _boundary_name_index(boundaries: Sequence[BoundaryFeature],
                         admin_prefixes: Sequence[str]) -> tuple[dict[str, list[BoundaryFeature]],
                                                                  dict[str, list[BoundaryFeature]]]:
    """Builds dynamic normalized-name indices using value shape (never hardcoded property key names)."""
    full_map: dict[str, list[BoundaryFeature]] = {}
    short_map: dict[str, list[BoundaryFeature]] = {}
    for b in boundaries:
        seen_full: set[str] = set()
        seen_short: set[str] = set()
        for val in b.properties.values():
            if not looks_like_place_name(val):
                continue
            norm = _norm_phrase(val)
            if len(norm) < 3 or norm.isdigit():
                continue
            if norm not in seen_full:
                seen_full.add(norm)
                full_map.setdefault(norm, []).append(b)
            stripped = _strip_admin_prefix(norm, admin_prefixes)
            if stripped != norm and len(stripped) >= 3 and stripped not in seen_short:
                seen_short.add(stripped)
                short_map.setdefault(stripped, []).append(b)
    return full_map, short_map


def _match_boundaries_in_text(text: str, full_map: Mapping[str, list[BoundaryFeature]],
                              short_map: Mapping[str, list[BoundaryFeature]]) -> tuple[list[BoundaryFeature], bool]:
    """Matches boundary names in `text` (longest first); flags ambiguity if a matched name hits >1 feature."""
    norm_text = f" {_norm_phrase(text)} "
    found: list[BoundaryFeature] = []
    seen_keys: set[tuple[str, int]] = set()
    ambiguous = False

    # Check longer names first so full names match before shorter stripped forms.
    candidates: list[tuple[int, str, list[BoundaryFeature]]] = []
    for name, feats in full_map.items():
        candidates.append((len(name), name, feats))
    for name, feats in short_map.items():
        if name not in full_map:
            candidates.append((len(name), name, feats))
    candidates.sort(key=lambda item: -item[0])

    consumed_spans: list[tuple[int, int]] = []
    for _, name, feats in candidates:
        needle = f" {name} "
        pos = norm_text.find(needle)
        if pos < 0:
            continue
        span = (pos, pos + len(needle))
        if any(s <= span[0] and span[1] <= e for s, e in consumed_spans):
            continue
        consumed_spans.append(span)
        unique_feats = list({(f.source.source_id, f.feature_index): f for f in feats}.values())
        if len(unique_feats) > 1:
            ambiguous = True
            continue
        feat = unique_feats[0]
        fkey = (feat.source.source_id, feat.feature_index)
        if fkey not in seen_keys:
            seen_keys.add(fkey)
            found.append(feat)
    return found, ambiguous


def _unified_legend(rasters: Sequence[RasterLayer]) -> dict[int, str]:
    merged: dict[int, str] = {}
    for r in rasters:
        for code, label in r.legend.items():
            merged.setdefault(code, label)
    return merged


def _match_legend_classes(text: str, legend: Mapping[int, str], max_digits: int) -> tuple[list[int], list[int]]:
    """Matches legend classes mentioned in `text` by label phrase, slash/and variants, distinctive word, or explicit code."""
    norm_text = f" {_norm_phrase(text)} "
    text_tokens = tokenize(text)
    matched: list[int] = []
    explicit_codes: list[int] = []

    # 1. Explicit code mentions ("value 102", "class 103", "code 101")
    for m in _CODE_CUE_RE.finditer(text):
        code = safe_int(m.group(1), max_digits)
        if code is not None:
            if code not in explicit_codes:
                explicit_codes.append(code)
            if code in legend and code not in matched:
                matched.append(code)

    # 2. Full label phrase match (and slash/and normalized variants, e.g. "heath/bog" -> "heath bog")
    for code, label in sorted(legend.items()):
        norm_lbl = _norm_phrase(label)
        if not norm_lbl:
            continue
        variants = {norm_lbl}
        no_and = " ".join(w for w in norm_lbl.split() if w != "and")
        if no_and and no_and != norm_lbl:
            variants.add(no_and)
        if any(f" {v} " in norm_text for v in variants):
            if code not in matched:
                matched.append(code)

    # 3. Distinctive stem/word match (only words unique to one legend entry)
    word_to_codes: dict[str, set[int]] = {}
    for code, label in legend.items():
        for w in _WORD_RE.findall(label.lower()):
            if len(w) < 4 or w in _GENERIC_LEGEND_WORDS:
                continue
            stem = w[:-1] if len(w) > 4 and w.endswith("s") else w
            word_to_codes.setdefault(stem, set()).add(code)
    for stem, codes in word_to_codes.items():
        if len(codes) != 1:
            continue
        code = next(iter(codes))
        if code in matched:
            continue
        if stem in text_tokens or f"{stem}s" in text_tokens:
            matched.append(code)

    return matched, explicit_codes


def _find_legend_spans(text: str, legend: Mapping[int, str], max_digits: int) -> list[tuple[int, int, int]]:
    """Finds non-overlapping `(start, end, code)` character spans of legend class mentions in `text` (linear time)."""
    spans: list[tuple[int, int, int]] = []
    # 1. Explicit code mentions ("class 10", "code 50", "value 102")
    for m in _CODE_CUE_RE.finditer(text):
        code = safe_int(m.group(1), max_digits)
        if code is not None and code in legend:
            spans.append((m.start(), m.end(), code))

    # Build distinctive single-word stems (unique to one legend class)
    word_to_codes: dict[str, set[int]] = {}
    for code, label in legend.items():
        for w in _WORD_RE.findall(label.lower()):
            if len(w) < 4 or w in _GENERIC_LEGEND_WORDS:
                continue
            stem = w[:-1] if len(w) > 4 and w.endswith("s") else w
            word_to_codes.setdefault(stem, set()).add(code)
    unique_stems = {stem: next(iter(codes)) for stem, codes in word_to_codes.items() if len(codes) == 1}

    # 2. Full label phrase spans (longest first)
    low = text.lower()
    phrase_cands: list[tuple[int, str, int]] = []
    for code, label in sorted(legend.items()):
        words = _WORD_RE.findall(label.lower())
        if not words:
            continue
        pat = r"\b" + r"[\s/\-]+".join(re.escape(w) for w in words) + r"\b"
        phrase_cands.append((len(words), pat, code))
    phrase_cands.sort(key=lambda item: -item[0])
    for _, pat, code in phrase_cands:
        for m in re.finditer(pat, low):
            spans.append((m.start(), m.end(), code))

    # 3. Distinctive single-word stem spans
    for m in _WORD_RE.finditer(low):
        w = m.group(0)
        if len(w) < 4:
            continue
        stem = w[:-1] if len(w) > 4 and w.endswith("s") else w
        code = unique_stems.get(w) or unique_stems.get(stem)
        if code is not None:
            spans.append((m.start(), m.end(), code))

    # Deduplicate overlapping spans (prefer longer spans, then earlier start)
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    kept: list[tuple[int, int, int]] = []
    for s, e, c in spans:
        if any(ks <= s and e <= ke for ks, ke, _ in kept):
            continue
        if kept and s < kept[-1][1]:
            continue
        kept.append((s, e, c))
    return kept


def _match_transition_pair(text: str, legend: Mapping[int, str], max_digits: int,
                           transition_words: Sequence[str]) -> tuple[int, int] | None:
    """Detects directed class-to-class transitions across broad phrasings (`from X to Y`, `X turned into Y`,
    `X became Y`, `X replaced by Y`, `X converted/changed/shifted/moved/transitioned to Y`, `loss of X to Y`)."""
    spans = _find_legend_spans(text, legend, max_digits)
    if len(spans) < 2:
        return None
    trans_set = set(transition_words)
    all_toks = tokenize(text)
    for i in range(len(spans) - 1):
        s1, e1, c1 = spans[i]
        s2, e2, c2 = spans[i + 1]
        if c1 == c2 or s2 - e1 > 48:
            continue
        between = text[e1:s2]
        if any(ch in between for ch in ".?!;"):
            continue
        before = text[max(0, s1 - 36):s1]
        between_low = between.lower()
        between_toks = tokenize(between_low)
        before_toks = tokenize(before.lower())

        if _ARROW_RE.search(between):
            return (c1, c2)
        if _REPLACED_BY_RE.search(between_low):
            return (c1, c2)
        if _BECAME_RE.search(between_low):
            return (c1, c2)
        if _INTO_RE.search(between_low):
            return (c1, c2)
        if _FROM_BEFORE_RE.search(before) and _TO_RE.search(between_low):
            return (c1, c2)
        if _LOSS_BEFORE_RE.search(before) and _TO_RE.search(between_low):
            return (c1, c2)
        if _TO_RE.search(between_low):
            if _COMPARE_BEFORE_RE.search(before) and not (between_toks & trans_set):
                continue
            if between_low.strip() == "to":
                return (c1, c2)
            if (between_toks & trans_set) or (before_toks & trans_set) or (all_toks & trans_set):
                return (c1, c2)
            mv = _VERB_BEFORE_TO_RE.search(between_low)
            if mv is not None and mv.group(1) not in _NON_TRANS_VERBS:
                return (c1, c2)
    return None


def _find_water_code(context: str, legend: Mapping[int, str], water_words: Sequence[str],
                     max_digits: int) -> int | None:
    m = _WATER_CODE_RE.search(context)
    if m is not None:
        code = safe_int(m.group(1), max_digits)
        if code is not None and code in legend:
            return code
    wset = set(water_words)
    for code, label in sorted(legend.items()):
        if tokenize(label) & wset:
            return code
    return None


def _veg_class_sets(legend: Mapping[int, str], veg_words: Sequence[str], non_veg_words: Sequence[str],
                    crop_words: Sequence[str], water_words: Sequence[str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Separates natural/non-crop vegetation classes from cultivated/crop classes using configured word lists."""
    vset = set(veg_words)
    nvset = set(non_veg_words) | set(water_words)
    cset = set(crop_words)
    explicit_veg: list[int] = []
    other_veg: list[int] = []
    crop: list[int] = []
    for code, label in sorted(legend.items()):
        toks = tokenize(label)
        stems = stem_tokens(toks)
        if stems & nvset:
            continue
        if any(cw in w for w in stems for cw in cset):
            crop.append(code)
        elif any(vw in w for w in stems for vw in vset):
            explicit_veg.append(code)
        else:
            other_veg.append(code)
    non_crop = sorted(explicit_veg + other_veg) if explicit_veg else []
    return tuple(non_crop), tuple(crop)


def _known_dataset_vocab(dataset: ClassGridDataset, legend: Mapping[int, str]) -> frozenset[str]:
    """Tokens appearing in the supplied sources (legend, filenames, metadata, companion docs)."""
    vocab: set[str] = set()
    for lbl in legend.values():
        vocab.update(tokenize(lbl))
    for r in dataset.rasters:
        vocab.update(tokenize(r.source.original_file))
        for v in r.metadata.values():
            if len(v) <= 200:
                vocab.update(tokenize(v))
    for doc in dataset.meta_docs:
        vocab.update(tokenize(doc.source.original_file))
        for v in doc.data.values():
            if isinstance(v, str) and len(v) <= 200:
                vocab.update(tokenize(v))
    for doc in dataset.text_docs:
        vocab.update(tokenize(doc.source.original_file))
        for line in doc.lines[:200]:
            vocab.update(tokenize(line))
    return frozenset(vocab)


def _has_unknown_named_place(text: str, dataset: ClassGridDataset, legend: Mapping[int, str]) -> bool:
    """True when `text` names a capitalized place/region after a spatial preposition that exists in NO supplied source."""
    known = _known_dataset_vocab(dataset, legend)
    for m in _PLACE_PREP_RE.finditer(text):
        phrase = m.group(1).strip()
        raw_words = phrase.split()
        # Skip technical acronyms/codes containing >=2 uppercase letters in one word (e.g. GeoTIFF, WGS84, EPSG)
        if all(sum(1 for ch in rw if ch.isupper()) >= 2 or any(ch.isdigit() for ch in rw) for rw in raw_words):
            continue
        ptoks = tokenize(phrase)
        if not ptoks or ptoks <= _NON_PLACE_WORDS:
            continue
        if ptoks & known:
            continue
        return True
    return False


def _parse_years(text: str) -> tuple[int, ...]:
    out: list[int] = []
    for m in _YEAR_RE.finditer(text):
        y = safe_int(m.group(1), 4)
        if y is not None and 1900 <= y <= 2099 and y not in out:
            out.append(y)
    return tuple(out)


def _parse_nominal_m2(text: str) -> float | None:
    m = _NOMINAL_M2_RE.search(text)
    if m is None:
        return None
    try:
        val = float(m.group(1))
        return val if math.isfinite(val) and val > 0.0 else None
    except ValueError:
        return None


def extract_mentions(dataset: ClassGridDataset, part: str, full_question: str, context: str,
                     ans: AnsweringSettings) -> ParsedMentions:
    """Extracts boundaries, legend classes, years, rounding, and flags from `part`/`full_question` and `context`."""
    legend = _unified_legend(dataset.rasters)
    full_map, short_map = _boundary_name_index(dataset.boundaries, ans.classgrid_admin_prefixes)
    q_bounds, q_amb = _match_boundaries_in_text(part, full_map, short_map)
    if not q_bounds and not q_amb and part != full_question:
        q_bounds, q_amb = _match_boundaries_in_text(full_question, full_map, short_map)
    bounds = list(q_bounds)
    amb = q_amb
    unknown_place = False
    if dataset.boundaries and not q_bounds and not q_amb:
        unknown_place = _has_unknown_named_place(part, dataset, legend) or (
            part != full_question and _has_unknown_named_place(full_question, dataset, legend)
        )
    if not bounds and not amb and not unknown_place:
        c_bounds, c_amb = _match_boundaries_in_text(context, full_map, short_map)
        bounds = c_bounds
        amb = c_amb
    if not bounds and not amb and not unknown_place and len(dataset.boundaries) == 1:
        bounds = [dataset.boundaries[0]]

    # Prefer classes named inside interrogative sentences (`?`) over explanatory follow-up sentences.
    q_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", part) if s.strip().endswith("?")]
    part_classes: list[int] = []
    part_explicit: list[int] = []
    if q_sents:
        part_classes, part_explicit = _match_legend_classes(" ".join(q_sents), legend, ans.classgrid_max_int_digits)
    if not part_classes and not part_explicit:
        part_classes, part_explicit = _match_legend_classes(part, legend, ans.classgrid_max_int_digits)
    if not part_classes and not part_explicit and part != full_question:
        part_classes, part_explicit = _match_legend_classes(full_question, legend, ans.classgrid_max_int_digits)

    trans_pair = _match_transition_pair(part, legend, ans.classgrid_max_int_digits, ans.classgrid_transition_words)
    if trans_pair is None and part != full_question:
        trans_pair = _match_transition_pair(full_question, legend, ans.classgrid_max_int_digits,
                                            ans.classgrid_transition_words)

    water_code = _find_water_code(context, legend, ans.classgrid_water_words, ans.classgrid_max_int_digits)
    toks = tokenize(part)
    stoks = stem_tokens(toks)
    q_toks = tokenize(full_question)
    q_stoks = stem_tokens(q_toks)
    excl_set = set(ans.classgrid_exclude_words)
    incl_set = set(ans.classgrid_include_words)
    water_set = set(ans.classgrid_water_words)

    water_mode = "include"
    mentions_water = bool(stoks & water_set or q_stoks & water_set) or (
        water_code is not None and water_code in part_classes
    )
    if mentions_water:
        has_excl = bool(q_stoks & excl_set)
        has_incl = bool(q_stoks & incl_set)
        if has_excl and has_incl:
            water_mode = "both"
        elif has_excl:
            water_mode = "exclude"
    # Do not count water as a target class when the question only mentions water as a denominator rule.
    if water_code is not None and water_code in part_classes and len(part_classes) > 1 and (q_stoks & (excl_set | incl_set)):
        part_classes = [c for c in part_classes if c != water_code]

    non_crop_veg, crop_veg = _veg_class_sets(
        legend, ans.classgrid_veg_words, ans.classgrid_non_veg_words,
        ans.classgrid_crop_class_words, ans.classgrid_water_words,
    )
    broad_cues = set(ans.classgrid_broad_veg_words)
    exact_broad_class = any(_norm_phrase(lbl) in broad_cues for lbl in legend.values())
    only_crop_matched = bool(part_classes) and set(part_classes) <= set(crop_veg)
    broad_veg = (
        bool(non_crop_veg)
        and (not exact_broad_class)
        and bool(q_stoks & broad_cues)
        and (not part_classes or only_crop_matched)
    )

    allow_all_rank = (
        (not unknown_place)
        and len(dataset.boundaries) >= 2
        and not bounds
        and not amb
        and bool(stoks & {"rank", "order", "highest", "lowest", "most", "least"})
    )
    unresolved_boundary = unknown_place or (len(dataset.boundaries) >= 2 and not bounds and not amb and not allow_all_rank)

    area_dec, share_dec = _parse_decimals(full_question, context)
    nominal_m2 = _parse_nominal_m2(part) or _parse_nominal_m2(full_question)
    grid_ov = None
    m_grid = _GRID_IN_Q_RE.search(full_question)
    if m_grid is not None and m_grid.group(1) == m_grid.group(2):
        step = safe_int(m_grid.group(1), 2)
        if step is not None and 1 <= step <= 90:
            grid_ov = step

    return ParsedMentions(
        boundaries=tuple(bounds),
        boundaries_from_question=tuple(q_bounds),
        ambiguous_boundary=amb,
        unresolved_boundary=unresolved_boundary,
        class_codes=tuple(part_classes),
        explicit_codes=tuple(part_explicit),
        transition_pair=trans_pair,
        broad_veg_query=broad_veg,
        veg_non_crop_codes=non_crop_veg,
        veg_crop_codes=crop_veg,
        water_code=water_code,
        water_mode=water_mode,
        years_question=_parse_years(full_question),
        years_context=_parse_years(context),
        area_decimals=area_dec,
        share_decimals=share_dec,
        nominal_cell_m2=nominal_m2,
        grid_step_override=grid_ov,
        tokens=toks,
        stemmed_tokens=stoks,
    )


def is_alignment_query(mentions: ParsedMentions, ans: AnsweringSettings) -> bool:
    """True when a multi-edition question asks about grid alignment, resampling, reprojection, or grid compatibility."""
    if mentions.transition_pair is not None:
        return False
    stoks = mentions.stemmed_tokens
    if "tile" in stoks or mentions.grid_step_override is not None:
        return False
    if stoks & (set(ans.classgrid_share_words) | set(ans.classgrid_area_words)):
        return False
    if (stoks & {"many", "count", "number", "total"}) and (stoks & {"change", "changed", "different"}):
        return False
    if stoks & set(ans.classgrid_align_words):
        return True
    if "grid" in stoks and bool(stoks & set(ans.classgrid_grid_compat_words)):
        return True
    return False


def is_gain_loss_query(mentions: ParsedMentions, ans: AnsweringSettings) -> bool:
    """True when a question asks to separate gross gains/additions from gross losses/removals (or vs net change)."""
    stoks = mentions.stemmed_tokens
    has_gain = bool(stoks & set(ans.classgrid_gain_words))
    has_loss = bool(stoks & set(ans.classgrid_loss_words)) or ("no" in stoks and "longer" in stoks)
    if has_gain and has_loss:
        return True
    if "net" in stoks and (has_gain or has_loss):
        return True
    return False


def select_rasters_for_boundary(dataset: ClassGridDataset, boundary: BoundaryFeature | None,
                                mentions: ParsedMentions) -> list[RasterLayer]:
    """Selects rasters overlapping `boundary` (or all rasters if no boundary), ordered by reference year."""
    pool = dataset.overlapping_rasters(boundary) if boundary is not None else list(dataset.rasters)
    if not pool:
        return []
    pool.sort(key=lambda r: (r.reference_year is None, r.reference_year or 0, r.source.original_file))
    return pool


def select_single_raster(dataset: ClassGridDataset, boundary: BoundaryFeature | None,
                         mentions: ParsedMentions) -> RasterLayer | None:
    """Picks one raster edition for `boundary` matching the question/context year, else the latest edition."""
    pool = select_rasters_for_boundary(dataset, boundary, mentions)
    if not pool:
        return None
    if len(pool) == 1:
        return pool[0]
    for years in (mentions.years_question, mentions.years_context):
        matched = [r for r in pool if r.reference_year in years]
        if len(matched) == 1:
            return matched[0]
    # Default to the most recent reference edition.
    return pool[-1]


def select_edition_pair(dataset: ClassGridDataset, boundary: BoundaryFeature | None,
                        mentions: ParsedMentions) -> tuple[RasterLayer, RasterLayer] | None:
    """Picks `(older, newer)` raster editions for the same area when two temporal editions exist."""
    pool = select_rasters_for_boundary(dataset, boundary, mentions)
    if len(pool) < 2:
        return None
    for years in (mentions.years_question, mentions.years_context):
        if len(years) >= 2:
            matched = [r for r in pool if r.reference_year in years]
            if len(matched) == 2:
                return matched[0], matched[1]
    return pool[0], pool[-1]
