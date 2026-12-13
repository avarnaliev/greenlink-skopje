"""Entity and parameter extraction from Question and Context for paged CityJSON catalogs.

Kinds are NEVER decided from Context (only from Question). Context supplies
parameters: anchored building ID, requested LoD, rounding precision, surface
attribute filter ranges, and PV coverage/rating parameters.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from genai_skopje.pagedcat.load import Catalog, safe_float, safe_int

_LOD_RE = re.compile(r"\blod\s*(\d{1,4}(?:\.\d{1,4})?)\b", re.IGNORECASE)
_PCT_RE = re.compile(r"(?<!\d)(\d{1,6}(?:\.\d{1,6})?)\s*%")
_WP_RE = re.compile(
    r"(?<!\d)(\d{1,8}(?:\.\d{1,6})?)\s*(k?wp)\s*/\s*(?:m²|m2|sq\s*m|square\s*met(?:re|er))",
    re.IGNORECASE,
)
_DEC_STEP_RE = re.compile(r"\b0\.(\d{1,6})\b")
_DEC_WORD_RE = re.compile(r"\b(one|two|three|four|1|2|3|4)\s+decimal(?:s|\s+places?)?\b", re.IGNORECASE)
_MONTH_YEAR_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{4})\b",
    re.IGNORECASE,
)
_ISO_YM_RE = re.compile(r"\b(\d{4})-(\d{2})(?:-\d{2})?\b")
_WORD_RE = re.compile(r"[^\W_]+")
_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4}
_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


@dataclass(frozen=True)
class RangeFilter:
    """Inclusive numeric filter on a semantic RoofSurface attribute read from Context."""
    field: str
    low: float
    high: float


@dataclass(frozen=True)
class Params:
    """Parameters extracted from Question and Context (never used to choose kinds directly)."""
    building_ids: tuple[str, ...]
    part_building_ids: tuple[str, ...]
    lods: tuple[str, ...]
    part_lods: tuple[str, ...]
    area_decimals: int
    volume_decimals: int
    pct_decimals: int
    capacity_decimals: int
    surface_filters: tuple[RangeFilter, ...]
    coverage_ratio: float | None
    wp_per_m2: float | None
    year_month: tuple[int, int] | None


def base_tokens(text: str) -> set[str]:
    """Lower-case word tokens with simple trailing plural -s trimmed for words > 4 chars."""
    out: set[str] = set()
    for word in _WORD_RE.findall(text.lower()):
        out.add(word)
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            out.add(word[:-1])
    return out


def has_cue(text: str, cues: Sequence[str], *, tokens: set[str] | None = None,
            lowered: str | None = None) -> bool:
    """Whether `text` contains any cue word (single-word base match or whole-phrase word-boundary match)."""
    if not cues or not text:
        return False
    low = text.lower() if lowered is None else lowered
    toks = base_tokens(low) if tokens is None else tokens
    for cue in cues:
        c = cue.strip().lower()
        if not c:
            continue
        if " " not in c and "-" not in c and "/" not in c:
            if c in toks:
                return True
        else:
            if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", low) is not None:
                return True
    return False


def find_building_ids(catalog: Catalog, text: str) -> tuple[str, ...]:
    """Match CityObject Building IDs by exact full ID or unique suffix segment (length >= 6)."""
    if not text:
        return ()
    lowered = text.lower()
    found: list[tuple[int, str]] = []
    seen: set[str] = set()

    # Exact full IDs first
    for bld in catalog.buildings:
        bid = bld.building_id
        pos = lowered.find(bid.lower())
        if pos >= 0:
            found.append((pos, bid))
            seen.add(bid)

    # Unique final dot/slash/colon/hyphen-separated segment (e.g. local numeric code)
    suffix_map: dict[str, list[str]] = {}
    for bld in catalog.buildings:
        bid = bld.building_id
        parts = re.split(r"[./:_ -]+", bid)
        tail = parts[-1] if parts else ""
        if len(tail) >= 6:
            suffix_map.setdefault(tail.lower(), []).append(bid)

    for tail, bids in suffix_map.items():
        if len(bids) != 1 or bids[0] in seen:
            continue
        match = re.search(rf"(?<!\w){re.escape(tail)}(?!\w)", lowered)
        if match is not None:
            found.append((match.start(), bids[0]))
            seen.add(bids[0])

    found.sort(key=lambda item: item[0])
    return tuple(bid for _, bid in found)


def extract_lods(text: str) -> tuple[str, ...]:
    """Extract LoD identifiers (e.g. '2.2', '1.2') in order of appearance."""
    seen: list[str] = []
    for m in _LOD_RE.finditer(text):
        val = m.group(1)
        if val not in seen:
            seen.append(val)
    return tuple(seen)


def _decimals_near(text: str, keywords: Sequence[str], default: int) -> int:
    """Find decimal precision specified in Context (e.g. '0.1 m²', '0.1 percentage point', 'two decimals')."""
    lowered = text.lower()
    # Look for "to 0.1 <unit>" clauses first
    for kw in keywords:
        idx = lowered.find(kw)
        while idx >= 0:
            window = lowered[max(0, idx - 32):idx + len(kw) + 32]
            m_step = _DEC_STEP_RE.search(window)
            if m_step is not None:
                return len(m_step.group(1))
            m_word = _DEC_WORD_RE.search(window)
            if m_word is not None:
                raw = m_word.group(1)
                return _NUM_WORDS.get(raw, safe_int(raw) or default)
            idx = lowered.find(kw, idx + len(kw))
    # Fallback: general "to two decimals" / "to 2 decimal places" anywhere in Context
    m_gen = _DEC_WORD_RE.search(lowered)
    if m_gen is not None:
        raw = m_gen.group(1)
        return _NUM_WORDS.get(raw, safe_int(raw) or default)
    return default


def _extract_surface_filters(catalog: Catalog, text: str) -> tuple[RangeFilter, ...]:
    """Dynamically find '<surface_attr> <lo>–<hi>' range filters for numeric keys present on RoofSurface semantics."""
    keys: set[str] = set()
    for bld in catalog.buildings:
        for geom in bld.geometries:
            for surf in geom.surfaces:
                if surf.get("type") != "RoofSurface":
                    continue
                for k, v in surf.items():
                    if k != "type" and safe_float(v) is not None:
                        keys.add(k)
    if not keys or not text:
        return ()

    filters: list[RangeFilter] = []
    for key in sorted(keys):
        pat = re.compile(
            rf"(?<!\w){re.escape(key)}(?!\w)[^0-9\n]{{0,24}}"
            rf"(-?\d{{1,8}}(?:\.\d{{1,6}})?)\s*(?:°|deg(?:rees?)?)?\s*(?:–|—|-|to)\s*"
            rf"(-?\d{{1,8}}(?:\.\d{{1,6}})?)",
            re.IGNORECASE,
        )
        m = pat.search(text)
        if m is not None:
            lo = safe_float(m.group(1))
            hi = safe_float(m.group(2))
            if lo is not None and hi is not None:
                filters.append(RangeFilter(key, min(lo, hi), max(lo, hi)))
    return tuple(filters)


def _extract_pv_params(text: str) -> tuple[float | None, float | None]:
    """Extract panel coverage ratio (0..1) and panel rating (Wp/m²) from Context/Question."""
    coverage: float | None = None
    wp: float | None = None
    for m in _PCT_RE.finditer(text):
        val = safe_float(m.group(1))
        if val is not None and 0.0 < val <= 100.0:
            coverage = val / 100.0
            break
    m_wp = _WP_RE.search(text)
    if m_wp is not None:
        val = safe_float(m_wp.group(1))
        unit = m_wp.group(2).lower()
        if val is not None and val > 0:
            wp = val * 1000.0 if unit == "kwp" else val
    return coverage, wp


def _extract_year_month(text: str) -> tuple[int, int] | None:
    m = _MONTH_YEAR_RE.search(text)
    if m is not None:
        month = _MONTHS.get(m.group(1).lower())
        year = safe_int(m.group(2))
        if month is not None and year is not None:
            return (year, month)
    m2 = _ISO_YM_RE.search(text)
    if m2 is not None:
        year = safe_int(m2.group(1))
        month = safe_int(m2.group(2))
        if year is not None and month is not None and 1 <= month <= 12:
            return (year, month)
    return None


def extract_params(catalog: Catalog, question_text: str, context: str, part: str,
                   default_decimals: int) -> Params:
    """Combine Question/part entities with Context parameters."""
    part_bids = find_building_ids(catalog, part)
    q_bids = find_building_ids(catalog, question_text)
    c_bids = find_building_ids(catalog, context)
    all_bids = tuple(dict.fromkeys([*part_bids, *q_bids, *c_bids]))

    part_lods = extract_lods(part)
    q_lods = extract_lods(question_text)
    c_lods = extract_lods(context)
    all_lods = tuple(dict.fromkeys([*part_lods, *q_lods, *c_lods]))

    area_dec = _decimals_near(context, ("area", "m²", "m2"), default_decimals)
    vol_dec = _decimals_near(context, ("volume", "m³", "m3"), default_decimals)
    pct_dec = _decimals_near(context, ("percentage", "percent", "%"), default_decimals)
    cap_dec = _decimals_near(context, ("capacity", "kwp", "nameplate"), default_decimals)

    combined = f"{part}\n{context}"
    filters = _extract_surface_filters(catalog, combined)
    coverage, wp = _extract_pv_params(combined)
    ym = _extract_year_month(part) or _extract_year_month(question_text)

    return Params(
        building_ids=all_bids,
        part_building_ids=part_bids,
        lods=all_lods,
        part_lods=part_lods,
        area_decimals=area_dec,
        volume_decimals=vol_dec,
        pct_decimals=pct_dec,
        capacity_decimals=cap_dec,
        surface_filters=filters,
        coverage_ratio=coverage,
        wp_per_m2=wp,
        year_month=ym,
    )
