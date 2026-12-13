"""Parameter and entity extraction for the elevation family.

Follows the separation rule:
- Question text alone determines kinds and requested entities.
- Context supplies parameters (unit conversions, rounding decimals, thresholds, budgets, pair sizes).
All regexes are linear-time (no nested quantifiers) and all numeric parsing is length-bounded.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.elevation.load import ElevationPacket, ZoneFeature, safe_decimal, safe_float, safe_int

_WORD_RE = re.compile(r"[a-z0-9]+")
_DECIMALS_WORD_MAP = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_DECIMALS_RE = re.compile(
    r"\b(?:to|round(?:ed)?\s+to)\s+(zero|one|two|three|four|five|six|\d{1,2})\s+decimal(?:s|\s+places?)?\b",
    re.IGNORECASE,
)
_FRAC_UNIT_RE = re.compile(
    r"\b(\d{1,9})\s*/\s*(\d{1,9})\s*(?:metres?|meters?|m)\b",
    re.IGNORECASE,
)
_THRESHOLD_RE = re.compile(
    r"(?:>=|≥|at\s+least|at\s+or\s+above|above\s+or\s+equal\s+to|greater\s+than\s+or\s+equal\s+to|"
    r"not\s+less\s+than|no\s+less\s+than)\s*"
    r"(\d{1,6}(?:\.\d{1,4})?)\s*(m\b|metres?\b|meters?\b|ft\b|us\s+survey\s+[a-z]{3,6}\b)?|"
    r"(?:above|exceeding)\s+(\d{1,6}(?:\.\d{1,4})?)\s*(m\b|metres?\b|meters?\b|ft\b)|"
    r"(\d{1,6}(?:\.\d{1,4})?)\s*(m\b|metres?\b|meters?\b|ft\b)\s+or\s+(?:higher|taller|greater|more)\b",
    re.IGNORECASE,
)
_PRECISION_RE = re.compile(
    r"\b(0\.\d{1,4})(?:[\s\-]+[a-z]{1,10})?\s+precision\b",
    re.IGNORECASE,
)
_BUDGET_RE = re.compile(
    r"\bbudget\s*[:=]?\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,4})?|\d{1,12}(?:\.\d{1,4})?)\b",
    re.IGNORECASE,
)
_CLASS_CODE_RE = re.compile(
    r"\b(?:class|classification|code|labelled|labeled)[\s\-]+(\d{1,3})\b",
    re.IGNORECASE,
)
_WHICH_CLASS_RE = re.compile(
    r"\b(?:which|what)\s+(?:class|classification|code)\b",
    re.IGNORECASE,
)
_ZONE_SUFFIXES = (" study", " area", " zone", " site", " block", " sector")


def tokenize(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


@dataclass(frozen=True)
class QuestionParams:
    """Parameters extracted from Question + Context."""
    decimals: int
    exact_requested: bool
    want_hectares: bool
    want_metres: bool
    unit_to_metres: Fraction | None
    threshold: float | None
    threshold_unit: str
    precision: float | None
    adm_range: tuple[float, float] | None
    budget: Decimal | None
    zones_in_question: tuple[ZoneFeature, ...]


def extract_decimals(question_text: str, context_text: str, default: int) -> int:
    """Question explicit rounding overrides Context rounding, which overrides default."""
    for src in (question_text, context_text):
        m = _DECIMALS_RE.search(src)
        if m:
            tok = m.group(1).lower()
            if tok in _DECIMALS_WORD_MAP:
                return _DECIMALS_WORD_MAP[tok]
            val = safe_int(tok)
            if val is not None and 0 <= val <= 8:
                return val
    return default


def extract_unit_conversion(context_text: str) -> Fraction | None:
    """Extract an exact rational metre conversion factor (e.g. a/b metre) from Context."""
    m = _FRAC_UNIT_RE.search(context_text)
    if not m:
        return None
    num, den = safe_int(m.group(1)), safe_int(m.group(2))
    if num and den and num > 0 and den > 0:
        return Fraction(num, den)
    return None


def extract_threshold(question_text: str, context_text: str) -> tuple[float | None, str]:
    for src in (question_text, context_text):
        m = _THRESHOLD_RE.search(src)
        if m:
            raw_val = m.group(1) or m.group(3) or m.group(5)
            raw_unit = m.group(2) or m.group(4) or m.group(6) or ""
            if raw_val is not None:
                val = safe_float(raw_val)
                if val is not None:
                    return val, raw_unit.strip().lower()
    return None, ""


def extract_precision(question_text: str, context_text: str) -> float | None:
    for src in (question_text, context_text):
        m = _PRECISION_RE.search(src)
        if m:
            val = safe_float(m.group(1))
            if val is not None and val > 0:
                return val
    return None


def extract_budget(question_text: str, context_text: str) -> Decimal | None:
    for src in (context_text, question_text):
        m = _BUDGET_RE.search(src)
        if m:
            dec = safe_decimal(m.group(1))
            if dec is not None and dec > 0:
                return dec
    return None


def _zone_aliases(zone: ZoneFeature) -> list[str]:
    """Generate normalized full name and suffix-stripped stem for matching zone references in Question."""
    low = zone.name.strip().lower()
    aliases = [low]
    for suf in _ZONE_SUFFIXES:
        if low.endswith(suf) and len(low) - len(suf) >= 4:
            aliases.append(low[:-len(suf)].strip())
    if zone.feature_id and len(zone.feature_id) >= 8:
        aliases.append(zone.feature_id.lower())
    return aliases


def match_zones(text: str, zones: Sequence[ZoneFeature]) -> tuple[ZoneFeature, ...]:
    """Find zones referenced in `text`, in the order they appear in `text` (longest match wins per position)."""
    if not zones or not text:
        return ()
    low = text.lower()
    hits: list[tuple[int, int, ZoneFeature]] = []
    for z in zones:
        best_pos: int | None = None
        best_len = 0
        for alias in _zone_aliases(z):
            if not alias:
                continue
            pat = re.compile(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])")
            m = pat.search(low)
            if m and (best_pos is None or m.start() < best_pos or (m.start() == best_pos and len(alias) > best_len)):
                best_pos = m.start()
                best_len = len(alias)
        if best_pos is not None:
            hits.append((best_pos, -best_len, z))
    hits.sort(key=lambda item: (item[0], item[1]))
    seen: set[str] = set()
    out: list[ZoneFeature] = []
    for _, _, z in hits:
        if z.name not in seen:
            seen.add(z.name)
            out.append(z)
    return tuple(out)


def requires_laz_points(question_text: str, packet: ElevationPacket, asettings: AnsweringSettings) -> bool:
    """Return True when the question requires decompressing `.laz` point records (which cannot be read)."""
    if packet.cloud is None or not packet.cloud.cloud.header.compressed:
        return False
    low = question_text.lower()
    tokens = tokenize(question_text)
    grid_words = set(asettings.elevation_grid_words)
    class_words = set(asettings.elevation_point_class_words)
    last_words = set(asettings.elevation_last_return_words)

    # 1. Last-return counts require per-point number_of_returns (not in LAS header).
    if (tokens & last_words) and ("return" in tokens or "returns" in tokens):
        return True

    # 2. Point-level classification/flag queries (unless explicitly asking about raster/grid cells).
    has_grid_subject = bool(tokens & grid_words)
    has_class_code = bool(_CLASS_CODE_RE.search(low))
    has_which_class = bool(_WHICH_CLASS_RE.search(low))
    has_withheld_or_noise = bool(tokens & {"withheld", "noise"})

    if has_which_class and not has_grid_subject:
        return True
    if has_withheld_or_noise and not has_grid_subject:
        return True
    if has_class_code:
        # Distinguish derived raster cell queries from point-cloud record filtering by class code.
        if "point" in tokens or "points" in tokens or "record" in tokens or "records" in tokens or "return" in tokens or "returns" in tokens:
            # Allow raster/cell queries that mention grid cells without asking for point records.
            if not ("cell" in tokens or "cells" in tokens or ("grid" in tokens and "point" not in tokens and "records" not in tokens)):
                return True
        elif not has_grid_subject:
            return True

    # 3. Spatial point-record selection inside a polygon/zone requires point X/Y/Z records.
    if packet.zones and match_zones(question_text, packet.zones):
        if ("point" in tokens or "points" in tokens) and ("record" in tokens or "records" in tokens or "z" in tokens):
            return True
        if (tokens & class_words) and ("record" in tokens or "records" in tokens):
            return True

    return False


def extract_params(
    question_text: str,
    context_text: str,
    packet: ElevationPacket,
    asettings: AnsweringSettings,
) -> QuestionParams:
    tokens = tokenize(question_text)
    decimals = extract_decimals(question_text, context_text, asettings.elevation_default_decimals)
    exact_req = bool(tokens & set(asettings.elevation_exact_words))
    want_ha = "hectare" in tokens or "hectares" in tokens
    want_m = any(w in tokens for w in ("metre", "metres", "meter", "meters"))
    conv = extract_unit_conversion(context_text)
    thr, thr_unit = extract_threshold(question_text, context_text)
    prec = extract_precision(question_text, context_text)
    budget = extract_budget(question_text, context_text)
    zones_q = match_zones(question_text, packet.zones)
    return QuestionParams(
        decimals=decimals,
        exact_requested=exact_req,
        want_hectares=want_ha,
        want_metres=want_m,
        unit_to_metres=conv,
        threshold=thr,
        threshold_unit=thr_unit,
        precision=prec,
        adm_range=packet.admissible_range,
        budget=budget,
        zones_in_question=zones_q,
    )
