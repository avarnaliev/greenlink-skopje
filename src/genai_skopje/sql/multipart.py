"""Deterministic multi-part question decomposition, Context convention parsing & application,
per-part answer composition with per-part provenance, and per-part budget allocation (Round 009).

Stdlib-only, zero extra LLM calls, zero dataset/source/question-specific word lists:
1. `decompose_question`: splits multi-part analytical questions into ordered `QuestionPart` items
   (kind: `number|name|date|yes_no|text`, target unit, `is_reason` flag).
2. `extract_context_conventions`: parses rounding/decimals, target unit, date range & timezone,
   edition/sheet preference, and count mode (`distinct` vs `records`) from Context.
3. `apply_conventions_to_sql_result` / `convert_numeric_unit` / `format_convention_number`:
   applies exact unit conversion and `Decimal` rounding directly in Python code on SQL results.
4. `compose_multipart_answer`: composes all requested parts in order with per-part provenance,
   normalizes Yes/No answers to start with `Yes.`/`No.` followed by their reason, and explicitly
   states any unanswerable or omitted part (never silently dropping a part).
5. `allocate_part_budgets`: divides remaining call/token budgets deterministically across parts
   within challenge caps.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, InvalidOperation

from genai_skopje.sql.engine import ProvenanceItem, SqlResult, fold_latin_accents

_ENUM_SPLIT_RE = re.compile(r"(?:^|\s)(?:\(?([1-9])\)|([1-9])\.)\s+")
_YES_NO_REASON_RE = re.compile(
    r"(?:,?\s+(?:and|и)\s+)((?:explain\s+)?(?:why|give\s+(?:the\s+)?reason|justify|state\s+(?:the\s+)?reason"
    r"|зошто|објасни(?:\s+зошто)?|со\s+причина|наведи\s+причина)\b.*)",
    re.IGNORECASE,
)
_CONJ_SPLIT_RE = re.compile(
    r"(?:,\s*(?:and\s+also|and|as\s+well\s+as|plus|и|како\s+и|а\s+исто\s+така|плус)"
    r"|\s+(?:and|as\s+well\s+as|plus|и|како\s+и|а\s+исто\s+така|плус))\s+",
    re.IGNORECASE,
)
_RHS_CLAUSE_START_RE = re.compile(
    r"^(?:what|which|who|when|where|why|how|whether"
    r"|compare|rank|identify|state|list|name|calculate|compute|explain|verify|confirm|determine|justify"
    r"|give|show|find|report"
    r"|колку|кој|која|кое|кои|што|каде|кога|зошто|дали|спореди|наведи|пресметај|објасни|потврди)\b",
    re.IGNORECASE,
)
_RHS_AUX_Q_RE = re.compile(
    r"^(?:(?:does|do|did)(?!\s+not\b|n't\b)|is|are|was|were|has|have|can|should)\b",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[?;])\s+|(?<=\.)\s+(?=[A-ZА-ШЃЌЉЊЏЅ])")
_OUTPUT_REQUEST_START_RE = re.compile(
    r"^(?:(?:please|also|then|finally|ве\s+молам)\s+)?"
    r"(?:give|state|report|list|name|identify|explain|compare|rank|calculate|compute|estimate"
    r"|summari[sz]e|verify|confirm|determine|justify|show|find|describe|count|add\s+up"
    r"|наведи|пресметај|објасни|спореди|потврди|дај|прикажи|опиши)\b",
    re.IGNORECASE,
)
_INTERROGATIVE_START_RE = re.compile(
    r"^(?:what|which|who|when|where|why|how|whether|is|are|was|were|has|have|can|should|will|would"
    r"|(?:do|does|did)(?!\s+not\b|n't\b)|колку|кој|која|кое|кои|што|каде|кога|зошто|дали)\b",
    re.IGNORECASE,
)
_CONSTRAINT_START_RE = re.compile(
    r"^(?:use|take|assume|assuming|consider|note|do\s+not|don't|never|filter|exclude|leave\s+out"
    r"|read|include|keep|match|round|користи|земи)\b",
    re.IGNORECASE,
)
_ELAB_IMPERATIVE_REF_RE = re.compile(
    r"\b(?:both|each|them|its|that|those|the\s+difference|двете|секој\w*|нив)\b",
    re.IGNORECASE,
)
_ELAB_INTERROGATIVE_RE = re.compile(
    r"^(?:what\s+(?:is|was)\s+(?:that|its|the\s+(?:area|share|total|average|value|count|amount|number|percentage|length|distance))\b"
    r"|what\s+share\b.*\b(?:is\s+that|that)\b"
    r"|how\s+much\b\??$"
    r"|how\s+many\s+\w+\s+(?:were|are)\s+\w+\s+in\s+that\b"
    r"|with\s+how\s+many\b)",
    re.IGNORECASE,
)
_YES_NO_RE = re.compile(
    r"^(?:is|are|was|were|has|have|can|should|will|would|дали|(?:do|does|did)(?!\s+not\b|n't\b))\b"
    r"|\b(?:whether|true\s+or\s+false|does\s+the\s+claim\s+hold|holds\s+true)\b",
    re.IGNORECASE,
)
_REASON_RE = re.compile(
    r"^(?:explain\s+)?(?:why|reason|give\s+(?:the\s+)?reason|justify|state\s+(?:the\s+)?reason"
    r"|зошто|причина|со\s+причина|објасни)\b",
    re.IGNORECASE,
)
_DATE_RE = re.compile(
    r"\b(?:when|which\s+date|what\s+date|which\s+year|what\s+year|earliest\s+date|latest\s+date|date\s+of"
    r"|кога|датум|која\s+година)\b",
    re.IGNORECASE,
)
_NUM_LEAD_RE = re.compile(
    r"^(?:how\s+many|how\s+much|calculate|compute|what\s+is\s+the\s+(?:total|sum|count|average|mean|median"
    r"|percentage|share|ratio|difference|change|area|length|distance|value|number)|колку|пресметај)\b",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"\b(?:which|who|name\s+the|identify\s+the|list\s+the|largest|smallest|highest|lowest|most|least"
    r"|top\s+\d+|кој|која|кое|кои|најголем\w*|најмал\w*)\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(
    r"\b(?:how\s+many|how\s+much|total|sum|count|average|median|percentage|percent|share|ratio|rate"
    r"|(?:arithmetic|geometric|weighted|overall|daily|monthly|annual|the)\s+mean"
    r"|mean\s+(?:of|value|values|area|length|distance|duration|time|power|energy|speed|cost|price|score|count|number|size|diameter|height|temperature|rate)"
    r"|difference|change|area|length|distance|cost|value|number|headway|volume|capacity"
    r"|колку|вкупно|просек|разлика\w*|процент\w*|удел\w*|површина\w*|должина\w*|број\w*)\b",
    re.IGNORECASE,
)
_UNIT_ALT = (
    r"km²|km2|m²|m2|ha|hectares?|хектари|square\s+kilomet(?:re|er)s?|square\s+met(?:re|er)s?"
    r"|kilomet(?:re|er)s?|met(?:re|er)s?|km|m|cm|mm|miles?|mi"
    r"|TWh|GWh|MWh|kWh|Wh|Mt|kt|tonnes?|tons?|kg|t"
    r"|minutes?|mins?|min|hours?|hrs?|h|seconds?|secs?|s|days?"
    r"|percent(?:age|s)?|проценти|%|EUR|USD|GBP|MKD"
)
_COUNT_UNIT_ALT = (
    r"minutes?|mins?|hours?|hrs?|seconds?|secs?|days?"
    r"|kilomet(?:re|er)s?|met(?:re|er)s?|miles?|hectares?|хектари"
    r"|square\s+kilomet(?:re|er)s?|square\s+met(?:re|er)s?"
    r"|tonnes?|tons?|percentage\s+points?|percent(?:age)?|проценти"
)
_UNIT_EXPR_RE = re.compile(
    rf"(?:\b(?:in|as|into|во)\s+(?:the\s+)?|\()(?P<u>{_UNIT_ALT})(?![A-Za-z0-9_/-])"
    rf"|\b(?:how\s+many|колку)\s+(?P<u2>{_COUNT_UNIT_ALT})(?![A-Za-z0-9_/-])",
    re.IGNORECASE,
)
_UNIT_DIRECTIVE_RE = re.compile(
    rf"(?:\b(?:express|report|give|provide|state|output|convert|return|show|answer)\b[^.;\n]{{0,40}}?"
    rf"\b(?:in|as|into|to)\s+(?:the\s+)?(?:whole\s+)?(?P<u1>{_UNIT_ALT})(?![A-Za-z0-9_/-])"
    rf"|\b(?:report|give|express|show)\s+(?:the\s+)?(?P<u2>{_UNIT_ALT})(?![A-Za-z0-9_/-])(?=\s+(?:to|rounded|with)\b)"
    rf"|\b(?:изрази|прикажи|дај|наведи|претвори)\b[^.;\n]{{0,30}}?\bво\s+(?P<u3>{_UNIT_ALT})(?![A-Za-z0-9_/-]))",
    re.IGNORECASE,
)
_DECIMALS_RE = re.compile(
    r"(?:round(?:ed)?\s+(?:all\s+\w+\s+answers?\s+)?to\s+|to\s+|на\s+)(\d+)\s+(?:decimal\s+places?|decimals?|децимал\w*)"
    r"|\b(\d+)\s+decimal\s+places?\b",
    re.IGNORECASE,
)
_NEAREST_INT_RE = re.compile(r"\b(?:nearest\s+(?:integer|whole\s+number)|цел\s+број)\b", re.IGNORECASE)
_NEAREST_TENTH_RE = re.compile(r"\bnearest\s+tenth\b", re.IGNORECASE)
_NEAREST_HUNDREDTH_RE = re.compile(r"\bnearest\s+hundredth\b", re.IGNORECASE)
_DATE_RANGE_RE = re.compile(
    r"(?:\b(?:from|between|for\s+the\s+period|од|период(?:от)?)\s+)"
    r"(\d{4}-\d{2}-\d{2}|\d{4})\s+(?:to|and|through|until|до|[-–])\s+(\d{4}-\d{2}-\d{2}|\d{4})\b",
    re.IGNORECASE,
)
_TZ_RE = re.compile(
    r"\b(UTC(?:[+-]\d{1,2}(?::\d{2})?)?|GMT(?:[+-]\d{1,2})?|CEST|CET|EEST|EET|[A-Z][a-z]+/[A-Z][A-Za-z_]+)\b"
)
_EDITION_SHEET_RE = re.compile(
    r"(?:\b(?:use|from|користи(?:\s+го)?)\s+(?:the\s+)?(?:sheet|tab|лист(?:от)?|edition|издание)\s+"
    r"['\"\u201c\u201e]?([A-Za-z0-9_.\-]{2,40})['\"\u201d\u201f]?"
    r"|\b(?:edition|издание)\s+(\d{4}(?:[.\-]\d+)?)"
    r"|\b(\d{4})\s+edition\b)",
    re.IGNORECASE,
)
_COUNT_DISTINCT_RE = re.compile(
    r"\b(?:count\s+distinct|distinct\s+(?:entities|items|records|values|objects|rows)"
    r"|unique\s+(?:entities|items|objects)|различни)\b",
    re.IGNORECASE,
)
_COUNT_RECORDS_RE = re.compile(
    r"\b(?:count\s+(?:all\s+)?rows|all\s+records|including\s+duplicates|сите\s+записи|записи)\b",
    re.IGNORECASE,
)
_ID_OR_META_COL_RE = re.compile(
    r"(?:^_row$|^id$|_id$|^year$|_year$|^code$|_code$|^seq$|_seq$|^count$|_count$|^n$)",
    re.IGNORECASE,
)
_YES_PREFIX_RE = re.compile(r"^(?:yes|да|true)\b[\s,.:;-]*", re.IGNORECASE)
_NO_PREFIX_RE = re.compile(r"^(?:no|не|false)\b[\s,.:;-]*", re.IGNORECASE)
_STRICT_AUX_YN_RE = re.compile(
    r"^(?:is|are|was|were|has|have|had|can|could|should|will|would|дали|(?:do|does|did)(?!\s+not\b|n't\b))\b",
    re.IGNORECASE,
)
_STRICT_WH_START_RE = re.compile(
    r"^(?:what|which|who|whom|whose|where|when|why|how|колку|кој|која|кое|кои|што|каде|кога|зошто|чиј|чија|чие)\b",
    re.IGNORECASE,
)
_STRICT_WHETHER_LEAD_RE = re.compile(
    r"^(?:whether|дали|(?:(?:please|ве\s+молам)\s+)?"
    r"(?:state|indicate|confirm|verify|check|determine|say|tell(?:\s+us|\s+me)?|answer"
    r"|потврди|провери|утврди|наведи|кажи|одговори)\s+(?:whether|дали))\b",
    re.IGNORECASE,
)
_STRICT_REASON_WORD_RE = re.compile(
    r"\b(?:why|explain|justify|reasons?|зошто|објасни|причин[аи])\b",
    re.IGNORECASE,
)
_TRAILING_BOOL_TAG_RE = re.compile(
    r"(?:[,;:]?\s*(?:or\s+not|yes\s+or\s+no|или\s+не|да\s+или\s+не))\s*[?.!]*$",
    re.IGNORECASE,
)
_ALT_OR_RE = re.compile(r"\b(?:or|или)\b", re.IGNORECASE)

_UNIT_CANON: dict[str, str] = {
    "m2": "m²", "m²": "m²", "sqm": "m²", "square meter": "m²", "square meters": "m²",
    "square metre": "m²", "square metres": "m²",
    "ha": "ha", "hectare": "ha", "hectares": "ha", "хектари": "ha",
    "km2": "km²", "km²": "km²", "square kilometer": "km²", "square kilometers": "km²",
    "square kilometre": "km²", "square kilometres": "km²",
    "m": "m", "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "km": "km", "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "cm": "cm", "mm": "mm", "mi": "mi", "mile": "mi", "miles": "mi",
    "wh": "Wh", "kwh": "kWh", "mwh": "MWh", "gwh": "GWh", "twh": "TWh",
    "kg": "kg", "t": "t", "ton": "t", "tons": "t", "tonne": "t", "tonnes": "t", "kt": "kt", "mt": "Mt",
    "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "day": "days", "days": "days",
    "%": "%", "percent": "%", "percents": "%", "percentage": "%", "percentages": "%", "проценти": "%",
    "ratio": "ratio", "fraction": "ratio",
    "eur": "EUR", "usd": "USD", "gbp": "GBP", "mkd": "MKD",
}

# Exact dimension -> base-unit conversion multipliers (unit -> (dimension, factor_to_base)).
_UNIT_SCALES: dict[str, tuple[str, float]] = {
    "m²": ("area", 1.0), "ha": ("area", 10_000.0), "km²": ("area", 1_000_000.0),
    "mm": ("length", 0.001), "cm": ("length", 0.01), "m": ("length", 1.0),
    "km": ("length", 1_000.0), "mi": ("length", 1_609.344),
    "Wh": ("energy", 1.0), "kWh": ("energy", 1_000.0), "MWh": ("energy", 1_000_000.0),
    "GWh": ("energy", 1_000_000_000.0), "TWh": ("energy", 1_000_000_000_000.0),
    "kg": ("mass", 1.0), "t": ("mass", 1_000.0), "kt": ("mass", 1_000_000.0), "Mt": ("mass", 1_000_000_000.0),
    "s": ("time", 1.0), "min": ("time", 60.0), "h": ("time", 3_600.0), "days": ("time", 86_400.0),
    "ratio": ("prop", 1.0), "%": ("prop", 0.01),
}

_ROUNDING_MAP = {
    "half_up": ROUND_HALF_UP,
    "half_even": ROUND_HALF_EVEN,
    "floor": ROUND_FLOOR,
    "ceil": ROUND_CEILING,
}

_BUILTIN_COL_UNITS = {
    "geom_area_m2": "m²",
    "geom_length_m": "m",
}


@dataclass(frozen=True)
class QuestionPart:
    index: int
    text: str
    kind: str  # "number" | "name" | "date" | "yes_no" | "text"
    unit: str = ""
    is_reason: bool = False


@dataclass(frozen=True)
class ContextConventions:
    decimals: int | None = None
    rounding_mode: str = "half_up"
    unit: str = ""
    date_start: str = ""
    date_end: str = ""
    timezone: str = ""
    edition_or_sheet: str = ""
    count_mode: str = ""  # "" | "distinct" | "records"
    source_unit: str = ""
    excluded_values: tuple[str, ...] = ()

    def has_any(self) -> bool:
        return (
            self.decimals is not None
            or bool(self.unit)
            or bool(self.source_unit)
            or bool(self.date_start)
            or bool(self.timezone)
            or bool(self.edition_or_sheet)
            or bool(self.count_mode)
            or bool(self.excluded_values)
        )

    def format_summary(self) -> str:
        items: list[str] = []
        if self.decimals is not None:
            items.append(f"rounding={self.decimals} decimals ({self.rounding_mode})")
        if self.unit:
            items.append(f"unit={self.unit}")
        if self.source_unit and self.source_unit != self.unit:
            items.append(f"source_unit={self.source_unit}")
        if self.date_start and self.date_end:
            items.append(f"period={self.date_start}..{self.date_end}")
        if self.timezone:
            items.append(f"timezone={self.timezone}")
        if self.edition_or_sheet:
            items.append(f"edition/sheet={self.edition_or_sheet}")
        if self.count_mode:
            items.append(f"count_mode={self.count_mode}")
        if self.excluded_values:
            items.append(f"exclude={', '.join(self.excluded_values)}")
        return "; ".join(items)


def merge_conventions(primary: ContextConventions, secondary: ContextConventions) -> ContextConventions:
    """Merges two convention structures with `primary` (e.g. Context) taking precedence over `secondary` (documents)."""
    decimals = primary.decimals if primary.decimals is not None else secondary.decimals
    rounding_mode = primary.rounding_mode if primary.decimals is not None else secondary.rounding_mode
    excluded = tuple(dict.fromkeys((*primary.excluded_values, *secondary.excluded_values)))
    return ContextConventions(
        decimals=decimals,
        rounding_mode=rounding_mode,
        unit=primary.unit or secondary.unit,
        source_unit=primary.source_unit or secondary.source_unit,
        date_start=primary.date_start or secondary.date_start,
        date_end=primary.date_end or secondary.date_end,
        timezone=primary.timezone or secondary.timezone,
        edition_or_sheet=primary.edition_or_sheet or secondary.edition_or_sheet,
        count_mode=primary.count_mode or secondary.count_mode,
        excluded_values=excluded,
    )


@dataclass(frozen=True)
class PartAnswer:
    part_index: int
    status: str  # "answered" | "unanswerable"
    text: str
    reason: str = ""
    provenance: tuple[ProvenanceItem, ...] = ()


@dataclass(frozen=True)
class PartBudget:
    part_index: int
    calls: int
    tokens: int


def _has_cyrillic(text: str) -> bool:
    return any("\u0400" <= ch <= "\u052f" for ch in text)


def normalize_unit(raw: str) -> str:
    clean = " ".join(raw.strip().lower().split())
    if not clean:
        return ""
    return _UNIT_CANON.get(clean, raw.strip())


def _extract_unit(text: str) -> str:
    m = _UNIT_EXPR_RE.search(text)
    if m is None:
        return ""
    raw = m.group("u") or m.group("u2") or ""
    if raw.lower().startswith("percentage point"):
        return "%"
    return normalize_unit(raw)


def _extract_reporting_unit(text: str) -> str:
    m = _UNIT_DIRECTIVE_RE.search(text)
    if m is None:
        return ""
    return normalize_unit(m.group("u1") or m.group("u2") or m.group("u3") or "")


def extract_context_conventions(context: str) -> ContextConventions:
    """Deterministically parses rounding/decimals, target unit, period, timezone, edition/sheet, and count mode."""
    if not context or not context.strip():
        return ContextConventions()
    text = context.strip()

    decimals: int | None = None
    m_dec = _DECIMALS_RE.search(text)
    if m_dec is not None:
        decimals = int(m_dec.group(1) or m_dec.group(2))
    elif _NEAREST_INT_RE.search(text):
        decimals = 0
    elif _NEAREST_TENTH_RE.search(text):
        decimals = 1
    elif _NEAREST_HUNDREDTH_RE.search(text):
        decimals = 2

    rounding_mode = "half_up"
    low = text.lower()
    if re.search(r"banker'?s|half[\s-]+to[\s-]+even|half[\s-]+even", low):
        rounding_mode = "half_even"
    elif re.search(r"\bround\s+down\b|\bfloor\b|надолу", low):
        rounding_mode = "floor"
    elif re.search(r"\bround\s+up\b|\bceil(?:ing)?\b|нагоре", low):
        rounding_mode = "ceil"

    unit = _extract_reporting_unit(text)

    date_start, date_end = "", ""
    m_dr = _DATE_RANGE_RE.search(text)
    if m_dr is not None:
        date_start, date_end = m_dr.group(1), m_dr.group(2)

    m_tz = _TZ_RE.search(text)
    timezone = m_tz.group(1) if m_tz is not None else ""

    edition_or_sheet = ""
    m_ed = _EDITION_SHEET_RE.search(text)
    if m_ed is not None:
        edition_or_sheet = (m_ed.group(1) or m_ed.group(2) or m_ed.group(3) or "").strip()

    count_mode = ""
    if _COUNT_DISTINCT_RE.search(text):
        count_mode = "distinct"
    elif _COUNT_RECORDS_RE.search(text):
        count_mode = "records"

    return ContextConventions(
        decimals=decimals,
        rounding_mode=rounding_mode,
        unit=unit,
        date_start=date_start,
        date_end=date_end,
        timezone=timezone,
        edition_or_sheet=edition_or_sheet,
        count_mode=count_mode,
    )


def _is_request_clause(clause: str) -> bool:
    clean = clause.strip()
    if not clean:
        return False
    if clean.endswith("?"):
        return True
    if _CONSTRAINT_START_RE.match(clean):
        return False
    if _OUTPUT_REQUEST_START_RE.match(clean) or _INTERROGATIVE_START_RE.match(clean):
        return True
    if "," in clean:
        after_comma = clean.split(",", 1)[1].strip()
        if (
            after_comma
            and not _CONSTRAINT_START_RE.match(after_comma)
            and (_OUTPUT_REQUEST_START_RE.match(after_comma) or _INTERROGATIVE_START_RE.match(after_comma))
        ):
            return True
    return False


def _is_elaboration_tail(clause: str) -> bool:
    clean = clause.strip()
    if not clean:
        return False
    if len(clean) <= 95 and not clean.endswith("?") and _OUTPUT_REQUEST_START_RE.match(clean):
        if _ELAB_IMPERATIVE_REF_RE.search(clean):
            return True
    if len(clean) <= 85 and _ELAB_INTERROGATIVE_RE.match(clean):
        return True
    return False


def _split_clause_conjunctions(clause: str) -> list[str]:
    clean = clause.strip()
    if not clean:
        return []
    m_yn = _YES_NO_REASON_RE.search(clean)
    if m_yn is not None and _YES_NO_RE.search(clean[:m_yn.start()].strip()):
        head = clean[:m_yn.start()].strip(" ,;")
        tail = m_yn.group(1).strip(" ,;")
        if head and tail:
            return [head, tail]

    is_q = clean.endswith("?")
    out: list[str] = []
    start = 0
    for m in _CONJ_SPLIT_RE.finditer(clean):
        left = clean[start:m.start()].strip(" ,;")
        right = clean[m.end():].strip()
        if not left or not right:
            continue
        rhs_ok = bool(_RHS_CLAUSE_START_RE.match(right)) or (is_q and bool(_RHS_AUX_Q_RE.match(right)))
        if rhs_ok and not _is_elaboration_tail(right):
            out.append(left)
            start = m.end()
    rem = clean[start:].strip(" ,;")
    if rem:
        out.append(rem)
    return out


def _classify_part(clause: str, *, has_prior: bool, default_unit: str) -> tuple[str, str, bool]:
    is_reason = has_prior and _REASON_RE.match(clause) is not None
    if is_reason:
        return "text", "", True
    if _YES_NO_RE.search(clause):
        return "yes_no", _extract_unit(clause), False
    if _DATE_RE.search(clause):
        return "date", "", False
    if _NAME_RE.search(clause) and not _NUM_LEAD_RE.search(clause):
        return "name", "", False
    if _NUM_RE.search(clause):
        return "number", (_extract_unit(clause) or default_unit), False
    return "text", _extract_unit(clause), False


def decompose_question(
    question: str,
    context: str = "",
    *,
    max_parts: int = 4,
) -> tuple[QuestionPart, ...]:
    """Deterministically splits an analytical question into ordered requested parts (1..max_parts)."""
    clean_q = " ".join(question.strip().split())
    if not clean_q:
        return ()
    conv = extract_context_conventions(context)
    cap = max(1, max_parts)

    raw_clauses: list[str] = []
    enum_matches = list(_ENUM_SPLIT_RE.finditer(clean_q))
    if len(enum_matches) >= 2:
        for i, m in enumerate(enum_matches):
            end = enum_matches[i + 1].start() if i + 1 < len(enum_matches) else len(clean_q)
            seg = clean_q[m.end():end].strip()
            if seg:
                raw_clauses.append(seg)
    else:
        for sent in _SENT_SPLIT_RE.split(clean_q):
            s_clean = sent.strip()
            if not _is_request_clause(s_clean):
                continue
            if raw_clauses and _is_elaboration_tail(s_clean):
                raw_clauses[-1] = f"{raw_clauses[-1]} {s_clean}"
                continue
            sub_clauses = _split_clause_conjunctions(s_clean)
            if len(sub_clauses) >= 2 and all(_is_request_clause(sc) for sc in sub_clauses):
                raw_clauses.extend(sub_clauses)
            elif sub_clauses:
                raw_clauses.append(s_clean)
        if not raw_clauses:
            raw_clauses = [clean_q]

    parts: list[QuestionPart] = []
    for idx, clause in enumerate(raw_clauses[:cap], start=1):
        kind, unit, is_reason = _classify_part(clause, has_prior=(idx > 1), default_unit=conv.unit)
        parts.append(QuestionPart(idx, clause, kind, unit, is_reason))
    return tuple(parts)


def is_yes_no_only_question(question: str, context: str = "") -> bool:
    """Structural grammar check: True only when the question unambiguously asks for a single yes/no answer."""
    clean_q = " ".join(question.strip().split())
    parts = decompose_question(clean_q, context)
    if len(parts) != 1:
        return False
    if _STRICT_REASON_WORD_RE.search(clean_q) or _STRICT_REASON_WORD_RE.search(context):
        return False
    req_sents = [s.strip() for s in _SENT_SPLIT_RE.split(clean_q) if _is_request_clause(s.strip())]
    if len(req_sents) > 1:
        return False
    clause = (req_sents[0] if req_sents else parts[0].text).lstrip(" '\"«\u201c\u201e")
    core = _TRAILING_BOOL_TAG_RE.sub("", clause).rstrip("?.! ")
    if _ALT_OR_RE.search(core) or _STRICT_WH_START_RE.match(core):
        return False
    return bool(_STRICT_AUX_YN_RE.match(core) or _STRICT_WHETHER_LEAD_RE.match(core))


def convert_numeric_unit(value: float, src_unit: str, target_unit: str) -> float | None:
    """Converts `value` between compatible SI/metric units; returns None when units are incompatible."""
    src = normalize_unit(src_unit)
    dst = normalize_unit(target_unit)
    if not src or not dst:
        return None
    if src == dst:
        return float(value)
    s_info = _UNIT_SCALES.get(src)
    d_info = _UNIT_SCALES.get(dst)
    if s_info is None or d_info is None or s_info[0] != d_info[0]:
        return None
    return float(value) * (s_info[1] / d_info[1])


def format_convention_number(
    value: int | float,
    *,
    decimals: int | None,
    rounding_mode: str = "half_up",
    unit: str = "",
) -> str:
    """Formats a numeric SQL value deterministically with Decimal rounding and unit suffix."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if decimals is None:
        num_str = str(value)
    else:
        rmode = _ROUNDING_MAP.get(rounding_mode, ROUND_HALF_UP)
        try:
            q = Decimal(1).scaleb(-decimals)
            rounded = Decimal(repr(float(value))).quantize(q, rounding=rmode)
            if rounded == 0:
                rounded = Decimal(0).quantize(q, rounding=rmode)
            num_str = f"{rounded:f}"
        except InvalidOperation:
            num_str = str(value)
    if not unit:
        return num_str
    return f"{num_str}{unit}" if unit == "%" else f"{num_str} {unit}"


def _row_matches_exclusions(
    columns: Sequence[str],
    row: Sequence[object],
    exclusions: Sequence[str],
) -> bool:
    if not exclusions:
        return False
    col_low = [c.lower() for c in columns]
    parsed_rules: list[tuple[str, str]] = []
    for raw in exclusions:
        if "=" in raw:
            col_k, val_k = raw.split("=", 1)
            parsed_rules.append((col_k.strip().lower(), fold_latin_accents(val_k.strip())))
        else:
            parsed_rules.append(("", fold_latin_accents(raw.strip())))
    for cname, val in zip(col_low, row):
        if not isinstance(val, str):
            continue
        v_fold = fold_latin_accents(val.strip())
        if not v_fold:
            continue
        for rule_col, rule_val in parsed_rules:
            if not rule_val:
                continue
            if rule_col and rule_col != cname and rule_col not in cname:
                continue
            if v_fold == rule_val:
                return True
    return False


def apply_conventions_to_sql_result(
    result: SqlResult,
    conventions: ContextConventions,
    col_units: Mapping[str, str] | None = None,
) -> tuple[SqlResult, str]:
    """Applies parsed Context/document exclusions, unit conversions, and Decimal rounding directly in code."""
    if not result.ok or not result.rows or (
        conventions.decimals is None and not conventions.unit and not conventions.excluded_values
    ):
        return result, ""
    units_map = {k.lower(): normalize_unit(v) for k, v in (col_units or {}).items() if v}
    for k, v in _BUILTIN_COL_UNITS.items():
        units_map.setdefault(k, v)
    default_src_u = normalize_unit(conventions.source_unit) if conventions.source_unit else ""

    kept_rows: list[tuple[object, ...]] = []
    excluded_count = 0
    for row in result.rows:
        if _row_matches_exclusions(result.columns, row, conventions.excluded_values):
            excluded_count += 1
            continue
        kept_rows.append(row)

    transformed_cols: list[str] = []
    new_rows: list[tuple[object, ...]] = []
    any_changed = excluded_count > 0
    for row in kept_rows:
        out_row: list[object] = []
        for col_name, val in zip(result.columns, row):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or _ID_OR_META_COL_RE.search(col_name):
                out_row.append(val)
                continue
            src_u = units_map.get(col_name.lower(), "") or default_src_u
            converted: float | int = val
            eff_unit = src_u
            did_convert = False
            if conventions.unit and src_u:
                cv = convert_numeric_unit(float(val), src_u, conventions.unit)
                if cv is not None:
                    converted = cv
                    eff_unit = conventions.unit
                    did_convert = (src_u != conventions.unit)
            should_format = did_convert or (conventions.decimals is not None and isinstance(val, float))
            if should_format:
                fmt = format_convention_number(
                    converted, decimals=conventions.decimals, rounding_mode=conventions.rounding_mode, unit=eff_unit,
                )
                out_row.append(fmt)
                any_changed = True
                if col_name not in transformed_cols:
                    transformed_cols.append(col_name)
            else:
                out_row.append(val)
        new_rows.append(tuple(out_row))

    if not any_changed:
        return result, ""
    updated = SqlResult(
        ok=result.ok,
        columns=result.columns,
        rows=tuple(new_rows),
        truncated=result.truncated,
        error_code=result.error_code,
        error_message=result.error_message,
        empty_hint=result.empty_hint,
    )
    note_parts: list[str] = []
    if excluded_count:
        note_parts.append(f"excluded {excluded_count} row(s) by convention ({', '.join(conventions.excluded_values)})")
    if transformed_cols:
        note_parts.append(f"formatted {', '.join(transformed_cols)}")
    note = f"Conventions applied in code ({'; '.join(note_parts)}): {conventions.format_summary()}"
    return updated, note


def _ensure_terminal_punct(text: str) -> str:
    s = " ".join(text.strip().split())
    if not s:
        return ""
    return s if s[-1] in ".!?" else s + "."


def _normalize_yes_no_text(text: str) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return ""
    m_yes = _YES_PREFIX_RE.match(clean)
    if m_yes is not None:
        rest = clean[m_yes.end():].strip()
        return f"Yes. {_ensure_terminal_punct(rest)}" if rest else "Yes."
    m_no = _NO_PREFIX_RE.match(clean)
    if m_no is not None:
        rest = clean[m_no.end():].strip()
        return f"No. {_ensure_terminal_punct(rest)}" if rest else "No."
    return _ensure_terminal_punct(clean)


def compose_multipart_answer(
    parts: Sequence[QuestionPart],
    part_answers: Sequence[PartAnswer],
    *,
    question: str = "",
    fallback_provenance: Sequence[ProvenanceItem] = (),
) -> tuple[str, tuple[ProvenanceItem, ...]]:
    """Composes all parts in exact order with per-part evidence, Yes/No normalization, and explicit unanswerable text."""
    by_idx = {pa.part_index: pa for pa in part_answers}
    is_mk = _has_cyrillic(question)
    sentences: list[str] = []
    ordered_ev: list[ProvenanceItem] = []
    seen_ev: set[tuple[str, object, str]] = set()

    def _add_ev(items: Sequence[ProvenanceItem]) -> None:
        for item in items:
            key = (item.source_id, item.locator, item.claim)
            if key not in seen_ev:
                seen_ev.add(key)
                ordered_ev.append(item)

    for part in parts:
        pa = by_idx.get(part.index)
        if pa is None or pa.status != "answered" or not pa.text.strip():
            reason_s = pa.reason.strip() if (pa is not None and pa.reason.strip()) else ""
            short_lbl = part.text if len(part.text) <= 72 else part.text[:71].rstrip() + "…"
            if is_mk:
                base = f"За дел {part.index} ({short_lbl}): не може да се утврди од дадените извори"
            else:
                base = f"For part {part.index} ({short_lbl}): cannot be determined from the provided sources"
            sentences.append(_ensure_terminal_punct(f"{base} ({reason_s})" if reason_s else base))
            continue

        if part.kind == "yes_no":
            sentences.append(_normalize_yes_no_text(pa.text))
        else:
            sentences.append(_ensure_terminal_punct(pa.text))
        _add_ev(pa.provenance if pa.provenance else fallback_provenance)

    return " ".join(sentences), tuple(ordered_ev)


def allocate_part_budgets(
    available_calls: int,
    available_tokens: int,
    n_parts: int,
    *,
    min_calls_per_part: int = 1,
    max_calls_per_part: int = 3,
    synthesis_calls: int = 1,
) -> tuple[PartBudget, ...]:
    """Splits available calls and tokens deterministically across `n_parts` within challenge caps."""
    if n_parts <= 0:
        return ()
    avail_c = max(0, available_calls)
    avail_t = max(0, available_tokens)
    synth = min(max(0, synthesis_calls), max(0, avail_c - 1)) if avail_c >= 2 else 0
    work_c = max(0, avail_c - synth)
    min_c = max(1, min_calls_per_part)
    max_c = max(min_c, max_calls_per_part)

    calls_alloc = [0] * n_parts
    for i in range(n_parts):
        if work_c >= min_c:
            calls_alloc[i] = min_c
            work_c -= min_c
    while work_c > 0:
        progressed = False
        for i in range(n_parts):
            if work_c > 0 and calls_alloc[i] > 0 and calls_alloc[i] < max_c:
                calls_alloc[i] += 1
                work_c -= 1
                progressed = True
        if not progressed:
            break

    total_funded_calls = sum(calls_alloc)
    out: list[PartBudget] = []
    remaining_t = avail_t
    funded_idxs = [i for i, c in enumerate(calls_alloc) if c > 0]
    for idx in range(n_parts):
        c = calls_alloc[idx]
        if c == 0 or total_funded_calls == 0:
            out.append(PartBudget(idx + 1, 0, 0))
        elif idx == funded_idxs[-1]:
            out.append(PartBudget(idx + 1, c, remaining_t))
        else:
            share = (avail_t * c) // total_funded_calls
            remaining_t -= share
            out.append(PartBudget(idx + 1, c, share))
    return tuple(out)
