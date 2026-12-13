"""Compact fact kinds and deterministic routing for the elevation (lidar & terrain) family.

Seven general kinds cover point-cloud headers, CRS/units/pixel-area, survey acquisition vs creation/publication dates,
whole-tile paired-raster differences, single-zone raster/geometric/hole statistics, multi-zone comparisons/unions,
and cost-table budget optimization.

Rounding rule: intermediate arithmetic uses full float64 / exact Fraction precision; final rounded outputs use
Decimal ROUND_HALF_UP to the decimals requested by Question/Context (default from settings).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from fractions import Fraction

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.elevation.entities import QuestionParams, extract_threshold, match_zones, tokenize
from genai_skopje.elevation.load import (
    CostEntry,
    CrsSpec,
    DocLine,
    ElevationPacket,
    ZoneFeature,
    wkt_compound_info,
)
from genai_skopje.elevation.raster import PairRasterAnalysis, ZoneStats
from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact, RowRef

KINDS: tuple[Kind, ...] = (
    Kind("cloud_overview", "Point-cloud header counts, return shares, bounding-box density, max elevation, and embedded CRS"),
    Kind("crs_units", "Horizontal and vertical spatial systems, coordinate units, and single-cell area"),
    Kind("survey_dates", "Survey collection period compared against publication or file creation timestamps"),
    Kind("grid_diff", "Whole-tile paired-raster subtraction, valid or NoData cells, negative diffs, and thresholds"),
    Kind("zone_stats", "Single-zone elevation-diff summaries, bounds filtering, geometry vs raster support, and interior rings"),
    Kind("zone_compare", "Multi-zone comparisons, rankings by threshold share, and overlap vs union coverage"),
    Kind("zone_budget", "Cost-table budget checks and optimal pair choice maximizing combined threshold coverage"),
)

_MAX_QUANTIZE_ABS = Decimal("1e18")
_WORD_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(r"[.?!;:—–,]+")
_WHEN_INTERROGATIVE_RE = re.compile(r"\bwhen\s+(?:was|were|did)\b", re.IGNORECASE)
_PER_SQ_UNIT_RE = re.compile(
    r"\bper\s+(?:square\s+(?:met(?:re|er)s?|m)|sq\.?\s*(?:m|met(?:re|er)s?)|m2|m²)\b",
    re.IGNORECASE,
)
_NON_SQM_PER_UNIT_RE = re.compile(
    r"\bper\s+(?:(?:square|sq\.?)\s+(?:foot|feet|ft|km|kilomet(?:re|er)s?|mile|miles|yard|yards)|"
    r"ft2|ft²|km2|km²|acre|acres|hectare|hectares|ha|foot|feet|ft)\b",
    re.IGNORECASE,
)
_CLOUD_NUM_FILTER_RE = re.compile(
    r"\b(?:above|below|over|under|exceeding|between|greater\s+than|less\s+than|higher\s+than|lower\s+than|"
    r"class|code|return|returns|intensity)\s*(?:of\s+)?[+-]?\d",
    re.IGNORECASE,
)

# Source-targeting token sets for strict source isolation (a fact about a source comes only from that source).
_CLOUD_SOURCE_WORDS = frozenset({
    "las", "laz", "lidar", "cloud", "point", "points", "record", "records", "header", "vlr", "vlrs",
})
_RASTER_SOURCE_WORDS = frozenset({
    "raster", "rasters", "grid", "grids", "geotiff", "tiff", "tif", "dsm", "dtm", "dem",
    "surface", "terrain", "pixel", "pixels", "cell", "cells",
})
_ZONE_SOURCE_WORDS = frozenset({
    "geojson", "polygon", "polygons", "zone", "zones", "vector", "shapefile", "boundary", "boundaries",
})

# Non-date quantity words that prevent a date/when clause from hijacking another metric kind.
_NON_DATE_QUANTITY_WORDS = frozenset({
    "point", "points", "record", "records", "return", "returns", "count", "counts",
    "density", "area", "areas", "pixel", "pixels", "cell", "cells", "crs", "epsg",
    "datum", "projection", "projected", "geographic", "difference", "minus",
    "elevation", "elevations", "height", "heights", "z", "mean", "average",
    "maximum", "max", "minimum", "min", "highest", "lowest", "p95", "share",
    "percentage", "percent", "budget", "cost", "fee", "price",
})

# Point-cloud syntactic qualifier checks: reject any ununderstood filter, class, return type, or per-point metric.
_CLOUD_DISQUALIFIER_WORDS = frozenset({
    "class", "classes", "classification", "classifications", "classified", "unclassified",
    "label", "labels", "labelled", "labeled", "flag", "flags", "flagged", "withheld", "noise",
    "synthetic", "keypoint", "overlap", "filter", "filtered", "filtering",
    "exclude", "excluded", "excluding", "exclusion", "remove", "removed", "removing",
    "drop", "dropped", "dropping", "omit", "omitted", "retain", "retained", "retaining",
    "subset", "unique", "distinct", "duplicate", "duplicates", "remaining", "remain",
    "last", "final", "terminal", "second", "third", "fourth", "fifth", "2nd", "3rd", "4th", "5th",
    "sole", "lone", "intermediate", "multiple", "multi", "nonfirst",
    "intensity", "rgb", "color", "colour", "nir", "infrared", "angle", "gps", "gpstime",
    "flightline", "sourceid", "userdata", "minimum", "min", "lowest", "median", "mode", "modal",
    "percentile", "p95", "p90", "p75", "p50", "p25", "p10", "quartile", "quartiles",
    "stddev", "std", "variance", "deviation", "histogram", "distribution",
    "spacing", "where", "location", "locate", "located", "version", "software",
})
_CLOUD_STRUCTURAL_MODS = frozenset({
    "las", "laz", "lidar", "point", "points", "record", "records", "header", "headers",
    "tile", "tiles", "file", "files", "cloud", "clouds", "dataset", "datasets",
    "scan", "scans", "survey", "surveys", "discrete", "raw", "declared", "recorded", "stored", "source",
})
_BENIGN_POINT_PREMODS = frozenset({
    "the", "a", "an", "all", "any", "this", "that", "these", "those", "its", "their", "our", "your",
    "total", "overall", "entire", "whole", "full", "complete", "many", "much", "number", "count",
    "counts", "share", "percentage", "percent", "how", "what", "which", "of", "for", "in", "on",
    "by", "to", "from", "with", "as", "into", "over", "across", "about", "and", "or", "is", "are",
    "was", "were", "be", "has", "have", "had", "does", "do", "did", "can", "could", "will", "would",
    "just", "only", "each", "every", "per",
    "declare", "declares", "contain", "contains", "hold", "holds", "include", "includes",
    "divide", "dividing", "report", "state", "give", "find", "compute", "calculate", "show", "list", "need",
}) | _CLOUD_STRUCTURAL_MODS
_BENIGN_BEFORE_FIRST_RETURN = frozenset({
    "the", "a", "an", "all", "of", "as", "are", "is", "for", "in", "by", "to", "only", "just",
    "count", "counts", "state", "report", "give", "find", "compute", "calculate", "number", "total",
    "totals", "share", "percentage", "percent", "marked", "and", "or", "its", "their", "these", "those",
    "how", "many", "what",
}) | _CLOUD_STRUCTURAL_MODS
_CLOUD_POST_STRUCTURAL = frozenset({
    "record", "records", "count", "counts", "total", "totals", "density", "cloud", "clouds",
    "header", "headers", "file", "files", "statistic", "statistics", "tile", "tiles",
})
_BENIGN_POINT_POST_WORDS = frozenset({
    "and", "or", "by", "to", "for", "as", "alongside", "does", "do", "did", "can", "could", "will", "would",
    "should", "may", "might", "in", "within", "inside", "across", "on", "of", "per",
    "are", "is", "were", "was", "marked",
})
_SINGULAR_HEADER_POST_VERBS = frozenset({
    "has", "have", "declare", "declares", "contain", "contains", "embed", "embeds",
    "carry", "carries", "specify", "specifies", "define", "defines", "give", "gives",
    "store", "stores", "hold", "holds", "cover", "covers",
})
_BENIGN_AFTER_CONTAINER = frozenset({"and", "or", "are", "is", "were", "was", "to", "for", "as", "per"})
_WHOLE_CONTAINER_PREFIXES = frozenset({
    "this", "the", "that", "each", "every", "entire", "whole", "full", "paired", "raster",
    "las", "laz", "lidar", "point", "input", "source", "single",
})
_WHOLE_CONTAINER_NOUNS = frozenset({
    "tile", "tiles", "file", "files", "cloud", "clouds", "header", "headers",
    "las", "laz", "lidar", "dataset", "datasets", "scan", "scans", "survey", "surveys", "packet", "here",
})
_BENIGN_BE_PREDICATES = frozenset({
    "declared", "recorded", "stored", "contained", "included", "present", "listed", "counted",
    "there", "here", "first", "1st", "in", "within", "inside", "across",
})
_COUNT_POINT_NOUNS = frozenset({"point", "points", "record", "records"})
_COUNT_BRIDGE_MODS = frozenset({"the", "all", "total", "overall", "entire", "whole", "full", "of"}) | _CLOUD_STRUCTURAL_MODS


def fmt_round(value: float | Decimal | Fraction, decimals: int = 2) -> str | None:
    """Format a finite numeric value using ROUND_HALF_UP; returns None on non-finite or oversized values."""
    try:
        if isinstance(value, Fraction):
            dec = Decimal(value.numerator) / Decimal(value.denominator)
        elif isinstance(value, Decimal):
            dec = value
        else:
            if not math.isfinite(value):
                return None
            dec = Decimal(str(value))
        if not dec.is_finite() or abs(dec) > _MAX_QUANTIZE_ABS:
            return None
        q = Decimal(1) if decimals <= 0 else Decimal(10) ** (-decimals)
        return str(dec.quantize(q, rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError, ZeroDivisionError):
        return None


def fmt_exact(value: float | Decimal | Fraction, max_decimals: int = 6) -> str | None:
    """Format an exact decimal trimming insignificant trailing zeros."""
    s = fmt_round(value, max_decimals)
    if s is None:
        return None
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def _terminates_within(frac: Fraction, max_decimals: int = 6) -> bool:
    """Return True when `frac` is an exact terminating decimal within `max_decimals` places."""
    return (10 ** max_decimals) % frac.denominator == 0


def _linear_scale(crs: CrsSpec, params: QuestionParams) -> Fraction | None:
    """Return metres per native CRS linear unit as an exact Fraction when verified."""
    if not crs.area_ok:
        return None
    if crs.unit_name.lower() in ("metre", "meter", "m") and crs.unit_scale is not None and math.isclose(crs.unit_scale, 1.0):
        return Fraction(1, 1)
    if params.unit_to_metres is not None and crs.unit_scale is not None:
        if math.isclose(float(params.unit_to_metres), crs.unit_scale, rel_tol=1e-6):
            return params.unit_to_metres
    if crs.unit_scale is not None and crs.unit_scale > 0 and math.isfinite(crs.unit_scale):
        return Fraction(Decimal(str(crs.unit_scale)))
    return None


def _pixel_area_m2(packet: ElevationPacket, params: QuestionParams) -> Fraction | None:
    """Exact ground area of one raster pixel in m² when CRS is verified projected."""
    layer = packet.pair.upper if packet.pair is not None else (packet.rasters[0] if packet.rasters else None)
    if layer is None or layer.image.transform is None:
        return None
    scale = _linear_scale(layer.crs, params)
    if scale is None:
        return None
    t = layer.image.transform
    det = abs(Decimal(str(t.a)) * Decimal(str(t.f)) - Decimal(str(t.b)) * Decimal(str(t.e)))
    if not det.is_finite() or det <= 0:
        return None
    return Fraction(det) * scale * scale


def _ref(source_id: str, row: int | None = None, field: str = "") -> RowRef:
    return RowRef(source_id, row, field)


def _meta_ref(ref_tuple: tuple[str, int | None, str] | None) -> tuple[RowRef, ...]:
    if ref_tuple is None:
        return ()
    return (_ref(ref_tuple[0], ref_tuple[1], ref_tuple[2]),)


def _best_guide_line(docs: Sequence[DocLine], query_words: set[str]) -> DocLine | None:
    best: tuple[int, DocLine] | None = None
    for dl in docs:
        words = set(_WORD_RE.findall(dl.text.lower()))
        score = len(words & query_words)
        if score > 0 and (best is None or score > best[0]):
            best = (score, dl)
    return best[1] if best else None


def _clean_keys(*candidates: str | None) -> tuple[str, ...]:
    """Keep up to 4 non-empty literal keys, excluding bare '0'."""
    out: list[str] = []
    for item in candidates:
        if not item:
            continue
        s = item.strip()
        if not s or s == "0" or s in out:
            continue
        out.append(s)
        if len(out) >= 4:
            break
    return tuple(out)


def _has_crs_cue(tokens: set[str], crs_w: set[str]) -> bool:
    """Return True when the part contains an unambiguous CRS / projection / coordinate-unit cue (never 1 general word)."""
    if not (tokens & crs_w):
        return False
    if tokens & {"crs", "epsg", "datum", "projected", "geographic", "projection", "wkt"}:
        return True
    if "longitude" in tokens and "latitude" in tokens:
        return True
    if (tokens & {"coordinate", "coordinates"}) and (
        tokens & {
            "system", "reference", "unit", "units", "horizontal", "vertical",
            "embed", "embeds", "embedded", "carry", "carries", "carried",
        }
    ):
        return True
    if "reference" in tokens and (tokens & {"spatial", "vertical", "horizontal", "system"}):
        return True
    if (tokens & {"unit", "units"}) and (
        tokens & {
            "coordinate", "coordinates", "elevation", "elevations", "x", "y",
            "vertical", "horizontal", "linear", "spatial", "metre", "metres", "meter", "meters", "foot", "feet",
        }
    ):
        return True
    return False


def _is_crs_query(tokens: set[str], crs_w: set[str]) -> bool:
    """Return True only when the part asks standalone CRS / projection / coordinate units (not a count/metric query)."""
    if not _has_crs_cue(tokens, crs_w):
        return False
    if tokens & {
        "density", "highest", "maximum", "minimum", "lowest", "mean", "average",
        "difference", "minus", "negative", "nodata", "budget", "budgets", "cost", "costs",
        "fee", "fees", "price", "prices", "share", "percentage", "percent", "p95",
        "count", "counts", "many", "return", "returns",
    }:
        return False
    return True


def _consume_whole_container(ws: Sequence[str], start: int) -> int | None:
    """If `ws[start:]` begins with a whole-file/tile/cloud/header container noun phrase, return index after it."""
    idx = start
    while idx < len(ws) and ws[idx] in _WHOLE_CONTAINER_PREFIXES and ws[idx] not in _WHOLE_CONTAINER_NOUNS:
        idx += 1
    saw_noun = False
    while idx < len(ws) and ws[idx] in _WHOLE_CONTAINER_NOUNS:
        saw_noun = True
        idx += 1
    return idx if saw_noun else None


def _cloud_has_ununderstood_qualifier(
    part: str,
    tokens: set[str],
    packet: ElevationPacket,
    asettings: AnsweringSettings,
) -> bool:
    """Return True if a point-cloud part contains any filter, class, return type, or per-point metric not supported."""
    if packet.zones and match_zones(part, packet.zones):
        return True
    if extract_threshold(part, "")[0] is not None or _CLOUD_NUM_FILTER_RE.search(part):
        return True
    if _NON_SQM_PER_UNIT_RE.search(part):
        return True
    if tokens & _CLOUD_DISQUALIFIER_WORDS:
        return True

    first_w = set(asettings.elevation_first_return_words) | {"1st"}
    has_first = bool(tokens & first_w)

    def _post_is_filter(ws: Sequence[str], idx: int, has_per_sq: bool) -> bool:
        k = idx + 1
        saw_header_or_cloud = False
        while k < len(ws) and ws[k] in _CLOUD_POST_STRUCTURAL:
            if ws[k] in ("header", "headers", "cloud", "clouds", "file", "files", "tile", "tiles"):
                saw_header_or_cloud = True
            k += 1
        if k >= len(ws):
            return False
        nxt = ws[k]
        if saw_header_or_cloud and nxt in _SINGULAR_HEADER_POST_VERBS:
            return False
        if nxt not in _BENIGN_POINT_POST_WORDS:
            return True
        if nxt == "marked":
            ok_first_mark = (
                (k + 3 < len(ws) and ws[k + 1] == "as" and ws[k + 2] in first_w and ws[k + 3] in ("return", "returns"))
                or (k + 2 < len(ws) and ws[k + 1] in first_w and ws[k + 2] in ("return", "returns"))
            )
            return not ok_first_mark
        if nxt in ("in", "within", "inside", "across", "on"):
            after = _consume_whole_container(ws, k + 1)
            if after is None:
                return True
            if after < len(ws):
                if ws[after] not in _BENIGN_AFTER_CONTAINER:
                    return True
                if ws[after] in ("are", "is", "were", "was") and after + 1 < len(ws):
                    if ws[after + 1] not in _BENIGN_BE_PREDICATES:
                        return True
            return False
        if nxt in ("are", "is", "were", "was") and k + 1 < len(ws):
            pred = ws[k + 1]
            if pred in ("in", "within", "inside", "across", "on"):
                after = _consume_whole_container(ws, k + 2)
                if after is None:
                    return True
                if after < len(ws) and ws[after] not in _BENIGN_AFTER_CONTAINER:
                    return True
                return False
            return pred not in _BENIGN_BE_PREDICATES
        if nxt == "of":
            if k + 1 >= len(ws):
                return True
            return ws[k + 1] != "all" and _consume_whole_container(ws, k + 1) is None
        if nxt == "per" and not has_per_sq:
            return True
        return False

    for clause in _CLAUSE_SPLIT_RE.split(part):
        ws = _WORD_RE.findall(clause.lower())
        if not ws:
            continue
        has_per_sq = bool(_PER_SQ_UNIT_RE.search(clause))
        for i, w in enumerate(ws):
            if w in ("code", "codes"):
                if i == 0 or ws[i - 1] not in ("epsg", "authority", "crs"):
                    return True
            elif w in ("return", "returns"):
                if i > 0 and ws[i - 1] in first_w:
                    if i >= 2 and (ws[i - 2] in ("non", "not") or ws[i - 2] not in _BENIGN_BEFORE_FIRST_RETURN):
                        return True
                else:
                    if not (has_first and (i == 0 or ws[i - 1] in ("all", "total", "the", "of", "and", "or"))):
                        return True
                if _post_is_filter(ws, i, has_per_sq):
                    return True
            elif w in _COUNT_POINT_NOUNS:
                # 1. Pre-modifier check: walk past structural modifiers and verify the immediately preceding token.
                j = i - 1
                while j >= 0 and ws[j] in _CLOUD_STRUCTURAL_MODS:
                    j -= 1
                if j >= 0:
                    prev = ws[j]
                    if prev in ("return", "returns") and j >= 1 and ws[j - 1] in first_w:
                        if j >= 2 and (ws[j - 2] in ("non", "not") or ws[j - 2] not in _BENIGN_BEFORE_FIRST_RETURN):
                            return True
                    elif prev in ("mean", "average", "nominal", "planar") and i + 1 < len(ws) and ws[i + 1] == "density":
                        pass
                    elif prev in ("highest", "maximum", "max") and i + 1 < len(ws) and ws[i + 1] in (
                        "z", "elevation", "elevations"
                    ):
                        pass
                    elif prev not in _BENIGN_POINT_PREMODS:
                        return True
                # 2. Post-modifier check (allowlist): reject any ununderstood filter following points/records.
                if _post_is_filter(ws, i, has_per_sq):
                    return True
            elif w in ("elevation", "elevations"):
                if i > 0 and ws[i - 1] in ("ground", "building", "buildings", "terrain", "water", "surface", "roof", "canopy", "tree", "road"):
                    return True
    return False


def _has_explicit_total_count_ask(part: str) -> bool:
    """Return True only when the part explicitly asks for a plain total count of point records."""
    for clause in _CLAUSE_SPLIT_RE.split(part):
        ws = _WORD_RE.findall(clause.lower())
        n = len(ws)
        for i in range(n):
            # "how many <0..3 bridge words> point(s)/record(s)"
            if ws[i] == "how" and i + 1 < n and ws[i + 1] == "many":
                j = i + 2
                steps = 0
                while j < n and steps < 4 and ws[j] in _COUNT_BRIDGE_MODS and ws[j] not in _COUNT_POINT_NOUNS:
                    j += 1
                    steps += 1
                if j < n and ws[j] in _COUNT_POINT_NOUNS:
                    return True
            # "number of <0..3 bridge words> point(s)/record(s)"
            if ws[i] == "number" and i + 1 < n and ws[i + 1] == "of":
                j = i + 2
                steps = 0
                while j < n and steps < 4 and ws[j] in _COUNT_BRIDGE_MODS and ws[j] not in _COUNT_POINT_NOUNS:
                    j += 1
                    steps += 1
                if j < n and ws[j] in _COUNT_POINT_NOUNS:
                    return True
            # "count <0..3 bridge words> point(s)/record(s)"
            if ws[i] == "count":
                j = i + 1
                steps = 0
                while j < n and steps < 4 and ws[j] in _COUNT_BRIDGE_MODS and ws[j] not in _COUNT_POINT_NOUNS:
                    j += 1
                    steps += 1
                if j < n and ws[j] in _COUNT_POINT_NOUNS:
                    return True
            # "<point(s)|record(s)> <optional point|record> <count|counts|total|totals>"
            if ws[i] in _COUNT_POINT_NOUNS:
                j = i + 1
                if j < n and ws[j] in _COUNT_POINT_NOUNS:
                    j += 1
                if j < n and ws[j] in ("count", "counts", "total", "totals"):
                    return True
            # "<total|overall> <0..2 structural mods> <point(s)|record(s)>"
            if ws[i] in ("total", "overall"):
                j = i + 1
                steps = 0
                while j < n and steps < 3 and ws[j] in _CLOUD_STRUCTURAL_MODS and ws[j] not in _COUNT_POINT_NOUNS:
                    j += 1
                    steps += 1
                if j < n and ws[j] in _COUNT_POINT_NOUNS:
                    return True
    return False


def _cloud_sub_intents(
    part: str,
    packet: ElevationPacket,
    asettings: AnsweringSettings,
) -> set[str]:
    """Determine explicit computable sub-quantities of `cloud_overview`, or empty set if ununderstood / unsupported."""
    if packet.cloud is None:
        return set()
    tokens = tokenize(part)
    if _cloud_has_ununderstood_qualifier(part, tokens, packet, asettings):
        return set()

    first_w = set(asettings.elevation_first_return_words) | {"1st"}
    has_point_subject = bool(tokens & _COUNT_POINT_NOUNS)
    want_first = bool(tokens & first_w) and bool(tokens & {"return", "returns"})
    want_density = has_point_subject and (
        ("density" in tokens) or ("ppsm" in tokens) or bool(_PER_SQ_UNIT_RE.search(part))
    )
    want_maxz = bool(tokens & {"highest", "maximum", "max"}) and (
        ("z" in tokens)
        or (
            bool(tokens & {"elevation", "elevations"})
            and bool(tokens & _CLOUD_SOURCE_WORDS)
        )
    )
    want_crs = _has_crs_cue(tokens, set(asettings.elevation_crs_words))
    want_total = _has_explicit_total_count_ask(part) and not want_first and not want_density and not want_maxz

    # Reject mixed incompatible sub-quantities (e.g., first-return density or first-return max Z).
    primary_metrics = sum((want_first, want_density, want_maxz))
    if primary_metrics > 1:
        return set()
    if want_maxz and bool(tokens & {"mean", "average"}):
        return set()
    # A plain total count cannot satisfy a share/percentage/ratio question.
    if want_total and bool(tokens & {"share", "percentage", "percent", "ratio", "proportion", "fraction"}):
        return set()

    intents: set[str] = set()
    if want_first:
        intents.add("first_returns")
    if want_density:
        intents.add("density")
    if want_maxz:
        intents.add("max_z")
    if want_crs:
        intents.add("crs_status")
    if want_total:
        intents.add("total_count")
    return intents


def sure_kinds(
    part: str,
    packet: ElevationPacket,
    params: QuestionParams,
    asettings: AnsweringSettings,
) -> list[str]:
    """Determine sure kinds strictly from the Question part text, packet schema, and settings word lists."""
    tokens = tokenize(part)
    part_zones = match_zones(part, packet.zones)

    crs_w = set(asettings.elevation_crs_words)
    date_w = set(asettings.elevation_date_words)
    date_event_w = set(asettings.elevation_date_event_words)
    diff_w = set(asettings.elevation_diff_words)
    zone_w = set(asettings.elevation_zone_words)
    cmp_w = set(asettings.elevation_compare_words)
    bud_w = set(asettings.elevation_budget_words)
    grid_w = set(asettings.elevation_grid_words)

    out: list[str] = []

    # 1. Cost / budget questions (require cost table + explicit budget/cost cue)
    if packet.costs and (tokens & bud_w):
        if any(w in tokens for w in ("budget", "cost", "audit", "spend", "price", "fee")) or (
            "pair" in tokens and bool(tokens & {"choose", "select", "maximise", "maximize"})
        ):
            out.append("zone_budget")
            return out

    # 2. Survey date / collection period vs publication or creation date (never from 1 general word alone)
    has_date_cue = bool(tokens & date_w) or bool(_WHEN_INTERROGATIVE_RE.search(part))
    has_date_event = bool(tokens & date_event_w)
    if (
        has_date_cue
        and has_date_event
        and not (tokens & _NON_DATE_QUANTITY_WORDS)
        and not part_zones
        and (packet.metadata.acq_start or packet.metadata.pub_date or (packet.cloud and packet.cloud.creation_date))
    ):
        out.append("survey_dates")
        return out

    # 3. Multi-zone comparison / union / ranking
    if packet.pair is not None and packet.zones:
        has_two_zones = len(part_zones) >= 2
        has_rank_all = (
            ("highest" in tokens or "which" in tokens)
            and ("areas" in tokens or "zones" in tokens)
            and "share" in tokens
            and not part_zones
        )
        if (has_two_zones and (tokens & (cmp_w | zone_w))) or has_rank_all:
            out.append("zone_compare")
            return out

    # 4. Single-zone statistics (mean/admissible, max/p95, geom vs pixel area, hole, threshold area/share)
    if packet.pair is not None and part_zones and (tokens & (zone_w | diff_w)):
        out.append("zone_stats")
        return out

    # 5. CRS, coordinate units, and single-pixel / cell ground area
    has_pixel_area = (
        bool(tokens & {"pixel", "cell"})
        and "area" in tokens
        and not part_zones
        and not ("hectare" in tokens or "hectares" in tokens)
    )
    has_crs_query = _is_crs_query(tokens, crs_w) and not _has_explicit_total_count_ask(part)
    if (has_pixel_area and (packet.pair is not None or packet.rasters)) or (
        has_crs_query and (packet.cloud is not None or packet.pair is not None or packet.rasters or packet.zones)
    ):
        out.append("crs_units")
        return out

    # 6. Whole-tile paired-raster differences / missing-cell area / NoData tag check
    if packet.pair is not None and not part_zones:
        has_grid_cue = bool(tokens & (grid_w - {"difference"}))
        has_diff_cue = bool(tokens & diff_w)
        if has_grid_cue and has_diff_cue and not (
            ("point" in tokens or "points" in tokens) and "density" in tokens
        ):
            out.append("grid_diff")
            return out

    # 7. Point-cloud header overview: ONLY when an explicit supported sub-quantity is recognized (NO fallback!)
    if packet.cloud is not None and _cloud_sub_intents(part, packet, asettings):
        out.append("cloud_overview")
        return out

    return out


# ---------------------------------------------------------------------------
# Fact builders (one per kind)
# ---------------------------------------------------------------------------

def _cloud_crs_status_clause(ci) -> tuple[str, str] | None:
    """Return (status_phrase, key) strictly from `ci` (never from another source), or None if WKT is unrecognized."""
    if ci.horiz_crs.kind == "unknown":
        if ci.wkt:
            return None
        return (
            "does not embed a coordinate reference system (no CRS variable-length records; header CRS is unknown)",
            "no CRS",
        )
    code = f" (EPSG:{ci.horiz_crs.epsg})" if ci.horiz_crs.epsg else ""
    crs_msg = f"embeds {ci.horiz_crs.kind} CRS {ci.horiz_crs.name}{code}"
    crs_key = f"EPSG:{ci.horiz_crs.epsg}" if ci.horiz_crs.epsg else ci.horiz_crs.name
    return crs_msg, crs_key


def _facts_cloud_overview(
    packet: ElevationPacket, params: QuestionParams, part: str, asettings: AnsweringSettings
) -> list[Fact]:
    if packet.cloud is None:
        return []
    intents = _cloud_sub_intents(part, packet, asettings)
    if not intents:
        return []
    ci = packet.cloud
    hdr = ci.cloud.header
    dec = params.decimals
    hdr_ref = (_ref(ci.source.source_id, 1, "las_header"),)
    facts: list[Fact] = []

    min_x, min_y, min_z, max_x, max_y, max_z = hdr.bounds
    dx = Decimal(str(max_x)) - Decimal(str(min_x))
    dy = Decimal(str(max_y)) - Decimal(str(min_y))
    total_pts = hdr.points_header

    # Sub-mode A: First-return count & share
    if "first_returns" in intents and hdr.returns_header and total_pts > 0:
        first_cnt = hdr.returns_header[0]
        share_pct = Decimal(first_cnt * 100) / Decimal(total_pts)
        share_s = fmt_round(share_pct, dec)
        ret_ref = (_ref(ci.source.source_id, 1, "las_returns"), *hdr_ref)
        if share_s is not None:
            sent = (
                f"The LAS header records {first_cnt} first-return records out of {total_pts} total point records "
                f"({share_s}%)."
            )
            facts.append(Fact("overview", "first-return count and share", first_cnt, "count", ret_ref,
                              sentence=sent, keys=_clean_keys(str(first_cnt), f"{share_s}%", str(total_pts))))

    # Sub-mode B: Point-record density over header bounding-box extent
    if "density" in intents and total_pts > 0:
        scale = _linear_scale(ci.horiz_crs, params)
        if scale is not None and dx > 0 and dy > 0:
            area_m2 = Fraction(dx) * Fraction(dy) * scale * scale
            dens = Fraction(total_pts) / area_m2
            area_s = fmt_round(area_m2, dec)
            dens_s = fmt_round(dens, dec)
            if area_s is not None and dens_s is not None:
                sent = (
                    f"The LAS header coordinate extent ({fmt_exact(dx, 2)} × {fmt_exact(dy, 2)} "
                    f"{ci.horiz_crs.unit_name}) covers {area_s} m²; dividing {total_pts} point records by this "
                    f"bounding-box area gives {dens_s} records/m²."
                )
                facts.append(Fact("overview", "bounding-box area and density", dens_s, "records/m²",
                                  hdr_ref, sentence=sent, keys=_clean_keys(area_s, dens_s)))
        elif packet.pair is not None:
            px_m2 = _pixel_area_m2(packet, params)
            if px_m2 is not None:
                tile_m2 = Fraction(packet.pair.width * packet.pair.height) * px_m2
                dens = Fraction(total_pts) / tile_m2
                dens_s = fmt_round(dens, dec)
                dens_ex = fmt_exact(dens, 6)
                if dens_s is not None:
                    sent = (
                        f"Over the {fmt_exact(tile_m2, 0)} m² paired-raster extent, {total_pts} LAS point records "
                        f"give {dens_s} records/m² (exact {dens_ex} records/m²)."
                    )
                    facts.append(Fact("overview", "tile record density", dens_s, "records/m²",
                                      hdr_ref, sentence=sent, keys=_clean_keys(dens_s, dens_ex, str(total_pts))))

    # Sub-mode C: Maximum elevation Z (and conversion to metres if requested)
    if "max_z" in intents:
        z_scale_dec = Decimal(str(hdr.scale[2])) if hdr.scale[2] > 0 else Decimal("0.001")
        z_places = max(0, -z_scale_dec.normalize().as_tuple().exponent)
        maxz_native = fmt_round(max_z, z_places)
        minz_native = fmt_round(min_z, z_places)
        v_unit = (ci.vert_crs.unit_name if ci.vert_crs and ci.vert_crs.unit_name else ci.horiz_crs.unit_name or "native units")
        v_datum = (ci.vert_crs.name if ci.vert_crs and ci.vert_crs.name else packet.metadata.xml_vert_datum)
        v_clause = f"; vertical reference: {v_datum}" if v_datum else ""
        scale = _linear_scale(ci.horiz_crs, params)
        if params.want_metres and scale is not None and scale != Fraction(1, 1):
            maxz_m = Fraction(Decimal(maxz_native or str(max_z))) * scale
            maxz_m_s = fmt_round(maxz_m, dec)
            if maxz_m_s is not None and maxz_native is not None:
                sent = (
                    f"The LAS header records maximum Z = {maxz_native} {v_unit} "
                    f"(Z bounds {minz_native} to {maxz_native} {v_unit}{v_clause}), converting to {maxz_m_s} m."
                )
                facts.append(Fact("overview", "maximum Z converted to metres", maxz_m_s, "m", hdr_ref,
                                  sentence=sent, keys=_clean_keys(maxz_m_s, maxz_native)))
        elif maxz_native is not None:
            unit_lbl = "m" if v_unit.lower() in ("metre", "meter", "m", "native units") else v_unit
            sent = (
                f"The LAS header records Z bounds from {minz_native} to {maxz_native} {unit_lbl} "
                f"(maximum Z = {maxz_native} {unit_lbl}{v_clause})."
            )
            facts.append(Fact("overview", "header maximum Z", maxz_native, unit_lbl, hdr_ref,
                              sentence=sent, keys=_clean_keys(maxz_native)))

    # Sub-mode D: Point record count and/or embedded CRS check (strictly from packet.cloud)
    if "crs_status" in intents:
        status = _cloud_crs_status_clause(ci)
        if status is not None:
            crs_msg, crs_key = status
            guide_line = _best_guide_line(packet.docs, {"laz", "header", "crs"})
            refs = (*hdr_ref, *([_ref(guide_line.source.source_id, guide_line.line_no)] if guide_line else []))
            if "total_count" in intents:
                sent = f"The LAS header declares {total_pts} point records and {crs_msg}."
                facts.append(Fact("overview", "header point count and CRS status", total_pts, "count", refs,
                                  sentence=sent, keys=_clean_keys(str(total_pts), crs_key)))
            else:
                sent = f"The LAS header {crs_msg}."
                facts.append(Fact("location", "header CRS status", crs_key, "", refs,
                                  sentence=sent, keys=_clean_keys(crs_key)))

    # Sub-mode E: Explicit total point count (ONLY when explicitly requested; NO fallback!)
    if "total_count" in intents and "crs_status" not in intents:
        sent = (
            f"The LAS header declares {total_pts} point records (LAS point format {hdr.point_format}, "
            f"Z range {fmt_round(min_z, dec)} to {fmt_round(max_z, dec)})."
        )
        facts.append(Fact("overview", "LAS header point record count", total_pts, "count", hdr_ref,
                          sentence=sent, keys=_clean_keys(str(total_pts))))

    return facts


def _facts_crs_units(
    packet: ElevationPacket, params: QuestionParams, part: str, asettings: AnsweringSettings
) -> list[Fact]:
    tokens = tokenize(part)
    dec = params.decimals

    # Sub-mode A: Single pixel / cell ground area (strictly from raster layer)
    want_pixel_area = bool(tokens & {"pixel", "cell"}) and "area" in tokens
    if want_pixel_area:
        layer = packet.pair.upper if packet.pair is not None else (packet.rasters[0] if packet.rasters else None)
        px_m2 = _pixel_area_m2(packet, params)
        if layer is None or layer.image.transform is None or px_m2 is None:
            return []
        t = layer.image.transform
        rx = fmt_exact(math.hypot(t.a, t.e), 4)
        ry = fmt_exact(math.hypot(t.b, t.f), 4)
        u_name = layer.crs.unit_name or "native units"
        exact_s = fmt_exact(px_m2, 8)
        round_s = fmt_round(px_m2, dec)
        refs = (_ref(layer.source.source_id, 1, "raster_info"),)
        if packet.cloud is not None and layer.crs.epsg is not None:
            refs = (*refs, _ref(packet.cloud.source.source_id, 1, "las_header"))
        if (params.exact_requested or _terminates_within(px_m2, 6)) and exact_s is not None:
            code_part = f" (EPSG:{layer.crs.epsg})" if layer.crs.epsg is not None else ""
            sent = (
                f"Each raster pixel measures {rx} × {ry} {u_name}{code_part}, representing an "
                f"exact ground area of {exact_s} m²."
            )
            return [Fact("location", "exact single-pixel ground area", exact_s, "m²", refs,
                         sentence=sent, keys=_clean_keys(exact_s))]
        if round_s is not None:
            four_s = fmt_round(px_m2, 4)
            sent = (
                f"Each raster cell measures {rx} × {ry} {u_name}, covering {round_s} m² "
                f"(4 decimals: {four_s} m² using the verified {u_name}-to-metre scale)."
            )
            return [Fact("location", "single-cell ground area", round_s, "m²", refs,
                         sentence=sent, keys=_clean_keys(round_s, four_s))]
        return []

    # Sub-mode B: Source-isolated horizontal + vertical CRS, units, and WKT COMPD_CS check.
    # Rule: a fact about a source MUST come only from that source (never borrow CRS from another source).
    mentions_cloud = bool(tokens & _CLOUD_SOURCE_WORDS)
    mentions_raster = bool(tokens & _RASTER_SOURCE_WORDS)
    mentions_zone = bool(tokens & _ZONE_SOURCE_WORDS)
    named_sources = sum((mentions_cloud, mentions_raster, mentions_zone))
    if named_sources > 1:
        return []

    horiz: CrsSpec | None = None
    vert = None
    refs: list[RowRef] = []
    source_is_cloud = False

    if mentions_cloud:
        if packet.cloud is None:
            return []
        source_is_cloud = True
        ci = packet.cloud
        if ci.horiz_crs.kind == "unknown":
            status = _cloud_crs_status_clause(ci)
            if status is None:
                return []
            crs_msg, crs_key = status
            hdr_ref = _ref(ci.source.source_id, 1, "las_header")
            guide_line = _best_guide_line(packet.docs, {"laz", "header", "crs"})
            c_refs = (hdr_ref, *([_ref(guide_line.source.source_id, guide_line.line_no)] if guide_line else []))
            sent = f"The LAS header {crs_msg}."
            return [Fact("location", "LAS header CRS status", crs_key, "", c_refs,
                         sentence=sent, keys=_clean_keys(crs_key, "unknown"))]
        horiz = ci.horiz_crs
        vert = ci.vert_crs
        refs.append(_ref(ci.source.source_id, 1, "las_header"))
    elif mentions_raster:
        r_layer = None
        if packet.pair is not None:
            r_layer = packet.pair.upper
        elif packet.rasters:
            uniq = {(r.crs.epsg, r.crs.kind) for r in packet.rasters}
            if len(uniq) == 1:
                r_layer = packet.rasters[0]
        if r_layer is None:
            return []
        refs.append(_ref(r_layer.source.source_id, 1, "raster_info"))
        if r_layer.crs.kind == "unknown":
            sent = "The raster header does not define a recognized coordinate reference system (raster CRS is unknown)."
            return [Fact("location", "raster CRS status", "no CRS", "", tuple(refs),
                         sentence=sent, keys=_clean_keys("no CRS", "unknown"))]
        horiz = r_layer.crs
    elif mentions_zone:
        if not packet.zones or packet.zones_source is None:
            return []
        uniq = {(z.crs.epsg, z.crs.kind) for z in packet.zones}
        if len(uniq) != 1:
            return []
        z_crs = packet.zones[0].crs
        refs.append(_ref(packet.zones_source.source_id, 1, "feature"))
        if z_crs.kind == "unknown":
            sent = "The polygon layer does not define a recognized coordinate reference system (layer CRS is unknown)."
            return [Fact("location", "polygon layer CRS status", "no CRS", "", tuple(refs),
                         sentence=sent, keys=_clean_keys("no CRS", "unknown"))]
        horiz = z_crs
    else:
        # Generic (source-unspecified) CRS question: present spatial sources must agree (never borrow across conflict).
        if packet.cloud is not None:
            if packet.cloud.horiz_crs.kind == "unknown":
                if packet.pair is not None or any(r.crs.kind != "unknown" for r in packet.rasters):
                    return []
                status = _cloud_crs_status_clause(packet.cloud)
                if status is None:
                    return []
                crs_msg, crs_key = status
                sent = f"The LAS header {crs_msg}."
                return [Fact("location", "LAS header CRS status", crs_key, "",
                             (_ref(packet.cloud.source.source_id, 1, "las_header"),),
                             sentence=sent, keys=_clean_keys(crs_key, "unknown"))]
            if packet.pair is not None and packet.pair.crs.kind != "unknown":
                if packet.pair.crs.epsg != packet.cloud.horiz_crs.epsg:
                    return []
            source_is_cloud = True
            horiz = packet.cloud.horiz_crs
            vert = packet.cloud.vert_crs
            refs.append(_ref(packet.cloud.source.source_id, 1, "las_header"))
        elif packet.pair is not None:
            if packet.pair.crs.kind == "unknown":
                return []
            horiz = packet.pair.crs
            refs.append(_ref(packet.pair.upper.source.source_id, 1, "raster_info"))
        elif packet.rasters:
            uniq = {(r.crs.epsg, r.crs.kind) for r in packet.rasters}
            if len(uniq) != 1 or packet.rasters[0].crs.kind == "unknown":
                return []
            horiz = packet.rasters[0].crs
            refs.append(_ref(packet.rasters[0].source.source_id, 1, "raster_info"))

    if source_is_cloud and packet.metadata.xml_crs_ref is not None:
        refs.extend(_meta_ref(packet.metadata.xml_crs_ref))

    if horiz is None:
        return []

    h_code = f"EPSG:{horiz.epsg}" if horiz.epsg is not None else horiz.kind
    v_code = f"EPSG:{vert.epsg}" if (vert and vert.epsg is not None) else ""
    v_name = (vert.name if vert and vert.name else (packet.metadata.xml_vert_datum if source_is_cloud else ""))
    v_unit = (
        vert.unit_name
        if vert and vert.unit_name
        else ((packet.metadata.xml_vert_units if source_is_cloud else "") or horiz.unit_name)
    )
    h_unit = horiz.unit_name or (packet.metadata.xml_horiz_units if source_is_cloud else "") or "unknown"

    conv_note = (
        f"; 1 {h_unit} = {params.unit_to_metres.numerator}/{params.unit_to_metres.denominator} m"
        if params.unit_to_metres is not None
        else ""
    )
    bounds_note = ""
    if source_is_cloud and packet.cloud is not None:
        min_x, min_y, _, max_x, max_y, _ = packet.cloud.cloud.header.bounds
        bounds_note = (
            f"; header X range {fmt_round(min_x, 2)} to {fmt_round(max_x, 2)}, "
            f"Y range {fmt_round(min_y, 2)} to {fmt_round(max_y, 2)}"
        )

    clauses = [
        f"Horizontal CRS: {horiz.name} ({h_code}, {horiz.kind}, unit {h_unit}{conv_note}{bounds_note})."
    ]
    if v_name or v_code:
        v_part = f"{v_name} ({v_code})" if (v_name and v_code) else (v_code or v_name)
        clauses.append(f"Vertical CRS: {v_part} (unit {v_unit}).")

    if source_is_cloud and packet.cloud is not None and packet.cloud.wkt:
        has_compd, compd_epsg = wkt_compound_info(packet.cloud.wkt)
        if has_compd and compd_epsg is not None:
            clauses.append(f"Embedded COMPD_CS WKT defines compound authority EPSG:{compd_epsg}.")
        elif has_compd:
            clauses.append("Embedded COMPD_CS WKT defines no outer compound EPSG authority code.")

    sent = " ".join(clauses)
    return [
        Fact(
            "location",
            "horizontal and vertical CRS and units",
            f"{h_code} / {v_code}".strip(" /"),
            h_unit,
            tuple(refs),
            sentence=sent,
            keys=_clean_keys(h_code, v_code, h_unit, horiz.kind),
        )
    ]


def _facts_survey_dates(
    packet: ElevationPacket, params: QuestionParams, part: str, asettings: AnsweringSettings
) -> list[Fact]:
    meta = packet.metadata
    refs: list[RowRef] = []
    refs.extend(_meta_ref(meta.acq_ref))
    refs.extend(_meta_ref(meta.pub_ref))
    refs.extend(_meta_ref(meta.xml_pub_ref))
    created = packet.cloud.creation_date if packet.cloud is not None else None
    if created is not None and packet.cloud is not None:
        refs.append(_ref(packet.cloud.source.source_id, 1, "las_header"))
    if not (meta.acq_start or meta.pub_date or created):
        return []

    acq_window = f"{meta.acq_start} to {meta.acq_end}" if (meta.acq_start and meta.acq_end) else meta.acq_text
    span_note = f" ({meta.acq_text})" if (meta.acq_text and meta.acq_start) else ""
    parts_txt: list[str] = []
    keys: list[str] = []
    if acq_window:
        parts_txt.append(f"Survey metadata records collection dates {acq_window}{span_note}")
        if meta.acq_start:
            keys.append(meta.acq_start)
        if meta.acq_end:
            keys.append(meta.acq_end)
    if created is not None and packet.cloud is not None:
        c_iso = created.isoformat()
        parts_txt.append(
            f"LAS header creation date is {c_iso} (creation_year={packet.cloud.cloud.header.creation_year}, "
            f"creation_day={packet.cloud.cloud.header.creation_day})"
        )
        keys.append(c_iso)
    if meta.pub_date:
        parts_txt.append(f"catalogue publicationDate is {meta.pub_date}")
        keys.append(meta.pub_date)
    if meta.xml_pub_date and meta.xml_pub_date != meta.pub_date:
        parts_txt.append(f"XML metadata pubdate is {meta.xml_pub_date}")

    sent = "; ".join(parts_txt) + "."
    return [Fact("date", "survey collection, creation, and publication dates", acq_window or "unknown", "date",
                 tuple(refs), sentence=sent, keys=_clean_keys(*keys))]


def _facts_grid_diff(
    packet: ElevationPacket,
    params: QuestionParams,
    part: str,
    asettings: AnsweringSettings,
    get_analysis: Callable[[float | None, float | None], PairRasterAnalysis | None],
) -> list[Fact]:
    if packet.pair is None:
        return []
    pair = packet.pair
    tokens = tokenize(part)
    dec = params.decimals
    refs = (
        _ref(pair.upper.source.source_id, 1, "raster_bands"),
        _ref(pair.lower.source.source_id, 1, "raster_bands"),
    )

    thr = params.threshold
    analysis = get_analysis(thr, params.precision)
    if analysis is None:
        return []
    ts = analysis.tile
    px_m2 = _pixel_area_m2(packet, params)

    facts: list[Fact] = []

    # Sub-mode A: Area with upper-grid value and NoData lower-grid value (in hectares or m²)
    if ("hectare" in tokens or "hectares" in tokens or ("nodata" in tokens and "area" in tokens)) and px_m2 is not None:
        area_m2 = Fraction(ts.upper_no_lower) * px_m2
        area_ha = area_m2 / Fraction(10000)
        ha_s = fmt_round(area_ha, dec)
        m2_s = fmt_round(area_m2, dec)
        if ha_s is not None:
            sent = (
                f"{ts.upper_no_lower} cells hold a valid upper-grid elevation and NoData in the lower grid, "
                f"covering {ha_s} hectares ({m2_s} m²; {ts.valid_both} cells are valid in both grids and "
                f"{ts.nodata_excluded} of {ts.total_pixels} total cells are excluded as NoData)."
            )
            facts.append(Fact("location", "area with valid upper and NoData lower cells", ha_s, "ha", refs,
                              sentence=sent, keys=_clean_keys(ha_s, str(ts.upper_no_lower))))

    # Sub-mode B: Negative upper-minus-lower differences across tile
    if "negative" in tokens and ts.valid_both > 0:
        share = Decimal(ts.neg_diff_count * 100) / Decimal(ts.valid_both)
        share_s = fmt_round(share, dec)
        if share_s is not None:
            sent = (
                f"Across the tile, {ts.neg_diff_count} of {ts.valid_both} jointly valid pixels "
                f"({ts.nodata_excluded} NoData pixels excluded) have upper minus lower < 0, "
                f"or {share_s}% of jointly valid pixels."
            )
            facts.append(Fact("overview", "negative paired raster differences", ts.neg_diff_count, "count", refs,
                              sentence=sent, keys=_clean_keys(str(ts.neg_diff_count), f"{share_s}%")))

    # Sub-mode C: Jointly valid cells and threshold exceedance count (only when threshold is explicitly given)
    if thr is not None and ("both" in tokens or "least" in tokens or "threshold" in tokens or "exceed" in tokens or not facts):
        prec_note = f" at {fmt_exact(params.precision, 4)} comparison precision" if params.precision else ""
        u_lbl = params.threshold_unit or pair.crs.unit_name or "native units"
        sent = (
            f"{ts.valid_both} cells are valid in both aligned rasters ({ts.nodata_excluded} NoData cells "
            f"excluded out of {ts.total_pixels} total), and {ts.ge_threshold_count} of those jointly valid cells "
            f"have upper minus lower >= {fmt_exact(thr, 4)} {u_lbl}{prec_note}."
        )
        facts.append(Fact("overview", "jointly valid cells and threshold count", ts.ge_threshold_count, "count", refs,
                          sentence=sent, keys=_clean_keys(str(ts.valid_both), str(ts.ge_threshold_count))))

    # Sub-mode D: Declared GeoTIFF NoData tag check (directly inspected from TIFF header tag 42113)
    if not facts and bool(tokens & {"nodata", "zero"}):
        nd_l = pair.lower.image.nodata
        nd_u = pair.upper.image.nodata
        nd_l_lbl = "NaN" if (nd_l is None or math.isnan(nd_l)) else (fmt_exact(nd_l, 4) or str(nd_l))
        nd_u_lbl = "NaN" if (nd_u is None or math.isnan(nd_u)) else (fmt_exact(nd_u, 4) or str(nd_u))
        if nd_l is not None and not math.isnan(nd_l) and nd_l == 0.0:
            zero_cmp = "equal to numeric 0"
            nd_key = "NoData = 0"
        elif nd_l is None:
            zero_cmp = "no explicit GDAL NoData tag; only IEEE NaN cells are excluded"
            nd_key = "NaN"
        else:
            zero_cmp = "distinct from numeric 0"
            nd_key = nd_l_lbl
        sent = (
            f"The lower raster declares GDAL NoData = {nd_l_lbl} ({zero_cmp}) and the upper raster declares "
            f"GDAL NoData = {nd_u_lbl}; {ts.upper_no_lower} cells hold a valid upper value with NoData in the "
            f"lower grid ({ts.valid_both} cells are valid in both grids)."
        )
        facts.append(Fact("overview", "declared raster NoData value", nd_l_lbl, "", refs,
                          sentence=sent, keys=_clean_keys(nd_key, str(ts.upper_no_lower))))

    return facts


def _facts_zone_stats(
    packet: ElevationPacket,
    params: QuestionParams,
    part: str,
    asettings: AnsweringSettings,
    get_analysis: Callable[[float | None, float | None], PairRasterAnalysis | None],
) -> list[Fact]:
    if packet.pair is None or not packet.zones:
        return []
    part_zones = match_zones(part, packet.zones)
    if not part_zones:
        return []
    zone = part_zones[0]
    tokens = tokenize(part)
    dec = params.decimals
    thr = params.threshold
    analysis = get_analysis(thr, params.precision)
    if analysis is None:
        return []
    zi = analysis.zone_index(zone.name)
    if zi is None:
        return []
    zs: ZoneStats = analysis.zones[zi]
    px_m2 = _pixel_area_m2(packet, params)
    if px_m2 is None:
        return []
    refs = (
        _ref(zone.source.source_id, zone.feature_index, "feature"),
        _ref(packet.pair.upper.source.source_id, 1, "raster_bands"),
        _ref(packet.pair.lower.source.source_id, 1, "raster_bands"),
    )

    sel_area = Fraction(zs.valid_both) * px_m2

    # Sub-mode A: Mean height difference (raw, plus admissible filter if defined in guide; never emits threshold fact)
    if ("mean" in tokens or "average" in tokens) and zs.raw_mean is not None:
        mr_s = fmt_round(zs.raw_mean, dec)
        if zs.admissible_mean is not None and analysis.adm_low is not None and analysis.adm_high is not None:
            diff_before = zs.raw_mean - zs.admissible_mean
            ma_s = fmt_round(zs.admissible_mean, dec)
            df_s = fmt_round(diff_before, dec)
            df_abs = fmt_round(abs(diff_before), dec)
            adm_refs = (*refs, *_meta_ref(packet.admissible_ref))
            sent = (
                f"In {zone.name} ({zs.valid_both} valid pixels, {zs.nodata_excluded} NoData excluded), the raw mean "
                f"height difference is {mr_s} m, the mean after the {fmt_exact(analysis.adm_low, 2)} to "
                f"{fmt_exact(analysis.adm_high, 2)} m admissibility filter ({zs.admissible_count} pixels retained, "
                f"{zs.fail_admissible_count} excluded) is {ma_s} m, and their unrounded difference "
                f"(raw minus admissible) is {df_s} m (magnitude {df_abs} m)."
            )
            return [Fact("overview", "zone mean raw vs admissible height difference", df_s, "m", adm_refs,
                         sentence=sent, keys=_clean_keys(mr_s, ma_s, df_s))]
        if mr_s is not None:
            sent = (
                f"In {zone.name} ({zs.valid_both} valid pixels, {zs.nodata_excluded} NoData excluded), the mean "
                f"upper-minus-lower height difference is {mr_s} m."
            )
            return [Fact("overview", "zone mean height difference", mr_s, "m", refs,
                         sentence=sent, keys=_clean_keys(mr_s, str(zs.valid_both)))]
        return []

    # Sub-mode B: Raw maximum, admissibility exclusions, and admissible p95
    if bool(tokens & {"maximum", "max", "p95", "admissibility", "admissible"}) and zs.raw_max is not None:
        rmax_s = fmt_round(zs.raw_max, dec)
        if zs.admissible_p95 is not None and analysis.adm_low is not None and analysis.adm_high is not None:
            p95_s = fmt_round(zs.admissible_p95, dec)
            adm_refs = (*refs, *_meta_ref(packet.admissible_ref))
            sent = (
                f"In {zone.name} ({zs.valid_both} valid pixels, {zs.nodata_excluded} NoData excluded), the raw "
                f"maximum height difference is {rmax_s} m, {zs.fail_admissible_count} pixels fall outside the "
                f"{fmt_exact(analysis.adm_low, 2)} to {fmt_exact(analysis.adm_high, 2)} m admissible interval, "
                f"and the admissible 95th percentile (linear interpolation) is {p95_s} m."
            )
            return [Fact("overview", "zone raw max, admissibility count, and p95", p95_s, "m", adm_refs,
                         sentence=sent, keys=_clean_keys(rmax_s, str(zs.fail_admissible_count), p95_s))]
        rmin_s = fmt_round(zs.raw_min, dec) if zs.raw_min is not None else None
        if rmax_s is not None:
            sent = (
                f"In {zone.name} ({zs.valid_both} valid pixels, {zs.nodata_excluded} NoData excluded), the maximum "
                f"upper-minus-lower height difference is {rmax_s} m (minimum {rmin_s} m)."
            )
            return [Fact("overview", "zone maximum height difference", rmax_s, "m", refs,
                         sentence=sent, keys=_clean_keys(rmax_s))]
        return []

    # Sub-mode C: Vector geometry area vs centre-selected raster support area (when no threshold is given)
    if (
        thr is None
        and bool(tokens & {"area", "areas"})
        and bool(tokens & {"selected", "pixel", "pixels", "raster", "support"})
    ):
        if zone.geom_area_m2 is None:
            return []
        g_dec = Decimal(str(zone.geom_area_m2))
        s_dec = Decimal(sel_area.numerator) / Decimal(sel_area.denominator)
        diff_signed = g_dec - s_dec
        g_s = fmt_round(g_dec, dec)
        s_s = fmt_round(s_dec, dec)
        s_ex = fmt_exact(sel_area, 4)
        d_abs = fmt_round(abs(diff_signed), dec)
        d_sgn = fmt_round(diff_signed, dec)
        crs_note = ""
        if zone.crs.epsg is not None and packet.pair.crs.epsg is not None:
            if zone.crs.epsg == packet.pair.crs.epsg:
                crs_note = f" Both polygon and raster layers use CRS EPSG:{packet.pair.crs.epsg}."
            else:
                crs_note = f" Polygon CRS is EPSG:{zone.crs.epsg} vs raster CRS EPSG:{packet.pair.crs.epsg}."
        sent = (
            f"For {zone.name}, the vector geometry area is {g_s} m² and the centre-selected raster support area "
            f"is {s_s} m² (exact {s_ex} m², {zs.valid_both} valid pixels, {zs.nodata_excluded} NoData excluded); "
            f"their difference is {d_sgn} m² (magnitude {d_abs} m²).{crs_note}"
        )
        return [Fact("location", "vector area vs selected raster area", d_abs, "m²", refs,
                     sentence=sent, keys=_clean_keys(g_s, s_s, d_abs))]

    # Sub-mode D: Qualifying area and share >= threshold (ONLY when an explicit threshold is given!)
    if thr is None:
        return []
    ge_area = Fraction(zs.ge_threshold_count) * px_m2
    ge_share = (Decimal(zs.ge_threshold_count * 100) / Decimal(zs.valid_both)) if zs.valid_both else None
    ge_area_s = fmt_round(ge_area, dec)
    ge_area_ex = fmt_exact(ge_area, 4)
    share_s = fmt_round(ge_share, dec) if ge_share is not None else None
    thr_s = fmt_exact(thr, 4)
    if ge_area_s is None or share_s is None:
        return []

    # When the polygon has an interior hole and the question mentions holes, report both net zone and hole stats.
    if zone.hole_areas_m2 and bool(tokens & {"hole", "holes"}):
        hole_geom_s = fmt_round(sum(zone.hole_areas_m2), dec)
        hole_ge_area = Fraction(zs.hole_ge_threshold_count) * px_m2
        hole_ge_s = fmt_round(hole_ge_area, dec)
        hole_ge_ex = fmt_exact(hole_ge_area, 4)
        if hole_geom_s is not None and hole_ge_s is not None:
            sent = (
                f"In {zone.name} (interior hole excluded), {zs.ge_threshold_count} of {zs.valid_both} valid "
                f"centre-selected pixels ({zs.nodata_excluded} NoData excluded) meet >= {thr_s} m, covering "
                f"{ge_area_s} m² (exact {ge_area_ex} m², {share_s}%). The excluded interior hole has geometric "
                f"area {hole_geom_s} m² and contains {zs.hole_valid_pixels} valid pixels, of which "
                f"{zs.hole_ge_threshold_count} meet >= {thr_s} m ({hole_ge_s} m², exact {hole_ge_ex} m²)."
            )
            return [Fact("location", "zone threshold area and excluded hole summary", ge_area_s, "m²", refs,
                         sentence=sent, keys=_clean_keys(ge_area_s, hole_geom_s, hole_ge_s, f"{share_s}%"))]

    hole_note = " (with interior hole excluded)" if zone.hole_areas_m2 else ""
    sent = (
        f"In {zone.name}{hole_note}, {zs.ge_threshold_count} of {zs.valid_both} valid centre-selected pixels "
        f"({zs.nodata_excluded} NoData excluded) have upper-minus-lower difference >= {thr_s} m, covering "
        f"{ge_area_s} m² (exact {ge_area_ex} m²), or {share_s}% of the selected support."
    )
    primary_keys = (
        _clean_keys(f"{share_s}%", ge_area_s)
        if ("percentage" in tokens or "percent" in tokens or "share" in tokens)
        else _clean_keys(ge_area_s, f"{share_s}%", ge_area_ex)
    )
    return [Fact("location", "zone qualifying threshold area and share", ge_area_s, "m²", refs,
                 sentence=sent, keys=primary_keys)]


def _facts_zone_compare(
    packet: ElevationPacket,
    params: QuestionParams,
    part: str,
    asettings: AnsweringSettings,
    get_analysis: Callable[[float | None, float | None], PairRasterAnalysis | None],
) -> list[Fact]:
    if packet.pair is None or len(packet.zones) < 2:
        return []
    tokens = tokenize(part)
    dec = params.decimals
    thr = params.threshold
    analysis = get_analysis(thr, params.precision)
    px_m2 = _pixel_area_m2(packet, params)
    if analysis is None or px_m2 is None:
        return []
    part_zones = match_zones(part, packet.zones)
    raster_refs = (
        _ref(packet.pair.upper.source.source_id, 1, "raster_bands"),
        _ref(packet.pair.lower.source.source_id, 1, "raster_bands"),
    )

    # Sub-mode A: Two named zones compared on admissible p95 (and optional threshold area)
    if len(part_zones) >= 2 and bool(tokens & {"p95", "admissible", "admissibility"}):
        za, zb = part_zones[0], part_zones[1]
        ia, ib = analysis.zone_index(za.name), analysis.zone_index(zb.name)
        if ia is None or ib is None:
            return []
        sa, sb = analysis.zones[ia], analysis.zones[ib]
        if sa.admissible_p95 is None or sb.admissible_p95 is None:
            return []
        pa_s, pb_s = fmt_round(sa.admissible_p95, dec), fmt_round(sb.admissible_p95, dec)
        if sa.admissible_p95 > sb.admissible_p95:
            p95_cmp = f"{za.name} is higher"
            p95_val = za.name
        elif sb.admissible_p95 > sa.admissible_p95:
            p95_cmp = f"{zb.name} is higher"
            p95_val = zb.name
        else:
            p95_cmp = "both zones tie"
            p95_val = "tie"
        refs = (
            _ref(za.source.source_id, za.feature_index, "feature"),
            _ref(zb.source.source_id, zb.feature_index, "feature"),
            *raster_refs,
        )
        if thr is not None:
            area_a = Fraction(sa.ge_threshold_count) * px_m2
            area_b = Fraction(sb.ge_threshold_count) * px_m2
            aa_s, ab_s = fmt_round(area_a, dec), fmt_round(area_b, dec)
            if area_a > area_b:
                area_cmp = f"{za.name} is greater"
            elif area_b > area_a:
                area_cmp = f"{zb.name} is greater"
            else:
                area_cmp = "both zones tie"
            sent = (
                f"Comparing {za.name} and {zb.name}: admissible 95th-percentile height difference is "
                f"{pa_s} m ({za.name}) vs {pb_s} m ({zb.name}), so {p95_cmp}; at >= {fmt_exact(thr, 4)} m, "
                f"qualifying area is {aa_s} m² ({za.name}) vs {ab_s} m² ({zb.name}), so {area_cmp}."
            )
            return [Fact("overview", "two-zone p95 and threshold area comparison", p95_val, "", refs,
                         sentence=sent, keys=_clean_keys(pa_s, pb_s, aa_s, ab_s))]
        sent = (
            f"Comparing {za.name} and {zb.name}: admissible 95th-percentile height difference is "
            f"{pa_s} m ({za.name}) vs {pb_s} m ({zb.name}), so {p95_cmp}."
        )
        return [Fact("overview", "two-zone p95 comparison", p95_val, "m", refs,
                     sentence=sent, keys=_clean_keys(pa_s, pb_s))]

    # Sub-mode B: Two named zones combined threshold coverage (sum, distinct union, and overlap)
    if len(part_zones) >= 2:
        if thr is None:
            return []
        za, zb = part_zones[0], part_zones[1]
        ia, ib = analysis.zone_index(za.name), analysis.zone_index(zb.name)
        if ia is None or ib is None:
            return []
        cnt_a = analysis.zones[ia].ge_threshold_count
        cnt_b = analysis.zones[ib].ge_threshold_count
        ov_cnt = analysis.overlap_ge(ia, ib)
        un_cnt = analysis.union_ge(ia, ib)
        sum_area = Fraction(cnt_a + cnt_b) * px_m2
        union_area = Fraction(un_cnt) * px_m2
        ov_area = Fraction(ov_cnt) * px_m2
        aa_s = fmt_round(Fraction(cnt_a) * px_m2, dec)
        ab_s = fmt_round(Fraction(cnt_b) * px_m2, dec)
        sum_s = fmt_round(sum_area, dec)
        union_s = fmt_round(union_area, dec)
        ov_s = fmt_round(ov_area, dec)
        refs = (
            _ref(za.source.source_id, za.feature_index, "feature"),
            _ref(zb.source.source_id, zb.feature_index, "feature"),
            *raster_refs,
        )
        ov_clause = (
            f"the zones share {ov_s} m² ({ov_cnt} qualifying pixels in both zones)"
            if ov_cnt > 0
            else "the zones share 0 m² (0 qualifying pixels in common)"
        )
        sent = (
            f"At >= {fmt_exact(thr, 4)} m, {za.name} covers {aa_s} m² and {zb.name} covers {ab_s} m²; "
            f"their summed area is {sum_s} m², their distinct union is {union_s} m² (exact {fmt_exact(union_area, 4)} m²), "
            f"and {ov_clause}."
        )
        return [Fact("location", "two-zone threshold sum, union, and overlap", union_s, "m²", refs,
                     sentence=sent, keys=_clean_keys(sum_s, union_s, ov_s))]

    # Sub-mode C: Rank all zones by threshold share (requires explicit threshold)
    if thr is None:
        return []
    ranked = []
    for z, zs in zip(packet.zones, analysis.zones):
        if zs.valid_both <= 0:
            continue
        share = Decimal(zs.ge_threshold_count * 100) / Decimal(zs.valid_both)
        area = Fraction(zs.ge_threshold_count) * px_m2
        ranked.append((share, area, z, zs))
    if not ranked:
        return []
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    top_share, top_area, top_z, _ = ranked[0]
    top_sh_s = fmt_round(top_share, dec)
    top_ar_s = fmt_round(top_area, dec)
    board = "; ".join(f"{z.name} {fmt_round(sh, dec)}% ({fmt_round(ar, dec)} m²)" for sh, ar, z, _ in ranked)
    refs = (_ref(top_z.source.source_id, top_z.feature_index, "feature"), *raster_refs)
    sent = (
        f"Ordering all {len(ranked)} zones by share at >= {fmt_exact(thr, 4)} m, "
        f"{top_z.name} leads at {top_sh_s}% with qualifying area {top_ar_s} m² "
        f"(all zones: {board})."
    )
    return [Fact("overview", "zone ranking by threshold share", top_z.name, "%", refs,
                 sentence=sent, keys=_clean_keys(top_z.name, f"{top_sh_s}%", top_ar_s))]


def _facts_zone_budget(
    packet: ElevationPacket,
    params: QuestionParams,
    part: str,
    asettings: AnsweringSettings,
    get_analysis: Callable[[float | None, float | None], PairRasterAnalysis | None],
) -> list[Fact]:
    if not packet.costs or params.budget is None:
        return []
    budget = params.budget
    dec = params.decimals
    part_zones = match_zones(part, packet.zones)
    cost_by_name: dict[str, CostEntry] = {c.zone_name.lower(): c for c in packet.costs}

    # Sub-mode A: Check a specific named pair against budget (no threshold required)
    if len(part_zones) >= 2:
        za, zb = part_zones[0], part_zones[1]
        ca = cost_by_name.get(za.name.lower())
        cb = cost_by_name.get(zb.name.lower())
        if ca is None or cb is None:
            return []
        total = ca.cost + cb.cost
        diff = total - budget
        tot_s = fmt_round(total, dec)
        bud_s = fmt_exact(budget, dec)
        refs = (
            _ref(ca.source.source_id, ca.row_index, "row"),
            _ref(cb.source.source_id, cb.row_index, "row"),
        )
        if diff > 0:
            over_s = fmt_round(diff, dec)
            sent = (
                f"{za.name} ({fmt_round(ca.cost, dec)}) plus {zb.name} ({fmt_round(cb.cost, dec)}) totals "
                f"{tot_s}, exceeding the {bud_s} budget by {over_s}."
            )
            return [Fact("overview", "named pair budget check", tot_s, "", refs,
                         sentence=sent, keys=_clean_keys(tot_s, over_s))]
        under_s = fmt_round(-diff, dec)
        sent = (
            f"{za.name} ({fmt_round(ca.cost, dec)}) plus {zb.name} ({fmt_round(cb.cost, dec)}) totals "
            f"{tot_s}, remaining within the {bud_s} budget with {under_s} unused."
        )
        return [Fact("overview", "named pair budget check", tot_s, "", refs,
                     sentence=sent, keys=_clean_keys(tot_s, under_s))]

    # Sub-mode B: Optimal pair within budget maximizing distinct union >= threshold area (threshold REQUIRED!)
    if packet.pair is None or len(packet.zones) < 2 or params.threshold is None:
        return []
    thr = params.threshold
    analysis = get_analysis(thr, params.precision)
    px_m2 = _pixel_area_m2(packet, params)
    if analysis is None or px_m2 is None:
        return []

    feasible: list[tuple[int, Decimal, CostEntry, CostEntry, ZoneFeature, ZoneFeature]] = []
    for i in range(len(packet.zones)):
        za = packet.zones[i]
        ca = cost_by_name.get(za.name.lower())
        ia = analysis.zone_index(za.name)
        if ca is None or ia is None:
            continue
        for j in range(i + 1, len(packet.zones)):
            zb = packet.zones[j]
            cb = cost_by_name.get(zb.name.lower())
            ib = analysis.zone_index(zb.name)
            if cb is None or ib is None:
                continue
            c_sum = ca.cost + cb.cost
            if c_sum <= budget:
                u_cnt = analysis.union_ge(ia, ib)
                feasible.append((u_cnt, c_sum, ca, cb, za, zb))
    if not feasible:
        return []
    feasible.sort(key=lambda item: (item[0], -item[1]), reverse=True)
    u_cnt, c_sum, ca, cb, za, zb = feasible[0]
    u_area = Fraction(u_cnt) * px_m2
    cost_s = fmt_round(c_sum, dec)
    area_s = fmt_round(u_area, dec)
    area_ex = fmt_exact(u_area, 4)
    refs = (
        _ref(ca.source.source_id, ca.row_index, "row"),
        _ref(cb.source.source_id, cb.row_index, "row"),
        _ref(za.source.source_id, za.feature_index, "feature"),
    )
    sent = (
        f"Within the {fmt_exact(budget, dec)} budget, the highest-coverage pair is {za.name} and {zb.name}: "
        f"combined cost {cost_s} ({fmt_round(ca.cost, dec)} + {fmt_round(cb.cost, dec)}), yielding a deduplicated "
        f"union area at >= {fmt_exact(thr, 4)} m of {area_s} m² (exact {area_ex} m², {u_cnt} unique pixels)."
    )
    return [Fact("overview", "optimal budget pair union coverage", area_s, "m²", refs,
                 sentence=sent, keys=_clean_keys(za.name, zb.name, cost_s, area_s))]


def facts_of(
    kind: str,
    packet: ElevationPacket,
    params: QuestionParams,
    part: str,
    asettings: AnsweringSettings,
    get_analysis: Callable[[float | None, float | None], PairRasterAnalysis | None],
    limit: int,
) -> list[Fact]:
    if kind == "cloud_overview":
        return _facts_cloud_overview(packet, params, part, asettings)[:limit]
    if kind == "crs_units":
        return _facts_crs_units(packet, params, part, asettings)[:limit]
    if kind == "survey_dates":
        return _facts_survey_dates(packet, params, part, asettings)[:limit]
    if kind == "grid_diff":
        return _facts_grid_diff(packet, params, part, asettings, get_analysis)[:limit]
    if kind == "zone_stats":
        return _facts_zone_stats(packet, params, part, asettings, get_analysis)[:limit]
    if kind == "zone_compare":
        return _facts_zone_compare(packet, params, part, asettings, get_analysis)[:limit]
    if kind == "zone_budget":
        return _facts_zone_budget(packet, params, part, asettings, get_analysis)[:limit]
    return []
