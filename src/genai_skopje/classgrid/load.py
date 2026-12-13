"""Loader and lazy-cached dataset model for classified rasters with vector boundaries (`classgrid`)."""

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.classgrid.geometry import (
    BBox,
    ClassSummary,
    CoverageResult,
    CrsInfo,
    PolygonRings,
    TransitionSummary,
    bbox_intersects,
    compute_class_summary,
    compute_coverage,
    compute_transitions,
    crs_compatible,
    crs_info_for_geojson,
    crs_info_for_raster,
    flatten_geojson_polygons,
    grids_match,
    polygons_bbox,
    raster_bbox,
    scanline_spans,
)
from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.geotiff import RasterImage, open_raster
from genai_skopje.readers.tiff import byte_source, read_header, read_ifd

_TIFF_DATETIME_TAG = 306  # TIFF 6.0 standard DateTime tag
_GDAL_METADATA_TAG = 42112  # GDAL standard XML metadata tag
_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_BARE_YEAR_RE = re.compile(r"^\s*((?:19|20)\d{2})\s*$")
_ISO_DATE_RE = re.compile(
    r"^\s*((?:19|20)\d{2})[-/:](\d{2})[-/:](\d{2})"
    r"(?:[T\s]+(\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?))?\s*$"
)
_MDY_DATE_RE = re.compile(r"^\s*([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+((?:19|20)\d{2})\s*$")
_DMY_DATE_RE = re.compile(r"^\s*(\d{1,2})\s+([A-Za-z]{3,9})\.?,?\s+((?:19|20)\d{2})\s*$")
_CTIME_DATE_RE = re.compile(r"^\s*(?:[A-Za-z]{3}\s+)?([A-Za-z]{3})\s+(\d{1,2})\s+\d{2}:\d{2}:\d{2}\s+((?:19|20)\d{2})\s*$")
_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_TILE_ID_RE = re.compile(r"^[NS]\d{2}[EW]\d{3}$")
_VERSION_VAL_RE = re.compile(r"^(?:[A-Za-z]\d+\.\d+(?:\.\d+)*|\d+\.\d+(?:\.\d+)*|[vVrR]\d+)$")
_GRID_DEG_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[x×by-]+\s*(\d{1,2})\s*(?:[- ]?deg(?:ree)?s?)", re.I)
_LEGEND_LINE_RE = re.compile(r"^\s*(-?\d{1,9})\s*[:=\-]?\s+([A-Za-z][^\r\n]{0,120}?)\s*$")
_TIF_SUFFIXES = frozenset({".tif", ".tiff"})
_DOC_SUFFIXES = frozenset({".md", ".txt"})
_TABLE_SUFFIXES = frozenset({".csv", ".tsv", ".xlsx", ".ods", ".sqlite", ".db", ".gpkg"})


class ClassGridError(Exception):
    """Raised when the question's sources do not form a readable classified-raster dataset."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def safe_int(text: str, max_digits: int = 18) -> int | None:
    """Parses a bounded ASCII decimal integer (optional leading sign); returns None otherwise."""
    s = text.strip()
    if not s:
        return None
    neg = s[0] == "-"
    digits = s[1:] if s[0] in ("+", "-") else s
    if not digits or len(digits) > max_digits or not (digits.isascii() and digits.isdecimal()):
        return None
    val = int(digits)
    return -val if neg else val


@dataclass(frozen=True)
class RasterLayer:
    source: Source
    path: Path
    image: RasterImage
    crs_info: CrsInfo
    bbox: BBox
    metadata: Mapping[str, str]
    legend: Mapping[int, str]
    legend_source_id: str
    reference_year: int | None
    period_start: str
    period_end: str
    production_key: str
    production_stamp: str
    version_tag: str
    tile_id: str
    grid_step_deg: int | None


@dataclass(frozen=True)
class BoundaryFeature:
    source: Source
    feature_index: int  # 1-based for Feature(index) locator
    display_name: str
    properties: Mapping[str, str]
    polygons: tuple[PolygonRings, ...]
    bbox: BBox
    crs_info: CrsInfo


@dataclass(frozen=True)
class MetaDoc:
    source: Source
    data: Mapping[str, object]


@dataclass(frozen=True)
class TextDoc:
    source: Source
    lines: tuple[str, ...]  # 0-indexed; line number is index + 1


@dataclass(frozen=True)
class SourceInventory:
    """Verified inventory of what data kinds are present across `question.source_ids`."""
    raster_count: int
    boundary_count: int
    has_line_or_point_vector: bool
    has_tabular_source: bool
    has_population_source: bool
    has_confidence_band: bool
    has_quality_raster: bool


@dataclass
class ClassGridDataset:
    """Loaded classified-raster dataset with lazy caches for pixel stats, transitions, and coverage."""
    sources: Mapping[str, Source]
    rasters: tuple[RasterLayer, ...]
    boundaries: tuple[BoundaryFeature, ...]
    meta_docs: tuple[MetaDoc, ...]
    text_docs: tuple[TextDoc, ...]
    inventory: SourceInventory
    reader_settings: ReaderSettings
    _spans_cache: dict[tuple[str, str], list[list[tuple[int, int]]]] = field(default_factory=dict)
    _stats_cache: dict[tuple[str, str | None], ClassSummary] = field(default_factory=dict)
    _trans_cache: dict[tuple[str, str, str | None], TransitionSummary] = field(default_factory=dict)
    _cov_cache: dict[tuple[str, str], CoverageResult] = field(default_factory=dict)

    def boundary_key(self, boundary: BoundaryFeature) -> str:
        return f"{boundary.source.source_id}#{boundary.feature_index}"

    def overlapping_rasters(self, boundary: BoundaryFeature) -> list[RasterLayer]:
        """Rasters whose CRS is compatible with `boundary` and whose extent overlaps `boundary.bbox`."""
        return [
            r for r in self.rasters
            if crs_compatible(r.crs_info, boundary.crs_info) and bbox_intersects(r.bbox, boundary.bbox)
        ]

    def spans_for(self, raster: RasterLayer, boundary: BoundaryFeature) -> list[list[tuple[int, int]]]:
        key = (raster.source.source_id, self.boundary_key(boundary))
        cached = self._spans_cache.get(key)
        if cached is not None:
            return cached
        spans = scanline_spans(boundary.polygons, raster.image.width, raster.image.height, raster.image.transform)
        self._spans_cache[key] = spans
        return spans

    def class_summary(self, raster: RasterLayer, boundary: BoundaryFeature | None) -> ClassSummary:
        bkey = self.boundary_key(boundary) if boundary is not None else None
        key = (raster.source.source_id, bkey)
        cached = self._stats_cache.get(key)
        if cached is not None:
            return cached
        spans = self.spans_for(raster, boundary) if boundary is not None else None
        inp = Input.from_path(raster.path, raster.source.original_file)
        with byte_source(inp, self.reader_settings, self.reader_settings.max_raster_memory_bytes) as bs:
            summary = compute_class_summary(bs, raster.image, raster.crs_info, spans)
        self._stats_cache[key] = summary
        return summary

    def transition_summary(self, older: RasterLayer, newer: RasterLayer,
                           boundary: BoundaryFeature | None) -> TransitionSummary | None:
        if not grids_match(older.image, newer.image):
            return None
        bkey = self.boundary_key(boundary) if boundary is not None else None
        key = (older.source.source_id, newer.source.source_id, bkey)
        cached = self._trans_cache.get(key)
        if cached is not None:
            return cached
        spans = self.spans_for(older, boundary) if boundary is not None else None
        inp_a = Input.from_path(older.path, older.source.original_file)
        inp_b = Input.from_path(newer.path, newer.source.original_file)
        with byte_source(inp_a, self.reader_settings, self.reader_settings.max_raster_memory_bytes) as bs_a:
            with byte_source(inp_b, self.reader_settings, self.reader_settings.max_raster_memory_bytes) as bs_b:
                summary = compute_transitions(bs_a, older.image, bs_b, newer.image, older.crs_info, spans)
        self._trans_cache[key] = summary
        return summary

    def coverage(self, boundary: BoundaryFeature, raster: RasterLayer) -> CoverageResult | None:
        if not crs_compatible(boundary.crs_info, raster.crs_info):
            return None
        key = (self.boundary_key(boundary), raster.source.source_id)
        cached = self._cov_cache.get(key)
        if cached is not None:
            return cached
        res = compute_coverage(boundary.polygons, boundary.bbox, raster.bbox, boundary.crs_info)
        self._cov_cache[key] = res
        return res


_DATASET_CACHE: dict[tuple, ClassGridDataset] = {}
_DATASET_CACHE_SIZE = 8


def _suffix_of(source: Source) -> str:
    return (Path(source.original_file).suffix or Path(source.file).suffix).lower()


def _parse_gdal_metadata(raw_xml: str, max_chars: int) -> dict[str, str]:
    if not raw_xml or len(raw_xml) > max_chars:
        return {}
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError:
        return {}
    items: dict[str, str] = {}
    for elem in root.iter():
        if elem.tag.lower().endswith("item"):
            name = elem.attrib.get("name")
            if isinstance(name, str) and name.strip() and elem.text is not None:
                items[name.strip()] = elem.text.strip()
    return items


def _parse_legend_text(text: str, max_digits: int) -> dict[int, str]:
    legend: dict[int, str] = {}
    for line in text.splitlines():
        m = _LEGEND_LINE_RE.match(line)
        if m is None:
            continue
        code = safe_int(m.group(1), max_digits)
        label = " ".join(m.group(2).split())
        if code is not None and label:
            legend[code] = label
    return legend


def parse_bare_year(text: str) -> int | None:
    """Returns a 4-digit year (1900..2099) if `text` is solely a bare year value."""
    if len(text) > 16:
        return None
    m = _BARE_YEAR_RE.match(text)
    if m is None:
        return None
    val = safe_int(m.group(1), 4)
    return val if val is not None and 1900 <= val <= 2099 else None


def parse_date_value(text: str) -> tuple[int, int, int, bool] | None:
    """Detects a full date/datetime value purely from its format; returns `(year, month, day, has_time)`."""
    if not text or len(text) > 64:
        return None
    s = text.strip()
    m = _ISO_DATE_RE.match(s)
    if m is not None:
        y = safe_int(m.group(1), 4)
        mo = safe_int(m.group(2), 2)
        d = safe_int(m.group(3), 2)
        if y is not None and mo is not None and d is not None and 1 <= mo <= 12 and 1 <= d <= 31:
            return (y, mo, d, m.group(4) is not None)
    m = _CTIME_DATE_RE.match(s)
    if m is not None:
        mo = _MONTH_MAP.get(m.group(1).lower()[:3])
        d = safe_int(m.group(2), 2)
        y = safe_int(m.group(3), 4)
        if mo is not None and d is not None and y is not None and 1 <= d <= 31:
            return (y, mo, d, True)
    m = _MDY_DATE_RE.match(s)
    if m is not None:
        mo = _MONTH_MAP.get(m.group(1).lower()[:3])
        d = safe_int(m.group(2), 2)
        y = safe_int(m.group(3), 4)
        if mo is not None and d is not None and y is not None and 1 <= d <= 31:
            return (y, mo, d, False)
    m = _DMY_DATE_RE.match(s)
    if m is not None:
        d = safe_int(m.group(1), 2)
        mo = _MONTH_MAP.get(m.group(2).lower()[:3])
        y = safe_int(m.group(3), 4)
        if mo is not None and d is not None and y is not None and 1 <= d <= 31:
            return (y, mo, d, False)
    return None


def looks_like_place_name(val: str) -> bool:
    """Data-driven value heuristic: True for human-readable boundary/place names, False for IDs/codes/URLs/dates."""
    s = val.strip()
    if len(s) < 3 or len(s) > 80:
        return False
    low = s.lower()
    if low.startswith(("http://", "https://", "www.")) or "@" in s or "/" in s or "\\" in s:
        return False
    if parse_bare_year(s) is not None or parse_date_value(s) is not None:
        return False
    letters = sum(1 for ch in s if ch.isalpha())
    if letters < 2:
        return False
    # Reject short all-uppercase codes/acronyms (e.g. ZAF, ADM2, W01) and single-token alphanumeric IDs.
    if s.isupper() and len(s) <= 5:
        return False
    if " " not in s and any(ch.isdigit() for ch in s):
        return False
    # Reject values with mostly digits/hex or code separators (e.g. ZAF-ADM2-12345).
    digits = sum(1 for ch in s if ch.isdigit())
    if digits > 0 and digits >= letters:
        return False
    return True


def _extract_year(text: str) -> int | None:
    m = _YEAR_RE.search(text)
    if m is None:
        return None
    val = safe_int(m.group(1), 4)
    return val if val is not None and 1900 <= val <= 2099 else None


def _extract_grid_step(meta: Mapping[str, str]) -> int | None:
    for val in meta.values():
        if len(val) > 120:
            continue
        m = _GRID_DEG_RE.search(val)
        if m is not None and m.group(1) == m.group(2):
            step = safe_int(m.group(1), 2)
            if step is not None and 1 <= step <= 90:
                return step
    return None


def _read_text_safe(path: Path, max_bytes: int, encodings: Sequence[str]) -> str | None:
    size = path.stat().st_size
    if size > max_bytes:
        raise ClassGridError("doc_too_large")
    raw = path.read_bytes()
    for enc in encodings:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ClassGridError("doc_encoding")


def _extract_json_crs_hint(obj: Mapping[str, object]) -> str | None:
    crs_obj = obj.get("crs")
    if isinstance(crs_obj, str):
        return crs_obj
    if isinstance(crs_obj, dict):
        props = crs_obj.get("properties")
        if isinstance(props, dict):
            name = props.get("name")
            if isinstance(name, str):
                return name
            code = props.get("code")
            if isinstance(code, (int, str)) and not isinstance(code, bool):
                return f"EPSG:{code}"
    return None


def _pick_display_name(props: Mapping[str, str], index: int) -> str:
    """Picks a human-readable display name from feature properties using value shape, never schema key names."""
    candidates = [v.strip() for v in props.values() if looks_like_place_name(v)]
    if candidates:
        # Prefer multi-word or mixed-case human labels over single short tokens.
        candidates.sort(key=lambda s: (not (" " in s), not any(c.islower() for c in s), len(s)))
        return candidates[0]
    for v in props.values():
        sv = v.strip()
        if sv and not sv.isdigit() and len(sv) > 3:
            return sv
    return f"Feature {index}"


def _legend_from_meta_docs(raster_stem: str, raster_name: str, single_raster: bool,
                           meta_docs: Sequence[MetaDoc], max_digits: int) -> tuple[dict[int, str], str]:
    """Reads a raster's class legend from a companion JSON metadata file when not embedded in TIFF tags.

    Only accepts a legend that explicitly belongs to this raster (by raster key/filename, or when there is a single
    raster and a top-level integer-code mapping in the metadata document).
    """
    for doc in meta_docs:
        data = doc.data
        # Explicit per-raster legend map: any container dict keyed by raster filename or stem
        for container in data.values():
            if not isinstance(container, dict):
                continue
            for rkey in (raster_name, raster_stem):
                entry = container.get(rkey)
                if isinstance(entry, dict):
                    parsed = _parse_legend_dict(entry, max_digits)
                    if len(parsed) >= 2:
                        return parsed, doc.source.source_id
                    for sub in entry.values():
                        if isinstance(sub, dict):
                            parsed = _parse_legend_dict(sub, max_digits)
                            if len(parsed) >= 2:
                                return parsed, doc.source.source_id
        # Single-raster or explicitly scoped dataset metadata with top-level integer-code mapping
        matches_target = any(
            isinstance(v, str) and (v == raster_name or Path(v).stem == raster_stem)
            for v in data.values()
        )
        if matches_target or single_raster:
            for val in data.values():
                if isinstance(val, dict):
                    parsed = _parse_legend_dict(val, max_digits)
                    if len(parsed) >= 2:
                        return parsed, doc.source.source_id
    return {}, ""


def _parse_legend_dict(raw: Mapping[object, object], max_digits: int) -> dict[int, str]:
    out: dict[int, str] = {}
    for k, v in raw.items():
        if not isinstance(v, str) or not v.strip():
            continue
        code = safe_int(str(k), max_digits)
        if code is not None:
            out[code] = " ".join(v.split())
    return out


def _legend_from_text_docs(raster_stem: str, single_raster: bool, text_docs: Sequence[TextDoc],
                           max_digits: int) -> tuple[dict[int, str], str]:
    """Reads an explicit legend block from a companion text/markdown doc tied to this raster."""
    for doc in text_docs:
        joined = "\n".join(doc.lines)
        if not single_raster and raster_stem.lower() not in joined.lower():
            continue
        in_legend = False
        collected: dict[int, str] = {}
        for line in doc.lines:
            low = line.strip().lower()
            if not low:
                if in_legend and collected:
                    break
                continue
            if "legend" in low or "class code" in low or "classification value" in low:
                in_legend = True
                continue
            if in_legend:
                m = _LEGEND_LINE_RE.match(line)
                if m is not None:
                    code = safe_int(m.group(1), max_digits)
                    label = " ".join(m.group(2).split())
                    if code is not None and label:
                        collected[code] = label
                elif collected:
                    break
        if len(collected) >= 2:
            return collected, doc.source.source_id
    return {}, ""


def _meta_has_population_keys(meta_docs: Sequence[MetaDoc], boundaries: Sequence[BoundaryFeature],
                              pop_words: Sequence[str]) -> bool:
    for b in boundaries:
        for k in b.properties:
            kl = k.lower()
            if any(w in kl for w in pop_words):
                return True
    for doc in meta_docs:
        for k in doc.data:
            kl = str(k).lower()
            if any(w in kl for w in pop_words):
                return True
    return False


def _interpret_raster_metadata(
    meta: Mapping[str, str],
    tags: Mapping[int, object],
    filename: str,
    std_datetime_keys: Sequence[str],
    conf_words: Sequence[str],
    max_digits: int,
) -> tuple[dict[int, str], bool, int | None, str, str, str, str, str, str, int | None]:
    """Extracts raster legend, dates, version, tile ID, and grid step purely from `(key, value)` formats."""
    legend: dict[int, str] = {}
    legend_key: str | None = None
    for k, v in meta.items():
        parsed = _parse_legend_text(v, max_digits)
        if len(parsed) >= 2:
            legend = parsed
            legend_key = k
            break

    conf_set = set(conf_words)
    std_dt_set = {k.lower() for k in std_datetime_keys} | {"datetime"}
    is_quality = False
    version_tag = ""
    tile_id = ""
    bare_years: list[tuple[str, str, int]] = []
    date_entries: list[tuple[str, str, int, int, int, bool]] = []

    for k, v in meta.items():
        if k == legend_key:
            continue
        sv = v.strip()
        if not sv:
            continue
        if len(sv) <= 40:
            val_toks = set(re.findall(r"[a-z]+", sv.lower()))
            if val_toks & conf_set:
                is_quality = True
        if not tile_id and _TILE_ID_RE.match(sv):
            tile_id = sv
            continue
        if not version_tag and _VERSION_VAL_RE.match(sv):
            version_tag = sv
            continue
        by = parse_bare_year(sv)
        if by is not None:
            bare_years.append((k, sv, by))
            continue
        dt = parse_date_value(sv)
        if dt is not None:
            date_entries.append((k, sv, dt[0], dt[1], dt[2], dt[3]))

    # Also read TIFF 6.0 standard tag 306 (DateTime) when present.
    dt_tag = tags.get(_TIFF_DATETIME_TAG)
    if dt_tag is not None and getattr(dt_tag, "values", None) and isinstance(dt_tag.values[0], str):
        sv = dt_tag.values[0].strip()
        dt = parse_date_value(sv)
        if dt is not None:
            date_entries.append(("DateTime", sv, dt[0], dt[1], dt[2], dt[3]))

    ref_year: int | None = None
    period_start = ""
    period_end = ""
    production_key = ""
    production_stamp = ""
    period_keys: set[str] = set()

    # 1. Detect a Jan-1 .. Dec-31 annual coverage period purely from date values.
    by_year: dict[int, list[tuple[str, str, int, int, int, bool]]] = {}
    for entry in date_entries:
        by_year.setdefault(entry[2], []).append(entry)
    for y, ents in sorted(by_year.items()):
        jan1 = [e for e in ents if e[3] == 1 and e[4] == 1]
        dec31 = [e for e in ents if e[3] == 12 and e[4] == 31]
        if jan1 and dec31:
            ref_year = y
            period_start = jan1[0][1]
            period_end = dec31[0][1]
            period_keys.add(jan1[0][0])
            period_keys.add(dec31[0][0])
            break

    remaining = [e for e in date_entries if e[0] not in period_keys]
    std_hits = [e for e in remaining if e[0].lower() in std_dt_set]
    if std_hits:
        chosen = max(std_hits, key=lambda e: (e[2], e[3], e[4], e[5]))
        production_key, production_stamp = chosen[0], chosen[1]
    elif remaining:
        if ref_year is not None:
            chosen = max(remaining, key=lambda e: (e[2], e[3], e[4], e[5]))
            production_key, production_stamp = chosen[0], chosen[1]
        elif len(remaining) >= 2:
            ordered = sorted(remaining, key=lambda e: (e[2], e[3], e[4], e[5]))
            earliest, latest = ordered[0], ordered[-1]
            ref_year = earliest[2]
            period_start = earliest[1]
            production_key, production_stamp = latest[0], latest[1]
        else:
            only = remaining[0]
            fn_year = _extract_year(filename)
            if bare_years and bare_years[0][2] <= only[2]:
                ref_year = bare_years[0][2]
                production_key, production_stamp = only[0], only[1]
            elif fn_year is not None and fn_year < only[2]:
                ref_year = fn_year
                production_key, production_stamp = only[0], only[1]
            else:
                ref_year = only[2]
                period_start = only[1]

    if ref_year is None and bare_years:
        ref_year = bare_years[0][2]
    if ref_year is None:
        ref_year = _extract_year(filename)

    grid_step = _extract_grid_step(meta)
    return (legend, is_quality, ref_year, period_start, period_end,
            production_key, production_stamp, version_tag, tile_id, grid_step)


def load_dataset(question: Question, sources: Mapping[str, Source], data_dir: Path,
                 settings: RunSettings) -> ClassGridDataset:
    """Loads and validates a classified-raster dataset strictly from `question.source_ids`."""
    ans: AnsweringSettings = settings.answering
    rdr: ReaderSettings = settings.readers

    # Fast-path check before touching disk: must have at least one TIFF source in question.source_ids.
    own_ids = list(dict.fromkeys(question.source_ids))
    own_sources: list[Source] = []
    for sid in own_ids:
        src = sources.get(sid)
        if src is None:
            raise ClassGridError("missing_source")
        own_sources.append(src)

    tif_sources = [s for s in own_sources if _suffix_of(s) in _TIF_SUFFIXES]
    if not tif_sources:
        raise ClassGridError("no_raster")

    cache_key = (
        str(data_dir),
        tuple(sorted((s.source_id, s.sha256) for s in own_sources)),
        ans.classgrid_max_raster_bytes,
        ans.classgrid_max_raster_pixels,
        ans.classgrid_max_geojson_bytes,
        ans.classgrid_max_features,
        ans.classgrid_max_doc_bytes,
    )
    cached = _DATASET_CACHE.get(cache_key)
    if cached is not None:
        return cached

    # First pass: read metadata JSONs, GeoJSON boundaries, and companion text docs.
    boundaries: list[BoundaryFeature] = []
    meta_docs: list[MetaDoc] = []
    text_docs: list[TextDoc] = []
    has_line_or_point = False
    has_tabular = False

    for src in own_sources:
        path = data_dir / src.file
        if not path.is_file():
            raise ClassGridError("missing_file")
        sfx = _suffix_of(src)
        if sfx in _TIF_SUFFIXES:
            continue
        if sfx in _TABLE_SUFFIXES:
            has_tabular = True
            continue
        if sfx in (".geojson", ".json"):
            size = path.stat().st_size
            limit = ans.classgrid_max_geojson_bytes if sfx == ".geojson" else ans.classgrid_max_doc_bytes
            if size > limit:
                raise ClassGridError("json_too_large")
            raw_text = path.read_text(encoding="utf-8")
            obj = json.loads(raw_text)
            if not isinstance(obj, dict):
                raise ClassGridError("bad_json_root")
            if obj.get("type") == "FeatureCollection":
                features = obj.get("features")
                if not isinstance(features, list) or not features:
                    raise ClassGridError("bad_geojson_features")
                if len(features) > ans.classgrid_max_features:
                    raise ClassGridError("too_many_features")
                crs_info = crs_info_for_geojson(_extract_json_crs_hint(obj))
                for idx, feat in enumerate(features, start=1):
                    if not isinstance(feat, dict):
                        raise ClassGridError("bad_geojson_feature")
                    geom = feat.get("geometry")
                    if not isinstance(geom, dict):
                        raise ClassGridError("bad_geojson_geometry")
                    gtype = geom.get("type")
                    if gtype in ("Point", "MultiPoint", "LineString", "MultiLineString"):
                        coords = geom.get("coordinates")
                        if not isinstance(coords, list) or not coords:
                            raise ClassGridError("bad_geojson_geometry")
                        has_line_or_point = True
                        continue
                    if gtype not in ("Polygon", "MultiPolygon", "GeometryCollection"):
                        raise ClassGridError("bad_geojson_geometry")
                    polys = flatten_geojson_polygons(geom)
                    if not polys:
                        raise ClassGridError("bad_geojson_geometry")
                    bbox = polygons_bbox(polys)
                    if bbox is None:
                        raise ClassGridError("bad_geojson_geometry")
                    raw_props = feat.get("properties")
                    if raw_props is not None and not isinstance(raw_props, dict):
                        raise ClassGridError("bad_geojson_properties")
                    str_props: dict[str, str] = {}
                    for pk, pv in (raw_props or {}).items():
                        if isinstance(pk, str) and pv is not None and not isinstance(pv, (dict, list, bool)):
                            sv = str(pv).strip()
                            if sv:
                                str_props[pk] = sv
                    display = _pick_display_name(str_props, idx)
                    boundaries.append(
                        BoundaryFeature(src, idx, display, str_props, tuple(polys), bbox, crs_info)
                    )
            else:
                meta_docs.append(MetaDoc(src, obj))
        elif sfx in _DOC_SUFFIXES:
            text = _read_text_safe(path, ans.classgrid_max_doc_bytes, rdr.text_encodings)
            if text is not None:
                text_docs.append(TextDoc(src, tuple(text.splitlines())))

    # Second pass: inspect GeoTIFF headers (never decoding pixel payloads yet!).
    rasters: list[RasterLayer] = []
    max_bands = 0
    has_quality_raster = False
    single_tif = len(tif_sources) == 1

    for src in tif_sources:
        path = data_dir / src.file
        size = path.stat().st_size
        if size > ans.classgrid_max_raster_bytes:
            raise ClassGridError("raster_too_large")
        inp = Input.from_path(path, src.original_file)
        with byte_source(inp, rdr, rdr.max_raster_memory_bytes) as bs:
            image = open_raster(bs, rdr, inp.name)
            max_bands = max(max_bands, image.bands)
            if image.width * image.height * image.bands > ans.classgrid_max_raster_pixels:
                raise ClassGridError("raster_too_many_pixels")
            # Continuous float rasters (e.g. DEM/DSM) or multi-band imagery are not classified land-cover grids.
            if image.bands != 1 or image.sample_format == "float":
                raise ClassGridError("not_classified_raster")
            if image.transform is None or image.transform.rotated:
                raise ClassGridError("unsupported_raster_transform")
            crs_info = crs_info_for_raster(image)
            if crs_info.kind == "unknown":
                raise ClassGridError("unverified_crs")
            bbox = raster_bbox(image)
            if bbox is None:
                raise ClassGridError("no_raster_bbox")
            tags, _ = read_ifd(bs, image.header, image.header.first_ifd, rdr, inp.name)
        raw_meta = ""
        meta_tag = tags.get(_GDAL_METADATA_TAG)
        if meta_tag is not None and meta_tag.values and isinstance(meta_tag.values[0], str):
            raw_meta = meta_tag.values[0]
        meta = _parse_gdal_metadata(raw_meta, ans.classgrid_max_doc_bytes)
        (
            legend,
            is_quality,
            ref_year,
            period_start,
            period_end,
            production_key,
            production_stamp,
            version_tag,
            tile_id,
            grid_step,
        ) = _interpret_raster_metadata(
            meta, tags, src.original_file, ans.classgrid_std_datetime_keys,
            ans.classgrid_unavail_conf_words, ans.classgrid_max_int_digits,
        )
        legend_sid = src.source_id
        if not legend:
            stem = Path(src.original_file).stem
            legend, legend_sid = _legend_from_meta_docs(stem, src.original_file, single_tif, meta_docs,
                                                        ans.classgrid_max_int_digits)
        if not legend:
            stem = Path(src.original_file).stem
            legend, legend_sid = _legend_from_text_docs(stem, single_tif, text_docs, ans.classgrid_max_int_digits)
        if not legend:
            raise ClassGridError("no_class_legend")

        if is_quality:
            has_quality_raster = True

        rasters.append(
            RasterLayer(
                source=src,
                path=path,
                image=image,
                crs_info=crs_info,
                bbox=bbox,
                metadata=meta,
                legend=legend,
                legend_source_id=legend_sid,
                reference_year=ref_year,
                period_start=period_start,
                period_end=period_end,
                production_key=production_key,
                production_stamp=production_stamp,
                version_tag=version_tag,
                tile_id=tile_id,
                grid_step_deg=grid_step,
            )
        )

    if not rasters:
        raise ClassGridError("no_classified_raster")

    # If boundaries are present, require CRS compatibility with at least one raster.
    if boundaries:
        for b in boundaries:
            if not any(crs_compatible(b.crs_info, r.crs_info) for r in rasters):
                raise ClassGridError("crs_mismatch")

    inv = SourceInventory(
        raster_count=len(rasters),
        boundary_count=len(boundaries),
        has_line_or_point_vector=has_line_or_point,
        has_tabular_source=has_tabular,
        has_population_source=_meta_has_population_keys(meta_docs, boundaries, ans.classgrid_unavail_pop_words),
        has_confidence_band=max_bands > 1,
        has_quality_raster=has_quality_raster,
    )

    dataset = ClassGridDataset(
        sources={s.source_id: s for s in own_sources},
        rasters=tuple(rasters),
        boundaries=tuple(boundaries),
        meta_docs=tuple(meta_docs),
        text_docs=tuple(text_docs),
        inventory=inv,
        reader_settings=rdr,
    )

    if len(_DATASET_CACHE) >= _DATASET_CACHE_SIZE:
        _DATASET_CACHE.pop(next(iter(_DATASET_CACHE)))
    _DATASET_CACHE[cache_key] = dataset
    return dataset
