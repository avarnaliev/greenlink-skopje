"""Elevation (lidar & terrain) family provider for the generic fact sheet (families/).

Recognises questions whose sources include a LAS/LAZ point cloud or an aligned pair of single-band floating-point
elevation GeoTIFFs, rejects questions that require decompressing `.laz` point records (`laz_points_required`), verifies
that every part of the question maps to a supported kind with available sources, computes facts lazily with tile
streaming and disk/memory caching, and resolves evidence locators cleanly across LAS, GeoTIFF, GeoJSON, CSV, JSON,
XML, and text guides.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.elevation.entities import QuestionParams, extract_params, match_zones, requires_laz_points, tokenize
from genai_skopje.elevation.kinds import KINDS, facts_of, sure_kinds
from genai_skopje.elevation.load import UNREADABLE_ERRORS, ElevationPacket, load_packet
from genai_skopje.elevation.raster import PairRasterAnalysis, analyze_raster_pair
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Feature, Line, LocatorError, Pointer, Row, TableRow, format_locator
from genai_skopje.retrieval.guides import Guide

NOTES = (
    "The files are lidar point-cloud headers, aligned elevation rasters, study polygons, and metadata/cost tables. "
    "All values in the facts were computed by the program respecting native CRS units, NoData exclusions, and polygon "
    "boundaries: copy every number, unit, date, and name accurately without recomputing."
)

_PACKET_CACHE_MAX = 8
_PACKET_CACHE: OrderedDict[tuple, ElevationPacket] = OrderedDict()
# Small rasters up to 2M pixels decode in ~0.01s and can be verified eagerly; huge rasters decode lazily & cache.
_EAGER_VERIFY_MAX_PIXELS = 2_000_000


def _packet_cache_key(question: Question, sources: Mapping[str, Source], data_dir: Path,
                      asettings: AnsweringSettings) -> tuple:
    own = tuple(
        (sid, sources[sid].sha256)
        for sid in dict.fromkeys(question.source_ids)
        if sid in sources
    )
    return (str(data_dir), own, asettings.elevation_max_file_bytes, asettings.elevation_max_zones)


def _cached_packet(
    question: Question,
    sources: Mapping[str, Source],
    data_dir: Path,
    settings: RunSettings,
) -> ElevationPacket:
    key = _packet_cache_key(question, sources, data_dir, settings.answering)
    if key in _PACKET_CACHE:
        _PACKET_CACHE.move_to_end(key)
        return _PACKET_CACHE[key]
    packet = load_packet(question, sources, data_dir, settings.readers, settings.answering)
    _PACKET_CACHE[key] = packet
    _PACKET_CACHE.move_to_end(key)
    while len(_PACKET_CACHE) > _PACKET_CACHE_MAX:
        _PACKET_CACHE.popitem(last=False)
    return packet


class _ElevationRecognized:
    def __init__(
        self,
        packet: ElevationPacket,
        params: QuestionParams,
        question: Question,
        parts: Sequence[str],
        settings: RunSettings,
        cache_dir: Path | None,
    ) -> None:
        self.packet = packet
        self.params = params
        self.question = question
        self.parts = tuple(parts)
        self.settings = settings
        self.cache_dir = cache_dir
        self.notes = NOTES
        self._analysis_cache: dict[tuple[float | None, float | None], PairRasterAnalysis | None] = {}

    def _get_analysis(self, threshold: float | None, precision: float | None) -> PairRasterAnalysis | None:
        if self.packet.pair is None:
            return None
        key = (threshold, precision)
        if key not in self._analysis_cache:
            try:
                self._analysis_cache[key] = analyze_raster_pair(
                    self.packet.pair,
                    self.packet.zones,
                    self.settings.readers,
                    threshold=threshold,
                    precision=precision,
                    adm_range=self.params.adm_range,
                    cache_dir=self.cache_dir,
                )
            except UNREADABLE_ERRORS:
                self._analysis_cache[key] = None
        return self._analysis_cache[key]

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        """Sure kinds of a part; every part must match a computable kind on its own."""
        return sure_kinds(part, self.packet, self.params, self.settings.answering)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        keep = self.settings.answering.family_refs_per_fact
        try:
            raw = facts_of(kind, self.packet, self.params, part, self.settings.answering, self._get_analysis, limit)
        except UNREADABLE_ERRORS:
            return []
        default_ref = self._default_refs()
        return [replace(item, refs=tuple(item.refs or default_ref)[:keep]) for item in raw]

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        cfg = self.settings.answering
        all_kinds: list[str] = []
        for part in self.parts:
            for k in self.sure_kinds(part):
                if k not in all_kinds:
                    all_kinds.append(k)
        return part_facts(self, self.question.question, all_kinds, ask, cfg)

    def _default_refs(self) -> tuple[RowRef, ...]:
        if self.packet.cloud is not None:
            return (RowRef(self.packet.cloud.source.source_id, 1, "las_header"),)
        if self.packet.pair is not None:
            return (RowRef(self.packet.pair.upper.source.source_id, 1, "raster_info"),)
        return ()

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        src = self.packet.sources.get(ref.file)
        if src is None:
            return None
        ext = Path(src.file).suffix.lower()
        try:
            if ext in (".las", ".laz"):
                table = ref.field if ref.field in ("las_header", "las_returns") else "las_header"
                return src, format_locator(TableRow(table, ref.row or 1))
            if ext in (".tif", ".tiff"):
                return src, format_locator(TableRow("raster_info", 1))
            if ext == ".geojson" or (self.packet.zones_source is not None and src.source_id == self.packet.zones_source.source_id):
                return src, format_locator(Feature(ref.row) if ref.row else Pointer(()))
            if ext == ".csv":
                return src, format_locator(Row(ref.row) if ref.row else Row(1))
            if ext in (".json", ".xml"):
                tokens = tuple(tok for tok in ref.field.split("/") if tok) if ref.field else ()
                return src, format_locator(Pointer(tokens))
            if ext in (".md", ".txt"):
                return src, format_locator(Line(ref.row) if ref.row else Line(1))
            return src, format_locator(Pointer(()))
        except LocatorError:
            return None


def _can_answer_part(
    kind: str,
    part: str,
    recognized: _ElevationRecognized,
) -> bool:
    """Verify that `kind` can produce at least one valid fact for `part` without decoding huge rasters during gate."""
    pkt = recognized.packet
    params = recognized.params

    # Non-pixel kinds: run cheaply to verify non-empty facts directly!
    if kind in ("cloud_overview", "crs_units", "survey_dates"):
        return bool(facts_of(kind, pkt, params, part, recognized.settings.answering, recognized._get_analysis, 1))

    if kind == "zone_budget":
        if not pkt.costs or params.budget is None:
            return False
        part_zones = match_zones(part, pkt.zones)
        if len(part_zones) >= 2:
            return bool(facts_of(kind, pkt, params, part, recognized.settings.answering, recognized._get_analysis, 1))
        return pkt.pair is not None and pkt.pair.crs.area_ok and len(pkt.zones) >= 2 and params.threshold is not None

    # Pixel-based kinds (grid_diff, zone_stats, zone_compare):
    if pkt.pair is None:
        return False
    px_count = pkt.pair.width * pkt.pair.height
    if px_count <= _EAGER_VERIFY_MAX_PIXELS:
        return bool(facts_of(kind, pkt, params, part, recognized.settings.answering, recognized._get_analysis, 1))

    # For large rasters (>2M pixels), verify structural & parameter readiness without decoding 160 MB on gate:
    tokens = tokenize(part)
    if kind == "grid_diff":
        return (
            "hectare" in tokens
            or "hectares" in tokens
            or "negative" in tokens
            or params.threshold is not None
            or bool(tokens & {"nodata", "zero"})
        )
    if kind == "zone_stats":
        zones = match_zones(part, pkt.zones)
        if not zones or not pkt.pair.crs.area_ok:
            return False
        non_thr = (
            bool(tokens & {"mean", "average", "maximum", "max", "p95", "admissible", "admissibility"})
            or (bool(tokens & {"area", "areas"}) and bool(tokens & {"selected", "pixel", "pixels", "raster", "support"}))
        )
        return non_thr or params.threshold is not None
    if kind == "zone_compare":
        if len(pkt.zones) < 2 or not pkt.pair.crs.area_ok:
            return False
        part_zones = match_zones(part, pkt.zones)
        if len(part_zones) >= 2 and bool(tokens & {"p95", "admissible", "admissibility"}):
            return pkt.admissible_range is not None
        return params.threshold is not None
    return False


class ElevationProvider:
    name = "elevation"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_elevation

    def recognize(
        self,
        question: Question,
        sources: Mapping[str, Source],
        data_dir: Path,
        guides: Sequence[Guide],
        settings: RunSettings,
        cache_dir: Path | None = None,
    ) -> _ElevationRecognized | None:
        try:
            packet = _cached_packet(question, sources, data_dir, settings)
            if requires_laz_points(question.question, packet, settings.answering):
                raise NotRecognized("laz_points_required")
            parts = split_parts(
                question.question,
                settings.answering.family_parts_max,
                settings.answering.family_abbreviations,
            )
            if not parts:
                raise NotRecognized("empty_question")
            params = extract_params(question.question, question.context, packet, settings.answering)
            recognized = _ElevationRecognized(packet, params, question, parts, settings, cache_dir)
            for part in parts:
                ks = recognized.sure_kinds(part)
                if not ks:
                    raise NotRecognized("part_not_covered")
                if not any(_can_answer_part(k, part, recognized) for k in ks):
                    raise NotRecognized("part_no_fact")
            return recognized
        except NotRecognized:
            raise
        except UNREADABLE_ERRORS as exc:
            raise NotRecognized("unreadable_source") from exc
