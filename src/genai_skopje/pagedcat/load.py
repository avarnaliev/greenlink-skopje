"""Loading and validating paged CityJSON 2.0 FeatureCollection building catalogs.

Reads ONLY `question.source_ids` (never the whole manifest). Enforces file-byte,
feature-count, and vertex-count ceilings without silent truncation: if any page
fails to parse, has malformed metadata, or exceeds limits, the whole catalog is
rejected with NotRecognized.
"""

import json
import math
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any

from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.sql.geometry import VERIFIED_CRS_TABLE

_MAX_INT_DIGITS = 18
_EPSG_URI = re.compile(r"(?:epsg[:/]+(?:\d+/)?|opengis\.net/def/crs/epsg/[^/]+/)(\d{1,7})\b", re.IGNORECASE)
_CACHE: dict[tuple, "CatalogPage | None"] = {}
_CACHE_LIMIT = 16


@dataclass(frozen=True)
class SurfaceGeometry:
    """One 3D Solid/MultiSolid/MultiSurface geometry on a CityObject or its BuildingPart child."""
    lod: str
    geom_type: str
    boundaries: tuple[Any, ...]
    surfaces: tuple[Mapping[str, Any], ...]
    semantic_values: tuple[Any, ...]


@dataclass(frozen=True)
class BuildingRecord:
    """One Building CityObject extracted from a CityJSON feature on a specific page."""
    building_id: str
    page_source_id: str
    page_name: str
    feature_index: int
    attributes: Mapping[str, Any]
    vertices: tuple[tuple[float, float, float], ...]
    geometries: tuple[SurfaceGeometry, ...]
    object_count: int


@dataclass(frozen=True)
class CatalogPage:
    """One validated CityJSON FeatureCollection page."""
    source: Source
    page_name: str
    number_matched: int | None
    number_returned: int | None
    feature_count: int
    city_object_count: int
    link_rels: tuple[str, ...]
    crs_raw: str
    crs_code: str
    crs_metric: bool
    crs_vertical_metric: bool
    buildings: tuple[BuildingRecord, ...]
    metadata_keys: tuple[str, ...]
    metadata_values: tuple[str, ...]


@dataclass(frozen=True)
class Catalog:
    """All CityJSON pages of a question, with buildings deduplicated by CityObject ID."""
    pages: tuple[CatalogPage, ...]
    # Distinct buildings in deterministic order of first appearance.
    buildings: tuple[BuildingRecord, ...]
    # building_id -> tuple of page_source_ids where this building appears.
    occurrences: Mapping[str, tuple[str, ...]]
    by_id: Mapping[str, BuildingRecord]
    by_source: Mapping[str, Source]
    metric_crs: bool
    vertical_metric_crs: bool
    crs_code: str


def safe_int(value: object) -> int | None:
    """Parse an integer safely (rejects bool, non-decimal Unicode digits, and >18 digits)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if abs(value) < 10 ** _MAX_INT_DIGITS else None
    if isinstance(value, str):
        text = value.strip()
        sign = ""
        if text.startswith(("+", "-")):
            sign, text = text[0], text[1:]
        if not text or len(text) > _MAX_INT_DIGITS or not (text.isascii() and text.isdecimal()):
            return None
        return int(sign + text)
    return None


def safe_float(value: object) -> float | None:
    """Parse a finite real number safely (rejects bool, NaN, Infinity, overflowing ints, and huge digit strings)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            fval = float(value)
        except OverflowError:
            return None
        return fval if math.isfinite(fval) else None
    if isinstance(value, str):
        text = value.strip()
        if not text or len(text) > 32:
            return None
        try:
            fval = float(text)
        except ValueError:
            return None
        return fval if math.isfinite(fval) else None
    return None


def _validate_finite_numbers(obj: object) -> None:
    """Reject overflowing integers or non-finite floats anywhere inside a parsed JSON structure."""
    stack: list[object] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, bool):
            continue
        if isinstance(cur, (int, float)):
            if safe_float(cur) is None:
                raise ValueError("nonfinite_number")
        elif isinstance(cur, Mapping):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)


@cache
def _extra_crs_table() -> Mapping[str, Mapping[str, Any]]:
    raw = tomllib.loads(resources.files("genai_skopje.pagedcat").joinpath("crs.toml").read_text(encoding="utf-8"))
    crs = raw.get("crs", {})
    return crs if isinstance(crs, dict) else {}


def resolve_crs_units(raw: str, *, extra_table: Mapping[str, Mapping[str, Any]] | None = None) -> tuple[str, bool, bool]:
    """Resolve a referenceSystem string to (canonical_code, horizontal_metric, vertical_metric)."""
    if not isinstance(raw, str) or not raw.strip():
        return "", False, False
    text = raw.strip()
    match = _EPSG_URI.search(text)
    if match is None:
        return "", False, False
    code = f"EPSG:{match.group(1)}"
    entry = VERIFIED_CRS_TABLE.get(code)
    if entry is not None:
        horiz = getattr(entry, "kind", "") == "projected" and getattr(entry, "unit", "") == "metre"
        vert_unit = getattr(entry, "vertical_unit", None)
        vert = horiz if vert_unit is None else (vert_unit == "metre")
        return code, horiz, vert
    table = _extra_crs_table() if extra_table is None else extra_table
    extra = table.get(code)
    if isinstance(extra, Mapping):
        horiz = extra.get("kind") == "projected" and extra.get("unit") == "metre"
        vert = extra.get("vertical_unit") == "metre"
        return code, horiz, vert
    return code, False, False


def resolve_crs(raw: str) -> tuple[str, bool]:
    """Resolve a referenceSystem string to (canonical_code, is_verified_projected_3d_metric)."""
    code, horiz, vert = resolve_crs_units(raw)
    return code, (horiz and vert)


def _collect_meta_kv(obj: object, keys: set[str], values: set[str], *, depth: int = 0) -> None:
    """Collect metadata keys and string values safely up to a fixed nesting depth."""
    if depth > 4:
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                continue
            if depth == 0 and k in ("CityObjects", "vertices"):
                continue
            keys.add(k)
            _collect_meta_kv(v, keys, values, depth=depth + 1)
    elif isinstance(obj, list):
        for item in obj[:64]:
            _collect_meta_kv(item, keys, values, depth=depth + 1)
    elif isinstance(obj, str):
        stripped = obj.strip()
        if stripped:
            values.add(stripped)


def _is_cityjson_collection(doc: object) -> bool:
    if not isinstance(doc, dict):
        return False
    if doc.get("type") != "FeatureCollection":
        return False
    if not isinstance(doc.get("features"), list):
        return False
    meta = doc.get("metadata")
    if not isinstance(meta, dict):
        return False
    if meta.get("type") == "CityJSON":
        return True
    transform = meta.get("transform")
    return isinstance(transform, dict) and "scale" in transform and "translate" in transform


def _parse_vec3(value: object) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("invalid_vec3")
    coords: list[float] = []
    for item in value:
        fval = safe_float(item)
        if fval is None:
            raise ValueError("invalid_vec3_number")
        coords.append(fval)
    return (coords[0], coords[1], coords[2])


def _decode_vertices(raw_vertices: object, scale: tuple[float, float, float],
                     translate: tuple[float, float, float], max_vertices: int) -> tuple[tuple[float, float, float], ...]:
    if not isinstance(raw_vertices, list):
        raise ValueError("vertices_not_list")
    if len(raw_vertices) > max_vertices:
        raise NotRecognized("pagedcat_too_large")
    sx, sy, sz = scale
    tx, ty, tz = translate
    out: list[tuple[float, float, float]] = []
    for item in raw_vertices:
        vx, vy, vz = _parse_vec3(item)
        dx, dy, dz = vx * sx + tx, vy * sy + ty, vz * sz + tz
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
            raise ValueError("nonfinite_vertex")
        out.append((dx, dy, dz))
    return tuple(out)


def _extract_geometries(raw_geoms: object) -> list[SurfaceGeometry]:
    if raw_geoms is None:
        return []
    if not isinstance(raw_geoms, list):
        raise ValueError("geometry_not_list")
    out: list[SurfaceGeometry] = []
    for geom in raw_geoms:
        if not isinstance(geom, dict):
            raise ValueError("geometry_item_not_dict")
        gtype = geom.get("type")
        lod = geom.get("lod")
        boundaries = geom.get("boundaries")
        if not isinstance(gtype, str) or not isinstance(boundaries, list):
            continue
        lod_str = str(lod).strip() if lod is not None and not isinstance(lod, bool) else ""
        sem = geom.get("semantics")
        surfaces: tuple[Mapping[str, Any], ...] = ()
        values: tuple[Any, ...] = ()
        if isinstance(sem, dict):
            raw_surfs = sem.get("surfaces")
            raw_vals = sem.get("values")
            if isinstance(raw_surfs, list) and all(isinstance(s, dict) for s in raw_surfs):
                _validate_finite_numbers(raw_surfs)
                surfaces = tuple(raw_surfs)
            if isinstance(raw_vals, list):
                values = tuple(raw_vals)
        out.append(SurfaceGeometry(lod_str, gtype, tuple(boundaries), surfaces, values))
    return out


def _parse_page(source: Source, path: Path, max_file_bytes: int, max_features: int,
                max_vertices: int) -> CatalogPage | None:
    """Parse one JSON file as a CityJSON FeatureCollection page; None if it is a different JSON shape."""
    if source.bytes > max_file_bytes:
        # Peek header bytes cheaply before rejecting so non-CityJSON huge files are ignored.
        with path.open("rb") as fh:
            head = fh.read(4096)
        if b"CityJSON" in head or b"CityObjects" in head:
            raise NotRecognized("pagedcat_too_large")
        return None
    raw_bytes = path.read_bytes()
    if len(raw_bytes) > max_file_bytes:
        if b"CityJSON" in raw_bytes[:4096] or b"CityObjects" in raw_bytes[:4096]:
            raise NotRecognized("pagedcat_too_large")
        return None
    text = raw_bytes.decode("utf-8")
    doc = json.loads(text)
    if not _is_cityjson_collection(doc):
        return None

    features = doc["features"]
    if len(features) > max_features:
        raise NotRecognized("pagedcat_too_large")

    meta = doc["metadata"]
    transform = meta.get("transform")
    if isinstance(transform, dict):
        scale = _parse_vec3(transform.get("scale"))
        translate = _parse_vec3(transform.get("translate"))
    else:
        scale = (1.0, 1.0, 1.0)
        translate = (0.0, 0.0, 0.0)

    inner_meta = meta.get("metadata") if isinstance(meta.get("metadata"), dict) else {}
    crs_raw = inner_meta.get("referenceSystem") or meta.get("referenceSystem") or ""
    if not isinstance(crs_raw, str):
        raise ValueError("crs_not_string")
    crs_code, crs_metric, crs_vertical_metric = resolve_crs_units(crs_raw)

    raw_matched = doc.get("numberMatched")
    num_matched = None if raw_matched is None else safe_int(raw_matched)
    if raw_matched is not None and num_matched is None:
        raise ValueError("bad_numberMatched")

    raw_returned = doc.get("numberReturned")
    num_returned = None if raw_returned is None else safe_int(raw_returned)
    if raw_returned is not None and num_returned is None:
        raise ValueError("bad_numberReturned")

    raw_links = doc.get("links")
    link_rels: list[str] = []
    if raw_links is not None:
        if not isinstance(raw_links, list):
            raise ValueError("links_not_list")
        for link in raw_links:
            if not isinstance(link, dict):
                raise ValueError("link_not_dict")
            rel = link.get("rel")
            if isinstance(rel, str) and rel.strip():
                link_rels.append(rel.strip().lower())

    buildings: list[BuildingRecord] = []
    total_city_objects = 0
    for feat_idx, feat in enumerate(features):
        if not isinstance(feat, dict):
            raise ValueError("feature_not_dict")
        cos = feat.get("CityObjects")
        if not isinstance(cos, dict):
            raise ValueError("city_objects_not_dict")
        verts = _decode_vertices(feat.get("vertices", []), scale, translate, max_vertices)
        total_city_objects += len(cos)

        # Find Building objects (or top-level objects without parents if no Building type exists).
        b_entries = [(cid, co) for cid, co in cos.items()
                     if isinstance(co, dict) and co.get("type") == "Building"]
        if not b_entries:
            b_entries = [(cid, co) for cid, co in cos.items()
                         if isinstance(co, dict) and not co.get("parents")]
        for cid, co in b_entries:
            raw_attrs = co.get("attributes")
            if raw_attrs is None:
                attrs: dict[str, Any] = {}
            elif isinstance(raw_attrs, dict):
                _validate_finite_numbers(raw_attrs)
                attrs = dict(raw_attrs)
            else:
                raise ValueError("attributes_not_dict")

            geoms = _extract_geometries(co.get("geometry"))
            raw_children = co.get("children")
            if raw_children is not None:
                if not isinstance(raw_children, list):
                    raise ValueError("children_not_list")
                for ch_id in raw_children:
                    if isinstance(ch_id, str) and isinstance(cos.get(ch_id), dict):
                        geoms.extend(_extract_geometries(cos[ch_id].get("geometry")))

            buildings.append(BuildingRecord(
                building_id=str(cid),
                page_source_id=source.source_id,
                page_name=source.original_file,
                feature_index=feat_idx,
                attributes=attrs,
                vertices=verts,
                geometries=tuple(geoms),
                object_count=len(cos),
            ))

    meta_keys_set: set[str] = set()
    meta_vals_set: set[str] = set()
    _collect_meta_kv(meta, meta_keys_set, meta_vals_set)
    return CatalogPage(
        source=source,
        page_name=source.original_file,
        number_matched=num_matched,
        number_returned=num_returned,
        feature_count=len(features),
        city_object_count=total_city_objects,
        link_rels=tuple(link_rels),
        crs_raw=crs_raw,
        crs_code=crs_code,
        crs_metric=crs_metric,
        crs_vertical_metric=crs_vertical_metric,
        buildings=tuple(buildings),
        metadata_keys=tuple(sorted(meta_keys_set)),
        metadata_values=tuple(sorted(meta_vals_set)),
    )


def load_catalog(question: Question, sources: Mapping[str, Source], data_dir: Path, *,
                 max_file_bytes: int, max_features: int, max_vertices: int,
                 skip_ids: frozenset[str] = frozenset()) -> Catalog:
    """Load all CityJSON FeatureCollection pages from question.source_ids under one error boundary."""
    pages: list[CatalogPage] = []
    by_source: dict[str, Source] = {}

    try:
        for sid in dict.fromkeys(question.source_ids):
            if sid in skip_ids:
                continue
            source = sources.get(sid)
            if source is None:
                continue
            if not source.original_file.lower().endswith(".json"):
                continue
            path = data_dir / source.file
            if not path.is_file():
                raise NotRecognized("pagedcat_missing_file")
            cache_key = (str(path), source.sha256, max_file_bytes, max_features, max_vertices)
            if cache_key in _CACHE:
                page = _CACHE[cache_key]
            else:
                page = _parse_page(source, path, max_file_bytes, max_features, max_vertices)
                if len(_CACHE) >= _CACHE_LIMIT:
                    _CACHE.pop(next(iter(_CACHE)))
                _CACHE[cache_key] = page
            if page is not None:
                pages.append(page)
                by_source[source.source_id] = source
    except NotRecognized:
        raise
    except (ValueError, OverflowError, RecursionError, TypeError, OSError) as exc:
        raise NotRecognized("pagedcat_unreadable") from exc

    if not pages:
        raise NotRecognized("no_pagedcat_pages")

    buildings: list[BuildingRecord] = []
    by_id: dict[str, BuildingRecord] = {}
    occ: dict[str, list[str]] = {}
    for page in pages:
        for bld in page.buildings:
            occ.setdefault(bld.building_id, [])
            if page.source.source_id not in occ[bld.building_id]:
                occ[bld.building_id].append(page.source.source_id)
            if bld.building_id not in by_id:
                by_id[bld.building_id] = bld
                buildings.append(bld)

    if not buildings:
        raise NotRecognized("pagedcat_no_buildings")

    crs_codes = {p.crs_code for p in pages}
    metric_crs = len(crs_codes) == 1 and all(p.crs_metric for p in pages)
    vertical_metric_crs = len(crs_codes) == 1 and all(p.crs_vertical_metric for p in pages)
    crs_code = next(iter(crs_codes)) if len(crs_codes) == 1 else ""

    return Catalog(
        pages=tuple(pages),
        buildings=tuple(buildings),
        occurrences={k: tuple(v) for k, v in occ.items()},
        by_id=by_id,
        by_source=by_source,
        metric_crs=metric_crs,
        vertical_metric_crs=vertical_metric_crs,
        crs_code=crs_code,
    )
