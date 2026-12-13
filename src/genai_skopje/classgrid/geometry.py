"""Geometry, rasterization, geodesic/planar area, tiling and cross-edition transition math for `classgrid`.

Uses standard library and numpy only. All CRS verification goes through `genai_skopje.sql.geometry.VERIFIED_CRS_TABLE`
(never hardcoded EPSG codes). Pixel selection inside vector boundaries follows a single rule everywhere: pixel
centre strictly inside the polygon (`all_touched=False`).
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from genai_skopje.readers.geotiff import Affine, RasterImage, decode_chunk
from genai_skopje.readers.tiff import ByteSource
from genai_skopje.sql.geometry import (
    VERIFIED_CRS_TABLE,
    _CRS84_OR_LL_RE,
    _CTX_EPSG_RE,
    _WGS84_A,
    _WGS84_E,
    _WGS84_E2,
    _WGS84_F,
    _classify_crs,
    _ring_area,
    normalize_crs_link,
)

Point2D = tuple[float, float]
Ring = list[Point2D]
PolygonRings = list[Ring]
BBox = tuple[float, float, float, float]

_WGS84_B = _WGS84_A * (1.0 - _WGS84_F)
_GRID_TOL = 1e-12
_BBOX_TOL = 1e-9


@dataclass(frozen=True)
class CrsInfo:
    """Verified CRS properties for a raster or vector layer."""
    code: str | None
    kind: str  # 'projected', 'geographic', 'web_mercator', 'world_mercator', 'unknown'
    canon: str | None
    unit_scale: float | None  # metres per linear unit when projected
    area_ok: bool  # True when constant planar pixel area is valid (projected, non-Mercator, known linear unit)
    geodesic_ok: bool  # True when WGS84 ellipsoidal geodesic area is valid


@dataclass(frozen=True)
class ClassSummary:
    """Per-class pixel counts and (when CRS allows) areas in square metres."""
    counts: dict[int, int]
    areas_m2: dict[int, float] | None
    nodata_count: int
    valid_count: int
    valid_area_m2: float | None
    area_method: str  # 'wgs84_geodesic', 'projected_planar', or 'none'


@dataclass(frozen=True)
class TransitionSummary:
    """Pixel-wise transition matrix between two aligned classified rasters."""
    pair_counts: dict[tuple[int, int], int]
    pair_areas_m2: dict[tuple[int, int], float] | None
    joint_valid_count: int
    joint_valid_area_m2: float | None
    changed_count: int
    changed_area_m2: float | None
    nodata_to_valid: dict[int, int]
    valid_to_nodata: dict[int, int]
    area_method: str


@dataclass(frozen=True)
class CoverageResult:
    """Spatial coverage of a vector boundary polygon by a raster extent."""
    boundary_bbox: BBox
    raster_bbox: BBox
    full_area_m2: float | None
    covered_area_m2: float | None
    coverage_pct: float | None
    uncovered_directions: tuple[str, ...]
    area_method: str


def crs_info_for_raster(image: RasterImage) -> CrsInfo:
    """Verifies a GeoTIFF's CRS against `VERIFIED_CRS_TABLE` without hardcoding EPSG literals."""
    crs = image.crs
    code = f"EPSG:{crs.epsg}" if crs.epsg is not None else None
    entry = VERIFIED_CRS_TABLE.get(code) if code is not None else None
    if entry is not None:
        if entry.kind == "projected":
            scale = crs.unit_scale if crs.unit_scale is not None else entry.scale
            area_ok = scale is not None and scale > 0.0
            return CrsInfo(code, "projected", entry.canon, scale, area_ok, False)
        if entry.kind == "geographic":
            return CrsInfo(code, "geographic", entry.canon, None, False, entry.geodesic_ok)
        return CrsInfo(code, entry.kind, entry.canon, crs.unit_scale, False, False)
    if crs.kind == "projected" and crs.area_ok and crs.unit_scale is not None:
        return CrsInfo(code, "projected", code, crs.unit_scale, True, False)
    return CrsInfo(code, crs.kind or "unknown", code, crs.unit_scale, False, False)


def crs_info_for_geojson(crs_hint: str | None) -> CrsInfo:
    """Verifies a GeoJSON CRS hint (or RFC 7946 default geographic CRS when omitted)."""
    if not crs_hint or not crs_hint.strip():
        # RFC 7946 Section 4: GeoJSON without a `crs` member is WGS 84 longitude/latitude (OGC:CRS84).
        entry = VERIFIED_CRS_TABLE.get("OGC:CRS84")
        if entry is not None:
            return CrsInfo(entry.code, entry.kind, entry.canon, None, False, entry.geodesic_ok)
        return CrsInfo(None, "unknown", None, None, False, False)
    hint = crs_hint.strip()
    norm = normalize_crs_link(hint)
    if norm is not None:
        hint = norm
    if _CRS84_OR_LL_RE.search(hint) is not None:
        entry = VERIFIED_CRS_TABLE.get("OGC:CRS84")
        if entry is not None:
            return CrsInfo(entry.code, entry.kind, entry.canon, None, False, entry.geodesic_ok)
    m_epsg = _CTX_EPSG_RE.search(hint)
    if m_epsg is not None:
        code_str = m_epsg.group(1) or m_epsg.group(2)
        if code_str:
            hint = f"EPSG:{int(code_str)}"
    entry = VERIFIED_CRS_TABLE.get(hint)
    if entry is not None:
        if entry.kind == "projected":
            return CrsInfo(entry.code, "projected", entry.canon, entry.scale, True, False)
        if entry.kind == "geographic":
            return CrsInfo(entry.code, "geographic", entry.canon, None, False, entry.geodesic_ok)
        return CrsInfo(entry.code, entry.kind, entry.canon, entry.scale, False, False)
    mode, scale = _classify_crs(None, hint)
    if mode == "geographic":
        return CrsInfo(hint, "geographic", hint, None, False, True)
    if mode == "projected":
        return CrsInfo(hint, "projected", hint, scale, True, False)
    return CrsInfo(hint, mode, hint, scale if mode != "unknown" else None, False, False)


def crs_compatible(a: CrsInfo, b: CrsInfo) -> bool:
    """True when two layers share a compatible coordinate reference system."""
    if a.kind == "unknown" or b.kind == "unknown":
        return False
    if a.kind != b.kind:
        return False
    if a.canon and b.canon:
        return a.canon == b.canon
    return a.code == b.code


def raster_bbox(image: RasterImage) -> BBox | None:
    """Axis-aligned (min_x, min_y, max_x, max_y) of a georeferenced raster."""
    t = image.transform
    if t is None:
        return None
    xs = [t.a * cx + t.b * cy + t.d for cx in (0, image.width) for cy in (0, image.height)]
    ys = [t.e * cx + t.f * cy + t.h for cx in (0, image.width) for cy in (0, image.height)]
    return (min(xs), min(ys), max(xs), max(ys))


def bbox_intersects(a: BBox, b: BBox) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def grids_match(a: RasterImage, b: RasterImage) -> bool:
    """True iff two rasters have identical dimensions, CRS, origin, and pixel transform."""
    if a.width != b.width or a.height != b.height:
        return False
    if a.transform is None or b.transform is None:
        return False
    if not crs_compatible(crs_info_for_raster(a), crs_info_for_raster(b)):
        return False
    ta, tb = a.transform, b.transform
    return all(
        abs(va - vb) <= _GRID_TOL * max(1.0, abs(va), abs(vb))
        for va, vb in ((ta.a, tb.a), (ta.b, tb.b), (ta.d, tb.d), (ta.e, tb.e), (ta.f, tb.f), (ta.h, tb.h))
    )


def _ellipsoidal_q(phi: np.ndarray) -> np.ndarray:
    s = np.sin(phi)
    es = _WGS84_E * s
    return s / (1.0 - es * es) + (1.0 / (2.0 * _WGS84_E)) * np.log((1.0 + es) / (1.0 - es))


def row_pixel_areas_m2(image: RasterImage, crs_info: CrsInfo) -> tuple[np.ndarray | None, str]:
    """Area in m^2 of one pixel per row (length `image.height`), plus method name.

    For projected non-Mercator CRS with known linear unit, every row has constant planar pixel area.
    For geographic CRS with `geodesic_ok`, computes exact WGS84 ellipsoidal zone area per row.
    Otherwise returns `(None, 'none')` — area is never guessed.
    """
    t = image.transform
    if t is None or t.rotated:
        return None, "none"
    if crs_info.area_ok and crs_info.unit_scale is not None:
        cell_area = abs(t.a * t.f - t.b * t.e) * (crs_info.unit_scale ** 2)
        return np.full(image.height, cell_area, dtype=np.float64), "projected_planar"
    if crs_info.kind == "geographic" and crs_info.geodesic_ok:
        rows = np.arange(image.height, dtype=np.float64)
        lat_top = np.radians(np.clip(t.h + rows * t.f, -90.0, 90.0))
        lat_bot = np.radians(np.clip(t.h + (rows + 1.0) * t.f, -90.0, 90.0))
        dlon = abs(math.radians(t.a))
        areas = 0.5 * (_WGS84_B ** 2) * dlon * np.abs(_ellipsoidal_q(lat_top) - _ellipsoidal_q(lat_bot))
        return areas, "wgs84_geodesic"
    return None, "none"


def clip_ring_rect(ring: Sequence[Point2D], box: BBox) -> Ring:
    """Sutherland-Hodgman polygon ring clip against an axis-aligned rectangle `(xmin, ymin, xmax, ymax)`."""
    if not ring:
        return []
    pts: Ring = list(ring[:-1]) if len(ring) > 1 and ring[0] == ring[-1] else list(ring)
    if len(pts) < 3:
        return []
    xmin, ymin, xmax, ymax = box

    def _clip(poly: Ring, inside, intersect) -> Ring:
        if not poly:
            return []
        out: Ring = []
        prev = poly[-1]
        prev_in = inside(prev)
        for cur in poly:
            cur_in = inside(cur)
            if cur_in:
                if not prev_in:
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif prev_in:
                out.append(intersect(prev, cur))
            prev, prev_in = cur, cur_in
        return out

    def _ix_x(x_val: float):
        def _fn(a: Point2D, b: Point2D) -> Point2D:
            denom = b[0] - a[0]
            t = (x_val - a[0]) / denom if denom != 0.0 else 0.0
            return (x_val, a[1] + t * (b[1] - a[1]))
        return _fn

    def _ix_y(y_val: float):
        def _fn(a: Point2D, b: Point2D) -> Point2D:
            denom = b[1] - a[1]
            t = (y_val - a[1]) / denom if denom != 0.0 else 0.0
            return (a[0] + t * (b[0] - a[0]), y_val)
        return _fn

    pts = _clip(pts, lambda p: p[0] >= xmin, _ix_x(xmin))
    pts = _clip(pts, lambda p: p[0] <= xmax, _ix_x(xmax))
    pts = _clip(pts, lambda p: p[1] >= ymin, _ix_y(ymin))
    pts = _clip(pts, lambda p: p[1] <= ymax, _ix_y(ymax))
    return pts


def polygons_area_m2(polys: Sequence[PolygonRings], crs_info: CrsInfo, clip_box: BBox | None = None
                     ) -> tuple[float | None, str]:
    """Vector area in m^2 of a collection of polygons (outer ring minus holes), optionally clipped to `clip_box`."""
    if crs_info.kind == "geographic" and crs_info.geodesic_ok:
        geographic, scale2, method = True, 1.0, "wgs84_geodesic"
    elif crs_info.area_ok and crs_info.unit_scale is not None:
        geographic, scale2, method = False, crs_info.unit_scale ** 2, "projected_planar"
    else:
        return None, "none"
    total = 0.0
    for poly in polys:
        if not poly:
            continue
        outer = clip_ring_rect(poly[0], clip_box) if clip_box is not None else poly[0]
        if len(outer) < 3:
            continue
        a_out = _ring_area(outer, geographic)
        a_holes = 0.0
        for hole in poly[1:]:
            h = clip_ring_rect(hole, clip_box) if clip_box is not None else hole
            if len(h) >= 3:
                a_holes += _ring_area(h, geographic)
        total += max(0.0, a_out - a_holes)
    return total * scale2, method


def compute_coverage(polys: Sequence[PolygonRings], boundary_bbox: BBox, r_bbox: BBox,
                     crs_info: CrsInfo) -> CoverageResult:
    """Computes vector-area coverage of a boundary by a raster extent and uncovered compass directions."""
    full_m2, method = polygons_area_m2(polys, crs_info, None)
    cov_m2, _ = polygons_area_m2(polys, crs_info, r_bbox) if full_m2 is not None else (None, "none")
    pct = (cov_m2 / full_m2 * 100.0) if (full_m2 is not None and full_m2 > 0.0 and cov_m2 is not None) else None
    dirs: list[str] = []
    if boundary_bbox[1] < r_bbox[1] - _BBOX_TOL:
        dirs.append("south")
    if boundary_bbox[3] > r_bbox[3] + _BBOX_TOL:
        dirs.append("north")
    if boundary_bbox[0] < r_bbox[0] - _BBOX_TOL:
        dirs.append("west")
    if boundary_bbox[2] > r_bbox[2] + _BBOX_TOL:
        dirs.append("east")
    return CoverageResult(boundary_bbox, r_bbox, full_m2, cov_m2, pct, tuple(dirs), method)


def scanline_spans(polys: Sequence[PolygonRings], width: int, height: int,
                   transform: Affine) -> list[list[tuple[int, int]]]:
    """Exact scanline pixel-centre intervals `[(col0, col1), ...]` per row (`all_touched=False`).

    For each polygon, all rings (outer + holes) are crossed together under the even-odd rule; intervals across
    polygons of a MultiPolygon are unioned. Requires an unrotated affine transform (`b == 0 and e == 0`).
    """
    a, d, f, h = transform.a, transform.d, transform.f, transform.h
    row_intervals: list[list[tuple[int, int]]] = [[] for _ in range(height)]
    if a == 0.0 or f == 0.0:
        return row_intervals

    for poly in polys:
        crossings: dict[int, list[float]] = {}
        for ring in poly:
            if len(ring) < 3:
                continue
            pts = ring[:-1] if ring[0] == ring[-1] else ring
            m = len(pts)
            for i in range(m):
                x0, y0 = pts[i]
                x1, y1 = pts[(i + 1) % m]
                if y0 == y1:
                    continue
                ymin_e = y0 if y0 < y1 else y1
                ymax_e = y1 if y0 < y1 else y0
                r_a = (ymax_e - h) / f - 0.5
                r_b = (ymin_e - h) / f - 0.5
                r0 = max(0, math.floor(min(r_a, r_b)))
                r1 = min(height - 1, math.ceil(max(r_a, r_b)))
                if r0 > r1:
                    continue
                dx_dy = (x1 - x0) / (y1 - y0)
                for r in range(r0, r1 + 1):
                    yc = h + (r + 0.5) * f
                    if (y0 > yc) != (y1 > yc):
                        crossings.setdefault(r, []).append(x0 + (yc - y0) * dx_dy)
        for r, xs in crossings.items():
            xs.sort()
            for k in range(0, len(xs) - 1, 2):
                x_left, x_right = xs[k], xs[k + 1]
                if a > 0.0:
                    c0 = math.ceil((x_left - d) / a - 0.5)
                    c1 = math.floor((x_right - d) / a - 0.5) + 1
                    while c0 > 0 and d + (c0 - 0.5) * a > x_left:
                        c0 -= 1
                    while c0 < width and d + (c0 + 0.5) * a <= x_left:
                        c0 += 1
                    while c1 < width and d + (c1 + 0.5) * a <= x_right:
                        c1 += 1
                    while c1 > 0 and d + (c1 - 0.5) * a > x_right:
                        c1 -= 1
                else:
                    # Negative x scale (east-to-west raster)
                    c0 = math.ceil((x_right - d) / a - 0.5)
                    c1 = math.floor((x_left - d) / a - 0.5) + 1
                    while c0 > 0 and d + (c0 - 0.5) * a < x_right:
                        c0 -= 1
                    while c0 < width and d + (c0 + 0.5) * a >= x_right:
                        c0 += 1
                    while c1 < width and d + (c1 + 0.5) * a >= x_left:
                        c1 += 1
                    while c1 > 0 and d + (c1 - 0.5) * a < x_left:
                        c1 -= 1
                c0 = max(0, c0)
                c1 = min(width, c1)
                if c0 < c1:
                    row_intervals[r].append((c0, c1))

    for r in range(height):
        ivs = row_intervals[r]
        if len(ivs) > 1:
            ivs.sort()
            merged = [ivs[0]]
            for s, e in ivs[1:]:
                ps, pe = merged[-1]
                if s <= pe:
                    merged[-1] = (ps, max(pe, e))
                else:
                    merged.append((s, e))
            row_intervals[r] = merged
    return row_intervals


def _nodata_int(image: RasterImage) -> int | None:
    if image.nodata is None or math.isnan(image.nodata):
        return None
    return int(image.nodata) if image.nodata.is_integer() else None


def _numpy_dtype(image: RasterImage) -> np.dtype:
    table = {
        ("uint", 8): np.uint8,
        ("int", 8): np.int8,
        ("uint", 16): np.uint16,
        ("int", 16): np.int16,
        ("uint", 32): np.uint32,
        ("int", 32): np.int32,
    }
    return np.dtype(table[(image.sample_format, image.bits)])


def _chunk_overlaps_spans(spans: Sequence[Sequence[tuple[int, int]]], row0: int, col0: int,
                          rows: int, cols: int) -> bool:
    col1 = col0 + cols
    for r in range(row0, row0 + rows):
        for c0, c1 in spans[r]:
            if c0 < col1 and c1 > col0:
                return True
    return False


def _accumulate_row_segment(seg: np.ndarray, row_area: float | None, fast_u8: bool,
                            counts_u8: np.ndarray, areas_u8: np.ndarray,
                            counts_gen: dict[int, int], areas_gen: dict[int, float]) -> None:
    if seg.size == 0:
        return
    if fast_u8:
        bc = np.bincount(seg, minlength=256)
        counts_u8 += bc
        if row_area is not None:
            areas_u8 += bc * row_area
    else:
        vals, cnts = np.unique(seg, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            counts_gen[v] = counts_gen.get(v, 0) + c
            if row_area is not None:
                areas_gen[v] = areas_gen.get(v, 0.0) + c * row_area


def compute_class_summary(src: ByteSource, image: RasterImage, crs_info: CrsInfo,
                          spans: Sequence[Sequence[tuple[int, int]]] | None) -> ClassSummary:
    """Streams chunks of a single-band integer GeoTIFF to compute per-class counts and areas."""
    row_areas, method = row_pixel_areas_m2(image, crs_info)
    nodata = _nodata_int(image)
    dtype = _numpy_dtype(image)
    fast_u8 = dtype == np.uint8
    counts_u8 = np.zeros(256, dtype=np.int64)
    areas_u8 = np.zeros(256, dtype=np.float64)
    counts_gen: dict[int, int] = {}
    areas_gen: dict[int, float] = {}

    chunks_per_band = math.ceil(image.width / image.chunk_width) * math.ceil(image.height / image.chunk_height)
    across = math.ceil(image.width / image.chunk_width)

    for idx in range(chunks_per_band):
        top, left = divmod(idx, across)
        r0 = top * image.chunk_height
        c0_chunk = left * image.chunk_width
        ch_rows = min(image.chunk_height, image.height - r0)
        ch_cols = min(image.chunk_width, image.width - c0_chunk)
        if spans is not None and not _chunk_overlaps_spans(spans, r0, c0_chunk, ch_rows, ch_cols):
            continue
        decoded = decode_chunk(src, image, idx)
        if not decoded:
            continue
        _, row0, col0, rows, cols, values = decoded[0]
        arr = np.frombuffer(values, dtype=dtype).reshape((rows, cols))
        col_end = col0 + cols
        if spans is None:
            for lr in range(rows):
                ra = float(row_areas[row0 + lr]) if row_areas is not None else None
                _accumulate_row_segment(arr[lr], ra, fast_u8, counts_u8, areas_u8, counts_gen, areas_gen)
        else:
            for lr in range(rows):
                r = row0 + lr
                ivs = spans[r]
                if not ivs:
                    continue
                ra = float(row_areas[r]) if row_areas is not None else None
                row_data = arr[lr]
                for s, e in ivs:
                    a0 = max(s, col0) - col0
                    a1 = min(e, col_end) - col0
                    if a0 < a1:
                        _accumulate_row_segment(row_data[a0:a1], ra, fast_u8, counts_u8, areas_u8,
                                                counts_gen, areas_gen)

    raw_counts: dict[int, int] = {}
    raw_areas: dict[int, float] | None = {} if row_areas is not None else None
    if fast_u8:
        nz = np.nonzero(counts_u8)[0]
        for code in nz.tolist():
            raw_counts[code] = int(counts_u8[code])
            if raw_areas is not None:
                raw_areas[code] = float(areas_u8[code])
    else:
        raw_counts = counts_gen
        if raw_areas is not None:
            raw_areas = areas_gen

    nodata_count = raw_counts.pop(nodata, 0) if nodata is not None else 0
    if raw_areas is not None and nodata is not None:
        raw_areas.pop(nodata, None)
    valid_count = sum(raw_counts.values())
    valid_area = sum(raw_areas.values()) if raw_areas is not None else None
    return ClassSummary(raw_counts, raw_areas, nodata_count, valid_count, valid_area, method)


def _decode_full_band(src: ByteSource, image: RasterImage) -> np.ndarray:
    dtype = _numpy_dtype(image)
    arr = np.empty((image.height, image.width), dtype=dtype)
    chunks_per_band = math.ceil(image.width / image.chunk_width) * math.ceil(image.height / image.chunk_height)
    for idx in range(chunks_per_band):
        decoded = decode_chunk(src, image, idx)
        if not decoded:
            continue
        _, row0, col0, rows, cols, values = decoded[0]
        arr[row0:row0 + rows, col0:col0 + cols] = np.frombuffer(values, dtype=dtype).reshape((rows, cols))
    return arr


def _accumulate_tile_pairs_u8(arr_a: np.ndarray, arr_b: np.ndarray, row0: int, col0: int,
                              row_areas: np.ndarray | None,
                              spans: Sequence[Sequence[tuple[int, int]]] | None,
                              raw_pairs: dict[tuple[int, int], int],
                              raw_areas: dict[tuple[int, int], float] | None) -> None:
    """Fast per-tile uint8 pair accumulation using only codes present in the tile."""
    rows, cols = arr_a.shape
    col_end = col0 + cols
    ua = np.unique(arr_a)
    ub = np.unique(arr_b)
    ka, kb = int(ua.size), int(ub.size)
    if ka == 0 or kb == 0:
        return
    lut_a = np.zeros(256, dtype=np.int32)
    lut_b = np.zeros(256, dtype=np.int32)
    lut_a[ua] = np.arange(ka, dtype=np.int32)
    lut_b[ub] = np.arange(kb, dtype=np.int32)
    nbins = ka * kb
    t_counts = np.zeros(nbins, dtype=np.int64)
    t_areas = np.zeros(nbins, dtype=np.float64) if row_areas is not None else None

    if spans is None:
        for lr in range(rows):
            keys = lut_a[arr_a[lr]] * kb + lut_b[arr_b[lr]]
            bc = np.bincount(keys, minlength=nbins)
            t_counts += bc
            if t_areas is not None and row_areas is not None:
                t_areas += bc * float(row_areas[row0 + lr])
    else:
        for lr in range(rows):
            r = row0 + lr
            ivs = spans[r]
            if not ivs:
                continue
            ra = float(row_areas[r]) if row_areas is not None else 0.0
            row_a, row_b = arr_a[lr], arr_b[lr]
            for s, e in ivs:
                a0 = max(s, col0) - col0
                a1 = min(e, col_end) - col0
                if a0 < a1:
                    keys = lut_a[row_a[a0:a1]] * kb + lut_b[row_b[a0:a1]]
                    bc = np.bincount(keys, minlength=nbins)
                    t_counts += bc
                    if t_areas is not None:
                        t_areas += bc * ra

    nz = np.nonzero(t_counts)[0]
    ua_list = ua.tolist()
    ub_list = ub.tolist()
    for k in nz.tolist():
        ia, ib = divmod(k, kb)
        pair = (int(ua_list[ia]), int(ub_list[ib]))
        raw_pairs[pair] = raw_pairs.get(pair, 0) + int(t_counts[k])
        if raw_areas is not None and t_areas is not None:
            raw_areas[pair] = raw_areas.get(pair, 0.0) + float(t_areas[k])


def _accumulate_pair_segment_gen(seg_a: np.ndarray, seg_b: np.ndarray, row_area: float | None,
                                 counts_gen: dict[tuple[int, int], int],
                                 areas_gen: dict[tuple[int, int], float] | None) -> None:
    if seg_a.size == 0:
        return
    pairs = np.stack((seg_a.astype(np.int64), seg_b.astype(np.int64)), axis=1)
    uniq, cnts = np.unique(pairs, axis=0, return_counts=True)
    for pair, c in zip(uniq.tolist(), cnts.tolist()):
        k = (int(pair[0]), int(pair[1]))
        counts_gen[k] = counts_gen.get(k, 0) + c
        if areas_gen is not None and row_area is not None:
            areas_gen[k] = areas_gen.get(k, 0.0) + c * row_area


def compute_transitions(src_a: ByteSource, img_a: RasterImage, src_b: ByteSource, img_b: RasterImage,
                        crs_info: CrsInfo, spans: Sequence[Sequence[tuple[int, int]]] | None) -> TransitionSummary:
    """Computes pixel-wise class transitions between two grid-aligned rasters."""
    row_areas, method = row_pixel_areas_m2(img_a, crs_info)
    nodata_a = _nodata_int(img_a)
    nodata_b = _nodata_int(img_b)
    dt_a, dt_b = _numpy_dtype(img_a), _numpy_dtype(img_b)
    fast_u8 = dt_a == np.uint8 and dt_b == np.uint8
    raw_pairs: dict[tuple[int, int], int] = {}
    raw_areas: dict[tuple[int, int], float] | None = {} if row_areas is not None else None

    same_layout = (
        img_a.tiled == img_b.tiled
        and img_a.chunk_width == img_b.chunk_width
        and img_a.chunk_height == img_b.chunk_height
    )
    if same_layout:
        chunks_per_band = math.ceil(img_a.width / img_a.chunk_width) * math.ceil(img_a.height / img_a.chunk_height)
        across = math.ceil(img_a.width / img_a.chunk_width)
        for idx in range(chunks_per_band):
            top, left = divmod(idx, across)
            r0 = top * img_a.chunk_height
            c0_chunk = left * img_a.chunk_width
            ch_rows = min(img_a.chunk_height, img_a.height - r0)
            ch_cols = min(img_a.chunk_width, img_a.width - c0_chunk)
            if spans is not None and not _chunk_overlaps_spans(spans, r0, c0_chunk, ch_rows, ch_cols):
                continue
            dec_a = decode_chunk(src_a, img_a, idx)
            dec_b = decode_chunk(src_b, img_b, idx)
            if not dec_a or not dec_b:
                continue
            _, row0, col0, rows, cols, val_a = dec_a[0]
            _, _, _, _, _, val_b = dec_b[0]
            arr_a = np.frombuffer(val_a, dtype=dt_a).reshape((rows, cols))
            arr_b = np.frombuffer(val_b, dtype=dt_b).reshape((rows, cols))
            if fast_u8:
                _accumulate_tile_pairs_u8(arr_a, arr_b, row0, col0, row_areas, spans, raw_pairs, raw_areas)
            else:
                col_end = col0 + cols
                for lr in range(rows):
                    r = row0 + lr
                    ra = float(row_areas[r]) if row_areas is not None else None
                    if spans is None:
                        _accumulate_pair_segment_gen(arr_a[lr], arr_b[lr], ra, raw_pairs, raw_areas)
                    else:
                        for s, e in spans[r]:
                            a0 = max(s, col0) - col0
                            a1 = min(e, col_end) - col0
                            if a0 < a1:
                                _accumulate_pair_segment_gen(arr_a[lr, a0:a1], arr_b[lr, a0:a1], ra, raw_pairs, raw_areas)
    else:
        arr_a = _decode_full_band(src_a, img_a)
        arr_b = _decode_full_band(src_b, img_b)
        if fast_u8:
            _accumulate_tile_pairs_u8(arr_a, arr_b, 0, 0, row_areas, spans, raw_pairs, raw_areas)
        else:
            for r in range(img_a.height):
                ivs = spans[r] if spans is not None else [(0, img_a.width)]
                if not ivs:
                    continue
                ra = float(row_areas[r]) if row_areas is not None else None
                for s, e in ivs:
                    _accumulate_pair_segment_gen(arr_a[r, s:e], arr_b[r, s:e], ra, raw_pairs, raw_areas)

    pair_counts: dict[tuple[int, int], int] = {}
    pair_areas: dict[tuple[int, int], float] | None = {} if raw_areas is not None else None
    nodata_to_valid: dict[int, int] = {}
    valid_to_nodata: dict[int, int] = {}
    joint_valid_count = 0
    joint_valid_area = 0.0
    changed_count = 0
    changed_area = 0.0

    for (ca, cb), cnt in raw_pairs.items():
        a_nd = nodata_a is not None and ca == nodata_a
        b_nd = nodata_b is not None and cb == nodata_b
        if a_nd and b_nd:
            continue
        if a_nd:
            nodata_to_valid[cb] = nodata_to_valid.get(cb, 0) + cnt
            continue
        if b_nd:
            valid_to_nodata[ca] = valid_to_nodata.get(ca, 0) + cnt
            continue
        pair_counts[(ca, cb)] = cnt
        joint_valid_count += cnt
        area_val = raw_areas[(ca, cb)] if raw_areas is not None else 0.0
        if pair_areas is not None:
            pair_areas[(ca, cb)] = area_val
            joint_valid_area += area_val
        if ca != cb:
            changed_count += cnt
            changed_area += area_val

    return TransitionSummary(
        pair_counts=pair_counts,
        pair_areas_m2=pair_areas,
        joint_valid_count=joint_valid_count,
        joint_valid_area_m2=joint_valid_area if raw_areas is not None else None,
        changed_count=changed_count,
        changed_area_m2=changed_area if raw_areas is not None else None,
        nodata_to_valid=nodata_to_valid,
        valid_to_nodata=valid_to_nodata,
        area_method=method,
    )


def format_sw_tile(lat_sw: int, lon_sw: int, lat_digits: int = 2, lon_digits: int = 3) -> str:
    """Formats a southwest-corner degree tile identifier such as `S12E024` or `N45W075`."""
    ns = "N" if lat_sw >= 0 else "S"
    ew = "E" if lon_sw >= 0 else "W"
    return f"{ns}{abs(lat_sw):0{lat_digits}d}{ew}{abs(lon_sw):0{lon_digits}d}"


def parse_sw_tile(tile_id: str) -> tuple[int, int, int, int] | None:
    """Parses a southwest-corner degree tile ID into `(lat_sw, lon_sw, lat_digits, lon_digits)`."""
    s = tile_id.strip().upper()
    if len(s) < 4 or s[0] not in ("N", "S"):
        return None
    ew_pos = next((i for i in range(1, len(s)) if s[i] in ("E", "W")), -1)
    if ew_pos <= 1 or ew_pos >= len(s) - 1:
        return None
    lat_part, lon_part = s[1:ew_pos], s[ew_pos + 1:]
    if not (lat_part.isascii() and lat_part.isdecimal() and lon_part.isascii() and lon_part.isdecimal()):
        return None
    if len(lat_part) > 3 or len(lon_part) > 4:
        return None
    lat_val = int(lat_part) * (1 if s[0] == "N" else -1)
    lon_val = int(lon_part) * (1 if s[ew_pos] == "E" else -1)
    if not (-90 <= lat_val <= 90 and -180 <= lon_val <= 180):
        return None
    return lat_val, lon_val, len(lat_part), len(lon_part)


def missing_grid_tiles(boundary_bbox: BBox, raster_bbox_val: BBox, tile_id: str,
                       step_deg: int) -> tuple[str, ...]:
    """Computes additional southwest-corner `step_deg x step_deg` tiles needed to cover `boundary_bbox`.

    Verifies first that `raster_bbox_val` lies within `tile_id`'s cell `[lat_sw, lat_sw+step] x [lon_sw, lon_sw+step]`;
    returns `()` if the convention cannot be verified.
    """
    if step_deg <= 0 or step_deg > 90:
        return ()
    parsed = parse_sw_tile(tile_id)
    if parsed is None:
        return ()
    lat_sw, lon_sw, lat_d, lon_d = parsed
    # Verify raster extent falls inside the declared tile cell
    if (raster_bbox_val[1] < lat_sw - _BBOX_TOL or raster_bbox_val[3] > lat_sw + step_deg + _BBOX_TOL
            or raster_bbox_val[0] < lon_sw - _BBOX_TOL or raster_bbox_val[2] > lon_sw + step_deg + _BBOX_TOL):
        return ()
    # Enumerate grid cells covering boundary_bbox excluding the supplied tile_id
    b_xmin, b_ymin, b_xmax, b_ymax = boundary_bbox
    lat_idx_min = math.floor((b_ymin + _BBOX_TOL - lat_sw) / step_deg)
    lat_idx_max = math.floor((b_ymax - _BBOX_TOL - lat_sw) / step_deg)
    lon_idx_min = math.floor((b_xmin + _BBOX_TOL - lon_sw) / step_deg)
    lon_idx_max = math.floor((b_xmax - _BBOX_TOL - lon_sw) / step_deg)
    needed: list[str] = []
    for li in range(lat_idx_min, lat_idx_max + 1):
        for lj in range(lon_idx_min, lon_idx_max + 1):
            if li == 0 and lj == 0:
                continue
            t_lat = lat_sw + li * step_deg
            t_lon = lon_sw + lj * step_deg
            if -90 <= t_lat < 90 and -180 <= t_lon < 180:
                needed.append(format_sw_tile(t_lat, t_lon, lat_d, lon_d))
    return tuple(needed)


def flatten_geojson_polygons(geom: object, max_depth: int = 16) -> list[PolygonRings]:
    """Extracts Polygon/MultiPolygon coordinate rings from a GeoJSON geometry dict safely."""
    if not isinstance(geom, dict) or max_depth <= 0:
        return []
    gtype = geom.get("type")
    if gtype == "GeometryCollection":
        out: list[PolygonRings] = []
        geoms = geom.get("geometries")
        if isinstance(geoms, list):
            for member in geoms:
                out.extend(flatten_geojson_polygons(member, max_depth - 1))
        return out
    coords = geom.get("coordinates")
    if not isinstance(coords, list):
        return []
    if gtype == "Polygon":
        rings = _extract_rings(coords)
        return [rings] if rings else []
    if gtype == "MultiPolygon":
        out = []
        for poly in coords:
            if isinstance(poly, list):
                rings = _extract_rings(poly)
                if rings:
                    out.append(rings)
        return out
    return []


def _extract_rings(raw_rings: Sequence[object]) -> PolygonRings:
    rings: PolygonRings = []
    for raw_ring in raw_rings:
        if not isinstance(raw_ring, list):
            raise ValueError("bad_geojson_ring")
        pts: Ring = []
        for item in raw_ring:
            if not (isinstance(item, (list, tuple)) and len(item) >= 2):
                raise ValueError("bad_geojson_coordinate")
            x, y = item[0], item[1]
            if (isinstance(x, bool) or not isinstance(x, (int, float))
                    or isinstance(y, bool) or not isinstance(y, (int, float))):
                raise ValueError("bad_geojson_coordinate")
            # math.isfinite raises OverflowError (an ArithmeticError) on huge integers (> ~308 digits).
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("nonfinite_geojson_coordinate")
            pts.append((float(x), float(y)))
        if len(pts) < 3:
            raise ValueError("degenerate_geojson_ring")
        rings.append(pts)
    return rings


def polygons_bbox(polys: Iterable[PolygonRings]) -> BBox | None:
    min_x = min_y = math.inf
    max_x = max_y = -math.inf
    found = False
    for poly in polys:
        for ring in poly:
            for x, y in ring:
                found = True
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    return (min_x, min_y, max_x, max_y) if found else None
