"""Streaming GeoTIFF paired-raster engine with exact point-in-polygon zoning and disk/memory caching.

Reads single-band floating-point GeoTIFF pairs chunk-by-chunk using `readers.geotiff.decode_chunk` and `numpy`,
subtracts `upper - lower` in float64 on the intersection of valid-pixel masks, tracks NoData exclusions explicitly,
computes per-zone and pairwise union/overlap statistics in a single streaming pass, and caches derived summaries in
memory and optionally in `cache_dir`.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from genai_skopje.config import ReaderSettings
from genai_skopje.elevation.load import RasterLayer, RasterPair, ZoneFeature
from genai_skopje.readers import Input
from genai_skopje.readers.geotiff import Affine, RasterImage, decode_chunk
from genai_skopje.readers.tiff import byte_source

_CACHE_VERSION = 2
_MEM_CACHE_MAX = 16
_MEM_CACHE: OrderedDict[str, "PairRasterAnalysis"] = OrderedDict()
_HALF = Fraction(1, 2)


def _make_input(path: Path) -> Input:
    return Input(path.name, path.stat().st_size, lambda: path.open("rb"))


def _nodata_target(image: RasterImage) -> float | None:
    """Return the NoData float value represented at the raster's sample precision, or None if NaN/absent."""
    val = image.nodata
    if val is None or math.isnan(val):
        return None
    if image.sample_format == "float" and image.bits == 32:
        try:
            return float(struct.unpack("<f", struct.pack("<f", val))[0])
        except OverflowError:
            return None
    return float(val)


def _valid_mask(arr: np.ndarray, nodata: float | None) -> np.ndarray:
    mask = ~np.isnan(arr)
    if nodata is not None:
        mask &= arr != nodata
    return mask


def _to_frac(val: float) -> Fraction:
    """Convert a finite float via its shortest decimal form to an exact Fraction."""
    return Fraction(Decimal(str(val)))


def _exact_ring_classify_point(
    fx: Fraction, fy: Fraction, ring_f: Sequence[tuple[Fraction, Fraction]]
) -> tuple[bool, bool]:
    """Return exact rational (strictly_inside, on_boundary) for one point and a closed ring."""
    inside = False
    for idx in range(len(ring_f) - 1):
        x1, y1 = ring_f[idx]
        x2, y2 = ring_f[idx + 1]
        if (fx - x1) * (y2 - y1) == (fy - y1) * (x2 - x1):
            if (x1 <= fx <= x2 or x2 <= fx <= x1) and (y1 <= fy <= y2 or y2 <= fy <= y1):
                return False, True
        if (y1 > fy) != (y2 > fy):
            x_int = x1 + (fy - y1) * (x2 - x1) / (y2 - y1)
            if fx < x_int:
                inside = not inside
    return inside, False


def _ring_classify(
    px: np.ndarray,
    py: np.ndarray,
    ring: Sequence[tuple[float, float]],
    transform_origin: tuple[Affine, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (strictly_inside, on_boundary) boolean masks for a closed linear ring.

    Uses fast vectorized float64 ray casting for points far from ring edges, and exact rational
    Fraction arithmetic for every pixel centre near an edge or vertex horizontal ray, guaranteeing
    exact boundary inclusion even at large projected coordinates (10^5-10^7).
    """
    inside = np.zeros(px.shape, dtype=bool)
    on_bdy = np.zeros(px.shape, dtype=bool)
    near = np.zeros(px.shape, dtype=bool)
    for idx in range(len(ring) - 1):
        x1, y1 = ring[idx]
        x2, y2 = ring[idx + 1]
        dx, dy = x2 - x1, y2 - y1
        scale = max(abs(x1), abs(x2), abs(y1), abs(y2), 1.0)
        eps_coord = 1e-6 * scale
        band = 1e-6 * (abs(dx) + abs(dy) + scale)
        cross = (px - x1) * dy - (py - y1) * dx
        in_x = (px >= min(x1, x2) - eps_coord) & (px <= max(x1, x2) + eps_coord)
        in_y = (py >= min(y1, y2) - eps_coord) & (py <= max(y1, y2) + eps_coord)
        near |= (np.abs(cross) <= band) & in_x & in_y
        # Protect horizontal ray intersections passing near a vertex from float rounding.
        near |= (np.abs(py - y1) <= 1e-9 * scale) & (px <= max(x1, x2) + eps_coord)
        cond = (y1 > py) != (y2 > py)
        if np.any(cond):
            x_int = x1 + (py[cond] - y1) * dx / dy
            inside[cond] ^= px[cond] < x_int

    if np.any(near):
        ring_f = tuple((_to_frac(x), _to_frac(y)) for x, y in ring)
        if transform_origin is not None:
            t, r0, c0 = transform_origin
            fa, fb, fd = _to_frac(t.a), _to_frac(t.b), _to_frac(t.d)
            fe, ff, fh = _to_frac(t.e), _to_frac(t.f), _to_frac(t.h)
            for ri, ci in zip(*np.nonzero(near)):
                fc = Fraction(int(c0 + ci)) + _HALF
                fr = Fraction(int(r0 + ri)) + _HALF
                fx = fa * fc + fb * fr + fd
                fy = fe * fc + ff * fr + fh
                ei, eb = _exact_ring_classify_point(fx, fy, ring_f)
                inside[ri, ci] = ei
                on_bdy[ri, ci] = eb
        else:
            for ri, ci in zip(*np.nonzero(near)):
                fx = _to_frac(float(px[ri, ci]))
                fy = _to_frac(float(py[ri, ci]))
                ei, eb = _exact_ring_classify_point(fx, fy, ring_f)
                inside[ri, ci] = ei
                on_bdy[ri, ci] = eb

    return inside & ~on_bdy, on_bdy


def _zone_chunk_masks(
    zone: ZoneFeature,
    px: np.ndarray,
    py: np.ndarray,
    transform_origin: tuple[Affine, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (selected_mask, hole_interior_mask) for pixel centres in a chunk.

    Boundary rule: pixel centre on or inside exterior ring is included; strictly interior points of holes are
    excluded (hole boundary points remain included).
    """
    selected = np.zeros(px.shape, dtype=bool)
    hole_int = np.zeros(px.shape, dtype=bool)
    for ext, holes in zone.polygons:
        ext_in, ext_bdy = _ring_classify(px, py, ext, transform_origin)
        poly_mask = ext_in | ext_bdy
        for hole in holes:
            h_in, _ = _ring_classify(px, py, hole, transform_origin)
            hole_int |= h_in & poly_mask
            poly_mask &= ~h_in
        selected |= poly_mask
    return selected, hole_int


def _zone_bbox(zone: ZoneFeature) -> tuple[float, float, float, float]:
    xs = [pt[0] for ext, _ in zone.polygons for pt in ext]
    ys = [pt[1] for ext, _ in zone.polygons for pt in ext]
    return min(xs), min(ys), max(xs), max(ys)


def _chunk_bbox(t: Affine, r0: int, c0: int, rows: int, cols: int) -> tuple[float, float, float, float]:
    corners = (
        (t.a * c0 + t.b * r0 + t.d, t.e * c0 + t.f * r0 + t.h),
        (t.a * (c0 + cols) + t.b * r0 + t.d, t.e * (c0 + cols) + t.f * r0 + t.h),
        (t.a * c0 + t.b * (r0 + rows) + t.d, t.e * c0 + t.f * (r0 + rows) + t.h),
        (t.a * (c0 + cols) + t.b * (r0 + rows) + t.d, t.e * (c0 + cols) + t.f * (r0 + rows) + t.h),
    )
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return min(xs), min(ys), max(xs), max(ys)


def _bboxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def _chunk_centres(t: Affine, r0: int, c0: int, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    cs = np.arange(c0, c0 + cols, dtype=np.float64) + 0.5
    rs = np.arange(r0, r0 + rows, dtype=np.float64) + 0.5
    if not t.rotated:
        xs = t.a * cs + t.d
        ys = t.f * rs + t.h
        return np.meshgrid(xs, ys)
    cc, rr = np.meshgrid(cs, rs)
    return t.a * cc + t.b * rr + t.d, t.e * cc + t.f * rr + t.h


def _ge_threshold_mask(diff: np.ndarray, threshold: float, precision: float | None) -> np.ndarray:
    """Compare diff >= threshold, optionally rounding diff to `precision` (e.g., 0.01) first."""
    if precision is not None and precision > 0:
        inv = round(1.0 / precision)
        if inv > 0 and math.isclose(inv * precision, 1.0, rel_tol=1e-9):
            return np.rint(diff * inv) >= round(threshold * inv)
        return np.rint(diff / precision) * precision >= threshold - 1e-12
    return diff >= threshold


@dataclass(frozen=True)
class TileStats:
    total_pixels: int
    valid_upper: int
    valid_lower: int
    valid_both: int
    upper_no_lower: int
    lower_no_upper: int
    nodata_excluded: int
    neg_diff_count: int
    ge_threshold_count: int
    min_diff: float | None
    max_diff: float | None
    mean_diff: float | None


@dataclass(frozen=True)
class ZoneStats:
    name: str
    feature_id: str
    selected_geom_pixels: int
    valid_both: int
    nodata_excluded: int
    ge_threshold_count: int
    raw_min: float | None
    raw_max: float | None
    raw_mean: float | None
    admissible_count: int
    fail_admissible_count: int
    admissible_mean: float | None
    admissible_p95: float | None
    hole_valid_pixels: int
    hole_ge_threshold_count: int


@dataclass(frozen=True)
class PairRasterAnalysis:
    threshold: float | None
    precision: float | None
    adm_low: float | None
    adm_high: float | None
    tile: TileStats
    zones: tuple[ZoneStats, ...]
    # Map "i:j" (i < j) -> count of valid pixels >= threshold inside BOTH zone i and zone j.
    pair_overlap_ge: dict[str, int]

    def zone_index(self, name: str) -> int | None:
        low = name.lower()
        for idx, z in enumerate(self.zones):
            if z.name.lower() == low:
                return idx
        return None

    def overlap_ge(self, i: int, j: int) -> int:
        if i == j:
            return self.zones[i].ge_threshold_count
        lo, hi = (i, j) if i < j else (j, i)
        return self.pair_overlap_ge.get(f"{lo}:{hi}", 0)

    def union_ge(self, i: int, j: int) -> int:
        if i == j:
            return self.zones[i].ge_threshold_count
        return self.zones[i].ge_threshold_count + self.zones[j].ge_threshold_count - self.overlap_ge(i, j)


def _cache_key(
    pair: RasterPair,
    zones: Sequence[ZoneFeature],
    threshold: float | None,
    precision: float | None,
    adm_range: tuple[float, float] | None,
) -> str:
    h = hashlib.sha256()
    parts = [
        f"v{_CACHE_VERSION}",
        pair.upper.source.sha256,
        pair.lower.source.sha256,
        zones[0].source.sha256 if zones else "",
        str(len(zones)),
        "" if threshold is None else f"{threshold:.12g}",
        "" if precision is None else f"{precision:.12g}",
        "" if adm_range is None else f"{adm_range[0]:.12g}:{adm_range[1]:.12g}",
    ]
    h.update("|".join(parts).encode("utf-8"))
    return h.hexdigest()[:32]


def _load_disk_cache(cache_dir: Path | None, key: str) -> PairRasterAnalysis | None:
    if cache_dir is None:
        return None
    path = cache_dir / "elevation" / f"{key}.json"
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        tile = TileStats(**raw["tile"])
        zones = tuple(ZoneStats(**z) for z in raw["zones"])
        overlaps = {str(k): int(v) for k, v in raw["pair_overlap_ge"].items()}
        return PairRasterAnalysis(
            threshold=None if raw["threshold"] is None else float(raw["threshold"]),
            precision=None if raw["precision"] is None else float(raw["precision"]),
            adm_low=None if raw["adm_low"] is None else float(raw["adm_low"]),
            adm_high=None if raw["adm_high"] is None else float(raw["adm_high"]),
            tile=tile,
            zones=zones,
            pair_overlap_ge=overlaps,
        )
    except Exception:
        return None


def _save_disk_cache(cache_dir: Path | None, key: str, result: PairRasterAnalysis) -> None:
    if cache_dir is None:
        return
    try:
        folder = cache_dir / "elevation"
        folder.mkdir(parents=True, exist_ok=True)
        payload = {
            "threshold": result.threshold,
            "precision": result.precision,
            "adm_low": result.adm_low,
            "adm_high": result.adm_high,
            "tile": asdict(result.tile),
            "zones": [asdict(z) for z in result.zones],
            "pair_overlap_ge": result.pair_overlap_ge,
        }
        tmp = folder / f"{key}.tmp"
        dst = folder / f"{key}.json"
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(dst)
    except OSError:
        pass


def _iter_aligned_chunks(
    upper: RasterLayer, lower: RasterLayer, rsettings: ReaderSettings
):
    """Yield (r0, c0, rows, cols, arr_upper_f64, arr_lower_f64) streaming chunk-by-chunk."""
    ui, li = upper.image, lower.image
    same_layout = (
        ui.tiled == li.tiled
        and ui.chunk_width == li.chunk_width
        and ui.chunk_height == li.chunk_height
        and len(ui.offsets) == len(li.offsets)
    )
    with byte_source(_make_input(upper.path), rsettings, rsettings.max_raster_memory_bytes) as bs_u, \
         byte_source(_make_input(lower.path), rsettings, rsettings.max_raster_memory_bytes) as bs_l:
        if same_layout:
            for idx in range(len(ui.offsets)):
                _, r0, c0, rows, cols, vals_u = decode_chunk(bs_u, ui, idx)[0]
                _, lr0, lc0, lrows, lcols, vals_l = decode_chunk(bs_l, li, idx)[0]
                assert (r0, c0, rows, cols) == (lr0, lc0, lrows, lcols)
                au = np.asarray(vals_u, dtype=np.float64).reshape(rows, cols)
                al = np.asarray(vals_l, dtype=np.float64).reshape(rows, cols)
                yield r0, c0, rows, cols, au, al
        else:
            # General fallback when upper and lower use different tiling/stripping layouts.
            au_full = np.empty((ui.height, ui.width), dtype=np.float64)
            for idx in range(len(ui.offsets)):
                _, r0, c0, rows, cols, vals = decode_chunk(bs_u, ui, idx)[0]
                au_full[r0:r0 + rows, c0:c0 + cols] = np.asarray(vals, dtype=np.float64).reshape(rows, cols)
            al_full = np.empty((li.height, li.width), dtype=np.float64)
            for idx in range(len(li.offsets)):
                _, r0, c0, rows, cols, vals = decode_chunk(bs_l, li, idx)[0]
                al_full[r0:r0 + rows, c0:c0 + cols] = np.asarray(vals, dtype=np.float64).reshape(rows, cols)
            step = 512
            for r0 in range(0, ui.height, step):
                r1 = min(r0 + step, ui.height)
                yield r0, 0, r1 - r0, ui.width, au_full[r0:r1, :], al_full[r0:r1, :]


def _zones_compatible(pair: RasterPair, zones: Sequence[ZoneFeature]) -> bool:
    if not zones:
        return False
    zcrs = zones[0].crs
    if zcrs.kind != pair.crs.kind:
        return False
    if zcrs.epsg is not None and pair.crs.epsg is not None and zcrs.epsg != pair.crs.epsg:
        return False
    return True


def _tile_base_key(pair: RasterPair) -> str:
    h = hashlib.sha256()
    h.update(f"v{_CACHE_VERSION}|tilebase|{pair.upper.source.sha256}|{pair.lower.source.sha256}".encode("utf-8"))
    return h.hexdigest()[:32]


def _load_tile_base_cache(cache_dir: Path | None, pair: RasterPair) -> TileStats | None:
    if cache_dir is None:
        return None
    path = cache_dir / "elevation" / f"tile_{_tile_base_key(pair)}.json"
    if not path.is_file():
        return None
    try:
        return TileStats(**json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        return None


def _save_tile_base_cache(cache_dir: Path | None, pair: RasterPair, tile: TileStats) -> None:
    if cache_dir is None:
        return
    try:
        folder = cache_dir / "elevation"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"tile_{_tile_base_key(pair)}.tmp"
        dst = folder / f"tile_{_tile_base_key(pair)}.json"
        tmp.write_text(json.dumps(asdict(tile)), encoding="utf-8")
        tmp.replace(dst)
    except OSError:
        pass


def analyze_raster_pair(
    pair: RasterPair,
    zones: Sequence[ZoneFeature],
    rsettings: ReaderSettings,
    *,
    threshold: float | None = None,
    precision: float | None = None,
    adm_range: tuple[float, float] | None = None,
    cache_dir: Path | None = None,
) -> PairRasterAnalysis:
    """Stream-compute tile, zone, hole, and pairwise overlap statistics for an aligned raster pair."""
    active_zones = tuple(zones) if _zones_compatible(pair, zones) else ()
    key = _cache_key(pair, active_zones, threshold, precision, adm_range)
    if key in _MEM_CACHE:
        _MEM_CACHE.move_to_end(key)
        return _MEM_CACHE[key]
    cached = _load_disk_cache(cache_dir, key)
    if cached is not None:
        _remember(key, cached)
        return cached
    if not active_zones and threshold is None and precision is None:
        base_tile = _load_tile_base_cache(cache_dir, pair)
        if base_tile is not None:
            res = PairRasterAnalysis(None, None, None, None, base_tile, (), {})
            _remember(key, res)
            return res

    result = _compute_pair_analysis(pair, active_zones, rsettings, threshold, precision, adm_range)
    _remember(key, result)
    _save_disk_cache(cache_dir, key, result)
    _save_tile_base_cache(cache_dir, pair, result.tile)
    return result


def _remember(key: str, result: PairRasterAnalysis) -> None:
    _MEM_CACHE[key] = result
    _MEM_CACHE.move_to_end(key)
    while len(_MEM_CACHE) > _MEM_CACHE_MAX:
        _MEM_CACHE.popitem(last=False)


def _compute_pair_analysis(
    pair: RasterPair,
    zones: Sequence[ZoneFeature],
    rsettings: ReaderSettings,
    threshold: float | None,
    precision: float | None,
    adm_range: tuple[float, float] | None,
) -> PairRasterAnalysis:
    nd_u = _nodata_target(pair.upper.image)
    nd_l = _nodata_target(pair.lower.image)
    t = pair.transform

    nz = len(zones)
    z_bboxes = [_zone_bbox(z) for z in zones]

    total_px = pair.width * pair.height
    valid_u_tot = 0
    valid_l_tot = 0
    valid_b_tot = 0
    u_no_l_tot = 0
    l_no_u_tot = 0
    neg_tot = 0
    ge_tot = 0
    tile_sum = 0.0
    tile_min: float | None = None
    tile_max: float | None = None

    # Per-zone accumulators
    z_sel_geom = [0] * nz
    z_valid = [0] * nz
    z_ge = [0] * nz
    z_sum = [0.0] * nz
    z_min: list[float | None] = [None] * nz
    z_max: list[float | None] = [None] * nz
    z_adm_cnt = [0] * nz
    z_adm_fail = [0] * nz
    z_adm_sum = [0.0] * nz
    z_adm_chunks: list[list[np.ndarray]] = [[] for _ in range(nz)]
    z_hole_valid = [0] * nz
    z_hole_ge = [0] * nz
    pair_overlap: dict[str, int] = {}

    for r0, c0, rows, cols, au, al in _iter_aligned_chunks(pair.upper, pair.lower, rsettings):
        vu = _valid_mask(au, nd_u)
        vl = _valid_mask(al, nd_l)
        vb = vu & vl

        valid_u_tot += int(np.sum(vu))
        valid_l_tot += int(np.sum(vl))
        nb = int(np.sum(vb))
        valid_b_tot += nb
        u_no_l_tot += int(np.sum(vu & ~vl))
        l_no_u_tot += int(np.sum(vl & ~vu))

        diff = np.empty_like(au)
        diff.fill(np.nan)
        if nb:
            d_valid = au[vb] - al[vb]
            diff[vb] = d_valid
            neg_tot += int(np.sum(d_valid < 0.0))
            if threshold is not None:
                ge_tot += int(np.sum(_ge_threshold_mask(d_valid, threshold, precision)))
            tile_sum += float(np.sum(d_valid))
            cmin = float(np.min(d_valid))
            cmax = float(np.max(d_valid))
            tile_min = cmin if tile_min is None else min(tile_min, cmin)
            tile_max = cmax if tile_max is None else max(tile_max, cmax)

        if not nz:
            continue
        cbbox = _chunk_bbox(t, r0, c0, rows, cols)
        hit_zones = [zi for zi in range(nz) if _bboxes_overlap(cbbox, z_bboxes[zi])]
        if not hit_zones:
            continue

        px, py = _chunk_centres(t, r0, c0, rows, cols)
        ge_chunk = (vb & _ge_threshold_mask(diff, threshold, precision)) if threshold is not None else None
        chunk_zone_ge_masks: dict[int, np.ndarray] = {}
        origin_info = (t, r0, c0)

        for zi in hit_zones:
            sel_m, hole_m = _zone_chunk_masks(zones[zi], px, py, origin_info)
            z_sel_geom[zi] += int(np.sum(sel_m))
            zv = sel_m & vb
            n_zv = int(np.sum(zv))
            if n_zv:
                z_valid[zi] += n_zv
                vals = diff[zv]
                z_sum[zi] += float(np.sum(vals))
                v_min = float(np.min(vals))
                v_max = float(np.max(vals))
                z_min[zi] = v_min if z_min[zi] is None else min(z_min[zi], v_min)
                z_max[zi] = v_max if z_max[zi] is None else max(z_max[zi], v_max)
                if ge_chunk is not None:
                    z_ge_m = sel_m & ge_chunk
                    n_zge = int(np.sum(z_ge_m))
                    z_ge[zi] += n_zge
                    if n_zge:
                        chunk_zone_ge_masks[zi] = z_ge_m
                if adm_range is not None:
                    lo_a, hi_a = adm_range
                    am = (vals >= lo_a) & (vals <= hi_a)
                    av = vals[am]
                    n_a = int(av.size)
                    z_adm_cnt[zi] += n_a
                    z_adm_fail[zi] += n_zv - n_a
                    if n_a:
                        z_adm_sum[zi] += float(np.sum(av))
                        z_adm_chunks[zi].append(av)
            if np.any(hole_m):
                hv = hole_m & vb
                n_hv = int(np.sum(hv))
                if n_hv:
                    z_hole_valid[zi] += n_hv
                    if ge_chunk is not None:
                        z_hole_ge[zi] += int(np.sum(hole_m & ge_chunk))

        active_ge_ids = sorted(chunk_zone_ge_masks.keys())
        for idx_a in range(len(active_ge_ids)):
            za = active_ge_ids[idx_a]
            ma = chunk_zone_ge_masks[za]
            for idx_b in range(idx_a + 1, len(active_ge_ids)):
                zb = active_ge_ids[idx_b]
                ov = int(np.sum(ma & chunk_zone_ge_masks[zb]))
                if ov:
                    pkey = f"{za}:{zb}"
                    pair_overlap[pkey] = pair_overlap.get(pkey, 0) + ov

    tile_stats = TileStats(
        total_pixels=total_px,
        valid_upper=valid_u_tot,
        valid_lower=valid_l_tot,
        valid_both=valid_b_tot,
        upper_no_lower=u_no_l_tot,
        lower_no_upper=l_no_u_tot,
        nodata_excluded=total_px - valid_b_tot,
        neg_diff_count=neg_tot,
        ge_threshold_count=ge_tot,
        min_diff=tile_min,
        max_diff=tile_max,
        mean_diff=(tile_sum / valid_b_tot) if valid_b_tot else None,
    )

    zone_stats: list[ZoneStats] = []
    for zi, z in enumerate(zones):
        p95: float | None = None
        if z_adm_chunks[zi]:
            all_adm = np.concatenate(z_adm_chunks[zi])
            p95 = float(np.percentile(all_adm, 95, method="linear"))
        zone_stats.append(
            ZoneStats(
                name=z.name,
                feature_id=z.feature_id,
                selected_geom_pixels=z_sel_geom[zi],
                valid_both=z_valid[zi],
                nodata_excluded=z_sel_geom[zi] - z_valid[zi],
                ge_threshold_count=z_ge[zi],
                raw_min=z_min[zi],
                raw_max=z_max[zi],
                raw_mean=(z_sum[zi] / z_valid[zi]) if z_valid[zi] else None,
                admissible_count=z_adm_cnt[zi],
                fail_admissible_count=z_adm_fail[zi],
                admissible_mean=(z_adm_sum[zi] / z_adm_cnt[zi]) if z_adm_cnt[zi] else None,
                admissible_p95=p95,
                hole_valid_pixels=z_hole_valid[zi],
                hole_ge_threshold_count=z_hole_ge[zi],
            )
        )

    return PairRasterAnalysis(
        threshold=threshold,
        precision=precision,
        adm_low=adm_range[0] if adm_range else None,
        adm_high=adm_range[1] if adm_range else None,
        tile=tile_stats,
        zones=tuple(zone_stats),
        pair_overlap_ge=pair_overlap,
    )
