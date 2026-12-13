"""3D and 2D mesh geometry calculations over decoded metric CityJSON vertices.

All metric calculations assume vertices are already decoded in a verified
projected CRS with metre horizontal and vertical units.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from genai_skopje.pagedcat.load import BuildingRecord, SurfaceGeometry, safe_int


@dataclass(frozen=True)
class RoofFace:
    """One semantic RoofSurface polygon with its 3D area, 2D top-down area, and attributes."""
    surface_index: int
    area_3d: float
    area_2d: float
    z_min: float
    z_max: float
    semantics: Mapping[str, Any]


def ring_vector_area(pts: Sequence[tuple[float, float, float]]) -> tuple[float, float, float]:
    """Newell vector area of a 3D ring, shifted to pts[0] for numerical stability."""
    n = len(pts)
    if n < 3:
        return (0.0, 0.0, 0.0)
    ox, oy, oz = pts[0]
    ax = ay = az = 0.0
    for i in range(n):
        x1, y1, z1 = pts[i][0] - ox, pts[i][1] - oy, pts[i][2] - oz
        nxt = pts[(i + 1) % n]
        x2, y2, z2 = nxt[0] - ox, nxt[1] - oy, nxt[2] - oz
        ax += y1 * z2 - z1 * y2
        ay += z1 * x2 - x1 * z2
        az += x1 * y2 - y1 * x2
    return (0.5 * ax, 0.5 * ay, 0.5 * az)


def _ring_points(ring: object, verts: Sequence[tuple[float, float, float]]) -> list[tuple[float, float, float]] | None:
    if not isinstance(ring, list) or len(ring) < 3:
        return None
    pts: list[tuple[float, float, float]] = []
    n_verts = len(verts)
    for raw_idx in ring:
        idx = safe_int(raw_idx)
        if idx is None or not (0 <= idx < n_verts):
            return None
        pts.append(verts[idx])
    return pts


def polygon_area_3d(rings: object, verts: Sequence[tuple[float, float, float]]) -> float | None:
    """3D surface area of a CityJSON polygon: outer ring magnitude less any inner hole magnitudes."""
    if not isinstance(rings, list) or not rings:
        return None
    ext_pts = _ring_points(rings[0], verts)
    if ext_pts is None:
        return None
    ex, ey, ez = ring_vector_area(ext_pts)
    area = math.sqrt(ex * ex + ey * ey + ez * ez)
    for hole in rings[1:]:
        h_pts = _ring_points(hole, verts)
        if h_pts is None:
            return None
        hx, hy, hz = ring_vector_area(h_pts)
        area -= math.sqrt(hx * hx + hy * hy + hz * hz)
    return max(0.0, area)


def polygon_area_2d(rings: object, verts: Sequence[tuple[float, float, float]]) -> float | None:
    """2D horizontal top-down projected area of a CityJSON polygon (exterior minus interior holes)."""
    if not isinstance(rings, list) or not rings:
        return None
    ext_pts = _ring_points(rings[0], verts)
    if ext_pts is None:
        return None
    area = abs(ring_vector_area(ext_pts)[2])
    for hole in rings[1:]:
        h_pts = _ring_points(hole, verts)
        if h_pts is None:
            return None
        area -= abs(ring_vector_area(h_pts)[2])
    return max(0.0, area)


def _shell_signed_volume(shell: object, verts: Sequence[tuple[float, float, float]],
                         origin: tuple[float, float, float]) -> float | None:
    """Signed volume of one closed polygonal shell via Newell vector area dotted with face centroid / 3."""
    if not isinstance(shell, list) or not shell:
        return None
    ox, oy, oz = origin
    total = 0.0
    for face in shell:
        if not isinstance(face, list) or not face:
            return None
        # Exterior ring plus any interior hole rings (holes have opposite orientation in closed solids).
        for ring in face:
            pts = _ring_points(ring, verts)
            if pts is None:
                return None
            shifted = [(p[0] - ox, p[1] - oy, p[2] - oz) for p in pts]
            n = len(shifted)
            cx = sum(p[0] for p in shifted) / n
            cy = sum(p[1] for p in shifted) / n
            cz = sum(p[2] for p in shifted) / n
            ax = ay = az = 0.0
            for i in range(n):
                p1 = shifted[i]
                p2 = shifted[(i + 1) % n]
                ax += p1[1] * p2[2] - p1[2] * p2[1]
                ay += p1[2] * p2[0] - p1[0] * p2[2]
                az += p1[0] * p2[1] - p1[1] * p2[0]
            total += (cx * ax + cy * ay + cz * az) / 6.0
    return total


def solid_volume(geom: SurfaceGeometry, verts: Sequence[tuple[float, float, float]]) -> float | None:
    """Enclosed 3D volume of a Solid or MultiSolid geometry in cubic metres."""
    if not verts or not geom.boundaries:
        return None
    origin = verts[0]
    if geom.geom_type == "Solid":
        shells = geom.boundaries
        vol = 0.0
        for idx, shell in enumerate(shells):
            sv = _shell_signed_volume(shell, verts, origin)
            if sv is None:
                return None
            vol += abs(sv) if idx == 0 else -abs(sv)
        return max(0.0, vol)
    if geom.geom_type == "MultiSolid":
        total = 0.0
        for solid in geom.boundaries:
            if not isinstance(solid, list) or not solid:
                return None
            for idx, shell in enumerate(solid):
                sv = _shell_signed_volume(shell, verts, origin)
                if sv is None:
                    return None
                total += abs(sv) if idx == 0 else -abs(sv)
        return max(0.0, total)
    return None


def _iter_semantic_faces(geom: SurfaceGeometry) -> list[tuple[Any, int | None]]:
    """Pair each polygonal face of a Solid/MultiSolid/MultiSurface with its semantic surface index."""
    pairs: list[tuple[Any, int | None]] = []
    if geom.geom_type == "Solid":
        for s_idx, shell in enumerate(geom.boundaries):
            if not isinstance(shell, list):
                continue
            vals = (geom.semantic_values[s_idx]
                    if s_idx < len(geom.semantic_values) and isinstance(geom.semantic_values[s_idx], list)
                    else [])
            for f_idx, face in enumerate(shell):
                raw_sv = vals[f_idx] if f_idx < len(vals) else None
                pairs.append((face, safe_int(raw_sv) if raw_sv is not None else None))
    elif geom.geom_type == "MultiSolid":
        for sol_idx, solid in enumerate(geom.boundaries):
            if not isinstance(solid, list):
                continue
            sol_vals = (geom.semantic_values[sol_idx]
                        if sol_idx < len(geom.semantic_values) and isinstance(geom.semantic_values[sol_idx], list)
                        else [])
            for s_idx, shell in enumerate(solid):
                if not isinstance(shell, list):
                    continue
                vals = sol_vals[s_idx] if s_idx < len(sol_vals) and isinstance(sol_vals[s_idx], list) else []
                for f_idx, face in enumerate(shell):
                    raw_sv = vals[f_idx] if f_idx < len(vals) else None
                    pairs.append((face, safe_int(raw_sv) if raw_sv is not None else None))
    elif geom.geom_type == "MultiSurface":
        for f_idx, face in enumerate(geom.boundaries):
            raw_sv = geom.semantic_values[f_idx] if f_idx < len(geom.semantic_values) else None
            pairs.append((face, safe_int(raw_sv) if raw_sv is not None else None))
    return pairs


def _lod_sort_key(lod: str) -> tuple[float, str]:
    try:
        return (float(lod), lod)
    except ValueError:
        return (-1.0, lod)


def best_solid(building: BuildingRecord, lod: str = "") -> SurfaceGeometry | None:
    """Return the Solid/MultiSolid geometry at `lod` (or highest available LoD when `lod` is empty)."""
    solids = [g for g in building.geometries if g.geom_type in ("Solid", "MultiSolid")]
    if not solids:
        return None
    if lod:
        for g in solids:
            if g.lod == lod:
                return g
        return None
    return max(solids, key=lambda g: _lod_sort_key(g.lod))


def roof_faces(building: BuildingRecord, lod: str = "") -> tuple[str, list[RoofFace]]:
    """Extract all semantic RoofSurface faces for `building` at `lod` (or highest LoD with roofs)."""
    candidates = [g for g in building.geometries if any(s.get("type") == "RoofSurface" for s in g.surfaces)]
    if not candidates:
        return "", []
    if lod:
        chosen = next((g for g in candidates if g.lod == lod), None)
    else:
        chosen = max(candidates, key=lambda g: _lod_sort_key(g.lod))
    if chosen is None:
        return "", []
    faces: list[RoofFace] = []
    for face, s_idx in _iter_semantic_faces(chosen):
        if s_idx is None or not (0 <= s_idx < len(chosen.surfaces)):
            continue
        sem = chosen.surfaces[s_idx]
        if sem.get("type") != "RoofSurface":
            continue
        a3 = polygon_area_3d(face, building.vertices)
        a2 = polygon_area_2d(face, building.vertices)
        if a3 is None or a2 is None:
            continue
        ext_pts = _ring_points(face[0], building.vertices)
        if not ext_pts:
            continue
        zs = [p[2] for p in ext_pts]
        faces.append(RoofFace(s_idx, a3, a2, min(zs), max(zs), sem))
    return chosen.lod, faces


def ground_area_2d(building: BuildingRecord, lod: str = "") -> float | None:
    """Total 2D horizontal area of semantic GroundSurface faces for schema-free area-field discovery."""
    candidates = [g for g in building.geometries if any(s.get("type") == "GroundSurface" for s in g.surfaces)]
    if not candidates:
        return None
    chosen = (next((g for g in candidates if g.lod == lod), None)
              if lod else max(candidates, key=lambda g: _lod_sort_key(g.lod)))
    if chosen is None:
        return None
    total = 0.0
    found = False
    for face, s_idx in _iter_semantic_faces(chosen):
        if s_idx is None or not (0 <= s_idx < len(chosen.surfaces)):
            continue
        if chosen.surfaces[s_idx].get("type") != "GroundSurface":
            continue
        a2 = polygon_area_2d(face, building.vertices)
        if a2 is not None:
            total += a2
            found = True
    return total if found else None
