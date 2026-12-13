"""The five compact fact kinds of the paged CityJSON building catalog family.

Kinds:
  1. catalog_inventory   — distinct buildings, page counts, pagination counters, completeness
  2. mesh_volume         — enclosed 3D solid mesh volume and LoD-to-LoD volume comparisons
  3. roof_surface        — 3D vs 2D top-down roof mesh area and comparison with published roof-area fields
  4. roof_screen_pv      — screened roof surface area, hypothetical PV nameplate capacity, energy-yield availability
  5. building_attributes — missing/null numeric fields vs geometry, and date/construction-year attribute audits

All schema field discovery (published roof-area fields, null numeric fields, date/year fields)
is dynamic from geometry and attribute types — zero dataset-specific column names are hardcoded.
All cue words come from AnsweringSettings (settings.toml, prefix `pagedcat_`).
"""

import math
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.pagedcat.entities import Params, base_tokens, has_cue
from genai_skopje.pagedcat.geometry import best_solid, ground_area_2d, roof_faces, solid_volume
from genai_skopje.pagedcat.load import BuildingRecord, Catalog, safe_float, safe_int

KINDS = (
    Kind("catalog_inventory", "How many distinct buildings are downloaded across catalog pages, how actual feature "
                              "arrays compare to page counters, and whether the extract is complete."),
    Kind("mesh_volume", "Enclosed 3D solid mesh volume computed from decoded vertices at one LoD or compared "
                        "between two LoDs."),
    Kind("roof_surface", "3D roof surface area and 2D top-down projected roof area from semantic roof faces, "
                         "and comparison against published roof-area attributes."),
    Kind("roof_screen_pv", "Total roof surface area passing orientation/tilt screening criteria across distinct "
                           "buildings, hypothetical peak PV nameplate capacity, and whether annual yield data exists."),
    Kind("building_attributes", "Building attribute audits: missing or null numeric attributes compared with "
                                "present roof heights and mesh geometry, and construction year versus registration dates."),
)

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ].*)?$")
_YEAR_MIN = 1000
_YEAR_MAX = 2100


def fmt_dec(value: float, places: int) -> str:
    """Format a finite float with Decimal ROUND_HALF_UP safely."""
    if not math.isfinite(value):
        return "0"
    places = max(0, min(places, 6))
    try:
        q = Decimal(10) ** (-places)
        return str(Decimal(str(value)).quantize(q, rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError):
        return f"{value:.{places}f}"


def _ref_building(bld: BuildingRecord, attr: str = "") -> RowRef:
    base = f"features/{bld.feature_index}/CityObjects/{bld.building_id}"
    field = f"{base}/attributes/{attr}" if attr else base
    return RowRef(file=bld.page_source_id, row=None, field=field)


def _ref_page(source_id: str, field: str = "features") -> RowRef:
    return RowRef(file=source_id, row=None, field=field)


def sure_kinds(catalog: Catalog, part: str, params: Params, cfg: AnsweringSettings) -> list[str]:
    """Determine sure kinds strictly from `part` (Question text) and cfg cue words."""
    if not part or not catalog.buildings:
        return []

    low = part.lower()
    toks = base_tokens(low)
    has_vol = has_cue(part, cfg.pagedcat_volume_words, tokens=toks, lowered=low)
    has_roof = has_cue(part, cfg.pagedcat_roof_words, tokens=toks, lowered=low)
    has_pv = has_cue(part, cfg.pagedcat_pv_words, tokens=toks, lowered=low)
    has_energy = has_cue(part, cfg.pagedcat_energy_words, tokens=toks, lowered=low)
    has_inv = has_cue(part, cfg.pagedcat_inventory_words, tokens=toks, lowered=low)
    has_page = has_cue(part, cfg.pagedcat_page_words, tokens=toks, lowered=low)
    has_date = has_cue(part, cfg.pagedcat_date_words, tokens=toks, lowered=low)
    has_null = has_cue(part, cfg.pagedcat_null_words, tokens=toks, lowered=low)
    has_building = has_cue(part, cfg.pagedcat_building_words, tokens=toks, lowered=low)
    has_area = has_cue(part, cfg.pagedcat_area_words, tokens=toks, lowered=low)
    has_topdown = has_cue(part, cfg.pagedcat_topdown_words, tokens=toks, lowered=low)
    has_attr = has_cue(part, cfg.pagedcat_attr_words, tokens=toks, lowered=low)

    out: list[str] = []

    # 1. Volume questions (single LoD or two-LoD comparison)
    if has_vol:
        out.append("mesh_volume")

    # 2. PV screen / panel capacity / annual energy generation
    if has_pv or has_energy:
        out.append("roof_screen_pv")

    # 3. Null/missing attribute or date/construction-year audit on an anchored building
    if (has_date or has_null) and params.building_ids:
        out.append("building_attributes")

    # 4. Roof 3D vs 2D area / published roof-area attribute comparison
    if (has_roof and (has_area or has_topdown or has_attr)) and not has_pv and not has_null:
        out.append("roof_surface")
    elif has_attr and has_area and params.building_ids and "roof_surface" not in out:
        out.append("roof_surface")

    # 5. Catalog inventory / distinct buildings / completeness across pages
    if has_inv and (has_page or (has_building and not out)):
        out.append("catalog_inventory")

    return list(dict.fromkeys(out))


# ------------------------------------------------------------------ kind 1: catalog_inventory

def _facts_catalog_inventory(catalog: Catalog, part: str, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    distinct_n = len(catalog.buildings)
    total_feats = sum(p.feature_count for p in catalog.pages)
    total_cos = sum(p.city_object_count for p in catalog.pages)
    dups = [bid for bid, srcs in catalog.occurrences.items() if len(srcs) > 1]
    returned_vals = [p.number_returned for p in catalog.pages if p.number_returned is not None]
    matched_vals = [p.number_matched for p in catalog.pages if p.number_matched is not None]
    has_next = any("next" in p.link_rels for p in catalog.pages)

    refs = tuple(_ref_page(p.source.source_id, "features") for p in catalog.pages[:3])
    meta_refs = tuple(_ref_page(p.source.source_id, "numberMatched") for p in catalog.pages[:3])

    page_bits = []
    for p in catalog.pages:
        bit = f"{p.page_name}: {p.feature_count} features"
        if p.number_returned is not None:
            bit += f" (numberReturned = {p.number_returned})"
        if p.number_matched is not None:
            bit += f", numberMatched = {p.number_matched}"
        if "next" in p.link_rels:
            bit += ", has next link"
        page_bits.append(bit)
    pages_summary = "; ".join(page_bits)

    is_incomplete = (
        has_next
        or any(p.number_matched is not None and p.feature_count < p.number_matched for p in catalog.pages)
        or any(p.number_returned is not None and p.feature_count < p.number_returned for p in catalog.pages)
    )

    dup_note = (f" ({len(dups)} building appears on multiple pages: {', '.join(dups)})"
                if dups else " (no duplicate building IDs across pages)")
    ret_note = f", summed numberReturned = {sum(returned_vals)}" if returned_vals else ""

    count_sentence = (
        f"Across the {len(catalog.pages)} pages, {distinct_n} distinct buildings were downloaded "
        f"({total_feats} feature entries{dup_note}, {total_cos} CityObjects including child parts{ret_note})."
    )
    count_keys = tuple(dict.fromkeys([
        str(distinct_n),
        str(total_feats),
        *([] if not returned_vals else [str(sum(returned_vals))]),
        str(total_cos),
    ]))[:4]
    count_fact = Fact(
        topic="overview",
        name="distinct downloaded buildings",
        value=distinct_n,
        unit="count",
        refs=refs,
        sentence=count_sentence,
        keys=count_keys,
    )

    if is_incomplete:
        comp_sentence = (
            f"No, these pages are not a complete inventory: only {distinct_n} distinct buildings are present "
            f"({pages_summary})."
        )
        comp_keys = tuple(dict.fromkeys([
            "not a complete",
            str(distinct_n),
            *(str(v) for v in matched_vals[:2]),
        ]))[:4]
        comp_val: object = False
    else:
        comp_sentence = (
            f"The supplied pages show no unreturned items or next-page link ({distinct_n} distinct buildings; "
            f"{pages_summary})."
        )
        comp_keys = (str(distinct_n),)
        comp_val = True

    comp_fact = Fact(
        topic="overview",
        name="catalog extract completeness",
        value=comp_val,
        refs=meta_refs or refs,
        sentence=comp_sentence,
        keys=comp_keys,
    )

    detail_fact = Fact(
        topic="overview",
        name="per-page feature and counter breakdown",
        value=pages_summary,
        refs=refs,
        sentence=f"Per-page breakdown: {pages_summary}.",
        keys=(str(distinct_n),),
    )

    asks_complete = has_cue(part, cfg.pagedcat_complete_words)
    ordered = [comp_fact, count_fact, detail_fact] if asks_complete else [count_fact, detail_fact, comp_fact]
    return ordered[:limit]


# ------------------------------------------------------------------ kind 2: mesh_volume

def _target_building(catalog: Catalog, params: Params) -> BuildingRecord | None:
    for bid in params.building_ids:
        if bid in catalog.by_id:
            return catalog.by_id[bid]
    return catalog.buildings[0] if len(catalog.buildings) == 1 else None


def _find_precomputed_volume_attr(bld: BuildingRecord, lod: str) -> tuple[str, float] | None:
    """Find a numeric attribute matching 'vol' + the LoD digits (e.g. '22' for '2.2'), dynamically."""
    digits = lod.replace(".", "")
    for k, v in sorted(bld.attributes.items()):
        kl = k.lower()
        if "vol" in kl and digits and digits in kl:
            fval = safe_float(v)
            if fval is not None:
                return k, fval
    return None


def _facts_mesh_volume(catalog: Catalog, part: str, params: Params, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    if not (catalog.metric_crs and catalog.vertical_metric_crs):
        return []
    bld = _target_building(catalog, params)
    if bld is None:
        return []
    ref = (_ref_building(bld),)
    vdec = params.volume_decimals
    pdec = params.pct_decimals

    # Compute volumes for all available Solid/MultiSolid LoDs
    vols: dict[str, float] = {}
    for geom in bld.geometries:
        if geom.geom_type in ("Solid", "MultiSolid") and geom.lod:
            vol = solid_volume(geom, bld.vertices)
            if vol is not None:
                vols[geom.lod] = vol
    if not vols:
        return []

    facts: list[Fact] = []
    # Two-LoD comparison when part mentions 2+ LoDs
    if len(params.part_lods) >= 2 and params.part_lods[0] in vols and params.part_lods[1] in vols:
        lod_a, lod_b = params.part_lods[0], params.part_lods[1]
        va, vb = vols[lod_a], vols[lod_b]
        diff = vb - va
        pct = (diff / vb * 100.0) if vb > 0 else 0.0
        va_s, vb_s = fmt_dec(va, vdec), fmt_dec(vb, vdec)
        diff_s = fmt_dec(abs(diff), vdec)
        pct_s = fmt_dec(abs(pct), pdec)
        direction = "smaller" if diff >= 0 else "larger"
        sent = (
            f"Object {bld.building_id} ({bld.page_name}): computed 3D volume is {va_s} m³ at LoD {lod_a} "
            f"and {vb_s} m³ at LoD {lod_b}; difference is {diff_s} m³ ({direction} by {pct_s}% against LoD {lod_b})."
        )
        facts.append(Fact(
            topic="volume",
            name=f"LoD {lod_a} vs LoD {lod_b} solid volume difference",
            value=round(abs(diff), vdec),
            unit="m³",
            refs=ref,
            sentence=sent,
            keys=(diff_s, pct_s, va_s, vb_s),
        ))
        return facts[:limit]

    # Single-LoD enclosed solid volume
    wanted_lod = params.part_lods[0] if params.part_lods else (params.lods[0] if params.lods else "")
    chosen = best_solid(bld, wanted_lod)
    if chosen is None or chosen.lod not in vols:
        chosen = best_solid(bld, "")
    if chosen is None or chosen.lod not in vols:
        return []
    vol = vols[chosen.lod]
    vol_s = fmt_dec(vol, vdec)
    pre = _find_precomputed_volume_attr(bld, chosen.lod)
    pre_note = (f"; stored attribute {pre[0]} = {fmt_dec(pre[1], vdec)} m³"
                if pre is not None else "")
    facts.append(Fact(
        topic="volume",
        name=f"LoD {chosen.lod} enclosed solid volume",
        value=round(vol, vdec),
        unit="m³",
        refs=ref,
        sentence=(f"Object {bld.building_id} ({bld.page_name}): enclosed 3D volume at LoD {chosen.lod} "
                  f"computed from decoded coordinates is {vol_s} m³{pre_note}."),
        keys=(vol_s,),
    ))
    return facts[:limit]


# ------------------------------------------------------------------ kind 3: roof_surface

def _discover_roof_area_attrs(bld: BuildingRecord, faces_z: tuple[float, float],
                              g_area: float | None, roof_3d: float) -> list[tuple[str, float]]:
    """Dynamically find published flat or pitched roof-area fields without hardcoded column names.

    Strategy 1 (geometry-grounded):
      - Identify area-attribute prefix from the numeric attribute matching GroundSurface 2D area (within 2%).
      - Identify roof token from numeric attributes whose values fall inside RoofSurface z-range [z_min, z_max].
      - Select numeric attributes sharing both the area prefix and the roof token.
    Strategy 2 (generic English fallback for synthetic schemas):
      - Numeric attributes whose name contains 'roof' and 'area' (and not 'total').
    """
    attrs = bld.attributes
    numeric = {k: fv for k, v in attrs.items() if (fv := safe_float(v)) is not None and fv >= 0}

    # Strategy 1: GroundSurface -> area prefix; RoofSurface z-range -> roof token
    area_prefix = ""
    if g_area is not None and g_area > 0:
        ground_matches = [k for k, v in numeric.items() if abs(v - g_area) <= max(0.5, 0.02 * g_area)]
        if ground_matches:
            parts = ground_matches[0].split("_")
            if len(parts) >= 3:
                area_prefix = "_".join(parts[:2]) + "_"
            elif len(parts) == 2:
                area_prefix = parts[0] + "_"

    z_min, z_max = faces_z
    z_margin = max(0.5, 0.1 * abs(z_max - z_min))
    roof_height_keys = [
        k for k, v in numeric.items()
        if (z_min - z_margin) <= v <= (z_max + z_margin) and (not area_prefix or not k.startswith(area_prefix))
    ]
    roof_tokens: set[str] = set()
    if len(roof_height_keys) >= 2:
        token_counts: dict[str, int] = {}
        for k in roof_height_keys:
            for tok in set(k.lower().split("_")):
                if len(tok) >= 3:
                    token_counts[tok] = token_counts.get(tok, 0) + 1
        # Exclude tokens shared with area_prefix
        prefix_toks = set(area_prefix.lower().split("_"))
        for tok, cnt in token_counts.items():
            if cnt >= 2 and tok not in prefix_toks:
                roof_tokens.add(tok)

    if area_prefix and roof_tokens:
        found = sorted(
            (k, numeric[k]) for k in numeric
            if k.startswith(area_prefix) and any(t in k.lower().split("_") for t in roof_tokens)
        )
        if len(found) >= 1:
            return found

    # Strategy 2: generic English roof+area fields (for synthetic catalogs)
    eng = sorted(
        (k, numeric[k]) for k in numeric
        if "roof" in k.lower() and "area" in k.lower() and "total" not in k.lower()
    )
    if eng:
        return eng
    # Fallback: any single roof+area attribute
    return sorted((k, numeric[k]) for k in numeric if "roof" in k.lower() and "area" in k.lower())


def _facts_roof_surface(catalog: Catalog, part: str, params: Params, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    if not (catalog.metric_crs and catalog.vertical_metric_crs):
        return []
    bld = _target_building(catalog, params)
    if bld is None:
        return []
    wanted_lod = params.part_lods[0] if params.part_lods else (params.lods[0] if params.lods else "")
    lod, faces = roof_faces(bld, wanted_lod)
    if not faces:
        return []

    area_3d = sum(f.area_3d for f in faces)
    area_2d = sum(f.area_2d for f in faces)
    missed = area_3d - area_2d
    missed_pct = (missed / area_3d * 100.0) if area_3d > 0 else 0.0

    adec = params.area_decimals
    pdec = params.pct_decimals
    a3_s = fmt_dec(area_3d, adec)
    a2_s = fmt_dec(area_2d, adec)
    miss_s = fmt_dec(missed, adec)
    mpct_s = fmt_dec(missed_pct, pdec)
    ref = (_ref_building(bld),)

    mesh_fact = Fact(
        topic="roof",
        name=f"LoD {lod} 3D roof surface area",
        value=round(area_3d, adec),
        unit="m²",
        refs=ref,
        sentence=(f"Object {bld.building_id} ({bld.page_name}): geometry at LoD {lod} has {len(faces)} roof "
                  f"surfaces with a total 3D surface area of {a3_s} m² (2D top-down projected area {a2_s} m²)."),
        keys=(a3_s, a2_s),
    )

    topdown_fact = Fact(
        topic="roof",
        name=f"LoD {lod} top-down roof area shortfall",
        value=round(missed_pct, pdec),
        unit="%",
        refs=ref,
        sentence=(f"Object {bld.building_id} ({bld.page_name}): using the 2D top-down roof area ({a2_s} m²) "
                  f"instead of the 3D roof surface area at LoD {lod} ({a3_s} m²) misses {miss_s} m², or "
                  f"{mpct_s}% of the roof surface."),
        keys=(mpct_s, a2_s, a3_s, miss_s),
    )

    # Published roof-area attribute comparison (schema-free discovery)
    z_range = (min(f.z_min for f in faces), max(f.z_max for f in faces))
    g_area = ground_area_2d(bld, lod)
    pub_attrs = _discover_roof_area_attrs(bld, z_range, g_area, area_3d)
    attr_fact: Fact | None = None
    if pub_attrs:
        pub_sum = sum(v for _, v in pub_attrs)
        diff = abs(area_3d - pub_sum)
        pub_s = fmt_dec(pub_sum, max(adec, 2))
        pub_s_short = fmt_dec(pub_sum, adec)
        diff_s = fmt_dec(diff, adec)
        agrees = diff <= 0.1
        terms = " + ".join(f"{k} ({v})" for k, v in pub_attrs)
        attr_refs = tuple(_ref_building(bld, k) for k, _ in pub_attrs[:3])
        verdict = "agrees" if agrees else "does not agree"
        attr_fact = Fact(
            topic="roof",
            name="mesh roof area vs published roof-area attributes",
            value=round(pub_sum, max(adec, 2)),
            unit="m²",
            refs=attr_refs,
            sentence=(f"Object {bld.building_id} ({bld.page_name}): adding the published roof-area attributes "
                      f"{terms} gives {pub_s} m², which {verdict} with the computed 3D roof area at LoD {lod} "
                      f"of {a3_s} m² (difference {diff_s} m²)."),
            keys=tuple(dict.fromkeys([pub_s, a3_s, diff_s, pub_s_short]))[:4],
        )

    asks_topdown = has_cue(part, cfg.pagedcat_topdown_words)
    asks_attr = has_cue(part, cfg.pagedcat_attr_words)
    if asks_topdown:
        ordered = [topdown_fact, mesh_fact, *([attr_fact] if attr_fact else [])]
    elif asks_attr and attr_fact is not None:
        ordered = [attr_fact, mesh_fact, topdown_fact]
    else:
        ordered = [mesh_fact, *([attr_fact] if attr_fact else []), topdown_fact]
    return ordered[:limit]


# ------------------------------------------------------------------ kind 4: roof_screen_pv

def _iter_text_values(obj: object, *, depth: int = 0) -> list[str]:
    """Extract string values (and nested dict keys) safely up to a small fixed depth."""
    if depth > 4:
        return []
    if isinstance(obj, str):
        s = obj.strip()
        return [s] if s else []
    if isinstance(obj, Mapping):
        out: list[str] = []
        for k, v in obj.items():
            if isinstance(k, str):
                out.append(k)
            out.extend(_iter_text_values(v, depth=depth + 1))
        return out
    if isinstance(obj, list):
        out = []
        for item in obj[:64]:
            out.extend(_iter_text_values(item, depth=depth + 1))
        return out
    return []


def _inspect_energy_yield_data(catalog: Catalog, cfg: AnsweringSettings) -> tuple[int, int, int, list[str]]:
    """Scan keys AND values across page metadata, building attributes, and surface semantics for yield/irradiance terms."""
    terms = tuple(t.lower() for t in cfg.pagedcat_yield_data_terms if t)
    n_meta = 0
    n_attrs = 0
    n_surfs = 0
    hits: list[str] = []
    seen_hits: set[str] = set()

    def _record(label: str) -> None:
        if label not in seen_hits:
            seen_hits.add(label)
            hits.append(label)

    for page in catalog.pages:
        for mk in page.metadata_keys:
            n_meta += 1
            if any(t in mk.lower() for t in terms):
                _record(f"{page.page_name}:metadata:{mk}")
        for mv in page.metadata_values:
            n_meta += 1
            if any(t in mv.lower() for t in terms):
                _record(f"{page.page_name}:metadata_value:{mv[:40]}")

    for bld in catalog.buildings:
        for k, v in sorted(bld.attributes.items()):
            n_attrs += 1
            if any(t in k.lower() for t in terms):
                _record(f"{bld.building_id}:{k}")
            else:
                for sv in _iter_text_values(v):
                    if any(t in sv.lower() for t in terms):
                        _record(f"{bld.building_id}:{k}={sv[:40]}")
                        break
        for geom in bld.geometries:
            for surf in geom.surfaces:
                n_surfs += 1
                for k, v in sorted(surf.items()):
                    if any(t in k.lower() for t in terms):
                        _record(f"{bld.building_id}:surface:{k}")
                    else:
                        for sv in _iter_text_values(v):
                            if any(t in sv.lower() for t in terms):
                                _record(f"{bld.building_id}:surface:{k}={sv[:40]}")
                                break

    return n_meta, n_attrs, n_surfs, hits


def _facts_roof_screen_pv(catalog: Catalog, part: str, params: Params, cfg: AnsweringSettings, limit: int) -> list[Fact]:
    if not (catalog.metric_crs and catalog.vertical_metric_crs):
        return []
    wanted_lod = params.part_lods[0] if params.part_lods else (params.lods[0] if params.lods else "")
    filters = params.surface_filters

    passing_area = 0.0
    total_roof_area = 0.0
    passing_faces = 0
    total_faces = 0
    refs: list[RowRef] = []

    for bld in catalog.buildings:
        _, faces = roof_faces(bld, wanted_lod)
        if not faces:
            continue
        bld_hit = False
        for face in faces:
            total_faces += 1
            total_roof_area += face.area_3d
            ok = True
            for flt in filters:
                val = safe_float(face.semantics.get(flt.field))
                if val is None or not (flt.low <= val <= flt.high):
                    ok = False
                    break
            if ok:
                passing_faces += 1
                passing_area += face.area_3d
                bld_hit = True
        if bld_hit and len(refs) < 3:
            refs.append(_ref_building(bld))

    if total_faces == 0:
        return []
    if not refs:
        refs = [_ref_building(b) for b in catalog.buildings[:3]]

    adec = params.area_decimals
    cdec = params.capacity_decimals
    pass_s = fmt_dec(passing_area, adec)
    tot_s = fmt_dec(total_roof_area, adec)

    cap_parts = []
    cap_keys: list[str] = [pass_s]
    kwp_s = ""
    if params.coverage_ratio is not None:
        panel_area = passing_area * params.coverage_ratio
        panel_s = fmt_dec(panel_area, adec)
        cap_parts.append(f"panel area at {params.coverage_ratio * 100:.0f}% coverage = {panel_s} m²")
        if params.wp_per_m2 is not None:
            kwp = panel_area * params.wp_per_m2 / 1000.0
            kwp_s = fmt_dec(kwp, cdec)
            cap_parts.append(f"hypothetical peak nameplate capacity at {params.wp_per_m2:.0f} Wp/m² = {kwp_s} kWp")
            cap_keys.append(kwp_s)
        cap_keys.append(panel_s)

    filter_desc = (
        ", ".join(f"{f.field} in [{f.low:g}, {f.high:g}]" for f in filters)
        if filters else "all roof surfaces"
    )
    extra = ("; " + "; ".join(cap_parts)) if cap_parts else ""
    screen_fact = Fact(
        topic="roof_screen",
        name="screened roof area and peak PV capacity",
        value=round(passing_area, adec),
        unit="m²",
        refs=tuple(refs),
        sentence=(f"Across the {len(catalog.buildings)} distinct buildings ({total_faces} roof faces, "
                  f"total {tot_s} m²), {passing_faces} roof faces pass ({filter_desc}), giving {pass_s} m² "
                  f"of passing roof area{extra}."),
        keys=tuple(dict.fromkeys(cap_keys))[:4],
    )

    asks_energy = has_cue(part, cfg.pagedcat_energy_words)
    if asks_energy:
        n_meta, n_attrs, n_surfs, hits = _inspect_energy_yield_data(catalog, cfg)
        page_list = ", ".join(p.page_name for p in catalog.pages)
        geom_summary = (
            f"Computed passing roof area is {pass_s} m² and peak nameplate capacity is {kwp_s} kWp."
            if kwp_s else f"Computed passing roof area is {pass_s} m²."
        )
        if not hits:
            energy_fact = Fact(
                topic="roof_screen",
                name="energy-yield and irradiance field scan",
                value=0,
                unit="matches",
                refs=tuple(refs),
                sentence=(
                    f"Inspected keys and values across {len(catalog.pages)} pages ({page_list}), "
                    f"{len(catalog.buildings)} distinct buildings ({n_attrs} attributes), "
                    f"{n_surfs} semantic surface entries, and {n_meta} page metadata entries: "
                    f"0 fields or values match solar irradiance, weather, insolation, or kWh/MWh energy-yield terms. "
                    f"{geom_summary}"
                ),
                keys=tuple(dict.fromkeys(["0 fields or values", "solar irradiance", *([kwp_s, pass_s] if kwp_s else [pass_s])]))[:4],
            )
        else:
            shown = ", ".join(hits[:4])
            energy_fact = Fact(
                topic="roof_screen",
                name="energy-yield and irradiance field scan",
                value=len(hits),
                unit="matches",
                refs=tuple(refs),
                sentence=(
                    f"Inspected keys and values across {len(catalog.pages)} pages ({page_list}), "
                    f"{len(catalog.buildings)} distinct buildings ({n_attrs} attributes), "
                    f"{n_surfs} semantic surface entries, and {n_meta} page metadata entries: "
                    f"found {len(hits)} matching entry/entries ({shown}). "
                    f"{geom_summary}"
                ),
                keys=tuple(dict.fromkeys([f"{len(hits)} matching", hits[0], *([kwp_s] if kwp_s else [pass_s])]))[:4],
            )
        return [energy_fact, screen_fact][:limit]

    return [screen_fact][:limit]


# ------------------------------------------------------------------ kind 5: building_attributes

def _facts_building_attributes(catalog: Catalog, part: str, params: Params,
                               cfg: AnsweringSettings, limit: int) -> list[Fact]:
    bld = _target_building(catalog, params)
    if bld is None:
        return []
    ref = (_ref_building(bld),)
    facts: list[Fact] = []

    asks_date = has_cue(part, cfg.pagedcat_date_words)
    asks_null = has_cue(part, cfg.pagedcat_null_words)

    if asks_date or not asks_null:
        iso_dates: list[tuple[str, str]] = []
        year_ints: list[tuple[str, int]] = []
        for k, v in sorted(bld.attributes.items()):
            if isinstance(v, str) and _ISO_DATE_RE.match(v.strip()):
                iso_dates.append((k, v.strip()))
            else:
                iv = safe_int(v)
                if iv is not None and _YEAR_MIN <= iv <= _YEAR_MAX:
                    year_ints.append((k, iv))
        if year_ints or iso_dates:
            earliest_year = min(year_ints, key=lambda item: item[1]) if year_ints else None
            matched_ym: list[tuple[str, str]] = []
            if params.year_month is not None:
                ym_prefix = f"{params.year_month[0]:04d}-{params.year_month[1]:02d}"
                matched_ym = [(k, v) for k, v in iso_dates if v.startswith(ym_prefix)]
            parts_txt: list[str] = []
            keys: list[str] = []
            attr_refs: list[RowRef] = []
            if earliest_year is not None:
                parts_txt.append(f"earliest year attribute {earliest_year[0]} = {earliest_year[1]}")
                keys.append(str(earliest_year[1]))
                attr_refs.append(_ref_building(bld, earliest_year[0]))
            if matched_ym:
                ym_desc = ", ".join(f"{k} = {v}" for k, v in matched_ym)
                parts_txt.append(f"matching timestamp/date attribute(s): {ym_desc}")
                keys.append(matched_ym[0][1][:10])
                attr_refs.append(_ref_building(bld, matched_ym[0][0]))
            other_dates = [(k, v) for k, v in iso_dates if (k, v) not in matched_ym]
            if other_dates:
                parts_txt.append("other date attributes: " + ", ".join(f"{k} = {v}" for k, v in other_dates[:4]))
            other_years = [item for item in year_ints if item != earliest_year]
            if other_years:
                parts_txt.append("other year attributes: " + ", ".join(f"{k} = {v}" for k, v in other_years[:3]))
            facts.append(Fact(
                topic="attributes",
                name="building year and date attributes",
                value=earliest_year[1] if earliest_year else (iso_dates[0][1] if iso_dates else None),
                refs=tuple(attr_refs[:3]) or ref,
                sentence=f"For {bld.building_id}, " + "; ".join(parts_txt) + ".",
                keys=tuple(dict.fromkeys(keys))[:4],
            ))

    if asks_null or not asks_date:
        # Find attributes stored as None on this building while numeric on another catalog building.
        other_numeric: set[str] = set()
        for other in catalog.buildings:
            if other.building_id == bld.building_id:
                continue
            for k, v in other.attributes.items():
                if safe_float(v) is not None:
                    other_numeric.add(k)
        null_numeric = sorted(k for k, v in bld.attributes.items() if v is None and k in other_numeric)

        # Companion zero-count attributes sharing suffix or prefix stem with a null numeric field
        zero_companions: list[tuple[str, int]] = []
        seen_comp: set[str] = set()
        for nk in null_numeric:
            parts_nk = nk.split("_")
            suffix = parts_nk[-1] if len(parts_nk) >= 2 else ""
            prefix = parts_nk[0] if len(parts_nk) >= 2 and len(parts_nk[0]) >= 3 else ""
            for k, v in sorted(bld.attributes.items()):
                if k == nk or k in seen_comp:
                    continue
                if (suffix and k.endswith("_" + suffix)) or (prefix and k.startswith(prefix + "_")):
                    iv = safe_int(v)
                    if iv == 0:
                        zero_companions.append((k, iv))
                        seen_comp.add(k)

        # Roof surfaces and non-null roof elevation attributes read from the record/geometry
        metric_3d = catalog.metric_crs and catalog.vertical_metric_crs
        lod, faces = roof_faces(bld, "")
        roof_area = sum(f.area_3d for f in faces) if (faces and metric_3d) else 0.0
        roof_z_heights: list[tuple[str, float]] = []
        if faces and metric_3d:
            zmin = min(f.z_min for f in faces)
            zmax = max(f.z_max for f in faces)
            margin = max(0.5, 0.15 * abs(zmax - zmin))
            for k, v in sorted(bld.attributes.items()):
                fv = safe_float(v)
                if fv is not None and (zmin - margin) <= fv <= (zmax + margin):
                    roof_z_heights.append((k, fv))

        if null_numeric or faces:
            adec = params.area_decimals
            if null_numeric:
                null_desc = ", ".join(f"{k} = null" for k in null_numeric) + " in the building record (not stored as 0)"
            else:
                null_desc = "no numeric attribute is stored as null in the building record"
            comp_desc = ("; related attribute " + ", ".join(f"{k} = {v}" for k, v in zero_companions)
                         if zero_companions else "")
            ht_desc = ""
            ht_keys: list[str] = []
            if roof_z_heights:
                h_vals = [v for _, v in roof_z_heights]
                h_lo, h_hi = fmt_dec(min(h_vals), 2), fmt_dec(max(h_vals), 2)
                ht_desc = f"; non-null roof-elevation attributes read from the record range from {h_lo} m to {h_hi} m"
                ht_keys.extend([h_lo, h_hi])
            if faces:
                area_clause = f" totaling {fmt_dec(roof_area, adec)} m²" if metric_3d else ""
                geom_desc = f"; geometry at LoD {lod} contains {len(faces)} RoofSurface face(s){area_clause}"
            else:
                geom_desc = "; geometry contains 0 RoofSurface faces"
            attr_refs = tuple(_ref_building(bld, k) for k in null_numeric[:2]) + ref
            roof_count_key = f"{len(faces)} RoofSurface"
            key_candidates = (["null", roof_count_key, *ht_keys[:2]] if null_numeric
                              else [roof_count_key, *ht_keys[:2]])
            null_fact = Fact(
                topic="attributes",
                name="null numeric attribute and roof geometry record",
                value=None,
                refs=attr_refs[:3],
                sentence=f"Object {bld.building_id} ({bld.page_name}): {null_desc}{comp_desc}{ht_desc}{geom_desc}.",
                keys=tuple(dict.fromkeys(key_candidates))[:4],
            )
            if asks_null:
                facts.insert(0, null_fact)
            else:
                facts.append(null_fact)

    return facts[:limit]


def facts_of(kind: str, catalog: Catalog, part: str, params: Params,
             cfg: AnsweringSettings, limit: int) -> list[Fact]:
    """Dispatch fact computation for one kind."""
    if kind == "catalog_inventory":
        return _facts_catalog_inventory(catalog, part, cfg, limit)
    if kind == "mesh_volume":
        return _facts_mesh_volume(catalog, part, params, cfg, limit)
    if kind == "roof_surface":
        return _facts_roof_surface(catalog, part, params, cfg, limit)
    if kind == "roof_screen_pv":
        return _facts_roof_screen_pv(catalog, part, params, cfg, limit)
    if kind == "building_attributes":
        return _facts_building_attributes(catalog, part, params, cfg, limit)
    return []
