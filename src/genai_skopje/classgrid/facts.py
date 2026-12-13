"""Fact builders for the five topic-agnostic kinds of `classgrid`."""

import math
import re
from collections.abc import Mapping, Sequence

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.classgrid.entities import (
    ParsedMentions,
    fmt_decimal,
    fmt_int,
    is_alignment_query,
    is_gain_loss_query,
    select_edition_pair,
    select_rasters_for_boundary,
    select_single_raster,
    tokenize,
)
from genai_skopje.classgrid.geometry import (
    ClassSummary,
    grids_match,
    missing_grid_tiles,
    row_pixel_areas_m2,
)
from genai_skopje.classgrid.load import (
    BoundaryFeature,
    ClassGridDataset,
    MetaDoc,
    RasterLayer,
    TextDoc,
    parse_bare_year,
    parse_date_value,
)
from genai_skopje.gtfs.facts import Fact, RowRef

REF_RASTER = "raster_info"
REF_FEATURE = "feature"
REF_LINE = "line"
REF_PTR = "ptr:"

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_METHOD_LABEL = {
    "wgs84_geodesic": "WGS84 geodesic pixel areas",
    "projected_planar": "projected planar pixel areas",
    "none": "cell counts only (area unavailable for this CRS)",
}
_VECTOR_METHOD_LABEL = {
    "wgs84_geodesic": "WGS84 geodesic vector area",
    "projected_planar": "projected planar vector area",
    "none": "vector area unavailable for this CRS",
}


def _raster_ref(raster: RasterLayer) -> RowRef:
    return RowRef(raster.source.source_id, 1, REF_RASTER)


def _boundary_ref(boundary: BoundaryFeature) -> RowRef:
    return RowRef(boundary.source.source_id, boundary.feature_index, REF_FEATURE)


def _line_ref(doc: TextDoc, line_no: int) -> RowRef:
    return RowRef(doc.source.source_id, line_no, REF_LINE)


def _ptr_ref(doc: MetaDoc, key: str = "") -> RowRef:
    return RowRef(doc.source.source_id, None, f"{REF_PTR}{key}" if key else REF_PTR)


def _class_label(raster: RasterLayer, code: int) -> str:
    name = raster.legend.get(code)
    return f"{name} (class {code})" if name else f"unlabelled code {code}"


def _classes_label(raster: RasterLayer, codes: Sequence[int]) -> str:
    if len(codes) == 1:
        return _class_label(raster, codes[0])
    names = [raster.legend.get(c, f"code {c}") for c in codes]
    code_list = ", ".join(str(c) for c in codes)
    return f"{', '.join(names)} (classes {code_list})"


def _year_tag(raster: RasterLayer) -> str:
    return str(raster.reference_year) if raster.reference_year is not None else raster.source.original_file


def _area_km2_of(summary: ClassSummary, codes: Sequence[int]) -> float | None:
    if summary.areas_m2 is None:
        return None
    return sum(summary.areas_m2.get(c, 0.0) for c in codes) / 1e6


def _count_of(summary: ClassSummary, codes: Sequence[int]) -> int:
    return sum(summary.counts.get(c, 0) for c in codes)


def _denominator(summary: ClassSummary, exclude_code: int | None) -> tuple[int, float | None]:
    total_cnt = summary.valid_count
    total_a = summary.valid_area_m2 / 1e6 if summary.valid_area_m2 is not None else None
    if exclude_code is not None:
        total_cnt -= summary.counts.get(exclude_code, 0)
        if total_a is not None and summary.areas_m2 is not None:
            total_a -= summary.areas_m2.get(exclude_code, 0.0) / 1e6
    return total_cnt, total_a


def _share_pct(count: int, area_km2: float | None, denom_cnt: int, denom_a_km2: float | None) -> float | None:
    if area_km2 is not None and denom_a_km2 is not None and denom_a_km2 > 0.0:
        return (area_km2 / denom_a_km2) * 100.0
    if denom_cnt > 0:
        return (count / denom_cnt) * 100.0
    return None


def _doc_paragraphs(doc: TextDoc) -> list[tuple[int, str]]:
    """Groups consecutive non-blank lines into paragraphs, preserving the 1-based starting line number."""
    out: list[tuple[int, str]] = []
    start_line = 0
    buf: list[str] = []
    for line_no, raw_line in enumerate(doc.lines, start=1):
        stripped = " ".join(raw_line.split())
        if not stripped:
            if buf:
                out.append((start_line, " ".join(buf)))
                buf = []
            continue
        if not buf:
            start_line = line_no
        buf.append(stripped)
    if buf:
        out.append((start_line, " ".join(buf)))
    return out


_DOC_STOP_WORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "are", "not", "can", "what", "our", "its", "have",
    "has", "into", "they", "them", "their", "does", "will", "would", "could", "should", "just", "only", "also",
    "than", "been", "being", "there", "here", "same", "more", "other", "about", "which", "where",
    "when", "you", "give", "take", "use", "using", "used", "need", "want", "know", "say", "tell",
    "flag", "actually", "starting", "point", "available", "still", "okay", "something", "else", "call",
})


def _doc_matches(dataset: ClassGridDataset, query_tokens: frozenset[str],
                 extra_tokens: frozenset[str] = frozenset(),
                 limit: int = 3) -> list[tuple[TextDoc, int, str]]:
    """Retrieves top-scoring complete sentences from companion text/markdown documents with 1-based line numbers."""
    q_clean = {t for t in query_tokens if len(t) >= 3 and t not in _DOC_STOP_WORDS}
    e_clean = {t for t in extra_tokens if len(t) >= 3 and t not in _DOC_STOP_WORDS}
    if not (q_clean or e_clean):
        return []
    q_stems = {t[:-1] if len(t) > 4 and t.endswith("s") else t for t in q_clean} | q_clean
    e_stems = {t[:-1] if len(t) > 4 and t.endswith("s") else t for t in e_clean} | e_clean
    scored: list[tuple[int, int, int, TextDoc, int, str]] = []
    idx = 0
    for doc in dataset.text_docs:
        for start_line, para in _doc_paragraphs(doc):
            if len(para) < 20:
                continue
            for sent in _SENT_SPLIT_RE.split(para):
                sent = sent.strip()
                if len(sent) < 20:
                    continue
                stoks = tokenize(sent)
                stems = {t[:-1] if len(t) > 4 and t.endswith("s") else t for t in stoks} | stoks
                score = len(stems & q_stems) + 3 * len(stems & e_stems)
                if score > 0:
                    scored.append((-score, len(sent), idx, doc, start_line, sent))
                    idx += 1
    scored.sort()
    out: list[tuple[TextDoc, int, str]] = []
    seen_text: set[str] = set()
    for _, _, _, doc, line_no, sent in scored:
        key = sent.lower()
        if key in seen_text:
            continue
        seen_text.add(key)
        out.append((doc, line_no, sent))
        if len(out) >= limit:
            break
    return out


def facts_class_stats(dataset: ClassGridDataset, mentions: ParsedMentions, part: str,
                      ans: AnsweringSettings, limit: int) -> list[Fact]:
    """Kind `class_stats`: counts, areas, shares, denominator comparisons, nominal checks, and multi-area comparisons."""
    if mentions.ambiguous_boundary or mentions.unresolved_boundary:
        return []
    toks = mentions.tokens
    stoks = mentions.stemmed_tokens
    facts: list[Fact] = []

    # 1. Multi-area comparison or ranking (2+ boundaries mentioned, or ranking cue over all boundaries)
    rank_cues = {"rank", "order", "highest", "lowest", "most", "least"}
    rank_mode = (len(mentions.boundaries) >= 2) or (
        len(dataset.boundaries) >= 2 and bool(stoks & rank_cues)
    )
    if rank_mode and mentions.class_codes:
        target_bounds = mentions.boundaries if len(mentions.boundaries) >= 2 else dataset.boundaries
        rows: list[tuple[float, str, str, str, float | None, list[RowRef]]] = []
        refs: list[RowRef] = []
        for b in target_bounds:
            r = select_single_raster(dataset, b, mentions)
            if r is None:
                continue
            summ = dataset.class_summary(r, b)
            excl = mentions.water_code if mentions.water_mode == "exclude" else None
            cnt = _count_of(summ, mentions.class_codes)
            akm2 = _area_km2_of(summ, mentions.class_codes)
            dcnt, da = _denominator(summ, excl)
            pct = _share_pct(cnt, akm2, dcnt, da)
            cov = dataset.coverage(b, r)
            cov_pct = cov.coverage_pct if cov is not None else None
            a_str = fmt_decimal(akm2, mentions.area_decimals) if akm2 is not None else None
            p_str = fmt_decimal(pct, mentions.share_decimals) if pct is not None else None
            sort_key = pct if pct is not None else float(cnt)
            row_refs = [_raster_ref(r), _boundary_ref(b)]
            refs.extend(row_refs)
            rows.append((sort_key, b.display_name, a_str or f"{fmt_int(cnt)} cells", p_str or "", cov_pct, row_refs))
        if len(rows) >= 2:
            if stoks & rank_cues:
                reverse = not bool(stoks & {"lowest", "least"})
                rows.sort(key=lambda item: item[0], reverse=reverse)
            r0 = select_single_raster(dataset, target_bounds[0], mentions)
            cls_txt = _classes_label(r0, mentions.class_codes) if r0 else f"class {mentions.class_codes[0]}"
            parts_desc: list[str] = []
            keys: list[str] = []
            partial_names: list[str] = []
            for _, bname, a_txt, p_txt, cov_pct, _ in rows:
                cov_note = ""
                if cov_pct is not None and cov_pct < 99.95:
                    cov_s = fmt_decimal(cov_pct, mentions.share_decimals)
                    if cov_s is not None:
                        cov_note = f", covering only {cov_s}% of the boundary"
                        partial_names.append(f"{bname} ({cov_s}%)")
                elif cov_pct is not None:
                    cov_note = ", 100.00% of boundary covered"
                if p_txt:
                    parts_desc.append(f"{bname}: {p_txt}% ({a_txt} km²{cov_note})")
                    if len(keys) < 3:
                        keys.append(f"{p_txt}%")
                else:
                    parts_desc.append(f"{bname}: {a_txt}{cov_note}")
            caveat = ""
            if partial_names:
                caveat = (f" Because {', '.join(partial_names)} has incomplete boundary coverage, "
                          f"this does not establish a whole-municipality comparison.")
                cov_val = fmt_decimal(min(c for *_, c, _ in rows if c is not None), mentions.share_decimals)
                if cov_val and len(keys) < 4:
                    keys.append(f"{cov_val}%")
            sent = (f"Mapped {cls_txt} comparison (pixel centres inside each boundary, excluding nodata): "
                    f"{'; '.join(parts_desc)}.{caveat}")
            facts.append(Fact("class_stats", "multi_area_compare", "; ".join(parts_desc), "",
                              tuple(dict.fromkeys(refs)), sentence=sent, keys=tuple(keys[:4])))
            return facts[:limit]

    # Single boundary (or full raster ONLY when dataset has no boundary layer at all)
    if dataset.boundaries and not mentions.boundaries:
        return []
    boundary = mentions.boundaries[0] if mentions.boundaries else None
    raster = select_single_raster(dataset, boundary, mentions)
    if raster is None:
        return []
    summary = dataset.class_summary(raster, boundary)
    scope_txt = f"within {boundary.display_name}" if boundary is not None else f"in {raster.source.original_file}"
    base_refs = [_raster_ref(raster)] + ([_boundary_ref(boundary)] if boundary is not None else [])
    method_txt = _METHOD_LABEL[summary.area_method]

    # 2. Broad vegetation aggregate (with vs without cultivated land)
    if mentions.broad_veg_query and mentions.veg_non_crop_codes:
        nc_codes = mentions.veg_non_crop_codes
        crop_codes = mentions.veg_crop_codes
        all_codes = tuple(sorted(set(nc_codes) | set(crop_codes)))
        dcnt, da = _denominator(summary, mentions.water_code if mentions.water_mode == "exclude" else None)
        nc_cnt = _count_of(summary, nc_codes)
        nc_a = _area_km2_of(summary, nc_codes)
        nc_pct = _share_pct(nc_cnt, nc_a, dcnt, da)
        all_cnt = _count_of(summary, all_codes)
        all_a = _area_km2_of(summary, all_codes)
        all_pct = _share_pct(all_cnt, all_a, dcnt, da)
        cr_cnt = _count_of(summary, crop_codes)
        cr_a = _area_km2_of(summary, crop_codes)
        cr_pct = _share_pct(cr_cnt, cr_a, dcnt, da)

        nc_a_s = fmt_decimal(nc_a, mentions.area_decimals)
        nc_p_s = fmt_decimal(nc_pct, mentions.share_decimals)
        all_a_s = fmt_decimal(all_a, mentions.area_decimals)
        all_p_s = fmt_decimal(all_pct, mentions.share_decimals)
        cr_a_s = fmt_decimal(cr_a, mentions.area_decimals)
        cr_p_s = fmt_decimal(cr_pct, mentions.share_decimals)

        if nc_a_s and nc_p_s and all_a_s and all_p_s:
            crop_clause = ""
            if crop_codes and cr_a_s and cr_p_s:
                crop_clause = (f"; adding {_classes_label(raster, crop_codes)} ({cr_a_s} km², {cr_p_s}%) "
                               f"raises the total to {all_a_s} km² ({all_p_s}%)")
            sent = (f"In {_year_tag(raster)} {scope_txt} ({method_txt}, pixel centres inside boundary, excluding nodata), "
                    f"non-crop vegetation ({_classes_label(raster, nc_codes)}) covers {nc_a_s} km² ({nc_p_s}%)"
                    f"{crop_clause}.")
            keys = tuple(k for k in (nc_a_s, f"{nc_p_s}%", all_a_s, f"{all_p_s}%") if k)
            facts.append(Fact("class_stats", "broad_vegetation_totals", f"{nc_a_s} / {all_a_s}", "km²",
                              tuple(base_refs), sentence=sent, keys=keys[:4]))
            # Supporting per-class breakdown
            items: list[str] = []
            for code in all_codes:
                ca = _area_km2_of(summary, (code,))
                cp = _share_pct(summary.counts.get(code, 0), ca, dcnt, da)
                ca_s = fmt_decimal(ca, mentions.area_decimals)
                cp_s = fmt_decimal(cp, mentions.share_decimals)
                if ca_s and cp_s and summary.counts.get(code, 0) > 0:
                    items.append(f"{_class_label(raster, code)}: {ca_s} km² ({cp_s}%)")
            if items and len(facts) < limit:
                facts.append(Fact("class_stats", "vegetation_breakdown", "; ".join(items), "",
                                  tuple(base_refs),
                                  sentence=f"Per-class breakdown {scope_txt}: {'; '.join(items)}."))
            return facts[:limit]

    # Need at least one class code for standard class_stats
    if not mentions.class_codes:
        return []

    codes = mentions.class_codes
    cls_txt = _classes_label(raster, codes)
    cnt = _count_of(summary, codes)
    akm2 = _area_km2_of(summary, codes)
    a_s = fmt_decimal(akm2, mentions.area_decimals) if akm2 is not None else None

    # 3. Nominal cell area vs geodesic area check (e.g., 100 m² per cell vs WGS84 geodesic)
    if mentions.nominal_cell_m2 is not None and akm2 is not None and a_s is not None:
        nom_km2 = cnt * mentions.nominal_cell_m2 / 1e6
        diff_km2 = abs(nom_km2 - akm2)
        nom_s = fmt_decimal(nom_km2, mentions.area_decimals)
        diff_s = fmt_decimal(diff_km2, mentions.area_decimals)
        mean_m2 = (akm2 * 1e6 / cnt) if cnt > 0 else None
        mean_s = fmt_decimal(mean_m2, 1) if mean_m2 is not None else None
        nom_lbl = fmt_decimal(mentions.nominal_cell_m2, 0) or str(mentions.nominal_cell_m2)
        if nom_s and diff_s:
            mean_part = f" (mean geodesic cell area {mean_s} m²)" if mean_s else ""
            sent = (f"In {_year_tag(raster)} {scope_txt}, {cls_txt} has {fmt_int(cnt)} cells: "
                    f"using {method_txt}{mean_part}, its area is {a_s} km², whereas multiplying by a constant "
                    f"{nom_lbl} m² per cell gives {nom_s} km² (a difference of {diff_s} km²).")
            facts.append(Fact("class_stats", "geodesic_vs_nominal_area", a_s, "km²", tuple(base_refs),
                              sentence=sent, keys=(a_s, nom_s, diff_s)))
            return facts[:limit]

    # 4. Denominator comparison: water included vs water excluded
    if mentions.water_mode == "both" and mentions.water_code is not None:
        dc_in, da_in = _denominator(summary, None)
        dc_ex, da_ex = _denominator(summary, mentions.water_code)
        p_in = _share_pct(cnt, akm2, dc_in, da_in)
        p_ex = _share_pct(cnt, akm2, dc_ex, da_ex)
        p_in_s = fmt_decimal(p_in, mentions.share_decimals)
        p_ex_s = fmt_decimal(p_ex, mentions.share_decimals)
        if p_in is not None and p_ex is not None and p_in_s and p_ex_s:
            diff_pp = abs(p_ex - p_in)
            diff_s = fmt_decimal(diff_pp, mentions.share_decimals)
            verdict = "yes, they differ" if p_in_s != p_ex_s else "they match to the requested precision"
            w_lbl = _class_label(raster, mentions.water_code)
            w_a = _area_km2_of(summary, (mentions.water_code,))
            w_a_s = fmt_decimal(w_a, mentions.area_decimals) if w_a is not None else None
            w_note = f" ({w_lbl} is {w_a_s} km²)" if w_a_s else ""
            sent = (f"In {_year_tag(raster)} {scope_txt} ({method_txt}, pixel centres inside boundary), "
                    f"the {cls_txt} share is {p_in_s}% including {w_lbl} in the denominator and {p_ex_s}% "
                    f"excluding it — a difference of {diff_s} percentage points ({verdict}){w_note}.")
            keys = (f"{p_in_s}%", f"{p_ex_s}%", diff_s) if diff_s and diff_s != "0.00" else (f"{p_in_s}%", f"{p_ex_s}%")
            facts.append(Fact("class_stats", "denominator_compare", f"{p_in_s}% vs {p_ex_s}%", "%",
                              tuple(base_refs), sentence=sent, keys=keys))
            return facts[:limit]

    # 5. Standard single-class or multi-class union count, area, and share
    excl = mentions.water_code if mentions.water_mode == "exclude" else None
    dcnt, da = _denominator(summary, excl)
    pct = _share_pct(cnt, akm2, dcnt, da)
    p_s = fmt_decimal(pct, mentions.share_decimals) if pct is not None else None
    da_s = fmt_decimal(da, mentions.area_decimals) if da is not None else None
    denom_note = (f"excluding {_class_label(raster, excl)}" if excl is not None
                  else "including mapped water, excluding nodata")

    want_count_first = bool(toks & set(ans.classgrid_count_words)) and not bool(toks & set(ans.classgrid_area_words))
    want_share_first = bool(toks & set(ans.classgrid_share_words)) and not bool(toks & set(ans.classgrid_area_words))

    if cnt == 0:
        area_part = f" (area 0.{'0' * mentions.area_decimals} km²)" if summary.areas_m2 is not None else ""
        sent = (f"In {_year_tag(raster)} {scope_txt} (pixel centres inside boundary, excluding nodata), "
                f"{cls_txt} has zero cells{area_part}.")
        facts.append(Fact("class_stats", "class_absent", 0, "cells", tuple(base_refs),
                          sentence=sent, keys=("zero",)))
        return facts[:limit]

    if a_s is not None and p_s is not None:
        tot_part = f" of {da_s} km² valid mapped area" if da_s else ""
        sent = (f"In {_year_tag(raster)} {scope_txt} ({method_txt}, pixel centres inside boundary, {denom_note}), "
                f"{cls_txt} has {fmt_int(cnt)} cells, covering {a_s} km² ({p_s}%{tot_part}).")
        if want_count_first:
            keys = (fmt_int(cnt), a_s, f"{p_s}%")
        elif want_share_first:
            keys = (f"{p_s}%", a_s)
        elif toks & {"historical", "current", "year"} and raster.reference_year is not None:
            keys = (a_s, str(raster.reference_year), f"{p_s}%")
        else:
            keys = (a_s, f"{p_s}%", fmt_int(cnt))
        facts.append(Fact("class_stats", "class_area_share", a_s, "km²", tuple(base_refs),
                          sentence=sent, keys=keys))
    else:
        p_part = f" ({p_s}% of {fmt_int(dcnt)} valid cells)" if p_s else ""
        sent = (f"In {_year_tag(raster)} {scope_txt} (pixel centres inside boundary, {denom_note}; {method_txt}), "
                f"{cls_txt} has {fmt_int(cnt)} cells{p_part}.")
        keys = (fmt_int(cnt), f"{p_s}%") if p_s else (fmt_int(cnt),)
        facts.append(Fact("class_stats", "class_count_share", cnt, "cells", tuple(base_refs),
                          sentence=sent, keys=keys))

    return facts[:limit]


def facts_boundary_coverage(dataset: ClassGridDataset, mentions: ParsedMentions, part: str,
                            ans: AnsweringSettings, limit: int) -> list[Fact]:
    """Kind `boundary_coverage`: vector coverage %, uncovered direction, missing grid tile, and crop-vs-boundary check."""
    if mentions.ambiguous_boundary or mentions.unresolved_boundary:
        return []
    boundary = mentions.boundaries[0] if mentions.boundaries else None
    if boundary is None:
        return []
    raster = select_single_raster(dataset, boundary, mentions)
    if raster is None:
        return []
    cov = dataset.coverage(boundary, raster)
    if cov is None:
        return []

    stoks = mentions.stemmed_tokens
    refs = [_raster_ref(raster), _boundary_ref(boundary)]
    facts: list[Fact] = []

    # 1. Full rectangular window vs boundary-masked check
    crop_words = set(ans.classgrid_crop_words)
    if stoks & crop_words and not (stoks & (set(ans.classgrid_direction_words) | {"tile", "gap", "missing"})):
        masked = dataset.class_summary(raster, boundary)
        full = dataset.class_summary(raster, None)
        m_cnt, f_cnt = masked.valid_count, full.valid_count
        diff_cnt = f_cnt - m_cnt
        m_a_s = fmt_decimal(masked.valid_area_m2 / 1e6, mentions.area_decimals) if masked.valid_area_m2 else None
        f_a_s = fmt_decimal(full.valid_area_m2 / 1e6, mentions.area_decimals) if full.valid_area_m2 else None
        diff_a_s = (fmt_decimal((full.valid_area_m2 - masked.valid_area_m2) / 1e6, mentions.area_decimals)
                    if full.valid_area_m2 is not None and masked.valid_area_m2 is not None else None)
        if f_cnt > m_cnt:
            area_part = (f" ({f_a_s} km² vs {m_a_s} km², a difference of {diff_a_s} km²)"
                         if m_a_s and f_a_s and diff_a_s else "")
            sent = (f"No — {raster.source.original_file} is an unmasked rectangular crop with {fmt_int(f_cnt)} "
                    f"valid cells, whereas only {fmt_int(m_cnt)} valid cells have centres inside the "
                    f"{boundary.display_name} boundary{area_part} ({fmt_int(diff_cnt)} cells lie outside the boundary). "
                    f"Summing all pixels across the bounding box overstates the boundary total.")
            keys = (fmt_int(m_cnt), fmt_int(f_cnt), m_a_s, f_a_s) if (m_a_s and f_a_s) else (fmt_int(m_cnt), fmt_int(f_cnt))
            facts.append(Fact("boundary_coverage", "crop_vs_boundary", f"{m_cnt} / {f_cnt}", "cells",
                              tuple(refs), sentence=sent, keys=keys))
            return facts[:limit]

    # 2. Missing tile / uncovered direction check (skip ahead to vector coverage when percentage/share/area is asked)
    ask_pct_cov = bool(stoks & (set(ans.classgrid_share_words) | set(ans.classgrid_area_words)))
    ask_direction = bool(stoks & set(ans.classgrid_direction_words)) or ("gap" in stoks) or ("uncovered" in stoks)
    ask_tile = (not ask_pct_cov) and (("tile" in stoks) or ("missing" in stoks) or ("additional" in stoks))
    step = mentions.grid_step_override or raster.grid_step_deg
    needed_tiles = (missing_grid_tiles(cov.boundary_bbox, cov.raster_bbox, raster.tile_id, step)
                    if (raster.tile_id and step) else ())
    dirs_txt = ", ".join(cov.uncovered_directions) if cov.uncovered_directions else "none"
    bb, rb = cov.boundary_bbox, cov.raster_bbox

    if ask_direction and not ask_tile and not ask_pct_cov:
        if cov.uncovered_directions:
            main_dir = cov.uncovered_directions[0]
            absent_dirs = [d for d in ("north", "south", "east", "west") if d not in cov.uncovered_directions]
            sent = (f"The uncovered gap of {boundary.display_name} lies to the {dirs_txt} "
                    f"(boundary extent lon [{bb[0]:.4f}, {bb[2]:.4f}], lat [{bb[1]:.4f}, {bb[3]:.4f}] vs "
                    f"raster extent lon [{rb[0]:.4f}, {rb[2]:.4f}], lat [{rb[1]:.4f}, {rb[3]:.4f}]; "
                    f"no gap to the {', '.join(absent_dirs)}).")
            facts.append(Fact("boundary_coverage", "gap_direction", dirs_txt, "", tuple(refs),
                              sentence=sent, keys=cov.uncovered_directions[:4]))
        else:
            sent = (f"The raster {raster.source.original_file} fully encompasses the {boundary.display_name} "
                    f"boundary bounding box with no uncovered gap in any direction.")
            facts.append(Fact("boundary_coverage", "gap_direction", "none", "", tuple(refs),
                              sentence=sent, keys=("no uncovered gap",)))
        return facts[:limit]

    if ask_tile and needed_tiles:
        tiles_str = ", ".join(needed_tiles)
        sent = (f"On the {step}x{step}-degree tiling grid, the supplied tile {raster.tile_id} covers "
                f"lat [{rb[1]:.4f}, {rb[3]:.4f}] while {boundary.display_name} extends to the {dirs_txt} "
                f"(lat [{bb[1]:.4f}, {bb[3]:.4f}]), so additional tile {tiles_str} is required.")
        keys = tuple([*needed_tiles[:2], *cov.uncovered_directions[:2]])
        facts.append(Fact("boundary_coverage", "missing_tile", tiles_str, "", tuple(refs),
                          sentence=sent, keys=keys))
        return facts[:limit]

    # 3. Vector-area boundary coverage percentage
    pct_s = fmt_decimal(cov.coverage_pct, mentions.share_decimals) if cov.coverage_pct is not None else None
    cov_a_s = fmt_decimal(cov.covered_area_m2 / 1e6, mentions.area_decimals) if cov.covered_area_m2 is not None else None
    full_a_s = fmt_decimal(cov.full_area_m2 / 1e6, mentions.area_decimals) if cov.full_area_m2 is not None else None
    vmethod = _VECTOR_METHOD_LABEL[cov.area_method]
    if pct_s and cov_a_s and full_a_s:
        gap_clause = (f"; the uncovered portion lies to the {dirs_txt}"
                      + (f" (missing tile {', '.join(needed_tiles)})" if needed_tiles else "")
                      if cov.uncovered_directions else "; the boundary is fully covered")
        sent = (f"By {vmethod}, {pct_s}% of the supplied {boundary.display_name} boundary "
                f"({cov_a_s} km² of {full_a_s} km²) is covered by the extent of {raster.source.original_file}"
                f"{gap_clause}.")
        facts.append(Fact("boundary_coverage", "vector_coverage_pct", f"{pct_s}%", "%", tuple(refs),
                          sentence=sent, keys=(f"{pct_s}%", cov_a_s, full_a_s)))
    return facts[:limit]


def facts_edition_change(dataset: ClassGridDataset, mentions: ParsedMentions, part: str,
                         ans: AnsweringSettings, limit: int) -> list[Fact]:
    """Kind `edition_change`: grid alignment, class net delta & %, overall change rate, transitions, and gain/loss."""
    if mentions.ambiguous_boundary or mentions.unresolved_boundary:
        return []
    if dataset.boundaries and not mentions.boundaries:
        return []
    boundary = mentions.boundaries[0] if mentions.boundaries else None
    pair = select_edition_pair(dataset, boundary, mentions)
    if pair is None:
        return []
    older, newer = pair
    aligned = grids_match(older.image, newer.image)
    scope_txt = f"within {boundary.display_name}" if boundary is not None else "across the full raster"
    refs = [_raster_ref(older), _raster_ref(newer)] + ([_boundary_ref(boundary)] if boundary is not None else [])
    y_old, y_new = _year_tag(older), _year_tag(newer)
    alg_old, alg_new = older.version_tag or "unspecified", newer.version_tag or "unspecified"
    alg_diff = bool(older.version_tag and newer.version_tag and older.version_tag != newer.version_tag)
    toks = mentions.tokens
    stoks = mentions.stemmed_tokens
    facts: list[Fact] = []

    # 1. Directed class-to-class transition (requires aligned grids; takes precedence over incidental "aligned" wording)
    if mentions.transition_pair is not None:
        if not aligned:
            sent = (f"The {y_old} and {y_new} rasters do not share an identical grid, so no pixel-wise transition "
                    f"between classes can be computed.")
            facts.append(Fact("edition_change", "grid_mismatch", "not_aligned", "", tuple(refs),
                              sentence=sent, keys=("not share an identical grid",)))
            return facts[:limit]
        trans = dataset.transition_summary(older, newer, boundary)
        if trans is None:
            return []
        c_from, c_to = mentions.transition_pair
        cnt = trans.pair_counts.get((c_from, c_to), 0)
        akm2 = trans.pair_areas_m2.get((c_from, c_to), 0.0) / 1e6 if trans.pair_areas_m2 is not None else None
        a_s = fmt_decimal(akm2, mentions.area_decimals) if akm2 is not None else None
        alg_note = (f" (map-label transition across {alg_old} and {alg_new}; reflects both landscape and method)"
                    if alg_diff else "")
        area_part = f", covering {a_s} km² ({_METHOD_LABEL[trans.area_method]})" if a_s else ""
        sent = (f"On the aligned {y_old} and {y_new} grids {scope_txt} (pixel centres inside boundary), "
                f"{fmt_int(cnt)} cells changed label from {_class_label(older, c_from)} to "
                f"{_class_label(newer, c_to)}{area_part}{alg_note}.")
        keys = (fmt_int(cnt), a_s) if a_s else (fmt_int(cnt),)
        facts.append(Fact("edition_change", "class_transition", fmt_int(cnt), "cells", tuple(refs),
                          sentence=sent, keys=keys))
        return facts[:limit]

    # 2. Grid alignment / resampling / reprojection check
    if is_alignment_query(mentions, ans):
        if aligned:
            alg_clause = (f" Their algorithm versions differ ({alg_old} vs {alg_new}), which affects how label "
                          f"differences are interpreted (landscape vs method) but does not prevent geometric cell-by-cell alignment."
                          if alg_diff else " Their algorithm versions also match.")
            sent = (f"No resampling is needed: the {y_old} and {y_new} rasters share the exact same grid "
                    f"({older.image.width} x {older.image.height} pixels, identical origin, pixel spacing, and CRS "
                    f"{older.crs_info.code or older.crs_info.kind}).{alg_clause}")
            keys = ("No resampling", alg_old, alg_new) if alg_diff else ("No resampling", f"{older.image.width}")
            facts.append(Fact("edition_change", "grid_alignment", "aligned", "", tuple(refs),
                              sentence=sent, keys=keys))
        else:
            sent = (f"The {y_old} and {y_new} rasters do not share the same grid "
                    f"({older.image.width}x{older.image.height} vs {newer.image.width}x{newer.image.height}), "
                    f"so pixel-wise comparison is not performed without resampling; only aggregate totals can be compared.")
            facts.append(Fact("edition_change", "grid_alignment", "not_aligned", "", tuple(refs),
                              sentence=sent, keys=("not share the same grid",)))
        return facts[:limit]

    # 3. Gain / loss decomposition vs net change for a single class (requires aligned grids!)
    want_gain_loss = is_gain_loss_query(mentions, ans)
    if want_gain_loss and len(mentions.class_codes) == 1:
        if not aligned:
            sent = (f"The {y_old} and {y_new} rasters do not share an identical grid, so pixel-wise gain and loss "
                    f"counts cannot be separated.")
            facts.append(Fact("edition_change", "grid_mismatch", "not_aligned", "", tuple(refs),
                              sentence=sent, keys=("not share an identical grid",)))
            return facts[:limit]
        trans = dataset.transition_summary(older, newer, boundary)
        if trans is None:
            return []
        target = mentions.class_codes[0]
        s_old = dataset.class_summary(older, boundary)
        s_new = dataset.class_summary(newer, boundary)
        cnt_old = s_old.counts.get(target, 0)
        cnt_new = s_new.counts.get(target, 0)
        net = cnt_new - cnt_old
        gained_jv = sum(c for (a, b), c in trans.pair_counts.items() if b == target and a != target)
        lost_jv = sum(c for (a, b), c in trans.pair_counts.items() if a == target and b != target)
        nd_to_t = trans.nodata_to_valid.get(target, 0)
        t_to_nd = trans.valid_to_nodata.get(target, 0)
        gained_tot = gained_jv + nd_to_t
        lost_tot = lost_jv + t_to_nd
        bal = gained_tot - lost_tot
        matches_txt = "matches" if bal == net else "differs from"
        nd_note = (f" (nodata transitions: {fmt_int(nd_to_t)} gained, {fmt_int(t_to_nd)} lost)"
                   if (nd_to_t or t_to_nd) else " (zero nodata transitions)")
        sent = (f"Between {y_old} and {y_new} {scope_txt} for {_class_label(newer, target)} (pixel centres inside "
                f"boundary), {fmt_int(gained_tot)} cells became newly labelled and {fmt_int(lost_tot)} cells stopped "
                f"being labelled; their balance ({fmt_int(gained_tot)} - {fmt_int(lost_tot)} = {fmt_int(bal)}) "
                f"{matches_txt} the net change ({fmt_int(cnt_new)} - {fmt_int(cnt_old)} = {fmt_int(net)}){nd_note}.")
        facts.append(Fact("edition_change", "gain_loss_balance", f"{gained_tot} / {lost_tot} / {net}", "cells",
                          tuple(refs), sentence=sent, keys=(fmt_int(gained_tot), fmt_int(lost_tot), fmt_int(net))))
        return facts[:limit]

    # 4. Overall cross-category pixel-wise change share (no specific class named)
    if (not mentions.class_codes or ("all" in toks and "different" in toks)) and aligned:
        trans = dataset.transition_summary(older, newer, boundary)
        if trans is not None and trans.joint_valid_count > 0:
            pct_cnt = (trans.changed_count / trans.joint_valid_count) * 100.0
            pct_s = fmt_decimal(pct_cnt, mentions.share_decimals)
            if pct_s:
                sent = (f"Across all classes between {y_old} and {y_new} {scope_txt} (pixel centres inside boundary), "
                        f"{fmt_int(trans.changed_count)} of {fmt_int(trans.joint_valid_count)} jointly valid cells "
                        f"({pct_s}%) have a different class label in {y_new}.")
                facts.append(Fact("edition_change", "overall_change_share", f"{pct_s}%", "%", tuple(refs),
                                  sentence=sent, keys=(f"{pct_s}%", fmt_int(trans.changed_count))))
                return facts[:limit]

    # 5. Aggregate class change between two editions (works even when grids differ, with explicit notice!)
    if mentions.class_codes:
        s_old = dataset.class_summary(older, boundary)
        s_new = dataset.class_summary(newer, boundary)
        codes = mentions.class_codes
        cls_txt = _classes_label(newer, codes)
        a_old = _area_km2_of(s_old, codes)
        a_new = _area_km2_of(s_new, codes)
        c_old = _count_of(s_old, codes)
        c_new = _count_of(s_new, codes)
        grid_note = "" if aligned else " (aggregate totals only; grids differ so no pixel-wise change is computed)"
        alg_note = (f" Note: {y_old} uses algorithm {alg_old} and {y_new} uses {alg_new}, so map-label differences "
                    f"reflect both landscape change and classification-method differences, not solely actual ground change."
                    if alg_diff else "")
        if a_old is not None and a_new is not None:
            diff = a_new - a_old
            pct = (diff / a_old * 100.0) if a_old > 0.0 else None
            a_old_s = fmt_decimal(a_old, mentions.area_decimals)
            a_new_s = fmt_decimal(a_new, mentions.area_decimals)
            diff_abs_s = fmt_decimal(abs(diff), mentions.area_decimals)
            pct_s = fmt_decimal(abs(pct), mentions.share_decimals) if pct is not None else None
            direction = "larger" if diff >= 0 else "smaller"
            if a_old_s and a_new_s and diff_abs_s:
                pct_part = f" ({pct_s}% of the {y_old} figure)" if pct_s else ""
                sent = (f"In {_year_tag(newer)} vs {_year_tag(older)} {scope_txt} ({_METHOD_LABEL[s_new.area_method]}, "
                        f"pixel centres inside boundary){grid_note}, mapped {cls_txt} changed from {a_old_s} km² "
                        f"in {y_old} to {a_new_s} km² in {y_new}: {diff_abs_s} km² {direction}{pct_part}.{alg_note}")
                keys_list = [diff_abs_s]
                if pct_s:
                    keys_list.append(f"{pct_s}%")
                if alg_diff and bool(stoks & set(ans.classgrid_scope_words)):
                    keys_list = [alg_old, alg_new, diff_abs_s]
                else:
                    keys_list.extend([a_old_s, a_new_s])
                facts.append(Fact("edition_change", "class_edition_delta", diff_abs_s, "km²", tuple(refs),
                                  sentence=sent, keys=tuple(keys_list[:4])))
        else:
            diff_c = c_new - c_old
            sent = (f"Between {y_old} and {y_new} {scope_txt}{grid_note}, {cls_txt} changed from {fmt_int(c_old)} "
                    f"cells to {fmt_int(c_new)} cells (net {diff_c:+,} cells).{alg_note}")
            facts.append(Fact("edition_change", "class_edition_count_delta", diff_c, "cells", tuple(refs),
                              sentence=sent, keys=(fmt_int(c_old), fmt_int(c_new))))
    return facts[:limit]


def _flatten_meta_strings(data: Mapping[str, object]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for k, v in data.items():
        if isinstance(k, str) and v is not None and not isinstance(v, (dict, list, bool)):
            sv = str(v).strip()
            if sv:
                out.append((k, sv))
    return out


def facts_raster_meta(dataset: ClassGridDataset, mentions: ParsedMentions, part: str,
                      ans: AnsweringSettings, limit: int) -> list[Fact]:
    """Kind `raster_meta`: legend code lookup, companion metadata years/dates, raster reference vs production timestamps."""
    toks = mentions.tokens
    stoks = mentions.stemmed_tokens
    facts: list[Fact] = []
    build_words = set(ans.classgrid_meta_build_words)
    date_words = set(ans.classgrid_meta_date_words)

    # 1. Explicit class code lookup (e.g. "value 102")
    if mentions.explicit_codes:
        r0 = dataset.rasters[0]
        for code in mentions.explicit_codes:
            label = r0.legend.get(code)
            refs = [_raster_ref(r0)]
            if label is not None:
                # Pull any sentence from companion docs defining this class or categorical codes
                doc_hits = _doc_matches(dataset, tokenize(label) | {"category", "categorical", "probabilities", "discrete"},
                                        limit=1)
                extra = f" Companion notes: {doc_hits[0][2]}" if doc_hits else ""
                if doc_hits:
                    refs.append(_line_ref(doc_hits[0][0], doc_hits[0][1]))
                sent = (f"In the raster legend ({r0.source.original_file}), integer code {code} designates the "
                        f"discrete land-cover class '{label}' — it is a categorical class identifier, not a "
                        f"percentage or probability.{extra}")
                facts.append(Fact("raster_meta", "legend_code", label, "", tuple(refs),
                                  sentence=sent, keys=(str(code), label)))
            else:
                sent = (f"Code {code} has no entry in the legend belonging to {r0.source.original_file}; "
                        f"no class name is assigned.")
                facts.append(Fact("raster_meta", "legend_code_unknown", str(code), "", tuple(refs),
                                  sentence=sent, keys=(str(code), "no entry")))
        return facts[:limit]

    # 2. Companion JSON metadata vs raster production timestamp ordering (data-driven by value years + general cues)
    q_years = set(mentions.years_question)
    raster_prod_years = {
        dt[0] for r in dataset.rasters if r.production_stamp for dt in (parse_date_value(r.production_stamp),) if dt is not None
    }
    meta_doc_facts: list[Fact] = []
    meta_doc_years: set[int] = set()
    for doc in dataset.meta_docs:
        pairs = _flatten_meta_strings(doc.data)
        year_items: list[tuple[str, str, int]] = []
        date_items: list[tuple[str, str, int, int, int, bool]] = []
        for k, v in pairs:
            by = parse_bare_year(v)
            if by is not None:
                year_items.append((k, v, by))
                continue
            dt = parse_date_value(v)
            if dt is not None:
                date_items.append((k, v, dt[0], dt[1], dt[2], dt[3]))
        ref_entry: tuple[str, str] | None = None
        prod_entries: list[tuple[str, str, int, int, int, bool]] = []
        if year_items and date_items:
            ref_entry = (year_items[0][0], year_items[0][1])
            prod_entries = list(date_items)
        elif len(date_items) >= 2:
            ordered_dt = sorted(date_items, key=lambda e: (e[2], e[3], e[4], e[5]))
            if ordered_dt[0][2] < ordered_dt[-1][2]:
                ref_entry = (ordered_dt[0][0], ordered_dt[0][1])
                prod_entries = ordered_dt[1:]
        if ref_entry is not None and prod_entries:
            meta_doc_years.update(e[2] for e in prod_entries)
            # Prefer a date entry whose key overlaps question tokens, breaking ties by latest calendar date.
            prod_entries.sort(
                key=lambda e: (
                    sum(1 for t in stoks if len(t) >= 4 and t in e[0].lower()),
                    e[2], e[3], e[4],
                ),
                reverse=True,
            )
            ref_k, ref_v = ref_entry
            bld_k, bld_v = prod_entries[0][0], prod_entries[0][1]
            extra_dates = [f"{e[0]}={e[1]}" for e in prod_entries[1:3]]
            extra_txt = ("; " + ", ".join(extra_dates)) if extra_dates else ""
            sent = (f"In {doc.source.original_file}, {ref_k} is {ref_v}, whereas {bld_k} is {bld_v}{extra_txt}. "
                    f"The file timestamp records production, while the reference year is {ref_v}.")
            refs = [_ptr_ref(doc, ref_k), _ptr_ref(doc, bld_k)]
            meta_doc_facts.append(Fact("raster_meta", "boundary_metadata_dates", ref_v, "", tuple(refs),
                                       sentence=sent, keys=(ref_v, bld_v)))

    # 3. Raster file-production timestamp vs reference period (read generically from value formats)
    raster_date_facts: list[Fact] = []
    if stoks & (build_words | date_words | {"historical", "current"}):
        # Prefer rasters whose production timestamp or reference year matches a year mentioned in the question
        ordered = list(dataset.rasters)
        if mentions.years_question:
            ordered.sort(key=lambda r: (
                not any(str(y) in r.production_stamp for y in mentions.years_question),
                r.reference_year not in mentions.years_question,
                -(r.reference_year or 0),
            ))
        else:
            ordered.sort(key=lambda r: -(r.reference_year or 0))
        seen_pairs: set[tuple[int | None, str]] = set()
        for r in ordered:
            sig = (r.reference_year, r.production_stamp)
            if sig in seen_pairs or (r.reference_year is None and not r.production_stamp):
                continue
            seen_pairs.add(sig)
            if r.period_start and r.period_end:
                period_txt = f"{r.period_start} to {r.period_end}"
            elif r.period_start:
                period_txt = r.period_start
            else:
                period_txt = str(r.reference_year)
            ver_txt = f" ({r.version_tag})" if r.version_tag else ""
            cr_lbl = r.production_key or "timestamp"
            cr_txt = f"{cr_lbl} {r.production_stamp}" if r.production_stamp else "no production timestamp"
            ref_y = str(r.reference_year) if r.reference_year is not None else "unknown"
            refs = [_raster_ref(r)]
            doc_hits = _doc_matches(dataset, {"creation", "timestamp", "reference", "year", "production"}, limit=1)
            doc_note = f" {doc_hits[0][2]}" if doc_hits else ""
            if doc_hits:
                refs.append(_line_ref(doc_hits[0][0], doc_hits[0][1]))
            sent = (f"Raster {r.source.original_file}{ver_txt} has {cr_txt}, which is the file production timestamp, "
                    f"while its land-cover reference period is {ref_y} ({period_txt}).{doc_note}")
            keys_l = [ref_y]
            if r.production_stamp:
                keys_l.append(r.production_stamp.split()[0])
            raster_date_facts.append(Fact("raster_meta", "raster_reference_vs_creation", ref_y, "", tuple(refs),
                                          sentence=sent, keys=tuple(keys_l[:4])))

    want_meta_first = bool(meta_doc_facts) and (
        bool(stoks & {"boundary", "json", "ward", "district", "municipality", "polygon", "build", "built", "packaged", "metadata"})
        or (bool(q_years & meta_doc_years) and not bool(q_years & raster_prod_years))
    ) and not (
        bool(q_years & raster_prod_years) and not bool(q_years & meta_doc_years)
    )
    if want_meta_first:
        facts.extend(meta_doc_facts)
        facts.extend(raster_date_facts)
    else:
        facts.extend(raster_date_facts)
        if stoks & {"boundary", "json", "ward", "district", "municipality", "polygon", "build", "built", "metadata"}:
            facts.extend(meta_doc_facts)

    # 4. General raster summary fallback if nothing above fired
    if not facts and dataset.rasters:
        r = dataset.rasters[0]
        sent = (f"Raster {r.source.original_file}: {r.image.width} x {r.image.height} pixels, single-band "
                f"{r.image.sample_format}{r.image.bits} categorical grid, CRS {r.crs_info.code or r.crs_info.kind}, "
                f"{len(r.legend)} legend classes, reference year {_year_tag(r)}.")
        facts.append(Fact("raster_meta", "raster_overview", _year_tag(r), "", (_raster_ref(r),),
                          sentence=sent, keys=(_year_tag(r), str(len(r.legend)))))
    return facts[:limit]


def facts_doc_scope(dataset: ClassGridDataset, mentions: ParsedMentions, part: str,
                    ans: AnsweringSettings, limit: int) -> list[Fact]:
    """Kind `doc_scope`: verified source-inventory scope checks and grounded class/product documentation."""
    toks = mentions.tokens
    stoks = mentions.stemmed_tokens
    inv = dataset.inventory
    facts: list[Fact] = []
    r_default = select_single_raster(dataset, mentions.boundaries[0] if mentions.boundaries else None, mentions)
    if r_default is None:
        r_default = dataset.rasters[0]

    pop_cues = stoks & set(ans.classgrid_unavail_pop_words)
    net_cues = stoks & set(ans.classgrid_unavail_net_words)
    conf_cues = stoks & set(ans.classgrid_unavail_conf_words)

    # 1. Verified check: confidence / probability filtering
    if conf_cues and not inv.has_confidence_band and not inv.has_quality_raster:
        doc_hits = _doc_matches(dataset, stoks | set(ans.classgrid_unavail_conf_words) | {"observation", "categorical"},
                                limit=2)
        refs: list[RowRef] = [_raster_ref(r_default)]
        doc_txt = ""
        if doc_hits:
            refs.extend(_line_ref(d, ln) for d, ln, _ in doc_hits)
            doc_txt = " " + " ".join(s for _, _, s in doc_hits)
        sent = (f"Verified against the supplied sources: per-cell confidence filtering cannot be performed because "
                f"all {inv.raster_count} raster(s) are single-band integer categorical maps with no probability/confidence "
                f"band and no separate quality raster is supplied.{doc_txt}")
        facts.append(Fact("doc_scope", "no_confidence_data", "cannot", "", tuple(refs),
                          sentence=sent, keys=("cannot", "single-band")))

    # 2. Verified check: population / per-resident or pedestrian/road network requests
    elif (pop_cues and not inv.has_population_source) or (net_cues and not inv.has_line_or_point_vector):
        missing_parts: list[str] = []
        if pop_cues and not inv.has_population_source:
            missing_parts.append("no population or resident-count dataset")
        if net_cues and not inv.has_line_or_point_vector:
            missing_parts.append("no road, pedestrian, or point-location vector layer")
        refs = [_raster_ref(r_default)]
        if dataset.boundaries:
            refs.append(_boundary_ref(dataset.boundaries[0]))
        cls_extra = ""
        if mentions.class_codes:
            cls_lbl = _classes_label(r_default, mentions.class_codes)
            doc_hits = _doc_matches(dataset, tokenize(cls_lbl) | toks, limit=1)
            if doc_hits:
                refs.append(_line_ref(doc_hits[0][0], doc_hits[0][1]))
                cls_extra = f" Documentation for {cls_lbl}: {doc_hits[0][2]}"
        else:
            doc_hits = _doc_matches(dataset, toks | {"buildings", "road", "categorical"}, limit=1)
            if doc_hits:
                refs.append(_line_ref(doc_hits[0][0], doc_hits[0][1]))
                cls_extra = f" Companion notes: {doc_hits[0][2]}"
        # If a specific class and boundary are named (e.g. tree area per resident), include the mapped area too
        area_extra = ""
        keys = ["cannot"]
        if pop_cues and not inv.has_population_source:
            keys.append("no population")
        if mentions.class_codes and mentions.boundaries and not mentions.ambiguous_boundary:
            b = mentions.boundaries[0]
            r = select_single_raster(dataset, b, mentions)
            if r is not None:
                summ = dataset.class_summary(r, b)
                akm2 = _area_km2_of(summ, mentions.class_codes)
                a_s = fmt_decimal(akm2, mentions.area_decimals) if akm2 is not None else None
                if a_s:
                    area_extra = (f" (The files do provide mapped {_classes_label(r, mentions.class_codes)} area "
                                  f"of {a_s} km² in {_year_tag(r)} within {b.display_name}, but cannot convert it without denominator data.)")
                    keys.append(a_s)
        sent = (f"Verified against the {len(dataset.sources)} supplied sources: this cannot be computed from the "
                f"attached files alone because they contain only {inv.raster_count} categorical raster(s) and "
                f"{inv.boundary_count} polygon boundary feature(s), with {' and '.join(missing_parts)}."
                f"{cls_extra}{area_extra}")
        facts.append(Fact("doc_scope", "unsupported_external_data", "cannot", "", tuple(refs),
                          sentence=sent, keys=tuple(keys[:4])))

    # 3. Grounded class definition / product limitation sentences from companion documents
    if len(facts) < limit:
        extra_toks: set[str] = set()
        for code in mentions.class_codes:
            lbl = r_default.legend.get(code)
            if lbl:
                extra_toks.update(tokenize(lbl))
        doc_hits = _doc_matches(dataset, toks, frozenset(extra_toks), limit=ans.classgrid_max_doc_sentences)
        if doc_hits:
            refs = [_line_ref(d, ln) for d, ln, _ in doc_hits]
            joined = " ".join(s for _, _, s in doc_hits)
            # Extract clean literal key(s) from the lead doc sentence / class label
            doc_keys: list[str] = []
            if mentions.class_codes:
                lbl = r_default.legend.get(mentions.class_codes[0])
                if lbl and lbl.lower() in joined.lower():
                    doc_keys.append(lbl)
            m_pct = re.search(r"\b(\d{1,3}%)", joined)
            if m_pct and len(doc_keys) < 3:
                doc_keys.append(m_pct.group(1))
            if not doc_keys and r_default.reference_year is not None and str(r_default.reference_year) in joined:
                doc_keys.append(str(r_default.reference_year))
            facts.append(Fact("doc_scope", "product_notes", joined[:120], "", tuple(refs),
                              sentence=f"From {doc_hits[0][0].source.original_file}: {joined}",
                              keys=tuple(doc_keys[:4])))

    return facts[:limit]
