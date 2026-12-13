"""Menu of the five topic-agnostic kinds and deterministic `sure_kinds` router for `classgrid`."""

from collections.abc import Callable

from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.classgrid.entities import (
    ParsedMentions,
    is_alignment_query,
    is_gain_loss_query,
    select_edition_pair,
)
from genai_skopje.classgrid.facts import (
    facts_boundary_coverage,
    facts_class_stats,
    facts_doc_scope,
    facts_edition_change,
    facts_raster_meta,
)
from genai_skopje.classgrid.load import ClassGridDataset
from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact

KINDS: tuple[Kind, ...] = (
    Kind("class_stats", "Pixel count, area, and share of one or more classes within a boundary or across areas"),
    Kind("boundary_coverage", "Vector-area coverage of a boundary by a raster, uncovered direction, missing grid tile, or crop vs boundary"),
    Kind("edition_change", "Cross-edition change for the same area: net delta, overall changed share, class transitions, gain/loss, and grid alignment"),
    Kind("raster_meta", "Legend code lookup, raster reference period vs creation date, algorithm version, and boundary metadata dates"),
    Kind("doc_scope", "Class definitions, product limitations, and verified inventory of unavailable external data"),
)

FactFn = Callable[[ClassGridDataset, ParsedMentions, str, AnsweringSettings, int], list[Fact]]

FUNCTIONS: dict[str, FactFn] = {
    "class_stats": facts_class_stats,
    "boundary_coverage": facts_boundary_coverage,
    "edition_change": facts_edition_change,
    "raster_meta": facts_raster_meta,
    "doc_scope": facts_doc_scope,
}


def sure_kinds(dataset: ClassGridDataset, mentions: ParsedMentions, part: str,
               ans: AnsweringSettings) -> list[str]:
    """Deterministically picks the ordered kinds for a question part from entities and configured cue words."""
    toks = mentions.tokens
    stoks = mentions.stemmed_tokens
    inv = dataset.inventory
    chosen: list[str] = []

    def add(kind_id: str) -> None:
        if kind_id not in chosen:
            chosen.append(kind_id)

    boundary_ok = (not mentions.ambiguous_boundary) and (not mentions.unresolved_boundary)
    asks_quantity = bool(
        stoks & (set(ans.classgrid_area_words) | set(ans.classgrid_share_words) | {"count", "many", "number"})
    )

    # 1. Unavailable external data / confidence filtering (verified against dataset inventory)
    need_unavail_conf = bool(stoks & set(ans.classgrid_unavail_conf_words)) and not (
        inv.has_confidence_band or inv.has_quality_raster
    )
    need_unavail_pop = bool(stoks & set(ans.classgrid_unavail_pop_words)) and not inv.has_population_source
    need_unavail_net = bool(stoks & set(ans.classgrid_unavail_net_words)) and not inv.has_line_or_point_vector
    if need_unavail_conf or need_unavail_pop or need_unavail_net:
        # Distinguish explicit code lookup (e.g. "code 102") from general confidence filtering
        if mentions.explicit_codes and not (stoks & {"filter", "filtering", "confidence", "quality", "threshold"}):
            add("raster_meta")
            add("doc_scope")
            return chosen
        add("doc_scope")
        if need_unavail_conf:
            add("raster_meta")
        if mentions.class_codes and mentions.boundaries and boundary_ok and not need_unavail_net:
            add("class_stats")
        return chosen

    # 2. Explicit legend code lookup (e.g. "code 102", "class 103")
    if mentions.explicit_codes and not (stoks & (set(ans.classgrid_area_words) | {"count", "many", "number"})):
        add("raster_meta")
        add("doc_scope")
        return chosen

    # 3. Metadata / file timestamp / build-date / vintage questions (checked BEFORE class_stats so incidental
    #    words matching a legend label like "built" never misroute a metadata question to area stats!)
    build_words = set(ans.classgrid_meta_build_words)
    date_meta_words = {"date", "dates", "timestamp", "timestamps", "vintage", "provenance", "metadata", "header", "tag", "tags"}
    ref_year_meta = bool(stoks & {"represent", "represented", "reference"}) and bool(
        stoks & {"year", "period", "date", "file", "geotiff", "raster", "json", "boundary"}
    )
    if ((stoks & build_words) or (toks & date_meta_words) or ref_year_meta) and not asks_quantity and mentions.transition_pair is None:
        add("raster_meta")
        add("doc_scope")
        return chosen

    # 3b. Denominator variant comparison (e.g., water included vs excluded on single edition)
    if mentions.water_mode == "both" and mentions.class_codes and boundary_ok:
        add("class_stats")
        return chosen

    # 4. Cross-edition / cross-year comparison, transitions, gain/loss, or grid alignment
    boundary0 = mentions.boundaries[0] if mentions.boundaries else None
    has_pair = boundary_ok and (
        (boundary0 is not None or not dataset.boundaries)
        and (select_edition_pair(dataset, boundary0, mentions) is not None)
    )
    align_hit = is_alignment_query(mentions, ans)
    gain_loss_hit = is_gain_loss_query(mentions, ans)
    change_hit = bool(stoks & set(ans.classgrid_change_words))
    two_years_q = len(mentions.years_question) >= 2
    two_years_ctx = len(mentions.years_context) >= 2
    two_editions_ref = two_years_ctx and len(mentions.boundaries) < 2 and bool(toks & {"two", "both"})
    if has_pair and (
        mentions.transition_pair is not None
        or align_hit
        or gain_loss_hit
        or two_years_q
        or two_editions_ref
        or (two_years_ctx and change_hit)
    ):
        add("edition_change")
        if align_hit and mentions.transition_pair is None:
            add("raster_meta")
        if stoks & set(ans.classgrid_scope_words):
            add("doc_scope")
        return chosen

    # 5. Boundary coverage, missing tile, gap direction, or unmasked rectangular window vs boundary
    cov_words = set(ans.classgrid_coverage_words)
    crop_words = set(ans.classgrid_crop_words)
    dir_words = set(ans.classgrid_direction_words)
    rect_cues = {"rectangle", "rectangular", "bounding", "box", "window", "unmasked", "cutout"}
    if mentions.boundaries and boundary_ok:
        multi_area_class = len(mentions.boundaries) >= 2 and bool(mentions.class_codes)
        class_qty_override = bool(mentions.class_codes) and asks_quantity and not bool(stoks & (rect_cues | {"tile", "gap", "missing"}))
        is_cov = bool(stoks & (cov_words | dir_words)) and not multi_area_class and not class_qty_override and not (
            bool(mentions.class_codes)
            and not bool(stoks & (crop_words | dir_words | {"coverage", "covered", "gap", "missing", "uncovered", "outside", "tile"}))
        )
        if is_cov:
            add("boundary_coverage")
            if (stoks & crop_words) and mentions.class_codes:
                add("class_stats")
            return chosen

    # 6. Class statistics, multi-area comparisons, nominal checks, and class-definition/label questions
    allow_all_rank = (
        len(dataset.boundaries) >= 2
        and not mentions.boundaries
        and not mentions.ambiguous_boundary
        and bool(stoks & {"rank", "order", "highest", "lowest", "most", "least"})
    )
    if (mentions.class_codes or mentions.broad_veg_query) and (boundary_ok or allow_all_rank):
        is_pure_label = bool(stoks & {"label", "definition", "meaning"}) and not bool(
            stoks & (set(ans.classgrid_count_words) | set(ans.classgrid_share_words)
                     | {"km2", "km²", "hectare", "hectares", "ha", "give", "check", "historical",
                        "compute", "calculate", "report", "much"})
        )
        if is_pure_label:
            add("doc_scope")
            add("class_stats")
            return chosen
        add("class_stats")
        if len(mentions.boundaries) >= 2:
            add("boundary_coverage")
        if stoks & {"historical", "current"}:
            add("raster_meta")
        if stoks & set(ans.classgrid_scope_words):
            add("doc_scope")
        return chosen

    return chosen
