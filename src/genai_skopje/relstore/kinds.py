"""Operation-based, schema-general fact kinds for relstore.

Six compact, general schema operations (no single-question sub-branches, no canned conclusions, no hardcoded schema names):
  1. entity_count      — exact entity-type record count, categorical GROUP BY breakdown, or COUNT(DISTINCT prop)
  2. property_filter   — count of entity-type records matching key=value or a categorical tag value (including verified 0)
  3. numeric_aggregate — mean, sum, min, or max of a named numeric property over an entity type (NULL/empty excluded)
  4. relation_summary  — schema-matched link join totals/distinct endpoints/share, or record-level link target and fan-in
  5. record_lookup     — stored attribute or ISO-date property lookup on an anchored record (verbatim stored values only)
  6. spatial_measure   — verified projected metric CRS: WGS84 transform, 2D Euclidean distance, envelope area, 3D/2D ring area
"""

import json
import re
from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass

from genai_skopje.families.provider import Kind
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.relstore.catalog import (
    EntityRecord,
    LabelCatalog,
    LoadedStore,
    extract_bbox,
    extract_point,
    flatten_props,
    parse_coord_sequence_3d,
)
from genai_skopje.relstore.db import query_timeout, quote_ident
from genai_skopje.relstore.entities import (
    PHRASE_STOPS,
    Mentions,
    WordBank,
    simple_tokens,
    singular,
    split_ident,
    stem_set,
)
from genai_skopje.relstore.geometry import (
    bbox_area_m2,
    distance_2d,
    format_decimal,
    inverse_transverse_mercator,
    ring_metrics_3d,
    safe_float,
)

KIND_ENTITY_COUNT = "entity_count"
KIND_PROPERTY_FILTER = "property_filter"
KIND_NUMERIC_AGGREGATE = "numeric_aggregate"
KIND_RELATION_SUMMARY = "relation_summary"
KIND_RECORD_LOOKUP = "record_lookup"
KIND_SPATIAL_MEASURE = "spatial_measure"

KINDS: tuple[Kind, ...] = (
    Kind(KIND_ENTITY_COUNT, "Exact record counts, categorical group-by breakdowns, and distinct-value counts"),
    Kind(KIND_PROPERTY_FILTER, "Filtered record counts matching key=value or categorical tag values"),
    Kind(KIND_NUMERIC_AGGREGATE, "Mean, sum, minimum, and maximum of a numeric property excluding missing values"),
    Kind(KIND_RELATION_SUMMARY, "Link join counts, distinct endpoints, coverage shares, and record-level link fan-in"),
    Kind(KIND_RECORD_LOOKUP, "Stored attribute and date property values for an identified record"),
    Kind(KIND_SPATIAL_MEASURE, "Verified metric CRS coordinate conversion, 2D distance, envelope area, and 3D ring area"),
)

_MAX_BFS_DEPTH = 8
_MAX_BFS_NODES = 2000
_ISO_DATE_LEN = 10


def _row_ref(store: LoadedStore, table: str, pk_col: str, pk_val: str) -> RowRef:
    return RowRef(store.db_source.source_id, row=None, field=f"{table}.{pk_col}={pk_val}")


def _entity_ref(store: LoadedStore, pk_val: str) -> RowRef:
    ent = store.schema.entity
    return _row_ref(store, ent.table, ent.pk_col, pk_val)


def _link_ref(store: LoadedStore, pk_val: str) -> RowRef:
    lnk = store.schema.link
    assert lnk is not None
    return _row_ref(store, lnk.table, lnk.pk_col, pk_val)


def _display_id(rec: EntityRecord) -> str:
    return rec.ext_id or rec.pk


def _scalar_str(val: object) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val).strip()


def _clean_keys(candidates: Sequence[str]) -> tuple[str, ...]:
    """Keeps up to 4 non-empty literal key values, never emitting bare '0'."""
    out: list[str] = []
    for item in candidates:
        s = item.strip()
        if not s or s == "0" or s in out:
            continue
        out.append(s)
        if len(out) >= 4:
            break
    return tuple(out)


def _specific_label(rec: EntityRecord, store: LoadedStore) -> str:
    if not rec.labels:
        return "record"
    ranked = sorted(
        rec.labels,
        key=lambda lb: (store.catalog.labels[lb].count if lb in store.catalog.labels else 10**9, lb),
    )
    return ranked[0]


def _sample_pks_for_label(store: LoadedStore, label: str, limit: int = 2) -> list[str]:
    ent = store.schema.entity
    sql = f"SELECT {quote_ident(ent.pk_col)}, {quote_ident(ent.labels_col)} FROM {quote_ident(ent.table)}"
    out: list[str] = []
    with closing(store.connect()) as conn, query_timeout(conn, store.timeout_ms):
        for rpk, rlbl in conn.execute(sql):
            if not isinstance(rlbl, str) or label not in rlbl:
                continue
            lbls = json.loads(rlbl)
            if isinstance(lbls, list) and label in lbls:
                out.append(str(rpk))
                if len(out) >= limit:
                    break
    return out


# ---------------------------------------------------------------------------
# Operation routing (`sure_kinds`) — strictly from `part` (+ schema metadata)
# ---------------------------------------------------------------------------


def _has_named_prop(part: str, rec: EntityRecord, mentions: Mentions, bank: WordBank) -> bool:
    ptoks = stem_set(part)
    flat = flatten_props(rec.props)
    if ptoks & bank.words("date"):
        for v in flat.values():
            if isinstance(v, str):
                sv = v.strip()
                if len(sv) == _ISO_DATE_LEN and sv[4] == "-" and sv[7] == "-" and sv[:4].isdecimal():
                    return True
    part_toks = set(simple_tokens(part))
    kv_keys = {k.lower() for k, _ in mentions.kv_pairs}
    attr_hits = ptoks & bank.words("attr")
    for k, v in flat.items():
        if v is None:
            continue
        kl = k.lower()
        if kl in kv_keys:
            continue
        if "_" in kl and kl in part_toks:
            return True
        if attr_hits and (set(split_ident(k)) & attr_hits):
            return True
    return False


_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_TOTAL_NEXT_RE = re.compile(r"\btotal\s+([a-z0-9_]+)\b")
_CONJ_PAIR_RE = re.compile(r"\b([a-z0-9_]+)\s+(and|or)\s+([a-z0-9_]+)\b")


def _named_props_in_part(
    lc: LabelCatalog,
    part: str,
    bank: WordBank,
    exclude_keys: frozenset[str] = frozenset(),
    exclude_tokens: frozenset[str] = frozenset(),
) -> list[str]:
    """Returns property keys of `lc` explicitly referenced by name or distinctive identifier token in `part`."""
    raw_toks = set(simple_tokens(part)) - exclude_tokens
    part_stems = raw_toks | {singular(t) for t in raw_toks}
    label_toks = set(split_ident(lc.label))
    ignore_toks = label_toks | PHRASE_STOPS | bank.words("count")
    hits: list[str] = []
    for k in lc.prop_counts:
        kl = k.lower()
        if kl in exclude_keys or kl in ignore_toks:
            continue
        if kl in part_stems or (len(kl) >= 2 and f"{kl}s" in raw_toks):
            hits.append(k)
            continue
        k_parts = {p for p in split_ident(k) if len(p) >= 3 and p not in ignore_toks}
        if k_parts & part_stems:
            hits.append(k)
    return hits


def _categorical_values_in_part(
    lc: LabelCatalog,
    part: str,
    bank: WordBank,
    exclude_props: frozenset[str] = frozenset(),
    exclude_vals: frozenset[str] = frozenset(),
    min_cardinality: int = 1,
) -> list[tuple[str, str]]:
    """Returns non-constant categorical `(prop_key, val)` mentions in `part` not excluded by active filters."""
    raw_toks = set(simple_tokens(part))
    part_stems = raw_toks | {singular(t) for t in raw_toks}
    part_low = part.lower()
    label_toks = set(split_ident(lc.label))
    ignore_toks = label_toks | PHRASE_STOPS | bank.words("count")
    hits: list[tuple[str, str]] = []
    for prop_key, val_map in lc.categorical.items():
        if prop_key.lower() in exclude_props or len(val_map) < min_cardinality:
            continue
        for val, cnt in val_map.items():
            if cnt >= lc.count:
                continue
            vlow = val.lower()
            if len(vlow) < 3 or vlow in exclude_vals or vlow in ignore_toks:
                continue
            if vlow in part_stems or ("_" in vlow and vlow in part_low):
                hits.append((prop_key, val))
    return hits


def _filter_sentences(part: str, label: str, mentions: Mentions, bank: WordBank) -> str:
    """Extracts the sentence(s) in `part` that carry the filter/label clause rather than trailing caveats."""
    label_low = label.lower()
    val_lows = [v.lower() for v in mentions.filter_values]
    filter_words = bank.words("filter")
    kept: list[str] = []
    for sent in _SENTENCE_SPLIT_RE.split(part):
        s_clean = sent.strip()
        if not s_clean:
            continue
        s_low = s_clean.lower()
        s_toks = stem_set(s_clean)
        if (
            "=" in s_clean
            or label_low in s_low
            or any(v in s_low for v in val_lows)
            or bool(s_toks & filter_words)
        ):
            kept.append(s_clean)
    return " ".join(kept) if kept else part


def _has_plain_count_condition(part: str, lc: LabelCatalog, mentions: Mentions, bank: WordBank) -> bool:
    """True when `part` carries any remaining filter, subtype, absence, or property condition beyond a plain count."""
    raw_toks = set(simple_tokens(part))
    ptoks = stem_set(part)
    if mentions.kv_pairs or mentions.filter_values or mentions.group_prop is not None:
        return True
    if raw_toks & bank.words("absence"):
        return True
    if ptoks & (
        bank.words("filter")
        | bank.words("attr")
        | bank.words("date")
        | bank.words("relation")
        | bank.words("share")
    ):
        return True
    if "<" in part or ">" in part:
        return True
    # Reject "total <property/quantity>" unless followed by the label itself or a generic record/count noun
    label_toks = set(split_ident(lc.label)) | {lc.label.lower()}
    allowed_after_total = label_toks | bank.words("count") | bank.words("count_noun")
    for m in _TOTAL_NEXT_RE.finditer(part.lower()):
        nxt = m.group(1)
        if nxt not in allowed_after_total and singular(nxt) not in allowed_after_total:
            return True
    if _categorical_values_in_part(lc, part, bank):
        return True
    if _named_props_in_part(lc, part, bank):
        return True
    return False


def _has_unhandled_filter_condition(part: str, lc: LabelCatalog, mentions: Mentions, bank: WordBank) -> bool:
    """True when `part` carries an extra condition that `property_filter` would silently drop."""
    raw_toks = set(simple_tokens(part))
    if raw_toks & bank.words("absence"):
        return True
    if mentions.group_prop is not None and len(mentions.group_values) >= 2:
        return True
    kv_keys = {fk.lower() for fk, _ in mentions.kv_pairs}
    kv_vals = {fv.lower() for _, fv in mentions.kv_pairs}
    val_lows = {vf.lower() for vf in mentions.filter_values}
    sub_prop = mentions.group_prop if (mentions.group_prop and len(mentions.group_values) == 1) else None
    sub_val = mentions.group_values[0].lower() if sub_prop is not None else None

    covered_props: set[str] = set(kv_keys)
    if sub_prop is not None:
        covered_props.add(sub_prop.lower())
    for prop_key, val_map in lc.categorical.items():
        if any(v.lower() in val_lows for v in val_map):
            covered_props.add(prop_key.lower())

    covered_vals: set[str] = kv_vals | val_lows
    if sub_val is not None:
        covered_vals.add(sub_val)
    exclude_toks = frozenset(kv_keys | covered_vals)

    if _named_props_in_part(lc, part, bank, exclude_keys=frozenset(covered_props), exclude_tokens=exclude_toks):
        return True
    if _categorical_values_in_part(
        lc, part, bank, exclude_props=frozenset(covered_props), exclude_vals=frozenset(covered_vals), min_cardinality=2
    ):
        return True
    filter_clause = _filter_sentences(part, lc.label, mentions, bank)
    if _categorical_values_in_part(
        lc,
        filter_clause,
        bank,
        exclude_props=frozenset(covered_props),
        exclude_vals=frozenset(covered_vals),
        min_cardinality=1,
    ):
        return True
    # Reject conjunction/disjunction coupling a covered filter value with an uncovered value or OR semantics
    label_toks = set(split_ident(lc.label)) | {lc.label.lower()}
    safe_conj_neighbors = covered_vals | kv_keys | PHRASE_STOPS | label_toks | bank.words("count") | bank.words("count_noun")
    for m in _CONJ_PAIR_RE.finditer(filter_clause.lower()):
        left, conj, right = m.group(1), m.group(2), m.group(3)
        if left in covered_vals or right in covered_vals:
            if conj == "or":
                return True
            other = right if left in covered_vals else left
            if other not in safe_conj_neighbors and singular(other) not in safe_conj_neighbors:
                return True
    return False


def _has_agg_cue(ptoks: frozenset[str], bank: WordBank) -> bool:
    return bool(
        (ptoks & bank.words("mean"))
        or (ptoks & bank.words("sum"))
        or (ptoks & bank.words("min"))
        or (ptoks & bank.words("max"))
    )


def sure_kinds(part: str, full_question: str, store: LoadedStore, mentions: Mentions, bank: WordBank) -> list[str]:
    """Deterministically selects the sure schema operation kind for a question part from Question text only."""
    ptoks = stem_set(part)
    has_ent = bool(mentions.entities_all)
    has_label = mentions.target_label is not None
    has_envelope = bool(ptoks & bank.words("envelope"))
    has_coord = bool(ptoks & bank.words("coord"))
    has_dist = bool(ptoks & bank.words("distance"))
    has_surface = bool(ptoks & bank.words("surface"))
    has_share = bool(ptoks & bank.words("share"))

    # 1. Spatial measures (only when anchored entity/entities exist and no unsupported derived percentage is requested)
    if has_ent and has_coord:
        return [KIND_SPATIAL_MEASURE]
    if len(mentions.entities_all) >= 2 and has_dist:
        return [KIND_SPATIAL_MEASURE]
    if has_ent and has_envelope:
        return [KIND_SPATIAL_MEASURE]
    if has_ent and has_surface and not has_share and not (ptoks & bank.words("attr")):
        return [KIND_SPATIAL_MEASURE]
    if has_envelope and not has_ent:
        # Envelope queries without anchored entities (e.g. container containment checks) are not handled.
        return []

    # 2. Link / relation join summary
    if (
        store.schema.link is not None
        and mentions.target_rel is not None
        and (ptoks & bank.words("relation"))
        and len(mentions.group_values) < 2
        and not (set(simple_tokens(part)) & bank.words("absence"))
    ):
        if has_ent or has_label:
            return [KIND_RELATION_SUMMARY]

    # 3. Numeric aggregate over an entity type (mean / sum / min / max)
    if has_label and _has_agg_cue(ptoks, bank):
        return [KIND_NUMERIC_AGGREGATE]

    # 4. Named record attribute / date lookup
    if has_ent and _has_named_prop(part, mentions.entities_all[0], mentions, bank):
        return [KIND_RECORD_LOOKUP]

    # 5. Filtered property/tag count over an entity type
    if has_label and (bool(mentions.kv_pairs) or bool(mentions.filter_values)):
        lc = store.catalog.labels.get(mentions.target_label or "")
        if lc is not None and not _has_unhandled_filter_condition(part, lc, mentions, bank):
            return [KIND_PROPERTY_FILTER]
        return []

    # 6. Entity count / categorical group-by / distinct property count
    if has_label:
        lc = store.catalog.labels.get(mentions.target_label or "")
        if lc is not None:
            if ptoks & bank.words("distinct"):
                return [KIND_ENTITY_COUNT]
            if mentions.group_prop is not None and bool(ptoks & bank.words("group")):
                return [KIND_ENTITY_COUNT]
            if (ptoks & bank.words("count")) and not _has_plain_count_condition(part, lc, mentions, bank):
                return [KIND_ENTITY_COUNT]

    return []


# ---------------------------------------------------------------------------
# Operation 1: entity_count
# ---------------------------------------------------------------------------


def _pick_named_distinct_prop(lc: LabelCatalog, part: str) -> str | None:
    part_toks = set(simple_tokens(part))
    exact = [k for k in lc.prop_counts if k.lower() in part_toks]
    if len(exact) == 1:
        return exact[0]
    ptoks = stem_set(part)
    scored: list[tuple[int, str]] = []
    for k in lc.prop_counts:
        toks = set(split_ident(k))
        ov = len(toks & ptoks)
        if ov > 0:
            scored.append((ov, k))
    if scored:
        scored.sort(key=lambda x: (-x[0], x[1]))
        if len(scored) == 1 or scored[0][0] > scored[1][0]:
            return scored[0][1]
    return None


def _facts_entity_count(
    part: str, store: LoadedStore, mentions: Mentions, bank: WordBank, limit: int
) -> list[Fact]:
    label = mentions.target_label
    if not label or label not in store.catalog.labels:
        return []
    lc = store.catalog.labels[label]
    ent = store.schema.entity
    ptoks = stem_set(part)

    # 1a. Distinct value count of an explicitly named property
    if ptoks & bank.words("distinct"):
        prop_k = _pick_named_distinct_prop(lc, part)
        if prop_k is None:
            return []
        distinct_vals: set[str] = set()
        non_null = 0
        sample_pks: list[str] = []
        sql = f"SELECT {quote_ident(ent.pk_col)}, {quote_ident(ent.labels_col)}, {quote_ident(ent.props_col)} FROM {quote_ident(ent.table)}"
        with closing(store.connect()) as conn, query_timeout(conn, store.timeout_ms):
            for rpk, rlbl, rprop in conn.execute(sql):
                if not isinstance(rlbl, str) or label not in rlbl:
                    continue
                lbls = json.loads(rlbl)
                if not isinstance(lbls, list) or label not in lbls:
                    continue
                props = json.loads(rprop) if isinstance(rprop, str) else {}
                if not isinstance(props, dict):
                    continue
                val = props.get(prop_k)
                if val is not None and _scalar_str(val):
                    non_null += 1
                    distinct_vals.add(_scalar_str(val))
                    if len(sample_pks) < 2:
                        sample_pks.append(str(rpk))
        d_cnt = len(distinct_vals)
        refs = tuple(_entity_ref(store, pk) for pk in (sample_pks or _sample_pks_for_label(store, label, 2)))
        sentence = (
            f"In table {ent.table}, property {prop_k} has {d_cnt} distinct non-empty values across "
            f"{non_null} of {lc.count} {label} records."
        )
        return [Fact("count", f"distinct {prop_k} ({label})", d_cnt, "count", refs,
                     sentence=sentence, keys=_clean_keys([str(d_cnt), str(lc.count)]))][:limit]

    # 1b. Group-by breakdown over a categorical property
    if mentions.group_prop is not None and mentions.group_prop in lc.categorical and bool(ptoks & bank.words("group")):
        gprop = mentions.group_prop
        vmap = lc.categorical[gprop]
        ordered = sorted(vmap.items(), key=lambda kv: (-kv[1], kv[0]))
        parts_txt = ", ".join(f"{k}={v}" for k, v in ordered)
        sample_pks = _sample_pks_for_label(store, label, 2)
        refs = tuple(_entity_ref(store, pk) for pk in sample_pks)
        sentence = f"In table {ent.table}, {label} has {lc.count} records grouped by {gprop}: {parts_txt}."
        keys = _clean_keys([str(v) for _, v in ordered] + [str(lc.count)])
        return [Fact("count", f"{label} grouped by {gprop}", lc.count, "count", refs,
                     sentence=sentence, keys=keys)][:limit]

    # 1c. Plain count is only valid when no remaining filter, subtype, absence, or property condition exists
    if _has_plain_count_condition(part, lc, mentions, bank):
        return []

    # 1d. Plain exact entity-type count (with concise factual breakdown of top-populated low-cardinality properties)
    sample_pks = _sample_pks_for_label(store, label, 2)
    refs = tuple(_entity_ref(store, pk) for pk in sample_pks)
    ranked_cats = sorted(
        ((sum(vmap.values()), k, vmap) for k, vmap in lc.categorical.items() if 2 <= len(vmap) <= 8),
        key=lambda x: (-x[0], x[1]),
    )
    cat_notes: list[str] = []
    for _, k, vmap in ranked_cats[:3]:
        top_items = sorted(vmap.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        cat_notes.append(f"{k}: {', '.join(f'{vk}={vc}' for vk, vc in top_items)}")
    extra = f" ({'; '.join(cat_notes)})" if cat_notes else ""
    sentence = f"In table {ent.table}, exact label {label} has {lc.count} records{extra}."
    return [Fact("count", f"{label} count", lc.count, "count", refs,
                 sentence=sentence, keys=_clean_keys([str(lc.count)]))][:limit]


# ---------------------------------------------------------------------------
# Operation 2: property_filter
# ---------------------------------------------------------------------------


def _facts_property_filter(
    part: str, store: LoadedStore, mentions: Mentions, bank: WordBank, limit: int
) -> list[Fact]:
    label = mentions.target_label
    if not label or label not in store.catalog.labels:
        return []
    lc = store.catalog.labels[label]
    ent = store.schema.entity

    kv_filters = list(mentions.kv_pairs)
    kv_keys_low = {fk.lower() for fk, _ in kv_filters}
    val_filters = list(mentions.filter_values)
    sub_prop = (
        mentions.group_prop
        if (mentions.group_prop and len(mentions.group_values) == 1 and mentions.group_prop.lower() not in kv_keys_low)
        else None
    )
    sub_val = mentions.group_values[0].lower() if sub_prop is not None else None
    if not kv_filters and not val_filters:
        return []
    if _has_unhandled_filter_condition(part, lc, mentions, bank):
        return []

    match_count = 0
    sample_pks: list[str] = []
    any_label_pk: str | None = None
    sql = f"SELECT {quote_ident(ent.pk_col)}, {quote_ident(ent.labels_col)}, {quote_ident(ent.props_col)} FROM {quote_ident(ent.table)}"
    with closing(store.connect()) as conn, query_timeout(conn, store.timeout_ms):
        for rpk, rlbl, rprop in conn.execute(sql):
            if not isinstance(rlbl, str) or label not in rlbl:
                continue
            lbls = json.loads(rlbl)
            if not isinstance(lbls, list) or label not in lbls:
                continue
            pk_s = str(rpk)
            if any_label_pk is None:
                any_label_pk = pk_s
            if not isinstance(rprop, str):
                continue
            rprop_low = rprop.lower()
            if val_filters and not all(v.lower() in rprop_low for v in val_filters):
                continue
            if kv_filters and not all(v.lower() in rprop_low for _, v in kv_filters):
                continue
            props = json.loads(rprop)
            if not isinstance(props, dict):
                continue
            if sub_prop is not None and sub_val is not None:
                if _scalar_str(props.get(sub_prop, "")).lower() != sub_val:
                    continue
            flat = flatten_props(props)
            flat_low = {k.lower(): _scalar_str(v).lower() for k, v in flat.items() if v is not None}
            if kv_filters:
                if not all(flat_low.get(fk.lower()) == fv.lower() for fk, fv in kv_filters):
                    continue
            if val_filters:
                vals_set = set(flat_low.values())
                if not all(vf.lower() in vals_set for vf in val_filters):
                    continue
            match_count += 1
            if len(sample_pks) < 3:
                sample_pks.append(pk_s)

    refs = tuple(_entity_ref(store, pk) for pk in (sample_pks or ([any_label_pk] if any_label_pk else [])))
    cond_parts = [f"{k}={v}" for k, v in kv_filters] + [f"'{v}'" for v in val_filters]
    if sub_prop is not None and sub_val is not None:
        cond_parts.append(f"{sub_prop}={mentions.group_values[0]}")
    cond_desc = " and ".join(cond_parts)
    if match_count > 0:
        sentence = (
            f"In table {ent.table}, {match_count} of {lc.count} {label} records match {cond_desc}."
        )
        key_cands = [str(match_count)] + [v for _, v in kv_filters] + val_filters
    else:
        sentence = (
            f"Checked all {lc.count} {label} records in table {ent.table}: 0 records match {cond_desc}."
        )
        key_cands = ["0 records"] + [v for _, v in kv_filters] + val_filters
    return [Fact("filter", f"{label} filter ({cond_desc})", match_count, "count", refs,
                 sentence=sentence, keys=_clean_keys(key_cands))][:limit]


# ---------------------------------------------------------------------------
# Operation 3: numeric_aggregate
# ---------------------------------------------------------------------------


def _pick_numeric_prop(lc: LabelCatalog, part: str) -> str | None:
    part_toks = set(simple_tokens(part))
    exact = [k for k, ns in lc.numeric.items() if ns.count > 0 and k.lower() in part_toks]
    if len(exact) == 1:
        return exact[0]
    ptoks = stem_set(part)
    label_toks = set(split_ident(lc.label))
    cands: list[tuple[int, int, str]] = []
    for k, ns in lc.numeric.items():
        if ns.count == 0:
            continue
        kparts = set(split_ident(k)) - label_toks
        overlap = len(kparts & ptoks)
        if overlap == 0:
            continue
        cands.append((overlap, ns.count, k))
    if not cands:
        return None
    cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
    if len(cands) > 1 and cands[0][0] == cands[1][0]:
        # Only disambiguate when top candidate has primary coverage (>=50%) and runner-up is sparse (<20%)
        top_cov = cands[0][1] / max(1, lc.count)
        next_cov = cands[1][1] / max(1, lc.count)
        if not (top_cov >= 0.5 and next_cov < 0.2):
            return None
    return cands[0][2]


def _facts_numeric_aggregate(
    part: str, store: LoadedStore, mentions: Mentions, bank: WordBank, limit: int, default_decimals: int
) -> list[Fact]:
    label = mentions.target_label
    if not label or label not in store.catalog.labels:
        return []
    lc = store.catalog.labels[label]
    prop_key = _pick_numeric_prop(lc, part)
    if prop_key is None:
        return []
    ns = lc.numeric[prop_key]
    if ns.count <= 0:
        return []

    dec = mentions.decimals if mentions.decimals is not None else default_decimals
    mean_s = format_decimal(ns.total / ns.count, dec)
    sum_s = format_decimal(ns.total, dec)
    min_s = format_decimal(ns.minimum, dec)
    max_s = format_decimal(ns.maximum, dec)
    if mean_s is None or sum_s is None or min_s is None or max_s is None:
        return []

    ptoks = stem_set(part)
    all_stats = [("mean", mean_s), ("sum", sum_s), ("min", min_s), ("max", max_s)]
    if ptoks & bank.words("sum"):
        op_name, primary, skip_lbl = "sum", sum_s, "sum"
    elif ptoks & bank.words("min"):
        op_name, primary, skip_lbl = "minimum", min_s, "min"
    elif ptoks & bank.words("max"):
        op_name, primary, skip_lbl = "maximum", max_s, "max"
    else:
        op_name, primary, skip_lbl = "mean", mean_s, "mean"
    other_stats = ", ".join(f"{lbl} {val}" for lbl, val in all_stats if lbl != skip_lbl)

    ent = store.schema.entity
    refs = tuple(_entity_ref(store, pk) for pk in _sample_pks_for_label(store, label, 2))
    sentence = (
        f"In table {ent.table}, {prop_key} across {label} records has {op_name} {primary} "
        f"({other_stats}; computed over {ns.count} valid numeric records, "
        f"{ns.missing} without a numeric value omitted)."
    )
    keys = _clean_keys([primary, str(ns.missing), str(ns.count)])
    return [Fact("aggregate", f"{op_name} {prop_key} ({label})", primary, "", refs,
                 sentence=sentence, keys=keys)][:limit]


# ---------------------------------------------------------------------------
# Operation 4: relation_summary
# ---------------------------------------------------------------------------


def _facts_relation_summary(
    part: str, store: LoadedStore, mentions: Mentions, bank: WordBank, limit: int, default_decimals: int
) -> list[Fact]:
    if store.schema.link is None:
        return []
    rel_type = mentions.target_rel
    if rel_type is None or rel_type not in store.catalog.rels:
        return []
    lnk = store.schema.link
    ent = store.schema.entity
    ptoks = stem_set(part)

    # 4a. Record-level outgoing link target and incoming peer count (fan-in)
    if mentions.entities_all:
        rec = mentions.entities_all[0]
        rec_label = (
            mentions.target_label
            if (mentions.target_label and mentions.target_label in rec.labels)
            else _specific_label(rec, store)
        )
        out_edges = store.outgoing_links(rec.pk, rel_type=rel_type)
        if not out_edges:
            return []
        facts: list[Fact] = []
        for epk, _, target_pk, _ in out_edges[:2]:
            target_rec = store.fetch_entity(target_pk)
            if target_rec is None:
                continue
            inc = store.incoming_links(target_pk, rel_type=rel_type)
            peer_ids: list[str] = []
            peer_pks: set[str] = set()
            for _, _, spk in inc:
                if spk in peer_pks:
                    continue
                srec = store.fetch_entity(spk)
                if srec is not None and rec_label in srec.labels:
                    peer_pks.add(spk)
                    peer_ids.append(_display_id(srec))
            fan_in = len(peer_pks)
            sharing = "unique (1 record)" if fan_in == 1 else f"shared across {fan_in} records"
            t_disp = _display_id(target_rec)
            refs = (_entity_ref(store, rec.pk), _entity_ref(store, target_rec.pk), _link_ref(store, epk))
            sentence = (
                f"In table {lnk.table}, relation {rel_type} links {_display_id(rec)} to target {t_disp}; "
                f"{t_disp} is {sharing} of label {rec_label} ({', '.join(peer_ids[:5])})."
            )
            keys = _clean_keys([str(fan_in), "unique" if fan_in == 1 else "shared", t_disp])
            facts.append(Fact("relation", f"{rel_type} link fan-in ({t_disp})", fan_in, "count", refs,
                              sentence=sentence, keys=keys))
        return facts[:limit]

    # 4b. Type-level link join cardinality, distinct endpoints, and coverage share
    label = mentions.target_label
    if not label or label not in store.catalog.labels:
        return []
    lc = store.catalog.labels[label]
    sql = (
        f"SELECT l.{quote_ident(lnk.pk_col)}, l.{quote_ident(lnk.start_col)}, l.{quote_ident(lnk.end_col)}, "
        f"e.{quote_ident(ent.labels_col)} "
        f"FROM {quote_ident(lnk.table)} l "
        f"JOIN {quote_ident(ent.table)} e ON e.{quote_ident(ent.pk_col)} = l.{quote_ident(lnk.start_col)} "
        f"WHERE l.{quote_ident(lnk.rel_type_col)} = ?"
    )
    link_count = 0
    distinct_starts: set[str] = set()
    distinct_ends: set[str] = set()
    sample_link_pks: list[str] = []
    with closing(store.connect()) as conn, query_timeout(conn, store.timeout_ms):
        for lpk, spk, epk, slbl in conn.execute(sql, (rel_type,)):
            if not isinstance(slbl, str) or label not in slbl:
                continue
            lbls = json.loads(slbl)
            if not isinstance(lbls, list) or label not in lbls:
                continue
            link_count += 1
            distinct_starts.add(str(spk))
            distinct_ends.add(str(epk))
            if len(sample_link_pks) < 3:
                sample_link_pks.append(str(lpk))
    if lc.count <= 0:
        return []
    n_starts = len(distinct_starts)
    n_ends = len(distinct_ends)
    dec = mentions.decimals if mentions.decimals is not None else default_decimals
    pct_str = format_decimal(100.0 * n_starts / lc.count, dec)
    if pct_str is None:
        return []
    refs = tuple(_link_ref(store, pk) for pk in sample_link_pks)
    if ptoks & bank.words("share"):
        sentence = (
            f"Joining table {lnk.table} ({rel_type}) with {ent.table} ({label}): {n_starts} of {lc.count} records "
            f"({pct_str}%) carry an outgoing link ({link_count} total links to {n_ends} distinct targets)."
        )
        keys = _clean_keys([str(n_starts), f"{pct_str}%", str(lc.count)])
    else:
        sentence = (
            f"Joining table {lnk.table} ({rel_type}) with {ent.table} ({label}): {link_count} total link rows, "
            f"{n_starts} distinct {label} source records ({pct_str}% of {lc.count}), and {n_ends} distinct target records."
        )
        keys = _clean_keys([str(link_count), str(n_starts), str(n_ends)])
    return [Fact("relation", f"{rel_type} join summary ({label})", n_starts, "count", refs,
                 sentence=sentence, keys=keys)][:limit]


# ---------------------------------------------------------------------------
# Operation 5: record_lookup
# ---------------------------------------------------------------------------


def _facts_record_lookup(
    part: str, store: LoadedStore, mentions: Mentions, bank: WordBank, limit: int
) -> list[Fact]:
    if not mentions.entities_all:
        return []
    rec = mentions.entities_all[0]
    ent = store.schema.entity
    ref = (_entity_ref(store, rec.pk),)
    ptoks = stem_set(part)
    flat = flatten_props(rec.props)

    # 5a. Stored ISO-date properties lookup
    if ptoks & bank.words("date"):
        date_fields: list[tuple[str, str]] = []
        for k, v in sorted(flat.items()):
            if not isinstance(v, str):
                continue
            sv = v.strip()
            if len(sv) == _ISO_DATE_LEN and sv[4] == "-" and sv[7] == "-" and sv[:4].isdecimal():
                date_fields.append((k, sv))
        if not date_fields:
            return []
        pairs = ", ".join(f"{k}={v}" for k, v in date_fields)
        sentence = f"In table {ent.table}, record {_display_id(rec)} stores date fields: {pairs}."
        keys = _clean_keys([v for _, v in date_fields])
        return [Fact("lookup", f"{_display_id(rec)} dates", date_fields[0][1], "date", ref,
                     sentence=sentence, keys=keys)][:limit]

    # 5b. Stored attribute lookup matched strictly by Question property tokens
    part_toks = set(simple_tokens(part))
    kv_keys = {k.lower() for k, _ in mentions.kv_pairs}
    attr_hits = ptoks & bank.words("attr")
    found_attrs: list[tuple[int, str, str, str]] = []  # (priority, prop_name, display_val, key_val)
    seen_k: set[str] = set()
    for k, v in sorted(flat.items()):
        if v is None:
            continue
        kl = k.lower()
        if kl in kv_keys or kl.endswith("_uom") or kl.endswith("_unit"):
            continue
        tier: int | None = None
        if "_" in kl and kl in part_toks:
            tier = 0
        elif attr_hits and (set(split_ident(k)) & attr_hits):
            tier = 1
        elif attr_hits and safe_float(v) is not None and any(w in kl for w in attr_hits if len(w) >= 5):
            tier = 2
        if tier is None or k in seen_k:
            continue
        seen_k.add(k)
        fv = safe_float(v)
        val_s = f"{fv:g}" if fv is not None else _scalar_str(v)
        if not val_s or len(val_s) > 80:
            continue
        unit_v = flat.get(f"{k}_uom") or flat.get(f"{k}_unit")
        disp = f"{val_s} {_scalar_str(unit_v)}" if isinstance(unit_v, str) and unit_v.strip() else val_s
        found_attrs.append((tier, k, disp, val_s))

    if not found_attrs:
        return []
    found_attrs.sort(key=lambda x: (x[0], x[1]))
    shown = found_attrs[:8]
    pairs = ", ".join(f"{k}={disp}" for _, k, disp, _ in shown)
    sentence = f"In table {ent.table}, record {_display_id(rec)} stores: {pairs}."
    keys = _clean_keys([kv for _, _, _, kv in shown])
    return [Fact("lookup", f"{_display_id(rec)} attributes", shown[0][3], "", ref,
                 sentence=sentence, keys=keys)][:limit]


# ---------------------------------------------------------------------------
# Operation 6: spatial_measure
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RingFace:
    ring_pk: str
    area_3d: float
    area_2d: float


def _find_3d_coords(props: Mapping[str, object]) -> list[tuple[float, float, float]] | None:
    """Finds a 3D coordinate sequence purely from property values without checking property key names."""
    for v in props.values():
        pts = parse_coord_sequence_3d(v)
        if pts is not None:
            return pts
    return None


def _matches_class_value(props: Mapping[str, object], class_filter: str) -> bool:
    cf_low = class_filter.lower()
    return any(isinstance(v, str) and v.strip().lower() == cf_low for v in props.values())


def _collect_3d_ring_faces(
    store: LoadedStore, root_pk: str, class_filter: str | None
) -> list[_RingFace]:
    """Traverses outgoing links from `root_pk` to compute 3D/2D areas from closed polygon rings with geometric holes."""
    if store.schema.link is None:
        return []
    lnk = store.schema.link
    ent = store.schema.entity
    edges_sql = (
        f"SELECT {quote_ident(lnk.rel_type_col)}, {quote_ident(lnk.end_col)} "
        f"FROM {quote_ident(lnk.table)} WHERE {quote_ident(lnk.start_col)} = ?"
    )
    node_sql = (
        f"SELECT {quote_ident(ent.props_col)} FROM {quote_ident(ent.table)} "
        f"WHERE {quote_ident(ent.pk_col)} = ? LIMIT 1"
    )

    faces: list[_RingFace] = []
    with closing(store.connect()) as conn, query_timeout(conn, store.timeout_ms):
        def _get_props(pk: str) -> dict[str, object] | None:
            row = conn.execute(node_sql, (pk,)).fetchone()
            if row is None or not isinstance(row[0], str):
                return None
            props = json.loads(row[0])
            return props if isinstance(props, dict) else None

        # Step 1: Identify starting records (either class-filtered semantic child records or root_pk directly)
        start_pks: list[str] = []
        if class_filter is not None:
            visited: set[str] = {root_pk}
            queue: deque[tuple[str, int]] = deque([(root_pk, 0)])
            while queue and len(visited) < _MAX_BFS_NODES:
                cur_pk, depth = queue.popleft()
                if depth >= 3:
                    continue
                for _, end_pk in conn.execute(edges_sql, (cur_pk,)).fetchall():
                    epk = str(end_pk)
                    if epk in visited:
                        continue
                    visited.add(epk)
                    props = _get_props(epk)
                    if props is None:
                        continue
                    if _matches_class_value(props, class_filter):
                        start_pks.append(epk)
                    else:
                        queue.append((epk, depth + 1))
        else:
            start_pks = [root_pk]

        # Step 2: From each start record, traverse downward to collect 3D coordinate rings grouped by parent polygon
        for spk in start_pks:
            sub_vis: set[str] = {spk}
            sub_q: deque[tuple[str, int]] = deque([(spk, 0)])
            poly_rings: dict[str, list[tuple[str, str, list[tuple[float, float, float]]]]] = {}
            while sub_q and len(sub_vis) < _MAX_BFS_NODES:
                cpk, d = sub_q.popleft()
                if d >= _MAX_BFS_DEPTH:
                    continue
                for rt, end_pk in conn.execute(edges_sql, (cpk,)).fetchall():
                    epk = str(end_pk)
                    rt_s = str(rt)
                    if epk in sub_vis:
                        continue
                    sub_vis.add(epk)
                    nprops = _get_props(epk)
                    if nprops is None:
                        continue
                    coords = _find_3d_coords(nprops)
                    if coords is not None:
                        poly_rings.setdefault(cpk, []).append((rt_s, epk, coords))
                    else:
                        sub_q.append((epk, d + 1))

            for rings in poly_rings.values():
                measured: list[tuple[str, str, float, float]] = []
                for rt_s, rpk, coords in rings:
                    m = ring_metrics_3d(coords)
                    if m is not None:
                        measured.append((rt_s, rpk, m[0], m[1]))
                if not measured:
                    continue
                rel_types = {m[0] for m in measured}
                if len(rel_types) == 1:
                    outer_rt = measured[0][0]
                    ext_3d = sum(m[2] for m in measured)
                    ext_2d = sum(m[3] for m in measured)
                    int_3d = int_2d = 0.0
                    rep_pk = measured[0][1]
                else:
                    # Purely geometric: on a polygon with 2+ ring link types, the largest ring is the outer boundary
                    largest = max(measured, key=lambda m: m[2])
                    outer_rt, rep_pk = largest[0], largest[1]
                    ext_3d = sum(m[2] for m in measured if m[0] == outer_rt)
                    ext_2d = sum(m[3] for m in measured if m[0] == outer_rt)
                    int_3d = sum(m[2] for m in measured if m[0] != outer_rt)
                    int_2d = sum(m[3] for m in measured if m[0] != outer_rt)
                faces.append(_RingFace(ring_pk=rep_pk, area_3d=max(0.0, ext_3d - int_3d), area_2d=max(0.0, ext_2d - int_2d)))
    return faces


def _facts_spatial_measure(
    part: str, store: LoadedStore, mentions: Mentions, bank: WordBank, limit: int, default_decimals: int
) -> list[Fact]:
    crs = store.verified_crs
    if crs is None or not mentions.entities_all:
        return []
    ent = store.schema.entity
    ptoks = stem_set(part)

    # 6a. Coordinate transform from verified projected metric CRS to WGS84 lon/lat
    if ptoks & bank.words("coord"):
        if crs.tm is None:
            return []
        rec = mentions.entities_all[0]
        pt = extract_point(rec.props)
        if pt is None:
            return []
        x, y = pt
        ll = inverse_transverse_mercator(x, y, crs.tm)
        if ll is None:
            return []
        lon_s = format_decimal(ll[0], 6)
        lat_s = format_decimal(ll[1], 6)
        if lon_s is None or lat_s is None:
            return []
        sentence = (
            f"In table {ent.table}, record {_display_id(rec)} has projected coordinates ({x:.3f}, {y:.3f} m) "
            f"in {crs.code}, projecting to WGS84 longitude {lon_s}, latitude {lat_s}."
        )
        return [Fact("spatial", f"{_display_id(rec)} WGS84 coordinates", f"{lon_s}, {lat_s}", "deg",
                     (_entity_ref(store, rec.pk),), sentence=sentence, keys=_clean_keys([lon_s, lat_s]))][:limit]

    # 6b. 2D Euclidean straight-line distance between two anchored entities
    if len(mentions.entities_all) >= 2 and (ptoks & bank.words("distance")):
        r1, r2 = mentions.entities_all[0], mentions.entities_all[1]
        p1, p2 = extract_point(r1.props), extract_point(r2.props)
        if p1 is None or p2 is None:
            return []
        dist = distance_2d(p1, p2)
        if dist is None:
            return []
        dec = mentions.dist_decimals if mentions.dist_decimals is not None else (
            mentions.decimals if mentions.decimals is not None else 1
        )
        d_str = format_decimal(dist, dec)
        if d_str is None:
            return []
        refs = (_entity_ref(store, r1.pk), _entity_ref(store, r2.pk))
        sentence = (
            f"In {crs.code}, the 2D Euclidean straight-line distance between the stored points of "
            f"{_display_id(r1)} and {_display_id(r2)} (table {ent.table}) is {d_str} m."
        )
        return [Fact("spatial", f"2D distance {_display_id(r1)} to {_display_id(r2)}", d_str, "m",
                     refs, sentence=sentence, keys=_clean_keys([d_str, "straight-line"]))][:limit]

    # 6c. Axis-aligned bounding-box area of anchored entity/entities
    if ptoks & bank.words("envelope"):
        dec = mentions.area_decimals if mentions.area_decimals is not None else (
            mentions.decimals if mentions.decimals is not None else default_decimals
        )
        in_ha = mentions.area_unit == "ha"
        unit = "ha" if in_ha else "m²"
        divisor = 10000.0 if in_ha else 1.0
        entries: list[tuple[EntityRecord, str, float]] = []
        for rec in mentions.entities_all:
            box = extract_bbox(rec.props)
            if box is None:
                continue
            am2 = bbox_area_m2(box)
            if am2 is None:
                continue
            v_str = format_decimal(am2 / divisor, dec)
            if v_str is not None:
                entries.append((rec, v_str, am2))
        if not entries:
            return []
        refs = tuple(_entity_ref(store, rec.pk) for rec, _, _ in entries)
        summary = ", ".join(f"{_display_id(rec)}: {v_str} {unit}" for rec, v_str, _ in entries)
        sentence = f"Axis-aligned bounding-box areas in {crs.code} (table {ent.table}): {summary}."
        keys = _clean_keys([v_str for _, v_str, _ in entries])
        facts = [Fact("spatial", "bounding-box areas", summary, unit, refs, sentence=sentence, keys=keys)]
        for rec, v_str, am2 in entries:
            m2_str = format_decimal(am2, 1) or f"{am2:.1f}"
            facts.append(Fact(
                "spatial", f"bounding-box area ({_display_id(rec)})", v_str, unit,
                (_entity_ref(store, rec.pk),),
                sentence=f"Bounding box of {_display_id(rec)} in table {ent.table} has area {v_str} {unit} ({m2_str} m²).",
                keys=_clean_keys([v_str]),
            ))
        return facts[:limit]

    # 6d. 3D and 2D horizontal surface area from linked 3D polygon rings
    if ptoks & bank.words("surface"):
        rec = mentions.entities_all[0]
        faces = _collect_3d_ring_faces(store, rec.pk, mentions.class_filter)
        if not faces:
            return []
        total_3d = sum(f.area_3d for f in faces)
        total_2d = sum(f.area_2d for f in faces)
        if total_3d <= 0.0:
            return []
        area_dec = mentions.area_decimals if mentions.area_decimals is not None else 1
        a3_str = format_decimal(total_3d, area_dec)
        a2_str = format_decimal(total_2d, area_dec)
        if a3_str is None or a2_str is None:
            return []
        refs = tuple(dict.fromkeys([_entity_ref(store, rec.pk), *(_entity_ref(store, f.ring_pk) for f in faces[:2])]))
        cls_note = f" (class {mentions.class_filter})" if mentions.class_filter else ""
        sentence = (
            f"From linked 3D polygon rings of {_display_id(rec)}{cls_note} in {crs.code} "
            f"(table {ent.table}, {len(faces)} polygons), total 3D surface area is {a3_str} m² "
            f"and 2D horizontal projection is {a2_str} m²."
        )
        return [Fact("spatial", f"{_display_id(rec)} 3D surface area", a3_str, "m²", refs,
                     sentence=sentence, keys=_clean_keys([a3_str, a2_str]))][:limit]

    return []


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------


def facts_for_kind(
    kind: str,
    part: str,
    store: LoadedStore,
    mentions: Mentions,
    bank: WordBank,
    limit: int,
    default_decimals: int,
) -> list[Fact]:
    if kind == KIND_ENTITY_COUNT:
        return _facts_entity_count(part, store, mentions, bank, limit)
    if kind == KIND_PROPERTY_FILTER:
        return _facts_property_filter(part, store, mentions, bank, limit)
    if kind == KIND_NUMERIC_AGGREGATE:
        return _facts_numeric_aggregate(part, store, mentions, bank, limit, default_decimals)
    if kind == KIND_RELATION_SUMMARY:
        return _facts_relation_summary(part, store, mentions, bank, limit, default_decimals)
    if kind == KIND_RECORD_LOOKUP:
        return _facts_record_lookup(part, store, mentions, bank, limit)
    if kind == KIND_SPATIAL_MEASURE:
        return _facts_spatial_measure(part, store, mentions, bank, limit, default_decimals)
    return []
