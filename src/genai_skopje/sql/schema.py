"""Budget-aware multi-source schema and SQL result formatter (Rounds 002–008).

Lists EVERY source of the question (SQL tables, mixed archives, non-tabular document sources, guides, and unreadable
sources) so no document is silently dropped and no failed materialization is mislabelled as a document. Deterministically
ranks tables and columns via `sql/linking.py` (BM25F, Cyrillic/Latin folding, companion cross-refs, twin disambiguation),
expands at most `schema_max_full_tables` top tables with top relevant columns in full + remaining columns by name only,
and keeps every other table visible in a compact directory + `_manifest`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from genai_skopje.packing import PackingSettings, SourceAlias, estimate_tokens
from genai_skopje.retrieval.rank import Hit
from genai_skopje.sql.engine import SessionTable, SqlResult, SqlSession
from genai_skopje.sql.linking import (
    LinkingConfig,
    match_table_column_values,
    rank_and_link_tables,
    rank_table_columns,
    tokenize_linking,
)
from genai_skopje.sql.shape import (
    DEFAULT_FULL_BUDGET_SHARE,
    LongTableInfo,
    format_long_table_compact_note,
    format_long_table_note,
    wide_view_fits_schema_budget,
)
from genai_skopje.sql.spatial import SPATIAL_SCHEMA_NOTE, has_spatial_columns
from genai_skopje.sql.store import ISO_DATE_UNITS, ColumnMeta, SourceSql, TableMeta

_CELL_MAX_CHARS = 80
_RESULT_CELL_MAX_CHARS = 160
_MANIFEST_CELL_MAX_CHARS = 2000
_SAMPLE_MAX_COLS = 12
_COMPACT_MAX_COLS = 12
_COMPACT_TITLE_CHARS = 90
_WIDE_TABLE_COLS = 28
_DISTINCT_MAX_ROWS = 500
_DISTINCT_SAMPLE_ROWS = 5000
_DISTINCT_MAX_VALUES = 16
_DISTINCT_MAX_VAL_CHARS = 36
_DISTINCT_MAX_COLS = 4
_MAX_FULL_TABLES = 6
_MAX_FULL_COLS = 12
_MAX_TABLES_PER_SOURCE = 1
_WIDE_HEAD_COLS = 3
_WIDE_TAIL_COLS = 6
_WIDE_TEXT_COLS = 4
_RANK_IDF_SMOOTH = 0.25
_RANK_HEAD_WEIGHT = 2.0
_RANK_EXTRA_WEIGHT = 0.5
_RANK_META_PENALTY = 0.5
_MATCHED_COL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|IN\b)")


def _ir_tokens(text: str) -> set[str]:
    return set(tokenize_linking(text))


@dataclass(frozen=True)
class RenderedSchema:
    text: str
    tokens: int
    cut: int
    shown: int = 0
    top_source_ids: frozenset[str] = frozenset()
    active_tables: tuple[str, ...] = ()
    active_columns: tuple[tuple[str, tuple[str, ...]], ...] = ()


def _fmt_cell(val: object, limit: int) -> str:
    if val is None:
        return "NULL"
    text = " ".join(str(val).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def render_sources(aliases: Sequence[SourceAlias], materialized: Mapping[str, SourceSql],
                   session: SqlSession, *, guide_ids: set[str], failed_ids: set[str] | None = None,
                   named_id: str | None = None) -> str:
    """Renders a complete inventory of ALL question sources: SQL tables, documents, guides, and unreadable files. The
    source `named_id`, the one the question names best (package A, 25.11.2026), comes first with a mark."""
    by_source: dict[str, list[SessionTable]] = {}
    for st in session.tables:
        by_source.setdefault(st.source_id, []).append(st)
    failed = failed_ids or set()
    if named_id is not None:
        aliases = sorted(aliases, key=lambda alias: alias.source_id != named_id)

    lines: list[str] = []
    for alias in aliases:
        if alias.source_id in guide_ids:
            lines.append(f"{alias.alias}: {alias.file} — Guide (text included in Guides section)")
            continue
        if alias.problem is not None:
            lines.append(f"{alias.alias}: {alias.file} — Unreadable ({alias.problem})")
            continue
        if alias.source_id in failed:
            lines.append(f"{alias.alias}: {alias.file} — Unreadable (sql_materialize_error)")
            continue
        tables = by_source.get(alias.source_id, [])
        if tables:
            names = ", ".join(f"{t.sql_name} ({t.meta.row_count} rows)" for t in tables[:6])
            more = f", +{len(tables) - 6} more in _manifest" if len(tables) > 6 else ""
            mat = materialized.get(alias.source_id)
            doc_note = (
                "; also contains non-tabular document(s) (use action \"use_documents\" if needed)"
                if (mat is not None and mat.has_documents) else ""
            )
            lines.append(f"{alias.alias}: {alias.file} — SQL table(s): {names}{more}{doc_note}")
        else:
            mat = materialized.get(alias.source_id)
            kind = mat.reader if mat is not None else (alias.reader or "document")
            lines.append(
                f"{alias.alias}: {alias.file} — Document ({kind}, not in SQL; use action \"use_documents\" "
                f"if the answer is in this document)"
            )
    if named_id is not None and aliases and aliases[0].source_id == named_id:
        lines[0] += " — named in the question"
    return "\n".join(lines)


def _format_col(col: ColumnMeta, table_unit: str) -> str:
    if col.unit == "comma_digits":
        type_part = (
            f"{col.sql_type}, ambiguous comma digits: REPLACE({col.name}, ',', '') + 0 if thousands, "
            f"or REPLACE({col.name}, ',', '.') + 0 if decimal comma"
        )
    elif col.unit == "dot_digits":
        type_part = (
            f"{col.sql_type}, ambiguous dot digits: REPLACE({col.name}, '.', '') + 0 if thousands, "
            f"or CAST({col.name} AS REAL) if decimal point"
        )
    elif col.unit in ISO_DATE_UNITS:
        type_part = f"{col.sql_type}, YYYY-MM-DD"
    else:
        type_part = col.sql_type + (f", {col.unit}" if col.unit and col.unit != table_unit else "")
    orig = col.original.strip()
    has_non_ascii_letter = any(ch.isalpha() and not ch.isascii() for ch in orig)
    show_orig = bool(orig) and (has_non_ascii_letter or col.name.startswith("col_"))
    if show_orig:
        return f'{col.name} "{_fmt_cell(orig, 40)}" ({type_part})'
    return f"{col.name} ({type_part})"


def _must_keep_cols(
    sql_name: str, matched_values: str, join_note: str, long_info: LongTableInfo | None = None,
) -> set[str]:
    keep: set[str] = set()
    if matched_values:
        keep.update(_MATCHED_COL_RE.findall(matched_values))
    if join_note:
        keep.update(re.findall(rf"\b{re.escape(sql_name)}\.([a-zA-Z_][a-zA-Z0-9_]*)", join_note))
    if long_info is not None:
        keep.update((*long_info.entity_cols, long_info.key_col, *long_info.value_cols))
    return keep


def _order_with_tied_twins(
    ranked: Sequence[SessionTable],
    tied_twins: frozenset[str],
    cap: int,
    *,
    tied_twin_groups: Sequence[frozenset[str]] = (),
    scores: Mapping[str, float] | None = None,
    max_per_source: int = 1,
) -> list[SessionTable]:
    ordered = list(ranked)
    if cap <= 0 or len(ordered) <= cap:
        return ordered
    # Gentle multi-source diversity when >= 2 distinct sources compete for limited full-table slots:
    # in Pass 1 take up to `max_per_source` positive-scoring table(s) per source (so 0-score distractors never
    # displace a matching source's 2nd table, while no single wide workbook crowds out sibling matching sources).
    if max_per_source > 0 and len({st.source_id for st in ordered}) >= 2:
        any_pos = bool(scores) and any(scores.get(st.sql_name, 0.0) > 0.0 for st in ordered)
        primary: list[SessionTable] = []
        deferred: list[SessionTable] = []
        src_counts: dict[str, int] = {}
        for st in ordered:
            is_pos = (not any_pos) or (scores is not None and scores.get(st.sql_name, 0.0) > 0.0)
            if len(primary) < cap and is_pos and src_counts.get(st.source_id, 0) < max_per_source:
                primary.append(st)
                src_counts[st.source_id] = src_counts.get(st.source_id, 0) + 1
            else:
                deferred.append(st)
        if len(primary) < cap:
            need = cap - len(primary)
            primary.extend(deferred[:need])
            deferred = deferred[need:]
        ordered = [*primary, *deferred]
    groups = tuple(tied_twin_groups) if tied_twin_groups else ((tied_twins,) if tied_twins else ())
    if not groups:
        return ordered
    top = ordered[:cap]
    rest = ordered[cap:]
    top_names = {st.sql_name for st in top}
    # Only promote missing siblings of twin groups that ALREADY have a member in `top`,
    # and only displace lower-ranked non-members BELOW that group's anchor (never evicting higher-ranked winners!).
    protected: set[str] = set()
    demoted: list[SessionTable] = []
    for grp in groups:
        anchor_idxs = [i for i, st in enumerate(top) if st.sql_name in grp]
        if not anchor_idxs:
            continue
        protected.update(grp)
        anchor = anchor_idxs[0]
        siblings = [st for st in rest if st.sql_name in grp]
        if not siblings:
            continue
        for sib in siblings:
            swap_idx = next(
                (i for i in range(len(top) - 1, anchor, -1) if top[i].sql_name not in protected),
                None,
            )
            if swap_idx is None:
                break
            rest.remove(sib)
            demoted.append(top.pop(swap_idx))
            top.insert(anchor + 1, sib)
            top_names.add(sib.sql_name)
    return [*top, *demoted, *rest]


def _select_full_columns(
    meta: TableMeta,
    question: str,
    *,
    prune_cols: bool,
    wide_table_cols: int,
    schema_max_full_cols: int,
    must_keep_cols: set[str] | None,
    matched_col_samples: Mapping[str, tuple[str, ...]] | None,
    bm25_k1: float,
    bm25_b: float,
) -> tuple[list[ColumnMeta], list[str]]:
    eff_must_keep = set(must_keep_cols or set())
    if matched_col_samples:
        eff_must_keep.update(matched_col_samples.keys())
    eff_full_cols = schema_max_full_cols
    if prune_cols and len(meta.columns) > wide_table_cols:
        eff_full_cols = min(schema_max_full_cols if schema_max_full_cols > 0 else wide_table_cols, 12)
    return rank_table_columns(
        meta.columns, question, max_full_cols=eff_full_cols,
        must_keep_names=eff_must_keep, bm25_k1=bm25_k1, bm25_b=bm25_b,
    )


def _active_schema_selection(
    full_tables: Sequence[SessionTable],
    raw_gtfs_tables: Sequence[SessionTable],
    *,
    question: str,
    per_table_links: Mapping[str, str],
    join_note: str,
    long_map: Mapping[str, LongTableInfo],
    value_matched_by_tbl: Mapping[str, Mapping[str, tuple[str, ...]]],
    prune_by_tbl: Mapping[str, bool],
    wide_table_cols: int,
    schema_max_full_cols: int,
    bm25_k1: float,
    bm25_b: float,
) -> tuple[tuple[str, ...], tuple[tuple[str, tuple[str, ...]], ...]]:
    active_names: list[str] = []
    active_cols: list[tuple[str, tuple[str, ...]]] = []
    for st in full_tables:
        mk = _must_keep_cols(st.sql_name, per_table_links.get(st.sql_name, ""), join_note, long_map.get(st.sql_name))
        full_cols, _ = _select_full_columns(
            st.meta, question,
            prune_cols=prune_by_tbl.get(st.sql_name, False),
            wide_table_cols=wide_table_cols,
            schema_max_full_cols=schema_max_full_cols,
            must_keep_cols=mk,
            matched_col_samples=value_matched_by_tbl.get(st.sql_name),
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
        )
        active_names.append(st.sql_name)
        active_cols.append((st.sql_name, tuple(c.name for c in full_cols if c.name != "_row")))
    for st in raw_gtfs_tables:
        active_names.append(st.sql_name)
        active_cols.append((st.sql_name, tuple(c.name for c in st.meta.columns if c.name != "_row")))
    return tuple(active_names), tuple(active_cols)


def _format_table_full(
    st: SessionTable,
    session: SqlSession,
    sample_rows: int,
    *,
    question: str,
    include_distinct: bool = True,
    prune_cols: bool = False,
    distinct_max_rows: int = _DISTINCT_MAX_ROWS,
    distinct_sample_rows: int = _DISTINCT_SAMPLE_ROWS,
    distinct_max_values: int = _DISTINCT_MAX_VALUES,
    distinct_max_cols: int = _DISTINCT_MAX_COLS,
    distinct_max_val_chars: int = _DISTINCT_MAX_VAL_CHARS,
    cell_max_chars: int = _CELL_MAX_CHARS,
    sample_max_cols: int = _SAMPLE_MAX_COLS,
    wide_table_cols: int = _WIDE_TABLE_COLS,
    schema_max_full_cols: int = _MAX_FULL_COLS,
    bm25_k1: float = 1.2,
    bm25_b: float = 0.75,
    matched_values: str = "",
    must_keep_cols: set[str] | None = None,
    matched_col_samples: Mapping[str, tuple[str, ...]] | None = None,
    value_match_max_val_chars: int = 80,
    twin_note: str = "",
    long_note: str = "",
) -> str:
    meta = st.meta
    where = f", {meta.member_path or meta.sheet_name}" if (meta.member_path or meta.sheet_name) else ""
    parts = [f"Table {st.sql_name} [{st.source_alias}: {st.original_file}{where}] ({meta.row_count} rows)"]
    if meta.title:
        parts.append(f"  Title: {_fmt_cell(meta.title, 180)}")
    if meta.unit:
        parts.append(f"  Unit: {meta.unit}")
    if twin_note:
        parts.append(f"  Note: {twin_note}")
    if long_note:
        parts.append(f"  Note: {long_note}")

    full_cols, other_col_names = _select_full_columns(
        meta, question,
        prune_cols=prune_cols,
        wide_table_cols=wide_table_cols,
        schema_max_full_cols=schema_max_full_cols,
        must_keep_cols=must_keep_cols,
        matched_col_samples=matched_col_samples,
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
    )
    cols_str = ", ".join(_format_col(c, meta.unit) for c in full_cols)
    if prune_cols and other_col_names:
        cols_str += f", ... (+{len(other_col_names)} other cols; query _manifest)"
        parts.append(f"  Columns: {cols_str}")
    else:
        parts.append(f"  Columns: {cols_str}")
        if other_col_names:
            parts.append(f"  Other columns: {', '.join(other_col_names)}")
    # Package B (25.11.2026): dates written day-first or month-first compare as text only through their ISO column.
    iso_cols = [c.name for c in meta.columns if c.unit in ISO_DATE_UNITS]
    if iso_cols:
        parts.append(f"  Note: compare dates through {', '.join(iso_cols)} (YYYY-MM-DD)")

    emitted_distinct: set[str] = set()
    if include_distinct and matched_col_samples:
        val_lim = max(distinct_max_val_chars, value_match_max_val_chars)
        for cname, mvals in matched_col_samples.items():
            joined_m = ", ".join(_fmt_cell(v, val_lim) for v in mvals)
            parts.append(f"  Values of {cname}: {joined_m}")
            emitted_distinct.add(cname)

    can_distinct = (
        include_distinct
        and distinct_max_cols > 0
        and meta.row_count > 0
        and (distinct_sample_rows > 0 or meta.row_count <= distinct_max_rows)
    )
    hide_spatial_wkt = session.spatial_functions
    if can_distinct:
        s_rows = distinct_sample_rows if (distinct_sample_rows > 0 and meta.row_count > distinct_max_rows) else None
        eff_max_cols = min(distinct_max_cols, 2) if len(session.tables) > 25 else distinct_max_cols
        shown_distinct = 0
        for col in meta.columns:
            if (
                col.sql_type != "TEXT"
                or col.name == "_row"
                or (hide_spatial_wkt and col.name in ("geom", "geom_wkt"))
                or col.name in emitted_distinct
            ):
                continue
            vals = session.distinct_values(
                st.sql_name, col.name, max_values=distinct_max_values, sample_rows=s_rows,
            )
            if vals is not None and all(len(v) <= distinct_max_val_chars for v in vals):
                joined_v = ", ".join(_fmt_cell(v, distinct_max_val_chars) for v in vals)
                if s_rows is not None and meta.row_count > s_rows:
                    parts.append(
                        f"  Sampled values of {col.name} (first {s_rows} of {meta.row_count} rows, incomplete): {joined_v}"
                    )
                else:
                    parts.append(f"  Values of {col.name}: {joined_v}")
                shown_distinct += 1
                if shown_distinct >= eff_max_cols:
                    break
    if matched_values:
        parts.append(f"  Candidate filter values: {matched_values}")
    if sample_rows > 0 and meta.row_count > 0:
        rows = session.sample_rows(st.sql_name, sample_rows)
        col_names = [c.name for c in meta.columns]
        hide_sample_bbox = len(meta.columns) > 8
        sample_cols_src = full_cols if prune_cols else meta.columns
        keep_names = {
            c.name for c in sample_cols_src
            if not (
                hide_sample_bbox
                and (c.name.startswith("bbox_") or (hide_spatial_wkt and c.name in ("geom", "geom_wkt")))
            )
        }
        for row in rows:
            named_pairs = [
                (name, f"{name}={_fmt_cell(val, cell_max_chars)}")
                for name, val in zip(col_names, row)
                if val is not None and name in keep_names
            ]
            pairs = [p for _, p in named_pairs]
            if len(pairs) > sample_max_cols:
                omitted = len(pairs) - sample_max_cols
                head_n = max(1, sample_max_cols - 4)
                kept_mid = (
                    [p for name, p in named_pairs[head_n:-4] if name in emitted_distinct]
                    if emitted_distinct else []
                )
                pairs = [*pairs[:head_n], *kept_mid, f"... (+{max(1, omitted - len(kept_mid))} more cols)", *pairs[-4:]]
            parts.append(f"  Sample: {' | '.join(pairs)}")
    return "\n".join(parts)


def _format_table_compact(
    st: SessionTable, *, max_cols: int = _COMPACT_MAX_COLS, title_chars: int = _COMPACT_TITLE_CHARS,
    twin_note: str = "",
) -> str:
    meta = st.meta
    title = f" — {_fmt_cell(meta.title, title_chars)}" if (meta.title and title_chars > 0) else ""
    note = f" — {twin_note}" if twin_note else ""
    unit = f" [{meta.unit}]" if meta.unit else ""
    cols_preview_list = [c.name for c in meta.columns if c.name != "_row"]
    col_part = ""
    if max_cols > 0 and cols_preview_list:
        shown_c = cols_preview_list[:max_cols]
        more_c = f", +{len(cols_preview_list) - max_cols} more" if len(cols_preview_list) > max_cols else ""
        col_part = f" [{', '.join(shown_c)}{more_c}]"
    return f"- {st.sql_name} ({meta.row_count} rows){unit}{col_part}{title}{note}"


def _format_helper_views(
    session: SqlSession, views: Sequence[tuple[str, tuple[str, ...], str]] | None = None,
) -> str:
    eff_views = session.helper_views if views is None else views
    if not eff_views:
        return ""
    lines = ["Helper views:"]
    for v_name, v_cols, v_desc in eff_views:
        lines.append(f"- {v_name}({', '.join(v_cols)}) — {v_desc}")
    return "\n".join(lines)


_GTFS_TRIPS_VIEW = "gtfs_trips"
_GTFS_ACTIVE_VIEW = "gtfs_active_services"
_GTFS_JOIN_RULE = (
    "  Rule: trips on a date = {trips} JOIN {active} USING (service_id) "
    "WHERE iso_date = 'YYYY-MM-DD' (or service_date = YYYYMMDD)."
)


def _gtfs_join_rules(view_names: Sequence[str]) -> list[str]:
    """The date rule of each feed with both views, by their real (prefixed) names (round 019b, 25.11.2026)."""
    names = set(view_names)
    return [
        _GTFS_JOIN_RULE.format(trips=name, active=active)
        for name in view_names
        if name.endswith(_GTFS_TRIPS_VIEW)
        and (active := f"{name[:-len(_GTFS_TRIPS_VIEW)]}{_GTFS_ACTIVE_VIEW}") in names
    ]


def _format_helper_views_full(
    session: SqlSession,
    *,
    sample_rows: int,
    cell_max_chars: int = _CELL_MAX_CHARS,
    views: Sequence[tuple[str, tuple[str, ...], str]] | None = None,
) -> str:
    eff_views = session.helper_views if views is None else views
    lines = ["Helper views:"]
    v_lim = min(max(0, sample_rows), 2)
    for v_name, v_cols, v_desc in eff_views:
        lines.append(f"- {v_name}({', '.join(v_cols)}) — {v_desc}")
        if v_lim > 0:
            for row in session.sample_rows(v_name, v_lim):
                pairs = [
                    f"{col}={_fmt_cell(val, cell_max_chars)}"
                    for col, val in zip(v_cols, row)
                    if val is not None
                ]
                lines.append(f"    Sample: {' | '.join(pairs)}")
    lines.extend(_gtfs_join_rules([v_name for v_name, _, _ in eff_views]))
    return "\n".join(lines)


def _helper_view_candidates(
    session: SqlSession,
    *,
    sample_rows: int,
    cell_max_chars: int = _CELL_MAX_CHARS,
    views: Sequence[tuple[str, tuple[str, ...], str]] | None = None,
) -> list[str]:
    max_s = min(max(0, sample_rows), 2)
    raw_cands = [
        _format_helper_views_full(session, sample_rows=s_cnt, cell_max_chars=cell_max_chars, views=views)
        for s_cnt in dict.fromkeys((max_s, 1 if max_s >= 1 else 0, 0))
    ]
    raw_cands.append(_format_helper_views(session, views=views))
    return list(dict.fromkeys(raw_cands))


def _rank_tables(
    tables: Sequence[SessionTable],
    question: str,
    session: SqlSession | None = None,
    *,
    distinct_max_rows: int = _DISTINCT_MAX_ROWS,
    distinct_sample_rows: int = _DISTINCT_SAMPLE_ROWS,
    distinct_max_values: int = _DISTINCT_MAX_VALUES,
    distinct_max_val_chars: int = _DISTINCT_MAX_VAL_CHARS,
    distinct_max_cols: int = _DISTINCT_MAX_COLS,
    idf_smooth: float = _RANK_IDF_SMOOTH,
    head_weight: float = _RANK_HEAD_WEIGHT,
    extra_weight: float = _RANK_EXTRA_WEIGHT,
    meta_penalty: float = _RANK_META_PENALTY,
    companion_texts: Mapping[str, tuple[str, Sequence[str]]] | None = None,
    retrieval_hits: Sequence[Hit] | None = None,
    linking_cfg: LinkingConfig | None = None,
) -> list[SessionTable]:
    """Ranks tables via `sql/linking.py` BM25F + companion cross-refs + retrieval hits + twin disambiguation."""
    _ = idf_smooth
    cfg = linking_cfg or LinkingConfig(
        head_weight=head_weight,
        col_weight=max(extra_weight * 2.4, 0.0),
        val_weight=max(extra_weight * 1.6, 0.0),
        meta_penalty=meta_penalty,
        distinct_max_rows=distinct_max_rows,
        distinct_sample_rows=distinct_sample_rows,
        distinct_max_values=distinct_max_values,
        distinct_max_val_chars=distinct_max_val_chars,
        distinct_max_cols=distinct_max_cols,
    )
    return list(rank_and_link_tables(
        tables, question, session, companion_texts=companion_texts, retrieval_hits=retrieval_hits, cfg=cfg,
    ).ranked)


def render_schema(
    session: SqlSession,
    question: str,
    packing: PackingSettings,
    *,
    max_tokens: int,
    sample_rows: int,
    distinct_max_rows: int = _DISTINCT_MAX_ROWS,
    distinct_sample_rows: int = _DISTINCT_SAMPLE_ROWS,
    distinct_max_values: int = _DISTINCT_MAX_VALUES,
    distinct_max_cols: int = _DISTINCT_MAX_COLS,
    distinct_max_val_chars: int = _DISTINCT_MAX_VAL_CHARS,
    cell_max_chars: int = _CELL_MAX_CHARS,
    sample_max_cols: int = _SAMPLE_MAX_COLS,
    compact_max_cols: int = _COMPACT_MAX_COLS,
    compact_title_chars: int = _COMPACT_TITLE_CHARS,
    wide_table_cols: int = _WIDE_TABLE_COLS,
    schema_max_full_tables: int = _MAX_FULL_TABLES,
    schema_max_full_cols: int = _MAX_FULL_COLS,
    schema_max_tables_per_source: int = _MAX_TABLES_PER_SOURCE,
    wide_keep_head_cols: int = _WIDE_HEAD_COLS,
    wide_keep_tail_cols: int = _WIDE_TAIL_COLS,
    wide_keep_text_cols: int = _WIDE_TEXT_COLS,
    rank_idf_smooth: float = _RANK_IDF_SMOOTH,
    rank_head_weight: float = _RANK_HEAD_WEIGHT,
    rank_extra_weight: float = _RANK_EXTRA_WEIGHT,
    rank_meta_penalty: float = _RANK_META_PENALTY,
    schema_full_budget_share: float = DEFAULT_FULL_BUDGET_SHARE,
    companion_texts: Mapping[str, tuple[str, Sequence[str]]] | None = None,
    retrieval_hits: Sequence[Hit] | None = None,
    linking_cfg: LinkingConfig | None = None,
    source_boost: Mapping[str, float] | None = None,
    compact_source_ids: frozenset[str] = frozenset(),
    gtfs_views_first: bool = True,
) -> RenderedSchema:
    """Renders ranked top-k full schemas (top columns full + rest by name) and compact directory within `max_tokens`.
    The tables of `source_boost` are raised in the ranking; those of `compact_source_ids` are listed by name only
    under "Other tables", unless that would leave no table in full (package A, 25.11.2026). The GTFS helper views
    come first only while some raw GTFS table is not listed by name only."""
    _ = (wide_keep_head_cols, wide_keep_tail_cols, wide_keep_text_cols, rank_idf_smooth)
    tables = session.tables
    if not tables:
        return RenderedSchema("(none)", 1, 0, 0)
    name_only = {st.sql_name for st in tables if st.source_id in compact_source_ids}
    if len(name_only) == len(tables):
        name_only = set()

    cfg = linking_cfg or LinkingConfig(
        head_weight=rank_head_weight,
        col_weight=max(rank_extra_weight * 2.4, 0.0),
        val_weight=max(rank_extra_weight * 1.6, 0.0),
        meta_penalty=rank_meta_penalty,
        distinct_max_rows=distinct_max_rows,
        distinct_sample_rows=distinct_sample_rows,
        distinct_max_values=distinct_max_values,
        distinct_max_val_chars=distinct_max_val_chars,
        distinct_max_cols=distinct_max_cols,
    )
    raw_all = session.gtfs_raw_tables
    has_gtfs_views = any(
        v[0].endswith(("gtfs_trips", "gtfs_active_services", "gtfs_trip_stops"))
        for v in session.helper_views
    )
    use_views_first = (
        gtfs_views_first and has_gtfs_views and not (raw_all and raw_all <= name_only)
    )
    raw_gtfs_names = session.gtfs_raw_tables if use_views_first else frozenset()

    if len(tables) > 1:
        plan = rank_and_link_tables(
            tables, question, session, companion_texts=companion_texts, retrieval_hits=retrieval_hits, cfg=cfg,
            source_boost=source_boost,
        )
        non_raw_plan = [st for st in plan.ranked if st.sql_name not in raw_gtfs_names]
        raw_gtfs_ranked = [st for st in plan.ranked if st.sql_name in raw_gtfs_names]
        eff_cap = (
            len(non_raw_plan)
            if schema_max_full_tables <= 0
            else min(len(non_raw_plan), schema_max_full_tables)
        )
        full_ranked = _order_with_tied_twins(
            non_raw_plan, plan.tied_twins, eff_cap, tied_twin_groups=plan.tied_twin_groups,
            scores=plan.scores, max_per_source=schema_max_tables_per_source,
        )
        ranked = [*full_ranked, *raw_gtfs_ranked]
        twin_notes = plan.twin_notes
        value_matched_by_tbl = plan.value_matched_cols
        best_by_src: dict[str, float] = {}
        for st in tables:
            sc = plan.scores.get(st.sql_name, 0.0)
            if sc > best_by_src.get(st.source_id, -1.0):
                best_by_src[st.source_id] = sc
        max_sc = max(best_by_src.values(), default=0.0)
        top_source_ids = (
            frozenset(sid for sid, sc in best_by_src.items() if sc >= 0.5 * max_sc)
            if max_sc > 0.0 else frozenset(best_by_src)
        )
    else:
        full_ranked = [t for t in tables if t.sql_name not in raw_gtfs_names]
        raw_gtfs_ranked = [t for t in tables if t.sql_name in raw_gtfs_names]
        eff_cap = len(full_ranked)
        ranked = list(tables)
        twin_notes = {}
        _, vm0 = match_table_column_values(tables[0], question, session, cfg)
        value_matched_by_tbl = {tables[0].sql_name: vm0} if vm0 else {}
        top_source_ids = frozenset({tables[0].source_id})

    per_table_links, join_note = session.link_values_by_table(ranked, question)
    by_sql_name = {t.sql_name: t for t in tables}
    dropped_wide_views: set[str] = set()
    long_map: dict[str, LongTableInfo] = {}
    for sql_name, info in session.long_tables.items():
        st_w = by_sql_name.get(sql_name)
        if info.wide_view_name and (
            st_w is None
            or not wide_view_fits_schema_budget(
                st_w, info, tables, packing, max_tokens, full_budget_share=schema_full_budget_share,
            )
        ):
            dropped_wide_views.add(info.wide_view_name)
            long_map[sql_name] = replace(info, wide_view_name="", wide_view_cols=(), wide_col_map=())
        else:
            long_map[sql_name] = info

    eff_helper_views = tuple(v for v in session.helper_views if v[0] not in dropped_wide_views)
    helper_cands = (
        _helper_view_candidates(session, sample_rows=sample_rows, cell_max_chars=cell_max_chars, views=eff_helper_views)
        if use_views_first else []
    )
    helper_note = "" if use_views_first else _format_helper_views(session, views=eff_helper_views)
    spatial_note = SPATIAL_SCHEMA_NOTE if (session.spatial_functions and has_spatial_columns(tables)) else ""
    extra_notes = [s for s in (helper_note, join_note, spatial_note) if s]

    fmt_kw = dict(
        question=question, distinct_max_rows=distinct_max_rows, distinct_sample_rows=distinct_sample_rows,
        distinct_max_values=distinct_max_values, distinct_max_cols=distinct_max_cols,
        distinct_max_val_chars=distinct_max_val_chars, cell_max_chars=cell_max_chars,
        sample_max_cols=sample_max_cols, wide_table_cols=wide_table_cols,
        schema_max_full_cols=schema_max_full_cols, bm25_k1=cfg.bm25_k1, bm25_b=cfg.bm25_b,
        value_match_max_val_chars=cfg.value_match_max_val_chars,
    )

    long_notes = {
        sql_name: format_long_table_note(info, question)
        for sql_name, info in long_map.items()
    }
    compact_notes = {
        st.sql_name: "; ".join(
            s for s in (
                twin_notes.get(st.sql_name, ""),
                format_long_table_compact_note(long_map[st.sql_name]) if st.sql_name in long_map else "",
            )
            if s
        )
        for st in tables
    }

    if len(full_ranked) <= eff_cap and not name_only:
        raw_compact_cands: list[tuple[str, ...]] = [()]
        if raw_gtfs_ranked:
            full_rc = "Other tables:\n" + "\n".join(
                _format_table_compact(
                    st, max_cols=compact_max_cols, title_chars=compact_title_chars,
                    twin_note=compact_notes.get(st.sql_name, ""),
                )
                for st in raw_gtfs_ranked
            )
            short_rc = "Other tables:\n" + "\n".join(
                _format_table_compact(st, max_cols=0, title_chars=0) for st in raw_gtfs_ranked
            )
            raw_compact_cands = [(c,) for c in dict.fromkeys((full_rc, short_rc))]

        for samples, dist, prune in (
            (sample_rows, True, False), (1, True, False), (1, False, False),
            (0, False, False), (1, True, True), (1, False, True), (0, False, True),
        ):
            blocks = [
                _format_table_full(
                    st, session, samples, include_distinct=dist, prune_cols=prune,
                    matched_values=per_table_links.get(st.sql_name, "") if dist else "",
                    must_keep_cols=_must_keep_cols(
                        st.sql_name, per_table_links.get(st.sql_name, ""), join_note, long_map.get(st.sql_name),
                    ),
                    matched_col_samples=value_matched_by_tbl.get(st.sql_name),
                    twin_note=twin_notes.get(st.sql_name, ""),
                    long_note=long_notes.get(st.sql_name, ""),
                    **fmt_kw,
                )
                for st in full_ranked
            ]
            if use_views_first:
                step_hcands = _helper_view_candidates(
                    session, sample_rows=min(samples, sample_rows), cell_max_chars=cell_max_chars, views=eff_helper_views,
                )
                if prune:
                    short_h = [
                        v[0] if v[0].endswith(("gtfs_trips", "gtfs_active_services", "gtfs_trip_stops"))
                        else f"{v[0]} ({v[2]})"
                        for v in eff_helper_views
                    ]
                    step_hcands.append(f"Helper views: {', '.join(short_h)}")
                rc_opts = raw_compact_cands if (samples == 0 or prune) else raw_compact_cands[:1]
                j_tup = tuple(s for s in (join_note, spatial_note) if s) if not prune else ()
                for h_cand in step_hcands:
                    for rc_tup in rc_opts:
                        with_views = "\n\n".join([h_cand, *blocks, *j_tup, *rc_tup])
                        tok_v = estimate_tokens(with_views, packing)
                        if tok_v <= max_tokens:
                            act_sel = _active_schema_selection(
                                full_ranked, raw_gtfs_ranked, question=question,
                                per_table_links=per_table_links, join_note=join_note, long_map=long_map,
                                value_matched_by_tbl=value_matched_by_tbl,
                                prune_by_tbl={st.sql_name: prune for st in full_ranked},
                                wide_table_cols=wide_table_cols, schema_max_full_cols=schema_max_full_cols,
                                bm25_k1=cfg.bm25_k1, bm25_b=cfg.bm25_b,
                            )
                            return RenderedSchema(with_views, tok_v, 0, len(full_ranked), top_source_ids, *act_sel)
                continue
            if extra_notes:
                with_extra = "\n\n".join([*blocks, *extra_notes])
                tok_with = estimate_tokens(with_extra, packing)
                if tok_with <= max_tokens:
                    act_sel = _active_schema_selection(
                        full_ranked, raw_gtfs_ranked, question=question,
                        per_table_links=per_table_links, join_note=join_note, long_map=long_map,
                        value_matched_by_tbl=value_matched_by_tbl,
                        prune_by_tbl={st.sql_name: prune for st in full_ranked},
                        wide_table_cols=wide_table_cols, schema_max_full_cols=schema_max_full_cols,
                        bm25_k1=cfg.bm25_k1, bm25_b=cfg.bm25_b,
                    )
                    return RenderedSchema(with_extra, tok_with, 0, len(full_ranked), top_source_ids, *act_sel)
            text = "\n\n".join(blocks)
            tokens = estimate_tokens(text, packing)
            if tokens <= max_tokens and (not extra_notes or prune):
                act_sel = _active_schema_selection(
                    full_ranked, raw_gtfs_ranked, question=question,
                    per_table_links=per_table_links, join_note=join_note, long_map=long_map,
                    value_matched_by_tbl=value_matched_by_tbl,
                    prune_by_tbl={st.sql_name: prune for st in full_ranked},
                    wide_table_cols=wide_table_cols, schema_max_full_cols=schema_max_full_cols,
                    bm25_k1=cfg.bm25_k1, bm25_b=cfg.bm25_b,
                )
                return RenderedSchema(text, tokens, 0, len(full_ranked), top_source_ids, *act_sel)

    header = (
        f"Note: {len(tables)} tables exist; query `SELECT table_name, title, unit, columns FROM _manifest` "
        f"to inspect any table not expanded below."
    )
    chosen_full: list[str] = []
    compact_rest: list[str] = []
    used = estimate_tokens(header, packing)
    placed_helper = ""
    if use_views_first:
        for h_cand in helper_cands:
            htok = estimate_tokens(h_cand, packing) + 4
            if used + htok <= max_tokens:
                placed_helper = h_cand
                used += htok
                break
        full_budget = used + int(max(0, max_tokens - used) * schema_full_budget_share)
    else:
        full_budget = max(int(max_tokens * schema_full_budget_share), used)

    chosen_names: set[str] = set()
    chosen_st: list[SessionTable] = []
    pruned_by_tbl: dict[str, bool] = {}
    for st in full_ranked:
        if len(chosen_full) >= eff_cap:
            break
        if st.sql_name in name_only:
            continue
        mv = per_table_links.get(st.sql_name, "")
        mk = _must_keep_cols(st.sql_name, mv, join_note, long_map.get(st.sql_name))
        tn = twin_notes.get(st.sql_name, "")
        ln = long_notes.get(st.sql_name, "")
        mcs = value_matched_by_tbl.get(st.sql_name)
        did_prune = False
        full_block = _format_table_full(
            st, session, 1, include_distinct=True, prune_cols=False,
            matched_values=mv, must_keep_cols=mk, matched_col_samples=mcs, twin_note=tn, long_note=ln, **fmt_kw,
        )
        block_tok = estimate_tokens(full_block, packing) + 4
        if used + block_tok > full_budget and len(st.meta.columns) > wide_table_cols:
            did_prune = True
            full_block = _format_table_full(
                st, session, 1, include_distinct=True, prune_cols=True,
                matched_values=mv, must_keep_cols=mk, matched_col_samples=mcs, twin_note=tn, long_note=ln, **fmt_kw,
            )
            block_tok = estimate_tokens(full_block, packing) + 4
        if used + block_tok <= full_budget:
            chosen_full.append(full_block)
            chosen_names.add(st.sql_name)
            chosen_st.append(st)
            pruned_by_tbl[st.sql_name] = did_prune
            used += block_tok

    remaining = [st for st in full_ranked if st.sql_name not in chosen_names] + list(raw_gtfs_ranked)
    meta_first = sorted(remaining, key=lambda st: 0 if st.meta.original_name.lower() in ("notes", "markers") else 1)
    name_lines = [
        _format_table_compact(st, max_cols=0, title_chars=0)
        for st in meta_first
    ]
    name_toks = [estimate_tokens(ln, packing) + 1 for ln in name_lines]
    min_other_toks = (sum(name_toks) + 5) if meta_first else 0

    has_wide_helper = any(
        not v[0].endswith(("gtfs_trips", "gtfs_active_services", "gtfs_trip_stops"))
        for v in eff_helper_views
    )
    kept_extras: list[str] = []
    for enote in extra_notes:
        etok = estimate_tokens(enote, packing) + 4
        reserve = min_other_toks if (enote == spatial_note or (enote == helper_note and has_wide_helper)) else 0
        if used + etok + reserve <= max_tokens:
            used += etok
            kept_extras.append(enote)
    rem_name_after = [0] * (len(meta_first) + 1)
    for idx in range(len(meta_first) - 1, -1, -1):
        rem_name_after[idx] = rem_name_after[idx + 1] + name_toks[idx]
    for idx, st in enumerate(meta_first):
        tn_c = compact_notes.get(st.sql_name, "")
        cands = [
            _format_table_compact(st, max_cols=compact_max_cols, title_chars=compact_title_chars, twin_note=tn_c),
        ]
        if tn_c:
            cands.append(_format_table_compact(st, max_cols=compact_max_cols, title_chars=compact_title_chars))
        cands.append(_format_table_compact(st, max_cols=0, title_chars=compact_title_chars, twin_note=tn_c))
        placed = False
        for cand in ([] if st.sql_name in name_only else cands):
            ctok = estimate_tokens(cand, packing) + 1
            if used + ctok + rem_name_after[idx + 1] <= max_tokens:
                compact_rest.append(cand)
                used += ctok
                placed = True
                break
        if not placed and used + name_toks[idx] <= max_tokens:
            compact_rest.append(name_lines[idx])
            used += name_toks[idx]

    sections = [header]
    if placed_helper:
        sections.append(placed_helper)
    if chosen_full:
        sections.append("\n\n".join(chosen_full))
    sections.extend(kept_extras)
    if compact_rest:
        sections.append("Other tables:\n" + "\n".join(compact_rest))
    text = "\n\n".join(sections)
    cut = len(full_ranked) - len(chosen_full)
    act_sel = _active_schema_selection(
        chosen_st, raw_gtfs_ranked, question=question,
        per_table_links=per_table_links, join_note=join_note, long_map=long_map,
        value_matched_by_tbl=value_matched_by_tbl, prune_by_tbl=pruned_by_tbl,
        wide_table_cols=wide_table_cols, schema_max_full_cols=schema_max_full_cols,
        bm25_k1=cfg.bm25_k1, bm25_b=cfg.bm25_b,
    )
    return RenderedSchema(text, estimate_tokens(text, packing), max(cut, 1), len(chosen_full), top_source_ids, *act_sel)


def format_sql_result(
    result: SqlResult,
    *,
    cell_max_chars: int = _RESULT_CELL_MAX_CHARS,
    manifest_cell_max_chars: int = _MANIFEST_CELL_MAX_CHARS,
) -> str:
    """Formats one SQL execution result (or error message) compactly for the next model turn."""
    if not result.ok:
        return f"ERROR ({result.error_code}): {result.error_message}"
    if not result.rows:
        cols = ", ".join(result.columns)
        hint_part = f" Stored values — {result.empty_hint}." if result.empty_hint else ""
        return (
            f"OK (0 rows returned; columns: {cols}.{hint_part} "
            f"To confirm a zero count, run SELECT COUNT(*) ...; otherwise adjust WHERE using exact stored values.)"
        )
    col_limits = [
        manifest_cell_max_chars if col_name == "columns" else cell_max_chars
        for col_name in result.columns
    ]
    lines = [" | ".join(result.columns)]
    for row in result.rows:
        lines.append(" | ".join(_fmt_cell(v, lim) for v, lim in zip(row, col_limits)))
    if result.truncated:
        lines.append(f"... (truncated at {len(result.rows)} rows; add WHERE, GROUP BY, or LIMIT)")
    return "\n".join(lines)
