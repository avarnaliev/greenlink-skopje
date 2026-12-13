"""Deterministic pre-SQL data-shape notes and structured facts for Package D3 (decisions of 26.11.2026 & 27.11.2026).

Inspects active tables in a read-only `SqlSession` without calling any generative model and returns both:
1. Bounded factual `Data shape:` notes (`ShapeNotesResult.text`) within character, line, and token budgets.
2. JSON-serializable structured facts (`ShapeNotesResult.to_dict()`) for deterministic SQL synthesis in Package D4.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date as _dt_date
import functools
from importlib import resources
import math
from pathlib import Path
import re
import sqlite3
import tomllib
from typing import Protocol
from urllib.parse import unquote as _url_unquote

from genai_skopje.packing import PackingSettings, estimate_tokens, load_packing_settings
from genai_skopje.sql.engine import SessionTable, SqlSession
from genai_skopje.sql.linking import tokenize_linking
from genai_skopje.sql.shape import _GTFS_RAW_STEMS, _is_coord_col, _is_surrogate_counter, _table_stem
from genai_skopje.sql.store import ColumnMeta, _is_auto_index_key_col, _quote, sanitize_ident

_LEXICON_FILE = "shape_lexicon.toml"
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_THOUS_NUM_RE = re.compile(r"^[+-]?[1-9]\d{0,2}(?:[, \u00a0]\d{3})+(?:\.\d+)?$")
_BRACKET_MARKER_RE = re.compile(r"^(?:\[[^\]]{1,24}\]\s*)+$")
_NEG_SENTINELS: tuple[float, ...] = (-9999.0, -999.0, -99.0, -1.0)
_POS_SENTINELS: tuple[float, ...] = (99999.0, 9999.0)
_HMS_RE = re.compile(r"^(\d|\d{2}|[1-9]\d{2}):([0-5]\d):([0-5]\d)$")
_YYYYMMDD_STR_RE = re.compile(r"^((?:19|20|21)\d{2})(\d{2})(\d{2})$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ISO_TS_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})([T ])([0-2]\d):([0-5]\d)(?::([0-5]\d)(?:\.(\d+))?)?(Z|[+-][0-2]\d:?[0-5]\d)?$"
)
_SLASH_DATE_RE = re.compile(
    r"^(\d{1,2})/(\d{1,2})/(\d{4})(?: (\d{1,2}:[0-5]\d(?::[0-5]\d)?))?$"
)
_DOT_DATE_RE = re.compile(
    r"^(\d{1,2})\.(\d{1,2})\.(\d{4})(?: (\d{1,2}:[0-5]\d(?::[0-5]\d)?))?$"
)
_FISCAL_YEAR_RE = re.compile(r"^((?:19|20)\d{2})([/-])(\d{2}|(?:19|20)\d{2})$")
_PAREN_UNIT_RE = re.compile(r"\(([^()]{1,32})\)\s*$")
_TRAIL_PUNCT_RE = re.compile(r"\s*[,;*†‡]+\s*$")
_SRID_PREFIX_RE = re.compile(r"^SRID=(\d+);", re.IGNORECASE)
_CRS_PREFIX_RE = re.compile(r"^CRS=([^;]+);", re.IGNORECASE)
_WKT_TYPE_RE = re.compile(
    r"^(?:SRID=\d+;|CRS=[^;]+;)?\s*(?:MULTI)?(?:POINT|LINESTRING|POLYGON)|GEOMETRYCOLLECTION",
    re.IGNORECASE,
)
_WKT_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_CTX_CRS_TITLE_RE = re.compile(r"CRS from context:\s*([^\s·]+)")
_WIDE_YEAR_COL_RE = re.compile(r"^(?:(.+?)_)?((?:19|20)\d{2})$")


@dataclass(frozen=True)
class _ShapeLexicon:
    aux_original_names: frozenset[str]
    geom_skip_cols: frozenset[str]
    geom_name_cols: frozenset[str]
    key_extra_exact: frozenset[str]
    year_col_names: frozenset[str]
    parent_id_skip_exact: frozenset[str]
    parent_id_skip_suffixes: tuple[str, ...]
    parent_id_suffixes: tuple[str, ...]
    enum_code_names: frozenset[str]
    explicit_code_exact: frozenset[str]
    explicit_code_suffixes: tuple[str, ...]
    code_stem_suffixes: tuple[str, ...]
    int_code_suffixes: tuple[str, ...]
    label_col_exact: frozenset[str]
    label_col_suffixes: tuple[str, ...]
    non_additive_tokens: frozenset[str]
    additive_skip_exact: frozenset[str]
    total_col_tokens: frozenset[str]
    lexical_total_exact: frozenset[str]
    lexical_total_affix_re: re.Pattern[str]
    text_missing_markers: frozenset[str]
    num_with_suffix_re: re.Pattern[str]
    start_date_names: frozenset[str]
    start_date_suffixes: tuple[str, ...]
    end_date_names: frozenset[str]
    end_date_suffixes: tuple[str, ...]
    split_date_triples: tuple[tuple[str, str, str], ...]
    explicit_pct_tokens: frozenset[str]
    proportion_col_tokens: frozenset[str]
    year_annotation_tokens: frozenset[str]
    wide_year_skip_prefixes: frozenset[str]
    gtfs_view_suffixes: tuple[str, ...]
    gtfs_active_date_cols: tuple[str, ...]
    q_count_re: re.Pattern[str]
    q_share_re: re.Pattern[str]
    q_agg_re: re.Pattern[str]
    q_date_re: re.Pattern[str]
    q_active_re: re.Pattern[str]
    verified_exact_units: frozenset[str]
    verified_unit_words: frozenset[str]
    verified_scale_words: frozenset[str]
    verified_currency_tokens: frozenset[str]
    spatial_metric_units: dict[str, tuple[str, str]]
    gtfs_core_count_tables: tuple[str, ...]


@functools.lru_cache(maxsize=1)
def _lexicon() -> _ShapeLexicon:
    raw = tomllib.loads(resources.files(__package__).joinpath(_LEXICON_FILE).read_text(encoding="utf-8"))
    sfx_escaped = "|".join(re.escape(tok) for tok in sorted(raw["unit_suffix_tokens"], key=len, reverse=True))
    affix_pat = "|".join(f"(?:{p})" for p in raw["lexical_total_affix_parts"])
    return _ShapeLexicon(
        aux_original_names=frozenset(raw["aux_original_names"]),
        geom_skip_cols=frozenset(raw["geom_skip_cols"]),
        geom_name_cols=frozenset(raw["geom_name_cols"]),
        key_extra_exact=frozenset(raw["key_extra_exact"]),
        year_col_names=frozenset(raw["year_col_names"]),
        parent_id_skip_exact=frozenset(raw["parent_id_skip_exact"]),
        parent_id_skip_suffixes=tuple(raw["parent_id_skip_suffixes"]),
        parent_id_suffixes=tuple(raw["parent_id_suffixes"]),
        enum_code_names=frozenset(raw["enum_code_names"]),
        explicit_code_exact=frozenset(raw["explicit_code_exact"]),
        explicit_code_suffixes=tuple(raw["explicit_code_suffixes"]),
        code_stem_suffixes=tuple(raw["code_stem_suffixes"]),
        int_code_suffixes=tuple(raw["int_code_suffixes"]),
        label_col_exact=frozenset(raw["label_col_exact"]),
        label_col_suffixes=tuple(raw["label_col_suffixes"]),
        non_additive_tokens=frozenset(raw["non_additive_tokens"]),
        additive_skip_exact=frozenset(raw["additive_skip_exact"]),
        total_col_tokens=frozenset(raw["total_col_tokens"]),
        lexical_total_exact=frozenset(raw["lexical_total_exact"]),
        lexical_total_affix_re=re.compile(affix_pat, re.IGNORECASE),
        text_missing_markers=frozenset(raw["text_missing_markers"]),
        num_with_suffix_re=re.compile(
            rf"^[+-]?(?:0|[1-9]\d*)(?:[., ]\d+)*\s*([,;*†‡]+|[%‰]|(?:{sfx_escaped}))\s*$",
            re.IGNORECASE,
        ),
        start_date_names=frozenset(raw["start_date_names"]),
        start_date_suffixes=tuple(raw["start_date_suffixes"]),
        end_date_names=frozenset(raw["end_date_names"]),
        end_date_suffixes=tuple(raw["end_date_suffixes"]),
        split_date_triples=tuple((a, b, c) for a, b, c in raw["split_date_triples"]),
        explicit_pct_tokens=frozenset(raw["explicit_pct_tokens"]),
        proportion_col_tokens=frozenset(raw["proportion_col_tokens"]),
        year_annotation_tokens=frozenset(raw["year_annotation_tokens"]),
        wide_year_skip_prefixes=frozenset(raw["wide_year_skip_prefixes"]),
        gtfs_view_suffixes=tuple(raw["gtfs_view_suffixes"]),
        gtfs_active_date_cols=tuple(raw["gtfs_active_date_cols"]),
        q_count_re=re.compile("|".join(raw["q_count_parts"]), re.IGNORECASE),
        q_share_re=re.compile("|".join(raw["q_share_parts"]), re.IGNORECASE),
        q_agg_re=re.compile("|".join(raw["q_agg_parts"]), re.IGNORECASE),
        q_date_re=re.compile("|".join(raw["q_date_parts"]), re.IGNORECASE),
        q_active_re=re.compile("|".join(raw["q_active_parts"]), re.IGNORECASE),
        verified_exact_units=frozenset(raw["verified_exact_units"]),
        verified_unit_words=frozenset(raw["verified_unit_words"]),
        verified_scale_words=frozenset(raw["verified_scale_words"]),
        verified_currency_tokens=frozenset(raw["verified_currency_tokens"]),
        spatial_metric_units={k: (v[0], v[1]) for k, v in raw["spatial_metric_units"].items()},
        gtfs_core_count_tables=tuple(raw["gtfs"]["core_count_tables"]),
    )


class D1FilterLike(Protocol):
    target: str
    period: str
    condition: str


class D1PartLike(Protocol):
    op: str
    entity: str
    measure: str
    unit: str
    filters: Sequence[D1FilterLike]


class D1UnderstandingLike(Protocol):
    answer_type: str
    parts: Sequence[D1PartLike]


@dataclass(frozen=True)
class ShapeNotesConfig:
    max_chars: int = 1400
    max_lines: int = 16
    max_tokens: int = 400
    sample_rows: int = 2000
    max_tables: int = 6
    max_code_values: int = 12
    total_tol: float = 0.01
    vm_steps: int = 100000000
    total_vm_steps: int = 250000000
    max_queries: int = 64
    probe_rows: int = 25000
    total_max_group_rows: int = 200
    total_col_min_share: float = 0.95
    text_num_min_share: float = 0.70
    text_clean_min_share: float = 0.95
    active_null_min_share: float = 0.80
    m2o_max_distinct_share: float = 0.80


@dataclass(frozen=True)
class ManyToOneKey:
    column: str
    distinct_count: int
    verified: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "column": self.column,
            "distinct_count": self.distinct_count,
            "verified": self.verified,
        }


@dataclass(frozen=True)
class TotalRowFact:
    column: str
    values: tuple[str, ...]
    group_by: str = ""
    verified_sum: bool = False
    verified: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "column": self.column,
            "values": list(self.values),
            "group_by": self.group_by,
            "verified_sum": self.verified_sum,
            "verified": self.verified,
        }


@dataclass(frozen=True)
class TotalColumnFact:
    column: str
    components: tuple[str, ...]
    verified_sum: bool = False
    verified: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "column": self.column,
            "components": list(self.components),
            "verified_sum": self.verified_sum,
            "verified": self.verified,
        }


@dataclass(frozen=True)
class GtfsShapeFacts:
    calendar_table: str = ""
    calendar_dates_table: str = ""
    range_service_rows: int = 0
    single_day_service_rows: int = 0
    added_exception_rows: int = 0
    removed_exception_rows: int = 0
    active_services_view: str = ""
    active_services_date_col: str = ""
    trips_view: str = ""
    trips_has_route_short_name: bool = False
    direction_values: tuple[str, ...] = ()
    verified: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "calendar_table": self.calendar_table,
            "calendar_dates_table": self.calendar_dates_table,
            "range_service_rows": self.range_service_rows,
            "single_day_service_rows": self.single_day_service_rows,
            "added_exception_rows": self.added_exception_rows,
            "removed_exception_rows": self.removed_exception_rows,
            "active_services_view": self.active_services_view,
            "active_services_date_col": self.active_services_date_col,
            "trips_view": self.trips_view,
            "trips_has_route_short_name": self.trips_has_route_short_name,
            "direction_values": list(self.direction_values),
            "verified": self.verified,
        }


@dataclass(frozen=True)
class TableShapeFacts:
    table: str
    source_alias: str
    locator_kind: str
    row_count: int
    row_is: str = ""
    unique_key_cols: tuple[str, ...] = ()
    # "single" (one column), "alternative" (several columns, each unique alone) or "composite" (one key of several
    # columns together); "" without a key (read by D4, 29.11.2026).
    key_kind: str = ""
    many_to_one_keys: tuple[ManyToOneKey, ...] = ()
    block_values: tuple[str, ...] = ()
    layout: str = "regular"
    wide_year_groups: tuple[tuple[str, str, str, str], ...] = ()
    wide_view_name: str = ""
    helper_views: tuple[str, ...] = ()
    date_formats: tuple[dict[str, object], ...] = ()
    split_date_cols: tuple[tuple[str, ...], ...] = ()
    null_markers: tuple[dict[str, object], ...] = ()
    nullable_active_end_cols: tuple[dict[str, object], ...] = ()
    total_rows: tuple[TotalRowFact, ...] = ()
    total_columns: tuple[TotalColumnFact, ...] = ()
    units: tuple[dict[str, object], ...] = ()
    code_domains: tuple[dict[str, object], ...] = ()
    crs: str = ""
    bare_projected_geom_cols: tuple[str, ...] = ()
    verified: bool = False
    unique_keys_verified: bool = False
    blocks_verified: bool = False
    wide_years_verified: bool = False
    crs_verified: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "table": self.table,
            "source_alias": self.source_alias,
            "locator_kind": self.locator_kind,
            "row_count": self.row_count,
            "row_is": self.row_is,
            "unique_key_cols": list(self.unique_key_cols),
            "key_kind": self.key_kind,
            "many_to_one_keys": [k.to_dict() for k in self.many_to_one_keys],
            "block_values": list(self.block_values),
            "layout": self.layout,
            "wide_year_groups": [list(g) for g in self.wide_year_groups],
            "wide_view_name": self.wide_view_name,
            "helper_views": list(self.helper_views),
            "date_formats": [dict(d) for d in self.date_formats],
            "split_date_cols": [list(s) for s in self.split_date_cols],
            "null_markers": [dict(m) for m in self.null_markers],
            "nullable_active_end_cols": [dict(e) for e in self.nullable_active_end_cols],
            "total_rows": [r.to_dict() for r in self.total_rows],
            "total_columns": [c.to_dict() for c in self.total_columns],
            "units": [dict(u) for u in self.units],
            "code_domains": [dict(cd) for cd in self.code_domains],
            "crs": self.crs,
            "bare_projected_geom_cols": list(self.bare_projected_geom_cols),
            "verified": self.verified,
            "unique_keys_verified": self.unique_keys_verified,
            "blocks_verified": self.blocks_verified,
            "wide_years_verified": self.wide_years_verified,
            "crs_verified": self.crs_verified,
        }


@dataclass(frozen=True)
class ShapeNotesResult:
    text: str
    tokens: int
    truncated: bool
    gtfs: tuple[GtfsShapeFacts, ...]
    tables: tuple[TableShapeFacts, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "truncated": self.truncated,
            "gtfs": [g.to_dict() for g in self.gtfs],
            "tables": [t.to_dict() for t in self.tables],
        }


@dataclass(frozen=True)
class _NoteItem:
    priority: int
    line: str
    category: str = "general"
    table: str = ""
    columns: tuple[str, ...] = ()
    verified: bool = False


class _QueryBudget:
    def __init__(
        self,
        conn: sqlite3.Connection,
        vm_steps: int,
        max_queries: int,
        total_vm_steps: int = 250000000,
    ) -> None:
        self.conn = conn
        self.vm_steps = vm_steps
        self.max_queries = max_queries
        self.total_vm_steps = total_vm_steps
        self.used = 0
        self.vm_used = 0
        self.last_ok = False

    def fetch_all(
        self, sql: str, params: tuple[object, ...] = (), *, vm_cap: int | None = None,
    ) -> list[tuple[object, ...]]:
        self.last_ok = False
        rem_vm = self.total_vm_steps - self.vm_used
        if self.used >= self.max_queries or rem_vm <= 0:
            return []
        self.used += 1
        eff_vm = min(self.vm_steps, rem_vm) if vm_cap is None else min(self.vm_steps, rem_vm, vm_cap)
        chunk = min(1000, max(1, eff_vm))
        done = 0

        def _guard() -> int:
            nonlocal done
            done += chunk
            return 1 if done > eff_vm else 0

        self.conn.set_progress_handler(_guard, chunk)
        try:
            rows = self.conn.execute(sql, params).fetchall()
            self.last_ok = True
            return rows
        except sqlite3.Error:
            return []
        finally:
            self.vm_used += done

    def fetch_one(
        self,
        sql: str,
        params: tuple[object, ...] = (),
        *,
        default: tuple[object, ...] = (),
        vm_cap: int | None = None,
    ) -> tuple[object, ...]:
        rows = self.fetch_all(sql, params, vm_cap=vm_cap)
        return rows[0] if rows else default


@contextmanager
def _safe_conn(session: SqlSession) -> Iterator[sqlite3.Connection | None]:
    conn = session._conn
    if conn is None:
        yield None
        return
    saved_r = list(session._current_read)
    saved_c = set(session._current_read_cols)
    session._current_read.clear()
    session._current_read_cols.clear()
    try:
        yield conn
    finally:
        conn.set_progress_handler(None, 0)
        session._current_read = saved_r
        session._current_read_cols = saved_c


def _extract_binding_hints(
    d1_bindings: Sequence[object],
    *,
    d1: object | None = None,
    session: SqlSession | None = None,
) -> tuple[list[str], dict[str, set[str]]]:
    cols_by_tbl: dict[str, set[str]] = {}
    st_list = session.tables if session is not None else ()
    core_gtfs = _lexicon().gtfs_core_count_tables
    if d1 is not None:
        for part in getattr(d1, "parts", ()) or ():
            p_tbl = str(getattr(part, "table", "") or "").strip()
            if p_tbl:
                p_low = p_tbl.lower()
                matched = [
                    st.sql_name for st in st_list
                    if p_low in (st.sql_name.lower(), st.meta.original_name.lower(), st.meta.sheet_name.lower())
                ]
                for t_hit in (matched or [p_tbl]):
                    cols_by_tbl.setdefault(t_hit, set())
            if st_list and str(getattr(part, "op", "")).upper() == "COUNT":
                if any(_table_stem(st) == core_gtfs[0] for st in st_list):
                    for st in st_list:
                        if _table_stem(st) in core_gtfs:
                            cols_by_tbl.setdefault(st.sql_name, set())

    for item in d1_bindings:
        if isinstance(item, Mapping):
            raw_t = item.get("table") or item.get("sql_name") or ""
            raw_cs = [item.get("column", ""), *(item.get("columns") or ())]
        else:
            raw_t = getattr(item, "table", "") or getattr(item, "sql_name", "")
            raw_cs = [
                getattr(item, "column", "") or getattr(item, "value_col", "") or getattr(item, "entity_col", ""),
                *(getattr(item, "columns", ()) or ()),
            ]
            for rd in getattr(item, "readings", ()) or ():
                if rt := str(getattr(rd, "table", "") or "").strip():
                    cols_by_tbl.setdefault(rt, set()).update(
                        s for c_el in (getattr(rd, "column", ""), getattr(rd, "flag", ""))
                        if isinstance(c_el, str) and (s := c_el.strip())
                    )
            for vc in getattr(item, "values", ()) or ():
                if vt := str(getattr(vc, "table", "") or "").strip():
                    cols_by_tbl.setdefault(vt, set()).update(
                        s for c_el in (getattr(vc, "column", ""),)
                        if isinstance(c_el, str) and (s := c_el.strip())
                    )
        if t_name := str(raw_t).strip():
            cols_by_tbl.setdefault(t_name, set()).update(
                s for c_el in raw_cs if isinstance(c_el, str) and (s := c_el.strip())
            )
    return list(cols_by_tbl), cols_by_tbl


def resolve_d4_shape_targets(
    session: SqlSession,
    active_tables: Sequence[str] | None,
    max_tables: int,
    *,
    d1: D1UnderstandingLike | None = None,
    d1_bindings: Sequence[object] = (),
) -> tuple[tuple[str, ...], int, bool]:
    lex = _lexicon()
    by_name = {
        st.sql_name: st for st in session.tables
        if st.meta.original_name.lower() not in lex.aux_original_names
    }
    bound_tables, _ = _extract_binding_hints(d1_bindings, d1=d1, session=session)
    ref_valid = [t for t in bound_tables if t in by_name]
    eff_max = max(max_tables, len(ref_valid))
    req = (
        tuple(ref_valid)
        if ref_valid
        else tuple(st.sql_name for st in _select_target_tables(session, active_tables, max_tables))
    )
    needs_gtfs = any(_table_stem(by_name[t]) == lex.gtfs_core_count_tables[0] for t in ref_valid)
    return req, eff_max, needs_gtfs


def _select_target_tables(
    session: SqlSession,
    active_tables: Sequence[str] | None,
    max_tables: int,
    *,
    extra_tables: Sequence[str] = (),
) -> list[SessionTable]:
    if max_tables <= 0 or not session.tables:
        return []
    aux_names = _lexicon().aux_original_names
    by_name = {
        st.sql_name: st for st in session.tables
        if st.meta.original_name.lower() not in aux_names
    }
    if active_tables is None and not extra_tables:
        return list(by_name.values())[:max_tables]
    ordered_names = list(dict.fromkeys([
        *extra_tables,
        *(active_tables if active_tables is not None else by_name),
    ]))
    return [by_name[name] for name in ordered_names if name in by_name][:max_tables]


def _is_key_like_col(col_name: str, session: SqlSession) -> bool:
    lex = _lexicon()
    cn = col_name.lower()
    if _is_auto_index_key_col(cn, session.key_exact_names, session.key_suffixes, session.key_prefixes):
        return not cn.endswith("_sec")
    return cn in lex.key_extra_exact or cn.endswith(lex.parent_id_suffixes)


def _is_parent_id_col(col_name: str, session: SqlSession) -> bool:
    lex = _lexicon()
    cn = col_name.lower()
    if (
        cn in lex.parent_id_skip_exact
        or cn in lex.enum_code_names
        or cn.endswith(lex.parent_id_skip_suffixes)
    ):
        return False
    if _is_auto_index_key_col(cn, session.key_exact_names, session.key_suffixes, session.key_prefixes):
        return True
    return cn.endswith(lex.parent_id_suffixes)


def _norm_cell_key(val: object, sql_type: str) -> object | None:
    if val is None:
        return None
    if sql_type == "TEXT":
        s = str(val).strip()
        return s if s else None
    return val


def _verify_single_uniques_batched(
    qb: _QueryBudget, sql_name: str, cands: Sequence[tuple[int, ColumnMeta]],
) -> set[str]:
    if not cands:
        return set()
    qtbl = _quote(sql_name)
    verified_names: set[str] = set()
    for off in range(0, len(cands), 8):
        batch = cands[off:off + 8]
        exprs: list[str] = []
        for _, col in batch:
            qcol = _quote(col.name)
            null_cond = f"{qcol} IS NULL OR trim({qcol}) = ''" if col.sql_type == "TEXT" else f"{qcol} IS NULL"
            exprs.extend((
                f"EXISTS(SELECT 1 FROM {qtbl} WHERE {null_cond})",
                f"EXISTS(SELECT 1 FROM {qtbl} GROUP BY {qcol} HAVING COUNT(*) > 1)",
            ))
        row = qb.fetch_one(f"SELECT {', '.join(exprs)}")
        if not qb.last_ok or not row:
            break
        for pos, (_, col) in enumerate(batch):
            if row[pos * 2] == 0 and row[pos * 2 + 1] == 0:
                verified_names.add(col.name)
    return verified_names


def _verify_pair_unique_sql(
    qb: _QueryBudget, sql_name: str, c1: ColumnMeta, c2: ColumnMeta, row_count: int,
) -> bool:
    q1, q2 = _quote(c1.name), _quote(c2.name)
    qtbl = _quote(sql_name)
    n1 = f"{q1} IS NULL OR trim({q1}) = ''" if c1.sql_type == "TEXT" else f"{q1} IS NULL"
    n2 = f"{q2} IS NULL OR trim({q2}) = ''" if c2.sql_type == "TEXT" else f"{q2} IS NULL"
    cap = 5_000_000 if row_count > 100_000 else None
    r0, r1 = qb.fetch_one(
        f"SELECT EXISTS(SELECT 1 FROM {qtbl} WHERE {n1} OR {n2}), "
        f"EXISTS(SELECT 1 FROM {qtbl} GROUP BY {q1}, {q2} HAVING COUNT(*) > 1)",
        default=(1, 1),
        vm_cap=cap,
    )
    return qb.last_ok and r0 == 0 and r1 == 0


def _batched_nonnull_distinct(
    qb: _QueryBudget,
    st: SessionTable,
    col_idxs: Sequence[int],
    col_values: Sequence[Sequence[object]],
    is_complete: bool,
) -> dict[int, tuple[int, int]]:
    cols = st.meta.columns
    if not col_idxs:
        return {}
    if is_complete:
        return {
            idx: (
                len(normed := [k for v in col_values[idx] if (k := _norm_cell_key(v, cols[idx].sql_type)) is not None]),
                len(set(normed)),
            )
            for idx in col_idxs
        }
    qtbl = _quote(st.sql_name)
    chunk_sz = 8 if st.meta.row_count > 250_000 else 16
    out: dict[int, tuple[int, int]] = {}
    for off in range(0, len(col_idxs), chunk_sz):
        batch = col_idxs[off:off + chunk_sz]
        exprs: list[str] = []
        for idx in batch:
            col = cols[idx]
            qc = _quote(col.name)
            if col.sql_type == "TEXT":
                exprs.extend((
                    f"SUM(CASE WHEN {qc} IS NOT NULL AND trim({qc}) != '' THEN 1 ELSE 0 END)",
                    f"COUNT(DISTINCT CASE WHEN {qc} IS NOT NULL AND trim({qc}) != '' THEN trim({qc}) END)",
                ))
            else:
                exprs.extend((f"COUNT({qc})", f"COUNT(DISTINCT {qc})"))
        row = qb.fetch_one(f"SELECT {', '.join(exprs)} FROM {qtbl}")
        if not qb.last_ok or not row:
            break
        for pos, idx in enumerate(batch):
            out[idx] = (int(row[pos * 2] or 0), int(row[pos * 2 + 1] or 0))
    return out


def _batched_null_and_nonempty_counts(
    qb: _QueryBudget,
    st: SessionTable,
    col_idxs: Sequence[int],
    col_values: Sequence[Sequence[object]],
    is_complete: bool,
) -> dict[int, tuple[int, int]]:
    cols = st.meta.columns
    if is_complete:
        return {
            idx: (
                sum(1 for v in col_values[idx] if v is None),
                sum(1 for v in col_values[idx] if _norm_cell_key(v, cols[idx].sql_type) is not None),
            )
            for idx in col_idxs
        }
    qtbl = _quote(st.sql_name)
    exprs: list[str] = []
    for idx in col_idxs:
        qc = _quote(cols[idx].name)
        exprs.extend((
            f"SUM(CASE WHEN {qc} IS NULL THEN 1 ELSE 0 END)",
            f"SUM(CASE WHEN {qc} IS NOT NULL AND trim(CAST({qc} AS TEXT)) != '' THEN 1 ELSE 0 END)",
        ))
    row = qb.fetch_one(f"SELECT {', '.join(exprs)} FROM {qtbl}")
    if not qb.last_ok or not row:
        return {}
    return {
        idx: (int(row[pos * 2] or 0), int(row[pos * 2 + 1] or 0))
        for pos, idx in enumerate(col_idxs)
    }


def _sql_lit(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def _rows_lbl(n: int) -> str:
    return "1 row" if n == 1 else f"{n} rows"


def _is_numeric_or_marker_text(s: str, lex: _ShapeLexicon) -> bool:
    return (
        _parse_clean_num(s) is not None
        or _is_text_null_marker(s)
        or lex.num_with_suffix_re.fullmatch(s) is not None
    )


def _is_non_key_text_values(vals: Sequence[object], lex: _ShapeLexicon) -> bool:
    strs = [str(s) for s in vals if s is not None]
    return bool(strs) and (
        all(_is_numeric_or_marker_text(s, lex) for s in strs)
        or max(len(s) for s in strs) > 60
        or sum(1 for s in strs if len(s.split()) >= 5) * 2 >= len(strs)
    )


def _detect_grain_and_keys(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
    col_values: Sequence[Sequence[object]],
    is_complete: bool,
    *,
    m2o_max_distinct_share: float = 0.80,
) -> tuple[str, tuple[str, ...], tuple[ManyToOneKey, ...]]:
    lex = _lexicon()
    cols = st.meta.columns
    row_count = st.meta.row_count
    n_sample = len(col_values[0])

    surrogate_idxs = {i for i, c in enumerate(cols) if _is_surrogate_counter(c, col_values[i])}
    non_surrogate_cnt = len(cols) - len(surrogate_idxs)
    single_cands: list[tuple[int, ColumnMeta]] = []
    for i, c in enumerate(cols):
        cn = c.name.lower()
        is_key_name = _is_key_like_col(c.name, session)
        if (
            i in surrogate_idxs
            or cn in lex.geom_skip_cols
            or cn == "_block"
            or cn.startswith(("bbox_", "geom_"))
            or cn.endswith(("_sec", "_iso"))
            or _is_coord_col(cn)
            or c.sql_type not in ("TEXT", "INTEGER")
            or (c.sql_type == "INTEGER" and not is_key_name and cn not in lex.year_col_names)
            or ((row_count == 1 or non_surrogate_cnt <= 1) and not is_key_name)
            or (row_count <= 2 and st.meta.locator_kind.endswith("pdf_table") and not is_key_name)
            or (not is_key_name and len(cn) > 40 and cn.count("_") >= 5)
        ):
            continue
        sample_norm = [k for v in col_values[i] if (k := _norm_cell_key(v, c.sql_type)) is not None]
        if (
            len(sample_norm) != n_sample
            or len(set(sample_norm)) != n_sample
            or (c.sql_type == "TEXT" and not is_key_name and _is_non_key_text_values(sample_norm, lex))
        ):
            continue
        prio = 0 if is_key_name else 1
        single_cands.append((prio, c))

    verified_single = (
        {c.name for _, c in single_cands}
        if is_complete else _verify_single_uniques_batched(qb, st.sql_name, single_cands)
    )
    single_uniques = [(prio, c.name) for prio, c in single_cands if c.name in verified_single]

    unique_key_cols: tuple[str, ...] = ()
    key_kind = ""
    row_is = ""
    if single_uniques:
        has_explicit = any(p == 0 for p, _ in single_uniques)
        picked = [name for p, name in single_uniques if (p == 0 or not has_explicit)][:3]
        unique_key_cols = tuple(picked)
        key_kind = "single" if len(unique_key_cols) == 1 else "alternative"
        if len(unique_key_cols) == 1:
            uk0 = unique_key_cols[0]
            row_is = f"unique key `{uk0}`" if uk0.lower() == st.sql_name.lower() else f"1 row per {uk0}"
        else:
            row_is = f"1 row per record (unique {', '.join(unique_key_cols)})"
    else:
        raw_pair_cands: list[tuple[int, int]] = []
        for i, c in enumerate(cols if row_count >= 2 else ()):
            cn = c.name.lower()
            is_key_c = _is_key_like_col(c.name, session)
            if (
                i in surrogate_idxs
                or cn in lex.geom_skip_cols
                or cn == "_block"
                or cn.startswith(("bbox_", "geom_"))
                or cn.endswith(("_sec", "_iso"))
                or _is_coord_col(cn)
                or c.sql_type not in ("TEXT", "INTEGER")
                or (row_count <= 2 and st.meta.locator_kind.endswith("pdf_table") and not is_key_c)
                or (not is_key_c and len(cn) > 40 and cn.count("_") >= 5)
                or (
                    c.sql_type == "INTEGER"
                    and not is_key_c
                    and (bool(c.unit) or bool(set(cn.split("_")) & lex.total_col_tokens))
                )
            ):
                continue
            sample_norm = [_norm_cell_key(v, c.sql_type) for v in col_values[i]]
            if all(k is not None for k in sample_norm) and not (
                c.sql_type == "TEXT"
                and not is_key_c
                and cn not in lex.year_col_names
                and _is_non_key_text_values(sample_norm, lex)
            ):
                cand_prio = 0 if (is_key_c or cn.endswith("_sequence") or cn in lex.year_col_names) else 1
                raw_pair_cands.append((cand_prio, i))
        raw_pair_cands.sort()
        pair_cands = [idx for _, idx in raw_pair_cands[:6]]
        for pos, i1 in enumerate(pair_cands):
            c1 = cols[i1]
            v1 = [_norm_cell_key(v, c1.sql_type) for v in col_values[i1]]
            for i2 in pair_cands[pos + 1:]:
                c2 = cols[i2]
                has_dim = (
                    c1.sql_type == "TEXT"
                    or c2.sql_type == "TEXT"
                    or _is_key_like_col(c1.name, session)
                    or _is_key_like_col(c2.name, session)
                    or c1.name.lower() in lex.year_col_names
                    or c2.name.lower() in lex.year_col_names
                )
                v2 = [_norm_cell_key(v, c2.sql_type) for v in col_values[i2]]
                if (
                    not has_dim
                    or len(set(zip(v1, v2))) != n_sample
                    or (
                        not is_complete
                        and not _verify_pair_unique_sql(qb, st.sql_name, c1, c2, row_count)
                    )
                ):
                    continue
                lo_c, hi_c = (c1.name, c2.name) if i1 < i2 else (c2.name, c1.name)
                unique_key_cols = (lo_c, hi_c)
                key_kind = "composite"
                row_is = f"1 row per ({lo_c}, {hi_c})"
                break
            if unique_key_cols:
                break

    many_to_one: list[ManyToOneKey] = []
    if unique_key_cols and row_count >= 3:
        uk_set = set(unique_key_cols)
        m2o_idxs = [
            i for i, c in enumerate(cols)
            if i not in surrogate_idxs
            and c.name not in uk_set
            and c.sql_type in ("TEXT", "INTEGER")
            and _is_parent_id_col(c.name, session)
            and not _is_coord_col(c.name.lower())
        ]
        dist_map = _batched_nonnull_distinct(qb, st, m2o_idxs, col_values, is_complete)
        for i in m2o_idxs:
            if i in dist_map:
                nn, dist = dist_map[i]
                if nn * 2 >= row_count and 1 < dist < nn and dist <= row_count * m2o_max_distinct_share + 1e-9:
                    many_to_one.append(ManyToOneKey(cols[i].name, dist, verified=True))

    return row_is, unique_key_cols, key_kind, tuple(many_to_one)


def _detect_block_values(
    qb: _QueryBudget,
    st: SessionTable,
    col_values: Sequence[Sequence[object]],
    is_complete: bool,
) -> tuple[tuple[str, ...], bool]:
    b_idx = next((i for i, c in enumerate(st.meta.columns) if c.name == "_block"), None)
    if b_idx is None:
        return (), False
    if is_complete:
        vals = list(dict.fromkeys(s for v in col_values[b_idx] if v is not None and (s := str(v).strip())))
        return (tuple(vals), True) if len(vals) >= 2 else ((), False)
    db_rows = qb.fetch_all(
        f"SELECT trim(_block) FROM {_quote(st.sql_name)} WHERE _block IS NOT NULL AND trim(_block) != '' "
        f"GROUP BY trim(_block) ORDER BY MIN(_row) LIMIT 201",
    )
    if not qb.last_ok:
        return (), False
    vals = [str(r[0]) for r in db_rows if r[0] is not None and str(r[0]).strip()]
    return (tuple(vals), True) if 2 <= len(vals) <= 200 else ((), False)


def _is_additive_measure_col(col: ColumnMeta, session: SqlSession) -> bool:
    lex = _lexicon()
    cn = col.name.lower()
    if col.sql_type not in ("INTEGER", "REAL"):
        return False
    if (
        cn in lex.additive_skip_exact
        or cn.startswith(("bbox_", "geom_"))
        or cn.endswith(("_sec", "_iso", "_date", "date", "_valid_from", "_valid_to"))
        or _is_coord_col(cn)
        or _is_auto_index_key_col(cn, session.key_exact_names, session.key_suffixes, session.key_prefixes)
    ):
        return False
    if col.unit.strip() == "%":
        return False
    toks = set(cn.split("_"))
    return not bool(toks & lex.non_additive_tokens)


def _is_lexical_total_label(label: str) -> bool:
    lex = _lexicon()
    s = " ".join(label.strip().split())
    return bool(s) and (s.casefold() in lex.lexical_total_exact or lex.lexical_total_affix_re.search(s) is not None)


def _parse_measure_cell(v: object) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        fv = float(v)
        return fv if math.isfinite(fv) else None
    return _parse_clean_num(_TRAIL_PUNCT_RE.sub("", str(v).strip()))


def _find_verified_sum_row_in_group(
    grp_rows: Sequence[tuple[object, ...]],
    l_idx: int,
    measure_idxs: Sequence[int],
    tol: float,
) -> str | None:
    matches: list[str] = []
    for pos, r_star in enumerate(grp_rows):
        raw_lbl = r_star[l_idx]
        lbl = str(raw_lbl).strip() if raw_lbl is not None else ""
        if (
            not lbl
            or _PLAIN_NUM_RE.fullmatch(lbl)
            or sum(1 for r in grp_rows if r[l_idx] is not None and str(r[l_idx]).strip() == lbl) != 1
        ):
            continue
        checked = 0
        nonzero = 0
        ok = True
        for m_i in measure_idxs:
            v_star = _parse_measure_cell(r_star[m_i])
            if v_star is None:
                continue
            comp = [
                fv for j, r in enumerate(grp_rows)
                if j != pos and (fv := _parse_measure_cell(r[m_i])) is not None
            ]
            if not comp or abs(v_star - math.fsum(comp)) > max(tol * abs(v_star), 1e-6):
                ok = False
                break
            checked += 1
            nonzero += int(abs(v_star) > 1e-12)
        is_lex = _is_lexical_total_label(lbl)
        if ok and ((checked >= 2 and nonzero >= 2) or (checked >= 1 and nonzero >= 1 and is_lex)):
            matches.append(lbl)
    return matches[0] if len(matches) == 1 else None


def _hier_measure_ok(
    grp_rows: Sequence[tuple[object, ...]],
    s_entries: Sequence[tuple[int, str]],
    s_idx_set: set[int],
    m_i: int,
    tol: float,
) -> bool:
    grand_idx, _ = s_entries[-1]
    v_grand = _parse_measure_cell(grp_rows[grand_idx][m_i])
    leaf_vals = [
        fv for j, r in enumerate(grp_rows)
        if j not in s_idx_set and (fv := _parse_measure_cell(r[m_i])) is not None
    ]
    bounds = [-1, *(pos for pos, _ in s_entries[:-1])]
    return (
        v_grand is not None
        and len(leaf_vals) >= 2
        and abs(v_grand) > 1e-12
        and abs(v_grand - math.fsum(leaf_vals)) <= max(tol * abs(v_grand), 1e-6)
        and all(
            (v_sub := _parse_measure_cell(grp_rows[s_pos][m_i])) is not None
            and len(seg := [
                fv for j in range(prev_s + 1, s_pos)
                if j not in s_idx_set and (fv := _parse_measure_cell(grp_rows[j][m_i])) is not None
            ]) >= 2
            and abs(v_sub - math.fsum(seg)) <= max(tol * abs(v_sub), 1e-6)
            for prev_s, (s_pos, _) in zip(bounds, s_entries[:-1])
        )
    )


def _find_verified_hier_rows_in_group(
    grp_rows: Sequence[tuple[object, ...]],
    l_idx: int,
    measure_idxs: Sequence[int],
    tol: float,
) -> tuple[str, ...] | None:
    s_entries = [
        (idx, str(r[l_idx]).strip())
        for idx, r in enumerate(grp_rows)
        if r[l_idx] is not None and _is_lexical_total_label(str(r[l_idx]).strip())
    ]
    lbls = [lbl for _, lbl in s_entries]
    s_idx_set = {idx for idx, _ in s_entries}
    if len(s_entries) < 2 or len(set(lbls)) != len(lbls) or len(grp_rows) - len(s_entries) < 2:
        return None
    ok = bool(measure_idxs) and all(
        _hier_measure_ok(grp_rows, s_entries, s_idx_set, m_i, tol) for m_i in measure_idxs
    )
    return tuple(lbls) if ok else None


def _group_rows_by_col(
    rows: Sequence[tuple[object, ...]], col_idx: int,
) -> dict[str, list[tuple[object, ...]]]:
    grouped: dict[str, list[tuple[object, ...]]] = {}
    for r, key in ((r, str(r[col_idx]).strip()) for r in rows if r[col_idx] is not None and str(r[col_idx]).strip()):
        grouped.setdefault(key, []).append(r)
    return grouped


def _detect_totals(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
    rows: Sequence[tuple[object, ...]],
    is_complete: bool,
    block_values: tuple[str, ...],
    tol: float,
    *,
    skip_cols: set[str] | None = None,
    single_unique_cols: set[str] | None = None,
    max_group_rows: int = 200,
    min_col_share: float = 0.95,
) -> tuple[tuple[TotalRowFact, ...], tuple[TotalColumnFact, ...]]:
    lex = _lexicon()
    cols = st.meta.columns
    skip_set = skip_cols or set()
    uniq_skip = (single_unique_cols or set()) if st.meta.row_count > max_group_rows else set()
    measure_idxs = [
        i for i, c in enumerate(cols) if c.name not in skip_set and _is_additive_measure_col(c, session)
    ]
    b_idx = next((i for i, c in enumerate(cols) if c.name == "_block"), None)
    has_blocks = len(block_values) >= 2 and b_idx is not None

    sample_label_cands = [
        i for i, c in enumerate(cols)
        if c.sql_type == "TEXT"
        and i not in measure_idxs
        and c.name not in skip_set
        and c.name not in uniq_skip
        and not (st.meta.row_count > max_group_rows and c.name.lower().endswith("_id"))
        and c.name.lower() not in lex.geom_skip_cols
        and c.name != "_block"
        and not c.name.lower().endswith(lex.parent_id_skip_suffixes)
        and not _is_coord_col(c.name.lower())
        and any(
            r[i] is not None and (s := str(r[i]).strip()) and not _is_numeric_or_marker_text(s, lex)
            for r in rows
        )
    ][:2]

    full_rows: Sequence[tuple[object, ...]] | None = rows if is_complete else None
    if full_rows is None and sample_label_cands and st.meta.row_count <= max_group_rows * 25:
        fetched = qb.fetch_all(f"SELECT * FROM {_quote(st.sql_name)} LIMIT ?", (max_group_rows * 25 + 1,))
        if qb.last_ok and len(fetched) <= max_group_rows * 25:
            full_rows = fetched

    eff_measure_idxs = list(measure_idxs)
    if not eff_measure_idxs and full_rows and sample_label_cands:
        for i, c in enumerate(cols):
            if c.sql_type == "TEXT" and c.name not in ("_row", "_block") and c.name not in skip_set:
                parsed_m = [fv for r in full_rows if (fv := _parse_measure_cell(r[i])) is not None]
                non_e = sum(1 for r in full_rows if r[i] is not None and str(r[i]).strip())
                if len(parsed_m) >= 3 and len(parsed_m) == non_e:
                    eff_measure_idxs.append(i)

    label_cands = [i for i in sample_label_cands if i not in eff_measure_idxs]

    total_rows_out: list[TotalRowFact] = []
    if full_rows is not None and len(full_rows) >= 3 and eff_measure_idxs:
        for l_idx in label_cands:
            lcol = cols[l_idx].name
            part_specs: list[tuple[str, list[list[tuple[object, ...]]]]] = []
            if has_blocks and b_idx is not None:
                by_blk = _group_rows_by_col(full_rows, b_idx)
                if by_blk and all(3 <= len(g) <= max_group_rows for g in by_blk.values()):
                    part_specs.append(("_block", list(by_blk.values())))
            else:
                if len(full_rows) <= max_group_rows:
                    part_specs.append(("", [list(full_rows)]))
                for g_idx, gc in enumerate(cols):
                    if (
                        g_idx == l_idx
                        or g_idx in eff_measure_idxs
                        or gc.name in ("_row", "_block")
                        or gc.sql_type not in ("TEXT", "INTEGER")
                    ):
                        continue
                    by_dim = _group_rows_by_col(full_rows, g_idx)
                    if len(by_dim) >= 2 and all(3 <= len(g) <= max_group_rows for g in by_dim.values()):
                        part_specs.append((gc.name, list(by_dim.values())))

            for g_name, groups in part_specs:
                found_per_grp = [
                    _find_verified_sum_row_in_group(g, l_idx, eff_measure_idxs, tol) for g in groups
                ]
                non_none = [lbl for lbl in found_per_grp if lbl is not None]
                if non_none and len(non_none) == len(groups) and len(set(non_none)) == 1:
                    total_rows_out.append(TotalRowFact(
                        column=lcol, values=(non_none[0],), group_by=g_name,
                        verified_sum=True, verified=True,
                    ))
                    break
                if len(groups) == 1:
                    hier_lbls = _find_verified_hier_rows_in_group(groups[0], l_idx, eff_measure_idxs, tol)
                    if hier_lbls is not None:
                        total_rows_out.append(TotalRowFact(
                            column=lcol, values=hier_lbls, group_by=g_name,
                            verified_sum=True, verified=True,
                        ))
                        break
            if total_rows_out:
                break

    total_cols_out: list[TotalColumnFact] = []
    check_rows = full_rows if full_rows is not None else rows
    if len(measure_idxs) >= 3 and len(check_rows) >= 2:
        named_tot = [
            i for i in measure_idxs
            if bool(set(cols[i].name.lower().split("_")) & lex.total_col_tokens)
            or cols[i].original.strip().casefold() in lex.total_col_tokens
        ]
        cand_tot_idxs = list(dict.fromkeys([
            *named_tot,
            *([measure_idxs[-1], measure_idxs[0]] if len(measure_idxs) <= 10 else []),
        ]))
        for t_idx in cand_tot_idxs:
            comp_idxs = [i for i in measure_idxs if i != t_idx]
            valid_r = 0
            matched_r = 0
            nonzero_tot = 0
            nonzero_comps: set[int] = set()
            for r in check_rows:
                vt_raw = r[t_idx]
                comp_pairs = [
                    (ci, float(r[ci])) for ci in comp_idxs
                    if r[ci] is not None and not isinstance(r[ci], bool)
                ]
                if vt_raw is not None and not isinstance(vt_raw, bool) and comp_pairs:
                    valid_r += 1
                    vt = float(vt_raw)
                    nonzero_tot += int(abs(vt) > 1e-12)
                    nonzero_comps.update(ci for ci, fv in comp_pairs if abs(fv) > 1e-12)
                    c_sum = math.fsum(fv for _, fv in comp_pairs)
                    matched_r += int(abs(vt - c_sum) <= max(tol * abs(vt), 1e-6))
            if (
                valid_r >= 2
                and nonzero_tot >= 1
                and len(nonzero_comps) >= 2
                and matched_r + 1e-9 >= valid_r * min_col_share
            ):
                if full_rows is None:
                    qt = _quote(cols[t_idx].name)
                    c_sum_sql = " + ".join(f"COALESCE({_quote(cols[ci].name)}, 0.0)" for ci in comp_idxs)
                    any_c_sql = " OR ".join(f"{_quote(cols[ci].name)} IS NOT NULL" for ci in comp_idxs)
                    v_all, m_all = qb.fetch_one(
                        f"SELECT COUNT(*), SUM(CASE WHEN ABS({qt} - ({c_sum_sql})) <= "
                        f"MAX({float(tol)} * ABS({qt}), 1e-6) THEN 1 ELSE 0 END) "
                        f"FROM {_quote(st.sql_name)} WHERE {qt} IS NOT NULL AND ({any_c_sql})",
                        default=(0, 0),
                    )
                    if (
                        not qb.last_ok
                        or int(v_all or 0) < 2
                        or int(m_all or 0) + 1e-9 < int(v_all or 0) * min_col_share
                    ):
                        continue
                total_cols_out.append(TotalColumnFact(
                    column=cols[t_idx].name,
                    components=tuple(cols[ci].name for ci in comp_idxs),
                    verified_sum=True,
                    verified=True,
                ))
                break

    return tuple(total_rows_out), tuple(total_cols_out)


_PAREN_ANY_RE = re.compile(r"\(([^()]{1,32})\)")


def _is_single_verified_unit(tok: str, lex: _ShapeLexicon) -> bool:
    cf = tok.casefold()
    return tok in lex.verified_exact_units or cf in lex.verified_unit_words or cf in lex.verified_scale_words


def _match_verified_unit(raw_u: str, lex: _ShapeLexicon) -> str:
    tok = " ".join(raw_u.split())
    if tok and _is_single_verified_unit(tok, lex):
        return tok
    parts = tok.split()
    if len(parts) == 2 and (
        (parts[0].casefold() in lex.verified_scale_words and _is_single_verified_unit(parts[1], lex))
        or (
            (parts[0] in lex.verified_currency_tokens or parts[0].upper() in lex.verified_currency_tokens)
            and parts[1].casefold() in lex.verified_scale_words
        )
    ):
        return tok
    return ""


def _extract_block_unit(label: str, lex: _ShapeLexicon) -> str:
    for raw_u in reversed(_PAREN_ANY_RE.findall(label)):
        if u := _match_verified_unit(raw_u, lex):
            return u.casefold()
    return ""


def _verify_block_trap(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
    rows: Sequence[tuple[object, ...]],
    is_complete: bool,
    block_values: tuple[str, ...],
    tol: float,
    *,
    skip_cols: set[str] | None = None,
) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    if len(block_values) < 2:
        return "", "", ()
    lex = _lexicon()
    cols = st.meta.columns
    skip_set = skip_cols or set()
    m_idxs = [i for i, c in enumerate(cols) if c.name not in skip_set and _is_additive_measure_col(c, session)][:64]
    b_idx = next((i for i, c in enumerate(cols) if c.name == "_block"), None)

    if m_idxs and b_idx is not None:
        if is_complete:
            sums_by_b: dict[str, list[float]] = {}
            for r in rows:
                if r[b_idx] is not None and (bs := str(r[b_idx]).strip()):
                    vec = sums_by_b.setdefault(bs, [0.0] * len(m_idxs))
                    for k, mi in enumerate(m_idxs):
                        if (fv := _parse_measure_cell(r[mi])) is not None:
                            vec[k] += fv
        else:
            sum_sql = ", ".join(f"SUM({_quote(cols[mi].name)})" for mi in m_idxs)
            agg_b = qb.fetch_all(
                f"SELECT trim(_block), {sum_sql} FROM {_quote(st.sql_name)} "
                f"WHERE _block IS NOT NULL AND trim(_block) != '' GROUP BY trim(_block)",
            )
            if not qb.last_ok:
                return "", "", ()
            sums_by_b = {
                str(r[0]): [float(r[k + 1] or 0.0) for k in range(len(m_idxs))]
                for r in agg_b if r[0] is not None
            }
        ordered_b = [(bv, sums_by_b[bv]) for bv in block_values if bv in sums_by_b]
        sum_cands = [
            b_star
            for b_star, vec_star in (ordered_b if len(ordered_b) >= 2 else ())
            if any(abs(x) > 1e-9 for x in vec_star)
            and all(
                abs(vec_star[k] - math.fsum(v[k] for b, v in ordered_b if b != b_star))
                <= max(tol * abs(vec_star[k]), 1e-6)
                for k in range(len(m_idxs))
            )
        ]
        if len(sum_cands) == 1:
            return "summary", sum_cands[0], ()
        nz_b = [(b, v) for b, v in ordered_b if any(abs(x) > 1e-9 for x in v)]
        equal_pairs = [
            (b1, b2)
            for p1, (b1, v1) in enumerate(nz_b)
            for b2, v2 in nz_b[p1 + 1:]
            if all(abs(v1[k] - v2[k]) <= max(tol * max(abs(v1[k]), abs(v2[k])), 1e-6) for k in range(len(m_idxs)))
        ]
        if equal_pairs:
            return "overlap", "", tuple(equal_pairs)

    raw_blk_units = [_extract_block_unit(bv, lex) for bv in block_values]
    nonempty_blk_units = {u for u in raw_blk_units if u}
    if len(nonempty_blk_units) >= 2:
        return "mixed_units", "", ()
    return ("partial_units", "", ()) if (nonempty_blk_units and "" in raw_blk_units) else ("", "", ())


def _format_total_row_clause(tr: TotalRowFact) -> str:
    if len(tr.values) == 1:
        val_s = _sql_lit(tr.values[0])
        if tr.group_by:
            return f"`{tr.column}` = {val_s} equals the sum of the other rows per `{tr.group_by}`"
        return f"`{tr.column}` = {val_s} equals the sum of the other rows"
    vals_s = ", ".join(_sql_lit(v) for v in tr.values)
    return f"`{tr.column}` rows ({vals_s}) equal the sums of their preceding/leaf rows"


def _format_total_col_clause(tc: TotalColumnFact) -> str:
    comps_s = " + ".join(tc.components)
    return f"`{tc.column}` equals `{comps_s}`"


def _is_coord_like(col_name: str) -> bool:
    cn = col_name.lower()
    return _is_coord_col(cn) or cn.endswith(("_x", "_y")) or cn.startswith("coord_")


def _parse_clean_num(text: str) -> float | None:
    s = text.strip()
    if _PLAIN_NUM_RE.fullmatch(s):
        val = float(s)
        return val if math.isfinite(val) else None
    if _THOUS_NUM_RE.fullmatch(s):
        val = float(s.replace(",", "").replace(" ", "").replace("\u00a0", ""))
        return val if math.isfinite(val) else None
    return None


def _is_text_null_marker(text: str) -> bool:
    s = text.strip()
    cf = " ".join(s.casefold().split())
    return bool(s) and (cf in _lexicon().text_missing_markers or _BRACKET_MARKER_RE.fullmatch(s) is not None)


def _detect_companion_markers(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
) -> tuple[list[dict[str, object]], list[_NoteItem]]:
    markers_st = next(
        (
            m for m in session.tables
            if m.source_id == st.source_id
            and m.meta.member_path == st.meta.member_path
            and m.meta.original_name.lower() == "markers"
        ),
        None,
    )
    if markers_st is None:
        return [], []
    m_cols = {c.name.lower(): c.name for c in markers_st.meta.columns}
    filt_raw = m_cols.get("sheet") or m_cols.get("table_name") or ""
    if (
        not filt_raw
        or "col_name" not in m_cols
        or "marker" not in m_cols
        or ("sheet" in m_cols and not st.meta.sheet_name)
    ):
        return [], []
    filt_col = _quote(filt_raw)
    filt_val = (st.meta.sheet_name or st.meta.original_name) if "sheet" in m_cols else st.meta.name

    q_mtbl = _quote(markers_st.sql_name)
    q_cn = _quote(m_cols["col_name"])
    q_mk = _quote(m_cols["marker"])
    grouped = qb.fetch_all(
        f"SELECT trim({q_cn}), trim({q_mk}), COUNT(*) FROM {q_mtbl} "
        f"WHERE {filt_col} = ? AND {q_cn} IS NOT NULL AND trim({q_cn}) != '' "
        f"AND {q_mk} IS NOT NULL AND trim({q_mk}) != '' "
        f"GROUP BY trim({q_cn}), trim({q_mk}) ORDER BY MIN(_row)",
        (filt_val,),
    )
    if not qb.last_ok or not grouped:
        return [], []

    col_type_map = {c.name: c.sql_type for c in st.meta.columns}
    by_col: dict[str, tuple[list[str], int]] = {}
    raw_all_mks: list[str] = []
    for raw_c, raw_m, cnt in grouped:
        cname = str(raw_c)
        mk_s = str(raw_m)
        mks_list, prev_cnt = by_col.get(cname, ([], 0))
        by_col[cname] = ([*mks_list, mk_s], prev_cnt + int(cnt))
        raw_all_mks.append(mk_s)
    all_mks = list(dict.fromkeys(raw_all_mks))

    facts: list[dict[str, object]] = []
    ordered_cols = [c.name for c in st.meta.columns if c.name in by_col]
    ordered_cols.extend(extra_c for extra_c in by_col if extra_c not in ordered_cols)
    for cname in ordered_cols:
        mks_list, total_cnt = by_col[cname]
        facts.append({
            "column": cname,
            "sql_type": col_type_map.get(cname, "REAL"),
            "markers": mks_list,
            "affected_rows": total_cnt,
            "numeric_castable": True,
            "from_markers_table": True,
            "documented_in_source": True,
            "verified": True,
        })
    more_m = f" (+{len(ordered_cols) - 6} more)" if len(ordered_cols) > 6 else ""
    cols_s = ", ".join(f"`{c}`" for c in ordered_cols[:6]) + more_m
    more_mk = f" (+{len(all_mks) - 6} more)" if len(all_mks) > 6 else ""
    mks_s = ", ".join(_sql_lit(m) for m in all_mks[:6]) + more_mk
    note = _NoteItem(
        82,
        f"- {st.sql_name}: NULL cells in {cols_s} had source marker(s) {mks_s} "
        f"(recorded in `{markers_st.sql_name}`).",
        category="nulls",
        table=st.sql_name,
        columns=tuple(ordered_cols),
        verified=True,
    )
    return facts, [note]


def _non_plain_num_glob_sql(qcol: str) -> str:
    return (
        f"(({qcol} < '1' AND ({qcol} <= '.' OR {qcol} >= '00')) "
        f"OR {qcol} GLOB '*[^0-9.]*' OR {qcol} GLOB '*.*.*')"
    )


def _classify_text_counts(
    pairs: Sequence[tuple[str, int]],
    fast_plain_cnt: int,
) -> tuple[int, int, list[str], int, list[str], str]:
    lex = _lexicon()
    num_cnt = fast_plain_cnt
    marker_cnt = 0
    seen_markers: list[str] = []
    sfx_cnt = 0
    seen_sfx: list[str] = []
    sfx_sample = ""
    for s, cnt in pairs:
        if _parse_clean_num(s) is not None:
            num_cnt += cnt
        elif _is_text_null_marker(s):
            marker_cnt += cnt
            if s not in seen_markers:
                seen_markers.append(s)
        else:
            m_sfx = lex.num_with_suffix_re.fullmatch(s)
            if m_sfx is not None:
                sfx_cnt += cnt
                sfx_tok = m_sfx.group(1).strip()
                if sfx_tok not in seen_sfx:
                    seen_sfx.append(sfx_tok)
                if not sfx_sample:
                    sfx_sample = s
    return num_cnt, marker_cnt, seen_markers, sfx_cnt, seen_sfx, sfx_sample


def _accept_numeric_sentinel(
    cand: float, s_cnt: int, oth_cnt: int, mn_oth: float | None, mx_oth: float | None,
) -> bool:
    return (
        s_cnt >= 1
        and oth_cnt >= 2
        and mn_oth is not None
        and mx_oth is not None
        and mn_oth >= 0.0
        and not (cand == -1.0 and mx_oth < 2.0)
        and not (cand > 0.0 and (oth_cnt < 3 or mx_oth <= 0.0 or mx_oth * 10.0 > cand))
    )


def _fmt_num_val(x: float, sql_type: str = "REAL") -> str:
    if sql_type == "INTEGER" or float(x).is_integer():
        return str(int(round(x)))
    return f"{round(x, 6):g}"


def _row_word(n: int) -> str:
    return "row" if n == 1 else "rows"


def _rows_match_lbl(n: int) -> str:
    return "1 row matches" if n == 1 else f"{n} rows match"


def _start_end_family_key(col_name: str, *, is_end: bool, lex: _ShapeLexicon) -> tuple[str, str] | None:
    cn = col_name.lower()
    if not is_end:
        if cn in ("valid_from", "date_from", "effective_from"):
            return "", ("valid" if cn == "valid_from" else "from_to")
        if cn in lex.start_date_names:
            return "", "start_end"
        for sfx in lex.start_date_suffixes:
            if cn.endswith(sfx) and len(cn) > len(sfx):
                return cn[:-len(sfx)], ("valid" if sfx == "_valid_from" else "start_end")
        return None
    if cn in ("valid_to", "valid_until", "date_to"):
        return "", ("from_to" if cn == "date_to" else "valid")
    if cn in lex.end_date_names:
        return "", "start_end"
    for sfx in lex.end_date_suffixes:
        if cn.endswith(sfx) and len(cn) > len(sfx):
            return cn[:-len(sfx)], ("valid" if sfx == "_valid_to" else "start_end")
    return None


def _to_comparable_dt(val: object, cmp_key: str) -> tuple[int, int, str]:
    s = str(val).strip()
    if cmp_key.startswith("ISO_TS:"):
        tz_len = len(cmp_key) - 7
        core = s[:len(s) - tz_len] if tz_len else s
        ymd_i = int(core[:4]) * 10000 + int(core[5:7]) * 100 + int(core[8:10])
        sec_i = int(core[17:19]) if len(core) >= 19 else 0
        hms_i = int(core[11:13]) * 10000 + int(core[14:16]) * 100 + sec_i
        return ymd_i, hms_i, (core[20:].rstrip("0") if len(core) > 20 else "")
    if (ms := _SLASH_DATE_RE.fullmatch(s) or _DOT_DATE_RE.fullmatch(s)) is not None:
        a, b, y, tm_s = int(ms.group(1)), int(ms.group(2)), int(ms.group(3)), ms.group(4) or "0:0:0"
        ymd_i = (y * 10000 + a * 100 + b) if cmp_key.startswith("MDY_") else (y * 10000 + b * 100 + a)
        tp = [int(p) for p in tm_s.split(":")]
        return ymd_i, tp[0] * 10000 + tp[1] * 100 + (tp[2] if len(tp) > 2 else 0), ""
    clean_d = s.replace("-", "")
    return int(clean_d[:4]) * 10000 + int(clean_d[4:6]) * 100 + int(clean_d[6:8]), 0, ""


def _sql_dt_key_expr(qcol: str, cmp_key: str) -> str:
    s = f"trim(CAST({qcol} AS TEXT))"
    if cmp_key.startswith("ISO_TS:"):
        tz_len = len(cmp_key) - 7
        core = f"substr({s}, 1, length({s}) - {tz_len})" if tz_len else s
        sec_e = f"(CASE WHEN length({core}) >= 19 THEN substr({core}, 17, 3) ELSE ':00' END)"
        frac_e = f"(CASE WHEN length({core}) > 20 THEN rtrim(substr({core}, 21), '0') ELSE '' END)"
        return (
            f"(substr({core}, 1, 10) || 'T' || substr({core}, 12, 5) || {sec_e} "
            f"|| (CASE WHEN {frac_e} != '' THEN '.' || {frac_e} ELSE '' END))"
        )
    mdy = cmp_key.startswith("MDY_")
    n = f"replace({s}, '.', '/')"
    dp = f"(CASE WHEN instr({n}, ' ') > 0 THEN substr({n}, 1, instr({n}, ' ') - 1) ELSE {n} END)"
    tm = f"(CASE WHEN instr({n}, ' ') > 0 THEN substr({n}, instr({n}, ' ') + 1) ELSE '' END)"
    r = f"substr({dp}, instr({dp}, '/') + 1)"
    p1, p2 = f"CAST({dp} AS INTEGER)", f"CAST({r} AS INTEGER)"
    yr = f"CAST(substr({r}, instr({r}, '/') + 1, 4) AS INTEGER)"
    slash_e = f"({yr} * 10000 + {p1} * 100 + {p2})" if mdy else f"({yr} * 10000 + {p2} * 100 + {p1})"
    iso_e = f"CAST(substr({s}, 1, 4) || substr({s}, 6, 2) || substr({s}, 9, 2) AS INTEGER)"
    ymd_e = (
        f"(CASE WHEN substr({s}, 5, 1) = '-' THEN {iso_e} "
        f"WHEN instr({dp}, '/') > 0 THEN {slash_e} ELSE CAST(substr({s}, 1, 8) AS INTEGER) END)"
    )
    hms_e = (
        f"(CASE WHEN {tm} = '' THEN 0 ELSE CAST({tm} AS INTEGER) * 10000 "
        f"+ CAST(substr({tm}, instr({tm}, ':') + 1, 2) AS INTEGER) * 100 "
        f"+ (CASE WHEN length({tm}) >= 7 THEN CAST(substr({tm}, -2, 2) AS INTEGER) ELSE 0 END) END)"
    )
    return f"({ymd_e} * 1000000 + {hms_e})"


def _detect_null_markers_and_end_cols(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
    col_values: Sequence[Sequence[object]],
    is_complete: bool,
    *,
    skip_key_cols: set[str] | None = None,
    skip_date_cols: set[str] | None = None,
    date_cmp_map: Mapping[str, str] | None = None,
    text_num_min_share: float = 0.70,
    text_clean_min_share: float = 0.95,
    active_null_min_share: float = 0.80,
    max_marker_values: int = 12,
) -> tuple[tuple[dict[str, object], ...], tuple[dict[str, object], ...], list[_NoteItem]]:
    lex = _lexicon()
    cols = st.meta.columns
    row_count = st.meta.row_count
    key_skip = skip_key_cols or set()
    date_skip = skip_date_cols or set()
    cmp_map = date_cmp_map or {}
    notes: list[_NoteItem] = []
    null_facts: list[dict[str, object]] = []

    text_cast_groups: dict[tuple[str, ...], list[tuple[str, int, int]]] = {}
    sfx_cols: list[tuple[str, str]] = []
    text_cands: list[tuple[int, ColumnMeta, list[str]]] = []
    num_cands: list[tuple[int, ColumnMeta, list[float]]] = []

    for i, c in enumerate(cols):
        cn = c.name.lower()
        if cn in lex.geom_skip_cols or cn == "_block" or c.name in date_skip or _is_coord_like(cn):
            continue
        vals_i = col_values[i]
        if c.sql_type == "TEXT":
            if (
                c.unit in ("comma_digits", "dot_digits")
                or _is_key_like_col(c.name, session)
                or cn.startswith(("route_", "line_"))
                or cn.endswith(("_name", *lex.parent_id_skip_suffixes))
            ):
                continue
            non_empty = [str(v).strip() for v in vals_i if v is not None and str(v).strip()]
            if len(non_empty) < 3:
                continue
            s_pairs = [(s, 1) for s in non_empty]
            s_num, s_mk, _, s_sfx, _, _ = _classify_text_counts(s_pairs, 0)
            if (s_num + s_mk + s_sfx) * 4 >= len(non_empty) * 3:
                text_cands.append((i, c, non_empty))
        elif (
            c.sql_type in ("INTEGER", "REAL")
            and c.name not in key_skip
            and cn != "id"
            and not cn.endswith(("_id", "_sec", "_iso"))
            and cn not in lex.additive_skip_exact
        ):
            nums = [
                float(v) for v in vals_i
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            ]
            if len(nums) >= 3:
                num_cands.append((i, c, nums))

    qtbl = _quote(st.sql_name)
    full_text_totals: dict[str, int] = {}
    full_num_bounds: dict[str, tuple[int, float, float]] = {
        nc.name: (len(nums), min(nums), max(nums))
        for _, nc, nums in (num_cands if is_complete else ())
    }
    if not is_complete and (text_cands or num_cands):
        exprs: list[str] = [f"COUNT({_quote(tc.name)})" for _, tc, _ in text_cands]
        for _, nc, _ in num_cands:
            qnc = _quote(nc.name)
            exprs.extend((f"COUNT({qnc})", f"MIN({qnc})", f"MAX({qnc})"))
        agg_row = qb.fetch_one(f"SELECT {', '.join(exprs)} FROM {qtbl}")
        if qb.last_ok and agg_row:
            pos = 0
            for _, tc, _ in text_cands:
                full_text_totals[tc.name] = int(agg_row[pos] or 0)
                pos += 1
            for _, nc, _ in num_cands:
                cnt_v = int(agg_row[pos] or 0)
                mn_v, mx_v = agg_row[pos + 1], agg_row[pos + 2]
                full_num_bounds[nc.name] = (cnt_v, float(mn_v), float(mx_v))
                pos += 3

    batched_text_cls: dict[str, tuple[int, tuple[int, int, list[str], int, list[str], str]]] = {}
    all_batch_cands = [c for _, c, _ in text_cands if not is_complete and full_text_totals.get(c.name, 0) >= 3]
    b_chunk = max(2, min(6, qb.vm_steps // max(1, row_count * 15)))
    for b_off in range(0, len(all_batch_cands) if len(all_batch_cands) >= 2 else 0, b_chunk):
        batch_cands = all_batch_cands[b_off:b_off + b_chunk]
        q_cols = [_quote(bc.name) for bc in batch_cands]
        conds = [_non_plain_num_glob_sql(qc) for qc in q_cols]
        sel_exprs = [f"CASE WHEN {cond} THEN trim({qc}) END" for qc, cond in zip(q_cols, conds)]
        grp_idxs = ", ".join(str(idx + 1) for idx in range(len(batch_cands)))
        b_rows = qb.fetch_all(
            f"SELECT {', '.join(sel_exprs)}, COUNT(*) FROM {qtbl} "
            f"WHERE {' OR '.join(conds)} GROUP BY {grp_idxs} LIMIT 250",
        )
        if qb.last_ok and len(b_rows) < 250:
            for idx_b, bc in enumerate(batch_cands):
                b_blank = sum(int(r[-1]) * (r[idx_b] == "") for r in b_rows)
                b_counts: dict[str, int] = {}
                for b_row in b_rows:
                    if b_row[idx_b]:
                        s_b = str(b_row[idx_b])
                        b_counts[s_b] = b_counts.get(s_b, 0) + int(b_row[-1])
                np_b = sorted(b_counts.items(), key=lambda kv: kv[1], reverse=True)
                nt_b = max(0, full_text_totals[bc.name] - b_blank)
                fc_b = max(0, nt_b - sum(rc for _, rc in np_b))
                batched_text_cls[bc.name] = (nt_b, _classify_text_counts(np_b, fc_b))

    for _, c, samp_non_empty in text_cands:
        classified: tuple[int, int, list[str], int, list[str], str] | None = None
        n_tot = len(samp_non_empty)
        if is_complete:
            classified = _classify_text_counts([(s, 1) for s in samp_non_empty], 0)
        elif c.name in batched_text_cls:
            n_tot, classified = batched_text_cls[c.name]
        elif full_text_totals.get(c.name, 0) >= 3:
            qtc = _quote(c.name)
            np_rows = qb.fetch_all(
                f"SELECT trim({qtc}), COUNT(*) FROM {qtbl} "
                f"WHERE {_non_plain_num_glob_sql(qtc)} "
                f"GROUP BY trim({qtc}) ORDER BY COUNT(*) DESC LIMIT 250",
            )
            if qb.last_ok and len(np_rows) < 250:
                blank_cnt = sum(int(rc) * (rv == "") for rv, rc in np_rows)
                np_pairs = [(str(rv), int(rc)) for rv, rc in np_rows if rv]
                n_tot = max(0, full_text_totals[c.name] - blank_cnt)
                fast_cnt = max(0, n_tot - sum(rc for _, rc in np_pairs))
                classified = _classify_text_counts(np_pairs, fast_cnt)
        if classified is None:
            continue
        num_cnt, marker_cnt, seen_markers, sfx_cnt, seen_sfx, sfx_sample = classified

        if (
            num_cnt + 1e-9 >= n_tot * text_num_min_share
            and marker_cnt >= 1
            and (num_cnt + marker_cnt) + 1e-9 >= n_tot * text_clean_min_share
        ):
            mk_tup = tuple(seen_markers)
            null_facts.append({
                "column": c.name,
                "sql_type": "TEXT",
                "markers": list(mk_tup),
                "affected_rows": marker_cnt,
                "numeric_castable": True,
                "from_markers_table": False,
                "documented_in_source": False,
                "verified": True,
            })
            text_cast_groups.setdefault(mk_tup, []).append((c.name, num_cnt, marker_cnt))
        elif sfx_cnt >= 1 and (num_cnt + sfx_cnt) * 4 >= n_tot * 3:
            null_facts.append({
                "column": c.name,
                "sql_type": "TEXT",
                "markers": list(seen_sfx),
                "affected_rows": sfx_cnt,
                "numeric_castable": False,
                "from_markers_table": False,
                "documented_in_source": False,
                "verified": True,
            })
            sfx_cols.append((c.name, sfx_sample))

    sent_probes: list[tuple[ColumnMeta, float, int, list[float]]] = []
    for _, c, nums in num_cands:
        if c.name in full_num_bounds:
            cnt_v, mn_v, mx_v = full_num_bounds[c.name]
            cand_v = mn_v if mn_v in _NEG_SENTINELS else (mx_v if mx_v in _POS_SENTINELS else None)
            if cand_v is not None:
                sent_probes.append((c, cand_v, cnt_v, nums))
    sent_groups: dict[str, list[tuple[str, int, int, str, str]]] = {}
    if sent_probes:
        if is_complete:
            stats_list = [
                (
                    sum(1 for x in nums if x == cand),
                    min((x for x in nums if x != cand), default=None),
                    max((x for x in nums if x != cand), default=None),
                )
                for _, cand, _, nums in sent_probes
            ]
        else:
            s_exprs: list[str] = []
            for sc, cand, _, _ in sent_probes:
                qsc = _quote(sc.name)
                c_lit = str(int(cand))
                s_exprs.extend((
                    f"SUM(CASE WHEN {qsc} = {c_lit} THEN 1 ELSE 0 END)",
                    f"MIN(CASE WHEN {qsc} != {c_lit} THEN {qsc} END)",
                    f"MAX(CASE WHEN {qsc} != {c_lit} THEN {qsc} END)",
                ))
            s_row = qb.fetch_one(f"SELECT {', '.join(s_exprs)} FROM {qtbl}")
            stats_list = [
                (
                    int(s_row[idx_p * 3] or 0),
                    float(s_row[idx_p * 3 + 1]) if s_row[idx_p * 3 + 1] is not None else None,
                    float(s_row[idx_p * 3 + 2]) if s_row[idx_p * 3 + 2] is not None else None,
                )
                for idx_p in range(len(sent_probes))
            ] if (qb.last_ok and s_row) else []
        for (sc, cand, cnt_v, _), (s_cnt, mn_o, mx_o) in zip(sent_probes, stats_list):
            if _accept_numeric_sentinel(cand, s_cnt, cnt_v - s_cnt, mn_o, mx_o):
                s_disp = str(int(cand))
                null_facts.append({
                    "column": sc.name,
                    "sql_type": sc.sql_type,
                    "markers": [s_disp],
                    "affected_rows": s_cnt,
                    "numeric_castable": True,
                    "from_markers_table": False,
                    "documented_in_source": False,
                    "verified": True,
                })
                mn_s = _fmt_num_val(float(mn_o), sc.sql_type)  # type: ignore[arg-type]
                mx_s = _fmt_num_val(float(mx_o), sc.sql_type)  # type: ignore[arg-type]
                sent_groups.setdefault(s_disp, []).append((sc.name, s_cnt, cnt_v - s_cnt, mn_s, mx_s))

    for s_disp, col_cnts in sent_groups.items():
        is_neg_s = int(s_disp) < 0
        if len(col_cnts) == 1:
            cn0, cnt0, oth0, mn0, mx0 = col_cnts[0]
            ge_s = ">= 0 (in " if is_neg_s else "in "
            end_s = ")" if is_neg_s else ""
            notes.append(_NoteItem(
                84,
                f"- {st.sql_name}: `{cn0}` has `{s_disp}` in {_rows_lbl(cnt0)}; "
                f"all other {oth0} non-null values are {ge_s}[{mn0}, {mx0}]{end_s}.",
                category="nulls",
                table=st.sql_name,
                columns=(cn0,),
                verified=True,
            ))
        else:
            more_sc = f" (+{len(col_cnts) - 5} more)" if len(col_cnts) > 5 else ""
            shown_sc = ", ".join(
                f"`{cn}` ({_rows_lbl(cnt)}, other [{mn_i}, {mx_i}])"
                for cn, cnt, _, mn_i, mx_i in col_cnts[:5]
            ) + more_sc
            tail_s = "; all other non-null values in these columns are >= 0" if is_neg_s else ""
            notes.append(_NoteItem(
                84,
                f"- {st.sql_name}: value `{s_disp}` occurs in {shown_sc}{tail_s}.",
                category="nulls",
                table=st.sql_name,
                columns=tuple(cn for cn, _, _, _, _ in col_cnts),
                verified=True,
            ))

    for mk_tup, col_stats in text_cast_groups.items():
        cnames = [cn for cn, _, _ in col_stats]
        more_s = f" (+{len(cnames) - 6} more)" if len(cnames) > 6 else ""
        cols_s = ", ".join(f"`{cn}`" for cn in cnames[:6]) + more_s
        if len(mk_tup) == 1:
            mk_lbl = f"= {_sql_lit(mk_tup[0])}"
        elif len(mk_tup) <= max_marker_values:
            mk_lbl = f"in {{{', '.join(_sql_lit(m) for m in mk_tup)}}}"
        else:
            mk_lbl = f"across {len(mk_tup)} text markers"
        same_counts = len({(nc, mc) for _, nc, mc in col_stats}) == 1
        if len(col_stats) == 1 or same_counts:
            nc0, mc0 = col_stats[0][1], col_stats[0][2]
            each_s = " each" if len(col_stats) > 1 else ""
            notes.append(_NoteItem(
                89,
                f"- {st.sql_name}: {cols_s} TEXT: {nc0} numeric {_row_word(nc0)}, "
                f"{mc0} {_row_word(mc0)} {mk_lbl}{each_s}.",
                category="nulls",
                table=st.sql_name,
                columns=tuple(cnames),
                verified=True,
            ))
        else:
            per_s = ", ".join(
                f"`{cn}` ({nc} numeric, {mc} {mk_lbl})" for cn, nc, mc in col_stats[:6]
            ) + more_s
            notes.append(_NoteItem(
                89,
                f"- {st.sql_name} TEXT columns: {per_s}.",
                category="nulls",
                table=st.sql_name,
                columns=tuple(cnames),
                verified=True,
            ))

    if sfx_cols:
        cols_s = ", ".join(f"`{cn}`" for cn, _ in sfx_cols[:6])
        ex_s = sfx_cols[0][1]
        sfx_verb = "contains" if len(sfx_cols) == 1 else "contain"
        notes.append(_NoteItem(
            83,
            f"- {st.sql_name}: {cols_s} TEXT {sfx_verb} numeric strings with unit/punctuation suffixes "
            f"(e.g. {_sql_lit(ex_s)}).",
            category="nulls",
            table=st.sql_name,
            columns=tuple(cn for cn, _ in sfx_cols),
            verified=True,
        ))

    comp_facts, comp_notes = _detect_companion_markers(qb, session, st)
    null_facts.extend(comp_facts)
    notes.extend(comp_notes)

    active_end_facts: list[dict[str, object]] = []
    if row_count >= 4 and cmp_map:
        start_cands = [
            (i, fk) for i, c in enumerate(cols)
            if c.name in cmp_map and (fk := _start_end_family_key(c.name, is_end=False, lex=lex)) is not None
        ]
        end_cands = [
            (i, fk) for i, c in enumerate(cols)
            if c.name in cmp_map and (fk := _start_end_family_key(c.name, is_end=True, lex=lex)) is not None
        ]
        se_counts = (
            _batched_null_and_nonempty_counts(
                qb, st, [*(i for i, _ in start_cands), *(i for i, _ in end_cands)], col_values, is_complete,
            )
            if (start_cands and end_cands) else {}
        )
        start_by_fk: dict[tuple[str, str], tuple[int, str, int, int]] = {}
        for s_i, fk in start_cands:
            if (
                fk not in start_by_fk
                and s_i in se_counts
                and se_counts[s_i][1] + 1e-9 >= row_count * active_null_min_share
            ):
                start_by_fk[fk] = (s_i, cols[s_i].name, *se_counts[s_i])
        for e_i, fk in end_cands:
            if fk not in start_by_fk or e_i not in se_counts:
                continue
            s_idx, start_col, start_null, start_ne = start_by_fk[fk]
            c = cols[e_i]
            s_cmp, e_cmp = cmp_map[start_col], cmp_map[c.name]
            null_cnt, nn_e = se_counts[e_i]
            if (
                s_cmp != e_cmp
                or nn_e <= 0
                or (null_cnt + nn_e) != row_count
                or null_cnt + 1e-9 < row_count * active_null_min_share
            ):
                continue
            if is_complete:
                dt_pairs = [
                    (_to_comparable_dt(vs, s_cmp), _to_comparable_dt(ve, e_cmp))
                    for vs, ve in zip(col_values[s_idx], col_values[e_i])
                    if vs is not None and not isinstance(vs, bool) and str(vs).strip()
                    and ve is not None and not isinstance(ve, bool) and str(ve).strip()
                ]
                both_cnt = len(dt_pairs)
                end_ge_start = bool(dt_pairs) and all(de >= ds for ds, de in dt_pairs)
            else:
                qs, qe = _quote(start_col), _quote(c.name)
                s_key = _sql_dt_key_expr(qs, s_cmp)
                e_key = _sql_dt_key_expr(qe, e_cmp)
                cnt_se, inv_se = qb.fetch_one(
                    f"SELECT COUNT(*), SUM(CASE WHEN ({e_key}) < ({s_key}) THEN 1 ELSE 0 END) "
                    f"FROM {qtbl} WHERE {qs} IS NOT NULL AND trim(CAST({qs} AS TEXT)) != '' "
                    f"AND {qe} IS NOT NULL AND trim(CAST({qe} AS TEXT)) != ''",
                    default=(0, 0),
                )
                both_cnt = int(cnt_se or 0)
                end_ge_start = qb.last_ok and both_cnt >= 1 and int(inv_se or 0) == 0
            if end_ge_start:
                active_end_facts.append({
                    "column": c.name,
                    "null_count": null_cnt,
                    "row_count": row_count,
                    "verified": True,
                })
                start_kind = "non-null" if (start_null + start_ne) == row_count else "non-empty"
                notes.append(_NoteItem(
                    77,
                    f"- {st.sql_name}: `{c.name}` is NULL in {null_cnt}/{row_count} rows; "
                    f"`{start_col}` is {start_kind} in {start_ne}/{row_count} rows, and "
                    f"`{c.name}` >= `{start_col}` in all {both_cnt} {_row_word(both_cnt)} with both dates.",
                    category="active_end",
                    table=st.sql_name,
                    columns=(c.name, start_col),
                    verified=True,
                ))

    return tuple(null_facts), tuple(active_end_facts), notes


def _valid_ymd(y: int, m: int, d: int) -> bool:
    try:
        return 1800 <= y <= 2200 and _dt_date(y, m, d) is not None
    except ValueError:
        return False


def _sql_valid_ymd_expr(ye: str, me: str, de: str) -> str:
    return (
        f"({ye} BETWEEN 1800 AND 2200 AND {me} BETWEEN 1 AND 12 AND {de} BETWEEN 1 AND ("
        f"CASE WHEN {me} IN (4, 6, 9, 11) THEN 30 "
        f"WHEN {me} = 2 THEN (CASE WHEN ({ye} % 4 = 0 AND ({ye} % 100 != 0 OR {ye} % 400 = 0)) THEN 29 ELSE 28 END) "
        f"ELSE 31 END))"
    )


def _valid_fy_str(s: str) -> bool:
    m = _FISCAL_YEAR_RE.fullmatch(s)
    if m is None:
        return False
    y1, rhs = int(m.group(1)), m.group(3)
    if len(rhs) == 4:
        return y1 <= int(rhs) <= y1 + 20
    return int(rhs) == (y1 + 1) % 100


def _has_date_sample_signal(strs: Sequence[str]) -> bool:
    hits = sum(
        1 for s in strs
        if _HMS_RE.fullmatch(s) is not None
        or _YYYYMMDD_STR_RE.fullmatch(s) is not None
        or _ISO_DATE_RE.fullmatch(s) is not None
        or _ISO_TS_RE.fullmatch(s) is not None
        or _SLASH_DATE_RE.fullmatch(s) is not None
        or _DOT_DATE_RE.fullmatch(s) is not None
        or _valid_fy_str(s)
    )
    return bool(strs) and hits * 2 >= len(strs)


_DATE_GROUP_LIMIT = 95_000
_ResolvedDate = tuple[str, str, bool, bool, tuple[str, str, str, bool], str, str]


@dataclass
class _DateStats:
    nn_cnt: int = 0
    hms_h1: int = 0
    hms_h2_23: int = 0
    hms_h2_o24: int = 0
    hms_h3_o24: int = 0
    over24_max: str = ""
    over24_max_key: tuple[int, int, int] = (-1, -1, -1)
    min_hms: str = ""
    ymd_cnt: int = 0
    ymd_distinct: int = 0
    first_ymd: str = ""
    iso_d_cnt: int = 0
    first_iso_d: str = ""
    iso_ts_cnt: int = 0
    first_iso_ts: str = ""
    its_min_len: int = 0
    its_max_len: int = 0
    its_min_sep: str = ""
    its_max_sep: str = ""
    its_min_tz: str = ""
    its_max_tz: str = ""
    sl_cnt: int = 0
    dmy_cnt: int = 0
    mdy_cnt: int = 0
    a_gt12: int = 0
    b_gt12: int = 0
    sl_unpad: int = 0
    sl_lz: int = 0
    sl_t0: int = 0
    sl_t8: int = 0
    sl_t7: int = 0
    sl_t5: int = 0
    sl_t4: int = 0
    samp_sl: str = ""
    samp_sl_unpad: str = ""
    samp_sl_time: str = ""
    samp_sl_a12: str = ""
    samp_sl_b12: str = ""
    dot_cnt: int = 0
    dot_unpad: int = 0
    dot_lz: int = 0
    dot_t0: int = 0
    dot_t8: int = 0
    dot_t7: int = 0
    dot_t5: int = 0
    dot_t4: int = 0
    first_dot: str = ""
    fy_s7: int = 0
    fy_d7: int = 0
    fy_d7_non_month: int = 0
    fy_s9: int = 0
    fy_d9: int = 0
    first_fy: str = ""


def _resolve_sep_shape(
    order: str,
    sep: str,
    nn_cnt: int,
    unpad_cnt: int,
    lz_cnt: int,
    t0: int,
    t8: int,
    t7: int,
    t5: int,
    t4: int,
    samp: str,
) -> _ResolvedDate:
    pad_ok = unpad_cnt == 0
    nolz_ok = unpad_cnt > 0 and lz_cnt == 0
    time_cnt = t8 + t7 + t5 + t4
    t_lbl: str | None = None
    t_qual = ""
    if t0 == nn_cnt:
        t_lbl = ""
    elif t8 == nn_cnt:
        t_lbl = "HH:MM:SS"
    elif (t8 + t7) == nn_cnt and t7 > 0:
        t_lbl = "H:MM:SS"
        t_qual = f"{t7} with 1-digit hour"
    elif t5 == nn_cnt:
        t_lbl = "HH:MM"
    elif (t5 + t4) == nn_cnt and t4 > 0:
        t_lbl = "H:MM"
        t_qual = f"{t4} with 1-digit hour"

    if (pad_ok or nolz_ok) and t_lbl is not None:
        tm_sfx = f" {t_lbl}" if t_lbl else ""
        quals: list[str] = []
        if nolz_ok:
            quals.append("0 with leading zero")
        if t_qual:
            quals.append(t_qual)
        if order == "AMBIGUOUS_SLASH":
            quals.append("all day/month parts <= 12")
            base = (
                f"DD/MM/YYYY{tm_sfx} or MM/DD/YYYY{tm_sfx}"
                if pad_ok else f"D/M/YYYY{tm_sfx} or M/D/YYYY{tm_sfx}"
            )
            pat, cmp_k = "AMBIGUOUS_SLASH", ""
        elif order == "MDY_SLASH":
            base = f"{'MM/DD/YYYY' if pad_ok else 'M/D/YYYY'}{tm_sfx}"
            pat, cmp_k = "MDY_SLASH", ("MDY_SLASH_DT" if t_lbl else "MDY_SLASH_DATE")
        elif order == "DMY_DOT":
            base = f"{'DD.MM.YYYY' if pad_ok else 'D.M.YYYY'}{tm_sfx}"
            pat, cmp_k = "DMY_DOT", ("DMY_DOT_DT" if t_lbl else "DMY_DOT_DATE")
        else:
            base = f"{'DD/MM/YYYY' if pad_ok else 'D/M/YYYY'}{tm_sfx}"
            pat = "DMY_DATETIME" if t_lbl else ("DMY_SLASH_PAD" if pad_ok else "DMY_SLASH_NO_PAD")
            cmp_k = "DMY_SLASH_DT" if t_lbl else "DMY_SLASH_DATE"
        q_str = ", ".join(quals)
        return pat, samp, False, True, ("SEP_DATE", base, q_str, not bool(t_qual)), "", cmp_k

    if 0 < time_cnt < nn_cnt:
        kw = "dot dates/datetimes" if sep == "." else "slash dates/datetimes"
        msg = f"{nn_cnt} non-empty {_row_word(nn_cnt)} match {kw} ({t0} without time, {time_cnt} with time)"
    elif time_cnt == nn_cnt and t_lbl is None:
        kw = "dot datetimes" if sep == "." else "slash datetimes"
        msg = f"{nn_cnt} non-empty {_row_word(nn_cnt)} match {kw} ({t8 + t7} with seconds, {t5 + t4} without seconds)"
    else:
        kw = (
            ("D.M.YYYY" if time_cnt == 0 else "dot datetimes")
            if sep == "." else ("slash dates" if time_cnt == 0 else "slash datetimes")
        )
        msg = f"{nn_cnt} non-empty {_row_word(nn_cnt)} match {kw} ({lz_cnt} with leading zero, {unpad_cnt} unpadded)"
    return "MIXED", samp, False, False, ("MIXED", "", "", False), msg, ""


def _resolve_date_stats(cn: str, sec_col: str, st: _DateStats) -> _ResolvedDate | None:
    nn_cnt = st.nn_cnt
    hms_tot = st.hms_h1 + st.hms_h2_23 + st.hms_h2_o24 + st.hms_h3_o24
    o24_tot = st.hms_h2_o24 + st.hms_h3_o24
    if hms_tot == nn_cnt:
        if o24_tot > 0:
            if st.hms_h1 == 0 and st.hms_h3_o24 == 0:
                return (
                    "GTFS_OVER_24H_TIME", st.over24_max, True, True,
                    ("OVER24", "HH:MM:SS", st.over24_max, True), "", "",
                )
            if st.hms_h1 == 0 and st.hms_h2_23 == 0 and st.hms_h2_o24 == 0:
                return (
                    "GTFS_OVER_24H_TIME", st.over24_max, True, True,
                    ("OVER24", "HHH:MM:SS", st.over24_max, True), "", "",
                )
            w_parts = [
                f"{c} with {w}-digit hour"
                for c, w in ((st.hms_h1, 1), (st.hms_h2_23 + st.hms_h2_o24, 2), (st.hms_h3_o24, 3))
                if c > 0
            ]
            lbl_v = f"H:MM:SS ({', '.join(w_parts)})"
            return "GTFS_OVER_24H_TIME", st.over24_max, False, True, ("OVER24", lbl_v, st.over24_max, False), "", ""
        if st.hms_h2_23 == nn_cnt:
            if not sec_col:
                return None
            return "HMS_TIME", st.min_hms, True, True, ("HMS", "HH:MM:SS", "", True), "", ""
        return (
            "HMS_TIME", st.min_hms, False, True,
            ("HMS", "H:MM:SS", f"{st.hms_h1} with 1-digit hour", False), "", "",
        )

    if st.ymd_cnt == nn_cnt and ("date" in cn or st.ymd_distinct >= 2):
        return "INT_YYYYMMDD", st.first_ymd, True, True, ("TEXT_YYYYMMDD", "YYYYMMDD", "", True), "", "TEXT_YYYYMMDD"
    if st.iso_d_cnt == nn_cnt:
        return "ISO_DATE", st.first_iso_d, True, True, ("ISO_DATE", "YYYY-MM-DD", "", True), "", "ISO_DATE"
    if st.iso_ts_cnt == nn_cnt:
        tz_same = st.its_min_tz == st.its_max_tz
        its_cmp = f"ISO_TS:{st.its_min_tz}" if tz_same else ""
        uniform_its = st.its_min_len == st.its_max_len and st.its_min_sep == st.its_max_sep and tz_same
        if uniform_its:
            b_len = st.its_min_len - 11 - len(st.its_min_tz)
            t_core = (
                "HH:MM" if b_len == 5 else (
                    "HH:MM:SS" if b_len == 8 else f"HH:MM:SS.{'f' * max(1, b_len - 9)}"
                )
            )
            its_lbl = f"YYYY-MM-DD{st.its_min_sep}{t_core}{st.its_min_tz}"
            return "ISO_TIMESTAMP", st.first_iso_ts, True, True, ("ISO_TIMESTAMP", its_lbl, "", True), "", its_cmp
        return (
            "ISO_TIMESTAMP", st.first_iso_ts, False, True,
            ("ISO_TIMESTAMP", "", "variable width/offset", True), "", its_cmp,
        )

    sl_tm = st.sl_t8 + st.sl_t7 + st.sl_t5 + st.sl_t4
    if st.dmy_cnt == nn_cnt and st.a_gt12 > 0 and st.b_gt12 == 0:
        samp_d = st.samp_sl_time or st.samp_sl_unpad or st.samp_sl_a12 or st.samp_sl
        return _resolve_sep_shape(
            "DMY_SLASH", "/", nn_cnt, st.sl_unpad, st.sl_lz,
            st.sl_t0, st.sl_t8, st.sl_t7, st.sl_t5, st.sl_t4, samp_d,
        )
    if st.mdy_cnt == nn_cnt and st.b_gt12 > 0 and st.a_gt12 == 0:
        samp_m = st.samp_sl_unpad or st.samp_sl_b12 or st.samp_sl
        return _resolve_sep_shape(
            "MDY_SLASH", "/", nn_cnt, st.sl_unpad, st.sl_lz,
            st.sl_t0, st.sl_t8, st.sl_t7, st.sl_t5, st.sl_t4, samp_m,
        )
    if st.dmy_cnt == nn_cnt and st.mdy_cnt == nn_cnt and st.a_gt12 == 0 and st.b_gt12 == 0:
        return _resolve_sep_shape(
            "AMBIGUOUS_SLASH", "/", nn_cnt, st.sl_unpad, st.sl_lz,
            st.sl_t0, st.sl_t8, st.sl_t7, st.sl_t5, st.sl_t4, st.samp_sl_unpad or st.samp_sl,
        )
    if st.sl_cnt == nn_cnt:
        sl_kw = "slash dates" if sl_tm == 0 else ("slash datetimes" if st.sl_t0 == 0 else "slash dates/datetimes")
        return (
            "MIXED", st.samp_sl_a12 or st.samp_sl, False, False, ("MIXED", "", "", False),
            f"{nn_cnt} non-empty {_row_word(nn_cnt)} match {sl_kw} "
            f"({st.a_gt12} day-first >12, {st.b_gt12} month-first >12)",
            "",
        )
    if st.dot_cnt == nn_cnt:
        return _resolve_sep_shape(
            "DMY_DOT", ".", nn_cnt, st.dot_unpad, st.dot_lz,
            st.dot_t0, st.dot_t8, st.dot_t7, st.dot_t5, st.dot_t4, st.first_dot,
        )

    eff_fy_d7 = st.fy_d7 if st.fy_d7_non_month > 0 else 0
    fy_tot = st.fy_s7 + eff_fy_d7 + st.fy_s9 + st.fy_d9
    if fy_tot == nn_cnt:
        fy_shapes = [
            (lbl, c) for lbl, c in (
                ("YYYY/YY", st.fy_s7), ("YYYY-YY", eff_fy_d7),
                ("YYYY/YYYY", st.fy_s9), ("YYYY-YYYY", st.fy_d9),
            )
            if c > 0
        ]
        if len(fy_shapes) == 1:
            return (
                "FISCAL_OR_RANGE_YEAR", st.first_fy, True, True,
                ("FISCAL_OR_RANGE_YEAR", fy_shapes[0][0], "", True), "", "",
            )
        fy_parts = [
            f"{c} {desc}" for desc, c in (
                ("7-char '/'", st.fy_s7), ("7-char '-'", eff_fy_d7),
                ("9-char '/'", st.fy_s9), ("9-char '-'", st.fy_d9),
            )
            if c > 0
        ]
        return (
            "MIXED", st.first_fy, False, False, ("MIXED", "", "", False),
            f"{nn_cnt} non-empty {_row_word(nn_cnt)} match fiscal/range years ({', '.join(fy_parts)})", "",
        )

    if (st.iso_d_cnt + st.iso_ts_cnt) == nn_cnt:
        return (
            "MIXED", st.first_iso_d or st.first_iso_ts, False, False, ("MIXED", "", "", False),
            f"{_rows_match_lbl(st.iso_d_cnt)} YYYY-MM-DD, {_rows_match_lbl(st.iso_ts_cnt)} ISO timestamp", "",
        )
    if nn_cnt >= 10:
        iso_mix_lbl = (
            "YYYY-MM-DD" if st.iso_ts_cnt == 0 else (
                "ISO timestamp" if st.iso_d_cnt == 0 else "ISO date/timestamp"
            )
        )
        is_dmy_pad = st.dmy_cnt == st.sl_cnt and st.a_gt12 > 0 and st.b_gt12 == 0 and st.sl_unpad == 0
        if is_dmy_pad and (st.sl_t8 == st.sl_cnt or sl_tm == 0):
            sl_lbl = "DD/MM/YYYY HH:MM:SS" if sl_tm > 0 else "DD/MM/YYYY"
        else:
            sl_lbl = "slash dates" if sl_tm == 0 else "slash dates/datetimes"
        dot_tm = st.dot_t8 + st.dot_t7 + st.dot_t5 + st.dot_t4
        dot_lbl = (
            "DD.MM.YYYY" if (st.dot_unpad == 0 and dot_tm == 0)
            else ("D.M.YYYY" if dot_tm == 0 else "dot dates/datetimes")
        )
        hms_lbl = (
            "HH:MM:SS" if (st.hms_h1 == 0 and st.hms_h3_o24 == 0)
            else ("HHH:MM:SS" if (st.hms_h1 == 0 and st.hms_h2_23 == 0 and st.hms_h2_o24 == 0) else "H:MM:SS")
        )
        cands_mix = (
            (st.iso_d_cnt + st.iso_ts_cnt, iso_mix_lbl, st.first_iso_d or st.first_iso_ts),
            (st.sl_cnt, sl_lbl, st.samp_sl),
            (st.dot_cnt, dot_lbl, st.first_dot),
            (st.ymd_cnt, "YYYYMMDD", st.first_ymd),
            (fy_tot, "fiscal/range years", st.first_fy),
            (hms_tot if (sec_col or o24_tot > 0) else 0, hms_lbl, st.min_hms),
        )
        best_c, best_lbl, best_samp = max(cands_mix, key=lambda item: item[0])
        if best_c * 10 >= nn_cnt * 9:
            return (
                "MIXED", best_samp, False, False, ("MIXED", "", "", False),
                f"{best_c}/{nn_cnt} non-empty {_row_word(nn_cnt)} match {best_lbl}", "",
            )
    return None


def _classify_text_date_pairs(
    cn: str,
    sec_col: str,
    pairs: Sequence[tuple[str, int]],
) -> _ResolvedDate | None:
    st = _DateStats()
    for s, cnt in pairs:
        st.nn_cnt += cnt
        if (mh := _HMS_RE.fullmatch(s)) is not None:
            hs, ms_h, ss_h = mh.group(1), mh.group(2), mh.group(3)
            hv = int(hs)
            if len(hs) == 1:
                st.hms_h1 += cnt
            elif len(hs) == 2:
                if hv <= 23:
                    st.hms_h2_23 += cnt
                else:
                    st.hms_h2_o24 += cnt
            else:
                st.hms_h3_o24 += cnt
            if not st.min_hms or s < st.min_hms:
                st.min_hms = s
            if hv >= 24:
                key_h = (hv, int(ms_h), int(ss_h))
                if key_h > st.over24_max_key:
                    st.over24_max_key = key_h
                    st.over24_max = s
            continue
        if (my := _YYYYMMDD_STR_RE.fullmatch(s)) is not None and _valid_ymd(
            int(my.group(1)), int(my.group(2)), int(my.group(3)),
        ):
            st.ymd_cnt += cnt
            st.ymd_distinct += 1
            st.first_ymd = st.first_ymd or s
            continue
        if (mid := _ISO_DATE_RE.fullmatch(s)) is not None and _valid_ymd(
            int(mid.group(1)), int(mid.group(2)), int(mid.group(3)),
        ):
            st.iso_d_cnt += cnt
            st.first_iso_d = st.first_iso_d or s
            continue
        if (
            (mits := _ISO_TS_RE.fullmatch(s)) is not None
            and (mits.group(9) in (None, "Z") or int(mits.group(9)[1:3]) <= 23)
            and int(mits.group(5)) <= 23
            and _valid_ymd(int(mits.group(1)), int(mits.group(2)), int(mits.group(3)))
        ):
            tz_g = mits.group(9) or ""
            sep_g = mits.group(4)
            ls = len(s)
            if st.iso_ts_cnt == 0:
                st.its_min_len = st.its_max_len = ls
                st.its_min_sep = st.its_max_sep = sep_g
                st.its_min_tz = st.its_max_tz = tz_g
            else:
                st.its_min_len = min(st.its_min_len, ls)
                st.its_max_len = max(st.its_max_len, ls)
                st.its_min_sep = min(st.its_min_sep, sep_g)
                st.its_max_sep = max(st.its_max_sep, sep_g)
                st.its_min_tz = min(st.its_min_tz, tz_g)
                st.its_max_tz = max(st.its_max_tz, tz_g)
            st.iso_ts_cnt += cnt
            st.first_iso_ts = st.first_iso_ts or s
            continue
        if (ms := _SLASH_DATE_RE.fullmatch(s)) is not None:
            sa, sb, sy, st_s = ms.group(1), ms.group(2), ms.group(3), ms.group(4) or ""
            a, b, y = int(sa), int(sb), int(sy)
            tm_ok = not st_s or int(st_s.split(":", 1)[0]) <= 23
            ok_d = tm_ok and _valid_ymd(y, b, a)
            ok_m = tm_ok and _valid_ymd(y, a, b)
            if ok_d or ok_m:
                st.sl_cnt += cnt
                st.samp_sl = st.samp_sl or s
                st.dmy_cnt += cnt * int(ok_d)
                st.mdy_cnt += cnt * int(ok_m)
                if a > 12:
                    st.a_gt12 += cnt
                    st.samp_sl_a12 = st.samp_sl_a12 or s
                if b > 12:
                    st.b_gt12 += cnt
                    st.samp_sl_b12 = st.samp_sl_b12 or s
                if st_s:
                    st.samp_sl_time = st.samp_sl_time or s
                if len(sa) == 1 or len(sb) == 1:
                    st.sl_unpad += cnt
                    st.samp_sl_unpad = st.samp_sl_unpad or s
                if (len(sa) == 2 and sa[0] == "0") or (len(sb) == 2 and sb[0] == "0"):
                    st.sl_lz += cnt
                lt = len(st_s)
                st.sl_t0 += cnt * int(lt == 0)
                st.sl_t8 += cnt * int(lt == 8)
                st.sl_t7 += cnt * int(lt == 7)
                st.sl_t5 += cnt * int(lt == 5)
                st.sl_t4 += cnt * int(lt == 4)
                continue
        if (
            (md := _DOT_DATE_RE.fullmatch(s)) is not None
            and (not md.group(4) or int(md.group(4).split(":", 1)[0]) <= 23)
            and _valid_ymd(int(md.group(3)), int(md.group(2)), int(md.group(1)))
        ):
            sa_d, sb_d, dt_s = md.group(1), md.group(2), md.group(4) or ""
            st.dot_cnt += cnt
            st.first_dot = st.first_dot or s
            st.dot_unpad += cnt * int(len(sa_d) == 1 or len(sb_d) == 1)
            st.dot_lz += cnt * int((len(sa_d) == 2 and sa_d[0] == "0") or (len(sb_d) == 2 and sb_d[0] == "0"))
            ldt = len(dt_s)
            st.dot_t0 += cnt * int(ldt == 0)
            st.dot_t8 += cnt * int(ldt == 8)
            st.dot_t7 += cnt * int(ldt == 7)
            st.dot_t5 += cnt * int(ldt == 5)
            st.dot_t4 += cnt * int(ldt == 4)
            continue
        if _valid_fy_str(s):
            st.first_fy = st.first_fy or s
            st.fy_s7 += cnt * int(len(s) == 7 and s[4] == "/")
            if len(s) == 7 and s[4] == "-":
                st.fy_d7 += cnt
                if not (1 <= int(s[5:7]) <= 12):
                    st.fy_d7_non_month += cnt
            st.fy_s9 += cnt * int(len(s) == 9 and s[4] == "/")
            st.fy_d9 += cnt * int(len(s) == 9 and s[4] == "-")
    return _resolve_date_stats(cn, sec_col, st)


def _verify_high_card_text_date_sql(
    qb: _QueryBudget,
    st_tbl: SessionTable,
    col_name: str,
    sec_col: str,
) -> tuple[int, bool, _ResolvedDate] | None:
    qc = _quote(col_name)
    qtbl = _quote(st_tbl.sql_name)
    ymd_iso = _sql_valid_ymd_expr(
        "CAST(substr(s,1,4) AS INT)", "CAST(substr(s,6,2) AS INT)", "CAST(substr(s,9,2) AS INT)",
    )
    ymd_8 = _sql_valid_ymd_expr(
        "CAST(substr(s,1,4) AS INT)", "CAST(substr(s,5,2) AS INT)", "CAST(substr(s,7,2) AS INT)",
    )
    ymd_d = _sql_valid_ymd_expr("CAST(sy AS INT)", "CAST(sb AS INT)", "CAST(sa AS INT)")
    ymd_m = _sql_valid_ymd_expr("CAST(sy AS INT)", "CAST(sa AS INT)", "CAST(sb AS INT)")
    c_z = "substr(tl,-1,1)='Z'"
    c_6 = "(length(tl)>=6 AND substr(tl,-6,6) GLOB '[+-][0-2][0-9]:[0-5][0-9]' AND CAST(substr(tl,-5,2) AS INT)<=23)"
    c_5 = "(length(tl)>=5 AND substr(tl,-5,5) GLOB '[+-][0-2][0-9][0-5][0-9]' AND CAST(substr(tl,-4,2) AS INT)<=23)"
    o24_e = (
        "((s GLOB '[0-9][0-9]:[0-5][0-9]:[0-5][0-9]' AND CAST(s AS INT)>=24) "
        "OR s GLOB '[1-9][0-9][0-9]:[0-5][0-9]:[0-5][0-9]')"
    )
    hms_e = (
        f"(s GLOB '[0-9]:[0-5][0-9]:[0-5][0-9]' "
        f"OR (s GLOB '[0-2][0-9]:[0-5][0-9]:[0-5][0-9]' AND CAST(s AS INT)<=23) OR {o24_e})"
    )
    fy_s7_e = (
        "(s GLOB '[12][0-9][0-9][0-9]/[0-9][0-9]' AND substr(s,1,2) IN ('19','20') "
        "AND CAST(substr(s,6,2) AS INT)=((CAST(s AS INT)+1)%100))"
    )
    fy_d7_e = (
        "(s GLOB '[12][0-9][0-9][0-9]-[0-9][0-9]' AND substr(s,1,2) IN ('19','20') "
        "AND CAST(substr(s,6,2) AS INT)=((CAST(s AS INT)+1)%100))"
    )
    fy_s9_e = (
        "(s GLOB '[12][0-9][0-9][0-9]/[12][0-9][0-9][0-9]' AND substr(s,1,2) IN ('19','20') "
        "AND substr(s,6,2) IN ('19','20') AND CAST(substr(s,6,4) AS INT)-CAST(s AS INT) BETWEEN 0 AND 20)"
    )
    fy_d9_e = (
        "(s GLOB '[12][0-9][0-9][0-9]-[12][0-9][0-9][0-9]' AND substr(s,1,2) IN ('19','20') "
        "AND substr(s,6,2) IN ('19','20') AND CAST(substr(s,6,4) AS INT)-CAST(s AS INT) BETWEEN 0 AND 20)"
    )
    is_fy_e = f"({fy_s7_e} OR {fy_d7_e} OR {fy_s9_e} OR {fy_d9_e})"
    sql = (
        f"WITH m AS ("
        f"SELECT raw_s, s, instr(s,' ') AS sp, substr(s,17) AS tl, "
        f"(CASE WHEN instr(s,' ')>0 THEN substr(s,1,instr(s,' ')-1) ELSE s END) AS dp, "
        f"(CASE WHEN instr(s,' ')>0 THEN substr(s,instr(s,' ')+1) ELSE '' END) AS tm "
        f"FROM (SELECT {qc} AS raw_s, trim({qc}) AS s FROM {qtbl} WHERE {qc} IS NOT NULL) WHERE s!=''"
        f"), d AS ("
        f"SELECT raw_s, s, sp, tm, tl, (instr(dp,'/')>0 AND instr(dp,'.')=0) AS is_sl, "
        f"(instr(dp,'.')>0 AND instr(dp,'/')=0) AS is_dt, replace(dp,'.','/') AS nd, "
        f"(CASE WHEN {c_z} THEN substr(tl,1,length(tl)-1) WHEN {c_6} THEN substr(tl,1,length(tl)-6) "
        f"WHEN {c_5} THEN substr(tl,1,length(tl)-5) ELSE tl END) AS bd, "
        f"(CASE WHEN {c_z} THEN 'Z' WHEN {c_6} THEN substr(tl,-6,6) WHEN {c_5} THEN substr(tl,-5,5) ELSE '' END) AS tz "
        f"FROM m"
        f"), p AS ("
        f"SELECT raw_s, s, sp, is_sl, is_dt, bd, tz, "
        f"substr(nd,1,instr(nd,'/')-1) AS sa, "
        f"substr(substr(nd,instr(nd,'/')+1),1,instr(substr(nd,instr(nd,'/')+1),'/')-1) AS sb, "
        f"substr(substr(nd,instr(nd,'/')+1),instr(substr(nd,instr(nd,'/')+1),'/')+1) AS sy, "
        f"(CASE WHEN sp=0 THEN 0 WHEN tm GLOB '[0-2][0-9]:[0-5][0-9]:[0-5][0-9]' AND CAST(tm AS INT)<=23 THEN 8 "
        f"WHEN tm GLOB '[0-9]:[0-5][0-9]:[0-5][0-9]' THEN 7 "
        f"WHEN tm GLOB '[0-2][0-9]:[0-5][0-9]' AND CAST(tm AS INT)<=23 THEN 5 "
        f"WHEN tm GLOB '[0-9]:[0-5][0-9]' THEN 4 ELSE -1 END) AS tk, "
        f"(length(s)>=16 AND substr(s,1,16) GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9][T ][0-2][0-9]:[0-5][0-9]' "
        f"AND CAST(substr(s,12,2) AS INT)<=23 AND {ymd_iso} AND (bd='' OR bd GLOB ':[0-5][0-9]' "
        f"OR (length(bd)>=5 AND substr(bd,1,4) GLOB ':[0-5][0-9].' AND NOT (substr(bd,5) GLOB '*[^0-9]*')))) AS its, "
        f"(s GLOB '[12][0-9][0-9][0-9][0-1][0-9][0-3][0-9]' "
        f"AND substr(s,1,2) IN ('19','20','21') AND {ymd_8}) AS ymd8, "
        f"(s GLOB '[12][0-9][0-9][0-9]-[0-1][0-9]-[0-3][0-9]' AND {ymd_iso}) AS isod "
        f"FROM d"
        f"), q AS ("
        f"SELECT raw_s, s, tk, its, tz, ymd8, isod, is_sl, is_dt, sa, sb, "
        f"(tk>=0 AND length(sa) BETWEEN 1 AND 2 AND length(sb) BETWEEN 1 AND 2 "
        f"AND NOT (sa GLOB '*[^0-9]*') AND NOT (sb GLOB '*[^0-9]*') AND sy GLOB '[12][0-9][0-9][0-9]') AS hd, "
        f"{ymd_d} AS vd, {ymd_m} AS vm FROM p"
        f") SELECT COUNT(*), SUM(raw_s != s), "
        f"MAX(CASE WHEN {o24_e} THEN printf('%03d:%s',CAST(s AS INT),substr(s,instr(s,':')+1)) END), "
        f"MIN(CASE WHEN {hms_e} THEN s END), "
        f"MIN(CASE WHEN ymd8 THEN s END), MAX(CASE WHEN ymd8 THEN s END), "
        f"MIN(CASE WHEN isod THEN s END), MIN(CASE WHEN its THEN s END), "
        f"MIN(CASE WHEN its THEN length(s) END), MAX(CASE WHEN its THEN length(s) END), "
        f"MIN(CASE WHEN its THEN substr(s,11,1) END), MAX(CASE WHEN its THEN substr(s,11,1) END), "
        f"MIN(CASE WHEN its THEN tz END), MAX(CASE WHEN its THEN tz END), "
        f"MIN(CASE WHEN is_sl AND hd AND (vd OR vm) THEN s END), "
        f"MIN(CASE WHEN is_sl AND hd AND (vd OR vm) AND (length(sa)=1 OR length(sb)=1) THEN s END), "
        f"MIN(CASE WHEN is_sl AND hd AND (vd OR vm) AND tk>0 THEN s END), "
        f"MIN(CASE WHEN is_dt AND hd AND vd THEN s END), "
        f"MIN(CASE WHEN {is_fy_e} THEN s END), "
        f"SUM(s GLOB '[0-9]:[0-5][0-9]:[0-5][0-9]'), "
        f"SUM(s GLOB '[0-2][0-9]:[0-5][0-9]:[0-5][0-9]' AND CAST(s AS INT)<=23), "
        f"SUM(s GLOB '[0-9][0-9]:[0-5][0-9]:[0-5][0-9]' AND CAST(s AS INT)>=24), "
        f"SUM(s GLOB '[1-9][0-9][0-9]:[0-5][0-9]:[0-5][0-9]'), "
        f"SUM(ymd8), SUM(isod), SUM(its), "
        f"SUM(is_sl AND hd AND (vd OR vm)), "
        f"SUM(is_sl AND hd AND vd), SUM(is_sl AND hd AND vm), "
        f"SUM(is_sl AND hd AND (vd OR vm) AND CAST(sa AS INT)>12), "
        f"SUM(is_sl AND hd AND (vd OR vm) AND CAST(sb AS INT)>12), "
        f"SUM(is_sl AND hd AND (vd OR vm) AND (length(sa)=1 OR length(sb)=1)), "
        f"SUM(is_sl AND hd AND (vd OR vm) AND ((length(sa)=2 AND sa LIKE '0%') OR (length(sb)=2 AND sb LIKE '0%'))), "
        f"SUM(is_sl AND hd AND (vd OR vm) AND tk=0), SUM(is_sl AND hd AND (vd OR vm) AND tk=8), "
        f"SUM(is_sl AND hd AND (vd OR vm) AND tk=7), SUM(is_sl AND hd AND (vd OR vm) AND tk=5), "
        f"SUM(is_sl AND hd AND (vd OR vm) AND tk=4), "
        f"SUM(is_dt AND hd AND vd), SUM(is_dt AND hd AND vd AND (length(sa)=1 OR length(sb)=1)), "
        f"SUM(is_dt AND hd AND vd AND ((length(sa)=2 AND sa LIKE '0%') OR (length(sb)=2 AND sb LIKE '0%'))), "
        f"SUM(is_dt AND hd AND vd AND tk=0), SUM(is_dt AND hd AND vd AND tk=8), "
        f"SUM(is_dt AND hd AND vd AND tk=7), SUM(is_dt AND hd AND vd AND tk=5), SUM(is_dt AND hd AND vd AND tk=4), "
        f"SUM({fy_s7_e}), SUM({fy_d7_e}), "
        f"SUM({fy_d7_e} AND CAST(substr(s,6,2) AS INT) NOT BETWEEN 1 AND 12), "
        f"SUM({fy_s9_e}), SUM({fy_d9_e}) "
        f"FROM q"
    )
    row = qb.fetch_one(sql)
    if not qb.last_ok or not row or int(row[0] or 0) <= 0:
        return None
    nn_i = int(row[0])
    has_ws = int(row[1] or 0) > 0
    mx24_raw = str(row[2] or "")
    mx24_s = ""
    if mx24_raw:
        hv = int(mx24_raw[:3])
        mx24_s = f"{hv:03d}:{mx24_raw[4:]}" if hv >= 100 else f"{hv:02d}:{mx24_raw[4:]}"
    vals = [int(x or 0) for x in row[19:]]
    ds = _DateStats(
        nn_cnt=nn_i,
        hms_h1=vals[0], hms_h2_23=vals[1], hms_h2_o24=vals[2], hms_h3_o24=vals[3],
        over24_max=mx24_s, min_hms=str(row[3] or ""),
        ymd_cnt=vals[4], ymd_distinct=2 if (row[4] and row[4] != row[5]) else (1 if row[4] else 0),
        first_ymd=str(row[4] or ""),
        iso_d_cnt=vals[5], first_iso_d=str(row[6] or ""),
        iso_ts_cnt=vals[6], first_iso_ts=str(row[7] or ""),
        its_min_len=int(row[8] or 0), its_max_len=int(row[9] or 0),
        its_min_sep=str(row[10] or ""), its_max_sep=str(row[11] or ""),
        its_min_tz=str(row[12] or ""), its_max_tz=str(row[13] or ""),
        sl_cnt=vals[7], dmy_cnt=vals[8], mdy_cnt=vals[9], a_gt12=vals[10], b_gt12=vals[11],
        sl_unpad=vals[12], sl_lz=vals[13],
        sl_t0=vals[14], sl_t8=vals[15], sl_t7=vals[16], sl_t5=vals[17], sl_t4=vals[18],
        samp_sl=str(row[14] or ""), samp_sl_unpad=str(row[15] or ""), samp_sl_time=str(row[16] or ""),
        dot_cnt=vals[19], dot_unpad=vals[20], dot_lz=vals[21],
        dot_t0=vals[22], dot_t8=vals[23], dot_t7=vals[24], dot_t5=vals[25], dot_t4=vals[26],
        first_dot=str(row[17] or ""),
        fy_s7=vals[27], fy_d7=vals[28], fy_d7_non_month=vals[29], fy_s9=vals[30], fy_d9=vals[31],
        first_fy=str(row[18] or ""),
    )
    res_d = _resolve_date_stats(col_name.lower(), sec_col, ds)
    return (nn_i, has_ws, res_d) if res_d is not None else None


def _parse_int_part(v: object) -> int | None:
    s = str(v).strip() if isinstance(v, (int, str)) and not isinstance(v, bool) else ""
    return int(s) if s.isdigit() else None


def _format_date_group_note(
    sql_name: str,
    kind: str,
    shape_lbl: str,
    qual_str: str,
    entries: Sequence[tuple[str, str, str, str, int]],
    *,
    has_ws: bool = False,
) -> _NoteItem:
    cnames = tuple(cn for cn, _, _, _, _ in entries)
    cn0, samp0, iso0, _, nn0 = entries[0]
    single = len(cnames) == 1
    more_d = f" (+{len(cnames) - 5} more)" if len(cnames) > 5 else ""
    cols_s = f"`{cn0}`" if single else (", ".join(f"`{cn}`" for cn in cnames[:5]) + more_d)
    base_cnt = f"all {nn0} non-empty {_row_word(nn0)} match" if single else "all non-empty rows match"
    cnt_lbl = f"after trim, {base_cnt}" if has_ws else base_cnt
    ws_sfx = "; has leading/trailing whitespace" if has_ws else ""
    iso_c = ", ".join(f"`{ic}`" for _, _, ic, _, _ in entries[:5] if ic)
    sec_c = ", ".join(f"`{sc}`" for _, _, _, sc, _ in entries[:5] if sc)
    note_cols = (*cnames, *(sc for _, _, _, sc, _ in entries if sc), *(ic for _, _, ic, _, _ in entries if ic))
    lit0 = _sql_lit(samp0)
    sec_sfx = f"; companion {sec_c} [s] is INTEGER" if sec_c else ""
    if kind == "INT_YYYYMMDD_INT":
        sfx = f"; companion {iso_c} holds YYYY-MM-DD" if iso0 else ""
        return _NoteItem(
            76, f"- {sql_name}: {cols_s} INTEGER: {cnt_lbl} YYYYMMDD (e.g. {samp0}{sfx}).",
            "dates", sql_name, note_cols, verified=True,
        )
    if kind == "OVER24":
        prio_o = 84 if sec_c else 78
        max_lit = _sql_lit(qual_str or samp0)
        return _NoteItem(
            prio_o,
            f"- {sql_name}: {cols_s} TEXT: {cnt_lbl} {shape_lbl} up to {max_lit} (>= '24:00:00'){ws_sfx}{sec_sfx}.",
            "dates", sql_name, note_cols, verified=True,
        )
    if kind == "HMS":
        if qual_str:
            return _NoteItem(
                78,
                f"- {sql_name}: {cols_s} TEXT: {cnt_lbl} {shape_lbl} ({qual_str}; e.g. {lit0}{ws_sfx}){sec_sfx}.",
                "dates", sql_name, note_cols, verified=True,
            )
        return _NoteItem(
            78 if has_ws else 62, f"- {sql_name}: {cols_s} TEXT: {cnt_lbl} {shape_lbl}{ws_sfx}{sec_sfx}.",
            "dates", sql_name, note_cols, verified=True,
        )
    if kind == "TEXT_YYYYMMDD":
        sfx = f"; companion {iso_c} holds YYYY-MM-DD" if iso0 else ""
        return _NoteItem(
            75, f"- {sql_name}: {cols_s} TEXT: {cnt_lbl} YYYYMMDD (e.g. {lit0}{ws_sfx}{sfx}).",
            "dates", sql_name, note_cols, verified=True,
        )
    if kind == "ISO_DATE":
        return _NoteItem(
            78 if has_ws else 58, f"- {sql_name}: {cols_s} TEXT: {cnt_lbl} YYYY-MM-DD (e.g. {lit0}{ws_sfx}).",
            "dates", sql_name, note_cols, verified=True,
        )
    if kind == "ISO_TIMESTAMP":
        its_head = f"{shape_lbl}, " if shape_lbl else f"{qual_str}, "
        raw10 = "" if has_ws else "first 10 chars YYYY-MM-DD, "
        return _NoteItem(
            78 if has_ws else 70,
            f"- {sql_name}: {cols_s} TEXT: {cnt_lbl} ISO timestamp ({its_head}{raw10}e.g. {lit0}{ws_sfx}).",
            "dates", sql_name, note_cols, verified=True,
        )
    if kind == "FISCAL_OR_RANGE_YEAR":
        return _NoteItem(
            78 if has_ws else 73,
            f"- {sql_name}: {cols_s} TEXT: {cnt_lbl} fiscal/range years {shape_lbl} (e.g. {lit0}{ws_sfx}).",
            "dates", sql_name, note_cols, verified=True,
        )
    iso_part = f"; companion {iso_c} holds YYYY-MM-DD" if iso0 else ""
    prio_s = 87 if "0 with leading zero" in qual_str else 85
    mid_s = f"({qual_str}; e.g. {lit0}{ws_sfx})" if qual_str else f"(e.g. {lit0}{ws_sfx})"
    return _NoteItem(
        prio_s,
        f"- {sql_name}: {cols_s} TEXT: {cnt_lbl} {shape_lbl} {mid_s}{iso_part}.",
        "dates", sql_name, note_cols, verified=True,
    )


def _detect_dates(
    qb: _QueryBudget,
    st: SessionTable,
    col_values: Sequence[Sequence[object]],
    is_complete: bool,
) -> tuple[tuple[dict[str, object], ...], tuple[tuple[str, ...], ...], dict[str, str], list[_NoteItem]]:
    lex = _lexicon()
    cols = st.meta.columns
    qtbl = _quote(st.sql_name)
    col_by_low = {c.name.lower(): c.name for c in cols}
    col_idx_by_low = {c.name.lower(): i for i, c in enumerate(cols)}
    date_facts: list[dict[str, object]] = []
    date_cmp_map: dict[str, str] = {}
    notes: list[_NoteItem] = []

    cand_triples: list[tuple[int, int, int]] = []
    for y_k, m_k, d_k in lex.split_date_triples:
        if y_k in col_idx_by_low and m_k in col_idx_by_low and d_k in col_idx_by_low:
            yi, mi, di = col_idx_by_low[y_k], col_idx_by_low[m_k], col_idx_by_low[d_k]
            yv = [x for v in col_values[yi] if (x := _parse_int_part(v)) is not None]
            mv = [x for v in col_values[mi] if (x := _parse_int_part(v)) is not None]
            dv = [x for v in col_values[di] if (x := _parse_int_part(v)) is not None]
            if (
                yv and mv and dv
                and len(yv) == sum(1 for v in col_values[yi] if v is not None and str(v).strip())
                and len(mv) == sum(1 for v in col_values[mi] if v is not None and str(v).strip())
                and len(dv) == sum(1 for v in col_values[di] if v is not None and str(v).strip())
                and all(1800 <= x <= 2200 for x in yv)
                and all(1 <= x <= 12 for x in mv)
                and all(1 <= x <= 31 for x in dv)
                and all(
                    _valid_ymd(yp, mp, dp)
                    for vy, vm, vd in zip(col_values[yi], col_values[mi], col_values[di])
                    if (yp := _parse_int_part(vy)) is not None
                    and (mp := _parse_int_part(vm)) is not None
                    and (dp := _parse_int_part(vd)) is not None
                )
            ):
                cand_triples.append((yi, mi, di))

    split_found: list[tuple[str, ...]] = []
    split_member_cols: set[str] = set()
    if cand_triples:
        if is_complete:
            verified_triples = cand_triples
        else:
            sp_exprs: list[str] = []
            for yi, mi, di in cand_triples:
                qy, qm, qd = _quote(cols[yi].name), _quote(cols[mi].name), _quote(cols[di].name)
                sy, sm, sd = f"trim(CAST({qy} AS TEXT))", f"trim(CAST({qm} AS TEXT))", f"trim(CAST({qd} AS TEXT))"
                ny = f"({qy} IS NOT NULL AND {sy} != '')"
                nm = f"({qm} IS NOT NULL AND {sm} != '')"
                nd = f"({qd} IS NOT NULL AND {sd} != '')"
                v_ymd = _sql_valid_ymd_expr(
                    f"CAST({sy} AS INTEGER)", f"CAST({sm} AS INTEGER)", f"CAST({sd} AS INTEGER)",
                )
                bad_y = f"({sy} GLOB '*[^0-9]*' OR CAST({sy} AS INTEGER) NOT BETWEEN 1800 AND 2200)"
                bad_m = f"({sm} GLOB '*[^0-9]*' OR CAST({sm} AS INTEGER) NOT BETWEEN 1 AND 12)"
                bad_d = f"({sd} GLOB '*[^0-9]*' OR CAST({sd} AS INTEGER) NOT BETWEEN 1 AND 31)"
                sp_exprs.extend((
                    f"COUNT({qy}) + COUNT({qm}) + COUNT({qd})",
                    f"SUM(CASE WHEN {ny} AND {bad_y} THEN 1 ELSE 0 END)",
                    f"SUM(CASE WHEN {nm} AND {bad_m} THEN 1 ELSE 0 END)",
                    f"SUM(CASE WHEN {nd} AND {bad_d} THEN 1 ELSE 0 END)",
                    f"SUM(CASE WHEN {ny} AND {nm} AND {nd} AND NOT {v_ymd} THEN 1 ELSE 0 END)",
                ))
            sp_row = qb.fetch_one(f"SELECT {', '.join(sp_exprs)} FROM {qtbl}")
            verified_triples = [
                cand_triples[k]
                for k in range(len(cand_triples) if (qb.last_ok and sp_row) else 0)
                if int(sp_row[k * 5] or 0) > 0
                and all(int(sp_row[k * 5 + j] or 0) == 0 for j in (1, 2, 3, 4))
            ]
        for yi, mi, di in verified_triples:
            triple = (cols[yi].name, cols[mi].name, cols[di].name)
            split_found.append(triple)
            split_member_cols.update(triple)
            notes.append(_NoteItem(
                80,
                f"- {st.sql_name}: date parts are stored in columns `({', '.join(triple)})`.",
                category="dates",
                table=st.sql_name,
                columns=triple,
                verified=True,
            ))

    int_cands: list[tuple[int, ColumnMeta, bool, list[int]]] = []
    text_cands_d: list[tuple[int, ColumnMeta, str, str, str, list[str]]] = []

    for i, c in enumerate(cols):
        cn = c.name.lower()
        if (
            cn in lex.geom_skip_cols
            or cn == "_block"
            or c.name in split_member_cols
            or cn.endswith(("_iso", "_sec"))
            or _is_coord_like(cn)
            or c.sql_type == "REAL"
        ):
            continue
        iso_col = col_by_low.get(f"{cn}_iso", "")
        iso_shown = iso_col if (iso_col and iso_col not in st.meta.title) else ""
        sec_col = col_by_low.get(f"{cn}_sec", "")
        vals_i = col_values[i]

        if c.sql_type == "INTEGER":
            ints = [int(v) for v in vals_i if isinstance(v, int) and not isinstance(v, bool)]
            valid_i = [
                x for x in ints
                if 19000101 <= x <= 21991231 and _valid_ymd(x // 10000, (x // 100) % 100, x % 100)
            ]
            date_named = "date" in cn or cn.endswith(("_dt", "_on")) or bool(iso_col)
            if valid_i and len(valid_i) * 2 >= len(ints) and (date_named or len(set(valid_i)) >= 2):
                int_cands.append((i, c, date_named, ints))
            continue

        clean_strs = [
            s for v in vals_i
            if v is not None and (s := str(v).strip()) and not _is_text_null_marker(s)
        ]
        if not clean_strs and not is_complete and (
            "date" in cn
            or cn in (lex.start_date_names | lex.end_date_names)
            or cn.endswith(("_dt", "_on", *lex.start_date_suffixes, *lex.end_date_suffixes))
        ):
            qcol = _quote(c.name)
            sp_rows = qb.fetch_all(
                f"SELECT {qcol} FROM {qtbl} WHERE {qcol} IS NOT NULL AND trim({qcol}) != '' LIMIT 20",
            )
            if qb.last_ok:
                clean_strs = [
                    s for (rv,) in sp_rows
                    if rv is not None and (s := str(rv).strip()) and not _is_text_null_marker(s)
                ]
        if clean_strs and _has_date_sample_signal(clean_strs):
            text_cands_d.append((i, c, iso_col, iso_shown, sec_col, clean_strs))

    grouped_dates: dict[tuple[str, str, str, bool, bool], list[tuple[str, str, str, str, int]]] = {}

    if int_cands:
        if is_complete:
            int_stats = [
                (
                    len(ints),
                    len(vi := [
                        x for x in ints
                        if 19000101 <= x <= 21991231
                        and _valid_ymd(x // 10000, (x // 100) % 100, x % 100)
                    ]),
                    min(vi),
                    max(vi),
                )
                for _, _, _, ints in int_cands
            ]
        else:
            i_exprs: list[str] = []
            for _, ic, _, _ in int_cands:
                qic = _quote(ic.name)
                v_ie = (
                    f"(typeof({qic}) = 'integer' AND {qic} BETWEEN 19000101 AND 21991231 "
                    f"AND {_sql_valid_ymd_expr(f'({qic} / 10000)', f'(({qic} / 100) % 100)', f'({qic} % 100)')})"
                )
                i_exprs.extend((
                    f"COUNT({qic})",
                    f"SUM(CASE WHEN {v_ie} THEN 1 ELSE 0 END)",
                    f"MIN(CASE WHEN {v_ie} THEN {qic} END)",
                    f"MAX(CASE WHEN {v_ie} THEN {qic} END)",
                ))
            i_row = qb.fetch_one(f"SELECT {', '.join(i_exprs)} FROM {qtbl}")
            int_stats = [
                (
                    int(i_row[k * 4] or 0),
                    int(i_row[k * 4 + 1] or 0),
                    int(i_row[k * 4 + 2] or 0),
                    int(i_row[k * 4 + 3] or 0),
                )
                for k in range(len(int_cands) if (qb.last_ok and i_row) else 0)
            ]
        for (_, ic, date_named, ints), (nn_i, mc_i, mn_i, mx_i) in zip(int_cands, int_stats):
            ic_low = ic.name.lower()
            iso_col = col_by_low.get(f"{ic_low}_iso", "")
            iso_shown = iso_col if (iso_col and iso_col not in st.meta.title) else ""
            sample_s = str(
                next(
                    (
                        x for x in ints
                        if 19000101 <= x <= 21991231 and _valid_ymd(x // 10000, (x // 100) % 100, x % 100)
                    ),
                    mn_i,
                )
            )
            if nn_i > 0 and mc_i == nn_i and (date_named or mn_i != mx_i):
                date_cmp_map[ic.name] = "INT_YYYYMMDD"
                date_facts.append({
                    "column": ic.name,
                    "sql_type": "INTEGER",
                    "pattern": "INT_YYYYMMDD",
                    "sample": sample_s,
                    "lexical_order_safe": True,
                    "iso_column": iso_col,
                    "sec_column": "",
                    "all_match": True,
                    "verified": True,
                })
                grouped_dates.setdefault(("INT_YYYYMMDD_INT", "YYYYMMDD", "", bool(iso_shown), False), []).append(
                    (ic.name, sample_s, iso_shown, "", nn_i),
                )
            elif nn_i >= 10 and mc_i * 10 >= nn_i * 9 and date_named:
                date_facts.append({
                    "column": ic.name,
                    "sql_type": "INTEGER",
                    "pattern": "MIXED",
                    "sample": sample_s,
                    "lexical_order_safe": False,
                    "iso_column": iso_col,
                    "sec_column": "",
                    "all_match": False,
                    "verified": True,
                })
                notes.append(_NoteItem(
                    76,
                    f"- {st.sql_name}: `{ic.name}` INTEGER: {mc_i}/{nn_i} non-empty rows match YYYYMMDD.",
                    "dates", st.sql_name, (ic.name,), verified=True,
                ))

    resolved_text: list[tuple[ColumnMeta, str, str, str, int, bool, _ResolvedDate]] = []
    if text_cands_d:
        if is_complete:
            for idx_c, tc, iso_col, iso_shown, sec_col, _ in text_cands_d:
                counts_map: dict[str, int] = {}
                has_ws = False
                for v in col_values[idx_c]:
                    if v is not None:
                        raw_s = str(v)
                        if sv := raw_s.strip():
                            has_ws = has_ws or (raw_s != sv)
                            counts_map[sv] = counts_map.get(sv, 0) + 1
                nn_t = sum(counts_map.values())
                cls_r = _classify_text_date_pairs(tc.name.lower(), sec_col, list(counts_map.items()))
                if cls_r is not None:
                    resolved_text.append((tc, iso_col, iso_shown, sec_col, nn_t, has_ws, cls_r))
        else:
            chunk_sz = 3 if st.meta.row_count > 250_000 else 8
            grp_lim = _DATE_GROUP_LIMIT
            for off in range(0, len(text_cands_d), chunk_sz):
                batch_d = text_cands_d[off:off + chunk_sz]
                arms = [
                    f"SELECT {pos} AS ci, col, cnt FROM ("
                    f"SELECT {_quote(tc.name)} AS col, COUNT(*) AS cnt FROM {qtbl} "
                    f"WHERE {_quote(tc.name)} IS NOT NULL GROUP BY {_quote(tc.name)} LIMIT {grp_lim + 1})"
                    for pos, (_, tc, _, _, _, _) in enumerate(batch_d)
                ]
                u_rows = qb.fetch_all(" UNION ALL ".join(arms))
                if not qb.last_ok:
                    break
                by_pos: dict[int, list[tuple[object, int]]] = {pos: [] for pos in range(len(batch_d))}
                for ci_raw, val_raw, cnt_raw in u_rows:
                    by_pos[int(ci_raw)].append((val_raw, int(cnt_raw or 0)))  # type: ignore[arg-type]
                for pos, (_, tc, iso_col, iso_shown, sec_col, _) in enumerate(batch_d):
                    raw_list = by_pos[pos]
                    if len(raw_list) <= grp_lim:
                        merged_p: dict[str, int] = {}
                        has_ws = False
                        for rv, rc in raw_list:
                            raw_s = str(rv)
                            if sv := raw_s.strip():
                                has_ws = has_ws or (raw_s != sv)
                                merged_p[sv] = merged_p.get(sv, 0) + rc
                        nn_t = sum(merged_p.values())
                        cls_r = _classify_text_date_pairs(tc.name.lower(), sec_col, list(merged_p.items()))
                        if cls_r is not None:
                            resolved_text.append((tc, iso_col, iso_shown, sec_col, nn_t, has_ws, cls_r))
                    else:
                        hc_res = _verify_high_card_text_date_sql(qb, st, tc.name, sec_col)
                        if hc_res is not None:
                            nn_t, has_ws, cls_r = hc_res
                            resolved_text.append((tc, iso_col, iso_shown, sec_col, nn_t, has_ws, cls_r))

    for tc, iso_col, iso_shown, sec_col, nn_t, has_ws, (
        pat, samp, lex_safe, all_m, grp_spec, mix_prose, cmp_k,
    ) in resolved_text:
        eff_lex = lex_safe and not has_ws
        if all_m and cmp_k:
            date_cmp_map[tc.name] = cmp_k
        date_facts.append({
            "column": tc.name,
            "sql_type": "TEXT",
            "pattern": pat,
            "sample": samp,
            "lexical_order_safe": eff_lex,
            "iso_column": iso_col,
            "sec_column": sec_col if pat in ("GTFS_OVER_24H_TIME", "HMS_TIME") else "",
            "all_match": all_m,
            "verified": True,
        })
        if all_m:
            g_kind, g_lbl, g_qual, can_merge = grp_spec
            s_arg = sec_col if g_kind in ("OVER24", "HMS") else ""
            no_iso_grps = ("OVER24", "HMS", "ISO_DATE", "ISO_TIMESTAMP", "FISCAL_OR_RANGE_YEAR")
            i_arg = iso_shown if g_kind not in no_iso_grps else ""
            entry = (tc.name, samp, i_arg, s_arg, nn_t)
            if can_merge and not has_ws:
                grouped_dates.setdefault((g_kind, g_lbl, g_qual, bool(i_arg), bool(s_arg)), []).append(entry)
            else:
                notes.append(_format_date_group_note(st.sql_name, g_kind, g_lbl, g_qual, [entry], has_ws=has_ws))
        else:
            ws_mix = f"{mix_prose} after trim" if has_ws else mix_prose
            notes.append(_NoteItem(
                85,
                f"- {st.sql_name}: `{tc.name}` TEXT: {ws_mix}.",
                "dates", st.sql_name, (tc.name,), verified=True,
            ))

    for (kind, s_lbl, q_str, _, _), entries in grouped_dates.items():
        notes.append(_format_date_group_note(st.sql_name, kind, s_lbl, q_str, entries))

    return tuple(date_facts), tuple(split_found), date_cmp_map, notes


def _verify_proportion_scale(
    qb: _QueryBudget,
    st: SessionTable,
    c_idx: int,
    pct_100_idxs: Sequence[int],
    tol: float,
    *,
    cnt_v: int,
    max_v: float,
    sum_v: float,
) -> str:
    cols = st.meta.columns
    qtbl = _quote(st.sql_name)
    col_name = cols[c_idx].name
    qc = _quote(col_name)
    for pi in pct_100_idxs:
        qp = _quote(cols[pi].name)
        n_p, m_p = qb.fetch_one(
            f"SELECT COUNT(*), SUM(CASE WHEN ABS({qp} - 100.0 * {qc}) <= 0.5 THEN 1 ELSE 0 END) "
            f"FROM {qtbl} WHERE {qp} IS NOT NULL AND {qc} IS NOT NULL",
            default=(0, 0),
        )
        if qb.last_ok and int(n_p or 0) >= 2 and int(m_p or 0) == int(n_p or 0):
            return f"100 * `{col_name}` matches `{cols[pi].name}`"
    if cnt_v >= 2 and max_v < 1.0 and abs(sum_v - 1.0) <= max(tol, 0.02):
        return "table sum = 1.0"
    for gi, gc in enumerate(cols):
        if gi == c_idx or gc.name == "_row" or gc.sql_type not in ("TEXT", "INTEGER"):
            continue
        qg = _quote(gc.name)
        mn_s, mx_s, n_g, mn_c, mx_v = qb.fetch_one(
            f"SELECT MIN(s), MAX(s), COUNT(*), MIN(c), MAX(mx) FROM ("
            f"SELECT SUM({qc}) AS s, COUNT({qc}) AS c, MAX({qc}) AS mx "
            f"FROM {qtbl} WHERE {qg} IS NOT NULL AND {qc} IS NOT NULL GROUP BY {qg})",
            default=(0.0, 0.0, 0, 0, 1.0),
        )
        if (
            qb.last_ok
            and int(n_g or 0) >= 2
            and int(mn_c or 0) >= 2
            and mx_v is not None and float(mx_v) < 1.0
            and mn_s is not None and mx_s is not None
            and abs(float(mn_s) - 1.0) <= max(tol, 0.02)
            and abs(float(mx_s) - 1.0) <= max(tol, 0.02)
        ):
            return f"per-`{gc.name}` sums = 1.0"
    return ""


def _probe_wkt_col_sql(
    qb: _QueryBudget, qtbl: str, col_name: str, min_proj_coord: float,
) -> tuple[int, int, str, str, int, str, str, int] | None:
    qg = _quote(col_name)
    s = f"trim({qg})"
    u = f"upper({s})"
    sm = f"instr({s}, ';')"
    sv = f"substr({s}, 6, {sm} - 6)"
    cv = f"substr({s}, 5, {sm} - 5)"
    is_srid = f"({sm} > 6 AND substr({u}, 1, 5) = 'SRID=' AND NOT ({sv} GLOB '*[^0-9]*') AND {sv} != '0')"
    is_crs = f"({sm} > 5 AND substr({u}, 1, 4) = 'CRS=')"
    bd = f"(CASE WHEN {sm} > 0 AND substr({u}, 1, 5) = 'SRID=' THEN substr({s}, {sm} + 1) ELSE {s} END)"
    ap = f"ltrim(replace(substr({bd}, instr({bd}, '(')), '(', ' '))"
    ay = f"ltrim(substr({ap}, instr({ap}, ' ') + 1))"
    mc = float(min_proj_coord)
    xy_gt = (
        f"(instr({bd}, '(') > 0 AND (ABS(CAST({ap} AS REAL)) > {mc} "
        f"OR (instr({ap}, ' ') > 0 AND ABS(CAST({ay} AS REAL)) > {mc})))"
    )
    nb = f"(' ' || replace(replace(replace({bd}, '(', ' '), ',', ' '), '-', ' '))"
    md_gt = f"({nb} GLOB '* [1-9][0-9][0-9][0-9][0-9]*')" if mc <= 9999.0 else "0"
    bare_gt = f"(NOT {is_srid} AND NOT {is_crs} AND ({xy_gt} OR {md_gt}))"
    sc_e = f"CASE WHEN {is_srid} THEN {sv} END"
    cc_e = f"CASE WHEN {is_crs} THEN {cv} END"
    row = qb.fetch_one(
        f"SELECT COUNT(*), SUM(CASE WHEN {is_srid} THEN 1 ELSE 0 END), MIN({sc_e}), MAX({sc_e}), "
        f"SUM(CASE WHEN {is_crs} THEN 1 ELSE 0 END), MIN({cc_e}), MAX({cc_e}), "
        f"SUM(CASE WHEN {bare_gt} THEN 1 ELSE 0 END) "
        f"FROM {qtbl} WHERE {qg} IS NOT NULL AND {s} != ''",
        default=(0, 0, None, None, 0, None, None, 0),
    )
    nn_g = int(row[0] or 0)
    if not qb.last_ok or nn_g <= 0:
        return None
    return (
        nn_g,
        int(row[1] or 0), str(row[2] or ""), str(row[3] or ""),
        int(row[4] or 0), str(row[5] or ""), str(row[6] or ""),
        int(row[7] or 0),
    )


def _extract_row_unit_map(k_vals: Sequence[str], lex: _ShapeLexicon) -> dict[str, str]:
    rmap: dict[str, str] = {}
    for k_val in k_vals:
        m_u = _PAREN_UNIT_RE.search(k_val)
        if m_u is not None and (u_txt := _match_verified_unit(m_u.group(1), lex)):
            rmap[k_val] = u_txt
    return rmap


def _detect_units_and_spatial(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
    col_values: Sequence[Sequence[object]],
    is_complete: bool,
    *,
    tol: float = 0.01,
    table_sql_ok: bool = False,
    max_unit_values: int = 12,
    block_unit_conflict: bool = False,
) -> tuple[tuple[dict[str, object], ...], str, bool, tuple[str, ...], list[_NoteItem]]:
    lex = _lexicon()
    cols = st.meta.columns
    qtbl = _quote(st.sql_name)
    notes: list[_NoteItem] = []
    unit_facts: list[dict[str, object]] = []

    pct_scale_clauses: list[str] = []
    spatial_unit_clauses: list[str] = []
    prop_pending: list[tuple[int, ColumnMeta, int, float, float, float]] = []
    pct_100_idxs: list[int] = []
    base_verified = is_complete or table_sql_ok

    pct_cands: list[tuple[int, ColumnMeta, bool, bool, list[float]]] = []
    plain_unit_cols: list[ColumnMeta] = []

    for i, c in enumerate(cols):
        cn = c.name.lower()
        if cn == "_row" or cn.endswith("_sec"):
            continue
        if c.name in lex.spatial_metric_units:
            if base_verified:
                sp_unit, sp_clause = lex.spatial_metric_units[c.name]
                unit_facts.append({
                    "column": c.name,
                    "unit": sp_unit,
                    "scale": "",
                    "min_value": None,
                    "max_value": None,
                    "row_unit_map": {},
                    "verified": True,
                })
                spatial_unit_clauses.append(sp_clause)
            continue

        hdr_toks = set(tokenize_linking(f"{c.name} {c.original}"))
        own_hdr_pct = "%" in c.original or bool(hdr_toks & lex.explicit_pct_tokens)
        has_explicit_pct = own_hdr_pct or (c.unit.strip() == "%" and not block_unit_conflict)
        has_prop_tok = (
            not has_explicit_pct
            and not block_unit_conflict
            and bool(set(cn.split("_")) & lex.proportion_col_tokens)
        )
        if c.sql_type in ("INTEGER", "REAL") and (has_explicit_pct or has_prop_tok):
            nums = [
                float(v) for v in col_values[i]
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            ]
            if nums:
                pct_cands.append((i, c, has_explicit_pct, has_prop_tok, nums))
        elif (
            not block_unit_conflict
            and c.unit
            and c.unit not in ("comma_digits", "dot_digits")
            and c.sql_type in ("INTEGER", "REAL")
        ):
            plain_unit_cols.append(c)

    pct_stats: dict[str, tuple[int, float, float, float, int]] = {}
    if pct_cands:
        if is_complete:
            pct_stats = {
                c.name: (len(nums), min(nums), max(nums), math.fsum(nums), sum(1 for x in nums if 0.0 < x < 1.0))
                for _, c, _, _, nums in pct_cands
            }
        else:
            p_exprs: list[str] = []
            for _, c, _, _, _ in pct_cands:
                qc = _quote(c.name)
                p_exprs.extend((
                    f"COUNT({qc})", f"MIN({qc})", f"MAX({qc})", f"SUM({qc})",
                    f"SUM(CASE WHEN {qc} IS NOT NULL AND {qc} > 0.0 AND {qc} < 1.0 THEN 1 ELSE 0 END)",
                ))
            p_row = qb.fetch_one(f"SELECT {', '.join(p_exprs)} FROM {qtbl}")
            if qb.last_ok and p_row:
                base_verified = True
                for pos, (_, c, _, _, _) in enumerate(pct_cands):
                    cnt_p = int(p_row[pos * 5] or 0)
                    pct_stats[c.name] = (
                        cnt_p, float(p_row[pos * 5 + 1]), float(p_row[pos * 5 + 2]),
                        float(p_row[pos * 5 + 3] or 0.0), int(p_row[pos * 5 + 4] or 0),
                    )

    for i, c, has_explicit_pct, has_prop_tok, _ in pct_cands:
        if c.name not in pct_stats:
            continue
        cnt_v, min_v, max_v, sum_v, frac_cnt = pct_stats[c.name]
        if 0.0 <= min_v and 1.0 < max_v <= 100.0 and (has_explicit_pct or max_v >= 10.0):
            pct_100_idxs.append(i)
            mn_s = f"{round(min_v, 6):g}"
            mx_s = f"{round(max_v, 6):g}"
            pct_scale_clauses.append(f"`{c.name}` [%] has non-null values in [{mn_s}, {mx_s}]")
            unit_facts.append({
                "column": c.name,
                "unit": "%",
                "scale": "0_100",
                "min_value": round(min_v, 6),
                "max_value": round(max_v, 6),
                "row_unit_map": {},
                "verified": True,
            })
        elif has_prop_tok and 0.0 <= min_v and 0.0 < max_v <= 1.0 and frac_cnt >= 1:
            prop_pending.append((i, c, cnt_v, min_v, max_v, sum_v))
        elif not block_unit_conflict:
            unit_facts.append({
                "column": c.name,
                "unit": "%",
                "scale": "",
                "min_value": round(min_v, 6),
                "max_value": round(max_v, 6),
                "row_unit_map": {},
                "verified": True,
            })

    if plain_unit_cols and base_verified:
        for uc in plain_unit_cols:
            unit_facts.append({
                "column": uc.name,
                "unit": uc.unit,
                "scale": "",
                "min_value": None,
                "max_value": None,
                "row_unit_map": {},
                "verified": True,
            })

    for i, c, cnt_v, min_v, max_v, sum_v in prop_pending:
        proof_reason = _verify_proportion_scale(
            qb, st, i, pct_100_idxs, tol, cnt_v=cnt_v, max_v=max_v, sum_v=sum_v,
        )
        scale = "0_1" if proof_reason else ""
        if proof_reason:
            mn_p01 = f"{round(min_v, 6):g}"
            mx_p01 = f"{round(max_v, 6):g}"
            pct_scale_clauses.append(
                f"`{c.name}` has non-null values in [{mn_p01}, {mx_p01}] ({proof_reason})",
            )
        unit_facts.append({
            "column": c.name,
            "unit": "%",
            "scale": scale,
            "min_value": round(min_v, 6),
            "max_value": round(max_v, 6),
            "row_unit_map": {},
            "verified": True,
        })

    if pct_scale_clauses:
        shown_pct = "; ".join(pct_scale_clauses[:4])
        notes.append(_NoteItem(81, f"- {st.sql_name} numeric ranges: {shown_pct}.", verified=True))

    linfo = session.long_tables.get(st.sql_name)
    measure_cols_u = [c.name for c in cols if _is_additive_measure_col(c, session)]
    existing_unit_cols = {str(uf["column"]) for uf in unit_facts if uf.get("unit")}
    target_val_col = (
        linfo.value_cols[0] if (linfo is not None and len(linfo.value_cols) == 1)
        else (measure_cols_u[0] if (linfo is None and len(measure_cols_u) == 1) else "")
    )
    if target_val_col and target_val_col not in existing_unit_cols:
        cand_key_cols: list[tuple[str, Sequence[str], int, bool]] = []
        for i, c in enumerate(cols):
            if c.sql_type != "TEXT" or c.name in ("_row", "_block") or c.name.lower() in lex.geom_skip_cols:
                continue
            if is_complete:
                dvals = list(dict.fromkeys(str(v).strip() for v in col_values[i] if v is not None and str(v).strip()))
                if len(dvals) >= 2:
                    cand_key_cols.append((c.name, dvals, len(dvals), len(dvals) > max_unit_values))
            else:
                hint_vals = linfo.distinct_keys if (linfo is not None and c.name == linfo.key_col) else ()
                samp_u = list(dict.fromkeys(str(v).strip() for v in col_values[i] if v is not None and str(v).strip()))
                if not any(_PAREN_UNIT_RE.search(sv) is not None for sv in (*samp_u, *hint_vals)):
                    continue
                qc_u = _quote(c.name)
                u_rows = qb.fetch_all(
                    f"SELECT DISTINCT val FROM ("
                    f"SELECT trim({qc_u}) AS val FROM {qtbl} WHERE {qc_u} IS NOT NULL"
                    f") WHERE val != '' LIMIT ?",
                    (max_unit_values + 1,),
                )
                if not qb.last_ok:
                    continue
                base_verified = True
                dvals = [str(r[0]) for r in u_rows]
                if len(dvals) <= max_unit_values:
                    cand_key_cols.append((c.name, dvals, len(dvals), False))
                else:
                    all_u_rows = qb.fetch_all(
                        f"WITH d AS ("
                        f"SELECT DISTINCT trim({qc_u}) AS val FROM {qtbl} "
                        f"WHERE {qc_u} IS NOT NULL AND trim({qc_u}) != ''"
                        f") SELECT (SELECT COUNT(*) FROM d), val FROM d WHERE val GLOB '*(*)'",
                    )
                    if qb.last_ok and all_u_rows:
                        tot_d = int(all_u_rows[0][0] or 0)
                        paren_dvals = [str(r[1]) for r in all_u_rows]
                        cand_key_cols.append((c.name, paren_dvals, tot_d, True))
        if linfo is not None:
            cand_key_cols.sort(key=lambda item: 0 if item[0] == linfo.key_col else 1)
        for kcol_name, k_vals, tot_k_cnt, saturated_u in cand_key_cols:
            rmap = _extract_row_unit_map(k_vals, lex)
            if len(rmap) >= 2 and len(rmap) * 2 >= tot_k_cnt:
                unit_facts.append({
                    "column": target_val_col,
                    "unit": "varies_by_row",
                    "scale": "",
                    "min_value": None,
                    "max_value": None,
                    "row_unit_map": {} if saturated_u else rmap,
                    "verified": True,
                })
                if saturated_u:
                    cnt_u_s = (
                        f"{len(rmap)} distinct values with parenthesized units"
                        if len(rmap) == tot_k_cnt
                        else f"{len(rmap)}/{tot_k_cnt} distinct values carry parenthesized units"
                    )
                    notes.append(_NoteItem(
                        79,
                        f"- {st.sql_name} per-row units (`{kcol_name}`): {cnt_u_s}.",
                        verified=True,
                    ))
                else:
                    pairs_s = ", ".join(f"{_sql_lit(k)} -> {_sql_lit(u)}" for k, u in rmap.items())
                    notes.append(_NoteItem(
                        79,
                        f"- {st.sql_name} per-row units (`{kcol_name}`): {pairs_s}.",
                        verified=True,
                    ))
                break

    m_ctx = _CTX_CRS_TITLE_RE.search(st.meta.title)
    ctx_crs = m_ctx.group(1).strip() if m_ctx is not None else ""
    crs = ""
    crs_verified = False
    bare_proj_cols: list[str] = []
    min_proj_coord = session.spatial_bare_proj_min_coord

    for i, c in enumerate(cols):
        if c.sql_type != "TEXT":
            continue
        cn = c.name.lower()
        is_geom_name = cn in lex.geom_name_cols
        sample_strs = [str(v).strip() for v in col_values[i][:20] if v is not None and str(v).strip()]
        if not sample_strs or (not is_geom_name and not _WKT_TYPE_RE.match(sample_strs[0])):
            continue
        if is_complete:
            g_strs = [str(v).strip() for v in col_values[i] if v is not None and str(v).strip()]
            srid_ms = [_SRID_PREFIX_RE.match(gs) for gs in g_strs]
            crs_ms = [_CRS_PREFIX_RE.match(gs) for gs in g_strs]
            if (
                srid_ms and srid_ms[0] is not None and srid_ms[0].group(1) != "0"
                and all(m_i is not None and m_i.group(1) == srid_ms[0].group(1) for m_i in srid_ms)
            ):
                crs = crs or f"EPSG:{srid_ms[0].group(1)}"
                crs_verified = True
            elif (
                crs_ms and crs_ms[0] is not None
                and all(m_i is not None and m_i.group(1) == crs_ms[0].group(1) for m_i in crs_ms)
            ):
                crs = crs or _url_unquote(crs_ms[0].group(1))
                crs_verified = True
            elif not ctx_crs:
                for gs, ms_i, mc_i in zip(g_strs, srid_ms, crs_ms):
                    if (ms_i is not None and ms_i.group(1) != "0") or mc_i is not None:
                        continue
                    body = gs.split(";", 1)[1] if ms_i is not None else gs
                    coords = [abs(float(x)) for x in _WKT_NUM_RE.findall(body)[:8]]
                    if coords and max(coords) > min_proj_coord:
                        bare_proj_cols.append(c.name)
                        break
        else:
            wkt_stats = _probe_wkt_col_sql(qb, qtbl, c.name, min_proj_coord)
            if wkt_stats is None:
                continue
            base_verified = True
            nn_g, s_cnt, mn_s, mx_s, c_cnt, mn_c, mx_c, bare_cnt = wkt_stats
            if s_cnt == nn_g and mn_s and mn_s == mx_s:
                crs = crs or f"EPSG:{mn_s}"
                crs_verified = True
            elif c_cnt == nn_g and mn_c and mn_c == mx_c:
                crs = crs or _url_unquote(mn_c)
                crs_verified = True
            elif bare_cnt > 0 and not ctx_crs:
                bare_proj_cols.append(c.name)

    if not crs and ctx_crs and base_verified:
        crs = ctx_crs
        crs_verified = True
    col_idx_map = {c.name: i for i, c in enumerate(cols)}
    has_bbox = {"bbox_min_x", "bbox_max_x", "bbox_min_y", "bbox_max_y"} <= set(col_idx_map)
    if not crs and not bare_proj_cols and spatial_unit_clauses and has_bbox:
        if is_complete:
            valid_bb = 0
            bad_bb = False
            for vx0, vx1, vy0, vy1 in zip(
                col_values[col_idx_map["bbox_min_x"]],
                col_values[col_idx_map["bbox_max_x"]],
                col_values[col_idx_map["bbox_min_y"]],
                col_values[col_idx_map["bbox_max_y"]],
            ):
                if vx0 is None and vx1 is None and vy0 is None and vy1 is None:
                    continue
                if not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                    for v in (vx0, vx1, vy0, vy1)
                ):
                    bad_bb = True
                    break
                fx0, fx1, fy0, fy1 = float(vx0), float(vx1), float(vy0), float(vy1)  # type: ignore[arg-type]
                if not (-180.0 <= fx0 <= fx1 <= 180.0 and -90.0 <= fy0 <= fy1 <= 90.0):
                    bad_bb = True
                    break
                valid_bb += 1
            bbox_ok = valid_bb >= 1 and not bad_bb
        else:
            any_b = (
                "(bbox_min_x IS NOT NULL OR bbox_max_x IS NOT NULL "
                "OR bbox_min_y IS NOT NULL OR bbox_max_y IS NOT NULL)"
            )
            valid_b = (
                "(typeof(bbox_min_x) IN ('integer','real') AND typeof(bbox_max_x) IN ('integer','real') "
                "AND typeof(bbox_min_y) IN ('integer','real') AND typeof(bbox_max_y) IN ('integer','real') "
                "AND bbox_min_x >= -180.0 AND bbox_min_x <= bbox_max_x AND bbox_max_x <= 180.0 "
                "AND bbox_min_y >= -90.0 AND bbox_min_y <= bbox_max_y AND bbox_max_y <= 90.0)"
            )
            cnt_b, bad_b = qb.fetch_one(
                f"SELECT SUM(CASE WHEN {any_b} THEN 1 ELSE 0 END), "
                f"SUM(CASE WHEN {any_b} AND NOT {valid_b} THEN 1 ELSE 0 END) FROM {qtbl}",
                default=(0, 1),
            )
            bbox_ok = qb.last_ok and int(cnt_b or 0) >= 1 and int(bad_b or 0) == 0
        if bbox_ok:
            spatial_unit_clauses.append("bbox within [-180,180]×[-90,90]")

    if spatial_unit_clauses:
        crs_tag = f" ({crs})" if (crs and crs_verified) else ""
        notes.append(_NoteItem(
            74,
            f"- {st.sql_name} spatial units{crs_tag}: {'; '.join(spatial_unit_clauses)}.",
            verified=True,
        ))
    if bare_proj_cols:
        bcols_s = ", ".join(f"`{bc}`" for bc in bare_proj_cols)
        notes.append(_NoteItem(
            83,
            f"- {st.sql_name}: {bcols_s} holds bare projected WKT coordinates (> {int(min_proj_coord)}) "
            f"without an embedded SRID.",
            verified=True,
        ))

    tagged_units = [
        _NoteItem(
            it.priority, it.line, category="units", table=st.sql_name,
            columns=_extract_backtick_cols(it.line, st), verified=it.verified,
        )
        for it in notes
    ]
    return tuple(unit_facts), crs, crs_verified, tuple(bare_proj_cols), tagged_units


def _compress_int_spans(nums: Sequence[int], *, sep: str = "..", prefix: str = "") -> list[str]:
    spans: list[str] = []
    start = prev = nums[0]
    for y in nums[1:]:
        if y == prev + 1:
            prev = y
        else:
            spans.append(f"{prefix}{start}{sep}{prefix}{prev}" if prev > start else f"{prefix}{start}")
            start = prev = y
    spans.append(f"{prefix}{start}{sep}{prefix}{prev}" if prev > start else f"{prefix}{start}")
    return spans


def _resolve_wide_year_unit(
    grp_cols: Sequence[ColumnMeta],
    table_unit: str,
    *,
    single_group: bool,
    has_unit_conflict: bool,
) -> str:
    if has_unit_conflict:
        return ""
    col_units = [
        "" if c.unit in ("comma_digits", "dot_digits") else c.unit.strip()
        for c in grp_cols
    ]
    if all(col_units) and len(set(col_units)) == 1:
        return col_units[0]
    if not any(col_units) and single_group and table_unit not in ("", "comma_digits", "dot_digits"):
        return table_unit.strip()
    return ""


_ANNOT_SUFFIX_STEP_RE = re.compile(r"_(?:notes?(?:_\d+)+|footnote_\d+)$")
_PREFIX_YEAR_REST_RE = re.compile(r"^(?:(.+?)_)?((?:19|20)\d{2})_([a-z0-9_]+)$")


def _strip_year_annotation_suffix(col_name: str) -> str:
    annot_toks = _lexicon().year_annotation_tokens
    cur = col_name.lower()
    while True:
        nxt = _ANNOT_SUFFIX_STEP_RE.sub("", cur)
        if nxt != cur:
            cur = nxt
            continue
        r_idx = cur.rfind("_")
        if r_idx > 0 and cur[r_idx + 1:] in annot_toks:
            cur = cur[:r_idx]
            continue
        break
    return cur


def _is_valid_wide_year_text_cell(s: str, lex: _ShapeLexicon) -> tuple[bool, bool]:
    if _parse_measure_cell(s) is not None or lex.num_with_suffix_re.fullmatch(s) is not None:
        return True, False
    return (False, True) if _is_text_null_marker(s) else (False, False)


def _is_valid_wide_year_group(
    pfx: str,
    grp_cols: Sequence[ColumnMeta],
    col_idx: Mapping[str, int],
    col_values: Sequence[Sequence[object]],
    lex: _ShapeLexicon,
) -> bool:
    pfx_toks = [t for t in pfx.lower().split("_") if t]
    if pfx != "c" and bool(pfx_toks) and (
        pfx_toks[0] in lex.wide_year_skip_prefixes or pfx_toks[-1] in lex.wide_year_skip_prefixes
    ):
        return False
    all_text = all(c.sql_type == "TEXT" for c in grp_cols)
    grp_num = 0
    for c in grp_cols:
        if c.sql_type != "TEXT":
            continue
        tc_cells = [s for v in col_values[col_idx[c.name]] if v is not None and (s := str(v).strip())]
        tc_num = 0
        for s in tc_cells:
            is_num, is_mk = _is_valid_wide_year_text_cell(s, lex)
            if not is_num and not is_mk:
                return False
            tc_num += int(is_num)
        if all_text and tc_cells and tc_num == 0:
            return False
        grp_num += tc_num
    return not all_text or grp_num >= 1


def _verify_text_wide_year_cols_sql(
    qb: _QueryBudget,
    st: SessionTable,
    text_cols: Sequence[ColumnMeta],
    lex: _ShapeLexicon,
) -> set[str] | None:
    qtbl = _quote(st.sql_name)
    cnt_row = qb.fetch_one(f"SELECT {', '.join(f'COUNT({_quote(c.name)})' for c in text_cols)} FROM {qtbl}")
    if not qb.last_ok or not cnt_row:
        return None
    tot_by_col = {c.name: int(cnt_row[idx] or 0) for idx, c in enumerate(text_cols)}
    ok_names: set[str] = set()
    for off in range(0, len(text_cols), 8):
        batch = text_cols[off:off + 8]
        arms = [
            f"SELECT {pos} AS ci, val, cnt FROM ("
            f"SELECT trim({_quote(c.name)}) AS val, COUNT(*) AS cnt FROM {qtbl} "
            f"WHERE {_quote(c.name)} IS NOT NULL AND {_non_plain_num_glob_sql(_quote(c.name))} "
            f"GROUP BY trim({_quote(c.name)}) LIMIT 250)"
            for pos, c in enumerate(batch)
        ]
        u_rows = qb.fetch_all(" UNION ALL ".join(arms))
        if not qb.last_ok:
            return None
        by_pos: dict[int, list[tuple[str, int]]] = {pos: [] for pos in range(len(batch))}
        for ci_raw, val_raw, cnt_raw in u_rows:
            by_pos[int(ci_raw)].append((str(val_raw or ""), int(cnt_raw or 0)))  # type: ignore[arg-type]
        for pos, c in enumerate(batch):
            raw_list = by_pos[pos]
            if len(raw_list) >= 250:
                continue
            blank_c = sum(rc for rv, rc in raw_list if rv == "")
            np_pairs = [(rv, rc) for rv, rc in raw_list if rv != ""]
            ne_c = max(0, tot_by_col[c.name] - blank_c)
            fast_num = max(0, ne_c - sum(rc for _, rc in np_pairs))
            extra_num = 0
            bad_c = 0
            for rv, rc in np_pairs:
                is_num, is_mk = _is_valid_wide_year_text_cell(rv, lex)
                if is_num:
                    extra_num += rc
                elif not is_mk:
                    bad_c += rc
            if ne_c >= 1 and (fast_num + extra_num) >= 1 and bad_c == 0:
                ok_names.add(c.name)
    return ok_names


def _detect_layout_and_wide_years(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
    feed_helper_views: Sequence[str],
    *,
    is_complete: bool,
    table_sql_ok: bool,
    col_values: Sequence[Sequence[object]],
    skip_cols: set[str] | None = None,
    has_unit_conflict: bool = False,
) -> tuple[str, tuple[tuple[str, str, str, str], ...], bool, str, tuple[str, ...], list[_NoteItem]]:
    lex = _lexicon()
    cols = st.meta.columns
    col_idx = {c.name: idx for idx, c in enumerate(cols)}
    skip_set = skip_cols or set()
    notes: list[_NoteItem] = []
    linfo = session.long_tables.get(st.sql_name)
    wide_view_name = linfo.wide_view_name if linfo is not None else ""
    layout = f"long_{linfo.kind}" if linfo is not None else "regular"
    helper_list = list(dict.fromkeys([*feed_helper_views, *([wide_view_name] if wide_view_name else [])]))

    by_prefix: dict[str, list[tuple[int, ColumnMeta, bool]]] = {}
    extra_suffixed: dict[tuple[str, int], list[ColumnMeta]] = {}
    for c in cols:
        if c.name in ("_row", "_block") or c.name in skip_set or c.sql_type not in ("INTEGER", "REAL", "TEXT"):
            continue
        m = _WIDE_YEAR_COL_RE.fullmatch(c.name)
        if m is not None:
            by_prefix.setdefault(m.group(1) or "c", []).append((int(m.group(2)), c, False))
            continue
        stripped = _strip_year_annotation_suffix(c.name)
        if stripped != c.name.lower() and (ms := _WIDE_YEAR_COL_RE.fullmatch(stripped)) is not None:
            by_prefix.setdefault(ms.group(1) or "c", []).append((int(ms.group(2)), c, True))
            continue
        mr = _PREFIX_YEAR_REST_RE.fullmatch(c.name)
        if mr is not None:
            extra_suffixed.setdefault((mr.group(1) or "c", int(mr.group(2))), []).append(c)

    for (pfx, yr), c_list in extra_suffixed.items():
        if len(c_list) == 1 and len(by_prefix.get(pfx, ())) >= 2 and yr not in {y for y, _, _ in by_prefix[pfx]}:
            by_prefix[pfx].append((yr, c_list[0], True))

    cand_groups = [
        (pfx, items, sorted({y for y, _, _ in items}), [c for _, c, _ in items])
        for pfx, items in by_prefix.items()
        if len({y for y, _, _ in items}) >= 3
        and _is_valid_wide_year_group(pfx, [c for _, c, _ in items], col_idx, col_values, lex)
    ]
    txt_wy_cols = list({
        c.name: c for _, _, _, gcols in cand_groups for c in gcols if c.sql_type == "TEXT"
    }.values())
    if not is_complete and txt_wy_cols:
        ok_txt = _verify_text_wide_year_cols_sql(qb, st, txt_wy_cols, lex)
        if ok_txt is None:
            cand_groups = []
        else:
            cand_groups = [
                (pfx, items, yrs, gcols)
                for pfx, items, yrs, gcols in cand_groups
                if all(c.sql_type != "TEXT" or c.name in ok_txt for c in gcols)
            ]
            table_sql_ok = True
    wy_verified = bool(cand_groups) and (is_complete or table_sql_ok)

    wide_groups: list[tuple[str, str, str, str]] = []
    note_clauses: list[str] = []
    has_trap = False
    single_wy_grp = len(cand_groups) == 1
    for pfx, items, yrs, grp_cols in (cand_groups if wy_verified else ()):
        present_for_pfx = set(yrs) | {yr for (p2, yr) in extra_suffixed if p2 == pfx}
        annot_cols = sorted((y, c.name) for y, c, is_ann in items if is_ann)
        unit_s = _resolve_wide_year_unit(
            grp_cols, st.meta.unit, single_group=single_wy_grp, has_unit_conflict=has_unit_conflict,
        )
        min_y, max_y = yrs[0], yrs[-1]
        wide_groups.append((pfx, str(min_y), str(max_y), unit_s))
        missing = [y for y in range(min_y, max_y + 1) if y not in present_for_pfx]
        disp_pfx = "" if pfx == "c" else pfx
        present_spans = _compress_int_spans(yrs, sep="..", prefix="_" if disp_pfx else "")
        series_head = (
            f"{disp_pfx}{present_spans[0]}" + (
                ", " + ", ".join(present_spans[1:]) if len(present_spans) > 1 else ""
            )
            if disp_pfx else ", ".join(present_spans)
        )
        unit_tag = f" [{unit_s}]" if unit_s else ""
        has_trap = has_trap or bool(missing) or bool(annot_cols)
        miss_tag = f" (years {', '.join(_compress_int_spans(missing, sep='–'))} absent)" if missing else ""
        annot_tag = (
            f" (annotated: {', '.join(f'`{cn}`' for _, cn in annot_cols[:4])})" if annot_cols else ""
        )
        note_clauses.append(f"`{series_head}`{unit_tag}{miss_tag}{annot_tag}")

    if wide_groups and layout == "regular":
        layout = "wide_years"
    if note_clauses:
        notes.append(_NoteItem(
            85 if has_trap else 66,
            f"- {st.sql_name} wide year columns: {'; '.join(note_clauses[:4])}.",
            category="wide_years",
            table=st.sql_name,
            verified=True,
        ))

    return layout, tuple(wide_groups), bool(wide_groups), wide_view_name, tuple(helper_list), notes


def _is_label_companion_col(col: ColumnMeta) -> bool:
    if col.sql_type != "TEXT":
        return False
    lex = _lexicon()
    cn = col.name.lower()
    return cn in lex.label_col_exact or cn.endswith(lex.label_col_suffixes)


def _stem_before_suffix(col_name: str, suffixes: Sequence[str]) -> str:
    cn = col_name.lower()
    for sfx in suffixes:
        if cn.endswith(sfx) and len(cn) > len(sfx):
            return cn[:-len(sfx)]
    return ""


def _pairs_bijection_map(raw_pairs: Sequence[tuple[str, str]]) -> dict[str, str] | None:
    c_to_l: dict[str, str] = {}
    l_to_c: dict[str, str] = {}
    for cv, lv in raw_pairs:
        if (
            not cv
            or not lv
            or len(lv) > 64
            or cv == lv
            or c_to_l.setdefault(cv, lv) != lv
            or l_to_c.setdefault(lv, cv) != cv
        ):
            return None
    return c_to_l if raw_pairs else None


def _verify_code_label_pairs(
    qb: _QueryBudget,
    st: SessionTable,
    c_idx: int,
    l_idx: int,
    rows: Sequence[tuple[object, ...]],
    dvals: Sequence[str],
    is_complete: bool,
) -> list[list[str]] | None:
    samp_pairs = [
        (sc, sl)
        for r in rows
        for sc, sl in [(
            str(r[c_idx]).strip() if r[c_idx] is not None else "",
            str(r[l_idx]).strip() if r[l_idx] is not None else "",
        )]
        if sc or sl
    ]
    c_map = _pairs_bijection_map(samp_pairs)
    if c_map is None:
        return None
    if not is_complete:
        qc = _quote(st.meta.columns[c_idx].name)
        ql = _quote(st.meta.columns[l_idx].name)
        k_pairs = len(dvals)
        db_rows = qb.fetch_all(
            f"SELECT DISTINCT trim(CAST(COALESCE({qc}, '') AS TEXT)), trim(COALESCE({ql}, '')) "
            f"FROM {_quote(st.sql_name)} "
            f"WHERE ({qc} IS NOT NULL AND trim(CAST({qc} AS TEXT)) != '') "
            f"OR ({ql} IS NOT NULL AND trim({ql}) != '') LIMIT ?",
            (k_pairs + 1,),
        )
        if not qb.last_ok or len(db_rows) > k_pairs:
            return None
        full_pairs = [(str(rc), str(rl)) for rc, rl in db_rows]
        c_map = _pairs_bijection_map(full_pairs)
        if c_map is None:
            return None
    return [[dv, c_map[dv]] for dv in dvals] if all(dv in c_map for dv in dvals) else None


def _detect_code_domains(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
    rows: Sequence[tuple[object, ...]],
    col_values: Sequence[Sequence[object]],
    is_complete: bool,
    *,
    unique_key_cols: Sequence[str],
    many_to_one_cols: set[str],
    date_cols: set[str],
    split_cols: set[str],
    null_marker_cols: set[str],
    total_cols: set[str],
    skip_extra_cols: set[str] | None = None,
    max_code_values: int,
) -> tuple[tuple[dict[str, object], ...], list[_NoteItem]]:
    _ = session
    cols = st.meta.columns
    row_count = st.meta.row_count
    if row_count < 2:
        return (), []

    lex = _lexicon()
    qtbl = _quote(st.sql_name)
    uk_set = set(unique_key_cols)
    non_code_skip = date_cols | split_cols | null_marker_cols | total_cols | (skip_extra_cols or set())
    label_cand_idxs = [
        i for i, c in enumerate(cols)
        if _is_label_companion_col(c) and c.name not in non_code_skip
    ]

    cand_cols: list[tuple[int, ColumnMeta, bool, bool]] = []
    for i, c in enumerate(cols):
        cn = c.name.lower()
        c_stem_0 = _stem_before_suffix(cn, lex.code_stem_suffixes)
        allow_uk_lookup = (
            c.name in uk_set
            and row_count <= max_code_values
            and not cn.endswith("_id")
            and bool(label_cand_idxs)
            and (cn == "code" or bool(c_stem_0))
        )
        if (
            c.name in non_code_skip
            or (c.name in uk_set and not allow_uk_lookup)
            or cn in lex.geom_skip_cols
            or cn == "_block"
            or cn.startswith(("bbox_", "geom_"))
            or cn.endswith(("_sec", "_iso"))
            or _is_coord_like(cn)
        ):
            continue
        is_int_code = c.sql_type == "INTEGER" and (
            cn.endswith(lex.int_code_suffixes) or cn in lex.enum_code_names
        )
        if c.sql_type != "TEXT" and not is_int_code:
            continue
        is_explicit_code = (
            is_int_code
            or cn in lex.explicit_code_exact
            or cn in lex.enum_code_names
            or cn.endswith(lex.explicit_code_suffixes)
        )
        is_code_named = cn == "code" or cn.endswith("_code")
        is_trunc_elig = (
            is_explicit_code
            and not cn.endswith("_id")
            and (c.name not in many_to_one_cols or is_code_named)
            and c.name not in uk_set
        )
        samp_dvals = list(dict.fromkeys(
            str(v).strip() for v in col_values[i] if v is not None and str(v).strip()
        ))
        if not is_complete and (
            (len(samp_dvals) > max_code_values and not is_trunc_elig)
            or any(len(s) > 32 for s in samp_dvals)
        ):
            continue
        cand_cols.append((i, c, is_explicit_code, is_trunc_elig))

    dvals_by_col: dict[str, list[str]] = {}
    if is_complete:
        for i, c, _, _ in cand_cols:
            dvals_by_col[c.name] = list(dict.fromkeys(
                str(v).strip() for v in col_values[i] if v is not None and str(v).strip()
            ))
    elif cand_cols:
        lim_raw = max_code_values + 1
        base_chunk = 4 if row_count >= 2500 else 16
        chunk_c = max(1, min(base_chunk, qb.vm_steps // max(1, row_count * 15)))
        for off in range(0, len(cand_cols), chunk_c):
            batch_c = cand_cols[off:off + chunk_c]
            arms = [
                f"SELECT {pos} AS ci, val FROM ("
                f"SELECT DISTINCT val FROM ("
                f"SELECT trim(CAST({_quote(cc.name)} AS TEXT)) AS val FROM {qtbl} "
                f"WHERE {_quote(cc.name)} IS NOT NULL) WHERE val != '' LIMIT {lim_raw})"
                for pos, (_, cc, _, _) in enumerate(batch_c)
            ]
            u_rows = qb.fetch_all(" UNION ALL ".join(arms))
            if not qb.last_ok:
                return (), []
            by_pos_c: dict[int, list[str]] = {pos: [] for pos in range(len(batch_c))}
            for ci_raw, val_raw in u_rows:
                by_pos_c[int(ci_raw)].append(str(val_raw))  # type: ignore[arg-type]
            for pos, (_, cc, _, _) in enumerate(batch_c):
                dvals_by_col[cc.name] = list(dict.fromkeys(by_pos_c[pos]))

    trunc_pending: list[ColumnMeta] = []
    consumed_labels: set[str] = set()
    domain_facts: list[dict[str, object]] = []
    clauses: list[str] = []

    for i, c, is_explicit_code, is_trunc_elig in cand_cols:
        if c.name in consumed_labels or c.name not in dvals_by_col:
            continue
        dvals = dvals_by_col[c.name]
        if len(dvals) > max_code_values:
            if is_trunc_elig and all(len(s) <= 32 for s in dvals):
                trunc_pending.append(c)
            continue
        if len(dvals) < 2 or any(len(s) > 32 for s in dvals):
            continue

        non_mk_dvals = [s for s in dvals if not _is_text_null_marker(s)]
        is_all_num_text = c.sql_type == "TEXT" and (
            not non_mk_dvals or all(_parse_clean_num(s) is not None for s in non_mk_dvals)
        )
        if not is_explicit_code and (len(dvals) >= row_count or is_all_num_text):
            continue

        paired_col = ""
        pairs: list[list[str]] = []
        if is_explicit_code or all(len(s) <= 8 for s in dvals):
            cn_low = c.name.lower()
            c_stem = _stem_before_suffix(cn_low, lex.code_stem_suffixes)
            ordered_lbls = sorted(
                (
                    li for li in label_cand_idxs
                    if c.name not in uk_set
                    or (cn_low == "code" and cols[li].name.lower() in lex.label_col_exact)
                    or (bool(c_stem) and _stem_before_suffix(cols[li].name, lex.label_col_suffixes) == c_stem)
                ),
                key=lambda li: (
                    0 if (c_stem and _stem_before_suffix(cols[li].name, lex.label_col_suffixes) == c_stem) else 1,
                    abs(li - i),
                ),
            )
            for li in ordered_lbls:
                if li != i and cols[li].name not in consumed_labels:
                    verified_p = _verify_code_label_pairs(qb, st, i, li, rows, dvals, is_complete)
                    if verified_p is not None:
                        paired_col = cols[li].name
                        pairs = verified_p
                        consumed_labels.add(paired_col)
                        break

        cn_c = c.name.lower()
        is_code_named = cn_c == "code" or cn_c.endswith("_code")
        if (c.name in uk_set or (c.name in many_to_one_cols and not is_code_named)) and not paired_col:
            continue

        domain_facts.append({
            "column": c.name,
            "values": dvals,
            "distinct_count": len(dvals),
            "truncated_domain": False,
            "paired_label_col": paired_col,
            "pairs": pairs,
            "verified": True,
        })
        if paired_col and pairs:
            pairs_s = ", ".join(f"{_sql_lit(k)} = {_sql_lit(v)}" for k, v in pairs)
            clauses.append(f"`{c.name}` <-> `{paired_col}` ({pairs_s})")
        else:
            vals_s = ", ".join(_sql_lit(v) for v in dvals)
            clauses.append(f"`{c.name}` in {{{vals_s}}}")

    if trunc_pending:
        if is_complete:
            trunc_counts = [len(dvals_by_col[tc.name]) for tc in trunc_pending]
        else:
            cnt_exprs = [
                f"COUNT(DISTINCT CASE WHEN {_quote(tc.name)} IS NOT NULL "
                f"AND trim(CAST({_quote(tc.name)} AS TEXT)) != '' "
                f"THEN trim(CAST({_quote(tc.name)} AS TEXT)) END)"
                for tc in trunc_pending
            ]
            t_row = qb.fetch_one(f"SELECT {', '.join(cnt_exprs)} FROM {qtbl}")
            trunc_counts = [int(t_row[k] or 0) for k in range(len(trunc_pending))] if (qb.last_ok and t_row) else []
        for tc, exact_cnt in zip(trunc_pending, trunc_counts):
            if exact_cnt > max_code_values:
                domain_facts.append({
                    "column": tc.name,
                    "values": [],
                    "distinct_count": exact_cnt,
                    "truncated_domain": True,
                    "paired_label_col": "",
                    "pairs": [],
                    "verified": True,
                })
                clauses.append(f"`{tc.name}` ({exact_cnt} distinct values)")

    notes = [
        _NoteItem(
            68,
            f"- {st.sql_name} codes: {'; '.join(clauses[c_off:c_off + 4])}.",
            category="codes",
            table=st.sql_name,
            columns=tuple(str(d["column"]) for d in domain_facts[c_off:c_off + 4]),
            verified=True,
        )
        for c_off in range(0, len(clauses), 4)
    ]
    return tuple(domain_facts), notes


def _group_gtfs_feeds(
    session: SqlSession,
) -> list[tuple[str, dict[str, SessionTable], dict[str, tuple[str, ...]]]]:
    view_map = {v_name: v_cols for v_name, v_cols, _ in session.helper_views}
    gtfs_suffixes = _lexicon().gtfs_view_suffixes
    prefixes: list[str] = []
    for v_name in view_map:
        for sfx in gtfs_suffixes:
            if v_name.endswith(sfx):
                pfx = v_name[:-len(sfx)]
                if pfx not in prefixes:
                    prefixes.append(pfx)
                break
    if not prefixes:
        return []

    gtfs_tables = [st for st in session.tables if _table_stem(st) in _GTFS_RAW_STEMS]
    out: list[tuple[str, dict[str, SessionTable], dict[str, tuple[str, ...]]]] = []
    if len(prefixes) == 1 and prefixes[0] == "":
        raw_map: dict[str, SessionTable] = {}
        for st in gtfs_tables:
            raw_map.setdefault(_table_stem(st), st)
        feed_views = {
            sfx: (sfx, view_map[sfx]) for sfx in gtfs_suffixes if sfx in view_map
        }
        return [("", raw_map, {vn: vc for vn, vc in feed_views.values()})]

    for pfx in prefixes:
        tag = pfx.rstrip("_").lower()
        raw_map_p: dict[str, SessionTable] = {}
        for st in gtfs_tables:
            parent = Path(st.meta.member_path).parent.name.lower() if st.meta.member_path else ""
            al = sanitize_ident(st.source_alias.lower(), "feed")
            par_id = sanitize_ident(parent, "feed") if parent else ""
            if tag in (al, par_id, f"{al}_{par_id}") or st.sql_name.lower().startswith(pfx.lower()):
                raw_map_p.setdefault(_table_stem(st), st)
        f_views = {
            f"{pfx}{sfx}": view_map[f"{pfx}{sfx}"]
            for sfx in gtfs_suffixes
            if f"{pfx}{sfx}" in view_map
        }
        out.append((pfx, raw_map_p, f_views))
    return out


def _detect_gtfs_facts(
    qb: _QueryBudget,
    session: SqlSession,
    active_set: set[str],
) -> tuple[tuple[GtfsShapeFacts, ...], dict[str, list[str]], dict[str, set[str]], list[_NoteItem]]:
    feeds = [
        (pfx, raw_map, f_views) for pfx, raw_map, f_views in _group_gtfs_feeds(session)
        if not active_set or ({st.sql_name for st in raw_map.values()} & active_set)
    ]
    if not feeds:
        return (), {}, {}, []

    gtfs_out: list[GtfsShapeFacts] = []
    tbl_views: dict[str, list[str]] = {}
    gtfs_skip_codes: dict[str, set[str]] = {}
    notes: list[_NoteItem] = []

    for pfx, raw_map, f_views in feeds:
        feed_tbl_names = {st.sql_name for st in raw_map.values()}
        v_list = list(f_views)
        for t_nm in feed_tbl_names:
            tbl_views[t_nm] = v_list

        act_view = f"{pfx}gtfs_active_services" if f"{pfx}gtfs_active_services" in f_views else ""
        act_cols = f_views.get(act_view, ())
        act_date_col = next(
            (c for c in _lexicon().gtfs_active_date_cols if c in act_cols),
            act_cols[1] if len(act_cols) > 1 else "",
        )

        cal_st = raw_map.get("calendar")
        cal_name = ""
        range_rows = 0
        single_rows = 0
        feed_ok = True
        ran_sql = False
        if (
            cal_st is not None
            and cal_st.meta.row_count > 0
            and {"start_date", "end_date"} <= {c.name.lower() for c in cal_st.meta.columns}
        ):
            cal_name = cal_st.sql_name
            q_cal = _quote(cal_name)
            r_cal0, r_cal1 = qb.fetch_one(
                f"SELECT "
                f"SUM(CASE WHEN trim(CAST(start_date AS TEXT)) < trim(CAST(end_date AS TEXT)) THEN 1 ELSE 0 END), "
                f"SUM(CASE WHEN trim(CAST(start_date AS TEXT)) = trim(CAST(end_date AS TEXT)) THEN 1 ELSE 0 END) "
                f"FROM {q_cal} WHERE start_date IS NOT NULL AND end_date IS NOT NULL",
                default=(0, 0),
            )
            ran_sql = True
            feed_ok = feed_ok and qb.last_ok
            range_rows = int(r_cal0 or 0) if qb.last_ok else 0
            single_rows = int(r_cal1 or 0) if qb.last_ok else 0

        cd_st = raw_map.get("calendar_dates")
        cd_name = ""
        added_rows = 0
        removed_rows = 0
        if (
            cd_st is not None
            and cd_st.meta.row_count > 0
            and "exception_type" in {c.name.lower() for c in cd_st.meta.columns}
        ):
            cd_name = cd_st.sql_name
            q_cd = _quote(cd_name)
            r_cd0, r_cd1 = qb.fetch_one(
                f"SELECT "
                f"SUM(CASE WHEN CAST(exception_type AS INTEGER) = 1 THEN 1 ELSE 0 END), "
                f"SUM(CASE WHEN CAST(exception_type AS INTEGER) = 2 THEN 1 ELSE 0 END) "
                f"FROM {q_cd} WHERE exception_type IS NOT NULL",
                default=(0, 0),
            )
            ran_sql = True
            feed_ok = feed_ok and qb.last_ok
            added_rows = int(r_cd0 or 0) if qb.last_ok else 0
            removed_rows = int(r_cd1 or 0) if qb.last_ok else 0

        trips_view = f"{pfx}gtfs_trips" if f"{pfx}gtfs_trips" in f_views else ""
        trips_has_short = False
        if trips_view and "route_short_name" in f_views[trips_view]:
            short_rows = qb.fetch_all(
                f"SELECT 1 FROM {_quote(trips_view)} "
                f"WHERE route_short_name IS NOT NULL AND trim(CAST(route_short_name AS TEXT)) != '' LIMIT 1",
            )
            ran_sql = True
            feed_ok = feed_ok and qb.last_ok
            trips_has_short = bool(qb.last_ok and short_rows)

        trips_st = raw_map.get("trips")
        tr_cols = {c.name.lower(): c.name for c in trips_st.meta.columns} if trips_st is not None else {}
        trips_target = trips_view or (trips_st.sql_name if trips_st is not None else "")
        dir_vals: tuple[str, ...] = ()
        dir_distinct_cnt = 0
        has_dir_col = (
            (bool(trips_view) and "direction_id" in f_views[trips_view] and "direction_id" in tr_cols)
            or (not trips_view and trips_st is not None and trips_st.meta.row_count > 0 and "direction_id" in tr_cols)
        )
        if trips_target and has_dir_col:
            d_col = _quote("direction_id" if trips_view else tr_cols["direction_id"])
            d_rows = qb.fetch_all(
                f"SELECT DISTINCT trim(CAST({d_col} AS TEXT)) FROM {_quote(trips_target)} "
                f"WHERE {d_col} IS NOT NULL AND trim(CAST({d_col} AS TEXT)) != '' ORDER BY 1 LIMIT 6",
            )
            ran_sql = True
            feed_ok = feed_ok and qb.last_ok
            if qb.last_ok:
                raw_dirs = tuple(str(r[0]) for r in d_rows if r[0] is not None and str(r[0]))
                if len(raw_dirs) <= 5:
                    dir_vals = raw_dirs
                    dir_distinct_cnt = len(dir_vals)
                else:
                    (cnt_d,) = qb.fetch_one(
                        f"SELECT COUNT(DISTINCT trim(CAST({d_col} AS TEXT))) FROM {_quote(trips_target)} "
                        f"WHERE {d_col} IS NOT NULL AND trim(CAST({d_col} AS TEXT)) != ''",
                        default=(0,),
                    )
                    feed_ok = feed_ok and qb.last_ok
                    dir_distinct_cnt = int(cnt_d or 0) if qb.last_ok else 0

        trips_has_tid = (
            (bool(trips_view) and "trip_id" in f_views[trips_view])
            or (not trips_view and "trip_id" in tr_cols)
        )
        one_row_per_trip = False
        trips_row_cnt: int | None = None
        if trips_target and trips_has_tid and (trips_view or dir_distinct_cnt >= 2):
            q_tid = _quote("trip_id" if trips_view else tr_cols["trip_id"])
            tot_tr, dist_tr = qb.fetch_one(
                f"SELECT COUNT(*), COUNT(DISTINCT CASE WHEN {q_tid} IS NOT NULL "
                f"AND trim(CAST({q_tid} AS TEXT)) != '' THEN trim(CAST({q_tid} AS TEXT)) END) "
                f"FROM {_quote(trips_target)}",
                default=(0, 0),
            )
            ran_sql = True
            feed_ok = feed_ok and qb.last_ok
            if qb.last_ok:
                trips_row_cnt = int(tot_tr or 0)
                one_row_per_trip = trips_row_cnt > 0 and trips_row_cnt == int(dist_tr or 0)

        if not ran_sql and act_view:
            qb.fetch_all(f"SELECT 1 FROM {_quote(act_view)} LIMIT 1")
            ran_sql = True
            feed_ok = qb.last_ok

        is_g_ver = ran_sql and feed_ok
        gfact = GtfsShapeFacts(
            calendar_table=cal_name,
            calendar_dates_table=cd_name,
            range_service_rows=range_rows,
            single_day_service_rows=single_rows,
            added_exception_rows=added_rows,
            removed_exception_rows=removed_rows,
            active_services_view=act_view,
            active_services_date_col=act_date_col,
            trips_view=trips_view,
            trips_has_route_short_name=trips_has_short,
            direction_values=dir_vals,
            verified=is_g_ver,
        )
        gtfs_out.append(gfact)

        if is_g_ver and act_view:
            fmt_lbl = "YYYY-MM-DD" if act_date_col == "iso_date" else "YYYYMMDD"
            src_clauses: list[str] = []
            if cal_name:
                if range_rows > 0:
                    src_clauses.append(
                        f"`{cal_name}` ({range_rows} multi-day range {_row_word(range_rows)}, "
                        f"{single_rows} single-day {_row_word(single_rows)})"
                    )
                else:
                    src_clauses.append(f"`{cal_name}` ({single_rows} single-day {_row_word(single_rows)})")
            if cd_name and (added_rows + removed_rows) > 0:
                src_clauses.append(f"`{cd_name}` ({added_rows} added, {removed_rows} removed)")
            tail_g = (
                f"expands {' and '.join(src_clauses)}"
                if src_clauses else "lists active service dates"
            )
            notes.append(_NoteItem(
                94,
                f"- GTFS service dates: `{act_view}` (`service_id`, `{act_date_col}` {fmt_lbl}) {tail_g}.",
                category="gtfs",
                verified=True,
            ))

        if is_g_ver and (trips_view or (trips_st is not None and dir_distinct_cnt >= 2)):
            if dir_distinct_cnt >= 2 and trips_st is not None:
                gtfs_skip_codes.setdefault(trips_st.sql_name, set()).add(tr_cols["direction_id"])
            t_parts: list[str] = []
            if one_row_per_trip:
                t_parts.append("1 row per `trip_id`")
            if trips_view and trips_has_short:
                t_parts.append("includes `route_short_name`")
            if len(dir_vals) >= 2:
                d_set = "{" + ", ".join(_sql_lit(v) for v in dir_vals) + "}"
                t_parts.append(f"`direction_id` in {d_set}")
            elif dir_distinct_cnt > 5:
                t_parts.append(f"`direction_id` ({dir_distinct_cnt} distinct values)")
            if t_parts:
                head_t = f"`{trips_view}`" if trips_view else f"`{trips_st.sql_name}`"  # type: ignore[union-attr]
                eff_rc = trips_row_cnt if trips_row_cnt is not None else (
                    trips_st.meta.row_count if trips_st is not None else None
                )
                rc_s = f" ({_rows_lbl(eff_rc)})" if eff_rc is not None else ""
                notes.append(_NoteItem(
                    92, f"- GTFS trips: {head_t}{rc_s}: {'; '.join(t_parts)}.",
                    category="gtfs", verified=True,
                ))

    return tuple(gtfs_out), tbl_views, gtfs_skip_codes, notes


def _inspect_table(
    qb: _QueryBudget,
    session: SqlSession,
    st: SessionTable,
    cfg: ShapeNotesConfig,
    *,
    feed_helper_views: Sequence[str] = (),
    skip_code_cols: set[str] | None = None,
) -> tuple[TableShapeFacts, list[_NoteItem]]:
    row_count = st.meta.row_count
    cols = st.meta.columns
    if row_count <= 0 or not cols:
        return TableShapeFacts(st.sql_name, st.source_alias, st.meta.locator_kind, row_count), []

    fetched = qb.fetch_all(f"SELECT * FROM {_quote(st.sql_name)} LIMIT ?", (cfg.sample_rows + 1,))
    if not qb.last_ok or not fetched:
        return TableShapeFacts(st.sql_name, st.source_alias, st.meta.locator_kind, row_count), []

    is_complete = len(fetched) <= cfg.sample_rows
    rows = fetched if is_complete else fetched[:cfg.sample_rows]
    if is_complete:
        row_count = len(rows)
    col_values: list[list[object]] = [list(col_tup) for col_tup in zip(*rows)]

    row_is, unique_key_cols, key_kind, many_to_one = _detect_grain_and_keys(
        qb, session, st, col_values, is_complete,
        m2o_max_distinct_share=cfg.m2o_max_distinct_share,
    )
    unique_keys_verified = bool(unique_key_cols)
    block_values, blocks_verified = _detect_block_values(qb, st, col_values, is_complete)
    date_formats, split_date_cols, date_cmp_map, date_notes_list = _detect_dates(qb, st, col_values, is_complete)
    date_cols_set = {str(d["column"]) for d in date_formats}
    split_cols_set = {c for grp in split_date_cols for c in grp}
    total_rows, total_columns = _detect_totals(
        qb, session, st, rows, is_complete, block_values, cfg.total_tol,
        skip_cols=date_cols_set | split_cols_set,
        single_unique_cols=set(unique_key_cols) if len(unique_key_cols) == 1 else set(),
        max_group_rows=cfg.total_max_group_rows, min_col_share=cfg.total_col_min_share,
    )
    blk_kind, blk_sum_name, blk_eq_pairs = _verify_block_trap(
        qb, session, st, rows, is_complete, block_values, cfg.total_tol,
        skip_cols=date_cols_set | split_cols_set,
    )
    lex_i = _lexicon()
    has_block_col = any(c.name == "_block" for c in cols)
    blk_unit_set = {_extract_block_unit(bv, lex_i) for bv in block_values} if blocks_verified else set()
    block_unit_conflict = has_block_col and (not blocks_verified or len(blk_unit_set) > 1)
    null_markers, active_end_cols, null_notes = _detect_null_markers_and_end_cols(
        qb, session, st, col_values, is_complete,
        skip_key_cols=set(unique_key_cols),
        skip_date_cols=date_cols_set | split_cols_set,
        date_cmp_map=date_cmp_map,
        text_num_min_share=cfg.text_num_min_share,
        text_clean_min_share=cfg.text_clean_min_share,
        active_null_min_share=cfg.active_null_min_share,
        max_marker_values=cfg.max_code_values,
    )
    any_sql_verified = (
        is_complete
        or unique_keys_verified
        or bool(many_to_one)
        or blocks_verified
        or bool(date_formats)
        or bool(split_date_cols)
        or bool(total_rows)
        or bool(total_columns)
        or bool(null_markers)
        or bool(active_end_cols)
    )
    loc_kind_base = st.meta.locator_kind.removeprefix("member_")
    loc_tag = f", {loc_kind_base}" if loc_kind_base in ("pdf_table", "html_table") else ""
    needs_count_probe = not any_sql_verified and (
        bool(loc_tag)
        or any(
            c.name in lex_i.spatial_metric_units
            or (c.unit and c.unit not in ("comma_digits", "dot_digits") and c.sql_type in ("INTEGER", "REAL"))
            or _WIDE_YEAR_COL_RE.fullmatch(_strip_year_annotation_suffix(c.name)) is not None
            for c in cols
        )
    )
    if needs_count_probe:
        qb.fetch_one(f"SELECT COUNT(*) FROM {_quote(st.sql_name)}")
        any_sql_verified = qb.last_ok

    units, crs, crs_verified, bare_proj_cols, unit_notes = _detect_units_and_spatial(
        qb, session, st, col_values, is_complete,
        tol=cfg.total_tol, table_sql_ok=any_sql_verified, max_unit_values=cfg.max_code_values,
        block_unit_conflict=block_unit_conflict,
    )
    any_sql_verified = any_sql_verified or bool(units) or crs_verified or bool(bare_proj_cols)
    has_wy_conflict = block_unit_conflict or any(u.get("unit") == "varies_by_row" for u in units)
    layout, wide_year_groups, wide_years_verified, wide_view_name, helper_views, wide_notes = (
        _detect_layout_and_wide_years(
            qb, session, st, feed_helper_views,
            is_complete=is_complete, table_sql_ok=any_sql_verified,
            col_values=col_values, skip_cols=set(unique_key_cols),
            has_unit_conflict=has_wy_conflict,
        )
    )
    any_sql_verified = any_sql_verified or wide_years_verified
    code_domains, code_notes = _detect_code_domains(
        qb,
        session,
        st,
        rows,
        col_values,
        is_complete,
        unique_key_cols=unique_key_cols,
        many_to_one_cols={m.column for m in many_to_one},
        date_cols=date_cols_set,
        split_cols=split_cols_set,
        null_marker_cols={str(m["column"]) for m in null_markers if not m.get("from_markers_table")},
        total_cols={tc.column for tc in total_columns},
        skip_extra_cols=skip_code_cols,
        max_code_values=cfg.max_code_values,
    )
    any_sql_verified = any_sql_verified or bool(code_domains)
    emitted_code_cols = {str(d["column"]) for d in code_domains}
    if emitted_code_cols:
        many_to_one = tuple(m for m in many_to_one if m.column not in emitted_code_cols)

    if not any_sql_verified:
        return TableShapeFacts(st.sql_name, st.source_alias, st.meta.locator_kind, row_count), []

    notes: list[_NoteItem] = []
    rc_lbl = _rows_lbl(row_count)

    if blocks_verified and len(block_values) >= 2:
        shown_b = ", ".join(_sql_lit(b) for b in block_values[:10])
        if len(block_values) > 10:
            shown_b += f", ... (+{len(block_values) - 10} more)"
        if blk_kind == "summary":
            notes.append(_NoteItem(
                90,
                f"- {st.sql_name} ({rc_lbl}{loc_tag}): {len(block_values)} sub-tables in `_block` "
                f"({shown_b}); `_block` = {_sql_lit(blk_sum_name)} equals the sum of the other blocks.",
                category="blocks",
                table=st.sql_name,
                columns=("_block",),
                verified=True,
            ))
        elif blk_kind == "overlap":
            if len(blk_eq_pairs) == 1:
                b_a, b_b = blk_eq_pairs[0]
                eq_tail = f"equal measure sums between {_sql_lit(b_a)} and {_sql_lit(b_b)}"
            elif len(blk_eq_pairs) <= 6:
                p_s = ", ".join(f"({_sql_lit(a)}, {_sql_lit(b)})" for a, b in blk_eq_pairs)
                eq_tail = f"equal measure sums in `_block` pairs {p_s}"
            else:
                eq_tail = f"equal measure sums in {len(blk_eq_pairs)} `_block` pairs"
            notes.append(_NoteItem(
                90,
                f"- {st.sql_name} ({rc_lbl}{loc_tag}): {len(block_values)} sub-tables in `_block` "
                f"({shown_b}); {eq_tail}.",
                category="blocks",
                table=st.sql_name,
                columns=("_block",),
                verified=True,
            ))
        elif blk_kind == "mixed_units":
            notes.append(_NoteItem(
                90,
                f"- {st.sql_name} ({rc_lbl}{loc_tag}): {len(block_values)} sub-tables in `_block` "
                f"({shown_b}) carry distinct units in `_block` labels.",
                category="blocks",
                table=st.sql_name,
                columns=("_block",),
                verified=True,
            ))
        elif blk_kind == "partial_units":
            notes.append(_NoteItem(
                90,
                f"- {st.sql_name} ({rc_lbl}{loc_tag}): {len(block_values)} sub-tables in `_block` "
                f"({shown_b}); only some `_block` labels carry explicit units.",
                category="blocks",
                table=st.sql_name,
                columns=("_block",),
                verified=True,
            ))
        else:
            notes.append(_NoteItem(
                64,
                f"- {st.sql_name} ({rc_lbl}{loc_tag}): {len(block_values)} sub-tables in `_block` ({shown_b}).",
                category="blocks",
                table=st.sql_name,
                columns=("_block",),
                verified=True,
            ))

    grain_parts: list[str] = []
    if row_is and unique_keys_verified:
        grain_parts.append(row_is)
    for m2o in many_to_one:
        grain_parts.append(
            f"`{m2o.column}` has {m2o.distinct_count} distinct non-null values across {rc_lbl}"
        )
    if grain_parts or loc_tag:
        body_g = "; ".join(grain_parts) if grain_parts else f"extracted {loc_kind_base} ({st.meta.original_name})"
        notes.append(_NoteItem(
            85 if many_to_one else (71 if loc_tag else 60),
            f"- {st.sql_name} ({rc_lbl}{loc_tag}): {body_g}.",
            category="grain",
            table=st.sql_name,
            columns=(*unique_key_cols, *(m.column for m in many_to_one)),
            verified=True,
        ))

    for tr in total_rows:
        notes.append(_NoteItem(
            88,
            f"- {st.sql_name}: {_format_total_row_clause(tr)}.",
            category="totals",
            table=st.sql_name,
            columns=(tr.column,),
            verified=tr.verified,
        ))
    for tc in total_columns:
        notes.append(_NoteItem(
            86,
            f"- {st.sql_name}: {_format_total_col_clause(tc)}.",
            category="totals",
            table=st.sql_name,
            columns=(tc.column, *tc.components),
            verified=tc.verified,
        ))
    notes.extend(null_notes)
    notes.extend(date_notes_list)
    notes.extend(unit_notes)
    notes.extend(wide_notes)
    notes.extend(code_notes)

    facts = TableShapeFacts(
        table=st.sql_name,
        source_alias=st.source_alias,
        locator_kind=st.meta.locator_kind,
        row_count=row_count,
        row_is=row_is,
        unique_key_cols=unique_key_cols,
        key_kind=key_kind,
        many_to_one_keys=many_to_one,
        block_values=block_values,
        layout=layout,
        wide_year_groups=wide_year_groups,
        wide_view_name=wide_view_name,
        helper_views=helper_views,
        date_formats=date_formats,
        split_date_cols=split_date_cols,
        null_markers=null_markers,
        nullable_active_end_cols=active_end_cols,
        total_rows=total_rows,
        total_columns=total_columns,
        units=units,
        code_domains=code_domains,
        crs=crs,
        bare_projected_geom_cols=bare_proj_cols,
        verified=True,
        unique_keys_verified=unique_keys_verified,
        blocks_verified=blocks_verified,
        wide_years_verified=wide_years_verified,
        crs_verified=crs_verified,
    )
    return facts, notes


def _extract_backtick_cols(line: str, st: SessionTable) -> tuple[str, ...]:
    valid = {c.name for c in st.meta.columns}
    found: list[str] = []
    for m in re.finditer(r"`([A-Za-z_][A-Za-z0-9_]*)`", line):
        nm = m.group(1)
        if nm in valid and nm not in found:
            found.append(nm)
    return tuple(found)


def _rank_notes(
    items: Sequence[_NoteItem],
    question: str,
    active_columns: Mapping[str, Sequence[str]] | None,
    d1: D1UnderstandingLike | None,
    bound_tables: Sequence[str],
    bound_cols: Mapping[str, set[str]],
    table_order: Mapping[str, int],
) -> list[_NoteItem]:
    lex = _lexicon()
    q_low = question.casefold()
    q_count = lex.q_count_re.search(q_low) is not None
    q_share = lex.q_share_re.search(q_low) is not None
    q_agg = q_share or (lex.q_agg_re.search(q_low) is not None)
    q_date = lex.q_date_re.search(q_low) is not None
    q_active = lex.q_active_re.search(q_low) is not None
    focus_toks = set(tokenize_linking(question))
    exact_idents: set[str] = set()

    d1_count = False
    d1_share = False
    d1_agg = False
    d1_date = False
    if d1 is not None:
        ans_t = str(getattr(d1, "answer_type", "")).strip().lower()
        if ans_t in ("date", "time", "datetime", "period", "year"):
            d1_date = True
        for part in getattr(d1, "parts", ()):
            op = str(getattr(part, "op", "")).strip().upper()
            unit_p = str(getattr(part, "unit", "")).strip().lower()
            ent_p = str(getattr(part, "entity", "")).strip()
            meas_p = str(getattr(part, "measure", "")).strip()
            if op in ("COUNT", "COUNT_DISTINCT", "DISTINCT"):
                d1_count = True
            if op in ("SHARE", "PERCENT", "PERCENTAGE", "PROPORTION", "PP_DIFFERENCE") or unit_p == "%":
                d1_share = True
                d1_agg = True
            elif op in ("SUM", "AVG", "MEAN", "TOTAL", "RATIO", "CHANGE", "PERCENT_CHANGE", "COMPARE"):
                d1_agg = True
            flts = getattr(part, "filters", ())
            for flt in flts:
                per_f = str(getattr(flt, "period", "")).strip()
                if per_f:
                    d1_date = True
                    focus_toks.update(tokenize_linking(per_f))
            part_texts = [
                ent_p, meas_p, unit_p,
                *(str(getattr(flt, "target", "")).strip() for flt in flts),
                *(str(getattr(flt, "condition", "")).strip() for flt in flts),
            ]
            for txt_p in part_texts:
                if txt_p:
                    focus_toks.update(tokenize_linking(txt_p))
                    exact_idents.add(txt_p.lower())

    bound_tbl_set = set(bound_tables)
    act_col_sets = {t: set(cs) for t, cs in (active_columns or {}).items()}

    def _item_key(indexed: tuple[int, _NoteItem]) -> tuple[int, int, int]:
        idx, it = indexed
        sc = it.priority
        cat = it.category
        if cat == "grain":
            sc += 35 if d1_count else (25 if q_count else 0)
        elif cat == "units":
            sc += 42 if d1_share else (28 if q_share else (14 if (d1_agg or q_agg) else 0))
        elif cat in ("totals", "blocks", "nulls"):
            sc += 32 if (d1_agg and not d1_share) else (18 if (d1_share or q_agg) else 0)
        elif cat == "active_end":
            sc += 38 if (q_active or d1_date) else (22 if (q_date or q_count or d1_count) else 0)
        elif cat in ("dates", "gtfs", "wide_years"):
            sc += 38 if d1_date else (22 if q_date else 0)

        if it.table and it.table in bound_tbl_set:
            sc += 30
        if it.columns:
            col_lows = {c.lower() for c in it.columns}
            col_toks = {tok for c in it.columns for tok in tokenize_linking(c)}
            sc += 24 if (col_lows & exact_idents) else (14 if (col_toks & focus_toks) else 0)
            if it.table in bound_cols and (set(it.columns) & bound_cols[it.table]):
                sc += 25
            if it.table in act_col_sets and (set(it.columns) & act_col_sets[it.table]):
                sc += 6
        t_ord = table_order.get(it.table, -1 if cat == "gtfs" else 999)
        return (-sc, t_ord, idx)

    verified_items = [it for it in items if it.verified]
    return [it for _, it in sorted(enumerate(verified_items), key=_item_key)]


def _render_notes_within_budget(
    ordered: Sequence[_NoteItem],
    cfg: ShapeNotesConfig,
    packing: PackingSettings,
) -> tuple[str, int, bool]:
    verified_ordered = [it for it in ordered if it.verified]
    if not verified_ordered or cfg.max_chars <= 0 or cfg.max_lines <= 0 or cfg.max_tokens <= 0:
        return "", 0, bool(verified_ordered)

    header = "Data shape:"
    kept: list[str] = []
    truncated = False
    for item in verified_ordered:
        if len(kept) >= cfg.max_lines:
            truncated = True
            break
        cand_lines = [header, *kept, item.line]
        cand_text = "\n".join(cand_lines)
        if len(cand_text) > cfg.max_chars or estimate_tokens(cand_text, packing) > cfg.max_tokens:
            truncated = True
            continue
        kept.append(item.line)

    if not kept:
        return "", 0, True
    final_text = "\n".join([header, *kept])
    return final_text, estimate_tokens(final_text, packing), truncated


def build_shape_notes(
    session: SqlSession,
    question: str,
    active_tables: Sequence[str] | None = None,
    *,
    active_columns: Mapping[str, Sequence[str]] | None = None,
    d1: D1UnderstandingLike | None = None,
    d1_bindings: Sequence[object] = (),
    cfg: ShapeNotesConfig = ShapeNotesConfig(),
    packing: PackingSettings | None = None,
) -> ShapeNotesResult:
    if cfg.max_tokens <= 0 or cfg.max_chars <= 0 or cfg.max_lines <= 0 or cfg.max_tables <= 0:
        return ShapeNotesResult("", 0, False, (), ())
    bound_tables, bound_cols = _extract_binding_hints(d1_bindings, d1=d1, session=session)
    eff_packing = packing if packing is not None else session.packing or load_packing_settings()
    table_facts: list[TableShapeFacts] = []
    all_notes: list[_NoteItem] = []

    with _safe_conn(session) as conn:
        if conn is None:
            return ShapeNotesResult("", 0, False, (), ())
        targets = _select_target_tables(session, active_tables, cfg.max_tables, extra_tables=bound_tables)
        if not targets:
            return ShapeNotesResult("", 0, False, (), ())
        rem_q = cfg.max_queries
        rem_vm = cfg.total_vm_steps
        gtfs_q = max(1, min(rem_q, max(6, rem_q // 2)))
        gtfs_vm = max(1, rem_vm // 2)
        gtfs_qb = _QueryBudget(conn, cfg.vm_steps, gtfs_q, gtfs_vm)
        gtfs_facts, gtfs_tbl_views, gtfs_skip_codes, gtfs_notes = _detect_gtfs_facts(
            gtfs_qb, session, {t.sql_name for t in targets},
        )
        rem_q -= gtfs_qb.used
        rem_vm -= gtfs_qb.vm_used
        all_notes.extend(gtfs_notes)

        inspection_order = sorted(
            enumerate(targets), key=lambda pair: (pair[1].meta.row_count, pair[0]),
        )
        facts_by_idx: dict[int, TableShapeFacts] = {}
        notes_by_idx: dict[int, list[_NoteItem]] = {}
        for pos, (orig_idx, st) in enumerate(inspection_order):
            rem_tables = len(inspection_order) - pos
            if rem_q <= 0 or rem_vm <= 0:
                facts_by_idx[orig_idx] = TableShapeFacts(
                    st.sql_name, st.source_alias, st.meta.locator_kind, st.meta.row_count,
                )
                notes_by_idx[orig_idx] = []
                continue
            tbl_q = max(1, rem_q // rem_tables)
            tbl_vm = max(1, rem_vm // rem_tables)
            tbl_qb = _QueryBudget(conn, cfg.vm_steps, tbl_q, tbl_vm)
            tf, tnotes = _inspect_table(
                tbl_qb,
                session,
                st,
                cfg,
                feed_helper_views=gtfs_tbl_views.get(st.sql_name, ()),
                skip_code_cols=gtfs_skip_codes.get(st.sql_name),
            )
            rem_q -= tbl_qb.used
            rem_vm -= tbl_qb.vm_used
            facts_by_idx[orig_idx] = tf
            notes_by_idx[orig_idx] = tnotes

        for idx in range(len(targets)):
            table_facts.append(facts_by_idx[idx])
            all_notes.extend(notes_by_idx[idx])

    table_order = {st.sql_name: idx for idx, st in enumerate(targets)}
    ranked_notes = _rank_notes(all_notes, question, active_columns, d1, bound_tables, bound_cols, table_order)
    text, tokens, truncated = _render_notes_within_budget(ranked_notes, cfg, eff_packing)
    return ShapeNotesResult(text, tokens, truncated, gtfs_facts, tuple(table_facts))
